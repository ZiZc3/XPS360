// XPS360 6c: what the guest waits on between two swaps, and JIT compiles moved
// off the guest CPUs. Included by guest_scheduler.cc (patch section 6c) inside
// namespace xe::kernel, after the guards.
//
// Accounting (ps5_6c_stats): every fiber keeps raw-tick totals per slot in its
// SchedulerLinks (run on a CPU, ready but waiting for its CPU, blocked by kind,
// JIT compile). The totals are snapshotted lazily at each guest swap (an epoch
// bump: the first update after a swap copies them), so a slow swap interval
// can list where each thread's time went with no per-frame walk. Per second:
// "XPS360 6c jit:" (functions the JIT translated, time, where).
//
// Offload (ps5_jit_offload): Edge translates a function synchronously on the
// first call, on the calling fiber's guest CPU. A burst of new code (a new
// area, a cutscene) holds that CPU for hundreds of ms, and every other fiber
// pinned to it (often the render thread) waits in its ready list. The compile
// now runs on a "Guest JIT" host thread while the fiber blocks like a file
// read (RunBlockingIo), so the CPU runs its other fibers meanwhile. Not when
// blocking is not allowed: global lock held, guest IRQL >= DISPATCH_LEVEL
// (kernel mode), not on a fiber.
//
// XPS360 7v: offload ON for every game (it was switched off by the 6c bisect
// for a Halo 3 I/O stall that 6m later proved to be the PS5 app write
// throttle, fixed by 6p's writer helper; the default was never put back).
// Demand compiles (a guest fiber needs the function now) come first: while
// one is in flight, at most ps5_7v_bulk_demand_threads bulk compiles run, so
// the speculative bulk does not compete with them for the CPUs and the global
// lock. "XPS360 7v jit offload" (every 10 s with JIT work) gives the launch
// totals: compiles off the guest CPUs, inline ones by reason, longest inline
// stall on a guest CPU.

// (Headers: included at the top of guest_scheduler.cc, "XPS360 6c includes".)

namespace x6c {
enum Slot : int {
  kRun = 0,     // on its CPU (includes inline JIT compiles)
  kReady,       // ready, waiting for its CPU
  kJit,         // blocked while the JIT compiles for it (offload / others)
  kIo,          // blocked in an offloaded host I/O call
  kEvent,       // blocked on an event
  kSem,         // semaphore
  kMutant,      // mutant (critical section)
  kOther,       // other single object / no object
  kMulti,       // WaitForMultipleObjects
  kDelay,       // KeDelayExecutionThread / Sleep
  kFence,       // host fence (GPU readback and similar)
  kJitInline,   // JIT compile run inline on the CPU (part of kRun)
  kSlots
};
static_assert(kSlots == 12, "SchedulerLinks x6c arrays are 12 long");
static const char* const kSlotName[kSlots] = {
    "run",   "ready", "JIT wait", "I/O",   "event", "semaphore",
    "mutant", "other", "multi",   "delay", "fence", "JIT inline"};

static std::atomic<uint32_t> g_epoch{1};
static GuestScheduler* g_sched = nullptr;
static double g_tpus = 1.0;
static uint64_t g_start_tick = 0;  // raw tick of X6cStart
// Set at the first guest swap: read-ahead and the bulk compiles wait for it,
// so nothing extra competes with the game's start-up (5y timeline).
static std::atomic<bool> g_swapped{false};

// Per second (taken by the report).
static std::atomic<uint64_t> s_n{0}, s_ticks{0}, s_max{0}, s_off{0};
static std::atomic<uint64_t> s_cpu[7] = {};
static std::atomic<uint64_t> s_wait_n{0}, s_wait_ticks{0}, s_qmax{0};
// Monotonic, for swap-interval deltas.
static std::atomic<uint64_t> t_n{0}, t_ticks{0}, t_off{0}, t_wait_ticks{0};
// XPS360 6m: fibers blocked in an offloaded compile right now.
static std::atomic<int> g_off_now{0};
// XPS360 7v: demand compiles in flight (guest fibers, inline or offloaded).
static std::atomic<int> g_demand_now{0};
// Per second: inline compiles on a guest CPU, the longest, how many had
// another fiber ready on that CPU. Per swap interval: the longest inline.
static std::atomic<uint64_t> s_inl_n{0}, s_inl_max{0}, s_inl_ready{0};
static std::atomic<uint64_t> f_inl_max{0};
static uint64_t f_inl_frame = 0;  // taken at the swap (swap thread only)
// Launch totals (+ 10 s window maxima) for the "7v jit offload" line.
enum InlineWhy : int {
  kWhyOff = 0,    // ps5_jit_offload off
  kWhyAlone,      // no other fiber ready on that CPU
  kWhyNoBlock,    // may not block here (global lock, IRQL >= 2)
  kWhys
};
static std::atomic<uint64_t> v_off_n{0}, v_off_ticks{0}, v_inl_n{0},
    v_inl_ticks{0}, v_inl_max{0}, v_off_max{0}, v_bulk_pauses{0};
static std::atomic<uint64_t> v_why[kWhys] = {};
static std::atomic<uint64_t> w_inl_max{0}, w_off_max{0}, w_n{0};

static void Max(std::atomic<uint64_t>& target, uint64_t value) {
  uint64_t prev = target.load(std::memory_order_relaxed);
  while (value > prev && !target.compare_exchange_weak(
                             prev, value, std::memory_order_relaxed)) {
  }
}

static inline void Touch(XThread::SchedulerLinks& l) {
  uint32_t e = g_epoch.load(std::memory_order_relaxed);
  if (l.x6c_epoch != e) {
    std::memcpy(l.x6c_snap, l.x6c_cur, sizeof(l.x6c_snap));
    l.x6c_jit_n_snap = l.x6c_jit_n;
    l.x6c_maxblk = 0;
    l.x6c_maxblk_handle = 0;
    l.x6c_maxblk_slot = 0;
    l.x6c_epoch = e;
  }
}
static inline void Add(XThread::SchedulerLinks& l, int slot, uint64_t t) {
  Touch(l);
  l.x6c_cur[slot] += t;
}

// JIT compile pool (16 MiB stacks: the optimizer passes recurse).
struct Job {
  bool (*fn)(void*);
  void* arg;
  bool ok;
  std::atomic<bool> done{false};
  object_ref<XEvent> ev;
  uint64_t queued;
};
static std::mutex p_lock;
static std::condition_variable p_cv;
static std::deque<Job*>* p_queue = new std::deque<Job*>();
static std::vector<std::unique_ptr<xe::threading::Thread>>* p_threads =
    new std::vector<std::unique_ptr<xe::threading::Thread>>();
static size_t p_busy = 0;
static std::mutex ev_lock;
static std::vector<object_ref<XEvent>>* ev_free =
    new std::vector<object_ref<XEvent>>();

static object_ref<XEvent> AcquireEvent(KernelState* ks) {
  {
    std::lock_guard<std::mutex> lock(ev_lock);
    if (!ev_free->empty()) {
      auto e = std::move(ev_free->back());
      ev_free->pop_back();
      return e;
    }
  }
  auto e = object_ref<XEvent>(new XEvent(ks, true));
  e->Initialize(false, false);
  e->set_signal_ring_quiet(true);
  return e;
}
static void ReleaseEvent(object_ref<XEvent> e) {
  e->Reset();
  std::lock_guard<std::mutex> lock(ev_lock);
  ev_free->push_back(std::move(e));
}

// Compile waits (X6cCompileWait): a waiting fiber parks on its own event, set
// by the next finished compile (EntryTable::MarkReady/MarkFailed); 5 ms
// backstop for a finish that landed between the caller's check and the park.
static std::mutex w_lock;
static std::vector<object_ref<XEvent>>* w_list =
    new std::vector<object_ref<XEvent>>();
static std::atomic<int> w_count{0};
static std::atomic<uint64_t> s_wait_backstops{0};

static void CompileDone() {
  if (!w_count.load(std::memory_order_acquire)) {
    return;
  }
  std::vector<object_ref<XEvent>> wake;
  {
    std::lock_guard<std::mutex> lock(w_lock);
    wake.swap(*w_list);
    w_count.store(0, std::memory_order_release);
  }
  for (auto& e : wake) {
    e->Set(0, false);
  }
}

static void PoolLoop() {
  std::unique_lock<std::mutex> lock(p_lock);
  while (true) {
    if (p_queue->empty()) {
      p_cv.wait(lock);
      continue;
    }
    Job* job = p_queue->front();
    p_queue->pop_front();
    ++p_busy;
    lock.unlock();
    Max(s_qmax, Clock::host_tick_count_raw() - job->queued);
    bool ok = job->fn(job->arg);
    // |job| lives on the waiting fiber's stack: nothing of it after |done|.
    object_ref<XEvent> ev = job->ev;
    job->ok = ok;
    job->done.store(true, std::memory_order_release);
    ev->Set(KernelState::kIoDiskIncrement, false);
    ev.reset();
    lock.lock();
    --p_busy;
  }
}

// JIT read-ahead (ps5_jit_ahead): when the JIT defines a function, the direct
// call targets (bl) in its code are translated on "Guest JIT ahead" threads
// (priority 720, under the guest CPUs), up to ps5_jit_ahead_depth calls deep,
// so a burst of new code is mostly compiled in parallel before the guest
// calls it (it then finds it ready, or waits for the running compile).
struct AheadJob {
  uint32_t address;
  uint8_t depth;
};
static std::mutex a_lock;
static std::condition_variable a_cv;
static std::deque<AheadJob>* a_queue = new std::deque<AheadJob>();
static std::unordered_set<uint32_t>* a_seen = new std::unordered_set<uint32_t>();
static std::vector<std::unique_ptr<xe::threading::Thread>>* a_threads =
    new std::vector<std::unique_ptr<xe::threading::Thread>>();
static thread_local int t_ahead_depth = 0;  // >0 on an ahead thread's compile
static std::atomic<uint64_t> s_ahead_queued{0}, s_ahead_done{0},
    s_ahead_ticks{0}, s_ahead_dropped{0};

// Bulk (ps5_jit_bulk): every function 5r's static discovery finds (Edge's
// PreanalyzeCode + CRT initializers + code pointers in data) that is
// neither in the way-3 pack nor compiled yet, translated by the same ahead
// threads whenever the read-ahead queue is empty, starting
// ps5_jit_bulk_delay_ms after the first guest swap. This is Edge's own early
// precompilation (5y took it off the start path), now in the background while
// the game shows its logos and loading screens. A warm launch finds the
// functions in the pack and queues next to nothing.
static std::deque<uint32_t>* b_queue = new std::deque<uint32_t>();
static std::atomic<uint64_t> s_bulk_done{0};

// XPS360 7y near bulk (ps5_7y_bulk_near): the bulk list goes by address on a
// first launch (no manifest yet), so a library a new thread starts using (NG2:
// the middle movie player's WMA Pro + WMV3 decoders) is reached tens of
// seconds later, and the thread compiles it inline, one first call after the
// other (2.0 ms per function, 46-127 functions in its first two frames). When
// a guest fiber's first-call compile defines a function, the bulk functions
// nearest to it (ps5_7y_bulk_near_kb above, a quarter of it below) go first,
// on up to ps5_7y_bulk_near_threads of the ahead threads, closest first: a
// library's functions sit together, so its next callees are ready before the
// thread calls them. These are not extra functions (the bulk would compile
// them anyway), only earlier; they ignore the 7v / 6h bulk caps, since a
// guest thread is about to need them. b_pending = the bulk entries not
// compiled yet (by address; the plain bulk skips what the near bulk took).
static std::set<uint32_t>* b_pending = new std::set<uint32_t>();
static std::atomic<uint32_t> g_near_addr{0};
static std::atomic<uint64_t> g_near_tick{0};
static int s_near_active = 0;  // under a_lock
static std::atomic<uint64_t> n_near{0}, w_near{0};
// Caller holds a_lock. The pending bulk function closest to the last guest
// first-call compile (0 = none in the window or no recent one).
static uint32_t NearPickLocked() {
  if (!cvars::ps5_7y_bulk_near || b_pending->empty() ||
      s_near_active >= int(cvars::ps5_7y_bulk_near_threads)) {
    return 0;
  }
  const uint64_t t = g_near_tick.load(std::memory_order_relaxed);
  if (!t || Clock::host_tick_count_raw() - t >
                uint64_t(g_tpus * 1000.0 * 250.0)) {  // 250 ms
    return 0;
  }
  const uint32_t a = g_near_addr.load(std::memory_order_relaxed);
  const uint32_t up = cvars::ps5_7y_bulk_near_kb * 1024u;
  const uint32_t down = up / 4;
  auto it = b_pending->lower_bound(a);
  uint32_t best = 0, best_d = UINT32_MAX;
  if (it != b_pending->end() && *it - a < up) {
    best = *it;
    best_d = *it - a;
  }
  if (it != b_pending->begin()) {
    auto lo = std::prev(it);
    if (a - *lo < down && a - *lo < best_d) {
      best = *lo;
    }
  }
  if (best) {
    b_pending->erase(best);
  }
  return best;
}

static void AheadLoop();
// Caller holds a_lock.
static void EnsureAheadThreadsLocked() {
  while (a_threads->size() < std::max<uint32_t>(1, cvars::ps5_jit_ahead_threads)) {
    xe::threading::Thread::CreationParameters params;
    params.stack_size = 16 * 1024 * 1024;
    params.initial_priority = 8;  // kBelowNormal = PS5 720 (5v2 table)
    auto thread = xe::threading::Thread::Create(params, []() { AheadLoop(); });
    thread->set_name(std::string("Guest JIT ahead ") +
                     std::to_string(a_threads->size()));
    a_threads->push_back(std::move(thread));
  }
}

// XPS360 cpn spec: app_ps5/way3_ps5.cc (ps5_cpn_spec_queue; one test when off).
extern "C" void XPS360Way3Spec(uint32_t address);

// XPS360 bjt: boot JIT off the guest threads (PROGRESS "bjt"). Gears of War
// fresh, boot logo frame: 1944 ms between swaps, 'Main XThread' compiled 1517
// new functions inline (1570.7 ms) - every one "alone on the CPU", so the 7v
// offload never applies (the fiber needs its own code; handing the compile to
// a pool thread only adds latency) and the offload pool stays at 1 thread.
// Meanwhile the bulk + 7y near bulk ran 4 threads in address order (11247
// functions in that frame), mostly not the code Main called next.
// - ps5_bjt_ahead: a guest fiber's first-call compile (demand) roots a walk of
//   its static call graph: the ahead threads scan the function for direct
//   calls (bl), tail branches out of it and lis/addi code pointers that the
//   bulk discovery knows, and compile them depth first (what the thread runs
//   next comes first, newest root first), ps5_bjt_depth calls deep, before
//   the near / plain bulk. Same JIT code as the bulk (speculative define);
//   functions it takes leave the bulk list, so nothing is compiled twice.
// - ps5_bjt_threads: extra "Guest JIT ahead boot" threads that only serve
//   that walk while the boot window is open.
// - ps5_bjt_bulk_cap (>= 0): in the window, while a guest fiber compiles, the
//   near + plain bulk run at most this many compiles (they compete with it
//   for the global lock and the code lock).
// - Window: from the scheduler start until the pacer says play for 3 s in a
//   row or ps5_bjt_boot_s; paused while the governor holds compiles or the
//   guest is busy. Sticky end: gameplay never sees the extra threads.
// - ps5_bjt_meter: "XPS360 bjt:" every 5 s in the window, "XPS360 bjt boot
//   end:" once: JIT ms on guest threads (inline / offloaded / waiting for
//   another thread's compile) vs off them (walk / near / bulk), per-function
//   x64 assemble cost on vs off the guest CPUs, walk hits and misses.
namespace bjt {
struct Item {
  uint32_t address;
  uint32_t end;    // scan items: past the last instruction (end_address + 4)
  uint8_t depth;
  bool scan;       // true = scan an already defined function for callees
};
static std::deque<Item>* q = new std::deque<Item>();  // under a_lock
static std::unordered_set<uint32_t>* seen =
    new std::unordered_set<uint32_t>();  // under a_lock
static std::vector<std::unique_ptr<xe::threading::Thread>>* threads =
    new std::vector<std::unique_ptr<xe::threading::Thread>>();
static std::atomic<xe::cpu::XexModule*> g_main{nullptr};
static std::atomic<bool> g_ended{false};
// Meter (launch totals while the window is open).
static std::atomic<uint64_t> m_inl_n{0}, m_inl_t{0}, m_inl_max{0}, m_off_n{0},
    m_off_t{0}, m_wait_n{0}, m_wait_t{0};
static std::atomic<uint64_t> m_ah_n[4] = {}, m_ah_t[4] = {};  // walk/near/bulk/read-ahead
static std::atomic<uint64_t> m_roots{0}, m_queued{0}, m_compiled{0},
    m_already{0}, m_dropped{0}, m_late{0}, m_unseen{0}, m_pauses{0},
    m_scanned{0};
static const char* const kAheadKind[4] = {"walk", "near", "bulk", "read-ahead"};

static bool Counting() {
  return cvars::ps5_bjt_meter && !g_ended.load(std::memory_order_relaxed);
}
// The walk / boot threads / bulk cap may act now.
static bool Active() {
  if (g_ended.load(std::memory_order_relaxed)) {
    return false;
  }
  const int ph = xps360_bg::phase.load(std::memory_order_relaxed);
  if (ph == 2 || ph == 3) {  // play / guest busy
    return false;
  }
  return !xps360_bg::gov_hold.load(std::memory_order_relaxed);
}
static void NoteAhead(int kind, uint64_t ticks) {
  if (!Counting()) {
    return;
  }
  m_ah_n[kind].fetch_add(1, std::memory_order_relaxed);
  m_ah_t[kind].fetch_add(ticks, std::memory_order_relaxed);
}

static void RunItem(const Item& item);
static void BootLoop() {
  std::unique_lock<std::mutex> lock(a_lock);
  while (true) {
    if (!q->empty() && Active()) {
      Item item = q->front();
      q->pop_front();
      if (!item.scan) {
        b_pending->erase(item.address);  // XPS360 7y near: the walk took it
      }
      lock.unlock();
      RunItem(item);
      if (cvars::ps5_7r_bulk_yield) {
        sched_yield();
      }
      lock.lock();
      continue;
    }
    a_cv.wait_for(lock, std::chrono::milliseconds(100));
  }
}
// Caller holds a_lock.
static void EnsureThreadsLocked() {
  EnsureAheadThreadsLocked();
  while (threads->size() < std::min<uint32_t>(16, cvars::ps5_bjt_threads)) {
    xe::threading::Thread::CreationParameters params;
    params.stack_size = 16 * 1024 * 1024;
    params.initial_priority = 8;
    auto thread = xe::threading::Thread::Create(params, []() { BootLoop(); });
    // "Guest JIT ahead" prefix: same priority rule as the ahead threads.
    thread->set_name(std::string("Guest JIT ahead boot ") +
                     std::to_string(threads->size()));
    threads->push_back(std::move(thread));
  }
}

// Callees of [start, end) in the main executable: direct calls (bl), tail
// branches out of the function and (ps5_bjt_ptrs) lis + addi / ori code
// pointers, the last two only when the bulk discovery lists the target.
// Queued depth first at the front (first callee next). No lock held on entry.
static void Scan(uint32_t start, uint32_t end, uint8_t depth) {
  xe::cpu::XexModule* xexmod = g_main.load(std::memory_order_acquire);
  if (!xexmod || !g_sched || end <= start || end - start > 256 * 1024 ||
      depth >= std::min<uint32_t>(16, cvars::ps5_bjt_depth)) {
    return;
  }
  auto* memory = g_sched->kernel_state()->memory();
  struct Cand {
    uint32_t target;
    bool need_listed;  // only when the bulk discovery lists it
  };
  Cand cands[128];
  int n = 0;
  uint32_t hi[32];
  uint32_t hi_valid = 0;
  const bool ptrs = cvars::ps5_bjt_ptrs;
  for (uint32_t pc = start; pc < end && n < 128; pc += 4) {
    const uint32_t insn =
        xe::load_and_swap<uint32_t>(memory->TranslateVirtual(pc));
    const uint32_t op = insn >> 26;
    if (op == 18 && !(insn & 2)) {  // b / bl, relative
      int32_t li = int32_t(insn & 0x03FFFFFC);
      if (li & 0x02000000) li -= 0x04000000;
      const uint32_t target = pc + uint32_t(li);
      if (target == start || !xexmod->ContainsAddress(target)) {
        continue;
      }
      if (insn & 1) {
        cands[n++] = Cand{target, false};
      } else if (target < start || target >= end) {
        cands[n++] = Cand{target, true};  // tail call out of the function
      }
      continue;
    }
    if (!ptrs) {
      continue;
    }
    const uint32_t rd = (insn >> 21) & 31, ra = (insn >> 16) & 31;
    if (op == 15 && ra == 0) {  // lis rd, hi
      hi[rd] = (insn & 0xFFFF) << 16;
      hi_valid |= 1u << rd;
    } else if (((op == 14 && ra != 0) || op == 24) &&
               ((hi_valid >> (op == 14 ? ra : rd)) & 1)) {
      // addi rd, ra, lo / ori ra, rs(rd field), lo
      const uint32_t base = hi[op == 14 ? ra : rd];
      const uint32_t target = op == 14 ? base + uint32_t(int32_t(int16_t(insn & 0xFFFF)))
                                       : base | (insn & 0xFFFF);
      if (target != start && (target & 3) == 0 &&
          xexmod->ContainsAddress(target)) {
        cands[n++] = Cand{target, true};
      }
    }
  }
  m_scanned.fetch_add(1, std::memory_order_relaxed);
  if (!n) {
    return;
  }
  bool posted = false;
  {
    std::lock_guard<std::mutex> lock(a_lock);
    const size_t cap = std::max<uint32_t>(64, cvars::ps5_bjt_queue_max);
    for (int i = n - 1; i >= 0; --i) {
      const uint32_t t = cands[i].target;
      if (cands[i].need_listed && !b_pending->count(t)) {
        continue;
      }
      if (!seen->insert(t).second) {
        continue;
      }
      q->push_front(Item{t, 0, uint8_t(depth + 1), false});
      m_queued.fetch_add(1, std::memory_order_relaxed);
      posted = true;
    }
    while (q->size() > cap) {
      seen->erase(q->back().address);
      q->pop_back();
      m_dropped.fetch_add(1, std::memory_order_relaxed);
    }
    if (posted) {
      EnsureThreadsLocked();
    }
  }
  if (posted) {
    a_cv.notify_all();
  }
}

static void RunItem(const Item& item) {
  if (item.scan) {
    Scan(item.address, item.end, item.depth);
    return;
  }
  auto* processor = g_sched->kernel_state()->processor();
  const uint64_t t0 = Clock::host_tick_count_raw();
  xe::cpu::Function* f = processor->QueryFunction(item.address);
  if (f) {
    m_already.fetch_add(1, std::memory_order_relaxed);
  } else {
    t_ahead_depth = std::max<int>(1, item.depth);
    // Speculative, as the bulk: not queued to way 3, not recorded as run.
    xe::cpu::xps360_6c_speculative = true;
    f = processor->ResolveFunction(item.address);
    xe::cpu::xps360_6c_speculative = false;
    XPS360Way3Spec(item.address);  // XPS360 cpn spec
    t_ahead_depth = 0;
    m_compiled.fetch_add(1, std::memory_order_relaxed);
    NoteAhead(0, Clock::host_tick_count_raw() - t0);
  }
  if (f && f->is_guest()) {
    auto* g = static_cast<xe::cpu::GuestFunction*>(f);
    if (g->has_end_address()) {
      Scan(item.address, g->end_address() + 4, item.depth);  // inclusive end
    }
  }
}

// A guest fiber's first-call compile defined |function| (guest CPU thread).
static void OnDemandDefined(xe::cpu::GuestFunction* function) {
  xe::cpu::XexModule* main = g_main.load(std::memory_order_acquire);
  if (!main || function->module() != main) {
    return;  // only the executable (it never unloads; fcr2)
  }
  const uint32_t a = function->address();
  if (Counting()) {
    std::lock_guard<std::mutex> lock(a_lock);
    if (seen->count(a)) {
      m_late.fetch_add(1, std::memory_order_relaxed);  // queued, not reached
    } else {
      m_unseen.fetch_add(1, std::memory_order_relaxed);  // not in the walk
    }
  }
  if (!cvars::ps5_bjt_ahead || !Active() || !function->has_end_address()) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(a_lock);
    seen->insert(a);
    q->push_front(Item{a, function->end_address() + 4, 0, true});
    m_roots.fetch_add(1, std::memory_order_relaxed);
    EnsureThreadsLocked();
  }
  a_cv.notify_all();
}

// Once a second (scheduler stats thread).
static void Second() {
  if (!cvars::ps5_bjt_meter && !cvars::ps5_bjt_ahead &&
      cvars::ps5_bjt_bulk_cap < 0) {
    return;
  }
  if (!g_main.load(std::memory_order_relaxed) && g_sched) {
    auto module = g_sched->kernel_state()->GetExecutableModule();
    if (module && module->xex_module()) {
      g_main.store(module->xex_module(), std::memory_order_release);
    }
  }
  if (g_ended.load(std::memory_order_relaxed)) {
    return;
  }
  static int play_s = 0, sec = 0;
  ++sec;
  const int ph = xps360_bg::phase.load(std::memory_order_relaxed);
  play_s = ph == 2 ? play_s + 1 : 0;
  const double tpms = g_tpus * 1000.0;
  const double t_s = (Clock::host_tick_count_raw() - g_start_tick) / (tpms * 1000.0);
  const char* why = nullptr;
  if (play_s >= 3) {
    why = "the pacer said play for 3 s";
  } else if (cvars::ps5_bjt_boot_s && t_s >= double(cvars::ps5_bjt_boot_s)) {
    why = "ps5_bjt_boot_s";
  }
  size_t qn, an_threads, bn_threads;
  {
    std::lock_guard<std::mutex> lock(a_lock);
    if (why) {
      g_ended.store(true, std::memory_order_relaxed);
      q->clear();  // what is left goes back to the plain bulk order
    }
    qn = q->size();
    an_threads = a_threads->size();
    bn_threads = threads->size();
  }
  if (!cvars::ps5_bjt_meter || (!why && sec % 5)) {
    return;
  }
  auto ms = [&](std::atomic<uint64_t>& v) { return v.load() / tpms; };
  const double inl = ms(m_inl_t), off = ms(m_off_t), wait = ms(m_wait_t);
  double ah = 0;
  std::string kinds;
  for (int k = 0; k < 4; ++k) {
    ah += ms(m_ah_t[k]);
    kinds += fmt::format("{}{} {} fns {:.1f} ms", k ? ", " : "", kAheadKind[k],
                         m_ah_n[k].load(), ms(m_ah_t[k]));
  }
  const uint64_t an0 = xps360_bjt::asm_n[0].load(), an1 = xps360_bjt::asm_n[1].load();
  const double guest_share = inl + off + ah > 0 ? 100.0 * inl / (inl + off + ah) : 0.0;
  XELOGI(
      "XPS360 bjt{}: {:.1f} s, phase {}{} | guest threads: inline {} fns {:.1f} "
      "ms (longest {:.2f}), offloaded {} fns {:.1f} ms, waits for another "
      "thread's compile {} ({:.1f} ms) | off the guest threads {:.1f} ms: {} | "
      "on guest CPUs {:.0f} % of boot JIT ms | x64 assemble ms/fn guest {:.3f} "
      "({}), other {:.3f} ({}) | walk: roots {}, scanned {}, queued {}, compiled "
      "{}, already done {}, dropped {}, left {}, threads {}+{} | guest first "
      "calls: queued but not reached {}, not in the walk {} | bulk cap pauses {}",
      why ? " boot end" : "", t_s, ph, why ? fmt::format(" ({})", why) : "",
      m_inl_n.load(), inl, ms(m_inl_max), m_off_n.load(), off, m_wait_n.load(),
      wait, ah, kinds, guest_share,
      an0 ? xps360_bjt::asm_ticks[0].load() / tpms / an0 : 0.0, an0,
      an1 ? xps360_bjt::asm_ticks[1].load() / tpms / an1 : 0.0, an1,
      m_roots.load(), m_scanned.load(), m_queued.load(), m_compiled.load(),
      m_already.load(), m_dropped.load(), qn, an_threads, bn_threads,
      m_late.load(), m_unseen.load(), m_pauses.load());
}
}  // namespace bjt

static void AheadLoop() {
  std::unique_lock<std::mutex> lock(a_lock);
  while (true) {
    AheadJob job;
    bool x6h_bulk_job = false;  // XPS360 6h bulk share
    bool x7y_near_job = false;  // XPS360 7y near
    uint32_t x7y_near = 0;
    if (!a_queue->empty()) {
      // Newest first: the code the guest reached last is what it runs next.
      job = a_queue->back();
      a_queue->pop_back();
    } else if (!bjt::q->empty() && bjt::Active()) {
      // XPS360 bjt walk: the call graph of a guest thread's first calls,
      // before the near / plain bulk.
      bjt::Item item = bjt::q->front();
      bjt::q->pop_front();
      if (!item.scan) {
        b_pending->erase(item.address);  // XPS360 7y near: the walk took it
      }
      lock.unlock();
      bjt::RunItem(item);
      if (cvars::ps5_7r_bulk_yield) {
        sched_yield();
      }
      lock.lock();
      continue;
    } else if (cvars::ps5_bjt_bulk_cap >= 0 && !b_pending->empty() &&
               g_demand_now.load(std::memory_order_relaxed) > 0 &&
               xps360_bg::bulk_active + s_near_active >=
                   cvars::ps5_bjt_bulk_cap &&
               bjt::Active()) {
      // XPS360 bjt cap: in the boot window, while a guest fiber compiles,
      // the near + plain bulk step back to ps5_bjt_bulk_cap compiles.
      if (bjt::Counting()) {
        bjt::m_pauses.fetch_add(1, std::memory_order_relaxed);
      }
      a_cv.wait_for(lock, std::chrono::milliseconds(1));
      continue;
    } else if ((x7y_near = NearPickLocked()) != 0) {
      // XPS360 7y: next to what a guest thread just needed (see b_pending).
      job = AheadJob{x7y_near,
                     uint8_t(std::min<uint32_t>(255, cvars::ps5_jit_ahead_depth))};
      x7y_near_job = true;
      ++s_near_active;
      s_bulk_done.fetch_add(1, std::memory_order_relaxed);
      n_near.fetch_add(1, std::memory_order_relaxed);
      w_near.fetch_add(1, std::memory_order_relaxed);
    } else if (!b_queue->empty() && !xps360_bg::BulkMayRun()) {
      // XPS360 6h: in play the bulk shares the background cap with way 3.
      a_cv.wait_for(lock, std::chrono::milliseconds(100));
      continue;
    } else if (!b_queue->empty() &&
               g_demand_now.load(std::memory_order_relaxed) > 0 &&
               xps360_bg::bulk_active + s_near_active >=  // XPS360 7y near
                   int(cvars::ps5_7v_bulk_demand_threads)) {
      // XPS360 7v: a guest fiber is compiling a function it needs now; the
      // speculative bulk steps back (between functions: no lock held here).
      v_bulk_pauses.fetch_add(1, std::memory_order_relaxed);
      a_cv.wait_for(lock, std::chrono::milliseconds(1));
      continue;
    } else if (!b_queue->empty()) {
      // Memory cap: the JIT code of the bulk comes out of flexible memory.
      if ((s_bulk_done.load(std::memory_order_relaxed) & 255) == 0 &&
          xps360_6c_flex_free_mib() < cvars::ps5_jit_bulk_min_free_mib) {
        XELOGW("XPS360 6c bulk: stopped with {} left, flexible memory {} MiB "
               "free (< ps5_jit_bulk_min_free_mib {})",
               b_queue->size(), xps360_6c_flex_free_mib(),
               uint32_t(cvars::ps5_jit_bulk_min_free_mib));
        b_queue->clear();
        b_pending->clear();  // XPS360 7y near
        continue;
      }
      job = AheadJob{b_queue->front(),
                     uint8_t(std::min<uint32_t>(255, cvars::ps5_jit_ahead_depth))};
      b_queue->pop_front();
      // XPS360 7y near: already taken (compiled early) by the near bulk.
      if (b_pending->erase(job.address) == 0) {
        continue;
      }
      s_bulk_done.fetch_add(1, std::memory_order_relaxed);
      x6h_bulk_job = true;  // XPS360 6h bulk count
      ++xps360_bg::bulk_active;
    } else {
      a_cv.wait(lock);
      continue;
    }
    lock.unlock();
    const uint64_t t0 = Clock::host_tick_count_raw();
    t_ahead_depth = job.depth;
    // Speculative: not queued to way 3, not recorded as executed.
    xe::cpu::xps360_6c_speculative = true;
    g_sched->kernel_state()->processor()->ResolveFunction(job.address);
    xe::cpu::xps360_6c_speculative = false;
    XPS360Way3Spec(job.address);  // XPS360 cpn spec
    t_ahead_depth = 0;
    s_ahead_done.fetch_add(1, std::memory_order_relaxed);
    s_ahead_ticks.fetch_add(Clock::host_tick_count_raw() - t0,
                            std::memory_order_relaxed);
    bjt::NoteAhead(x7y_near_job ? 1 : x6h_bulk_job ? 2 : 3,  // XPS360 bjt meter
                   Clock::host_tick_count_raw() - t0);
    // XPS360 7r: between functions, step aside for the other threads of the
    // same priority (FIFO has no time slicing; with 7o these threads share
    // the 5-CPU pool with Guest I/O, Kernel Dispatch, the presenter and the
    // pipeline threads - a 45 s bulk would otherwise keep 4 of its CPUs).
    if (cvars::ps5_7r_bulk_yield) {
      sched_yield();
    }
    lock.lock();
    if (x6h_bulk_job) {  // XPS360 6h bulk done
      --xps360_bg::bulk_active;
    }
    if (x7y_near_job) {  // XPS360 7y near done
      --s_near_active;
    }
  }
}

static void Defined(xe::cpu::GuestFunction* function) {
  // XPS360 7y near: a guest fiber's first-call compile (on a guest CPU's
  // dispatch thread, inline or back from the offload pool; not an ahead /
  // bulk compile) points the near bulk at its address.
  if (cvars::ps5_7y_bulk_near && g_sched && t_current_cpu >= 0 &&
      !t_ahead_depth && !xe::cpu::xps360_6c_speculative) {
    const uint32_t a = function->address();
    const uint64_t now = Clock::host_tick_count_raw();
    const uint32_t prev = g_near_addr.exchange(a, std::memory_order_relaxed);
    const uint64_t prev_t = g_near_tick.exchange(now, std::memory_order_relaxed);
    // Wake the ahead threads only when the spot moved or had gone cold.
    if ((prev >> 16) != (a >> 16) ||
        now - prev_t > uint64_t(g_tpus * 1000.0 * 250.0)) {
      a_cv.notify_all();
    }
  }
  // XPS360 bjt: a guest fiber's first-call compile roots the boot walk.
  if ((cvars::ps5_bjt_ahead || cvars::ps5_bjt_meter) && g_sched &&
      t_current_cpu >= 0 && !t_ahead_depth && !xe::cpu::xps360_6c_speculative) {
    bjt::OnDemandDefined(function);
  }
  if (!cvars::ps5_jit_ahead || !g_sched || !function->has_end_address() ||
      !g_swapped.load(std::memory_order_relaxed)) {
    return;
  }
  const int depth = t_ahead_depth + 1;
  if (depth > int(cvars::ps5_jit_ahead_depth)) {
    return;
  }
  auto* xexmod = dynamic_cast<xe::cpu::XexModule*>(function->module());
  if (!xexmod) {
    return;
  }
  auto* processor = g_sched->kernel_state()->processor();
  auto* memory = g_sched->kernel_state()->memory();
  const uint32_t start = function->address();
  const uint32_t end = function->end_address();
  if (end <= start || end - start > 256 * 1024) {
    return;
  }
  uint32_t targets[64];
  int n = 0;
  for (uint32_t pc = start; pc < end && n < 64; pc += 4) {
    const uint32_t insn =
        xe::load_and_swap<uint32_t>(memory->TranslateVirtual(pc));
    // bl (opcode 18, AA = 0, LK = 1): a direct call.
    if ((insn >> 26) != 18 || (insn & 3) != 1) {
      continue;
    }
    int32_t li = int32_t(insn & 0x03FFFFFC);
    if (li & 0x02000000) li -= 0x04000000;
    const uint32_t target = pc + uint32_t(li);
    if (target == start || !xexmod->ContainsAddress(target)) {
      continue;
    }
    // Already compiled (outside a_lock: this takes the global lock).
    if (processor->QueryFunction(target)) {
      continue;
    }
    targets[n++] = target;
  }
  if (!n) {
    return;
  }
  bool posted = false;
  {
    std::lock_guard<std::mutex> lock(a_lock);
    for (int i = 0; i < n; ++i) {
      if (a_queue->size() >= 20000) {
        s_ahead_dropped.fetch_add(1, std::memory_order_relaxed);
        break;
      }
      if (!a_seen->insert(targets[i]).second) {
        continue;
      }
      a_queue->push_back(AheadJob{targets[i], uint8_t(depth)});
      s_ahead_queued.fetch_add(1, std::memory_order_relaxed);
      posted = true;
    }
    if (posted) {
      EnsureAheadThreadsLocked();
    }
  }
  if (posted) {
    a_cv.notify_all();
  }
}

// Order: the manifest's functions first (hot first, by calls) when it has
// any, then breadth-first over direct calls (bl) from the entry point (what
// the game's start-up reaches first), then the rest by address.
static std::vector<uint32_t> BulkOrder(xe::cpu::XexModule* xexmod,
                                       uint32_t entry,
                                       const std::vector<uint32_t>& want,
                                       size_t* from_manifest,
                                       size_t* from_entry) {
  std::vector<uint32_t> sorted(want);
  std::sort(sorted.begin(), sorted.end());
  sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
  std::vector<uint8_t> taken(sorted.size(), 0);
  std::vector<uint32_t> order;
  order.reserve(sorted.size());
  auto index_of = [&](uint32_t address) -> int64_t {
    auto it = std::lower_bound(sorted.begin(), sorted.end(), address);
    return (it != sorted.end() && *it == address) ? int64_t(it - sorted.begin())
                                                  : -1;
  };
  for (uint32_t address : xps360_6c_manifest_order()) {
    int64_t i = index_of(address);
    if (i >= 0 && !taken[i]) {
      taken[i] = 1;
      order.push_back(address);
    }
  }
  *from_manifest = order.size();
  // Function extents: up to the next discovered start (64 KiB at most).
  std::vector<uint32_t> all;
  {
    std::string unused;
    all = xexmod->Xps360DiscoverFunctions(&unused);
    std::sort(all.begin(), all.end());
  }
  auto* memory = g_sched->kernel_state()->memory();
  std::deque<uint32_t> bfs;
  std::unordered_set<uint32_t> visited;
  bfs.push_back(entry);
  visited.insert(entry);
  const size_t before = order.size();
  while (!bfs.empty()) {
    const uint32_t start = bfs.front();
    bfs.pop_front();
    int64_t i = index_of(start);
    if (i >= 0 && !taken[i]) {
      taken[i] = 1;
      order.push_back(start);
    }
    auto next = std::upper_bound(all.begin(), all.end(), start);
    uint32_t end = next != all.end() ? *next : start + 4;
    end = std::min<uint32_t>(end, start + 64 * 1024);
    for (uint32_t pc = start; pc < end; pc += 4) {
      if (!xexmod->ContainsAddress(pc)) break;
      const uint32_t insn =
          xe::load_and_swap<uint32_t>(memory->TranslateVirtual(pc));
      if ((insn >> 26) != 18 || (insn & 3) != 1) continue;
      int32_t li = int32_t(insn & 0x03FFFFFC);
      if (li & 0x02000000) li -= 0x04000000;
      const uint32_t target = pc + uint32_t(li);
      if (xexmod->ContainsAddress(target) && visited.insert(target).second) {
        bfs.push_back(target);
      }
    }
  }
  *from_entry = order.size() - before;
  for (size_t i = 0; i < sorted.size(); ++i) {
    if (!taken[i]) order.push_back(sorted[i]);
  }
  return order;
}

static void BulkStart() {
  // Start as soon as the AOT pass has decided the pack (so pack functions are
  // skipped) - no fixed delay after a frame. Its own thread, priority 720:
  // nothing on the start path waits for it.
  const uint64_t t_wait = Clock::host_tick_count_raw();
  for (int i = 0; i < 1500 && !xps360_6c_aot_ready(); ++i) {
    xe::threading::Sleep(std::chrono::milliseconds(10));
  }
  const double waited_ms =
      (Clock::host_tick_count_raw() - t_wait) / (g_tpus * 1000.0);
  if (cvars::ps5_jit_bulk_delay_ms) {
    xe::threading::Sleep(std::chrono::milliseconds(cvars::ps5_jit_bulk_delay_ms));
  }
  auto module = g_sched->kernel_state()->GetExecutableModule();
  xe::cpu::XexModule* xexmod = module ? module->xex_module() : nullptr;
  if (!xexmod) {
    XELOGI("XPS360 6c bulk: no executable module");
    return;
  }
  bjt::g_main.store(xexmod, std::memory_order_release);  // XPS360 bjt main
  auto* processor = g_sched->kernel_state()->processor();
  const uint64_t t0 = Clock::host_tick_count_raw();
  std::string summary;
  std::vector<uint32_t> found = xexmod->Xps360DiscoverFunctions(&summary);
  size_t in_pack = 0, compiled = 0, outside = 0;
  std::vector<uint32_t> want;
  want.reserve(found.size());
  for (uint32_t address : found) {
    if (!xexmod->ContainsAddress(address)) {
      ++outside;
    } else if (!cvars::ps5_jit_bulk_ignore_pack &&
               xps360_6c_way3_cache_has(address)) {
      ++in_pack;
    } else if (processor->QueryFunction(address)) {
      ++compiled;
    } else {
      want.push_back(address);
    }
  }
  // The list is ready; the compiles start with the game's first frame.
  while (!g_swapped.load(std::memory_order_acquire)) {
    xe::threading::Sleep(std::chrono::milliseconds(20));
  }
  size_t from_manifest = 0, from_entry = 0;
  std::vector<uint32_t> order = BulkOrder(xexmod, module->entry_point(), want,
                                          &from_manifest, &from_entry);
  size_t queued = 0;
  {
    std::lock_guard<std::mutex> lock(a_lock);
    for (uint32_t address : order) {
      if (queued >= cvars::ps5_jit_bulk_max) break;
      if (a_seen->insert(address).second) {
        b_queue->push_back(address);
        b_pending->insert(address);  // XPS360 7y near
        ++queued;
      }
    }
    if (queued) {
      EnsureAheadThreadsLocked();
    }
  }
  a_cv.notify_all();
  XELOGI(
      "XPS360 6c bulk: started {:.0f} ms after the guest scheduler (waited "
      "{:.0f} ms for the AOT pass); {} functions discovered + ordered in {:.0f} "
      "ms ({}); {} queued for the JIT in the background ({} by the manifest, "
      "{} reached from the entry point {:08X}, the rest by address), {} in "
      "the way-3 pack{}, {} already compiled, {} outside the module (cap {}, "
      "stops under {} MiB flexible memory free)",
      (Clock::host_tick_count_raw() - g_start_tick) / (g_tpus * 1000.0),
      waited_ms, found.size(),
      (Clock::host_tick_count_raw() - t0) / (g_tpus * 1000.0), summary, queued,
      from_manifest, from_entry, module->entry_point(), in_pack,
      cvars::ps5_jit_bulk_ignore_pack ? " (ignored: ps5_jit_bulk_ignore_pack)"
                                      : "",
      compiled, outside, uint32_t(cvars::ps5_jit_bulk_max),
      uint32_t(cvars::ps5_jit_bulk_min_free_mib));
}

static void Post(Job* job) {
  {
    std::lock_guard<std::mutex> lock(p_lock);
    p_queue->push_back(job);
    if (p_busy + p_queue->size() > p_threads->size() &&
        p_threads->size() <
            std::max<uint32_t>(1, cvars::ps5_jit_offload_threads)) {
      xe::threading::Thread::CreationParameters params;
      params.stack_size = 16 * 1024 * 1024;
      auto thread = xe::threading::Thread::Create(params, []() {
        PoolLoop();
      });
      thread->set_name(std::string("Guest JIT ") +
                       std::to_string(p_threads->size()));
      p_threads->push_back(std::move(thread));
    }
  }
  p_cv.notify_one();
}
}  // namespace x6c

// True when this fiber may give up its CPU here: what the preemption
// safepoint requires (no global lock; PASSIVE/APC level in kernel mode).
bool GuestScheduler::X6cMayBlock(XThread* self) {
  if (!x6c::g_sched || t_current_cpu < 0 || x6c::g_sched->shutting_down() ||
      xe::global_critical_region::is_held_by_current_thread()) {
    return false;
  }
  auto* context = self->thread_state() ? self->thread_state()->context()
                                       : nullptr;
  if (!context) {
    return false;
  }
  const bool in_user_code =
      self->user_mode() && self->user_mode()->in_user_code;
  if (!in_user_code) {
    auto* kpcr = context->TranslateVirtualGPR<X_KPCR*>(context->r[13]);
    if (!kpcr || kpcr->current_irql >= 2) {
      return false;
    }
  }
  return true;
}

bool GuestScheduler::X6cRunDefine(bool (*fn)(void*), void* arg) {
  const bool stats = cvars::ps5_6c_stats;
  const uint64_t t0 = Clock::host_tick_count_raw();
  XThread* self = enabled() ? XThread::GetCurrentFiberThread() : nullptr;
  // XPS360 7v: a compile on a guest CPU = a demand compile (the fiber needs
  // the function now); the bulk steps back while one is in flight.
  const int on_cpu = t_current_cpu;
  const bool demand = self && on_cpu >= 0 && x6c::g_sched;
  if (demand) {
    x6c::g_demand_now.fetch_add(1, std::memory_order_relaxed);
  }
  // Only when another fiber is ready on this CPU: alone, the handoff would
  // just add latency (a start-up compiling on one thread).
  // (ps5_7v_offload_always: also when alone.)
  const bool others_ready =
      demand && x6c::g_sched->cpus_[on_cpu].ready_summary.load(
                    std::memory_order_relaxed) != 0;
  int why = x6c::kWhyOff;
  bool off = false;
  if (demand && cvars::ps5_jit_offload) {
    if (!others_ready && !cvars::ps5_7v_offload_always) {
      why = x6c::kWhyAlone;
    } else if (!X6cMayBlock(self)) {
      why = x6c::kWhyNoBlock;
    } else {
      off = true;
    }
  }
  bool ok;
  if (off) {
    auto& l = self->scheduler_links();
    const uint8_t prev = l.x6c_in;
    l.x6c_in = 1;
    const bool user = self->user_mode() && self->user_mode()->in_user_code;
    if (user) {
      self->SaveInterruptedUserCr();
    }
    x6c::Job job;
    job.fn = fn;
    job.arg = arg;
    job.ok = false;
    job.ev = x6c::AcquireEvent(self->kernel_state());
    job.queued = Clock::host_tick_count_raw();
    x6c::Post(&job);
    x6c::g_off_now.fetch_add(1, std::memory_order_relaxed);  // XPS360 6m
    while (!job.done.load(std::memory_order_acquire)) {
      X_STATUS status = job.ev->Wait(0, 1, 0, nullptr, false);
      if (status != X_STATUS_SUCCESS) {
        x6c::g_sched->BlockCurrentThread(0, 0, false, false);
      }
    }
    x6c::g_off_now.fetch_sub(1, std::memory_order_relaxed);  // XPS360 6m
    ok = job.ok;
    x6c::ReleaseEvent(std::move(job.ev));
    if (user) {
      self->RestoreInterruptedUserCr();
    }
    l.x6c_in = prev;
  } else {
    // XPS360 bjt stage meter: an inline compile on a guest CPU.
    const bool bjt_stage =
        demand && xps360_bjt::stage_on.load(std::memory_order_relaxed);
    if (bjt_stage) {
      xps360_bjt::on_guest = true;
    }
    ok = fn(arg);
    if (bjt_stage) {
      xps360_bjt::on_guest = false;
    }
  }
  if (demand) {
    x6c::g_demand_now.fetch_sub(1, std::memory_order_relaxed);
    // XPS360 7v counters (always: two atomics per compile).
    const uint64_t d = Clock::host_tick_count_raw() - t0;
    if (x6c::bjt::Counting()) {  // XPS360 bjt meter
      if (off) {
        x6c::bjt::m_off_n.fetch_add(1, std::memory_order_relaxed);
        x6c::bjt::m_off_t.fetch_add(d, std::memory_order_relaxed);
      } else {
        x6c::bjt::m_inl_n.fetch_add(1, std::memory_order_relaxed);
        x6c::bjt::m_inl_t.fetch_add(d, std::memory_order_relaxed);
        x6c::Max(x6c::bjt::m_inl_max, d);
      }
    }
    x6c::w_n.fetch_add(1, std::memory_order_relaxed);
    if (off) {
      x6c::v_off_n.fetch_add(1, std::memory_order_relaxed);
      x6c::v_off_ticks.fetch_add(d, std::memory_order_relaxed);
      x6c::Max(x6c::v_off_max, d);
      x6c::Max(x6c::w_off_max, d);
    } else {
      x6c::v_inl_n.fetch_add(1, std::memory_order_relaxed);
      x6c::v_inl_ticks.fetch_add(d, std::memory_order_relaxed);
      x6c::v_why[why].fetch_add(1, std::memory_order_relaxed);
      x6c::Max(x6c::v_inl_max, d);
      x6c::Max(x6c::w_inl_max, d);
      x6c::Max(x6c::f_inl_max, d);
      x6c::s_inl_n.fetch_add(1, std::memory_order_relaxed);
      x6c::Max(x6c::s_inl_max, d);
      if (others_ready) {
        x6c::s_inl_ready.fetch_add(1, std::memory_order_relaxed);
      }
    }
  }
  if (stats) {
    const uint64_t d = Clock::host_tick_count_raw() - t0;
    x6c::s_n.fetch_add(1, std::memory_order_relaxed);
    x6c::s_ticks.fetch_add(d, std::memory_order_relaxed);
    x6c::Max(x6c::s_max, d);
    x6c::t_n.fetch_add(1, std::memory_order_relaxed);
    x6c::t_ticks.fetch_add(d, std::memory_order_relaxed);
    if (off) {
      x6c::s_off.fetch_add(1, std::memory_order_relaxed);
      x6c::t_off.fetch_add(1, std::memory_order_relaxed);
    }
    const int cpu = t_current_cpu >= 0 && t_current_cpu < 6 ? t_current_cpu
                                                            : 6;
    x6c::s_cpu[cpu].fetch_add(d, std::memory_order_relaxed);
    if (self) {
      auto& l = self->scheduler_links();
      x6c::Touch(l);
      ++l.x6c_jit_n;
      if (!off) {
        l.x6c_cur[x6c::kJitInline] += d;
      }
    }
  }
  return ok;
}

void GuestScheduler::X6cCompileWait(int kind) {
  const uint64_t t0 = Clock::host_tick_count_raw();
  XThread* self = enabled() ? XThread::GetCurrentFiberThread() : nullptr;
  if (self && cvars::ps5_jit_offload && X6cMayBlock(self)) {
    // Park until a compile finishes instead of holding the CPU in a host
    // sleep loop: the compile runs elsewhere (another CPU or the JIT pool).
    auto& l = self->scheduler_links();
    const uint8_t prev = l.x6c_in;
    l.x6c_in = 1;
    const bool user = self->user_mode() && self->user_mode()->in_user_code;
    if (user) {
      self->SaveInterruptedUserCr();
    }
    auto ev = x6c::AcquireEvent(self->kernel_state());
    {
      std::lock_guard<std::mutex> lock(x6c::w_lock);
      x6c::w_list->push_back(ev);
      x6c::w_count.store(int(x6c::w_list->size()), std::memory_order_release);
    }
    uint64_t timeout = uint64_t(-50000LL);  // 5 ms, 100 ns units, relative
    if (ev->Wait(0, 1, 0, &timeout, false) != X_STATUS_SUCCESS) {
      x6c::s_wait_backstops.fetch_add(1, std::memory_order_relaxed);
    }
    {
      std::lock_guard<std::mutex> lock(x6c::w_lock);
      auto it = std::find_if(
          x6c::w_list->begin(), x6c::w_list->end(),
          [&](const object_ref<XEvent>& e) { return e.get() == ev.get(); });
      if (it != x6c::w_list->end()) {
        x6c::w_list->erase(it);
        x6c::w_count.store(int(x6c::w_list->size()), std::memory_order_release);
      }
    }
    x6c::ReleaseEvent(std::move(ev));
    if (user) {
      self->RestoreInterruptedUserCr();
    }
    l.x6c_in = prev;
  } else {
    xe::threading::Sleep(std::chrono::microseconds(kind ? 100 : 10));
  }
  if (self && t_current_cpu >= 0 && x6c::bjt::Counting()) {  // XPS360 bjt meter
    x6c::bjt::m_wait_n.fetch_add(1, std::memory_order_relaxed);
    x6c::bjt::m_wait_t.fetch_add(Clock::host_tick_count_raw() - t0,
                                 std::memory_order_relaxed);
  }
  if (cvars::ps5_6c_stats) {
    const uint64_t d = Clock::host_tick_count_raw() - t0;
    x6c::s_wait_n.fetch_add(1, std::memory_order_relaxed);
    x6c::s_wait_ticks.fetch_add(d, std::memory_order_relaxed);
    x6c::t_wait_ticks.fetch_add(d, std::memory_order_relaxed);
  }
}

void GuestScheduler::X6cStart() {
  x6c::g_sched = this;
  x6c::g_tpus = ticks_per_us_ > 0.0 ? ticks_per_us_ : 1.0;
  xe::cpu::xps360_6c_define_runner = &GuestScheduler::X6cRunDefine;
  xe::cpu::xps360_6c_compile_wait = &GuestScheduler::X6cCompileWait;
  xe::cpu::xps360_6c_defined_hook = &x6c::Defined;
  xe::cpu::xps360_6c_compile_done = &x6c::CompileDone;
  x6c::g_start_tick = Clock::host_tick_count_raw();
  if (cvars::ps5_jit_bulk) {
    auto thread = xe::threading::Thread::Create({}, []() { x6c::BulkStart(); });
    if (thread) {
      thread->set_name("Guest JIT bulk start");
      thread.release();  // ends by itself
    }
  }
  XELOGI(
      "XPS360 6c: guest time accounting {}, JIT compiles off the guest CPUs "
      "{} ({} threads), JIT read-ahead {} (depth {}, {} threads), slow guest "
      "frame report over {} ms",
      cvars::ps5_6c_stats ? "on" : "off",
      cvars::ps5_jit_offload ? "on" : "off",
      uint32_t(cvars::ps5_jit_offload_threads),
      cvars::ps5_jit_ahead ? "on" : "off",
      uint32_t(cvars::ps5_jit_ahead_depth),
      uint32_t(cvars::ps5_jit_ahead_threads),
      uint32_t(cvars::ps5_6c_slow_ms));
  XELOGI(
      "XPS360 7v: JIT compiles off the guest CPUs {} ({}; ps5_jit_offload), "
      "bulk compiles while a guest fiber compiles: at most {} "
      "(ps5_7v_bulk_demand_threads)",
      cvars::ps5_jit_offload ? "ON" : "off",
      cvars::ps5_7v_offload_always ? "always"
                                   : "when another fiber is ready on that CPU",
      uint32_t(cvars::ps5_7v_bulk_demand_threads));
  // XPS360 bjt start line.
  xps360_bjt::stage_on.store(cvars::ps5_bjt_meter, std::memory_order_relaxed);
  XELOGI(
      "XPS360 bjt: boot JIT meter {}, call-graph walk of guest first calls {} "
      "(depth {}, code pointers {}, queue max {}), boot-only threads {}, near + "
      "bulk while a guest compiles {}; window: until the pacer says play for "
      "3 s{} (paused in play / guest busy / governor hold)",
      cvars::ps5_bjt_meter ? "ON" : "off", cvars::ps5_bjt_ahead ? "ON" : "off",
      uint32_t(cvars::ps5_bjt_depth), cvars::ps5_bjt_ptrs ? "on" : "off",
      uint32_t(cvars::ps5_bjt_queue_max), uint32_t(cvars::ps5_bjt_threads),
      cvars::ps5_bjt_bulk_cap >= 0
          ? fmt::format("at most {}", int(cvars::ps5_bjt_bulk_cap))
          : std::string("unchanged"),
      cvars::ps5_bjt_boot_s
          ? fmt::format(" or {} s", uint32_t(cvars::ps5_bjt_boot_s))
          : std::string());
}

int GuestScheduler::X6cBlockSlot(XThread* self) {
  auto& l = self->scheduler_links();
  if (l.x6c_in == 1) return x6c::kJit;
  if (l.x6c_in == 2) return x6c::kIo;
  switch (static_cast<XThread::CooperativeWaitKind>(l.wait_kind)) {
    case XThread::CooperativeWaitKind::kDelay:
      return x6c::kDelay;
    case XThread::CooperativeWaitKind::kFence:
      return x6c::kFence;
    case XThread::CooperativeWaitKind::kMultiAny:
    case XThread::CooperativeWaitKind::kMultiAll:
      return x6c::kMulti;
    default:
      break;
  }
  XObject* object = self->cooperative_wait_object();
  if (object) {
    switch (object->type()) {
      case XObject::Type::Event:
        return x6c::kEvent;
      case XObject::Type::Semaphore:
        return x6c::kSem;
      case XObject::Type::Mutant:
        return x6c::kMutant;
      default:
        break;
    }
  }
  return x6c::kOther;
}

void GuestScheduler::X6cNoteBlock(XThread* self, int slot, uint64_t t0) {
  auto& l = self->scheduler_links();
  const uint64_t now = Clock::host_tick_count_raw();
  uint64_t d = now - t0;
  d = d > l.x6c_last_ready ? d - l.x6c_last_ready : 0;
  x6c::Add(l, slot, d);
  if (d > l.x6c_maxblk) {
    l.x6c_maxblk = d;
    l.x6c_maxblk_handle = l.wait_handle_count ? l.wait_handles[0] : 0;
    l.x6c_maxblk_slot = uint8_t(slot);
  }
}

void GuestScheduler::X6cReportSecond() {
  x6c::bjt::Second();  // XPS360 bjt
  if (!cvars::ps5_6c_stats) {
    return;
  }
  auto take = [](std::atomic<uint64_t>& v) {
    return v.exchange(0, std::memory_order_relaxed);
  };
  const double tpms = x6c::g_tpus * 1000.0;
  uint64_t n = take(x6c::s_n), ticks = take(x6c::s_ticks);
  uint64_t mx = take(x6c::s_max), off = take(x6c::s_off);
  uint64_t wn = take(x6c::s_wait_n), wt = take(x6c::s_wait_ticks);
  uint64_t qmax = take(x6c::s_qmax);
  uint64_t cpu[7];
  for (int i = 0; i < 7; ++i) cpu[i] = take(x6c::s_cpu[i]);
  size_t threads;
  {
    std::lock_guard<std::mutex> lock(x6c::p_lock);
    threads = x6c::p_threads->size();
  }
  XELOGI(
      "XPS360 6c jit: {} functions translated in {:.1f} ms (longest {:.2f} "
      "ms), {} off the guest CPUs (pool {} threads, queued max {:.2f} ms); "
      "per guest CPU ms {:.1f} {:.1f} {:.1f} {:.1f} {:.1f} {:.1f}, other "
      "threads {:.1f}; waits for another thread's compile {} ({:.1f} ms, {} "
      "woke by the 5 ms backstop); 7v: inline on guest CPUs {} (longest "
      "{:.2f} ms, {} with another fiber ready)",
      n, ticks / tpms, mx / tpms, off, threads, qmax / tpms, cpu[0] / tpms,
      cpu[1] / tpms, cpu[2] / tpms, cpu[3] / tpms, cpu[4] / tpms,
      cpu[5] / tpms, cpu[6] / tpms, wn, wt / tpms,
      take(x6c::s_wait_backstops), take(x6c::s_inl_n),
      take(x6c::s_inl_max) / tpms, take(x6c::s_inl_ready));
  // XPS360 7v: launch totals every 10 s (only when guest fibers compiled).
  static uint32_t v_tick = 0;
  if (++v_tick >= 10) {
    v_tick = 0;
    if (take(x6c::w_n)) {
      const uint64_t on = x6c::v_off_n.load(), in = x6c::v_inl_n.load();
      XELOGI(
          "XPS360 7v jit offload: launch: {} guest compiles off the guest CPUs "
          "({:.1f} ms, longest wait {:.2f} ms), {} inline ({:.1f} ms; alone "
          "on the CPU {}, may not block {}, offload off {}), longest inline "
          "stall on a guest CPU {:.2f} ms; last 10 s: longest inline {:.2f} "
          "ms, longest offloaded {:.2f} ms; bulk paused for guest compiles {}",
          on, x6c::v_off_ticks.load() / tpms, x6c::v_off_max.load() / tpms,
          in, x6c::v_inl_ticks.load() / tpms,
          x6c::v_why[x6c::kWhyAlone].load(),
          x6c::v_why[x6c::kWhyNoBlock].load(),
          x6c::v_why[x6c::kWhyOff].load(), x6c::v_inl_max.load() / tpms,
          take(x6c::w_inl_max) / tpms, take(x6c::w_off_max) / tpms,
          x6c::v_bulk_pauses.load());
    }
  }
  if (cvars::ps5_jit_ahead) {
    size_t backlog, bulk_left;
    {
      std::lock_guard<std::mutex> lock(x6c::a_lock);
      backlog = x6c::a_queue->size();
      bulk_left = x6c::b_queue->size();
    }
    XELOGI(
        "XPS360 6c ahead: {} callees queued, {} resolved incl. {} bulk "
        "({:.1f} ms on the ahead threads), backlog {}, bulk left {}, dropped {}",
        take(x6c::s_ahead_queued), take(x6c::s_ahead_done),
        take(x6c::s_bulk_done), take(x6c::s_ahead_ticks) / tpms, backlog,
        bulk_left, take(x6c::s_ahead_dropped));
  }
}

void GuestScheduler::X6cOnSwap() {
  if (!x6c::g_sched) {
    return;
  }
  x6c::g_swapped.store(true, std::memory_order_release);
  if (xps360_stats::dtg_meter_on.load(std::memory_order_relaxed)) {
    // XPS360 dt-g: the host thread running the swapping guest CPU - its own
    // CPU time and context switches since its last swap (involuntary =
    // another host thread took its core), for the GPU thread's stutter line.
    thread_local uint64_t dtg_prev[4] = {};
    thread_local bool dtg_have = false;
    uint64_t u[4];
    if (xps360_stats::Usage(false, u)) {
      if (dtg_have) {
        xps360_stats::Add(xps360_stats::dtg_swap_cpu_us,
                          (u[0] + u[1]) - (dtg_prev[0] + dtg_prev[1]));
        xps360_stats::Add(xps360_stats::dtg_swap_ivcsw, u[2] - dtg_prev[2]);
        xps360_stats::Add(xps360_stats::dtg_swap_vcsw, u[3] - dtg_prev[3]);
      }
      dtg_have = true;
      for (int k = 0; k < 4; ++k) dtg_prev[k] = u[k];
    }
  }
  if (!cvars::ps5_6c_stats) {
    return;
  }
  static std::atomic<uint64_t> last{0};
  static uint64_t base_n = 0, base_ticks = 0, base_off = 0, base_wait = 0;
  static uint64_t reports_window = 0, reports_in_window = 0;
  const uint64_t now = Clock::host_tick_count_raw();
  const uint64_t prev = last.exchange(now);
  const double tpms = x6c::g_tpus * 1000.0;
  const uint64_t cur_n = x6c::t_n.load(), cur_ticks = x6c::t_ticks.load();
  const uint64_t cur_off = x6c::t_off.load();
  const uint64_t cur_wait = x6c::t_wait_ticks.load();
  // XPS360 7v: longest inline compile on a guest CPU in this swap interval.
  x6c::f_inl_frame = x6c::f_inl_max.exchange(0, std::memory_order_relaxed);
  if (prev &&now - prev >= uint64_t(cvars::ps5_6c_slow_ms * tpms)) {
    const uint64_t second = uint64_t(now / (tpms * 1000.0));
    if (second != reports_window) {
      reports_window = second;
      reports_in_window = 0;
    }
    if (++reports_in_window <= 10) {
      X6cReport(now - prev, now, cur_n - base_n, cur_ticks - base_ticks,
                cur_off - base_off, cur_wait - base_wait);
    }
  }
  base_n = cur_n;
  base_ticks = cur_ticks;
  base_off = cur_off;
  base_wait = cur_wait;
  x6c::g_epoch.fetch_add(1, std::memory_order_relaxed);
}

void GuestScheduler::X6cReport(uint64_t dt, uint64_t now, uint64_t jit_n,
                               uint64_t jit_ticks, uint64_t jit_off,
                               uint64_t wait_ticks) {
  struct Row {
    std::string name;
    uint32_t tid;
    int cpu;
    uint64_t s[x6c::kSlots];
    uint32_t jn;
    uint64_t maxblk;
    uint32_t maxh;
    int maxk;
    bool me;
    uint64_t busy() const { return s[x6c::kRun] + s[x6c::kJit]; }
  };
  std::vector<Row> rows;
  rows.reserve(160);
  XThread* me = XThread::GetCurrentThread();
  const uint32_t e = x6c::g_epoch.load(std::memory_order_relaxed);
  {
    Xps360AllGuard lock(this);
    auto visit = [&](XThread* t, int cpu_index) {
      if (!t || rows.size() >= 512) return;
      auto& l = t->scheduler_links();
      Row r{};
      r.name = t->thread_name();
      r.tid = t->thread_id();
      r.cpu = cpu_index;
      r.me = t == me;
      if (l.x6c_epoch == e) {
        for (int i = 0; i < x6c::kSlots; ++i) {
          r.s[i] = l.x6c_cur[i] - l.x6c_snap[i];
        }
        r.jn = l.x6c_jit_n - l.x6c_jit_n_snap;
        r.maxblk = l.x6c_maxblk;
        r.maxh = l.x6c_maxblk_handle;
        r.maxk = l.x6c_maxblk_slot;
      }
      if (l.running && l.x6c_run_start && now > l.x6c_run_start) {
        r.s[x6c::kRun] += now - l.x6c_run_start;
      }
      rows.push_back(std::move(r));
    };
    for (int i = 0; i < kMaxCpus; ++i) {
      Cpu& cpu = cpus_[i];
      visit(cpu.current_thread, i);
      for (int level = 0; level < 32; ++level) {
        for (XThread* t = cpu.ready_head[level]; t;
             t = t->scheduler_links().ready_next) {
          visit(t, i);
        }
      }
      for (XThread* t = cpu.blocked_head; t;
           t = t->scheduler_links().ready_next) {
        visit(t, i);
      }
      for (XThread* t = cpu.suspended_head; t;
           t = t->scheduler_links().ready_next) {
        visit(t, i);
      }
    }
  }
  const double tpms = x6c::g_tpus * 1000.0;
  auto fmt_row = [&](const Row& r) {
    std::string out = fmt::format("'{}' {:08X} cpu {}:", r.name, r.tid, r.cpu);
    const uint64_t run = r.s[x6c::kRun] > r.s[x6c::kJitInline]
                             ? r.s[x6c::kRun] - r.s[x6c::kJitInline]
                             : 0;
    out += fmt::format(" run {:.1f}", run / tpms);
    for (int i = 1; i < x6c::kSlots; ++i) {
      if (i == x6c::kRun) continue;
      if (r.s[i] >= uint64_t(tpms / 10)) {
        out += fmt::format(", {} {:.1f}", x6c::kSlotName[i], r.s[i] / tpms);
      }
    }
    if (r.jn) {
      out += fmt::format(", {} new fns", r.jn);
    }
    if (r.maxblk >= uint64_t(tpms * 5)) {
      out += fmt::format(", longest wait {:.1f} ms ({} handle {:08X})",
                         r.maxblk / tpms, x6c::kSlotName[r.maxk], r.maxh);
    }
    return out;
  };
  std::string mine = "(not a scheduled fiber)";
  std::vector<const Row*> others;
  for (const Row& r : rows) {
    if (r.me) {
      mine = fmt_row(r);
    } else if (r.busy() + r.s[x6c::kReady] >= uint64_t(tpms)) {
      others.push_back(&r);
    }
  }
  std::sort(others.begin(), others.end(), [](const Row* a, const Row* b) {
    return a->busy() + a->s[x6c::kReady] > b->busy() + b->s[x6c::kReady];
  });
  std::string rest;
  for (size_t i = 0; i < others.size() && i < 5; ++i) {
    rest += " | " + fmt_row(*others[i]);
  }
  XELOGI(
      "XPS360 6c slow guest frame: {:.1f} ms between swaps; JIT {} fns {:.1f} "
      "ms ({} off the CPUs), waits for others' compiles {:.1f} ms; swap "
      "thread {}{} | 7v: longest inline compile on a guest CPU {:.1f} ms",
      dt / tpms, jit_n, jit_ticks / tpms, jit_off, wait_ticks / tpms, mine,
      rest, x6c::f_inl_frame / tpms);
}
