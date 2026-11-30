// XPS360 7f: what the guest CPUs do in a long guest frame (stall trace), and
// the functions found running on the JIT there go to the front of way 3's
// LLVM queue. Included by guest_scheduler.cc (patch section 7f) inside
// namespace xe::kernel, after xps360_6c.inc (uses x6c::g_tpus).
//
// Detector (ps5_7f_stall_trace, on): a guest frame (time since the last
// VdSwap) that is still open after ps5_7f_arm_ms arms a 1 kHz sampler of the
// six guest CPU threads (SIGVTALRM; the handler stores rip, the running
// fiber's thread id and its guest call chain: ctx->lr plus three return
// addresses from the r1 back chain, read only inside that thread's stack).
// Guest waits that end while armed are kept with their kind, length and call
// chain. When the next swap closes a frame of at least ps5_7f_report_ms:
//   "XPS360 7f long guest frame: ..."   header (+ global lock waits in it)
//   "XPS360 7f cpu N tid T '...': ..."  per busy thread: native / JIT / emu /
//                                       system share, top functions, top
//                                       call paths, top emulator spots
//   "XPS360 7f waits: ..."              the longest guest waits by call site
// Normal frames (< arm ms) cost one check every 5 ms on the sampler thread.
// A burst stops sampling after ps5_7f_max_burst_ms (a game that stops
// swapping for long, e.g. a loading screen, costs nothing after that) and
// after ps5_7f_max_reports reports in a launch.
//
// Hot feed (ps5_7f_hot_feed, on): in a reported frame, guest functions with
// >= 3 samples on the JIT are sent to way 3's hot queue (XPS360Way3Hot = the
// front of the LLVM queue); log "XPS360 7f stall hot feed engaged: reason
// ..." once, totals in each header line. Changes only the LLVM order.

namespace x7f {
constexpr uint32_t kRing = 4096;  // per guest CPU, 4 s at 1 kHz
struct Sample {
  uint64_t rip;
  uint32_t tid;       // 0: no fiber on the CPU (idle)
  uint32_t chain[4];  // ctx->lr, then return addresses from the r1 chain
};
struct Ring {
  std::atomic<uint32_t> head{0};
  Sample s[kRing];
};
struct Wait {
  uint32_t tid;
  uint32_t slot;
  uint64_t ticks;
  uint32_t chain[4];
};
constexpr uint32_t kWaits = 2048;

static GuestScheduler* g_sched = nullptr;
static Ring* g_rings = nullptr;  // [GuestScheduler::kMaxCpus]
static Wait* g_waits = nullptr;  // [kWaits]
static std::atomic<uint32_t> g_wait_head{0};
static std::atomic<uint64_t> g_last_swap{0};  // raw ticks of the last VdSwap
static std::atomic<uint32_t> g_swaps{0};
static std::atomic<bool> g_armed{false};
static uint8_t* g_membase = nullptr;
static std::atomic<uint64_t> g_hot_sent{0};

static inline uint32_t LoadBe32(uint32_t guest) {
  uint32_t v;
  std::memcpy(&v, g_membase + guest, 4);
  return __builtin_bswap32(v);
}

// Guest call chain of |t| (running or just woken on this host thread).
// Async-signal-safe: plain loads, every stack read checked against the
// thread's own stack range [stack_limit, stack_base).
static void ReadChain(XThread* t, uint32_t* out) {
  out[0] = out[1] = out[2] = out[3] = 0;
  auto* ts = t->thread_state();
  if (!ts || !g_membase) return;
  auto* ctx = ts->context();
  if (!ctx) return;
  out[0] = uint32_t(ctx->lr);
  const uint32_t lo = t->stack_limit(), hi = t->stack_base();
  uint32_t sp = uint32_t(ctx->r[1]);
  for (int i = 1; i < 4; ++i) {
    if (!lo || sp < lo || sp >= hi - 4 || (sp & 3)) break;
    const uint32_t prev = LoadBe32(sp);
    if (prev <= sp || prev < lo + 8 || prev > hi - 4 || (prev & 3)) break;
    out[i] = LoadBe32(prev - 8);
    sp = prev;
  }
}

static void OnSignal(int, siginfo_t*, void* context) {
  GuestScheduler::X7fSample(context);
}
}  // namespace x7f

void GuestScheduler::X7fSample(void* ucontext) {
  const int cpu = t_current_cpu;
  if (cpu < 0 || cpu >= kMaxCpus || !x7f::g_sched || !x7f::g_rings) return;
  auto* uc = static_cast<ucontext_t*>(ucontext);
  x7f::Ring& r = x7f::g_rings[cpu];
  const uint32_t h = r.head.load(std::memory_order_relaxed);
  x7f::Sample& s = r.s[h % x7f::kRing];
  s.rip = uint64_t(uc->uc_mcontext.mc_rip);
  s.tid = 0;
  s.chain[0] = s.chain[1] = s.chain[2] = s.chain[3] = 0;
  if (XThread* t = x7f::g_sched->cpus_[cpu].current_thread) {
    s.tid = t->thread_id();
    x7f::ReadChain(t, s.chain);
  }
  r.head.store(h + 1, std::memory_order_release);
}

void GuestScheduler::X7fOnSwap() {
  x7f::g_last_swap.store(Clock::host_tick_count_raw(), std::memory_order_release);
  x7f::g_swaps.fetch_add(1, std::memory_order_acq_rel);
}

void GuestScheduler::X7fNoteBlock(XThread* self, int slot, uint64_t t0) {
  if (!t0 || !x7f::g_armed.load(std::memory_order_relaxed) || !x7f::g_waits) {
    return;
  }
  const uint64_t d = Clock::host_tick_count_raw() - t0;
  // Under 1 ms: not a reason for a long frame, keep the table for the rest.
  if (d < uint64_t(x6c::g_tpus * 1000.0)) return;
  const uint32_t i = x7f::g_wait_head.fetch_add(1, std::memory_order_relaxed);
  x7f::Wait& w = x7f::g_waits[i % x7f::kWaits];
  w.tid = self->thread_id();
  w.slot = uint32_t(slot);
  w.ticks = d;
  x7f::ReadChain(self, w.chain);
}

void GuestScheduler::X7fStart() {
  XELOGI(
      "XPS360 7f: stall trace {} (arms after {} ms without a guest swap, "
      "reports frames >= {} ms, at most {}), stall hot feed {}, JIT code "
      "placement on {}",
      cvars::ps5_7f_stall_trace ? "on" : "off", uint32_t(cvars::ps5_7f_arm_ms),
      uint32_t(cvars::ps5_7f_report_ms), uint32_t(cvars::ps5_7f_max_reports),
      cvars::ps5_7f_hot_feed ? "on" : "off",
      cvars::ps5_7f_code_lock ? "its own lock (not the global lock)"
                              : "the global lock");
  if (!cvars::ps5_7f_stall_trace) return;
  x7f::g_sched = this;
  x7f::g_membase = kernel_state()->memory()->virtual_membase();
  x7f::g_rings = new x7f::Ring[kMaxCpus];
  x7f::g_waits = new x7f::Wait[x7f::kWaits]();
  struct sigaction sa = {};
  sa.sa_sigaction = x7f::OnSignal;
  // On the thread's signal stack: guest CPU threads run on fiber stacks.
  sa.sa_flags = SA_SIGINFO | SA_RESTART | SA_ONSTACK;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGVTALRM, &sa, nullptr);
  xe::threading::Thread::CreationParameters params;
  params.stack_size = 1024 * 1024;
  auto thread = xe::threading::Thread::Create(params, [this]() { X7fLoop(); });
  if (thread) {
    thread->set_name("XPS360 7f stall trace");
    thread.release();  // runs for the whole process
  }
}

void GuestScheduler::X7fLoop() {
  const double tpms = x6c::g_tpus * 1000.0;
  uint32_t reports = 0;
  bool armed = false, sampling = false;
  uint32_t arm_swaps = 0;
  uint64_t frame_start = 0, arm_tick = 0;
  uint32_t heads[kMaxCpus] = {};
  uint32_t wait_head = 0;
  uint64_t lock_n = 0, lock_t = 0, mutex_n = 0, mutex_t = 0;
  pthread_t threads[kMaxCpus];
  bool have_thread[kMaxCpus] = {};
  for (;;) {
    usleep(sampling ? 1000 : 5000);
    if (reports >= cvars::ps5_7f_max_reports) {
      XELOGI("XPS360 7f: {} long guest frames reported, stall trace stops",
             reports);
      x7f::g_armed.store(false);
      return;
    }
    const uint64_t last = x7f::g_last_swap.load(std::memory_order_acquire);
    if (!last) continue;  // no guest frame yet
    const uint32_t swaps = x7f::g_swaps.load(std::memory_order_acquire);
    const uint64_t now = Clock::host_tick_count_raw();
    if (!armed) {
      if (now - last < uint64_t(cvars::ps5_7f_arm_ms * tpms)) continue;
      armed = sampling = true;
      arm_swaps = swaps;
      frame_start = last;
      arm_tick = now;
      for (int i = 0; i < kMaxCpus; ++i) {
        heads[i] = x7f::g_rings[i].head.load(std::memory_order_acquire);
        if (!have_thread[i] && cpus_[i].host_thread) {
          void* h = cpus_[i].host_thread->native_handle();
          static_assert(sizeof(pthread_t) == sizeof(void*), "pthread_t size");
          std::memcpy(&threads[i], &h, sizeof(h));
          have_thread[i] = true;
        }
      }
      wait_head = x7f::g_wait_head.load(std::memory_order_acquire);
      lock_n = xps360_stats::lock_contended.load();
      lock_t = xps360_stats::lock_wait_ticks.load();
      mutex_n = xps360_stats::mutex_contended.load();
      mutex_t = xps360_stats::mutex_wait_ticks.load();
      x7f::g_armed.store(true, std::memory_order_release);
    }
    if (swaps != arm_swaps) {  // the swap that closes the frame came
      x7f::g_armed.store(false, std::memory_order_release);
      armed = sampling = false;
      const uint64_t end = x7f::g_last_swap.load(std::memory_order_acquire);
      const double frame_ms = (end - frame_start) / tpms;
      if (frame_ms >= double(cvars::ps5_7f_report_ms)) {
        const double lock_ms =
            (xps360_stats::lock_wait_ticks.load() - lock_t) / tpms;
        const double mutex_ms =
            (xps360_stats::mutex_wait_ticks.load() - mutex_t) / tpms;
        X7fReport(++reports, frame_ms, (arm_tick - frame_start) / tpms, heads,
                  wait_head, xps360_stats::lock_contended.load() - lock_n,
                  lock_ms, xps360_stats::mutex_contended.load() - mutex_n,
                  mutex_ms);
      }
      continue;
    }
    if (!sampling) continue;
    if (now - arm_tick > uint64_t(cvars::ps5_7f_max_burst_ms * tpms)) {
      sampling = false;  // still armed: the report covers the burst
      continue;
    }
    for (int i = 0; i < kMaxCpus; ++i) {
      if (have_thread[i]) pthread_kill(threads[i], SIGVTALRM);
    }
  }
}

void GuestScheduler::X7fReport(uint32_t n, double frame_ms, double armed_at_ms,
                               const uint32_t* heads, uint32_t wait_head,
                               uint64_t lock_waits, double lock_ms,
                               uint64_t mutex_waits, double mutex_ms) {
  auto* processor = kernel_state()->processor();
  xe::cpu::backend::CodeCache* code_cache =
      processor && processor->backend() ? processor->backend()->code_cache()
                                        : nullptr;
  const uint64_t jit_lo = code_cache ? code_cache->execute_base_address() : 0;
  const uint64_t jit_hi = code_cache ? jit_lo + code_cache->total_size() : 0;
  constexpr uint64_t kEbootLo = 0x400000, kEbootHi = 0x400000 + (256ull << 20);
  std::unordered_map<uint64_t, uint32_t> jit_fn;  // rip -> guest function
  auto jit_lookup = [&](uint64_t rip) -> uint32_t {
    auto it = jit_fn.find(rip);
    if (it != jit_fn.end()) return it->second;
    auto* f = code_cache->LookupFunction(rip);
    const uint32_t g = f ? f->address() : 0;
    jit_fn.emplace(rip, g);
    return g;
  };
  struct Group {
    uint32_t total = 0, native = 0, jit = 0, emu = 0, sys = 0;
    std::unordered_map<uint64_t, uint32_t> fns;    // (fn << 1 | jit) -> n
    std::unordered_map<uint64_t, uint32_t> paths;  // chain[1..2] -> n
    std::unordered_map<uint64_t, uint32_t> path3;  // chain[3] of that path
    std::unordered_map<uint32_t, uint32_t> emu_spots;
  };
  std::string hot;
  uint32_t hot_now = 0;
  uint32_t samples_per_cpu = 0;
  std::vector<std::string> lines;
  for (int c = 0; c < kMaxCpus; ++c) {
    const x7f::Ring& r = x7f::g_rings[c];
    const uint32_t head = r.head.load(std::memory_order_acquire);
    uint32_t tail = heads[c];
    if (head - tail > x7f::kRing) tail = head - x7f::kRing;
    samples_per_cpu = std::max(samples_per_cpu, head - tail);
    std::unordered_map<uint32_t, Group> by_tid;
    uint32_t idle = 0;
    for (uint32_t k = tail; k != head; ++k) {
      const x7f::Sample& s = r.s[k % x7f::kRing];
      if (!s.tid) {
        ++idle;
        continue;
      }
      Group& g = by_tid[s.tid];
      ++g.total;
      if (code_cache && s.rip >= jit_lo && s.rip < jit_hi) {
        ++g.jit;
        ++g.fns[(uint64_t(jit_lookup(s.rip)) << 1) | 1];
      } else if (uint32_t w3 = XPS360Way3GuestForHost(s.rip)) {
        ++g.native;
        ++g.fns[uint64_t(w3) << 1];
      } else if (s.rip >= kEbootLo && s.rip < kEbootHi) {
        ++g.emu;
        ++g.emu_spots[uint32_t(s.rip - kEbootLo)];
      } else {
        ++g.sys;
      }
      const uint64_t path = (uint64_t(s.chain[1]) << 32) | s.chain[2];
      ++g.paths[path];
      g.path3[path] = s.chain[3];
    }
    for (auto& [tid, g] : by_tid) {
      // A thread that only waited (its CPU mostly in the system) is in the
      // waits line; list threads that ran guest or emulator code.
      if (g.native + g.jit + g.emu < 10) continue;
      auto pct = [&](uint32_t v) { return 100 * v / std::max<uint32_t>(1, g.total); };
      std::vector<std::pair<uint32_t, uint64_t>> v;
      for (auto& [k, cnt] : g.fns) v.push_back({cnt, k});
      std::sort(v.rbegin(), v.rend());
      std::string fns;
      for (size_t j = 0; j < v.size() && j < 10; ++j) {
        const uint32_t fn = uint32_t(v[j].second >> 1);
        const bool on_jit = v[j].second & 1;
        fns += fmt::format(" {:08X}{}:{}", fn, on_jit ? "j" : "n", v[j].first);
        if (on_jit && fn && v[j].first >= 3 && cvars::ps5_7f_hot_feed) {
          XPS360Way3Hot(fn);
          ++hot_now;
        }
      }
      std::vector<std::pair<uint32_t, uint64_t>> p;
      for (auto& [k, cnt] : g.paths) p.push_back({cnt, k});
      std::sort(p.rbegin(), p.rend());
      std::string paths;
      for (size_t j = 0; j < p.size() && j < 5; ++j) {
        paths += fmt::format(" {:08X}<{:08X}<{:08X}:{}", uint32_t(p[j].second >> 32),
                             uint32_t(p[j].second), g.path3[p[j].second], p[j].first);
      }
      std::vector<std::pair<uint32_t, uint32_t>> e;
      for (auto& [k, cnt] : g.emu_spots) e.push_back({cnt, k});
      std::sort(e.rbegin(), e.rend());
      std::string emu;
      for (size_t j = 0; j < e.size() && j < 4; ++j) {
        emu += fmt::format(" {:x}:{}", e[j].second, e[j].first);
      }
      std::string name = "?";
      if (auto t = kernel_state()->GetThreadByID(tid)) name = t->name();
      lines.push_back(fmt::format(
          "XPS360 7f cpu {} tid {:X} '{}': {} samples (cpu idle {}): native {}% "
          "JIT {}% emu {}% system {}% | fns{} | paths{} | emu{}",
          c, tid, name, g.total, idle, pct(g.native), pct(g.jit), pct(g.emu),
          pct(g.sys), fns, paths, emu));
    }
  }
  if (hot_now) {
    if (x7f::g_hot_sent.load() == 0) {
      XELOGI(
          "XPS360 7f stall hot feed engaged: reason guest frame of {:.0f} ms "
          "with {} functions sampled on the JIT (>= 3 samples) - sent to the "
          "front of the way-3 LLVM queue",
          frame_ms, hot_now);
    }
    x7f::g_hot_sent.fetch_add(hot_now);
  }
  XELOGI(
      "XPS360 7f long guest frame #{}: {:.0f} ms between swaps, sampled from "
      "+{:.0f} ms ({} samples per CPU at ~1 kHz); global lock {} waits "
      "({:.1f} ms), mutexes {} waits ({:.1f} ms) in it; hot feed {} now, {} "
      "this launch",
      n, frame_ms, armed_at_ms, samples_per_cpu, lock_waits, lock_ms,
      mutex_waits, mutex_ms, hot_now, x7f::g_hot_sent.load());
  for (const std::string& l : lines) XELOGI("{}", l);
  // Waits that ended while armed, by thread + kind + call site.
  const uint32_t whead = x7f::g_wait_head.load(std::memory_order_acquire);
  uint32_t wtail = wait_head;
  if (whead - wtail > x7f::kWaits) wtail = whead - x7f::kWaits;
  struct WaitSum {
    uint32_t n = 0;
    uint64_t ticks = 0, max = 0;
    uint32_t chain[4] = {};
  };
  std::unordered_map<std::string, WaitSum> waits;
  for (uint32_t k = wtail; k != whead; ++k) {
    const x7f::Wait& w = x7f::g_waits[k % x7f::kWaits];
    const std::string key = fmt::format("{:X}|{}|{:08X}|{:08X}", w.tid, w.slot,
                                        w.chain[0], w.chain[1]);
    WaitSum& s = waits[key];
    ++s.n;
    s.ticks += w.ticks;
    s.max = std::max(s.max, w.ticks);
    std::memcpy(s.chain, w.chain, sizeof(s.chain));
  }
  std::vector<std::pair<uint64_t, std::string>> wv;
  for (auto& [k, s] : waits) wv.push_back({s.ticks, k});
  std::sort(wv.rbegin(), wv.rend());
  std::string wl;
  const double tpms = x6c::g_tpus * 1000.0;
  for (size_t j = 0; j < wv.size() && j < 8; ++j) {
    const WaitSum& s = waits[wv[j].second];
    if (s.ticks < uint64_t(5 * tpms)) break;
    uint32_t tid = 0, slot = 0, lr = 0, c1 = 0;
    std::sscanf(wv[j].second.c_str(), "%X|%u|%X|%X", &tid, &slot, &lr, &c1);
    wl += fmt::format(" | tid {:X} {} {}x {:.0f} ms (max {:.0f}) at {:08X}<{:08X}<{:08X}",
                      tid, slot < x6c::kSlots ? x6c::kSlotName[slot] : "?", s.n,
                      s.ticks / tpms, s.max / tpms, lr, c1, s.chain[2]);
  }
  if (!wl.empty()) XELOGI("XPS360 7f waits (>= 1 ms, ended in the frame){}", wl);
}
