// XPS360 7o: thread placement on the PS5's cores (ps5_thread_place, ON).
// Included by profiler_ps5.cc (the pthread_set_name_np wrapper and the
// sampler live there).
//
// The console gives the title CPUs 0-12 (mask 0x1FFF; 13-15 refused). Zen 2,
// two hardware threads per core numbered side by side (0-1, 2-3, ...), CPUs
// 0-7 = cores 0-3 (one 4 MiB L3), 8-15 = cores 4-7 (the other L3). The
// system's own work lands on 0-1. Before 7o every thread of the title had
// 0x1FFF and the system moved them freely, so guest CPU 0 and the GPU thread
// could share a core with each other or with a CPU-bound LLVM worker.
//
// Placement (same core layout as the Xbox 360: guest CPUs 2k and 2k+1 are one
// core there and here; games put their work on 0, 2 and 4):
//   core 1 (CPUs 2,3):   Guest CPU 0 -> 2, Guest CPU 1 -> 3
//   core 2 (CPUs 4,5):   GPU Commands -> 4, GPU Submit -> 5
//   core 3 (CPUs 6,7):   Guest CPU 2 -> 6, Guest CPU 3 -> 7
//   core 4 (CPUs 8,9):   Guest CPU 4 -> 8, Guest CPU 5 -> 9
//   pool (0,1,10,11,12): every other thread (pipeline compiles, way-3 LLVM,
//                        JIT ahead/bulk, disc I/O, XMA, audio, UI/presenter,
//                        logging, ...); priorities still order them.
// A pinned CPU has exactly one thread at the guest priority: FIFO at equal
// priority has no time slicing, so a second one there could starve it (the
// 2u GPU pin failed that way: the Vulkan pipeline threads the GPU thread
// created inherited its single CPU). Children of a pinned thread therefore
// start in the pool: Edge's Thread::Create goes through XPS360PlaceCreate
// (threading_ps5.cc), other named threads are fixed when they get a name.
// (pthread_create itself is already wrapped by the SDK platform layer.)
// Games without the guest scheduler (GTA IV native: one host thread per guest
// thread) have no Guest CPU threads: their guest threads get every title CPU
// except the GPU core (0x1FCF), so the GPU thread keeps its core to itself.
// Off (ps5_thread_place = false): nothing is changed, every thread keeps
// 0x1FFF as before 7o.

DEFINE_bool(ps5_thread_place, false,  // 7o OFF 2026-11-19: untested gain, caused the DOA4 boot stall (7r); retest on/off before turning on
            "XPS360 7o: hot threads on their own cores (guest CPUs 0-5 on CPUs "
            "2,3,6,7,8,9, GPU thread 4, GPU submit 5), everything else on CPUs "
            "0,1,10,11,12. Off = every thread on all 13 CPUs (as before).",
            "XPS360");
DECLARE_bool(ps5_pin_gpu_threads);  // XPS360 2u (app_ps5)

extern "C" int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
extern "C" int scePthreadGetaffinity(pthread_t thread, uint64_t* mask);
extern "C" int sceKernelGetCurrentCpu(void);

namespace x7o {
constexpr uint64_t kTitle = 0x1FFF;
constexpr int kGuestCpuHw[6] = {2, 3, 6, 7, 8, 9};
constexpr int kGpuHw = 4, kSubmitHw = 5;
constexpr uint64_t kPinned = (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) |
                             (1u << 6) | (1u << 7) | (1u << 8) | (1u << 9);
constexpr uint64_t kPool = kTitle & ~kPinned;                           // 0x1C03
constexpr uint64_t kGuestHost = kTitle & ~((1u << kGpuHw) | (1u << kSubmitHw));  // 0x1FCF
// 0 = not decided yet (settings not read), 1 = on, 2 = off.
std::atomic<int> g_state{0};
std::atomic<uint32_t> g_placed{0}, g_refused{0}, g_children{0}, g_guest_host{0};

int State() { return g_state.load(std::memory_order_acquire); }

// The mask a thread gets by its name; 0 = a name with no rule.
uint64_t MaskForName(const char* name) {
  if (std::strncmp(name, "Guest CPU ", 10) == 0) {
    const int i = name[10] - '0';
    if (i >= 0 && i < 6 && (name[11] == 0 || name[11] == ' ')) {
      return uint64_t(1) << kGuestCpuHw[i];
    }
    return kPool;
  }
  if (std::strncmp(name, "GPU Commands", 12) == 0) return uint64_t(1) << kGpuHw;
  if (std::strncmp(name, "GPU Submit", 10) == 0) return uint64_t(1) << kSubmitHw;
  return 0;
}

void Set(pthread_t thread, uint64_t mask) {
  if (scePthreadSetaffinity(thread, mask) == 0) {
    g_placed.fetch_add(1, std::memory_order_relaxed);
  } else {
    g_refused.fetch_add(1, std::memory_order_relaxed);
  }
}

// A thread just got a name (or was registered before the settings were read).
void PlaceNamed(pthread_t thread, const char* name) {
  if (State() != 1 || !name) return;
  const uint64_t want = MaskForName(name);
  if (want) {
    Set(thread, want);
    return;
  }
  // No rule: only fix a thread still on all CPUs (made before the switch was
  // read) or on a pinned thread's CPU (a child that slipped past the wrapper).
  // Others (no-scheduler guest threads, 0x1FCF) keep what they have.
  uint64_t have = 0;
  if (scePthreadGetaffinity(thread, &have) != 0) return;
  if (have == kTitle || (have & ~kPinned) == 0) Set(thread, kPool);
}

// Guest threads of a game without the guest scheduler (xthread.cc, at start).
void PlaceGuestHostSelf() {
  if (State() != 1) return;
  Set(pthread_self(), kGuestHost);
  g_guest_host.fetch_add(1, std::memory_order_relaxed);
}

// ---- where the hot threads actually ran (sampler; cheap, signal handler) ----
// Per sampled thread (profiler targets: Guest CPU 0-5, GPU Commands, GPU
// Builder): CPUs seen, CPU changes between samples, samples taken while
// another sampled thread was on the other half of the same core.
constexpr size_t kMaxT = 10;
struct CpuStat {
  std::atomic<uint32_t> seen[16];
  std::atomic<uint32_t> samples{0}, moves{0}, sibling{0}, same{0};
  std::atomic<int> last_cpu{-1};
  std::atomic<uint32_t> last_pass{0};
};
CpuStat g_cpu[kMaxT];
std::atomic<uint32_t> g_pass{0};

void NewPass() {
  static bool self_placed = false;
  if (!self_placed && State() != 0) {
    self_placed = true;
    if (State() == 1) Set(pthread_self(), kPool);  // the sampler itself
  }
  g_pass.fetch_add(1, std::memory_order_relaxed);
}

void NoteSample(size_t index, size_t count) {
  if (index >= kMaxT) return;
  const int cpu = sceKernelGetCurrentCpu();
  if (cpu < 0 || cpu >= 16) return;
  CpuStat& s = g_cpu[index];
  const uint32_t pass = g_pass.load(std::memory_order_relaxed);
  s.seen[cpu].fetch_add(1, std::memory_order_relaxed);
  s.samples.fetch_add(1, std::memory_order_relaxed);
  const int prev = s.last_cpu.exchange(cpu, std::memory_order_relaxed);
  if (prev >= 0 && prev != cpu) s.moves.fetch_add(1, std::memory_order_relaxed);
  s.last_pass.store(pass, std::memory_order_relaxed);
  for (size_t j = 0; j < count && j < kMaxT; ++j) {
    if (j == index) continue;
    const CpuStat& o = g_cpu[j];
    if (o.last_pass.load(std::memory_order_relaxed) != pass) continue;
    const int oc = o.last_cpu.load(std::memory_order_relaxed);
    if (oc == (cpu ^ 1)) s.sibling.fetch_add(1, std::memory_order_relaxed);
    if (oc == cpu) s.same.fetch_add(1, std::memory_order_relaxed);
  }
}

// Every ~30 s (the 5 s profiler report calls it): one line, then the window
// restarts.
template <typename NameOf>
void Report(size_t count, NameOf name_of) {
  static uint32_t calls = 0;
  if (State() == 0 || ++calls % 6 != 2) return;
  std::string s;
  for (size_t i = 0; i < count && i < kMaxT; ++i) {
    CpuStat& c = g_cpu[i];
    const uint32_t n = c.samples.exchange(0, std::memory_order_relaxed);
    const uint32_t moves = c.moves.exchange(0, std::memory_order_relaxed);
    const uint32_t sib = c.sibling.exchange(0, std::memory_order_relaxed);
    const uint32_t same = c.same.exchange(0, std::memory_order_relaxed);
    uint32_t seen[16];
    for (int k = 0; k < 16; ++k) seen[k] = c.seen[k].exchange(0, std::memory_order_relaxed);
    if (!n) continue;
    std::string cpus;
    for (int k = 0; k < 16; ++k) {
      if (seen[k] * 20 >= n) cpus += fmt::format("{}{}:{}%", cpus.empty() ? "" : ",", k,
                                                 100 * seen[k] / n);
    }
    s += fmt::format(" | '{}' n {} cpus {} moves {}% sib-hot {}% same {}%", name_of(i), n,
                     cpus, 100 * moves / n, 100 * sib / n, 100 * same / n);
  }
  XELOGI("XPS360 7o cpus ({}, sampled): placed {} refused {} children {} "
         "guest-host {}{}",
         State() == 1 ? "placement on" : "placement off",
         g_placed.load(std::memory_order_relaxed), g_refused.load(std::memory_order_relaxed),
         g_children.load(std::memory_order_relaxed),
         g_guest_host.load(std::memory_order_relaxed), s);
}
}  // namespace x7o

// Children of a pinned thread start in the pool: the console's threads
// inherit their creator's CPUs. Edge's Thread::Create calls this
// (threading_ps5.cc, generated). No thread_local here (6v: emulated TLS
// allocates on first use).
extern "C" int XPS360PlaceCreate(pthread_t* thread, const pthread_attr_t* attr,
                                 void* (*start)(void*), void* arg) {
  if (x7o::State() != 1) return pthread_create(thread, attr, start, arg);
  uint64_t mine = 0;
  const pthread_t self = pthread_self();
  if (scePthreadGetaffinity(self, &mine) != 0 || (mine & ~x7o::kPinned) != 0) {
    return pthread_create(thread, attr, start, arg);
  }
  scePthreadSetaffinity(self, x7o::kPool);
  const int rc = pthread_create(thread, attr, start, arg);
  scePthreadSetaffinity(self, mine);
  x7o::g_children.fetch_add(1, std::memory_order_relaxed);
  return rc;
}

extern "C" void XPS360PlaceGuestHostThread() { x7o::PlaceGuestHostSelf(); }

// XPS360 7r: background threads may not sit on the JIT code lock.
// DOA4 fresh boot (user logs 0545 / 0548): Guest CPU 0's own JIT took 100 ms -
// 2.5 s per function (normal < 1 ms), no guest frame for 20 s. Stall dump:
// Guest CPU 0 asleep in pthread_mutex_lock under X64Emitter::Emplace ->
// PlaceGuestCode (the 7f code lock), which the 'WAY3 worker' threads (767)
// also take to place each native door; 4 of the 10 workers did not even
// answer the dump signal: 10 CPU-bound LLVM threads at the lowest priority on
// the 5 CPUs 7o leaves for background work, so a worker that lost its CPU
// while holding the lock waited for another worker's whole LLVM batch before
// it could let go (priority inversion; before 7o it found a free CPU among 13).
// Two parts, both general and ON:
//  * hold boost (ps5_7r_hold_boost): a thread below the guest level (> 700)
//    runs at 640 while it waits for and holds the code lock (microseconds:
//    bump + memcpy + unwind slot), so no pool thread keeps it off a CPU.
//  * pool-sized AOT (ps5_7r_pool_workers): with placement on, the "auto" AOT
//    compile thread count is the pool's CPUs - 1 (4), not logical CPUs - 4
//    (10): a pool CPU stays free for a preempted lock holder (any lock: way 3,
//    global, heap) and for the pool's other threads.
DEFINE_bool(ps5_7r_hold_boost, true,
            "XPS360 7r: a background thread (priority below the guest CPUs) "
            "runs at 640 while it waits for / holds the JIT code lock, so a "
            "guest CPU's own JIT never waits behind a descheduled compile "
            "worker. Off: as before.",
            "XPS360");
DEFINE_bool(ps5_7r_pool_workers, true,
            "XPS360 7r: with 7o placement on, the automatic AOT compile "
            "thread count fits the background pool (its CPUs - 1) instead of "
            "logical CPUs - 4. Off: as before (up to 10).",
            "XPS360");

namespace x7r {
constexpr int kGuestLevel = 700;  // the guest CPUs / GPU thread
constexpr int kHoldLevel = 640;   // above every pool thread (audio 650)
std::atomic<uint64_t> g_boosts{0};
}  // namespace x7r

// Returns the priority to restore (0 = nothing changed). No thread_local
// (6v), no lock, no allocation.
extern "C" int XPS360HoldBoostBegin() {
  if (!cvars::ps5_7r_hold_boost) return 0;
  int policy = 0;
  sched_param sp{};
  if (pthread_getschedparam(pthread_self(), &policy, &sp) != 0) return 0;
  if (sp.sched_priority <= x7r::kGuestLevel) return 0;
  if (scePthreadSetprio(pthread_self(), x7r::kHoldLevel) != 0) return 0;
  x7r::g_boosts.fetch_add(1, std::memory_order_relaxed);
  return sp.sched_priority;
}
extern "C" void XPS360HoldBoostEnd(int restore) {
  if (restore > 0) scePthreadSetprio(pthread_self(), restore);
}
// Background CPUs the AOT may fill (0 = no limit from placement).
int XPS360PlacePoolCpus() {
  if (!cvars::ps5_7r_pool_workers || x7o::State() != 1) return 0;
  return __builtin_popcountll(x7o::kPool);
}
uint64_t XPS360HoldBoosts() { return x7r::g_boosts.load(std::memory_order_relaxed); }

// Called once by main() on the UI thread after the settings (per-game toml +
// settings.toml) are read: decides on/off, places the threads named so far
// and the calling (UI / presenter) thread, logs the map.
void XPS360PlaceInit() {
  uint64_t title = 0;
  scePthreadGetaffinity(pthread_self(), &title);
  const char* why = nullptr;
  if (!cvars::ps5_thread_place) {
    why = "off (ps5_thread_place = false)";
  } else if (cvars::ps5_pin_gpu_threads) {
    why = "off (ps5_pin_gpu_threads is on: the old 2u pins win)";
  } else if (title != x7o::kTitle) {
    why = "off (this firmware gives the title other CPUs)";
  }
  if (why) {
    x7o::g_state.store(2, std::memory_order_release);
    XELOGI("XPS360 7o placement {}: title CPUs {:X}; every thread on all of them", why,
           title);
    return;
  }
  x7o::g_state.store(1, std::memory_order_release);
  x7o::Set(pthread_self(), x7o::kPool);
  uint32_t named = 0;
  {
    std::lock_guard<std::mutex> lock(g_lock);
    const size_t n = g_thread_count.load(std::memory_order_acquire);
    for (size_t i = 0; i < n && i < kMaxThreads; ++i) {
      x7o::PlaceNamed(g_threads[i].thread, g_threads[i].name);
      ++named;
    }
  }
  XELOGI("XPS360 7o placement on: title CPUs {:X} (13, SMT pairs 2k/2k+1, "
         "system work on 0-1); Guest CPU 0->2 1->3 | GPU Commands->4 GPU "
         "Submit->5 | Guest CPU 2->6 3->7 | 4->8 5->9 | everything else {:X} "
         "(CPUs 0,1,10,11,12; {} threads named so far placed); games without "
         "the guest scheduler: guest threads {:X} (all but the GPU core). "
         "Off: ps5_thread_place = false",
         title, x7o::kPool, named, x7o::kGuestHost);
  XELOGI("XPS360 7r: JIT code lock hold boost {} (threads below 700 run at 640 "
         "while they hold it); AOT auto compile threads {} (pool CPUs - 1)",
         cvars::ps5_7r_hold_boost ? "on" : "off",
         XPS360PlacePoolCpus() ? "fit the pool" : "not capped");
}
