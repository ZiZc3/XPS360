/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * Sampling profiler for the console (run 31).                               *
 *  - every named thread is registered (pthread_set_name_np is wrapped at    *
 *    link time, tools/link-title.sh);                                       *
 *  - the threads that set the frame rate are sampled ~1000x a second: the   *
 *    GPU command thread and guest CPUs 0 and 4 (run 30: 100%, 96%, 70%      *
 *    busy). Run 27's sampler picked threads by their CPU clock, which reads *
 *    0 on the console, so it never sampled anything;                        *
 *  - the handler only stores the interrupted rip in the thread's ring (no   *
 *    waiting, no locks); SA_RESTART so a system call isn't broken;          *
 *  - every report: per thread, how the samples split (guest JIT code, our   *
 *    eboot, system libraries) and the top spots; JIT samples are mapped to  *
 *    the guest function they belong to. All samples also go to              *
 *    /data/xps360/profile.txt for symbolizing on the PC.                    *
 ******************************************************************************
 */

#include <fcntl.h>
#include <sys/stat.h>  // XPS360 6u
#include <pthread.h>
#include <signal.h>
#include <sys/ucontext.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "third_party/fmt/include/fmt/format.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/mutex.h"
#include "xenia/cpu/backend/backend.h"
#include "xenia/cpu/backend/code_cache.h"
#include "xenia/cpu/function.h"
#include "xenia/cpu/processor.h"
#include "xenia/memory.h"
#include "xenia/base/xps360_timeline.h"  // XPS360 6g
#include <set>
#include <chrono>

extern "C" void __real_pthread_set_name_np(pthread_t thread, const char* name);
// XPS360 5y: the raw sample dump (every sample, ~40 KB/s, ~140 MB an hour on
// /data) only for symbolizing runs; the report lines and the hot-function
// feed to way 3 stay on.
DEFINE_bool(ps5_profile_dump, false,
            "XPS360 5y: write every profiler sample to /data/xps360/profile.txt "
            "(for symbolizing on the PC).",
            "XPS360");
// XPS360 6g: start-up trace - every 100 ms until ps5_6g_boot_trace_ms after
// the process start, one line per sampled thread (guest CPUs, GPU thread):
// guest / emulator / system share and the top guest functions + emulator
// spots of that slice; the 6c accounting logs every guest thread's waits at
// the first VdSwap. Diagnostics only (off). Defined in xboxkrnl_video.cc.
DECLARE_bool(ps5_6g_boot_trace);
DECLARE_int32(ps5_6g_boot_trace_ms);
// XPS360 6h: lean mode - nothing extra running during play.
DEFINE_bool(ps5_profiler, false,
            "XPS360 6h: the sampling profiler at full rate (8 hot threads "
            "signalled 1000x a second) with its 5 s report lines. Off: sparse "
            "samples (ps5_hot_sample_ms) feed way 3's hot functions only.",
            "XPS360");
DEFINE_uint32(ps5_hot_sample_ms, 20,
              "XPS360 6h: with ps5_profiler off, ms between samples for the "
              "way-3 hot feed (x10 while no guest JIT code was sampled).",
              "XPS360");
DEFINE_bool(ps5_thread_lean_priority, true,
            "XPS360 6h: threads that hold locks the GPU thread or the guest "
            "needs (pipeline creation/optimizer/cache saver, Mesa disk$, JIT "
            "ahead/bulk) at 700 like the guest instead of 710-767.",
            "XPS360");
DECLARE_bool(ps5_thread_flat_priority);  // base/threading_ps5.cc (6h)
extern "C" int scePthreadSetprio(pthread_t thread, int priority);  // XPS360 5v
extern "C" void XPS360Way3Hot(uint32_t address);
extern "C" uint32_t XPS360Way3GuestForHost(uint64_t host);
extern "C" uint32_t XPS360Way3HostStart(uint64_t host, uint64_t* start);  // XPS360 6u
void XPS360SyscallSetGpuThread(pthread_t thread);  // syscall_stats_ps5.cc
void XPS360SyscallSetGpuThread2(pthread_t thread);  // XPS360 3j: GPU Builder
void XPS360SyscallReport(double seconds);
void XPS360FastClockTick();  // XPS360 4b: syscall_stats_ps5.cc
void XPS360StallDump(const char* why);  // XPS360 5j: below
void XPS360LogThreadPriorities(const char* when);  // XPS360 5v: below
std::string XPS360ThreadPriority(pthread_t thread);  // XPS360 5v: below
namespace xe { namespace kernel { extern void (*xps360_stall_hook)(const char*); } }

namespace {
constexpr uintptr_t kEbootBase = 0x400000;
constexpr uintptr_t kEbootEnd = 0x400000 + (256u << 20);
constexpr uintptr_t kJitBase = 0xA0000000;
constexpr uintptr_t kJitEnd = 0xA0000000 + (1ull << 30);
constexpr int kSampleSignal = SIGPROF;
constexpr size_t kMaxThreads = 192;
constexpr size_t kMaxTargets = 10;
constexpr size_t kRing = 16384;  // > 5 s at 1 kHz

struct ProfThread {
  pthread_t thread;
  char name[40];
  // XPS360 5j: stall snapshot (written by the thread's own SIGPROF handler).
  std::atomic<uint32_t> snap_done{0};
  uintptr_t snap_rip = 0, snap_rsp = 0, snap_rbp = 0;
  uint32_t snap_words = 0;  // valid qwords in snap_stack (0: unreadable)
  uintptr_t snap_stack[512];  // 4 KiB from rsp up
};

// A sampled thread: the handler appends, the reporter drains.
struct Target {
  pthread_t thread;
  char name[40];
  std::atomic<uint32_t> head{0};
  uint32_t tail = 0;
  uintptr_t rips[kRing];
  uintptr_t callers[kRing];  // GPU run 3: [rsp] at the sample (a system call's caller)
};

std::mutex g_lock;
ProfThread g_threads[kMaxThreads];
std::atomic<size_t> g_thread_count{0};
// XPS360 5j: stall snapshot request (0 = none) and the pipe its handler
// copies the interrupted stack through (write() fails with EFAULT on an
// unmapped page instead of faulting in the handler).
std::atomic<uint32_t> g_snap_seq{0};
std::atomic<bool> g_snap_pipe_busy{false};
int g_snap_pipe[2] = {-1, -1};
Target g_targets[kMaxTargets];
std::atomic<size_t> g_target_count{0};
bool g_started = false;
// XPS360 6h: sparse sampling period (ms), set by the report.
std::atomic<uint32_t> g_6h_sparse_ms{20};
int g_dump_fd = -1;
xe::cpu::Processor* g_processor = nullptr;
}  // namespace
#include "xenia/app_ps5/xps360_7o_place.inc"  // XPS360 7o placement
namespace {

bool WantSampled(const char* name) {
  // Run 32: every guest CPU (run 31: guest CPU 3 alone held intros at 40).
  return std::strncmp(name, "GPU Commands", 12) == 0 ||
         std::strncmp(name, "GPU Builder", 11) == 0 ||  // XPS360 3j: thread B
         std::strncmp(name, "Guest CPU ", 10) == 0;
}

// XPS360 5j: this thread's registers + 4 KiB of its stack for the stall dump.
// Async-signal-safe: atomics, write/read on a pipe, no locks.
void SnapshotSelf(const ucontext_t* uc, pthread_t self, uint32_t seq) {
  const size_t n = g_thread_count.load(std::memory_order_acquire);
  for (size_t i = 0; i < n && i < kMaxThreads; ++i) {
    ProfThread& t = g_threads[i];
    if (!pthread_equal(t.thread, self)) continue;
    if (t.snap_done.load(std::memory_order_relaxed) == seq) return;
    t.snap_rip = uintptr_t(uc->uc_mcontext.mc_rip);
    t.snap_rsp = uintptr_t(uc->uc_mcontext.mc_rsp);
    t.snap_rbp = uintptr_t(uc->uc_mcontext.mc_rbp);
    t.snap_words = 0;
    // Another thread's handler may be copying right now (the sampler's
    // signal lands on targets during a dump): wait for the pipe (~1 ms).
    bool got_pipe = false;
    for (int spin = 0; spin < 50000 && g_snap_pipe[0] >= 0; ++spin) {
      if (!g_snap_pipe_busy.exchange(true)) {
        got_pipe = true;
        break;
      }
      __builtin_ia32_pause();
    }
    if (got_pipe) {
      // Page by page: stop at the first page the kernel can't read.
      uintptr_t at = t.snap_rsp & ~uintptr_t(7);
      size_t got = 0;
      while (got < sizeof(t.snap_stack)) {
        size_t chunk = 4096 - (at & 4095);
        if (chunk > sizeof(t.snap_stack) - got) chunk = sizeof(t.snap_stack) - got;
        const ssize_t w = ::write(g_snap_pipe[1], reinterpret_cast<const void*>(at), chunk);
        if (w <= 0) break;
        // Whatever went in comes out again (the pipe stays empty).
        const ssize_t r =
            ::read(g_snap_pipe[0], reinterpret_cast<uint8_t*>(t.snap_stack) + got, size_t(w));
        if (r != w) break;
        got += size_t(w);
        at += size_t(w);
        if (size_t(w) != chunk) break;
      }
      t.snap_words = uint32_t(got / 8);
      g_snap_pipe_busy.store(false);
    }
    t.snap_done.store(seq, std::memory_order_release);
    return;
  }
}

void OnSample(int, siginfo_t*, void* context) {
  auto* uc = static_cast<ucontext_t*>(context);
  const pthread_t self = pthread_self();
  if (const uint32_t seq = g_snap_seq.load(std::memory_order_acquire)) {
    SnapshotSelf(uc, self, seq);
  }
  const size_t n = g_target_count.load(std::memory_order_acquire);
  for (size_t i = 0; i < n; ++i) {
    Target& t = g_targets[i];
    if (pthread_equal(t.thread, self)) {
      x7o::NoteSample(i, n);  // XPS360 7o: which CPU it is on
      const uint32_t h = t.head.load(std::memory_order_relaxed);
      t.rips[h % kRing] = uintptr_t(uc->uc_mcontext.mc_rip);
      // [rsp] for a leaf system call; else the frame-pointer return address
      // ([rbp+8]) when rbp points into this thread's stack above rsp.
      const uintptr_t rsp = uintptr_t(uc->uc_mcontext.mc_rsp);
      const uintptr_t rbp = uintptr_t(uc->uc_mcontext.mc_rbp);
      uintptr_t caller = *reinterpret_cast<const uintptr_t*>(rsp);
      if (!(caller >= kEbootBase && caller < kEbootEnd) && rbp >= rsp &&
          rbp < rsp + (1u << 20) && !(rbp & 7)) {
        caller = *reinterpret_cast<const uintptr_t*>(rbp + 8);
      }
      t.callers[h % kRing] = caller;
      t.head.store(h + 1, std::memory_order_release);
      return;
    }
  }
}

// XPS360 6g: one start-up slice (ps5_6g_boot_trace), on the sampler thread.
// Reads the rings with its own cursors (the 5 s report keeps its own).
uint32_t g_6g_tail[kMaxTargets] = {};
void X6gBootSlice() {
  static double next_ms = 0;
  static bool done = false;
  if (done) return;
  const double now_ms = xps360::timeline::NowMs();
  if (now_ms > double(cvars::ps5_6g_boot_trace_ms)) {
    done = true;
    XELOGI("XPS360 6g boot trace: end at +{:.0f} ms", now_ms);
    return;
  }
  if (now_ms < next_ms) return;
  next_ms = now_ms + 100.0;
  xe::cpu::backend::CodeCache* code_cache =
      g_processor && g_processor->backend()
          ? g_processor->backend()->code_cache()
          : nullptr;
  auto guest_of = [&](uintptr_t rip) -> uint32_t {
    if (rip >= kJitBase && rip < kJitEnd) {
      if (!code_cache) return 0;
      auto global_lock = xe::global_critical_region::AcquireDirect();
      auto* f = code_cache->LookupFunction(rip);
      return f ? f->address() : 0;
    }
    return XPS360Way3GuestForHost(rip);
  };
  const size_t n = g_target_count.load(std::memory_order_acquire);
  for (size_t i = 0; i < n; ++i) {
    Target& t = g_targets[i];  // (not the 5b anchor: different next line)
    const uint32_t head = t.head.load(std::memory_order_acquire);
    uint32_t tail = g_6g_tail[i];
    if (head - tail > kRing) tail = head - kRing;
    g_6g_tail[i] = head;
    const uint32_t count = head - tail;
    if (!count) continue;
    uint32_t guest = 0, eboot = 0, other = 0;
    std::unordered_map<uint64_t, uint32_t> funcs, spots, sys;
    for (uint32_t k = tail; k != head; ++k) {
      const uintptr_t rip = t.rips[k % kRing];
      const bool is_guest =
          (rip >= kJitBase && rip < kJitEnd) || XPS360Way3GuestForHost(rip);
      if (is_guest) {
        ++guest;
        const uint32_t g = guest_of(rip);
        const uint32_t c = guest_of(t.callers[k % kRing]);
        ++funcs[(uint64_t(g) << 32) | (c != g ? c : 0)];
      } else if (rip >= kEbootBase && rip < kEbootEnd) {
        ++eboot;
        ++spots[rip - kEbootBase];
      } else {
        ++other;
        const uintptr_t caller = t.callers[k % kRing];
        if (caller >= kEbootBase && caller < kEbootEnd) ++sys[caller - kEbootBase];
      }
    }
    auto top = [](const std::unordered_map<uint64_t, uint32_t>& m, size_t k,
                  bool pair) {
      std::vector<std::pair<uint32_t, uint64_t>> v;
      for (auto& [a, c] : m) v.push_back({c, a});
      std::sort(v.rbegin(), v.rend());
      std::string s;
      for (size_t j = 0; j < v.size() && j < k; ++j) {
        if (pair) {
          s += fmt::format(" {:08X}", uint32_t(v[j].second >> 32));
          if (uint32_t(v[j].second)) {
            s += fmt::format("<{:08X}", uint32_t(v[j].second));
          }
          s += fmt::format(":{}", v[j].first);
        } else {
          s += fmt::format(" {:x}:{}", v[j].second, v[j].first);
        }
      }
      return s;
    };
    XELOGI(
        "XPS360 6g boot +{:.0f} ms '{}' {}: guest {}% emu {}% sys {}% |{} |"
        " emu{} | sys from{}",
        now_ms, t.name, count, 100 * guest / count, 100 * eboot / count,
        100 * other / count, top(funcs, 4, true), top(spots, 3, false),
        top(sys, 3, false));
  }
}

void SamplerLoop() {
  __real_pthread_set_name_np(pthread_self(), "XPS360 Sampler");
  // XPS360 6h: with ps5_profiler off (default) the thread wakes every 10 ms
  // and samples every g_6h_sparse_ms (the way-3 hot feed only) instead of
  // signalling 8 hot threads 1000x a second.
  uint64_t ms = 0, next_clock = 0, next_sample = 0;
  for (uint32_t pass = 0;; ++pass) {
    const bool full = cvars::ps5_profiler || cvars::ps5_6g_boot_trace;
    const uint32_t step = full ? 1 : 10;
    usleep(step * 1000);
    ms += step;
    // XPS360 4b: this thread keeps the userspace clock fitted to the kernel's
    // (about twice a second), so no game thread pays for it.
    if (ms >= next_clock) {
      next_clock = ms + 512;
      XPS360FastClockTick();
    }
    const uint32_t every =
        full ? 1 : std::max<uint32_t>(step, g_6h_sparse_ms.load(std::memory_order_relaxed));
    if (ms >= next_sample) {  // XPS360 6h sparse
      next_sample = ms + every;
      x7o::NewPass();  // XPS360 7o
      const size_t n = g_target_count.load(std::memory_order_acquire);
      for (size_t i = 0; i < n; ++i) {
        pthread_kill(g_targets[i].thread, kSampleSignal);
      }
    }
    if (cvars::ps5_6g_boot_trace && (pass & 15) == 0) {  // XPS360 6g
      X6gBootSlice();
    }
  }
}

void AddTargetLocked(pthread_t thread, const char* name) {
  const size_t n = g_target_count.load(std::memory_order_relaxed);
  if (n >= kMaxTargets) return;
  for (size_t i = 0; i < n; ++i) {
    if (pthread_equal(g_targets[i].thread, thread)) return;
  }
  Target& t = g_targets[n];
  t.thread = thread;
  std::snprintf(t.name, sizeof(t.name), "%s", name);
  g_target_count.store(n + 1, std::memory_order_release);
}
}  // namespace

// Link-time wrapper (--wrap=pthread_set_name_np): every thread name lands here.
extern "C" void __wrap_pthread_set_name_np(pthread_t thread, const char* name) {
  __real_pthread_set_name_np(thread, name);
  if (!name || !*name) return;
  // XPS360 5v: the way-3 compile workers (each names itself first thing) run
  // at the title's lowest priority. PS5 priorities run 256 (highest) to 767
  // (lowest), a title's threads start at 700; way 3's own "lowest" (the
  // minimum of SCHED_OTHER) is not the lowest there, so ten CPU-bound LLVM
  // compiles competed with the game's threads while the AOT ran. Here, not in
  // way3_ps5.cc: that file's text is part of the w3pack key.
  // XPS360 5v2: background compile/cache threads below the guest CPUs (700,
  // FIFO, no time slicing at equal priority): Vulkan pipeline creation 710
  // (frames wait for it, but guest code must not), Mesa's disk-cache queue
  // threads ("disk$N") and our VkPipelineCache saver 767.
  // XPS360 6h: lean (ps5_thread_lean_priority, on): the threads that hold a
  // lock the GPU thread or the guest needs (pipeline creation + optimizer and
  // the VkPipelineCache saver: RADV's cache; Mesa disk$; the JIT ahead/bulk
  // threads: the global lock) run at 700 like the guest, never below it.
  // Way-3 workers (CPU-bound LLVM) stay at 767. Flat
  // (ps5_thread_flat_priority): everything 700.
  struct Rule { const char* prefix; int priority; int lean; };
  static constexpr Rule kRules[] = {{"WAY3 worker ", 767, 767},
                                    {"Vulkan Pipeline", 710, 700},
                                    {"disk$", 767, 700},
                                    {"XPS360 Pipeline Cache", 767, 700},
                                    {"XPS360 Pipeline Optimizer", 767, 700},
                                    // XPS360 6c: pthread attrs don't set it on
                                    // the PS5 (they ran at 700 = guest CPUs).
                                    {"Guest JIT ahead", 720, 700},
                                    {"Guest JIT bulk", 767, 700}};
  for (const Rule& rule : kRules) {
    if (std::strncmp(name, rule.prefix, std::strlen(rule.prefix)) != 0) continue;
    const int priority = cvars::ps5_thread_flat_priority ? 700  // XPS360 6h
                         : cvars::ps5_thread_lean_priority ? rule.lean
                                                           : rule.priority;
    int p0 = -1, p1 = -1;
    sched_param s0{}, s1{};
    pthread_getschedparam(thread, &p0, &s0);
    const int rc = scePthreadSetprio(thread, priority);
    pthread_getschedparam(thread, &p1, &s1);
    static std::atomic<uint32_t> told{0};
    const uint32_t bit = 1u << (&rule - kRules);
    if (!(told.fetch_or(bit) & bit)) {
      XELOGI("XPS360 5v: '{}' priority {}/{} -> {}/{} (scePthreadSetprio {} rc {:x})", name,
             s0.sched_priority, p0, s1.sched_priority, p1, priority, uint32_t(rc));
    }
    break;
  }
  x7o::PlaceNamed(thread, name);  // XPS360 7o placement
  std::lock_guard<std::mutex> lock(g_lock);
  if (WantSampled(name)) AddTargetLocked(thread, name);
  if (std::strncmp(name, "GPU Commands", 12) == 0) XPS360SyscallSetGpuThread(thread);
  if (std::strncmp(name, "GPU Builder", 11) == 0) XPS360SyscallSetGpuThread2(thread);  // XPS360 3j
  const size_t count = g_thread_count.load(std::memory_order_relaxed);
  for (size_t i = 0; i < count; ++i) {
    if (pthread_equal(g_threads[i].thread, thread)) {
      std::snprintf(g_threads[i].name, sizeof(g_threads[i].name), "%s", name);
      return;
    }
  }
  if (count >= kMaxThreads) return;
  ProfThread& t = g_threads[count];
  t.thread = thread;
  std::snprintf(t.name, sizeof(t.name), "%s", name);
  g_thread_count.store(count + 1, std::memory_order_release);
}

void XPS360ProfilerSetProcessor(xe::cpu::Processor* processor) {
  g_processor = processor;
}

void XPS360ProfilerStart() {
  if (g_started) return;
  g_started = true;
  struct sigaction sa = {};
  sa.sa_sigaction = OnSample;
  // On the thread's signal stack (Edge gives every thread one): guest CPU
  // threads run on demand-backed fiber stacks.
  sa.sa_flags = SA_SIGINFO | SA_RESTART | SA_ONSTACK;
  sigemptyset(&sa.sa_mask);
  sigaction(kSampleSignal, &sa, nullptr);
  if (::pipe(g_snap_pipe) != 0) g_snap_pipe[0] = g_snap_pipe[1] = -1;  // 5j
  if (cvars::ps5_profile_dump)  // XPS360 5y
  g_dump_fd = ::open("/data/xps360/profile.txt",
                     O_WRONLY | O_CREAT | O_TRUNC | O_APPEND, 0666);
  std::thread(SamplerLoop).detach();
  xe::kernel::xps360_stall_hook = &XPS360StallDump;  // 5j
}

// XPS360 6u: native (way-3) functions sampled with ps5_profile_dump: start,
// furthest sampled offset, samples. Each one with >= 8 samples gets its host
// code written to /data/xps360/w3code/<guest>.bin (start .. furthest sample
// + 16 bytes; again when a later sample lies further), for llvm-objdump on
// the PC. Reporter thread only.
struct X6uFunc {
  uint64_t start = 0, max_off = 0;
  uint32_t samples = 0, dumped_len = 0;
};
std::unordered_map<uint32_t, X6uFunc> x6u_funcs;
void X6uDumpCode() {
  static bool dir = false;
  if (!dir) {
    ::mkdir("/data/xps360/w3code", 0777);
    dir = true;
  }
  for (auto& [guest, f] : x6u_funcs) {
    if (f.samples < 8 || !f.start) continue;
    const uint64_t len = f.max_off + 16;
    if (len <= f.dumped_len || len > (256u << 10)) continue;
    const int fd = ::open(fmt::format("/data/xps360/w3code/{:08X}.bin", guest).c_str(),
                          O_WRONLY | O_CREAT | O_TRUNC, 0666);
    if (fd < 0) continue;
    ::write(fd, reinterpret_cast<const void*>(f.start), size_t(len));
    ::close(fd);
    f.dumped_len = uint32_t(len);
  }
}

// Called by the watchdog: |seconds| since the previous report.
void XPS360ProfilerReport(double seconds) {
  const size_t n = g_target_count.load(std::memory_order_acquire);
  x7o::Report(n, [](size_t i) { return g_targets[i].name; });  // XPS360 7o
  xe::cpu::backend::CodeCache* code_cache =
      g_processor && g_processor->backend()
          ? g_processor->backend()->code_cache()
          : nullptr;
  std::string dump;
  // The code map grows under the global lock (code_cache_base.h), so a lookup
  // takes it - but only per distinct address, once per report, never around
  // the formatting and logging (that held it ~12 ms every 5 s and froze every
  // guest CPU and the GPU thread: most of the driving hitches).
  // XPS360 6h: report lines only with ps5_profiler; the hot feed always.
  const bool x6h_log = cvars::ps5_profiler;
  const bool x6h_sparse = !cvars::ps5_profiler && !cvars::ps5_6g_boot_trace;
  uint64_t x6h_jit_samples = 0;
  std::unordered_map<uintptr_t, uint32_t> jit_guest;
  auto lookup_jit = [&](uintptr_t rip) -> uint32_t {
    auto it = jit_guest.find(rip);
    if (it != jit_guest.end()) return it->second;
    uint32_t guest = 0;
    if (code_cache) {
      auto global_lock = xe::global_critical_region::AcquireDirect();
      if (auto* f = code_cache->LookupFunction(rip)) guest = f->address();
    }
    jit_guest.emplace(rip, guest);
    return guest;
  };
  for (size_t i = 0; i < n; ++i) {
    Target& t = g_targets[i];
    const uint32_t head = t.head.load(std::memory_order_acquire);
    uint32_t tail = t.tail;
    if (head - tail > kRing) tail = head - kRing;
    const uint32_t count = head - tail;
    t.tail = head;
    if (!count) {
      if (x6h_log) XELOGI("profile: '{}' no samples in {:.0f} s", t.name, seconds);
      continue;
    }
    uint32_t jit = 0, eboot = 0, other = 0, native = 0;
    uint64_t x6u_start = 0;  // XPS360 6u
    std::unordered_map<uintptr_t, uint32_t> eboot_spots, guest_funcs,
        other_spots, syscall_callers;
    for (uint32_t k = tail; k != head; ++k) {
      const uintptr_t rip = t.rips[k % kRing];
      if (rip >= kJitBase && rip < kJitEnd) {
        ++jit;
        const uint32_t guest = lookup_jit(rip);
        ++guest_funcs[guest];
        if (g_dump_fd >= 0) dump += fmt::format("{} g {:08X}\n", i, guest);
      } else if (uint32_t w3 = g_dump_fd >= 0 ? XPS360Way3HostStart(rip, &x6u_start)
                                               : XPS360Way3GuestForHost(rip)) {
        // GPU run 2: way-3 native code, by guest function (as the JIT's).
        ++jit;
        ++native;
        ++guest_funcs[w3];
        // XPS360 6u: + host offset in the native function; its code is
        // dumped once (X6uDumpCode) for an instruction-level profile on the PC.
        if (g_dump_fd >= 0) {
          dump += fmt::format("{} n {:08X} {:x}\n", i, w3, rip - x6u_start);
          auto& fs = x6u_funcs[w3];
          fs.start = x6u_start;
          fs.max_off = std::max<uint64_t>(fs.max_off, rip - x6u_start);
          ++fs.samples;
        }
      } else if (rip >= kEbootBase && rip < kEbootEnd) {
        ++eboot;
        ++eboot_spots[rip - kEbootBase];
        if (g_dump_fd >= 0) dump += fmt::format("{} e {:x}\n", i, rip - kEbootBase);
      } else {
        ++other;
        ++other_spots[rip & ~uintptr_t(0xFFF)];
        // GPU run 3: which emulator code made this system call.
        const uintptr_t caller = t.callers[k % kRing];
        if (caller >= kEbootBase && caller < kEbootEnd) ++syscall_callers[caller - kEbootBase];
        if (g_dump_fd >= 0) dump += fmt::format("{} o {:x}\n", i, rip);
      }
    }
    auto top = [](const std::unordered_map<uintptr_t, uint32_t>& m, size_t k,
                  const char* fmt_hex) {
      std::vector<std::pair<uint32_t, uintptr_t>> v;
      for (auto& [a, c] : m) v.push_back({c, a});
      std::sort(v.rbegin(), v.rend());
      std::string s;
      for (size_t j = 0; j < v.size() && j < k; ++j) {
        s += fmt::format(fmt::runtime(fmt_hex), v[j].second, v[j].first);
      }
      return s;
    };
    x6h_jit_samples += jit - native;
    if (x6h_log) XELOGI("profile: '{}' {} samples: guest code {:.0f}% (native {:.0f}%), emulator "
           "{:.0f}%, system {:.0f}%",
           t.name, count, 100.0 * jit / count, 100.0 * native / count,
           100.0 * eboot / count, 100.0 * other / count);
    if (x6h_log && eboot) {
      XELOGI("profile:   emulator top (link addr:samples){}",
             top(eboot_spots, 12, " {:x}:{}"));
    }
    if (x6h_log && !syscall_callers.empty()) {
      XELOGI("profile:   system calls made from (link addr:samples){}",
             top(syscall_callers, 12, " {:x}:{}"));
    }
    if (jit) {
      if (x6h_log) XELOGI("profile:   guest functions (addr:samples){}",
             top(guest_funcs, 12, " {:08X}:{}"));
      // Run 84: way 3 makes these native first. XPS360 6h: one sample is
      // enough when sampling sparsely.
      for (auto& [a, c] : guest_funcs) {
        if (x6h_sparse && a && c == 1) XPS360Way3Hot(uint32_t(a));  // XPS360 6h
        if (a && c >= 2) XPS360Way3Hot(uint32_t(a));
      }
      // The code of each hot guest function, once (big-endian PowerPC
      // words), for disassembly on the PC: the busiest three per thread.
      static std::set<uint32_t> dumped;
      std::vector<std::pair<uint32_t, uintptr_t>> hot;
      for (auto& [a, c] : guest_funcs) hot.push_back({c, a});
      std::sort(hot.rbegin(), hot.rend());
      for (size_t h = 0; x6h_log && h < hot.size() && h < 3; ++h) {
        const uint32_t addr = uint32_t(hot[h].second);
        if (!addr || hot[h].first * 10 < count || dumped.count(addr)) continue;
        dumped.insert(addr);
        auto* mem = g_processor ? g_processor->memory() : nullptr;
        if (!mem) continue;
        const uint8_t* code = mem->TranslateVirtual<const uint8_t*>(addr);
        if (!code) continue;
        for (int line = 0; line < 8; ++line) {
          std::string words;
          for (int w = 0; w < 16; ++w) {
            const uint8_t* b = code + (line * 16 + w) * 4;
            words += fmt::format("{:02x}{:02x}{:02x}{:02x} ", b[0], b[1], b[2],
                                 b[3]);
          }
          XELOGI("profile: code {:08X}: {}", addr + line * 64, words);
        }
      }
    }
    if (x6h_log && other) {
      XELOGI("profile:   system pages (addr:samples){}",
             top(other_spots, 6, " {:x}:{}"));
    }
  }
  // XPS360 6h: no guest JIT code seen = nothing left for the hot feed:
  // sample 10x less often until JIT code shows up again.
  g_6h_sparse_ms.store(std::max<uint32_t>(1, cvars::ps5_hot_sample_ms) *
                           (x6h_jit_samples ? 1u : 10u),
                       std::memory_order_relaxed);
  if (g_dump_fd >= 0) X6uDumpCode();  // XPS360 6u
  if (g_dump_fd >= 0 && !dump.empty()) {
    ::write(g_dump_fd, dump.data(), dump.size());
  }
  XPS360SyscallReport(seconds);
  // XPS360 5v: every named thread's host priority, ~30 s in and every 2 min
  // (PS5: 256 = highest .. 767 = lowest, a title's first thread runs at 700).
  static uint32_t reports = 0;
  if (++reports % 24 == 6) {
    XPS360LogThreadPriorities("report");
  }
}

// XPS360 5v: "name:priority/policy" for every registered thread. Read-only.
std::string XPS360ThreadPriority(pthread_t thread) {
  int policy = -1;
  sched_param sp{};
  const int r = pthread_getschedparam(thread, &policy, &sp);
  if (r != 0) return fmt::format("err{}", r);
  return fmt::format("{}/{}", sp.sched_priority, policy);
}
void XPS360LogThreadPriorities(const char* when) {
  std::string s;
  const size_t n = g_thread_count.load(std::memory_order_acquire);
  for (size_t i = 0; i < n && i < kMaxThreads; ++i) {
    s += fmt::format(" '{}':{}", g_threads[i].name, XPS360ThreadPriority(g_threads[i].thread));
  }
  XELOGI("XPS360 5v threads ({}): FIFO {}..{} OTHER {}..{} (policy FIFO={} OTHER={} RR={}); "
         "this {};{}",
         when, sched_get_priority_min(SCHED_FIFO), sched_get_priority_max(SCHED_FIFO),
         sched_get_priority_min(SCHED_OTHER), sched_get_priority_max(SCHED_OTHER), SCHED_FIFO,
         SCHED_OTHER, SCHED_RR, XPS360ThreadPriority(pthread_self()), s);
}

// ---------------------------------------------------------------------------
// XPS360 5j: stall dump. Called by the guest scheduler's watchdog when guest
// CPUs stop switching fibers (or no guest frame comes), and by the way-3
// stats thread when the AOT stops moving. Every registered host thread is
// asked (SIGPROF) for its registers and 4 KiB of its stack; the log gets one
// line per thread: where it is (eboot link address / JIT / way-3 native
// guest function / system), the return addresses found on its stack (eboot
// link addresses, innermost first: llvm-symbolizer on the PC with the
// archived ELF), and which of the locks every guest CPU, the AOT and the
// profiler share it holds. Takes no lock the stalled threads could hold
// (the global lock only with try_lock).
namespace xe { namespace memory { namespace ps5 { uintptr_t LockHolder(); } } }
extern "C" uintptr_t XPS360Way3JitLockHolder(uint64_t* held_ms, uint32_t* phase);
extern "C" void XPS360Way3DumpState();
extern "C" uint32_t XPS360Way3HostStart(uint64_t host, uint64_t* start);
void XPS360StallDump(const char* why) {
  static std::atomic<int> dumps{0};
  static std::atomic<int64_t> last_ms{0};
  const int64_t now_ms = int64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count());
  static std::atomic<bool> busy{false};
  if (busy.exchange(true)) return;
  if (dumps.load() >= 6 || (last_ms.load() && now_ms - last_ms.load() < 20000)) {
    busy.store(false);
    return;
  }
  dumps.fetch_add(1);
  last_ms.store(now_ms);
  // Holders first (the snapshot below takes a while).
  auto& gm = xe::global_critical_region::mutex();
  const std::thread::id gowner = gm.xps360_owner();
  pthread_t gown_pt{};
  static_assert(sizeof(std::thread::id) == sizeof(pthread_t), "thread id layout");
  std::memcpy(&gown_pt, &gowner, sizeof(gown_pt));
  const bool gheld = gowner != std::thread::id();
  const uintptr_t gsite = gm.xps360_site();
  const uint64_t gheld_ms =
      gheld ? (__builtin_ia32_rdtsc() - gm.xps360_acquired()) / 1596000ull : 0;
  const uintptr_t mem_holder = xe::memory::ps5::LockHolder();
  uint64_t jit_ms = 0;
  uint32_t jit_phase = 0;
  const uintptr_t jit_holder = XPS360Way3JitLockHolder(&jit_ms, &jit_phase);
  XELOGW("XPS360 5j STALL DUMP #{} ({}): global lock {} (site e:{:x}, held {} ms, "
         "recursion {}); memory lock holder {:x}; way-3 JIT lock holder {:x} (phase {}, "
         "{} ms)",
         dumps.load(), why, gheld ? "HELD" : "free",
         gsite >= kEbootBase && gsite < kEbootEnd ? gsite - kEbootBase : gsite, gheld_ms,
         gm.xps360_recursion(), mem_holder, jit_holder, jit_phase, jit_ms);
  XPS360Way3DumpState();
  // XPS360 5v: a lock holder that never named itself is registered now, so it
  // gets a snapshot line too (run n5a: the lock everyone waited on was held by
  // none of the named threads).
  auto adopt = [&](pthread_t holder, const char* what) {
    if (!holder || pthread_equal(holder, pthread_self())) return;
    std::lock_guard<std::mutex> lock(g_lock);
    const size_t count = g_thread_count.load(std::memory_order_relaxed);
    for (size_t i = 0; i < count; ++i) {
      if (pthread_equal(g_threads[i].thread, holder)) return;
    }
    if (count >= kMaxThreads) return;
    std::snprintf(g_threads[count].name, sizeof(g_threads[count].name), "%s", what);
    g_threads[count].thread = holder;
    g_thread_count.store(count + 1, std::memory_order_release);
    XELOGW("XPS360 5v: {} is an unnamed thread ({:x})", what, uintptr_t(holder));
  };
  if (gheld) adopt(gown_pt, "(global lock owner)");
  if (mem_holder) adopt(pthread_t(mem_holder), "(memory lock owner)");
  if (jit_holder) adopt(pthread_t(jit_holder), "(way-3 JIT lock owner)");
  // Ask every thread for its snapshot, one at a time (the pipe is shared).
  static uint32_t seq_counter = 0;
  const uint32_t seq = ++seq_counter;
  const size_t n = g_thread_count.load(std::memory_order_acquire);
  const pthread_t self = pthread_self();
  g_snap_seq.store(seq, std::memory_order_release);
  for (size_t i = 0; i < n && i < kMaxThreads; ++i) {
    ProfThread& t = g_threads[i];
    if (pthread_equal(t.thread, self)) continue;
    if (pthread_kill(t.thread, kSampleSignal) != 0) continue;  // gone
    for (int w = 0; w < 100 && t.snap_done.load(std::memory_order_acquire) != seq; ++w) {
      usleep(200);
    }
  }
  g_snap_seq.store(0, std::memory_order_release);
  auto global_try = xe::global_critical_region::TryAcquire();
  xe::cpu::backend::CodeCache* code_cache =
      global_try.owns_lock() && g_processor && g_processor->backend()
          ? g_processor->backend()->code_cache()
          : nullptr;
  auto where = [&](uintptr_t a) -> std::string {
    if (a >= kEbootBase && a < kEbootEnd) return fmt::format("e:{:x}", a - kEbootBase);
    if (a >= kJitBase && a < kJitEnd) {
      uint32_t guest = 0;
      if (code_cache) {
        if (auto* f = code_cache->LookupFunction(a)) guest = f->address();
      }
      return guest ? fmt::format("jit:{:08X}", guest) : fmt::format("jit:{:x}", a);
    }
    uint64_t start = 0;
    if (uint32_t g = XPS360Way3HostStart(a, &start)) {
      return fmt::format("w3:{:08X}+{:x}", g, a - start);
    }
    return fmt::format("sys:{:x}", a);
  };
  for (size_t i = 0; i < n && i < kMaxThreads; ++i) {
    ProfThread& t = g_threads[i];
    if (pthread_equal(t.thread, self)) continue;
    std::string flags;
    if (gheld && pthread_equal(t.thread, gown_pt)) flags += " [HOLDS GLOBAL LOCK]";
    if (mem_holder && pthread_equal(t.thread, pthread_t(mem_holder))) flags += " [HOLDS MEMORY LOCK]";
    if (jit_holder && pthread_equal(t.thread, pthread_t(jit_holder))) flags += " [HOLDS WAY-3 JIT LOCK]";
    flags += " prio " + XPS360ThreadPriority(t.thread);  // XPS360 5v
    if (t.snap_done.load(std::memory_order_acquire) != seq) {
      XELOGW("XPS360 5j   '{}'{}: no answer", t.name, flags);
      continue;
    }
    std::string frames;
    int shown = 0;
    for (uint32_t k = 0; k < t.snap_words && shown < 28; ++k) {
      const uintptr_t v = t.snap_stack[k];
      const bool eboot = v >= kEbootBase && v < kEbootEnd;
      const bool jit = v >= kJitBase && v < kJitEnd;
      uint64_t start = 0;
      const bool w3 = !eboot && !jit && v > 0x100000000ull && XPS360Way3HostStart(v, &start);
      if (!eboot && !jit && !w3) continue;
      frames += " " + where(v);
      ++shown;
    }
    XELOGW("XPS360 5j   '{}'{}: at {} rsp {:x} rbp {:x} | stack ({} qwords):{}", t.name, flags,
           where(t.snap_rip), t.snap_rsp, t.snap_rbp, t.snap_words, frames);
  }
  if (global_try.owns_lock()) global_try.unlock();
  XELOGW("XPS360 5j STALL DUMP #{} end", dumps.load());
  busy.store(false);
}
