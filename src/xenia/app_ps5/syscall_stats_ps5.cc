/**
 * XPS360: count and time every kernel call by kind, on the GPU command thread
 * and on all other threads (linker --wrap, see tools/link-title.sh). The
 * profiler shows the GPU thread spends ~35% of its time in the kernel; this
 * says which calls. Reported every 5 s with the profile (XPS360SyscallReport).
 *
 * XPS360 4b (playbook P1, zero system calls in the steady state): two of the
 * wrappers now also answer in userspace, each behind its own switch:
 *  - clock_gettime / gettimeofday (ps5_tsc_clock): the monotonic, uptime and
 *    wall clocks are read from the TSC, as a vDSO would. A system call here
 *    costs 0.9-20 us; the game's main thread made most of the ~107,000 a
 *    second (p0b), nearly all through libc++ (steady_clock / system_clock ::
 *    now() inside condition_variable::wait_for). The line is fitted to the
 *    kernel's own clocks and re-fitted about twice a second, so absolute
 *    times handed to pthread_cond_timedwait still mean what the kernel means.
 *  - pthread_mutex_lock (ps5_mutex_spin): try, then pause-spin ~40 us, then
 *    sleep in the kernel. Every std::mutex and the driver's locks at once.
 */
#include <sys/types.h>
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <semaphore.h>
#include <sys/event.h>
#include <sys/mman.h>
#include <sys/filio.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <string>

#include "third_party/fmt/include/fmt/format.h"
#include "xenia/base/clock.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/profiling.h"
#include "xenia/base/xps360_p1.h"
#include "xenia/base/xps360_stats.h"
#include "xenia/base/xps360_cc_meter.h"  // XPS360 cc-a include

#include <cstring>
#include <unordered_map>
#include <vector>

// XPS360 4b: the P1 switches (declared for the tree in base/xps360_p1.h).
DEFINE_bool(ps5_tsc_clock, true,
            "XPS360: clock_gettime and gettimeofday are answered from the TSC "
            "in userspace (fitted to the kernel's clocks, re-fitted twice a "
            "second). Off: every call is a system call, as before.",
            "XPS360");
DEFINE_bool(ps5_mutex_spin, true,
            "XPS360: a contended pthread mutex (every std::mutex) spins ~40 us "
            "before it sleeps in the kernel, and the emulator's own spin locks "
            "no longer sched_yield. Off: as before.",
            "XPS360");
// XPS360 6v (yield backoff cvar)
DEFINE_bool(ps5_yield_backoff, true,
            "XPS360 6v: a thread that keeps calling sched_yield back to back "
            "(about 200 us of it) sleeps 100 us per call instead, so a lock "
            "holder at a lower priority runs (the PS5 schedules by strict "
            "priority; the heap's arena spin locks yield). Off: as before.",
            "XPS360");
DEFINE_uint32(ps5_idle_spin_us, 100,
              "XPS360: a guest CPU's dispatch thread with nothing to run spins "
              "this many microseconds before it sleeps in the kernel (a sleep "
              "and its wake are two system calls, one of them on the thread "
              "that wakes it). 0: sleeps at once, as before.",
              "XPS360");
DEFINE_bool(ps5_gpu_idle_spin, true,
            "XPS360: the GPU command thread pauses instead of calling "
            "sched_yield while it waits for commands (~32,000 system calls a "
            "second in GTA IV). Off: as before.",
            "XPS360");
DEFINE_bool(ps5_wait_poll_fast, true,
            "XPS360: a host wait with a zero timeout (the guest scheduler's "
            "re-polls) answers 'not signaled' without reading the clock. Off: "
            "as before.",
            "XPS360");
DEFINE_bool(ps5_fast_uptime, true,
            "XPS360: host uptime from the TSC with one multiply instead of two "
            "divisions. Off: as before.",
            "XPS360");
DEFINE_bool(ps5_syscall_stats, false,  // XPS360 6h off
            "XPS360: count and time the wrapped calls (the 'system calls + "
            "libc' log lines). Off: the wrappers only pass through - use it to "
            "measure frame rate without the counters' own cost.",
            "XPS360");

// XPS360 4e (memcall sites).
// XPS360 5g: libc counting (memcpy & co.) only on request.
DEFINE_bool(ps5_libc_stats, false,
            "XPS360: also count memcpy/memmove/memset/memcmp/strlen (and the "
            "GPU thread's memcpy call sites). Off: those wrappers only pass "
            "through (they cost ~4% of the GPU thread); kernel calls are "
            "still counted.",
            "XPS360");
DEFINE_bool(ps5_memcall_sites, true,
            "XPS360: 1 in 64 memcpy/memcmp/memset/memmove calls of the GPU "
            "thread note their call site; the report prints the top sites "
            "(link addresses). Needs ps5_syscall_stats.",
            "XPS360");

namespace {
enum Kind {
  kMprotect, kSceMprotect, kClockGettime, kGettimeofday, kIoctl, kMmap, kMunmap,
  kSceMunmap, kSchedYield, kNanosleep, kUsleep, kUmtx, kCondWait, kCondTimedwait,
  kMutexLock, kSemWait, kPoll, kKevent, kMemcpy, kMemmove, kMemset, kMemcmp, kMalloc,
  kFree, kCalloc, kRealloc, kMemalign, kStrlen,
  // XPS360 4b: answered in userspace. "clock_gettime" / "gettimeofday" above
  // are now only the calls that still reach the kernel; "mutex_lock" the locks
  // taken at the first try (or every lock, with ps5_mutex_spin off).
  kClockTsc, kMutexSpun, kMutexSlept, kKinds
};
const char* kNames[kKinds] = {
    "mprotect", "sceKernelMprotect", "clock_gettime", "gettimeofday", "ioctl",
    "mmap", "munmap", "sceKernelMunmap", "sched_yield", "nanosleep", "usleep",
    "_umtx_op", "cond_wait", "cond_timedwait", "mutex_lock", "sem_wait", "poll",
    "kevent", "memcpy", "memmove", "memset", "memcmp", "malloc", "free", "calloc",
    "realloc", "posix_memalign", "strlen",
    "clock(tsc, no syscall)", "mutex_lock(spun)", "mutex_lock(slept)"};
struct Counter {
  std::atomic<uint64_t> calls{0}, ticks{0};
};
Counter g_gpu[kKinds], g_other[kKinds];
std::atomic<pthread_t> g_gpu_thread{nullptr};
std::atomic<pthread_t> g_gpu_thread2{nullptr};  // XPS360 3j: GPU Builder (thread B)

inline uint64_t Ticks() { return __builtin_ia32_rdtsc(); }
inline void Count(Kind kind, uint64_t ticks) {
  const pthread_t self = pthread_self();
  Counter& c = pthread_equal(self, g_gpu_thread.load(std::memory_order_relaxed)) ||
                       pthread_equal(self, g_gpu_thread2.load(std::memory_order_relaxed))
                   ? g_gpu[kind]
                   : g_other[kind];
  c.calls.fetch_add(1, std::memory_order_relaxed);
  c.ticks.fetch_add(ticks, std::memory_order_relaxed);
}
struct Scope {
  Kind kind;
  uint64_t t0;  // 0: counters off (XPS360 4b, ps5_syscall_stats)
  explicit Scope(Kind k) : kind(k), t0(cvars::ps5_syscall_stats ? Ticks() : 0) {}
  ~Scope() {
    if (t0) {
      Count(kind, Ticks() - t0);
    }
  }
};
}  // namespace

extern "C" {
int __real_mprotect(void*, size_t, int);
int __real_sceKernelMprotect(const void*, size_t, int);
int __real_clock_gettime(clockid_t, struct timespec*);
int __real_gettimeofday(struct timeval*, struct timezone*);
int __real_ioctl(int, unsigned long, void*);
void* __real_mmap(void*, size_t, int, int, int, off_t);
int __real_munmap(void*, size_t);
int __real_sceKernelMunmap(void*, size_t);
int __real_sched_yield(void);
int __real_nanosleep(const struct timespec*, struct timespec*);
int __real_usleep(useconds_t);
int __real__umtx_op(void*, int, unsigned long, void*, void*);
int __real_pthread_cond_wait(pthread_cond_t*, pthread_mutex_t*);
int __real_pthread_cond_timedwait(pthread_cond_t*, pthread_mutex_t*, const struct timespec*);
int __real_pthread_mutex_lock(pthread_mutex_t*);
int __real_sem_wait(sem_t*);
int __real_poll(struct pollfd*, nfds_t, int);
int __real_kevent(int, const struct kevent*, int, struct kevent*, int, const struct timespec*);
void* __real_memcpy(void*, const void*, size_t);
void* __real_memmove(void*, const void*, size_t);
void* __real_memset(void*, int, size_t);
int __real_memcmp(const void*, const void*, size_t);
void* __real_malloc(size_t);
void __real_free(void*);
void* __real_calloc(size_t, size_t);
void* __real_realloc(void*, size_t);
int __real_posix_memalign(void**, size_t, size_t);
size_t __real_strlen(const char*);
uint64_t sceKernelGetTscFrequency(void);
}  // extern "C"

// XPS360 4b: the kernel's clocks, read from the TSC.
//
//   monotonic ns = base_ns + (tsc - base_tsc) * mult / 2^32
//   (mult: the kernel clock's measured rate against the TSC - the stated TSC
//   frequency until a quarter second of readings exists)
//   wall / uptime ns = monotonic ns + offset[class]
//
// The line is anchored on one real clock_gettime(CLOCK_MONOTONIC) and re-fitted
// (Sync) about twice a second by the sampler thread, or by a reader when
// nobody has for 1.5 s. A re-fit never jumps: the new line starts where the
// old one is at that instant and leans (at most 1%) towards the kernel's
// value over the next second, so the monotonic clock stays monotonic. Only an
// error over 10 ms (the console slept) is taken in one step. The wall and
// uptime clocks are the same line plus an offset measured against the real
// clock at each re-fit; the wall clock follows a kernel step within a re-fit.
// What a caller may rely on: within a few microseconds of the kernel's answer
// (the time one system call takes is the measurement's uncertainty), so an
// absolute deadline computed from this clock and handed to
// pthread_cond_timedwait (libc++: CLOCK_REALTIME; the driver: CLOCK_MONOTONIC)
// expires when it should.
// Readers take no lock (a sequence counter guards the five words) and make no
// system call; safe from a signal handler (a reader never waits on a writer
// for more than a bounded spin, then asks the kernel).
namespace {
namespace fastclock {

constexpr int kMono = 0, kReal = 1, kUp = 2, kClasses = 3;
constexpr clockid_t kSampleId[kClasses] = {CLOCK_MONOTONIC, CLOCK_REALTIME,
                                           CLOCK_UPTIME};
constexpr int64_t kStepNs = 10 * 1000 * 1000;
constexpr uint64_t kNsPerSecond = 1000000000ull;

inline int ClassOf(clockid_t id) {
  switch (id) {
    case CLOCK_MONOTONIC:
    case CLOCK_MONOTONIC_PRECISE:
    case CLOCK_MONOTONIC_FAST:
      return kMono;
    case CLOCK_REALTIME:
    case CLOCK_REALTIME_PRECISE:
    case CLOCK_REALTIME_FAST:
      return kReal;
    case CLOCK_UPTIME:
    case CLOCK_UPTIME_PRECISE:
    case CLOCK_UPTIME_FAST:
      return kUp;
    default:
      // CPU-time clocks, CLOCK_SECOND, anything else: the kernel answers.
      return -1;
  }
}

// The published line. seq is odd while a writer stores.
std::atomic<uint32_t> seq{0};
std::atomic<uint64_t> base_tsc{0};
std::atomic<uint64_t> base_ns{0};
std::atomic<uint64_t> mult{0};
std::atomic<int64_t> offset[kClasses];
// One bit per class that can be answered here. 0: not started, or given up.
std::atomic<uint32_t> usable{0};
// 0 not started, 1 running, 2 given up (no TSC frequency / no clock).
std::atomic<uint32_t> phase{0};
std::atomic_flag syncing = ATOMIC_FLAG_INIT;

// Written once by the first Sync, before |usable| is published.
uint64_t tsc_frequency = 0;
uint64_t nominal_mult = 0;  // ns per tick, 32.32 fixed point
uint64_t stale_ticks = 0;   // a reader re-fits past this age (1.5 s)
// Sync's own (under |syncing|).
uint64_t best_window = 0;
// The first reading (or the one after a step): the kernel's own rate is
// measured from it, over a baseline that grows with the run.
uint64_t rate_tsc = 0, rate_ns = 0;

// For the report.
std::atomic<uint64_t> syncs{0}, steps{0}, fallbacks{0};
std::atomic<int64_t> last_error_ns{0}, max_error_ns{0}, last_slew_ppb{0};
std::atomic<uint64_t> last_window_ns{0};

inline uint64_t Eval(uint64_t bt, uint64_t bn, uint64_t m, uint64_t tsc) {
  // A TSC read on another core a hair "before" the anchor counts as the anchor.
  const uint64_t dt = tsc > bt ? tsc - bt : 0;
  return bn + uint64_t((static_cast<unsigned __int128>(dt) * m) >> 32);
}
inline uint64_t TicksToNs(uint64_t ticks) {
  return uint64_t((static_cast<unsigned __int128>(ticks) * nominal_mult) >> 32);
}

struct Sample {
  uint64_t tsc;     // middle of the system call
  uint64_t ns;      // what the kernel answered
  uint64_t window;  // ticks the call took: the uncertainty
};
// One real reading, bracketed by the TSC. A call that was interrupted (a much
// longer bracket than the best seen) is taken once more.
bool Take(clockid_t id, Sample* out) {
  bool have = false;
  for (int attempt = 0; attempt < 2; ++attempt) {
    timespec ts;
    const uint64_t t0 = Ticks();
    if (__real_clock_gettime(id, &ts) != 0) {
      return false;
    }
    const uint64_t t1 = Ticks();
    const uint64_t window = t1 - t0;
    if (!have || window < out->window) {
      out->tsc = t0 + window / 2;
      out->ns = uint64_t(ts.tv_sec) * kNsPerSecond + uint64_t(ts.tv_nsec);
      out->window = window;
      have = true;
    }
    if (best_window == 0 || window < best_window) {
      best_window = window;
    }
    if (window <= best_window + best_window / 2) {
      break;
    }
  }
  return true;
}

// Fit (first call) or re-fit the line to the kernel's clocks. One thread at a
// time; a second caller returns at once and reads the line as it is.
__attribute__((noinline)) void Sync() {
  if (syncing.test_and_set(std::memory_order_acquire)) {
    return;
  }
  do {
    const uint32_t ph = phase.load(std::memory_order_relaxed);
    if (ph == 2) {
      break;
    }
    if (ph == 0) {
      tsc_frequency = sceKernelGetTscFrequency();
      if (tsc_frequency < 1000000) {
        phase.store(2, std::memory_order_relaxed);
        break;
      }
      nominal_mult = uint64_t(
          (static_cast<unsigned __int128>(kNsPerSecond) << 32) / tsc_frequency);
      stale_ticks = tsc_frequency + tsc_frequency / 2;
    }
    Sample s[kClasses];
    uint32_t ok = 0;
    for (int c = 0; c < kClasses; ++c) {
      if (Take(kSampleId[c], &s[c])) {
        ok |= 1u << c;
      }
    }
    if (!(ok & (1u << kMono))) {
      usable.store(0, std::memory_order_release);
      phase.store(2, std::memory_order_relaxed);
      break;
    }
    const uint64_t bt = s[kMono].tsc;
    uint64_t bn = s[kMono].ns;
    uint64_t m = nominal_mult;
    if (ph == 0) {
      rate_tsc = bt;
      rate_ns = bn;
    } else {
      // The rate the kernel's clock really has against the TSC, once there is
      // a quarter second to measure it over. Taken only within 0.1% of the
      // stated frequency (anything else is a bad reading, not a rate).
      uint64_t rate = nominal_mult;
      if (bt > rate_tsc && bt - rate_tsc > tsc_frequency / 4 && bn > rate_ns) {
        const uint64_t measured = uint64_t(
            (static_cast<unsigned __int128>(bn - rate_ns) << 32) / (bt - rate_tsc));
        if (measured > nominal_mult - nominal_mult / 1024 &&
            measured < nominal_mult + nominal_mult / 1024) {
          rate = measured;
        }
      }
      m = rate;
      const uint64_t ours =
          Eval(base_tsc.load(std::memory_order_relaxed),
               base_ns.load(std::memory_order_relaxed),
               mult.load(std::memory_order_relaxed), bt);
      const int64_t error = int64_t(s[kMono].ns - ours);
      const int64_t noise = int64_t(TicksToNs(s[kMono].window) / 2) + 500;
      int64_t slew_ppb = 0;
      if (error > kStepNs || error < -kStepNs) {
        // The console slept, or the clock was set: no lean hides that.
        steps.fetch_add(1, std::memory_order_relaxed);
        rate_tsc = bt;
        rate_ns = bn;
        m = nominal_mult;
      } else {
        bn = ours;  // no jump: lean towards the kernel over the next second
        if (error > noise || error < -noise) {
          slew_ppb = error;  // ns over 1e9 ns
          m = uint64_t(int64_t(rate) +
                       int64_t(rate) * error / int64_t(kNsPerSecond));
        }
      }
      last_error_ns.store(error, std::memory_order_relaxed);
      last_slew_ppb.store(slew_ppb, std::memory_order_relaxed);
      last_window_ns.store(TicksToNs(s[kMono].window), std::memory_order_relaxed);
      const int64_t abs_error = error < 0 ? -error : error;
      if (abs_error > max_error_ns.load(std::memory_order_relaxed)) {
        max_error_ns.store(abs_error, std::memory_order_relaxed);
      }
    }
    int64_t off[kClasses] = {};
    for (int c = 1; c < kClasses; ++c) {
      if (!(ok & (1u << c))) {
        continue;
      }
      const int64_t measured = int64_t(s[c].ns - Eval(bt, bn, m, s[c].tsc));
      const int64_t old = offset[c].load(std::memory_order_relaxed);
      const int64_t noise = int64_t(TicksToNs(s[c].window + s[kMono].window) / 2) + 500;
      const int64_t change = measured - old;
      // Inside the measurement's uncertainty: keep the offset, so the wall
      // clock doesn't jitter by a microsecond at every re-fit.
      off[c] = (ph == 1 && change <= noise && change >= -noise) ? old : measured;
    }
    seq.fetch_add(1, std::memory_order_acq_rel);  // odd: readers wait
    base_tsc.store(bt, std::memory_order_relaxed);
    base_ns.store(bn, std::memory_order_relaxed);
    mult.store(m, std::memory_order_relaxed);
    for (int c = 0; c < kClasses; ++c) {
      offset[c].store(off[c], std::memory_order_relaxed);
    }
    seq.fetch_add(1, std::memory_order_release);
    phase.store(1, std::memory_order_relaxed);
    usable.store(ok, std::memory_order_release);
    syncs.fetch_add(1, std::memory_order_relaxed);
  } while (false);
  syncing.clear(std::memory_order_release);
}

// Nanoseconds of the class's clock, or false: the kernel must answer.
inline bool Now(int cls, uint64_t* out_ns) {
  if (!((usable.load(std::memory_order_acquire) >> cls) & 1)) {
    if (phase.load(std::memory_order_relaxed) != 0) {
      return false;
    }
    Sync();
    if (!((usable.load(std::memory_order_acquire) >> cls) & 1)) {
      return false;
    }
  }
  bool refit_tried = false;
  for (int spin = 0; spin < 4096; ++spin) {
    const uint32_t s = seq.load(std::memory_order_acquire);
    if (s & 1) {
      __builtin_ia32_pause();
      continue;
    }
    const uint64_t bt = base_tsc.load(std::memory_order_relaxed);
    const uint64_t bn = base_ns.load(std::memory_order_relaxed);
    const uint64_t m = mult.load(std::memory_order_relaxed);
    const int64_t off = offset[cls].load(std::memory_order_relaxed);
    const uint64_t tsc = Ticks();
    if (seq.load(std::memory_order_acquire) != s) {
      continue;
    }
    if (tsc > bt && tsc - bt > stale_ticks && !refit_tried) {
      // The sampler thread isn't keeping the line fresh: this caller does.
      refit_tried = true;
      Sync();
      if (!((usable.load(std::memory_order_acquire) >> cls) & 1)) {
        return false;
      }
      continue;
    }
    *out_ns = Eval(bt, bn, m, tsc) + uint64_t(off);
    return true;
  }
  // A writer was put aside in the middle of its five stores.
  fallbacks.fetch_add(1, std::memory_order_relaxed);
  return false;
}

}  // namespace fastclock

// XPS360 4b: which locks are contended. Per call site of a lock that did not
// come at the first try: how often, and how long the wait was.
struct LockSite {
  std::atomic<uintptr_t> site{0};
  std::atomic<uint64_t> count{0};
  std::atomic<uint64_t> ticks{0};
};
constexpr int kLockSites = 128;
LockSite g_lock_sites[kLockSites];
void NoteLockSite(uintptr_t site, uint64_t ticks) {
  if (!site) return;
  const uint64_t h = (uint64_t(site) * 0x9E3779B97F4A7C15ull) >> 57;
  for (int probe = 0; probe < 16; ++probe) {
    LockSite& s = g_lock_sites[(h + probe) & (kLockSites - 1)];
    uintptr_t cur = s.site.load(std::memory_order_relaxed);
    if (cur == 0 && s.site.compare_exchange_strong(cur, site)) cur = site;
    if (cur != site) continue;
    s.count.fetch_add(1, std::memory_order_relaxed);
    s.ticks.fetch_add(ticks, std::memory_order_relaxed);
    return;
  }
}
// ~40 us on this CPU (a pause is ~18 ns on Zen 2): about what the sleep and
// the wake it replaces cost in the kernel.
constexpr uint32_t kMutexSpinPauses = 2048;

// XPS360 4e (memcall table): per wrapped mem call kind, the call sites of the
// GPU thread's sampled calls. No lock, no allocation, no mem call in here.
struct MemSite {
  std::atomic<uintptr_t> site{0};
  std::atomic<uint64_t> count{0};
  std::atomic<uint64_t> bytes{0};
};
constexpr int kMemSiteKinds = 4;  // memcpy, memmove, memset, memcmp
constexpr int kMemSites = 256;
constexpr uint32_t kMemSiteSample = 64;
MemSite g_mem_sites[kMemSiteKinds][kMemSites];
std::atomic<uint64_t> g_mem_site_lost[kMemSiteKinds];
std::atomic<uint32_t> g_mem_site_tick{0};
inline void NoteMemSite(int kind, const void* site, size_t n) {
  if (!cvars::ps5_memcall_sites || !cvars::ps5_syscall_stats) {
    return;
  }
  // Plain load + store: a lost increment only moves the sample.
  const uint32_t tick = g_mem_site_tick.load(std::memory_order_relaxed) + 1;
  g_mem_site_tick.store(tick, std::memory_order_relaxed);
  if (tick % kMemSiteSample) {
    return;
  }
  const pthread_t self = pthread_self();
  if (!pthread_equal(self, g_gpu_thread.load(std::memory_order_relaxed)) &&
      !pthread_equal(self, g_gpu_thread2.load(std::memory_order_relaxed))) {
    return;
  }
  const uintptr_t a = reinterpret_cast<uintptr_t>(site);
  const uint64_t h = (uint64_t(a) * 0x9E3779B97F4A7C15ull) >> 56;
  for (int probe = 0; probe < 16; ++probe) {
    MemSite& s = g_mem_sites[kind][(h + probe) & (kMemSites - 1)];
    uintptr_t cur = s.site.load(std::memory_order_relaxed);
    if (cur == 0 && s.site.compare_exchange_strong(cur, a)) cur = a;
    if (cur != a) continue;
    s.count.fetch_add(1, std::memory_order_relaxed);
    s.bytes.fetch_add(n, std::memory_order_relaxed);
    return;
  }
  g_mem_site_lost[kind].fetch_add(1, std::memory_order_relaxed);
}
}  // namespace

// XPS360 4b: re-fit the TSC clock now. The sampler thread (profiler_ps5.cc)
// calls it about twice a second, so no game or GPU thread ever pays the
// system calls of a re-fit.
void XPS360FastClockTick() {
  if (cvars::ps5_tsc_clock) {
    fastclock::Sync();
  }
}

extern "C" {

// XPS360 4e (memcall wraps): + the sampled call site.
// XPS360 5g: libc wrappers pass straight through unless ps5_libc_stats.
void* __wrap_memcpy(void* d, const void* s_, size_t n) {
  if (__builtin_expect(!cvars::ps5_libc_stats, 1)) return __real_memcpy(d, s_, n);
  NoteMemSite(0, __builtin_return_address(0), n);
  Scope s(kMemcpy);
  return __real_memcpy(d, s_, n);
}
void* __wrap_memmove(void* d, const void* s_, size_t n) {
  if (__builtin_expect(!cvars::ps5_libc_stats, 1)) return __real_memmove(d, s_, n);
  NoteMemSite(1, __builtin_return_address(0), n);
  Scope s(kMemmove);
  return __real_memmove(d, s_, n);
}
void* __wrap_memset(void* d, int c, size_t n) {
  if (__builtin_expect(!cvars::ps5_libc_stats, 1)) return __real_memset(d, c, n);
  NoteMemSite(2, __builtin_return_address(0), n);
  Scope s(kMemset);
  return __real_memset(d, c, n);
}
int __wrap_memcmp(const void* a, const void* b, size_t n) {
  if (__builtin_expect(!cvars::ps5_libc_stats, 1)) return __real_memcmp(a, b, n);
  NoteMemSite(3, __builtin_return_address(0), n);
  Scope s(kMemcmp);
  return __real_memcmp(a, b, n);
}
size_t __wrap_strlen(const char* p) {
  if (__builtin_expect(!cvars::ps5_libc_stats, 1)) return __real_strlen(p);
  Scope s(kStrlen);
  return __real_strlen(p);
}

int __wrap_mprotect(void* a, size_t l, int p) { Scope s(kMprotect); return __real_mprotect(a, l, p); }
int __wrap_sceKernelMprotect(const void* a, size_t l, int p) {
  Scope s(kSceMprotect);
  return __real_sceKernelMprotect(a, l, p);
}
int __wrap_clock_gettime(clockid_t c, struct timespec* t) {
  // XPS360 4b: from the TSC when the clock is one of ours.
  if (cvars::ps5_tsc_clock && t) {
    const int cls = fastclock::ClassOf(c);
    if (cls >= 0) {
      Scope s(kClockTsc);
      uint64_t ns;
      if (fastclock::Now(cls, &ns)) {
        t->tv_sec = time_t(ns / fastclock::kNsPerSecond);
        t->tv_nsec = long(ns % fastclock::kNsPerSecond);
        return 0;
      }
      s.t0 = 0;  // not answered here: counted below as a kernel call
    }
  }
  Scope s(kClockGettime);
  return __real_clock_gettime(c, t);
}
int __wrap_gettimeofday(struct timeval* t, struct timezone* z) {
  // XPS360 4b: the wall clock from the TSC (no time zone asked).
  if (cvars::ps5_tsc_clock && t && !z) {
    Scope s(kClockTsc);
    uint64_t ns;
    if (fastclock::Now(fastclock::kReal, &ns)) {
      t->tv_sec = time_t(ns / fastclock::kNsPerSecond);
      t->tv_usec = suseconds_t((ns % fastclock::kNsPerSecond) / 1000);
      return 0;
    }
    s.t0 = 0;
  }
  Scope s(kGettimeofday);
  return __real_gettimeofday(t, z);
}
int __wrap_ioctl(int fd, unsigned long req, ...) {
  va_list ap;
  va_start(ap, req);
  void* arg = va_arg(ap, void*);
  va_end(ap);
  Scope s(kIoctl);
  const int r = __real_ioctl(fd, req, arg);
  // XPS360 nbio: the console refuses ioctl(FIONBIO) on sockets (EACCES), so
  // asio's non_blocking() failed and guest sockets stayed blocking (Superman
  // Returns' NetInput thread then sat in recvfrom on its guest CPU forever).
  // The console's own switch is the socket option SO_NBIO (0x1200).
  if (r == -1 && req == FIONBIO && arg) {
    const int e = errno;
    int on = *static_cast<const int*>(arg) ? 1 : 0;
    if (setsockopt(fd, SOL_SOCKET, 0x1200 /* SO_NBIO */, &on, sizeof(on)) ==
        0) {
      return 0;
    }
    errno = e;
  }
  return r;
}
void* __wrap_mmap(void* a, size_t l, int p, int f, int fd, off_t o) {
  Scope s(kMmap);
  return __real_mmap(a, l, p, f, fd, o);
}
int __wrap_munmap(void* a, size_t l) { Scope s(kMunmap); return __real_munmap(a, l); }
int __wrap_sceKernelMunmap(void* a, size_t l) {
  Scope s(kSceMunmap);
  return __real_sceKernelMunmap(a, l);
}
// XPS360 6v yield backoff: per thread, yields less than ~50 us apart form a
// streak; from the 64th on the thread sleeps 100 us instead of yielding (the
// streak goes on while it keeps coming back), so a lower-priority lock holder
// gets a CPU. No lock, no allocation in here (callers spin on the heap), and
// no thread_local: on the PS5 that is emulated TLS, whose first use in a
// thread allocates (run w2: a yield from inside the heap's lock loop recursed
// into it and the heap broke). Per-thread state sits in a slot picked by the
// thread's pthread_self(); two threads sharing a slot only mix their streaks.
namespace {
constexpr uint64_t kYieldStreakGapTicks = 80000;  // ~50 us at 1.6 GHz
constexpr uint32_t kYieldStreakSleepAfter = 64;
constexpr size_t kYieldSlots = 256;
struct YieldSlot {
  std::atomic<uint64_t> last{0};
  std::atomic<uint32_t> streak{0};
};
YieldSlot g_yield_slots[kYieldSlots];
std::atomic<uint64_t> g_yield_sleeps{0};
}  // namespace
// XPS360 cc-a yield: a pipeline creation thread metered by ps5_cc_meter
// (base/xps360_cc_meter.h) adds the time of each yield / backoff sleep.
static int Xps360SchedYield6v(void);
int __wrap_sched_yield(void) {
  xps360_cc::Slot* const cc = xps360_cc::Find();
  if (!cc) return Xps360SchedYield6v();
  const uint64_t t0 = Ticks();
  const int r = Xps360SchedYield6v();
  cc->yield_ticks.fetch_add(Ticks() - t0, std::memory_order_relaxed);
  cc->yields.fetch_add(1, std::memory_order_relaxed);
  return r;
}
static int Xps360SchedYield6v(void) {
  Scope s(kSchedYield);
  if (cvars::ps5_yield_backoff) {
    const uint64_t h = uint64_t(uintptr_t(pthread_self()) >> 4) * 0x9E3779B97F4A7C15ull;
    YieldSlot& slot = g_yield_slots[h >> 56];
    const uint64_t now = Ticks();
    const uint64_t last = slot.last.load(std::memory_order_relaxed);
    const uint32_t streak =
        now - last < kYieldStreakGapTicks ? slot.streak.load(std::memory_order_relaxed) + 1 : 0;
    slot.streak.store(streak, std::memory_order_relaxed);
    slot.last.store(now, std::memory_order_relaxed);
    if (streak >= kYieldStreakSleepAfter) {
      g_yield_sleeps.fetch_add(1, std::memory_order_relaxed);
      const struct timespec pause = {0, 100000};
      __real_nanosleep(&pause, nullptr);
      slot.last.store(Ticks(), std::memory_order_relaxed);  // the sleep is not a gap
      return 0;
    }
  }
  return __real_sched_yield();
}
int __wrap_nanosleep(const struct timespec* r, struct timespec* m) {
  Scope s(kNanosleep);
  return __real_nanosleep(r, m);
}
int __wrap_usleep(useconds_t u) { Scope s(kUsleep); return __real_usleep(u); }
int __wrap__umtx_op(void* o, int op, unsigned long v, void* a, void* b) {
  Scope s(kUmtx);
  return __real__umtx_op(o, op, v, a, b);
}
int __wrap_pthread_cond_wait(pthread_cond_t* c, pthread_mutex_t* m) {
  Scope s(kCondWait);
  return __real_pthread_cond_wait(c, m);
}
int __wrap_pthread_cond_timedwait(pthread_cond_t* c, pthread_mutex_t* m,
                                  const struct timespec* t) {
  Scope s(kCondTimedwait);
  return __real_pthread_cond_timedwait(c, m, t);
}
__attribute__((noinline)) int __wrap_pthread_mutex_lock(pthread_mutex_t* m) {
  if (!cvars::ps5_mutex_spin) {
    Scope s(kMutexLock);
    return __real_pthread_mutex_lock(m);
  }
  // XPS360 4b: spin, then sleep. A lock that is free is taken by the try (a
  // compare-and-swap in libkernel, no system call - as the real lock does).
  // One that is held is nearly always released within a microsecond; sleeping
  // for it costs a system call here, one in the thread that unlocks, and the
  // wake-up delay. Only after ~40 us of pauses does the real, sleeping lock
  // run. Any answer but "busy" (an error, a recursive mutex we already own)
  // is the real lock's to give.
  int r;
  {
    Scope s(kMutexLock);
    r = pthread_mutex_trylock(m);
    if (r == 0) {
      return 0;
    }
  }
  if (r != EBUSY) {
    return __real_pthread_mutex_lock(m);
  }
  const uint64_t t0 = Ticks();
  // Who waits: our caller, or its caller when ours is libc++'s
  // std::mutex::lock (a bare frame: push rbp; mov rbp, rsp; call). Both reads
  // are inside this thread's stack just above our frame.
  const uintptr_t* frame = static_cast<const uintptr_t*>(__builtin_frame_address(0));
  uintptr_t site = frame[1];
  if (frame[0] == uintptr_t(frame) + 16) {
    site = reinterpret_cast<const uintptr_t*>(frame[0])[1];
  }
  // 1, 2, 4 .. 64 pauses between tries, then 64: few tries, so the waiters
  // don't fight over the lock's cache line.
  uint32_t step = 1;
  for (uint32_t spent = 0; spent < kMutexSpinPauses; spent += step) {
    for (uint32_t i = 0; i < step; ++i) {
      __builtin_ia32_pause();
    }
    if (step < 64) {
      step <<= 1;
    }
    r = pthread_mutex_trylock(m);
    if (r == 0) {
      const uint64_t waited = Ticks() - t0;
      if (cvars::ps5_syscall_stats) {
        Count(kMutexSpun, waited);
        NoteLockSite(site, waited);
      }
      return 0;
    }
    if (r != EBUSY) {
      break;
    }
  }
  r = __real_pthread_mutex_lock(m);
  if (cvars::ps5_syscall_stats) {
    const uint64_t waited = Ticks() - t0;
    Count(kMutexSlept, waited);
    NoteLockSite(site, waited);
  }
  return r;
}
int __wrap_sem_wait(sem_t* s_) { Scope s(kSemWait); return __real_sem_wait(s_); }
int __wrap_poll(struct pollfd* f, nfds_t n, int t) { Scope s(kPoll); return __real_poll(f, n, t); }
int __wrap_kevent(int k, const struct kevent* c, int nc, struct kevent* e, int ne,
                  const struct timespec* t) {
  Scope s(kKevent);
  return __real_kevent(k, c, nc, e, ne, t);
}
}  // extern "C"

// The GPU command thread (profiler_ps5.cc tells us when it names itself).
void XPS360SyscallSetGpuThread(pthread_t thread) { g_gpu_thread.store(thread); }
void XPS360SyscallSetGpuThread2(pthread_t thread) { g_gpu_thread2.store(thread); }  // XPS360 3j

// XPS360 5g: kernel-entering calls the GPU thread made so far (the counted
// wrappers only; userspace answers such as the TSC clock, a mutex taken at
// the first try or spun, and memcpy-style calls are not kernel calls).
uint64_t XPS360SyscallGpuKernelCalls() {
  static constexpr Kind kKernel[] = {
      kMprotect, kSceMprotect, kClockGettime, kGettimeofday, kIoctl, kMmap,
      kMunmap, kSceMunmap, kSchedYield, kNanosleep, kUsleep, kUmtx, kCondWait,
      kCondTimedwait, kMutexSlept, kSemWait, kPoll, kKevent};
  uint64_t n = 0;
  for (Kind k : kKernel) n += g_gpu[k].calls.load(std::memory_order_relaxed);
  return n;
}

// Per second since the last report: calls and milliseconds by kind, largest
// first, for the GPU thread and for everything else.
void XPS360SyscallReport(double seconds) {
  static uint64_t prev_gpu_calls[kKinds], prev_gpu_ticks[kKinds];
  static uint64_t prev_oth_calls[kKinds], prev_oth_ticks[kKinds];
  const double tpm = double(xe::Clock::host_tick_frequency_platform()) / 1000.0;
  auto line = [&](Counter* c, uint64_t* pc, uint64_t* pt) {
    struct Row {
      double ms;
      uint64_t calls;
      int k;
    } rows[kKinds];
    for (int k = 0; k < kKinds; ++k) {
      const uint64_t calls = c[k].calls.load(), ticks = c[k].ticks.load();
      rows[k] = {double(ticks - pt[k]) / tpm / seconds, uint64_t((calls - pc[k]) / seconds), k};
      pc[k] = calls;
      pt[k] = ticks;
    }
    std::string s;
    double total = 0;
    for (int n = 0; n < kKinds; ++n) {
      int best = -1;
      for (int k = 0; k < kKinds; ++k) {
        if (rows[k].k >= 0 && (best < 0 || rows[k].ms > rows[best].ms)) best = k;
      }
      if (best < 0 || rows[best].ms < 0.05) break;
      total += rows[best].ms;
      s += fmt::format(" {} {}/s {:.1f} ms/s;", kNames[rows[best].k], rows[best].calls,
                       rows[best].ms);
      rows[best].k = -1;
    }
    return fmt::format("{:.1f} ms/s total:{}", total, s);
  };
  XELOGI("system calls + libc on GPU thread: {}", line(g_gpu, prev_gpu_calls, prev_gpu_ticks));
  XELOGI("system calls + libc on other threads: {}", line(g_other, prev_oth_calls, prev_oth_ticks));

  // XPS360 4b (P1): the userspace clock, the contended locks, the idle spins.
  {
    namespace fc = fastclock;
    XELOGI("XPS360 P1 clock: tsc clock {} (clocks answered: {}{}{}), re-fits {}, steps {}, "
           "last error {} ns (measured within {} ns), largest {} ns, lean {:+.3f} ppm, "
           "reads the kernel took (writer busy) {}",
           !cvars::ps5_tsc_clock ? "off"
           : fc::phase.load() == 1 ? "on" : fc::phase.load() == 2 ? "GAVE UP" : "not started",
           (fc::usable.load() >> fc::kMono) & 1 ? "monotonic " : "",
           (fc::usable.load() >> fc::kReal) & 1 ? "wall " : "",
           (fc::usable.load() >> fc::kUp) & 1 ? "uptime" : "", fc::syncs.load(),
           fc::steps.load(), fc::last_error_ns.load(), fc::last_window_ns.load() / 2,
           fc::max_error_ns.exchange(0), double(fc::last_slew_ppb.load()) / 1000.0,
           fc::fallbacks.load());
    struct Row {
      uint64_t ticks, count;
      uintptr_t site;
    };
    std::vector<Row> rows;
    for (auto& s : g_lock_sites) {
      const uintptr_t a = s.site.load(std::memory_order_relaxed);
      const uint64_t t = s.ticks.exchange(0), c = s.count.exchange(0);
      if (a && c) rows.push_back({t, c, a});
    }
    std::sort(rows.begin(), rows.end(),
              [](const Row& a, const Row& b) { return a.ticks > b.ticks; });
    std::string top;
    for (size_t i = 0; i < rows.size() && i < 10; ++i) {
      // Link address (the title loads at 0x400000), for llvm-symbolizer.
      top += fmt::format(" {:x}:{:.0f}/s:{:.2f}ms/s", rows[i].site - 0x400000,
                         double(rows[i].count) / seconds,
                         double(rows[i].ticks) / tpm / seconds);
    }
    // XPS360 4e (memcall report): the GPU thread's mem call sites.
    if (cvars::ps5_memcall_sites) {
      static const char* const kMemSiteNames[kMemSiteKinds] = {
          "memcpy", "memmove", "memset", "memcmp"};
      for (int kind = 0; kind < kMemSiteKinds; ++kind) {
        struct MemRow {
          uint64_t count, bytes;
          uintptr_t site;
        };
        std::vector<MemRow> mem_rows;
        for (auto& s : g_mem_sites[kind]) {
          const uintptr_t a = s.site.load(std::memory_order_relaxed);
          const uint64_t c = s.count.exchange(0), b = s.bytes.exchange(0);
          if (a && c) mem_rows.push_back({c, b, a});
        }
        if (mem_rows.empty()) {
          continue;
        }
        std::sort(mem_rows.begin(), mem_rows.end(),
                  [](const MemRow& a, const MemRow& b) { return a.count > b.count; });
        std::string mem_top;
        for (size_t i = 0; i < mem_rows.size() && i < 12; ++i) {
          mem_top += fmt::format(
              " {:x}:{:.0f}/s:{}B", mem_rows[i].site - 0x400000,
              double(mem_rows[i].count) * kMemSiteSample / seconds,
              mem_rows[i].bytes / mem_rows[i].count);
        }
        XELOGI("XPS360 4e mem sites {} (GPU thread, 1 in {} sampled; link "
               "addr:calls/s:avg size; {} sites, {} lost):{}",
               kMemSiteNames[kind], kMemSiteSample, mem_rows.size(),
               g_mem_site_lost[kind].exchange(0), mem_top);
      }
    }
    XELOGI("XPS360 P1 locks: mutex spin {}; contended lock sites {} (link addr:waits/s:ms/s "
           "waiting){}",
           cvars::ps5_mutex_spin ? "on" : "off", rows.size(), top);
    namespace p1 = xe::xps360_p1;
    static uint64_t p_hits, p_parks, p_ticks, p_gpu;
    const uint64_t hits = p1::idle_spin_hits.load(), parks = p1::idle_spin_parks.load(),
                   ticks = p1::idle_spin_ticks.load(), gpu = p1::gpu_idle_pauses.load();
    XELOGI("XPS360 P1 idle: guest CPU spin {} us: work came while spinning {:.0f}/s, slept in "
           "the kernel {:.0f}/s, {:.1f} ms/s spinning; GPU thread pause passes {:.0f}/s ({})",
           cvars::ps5_idle_spin_us, double(hits - p_hits) / seconds,
           double(parks - p_parks) / seconds, double(ticks - p_ticks) / tpm / seconds,
           double(gpu - p_gpu) / seconds, cvars::ps5_gpu_idle_spin ? "on" : "off");
    p_hits = hits;
    p_parks = parks;
    p_ticks = ticks;
    p_gpu = gpu;
    {  // XPS360 6v report
      static uint64_t p_sleeps;
      const uint64_t sleeps = g_yield_sleeps.load(std::memory_order_relaxed);
      XELOGI("XPS360 6v yield backoff {}: {:.0f} sleeps/s (threads that yielded ~200 us "
             "back to back), {} since start",
             cvars::ps5_yield_backoff ? "on" : "off", double(sleeps - p_sleeps) / seconds,
             sleeps);
      p_sleeps = sleeps;
    }
  }

  // XPS360 2o: watch faults by page (guest address), read/write, then reset.
  {
    const uint64_t faults = xe::xps360_stats::watch_faults.load();
    const uint64_t writes = xe::xps360_stats::watch_faults_write.load();
    static uint64_t prev_faults = 0, prev_writes = 0;
    struct P {
      uint32_t page;
      uint64_t count, writes;
    } top[128];
    int n = 0;
    for (auto& fp : xe::xps360_stats::fault_pages) {
      const uint32_t page = fp.page.load();
      if (!page) continue;
      top[n++] = {page & 0x7FFFFFFF, fp.count.exchange(0), fp.writes.exchange(0)};
      fp.page.store(0);
    }
    std::sort(top, top + n, [](const P& a, const P& b) { return a.count > b.count; });
    std::string s;
    for (int i = 0; i < n && i < 16; ++i) {
      s += fmt::format(" {:08X}:{:.1f}/s({}w)", top[i].page << 12,
                       double(top[i].count) / seconds, top[i].writes);
    }
    // 2q: pages resolves wrote, and how many of the faulting pages they are.
    std::string rs;
    int rn = 0, overlap = 0;
    P rtop[128];
    for (auto& rp : xe::xps360_stats::resolve_pages) {
      const uint32_t page = rp.page.load();
      if (!page) continue;
      rtop[rn++] = {page & 0x7FFFFFFF, rp.count.exchange(0), 0};
      rp.page.store(0);
    }
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < rn; ++j) {
        // Same 16 KiB host page counts as shared.
        if ((((top[i].page << 12) & 0x1FFFFFFF) >> 14) == ((rtop[j].page << 12) >> 14)) {
          ++overlap;
          break;
        }
      }
    }
    std::sort(rtop, rtop + rn, [](const P& a, const P& b) { return a.count > b.count; });
    for (int i = 0; i < rn && i < 12; ++i) {
      rs += fmt::format(" {:08X}:{:.1f}/s", rtop[i].page << 12, double(rtop[i].count) / seconds);
    }
    XELOGI("resolve pages: {} pages, {} of the {} faulting pages share a 16 KiB page with one; top:{}",
           rn, overlap, n, rs);
    XELOGI("watch faults: {:.1f}/s ({:.1f}/s writes, {} pages); top pages:{}",
           double(faults - prev_faults) / seconds,
           double(writes - prev_writes) / seconds, n, s);
    prev_faults = faults;
    prev_writes = writes;
  }

  // XPS360 2r: hot-page demotion.
  {
    namespace st = xe::xps360_stats;
    static uint64_t ph, pb, pt, pr;
    const uint64_t h = st::hot_hashes.load(), b = st::hot_hash_bytes.load(),
                   t = st::hot_hash_ticks.load(), r = st::hot_reloads.load();
    XELOGI("hot pages: {} (unprotected); texture hashes {:.0f}/s, {:.1f} MB/s, {:.2f} ms/s; reloads by hash {:.1f}/s",
           st::hot_pages.load(), double(h - ph) / seconds,
           double(b - pb) / seconds / 1048576.0, double(t - pt) / tpm / seconds,
           double(r - pr) / seconds);
    ph = h; pb = b; pt = t; pr = r;
    static uint64_t pdc;
    const uint64_t dc = st::desc_cache_hits.load();
    XELOGI("descriptor set cache (2s): {:.0f} pixel texture sets reused/s", double(dc - pdc) / seconds);
    pdc = dc;
    static uint64_t pnd;
    const uint64_t nd = st::noop_draws.load();
    XELOGI("no-op draws skipped (2v): {:.0f}/s", double(nd - pnd) / seconds);
    pnd = nd;
    static uint64_t psr;
    const uint64_t sr = st::small_resolves.load();
    XELOGI("small resolves holding a signal (2w): {:.0f}/s", double(sr - psr) / seconds);
    psr = sr;
    static uint64_t pcd, pdr;
    const uint64_t cd = st::clean_draws.load(), dr = st::draws.load();
    XELOGI("clean draws (2y, no state change since the last draw): {:.0f}/s of {:.0f}/s",
           double(cd - pcd) / seconds, double(dr - pdr) / seconds);
    pcd = cd;
    static uint64_t prs;
    const uint64_t rs = st::rt_update_skips.load();
    XELOGI("render-target updates skipped (2z): {:.0f}/s", double(rs - prs) / seconds);
    prs = rs;
    static uint64_t pss;
    const uint64_t ss = st::sysconst_skips.load();
    XELOGI("system constants skipped (3a): {:.0f}/s", double(ss - pss) / seconds);
    pss = ss;
    static uint64_t pm1, pm2, pm3;
    const uint64_t m1 = st::sc_miss_state.load(), m2 = st::sc_miss_fetch.load(), m3 = st::sc_miss_key.load();
    XELOGI("sysconst misses (3e): state {:.0f}/s, fetch {:.0f}/s, key {:.0f}/s", double(m1 - pm1) / seconds, double(m2 - pm2) / seconds, double(m3 - pm3) / seconds);
    pm1 = m1; pm2 = m2; pm3 = m3;
    {  // XPS360 4g (constants line)
      static uint64_t pg[6];
      const uint64_t g[6] = {st::g4_sc_uploads.load(),  st::g4_fetch_uploads.load(),
                             st::g4_fetch_reuses.load(), st::g4_count_lazy.load(),
                             st::g4_vgt_skips.load(),   st::g4_reg_fast.load()};
      XELOGI("XPS360 4g constants: system uploads {:.0f}/s, fetch uploads {:.0f}/s, "
             "fetch reused {:.0f}/s; count-only changes held {:.0f}/s, same-value "
             "VGT/clip writes {:.0f}/s, same-value register writes skipped {:.0f}/s",
             double(g[0] - pg[0]) / seconds, double(g[1] - pg[1]) / seconds,
             double(g[2] - pg[2]) / seconds, double(g[3] - pg[3]) / seconds,
             double(g[4] - pg[4]) / seconds, double(g[5] - pg[5]) / seconds);
      for (int i = 0; i < 6; ++i) pg[i] = g[i];
    }
    static uint64_t prc, prf;
    const uint64_t rc = st::rtt_copies.load(), rf = st::rtt_fallbacks.load();
    XELOGI("resolve-to-texture (3d): {:.0f} direct copies/s, {:.0f} fallbacks/s", double(rc - prc) / seconds, double(rf - prf) / seconds);
    prc = rc; prf = rf;
    {
      // XPS360 5w: the 3d fallbacks by reason (indices set in
      // Xps360ResolveToTexture's fallback lambda, patch section 5w).
      static const char* const kRttReasonNames[st::kRttReasonCount] = {
          "path/scaled", "depth", "convert", "msaa", "dest", "format", "owner",
          "rect", "texture",
          // 9 + copy shader index (convert)
          "cs fast32 1x2x", "cs fast32 4x", "cs fast64 1x2x", "cs fast64 4x",
          "cs full8", "cs full16", "cs full32", "cs full64", "cs full128",
          "cs dxt3a1111", "-",
          // 20.. dest: first failing check
          "dest swap", "dest exp bias", "dest array", "dest endian",
          "dest base align", "dest offset", "dest pitch/size",
          // 27.. texture
          "tex no texture", "tex packed base", "tex 3d tiling",
          "tex host format", "tex range/other",
          // 32.. owner / format
          "owner partial", "owner layout", "format rt", "format alias",
          // 36.. msaa
          "msaa 2x", "msaa 4x", "-", "-"};
      static uint64_t prr[st::kRttReasonCount];
      std::string text;
      for (uint32_t i = 0; i < st::kRttReasonCount; ++i) {
        const uint64_t v = st::rtt_reasons[i].load();
        if (v != prr[i]) {
          text += fmt::format("{}{} {:.0f}/s", text.empty() ? "" : ", ",
                              kRttReasonNames[i], double(v - prr[i]) / seconds);
        }
        prr[i] = v;
      }
      if (!text.empty()) {
        XELOGI("resolve-to-texture fallbacks by reason (5w): {}", text);
      }
    }
    {
      // XPS360 5x measure: texture re-keying and constant upload per draw.
      static uint64_t p[11];
      const uint64_t v[11] = {st::draws.load(),         st::x5_tex_calls.load(),
                              st::x5_slots_used.load(), st::x5_slots_rekeyed.load(),
                              st::x5_key_changed.load(), st::x5_memo_hits.load(),
                              st::x5_cb_writes[0].load(), st::x5_cb_writes[1].load(),
                              st::x5_cb_writes[2].load(), st::x5_float_bytes.load(),
                              st::x5_const_ticks.load()};
      double d[11];
      for (int i = 0; i < 11; ++i) {
        d[i] = double(v[i] - p[i]) / seconds;
        p[i] = v[i];
      }
      const uint64_t b3 = st::x5_cb_writes[3].load();
      static uint64_t pb3;
      const double bl = double(b3 - pb3) / seconds;
      pb3 = b3;
      const double per_draw = d[0] > 0 ? 1.0 / d[0] : 0.0;
      XELOGI("XPS360 5x measure: per draw: texture slots used {:.2f}, re-keyed {:.2f} "
             "(key changed {:.2f}, memo hits {:.2f}); constant buffers written: system "
             "{:.2f}, float VS {:.2f}, float PS {:.2f}, bool/loop {:.2f}; float bytes "
             "{:.0f}/draw ({:.1f} MB/s); constant upload {:.2f} ms/s ({:.0f} ns/draw); "
             "RequestTextures {:.0f}/s",
             d[2] * per_draw, d[3] * per_draw, d[4] * per_draw, d[5] * per_draw,
             d[6] * per_draw, d[7] * per_draw, d[8] * per_draw, bl * per_draw,
             d[9] * per_draw, d[9] / 1048576.0, d[10] / tpm,
             d[0] > 0 ? d[10] / tpm * 1e6 / d[0] : 0.0, d[1]);
    }
    pdr = dr;
  }

  // XPS360 2i: the timed GPU sections, largest own time first. "self" leaves
  // out time in timed sections inside it, so the self column adds up.
  struct Prev {
    uint64_t calls, total, self;
  };
  static std::unordered_map<const xe::ps5scope::Site*, Prev> prev;
  struct Row {
    const xe::ps5scope::Site* site;
    double self_ms, total_ms, calls;
  };
  std::vector<Row> rows;
  double sum_self = 0;
  for (auto* s = xe::ps5scope::g_sites.load(); s; s = s->next) {
    const uint64_t c = s->calls.load(), t = s->total.load(), f = s->self.load();
    Prev& p = prev[s];
    Row r{s, double(f - p.self) / tpm / seconds, double(t - p.total) / tpm / seconds,
          double(c - p.calls) / seconds};
    p = {c, t, f};
    sum_self += r.self_ms;
    if (r.total_ms >= 0.05) rows.push_back(r);
  }
  std::sort(rows.begin(), rows.end(),
            [](const Row& a, const Row& b) { return a.self_ms > b.self_ms; });
  XELOGI("timed GPU sections: {:.1f} ms/s own time in {} sections (self ms/s | total ms/s | calls/s)",
         sum_self, rows.size());
  for (size_t i = 0; i < rows.size() && i < 40; ++i) {
    const char* file = std::strrchr(rows[i].site->file, '/');
    XELOGI("  section {:6.1f} | {:6.1f} | {:8.0f}  {} ({}:{})", rows[i].self_ms,
           rows[i].total_ms, rows[i].calls, rows[i].site->name,
           file ? file + 1 : rows[i].site->file, rows[i].site->line);
  }
}

// XPS360 cc-b: private heap arenas for compile work (ps5_cc_heap) and the
// allocation wraps in front of the platform heap's (tools/link-title.sh).
#include "xenia/app_ps5/xps360_cc_heap.inc"  // XPS360 cc-b heap
