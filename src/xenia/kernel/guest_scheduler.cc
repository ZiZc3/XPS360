/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/kernel/guest_scheduler.h"
#include "xenia/base/xps360_pause.h"  // XPS360 ui5 include
#include "xenia/base/xps360_stats.h"  // XPS360
#include "xenia/base/xps360_p1.h"  // XPS360 4b (include)
#include "xenia/base/xps360_bg.h"  // XPS360 6h bg include
#include "xenia/cpu/xps360_bjt.h"  // XPS360 bjt include
// XPS360 6c includes
#include <sched.h>  // XPS360 7r sched_yield
#include "xenia/kernel/user_module.h"  // XPS360 6c module include
#include "xenia/cpu/backend/backend.h"  // XPS360 7f include
#include "xenia/cpu/backend/code_cache.h"
#include "xenia/cpu/function.h"
#include "xenia/cpu/processor.h"
#include <signal.h>
#include <sys/ucontext.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <set>  // XPS360 7y include
extern "C" void XPS360Way3Hot(uint32_t address);  // app_ps5/way3_ps5.cc
extern "C" uint32_t XPS360Way3GuestForHost(uint64_t host);
#include "xenia/base/platform.h"  // XPS360 6m include
#include "xenia/base/xps360_7e.h"  // XPS360 7e include
#include "xenia/kernel/xps360_6m.h"
#include <pthread.h>
#include <sys/resource.h>
#include <time.h>
#if XE_PLATFORM_PS5
extern "C" int scePthreadGetaffinity(pthread_t thread, uint64_t* mask);
#endif
// XPS360 6c pack query (app_ps5/way3_ps5.cc): in this XEX's way-3 pack.
namespace xps360_aot {
bool Way3CacheHas(uint32_t address);
}  // namespace xps360_aot
static bool xps360_6c_way3_cache_has(uint32_t address) {
  return xps360_aot::Way3CacheHas(address);
}
// XPS360 6c aot queries (app_ps5/xps360_precompile.cc, way3_ps5.cc).
namespace xps360_aot {
bool Aot6cReady();
std::vector<uint32_t> Aot6cOrder();
size_t Way3FlexFreeMiB();
}  // namespace xps360_aot
static bool xps360_6c_aot_ready() { return xps360_aot::Aot6cReady(); }
static std::vector<uint32_t> xps360_6c_manifest_order() {
  return xps360_aot::Aot6cOrder();
}
static size_t xps360_6c_flex_free_mib() {
  return xps360_aot::Way3FlexFreeMiB();
}
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <unordered_set>
#include "xenia/base/byte_order.h"
#include "xenia/cpu/xex_module.h"
#include "xenia/kernel/xevent.h"
#include "xenia/memory.h"

#include <algorithm>
#include <string>
#include <vector>

#include "xenia/base/assert.h"
#include "xenia/base/clock.h"
#include "xenia/base/logging.h"
#include "xenia/base/math.h"
#include "xenia/base/mutex.h"
#include "xenia/base/profiling.h"
#include "xenia/cpu/backend/backend.h"
#include "xenia/cpu/ppc/ppc_context.h"
#include "xenia/cpu/processor.h"
#include "xenia/cpu/stack_walker.h"
#include "xenia/kernel/kernel_flags.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/xobject.h"
#include "xenia/kernel/xthread.h"

DEFINE_uint32(
    guest_scheduler_spin_quanta, 0,
    "HACK, off by default. Run a starved lower-priority thread once the fiber "
    "ahead of it has burned this many whole timeslices without ever waiting "
    "or yielding. The console has no such rule and starves the same case, so "
    "this trades correct priority order for progress in a title that would "
    "otherwise wedge. Prefer finding the real cause.",
    "Kernel");

// XPS360 6y (starvation guard cvar)
DEFINE_uint32(
    ps5_starve_quanta, 20,
    "XPS360 6y: a guest fiber that has run this many whole timeslices without "
    "waiting or yielding gives one slice to the oldest lower-priority ready "
    "fiber on its CPU that has waited as long (Halo 3: MAIN spinning on an "
    "async I/O drain starved the XAPI worker it needs). 0 = strict priority.",
    "XPS360");

// XPS360 doa4 (diag cvar)
DEFINE_uint32(ps5_doa4_thread_dump_s, 0,
              "XPS360 doa4 (diagnostic): every N seconds (at most 16 times) "
              "dump every parked / ready guest fiber with what it waits on "
              "and its guest back chain. 0 = off.",
              "XPS360");

DEFINE_bool(
    guest_scheduler_stats, false,
    "Log guest scheduler counters once a second: blocked-waiter re-poll rate, "
    "fiber switches, yields, and how long offloaded blocking calls queue "
    "behind the single I/O worker.",
    "Kernel");

// XPS360 6c (cvars)
DEFINE_bool(ps5_6c_stats, true,
            "XPS360 6c: per-fiber time accounting (run, ready, blocked by "
            "kind, JIT) and the slow guest frame / JIT-per-second lines.",
            "XPS360");
DEFINE_bool(ps5_jit_offload, true,  // XPS360 7v offload on
            "XPS360 6c: JIT first-call translation runs on a host pool thread "
            "while the guest fiber blocks, so its guest CPU keeps running the "
            "other fibers.",
            "XPS360");
DEFINE_uint32(ps5_jit_offload_threads, 4,
              "XPS360 6c: JIT pool threads (16 MiB stacks), grown on demand.",
              "XPS360");
DEFINE_uint32(ps5_6c_slow_ms, 50,
              "XPS360 6c: log a slow guest frame (time between two guest "
              "swaps) over this many ms.",
              "XPS360");
// XPS360 6c ahead cvars
DEFINE_bool(ps5_jit_ahead, false,  // XPS360 6c off ahead
            "XPS360 6c: when the JIT defines a function, translate its direct "
            "call targets on background threads before the guest calls them.",
            "XPS360");
DEFINE_uint32(ps5_jit_ahead_depth, 2,
              "XPS360 6c: read-ahead depth in calls from code the guest ran.",
              "XPS360");
DEFINE_uint32(ps5_jit_ahead_threads, 4,
              "XPS360 6c: read-ahead JIT threads (PS5 priority 720).",
              "XPS360");
// XPS360 6c bulk cvars
DEFINE_bool(ps5_jit_bulk, true,  // XPS360 6c bulk on3 (XPS360 6c off bulk)
            "XPS360 6c: after the first guest swap, JIT-translate every "
            "statically discovered function that is not in the way-3 pack, in "
            "the background (ahead threads), so first calls find it ready.",
            "XPS360");
DEFINE_uint32(ps5_jit_bulk_delay_ms, 0,  // XPS360 6c bulk delay 0
              "XPS360 6c: extra bulk start delay after the AOT pass decided "
              "the pack (0 = start right then).",
              "XPS360");
DEFINE_uint32(ps5_jit_bulk_max, 120000,
              "XPS360 6c: most functions the bulk queues.", "XPS360");
// XPS360 6c bulk cvars 2
DEFINE_bool(ps5_jit_bulk_ignore_pack, false,
            "XPS360 6c (test): the bulk also queues functions the way-3 pack "
            "has (worst-case JIT memory on a warm launch).",
            "XPS360");
DEFINE_uint32(ps5_jit_bulk_min_free_mib, 200,
              "XPS360 6c: the bulk stops when flexible memory free drops "
              "under this.",
              "XPS360");
// XPS360 6m cvars
DEFINE_bool(ps5_6m_io_probe, true,
            "XPS360 6m: time every offloaded host I/O call by phase (thread "
            "CPU, faults, context switches) and log the slow ones.",
            "XPS360");
DEFINE_uint32(ps5_6m_slow_io_ms, 150,
              "XPS360 6m: an offloaded host I/O call over this many ms is "
              "logged with its phases.",
              "XPS360");
// XPS360 7f cvars
DEFINE_bool(ps5_7f_stall_trace, true,
            "XPS360 7f: a guest frame still open after ps5_7f_arm_ms arms a "
            "1 kHz sampler of the guest CPUs (+ guest call chains and the "
            "waits in it); frames >= ps5_7f_report_ms are logged.",
            "XPS360");
DEFINE_uint32(ps5_7f_arm_ms, 50,
              "XPS360 7f: ms without a guest swap before sampling starts.",
              "XPS360");
DEFINE_uint32(ps5_7f_report_ms, 150,
              "XPS360 7f: guest frames at least this long are reported.",
              "XPS360");
DEFINE_uint32(ps5_7f_max_reports, 40,
              "XPS360 7f: long guest frames reported per launch; then the "
              "stall trace stops.",
              "XPS360");
DEFINE_uint32(ps5_7f_max_burst_ms, 3000,
              "XPS360 7f: sampling of one long frame stops after this.",
              "XPS360");
DEFINE_bool(ps5_7f_hot_feed, true,
            "XPS360 7f: functions sampled on the JIT in a reported long guest "
            "frame go to the front of way 3's LLVM queue.",
            "XPS360");
DEFINE_bool(ps5_7f_code_lock, true,
            "XPS360 7f: JIT code placement takes the code cache's own lock "
            "instead of the global lock. Off = the global lock (as Edge).",
            "XPS360");
// XPS360 7n cvar
DEFINE_bool(ps5_7n_waiter_list, true,
            "XPS360 7n: WakeForSignal finds the waiters of a signalled object "
            "in a compact per-CPU list instead of walking every parked "
            "thread.",
            "XPS360");
// XPS360 7j cvars
DEFINE_bool(ps5_7j_fifo_skip, true,
            "XPS360 7j: a signalled waiter that is not first in its "
            "semaphore / mutant / auto-reset event FIFO line stays parked "
            "instead of being switched in to fail its poll.",
            "XPS360");
// XPS360 7r bulk yield cvar (kernel/xps360_6c.inc AheadLoop)
DEFINE_bool(ps5_7r_bulk_yield, true,
            "XPS360 7r: the JIT ahead/bulk threads call sched_yield between "
            "functions, so the other threads of their priority on the 7o "
            "background pool (Guest I/O, Kernel Dispatch, presenter, "
            "pipelines) get CPU time (FIFO has no time slicing). Off: as before.",
            "XPS360");
// XPS360 7v cvars (kernel/xps360_6c.inc)
DEFINE_bool(ps5_7v_offload_always, false,
            "XPS360 7v: JIT compiles go off the guest CPU even when no other "
            "fiber is ready on it (default: only when one is - alone, the "
            "handoff only adds latency).",
            "XPS360");
DEFINE_uint32(ps5_7v_bulk_demand_threads, 1,
              "XPS360 7v: while a guest fiber compiles a function it needs "
              "now, at most this many background bulk compiles run (0 = the "
              "bulk pauses; 4 or more = no limit, as before).",
              "XPS360");
// XPS360 7y cvars (kernel/xps360_7y.inc, kernel/xps360_6c.inc)
DEFINE_bool(ps5_7y_steal, true,
            "XPS360 7y: a guest CPU with nothing to run takes a fiber that has "
            "waited ready on another, busy guest CPU for ps5_7y_steal_us, for "
            "one dispatch (its home CPU stays). Off: strict per-CPU queues.",
            "XPS360");
DEFINE_uint32(ps5_7y_steal_us, 3000,
              "XPS360 7y: how long a fiber waits ready behind a busy guest CPU "
              "before an idle guest CPU runs it.",
              "XPS360");
DEFINE_bool(ps5_7y_bulk_near, true,
            "XPS360 7y: the bulk JIT compiles the functions nearest to a guest "
            "thread's first-call compile first (a library a new thread starts "
            "using). Off: bulk by its list order only.",
            "XPS360");
DEFINE_uint32(ps5_7y_bulk_near_kb, 512,
              "XPS360 7y: near bulk window above the guest's compile (a quarter "
              "of it below), KiB.",
              "XPS360");
DEFINE_uint32(ps5_7y_bulk_near_threads, 3,
              "XPS360 7y: ahead threads that may run near-bulk compiles at once.",
              "XPS360");
// XPS360 bjt cvars (kernel/xps360_6c.inc)
DEFINE_bool(ps5_bjt_meter, false,
            "XPS360 bjt: boot JIT meter - 'XPS360 bjt:' every 5 s while the "
            "boot window is open and 'XPS360 bjt boot end:' once: JIT ms on "
            "the guest threads (inline / offloaded / waiting for another "
            "thread's compile) vs off them (walk / near / bulk), x64 assemble "
            "ms per function on vs off the guest CPUs, walk hits and misses.",
            "XPS360");
DEFINE_bool(ps5_bjt_ahead, false,
            "XPS360 bjt: in the boot window a guest thread's first-call "
            "compile roots a walk of its static call graph (bl, tail branches, "
            "lis/addi code pointers the bulk discovery lists), compiled depth "
            "first on the ahead threads before the near / plain bulk. Same "
            "JIT code; functions it takes leave the bulk list.",
            "XPS360");
DEFINE_uint32(ps5_bjt_depth, 3,
              "XPS360 bjt: calls deep the walk goes below a guest first call.",
              "XPS360");
DEFINE_bool(ps5_bjt_ptrs, true,
            "XPS360 bjt: the walk also follows tail branches and lis/addi "
            "(ori) code pointers, only to functions the bulk discovery lists.",
            "XPS360");
DEFINE_uint32(ps5_bjt_queue_max, 8192,
              "XPS360 bjt: walk queue length; the oldest entries drop.",
              "XPS360");
DEFINE_uint32(ps5_bjt_threads, 0,
              "XPS360 bjt: extra 'Guest JIT ahead boot' threads that only "
              "serve the walk while the boot window is open (0 = none; the "
              "ps5_jit_ahead_threads ahead threads serve it first anyway).",
              "XPS360");
DEFINE_int32(ps5_bjt_bulk_cap, -1,
             "XPS360 bjt: in the boot window, while a guest fiber compiles, "
             "near + plain bulk compiles at once at most this many (-1 = "
             "unchanged: 7v / 7y rules).",
             "XPS360");
DEFINE_uint32(ps5_bjt_boot_s, 120,
              "XPS360 bjt: the boot window closes at the latest this many "
              "seconds after the scheduler start (0 = only when the pacer says "
              "play for 3 s).",
              "XPS360");
// XPS360 4d (cvar)
DEFINE_bool(
    ps5_sched_split, true,
    "Guest scheduler: one lock per guest CPU instead of one lock for all six, "
    "signals skip CPUs with no waiter of the object, one waker per parked "
    "CPU. Off = the single lock, as before. Read once, at the first use.",
    "XPS360");

#include "xenia/base/xps360_xd.h"  // XPS360 xd4 g-cvars
DECLARE_bool(ps5_poll_park);
DECLARE_uint32(ps5_poll_park_spin_us);
DECLARE_uint32(ps5_poll_park_us);

namespace xe {
namespace kernel {

// Logical CPU index of the host thread currently executing, or -1 on any
// non-dispatch thread. Set by each CPU's RunLoop.
static thread_local int t_current_cpu = -1;

// Set while a shared I/O worker is inside a queued call, so code reached from
// it can tell it is not on a guest thread.
static thread_local bool t_in_blocking_call = false;

// Raises |target| to |value| if larger. A racing stats reset drops one sample.
static void AccumulateMax(std::atomic<uint64_t>& target, uint64_t value) {
  uint64_t prev = target.load(std::memory_order_relaxed);
  while (value > prev && !target.compare_exchange_weak(
                             prev, value, std::memory_order_relaxed)) {
  }
}

// Off a dispatch thread there is no CPU to index, so the caller must bail.
static bool OnDispatchThread(const char* what) {
  if (t_current_cpu >= 0) {
    return true;
  }
  XELOGW("GuestScheduler: {} called off a dispatch thread, ignoring", what);
  return false;
}

// Clamps a thread's priority to the ready-queue index range [0, 31].
static int ClampPriority(int32_t priority) {
  return priority < 0 ? 0 : (priority > 31 ? 31 : priority);
}

#include "xenia/kernel/xps360_poll_park_rt.inc"  // XPS360 xd4 g-include

// XPS360 4d (guards). The locks of the split scheduler. With the split off
// every guard is the old lock_, held exactly where it was held before.
bool GuestScheduler::Xps360LatchSplit() {
  int8_t expected = -1;
  xps360_split_state_.compare_exchange_strong(
      expected, cvars::ps5_sched_split ? int8_t(1) : int8_t(0));
  return xps360_split_state_.load() != 0;
}

// The filter bit of one object.
static inline uint64_t Xps360WatchBit(const XObject* object) {
  return uint64_t(1) << ((uint64_t(reinterpret_cast<uintptr_t>(object)) *
                          0x9E3779B97F4A7C15ull) >>
                         58);
}

// The filter bits of everything |thread| waits on: exactly the objects
// WakeForSignal matches a blocked fiber against.
static inline uint64_t Xps360WatchBits(XThread* thread) {
  uint64_t bits = 0;
  if (const XObject* object = thread->cooperative_wait_object()) {
    bits |= Xps360WatchBit(object);
  }
  auto& links = thread->scheduler_links();
  for (uint8_t j = 0; j < links.wait_gate_count && j < 8; ++j) {
    bits |= Xps360WatchBit(links.wait_gate_objects[j]);
  }
  return bits;
}

// links.cpu read without its lock, only to pick the lock to take; the value
// is checked again under that lock. (A plain int another thread may be
// writing: one aligned 32-bit load on x86-64.)
static inline int Xps360PeekCpu(XThread::SchedulerLinks& links) {
  return __atomic_load_n(&links.cpu, __ATOMIC_RELAXED);
}

class GuestScheduler::Xps360CpuGuard {
 public:
  XE_FORCEINLINE Xps360CpuGuard(GuestScheduler* s, int cpu)
      : mutex_(s->xps360_split() ? s->xps360_cpu_locks_[cpu].mutex
                                 : s->lock_) {
    mutex_.lock();
  }
  XE_FORCEINLINE ~Xps360CpuGuard() { mutex_.unlock(); }
  Xps360CpuGuard(const Xps360CpuGuard&) = delete;
  Xps360CpuGuard& operator=(const Xps360CpuGuard&) = delete;

 private:
  std::mutex& mutex_;
};

class GuestScheduler::Xps360PairGuard {
 public:
  Xps360PairGuard(GuestScheduler* s, int a, int b) : s_(s) {
    if (!s->xps360_split()) {
      s->lock_.lock();
      return;
    }
    lo_ = a < b ? a : b;
    hi_ = a < b ? b : a;
    s->xps360_cpu_locks_[lo_].mutex.lock();
    if (hi_ != lo_) {
      s->xps360_cpu_locks_[hi_].mutex.lock();
    }
  }
  ~Xps360PairGuard() {
    if (lo_ < 0) {
      s_->lock_.unlock();
      return;
    }
    if (hi_ != lo_) {
      s_->xps360_cpu_locks_[hi_].mutex.unlock();
    }
    s_->xps360_cpu_locks_[lo_].mutex.unlock();
  }
  Xps360PairGuard(const Xps360PairGuard&) = delete;
  Xps360PairGuard& operator=(const Xps360PairGuard&) = delete;

 private:
  GuestScheduler* s_;
  int lo_ = -1;
  int hi_ = -1;
};

// Holds what guards |thread|'s links - the lock of links.cpu, or lock_ for a
// thread never queued - and, with |extra| >= 0, that CPU's lock too (the CPU
// the caller is about to link the thread on). Both are taken in lock order
// and links.cpu is checked again under them, so it cannot change while the
// guard lives.
class GuestScheduler::Xps360ThreadGuard {
 public:
  XE_FORCEINLINE Xps360ThreadGuard(GuestScheduler* s, XThread* thread,
                                   int extra = -1)
      : s_(s) {
    if (!s->xps360_split()) {
      global_ = true;
      s->lock_.lock();
      return;
    }
    auto& links = thread->scheduler_links();
    for (;;) {
      int c = Xps360PeekCpu(links);
      if (c < 0) {
        // Never queued. Only a holder of lock_ gives it a CPU.
        s->lock_.lock();
        if (Xps360PeekCpu(links) < 0) {
          global_ = true;
          lo_ = extra;
          if (lo_ >= 0) {
            s->xps360_cpu_locks_[lo_].mutex.lock();
          }
          return;
        }
        s->lock_.unlock();
        continue;
      }
      lo_ = c;
      hi_ = -1;
      if (extra >= 0 && extra != c) {
        lo_ = c < extra ? c : extra;
        hi_ = c < extra ? extra : c;
      }
      s->xps360_cpu_locks_[lo_].mutex.lock();
      if (hi_ >= 0) {
        s->xps360_cpu_locks_[hi_].mutex.lock();
      }
      // Exact now: whoever changes links.cpu holds the lock of the old value.
      if (links.cpu == c) {
        return;
      }
      if (hi_ >= 0) {
        s->xps360_cpu_locks_[hi_].mutex.unlock();
      }
      s->xps360_cpu_locks_[lo_].mutex.unlock();
    }
  }
  XE_FORCEINLINE ~Xps360ThreadGuard() {
    if (hi_ >= 0) {
      s_->xps360_cpu_locks_[hi_].mutex.unlock();
    }
    if (lo_ >= 0) {
      s_->xps360_cpu_locks_[lo_].mutex.unlock();
    }
    if (global_) {
      s_->lock_.unlock();
    }
  }
  Xps360ThreadGuard(const Xps360ThreadGuard&) = delete;
  Xps360ThreadGuard& operator=(const Xps360ThreadGuard&) = delete;

 private:
  GuestScheduler* s_;
  bool global_ = false;
  int lo_ = -1;
  int hi_ = -1;
};

// For loops over every CPU: Enter(i) before CPU i's state is touched. Split
// off: lock_ for the whole loop, as before.
class GuestScheduler::Xps360SweepGuard {
 public:
  explicit Xps360SweepGuard(GuestScheduler* s)
      : s_(s), split_(s->xps360_split()) {
    if (!split_) {
      s->lock_.lock();
    }
  }
  void Enter(int cpu) {
    if (!split_ || cpu == held_) {
      return;
    }
    if (held_ >= 0) {
      s_->xps360_cpu_locks_[held_].mutex.unlock();
    }
    held_ = cpu;
    s_->xps360_cpu_locks_[cpu].mutex.lock();
  }
  ~Xps360SweepGuard() {
    if (!split_) {
      s_->lock_.unlock();
    } else if (held_ >= 0) {
      s_->xps360_cpu_locks_[held_].mutex.unlock();
    }
  }
  Xps360SweepGuard(const Xps360SweepGuard&) = delete;
  Xps360SweepGuard& operator=(const Xps360SweepGuard&) = delete;

 private:
  GuestScheduler* s_;
  bool split_;
  int held_ = -1;
};

class GuestScheduler::Xps360AllGuard {
 public:
  explicit Xps360AllGuard(GuestScheduler* s)
      : s_(s), split_(s->xps360_split()) {
    s->lock_.lock();
    if (split_) {
      for (int i = 0; i < kMaxCpus; ++i) {
        s->xps360_cpu_locks_[i].mutex.lock();
      }
    }
  }
  ~Xps360AllGuard() {
    if (split_) {
      for (int i = kMaxCpus - 1; i >= 0; --i) {
        s_->xps360_cpu_locks_[i].mutex.unlock();
      }
    }
    s_->lock_.unlock();
  }
  Xps360AllGuard(const Xps360AllGuard&) = delete;
  Xps360AllGuard& operator=(const Xps360AllGuard&) = delete;

 private:
  GuestScheduler* s_;
  bool split_;
};

// RereadyBlocked's lock: this CPU's, and another CPU's only by try_lock (a
// re-readied fiber whose affinity moved while it was blocked). |all|: every
// lock, in order, for the pass that redoes one where a try_lock failed.
class GuestScheduler::Xps360RereadyGuard {
 public:
  Xps360RereadyGuard(GuestScheduler* s, int cpu, bool all)
      : s_(s), cpu_(cpu), split_(s->xps360_split()), all_(all) {
    if (!split_) {
      s->lock_.lock();
    } else if (all_) {
      s->lock_.lock();
      for (int i = 0; i < kMaxCpus; ++i) {
        s->xps360_cpu_locks_[i].mutex.lock();
      }
    } else {
      s->xps360_cpu_locks_[cpu].mutex.lock();
    }
  }
  // True when |target|'s ready list may be linked into.
  bool Reach(int target) {
    if (!split_ || all_ || target == cpu_ ||
        (held_ & (uint32_t(1) << target))) {
      return true;
    }
    if (s_->xps360_cpu_locks_[target].mutex.try_lock()) {
      held_ |= uint32_t(1) << target;
      return true;
    }
    return false;
  }
  ~Xps360RereadyGuard() {
    if (!split_) {
      s_->lock_.unlock();
      return;
    }
    for (int i = kMaxCpus - 1; i >= 0; --i) {
      if (all_ || i == cpu_ || (held_ & (uint32_t(1) << i))) {
        s_->xps360_cpu_locks_[i].mutex.unlock();
      }
    }
    if (all_) {
      s_->lock_.unlock();
    }
  }
  Xps360RereadyGuard(const Xps360RereadyGuard&) = delete;
  Xps360RereadyGuard& operator=(const Xps360RereadyGuard&) = delete;

 private:
  GuestScheduler* s_;
  int cpu_;
  bool split_;
  bool all_;
  uint32_t held_ = 0;
};

// XPS360 7j decl (kernel/xps360_7j.inc, included further down).
static inline uint64_t X7jWakeBegin(int cpu);
static inline void X7jWakeEnd(uint64_t t0);
void GuestScheduler::Xps360WakeCpu(int cpu_index) {
  Cpu& cpu = cpus_[cpu_index];
  // Only a parked dispatch thread needs the syscall.
  if (!cpu.parked.load() || !cpu.ready_event) {
    return;
  }
  // The event stays set until the dispatch thread takes it, so the wakers
  // that come while it is still on its way up need not set it again (each
  // Set is the event's mutex, which the waking thread wants too). The
  // dispatch thread sets parked again, and re-checks its queues, before its
  // next sleep.
  if (xps360_split() && !cpu.parked.exchange(false)) {
    if (cvars::guest_scheduler_stats) {
      xps360_wakes_shared_.fetch_add(1, std::memory_order_relaxed);
    }
    return;
  }
  if (cvars::guest_scheduler_stats) {
    xps360_wakes_.fetch_add(1, std::memory_order_relaxed);
  }
  const uint64_t x7j_w = X7jWakeBegin(cpu_index);  // XPS360 7j wake
  cpu.ready_event->Set();
  X7jWakeEnd(x7j_w);
}

#include "xenia/kernel/xps360_6c.inc"  // XPS360 6c code
#include "xenia/kernel/xps360_6m.inc"  // XPS360 6m code
#include "xenia/kernel/xps360_7f.inc"  // XPS360 7f code
#include "xenia/kernel/xps360_7j.inc"  // XPS360 7j code
#include "xenia/kernel/xps360_7n.inc"  // XPS360 7n code
#include "xenia/kernel/xps360_7y.inc"  // XPS360 7y code

// How long |thread| has sat in a ready list, in us, 0 if never stamped.
uint64_t GuestScheduler::ready_wait_us(XThread* thread) const {
  uint64_t since = thread->scheduler_links().ready_since_tick;
  if (!since || ticks_per_us_ <= 0.0) {
    return 0;
  }
  return uint64_t((Clock::host_tick_count_raw() - since) / ticks_per_us_);
}

// Counts one starvation promotion, naming the pair the first time per runner.
void GuestScheduler::NoteStarvation(int cpu_index, XThread* runner,
                                    XThread* victim, uint32_t spun) {
  stats_.starvation_yields.fetch_add(1, std::memory_order_relaxed);
  stats_.yield_downs.fetch_add(1, std::memory_order_relaxed);
  auto& links = runner->scheduler_links();
  if (links.starved_out_logged) {
    return;
  }
  links.starved_out_logged = true;
  // A safepoint yield records the pc, so last_safepoint_pc names the loop the
  // runner is stuck in when log_safepoint_pc is on.
  auto* context = runner->thread_state()->context();
  XELOGW(
      "GuestScheduler: XPS360 6y starvation guard (ps5_starve_quanta / "
      "guest_scheduler_spin_quanta) broke priority order on CPU "
      "{}: ran tid={:08X} '{}' prio={} after {} us ready, ahead of tid={:08X} "
      "'{}' prio={} which held the CPU {} slices without waiting or yielding "
      "at last_safepoint={:08X} lr={:08X}. The console would not have run it. "
      "Once per thread, see the stats counter for the rate.",
      cpu_index, victim->thread_id(), victim->thread_name(),
      victim->scheduler_links().queued_prio, ready_wait_us(victim),
      runner->thread_id(), runner->thread_name(), links.queued_prio, spun,
      uint32_t(context->last_safepoint_pc), uint32_t(context->lr));
}

// Priority levels selectable during a background-scheduling window, verbatim
// from the console. Admits 0-9 and locks out 10-17, and also clears 19, 22, 25
// and 28 for reasons nobody has characterised - kept as-is rather than
// tidied.
static constexpr uint32_t kBackgroundReadyMask = 0xEDB403FFu;
// Window length. The console arms its decrementer for 50000 ticks, which at
// the Xenon timebase of 49.875 MHz is almost exactly 1 ms.
static constexpr uint32_t kBackgroundWindowUs = 1002;
// Floor on the spacing between windows, just under a frame so a real vblank is
// never skipped. Our vblank hook runs free with the refresh cap off.
static constexpr uint32_t kBackgroundPeriodUs = 16000;

// Consumes the head-requeue request left by a preemption or a re-poll wake.
static bool TakeHeadRequeue(XThread::SchedulerLinks& links) {
  bool at_head = links.preempted || links.repoll_preempt;
  links.preempted = false;
  links.repoll_preempt = false;
  return at_head;
}

// Reporting threshold for the lock case.
static constexpr uint32_t kLockPreemptDeferReport = 65536;

// XPS360 5j: the stall dump (app_ps5/profiler_ps5.cc), called by the
// watchdog below one tick after it reported a stall (outside the CPU locks).
void (*xps360_stall_hook)(const char*) = nullptr;
static bool xps360_stall_flag = false;

// JIT safepoint handler. The cold path cleared the flag, so the deferred
// cases re-set it to retry at the next safepoint.
static void PreemptCurrentFiber(void* /*raw_context*/) {
  XThread* self = XThread::GetCurrentFiberThread();
  if (!self) {
    return;
  }
  auto* context = self->thread_state()->context();
  auto& links = self->scheduler_links();
  // A co-resident fiber would re-enter the recursive lock on this host thread
  // and silently break mutual exclusion, which is why the switch waits. Report
  // a fiber stuck here instead - it means guest code is spinning under the
  // global lock, which the lock's own holder has to resolve.
  if (xe::global_critical_region::is_held_by_current_thread()) {
    context->preempt_requested = 1;
    if (++links.preempt_defers_lock == kLockPreemptDeferReport) {
      XELOGW(
          "GuestScheduler: fiber tid={:08X} '{}' has declined {} preemptions "
          "holding the global critical region; co-resident fibers cannot run",
          self->thread_id(), self->thread_name(), kLockPreemptDeferReport);
    }
    return;
  }
  links.preempt_defers_lock = 0;
  // At DISPATCH_LEVEL the console defers a switch, for the quantum or a readied
  // thread alike, until IRQL drops below DISPATCH_LEVEL. A DPC runs to
  // completion before anything else on its processor. Host teardown has no
  // console counterpart and doesn't wait.
  auto* kpcr = context->TranslateVirtualGPR<X_KPCR*>(context->r[13]);
  // User code runs at PASSIVE_LEVEL and its r13 is not the KPCR.
  const bool in_user_code =
      self->user_mode() && self->user_mode()->in_user_code;
  if (!in_user_code && kpcr->current_irql >= 2 &&
      !self->kernel_state()->guest_scheduler()->shutting_down()) {
    ++links.preempt_defers_irql;
    context->preempt_requested = 1;
    return;
  }
  links.preempt_defers_irql = 0;
  // Where the console would interrupt user code, saving its CR in the trap
  // frame, which code running meanwhile may change.
  if (in_user_code) {
    self->SaveInterruptedUserCr();
  }
  // Involuntary quantum end, so no yield to a lower-priority thread.
  self->kernel_state()->guest_scheduler()->YieldCurrentThread(true, false);
  if (in_user_code) {
    self->RestoreInterruptedUserCr();
  }
}

// Raw host ticks per us for the watchdog's deadline math, 0 if unusable.
static double CalibrateTicksPerUs() {
  // Median of three short samples. A single busy-spin sample can be stretched
  // by a migration between big and little cores or a DVFS transition mid-loop,
  // and the accept range below is far too wide to catch a merely skewed one.
  double samples[3] = {};
  for (double& sample : samples) {
    uint64_t qpc_freq = Clock::host_tick_frequency_platform();
    uint64_t qpc0 = Clock::host_tick_count_platform();
    uint64_t tsc0 = Clock::host_tick_count_raw();
    uint64_t qpc_end = qpc0 + qpc_freq / 2000;  // ~0.5 ms
    while (Clock::host_tick_count_platform() < qpc_end) {
    }
    uint64_t qpc1 = Clock::host_tick_count_platform();
    uint64_t tsc1 = Clock::host_tick_count_raw();
    double secs = qpc1 > qpc0 ? double(qpc1 - qpc0) / double(qpc_freq) : 0.0;
    sample = secs > 0.0 ? double(tsc1 - tsc0) / (secs * 1e6) : 0.0;
  }
  if (samples[0] > samples[1]) {
    std::swap(samples[0], samples[1]);
  }
  if (samples[1] > samples[2]) {
    std::swap(samples[1], samples[2]);
  }
  if (samples[0] > samples[1]) {
    std::swap(samples[0], samples[1]);
  }
  double per_us = samples[1];
  // Spans an x86 TSC at 1-6 GHz and an ARM64 generic timer at 1-100 MHz.
  if (per_us < 0.5 || per_us > 100000.0) {
    return 0.0;
  }
  return per_us;
}

GuestScheduler::GuestScheduler(KernelState* kernel_state)
    : kernel_state_(kernel_state) {}

GuestScheduler::~GuestScheduler() { Shutdown(); }

bool GuestScheduler::enabled() { return cvars::guest_scheduler; }

int GuestScheduler::DispatchCpuOf(uint8_t guest_cpu) const {
  // Wrap rather than fold to 0: an out-of-range guest CPU is already unusual,
  // and folding every one of them onto CPU 0 stacks them on the dispatch
  // thread the main thread already uses.
  return guest_cpu % kMaxCpus;
}

int GuestScheduler::CpuOf(XThread* thread) const {
  return DispatchCpuOf(thread->guest_object<X_KTHREAD>()->current_cpu);
}

void GuestScheduler::EnsureStarted() {
  bool expected = false;
  if (!started_.compare_exchange_strong(expected, true)) {
    return;
  }
  xe::cpu::backend::preempt_yield_handler = &PreemptCurrentFiber;
  // XPS360 4d (start log)
  XELOGI("XPS360 P1b sched: {}",
         xps360_split() ? "one lock per guest CPU (ps5_sched_split on)"
                        : "one lock for all guest CPUs (ps5_sched_split off)");
  // Not in the ctor, which runs before per-title cvar overrides are applied.
  double ticks_per_us = CalibrateTicksPerUs();
  ticks_per_us_ = ticks_per_us;
  X6cStart();  // XPS360 6c start
  X7fStart();  // XPS360 7f start
  Xps360PollParkStart(ticks_per_us);  // XPS360 xd4 g-start
  quantum_ticks_ =
      static_cast<uint64_t>(ticks_per_us * cvars::guest_scheduler_quantum_us);
  background_ticks_ = static_cast<uint64_t>(ticks_per_us * kBackgroundWindowUs);
  background_period_ticks_ =
      static_cast<uint64_t>(ticks_per_us * kBackgroundPeriodUs);
  if (quantum_ticks_) {
    XELOGI("GuestScheduler: preemption slice = {} us ({} ticks)",
           uint32_t(cvars::guest_scheduler_quantum_us), quantum_ticks_);
  } else {
    // Priority and wake preemption still work, they raise the flag directly.
    XELOGW(
        "GuestScheduler: no timeslice preemption ({}), a fiber that never "
        "yields or waits can hog its CPU",
        ticks_per_us > 0.0 ? "guest_scheduler_quantum_us is 0"
                           : "host tick counter did not calibrate");
  }

  for (int i = 0; i < kMaxCpus; ++i) {
    cpus_[i].ready_event = xe::threading::Event::CreateAutoResetEvent(false);
  }
  if (quantum_ticks_) {
    watchdog_event_ = xe::threading::Event::CreateAutoResetEvent(false);
    xe::threading::Thread::CreationParameters params;
    watchdog_thread_ =
        xe::threading::Thread::Create(params, [this]() { WatchdogLoop(); });
    watchdog_thread_->set_name("Guest Scheduler Watchdog");
  }
  for (int i = 0; i < kMaxCpus; ++i) {
    xe::threading::Thread::CreationParameters params;
    cpus_[i].host_thread =
        xe::threading::Thread::Create(params, [this, i]() { RunLoop(i); });
    cpus_[i].host_thread->set_name(std::string("Guest CPU ") +
                                   std::to_string(i));
  }
}

void GuestScheduler::Shutdown() {
  if (!started_.load() && !io_started_.load()) {
    return;
  }
  if (stopped_.load()) {
    return;
  }
  shutting_down_.store(true);
  for (Cpu& cpu : cpus_) {
    if (cpu.ready_event) {
      cpu.ready_event->Set();
    }
  }
  if (io_event_) {
    io_event_->Set();
  }
  {
    // shutting_down_ is not set under this lock, so notify through it. A bare
    // notify can land in the window before a worker parks.
    std::lock_guard<std::mutex> lock(io_pool_lock_);
    io_pool_cv_.notify_all();
  }
  {
    std::lock_guard<std::mutex> lock(io_timer_lock_);
    io_timer_cv_.notify_all();
  }
  if (watchdog_event_) {
    watchdog_event_->Set();
  }
  for (Cpu& cpu : cpus_) {
    if (!cpu.host_thread) {
      continue;
    }
    // Join before reset(), which only closes the handle. A spinning fiber
    // only leaves via the preempt flag, so keep raising it until the loop
    // drains.
    int waited_ms = 0;
    while (xe::threading::Wait(cpu.host_thread.get(), false,
                               std::chrono::milliseconds(50)) ==
           xe::threading::WaitResult::kTimeout) {
      {
        Xps360SweepGuard lock(this);  // XPS360 4d (shutdown sweep)
        for (int i = 0; i < kMaxCpus; ++i) {
          lock.Enter(i);
          if (XThread* running = cpus_[i].current_thread) {
            running->thread_state()->context()->preempt_requested = 1;
          }
        }
      }
      for (int i = 0; i < kMaxCpus; ++i) {
        if (cpus_[i].ready_event) {
          cpus_[i].ready_event->Set();
        }
      }
      waited_ms += 50;
      if (waited_ms % 2000 == 0) {
        XELOGW(
            "GuestScheduler: shutdown has waited {} ms for a dispatch thread, "
            "its fiber is not reaching a safepoint",
            waited_ms);
      }
    }
    cpu.host_thread.reset();
  }
  // Every dispatch thread has exited, so no fiber reaches a safepoint again.
  xe::cpu::backend::preempt_yield_handler = nullptr;
  xe::cpu::backend::xps360_poll_park_handler = nullptr;  // XPS360 xd4 g-stop
  if (watchdog_thread_) {
    xe::threading::Wait(watchdog_thread_.get(), false);
    watchdog_thread_.reset();
  }
  // Waits out a racing EnsureIoWorker or EnsureIoTimer and stops later ones
  // starting a thread.
  std::call_once(io_once_, [] {});
  std::call_once(io_timer_once_, [] {});
  if (io_timer_thread_) {
    xe::threading::Wait(io_timer_thread_.get(), false);
    io_timer_thread_.reset();
  }
  // Before the leftover fibers are reclaimed, so no worker still writes into a
  // parked fiber's stack.
  if (io_thread_) {
    xe::threading::Wait(io_thread_.get(), false);
    io_thread_.reset();
  }
  for (auto& thread : io_pool_threads_) {
    xe::threading::Wait(thread.get(), false);
  }
  io_pool_threads_.clear();
  // Free calls no worker is left to run.
  auto drop_queued = [](std::mutex& queue_lock,
                        std::queue<BlockingCall*>& queue) {
    std::lock_guard<std::mutex> lock(queue_lock);
    for (; !queue.empty(); queue.pop()) {
      delete queue.front();
    }
  };
  drop_queued(io_lock_, io_queue_);
  drop_queued(io_pool_lock_, io_pool_queue_);
  // Outside the lock, as releasing a call's captures can free objects.
  std::multimap<uint64_t, TimedCall> timed;
  {
    std::lock_guard<std::mutex> lock(io_timer_lock_);
    timed.swap(io_timed_);
  }
  for (auto& entry : timed) {
    delete entry.second.call;
  }
  // Everything still linked is unreachable now that the dispatch threads are
  // gone. Reclaim each thread so a relaunch does not leak it and its stack.
  std::vector<XThread*> leftovers;
  {
    Xps360AllGuard lock(this);  // XPS360 4d (shutdown drain)
    auto drain = [&leftovers](XThread*& head, XThread*& tail) {
      for (XThread* t = head; t;) {
        auto& links = t->scheduler_links();
        XThread* next = links.ready_next;
        links.queued = false;
        links.blocked = false;
        links.suspended = false;
        links.ready_next = nullptr;
        leftovers.push_back(t);
        t = next;
      }
      head = nullptr;
      tail = nullptr;
    };
    for (Cpu& cpu : cpus_) {
      for (int prio = 0; prio < 32; ++prio) {
        drain(cpu.ready_head[prio], cpu.ready_tail[prio]);
      }
      cpu.ready_summary = 0;
      drain(cpu.blocked_head, cpu.blocked_tail);
      drain(cpu.suspended_head, cpu.suspended_tail);
      if (cpu.exited_thread) {
        leftovers.push_back(cpu.exited_thread);
        cpu.exited_thread = nullptr;
      }
      cpu.yield_to_other = nullptr;
      cpu.current_thread = nullptr;
      cpu.has_blocked.store(false, std::memory_order_relaxed);
    }
  }
  if (!leftovers.empty()) {
    XELOGI("GuestScheduler: reclaiming {} parked fibers on shutdown",
           leftovers.size());
  }
  for (XThread* t : leftovers) {
    // A parked waiter's registration would otherwise dangle on the object.
    XObject::AbandonCooperativeWait(t);
    t->ReclaimExited();
  }
  stopped_.store(true);
}

void GuestScheduler::EnqueueReady(XThread* thread, int cpu_index,
                                  bool yield_to_other) {
  {
    Xps360ThreadGuard lock(this, thread, cpu_index);  // XPS360 4d (enqueue)
    auto& links = thread->scheduler_links();
    // The single gate for every "make it runnable" request, so a state that
    // already owns its wake-up is a silent no-op. Blocked and suspended move
    // via RereadyBlocked and ResumeThread, all three lists sharing ready_next.
    if (links.blocked || links.suspended) {
      return;
    }
    // A running fiber's context is not saved until it yields, so only the
    // dispatch thread that owns it, links.cpu, may re-queue it.
    if (links.running && links.cpu != t_current_cpu) {
      return;
    }
    if (links.queued) {
      return;
    }
    links.queued = true;
    links.cpu = cpu_index;
    LinkReadyLocked(cpus_[cpu_index], thread, TakeHeadRequeue(links));
    if (yield_to_other) {
      cpus_[cpu_index].yield_to_other = thread;
    }
  }
  Xps360WakeCpu(cpu_index);  // XPS360 4d (enqueue wake)
}

void GuestScheduler::MarkReady(XThread* thread) {
  assert_not_null(thread);
  // Don't re-enqueue a terminated thread, or a stray Resume could revive a
  // zombie.
  if (thread->guest_object<X_KTHREAD>()->thread_state ==
      KTHREAD_STATE_TERMINATED) {
    return;
  }
  EnqueueReady(thread, CpuOf(thread));
}

void GuestScheduler::ResumeThread(XThread* thread) {
  assert_not_null(thread);
  {
    Xps360ThreadGuard lock(this, thread);  // XPS360 4d (resume)
    auto& links = thread->scheduler_links();
    if (links.suspended) {
      Cpu& cpu = cpus_[links.cpu];
      UnlinkLocked(cpu.suspended_head, cpu.suspended_tail, thread);
      links.suspended = false;
      links.ready_next = nullptr;
    }
  }
  // Only enqueues if it was never queued, e.g. created suspended.
  MarkReady(thread);
}

bool GuestScheduler::ParkSuspended(XThread* thread, int cpu_index) {
  // XPS360 4d (park suspended): the thread was dequeued here, so this CPU's
  // lock is the one a racing Resume takes too.
  Xps360CpuGuard lock(this, cpu_index);
  auto& links = thread->scheduler_links();
  // Re-read under the lock, a Resume racing the dispatcher's check would have
  // found us not yet parked and parking anyway would strand the thread.
  // Termination overrides suspension, run it so it can exit.
  if (thread->suspend_count() == 0 ||
      links.terminate_pending.load(std::memory_order_relaxed)) {
    return false;
  }
  // Clearing running last, so it is never both unowned and unlisted.
  links.suspended = true;
  links.cpu = cpu_index;
  links.ready_next = nullptr;
  links.quantum_deadline_tick = 0;
  Cpu& cpu = cpus_[cpu_index];
  LinkTailLocked(cpu.suspended_head, cpu.suspended_tail, thread);
  links.running = false;
  return true;
}

XThread* GuestScheduler::HighestReadyExcept(const Cpu& cpu, XThread* except) {
  uint32_t summary = cpu.ready_summary;
  while (summary) {
    int level = 31 - xe::lzcnt(summary);
    summary &= ~(uint32_t(1) << level);
    XThread* head = cpu.ready_head[level];
    if (head != except) {
      return head;
    }
    // Its successor outranks anything on a lower level.
    if (except->scheduler_links().ready_next) {
      return except->scheduler_links().ready_next;
    }
  }
  return nullptr;
}

XThread* GuestScheduler::DequeueReady(int cpu_index) {
  // XPS360 4d (dequeue): an empty queue costs no lock. Whoever links a fiber
  // right after this look wakes or re-flags this CPU as for any busy CPU, and
  // the park re-checks under the lock.
  if (xps360_split() &&
      cpus_[cpu_index].ready_summary.load(std::memory_order_relaxed) == 0) {
    return nullptr;
  }
  Xps360CpuGuard lock(this, cpu_index);
  Cpu& cpu = cpus_[cpu_index];
  if (cpu.ready_summary == 0) {
    return nullptr;
  }
  // Owned from here, not from SwitchTo, because in between it is in no list
  // and a concurrent MarkReady would queue it onto another CPU.
  auto own = [this](XThread* picked) {
    auto& links = picked->scheduler_links();
    links.ready_next = nullptr;
    links.queued = false;
    links.running = true;
    if (cvars::ps5_6c_stats) {  // XPS360 6c ready
      const uint64_t w = links.ready_since_tick
                             ? Clock::host_tick_count_raw() -
                                   links.ready_since_tick
                             : 0;
      links.x6c_last_ready = w;
      x6c::Add(links, x6c::kReady, w);
    }
    if (cvars::guest_scheduler_stats && links.ready_since_tick) {
      uint64_t waited = Clock::host_tick_count_raw() - links.ready_since_tick;
      stats_.ready_wait_ticks.fetch_add(waited, std::memory_order_relaxed);
      stats_.ready_wait_count.fetch_add(1, std::memory_order_relaxed);
      AccumulateMax(stats_.ready_wait_max_ticks, waited);
    }
    return picked;
  };

  // Strict priority alone lets a high-priority yield-spinner deadlock on the
  // lower-priority co-resident it depends on, so a voluntary yield opts out.
  XThread* yielder = cpu.yield_to_other;
  cpu.yield_to_other = nullptr;

  // Prefer the low priority band while a window is open. Unlike the console we
  // still run the locked-out band rather than idle, so a wrong mask can only
  // slow a thread down, never strand it.
  uint32_t summary = cpu.ready_summary;
  if (cpu.background_until_tick) {
    if (Clock::host_tick_count_raw() >= cpu.background_until_tick) {
      cpu.background_until_tick = 0;
    } else if (uint32_t banded = summary & kBackgroundReadyMask) {
      // Only a changed top bit means the mask picked a different thread.
      if (xe::lzcnt(banded) != xe::lzcnt(summary)) {
        stats_.background_picks.fetch_add(1, std::memory_order_relaxed);
      }
      summary = banded;
    }
  }

  // Highest set bit = highest ready priority.
  int level = 31 - xe::lzcnt(summary);
  XThread* thread = cpu.ready_head[level];
  // HACK with no console analogue, off unless guest_scheduler_spin_quanta is
  // set. The console starves this case too, so anything promoted here is a
  // thread the hardware would not have run. Background mode above is the real
  // mechanism - this only keeps a title moving whose defect is still unfound.
  uint32_t lower = summary & ((uint32_t(1) << level) - 1);
  // XPS360 6y starvation guard: the same rule with a higher bar, on.
  const uint32_t xps360_spin_need = cvars::guest_scheduler_spin_quanta
                                        ? cvars::guest_scheduler_spin_quanta
                                        : cvars::ps5_starve_quanta;
  const uint64_t xps360_wait_need =
      cvars::guest_scheduler_spin_quanta
          ? quantum_ticks_
          : quantum_ticks_ * uint64_t(cvars::ps5_starve_quanta);
  if (lower && xps360_spin_need) {
    // Oldest across every lower level, not just the highest one - promoting
    // the highest would leave anything under it starving past the bound. Only
    // each level's head is checked, so a thread sitting behind a peer that
    // keeps getting head-requeued can still be missed.
    int victim_level = -1;
    uint64_t oldest = UINT64_MAX;
    for (uint32_t rest = lower; rest;) {
      int l = 31 - xe::lzcnt(rest);
      rest &= ~(uint32_t(1) << l);
      uint64_t since = cpu.ready_head[l]->scheduler_links().ready_since_tick;
      if (since && since < oldest) {
        oldest = since;
        victim_level = l;
      }
    }
    if (victim_level >= 0) {
      uint64_t waited = Clock::host_tick_count_raw() - oldest;
      uint32_t spun = thread->scheduler_links().unyielded_quanta;
      // Slices burned before the victim was ready are not ones it was passed
      // over in, so make it sit out a full pass before it counts.
      if (spun >= xps360_spin_need &&
          waited >= xps360_wait_need) {  // XPS360 6y (bar)
        XThread* victim = cpu.ready_head[victim_level];
        NoteStarvation(cpu_index, thread, victim, spun);
        // Charge the promotion to the runner, so a fiber that keeps spinning
        // burns the full count again before the next one.
        thread->scheduler_links().unyielded_quanta = 0;
        cpu.ready_head[victim_level] = victim->scheduler_links().ready_next;
        if (!cpu.ready_head[victim_level]) {
          cpu.ready_tail[victim_level] = nullptr;
          cpu.ready_summary &= ~(uint32_t(1) << victim_level);
        }
        // An unconsumed yield still owes a turn, unless the yielder is what we
        // just promoted.
        cpu.yield_to_other = yielder == victim ? nullptr : yielder;
        return own(victim);
      }
    }
  }
  if (yielder && thread == yielder) {
    if (XThread* other = HighestReadyExcept(cpu, yielder)) {
      // |other| may sit mid-list, so unlink it generally rather than as a head.
      int other_level = other->scheduler_links().queued_prio;
      if (other_level < yielder->scheduler_links().queued_prio) {
        stats_.yield_downs.fetch_add(1, std::memory_order_relaxed);
      }
      UnlinkLocked(cpu.ready_head[other_level], cpu.ready_tail[other_level],
                   other);
      if (!cpu.ready_head[other_level]) {
        cpu.ready_summary &= ~(uint32_t(1) << other_level);
      }
      return own(other);
    }
  }

  cpu.ready_head[level] = thread->scheduler_links().ready_next;
  if (!cpu.ready_head[level]) {
    cpu.ready_tail[level] = nullptr;
    cpu.ready_summary &= ~(uint32_t(1) << level);
  }
  return own(thread);
}

void GuestScheduler::LinkTailLocked(XThread*& head, XThread*& tail,
                                    XThread* thread) {
  if (tail) {
    tail->scheduler_links().ready_next = thread;
  } else {
    head = thread;
  }
  tail = thread;
}

void GuestScheduler::LinkHeadLocked(XThread*& head, XThread*& tail,
                                    XThread* thread) {
  thread->scheduler_links().ready_next = head;
  head = thread;
  if (!tail) {
    tail = thread;
  }
}

void GuestScheduler::LinkReadyLocked(Cpu& cpu, XThread* thread, bool at_head) {
  auto& links = thread->scheduler_links();
  int prio = ClampPriority(thread->priority());
  links.queued_prio = prio;
  links.ready_next = nullptr;
  // Only the stats counters and the spin_quanta hack read this, so a default
  // build does not pay a tick read on every enqueue.
  links.ready_since_tick =
      (cvars::guest_scheduler_stats || cvars::guest_scheduler_spin_quanta ||
       cvars::ps5_starve_quanta ||  // XPS360 6y stamp
       cvars::ps5_7y_steal ||  // XPS360 7y stamp
       cvars::ps5_6c_stats)  // XPS360 6c stamp
          ? Clock::host_tick_count_raw()
          : 0;
  if (at_head) {
    LinkHeadLocked(cpu.ready_head[prio], cpu.ready_tail[prio], thread);
  } else {
    LinkTailLocked(cpu.ready_head[prio], cpu.ready_tail[prio], thread);
  }
  cpu.ready_summary |= uint32_t(1) << prio;
  // Outranking the running fiber flags it, so its next JIT safepoint yields
  // and the dispatcher picks us.
  XThread* running = cpu.current_thread;
  if (running && running != thread &&
      prio > ClampPriority(running->priority())) {
    running->scheduler_links().preempted = true;
    running->thread_state()->context()->preempt_requested = 1;
  }
}

void GuestScheduler::UnlinkLocked(XThread*& head, XThread*& tail,
                                  XThread* thread) {
  XThread** link = &head;
  XThread* prev = nullptr;
  while (*link) {
    if (*link == thread) {
      *link = thread->scheduler_links().ready_next;
      if (tail == thread) {
        tail = prev;
      }
      return;
    }
    prev = *link;
    link = &(*link)->scheduler_links().ready_next;
  }
}

void GuestScheduler::RequeueForPriority(XThread* thread) {
  Xps360ThreadGuard lock(this, thread);  // XPS360 4d (requeue)
  auto& links = thread->scheduler_links();
  if (!links.queued || links.cpu < 0) {
    return;
  }
  Cpu& cpu = cpus_[links.cpu];
  int old = links.queued_prio;
  UnlinkLocked(cpu.ready_head[old], cpu.ready_tail[old], thread);
  if (!cpu.ready_head[old]) {
    cpu.ready_summary &= ~(uint32_t(1) << old);
  }
  LinkReadyLocked(cpu, thread, false);
}

void GuestScheduler::MigrateForAffinity(XThread* thread) {
  int target = -1;
  // XPS360 4d (migrate): the target is read first, so its lock can be taken
  // in order together with the thread's.
  const int xps360_target = xps360_split() ? CpuOf(thread) : -1;
  {
    Xps360ThreadGuard lock(this, thread, xps360_target);
    auto& links = thread->scheduler_links();
    // A running fiber's context is not saved yet, so only its own dispatch
    // thread may move it. Parked ones re-home when they are made ready.
    if (!links.queued || links.running || links.cpu < 0) {
      return;
    }
    target = xps360_target >= 0 ? xps360_target : CpuOf(thread);
    if (target == links.cpu) {
      return;
    }
    Cpu& from = cpus_[links.cpu];
    int prio = links.queued_prio;
    UnlinkLocked(from.ready_head[prio], from.ready_tail[prio], thread);
    if (!from.ready_head[prio]) {
      from.ready_summary &= ~(uint32_t(1) << prio);
    }
    if (from.yield_to_other == thread) {
      from.yield_to_other = nullptr;
    }
    links.cpu = target;
    LinkReadyLocked(cpus_[target], thread, TakeHeadRequeue(links));
  }
  Xps360WakeCpu(target);  // XPS360 4d (migrate wake)
}

bool GuestScheduler::ForgetThread(XThread* thread) {
  Xps360AllGuard lock(this);  // touches every CPU's pointers; rare
  auto& links = thread->scheduler_links();
  // A thread that ever ran has a live fiber stack and one a dispatch thread
  // owns is about to be switched to, so neither may be freed.
  const bool reclaimable = !links.has_run && !links.running;
  if (links.cpu >= 0) {
    Cpu& cpu = cpus_[links.cpu];
    if (links.queued) {
      int prio = links.queued_prio;
      UnlinkLocked(cpu.ready_head[prio], cpu.ready_tail[prio], thread);
      if (!cpu.ready_head[prio]) {
        cpu.ready_summary &= ~(uint32_t(1) << prio);
      }
    } else if (links.blocked) {
      UnlinkLocked(cpu.blocked_head, cpu.blocked_tail, thread);
    } else if (links.suspended) {
      UnlinkLocked(cpu.suspended_head, cpu.suspended_tail, thread);
    }
  }
  links.queued = false;
  links.blocked = false;
  links.suspended = false;
  links.ready_next = nullptr;
  // Drop every raw pointer a CPU may still hold to it. A fiber detaching itself
  // keeps current_thread, which SwitchTo clears on the way out.
  for (Cpu& cpu : cpus_) {
    if (cpu.yield_to_other == thread) {
      cpu.yield_to_other = nullptr;
    }
    if (cpu.exited_thread == thread) {
      cpu.exited_thread = nullptr;
    }
    if (cpu.current_thread == thread && !links.running) {
      cpu.current_thread = nullptr;
    }
  }
  return reclaimable;
}

bool GuestScheduler::TerminateThread(XThread* thread) {
  int wake_cpu = -1;
  {
    Xps360ThreadGuard lock(this, thread);  // XPS360 4d (terminate)
    auto& links = thread->scheduler_links();
    links.terminate_pending.store(true, std::memory_order_relaxed);
    if (stopped_.load() || !started_.load()) {
      // No dispatcher will ever run it again, detach it and let the caller
      // free the stack, parked frames and all.
      if (links.cpu >= 0) {
        Cpu& cpu = cpus_[links.cpu];
        if (links.queued) {
          int prio = links.queued_prio;
          UnlinkLocked(cpu.ready_head[prio], cpu.ready_tail[prio], thread);
          if (!cpu.ready_head[prio]) {
            cpu.ready_summary &= ~(uint32_t(1) << prio);
          }
        } else if (links.blocked) {
          UnlinkLocked(cpu.blocked_head, cpu.blocked_tail, thread);
        } else if (links.suspended) {
          UnlinkLocked(cpu.suspended_head, cpu.suspended_tail, thread);
        }
      }
      links.queued = false;
      links.blocked = false;
      links.suspended = false;
      links.ready_next = nullptr;
      assert_false(links.running);
      return !links.running;
    }
    if (links.running) {
      // Force it to a safepoint, where ExitIfTerminated ends it.
      thread->thread_state()->context()->preempt_requested = 1;
      return false;
    }
    if (links.blocked || links.suspended) {
      // Termination overrides a wait or suspend. Dispatch it so it exits on
      // its own stack and the idle loop reclaims it.
      Cpu& cpu = cpus_[links.cpu];
      if (links.blocked) {
        UnlinkLocked(cpu.blocked_head, cpu.blocked_tail, thread);
      } else {
        UnlinkLocked(cpu.suspended_head, cpu.suspended_tail, thread);
      }
      links.blocked = false;
      links.suspended = false;
      links.ready_next = nullptr;
      links.queued = true;
      LinkReadyLocked(cpus_[links.cpu], thread, true);
      wake_cpu = links.cpu;
    } else if (!links.queued && !links.has_run) {
      // Created suspended and never queued, nothing is on its stack.
      return true;
    }
    // A queued thread diverts at its resume point, and one that already
    // exited or crashed is the dispatcher's to reclaim.
  }
  if (wake_cpu >= 0) {
    Xps360WakeCpu(wake_cpu);  // XPS360 4d (terminate wake)
  }
  return false;
}

void GuestScheduler::SwitchTo(XThread* next) {
  assert_not_null(next);
  assert_not_null(next->dispatch_fiber());
  auto& links = next->scheduler_links();
  if (!links.has_run) {
    links.has_run = true;
    dispatched_any_.store(true);
    XELOGI("GuestScheduler: first run tid={:08X} '{}'", next->thread_id(),
           next->thread_name());
  }
  {
    Xps360CpuGuard lock(this, t_current_cpu);  // XPS360 4d (switch in)
    assert_true(links.running);
    cpus_[t_current_cpu].switch_seq.fetch_add(1, std::memory_order_relaxed);
    cpus_[t_current_cpu].current_thread = next;
    // Grant a fresh slice only if the previous one was consumed. A preempted
    // thread resumes with its remainder, so its quantum end still arrives.
    if (!links.quantum_deadline_tick) {
      links.quantum_deadline_tick =
          Clock::host_tick_count_raw() + quantum_ticks_;
    }
    cpus_[t_current_cpu].quantum_deadline_tick = links.quantum_deadline_tick;
  }
  stats_.switches.fetch_add(1, std::memory_order_relaxed);
  XThread::SetCurrentThread(next);
  next->guest_object<X_KTHREAD>()->thread_state = KTHREAD_STATE_RUNNING;
  // A flag raised while this fiber was off-CPU is stale, the dispatcher
  // already served it. A raise racing this clear is restored by the watchdog.
  next->thread_state()->context()->preempt_requested = 0;
  // The profiler keys its scope stack by host thread, so without this every
  // fiber dispatched here would nest its scopes inside whichever one ran
  // before it. A yield resumes this line, so the restore below pairs with it.
  // With no log of its own the fiber shares this dispatch thread's, which
  // misattributes but still records.
  void* fiber_log = links.profiler_log;
  void* dispatch_log = fiber_log ? Profiler::SwapThreadLog(fiber_log) : nullptr;
  links.x6c_run_start = Clock::host_tick_count_raw();  // XPS360 6c run
  next->dispatch_fiber()->SwitchTo();
  // XPS360 7y leave: back home in its PCR before anyone may dispatch it again
  // (running is cleared below); a no-op unless it ran on a borrowed CPU.
  if (cpus_[t_current_cpu].x7y_running == next) {
    X7yLeave(next);
    cpus_[t_current_cpu].x7y_running = nullptr;
  }
  if (cvars::ps5_6c_stats && links.x6c_run_start) {
    x6c::Add(links, x6c::kRun,
             Clock::host_tick_count_raw() - links.x6c_run_start);
  }
  links.x6c_run_start = 0;
  if (fiber_log) {
    Profiler::SwapThreadLog(dispatch_log);
  }
  // Back on the idle fiber.
  {
    Xps360CpuGuard lock(this, t_current_cpu);  // XPS360 4d (switch out)
    links.running = false;
    cpus_[t_current_cpu].current_thread = nullptr;
  }
  XThread::SetCurrentThread(nullptr);
}

void GuestScheduler::ReportGlobalLockHazard() {
  static constexpr size_t kMaxReports = 32;
  static constexpr size_t kMaxFrames = 32;

  XThread* self = XThread::GetCurrentThread();
  uint32_t tid = self ? self->thread_id() : 0;
  const char* name = self ? self->thread_name().c_str() : "?";

  cpu::StackWalker* stack_walker =
      kernel_state_->processor() ? kernel_state_->processor()->stack_walker()
                                 : nullptr;
  if (!stack_walker) {
    if (!global_lock_hazard_saturated_.exchange(true)) {
      XELOGW(
          "GuestScheduler: fiber tid={:08X} '{}' yielded while holding the "
          "global critical region (no stack walker to name the shim).",
          tid, name);
    }
    return;
  }

  uint64_t frame_pcs[kMaxFrames] = {};
  uint64_t stack_hash = 0;
  size_t frame_count =
      stack_walker->CaptureStackTrace(frame_pcs, 0, kMaxFrames, &stack_hash);
  if (!frame_count) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(global_lock_hazard_mutex_);
    if (!global_lock_hazard_stacks_.insert(stack_hash).second) {
      return;  // Already reported.
    }
    if (global_lock_hazard_stacks_.size() >= kMaxReports) {
      global_lock_hazard_saturated_.store(true, std::memory_order_relaxed);
    }
  }

  cpu::StackFrame frames[kMaxFrames] = {};
  stack_walker->ResolveStack(frame_pcs, frames, frame_count);

  uint32_t guest_lr = self ? uint32_t(self->thread_state()->context()->lr) : 0;
  // The region is a scoped lock, so the acquiring shim is an ancestor frame.
  XELOGW(
      "GuestScheduler: fiber tid={:08X} '{}' yielded while holding the global "
      "critical region (guest lr={:08X}). A co-resident fiber can now re-enter "
      "the recursive lock. Yield path host stack:",
      tid, name, guest_lr);
  for (size_t i = 0; i < frame_count; ++i) {
    cpu::StackFrame& frame = frames[i];
    if (frame.type == cpu::StackFrame::Type::kHost) {
      XELOGW("  #{:02} host  {:016X} {}", i, frame.host_pc,
             frame.host_symbol.name[0] ? frame.host_symbol.name : "?");
    } else {
      XELOGW("  #{:02} guest {:016X} pc={:08X}", i, frame.host_pc,
             frame.guest_pc);
    }
  }
}

void GuestScheduler::YieldToScheduler() {
  if (!OnDispatchThread("YieldToScheduler")) {
    return;
  }
  if (!global_lock_hazard_saturated_.load(std::memory_order_relaxed) &&
      xe::global_critical_region::is_held_by_current_thread()) {
    ReportGlobalLockHazard();
  }
  cpus_[t_current_cpu].idle_fiber->SwitchTo();
}

void GuestScheduler::ExitIfTerminated() {
  XThread* self = XThread::GetCurrentFiberThread();
  if (!self || !self->scheduler_links().terminate_pending.load(
                   std::memory_order_relaxed)) {
    return;
  }
  // The wait registration may be newer than the one Terminate abandoned.
  XObject::AbandonCooperativeWait(self);
  // A park or dispatch since the terminate may have overwritten this.
  self->guest_object<X_KTHREAD>()->thread_state = KTHREAD_STATE_TERMINATED;
  NotifyThreadExited(self);
  YieldToScheduler();  // never returns
}

bool GuestScheduler::YieldCurrentThread(bool quantum_end, bool to_lower) {
  if (!OnDispatchThread("YieldCurrentThread")) {
    return false;
  }
  // An externally terminated thread stops here.
  ExitIfTerminated();
  XThread* self = XThread::GetCurrentThread();
  auto& links = self->scheduler_links();
  // Neither a preemption nor a re-poll wake is a quantum end, so both resume at
  // the head with the rest of the slice and no decay.
  bool keep_slice = links.preempted || links.repoll_preempt;
  // Only a slice actually run out leaves a spinning fiber. A wait or voluntary
  // yield means it can give up the CPU, and a bump that kept its slice did not
  // cost it one.
  if (to_lower) {
    links.unyielded_quanta = 0;
  } else if (!keep_slice) {
    ++links.unyielded_quanta;
  }
  if (quantum_end && !keep_slice) {
    self->OnQuantumEnd();
  }
  if (!keep_slice) {
    links.quantum_deadline_tick = 0;
  }
  int cpu_index = t_current_cpu;
  uint64_t seq_before =
      cpus_[cpu_index].switch_seq.load(std::memory_order_relaxed);
  // Re-queue on the current CPU, not the affinity CPU, because our context is
  // not saved until the yield below and another CPU must not grab it yet.
  EnqueueReady(self, t_current_cpu, to_lower);
  YieldToScheduler();
  // Terminated while queued.
  ExitIfTerminated();
  // One dispatch is our own resume, more means another fiber ran in between.
  // A migration to another CPU counts as scheduling activity outright.
  return t_current_cpu != cpu_index ||
         cpus_[cpu_index].switch_seq.load(std::memory_order_relaxed) -
                 seq_before >
             1;
}

bool GuestScheduler::YieldExecution(bool quantum_end) {
  if (!OnDispatchThread("YieldExecution")) {
    return false;
  }
  XThread* self = XThread::GetCurrentThread();
  auto& links = self->scheduler_links();
  int cpu_index = t_current_cpu;
  Cpu& cpu = cpus_[cpu_index];
  // Anything RunLoop would act on before re-dispatching this fiber.
  if (cpu.ready_summary.load(std::memory_order_relaxed) ||
      self->thread_state()->context()->preempt_requested || links.preempted ||
      links.repoll_preempt ||
      links.terminate_pending.load(std::memory_order_relaxed) ||
      cpu.repoll_now.load(std::memory_order_relaxed) || self->suspend_count() ||
      CpuOf(self) != cpu_index ||
      Clock::QueryHostUptimeMillis() >= cpu.next_timed_repoll_ms) {
    return YieldCurrentThread(quantum_end);
  }
  links.unyielded_quanta = 0;
  if (cvars::guest_scheduler_stats) {
    stats_.skipped_yields.fetch_add(1, std::memory_order_relaxed);
  }
  return false;
}

void GuestScheduler::SpinYield(std::chrono::milliseconds host_sleep) {
  XThread* self = XThread::GetCurrentFiberThread();
  if (self) {
    // The holder we spin on may be a fiber queued behind us on this same
    // dispatch thread, so yielding the host thread would never let it run.
    auto* scheduler = self->kernel_state()->guest_scheduler();
    if (host_sleep.count()) {
      // Parking rather than re-queueing, so a lone fiber idles instead of
      // spinning its dispatch thread at full speed.
      scheduler->BlockCurrentThread();
    } else {
      scheduler->YieldCurrentThread(false);
    }
    return;
  }
  if (host_sleep.count()) {
    xe::threading::Sleep(host_sleep);
  } else {
    xe::threading::MaybeYield();
  }
}

void GuestScheduler::EnsureIoWorker() {
  std::call_once(io_once_, [this]() {
    io_event_ = xe::threading::Event::CreateAutoResetEvent(false);
    xe::threading::Thread::CreationParameters params;
    io_thread_ =
        xe::threading::Thread::Create(params, [this]() { IoWorkerLoop(); });
    io_thread_->set_name("Guest I/O");
    io_started_.store(true);
  });
}

bool GuestScheduler::CurrentThreadOffloadsBlockingCalls() {
  if (!enabled() || !XThread::GetCurrentFiberThread()) {
    return false;
  }
  // The offloaded call can need the global critical region itself, and only
  // this fiber can release it, so holding it means running inline.
  return !xe::global_critical_region::is_held_by_current_thread();
}

void GuestScheduler::WaitOnFence(xe::threading::Fence& fence) {
  XThread* self = enabled() ? XThread::GetCurrentFiberThread() : nullptr;
  if (!self) {
    fence.Wait();
    return;
  }
  auto* scheduler = self->kernel_state()->guest_scheduler();
  self->set_cooperative_wait_shape(XThread::CooperativeWaitKind::kFence,
                                   nullptr, 0);
  while (!fence.TryWait()) {
    // The signaler touches the fence on this stack, terminate must not free
    // it.
    scheduler->BlockCurrentThread(0, 0, false, false);
  }
  self->clear_cooperative_wait_shape();
}

void GuestScheduler::PostHostCall(std::function<void()> fn,
                                  BlockingCallClass call_class) {
  auto* call = new BlockingCall;
  call->fn = std::move(fn);
  if (!EnqueueBlockingCall(call, call_class)) {
    call->fn();
    delete call;
  }
}

void GuestScheduler::PostHostCallAt(uint64_t deadline_ms,
                                    std::function<void()> fn,
                                    BlockingCallClass call_class) {
  if (deadline_ms > Clock::QueryHostUptimeMillis()) {
    EnsureIoTimer();
    std::lock_guard<std::mutex> lock(io_timer_lock_);
    if (!shutting_down_.load()) {
      auto* call = new BlockingCall;
      call->fn = std::move(fn);
      io_timed_.emplace(deadline_ms, TimedCall{call, call_class});
      io_timer_cv_.notify_one();
      return;
    }
  }
  PostHostCall(std::move(fn), call_class);
}

void GuestScheduler::EnsureIoTimer() {
  std::call_once(io_timer_once_, [this]() {
    xe::threading::Thread::CreationParameters params;
    io_timer_thread_ =
        xe::threading::Thread::Create(params, [this]() { IoTimerLoop(); });
    io_timer_thread_->set_name("Guest I/O Timer");
    io_started_.store(true);
  });
}

void GuestScheduler::IoTimerLoop() {
  Profiler::ThreadEnter("GuestScheduler IO Timer");
  std::unique_lock<std::mutex> lock(io_timer_lock_);
  while (!shutting_down_.load()) {
    if (io_timed_.empty()) {
      io_timer_cv_.wait(lock);
      continue;
    }
    auto due = io_timed_.begin();
    const uint64_t now = Clock::QueryHostUptimeMillis();
    if (due->first > now) {
      io_timer_cv_.wait_for(lock, std::chrono::milliseconds(due->first - now));
      continue;
    }
    const TimedCall timed = due->second;
    io_timed_.erase(due);
    lock.unlock();
    if (!EnqueueBlockingCall(timed.call, timed.call_class)) {
      delete timed.call;
    }
    lock.lock();
  }
}

bool GuestScheduler::EnqueueBlockingCall(BlockingCall* call,
                                         BlockingCallClass call_class) {
  call->queued_ns = Clock::host_tick_count_raw();
  if (call_class == BlockingCallClass::kConcurrent) {
    return EnqueuePoolCall(call);
  }
  EnsureIoWorker();
  {
    std::lock_guard<std::mutex> lock(io_lock_);
    if (shutting_down_.load()) {
      return false;
    }
    io_queue_.push(call);
  }
  io_event_->Set();
  return true;
}

bool GuestScheduler::CurrentThreadIsBlockingCallWorker() {
  return t_in_blocking_call;
}

void GuestScheduler::RunBlockingCall(BlockingCall* call) {
  x6m::Probe xps360_6m_probe;  // XPS360 6m probe
  x6m::Begin(xps360_6m_probe);
  uint64_t started = Clock::host_tick_count_raw();
  t_in_blocking_call = true;
  call->fn();
  t_in_blocking_call = false;
  uint64_t finished = Clock::host_tick_count_raw();
  // Raw ticks, converted only at report time.
  uint64_t queued_for = started - call->queued_ns;
  x6m::End(xps360_6m_probe, started, finished, queued_for);
  stats_.io_calls.fetch_add(1, std::memory_order_relaxed);
  stats_.io_queue_ns.fetch_add(queued_for, std::memory_order_relaxed);
  stats_.io_run_ns.fetch_add(finished - started, std::memory_order_relaxed);
  AccumulateMax(stats_.io_queue_max_ns, queued_for);
  delete call;
}

void GuestScheduler::IoWorkerLoop() {
  Profiler::ThreadEnter("GuestScheduler IO");
  while (!shutting_down_.load()) {
    BlockingCall* call = nullptr;
    {
      std::lock_guard<std::mutex> lock(io_lock_);
      if (!io_queue_.empty()) {
        call = io_queue_.front();
        io_queue_.pop();
      }
    }
    if (!call) {
      xe::threading::Wait(io_event_.get(), false);
      continue;
    }
    RunBlockingCall(call);
  }
}

void GuestScheduler::StartPoolWorkerLocked() {
  xe::threading::Thread::CreationParameters params;
  auto thread =
      xe::threading::Thread::Create(params, [this]() { IoPoolWorkerLoop(); });
  thread->set_name(std::string("Guest I/O ") +
                   std::to_string(io_pool_threads_.size()));
  io_pool_threads_.push_back(std::move(thread));
  io_pool_size_.store(io_pool_threads_.size(), std::memory_order_relaxed);
  io_started_.store(true);
}

bool GuestScheduler::EnqueuePoolCall(BlockingCall* call) {
  {
    std::lock_guard<std::mutex> lock(io_pool_lock_);
    if (shutting_down_.load()) {
      return false;
    }
    io_pool_queue_.push(call);
    // Queued work counts as well as running work. In a burst every call can
    // arrive before a worker has picked any up, and a busy count alone would
    // see an idle pool and never grow it.
    if (io_pool_busy_ + io_pool_queue_.size() > io_pool_threads_.size() &&
        io_pool_threads_.size() < kMaxIoPoolThreads) {
      StartPoolWorkerLocked();
    }
  }
  io_pool_cv_.notify_one();
  return true;
}

void GuestScheduler::IoPoolWorkerLoop() {
  Profiler::ThreadEnter("GuestScheduler IO Pool");
  std::unique_lock<std::mutex> lock(io_pool_lock_);
  while (!shutting_down_.load()) {
    if (io_pool_queue_.empty()) {
      io_pool_cv_.wait(lock);
      continue;
    }
    BlockingCall* call = io_pool_queue_.front();
    io_pool_queue_.pop();
    ++io_pool_busy_;
    AccumulateMax(stats_.io_peak_inflight, io_pool_busy_);
    lock.unlock();
    RunBlockingCall(call);
    lock.lock();
    --io_pool_busy_;
  }
}

void GuestScheduler::WakeAll() {
  if (!started_.load()) {
    return;
  }
  // Skip the lock when no CPU has a blocked waiter. A stale hint costs at
  // most one backoff interval.
  bool any_blocked = false;
  for (int i = 0; i < kMaxCpus; ++i) {
    if (cpus_[i].has_blocked.load()) {
      any_blocked = true;
      break;
    }
  }
  if (!any_blocked) {
    return;
  }
  // Ask each CPU with a blocked waiter to re-poll, bumping its runner only when
  // a waiter outranks it - an equal-priority bump would head-requeue it past
  // ready threads on every signal. The waiter may not re-poll ready, so this is
  // repoll_preempt and not links.preempted.
  {
    Xps360SweepGuard lock(this);  // XPS360 4d (wake all)
    for (int i = 0; i < kMaxCpus; ++i) {
      Cpu& cpu = cpus_[i];
      // Split: has_blocked is set before a fiber joins the list (see
      // BlockCurrentThread), so false here means an empty list.
      if (xps360_split() && !cpu.has_blocked.load()) {
        continue;
      }
      lock.Enter(i);
      if (!cpu.blocked_head) {
        continue;
      }
      cpu.repoll_now.store(true, std::memory_order_relaxed);
      XThread* running = cpu.current_thread;
      if (running &&
          cpu.max_blocked_prio > ClampPriority(running->priority())) {
        running->scheduler_links().repoll_preempt = true;
        running->thread_state()->context()->preempt_requested = 1;
      }
    }
  }
  for (int i = 0; i < kMaxCpus; ++i) {
    if (cpus_[i].has_blocked.load(std::memory_order_relaxed)) {
      Xps360WakeCpu(i);  // XPS360 4d (wake all wake)
    }
  }
}

void GuestScheduler::WakeForSignal(const XObject* object) {
  if (!started_.load()) {
    return;
  }
  bool any_blocked = false;
  for (int i = 0; i < kMaxCpus; ++i) {
    if (cpus_[i].has_blocked.load()) {
      any_blocked = true;
      break;
    }
  }
  if (!any_blocked) {
    return;
  }
  bool wake[kMaxCpus] = {};
  {
    Xps360SweepGuard lock(this);  // XPS360 4d (wake signal)
    const bool xps360_on = xps360_split();
    const uint64_t xps360_bit = Xps360WatchBit(object);
    // Wake the CPUs hosting a waiter whose wait includes this object. The
    // walk is bounded by the blocked population, which the empty-yield fast
    // path keeps small.
    for (int i = 0; i < kMaxCpus; ++i) {
      Cpu& cpu = cpus_[i];
      if (xps360_on) {
        // No lock for a CPU that cannot host a waiter of this object. The
        // caller bumped the object's epoch before this load, and a fiber
        // sets its filter bits and has_blocked before it reads the epoch
        // (BlockCurrentThread), so either this load sees the fiber or the
        // fiber sees the new epoch and asks for its own re-poll.
        if (!cpu.has_blocked.load() ||
            !(cpu.xps360_watch_filter.load() & xps360_bit)) {
          if (cvars::guest_scheduler_stats) {
            xps360_sig_skipped_.fetch_add(1, std::memory_order_relaxed);
          }
          continue;
        }
        if (cvars::guest_scheduler_stats) {
          xps360_sig_walked_.fetch_add(1, std::memory_order_relaxed);
        }
        lock.Enter(i);
      }
      if (!cpu.blocked_head) {
        continue;
      }
      bool any_watcher = false;
      int watcher_prio = 0;
      // XPS360 7n find: the compact list answers unless it is full.
      const int x7n_found = cvars::ps5_7n_waiter_list
                                ? X7nFind(cpu, object, &watcher_prio)
                                : -1;
      if (x7n_found >= 0) {
        any_watcher = x7n_found != 0;
      } else
      for (XThread* t = cpu.blocked_head; t;
           t = t->scheduler_links().ready_next) {
        auto& links = t->scheduler_links();
        bool watches = t->cooperative_wait_object() == object;
        if (!watches) {
          for (uint8_t j = 0; j < links.wait_gate_count; ++j) {
            if (links.wait_gate_objects[j] == object) {
              watches = true;
              break;
            }
          }
        }
        if (watches) {
          int prio = ClampPriority(t->priority());
          watcher_prio = any_watcher ? std::max(watcher_prio, prio) : prio;
          any_watcher = true;
        }
      }
      if (!any_watcher) {
        continue;
      }
      cpu.repoll_now.store(true, std::memory_order_relaxed);
      XThread* running = cpu.current_thread;
      // Speculative like WakeAll's, so a re-poll wake rather than a preemption.
      if (running && watcher_prio > ClampPriority(running->priority())) {
        running->scheduler_links().repoll_preempt = true;
        running->thread_state()->context()->preempt_requested = 1;
      }
      wake[i] = true;
    }
  }
  for (int i = 0; i < kMaxCpus; ++i) {
    if (wake[i]) {
      Xps360WakeCpu(i);  // XPS360 4d (wake signal wake)
    }
  }
}

void GuestScheduler::NotifyThreadExited(XThread* thread) {
  if (!OnDispatchThread("NotifyThreadExited")) {
    return;
  }
  XELOGI("GuestScheduler: exited tid={:08X} '{}'", thread->thread_id(),
         thread->thread_name());
  // This CPU's dispatch loop reclaims it, since we can't drop the last handle
  // while running on its fiber.
  cpus_[t_current_cpu].exited_thread = thread;
}

void GuestScheduler::BlockCurrentThread(uint64_t deadline_ms,
                                        uint32_t wait_epoch, bool alertable,
                                        bool interruptible) {
  if (!OnDispatchThread("BlockCurrentThread")) {
    return;
  }
  if (interruptible) {
    ExitIfTerminated();
  }
  XThread* self = XThread::GetCurrentThread();
  int cpu_index = t_current_cpu;
  X7jNoteBlock(self);  // XPS360 7j block
  // Gate only types whose every satisfying transition calls
  // WakeCooperativeWaiters, anything else polls every pass.
  XObject* wait_object = self->cooperative_wait_object();
  bool gated = false;
  if (wait_object) {
    switch (wait_object->type()) {
      case XObject::Type::Event:
      case XObject::Type::Semaphore:
      case XObject::Type::Mutant:
        gated = true;
        break;
      default:
        break;
    }
  } else if (self->cooperative_wait_set_count()) {
    // Multi-wait: gated on the summed epoch of its whole set. Without this it
    // re-readied on every pass, which is most of the scheduler's churn in
    // titles that park worker pools on WaitForMultipleObjects.
    gated = true;
  } else if (deadline_ms && !alertable &&
             static_cast<XThread::CooperativeWaitKind>(
                 self->scheduler_links().wait_kind) ==
                 XThread::CooperativeWaitKind::kDelay) {
    // Pure timed sleep: only the clock can end it, so park until the deadline
    // instead of waking every kPollBackoffMs. Keyed to the delay wait kind -
    // a timed wait whose objects could not be tracked (a 9+ object
    // WaitMultiple) also arrives here objectless with a deadline, and gating
    // that would leave its signals unseen until the deadline or backstop.
    gated = true;
  }
  {
    Xps360CpuGuard lock(this, cpu_index);  // XPS360 4d (block)
    if (xps360_split()) {
      // Before the epoch compare below: a signaller bumps the epoch and then
      // loads these (seq_cst on both sides), so it cannot miss this fiber
      // without this fiber seeing its bump.
      cpus_[cpu_index].xps360_watch_filter.fetch_or(Xps360WatchBits(self));
      cpus_[cpu_index].has_blocked.store(true);
    }
    // A signal between the caller's failed poll and this park bumped the epoch
    // but walked the blocked list before we joined it, so nothing would re-poll
    // us before the backstop. Compare under the walk's own lock and poke this
    // CPU on a mismatch; returning to re-poll instead livelocks when the epoch
    // churns faster than a park roundtrip.
    if (gated) {
      uint32_t epoch_now = 0;
      bool epoch_gated = false;
      if (wait_object) {
        epoch_now = wait_object->cooperative_signal_epoch();
        epoch_gated = true;
      } else if (self->cooperative_wait_set_count()) {
        epoch_now = self->cooperative_wait_set_epoch();
        epoch_gated = true;
      }
      // Likewise a kernel APC inserted after the caller last checked.
      if ((epoch_gated && epoch_now != wait_epoch) ||
          (interruptible && self->HasDeliverableKernelApc())) {
        cpus_[cpu_index].repoll_now.store(true, std::memory_order_relaxed);
      }
    }
    auto& links = self->scheduler_links();
    // Park self (running, in no list) on this CPU's blocked list.
    links.blocked = true;
    links.preempted = false;
    links.repoll_preempt = false;
    links.unyielded_quanta = 0;
    links.cpu = cpu_index;
    links.ready_next = nullptr;
    links.wait_gated = gated;
    links.wait_alertable = alertable;
    links.wait_interruptible = interruptible;
    links.wait_epoch = wait_epoch;
    links.wait_deadline_ms = deadline_ms;
    // A wait consumes the slice.
    links.quantum_deadline_tick = 0;
    Cpu& cpu = cpus_[cpu_index];
    LinkTailLocked(cpu.blocked_head, cpu.blocked_tail, self);
    int prio = ClampPriority(self->priority());
    X7nAdd(cpu, self, prio);  // XPS360 7n block
    if (prio > cpu.max_blocked_prio) {
      cpu.max_blocked_prio = prio;
    }
    // Timed need of this waiter: the poll cadence for ungated and alertable
    // waits, a gated deadline, nothing for a quiet gated wait.
    uint64_t due = gated ? deadline_ms : 0;
    if (!gated || alertable) {
      uint64_t cadence = Clock::QueryHostUptimeMillis() + kPollBackoffMs;
      if (!due || cadence < due) {
        due = cadence;
      }
    }
    if (due && due < cpu.next_timed_repoll_ms) {
      cpu.next_timed_repoll_ms = due;
    }
    // seq_cst pairs with the wake pre-filters' loads: epoch-read-then-store
    // here vs bump-then-load there, so at least one side always sees the other.
    cpu.has_blocked.store(true);
  }
  self->guest_object<X_KTHREAD>()->thread_state = KTHREAD_STATE_WAITING;
  // XPS360 6c block: blocked time by kind (minus the ready wait after it).
  const uint64_t x6c_t0 =
      cvars::ps5_6c_stats ? Clock::host_tick_count_raw() : 0;
  const int x6c_slot = x6c_t0 ? X6cBlockSlot(self) : 0;
  self->scheduler_links().x6c_last_ready = 0;
  YieldToScheduler();
  if (x6c_t0) {
    X6cNoteBlock(self, x6c_slot, x6c_t0);
    X7fNoteBlock(self, x6c_slot, x6c_t0);  // XPS360 7f block
  }
  // Terminated while parked, TerminateThread re-readied us to exit here.
  if (interruptible) {
    ExitIfTerminated();
  }
}

void GuestScheduler::RereadyBlocked(int cpu_index) {
  uint32_t wake_mask = 0;
  stats_.repolls.fetch_add(1, std::memory_order_relaxed);
  // XPS360 4d (reready): one pass under this CPU's lock. Only when a fiber
  // has to go to another CPU whose lock is busy is the pass done again with
  // every lock held (that fiber stayed parked in between).
  bool xps360_all = false;
  bool xps360_force = false;
  bool xps360_redo;
  do {
    xps360_redo = false;
    Xps360RereadyGuard lock(this, cpu_index, xps360_all);
    if (xps360_all) {
      xps360_redos_.fetch_add(1, std::memory_order_relaxed);
    }
    uint64_t xps360_filter = 0;
    Cpu& cpu = cpus_[cpu_index];
    X7nReset(cpu);  // XPS360 7n reset
    uint64_t now_ms = Clock::QueryHostUptimeMillis();
    bool force_all = now_ms >= cpu.next_force_repoll_ms || xps360_force;
    xps360_force = force_all;
    if (force_all) {
      cpu.next_force_repoll_ms = now_ms + kRepollBackstopMs;
    }
    // Earliest timed need among the waiters kept parked, the backstop bounds
    // it. Waiters re-readied below re-park through BlockCurrentThread, which
    // lowers it again before this CPU can sleep.
    uint64_t next_due = cpu.next_force_repoll_ms;
    XThread* kept_head = nullptr;
    XThread* kept_tail = nullptr;
    int kept_max_prio = -1;
    XThread* t = cpu.blocked_head;
    while (t) {
      auto& links = t->scheduler_links();
      XThread* next = links.ready_next;
      // Skip a gated waiter whose wait cannot have resolved yet.
      if (links.wait_gated && !force_all) {
        // Three gate kinds: a single object's epoch, a multi-wait's summed
        // epoch, or (neither) a pure timed sleep that only the deadline below
        // can resolve.
        XObject* obj = t->cooperative_wait_object();
        bool may_have_resolved = false;
        if (obj) {
          may_have_resolved =
              obj->cooperative_signal_epoch() != links.wait_epoch;
        } else if (links.wait_gate_count) {
          may_have_resolved =
              t->cooperative_wait_set_epoch() != links.wait_epoch;
        }
        // XPS360 7j fifo skip: signalled, but not its turn.
        if (may_have_resolved && obj &&
            !(links.wait_deadline_ms && now_ms >= links.wait_deadline_ms) &&
            !(links.wait_alertable && t->HasPendingUserApc()) &&
            !(links.wait_interruptible && t->HasDeliverableKernelApc()) &&
            X7jFifoKeep(t, obj, &links.wait_epoch)) {
          may_have_resolved = false;
        }
        if (!may_have_resolved &&
            !(links.wait_deadline_ms && now_ms >= links.wait_deadline_ms) &&
            !(links.wait_alertable && t->HasPendingUserApc()) &&
            !(links.wait_interruptible && t->HasDeliverableKernelApc())) {
          links.ready_next = nullptr;
          LinkTailLocked(kept_head, kept_tail, t);
          xps360_filter |= Xps360WatchBits(t);  // XPS360 4d (reready kept)
          int prio = ClampPriority(t->priority());
          X7nAdd(cpu, t, prio);  // XPS360 7n kept
          if (prio > kept_max_prio) {
            kept_max_prio = prio;
          }
          if (links.wait_deadline_ms && links.wait_deadline_ms < next_due) {
            next_due = links.wait_deadline_ms;
          }
          if (links.wait_alertable && now_ms + kPollBackoffMs < next_due) {
            // APCs inserted without a WakeAll are only found by polling.
            next_due = now_ms + kPollBackoffMs;
          }
          t = next;
          continue;
        }
      }
      // Its current guest CPU, not the one it blocked on, since
      // KeSetAffinityThread may have moved it while blocked.
      int target = CpuOf(t);
      // XPS360 4d (reready target)
      if (!lock.Reach(target)) {
        xps360_redo = true;
        links.ready_next = nullptr;
        LinkTailLocked(kept_head, kept_tail, t);
        xps360_filter |= Xps360WatchBits(t);
        int xps360_prio = ClampPriority(t->priority());
        X7nAdd(cpu, t, xps360_prio);  // XPS360 7n kept2
        if (xps360_prio > kept_max_prio) {
          kept_max_prio = xps360_prio;
        }
        t = next;
        continue;
      }
      X7jNoteReready(t, force_all, now_ms);  // XPS360 7j reready
      links.blocked = false;
      links.queued = true;
      stats_.rereadied.fetch_add(1, std::memory_order_relaxed);
      links.cpu = target;
      LinkReadyLocked(cpus_[target], t, TakeHeadRequeue(links));
      if (target != cpu_index) {
        wake_mask |= uint32_t(1) << target;
      }
      t = next;
    }
    cpu.blocked_head = kept_head;
    cpu.blocked_tail = kept_tail;
    cpu.max_blocked_prio = kept_max_prio;
    cpu.next_timed_repoll_ms = next_due;
    cpu.has_blocked.store(kept_head != nullptr, std::memory_order_relaxed);
    // XPS360 4d (reready end): the filter is now exactly the kept waiters.
    cpu.xps360_watch_filter.store(xps360_filter, std::memory_order_relaxed);
    xps360_all = true;
  } while (xps360_redo);
  // Wake any other dispatch thread that received a ready fiber (this one runs).
  for (int i = 0; i < kMaxCpus; ++i) {
    if (wake_mask & (uint32_t(1) << i)) {
      Xps360WakeCpu(i);
    }
  }
}

void GuestScheduler::RunLoop(int cpu_index) {
  t_current_cpu = cpu_index;
  Profiler::ThreadEnter(
      ("GuestScheduler CPU " + std::to_string(cpu_index)).c_str());
  Cpu& cpu = cpus_[cpu_index];
  // Adopt this host thread's stack as this CPU's idle fiber.
  cpu.idle_fiber = xe::threading::Fiber::CreateFromThread();
  XELOGI("GuestScheduler: CPU {} dispatch loop started", cpu_index);
  xps360_pause::loops.fetch_add(1);  // XPS360 ui5 (loops)

  while (!shutting_down_.load()) {
    if (cpu_index == 0) {
      ReportStatsIfDue();
    }
    // XPS360 ui5 (park): the Guide's pause holds this guest CPU here, between
    // fibers (a running one comes back at its next yield / quantum end).
    if (xps360_pause::paused.load(std::memory_order_relaxed)) {
      xps360_pause::parked.fetch_add(1);
      while (xps360_pause::paused.load() && !shutting_down_.load()) {
        usleep(2000);
      }
      xps360_pause::parked.fetch_sub(1);
      cpu.repoll_now.store(true, std::memory_order_relaxed);
      continue;
    }
    // Re-poll blocked waiters on a timer even while other fibers run, or a
    // busy fiber that rarely waits would starve them. The timer runs at what
    // the parked waiters actually need, a wake skips it entirely.
    uint64_t now = Clock::QueryHostUptimeMillis();
    if (cpu.repoll_now.exchange(false, std::memory_order_relaxed) ||
        now >= cpu.next_timed_repoll_ms) {
      const uint64_t x7j_rp = X7jParkBegin();  // XPS360 7j repoll
      RereadyBlocked(cpu_index);
      X7jRepoll(cpu_index, x7j_rp);
    }

    XThread* next = DequeueReady(cpu_index);
    // XPS360 7y run: this CPU took |next| from a busy one (X7ySteal) - one
    // dispatch here, no move home first.
    const bool x7y_stolen = next && next == cpu.x7y_stolen;
    cpu.x7y_stolen = nullptr;
    if (next) {
      // XPS360 4d (idle gap): how long this CPU had nothing to run.
      if (cpu.xps360_idle_t0) {
        const uint64_t xps360_gap_us =
            ticks_per_us_ > 0.0
                ? uint64_t(double(Clock::host_tick_count_raw() -
                                  cpu.xps360_idle_t0) /
                           ticks_per_us_)
                : 0;
        cpu.xps360_idle_t0 = 0;
        static constexpr uint32_t kXps360GapUs[7] = {25,  50,   100, 200,
                                                     400, 1000, 4000};
        int xps360_bucket = 0;
        while (xps360_bucket < 7 &&
               xps360_gap_us >= kXps360GapUs[xps360_bucket]) {
          ++xps360_bucket;
        }
        cpu.xps360_gap[xps360_bucket].fetch_add(1, std::memory_order_relaxed);
      }
      // Honor an affinity change that landed while it was queued or running
      // here. Safe now, an off-CPU thread's context is saved.
      int home = CpuOf(next);
      auto& links = next->scheduler_links();
      if (home != cpu_index && !x7y_stolen &&  // XPS360 7y home
          !links.terminate_pending.load(std::memory_order_relaxed)) {
        {
          Xps360PairGuard lock(this, cpu_index, home);  // XPS360 4d (move)
          links.running = false;
          links.queued = true;
          links.cpu = home;
          LinkReadyLocked(cpus_[home], next, TakeHeadRequeue(links));
        }
        Xps360WakeCpu(home);  // XPS360 4d (move wake)
        XELOGD("GuestScheduler: migrated tid={:08X} to CPU {}",
               next->thread_id(), home);
        continue;
      }
      // A suspend landing while the thread ran or was queued takes effect here.
      if (next->suspend_count() > 0 && ParkSuspended(next, cpu_index)) {
        continue;
      }
      cpu.exited_thread = nullptr;
#if XE_PLATFORM_PS5
      const uint64_t xps360_run_t0 = xps360_stats::Ticks();
#endif
      if (x7y_stolen) {  // XPS360 7y pcr
        X7yEnter(next, cpu_index);
        cpu.x7y_running = next;
      }
      SwitchTo(next);
#if XE_PLATFORM_PS5
      if (cpu_index < xps360_stats::kGuestCpus) {
        xps360_stats::Add(xps360_stats::guest_cpu_busy_ticks[cpu_index],
                          xps360_stats::Ticks() - xps360_run_t0);
      }
#endif
      if (cpu.exited_thread) {
        // On the idle fiber with the exited fiber parked on its final yield, so
        // reclaiming never frees a stack still in use.
        XThread* dead = cpu.exited_thread;
        cpu.exited_thread = nullptr;
        dead->ReclaimExited();
      }
      continue;
    }

    // XPS360 7y idle: nothing here - run a fiber stuck behind a busy CPU.
    if (cvars::ps5_7y_steal && X7ySteal(cpu_index)) {
      continue;
    }
    if (!cpu.xps360_idle_t0) {  // XPS360 4d (idle start)
      cpu.xps360_idle_t0 = Clock::host_tick_count_raw();
    }
    // Nothing ready, so sleep until the next re-poll if waiters are blocked (a
    // MarkReady wakes us sooner), otherwise idle until something is runnable.
#if XE_PLATFORM_PS5  // XPS360 4b (idle spin)
    // Nothing to run. Sleeping on the event is a system call here and one in
    // whoever readies the next fiber (it sets the event of a parked CPU), and
    // the fiber then waits for the kernel to wake this thread. Most gaps are
    // far shorter than that round trip, so look at the queue for a moment
    // first. Not parked yet: wakers skip the event, as for a busy CPU. The
    // park below is unchanged and still re-checks under the lock.
    if (const uint32_t xps360_spin_us = cvars::ps5_idle_spin_us) {
      static const uint64_t xps360_ticks_per_us =
          Clock::host_tick_frequency_platform() / 1000000;
      const uint64_t xps360_spin_ticks =
          uint64_t(xps360_spin_us) * xps360_ticks_per_us;
      const uint64_t xps360_t0 = xps360_stats::Ticks();
      uint64_t xps360_spun = 0;
      bool xps360_work = false;
      for (uint32_t xps360_i = 0;; ++xps360_i) {
        if (cpu.ready_summary.load(std::memory_order_relaxed) ||
            cpu.repoll_now.load(std::memory_order_relaxed) ||
            shutting_down_.load(std::memory_order_relaxed)) {
          xps360_work = true;
          break;
        }
        if ((xps360_i & 15) == 15) {
          xps360_spun = xps360_stats::Ticks() - xps360_t0;
          if (xps360_spun >= xps360_spin_ticks) {
            break;
          }
          // The timed re-poll of the parked waiters came due: the top of the
          // loop does it.
          if ((xps360_i & 1023) == 1023 &&
              Clock::QueryHostUptimeMillis() >= cpu.next_timed_repoll_ms) {
            xps360_work = true;
            break;
          }
        }
        __builtin_ia32_pause();
      }
      xps360_p1::Add(xps360_p1::idle_spin_ticks,
                     xps360_stats::Ticks() - xps360_t0);
      X7jSpin(cpu_index, xps360_stats::Ticks() - xps360_t0);  // XPS360 7j spin
      if (xps360_work) {
        xps360_p1::Add(xps360_p1::idle_spin_hits, 1);
        continue;
      }
      xps360_p1::Add(xps360_p1::idle_spin_parks, 1);
    }
#endif
    // Park before re-checking the queues, so a wake that saw parked still
    // false is caught here instead of slept through.
    cpu.parked.store(true);
    bool have_blocked;
    bool have_work;
    {
      Xps360CpuGuard lock(this, cpu_index);  // XPS360 4d (park check)
      have_blocked = cpu.blocked_head != nullptr;
      have_work = cpu.ready_summary != 0 ||
                  cpu.repoll_now.load(std::memory_order_relaxed);
    }
    if (have_work) {
      cpu.parked.store(false);
      continue;
    }
    if (!have_blocked) {
      if (dispatched_any_.load()) {
        // XPS360 4d (park untimed)
        cpu.xps360_parks_untimed.fetch_add(1, std::memory_order_relaxed);
        const uint64_t x7j_p0 = X7jParkBegin();  // XPS360 7j park untimed
        xe::threading::Wait(cpu.ready_event.get(), false);
        X7jParkEnd(cpu_index, x7j_p0);
        cpu.parked.store(false);
        continue;
      }
      // Nothing has ever run, so poll instead of sleeping forever and say so.
      xe::threading::Wait(cpu.ready_event.get(), false,
                          std::chrono::seconds(1));
      cpu.parked.store(false);
      bool warned = false;
      if (!dispatched_any_.load() &&
          never_dispatched_warned_.compare_exchange_strong(warned, true)) {
        XELOGW(
            "GuestScheduler: no guest fiber dispatched after 1s, every guest "
            "thread is unqueued (created suspended and never resumed?)");
      }
      continue;
    }
    now = Clock::QueryHostUptimeMillis();
    uint64_t due = cpu.next_timed_repoll_ms;
    uint64_t sleep_ms = due > now ? due - now : 0;
    // XPS360 4d (park timed)
    cpu.xps360_parks_timed.fetch_add(1, std::memory_order_relaxed);
    cpu.xps360_parks_timed_ms.fetch_add(sleep_ms, std::memory_order_relaxed);
    const uint64_t x7j_p1 = X7jParkBegin();  // XPS360 7j park timed
    xe::threading::Wait(cpu.ready_event.get(), false,
                        std::chrono::milliseconds(sleep_ms));
    X7jParkEnd(cpu_index, x7j_p1);
    cpu.parked.store(false);
    stats_.idle_wakes.fetch_add(1, std::memory_order_relaxed);
  }
  XELOGI("GuestScheduler: CPU {} dispatch loop exited (shutting_down={})",
         cpu_index, shutting_down_.load());
}

void GuestScheduler::EnterBackgroundMode() {
  if (!started_.load() || !background_ticks_) {
    return;
  }
  uint32_t processors = kernel_state_->GetBackgroundProcessors();
  uint64_t now = Clock::host_tick_count_raw();
  bool opened = false;
  Xps360SweepGuard lock(this);  // XPS360 4d (background)
  for (int i = 0; i < kMaxCpus; ++i) {
    if (!(processors & (uint32_t(1) << i))) {
      continue;
    }
    Cpu& cpu = cpus_[i];
    lock.Enter(i);
    if (now < cpu.background_next_tick) {
      continue;
    }
    cpu.background_until_tick = now + background_ticks_;
    cpu.background_next_tick = now + background_period_ticks_;
    opened = true;
    // Bump a runner the window locks out so the band change lands now rather
    // than at its next slice end. Not a slice it ran out, so no decay.
    XThread* running = cpu.current_thread;
    if (!running || !(cpu.ready_summary & kBackgroundReadyMask)) {
      continue;
    }
    uint32_t running_bit = uint32_t(1) << ClampPriority(running->priority());
    if (!(running_bit & kBackgroundReadyMask)) {
      running->scheduler_links().repoll_preempt = true;
      running->thread_state()->context()->preempt_requested = 1;
    }
  }
  if (opened) {
    stats_.background_windows.fetch_add(1, std::memory_order_relaxed);
  }
}

void GuestScheduler::ReportStatsIfDue() {
  if (!cvars::guest_scheduler_stats) {
    return;
  }
  uint64_t now_ms = Clock::QueryHostUptimeMillis();
  if (now_ms - stats_last_report_ms_ < 1000) {
    return;
  }
  stats_last_report_ms_ = now_ms;
  auto take = [](std::atomic<uint64_t>& v) {
    return v.exchange(0, std::memory_order_relaxed);
  };
  uint64_t repolls = take(stats_.repolls);
  uint64_t rereadied = take(stats_.rereadied);
  uint64_t idle_wakes = take(stats_.idle_wakes);
  uint64_t switches = take(stats_.switches);
  uint64_t skipped_yields = take(stats_.skipped_yields);
  uint64_t yield_downs = take(stats_.yield_downs);
  uint64_t starved = take(stats_.starvation_yields);
  uint64_t bg_windows = take(stats_.background_windows);
  uint64_t bg_picks = take(stats_.background_picks);
  uint64_t rw_ticks = take(stats_.ready_wait_ticks);
  uint64_t rw_count = take(stats_.ready_wait_count);
  uint64_t rw_max = take(stats_.ready_wait_max_ticks);
  uint64_t io_calls = take(stats_.io_calls);
  uint64_t io_queue = take(stats_.io_queue_ns);
  uint64_t io_run = take(stats_.io_run_ns);
  uint64_t io_queue_max = take(stats_.io_queue_max_ns);
  uint64_t io_peak = take(stats_.io_peak_inflight);
  double ticks_per_us = ticks_per_us_ > 0.0 ? ticks_per_us_ : 1.0;
  auto to_us = [ticks_per_us](uint64_t ticks) {
    return uint64_t(double(ticks) / ticks_per_us);
  };
  XELOGI(
      "GuestScheduler: repolls {}/s (rereadied {}), idle wakes {}, switches "
      "{}, skipped yields {}, yields down {} (starvation "
      "{}), background {} windows {} picks, ready wait avg "
      "{} us max {} us | io {} calls, queued avg {} us max {} us, ran avg "
      "{} us, pool {} threads peak {} in flight",
      repolls, rereadied, idle_wakes, switches, skipped_yields, yield_downs,
      starved, bg_windows, bg_picks, rw_count ? to_us(rw_ticks / rw_count) : 0,
      to_us(rw_max), io_calls, io_calls ? to_us(io_queue / io_calls) : 0,
      to_us(io_queue_max), io_calls ? to_us(io_run / io_calls) : 0,
      io_pool_size_.load(std::memory_order_relaxed), io_peak);
  // XPS360 4d (stats line)
  uint64_t xps360_gap[8] = {};
  uint64_t xps360_untimed = 0, xps360_timed = 0, xps360_timed_ms = 0;
  for (Cpu& cpu : cpus_) {
    for (int b = 0; b < 8; ++b) {
      xps360_gap[b] += take(cpu.xps360_gap[b]);
    }
    xps360_untimed += take(cpu.xps360_parks_untimed);
    xps360_timed += take(cpu.xps360_parks_timed);
    xps360_timed_ms += take(cpu.xps360_parks_timed_ms);
  }
  XELOGI(
      "XPS360 P1b sched: per-CPU locks {}; signals: CPUs skipped {} walked "
      "{}; wakes of parked CPUs {} (+{} another waker paid); re-poll passes "
      "redone with all locks {}; sleeps: no deadline {}, timed {} (asked avg "
      "{} us); idle gaps <25us {} <50 {} <100 {} <200 {} <400 {} <1ms {} "
      "<4ms {} longer {}",
      xps360_split() ? "on" : "off", take(xps360_sig_skipped_),
      take(xps360_sig_walked_), take(xps360_wakes_),
      take(xps360_wakes_shared_), take(xps360_redos_), xps360_untimed,
      xps360_timed, xps360_timed ? xps360_timed_ms * 1000 / xps360_timed : 0,
      xps360_gap[0], xps360_gap[1], xps360_gap[2], xps360_gap[3],
      xps360_gap[4], xps360_gap[5], xps360_gap[6], xps360_gap[7]);
  X6cReportSecond();  // XPS360 6c second
  X7jReport();  // XPS360 7j second
}

// Names what a fiber is parked on, for the no-progress dump.
static const char* WaitObjectKind(XObject* object) {
  if (!object) {
    return "none";
  }
  switch (object->type()) {
    case XObject::Type::Event:
      return "event";
    case XObject::Type::Semaphore:
      return "semaphore";
    case XObject::Type::Mutant:
      return "mutant";
    case XObject::Type::Thread:
      return "thread";
    case XObject::Type::Timer:
      return "timer";
    default:
      return "other";
  }
}

namespace {
const char* CooperativeWaitKindName(uint8_t kind) {
  switch (static_cast<XThread::CooperativeWaitKind>(kind)) {
    case XThread::CooperativeWaitKind::kSingle:
      return "single";
    case XThread::CooperativeWaitKind::kMultiAny:
      return "multi-any";
    case XThread::CooperativeWaitKind::kMultiAll:
      return "multi-all";
    case XThread::CooperativeWaitKind::kDelay:
      return "delay";
    case XThread::CooperativeWaitKind::kFence:
      return "fence";
    default:
      return "none";
  }
}

// "multi-any[4] handles=F8000030,F8000034,..." - the handles cross-reference
// against the signal ring dumped alongside.
std::string FormatWaitShape(const XThread::SchedulerLinks& links) {
  std::string out = CooperativeWaitKindName(links.wait_kind);
  if (!links.wait_handle_count) {
    return out;
  }
  out += fmt::format("[{}] handles=", links.wait_handle_count);
  uint32_t shown = links.wait_handle_count < 8 ? links.wait_handle_count : 8;
  for (uint32_t i = 0; i < shown; ++i) {
    out += fmt::format("{}{:08X}", i ? "," : "", links.wait_handles[i]);
  }
  if (links.wait_handle_count > shown) {
    out += ",...";
  }
  return out;
}
}  // namespace

static bool xps360_doa4_dump = false;  // XPS360 doa4 (periodic dump)
void GuestScheduler::ReportNoProgress() {
  if (xps360_doa4_dump) {
    XELOGW("XPS360 doa4 thread dump (ps5_doa4_thread_dump_s, not a stall):");
  } else {
  XELOGW(
      "GuestScheduler: no guest frame presented in {} watchdog ticks while the "
      "dispatch threads keep switching. Every fiber below is waiting on "
      "something none of them is producing:",
      no_progress_ticks_);
  }
  // XPS360 doa4: guest back chain (PPC: [r1] = caller frame, LR at frame-8).
  auto xps360_chain = [this](cpu::ppc::PPCContext* c) {
    std::string s;
    if (!xps360_doa4_dump) return s;
    auto* mem = kernel_state_->memory();
    uint32_t fp = uint32_t(c->r[1]);
    for (int k = 0; k < 8; ++k) {
      if (!fp || (fp & 3) || fp >= 0xE0000000u) break;
      uint32_t next = xe::load_and_swap<uint32_t>(mem->TranslateVirtual<uint8_t*>(fp));
      if (!next || (next & 3) || next >= 0xE0000000u || next <= fp) break;
      uint32_t lr = xe::load_and_swap<uint32_t>(mem->TranslateVirtual<uint8_t*>(next - 8));
      s += fmt::format(" {:08X}", lr);
      fp = next;
    }
    return s;
  };
  uint64_t now_ms = Clock::QueryHostUptimeMillis();
  Xps360SweepGuard lock(this);  // XPS360 4d (no-progress dump)
  for (int i = 0; i < kMaxCpus; ++i) {
    Cpu& cpu = cpus_[i];
    lock.Enter(i);
    if (XThread* running = cpu.current_thread) {
      auto* context = running->thread_state()->context();
      auto* kpcr = context->TranslateVirtualGPR<X_KPCR*>(context->r[13]);
      XELOGW(
          "  CPU {} running tid={:08X} '{}' prio={} last_safepoint={:08X} "
          "lr={:08X} irql={} preempt_requested={} ready_summary={:#x}",
          i, running->thread_id(), running->thread_name(),
          ClampPriority(running->priority()),
          uint32_t(context->last_safepoint_pc), uint32_t(context->lr),
          uint32_t(kpcr->current_irql), uint32_t(context->preempt_requested),
          cpu.ready_summary.load());
    } else {
      XELOGW("  CPU {} idle, ready_summary={:#x}", i, cpu.ready_summary.load());
    }
    // Parked fibers are the interesting half: the cycle is whatever they are
    // all waiting for.
    int listed = 0;
    for (XThread* t = cpu.blocked_head;
         t && listed < (xps360_doa4_dump ? 64 : 8);  // XPS360 doa4 (rows)
         t = t->scheduler_links().ready_next, ++listed) {
      auto& links = t->scheduler_links();
      XObject* obj = t->cooperative_wait_object();
      auto* context = t->thread_state()->context();
      int64_t due_in = links.wait_deadline_ms
                           ? int64_t(links.wait_deadline_ms) - int64_t(now_ms)
                           : -1;
      XELOGW(
          "    blocked tid={:08X} '{}' last_safepoint={:08X} lr={:08X} on {} "
          "obj={} wait={} gated={} alertable={} epoch={} deadline_in_ms={}",
          t->thread_id(), t->thread_name(),
          uint32_t(context->last_safepoint_pc), uint32_t(context->lr),
          WaitObjectKind(obj), static_cast<const void*>(obj),
          FormatWaitShape(links), links.wait_gated ? 1 : 0,
          links.wait_alertable ? 1 : 0, links.wait_epoch, due_in);
      if (xps360_doa4_dump) {  // XPS360 doa4 (blocked detail)
        XELOGW("      doa4: obj name '{}' handle {:08X} prio {} chain{}",
               obj ? obj->name() : std::string(), obj ? obj->handle() : 0,
               ClampPriority(t->priority()), xps360_chain(context));
      }
    }
    // Ready-but-not-running fibers matter too: a queue that never drains
    // means the CPU is rotating between the same few spinners.
    for (int prio = 31; prio >= 0; --prio) {
      for (XThread* t = cpu.ready_head[prio]; t;
           t = t->scheduler_links().ready_next) {
        auto* context = t->thread_state()->context();
        XELOGW(
            "    ready   tid={:08X} '{}' last_safepoint={:08X} lr={:08X} "
            "prio={}",
            t->thread_id(), t->thread_name(),
            uint32_t(context->last_safepoint_pc), uint32_t(context->lr), prio);
      }
    }
  }
  // The other half of the picture: what was actually signalled recently. A
  // handle the fibers above wait on that never appears here names the producer
  // that stopped; one that appears repeatedly while a waiter stays parked
  // points at the wake being lost instead of never sent.
  auto signals = XObject::RecentCooperativeSignals(64);
  if (signals.empty()) {
    XELOGW("  recent cooperative signals: none recorded");
    return;
  }
  XELOGW("  last {} cooperative signals (oldest first):", signals.size());
  for (const auto& rec : signals) {
    XELOGW("    #{} handle={:08X} type={} by_tid={:08X} lr={:08X} uptime_ms={}",
           rec.seq, rec.handle, uint32_t(rec.type), rec.signaler_thread,
           rec.signaler_lr, rec.uptime_ms);
  }
}

void GuestScheduler::WatchdogLoop() {
  Profiler::ThreadEnter("GuestScheduler Watchdog");
  // Microseconds, not milliseconds: an integer division to ms floors every
  // sub-millisecond quantum to the same 1 ms tick, so the setting would stop
  // meaning anything below 1000. The host still adds wakeup slack, so a short
  // quantum is a target rather than a guarantee.
  uint64_t period_us = cvars::guest_scheduler_quantum_us;
  if (period_us < kMinWatchdogPeriodUs) {
    period_us = kMinWatchdogPeriodUs;
  }
  while (!shutting_down_.load()) {
    if (period_us >= 1000) {
      // Event wait so Shutdown's Set is observed immediately.
      xe::threading::Wait(watchdog_event_.get(), false,
                          std::chrono::milliseconds(period_us / 1000));
    } else {
      // Wait only takes milliseconds, so a sub-millisecond period sleeps
      // instead. Shutdown latency is then bounded by the period itself.
      xe::threading::PreciseSleep(std::chrono::microseconds(period_us));
    }
    if (shutting_down_.load()) {
      break;
    }
    // XPS360 5j: a stall reported last tick: dump every host thread.
    if (xps360_stall_flag) {
      xps360_stall_flag = false;
      if (xps360_stall_hook) {
        xps360_stall_hook("guest CPUs stopped switching fibers");
      }
    }
    // No-progress detection, outside lock_ (ReportNoProgress takes it).
    // Only meaningful once something has been dispatched, so a title still
    // loading is not reported.
    uint32_t frame = xe::logging::GetFrameNumber();
    // XPS360 ui5 (watch): a paused game presents nothing - no stall.
    if (xps360_pause::paused.load(std::memory_order_relaxed)) {
      frame = last_frame_number_ + 1;
    }
    if (frame != last_frame_number_ || !dispatched_any_.load()) {
      last_frame_number_ = frame;
      no_progress_ticks_ = 0;
      no_progress_reported_ = false;
    } else if (++no_progress_ticks_ >= kNoProgressReportTicks &&
               !no_progress_reported_) {
      no_progress_reported_ = true;
      ReportNoProgress();
      // XPS360 5j: in game (not at boot): dump every host thread.
      if (xps360_stall_hook && frame > 0) {
        xps360_stall_hook("no guest frame presented");
      }
    }

    // XPS360 doa4 (timer: periodic dump, diagnostic, off)
    if (cvars::ps5_doa4_thread_dump_s && dispatched_any_.load()) {
      static uint64_t doa4_next_ms = 0;
      static uint32_t doa4_dumps = 0;
      const uint64_t doa4_now = Clock::QueryHostUptimeMillis();
      const uint64_t doa4_step = uint64_t(cvars::ps5_doa4_thread_dump_s) * 1000;
      if (!doa4_next_ms) {
        doa4_next_ms = doa4_now + doa4_step;
      } else if (doa4_now >= doa4_next_ms && doa4_dumps < 16) {
        doa4_next_ms = doa4_now + doa4_step;
        ++doa4_dumps;
        xps360_doa4_dump = true;
        ReportNoProgress();
        xps360_doa4_dump = false;
      }
    }
    X7yWatch();  // XPS360 7y watch
    uint64_t now = Clock::host_tick_count_raw();
    Xps360SweepGuard lock(this);  // XPS360 4d (watchdog)
    for (int i = 0; i < kMaxCpus; ++i) {
      lock.Enter(i);
      XThread* running = cpus_[i].current_thread;
      if (running && now >= cpus_[i].quantum_deadline_tick) {
        running->thread_state()->context()->preempt_requested = 1;
      }
      // Stall detector: a dispatch count that has not moved for a whole
      // window separates the wedge modes - flag still set means the fiber
      // never reaches a safepoint or declines each one (see irql_defers and
      // lock_defers), flag cleared means it yields but makes no progress.
      uint64_t seq = cpus_[i].switch_seq.load(std::memory_order_relaxed);
      if (!running || seq != stall_last_seq_[i]) {
        stall_last_seq_[i] = seq;
        stall_ticks_[i] = 0;
        stall_reported_[i] = false;
        continue;
      }
      if (++stall_ticks_[i] < kStallReportTicks || stall_reported_[i]) {
        continue;
      }
      stall_reported_[i] = true;
      xps360_stall_flag = true;  // XPS360 5j
      auto* context = running->thread_state()->context();
      auto* kpcr = context->TranslateVirtualGPR<X_KPCR*>(context->r[13]);
      XELOGW(
          "GuestScheduler: CPU {} has not switched fibers in {} watchdog "
          "ticks. Running tid={:08X} '{}' prio={} last_safepoint={:08X} "
          "lr={:08X} irql={} preempt_requested={} irql_defers={} "
          "lock_defers={} ready_summary={:#x}",
          i, stall_ticks_[i], running->thread_id(), running->thread_name(),
          ClampPriority(running->priority()),
          uint32_t(context->last_safepoint_pc), uint32_t(context->lr),
          uint32_t(kpcr->current_irql), uint32_t(context->preempt_requested),
          running->scheduler_links().preempt_defers_irql,
          running->scheduler_links().preempt_defers_lock,
          cpus_[i].ready_summary.load());
    }
  }
}

}  // namespace kernel
}  // namespace xe
