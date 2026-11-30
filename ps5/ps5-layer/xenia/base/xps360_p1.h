/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * Playbook P1 / upgrade menu S4: zero system calls in the steady state.      *
 * The switches (defined in app_ps5/syscall_stats_ps5.cc, all on by default)  *
 * and the counters of the fixes, for the files that carry them. Kept light:  *
 * base/mutex.h includes this.                                                *
 ******************************************************************************
 */

#ifndef XENIA_BASE_XPS360_P1_H_
#define XENIA_BASE_XPS360_P1_H_

#include <atomic>
#include <cstdint>

// The cvars, declared as DECLARE_bool / DECLARE_uint32 would (cvar.h is too
// heavy for mutex.h).
namespace cvars {
// clock_gettime / gettimeofday answered from the TSC, no system call.
extern bool ps5_tsc_clock;
// Contended locks spin before they sleep in the kernel.
extern bool ps5_mutex_spin;
// A guest CPU's dispatch thread with nothing to run spins this long (in
// microseconds) before it sleeps in the kernel. 0: sleeps at once, as before.
extern uint32_t ps5_idle_spin_us;
// The GPU command thread pauses instead of sched_yield while it waits for
// commands.
extern bool ps5_gpu_idle_spin;
// A wait with a zero timeout (a poll) answers without reading the clock.
extern bool ps5_wait_poll_fast;
// Host uptime from the TSC with one multiply instead of two divisions.
extern bool ps5_fast_uptime;
// The per-call counters of syscall_stats_ps5.cc.
extern bool ps5_syscall_stats;
}  // namespace cvars

namespace xe {
namespace xps360_p1 {

// Guest CPU dispatch threads (kernel/guest_scheduler.cc RunLoop).
inline std::atomic<uint64_t> idle_spin_hits{0};   // work came during the spin
inline std::atomic<uint64_t> idle_spin_parks{0};  // spun out, slept in the kernel
inline std::atomic<uint64_t> idle_spin_ticks{0};  // TSC ticks spent spinning
// (Zero-timeout polls are not counted: ~50,000 a second from six threads on
// one counter would cost more than the poll.)
// GPU command thread: stall-loop passes that paused instead of sched_yield.
inline std::atomic<uint64_t> gpu_idle_pauses{0};

inline void Add(std::atomic<uint64_t>& counter, uint64_t value) {
  counter.fetch_add(value, std::memory_order_relaxed);
}

// About 2.3 us on this CPU (a pause is ~18 ns on Zen 2): one pass of a
// spin-wait that used to be a sched_yield (~4.4 us, a system call).
inline void PauseSlice() {
  for (int i = 0; i < 128; ++i) {
    __builtin_ia32_pause();
  }
}

}  // namespace xps360_p1
}  // namespace xe

#endif  // XENIA_BASE_XPS360_P1_H_
