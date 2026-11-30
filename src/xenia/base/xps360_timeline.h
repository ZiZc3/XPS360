/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * 5y. Startup timeline: one log line per startup step, in ms since this      *
 * process began (TSC, taken at static init; the kernel's process start time  *
 * and the launcher's Start press are logged against it once). Steps are     *
 * logged once each; nothing here runs per frame after the first picture     *
 * (XPS360_TIMELINE_ONCE is one relaxed load on the hot path).               *
 * Log: "XPS360 5y timeline: +<ms> ms <step>" and, at the first presented    *
 * game frame, "XPS360 5y timeline summary: ...".                             *
 ******************************************************************************
 */
#ifndef XENIA_BASE_XPS360_TIMELINE_H_
#define XENIA_BASE_XPS360_TIMELINE_H_

#include <atomic>
#include <cstdint>

namespace xps360::timeline {
// ms since this process's static init (fractional).
double NowMs();
// Logs the step with the time (and the time since the Start press, if the
// launcher passed one). Thread safe; meant for startup steps only.
void Mark(const char* step);
// The launcher's Start press (CLOCK_REALTIME ms, from launch.txt).
void SetStartPress(int64_t realtime_ms);
// Wall clock in ms (CLOCK_REALTIME), for the launcher's stamp.
int64_t RealtimeMs();
// Logs the process's start (kernel) against the static-init baseline.
void LogProcessStart();
// The first presented game frame: logs the summary of every step so far.
void Summary(const char* last_step);
// XPS360 dx: this process's threads as the scheduler counts them (kinfo_proc
// ki_runtime, us). Fills up to |max|; returns how many, -1 if sysctl failed.
struct ThreadTime {
  int tid;
  uint64_t runtime_us;
  char name[24];
};
int ThreadTimes(ThreadTime* out, int max);
}  // namespace xps360::timeline

#define XPS360_TIMELINE_ONCE(step)                                         \
  do {                                                                     \
    static std::atomic<bool> xps360_tl_done_{false};                       \
    if (!xps360_tl_done_.load(std::memory_order_relaxed) &&                \
        !xps360_tl_done_.exchange(true)) {                                 \
      ::xps360::timeline::Mark(step);                                      \
    }                                                                      \
  } while (0)

#endif  // XENIA_BASE_XPS360_TIMELINE_H_
