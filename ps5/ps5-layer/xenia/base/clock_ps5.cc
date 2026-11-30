/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * PS5 host clock. Replaces clock_posix.cc's tick source on the console.      *
 *                                                                            *
 * Console facts (probe v2/v3, 2026-11-13):                                   *
 *  - clock_getres() reports 81 ns for every clock, while clock_gettime()     *
 *    returns nanoseconds. clock_posix.cc turns the resolution into a         *
 *    "frequency" of 1e9/81 = 12.3 MHz and then counts nanoseconds against    *
 *    it: guest time would run 81x too fast.                                  *
 *  - clock_gettime() costs ~880 ns (a system call); sceKernelReadTsc()       *
 *    costs ~11 ns. The TSC runs at exactly sceKernelGetTscFrequency()        *
 *    (1,596,300,182 Hz measured against 300 ms of wall time).                *
 * So ticks = TSC, frequency = what the kernel states. No calibration.        *
 ******************************************************************************
 */

#include "xenia/base/clock.h"

#include <sys/time.h>
#include <x86intrin.h>

#include "xenia/base/assert.h"
#include "xenia/base/xps360_p1.h"

extern "C" uint64_t sceKernelGetTscFrequency(void);

namespace xe {

uint64_t Clock::host_tick_frequency_platform() {
  static const uint64_t frequency = sceKernelGetTscFrequency();
  return frequency;
}

uint64_t Clock::host_tick_count_platform() {
  // rdtsc in place: the same counter sceKernelReadTsc reads, without the call.
  return __rdtsc();
}

#if XE_CLOCK_RAW_AVAILABLE
// The "raw" source is the same TSC here; clock_x64.cc's cpuid route cannot
// find the frequency on AMD and would stop the emulator.
uint64_t Clock::host_tick_frequency_raw() { return host_tick_frequency_platform(); }
uint64_t Clock::host_tick_count_raw() { return __rdtsc(); }
#endif

uint64_t Clock::QueryHostSystemTime() {
  // NT FILETIME: 100 ns units since 1601. Wall time is read rarely, so the
  // system call cost does not matter here.
  constexpr uint64_t seconds_per_day = 3600 * 24;
  constexpr uint64_t seconds_1601_to_1970 = ((369 * 365 + 89) * seconds_per_day);
  timeval now;
  int error = gettimeofday(&now, nullptr);
  assert_zero(error);
  return static_cast<uint64_t>(
      (static_cast<int64_t>(now.tv_sec) + seconds_1601_to_1970) * 10000000ull +
      now.tv_usec * 10);
}

// ticks * units overflows 64 bits after ~3 hours at 1.6 GHz: split the division.
static uint64_t TicksTo(uint64_t ticks, uint64_t units) {
  const uint64_t freq = Clock::host_tick_frequency_platform();
  return (ticks / freq) * units + ((ticks % freq) * units) / freq;
}

// XPS360 4b: the same value with one multiply. TicksTo is two 64-bit
// divisions (~80 cycles on Zen 2), and the guest scheduler asks for the uptime
// at every yield a game makes (~470,000 a second in GTA IV) and around every
// wait. units * 2^64 / frequency is worked out once; the product's high half
// is the answer (never more than one unit under the exact value, never back).
static uint64_t ScaleFor(uint64_t units) {
  return uint64_t((static_cast<unsigned __int128>(units) << 64) /
                  Clock::host_tick_frequency_platform());
}
static inline uint64_t MulHigh(uint64_t ticks, uint64_t scale) {
  return uint64_t((static_cast<unsigned __int128>(ticks) * scale) >> 64);
}

uint64_t Clock::QueryHostUptimeMillis() {
  if (cvars::ps5_fast_uptime) {
    static const uint64_t scale = ScaleFor(1000);
    return MulHigh(__rdtsc(), scale);
  }
  return TicksTo(Clock::host_tick_count_platform(), 1000);
}

uint64_t Clock::QueryHostInterruptTime() {
  // 100 ns units, as KUSER_SHARED InterruptTime on Windows.
  if (cvars::ps5_fast_uptime) {
    static const uint64_t scale = ScaleFor(10000000);
    return MulHigh(__rdtsc(), scale);
  }
  return TicksTo(Clock::host_tick_count_platform(), 10000000);
}

}  // namespace xe

// ---------------------------------------------------------------------------
// XPS360 5y: startup timeline (xps360_timeline.h).
#include <sys/sysctl.h>
#include <sys/user.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "xenia/base/logging.h"
#include "xenia/base/xps360_timeline.h"
#include "third_party/fmt/include/fmt/format.h"

namespace xps360::timeline {
namespace {
int64_t RealtimeNowMs() {
  timespec ts{};
  clock_gettime(CLOCK_REALTIME, &ts);
  return int64_t(ts.tv_sec) * 1000 + ts.tv_nsec / 1000000;
}
// Taken during static init, before main: the baseline of every step.
const uint64_t g_tsc0 = __rdtsc();
const int64_t g_real0 = RealtimeNowMs();
std::atomic<int64_t> g_press_real{0};  // launcher's Start press, 0 = none
struct Step {
  const char* name;
  float ms;
};
constexpr int kMaxSteps = 96;
Step g_steps[kMaxSteps];
std::atomic<int> g_step_count{0};
std::atomic<bool> g_summary_done{false};
}  // namespace

double NowMs() {
  return double(__rdtsc() - g_tsc0) * 1000.0 /
         double(xe::Clock::host_tick_frequency_platform());
}

int64_t RealtimeMs() { return RealtimeNowMs(); }

void SetStartPress(int64_t realtime_ms) {
  g_press_real.store(realtime_ms);
  const int64_t before = g_real0 - realtime_ms;
  XELOGI("XPS360 5y timeline: Start was pressed in the launcher {} ms before "
         "this process's static init (launcher wait + restart + load)",
         before);
}

void Mark(const char* step) {
  const double ms = NowMs();
  const int i = g_step_count.fetch_add(1, std::memory_order_relaxed);
  if (i < kMaxSteps) g_steps[i] = Step{step, float(ms)};
  const int64_t press = g_press_real.load(std::memory_order_relaxed);
  if (press) {
    XELOGI("XPS360 5y timeline: +{:.0f} ms {} (Start press +{:.0f} ms)", ms,
           step, ms + double(g_real0 - press));
  } else {
    XELOGI("XPS360 5y timeline: +{:.0f} ms {}", ms, step);
  }
}

void LogProcessStart() {
  // The kernel's process start (wall time): the ELF load before static init.
  int mib[4] = {CTL_KERN, KERN_PROC, KERN_PROC_PID, int(getpid())};
  kinfo_proc kp{};
  size_t len = sizeof(kp);
  if (sysctl(mib, 4, &kp, &len, nullptr, 0) == 0 && len >= sizeof(kp) - 64) {
    const int64_t start = int64_t(kp.ki_start.tv_sec) * 1000 +
                          kp.ki_start.tv_usec / 1000;
    const int64_t before = g_real0 - start;
    if (before >= 0 && before < 600000) {
      XELOGI("XPS360 5y timeline: kernel process start {} ms before static init "
             "(pid {}, eboot load + dynamic link)",
             before, int(getpid()));
      return;
    }
    XELOGI("XPS360 5y timeline: kernel process start not usable ({} ms, len {})",
           before, len);
    return;
  }
  XELOGI("XPS360 5y timeline: kernel process start unknown (sysctl failed)");
}

void Summary(const char* last_step) {
  if (g_summary_done.exchange(true)) return;
  Mark(last_step);
  const int n = std::min(g_step_count.load(), kMaxSteps);
  std::string s;
  for (int i = 0; i < n; ++i) {
    char buf[160];
    snprintf(buf, sizeof(buf), "%s%.0f %s", i ? " | " : "", g_steps[i].ms,
             g_steps[i].name);
    s += buf;
  }
  const int64_t press = g_press_real.load();
  XELOGI("XPS360 5y timeline summary ({} steps, ms since static init{}): {}", n,
         press ? fmt::format(", Start press was at -{} ms", g_real0 - press)
               : std::string(),
         s);
}

int ThreadTimes(ThreadTime* out, int max) {  // XPS360 dx
  // Per thread if the kernel allows it, else the process's one entry.
  std::vector<uint8_t> buf;
  size_t len = 0;
  for (int flags : {KERN_PROC_PID | KERN_PROC_INC_THREAD, KERN_PROC_PID}) {
    int mib[4] = {CTL_KERN, KERN_PROC, flags, int(getpid())};
    len = 0;
    if (sysctl(mib, 4, nullptr, &len, nullptr, 0) != 0 || !len) {
      len = sizeof(kinfo_proc);  // some kernels don't answer the size query
    }
    buf.assign(len + 16 * sizeof(kinfo_proc), 0);
    len = buf.size();
    if (sysctl(mib, 4, buf.data(), &len, nullptr, 0) == 0 && len) break;
    len = 0;
  }
  if (!len) return -1;
  kinfo_proc k;
  std::memcpy(&k, buf.data(), std::min(len, sizeof(k)));
  // The kernel's own entry size (the SDK header may be older or newer).
  const size_t stride =
      k.ki_structsize > 0 ? size_t(k.ki_structsize) : sizeof(kinfo_proc);
  const size_t take = std::min(stride, sizeof(kinfo_proc));
  int n = 0;
  for (size_t off = 0; off + take <= len && n < max; off += stride) {
    std::memcpy(&k, buf.data() + off, take);
    out[n].tid = int(k.ki_tid);
    out[n].runtime_us = uint64_t(k.ki_runtime);
    std::snprintf(out[n].name, sizeof(out[n].name), "%s", k.ki_tdname);
    ++n;
  }
  return n;
}
}  // namespace xps360::timeline
