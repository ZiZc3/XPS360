/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 dt-i: per-game guest clock (the guest vblank rate per title).        *
 *                                                                            *
 * Some games step their simulation on their own vblank callback with a       *
 * variable time delta, so a faster guest vblank gives more frames at the     *
 * right game speed with no guest patch. The list below is keyed by title id  *
 * (every region and title update of the game), with an optional module hash  *
 * for entries that ever need one. Address-based hooks would need the module  *
 * hash gate; none exist in this build (the JIT has no per-address hook).     *
 *                                                                            *
 * The PS5 display runs at 60 Hz. A 120 Hz guest vblank is locked to it: one *
 * guest vblank on each display vblank (the 4a display clock) and one more    *
 * from the TSC half a display period later - two per refresh, no beat        *
 * against the TV. A rate that is not a whole multiple of the display's (80)  *
 * is paced by the TSC deadline path.                                         *
 *                                                                            *
 * Forza Horizon fact (sim every 2nd vblank, variable delta) from the         *
 * pinyon-shift project's reverse engineering (BSD-3-Clause); no code from it *
 * is used here.                                                              *
 ******************************************************************************
 */

#ifndef XENIA_BASE_XPS360_GAMECLOCK_H_
#define XENIA_BASE_XPS360_GAMECLOCK_H_

#include <atomic>
#include <cstdint>
#include <string>

#include "xenia/base/clock.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/threading.h"
#include "xenia/base/xps360_vclock.h"

DECLARE_bool(ps5_game_clock_list);   // gpu/gpu_flags.cc
DECLARE_uint32(ps5_guest_vblank_hz);  // gpu/gpu_flags.cc
DECLARE_bool(use_50Hz_mode);          // gpu/gpu_flags.cc

namespace xe {
namespace xps360_gameclock {

struct Entry {
  uint32_t title_id;
  uint64_t module_hash;  // 0 = any module of the title (every region / TU)
  uint32_t vblank_hz;
  const char* name;
  const char* why;
};

// Add games here. vblank_hz: 120 = twice the normal rate (a 30 fps game that
// steps every 2nd vblank runs 60 fps), 80 = 40 fps.
inline constexpr Entry kList[] = {
    {0x4D5309C9, 0, 120, "Forza Horizon",
     "simulation steps every 2nd guest vblank with a variable delta: 120 Hz "
     "= 60 fps"},
};

// Known module hashes for later address-based work (logged only).
inline constexpr uint64_t kForzaHorizonBaseModule = 0xD48ABF1704CE5C4Aull;

// 0 = the normal rate (50/60 Hz). Set once per launch (Resolve).
inline std::atomic<uint32_t> rate_hz{0};
inline std::atomic<uint32_t> path{0};  // 1 display (+ timer), 2 TSC
inline std::atomic<uint64_t> swaps{0};
inline std::atomic<uint64_t> timer_vblanks{0};

inline uint32_t RateOr(uint32_t normal_hz) {
  const uint32_t r = rate_hz.load(std::memory_order_relaxed);
  return r ? r : normal_hz;
}

// Emulator::CompleteLaunch, after the XEX is loaded, before guest code runs.
inline void Resolve(uint32_t title_id, uint64_t module_hash) {
  uint32_t hz = 0;
  const char* source = "normal rate";
  const char* name = "";
  const uint32_t manual = cvars::ps5_guest_vblank_hz;
  if (manual) {
    if (manual >= 30 && manual <= 240) {
      hz = manual;
      source = "ps5_guest_vblank_hz (manual)";
    } else {
      XELOGW("XPS360 game clock: ps5_guest_vblank_hz = {} ignored (30..240)",
             manual);
    }
  }
  bool listed = false;
  for (const Entry& e : kList) {
    if (e.title_id == title_id &&
        (!e.module_hash || e.module_hash == module_hash)) {
      listed = true;
      name = e.name;
      if (!hz && cvars::ps5_game_clock_list) {
        hz = e.vblank_hz;
        source = e.why;
      } else if (!hz) {
        source = "listed, but ps5_game_clock_list = false";
      }
      break;
    }
  }
  rate_hz.store(hz, std::memory_order_relaxed);
  swaps.store(0, std::memory_order_relaxed);
  timer_vblanks.store(0, std::memory_order_relaxed);
  XELOGI(
      "XPS360 game clock (dt-i): title {:08X} module {:016X}{} -> guest vblank "
      "{} ({}{}{}); list {}",
      title_id, module_hash,
      module_hash == kForzaHorizonBaseModule ? " (Forza Horizon base disc)"
                                             : "",
      hz ? fmt::format("{} Hz", hz) : std::string("normal 50/60 Hz"), source,
      listed ? ", list entry " : "", name,
      cvars::ps5_game_clock_list ? "ON" : "off");
}

// The frame limiter thread with ps5_display_vblank: the display clock, plus
// the extra guest vblanks from the TSC when the rate is a whole multiple
// (2..4) of the display-locked rate. Marks the vblanks itself.
//   1: vblank(s) given  0: display vblank, none due  -1: no display clock
template <typename Mark>
inline int DisplayTick(xps360_vclock::DisplayClock& clock, uint32_t hz,
                       uint32_t base_hz, Mark&& mark) {
  uint32_t m = 1;
  uint32_t wait_hz = hz;
  if (rate_hz.load(std::memory_order_relaxed) && base_hz && hz > base_hz &&
      hz % base_hz == 0 && hz / base_hz <= 4) {
    m = hz / base_hz;
    wait_hz = base_hz;
  }
  const int tick = clock.Wait(wait_hz);
  if (tick < 0) {
    path.store(2, std::memory_order_relaxed);
    return tick;
  }
  if (!tick) return 0;
  path.store(1, std::memory_order_relaxed);
  mark();
  if (m > 1) {
    namespace vc = xps360_vclock;
    const uint64_t freq = vc::TickFrequency();
    uint32_t div = vc::display_divider.load(std::memory_order_relaxed);
    if (!div) div = 1;
    uint64_t period =
        vc::display_period_ticks.load(std::memory_order_relaxed) * div;
    if (!period) period = freq / wait_hz;
    // Phase: the display vblank this wait returned on.
    uint64_t start = vc::display_vblank_tick.load(std::memory_order_relaxed);
    const uint64_t now0 = vc::Ticks();
    if (!start || now0 < start || now0 - start > period / 2) start = now0;
    for (uint32_t i = 1; i < m; ++i) {
      const uint64_t due = start + period * i / m;
      const uint64_t now = vc::Ticks();
      if (now < due) {
        threading::NanoSleep(
            int64_t(double(due - now) * 1000000000.0 / double(freq)));
      }
      timer_vblanks.fetch_add(1, std::memory_order_relaxed);
      mark();
    }
  }
  return 1;
}

// The guest's swap (CommandProcessor::ThrottlePresentation).
inline void NoteSwap() { swaps.fetch_add(1, std::memory_order_relaxed); }

// Every guest vblank (GraphicsSystem::MarkVblank, frame limiter thread).
// One line every 5 s while a game clock is active.
struct Window {
  uint64_t start = 0;
  uint64_t guest_start = 0;
  uint64_t vblanks = 0;
  uint64_t swaps_start = 0;
  uint64_t timer_start = 0;
  uint64_t total_vblanks = 0;
  uint64_t first = 0;
};
inline Window window;

inline void NoteVblank() {
  const uint32_t hz = rate_hz.load(std::memory_order_relaxed);
  if (!hz) return;
  namespace vc = xps360_vclock;
  Window& w = window;
  const uint64_t now = vc::Ticks();
  const uint64_t freq = vc::TickFrequency();
  if (!w.start) {
    w.start = w.first = now;
    w.guest_start = Clock::QueryGuestTickCount();
    w.swaps_start = swaps.load(std::memory_order_relaxed);
    w.timer_start = timer_vblanks.load(std::memory_order_relaxed);
    return;
  }
  ++w.vblanks;
  ++w.total_vblanks;
  if (now - w.start < 5 * freq) return;
  const double wall = double(now - w.start) / double(freq);
  const uint64_t guest_now = Clock::QueryGuestTickCount();
  const double guest =
      double(guest_now - w.guest_start) / double(Clock::guest_tick_frequency());
  const uint64_t s = swaps.load(std::memory_order_relaxed);
  const uint64_t t = timer_vblanks.load(std::memory_order_relaxed);
  const double total_wall = double(now - w.first) / double(freq);
  XELOGI(
      "XPS360 game clock: {} Hz asked | guest vblanks {} in {:.2f} s = {:.1f}/s "
      "(src {}, {} from the timer between display vblanks) | swaps {} = "
      "{:.1f}/s, {:.2f} vblanks per swap | speed: vblanks {:.3f}x, guest clock "
      "{:.3f}x | since start {} vblanks in {:.0f} s = {:.3f}x",
      hz, w.vblanks, wall, double(w.vblanks) / wall,
      path.load(std::memory_order_relaxed) == 1 ? "display" : "tsc",
      t - w.timer_start, s - w.swaps_start, double(s - w.swaps_start) / wall,
      s != w.swaps_start ? double(w.vblanks) / double(s - w.swaps_start) : 0.0,
      double(w.vblanks) / (double(hz) * wall), guest / wall, w.total_vblanks,
      total_wall,
      total_wall > 0.0 ? double(w.total_vblanks) / (double(hz) * total_wall)
                       : 0.0);
  w.start = now;
  w.guest_start = guest_now;
  w.vblanks = 0;
  w.swaps_start = s;
  w.timer_start = t;
}

}  // namespace xps360_gameclock
}  // namespace xe

#endif  // XENIA_BASE_XPS360_GAMECLOCK_H_
