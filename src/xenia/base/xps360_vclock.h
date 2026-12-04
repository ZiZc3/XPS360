/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * One master clock (playbook P0). The guest's vblank comes from the TV's     *
 * vblank: the vblank thread blocks in sceVideoOutWaitVblank once a refresh   *
 * and fires the guest vblank when it returns, instead of sleeping to a TSC   *
 * deadline beside a display that ticks at its own 59.94 Hz. Free running,    *
 * the two beat: every ~17 s (60.00 against 59.94) the guest's frame slides   *
 * across the flip, and for a while frames land two in one refresh and none   *
 * in the next.                                                               *
 *                                                                            *
 * The VideoOut handle is the driver's own (the swapchain opens VideoOut      *
 * once per process); app_ps5/vclock_ps5.cc takes it at the link              *
 * (--wrap=sceVideoOutOpen). Until the swapchain exists, or when the display  *
 * can't carry the guest's rate (PAL 50 Hz on a 59.94 Hz TV), Wait returns -1 *
 * and the caller paces by the TSC as before.                                 *
 *                                                                            *
 * Also here: the TSC timeline log. Every interval is two rdtsc reads and a   *
 * few adds, no system call; one log line each every ~5 s.                    *
 *  - guest vblank intervals (mean, standard deviation, min, max), whichever  *
 *    source paced them, so the same line compares before and after;          *
 *  - guest swap frame times (p50, p99, max, frames over 1.5x the target).    *
 ******************************************************************************
 */

#ifndef XENIA_BASE_XPS360_VCLOCK_H_
#define XENIA_BASE_XPS360_VCLOCK_H_

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "xenia/base/clock.h"
#include "xenia/base/logging.h"
#include "xenia/base/xps360_stats.h"

extern "C" int sceVideoOutWaitVblank(int32_t handle);
extern "C" int sceVideoOutGetFlipStatus(int32_t handle, void* status);

namespace xe {
namespace xps360_vclock {

inline uint64_t Ticks() { return __builtin_ia32_rdtsc(); }
inline uint64_t TickFrequency() { return Clock::host_tick_frequency_platform(); }

// The driver's VideoOut handle, -1 until the swapchain opens the display.
inline std::atomic<int32_t> videoout_handle{-1};

// What paces the guest vblank, and the display as the clock measured it
// (written by the vblank thread, read by its own log line).
inline std::atomic<uint32_t> source_display{0};
inline std::atomic<uint64_t> display_period_ticks{0};
inline std::atomic<uint32_t> display_divider{0};
inline std::atomic<uint64_t> display_missed{0};
// 5f: the TSC of the last display vblank the clock thread saw.
inline std::atomic<uint64_t> display_vblank_tick{0};

// Flips handed to VideoOut (the driver's flip thread, through the wrap).
inline std::atomic<uint64_t> flip_count{0};
inline std::atomic<uint64_t> flip_total{0};  // XPS360 xbla: never reset
inline std::atomic<uint64_t> flip_last_tick{0};
inline std::atomic<uint64_t> flip_interval_sum{0};
inline std::atomic<uint64_t> flip_interval_max{0};
inline void NoteFlip() {
  const uint64_t now = Ticks();
  const uint64_t prev = flip_last_tick.exchange(now, std::memory_order_relaxed);
  flip_count.fetch_add(1, std::memory_order_relaxed);
  flip_total.fetch_add(1, std::memory_order_relaxed);
  if (!prev || now <= prev) return;
  const uint64_t dt = now - prev;
  flip_interval_sum.fetch_add(dt, std::memory_order_relaxed);
  if (dt > flip_interval_max.load(std::memory_order_relaxed)) {
    flip_interval_max.store(dt, std::memory_order_relaxed);
  }
}

// XPS360 fgpol: what the display really showed, vblank by vblank, while frame
// generation generates (defined after the governor's state below).
inline void FgMeterVblank(int32_t handle, uint64_t now);

// The display as the guest's vblank clock. Vblank thread only.
class DisplayClock {
 public:
  // Blocks until the display's next vblank.
  //   1: the guest vblank is due now
  //   0: a display vblank passed, no guest vblank due (120 Hz TV, 60 Hz guest)
  //  -1: no display clock (did not block): the caller paces by the TSC
  int Wait(uint32_t guest_hz) {
    if (disabled_ || !guest_hz) return Free();
    const int32_t handle = videoout_handle.load(std::memory_order_acquire);
    if (handle < 0) return Free();
    const uint64_t freq = TickFrequency();
    double scalar = Clock::guest_time_scalar();
    if (!(scalar > 0.0)) scalar = 1.0;
    const uint64_t guest_period = uint64_t(double(freq) / (guest_hz * scalar));
    // Display vblanks per guest vblank. The display carries the guest's rate
    // when a whole number of its periods is within 5% of the guest's (60 on
    // 59.94 or 119.88 Hz); otherwise (50 Hz PAL on 59.94) the TSC paces.
    uint64_t k = 1;
    if (period_) {
      k = (guest_period + period_ / 2) / period_;
      const uint64_t locked = k * period_;
      const uint64_t off =
          locked > guest_period ? locked - guest_period : guest_period - locked;
      if (k < 1 || k > 4 || off > guest_period / 20) return Free();
    }

    const int result = sceVideoOutWaitVblank(handle);
    const uint64_t now = Ticks();
    if (result != 0) {
      if (++errors_ >= 4) {
        disabled_ = true;
        XELOGW("XPS360 vclock: sceVideoOutWaitVblank failed (0x{:08X}); the "
               "guest vblank runs on the TSC",
               uint32_t(result));
      }
      return Free();
    }
    errors_ = 0;
    const uint64_t prev = last_;
    last_ = now;
    display_vblank_tick.store(now, std::memory_order_relaxed);  // 5f
    FgMeterVblank(handle, now);  // fgpol
    if (!source_display.exchange(1, std::memory_order_relaxed)) {
      XELOGI("XPS360 vclock: guest vblank from the display (VideoOut handle {})",
             handle);
    }
    display_divider.store(uint32_t(k), std::memory_order_relaxed);
    const uint64_t dt = prev ? now - prev : 0;
    if (!prev || dt > freq / 4) {
      // The first wait, or the first after a pause (no title): it only finds
      // the phase.
      last_fire_ = now;
      return 1;
    }
    if (dt < freq / 500) {
      // Under 2 ms: the wait did not block. A run of them means it never will.
      if (++fast_ >= 16) {
        disabled_ = true;
        XELOGW("XPS360 vclock: sceVideoOutWaitVblank does not block; the guest "
               "vblank runs on the TSC");
        return Free();
      }
      return 0;
    }
    fast_ = 0;

    if (!period_) {
      // The period: the median of 15 intervals. (The shortest was wrong on the
      // console: one early wait returned mid-period, 8.75 ms, and the lock
      // then failed against 60 Hz.)
      // XPS360 5l vclock: only intervals within 5% of a standard refresh
      // (60/50/120 Hz) count. A busy app start wakes this thread late, and a
      // median of late intervals (Halo 3 launch 2 / run h5i_1: 18.11 ms) fit
      // no standard, so the 60 Hz guest never locked and its vblank stayed on
      // the TSC for the whole run (~25 of 30 frames a second off-cadence).
      // After 600 waits without 15 good ones: the good ones we have (5+), or
      // 60 Hz.
      ++warm_tries_;
      bool standard_like = false;
      for (const uint64_t hz : {60ull, 50ull, 120ull}) {
        const uint64_t standard = freq / hz;
        const uint64_t diff = dt > standard ? dt - standard : standard - dt;
        if (diff < standard / 20) standard_like = true;
      }
      if (standard_like && dt > freq / 250 && dt < freq / 20 &&
          warm_count_ < 15) {
        warm_[warm_count_++] = dt;
      } else if (dt > freq / 250 && dt < freq / 20) {
        ++warm_rejected_;
      }
      if (warm_count_ < 15 && warm_tries_ >= 600) {
        if (warm_count_ < 5) {
          warm_count_ = 0;
          for (uint32_t i = 0; i < 15; ++i) warm_[warm_count_++] = freq / 60;
        } else {
          while (warm_count_ < 15) {
            warm_[warm_count_] = warm_[warm_count_ % 5];
            ++warm_count_;
          }
        }
        XELOGW("XPS360 vclock 5l: display calibration took the fallback ({} "
               "intervals off every standard rate)",
               warm_rejected_);
      }
      if (warm_count_ >= 15) {
        std::sort(warm_, warm_ + 15);
        period_ = warm_[7];
        // 5i: the smoothed period stays within 1% of the nearest standard
        // refresh (60/50/120 Hz) when the median is within 5% of one. The
        // median of a busy launch can be off (GTA IV run 5i_2: 17.13 ms from
        // samples 11..24 ms while the TV runs 16.68).
        nominal_ = period_;
        for (const uint64_t hz : {60ull, 50ull, 120ull}) {
          const uint64_t standard = freq / hz;
          const uint64_t diff =
              period_ > standard ? period_ - standard : standard - period_;
          if (diff < standard / 20) {
            nominal_ = standard;
            period_ = standard;
            break;
          }
        }
        display_period_ticks.store(period_, std::memory_order_relaxed);
        XELOGI("XPS360 vclock: display vblank every {:.4f} ms ({:.3f} Hz), "
               "samples {:.3f}..{:.3f} ms, {} late intervals skipped (5l)",
               double(period_) * 1000.0 / double(freq),
               double(freq) / double(period_),
               double(warm_[0]) * 1000.0 / double(freq),
               double(warm_[14]) * 1000.0 / double(freq), warm_rejected_);
      }
    } else {
      const uint64_t steps = (dt + period_ / 2) / period_;
      if (steps <= 1) {
        // Smoothed, from intervals within 1/32 of it, and kept within 1% of
        // the measured median. XPS360 5i vclock: the old 1/8 window + /16 step
        // walked the period down under load (GTA V user play: 16.70 ->
        // 15.83 ms). Under 15.87 ms the 60 Hz guest no longer fit (off > 1/20)
        // so the guest vblank fell back to the TSC for good with the period
        // frozen, and the 5f cadence (33.4 / 15.83 = 2.11) never locked to x2:
        // every 30 fps frame "off-cadence", some shown 3 vblanks (judder).
        const int64_t error = int64_t(dt) - int64_t(period_);
        if (std::llabs(error) < int64_t(period_ / 32)) {
          uint64_t p = uint64_t(int64_t(period_) + error / 64);
          const uint64_t lo = nominal_ - nominal_ / 100;
          const uint64_t hi = nominal_ + nominal_ / 100;
          period_ = p < lo ? lo : p > hi ? hi : p;
          display_period_ticks.store(period_, std::memory_order_relaxed);
        }
      } else {
        // The thread woke a vblank (or more) late. No catching up: a burst of
        // guest vblanks is worse than one missed.
        display_missed.fetch_add(steps - 1, std::memory_order_relaxed);
      }
    }

    // The divider, by the TSC: fire once at least k periods less a half have
    // passed since the last one. One vblank per k refreshes, in a fixed phase,
    // and a missed refresh neither doubles nor shifts it.
    const uint64_t due = period_ ? k * period_ - period_ / 2
                                 : guest_period - guest_period / 4;
    if (now - last_fire_ < due) return 0;
    last_fire_ = now;
    return 1;
  }

 private:
  int Free() {
    if (source_display.exchange(0, std::memory_order_relaxed)) {
      XELOGI("XPS360 vclock: guest vblank back on the TSC");
    }
    last_ = 0;
    return -1;
  }

  uint64_t last_ = 0;       // the last display vblank
  uint64_t last_fire_ = 0;  // the last guest vblank
  uint64_t period_ = 0;     // display period, TSC ticks (0 while measuring)
  uint64_t nominal_ = 0;    // 5i: the median the period was measured at
  uint64_t warm_[15] = {};
  uint32_t warm_count_ = 0;
  uint32_t warm_tries_ = 0;     // 5l
  uint32_t warm_rejected_ = 0;  // 5l
  uint32_t errors_ = 0;
  uint32_t fast_ = 0;
  bool disabled_ = false;
};

// --- 5f: frame-time governor (master queue 7, upgrade menu S2 + B5) ----------
//
// Goal: the slowest 1% of frames within 1 ms of the game's own target, not a
// high average. Three parts, all TSC arithmetic, no system call:
//  1. Cadence: the game's native rate as whole display vblanks per frame (K),
//     from its swap intervals (the median of the last 16, snapped to a whole
//     number of display periods when within 0.08, "even" when 14 of 16 are
//     within 20% of the median - the cadence detector of XPSemu's frame pacer).
//  2. Even present (B5): every presented image carries the guest frame number
//     (presenter -> swapchain buffer tag). The flip thread (the VideoOut wrap,
//     app_ps5/vclock_ps5.cc) sees which vblank each NEW guest frame will show
//     at. With K >= 2 (a 30 fps game on the 60 Hz TV) a new frame that would
//     show fewer than K vblanks after the previous one waits a vblank first:
//     no 3-1 judder after a late frame, every frame on screen K vblanks (as
//     gta4-ps5's HoldBeforePresent). Never for repeats, never with K = 1: a
//     60 fps game is never held.
//  3. Closed loop: once a second, game frame p50/p99/max against K x period.
//     The loop acts on what the TV shows: when over 1% of new frames stayed
//     longer than K vblanks, the extra (loading) compile threads stop for 10 s
//     (the AOT pacer reads compile_hold; the base threads keep going - holding
//     them starved the AOT pack, run gov5f_2: -3 fps). The game's swap p99 is
//     logged but not used: it carries GPU-thread jitter (~20 ms at a clean
//     59.9 fps in GTA IV) that never reaches the screen.
//     OFF by default (ps5_governor_compile_hold): GTA IV's shown p99 is 2
//     vblanks at 56-59 fps, so the hold stayed on and slowed the AOT pack
//     (runs gov5fb_1-3: 1.4k-17k functions still waiting, 56-59 fps; off:
//     pack done in 3.2 s, 59.9). Finishing AOT is worth more than the hold. Edge's resolution scale is fixed
//     at device creation (texture / render-target caches), so it is not a knob.
//     PS5 clocks vary (SmartShift): the loop reacts to measured time only.
//  One log line a second: "XPS360 governor: ...".
namespace governor {

inline std::atomic<uint32_t> enabled{1};   // ps5_governor (set by the wrap)
inline std::atomic<uint32_t> pace{1};      // ps5_governor_pace
inline std::atomic<uint32_t> cadence{1};   // K: display vblanks per game frame
inline std::atomic<uint32_t> compile_hold{0};  // 1: no extra compile threads
inline std::atomic<uint32_t> hold_enabled{0};  // ps5_governor_compile_hold
// XPS360 6l: smooth start.
//  - near band (ps5_governor_near, in 1/1000 vblank): a steady game a little
//    FASTER than K vblanks (GH2's boot screens: the D3D thread swaps on a 30 ms
//    wait timeout = 30.3 ms = 1.82 vblanks) is paced at K: an even 2-vblank
//    picture instead of a 2,2,2,2,2,1 mix (one frame in ~10 is replaced in the
//    mailbox before it is shown). Only K >= 2, never slower than K.
//  - fast first lock (ps5_governor_fast_lock): the first cadence after the
//    start or a pause comes from 8 intervals and holds 8 frames (~0.27 s at
//    30 fps) instead of 16 + 30 (~1.5 s); changes after it keep 16 + 30.
inline std::atomic<uint32_t> near_band{220};
inline std::atomic<uint32_t> fast_lock{1};

// The guest frame each guest-output mailbox image holds (presenter), and the
// guest frame each swapchain image was presented with (VideoOut buffer index).
inline std::atomic<uint64_t> mailbox_frame[4];
inline std::atomic<uint64_t> buffer_frame[8];

// Shown-frame statistics (flip thread), read and reset by the second tick.
inline std::atomic<uint32_t> shown_hold[8];   // new frames held 1..7 vblanks
inline std::atomic<uint32_t> shown_paced{0};  // new frames held back a vblank
inline std::atomic<uint64_t> paced_total{0};

// XPS360 fgen: 1 while frame generation generates (ui/vulkan/xps360_fgen.inc);
// flips that had to wait 2+ vblanks for a vblank of their own (the pictures
// pile up: the back-off rule reads it).
inline std::atomic<uint32_t> fg_active{0};
inline std::atomic<uint64_t> fg_late{0};
// XPS360 fg120: display vblanks each picture holds while frame generation
// generates: 1 (30 fps on 60 Hz, 60 fps on 120 Hz), 2 (30 fps on 120 Hz: real
// and generated each 2 vblanks, 60 shown). Set before fg_active.
inline std::atomic<uint32_t> fg_hold{1};
// XPS360 fg120b: the game's own frame time (median of its last 6 swaps, from
// Swap below) and the TSC of the last swap. Frame generation picks its band
// (hold 1 / 2) from this, not from the frames that reached the presenter: at
// hold 2 a game back at 60 fps only got every other frame through (the
// pictures waited 2 vblanks each), so the presenter still measured 30.
inline std::atomic<uint64_t> game_frame_ticks{0};
inline std::atomic<uint64_t> game_frame_at{0};
// XPS360 xbla (Guide): 1 while the in-game overlay (Guide, keyboard, toast)
// drives its own 60 Hz repaints (xui360/game_overlay.cc): no cadence pacing
// then - a 30 fps game's pacing held every overlay picture to 30.
inline std::atomic<uint32_t> overlay_drive{0};

struct FlipState {
  uint64_t last_frame = 0;
  uint64_t last_show = 0;  // TSC of the vblank the last new frame showed at
  uint64_t fg_last_show = 0;  // fgen: the vblank the last flip of any kind got
};
inline FlipState flip_state;

// The vblank a flip submitted now shows at: the next one after now.
inline uint64_t NextVblank(uint64_t now, uint64_t period) {
  const uint64_t last = display_vblank_tick.load(std::memory_order_relaxed);
  if (!period || !last || now < last) return now;
  const uint64_t n = (now - last) / period + 1;
  return last + n * period;
}

// The flip thread, before each flip of VideoOut buffer `buffer`: how many
// vblanks to wait before submitting it.
inline uint32_t FlipWaits(int32_t buffer) {
  if (!enabled.load(std::memory_order_relaxed) || buffer < 0 || buffer >= 8) {
    return 0;
  }
  const uint64_t frame = buffer_frame[buffer].load(std::memory_order_relaxed);
  FlipState& f = flip_state;
  // XPS360 fgen: while frame generation generates it owns the pacing: every
  // flip, generated (frame 0) or real, gets a vblank of its own, in order.
  // Two flips in one vblank interval let the display skip the generated one
  // (Halo 4: after minutes the pair drifted into one interval, flips 2 ms /
  // 31 ms apart instead of 16.7 / 16.7 - it no longer felt like 60).
  // XPS360 fg120: at 120 Hz a 30 fps game's pictures get fg_hold = 2
  // vblanks each (the next flip no earlier than 2 vblanks after the last).
  if (fg_active.load(std::memory_order_relaxed)) {
    const uint64_t p = display_period_ticks.load(std::memory_order_relaxed);
    if (p) {
      const uint32_t hold = std::max<uint32_t>(
          1, std::min<uint32_t>(fg_hold.load(std::memory_order_relaxed), 2));
      uint64_t show = NextVblank(Ticks(), p);
      uint32_t waits = 0;
      const uint64_t due = f.fg_last_show + uint64_t(hold - 1) * p;
      if (f.fg_last_show && show < due + p / 2) {
        waits = uint32_t((due - show + p / 2) / p) + 1;
        waits = std::min<uint32_t>(waits, 2 * hold + 1);
        show += uint64_t(waits) * p;
      }
      if (waits >= hold + 1) fg_late.fetch_add(1, std::memory_order_relaxed);
      if (frame && frame != f.last_frame) {
        const uint32_t holds =
            f.last_show && show > f.last_show
                ? uint32_t((show - f.last_show + p / 2) / p)
                : 0;
        if (holds) {
          shown_hold[std::min<uint32_t>(holds, 7)].fetch_add(
              1, std::memory_order_relaxed);
        }
        f.last_frame = frame;
        f.last_show = show;
      }
      f.fg_last_show = show;
      return waits;
    }
  }
  if (!frame || frame == f.last_frame) return 0;  // a repeat
  const uint64_t period = display_period_ticks.load(std::memory_order_relaxed);
  if (overlay_drive.load(std::memory_order_relaxed)) {
    // XPS360 xbla: the overlay paces itself (one repaint a vblank).
    f.last_frame = frame;
    f.last_show = period ? NextVblank(Ticks(), period) : 0;
    return 0;
  }
  if (!period) {
    f.last_frame = frame;
    return 0;
  }
  uint64_t show = NextVblank(Ticks(), period);
  uint32_t holds = f.last_show && show > f.last_show
                       ? uint32_t((show - f.last_show + period / 2) / period)
                       : 0;
  uint32_t waits = 0;
  const uint32_t k = cadence.load(std::memory_order_relaxed);
  if (pace.load(std::memory_order_relaxed) && k >= 2 && holds && holds < k) {
    waits = std::min<uint32_t>(k - holds, 2);
    show += uint64_t(waits) * period;
    holds += waits;
    shown_paced.fetch_add(1, std::memory_order_relaxed);
    paced_total.fetch_add(1, std::memory_order_relaxed);
  }
  if (holds) {
    shown_hold[std::min<uint32_t>(holds, 7)].fetch_add(
        1, std::memory_order_relaxed);
  }
  f.last_frame = frame;
  f.last_show = show;
  return waits;
}

// Game side: every guest swap (the GPU command thread, NoteSwap).
struct SwapState {
  static constexpr uint32_t kBuckets = 1000;  // 0.1 ms, the last = 100 ms+
  uint64_t ring[16] = {};
  uint32_t ring_count = 0;
  uint32_t ring_pos = 0;
  uint32_t candidate = 1;
  uint32_t candidate_frames = 0;
  bool locked_once = false;  // 6l: a cadence >= 2 was used since the reset
  uint32_t swaps_since_reset = 0;  // 6l: for the lock log line
  uint64_t second_start = 0;
  uint64_t gpu_prev = 0;
  uint64_t hold_until = 0;
  uint64_t hold_seconds_total = 0;
  uint32_t count = 0;
  uint64_t max = 0;
  uint32_t histogram[kBuckets + 1] = {};
};
inline SwapState swap_state;

inline uint32_t Percentile(const uint32_t* histogram, uint32_t buckets,
                           uint32_t at) {
  uint32_t seen = 0;
  for (uint32_t i = 0; i <= buckets; ++i) {
    seen += histogram[i];
    if (seen >= at) return i + 1;
  }
  return buckets + 1;
}

inline void Swap(uint64_t now, uint64_t dt, uint32_t guest_hz) {
  if (!enabled.load(std::memory_order_relaxed)) return;
  SwapState& s = swap_state;
  const uint64_t freq = TickFrequency();
  if (!s.second_start) {
    s.second_start = now;
    s.gpu_prev = xps360_stats::cp_exec_ticks.load(std::memory_order_relaxed);
  }
  if (dt && dt < freq / 4) {
    uint64_t bucket = dt * 10000 / freq;
    if (bucket > SwapState::kBuckets) bucket = SwapState::kBuckets;
    ++s.histogram[bucket];
    ++s.count;
    if (dt > s.max) s.max = dt;
    s.ring[s.ring_pos] = dt;
    s.ring_pos = (s.ring_pos + 1) % 16;
    if (s.ring_count < 16) ++s.ring_count;
    ++s.swaps_since_reset;
    if (s.ring_count >= 6) {  // XPS360 fg120b: the game's frame time
      uint64_t six[6];
      for (uint32_t i = 0; i < 6; ++i) six[i] = s.ring[(s.ring_pos + 10 + i) % 16];
      std::sort(six, six + 6);
      game_frame_ticks.store((six[2] + six[3]) / 2, std::memory_order_relaxed);
      game_frame_at.store(now, std::memory_order_relaxed);
    }
  } else if (dt >= freq / 4) {
    // A pause (loading, menu stall): the cadence starts over.
    s.ring_count = 0;
    s.locked_once = false;  // 6l: the next lock is a fast one again
    s.swaps_since_reset = 0;
  }

  // Cadence: median of the last 16 intervals in display periods (6l: of the
  // last 8 for the first lock after the start or a pause).
  uint64_t period = display_period_ticks.load(std::memory_order_relaxed);
  if (!period) period = freq / (guest_hz ? guest_hz : 60);
  uint32_t k = 1;
  const bool fast =
      fast_lock.load(std::memory_order_relaxed) && !s.locked_once;
  const uint32_t need = fast ? 8 : 16;
  bool steady = false;   // 6l: the even test passed (a real decision)
  double r_now = -1.0;   // 6l: the median in display periods
  if (s.ring_count >= need) {
    uint64_t last[16];
    for (uint32_t i = 0; i < need; ++i) {
      last[i] = s.ring[(s.ring_pos + 16 - need + i) % 16];
    }
    uint64_t sorted[16];
    std::copy(last, last + need, sorted);
    std::sort(sorted, sorted + need);
    const uint64_t median = (sorted[need / 2 - 1] + sorted[need / 2]) / 2;
    uint32_t even = 0;
    for (uint32_t i = 0; i < need; ++i) {
      const uint64_t v = last[i];
      if (v * 5 >= median * 4 && v * 5 <= median * 6) ++even;
    }
    const double r = double(median) / double(period);
    r_now = r;
    steady = even >= need - need / 8;
    const double snapped = std::floor(r + 0.5);
    const double near =
        double(near_band.load(std::memory_order_relaxed)) / 1000.0;
    // Not one steady cadence (a 45 fps mix of 1 and 2 vblanks): no pacing.
    if (even >= need - need / 8 && snapped >= 1.0 && snapped <= 4.0 &&
        std::fabs(r - snapped) <= 0.08) {
      k = uint32_t(snapped);
    } else if (even >= need - need / 8 && near > 0.0) {
      // 6l near band: steady and a little faster than a whole K >= 2.
      const double up = std::ceil(r);
      if (up >= 2.0 && up <= 4.0 && up - r <= near) k = uint32_t(up);
    }
  }
  // 6l hold: once locked at K >= 2, an occasional late frame (Halo 3: a
  // 50 ms frame every ~0.8 s, run l6 Halo3: the even test failed, the cadence
  // fell to 1 and every second showed ~28 frames off-cadence) does not drop
  // the lock while the median is still K. Only a steady new cadence (60 fps:
  // at once) or a median away from K changes it.
  const uint32_t cur = cadence.load(std::memory_order_relaxed);
  if (!steady && cur >= 2 && r_now >= double(cur) - 0.3 &&
      r_now <= double(cur) + 0.35) {
    k = cur;
  }
  // A new cadence is used after 30 frames in a row (6l: 8 for the first lock
  // after the start or a pause); back to 1 at once.
  if (k == s.candidate) {
    ++s.candidate_frames;
  } else {
    s.candidate = k;
    s.candidate_frames = 0;
  }
  if (k == 1 || s.candidate_frames >= (fast ? 8u : 30u)) {
    if (k >= 2 && !s.locked_once) {
      s.locked_once = true;
      XELOGI("XPS360 6l: cadence x{} locked after {} swaps ({})", k,
             s.swaps_since_reset, fast ? "fast first lock" : "normal");
    }
    cadence.store(k, std::memory_order_relaxed);
  }

  if (now - s.second_start < freq) return;
  // --- once a second ---------------------------------------------------------
  const double ms = 1000.0 / double(freq);
  const uint32_t kk = cadence.load(std::memory_order_relaxed);
  const double target_ms = double(kk) * double(period) * ms;
  const double seconds = double(now - s.second_start) / double(freq);
  const uint64_t gpu = xps360_stats::cp_exec_ticks.load(std::memory_order_relaxed);
  const double gpu_busy = double(gpu - s.gpu_prev) * ms / (seconds * 1000.0);
  s.gpu_prev = gpu;
  double p50 = 0, p99 = 0;
  if (s.count) {
    p50 = 0.1 * Percentile(s.histogram, SwapState::kBuckets, (s.count + 1) / 2);
    p99 = 0.1 * Percentile(s.histogram, SwapState::kBuckets,
                           s.count - s.count / 100);
  }
  // Shown frames (flip thread): how many vblanks each new frame stayed.
  uint32_t holds[8];
  uint32_t shown = 0;
  for (uint32_t i = 0; i < 8; ++i) {
    holds[i] = shown_hold[i].exchange(0, std::memory_order_relaxed);
    shown += holds[i];
  }
  const uint32_t paced = shown_paced.exchange(0, std::memory_order_relaxed);
  uint32_t shown_p99 = 0, shown_max = 0, off_cadence = 0;
  if (shown) {
    const uint32_t at = shown - shown / 100;
    uint32_t seen = 0;
    for (uint32_t i = 1; i < 8; ++i) {
      seen += holds[i];
      if (!shown_p99 && seen >= at) shown_p99 = i;
      if (holds[i]) shown_max = i;
      if (i != kk) off_cadence += holds[i];
    }
  }
  // Closed loop: shown p99 over the cadence -> extra compile threads hold 10 s.
  const bool over = shown >= 5 && shown_p99 > kk;
  if (over) s.hold_until = now + 10 * freq;
  const bool hold =
      hold_enabled.load(std::memory_order_relaxed) && now < s.hold_until;
  if (hold) ++s.hold_seconds_total;
  compile_hold.store(hold ? 1 : 0, std::memory_order_relaxed);
  XELOGI(
      "XPS360 governor: target {:.2f} ms (x{}) | game n={} p50 {:.1f} p99 "
      "{:.1f} max {:.1f} ms | shown n={} p99 {} max {} vblanks, off-cadence "
      "{}, held back {} (total {}) | GPU thread {:.0f}% | compile hold {} ({} "
      "s total)",
      target_ms, kk, s.count, p50, p99, double(s.max) * ms, shown, shown_p99,
      shown_max, off_cadence, paced,
      paced_total.load(std::memory_order_relaxed), gpu_busy * 100.0,
      hold ? "ON" : "off", s.hold_seconds_total);
  s.second_start = now;
  s.count = 0;
  s.max = 0;
  for (uint32_t& b : s.histogram) b = 0;
}

}  // namespace governor

// XPS360 fgpol: the display meter. At every display vblank (vblank thread) the
// flip count VideoOut processed tells whether this vblank showed a new picture
// or the same one again; the buffer on screen tells generated (guest frame 0)
// from real. Only while frame generation generates. Every 10 s one line:
// pictures held 1 / 2 / 3+ vblanks (an even 60 = all 1), two real or two
// generated pictures in a row, real-to-real spacing (2 = even 30 content).
struct FgMeter {
  uint64_t last_count = 0;
  uint64_t window = 0;
  bool have = false;
  bool last_gen = false;
  bool logged_words = false;
  uint32_t run = 0;       // vblanks the current picture has been on screen
  uint32_t since_real = 0;
  uint32_t vblanks = 0, pictures = 0, gen = 0, real = 0, rr = 0, gg = 0;
  uint32_t unseen = 0, unknown = 0;
  uint32_t hold[4] = {};
  uint32_t real_gap[5] = {};
};
inline FgMeter fg_meter;

inline void FgMeterVblank(int32_t handle, uint64_t now) {
  FgMeter& m = fg_meter;
  if (!governor::fg_active.load(std::memory_order_relaxed)) {
    m.have = false;
    return;
  }
  uint64_t st[16] = {};
  if (sceVideoOutGetFlipStatus(handle, st) != 0) return;
  const uint64_t freq = TickFrequency();
  if (!m.logged_words) {
    m.logged_words = true;
    XELOGI("XPS360 fgm: flip status words {:X} {:X} {:X} {:X} {:X} {:X} {:X} "
           "{:X}",
           st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]);
  }
  const uint64_t count = st[0];
  const int32_t cur = reinterpret_cast<const int32_t*>(st)[14];
  if (!m.window) m.window = now;
  if (!m.have) {
    m.have = true;
    m.last_count = count;
    m.run = 1;
    m.since_real = 0;
    return;
  }
  ++m.vblanks;
  const uint64_t dc = count - m.last_count;
  m.last_count = count;
  ++m.since_real;
  if (!dc) {
    ++m.run;
  } else {
    ++m.hold[std::min<uint32_t>(m.run, 3)];
    if (dc > 1) m.unseen += uint32_t(dc - 1);
    m.run = 1;
    ++m.pictures;
    bool g = false;
    if (cur >= 0 && cur < 8) {
      g = governor::buffer_frame[cur].load(std::memory_order_relaxed) == 0;
    } else {
      ++m.unknown;
    }
    if (g) {
      ++m.gen;
      if (m.last_gen) ++m.gg;
    } else {
      ++m.real;
      if (!m.last_gen) ++m.rr;
      ++m.real_gap[std::min<uint32_t>(m.since_real, 4)];
      m.since_real = 0;
    }
    m.last_gen = g;
  }
  if (now - m.window >= 10 * freq) {
    XELOGI("XPS360 fgm: display {} vblanks: {} pictures ({} generated, {} "
           "real), held 1 vblank {} / 2 {} / 3+ {}, two real in a row {}, two "
           "generated in a row {}, real-to-real 1:{} 2:{} 3:{} 4+:{} vblanks, "
           "unseen flips {}, unknown buffer {}",
           m.vblanks, m.pictures, m.gen, m.real, m.hold[1], m.hold[2], m.hold[3],
           m.rr, m.gg, m.real_gap[1], m.real_gap[2], m.real_gap[3],
           m.real_gap[4], m.unseen, m.unknown);
    const uint64_t c = m.last_count;
    const bool lg = m.last_gen;
    const bool lw = m.logged_words;
    const uint32_t run = m.run, sr = m.since_real;
    m = FgMeter();
    m.have = true;
    m.last_count = c;
    m.last_gen = lg;
    m.logged_words = lw;
    m.run = run;
    m.since_real = sr;
    m.window = now;
  }
}

// --- TSC timeline log -------------------------------------------------------

constexpr uint64_t kLogSeconds = 5;

// Guest vblank intervals. Vblank thread only (GraphicsSystem::MarkVblank).
struct VblankLog {
  uint64_t last = 0;
  uint64_t window_start = 0;
  uint64_t count = 0;
  double sum = 0.0;
  double sum_squares = 0.0;
  uint64_t min = UINT64_MAX;
  uint64_t max = 0;
  uint64_t late = 0;  // intervals over 1.5x the guest's period
  uint64_t gaps = 0;  // over 250 ms (a pause): not in the statistics
};
inline VblankLog vblank_log;

inline void NoteGuestVblank(uint32_t guest_hz) {
  VblankLog& v = vblank_log;
  const uint64_t now = Ticks();
  const uint64_t freq = TickFrequency();
  const uint64_t prev = v.last;
  v.last = now;
  if (!v.window_start) v.window_start = now;
  if (prev) {
    const uint64_t dt = now - prev;
    if (dt > freq / 4) {
      ++v.gaps;
    } else {
      ++v.count;
      v.sum += double(dt);
      v.sum_squares += double(dt) * double(dt);
      if (dt < v.min) v.min = dt;
      if (dt > v.max) v.max = dt;
      if (guest_hz && dt > (freq + freq / 2) / guest_hz) ++v.late;
    }
  }
  if (now - v.window_start < kLogSeconds * freq) return;
  const double ms = 1000.0 / double(freq);
  if (v.count) {
    const double mean = v.sum / double(v.count);
    const double variance = v.sum_squares / double(v.count) - mean * mean;
    const double deviation = variance > 0.0 ? std::sqrt(variance) : 0.0;
    const uint64_t period = display_period_ticks.load(std::memory_order_relaxed);
    const uint64_t flips = flip_count.exchange(0, std::memory_order_relaxed);
    const uint64_t flip_sum =
        flip_interval_sum.exchange(0, std::memory_order_relaxed);
    const uint64_t flip_max =
        flip_interval_max.exchange(0, std::memory_order_relaxed);
    XELOGI(
        "XPS360 vclock: vblank src={} guest {} Hz n={} mean {:.4f} ms sd {:.4f} "
        "ms min {:.3f} max {:.3f} late {} gaps {} | display {:.4f} ms x{} "
        "missed {} | flips {} mean {:.3f} max {:.3f} ms",
        source_display.load(std::memory_order_relaxed) ? "display" : "tsc",
        guest_hz, v.count, mean * ms, deviation * ms, double(v.min) * ms,
        double(v.max) * ms, v.late, v.gaps, double(period) * ms,
        display_divider.load(std::memory_order_relaxed),
        display_missed.load(std::memory_order_relaxed), flips,
        flips > 1 ? double(flip_sum) * ms / double(flips - 1) : 0.0,
        double(flip_max) * ms);
  }
  v.window_start = now;
  v.count = v.late = v.gaps = 0;
  v.sum = v.sum_squares = 0.0;
  v.min = UINT64_MAX;
  v.max = 0;
}

// Guest swap frame times. The thread that executes PM4_XE_SWAP only.
struct SwapLog {
  static constexpr uint32_t kBuckets = 1000;  // 0.1 ms each, the last = 100 ms+
  uint64_t last = 0;
  uint64_t window_start = 0;
  uint64_t first = 0;
  uint64_t max = 0;
  uint64_t late_total = 0;
  uint64_t frames_total = 0;
  uint32_t count = 0;
  uint32_t histogram[kBuckets + 1] = {};
};
inline SwapLog swap_log;

inline void NoteSwap(uint32_t guest_hz) {
  SwapLog& s = swap_log;
  const uint64_t now = Ticks();
  const uint64_t freq = TickFrequency();
  const uint64_t prev = s.last;
  s.last = now;
  if (!s.window_start) s.window_start = s.first = now;
  if (prev) {
    const uint64_t dt = now - prev;
    uint64_t bucket = dt * 10000 / freq;  // dt is far under 2^50 ticks
    if (bucket > SwapLog::kBuckets) bucket = SwapLog::kBuckets;
    ++s.histogram[bucket];
    ++s.count;
    if (dt > s.max) s.max = dt;
    governor::Swap(now, dt, guest_hz);  // 5f
  }
  if (now - s.window_start < kLogSeconds * freq) return;
  if (s.count) {
    // p50 and p99 from the histogram (the bucket's upper edge).
    const uint32_t at50 = (s.count + 1) / 2;
    const uint32_t at99 = s.count - s.count / 100;
    uint32_t seen = 0, p50 = 0, p99 = 0;
    bool have50 = false, have99 = false;
    for (uint32_t i = 0; i <= SwapLog::kBuckets; ++i) {
      seen += s.histogram[i];
      if (!have50 && seen >= at50) {
        p50 = i + 1;
        have50 = true;
      }
      if (!have99 && seen >= at99) {
        p99 = i + 1;
        have99 = true;
        break;
      }
    }
    // The target: the median, as whole guest vblanks (60 fps: 1, 30 fps: 2).
    const double vblank_ms = guest_hz ? 1000.0 / guest_hz : 1000.0 / 60.0;
    double vblanks = std::floor(double(p50) * 0.1 / vblank_ms + 0.5);
    if (vblanks < 1.0) vblanks = 1.0;
    const double target_ms = vblanks * vblank_ms;
    uint32_t late = 0;
    for (uint32_t i = uint32_t(target_ms * 15.0); i <= SwapLog::kBuckets; ++i) {
      late += s.histogram[i];
    }
    s.late_total += late;
    s.frames_total += s.count;
    const double seconds = double(now - s.window_start) / double(freq);
    XELOGI(
        "XPS360 vclock: swaps {} in {:.2f} s ({:.2f} fps) frame p50 {:.1f} p99 "
        "{:.1f} max {:.2f} ms | target {:.2f} ms ({} vblanks) over 1.5x: {} | "
        "since start: {} of {} frames in {:.0f} s",
        s.count, seconds, double(s.count) / seconds, double(p50) * 0.1,
        double(p99) * 0.1, double(s.max) * 1000.0 / double(freq), target_ms,
        uint32_t(vblanks), late, s.late_total, s.frames_total,
        double(now - s.first) / double(freq));
  }
  s.window_start = now;
  s.count = 0;
  s.max = 0;
  for (uint32_t& bucket : s.histogram) bucket = 0;
}

}  // namespace xps360_vclock
}  // namespace xe

#endif  // XENIA_BASE_XPS360_VCLOCK_H_
