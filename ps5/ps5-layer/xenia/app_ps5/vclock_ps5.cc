/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * One master clock (playbook P0): the title's side of base/xps360_vclock.h.  *
 * The Vulkan driver opens VideoOut once per process and keeps the handle to  *
 * itself, so the two calls are taken at the link (tools/link-title.sh:       *
 * --wrap=sceVideoOutOpen --wrap=sceVideoOutSubmitFlip): the handle for the   *
 * vblank thread's sceVideoOutWaitVblank, and the time of every flip for the  *
 * timeline log. Nothing about the calls changes.                             *
 ******************************************************************************
 */

#include <algorithm>
#include <cstdint>

#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/xps360_vclock.h"

DEFINE_bool(ps5_display_vblank, true,
            "XPS360: the guest vblank comes from the TV's vblank (VideoOut) "
            "instead of a sleeping thread on the TSC. Off: the TSC paces it, as "
            "before (the log line stays, to compare).",
            "XPS360");

// XPS360 5f: frame-time governor (base/xps360_vclock.h, namespace governor).
DEFINE_bool(ps5_governor, true,
            "XPS360 5f: frame-time governor: the game's cadence, shown-frame "
            "statistics, a once-a-second 'XPS360 governor' line, and background "
            "compiles held while the slowest 1% of frames is over target.",
            "XPS360");
DEFINE_bool(ps5_governor_pace, true,
            "XPS360 5f (B5): a 30 fps game's new frame never shows early: it "
            "waits for its vblank so every frame stays the same number of "
            "vblanks on screen (no 3-1 judder). 60 fps games are never held.",
            "XPS360");

DEFINE_bool(ps5_governor_compile_hold, false,
            "XPS360 5f: while over 1% of new frames stay longer than the "
            "game's cadence, the extra (loading) compile threads stop for 10 s. "
            "Off by default: it slowed the AOT pack (GTA IV 56-59 vs 59.9 fps).",
            "XPS360");

// XPS360 6l: smooth start (base/xps360_vclock.h, governor near band + fast
// first lock).
DEFINE_int32(ps5_governor_near, 220,
             "XPS360 6l: a steady game up to this many 1/1000 vblank FASTER "
             "than a whole K >= 2 vblanks (GH2 boot screens: 30.3 ms = 1.82) "
             "is paced at an even K. 0 = off (only within 0.08 of K).",
             "XPS360");
DEFINE_bool(ps5_governor_fast_lock, true,
            "XPS360 6l: the first cadence after the start or a pause locks "
            "from 8 frames (~0.27 s at 30 fps) instead of 16 + 30 (~1.5 s).",
            "XPS360");

// XPS360 120hz (v1.1): 120 Hz output, the XPSemu way. param.json declares
// high-frame-rate output (attribute3 0x80040, tools/sce_sys/param.json), and
// the driver (RADV wsi_common_videoout.c) then asks
// sceVideoOutIsOutputSupported(handle, 15 = high frame rate) once, when it
// opens VideoOut, and takes 119.88 Hz if the answer is > 0 (it measures the
// vblank after and goes back to 59.94 Hz itself if the TV stayed at 60).
// That question comes through us (--wrap, tools/link-title.sh): -1 ("no")
// unless this start wants 120 (xps360_main.cc sets xps360_want_120hz before
// the window opens: an unlocked-FPS game patch, or XPS360 fg120 frame
// generation on). So
// the dashboard and every other game stay at 59.94 Hz. The guest's vblank
// stays at the game's own 60 Hz either way (base/xps360_vclock.h
// DisplayClock: 2 display vblanks per guest vblank at 119.88 Hz).
DEFINE_bool(ps5_120hz_fps_patches, true,
            "XPS360 120hz: 120 Hz output for a game that has an unlocked-FPS "
            "game patch on (a patch named with FPS / frame rate, chosen in "
            "Game Options > Patches) or frame generation on (XPS360 fg120), "
            "when the TV takes it (as XPSemu's 'refresh: 120' and framegen "
            "mods).",
            "XPS360");

extern "C" {

// 1: this start asks for 120 Hz (set by xps360_main.cc before the window).
// 2: as 1, and the game runs unlocked (an FPS patch): no even-cadence hold.
int xps360_want_120hz = 0;
// What the system said about 120 Hz: -2 not asked yet, else its answer.
int xps360_tv_120hz_answer = -2;

int __real_sceVideoOutIsOutputSupported(int handle, unsigned mode,
                                        const void* a, const void* b,
                                        const void* c);
int __wrap_sceVideoOutIsOutputSupported(int handle, unsigned mode,
                                        const void* a, const void* b,
                                        const void* c) {
  constexpr unsigned kModeHighFrameRate = 15u;
  const int real = __real_sceVideoOutIsOutputSupported(handle, mode, a, b, c);
  if (mode != kModeHighFrameRate) return real;
  xps360_tv_120hz_answer = real;
  if (!xps360_want_120hz) {
    XELOGI("XPS360 120hz: TV {} 120 Hz (answer {}); not asked for this start, "
           "output stays at 59.94 Hz",
           real > 0 ? "supports" : "does not report", real);
    // Not 0: the driver would take 0 as "set" and try the mode.
    return -1;
  }
  if (real > 0) {
    XELOGI("XPS360 120hz: TV supports 120 Hz (answer {}): the driver switches "
           "to 119.88 Hz now (it goes back to 59.94 Hz by itself if the TV "
           "keeps refreshing at 60; see the VulkanPresenter mode line)",
           real);
  } else {
    XELOGI("XPS360 120hz: 120 Hz asked, but the TV does not support it "
           "(answer {}): output stays at 59.94 Hz",
           real);
  }
  return real;
}

int __real_sceVideoOutOpen(int32_t user, int32_t bus, int32_t index,
                           const void* parameter);
int __real_sceVideoOutSubmitFlip(int32_t handle, int32_t buffer_index,
                                 uint32_t mode, int64_t argument);

int __wrap_sceVideoOutOpen(int32_t user, int32_t bus, int32_t index,
                           const void* parameter) {
  const int handle = __real_sceVideoOutOpen(user, bus, index, parameter);
  if (handle >= 0 && bus == 0) {
    xe::xps360_vclock::videoout_handle.store(handle, std::memory_order_release);
  }
  return handle;
}

int __wrap_sceVideoOutSubmitFlip(int32_t handle, int32_t buffer_index,
                                 uint32_t mode, int64_t argument) {
  // XPS360 5f: the governor's even present. The driver's flip thread calls
  // this once a present's frame is done; a new guest frame that would show
  // early waits here for its vblank (the screen keeps the previous frame).
  namespace gov = xe::xps360_vclock::governor;
  static bool gov_init = false;
  if (!gov_init) {
    gov_init = true;
    gov::enabled.store(cvars::ps5_governor ? 1 : 0);
    gov::pace.store(cvars::ps5_governor_pace ? 1 : 0);
    gov::hold_enabled.store(cvars::ps5_governor_compile_hold ? 1 : 0);
    gov::near_band.store(uint32_t(
        std::max<int32_t>(0, std::min<int32_t>(cvars::ps5_governor_near, 450))));
    gov::fast_lock.store(cvars::ps5_governor_fast_lock ? 1 : 0);
    if (xps360_want_120hz == 2 && xps360_tv_120hz_answer > 0 &&
        gov::pace.load()) {
      // XPS360 120hz: an unlocked game at 120 Hz is never held to an even
      // cadence (a steady 60 would lock K = 2 vblanks and cap it at 60).
      gov::pace.store(0);
      XELOGI("XPS360 120hz: unlocked-FPS game at 120 Hz: the governor's "
             "even-cadence hold is off for this start");
    }
  }
  for (uint32_t waits = gov::FlipWaits(buffer_index); waits; --waits) {
    if (sceVideoOutWaitVblank(handle) != 0) break;
  }
  const int result =
      __real_sceVideoOutSubmitFlip(handle, buffer_index, mode, argument);
  if (result == 0) {
    // Also the handle, should the display have been opened before the wrap
    // could see it.
    if (xe::xps360_vclock::videoout_handle.load(std::memory_order_relaxed) < 0) {
      xe::xps360_vclock::videoout_handle.store(handle,
                                               std::memory_order_release);
    }
    xe::xps360_vclock::NoteFlip();
  }
  return result;
}

}  // extern "C"
