/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 dashboard haptics + light bar (ui5). See haptics.h.                 *
 * SPDX-License-Identifier: GPL-3.0-or-later (the vibration-port approach,    *
 * from XPSemu haptics_ps5.c, adapted from ProsperoEden / BlackBearReloaded   *
 * headless/pad_haptics.cpp; credited in Credits).                            *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/haptics.h"
#include "xenia/app_ps5/pad_feel_ps5.h"  // XPS360 hapt

#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>

#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"

DEFINE_bool(ps5_ui_haptics, true,
            "XPS360 ui5: the new launcher's DualSense feel - short HD-haptic "
            "ticks on focus move / select / back and the light bar in Xbox "
            "green (launcher v2 only).",
            "XPS360");
DECLARE_bool(ps5_launcher_v2);

extern "C" {
int scePadSetLightBar(int32_t handle, const void* colour);
int scePadResetLightBar(int32_t handle);
}
int32_t XPS360PadHandle();  // dualsense_input_ps5.cc

// XPS360 hapt: the ticks play on the pad's one vibration port, shared with
// games' HD haptics (app_ps5/pad_feel_ps5.cc owns it).
namespace xps360::xui::haptics {

namespace {
std::mutex g_mutex;
bool g_started = false, g_stopped = false;

bool Enabled() { return cvars::ps5_ui_haptics && cvars::ps5_launcher_v2; }
}  // namespace

void Start() {
  if (!Enabled()) return;
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_started) return;
  g_started = true;
  const int32_t handle = XPS360PadHandle();
  if (handle >= 0) {
    // Xbox green (brand #107C10, lifted so the LED reads green, not dim).
    const uint8_t colour[4] = {0x10, 0xC8, 0x10, 0};
    const int r = scePadSetLightBar(handle, colour);
    XELOGI("XPS360 ui haptics: light bar Xbox green ({})", r);
  }
}

void Play(Tick tick) {
  if (!Enabled()) return;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_started || g_stopped) return;
  }
  // Frequency, amplitude, decay (s), length (s).
  switch (tick) {
    case Tick::kMove:
      xps360::padfeel::Tick(190.0f, 0.30f, 0.010f, 0.030f);
      break;
    case Tick::kPivot:
      xps360::padfeel::Tick(160.0f, 0.40f, 0.016f, 0.045f);
      break;
    case Tick::kSelect:
      xps360::padfeel::Tick(140.0f, 0.85f, 0.022f, 0.070f);
      break;
    default:  // back: lower, duller
      xps360::padfeel::Tick(95.0f, 0.60f, 0.020f, 0.060f);
      break;
  }
}

void Stop() {
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_started || g_stopped) return;
    g_stopped = true;
  }
  // The port closed, the pad in compatible mode (pad_feel_ps5.cc).
  xps360::padfeel::CloseAll();
  const int32_t handle = XPS360PadHandle();
  if (handle >= 0) scePadResetLightBar(handle);
  XELOGI("XPS360 ui haptics: pad back to normal for the game");
}

}  // namespace xps360::xui::haptics
