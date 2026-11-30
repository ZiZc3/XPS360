/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 DualSense feel in the dashboard (ui5, ps5_ui_haptics, launcher v2): *
 * short HD-haptic ticks on the pad's vibration audio port (focus move,       *
 * select, back) and the light bar in Xbox green while the launcher runs.     *
 * The vibration-port approach is XPSemu's haptics_ps5.c, itself adapted from *
 * ProsperoEden (BlackBearReloaded), GPL-3.0-or-later: port type 10, the pad  *
 * in advanced vibration mode, a 48 kHz stereo signal to the two actuators.   *
 * The tick shapes are our own. Stop() puts the pad back (compatible mode,    *
 * light bar reset) before the game starts.                                    *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_HAPTICS_H_
#define XENIA_APP_PS5_XUI360_HAPTICS_H_

namespace xps360::xui::haptics {

enum class Tick { kMove, kSelect, kBack, kPivot };

// The light bar + the haptics port (lazily). Launcher only; no-op with the
// cvar off.
void Start();
void Play(Tick tick);
// Before LoadExec: the pad as the game expects it.
void Stop();

}  // namespace xps360::xui::haptics

#endif  // XENIA_APP_PS5_XUI360_HAPTICS_H_
