/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 hapt: the DualSense's feel for games and the dashboard.             *
 *                                                                            *
 * HD haptics (ps5_hd_haptics): a game's rumble (XInputSetState, the 360      *
 * pad's heavy left motor and light right motor) is played on the pad's two   *
 * voice-coil actuators through its vibration audio port (port type 10, the   *
 * pad in advanced vibration mode, 48 kHz stereo): a low sine + low-passed    *
 * noise for the heavy motor (45-75 Hz, rising with strength) weighted to the *
 * left actuator, a higher sine (160-240 Hz) for the light motor weighted to  *
 * the right one, faded so level steps don't click. Any failure falls back    *
 * to the plain motors (scePadSetVibration), as before. One port per pad and  *
 * process: the dashboard's ticks (xui360/haptics.cc) play on the same one.   *
 * The approach and the synthesis are XPSemu's haptics_ps5.c, itself adapted  *
 * from ProsperoEden (BlackBearReloaded), GPL-3.0-or-later,                   *
 * headless/pad_haptics.cpp (credited in Settings > About and CREDITS.md).    *
 *                                                                            *
 * Adaptive triggers (ps5_adaptive_triggers, per game                         *
 * ps5_adaptive_triggers_game): the 360 has no trigger feedback, so like      *
 * XPSemu a fixed L2/R2 resistance by kind of game (pedals for racing, a gun  *
 * trigger for shooters, by title id / name), or light / strong for all.      *
 * Off in the Guide, while paused and when leaving the game.                  *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_PAD_FEEL_PS5_H_
#define XENIA_APP_PS5_PAD_FEEL_PS5_H_

#include <cstdint>

namespace xps360::padfeel {

// Trigger modes (ps5_adaptive_triggers / ps5_adaptive_triggers_game).
enum TriggerMode : int {
  kTriggersOff = 0,
  kTriggersAuto = 1,    // by game: pedals, gun trigger or off
  kTriggersLight = 2,   // a light even resistance on L2 and R2
  kTriggersStrong = 3,  // a firm resistance on L2 and R2
  kTriggersPedals = 4,  // R2 gas (light), L2 brake (firm)
  kTriggersGun = 5,     // R2 a gun's trigger (a section that gives way)
  kTriggersCount = 6,
};
const char* TriggerModeName(int mode);

// The watcher thread (Guide / pause / leaving, the triggers). Once per
// process, from the pad driver's Setup. In the dashboard it only clears what
// a game may have left on the pad.
void Start();
// A pad of a player (0-3); handle < 0 = gone.
void NotePad(int player, int32_t user, int32_t handle);
// A game's rumble for a player: HD haptics when on and working, else the
// plain motors. Cheap (atomics) once the player's stream runs.
void Rumble(int player, int32_t user, int32_t handle, uint16_t large,
            uint16_t small);
// The dashboard's short ticks (player 1's pad).
void Tick(float hz, float amp, float tau, float len);
// Every stream closed, pads back in compatible mode (still).
void CloseAll();
// Leaving the process (LoadExec): triggers off, streams closed, nothing
// starts again.
void Leave();
// Settings > Sound > Test: a 4 s pattern (heavy, light, both pulsing) and
// the trigger mode on player 1's pad.
void Test();

// Settings > Sound (the dashboard): the options themselves.
bool* HdHapticsCvar();         // ps5_hd_haptics
int32_t* IntensityCvar();      // ps5_hd_haptics_intensity
int32_t* TriggersCvar();       // ps5_adaptive_triggers
bool* LightBarCvar();          // ps5_pad_light_player (XPS360 nt)

// XPS360 nt: the light bar shows the player in a game (ps5_pad_light_player:
// 1 green, 2 blue, 3 red, 4 yellow; the watcher sets it when a pad takes its
// slot, Leave gives the console's colour back). LightAgain: the player's pad
// came back on - set it again.
void LightAgain(int player);

}  // namespace xps360::padfeel

#endif  // XENIA_APP_PS5_PAD_FEEL_PS5_H_
