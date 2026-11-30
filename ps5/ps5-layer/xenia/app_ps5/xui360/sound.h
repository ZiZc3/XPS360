/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 sound (ui2): a small mixer on its own sceAudioOut port (48 kHz      *
 * stereo, 256-sample grains, 8 voices) and the launcher's sound cues.        *
 * No sounds are built in: a cue plays only when a WAV for it exists          *
 *   /data/xps360/launcher/sounds/<cue>.wav       (the user's own pack, wins) *
 *   /data/xps360/launcher/dash/sounds/<cue>.wav  (later: extracted on the    *
 *                                                 console from the system    *
 *                                                 update, UI\SYSTEM-UPDATE.md)*
 * With no file at all the port is never opened. WAV: PCM 16/24-bit or float, *
 * mono/stereo, any rate (resampled).                                          *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_SOUND_H_
#define XENIA_APP_PS5_XUI360_SOUND_H_

namespace xps360::xui::sound {

// ui4: the Guide / toast cues (in-game overlay) after the launcher's five.
enum class Cue {
  kMove, kSelect, kBack, kPivot, kStart,
  kGuideOpen, kGuideClose, kGuideFocus, kGuideBack, kToast, kCount
};

// Loads the cue files and opens the port if any exists. Any thread, once.
// The launcher loads its five cues; |game_overlay| (ui4, the game process)
// loads the Guide / toast ones instead, and its mixer sleeps while silent.
void Start(bool game_overlay = false);
// Plays a cue (no-op when it has no file). Any thread.
void Play(Cue cue);

}  // namespace xps360::xui::sound

#endif  // XENIA_APP_PS5_XUI360_SOUND_H_
