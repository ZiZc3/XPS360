/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 game overlay (ui4, UI-PLAN.md U7): in the GAME process, a 360-style  *
 * Guide (ui5: a touchpad click, as XPSemu's quick menu; the PS button is   *
 * the system's) and the achievement toast, drawn with the renderer on        *
 * top of the game's guest-output image (the presenter's overlay hook, so it  *
 * is in screenshots, live.png and bursts too).                               *
 *   ps5_guide_overlay      (off) the Guide; the game keeps running behind it *
 *                          and gets an idle pad while it is open             *
 *   ps5_guide_pause        (off) also pause the game (ui5: guest CPUs parked,*
 *                          guest clock frozen, no vblanks, audio paused)     *
 *   ps5_achievement_toast  (off) the toast when the game unlocks one         *
 *   ps5_achievement_toast_test (0) a test toast N s after the start          *
 * Closed and without a toast it costs nothing: no thread wakes, no draw,     *
 * one null-pointer load per guest frame, one atomic load per pad poll.       *
 * Unlocks are kept in /data/xps360/launcher/ach/unlocked.txt (launcher).     *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_GAME_OVERLAY_H_
#define XENIA_APP_PS5_XUI360_GAME_OVERLAY_H_

#include <cstdint>
#include <functional>
#include <string>

namespace xe::ui {
class Presenter;
namespace vulkan {
class VulkanDevice;
}
}  // namespace xe::ui

namespace xps360::xui::overlay {

struct Host {
  xe::ui::Presenter* presenter = nullptr;
  xe::ui::vulkan::VulkanDevice* device = nullptr;
  std::function<std::string()> title;
  std::function<uint32_t()> title_id;
  std::function<void()> pause, resume;  // Emulator::Pause / Resume
};

// Once, after the presenter is connected. Installs the achievement hook
// (the unlock list always; the toast with its cvar) and, with a feature on,
// the sleeping overlay thread.
void Start(const Host& host);
// True with ps5_guide_overlay (the old 1.5 s home combo is then the Guide's).
bool GuideEnabled();
// The pad loop's 100 ms tick (xps360_main.cc) with the pad's Xbox buttons.
void PadTick(uint16_t buttons);
// XPS360 uifix1: in the boot intro's process (launcher::IntroRunning() at
// Start) the overlay fades the intro in from black on its first frame; this
// fades it out to black over |seconds| and returns once the screen is black
// (at once when there is no overlay). Called right before the restart.
void IntroFadeOut(double seconds);

}  // namespace xps360::xui::overlay

#endif  // XENIA_APP_PS5_XUI360_GAME_OVERLAY_H_
