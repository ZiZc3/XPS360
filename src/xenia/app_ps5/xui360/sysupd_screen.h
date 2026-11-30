/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 System Update screen (sysupd). New launcher only (ps5_launcher_v2), *
 * cvar ps5_system_update (default on). Once, before the dashboard: with the  *
 * internet up and no done-marker, it downloads Microsoft's own               *
 * SystemUpdate_17559_USB.zip (net_download: 8 ranged connections, SHA-256),  *
 * unpacks the 360's sounds, wallpapers, logos and the boot intro on the      *
 * console (sysupd_extract), writes the marker, deletes the zip and restarts  *
 * the app (LoadExec of our own eboot, like a real 360 after an update): the  *
 * boot intro, then the dashboard with the real sounds. 360-style screen:     *
 * title, progress bar, "Downloading... 47%", MB/s, "Installing...",          *
 * "Restarting...". Offline: skipped silently, tried again next start.        *
 * Cross can't cancel; Circle skips it for this session (6 h, same console    *
 * boot). Nothing from Microsoft is in the app.                               *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_SYSUPD_SCREEN_H_
#define XENIA_APP_PS5_XUI360_SYSUPD_SCREEN_H_

#include <cstdint>
#include <functional>

namespace xe::ui {
class Presenter;
}  // namespace xe::ui
namespace xe::hid {
class InputDriver;
}  // namespace xe::hid

namespace xps360::xui {
class Renderer;

namespace sysupd {

// The dashboard's frame thread, before its first frame. Returns at once when
// nothing is to do; else after the update (if the restart fails), a skip,
// or offline / a failure. |keep_awake| runs every frame (the launcher's idle
// restart must not end a download).
void RunIfNeeded(xe::ui::Presenter* presenter, Renderer* renderer,
                 xe::hid::InputDriver* pad, uint32_t width, uint32_t height,
                 const std::function<void()>& keep_awake);

}  // namespace sysupd
}  // namespace xps360::xui

#endif  // XENIA_APP_PS5_XUI360_SYSUPD_SCREEN_H_
