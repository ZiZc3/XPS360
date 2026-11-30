/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * Launcher part 4 (ui1 split of 5m): what the Run thread (xps360_launcher.cc)*
 * needs from a view. Two views: the ImGui row (LauncherView, default) and   *
 * the new 360-style UI (xui360/metro_home.cc, ps5_launcher_v2).              *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XPS360_LAUNCHER_VIEW_H_
#define XENIA_APP_PS5_XPS360_LAUNCHER_VIEW_H_

#include <cstdint>
#include <string>
#include <vector>

#include "xenia/app_ps5/xps360_library.h"

namespace xps360::launcher {

class View {
 public:
  virtual ~View() = default;
  // A (new) game list from any thread; the UI takes it at its next frame.
  // The chosen game stays chosen (by key), else |select_key|.
  virtual void SetGames(std::vector<Game> games, const std::string& select_key,
                        uint32_t generation, const std::string& scan_error) = 0;
  // Title info found by the reader thread (any thread).
  virtual void PostTitleInfo(uint32_t generation, size_t index,
                             uint32_t title_id, std::string name,
                             Image icon) = 0;
  // The choice the Run thread restarts into ("" = none yet; kOldListKey =
  // the old list).
  virtual std::string TakeLaunch() = 0;
  // 5r: ms since the pad was last used, the chosen game's key, and whether
  // the launcher is just browsing (not starting a game).
  virtual int64_t IdleMs() const = 0;
  virtual std::string SelectedKey() = 0;
  virtual bool Browsing() = 0;
  virtual void LaunchFailed(const std::string& why) = 0;
  // live.png (tools/ps5ctl.py live), from the Run thread.
  virtual void WriteLive() = 0;
};

}  // namespace xps360::launcher

#endif  // XENIA_APP_PS5_XPS360_LAUNCHER_VIEW_H_
