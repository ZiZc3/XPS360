/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * The game launcher (xps360_launcher.cc, patch section 5m).                  *
 *                                                                            *
 * Shown at start when /data/xps360/boot.txt is absent and ps5_launcher is    *
 * on. Picking a game writes /data/xps360/launch.txt (one shot) and restarts  *
 * the app (sceSystemServiceLoadExec); the new process reads launch.txt,      *
 * deletes it and boots that game exactly as boot.txt would (per-game toml,   *
 * install discs, everything).                                                *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XPS360_LAUNCHER_H_
#define XENIA_APP_PS5_XPS360_LAUNCHER_H_

#include <cstdint>
#include <string>

namespace xe::ui {
class Window;
class WindowedAppContext;
}  // namespace xe::ui

namespace xps360::launcher {

// The launcher's (or a tool's) one-shot choice: the contents of
// /data/xps360/launch.txt, which is deleted. Empty when there is none.
std::string ConsumeLaunchChoice();

// The way back from a game (RestartToLauncher) left a one-shot marker: the
// launcher shows this once even with boot.txt. Consumes the marker.
bool HomeRequested();

// True when the launcher should show: HomeRequested(), or no boot.txt and
// ps5_launcher on (read settings.toml before asking).
bool Wanted();

// In a game: restart the app into the launcher (a fresh process; nothing of
// the game is left). Called from the 100 ms pad-shortcut loop in
// xps360_main.cc when Options + touchpad are held 1.5 s. Returns only if
// the restart was refused.
void RestartToLauncher();

// XPS360 mcrl: a title-to-title launch (XamLoaderLaunchTitle, e.g.
// Minecraft's disc launcher starting the game package on the disc) runs as a
// fresh process, as a launcher start does: launch.txt names the same boot
// target plus these lines (pkg= mod= flags= data= xbox=), the app restarts
// itself, the new process boots the package's module as the title. Edge's
// in-process relaunch (teardown + second setup) crashed on the PS5.
struct TitleLaunch {
  bool present = false;  // launch.txt was written by a title launch
  std::string package;   // package on the disc (Content\<xuid>\<TID>\...)
  std::string module;    // module to boot in it (launch_module), or empty
  uint32_t flags = 0;    // XamLoaderLaunchTitle flags
  std::string data_hex;  // the launch data (XamLoaderSetLaunchData), hex
  std::string xbox_disc; // original Xbox game left in the drive (XeFu)
};
// What ConsumeLaunchChoice read besides the key (present = false if none).
const TitleLaunch& ConsumedTitleLaunch();
// Writes launch.txt (|target| + |launch|) and restarts the app. Returns only
// when the restart was refused (LoadExec's error).
int RestartIntoTitle(const std::string& target, const TitleLaunch& launch);
// The title itself asked for the dashboard (XamLoaderTerminateTitle /
// ExitToDashboard): back to the launcher (home.once). Returns only if the
// restart was refused.
void RestartToLauncherFromTitle(const char* why);
// Content\<xuid>\<TITLEID>\<type>\<file> -> TITLEID, 0 if not that form.
uint32_t TitleIdFromPackagePath(const std::string& package);

// XPS360 8a: resolution scale (draw_resolution_scale_x/y) per game. 1 = 720p,
// 2 = 1440p, 3 = 4K (3840x2160 from 1280x720); 3 is the most offered.
// kResolutionBuiltIn is the default for every game until the launcher's
// Options set another one (2 = 1440p again, user 2026-11-19 late night; was
// 1 for the gc-a build, 2 before that, 3 = 4K first). 1x / 3x stay
// selectable in the launcher.
constexpr int kResolutionMaxScale = 3;
// XPS360 ui6 (user 2026-11-23): 1x ("Default") is the default for every game
// unless the user picks another one per game or as the global default.
constexpr int kResolutionBuiltIn = 1;

// The scale for a game key ("games/GTAIV", "games/Halo3.iso"): the game's own
// launcher choice, else the launcher's default for all games, else
// kResolutionBuiltIn. |source| (optional) says which one it was.
int ResolutionScaleFor(const std::string& key, std::string* source);
// XPS360 xbla: the game package a game folder holds (an Arcade / Games on
// Demand <TitleID>/<ContentType>/<package> layout or a package file in it),
// for the boot target; "" = none (xps360_library.cc).
std::string GamePackageIn(const std::string& dir);

// XPS360 ui2: the real boot intro (the user's own bootanim.xex from the
// 17559 system update, extracted to /data/xps360/system/flash/bootanim.xex)
// when the app is opened with the new launcher on: this process boots it as
// the title (IntroPath()), Cross or the end of the intro restarts the app
// into the launcher (home.once), which fades in. Never before games, never
// after a restart into the launcher, never when the file is missing.
bool IntroWanted();
const char* IntroPath();
void SetIntroRunning();
bool IntroRunning();
// The 100 ms pad loop in a game process: Cross (or the intro's length)
// ends the intro. |buttons| = the pad's X_INPUT buttons.
void IntroPadTick(uint16_t buttons);

// Starts the launcher on the window (the caller then runs the UI loop).
// Never comes back to a game in this process: a choice restarts the app.
void Run(xe::ui::WindowedAppContext& app_context, xe::ui::Window* window);

}  // namespace xps360::launcher

#endif  // XENIA_APP_PS5_XPS360_LAUNCHER_H_
