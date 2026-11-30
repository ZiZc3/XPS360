/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * Launcher part 3: start / launch (see xps360_start.h). Moved out of         *
 * xps360_launcher.cc unchanged (ui1, U0 split) + the ui1 old-list restart.   *
 ******************************************************************************
 */

#include "xenia/app_ps5/xps360_start.h"

#include <sys/stat.h>
#include <unistd.h>

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>  // XPS360 uifix1
#include <vector>

#include "xenia/app_ps5/pad_feel_ps5.h"  // XPS360 hapt (Leave)
#include "xenia/app_ps5/xps360_launcher.h"  // XPS360 mcrl (TitleLaunch)
#include "xenia/app_ps5/xui360/game_overlay.h"  // XPS360 uifix1 (intro fade)
#include "xenia/app_ps5/xui360/options.h"  // XPS360 go3 (SetSetting)

#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/xps360_timeline.h"  // XPS360 5y

DECLARE_bool(ps5_launcher);
DECLARE_bool(ps5_launcher_v2);
// XPS360 ui2: the real boot intro at app start (needs ps5_launcher_v2 and
// /data/xps360/system/flash/bootanim.xex; see xps360_launcher.h).
DEFINE_bool(ps5_boot_intro, true,
            "XPS360 ui2: with ps5_launcher_v2 on, opening the app plays the "
            "real Xbox 360 boot intro first when the user's extracted "
            "/data/xps360/system/flash/bootanim.xex exists (Cross skips).",
            "XPS360");
// XPS360 go3 (user): the intro plays once by itself - its first play turns
// ps5_boot_intro off and sets this. On again in Settings: stays on.
DEFINE_bool(ps5_boot_intro_seen, false,
            "XPS360 go3: the boot intro has played once (its first play turned "
            "ps5_boot_intro off; turned on again it stays on).",
            "XPS360");
DEFINE_double(ps5_boot_intro_seconds, 10.5,
              "XPS360 ui2: the boot intro ends (to the dashboard) this long "
              "after the game process's pad loop starts; Cross ends it early.",
              "XPS360");

extern "C" int sceSystemServiceLoadExec(const char* path, char* const argv[]);

namespace xps360::launcher {

namespace {
constexpr const char* kOldListFile = "/data/xps360/launcher/v1.once";
bool g_home_requested = false;
constexpr const char* kIntroPath = "/data/xps360/system/flash/bootanim.xex";
bool g_intro_running = false;
TitleLaunch g_title_launch;  // XPS360 mcrl
}  // namespace

bool WriteLaunchChoice(const Game& g, std::string& error) {
  XELOGI("XPS360 launcher: starting {} ({}, title {:08X})", g.key, g.Name(),
         g.title_id);
  WriteSmallFile(std::string(kDir) + "/last.txt", g.key + "\n");
  // XPS360 5y: the press time (wall clock) on line 2, for the game
  // process's startup timeline (Start press -> first picture).
  if (!WriteSmallFile(kLaunchFile,
                      g.key + "\nt=" +
                          std::to_string(xps360::timeline::RealtimeMs()) +
                          "\n")) {
    error = "Could not write " + std::string(kLaunchFile);
    return false;
  }
  return true;
}

int LoadExecSelf() {
  // XPS360 hapt: a game's triggers off and the pad's rumble still before the
  // process goes (the Guide's Quit, restarts, the intro's end).
  xps360::padfeel::Leave();
  int rc = 0;
  for (const std::string path :
       {std::string("/app0/eboot.bin"),
        std::string("/data/homebrew/") + TitleId() + "/eboot.bin"}) {
    rc = sceSystemServiceLoadExec(path.c_str(), nullptr);
    XELOGE("XPS360 launcher: LoadExec {} refused: {:08X}", path, uint32_t(rc));
    xe::FlushLog();
  }
  return rc;
}

void RestartLauncherKeeping(const std::string& selected) {
  WriteSmallFile(std::string(kDir) + "/select.once", selected + "\n");
  WriteSmallFile(kHomeFile, "1\n");
  xe::FlushLog();
  LoadExecSelf();
}

void RestartToOldList(const std::string& selected) {
  XELOGI("XPS360 ui: restarting into the old game list (chosen {})", selected);
  WriteSmallFile(kOldListFile, "1\n");
  RestartLauncherKeeping(selected);
  std::remove(kOldListFile);
}

bool ConsumeOldListOnce() {
  if (access(kOldListFile, F_OK) != 0) return false;
  std::remove(kOldListFile);
  return true;
}

std::string ConsumeLaunchChoice() {
  std::string text = Trim(ReadSmallFile(kLaunchFile));
  if (access(kLaunchFile, F_OK) == 0) std::remove(kLaunchFile);
  const size_t nl = text.find('\n');
  if (nl != std::string::npos) {
    // XPS360 5y: "t=<ms>" = the launcher's Start press (wall clock), "x=" its
    // LoadExec. XPS360 mcrl: one "name=value" per line (a package path or
    // launch data may hold anything but a newline).
    long long press = 0, exec = 0;
    size_t at = nl + 1;
    while (at < text.size()) {
      size_t end = text.find('\n', at);
      if (end == std::string::npos) end = text.size();
      const std::string line = Trim(text.substr(at, end - at));
      at = end + 1;
      const size_t eq = line.find('=');
      if (eq == std::string::npos) continue;
      const std::string name = line.substr(0, eq), value = line.substr(eq + 1);
      if (name == "t") {
        press = std::atoll(value.c_str());
      } else if (name == "x") {
        exec = std::atoll(value.c_str());
      } else if (name == "title") {
        g_title_launch.present = true;
      } else if (name == "pkg") {
        g_title_launch.package = value;
      } else if (name == "mod") {
        g_title_launch.module = value;
      } else if (name == "flags") {
        g_title_launch.flags = uint32_t(std::strtoul(value.c_str(), nullptr, 10));
      } else if (name == "data") {
        g_title_launch.data_hex = value;
      } else if (name == "xbox") {
        g_title_launch.xbox_disc = value;
      }
    }
    if (press > 0) xps360::timeline::SetStartPress(press);
    if (press > 0 && exec > 0) {
      XELOGI("XPS360 5y timeline: the launcher called LoadExec {} ms after the "
             "Start press",
             exec - press);
    }
    text = Trim(text.substr(0, nl));
  }
  return text;
}

const TitleLaunch& ConsumedTitleLaunch() { return g_title_launch; }

int RestartIntoTitle(const std::string& target, const TitleLaunch& launch) {
  std::string text = target + "\nt=" +
                     std::to_string(xps360::timeline::RealtimeMs()) +
                     "\ntitle=1\n";
  if (!launch.package.empty()) text += "pkg=" + launch.package + "\n";
  if (!launch.module.empty()) text += "mod=" + launch.module + "\n";
  text += "flags=" + std::to_string(launch.flags) + "\n";
  if (!launch.data_hex.empty()) text += "data=" + launch.data_hex + "\n";
  if (!launch.xbox_disc.empty()) text += "xbox=" + launch.xbox_disc + "\n";
  if (!WriteSmallFile(kLaunchFile, text)) {
    XELOGE("XPS360 mcrl: could not write {}", kLaunchFile);
    xe::FlushLog();
    return -1;
  }
  XELOGI("XPS360 mcrl: title launch -> the app restarts into {} (package '{}', "
         "module '{}', flags {:X}, {} bytes of launch data)",
         target, launch.package, launch.module, launch.flags,
         launch.data_hex.size() / 2);
  // As RestartToLauncher: the guest's last writes and the log reach the disk.
  usleep(200000);
  xe::FlushLog();
  const int rc = LoadExecSelf();
  std::remove(kLaunchFile);  // refused: no stale one-shot left behind
  return rc;
}

void RestartToLauncherFromTitle(const char* why) {
  XELOGI("XPS360 mcrl: {} - back to the launcher", why);
  WriteSmallFile(kHomeFile, "1\n");
  usleep(200000);
  xe::FlushLog();
  LoadExecSelf();
  std::remove(kHomeFile);
}

uint32_t TitleIdFromPackagePath(const std::string& package) {
  // Content\<16 hex xuid>\<8 hex title>\<8 hex type>\<file>
  std::vector<std::string> parts;
  size_t at = 0;
  while (at <= package.size()) {
    size_t end = package.find_first_of("\\/", at);
    if (end == std::string::npos) end = package.size();
    if (end > at) parts.push_back(package.substr(at, end - at));
    at = end + 1;
  }
  if (parts.size() < 5) return 0;
  const size_t i = parts.size() - 5;
  std::string c = parts[i];
  for (char& ch : c) ch = char(std::tolower(static_cast<unsigned char>(ch)));
  if (c != "content" || parts[i + 2].size() != 8) return 0;
  for (char ch : parts[i + 2]) {
    if (!std::isxdigit(static_cast<unsigned char>(ch))) return 0;
  }
  return uint32_t(std::strtoul(parts[i + 2].c_str(), nullptr, 16));
}

bool HomeRequested() {
  if (access(kHomeFile, F_OK) == 0) {
    std::remove(kHomeFile);
    g_home_requested = true;
  }
  return g_home_requested;
}

bool Wanted() {
  if (g_home_requested) return true;
  if (access((std::string(kRoot) + "/boot.txt").c_str(), F_OK) == 0) {
    return false;
  }
  return cvars::ps5_launcher;
}

bool IntroWanted() {
  if (!cvars::ps5_launcher_v2 || !cvars::ps5_boot_intro || g_home_requested) {
    return false;
  }
  if (access(kIntroPath, F_OK) != 0) {
    XELOGI("XPS360 intro: no {} - straight to the dashboard", kIntroPath);
    return false;
  }
  return true;
}

const char* IntroPath() { return kIntroPath; }
void SetIntroRunning() {
  g_intro_running = true;
  // XPS360 go3 (user): the first play turns the intro off (once); after
  // that the user's own choice in Settings stays.
  if (!cvars::ps5_boot_intro_seen) {
    cvars::ps5_boot_intro_seen = true;
    const bool a = xps360::xui::options::SetSetting("ps5_boot_intro_seen", "true");
    const bool b = xps360::xui::options::SetSetting("ps5_boot_intro", "false");
    XELOGI("XPS360 go3: boot intro played once - ps5_boot_intro off ({} {})", a, b);
  }
}
bool IntroRunning() { return g_intro_running; }

void IntroPadTick(uint16_t buttons) {
  if (!g_intro_running) return;
  static int ticks = 0;
  static bool cross_was = true;  // the press that opened the app
  const bool cross = buttons & 0x1000;  // Cross = A
  ++ticks;
  const bool skip = cross && !cross_was && ticks > 3;
  cross_was = cross;
  // XPS360 uifix1: the end fades to black (0.5 s, starting that much before
  // the intro's length), Cross in 0.35 s; the restart comes once it is black.
  if (skip || ticks >= int(cvars::ps5_boot_intro_seconds * 10.0) - 5) {
    g_intro_running = false;
    XELOGI("XPS360 intro: {} after {:.1f} s - to the dashboard",
           skip ? "Cross" : "ended", ticks / 10.0);
    WriteSmallFile(kHomeFile, "1\n");
    // XPS360 uifix1: the fade + restart on their own thread (the pad loop,
    // the live picture and the remote pad keep running while it fades).
    std::thread([skip] {
      xps360::xui::overlay::IntroFadeOut(skip ? 0.35 : 0.5);
      xe::FlushLog();
      LoadExecSelf();
      std::remove(kHomeFile);
    }).detach();
  }
}

void RestartToLauncher() {
  XELOGI("XPS360 launcher: Options + touchpad held - back to the launcher");
  WriteSmallFile(kHomeFile, "1\n");
  // The guest's last writes reach the disk (its files are written straight
  // through), the log too; the restart ends the process, the system frees
  // everything (memory, GPU) as at any app exit.
  usleep(200000);
  xe::FlushLog();
  LoadExecSelf();
  std::remove(kHomeFile);
}

}  // namespace xps360::launcher
