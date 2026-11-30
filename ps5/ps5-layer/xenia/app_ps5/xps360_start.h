/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * Launcher part 3 (ui1 split of 5m): start / launch. A choice is written to  *
 * /data/xps360/launch.txt (one shot, 5y press time) and the app restarts     *
 * itself with sceSystemServiceLoadExec; the new process boots the game.     *
 * Also the ways back into the launcher (home.once, select.once) and, for    *
 * the new UI, a one-shot fall back to the old list (launcher/v1.once).       *
 * The public part (ConsumeLaunchChoice, HomeRequested, Wanted,              *
 * RestartToLauncher) is declared in xps360_launcher.h.                       *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XPS360_START_H_
#define XENIA_APP_PS5_XPS360_START_H_

#include <string>

#include "xenia/app_ps5/xps360_library.h"

namespace xps360::launcher {

// The launch key a view hands the Run thread for "show the old list" (ui1:
// the new UI's My Games / Recent tiles until U4 has its own).
inline constexpr const char* kOldListKey = "\x01old-list";

// Start: last.txt + launch.txt (key, "t=<press ms>"). False (+ why) when
// launch.txt could not be written. Logs "XPS360 launcher: starting ...".
bool WriteLaunchChoice(const Game& g, std::string& error);

// sceSystemServiceLoadExec of our own eboot (/app0, then /data/homebrew).
// Returns only when both were refused: the last error code.
int LoadExecSelf();

// The prepare pass's (5r) fresh launcher with |selected| still chosen.
void RestartLauncherKeeping(const std::string& selected);

// ui1: restart into the old ImGui launcher once (v1.once + home.once).
void RestartToOldList(const std::string& selected);
// ui1: true once after RestartToOldList (consumes launcher/v1.once).
bool ConsumeOldListOnce();

}  // namespace xps360::launcher

#endif  // XENIA_APP_PS5_XPS360_START_H_
