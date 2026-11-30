/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * 5r. Prepare on add (xps360_prepare.cc).                                     *
 *                                                                            *
 * While the launcher is open, each game whose w3pack is missing or not      *
 * finished gets its native code (way 3) compiled into the pack in the       *
 * background, in the launcher's own process (the game never runs there),   *
 * so the game's very first launch links everything from the pack. One game  *
 * per launcher process: when it is done and another game still waits, the  *
 * launcher restarts itself at an idle moment. Play is allowed any time: it  *
 * stops the pass cleanly (records on disk) and the rest compiles lazily in  *
 * the game as before.                                                        *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XPS360_PREPARE_H_
#define XENIA_APP_PS5_XPS360_PREPARE_H_

#include <cstdint>
#include <string>
#include <vector>

namespace xps360::prepare {

enum class State { kOff, kWaiting, kPreparing, kReady, kFailed };

struct Entry {
  std::string key;       // "games/GTAIV" (what launch.txt names)
  std::string exe_path;  // the boot target: .../default.xex or the play ISO
  uint64_t size = 0;
  int64_t mtime = 0;
};

struct Status {
  State state = State::kOff;
  int percent = 0;  // kPreparing: 0..100
};

// The launcher's game list (any thread, every scan).
void SetGames(const std::vector<Entry>& games);
// The game the launcher has chosen: prepared first.
void SetFocus(const std::string& key);
// For one tile, every frame (UI thread; a short lock).
Status Get(const std::string& exe_path);
// Starts the background pass (once; ps5_prepare_on_add).
void Start();
// Play pressed: stop the pass, records on disk (<= ~1 s), not counted as a
// failed try. Call before the restart.
void Interrupt();
// This process prepared its game and another one still waits.
bool WantsRestart();
// XPS360 bg: the game's caches were cleared: its prepared.txt and
// prepare_try.txt rows go (it is prepared again like a game just added).
void Forget(const std::string& exe_path);

}  // namespace xps360::prepare

#endif  // XENIA_APP_PS5_XPS360_PREPARE_H_
