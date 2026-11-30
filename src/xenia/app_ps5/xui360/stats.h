/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 play statistics (ui3, UI-PLAN.md 7.4): last played and play time   *
 * per game, from the session logs every game run already writes             *
 * (/data/xps360/logs/<game>-<YYYYMMDD-HHMMSS>.log: start = the name, end =  *
 * the file's time). Each log is counted once into launcher/stats.txt        *
 * (sessions-seen.txt), so totals survive the log rotation (newest 20 kept). *
 * Nothing runs in the game process.                                          *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_STATS_H_
#define XENIA_APP_PS5_XUI360_STATS_H_

#include <cstdint>
#include <string>

namespace xps360::xui::stats {

struct Play {
  int sessions = 0;
  int64_t seconds = 0;
  int64_t last = 0;  // epoch of the last session's end, 0 = never
};

// Counts new session logs (any thread, once at start).
void Load();
// By launcher key ("games/GTAIV", "games/Halo3.iso").
Play For(const std::string& game_key);
// ui6: the session log name part of a launcher key (logs/<name>-<time>.log).
std::string LogName(const std::string& key);

}  // namespace xps360::xui::stats

#endif  // XENIA_APP_PS5_XUI360_STATS_H_
