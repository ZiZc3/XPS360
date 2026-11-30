/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 play statistics (ui3). See stats.h.                                  *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/stats.h"

#include <dirent.h>
#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <ctime>
#include <map>
#include <mutex>
#include <set>
#include <sstream>

#include "xenia/app_ps5/xps360_library.h"
#include "xenia/base/logging.h"

namespace xps360::xui::stats {

namespace {

constexpr const char* kLogs = "/data/xps360/logs";
constexpr const char* kStats = "/data/xps360/launcher/stats.txt";
constexpr const char* kSeen = "/data/xps360/launcher/sessions-seen.txt";

std::mutex g_mutex;
std::map<std::string, Play> g_play;  // by session log name

}  // namespace

// The session log's name part for a launcher key, as xps360_main.cc's
// SessionLogName makes it (folder or file name, no extension, odd
// characters as '_').
// ui6: exported (stats.h).
std::string LogName(const std::string& key) {
  std::string base = key.substr(key.find_last_of('/') + 1);
  const std::string lower = launcher::Lower(base);
  if (lower.size() > 4 && (lower.ends_with(".iso") || lower.ends_with(".xex") ||
                           lower.ends_with(".zar"))) {  // XPS360 zar
    base.resize(base.size() - 4);
  }
  std::string name;
  for (char c : base) {
    const bool ok = std::isalnum(static_cast<unsigned char>(c)) || c == ' ' ||
                    c == '-' || c == '_' || c == '(' || c == ')' || c == ',' ||
                    c == '.' || c == '+' || c == '&';
    name += ok ? c : '_';
  }
  return name;
}

void Load() {
  std::lock_guard<std::mutex> lock(g_mutex);
  g_play.clear();
  {
    std::istringstream in(launcher::ReadSmallFile(kStats));
    std::string line;
    while (std::getline(in, line)) {
      const size_t a = line.find('\t');
      if (a == std::string::npos) continue;
      Play p;
      long long sec = 0, last = 0;
      if (std::sscanf(line.c_str() + a + 1, "%d\t%lld\t%lld", &p.sessions, &sec,
                      &last) == 3) {
        p.seconds = sec;
        p.last = last;
        g_play[line.substr(0, a)] = p;
      }
    }
  }
  std::set<std::string> seen;
  {
    std::istringstream in(launcher::ReadSmallFile(kSeen));
    std::string line;
    while (std::getline(in, line)) {
      if (!line.empty()) seen.insert(line);
    }
  }
  int added = 0;
  if (DIR* d = opendir(kLogs)) {
    while (dirent* e = readdir(d)) {
      const std::string f = e->d_name;
      // <name>-YYYYMMDD-HHMMSS.log
      if (f.size() < 21 || !f.ends_with(".log") || seen.count(f)) continue;
      const std::string stamp = f.substr(f.size() - 19, 15);
      std::tm tmv = {};
      if (f[f.size() - 20] != '-' ||
          std::sscanf(stamp.c_str(), "%4d%2d%2d-%2d%2d%2d", &tmv.tm_year,
                      &tmv.tm_mon, &tmv.tm_mday, &tmv.tm_hour, &tmv.tm_min,
                      &tmv.tm_sec) != 6) {
        continue;
      }
      tmv.tm_year -= 1900;
      tmv.tm_mon -= 1;
      tmv.tm_isdst = -1;
      const int64_t start = int64_t(std::mktime(&tmv));
      struct stat st {};
      if (stat((std::string(kLogs) + "/" + f).c_str(), &st) != 0) continue;
      const int64_t end = int64_t(st.st_mtime);
      const int64_t length = std::clamp<int64_t>(end - start, 0, 24 * 3600);
      Play& p = g_play[f.substr(0, f.size() - 20)];
      ++p.sessions;
      p.seconds += length;
      p.last = std::max(p.last, end);
      seen.insert(f);
      ++added;
    }
    closedir(d);
  }
  if (added) {
    std::string text;
    for (const auto& [name, p] : g_play) {
      text += fmt::format("{}\t{}\t{}\t{}\n", name, p.sessions, p.seconds, p.last);
    }
    launcher::WriteSmallFile(kStats, text);
    std::string s;
    for (const std::string& f : seen) s += f + "\n";
    launcher::WriteSmallFile(kSeen, s);
  }
  XELOGI("XPS360 ui stats: {} new session logs counted, {} games known", added,
         g_play.size());
}

Play For(const std::string& game_key) {
  std::lock_guard<std::mutex> lock(g_mutex);
  auto it = g_play.find(LogName(game_key));
  return it == g_play.end() ? Play() : it->second;
}

}  // namespace xps360::xui::stats
