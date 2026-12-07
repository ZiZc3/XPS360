/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 options (ui6). See options.h.                                        *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/options.h"

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>  // XPS360 gpatch
#include <filesystem>
#include <map>
#include <mutex>
#include <set>
#include <sstream>

#include "third_party/fmt/include/fmt/format.h"
#include "xenia/app_ps5/xps360_prepare.h"
#include "xenia/app_ps5/xui360/assets/cairo_license.h"  // XPS360 lang
#include "xenia/app_ps5/xui360/assets/dejavu_license.h"
#include "xenia/app_ps5/xui360/i18n.h"  // XPS360 lang
#include "xenia/app_ps5/xui360/stats.h"
#include "xenia/app_ps5/xui360/updater.h"  // XPS360 upd: the version
#include "xenia/base/logging.h"
#include "xenia/base/xps360_gamefix.h"
#include "xenia/patcher/patch_db.h"
#include "xenia/base/cvar.h"

#include <thread>  // XPS360 lsfg

DECLARE_bool(ps5_frame_gen);  // XPS360 fgen (ui/vulkan/xps360_fgen.inc)
DECLARE_bool(ps5_frame_gen_allowed);  // XPS360 fgoff (parked)
DECLARE_int32(ps5_frame_gen_method);  // XPS360 lsfg

namespace xe::ui::vulkan::fgm {
bool LosslessInstalled();  // XPS360 lsfg (ui/vulkan/xps360_fgen_methods.h)
}

namespace xps360::xui::options {

using i18n::TF;  // XPS360 lang

namespace {

constexpr const char* kRoot = "/data/xps360";
constexpr const char* kSettings = "/data/xps360/settings.toml";
constexpr const char* kPins = "/data/xps360/launcher/pins.txt";
constexpr const char* kPatches = "/data/xps360/patches";
constexpr const char* kPrepared = "/data/xps360/launcher/prepared.txt";

std::mutex g_settings_mutex;
std::mutex g_cache_mutex;

std::string Hex8(uint32_t v) { return fmt::format("{:08X}", v); }

bool IsDirPath(const std::string& p) {
  struct stat st {};
  return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::vector<std::string> List(const std::string& dir) {
  std::vector<std::string> out;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) {
      const std::string n = e->d_name;
      if (n != "." && n != "..") out.push_back(n);
    }
    closedir(d);
  }
  std::sort(out.begin(), out.end());
  return out;
}

// Bytes + files under |path| (a file or a folder).
void Measure(const std::string& path, uint64_t& bytes, int& files) {
  struct stat st {};
  if (stat(path.c_str(), &st) != 0) return;
  if (S_ISDIR(st.st_mode)) {
    for (const std::string& n : List(path)) Measure(path + "/" + n, bytes, files);
  } else {
    bytes += uint64_t(st.st_size);
    ++files;
  }
}

// Removes |path| (a file or a whole folder). Counts what went.
void Remove(const std::string& path, uint64_t& bytes, int& files, int& failed) {
  struct stat st {};
  // ui6: stat, not lstat (lstat found nothing on the console; the caches
  // hold no links).
  if (stat(path.c_str(), &st) != 0) return;
  if (S_ISDIR(st.st_mode)) {
    for (const std::string& n : List(path)) {
      Remove(path + "/" + n, bytes, files, failed);
    }
    if (rmdir(path.c_str()) != 0) ++failed;
    return;
  }
  if (std::remove(path.c_str()) == 0) {
    bytes += uint64_t(st.st_size);
    ++files;
  } else {
    ++failed;
  }
}

// XPS360 w3clr: the game's XEX hashes, the folder name of its way-3 packs
// (w3cache/v*/<XEX>). prepared.txt has one only for games the prepare pass
// did; a played game's comes from launcher/identity.txt (key = boot path |
// size | mtime ..., every game type) and its manifests (manifests/<TID>/
// <BUILD>/<XEX>.xman). 2026-11-26: Naruto's pack, written by a launch and
// never prepared, stayed after Clear cache.
std::set<std::string> GameXexKeys(const launcher::Game& g) {
  std::set<std::string> keys;
  auto add = [&](const std::string& k) {
    if (k.size() == 16 && k.find_first_not_of("0123456789ABCDEF") == std::string::npos) {
      keys.insert(k);
    }
  };
  {
    std::istringstream in(launcher::ReadSmallFile(kPrepared));
    std::string line;
    while (std::getline(in, line)) {
      const size_t tab = line.find('\t');
      if (tab == std::string::npos || line.substr(0, tab) != g.exe_path) continue;
      const std::string pack = line.substr(line.find_last_of('\t') + 1);
      const size_t slash = pack.find_last_of('/');
      if (slash == std::string::npos || pack.find("/w3cache/") == std::string::npos) continue;
      const std::string dir = pack.substr(0, slash);
      add(dir.substr(dir.find_last_of('/') + 1));
    }
  }
  if (!g.exe_path.empty()) {
    std::istringstream in(launcher::ReadSmallFile("/data/xps360/launcher/identity.txt"));
    std::string line;
    const std::string prefix = g.exe_path + "|";
    while (std::getline(in, line)) {
      if (line.rfind(prefix, 0) != 0) continue;
      const size_t tab = line.find('\t');
      if (tab == std::string::npos) continue;
      std::istringstream f(line.substr(tab + 1));
      std::string title, xex;
      if (f >> title >> xex) add(xex);
    }
  }
  if (g.title_id) {
    const std::string tdir = fmt::format("{}/manifests/{}", kRoot, Hex8(g.title_id));
    for (const std::string& b : List(tdir)) {
      for (const std::string& n : List(tdir + "/" + b)) {
        if (n.size() == 21 && n.ends_with(".xman")) add(n.substr(0, 16));
      }
    }
  }
  return keys;
}

// What belongs to one game: shader side (manifests + Edge's shader storage
// and pipeline cache files) and CPU side (the way-3 pack folders).
// XPS360 bg: the pack's XEX folder in every w3cache version (v2, v3, ...).
void GamePaths(const launcher::Game& g, std::vector<std::string>& shaders,
               std::vector<std::string>& cpu) {
  // XPS360 w3clr: before the manifests are listed for removal (their names
  // are XEX hashes too).
  const std::set<std::string> xexes = GameXexKeys(g);
  if (g.title_id) {
    const std::string tid = Hex8(g.title_id);
    shaders.push_back(fmt::format("{}/manifests/{}", kRoot, tid));
    for (const char* sub : {"local", "shareable"}) {
      const std::string dir = fmt::format("{}/cache/shaders/{}", kRoot, sub);
      for (const std::string& n : List(dir)) {
        if (n.rfind(tid, 0) == 0) shaders.push_back(dir + "/" + n);
      }
    }
  }
  const std::string w3 = std::string(kRoot) + "/w3cache";
  for (const std::string& v : List(w3)) {
    for (const std::string& xex : xexes) {
      const std::string p = w3 + "/" + v + "/" + xex;
      if (access(p.c_str(), F_OK) == 0) cpu.push_back(p);
    }
  }
}

// XPS360 bg: what a game's first start compiles besides its own files, in
// stores every game shares (keyed by shader / module hash, no per-game
// split): Mesa's compiled shaders, SpeedShader and ubershader binaries, the
// module caches. Not the 360 cache drives (cache0 / cache1 and the files
// games write to cache:, e.g. DOA4's .afs, GTA IV's .img): those are other
// games' installed data, not ours.
std::vector<std::string> SharedFreshPaths() {
  std::vector<std::string> paths;
  for (const char* x : {"cache/mesa", "cache/mesa.coldbak", "cache/ss", "cache/uber",
                        "cache/modules", "cache/modules.coldbak"}) {
    const std::string p = std::string(kRoot) + "/" + x;
    if (access(p.c_str(), F_OK) == 0) paths.push_back(p);
  }
  return paths;
}

bool AnyPreparing(const std::string& exe_path) {
  return prepare::Get(exe_path).state == prepare::State::kPreparing;
}

// The disc of a title the game process saw last (its gamefix log line:
// "XPS360 gamefix: title <TID> module <HASH>"), from the newest session logs
// of this game. 0 = not seen.
// XPS360 gpatch: also its gpatch line (every game logs one), Edge's first
// "Module Hash:" line (older logs), then launcher/module_hashes.txt (the
// prepare pass or a game wrote it) when it has one hash for the title. A
// "not seen" answer is looked up again after 60 s.
uint64_t SeenModuleHash(uint32_t title_id, const std::string& key) {
  static std::mutex m;
  static std::map<std::string, uint64_t> memo;
  static std::map<std::string, time_t> unseen_at;  // XPS360 gpatch
  std::lock_guard<std::mutex> lock(m);
  if (auto it = memo.find(key); it != memo.end()) return it->second;
  if (auto it = unseen_at.find(key);
      it != unseen_at.end() && time(nullptr) - it->second < 60) {
    return 0;
  }
  const std::string base = stats::LogName(key) + "-";
  std::vector<std::string> logs;
  for (const std::string& n : List("/data/xps360/logs")) {
    if (n.rfind(base, 0) == 0 && n.size() == base.size() + 19 &&
        n.ends_with(".log")) {
      logs.push_back(n);
    }
  }
  std::sort(logs.rbegin(), logs.rend());  // newest first (time in the name)
  const std::string needle = "XPS360 gamefix: title " + Hex8(title_id) + " module ";
  uint64_t found = 0;
  for (size_t i = 0; i < logs.size() && i < 3 && !found; ++i) {
    FILE* f = std::fopen(("/data/xps360/logs/" + logs[i]).c_str(), "rb");
    if (!f) continue;
    std::string buf(6u << 20, '\0');  // the line comes at the XEX load
    buf.resize(std::fread(buf.data(), 1, buf.size(), f));
    std::fclose(f);
    size_t at = buf.find(needle);
    if (at != std::string::npos) {
      found = std::strtoull(buf.c_str() + at + needle.size(), nullptr, 16);
    }
    // XPS360 gpatch: the gpatch line, else Edge's first module hash (the
    // game's main XEX is the first module loaded).
    const std::string gp = "XPS360 gpatch: title " + Hex8(title_id) + " module ";
    const std::string mh = "Module Hash: ";
    if (!found && (at = buf.find(gp)) != std::string::npos) {
      found = std::strtoull(buf.c_str() + at + gp.size(), nullptr, 16);
    }
    if (!found && (at = buf.find(mh)) != std::string::npos) {
      found = std::strtoull(buf.c_str() + at + mh.size(), nullptr, 16);
    }
  }
  if (!found) {
    // XPS360 gpatch: "<TID> <HASH>" lines; one hash for the title = its disc.
    const std::string text =
        launcher::ReadSmallFile("/data/xps360/launcher/module_hashes.txt");
    std::set<uint64_t> hashes;
    std::istringstream in(text);
    std::string tid, hash;
    while (in >> tid >> hash) {
      if (tid == Hex8(title_id)) hashes.insert(std::strtoull(hash.c_str(), nullptr, 16));
    }
    if (hashes.size() == 1) found = *hashes.begin();
  }
  if (found) {
    memo[key] = found;
  } else {
    unseen_at[key] = time(nullptr);
  }
  return found;
}

// The local (user) file of the same name, parsed: the patch names it sets.
std::map<std::string, bool> UserPatchNames(const std::string& filename) {
  std::map<std::string, bool> out;
  const std::string text =
      launcher::ReadSmallFile(std::string(kPatches) + "/" + filename);
  if (text.empty()) return out;
  xe::patcher::PatchDB scratch{std::filesystem::path()};
  const auto entry = scratch.ReadPatchFromString(filename, text);
  for (const auto& p : entry.patch_info) out[p.patch_name] = p.is_enabled;
  return out;
}

// Whether built-in fix |e| applies to this game's disc for file |file|.
// (|filename|: the source file's name - PatchFileEntry::filename is only
// filled by GetTitlePatches.)
bool FixApplies(const xe::xps360_gamefix::Entry& e, const std::string& filename,
                uint64_t seen) {
  if (!cvars::ps5_game_fixes || filename != e.patch_file) return false;
  if (!e.module_hash) return true;
  // Not played yet (no session log names its module): shown as the
  // built-in default; the game's patcher still checks the disc's hash.
  return !seen || seen == e.module_hash;
}

}  // namespace

// ------------------------------------------------------------ settings.toml
bool SetSetting(const std::string& name, const std::string& toml_value) {
  return SetSettingIn(kSettings, name, toml_value);
}

// XPS360 fgen: a game's own toml, as xps360_main.cc builds its path.
std::string GameSettingsFile(const launcher::Game& g) {
  std::string path = g.external ? g.key : std::string("/data/xps360/") + g.key;
  const std::string xex = "/default.xex";
  if (path.size() > xex.size() &&
      path.compare(path.size() - xex.size(), xex.size(), xex) == 0) {
    path.resize(path.size() - xex.size());
  } else if (size_t dot = path.find_last_of('.');
             dot != std::string::npos &&
             (path.find_last_of('/') == std::string::npos ||
              dot > path.find_last_of('/'))) {
    path.resize(dot);
  }
  while (!path.empty() && path.back() == '/') path.pop_back();
  return path + ".toml";
}

int SettingIntIn(const std::string& path, const std::string& name, int fallback) {
  std::lock_guard<std::mutex> lock(g_settings_mutex);
  const std::string text = launcher::ReadSmallFile(path);
  int value = fallback;
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    size_t a = line.find_first_not_of(" \t");
    if (a == std::string::npos || line.compare(a, name.size(), name) != 0) continue;
    size_t b = line.find_first_not_of(" \t", a + name.size());
    if (b == std::string::npos || line[b] != '=') continue;
    value = std::atoi(line.c_str() + b + 1);
  }
  return value;
}

bool FrameGenForAllGames() { return cvars::ps5_frame_gen; }
// XPS360 fgoff: frame generation parked (ui/vulkan/xps360_fgen.inc).
bool FrameGenAllowed() { return cvars::ps5_frame_gen_allowed; }
// XPS360 lsfg.
int FrameGenChoiceForAllGames() {
  if (!cvars::ps5_frame_gen) return kFrameGenOff;
  if (cvars::ps5_frame_gen_method == 1) return kFrameGenLossless;
  if (cvars::ps5_frame_gen_method == 2) return kFrameGenFsr3;
  return kFrameGenOff;  // MihawkGen: parked
}
void SetFrameGenForAllGames(int choice) {
  cvars::ps5_frame_gen = choice != kFrameGenOff;
  if (choice == kFrameGenLossless) cvars::ps5_frame_gen_method = 1;
  if (choice == kFrameGenFsr3) cvars::ps5_frame_gen_method = 2;
  const bool on = cvars::ps5_frame_gen;
  const int method = cvars::ps5_frame_gen_method;
  std::thread([on, method] {
    SetSetting("ps5_frame_gen", on ? "true" : "false");
    if (on) SetSetting("ps5_frame_gen_method", std::to_string(method));
  }).detach();
}
int FrameGenGameValue(int choice) {
  return choice == kFrameGenLossless ? 2 : choice == kFrameGenFsr3 ? 3 : 0;
}
int FrameGenChoiceOfGameValue(int value) {
  return value == 2 ? kFrameGenLossless : value == 3 ? kFrameGenFsr3 : kFrameGenOff;
}
bool LosslessDllInstalled() { return xe::ui::vulkan::fgm::LosslessInstalled(); }
const char* FrameGenChoiceName(int choice) {
  return choice == kFrameGenLossless ? "Lossless Scaling"
         : choice == kFrameGenFsr3   ? "AMD FSR 3"
                                     : "Off";
}

bool SetSettingIn(const std::string& settings_path, const std::string& name,
                  const std::string& toml_value) {
  const char* const kSettings = settings_path.c_str();  // XPS360 fgen
  std::lock_guard<std::mutex> lock(g_settings_mutex);
  const std::string text = launcher::ReadSmallFile(kSettings);
  // Split keeping each line's own ending.
  std::vector<std::string> lines;
  for (size_t at = 0; at < text.size();) {
    const size_t nl = text.find('\n', at);
    const size_t end = nl == std::string::npos ? text.size() : nl + 1;
    lines.push_back(text.substr(at, end - at));
    at = end;
  }
  auto key_of = [](const std::string& line) {
    size_t a = line.find_first_not_of(" \t");
    if (a == std::string::npos || line[a] == '#' || line[a] == '[') return std::string();
    size_t b = a;
    while (b < line.size() && line[b] != '=' && line[b] != ' ' && line[b] != '\t') ++b;
    const size_t eq = line.find_first_not_of(" \t", b);
    if (eq == std::string::npos || line[eq] != '=') return std::string();
    return line.substr(a, b - a);
  };
  int last = -1;
  for (size_t i = 0; i < lines.size(); ++i) {
    if (key_of(lines[i]) == name) last = int(i);
  }
  const bool crlf = text.find("\r\n") != std::string::npos;
  const std::string nl = crlf ? "\r\n" : "\n";
  std::string out;
  if (last >= 0) {
    std::string& l = lines[last];
    std::string ending;
    if (l.ends_with("\r\n")) ending = "\r\n";
    else if (l.ends_with("\n")) ending = "\n";
    const std::string indent = l.substr(0, l.find_first_not_of(" \t"));
    l = indent + name + " = " + toml_value + ending;
    for (const std::string& s : lines) out += s;
  } else {
    out = text;
    if (!out.empty() && out.back() != '\n') out += nl;
    out += name + " = " + toml_value + nl;
  }
  if (out == text) return true;
  const bool ok = launcher::WriteSmallFile(kSettings, out);
  XELOGI("XPS360 ui6: {} {} = {} ({})", settings_path, name, toml_value,
         ok ? (last >= 0 ? "line changed" : "line added") : "WRITE FAILED");
  return ok;
}

// ------------------------------------------------------------ pins
std::vector<std::string> LoadPins() {
  std::vector<std::string> out;
  std::istringstream in(launcher::ReadSmallFile(kPins));
  std::string line;
  while (std::getline(in, line)) {
    line = launcher::Trim(line);
    if (!line.empty() && line[0] != '#' &&
        std::find(out.begin(), out.end(), line) == out.end()) {
      out.push_back(line);
    }
  }
  return out;
}

bool SavePins(const std::vector<std::string>& keys) {
  std::string text;
  for (const std::string& k : keys) text += k + "\n";
  mkdir(launcher::kDir, 0777);
  return launcher::WriteSmallFile(kPins, text);
}

// ------------------------------------------------------------ patches
std::vector<GameFix> BuiltinFixes(uint32_t title_id, const std::string& key) {
  std::vector<GameFix> out;
  uint64_t seen = 0;
  bool seen_read = false;
  for (const auto& e : xe::xps360_gamefix::kList) {
    if (e.title_id != title_id) continue;
    if (!seen_read) {
      seen = SeenModuleHash(title_id, key);
      seen_read = true;
    }
    GameFix f;
    f.name = e.name;
    f.module_hash = e.module_hash;
    f.seen_hash = seen;
    f.disc = !e.module_hash ? 1 : !seen ? 0 : seen == e.module_hash ? 1 : -1;
    for (const char* p : e.patches) {
      if (!p) break;
      f.what.push_back(TF("patch: {}", p));
    }
    for (const auto& c : e.cvars) {
      if (!c.name) break;
      f.what.push_back(std::string(c.name) + " = " + c.value);
    }
    out.push_back(std::move(f));
  }
  return out;
}

namespace {
// XPS360 gpatch: the game's choices (ps5_game_patches in its own toml).
std::string GamePatchChoices(const launcher::Game& g) {
  const std::string path = GameSettingsFile(g);
  const std::string text = launcher::ReadSmallFile(path);
  if (text.find("ps5_game_patches") == std::string::npos) return std::string();
  try {
    const toml::table t = toml::parse(text);
    if (auto v = t["ps5_game_patches"].value<std::string>()) return *v;
    return std::string();
  } catch (...) {
    XELOGW("XPS360 gpatch: {} does not parse; patch choices read from its line",
           path);
  }
  // The last line naming the key, between its quotes (names have no quotes).
  std::string value;
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    const size_t a = line.find_first_not_of(" \t");
    if (a == std::string::npos || line.compare(a, 16, "ps5_game_patches") != 0) continue;
    const size_t q0 = line.find('"', a);
    const size_t q1 = q0 == std::string::npos ? q0 : line.rfind('"');
    if (q1 != std::string::npos && q1 > q0) value = line.substr(q0 + 1, q1 - q0 - 1);
  }
  return value;
}

std::string TomlQuote(const std::string& s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += char(c);
    } else if (c < 0x20 || c == 0x7F) {
      out += fmt::format("\\u{:04X}", unsigned(c));
    } else {
      out += char(c);
    }
  }
  return out + "\"";
}

}  // namespace

std::vector<PatchRow> ListPatches(const launcher::Game& g) {
  std::vector<PatchRow> rows, other_rows;
  const uint32_t title_id = g.title_id;
  if (!title_id) return rows;
  const uint64_t seen = SeenModuleHash(title_id, g.key);
  const auto choices = xe::patcher::Xps360ParsePatchChoices(GamePatchChoices(g));
  const auto files =
      xe::patcher::EnumeratePatchesForTitle(std::filesystem::path(kPatches), title_id);
  for (const auto& f : files) {
    // XPS360 gpatch: another version's file (the game showed its own module
    // hash). XPS360 go2: not listed at all.
    const bool other = seen && !f.entry.hashes.empty() &&
                       std::find(f.entry.hashes.begin(), f.entry.hashes.end(), seen) ==
                           f.entry.hashes.end();
    if (other) continue;
    const auto user = UserPatchNames(f.filename);
    for (size_t i = 0; i < f.entry.patch_info.size(); ++i) {
      const auto& p = f.entry.patch_info[i];
      // XPS360 go2: one row per name. The same patch in two files (the
      // title's versions while the disc's is not known yet, a copy in
      // /data/xps360/patches, a name twice in one file) showed twice; the
      // choice in the game's toml goes by name, so one switch does for both.
      auto dup = std::find_if(rows.begin(), rows.end(), [&p](const PatchRow& x) {
        return x.name == p.patch_name;
      });
      if (dup != rows.end()) {
        const auto& user_names = user;
        bool builtin = false;
        for (const auto& e : xe::xps360_gamefix::kList) {
          if (e.title_id != title_id || !FixApplies(e, f.filename, seen)) continue;
          for (const char* n : e.patches) {
            if (n && p.patch_name == n) builtin = true;
          }
        }
        dup->builtin |= builtin;
        if (user_names.count(p.patch_name) && !dup->user) {
          dup->user = true;
          dup->default_on = user_names.at(p.patch_name);
        } else if (!dup->user) {
          dup->default_on |= builtin || xe::patcher::Xps360EdgeDefaultOn(
                                           f.filename, p.patch_name);
        }
        if (!dup->chosen) dup->on = dup->default_on;
        if (dup->description.empty()) dup->description = p.patch_desc;
        if (xe::patcher::Xps360PatchChangesResolution(p.patch_name,  // XPS360 res
                                                     p.patch_desc)) {
          dup->unsupported = true;
          dup->on = false;
        }
        if (dup->author.empty()) dup->author = p.patch_author;
        continue;
      }
      PatchRow r;
      r.file = f.filename;
      r.index = i;
      r.name = p.patch_name;
      r.description = p.patch_desc;
      r.author = p.patch_author;
      r.user = user.count(p.patch_name) != 0;
      for (const auto& e : xe::xps360_gamefix::kList) {
        if (e.title_id != title_id || !FixApplies(e, f.filename, seen)) continue;
        for (const char* n : e.patches) {
          if (n && p.patch_name == n) r.builtin = true;
        }
      }
      // Off unless: the user's patch file sets it, a built-in fix, or Edge's
      // own (the game's patcher does the same: patch_db.cc gpatch).
      r.default_on = r.user ? user.at(p.patch_name)
                            : (r.builtin || xe::patcher::Xps360EdgeDefaultOn(
                                                f.filename, p.patch_name));
      r.on = r.default_on;
      for (const auto& c : choices) {
        if (c.name == p.patch_name) {
          r.chosen = true;
          r.on = c.on;
        }
      }
      r.other = other;
      r.seen_hash = seen;
      if (other) r.on = false;  // never applies to this disc
      // XPS360 res: resolution patches (and extended-EDRAM ones) are never
      // applied; the game's patcher keeps them off (patch_db.cc).
      r.unsupported =
          xe::patcher::Xps360PatchChangesResolution(p.patch_name, p.patch_desc);
      if (r.unsupported) r.on = false;
      (other ? other_rows : rows).push_back(std::move(r));
    }
  }
  rows.insert(rows.end(), std::make_move_iterator(other_rows.begin()),
              std::make_move_iterator(other_rows.end()));
  // XPS360 tpack (user): resolution patches are not listed at all (were
  // "Not supported"); they are never applied either (patch_db.cc res), so
  // the Patches & DLCs counts leave them out too.
  rows.erase(std::remove_if(rows.begin(), rows.end(),
                            [](const PatchRow& r) { return r.unsupported; }),
             rows.end());
  return rows;
}

bool SetPatch(const launcher::Game& g, const PatchRow& row, bool on,
              std::string* error) {
  const std::string file = GameSettingsFile(g);
  auto list = xe::patcher::Xps360ParsePatchChoices(GamePatchChoices(g));
  list.erase(std::remove_if(list.begin(), list.end(),
                            [&row](const auto& c) { return c.name == row.name; }),
             list.end());
  // The same as without a choice: no choice kept.
  if (on != row.default_on) list.push_back({row.name, on});
  const std::string text = xe::patcher::Xps360FormatPatchChoices(list);
  if (!SetSettingIn(file, "ps5_game_patches", TomlQuote(text))) {
    if (error) *error = TF("could not write {}", file);
    return false;
  }
  XELOGI("XPS360 gpatch: {} patch '{}' ({}) -> {} ({}); ps5_game_patches = \"{}\" in {}",
         g.key, row.name, row.file, on ? "ON" : "off",
         on == row.default_on ? "its default, no choice kept" : "your choice", text,
         file);
  return true;
}

// ------------------------------------------------------------ caches
CacheSize GameCacheSize(const launcher::Game& g) {
  std::vector<std::string> shaders, cpu;
  GamePaths(g, shaders, cpu);
  CacheSize s;
  for (const std::string& p : shaders) Measure(p, s.shader_bytes, s.files);
  for (const std::string& p : cpu) Measure(p, s.cpu_bytes, s.files);
  return s;
}

bool ClearGameCache(const launcher::Game& g, std::string* report) {
  std::lock_guard<std::mutex> lock(g_cache_mutex);
  if (AnyPreparing(g.exe_path)) {
    if (report) *report = "This game is being prepared right now. Try again when it is done.";
    return false;
  }
  // XPS360 bg: the shared stores too (SharedFreshPaths): another game being
  // prepared writes there.
  {
    std::istringstream in(launcher::ReadSmallFile(kPrepared));
    std::string line;
    while (std::getline(in, line)) {
      const size_t tab = line.find('\t');
      if (tab != std::string::npos && AnyPreparing(line.substr(0, tab))) {
        if (report) *report = "A game is being prepared right now. Try again when it is done.";
        return false;
      }
    }
  }
  // XPS360 bg (user): a fully fresh next start, as tools fresh5n / clearall
  // make it for one game: its own caches (shaders, pipelines, manifests, CPU
  // code in every pack version, its prepared state) + the shared stores a
  // first start fills (Mesa, SpeedShader, ubershader, module caches).
  // Never: saves (content/), settings / the game's toml, DLC and title
  // updates (content/), trainers, patches.
  std::vector<std::string> shaders, cpu;
  GamePaths(g, shaders, cpu);
  const std::vector<std::string> shared = SharedFreshPaths();
  uint64_t bytes = 0, game_bytes = 0;
  int files = 0, failed = 0;
  for (const std::string& p : shaders) Remove(p, bytes, files, failed);
  for (const std::string& p : cpu) Remove(p, bytes, files, failed);
  game_bytes = bytes;
  for (const std::string& p : shared) Remove(p, bytes, files, failed);
  prepare::Forget(g.exe_path);
  // Folders the app expects to exist.
  for (const char* d : {"/data/xps360/cache/mesa", "/data/xps360/cache/ss",
                        "/data/xps360/cache/uber", "/data/xps360/cache/shaders",
                        "/data/xps360/cache/shaders/local",
                        "/data/xps360/cache/shaders/shareable"}) {
    mkdir(d, 0777);
  }
  // XPS360 (user): short and simple; the details go to the log below.
  const std::string text = TF("Freed {}", SizeText(bytes));
  XELOGI("XPS360 bg: caches of {} cleared: {} [{} game paths, {} shared paths]", g.key,
         text, shaders.size() + cpu.size(), shared.size());
  for (const std::string& p : shaders) XELOGI("XPS360 bg:   cleared {}", p);
  for (const std::string& p : cpu) XELOGI("XPS360 bg:   cleared {}", p);
  for (const std::string& p : shared) XELOGI("XPS360 bg:   cleared {}", p);
  if (report) *report = text;
  return failed == 0;
}

namespace {
// The clear-all set (game saves in content/ and every settings file stay).
std::vector<std::string> AllCachePaths() {
  std::vector<std::string> paths;
  for (const char* d : {"manifests", "cache/shaders/local", "cache/shaders/shareable",
                        "w3cache/v3", "cache/ss", "cache/uber", "cache/$cache$",
                        "cache/DATA"}) {
    const std::string dir = std::string(kRoot) + "/" + d;
    for (const std::string& n : List(dir)) paths.push_back(dir + "/" + n);
  }
  for (const char* x : {"cache/mesa", "cache/mesa.coldbak", "cache/modules",
                        "cache/modules.coldbak", "cache0", "cache0.coldbak",
                        "cache1", "cache1.coldbak"}) {
    const std::string p = std::string(kRoot) + "/" + x;
    if (access(p.c_str(), F_OK) == 0) paths.push_back(p);
  }
  return paths;
}
}  // namespace

CacheSize AllCacheSize() {
  CacheSize s;
  for (const std::string& p : AllCachePaths()) {
    if (p.find("/w3cache/") != std::string::npos) {
      Measure(p, s.cpu_bytes, s.files);
    } else {
      Measure(p, s.shader_bytes, s.files);
    }
  }
  return s;
}

bool ClearAllCaches(std::string* report) {
  std::lock_guard<std::mutex> lock(g_cache_mutex);
  // The prepare pass of this process may write a pack: wait for it.
  // (prepare::Get by exe path; the pass works on one game at a time.)
  std::istringstream in(launcher::ReadSmallFile(kPrepared));
  std::string line;
  while (std::getline(in, line)) {
    const size_t tab = line.find('\t');
    if (tab != std::string::npos && AnyPreparing(line.substr(0, tab))) {
      if (report) *report = "A game is being prepared right now. Try again when it is done.";
      return false;
    }
  }
  uint64_t bytes = 0;
  int files = 0, failed = 0;
  const auto paths = AllCachePaths();
  for (const std::string& p : paths) Remove(p, bytes, files, failed);
  // Folders the app expects to exist.
  for (const char* d : {"/data/xps360/cache/mesa", "/data/xps360/cache/shaders",
                        "/data/xps360/cache/shaders/local",
                        "/data/xps360/cache/shaders/shareable"}) {
    mkdir(d, 0777);
  }
  const std::string text =
      failed ? TF("{} files removed ({}), {} could not be removed", files, SizeText(bytes), failed)
             : TF("{} files removed ({})", files, SizeText(bytes));
  XELOGI("XPS360 ui6: all caches cleared: {} [{} paths]", text, paths.size());
  if (report) *report = text;
  return failed == 0;
}

std::string SizeText(uint64_t bytes) {
  if (bytes >= (1ull << 30)) return fmt::format("{:.1f} GB", bytes / double(1ull << 30));
  if (bytes >= (1ull << 20)) return fmt::format("{:.0f} MB", bytes / double(1ull << 20));
  if (bytes >= 1024) return fmt::format("{} KB", bytes >> 10);
  return bytes ? TF("{} bytes", bytes) : i18n::T(std::string("empty"));
}

// ------------------------------------------------------------ about
// The licence texts that ship inside the app (kept in the binary by use).
const char* DejaVuLicence() { return kDejaVuLicenseText; }
const char* CairoLicence() { return kCairoLicenseText; }  // XPS360 lang

const std::vector<Credit>& Credits() {
  static volatile const char* keep = DejaVuLicence();
  static volatile const char* keep_cairo = CairoLicence();  // XPS360 lang
  (void)keep;
  (void)keep_cairo;
  static const std::vector<Credit> list = {
      {"Xenia", "BSD 3-Clause", "the Xbox 360 emulator this app is built on"},
      {"Xenia Edge", "BSD 3-Clause", "the Xenia fork XPS360 builds on"},
      {"Xenia Canary game patches (xenia-canary/game-patches)",
       "no licence file; each patch by its listed authors",
       "the community game patches in Game Options > Patches (off until you "
       "turn one on), shipped as Xenia Edge ships them"},  // XPS360 gpatch
      {"Selawik 1.01 (Microsoft)", "SIL OFL 1.1",
       "the dashboard font, baked as \"XPS360 UI Sans\""},
      {"DejaVu Sans", "Bitstream Vera licence / public domain",
       "symbols, arrows, Greek and Cyrillic in the dashboard font"},
      {"Droid Sans Fallback (Google)", "Apache-2.0",
       "the Japanese and Chinese language names in the dashboard font"},
      {"Noto Sans KR (Google)", "SIL OFL 1.1",
       "the Korean language name in the dashboard font"},
      {"Cairo (Google Fonts)", "SIL OFL 1.1",
       "the Arabic text in the dashboard, Guide and launcher"},  // XPS360 lang
      {"Fluent UI System Icons (Microsoft)", "MIT", "dashboard tile and menu icons"},
      {"Kenney Input Prompts 1.5A", "CC0", "PlayStation button symbols"},
      {"webos-nxe", "MIT", "NXE orb ring timing values (ripples)"},
      {"ProsperoEden (BlackBearReloaded)", "GPL-3.0-or-later",
       "DualSense HD haptics (dashboard ticks and games' rumble), via XPSemu's "
       "haptics_ps5.c"},
      {"MihawkGen (Mihawk)", "GPL-3.0-or-later",
       "frame generation (a steady 30 fps game shown at 60), via XPSemu"},
      {"PS5SX2 (Swordpdf)", "GPL-3.0",
       "PS5 trophy notifications: the system-notification relay and its "
       "toast layout (Achievement style: PS5 trophies)"},
      {"OrthoDad38 NXE launcher", "MIT", "cover-flow ideas"},
      {"msdf-atlas-gen (Viktor Chlumsky)", "MIT", "font atlas baking (build tool)"},
      {"Mbed TLS", "Apache-2.0", "HTTPS for the System Update download"},
      {"Mozilla CA certificate bundle", "MPL-2.0", "trusted root certificates"},
      {"FFmpeg", "LGPL-2.1-or-later", "XMA audio decoding"},
      {"Mesa RADV", "MIT", "the Vulkan driver"},
      {"LLVM", "Apache-2.0 WITH LLVM-exception", "native CPU code (way 3)"},
      {"AMD FidelityFX CAS / FSR 1", "MIT",
       "CAS sharpening (via XPSemu) and FSR 1 upscaling"},  // XPS360 pq
      {"NVIDIA Image Scaling (NIS)", "MIT", "NVIDIA NIS upscaling"},  // XPS360 nis
      {"Snapdragon Game Super Resolution (Qualcomm)", "BSD-3-Clause",
       "Snapdragon GSR upscaling"},  // XPS360 sgsr
      {"CMAA 2 (Intel)", "Apache-2.0", "CMAA2 anti-aliasing"},  // XPS360 cmaa2
      // XPS360 lsfg: frame generation (Lossless Scaling, AMD FSR 3).
      {"PS5SX2 (Swordpdf)", "GPL-3.0-or-later",
       "frame generation: the FSR 3 and Lossless Scaling ports"},
      {"Eden emulator", "GPL-3.0-or-later",
       "Lossless Scaling frame generation's Vulkan passes (frame_gen)"},
      {"lsfg-vk", "GPL-3.0-or-later",
       "Lossless Scaling frame generation on Vulkan (the shaders stay in "
       "your own Lossless.dll)"},
      {"AMD FidelityFX SDK 2.3.0 (FSR 3)", "MIT",
       "FSR 3 frame interpolation's optical flow and interpolation shaders"},
      {"SMAA (Jorge Jimenez, Jose I. Echevarria, Belen Masia, Fernando "
       "Navarro, Diego Gutierrez)",
       "MIT", "SMAA anti-aliasing, as ported to XPSemu"},
      {"NVIDIA FXAA 3.11 (Timothy Lottes)", "BSD 3-Clause",
       "FXAA anti-aliasing (Xenia's, tuned as XPSemu's)"},
      {"Vulkan Memory Allocator (AMD)", "MIT", "GPU memory"},
      {"glslang / SPIRV-Tools / SPIRV-Headers (Khronos)", "BSD-3 / Apache-2.0",
       "shader translation"},
      {"Dear ImGui", "MIT", "debug panels and the classic launcher"},
      {"{fmt}", "MIT", "text formatting"},
      {"toml++", "MIT", "settings files"},
      {"stb_image / stb_image_write / stb_truetype", "Public domain / MIT", "pictures"},
      {"xxHash", "BSD 2-Clause", "hashes"},
      {"zlib-ng", "zlib", "compression"},
      {"Zstandard", "BSD", "compression"},
      {"Snappy", "BSD 3-Clause", "compression"},
      {"libmspack", "LGPL-2.1", "LZX decompression"},
      {"Xbyak", "BSD 3-Clause", "x86-64 code generation"},
      {"Capstone", "BSD 3-Clause", "disassembly"},
      {"pugixml", "MIT", "XML (game details)"},
      {"utfcpp", "BSL-1.0", "UTF-8 text"},
      {"half", "MIT", "16-bit floats"},
      {"date (Howard Hinnant)", "MIT", "dates"},
      {"disruptorplus", "MIT", "queues"},
      {"cxxopts", "MIT", "options"},
      {"ps5-payload-sdk (John Tornblom)", "GPL-3.0 with exceptions",
       "PS5 toolchain and headers"},
      {"XPSemu", "GPL-2.0 (xemu)", "our original Xbox emulator for PS5: haptics, adaptive triggers, launcher ideas"},
      // XPS360 rel1: new lines for the v1.0 release (CREDITS.md).
      {"Aurora JTAG/RGH Trainer Pack Repository (StonedModder)",
       "each trainer by its authors",
       "the trainers in Game Options > Cheats, downloaded when you ask (not in "
       "the app)"},
      {"ReXGlue SDK (Tom Clay)", "BSD 3-Clause",
       "code generator of the per-game native CPU modules"},
      {"XenDroid (rfandango)", "BSD 3-Clause (Xenia)", "POSIX core fixes and ideas"},
      {"gta4-ps5", "GPL-3.0", "ideas: frame hold before present, memory recycler"},
  };
  return list;
}

std::string BuildText() {
  return updater::BuildLabel();  // XPS360 go3 (user); upd: updater.h XPS360_VERSION_TEXT
}

}  // namespace xps360::xui::options
