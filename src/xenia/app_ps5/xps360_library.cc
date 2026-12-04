/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * Launcher part 1: the game library (see xps360_library.h). Moved out of     *
 * xps360_launcher.cc unchanged (ui1, U0 split).                               *
 ******************************************************************************
 */

#include "xenia/app_ps5/xps360_library.h"
#include "xenia/app_ps5/xui360/i18n.h"  // XPS360 lang

#include <dirent.h>
#include <errno.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>

#include "xenia/base/logging.h"
#include "xenia/base/string.h"                          // XPS360 ui8
#include "xenia/vfs/devices/xcontent_container_device.h"  // XPS360 ui8
#include "xenia/xbox.h"                                  // XPS360 ui8

extern "C" int32_t sceKernelAvailableFlexibleMemorySize(size_t* available);

namespace xps360::launcher {

// ============================================================ helpers
std::string Lower(std::string s) {
  for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

bool HasSuffixI(const std::string& s, const char* suffix) {
  const size_t n = std::strlen(suffix);
  return s.size() > n && Lower(s.substr(s.size() - n)) == suffix;
}

// XPS360 zar
bool IsZar(const std::string& name) { return HasSuffixI(name, ".zar"); }
bool IsDiscImage(const std::string& name) {
  return HasSuffixI(name, ".iso") || IsZar(name);
}

bool IsDir(const std::string& path) {
  struct stat st {};
  return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool StatFile(const std::string& path, uint64_t& size, int64_t& mtime) {
  struct stat st {};
  if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
  size = uint64_t(st.st_size);
  mtime = int64_t(st.st_mtime);
  return true;
}

std::string Trim(std::string s) {
  while (!s.empty() && (s.back() == ' ' || s.back() == '\r' ||
                        s.back() == '\n' || s.back() == '\t')) {
    s.pop_back();
  }
  size_t i = 0;
  while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
  return s.substr(i);
}

bool WriteSmallFile(const std::string& path, const std::string& text) {
  const std::string tmp = path + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) return false;
  const bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size();
  std::fflush(f);
  fsync(fileno(f));
  std::fclose(f);
  return ok && std::rename(tmp.c_str(), path.c_str()) == 0;
}

std::string ReadSmallFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return {};
  std::string s((std::istreambuf_iterator<char>(f)),
                 std::istreambuf_iterator<char>());
  return s;
}

// XPS360 tid: "titleId" of /app0/sce_sys/param.json, read once.
const std::string& TitleId() {
  static const std::string id = [] {
    const std::string j = ReadSmallFile("/app0/sce_sys/param.json");
    const size_t k = j.find("\"titleId\"");
    if (k != std::string::npos) {
      const size_t a = j.find('"', j.find(':', k) + 1);
      const size_t b = a == std::string::npos ? a : j.find('"', a + 1);
      if (b != std::string::npos && b - a - 1 == 9) {
        std::string v = j.substr(a + 1, 9);
        XELOGI("XPS360 tid: title id {} (from /app0/sce_sys/param.json)", v);
        return v;
      }
    }
    XELOGW("XPS360 tid: no title id in /app0/sce_sys/param.json, using {}",
           kTitleIdDefault);
    return std::string(kTitleIdDefault);
  }();
  return id;
}

// "GTA V (Disc 2) (Play).iso" -> "GTA V": no extension, no (...) / [...]
// tags, underscores as spaces.
std::string CleanName(const std::string& raw) {
  std::string s = raw;
  if (IsDiscImage(s) || HasSuffixI(s, ".xex")) s.resize(s.size() - 4);  // XPS360 zar
  std::string out;
  int depth = 0;
  for (char c : s) {
    if (c == '(' || c == '[') {
      ++depth;
    } else if ((c == ')' || c == ']') && depth) {
      --depth;
    } else if (!depth) {
      out += c == '_' ? ' ' : c;
    }
  }
  std::string collapsed;
  for (char c : out) {
    if (c == ' ' && (collapsed.empty() || collapsed.back() == ' ')) continue;
    collapsed += c;
  }
  collapsed = Trim(collapsed);
  return collapsed.empty() ? raw : collapsed;
}

std::vector<std::string> ListIsos(const std::string& dir) {
  std::vector<std::string> names;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) {
      const std::string name = e->d_name;
      if (name[0] != '.' && IsDiscImage(name)) names.push_back(name);  // XPS360 zar
    }
    closedir(d);
  }
  std::sort(names.begin(), names.end());
  return names;
}

size_t FreeFlexibleMiB() {
  size_t available = 0;
  sceKernelAvailableFlexibleMemorySize(&available);
  return available >> 20;
}

// ============================================================ XPS360 8a
// Scale 1 = 1280x720, 2 = 2560x1440, 3 = 3840x2160 (draw_resolution_scale_x/y,
// read by the game process at start, xps360_main.cc). Never above 3.
ResolutionChoices LoadResolutionChoices() {
  ResolutionChoices out;
  std::ifstream f(kResolutionFile);
  std::string line;
  while (std::getline(f, line)) {
    line = Trim(line);
    if (line.empty() || line[0] == '#') continue;
    const size_t eq = line.rfind('=');
    if (eq == std::string::npos || eq == 0) continue;
    const std::string key = Trim(line.substr(0, eq));
    const int v = std::atoi(line.c_str() + eq + 1);
    if (v < 1 || v > kResolutionMaxScale) continue;
    if (key == "default") {
      out.def = v;
    } else {
      out.games[key] = v;
    }
  }
  return out;
}

bool SaveResolutionChoices(const ResolutionChoices& c) {
  std::string text =
      "# XPS360 resolution (launcher Options, Triangle): 1 = 720p, 2 = 1440p, "
      "3 = 4K\n";
  if (c.def) text += fmt::format("default={}\n", c.def);
  for (const auto& [key, v] : c.games) text += fmt::format("{}={}\n", key, v);
  mkdir(kDir, 0777);
  return WriteSmallFile(kResolutionFile, text);
}

std::string ResolutionText(int scale) {
  switch (scale) {
    case 1:
      return "Standard";  // XPS360 gocat: never "720p" in labels
    case 2:
      return "1440p";
    default:
      return "4K";
  }
}

// ============================================================ title cache
void TitleCache::Load() {
  std::lock_guard<std::mutex> lock(mutex_);
  std::ifstream f(std::string(kDir) + "/titles.txt");
  std::string line;
  while (std::getline(f, line)) {
    std::vector<std::string> cols;
    size_t start = 0;
    for (;;) {
      const size_t tab = line.find('\t', start);
      cols.push_back(line.substr(start, tab - start));
      if (tab == std::string::npos) break;
      start = tab + 1;
    }
    if (cols.size() != 5) continue;
    Row row;
    row.size = std::strtoull(cols[1].c_str(), nullptr, 10);
    row.mtime = std::strtoll(cols[2].c_str(), nullptr, 10);
    row.title_id = uint32_t(std::strtoul(cols[3].c_str(), nullptr, 16));
    row.name = Trim(cols[4]);
    rows_[cols[0]] = row;
  }
}

bool TitleCache::Find(const Game& g, Row& out) const {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = rows_.find(g.exe_path);
  if (it == rows_.end() || it->second.size != g.size ||
      it->second.mtime != g.mtime) {
    return false;
  }
  out = it->second;
  return true;
}

bool TitleCache::FindPath(const std::string& exe_path, Row& out) const {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = rows_.find(exe_path);
  if (it == rows_.end()) return false;
  out = it->second;
  return true;
}

void TitleCache::Put(const Game& g, uint32_t title_id,
                     const std::string& name) {
  std::string text;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    rows_[g.exe_path] = Row{g.size, g.mtime, title_id, name};
    for (const auto& [path, row] : rows_) {
      char head[96];
      std::snprintf(head, sizeof(head), "\t%llu\t%lld\t%08X\t",
                    (unsigned long long)row.size, (long long)row.mtime,
                    row.title_id);
      text += path + head + row.name + "\n";
    }
  }
  WriteSmallFile(std::string(kDir) + "/titles.txt", text);
}

// ============================================================ library
namespace {
// One entry of games/ by the 5i rules (+ XPS360 xbla: game packages). False:
// not listed (logged when |log|). |pkg_title_id|: a package header's id.
bool ScanEntry(const std::string& name, bool is_dir, Game& g,
               uint32_t* pkg_title_id, bool log) {
  const std::string path = std::string(kGames) + "/" + name;
  g.key = "games/" + name;
  g.fallback = CleanName(name);
  *pkg_title_id = 0;
  if (is_dir) {
    if (access((path + "/default.xex").c_str(), F_OK) == 0) {
      g.exe_path = path + "/default.xex";
      return true;
    }
    const std::vector<std::string> isos = ListIsos(path);
    for (const std::string& iso : isos) {
      const bool install = Lower(iso).find("install") != std::string::npos;
      g.install_disc |= install;
      if (!install && g.exe_path.empty()) g.exe_path = path + "/" + iso;
    }
    g.exe_in_iso = true;
    g.discs = int(isos.size());
    if (!g.exe_path.empty()) return true;
    // XPS360 xbla: an Arcade / Games on Demand package in the folder
    // (<TitleID>/<ContentType>/<package>, as the console keeps them).
    PathInfo pkg;
    if (FindPackageIn(path, pkg)) {
      g.exe_path = pkg.exe;
      g.exe_in_iso = false;
      g.container = true;
      g.discs = 0;
      if (!pkg.name.empty()) g.fallback = pkg.name;
      *pkg_title_id = pkg.title_id;
      if (log) {
        XELOGI("XPS360 xbla: {} = {} package {:08X} '{}' ({})", g.key,
               PackageKindText(pkg.content_type), pkg.title_id, pkg.name,
               pkg.exe.substr(path.size() + 1));
      }
      return true;
    }
    if (log) {
      XELOGI("XPS360 launcher: {} has no default.xex, no play disc and no "
             "game package, not listed", g.key);
    }
    return false;
  }
  if (IsDiscImage(name)) {  // XPS360 zar: .iso or .zar
    // In games/ itself an "...install..." ISO belongs to a game beside it.
    if (Lower(name).find("install") != std::string::npos) {
      if (log) XELOGI("XPS360 launcher: {} is an install disc, not listed", g.key);
      return false;
    }
    g.exe_path = path;
    g.exe_in_iso = true;
    g.discs = 1;
    return true;
  }
  // XPS360 xbla: a game package file right in games/ (no extension).
  PathInfo pkg;
  if (name.find('.') == std::string::npos && ReadPackage(path, pkg)) {
    g.exe_path = path;
    g.container = true;
    if (!pkg.name.empty()) g.fallback = pkg.name;
    *pkg_title_id = pkg.title_id;
    if (log) {
      XELOGI("XPS360 xbla: {} = {} package {:08X} '{}'", g.key,
             PackageKindText(pkg.content_type), pkg.title_id, pkg.name);
    }
    return true;
  }
  return false;  // *.toml, saves, anything else
}
}  // namespace

bool ListedByGamesScan(const std::string& name) {
  Game g;
  uint32_t tid = 0;
  return ScanEntry(name, IsDir(std::string(kGames) + "/" + name), g, &tid, false);
}

void GameLibrary::Scan(const TitleCache& cache) {
  games_.clear();
  error_.clear();
  std::vector<std::string> names;
  std::map<std::string, int> types;  // readdir's d_type, if stat() fails
  if (DIR* d = opendir(kGames)) {
    while (dirent* e = readdir(d)) {
      if (e->d_name[0] != '.') {
        names.push_back(e->d_name);
        types[e->d_name] = e->d_type;
      }
    }
    closedir(d);
    XELOGI("XPS360 launcher: {} entries in {}", names.size(), kGames);
  } else {
    error_ = fmt::format("Can't read {}: {} (errno {})", kGames,
                         std::strerror(errno), errno);
    XELOGE("XPS360 launcher: {}", error_);
  }
  std::vector<std::string> listed;  // XPS360 xbla: keys the scan lists
  for (const std::string& name : names) {
    const std::string path = std::string(kGames) + "/" + name;
    Game g;
    uint32_t pkg_title_id = 0;
    if (!ScanEntry(name, IsDir(path) || types[name] == DT_DIR, g, &pkg_title_id,
                   true)) {
      continue;
    }
    listed.push_back(g.key);
    if (!StatFile(g.exe_path, g.size, g.mtime)) {
      // Listed anyway: the boot path is what counts, not its size.
      XELOGW("XPS360 launcher: {}: can't stat {} ({}), listed without "
             "size", g.key, g.exe_path, std::strerror(errno));
      g.size = 0;
      g.mtime = 0;
    }
    TitleCache::Row row;
    if (cache.Find(g, row)) {
      g.title_id = row.title_id;
      g.title = row.name;
    } else if (pkg_title_id) {
      g.title_id = pkg_title_id;  // XPS360 xbla: covers before the first read
    }
    games_.push_back(std::move(g));
  }
  // XPS360 ui8: games taken out of the library stay on disk, unlisted.
  {
    const std::vector<std::string> hidden = LoadHidden();
    if (!hidden.empty()) {
      games_.erase(std::remove_if(games_.begin(), games_.end(),
                                  [&](const Game& g) {
                                    return std::find(hidden.begin(), hidden.end(),
                                                     g.key) != hidden.end();
                                  }),
                   games_.end());
    }
  }
  // XPS360 ui8: games added from the Add Games browser, wherever they are.
  // A drive that is not connected keeps its games listed (greyed).
  for (const LibraryEntry& e : LoadLibraryEntries()) {
    // XPS360 xbla: a path in games/ is listed by the scan above - unless the
    // scan's rules don't list its folder (then it is kept here, Add Games).
    if (e.path.rfind(std::string(kGames) + "/", 0) == 0 &&
        std::find(listed.begin(), listed.end(), KeyForPath(e.path)) != listed.end()) {
      continue;
    }
    Game g;
    g.key = e.path;
    g.external = true;
    const size_t slash = e.path.find_last_of('/');
    g.fallback = CleanName(slash == std::string::npos ? e.path : e.path.substr(slash + 1));
    struct stat st {};
    if (stat(e.path.c_str(), &st) != 0) {
      g.missing = true;
      g.exe_path = e.exe.empty() ? e.path : e.exe;
      g.exe_in_iso = IsDiscImage(g.exe_path);  // XPS360 zar
      g.container = !g.exe_in_iso && !HasSuffixI(g.exe_path, ".xex");
      if (!e.name.empty()) g.fallback = e.name;
      TitleCache::Row row;
      if (cache.FindPath(g.exe_path, row)) {
        g.title_id = row.title_id;
        g.title = row.name;
      }
      XELOGI("XPS360 ui8: {} - drive not connected, listed greyed", g.key);
      games_.push_back(std::move(g));
      continue;
    }
    const PathInfo info = Classify(e.path);
    switch (info.kind) {
      case PathKind::kXexFolder:
        g.exe_path = info.exe;
        break;
      case PathKind::kDiscFolder:
      case PathKind::kIso:
        g.exe_path = info.exe;
        g.exe_in_iso = true;
        g.discs = std::max(1, info.discs);
        break;
      case PathKind::kContainer:
        g.exe_path = info.exe;
        g.container = true;
        if (!info.name.empty()) g.fallback = info.name;
        break;
      default:
        XELOGW("XPS360 ui8: {} holds no game now, not listed", e.path);
        continue;
    }
    if (!e.name.empty() && g.container) g.fallback = e.name;
    if (!StatFile(g.exe_path, g.size, g.mtime)) {
      g.size = 0;
      g.mtime = 0;
    }
    TitleCache::Row row;
    if (cache.Find(g, row)) {
      g.title_id = row.title_id;
      g.title = row.name;
    } else if (info.title_id) {
      g.title_id = info.title_id;
    }
    games_.push_back(std::move(g));
  }
  std::sort(games_.begin(), games_.end(), [](const Game& a, const Game& b) {
    return Lower(a.Name()) < Lower(b.Name());
  });
}

std::string GamesSignature() {
  std::string sig;
  std::vector<std::string> names;
  if (DIR* d = opendir(kGames)) {
    while (dirent* e = readdir(d)) {
      if (e->d_name[0] != '.') names.push_back(e->d_name);
    }
    closedir(d);
  } else {
    return fmt::format("error {}", errno);
  }
  std::sort(names.begin(), names.end());
  for (const std::string& name : names) {
    // XPS360 ctrl: a game's own settings file is not a game: writing it
    // (Game Options, the Controller page) listed the games again, which
    // closed the game's open pages.
    if (name.size() > 5 && name.compare(name.size() - 5, 5, ".toml") == 0) continue;
    struct stat st {};
    stat((std::string(kGames) + "/" + name).c_str(), &st);
    sig += fmt::format("{}|{}|{};", name, (long long)st.st_size,
                       (long long)st.st_mtime);
  }
  // XPS360 ui8: the library list, the hidden list and whether each added
  // game's drive is there (a drive plugged in / out lists again).
  sig += "#" + ReadSmallFile(kHiddenFile) + "#";
  for (const LibraryEntry& e : LoadLibraryEntries()) {
    struct stat st {};
    const bool there = stat(e.path.c_str(), &st) == 0;
    sig += fmt::format("{}|{}|{}|{};", e.path, there, (long long)st.st_size,
                       (long long)st.st_mtime);
  }
  return sig;
}

// ============================================================ XPS360 ui8
namespace {
std::mutex g_library_file_mutex;

uint32_t Be32(const uint8_t* p) {
  return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
}

// "Halo 3 (Disc 1)" / "Halo 3 - Disc 2" / "Halo3_CD1" -> "halo 3": the
// discs of one game share it.
std::string GroupName(const std::string& file) {
  std::string s = Lower(CleanName(file));
  for (const char* tag : {"disc", "disk", "cd", "dvd"}) {
    const size_t at = s.rfind(tag);
    if (at == std::string::npos || at == 0) continue;
    size_t j = at + std::strlen(tag);
    while (j < s.size() && (s[j] == ' ' || s[j] == '_')) ++j;
    size_t k = j;
    while (k < s.size() && std::isdigit(static_cast<unsigned char>(s[k]))) ++k;
    if (k == j || Trim(s.substr(k)).size()) continue;
    s.resize(at);
    break;
  }
  while (!s.empty() && (s.back() == ' ' || s.back() == '-' || s.back() == '_')) s.pop_back();
  return s;
}

bool IsDriveRoot(const std::string& p) {
  if (p == "/data") return true;
  for (const char* pre : {"/mnt/usb", "/mnt/ext"}) {
    const size_t n = std::strlen(pre);
    if (p.size() == n + 1 && p.compare(0, n, pre) == 0 &&
        std::isdigit(static_cast<unsigned char>(p[n]))) {
      return true;
    }
  }
  return false;
}

bool SkipName(const std::string& n) {
  return n.empty() || n[0] == '.' || n[0] == '$' || n == "System Volume Information";
}

struct DirList {
  std::vector<std::string> dirs, files;
};
DirList ListDir(const std::string& dir, size_t cap = 20000) {
  DirList out;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) {
      const std::string n = e->d_name;
      if (n == "." || n == ".." || SkipName(n)) continue;
      bool is_dir = e->d_type == DT_DIR;
      if (e->d_type == DT_UNKNOWN || e->d_type == DT_LNK) is_dir = IsDir(dir + "/" + n);
      (is_dir ? out.dirs : out.files).push_back(n);
      if (out.dirs.size() + out.files.size() >= cap) break;
    }
    closedir(d);
  }
  return out;
}
}  // namespace

std::string PackageKindText(uint32_t t) {
  switch (t) {
    case 0x00007000: return "Games on Demand";
    case 0x00004000: return "Installed game";
    case 0x000D0000: return "Arcade";
    case 0x00080000: return "Demo";
    case 0x000A0000: return "Game";
    case 0x00003000: return "Indie game";
    default: return "Package";
  }
}

bool ReadPackage(const std::string& path, PathInfo& out) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  uint8_t magic[4] = {};
  const bool got = std::fread(magic, 1, 4, f) == 4;
  if (!got || !((magic[0] == 'C' && magic[1] == 'O' && magic[2] == 'N' && magic[3] == ' ') ||
                (magic[0] == 'L' && magic[1] == 'I' && magic[2] == 'V' && magic[3] == 'E') ||
                (magic[0] == 'P' && magic[1] == 'I' && magic[2] == 'R' && magic[3] == 'S'))) {
    std::fclose(f);
    return false;
  }
  std::fseek(f, 0, SEEK_SET);
  auto header = xe::vfs::XContentContainerDevice::ReadContainerHeader(f);
  std::fclose(f);
  if (!header) return false;
  const auto& m = header->content_metadata;
  const uint32_t type = uint32_t(m.content_type.get());
  switch (type) {
    case 0x00007000: case 0x00004000: case 0x000D0000: case 0x00080000:
    case 0x000A0000: case 0x00003000:
      break;
    default:
      return false;  // DLC, saves, title updates, themes...
  }
  out.kind = PathKind::kContainer;
  out.exe = path;
  out.content_type = type;
  out.title_id = m.execution_info.title_id;
  std::string name = Trim(xe::to_utf8_lossy(m.display_name(xe::XLanguage::kEnglish)));
  if (name.empty()) name = Trim(xe::to_utf8_lossy(m.title_name()));
  out.name = name;
  return true;
}

PathInfo Classify(const std::string& path) {
  PathInfo out;
  struct stat st {};
  if (stat(path.c_str(), &st) != 0) return out;
  const size_t slash = path.find_last_of('/');
  const std::string base = slash == std::string::npos ? path : path.substr(slash + 1);
  if (!S_ISDIR(st.st_mode)) {
    if (IsDiscImage(base)) {  // XPS360 zar: .iso or .zar
      out.kind = PathKind::kIso;
      out.exe = path;
      out.discs = 1;
      out.name = CleanName(base);
      out.install = Lower(base).find("install") != std::string::npos;
      return out;
    }
    if (base.find('.') == std::string::npos && ReadPackage(path, out)) return out;
    return out;  // kNone
  }
  out.kind = PathKind::kFolder;
  out.name = base;
  if (access((path + "/default.xex").c_str(), F_OK) == 0) {
    out.kind = PathKind::kXexFolder;
    out.exe = path + "/default.xex";
    out.name = CleanName(base);
    return out;
  }
  if (IsDriveRoot(path)) return out;
  const DirList list = ListDir(path, 400);
  // 5i: a folder of one game's disc images (and no folders of its own).
  {
    std::string group, play;
    int discs = 0;
    bool one = true;
    for (const std::string& f : list.files) {
      if (!IsDiscImage(f)) continue;  // XPS360 zar
      ++discs;
      if (Lower(f).find("install") != std::string::npos) continue;
      const std::string g = GroupName(f);
      if (group.empty()) group = g;
      one = one && g == group;
      if (play.empty() || f < play) play = f;
    }
    bool sub = false;
    for (const std::string& d : list.dirs) {
      if (!HasSuffixI(d, ".data")) sub = true;
    }
    if (discs && one && !play.empty() && !sub) {
      out.kind = PathKind::kDiscFolder;
      out.exe = path + "/" + play;
      out.discs = discs;
      out.name = CleanName(base);
      return out;
    }
  }
  // <TID>/<type>/<package>: the Content layout of Games on Demand / Arcade.
  // XPS360 xbla: also inside a game's own folder (games/Banjo-Kazooie/
  // 58410954/000D0000/<package>) and a package file in the folder: one game
  // (one title id) in it makes the folder that game.
  {
    PathInfo p;
    if (FindPackageIn(path, p) == 1) return p;
  }
  return out;
}

namespace {
// Full games first, then demos, then the rest (indie...).
int PackageRank(uint32_t type) {
  switch (type) {
    case 0x000D0000: case 0x00007000: case 0x00004000: case 0x000A0000:
      return 0;
    case 0x00080000:
      return 1;
    default:
      return 2;
  }
}
void FindPackagesIn(const std::string& dir, int depth, int& files, int& dirs,
                    std::vector<PathInfo>& found) {
  if (depth > 3 || files <= 0 || --dirs < 0) return;
  DirList list = ListDir(dir, 400);
  std::sort(list.files.begin(), list.files.end());
  std::sort(list.dirs.begin(), list.dirs.end());
  for (const std::string& f : list.files) {
    if (f.find('.') != std::string::npos) continue;  // packages have none
    if (--files < 0) return;
    PathInfo p;
    if (ReadPackage(dir + "/" + f, p)) found.push_back(p);
  }
  for (const std::string& d : list.dirs) {
    if (HasSuffixI(d, ".data")) continue;  // a Games on Demand package's data
    FindPackagesIn(dir + "/" + d, depth + 1, files, dirs, found);
  }
}
}  // namespace

int FindPackageIn(const std::string& dir, PathInfo& out) {
  std::vector<PathInfo> found;
  int files = 200, dirs = 64;  // a big folder of many things is not a game
  FindPackagesIn(dir, 0, files, dirs, found);
  if (found.empty()) return 0;
  std::stable_sort(found.begin(), found.end(), [](const PathInfo& a, const PathInfo& b) {
    return PackageRank(a.content_type) < PackageRank(b.content_type);
  });
  std::vector<uint32_t> ids;
  for (const PathInfo& p : found) {
    if (std::find(ids.begin(), ids.end(), p.title_id) == ids.end()) ids.push_back(p.title_id);
  }
  out = found[0];
  return int(ids.size());
}

std::string GamePackageIn(const std::string& dir) {
  PathInfo p;
  return FindPackageIn(dir, p) ? p.exe : std::string();
}

bool ReadPackageArt(const std::string& path, uint32_t* title_id, std::string* name,
                    std::vector<uint8_t>* png) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  auto header = xe::vfs::XContentContainerDevice::ReadContainerHeader(f);
  std::fclose(f);
  if (!header) return false;
  const auto& m = header->content_metadata;
  *title_id = m.execution_info.title_id;
  std::string n = Trim(xe::to_utf8_lossy(m.title_name()));
  if (n.empty()) n = Trim(xe::to_utf8_lossy(m.display_name(xe::XLanguage::kEnglish)));
  *name = n;
  // The title's icon (else the package's own); v1 headers have 0x4000 bytes
  // for each, v2 0x3D00 (the rest holds more language names).
  const uint32_t room = m.metadata_version >= 2 ? 0x3D00u : 0x4000u;
  auto take = [&](const uint8_t* p, uint32_t size) {
    if (!size || size > room || size < 8 || p[1] != 'P' || p[2] != 'N' || p[3] != 'G') {
      return false;
    }
    png->assign(p, p + size);
    return true;
  };
  if (!take(m.title_thumbnail, m.title_thumbnail_size)) {
    take(m.thumbnail, m.thumbnail_size);
  }
  return true;
}

std::string KeyForPath(const std::string& path) {
  const std::string games = std::string(kGames) + "/";
  if (path.rfind(games, 0) == 0) {
    const std::string rest = path.substr(games.size());
    return "games/" + rest.substr(0, rest.find('/'));
  }
  return path;
}

std::vector<LibraryEntry> LoadLibraryEntries() {
  std::vector<LibraryEntry> out;
  const std::string text = ReadSmallFile(kLibraryFile);
  size_t at = 0;
  while (at < text.size()) {
    size_t nl = text.find('\n', at);
    if (nl == std::string::npos) nl = text.size();
    const std::string line = Trim(text.substr(at, nl - at));
    at = nl + 1;
    if (line.empty() || line[0] == '#') continue;
    LibraryEntry e;
    const size_t t1 = line.find('\t');
    e.path = Trim(line.substr(0, t1));
    if (t1 != std::string::npos) {
      const size_t t2 = line.find('\t', t1 + 1);
      e.exe = Trim(line.substr(t1 + 1, t2 == std::string::npos ? std::string::npos : t2 - t1 - 1));
      if (t2 != std::string::npos) e.name = Trim(line.substr(t2 + 1));
    }
    while (e.path.size() > 1 && e.path.back() == '/') e.path.pop_back();
    if (!e.path.empty() && e.path[0] == '/') out.push_back(std::move(e));
  }
  return out;
}

std::vector<std::string> LoadHidden() {
  std::vector<std::string> out;
  const std::string text = ReadSmallFile(kHiddenFile);
  size_t at = 0;
  while (at < text.size()) {
    size_t nl = text.find('\n', at);
    if (nl == std::string::npos) nl = text.size();
    const std::string line = Trim(text.substr(at, nl - at));
    at = nl + 1;
    if (!line.empty() && line[0] != '#') out.push_back(line);
  }
  return out;
}

namespace {
bool SaveLibrary(const std::vector<LibraryEntry>& entries) {
  std::string text =
      "# XPS360 Add Games: games kept outside /data/xps360/games (path, boot "
      "file, name)\n";
  for (const LibraryEntry& e : entries) {
    std::string name = e.name;
    for (char& c : name) {
      if (c == '\t' || c == '\n' || c == '\r') c = ' ';
    }
    text += e.path + "\t" + e.exe + "\t" + name + "\n";
  }
  mkdir(kDir, 0777);
  return WriteSmallFile(kLibraryFile, text);
}
bool SaveHidden(const std::vector<std::string>& keys) {
  std::string text = "# XPS360: games of /data/xps360/games taken out of the library\n";
  for (const std::string& k : keys) text += k + "\n";
  mkdir(kDir, 0777);
  return WriteSmallFile(kHiddenFile, text);
}
}  // namespace

bool AddToLibrary(const std::string& path, const PathInfo& info, bool* already,
                  std::string* why) {
  std::lock_guard<std::mutex> lock(g_library_file_mutex);
  *already = false;
  if (!info.Game()) {
    *why = "That is not a game XPS360 can start.";
    return false;
  }
  std::string lib = info.LibraryPath(path);
  while (lib.size() > 1 && lib.back() == '/') lib.pop_back();
  const std::string key = KeyForPath(lib);
  if (key.rfind("games/", 0) == 0) {
    // In the games folder: listed by itself (unless taken out).
    std::vector<std::string> hidden = LoadHidden();
    auto it = std::find(hidden.begin(), hidden.end(), key);
    bool shown_again = false;
    if (it != hidden.end()) {
      hidden.erase(it);
      XELOGI("XPS360 ui8: {} shown again", key);
      if (!SaveHidden(hidden)) {
        *why = "Could not write " + std::string(kHiddenFile);
        return false;
      }
      shown_again = true;
    }
    // XPS360 xbla: "already" only when the games folder scan really lists
    // it; a folder its rules miss is kept in library.txt like any other.
    if (ListedByGamesScan(key.substr(6))) {
      *already = !shown_again;
      return true;
    }
    XELOGI("XPS360 xbla: {} is not listed by the games folder rules - kept in "
           "the library list", key);
  }
  std::vector<LibraryEntry> entries = LoadLibraryEntries();
  for (const LibraryEntry& e : entries) {
    if (e.path == lib) {
      *already = true;
      return true;
    }
  }
  entries.push_back({lib, info.exe, info.name});
  if (!SaveLibrary(entries)) {
    *why = "Could not write " + std::string(kLibraryFile);
    return false;
  }
  XELOGI("XPS360 ui8: added {} (boot {}, '{}')", lib, info.exe, info.name);
  return true;
}

bool RemoveFromLibrary(const std::string& key, std::string* why) {
  std::lock_guard<std::mutex> lock(g_library_file_mutex);
  if (key.rfind("games/", 0) == 0) {
    std::vector<std::string> hidden = LoadHidden();
    if (std::find(hidden.begin(), hidden.end(), key) == hidden.end()) hidden.push_back(key);
    if (!SaveHidden(hidden)) {
      *why = "Could not write " + std::string(kHiddenFile);
      return false;
    }
    XELOGI("XPS360 ui8: {} taken out of the library (files stay)", key);
    return true;
  }
  std::vector<LibraryEntry> entries = LoadLibraryEntries();
  const size_t before = entries.size();
  entries.erase(std::remove_if(entries.begin(), entries.end(),
                               [&](const LibraryEntry& e) { return e.path == key; }),
                entries.end());
  if (entries.size() == before) {
    *why = "It is not in the library list.";
    return false;
  }
  if (!SaveLibrary(entries)) {
    *why = "Could not write " + std::string(kLibraryFile);
    return false;
  }
  XELOGI("XPS360 ui8: {} taken out of the library (files stay)", key);
  return true;
}

std::vector<FoundGame> FindGames(const std::string& start,
                                 std::atomic<int>* progress,
                                 const std::atomic<bool>* stop) {
  std::vector<FoundGame> found;
  int visited = 0;
  std::function<void(const std::string&, int)> walk = [&](const std::string& dir,
                                                         int depth) {
    if ((stop && stop->load()) || depth > 8 || visited > 20000) return;
    ++visited;
    // XPS360's own folder: its games are listed already, the rest is caches.
    if (dir == kRoot) return;
    if (depth > 0 || !IsDriveRoot(dir)) {
      const PathInfo self = Classify(dir);
      if (self.kind == PathKind::kXexFolder ||
          (self.kind == PathKind::kDiscFolder && (depth > 0 || self.discs > 1)) ||
          (self.kind == PathKind::kContainer && depth > 0)) {
        found.push_back({dir, self});
        if (progress) progress->store(int(found.size()));
        return;
      }
    }
    DirList list = ListDir(dir);
    std::sort(list.files.begin(), list.files.end());
    std::sort(list.dirs.begin(), list.dirs.end());
    // Loose discs: one game per disc set (its first play disc).
    std::map<std::string, std::string> groups;
    int checked = 0;
    for (const std::string& f : list.files) {
      const std::string p = dir + "/" + f;
      if (IsDiscImage(f)) {  // XPS360 zar
        if (Lower(f).find("install") != std::string::npos) continue;
        const std::string g = GroupName(f);
        if (!groups.count(g)) groups[g] = f;
      } else if (f.find('.') == std::string::npos && checked < 400) {
        ++checked;
        PathInfo info;
        if (ReadPackage(p, info)) {
          found.push_back({p, info});
          if (progress) progress->store(int(found.size()));
        }
      }
    }
    for (const auto& [g, f] : groups) {
      PathInfo info;
      info.kind = PathKind::kIso;
      info.exe = dir + "/" + f;
      info.discs = 1;
      info.name = CleanName(f);
      found.push_back({info.exe, info});
      if (progress) progress->store(int(found.size()));
    }
    for (const std::string& d : list.dirs) {
      if (HasSuffixI(d, ".data")) continue;  // a package's data
      walk(dir + "/" + d, depth + 1);
    }
  };
  std::string dir = start;
  while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
  if (dir == kRoot || dir.rfind(std::string(kRoot) + "/", 0) == 0) return found;
  walk(dir, 0);
  return found;
}

std::string DriveName(const std::string& path, std::string* drive_root) {
  auto num = [&](size_t at) {
    size_t e = at;
    while (e < path.size() && std::isdigit(static_cast<unsigned char>(path[e]))) ++e;
    return e;
  };
  if (path.rfind("/mnt/usb", 0) == 0) {
    const size_t e = num(8);
    if (drive_root) *drive_root = path.substr(0, e);
    return xps360::xui::i18n::TF("USB drive {}", std::atoi(path.c_str() + 8) + 1);  // XPS360 lang
  }
  if (path.rfind("/mnt/ext", 0) == 0) {
    const size_t e = num(8);
    if (drive_root) *drive_root = path.substr(0, e);
    return xps360::xui::i18n::TF("Extended storage {}", std::atoi(path.c_str() + 8) + 1);
  }
  if (drive_root) *drive_root = "/data";
  return xps360::xui::i18n::T("Internal storage");
}

}  // namespace xps360::launcher
