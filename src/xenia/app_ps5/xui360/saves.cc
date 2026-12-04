/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 saves (sm): the save manager's data. See saves.h.                    *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/saves.h"
#include "xenia/app_ps5/xui360/i18n.h"  // XPS360 lang

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>

#ifdef XPS360_SAVES_HOST_TEST
#define SLOG(...) (std::printf("[saves] "), std::printf(__VA_ARGS__), std::printf("\n"))
#else
#include "xenia/app_ps5/xui360/freespace.h"
#include "xenia/base/logging.h"
#define SLOG(...)                                                \
  do {                                                           \
    char slog_buf_[600];                                         \
    std::snprintf(slog_buf_, sizeof(slog_buf_), __VA_ARGS__);    \
    XELOGI("XPS360 sm: {}", slog_buf_);                          \
  } while (0)
#endif

namespace xps360::xui::saves {

using i18n::TF;  // XPS360 lang

namespace {

std::mutex g_roots_mutex;
std::mutex g_work_mutex;  // one backup / copy / restore / delete at a time
Roots g_roots;

constexpr const char* kShared = "0000000000000000";
constexpr const char* kProfileTitle = "FFFE07D1";
constexpr const char* kSaveType = "00000001";
constexpr const char* kThumbName = "__thumbnail.png";
constexpr const char* kTmpDir = ".xps360-tmp";
constexpr uint64_t kSpare = 32ull << 20;  // left free after a copy

uint32_t Be32(const uint8_t* p) {
  return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
}

// UTF-16BE (zero ended, at most |chars|) -> UTF-8, ends trimmed.
std::string Utf16Be(const uint8_t* p, size_t chars) {
  std::string out;
  for (size_t i = 0; i < chars; ++i) {
    uint32_t c = (uint32_t(p[i * 2]) << 8) | p[i * 2 + 1];
    if (!c) break;
    if (c >= 0xD800 && c < 0xDC00 && i + 1 < chars) {
      const uint32_t d = (uint32_t(p[i * 2 + 2]) << 8) | p[i * 2 + 3];
      if (d >= 0xDC00 && d < 0xE000) {
        c = 0x10000 + ((c - 0xD800) << 10) + (d - 0xDC00);
        ++i;
      }
    }
    if (c < 0x20) c = ' ';
    if (c < 0x80) {
      out += char(c);
    } else if (c < 0x800) {
      out += char(0xC0 | (c >> 6));
      out += char(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
      out += char(0xE0 | (c >> 12));
      out += char(0x80 | ((c >> 6) & 0x3F));
      out += char(0x80 | (c & 0x3F));
    } else {
      out += char(0xF0 | (c >> 18));
      out += char(0x80 | ((c >> 12) & 0x3F));
      out += char(0x80 | ((c >> 6) & 0x3F));
      out += char(0x80 | (c & 0x3F));
    }
  }
  while (!out.empty() && uint8_t(out.back()) <= ' ') out.pop_back();
  size_t a = 0;
  while (a < out.size() && uint8_t(out[a]) <= ' ') ++a;
  return out.substr(a);
}

// stat, not lstat (ui6: lstat found nothing on the console).
bool IsDir(const std::string& p) {
  struct stat st {};
  return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}
bool IsFile(const std::string& p) {
  struct stat st {};
  return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}
bool Exists(const std::string& p) {
  struct stat st {};
  return stat(p.c_str(), &st) == 0;
}

std::vector<std::string> Names(const std::string& dir) {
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

bool IsHex(const std::string& s, size_t n) {
  if (s.size() != n) return false;
  for (char c : s) {
    if (!std::isxdigit(static_cast<unsigned char>(c))) return false;
  }
  return true;
}

std::string Hex8(uint32_t v) {
  char b[16];
  std::snprintf(b, sizeof(b), "%08X", v);
  return b;
}

std::string ReadFile(const std::string& path, size_t max) {
  std::string out;
  if (FILE* f = std::fopen(path.c_str(), "rb")) {
    char buf[65536];
    size_t n;
    while (out.size() < max && (n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
      out.append(buf, std::min(n, max - out.size()));
    }
    std::fclose(f);
  }
  return out;
}

struct Tree {
  uint64_t bytes = 0;
  int64_t newest = 0;
  int files = 0;
};
void Walk(const std::string& path, Tree* t) {
  struct stat st {};
  if (stat(path.c_str(), &st) != 0) return;
  if (S_ISDIR(st.st_mode)) {
    for (const auto& n : Names(path)) Walk(path + "/" + n, t);
    return;
  }
  t->bytes += uint64_t(st.st_size);
  t->newest = std::max<int64_t>(t->newest, int64_t(st.st_mtime));
  ++t->files;
}

bool MakeDirs(const std::string& path) {
  for (size_t at = 1; at <= path.size(); ++at) {
    if (at == path.size() || path[at] == '/') {
      const std::string part = path.substr(0, at);
      if (!IsDir(part) && mkdir(part.c_str(), 0777) != 0 && errno != EEXIST) return false;
    }
  }
  return IsDir(path);
}

bool CopyFile(const std::string& src, const std::string& dst) {
  FILE* in = std::fopen(src.c_str(), "rb");
  if (!in) return false;
  FILE* out = std::fopen(dst.c_str(), "wb");
  if (!out) {
    std::fclose(in);
    return false;
  }
  std::unique_ptr<char[]> buf(new char[1 << 20]);
  bool ok = true;
  size_t n;
  while ((n = std::fread(buf.get(), 1, 1 << 20, in)) > 0) {
    if (std::fwrite(buf.get(), 1, n, out) != n) {
      ok = false;
      break;
    }
  }
  ok &= !std::ferror(in);
  std::fclose(in);
  ok &= std::fclose(out) == 0;
  return ok;
}

bool CopyTree(const std::string& src, const std::string& dst) {
  if (IsDir(src)) {
    if (!MakeDirs(dst)) return false;
    bool ok = true;
    for (const auto& n : Names(src)) ok &= CopyTree(src + "/" + n, dst + "/" + n);
    return ok;
  }
  return CopyFile(src, dst);
}

bool RemoveTree(const std::string& path) {
  struct stat st {};
  if (stat(path.c_str(), &st) != 0) return true;
  if (S_ISDIR(st.st_mode)) {
    bool ok = true;
    for (const auto& n : Names(path)) ok &= RemoveTree(path + "/" + n);
    return rmdir(path.c_str()) == 0 && ok;
  }
  return std::remove(path.c_str()) == 0;
}

// Empty folders from |path| up to (not including) |stop|.
void PruneUp(std::string path, const std::string& stop) {
  while (path.size() > stop.size() && path.compare(0, stop.size(), stop) == 0) {
    if (rmdir(path.c_str()) != 0) return;
    path = path.substr(0, path.find_last_of('/'));
  }
}

bool Under(const std::string& path, const std::string& root) {
  return path.size() > root.size() + 1 && path.compare(0, root.size(), root) == 0 &&
         path[root.size()] == '/' && path.find("/../") == std::string::npos;
}

// The display name (and, from a canary-style header, its picture).
void ReadHeader(const std::string& path, std::string* display, std::string* thumb) {
  const std::string d = ReadFile(path, 0x9800);
  const auto* p = reinterpret_cast<const uint8_t*>(d.data());
  if (d.size() >= 4 && (d.compare(0, 4, "CON ") == 0 || d.compare(0, 4, "LIVE") == 0 ||
                        d.compare(0, 4, "PIRS") == 0)) {
    if (d.size() >= 0x411 + 0x100 && display) *display = Utf16Be(p + 0x411, 128);
    if (thumb && d.size() >= 0x171A) {
      const uint32_t n = Be32(p + 0x1712);
      if (n > 0 && n <= 0x4000 && d.size() >= 0x171A + n) *thumb = d.substr(0x171A, n);
    }
    return;
  }
  // XCONTENT_AGGREGATE_DATA: device id, content type, display name at 0x8.
  if (d.size() >= 0x134 && display) *display = Utf16Be(p + 8, 128);
}

Save MakeSave(const std::string& root, uint64_t xuid, uint32_t tid,
              const std::string& name, const std::string& stamp) {
  Save s;
  s.xuid = xuid;
  s.title_id = tid;
  s.name = name;
  s.stamp = stamp;
  const std::string base = root + "/" + XuidText(xuid) + "/" + Hex8(tid);
  s.path = base + "/" + kSaveType + "/" + name;
  const std::string h = base + "/Headers/" + kSaveType + "/" + name + ".header";
  if (IsFile(h)) s.header = h;
  Tree t;
  Walk(s.path, &t);
  s.bytes = t.bytes;
  s.mtime = t.newest;
  if (!s.header.empty()) {
    struct stat st {};
    if (stat(s.header.c_str(), &st) == 0) s.bytes += uint64_t(st.st_size);
    ReadHeader(s.header, &s.display, nullptr);
  }
  return s;
}

// The saves under |root| (content/ or one backup's date folder).
void Scan(const std::string& root, const std::string& stamp, uint32_t only,
          uint64_t only_xuid, const std::string& only_name, std::vector<Save>* out) {
  for (const auto& x : Names(root)) {
    if (!IsHex(x, 16) || x == kShared) continue;
    const uint64_t xuid = std::strtoull(x.c_str(), nullptr, 16);
    if (only_xuid && xuid != only_xuid) continue;
    for (const auto& t : Names(root + "/" + x)) {
      if (!IsHex(t, 8) || t == kProfileTitle) continue;
      const uint32_t tid = uint32_t(std::strtoul(t.c_str(), nullptr, 16));
      if (only && tid != only) continue;
      const std::string dir = root + "/" + x + "/" + t + "/" + kSaveType;
      for (const auto& n : Names(dir)) {
        if (n.compare(0, 7, ".xps360") == 0) continue;
        if (!only_name.empty() && n != only_name) continue;
        if (!IsDir(dir + "/" + n)) continue;
        out->push_back(MakeSave(root, xuid, tid, n, stamp));
      }
    }
  }
}

// Names of the titles: the profiles' dashboard GPDs (namespace 4 = title
// entries, the name at 0x28), then the title cache and the art details.
std::map<uint32_t, std::string> TitleNames() {
  std::map<uint32_t, std::string> names;
  const Roots r = GetRoots();
  for (const auto& x : Names(r.content)) {
    if (!IsHex(x, 16) || x == kShared) continue;
    const std::string gpd = ReadFile(
        r.content + "/" + x + "/FFFE07D1/00010000/" + x + "/FFFE07D1.gpd", 8u << 20);
    if (gpd.size() < 24 || gpd.compare(0, 4, "XDBF") != 0) continue;
    const auto* p = reinterpret_cast<const uint8_t*>(gpd.data());
    const uint32_t etl = Be32(p + 8), ec = Be32(p + 12), ftl = Be32(p + 16);
    const uint64_t base = 24ull + uint64_t(etl) * 18 + uint64_t(ftl) * 8;
    for (uint32_t i = 0; i < ec && i < etl && 24 + (i + 1) * 18 <= gpd.size(); ++i) {
      const uint8_t* e = p + 24 + i * 18;
      if (((e[0] << 8) | e[1]) != 4) continue;
      const uint32_t tid = Be32(e + 6);  // the low half of the 64-bit id
      const uint64_t off = base + Be32(e + 10), len = Be32(e + 14);
      if (len <= 0x28 || off + len > gpd.size()) continue;
      const std::string n = Utf16Be(p + off + 0x28, size_t((len - 0x28) / 2));
      if (!n.empty() && !names.count(tid)) names[tid] = n;
    }
  }
  // launcher/titles.txt: exe_path \t size \t mtime \t title id \t name
  const std::string cache = ReadFile(r.launcher + "/titles.txt", 4u << 20);
  for (size_t at = 0; at < cache.size();) {
    size_t nl = cache.find('\n', at);
    if (nl == std::string::npos) nl = cache.size();
    const std::string line = cache.substr(at, nl - at);
    at = nl + 1;
    std::vector<std::string> f;
    for (size_t a = 0;;) {
      const size_t tab = line.find('\t', a);
      f.push_back(line.substr(a, tab == std::string::npos ? std::string::npos : tab - a));
      if (tab == std::string::npos) break;
      a = tab + 1;
    }
    if (f.size() < 5 || !IsHex(f[3], 8) || f[4].empty()) continue;
    const uint32_t tid = uint32_t(std::strtoul(f[3].c_str(), nullptr, 16));
    if (tid && !names.count(tid)) names[tid] = f[4];
  }
  return names;
}

std::string ArtTitle(uint32_t tid) {
  char dir[32];
  std::snprintf(dir, sizeof(dir), "/art/%08x/meta.json", tid);
  const std::string j = ReadFile(GetRoots().launcher + dir, 1 << 20);
  const size_t a = j.find("\"title\":\"");
  if (a == std::string::npos) return {};
  const size_t b = j.find('"', a + 9);
  return b == std::string::npos ? std::string() : j.substr(a + 9, b - a - 9);
}

std::string NewStamp(const std::string& root) {
  const std::time_t now = std::time(nullptr);
  std::tm tmv{};
  localtime_r(&now, &tmv);
  char b[40];
  std::strftime(b, sizeof(b), "%Y-%m-%d_%H%M%S", &tmv);
  std::string s = b;
  for (int i = 2; Exists(root + "/" + s); ++i) s = std::string(b) + "_" + std::to_string(i);
  return s;
}

bool Room(const std::string& path, uint64_t need, std::string* report) {
#ifndef XPS360_SAVES_HOST_TEST
  const int64_t free = freespace::FreeBytes(path);
  if (free >= 0 && uint64_t(free) < need + kSpare) {
    *report = TF("Not enough free space: {} needed, {} free.", SizeText(need),
                 SizeText(uint64_t(free)));
    return false;
  }
#else
  (void)path;
  (void)need;
  (void)report;
#endif
  return true;
}

// Copies a save (folder + header) under |root| in the content layout.
bool CopySave(const Save& s, const std::string& root, std::string* report) {
  const std::string base = root + "/" + XuidText(s.xuid) + "/" + Hex8(s.title_id);
  const std::string dst = base + "/" + kSaveType + "/" + s.name;
  const std::string hdir = base + "/Headers/" + kSaveType;
  if (!MakeDirs(base + "/" + kSaveType) || !CopyTree(s.path, dst)) {
    *report = TF("Could not write {} ({}).", dst, std::strerror(errno));
    return false;
  }
  if (!s.header.empty() &&
      (!MakeDirs(hdir) || !CopyFile(s.header, hdir + "/" + s.name + ".header"))) {
    *report = TF("Could not write the save's header in {}.", hdir);
    return false;
  }
  Tree a, b;
  Walk(s.path, &a);
  Walk(dst, &b);
  if (a.bytes != b.bytes || a.files != b.files) {
    *report = TF("The copy is not complete ({} of {}).", SizeText(b.bytes), SizeText(a.bytes));
    return false;
  }
  return true;
}

}  // namespace

const Roots& GetRoots() {
  std::lock_guard<std::mutex> lock(g_roots_mutex);
  return g_roots;
}
void SetRoots(const Roots& r) {
  std::lock_guard<std::mutex> lock(g_roots_mutex);
  g_roots = r;
}

std::string XuidText(uint64_t xuid) {
  char b[24];
  std::snprintf(b, sizeof(b), "%016llX", static_cast<unsigned long long>(xuid));
  return b;
}

std::string SizeText(uint64_t bytes) {
  char b[32];
  if (bytes < 1024) {
    return TF("{} bytes", static_cast<unsigned long long>(bytes));
  } else if (bytes < (1ull << 20)) {
    std::snprintf(b, sizeof(b), "%.0f KB", double(bytes) / 1024.0);
  } else if (bytes < (1ull << 30)) {
    std::snprintf(b, sizeof(b), "%.1f MB", double(bytes) / double(1 << 20));
  } else {
    std::snprintf(b, sizeof(b), "%.2f GB", double(bytes) / double(1ull << 30));
  }
  return b;
}

std::string DateText(int64_t when) {
  if (when <= 0) return {};
  const std::time_t t = std::time_t(when);
  std::tm tmv{};
  localtime_r(&t, &tmv);
  char b[48];
  // XPS360 lang: English as before; other languages a numeric date.
  if (i18n::Current() != i18n::kEnglish) {
    std::strftime(b, sizeof(b), "%Y-%m-%d, %H:%M", &tmv);
    return b;
  }
  std::strftime(b, sizeof(b), "%d %b %Y, %H:%M", &tmv);
  return b[0] == '0' ? std::string(b + 1) : std::string(b);
}

std::string StampText(const std::string& stamp) {
  int y = 0, mo = 0, d = 0, h = 0, mi = 0, s = 0;
  if (std::sscanf(stamp.c_str(), "%4d-%2d-%2d_%2d%2d%2d", &y, &mo, &d, &h, &mi, &s) != 6) {
    return stamp;
  }
  static const char* const kMon[12] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
  char b[48];
  if (i18n::Current() != i18n::kEnglish) {  // XPS360 lang: numeric
    std::snprintf(b, sizeof(b), "%04d-%02d-%02d, %02d:%02d", y, mo, d, h, mi);
    return b;
  }
  std::snprintf(b, sizeof(b), "%d %s %d, %02d:%02d", d, kMon[std::clamp(mo, 1, 12) - 1], y, h,
                mi);
  return b;
}

std::vector<GameSaves> List(uint32_t only) {
  const Roots r = GetRoots();
  std::vector<Save> all;
  Scan(r.content, "", only, 0, "", &all);
  std::map<uint32_t, GameSaves> by;
  for (auto& s : all) {
    GameSaves& g = by[s.title_id];
    g.title_id = s.title_id;
    g.bytes += s.bytes;
    g.newest = std::max(g.newest, s.mtime);
    if (std::find(g.xuids.begin(), g.xuids.end(), s.xuid) == g.xuids.end()) {
      g.xuids.push_back(s.xuid);
    }
    g.saves.push_back(std::move(s));
  }
  std::vector<GameSaves> out;
  const auto names = by.empty() ? std::map<uint32_t, std::string>() : TitleNames();
  for (auto& [tid, g] : by) {
    auto it = names.find(tid);
    g.name = it != names.end() ? it->second : ArtTitle(tid);
    std::stable_sort(g.saves.begin(), g.saves.end(), [](const Save& a, const Save& b) {
      if (a.xuid != b.xuid) return a.xuid < b.xuid;
      return a.mtime > b.mtime;
    });
    out.push_back(std::move(g));
  }
  std::stable_sort(out.begin(), out.end(), [](const GameSaves& a, const GameSaves& b) {
    return a.bytes > b.bytes;
  });
  return out;
}

std::string TitleName(uint32_t title_id) {
  const auto names = TitleNames();
  auto it = names.find(title_id);
  return it != names.end() ? it->second : ArtTitle(title_id);
}

std::string Thumbnail(const Save& s) {
  std::string png = ReadFile(s.path + "/" + kThumbName, 1 << 20);
  if (!png.empty()) return png;
  if (!s.header.empty()) ReadHeader(s.header, nullptr, &png);
  return png;
}

std::string GameIcon(uint32_t title_id) {
  const Roots r = GetRoots();
  std::string d = ReadFile(r.launcher + "/icons/" + Hex8(title_id) + ".png", 1 << 20);
  if (!d.empty()) return d;
  char rel[48];
  std::snprintf(rel, sizeof(rel), "/art/%08x/icon.png", title_id);
  return ReadFile(r.launcher + rel, 2 << 20);
}

std::vector<Save> Backups(uint32_t title_id, uint64_t xuid, const std::string& name) {
  const Roots r = GetRoots();
  std::vector<Save> out;
  for (const auto& stamp : Names(r.backups)) {
    if (!IsDir(r.backups + "/" + stamp)) continue;
    Scan(r.backups + "/" + stamp, stamp, title_id, xuid, name, &out);
  }
  std::stable_sort(out.begin(), out.end(),
                   [](const Save& a, const Save& b) { return a.stamp > b.stamp; });
  return out;
}

std::vector<Drive> Drives() {
  const Roots r = GetRoots();
  std::vector<Drive> out;
  auto has_entries = [](const std::string& p) {
    bool any = false;
    if (DIR* d = opendir(p.c_str())) {
      while (dirent* e = readdir(d)) {
        if (std::strcmp(e->d_name, ".") && std::strcmp(e->d_name, "..")) {
          any = true;
          break;
        }
      }
      closedir(d);
    }
    return any;
  };
  auto name_of = [](const std::string& p) {
    const size_t at = p.find_last_not_of("0123456789");
    const int n = std::atoi(p.c_str() + at + 1) + 1;
    return (p.find("/ext") != std::string::npos ? "Extended storage " : "USB drive ") +
           std::to_string(n);
  };
  if (!r.drives.empty()) {
    for (const auto& p : r.drives) {
      if (IsDir(p)) out.push_back({name_of(p), p});
    }
    return out;
  }
  std::vector<std::string> paths;
#ifndef XPS360_SAVES_HOST_TEST
  // The mount table (Add Games' drive list): an empty drive counts too.
  for (const auto& d : freespace::Drives()) {
    if (d.path != "/data") paths.push_back(d.path);
  }
#endif
  // Add Games' own test: a drive with something on it.
  for (int i = 0; i < 8; ++i) {
    const std::string p = "/mnt/usb" + std::to_string(i);
    if (has_entries(p) && std::find(paths.begin(), paths.end(), p) == paths.end()) {
      paths.push_back(p);
    }
  }
  for (int i = 0; i < 2; ++i) {
    const std::string p = "/mnt/ext" + std::to_string(i);
    if (has_entries(p) && std::find(paths.begin(), paths.end(), p) == paths.end()) {
      paths.push_back(p);
    }
  }
  std::sort(paths.begin(), paths.end(), [](const std::string& a, const std::string& b) {
    const bool ua = a.find("/usb") != std::string::npos, ub = b.find("/usb") != std::string::npos;
    return ua != ub ? ua : a < b;
  });
  for (const auto& p : paths) out.push_back({name_of(p), p});
  return out;
}

bool Backup(const Save& s, std::string* report) {
  std::lock_guard<std::mutex> lock(g_work_mutex);
  const Roots r = GetRoots();
  if (!s.stamp.empty() || !Under(s.path, r.content) || !IsDir(s.path)) {
    *report = "This save is not on the console any more.";
    return false;
  }
  if (!MakeDirs(r.backups)) {
    *report = TF("Could not make {}.", r.backups);
    return false;
  }
  if (!Room(r.backups, s.bytes, report)) return false;
  const std::string stamp = NewStamp(r.backups);
  const std::string root = r.backups + "/" + stamp;
  if (!CopySave(s, root, report)) {
    RemoveTree(root);
    SLOG("backup of %s FAILED: %s", s.path.c_str(), report->c_str());
    return false;
  }
  *report = TF("{} ({}) is backed up in {}.", s.Shown(), SizeText(s.bytes), root);
  SLOG("backup %s -> %s (%llu bytes)", s.path.c_str(), root.c_str(),
       static_cast<unsigned long long>(s.bytes));
  return true;
}

bool CopyTo(const Save& s, const std::string& drive, std::string* report) {
  std::lock_guard<std::mutex> lock(g_work_mutex);
  if (!IsDir(s.path)) {
    *report = "This save is not on the console any more.";
    return false;
  }
  if (!IsDir(drive)) {
    *report = TF("The drive {} is not connected.", drive);
    return false;
  }
  if (!Room(drive, s.bytes, report)) return false;
  const std::string dir = drive + "/XPS360/save-backups";
  if (!MakeDirs(dir)) {
    *report = TF("Could not write to {} ({}). Is the drive read-only?", drive,
                 std::strerror(errno));
    return false;
  }
  const std::string root = dir + "/" + NewStamp(dir);
  if (!CopySave(s, root, report)) {
    RemoveTree(root);
    SLOG("copy of %s to %s FAILED: %s", s.path.c_str(), drive.c_str(), report->c_str());
    return false;
  }
  *report = TF("{} ({}) is copied to {}.", s.Shown(), SizeText(s.bytes), root);
  SLOG("copy %s -> %s", s.path.c_str(), root.c_str());
  return true;
}

bool Restore(const Save& b, std::string* report) {
  std::lock_guard<std::mutex> lock(g_work_mutex);
  const Roots r = GetRoots();
  if (b.stamp.empty() || !Under(b.path, r.backups) || !IsDir(b.path)) {
    *report = "The backup is not there any more.";
    return false;
  }
  const std::string base = r.content + "/" + XuidText(b.xuid) + "/" + Hex8(b.title_id);
  const std::string tmp = base + "/" + kTmpDir;
  const std::string dst = base + "/" + kSaveType + "/" + b.name;
  const std::string fresh = tmp + "/" + b.name + ".new", old = tmp + "/" + b.name + ".old";
  if (!MakeDirs(tmp) || !MakeDirs(base + "/" + kSaveType)) {
    *report = TF("Could not write to {}.", base);
    return false;
  }
  if (!Room(r.content, b.bytes, report)) return false;
  RemoveTree(fresh);
  RemoveTree(old);
  Tree want, got;
  Walk(b.path, &want);
  if (!CopyTree(b.path, fresh) || (Walk(fresh, &got), got.bytes != want.bytes) ||
      got.files != want.files) {
    RemoveTree(fresh);
    rmdir(tmp.c_str());
    *report = TF("The backup could not be copied back ({}). The save on the console is "
                 "unchanged.",
                 std::strerror(errno));
    SLOG("restore %s FAILED (copy)", b.path.c_str());
    return false;
  }
  const bool had = Exists(dst);
  if (had && std::rename(dst.c_str(), old.c_str()) != 0) {
    RemoveTree(fresh);
    rmdir(tmp.c_str());
    *report = "The save on the console could not be moved aside; it is unchanged.";
    return false;
  }
  if (std::rename(fresh.c_str(), dst.c_str()) != 0) {
    if (had) std::rename(old.c_str(), dst.c_str());
    RemoveTree(fresh);
    rmdir(tmp.c_str());
    *report = "The backup could not be put in place; the save is unchanged.";
    return false;
  }
  RemoveTree(old);
  rmdir(tmp.c_str());
  if (!b.header.empty()) {
    const std::string hdir = base + "/Headers/" + kSaveType;
    const std::string h = hdir + "/" + b.name + ".header";
    if (MakeDirs(hdir) && CopyFile(b.header, h + ".new")) std::rename((h + ".new").c_str(), h.c_str());
  }
  *report = had ? TF("{} from the backup of {} is back on the console (the save that was "
                     "there is replaced).",
                     b.Shown(), StampText(b.stamp))
                : TF("{} from the backup of {} is back on the console.", b.Shown(),
                     StampText(b.stamp));
  SLOG("restore %s -> %s (%s)", b.path.c_str(), dst.c_str(), had ? "replaced" : "new");
  return true;
}

bool Delete(const Save& s, std::string* report) {
  std::lock_guard<std::mutex> lock(g_work_mutex);
  const Roots r = GetRoots();
  if (!s.stamp.empty() || !Under(s.path, r.content) || s.xuid == 0) {
    *report = "Not a save on the console.";
    return false;
  }
  const bool ok = RemoveTree(s.path);
  if (!s.header.empty() && Under(s.header, r.content)) std::remove(s.header.c_str());
  *report = ok ? TF("{} is deleted.", s.Shown()) : "The save could not be deleted completely.";
  SLOG("delete %s (%s)", s.path.c_str(), ok ? "ok" : "FAILED");
  return ok;
}

bool DeleteBackup(const Save& b, std::string* report) {
  std::lock_guard<std::mutex> lock(g_work_mutex);
  const Roots r = GetRoots();
  if (b.stamp.empty() || !Under(b.path, r.backups)) {
    *report = "Not a backup.";
    return false;
  }
  const bool ok = RemoveTree(b.path);
  if (!b.header.empty() && Under(b.header, r.backups)) {
    std::remove(b.header.c_str());
    PruneUp(b.header.substr(0, b.header.find_last_of('/')), r.backups);
  }
  PruneUp(b.path.substr(0, b.path.find_last_of('/')), r.backups);
  *report = ok ? TF("The backup of {} is deleted.", StampText(b.stamp))
               : "The backup could not be deleted completely.";
  SLOG("delete backup %s (%s)", b.path.c_str(), ok ? "ok" : "FAILED");
  return ok;
}

}  // namespace xps360::xui::saves
