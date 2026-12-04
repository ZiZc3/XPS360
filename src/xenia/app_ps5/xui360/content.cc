/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 content (ui9): DLC + title updates. See content.h.                   *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/content.h"
#include "xenia/app_ps5/xui360/i18n.h"  // XPS360 lang

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>

#ifdef XPS360_CONTENT_HOST_TEST
#define CLOG(...) (std::printf("[content] "), std::printf(__VA_ARGS__), std::printf("\n"))
#else
#include "xenia/app_ps5/xui360/freespace.h"  // XPS360 uifix1
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
DEFINE_bool(ps5_content_drop_install, true,
            "XPS360 ui9: Play first moves the game's title updates / DLC from "
            "/data/xps360/content-drop/ (or its <TITLEID> sub-folder) into the "
            "content folders; a name already installed is left there. Nothing "
            "happens while the drop folder is empty.",
            "XPS360");
#define CLOG(...)                                       \
  do {                                                  \
    char clog_buf_[512];                                \
    std::snprintf(clog_buf_, sizeof(clog_buf_), __VA_ARGS__); \
    XELOGI("XPS360 ui9 content: {}", clog_buf_);        \
  } while (0)
#endif

namespace xps360::xui::content {

using i18n::TF;  // XPS360 lang

namespace {

std::mutex g_mutex;  // roots + every move / install (one at a time)
Roots g_roots;
// XPS360 gkb: the drop folder exists from the app's start (a test cleanup
// deleted it once and the user could not find where to put a TU / DLC).
[[maybe_unused]] const bool g_drop_made = [] {
  mkdir("/data/xps360", 0777);
  mkdir("/data/xps360/content-drop", 0777);
  return true;
}();

constexpr const char* kShared = "0000000000000000";
constexpr size_t kHeaderRead = 0x1800;

uint32_t Be32(const uint8_t* p) {
  return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
}
uint64_t Be64(const uint8_t* p) { return (uint64_t(Be32(p)) << 32) | Be32(p + 4); }

// UTF-16BE (zero ended, at most |chars|) -> UTF-8.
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
  // Trim spaces / control characters at the ends.
  while (!out.empty() && uint8_t(out.back()) <= ' ') out.pop_back();
  size_t a = 0;
  while (a < out.size() && uint8_t(out[a]) <= ' ') ++a;
  return out.substr(a);
}

bool StatPath(const std::string& p, struct stat* st) { return stat(p.c_str(), st) == 0; }
bool Exists(const std::string& p) {
  struct stat st {};
  return StatPath(p, &st);
}
bool IsDir(const std::string& p) {
  struct stat st {};
  return StatPath(p, &st) && S_ISDIR(st.st_mode);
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

uint64_t Measure(const std::string& path) {
  struct stat st {};
  if (!StatPath(path, &st)) return 0;
  if (!S_ISDIR(st.st_mode)) return uint64_t(st.st_size);
  uint64_t sum = 0;
  for (const std::string& n : Names(path)) sum += Measure(path + "/" + n);
  return sum;
}

bool MkDirs(const std::string& path) {
  if (path.empty() || IsDir(path)) return true;
  const size_t slash = path.find_last_of('/');
  if (slash != std::string::npos && slash > 0 && !MkDirs(path.substr(0, slash))) {
    return false;
  }
  return mkdir(path.c_str(), 0777) == 0 || IsDir(path);
}

// Removes a file or a whole folder.
bool RemoveTree(const std::string& path) {
  struct stat st {};
  if (!StatPath(path, &st)) return true;
  if (S_ISDIR(st.st_mode)) {
    bool ok = true;
    for (const std::string& n : Names(path)) ok &= RemoveTree(path + "/" + n);
    return rmdir(path.c_str()) == 0 && ok;
  }
  return std::remove(path.c_str()) == 0;
}

std::string BaseName(const std::string& p) {
  const size_t s = p.find_last_of('/');
  return s == std::string::npos ? p : p.substr(s + 1);
}

std::string Lower(std::string s) {
  for (char& c : s) c = char(std::tolower(uint8_t(c)));
  return s;
}

// A name Edge can open (content_manager.cc CheckFileName): ASCII, none of
// "*+,/:;<=>?|\ , not . / .., at most 42 bytes (XCONTENT_DATA file_name).
std::string SafeName(const std::string& name, uint32_t title_id) {
  std::string out;
  for (char c : name) {
    const uint8_t u = uint8_t(c);
    if (u < 0x20 || u >= 0x7F || std::strchr("\"*+,/:;<=>?|\\", c)) {
      out += '_';
    } else {
      out += c;
    }
  }
  while (!out.empty() && (out.back() == ' ' || out.back() == '.')) out.pop_back();
  while (!out.empty() && out.front() == ' ') out.erase(0, 1);
  if (out.size() > 42) out.resize(42);
  if (out.empty() || out == "." || out == "..") out = Hex8(title_id) + "_PACKAGE";
  return out;
}

std::string TypeDir(const std::string& root, uint32_t title_id, uint32_t type) {
  return root + "/" + kShared + "/" + Hex8(title_id) + "/" + Hex8(type);
}
std::string HeaderPath(const std::string& root, uint32_t title_id, uint32_t type,
                       const std::string& file) {
  return root + "/" + kShared + "/" + Hex8(title_id) + "/Headers/" + Hex8(type) + "/" +
         file + ".header";
}

// rename(), else copy (|move| keeps the source when the rename fails).
bool CopyFile(const std::string& src, const std::string& dst, std::string* why,
              const std::function<void(uint64_t, uint64_t)>& progress) {
  FILE* in = std::fopen(src.c_str(), "rb");
  if (!in) {
    *why = TF("cannot read {} ({})", src, std::strerror(errno));
    return false;
  }
  const std::string part = dst + ".part";
  FILE* out = std::fopen(part.c_str(), "wb");
  if (!out) {
    *why = TF("cannot write {} ({})", part, std::strerror(errno));
    std::fclose(in);
    return false;
  }
  struct stat st {};
  const uint64_t total = StatPath(src, &st) ? uint64_t(st.st_size) : 0;
  std::unique_ptr<char[]> buf(new char[8u << 20]);
  uint64_t done = 0;
  bool ok = true;
  for (;;) {
    const size_t n = std::fread(buf.get(), 1, 8u << 20, in);
    if (!n) {
      ok = !std::ferror(in);
      if (!ok) *why = TF("read error in {}", src);
      break;
    }
    if (std::fwrite(buf.get(), 1, n, out) != n) {
      *why = TF("write failed (disk full?) at {}", SizeText(done));
      ok = false;
      break;
    }
    done += n;
    if (progress) progress(done, total);
  }
  std::fclose(in);
  if (std::fclose(out) != 0 && ok) {
    *why = "write failed at the end (disk full?)";
    ok = false;
  }
  if (ok && total && done != total) {
    *why = TF("copied {} of {}", SizeText(done), SizeText(total));
    ok = false;
  }
  if (!ok) {
    std::remove(part.c_str());
    return false;
  }
  if (std::rename(part.c_str(), dst.c_str()) != 0) {
    *why = TF("cannot rename {} ({})", part, std::strerror(errno));
    std::remove(part.c_str());
    return false;
  }
  return true;
}

// Moves |from| to |to| (rename; a file across file systems is copied, then
// the source removed - only for moves inside our own folders).
bool MoveTree(const std::string& from, const std::string& to, std::string* why) {
  const size_t slash = to.find_last_of('/');
  if (slash != std::string::npos) MkDirs(to.substr(0, slash));
  if (std::rename(from.c_str(), to.c_str()) == 0) return true;
  *why = TF("cannot move {} to {} ({})", from, to, std::strerror(errno));
  return false;
}

const char* TypeWord(uint32_t type) {
  switch (type) {
    case 0x00000001: return "a saved game";
    case 0x00000003: return "publisher content";
    case 0x00004000: return "an installed game";
    case 0x00007000: return "an Xbox 360 title";
    case 0x00010000: return "a profile";
    case 0x00020000: return "a gamer picture";
    case 0x00030000: return "a theme";
    case 0x00080000: return "a game demo";
    case 0x00090000: return "a video";
    case 0x000A0000: return "a game title";
    case 0x000C0000: return "a game trailer";
    case 0x000D0000: return "an Arcade game";
    case 0x00050000: return "a system update";
    default: return "another kind of content";
  }
}

}  // namespace

const Roots& GetRoots() { return g_roots; }
void SetRoots(const Roots& r) {
  std::lock_guard<std::mutex> lock(g_mutex);
  g_roots = r;
}

std::string Hex8(uint32_t v) {
  char b[16];
  std::snprintf(b, sizeof(b), "%08X", v);
  return b;
}

std::string SizeText(uint64_t bytes) {
  char b[32];
  if (bytes >= (1ull << 30)) {
    std::snprintf(b, sizeof(b), "%.1f GB", double(bytes) / double(1ull << 30));
  } else if (bytes >= (1ull << 20)) {
    std::snprintf(b, sizeof(b), "%.0f MB", double(bytes) / double(1ull << 20));
  } else if (bytes >= 1024) {
    std::snprintf(b, sizeof(b), "%.0f KB", double(bytes) / 1024.0);
  } else {
    std::snprintf(b, sizeof(b), "%u bytes", unsigned(bytes));
  }
  return b;
}

std::string VersionText(uint32_t v) {
  char b[32];
  std::snprintf(b, sizeof(b), "%u.%u.%u.%u", v >> 28, (v >> 24) & 0xF, (v >> 8) & 0xFFFF,
                v & 0xFF);
  return b;
}

const char* KindName(Kind k) {
  switch (k) {
    case Kind::kDlc: return "Downloadable content";
    case Kind::kUpdate: return "Title update";
    default: return "Other content";
  }
}

bool ParsePackage(const uint8_t* d, size_t size, PackageInfo* out) {
  *out = PackageInfo{};
  if (size < 4) {
    out->error = "too small to be a package";
    return false;
  }
  if (!std::memcmp(d, "XEX2", 4)) {
    // A raw executable / patch: XEX2 header, optional headers (key, value)
    // from 0x18; 0x00040006 = execution info (at the value's offset).
    out->magic = "XEX2";
    if (size < 0x18) {
      out->error = "short XEX2 header";
      return false;
    }
    const uint32_t flags = Be32(d + 4);
    out->xexp_patch = (flags & (0x10 | 0x20 | 0x40)) != 0;  // module / full / delta patch
    const uint32_t count = Be32(d + 0x14);
    bool exec = false;
    for (uint32_t i = 0; i < count && 0x18 + i * 8 + 8 <= size; ++i) {
      const uint32_t key = Be32(d + 0x18 + i * 8);
      const uint32_t val = Be32(d + 0x18 + i * 8 + 4);
      if (key == 0x00040006 && val + 0x18 <= size) {
        const uint8_t* e = d + val;
        out->version = Be32(e + 4);
        out->base_version = Be32(e + 8);
        out->title_id = Be32(e + 12);
        out->disc_number = e[18];
        out->disc_count = e[19];
        exec = true;
      }
    }
    if (!exec) {
      out->error = "XEX2 without execution info";
      return false;
    }
    out->display_name = out->xexp_patch ? "Title update (default.xexp)" : "Executable";
    out->ok = true;
    return true;
  }
  if (!std::memcmp(d, "CON ", 4)) out->magic = "CON";
  else if (!std::memcmp(d, "LIVE", 4)) out->magic = "LIVE";
  else if (!std::memcmp(d, "PIRS", 4)) out->magic = "PIRS";
  else {
    out->error = "no Xbox 360 package (no CON / LIVE / PIRS / XEX2 header)";
    return false;
  }
  if (size < 0x1712) {
    out->error = "package header cut short";
    return false;
  }
  // XContentMetadata at 0x344 (vfs/devices/stfs_xbox.h).
  out->content_type = Be32(d + 0x344);
  out->content_size = Be64(d + 0x34C);
  out->version = Be32(d + 0x358);
  out->base_version = Be32(d + 0x35C);
  out->title_id = Be32(d + 0x360);
  out->disc_number = d[0x366];
  out->disc_count = d[0x367];
  out->profile_id = Be64(d + 0x371);
  out->display_name = Utf16Be(d + 0x411, 128);         // English
  out->description = Utf16Be(d + 0xD11, 128);
  out->publisher = Utf16Be(d + 0x1611, 64);
  out->title_name = Utf16Be(d + 0x1691, 64);
  out->ok = true;
  return true;
}

bool ReadPackage(const std::string& path, PackageInfo* out) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    *out = PackageInfo{};
    out->error = std::string("cannot open (") + std::strerror(errno) + ")";
    return false;
  }
  std::vector<uint8_t> buf(0x10000);
  const size_t n = std::fread(buf.data(), 1, 4, f);
  size_t total = n;
  if (n == 4 && !std::memcmp(buf.data(), "XEX2", 4)) {
    total += std::fread(buf.data() + 4, 1, buf.size() - 4, f);  // the headers
  } else if (n == 4) {
    total += std::fread(buf.data() + 4, 1, kHeaderRead - 4, f);
  }
  std::fclose(f);
  return ParsePackage(buf.data(), total, out);
}

std::vector<Installed> List(uint32_t title_id) {
  std::lock_guard<std::mutex> lock(g_mutex);
  std::vector<Installed> out;
  for (int off = 0; off < 2; ++off) {
    const std::string& root = off ? g_roots.off : g_roots.content;
    for (uint32_t type : {kTypeUpdate, kTypeDlc}) {
      const std::string dir = TypeDir(root, title_id, type);
      for (const std::string& n : Names(dir)) {
        if (n.size() > 5 && n.compare(n.size() - 5, 5, ".part") == 0) continue;
        Installed it;
        it.path = dir + "/" + n;
        it.file = n;
        it.enabled = !off;
        it.folder = IsDir(it.path);
        it.bytes = Measure(it.path);
        if (!it.folder) {
          ReadPackage(it.path, &it.info);
        } else if (Exists(it.path + "/default.xexp")) {
          ReadPackage(it.path + "/default.xexp", &it.info);
        }
        if (!it.info.ok) {
          // An extracted folder (Edge's own installer) or an unreadable file:
          // the folder it is in says what it is.
          it.info.ok = false;
          it.info.title_id = title_id;
          it.info.display_name = n;
        }
        it.info.content_type = type;  // where Edge finds it decides
        if (it.info.display_name.empty()) it.info.display_name = n;
        out.push_back(std::move(it));
      }
    }
  }
  std::stable_sort(out.begin(), out.end(), [](const Installed& a, const Installed& b) {
    if (a.enabled != b.enabled) return a.enabled;
    if (a.info.content_type != b.info.content_type) {
      return a.info.content_type == kTypeUpdate;  // updates first
    }
    return a.file < b.file;
  });
  return out;
}

Check CheckInstall(const std::string& src, uint32_t title_id) {
  Check c;
  if (!ReadPackage(src, &c.info)) {
    c.verdict = Verdict::kNotPackage;
    c.text = BaseName(src) + ": " + c.info.error + ".";
    return c;
  }
  const Kind kind = c.info.kind();
  if (kind == Kind::kOther) {
    c.verdict = Verdict::kWrongType;
    c.text = c.info.magic == "XEX2"
                 ? "This is a game executable, not an update (.xexp)."
                 : TF("This package is {}, not downloadable content or a title update.",
                      i18n::T(TypeWord(c.info.content_type)));
    return c;
  }
  if (c.info.title_id != title_id) {
    c.verdict = Verdict::kWrongTitle;
    const std::string named =
        c.info.title_name.empty() ? std::string() : " (" + c.info.title_name + ")";
    c.text = kind == Kind::kUpdate
                 ? TF("This update is for title {}{}; this game is {}.", Hex8(c.info.title_id),
                      named, Hex8(title_id))
                 : TF("This content is for title {}{}; this game is {}.",
                      Hex8(c.info.title_id), named, Hex8(title_id));
    return c;
  }
  const uint32_t type = kind == Kind::kUpdate ? kTypeUpdate : kTypeDlc;
  std::string name;
  if (c.info.magic == "XEX2") {
    name = "XPS360-TU-" + Hex8(c.info.version);
  } else {
    name = SafeName(BaseName(src), title_id);
  }
  std::lock_guard<std::mutex> lock(g_mutex);
  c.dest = TypeDir(g_roots.content, title_id, type) + "/" + name;
  const std::string off = TypeDir(g_roots.off, title_id, type) + "/" + name;
  struct stat src_st {};
  StatPath(src, &src_st);
  for (const std::string& where : {c.dest, off}) {
    if (!Exists(where)) continue;
    c.where = where;
    c.existing_off = where == off;
    const uint64_t have = c.info.magic == "XEX2" ? Measure(where + "/default.xexp")
                                                  : Measure(where);
    if (have == uint64_t(src_st.st_size)) {
      c.verdict = Verdict::kSame;
      c.text = c.existing_off ? "Already installed (switched off)." : "Already installed.";
    } else {
      c.verdict = Verdict::kExists;
      c.text = kind == Kind::kUpdate
                   ? TF("Another update named {} is installed ({}). Replace it with this one "
                        "({})?",
                        name, SizeText(have), SizeText(uint64_t(src_st.st_size)))
                   : TF("Another package named {} is installed ({}). Replace it with this "
                        "one ({})?",
                        name, SizeText(have), SizeText(uint64_t(src_st.st_size)));
    }
    return c;
  }
  c.verdict = Verdict::kOk;
  c.text = kind == Kind::kUpdate
               ? TF("{}: {}, version {}.", i18n::T(KindName(kind)), c.info.display_name,
                    VersionText(c.info.version))
               : TF("{}: {}.", i18n::T(KindName(kind)), c.info.display_name);
  return c;
}

bool Install(const std::string& src, uint32_t title_id, bool replace, bool move,
             std::string* report, const std::function<void(uint64_t, uint64_t)>& progress) {
  const Check c = CheckInstall(src, title_id);
  if (c.verdict == Verdict::kSame) {
    *report = c.text;
    return true;
  }
  if (c.verdict != Verdict::kOk && !(c.verdict == Verdict::kExists && replace)) {
    *report = c.text;
    return false;
  }
  const Kind kind = c.info.kind();
  const uint32_t type = kind == Kind::kUpdate ? kTypeUpdate : kTypeDlc;
  std::string why;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (c.verdict == Verdict::kExists) {
      // The user said Replace: the old package (and its header) goes.
      if (!RemoveTree(c.where)) {
        *report = TF("Could not remove the old package {}.", c.where);
        return false;
      }
      const std::string root = c.existing_off ? g_roots.off : g_roots.content;
      std::remove(HeaderPath(root, title_id, type, BaseName(c.where)).c_str());
      CLOG("replaced %s", c.where.c_str());
    }
    std::string target = c.dest;
    if (c.info.magic == "XEX2") {
      if (!MkDirs(c.dest)) {
        *report = TF("Could not make {}.", c.dest);
        return false;
      }
      target = c.dest + "/default.xexp";
    } else if (!MkDirs(c.dest.substr(0, c.dest.find_last_of('/')))) {
      *report = "Could not make the content folder.";
      return false;
    }
    bool ok = false;
    if (move && std::rename(src.c_str(), target.c_str()) == 0) {
      ok = true;
      if (progress) progress(1, 1);
    } else {
#ifndef XPS360_CONTENT_HOST_TEST
      // XPS360 uifix1: room for the copy first (the drive's real free space).
      struct stat sst {};
      const int64_t need = StatPath(src, &sst) ? int64_t(sst.st_size) : 0;
      const int64_t have = freespace::FreeBytes(c.dest.substr(0, c.dest.find_last_of('/')));
      if (have >= 0 && need > 0 && have < need + (64ll << 20)) {
        if (c.info.magic == "XEX2") RemoveTree(c.dest);
        *report = TF("Not enough free space: it needs {}, {} is free.",
                     SizeText(uint64_t(need)), SizeText(uint64_t(have)));
        CLOG("install of %s: needs %lld bytes, %lld free", src.c_str(), (long long)need,
             (long long)have);
        return false;
      }
#endif
      ok = CopyFile(src, target, &why, progress);
    }
    if (!ok) {
      if (c.info.magic == "XEX2") RemoveTree(c.dest);
      *report = TF("Install failed: {}.", why);
      CLOG("install of %s failed: %s", src.c_str(), why.c_str());
      return false;
    }
  }
  CLOG("installed %s -> %s (%s, %s %s)", src.c_str(), c.dest.c_str(),
       KindName(kind), c.info.display_name.c_str(), VersionText(c.info.version).c_str());
  *report = TF("{} installed: {}.", i18n::T(KindName(kind)), c.info.display_name);
  if (kind == Kind::kUpdate) {
    // The new update is the one used (Edge applies the first TU it lists).
    std::string r2;
    UseUpdate(title_id, BaseName(c.dest), &r2);
    if (!r2.empty()) *report += " " + r2;
  }
  return true;
}

bool SetEnabled(const Installed& item, bool on, std::string* report) {
  if (item.enabled == on) return true;
  std::lock_guard<std::mutex> lock(g_mutex);
  const std::string& from_root = on ? g_roots.off : g_roots.content;
  const std::string& to_root = on ? g_roots.content : g_roots.off;
  if (item.path.compare(0, from_root.size(), from_root) != 0) {
    *report = TF("Not where it should be: {}", item.path);
    return false;
  }
  const std::string rel = item.path.substr(from_root.size());
  const std::string to = to_root + rel;
  if (Exists(to)) {
    *report = on ? "A package of that name is already on." : "A package of that name is already off.";
    return false;
  }
  std::string why;
  if (!MoveTree(item.path, to, &why)) {
    *report = why;
    return false;
  }
  // Edge's own installer leaves a header beside (Headers/<type>/<name>.header).
  const std::string h_from = HeaderPath(from_root, item.info.title_id, item.info.content_type, item.file);
  if (Exists(h_from)) {
    std::string w2;
    MoveTree(h_from, HeaderPath(to_root, item.info.title_id, item.info.content_type, item.file), &w2);
  }
  CLOG("%s %s", on ? "switched on" : "switched off", rel.c_str());
  *report = on ? TF("{} is on.", item.info.display_name) : TF("{} is off.", item.info.display_name);
  return true;
}

bool UseUpdate(uint32_t title_id, const std::string& file, std::string* report) {
  bool ok = true;
  std::string out;
  for (const Installed& it : List(title_id)) {
    if (it.info.content_type != kTypeUpdate) continue;
    const bool want = !file.empty() && it.file == file;
    if (it.enabled == want) continue;
    std::string r;
    ok &= SetEnabled(it, want, &r);
    if (!want && it.enabled) {
      out = TF("{}{}", out.empty() ? std::string() : out + " ",
               TF("Other update switched off: {}.", it.file));
    }
    if (r.size() && !ok) out = TF("{} {}", out, i18n::T(r));
  }
  *report = out;
  return ok;
}

std::vector<std::string> DropFiles(uint32_t title_id) {
  std::string drop;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    drop = g_roots.drop;
  }
  std::vector<std::pair<uint32_t, std::string>> found;  // (version, path)
  for (const std::string& dir : {drop, drop + "/" + Hex8(title_id)}) {
    for (const std::string& n : Names(dir)) {
      const std::string p = dir + "/" + n;
      if (IsDir(p) || (n.size() > 5 && n.compare(n.size() - 5, 5, ".part") == 0)) continue;
      PackageInfo info;
      if (!ReadPackage(p, &info) || info.title_id != title_id ||
          info.kind() == Kind::kOther) {
        continue;
      }
      found.push_back({info.kind() == Kind::kUpdate ? info.version : 0, p});
    }
  }
  // DLC first, then updates oldest -> newest (the newest ends up used).
  std::stable_sort(found.begin(), found.end());
  std::vector<std::string> out;
  for (auto& f : found) out.push_back(f.second);
  return out;
}

int InstallFromDrop(uint32_t title_id, std::string* report) {
  int n = 0;
  std::string out;
  for (const std::string& p : DropFiles(title_id)) {
    const Check c = CheckInstall(p, title_id);
    if (c.verdict == Verdict::kOk) {
      std::string r;
      if (Install(p, title_id, false, true, &r)) {
        ++n;
        out += (out.empty() ? "" : " ") + r;
      } else {
        out += (out.empty() ? "" : " ") + r;
      }
    } else {
      out = TF("{}{}", out.empty() ? std::string() : out + " ",
               TF("{}: {} Left in the drop folder.", BaseName(p), i18n::T(c.text)));
    }
  }
  if (!out.empty()) CLOG("drop folder for %s: %s", Hex8(title_id).c_str(), out.c_str());
  *report = out;
  return n;
}

LastRun ReadLastRun(uint32_t title_id, const std::string& log_prefix) {
  LastRun lr;
  std::string logs_dir;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    logs_dir = g_roots.logs;
  }
  const std::string base = log_prefix + "-";
  std::string newest;
  for (const std::string& n : Names(logs_dir)) {
    if (n.compare(0, base.size(), base) == 0 && n.size() == base.size() + 19 &&
        n.size() > 4 && n.compare(n.size() - 4, 4, ".log") == 0 && n > newest) {
      newest = n;
    }
  }
  if (newest.empty()) return lr;
  lr.log = newest;
  FILE* f = std::fopen((logs_dir + "/" + newest).c_str(), "rb");
  if (!f) return lr;
  std::string buf(6u << 20, '\0');  // content opens at the start
  buf.resize(std::fread(&buf[0], 1, buf.size(), f));
  std::fclose(f);
  auto line_at = [&](size_t at) {
    const size_t e = buf.find('\n', at);
    std::string s = buf.substr(at, (e == std::string::npos ? buf.size() : e) - at);
    while (!s.empty() && (s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
  };
  if (buf.find("Loading XEX patch from") != std::string::npos) lr.update = "loaded";
  if (buf.find("Failed to apply XEX patch") != std::string::npos ||
      buf.find("Failed to load XEX patch") != std::string::npos) {
    lr.update = "failed to load";
  }
  if (buf.find("Skipping incompatible title update") != std::string::npos) {
    lr.update = "skipped: made for another version of the game";
  }
  const std::string disc = "XPS360 5i: install disc package ";
  for (size_t at = buf.find(disc); at != std::string::npos; at = buf.find(disc, at + 1)) {
    std::string s = line_at(at + disc.size());
    const std::string tid = Hex8(title_id);
    if (s.find(tid) == std::string::npos) continue;
    const size_t slash = s.find_last_of('\\');
    if (slash != std::string::npos) s = s.substr(slash + 1);
    if (std::find(lr.disc_packages.begin(), lr.disc_packages.end(), s) == lr.disc_packages.end()) {
      lr.disc_packages.push_back(s);
    }
  }
  const std::string fix = "XPS360 gamefix: title " + Hex8(title_id) + " module ";
  if (size_t at = buf.find(fix); at != std::string::npos) {
    std::string s = line_at(at + fix.size());
    const size_t sp = s.find(' ');
    lr.module_hash = sp == std::string::npos ? s : s.substr(0, sp);
  }
  return lr;
}

std::vector<Entry> PickerRoots() {
  std::vector<Entry> out;
  auto add = [&](const std::string& p, const std::string& name) {
    if (DIR* d = opendir(p.c_str())) {
      closedir(d);
      Entry e;
      e.name = name;
      e.path = p;
      e.dir = true;
      out.push_back(e);
    }
  };
  add("/data", "Console storage (/data)");
  for (int i = 0; i < 8; ++i) {
    add("/mnt/usb" + std::to_string(i), TF("USB drive {} (/mnt/usb{})", i, i));
  }
  for (int i = 0; i < 4; ++i) {
    add("/mnt/ext" + std::to_string(i), TF("Extended storage {} (/mnt/ext{})", i, i));
  }
  return out;
}

std::vector<Entry> Browse(const std::string& dir) {
  std::vector<Entry> dirs, files;
  for (const std::string& n : Names(dir)) {
    if (n.empty() || n[0] == '.') continue;
    Entry e;
    e.name = n;
    e.path = dir == "/" ? "/" + n : dir + "/" + n;
    struct stat st {};
    if (!StatPath(e.path, &st)) continue;
    e.dir = S_ISDIR(st.st_mode);
    e.bytes = e.dir ? 0 : uint64_t(st.st_size);
    (e.dir ? dirs : files).push_back(std::move(e));
  }
  auto by_name = [](const Entry& a, const Entry& b) { return Lower(a.name) < Lower(b.name); };
  std::sort(dirs.begin(), dirs.end(), by_name);
  std::sort(files.begin(), files.end(), by_name);
  dirs.insert(dirs.end(), std::make_move_iterator(files.begin()),
              std::make_move_iterator(files.end()));
  return dirs;
}

}  // namespace xps360::xui::content
