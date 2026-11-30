/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 in-app updater (upd). See updater.h.                                 *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/updater.h"

#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "xenia/app_ps5/xps360_library.h"
#include "xenia/app_ps5/xui360/freespace.h"
#include "xenia/app_ps5/xui360/net_download.h"
#include "xenia/app_ps5/xui360/net_http.h"
#include "xenia/app_ps5/xui360/notify.h"  // XPS360 nt
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "third_party/zlib-ng/zlib-ng.h"  // XPS360 upd2: the release zip

DEFINE_string(ps5_update_url,
              // XPS360 upd2: the newest GitHub release itself, as XPSemu
              // (its tag is the version, its PPSA93442.zip the files).
              "https://api.github.com/repos/ZiZc3/XPS360/releases/latest",
              "XPS360 upd: where updates are looked for (http:// or https://): "
              "a GitHub API releases/latest address (the tag is the version, "
              "the <title id>.zip asset is installed), or a manifest.json. "
              "Empty = no updates are looked for.",
              "XPS360");
DEFINE_bool(ps5_update_auto_check, true,
            "XPS360 upd: look for a newer build when the dashboard starts, at "
            "most once a day (a small notice when there is one; it never "
            "installs by itself). Needs ps5_update_url.",
            "XPS360");
DEFINE_int32(ps5_update_connections, 8,
             "XPS360 upd: parallel connections for an update's download (1-16).",
             "XPS360");

extern "C" void __real_pthread_set_name_np(pthread_t thread, const char* name);

namespace xps360::xui::updater {

namespace {

using Clock = std::chrono::steady_clock;

constexpr const char* kWorkRoot = "/data/xps360/update";
constexpr const char* kWork = "/data/xps360/update/download";
constexpr const char* kLastCheck = "/data/xps360/update/last_check.txt";
constexpr const char* kPrevList = "update-prev.txt";  // in the app's folder
constexpr int64_t kCheckEveryS = 24 * 3600;

std::string AppDir() { return std::string("/data/homebrew/") + launcher::TitleId(); }

// ------------------------------------------------------------ state
std::mutex g_m;
State g_state;          // g_m (progress fields: the atomics below)
bool g_busy = false;    // g_m: a check / install / rollback runs
std::atomic<bool> g_cancel{false};
net::DownloadProgress g_dl;          // the file on the way
std::atomic<int64_t> g_done_before{0};  // bytes of the files before it
std::atomic<int64_t> g_install_done{0};

void SetStage(Stage s, const std::string& why = std::string()) {
  std::lock_guard<std::mutex> lock(g_m);
  g_state.stage = s;
  if (!why.empty() || s == Stage::kFailed || s == Stage::kOffline ||
      s == Stage::kBadManifest) {
    g_state.why = why;
  }
}

void MakeDirs(const std::string& path) {
  for (size_t at = 1; at <= path.size(); ++at) {
    // 0777: the FTP server (another user) must still manage what we make.
    if (at == path.size() || path[at] == '/') {
      if (mkdir(path.substr(0, at).c_str(), 0777) == 0) chmod(path.substr(0, at).c_str(), 0777);
    }
  }
}

bool Exists(const std::string& path) { return access(path.c_str(), F_OK) == 0; }

int64_t FileSize(const std::string& path) {
  struct stat st;
  return stat(path.c_str(), &st) == 0 ? int64_t(st.st_size) : -1;
}

// ------------------------------------------------------------ JSON
// Just enough JSON for the manifest: objects, arrays, strings, numbers,
// true / false / null.
struct Json {
  enum Type { kNull, kBool, kNumber, kString, kArray, kObject } type = kNull;
  bool b = false;
  double n = 0;
  std::string s;
  std::vector<Json> a;
  std::vector<std::pair<std::string, Json>> o;
  const Json* Get(const char* key) const {
    for (const auto& [k, v] : o) {
      if (k == key) return &v;
    }
    return nullptr;
  }
  std::string Str(const char* key) const {
    const Json* v = Get(key);
    if (!v) return "";
    if (v->type == kString) return v->s;
    if (v->type == kNumber) {
      char t[32];
      std::snprintf(t, sizeof(t), "%.0f", v->n);
      return t;
    }
    return "";
  }
  double Num(const char* key, double fallback) const {
    const Json* v = Get(key);
    if (!v) return fallback;
    if (v->type == kNumber) return v->n;
    if (v->type == kString && !v->s.empty()) return std::strtod(v->s.c_str(), nullptr);
    return fallback;
  }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string& text) : t_(text) {}
  bool Parse(Json* out) {
    if (!Value(out, 0)) return false;
    Space();
    return i_ == t_.size();
  }

 private:
  void Space() {
    while (i_ < t_.size() && (t_[i_] == ' ' || t_[i_] == '\t' || t_[i_] == '\r' ||
                              t_[i_] == '\n')) {
      ++i_;
    }
  }
  bool Word(const char* w) {
    const size_t n = std::strlen(w);
    if (t_.compare(i_, n, w) != 0) return false;
    i_ += n;
    return true;
  }
  static void Utf8(uint32_t cp, std::string& out) {
    if (cp < 0x80) {
      out += char(cp);
    } else if (cp < 0x800) {
      out += char(0xC0 | (cp >> 6));
      out += char(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
      out += char(0xE0 | (cp >> 12));
      out += char(0x80 | ((cp >> 6) & 0x3F));
      out += char(0x80 | (cp & 0x3F));
    } else {
      out += char(0xF0 | (cp >> 18));
      out += char(0x80 | ((cp >> 12) & 0x3F));
      out += char(0x80 | ((cp >> 6) & 0x3F));
      out += char(0x80 | (cp & 0x3F));
    }
  }
  bool Hex4(uint32_t* v) {
    if (i_ + 4 > t_.size()) return false;
    *v = 0;
    for (int k = 0; k < 4; ++k) {
      const char c = t_[i_++];
      *v <<= 4;
      if (c >= '0' && c <= '9') *v |= uint32_t(c - '0');
      else if (c >= 'a' && c <= 'f') *v |= uint32_t(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') *v |= uint32_t(c - 'A' + 10);
      else return false;
    }
    return true;
  }
  bool String(std::string* out) {
    if (i_ >= t_.size() || t_[i_] != '"') return false;
    ++i_;
    out->clear();
    while (i_ < t_.size()) {
      const char c = t_[i_++];
      if (c == '"') return true;
      if (c != '\\') {
        *out += c;
        continue;
      }
      if (i_ >= t_.size()) return false;
      const char e = t_[i_++];
      switch (e) {
        case 'n': *out += '\n'; break;
        case 't': *out += '\t'; break;
        case 'r': break;
        case 'b': case 'f': break;
        case 'u': {
          uint32_t cp;
          if (!Hex4(&cp)) return false;
          if (cp >= 0xD800 && cp < 0xDC00 && t_.compare(i_, 2, "\\u") == 0) {
            i_ += 2;
            uint32_t lo;
            if (!Hex4(&lo)) return false;
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          }
          Utf8(cp, *out);
          break;
        }
        default: *out += e; break;  // \" \\ \/
      }
    }
    return false;
  }
  bool Value(Json* v, int depth) {
    if (depth > 32) return false;
    Space();
    if (i_ >= t_.size()) return false;
    const char c = t_[i_];
    if (c == '{') {
      ++i_;
      v->type = Json::kObject;
      Space();
      if (i_ < t_.size() && t_[i_] == '}') {
        ++i_;
        return true;
      }
      for (;;) {
        Space();
        std::string key;
        if (!String(&key)) return false;
        Space();
        if (i_ >= t_.size() || t_[i_++] != ':') return false;
        Json child;
        if (!Value(&child, depth + 1)) return false;
        v->o.emplace_back(std::move(key), std::move(child));
        Space();
        if (i_ >= t_.size()) return false;
        if (t_[i_] == ',') {
          ++i_;
          continue;
        }
        if (t_[i_] == '}') {
          ++i_;
          return true;
        }
        return false;
      }
    }
    if (c == '[') {
      ++i_;
      v->type = Json::kArray;
      Space();
      if (i_ < t_.size() && t_[i_] == ']') {
        ++i_;
        return true;
      }
      for (;;) {
        Json child;
        if (!Value(&child, depth + 1)) return false;
        v->a.push_back(std::move(child));
        Space();
        if (i_ >= t_.size()) return false;
        if (t_[i_] == ',') {
          ++i_;
          continue;
        }
        if (t_[i_] == ']') {
          ++i_;
          return true;
        }
        return false;
      }
    }
    if (c == '"') {
      v->type = Json::kString;
      return String(&v->s);
    }
    if (Word("true")) {
      v->type = Json::kBool;
      v->b = true;
      return true;
    }
    if (Word("false")) {
      v->type = Json::kBool;
      return true;
    }
    if (Word("null")) return true;
    char* end = nullptr;
    v->n = std::strtod(t_.c_str() + i_, &end);
    if (end == t_.c_str() + i_) return false;
    v->type = Json::kNumber;
    i_ = size_t(end - t_.c_str());
    return true;
  }
  const std::string& t_;
  size_t i_ = 0;
};

// ------------------------------------------------------------ manifest
// GET |url| into |body| (redirects followed, chunked joined, at most |max|).
bool FetchText(const std::string& url, std::string* body, std::string* error,
               bool* reached, size_t max = 256 * 1024) {
  net::Url u;
  if (!net::ParseUrl(url, &u)) {
    *error = "the update address is not an http:// or https:// address";
    return false;
  }
  for (int hop = 0; hop < 6; ++hop) {
    net::Connection c;
    if (!c.Open(u, 256 * 1024, 8)) {
      *error = c.error();
      return false;
    }
    *reached = true;
    net::Response r;
    if (!c.Get(u, -1, -1, &r)) {
      *error = c.error();
      return false;
    }
    if ((r.status == 301 || r.status == 302 || r.status == 303 || r.status == 307 ||
         r.status == 308) &&
        !r.location.empty()) {
      net::Url next;
      if (!net::ResolveLocation(u, r.location, &next)) {
        *error = "bad redirect";
        return false;
      }
      u = next;
      continue;
    }
    if (r.status != 200) {
      *error = "HTTP " + std::to_string(r.status);
      return false;
    }
    std::string raw;
    char buf[16384];
    while (r.content_length < 0 || int64_t(raw.size()) < r.content_length) {
      const size_t want =
          r.content_length < 0
              ? sizeof(buf)
              : std::min(sizeof(buf), size_t(r.content_length - int64_t(raw.size())));
      const int n = c.Read(buf, want);
      if (n <= 0) break;
      raw.append(buf, size_t(n));
      if (raw.size() > max) {
        *error = "the manifest is too big";
        return false;
      }
      if (r.chunked && raw.size() >= 5 && raw.compare(raw.size() - 5, 5, "0\r\n\r\n") == 0) {
        break;
      }
    }
    if (r.content_length >= 0 && int64_t(raw.size()) < r.content_length) {
      *error = "the manifest came in cut short";
      return false;
    }
    if (!r.chunked) {
      *body = std::move(raw);
      return true;
    }
    body->clear();
    size_t at = 0;
    while (at < raw.size()) {
      const size_t eol = raw.find("\r\n", at);
      if (eol == std::string::npos) break;
      const size_t len = std::strtoul(raw.c_str() + at, nullptr, 16);
      if (!len) break;
      body->append(raw, eol + 2, len);
      at = eol + 2 + len + 2;
    }
    return true;
  }
  *error = "too many redirects";
  return false;
}

bool IsHex64(const std::string& s) {
  if (s.size() != 64) return false;
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

// A path inside the app's folder: relative, no "..", no empty parts.
bool SafePath(const std::string& p) {
  if (p.empty() || p[0] == '/' || p.back() == '/') return false;
  if (p.find('\\') != std::string::npos) return false;
  if (("/" + p + "/").find("/../") != std::string::npos) return false;
  if (("/" + p + "/").find("/./") != std::string::npos) return false;
  if (p.find("//") != std::string::npos) return false;
  // Our own bookkeeping names are never an update's files.
  if (p == kPrevList || (p.size() > 4 && p.compare(p.size() - 4, 4, ".upd") == 0)) return false;
  if (p.size() > 5 && p.compare(p.size() - 5, 5, ".prev") == 0) return false;
  return true;
}

// XPS360 upd2 (the XPSemu way): a GitHub "releases/latest" answer: the tag is
// the version ("v1.2"), the notes are the body's "- " lines, the file is the
// app zip <TITLE_ID>.zip (its SHA-256 from the asset's "digest" when given).
bool ReadGitHubRelease(const Json& root, Release* out, std::string* why) {
  Release r;
  r.version = root.Str("tag_name");
  r.build = 0;  // a newer tag wins; the same tag is never newer
  r.date = root.Str("published_at").substr(0, 10);
  if (VersionParts(r.version).empty()) {
    *why = "the release tag names no version (" + r.version + ")";
    return false;
  }
  const std::string body = root.Str("body");
  size_t at = 0;
  while (at < body.size() && r.notes.size() < 10) {
    size_t nl = body.find('\n', at);
    if (nl == std::string::npos) nl = body.size();
    std::string l = body.substr(at, nl - at);
    at = nl + 1;
    while (!l.empty() && (l.back() == '\r' || l.back() == ' ')) l.pop_back();
    if (l.rfind("- ", 0) != 0) continue;
    l.erase(0, 2);
    std::string plain;  // markdown off: **bold**, `code`, [text](link)
    for (size_t i = 0; i < l.size(); ++i) {
      if (l[i] == '*' || l[i] == '`') continue;
      if (l[i] == '(' && !plain.empty() && l[i - 1] == ']') {
        const size_t close = l.find(')', i);
        if (close != std::string::npos) {
          i = close;
          continue;
        }
      }
      if (l[i] == '[' || l[i] == ']') continue;
      plain += l[i];
    }
    if (!plain.empty()) r.notes.push_back(plain);
  }
  const std::string want = launcher::TitleId() + std::string(".zip");
  const Json* assets = root.Get("assets");
  if (assets && assets->type == Json::kArray) {
    for (const Json& a : assets->a) {
      if (a.type != Json::kObject || a.Str("name") != want) continue;
      File f;
      f.path = want;
      f.url = a.Str("browser_download_url");
      f.size = int64_t(a.Num("size", -1));
      std::string d = a.Str("digest");
      if (d.rfind("sha256:", 0) == 0) d.erase(0, 7);
      for (char& c : d) c = char(std::tolower(static_cast<unsigned char>(c)));
      if (IsHex64(d)) f.sha256 = d;
      if (f.url.empty() || f.size < (1 << 20)) break;
      r.total = f.size;
      r.files.push_back(std::move(f));
      break;
    }
  }
  if (r.files.empty()) {
    *why = "the newest release (" + r.version + ") has no " + want;
    return false;
  }
  r.zip = true;
  *out = std::move(r);
  return true;
}

// XPS360 upd2: the release zip's app folder ("PPSA93442/..."), unpacked file
// by file into |dir| (streamed: the eboot is ~90 MB), as XPSemu's Unzip.
struct ZipOut {
  std::string path;   // in the app's folder
  std::string local;  // unpacked here
  int64_t size = 0;
};
uint16_t ZLe16(const uint8_t* p) { return uint16_t(p[0] | (p[1] << 8)); }
uint32_t ZLe32(const uint8_t* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
         (uint32_t(p[3]) << 24);
}
bool UnpackAppZip(const std::string& zip, const std::string& dir,
                  std::vector<ZipOut>* out, std::string* why) {
  const int fd = open(zip.c_str(), O_RDONLY);
  if (fd < 0) {
    *why = "cannot open the downloaded zip";
    return false;
  }
  struct Closer {
    int fd;
    ~Closer() { close(fd); }
  } closer{fd};
  struct stat st;
  fstat(fd, &st);
  const int64_t size = st.st_size;
  const int64_t tail_len = std::min<int64_t>(size, 66000);
  if (tail_len < 22) {
    *why = "the download is not a zip";
    return false;
  }
  std::vector<uint8_t> tail(static_cast<size_t>(tail_len));
  if (pread(fd, tail.data(), tail.size(), off_t(size - tail_len)) != tail_len) {
    *why = "the download is not a zip";
    return false;
  }
  int64_t eocd = -1;
  for (int64_t i = tail_len - 22; i >= 0; --i) {
    if (!std::memcmp(&tail[size_t(i)], "PK\x05\x06", 4)) {
      eocd = i;
      break;
    }
  }
  if (eocd < 0) {
    *why = "the download is not a zip";
    return false;
  }
  const uint32_t cd_size = ZLe32(&tail[size_t(eocd) + 12]);
  const uint32_t cd_off = ZLe32(&tail[size_t(eocd) + 16]);
  std::vector<uint8_t> cd(cd_size);
  if (pread(fd, cd.data(), cd.size(), off_t(cd_off)) != ssize_t(cd_size)) {
    *why = "the zip's directory can't be read";
    return false;
  }
  const std::string top = launcher::TitleId() + std::string("/");
  MakeDirs(dir);
  int n_out = 0;
  bool eboot = false;
  std::vector<uint8_t> in(1 << 20), outb(1 << 20);
  for (size_t at = 0; at + 46 <= cd.size() && !std::memcmp(&cd[at], "PK\x01\x02", 4);) {
    const uint16_t method = ZLe16(&cd[at + 10]);
    const uint32_t csize = ZLe32(&cd[at + 20]), usize = ZLe32(&cd[at + 24]);
    const uint16_t nl = ZLe16(&cd[at + 28]), xl = ZLe16(&cd[at + 30]), cl = ZLe16(&cd[at + 32]);
    const uint32_t local = ZLe32(&cd[at + 42]);
    std::string name(reinterpret_cast<const char*>(&cd[at + 46]), nl);
    at += 46 + nl + xl + cl;
    for (char& c : name) {
      if (c == '\\') c = '/';  // zipped on Windows: "PPSA93442\eboot.bin"
    }
    // "PPSA93442/eboot.bin" -> "eboot.bin"; a zip without the folder too.
    std::string path = name.rfind(top, 0) == 0 ? name.substr(top.size()) : name;
    if (path.empty() || path.back() == '/') continue;  // a folder
    if (!SafePath(path)) {
      *why = "a file in the zip points outside the app (" + name + ")";
      return false;
    }
    if (method != 0 && method != 8) {
      *why = name + ": zip method " + std::to_string(method);
      return false;
    }
    uint8_t lh[30];
    if (pread(fd, lh, 30, off_t(local)) != 30 || std::memcmp(lh, "PK\x03\x04", 4)) {
      *why = "the zip is damaged (" + name + ")";
      return false;
    }
    off_t data = off_t(local) + 30 + ZLe16(lh + 26) + ZLe16(lh + 28);
    ZipOut z;
    z.path = path;
    z.local = dir + "/z" + std::to_string(n_out++);
    z.size = usize;
    const int o = open(z.local.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (o < 0) {
      *why = "cannot write " + z.local;
      return false;
    }
    zng_stream s = {};
    if (method == 8 && zng_inflateInit2(&s, -15) != Z_OK) {
      close(o);
      *why = "inflate init failed";
      return false;
    }
    int64_t left = csize, written = 0;
    bool ok = true, end = false;
    while (ok && left > 0 && !end) {
      const ssize_t r =
          pread(fd, in.data(), size_t(std::min<int64_t>(left, int64_t(in.size()))), data);
      if (r <= 0) {
        ok = false;
        break;
      }
      data += r;
      left -= r;
      if (method == 0) {
        ok = write(o, in.data(), size_t(r)) == r;
        written += r;
        continue;
      }
      s.next_in = in.data();
      s.avail_in = uint32_t(r);
      while (ok && s.avail_in > 0 && !end) {
        s.next_out = outb.data();
        s.avail_out = uint32_t(outb.size());
        const int rc = zng_inflate(&s, Z_NO_FLUSH);
        if (rc != Z_OK && rc != Z_STREAM_END) {
          ok = false;
          break;
        }
        const size_t got = outb.size() - s.avail_out;
        if (got) {
          ok = write(o, outb.data(), got) == ssize_t(got);
          written += int64_t(got);
        }
        if (rc == Z_STREAM_END) end = true;
      }
    }
    if (method == 8) zng_inflateEnd(&s);
    ok = fsync(o) == 0 && ok;
    ok = close(o) == 0 && ok;
    out->push_back(z);
    if (!ok || written != int64_t(usize)) {
      *why = "the zip is damaged (" + name + ")";
      return false;
    }
    if (path == "eboot.bin" && usize >= (1u << 20)) eboot = true;
  }
  if (!eboot) {
    *why = "no eboot.bin (over 1 MB) in the zip";
    return false;
  }
  return true;
}

bool ReadManifest(const std::string& url, const std::string& text, Release* out,
                  std::string* why) {
  Json root;
  if (!JsonParser(text).Parse(&root) || root.type != Json::kObject) {
    *why = "the manifest is not JSON";
    return false;
  }
  if (root.Get("tag_name")) return ReadGitHubRelease(root, out, why);  // upd2
  const std::string app = root.Str("app");
  // XPS360 tid: XPS360's ids (PPSA93442 now, PPSA36001 before) all take it.
  if (!app.empty() && app != launcher::TitleId() && app != launcher::kTitleIdDefault &&
      app != "PPSA36001") {
    *why = "the manifest is for " + app + ", not " + launcher::TitleId();
    return false;
  }
  Release r;
  r.version = root.Str("version");
  r.build = int(root.Num("build", 0));
  r.date = root.Str("date");
  if (VersionParts(r.version).empty()) {
    *why = "the manifest names no version";
    return false;
  }
  if (const Json* n = root.Get("notes")) {
    std::vector<std::string> lines;
    if (n->type == Json::kArray) {
      for (const Json& l : n->a) {
        if (l.type == Json::kString) lines.push_back(l.s);
      }
    } else if (n->type == Json::kString) {
      size_t at = 0;
      while (at <= n->s.size()) {
        size_t nl = n->s.find('\n', at);
        if (nl == std::string::npos) nl = n->s.size();
        lines.push_back(n->s.substr(at, nl - at));
        at = nl + 1;
      }
    }
    for (std::string& l : lines) {
      const size_t a = l.find_first_not_of(" \t-*\xE2\x80\xA2");
      l = a == std::string::npos ? std::string() : l.substr(a);
      while (!l.empty() && (l.back() == ' ' || l.back() == '\r')) l.pop_back();
      if (!l.empty()) r.notes.push_back(l);
    }
  }
  net::Url base;
  if (!net::ParseUrl(url, &base)) {
    *why = "bad update address";
    return false;
  }
  const Json* files = root.Get("files");
  if (!files || files->type != Json::kArray || files->a.empty()) {
    *why = "the manifest lists no files";
    return false;
  }
  bool eboot = false;
  for (const Json& f : files->a) {
    if (f.type != Json::kObject) continue;
    File file;
    file.path = f.Str("path");
    const std::string u = f.Str("url").empty() ? file.path : f.Str("url");
    file.size = int64_t(f.Num("size", -1));
    file.sha256 = f.Str("sha256");
    for (char& c : file.sha256) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (!SafePath(file.path)) {
      *why = "the manifest names a file outside the app (" + file.path + ")";
      return false;
    }
    if (file.size <= 0 || !IsHex64(file.sha256)) {
      *why = file.path + " has no size or SHA-256 in the manifest";
      return false;
    }
    net::Url fu;
    if (!net::ResolveLocation(base, u, &fu)) {
      *why = "bad address for " + file.path;
      return false;
    }
    file.url = fu.Text();
    if (file.path == "eboot.bin") {
      if (file.size < (1 << 20)) {
        *why = "the manifest's eboot.bin is under 1 MB";
        return false;
      }
      eboot = true;
    }
    r.total += file.size;
    r.files.push_back(std::move(file));
  }
  if (!eboot) {
    *why = "the manifest has no eboot.bin";
    return false;
  }
  *out = std::move(r);
  return true;
}

void CheckWork(bool quiet) {
  __real_pthread_set_name_np(pthread_self(), "XPS360 upd check");
  const std::string url = cvars::ps5_update_url;
  MakeDirs(kWorkRoot);
  launcher::WriteSmallFile(kLastCheck, std::to_string(int64_t(time(nullptr))) + "\n");
  std::string body, why;
  bool reached = false;
  const auto t0 = Clock::now();
  const bool ok = FetchText(url, &body, &why, &reached);
  const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
  Release rel;
  std::lock_guard<std::mutex> lock(g_m);
  g_busy = false;
  if (!ok) {
    XELOGI("XPS360 upd: check of {} failed after {:.1f} s: {}", url, secs, why);
    g_state.stage = reached ? Stage::kBadManifest : Stage::kOffline;
    g_state.why = why;
    return;
  }
  std::string mwhy;
  if (!ReadManifest(url, body, &rel, &mwhy)) {
    XELOGE("XPS360 upd: manifest at {} not usable: {}", url, mwhy);
    g_state.stage = Stage::kBadManifest;
    g_state.why = mwhy;
    return;
  }
  const int cmp = CompareVersions(rel.version, rel.build, XPS360_VERSION_TEXT, XPS360_BUILD_NUMBER);
  XELOGI("XPS360 upd: newest {} (build {}, {} files, {:.1f} MB), this is {} (build {}): {}{}",
         rel.version, rel.build, rel.files.size(), rel.total / 1048576.0,
         XPS360_VERSION_TEXT, XPS360_BUILD_NUMBER, cmp > 0 ? "newer" : "not newer",
         quiet ? " (start-up check)" : "");
  g_state.why.clear();
  if (cmp > 0) {
    // XPS360 nt: the start-up check's find as a PS5 notification, once per
    // version (update/notified.txt).
    const std::string seen_file = std::string(kWorkRoot) + "/notified.txt";
    const std::string key = rel.version + " " + std::to_string(rel.build);
    if (quiet && launcher::ReadSmallFile(seen_file).find(key) == std::string::npos) {
      launcher::WriteSmallFile(seen_file, key + "\n");
      notify::Event("XPS360 " + ReleaseLabel(rel.version) + " is available",
                    "Settings > System > Updates");
    }
    g_state.release = std::move(rel);
    g_state.stage = Stage::kAvailable;
  } else {
    g_state.stage = Stage::kUpToDate;
  }
}

// ------------------------------------------------------------ install
bool CopyFile(const std::string& from, const std::string& to, std::string* why) {
  const int in = open(from.c_str(), O_RDONLY);
  if (in < 0) {
    *why = "cannot read " + from;
    return false;
  }
  const int out = open(to.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0777);
  if (out < 0) {
    *why = "cannot write " + to + " (" + std::strerror(errno) + ")";
    close(in);
    return false;
  }
  // rwx for all, as an FTP upload: the console's FTP server runs as another
  // user and could not replace a 0755 eboot of ours (seen on the console).
  fchmod(out, 0777);
  std::vector<char> buf(1 << 20);
  bool ok = true;
  ssize_t n;
  while ((n = read(in, buf.data(), buf.size())) > 0) {
    const char* p = buf.data();
    while (n > 0) {
      const ssize_t w = write(out, p, size_t(n));
      if (w <= 0) {
        ok = false;
        *why = "writing " + to + " failed (" + std::strerror(errno) + ")";
        break;
      }
      p += w;
      n -= w;
      g_install_done.fetch_add(w);
    }
    if (!ok) break;
  }
  if (n < 0) {
    ok = false;
    *why = "reading " + from + " failed";
  }
  ok = fsync(out) == 0 && ok;
  ok = close(out) == 0 && ok;
  close(in);
  if (!ok && why->empty()) *why = "writing " + to + " failed";
  return ok;
}

// .upd files a stopped install left in the app's folder.
void RemoveLeftovers() {
  const std::string app = AppDir();
  for (const std::string& dir : {app, app + "/sce_sys"}) {
    std::vector<std::string> names;
    if (!launcher::IsDir(dir)) continue;
    // Small folders: list with opendir.
    if (DIR* d = opendir(dir.c_str())) {
      while (dirent* e = readdir(d)) {
        const std::string n = e->d_name;
        if (n.size() > 4 && n.compare(n.size() - 4, 4, ".upd") == 0) names.push_back(n);
      }
      closedir(d);
    }
    for (const std::string& n : names) {
      XELOGI("XPS360 upd: removed leftover {}/{}", dir, n);
      std::remove((dir + "/" + n).c_str());
    }
  }
}

void Fail(const std::string& shown, const std::string& log) {
  XELOGE("XPS360 upd: install failed: {}", log);
  xe::FlushLog();
  std::lock_guard<std::mutex> lock(g_m);
  g_busy = false;
  g_state.stage = Stage::kFailed;
  g_state.why = shown;
}

void InstallWork(Release rel) {
  __real_pthread_set_name_np(pthread_self(), "XPS360 upd install");
  const std::string app = AppDir();
  XELOGI("XPS360 upd: installing {} (build {}) into {}: {} files, {:.1f} MB", rel.version,
         rel.build, app, rel.files.size(), rel.total / 1048576.0);
  // 1. The app's folder must take writes.
  {
    const std::string probe = app + "/.update-test";
    const int fd = open(probe.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    const bool ok = fd >= 0 && write(fd, "ok", 2) == 2;
    const std::string err = std::strerror(errno);
    if (fd >= 0) close(fd);
    std::remove(probe.c_str());
    if (!ok) {
      Fail("The app's folder can't be written. Update it by FTP instead.",
           "test write in " + app + ": " + err);
      return;
    }
  }
  // 2. Room: the download, the new files beside the old ones, a margin.
  {
    MakeDirs(kWork);
    int64_t have = 0;
    for (size_t i = 0; i < rel.files.size(); ++i) {
      const std::string w = std::string(kWork) + "/f" + std::to_string(i);
      have += std::max<int64_t>(0, FileSize(w)) + std::max<int64_t>(0, FileSize(w + ".partial"));
    }
    // upd2: a zip unpacks to about twice its size, beside the old files.
    const int64_t need = rel.total * (rel.zip ? 5 : 2) + (64ll << 20) - have;
    const int64_t free = freespace::FreeBytes("/data");
    XELOGI("XPS360 upd: /data free {} MB, needs {} MB", free >> 20, need >> 20);
    if (free >= 0 && free < need) {
      Fail("Not enough storage space: free up " + std::to_string((need - free) / 1048576 + 1) +
               " MB.",
           "no space");
      return;
    }
  }
  // 3. Download every file (8 ranged connections, SHA-256 checked).
  {
    std::lock_guard<std::mutex> lock(g_m);
    g_state.stage = Stage::kDownloading;
    g_state.total = rel.total;
  }
  g_done_before.store(0);
  int64_t moved = 0;
  double moved_s = 0;
  int conns = 0;
  for (size_t i = 0; i < rel.files.size(); ++i) {
    const File& f = rel.files[i];
    net::DownloadPlan plan;
    plan.urls = {f.url};
    plan.path = std::string(kWork) + "/f" + std::to_string(i);
    plan.expected_size = f.size;
    plan.sha256_hex = f.sha256;
    plan.connections = std::clamp(cvars::ps5_update_connections, 1, 16);
    plan.rcvbuf_bytes = 1 << 20;
    g_dl.done.store(0);
    g_dl.total.store(f.size);
    g_dl.stage.store(0);
    std::string why;
    const auto t0 = Clock::now();
    const net::DownloadResult r = net::DownloadFile(plan, &g_dl, &g_cancel, &why);
    const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
    XELOGI("XPS360 upd: {} ({:.1f} MB) {} in {:.1f} s{}{}", f.path, f.size / 1048576.0,
           net::DownloadResultName(r), secs, why.empty() ? "" : ": ", why);
    switch (r) {
      case net::DownloadResult::kOk:
        break;
      case net::DownloadResult::kCancelled: {
        std::lock_guard<std::mutex> lock(g_m);
        g_busy = false;
        g_state.stage = Stage::kCancelled;
        return;
      }
      case net::DownloadResult::kBadHash:
        Fail("The download of " + f.path +
                 " was damaged (its SHA-256 did not match). Nothing was changed.",
             f.path + ": SHA-256 mismatch");
        return;
      case net::DownloadResult::kNoSpace:
        Fail("Not enough storage space for the download.", f.path + ": no space");
        return;
      case net::DownloadResult::kOffline:
        Fail("The update server can't be reached. Nothing was changed.", f.path + ": " + why);
        return;
      default:
        Fail("The download failed (" + why + "). Nothing was changed.", f.path + ": " + why);
        return;
    }
    const int64_t fresh = f.size - g_dl.resumed_from.load();
    if (fresh > (1 << 20)) {
      moved += fresh;
      moved_s += secs;
    }
    conns = std::max(conns, g_dl.connections.load());
    g_done_before.fetch_add(f.size);
  }
  {
    std::lock_guard<std::mutex> lock(g_m);
    g_state.mbps = moved_s > 0 ? moved / 1048576.0 / moved_s : 0;
    g_state.connections = conns;
    g_state.stage = Stage::kInstalling;
  }
  XELOGI("XPS360 upd: downloaded {:.1f} MB at {:.1f} MB/s ({} connections)",
         moved / 1048576.0, moved_s > 0 ? moved / 1048576.0 / moved_s : 0.0, conns);

  // Where each file to install sits now: the downloads, or (upd2) the files
  // unpacked from the release zip.
  std::vector<std::string> sources;
  for (size_t i = 0; i < rel.files.size(); ++i) {
    sources.push_back(std::string(kWork) + "/f" + std::to_string(i));
  }
  const std::string zip_dir = std::string(kWork) + "/unzip";
  if (rel.zip) {
    std::vector<ZipOut> unpacked;
    std::string why;
    const bool unzipped = UnpackAppZip(sources[0], zip_dir, &unpacked, &why);
    std::remove(sources[0].c_str());
    if (!unzipped) {
      for (const ZipOut& z : unpacked) std::remove(z.local.c_str());
      rmdir(zip_dir.c_str());
      Fail("The update's zip could not be unpacked (" + why + "). Nothing was changed.", why);
      return;
    }
    rel.files.clear();
    sources.clear();
    rel.total = 0;
    for (const ZipOut& z : unpacked) {
      File f;
      f.path = z.path;
      f.size = z.size;
      rel.files.push_back(f);
      sources.push_back(z.local);
      rel.total += z.size;
      XELOGI("XPS360 upd: from the zip: {} ({:.1f} MB)", z.path, z.size / 1048576.0);
    }
  }

  // 4. Install: every file as <file>.upd beside its old one (on the disk),
  // then each old one kept as <file>.prev and the new one renamed over it.
  g_install_done.store(0);
  std::vector<std::string> upd;
  auto undo_upd = [&upd] {
    for (const std::string& u : upd) std::remove(u.c_str());
  };
  for (size_t i = 0; i < rel.files.size(); ++i) {
    const File& f = rel.files[i];
    const std::string target = app + "/" + f.path;
    const size_t slash = target.rfind('/');
    MakeDirs(target.substr(0, slash));
    const std::string& from = sources[i];
    const std::string u = target + ".upd";
    std::string why;
    std::remove(u.c_str());
    upd.push_back(u);
    if (!CopyFile(from, u, &why)) {
      undo_upd();
      Fail("Installing failed (" + why + "). Nothing was changed.", why);
      return;
    }
    if (FileSize(u) != f.size) {
      undo_upd();
      Fail("Installing failed: " + f.path + " came out the wrong size. Nothing was changed.",
           u + " size " + std::to_string(FileSize(u)));
      return;
    }
  }
  // The list of what is kept, for Roll back: line 1 the old version.
  std::string prev_list = std::string(XPS360_VERSION_TEXT) + " " +
                          std::to_string(XPS360_BUILD_NUMBER) + "\n";
  std::vector<std::pair<std::string, bool>> done;  // target, had an old one
  bool ok = true;
  std::string why;
  for (const File& f : rel.files) {
    const std::string target = app + "/" + f.path;
    const std::string prev = target + ".prev";
    const bool had = Exists(target);
    if (had) {
      std::remove(prev.c_str());
      if (link(target.c_str(), prev.c_str()) != 0) {
        const int64_t before = g_install_done.load();
        std::string cwhy;
        if (!CopyFile(target, prev, &cwhy)) {
          ok = false;
          why = "keeping the old " + f.path + ": " + cwhy;
          break;
        }
        g_install_done.store(before);
      }
    }
    if (std::rename((target + ".upd").c_str(), target.c_str()) != 0) {
      ok = false;
      why = "replacing " + f.path + ": " + std::strerror(errno);
      break;
    }
    done.emplace_back(target, had);
    prev_list += f.path + (had ? "\n" : " new\n");
  }
  if (ok) {
    ok = launcher::WriteSmallFile(app + "/" + kPrevList, prev_list);
    if (!ok) why = "writing " + std::string(kPrevList);
  }
  if (!ok) {
    // Every replaced file back (the old one from its .prev).
    for (const auto& [target, had] : done) {
      if (had) {
        std::rename((target + ".prev").c_str(), target.c_str());
      } else {
        std::remove(target.c_str());
      }
    }
    undo_upd();
    Fail("Installing failed (" + why + "). The old build was put back.", why);
    return;
  }
  for (const std::string& s : sources) std::remove(s.c_str());
  rmdir(zip_dir.c_str());
  rmdir(kWork);
  XELOGI("XPS360 upd: {} (build {}) installed; the old build kept as *.prev - restarting",
         rel.version, rel.build);
  xe::FlushLog();
  std::lock_guard<std::mutex> lock(g_m);
  g_busy = false;
  g_state.stage = Stage::kRestart;
  g_state.restart_to = ReleaseLabel(rel.version);
}

// update-prev.txt: "<version> <build>" then a kept file per line (" new" =
// it had no old one).
struct Kept {
  std::string version;
  std::vector<std::pair<std::string, bool>> files;  // path, new
};

Kept ReadKept() {
  Kept k;
  const std::string app = AppDir();
  const std::string text = launcher::ReadSmallFile(app + "/" + kPrevList);
  size_t at = 0;
  bool first = true;
  while (at < text.size()) {
    size_t nl = text.find('\n', at);
    if (nl == std::string::npos) nl = text.size();
    std::string line = text.substr(at, nl - at);
    at = nl + 1;
    if (line.empty()) continue;
    if (first) {
      first = false;
      k.version = line.substr(0, line.find(' '));
      continue;
    }
    const bool is_new = line.size() > 4 && line.compare(line.size() - 4, 4, " new") == 0;
    if (is_new) line.resize(line.size() - 4);
    if (SafePath(line)) k.files.emplace_back(line, is_new);
  }
  // Only with the old eboot really there.
  if (!Exists(app + "/eboot.bin.prev")) k.version.clear();
  return k;
}

void RollbackWork() {
  __real_pthread_set_name_np(pthread_self(), "XPS360 upd rollback");
  const std::string app = AppDir();
  const Kept k = ReadKept();
  if (k.version.empty()) {
    Fail("There is no earlier build to go back to.", "rollback: nothing kept");
    return;
  }
  XELOGI("XPS360 upd: rolling back to {} ({} files)", k.version, k.files.size());
  std::string why;
  for (const auto& [path, is_new] : k.files) {
    const std::string target = app + "/" + path;
    if (is_new) {
      std::remove(target.c_str());
      continue;
    }
    if (!Exists(target + ".prev")) continue;
    if (std::rename((target + ".prev").c_str(), target.c_str()) != 0) {
      why = path + ": " + std::strerror(errno);
      XELOGE("XPS360 upd: rollback of {} failed: {}", path, why);
    }
  }
  std::remove((app + "/" + kPrevList).c_str());
  if (!why.empty()) {
    Fail("Going back failed (" + why + ").", "rollback: " + why);
    return;
  }
  XELOGI("XPS360 upd: rolled back to {} - restarting", k.version);
  xe::FlushLog();
  std::lock_guard<std::mutex> lock(g_m);
  g_busy = false;
  g_state.stage = Stage::kRestart;
  g_state.restart_to = ReleaseLabel(k.version);
}

}  // namespace

const char* VersionText() { return XPS360_VERSION_TEXT; }
int BuildNumber() { return XPS360_BUILD_NUMBER; }
std::string BuildLabel() { return ReleaseLabel(XPS360_VERSION_TEXT); }

State Get() {
  State s;
  {
    std::lock_guard<std::mutex> lock(g_m);
    s = g_state;
  }
  if (std::string(cvars::ps5_update_url).empty() &&
      (s.stage == Stage::kIdle || s.stage == Stage::kNoUrl)) {
    s.stage = Stage::kNoUrl;
  }
  if (s.stage == Stage::kDownloading) {
    if (g_dl.stage.load() == 2) {
      s.stage = Stage::kVerifying;
      s.done = g_dl.done.load();
      s.total = std::max<int64_t>(1, g_dl.total.load());
    } else {
      s.done = g_done_before.load() + g_dl.done.load();
      s.total = std::max<int64_t>(1, s.release.total);
    }
    s.connections = g_dl.connections.load();
  } else if (s.stage == Stage::kInstalling) {
    s.done = g_install_done.load();
    s.total = std::max<int64_t>(1, s.release.total);
  }
  return s;
}

void StartCheck(bool quiet) {
  std::lock_guard<std::mutex> lock(g_m);
  if (g_busy) {
    if (!quiet) g_state.quiet = false;  // a press during the start-up check
    return;
  }
  if (std::string(cvars::ps5_update_url).empty()) {
    g_state.stage = Stage::kNoUrl;
    return;
  }
  g_busy = true;
  g_state.quiet = quiet;
  g_state.stage = Stage::kChecking;
  g_state.why.clear();
  std::thread(CheckWork, quiet).detach();
}

void Startup() {
  std::thread([] {
    __real_pthread_set_name_np(pthread_self(), "XPS360 upd start");
    RemoveLeftovers();
    if (!cvars::ps5_update_auto_check || std::string(cvars::ps5_update_url).empty()) return;
    const std::string last = launcher::ReadSmallFile(kLastCheck);
    const int64_t when = std::atoll(last.c_str());
    const int64_t now = int64_t(time(nullptr));
    if (when > 0 && now >= when && now - when < kCheckEveryS) {
      XELOGI("XPS360 upd: start-up check skipped (last one {} min ago)", (now - when) / 60);
      return;
    }
    StartCheck(true);
  }).detach();
}

void StartInstall() {
  std::lock_guard<std::mutex> lock(g_m);
  if (g_busy || g_state.release.files.empty()) return;
  g_busy = true;
  g_cancel.store(false);
  g_dl.done.store(0);
  g_dl.stage.store(0);
  g_done_before.store(0);
  g_state.stage = Stage::kDownloading;
  g_state.quiet = false;
  g_state.why.clear();
  g_state.mbps = 0;
  std::thread(InstallWork, g_state.release).detach();
}

void Cancel() { g_cancel.store(true); }

std::string PreviousBuild() {
  const Kept k = ReadKept();
  return k.version.empty() ? std::string() : ReleaseLabel(k.version);
}

void StartRollback() {
  std::lock_guard<std::mutex> lock(g_m);
  if (g_busy) return;
  g_busy = true;
  g_state.stage = Stage::kInstalling;
  std::thread(RollbackWork).detach();
}

}  // namespace xps360::xui::updater
