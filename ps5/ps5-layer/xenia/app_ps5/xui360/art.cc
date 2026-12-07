/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 art + metadata (ui3). See art.h.                                     *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/art.h"

#include <netinet/in.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <thread>

#include "third_party/stb/stb_image.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"

DEFINE_bool(ps5_ui_art_download, true,
            "XPS360 ui3: the new launcher downloads box art, backgrounds and "
            "game details from Microsoft's public servers (plain HTTP) into "
            "/data/xps360/launcher/art. Off: covers folder + cache only.",
            "XPS360");

extern "C" {
int sceNetInit(void);
int sceNetPoolCreate(const char* name, int size, int flags);
int sceNetResolverCreate(const char* name, int memid, int flags);
int sceNetResolverStartNtoa(int rid, const char* host, uint32_t* addr,
                            int timeout, int retry, int flags);
int sceNetResolverDestroy(int rid);
void __real_pthread_set_name_np(pthread_t thread, const char* name);
}

namespace xps360::xui::art {

namespace {

using launcher::ReadSmallFile;
using launcher::WriteSmallFile;

constexpr const char* kArtDir = "/data/xps360/launcher/art";
constexpr const char* kCoversDir = "/data/xps360/launcher/covers";
constexpr const char* kKindName[] = {"boxart", "background", "banner", "icon"};
constexpr const char* kKindFile[] = {"boxart.jpg", "background.jpg",
                                     "banner.png", "icon.png"};
constexpr int64_t k404Days = 14;

int64_t Now() { return int64_t(std::time(nullptr)); }

// ============================================================ HTTP (plain)
std::mutex g_dns_mutex;
std::map<std::string, uint32_t> g_dns;  // host -> IPv4 (network order)
int g_pool = -1;

// Our own DNS question over UDP (A record) to a public resolver: the
// console's own DNS may refuse names (custom DNS setups answer
// 0x8041013D = connection refused).
bool DnsUdp(const std::string& host, uint32_t server, uint32_t& addr) {
  uint8_t q[512];
  size_t n = 0;
  const uint16_t id = uint16_t(std::time(nullptr) * 2654435761u);
  const uint8_t head[12] = {uint8_t(id >> 8), uint8_t(id), 0x01, 0x00, 0, 1,
                            0, 0, 0, 0, 0, 0};
  std::memcpy(q, head, 12);
  n = 12;
  size_t start = 0;
  while (start <= host.size()) {
    size_t dot = host.find('.', start);
    if (dot == std::string::npos) dot = host.size();
    const size_t len = dot - start;
    if (len == 0 || len > 63 || n + len + 6 > sizeof(q)) return false;
    q[n++] = uint8_t(len);
    std::memcpy(q + n, host.data() + start, len);
    n += len;
    start = dot + 1;
  }
  q[n++] = 0;
  q[n++] = 0;
  q[n++] = 1;  // A
  q[n++] = 0;
  q[n++] = 1;  // IN
  const int s = socket(AF_INET, SOCK_DGRAM, 0);
  if (s < 0) return false;
  timeval tv = {2, 0};
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  sockaddr_in sa = {};
  sa.sin_family = AF_INET;
  sa.sin_port = htons(53);
  sa.sin_addr.s_addr = server;
  uint8_t r[1500];
  ssize_t got = -1;
  if (sendto(s, q, n, 0, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) ==
      ssize_t(n)) {
    got = recv(s, r, sizeof(r), 0);
  }
  close(s);
  if (got < 12 || r[0] != q[0] || r[1] != q[1] || (r[3] & 0x0F) != 0) {
    return false;
  }
  const int answers = (r[6] << 8) | r[7];
  size_t at = n;  // the question is echoed
  if (at > size_t(got)) return false;
  for (int i = 0; i < answers && at + 12 <= size_t(got); ++i) {
    // Name: a pointer (2 bytes) or labels.
    if ((r[at] & 0xC0) == 0xC0) {
      at += 2;
    } else {
      while (at < size_t(got) && r[at]) at += r[at] + 1;
      ++at;
    }
    if (at + 10 > size_t(got)) return false;
    const uint16_t type = uint16_t(r[at] << 8 | r[at + 1]);
    const uint16_t len = uint16_t(r[at + 8] << 8 | r[at + 9]);
    at += 10;
    if (type == 1 && len == 4 && at + 4 <= size_t(got)) {
      std::memcpy(&addr, r + at, 4);  // network order
      return addr != 0;
    }
    at += len;
  }
  return false;
}

bool Resolve(const std::string& host, uint32_t& addr, std::string& error) {
  std::lock_guard<std::mutex> lock(g_dns_mutex);
  auto it = g_dns.find(host);
  if (it != g_dns.end()) {
    addr = it->second;
    return true;
  }
  if (g_pool < 0) {
    sceNetInit();  // fine when the app already has
    g_pool = sceNetPoolCreate("xps360_art_dns", 16 * 1024, 0);
  }
  const int rid = sceNetResolverCreate("xps360_art", g_pool, 0);
  if (rid < 0) {
    error = fmt::format("resolver create {:08X}", uint32_t(rid));
    return false;
  }
  uint32_t a = 0;
  const int rc = sceNetResolverStartNtoa(rid, host.c_str(), &a, 0, 0, 0);
  sceNetResolverDestroy(rid);
  if (rc < 0 || !a) {
    // The console's DNS said no: ask public resolvers ourselves.
    static const uint8_t kServers[3][4] = {{1, 1, 1, 1}, {8, 8, 8, 8}, {9, 9, 9, 9}};
    for (const uint8_t* ip : kServers) {
      uint32_t server;
      std::memcpy(&server, ip, 4);
      if (DnsUdp(host, server, a)) {
        XELOGI("XPS360 art: {} resolved by {}.{}.{}.{} (system DNS {:08X})",
               host, ip[0], ip[1], ip[2], ip[3], uint32_t(rc));
        g_dns[host] = a;
        addr = a;
        return true;
      }
    }
    error = fmt::format("DNS {} failed {:08X} (public resolvers too)", host,
                        uint32_t(rc));
    return false;
  }
  g_dns[host] = a;
  addr = a;
  return true;
}

struct Response {
  int status = 0;
  std::string body, location;
};

bool SplitUrl(const std::string& url, std::string& host, std::string& path) {
  const std::string scheme = "http://";
  if (url.compare(0, scheme.size(), scheme) != 0) return false;
  const size_t slash = url.find('/', scheme.size());
  host = url.substr(scheme.size(), slash - scheme.size());
  path = slash == std::string::npos ? "/" : url.substr(slash);
  return !host.empty();
}

std::string Lower(std::string s) {
  for (char& c : s) c = char(std::tolower(uint8_t(c)));
  return s;
}

// One GET (no redirect handling). |offline| = DNS or connect failed.
bool GetOnce(const std::string& url, Response& out, std::string& error,
             bool& offline) {
  std::string host, path;
  if (!SplitUrl(url, host, path)) {
    error = "not an http:// URL: " + url;
    return false;
  }
  uint32_t addr = 0;
  if (!Resolve(host, addr, error)) {
    offline = true;
    return false;
  }
  const int s = socket(AF_INET, SOCK_STREAM, 0);
  if (s < 0) {
    error = "socket failed";
    return false;
  }
  timeval tv = {8, 0};
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  sockaddr_in sa = {};
  sa.sin_family = AF_INET;
  sa.sin_port = htons(80);
  sa.sin_addr.s_addr = addr;
  if (connect(s, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) != 0) {
    close(s);
    error = "connect " + host + " failed";
    offline = true;
    return false;
  }
  const std::string req = "GET " + path + " HTTP/1.1\r\nHost: " + host +
                          "\r\nUser-Agent: XPS360\r\nAccept: */*\r\n"
                          "Connection: close\r\n\r\n";
  if (send(s, req.data(), req.size(), 0) != ssize_t(req.size())) {
    close(s);
    error = "send failed";
    return false;
  }
  std::string raw;
  char buf[16384];
  for (;;) {
    const ssize_t n = recv(s, buf, sizeof(buf), 0);
    if (n <= 0) break;
    raw.append(buf, size_t(n));
    if (raw.size() > (16u << 20)) break;
  }
  close(s);
  const size_t head_end = raw.find("\r\n\r\n");
  if (head_end == std::string::npos || raw.compare(0, 5, "HTTP/") != 0) {
    error = "bad response (" + std::to_string(raw.size()) + " bytes)";
    return false;
  }
  const std::string head = Lower(raw.substr(0, head_end));
  const size_t sp = head.find(' ');
  out.status = sp == std::string::npos ? 0 : std::atoi(head.c_str() + sp + 1);
  auto header = [&](const char* name) -> std::string {
    const std::string key = std::string("\r\n") + name + ":";
    const size_t at = head.find(key);
    if (at == std::string::npos) return {};
    size_t b = at + key.size();
    const size_t e = head.find("\r\n", b);
    // Values from the original text (case kept for Location).
    std::string v = raw.substr(b, (e == std::string::npos ? head_end : e) - b);
    while (!v.empty() && v.front() == ' ') v.erase(v.begin());
    while (!v.empty() && (v.back() == ' ' || v.back() == '\r')) v.pop_back();
    return v;
  };
  out.location = header("location");
  std::string body = raw.substr(head_end + 4);
  if (Lower(header("transfer-encoding")).find("chunked") != std::string::npos) {
    std::string decoded;
    size_t at = 0;
    while (at < body.size()) {
      const size_t eol = body.find("\r\n", at);
      if (eol == std::string::npos) break;
      const size_t len = std::strtoul(body.c_str() + at, nullptr, 16);
      at = eol + 2;
      if (!len || at + len > body.size()) break;
      decoded.append(body, at, len);
      at += len + 2;
    }
    body.swap(decoded);
  } else if (const std::string cl = header("content-length"); !cl.empty()) {
    const size_t len = std::strtoul(cl.c_str(), nullptr, 10);
    if (body.size() > len) body.resize(len);
  }
  out.body.swap(body);
  return true;
}

bool HttpGet(std::string url, Response& out, std::string& error,
             bool& offline) {
  for (int hop = 0; hop < 4; ++hop) {
    out = Response();
    if (!GetOnce(url, out, error, offline)) return false;
    if (out.status >= 300 && out.status < 400 && !out.location.empty()) {
      url = out.location;
      if (url.compare(0, 7, "http://") != 0) {
        error = "redirect to " + url + " (only plain HTTP here)";
        return false;
      }
      continue;
    }
    return true;
  }
  error = "too many redirects";
  return false;
}

// ============================================================ text helpers
std::string DecodeEntities(const std::string& s) {
  std::string o;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] != '&') {
      o += s[i];
      continue;
    }
    const size_t semi = s.find(';', i);
    if (semi == std::string::npos || semi - i > 10) {
      o += s[i];
      continue;
    }
    const std::string e = s.substr(i + 1, semi - i - 1);
    uint32_t cp = 0;
    if (e == "amp") cp = '&';
    else if (e == "lt") cp = '<';
    else if (e == "gt") cp = '>';
    else if (e == "quot") cp = '"';
    else if (e == "apos") cp = '\'';
    else if (e == "nbsp") cp = ' ';
    else if (!e.empty() && e[0] == '#') {
      cp = e.size() > 1 && (e[1] == 'x' || e[1] == 'X')
               ? uint32_t(std::strtoul(e.c_str() + 2, nullptr, 16))
               : uint32_t(std::strtoul(e.c_str() + 1, nullptr, 10));
    }
    if (!cp) {
      o += s[i];
      continue;
    }
    if (cp < 0x80) {
      o += char(cp);
    } else if (cp < 0x800) {
      o += char(0xC0 | (cp >> 6));
      o += char(0x80 | (cp & 0x3F));
    } else {
      o += char(0xE0 | (cp >> 12));
      o += char(0x80 | ((cp >> 6) & 0x3F));
      o += char(0x80 | (cp & 0x3F));
    }
    i = semi;
  }
  return o;
}

// Plain text: entities decoded, markup removed, white space collapsed.
std::string CleanText(std::string s) {
  s = DecodeEntities(DecodeEntities(s));  // the catalog double-escapes HTML
  std::string o;
  bool tag = false, space = false;
  for (char c : s) {
    if (c == '<') {
      tag = true;
      continue;
    }
    if (tag) {
      if (c == '>') {
        tag = false;
        space = true;
      }
      continue;
    }
    if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
      space = true;
      continue;
    }
    if (space && !o.empty()) o += ' ';
    space = false;
    o += c;
  }
  return o;
}

std::string XmlTag(const std::string& xml, const char* name) {
  for (const std::string open : {std::string("<live:") + name, std::string("<") + name}) {
    size_t at = 0;
    while ((at = xml.find(open, at)) != std::string::npos) {
      const char next = xml[at + open.size()];
      if (next != '>' && next != ' ') {
        at += open.size();
        continue;
      }
      const size_t gt = xml.find('>', at);
      const std::string close = "</" + open.substr(1) + ">";
      const size_t end = xml.find(close, gt);
      if (gt == std::string::npos || end == std::string::npos) break;
      return xml.substr(gt + 1, end - gt - 1);
    }
  }
  return {};
}

std::string JsonEscape(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') {
      o += '\\';
      o += c;
    } else if (uint8_t(c) < 0x20) {
      o += ' ';
    } else {
      o += c;
    }
  }
  return o;
}

std::string JsonField(const std::string& json, const char* key) {
  const std::string k = std::string("\"") + key + "\":\"";
  const size_t at = json.find(k);
  if (at == std::string::npos) return {};
  std::string o;
  for (size_t i = at + k.size(); i < json.size(); ++i) {
    if (json[i] == '\\' && i + 1 < json.size()) {
      o += json[++i];
    } else if (json[i] == '"') {
      break;
    } else {
      o += json[i];
    }
  }
  return o;
}

// ============================================================ state
struct Title {
  uint32_t tid = 0;
  std::string file[size_t(Kind::kCount)];  // the picture on disk ("" = none)
  bool user[size_t(Kind::kCount)] = {};
  Meta meta;
  int tries = 0;
  int64_t next_try = 0;
  bool done = false;  // fetched (or settled) this run
  uint32_t gen = 0;   // XPS360 cov: bumped when its files change
};

std::mutex g_mutex;
std::condition_variable g_fetch_cv, g_decode_cv;
std::map<uint32_t, Title> g_titles;
std::vector<uint32_t> g_order;
uint32_t g_focus = 0;
bool g_started = false;
bool g_offline = false;
int64_t g_offline_until = 0;
using Key = std::pair<uint32_t, Kind>;
std::deque<Key> g_decode_queue;
std::set<Key> g_inflight;
std::deque<Decoded> g_out;

std::string Dir(uint32_t tid) { return fmt::format("{}/{:08x}", kArtDir, tid); }

bool Exists(const std::string& path) {
  struct stat st {};
  return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
}

// Files on disk for one title (user covers first). g_mutex held.
void Look(Title& t) {
  for (size_t k = 0; k < size_t(Kind::kCount); ++k) {
    t.file[k].clear();
    t.user[k] = false;
  }
  for (const std::string id :
       {fmt::format("{:08X}", t.tid), fmt::format("{:08x}", t.tid)}) {
    for (const char* ext : {".jpg", ".png", ".jpeg"}) {
      const std::string box = std::string(kCoversDir) + "/" + id + ext;
      if (t.file[0].empty() && Exists(box)) {
        t.file[0] = box;
        t.user[0] = true;
      }
      const std::string bg = std::string(kCoversDir) + "/" + id + "-background" + ext;
      if (t.file[1].empty() && Exists(bg)) {
        t.file[1] = bg;
        t.user[1] = true;
      }
    }
  }
  for (size_t k = 0; k < size_t(Kind::kCount); ++k) {
    const std::string f = Dir(t.tid) + "/" + kKindFile[k];
    if (t.file[k].empty() && Exists(f)) t.file[k] = f;
  }
  const std::string json = ReadSmallFile(Dir(t.tid) + "/meta.json");
  if (!json.empty()) {
    t.meta.title = JsonField(json, "title");
    t.meta.developer = JsonField(json, "developer");
    t.meta.publisher = JsonField(json, "publisher");
    t.meta.release = JsonField(json, "release");
    t.meta.description = JsonField(json, "description");
    t.meta.known = true;
  }
}

// state.txt: "<what> <ok|404|err> <epoch>" per line.
std::map<std::string, std::pair<std::string, int64_t>> LoadState(uint32_t tid) {
  std::map<std::string, std::pair<std::string, int64_t>> m;
  const std::string text = ReadSmallFile(Dir(tid) + "/state.txt");
  size_t at = 0;
  while (at < text.size()) {
    size_t nl = text.find('\n', at);
    if (nl == std::string::npos) nl = text.size();
    char what[32] = {}, st[16] = {};
    long long when = 0;
    if (std::sscanf(text.substr(at, nl - at).c_str(), "%31s %15s %lld", what, st,
                    &when) == 3) {
      m[what] = {st, when};
    }
    at = nl + 1;
  }
  return m;
}

void SaveState(uint32_t tid,
               const std::map<std::string, std::pair<std::string, int64_t>>& m) {
  std::string text;
  for (const auto& [what, v] : m) {
    text += fmt::format("{} {} {}\n", what, v.first, v.second);
  }
  WriteSmallFile(Dir(tid) + "/state.txt", text);
}

bool LooksLikeImage(const std::string& b) {
  return b.size() > 64 &&
         ((uint8_t(b[0]) == 0xFF && uint8_t(b[1]) == 0xD8) ||
          (uint8_t(b[0]) == 0x89 && b[1] == 'P'));
}

// Fetches what is missing for one title. False on a network error (retry
// later); the caller holds no lock.
bool Fetch(uint32_t tid) {
  const std::string dir = Dir(tid);
  mkdir("/data/xps360/launcher", 0777);
  mkdir(kArtDir, 0777);
  mkdir(dir.c_str(), 0777);
  auto state = LoadState(tid);
  const int64_t now = Now();
  auto recent_404 = [&](const std::string& what) {
    auto it = state.find(what);
    return it != state.end() && it->second.first == "404" &&
           now - it->second.second < k404Days * 86400;
  };
  bool have[size_t(Kind::kCount)];
  bool meta_known;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    const Title& t = g_titles[tid];
    for (size_t k = 0; k < size_t(Kind::kCount); ++k) have[k] = !t.file[k].empty();
    meta_known = t.meta.known;
  }
  const std::string media = fmt::format("66acd000-77fe-1000-9115-d802{:08x}", tid);
  std::map<std::string, std::string> listed;  // file name -> URL (catalog)
  bool net_error = false;
  std::string error;
  bool offline = false;
  // 1. Catalog: details + the exact image list.
  const bool need_images = !have[0] || !have[1] || !have[2] || !have[3];
  if ((!meta_known || need_images) && !recent_404("meta")) {
    const std::string url =
        "http://catalog.xboxlive.com/Catalog/Catalog.asmx/Query?methodName="
        "FindGames&Names=Locale&Values=en-US&Names=LegalLocale&Values=en-US&"
        "Names=Store&Values=1&Names=PageSize&Values=1&Names=PageNum&Values=1&"
        "Names=DetailView&Values=5&Names=OfferFilterLevel&Values=1&Names="
        "MediaIds&Values=" + media +
        "&Names=UserTypes&Values=2&Names=MediaTypes&Values=1&Names=MediaTypes&"
        "Values=21&Names=MediaTypes&Values=23&Names=MediaTypes&Values=37&"
        "Names=MediaTypes&Values=46";
    Response r;
    const auto t0 = std::chrono::steady_clock::now();
    if (!HttpGet(url, r, error, offline)) {
      XELOGW("XPS360 art: {:08X} catalog: {}", tid, error);
      if (offline) return false;
      net_error = true;
    } else if (r.status == 200 && r.body.find("<entry") != std::string::npos) {
      Meta m;
      m.title = CleanText(XmlTag(r.body, "fullTitle"));
      m.developer = CleanText(XmlTag(r.body, "developer"));
      m.publisher = CleanText(XmlTag(r.body, "publisher"));
      m.release = CleanText(XmlTag(r.body, "releaseDate")).substr(0, 10);
      m.description = CleanText(XmlTag(r.body, "reducedDescription"));
      if (m.description.empty()) m.description = CleanText(XmlTag(r.body, "description"));
      m.known = true;
      WriteSmallFile(dir + "/meta.json",
                     "{\"title\":\"" + JsonEscape(m.title) + "\",\"developer\":\"" +
                         JsonEscape(m.developer) + "\",\"publisher\":\"" +
                         JsonEscape(m.publisher) + "\",\"release\":\"" +
                         JsonEscape(m.release) + "\",\"description\":\"" +
                         JsonEscape(m.description) + "\"}\n");
      for (size_t at = 0;
           (at = r.body.find("fileUrl>", at)) != std::string::npos;) {
        at += 8;
        const size_t end = r.body.find('<', at);
        const std::string u = DecodeEntities(r.body.substr(at, end - at));
        const std::string name = u.substr(u.find_last_of('/') + 1);
        // Prefer en-US (1033) when a picture is listed per locale.
        if (!listed.count(name) || u.find("/1033/") != std::string::npos) {
          listed[name] = u;
        }
      }
      state["meta"] = {"ok", now};
      std::lock_guard<std::mutex> lock(g_mutex);
      g_titles[tid].meta = m;
      XELOGI("XPS360 art: {:08X} details '{}' ({}, {}), {} pictures listed, {} ms",
             tid, m.title, m.publisher, m.release, listed.size(),
             std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - t0)
                 .count());
    } else {
      state["meta"] = {"404", now};
      XELOGI("XPS360 art: {:08X} not in the catalog (HTTP {})", tid, r.status);
    }
  }
  // 2. Pictures.
  for (size_t k = 0; k < size_t(Kind::kCount) && !net_error; ++k) {
    if (have[k] || recent_404(kKindName[k])) continue;
    std::vector<std::string> urls;
    if (k == size_t(Kind::kIcon)) {
      urls.push_back(fmt::format(
          "http://image.xboxlive.com/global/t.{:08x}/icon/0/8000", tid));
    } else {
      const char* name = k == 0 ? "boxartlg.jpg" : k == 1 ? "background.jpg" : "banner.png";
      if (listed.count(name)) urls.push_back(listed[name]);
      for (int lcid : {1033, 2057}) {
        const std::string u = fmt::format(
            "http://download.xbox.com/content/images/{}/{}/{}", media, lcid, name);
        if (std::find(urls.begin(), urls.end(), u) == urls.end()) urls.push_back(u);
      }
    }
    bool got = false, any_error = false;
    for (const std::string& u : urls) {
      Response r;
      const auto t0 = std::chrono::steady_clock::now();
      if (!HttpGet(u, r, error, offline)) {
        XELOGW("XPS360 art: {:08X} {}: {}", tid, kKindName[k], error);
        any_error = true;
        if (offline) return false;
        break;
      }
      if (r.status == 200 && LooksLikeImage(r.body)) {
        const std::string path = dir + "/" + kKindFile[k];
        if (WriteSmallFile(path, r.body)) {
          std::lock_guard<std::mutex> lock(g_mutex);
          g_titles[tid].file[k] = path;
        }
        state[kKindName[k]] = {"ok", now};
        XELOGI("XPS360 art: {:08X} {} {} KiB ({} ms)", tid, kKindName[k],
               r.body.size() >> 10,
               std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now() - t0)
                   .count());
        got = true;
        break;
      }
    }
    if (!got && !any_error) {
      state[kKindName[k]] = {"404", now};
      XELOGI("XPS360 art: {:08X} {} not found", tid, kKindName[k]);
    }
    net_error |= any_error;
  }
  SaveState(tid, state);
  return !net_error;
}

void FetchLoop() {
  __real_pthread_set_name_np(pthread_self(), "XPS360 UI art");
  for (;;) {
    uint32_t tid = 0;
    {
      std::unique_lock<std::mutex> lock(g_mutex);
      const int64_t now = Now();
      if (cvars::ps5_ui_art_download && !(g_offline && now < g_offline_until)) {
        std::vector<uint32_t> order;
        if (g_focus) order.push_back(g_focus);
        order.insert(order.end(), g_order.begin(), g_order.end());
        for (uint32_t id : order) {
          Title& t = g_titles[id];
          if (t.tid && !t.done && t.tries < 3 && t.next_try <= now) {
            tid = id;
            break;
          }
        }
      }
      // Nothing to do: wait for new titles / focus, or the retry time.
      if (!tid) g_fetch_cv.wait_for(lock, std::chrono::seconds(5));
    }
    if (!tid) continue;
    const bool ok = Fetch(tid);
    std::lock_guard<std::mutex> lock(g_mutex);
    Title& t = g_titles[tid];
    if (ok) {
      t.done = true;
      g_offline = false;
    } else {
      ++t.tries;
      t.next_try = Now() + 120;
      g_offline = true;
      g_offline_until = Now() + 120;
      XELOGW("XPS360 art: network trouble - next try in 2 minutes ({})",
             fmt::format("{:08X} try {}", tid, t.tries));
    }
    g_fetch_cv.notify_all();  // go on with the next title at once
  }
}

void DecodeLoop() {
  __real_pthread_set_name_np(pthread_self(), "XPS360 UI decode");
  for (;;) {
    Key key;
    std::string path;
    uint32_t gen = 0;
    {
      std::unique_lock<std::mutex> lock(g_mutex);
      g_decode_cv.wait(lock, [] { return !g_decode_queue.empty() && g_out.size() < 6; });
      key = g_decode_queue.front();
      g_decode_queue.pop_front();
      path = g_titles[key.first].file[size_t(key.second)];
      gen = g_titles[key.first].gen;
    }
    Decoded d{key.first, key.second, {}};
    const std::string data = ReadSmallFile(path);
    int w = 0, h = 0, n = 0;
    if (uint8_t* px = stbi_load_from_memory(
            reinterpret_cast<const uint8_t*>(data.data()), int(data.size()), &w, &h,
            &n, 4)) {
      if (w <= 4096 && h <= 4096) {
        d.image.w = w;
        d.image.h = h;
        d.image.rgba.assign(px, px + size_t(w) * h * 4);
      }
      stbi_image_free(px);
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_titles[key.first].gen != gen) {
      // XPS360 cov: its file changed while decoding (the new one is asked for).
      g_inflight.erase(key);
      continue;
    }
    if (!d.image.w) {
      XELOGW("XPS360 art: {} did not decode", path);
      g_titles[key.first].file[size_t(key.second)].clear();
      g_inflight.erase(key);
      continue;
    }
    g_out.push_back(std::move(d));
  }
}

}  // namespace

void Start() {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_started) return;
  g_started = true;
  std::thread(FetchLoop).detach();
  std::thread(DecodeLoop).detach();
}

void SetTitles(const std::vector<uint32_t>& title_ids) {
  std::lock_guard<std::mutex> lock(g_mutex);
  g_order.clear();
  for (uint32_t tid : title_ids) {
    if (!tid) continue;
    g_order.push_back(tid);
    Title& t = g_titles[tid];
    if (!t.tid) {
      t.tid = tid;
      Look(t);
    }
  }
  g_fetch_cv.notify_all();
}

void SetFocus(uint32_t title_id) {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_focus == title_id) return;
  g_focus = title_id;
  g_fetch_cv.notify_all();
}

bool Want(uint32_t title_id, Kind kind) {
  if (!title_id) return false;
  std::lock_guard<std::mutex> lock(g_mutex);
  auto it = g_titles.find(title_id);
  if (it == g_titles.end() || it->second.file[size_t(kind)].empty()) return false;
  const Key key{title_id, kind};
  if (g_inflight.insert(key).second) {
    g_decode_queue.push_front(key);  // newest request first
    g_decode_cv.notify_all();
  } else {
    // XPS360 go3: asked again while still queued (a prefetched neighbour
    // that got the focus): to the front again.
    auto q = std::find(g_decode_queue.begin(), g_decode_queue.end(), key);
    if (q != g_decode_queue.end() && q != g_decode_queue.begin()) {
      g_decode_queue.erase(q);
      g_decode_queue.push_front(key);
    }
  }
  return true;
}

std::vector<Decoded> TakeDecoded(size_t max) {
  std::vector<Decoded> out;
  std::lock_guard<std::mutex> lock(g_mutex);
  while (!g_out.empty() && out.size() < max) {
    g_inflight.erase({g_out.front().title_id, g_out.front().kind});
    out.push_back(std::move(g_out.front()));
    g_out.pop_front();
  }
  if (!out.empty()) g_decode_cv.notify_all();
  return out;
}

Meta GetMeta(uint32_t title_id) {
  std::lock_guard<std::mutex> lock(g_mutex);
  auto it = g_titles.find(title_id);
  return it == g_titles.end() ? Meta() : it->second.meta;
}

std::string Summary() {
  std::lock_guard<std::mutex> lock(g_mutex);
  int box = 0, bg = 0, meta = 0, user = 0;
  for (uint32_t tid : g_order) {
    const Title& t = g_titles[tid];
    box += !t.file[0].empty();
    bg += !t.file[1].empty();
    meta += t.meta.known;
    user += t.user[0];
  }
  return fmt::format("{} games: box art {} ({} own covers), backgrounds {}, "
                     "details {}{}",
                     g_order.size(), box, user, bg, meta,
                     g_offline ? ", offline" : "");
}

// ============================================================ own pictures
// XPS360 cov (GitHub issue #19): Game Options > Cover art.
namespace {
std::vector<std::string> OwnFiles(uint32_t tid, Kind kind) {
  std::vector<std::string> out;
  for (const std::string id : {fmt::format("{:08X}", tid), fmt::format("{:08x}", tid)}) {
    for (const char* ext : {".jpg", ".png", ".jpeg"}) {
      const std::string f = std::string(kCoversDir) + "/" + id +
                            (kind == Kind::kBackground ? "-background" : "") + ext;
      if (Exists(f) && std::find(out.begin(), out.end(), f) == out.end()) out.push_back(f);
    }
  }
  return out;
}

// The title's files changed: look again, drop what was decoded, fetch again
// (a removed picture: the cache or the network gives it back). g_mutex held.
void Reload(uint32_t tid) {
  Title& t = g_titles[tid];
  t.tid = tid;
  ++t.gen;
  Look(t);
  t.done = false;
  t.tries = 0;
  t.next_try = 0;
  for (auto it = g_decode_queue.begin(); it != g_decode_queue.end();) {
    if (it->first == tid) {
      g_inflight.erase(*it);
      it = g_decode_queue.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = g_out.begin(); it != g_out.end();) {
    if (it->title_id == tid) {
      g_inflight.erase({it->title_id, it->kind});
      it = g_out.erase(it);
    } else {
      ++it;
    }
  }
  g_fetch_cv.notify_all();
  g_decode_cv.notify_all();
}
}  // namespace

Source SourceOf(uint32_t title_id, Kind kind) {
  if (!title_id) return Source::kNone;
  if (!OwnFiles(title_id, kind).empty()) return Source::kOwn;
  return Exists(Dir(title_id) + "/" + kKindFile[size_t(kind)]) ? Source::kDownloaded
                                                                : Source::kNone;
}

bool SetOwn(uint32_t title_id, Kind kind, const std::string& picture, std::string* error) {
  auto fail = [&](const char* why) {
    if (error) *error = why;
    XELOGW("XPS360 cov: {:08X} {} from {} not set: {}", title_id,
           kKindName[size_t(kind)], picture, why);
    return false;
  };
  if (!title_id || (kind != Kind::kBoxart && kind != Kind::kBackground)) {
    return fail("This game's title id is not known yet: open it once from the library, then come back.");
  }
  struct stat st {};
  if (stat(picture.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
    return fail("The picture is not there any more.");
  }
  if (st.st_size > (64 << 20)) return fail("The picture is too big (4096 x 4096 at most).");
  const std::string data = ReadSmallFile(picture);
  const bool png = data.size() > 8 && uint8_t(data[0]) == 0x89 && data[1] == 'P';
  const bool jpg = data.size() > 8 && uint8_t(data[0]) == 0xFF && uint8_t(data[1]) == 0xD8;
  int w = 0, h = 0, n = 0;
  if ((!png && !jpg) ||
      !stbi_info_from_memory(reinterpret_cast<const uint8_t*>(data.data()),
                             int(data.size()), &w, &h, &n)) {
    return fail("Not a JPG or PNG picture.");
  }
  if (w > 4096 || h > 4096) return fail("The picture is too big (4096 x 4096 at most).");
  mkdir("/data/xps360/launcher", 0777);
  mkdir(kCoversDir, 0777);
  const std::string dst = fmt::format("{}/{:08X}{}{}", kCoversDir, title_id,
                                      kind == Kind::kBackground ? "-background" : "",
                                      png ? ".png" : ".jpg");
  const std::string tmp = dst + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) return fail("The picture could not be saved.");
  const bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size();
  if (std::fclose(f) != 0 || !ok) {
    std::remove(tmp.c_str());
    return fail("The picture could not be saved.");
  }
  std::lock_guard<std::mutex> lock(g_mutex);
  for (const std::string& old : OwnFiles(title_id, kind)) {
    if (old != dst) std::remove(old.c_str());
  }
  if (std::rename(tmp.c_str(), dst.c_str()) != 0) {
    std::remove(tmp.c_str());
    return fail("The picture could not be saved.");
  }
  XELOGI("XPS360 cov: {:08X} {} = {} ({}x{}, from {})", title_id, kKindName[size_t(kind)],
         dst, w, h, picture);
  Reload(title_id);
  return true;
}

bool ClearOwn(uint32_t title_id) {
  if (!title_id) return false;
  std::lock_guard<std::mutex> lock(g_mutex);
  int removed = 0;
  for (Kind k : {Kind::kBoxart, Kind::kBackground}) {
    for (const std::string& f : OwnFiles(title_id, k)) removed += std::remove(f.c_str()) == 0;
  }
  XELOGI("XPS360 cov: {:08X} own pictures removed ({})", title_id, removed);
  Reload(title_id);
  return removed > 0;
}

}  // namespace xps360::xui::art
