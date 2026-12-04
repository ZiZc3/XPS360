/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 notify (trophy). See notify.h.                                      *
 * The JSON layout, the pacing and the relay are PS5SX2's (Swordpdf),         *
 * ps5/coreorbis/orbis-shims/ProsperoNotify.cpp, GPL-3.0-or-later - its notes *
 * kept below where they apply.                                               *
 ******************************************************************************
 */
// SPDX-License-Identifier: GPL-3.0-or-later

#include "xenia/app_ps5/xui360/notify.h"
#include "xenia/app_ps5/xui360/i18n.h"  // XPS360 lang

#include <pthread.h>
#include <sys/stat.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <ctime>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include "third_party/stb/stb_image.h"
#define STB_IMAGE_WRITE_STATIC  // XPS360 tnl
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "third_party/stb/stb_image_write.h"
#include "third_party/zlib-ng/zlib-ng.h"
#include "xenia/app_ps5/xps360_library.h"
#include "xenia/app_ps5/xui360/assets/notify_payload.h"
#include "xenia/base/cvar.h"  // XPS360 nt
#include "xenia/base/logging.h"

DEFINE_bool(ps5_notifications, true,
            "XPS360 nt: XPS360's own events (System Update installed, Trainers "
            "Pack downloaded, an XPS360 update out, a game added, an update "
            "installed for a game) as PS5 system notifications. Trophies "
            "follow Achievement style, not this.",
            "XPS360");

extern "C" {
int sceNetSocket(const char* name, int domain, int type, int protocol);
int sceNetSocketClose(int s);
int sceNetConnect(int s, const void* addr, unsigned addrlen);
int sceNetSend(int s, const void* buf, size_t len, int flags);
int sceNetRecv(int s, void* buf, size_t len, int flags);
int sceNetSetsockopt(int s, int level, int opt, const void* val, unsigned len);
void __real_pthread_set_name_np(pthread_t thread, const char* name);
}

namespace xps360::xui::notify {

namespace {

using Clock = std::chrono::steady_clock;
constexpr const char* kTrophyDir = "/data/xps360/launcher/trophy";
// PS5SX2 (2026-10-05): sound ids the system plays itself, and the channel
// that follows the user's trophy-notification settings, like a real trophy.
constexpr const char* kSoundTrophy = "psfx_trophy_toast";
constexpr const char* kSoundPlatinum = "psfx_platinum_trophy_toast";
constexpr const char* kChannelTrophies = "Trophies";
// PS5SX2: "a rich toast waits until the hold set at the game's start has
// passed and until kRichGap after the one before."
constexpr auto kGap = std::chrono::milliseconds(6500);

// XPS360 nt: app events - PS5SX2's channel that always shows; no
// soundEffect = the system's own notification sound.
constexpr const char* kChannelEvents = "ServiceFeedback";

struct Request {
  std::string message, sub, icon;
  bool platinum = false;
  bool event = false;  // XPS360 nt: an app event, not a trophy
  std::function<void()> failed;
};
// XPS360 nt: one relay at a time (the worker's and Event(now)'s).
std::mutex g_send_mutex;

struct Shared {
  std::mutex lock;
  std::condition_variable wake;
  std::deque<Request> queue;
  bool started = false;
  Clock::time_point hold_until{};
};
Shared& S() {
  static Shared* const s = new Shared();  // the worker waits on it for good
  return *s;
}

std::string Quote(const std::string& s) {
  std::string out = "\"";
  for (const unsigned char c : s) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += char(c);
    } else if (c == '\n') {
      out += "\\n";
    } else if (c < 0x20) {
      char esc[8];
      std::snprintf(esc, sizeof(esc), "\\u%04x", c);
      out += esc;
    } else {
      out += char(c);  // UTF-8 passes through
    }
  }
  return out + "\"";
}

// PS5SX2 RichPayload: the SDK notify sample's layout (LightningMods,
// GPL-3.0-or-later) - InteractiveToastTemplateB, useCaseId IDC, viewData
// {icon Url, message, subMessage}, createdDateTime, localNotificationId.
std::string Payload(const Request& r) {
  struct timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  struct tm tm;
  gmtime_r(&ts.tv_sec, &tm);
  char created[48];
  std::snprintf(created, sizeof(created), "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ",
                tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min,
                tm.tm_sec, int(ts.tv_nsec / 1000000));
  static std::atomic<unsigned> count{0};
  char id[16];
  std::snprintf(id, sizeof(id), "%u",
                unsigned(100000000u + (unsigned(ts.tv_sec) % 800000u) * 1000u +
                         count.fetch_add(1) % 1000u));
  std::string j =
      "{\"rawData\":{\"viewTemplateType\":\"InteractiveToastTemplateB\","
      "\"channelType\":" + Quote(r.event ? kChannelEvents : kChannelTrophies) +
      ",\"useCaseId\":\"IDC\",";
  if (!r.event) {
    j += "\"soundEffect\":" + Quote(r.platinum ? kSoundPlatinum : kSoundTrophy) + ",";
  }
  j += "\"toastOverwriteType\":\"No\",\"isImmediate\":true,\"priority\":100,"
      "\"viewData\":{";
  if (!r.icon.empty()) {
    j += "\"icon\":{\"type\":\"Url\",\"parameters\":{\"url\":" + Quote(r.icon) + "}},";
  }
  j += "\"message\":{\"body\":" + Quote(r.message) + "}";
  if (!r.sub.empty()) j += ",\"subMessage\":{\"body\":" + Quote(r.sub) + "}";
  j += "}},\"createdDateTime\":" + Quote(created) +
       ",\"localNotificationId\":" + Quote(id) + "}";
  return j;
}

// The relay with this JSON to the payload loader; |answer| = what the
// payload wrote ("rc <hex>"). False = not sent (no loader, too big...).
bool SendViaLoader(const std::string& json, std::string* answer) {
  if (json.size() + 1 >= kNotifyJsonRoom) {
    *answer = "payload too large";
    return false;
  }
  std::vector<unsigned char> elf(kNotifyPayload, kNotifyPayload + kNotifyPayloadSize);
  std::memcpy(elf.data() + kNotifyJsonAt, json.data(), json.size());
  elf[kNotifyJsonAt + json.size()] = 0;
  struct NetSockaddrIn {
    uint8_t len, family;
    uint16_t port;
    uint32_t addr;
    uint16_t vport;
    uint8_t zero[6];
  };
  const int s = sceNetSocket("xps360notify", 2, 1, 6);
  if (s < 0) {
    *answer = "socket failed";
    return false;
  }
  // PS5SX2: the loader keeps the connection until the payload ends (it
  // sleeps 3 s after posting): waiting keeps toasts in order.
  const int io_tmo = 5000000, conn_tmo = 1000000;
  sceNetSetsockopt(s, 0xffff, 0x1105, &io_tmo, sizeof(io_tmo));
  sceNetSetsockopt(s, 0xffff, 0x1106, &io_tmo, sizeof(io_tmo));
  sceNetSetsockopt(s, 0xffff, 0x1109, &conn_tmo, sizeof(conn_tmo));
  const uint16_t port = 9021;
  const NetSockaddrIn addr = {sizeof(NetSockaddrIn), 2,
                              uint16_t((port << 8) | (port >> 8)), 0x0100007f, 0, {0}};
  if (sceNetConnect(s, &addr, sizeof(addr)) < 0) {
    sceNetSocketClose(s);
    *answer = "no payload loader on 127.0.0.1:9021";
    return false;
  }
  const unsigned char* p = elf.data();
  size_t n = elf.size();
  while (n) {
    const int put = sceNetSend(s, p, n, 0);
    if (put <= 0) {
      sceNetSocketClose(s);
      *answer = "send failed";
      return false;
    }
    p += put;
    n -= size_t(put);
  }
  char reply[64] = {};
  size_t got = 0;
  while (got + 1 < sizeof(reply)) {
    const int r = sceNetRecv(s, reply + got, sizeof(reply) - 1 - got, 0);
    if (r <= 0) break;
    got += size_t(r);
    if (std::memchr(reply, '\n', got)) break;
  }
  sceNetSocketClose(s);
  *answer = got ? std::string(reply, got) : "no answer";
  while (!answer->empty() && (answer->back() == '\n' || answer->back() == '\r')) {
    answer->pop_back();
  }
  return true;
}

// PS5SX2 OrbisToastPath: the system UI opens the picture in its own view of
// the file system; with some set-ups it has no /data but /user/data (the
// same folder). XPS360 (2026-11-26, this console): the system UI failed on
// every /data/... picture ("scePssNativeFileOpen - Failed to open file",
// 0x80020002) and opened /user/data/... - and the app cannot stat /user/data
// to check, as PS5SX2 does - so a /data/ path is always given as /user/data/.
std::string ToastPath(const std::string& s) {
  if (s.rfind("/data/", 0) != 0) return s;
  return "/user" + s;
}
void Worker() {
  __real_pthread_set_name_np(pthread_self(), "XPS360 notify");
  Clock::time_point last{};
  for (;;) {
    Request r;
    Clock::time_point hold;
    {
      Shared& s = S();
      std::unique_lock<std::mutex> lock(s.lock);
      s.wake.wait(lock, [&s] { return !s.queue.empty(); });
      r = std::move(s.queue.front());
      s.queue.pop_front();
      hold = s.hold_until;
    }
    auto when = hold;
    if (last.time_since_epoch().count() && last + kGap > when) when = last + kGap;
    if (when > Clock::now()) std::this_thread::sleep_until(when);
    const auto t0 = Clock::now();
    const std::string json = Payload(r);
    std::string answer;
    bool ok;
    {
      std::lock_guard<std::mutex> send_lock(g_send_mutex);  // XPS360 nt
      ok = SendViaLoader(json, &answer);
    }
    last = Clock::now();
    XELOGI("XPS360 {}: system notification {} ({}, {} ms): {} bytes {}",
           r.event ? "nt" : "trophy", ok ? "sent" : "NOT sent", answer,
           std::chrono::duration_cast<std::chrono::milliseconds>(last - t0).count(),
           json.size(), json);
    if (!ok && r.failed) r.failed();
  }
}

}  // namespace

void Trophy(const std::string& message, const std::string& sub, const std::string& icon,
            bool platinum, std::function<void()> failed) {
  Request r;
  // XPS360 lang: the PS5 draws these: the app language's line, no markers.
  r.message = i18n::Plain(message);
  r.sub = i18n::Plain(sub);
  r.icon = icon.empty() ? icon : ToastPath(icon);
  r.platinum = platinum;
  r.failed = std::move(failed);
  Shared& s = S();
  std::lock_guard<std::mutex> lock(s.lock);
  if (!s.started) {
    std::thread(Worker).detach();
    s.started = true;
  }
  if (s.queue.size() >= 24) {
    XELOGW("XPS360 trophy: notification queue full - dropped \"{}\"", message);
    return;
  }
  s.queue.push_back(std::move(r));
  s.wake.notify_one();
}

void Hold(int seconds) {
  Shared& s = S();
  std::lock_guard<std::mutex> lock(s.lock);
  s.hold_until = Clock::now() + std::chrono::seconds(seconds);
}

// ------------------------------------------------------------ XPS360 nt
bool Enabled() { return cvars::ps5_notifications; }

std::string AppIcon() {
  const std::string p =
      "/data/homebrew/" + xps360::launcher::TitleId() + "/sce_sys/icon0.png";
  struct stat st;
  return stat(p.c_str(), &st) == 0 && st.st_size > 0 ? p : std::string();
}

std::string GameIcon(uint32_t title_id) {
  if (title_id) {
    char p[96];
    std::snprintf(p, sizeof(p), "%s/icons/%08X.png", xps360::launcher::kDir, title_id);
    struct stat st;
    if (stat(p, &st) == 0 && st.st_size > 0) return p;
  }
  return AppIcon();
}

void Event(const std::string& message, const std::string& sub, const std::string& icon,
           bool now) {
  if (!Enabled()) {
    XELOGI("XPS360 nt: \"{}\" not sent (PS5 notifications off)", message);
    return;
  }
  Request r;
  r.message = i18n::Plain(message);  // XPS360 lang
  r.sub = i18n::Plain(sub);
  r.icon = ToastPath(icon.empty() ? AppIcon() : icon);
  r.event = true;
  if (now) {
    const auto t0 = Clock::now();
    const std::string json = Payload(r);
    std::string answer;
    bool ok;
    {
      std::lock_guard<std::mutex> send_lock(g_send_mutex);
      ok = SendViaLoader(json, &answer);
    }
    XELOGI("XPS360 nt: system notification {} at once ({}, {} ms): {} bytes {}",
           ok ? "sent" : "NOT sent", answer,
           std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count(),
           json.size(), json);
    return;
  }
  Shared& s = S();
  std::lock_guard<std::mutex> lock(s.lock);
  if (!s.started) {
    std::thread(Worker).detach();
    s.started = true;
  }
  if (s.queue.size() >= 24) {
    XELOGW("XPS360 nt: notification queue full - dropped \"{}\"", message);
    return;
  }
  XELOGI("XPS360 nt: queued \"{}\" / \"{}\"", message, sub);
  s.queue.push_back(std::move(r));
  s.wake.notify_one();
}

namespace {
const char* const kTierNames[4] = {"Bronze", "Silver", "Gold", "Platinum"};
}  // namespace

std::string TierPng(int tier) {
  const std::string base = std::string(kTrophyDir) + "/" + kTierNames[tier & 3];
  const std::string png = base + ".png";
  struct stat st;
  if (stat(png.c_str(), &st) == 0 && st.st_size > 0) return png;
  // The avatar payload's copy of the console's trophy.zip entry (method,
  // size, stream): inflated once to <Tier>.png.
  const std::string z = xps360::launcher::ReadSmallFile(base + ".zdef");
  if (z.size() <= 8) return std::string();
  const auto* zp = reinterpret_cast<const uint8_t*>(z.data());
  const uint32_t method = zp[0];
  const uint32_t usize = zp[4] | zp[5] << 8 | zp[6] << 16 | uint32_t(zp[7]) << 24;
  std::string out;
  if (method == 0) {
    out.assign(z.data() + 8, z.size() - 8);
  } else if (method == 8 && usize > 0 && usize < (16u << 20)) {
    out.resize(usize);
    zng_stream s = {};
    if (zng_inflateInit2(&s, -15) != Z_OK) return std::string();
    s.next_in = zp + 8;
    s.avail_in = uint32_t(z.size() - 8);
    s.next_out = reinterpret_cast<uint8_t*>(out.data());
    s.avail_out = usize;
    const int rc = zng_inflate(&s, Z_FINISH);
    zng_inflateEnd(&s);
    if (rc != Z_STREAM_END || s.total_out != usize) {
      XELOGW("XPS360 trophy: {} picture: inflate failed ({})", kTierNames[tier & 3], rc);
      return std::string();
    }
  } else {
    return std::string();
  }
  const std::string tmp = png + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) return std::string();
  const bool ok = std::fwrite(out.data(), 1, out.size(), f) == out.size();
  std::fclose(f);
  chmod(tmp.c_str(), 0666);
  if (!ok || std::rename(tmp.c_str(), png.c_str()) != 0) {
    std::remove(tmp.c_str());
    return std::string();
  }
  XELOGI("XPS360 trophy: {} picture from the console's trophy.zip -> {} ({} bytes)",
         kTierNames[tier & 3], png, out.size());
  return png;
}

std::string TierIcon(int tier) {
  const std::string own = TierPng(tier);
  if (!own.empty()) return own;
  return std::string("/system_ex/vsh_asset/TrophyUAM_") + kTierNames[tier & 3] + ".png";
}

bool TierPicture(int tier, int size, std::vector<uint8_t>* rgba) {
  const std::string path = TierPng(tier);
  const std::string data = path.empty() ? std::string() : xps360::launcher::ReadSmallFile(path);
  int w = 0, h = 0, n = 0;
  uint8_t* px = data.empty() ? nullptr
                             : stbi_load_from_memory(
                                   reinterpret_cast<const uint8_t*>(data.data()),
                                   int(data.size()), &w, &h, &n, 4);
  if (!px) {
    XELOGW("XPS360 trophy: no console tier picture for {} (trophy.zip copy missing)",
           kTierNames[tier & 3]);
    return false;
  }
  // The whole trophy: the box of its visible pixels, centred in a square
  // (aspect kept, transparent around it), area-filtered to |size|; colour
  // weighted by alpha, straight alpha out.
  int x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      if (px[(size_t(y) * w + x) * 4 + 3] > 8) {
        x0 = std::min(x0, x);
        y0 = std::min(y0, y);
        x1 = std::max(x1, x);
        y1 = std::max(y1, y);
      }
    }
  }
  if (x1 < x0) {
    stbi_image_free(px);
    return false;
  }
  const float bw = float(x1 - x0 + 1), bh = float(y1 - y0 + 1);
  const float side = std::max(bw, bh) * 1.04f;
  const float ox0 = x0 + bw / 2 - side / 2, oy0 = y0 + bh / 2 - side / 2;
  rgba->assign(size_t(size) * size * 4, 0);
  for (int oy = 0; oy < size; ++oy) {
    const int ya = int(std::floor(oy0 + side * oy / size));
    const int yb = std::max(ya + 1, int(std::floor(oy0 + side * (oy + 1) / size)));
    for (int ox = 0; ox < size; ++ox) {
      const int xa = int(std::floor(ox0 + side * ox / size));
      const int xb = std::max(xa + 1, int(std::floor(ox0 + side * (ox + 1) / size)));
      uint64_t acc[3] = {0, 0, 0}, asum = 0, cnt = 0;
      for (int y = ya; y < yb; ++y) {
        for (int x = xa; x < xb; ++x, ++cnt) {
          if (x < 0 || y < 0 || x >= w || y >= h) continue;
          const uint8_t* s = px + (size_t(y) * w + x) * 4;
          acc[0] += uint64_t(s[0]) * s[3];
          acc[1] += uint64_t(s[1]) * s[3];
          acc[2] += uint64_t(s[2]) * s[3];
          asum += s[3];
        }
      }
      uint8_t* d = rgba->data() + (size_t(oy) * size + ox) * 4;
      if (asum) {
        for (int c = 0; c < 3; ++c) d[c] = uint8_t(acc[c] / asum);
      }
      d[3] = uint8_t(cnt ? asum / cnt : 0);
    }
  }
  stbi_image_free(px);
  XELOGI("XPS360 trophy: {} tier picture {} ({}x{}, trophy {}x{} -> {})",
         kTierNames[tier & 3], path, w, h, int(bw), int(bh), size);
  return true;
}

std::string TrophyIcon(const std::string& key, const uint8_t* png, size_t size, int tier) {
  tier &= 3;
  // The picture: the achievement's own, else the console's tier trophy.
  std::vector<uint8_t> src;
  int w = 0, h = 0, n = 0;
  if (png && size) {
    if (uint8_t* px = stbi_load_from_memory(png, int(size), &w, &h, &n, 4)) {
      src.assign(px, px + size_t(w) * h * 4);
      stbi_image_free(px);
    }
  }
  if (src.empty()) {
    w = h = 128;
    if (!TierPicture(tier, 128, &src)) return TierIcon(tier);
  }
  // A PS5 trophy toast: the picture in a square of small dots (the tier's
  // colour), a little gap between. 76 px: 64 px picture, 6 px around it.
  constexpr int kS = 76, kIn = 6, kPic = kS - 2 * kIn;
  static const uint8_t kDot[4][3] = {
      {0xC0, 0x7A, 0x55}, {0xB4, 0xBC, 0xC6}, {0xE2, 0xB3, 0x4C}, {0xA9, 0xC9, 0xE6}};
  std::vector<uint8_t> out(size_t(kS) * kS * 4, 0);
  for (int y = 0; y < kPic; ++y) {
    for (int x = 0; x < kPic; ++x) {
      // Area filter from the source box of this pixel.
      const int xa = x * w / kPic, xb = std::max(xa + 1, (x + 1) * w / kPic);
      const int ya = y * h / kPic, yb = std::max(ya + 1, (y + 1) * h / kPic);
      uint32_t acc[4] = {0, 0, 0, 0}, cnt = 0;
      for (int sy = ya; sy < yb; ++sy) {
        for (int sx = xa; sx < xb; ++sx, ++cnt) {
          const uint8_t* s = src.data() + (size_t(sy) * w + sx) * 4;
          for (int c = 0; c < 4; ++c) acc[c] += s[c];
        }
      }
      uint8_t* d = out.data() + (size_t(y + kIn) * kS + x + kIn) * 4;
      for (int c = 0; c < 4; ++c) d[c] = uint8_t(acc[c] / cnt);
    }
  }
  auto dot = [&](int x, int y) {
    for (int dy = 0; dy < 2; ++dy) {
      for (int dx = 0; dx < 2; ++dx) {
        uint8_t* d = out.data() + (size_t(y + dy) * kS + x + dx) * 4;
        d[0] = kDot[tier][0];
        d[1] = kDot[tier][1];
        d[2] = kDot[tier][2];
        d[3] = 0xFF;
      }
    }
  };
  for (int i = 1; i + 2 <= kS - 1; i += 4) {
    dot(i, 1);
    dot(i, kS - 3);
    dot(1, i);
    dot(kS - 3, i);
  }
  const std::string dir = std::string(kTrophyDir) + "/toast";
  mkdir(kTrophyDir, 0777);
  mkdir(dir.c_str(), 0777);
  chmod(dir.c_str(), 0777);
  const std::string path = dir + "/" + key + ".png";
  const std::string tmp = path + ".tmp";
  if (!stbi_write_png(tmp.c_str(), kS, kS, 4, out.data(), kS * 4)) {
    XELOGW("XPS360 trophy: could not write {}", path);
    return TierIcon(tier);
  }
  chmod(tmp.c_str(), 0666);
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    return TierIcon(tier);
  }
  XELOGI("XPS360 tnl: toast picture {} ({} picture {}x{}, {} dots)", path,
         png && size ? "achievement" : "tier", w, h, kTierNames[tier]);
  return path;
}
}  // namespace xps360::xui::notify
