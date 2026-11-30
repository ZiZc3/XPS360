/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 profile + achievements (ui5). See profile.h.                         *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/profile.h"

#include <pthread.h>
#include <sys/stat.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>

#include "third_party/stb/stb_image.h"
#include "xenia/app_ps5/xps360_titleinfo.h"
#include "xenia/app_ps5/xui360/accounts.h"  // XPS360 ui9
#include "xenia/app_ps5/xui360/assets/avatar_payload.h"
#include "xenia/base/logging.h"

extern "C" {
int sceUserServiceInitialize(const void* params);
int sceUserServiceGetInitialUser(int32_t* user_id);
int sceUserServiceGetUserName(int32_t user_id, char* name, size_t size);
int sceNetSocket(const char* name, int domain, int type, int protocol);
int sceNetSocketClose(int s);
int sceNetConnect(int s, const void* addr, unsigned addrlen);
int sceNetSend(int s, const void* buf, size_t len, int flags);
int sceNetRecv(int s, void* buf, size_t len, int flags);
int sceNetSetsockopt(int s, int level, int opt, const void* val, unsigned len);
void __real_pthread_set_name_np(pthread_t thread, const char* name);
}

namespace xps360::xui::profile {

namespace {

constexpr const char* kProfileDir = "/data/xps360/launcher/profile";
constexpr const char* kAchList = "/data/xps360/launcher/ach/unlocked.txt";

std::mutex g_mutex;
bool g_loaded = false, g_avatar_taken = false;
Profile g_profile;

struct Unlock {
  uint32_t gamerscore = 0;
  int64_t when = 0;
  std::string name;
};
// (title id, achievement id) -> unlock; read when unlocked.txt changes.
std::map<std::pair<uint32_t, uint32_t>, Unlock> g_unlocks;
int64_t g_unlocks_mtime = -1;
uint64_t g_unlocks_size = ~0ull;
std::map<uint32_t, GameAchievements> g_titles;  // SPA lists read so far
// ui9: whose achievements (0 = the old shared list only).
uint64_t g_player = 0;
bool g_player_owns_legacy = true;
constexpr const char* kLegacyOwner = "/data/xps360/launcher/ach/legacy_owner.txt";

void RefreshUnlocksLocked() {
  // ui9: the player's own list (+ the old shared one if it is theirs).
  std::vector<std::string> files;
  if (g_player) files.push_back(UnlockListPath(g_player));
  if (!g_player || g_player_owns_legacy) files.push_back(kAchList);
  uint64_t size = g_player * 31;
  int64_t mtime = 0;
  for (const std::string& f : files) {
    uint64_t s = 0;
    int64_t m = 0;
    if (launcher::StatFile(f, s, m)) {
      size = size * 1000003 + s + 1;
      mtime = mtime * 1000003 + m;
    }
  }
  if (size == g_unlocks_size && mtime == g_unlocks_mtime) return;
  g_unlocks_size = size;
  g_unlocks_mtime = mtime;
  g_unlocks.clear();
  g_titles.clear();  // their unlocked flags follow
  std::string text;
  for (const std::string& f : files) text += launcher::ReadSmallFile(f) + "\n";
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    unsigned tid = 0, id = 0, g = 0;
    long long when = 0;
    int used = 0;
    if (std::sscanf(line.c_str(), "%x\t%u\t%u\t%lld\t%n", &tid, &id, &g, &when,
                    &used) < 4) {
      continue;
    }
    Unlock& u = g_unlocks[{tid, id}];
    if (!u.when) {  // the first unlock counts
      u.gamerscore = g;
      u.when = when;
      u.name = used > 0 ? launcher::Trim(line.substr(size_t(used))) : "";
    }
  }
}

// The app cannot read the system's profile cache: a tiny payload
// (tools/avatar/xps360_avatar.c, embedded) streamed to the payload loader
// (127.0.0.1:9021, as the 6p write helper) copies the avatars to
// launcher/profile/avatar_0x<USER>.png and answers "done <n>". 4 s at most.
std::string RunAvatarPayload() {
  struct NetSockaddrIn {
    uint8_t len, family;
    uint16_t port;
    uint32_t addr;
    uint16_t vport;
    uint8_t zero[6];
  };
  const int s = sceNetSocket("xps360avatar", 2, 1, 6);
  if (s < 0) return "socket failed";
  const int io_tmo = 4000000, conn_tmo = 2000000;
  sceNetSetsockopt(s, 0xffff, 0x1105, &io_tmo, sizeof(io_tmo));
  sceNetSetsockopt(s, 0xffff, 0x1106, &io_tmo, sizeof(io_tmo));
  sceNetSetsockopt(s, 0xffff, 0x1109, &conn_tmo, sizeof(conn_tmo));
  const uint16_t port = 9021;
  const NetSockaddrIn addr = {sizeof(NetSockaddrIn), 2,
                              uint16_t((port << 8) | (port >> 8)), 0x0100007f, 0, {0}};
  if (sceNetConnect(s, &addr, sizeof(addr)) < 0) {
    sceNetSocketClose(s);
    return "no payload loader";
  }
  const unsigned char* p = kAvatarPayload;
  size_t n = kAvatarPayloadSize;
  while (n) {
    const int put = sceNetSend(s, p, n, 0);
    if (put <= 0) {
      sceNetSocketClose(s);
      return "send failed";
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
  return got ? launcher::Trim(std::string(reply, got)) : "no answer";
}

void LoadProfile() {
  Profile p;
  sceUserServiceInitialize(nullptr);
  int32_t user = -1;
  sceUserServiceGetInitialUser(&user);
  char name[64] = {};
  const int r = user >= 0 ? sceUserServiceGetUserName(user, name, sizeof(name) - 1)
                          : -1;
  if (r == 0 && name[0]) {
    p.gamertag = name;
    p.psn_name = true;
  }
  // The avatar: the console's profile cache, else our last copy.
  mkdir(kProfileDir, 0777);
  const std::string copy = std::string(kProfileDir) + "/avatar.png";
  std::string png;
  std::string from;
  if (user >= 0) {
    for (const char* fmt_path : {"/system_data/priv/cache/profile/0x%08X/avatar.png",
                                 "/system_data/priv/cache/profile/0x%08x/avatar.png",
                                 "/system_data/priv/cache/profile/0x%08X/picture.png"}) {
      char path[128];
      std::snprintf(path, sizeof(path), fmt_path, uint32_t(user));
      png = launcher::ReadSmallFile(path);
      if (!png.empty()) {
        from = path;
        break;
      }
    }
  }
  if (png.empty() && user >= 0) {
    // Not readable from the app: the payload copies it out.
    const std::string answer = RunAvatarPayload();
    char path[128];
    std::snprintf(path, sizeof(path), "%s/avatar_0x%08X.png", kProfileDir,
                  uint32_t(user));
    png = launcher::ReadSmallFile(path);
    XELOGI("XPS360 profile: avatar payload: {} ({} bytes for this user)", answer,
           png.size());
    if (!png.empty()) from = std::string(path) + " (copied by the payload)";
  }
  if (!png.empty()) {
    if (launcher::ReadSmallFile(copy) != png) launcher::WriteSmallFile(copy, png);
    p.psn_avatar = true;
  } else {
    png = launcher::ReadSmallFile(copy);
    if (!png.empty()) from = copy + " (cached copy)";
  }
  if (!png.empty()) {
    int w = 0, h = 0, n = 0;
    if (uint8_t* px = stbi_load_from_memory(
            reinterpret_cast<const uint8_t*>(png.data()), int(png.size()), &w, &h,
            &n, 4)) {
      // Down to <= 160 px (box filter): the corner shows ~52 px at 1280.
      int step = 1;
      while (w / step > 160) ++step;
      const int ow = w / step, oh = h / step;
      p.avatar.w = ow;
      p.avatar.h = oh;
      p.avatar.rgba.resize(size_t(ow) * oh * 4);
      for (int y = 0; y < oh; ++y) {
        for (int x = 0; x < ow; ++x) {
          uint32_t sum[4] = {};
          for (int sy = 0; sy < step; ++sy) {
            const uint8_t* s = px + (size_t(y * step + sy) * w + size_t(x) * step) * 4;
            for (int sx = 0; sx < step; ++sx, s += 4) {
              for (int c = 0; c < 4; ++c) sum[c] += s[c];
            }
          }
          for (int c = 0; c < 4; ++c) {
            p.avatar.rgba[(size_t(y) * ow + x) * 4 + c] = uint8_t(sum[c] / (step * step));
          }
        }
      }
      stbi_image_free(px);
    }
  }
  XELOGI("XPS360 profile: user {:08X}, gamertag {} ({}), avatar {} ({}x{})",
         uint32_t(user), p.psn_name ? "from PSN" : "Player",
         r == 0 ? "user name ok" : fmt::format("user name {:08X}", uint32_t(r)),
         from.empty() ? "none - own picture" : from, p.avatar.w, p.avatar.h);
  // ui9: player 1 = the PSN user: with no Xbox profile yet, one is made from
  // the PSN name; then whose achievements the dashboard shows.
  accounts::EnsureDefault(p.psn_name ? p.gamertag : std::string("Player"));
  p.player_xuid = accounts::Player1();
  p.player_tag = accounts::Gamertag(p.player_xuid);
  SetPlayer(p.player_xuid);
  XELOGI("XPS360 ui9: player 1 profile {:016X} \"{}\"", p.player_xuid, p.player_tag);
  std::lock_guard<std::mutex> lock(g_mutex);
  g_profile = std::move(p);
  g_loaded = true;
  RefreshUnlocksLocked();
}

}  // namespace

void Start() {
  static std::once_flag once;
  std::call_once(once, [] {
    std::thread([] {
      __real_pthread_set_name_np(pthread_self(), "XPS360 UI profile");
      LoadProfile();
    }).detach();
  });
}

bool Get(Profile* out, bool take_avatar) {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (!g_loaded) return false;
  out->gamertag = g_profile.gamertag;
  out->psn_name = g_profile.psn_name;
  out->psn_avatar = g_profile.psn_avatar;
  out->player_xuid = g_profile.player_xuid;  // ui9
  out->player_tag = g_profile.player_tag;
  if (take_avatar && !g_avatar_taken) {
    g_avatar_taken = true;
    out->avatar = std::move(g_profile.avatar);
  }
  return true;
}

GameAchievements ForTitle(uint32_t title_id) {
  std::lock_guard<std::mutex> lock(g_mutex);
  RefreshUnlocksLocked();
  if (!title_id) return {};
  auto it = g_titles.find(title_id);
  if (it != g_titles.end()) return it->second;
  GameAchievements ga;
  const std::string text =
      launcher::ReadSmallFile(launcher::AchievementListPath(title_id));
  std::set<uint32_t> listed;
  if (!text.empty()) {
    ga.known = true;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty() || line[0] == '#') continue;
      Achievement a;
      std::istringstream f(line);
      std::string id, g;
      std::getline(f, id, '\t');
      std::getline(f, g, '\t');
      std::getline(f, a.name, '\t');
      std::getline(f, a.description, '\t');
      // ui7 ("v2" lists): flags + locked text.
      std::string flags;
      if (std::getline(f, flags, '\t') && !flags.empty()) {
        a.secret = (std::strtoul(flags.c_str(), nullptr, 10) & 0x8u) == 0;
        std::getline(f, a.locked_description);
      }
      a.id = uint32_t(std::strtoul(id.c_str(), nullptr, 10));
      a.gamerscore = uint32_t(std::strtoul(g.c_str(), nullptr, 10));
      auto u = g_unlocks.find({title_id, a.id});
      if (u != g_unlocks.end()) {
        a.unlocked = true;
        a.when = u->second.when;
      }
      listed.insert(a.id);
      ga.list.push_back(std::move(a));
    }
  }
  // Unlocks of achievements the list does not have (no SPA read yet).
  for (const auto& [key, u] : g_unlocks) {
    if (key.first != title_id || listed.count(key.second)) continue;
    Achievement a;
    a.id = key.second;
    a.gamerscore = u.gamerscore;
    a.name = u.name;
    a.unlocked = true;
    a.when = u.when;
    ga.list.push_back(std::move(a));
  }
  for (const Achievement& a : ga.list) {
    ++ga.total;
    ga.score_total += a.gamerscore;
    if (a.unlocked) {
      ++ga.unlocked;
      ga.score_unlocked += a.gamerscore;
    }
  }
  std::stable_sort(ga.list.begin(), ga.list.end(),
                   [](const Achievement& a, const Achievement& b) {
                     if (a.unlocked != b.unlocked) return a.unlocked;
                     return a.unlocked && a.when > b.when;
                   });
  g_titles[title_id] = ga;
  return ga;
}

uint32_t Gamerscore() {
  std::lock_guard<std::mutex> lock(g_mutex);
  RefreshUnlocksLocked();
  uint32_t sum = 0;
  for (const auto& [key, u] : g_unlocks) sum += u.gamerscore;
  return sum;
}

trophy::Counts Trophies() {
  trophy::Counts c;
  std::set<uint32_t> titles;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    RefreshUnlocksLocked();
    for (const auto& [key, u] : g_unlocks) {
      ++c.n[trophy::TierFor(u.gamerscore)];
      titles.insert(key.first);
    }
  }
  for (uint32_t tid : titles) {
    const GameAchievements ga = ForTitle(tid);
    if (ga.known && ga.total > 0 && ga.unlocked == ga.total) ++c.n[trophy::kPlatinum];
  }
  return c;
}

std::string UnlockListPath(uint64_t xuid) {
  if (!xuid) return kAchList;
  char b[96];
  std::snprintf(b, sizeof(b), "/data/xps360/launcher/ach/%016llX/unlocked.txt",
                static_cast<unsigned long long>(xuid));
  return b;
}

void SetPlayer(uint64_t xuid) {
  // The old shared list goes to the first player 1 seen (once, kept).
  std::string owner = launcher::Trim(launcher::ReadSmallFile(kLegacyOwner));
  if (owner.empty() && xuid) {
    char b[24];
    std::snprintf(b, sizeof(b), "%016llX", static_cast<unsigned long long>(xuid));
    owner = b;
    mkdir("/data/xps360/launcher/ach", 0777);
    launcher::WriteSmallFile(kLegacyOwner, owner + "\n");
    XELOGI("XPS360 ui9: achievements unlocked before profiles go to {}", owner);
  }
  std::lock_guard<std::mutex> lock(g_mutex);
  if (xuid == g_player && g_unlocks_size != ~0ull) return;
  g_player = xuid;
  g_player_owns_legacy =
      !xuid || std::strtoull(owner.c_str(), nullptr, 16) == xuid;
  g_unlocks_size = ~0ull;  // read again
  g_unlocks_mtime = -1;
}

uint64_t Player() {
  std::lock_guard<std::mutex> lock(g_mutex);
  return g_player;
}

void PlayerChanged() {
  const uint64_t xuid = accounts::Player1();
  const std::string tag = accounts::Gamertag(xuid);
  SetPlayer(xuid);
  std::lock_guard<std::mutex> lock(g_mutex);
  g_profile.player_xuid = xuid;
  g_profile.player_tag = tag;
  XELOGI("XPS360 ui9: player 1 now {:016X} \"{}\"", xuid, tag);
}

}  // namespace xps360::xui::profile
