/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 accounts (ui9). See accounts.h.                                      *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/accounts.h"
#include "xenia/app_ps5/xui360/i18n.h"  // XPS360 lang

#include <dirent.h>
#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <mutex>

#include "third_party/fmt/include/fmt/format.h"
#include "xenia/app_ps5/xps360_library.h"
#include "xenia/app_ps5/xui360/options.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/kernel/xam/profile_manager.h"
#include "xenia/kernel/xam/xam.h"

DECLARE_string(logged_profile_slot_0_xuid);
DECLARE_string(logged_profile_slot_1_xuid);
DECLARE_string(logged_profile_slot_2_xuid);
DECLARE_string(logged_profile_slot_3_xuid);

namespace xps360::xui::accounts {

using i18n::TF;  // XPS360 lang

namespace {

using xe::kernel::xam::ProfileManager;
using xe::kernel::xam::X_XAMACCOUNTINFO;

constexpr const char* kContent = "/data/xps360/content";
constexpr const char* kDeleted = "/data/xps360/profiles-deleted";
constexpr size_t kAccountFileSize = sizeof(X_XAMACCOUNTINFO) + 0x18;

std::mutex g_mutex;

std::string* SlotCvar(int slot) {
  switch (slot) {
    case 0: return &cvars::logged_profile_slot_0_xuid;
    case 1: return &cvars::logged_profile_slot_1_xuid;
    case 2: return &cvars::logged_profile_slot_2_xuid;
    default: return &cvars::logged_profile_slot_3_xuid;
  }
}

std::string ProfileDir(uint64_t xuid) {
  const std::string x = XuidText(xuid);
  return std::string(kContent) + "/" + x + "/FFFE07D1/00010000/" + x;
}

bool IsDirPath(const std::string& p) {
  struct stat st {};
  return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool MkDirs(const std::string& path) {
  if (path.empty() || IsDirPath(path)) return true;
  const size_t slash = path.find_last_of('/');
  if (slash != std::string::npos && slash > 0 && !MkDirs(path.substr(0, slash))) {
    return false;
  }
  return mkdir(path.c_str(), 0777) == 0 || IsDirPath(path);
}

uint64_t ParseXuid(const std::string& s) {
  std::string t = launcher::Trim(s);
  if (t.size() > 2 && t[0] == '0' && (t[1] == 'x' || t[1] == 'X')) t = t.substr(2);
  if (t.empty() || t.size() > 16) return 0;
  uint64_t v = 0;
  for (char c : t) {
    const int d = std::isdigit(uint8_t(c)) ? c - '0'
                  : (c >= 'a' && c <= 'f') ? c - 'a' + 10
                  : (c >= 'A' && c <= 'F') ? c - 'A' + 10
                                           : -1;
    if (d < 0) return 0;
    v = (v << 4) | uint64_t(d);
  }
  return v;
}

bool ReadAccount(uint64_t xuid, X_XAMACCOUNTINFO* out) {
  const std::string data = launcher::ReadSmallFile(ProfileDir(xuid) + "/Account");
  if (data.size() < kAccountFileSize) return false;
  const auto* p = reinterpret_cast<const uint8_t*>(data.data());
  return ProfileManager::DecryptAccountFile(p, out, false) ||
         ProfileManager::DecryptAccountFile(p, out, true);
}

bool WriteAccount(uint64_t xuid, const X_XAMACCOUNTINFO& info, std::string* why) {
  std::string buf(kAccountFileSize, '\0');
  ProfileManager::EncryptAccountFile(&info, reinterpret_cast<uint8_t*>(&buf[0]), false);
  const std::string dir = ProfileDir(xuid);
  if (!MkDirs(dir)) {
    *why = TF("cannot make {}", dir);
    return false;
  }
  // Written beside, then renamed over: a cut write never breaks the profile.
  const std::string path = dir + "/Account", tmp = path + ".new";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) {
    *why = TF("cannot write the profile ({})", std::strerror(errno));
    return false;
  }
  const bool ok = std::fwrite(buf.data(), 1, buf.size(), f) == buf.size();
  if (std::fclose(f) != 0 || !ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    *why = "cannot write the profile";
    return false;
  }
  return true;
}

std::string TagOf(const X_XAMACCOUNTINFO& info) {
  std::string out;
  for (size_t i = 0; i < 16; ++i) {
    const uint16_t raw = uint16_t(info.gamertag[i]);
    const uint16_t c = uint16_t((raw >> 8) | (raw << 8));  // stored big-endian
    if (!c) break;
    out += c < 0x80 ? char(c) : '?';
  }
  return out;
}

void SetTag(X_XAMACCOUNTINFO* info, const std::string& tag) {
  std::memset(info->gamertag, 0, sizeof(info->gamertag));
  for (size_t i = 0; i < tag.size() && i < 15; ++i) {
    const uint16_t c = uint8_t(tag[i]);
    info->gamertag[i] = char16_t(uint16_t((c >> 8) | (c << 8)));
  }
}

}  // namespace

std::string XuidText(uint64_t xuid) { return fmt::format("{:016X}", xuid); }

std::vector<Account> List() {
  std::vector<Account> out;
  if (DIR* d = opendir(kContent)) {
    while (dirent* e = readdir(d)) {
      const std::string n = e->d_name;
      if (n.size() != 16 || n == "0000000000000000") continue;
      const uint64_t xuid = ParseXuid(n);
      if (!xuid || XuidText(xuid) != n) continue;
      struct stat st {};
      if (stat((ProfileDir(xuid) + "/Account").c_str(), &st) != 0) continue;
      Account a;
      a.xuid = xuid;
      X_XAMACCOUNTINFO info{};
      a.readable = ReadAccount(xuid, &info);
      if (a.readable) a.gamertag = TagOf(info);
      out.push_back(std::move(a));
    }
    closedir(d);
  }
  std::sort(out.begin(), out.end(),
            [](const Account& a, const Account& b) { return a.xuid < b.xuid; });
  return out;
}

std::string Gamertag(uint64_t xuid) {
  if (!xuid) return {};
  X_XAMACCOUNTINFO info{};
  return ReadAccount(xuid, &info) ? TagOf(info) : std::string();
}

std::string CheckGamertag(const std::string& g) {
  if (g.empty()) return "Type a name first.";
  if (g.size() > 15) return "A gamertag has 15 characters at most.";
  if (!std::isalpha(uint8_t(g[0]))) return "A gamertag starts with a letter.";
  for (size_t i = 0; i < g.size(); ++i) {
    const char c = g[i];
    if (c == ' ') {
      if (i + 1 == g.size() || g[i + 1] == ' ') {
        return "Spaces only between words, one at a time.";
      }
      continue;
    }
    if (!std::isalnum(uint8_t(c))) return "Only letters, digits and spaces.";
  }
  return {};
}

std::string GamertagFrom(const std::string& name) {
  std::string out;
  for (char c : name) {
    if (std::isalnum(uint8_t(c))) {
      out += c;
    } else if ((c == ' ' || c == '_' || c == '-' || c == '.') && !out.empty() &&
               out.back() != ' ') {
      out += ' ';
    }
    if (out.size() >= 15) break;
  }
  while (!out.empty() && (out.back() == ' ' || out.size() > 15)) out.pop_back();
  while (!out.empty() && !std::isalpha(uint8_t(out[0]))) out.erase(0, 1);
  if (out.empty()) out = "Player";
  return out;
}

bool Create(const std::string& gamertag, uint64_t* xuid_out, std::string* why) {
  if (const std::string bad = CheckGamertag(gamertag); !bad.empty()) {
    *why = bad;
    return false;
  }
  // A new profile may get a lower XUID than the one games sign in now
  // ("automatic" = the lowest): player 1 is pinned to the current one first,
  // so nothing changes for the user's games and saves.
  if (!Slot(0)) {
    const auto have = List();
    if (!have.empty()) {
      SetSlot(0, Player1());
      XELOGI("XPS360 ui9: player 1 pinned to {} before a new profile", XuidText(Slot(0)));
    }
  }
  std::lock_guard<std::mutex> lock(g_mutex);
  uint64_t xuid = 0;
  for (int i = 0; i < 16 && (!xuid || IsDirPath(std::string(kContent) + "/" + XuidText(xuid)));
       ++i) {
    xuid = xe::kernel::xam::GenerateXuid();  // Edge's offline XUIDs
  }
  X_XAMACCOUNTINFO info{};
  SetTag(&info, gamertag);
  if (!WriteAccount(xuid, info, why)) return false;
  XELOGI("XPS360 ui9: profile {} \"{}\" created", XuidText(xuid), gamertag);
  if (xuid_out) *xuid_out = xuid;
  return true;
}

bool Rename(uint64_t xuid, const std::string& gamertag, std::string* why) {
  if (const std::string bad = CheckGamertag(gamertag); !bad.empty()) {
    *why = bad;
    return false;
  }
  std::lock_guard<std::mutex> lock(g_mutex);
  X_XAMACCOUNTINFO info{};
  if (!ReadAccount(xuid, &info)) {
    *why = "This profile's file could not be read.";
    return false;
  }
  const std::string was = TagOf(info);
  SetTag(&info, gamertag);
  if (!WriteAccount(xuid, info, why)) return false;
  XELOGI("XPS360 ui9: profile {} renamed \"{}\" -> \"{}\"", XuidText(xuid), was, gamertag);
  return true;
}

bool Remove(uint64_t xuid, std::string* why) {
  std::lock_guard<std::mutex> lock(g_mutex);
  const std::string from = std::string(kContent) + "/" + XuidText(xuid);
  if (!IsDirPath(from)) {
    *why = "No such profile.";
    return false;
  }
  MkDirs(kDeleted);
  const std::string to = fmt::format("{}/{}-{}", kDeleted, XuidText(xuid),
                                     static_cast<long long>(std::time(nullptr)));
  if (std::rename(from.c_str(), to.c_str()) != 0) {
    *why = TF("cannot move the profile ({})", std::strerror(errno));
    return false;
  }
  XELOGI("XPS360 ui9: profile {} moved to {} (saves kept there)", XuidText(xuid), to);
  for (int s = 0; s < kSlots; ++s) {
    if (ParseXuid(*SlotCvar(s)) == xuid) {
      *SlotCvar(s) = "";
      options::SetSetting(fmt::format("logged_profile_slot_{}_xuid", s), "\"\"");
    }
  }
  return true;
}

uint64_t Slot(int slot) {
  if (slot < 0 || slot >= kSlots) return 0;
  return ParseXuid(*SlotCvar(slot));
}

bool SetSlot(int slot, uint64_t xuid) {
  if (slot < 0 || slot >= kSlots) return false;
  bool ok = true;
  // One profile, one slot: it leaves the slot it had.
  for (int s = 0; s < kSlots; ++s) {
    if (s != slot && xuid && Slot(s) == xuid) {
      *SlotCvar(s) = "";
      ok &= options::SetSetting(fmt::format("logged_profile_slot_{}_xuid", s), "\"\"");
    }
  }
  *SlotCvar(slot) = xuid ? XuidText(xuid) : std::string();
  ok &= options::SetSetting(fmt::format("logged_profile_slot_{}_xuid", slot),
                            "\"" + *SlotCvar(slot) + "\"");
  XELOGI("XPS360 ui9: player {} = {}", slot + 1, xuid ? XuidText(xuid) : "nobody");
  return ok;
}

uint64_t Player1() {
  if (const uint64_t x = Slot(0)) return x;
  // The game's sign-in (5o) takes the first profile no slot has.
  for (const Account& a : List()) {
    bool taken = false;
    for (int s = 1; s < kSlots; ++s) taken |= Slot(s) == a.xuid;
    if (!taken) return a.xuid;
  }
  return 0;
}

void EnsureDefault(const std::string& psn_name) {
  if (!List().empty()) return;
  const std::string tag = GamertagFrom(psn_name);
  uint64_t xuid = 0;
  std::string why;
  if (Create(tag, &xuid, &why)) {
    XELOGI("XPS360 ui9: no profile yet - \"{}\" made from the PSN name for player 1", tag);
  } else {
    XELOGE("XPS360 ui9: first profile not made: {}", why);
  }
}

}  // namespace xps360::xui::accounts
