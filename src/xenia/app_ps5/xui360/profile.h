/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 profile + achievements (ui5, UI-PLAN.md U5):                         *
 *  - gamertag = the PSN online name of the console's user                     *
 *    (sceUserServiceGetUserName of the initial user; no sign-in needed);      *
 *  - gamerpic = the PSN avatar the console keeps in its profile cache         *
 *    (/system_data/priv/cache/profile/0x<USER>/avatar.png), copied to        *
 *    launcher/profile/avatar.png so it stays when the cache is not readable; *
 *  - both fall back to "Player" and our own drawn picture;                    *
 *  - gamerscore = the unlocks the game process logs to                        *
 *    launcher/ach/unlocked.txt (ui4 hook; one line per unlock), counted once *
 *    per title + achievement;                                                *
 *  - per game: the SPA list launcher/ach/<TID>.txt (the title pass).          *
 * Loading runs on its own thread; screens poll.                              *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_PROFILE_H_
#define XENIA_APP_PS5_XUI360_PROFILE_H_

#include <cstdint>
#include <string>
#include <vector>

#include "xenia/app_ps5/xui360/trophy.h"  // XPS360 trophy

#include "xenia/app_ps5/xps360_library.h"

namespace xps360::xui::profile {

// Once, any thread.
void Start();

struct Profile {
  std::string gamertag = "Player";
  bool psn_name = false;
  launcher::Image avatar;  // empty = draw our own picture
  bool psn_avatar = false;
  // ui9: player 1's Xbox profile (accounts.h) and its gamertag ("" = none).
  uint64_t player_xuid = 0;
  std::string player_tag;
};
// ui9: after a profile / slot change (any thread): player 1 again.
void PlayerChanged();
// True once loaded (then |out| is filled; the avatar only the first time a
// caller takes it with |take_avatar|).
bool Get(Profile* out, bool take_avatar);

struct Achievement {
  uint32_t id = 0, gamerscore = 0;
  std::string name, description;
  bool unlocked = false;
  int64_t when = 0;
  // ui7: from the SPA flags (no "show unachieved" bit) / its locked text.
  bool secret = false;
  std::string locked_description;
};
struct GameAchievements {
  bool known = false;  // the SPA list was read
  int total = 0, unlocked = 0;
  uint32_t score_total = 0, score_unlocked = 0;
  std::vector<Achievement> list;  // unlocked first (newest), then locked
};
GameAchievements ForTitle(uint32_t title_id);
// Sum of every unlocked achievement's G.
uint32_t Gamerscore();
// XPS360 trophy: every unlock as a PS5-style trophy (trophy.h TierFor),
// plus a platinum per game with its whole known list unlocked.
trophy::Counts Trophies();

// ui9: achievements are per profile - launcher/ach/<XUID>/unlocked.txt (the
// game process writes the earning profile's file). The old shared list
// (ach/unlocked.txt, before ui9) belongs to the first player 1 ui9 saw
// (ach/legacy_owner.txt). ForTitle / Gamerscore are for this profile.
void SetPlayer(uint64_t xuid);
uint64_t Player();
// The list file of a profile (0 = the old shared list).
std::string UnlockListPath(uint64_t xuid);

}  // namespace xps360::xui::profile

#endif  // XENIA_APP_PS5_XUI360_PROFILE_H_
