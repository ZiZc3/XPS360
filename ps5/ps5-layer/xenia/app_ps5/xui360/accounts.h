/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 accounts (ui9): the local Xbox 360 profiles, as Edge keeps them     *
 * (kernel/xam/profile_manager.cc):                                           *
 *   /data/xps360/content/<XUID>/FFFE07D1/00010000/<XUID>/Account              *
 * (the encrypted X_XAMACCOUNTINFO with the gamertag; Edge's own              *
 * Encrypt/DecryptAccountFile), the profile's saves under content/<XUID>/.   *
 * Up to 4 players: the profile signed into controller slot N is Edge's       *
 * logged_profile_slot_N_xuid (settings.toml; Edge signs it in when the game *
 * starts). Slot 1 empty = "automatic": the game's sign-in takes the first   *
 * profile (lowest XUID, the 5o default sign-in), as before.                  *
 * Delete never erases: the profile folder (saves included) moves to          *
 * /data/xps360/profiles-deleted/<XUID>-<time>.                               *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_ACCOUNTS_H_
#define XENIA_APP_PS5_XUI360_ACCOUNTS_H_

#include <cstdint>
#include <string>
#include <vector>

namespace xps360::xui::accounts {

struct Account {
  uint64_t xuid = 0;
  std::string gamertag;  // "" when the Account file could not be read
  bool readable = false;
};

constexpr int kSlots = 4;

// Every profile on the console, by XUID.
std::vector<Account> List();
std::string Gamertag(uint64_t xuid);  // "" = no such profile

// "" = fine, else why not (Edge's rule: 1-15 letters, digits and single
// spaces, starting with a letter).
std::string CheckGamertag(const std::string& gamertag);
// A valid gamertag made from any name (the PSN online name: '-', '_' and
// other characters dropped, cut to 15).
std::string GamertagFrom(const std::string& name);

bool Create(const std::string& gamertag, uint64_t* xuid, std::string* why);
bool Rename(uint64_t xuid, const std::string& gamertag, std::string* why);
// Moves the profile (and its saves) to profiles-deleted/; clears its slots.
bool Remove(uint64_t xuid, std::string* why);

// The profile chosen for controller slot 0-3 (0 = none chosen).
uint64_t Slot(int slot);
// Chooses (0 = none); a profile is in one slot at most. settings.toml.
bool SetSlot(int slot, uint64_t xuid);
// Player 1: slot 0, else the profile a game's sign-in takes (lowest XUID).
uint64_t Player1();

// Once at the dashboard's start, off the frame thread: with no profile at
// all, one is made with the PSN name (player 1 = the PSN user).
void EnsureDefault(const std::string& psn_name);

std::string XuidText(uint64_t xuid);  // "E03000006EA738EE"

}  // namespace xps360::xui::accounts

#endif  // XENIA_APP_PS5_XUI360_ACCOUNTS_H_
