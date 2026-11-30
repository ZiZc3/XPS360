/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 saves (sm): the save manager's data - the Xbox 360 "Memory" screen. *
 * No drawing here (metro_saves.inc draws it).                                *
 *                                                                            *
 * Where Edge keeps a profile's saves (kernel/xam/content_manager.cc):        *
 *   /data/xps360/content/<XUID>/<TID>/00000001/<file name>/   (a folder:     *
 *       the save's files, __thumbnail.png = its picture when the game gave   *
 *       one)                                                                 *
 *   /data/xps360/content/<XUID>/<TID>/Headers/00000001/<file name>.header    *
 *       (XCONTENT_AGGREGATE_DATA: display name at 0x8, UTF-16BE; or, from    *
 *       upstream canary, a whole CON / LIVE header + the name)               *
 * Only content type 00000001 (saved games) of real profiles: never the       *
 * shared 0000000000000000 folder (DLC, title updates), never the profile     *
 * itself (FFFE07D1).                                                         *
 * Backups: /data/xps360/save-backups/<YYYY-MM-DD_HHMMSS>/<XUID>/<TID>/...    *
 * (the same layout under the date); Copy to USB writes the same layout to    *
 * <drive>/XPS360/save-backups/<date>/. Nothing is overwritten except by       *
 * Restore (after the user's yes), which swaps folders by rename.             *
 * The module builds on the PC too (XPS360_SAVES_HOST_TEST) for tests.        *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_SAVES_H_
#define XENIA_APP_PS5_XUI360_SAVES_H_

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace xps360::xui::saves {

// The folders (tests point them at a temp dir).
struct Roots {
  std::string content = "/data/xps360/content";
  std::string backups = "/data/xps360/save-backups";
  std::string launcher = "/data/xps360/launcher";
  std::vector<std::string> drives;  // empty = /mnt/usb0-7 + /mnt/ext0-1
};
const Roots& GetRoots();
void SetRoots(const Roots& r);

// One save (a live one, or one inside a backup).
struct Save {
  uint64_t xuid = 0;
  uint32_t title_id = 0;
  std::string name;     // its file name (the folder's name)
  std::string display;  // the header's display name ("" = none)
  std::string path;     // the folder
  std::string header;   // its header file ("" = none)
  uint64_t bytes = 0;   // folder + header
  int64_t mtime = 0;    // the newest file in it
  std::string stamp;    // a backup's date folder ("" = the live save)
  std::string Shown() const { return display.empty() ? name : display; }
};

// One game's saves of every profile (newest first).
struct GameSaves {
  uint32_t title_id = 0;
  std::string name;  // GPD / title cache / art name ("" = not known)
  std::vector<Save> saves;
  uint64_t bytes = 0;
  int64_t newest = 0;
  std::vector<uint64_t> xuids;  // the profiles with saves here
};

// Every game with saves (biggest first); |only| != 0 = that game only.
std::vector<GameSaves> List(uint32_t only = 0);
// A game's name from the profiles' dashboard GPDs, the title cache or the
// downloaded art's details ("" = none known).
std::string TitleName(uint32_t title_id);

// The save's picture (PNG bytes): __thumbnail.png, else the header's.
std::string Thumbnail(const Save& s);
// The game's icon (PNG / JPEG bytes): the title's own XDBF icon, the art's
// icon, else "".
std::string GameIcon(uint32_t title_id);

// Backups of |title_id| (newest first); with |name| only that save's.
std::vector<Save> Backups(uint32_t title_id, uint64_t xuid = 0,
                          const std::string& name = std::string());

// Drives a save can be copied to: connected USB drives / extended storage.
struct Drive {
  std::string name, path;  // "USB drive 1", "/mnt/usb0"
};
std::vector<Drive> Drives();

// The work (off the frame thread). |report| says what happened, for the
// user. One at a time (a lock inside).
bool Backup(const Save& s, std::string* report);
bool CopyTo(const Save& s, const std::string& drive, std::string* report);
// Replaces the live save with |backup| (or puts it back when deleted).
bool Restore(const Save& backup, std::string* report);
bool Delete(const Save& s, std::string* report);
bool DeleteBackup(const Save& backup, std::string* report);

std::string SizeText(uint64_t bytes);
std::string DateText(int64_t when);    // "25 Nov 2026, 01:30"
std::string StampText(const std::string& stamp);  // a backup's date, shown
std::string XuidText(uint64_t xuid);

}  // namespace xps360::xui::saves

#endif  // XENIA_APP_PS5_XUI360_SAVES_H_
