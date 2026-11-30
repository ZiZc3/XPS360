/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * Launcher part 1 of 4 (ui1 split of patch 5m): the game library.            *
 *  - Game, GameLibrary: what is in /data/xps360/games (5i rules).            *
 *  - TitleCache: launcher/titles.txt (names + title ids by executable).      *
 *  - Resolution choices (8a): launcher/resolution.txt.                       *
 *  - Small file helpers shared by the launcher parts.                         *
 * Parts 2-4: xps360_titleinfo (XDBF), xps360_start (launch.txt + LoadExec),  *
 * the views (xps360_launcher.cc = ImGui view + Run, xui360/ = new UI).       *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XPS360_LIBRARY_H_
#define XENIA_APP_PS5_XPS360_LIBRARY_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "xenia/app_ps5/xps360_launcher.h"

namespace xps360::launcher {

inline constexpr const char* kRoot = "/data/xps360";
inline constexpr const char* kGames = "/data/xps360/games";
inline constexpr const char* kDir = "/data/xps360/launcher";
inline constexpr const char* kLaunchFile = "/data/xps360/launch.txt";
inline constexpr const char* kHomeFile = "/data/xps360/home.once";
// XPS360 tid: the title id is read from the running app's own
// /app0/sce_sys/param.json, so the same eboot works under any id;
// kTitleIdDefault only when that file can't be read.
inline constexpr const char* kTitleIdDefault = "PPSA93442";
const std::string& TitleId();

// ------------------------------------------------------------ helpers
std::string Lower(std::string s);
bool HasSuffixI(const std::string& s, const char* suffix);
bool IsDir(const std::string& path);
bool StatFile(const std::string& path, uint64_t& size, int64_t& mtime);
std::string Trim(std::string s);
bool WriteSmallFile(const std::string& path, const std::string& text);
std::string ReadSmallFile(const std::string& path);
// "GTA V (Disc 2) (Play).iso" -> "GTA V".
std::string CleanName(const std::string& raw);
// XPS360 zar: a disc image file: .iso or .zar (ZArchive, compressed).
bool IsDiscImage(const std::string& name);
bool IsZar(const std::string& name);
// The disc images (.iso and .zar) of a folder, by name.
std::vector<std::string> ListIsos(const std::string& dir);
size_t FreeFlexibleMiB();

// An RGBA8 picture in CPU memory (title icons, live.png).
struct Image {
  int w = 0, h = 0;
  std::vector<uint8_t> rgba;
};

// ------------------------------------------------------------ XPS360 8a
// Resolution choices (Options, Triangle): /data/xps360/launcher/resolution.txt
//   default=3            the scale for every game without its own choice
//   games/GTAIV=1        one game's own choice (its launcher key)
inline constexpr const char* kResolutionFile =
    "/data/xps360/launcher/resolution.txt";

struct ResolutionChoices {
  int def = 0;                       // 0 = not chosen (kResolutionBuiltIn)
  std::map<std::string, int> games;  // key -> 1..3
};
ResolutionChoices LoadResolutionChoices();
bool SaveResolutionChoices(const ResolutionChoices& c);
std::string ResolutionText(int scale);

// ------------------------------------------------------------ the model
// One game on the console. key = what boot.txt / launch.txt would name.
struct Game {
  std::string key;       // "games/GTAV", "games/Halo3.iso"
  std::string exe_path;  // the file holding default.xex: .xex or play ISO / .zar
  bool exe_in_iso = false;
  std::string fallback;  // folder / file name, cleaned
  int discs = 0;         // disc images in the game's folder
  bool install_disc = false;
  uint64_t size = 0;
  int64_t mtime = 0;
  // Title info (cache or executable); empty until known.
  uint32_t title_id = 0;
  std::string title;
  std::string Name() const { return title.empty() ? fallback : title; }
  // XPS360 ui8: added from the Add Games browser (library.txt, key = its
  // path); its drive is not there now (listed greyed); a game package
  // (STFS / SVOD: Games on Demand, Arcade; exe_path = the package file,
  // its .data folder beside it).
  bool external = false;
  bool missing = false;
  bool container = false;
};

// titles.txt: exe_path \t size \t mtime \t title id \t name
// icons/<TITLEID>.png: the title's own icon (PNG out of the XDBF).
class TitleCache {
 public:
  struct Row {
    uint64_t size = 0;
    int64_t mtime = 0;
    uint32_t title_id = 0;
    std::string name;
  };
  void Load();
  bool Find(const Game& g, Row& out) const;
  // ui8: by path only (a game whose drive is not connected).
  bool FindPath(const std::string& exe_path, Row& out) const;
  void Put(const Game& g, uint32_t title_id, const std::string& name);

 private:
  mutable std::mutex mutex_;
  std::map<std::string, Row> rows_;
};

class GameLibrary {
 public:
  // What is in /data/xps360/games, with the cached names (sorted by them).
  // Never throws away the whole list for one entry: each entry is checked
  // on its own and every skip is logged. error() says why nothing could be
  // read at all.
  void Scan(const TitleCache& cache);
  std::vector<Game>& games() { return games_; }
  const std::string& error() const { return error_; }

 private:
  std::string error_;
  std::vector<Game> games_;
};

// Every entry of games/ with its size and time: changes when a game is
// added, removed or still growing (an upload in progress).
std::string GamesSignature();

// ------------------------------------------------------------ XPS360 ui8
// Add Games: games kept anywhere (/data, USB drives, extended storage) are
// listed from launcher/library.txt ("path \t boot file \t name" lines) and
// run from where they are. hidden.txt: games of /data/xps360/games taken
// out of the library (Game Options > Remove from library; files stay).
inline constexpr const char* kLibraryFile = "/data/xps360/launcher/library.txt";
inline constexpr const char* kHiddenFile = "/data/xps360/launcher/hidden.txt";

enum class PathKind {
  kNone,        // nothing usable
  kFolder,      // a plain folder (open it)
  kXexFolder,   // a game folder with default.xex
  kDiscFolder,  // a folder of one game's disc images (5i)
  kIso,         // a disc image
  kContainer,   // a game package (STFS / SVOD), exe = the package file
};
struct PathInfo {
  PathKind kind = PathKind::kNone;
  std::string exe;   // boot file: default.xex, the play disc, the package
  std::string name;  // readable name (package title / cleaned file name)
  uint32_t title_id = 0;      // packages: from the header
  uint32_t content_type = 0;  // packages
  int discs = 0;
  bool install = false;  // an install disc (not a game by itself)
  bool Game() const {
    return kind == PathKind::kXexFolder || kind == PathKind::kDiscFolder ||
           (kind == PathKind::kIso && !install) || kind == PathKind::kContainer;
  }
  // The path the library keeps: the package file for packages.
  std::string LibraryPath(const std::string& path) const {
    return kind == PathKind::kContainer && !exe.empty() ? exe : path;
  }
};
// A game package's header (CON / LIVE / PIRS). False: not a package, or not
// a game (DLC, saves, title updates...).
bool ReadPackage(const std::string& path, PathInfo& out);
std::string PackageKindText(uint32_t content_type);
// XPS360 xbla: the game package inside a folder: a package file in it, or the
// Content layout <TitleID>/<ContentType>/<package> (Arcade 000D0000, Games
// on Demand 00007000 with its .data folder beside it), up to 3 folders
// down. |out| = the best one (a full game before a demo). Returns how many
// different games (title ids) were found; 0 = none.
int FindPackageIn(const std::string& dir, PathInfo& out);
// XPS360 xbla: a package's own name and title icon (PNG) from its header,
// for packages whose default.xex can't be read for them.
bool ReadPackageArt(const std::string& path, uint32_t* title_id, std::string* name,
                    std::vector<uint8_t>* png);
// XPS360 xbla: whether the games folder scan (5i rules) lists games/<name>.
bool ListedByGamesScan(const std::string& name);
// What a folder or file holds. A folder named by a title id (8 hex digits)
// holding exactly one game package (<TID>/<type>/<package>) is that game.
PathInfo Classify(const std::string& path);
// The library key a path has: "games/<name>" inside /data/xps360/games,
// else the path itself.
std::string KeyForPath(const std::string& path);
struct LibraryEntry {
  std::string path, exe, name;
};
std::vector<LibraryEntry> LoadLibraryEntries();
std::vector<std::string> LoadHidden();
// Adds (or shows again) a game. *already: it was in the library.
bool AddToLibrary(const std::string& path, const PathInfo& info, bool* already,
                  std::string* why);
// Takes a game out of the library (its files stay).
bool RemoveFromLibrary(const std::string& key, std::string* why);
// Scan this folder: every game inside |dir| and its folders.
struct FoundGame {
  std::string path;
  PathInfo info;
};
std::vector<FoundGame> FindGames(const std::string& dir,
                                 std::atomic<int>* progress,
                                 const std::atomic<bool>* stop);
// "/mnt/usb0/Games" -> "USB drive 1"-style drive name + the rest.
std::string DriveName(const std::string& path, std::string* drive_root);

}  // namespace xps360::launcher

#endif  // XENIA_APP_PS5_XPS360_LIBRARY_H_
