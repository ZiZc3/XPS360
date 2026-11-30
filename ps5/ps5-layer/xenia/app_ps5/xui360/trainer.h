/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 trainer (cheats): Aurora trainers (Trainer<name>.xex, "framework 1.0",   *
 * the XYZEngine ones of the Aurora trainer pack).                           *
 *                                                                            *
 * What such a trainer is (K:\hydroid-work\tmp\trainer, Halo 3 / GTA IV ones): *
 *  - a devkit-signed, LZX-compressed DLL (base 0x91020000) that imports      *
 *    only xam + xboxkrnl and exports 8 ordinals;                             *
 *  - its XEX resource "aurora" is a JSON manifest: title id, title updates   *
 *    it was made for (tuver), display name, author, version and the cheats  *
 *    ({"text", "type": "toggle", "default"});                                *
 *  - DllMain only builds the cheat table. Aurora starts it: ordinal 2        *
 *    Start('AUOA', mask of cheats on, 0); ordinal 6 = its cheat table        *
 *    (+0xE4 count, +0xE8 entries {type, state, wchar* name, toggle fn});     *
 *    ordinal 3 Stop, 4 unload, 8 running. A toggle fn flips the cheat and    *
 *    returns the new state. Its own threads check the title / TU, then       *
 *    rewrite game code (hooks, instruction swaps) every 60 ms.               *
 *  - Aurora's in-game plugin (dll.aurora.nova) is optional: without it the   *
 *    trainer skips its notifications and menu.                               *
 *                                                                            *
 * XPS360 is the Aurora side: the game's trainer is loaded with the game      *
 * (Edge's plugin loader, PluginLoader::Xps360LoadModule), started with the  *
 * game's choices, and toggled live from the Guide. The game's code that the  *
 * trainer rewrites is found by comparing the code sections every 100 ms;     *
 * the JIT drops what it compiled from it and old entries jump to a fresh    *
 * compile. The native tier (way 3) is off for such a session.               *
 *                                                                            *
 * Files: /data/xps360/trainers/<TITLEID>/<name>.xex (the user's own, or the one   *
 * downloaded on the console from github.com/StonedModder/Aurora-JTAG-RGH-    *
 * Trainer-Pack-Repository - that game's trainer, or the whole pack from     *
 * Settings > System; never bundled).                                         *
 * Choices in the game's own toml: ps5_trainer (load it), ps5_trainer_cheats *
 * ("+Name|-Name"), ps5_trainer_file.                                         *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_TRAINER_H_
#define XENIA_APP_PS5_XUI360_TRAINER_H_

#include <atomic>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace xe {
namespace kernel {
class KernelState;
class UserModule;
}  // namespace kernel
namespace patcher {
class PluginLoader;
}
}  // namespace xe

namespace xps360::trainer {

constexpr const char* kRoot = "/data/xps360/trainers";

// ------------------------------------------------------------ a trainer file
struct Cheat {
  std::string name;
  bool def = false;  // "default" in its manifest (XPS360 starts all off)
};
struct Info {
  bool ok = false;
  std::string error;
  std::string path, file;
  bool has_manifest = false;  // the "aurora" resource
  std::string name, author, version, description, engine;
  uint32_t title_id = 0;
  std::vector<int> tus;  // title updates it was made for (empty: any)
  std::vector<Cheat> cheats;
};
// Parses the XEX (decrypt, decompress) and its "aurora" manifest.
Info ReadTrainer(const std::string& path);
std::string Dir(uint32_t title_id);
// The .xex files of a title's folder, sorted by name (full paths).
std::vector<std::string> LocalFiles(uint32_t title_id);
// XPS360 trv: does a trainer fit the game's version? Its manifest names the
// title updates it was made for (tuver); the game is title update 0 without
// an installed one (content/0000000000000000/<TID>/000B0000), else "some
// title update" (its number is not known: any update the trainer names
// counts). |forced_tu| >= 0: ps5_trainer_tu (the number the user set).
struct Fit {
  bool ok = true;
  bool tu_installed = false;
  int game_tu = 0;        // 0: no title update, -1: one (number not known)
  std::vector<int> need;  // the trainer's title updates (empty: any)
  std::string label;      // the greyed row when !ok
  std::string help;
};
bool TuInstalled(uint32_t title_id);
Fit CheckFit(uint32_t title_id, const Info& info, int forced_tu = -1);
// The file a game uses: |chosen| (ps5_trainer_file) when it is there, else
// the first that fits the game's title update (XPS360 trv: the pack keeps a
// title's trainers for other updates too), else the first. Empty: none.
std::string PickFile(uint32_t title_id, const std::string& chosen, int forced_tu = -1);

// ------------------------------------------------------------ the repository
struct RepoFile {
  std::string name, url;
  int64_t size = -1;
};
struct RepoAnswer {
  bool answered = false;  // false: offline / GitHub did not answer
  std::vector<RepoFile> files;
  std::string error;
};
// Which trainers the pack has for |title_id| (GitHub contents API). Cached in
// memory and in trainers/repo/<TID>.txt for a day. |network| false: the
// cache only.
RepoAnswer CheckRepo(uint32_t title_id, bool network);
// Downloads one into trainers/<TID>/<name>. Blocking.
bool Download(uint32_t title_id, const RepoFile& f, std::string* error);

// ------------------------------------------------------------ the whole pack
// XPS360 tpack: Settings > System > "Download Trainers Pack". The pack's
// list (GitHub git tree API, 1 call + 1 for the branch's commit), then every
// trainer from raw.githubusercontent.com at that commit, 4 keep-alive
// connections, each file's git blob SHA-1 checked. Into
// trainers/<TID>/<the pack's file name> only; trainers/pack.txt books what
// the pack wrote (name, blob SHA-1, size). Again = update: a booked file with
// the same SHA-1 is skipped, a changed one replaced. A file of the same name
// the pack did not write (the user's own) is never overwritten.
enum class PackStage { kIdle, kListing, kChecking, kDownloading, kDone, kFailed,
                       kCancelled };
struct PackProgress {
  std::atomic<int> stage{0};  // PackStage
  std::atomic<int> files_done{0}, files_total{0};
  std::atomic<int64_t> bytes_done{0}, bytes_total{0};
  std::atomic<bool> cancel{false};
};
PackProgress& Pack();
struct PackResult {
  bool ok = false;
  std::string error;
  int games_in_pack = 0, files_in_pack = 0;
  int fetched = 0, updated = 0, unchanged = 0, kept_yours = 0, failed = 0;
  int games_on_console = 0;  // games with a pack trainer now
  double seconds = 0;
};
// Starts the download thread; false when one runs already.
bool StartPackDownload();
PackResult LastPackResult();
struct PackStatus {
  int games_in_pack = 0;  // from the last list (0: never listed)
  int games = 0;          // games with a trainer the pack wrote
  long time = 0;          // last full run (unix), 0 = never
};
PackStatus GetPackStatus();  // trainers/pack.txt (small)

// ------------------------------------------------------------ choices
// "+Name|-Name" (as ps5_game_patches).
std::vector<std::pair<std::string, bool>> ParseChoices(const std::string& text);
std::string FormatChoices(const std::vector<std::pair<std::string, bool>>& list);
// Escaped for a toml string value, quotes included.
std::string TomlQuote(const std::string& s);

// ------------------------------------------------------------ game process
// Emulator::CompleteLaunch, after the plugins: loads + starts the game's
// trainer when ps5_trainer is on (patch_src_ps5.py "trainer").
void OnTitleLaunched(xe::kernel::KernelState* kernel_state,
                     xe::patcher::PluginLoader* loader, uint32_t title_id);
// xps360_main.cc: the session runs without the native tier (way 3) and with
// writable code when this game's trainer is on.
// XPS360 trv: false when the game's trainer is for another title update
// (it is then not loaded; the session keeps way 3).
bool WantedForThisGame(uint32_t title_id);

struct LiveCheat {
  std::string name;
  bool on = false;
};
enum class State { kNone, kStarting, kRunning, kStopped, kFailed };
State LiveState();
// The running title has a trainer file (loaded or not).
bool HasLocalTrainer();
std::string LiveStatus();  // a line for the Guide ("Running", why it stopped)
// XPS360 trv: the running game's trainer is for another title update (then
// |label| / |help| say which; the Guide shows them instead of cheats).
bool LiveWrongVersion(std::string* label, std::string* help);
std::string LiveTrainerName();
std::vector<LiveCheat> LiveCheats();
// Asynchronous (a guest call); LiveCheats shows the new state at once.
void SetLive(int index, bool on);
// "+Name|-Name" of the live states, for Save in the Guide.
std::string LiveChoices();

}  // namespace xps360::trainer

#endif  // XENIA_APP_PS5_XUI360_TRAINER_H_
