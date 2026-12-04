/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 options (ui6, launcher v2): the data behind the dashboard's list    *
 * pages - no drawing here.                                                    *
 *  - settings.toml: one key changed in place, every other byte kept.          *
 *  - pins: launcher/pins.txt (one game key a line, in pin order).             *
 *  - patches of a title: the bundled patch DB merged with the user's files   *
 *    in /data/xps360/patches (Edge's EnumeratePatchesForTitle), plus the      *
 *    built-in game-fix list (base/xps360_gamefix.h). XPS360 gpatch: a toggle *
 *    writes the game's own toml (ps5_game_patches = "+Name|-Name"), never a  *
 *    patch file; community patches are OFF until turned on there.            *
 *  - caches: per game (manifests/<TID>, cache/shaders/{local,shareable}/     *
 *    <TID>.*, the game's way-3 pack folder w3cache/v3/<XEX> from             *
 *    launcher/prepared.txt) and all (the clear-all set: + Mesa, modules,     *
 *    cache0/1, ss, uber). Game saves (content/) and settings are never       *
 *    touched.                                                                *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_OPTIONS_H_
#define XENIA_APP_PS5_XUI360_OPTIONS_H_

#include <cstdint>
#include <string>
#include <vector>

#include "xenia/app_ps5/xps360_library.h"

namespace xps360::xui::options {

// ------------------------------------------------------------ settings.toml
// Sets |name| = |toml_value| (e.g. "true", "40", "\"AZiZ\"") in
// /data/xps360/settings.toml: the last line naming the key is replaced
// (its line ending kept), else one line is appended. Every other byte stays.
bool SetSetting(const std::string& name, const std::string& toml_value);
// XPS360 fgen: the same in another file (a game's own toml; made when
// missing).
bool SetSettingIn(const std::string& path, const std::string& name,
                  const std::string& toml_value);
// XPS360 fgen: a game's own settings file, as the game process reads it
// (xps360_main.cc): the path without "/default.xex" or the extension, +
// ".toml" ("/data/xps360/games/Halo 3.toml").
std::string GameSettingsFile(const launcher::Game& g);
// XPS360 fgen: an integer key's value in a toml file (the last line naming
// it), or |fallback|.
int SettingIntIn(const std::string& path, const std::string& name, int fallback);
// XPS360 fgen: ps5_frame_gen (frame generation for all games).
bool FrameGenForAllGames();
// XPS360 fgoff: false = frame generation parked (its rows are hidden).
bool FrameGenAllowed();
// XPS360 lsfg: the visible frame generation choices (MihawkGen stays parked).
enum FrameGenChoice : int { kFrameGenOff = 0, kFrameGenFsr3 = 1, kFrameGenLossless = 2 };
// Settings > Display: ps5_frame_gen + ps5_frame_gen_method.
int FrameGenChoiceForAllGames();
void SetFrameGenForAllGames(int choice);  // live + settings.toml
// A game's ps5_frame_gen_game for a choice (Off 0, Lossless 2, FSR 3 3), and
// back (-1 / 1: Default, handled by the caller).
int FrameGenGameValue(int choice);
int FrameGenChoiceOfGameValue(int value);
const char* FrameGenChoiceName(int choice);
// Whether Lossless.dll is in /data/xps360/lossless (any case).
bool LosslessDllInstalled();

// ------------------------------------------------------------ pins
std::vector<std::string> LoadPins();
bool SavePins(const std::vector<std::string>& keys);

// ------------------------------------------------------------ patches
struct PatchRow {
  std::string file;      // the .patch.toml's name
  size_t index = 0;      // the patch's place in that file
  std::string name, description, author;
  bool on = false;       // what the game will get
  bool builtin = false;  // a built-in default fix (xps360_gamefix.h)
  bool user = false;     // the user's patch file names it
  // XPS360 gpatch: the game's own choice (ps5_game_patches in its toml).
  bool chosen = false;       // the toml names it
  bool default_on = false;   // what it is without a choice
  bool other = false;        // made for another version of the game's code
  uint64_t seen_hash = 0;    // this disc's code (0 = not known yet)
  // XPS360 fable: needs a bigger EDRAM than the Xbox 360's (the file says
  // "Requires extended edram_tile_count"); never applied, no switch.
  bool unsupported = false;
};
struct GameFix {
  std::string name;               // "GTA San Andreas (2014 disc)"
  std::vector<std::string> what;  // "60 FPS", "xenos_sample_positions = true"
  // 1 = this disc (seen in its last session log), 0 = not known yet,
  // -1 = another disc of the title (the fix is not for it).
  int disc = 0;
  uint64_t module_hash = 0, seen_hash = 0;
};
// The title's built-in fixes (game process' log decides the disc).
std::vector<GameFix> BuiltinFixes(uint32_t title_id, const std::string& key);
// Slow the first time (the bundles decompress): call off the frame thread.
// XPS360 gpatch: this disc's patches first, then other versions' (other).
std::vector<PatchRow> ListPatches(const launcher::Game& g);
// XPS360 gpatch: the choice goes into the game's own toml
// (ps5_game_patches); no patch file is written.
bool SetPatch(const launcher::Game& g, const PatchRow& row, bool on,
              std::string* error);

// ------------------------------------------------------------ caches
struct CacheSize {
  uint64_t shader_bytes = 0, cpu_bytes = 0;
  int files = 0;
  uint64_t total() const { return shader_bytes + cpu_bytes; }
};
CacheSize GameCacheSize(const launcher::Game& g);
// Removes the game's caches (refused while the prepare pass works on a game).
// XPS360 bg: everything a fresh start builds again - its own files, every
// w3cache version of its pack, its prepared.txt row, and the shared compile
// stores (Mesa, ss, uber, modules). Saves, settings, DLC / title updates,
// trainers and the 360 cache drives are never touched.
// |report| = what happened, for the page and the log.
bool ClearGameCache(const launcher::Game& g, std::string* report);
CacheSize AllCacheSize();
bool ClearAllCaches(std::string* report);
std::string SizeText(uint64_t bytes);  // "1.4 GB", "820 MB", "12 KB"

// ------------------------------------------------------------ about
struct Credit {
  const char* name;
  const char* licence;
  const char* what;
};
const std::vector<Credit>& Credits();
std::string BuildText();  // "Build 0.1.0" (About)

}  // namespace xps360::xui::options

#endif  // XENIA_APP_PS5_XUI360_OPTIONS_H_
