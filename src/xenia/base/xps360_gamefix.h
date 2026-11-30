/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 gfx: built-in per-game default fixes, ON for every user.            *
 *                                                                            *
 * Each entry is keyed by title id + module hash (the exact disc / xex; 0 =   *
 * every module of the title). It can turn on bundled game patches by name    *
 * (through the normal patcher path: patcher/patch_db.cc GetTitlePatches) and *
 * set options for that game only (before any guest code runs, after the XEX  *
 * is loaded: Emulator::PrepareLaunch, before the shader storage starts).     *
 *                                                                            *
 * The user always wins:                                                      *
 *  - a local patch file (/data/xps360/patches) that names the patch keeps    *
 *    its own is_enabled;                                                     *
 *  - an option set in any settings file (settings.toml, games/<name>.toml,   *
 *    config/<TITLEID>.toml) is left as the user set it;                      *
 *  - ps5_game_fixes = false turns the whole list off.                        *
 * Nothing is restored on exit (one game per process).                        *
 ******************************************************************************
 */

#ifndef XENIA_BASE_XPS360_GAMEFIX_H_
#define XENIA_BASE_XPS360_GAMEFIX_H_

#include <atomic>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"

DECLARE_bool(ps5_game_fixes);  // patcher/patch_db.cc
DECLARE_bool(ps5_fable2_dyn60);  // XPS360 f2perf: kernel/xboxkrnl_video.cc

namespace xe {
namespace xps360_gamefix {

// XPS360 f2perf: Fable II (GOTY disc) "60 FPS" runs as dynamic 60: the patch
// itself is not applied (patch_db.cc) and VdSwap sets the game's present
// interval each frame - ONE while the game holds 60, TWO (an even 30, the
// Xbox 360's own rate) where it can't. 1 = armed.
inline std::atomic<uint32_t> dyn60_armed{0};

struct CvarSet {
  const char* name;
  const char* value;  // a TOML value: true, 2, "text"
};

struct Entry {
  uint32_t title_id;
  uint64_t module_hash;  // 0 = any module of the title
  const char* name;
  const char* patch_file;     // the bundled .patch.toml the patches are in
  const char* patches[4];     // patch names to turn on (nullptr ends)
  CvarSet cvars[4];           // options for this game (name nullptr ends)
};

// Add games here.
inline constexpr Entry kList[] = {
    {0x4D5307D5, 0x1B591620508434A2ull, "Gears of War (base disc)",
     "4D5307D5 - Gears of War.patch.toml",
     {"Black Shading Fix"},
     {{"xenos_sample_positions", "true"}}},
    // 60 FPS (present every vblank; CTimer uses real time, speed checked by
    // the in-game clock on the console: 1 game minute = 1 s at 60).
    {0x545408B8, 0x28EFB24E3BE31093ull, "GTA San Andreas (2014 disc)",
     "545408B8 - Grand Theft Auto San Andreas.patch.toml",
     {"60 FPS"},
     {}},
    // START SOLO CAMPAIGN from the title screen: black screen for good. The
    // campaign start (main thread) waits for the loading-screen sound fade to
    // end; the render thread restarts that fade whenever it sees it stopped,
    // also right after the main thread forced it to end, so the main thread's
    // next check never sees it done (it only escaped when a long frame let the
    // main thread check twice in a row).
    {0x4D53085B, 0x17887E84979FCCC7ull, "Halo: Reach (base disc)",
     "4D53085B - Halo Reach (XPS360).patch.toml",
     {"Campaign Start Fix"},
     {}},
};

inline const Entry* Find(uint32_t title_id, uint64_t module_hash) {
  for (const Entry& e : kList) {
    if (e.title_id == title_id &&
        (!e.module_hash || e.module_hash == module_hash)) {
      return &e;
    }
  }
  return nullptr;
}

// Options a settings file set (ApplySettingsFile, app_ps5/xps360_main.cc).
struct UserSetting {
  std::string name;
  std::string file;
};
inline std::vector<UserSetting> user_settings;

inline void NoteUserSetting(std::string_view name, std::string_view file) {
  user_settings.push_back({std::string(name), std::string(file)});
}

inline const UserSetting* UserSet(std::string_view name) {
  const UserSetting* last = nullptr;
  for (const UserSetting& s : user_settings) {
    if (s.name == name) last = &s;
  }
  return last;
}

// Emulator::PrepareLaunch, after the main XEX is loaded and patched.
inline void ApplyCvars(uint32_t title_id, uint64_t module_hash) {
  const Entry* e = Find(title_id, module_hash);
  if (!e) {
    for (const Entry& any : kList) {
      if (any.title_id == title_id) {
        XELOGI(
            "XPS360 gamefix: title {:08X} module {:016X} -> not this list "
            "entry's module ({} is {:016X}), no built-in fixes",
            title_id, module_hash, any.name, any.module_hash);
        return;
      }
    }
    return;
  }
  for (const CvarSet& c : e->cvars) {
    if (!c.name) break;
    if (!cvars::ps5_game_fixes) {
      XELOGI(
          "XPS360 gamefix: title {:08X} module {:016X} ({}) -> {} = {} "
          "skipped (list off: ps5_game_fixes = false)",
          title_id, module_hash, e->name, c.name, c.value);
      continue;
    }
    if (const UserSetting* u = UserSet(c.name)) {
      std::string now = "?";
      if (cvar::ConfigVars) {
        auto it = cvar::ConfigVars->find(c.name);
        if (it != cvar::ConfigVars->end()) now = it->second->config_value();
      }
      XELOGI(
          "XPS360 gamefix: title {:08X} module {:016X} ({}) -> {} = {} "
          "skipped (user override in {}: {})",
          title_id, module_hash, e->name, c.name, c.value, u->file, now);
      continue;
    }
    if (!cvar::ConfigVars) break;
    auto it = cvar::ConfigVars->find(c.name);
    if (it == cvar::ConfigVars->end()) {
      XELOGW("XPS360 gamefix: no option named '{}' ({})", c.name, e->name);
      continue;
    }
    toml::table t;
    try {
      t = toml::parse(std::string("v = ") + c.value);
    } catch (...) {
      XELOGW("XPS360 gamefix: value '{}' of {} does not parse", c.value,
             c.name);
      continue;
    }
    if (const toml::node* v = t.get("v")) {
      it->second->LoadConfigValue(v);
      XELOGI(
          "XPS360 gamefix: title {:08X} module {:016X} ({}) -> {} = {} "
          "(built-in default)",
          title_id, module_hash, e->name, c.name,
          it->second->config_value());
    }
  }
}

}  // namespace xps360_gamefix
}  // namespace xe

#endif  // XENIA_BASE_XPS360_GAMEFIX_H_
