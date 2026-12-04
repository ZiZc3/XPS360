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
    // Issue #10: the same black triangles on characters as Gears 1 (MSAA
    // resolve of the dynamic lighting). Its game-patches "Black Shading Fix"
    // (GUseTilingMode = FALSE: no MSAA tiling for the scene) + the Xenos
    // sample positions for the MSAA targets left, as for Gears 1. The base
    // disc (the reporter's module) and title update 6.
    {0x4D53082D, 0xBDB97753374D520Aull, "Gears of War 2 (base disc)",
     "4D53082D - Gears of War 2.patch.toml",
     {"Black Shading Fix"},
     {{"xenos_sample_positions", "true"}}},
    {0x4D53082D, 0x62547A005C0420D2ull, "Gears of War 2 (TU6)",
     "4D53082D - Gears of War 2 (TU6).patch.toml",
     {"Black Shading Fix"},
     {{"xenos_sample_positions", "true"}}},
    // Issue #8: at 2x / 3x resolution the fighters' clothes turn pink (the
    // white coat, Pyrrha's skirt) and her shield black. The game paints each
    // character's customised colours into small offscreen targets and samples
    // them as textures; upscaled, those come back wrong (Xenia Edge issue
    // #276: "upscaling needs draw_resolution_scale_threshold"). Targets up to
    // 640 pixels wide stay at native size: 320 fixed Patroklos only, 640 both
    // (console, Training, Unknown Forest). The scene itself (1280) is still
    // scaled. Options only; every resolution scale reads it (1x ignores it).
    {0x4E4D083D, 0xC42992AED094B83Eull, "Soulcalibur V", "", {},
     {{"draw_resolution_scale_threshold", "640"}}},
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
    // Issue #7: the world flickers (whole rooms missing for one frame, the
    // game drew ~820 instead of ~1300 draws) with occlusion_query "fast": a
    // cached query result culled them. "strict" waits for the real result;
    // checked on the console (Abstergo lab: 0 dips, same 33.4 ms frames).
    // Options only, no patch file. Every module of the title (the checked
    // disc was module BB814EE60DB35527).
    {0x5553083B, 0, "Assassin's Creed II", "", {},
     {{"occlusion_query", "\"strict\""}}},
    // The same engine and the same fix for the other Assassin's Creed games
    // (the Xenia game wiki: "prevents geometry flickering"). Every module of
    // the title; not checked on the console.
    {0x555307D4, 0, "Assassin's Creed", "", {},
     {{"occlusion_query", "\"strict\""}}},
    {0x5553085D, 0, "Assassin's Creed: Brotherhood", "", {},
     {{"occlusion_query", "\"strict\""}}},
    {0x55530879, 0, "Assassin's Creed: Revelations", "", {},
     {{"occlusion_query", "\"strict\""}}},
    {0x555308AE, 0, "Assassin's Creed III", "", {},
     {{"occlusion_query", "\"strict\""}}},
    // Rogue: the same flicker seen by the user on the console.
    {0x555308C2, 0, "Assassin's Creed IV: Black Flag", "", {},
     {{"occlusion_query", "\"strict\""}}},
    {0x555308CE, 0, "Assassin's Creed Rogue", "", {},
     {{"occlusion_query", "\"strict\""}}},
};

// XPS360 rcap: games whose speed (and with it their timing) breaks above a
// resolution scale: the launch runs at most at max_scale, whatever was chosen
// (app_ps5/xps360_main.cc, before the GPU starts). Every module of the title.
// ps5_game_fixes = false turns this off too.
struct ScaleCap {
  uint32_t title_id;
  int max_scale;
  const char* name;
};
inline constexpr ScaleCap kScaleCaps[] = {
    // Issue #13: at 3x (4K) the in-engine cutscenes drop to ~50 fps (GPU
    // ~25 ms a frame) and the game moves them a step per frame while the
    // voices play in real time: picture and sound drift apart. At 2x the
    // Chapter 1 cutscene holds 60 (checked on the console, 1x / 2x / 3x).
    {0x544307D5, 2, "Ninja Gaiden II"},
};

inline const ScaleCap* FindScaleCap(uint32_t title_id) {
  for (const ScaleCap& c : kScaleCaps) {
    if (title_id && c.title_id == title_id) return &c;
  }
  return nullptr;
}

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
