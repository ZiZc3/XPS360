/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 game overlay (ui4). See game_overlay.h.                              *
 *                                                                            *
 * Look (UI-REFERENCE.md 4.6 / 4.7, 1280x720 units): the Metro Guide - title  *
 * "Xbox Guide" over a 684 x 316 panel (x 320-1004, y 202-518), slate side    *
 * tabs with turned text, light list pane, green selected row, clock top     *
 * right, prompts under it; the game behind blurred and dimmed 88 %. Motion:  *
 * zoom 0.1 -> 1.05 -> 1.0 in 300 ms, close 200 ms. Toast: a round green orb  *
 * with the trophy pops in (0.56 -> 1.04 in 180 ms -> 1.0 in 115 ms), the     *
 * dark pill unrolls to the right from behind it (265 ms), 4 s on screen,     *
 * then rolls back (320 ms). Sounds and the trophy are the console's own,     *
 * read from launcher/dash (the user's System Update extraction).             *
 *                                                                            *
 * Threads: the GPU thread (or the presenter's repaint) records our pass in   *
 * Xps360Record under mutex_; Xps360Submit runs right after the game's own    *
 * submission. The overlay thread sleeps on a condition variable while        *
 * nothing shows; while something shows it ticks at 60 Hz (pad, sounds,      *
 * timing) and repaints itself when the game sends no frame for 100 ms        *
 * (paused or loading). It never holds mutex_ while it calls the presenter.  *
 *                                                                            *
 * XPS360 gkb: the games' system keyboard (XamShowKeyboardUI, kernel/xam/      *
 * xam_ui.cc) - the dashboard's text keyboard (metro_styles.inc) over the     *
 * game with the Guide's frosted backdrop: the game's title, description and  *
 * default text, its max length; Cross types, Circle deletes (empty: cancel), *
 * Square capitals, Triangle space, R2 / Options Done. The XAM thread waits   *
 * on its answer; the game gets an idle pad meanwhile. The renderer is made   *
 * at game start now (the first Guide open made it: ~54 ms).                  *
 *                                                                            *
 * XPS360 gset: Settings is a category list (Picture, Sound, Performance,     *
 * Controller, Game: an icon and a line of help each); a category opens its   *
 * page of rows - choices and sliders that apply live (Left / Right), "Save   *
 * for this game" (the game's toml, options::SetSettingIn), Restart game (a   *
 * fresh process, as a launcher start). Picture options another part owns     *
 * (ps5_aa, ps5_cas, ps5_cas_strength, ps5_gamma, ps5_upscale, ps5_aniso) are *
 * found by name and greyed when missing; a change calls                      *
 * xps360_picture_changed_hook. The performance overlay is perf_hud.cc.       *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/game_overlay.h"

#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <condition_variable>
#include <cstdio>
#include <ctime>
#include <deque>
#include <functional>
#include <memory>
#include <set>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "third_party/stb/stb_image.h"
#include "xenia/app_ps5/pad_feel_ps5.h"  // XPS360 gset (trigger mode names)
#include "xenia/app_ps5/xps360_launcher.h"
#include "xenia/app_ps5/xps360_library.h"
#include "xenia/app_ps5/xps360_start.h"  // XPS360 gset (Restart game)
#include "xenia/app_ps5/xui360/anim.h"
#include "xenia/app_ps5/xui360/assets/icons_atlas.h"  // XPS360 gset
#include "xenia/app_ps5/xui360/canvas.h"
#include "xenia/app_ps5/xui360/i18n.h"  // XPS360 lang
#include "xenia/app_ps5/xps360_titleinfo.h"  // XPS360 trophy (achievement lists)
#include "xenia/app_ps5/xui360/notify.h"     // XPS360 trophy
#include "xenia/app_ps5/xui360/trophy.h"     // XPS360 trophy
#include "xenia/app_ps5/xui360/options.h"   // XPS360 gset (Save for this game)
#include "xenia/app_ps5/xui360/perf_hud.h"  // XPS360 gset
#include "xenia/app_ps5/xui360/renderer.h"
#include "xenia/app_ps5/xui360/sound.h"
#include "xenia/app_ps5/xui360/trainer.h"  // XPS360 trainer (Game: cheats)
#include "xenia/base/cvar.h"
#include "xenia/base/xps360_release.h"  // XPS360 rel1
#include "xenia/base/logging.h"
#include "xenia/base/xps360_vclock.h"           // XPS360 xbla (Guide 60 Hz)
#include "xenia/kernel/kernel_state.h"          // XPS360 ui9 (who is signed in)
#include "xenia/kernel/xam/profile_manager.h"  // XPS360 ui9
#include "xenia/kernel/xam/xam_state.h"        // XPS360 ui9
#include "xenia/app_ps5/dualsense_input_ps5.h"  // XPS360 mp (players' pads)
#include "xenia/app_ps5/xui360/accounts.h"      // XPS360 mp (players' profiles)
#include "xenia/ui/presenter.h"
#include "xenia/ui/vulkan/vulkan_presenter.h"
#include "xenia/ui/vulkan/xps360_pq.h"  // XPS360 pq (Picture rows, live)
#include "xenia/ui/vulkan/vulkan_util.h"  // XPS360 olay (the layer images)

namespace xe::kernel {
KernelState* kernel_state();  // kernel_state.cc (XPS360 ui9)
}  // namespace xe::kernel

DEFINE_bool(ps5_guide_overlay, true,  // v1.0: on for everyone (user)
            "XPS360 ui4/ui5: the 360-style Guide in games, opened by holding the "
            "touchpad click 0.5 s (tpb; a quick click is the Xbox Back button): "
            "Resume, Press Back in Game, Quit to Dashboard, Game Details, "
            "Settings. The game gets an idle pad while it is open. Off "
            "= the old Options + touchpad 1.5 s straight home.",
            "XPS360");
DEFINE_bool(ps5_guide_pause, true,  // v1.0: on for everyone (user)
            "XPS360 ui5: also pause the game while the Guide is open, the "
            "XPSemu way: guest CPUs parked between fibers, guest clock frozen "
            "(no time jump after), no vblanks, audio paused.",
            "XPS360");
DEFINE_bool(ps5_achievement_toast, true,  // v1.0: on for everyone (user)
            "XPS360 ui4: the 360-style 'Achievement unlocked' toast in games.",
            "XPS360");
DEFINE_int32(ps5_achievement_toast_test, 0,
             "XPS360 ui4: a test toast this many seconds after the game starts "
             "(0 = off; needs ps5_achievement_toast).",
             "XPS360");
DEFINE_int32(ps5_achievement_style, 1,
             "XPS360 trophy: Settings > Launcher > Achievement style. 1 = PS5 "
             "trophies (the default); 0 = Xbox 360 achievements (the 360 toast, "
             "gamerscore). PS5 trophies: each "
             "unlock is the PS5's own system trophy notification (its look and "
             "sound, via the payload loader as PS5SX2 does), tiers from the "
             "gamerscore (< 20 G bronze, 20-49 silver, >= 50 gold, every "
             "achievement of a game = platinum); the dashboard lists show "
             "trophies. Needs ps5_achievement_toast for the pop-ups.",
             "XPS360");
// XPS360 olay (user: "the Xbox Guide looks scratchy in Renegade Ops"): a game
// whose picture is not 16:9 (Renegade Ops 1024x720, Halo 3 1152x640) had the
// Guide laid out at that width inside its picture and stretched unevenly to
// the TV. Such games get the Guide (keyboard, toasts) in a 16:9 layer of its
// own that the presenter draws over the picture at the TV's size. 16:9
// pictures (1280x720, 2560x1440, 3840x2160) keep the Guide in the picture,
// exactly as before.
DEFINE_bool(ps5_overlay_layer, true,
            "XPS360 olay: for a game whose picture is not 16:9, the Guide, "
            "keyboard and toasts are drawn in their own 16:9 layer over the "
            "picture at the TV's size (sharp, even proportions). 16:9 "
            "pictures are not affected. false = always inside the picture.",
            "XPS360");
DEFINE_bool(ps5_overlay_60hz, true,
            "XPS360 xbla: the in-game Guide, keyboard and achievement toast "
            "repaint themselves once a display vblank (60 Hz) over the game's "
            "last frame, whatever the game's frame rate or the Guide's pause "
            "(no 30 fps cadence pacing meanwhile). Off = the old way: the "
            "overlay showed only with the game's own frames (30 in a 30 fps "
            "game) and repainted itself only after 100 ms without one.",
            "XPS360");
// XPS360 gset: the Guide's Settings, per game (the game's toml; settings.toml
// is read after it, so these are keys the dashboard never writes there).
DEFINE_int32(ps5_hd_haptics_intensity_game, -1,
             "XPS360 gset: one game's own rumble strength, 0-100 % (its toml, "
             "written by the Guide's Save for this game): -1 = Default "
             "(ps5_hd_haptics_intensity).",
             "XPS360");
DECLARE_double(ps5_ui_slowmo);
DECLARE_int32(ps5_frame_gen_game);  // XPS360 fgen (ui/vulkan/xps360_fgen.inc)
DECLARE_int32(ps5_picture_shape);   // XPS360 gset (ui/presenter.cc)
DECLARE_bool(present_letterbox);
DECLARE_uint32(volume);             // apu/apu_flags.cc: the games' audio, live
DECLARE_int32(ps5_hd_haptics_intensity);  // app_ps5/pad_feel_ps5.cc
DECLARE_int32(ps5_adaptive_triggers);
DECLARE_int32(ps5_adaptive_triggers_game);
// XPS360 gset: app_ps5/xps360_main.cc - the boot target (Restart game) and the
// game's own toml (Save for this game).
extern std::string xps360_gset_boot_target;
extern std::string xps360_game_settings_file;
// XPS360 gset: called after the Guide changed a picture option (the cvar's
// name), so the picture code can apply it at once. Set by that code; null =
// the plain cvar write is all.
std::atomic<void (*)(const char* cvar)> xps360_picture_changed_hook{nullptr};
namespace xe::ui::vulkan {
bool Xps360FrameGenOn();  // XPS360 fgen
bool Xps360FrameGenAllowed();  // XPS360 fgoff (parked: rows hidden)
int32_t Xps360FrameGenMethod();  // XPS360 lsfg (-1 off, 1 Lossless, 2 FSR 3)
}
DECLARE_bool(ps5_game_keyboard);  // XPS360 gkb (kernel/xam/xam_ui.cc)
// kernel/xam/xam_ui.cc (patch gkb): shows the keyboard; |answer| (1 Done +
// text, 0 cancelled) is called once. False = no keyboard (the old answer).
extern bool (*xps360_game_keyboard_hook)(
    const std::string& title, const std::string& description,
    const std::string& default_text, uint32_t max_chars, uint32_t flags,
    std::function<void(int, const std::string&)> answer);
// app_ps5/dualsense_input_ps5.cc (gkb): R2 (0-255) as XPS360ReadPadForUI read it.
extern std::atomic<uint8_t> xps360_ui_right_trigger;

// app_ps5/dualsense_input_ps5.cc
extern std::atomic<uint32_t> xps360_guide_input;
bool XPS360ReadPadForUI(uint16_t* buttons, int16_t* lx, int16_t* ly);
bool XPS360ReadTouchForUI(bool* click, int* touches, int* x, int* id);
// ui5: the Guide's "Press Back in Game". XPS360 tpb2: Back held for the
// Guide's player until the game has read it (at least |min_ms|).
void XPS360PressBackInGame(int min_ms, const char* why);
// kernel/xam/achievement_manager.cc (patch ui4)
extern void (*xps360_achievement_hook)(uint32_t title_id, uint32_t achievement_id,
                                       uint32_t gamerscore, const std::string& name,
                                       const uint8_t* icon, size_t icon_size);
// kernel/xam/achievement_manager.cc (patch ui9): the earning profile's XUID,
// set right before the hook is called.
extern std::atomic<uint64_t> xps360_achievement_xuid;
extern "C" void __real_pthread_set_name_np(pthread_t thread, const char* name);

namespace xps360::xui::overlay {

namespace {

using Clock = std::chrono::steady_clock;
namespace vk = xe::ui::vulkan;
using i18n::TF;  // XPS360 lang: text made at run time (i18n.h)

constexpr const char* kDash = "/data/xps360/launcher/dash";
constexpr const char* kAchDir = "/data/xps360/launcher/ach";
constexpr const char* kAchList = "/data/xps360/launcher/ach/unlocked.txt";

// Xbox button bits.
constexpr uint16_t kUp = 0x0001, kDown = 0x0002, kLeft = 0x0004, kRight = 0x0008;
constexpr uint16_t kStart = 0x0010, kBack = 0x0020, kLB = 0x0100, kRB = 0x0200;
constexpr uint16_t kA = 0x1000, kB = 0x2000;
constexpr uint16_t kX = 0x4000, kY = 0x8000;  // XPS360 gkb: Square, Triangle

// XPS360 gkb: the game keyboard (the dashboard's text keyboard, ui7 / ui9).
constexpr const char* kKbRows[4] = {"1234567890", "qwertyuiop", "asdfghjkl'",
                                    "zxcvbnm-:."};
constexpr const char* kKbSpecial[4] = {"Space", "Delete", "Clear", "Done"};
constexpr int kKbCols = 10;
constexpr double kKbOpenS = 0.25, kKbCloseS = 0.18;
constexpr float kKbDim = 0.55f;
int KbKey(int col) { return std::clamp(col * 4 / kKbCols, 0, 3); }
int KbColOfKey(int key) { return std::clamp(key * kKbCols / 4 + 1, 0, kKbCols - 1); }
// Characters (not bytes) of UTF-8 text.
int Utf8Chars(const std::string& s) {
  int n = 0;
  for (char c : s) n += (uint8_t(c) & 0xC0) != 0x80;
  return n;
}
std::string Utf8Clip(std::string s, int max_chars) {
  int n = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    if ((uint8_t(s[i]) & 0xC0) != 0x80 && ++n > max_chars) {
      s.resize(i);
      break;
    }
  }
  return s;
}
int64_t SteadyUs() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
// XPS360 gkb: Guide open timing - when the touchpad was let go (steady us)
// and how long the Guide's details took to gather.
std::atomic<int64_t> g_guide_release_us{0};
std::atomic<int64_t> g_guide_gather_us{0};

// Guide timing (s, UI time) and look.
constexpr double kOpenS = 0.30, kOpenPeakS = 0.20, kCloseS = 0.20;
constexpr float kDim = 0.88f;
// Toast timing.
constexpr double kOrbGrow = 0.18, kOrbSettle = 0.115, kUnrollAt = 0.12,
                 kUnroll = 0.265, kHold = 4.0, kRollBack = 0.32, kOrbOut = 0.15;

enum class Phase { kClosed, kOpen, kClosing };
// XPS360 xbla: what an overlay timing line measures.
enum BurstKind { kBurstNone, kBurstOpen, kBurstIdle, kBurstClose, kBurstKbOpen,
                 kBurstKbIdle, kBurstKbClose, kBurstToast };
// XPS360 gset: kSettings = the category list, kSettingsPage = one
// category's rows, kConfirmRestart = Restart game's question.
enum class View { kHome, kDetails, kSettings, kConfirmQuit, kSettingsPage,
                  kConfirmRestart };

// ------------------------------------------------ XPS360 gset: settings
struct Category {
  const char* name;
  int icon;
  const char* help;
};
constexpr int kCategories = 5;
const Category kCats[kCategories] = {
    {"Picture", icons::kDesktop,
     "Anti-aliasing, sharpening, brightness, shape, upscaling"},
    {"Sound", icons::kSpeaker2, "The game's volume"},
    {"Performance", icons::kHistory, "The performance overlay"},
    {"Controller", icons::kXboxController,
     "Controllers and players, rumble strength, adaptive triggers"},  // XPS360 mp
    {"Game", icons::kApps, "Restart the game, save these settings for it, trainers"},
};
enum Cat { kCatPicture, kCatSound, kCatPerformance, kCatController, kCatGame,
           kCatTrainers };
// XPS360 tg: Game > Trainers, a page of its own (not in the category list).
const Category kTrainersCat = {"Trainers", icons::kSettings, "The game's trainer cheats"};
const Category& CatInfo(int cat) {
  return cat == kCatTrainers ? kTrainersCat : kCats[std::clamp(cat, 0, kCategories - 1)];
}

// One row of a settings page. Choice: |value| is the index into |choices|;
// slider: |value| in lo..hi by |step| (|unit| after it); action: |act|.
struct SRow {
  enum Kind { kChoice, kSlider, kAction } kind = kChoice;
  std::string label, help;
  std::vector<std::string> choices;
  int value = 0, lo = 0, hi = 100, step = 5;
  std::string unit;
  bool enabled = true;  // false: the option is not in this build
  std::function<void(int)> set;  // live
  std::function<void()> act;
  // Save for this game: the game's toml key and the value's toml text.
  std::string key, toml;
};

// Options other code owns (the picture helper's ps5_aa, ps5_cas...), found
// by name so a build without them still links: their rows show greyed.
::cvar::IConfigVar* FindCvar(const char* name) {
  if (!::cvar::ConfigVars) return nullptr;
  auto it = ::cvar::ConfigVars->find(name);
  return it == ::cvar::ConfigVars->end() ? nullptr : it->second;
}
// The value as a number ("true" = 1).
double CvarNumber(::cvar::IConfigVar* cv) {
  if (!cv) return 0;
  const std::string s = cv->config_value();
  if (s == "true") return 1;
  if (s == "false") return 0;
  return std::strtod(s.c_str(), nullptr);
}
bool CvarIsFloat(::cvar::IConfigVar* cv) {
  return dynamic_cast<::cvar::ConfigVar<double>*>(cv) ||
         dynamic_cast<::cvar::ConfigVar<float>*>(cv);
}
// Sets it now (the user's runtime choice wins over files until the next
// start), whatever its type is.
bool SetCvarNumber(::cvar::IConfigVar* cv, double v) {
  using ::cvar::ConfigVar;
  if (auto* b = dynamic_cast<ConfigVar<bool>*>(cv)) {
    b->OverrideConfigValue(v != 0);
  } else if (auto* i = dynamic_cast<ConfigVar<int32_t>*>(cv)) {
    i->OverrideConfigValue(int32_t(std::lround(v)));
  } else if (auto* u = dynamic_cast<ConfigVar<uint32_t>*>(cv)) {
    u->OverrideConfigValue(uint32_t(std::max(0L, std::lround(v))));
  } else if (auto* d = dynamic_cast<ConfigVar<double>*>(cv)) {
    d->OverrideConfigValue(v);
  } else if (auto* f = dynamic_cast<ConfigVar<float>*>(cv)) {
    f->OverrideConfigValue(float(v));
  } else if (auto* l = dynamic_cast<ConfigVar<int64_t>*>(cv)) {
    l->OverrideConfigValue(int64_t(std::llround(v)));
  } else {
    return false;
  }
  return true;
}
std::string TomlOf(::cvar::IConfigVar* cv) {
  return cv ? cv->config_value() : std::string();
}
// XPS360 pq: the Picture rows' values go through the pq live setters and
// getters (ui/vulkan/xps360_pq.h): on screen from the next game frame.
bool PqSetLive(const char* name, double v) {
  namespace pq = ::xps360::pq;
  const std::string n = name;
  const int i = int(std::lround(v));
  if (n == "ps5_aa") pq::SetAa(i);
  else if (n == "ps5_cas") pq::SetCas(i != 0);
  else if (n == "ps5_cas_strength") pq::SetCasStrength(i);
  else if (n == "ps5_gamma") pq::SetGamma(v);
  else if (n == "ps5_upscale") pq::SetUpscale(i);
  else if (n == "ps5_aniso") pq::SetAniso(i);
  else if (n == "ps5_deband") pq::SetDeband(i);  // XPS360 dbnd
  else if (n == "ps5_crt") pq::SetCrt(i);        // XPS360 crt
  else return false;
  return true;
}
void PqNow(const char* name, double* v) {
  namespace pq = ::xps360::pq;
  const std::string n = name;
  if (n == "ps5_aa") *v = pq::Aa();
  else if (n == "ps5_cas") *v = pq::Cas() ? 1 : 0;
  else if (n == "ps5_cas_strength") *v = pq::CasStrength();
  else if (n == "ps5_gamma") *v = pq::Gamma();
  else if (n == "ps5_upscale") *v = pq::Upscale();
  else if (n == "ps5_aniso") *v = pq::Aniso();
  else if (n == "ps5_deband") *v = pq::Deband();  // XPS360 dbnd
  else if (n == "ps5_crt") *v = pq::Crt();        // XPS360 crt
}
void PictureChanged(const char* name) {
  if (auto* hook = xps360_picture_changed_hook.load()) hook(name);
}
const char* const kHomeRows[] = {"Resume Game", "Press Back in Game",
                                 "Quit to Dashboard", "Game Details",
                                 "Settings"};
const char* const kTabNames[3] = {"Games & Apps", "Home", "Settings"};

// XPS360 trophy: the PS5 system trophy notification (below the overlay).
void SendTrophy(uint32_t title_id, uint32_t achievement_id, uint32_t gamerscore,
                const std::string& name, const std::string& game, bool platinum,
                bool test, std::function<void()> fallback,
                const uint8_t* icon_png = nullptr, size_t icon_size = 0);

struct Toast {
  uint32_t title_id = 0, score = 0;
  std::string name;
  std::vector<uint8_t> icon_rgba;
  int icon_w = 0, icon_h = 0;
  TextureId icon = kAnyTexture;
  double t0 = -1;  // UI time it started (-1 = queued)
  bool test = false;
};

std::string Trim(std::string s) {
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) {
    s.pop_back();
  }
  return s;
}

// XPS360 ui9: achievements per profile - ach/<XUID>/unlocked.txt; the old
// shared list belongs to ach/legacy_owner.txt's profile (the dashboard sets
// it once).
std::string UnlockFile(uint64_t xuid) {
  return fmt::format("{}/{:016X}/unlocked.txt", kAchDir, xuid);
}
bool OwnsLegacy(uint64_t xuid) {
  const std::string owner =
      Trim(launcher::ReadSmallFile(std::string(kAchDir) + "/legacy_owner.txt"));
  return owner.empty() || std::strtoull(owner.c_str(), nullptr, 16) == xuid;
}
// Who is signed into the four controller slots now; |p1| = slot 1's XUID.
void SignedIn(std::string players[4], uint64_t* p1) {
  *p1 = 0;
  auto* ks = xe::kernel::kernel_state();
  if (!ks || !ks->xam_state() || !ks->xam_state()->profile_manager()) return;
  auto* pm = ks->xam_state()->profile_manager();
  for (uint8_t slot = 0; slot < 4; ++slot) {
    if (auto* user = pm->GetProfile(slot)) {
      players[slot] = user->name();
      if (slot == 0) *p1 = user->xuid();
    }
  }
}

// The session log's name for a launcher key (as xui360/stats.cc).
std::string LogName(const std::string& key) {
  std::string base = key.substr(key.find_last_of('/') + 1);
  const std::string lower = launcher::Lower(base);
  if (lower.size() > 4 && (lower.ends_with(".iso") || lower.ends_with(".xex") ||
                           lower.ends_with(".zar"))) {  // XPS360 zar
    base.resize(base.size() - 4);
  }
  std::string name;
  for (char c : base) {
    const bool ok = std::isalnum(static_cast<unsigned char>(c)) || c == ' ' ||
                    c == '-' || c == '_' || c == '(' || c == ')' || c == ',' ||
                    c == '.' || c == '+' || c == '&';
    name += ok ? c : '_';
  }
  return name;
}

std::string Duration(int64_t seconds) {
  const int64_t m = std::max<int64_t>(0, seconds) / 60;
  if (m < 60) return TF("{} min", m);
  return TF("{} h {} min", m / 60, m % 60);
}

class GameOverlay final : public vk::Xps360GuestOutputOverlay,
                          public vk::Xps360PaintOverlay {  // XPS360 olay
 public:
  explicit GameOverlay(const Host& host) : host_(host) {}

  void StartThread() {
    // XPS360 olay / crt: our paint hook (the layer, the CRT filter); it does
    // nothing while neither is on.
    vk::xps360_paint_overlay.store(this, std::memory_order_release);
    std::thread([this] { Loop(); }).detach();
    if (cvars::ps5_achievement_toast && cvars::ps5_achievement_toast_test > 0) {
      std::thread([this] {
        __real_pthread_set_name_np(pthread_self(), "XPS360 toast test");
        sleep(unsigned(cvars::ps5_achievement_toast_test));
        TestToast();
      }).detach();
    }
  }

  void RequestOpen() {
    open_req_us_.store(SteadyUs());  // XPS360 gkb (timing)
    open_request_.store(true);
    Wake();
  }
  bool active() const { return active_.load(std::memory_order_relaxed); }
  // ui5: the Guide itself is up (open or closing; a toast alone is not).
  bool guide_shown() const { return shown_.load(std::memory_order_relaxed); }

  // XPS360 gkb: a game's keyboard (XAM's thread). False = no keyboard can
  // show (renderer failed, one already waiting): XAM answers the old way.
  struct KbRequest {
    std::string title, desc, text;
    int max_chars = 0;
    uint32_t flags = 0;
    std::function<void(int, const std::string&)> answer;
  };
  bool RequestKeyboard(KbRequest req) {
    if (broken_.load()) return false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (kb_pending_.load() || kb_req_.answer) return false;
      kb_req_ = std::move(req);
      kb_pending_.store(true);
    }
    Wake();
    return true;
  }

  // XPS360 uifix1: this process plays the boot intro (bootanim.xex): it fades
  // in from black on its first frame and out to black before the restart.
  void StartIntro() {
    intro_.store(1);
    Wake();
  }
  // Fades to black over |seconds| (UI time) and returns once a black frame
  // is out (real-time cap, so a stuck presenter never holds the restart).
  void IntroFadeOut(double seconds) {
    if (intro_.load() == 0) return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!ready_) return;  // no renderer: the old cut
      AdvanceLocked();
      intro_out_t0_ = now_;
      intro_out_s_ = std::max(0.05, seconds);
      intro_black_.store(false);
      intro_.store(2);
    }
    Wake();
    const auto t0 = Clock::now();
    const double cap = seconds / std::clamp(cvars::ps5_ui_slowmo, 0.05, 1.0) + 1.0;
    while (!intro_black_.load() &&
           std::chrono::duration<double>(Clock::now() - t0).count() < cap) {
      std::this_thread::sleep_for(std::chrono::milliseconds(8));
    }
    // The black frame reaches the screen (a frame or two after its record).
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    XELOGI("XPS360 intro: faded to black in {} ms{}",
           std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count(),
           intro_black_.load() ? "" : " (no black frame seen - cap)");
  }

  std::string GameTitle() const { return host_.title ? host_.title() : std::string(); }

  // A test unlock (toast.test / ps5_achievement_toast_test): nothing is
  // written to the profile or the unlock lists. XPS360 trophy: |spec| = the
  // file's text - a gamerscore ("50" = gold) or "plat" (the platinum).
  void TestToast(const std::string& spec = std::string()) {
    const uint32_t tid = host_.title_id ? host_.title_id() : 0;
    const bool plat = spec.rfind("plat", 0) == 0;
    const uint32_t g = spec.empty() || plat ? 30 : uint32_t(std::strtoul(spec.c_str(), nullptr, 10));
    // XPS360 tnl: one of the game's own achievement pictures (the title
    // pass's SPA copy) when there is one, to show the real toast's look.
    std::string pic;
    for (int id = 1; id <= 128 && pic.empty(); ++id) {
      pic = launcher::ReadSmallFile(
          fmt::format("/data/xps360/launcher/ach/{:08X}/{}.png", tid, id));
    }
    if (cvars::ps5_achievement_style == 1) {
      const std::string name =
          TF("Test trophy ({})", i18n::T(trophy::TierName(trophy::TierFor(g))));
      SendTrophy(tid, 0, g, name, GameTitle(), plat, true,
                 [this, tid, g, name] { QueueToast(tid, g, name, nullptr, 0, true); },
                 reinterpret_cast<const uint8_t*>(pic.data()), pic.size());
      return;
    }
    QueueToast(tid, g, "Test achievement",
               pic.empty() ? nullptr : reinterpret_cast<const uint8_t*>(pic.data()),
               pic.size(), true);
  }

  void QueueToast(uint32_t tid, uint32_t score, const std::string& name,
                  const uint8_t* icon, size_t icon_size, bool test) {
    Toast t;
    t.title_id = tid;
    t.score = score;
    t.name = name;
    t.test = test;
    if (icon && icon_size) {
      int w = 0, h = 0, n = 0;
      if (uint8_t* px = stbi_load_from_memory(icon, int(icon_size), &w, &h, &n, 4)) {
        t.icon_rgba.assign(px, px + size_t(w) * h * 4);
        t.icon_w = w;
        t.icon_h = h;
        stbi_image_free(px);
      }
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      toasts_.push_back(std::move(t));
    }
    XELOGI("XPS360 toast: queued \"{}\" {}G{}", name, score, test ? " (test)" : "");
    Wake();
  }

  // ------------------------------------------------ presenter hook
  bool Xps360Record(VkImage image, VkImageView view, uint64_t version,
                    uint32_t width, uint32_t height, bool fresh_frame) override {
    const auto c0 = Clock::now();
    std::lock_guard<std::mutex> lock(mutex_);
    if (!ready_ || !renderer_) return false;
    AdvanceLocked();
    list_.Clear();
    // XPS360 gkb: the keyboard frosts the game like the Guide.
    const bool guide = phase_ != Phase::kClosed || kb_phase_ != KbPhase::kClosed;
    if (phase_ == Phase::kOpen && !first_frame_logged_) {
      // XPS360 gkb: Guide open timing (touchpad let go -> its first frame).
      first_frame_logged_ = true;
      const int64_t rel = g_guide_release_us.exchange(0);
      if (rel) {
        XELOGI("XPS360 guide: first Guide frame {:.1f} ms after the touchpad was "
               "let go (details {:.1f} ms, open request -> open {:.1f} ms, {} frame)",
               (SteadyUs() - rel) / 1000.0, g_guide_gather_us.load() / 1000.0,
               open_lag_us_ / 1000.0, fresh_frame ? "game" : "repaint");
      }
    }
    // XPS360 xbla: while the overlay drives its own 60 Hz, every game frame
    // is kept whole and the overlay's repaints draw it underneath, so a
    // repaint looks just like the game's frame at that moment (the image a
    // repaint reuses holds an older frame + an older overlay).
    const bool copy = driving_ && (fresh_frame || !have_frame_);
    const bool under = !fresh_frame && driving_ && have_frame_ &&
                       renderer_->frame() != kAnyTexture;
    // XPS360 olay: a picture that is not 16:9 gets the overlay in its own
    // 16:9 layer (the picture's height, its width made 16:9).
    Layer* layer = nullptr;
    const bool odd = cvars::ps5_overlay_layer &&
                     uint64_t(width) * 9 != uint64_t(height) * 16;
    if (odd) layer = LayerFor(image, (height * 16 / 9 + 1) & ~1u, height);
    if (!layer) InvalidateLayer(image);  // drawn in the picture (or nothing)
    const uint32_t draw_w = layer ? layer->width : width;
    const uint32_t draw_h = layer ? layer->height : height;
    Draw(list_, draw_w, draw_h, fresh_frame || under, under);
    if (list_.vertices.empty()) {
      InvalidateLayer(image);
      return false;
    }
    // XPS360 gkb: a repaint takes the backdrop too while it has none yet (a
    // game loading when the Guide / keyboard opened showed black, not its
    // frosted frame, until its next frame).
    Renderer::LayerTarget target = {};
    if (layer) {
      target = {layer->image, layer->view, layer->version, layer->width,
                layer->height};
    }
    const bool ok = renderer_->Record(
        image, view, version, width, height, list_,
        guide && (fresh_frame || !backdrop_taken_), copy,
        layer ? &target : nullptr);
    if (layer) {
      std::lock_guard<std::mutex> lock(layers_mutex_);
      layer->valid = ok;
      if (ok) last_layer_ = layer;
    }
    backdrop_taken_ = guide;  // a new open takes it again
    if (ok && copy) have_frame_ = true;  // XPS360 xbla
    const double ms =
        std::chrono::duration<double, std::milli>(Clock::now() - c0).count();
    {  // XPS360 xbla: overlay picture timing (gaps between pictures)
      if (burst_.kind && last_record_.time_since_epoch().count()) {
        burst_.max_gap_ms = std::max(
            burst_.max_gap_ms,
            std::chrono::duration<double, std::milli>(c0 - last_record_).count());
      }
      last_record_ = c0;
      ++total_frames_;
      if (!fresh_frame) ++total_repaints_;
    }
    ++stat_frames_;
    stat_cpu_sum_ += ms;
    stat_cpu_max_ = std::max(stat_cpu_max_, ms);
    stat_gpu_max_ = std::max(stat_gpu_max_, double(renderer_->gpu_ms()));
    stat_gpu_sum_ += renderer_->gpu_ms();
    if (!fresh_frame) ++stat_repaints_;
    return ok;
  }
  void Xps360Submit() override {
    // Record of the next frame waits for this one (the presenter awaits the
    // handed fence first), so no lock is needed here.
    renderer_->Submit();
  }

  // ------------------------------------------------ XPS360 olay: the paint
  // The paint thread (presenter), outside its swapchain pass: our in-pass
  // renderer's uploads (its text atlas once).
  void Xps360OverlayPrepare(VkCommandBuffer, uint64_t) override {
    if (paint_failed_) return;
    // Only when something will be drawn (the CRT filter or a layer).
    if (!paint_r_ && !::xps360::pq::Crt()) {
      std::lock_guard<std::mutex> lock(layers_mutex_);
      bool any = false;
      for (auto& l : layer_store_) any |= l->valid;
      if (!any) return;
    }
    if (!paint_r_) {
      auto r = std::make_unique<Renderer>(host_.device, false);
      if (!r->Initialize()) {
        XELOGE("XPS360 olay: paint renderer could not start - no overlay layer");
        paint_failed_ = true;
        return;
      }
      paint_r_ = std::move(r);
    }
    paint_r_->UploadNow();
  }
  // Inside the swapchain pass after the picture: the layer of the guest
  // image being painted (a generated paint: the newest real one) over the
  // picture's rectangle on the TV.
  void Xps360OverlayDraw(VkCommandBuffer cmd, VkRenderPass pass, uint32_t sw,
                         uint32_t sh, uint64_t submission, VkImage guest_image,
                         int32_t x, int32_t y, uint32_t w, uint32_t h,
                         bool generated, uint32_t guest_height) override {
    if (!paint_r_ || !w || !h) return;
    // XPS360 crt: under the overlay; not while the Guide / keyboard / a toast
    // is up (in a 16:9 game they are in the picture).
    const int crt = ::xps360::pq::Crt();
    if (crt && !active_.load(std::memory_order_relaxed) && guest_height) {
      uint32_t lines = guest_height;
      if (lines > 800) lines = uint32_t(std::lround(lines / std::round(lines / 720.0)));
      // XPS360 crt2: a whole number of TV pixels a line, so every scanline
      // is the same (3.38 px - Halo 3's 640 lines on 4K - drifted into a
      // wavy pattern); at least 2.
      float period = std::max(2.0f, std::round(float(h) / float(lines)));
      crt_list_.Clear();
      Vertex* q = crt_list_.AddQuad(kAnyTexture);
      const float x0 = float(x), y0 = float(y), x1 = float(x + int32_t(w)),
                  y1 = float(y + int32_t(h));
      const float px[6] = {x0, x1, x1, x0, x1, x0};
      const float py[6] = {y0, y0, y1, y0, y1, y1};
      const float pu[6] = {0, 1, 1, 0, 1, 0};
      const float pv[6] = {0, 0, 1, 0, 1, 1};
      for (int i = 0; i < 6; ++i) {
        Vertex& v = q[i];
        v = {};
        v.x = px[i];
        v.y = py[i];
        v.u = pu[i];
        v.v = pv[i];
        v.rgba = 0xFFFFFFFFu;
        v.kind = kCrt;
        v.p[0] = period;
        v.p[1] = crt == 2 ? 0.45f : 0.25f;  // scanline darkness
        v.p[2] = crt == 2 ? 0.35f : 0.18f;  // corners
        v.p[3] = y0;
      }
      if (paint_r_->DrawInPass(cmd, pass, sw, sh, crt_list_, submission * 2 + 1) &&
          !crt_logged_) {
        crt_logged_ = true;
        XELOGI("XPS360 crt: CRT filter {} - {} lines, {:.2f} TV px a line, over "
               "{},{} {}x{}", crt == 2 ? "strong" : "light", lines, period, x, y, w, h);
      }
    }
    VkImageView view = VK_NULL_HANDLE;
    uint32_t lw = 0, lh = 0;
    {
      std::lock_guard<std::mutex> lock(layers_mutex_);
      const Layer* use = nullptr;
      for (const auto& l : layer_store_) {
        if (l->game == guest_image && l->valid) use = l.get();
      }
      if (!use && generated && last_layer_ && last_layer_->valid) use = last_layer_;
      if (!use) return;
      view = use->view;
      lw = use->width;
      lh = use->height;
    }
    TextureId tex = kAnyTexture;
    for (const auto& [v, id] : paint_tex_) {
      if (v == view) tex = id;
    }
    if (tex == kAnyTexture) {
      tex = paint_r_->AddExternalTexture(view, int(lw), int(lh));
      if (tex == kAnyTexture) return;
      paint_tex_.push_back({view, tex});
    }
    paint_list_.Clear();
    Vertex* q = paint_list_.AddQuad(tex);
    const float x0 = float(x), y0 = float(y), x1 = float(x + int32_t(w)),
                y1 = float(y + int32_t(h));
    const float px[6] = {x0, x1, x1, x0, x1, x0};
    const float py[6] = {y0, y0, y1, y0, y1, y1};
    const float pu[6] = {0, 1, 1, 0, 1, 0};
    const float pv[6] = {0, 0, 1, 0, 1, 1};
    for (int i = 0; i < 6; ++i) {
      Vertex& v = q[i];
      v = {};
      v.x = px[i];
      v.y = py[i];
      v.u = pu[i];
      v.v = pv[i];
      v.rgba = 0xFFFFFFFFu;
      v.kind = kPremul;
    }
    // Ring slots: the layer even, the CRT odd (one paint uses both).
    if (paint_r_->DrawInPass(cmd, pass, sw, sh, paint_list_, submission * 2)) {
      ++layer_paints_;
      if (!layer_logged_) {
        layer_logged_ = true;
        XELOGI("XPS360 olay: overlay layer {}x{} drawn over the picture at "
               "{},{} {}x{} on the {}x{} TV", lw, lh, x, y, w, h, sw, sh);
      }
    }
  }

 private:
  // ui5: the pause runs on its own thread (the guest CPUs park at their next
  // safe point, the audio pump stops), so the Guide keeps animating.
  void WantPaused(bool on) {
    {
      std::lock_guard<std::mutex> lock(pause_mutex_);
      pause_want_ = on;
      if (!pause_thread_) {
        pause_thread_ = true;
        std::thread([this] { PauseLoop(); }).detach();
      }
    }
    pause_cv_.notify_one();
  }
  void PauseLoop() {
    __real_pthread_set_name_np(pthread_self(), "XPS360 Guide pause");
    std::unique_lock<std::mutex> lock(pause_mutex_);
    for (;;) {
      pause_cv_.wait(lock, [this] { return pause_want_ != pause_is_; });
      const bool on = pause_want_;
      lock.unlock();
      if (on && host_.pause) {
        host_.pause();
      } else if (!on && host_.resume) {
        host_.resume();
      }
      lock.lock();
      pause_is_ = on;
    }
  }

  void Wake() {
    std::lock_guard<std::mutex> lock(wake_mutex_);
    wake_ = true;
    wake_cv_.notify_one();
  }

  // UI time: real time x ps5_ui_slowmo (bursts look at the curves).
  void AdvanceLocked() {
    const auto t = Clock::now();
    if (last_real_.time_since_epoch().count()) {
      const double dt = std::chrono::duration<double>(t - last_real_).count();
      now_ += std::clamp(dt, 0.0, 0.25) * std::clamp(cvars::ps5_ui_slowmo, 0.05, 1.0);
    }
    last_real_ = t;
  }

  bool EnsureReady() {
    if (ready_) return true;
    if (init_failed_) return false;
    const auto t0 = Clock::now();
    auto r = std::make_unique<Renderer>(host_.device, true);
    if (!r->Initialize()) {
      XELOGE("XPS360 guide: renderer could not start - overlay off");
      init_failed_ = true;
      broken_.store(true);  // XPS360 gkb: no keyboard either
      return false;
    }
    sound::Start(true);
    auto load = [&](const char* rel) -> TextureId {
      const std::string data = launcher::ReadSmallFile(std::string(kDash) + "/" + rel);
      if (data.empty()) return kAnyTexture;
      int w = 0, h = 0, n = 0;
      uint8_t* px = stbi_load_from_memory(
          reinterpret_cast<const uint8_t*>(data.data()), int(data.size()), &w, &h, &n, 4);
      if (!px) return kAnyTexture;
      const TextureId id = r->CreateTexture(w, h, px);
      stbi_image_free(px);
      return id;
    };
    const TextureId trophy = load("images/Achievement.png");
    {
      std::lock_guard<std::mutex> lock(mutex_);
      renderer_ = std::move(r);
      trophy_ = trophy;
      ready_ = true;
    }
    XELOGI("XPS360 guide: overlay ready in {} ms (trophy {})",
           std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0)
               .count(),
           trophy != kAnyTexture ? "from dash/images" : "drawn");
    return true;
  }

  void SetActive(bool on) {
    if (active_.load() == on) return;
    active_.store(on);
    vk::xps360_guest_output_overlay.store(on ? this : nullptr,
                                          std::memory_order_release);
    // XPS360 olay: the paint draws our layer only while we are on; an old
    // layer is never shown again after we turned off.
    if (!on) {
      std::lock_guard<std::mutex> lock(layers_mutex_);
      for (auto& l : layer_store_) l->valid = false;
    }
    // XPS360 crt: the paint hook stays (StartThread): CRT with the Guide off.
  }

  // ------------------------------------------------ the overlay thread
  void Loop() {
    __real_pthread_set_name_np(pthread_self(), "XPS360 Guide");
    uint16_t prev_buttons = 0xFFFF;  // the press that opened it is ignored
    int repeat_dir = 0;
    Clock::time_point repeat_at{};
    uint64_t last_refreshes = 0;
    auto last_refresh_change = Clock::now();
    auto stat_start = Clock::now();
    bool paused = false;
    double pad_read_max_ms = 0;  // XPS360 gkb: while the Guide is up
    // XPS360 gkb: the renderer at game start, not at the first Guide open.
    if (cvars::ps5_guide_overlay || cvars::ps5_game_keyboard) EnsureReady();
    for (;;) {
      if (!active() && !open_request_.load() && !intro_.load() &&  // uifix1
          !kb_pending_.load()) {                                   // gkb
        bool toast_waiting;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          toast_waiting = !toasts_.empty();
        }
        if (!toast_waiting) {
          std::unique_lock<std::mutex> lock(wake_mutex_);
          wake_cv_.wait(lock, [this] { return wake_; });
          wake_ = false;
          continue;
        }
      }
      if (!EnsureReady()) {
        open_request_.store(false);
        intro_.store(0);  // XPS360 uifix1: no fades without a renderer
        std::function<void(int, const std::string&)> kb_answer;  // XPS360 gkb
        {
          std::lock_guard<std::mutex> lock(mutex_);
          toasts_.clear();
          if (kb_pending_.exchange(false)) kb_answer = std::move(kb_req_.answer);
          kb_req_.answer = nullptr;
        }
        if (kb_answer) kb_answer(-1, std::string());
        continue;
      }
      const auto tick = Clock::now();
      bool quit = false, do_pause = false, do_resume = false;
      std::vector<sound::Cue> cues;
      std::function<void()> kb_answer;  // XPS360 gkb: called outside mutex_
      uint16_t raw = 0;
      int16_t lx = 0, ly = 0;
      XPS360ReadPadForUI(&raw, &lx, &ly);
      const uint8_t rt = xps360_ui_right_trigger.load(std::memory_order_relaxed);
      if (shown_.load(std::memory_order_relaxed)) {  // XPS360 gkb: timing
        pad_read_max_ms = std::max(
            pad_read_max_ms,
            std::chrono::duration<double, std::milli>(Clock::now() - tick).count());
      }
      if (ly > 20000) raw |= kUp;
      if (ly < -20000) raw |= kDown;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        AdvanceLocked();
        // XPS360 gkb: a game's keyboard, once the Guide has gone.
        if (kb_pending_.load() && phase_ == Phase::kClosed &&
            kb_phase_ == KbPhase::kClosed) {
          kb_pending_.store(false);
          KbOpen(cues);
        }
        if (kb_phase_ == KbPhase::kOpen) {
          KbInput(raw, lx, ly, rt, tick, cues, kb_answer);
        }
        // XPS360 lang: right to left (Arabic) the Guide is mirrored, so Left /
        // Right and LB / RB swap too (after the keyboard, which keeps its own).
        if (i18n::Rtl()) {
          const uint16_t pairs[2][2] = {{kLeft, kRight}, {kLB, kRB}};
          for (const auto& p : pairs) {
            const bool a = raw & p[0], b = raw & p[1];
            raw = uint16_t((raw & ~(p[0] | p[1])) | (a ? p[1] : 0) | (b ? p[0] : 0));
          }
          lx = int16_t(-std::max<int>(lx, -32767));
        }
        if (kb_phase_ == KbPhase::kClosing && now_ - kb_t0_ >= kKbCloseS) {
          kb_phase_ = KbPhase::kClosed;
          XELOGI("XPS360 gkb: keyboard closed");
        }
        // Open.
        if (open_request_.exchange(false) && phase_ == Phase::kClosed &&
            kb_phase_ == KbPhase::kClosed && !kb_pending_.load() &&  // gkb
            cvars::ps5_guide_overlay) {
          phase_ = Phase::kOpen;
          shown_.store(true);
          t_open_ = now_;
          first_frame_logged_ = false;  // XPS360 gkb: timing
          backdrop_taken_ = false;      // XPS360 gkb: a fresh backdrop
          pad_read_max_ms = 0;
          open_lag_us_ = SteadyUs() - open_req_us_.load();
          view_ = View::kHome;
          tab_ = 1;
          row_ = 0;
          prev_buttons = 0xFFFF;
          xps360_guide_input.store(2);
          cues.push_back(sound::Cue::kGuideOpen);
          XELOGI("XPS360 guide: open ({})", host_.title ? host_.title() : "");
          BurstStart(kBurstOpen);  // XPS360 xbla
        }
        // Input while open (not while closing).
        if (phase_ == Phase::kOpen) {
          if (prev_buttons == 0xFFFF) {
            prev_buttons = raw;  // whatever is held now opened it
          }
          const uint16_t pressed = raw & ~prev_buttons;
          prev_buttons = raw;
          int dir = (raw & kUp) ? -1 : (raw & kDown) ? 1 : 0;
          bool step = false;
          if (dir && (pressed & (kUp | kDown) || dir != repeat_dir)) {
            step = true;
            repeat_at = tick + std::chrono::milliseconds(380);
          } else if (dir && tick >= repeat_at) {
            step = true;
            repeat_at = tick + std::chrono::milliseconds(110);
          }
          repeat_dir = dir;
          if (step) {
            const int rows = Rows();
            if (rows > 0) {
              const int r = std::clamp(row_ + dir, 0, rows - 1);
              if (r != row_) {
                row_ = r;
                cues.push_back(sound::Cue::kGuideFocus);
              }
            }
          }
          // XPS360 gset: in a settings page Left / Right (and the stick)
          // change the focused row, repeating while held; LB / RB still
          // switch tabs.
          const bool in_page = view_ == View::kSettingsPage;
          const int hdir = (raw & kLeft) || lx < -20000   ? -1
                           : (raw & kRight) || lx > 20000 ? 1
                                                          : 0;
          if (in_page) {
            bool hstep = false;
            if (hdir && hdir != hrepeat_dir_) {
              hstep = true;
              hrepeat_at_ = tick + std::chrono::milliseconds(380);
            } else if (hdir && tick >= hrepeat_at_) {
              hstep = true;
              hrepeat_at_ = tick + std::chrono::milliseconds(90);
            }
            hrepeat_dir_ = hdir;
            if (hstep) ChangeRow(hdir, cues);
            if (pressed & kLB) SwitchTab(-1, cues);
            if (pressed & kRB) SwitchTab(1, cues);
          } else {
            hrepeat_dir_ = hdir;
            if (pressed & (kLB | kLeft)) SwitchTab(-1, cues);
            if (pressed & (kRB | kRight)) SwitchTab(1, cues);
          }
          if (pressed & kBack) {
            BeginClose(cues);  // ui5: the touchpad click again
          } else if ((pressed & kB) && view_ == View::kSettingsPage &&
                     cat_ == kCatTrainers) {
            // XPS360 tg: Trainers goes back to Game, on its Trainers row.
            cat_ = kCatGame;
            BuildPage(cat_);
            row_ = 0;
            for (size_t i = 0; i < page_.size(); ++i) {
              if (page_[i].label == "Trainers") row_ = int(i);
            }
            scroll_ = 0;
            status_.clear();
            SetViewAnim(-1);
            cues.push_back(sound::Cue::kGuideBack);
          } else if ((pressed & kB) && view_ == View::kSettingsPage) {
            // XPS360 gset: back to the category list, on this category.
            view_ = View::kSettings;
            row_ = cat_;
            SetViewAnim(-1);
            cues.push_back(sound::Cue::kGuideBack);
          } else if ((pressed & kB) && view_ == View::kConfirmRestart) {
            view_ = View::kSettingsPage;
            row_ = 0;
            SetViewAnim(-1);
            cues.push_back(sound::Cue::kGuideBack);
          } else if (pressed & kB) {
            if (view_ == View::kHome) {
              BeginClose(cues);
            } else {
              // XPS360 gset: the category list goes back to Settings' Home
              // row it came from.
              row_ = view_ == View::kSettings ? 4 : 0;
              view_ = View::kHome;
              tab_ = 1;
              SetViewAnim(-1);
              cues.push_back(sound::Cue::kGuideBack);
            }
          } else if (pressed & kA) {
            Select(cues, quit);
          }
          if (paused_wanted_ && !paused && now_ - t_open_ >= kOpenS) {
            do_pause = true;
          }
        }
        if (phase_ == Phase::kClosing) {
          if (paused) do_resume = true;
          if (now_ - t_close_ >= kCloseS) {
            phase_ = Phase::kClosed;
            shown_.store(false);
            XELOGI("XPS360 guide: closed (pad read max {:.2f} ms while open)",
                   pad_read_max_ms);  // XPS360 gkb
          }
        }
        // Input back to the game once everything is let go.
        if (phase_ == Phase::kClosed && kb_phase_ == KbPhase::kClosed &&  // gkb
            xps360_guide_input.load() == 2 && !(raw & ~uint16_t(0x0C00))) {
          xps360_guide_input.store(cvars::ps5_guide_overlay ? 1 : 0);
          SendBackIfAsked();
        }
        // Toasts: start the next one, drop finished ones.
        if (!toasts_.empty()) {
          Toast& t = toasts_.front();
          if (t.t0 < 0) {
            if (!t.icon_rgba.empty()) {
              t.icon = renderer_->CreateTexture(t.icon_w, t.icon_h, t.icon_rgba.data());
              std::vector<uint8_t>().swap(t.icon_rgba);
            }
            t.t0 = now_;
            cues.push_back(sound::Cue::kToast);
            if (!burst_.kind) BurstStart(kBurstToast);  // XPS360 xbla
          } else if (now_ - t.t0 >= kHold + kRollBack + kOrbOut) {
            if (t.icon != kAnyTexture) renderer_->DestroyTexture(t.icon);
            toasts_.pop_front();
          }
        }
        BurstTickLocked();  // XPS360 xbla
        const bool visible = phase_ != Phase::kClosed || !toasts_.empty() ||
                             intro_.load() != 0 ||  // XPS360 uifix1
                             kb_phase_ != KbPhase::kClosed;  // gkb
        if (visible) SetActive(true);
      }
      if (kb_answer) kb_answer();  // XPS360 gkb: XAM's thread goes on
      for (sound::Cue c : cues) sound::Play(c);
      if (do_pause) {
        WantPaused(true);
        paused = true;
      }
      if (do_resume) {
        WantPaused(false);
        paused = false;
      }
      if (quit) {
        XELOGI("XPS360 guide: Quit to Dashboard");
        if (paused) WantPaused(false);
        launcher::RestartToLauncher();
      }
      bool restart = false;  // XPS360 gset: Restart game
      {
        std::lock_guard<std::mutex> lock(mutex_);
        restart = std::exchange(restart_, false);
      }
      if (restart) {
        if (paused) WantPaused(false);
        RestartGame();
      }
      bool still, guide_shown, drive, have_frame;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        // XPS360 gkb: the keyboard's frosted backdrop covers a still frame too.
        guide_shown = phase_ != Phase::kClosed || kb_phase_ != KbPhase::kClosed;
        still = guide_shown || !toasts_.empty() || intro_.load() != 0 ||  // uifix1
                kb_pending_.load();                                       // gkb
        // XPS360 xbla: the Guide, the keyboard or a toast on screen: the
        // overlay makes its own picture every vblank the game sends none
        // (a 30 fps game, the Guide's pause, loading) - the animation runs at
        // the display's 60 Hz on real time. Not the boot intro's fades.
        drive = cvars::ps5_overlay_60hz && intro_.load() == 0 &&
                (guide_shown || (!toasts_.empty() && toasts_.front().t0 >= 0));
        if (drive != driving_) {
          driving_ = drive;
          have_frame_ = false;  // the next game frame (or this image) first
          xe::xps360_vclock::governor::overlay_drive.store(drive ? 1 : 0);
          XELOGI("XPS360 overlay60: {} ({} Hz display)",
                 drive ? "own 60 Hz repaints on" : "own repaints off",
                 xe::xps360_vclock::display_period_ticks.load() ?
                     double(xe::xps360_vclock::TickFrequency()) /
                         double(xe::xps360_vclock::display_period_ticks.load()) :
                     0.0);
        }
        have_frame = have_frame_;
      }
      // XPS360 uifix1: the intro's fade-out also darkens a still picture.
      const bool repaint_ok = guide_shown || intro_.load() == 2;
      // The game sends no frames (paused / loading): repaint ourselves - only
      // with the Guide up, whose opaque backdrop covers the stale image (a
      // toast alone just waits for the game's next frame).
      // XPS360 xbla: driving: a repaint each vblank interval the game sent no
      // frame in (the loop wakes once per interval), once a game frame is
      // kept to draw under it (before that: the old rule).
      const uint64_t refreshes = host_.presenter->Xps360RefreshCount();
      const bool game_frame = refreshes != last_refreshes;
      if (game_frame) {
        last_refreshes = refreshes;
        last_refresh_change = Clock::now();
      }
      const bool stalled =
          !game_frame && repaint_ok &&
          Clock::now() - last_refresh_change > std::chrono::milliseconds(100);
      if (drive ? (!game_frame && (have_frame || stalled)) : stalled) {
        vk::xps360_overlay_repaint = true;
        host_.presenter->Xps360RepaintGuestOutput(
            [](xe::ui::Presenter::GuestOutputRefreshContext& context) {
              return static_cast<vk::VulkanPresenter::VulkanGuestOutputRefreshContext&>(
                         context)
                  .image_ever_written_previously();
            });
        vk::xps360_overlay_repaint = false;
      }
      if (!still) {
        // One more game frame without us is enough: the pointer goes.
        SetActive(false);
        LogStats(stat_start, true);
        prev_buttons = 0xFFFF;
        // Keep the pad withheld until released (checked above next time).
        while (xps360_guide_input.load() == 2) {
          uint16_t b = 0;
          int16_t x = 0, y = 0;
          XPS360ReadPadForUI(&b, &x, &y);
          if (!(b & ~uint16_t(0x0C00))) {
            xps360_guide_input.store(cvars::ps5_guide_overlay ? 1 : 0);
            SendBackIfAsked();
            break;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(16));
        }
        continue;
      }
      LogStats(stat_start, false);
      if (drive) {
        SleepToNextVblank(tick);  // XPS360 xbla
      } else {
        std::this_thread::sleep_until(tick + std::chrono::microseconds(16683));
      }
    }
  }

  void LogStats(Clock::time_point& start, bool final_line) {
    const double s = std::chrono::duration<double>(Clock::now() - start).count();
    if (!final_line && s < 10.0) return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (stat_frames_) {
      XELOGI("XPS360 guide: {} overlay frames in {:.1f} s ({} repaints), record "
             "cpu avg {:.3f} max {:.3f} ms, gpu avg {:.3f} max {:.3f} ms, draws {}",
             stat_frames_, s, stat_repaints_, stat_cpu_sum_ / stat_frames_,
             stat_cpu_max_, stat_gpu_sum_ / stat_frames_, stat_gpu_max_,
             renderer_ ? renderer_->draws() : 0);
    }
    stat_frames_ = stat_repaints_ = 0;
    stat_cpu_sum_ = stat_cpu_max_ = stat_gpu_sum_ = stat_gpu_max_ = 0;
    start = Clock::now();
  }

  // ------------------------------------------------ XPS360 xbla: timing
  // One line per animation (Guide open / close, keyboard open / close, a
  // toast) and per 2 s while the Guide or keyboard stays up: overlay
  // pictures (own repaints), display flips and game frames per second, the
  // longest gap between two overlay pictures. Under mutex_.
  void BurstStart(BurstKind kind) {
    if (burst_.kind) BurstEnd();
    burst_.kind = kind;
    burst_.t0 = Clock::now();
    burst_.frames0 = total_frames_;
    burst_.repaints0 = total_repaints_;
    burst_.flips0 = xe::xps360_vclock::flip_total.load(std::memory_order_relaxed);
    burst_.game0 = host_.presenter->Xps360RefreshCount();
    burst_.max_gap_ms = 0;
    last_record_ = {};
  }
  void BurstEnd() {
    if (!burst_.kind) return;
    static const char* const kNames[] = {"-",        "Guide open", "Guide up",
                                         "Guide close", "keyboard open",
                                         "keyboard up", "keyboard close", "toast"};
    const double ms = std::max(
        1.0, std::chrono::duration<double, std::milli>(Clock::now() - burst_.t0).count());
    const uint64_t frames = total_frames_ - burst_.frames0;
    const uint64_t own = total_repaints_ - burst_.repaints0;
    const uint64_t flips =
        xe::xps360_vclock::flip_total.load(std::memory_order_relaxed) - burst_.flips0;
    const uint64_t game = host_.presenter->Xps360RefreshCount() - burst_.game0;
    XELOGI("XPS360 overlay60: {} {:.0f} ms: {} overlay pictures ({} own repaints) "
           "= {:.1f}/s, flips {:.1f}/s, game frames {:.1f}/s, longest gap {:.1f} "
           "ms ({}{})",
           kNames[burst_.kind], ms, frames, own, frames * 1000.0 / ms,
           flips * 1000.0 / ms, game * 1000.0 / ms, burst_.max_gap_ms,
           driving_ ? "60 Hz drive" : "old way",
           paused_wanted_ ? ", Guide pause on" : "");
    burst_.kind = kBurstNone;
  }
  void BurstTickLocked() {
    const double ms =
        std::chrono::duration<double, std::milli>(Clock::now() - burst_.t0).count();
    switch (burst_.kind) {
      case kBurstOpen:
        if (phase_ != Phase::kOpen || now_ - t_open_ >= kOpenS) {
          BurstEnd();
          if (phase_ == Phase::kOpen) BurstStart(kBurstIdle);
        }
        break;
      case kBurstIdle:
        if (phase_ != Phase::kOpen) {
          BurstEnd();
        } else if (ms >= 2000) {
          BurstStart(kBurstIdle);
        }
        break;
      case kBurstClose:
        if (phase_ == Phase::kClosed) BurstEnd();
        break;
      case kBurstKbOpen:
        if (kb_phase_ != KbPhase::kOpen || now_ - kb_t0_ >= kKbOpenS) {
          BurstEnd();
          if (kb_phase_ == KbPhase::kOpen) BurstStart(kBurstKbIdle);
        }
        break;
      case kBurstKbIdle:
        if (kb_phase_ != KbPhase::kOpen) {
          BurstEnd();
        } else if (ms >= 2000) {
          BurstStart(kBurstKbIdle);
        }
        break;
      case kBurstKbClose:
        if (kb_phase_ == KbPhase::kClosed) BurstEnd();
        break;
      case kBurstToast:
        if (toasts_.empty()) BurstEnd();
        break;
      default:
        break;
    }
  }

  // XPS360 xbla: sleeps until 30 % into the next display vblank interval
  // (vclock's measured vblanks), so each interval gets one overlay picture:
  // a repaint made then is flipped at the vblank after it. Without vblank
  // data: the old 60 Hz timer.
  static void SleepToNextVblank(Clock::time_point tick) {
    namespace vc = xe::xps360_vclock;
    const uint64_t p = vc::display_period_ticks.load(std::memory_order_relaxed);
    const uint64_t last = vc::display_vblank_tick.load(std::memory_order_relaxed);
    const uint64_t freq = vc::TickFrequency();
    const uint64_t now = vc::Ticks();
    if (!p || !last || !freq || now < last || p > freq / 20) {
      std::this_thread::sleep_until(tick + std::chrono::microseconds(16683));
      return;
    }
    uint64_t t = last + (now - last) / p * p + p * 3 / 10;
    if (t <= now + p / 10) t += p;
    std::this_thread::sleep_for(
        std::chrono::microseconds((t - now) * 1000000ull / freq));
  }

  int Rows() const {
    switch (view_) {
      case View::kHome:
        return 5;
      case View::kConfirmQuit:
      case View::kConfirmRestart:  // XPS360 gset
        return 2;
      case View::kSettings:
        return kCategories;  // XPS360 gset: the categories
      case View::kSettingsPage:
        return int(page_.size());
      default:
        return 0;
    }
  }

  void SwitchTab(int d, std::vector<sound::Cue>& cues) {
    const int t = std::clamp(tab_ + d, 0, 2);
    if (t == tab_) return;
    tab_ = t;
    view_ = t == 0 ? View::kDetails : t == 2 ? View::kSettings : View::kHome;
    row_ = 0;
    SetViewAnim(1);  // XPS360 gset
    cues.push_back(sound::Cue::kGuideFocus);
  }

  // ------------------------------------------------ XPS360 gset: settings
  // A page's content slides in (dir 1: from the right, a deeper page; -1:
  // from the left, back) over kViewS of UI time.
  static constexpr double kViewS = 0.18;
  void SetViewAnim(int dir) {
    view_t0_ = now_;
    view_dir_ = dir;
  }

  // The rows of category |cat|, with the values in force now.
  void BuildPage(int cat) {
    page_.clear();
    auto choice = [&](const char* label, const char* help,
                      std::vector<std::string> choices, int value) -> SRow& {
      SRow r;
      r.kind = SRow::kChoice;
      r.label = label;
      r.help = help;
      r.choices = std::move(choices);
      r.value = std::clamp(value, 0, int(r.choices.size()) - 1);
      page_.push_back(std::move(r));
      return page_.back();
    };
    auto slider = [&](const char* label, const char* help, int lo, int hi, int step,
                      int value, const char* unit) -> SRow& {
      SRow r;
      r.kind = SRow::kSlider;
      r.label = label;
      r.help = help;
      r.lo = lo;
      r.hi = hi;
      r.step = step;
      r.value = std::clamp(value, lo, hi);
      r.unit = unit;
      page_.push_back(std::move(r));
      return page_.back();
    };
    auto action = [&](const char* label, const char* help,
                      std::function<void()> act) -> SRow& {
      SRow r;
      r.kind = SRow::kAction;
      r.label = label;
      r.help = help;
      r.act = std::move(act);
      page_.push_back(std::move(r));
      return page_.back();
    };
    // A picture option another part of the app owns, by its cvar's name,
    // and its one-game twin (<name>_game: -1, or 0.0 for floats, = as all
    // games). The Guide changes the twin (it wins over settings.toml, as a
    // game's toml does) and Save writes the twin into the game's toml.
    struct Pq {
      ::cvar::IConfigVar* base = nullptr;
      ::cvar::IConfigVar* game = nullptr;
      std::string save_key;
      double Now() const {
        if (game) {
          const double g = CvarNumber(game);
          if (CvarIsFloat(game) ? g > 0.0 : g >= 0.0) return g;
        }
        return CvarNumber(base);
      }
      ::cvar::IConfigVar* target() const { return game ? game : base; }
    };
    auto find_pq = [](const char* name) {
      Pq q;
      q.base = FindCvar(name);
      if (q.base) {
        q.game = FindCvar((std::string(name) + "_game").c_str());
        q.save_key = q.game ? std::string(name) + "_game" : std::string(name);
      }
      return q;
    };
    auto toml_number = [](::cvar::IConfigVar* cv, double v) {
      return CvarIsFloat(cv) ? fmt::format("{:.2f}", v)
                             : std::to_string(int64_t(std::llround(v)));
    };
    // Choice values = |values| (the index when empty).
    auto pq_choice = [&](const char* name, const char* label, const char* help,
                         std::vector<std::string> choices, std::vector<double> values) {
      const Pq q = find_pq(name);
      double now = q.base ? q.Now() : 0.0;
      PqNow(name, &now);  // XPS360 pq: what the game shows now
      int index = 0;
      for (size_t i = 0; i < choices.size(); ++i) {
        const double v = values.empty() ? double(i) : values[i];
        if (std::fabs(v - now) < 1e-6) index = int(i);
      }
      SRow& r = choice(label, help, std::move(choices), index);
      r.enabled = q.base != nullptr;
      if (!q.base) {
        r.help = TF("{} (Comes with the picture update.)", i18n::T(help));
        return;
      }
      ::cvar::IConfigVar* t = q.target();
      r.set = [t, name, values](int i) {
        const double pq_v = values.empty() ? double(i) : values[size_t(i)];
        if (!PqSetLive(name, pq_v)) SetCvarNumber(t, pq_v);  // XPS360 pq live
        PictureChanged(name);
      };
      r.key = q.save_key;
      r.toml = toml_number(t, values.empty() ? double(index) : values[size_t(index)]);
    };
    // A slider in % of |unit_value| (float cvars: 1.0 = 100 %; whole-number
    // ones hold the % itself).
    auto pq_slider = [&](const char* name, const char* label, const char* help, int lo,
                         int hi, int step, int def) {
      const Pq q = find_pq(name);
      const bool f = q.base && CvarIsFloat(q.base);
      double pq_now = q.base ? q.Now() : 0.0;
      PqNow(name, &pq_now);  // XPS360 pq: what the game shows now
      const int now = q.base ? int(std::lround(pq_now * (f ? 100.0 : 1.0))) : def;
      SRow& r = slider(label, help, lo, hi, step, now, " %");
      r.enabled = q.base != nullptr;
      if (!q.base) {
        r.help = TF("{} (Comes with the picture update.)", i18n::T(help));
        return;
      }
      ::cvar::IConfigVar* t = q.target();
      r.set = [t, name, f](int v) {
        const double pq_v = f ? v / 100.0 : double(v);
        if (!PqSetLive(name, pq_v)) SetCvarNumber(t, pq_v);  // XPS360 pq live (slider)
        PictureChanged(name);
      };
      r.key = q.save_key;
      r.toml = toml_number(t, f ? r.value / 100.0 : double(r.value));
    };
    switch (cat) {
      case kCatPicture: {
        pq_choice("ps5_aa", "Anti-aliasing", "Smooths jagged edges.",
                  {"Off", "CMAA2", "SMAA", "SMAA Ultra"}, {});  // XPS360 cmaa2, smu
        pq_choice("ps5_cas", "Sharpening (CAS)",
                  "AMD FidelityFX CAS: a crisper picture.", {"Off", "On"}, {});
        pq_slider("ps5_cas_strength", "Sharpening strength",
                  "How strong the sharpening is (also NVIDIA NIS's "
                  "sharpness).",
                  0, 100, 5, 50);
        pq_slider("ps5_gamma", "Brightness",
                  "Lighter or darker than the game draws it (100 % = as the "
                  "game).",
                  80, 140, 5, 100);
        {
          const int v = cvars::ps5_picture_shape >= 0
                            ? int(cvars::ps5_picture_shape)
                            : (cvars::present_letterbox ? 0 : 1);
          SRow& r = choice("Picture shape",
                           "Keep: the game's own shape. Stretch: the whole "
                           "screen. 4:3: bars at the sides.",
                           {"Keep the game's shape", "Stretch to the screen", "4:3"}, v);
          r.set = [](int i) {
            cvars::ps5_picture_shape = i;
            PictureChanged("ps5_picture_shape");
          };
          r.key = "ps5_picture_shape";
          r.toml = std::to_string(r.value);
        }
        pq_choice("ps5_upscale", "Upscaling",
                  "How the picture is scaled up to the TV. FSR 1 keeps edges "
                  "clean; Sharpening is a separate row. NVIDIA NIS sharpens "
                  "as it scales, at the Sharpening strength.",
                  {"Bilinear", "FSR 1", "NVIDIA NIS", "Snapdragon GSR"}, {});  // XPS360 sgsr
        // XPS360 crt (off by default). Debanding: the Performance page.
        pq_choice("ps5_crt", "CRT filter",
                  "Scanlines and darker corners, like an old TV.",
                  {"Off", "Light", "Strong"}, {});
        pq_choice("ps5_aniso", "Texture filtering",
                  "Sharper ground and walls at an angle. Shows when you go "
                  "back to the game (the game has to draw).",
                  {"Off", "16x"}, {0, 16});
        break;
      }
      case kCatSound: {
        SRow& r = slider("Game volume", "How loud the game is (its own sound).", 0,
                         100, 5, int(std::min<uint32_t>(cvars::volume, 100)), " %");
        r.set = [](int v) {
          cvars::volume = uint32_t(v);
          XELOGI("XPS360 gset: game volume {} % (audio out gain x{:.2f})", v,
                 v / 100.0);
        };
        r.key = "volume";
        r.toml = std::to_string(r.value);
        break;
      }
      case kCatPerformance: {
        {
          // XPS360 lsfg (was fgen, parked): Off / AMD FSR 3 / Lossless
          // Scaling; ps5_frame_gen_game 0 / 3 / 2. Lossless Scaling needs it
          // chosen when the game starts (the device's features).
          const int32_t m = vk::Xps360FrameGenMethod();
          SRow& r = choice("Frame generation",
                           "Doubles the frame rate on screen: a 30 fps game "
                           "shows 60; on a 120 Hz TV a 60 fps game shows 120. "
                           "Costs GPU time. Lossless Scaling needs your own Lossless.dll "
                           "in /data/xps360/lossless/ and starts with the game "
                           "(save it, then restart the game).",
                           {"Off", "AMD FSR 3", "Lossless Scaling"},
                           m == 2 ? 1 : m == 1 ? 2 : 0);
          r.set = [](int i) {
            cvars::ps5_frame_gen_game = i == 1 ? 3 : i == 2 ? 2 : 0;
          };
          r.key = "ps5_frame_gen_game";
          r.toml = std::to_string(r.value == 1 ? 3 : r.value == 2 ? 2 : 0);
        }
        {
          SRow& r = choice("Performance overlay",
                           "FPS: a small counter in the corner. Full: frame "
                           "times, GPU, CPUs, compiles, memory.",
                           {"Off", "FPS", "Full"}, perfhud::Mode());
          r.set = [](int i) { perfhud::SetMode(i); };
          r.key = "ps5_perf_overlay_game";
          r.toml = std::to_string(r.value);
        }
        // XPS360 dbnd (user: in Performance, it has room).
        pq_choice("ps5_deband", "Debanding",
                  "Smooths colour stripes in skies, fog and glow.", {"Off", "On"}, {});
        break;
      }
      case kCatController: {
        // XPS360 mp: which pad is which player (Left / Right: each player;
        // first the one whose pad opened the Guide), then players 2-4's
        // profiles: signed in now, kept for the next games.
        {
          static int view = -1;
          if (view < 0 || view > 3) view = ::xps360::pads::GuidePlayer();
          std::vector<std::string> who;
          int pads = 0;
          for (int s = 0; s < 4; ++s) {
            const std::string d = ::xps360::pads::Describe(s);
            pads += !d.empty() && d.find(", off") == std::string::npos;
            who.push_back(TF("Player {}: {}", s + 1,
                             d.empty() ? i18n::T(std::string("no controller")) : d));
          }
          const std::string help =
              pads == 1 ? TF("1 controller on. This Guide follows player {}'s.",
                             ::xps360::pads::GuidePlayer() + 1)
                        : TF("{} controllers on. This Guide follows player {}'s.", pads,
                             ::xps360::pads::GuidePlayer() + 1);
          SRow& r = choice("Controllers", help.c_str(), std::move(who), view);
          r.set = [](int i) { view = i; };
        }
        auto* mp_ks = xe::kernel::kernel_state();
        auto* mp_pm = mp_ks && mp_ks->xam_state() ? mp_ks->xam_state()->profile_manager()
                                                  : nullptr;
        for (int s = 1; s < 4 && mp_pm && mp_pm->GetAccounts(); ++s) {
          std::vector<std::string> names = {"Nobody"};
          std::vector<uint64_t> xuids = {0};
          int cur = 0;
          const auto* in_slot = mp_pm->GetProfile(uint8_t(s));
          for (const auto& [x, info] : *mp_pm->GetAccounts()) {
            const bool here = in_slot && in_slot->xuid() == x;
            if (!here && mp_pm->GetProfile(x)) continue;  // another player's
            const std::string tag = accounts::Gamertag(x);
            names.push_back(tag.empty() ? accounts::XuidText(x) : tag);
            xuids.push_back(x);
            if (here) cur = int(xuids.size()) - 1;
          }
          const std::string label = TF("Player {} profile", s + 1);
          SRow& r = choice(label.c_str(),
                           "Signs this player in now (Nobody: out), kept for the next "
                           "games. Settings > Profile: Automatic.",
                           std::move(names), cur);
          r.set = [s, xuids](int i) {
            const uint64_t x = xuids[size_t(std::clamp(i, 0, int(xuids.size()) - 1))];
            auto* ks = xe::kernel::kernel_state();
            auto* pm = ks && ks->xam_state() ? ks->xam_state()->profile_manager() : nullptr;
            if (!pm) return;
            if (::xps360::pads::IsTestPad(s)) {
              XELOGI("XPS360 mp: Guide: player {} = {:016X} not applied (the PC test pad)",
                     s + 1, x);
              return;
            }
            if (x) {
              pm->Login(x, uint8_t(s), true);
            } else {
              pm->Logout(uint8_t(s), true);
            }
            std::thread([s, x] { accounts::SetSlot(s, x); }).detach();
            XELOGI("XPS360 mp: Guide: player {} = {}", s + 1,
                   x ? accounts::XuidText(x) : std::string("nobody"));
          };
        }
        {
          SRow& r = slider("Rumble strength", "How strong the game's rumble is.", 0,
                           100, 10, int(cvars::ps5_hd_haptics_intensity), " %");
          r.set = [](int v) { cvars::ps5_hd_haptics_intensity = v; };
          r.key = "ps5_hd_haptics_intensity_game";
          r.toml = std::to_string(r.value);
        }
        {
          std::vector<std::string> modes;
          for (int m = 0; m < padfeel::kTriggersCount; ++m) {
            std::string name = padfeel::TriggerModeName(m);
            if (!name.empty()) name[0] = char(std::toupper(uint8_t(name[0])));
            modes.push_back(std::move(name));
          }
          const int v = cvars::ps5_adaptive_triggers_game >= 0
                            ? int(cvars::ps5_adaptive_triggers_game)
                            : int(cvars::ps5_adaptive_triggers);
          SRow& r = choice("Adaptive triggers",
                           "L2 / R2 resistance. Felt once the Guide is closed.",
                           std::move(modes), v);
          r.set = [](int i) { cvars::ps5_adaptive_triggers_game = i; };
          r.key = "ps5_adaptive_triggers_game";
          r.toml = std::to_string(r.value);
        }
        break;
      }
      default: {  // kCatGame
        action("Restart game", "Starts this game again from the beginning.",
               [this] {
                 view_ = View::kConfirmRestart;
                 row_ = 1;  // Cancel first
                 SetViewAnim(1);
               });
        action("Save all settings for this game",
               "Every page's settings, used each time this game starts.",
               [this] { SaveForGame(-1); });
        TrainersEntry(action);  // XPS360 tg
        break;
      }
      case kCatTrainers:  // XPS360 tg: Game > Trainers
        TrainerRows(choice, action);
        break;
    }
    if (cat != kCatGame) {
      action("Save for this game", "This page's settings, used each time this game "
                                   "starts. Without saving: this session only.",
             [this, cat] { SaveForGame(cat); });
    }
  }

  // XPS360 tg: Game's "Trainers" row, opening the cheat page; greyed when
  // the game has no trainer.
  template <typename ActionFn>
  void TrainersEntry(ActionFn& action) {
    namespace tr = ::xps360::trainer;
    const tr::State st = tr::LiveState();
    if (st == tr::State::kNone && !tr::HasLocalTrainer()) {
      SRow& r = action("Trainers", "No trainer for this game", nullptr);
      r.enabled = false;
      return;
    }
    std::string help = "This game's trainer and its cheats.";
    std::string wrong_label;
    if (tr::LiveWrongVersion(&wrong_label, nullptr)) {
      help = TF("{}: the trainer is for another version of this game.", wrong_label);
    } else if (st == tr::State::kRunning) {
      const size_t n = tr::LiveCheats().size();
      help = n == 1 ? TF("1 cheat of {}, on or off right now.", tr::LiveTrainerName())
                    : TF("{} cheats of {}, on or off right now.", n, tr::LiveTrainerName());
    }
    action("Trainers", help.c_str(), [this] {
      cat_ = kCatTrainers;
      BuildPage(cat_);
      row_ = 0;
      scroll_ = 0;
      status_.clear();
      SetViewAnim(1);
      XELOGI("XPS360 tg: Settings > Game > Trainers ({} rows)", page_.size());
    });
  }

  // XPS360 trainer: the game's trainer cheats (Settings > Game), switched
  // right away; Save keeps them for the next start (ps5_trainer_cheats).
  template <typename ChoiceFn, typename ActionFn>
  void TrainerRows(ChoiceFn& choice, ActionFn& action) {
    namespace tr = ::xps360::trainer;
    const tr::State st = tr::LiveState();
    std::string wrong_label, wrong_help;
    if (tr::LiveWrongVersion(&wrong_label, &wrong_help)) {
      // XPS360 trv: made for another title update: not loaded, no cheats.
      SRow& r = action(wrong_label.c_str(), wrong_help.c_str(), nullptr);
      r.enabled = false;
    } else if (st == tr::State::kRunning) {
      const std::string help = TF("A cheat of {}: on or off right now. Save keeps it for "
                                  "the next start.",
                                  tr::LiveTrainerName());
      const auto cheats = tr::LiveCheats();
      for (size_t i = 0; i < cheats.size(); ++i) {
        SRow& r = choice(cheats[i].name.c_str(), help.c_str(), {"Off", "On"},
                         cheats[i].on ? 1 : 0);
        r.set = [i](int v) { tr::SetLive(int(i), v != 0); };
        r.key = "ps5_trainer_cheats";
        r.toml = tr::TomlQuote(tr::LiveChoices());
      }
    } else if (st == tr::State::kStarting) {
      SRow& r = action("Cheats", "The trainer is starting.", nullptr);
      r.enabled = false;
    } else if (st == tr::State::kStopped || st == tr::State::kFailed) {
      const std::string why = tr::LiveStatus();
      SRow& r = action("Cheats", why.c_str(), nullptr);
      r.enabled = false;
    } else if (tr::HasLocalTrainer()) {
      action("Use trainer (restarts the game)",
             "Loads this game's trainer with it, so its cheats are listed here. "
             "The game starts again from the beginning.",
             [this] {
               const std::string file = xps360_game_settings_file;
               if (!file.empty()) {
                 options::SetSettingIn(file, "ps5_trainer", "true");
                 XELOGI("XPS360 trainer: ps5_trainer = true in {} (Guide)", file);
               }
               view_ = View::kConfirmRestart;
               row_ = 0;
               SetViewAnim(1);
             });
    }
  }

  // The current values of category |cat| (-1: all) into the game's toml.
  void SaveForGame(int cat) {
    std::vector<std::pair<std::string, std::string>> keys;
    const int keep = cat_;
    for (int c = 0; c <= kCatTrainers; ++c) {  // XPS360 tg: + Trainers
      if (cat >= 0 && c != cat) continue;
      BuildPage(c);
      for (const SRow& r : page_) {
        if (r.key.empty() || r.toml.empty() || !r.enabled) continue;
        keys.emplace_back(r.key, r.toml);
      }
    }
    BuildPage(keep);
    const std::string file = xps360_game_settings_file;
    if (file.empty() || keys.empty()) {
      status_ = "Nothing to save";
    } else {
      // XPS360 gocat: short (the file is in the log): the long game names'
      // toml names ran into the page's title.
      status_ = "Saved for this game";
      std::thread([file, keys] {
        for (const auto& [k, v] : keys) options::SetSettingIn(file, k, v);
        XELOGI("XPS360 gset: saved {} settings for this game in {}", keys.size(), file);
      }).detach();
    }
    status_t0_ = now_;
  }

  // Left / Right (dir -1 / 1) or Cross (dir 0: a choice goes round, an
  // action runs) on the focused row.
  void ChangeRow(int dir, std::vector<sound::Cue>& cues) {
    if (row_ < 0 || row_ >= int(page_.size())) return;
    SRow& r = page_[size_t(row_)];
    if (r.kind == SRow::kAction) {
      if (dir == 0 && r.act) {
        cues.push_back(sound::Cue::kSelect);
        auto act = r.act;  // may rebuild page_
        act();
      }
      return;
    }
    if (!r.enabled || !r.set) return;
    int v = r.value;
    if (r.kind == SRow::kChoice) {
      const int n = int(r.choices.size());
      v = dir == 0 ? (v + 1) % n : std::clamp(v + dir, 0, n - 1);
    } else {
      v = dir == 0 ? (v + r.step > r.hi ? r.lo : v + r.step)
                   : std::clamp(v + dir * r.step, r.lo, r.hi);
    }
    if (v == r.value) return;
    const std::string label = r.label;
    const auto set = r.set;
    set(v);
    const std::string shown =
        r.kind == SRow::kChoice ? r.choices[size_t(v)] : std::to_string(v) + r.unit;
    XELOGI("XPS360 gset: {} = {} (this session)", label, shown);
    cues.push_back(sound::Cue::kGuideFocus);
    BuildPage(cat_);
  }

  void BeginClose(std::vector<sound::Cue>& cues) {
    phase_ = Phase::kClosing;
    // From the current zoom (a close during the opening starts where it is).
    t_close_ = now_;
    cues.push_back(sound::Cue::kGuideClose);
    BurstStart(kBurstClose);  // XPS360 xbla
  }

  void Select(std::vector<sound::Cue>& cues, bool& quit) {
    if (view_ == View::kHome) {
      cues.push_back(sound::Cue::kSelect);
      switch (row_) {
        case 0:
          BeginClose(cues);
          break;
        case 1:
          // ui5: the touchpad is the Guide's, so Back comes from here (or
          // Create): held 250 ms once the pad is the game's again.
          back_asked_ = true;
          BeginClose(cues);
          break;
        case 2:
          view_ = View::kConfirmQuit;
          row_ = 1;  // Cancel first, as the 360 asks
          break;
        case 3:
          view_ = View::kDetails;
          tab_ = 0;
          break;
        default:
          view_ = View::kSettings;
          tab_ = 2;
          row_ = 0;  // XPS360 fgen
          SetViewAnim(1);  // XPS360 gset
          break;
      }
    } else if (view_ == View::kSettings) {
      // XPS360 gset: a category opens its page (frame generation moved to
      // Performance).
      cues.push_back(sound::Cue::kSelect);
      cat_ = std::clamp(row_, 0, kCategories - 1);
      BuildPage(cat_);
      view_ = View::kSettingsPage;
      row_ = 0;
      scroll_ = 0;
      status_.clear();
      SetViewAnim(1);
      XELOGI("XPS360 gset: Settings > {}", kCats[cat_].name);
    } else if (view_ == View::kSettingsPage) {
      ChangeRow(0, cues);  // XPS360 gset
    } else if (view_ == View::kConfirmRestart) {
      cues.push_back(sound::Cue::kSelect);
      if (row_ == 0) {
        restart_ = true;  // XPS360 gset: the loop restarts outside mutex_
      } else {
        view_ = View::kSettingsPage;
        row_ = 0;
        SetViewAnim(-1);
      }
    } else if (view_ == View::kConfirmQuit) {
      cues.push_back(sound::Cue::kSelect);
      if (row_ == 0) {
        quit = true;
      } else {
        view_ = View::kHome;
        row_ = 2;
      }
    }
  }

  // ------------------------------------------------ XPS360 gkb: keyboard
  void KbOpen(std::vector<sound::Cue>& cues) {
    kb_phase_ = KbPhase::kOpen;
    kb_t0_ = now_;
    backdrop_taken_ = false;  // a fresh backdrop, also from a repaint
    kb_max_ = std::clamp(kb_req_.max_chars, 1, 1000);
    kb_text_ = Utf8Clip(kb_req_.text, kb_max_);
    kb_caps_ = kb_text_.empty();  // the first letter a capital
    kb_row_ = 1;
    kb_col_ = 0;
    kb_held_ = -1;
    kb_prev_ = 0xFFFF;  // what is held now (the game's own press) is ignored
    kb_rt_ = true;
    xps360_guide_input.store(2);  // the game gets an idle pad
    cues.push_back(sound::Cue::kGuideOpen);
    XELOGI("XPS360 gkb: keyboard open: \"{}\" / \"{}\", text \"{}\", max {}, flags {:08X}",
           kb_req_.title, kb_req_.desc, kb_text_, kb_max_, kb_req_.flags);
    BurstStart(kBurstKbOpen);  // XPS360 xbla
  }

  void KbClose(bool ok, std::vector<sound::Cue>& cues, std::function<void()>& answer_out) {
    kb_phase_ = KbPhase::kClosing;
    kb_t0_ = now_;
    std::string text = kb_text_;
    while (!text.empty() && text.back() == ' ') text.pop_back();
    if (!ok) text.clear();
    XELOGI("XPS360 gkb: keyboard {} (\"{}\")", ok ? "done" : "cancelled", text);
    BurstStart(kBurstKbClose);  // XPS360 xbla
    cues.push_back(ok ? sound::Cue::kGuideClose : sound::Cue::kGuideBack);
    auto answer = std::move(kb_req_.answer);
    kb_req_.answer = nullptr;
    if (answer) {
      answer_out = [answer = std::move(answer), ok, text] { answer(ok ? 1 : 0, text); };
    }
  }

  void KbInput(uint16_t raw, int16_t lx, int16_t ly, uint8_t rt, Clock::time_point tick,
               std::vector<sound::Cue>& cues, std::function<void()>& answer_out) {
    if (kb_prev_ == 0xFFFF) {
      kb_prev_ = raw;
      kb_rt_ = rt > 100;
    }
    const uint16_t pressed = raw & ~kb_prev_;
    kb_prev_ = raw;
    const bool left = (raw & kLeft) || lx < -20000;
    const bool right = (raw & kRight) || lx > 20000;
    const bool up = (raw & kUp) || ly > 20000;
    const bool down = (raw & kDown) || ly < -20000;
    const int hdir = left == right ? 0 : (left ? -1 : 1);
    const int vdir = up == down ? 0 : (up ? -1 : 1);
    auto step = [&] {
      if (vdir) {
        kb_row_ = (kb_row_ + vdir + 5) % 5;
      } else if (hdir) {
        if (kb_row_ < 4) {
          kb_col_ = (kb_col_ + hdir + kKbCols) % kKbCols;
        } else {
          kb_col_ = KbColOfKey((KbKey(kb_col_) + hdir + 4) % 4);
        }
      }
      cues.push_back(sound::Cue::kGuideFocus);
    };
    const int combined = hdir * 4 + vdir;
    if (combined != kb_held_) {
      kb_held_ = combined;
      kb_repeat_at_ = tick + std::chrono::milliseconds(380);
      if (combined) step();
    } else if (combined && tick >= kb_repeat_at_) {
      kb_repeat_at_ = tick + std::chrono::milliseconds(90);
      step();
    }
    auto pop = [&] {  // a whole UTF-8 character
      while (!kb_text_.empty() && (uint8_t(kb_text_.back()) & 0xC0) == 0x80) {
        kb_text_.pop_back();
      }
      if (!kb_text_.empty()) kb_text_.pop_back();
    };
    auto add = [&](char c) {
      if (Utf8Chars(kb_text_) >= kb_max_) return;
      if (c == ' ' && (kb_text_.empty() || kb_text_.back() == ' ')) return;
      if (kb_caps_ && c >= 'a' && c <= 'z') {
        c = char(c - 'a' + 'A');
        if (kb_text_.empty()) kb_caps_ = false;  // a capital first, then small
      }
      kb_text_ += c;
    };
    const bool rt_down = rt > 100;
    const bool r2 = rt_down && !kb_rt_;
    kb_rt_ = rt_down;
    if (pressed & kX) {
      kb_caps_ = !kb_caps_;
      cues.push_back(sound::Cue::kGuideFocus);
    }
    if ((pressed & kStart) || r2) {
      KbClose(true, cues, answer_out);
      return;
    }
    if (pressed & kB) {
      if (kb_text_.empty()) {
        KbClose(false, cues, answer_out);
        return;
      }
      pop();
      cues.push_back(sound::Cue::kGuideBack);
    }
    if (pressed & kY) {
      add(' ');
      cues.push_back(sound::Cue::kGuideFocus);
    }
    if (pressed & kA) {
      if (kb_row_ < 4) {
        add(kKbRows[kb_row_][std::clamp(kb_col_, 0, kKbCols - 1)]);
        cues.push_back(sound::Cue::kGuideFocus);
      } else {
        switch (KbKey(kb_col_)) {
          case 0:
            add(' ');
            cues.push_back(sound::Cue::kGuideFocus);
            break;
          case 1:
            pop();
            cues.push_back(sound::Cue::kGuideBack);
            break;
          case 2:
            kb_text_.clear();
            cues.push_back(sound::Cue::kGuideBack);
            break;
          default:
            KbClose(true, cues, answer_out);
            return;
        }
      }
    }
  }

  // The dashboard's text keyboard (metro_styles.inc DrawKeyboard) over the
  // game frosted as in the Guide; the game's title / description on top.
  void DrawKeyboard(Canvas& cv, float rw, bool fresh) {
    // XPS360 lang: the keyboard keeps its own layout right to left.
    struct MirrorBack {
      Canvas& c;
      bool was;
      ~MirrorBack() { c.SetMirror(was); }
    } mirror_back{cv, cv.mirror()};
    cv.SetMirror(false);
    const float e =
        kb_phase_ == KbPhase::kOpen
            ? anim::Apply(anim::Ease::kExpoOut, float((now_ - kb_t0_) / kKbOpenS))
            : 1.0f - anim::Apply(anim::Ease::kExpoIn, float((now_ - kb_t0_) / kKbCloseS));
    // Backdrop (the Guide never shares the screen with it).
    const TextureId bd = renderer_->backdrop();
    if (bd != kAnyTexture) {
      cv.SetOpacity(fresh ? e : 1.0f);
      cv.Blurred(bd, 0, 0, rw, 720, renderer_->backdrop_width(),
                 renderer_->backdrop_height());
    } else if (!fresh) {
      cv.SetOpacity(1.0f);
      cv.Rect(0, 0, rw, 720, Color::Hex(0x000000));
    }
    cv.SetOpacity(1.0f);
    cv.Rect(0, 0, rw, 720, Color::Hex(0x0A0A0A, kKbDim * (fresh ? e : 1.0f)));
    if (e <= 0.003f) return;
    const Color green = Color::Hex(0x5AA618);
    const float ox = (rw - 1280.0f) * 0.5f;
    const float dy = 40.0f * (1.0f - e);
    cv.SetOpacity(e);
    const float px = ox + 240, py = 158 + dy, pw = 800, ph = 352;
    cv.Shadow(px + 4, py + 8, pw, ph, 6, 14, Color::Hex(0x000000, 0.5f));
    const Color panel[4] = {Color::Hex(0x2A2A2C, 0.96f), Color::Hex(0x2A2A2C, 0.96f),
                            Color::Hex(0x111112, 0.97f), Color::Hex(0x111112, 0.97f)};
    cv.Rect(px, py, pw, ph, panel, 6);
    // Header: the game's title, the count, its description (2 lines).
    const std::string count = kb_caps_ ? TF("{} / {}   \xC2\xB7   CAPITALS",
                                            Utf8Chars(kb_text_), kb_max_)
                                       : TF("{} / {}", Utf8Chars(kb_text_), kb_max_);
    const float cw = Canvas::Measure(Font::kSemilight, 17, count);
    cv.Text(Font::kSemilight, 22, px + 24, py + 34, Color::Hex(0xFFFFFF),
            kb_req_.title.empty() ? std::string("Keyboard") : kb_req_.title, 0,
            pw - 72 - cw);
    cv.Text(Font::kSemilight, 17, px + pw - 24, py + 34, Color::Hex(0xBEBEBE), count, 1.0f);
    if (!kb_req_.desc.empty()) {
      cv.TextWrapped(Font::kSemilight, 17, px + 24, py + 60, 21, pw - 48, 2,
                     Color::Hex(0xBEBEBE), kb_req_.desc);
    }
    // The text field: white, dark text, a blinking green cursor.
    const float fx = px + 24, fy = py + 92, fw = pw - 48, fh = 38;
    cv.Rect(fx, fy, fw, fh, Color::Hex(0xFFFFFF), 2);
    std::string shown = kb_text_;
    while (!shown.empty() && Canvas::Measure(Font::kSemilight, 22, shown) > fw - 30) {
      shown.erase(0, 1);  // the end shows when it is long
      while (!shown.empty() && (uint8_t(shown[0]) & 0xC0) == 0x80) shown.erase(0, 1);
    }
    float tw = 0;
    if (shown.empty()) {
      cv.Text(Font::kSemilight, 20, fx + 12, fy + 26, Color::Hex(0x8A8A8A), "Type here");
    } else {
      tw = cv.Text(Font::kSemilight, 22, fx + 12, fy + 27, Color::Hex(0x1A1A1A), shown);
    }
    if (std::fmod(now_, 1.0) < 0.6) cv.Rect(fx + 13 + tw, fy + 8, 2, fh - 16, green);
    // Keys.
    const float kx = fx, ky = py + 144, pitch = fw / kKbCols, kh = 34, rowp = 38;
    auto key = [&](float x, float y, float w, const std::string& label, bool f, float size) {
      if (f) {
        const float g = 3;
        cv.Shadow(x - g + 2, y - g + 4, w + 2 * g, kh + 2 * g, 0, 5, Color::Hex(0x000000, 0.55f));
        cv.Rect(x - g, y - g, w + 2 * g, kh + 2 * g, green);
        const Color sheen[4] = {Color::Hex(0xFFFFFF, 0.22f), Color::Hex(0xFFFFFF, 0.05f),
                                Color::Hex(0xFFFFFF, 0.0f), Color::Hex(0xFFFFFF, 0.05f)};
        cv.Rect(x - g, y - g, w + 2 * g, kh + 2 * g, sheen);
      } else {
        cv.Rect(x, y, w, kh, Color::Hex(0x434345));
      }
      cv.Text(Font::kSemilight, size, x + w / 2, y + kh / 2 + size * 0.36f,
              Color::Hex(0xFFFFFF, f ? 1.0f : 0.92f), label, 0.5f);
    };
    auto letter = [&](int r, int c) {
      const char ch = kKbRows[r][c];
      return std::string(1, kb_caps_ ? char(std::toupper(uint8_t(ch))) : ch);
    };
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < kKbCols; ++c) {
        if (kb_row_ == r && kb_col_ == c) continue;  // drawn last (on top)
        key(kx + c * pitch + 2, ky + r * rowp, pitch - 4, letter(r, c), false, 22);
      }
    }
    const float sw = fw / 4;
    for (int k = 0; k < 4; ++k) {
      if (kb_row_ == 4 && KbKey(kb_col_) == k) continue;
      key(kx + k * sw + 2, ky + 4 * rowp, sw - 4, kKbSpecial[k], false, 18);
    }
    if (kb_row_ < 4) {
      key(kx + kb_col_ * pitch + 2, ky + kb_row_ * rowp, pitch - 4, letter(kb_row_, kb_col_),
          true, 24);
    } else {
      const int k = KbKey(kb_col_);
      key(kx + k * sw + 2, ky + 4 * rowp, sw - 4, kKbSpecial[k], true, 19);
    }
    // Prompts under the panel (as the Guide's).
    float hx = px + 12;
    const float hy = py + ph + 30;
    auto hint = [&](Glyph g, const char* text) {
      cv.DrawGlyph(g, hx, hy, 11, Color::Hex(0xFFFFFF));
      hx += 20 + cv.Text(Font::kSemilight, 19, hx + 20, hy + 7, Color::Hex(0xFFFFFF), text) + 28;
    };
    hint(Glyph::kCross, "Type");
    hint(Glyph::kCircle, kb_text_.empty() ? "Cancel" : "Delete");
    hint(Glyph::kSquare, kb_caps_ ? "Lower case" : "Capitals");
    hint(Glyph::kTriangle, "Space");
    {
      cv.Shadow(hx - 11, hy - 9, 28, 20, 5, 1.5f, Color::Hex(0x000000, 0.35f));
      cv.Rect(hx - 11, hy - 10, 28, 20, Color::Hex(0x3A3F42), 5);
      const Color gloss[4] = {Color::Hex(0xFFFFFF, 0.28f), Color::Hex(0xFFFFFF, 0.28f),
                              Color::Hex(0xFFFFFF, 0.0f), Color::Hex(0xFFFFFF, 0.0f)};
      cv.Rect(hx - 9, hy - 9, 24, 8, gloss, 4);
      cv.Text(Font::kSemibold, 12, hx + 3, hy + 4.5f, Color::Hex(0xFFFFFF), "R2", 0.5f);
      hx += 32;
      cv.Text(Font::kSemilight, 19, hx - 2, hy + 7, Color::Hex(0xFFFFFF), "Done");
    }
    cv.SetOpacity(1.0f);
  }

  // XPS360 gset: the game again in a fresh process, as a launcher start
  // (launch.txt + LoadExec of our own eboot); a title launch (mcrl) restarts
  // into the same package.
  static void RestartGame() {
    const launcher::TitleLaunch& tl = launcher::ConsumedTitleLaunch();
    const std::string target = xps360_gset_boot_target;
    XELOGI("XPS360 gset: Restart game: {}{}", target,
           tl.present ? " (title launch " + tl.package + ")" : std::string());
    if (target.empty()) {
      XELOGE("XPS360 gset: no boot target known - not restarted");
      return;
    }
    if (tl.present) {
      launcher::RestartIntoTitle(target, tl);
      return;
    }
    if (!launcher::WriteSmallFile(launcher::kLaunchFile, target + "\n")) {
      XELOGE("XPS360 gset: could not write {}", launcher::kLaunchFile);
      return;
    }
    // As RestartToLauncher: the guest's last writes and the log reach the disk.
    usleep(200000);
    xe::FlushLog();
    launcher::LoadExecSelf();
    std::remove(launcher::kLaunchFile);  // refused: no stale one-shot left
  }

  void SendBackIfAsked() {
    if (!back_asked_) return;
    back_asked_ = false;
    XPS360PressBackInGame(250, "the Guide's Press Back in Game");  // XPS360 tpb2
    XELOGI("XPS360 guide: Back pressed in the game");
  }

  // ------------------------------------------------ drawing
  void Draw(DrawList& list, uint32_t width, uint32_t height, bool fresh,
            bool under = false) {
    Canvas cv(list, float(height));
    const float rw = float(width) / cv.unit();  // reference width (1280 at 16:9)
    cv.SetMirrorWidth(rw);  // XPS360 lang: right to left around the Guide's width
    if (under) {
      // XPS360 xbla: our own repaint: the game's last frame first, exact
      // (the blur kind with no spread: one texel, alpha ignored).
      cv.SetOpacity(1.0f);
      cv.Blurred(renderer_->frame(), 0, 0, rw, 720, 1 << 30, 1 << 30);
    }
    if (phase_ != Phase::kClosed) DrawGuide(cv, rw, fresh);
    if (kb_phase_ != KbPhase::kClosed) DrawKeyboard(cv, rw, fresh);  // gkb
    if (!toasts_.empty() && toasts_.front().t0 >= 0) {
      DrawToast(cv, rw, toasts_.front());
    }
    if (intro_.load(std::memory_order_relaxed)) DrawIntroFade(cv, rw, fresh);
  }

  // XPS360 uifix1: the boot intro's black: 1 until its first frame, then
  // fading out over kIntroInS; the fade-out (IntroFadeOut) back to 1.
  void DrawIntroFade(Canvas& cv, float rw, bool fresh) {
    constexpr double kIntroInS = 0.5;
    if (intro_in_t0_ < 0 && fresh) {
      intro_in_t0_ = now_;
      XELOGI("XPS360 intro: first frame - fading in");
    }
    float a = intro_in_t0_ < 0
                  ? 1.0f
                  : 1.0f - anim::Apply(anim::Ease::kSmootherstep,
                                       float((now_ - intro_in_t0_) / kIntroInS));
    if (intro_.load() == 2) {
      const float u =
          float(std::clamp((now_ - intro_out_t0_) / intro_out_s_, 0.0, 1.0));
      a = std::max(a, anim::Apply(anim::Ease::kSmootherstep, u));
      if (u >= 1.0f) intro_black_.store(true);
    }
    if (a > 0.002f) cv.Rect(0, 0, rw, 720, Color::Hex(0x000000, std::min(a, 1.0f)));
  }

  void DrawGuide(Canvas& cv, float rw, bool fresh) {
    float k_dim, scale, alpha;
    if (phase_ == Phase::kOpen) {
      const double t = now_ - t_open_;
      k_dim = anim::Apply(anim::Ease::kExpoOut, float(t / 0.25));
      if (t < kOpenPeakS) {
        scale = 0.1f + 0.95f * anim::Apply(anim::Ease::kExpoOut, float(t / kOpenPeakS));
      } else {
        scale = 1.05f - 0.05f * anim::Apply(anim::Ease::kSmootherstep,
                                            float((t - kOpenPeakS) / (kOpenS - kOpenPeakS)));
      }
      alpha = std::min(1.0f, float(t / 0.12));
    } else {
      // The opening reversed: shrinks back towards the centre (accelerating),
      // fading only in its last part (no see-through ghost panel).
      const float u = float(std::clamp((now_ - t_close_) / kCloseS, 0.0, 1.0));
      k_dim = 1.0f - anim::Apply(anim::Ease::kSmootherstep, u);
      scale = 1.0f - 0.9f * u * u;
      alpha = 1.0f - std::clamp((u - 0.55f) / 0.45f, 0.0f, 1.0f);
    }
    // Backdrop: the frame, frosted, then dimmed. A repaint (no new game
    // frame) covers the stale image fully.
    // XPS360 pqlive: Settings > Picture leaves the game clear around the
    // panel (a live preview: the paused frame is redone with each change).
    const bool pq_preview = fresh && phase_ == Phase::kOpen &&
                            view_ == View::kSettingsPage && cat_ == kCatPicture;
    const TextureId bd = pq_preview ? kAnyTexture : renderer_->backdrop();
    const float frost = fresh ? k_dim : 1.0f;
    if (pq_preview) {
      k_dim = 0.0f;  // no dim either
    } else if (bd != kAnyTexture) {
      cv.SetOpacity(frost);
      cv.Blurred(bd, 0, 0, rw, 720, renderer_->backdrop_width(),
                 renderer_->backdrop_height());
    } else if (!fresh) {
      cv.SetOpacity(1.0f);
      cv.Rect(0, 0, rw, 720, Color::Hex(0x000000));
    }
    cv.SetOpacity(1.0f);
    cv.Rect(0, 0, rw, 720, Color::Hex(0x0A0A0A, kDim * (fresh ? k_dim : 1.0f)));
    if (alpha <= 0.003f) return;

    // Panel group (title, panel, prompts), zoomed about its centre.
    const float ox = (rw - 1280.0f) * 0.5f;
    const float cx = ox + 662, cy = 375;
    Canvas::Xform xf;
    xf.sx = xf.sy = scale;
    xf.tx = cx - cx * scale;
    xf.ty = cy - cy * scale;
    cv.SetTransform(xf);
    cv.SetOpacity(alpha);
    const float px = ox + 320, py = 202, pw = 684, ph = 316;
    // Title.
    cv.Text(Font::kSemilight, 25, ox + 365, 188, Color::Hex(0xFFFFFF), "Xbox Guide");
    // Clock (top right, over the panel).
    {
      char buf[32];
      const std::time_t tt = std::time(nullptr);
      std::tm tmv{};
      localtime_r(&tt, &tmv);
      const int h12 = tmv.tm_hour % 12 == 0 ? 12 : tmv.tm_hour % 12;
      std::snprintf(buf, sizeof(buf), "%d:%02d %s", h12, tmv.tm_min,
                    tmv.tm_hour < 12 ? "AM" : "PM");
      // XPS360 lang: other languages, a 24-hour clock.
      if (i18n::Current() != i18n::kEnglish) {
        std::snprintf(buf, sizeof(buf), "%02d:%02d", tmv.tm_hour, tmv.tm_min);
      }
      cv.Text(Font::kSemilight, 19, px + pw - 8, 188, Color::Hex(0xDADADA), buf, 1.0f);
    }
    cv.Shadow(px, py + 6, pw, ph, 2, 16, Color::Hex(0x000000, 0.6f));
    // Side tabs: two left, one right; the active one lighter.
    constexpr float kTab = 38;
    const float tab_x[3] = {px, px + kTab, px + pw - kTab};
    for (int i = 0; i < 3; ++i) {
      const bool on = i == tab_;
      const Color c0 = on ? Color::Hex(0x9AA3AA) : Color::Hex(0x5F6972);
      const Color c1 = on ? Color::Hex(0x838C94) : Color::Hex(0x4C555D);
      const Color g[4] = {c0, c0, c1, c1};
      cv.Rect(tab_x[i], py, kTab, ph, g);
      cv.Rect(tab_x[i] + kTab - 1, py, 1, ph, Color::Hex(0x000000, 0.25f));
      cv.TextUp(Font::kSemilight, 18, tab_x[i] + 25, py + ph - 14,
                Color::Hex(0xFFFFFF, on ? 1.0f : 0.85f), kTabNames[i]);
    }
    // List pane.
    const float lx = px + 2 * kTab, lw = pw - 3 * kTab;
    const Color pane[4] = {Color::Hex(0xE9EBEC), Color::Hex(0xE9EBEC),
                           Color::Hex(0xD9DCDE), Color::Hex(0xD9DCDE)};
    cv.Rect(lx, py, lw, ph, pane);
    const Color ink = Color::Hex(0x2C2C2C), soft = Color::Hex(0x6A6E72);
    auto rows = [&](const char* const* names, int n, float y0) {
      for (int i = 0; i < n; ++i) {
        const float y = y0 + i * 42;
        if (i == row_) {
          const Color gr[4] = {Color::Hex(0x5AA618), Color::Hex(0x5AA618),
                               Color::Hex(0x3E8E0E), Color::Hex(0x3E8E0E)};
          cv.Rect(lx, y, lw, 42, gr);
          cv.Text(Font::kSemilight, 22, lx + 20, y + 29, Color::Hex(0xFFFFFF), names[i]);
        } else {
          cv.Text(Font::kSemilight, 22, lx + 20, y + 29, ink, names[i]);
          if (i + 1 != row_ && i + 1 < n) {
            cv.Rect(lx + 12, y + 41, lw - 24, 1, Color::Hex(0xC4C8CB));
          }
        }
      }
    };
    auto header = [&](const std::string& text) {
      cv.Text(Font::kSemibold, 21, lx + 20, py + 36, ink, text, 0, lw - 40);
      cv.Rect(lx + 12, py + 50, lw - 24, 1, Color::Hex(0xC4C8CB));
    };
    auto fact = [&](float& y, const std::string& k, const std::string& v) {
      const float kw = cv.Text(Font::kSemilight, 18, lx + 20, y, soft, k + "   ");
      cv.Text(Font::kSemilight, 18, lx + 20 + std::max(kw, 190.0f), y, ink, v, 0,
              lw - 230);
      y += 31;
    };
    switch (view_) {
      case View::kHome:
        rows(kHomeRows, 5, py + 18);
        break;
      case View::kConfirmQuit: {
        header("Quit to Dashboard?");
        cv.Text(Font::kSemilight, 18, lx + 20, py + 84, soft,
                "Progress that is not saved will be lost.");
        static const char* const kYesNo[2] = {"Quit", "Cancel"};
        rows(kYesNo, 2, py + 110);
        break;
      }
      case View::kDetails: {
        header(details_.title.empty() ? "This game" : details_.title);
        float y = py + 86;
        if (details_.title_id) fact(y, "Title ID", fmt::format("{:08X}", details_.title_id));
        const int64_t session = std::chrono::duration_cast<std::chrono::seconds>(
                                    Clock::now() - started_)
                                    .count();
        fact(y, "This session", Duration(session));
        if (details_.sessions > 0) {
          fact(y, "Time played",
               TF("{}  ({} sessions)", Duration(details_.seconds + session),
                  details_.sessions + 1));
        }
        if (details_.unlocked > 0 && cvars::ps5_achievement_style == 1) {
          // XPS360 trophy: PS5-style trophies.
          const auto& t = details_.trophies;
          fact(y, "Trophies",
               TF("{} earned here  ({} gold, {} silver, {} bronze)", details_.unlocked,
                  t.n[trophy::kGold], t.n[trophy::kSilver], t.n[trophy::kBronze]));
        } else if (details_.unlocked > 0) {
          fact(y, "Achievements",
               TF("{} unlocked here, {} G", details_.unlocked, details_.score));
        }
        {
          // XPS360 ui9: the signed-in players.
          std::string who;
          for (int s = 0; s < 4; ++s) {
            if (details_.players[s].empty()) continue;
            who += (who.empty() ? "" : ",  ") + std::string("P") + std::to_string(s + 1) +
                   " " + details_.players[s];
          }
          fact(y, "Signed in", who.empty() ? std::string("Nobody") : who);
        }
        break;
      }
      case View::kSettings:
      case View::kSettingsPage:
      case View::kConfirmRestart:
        DrawSettings(cv, lx, lw, py, ph, alpha);  // XPS360 gset
        break;
    }
    // Prompts under the panel.
    float hx = px + 12;
    const float hy = py + ph + 30;
    auto hint = [&](Glyph g, const char* text) {
      cv.DrawGlyph(g, hx, hy, 11, Color::Hex(0xFFFFFF));
      hx += 20 + cv.Text(Font::kSemilight, 19, hx + 20, hy + 7, Color::Hex(0xFFFFFF), text) + 28;
    };
    if (view_ == View::kSettingsPage && row_ >= 0 && row_ < int(page_.size()) &&
        page_[size_t(row_)].kind != SRow::kAction) {
      // XPS360 gset: a value row: Left / Right change it.
      hint(Glyph::kCross, "Change");
      hx += 4 + cv.Text(Font::kSemilight, 19, hx, hy + 7, Color::Hex(0xFFFFFF),
                        "\xE2\x97\x80 \xE2\x96\xB6  Adjust") + 28;
    } else if (Rows() > 0) {
      hint(Glyph::kCross, "Select");
    }
    hint(Glyph::kCircle, "Back");
    {
      // XPS360 ui9: who is signed in (the 360 Guide's player list), right of
      // the prompts: a green quadrant badge per player, then the gamertag.
      float rx = px + pw - 6;
      for (int slot = 3; slot >= 0; --slot) {
        const std::string& tag = details_.players[slot];
        if (tag.empty()) continue;
        const float tw = Canvas::Measure(Font::kSemilight, 18, tag);
        rx -= tw;
        cv.Text(Font::kSemilight, 18, rx, hy + 7, Color::Hex(0xFFFFFF), tag);
        rx -= 26;
        cv.Disc(rx + 10, hy + 1, 10, Color::Hex(0x5AA618));
        cv.Text(Font::kSemibold, 13, rx + 10, hy + 6, Color::Hex(0xFFFFFF),
                std::to_string(slot + 1), 0.5f);
        rx -= 22;
      }
      bool any = false;
      for (const auto& t : details_.players) any |= !t.empty();
      if (!any) {
        cv.Text(Font::kSemilight, 18, px + pw - 6, hy + 7, Color::Hex(0xFFFFFF, 0.75f),
                "Not signed in", 1.0f);
      }
    }
    cv.ResetTransform();
    cv.SetOpacity(1.0f);
  }

  // XPS360 gset: Settings in the Guide's list pane - the category list
  // (icon, name, one line of help), a category's page (value rows with
  // choices and sliders, its help under them, Save for this game) and
  // Restart game's question. The content slides in on a change of view.
  void DrawSettings(Canvas& cv, float lx, float lw, float py, float ph,
                    float panel_alpha) {
    const Color ink = Color::Hex(0x2C2C2C), soft = Color::Hex(0x6A6E72);
    const Color line_c = Color::Hex(0xC4C8CB);
    const float u = float(std::clamp((now_ - view_t0_) / kViewS, 0.0, 1.0));
    const float e = anim::Apply(anim::Ease::kExpoOut, u);
    const float dx = (1.0f - e) * 16.0f * float(view_dir_);
    cv.SetOpacity(panel_alpha * (0.25f + 0.75f * e));
    const float x0 = lx + dx;
    auto focus_bar = [&](float y, float h) {
      const Color gr[4] = {Color::Hex(0x5AA618), Color::Hex(0x5AA618),
                           Color::Hex(0x3E8E0E), Color::Hex(0x3E8E0E)};
      cv.Rect(lx, y, lw, h, gr);
    };
    if (view_ == View::kSettings) {
      // The categories: 5 rows of 56.
      for (int i = 0; i < kCategories; ++i) {
        const float y = py + 18 + i * 56;
        const bool f = i == row_;
        if (f) focus_bar(y, 56);
        const Color main = f ? Color::Hex(0xFFFFFF) : ink;
        const Color sub = f ? Color::Hex(0xFFFFFF, 0.85f) : soft;
        cv.Icon(kCats[i].icon, x0 + 34, y + 28, 30, f ? Color::Hex(0xFFFFFF)
                                                       : Color::Hex(0x3E8E0E));
        cv.Text(Font::kSemilight, 22, x0 + 62, y + 26, main, kCats[i].name);
        cv.Text(Font::kSemilight, 15, x0 + 62, y + 46, sub, kCats[i].help, 0, lw - 80);
        if (!f && i + 1 != row_ && i + 1 < kCategories) {
          cv.Rect(lx + 12, y + 55, lw - 24, 1, line_c);
        }
      }
      cv.SetOpacity(panel_alpha);
      return;
    }
    // A page (or its question): the category's header with its icon.
    const Category& c = CatInfo(cat_);  // XPS360 tg
    cv.Icon(c.icon, x0 + 32, py + 29, 24, Color::Hex(0x3E8E0E));
    const float name_end =
        x0 + 52 + cv.Text(Font::kSemibold, 21, x0 + 52, py + 36, ink, c.name);
    if (!status_.empty() && now_ - status_t0_ < 4.0) {
      // XPS360 gocat: the status has its own space right of the title (cut
      // with an ellipsis there, never over it), else the foot line's.
      const float room = lx + lw - 16 - (name_end + 24);
      const float sw = Canvas::Measure(Font::kSemilight, 15, status_);
      if (sw <= room) {
        cv.Text(Font::kSemilight, 15, lx + lw - 16, py + 35, Color::Hex(0x3E8E0E), status_,
                1.0f);
      } else {
        status_foot_ = true;
      }
    }
    cv.Rect(lx + 12, py + 50, lw - 24, 1, line_c);
    if (view_ == View::kConfirmRestart) {
      cv.Text(Font::kSemilight, 20, x0 + 20, py + 84, ink, "Restart the game?");
      cv.Text(Font::kSemilight, 17, x0 + 20, py + 108, soft,
              "Progress that is not saved will be lost.");
      static const char* const kYesNo[2] = {"Restart", "Cancel"};
      for (int i = 0; i < 2; ++i) {
        const float y = py + 128 + i * 42;
        if (i == row_) focus_bar(y, 42);
        cv.Text(Font::kSemilight, 22, x0 + 20, y + 29,
                i == row_ ? Color::Hex(0xFFFFFF) : ink, kYesNo[i]);
      }
      cv.SetOpacity(panel_alpha);
      return;
    }
    // Rows: 38 high, as many as fit above the help line; scrolled to focus.
    constexpr float kRowH = 38;
    const float top = py + 54;
    const int fit = int((ph - 54 - 34) / kRowH);
    const int n = int(page_.size());
    if (row_ < scroll_) scroll_ = row_;
    if (row_ >= scroll_ + fit) scroll_ = row_ - fit + 1;
    scroll_ = std::clamp(scroll_, 0, std::max(0, n - fit));
    for (int i = scroll_; i < n && i < scroll_ + fit; ++i) {
      const SRow& r = page_[size_t(i)];
      const float y = top + (i - scroll_) * kRowH;
      const bool f = i == row_;
      if (f) focus_bar(y, kRowH);
      const Color main = !r.enabled ? Color::Hex(f ? 0xE6E6E6 : 0x9A9EA2)
                         : f        ? Color::Hex(0xFFFFFF)
                                    : ink;
      const float vx = lx + lw - 20;  // values end here
      if (r.kind == SRow::kAction) {
        cv.Text(Font::kSemilight, 20, x0 + 20, y + 26, main, r.label, 0, lw - 40);
      } else {
        cv.Text(Font::kSemilight, 19, x0 + 20, y + 26, main, r.label, 0, lw * 0.45f);
      }
      if (r.kind == SRow::kChoice) {
        const std::string v = r.enabled ? r.choices[size_t(r.value)] : "\xE2\x80\x93";
        const float vw = Canvas::Measure(Font::kSemilight, 18, v);
        cv.Text(Font::kSemilight, 18, vx - (f ? 18 : 0), y + 26, main, v, 1.0f);
        if (f && r.enabled) {
          const float a_l = r.value > 0 ? 1.0f : 0.35f;
          const float a_r = r.value + 1 < int(r.choices.size()) ? 1.0f : 0.35f;
          cv.Text(Font::kSemilight, 13, vx - 18 - vw - 16, y + 24,
                  Color::Hex(0xFFFFFF, a_l), "\xE2\x97\x80");
          cv.Text(Font::kSemilight, 13, vx - 10, y + 24, Color::Hex(0xFFFFFF, a_r),
                  "\xE2\x96\xB6");
        }
      } else if (r.kind == SRow::kSlider) {
        // A slider: track + fill + knob, the value at its right.
        const std::string v = r.enabled ? std::to_string(r.value) + r.unit : "\xE2\x80\x93";
        cv.Text(Font::kSemilight, 18, vx, y + 26, main, v, 1.0f);
        const float tw = 150, tx = vx - 62 - tw, ty = y + 18;
        const float k = r.hi > r.lo ? float(r.value - r.lo) / float(r.hi - r.lo) : 0;
        cv.Rect(tx, ty, tw, 4, f ? Color::Hex(0xFFFFFF, 0.35f) : Color::Hex(0xB9BDC0), 2);
        if (r.enabled) {
          cv.Rect(tx, ty, tw * k, 4, f ? Color::Hex(0xFFFFFF) : Color::Hex(0x5AA618), 2);
          cv.Disc(tx + tw * k, ty + 2, f ? 7.5f : 6.0f,
                  f ? Color::Hex(0xFFFFFF) : Color::Hex(0x3E8E0E));
        }
      }
      if (!f && i + 1 != row_ && i + 1 < n && i + 1 < scroll_ + fit) {
        cv.Rect(lx + 12, y + kRowH - 1, lw - 24, 1, line_c);
      }
    }
    // More rows above / below: a small arrow at the pane's right.
    if (scroll_ > 0) {
      cv.Text(Font::kSemilight, 11, lx + lw - 8, top + 10, soft, "\xE2\x96\xB2", 1.0f);
    }
    if (scroll_ + fit < n) {
      cv.Text(Font::kSemilight, 11, lx + lw - 8, top + fit * kRowH - 2, soft,
              "\xE2\x96\xBC", 1.0f);
    }
    // The focused row's help, at the pane's foot (XPS360 gocat: or the
    // status when it does not fit beside the title).
    if (row_ >= 0 && row_ < n) {
      cv.Rect(lx + 12, py + ph - 33, lw - 24, 1, line_c);
      const bool foot = status_foot_ && !status_.empty() && now_ - status_t0_ < 4.0;
      cv.Text(Font::kSemilight, 15, x0 + 20, py + ph - 12,
              foot ? Color::Hex(0x3E8E0E) : soft,
              foot ? status_ : page_[size_t(row_)].help, 0, lw - 40);
    }
    status_foot_ = false;
    cv.SetOpacity(panel_alpha);
  }

  void DrawToast(Canvas& cv, float rw, const Toast& t) {
    const double e = now_ - t.t0;
    // Orb scale / alpha.
    float orb, orb_a = 1.0f;
    if (e < kOrbGrow) {
      orb = 0.56f + 0.48f * anim::Apply(anim::Ease::kQuadOut, float(e / kOrbGrow));
      orb_a = std::min(1.0f, float(e / 0.09));
    } else if (e < kOrbGrow + kOrbSettle) {
      orb = 1.04f - 0.04f * anim::Apply(anim::Ease::kSmootherstep,
                                        float((e - kOrbGrow) / kOrbSettle));
    } else {
      orb = 1.0f;
    }
    // Pill unroll 0..1.
    float u;
    if (e < kHold) {
      u = anim::Apply(anim::Ease::kExpoOut, float((e - kUnrollAt) / kUnroll));
    } else {
      u = 1.0f - anim::Apply(anim::Ease::kExpoIn, float((e - kHold) / kRollBack));
    }
    if (e >= kHold + kRollBack) {
      const float o = float(std::clamp((e - kHold - kRollBack) / kOrbOut, 0.0, 1.0));
      orb = 1.0f - 0.44f * o;
      orb_a = 1.0f - o;
    }
    const std::string line1 = "Achievement unlocked";
    const std::string score = std::to_string(t.score);
    const std::string line2 = " - " + t.name;
    const float w1 = Canvas::Measure(Font::kSemilight, 19, line1);
    const float ws = Canvas::Measure(Font::kSemilight, 19, score);
    const float w2 = 20 + ws + Canvas::Measure(Font::kSemilight, 19, line2);
    const bool icon = t.icon != kAnyTexture;
    constexpr float R = 33, H = 58;  // orb radius, pill height
    const float text_w = std::min(560.0f, std::max(w1, w2) + 4);
    const float full = 44 + text_w + (icon ? 60 : 22);  // from the orb's centre
    const float gx = (rw - (R + full)) * 0.5f;  // left edge of the orb
    const float ocx = gx + R, cy = 628;
    // Pill (from behind the orb to the right).
    if (u > 0.002f) {
      const float w = R + (full - R) * u;
      cv.SetOpacity(1.0f);
      cv.Shadow(ocx, cy - H / 2 + 4, w, H, H / 2, 8, Color::Hex(0x000000, 0.45f * u));
      const Color g[4] = {Color::Hex(0x303234, 0.96f), Color::Hex(0x303234, 0.96f),
                          Color::Hex(0x141516, 0.96f), Color::Hex(0x141516, 0.96f)};
      cv.Rect(ocx, cy - H / 2, w, H, g, H / 2);
      cv.Stroke(ocx, cy - H / 2, w, H, H / 2, 1.0f, Color::Hex(0x5A5E62, 0.6f));
      // Text and icon appear once most of the pill is out.
      // (Late enough that the text never sticks out of the short pill.)
      const float ta = std::clamp((u - 0.86f) / 0.14f, 0.0f, 1.0f);
      if (ta > 0.003f) {
        cv.SetOpacity(ta);
        const float tx = ocx + 44;
        cv.Text(Font::kSemilight, 19, tx, cy - 5, Color::Hex(0xFFFFFF), line1, 0, 560);
        // "(G) 30 - Name"
        cv.Disc(tx + 8, cy + 13, 8, Color::Hex(0xFFFFFF));
        cv.Text(Font::kSemibold, 12, tx + 8, cy + 17.5f, Color::Hex(0x2E2E2E), "G", 0.5f);
        const float sw = cv.Text(Font::kSemilight, 19, tx + 20, cy + 19,
                                 Color::Hex(0xFFFFFF), score);
        cv.Text(Font::kSemilight, 19, tx + 20 + sw, cy + 19, Color::Hex(0xD6D6D6),
                line2, 0, std::max(40.0f, text_w - 20 - sw + 6));
        if (icon) {
          cv.Image(t.icon, ocx + full - 54, cy - 21, 42, 42, 4);
        }
      }
    }
    // Orb on top: green glossy disc with the trophy.
    if (orb_a > 0.003f) {
      cv.SetOpacity(orb_a);
      const float r = R * orb;
      cv.Disc(ocx, cy + 2, r * 1.03f, Color::Hex(0x000000, 0.35f));
      cv.Disc(ocx, cy, r, Color::Hex(0x2F6E0A));
      cv.Disc(ocx, cy, r * 0.9f, Color::Hex(0x5AA618));
      const Color gloss[4] = {Color::Hex(0xFFFFFF, 0.45f), Color::Hex(0xFFFFFF, 0.45f),
                              Color::Hex(0xFFFFFF, 0.0f), Color::Hex(0xFFFFFF, 0.0f)};
      cv.Rect(ocx - r * 0.62f, cy - r * 0.82f, r * 1.24f, r * 0.75f, gloss, r * 0.36f);
      if (trophy_ != kAnyTexture) {
        const float s = r * 1.15f;
        cv.Image(trophy_, ocx - s / 2, cy - s / 2, s, s);
      } else {
        // Drawn trophy: cup, stem, base.
        const Color w = Color::Hex(0xFFFFFF);
        cv.Rect(ocx - r * 0.32f, cy - r * 0.45f, r * 0.64f, r * 0.5f, w, r * 0.22f);
        cv.Rect(ocx - r * 0.07f, cy + r * 0.02f, r * 0.14f, r * 0.25f, w);
        cv.Rect(ocx - r * 0.26f, cy + r * 0.27f, r * 0.52f, r * 0.12f, w, 1);
        cv.Ring(ocx - r * 0.34f, cy - r * 0.22f, r * 0.14f, r * 0.04f, w);
        cv.Ring(ocx + r * 0.34f, cy - r * 0.22f, r * 0.14f, r * 0.04f, w);
      }
    }
    cv.SetOpacity(1.0f);
  }

 public:
  // Game details, gathered on the overlay thread when the Guide opens.
  struct Details {
    std::string title;
    uint32_t title_id = 0;
    int sessions = 0;
    int64_t seconds = 0;
    int unlocked = 0;
    int64_t score = 0;
    trophy::Counts trophies;  // XPS360 trophy (no platinum here)
    // ui9: the profile signed into each controller slot ("" = nobody).
    std::string players[4];
  };
  void GatherDetails() {
    Details d;
    if (host_.title) d.title = host_.title();
    if (host_.title_id) d.title_id = host_.title_id();
    uint64_t p1 = 0;
    SignedIn(d.players, &p1);  // ui9
    const std::string key = Trim(launcher::ReadSmallFile("/data/xps360/launcher/last.txt"));
    if (!key.empty()) {
      const std::string name = LogName(key);
      std::istringstream in(launcher::ReadSmallFile("/data/xps360/launcher/stats.txt"));
      std::string line;
      while (std::getline(in, line)) {
        const size_t a = line.find('\t');
        if (a == std::string::npos || line.substr(0, a) != name) continue;
        long long sec = 0, last = 0;
        std::sscanf(line.c_str() + a + 1, "%d\t%lld\t%lld", &d.sessions, &sec, &last);
        d.seconds = sec;
      }
    }
    if (d.title_id) {
      // ui9: player 1's own list (+ the old shared one when it is theirs).
      std::string text;
      if (p1) text = launcher::ReadSmallFile(UnlockFile(p1));
      if (!p1 || OwnsLegacy(p1)) text += "\n" + launcher::ReadSmallFile(kAchList);
      std::istringstream in(text);
      std::string line;
      const std::string tid = fmt::format("{:08X}\t", d.title_id);
      while (std::getline(in, line)) {
        if (line.rfind(tid, 0) != 0) continue;
        unsigned id = 0, g = 0;
        if (std::sscanf(line.c_str() + tid.size(), "%u\t%u", &id, &g) == 2) {
          ++d.unlocked;
          d.score += g;
          ++d.trophies.n[trophy::TierFor(g)];  // XPS360 trophy
        }
      }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    details_ = d;
  }

 private:
  Host host_;
  const Clock::time_point started_ = Clock::now();
  // XPS360 olay: the overlay's own 16:9 layers, one per guest image (the
  // presenter's mailbox) so a layer always matches the frame painted with it.
  struct Layer {
    VkImage game = VK_NULL_HANDLE;  // the guest image it belongs to
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t width = 0, height = 0;
    uint64_t version = 0;
    bool valid = false;  // holds this frame's overlay
  };
  static constexpr size_t kMaxLayers = 8;
  std::mutex layers_mutex_;  // layer_store_, each valid, last_layer_ (paint thread)
  std::vector<std::unique_ptr<Layer>> layer_store_;  // never shrinks (kMaxLayers)
  Layer* last_layer_ = nullptr;
  uint64_t layer_serial_ = 0;
  // Paint thread only.
  std::unique_ptr<Renderer> paint_r_;
  bool paint_failed_ = false, layer_logged_ = false;
  DrawList paint_list_;
  DrawList crt_list_;        // XPS360 crt
  bool crt_logged_ = false;  // XPS360 crt
  std::vector<std::pair<VkImageView, TextureId>> paint_tex_;
  uint64_t layer_paints_ = 0;

  // Record (mutex_ held): the layer for |game| at |w| x |h| (made once; a
  // guest image of another size gets a new one, up to kMaxLayers).
  Layer* LayerFor(VkImage game, uint32_t w, uint32_t h) {
    std::lock_guard<std::mutex> lock(layers_mutex_);
    for (auto& l : layer_store_) {
      if (l->game == game && l->width == w && l->height == h) return l.get();
    }
    if (layer_store_.size() >= kMaxLayers) return nullptr;  // in the picture then
    auto l = std::make_unique<Layer>();
    l->game = game;
    l->width = w;
    l->height = h;
    l->version = ++layer_serial_ + (uint64_t(1) << 40);
    const auto& dfn = host_.device->functions();
    const VkDevice dev = host_.device->device();
    VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ic.imageType = VK_IMAGE_TYPE_2D;
    ic.format = VK_FORMAT_R8G8B8A8_UNORM;
    ic.extent = {w, h, 1};
    ic.mipLevels = 1;
    ic.arrayLayers = 1;
    ic.samples = VK_SAMPLE_COUNT_1_BIT;
    ic.tiling = VK_IMAGE_TILING_OPTIMAL;
    ic.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ic.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ic.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (!vk::util::CreateDedicatedAllocationImage(
            host_.device, ic, vk::util::MemoryPurpose::kDeviceLocal, l->image,
            l->memory)) {
      XELOGE("XPS360 olay: no {}x{} overlay layer - drawn in the picture", w, h);
      return nullptr;
    }
    VkImageViewCreateInfo vc = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vc.image = l->image;
    vc.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vc.format = VK_FORMAT_R8G8B8A8_UNORM;
    vc.subresourceRange = vk::util::InitializeSubresourceRange();
    if (dfn.vkCreateImageView(dev, &vc, nullptr, &l->view) != VK_SUCCESS) {
      dfn.vkDestroyImage(dev, l->image, nullptr);
      dfn.vkFreeMemory(dev, l->memory, nullptr);
      return nullptr;
    }
    XELOGI("XPS360 olay: overlay layer {}x{} made for a picture that is not 16:9 "
           "({} layers)", w, h, layer_store_.size() + 1);
    layer_store_.push_back(std::move(l));
    return layer_store_.back().get();
  }
  void InvalidateLayer(VkImage game) {
    std::lock_guard<std::mutex> lock(layers_mutex_);
    for (auto& l : layer_store_) {
      if (l->game == game) l->valid = false;
    }
  }

  std::mutex mutex_;  // everything below, and the renderer's Record
  std::unique_ptr<Renderer> renderer_;
  bool ready_ = false, init_failed_ = false;
  DrawList list_;
  TextureId trophy_ = kAnyTexture;
  Clock::time_point last_real_{};
  double now_ = 0;
  Phase phase_ = Phase::kClosed;
  double t_open_ = 0, t_close_ = 0;
  View view_ = View::kHome;
  int tab_ = 1, row_ = 0;
  // XPS360 gset: the settings page (category, its rows, scroll, a status
  // line after Save), the page slide, Left / Right repeat, Restart game.
  int cat_ = 0, scroll_ = 0;
  std::vector<SRow> page_;
  std::string status_;
  bool status_foot_ = false;  // XPS360 gocat: no room beside the title
  double status_t0_ = 0, view_t0_ = -10;
  int view_dir_ = 1;
  int hrepeat_dir_ = 0;
  Clock::time_point hrepeat_at_{};
  bool restart_ = false;
  bool paused_wanted_ = cvars::ps5_guide_pause;
  Details details_;
  std::deque<Toast> toasts_;
  uint64_t stat_frames_ = 0, stat_repaints_ = 0;
  double stat_cpu_sum_ = 0, stat_cpu_max_ = 0, stat_gpu_sum_ = 0, stat_gpu_max_ = 0;
  bool back_asked_ = false;
  // XPS360 uifix1: boot intro fades (0 none, 1 playing, 2 fading out).
  std::atomic<int> intro_{0};
  std::atomic<bool> intro_black_{false};
  double intro_in_t0_ = -1, intro_out_t0_ = 0, intro_out_s_ = 0.35;
  std::atomic<bool> active_{false};
  std::atomic<bool> shown_{false};
  std::atomic<bool> open_request_{false};
  // XPS360 gkb: the game keyboard (under mutex_ but the atomics).
  enum class KbPhase { kClosed, kOpen, kClosing };
  KbPhase kb_phase_ = KbPhase::kClosed;
  KbRequest kb_req_;  // .answer set = a game waits
  std::atomic<bool> kb_pending_{false};
  std::atomic<bool> broken_{false};
  std::string kb_text_;
  int kb_max_ = 15, kb_row_ = 1, kb_col_ = 0, kb_held_ = -1;
  bool kb_caps_ = false, kb_rt_ = true;
  uint16_t kb_prev_ = 0xFFFF;
  double kb_t0_ = 0;
  Clock::time_point kb_repeat_at_{};
  // XPS360 gkb: Guide open timing.
  std::atomic<int64_t> open_req_us_{0};
  int64_t open_lag_us_ = 0;
  bool first_frame_logged_ = true;
  bool backdrop_taken_ = false;  // this open has its backdrop (Record)
  // XPS360 xbla: the overlay drives its own 60 Hz (under mutex_): the game's
  // last frame is kept whole meanwhile (have_frame_ once one is copied).
  bool driving_ = false, have_frame_ = false;
  // XPS360 xbla: picture timing of one animation (open, close, toast) or of
  // an idle stretch: overlay pictures, own repaints, flips, game frames.
  struct Burst {
    BurstKind kind = kBurstNone;
    Clock::time_point t0{};
    uint64_t frames0 = 0, repaints0 = 0, flips0 = 0, game0 = 0;
    double max_gap_ms = 0;
  };
  Burst burst_;
  Clock::time_point last_record_{};
  uint64_t total_frames_ = 0, total_repaints_ = 0;
  std::mutex pause_mutex_;
  std::condition_variable pause_cv_;
  bool pause_want_ = false, pause_is_ = false, pause_thread_ = false;
  std::mutex wake_mutex_;
  std::condition_variable wake_cv_;
  bool wake_ = false;
};

GameOverlay* g_overlay = nullptr;

// XPS360 trophy: Achievement style = PS5 trophies. The PS5's own system
// trophy notification (notify.cc, PS5SX2's way): the console draws it and
// plays its trophy sound. If it cannot be sent (no payload loader), the
// 360 toast shows instead so the unlock is never silent.
struct TrophyInfo {
  std::string description;
  int total = 0;  // achievements in the game's list (0 = list unknown)
  std::set<uint32_t> ids;
};
TrophyInfo ReadTrophyList(uint32_t title_id) {
  TrophyInfo t;
  std::istringstream in(launcher::ReadSmallFile(launcher::AchievementListPath(title_id)));
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream f(line);
    std::string id;
    std::getline(f, id, '\t');
    t.ids.insert(uint32_t(std::strtoul(id.c_str(), nullptr, 10)));
  }
  t.total = int(t.ids.size());
  return t;
}
// XPS360 tnl: no longer in the toast (the PS5 shows "Trophy earned!").
[[maybe_unused]] std::string DescriptionOf(uint32_t title_id, uint32_t achievement_id) {
  std::istringstream in(launcher::ReadSmallFile(launcher::AchievementListPath(title_id)));
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream f(line);
    std::string id, g, name, desc;
    std::getline(f, id, '\t');
    if (uint32_t(std::strtoul(id.c_str(), nullptr, 10)) != achievement_id) continue;
    std::getline(f, g, '\t');
    std::getline(f, name, '\t');
    std::getline(f, desc, '\t');
    return desc;
  }
  return std::string();
}
// Ids of |title_id| already unlocked by |xuid| (its own list + the old
// shared one when it is theirs).
std::set<uint32_t> UnlockedIds(uint32_t title_id, uint64_t xuid) {
  std::string text;
  if (xuid) text = launcher::ReadSmallFile(UnlockFile(xuid));
  if (!xuid || OwnsLegacy(xuid)) text += "\n" + launcher::ReadSmallFile(kAchList);
  std::set<uint32_t> out;
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    unsigned tid = 0, id = 0;
    if (std::sscanf(line.c_str(), "%x\t%u", &tid, &id) == 2 && tid == title_id) {
      out.insert(id);
    }
  }
  return out;
}
void SendTrophy(uint32_t title_id, uint32_t achievement_id, uint32_t gamerscore,
                const std::string& name, const std::string& game, bool platinum,
                bool test, std::function<void()> fallback, const uint8_t* icon_png,
                size_t icon_size) {
  const int tier = platinum ? trophy::kPlatinum : trophy::TierFor(gamerscore);
  // XPS360 tnl (user's PS5 pictures): as a real PS5 trophy toast - the
  // trophy's picture in the dotted frame, "<trophy glyph><name>" over
  // "Trophy earned!", no gamerscore. The platinum: the platinum trophy
  // picture, "<game> Platinum", the platinum sound.
  std::string message, icon;
  const std::string sub = notify::kTrophyEarned;
  if (platinum) {
    message = std::string(notify::kTrophyGlyph) +
              (game.empty() ? i18n::T(std::string("Platinum")) : TF("{} Platinum", game));
    icon = notify::TrophyIcon(fmt::format("{:08X}_platinum", title_id), nullptr, 0,
                              trophy::kPlatinum);
  } else {
    message = std::string(notify::kTrophyGlyph) + name;
    // The achievement's own picture (the SPA's, from the unlock), else the
    // dashboard's copy, else the console's tier picture.
    std::string own;
    if (!icon_png || !icon_size) {
      own = launcher::ReadSmallFile(
          fmt::format("/data/xps360/launcher/ach/{:08X}/{}.png", title_id, achievement_id));
      if (!test && !own.empty()) {
        icon_png = reinterpret_cast<const uint8_t*>(own.data());
        icon_size = own.size();
      }
    }
    icon = notify::TrophyIcon(
        test ? fmt::format("{:08X}_test", title_id)
             : fmt::format("{:08X}_{}", title_id, achievement_id),
        icon_png, icon_size, tier);
  }
  XELOGI("XPS360 trophy: {} {} \"{}\" ({} G){} -> system notification", trophy::TierName(tier),
         platinum ? "for" : "trophy", platinum ? game : name, gamerscore,
         test ? " (test, not saved)" : "");
  notify::Trophy(message, sub, icon, platinum, std::move(fallback));
}

void OnAchievement(uint32_t title_id, uint32_t achievement_id, uint32_t gamerscore,
                   const std::string& name, const uint8_t* icon, size_t icon_size) {
  // XPS360 tnl: Edge's profile often has no picture for the unlock (DOA5's
  // toast had none): the game's SPA picture that the title pass wrote,
  // launcher/ach/<TID>/<id>.png, for both the 360 toast and the PS5 one.
  std::string spa_icon;
  if (!icon || !icon_size) {
    spa_icon = launcher::ReadSmallFile(
        fmt::format("{}/{:08X}/{}.png", kAchDir, title_id, achievement_id));
    if (!spa_icon.empty()) {
      icon = reinterpret_cast<const uint8_t*>(spa_icon.data());
      icon_size = spa_icon.size();
    }
  }
  XELOGI("XPS360 tnl: achievement picture {} bytes ({})", icon ? icon_size : 0,
         spa_icon.empty() ? "from the unlock" : "the SPA's, launcher/ach");
  // The launcher's own list (gamerscore later): one line per unlock.
  // XPS360 ui9: in the earning profile's own list (Edge's hook names it).
  mkdir(kAchDir, 0777);
  const uint64_t xuid = xps360_achievement_xuid.load();
  // XPS360 trophy: this unlock completes the game = its platinum (looked at
  // before the line is added: only the unlock that completes it counts).
  bool platinum = false;
  if (cvars::ps5_achievement_style == 1 && cvars::ps5_achievement_toast) {
    const TrophyInfo info = ReadTrophyList(title_id);
    std::set<uint32_t> have = UnlockedIds(title_id, xuid);
    const bool fresh = !have.count(achievement_id);
    have.insert(achievement_id);
    platinum = fresh && info.total > 0 &&
               std::includes(have.begin(), have.end(), info.ids.begin(), info.ids.end());
  }
  std::string list = kAchList;
  if (xuid) {
    mkdir(fmt::format("{}/{:016X}", kAchDir, xuid).c_str(), 0777);
    list = UnlockFile(xuid);
  }
  if (FILE* f = std::fopen(list.c_str(), "a")) {
    std::string clean = name;
    for (char& c : clean) {
      if (c == '\t' || c == '\n' || c == '\r') c = ' ';
    }
    std::fprintf(f, "%08X\t%u\t%u\t%lld\t%s\n", title_id, achievement_id, gamerscore,
                 static_cast<long long>(std::time(nullptr)), clean.c_str());
    std::fclose(f);
  }
  XELOGI("XPS360 achievement: {:08X} #{} {}G \"{}\" (icon {} bytes)", title_id,
         achievement_id, gamerscore, name, icon_size);
  if (cvars::ps5_achievement_toast && cvars::ps5_achievement_style == 1) {
    // XPS360 trophy: the PS5's own trophy notification; the 360 toast only
    // when it cannot be sent.
    std::vector<uint8_t> icon_copy(icon, icon + (icon ? icon_size : 0));
    auto fallback = [title_id, gamerscore, name, icon_copy]() {
      if (g_overlay) {
        g_overlay->QueueToast(title_id, gamerscore, name, icon_copy.data(),
                              icon_copy.size(), false);
      }
    };
    SendTrophy(title_id, achievement_id, gamerscore, name, std::string(), false, false,
               fallback, icon, icon ? icon_size : 0);  // XPS360 tnl: the SPA's picture
    if (platinum) {
      const std::string game = g_overlay ? g_overlay->GameTitle() : std::string();
      SendTrophy(title_id, 0, 0, name, game, true, false, nullptr);
    }
    return;
  }
  if (g_overlay && cvars::ps5_achievement_toast) {
    g_overlay->QueueToast(title_id, gamerscore, name, icon, icon_size, false);
  }
}

// ui5: the Guide's touchpad gesture. XPS360 tpb (2026-11-26): the touchpad
// click HELD 0.5 s opens the Guide (while held); a quick click is the Xbox
// Back button (sent on release). Neither after a swipe (moved > 35 % of the
// pad's width within 400 ms of its start) or for the press that began with
// the Guide up (that press closed it). The bug clip is a 2 s hold (6b).
// 50 Hz on its own thread (Guide on only).
void TouchLoop() {
  __real_pthread_set_name_np(pthread_self(), "XPS360 Guide touch");
  using namespace std::chrono;
  bool was = false, touching = false, swiped = false, began_shown = false;
  bool opened_this_press = false;  // XPS360 tpb
  constexpr int kGuideHoldMs = 500;  // XPS360 tpb: hold this long = the Guide
  int x0 = 0, id0 = -1, xmax = 1919;
  steady_clock::time_point t_touch{}, t_press{};
  for (;;) {
    std::this_thread::sleep_for(milliseconds(20));
    bool click = false;
    int touches = 0, x = 0, id = 0;
    XPS360ReadTouchForUI(&click, &touches, &x, &id);
    const auto now = steady_clock::now();
    const bool valid = touches >= 1 && touches <= 2 && x < 4096;
    if (valid && x > xmax) xmax = x;
    if (valid && (!touching || id != id0)) {
      touching = true;
      id0 = id;
      x0 = x;
      t_touch = now;
      swiped = false;
    } else if (valid) {
      if (!swiped && now - t_touch <= milliseconds(400) &&
          std::abs(x - x0) * 100 > (xmax + 1) * 35) {
        swiped = true;
      }
    } else {
      touching = false;  // swiped is kept: the press may end after the finger
    }
    if (click && !was) {
      t_press = now;
      began_shown = g_overlay->guide_shown();
      opened_this_press = false;
    }
    // XPS360 tpb (2026-11-26, user's choice): HOLD the touchpad click 0.5 s =
    // the Guide (opens while still held); a quick click = the Xbox Back button.
    if (click && was && !opened_this_press && !began_shown && !swiped &&
        now - t_press >= milliseconds(kGuideHoldMs) && !g_overlay->guide_shown()) {
      opened_this_press = true;
      // XPS360 gkb: timing from here to the Guide's first frame.
      const int64_t t0 = SteadyUs();
      g_guide_release_us.store(t0);
      g_overlay->GatherDetails();
      g_guide_gather_us.store(SteadyUs() - t0);
      g_overlay->RequestOpen();
    }
    if (!click && was) {
      if (swiped) {
        XELOGI("XPS360 guide: touchpad let go after a swipe - no Back, no Guide");
        swiped = false;
      } else if (!opened_this_press && !began_shown && !g_overlay->guide_shown() &&
                 now - t_press < milliseconds(kGuideHoldMs)) {
        // XPS360 tpb: a quick click -> Back for the game. XPS360 tpb2: held
        // until the game has read it on 3 polls and 250 ms are over (was a
        // 150 ms pulse by the clock alone).
        XPS360PressBackInGame(250, "touchpad quick click");
        static int told = 0;
        if (told < 3) {
          ++told;
          XELOGI("XPS360 tpb: touchpad quick click -> Xbox Back");
        }
      }
    }
    was = click;
  }
}

}  // namespace

void Start(const Host& host) {
  xps360_achievement_hook = &OnAchievement;
  // XPS360 uifix1: the boot intro's process draws its fades with us.
  const bool intro = launcher::IntroRunning();
  if (!intro) {
    // XPS360 gset: the game's own rumble strength (its toml), and the
    // performance overlay (made whatever the Guide's options; while it is
    // off the paint's pointer stays unset and nothing of it runs).
    if (cvars::ps5_hd_haptics_intensity_game >= 0) {
      cvars::ps5_hd_haptics_intensity =
          std::clamp(int(cvars::ps5_hd_haptics_intensity_game), 0, 100);
      XELOGI("XPS360 gset: this game's rumble strength {} %",
             int(cvars::ps5_hd_haptics_intensity));
    }
    if (host.device) perfhud::Start(host.device);
  }
  if (!cvars::ps5_guide_overlay && !cvars::ps5_achievement_toast && !intro &&
      !cvars::ps5_game_keyboard) {  // XPS360 gkb
    return;
  }
  if (!host.presenter || !host.device) {
    XELOGW("XPS360 guide: no presenter / Vulkan device - overlay off");
    return;
  }
  if (cvars::ps5_achievement_style == 1 && !intro) {
    // XPS360 trophy (PS5SX2): the first toasts of a game showed no picture;
    // trophy notifications wait the game's first 5 s.
    notify::Hold(5);
    XELOGI("XPS360 trophy: achievement style PS5 trophies (system notification)");
  }
  g_overlay = new GameOverlay(host);  // lives as long as the process
  if (intro) g_overlay->StartIntro();
  g_overlay->StartThread();
  if (cvars::ps5_guide_overlay && !intro) {
    xps360_guide_input.store(1);
    std::thread(TouchLoop).detach();  // ui5
  }
  if (cvars::ps5_game_keyboard && !intro) {
    // XPS360 gkb: XamShowKeyboardUI shows ours (xam_ui.cc waits on it).
    xps360_game_keyboard_hook =
        [](const std::string& title, const std::string& description,
           const std::string& default_text, uint32_t max_chars, uint32_t flags,
           std::function<void(int, const std::string&)> answer) -> bool {
      if (!g_overlay) return false;
      GameOverlay::KbRequest req;
      req.title = title;
      req.desc = description;
      req.text = default_text;
      req.max_chars = int(std::min<uint32_t>(max_chars, 1000));
      req.flags = flags;
      req.answer = std::move(answer);
      return g_overlay->RequestKeyboard(std::move(req));
    };
  }
  XELOGI("XPS360 guide: Guide {}, pause {}, achievement toast {} (test {} s), "
         "game keyboard {}",
         cvars::ps5_guide_overlay ? "on (touchpad click)" : "off",
         cvars::ps5_guide_pause ? "on" : "off",
         cvars::ps5_achievement_toast ? "on" : "off",
         cvars::ps5_achievement_toast_test,
         cvars::ps5_game_keyboard ? "on" : "off");
}

bool GuideEnabled() { return g_overlay && cvars::ps5_guide_overlay; }

void IntroFadeOut(double seconds) {  // XPS360 uifix1
  if (g_overlay) g_overlay->IntroFadeOut(seconds);
}

void PadTick(uint16_t buttons) {
  if (!g_overlay) return;
  if (cvars::ps5_achievement_toast) {
    static int n = 0;
    if (++n % 10 == 0 && xps360::DevHooks() &&  // XPS360 rel1
        access("/data/xps360/toast.test", F_OK) == 0) {
      const std::string spec = Trim(launcher::ReadSmallFile("/data/xps360/toast.test"));
      std::remove("/data/xps360/toast.test");
      g_overlay->TestToast(spec);  // XPS360 trophy: "50", "plat"...
    }
  }
}

}  // namespace xps360::xui::overlay
