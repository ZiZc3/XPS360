/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 dashboard (ui1-ui3). See metro_home.h.                              *
 *                                                                            *
 * Pivots: home (Metro 2012 home: small tiles left, one big hero tile, small  *
 * tiles right, a bottom row; measured from ref/USER-home-layout-target.webp) *
 * - games (the game library as an NXE-style 3D cover flow, measured from     *
 * ref/USER-games-coverflow-target.webp + UI-REFERENCE.md 3b) - settings.     *
 * Pivot changes never draw two pages at once: the old page turns out first   *
 * (250 ms + 30 ms column stagger, exponential ease-in, exponent 6), then the *
 * new one turns in (350 ms + 40 ms stagger, ease-out). The library fades /   *
 * slides (240 ms out, 420 ms in, NXE launcher values). Focus grows the tile  *
 * 1.00 -> 1.075 in 160 ms. Square = game details (Metro: X Game Details).    *
 * Art comes from xui360/art (box art, 1280x720 backgrounds, catalog          *
 * details); without it: the XDBF icon on a drawn tile / case. All other art  *
 * is drawn; no Microsoft images, fonts or sounds are shipped.                *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/metro_home.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>  // XPS360 ui8: free space of a drive
#include <strings.h>      // XPS360 ui8: strcasecmp
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <dirent.h>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "third_party/stb/stb_image_write.h"
#include "third_party/stb/stb_image.h"
#include "xenia/app_ps5/dualsense_input_ps5.h"
#include "xenia/app_ps5/xps360_start.h"
#include "xenia/app_ps5/xui360/anim.h"
#include "xenia/app_ps5/xui360/assets/icons_atlas.h"
#include "xenia/app_ps5/xui360/art.h"
#include "xenia/app_ps5/xui360/canvas.h"
#include "xenia/app_ps5/xui360/haptics.h"  // XPS360 ui5
#include "xenia/app_ps5/xui360/i18n.h"     // XPS360 lang
#include "xenia/app_ps5/pad_feel_ps5.h"     // XPS360 hapt (Settings > Sound)
#include "xenia/app_ps5/xui360/options.h"  // XPS360 ui6
#include "xenia/app_ps5/xui360/trainer.h"  // XPS360 trainer
#include "xenia/app_ps5/xui360/notify.h"   // XPS360 trophy (tier pictures)
#include "xenia/app_ps5/xui360/trophy.h"   // XPS360 trophy
#include "xenia/app_ps5/xui360/profile.h"  // XPS360 ui5
#include "xenia/app_ps5/xui360/accounts.h"  // XPS360 ui9
#include "xenia/app_ps5/xui360/content.h"   // XPS360 ui9
#include "xenia/app_ps5/xui360/freespace.h"  // XPS360 uifix1
#include "xenia/app_ps5/xui360/saves.h"  // XPS360 sm
#include "xenia/app_ps5/xps360_titleinfo.h"  // XPS360 ui9 (disc version)
#include "xenia/app_ps5/xui360/renderer.h"
#include "xenia/app_ps5/xui360/sound.h"
#include "xenia/app_ps5/xui360/sysupd_screen.h"  // XPS360 sysupd
#include "xenia/app_ps5/xui360/updater.h"  // XPS360 upd
#include "xenia/app_ps5/xui360/stats.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/xps360_vclock.h"
#include "xenia/base/xps360_lang.h"  // XPS360 lang
#include "xenia/ui/vulkan/xps360_pq.h"  // XPS360 pq
#include "xenia/hid/input.h"
#include "xenia/ui/presenter.h"
#include "xenia/ui/vulkan/vulkan_presenter.h"
#include "xenia/ui/window.h"

DEFINE_double(ps5_ui_slowmo, 1.0,
              "XPS360 ui2: the new launcher's animation speed (0.1 = ten times "
              "slower, to look at curves in live.png bursts; 1 = real speed).",
              "XPS360");
DEFINE_int32(ps5_ui_art_budget_mib, 96,
             "XPS360 ui3: GPU memory for game pictures in the new launcher; "
             "the longest-unused ones are freed above it.",
             "XPS360");
DEFINE_string(ps5_ui_gamertag, "Player",
              "XPS360 ui2/ui5: the gamertag. \"Player\" (default) = the PSN "
              "online name of the console's user; anything else replaces it.",
              "XPS360");
DEFINE_int32(ps5_ui_battery_byte, -1,
             "XPS360 ui5: which byte of ScePadData holds the DualSense battery "
             "level (0-10 in its low nibble, bit 4 = charging); -1 = level "
             "unknown (the corner shows the pad without a level).",
             "XPS360");
// XPS360 ui6: the settings the list pages change (each defined where it is
// used; written to settings.toml by options::SetSetting).
// XPS360 ui7: dashboard style override for tests ("" = launcher/style.txt;
// metro / nxe / blades).
DEFINE_string(ps5_ui_style, "",
              "XPS360 ui7: dashboard style override (metro, nxe, blades); empty "
              "= the one chosen in Settings > Launcher",
              "XPS360");
DECLARE_bool(ps5_ui_haptics);
DECLARE_bool(ps5_boot_intro);
DECLARE_bool(ps5_guide_overlay);
DECLARE_bool(ps5_guide_pause);
DECLARE_bool(ps5_achievement_toast);
DECLARE_int32(ps5_achievement_style);  // XPS360 trophy (game_overlay.cc)
DECLARE_bool(ps5_notifications);       // XPS360 nt (xui360/notify.cc)
DECLARE_bool(ps5_ui_art_download);
DECLARE_bool(ps5_ui_sounds);
DECLARE_bool(ps5_update_auto_check);  // XPS360 upd (xui360/updater.cc)
DECLARE_int32(ps5_ui_volume);
DECLARE_uint32(ps5_audio_output);  // XPS360 a51 (apu/audio_out_ps5.cc)
DECLARE_int32(ps5_launcher_v2_height);
DECLARE_bool(present_letterbox);
DECLARE_int32(ps5_perf_overlay);  // XPS360 gset (xui360/perf_hud.cc)
DECLARE_bool(ps5_120hz_fps_patches);  // XPS360 120hz
extern "C" int xps360_tv_120hz_answer;  // XPS360 120hz: the TV's answer
DECLARE_bool(ps5_game_fixes);
DECLARE_bool(ps5_content_drop_install);  // XPS360 ui9 (xui360/content.cc)
DECLARE_bool(ps5_extra_pads);            // XPS360 ui9 (profile_manager.cc)
DECLARE_int32(ps5_language);             // XPS360 lang (kernel/xconfig.cc)
DECLARE_int32(ps5_ui_language);          // XPS360 lang (xui360/i18n.cc)
DECLARE_int32(ps5_region);               // XPS360 lang
DECLARE_int32(ps5_country);              // XPS360 lang
DECLARE_string(ps5_padmap);              // XPS360 ctrl (dualsense_input_ps5.cc)
bool XPS360ReadTouchForUI(bool* click, int* touches, int* x, int* id);
int32_t XPS360PadHandle();
extern "C" int scePadReadState(int32_t handle, void* data);
// XPS360 ui7: the console's time zone (libkernel) and pad information.
extern "C" int sceKernelConvertUtcToLocaltime(int64_t utc, int64_t* local, void* tz,
                                              int* dst_sec);
extern "C" int sceSystemServiceParamGetInt(int param_id, int* value);
extern "C" int scePadGetControllerInformation(int32_t handle, void* info);

extern "C" void __real_pthread_set_name_np(pthread_t thread, const char* name);

namespace xps360::xui {

namespace {

using launcher::Game;
using launcher::Image;
using Clock = std::chrono::steady_clock;
using anim::Ease;
using i18n::TF;  // XPS360 lang: text made at run time (i18n.h)

int64_t SteadyNowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             Clock::now().time_since_epoch())
      .count();
}

// XPS360 nt: games new in the list -> "<Game> added" PS5 notifications.
// launcher/known_games.txt = the keys of the last list; no file yet = this
// list is the start (the games already there send nothing). More than 3 new
// at once: one "N games added".
void NotifyNewGames(const std::vector<Game>& games) {
  struct G {
    std::string key, name;
    uint32_t tid;
    Game game;  // XPS360 nt icon: to find its title info once read
  };
  std::vector<G> list;
  for (const Game& g : games) list.push_back({g.key, g.Name(), g.title_id, g});
  std::thread([list = std::move(list)] {
    static std::mutex m;
    std::lock_guard<std::mutex> lock(m);
    const std::string file = std::string(launcher::kDir) + "/known_games.txt";
    const bool had_file = access(file.c_str(), F_OK) == 0;
    const std::string old = launcher::ReadSmallFile(file);
    std::vector<std::string> known;
    for (size_t at = 0; at < old.size();) {
      size_t nl = old.find('\n', at);
      if (nl == std::string::npos) nl = old.size();
      if (nl > at) known.push_back(old.substr(at, nl - at));
      at = nl + 1;
    }
    std::vector<const G*> fresh;
    std::string now;
    for (const G& g : list) {
      now += g.key + "\n";
      if (had_file && std::find(known.begin(), known.end(), g.key) == known.end()) {
        fresh.push_back(&g);
      }
    }
    if (now != old) launcher::WriteSmallFile(file, now);
    if (!had_file) {
      XELOGI("XPS360 nt: {} games known (first list, no notification)", list.size());
      return;
    }
    if (fresh.size() > 3) {
      notify::Event(TF("{} games added", fresh.size()));
    } else {
      for (const G* g : fresh) {
        // XPS360 nt icon: a new game has no title id yet - the title reader
        // (ReadTitles) reads it from the disc just after this list, writes
        // icons/<TID>.png, then titles.txt. Wait for that (max 60 s) so the
        // toast shows the game's own icon and name, not the app's.
        uint32_t tid = g->tid;
        std::string name = g->name;
        for (int i = 0; !tid && i < 120; ++i) {
          launcher::TitleCache cache;
          cache.Load();
          launcher::TitleCache::Row row;
          if (cache.Find(g->game, row) && row.title_id) {
            tid = row.title_id;
            if (!row.name.empty()) name = row.name;
            break;
          }
          usleep(500 * 1000);
        }
        XELOGI("XPS360 nt: {} added, title {:08X}, icon {}", name, tid,
               notify::GameIcon(tid));
        notify::Event(TF("{} added", name), "", notify::GameIcon(tid));
      }
    }
  }).detach();
}

// XPS360 ui7: the console's time zone. The PS5 libc's localtime is UTC; the
// status thread asks the kernel for the offset (every 5 s) and every clock /
// date in the dashboard uses it.
std::atomic<int64_t> g_tz_offset_s{0};
std::tm LocalTm(int64_t utc) {
  const std::time_t tt = std::time_t(utc + g_tz_offset_s.load(std::memory_order_relaxed));
  std::tm out{};
  gmtime_r(&tt, &out);
  return out;
}

// XPS360 ui7: search text -> a key (lower case, letters and digits, single
// spaces) and how a name matches it: 0 starts with it, 1 every typed word
// starts a word of the name, 2 inside it, -1 no match.
std::string SearchKey(const std::string& s) {
  std::string out;
  bool space = true;
  for (unsigned char c : s) {
    if (c >= 0x80 || std::isalnum(c)) {
      out += char(std::tolower(c));
      space = false;
    } else if (!space) {
      out += ' ';
      space = true;
    }
  }
  while (!out.empty() && out.back() == ' ') out.pop_back();
  return out;
}
int SearchRank(const std::string& name, const std::string& want) {
  if (want.empty()) return 0;
  if (name.compare(0, want.size(), want) == 0) return 0;
  bool all = true;
  size_t i = 0;
  while (i < want.size()) {
    size_t j = want.find(' ', i);
    if (j == std::string::npos) j = want.size();
    const std::string w = want.substr(i, j - i);
    if (name.compare(0, w.size(), w) != 0 && name.find(" " + w) == std::string::npos) {
      all = false;
      break;
    }
    i = j + 1;
  }
  if (all) return 1;
  return name.find(want) != std::string::npos ? 2 : -1;
}

Color Mix(Color a, Color b, float t) {
  Color c;
  c.r = uint8_t(a.r + (b.r - a.r) * t);
  c.g = uint8_t(a.g + (b.g - a.g) * t);
  c.b = uint8_t(a.b + (b.b - a.b) * t);
  c.a = uint8_t(a.a + (b.a - a.a) * t);
  return c;
}

// ------------------------------------------------------------ theme data
// Metro 2012 (V2) home, measured at 1280x720 (755x425 target x 1.695 and
// UI-REFERENCE.md 4.1-4.10). Kept apart from the drawing (themes later).
struct MetroTheme {
  float bg_y[6] = {0, 180, 300, 420, 540, 720};
  Color bg_c[6] = {Color::Hex(0x48494B), Color::Hex(0x656565),
                   Color::Hex(0x848485), Color::Hex(0xA7A7A8),
                   Color::Hex(0xB2B2B2), Color::Hex(0x989899)};
  // Header: words from the grid's left edge, baseline 152, Light 36.
  float pivot_x = 231, pivot_baseline = 152, pivot_size = 36, pivot_gap = 37;
  Color pivot_active = Color::Hex(0xFFFFFF);
  Color pivot_inactive = Color::Hex(0xB4B4B6);
  Color text_shadow = Color::Hex(0x000000, 0.35f);
  // Home grid: columns 231-402 | 407-869 (hero) | 874-1046, rows
  // 183-310 | 315-443 | 448-576; 5 px gaps.
  float col_x[3] = {231, 407, 874}, col_w[3] = {171, 462, 172};
  float row_y[3] = {183, 315, 448}, row_h = 127;
  float wide_x[2] = {407, 640}, wide_w = 229;
  Color tile = Color::Hex(0x108710);
  Color peek_tile = Color::Hex(0x2E9A2E);
  float peek_x = 1209, peek_alpha = 0.62f;
  // The search tab at the left edge (x 0-56, y 302-361).
  float search_y = 302, search_w = 56, search_h = 59;
  // Settings pivot: square tiles 4 x 2.
  float set_x = 231, set_y = 183, set_w = 150, set_h = 150, set_gap = 5;
  // Focus (4.3, V2).
  float focus_scale = 1.075f;
  double focus_grow_s = 0.16, focus_shrink_s = 0.12;
  float shadow_dx = 4, shadow_dy = 6, shadow_sigma = 7;
  Color shadow = Color::Hex(0x000000, 0.55f);
  float sheen = 0.25f;
  // Labels: white, bottom-left, inset 9, baseline 10 above the bottom.
  float label_size = 19, label_inset = 9, label_baseline = 10;
  Color label = Color::Hex(0xFFFFFF);
  // Motion (4.11 / WP Toolkit turnstile), strictly one page at a time.
  double turn_in_s = 0.35, turn_out_s = 0.25;
  double stagger_in_s = 0.04, stagger_out_s = 0.03;
  float turn_in_deg = 80, turn_out_deg = 50, turn_depth = 2000;
  double page_open_s = 0.30, page_close_s = 0.22;
  // Prompts bottom-left (93-175, y 660); profile picture top-right.
  float hint_x = 104, hint_y = 660, hint_r = 11;
  float profile_pic_x = 1155, profile_pic_y = 39, profile_pic = 31;
};

// NXE-style game library (cover flow). UI-REFERENCE.md 3b + the target.
struct LibraryTheme {
  float sky_y[5] = {0, 120, 260, 360, 430};
  Color sky_c[5] = {Color::Hex(0x1E4A08), Color::Hex(0x3F7A10),
                    Color::Hex(0x8CC43A), Color::Hex(0xD3EDA8),
                    Color::Hex(0xEEF8E2)};
  float floor_left = 412, floor_right = 384;  // the horizon tilts up right
  Color floor_top = Color::Hex(0xDCE8EC), floor_bottom = Color::Hex(0x4E5A60);
  // Measured on ref/USER-games-coverflow-target.webp (640x360 x 2): the
  // covers stand on one centre line (y ~395) and abut; further ones get
  // narrower faster than shorter (they are turned), 15 reach the right
  // edge. Focused cover: x 93, 263 x 360 (box art 219:300 x 1.2).
  float x0 = 93, centre_y = 395, card_w = 263, card_h = 360, cover_gap = 2;
  static constexpr int kCovers = 15;
  // ui5 (user): the far covers kept only a strip of their face ("cut in
  // half"): every cover now keeps >= 62 % of its width at its height (the
  // whole face, squeezed like a turned case), and the row still reaches the
  // right edge (about 9 covers instead of 13).
  float wscale[kCovers] = {1.0f, 0.88f, 0.64f, 0.50f, 0.403f, 0.372f, 0.347f,
                           0.322f, 0.304f, 0.285f, 0.267f, 0.254f, 0.242f,
                           0.229f, 0.217f};
  float hscale[kCovers] = {1.0f, 0.90f, 0.81f, 0.73f, 0.65f, 0.60f, 0.56f, 0.52f,
                           0.49f, 0.46f, 0.43f, 0.41f, 0.39f, 0.37f, 0.35f};
  float reflection = 0.20f;   // opacity, fading over 35 % of the height
  float title_x = 93, title_baseline = 190, title_size = 34;
  // ui4: 22 under the focused cover as on the target; the old grey
  // (0x6E7E82) was the floor's own colour there, so the count was invisible.
  float counter_baseline = 598;
  Color counter = Color::Hex(0x3C464B), counter_name = Color::Hex(0xFFFFFF);
  double enter_s = 0.42, leave_s = 0.24;
  float enter_dx = 35, leave_dx = -90;
};

enum Pivot { kHome, kGames, kSettings, kPivots };
const char* const kPivotNames[kPivots] = {"home", "games", "settings"};
enum HomeTile {
  kPlay, kPins, kRecent, kHero, kWideA, kWideB, kMyGames, kSettingsTile,
  kAddGames, kHomeTiles
};
// XPS360 ctrl: Resolution's rows went to Display; Controller took its tile.
const char* const kSettingNames[8] = {"Display", "Controller", "Sound",
                                      "Profile", "Storage",    "Launcher",
                                      "System",  "About"};

struct Item {
  float x, y, w, h;
};

struct Update {
  uint32_t generation;
  size_t index;
  uint32_t title_id;
  std::string name;
  Image icon;
};

class MetroHome final : public launcher::View {
 public:
  MetroHome(xe::ui::Window* window, xe::ui::Presenter* presenter,
            xe::ui::vulkan::VulkanDevice* device, uint32_t height)
      : presenter_(presenter), device_(device), height_(height & ~1u) {
    width_ = (height_ * 16 / 9 + 1) & ~1u;
    pad_ = std::make_unique<xe::hid::ps5::DualSenseInputDriver>(window, 0);
    pad_->Setup();
    pad_->UseButtonMap(false);  // XPS360 ctrl: menus read the pad as it is
    for (int p = 0; p < kPivots; ++p) lit_[p].Set(p == kHome ? 1.0f : 0.0f);
    covers_.hz = 2.8f;
  }

  void StartThread() {
    std::thread([this] { FrameLoop(); }).detach();
  }

  // ------------------------------------------------------------ View
  void SetGames(std::vector<Game> games, const std::string& select_key,
                uint32_t generation, const std::string& scan_error) override {
    std::lock_guard<std::mutex> lock(updates_mutex_);
    pending_games_ = std::move(games);
    pending_key_ = select_key;
    pending_generation_ = generation;
    pending_error_ = scan_error;
    has_pending_ = true;
  }
  void PostTitleInfo(uint32_t generation, size_t index, uint32_t title_id,
                     std::string name, Image icon) override {
    std::lock_guard<std::mutex> lock(updates_mutex_);
    updates_.push_back(
        {generation, index, title_id, std::move(name), std::move(icon)});
  }
  std::string TakeLaunch() override {
    std::lock_guard<std::mutex> lock(launch_mutex_);
    std::string key = launch_key_;
    launch_key_.clear();
    return key;
  }
  int64_t IdleMs() const override {
    return SteadyNowMs() - last_input_ms_.load();
  }
  std::string SelectedKey() override {
    std::lock_guard<std::mutex> lock(launch_mutex_);
    return selected_key_;
  }
  bool Browsing() override {
    std::lock_guard<std::mutex> lock(launch_mutex_);
    // ui8: not while Add Games is open (no prepare restart under it).
    return state_ == State::kBrowse && !br_open_.load();
  }
  void LaunchFailed(const std::string& why) override {
    std::lock_guard<std::mutex> lock(launch_mutex_);
    error_ = why;
    state_ = State::kError;
  }
  void WriteLive() override;
  void WriteLiveFrames();

 private:
  enum class State { kBrowse, kStarting, kError };
  struct ArtTex {
    TextureId id = kAnyTexture;
    int w = 0, h = 0;
    uint64_t bytes = 0, used = 0;
    double arrived = 0;
  };

  void FrameLoop();
  void ApplyUpdates();
  void UpdateArt();
  void PrefetchArt();  // XPS360 go3: the focused game's neighbours' art
  void HandleInput(float dt);
  void Activate();
  void StartGame(int index);
  void SetFocus(int pivot, int item);
  void SetGameFocus(int game, bool sound);
  void GoPivot(int pivot, int dir, bool from_edge);
  void MoveFocus(int dx, int dy);
  std::vector<Item> Items(int pivot) const;
  // Home tiles that show a game: which one (-1 = a system tile).
  int HomeGame(int tile) const;
  // How long the page |pivot| takes to leave.
  double OutLength(int pivot) const;
  void OpenDetails(int game);

  void Draw(DrawList& list);
  void DrawHeader(Canvas& cv, float opacity);
  void DrawMetroPage(Canvas& cv, int pivot, int mode, double t0, int dir);
  void DrawTile(Canvas& cv, int pivot, int index, const Item& b, float amount);
  void DrawHomeTile(Canvas& cv, int tile, const Item& b);
  void DrawSystemIcon(Canvas& cv, int which, float cx, float cy, float size = 48);
  void DrawPeekAndSearch(Canvas& cv, float opacity);
  void DrawLibraryBackground(Canvas& cv, float opacity);
  void DrawLibrary(Canvas& cv, float opacity, float dx, float scale);
  void DrawCover(Canvas& cv, int game, float x, float y, float w, float h,
                 float opacity);
  void DrawGeneratedCase(Canvas& cv, int game, float x, float y, float w,
                         float h, float k);
  void DrawDetails(Canvas& cv, float e);
  void DrawFooter(Canvas& cv);
  void DrawProfile(Canvas& cv);
  // ui5
  void DrawStatus(Canvas& cv, float right_x);
  void DrawHero(Canvas& cv, const Item& b);
  void DrawThemePage(Canvas& cv, float e);
  void DrawBackground(Canvas& cv, int theme, float opacity);
  void UpdateProfile();
  void LoadThemes();
  void UpdateThemes();
  void Feedback(sound::Cue cue);
  int HeroGame() const;
  // ui7: Metro's living hero rotates; NXE / Blades show the Play game.
  int HeroFor() const { return style_ == kStyleMetro ? HeroGame() : play_index_; }
  void StatusLoop();
  void DrawPicture(Canvas& cv, TextureId tex, const ArtTex* at, float x,
                   float y, float w, float h, float opacity,
                   bool whole = false);

  // ------------------------------------------------------------ ui6
  // List pages (Settings > *, Game Options, Achievements), pop-ups (pin
  // menu, sort, confirmations), pins / recent / sort of the library.
  // metro_pages.inc.
  struct Row {
    enum Kind { kHeader, kInfo, kToggle, kChoice, kAction };
    Kind kind = kInfo;
    std::string label, value, help, sub;
    bool on = false, tall = false, dim = false;
    int choice = 0;
    std::vector<std::string> choices;
    std::vector<std::string> choice_help;  // a line per choice (optional)
    // Toggle / choice: after the value changed. Action: on Cross.
    std::function<void(Row&)> act;
    TextureId tex = kAnyTexture;  // a picture at the left
    int icon = -1;                // else an atlas icon
    uint32_t tag = 0;             // achievement id (its picture arriving)
    // XPS360 sm: takes the picture queued with its tag (any icon); >= 0 = a
    // size bar (0-1) under the value at the right.
    bool pic = false;
    float bar = -1.0f;
    // XPS360 trophy: a tier trophy left of the value (0-3), or the four
    // tier counts at the right (counts = true).
    int trophy = -1;
    bool tier_pic = false;  // the tier's picture at the left
    bool counts = false;
    trophy::Counts tcounts;
  };
  enum class PageKind {
    kGameOptions, kAchievements, kDisplay,
    kController,  // XPS360 ctrl: was Resolution (its rows are in Display)
    kSound, kProfile, kStorage, kLauncher, kSystem, kAbout,
    kBrowser,  // ui8: Add Games (metro_browser.inc draws it)
    kPadFeel   // XPS360 ctrl: Controller > Rumble and triggers
  };
  struct Page {
    uint32_t id = 0;
    PageKind kind = PageKind::kAbout;
    int game = -1;
    std::string title, subtitle;
    std::vector<Row> rows;
    int focus = 0;
    float scroll = 0, scroll_to = 0;
    double t0 = 0, last_draw = 0;
    bool closing = false, loading = false;
    std::vector<TextureId> textures;  // freed when the page closes
  };
  struct Popup {
    std::string title, text;
    struct Item {
      std::string label;
      bool enabled = true;
      std::function<void()> act;
    };
    std::vector<Item> items;
    int focus = 0;
    double t0 = 0;
    bool closing = false;
    // XPS360 tpack: >= 0 = a 360-style progress bar under the text (the
    // System Update screen's), bar = the shown fraction (eased).
    float progress = -1, bar = 0;
    // XPS360 upd: a list of lines under the text (release notes), and the
    // pop-up's width.
    std::vector<std::string> notes;
    float width = 520;
  };
  struct PageRows {
    uint32_t id;
    std::vector<Row> rows;
    std::string subtitle;
  };
  struct PendingIcon {
    uint32_t page = 0, tag = 0;
    Image img;
  };
  struct PageMessage {
    std::string title, text;
    bool refresh = false;
  };
  void OpenPage(PageKind kind, int game);
  void BuildPage(uint32_t id, PageKind kind, int game);
  void RebuildTop();
  void ApplyPageUpdates();
  void ClosePage();
  void PageInput(uint16_t buttons, uint16_t pressed, int lx, int ly, float dt,
                 bool go_pressed);
  void PopupInput(uint16_t pressed, int lx, int ly, bool go_pressed);
  void DrawPage(Canvas& cv, Page& p, float e);
  void DrawPopup(Canvas& cv, float e);
  void ShowPopup(Popup p);
  void ShowMessage(const std::string& title, const std::string& text);
  // XPS360 lerr: launcher/launch_error.txt (written by a game that could not
  // start): shown once, then removed.
  void ShowLaunchError() {
    const std::string path = std::string(launcher::kDir) + "/launch_error.txt";
    const std::string text = launcher::ReadSmallFile(path);
    if (text.empty()) return;
    std::remove(path.c_str());
    std::vector<std::string> f;
    size_t at = 0;
    while (at < text.size()) {
      size_t nl = text.find('\n', at);
      if (nl == std::string::npos) nl = text.size();
      f.push_back(text.substr(at, nl - at));
      at = nl + 1;
    }
    if (f.size() < 4) return;
    const std::string& kind = f[0];
    const std::string& path_in = f[1];
    const std::string name = launcher::CleanName(
        path_in.substr(path_in.find_last_of('/') == std::string::npos
                           ? 0
                           : path_in.find_last_of('/') + 1));
    XELOGI("XPS360 lerr: shown - {} ({})", kind, path_in);
    if (kind == "missing") {
      ShowMessage("Game not found",
                  TF("{} is not at {} any more. Remove it in Game Options, or add it "
                     "again from Add Games.",
                     name, path_in));
    } else if (kind == "drive") {
      ShowMessage("Drive not connected",
                  TF("{} is on {} ({}). Connect that drive, then start the game again.",
                     name, f[2], path_in));
    } else {
      ShowMessage("The game could not start",
                  TF("{} could not be started (error {}). The game file may be "
                     "damaged or in a format XPS360 can't read.",
                     name, f[3]));
    }
  }
  void PinMenu(int game);
  void SortMenu();
  bool IsPinned(int game) const;
  void SetLibMode(int mode);
  void RebuildOrder(int keep_game);
  int FocusGame() const;  // the library's focused game (index in games_)
  void DetailsActivate();
  // ------------------------------------------------------------ ctrl
  // XPS360 ctrl: Settings > Controller (the button map page) and the search
  // tab on home (metro_controller.inc).
  struct CtrlPage {
    int game = -1;                    // -1 = all games
    std::string file, title;          // the game's toml, its name
    bool own = false;                 // the game has its own map
    xps360::padmap::Map map = xps360::padmap::Default();  // shown
    xps360::padmap::Map all = xps360::padmap::Default();  // all games'
    int focus = 0;                    // an Xb, or 100 + a bottom button
    bool capture = false, released = false;
    double capture_t0 = -100, done_t0 = -100, focus_t0 = 0;
    int done_xb = -1;                 // -2 = all (reset)
    uint32_t live = 0;                // Xbox inputs pressed now
    int held = 0;
    float repeat = 0;
  };
  CtrlPage ctrl_;
  void CtrlLoad(int game);
  void CtrlSave();
  void CtrlInput(uint16_t buttons, uint16_t pressed, int lx, int ly, float dt,
                 bool go_pressed);
  void DrawController(Canvas& cv, Page& p, float e);
  void DrawPadOutline(Canvas& cv, float cx, float cy, uint32_t lit, int focus,
                      float pulse);
  void DrawPsSource(Canvas& cv, int src, float cx, float cy, float size, float alpha);
  bool search_focus_ = false;  // the search tab at home's left edge
  int search_back_ = 0;        // the tile it came from
  double search_t0_ = -100;
  bool search_pending_ = false;  // open the keyboard once the games are in
  void SearchFromHome();
  std::vector<std::unique_ptr<Page>> pages_;
  // XPS360 bg: one backdrop system for everything over the pivots (Game
  // Info, the list pages, the theme page; metro_pages.inc). A backdrop = the
  // game's dimmed art (game pages) or the wallpaper dimmed; pages draw none of
  // their own. It is drawn only where it changes (cross-fade); a page over the
  // same backdrop fades the content under it out instead.
  enum : int { kBdGame = 1, kBdWall = 2 };
  struct Backdrop {
    int type = kBdWall;
    int arg = -1;     // game index / theme
    float dim = 0.5f;  // kBdWall: the black over the wallpaper
    bool operator==(const Backdrop& o) const {
      return type == o.type && arg == o.arg && (type == kBdGame || dim == o.dim);
    }
  };
  Backdrop PageBackdrop(const Page& p) const;
  void DrawBackdrop(Canvas& cv, const Backdrop& b, float e);
  void DrawOverlays(Canvas& cv);
  bool DetailsCovers() const;  // Game Info fully open (the pivots hidden)
  std::unique_ptr<Popup> popup_;
  // ------------------------------------------------------------ ui8
  // Add Games: the console's drives and folders (metro_browser.inc).
  struct BrowserRow {
    enum Kind { kDrive, kUsb, kExt, kFolder, kGame };
    Kind kind = kFolder;
    std::string path, label, value;
    launcher::PathInfo info;
    bool in_library = false;
  };
  struct BrowserList {
    uint32_t serial = 0;
    std::string dir, select, error;
    std::vector<BrowserRow> rows;
  };
  std::atomic<bool> br_open_{false};
  std::string br_dir_, br_last_dir_, br_last_select_;
  std::vector<BrowserRow> br_rows_;
  std::string br_error_;
  int br_focus_ = 0, br_nav_dir_ = 0;
  float br_scroll_ = 0, br_scroll_to_ = 0;
  double br_nav_t0_ = -100, br_req_t0_ = -100, br_last_draw_ = 0;
  uint32_t br_serial_ = 0;
  bool br_waiting_ = false;
  std::mutex br_mutex_;
  std::vector<BrowserList> br_incoming_;
  std::atomic<bool> br_scanning_{false}, br_stop_{false};
  std::atomic<int> br_found_{0};
  std::string br_scan_dir_;
  std::vector<std::string> br_added_;  // br_mutex_: library paths just added
  size_t br_added_seen_ = 0;
  void OpenBrowser();
  void BrowserGo(const std::string& dir, const std::string& select, int nav_dir);
  void BrowserUp();
  void BrowserTick();
  void BrowserPick(const BrowserRow& row);
  void BrowserScan(const std::string& dir);
  void BrowserInput(uint16_t buttons, uint16_t pressed, int lx, int ly, float dt,
                    bool go_pressed);
  void DrawBrowser(Canvas& cv, Page& p, float e);
  void RemoveFromLibraryMenu(int game);
  uint32_t page_serial_ = 0;
  std::mutex page_mutex_;
  std::vector<PageRows> page_rows_;
  std::vector<PendingIcon> page_icons_;
  std::vector<PageMessage> page_messages_;
  int page_vdir_ = 0, page_hdir_ = 0, popup_vdir_ = 0;
  float page_repeat_ = 0;
  bool trig_l_ = false, trig_r_ = false, page_lt_ = true, page_rt_ = true;
  // The library: order_ = the games shown (indices into games_), focus_
  // [kGames] a position in it. lib_mode_ 0 all, 1 My Pins, 2 Recent;
  // sort_ 0 by name, 1 by last played (launcher/sort.txt).
  std::vector<int> order_;
  int lib_mode_ = 0, sort_ = 0;
  std::vector<std::string> pins_;
  int details_btn_ = 0;  // Play, Game Options, Achievements
  // ------------------------------------------------------------ ui9
  // DLC + title updates, the Install from... picker, profiles + players, the
  // keyboard's text mode (metro_content.inc).
  bool Ui9BuildPage(uint32_t id, PageKind kind, int game);
  // XPS360 lang: language / region rows + the country picker (metro_lang.inc).
  void LangRows(std::vector<Row>& rows, const std::string& file);
  bool LangBuildPage(uint32_t id, PageKind kind, int game);
  // XPS360 pq: the Picture rows (metro_picture.inc).
  void PictureRows(std::vector<Row>& rows, const std::string& file);
  // XPS360 trainer: Patches & DLCs > Cheats (metro_trainer.inc).
  void TrainerRows(std::vector<Row>& rows, const Game& g, const std::string& file);
  // XPS360 tpack: Settings > System > "Download Trainers Pack" (the pop-up
  // with the progress bar; metro_trainer.inc).
  void TrainerPackRow(std::vector<Row>& rows);
  void TrainerPackStart();
  void TrainerPackTick();
  bool tpack_watch_ = false;
  // XPS360 upd: Settings > System > Updates, the update dialog, the start-up
  // check's toast (metro_update.inc).
  void UpdateRows(std::vector<Row>& rows);
  void UpdateDialog();
  void UpdateProgressPopup();
  void UpdateTick();
  void RebuildSystemPages();
  void DrawUpdateToast(Canvas& cv);
  int upd_last_stage_ = -1;
  bool upd_watch_ = false, upd_user_check_ = false;
  double upd_toast_t0_ = -100, upd_restart_at_ = -1, upd_rate_t_ = 0, upd_rate_ = 0;
  int64_t upd_rate_bytes_ = 0;
  std::string upd_toast_text_;
  void Ui9OpenPage(int kind, int game, const std::string& title, const std::string& arg);
  void Ui9Tick();
  void Ui9Post(std::function<void()> task);
  void Ui9Refresh(int kind);
  void BuildContentPage(uint32_t id, int game);
  void ContentItemMenu(uint32_t tid, const content::Installed& it);
  bool Ui9Delete(const content::Installed& it);
  void BuildPickerPage(uint32_t id, int game);
  void InstallPicked(int game, const std::string& path, bool replace);
  void Ui9BeforeStart(int index);
  bool Ui9StartReady() const;
  void BuildProfilePage(uint32_t id);
  void ProfileMenu(uint64_t xuid, const std::string& tag);
  void OpenTextKeyboard(const std::string& title, const std::string& text, int max_len,
                        std::function<void(const std::string&)> done);
  void CloseTextKeyboard(bool ok);
  // ------------------------------------------------------------ sm
  // XPS360 sm: the save manager (metro_saves.inc, data in saves.h).
  bool SavesBuildPage(uint32_t id, PageKind kind, int game);
  // XPS360 cov: Game Options > Cover art + its picture picker (metro_cover.inc).
  void CoverRows(std::vector<Row>& rows, const Game& g, int gi);
  bool CoverBuildPage(uint32_t id, PageKind kind, int game);
  void CoverChanged(uint32_t tid);
  std::string SavesArg(uint32_t id);
  void SavesOpen(uint32_t title_id, int game, const std::string& title);
  void SavesRefresh();
  void SaveMenu(const saves::Save& s, const std::vector<saves::Drive>& drives,
                size_t backups, const std::string& game, const std::string& tag);
  void BackupMenu(const saves::Save& b, bool on_console);
  void SaveWork(const std::string& title, const std::string& done_title,
                std::function<bool(std::string*)> work);
  std::vector<std::function<void()>> ui9_tasks_;  // page_mutex_
  std::map<uint32_t, std::string> ui9_page_arg_;   // page_mutex_: picker folders
  std::string ui9_next_arg_;                       // page_mutex_
  std::atomic<int> ui9_install_permille_{-1};
  std::atomic<uint64_t> ui9_install_done_{0}, ui9_install_total_{0};
  std::string ui9_install_name_;
  int kb_mode_ = 0;  // 0 = search (ui7), 1 = text (ui9)
  std::string kb_text_, kb_title_;
  int kb_max_ = 32;
  bool kb_caps_ = false;
  std::function<void(const std::string&)> kb_done_;
  std::string player_tag_;  // player 1's profile gamertag ("" = none)

  TextureId Art(int game, art::Kind kind, const ArtTex** info = nullptr);
  // ui3: the real dashboard art the System Update screen unpacked on the
  // console (launcher/dash/), when it is there; else our own drawn look.
  struct DashPic {
    TextureId id = kAnyTexture;
    int w = 0, h = 0;
  };
  DashPic LoadDash(const char* rel);
  DashPic dash_wall_, dash_orb_, dash_sphere_, dash_box_;

  // ------------------------------------------------------------ ui7
  // metro_styles.inc: search keyboard, NXE / Blades styles, parallax.
  enum { kStyleMetro = 0, kStyleNxe = 1, kStyleBlades = 2 };
  int style_ = kStyleMetro;
  double style_t0_ = -100;
  void LoadStyle();
  void SetStyle(int style, bool save);
  std::vector<int> RowTiles(int pivot) const;
  int RowIndex(int pivot) const;
  void StyleMove(int dx, int dy);
  std::string TileLabel(int pivot, int tile) const;
  int TileIcon(int pivot, int tile) const;
  void DrawNxe(Canvas& cv);
  void DrawNxeChannels(Canvas& cv, float opacity);
  void DrawNxeRow(Canvas& cv, int pivot, float opacity);
  void DrawNxeCard(Canvas& cv, int pivot, int tile, float x, float y, float w, float h,
                   float a);
  void DrawBlades(Canvas& cv);
  void DrawBladeTab(Canvas& cv, int i, float x, float y, float w, float h);
  void DrawBladeFace(Canvas& cv, int i, float x, float y, float w, float h);
  void DrawBladeContent(Canvas& cv, int i, float x, float y, float w, float h);
  anim::Spring row_[kPivots];  // NXE card row position per channel
  anim::Spring chan_;          // NXE channel list position
  anim::Tween blade_;          // Blades: the open blade (fractional = turning)
  float footer_x_ = -1;        // Blades: prompts start inside the blade
  bool kb_open_ = false, kb_closing_ = false;
  double kb_t0_ = -100;
  float kb_e_ = 0;  // how open (this frame)
  int kb_row_ = 1, kb_col_ = 0, kb_held_ = -1;
  float kb_repeat_ = 0;
  bool kb_rt_ = true;
  std::string search_;
  int search_from_ = -1;
  void OpenKeyboard();
  void CloseKeyboard(bool keep);
  void SearchChanged();
  void KeyboardInput(uint16_t buttons, uint16_t pressed, int lx, int ly, float dt,
                     bool go_pressed);
  void DrawKeyboard(Canvas& cv, float e);
  Canvas::Xform KeyboardXform() const;
  void DrawCoverTurned(Canvas& cv, int game, float x, float y, float w, float h,
                       float screen_w, float opacity);
  struct Layer {
    int depth = 0, panel = 1;
    DashPic pic;
  };
  struct LayerImage {
    uint32_t serial;
    int depth, panel;
    Image img;
  };
  std::vector<Layer> layers_;
  int layers_theme_ = -1;
  std::atomic<uint32_t> layers_serial_{0};
  std::vector<LayerImage> layers_decoded_;  // theme_mutex_
  anim::Spring parallax_;
  void RequestLayers(int theme);
  void DrawLayers(Canvas& cv, int theme, float opacity, float bottom_y);
  // ui5: profile corner, themes, status corner, hero.
  TextureId avatar_tex_ = kAnyTexture;
  bool avatar_round_ = false;  // transparent corners (PSN avatars are discs)
  std::string gamertag_ = "Player";
  uint32_t gamerscore_ = 0;
  // XPS360 trophy: the console's own tier pictures (notify::TierPicture),
  // made once in trophy style; kAnyTexture = trophy.h's drawn shape.
  TextureId tier_tex_[4] = {kAnyTexture, kAnyTexture, kAnyTexture, kAnyTexture};
  int tier_state_ = 0;  // 0 not asked / again, 1 loading, 2 done
  int tier_tries_ = 0;
  double tier_retry_at_ = 0;
  std::vector<uint8_t> tier_px_[4];  // under page_mutex_ until made
  bool tier_px_ready_ = false;       // under page_mutex_
  trophy::Counts profile_trophies_;  // player 1's, every game
  void TrophyTick();
  void DrawTier(Canvas& cv, float cx, float cy, float size, int tier);
  double profile_checked_ = -100;
  bool profile_loaded_ = false;
  struct Theme {
    const char* name;
    const char* file;  // under dash/themes; null = the Metro grey studio
    DashPic pic;
  };
  std::vector<Theme> themes_;
  int wall_ = 0;         // ui5: chosen theme (launcher/theme.txt)
  int theme_focus_ = 0;  // on the theme page
  bool theme_page_ = false, theme_closing_ = false;
  double theme_t0_ = -100, theme_changed_t0_ = -100;
  int theme_prev_ = 0;   // background crossfade from
  std::mutex theme_mutex_;
  std::vector<std::pair<int, Image>> theme_decoded_;
  std::atomic<int> net_state_{-1};  // -1 unknown, 0 offline, 1 online
  std::atomic<int> battery_{-1};    // 0-10, -1 unknown
  std::atomic<bool> charging_{false};
  std::vector<int> hero_games_;     // up to 3 with a background (last first)
  profile::GameAchievements details_ach_;
  int details_ach_game_ = -1;
  double details_ach_t_ = -100;
  double hero_t0_ = 0;
  // The name shown everywhere: the catalog title when known, else XDBF.
  std::string Title(int game) const {
    if (game < 0 || game >= int(games_.size())) return {};
    if (games_[game].title_id) {
      const art::Meta m = art::GetMeta(games_[game].title_id);
      if (!m.title.empty()) return m.title;
    }
    return games_[game].Name();
  }
  const Game* PlayGame() const {
    return play_index_ >= 0 && play_index_ < int(games_.size())
               ? &games_[play_index_]
               : nullptr;
  }
  float Grow(int pivot, int item) const {
    return item >= 0 && item < int(grow_[pivot].size())
               ? grow_[pivot][item].Value(now_)
               : 0.0f;
  }

  xe::ui::Presenter* presenter_;
  xe::ui::vulkan::VulkanDevice* device_;
  uint32_t width_, height_;
  std::unique_ptr<xe::hid::ps5::DualSenseInputDriver> pad_;
  std::unique_ptr<Renderer> renderer_;
  MetroTheme theme_;
  LibraryTheme lib_;

  // Frame thread only.
  anim::Clock clock_;
  double now_ = 0;
  // XPS360 lang: the App language picker's choice, applied once the picker
  // has been still for a moment (applying every step flipped the layout to
  // and from right to left under the stepping, and Left / Right with it).
  int pending_ui_lang_ = -1;
  bool input_swapped_ = false;  // Left / Right swapped last frame (RTL)
  double pending_ui_lang_t_ = 0;
  void ApplyPendingUiLanguage(bool now);
  std::atomic<double> now_shared_{0};
  std::vector<Game> games_;
  std::vector<TextureId> icons_;
  uint32_t generation_ = 0;
  std::string scan_error_;
  int play_index_ = -1;
  std::vector<int> recent_;  // games by last played (stats), newest first
  int pivot_ = kHome;
  int focus_[kPivots] = {kHero, 0, 0};
  std::vector<anim::Tween> grow_[kPivots];
  anim::Tween lit_[kPivots];
  anim::Spring covers_;  // library position (game index)
  struct Transition {
    int from = -1, to = -1, dir = 0;
    double t0 = -100, in_at = 0;  // in_at: when the new page starts
  } tr_;
  int held_dir_ = 0;
  float repeat_in_ = 0;
  uint16_t buttons_was_ = 0;
  bool lt_was_ = true, rt_was_ = true;  // ui4: L2 / R2 edges (held at start = ignored)
  bool start_released_ = false;
  double state_since_ = 0;
  State drawn_state_ = State::kBrowse;
  std::map<std::pair<uint32_t, int>, ArtTex> art_tex_;
  uint64_t frame_no_ = 0;
  uint64_t art_bytes_ = 0;
  bool titles_dirty_ = false;
  int shown_page_ = kHome;
  int details_ = -1;
  double details_t0_ = -100;
  bool details_closing_ = false;
  std::string start_key_;
  int start_pivot_ = -1, start_item_ = -1;
  double start_t0_ = 0;
  bool start_published_ = false;

  std::mutex updates_mutex_;
  bool has_pending_ = false;
  std::vector<Game> pending_games_;
  std::string pending_key_;
  uint32_t pending_generation_ = 0;
  std::string pending_error_;
  std::vector<Update> updates_;

  std::mutex launch_mutex_;
  State state_ = State::kBrowse;
  std::string launch_key_, starting_name_, error_, selected_key_;
  std::atomic<int64_t> last_input_ms_{SteadyNowMs()};
};

// ------------------------------------------------------------ frame loop
void MetroHome::FrameLoop() {
  __real_pthread_set_name_np(pthread_self(), "XPS360 UI frame");
  const auto t_start = Clock::now();
  renderer_ = std::make_unique<Renderer>(device_);
  if (!renderer_->Initialize()) {
    XELOGE("XPS360 ui: renderer could not start - no picture");
    xe::FlushLog();
    return;
  }
  // XPS360 sysupd: the one-time System Update screen (Microsoft's update,
  // downloaded and unpacked on the console), before the dashboard's first
  // frame and before the sounds load. Restarts the app when it installs.
  sysupd::RunIfNeeded(presenter_, renderer_.get(), pad_.get(), width_, height_,
                      [this] { last_input_ms_.store(SteadyNowMs()); });
  updater::Startup();  // XPS360 upd: leftovers gone; the once-a-day check
  sound::Start();
  stats::Load();
  art::Start();
  profile::Start();   // XPS360 ui5: PSN name + avatar, gamerscore
  haptics::Start();   // XPS360 ui5: light bar + HD-haptic ticks
  LoadThemes();       // XPS360 ui5: dash/themes wallpapers
  RequestLayers(wall_);  // XPS360 ui7: the chosen theme's parallax layers
  LoadStyle();           // XPS360 ui7: Metro / NXE / Blades
  parallax_.hz = 0.9f;
  chan_.hz = 3.2f;
  for (auto& r : row_) r.hz = 3.3f;
  pins_ = options::LoadPins();  // XPS360 ui6: My Pins + the library sort
  sort_ = launcher::Trim(launcher::ReadSmallFile("/data/xps360/launcher/sort.txt")) ==
                  "last"
              ? 1
              : 0;
  std::thread([this] { StatusLoop(); }).detach();
  dash_wall_ = LoadDash("themes/Theme0/Wallpaper2.jpg");  // green bubbles
  dash_orb_ = LoadDash("images/xenonLogo.png");
  dash_sphere_ = LoadDash("images/SphereHighlight.png");
  dash_box_ = LoadDash("images/DefaultBoxArt.jpg");
  XELOGI("XPS360 ui: frame thread up, render {}x{}, slow motion x{:.2f}",
         width_, height_, cvars::ps5_ui_slowmo);
  DrawList list;
  list.vertices.reserve(16384);
  auto prev = Clock::now();
  auto window_start = prev;
  uint32_t frames = 0, refresh_failed = 0;
  uint64_t missed = 0;
  double worst_ms = 0, cpu_sum = 0, cpu_max = 0, sub_sum = 0, sub_max = 0;
  double gpu_sum = 0, gpu_max = 0;
  size_t verts_max = 0;
  bool first = true;
  int art_log = 0;
  constexpr double kPeriodMs = 1000.0 / 59.94;
  for (;;) {
    const auto t0 = Clock::now();
    const double interval =
        std::chrono::duration<double, std::milli>(t0 - prev).count();
    prev = t0;
    const double before = clock_.now();
    clock_.Step(interval / 1000.0, cvars::ps5_ui_slowmo);
    now_ = clock_.now();
    now_shared_.store(now_, std::memory_order_relaxed);
    const float dt = float(std::clamp(interval / 1000.0, 0.0, 0.1));
    ApplyUpdates();
    ApplyPageUpdates();  // XPS360 ui6
    UpdateArt();
    PrefetchArt();  // XPS360 go3
    UpdateProfile();  // XPS360 ui5
    UpdateThemes();   // XPS360 ui5
    HandleInput(dt);
    covers_.Step(now_ - before);
    {  // XPS360 ui7
      const double sdt = now_ - before;
      for (auto& r : row_) r.Step(sdt);
      chan_.Step(sdt);
      float px = float(pivot_);
      if (pivot_ == kHome) px += 0.12f * float(style_ == kStyleMetro ? (focus_[kHome] == kHero ? 1 : 0) : RowIndex(kHome));
      if (pivot_ == kGames) px += 0.04f * covers_.x;
      parallax_.target = px;
      parallax_.Step(sdt);
    }
    ++frame_no_;
    list.Clear();
    Draw(list);
    const auto t1 = Clock::now();
    const bool ok = presenter_->RefreshGuestOutput(
        width_, height_, 16, 9,
        [&](xe::ui::Presenter::GuestOutputRefreshContext& context) {
          auto& vc = static_cast<
              xe::ui::vulkan::VulkanPresenter::VulkanGuestOutputRefreshContext&>(
              context);
          return renderer_->Render(vc.image(), vc.image_view(),
                                   vc.image_version(), width_, height_, list);
        });
    const auto t2 = Clock::now();
    if (!ok) ++refresh_failed;
    if (first && ok) {
      first = false;
      XELOGI("XPS360 ui: first frame submitted {} ms after the UI started",
             std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t_start)
                 .count());
      xe::FlushLog();
    }
    const double cpu = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double sub = std::chrono::duration<double, std::milli>(t2 - t1).count();
    if (frames) {
      worst_ms = std::max(worst_ms, interval);
      if (interval > kPeriodMs * 1.5) {
        missed += uint64_t(std::lround(interval / kPeriodMs)) - 1;
      }
    }
    ++frames;
    cpu_sum += cpu;
    cpu_max = std::max(cpu_max, cpu);
    sub_sum += sub;
    sub_max = std::max(sub_max, sub);
    gpu_sum += renderer_->gpu_ms();
    gpu_max = std::max(gpu_max, double(renderer_->gpu_ms()));
    verts_max = std::max(verts_max, list.vertices.size());
    const double window_s =
        std::chrono::duration<double>(t2 - window_start).count();
    if (window_s >= 10.0) {
      XELOGI(
          "XPS360 ui: {:.1f} fps, worst {:.1f} ms, missed vblanks {}, cpu avg "
          "{:.2f} max {:.2f} ms, refresh+present avg {:.2f} max {:.2f} ms, gpu "
          "avg {:.2f} max {:.2f} ms, draws {}, verts max {}, {}x{}, art "
          "textures {} ({} KiB), refresh failed {}, flexible {} MiB free",
          frames / window_s, worst_ms, missed, cpu_sum / frames, cpu_max,
          sub_sum / frames, sub_max, gpu_sum / frames, gpu_max,
          renderer_->draws(), verts_max, width_, height_, art_tex_.size(),
          art_bytes_ >> 10, refresh_failed, launcher::FreeFlexibleMiB());
      if (++art_log % 3 == 1) XELOGI("XPS360 art: {}", art::Summary());
      window_start = t2;
      frames = 0;
      refresh_failed = 0;
      missed = 0;
      verts_max = 0;
      worst_ms = cpu_sum = cpu_max = sub_sum = sub_max = gpu_sum = gpu_max = 0;
    }
    // Pacing: the TV's vblank (vclock_ps5.cc's handle); else 59.94 Hz.
    const int32_t vo =
        xe::xps360_vclock::videoout_handle.load(std::memory_order_acquire);
    if (vo < 0 || sceVideoOutWaitVblank(vo) != 0) {
      std::this_thread::sleep_until(
          t0 + std::chrono::microseconds(int64_t(kPeriodMs * 1000.0)));
    }
  }
}

void MetroHome::ApplyUpdates() {
  std::vector<Update> updates;
  {
    std::lock_guard<std::mutex> lock(updates_mutex_);
    updates.swap(updates_);
    if (has_pending_) {
      has_pending_ = false;
      const std::string keep = PlayGame() ? PlayGame()->key : pending_key_;
      const std::string keep_focus =
          FocusGame() >= 0 ? games_[FocusGame()].key : keep;
      // XPS360 rs1 (user: "Game Options jumps back to Game Info by itself"):
      // a game being copied into games/ lists the games again every 3 s; the
      // open pages and Game Info follow their game by its key now.
      const std::string details_key =
          details_ >= 0 && details_ < int(games_.size()) ? games_[details_].key
                                                         : std::string();
      std::vector<std::string> page_keys(pages_.size());
      for (size_t i = 0; i < pages_.size(); ++i) {
        const int pg = pages_[i]->game;
        if (pg >= 0 && pg < int(games_.size())) page_keys[i] = games_[pg].key;
      }
      games_ = std::move(pending_games_);
      pending_games_.clear();
      icons_.assign(games_.size(), kAnyTexture);
      generation_ = pending_generation_;
      scan_error_ = pending_error_;
      play_index_ = games_.empty() ? -1 : 0;
      int focus_game = 0;
      for (size_t i = 0; i < games_.size(); ++i) {
        if (games_[i].key == keep) play_index_ = int(i);
        if (games_[i].key == keep_focus) focus_game = int(i);
      }
      // ui6: the pages hold game indices. XPS360 rs1: a page of a game that
      // is still listed gets the game's new index and is built again (its
      // rows' actions hold the index); only a page whose game is gone closes.
      // ui8: pages of no game (Add Games, settings) stay as they are.
      auto index_of = [&](const std::string& key) {
        if (key.empty()) return -1;
        for (size_t g = 0; g < games_.size(); ++g) {
          if (games_[g].key == key) return int(g);
        }
        return -1;
      };
      int remapped = 0, closed = 0;
      for (size_t i = pages_.size(); i-- > 0;) {
        if (pages_[i]->game < 0) continue;
        const int now_index = index_of(page_keys[i]);
        if (now_index >= 0) {
          // Same place in the list: nothing to do (no rebuild every 3 s while
          // a game is copied in). Moved: its rows are made again.
          if (now_index != pages_[i]->game) {
            pages_[i]->game = now_index;
            if (!pages_[i]->closing) BuildPage(pages_[i]->id, pages_[i]->kind, now_index);
            ++remapped;
          }
          continue;
        }
        for (TextureId t : pages_[i]->textures) renderer_->DestroyTexture(t);
        pages_.erase(pages_.begin() + i);
        ++closed;
      }
      if (details_ >= 0) details_ = index_of(details_key);
      if (remapped || closed) {
        XELOGI("XPS360 rs1: new games list: {} open game pages moved, {} closed "
               "(game gone)", remapped, closed);
      }
      RebuildOrder(focus_game);  // ui6: covers_ follow the new order
      // Recent = by last played (session logs), the Play game first.
      std::vector<std::pair<int64_t, int>> by_time;
      for (size_t i = 0; i < games_.size(); ++i) {
        const int64_t last = stats::For(games_[i].key).last;
        if (last && int(i) != play_index_) by_time.push_back({last, int(i)});
      }
      std::sort(by_time.rbegin(), by_time.rend());
      recent_.clear();
      for (const auto& [t, i] : by_time) recent_.push_back(i);
      for (size_t i = 0; i < games_.size() && recent_.size() < 2; ++i) {
        if (int(i) != play_index_ &&
            std::find(recent_.begin(), recent_.end(), int(i)) == recent_.end()) {
          recent_.push_back(int(i));
        }
      }
      hero_games_.clear();
      if (play_index_ >= 0) hero_games_.push_back(play_index_);
      for (int i : recent_) {
        if (hero_games_.size() < 3 && stats::For(games_[i].key).last) {
          hero_games_.push_back(i);
        }
      }
      XELOGI("XPS360 ui: {} games, Play tile = {}", games_.size(),
             PlayGame() ? PlayGame()->key : std::string("(none)"));
      if (scan_error_.empty() && !games_.empty()) NotifyNewGames(games_);  // XPS360 nt
      ShowLaunchError();  // XPS360 lerr: a game that could not start
      titles_dirty_ = true;
    }
  }
  for (Update& u : updates) {
    if (u.generation != generation_ || u.index >= games_.size()) continue;
    Game& g = games_[u.index];
    if (!u.name.empty()) g.title = u.name;
    if (u.title_id && u.title_id != g.title_id) {
      g.title_id = u.title_id;
      titles_dirty_ = true;
    }
    if (u.icon.w && icons_[u.index] == kAnyTexture) {
      icons_[u.index] =
          renderer_->CreateTexture(u.icon.w, u.icon.h, u.icon.rgba.data());
    }
  }
  if (titles_dirty_) {
    // Fetch order: the Play game, the recent ones, then the list.
    std::vector<uint32_t> tids;
    if (PlayGame()) tids.push_back(PlayGame()->title_id);
    for (int i : recent_) tids.push_back(games_[i].title_id);
    for (const Game& g : games_) tids.push_back(g.title_id);
    art::SetTitles(tids);
    titles_dirty_ = false;
  }
  if (grow_[kHome].size() != kHomeTiles) {
    grow_[kHome].assign(kHomeTiles, anim::Tween());
    grow_[kHome][focus_[kHome]].Set(1.0f);
  }
  if (grow_[kSettings].size() != 8) grow_[kSettings].assign(8, anim::Tween());
  int sel = play_index_;
  if (pivot_ == kGames) sel = FocusGame();
  if (pivot_ == kHome && HomeGame(focus_[kHome]) >= 0) sel = HomeGame(focus_[kHome]);
  if (details_ >= 0) sel = details_;
  art::SetFocus(sel >= 0 && sel < int(games_.size()) ? games_[sel].title_id : 0);
  std::lock_guard<std::mutex> lock(launch_mutex_);
  selected_key_ = sel >= 0 && sel < int(games_.size()) ? games_[sel].key : "";
}

MetroHome::DashPic MetroHome::LoadDash(const char* rel) {
  DashPic pic;
  const std::string path = std::string("/data/xps360/launcher/dash/") + rel;
  const std::string data = launcher::ReadSmallFile(path);
  if (data.empty()) return pic;
  int w = 0, h = 0, n = 0;
  if (uint8_t* px = stbi_load_from_memory(
          reinterpret_cast<const uint8_t*>(data.data()), int(data.size()), &w,
          &h, &n, 4)) {
    pic.id = renderer_->CreateTexture(w, h, px);
    pic.w = w;
    pic.h = h;
    stbi_image_free(px);
    XELOGI("XPS360 ui: dash art {} ({}x{})", rel, w, h);
  }
  return pic;
}

// ------------------------------------------------------------ art textures
void MetroHome::UpdateArt() {
  for (art::Decoded& d : art::TakeDecoded(2)) {  // max 2 uploads a frame
    ArtTex& t = art_tex_[{d.title_id, int(d.kind)}];
    if (t.id != kAnyTexture) {
      renderer_->DestroyTexture(t.id);
      art_bytes_ -= t.bytes;
    }
    t.id = renderer_->CreateTexture(d.image.w, d.image.h, d.image.rgba.data());
    t.w = d.image.w;
    t.h = d.image.h;
    t.bytes = uint64_t(d.image.w) * d.image.h * 4;
    t.used = frame_no_;
    t.arrived = now_;
    art_bytes_ += t.bytes;
  }
  // Budget: free the longest-unused pictures (not used in the last second).
  const uint64_t budget =
      uint64_t(std::max(16, cvars::ps5_ui_art_budget_mib)) << 20;
  while (art_bytes_ > budget) {
    auto oldest = art_tex_.end();
    for (auto it = art_tex_.begin(); it != art_tex_.end(); ++it) {
      if (it->second.used + 60 < frame_no_ &&
          (oldest == art_tex_.end() || it->second.used < oldest->second.used)) {
        oldest = it;
      }
    }
    if (oldest == art_tex_.end()) break;
    renderer_->DestroyTexture(oldest->second.id);
    art_bytes_ -= oldest->second.bytes;
    art_tex_.erase(oldest);
  }
}

// XPS360 go3: on the games list (every style), the backgrounds of the
// focused game's neighbours (3 each side) are decoded and uploaded ahead, so
// scrolling to one never waits for its art. The farthest asked first: each
// request goes to the queue's front, so the focused game ends up first.
void MetroHome::PrefetchArt() {
  if (pivot_ != kGames || order_.empty()) return;
  const int n = int(order_.size());
  const int pos = std::clamp(focus_[kGames], 0, n - 1);
  for (int d = 3; d >= 0; --d) {
    if (pos + d < n) Art(order_[pos + d], art::Kind::kBackground, nullptr);
    if (d && pos - d >= 0) Art(order_[pos - d], art::Kind::kBackground, nullptr);
  }
}

TextureId MetroHome::Art(int game, art::Kind kind, const ArtTex** info) {
  if (info) *info = nullptr;
  if (game < 0 || game >= int(games_.size()) || !games_[game].title_id) {
    return kAnyTexture;
  }
  const uint32_t tid = games_[game].title_id;
  auto it = art_tex_.find({tid, int(kind)});
  if (it != art_tex_.end()) {
    it->second.used = frame_no_;
    if (info) *info = &it->second;
    return it->second.id;
  }
  art::Want(tid, kind);
  return kAnyTexture;
}

// A picture covering (x, y, w, h), centre-cropped to keep its aspect, fading
// in over 250 ms after it arrived.
void MetroHome::DrawPicture(Canvas& cv, TextureId tex, const ArtTex* at,
                            float x, float y, float w, float h, float opacity,
                            bool whole) {
  if (tex == kAnyTexture || !at || at->w <= 0 || at->h <= 0) return;
  const float fade = anim::Progress(now_, at->arrived, 0, 0.25);
  float u0 = 0, v0 = 0, u1 = 1, v1 = 1;
  const float want = w / h, have = float(at->w) / float(at->h);
  if (whole) {
    // ui5: the whole picture, squeezed (a turned cover in the row).
  } else if (have > want) {
    const float k = want / have;
    u0 = 0.5f - k * 0.5f;
    u1 = 0.5f + k * 0.5f;
  } else if (have < want) {
    const float k = have / want;  // keep the top (titles sit there)
    v0 = 0.0f;
    v1 = k;
  }
  const Color c = Color::Hex(0xFFFFFF, fade * opacity);
  const Color cs[4] = {c, c, c, c};
  cv.ImageUV(tex, x, y, w, h, u0, v0, u1, v1, cs);
}

// ------------------------------------------------------------ pages
std::vector<Item> MetroHome::Items(int pivot) const {
  const MetroTheme& t = theme_;
  std::vector<Item> items;
  if (pivot == kHome) {
    items.resize(kHomeTiles);
    items[kPlay] = {t.col_x[0], t.row_y[0], t.col_w[0], t.row_h};
    items[kPins] = {t.col_x[0], t.row_y[1], t.col_w[0], t.row_h};
    items[kRecent] = {t.col_x[0], t.row_y[2], t.col_w[0], t.row_h};
    items[kHero] = {t.col_x[1], t.row_y[0], t.col_w[1],
                    t.row_y[1] + t.row_h - t.row_y[0]};
    items[kWideA] = {t.wide_x[0], t.row_y[2], t.wide_w, t.row_h};
    items[kWideB] = {t.wide_x[1], t.row_y[2], t.wide_w, t.row_h};
    items[kMyGames] = {t.col_x[2], t.row_y[0], t.col_w[2], t.row_h};
    items[kSettingsTile] = {t.col_x[2], t.row_y[1], t.col_w[2], t.row_h};
    items[kAddGames] = {t.col_x[2], t.row_y[2], t.col_w[2], t.row_h};
  } else if (pivot == kSettings) {
    for (int i = 0; i < 8; ++i) {
      items.push_back({t.set_x + (i % 4) * (t.set_w + t.set_gap),
                       t.set_y + (i / 4) * (t.set_h + t.set_gap), t.set_w,
                       t.set_h});
    }
  }
  return items;
}

int MetroHome::HomeGame(int tile) const {
  switch (tile) {
    case kPlay:
    case kHero:
      return play_index_;
    case kWideA:
      return recent_.size() > 0 ? recent_[0] : -1;
    case kWideB:
      return recent_.size() > 1 ? recent_[1] : -1;
    default:
      return -1;
  }
}

double MetroHome::OutLength(int pivot) const {
  if (style_ == kStyleNxe) return 0.07;  // ui7: the NXE card dip
  if (style_ == kStyleBlades) return 0.0;
  if (pivot == kGames) return lib_.leave_s;
  // The last column's stagger + the turn.
  return theme_.turn_out_s + theme_.stagger_out_s * 3;
}

void MetroHome::SetFocus(int pivot, int item) {
  auto& g = grow_[pivot];
  if (item < 0 || item >= int(g.size())) return;
  if (focus_[pivot] == item && g[item].to == 1.0f) return;
  for (int j = 0; j < int(g.size()); ++j) {
    if (j != item && g[j].to != 0.0f) {
      g[j].Retarget(0.0f, now_, theme_.focus_shrink_s, Ease::kExpoOut);
    }
  }
  g[item].Retarget(1.0f, now_, theme_.focus_grow_s, Ease::kExpoOut);
  focus_[pivot] = item;
}

// ui6: |game| = a position in the library's order_.
void MetroHome::SetGameFocus(int game, bool play_sound) {
  if (order_.empty()) return;
  game = std::clamp(game, 0, int(order_.size()) - 1);
  if (game == focus_[kGames]) return;
  focus_[kGames] = game;
  covers_.target = float(game);
  if (play_sound) Feedback(sound::Cue::kMove);
}

void MetroHome::GoPivot(int pivot, int dir, bool from_edge) {
  pivot = (pivot + kPivots) % kPivots;
  if (pivot == pivot_) return;
  search_focus_ = false;  // XPS360 ctrl
  const int from = pivot_;
  tr_.from = from;
  tr_.to = pivot;
  tr_.dir = dir;
  tr_.t0 = now_;
  tr_.in_at = now_ + OutLength(from);  // never two pages at once
  pivot_ = pivot;
  for (int p = 0; p < kPivots; ++p) {
    lit_[p].Retarget(p == pivot ? 1.0f : 0.0f, now_, 0.35, Ease::kExpoOut);
  }
  chan_.target = float(pivot);  // ui7: NXE channels / Blades turn
  blade_.Retarget(float(pivot), now_, 0.38, Ease::kExpoOut);
  if (style_ != kStyleMetro) {
    if (pivot == kGames) {
      covers_.x = covers_.target;
      covers_.v = 0;
    }
  } else if (pivot != kGames) {
    const std::vector<Item> items = Items(pivot);
    int f = std::clamp(focus_[pivot], 0, int(items.size()) - 1);
    if (from_edge) {
      // Enter at the edge we came from, on the middle row.
      float best = 1e9f;
      for (size_t i = 0; i < items.size(); ++i) {
        const float edge = dir > 0 ? items[i].x : -(items[i].x + items[i].w);
        const float score = edge * 4 + std::fabs(items[i].y + items[i].h / 2 - 380);
        if (score < best) {
          best = score;
          f = int(i);
        }
      }
    }
    for (auto& g : grow_[pivot]) g.Set(0.0f);
    focus_[pivot] = -1;
    SetFocus(pivot, f);
    // The tile grows as the page lands.
    grow_[pivot][f].t0 = tr_.in_at;
  } else {
    covers_.x = covers_.target;  // the library arrives already in place
    covers_.v = 0;
  }
  XELOGI("XPS360 ui: pivot {} -> {}", kPivotNames[from], kPivotNames[pivot]);
  Feedback(sound::Cue::kPivot);
}

void MetroHome::MoveFocus(int dx, int dy) {
  if (pivot_ == kGames) {
    if (!dx) return;
    const int next = focus_[kGames] + dx;
    if (next < 0) return;
    if (next >= int(order_.size())) {
      GoPivot(kSettings, 1, true);
      return;
    }
    SetGameFocus(next, true);
    return;
  }
  if (pivot_ == kHome && search_focus_) {  // XPS360 ctrl: on the search tab
    if (dx > 0) {
      search_focus_ = false;
      search_t0_ = now_;
      SetFocus(kHome, search_back_);
      Feedback(sound::Cue::kMove);
    }
    return;
  }
  const std::vector<Item> items = Items(pivot_);
  const int cur = std::clamp(focus_[pivot_], 0, int(items.size()) - 1);
  const float cx = items[cur].x + items[cur].w / 2;
  const float cy = items[cur].y + items[cur].h / 2;
  int best = -1;
  float best_score = 1e9f;
  for (size_t i = 0; i < items.size(); ++i) {
    if (int(i) == cur) continue;
    // Edge-to-edge distance along the move, centre offset across it.
    const Item& it = items[i];
    const float along =
        dx > 0 ? it.x - (items[cur].x + items[cur].w)
        : dx < 0 ? items[cur].x - (it.x + it.w)
        : dy > 0 ? it.y - (items[cur].y + items[cur].h)
                 : items[cur].y - (it.y + it.h);
    if (along < -2.0f) continue;
    const float across = dx ? std::fabs(it.y + it.h / 2 - cy)
                            : std::fabs(it.x + it.w / 2 - cx);
    const float score = along + 0.6f * across;
    if (score < best_score) {
      best_score = score;
      best = int(i);
    }
  }
  if (best >= 0) {
    SetFocus(pivot_, best);
    Feedback(sound::Cue::kMove);
  } else if (dx && pivot_ + dx >= 0 && pivot_ + dx < kPivots) {
    GoPivot(pivot_ + dx, dx, true);  // Metro: past the edge = next pivot
  } else if (dx < 0 && pivot_ == kHome) {
    // XPS360 ctrl: left of the leftmost tiles = the search tab (as the 360).
    search_focus_ = true;
    search_t0_ = now_;
    search_back_ = cur;
    grow_[kHome][cur].Retarget(0.0f, now_, theme_.focus_shrink_s, Ease::kExpoOut);
    Feedback(sound::Cue::kMove);
  }
}

void MetroHome::OpenDetails(int game) {
  if (game < 0 || game >= int(games_.size())) return;
  details_ = game;
  details_t0_ = now_;
  details_closing_ = false;
  details_btn_ = 0;  // ui6: Play
  Feedback(sound::Cue::kSelect);
  XELOGI("XPS360 ui: details of {}", games_[game].key);
}

// ------------------------------------------------------------ input
void MetroHome::ApplyPendingUiLanguage(bool now) {
  if (pending_ui_lang_ < 0 || (!now && now_ - pending_ui_lang_t_ < 1.0)) return;
  const int v = pending_ui_lang_;
  pending_ui_lang_ = -1;
  if (v == int(cvars::ps5_ui_language)) return;
  const bool rtl_before = i18n::Rtl();
  cvars::ps5_ui_language = v;
  i18n::Refresh();
  Canvas::Prewarm();
  // Rows keep texts made when they were built (counts, values): every open
  // page is made again in the new language (the focus stays on its row).
  for (const auto& page : pages_) BuildPage(page->id, page->kind, page->game);
  XELOGI("XPS360 lang: app language set to {} in Settings ({:.2f} s after the last "
         "step, right to left {} -> {})",
         v, now_ - pending_ui_lang_t_, rtl_before, i18n::Rtl());
  // The file gets the newest choice even when two writes overlap (each
  // writer thread writes what is newest when it runs, not what it was given).
  static std::atomic<int> to_save{-1};
  to_save.store(v);
  std::thread([] {
    const int w = to_save.load();
    if (w >= 0) options::SetSetting("ps5_ui_language", std::to_string(w));
  }).detach();
}

void MetroHome::HandleInput(float dt) {
  xe::hid::X_INPUT_STATE st{};
  uint16_t buttons = 0;
  int lx = 0, ly = 0;
  if (pad_ && pad_->GetState(0, &st) == 0) {
    buttons = st.gamepad.buttons;
    lx = int16_t(st.gamepad.thumb_lx);
    ly = int16_t(st.gamepad.thumb_ly);
  }
  ApplyPendingUiLanguage(false);  // XPS360 lang
  // XPS360 lang: right to left (Arabic) the layout is mirrored, so Left /
  // Right and LB / RB swap too (not on the keyboard, which keeps its own, nor
  // on the controller page, whose drawing of the pad is never mirrored).
  const bool ctrl_page = !theme_page_ && !pages_.empty() &&
                         pages_.back()->kind == PageKind::kController;
  if (i18n::Rtl() && !kb_open_ && !ctrl_page) {
    using namespace xe::hid;
    const uint16_t pairs[2][2] = {{X_INPUT_GAMEPAD_DPAD_LEFT, X_INPUT_GAMEPAD_DPAD_RIGHT},
                                  {X_INPUT_GAMEPAD_LEFT_SHOULDER, X_INPUT_GAMEPAD_RIGHT_SHOULDER}};
    for (const auto& p : pairs) {
      const bool a = buttons & p[0], b = buttons & p[1];
      buttons = uint16_t((buttons & ~(p[0] | p[1])) | (a ? p[1] : 0) | (b ? p[0] : 0));
    }
    lx = -lx;
  }
  // XPS360 lang: when Left / Right swap or unswap (the language went to or
  // from Arabic, or into / out of the keyboard or the controller page), a
  // button or stick still held would read as a new press the other way: the
  // App language picker stepped back the moment Arabic came or went. The
  // held state is taken as it is now, with no new presses this frame.
  const bool swapped = i18n::Rtl() && !kb_open_ && !ctrl_page;
  if (swapped != input_swapped_) {
    input_swapped_ = swapped;
    if ((buttons & ~buttons_was_) || std::abs(lx) > 20000) {
      XELOGI("XPS360 lang: Left / Right {} with input held: held buttons {:04X}, "
             "stick {} taken as held (no press)",
             swapped ? "swapped" : "unswapped", buttons, lx);
    }
    buttons_was_ = buttons;
    page_hdir_ = lx < -20000 ? -1 : lx > 20000 ? 1 : 0;
  }
  if (buttons || std::abs(lx) > 8000 || std::abs(ly) > 8000) {
    last_input_ms_.store(SteadyNowMs());
  }
  const uint16_t pressed = buttons & ~buttons_was_;
  buttons_was_ = buttons;
  {
    std::lock_guard<std::mutex> lock(launch_mutex_);
    if (state_ != State::kBrowse) return;
  }
  using namespace xe::hid;
  const uint16_t go = X_INPUT_GAMEPAD_A | X_INPUT_GAMEPAD_START;
  if (!(buttons & go)) start_released_ = true;
  const bool go_pressed = (pressed & go) && start_released_ && now_ > 0.4;
  trig_l_ = st.gamepad.left_trigger > 100;
  trig_r_ = st.gamepad.right_trigger > 100;
  // XPS360 ctrl: search from home - the keyboard once the library is in.
  if (search_pending_ && (pivot_ != kGames || now_ >= tr_.in_at + 0.15)) {
    search_pending_ = false;
    if (pivot_ == kGames) OpenKeyboard();
  }
  // ui6: a pop-up first, then the theme page, then the list pages.
  if (popup_) {
    PopupInput(pressed, lx, ly, go_pressed);
    return;
  }
  // ui7: the search keyboard over the library.
  if (kb_open_) {
    KeyboardInput(buttons, pressed, lx, ly, dt, go_pressed);
    return;
  }
  if (!theme_page_ && !pages_.empty()) {
    if (pages_.back()->kind == PageKind::kBrowser) {  // ui8
      BrowserInput(buttons, pressed, lx, ly, dt, go_pressed);
    } else if (pages_.back()->kind == PageKind::kController) {  // XPS360 ctrl
      CtrlInput(buttons, pressed, lx, ly, dt, go_pressed);
    } else {
      PageInput(buttons, pressed, lx, ly, dt, go_pressed);
    }
    return;
  }
  // ui5: the theme page (Settings > Launcher): D-pad moves, Cross chooses,
  // Circle goes back.
  if (theme_page_) {
    if (theme_closing_) return;
    const int n = int(themes_.size());
    int move = 0;
    const bool l = (pressed & X_INPUT_GAMEPAD_DPAD_LEFT) || (lx < -20000 && !held_dir_);
    const bool r = (pressed & X_INPUT_GAMEPAD_DPAD_RIGHT) || (lx > 20000 && !held_dir_);
    const bool u = (pressed & X_INPUT_GAMEPAD_DPAD_UP) || (ly > 20000 && !held_dir_);
    const bool d = (pressed & X_INPUT_GAMEPAD_DPAD_DOWN) || (ly < -20000 && !held_dir_);
    held_dir_ = (std::abs(lx) > 20000 || std::abs(ly) > 20000) ? 1 : 0;
    if (l) move = -1;
    if (r) move = 1;
    if (u) move = -5;
    if (d) move = 5;
    if (move) {
      const int next = theme_focus_ + move;
      if (next >= 0 && next < n) {
        theme_focus_ = next;
        Feedback(sound::Cue::kMove);
      }
    }
    if (go_pressed) {
      Feedback(sound::Cue::kSelect);
      if (theme_focus_ != wall_) {
        theme_prev_ = wall_;
        wall_ = theme_focus_;
        theme_changed_t0_ = now_;
        RequestLayers(wall_);  // ui7
        const char* f = themes_[wall_].file;
        // Off the frame thread (a write can wait on the disk: 22 ms seen).
        std::thread([text = std::string(f ? f : "metro") + "\n"] {
          launcher::WriteSmallFile("/data/xps360/launcher/theme.txt", text);
        }).detach();
        XELOGI("XPS360 ui: theme {} ({})", themes_[wall_].name, f ? f : "metro");
      }
    }
    if (pressed & X_INPUT_GAMEPAD_B) {
      theme_closing_ = true;
      theme_t0_ = now_;
      Feedback(sound::Cue::kBack);
    }
    return;
  }
  // Details page: Cross plays / opens the focused button, Circle closes,
  // up / down move between Play, Game Options and Achievements (ui6),
  // Triangle = the pin menu (ui6).
  if (details_ >= 0) {
    if (details_closing_) return;
    {
      const int vdir = ((pressed & X_INPUT_GAMEPAD_DPAD_UP) || (ly > 20000 && page_vdir_ != -1)) ? -1
                       : ((pressed & X_INPUT_GAMEPAD_DPAD_DOWN) || (ly < -20000 && page_vdir_ != 1)) ? 1
                                                                                                    : 0;
      page_vdir_ = ly > 20000 ? -1 : ly < -20000 ? 1 : 0;
      const int next = std::clamp(details_btn_ + vdir, 0, 2);
      if (next != details_btn_) {
        details_btn_ = next;
        Feedback(sound::Cue::kMove);
      }
    }
    if (pressed & X_INPUT_GAMEPAD_Y) {
      PinMenu(details_);
      return;
    }
    if (go_pressed) {
      if (pressed & X_INPUT_GAMEPAD_START) StartGame(details_);
      else DetailsActivate();
    }
    if (pressed & X_INPUT_GAMEPAD_B) {
      details_closing_ = true;
      details_t0_ = now_;
      Feedback(sound::Cue::kBack);
    }
    return;
  }
  const bool left = (buttons & X_INPUT_GAMEPAD_DPAD_LEFT) || lx < -20000;
  const bool right = (buttons & X_INPUT_GAMEPAD_DPAD_RIGHT) || lx > 20000;
  const bool up = (buttons & X_INPUT_GAMEPAD_DPAD_UP) || ly > 20000;
  const bool down = (buttons & X_INPUT_GAMEPAD_DPAD_DOWN) || ly < -20000;
  const int dir = left == right ? 0 : (left ? -1 : 1);
  const int vdir = up == down ? 0 : (up ? -1 : 1);
  const int combined = dir * 4 + vdir;
  auto step = [&] {
    if (style_ != kStyleMetro) {  // ui7: NXE / Blades
      StyleMove(dir, dir ? 0 : vdir);
      return;
    }
    if (dir) {
      MoveFocus(dir, 0);
    } else if (vdir) {
      MoveFocus(0, vdir);
    }
  };
  // Repeat: 380 ms, then every 110 ms.
  if (combined != held_dir_) {
    held_dir_ = combined;
    repeat_in_ = 0.38f;
    if (combined) step();
  } else if (combined) {
    repeat_in_ -= dt;
    if (repeat_in_ <= 0) {
      repeat_in_ = 0.11f;
      step();
    }
  }
  // ui4 (user): L1 / R1 always switch pivots (Metro LB / RB), also on the
  // games pivot; L2 / R2 there go to the first / last game (the cover
  // spring scrolls there fast, no cut).
  // ui6: the library reached by L1 / R1 shows all games.
  auto shoulder = [&](int to, int dir) {
    if ((to + kPivots) % kPivots == kGames && lib_mode_ != 0) SetLibMode(0);
    GoPivot(to, dir, false);
  };
  if (pressed & X_INPUT_GAMEPAD_LEFT_SHOULDER) shoulder(pivot_ - 1, -1);
  if (pressed & X_INPUT_GAMEPAD_RIGHT_SHOULDER) shoulder(pivot_ + 1, 1);
  {
    const bool lt = st.gamepad.left_trigger > 100, rt = st.gamepad.right_trigger > 100;
    if (pivot_ == kGames && !order_.empty()) {
      if (lt && !lt_was_) SetGameFocus(0, true);
      if (rt && !rt_was_) SetGameFocus(int(order_.size()) - 1, true);
    }
    lt_was_ = lt;
    rt_was_ = rt;
  }
  if ((pressed & X_INPUT_GAMEPAD_B) && pivot_ == kGames && lib_mode_ == 3) {
    // ui7: Circle on search results = all games again (the found game kept).
    Feedback(sound::Cue::kBack);
    search_.clear();
    SetLibMode(0);
    return;
  }
  if ((pressed & X_INPUT_GAMEPAD_B) && pivot_ != kHome) {
    Feedback(sound::Cue::kBack);
    GoPivot(kHome, -1, false);
  }
  // XPS360 ctrl: home's search tab (focused: Cross) and Options on home =
  // search (the games with the keyboard open).
  if (pivot_ == kHome && go_pressed &&
      ((pressed & X_INPUT_GAMEPAD_START) || (search_focus_ && (pressed & X_INPUT_GAMEPAD_A)))) {
    SearchFromHome();
    return;
  }
  if (pivot_ == kHome && search_focus_) return;  // Square etc.: no tile in focus
  // ui7: Options on the library = search (the keyboard).
  if (pivot_ == kGames && (pressed & X_INPUT_GAMEPAD_START) && !games_.empty()) {
    OpenKeyboard();
    return;
  }
  // ui6: Triangle on a cover = the pin menu; the touchpad = sort.
  if (pivot_ == kGames && (pressed & X_INPUT_GAMEPAD_Y) && FocusGame() >= 0) {
    PinMenu(FocusGame());
    return;
  }
  if (pivot_ == kGames && (pressed & X_INPUT_GAMEPAD_BACK)) {
    SortMenu();
    return;
  }
  if (pressed & X_INPUT_GAMEPAD_X) {  // Square = Game Details
    if (pivot_ == kGames) {
      OpenDetails(FocusGame());
    } else if (pivot_ == kHome && focus_[kHome] == kHero && HeroFor() >= 0) {
      OpenDetails(HeroFor());  // ui7: the game the hero tile shows now
    } else if (pivot_ == kHome && HomeGame(focus_[kHome]) >= 0) {
      OpenDetails(HomeGame(focus_[kHome]));
    }
  }
  if (go_pressed) {
    if (pressed & X_INPUT_GAMEPAD_START) {
      if (play_index_ >= 0) StartGame(play_index_);  // Options = Play (Start)
    } else {
      Activate();
    }
  }
}

void MetroHome::StartGame(int index) {
  if (index < 0 || index >= int(games_.size())) return;
  const Game& g = games_[index];
  if (g.missing) {  // ui8: its drive is not connected
    std::string drive;
    const std::string name = launcher::DriveName(g.key, &drive);
    if (drive == "/data") {
      ShowMessage("Game not found",
                  TF("{} is not at {} any more. Remove it in Game Options, or add it "
                     "again from Add Games.",
                     Title(index), g.key));
    } else {
      ShowMessage("Drive not connected",
                  TF("{} is on {} ({}). Connect that drive, then start the game again.",
                     Title(index), name, g.key));
    }
    return;
  }
  Feedback(sound::Cue::kStart);
  std::string error;
  if (!launcher::WriteLaunchChoice(g, error)) {
    LaunchFailed(error);
    return;
  }
  // The key goes to the Run thread (LoadExec) only once the screen is black.
  start_key_ = g.key;
  start_t0_ = now_;
  start_pivot_ = details_ >= 0 ? -1 : pivot_;
  start_item_ = pivot_ == kGames ? index : focus_[pivot_];
  start_published_ = false;
  Ui9BeforeStart(index);  // XPS360 ui9: drop folder
  std::lock_guard<std::mutex> lock(launch_mutex_);
  state_ = State::kStarting;
  starting_name_ = Title(index);
}

void MetroHome::Activate() {
  if (pivot_ == kGames) {
    StartGame(FocusGame());
    return;
  }
  const int f = focus_[pivot_];
  if (pivot_ == kSettings) {
    // ui6: every settings tile opens its list page (Launcher holds the
    // ui5 theme picker).
    static constexpr PageKind kTiles[8] = {
        PageKind::kDisplay, PageKind::kController, PageKind::kSound,  // XPS360 ctrl
        PageKind::kProfile, PageKind::kStorage,    PageKind::kLauncher,
        PageKind::kSystem,  PageKind::kAbout};
    OpenPage(kTiles[std::clamp(f, 0, 7)], -1);
    return;
  }
  if (f == kHero && HeroFor() >= 0) {  // ui5: the game the hero shows
    StartGame(HeroFor());
    return;
  }
  if (HomeGame(f) >= 0) {
    StartGame(HomeGame(f));
    return;
  }
  Feedback(sound::Cue::kSelect);
  switch (f) {
    case kMyGames:
      SetLibMode(0);
      SetGameFocus(0, false);
      GoPivot(kGames, 1, false);
      return;
    case kRecent:  // ui6: the games by last played
      SetLibMode(2);
      GoPivot(kGames, 1, false);
      return;
    case kPins:  // ui6: the pinned games
      SetLibMode(1);
      GoPivot(kGames, 1, false);
      return;
    case kSettingsTile:
      GoPivot(kSettings, 1, false);
      return;
    case kAddGames:  // ui8: the Add Games browser
      OpenBrowser();
      return;
    default:
      XELOGI("XPS360 ui: home tile {} has nothing behind it yet (U4/U5)", f);
      return;
  }
}

// ------------------------------------------------------------ drawing
void MetroHome::Draw(DrawList& list) {
  const MetroTheme& t = theme_;
  Canvas cv(list, float(height_));
  footer_x_ = -1;
  // ui7: the keyboard's open amount (the library makes room).
  if (kb_open_) {
    kb_e_ = kb_closing_ ? 1.0f - anim::ExpoIn(anim::Progress(now_, kb_t0_, 0, 0.18))
                        : anim::ExpoOut(anim::Progress(now_, kb_t0_, 0, 0.25));
    if (kb_closing_ && kb_e_ <= 0.0f) {
      kb_open_ = kb_closing_ = false;
      kb_e_ = 0;
    }
  } else {
    kb_e_ = 0;
  }
  if (style_ == kStyleNxe) {
    DrawNxe(cv);
  } else if (style_ == kStyleBlades) {
    DrawBlades(cv);
  }
  // ui5: the chosen theme (crossfade 0.4 s after a change); the theme page
  // previews the focused one.
  if (style_ == kStyleMetro) {
    const float tp = theme_page_ && !theme_closing_
                         ? anim::Progress(now_, theme_t0_, 0, 0.25)
                         : theme_page_ ? 1.0f - anim::Progress(now_, theme_t0_, 0, 0.2)
                                       : 0.0f;
    const float k = anim::Apply(Ease::kSmootherstep,
                                anim::Progress(now_, theme_changed_t0_, 0, 0.4));
    if (k < 1.0f) DrawBackground(cv, theme_prev_, 1.0f);
    DrawBackground(cv, wall_, k < 1.0f ? k : 1.0f);
    if (tp > 0.0f && theme_focus_ != wall_) DrawBackground(cv, theme_focus_, tp);
  }

  // Which page is on screen (strictly one): before in_at the old one leaves.
  if (style_ == kStyleMetro) {  // ui7: NXE / Blades drew their own above
  const bool moving = tr_.from >= 0 && now_ < tr_.in_at + 1.0;
  const bool leaving = tr_.from >= 0 && now_ < tr_.in_at;
  const int page = leaving ? tr_.from : pivot_;
  shown_page_ = page;
  // Library visibility (background + covers).
  float lib = 0;
  if (page == kGames) {
    lib = leaving ? 1.0f - anim::ExpoIn(anim::Progress(now_, tr_.t0, 0, lib_.leave_s))
          : moving ? anim::ExpoOut(anim::Progress(now_, tr_.in_at, 0, lib_.enter_s))
                   : 1.0f;
  }
  // The library background crossfades over the whole change.
  float lib_bg = pivot_ == kGames ? 1.0f : 0.0f;
  if (tr_.from >= 0 && (tr_.from == kGames) != (tr_.to == kGames)) {
    if (tr_.to == kGames) {
      // In: after the old Metro page has turned out completely.
      lib_bg = anim::Apply(Ease::kSmootherstep,
                           anim::Progress(now_, tr_.in_at, 0, 0.3));
    } else {
      // Out: gone before the Metro page turns in.
      lib_bg = 1.0f - anim::Apply(Ease::kSmootherstep,
                                  anim::Progress(now_, tr_.t0, 0, lib_.leave_s));
    }
  }
  if (lib_bg > 0) DrawLibraryBackground(cv, lib_bg);
  DrawHeader(cv, 1.0f - lib_bg);
  DrawProfile(cv);

  // XPS360 go3: the page under Game Info (cover flow / Home tiles) stays
  // drawn while Game Info fades in over it, as when it closes. It vanished on
  // the first frame, so the bright wallpaper flashed before the game's art.
  const bool details_opening =
      details_ >= 0 && !details_closing_ && now_ - details_t0_ < t.page_open_s;
  if (details_ < 0 || details_closing_ || details_opening) {
    if (page == kGames) {
      const float e = lib;
      const float dx = leaving ? lib_.leave_dx * (1.0f - e) : lib_.enter_dx * (1.0f - e);
      const float sc = leaving ? 1.0f - 0.04f * (1.0f - e) : 0.97f + 0.03f * e;
      cv.SetTransform(KeyboardXform());  // ui7
      DrawLibrary(cv, e, dx, sc);
      cv.ResetTransform();
    } else {
      const int mode = leaving ? 2 : (moving ? 1 : 0);
      DrawMetroPage(cv, page, mode, leaving ? tr_.t0 : tr_.in_at, tr_.dir);
      if (page == kHome && !leaving) {
        const float a = mode == 1 ? anim::Progress(now_, tr_.in_at, 0.2, 0.3) : 1.0f;
        DrawPeekAndSearch(cv, a);
      }
    }
    if (pivot_ == kGames && games_.empty() && !leaving) {
      cv.Text(Font::kSemilight, 20, lib_.x0, 330, Color::Hex(0x2E3A3D),
              scan_error_.empty()
                  ? "No games yet. Copy them to /data/xps360/games: a folder "
                    "with default.xex, a folder of disc images, or an .iso."
                  : scan_error_,
              0, 1000);
    }
  }
  }  // ui7: Metro pages

  // ui7: the search keyboard over the library.
  if (kb_open_ && kb_mode_ == 0) {  // ui9: text mode below
    if (style_ == kStyleBlades) {
      // ui7: Blades - the keyboard takes the description panel's place on
      // the games blade (right of the list, from the card's top), so the
      // list, the card and the pill stay clear.
      const float x0 = 24 + 52 + 52 + 410 + 40, x1 = 1256 - 52 - 52;
      const float s = (x1 - x0) / 800.0f;
      // XPS360 dx: the panel's own rect (metro_styles.inc DrawKeyboard).
      cv.SetTransform(Canvas::MapRect(240, 324, 800, 280, x0, 30 + 78, x1 - x0, 280 * s));
      DrawKeyboard(cv, kb_e_);
      cv.ResetTransform();
    } else {
      DrawKeyboard(cv, kb_e_);
    }
  }

  // XPS360 bg: Game Info, the list pages and the theme page over the pivots,
  // through the one backdrop system (metro_pages.inc DrawOverlays).
  DrawOverlays(cv);
  // XPS360 ui9: the text keyboard (gamertags) over the list pages.
  if (kb_open_ && kb_mode_ == 1) {
    cv.Rect(0, 0, 1280, 720, Color::Hex(0x000000, 0.45f * kb_e_));
    DrawKeyboard(cv, kb_e_);
  }
  // ui6: a pop-up over everything.
  if (popup_) {
    const float e = popup_->closing
                        ? 1.0f - anim::ExpoIn(anim::Progress(now_, popup_->t0, 0, 0.16))
                        : anim::ExpoOut(anim::Progress(now_, popup_->t0, 0, 0.22));
    if (popup_->closing && e <= 0.0f) {
      popup_.reset();
    } else {
      DrawPopup(cv, e);
    }
  }
  DrawUpdateToast(cv);  // XPS360 upd
  DrawFooter(cv);
  // ui7: a style change: a short dip through dark.
  {
    const float k = anim::Progress(now_, style_t0_, 0, 0.45);
    if (k < 1.0f) cv.Rect(0, 0, 1280, 720, Color::Hex(0x000000, 0.85f * (1.0f - k)));
  }

  // Starting / error.
  State state;
  std::string error;
  {
    std::lock_guard<std::mutex> lock(launch_mutex_);
    state = state_;
    error = error_;
  }
  if (state != drawn_state_) {
    drawn_state_ = state;
    state_since_ = now_;
  }
  if (state == State::kStarting && !start_key_.empty()) {
    // Launch: the tile's press, the dashboard fades to black (400 ms), then
    // the game boots (black, then its own logos).
    const float f = anim::Apply(Ease::kSmootherstep,
                                anim::Progress(now_, start_t0_, 0.08, 0.4));
    cv.Rect(0, 0, 1280, 720, Color::Hex(0x000000, f));
    if (!start_published_ && now_ >= start_t0_ + 0.5 && Ui9StartReady()) {  // ui9
      start_published_ = true;
      haptics::Stop();  // XPS360 ui5: the pad as the game expects it
      std::lock_guard<std::mutex> lock(launch_mutex_);
      launch_key_ = start_key_;
    }
  } else if (state == State::kError) {
    const float f = anim::Progress(now_, state_since_, 0, 0.25);
    cv.Rect(0, 0, 1280, 720, Color::Hex(0x000000, 0.88f * f));
    cv.SetOpacity(f);
    cv.Text(Font::kLight, 30, 640, 330, Color::Hex(0xFFD278), "Could not start",
            0.5f);
    cv.Text(Font::kSemilight, 20, 640, 380, Color::Hex(0xE6E6E6), error, 0.5f,
            1100);
    cv.SetOpacity(1.0f);
  }
  // The dashboard fades in from black when it starts.
  const float in = anim::Progress(now_, 0, 0.05, 0.3);
  if (in < 1.0f) cv.Rect(0, 0, 1280, 720, Color::Hex(0x000000, 1.0f - in));
}

void MetroHome::DrawHeader(Canvas& cv, float opacity) {
  if (opacity <= 0.003f) return;
  const MetroTheme& t = theme_;
  cv.SetOpacity(opacity);
  // Every word stays in place; the active one is white.
  float x = t.pivot_x;
  for (int i = 0; i < kPivots; ++i) {
    const Color c = Mix(t.pivot_inactive, t.pivot_active, lit_[i].Value(now_));
    cv.Text(Font::kLight, t.pivot_size, x + 1.0f, t.pivot_baseline + 1.5f,
            t.text_shadow, kPivotNames[i], 0, 0, 3.0f);
    x += cv.Text(Font::kLight, t.pivot_size, x, t.pivot_baseline, c,
                 kPivotNames[i]) +
         t.pivot_gap;
  }
  cv.SetOpacity(1.0f);
}

void MetroHome::DrawProfile(Canvas& cv) {
  // ui5: as the targets - gamertag over "<G total> (G)", the gamerpic to the
  // right (PSN avatar, else our drawn person); the status corner (clock,
  // network, pad battery) left of it.
  const float x = 1124, y = 52, s = 52;
  const std::string tag =
      std::string(cvars::ps5_ui_gamertag) != "Player" && !std::string(cvars::ps5_ui_gamertag).empty()
          ? std::string(cvars::ps5_ui_gamertag)
      // XPS360 ui9: player 1's profile; its default name "Player" = the PSN name.
      : !player_tag_.empty() && player_tag_ != "Player" ? player_tag_
                                                        : gamertag_;
  cv.Text(Font::kSemilight, 26, 1111, 84, Color::Hex(0x000000, 0.3f), tag, 1.0f, 400,
          2.5f);
  const float tw = cv.Text(Font::kSemilight, 26, 1110, 82, Color::Hex(0xFFFFFF), tag,
                           1.0f, 400);
  const float gx = 1100, gy = 101;
  // XPS360 trophy: as a PS5 profile - the platinum trophy and the number of
  // platinums earned (user 2026-11-26), not the gamerscore.
  const bool trophies = cvars::ps5_achievement_style == 1;
  if (trophies) {
    DrawTier(cv, gx, gy, 22, trophy::kPlatinum);
  } else {
    cv.Disc(gx, gy, 8, Color::Hex(0xFFFFFF));
    cv.Text(Font::kSemibold, 12, gx, gy + 4.5f, Color::Hex(0x3A3A3A), "G", 0.5f);
  }
  const std::string score =
      trophies ? std::to_string(profile_trophies_.n[trophy::kPlatinum])
               : std::to_string(gamerscore_);
  cv.Text(Font::kSemilight, 18, gx - 12, gy + 7.5f, Color::Hex(0x000000, 0.3f), score,
          1.0f, 0, 2.5f);
  const float sw =
      cv.Text(Font::kSemilight, 18, gx - 13, gy + 6, Color::Hex(0xFFFFFF), score, 1.0f);
  cv.Shadow(x + 1, y + 3, s, s, 2, 4, Color::Hex(0x000000, 0.35f));
  if (avatar_tex_ != kAnyTexture) {
    // ui5 (user): a clean square picture with a thin dark outline, as the
    // 360's gamerpic. The PSN avatar is a disc with transparent corners (they
    // showed as a white box): its inscribed square fills the frame.
    const Color wc = Color::Hex(0xFFFFFF);
    const Color wcs[4] = {wc, wc, wc, wc};
    cv.Rect(x, y, s, s, Color::Hex(0x202020));
    const float k = avatar_round_ ? 0.15f : 0.0f;
    cv.ImageUV(avatar_tex_, x, y, s, s, k, k, 1.0f - k, 1.0f - k, wcs);
    cv.Stroke(x, y, s, s, 0, 0.75f, Color::Hex(0x000000, 0.55f));
  } else {
    // Own picture: a person on blue-green (no Xbox art).
    cv.Rect(x, y, s, s, Color::Hex(0x2F8FBF), 2);
    cv.Disc(x + s * 0.5f, y + s * 0.36f, s * 0.17f, Color::Hex(0xF2F6F8));
    cv.Rect(x + s * 0.22f, y + s * 0.6f, s * 0.56f, s * 0.4f, Color::Hex(0xF2F6F8),
            s * 0.2f);
    cv.Rect(x + s * 0.18f, y + s * 0.9f, s * 0.64f, s * 0.1f, Color::Hex(0x2F8FBF));
  }
  // The status corner sits left of the wider of the two text lines.
  DrawStatus(cv, std::min(1110.0f - tw, gx - 13 - sw - 12) - 26);
}

// ui5: clock, network, pad battery - small white glyphs on one line, as the
// Metro Guide's corner, ending at |right_x|.
void MetroHome::DrawStatus(Canvas& cv, float right_x) {
  const float y = 82;  // the gamertag's baseline
  const Color w = Color::Hex(0xFFFFFF, 0.92f), sh = Color::Hex(0x000000, 0.3f);
  char clock[16] = "";
  {
    const std::tm tmv = LocalTm(int64_t(std::time(nullptr)));  // ui7: time zone
    const int h12 = tmv.tm_hour % 12 == 0 ? 12 : tmv.tm_hour % 12;
    std::snprintf(clock, sizeof(clock), "%d:%02d %s", h12, tmv.tm_min,
                  tmv.tm_hour < 12 ? "AM" : "PM");
    // XPS360 lang: other languages, a 24-hour clock.
    if (i18n::Current() != i18n::kEnglish) {
      std::snprintf(clock, sizeof(clock), "%02d:%02d", tmv.tm_hour, tmv.tm_min);
    }
  }
  const float cw = Canvas::Measure(Font::kSemilight, 22, clock);
  float x = right_x - cw;
  cv.Text(Font::kSemilight, 22, x + 1, y + 1.5f, sh, clock, 0, 0, 2.5f);
  cv.Text(Font::kSemilight, 22, x, y, w, clock);
  // Network: a globe (struck through when offline).
  x -= 24;
  const int net = net_state_.load(std::memory_order_relaxed);
  if (net >= 0) {
    cv.Icon(net ? icons::kGlobe : icons::kGlobeOff, x + 1, y - 7 + 1.5f, 20, sh);
    cv.Icon(net ? icons::kGlobe : icons::kGlobeOff, x, y - 7, 20,
            net ? w : Color::Hex(0xFFB0A0, 0.95f));
    x -= 22;
  }
  // The pad: a controller glyph and a battery with its level (drawn: the
  // 360 Guide showed the pad's battery next to the clock).
  const int level = battery_.load(std::memory_order_relaxed);
  const float bx = x - 30, by = y - 14;
  if (level >= 0) {
    cv.Stroke(bx, by, 22, 11, 2, 1.6f, w);
    cv.Rect(bx + 22, by + 3, 2.5f, 5, w, 1);
    const float fill = 18.0f * std::clamp(level, 0, 10) / 10.0f;
    const Color fc = level <= 1 ? Color::Hex(0xFF5A4A) : w;
    if (fill > 0.5f) cv.Rect(bx + 2, by + 2, fill, 7, fc, 1);
    if (charging_.load()) cv.Text(Font::kSemibold, 11, bx + 11, by + 9.5f, Color::Hex(0x107C10), "+", 0.5f);
    x = bx - 6;
  }
  cv.Icon(icons::kXboxController, x - 12 + 1, y - 7 + 1.5f, 24, sh);
  cv.Icon(icons::kXboxController, x - 12, y - 7, 24, w);
}

void MetroHome::Feedback(sound::Cue cue) {
  sound::Play(cue);
  switch (cue) {
    case sound::Cue::kMove:
      haptics::Play(haptics::Tick::kMove);
      break;
    case sound::Cue::kPivot:
      haptics::Play(haptics::Tick::kPivot);
      break;
    case sound::Cue::kBack:
      haptics::Play(haptics::Tick::kBack);
      break;
    default:
      haptics::Play(haptics::Tick::kSelect);
      break;
  }
}

void MetroHome::UpdateProfile() {
  if (now_ - profile_checked_ < (profile_loaded_ ? 3.0 : 0.25)) return;
  profile_checked_ = now_;
  profile::Profile p;
  if (profile::Get(&p, avatar_tex_ == kAnyTexture)) {
    if (!profile_loaded_) {
      profile_loaded_ = true;
      gamertag_ = p.gamertag;
    }
    player_tag_ = p.player_tag;  // XPS360 ui9
    if (p.avatar.w && avatar_tex_ == kAnyTexture) {
      avatar_tex_ = renderer_->CreateTexture(p.avatar.w, p.avatar.h, p.avatar.rgba.data());
      avatar_round_ = p.avatar.rgba.size() >= 4 && p.avatar.rgba[3] < 128;
    }
  }
  gamerscore_ = profile::Gamerscore();
  if (cvars::ps5_achievement_style == 1) profile_trophies_ = profile::Trophies();  // trophy
}

// The status thread: network (a UDP socket "connected" to a public address
// gets a local address only with a route: no packet is sent) and the pad's
// battery (ps5_ui_battery_byte), every 5 s.
void MetroHome::StatusLoop() {
  __real_pthread_set_name_np(pthread_self(), "XPS360 UI status");
  {
    bool c = false;
    int t = 0, xx = 0, id = 0;
    XPS360ReadTouchForUI(&c, &t, &xx, &id);  // logs the pad data tail once
  }
  bool tz_logged = false;
  {
    // ui7: what the pad's information block holds (a battery level was not
    // found in the pad state: logged once to look for it).
    alignas(16) uint8_t info[256] = {};
    const int32_t h = XPS360PadHandle();
    const int r = h >= 0 ? scePadGetControllerInformation(h, info) : -1;
    std::string hex;
    for (int i = 0; i < 64; ++i) hex += fmt::format("{:02x}", info[i]);
    XELOGI("XPS360 ui7: pad info {:08x}: {}", uint32_t(r), hex);
  }
  for (;;) {
    {
      // ui7: the console's time zone (+ summer time) for every clock.
      const int64_t utc = int64_t(std::time(nullptr));
      int64_t local = utc;
      int dst = 0;
      alignas(8) uint8_t tz[16] = {};
      const int kr = sceKernelConvertUtcToLocaltime(utc, &local, tz, &dst);
      int zone = 0, summer = 0;
      const int sr = sceSystemServiceParamGetInt(4, &zone);
      sceSystemServiceParamGetInt(5, &summer);
      int64_t off = 0;
      // ui7 (user, Morocco): the kernel's local time is the system clock's
      // (it already holds any summer time; adding dst_sec put it 1 h ahead).
      if (kr == 0 && std::llabs(local - utc) <= 15 * 3600) {
        off = local - utc;
      } else if (sr == 0 && std::abs(zone) <= 15 * 60) {
        off = int64_t(zone) * 60 + (summer ? 3600 : 0);
      }
      if (g_tz_offset_s.exchange(off) != off || !tz_logged) {
        tz_logged = true;
        XELOGI("XPS360 ui7: time zone: kernel {:08x} offset {} s (dst {}), system "
               "service {:08x} zone {} min summer {} -> {} s",
               uint32_t(kr), local - utc, dst, uint32_t(sr), zone, summer, off);
      }
    }
    int online = 0;
    const int fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd >= 0) {
      sockaddr_in to{};
      to.sin_family = AF_INET;
      to.sin_port = htons(53);
      to.sin_addr.s_addr = htonl(0x01010101);  // 1.1.1.1
      if (connect(fd, reinterpret_cast<sockaddr*>(&to), sizeof(to)) == 0) {
        sockaddr_in me{};
        socklen_t len = sizeof(me);
        if (getsockname(fd, reinterpret_cast<sockaddr*>(&me), &len) == 0 &&
            me.sin_addr.s_addr != 0) {
          online = 1;
        }
      }
      close(fd);
    }
    if (net_state_.exchange(online) != online) {
      XELOGI("XPS360 ui: network {}", online ? "up" : "down");
    }
    if (cvars::ps5_ui_battery_byte >= 0 && cvars::ps5_ui_battery_byte < 128) {
      alignas(16) uint8_t data[128] = {};
      const int32_t h = XPS360PadHandle();
      if (h >= 0 && scePadReadState(h, data) >= 0 && data[76]) {
        const uint8_t b = data[cvars::ps5_ui_battery_byte];
        battery_.store(std::min(10, b & 0x0F));
        charging_.store((b & 0x10) != 0);
      }
    }
    std::this_thread::sleep_for(std::chrono::seconds(5));
  }
}

// ------------------------------------------------------------ hero (ui5)
int MetroHome::HeroGame() const {
  if (hero_games_.empty()) return play_index_;
  // 7 s per game (1.2 s crossfade), the last played first.
  const int n = int(hero_games_.size());
  // The name changes half way through the 1.2 s crossfade.
  const double t = std::max(0.0, now_ - hero_t0_ - 0.6);
  const int k = int(std::floor(t / 7.0)) % n;
  return hero_games_[std::max(0, k)];
}

// The living hero tile: the recent games' 1280x720 backgrounds, each slowly
// panning and zooming (Ken Burns, a 20 s cycle) and crossfading to the next.
void MetroHome::DrawHero(Canvas& cv, const Item& b) {
  cv.Rect(b.x, b.y, b.w, b.h, Color::Hex(0x000000));
  const int n = std::max<int>(1, int(hero_games_.size()));
  const double slot = 7.0, fade = 1.2;
  const double t = now_ - hero_t0_;
  const int k = int(std::floor(t / slot));
  const double in_slot = t - k * slot;
  auto draw_one = [&](int game, double age, float alpha) {
    if (game < 0 || alpha <= 0.003f) return;
    const ArtTex* at = nullptr;
    TextureId tex = Art(game, art::Kind::kBackground, &at);
    if (tex == kAnyTexture) tex = Art(game, art::Kind::kBoxart, &at);
    if (tex == kAnyTexture || !at || at->w <= 0) {
      if (game < int(icons_.size()) && icons_[game] != kAnyTexture) {
        cv.SetOpacity(alpha * cv.opacity());
        const float s = std::min(64.0f, b.h * 0.5f);
        cv.Image(icons_[game], b.x + b.w / 2 - s / 2, b.y + b.h * 0.42f - s / 2, s, s, 3);
      }
      return;
    }
    // Ken Burns: zoom 1.06 -> 1.18 and a drift across, 20 s a cycle,
    // smooth (sine), a different direction per game.
    const double ph = std::fmod(age / 20.0 + game * 0.37, 1.0);
    const float z = 1.06f + 0.12f * float(0.5 - 0.5 * std::cos(ph * 6.2831853));
    const float dir = (game & 1) ? 1.0f : -1.0f;
    const float pan = float(std::sin(ph * 6.2831853)) * 0.5f;
    float u0, v0, u1, v1;
    const float want = b.w / b.h, have = float(at->w) / float(at->h);
    float uw = 1.0f, vh = 1.0f;
    if (have > want) uw = want / have; else vh = have / want;
    uw /= z;
    vh /= z;
    const float cx = 0.5f + dir * pan * (1.0f - uw) * 0.9f;
    const float cy = 0.45f + pan * 0.4f * (1.0f - vh);
    u0 = std::clamp(cx - uw / 2, 0.0f, 1.0f - uw);
    v0 = std::clamp(cy - vh / 2, 0.0f, 1.0f - vh);
    u1 = u0 + uw;
    v1 = v0 + vh;
    const float fadein = anim::Progress(now_, at->arrived, 0, 0.25);
    const Color c = Color::Hex(0xFFFFFF, alpha * fadein);
    const Color cs[4] = {c, c, c, c};
    cv.ImageUV(tex, b.x, b.y, b.w, b.h, u0, v0, u1, v1, cs);
  };
  const int cur = hero_games_.empty() ? play_index_ : hero_games_[k % n];
  const int prev = hero_games_.empty() ? -1 : hero_games_[(k + n - 1) % n];
  const float base = cv.opacity();
  if (n > 1 && k > 0 && in_slot < fade && prev != cur) {
    // The previous one stays under while the new one fades in.
    draw_one(prev, t, 1.0f);
    cv.SetOpacity(base);
    draw_one(cur, t, anim::Apply(Ease::kSmootherstep, float(in_slot / fade)));
  } else {
    draw_one(cur, t, 1.0f);
  }
  cv.SetOpacity(base);
  // The disc badge of the 360's "Play <game>" tile.
  const float bx = b.x + b.w - 18, by = b.y + 17;
  cv.Disc(bx, by, 10, Color::Hex(0xFFFFFF, 0.95f));
  cv.Ring(bx, by, 4.5f, 2.2f, Color::Hex(0x1A1A1A));
}

// ------------------------------------------------------------ themes (ui5)
void MetroHome::LoadThemes() {
  themes_ = {{"Metro", nullptr, {}},
             {"Bubbles orange", "Theme0/Wallpaper1.jpg", {}},
             {"Bubbles green", "Theme0/Wallpaper2.jpg", {}},
             {"Bubbles blue", "Theme0/Wallpaper3.jpg", {}},
             {"Bubbles purple", "Theme0/Wallpaper4.jpg", {}},
             {"Aura", "Theme1/Wallpaper1.jpg", {}},
             {"City amber", "Theme2/Wallpaper1.jpg", {}},
             {"City green", "Theme2/Wallpaper2.jpg", {}},
             {"City blue", "Theme2/Wallpaper3.jpg", {}},
             {"City purple", "Theme2/Wallpaper4.jpg", {}}};
  const std::string chosen =
      launcher::Trim(launcher::ReadSmallFile("/data/xps360/launcher/theme.txt"));
  for (size_t i = 1; i < themes_.size(); ++i) {
    if (chosen == themes_[i].file) wall_ = int(i);
  }
  theme_prev_ = theme_focus_ = wall_;
  // The green bubbles are the library's own (dash_wall_): shared.
  // Decode the others on a thread (a 1280x720 JPEG ~15 ms each), the chosen
  // one first; the frame thread uploads one a frame.
  std::vector<std::pair<int, std::string>> jobs;
  for (size_t i = 1; i < themes_.size(); ++i) {
    jobs.push_back({int(i), themes_[i].file});
  }
  std::stable_sort(jobs.begin(), jobs.end(),
                   [this](const auto& a, const auto& b) { return a.first == wall_ && b.first != wall_; });
  std::thread([this, jobs] {
    __real_pthread_set_name_np(pthread_self(), "XPS360 UI themes");
    for (const auto& [i, file] : jobs) {
      const std::string data = launcher::ReadSmallFile(
          std::string("/data/xps360/launcher/dash/themes/") + file);
      if (data.empty()) continue;
      int w = 0, h = 0, n = 0;
      uint8_t* px = stbi_load_from_memory(reinterpret_cast<const uint8_t*>(data.data()),
                                          int(data.size()), &w, &h, &n, 4);
      if (!px) continue;
      Image img;
      img.w = w;
      img.h = h;
      img.rgba.assign(px, px + size_t(w) * h * 4);
      stbi_image_free(px);
      std::lock_guard<std::mutex> lock(theme_mutex_);
      theme_decoded_.push_back({i, std::move(img)});
    }
  }).detach();
  XELOGI("XPS360 ui: theme {} ({} themes)", themes_[wall_].name, themes_.size());
}

void MetroHome::UpdateThemes() {
  std::pair<int, Image> one{-1, {}};
  {
    std::lock_guard<std::mutex> lock(theme_mutex_);
    // ui7: one parallax layer a frame (of the theme still chosen).
    while (!layers_decoded_.empty()) {
      LayerImage li = std::move(layers_decoded_.front());
      layers_decoded_.erase(layers_decoded_.begin());
      if (li.serial != layers_serial_.load()) continue;
      Layer l;
      l.depth = li.depth;
      l.panel = li.panel;
      l.pic.id = renderer_->CreateTexture(li.img.w, li.img.h, li.img.rgba.data());
      l.pic.w = li.img.w;
      l.pic.h = li.img.h;
      layers_.push_back(l);
      break;
    }
    if (theme_decoded_.empty()) return;
    one = std::move(theme_decoded_.front());
    theme_decoded_.erase(theme_decoded_.begin());
  }
  DashPic& pic = themes_[one.first].pic;
  pic.id = renderer_->CreateTexture(one.second.w, one.second.h, one.second.rgba.data());
  pic.w = one.second.w;
  pic.h = one.second.h;
}

// The background of a theme: the Metro grey studio, or its wallpaper (the
// grey until the wallpaper has loaded).
void MetroHome::DrawBackground(Canvas& cv, int theme, float opacity) {
  if (opacity <= 0.003f) return;
  const MetroTheme& t = theme_;
  const DashPic* pic = theme > 0 && theme < int(themes_.size()) ? &themes_[theme].pic : nullptr;
  cv.SetOpacity(opacity);
  if (pic && pic->id != kAnyTexture) {
    const Color w[4] = {Color::Hex(0xFFFFFF), Color::Hex(0xFFFFFF), Color::Hex(0xFFFFFF),
                        Color::Hex(0xFFFFFF)};
    cv.ImageUV(pic->id, 0, 0, 1280, 720, 0, 0, 1, 1, w);
    DrawLayers(cv, theme, 1.0f, 720.0f);  // ui7: City / Aura parallax
  } else {
    cv.VerticalGradient(0, 0, 1280, 720, t.bg_y, t.bg_c, 6);
  }
  cv.SetOpacity(1.0f);
}

void MetroHome::DrawThemePage(Canvas& cv, float e) {
  const float dy = 30.0f * (1.0f - e);
  // Its own full screen: the focused theme as the live preview (covers the
  // pivots underneath), dimmed - XPS360 bg: the backdrop system draws it
  // (DrawOverlays), the profile corner too.
  cv.SetOpacity(e);
  cv.Text(Font::kLight, 36, 153, 152 + dy, Color::Hex(0xFFFFFF), "Theme");
  cv.Text(Font::kSemilight, 18, 155, 180 + dy, Color::Hex(0xD8D8D8),
          "The dashboard's own wallpapers, from your console's system update. "
          "Home and games use the one you choose.");
  // 5 x 2 cards, 16:9.
  const float cw = 184, ch = 104, gap = 14, x0 = 153, y0 = 214 + dy;
  for (int i = 0; i < int(themes_.size()); ++i) {
    const float x = x0 + (i % 5) * (cw + gap), y = y0 + (i / 5) * (ch + 46);
    const bool f = i == theme_focus_;
    const float g = f ? 6.0f : 0.0f;
    if (f) cv.Shadow(x - g + 4, y - g + 6, cw + 2 * g, ch + 2 * g, 0, 7, Color::Hex(0x000000, 0.55f));
    const DashPic& pic = themes_[i].pic;
    if (i == 0 || pic.id == kAnyTexture) {
      const MetroTheme& t = theme_;
      cv.Rect(x - g, y - g, cw + 2 * g, ch + 2 * g, i == 0 ? t.bg_c[2] : Color::Hex(0x3A3A3A));
      if (i == 0) {
        cv.Rect(x - g + (cw + 2 * g) * 0.18f, y - g + (ch + 2 * g) * 0.3f,
                (cw + 2 * g) * 0.2f, (ch + 2 * g) * 0.42f, t.tile);
        cv.Rect(x - g + (cw + 2 * g) * 0.4f, y - g + (ch + 2 * g) * 0.3f,
                (cw + 2 * g) * 0.42f, (ch + 2 * g) * 0.42f, Color::Hex(0x2A2A2A));
      }
    } else {
      const Color w[4] = {Color::Hex(0xFFFFFF), Color::Hex(0xFFFFFF), Color::Hex(0xFFFFFF),
                          Color::Hex(0xFFFFFF)};
      cv.ImageUV(pic.id, x - g, y - g, cw + 2 * g, ch + 2 * g, 0, 0, 1, 1, w);
    }
    if (f) cv.Stroke(x - g, y - g, cw + 2 * g, ch + 2 * g, 0, 1.5f, Color::Hex(0xFFFFFF));
    std::string name = themes_[i].name;
    if (i == wall_) name += "  •";
    cv.Text(Font::kSemilight, 17, x, y + ch + g + 24, Color::Hex(0xFFFFFF, f ? 1.0f : 0.8f),
            name, 0, cw);
  }
  cv.SetOpacity(1.0f);
}

// mode 0 = settled, 1 = turning in (from t0 = its start), 2 = turning out.
void MetroHome::DrawMetroPage(Canvas& cv, int pivot, int mode, double t0,
                              int dir) {
  const MetroTheme& t = theme_;
  const std::vector<Item> items = Items(pivot);
  std::vector<int> order(items.size());
  std::vector<float> amount(items.size(), 0.0f);
  for (size_t i = 0; i < items.size(); ++i) {
    order[i] = int(i);
    amount[i] = Grow(pivot, int(i));
  }
  std::stable_sort(order.begin(), order.end(),
                   [&](int a, int b) { return amount[a] < amount[b]; });
  for (int i : order) {
    const Item& base = items[i];
    float angle = 0, opacity = 1;
    if (mode != 0) {
      const float col = std::max(0.0f, (base.x - t.col_x[0]) / 220.0f);
      if (mode == 1) {
        const float e = anim::ExpoOut(
            anim::Progress(now_, t0, t.stagger_in_s * col, t.turn_in_s));
        angle = t.turn_in_deg * (1.0f - e);
        opacity = std::clamp(e * 1.6f, 0.0f, 1.0f);
      } else {
        const float e = anim::ExpoIn(
            anim::Progress(now_, t0, t.stagger_out_s * col, t.turn_out_s));
        angle = t.turn_out_deg * e;
        opacity = 1.0f - e;
      }
      if (opacity <= 0.003f) continue;
    }
    // XPS360 uifix1 (user: the focus on a new pivot came late): the lift
    // shows while the page turns in too. It was 0 until the page had been in
    // for a whole second ("moving"), so the first tile looked unfocused and
    // D-pad moves in that second showed nothing.
    const float a = amount[i];
    // Focus lift: the small tile's 1.075 (V2) as a fixed growth per side, so
    // the big hero tile does not grow over its neighbours.
    const float grow_x = 171.0f * (t.focus_scale - 1.0f) * 0.5f * a;
    const float grow_y = 127.0f * (t.focus_scale - 1.0f) * 0.5f * a;
    float nx = base.x - grow_x, ny = base.y - grow_y;
    float nw = base.w + 2 * grow_x, nh = base.h + 2 * grow_y;
    if (!start_key_.empty() && pivot == start_pivot_ && i == start_item_) {
      const double d = now_ - start_t0_;  // the press: 0.97 and back
      const float k =
          d < 0.08 ? 1.0f - 0.03f * float(d / 0.08)
                   : 0.97f + 0.03f * anim::Progress(now_, start_t0_, 0.08, 0.16);
      nx += nw * 0.5f * (1 - k);
      ny += nh * 0.5f * (1 - k);
      nw *= k;
      nh *= k;
    }
    if (angle != 0) {
      // Turnstile: swings about the screen edge (left forward, right back).
      const float hinge = dir >= 0 ? 0.0f : 1280.0f;
      const float rad = angle * 3.14159265f / 180.0f * (dir >= 0 ? 1.0f : -1.0f);
      auto project = [&](float x, float& depth) {
        const float d = x - hinge;
        depth = std::max(1.0f + d * std::sin(rad) / t.turn_depth, 0.2f);
        return hinge + d * std::cos(rad) / depth;
      };
      float d0, d1;
      const float x0 = project(nx, d0), x1 = project(nx + nw, d1);
      const float s = 2.0f / (d0 + d1);
      const float cy = ny + nh * 0.5f;
      nx = std::min(x0, x1);
      nw = std::fabs(x1 - x0);
      nh *= s;
      ny = 360 + (cy - 360) * s - nh * 0.5f;
    }
    if (nw < 0.5f || nh < 0.5f) continue;
    cv.SetOpacity(opacity);
    if (a > 0.001f) {
      cv.Shadow(nx + t.shadow_dx, ny + t.shadow_dy, nw, nh, 0, t.shadow_sigma,
                t.shadow.WithAlpha(a));
    }
    cv.SetTransform(
        Canvas::MapRect(base.x, base.y, base.w, base.h, nx, ny, nw, nh));
    DrawTile(cv, pivot, i, base, a);
    cv.ResetTransform();
  }
  cv.SetOpacity(1.0f);
}

void MetroHome::DrawTile(Canvas& cv, int pivot, int index, const Item& b,
                         float amount) {
  const MetroTheme& t = theme_;
  bool picture = false;
  std::string label;
  if (pivot == kHome && index == kHero && HeroGame() >= 0) {
    DrawHero(cv, b);  // ui5: the living hero tile
    picture = true;
    const int game = HeroGame();
    label = game == play_index_ ? TF("Continue {}", Title(game)) : Title(game);
  } else if (pivot == kHome) {
    const int game = HomeGame(index);
    cv.Rect(b.x, b.y, b.w, b.h, t.tile);
    if (game >= 0) {
      // Real pictures where we have them: the 16:9 background, else box art.
      // The Play tile shows the box art, the others the background.
      const art::Kind first =
          index == kPlay ? art::Kind::kBoxart : art::Kind::kBackground;
      const art::Kind second =
          index == kPlay ? art::Kind::kBackground : art::Kind::kBoxart;
      const ArtTex* at = nullptr;
      TextureId tex = Art(game, first, &at);
      if (tex == kAnyTexture) tex = Art(game, second, &at);
      if (tex != kAnyTexture) {
        cv.Rect(b.x, b.y, b.w, b.h, Color::Hex(0x000000));
        DrawPicture(cv, tex, at, b.x, b.y, b.w, b.h, 1.0f);
        picture = true;
      } else if (game < int(icons_.size()) && icons_[game] != kAnyTexture) {
        const float s = std::min(64.0f, b.h * 0.5f);
        cv.Image(icons_[game], b.x + b.w / 2 - s / 2, b.y + b.h * 0.42f - s / 2,
                 s, s, 3);
      } else {
        DrawSystemIcon(cv, 100, b.x + b.w / 2, b.y + b.h * 0.42f);
      }
      label = index == kPlay ? TF("Play {}", Title(game)) : Title(game);
      if (index == kPlay || index == kHero) {
        // The disc badge of the 360's "Play <game>" tile.
        const float bx = b.x + b.w - 18, by = b.y + 17;
        cv.Disc(bx, by, 10, Color::Hex(0xFFFFFF, 0.95f));
        cv.Ring(bx, by, 4.5f, 2.2f, Color::Hex(0x1A1A1A));
      }
    } else {
      DrawHomeTile(cv, index, b);
      switch (index) {
        case kPlay:
        case kHero:
          label = "No games";
          break;
        case kPins:
          label = "My Pins";
          break;
        case kRecent:
          label = "Recent";
          break;
        case kMyGames:
          label = "My Games";
          break;
        case kSettingsTile:
          label = "Settings";
          break;
        case kAddGames:
          label = "Add Games";
          break;
        default:
          label = "";
          break;
      }
    }
  } else {
    cv.Rect(b.x, b.y, b.w, b.h, t.tile);
    DrawSystemIcon(cv, 10 + index, b.x + b.w / 2, b.y + b.h * 0.42f);
    label = kSettingNames[index & 7];
  }
  if (amount > 0.001f) {
    const float s = t.sheen * amount;
    const Color corners[4] = {Color::Hex(0xFFFFFF, s), Color::Hex(0xFFFFFF, s * 0.2f),
                              Color::Hex(0xFFFFFF, 0.0f),
                              Color::Hex(0xFFFFFF, s * 0.2f)};
    cv.Rect(b.x, b.y, b.w, b.h, corners);
  }
  if (picture) {
    // A dark band behind the label, only on pictures.
    const Color band[4] = {Color::Hex(0x000000, 0.0f), Color::Hex(0x000000, 0.0f),
                           Color::Hex(0x000000, 0.62f), Color::Hex(0x000000, 0.62f)};
    cv.Rect(b.x, b.y + b.h - 40, b.w, 40, band);
  }
  if (!label.empty()) {
    cv.Text(Font::kSemilight, t.label_size, b.x + t.label_inset,
            b.y + b.h - t.label_baseline, t.label, label, 0,
            b.w - 2 * t.label_inset);
  }
}

void MetroHome::DrawHomeTile(Canvas& cv, int tile, const Item& b) {
  const float cx = b.x + b.w / 2, cy = b.y + b.h * 0.42f;
  switch (tile) {
    case kPins:
      DrawSystemIcon(cv, 1, cx, cy);
      break;
    case kRecent:
      DrawSystemIcon(cv, 2, cx, cy);
      break;
    case kMyGames:
      // ui4 (user): as Metro 17559 - a plain green tile, one white icon, no
      // game icons on it.
      DrawSystemIcon(cv, 3, cx, cy);
      break;
    case kSettingsTile:
      DrawSystemIcon(cv, 4, cx, cy);
      break;
    case kAddGames:
      DrawSystemIcon(cv, 5, cx, cy);
      break;
    default:
      DrawSystemIcon(cv, 100, cx, cy);
      break;
  }
}

// Tile icons: Fluent UI System Icons, Filled (MIT; icons_atlas.h), white.
void MetroHome::DrawSystemIcon(Canvas& cv, int which, float cx, float cy, float size) {
  const Color w = Color::Hex(0xFFFFFF);
  int icon = -1;
  switch (which) {
    case 1: icon = icons::kPin; break;
    case 2: icon = icons::kHistory; break;
    case 3: icon = icons::kXboxController; break;
    case 4: icon = icons::kSettings; break;
    case 5: icon = icons::kAddCircle; break;
    case 10: icon = icons::kDesktop; break;
    case 11: icon = icons::kXboxController; break;  // XPS360 ctrl: Controller
    case 12: icon = icons::kSpeaker2; break;
    case 13: icon = icons::kPerson; break;
    case 14: icon = icons::kHardDrive; break;
    case 15: icon = icons::kApps; break;
    case 16: icon = icons::kArrowSync; break;
    case 17: icon = icons::kInfo; break;
    default: break;
  }
  if (icon >= 0) {
    cv.Icon(icon, cx, cy, size, w);
    return;
  }
  // A disc (no icon for a game yet).
  const float k = size / 48.0f;
  cv.Disc(cx, cy, 19 * k, w);
  cv.Disc(cx, cy, 6.5f * k, theme_.tile);
  cv.Disc(cx, cy, 3 * k, w);
}

void MetroHome::DrawPeekAndSearch(Canvas& cv, float opacity) {
  const MetroTheme& t = theme_;
  if (opacity <= 0.003f) return;
  cv.SetOpacity(opacity);
  // The settings pivot's column peeking in at the right edge (cut off).
  const char* names[3] = {"Settings", "Profile", "System Update"};
  for (int i = 0; i < 3; ++i) {
    const float y = t.row_y[i];
    cv.Rect(t.peek_x, y, 200, t.row_h, t.peek_tile.WithAlpha(t.peek_alpha));
    cv.Text(Font::kSemilight, t.label_size, t.peek_x + t.label_inset,
            y + t.row_h - t.label_baseline, t.label.WithAlpha(0.7f), names[i]);
  }
  // The search tab at the left edge: a magnifier on dark grey; XPS360 ctrl:
  // focused (left of the leftmost tiles) it turns green and grows out of
  // the edge with a shadow, as a focused 360 tile.
  {
    const float k = anim::Apply(Ease::kExpoOut, anim::Progress(now_, search_t0_, 0, 0.16));
    const float g = search_focus_ ? k : 1.0f - k;
    const float w = t.search_w + 10.0f * g, h = t.search_h + 8.0f * g;
    const float y = t.search_y - 4.0f * g;
    if (g > 0.01f) cv.Shadow(0, y + t.shadow_dy * g, w + 3, h, 0, 7, t.shadow.WithAlpha(0.55f * g));
    cv.Rect(0, y, w, h, Mix(Color::Hex(0x4A4A4C), t.tile, g));
    if (g > 0.01f) {
      const Color sheen[4] = {Color::Hex(0xFFFFFF, t.sheen * g), Color::Hex(0xFFFFFF, 0.05f * g),
                              Color::Hex(0xFFFFFF, 0.0f), Color::Hex(0xFFFFFF, 0.05f * g)};
      cv.Rect(0, y, w, h, sheen);
    }
    cv.Icon(icons::kSearch, w * 0.5f, y + h * 0.5f, 26 + 4 * g,
            Mix(Color::Hex(0xE6E6E6), Color::Hex(0xFFFFFF), g));
  }
  cv.SetOpacity(1.0f);
}

// ------------------------------------------------------------ library
void MetroHome::DrawLibraryBackground(Canvas& cv, float opacity) {
  const LibraryTheme& l = lib_;
  cv.SetOpacity(opacity);
  const DashPic* chosen =
      wall_ > 0 && wall_ < int(themes_.size()) && themes_[wall_].pic.id != kAnyTexture
          ? &themes_[wall_].pic
          : nullptr;
  if (chosen) {
    // ui5: the chosen theme's wallpaper.
    const Color w[4] = {Color::Hex(0xFFFFFF), Color::Hex(0xFFFFFF),
                        Color::Hex(0xFFFFFF), Color::Hex(0xFFFFFF)};
    cv.ImageUV(chosen->id, 0, 0, 1280, 720, 0, 0, 1, 1, w);
    // ui7: the same place as on home (only the tall props show over the
    // floor), so the pivot crossfade never shows them twice.
    DrawLayers(cv, wall_, 1.0f, 720.0f);
  } else if (dash_wall_.id != kAnyTexture) {
    // The real green-bubbles wallpaper (Theme0), unpacked on the console.
    const Color w[4] = {Color::Hex(0xFFFFFF), Color::Hex(0xFFFFFF),
                        Color::Hex(0xFFFFFF), Color::Hex(0xFFFFFF)};
    cv.ImageUV(dash_wall_.id, 0, 0, 1280, 720, 0, 0, 1, 1, w);
  } else {
    cv.VerticalGradient(0, 0, 1280, 720, l.sky_y, l.sky_c, 5);
    // Glows: dark top-left, lime haze, pale mint light over the horizon.
    cv.Shadow(-300, -300, 700, 500, 0, 160, Color::Hex(0x163C14, 0.65f));
    cv.Shadow(80, 60, 620, 220, 0, 140, Color::Hex(0xB1E536, 0.35f));
    cv.Shadow(330, 250, 640, 160, 0, 110, Color::Hex(0xF2FFF0, 0.6f));
  }
  // The grey floor, its horizon tilting up to the right, and a glow line.
  const float floor[8] = {0, l.floor_left, 1280, l.floor_right, 1280, 720, 0, 720};
  const Color fc[4] = {l.floor_top, l.floor_top, l.floor_bottom, l.floor_bottom};
  cv.Poly4(floor, fc);
  const float glow[8] = {0, l.floor_left - 3, 1280, l.floor_right - 3, 1280,
                         l.floor_right + 2, 0, l.floor_left + 2};
  const Color gc[4] = {Color::Hex(0xFFFFFF, 0.25f), Color::Hex(0xFFFFFF, 0.25f),
                       Color::Hex(0xFFFFFF, 0.0f), Color::Hex(0xFFFFFF, 0.0f)};
  cv.Poly4(glow, gc);
  // Our own orb at the bottom right: a silver sphere with ripple rings.
  const float ox = 1150, oy = 655;
  // ui5 (user): the rings are alive, as the real NXE floor - ellipses lying
  // on the floor (height 0.3 of the width) stream out of the orb's shadow at
  // one steady speed (retail ~85 px/s on a 1920 stage = 57 here), fade in
  // over the first 12 % and out over the last 25 % near radius 307, a 4.8 s
  // cycle; 4 rings, irregular gaps (values from webos-nxe's measurements of
  // retail, MIT: ripples.ts; our own drawing).
  {
    const float base_op = cv.opacity();
    constexpr int kRings = 4;
    const float gaps[kRings] = {0.0f, 0.21f, 0.47f, 0.71f};
    constexpr float kFrom = 26.0f, kTo = 307.0f, kAspect = 0.3f;
    const float fy = oy + 12;  // the orb's shadow on the floor
    for (int i = 0; i < kRings; ++i) {
      const float ph = float(std::fmod(now_ / 4.8 + gaps[i], 1.0));
      const float rx = kFrom + (kTo - kFrom) * ph, ry = rx * kAspect;
      float a = ph < 0.12f ? ph / 0.12f : ph > 0.75f ? (1.0f - ph) / 0.25f : 1.0f;
      a *= 0.18f;  // ui7 (user): softer (was 0.30)
      if (a <= 0.004f) continue;
      const Color rc = Color::Hex(0xFFFFFF, a);
      constexpr int kSeg = 56;
      float px = ox + rx, py = fy;
      for (int k = 1; k <= kSeg; ++k) {
        const float t = 6.2831853f * k / kSeg;
        const float nx = ox + rx * std::cos(t), ny = fy + ry * std::sin(t);
        cv.Line(px, py, nx, ny, 1.1f, rc);
        px = nx;
        py = ny;
      }
    }
    cv.SetOpacity(base_op);
    // A soft highlight breathing on the orb (6 s).
    const float orb_glow = 0.10f + 0.08f * float(0.5 - 0.5 * std::cos(now_ * 6.2831853 / 6.0));
    cv.Shadow(ox - 22, oy - 22, 44, 44, 22, 10, Color::Hex(0xFFFFFF, orb_glow));
  }
  if (dash_orb_.id != kAnyTexture) {
    // The real orb (from the console's own system update).
    const Color w[4] = {Color::Hex(0xFFFFFF), Color::Hex(0xFFFFFF),
                        Color::Hex(0xFFFFFF), Color::Hex(0xFFFFFF)};
    cv.ImageUV(dash_orb_.id, ox - 22, oy - 22, 44, 44, 0, 0, 1, 1, w);
    if (dash_sphere_.id != kAnyTexture) {
      cv.ImageUV(dash_sphere_.id, ox - 20, oy - 20, 40, 40, 0, 0, 1, 1, w);
    }
  } else {
    cv.Disc(ox, oy, 17, Color::Hex(0xB9C4C8));
    cv.Disc(ox, oy - 1, 14, Color::Hex(0xDDE5E8));
    cv.Disc(ox - 5, oy - 6, 5, Color::Hex(0xFFFFFF, 0.85f));
  }
  cv.SetOpacity(1.0f);
}

// A cover: box art, else a drawn green case (header band, icon, title).
void MetroHome::DrawCover(Canvas& cv, int game, float x, float y, float w,
                          float h, float opacity) {
  const ArtTex* at = nullptr;
  const TextureId box = Art(game, art::Kind::kBoxart, &at);
  const float k = w / lib_.card_w;
  cv.SetOpacity(opacity);
  const bool art_done =
      box != kAnyTexture && at && anim::Progress(now_, at->arrived, 0, 0.25) >= 1.0f;
  if (!art_done) DrawGeneratedCase(cv, game, x, y, w, h, k);
  if (box != kAnyTexture) {
    if (art_done) cv.Rect(x, y, w, h, Color::Hex(0xFFFFFF), 3 * k);
    // ui5: the whole face (squeezed when turned), never a cropped strip.
    DrawPicture(cv, box, at, x, y, w, h, 1.0f, true);
  }
  // ui8: a game on a drive that is not connected: greyed, with the reason.
  if (game >= 0 && game < int(games_.size()) && games_[game].missing) {
    cv.SetOpacity(opacity);
    cv.Rect(x, y, w, h, Color::Hex(0x303030, 0.72f), 3 * k);
    if (w > 90) {
      cv.Icon(icons::kUsbStick, x + w / 2, y + h * 0.42f, 44 * k, Color::Hex(0xFFFFFF, 0.85f));
      cv.Text(Font::kSemibold, 17 * k, x + w / 2, y + h * 0.42f + 50 * k,
              Color::Hex(0xFFFFFF),
              games_[game].key.rfind("/mnt/", 0) == 0 ? "Drive not connected" : "Not found",
              0.5f, w - 12);
    }
  }
  cv.SetOpacity(1.0f);
}

// ui7: a cover turned about its near (left) edge in perspective (box w0 x
// h0 at (x, y), its far edge |screen_w| to the right): the far edge is
// shorter, the art follows the turn (cut into strips, each mapped at its
// true depth, so the texture is not skewed), a floor reflection under it.
void MetroHome::DrawCoverTurned(Canvas& cv, int game, float x, float y, float w0,
                                float h0, float screen_w, float opacity) {
  const float D = 3.2f * h0;  // the eye's distance
  auto width_at = [&](float th) {
    return w0 * std::cos(th) * D / (D + w0 * std::sin(th));
  };
  float lo = 0.0f, hi = 1.45f;
  for (int i = 0; i < 24; ++i) {
    const float mid = 0.5f * (lo + hi);
    (width_at(mid) > screen_w ? lo : hi) = mid;
  }
  const float s = std::sin(lo), c = std::cos(lo);
  constexpr int kN = 12;
  float sx[kN + 1], sh[kN + 1];
  for (int k = 0; k <= kN; ++k) {
    const float xo = w0 * float(k) / kN;
    const float f = D / (D + xo * s);
    sx[k] = x + xo * c * f;
    sh[k] = h0 * f;
  }
  const float cy = y + h0 * 0.5f;
  const ArtTex* at = nullptr;
  TextureId tex = Art(game, art::Kind::kBoxart, &at);
  float fade = tex != kAnyTexture && at ? anim::Progress(now_, at->arrived, 0, 0.25) : 0.0f;
  if (tex == kAnyTexture && dash_box_.id != kAnyTexture) {
    tex = dash_box_.id;
    fade = 1.0f;
  }
  const float base = cv.opacity();
  cv.SetOpacity(opacity);
  cv.Shadow(x, y + 6, screen_w, h0, 3, 8, Color::Hex(0x253A3C, 0.33f));
  auto strips = [&](TextureId tx, float alpha, bool reflection) {
    for (int k = 0; k < kN; ++k) {
      const float u0 = float(k) / kN, u1 = float(k + 1) / kN;
      if (reflection) {
        const float t0 = cy + sh[k] * 0.5f + 2, t1 = cy + sh[k + 1] * 0.5f + 2;
        const float xy[8] = {sx[k], t0, sx[k + 1], t1, sx[k + 1], t1 + sh[k + 1] * 0.35f,
                             sx[k], t0 + sh[k] * 0.35f};
        const float uv[8] = {u0, 1, u1, 1, u1, 0.65f, u0, 0.65f};
        const Color top = Color::Hex(0xFFFFFF, lib_.reflection * alpha);
        const Color bot = Color::Hex(0xFFFFFF, 0.0f);
        const Color cs[4] = {top, top, bot, bot};
        cv.ImageQuad(tx, xy, uv, cs);
      } else {
        const float xy[8] = {sx[k], cy - sh[k] * 0.5f, sx[k + 1], cy - sh[k + 1] * 0.5f,
                             sx[k + 1], cy + sh[k + 1] * 0.5f, sx[k], cy + sh[k] * 0.5f};
        const float uv[8] = {u0, 0, u1, 0, u1, 1, u0, 1};
        const Color wc = Color::Hex(0xFFFFFF, alpha);
        const Color cs[4] = {wc, wc, wc, wc};
        cv.ImageQuad(tx, xy, uv, cs);
      }
    }
  };
  const float quad[8] = {sx[0], cy - sh[0] * 0.5f, sx[kN], cy - sh[kN] * 0.5f,
                         sx[kN], cy + sh[kN] * 0.5f, sx[0], cy + sh[0] * 0.5f};
  if (tex != kAnyTexture) {
    strips(tex, fade, true);
    if (fade < 1.0f) {
      const Color g0 = Color::Hex(0x7DBA00), g1 = Color::Hex(0x2F5A00);
      const Color cs[4] = {g0, g0, g1, g1};
      cv.Poly4(quad, cs);
    }
    strips(tex, fade, false);
  } else {
    const Color g0 = Color::Hex(0x9AD400), g1 = Color::Hex(0x2F5A00);
    const Color cs[4] = {g0, g0, g1, g1};
    cv.Poly4(quad, cs);
  }
  // Shading: the face darkens a little toward its far edge (turned away).
  {
    const float k = std::min(0.28f, lo * 0.3f);
    const Color a0 = Color::Hex(0x000000, 0.0f), a1 = Color::Hex(0x000000, k);
    const Color cs[4] = {a0, a1, a1, a0};
    cv.Poly4(quad, cs);
  }
  cv.SetOpacity(base);
}

// Generated case (no box art yet): green, a header band, the icon, title.
void MetroHome::DrawGeneratedCase(Canvas& cv, int game, float x, float y,
                                  float w, float h, float k) {
  if (dash_box_.id != kAnyTexture) {
    // The dashboard's own empty case, with the title's icon and name.
    const Color wh[4] = {Color::Hex(0xFFFFFF), Color::Hex(0xFFFFFF),
                         Color::Hex(0xFFFFFF), Color::Hex(0xFFFFFF)};
    cv.ImageUV(dash_box_.id, x, y, w, h, 0, 0, 1, 1, wh);
    if (game >= 0 && game < int(icons_.size()) && icons_[game] != kAnyTexture) {
      const float s = 96 * k;
      cv.Image(icons_[game], x + w / 2 - s / 2, y + h * 0.48f - s / 2, s, s, 4 * k);
    }
    if (game >= 0 && game < int(games_.size())) {
      cv.Text(Font::kSemilight, 17 * k, x + w / 2, y + h - 18 * k,
              Color::Hex(0x3A3A3A), Title(game), 0.5f, w - 16 * k);
    }
    return;
  }
  const Color grad[4] = {Color::Hex(0xB9EC00), Color::Hex(0xB9EC00),
                         Color::Hex(0x2F5A00), Color::Hex(0x2F5A00)};
  cv.Rect(x, y, w, h, grad, 3 * k);
  cv.Ring(x + w * 0.5f, y + h * 0.48f, w * 0.36f, 2 * k, Color::Hex(0xFFFFFF, 0.12f));
  cv.Ring(x + w * 0.5f, y + h * 0.48f, w * 0.27f, 2 * k, Color::Hex(0xFFFFFF, 0.10f));
  cv.Rect(x, y, w, 26 * k, Color::Hex(0xF2F2F2), 3 * k);
  cv.Rect(x, y + 20 * k, w, 6 * k, Color::Hex(0xF2F2F2));
  cv.Disc(x + 14 * k, y + 13 * k, 7 * k, Color::Hex(0x7DBA00));
  cv.Ring(x + 14 * k, y + 13 * k, 3.5f * k, 1.6f * k, Color::Hex(0xFFFFFF));
  cv.Text(Font::kSemibold, 12 * k, x + 26 * k, y + 18 * k, Color::Hex(0x707070),
          "XBOX 360");
  if (game >= 0 && game < int(icons_.size()) && icons_[game] != kAnyTexture) {
    const float s = 96 * k;
    cv.Image(icons_[game], x + w / 2 - s / 2, y + h * 0.42f - s / 2, s, s, 4 * k);
  } else {
    cv.Disc(x + w / 2, y + h * 0.42f, 34 * k, Color::Hex(0xF4F4F4, 0.9f));
    cv.Disc(x + w / 2, y + h * 0.42f, 11 * k, Color::Hex(0x5E9E00));
  }
  if (game >= 0 && game < int(games_.size())) {
    cv.Text(Font::kSemilight, 17 * k, x + w / 2, y + h - 18 * k,
            Color::Hex(0xFFFFFF), Title(game), 0.5f, w - 16 * k);
  }
}

void MetroHome::DrawLibrary(Canvas& cv, float opacity, float dx, float scale) {
  const LibraryTheme& l = lib_;
  if (opacity <= 0.003f) return;
  // Pose table for whole offsets (measured from the target).
  constexpr int kMax = LibraryTheme::kCovers - 1;
  float X[kMax + 2];
  X[0] = l.x0;
  for (int k = 0; k <= kMax; ++k) {
    X[k + 1] = X[k] + l.card_w * l.wscale[k] + l.cover_gap;
  }
  struct Pose {
    int game;
    float d, x, y, w, h, alpha;
  };
  std::vector<Pose> poses;
  const float pos = covers_.x;
  for (int i = 0; i < int(order_.size()); ++i) {  // ui6: the shown order
    const float d = float(i) - pos;
    if (d < -1.0f || d > float(kMax)) continue;
    float x, ws, hs, alpha = 1.0f;
    if (d < 0) {
      // Behind the focus: flies out left, a little larger, fading.
      const float f = -d;
      x = l.x0 + (-0.38f * 1280.0f - l.x0) * f;
      ws = hs = 1.0f + 0.06f * f;
      alpha = std::max(0.0f, 1.0f - f * 3.0f);  // gone a third of the way
    } else {
      const int k = int(d);
      const float f = d - float(k);
      const int k1 = std::min(k + 1, kMax);
      x = X[k] + (X[k + 1] - X[k]) * f;
      ws = l.wscale[k] + (l.wscale[k1] - l.wscale[k]) * f;
      hs = l.hscale[k] + (l.hscale[k1] - l.hscale[k]) * f;
      if (d > kMax - 1) alpha = kMax - d;
    }
    const float w = l.card_w * ws, h = l.card_h * hs;
    poses.push_back({order_[i], d, x, l.centre_y - h * 0.5f, w, h, alpha});
  }
  // Far ones first, the focused one last.
  std::sort(poses.begin(), poses.end(), [](const Pose& a, const Pose& b) {
    return std::fabs(a.d) > std::fabs(b.d);
  });
  auto place = [&](float x) { return l.x0 + (x - l.x0) * scale + dx; };
  for (const Pose& p : poses) {
    const float x = place(p.x), y = 360 + (p.y - 360) * scale;
    const float w = p.w * scale, h = p.h * scale;
    const float a = p.alpha * opacity;
    if (a <= 0.003f) continue;
    // ui7 (user): a cover never loses its shape (ui5 squeezed far ones
    // into tall strips). The box keeps 219:300 at the pose's height; where
    // the row gives it less width it is turned about its near (left) edge
    // in real perspective: the far edge shorter, the art mapped along it.
    {
      const float bw = h * (219.0f / 300.0f);
      if (w < bw * 0.985f) {
        DrawCoverTurned(cv, p.game, x, y, bw, h, w, a);
        continue;
      }
    }
    // Floor reflection: flipped, 22 %, fading over 55 % of the height.
    const ArtTex* at = nullptr;
    const TextureId box = Art(p.game, art::Kind::kBoxart, &at);
    if (box != kAnyTexture && at) {
      cv.SetOpacity(a * anim::Progress(now_, at->arrived, 0, 0.25));
      const float rh = h * 0.35f;
      const Color rc[4] = {Color::Hex(0xFFFFFF, l.reflection),
                           Color::Hex(0xFFFFFF, l.reflection),
                           Color::Hex(0xFFFFFF, 0.0f), Color::Hex(0xFFFFFF, 0.0f)};
      cv.ImageUV(box, x, y + h + 2, w, rh, 0, 1, 1, 1 - 0.35f, rc);
    } else {
      cv.SetOpacity(a);
      const Color rc[4] = {Color::Hex(0x5E9E00, l.reflection),
                           Color::Hex(0x5E9E00, l.reflection),
                           Color::Hex(0x5E9E00, 0.0f), Color::Hex(0x5E9E00, 0.0f)};
      cv.Rect(x, y + h + 2, w, h * 0.35f, rc);
    }
    cv.SetOpacity(a);
    cv.Shadow(x, y + 6, w, h, 3, 8, Color::Hex(0x253A3C, 0.33f));
    DrawCover(cv, p.game, x, y, w, h, a);
  }
  cv.SetOpacity(opacity);
  // Title + counter.
  // ui6: the view's name (all / My Pins / Recent) and its order.
  const char* view = lib_mode_ == 1   ? "My Pins"
                     : lib_mode_ == 2 ? "Recent"
                     : lib_mode_ == 3 ? "Search"
                                      : "Xbox 360";
  if (style_ != kStyleNxe) {  // ui7: NXE names it in its channel list
  cv.Text(Font::kLight, l.title_size, l.title_x + dx + 1, l.title_baseline + 1.5f,
          Color::Hex(0x000000, 0.3f), view, 0, 0, 3.0f);
  const float vw = cv.Text(Font::kLight, l.title_size, l.title_x + dx, l.title_baseline,
                           Color::Hex(0xFFFFFF), view);
  {
    const std::string by = lib_mode_ == 3 ? "\"" + search_ + "\""
                           : lib_mode_ == 2 || sort_ == 1 ? "by last played" : "by name";
    cv.Text(Font::kSemilight, 18, l.title_x + dx + vw + 15, l.title_baseline + 1.5f,
            Color::Hex(0x000000, 0.3f), by, 0, 0, 2.5f);
    cv.Text(Font::kSemilight, 18, l.title_x + dx + vw + 14, l.title_baseline,
            Color::Hex(0xFFFFFF, 0.85f), by);
  }
  }
  if (order_.empty() && !games_.empty()) {
    cv.Text(Font::kSemilight, 20, l.x0 + dx, 330, Color::Hex(0x2E3A3D),
            lib_mode_ == 1   ? "No pins yet. Press Triangle on a game to pin it to Home."
            : lib_mode_ == 3 ? "No games match. Circle deletes a letter."
                             : "Nothing played yet. Games you play show here, the last one first.",
            0, 1000);
  }
  if (!order_.empty()) {
    const int pos_f = std::clamp(focus_[kGames], 0, int(order_.size()) - 1);
    const int f = order_[pos_f];
    const std::string count = TF("{} of {}  ", pos_f + 1, order_.size());
    const float cw = cv.Text(Font::kSemilight, 19, l.x0 + dx, l.counter_baseline,
                             l.counter, count);
    cv.Text(Font::kSemilight, 19, l.x0 + dx + cw + 1, l.counter_baseline + 1.5f,
            Color::Hex(0x000000, 0.35f), Title(f), 0, 520, 2.5f);
    const float nw = cv.Text(Font::kSemilight, 19, l.x0 + dx + cw, l.counter_baseline,
                             l.counter_name, Title(f), 0, 520);
    // ui5: last played + play time on the caption line.
    const stats::Play play = stats::For(games_[f].key);
    std::string when;
    if (play.last) {
      const int64_t ago = std::max<int64_t>(0, int64_t(std::time(nullptr)) - play.last);
      const int64_t days = ago / 86400;
      when = days == 0   ? i18n::T("played today")
             : days == 1 ? i18n::T("played yesterday")
                         : TF("played {} days ago", days);
      const int64_t m = play.seconds / 60;
      when = TF("{}  \u00b7  {}", when,
                m >= 60 ? TF("{} h {} min", m / 60, m % 60) : TF("{} min", m));
    } else {
      when = "never played";
    }
    if (games_[f].missing) {  // ui8
      when = games_[f].key.rfind("/mnt/", 0) == 0 ? "drive not connected" : "not found";
    }
    cv.Text(Font::kSemilight, 17, l.x0 + dx + cw + nw + 18, l.counter_baseline,
            l.counter, when, 0, 1180 - (l.x0 + dx + cw + nw + 18));
  }
  cv.SetOpacity(1.0f);
}

// ------------------------------------------------------------ details
void MetroHome::DrawDetails(Canvas& cv, float e) {
  const int g = details_;
  if (g < 0 || g >= int(games_.size())) return;
  const Game& game = games_[g];
  const art::Meta meta = art::GetMeta(game.title_id);
  // Full-bleed background art, dimmed; else a dark veil (XPS360 bg: drawn by
  // the backdrop system, DrawOverlays).
  cv.SetOpacity(e);
  const ArtTex* at = nullptr;
  const TextureId bg = Art(g, art::Kind::kBackground, &at);
  const float dy = 30.0f * (1.0f - e);  // content slides up into place
  const float x0 = 153, y0 = 183 + dy;
  const std::string title = Title(g);
  cv.Text(Font::kLight, 36, x0, 152 + dy, Color::Hex(0xFFFFFF), title, 0, 980);
  // Box art (or the drawn case) at the left.
  DrawCover(cv, g, x0, y0, 219, 300, e);
  cv.SetOpacity(e);
  // Play tile under it; ui6: Game Options and Achievements under that
  // (up / down move, the focused one is green).
  const float py = y0 + 310;
  {
    const char* labels[3] = {"Play", "Game Options", "Achievements"};
    const float by[3] = {py, py + 62, py + 106}, bh[3] = {56, 40, 40};
    for (int i = 0; i < 3; ++i) {
      const bool f = details_btn_ == i;
      if (f) cv.Shadow(x0 + 3, by[i] + 5, 219, bh[i], 0, 6, Color::Hex(0x000000, 0.5f));
      cv.Rect(x0, by[i], 219, bh[i], f ? theme_.tile : Color::Hex(0x2C2C2E, 0.88f));
      const float tx = i == 0 ? x0 + 44 : x0 + 16;
      if (i == 0) cv.DrawGlyph(Glyph::kCross, x0 + 24, by[i] + 28, 11, Color::Hex(0xFFFFFF));
      cv.Text(Font::kSemilight, i == 0 ? 22 : 18, tx, by[i] + bh[i] / 2 + (i == 0 ? 8 : 6.5f),
              Color::Hex(0xFFFFFF), labels[i]);
    }
    if (IsPinned(g)) {  // ui6: pinned mark on the box art
      cv.Disc(x0 + 219 - 16, y0 + 16, 12, Color::Hex(0x000000, 0.55f));
      cv.Icon(icons::kPin, x0 + 219 - 16, y0 + 16, 16, Color::Hex(0xFFFFFF));
    }
  }
  // A dark scrim behind the text column, so it reads on any background.
  if (bg != kAnyTexture) {
    cv.Shadow(392, y0 - 6, 760, 430, 6, 18, Color::Hex(0x000000, 0.45f));
    cv.Rect(392, y0 - 6, 760, 430, Color::Hex(0x0C0C0C, 0.62f), 6);
  }
  // Facts.
  const float fx = 410;
  float y = y0 + 20;
  auto fact = [&](const std::string& k, const std::string& v) {
    if (v.empty()) return;
    const float kw = cv.Text(Font::kSemilight, 18, fx, y, Color::Hex(0xB8B8B8),
                             TF("{}  ", i18n::T(k)));  // XPS360 lang
    cv.Text(Font::kSemilight, 18, fx + kw, y, Color::Hex(0xFFFFFF), v, 0, 640);
    y += 28;
  };
  fact("Publisher", meta.publisher);
  fact("Developer", meta.developer);
  fact("Released", meta.release);
  const stats::Play play = stats::For(game.key);
  if (play.last) {
    char buf[64];
    const std::tm tmv = LocalTm(play.last);  // ui7: time zone
    // XPS360 lang: English as before; other languages a numeric date.
    std::strftime(buf, sizeof(buf),
                  i18n::Current() == i18n::kEnglish ? "%d %b %Y" : "%Y-%m-%d", &tmv);
    fact("Last played", buf);
    const int64_t m = play.seconds / 60;
    const std::string t = m >= 60 ? TF("{} h {} min", m / 60, m % 60) : TF("{} min", m % 60);
    fact("Play time", play.sessions == 1 ? TF("{} (1 session)", t)
                                         : TF("{} ({} sessions)", t, play.sessions));
  } else {
    fact("Last played", "never");
  }
  // ui5: achievements from the game's SPA + this console's unlocks.
  if (details_ach_game_ != g || now_ - details_ach_t_ > 2.0) {
    details_ach_game_ = g;  // read every 2 s, not every frame
    details_ach_t_ = now_;
    details_ach_ = profile::ForTitle(game.title_id);
  }
  const profile::GameAchievements& ach = details_ach_;
  const bool trophies = cvars::ps5_achievement_style == 1;  // XPS360 trophy
  if (trophies && (ach.known || ach.unlocked)) {
    trophy::Counts tc;
    for (const auto& a : ach.list) {
      if (a.unlocked) ++tc.n[trophy::TierFor(a.gamerscore)];
    }
    const bool plat = ach.known && ach.total > 0 && ach.unlocked == ach.total;
    const std::string pct =
        TF("{} %  ({} of {})", ach.total ? ach.unlocked * 100 / ach.total : 0, ach.unlocked,
           ach.total);
    const float kw = cv.Text(Font::kSemilight, 18, fx, y, Color::Hex(0xB8B8B8),
                             TF("{}  ", i18n::T("Trophies")));  // XPS360 lang
    float tx = fx + kw + cv.Text(Font::kSemilight, 18, fx + kw, y, Color::Hex(0xFFFFFF), pct) + 18;
    for (int t = trophy::kPlatinum; t >= trophy::kBronze; --t) {
      const int n = t == trophy::kPlatinum ? (plat ? 1 : 0) : tc.n[t];
      DrawTier(cv, tx + 11, y - 6, 22, t);
      tx += 26 + cv.Text(Font::kSemilight, 18, tx + 26, y, Color::Hex(0xFFFFFF),
                         std::to_string(n)) + 14;
    }
    y += 28;
  } else if (ach.known || ach.unlocked) {
    fact("Achievements", TF("{} of {} unlocked,  G {} of {}", ach.unlocked, ach.total,
                            ach.score_unlocked, ach.score_total));
  }
  if (game.title_id) fact("Title ID", fmt::format("{:08X}", game.title_id));
  y += 14;
  if (!ach.list.empty()) {
    // The newest unlocks first, then the next ones to get (up to 4 rows).
    for (size_t i = 0; i < ach.list.size() && i < 4; ++i) {
      const profile::Achievement& a = ach.list[i];
      const Color ic = a.unlocked ? Color::Hex(0xFFFFFF) : Color::Hex(0x8A8A8A);
      cv.Icon(a.unlocked ? icons::kTrophy : icons::kLockClosed, fx + 9, y - 6, 18, ic);
      const bool secret = !a.unlocked && (a.secret || a.name.empty());  // ui7
      const float aw = cv.Text(Font::kSemilight, 17, fx + 26, y, ic,
                               secret ? "Secret achievement" : a.name, 0, 470);
      if (trophies) {  // XPS360 trophy: its tier
        DrawTier(cv, fx + 26 + aw + 20, y - 6, 20, trophy::TierFor(a.gamerscore));
      } else {
        cv.Text(Font::kSemilight, 17, fx + 26 + aw + 10, y, Color::Hex(0xB8B8B8),
                fmt::format("{}G", a.gamerscore));
      }
      y += 25;
    }
    y += 10;
  }
  if (!meta.description.empty()) {
    const int lines = std::max(2, int((y0 + 410 - y) / 27));
    cv.TextWrapped(Font::kSemilight, 18, fx, y, 27, 700, lines, Color::Hex(0xE2E2E2),
                   meta.description);
  }  // ui4 (user): nothing about details that are not there (offline)
  // ui7: the profile corner on the details page too (XPS360 bg: drawn once
  // over every page, DrawOverlays).
  cv.SetOpacity(1.0f);
}

void MetroHome::DrawFooter(Canvas& cv) {
  const MetroTheme& t = theme_;
  struct Hint {
    Glyph g;
    const char* text;
  };
  std::vector<Hint> hints;
  const int page = shown_page_;
  const bool library =
      page == kGames && details_ < 0 && !theme_page_ && pages_.empty() && !popup_;
  bool keyboard = false;  // ui7
  if (popup_) {
    hints = {{Glyph::kCross, "Select"}, {Glyph::kCircle, "Back"}};
  } else if (kb_open_ && kb_mode_ == 1) {  // XPS360 ui9: text keyboard
    keyboard = true;
    hints = {{Glyph::kCross, "Type"}, {Glyph::kCircle, kb_text_.empty() ? "Cancel" : "Delete"},
             {Glyph::kSquare, kb_caps_ ? "Lower case" : "Capitals"},
             {Glyph::kTriangle, "Space"}};
  } else if (kb_open_) {
    keyboard = true;
    hints = {{Glyph::kCross, "Type"}, {Glyph::kCircle, search_.empty() ? "Back" : "Delete"},
             {Glyph::kTriangle, "Space"}};
  } else if (theme_page_) {
    hints = {{Glyph::kCross, "Choose"}, {Glyph::kCircle, "Back"}};
  } else if (!pages_.empty()) {
    const Page& pg = *pages_.back();
    const Row* r = pg.focus >= 0 && pg.focus < int(pg.rows.size()) ? &pg.rows[pg.focus] : nullptr;
    if (pg.kind == PageKind::kController) {  // XPS360 ctrl
      if (ctrl_.capture) {
        hints = {{Glyph::kCircle, "Cancel"}};
      } else if (ctrl_.focus < 100) {
        hints = {{Glyph::kCross, "Change"}, {Glyph::kCircle, "Back"},
                 {Glyph::kTriangle, "Standard button"}};
      } else {
        hints = {{Glyph::kCross, "Select"}, {Glyph::kCircle, "Back"}};
      }
    } else if (pg.kind == PageKind::kBrowser) {  // ui8: Add Games
      const BrowserRow* b =
          br_focus_ >= 0 && br_focus_ < int(br_rows_.size()) ? &br_rows_[br_focus_] : nullptr;
      if (br_scanning_.load()) {
        hints = {{Glyph::kCircle, "Stop"}};
      } else {
        hints = {{Glyph::kCross, b && b->kind == BrowserRow::kGame ? "Add" : "Open"},
                 {Glyph::kCircle, br_dir_.empty() ? "Back" : "Up"}};
        if (!br_dir_.empty() || (b && (b->kind == BrowserRow::kUsb || b->kind == BrowserRow::kExt))) {
          hints.push_back({Glyph::kTriangle, br_dir_.empty() ? "Scan this drive" : "Scan this folder"});
        }
      }
    } else if (r && (r->kind == Row::kToggle || r->kind == Row::kChoice)) {
      hints = {{Glyph::kCross, "Change"}, {Glyph::kCircle, "Back"}};
    } else if (r && r->kind == Row::kAction) {
      hints = {{Glyph::kCross, "Select"}, {Glyph::kCircle, "Back"}};
    } else {
      hints = {{Glyph::kCircle, "Back"}};
    }
  } else if (details_ >= 0) {
    hints = {{Glyph::kCross, details_btn_ == 0 ? "Play" : "Select"},
             {Glyph::kCircle, "Back"},
             {Glyph::kTriangle, IsPinned(details_) ? "Unpin" : "Pin"}};
  } else if (library) {
    hints = {{Glyph::kCross, "Select"},
             {Glyph::kCircle, lib_mode_ == 3 ? "All Games" : "Back"},
             {Glyph::kSquare, "Game Details"},
             {Glyph::kTriangle, IsPinned(FocusGame()) ? "Unpin" : "Pin"}};
  } else if (page == kHome && search_focus_) {  // XPS360 ctrl: the search tab
    hints = {{Glyph::kCross, "Search"}};
  } else if (page == kHome && HomeGame(focus_[kHome]) >= 0) {
    hints = {{Glyph::kCross, "Select"}, {Glyph::kSquare, "Game Details"}};
  } else if (page == kHome) {
    hints = {{Glyph::kCross, "Select"}};
  } else {
    hints = {{Glyph::kCross, "Select"}, {Glyph::kCircle, "Back"}};
  }
  // On the library the floor is light: dark text there (ui7: and on every
  // NXE channel; Blades start inside the open blade).
  const bool floor = (library || keyboard ||
                      (style_ == kStyleNxe && details_ < 0 && !theme_page_ && pages_.empty() &&
                       !popup_)) &&
                     style_ != kStyleBlades;
  const Color ink = floor ? Color::Hex(0x2E3A3D) : Color::Hex(0xFFFFFF);
  float x = footer_x_ >= 0 ? footer_x_ : t.hint_x;
  for (const Hint& h : hints) {
    cv.DrawGlyph(h.g, x, t.hint_y, t.hint_r, ink);
    if (!floor) {
      cv.Text(Font::kSemilight, 20, x + 20.8f, t.hint_y + 8.0f, t.text_shadow,
              h.text, 0, 0, 2.5f);
    }
    x += 20 + cv.Text(Font::kSemilight, 20, x + 20, t.hint_y + 7, ink, h.text) + 30;
  }
  // ui7: small dark keys (Options, R2, the touchpad).
  auto key = [&](const char* name, float kw, const char* text) {
    cv.Shadow(x - 11, t.hint_y - 9, kw, 20, 5, 1.5f, Color::Hex(0x000000, 0.35f));
    cv.Rect(x - 11, t.hint_y - 10, kw, 20, Color::Hex(0x3A3F42), 5);
    const Color gloss[4] = {Color::Hex(0xFFFFFF, 0.28f), Color::Hex(0xFFFFFF, 0.28f),
                            Color::Hex(0xFFFFFF, 0.0f), Color::Hex(0xFFFFFF, 0.0f)};
    cv.Rect(x - 9, t.hint_y - 9, kw - 4, 8, gloss, 4);
    cv.Text(Font::kSemibold, 11, x - 11 + kw / 2, t.hint_y + 4, Color::Hex(0xFFFFFF), name, 0.5f);
    x += kw - 2;
    x += cv.Text(Font::kSemilight, 20, x - 2, t.hint_y + 7, ink, text) + 30;
  };
  if (keyboard) {
    key("R2", 28, "Done");
    return;
  }
  if (library) key("OPTIONS", 62, "Search");
  // XPS360 ctrl: Options on home = search too.
  if (page == kHome && details_ < 0 && !theme_page_ && pages_.empty() && !popup_ &&
      !games_.empty() && !search_focus_) {
    key("OPTIONS", 62, "Search");
  }
  if (library) {
    // ui6: the touchpad = sort, as one small dark key.
    cv.Shadow(x - 11, t.hint_y - 9, 52, 20, 5, 1.5f, Color::Hex(0x000000, 0.35f));
    cv.Rect(x - 11, t.hint_y - 10, 52, 20, Color::Hex(0x3A3F42), 5);
    cv.Text(Font::kSemibold, 11, x + 15, t.hint_y + 4, Color::Hex(0xFFFFFF), "TOUCH", 0.5f);
    x += 50;
    x += cv.Text(Font::kSemilight, 20, x - 2, t.hint_y + 7, ink, "Sort") + 30;
  }
  // ui8: L2 / R2 = a page up / down in Add Games.
  const bool browser = !popup_ && !theme_page_ && !pages_.empty() &&
                       pages_.back()->kind == PageKind::kBrowser && !br_scanning_.load() &&
                       br_rows_.size() > 8;
  if ((library && order_.size() > 1) || browser) {
    // ui4: L2 / R2 = first / last game, as two small dark trigger keys.
    for (const char* key : {"L2", "R2"}) {
      cv.Shadow(x - 11, t.hint_y - 9, 28, 20, 5, 1.5f, Color::Hex(0x000000, 0.35f));
      cv.Rect(x - 11, t.hint_y - 10, 28, 20, Color::Hex(0x3A3F42), 5);
      const Color gloss[4] = {Color::Hex(0xFFFFFF, 0.28f), Color::Hex(0xFFFFFF, 0.28f),
                              Color::Hex(0xFFFFFF, 0.0f), Color::Hex(0xFFFFFF, 0.0f)};
      cv.Rect(x - 9, t.hint_y - 9, 24, 8, gloss, 4);
      cv.Text(Font::kSemibold, 12, x + 3, t.hint_y + 4.5f, Color::Hex(0xFFFFFF), key, 0.5f);
      x += 32;
    }
    cv.Text(Font::kSemilight, 20, x - 2, t.hint_y + 7, ink, browser ? "Page" : "First / Last");
  }
}

// ------------------------------------------------------------ live.png
// The exact pixels on screen (the presenter's capture of our output),
// box-filtered to 960x540. /data/xps360/live.burst ("N") instead writes N
// frames in a row to /data/xps360/burst/NNN_<ui ms>.png (QA of motion).
void MetroHome::WriteLive() {
  // A burst runs on its own thread: the Run loop (remote pad) must go on.
  static std::atomic<bool> busy{false};
  if (busy.load()) return;
  if (access("/data/xps360/live.burst", F_OK) == 0) {
    busy.store(true);
    std::thread([this] {
      WriteLiveFrames();
      busy.store(false);
    }).detach();
    return;
  }
  WriteLiveFrames();
}

void MetroHome::WriteLiveFrames() {
  int burst = 0;
  if (access("/data/xps360/live.burst", F_OK) == 0) {
    burst = std::clamp(std::atoi(launcher::ReadSmallFile(
                                     "/data/xps360/live.burst")
                                     .c_str()),
                       1, 400);
    std::remove("/data/xps360/live.burst");
    mkdir("/data/xps360/burst", 0777);
  }
  for (int n = 0; n < std::max(1, burst); ++n) {
    const double ui_ms = now_shared_.load(std::memory_order_relaxed) * 1000.0;
    xe::ui::RawImage raw;
    if (!presenter_->CaptureGuestOutput(raw) || !raw.width || !raw.height) {
      return;
    }
    constexpr int kW = 960, kH = 540;
    std::vector<uint8_t> rgb(size_t(kW) * kH * 3);
    for (int y = 0; y < kH; ++y) {
      const uint32_t y0 = uint32_t(uint64_t(y) * raw.height / kH);
      const uint32_t y1 =
          std::max(y0 + 1, uint32_t(uint64_t(y + 1) * raw.height / kH));
      for (int x = 0; x < kW; ++x) {
        const uint32_t x0 = uint32_t(uint64_t(x) * raw.width / kW);
        const uint32_t x1 =
            std::max(x0 + 1, uint32_t(uint64_t(x + 1) * raw.width / kW));
        uint32_t sum[3] = {}, cnt = 0;
        for (uint32_t sy = y0; sy < y1 && sy < raw.height; ++sy) {
          const uint8_t* row = raw.data.data() + size_t(sy) * raw.stride;
          for (uint32_t sx = x0; sx < x1 && sx < raw.width; ++sx) {
            sum[0] += row[sx * 4];
            sum[1] += row[sx * 4 + 1];
            sum[2] += row[sx * 4 + 2];
            ++cnt;
          }
        }
        uint8_t* o = &rgb[(size_t(y) * kW + x) * 3];
        for (int c = 0; c < 3; ++c) o[c] = uint8_t(cnt ? sum[c] / cnt : 0);
      }
    }
    if (burst) {
      stbi_write_png(fmt::format("/data/xps360/burst/{:03d}_{:06d}.png", n,
                                 int64_t(ui_ms))
                         .c_str(),
                     kW, kH, 3, rgb.data(), kW * 3);
    } else if (stbi_write_png("/data/xps360/live.tmp", kW, kH, 3, rgb.data(),
                              kW * 3)) {
      std::rename("/data/xps360/live.tmp", "/data/xps360/live.png");
    }
  }
}

// XPS360 ui6: list pages, pop-ups, pins / recent / sort, Game Options,
// Achievements.
#include "xenia/app_ps5/xui360/metro_pages.inc"
// XPS360 ui7: search keyboard, NXE + Blades styles, theme parallax.
#include "xenia/app_ps5/xui360/metro_styles.inc"
// XPS360 ui9: DLC + title updates, Install from..., profiles + players.
#include "xenia/app_ps5/xui360/metro_content.inc"
// XPS360 ui8: Add Games (drives, folders, packages) + Remove from library.
#include "xenia/app_ps5/xui360/metro_browser.inc"
// XPS360 lang: language / region rows + the country picker.
#include "xenia/app_ps5/xui360/metro_lang.inc"
// XPS360 ctrl: Settings > Controller (button mapping) + home's search tab.
#include "xenia/app_ps5/xui360/metro_controller.inc"
// XPS360 pq: the Picture rows (Settings > Display, Game Options).
#include "xenia/app_ps5/xui360/metro_picture.inc"
// XPS360 trainer: Game Options > Patches & DLCs > Cheats.
#include "xenia/app_ps5/xui360/metro_trainer.inc"
// XPS360 upd: the in-app updater's rows, dialog and toast.
#include "xenia/app_ps5/xui360/metro_update.inc"
// XPS360 sm: the save manager (Settings > Storage, Game Options > Storage).
#include "xenia/app_ps5/xui360/metro_saves.inc"
// XPS360 cov: Game Options > Cover art (own cover + background, issue #19).
#include "xenia/app_ps5/xui360/metro_cover.inc"

}  // namespace

launcher::View* CreateMetroHome(xe::ui::Window* window,
                                xe::ui::Presenter* presenter,
                                xe::ui::vulkan::VulkanDevice* device,
                                uint32_t render_height) {
  if (!window || !presenter || !device) return nullptr;
  auto* home = new MetroHome(window, presenter, device, render_height);
  home->StartThread();
  return home;
}

}  // namespace xps360::xui
