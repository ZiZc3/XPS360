/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * The game launcher (patch section 5m): entry, Run thread, and the ImGui     *
 * view (one row of game tiles on a green background, left/right to choose,  *
 * Cross/A to start; own design and art).                                      *
 *                                                                            *
 * Parts (ui1 / U0 split, behaviour unchanged):                               *
 *  - xps360_library: GameLibrary + TitleCache (/data/xps360/games, 5i rules),*
 *    resolution choices (8a), file helpers.                                  *
 *  - xps360_titleinfo: the real name + icon from default.xex's XDBF.          *
 *  - xps360_start: launch.txt + sceSystemServiceLoadExec, home.once.         *
 *  - views (xps360_launcher_view.h): LauncherView here (ImGui, default) or   *
 *    with ps5_launcher_v2 the new 360-style UI (xui360/metro_home.cc).       *
 *  - live.png for tools/ps5ctl.py "live": the ImGui view's draw list drawn   *
 *    on the CPU; the new UI reads its own output image back.                 *
 ******************************************************************************
 */
#include "xenia/app_ps5/xps360_launcher.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "third_party/imgui/imgui.h"
#include "third_party/mbedtls/include/mbedtls/aes.h"
#include "third_party/mbedtls/include/mbedtls/sha1.h"
#include "third_party/stb/stb_image.h"
#include "third_party/tomlplusplus/toml.hpp"
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "third_party/stb/stb_image_write.h"
#include "xenia/app_ps5/dualsense_input_ps5.h"
#include "xenia/app_ps5/xps360_launcher_view.h"
#include "xenia/app_ps5/xps360_library.h"
#include "xenia/app_ps5/xps360_prepare.h"  // 5r
#include "xenia/app_ps5/xps360_start.h"
#include "xenia/app_ps5/xps360_titleinfo.h"
#include "xenia/app_ps5/xui360/metro_home.h"  // ui1
#include "xenia/app_ps5/xui360/glyph_cache.h"  // XPS360 lang
#include "xenia/app_ps5/xui360/i18n.h"         // XPS360 lang
#include "xenia/app_ps5/xui360/text_shape.h"   // XPS360 lang
#include "xenia/base/cvar.h"
#include "xenia/base/xps360_release.h"  // XPS360 rel1
#include "xenia/base/filesystem.h"
#include "xenia/base/logging.h"
#include "xenia/base/threading.h"
#include "xenia/base/xps360_timeline.h"  // XPS360 5y
#include "xenia/cpu/lzx.h"
#include "xenia/hid/input.h"
#include "xenia/kernel/util/xex2_info.h"
#include "xenia/kernel/util/xex2_util.h"
#include "xenia/kernel/xam/xdbf/spa_info.h"
#include "xenia/ui/imgui_dialog.h"
#include "xenia/ui/imgui_drawer.h"
#include "xenia/ui/immediate_drawer.h"
#include "xenia/ui/presenter.h"
#include "xenia/ui/vulkan/vulkan_provider.h"
#include "xenia/ui/window.h"
#include "xenia/ui/windowed_app_context.h"
#include "xenia/vfs/devices/disc_image_device.h"
#include "xenia/vfs/entry.h"
#include "xenia/vfs/file.h"
#include "xenia/vfs/xex_metadata.h"

DEFINE_bool(ps5_launcher, true,
            "XPS360: show the game launcher at start when there is no "
            "/data/xps360/boot.txt (boot.txt still boots its game directly).",
            "XPS360");
DEFINE_int32(ps5_launcher_start_delay_ms, 50,
             "XPS360 5y: wait after Start before the launcher restarts into the "
             "game, so the \"Starting\" screen reaches the TV (was 250).",
             "XPS360");
// XPS360 ui1: the new 360-style launcher (xui360/, UI-PLAN.md U1). Off = the
// ImGui launcher above, exactly as before.
// XPS360 uifix1: on by default for everyone (the user, 2026-11-23).
DEFINE_bool(ps5_launcher_v2, true,
            "XPS360 ui1: the new Xbox 360 dashboard-style launcher (own Vulkan "
            "renderer, Metro home); false = the old simple launcher.",
            "XPS360");
DEFINE_int32(ps5_launcher_v2_height, 2160,
             "XPS360 ui1: the new launcher's render height (2160 = 4K, 1440, "
             "1080; the presenter scales it to the TV).",
             "XPS360");

extern "C" int sceSystemServiceLoadExec(const char* path, char* const argv[]);
extern "C" void __real_pthread_set_name_np(pthread_t thread, const char* name);
// Remote pad (dualsense_input_ps5.cc): what /data/xps360/pad.cmd presses.
extern std::atomic<uint32_t> xps360_remote_active;
extern std::atomic<uint16_t> xps360_remote_buttons;
extern std::atomic<int16_t> xps360_remote_sticks[4];
extern std::atomic<uint8_t> xps360_remote_triggers[2];

namespace xe::ui::embedded_font {
extern const unsigned char Inter_VariableFont_opsz_wght_ttf_data[];
extern const size_t Inter_VariableFont_opsz_wght_ttf_size;
}  // namespace xe::ui::embedded_font

namespace xps360::launcher {
namespace {

namespace i18n = xps360::xui::i18n;  // XPS360 lang
using i18n::TF;

// XPS360 lang: a line as this launcher draws it: in the app language (no
// markers); Arabic shaped and in visual order (ImGui draws left to right).
std::string Ui(const std::string& s) {
  std::string p = i18n::Plain(s);
  if (i18n::Current() == i18n::kEnglish) return p;
  std::vector<uint32_t> cps;
  xps360::xui::shape::Decode(p, cps);
  if (xps360::xui::shape::HasRtl(cps)) {
    xps360::xui::shape::Visual(cps);
  } else if (i18n::Rtl()) {
    xps360::xui::shape::JoinPercent(cps);  // "50 %" -> "50%", as in Arabic text
  }
  // ImGui's fonts have no glyphs for the invisible format marks (direction
  // marks, Thai word breaks): they would show as "?".
  cps.erase(std::remove_if(cps.begin(), cps.end(),
                           [](uint32_t c) {
                             return (c >= 0x200B && c <= 0x200F) ||
                                    (c >= 0x202A && c <= 0x202E) ||
                                    (c >= 0x2060 && c <= 0x2069) || c == 0xFEFF;
                           }),
            cps.end());
  return xps360::xui::shape::Encode(cps);
}

// XPS360 lang: right to left (Arabic) the launcher is drawn as usual and the
// finished draw list is mirrored: every point x -> width - x, clip rects too.
// Glyph and picture quads would come out back to front, so their texture
// corners trade places again (the text itself is handed to ImGui reversed,
// see Text(), so after the mirror it reads in its visual order).
void MirrorDrawList(ImDrawList* dl, float width) {
  ImDrawVert* v = dl->VtxBuffer.Data;
  for (int i = 0; i < dl->VtxBuffer.Size; ++i) v[i].pos.x = width - v[i].pos.x;
  for (ImDrawCmd& c : dl->CmdBuffer) {
    const float x0 = c.ClipRect.x, x1 = c.ClipRect.z;
    c.ClipRect.x = width - x1;
    c.ClipRect.z = width - x0;
    const ImDrawIdx* idx = dl->IdxBuffer.Data + c.IdxOffset;
    for (unsigned k = 0; k + 6 <= c.ElemCount;) {
      const unsigned a = idx[k];
      if (idx[k + 1] == a + 1 && idx[k + 2] == a + 2 && idx[k + 3] == a &&
          idx[k + 4] == a + 2 && idx[k + 5] == a + 3) {
        ImDrawVert* q = v + c.VtxOffset + a;
        if (q[0].uv.x == q[3].uv.x && q[1].uv.x == q[2].uv.x && q[0].uv.x != q[1].uv.x &&
            q[0].uv.y == q[1].uv.y && q[2].uv.y == q[3].uv.y) {
          std::swap(q[0].uv.x, q[1].uv.x);
          std::swap(q[3].uv.x, q[2].uv.x);
          k += 6;
          continue;
        }
      }
      k += 3;
    }
  }
}

// XPS360 lang: the glyphs the app language needs beyond Inter (Inter has
// Latin, Greek, Cyrillic, Vietnamese): the family to merge and its ranges.
int LauncherFamily() {
  namespace g = xps360::xui::glyphs;
  switch (i18n::Current()) {
    case i18n::kChineseSimplified:
    case i18n::kChineseTraditional: return g::kChinese;
    case i18n::kJapanese: return g::kJapanese;
    case i18n::kKorean: return g::kKorean;
    case i18n::kThai: return g::kThai;
    case i18n::kArabic: return g::kArabic;
    default: return -1;
  }
}
const ImWchar* LauncherRanges() {
  static ImVector<ImWchar> ranges;
  if (!ranges.empty()) return ranges.Data;
  ImFontGlyphRangesBuilder b;
  i18n::ForEachCurrentLine(
      [](const char* line, void* user) {
        static_cast<ImFontGlyphRangesBuilder*>(user)->AddText(line);
      },
      &b);
  static const ImWchar extra[] = {0x0600, 0x06FF, 0x0E00, 0x0E7F, 0xFB50, 0xFDFF,
                                  0xFE70, 0xFEFF, 0x3000, 0x30FF, 0xFF01, 0xFF60, 0};
  b.AddRanges(extra);
  b.BuildRanges(&ranges);
  return ranges.Data;
}

// ============================================================ CPU picture
// The launcher's draw list, copied at the end of a frame, drawn on the CPU
// for live.png (tools/ps5ctl.py "live"): exactly the shapes and text the GPU
// draws, at half size.

struct Snapshot {
  struct Cmd {
    ImVec4 clip;
    ImTextureID tex;
    unsigned idx_offset, elem_count, vtx_offset;
  };
  std::vector<ImDrawVert> vtx;
  std::vector<ImDrawIdx> idx;
  std::vector<Cmd> cmds;
  ImVec2 size;
};

void Rasterize(const Snapshot& s, const std::map<ImTextureID, const Image*>& tex,
               int w, int h, std::vector<uint8_t>& rgb) {
  const float sx = w / std::max(1.0f, s.size.x), sy = h / std::max(1.0f, s.size.y);
  std::vector<float> acc(size_t(w) * h * 3, 0.0f);
  auto sample = [](const Image* im, float u, float v, float out[4]) {
    if (!im || !im->w) {
      out[0] = out[1] = out[2] = out[3] = 1.0f;
      return;
    }
    const float x = std::clamp(u * im->w - 0.5f, 0.0f, float(im->w - 1));
    const float y = std::clamp(v * im->h - 0.5f, 0.0f, float(im->h - 1));
    const int x0 = int(x), y0 = int(y);
    const int x1 = std::min(x0 + 1, im->w - 1), y1 = std::min(y0 + 1, im->h - 1);
    const float fx = x - x0, fy = y - y0;
    for (int c = 0; c < 4; ++c) {
      auto at = [&](int xx, int yy) {
        return im->rgba[(size_t(yy) * im->w + xx) * 4 + c] / 255.0f;
      };
      out[c] = (at(x0, y0) * (1 - fx) + at(x1, y0) * fx) * (1 - fy) +
               (at(x0, y1) * (1 - fx) + at(x1, y1) * fx) * fy;
    }
  };
  for (const auto& cmd : s.cmds) {
    auto it = tex.find(cmd.tex);
    const Image* im = it == tex.end() ? nullptr : it->second;
    const int cx0 = std::max(0, int(cmd.clip.x * sx));
    const int cy0 = std::max(0, int(cmd.clip.y * sy));
    const int cx1 = std::min(w, int(std::ceil(cmd.clip.z * sx)));
    const int cy1 = std::min(h, int(std::ceil(cmd.clip.w * sy)));
    for (unsigned t = 0; t + 2 < cmd.elem_count; t += 3) {
      const ImDrawVert* v[3];
      for (int k = 0; k < 3; ++k) {
        const size_t i = size_t(cmd.idx_offset) + t + k;
        if (i >= s.idx.size()) return;
        const size_t vi = size_t(cmd.vtx_offset) + s.idx[i];
        if (vi >= s.vtx.size()) return;
        v[k] = &s.vtx[vi];
      }
      float px[3], py[3];
      for (int k = 0; k < 3; ++k) {
        px[k] = v[k]->pos.x * sx;
        py[k] = v[k]->pos.y * sy;
      }
      const float area =
          (px[1] - px[0]) * (py[2] - py[0]) - (py[1] - py[0]) * (px[2] - px[0]);
      if (std::fabs(area) < 1e-6f) continue;
      const int x0 = std::max(cx0, int(std::floor(std::min({px[0], px[1], px[2]}))));
      const int x1 = std::min(cx1, int(std::ceil(std::max({px[0], px[1], px[2]}))));
      const int y0 = std::max(cy0, int(std::floor(std::min({py[0], py[1], py[2]}))));
      const int y1 = std::min(cy1, int(std::ceil(std::max({py[0], py[1], py[2]}))));
      float col[3][4];
      for (int k = 0; k < 3; ++k) {
        for (int c = 0; c < 4; ++c) {
          col[k][c] = ((v[k]->col >> (8 * c)) & 0xFF) / 255.0f;
        }
      }
      for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
          const float qx = x + 0.5f, qy = y + 0.5f;
          float b0 = ((px[1] - qx) * (py[2] - qy) - (py[1] - qy) * (px[2] - qx)) / area;
          float b1 = ((px[2] - qx) * (py[0] - qy) - (py[2] - qy) * (px[0] - qx)) / area;
          float b2 = 1.0f - b0 - b1;
          if (b0 < 0 || b1 < 0 || b2 < 0) continue;
          const float u = b0 * v[0]->uv.x + b1 * v[1]->uv.x + b2 * v[2]->uv.x;
          const float vv = b0 * v[0]->uv.y + b1 * v[1]->uv.y + b2 * v[2]->uv.y;
          float t4[4];
          sample(im, u, vv, t4);
          float c4[4];
          for (int c = 0; c < 4; ++c) {
            c4[c] = (b0 * col[0][c] + b1 * col[1][c] + b2 * col[2][c]) * t4[c];
          }
          float* dst = &acc[(size_t(y) * w + x) * 3];
          for (int c = 0; c < 3; ++c) dst[c] = dst[c] * (1 - c4[3]) + c4[c] * c4[3];
        }
      }
    }
  }
  rgb.resize(size_t(w) * h * 3);
  for (size_t i = 0; i < acc.size(); ++i) {
    rgb[i] = uint8_t(std::clamp(acc[i], 0.0f, 1.0f) * 255.0f + 0.5f);
  }
}

// ============================================================ the view
ImU32 Rgba(int r, int g, int b, float a = 1.0f) {
  return IM_COL32(r, g, b, int(std::clamp(a, 0.0f, 1.0f) * 255.0f));
}

// Accent: a bright 360-ish green, own values.
constexpr int kAccentR = 124, kAccentG = 214, kAccentB = 40;

class LauncherView final : public xe::ui::ImGuiDialog, public View {
 public:
  enum class State { kBrowse, kStarting, kError };

  LauncherView(xe::ui::ImGuiDrawer* drawer, xe::ui::Window* window)
      : ImGuiDialog(drawer) {
    // Our own text sizes in the atlas before the drawer makes its texture.
    ImGuiIO& io = GetIO();
    // XPS360 lang: English as before; other languages get Inter's other
    // Latin, Greek, Cyrillic and Vietnamese, plus their own script's font
    // merged in (the PS5's system font; Arabic: Cairo).
    static const ImWchar ranges_en[] = {0x0020, 0x00FF, 0x2010, 0x2027,
                                        0x2122, 0x2122, 0};
    static const ImWchar ranges_more[] = {0x0020, 0x024F, 0x0300, 0x036F, 0x0370, 0x03FF,
                                          0x0400, 0x04FF, 0x1E00, 0x1EFF, 0x2010, 0x2027,
                                          0x2122, 0x2122, 0};
    const bool english = i18n::Current() == i18n::kEnglish;
    const ImWchar* ranges = english ? ranges_en : ranges_more;
    const uint8_t* extra_data = nullptr;
    size_t extra_size = 0;
    const int family = LauncherFamily();
    if (family >= 0 && !xps360::xui::glyphs::FontData(family, 1, &extra_data, &extra_size)) {
      extra_data = nullptr;
    }
    ImFontConfig cfg;
    cfg.FontDataOwnedByAtlas = false;
    cfg.OversampleH = 2;
    cfg.OversampleV = 1;
    auto add = [&](float px) {
      ImFont* f = io.Fonts->AddFontFromMemoryTTF(
          const_cast<unsigned char*>(
              xe::ui::embedded_font::Inter_VariableFont_opsz_wght_ttf_data),
          int(xe::ui::embedded_font::Inter_VariableFont_opsz_wght_ttf_size), px,
          &cfg, ranges);
      if (extra_data) {
        ImFontConfig m;
        m.FontDataOwnedByAtlas = false;
        m.MergeMode = true;
        m.OversampleH = 1;
        m.OversampleV = 1;
        io.Fonts->AddFontFromMemoryTTF(const_cast<uint8_t*>(extra_data), int(extra_size),
                                       px, &m, LauncherRanges());
      }
      return f;
    };
    font_big_ = add(72.0f);
    font_mid_ = add(40.0f);
    font_small_ = add(26.0f);
    io.Fonts->Build();
    pad_ = std::make_unique<xe::hid::ps5::DualSenseInputDriver>(window, 0);
    pad_->Setup();
    pad_->UseButtonMap(false);  // XPS360 ctrl: menus read the pad as it is
    res_ = LoadResolutionChoices();  // XPS360 8a
  }

  // Model in, from the Run thread before the first paint.
  // A (new) game list from any thread; the UI thread takes it at its next
  // frame. The chosen game stays chosen (by key), else |select_key|.
  void SetGames(std::vector<Game> games, const std::string& select_key,
                uint32_t generation, const std::string& scan_error) override {
    std::lock_guard<std::mutex> lock(updates_mutex_);
    pending_games_ = std::move(games);
    pending_key_ = select_key;
    pending_generation_ = generation;
    pending_error_ = scan_error;
    has_pending_ = true;
  }
  void SetImmediateDrawer(xe::ui::ImmediateDrawer* drawer) {
    immediate_drawer_ = drawer;
  }

  // Title info found by the reader thread (any thread).
  void PostTitleInfo(uint32_t generation, size_t index, uint32_t title_id,
                     std::string name, Image icon) override {
    std::lock_guard<std::mutex> lock(updates_mutex_);
    updates_.push_back(
        {generation, index, title_id, std::move(name), std::move(icon)});
  }

  // live.png: the Run thread asks, the next frame copies its draw list.
  void WriteLive() override;  // below the Run thread's helpers
  void RequestSnapshot() { snapshot_wanted_.store(true); }
  bool TakeSnapshot(Snapshot& out, std::map<ImTextureID, const Image*>& tex) {
    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    if (!snapshot_ready_) return false;
    snapshot_ready_ = false;
    out = snapshot_;
    tex = snapshot_tex_;
    return true;
  }

  // The choice the Run thread restarts into ("" = none yet).
  std::string TakeLaunch() override {
    std::lock_guard<std::mutex> lock(launch_mutex_);
    std::string key = launch_key_;
    launch_key_.clear();
    return key;
  }
  // 5r: ms since the pad was last used, the chosen game's key, and whether
  // the launcher is just browsing (not starting a game).
  int64_t IdleMs() const override {
    return SteadyNowMs() - last_input_ms_.load();
  }
  std::string SelectedKey() override {
    std::lock_guard<std::mutex> lock(launch_mutex_);
    return selected_key_;
  }
  bool Browsing() override {
    std::lock_guard<std::mutex> lock(launch_mutex_);
    // XPS360 8a: not while the Options panel is open (no prepare restart).
    return state_ == State::kBrowse &&
           !options_shown_.load(std::memory_order_relaxed);
  }
  static int64_t SteadyNowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }

  void LaunchFailed(const std::string& why) override {
    std::lock_guard<std::mutex> lock(launch_mutex_);
    error_ = why;
    state_ = State::kError;
  }

 protected:
  void OnDraw(ImGuiIO& io) override {
    ApplyUpdates();
    const float dt = std::clamp(io.DeltaTime, 0.0f, 0.1f);
    time_ += dt;
    // How smooth the launcher runs: one line every 10 s.
    ++frames_;
    worst_dt_ = std::max(worst_dt_, io.DeltaTime);
    if (time_ - fps_since_ >= 10.0f) {
      XELOGI("XPS360 launcher: {:.1f} fps, worst frame {:.1f} ms",
             frames_ / (time_ - fps_since_), worst_dt_ * 1000.0f);
      fps_since_ = time_;
      frames_ = 0;
      worst_dt_ = 0;
    }
    HandleInput(dt);
    scroll_ += (float(selected_) - scroll_) * std::min(1.0f, dt * 11.0f);
    if (std::fabs(scroll_ - selected_) < 0.001f) scroll_ = float(selected_);

    const ImVec2 ds = io.DisplaySize;
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ds);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    if (ImGui::Begin("##xps360_launcher", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs |
                         ImGuiWindowFlags_NoNav |
                         ImGuiWindowFlags_NoSavedSettings |
                         ImGuiWindowFlags_NoBackground |
                         ImGuiWindowFlags_NoBringToFrontOnFocus |
                         ImGuiWindowFlags_NoFocusOnAppearing)) {
      ImDrawList* dl = ImGui::GetWindowDrawList();
      const float s = ds.y / 1080.0f;
      DrawBackground(dl, ds, s);
      DrawHeader(dl, ds, s);
      if (games_.empty()) {
        DrawEmpty(dl, ds, s);
      } else {
        DrawRow(dl, ds, s);
        DrawInfo(dl, ds, s);
      }
      DrawHints(dl, ds, s);
      if (options_open_ && !games_.empty()) DrawOptions(dl, ds, s);  // 8a
      State state;
      std::string error;
      {
        std::lock_guard<std::mutex> lock(launch_mutex_);
        state = state_;
        error = error_;
        if (!games_.empty()) selected_key_ = games_[selected_].key;  // 5r
      }
      if (state != State::kBrowse) DrawStarting(dl, ds, s, state, error);
      if (i18n::Rtl()) MirrorDrawList(dl, ds.x);  // XPS360 lang
      if (snapshot_wanted_.exchange(false)) Snap(dl, ds);
    }
    ImGui::End();
    ImGui::PopStyleVar(3);
  }

 private:
  struct Update {
    uint32_t generation;
    size_t index;
    uint32_t title_id;
    std::string name;
    Image icon;
  };
  struct Art {
    Image icon;
    std::unique_ptr<xe::ui::ImmediateTexture> texture;
    ImU32 tint = 0;  // tile colour from the icon
  };

  void ApplyUpdates() {
    std::vector<Update> updates;
    {
      std::lock_guard<std::mutex> lock(updates_mutex_);
      updates.swap(updates_);
      if (has_pending_) {
        has_pending_ = false;
        const std::string keep =
            games_.empty() ? pending_key_ : games_[selected_].key;
        games_ = std::move(pending_games_);
        pending_games_.clear();
        art_.clear();
        art_.resize(games_.size());
        generation_ = pending_generation_;
        scan_error_ = pending_error_;
        selected_ = 0;
        for (size_t i = 0; i < games_.size(); ++i) {
          if (games_[i].key == keep) selected_ = int(i);
        }
        scroll_ = float(selected_);
      }
    }
    for (Update& u : updates) {
      if (u.generation != generation_ || u.index >= games_.size()) continue;
      Game& g = games_[u.index];
      if (!u.name.empty()) g.title = u.name;
      if (u.title_id) g.title_id = u.title_id;
      Art& art = art_[u.index];
      if (u.icon.w && immediate_drawer_) {
        art.icon = std::move(u.icon);
        art.texture = immediate_drawer_->CreateTexture(
            art.icon.w, art.icon.h, xe::ui::ImmediateTextureFilter::kLinear,
            false, art.icon.rgba.data());
        // Average colour, darkened: the tile's background.
        uint64_t sum[3] = {}, n = 0;
        for (size_t p = 0; p + 3 < art.icon.rgba.size(); p += 4) {
          if (art.icon.rgba[p + 3] < 128) continue;
          for (int c = 0; c < 3; ++c) sum[c] += art.icon.rgba[p + c];
          ++n;
        }
        if (n) {
          art.tint = Rgba(int(sum[0] / n * 0.45), int(sum[1] / n * 0.45),
                          int(sum[2] / n * 0.45));
        }
      }
    }
  }

  void Move(int dir) {
    if (games_.empty()) return;
    const int next = std::clamp(selected_ + dir, 0, int(games_.size()) - 1);
    if (next != selected_) {
      selected_ = next;
      XELOGI("XPS360 launcher: selected {} ({})", games_[selected_].key,
             games_[selected_].Name());
    }
  }

  void HandleInput(float dt) {
    xe::hid::X_INPUT_STATE st{};
    uint16_t buttons = 0;
    int lx = 0;
    if (pad_ && pad_->GetState(0, &st) == 0) {
      buttons = st.gamepad.buttons;
      lx = int16_t(st.gamepad.thumb_lx);
    }
    // 5r: the pad's last use (the prepare pass restarts only when idle).
    if (buttons || std::abs(lx) > 8000 ||
        std::abs(int(int16_t(st.gamepad.thumb_ly))) > 8000) {
      last_input_ms_.store(SteadyNowMs());
    }
    State state;
    {
      std::lock_guard<std::mutex> lock(launch_mutex_);
      state = state_;
    }
    if (state != State::kBrowse) return;
    const bool left = (buttons & xe::hid::X_INPUT_GAMEPAD_DPAD_LEFT) || lx < -20000;
    const bool right = (buttons & xe::hid::X_INPUT_GAMEPAD_DPAD_RIGHT) || lx > 20000;
    int dir = left == right ? 0 : (left ? -1 : 1);
    // XPS360 lang: right to left the row runs leftwards: Left is the next game.
    if (i18n::Rtl()) dir = -dir;
    // XPS360 8a: Triangle opens / closes the Options panel (Circle closes).
    const bool triangle = buttons & xe::hid::X_INPUT_GAMEPAD_Y;
    const bool circle = buttons & xe::hid::X_INPUT_GAMEPAD_B;
    const int ly = int16_t(st.gamepad.thumb_ly);
    const bool up = (buttons & xe::hid::X_INPUT_GAMEPAD_DPAD_UP) || ly > 20000;
    const bool down = (buttons & xe::hid::X_INPUT_GAMEPAD_DPAD_DOWN) || ly < -20000;
    const int vdir = up == down ? 0 : (up ? -1 : 1);
    const bool triangle_press = triangle && !triangle_was_;
    const bool circle_press = circle && !circle_was_;
    triangle_was_ = triangle;
    circle_was_ = circle;
    if (options_open_) {
      if (triangle_press || circle_press || games_.empty()) {
        options_open_ = false;
        options_shown_.store(false, std::memory_order_relaxed);
        XELOGI("XPS360 launcher: Options closed");
      } else {
        if (vdir && vdir != held_vdir_) {
          options_row_ = std::clamp(options_row_ + vdir, 0, 1);
        }
        if (dir && dir != held_dir_) ChangeResolution(dir);
      }
      held_vdir_ = vdir;
      held_dir_ = dir;
      // A start needs Cross pressed again after the panel closes.
      start_was_ = buttons & (xe::hid::X_INPUT_GAMEPAD_A |
                              xe::hid::X_INPUT_GAMEPAD_START);
      return;
    }
    if (triangle_press && !games_.empty() && time_ > 0.4f) {
      options_open_ = true;
      options_shown_.store(true, std::memory_order_relaxed);
      options_row_ = 0;
      held_dir_ = dir;
      held_vdir_ = vdir;
      res_ = LoadResolutionChoices();  // a tool may have changed the file
      XELOGI("XPS360 launcher: Options for {} (resolution {})",
             games_[selected_].key,
             ResolutionText(ScaleOf(games_[selected_].key)));
      return;
    }
    held_vdir_ = vdir;
    if (dir != held_dir_) {
      held_dir_ = dir;
      repeat_in_ = 0.38f;
      if (dir) Move(dir);
    } else if (dir) {
      repeat_in_ -= dt;
      if (repeat_in_ <= 0) {
        repeat_in_ = 0.11f;
        Move(dir);
      }
    }
    // The press that opened the app from the home screen may still be held:
    // a start needs the button seen up first.
    const bool start =
        buttons & (xe::hid::X_INPUT_GAMEPAD_A | xe::hid::X_INPUT_GAMEPAD_START);
    if (!start) start_released_ = true;
    if (start && !start_was_ && start_released_ && time_ > 0.4f &&
        !games_.empty()) {
      Start(games_[selected_]);
    }
    start_was_ = start;
  }

  void Start(const Game& g) {
    std::string error;
    if (!WriteLaunchChoice(g, error)) {  // xps360_start.cc
      LaunchFailed(error);
      return;
    }
    std::lock_guard<std::mutex> lock(launch_mutex_);
    state_ = State::kStarting;
    starting_name_ = g.Name();
    launch_key_ = g.key;
  }

  // XPS360 8a: the scale a game starts with, and whether it is its own.
  int DefaultScale() const { return res_.def ? res_.def : kResolutionBuiltIn; }
  int ScaleOf(const std::string& key) const {
    auto it = res_.games.find(key);
    return it != res_.games.end() ? it->second : DefaultScale();
  }
  // Row 0: this game (Default, 1x, 2x, 3x); row 1: default for all games.
  void ChangeResolution(int dir) {
    if (games_.empty()) return;
    const std::string& key = games_[selected_].key;
    if (options_row_ == 0) {
      auto it = res_.games.find(key);
      const int now = it != res_.games.end() ? it->second : 0;  // 0 = Default
      const int next = std::clamp(now + dir, 0, kResolutionMaxScale);
      if (next == now) return;
      if (next) {
        res_.games[key] = next;
      } else {
        res_.games.erase(key);
      }
      XELOGI("XPS360 launcher: resolution for {} = {}", key,
             next ? ResolutionText(next)
                  : "default (" + ResolutionText(DefaultScale()) + ")");
    } else {
      const int now = DefaultScale();
      const int next = std::clamp(now + dir, 1, kResolutionMaxScale);
      if (next == now) return;
      res_.def = next;
      XELOGI("XPS360 launcher: resolution default for all games = {}",
             ResolutionText(next));
    }
    if (!SaveResolutionChoices(res_)) {
      XELOGE("XPS360 launcher: could not write {}", kResolutionFile);
    }
  }

  // ------------------------------------------------------------ drawing
  ImVec2 Text(ImDrawList* dl, ImFont* font, float size, ImVec2 pos, ImU32 col,
              const std::string& text, float max_w = 0, float align = 0) {
    std::string t = Ui(text);  // XPS360 lang
    ImVec2 sz = font->CalcTextSizeA(size, FLT_MAX, 0, t.c_str());
    std::vector<uint32_t> cps;
    xps360::xui::shape::Decode(t, cps);
    // XPS360 lang: Arabic text (in visual order) is cut at its logical end,
    // which is on the left.
    const bool rtl_text = i18n::Rtl() && xps360::xui::shape::HasRtl(cps);
    if (max_w > 0 && sz.x > max_w) {
      while (!cps.empty() && sz.x > max_w) {
        if (rtl_text) {
          cps.erase(cps.begin());
        } else {
          cps.pop_back();
        }
        const std::string cut = xps360::xui::shape::Encode(cps);
        sz = font->CalcTextSizeA(size, FLT_MAX, 0,
                                 (rtl_text ? "..." + cut : cut + "...").c_str());
      }
      t = rtl_text ? "..." + Trim(xps360::xui::shape::Encode(cps))
                   : Trim(xps360::xui::shape::Encode(cps)) + "...";
      xps360::xui::shape::Decode(t, cps);
    }
    if (i18n::Rtl()) {  // XPS360 lang: back to front for MirrorDrawList
      std::reverse(cps.begin(), cps.end());
      for (uint32_t& c : cps) {  // arrows point the mirrored way
        if (c == 0x25C0) c = 0x25B6; else if (c == 0x25B6) c = 0x25C0;
        else if (c == 0x2190) c = 0x2192; else if (c == 0x2192) c = 0x2190;
      }
      t = xps360::xui::shape::Encode(cps);
    }
    pos.x -= sz.x * align;
    dl->AddText(font, size, pos, col, t.c_str());
    return sz;
  }

  void DrawBackground(ImDrawList* dl, ImVec2 ds, float s) {
    // Deep green, lighter towards the top, then the glow behind the row.
    dl->AddRectFilledMultiColor(ImVec2(0, 0), ds, Rgba(18, 70, 22), Rgba(10, 52, 16),
                                Rgba(2, 10, 4), Rgba(3, 14, 5));
    const ImVec2 glow(ds.x * 0.5f, 470 * s);
    for (int i = 10; i >= 1; --i) {
      dl->AddCircleFilled(glow, (90.0f + i * 70.0f) * s,
                          Rgba(kAccentR, kAccentG, kAccentB, 0.018f), 64);
    }
    // Soft diagonal light bands, slowly drifting.
    const float drift = std::fmod(time_ * 12.0f, 400.0f) * s;
    for (int i = 0; i < 4; ++i) {
      const float x = (i * 520.0f - 300.0f) * s + drift;
      dl->AddQuadFilled(ImVec2(x, 0), ImVec2(x + 160 * s, 0),
                        ImVec2(x - 340 * s, ds.y), ImVec2(x - 500 * s, ds.y),
                        Rgba(255, 255, 255, 0.022f));
    }
    // A bright floor line under the row, fading out to the sides.
    const float fy = 735 * s;
    dl->AddRectFilledMultiColor(ImVec2(0, fy), ImVec2(ds.x * 0.5f, fy + 2 * s),
                                Rgba(kAccentR, kAccentG, kAccentB, 0.0f),
                                Rgba(kAccentR, kAccentG, kAccentB, 0.55f),
                                Rgba(kAccentR, kAccentG, kAccentB, 0.55f),
                                Rgba(kAccentR, kAccentG, kAccentB, 0.0f));
    dl->AddRectFilledMultiColor(ImVec2(ds.x * 0.5f, fy), ImVec2(ds.x, fy + 2 * s),
                                Rgba(kAccentR, kAccentG, kAccentB, 0.55f),
                                Rgba(kAccentR, kAccentG, kAccentB, 0.0f),
                                Rgba(kAccentR, kAccentG, kAccentB, 0.0f),
                                Rgba(kAccentR, kAccentG, kAccentB, 0.55f));
  }

  void DrawHeader(ImDrawList* dl, ImVec2 ds, float s) {
    const float x = 96 * s;
    Text(dl, font_small_, 26 * s, ImVec2(x + 2 * s, 64 * s),
         Rgba(kAccentR, kAccentG, kAccentB), "XPS360");
    Text(dl, font_big_, 72 * s, ImVec2(x, 92 * s), Rgba(255, 255, 255), "Games");
    // Section tab underline, as a blade edge.
    dl->AddRectFilled(ImVec2(x, 178 * s), ImVec2(x + 86 * s, 184 * s),
                      Rgba(kAccentR, kAccentG, kAccentB), 3 * s);
    const std::string count =
        games_.empty() ? std::string("no games")
                       : TF("{} of {}", selected_ + 1, games_.size());
    Text(dl, font_small_, 26 * s, ImVec2(ds.x - 96 * s, 120 * s),
         Rgba(200, 230, 200, 0.85f), count, 0, 1.0f);
  }

  void DrawEmpty(ImDrawList* dl, ImVec2 ds, float s) {
    Text(dl, font_mid_, 40 * s, ImVec2(ds.x * 0.5f, 420 * s), Rgba(255, 255, 255),
         scan_error_.empty() ? "No games found"
                             : "The games folder can't be read",
         0, 0.5f);
    if (!scan_error_.empty()) {
      Text(dl, font_small_, 24 * s, ImVec2(ds.x * 0.5f, 600 * s),
           Rgba(255, 210, 120), scan_error_, ds.x - 200 * s, 0.5f);
    }
    Text(dl, font_small_, 26 * s, ImVec2(ds.x * 0.5f, 485 * s),
         Rgba(190, 220, 190), "Copy games to /data/xps360/games:", 0, 0.5f);
    Text(dl, font_small_, 26 * s, ImVec2(ds.x * 0.5f, 525 * s),
         Rgba(190, 220, 190),
         "a folder with default.xex, a folder of disc images, or an .iso / .zar", 0, 0.5f);
  }

  // Tile i's centre x and size for the scroll position: the chosen one big
  // in the middle, the others smaller beside it.
  void TileGeometry(int i, ImVec2 ds, float s, float& cx, float& size) const {
    constexpr float kSmall = 270, kBig = 400, kGap = 34;
    const float d = float(i) - scroll_;
    const float near = std::max(0.0f, 1.0f - std::fabs(d));
    size = (kSmall + (kBig - kSmall) * near) * s;
    const float step = (kSmall + kGap) * s;
    const float push = (kBig - kSmall) * 0.5f * s;
    cx = ds.x * 0.5f + d * step + (d > 0 ? 1.0f : -1.0f) * push * std::min(1.0f, std::fabs(d));
  }

  void DrawTile(ImDrawList* dl, int i, ImVec2 ds, float s, bool chosen) {
    float cx, size;
    TileGeometry(i, ds, s, cx, size);
    if (cx + size < 0 || cx - size > ds.x) return;
    const float bottom = 715 * s;
    const ImVec2 p0(cx - size * 0.5f, bottom - size), p1(cx + size * 0.5f, bottom);
    const float r = 16 * s;
    const Game& g = games_[i];
    const Art& art = art_[i];
    // Shadow, card, art.
    dl->AddRectFilled(ImVec2(p0.x + 10 * s, p0.y + 14 * s),
                      ImVec2(p1.x + 10 * s, p1.y + 14 * s), Rgba(0, 0, 0, 0.35f), r);
    const ImU32 base = art.tint ? art.tint : Rgba(26, 46, 30);
    dl->AddRectFilled(p0, p1, base, r);
    // Gloss: a lighter top half.
    dl->AddRectFilled(p0, ImVec2(p1.x, p0.y + size * 0.5f),
                      Rgba(255, 255, 255, 0.06f), r, ImDrawFlags_RoundCornersTop);
    const float art_size = size * 0.56f;
    const ImVec2 a0(cx - art_size * 0.5f, p0.y + size * 0.14f);
    const ImVec2 a1(a0.x + art_size, a0.y + art_size);
    if (art.texture) {
      dl->AddRectFilled(ImVec2(a0.x + 6 * s, a0.y + 8 * s),
                        ImVec2(a1.x + 6 * s, a1.y + 8 * s), Rgba(0, 0, 0, 0.30f),
                        10 * s);
      // XPS360 lang: mirrored (Arabic) the picture is flipped back here.
      const bool flip = i18n::Rtl();
      dl->AddImageRounded(reinterpret_cast<ImTextureID>(art.texture.get()), a0, a1,
                          ImVec2(flip ? 1.0f : 0.0f, 0), ImVec2(flip ? 0.0f : 1.0f, 1),
                          Rgba(255, 255, 255), 10 * s);
    } else {
      // No icon (yet): the name's initials.
      std::string initials;
      bool word = true;
      for (char c : g.Name()) {
        if (c == ' ' || c == '-' || c == ':') {
          word = true;
        } else if (word && initials.size() < 3 && std::isalnum(uint8_t(c))) {
          initials += char(std::toupper(uint8_t(c)));
          word = false;
        } else {
          word = false;
        }
      }
      dl->AddRectFilled(a0, a1, Rgba(kAccentR, kAccentG, kAccentB, 0.16f), 10 * s);
      Text(dl, font_big_, art_size * 0.42f,
           ImVec2(cx, a0.y + art_size * 0.5f - art_size * 0.25f),
           Rgba(235, 255, 225), initials, 0, 0.5f);
    }
    // Name inside the card, under the art.
    const float name_size = std::max(20.0f * s, size * 0.075f);
    Text(dl, font_small_, name_size,
         ImVec2(cx, a1.y + (p1.y - a1.y - name_size) * 0.5f), Rgba(255, 255, 255),
         g.Name(), size - 36 * s, 0.5f);
    DrawPrepare(dl, g, cx, size, p1.y, s);
    if (chosen) {
      // Bright edge + glow.
      for (int k = 3; k >= 1; --k) {
        const float e = k * 5 * s;
        dl->AddRect(ImVec2(p0.x - e, p0.y - e), ImVec2(p1.x + e, p1.y + e),
                    Rgba(kAccentR, kAccentG, kAccentB, 0.10f), r + e, 0, 5 * s);
      }
      const float pulse = 0.75f + 0.25f * std::sin(time_ * 3.0f);
      dl->AddRect(p0, p1, Rgba(kAccentR, kAccentG, kAccentB, pulse), r, 0, 5 * s);
    } else {
      dl->AddRectFilled(p0, p1, Rgba(0, 0, 0, 0.38f), r);
    }
  }

  // 5r: the tile's native-code state under the card: "Preparing... N%"
  // with a bar along the card's bottom edge, or "Ready".
  void DrawPrepare(ImDrawList* dl, const Game& g, float cx, float size, float bottom,
                   float s) {
    const xps360::prepare::Status ps = xps360::prepare::Get(g.exe_path);
    std::string text;
    ImU32 col = Rgba(kAccentR, kAccentG, kAccentB);
    switch (ps.state) {
      case xps360::prepare::State::kOff:
        return;
      case xps360::prepare::State::kWaiting:
        text = "Not prepared yet";
        col = Rgba(200, 220, 200, 0.75f);
        break;
      case xps360::prepare::State::kPreparing: {
        text = TF("Preparing... {}%", ps.percent);
        const float x0 = cx - size * 0.5f + 14 * s, x1 = cx + size * 0.5f - 14 * s;
        const float y0 = bottom - 12 * s, y1 = bottom - 6 * s;
        dl->AddRectFilled(ImVec2(x0, y0), ImVec2(x1, y1), Rgba(0, 0, 0, 0.45f), 3 * s);
        dl->AddRectFilled(ImVec2(x0, y0),
                          ImVec2(x0 + (x1 - x0) * std::clamp(ps.percent, 0, 100) / 100.0f, y1),
                          Rgba(kAccentR, kAccentG, kAccentB), 3 * s);
        break;
      }
      case xps360::prepare::State::kReady:
        text = "Ready";
        break;
      case xps360::prepare::State::kFailed:
        text = "Not prepared";
        col = Rgba(240, 150, 120, 0.85f);
        break;
    }
    const float ts = std::max(20.0f * s, size * 0.065f);
    Text(dl, font_small_, ts, ImVec2(cx, bottom + 22 * s), col, text, size, 0.5f);
  }

  void DrawRow(ImDrawList* dl, ImVec2 ds, float s) {
    // Far ones first, the chosen one last (on top).
    std::vector<int> order(games_.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = int(i);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      return std::fabs(a - scroll_) > std::fabs(b - scroll_);
    });
    for (int i : order) DrawTile(dl, i, ds, s, i == selected_);
  }

  void DrawInfo(ImDrawList* dl, ImVec2 ds, float s) {
    const Game& g = games_[selected_];
    const float x = 96 * s;
    Text(dl, font_mid_, 46 * s, ImVec2(x, 790 * s), Rgba(255, 255, 255), g.Name(),
         ds.x - 2 * x);
    std::string details;
    if (g.title_id) details += Ui(TF("Title ID {:08X}", g.title_id));
    auto add = [&](const std::string& part) {
      details += details.empty() ? Ui(part) : "   |   " + Ui(part);
    };
    if (!g.exe_in_iso) {
      add("Game folder");
    } else if (g.discs > 1) {
      add(TF("{} disc images", g.discs));
    } else {
      add(IsZar(g.exe_path) ? "Disc image (compressed)" : "Disc image");  // XPS360 zar
    }
    if (g.install_disc) add("install disc used in place");
    add(TF("Resolution {}", i18n::T(ResolutionText(ScaleOf(g.key)))));  // XPS360 8a
    Text(dl, font_small_, 26 * s, ImVec2(x, 858 * s), Rgba(kAccentR, kAccentG, kAccentB),
         details, ds.x - 2 * x);
    Text(dl, font_small_, 24 * s, ImVec2(x, 898 * s), Rgba(170, 200, 170, 0.8f),
         std::string("/data/xps360/") + g.key, ds.x - 2 * x);
  }

  // A pad button: a circle with the PlayStation cross, or the D-pad arrows.
  void DrawCross(ImDrawList* dl, ImVec2 c, float r, float s) {
    dl->AddCircleFilled(c, r, Rgba(255, 255, 255, 0.92f), 32);
    const float k = r * 0.42f;
    const ImU32 ink = Rgba(16, 40, 18);
    dl->AddLine(ImVec2(c.x - k, c.y - k), ImVec2(c.x + k, c.y + k), ink, 3.2f * s);
    dl->AddLine(ImVec2(c.x - k, c.y + k), ImVec2(c.x + k, c.y - k), ink, 3.2f * s);
  }
  // XPS360 8a: the Triangle button (outline triangle in a white circle).
  void DrawTriangleButton(ImDrawList* dl, ImVec2 c, float r, float s) {
    dl->AddCircleFilled(c, r, Rgba(255, 255, 255, 0.92f), 32);
    const ImU32 ink = Rgba(16, 40, 18);
    const float k = r * 0.5f;
    dl->AddTriangle(ImVec2(c.x, c.y - k), ImVec2(c.x + k * 0.95f, c.y + k * 0.62f),
                    ImVec2(c.x - k * 0.95f, c.y + k * 0.62f), ink, 2.6f * s);
  }

  // XPS360 8a: the Options panel over the launcher (same green look).
  void DrawOptions(ImDrawList* dl, ImVec2 ds, float s) {
    dl->AddRectFilled(ImVec2(0, 0), ds, Rgba(0, 8, 2, 0.62f));
    const float w = 980 * s, h = 470 * s;
    const ImVec2 p0(ds.x * 0.5f - w * 0.5f, ds.y * 0.5f - h * 0.5f);
    const ImVec2 p1(p0.x + w, p0.y + h);
    const float r = 18 * s;
    dl->AddRectFilled(ImVec2(p0.x + 10 * s, p0.y + 14 * s),
                      ImVec2(p1.x + 10 * s, p1.y + 14 * s), Rgba(0, 0, 0, 0.35f), r);
    dl->AddRectFilledMultiColor(p0, p1, Rgba(20, 74, 26, 0.97f), Rgba(16, 62, 22, 0.97f),
                                Rgba(6, 26, 9, 0.97f), Rgba(8, 30, 11, 0.97f));
    dl->AddRect(p0, p1, Rgba(kAccentR, kAccentG, kAccentB, 0.85f), r, 0, 3 * s);
    const float x = p0.x + 48 * s;
    const Game& g = games_[selected_];
    Text(dl, font_small_, 26 * s, ImVec2(x, p0.y + 34 * s),
         Rgba(kAccentR, kAccentG, kAccentB), "Options");
    Text(dl, font_mid_, 40 * s, ImVec2(x, p0.y + 66 * s), Rgba(255, 255, 255),
         g.Name(), w - 96 * s);
    auto own = res_.games.find(g.key);
    const std::string game_value =
        own != res_.games.end()
            ? ResolutionText(own->second)
            : std::string("Default");  // XPS360 gocat
    const std::string rows[2][2] = {
        {"Resolution (this game)", game_value},
        {"Resolution (every game)", ResolutionText(DefaultScale())}};
    for (int i = 0; i < 2; ++i) {
      const float y = p0.y + (150 + i * 92) * s;
      const bool chosen = i == options_row_;
      const ImVec2 r0(x - 18 * s, y - 14 * s), r1(p1.x - 30 * s, y + 58 * s);
      if (chosen) {
        dl->AddRectFilled(r0, r1, Rgba(kAccentR, kAccentG, kAccentB, 0.16f), 10 * s);
        dl->AddRect(r0, r1, Rgba(kAccentR, kAccentG, kAccentB, 0.9f), 10 * s, 0,
                    2.5f * s);
      }
      Text(dl, font_small_, 28 * s, ImVec2(x, y + 8 * s),
           chosen ? Rgba(255, 255, 255) : Rgba(200, 225, 200, 0.85f), rows[i][0]);
      // "<  value  >" at the right.
      const float vx = p1.x - 70 * s;
      const ImVec2 vs = font_small_->CalcTextSizeA(28 * s, FLT_MAX, 0, Ui(rows[i][1]).c_str());
      Text(dl, font_small_, 28 * s, ImVec2(vx - 30 * s, y + 8 * s),
           chosen ? Rgba(255, 255, 255) : Rgba(200, 225, 200, 0.85f), rows[i][1], 0,
           1.0f);
      if (chosen) {
        const ImU32 a = Rgba(kAccentR, kAccentG, kAccentB);
        const float cy = y + 22 * s, ax = vx - 30 * s - vs.x - 26 * s;
        dl->AddTriangleFilled(ImVec2(ax, cy), ImVec2(ax + 12 * s, cy - 10 * s),
                              ImVec2(ax + 12 * s, cy + 10 * s), a);
        dl->AddTriangleFilled(ImVec2(vx, cy), ImVec2(vx - 12 * s, cy + 10 * s),
                              ImVec2(vx - 12 * s, cy - 10 * s), a);
      }
    }
    Text(dl, font_small_, 22 * s, ImVec2(x, p0.y + 330 * s), Rgba(170, 200, 170, 0.85f),
         "1x = 1280x720    2x = 2560x1440    3x = 3840x2160 (4K)", w - 96 * s);
    Text(dl, font_small_, 22 * s, ImVec2(x, p0.y + 360 * s), Rgba(170, 200, 170, 0.85f),
         "Higher is sharper and needs more GPU time. Used at the next start.",
         w - 96 * s);
    Text(dl, font_small_, 22 * s, ImVec2(x, p0.y + 400 * s), Rgba(255, 255, 255, 0.9f),
         "Up/Down choose    Left/Right change    Circle or Triangle close",
         w - 96 * s);
  }

  void DrawArrows(ImDrawList* dl, ImVec2 c, float r) {
    dl->AddCircleFilled(c, r, Rgba(255, 255, 255, 0.92f), 32);
    const ImU32 ink = Rgba(16, 40, 18);
    const float a = r * 0.55f, b = r * 0.32f;
    dl->AddTriangleFilled(ImVec2(c.x - a, c.y), ImVec2(c.x - a + b, c.y - b),
                          ImVec2(c.x - a + b, c.y + b), ink);
    dl->AddTriangleFilled(ImVec2(c.x + a, c.y), ImVec2(c.x + a - b, c.y + b),
                          ImVec2(c.x + a - b, c.y - b), ink);
  }

  void DrawHints(ImDrawList* dl, ImVec2 ds, float s) {
    const float y = 1000 * s, r = 19 * s;
    float x = ds.x - 96 * s;
    if (!games_.empty()) {
      const ImVec2 w1 = font_small_->CalcTextSizeA(26 * s, FLT_MAX, 0, Ui("Start").c_str());
      x -= w1.x;
      Text(dl, font_small_, 26 * s, ImVec2(x, y - 14 * s), Rgba(255, 255, 255), "Start");
      x -= 12 * s + r;
      DrawCross(dl, ImVec2(x, y), r, s);
      x -= r + 44 * s;
      const ImVec2 w2 = font_small_->CalcTextSizeA(26 * s, FLT_MAX, 0, Ui("Choose").c_str());
      x -= w2.x;
      Text(dl, font_small_, 26 * s, ImVec2(x, y - 14 * s), Rgba(255, 255, 255), "Choose");
      x -= 12 * s + r;
      DrawArrows(dl, ImVec2(x, y), r);
      // XPS360 8a: Triangle = Options.
      x -= r + 44 * s;
      const ImVec2 w3 = font_small_->CalcTextSizeA(26 * s, FLT_MAX, 0, Ui("Options").c_str());
      x -= w3.x;
      Text(dl, font_small_, 26 * s, ImVec2(x, y - 14 * s), Rgba(255, 255, 255), "Options");
      x -= 12 * s + r;
      DrawTriangleButton(dl, ImVec2(x, y), r, s);
    }
    Text(dl, font_small_, 22 * s, ImVec2(96 * s, y - 12 * s), Rgba(150, 190, 150, 0.7f),
         "Xbox 360 games on PS5");
  }

  void DrawStarting(ImDrawList* dl, ImVec2 ds, float s, State state,
                    const std::string& error) {
    dl->AddRectFilled(ImVec2(0, 0), ds, Rgba(0, 8, 2, 0.72f));
    const ImVec2 c(ds.x * 0.5f, ds.y * 0.5f);
    if (state == State::kError) {
      Text(dl, font_mid_, 40 * s, ImVec2(c.x, c.y - 60 * s), Rgba(255, 210, 120),
           "Could not start the game", 0, 0.5f);
      Text(dl, font_small_, 26 * s, ImVec2(c.x, c.y + 5 * s), Rgba(230, 230, 230),
           error, ds.x - 200 * s, 0.5f);
      return;
    }
    Text(dl, font_small_, 28 * s, ImVec2(c.x, c.y - 110 * s), Rgba(kAccentR, kAccentG, kAccentB),
         "Starting", 0, 0.5f);
    Text(dl, font_mid_, 52 * s, ImVec2(c.x, c.y - 66 * s), Rgba(255, 255, 255),
         starting_name_, ds.x - 200 * s, 0.5f);
    // Spinner: eight dots chasing round.
    for (int i = 0; i < 8; ++i) {
      const float a = time_ * 5.0f + i * 0.785f;
      const float alpha = 0.15f + 0.85f * (i / 7.0f);
      dl->AddCircleFilled(ImVec2(c.x + std::cos(a) * 34 * s, c.y + 70 * s + std::sin(a) * 34 * s),
                          6 * s, Rgba(kAccentR, kAccentG, kAccentB, alpha), 16);
    }
  }

  void Snap(ImDrawList* dl, ImVec2 ds) {
    Snapshot snap;
    snap.size = ds;
    snap.vtx.assign(dl->VtxBuffer.Data, dl->VtxBuffer.Data + dl->VtxBuffer.Size);
    snap.idx.assign(dl->IdxBuffer.Data, dl->IdxBuffer.Data + dl->IdxBuffer.Size);
    for (const ImDrawCmd& cmd : dl->CmdBuffer) {
      if (cmd.UserCallback || !cmd.ElemCount) continue;
      snap.cmds.push_back({cmd.ClipRect, cmd.GetTexID(), cmd.IdxOffset,
                           cmd.ElemCount, cmd.VtxOffset});
    }
    // Textures: the font atlas and the icons (their CPU copies).
    ImGuiIO& io = ImGui::GetIO();
    unsigned char* pixels = nullptr;
    int w = 0, h = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
    if (pixels && (atlas_.w != w || atlas_.h != h)) {
      atlas_.w = w;
      atlas_.h = h;
      atlas_.rgba.assign(pixels, pixels + size_t(w) * h * 4);
    }
    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    snapshot_ = std::move(snap);
    snapshot_tex_.clear();
    snapshot_tex_[io.Fonts->TexID] = &atlas_;
    for (const Art& art : art_) {
      if (art.texture) {
        snapshot_tex_[reinterpret_cast<ImTextureID>(art.texture.get())] = &art.icon;
      }
    }
    snapshot_ready_ = true;
  }

  std::unique_ptr<xe::hid::ps5::DualSenseInputDriver> pad_;
  xe::ui::ImmediateDrawer* immediate_drawer_ = nullptr;
  ImFont* font_big_ = nullptr;
  ImFont* font_mid_ = nullptr;
  ImFont* font_small_ = nullptr;

  std::vector<Game> games_;  // UI thread only (lists arrive via SetGames)
  uint32_t generation_ = 0;
  std::string scan_error_;
  bool has_pending_ = false;
  std::vector<Game> pending_games_;
  std::string pending_key_;
  uint32_t pending_generation_ = 0;
  std::string pending_error_;
  std::vector<Art> art_;
  std::mutex updates_mutex_;
  std::vector<Update> updates_;

  int selected_ = 0;
  float scroll_ = 0;
  float time_ = 0;
  float fps_since_ = 0;
  float worst_dt_ = 0;
  int frames_ = 0;
  int held_dir_ = 0;
  float repeat_in_ = 0;
  bool start_was_ = false;
  bool start_released_ = false;
  // XPS360 8a: the Options panel (UI thread; options_shown_ for Browsing()).
  ResolutionChoices res_;
  bool options_open_ = false;
  std::atomic<bool> options_shown_{false};
  int options_row_ = 0;
  int held_vdir_ = 0;
  bool triangle_was_ = false;
  bool circle_was_ = false;

  std::mutex launch_mutex_;
  std::string selected_key_;  // 5r (launch_mutex_)
  std::atomic<int64_t> last_input_ms_{SteadyNowMs()};
  State state_ = State::kBrowse;
  std::string launch_key_;
  std::string starting_name_;
  std::string error_;

  std::atomic<bool> snapshot_wanted_{false};
  std::mutex snapshot_mutex_;
  bool snapshot_ready_ = false;
  Snapshot snapshot_;
  std::map<ImTextureID, const Image*> snapshot_tex_;
  Image atlas_;
};

// ============================================================ the run
// Owned for the life of the process (the app restarts, never tears down).
std::unique_ptr<xe::ui::GraphicsProvider> g_provider;
std::unique_ptr<xe::ui::Presenter> g_presenter;
std::unique_ptr<xe::ui::ImmediateDrawer> g_immediate;
std::unique_ptr<xe::ui::ImGuiDrawer> g_imgui;

// Remote pad: /data/xps360/pad.cmd, same format and timing as in a game
// (xps360_main.cc): "<buttons hex> <lx> <ly> <rx> <ry> <lt> <rt> <ms>".
class RemotePad {
 public:
  void Poll(int elapsed_ms) {
    if (FILE* f = xps360::DevHooks()  // XPS360 rel1
                      ? std::fopen("/data/xps360/pad.cmd", "r")
                      : nullptr) {
      char line[160];
      while (std::fgets(line, sizeof(line), f)) {
        Step st{};
        if (std::sscanf(line, "%x %d %d %d %d %d %d %d", &st.buttons, &st.lx,
                        &st.ly, &st.rx, &st.ry, &st.lt, &st.rt, &st.ms) == 8) {
          steps_.push_back(st);
        }
      }
      std::fclose(f);
      std::remove("/data/xps360/pad.cmd");
      XELOGI("remote pad: {} steps queued", steps_.size());
    }
    left_ms_ -= elapsed_ms;
    if (left_ms_ > 0) return;
    if (!steps_.empty()) {
      const Step st = steps_.front();
      steps_.pop_front();
      ::xps360_remote_buttons.store(uint16_t(st.buttons));
      ::xps360_remote_sticks[0].store(int16_t(st.lx));
      ::xps360_remote_sticks[1].store(int16_t(st.ly));
      ::xps360_remote_sticks[2].store(int16_t(st.rx));
      ::xps360_remote_sticks[3].store(int16_t(st.ry));
      ::xps360_remote_triggers[0].store(uint8_t(st.lt));
      ::xps360_remote_triggers[1].store(uint8_t(st.rt));
      ::xps360_remote_active.store(1);
      left_ms_ = st.ms;
    } else if (::xps360_remote_active.load()) {
      ::xps360_remote_buttons.store(0);
      for (auto& a : ::xps360_remote_sticks) a.store(0);
      for (auto& a : ::xps360_remote_triggers) a.store(0);
    }
  }

  bool Active() const { return !steps_.empty() || left_ms_ > 0; }  // 5r

 private:
  struct Step {
    unsigned buttons;
    int lx, ly, rx, ry, lt, rt, ms;
  };
  std::deque<Step> steps_;
  int left_ms_ = 0;
};

void LauncherView::WriteLive() {
  LauncherView* view = this;
  view->RequestSnapshot();
  Snapshot snap;
  std::map<ImTextureID, const Image*> tex;
  bool got = false;
  for (int i = 0; i < 25 && !(got = view->TakeSnapshot(snap, tex)); ++i) {
    usleep(20000);
  }
  if (!got) return;
  // Icons are only ever added (never freed) while the launcher runs, so the
  // pointers stay good for this picture.
  std::vector<uint8_t> rgb;
  constexpr int kW = 960, kH = 540;
  Rasterize(snap, tex, kW, kH, rgb);
  if (stbi_write_png("/data/xps360/live.tmp", kW, kH, 3, rgb.data(), kW * 3)) {
    std::rename("/data/xps360/live.tmp", "/data/xps360/live.png");
  }
}

// Title info for every game: cache first, else read the executable
// (xps360_titleinfo.cc).
void ReadTitles(View* view, std::vector<Game> games, TitleCache* cache,
                uint32_t generation) {
  // One reader at a time (a rescan starts another).
  static std::mutex readers;
  std::lock_guard<std::mutex> one(readers);
  mkdir((std::string(kDir) + "/icons").c_str(), 0777);
  for (size_t i = 0; i < games.size(); ++i) {
    TitleInfo info;
    Image icon;
    if (!LoadTitleInfo(games[i], cache, info, icon)) continue;
    view->PostTitleInfo(generation, i, info.title_id, info.name,
                        std::move(icon));
  }
  xe::FlushLog();
}

void RestartInto(View* view, const std::string& key) {
  xps360::prepare::Interrupt();  // 5r: records on disk, not counted as a failed try
  XELOGI("XPS360 launcher: restarting the app into {}", key);
  xe::FlushLog();
  // XPS360 5y: 250 ms was a guess for the "Starting" screen; one presented
  // frame is enough (the screen is drawn every 16.7 ms).
  usleep(uint32_t(std::clamp(cvars::ps5_launcher_start_delay_ms, 0, 1000)) * 1000);
  // XPS360 5y: LoadExec's wall time on line 3 of launch.txt (game timeline).
  if (FILE* f = std::fopen(kLaunchFile, "a")) {
    std::fprintf(f, "x=%lld\n", (long long)xps360::timeline::RealtimeMs());
    std::fclose(f);
  }
  const int rc = LoadExecSelf();  // xps360_start.cc
  view->LaunchFailed(TF(
      "The app could not restart itself (error {:08X}). Close XPS360 and open "
      "it again: the game starts.",
      uint32_t(rc)));
}

}  // namespace

int ResolutionScaleFor(const std::string& key, std::string* source) {
  const ResolutionChoices c = LoadResolutionChoices();
  auto it = c.games.find(key);
  if (it != c.games.end()) {
    if (source) *source = "this game's launcher choice";
    return it->second;
  }
  if (c.def) {
    if (source) *source = "launcher default for all games";
    return c.def;
  }
  if (source) *source = "built-in default";
  return kResolutionBuiltIn;
}

void Run(xe::ui::WindowedAppContext& app_context, xe::ui::Window* window) {
  std::thread([&app_context, window] {
    __real_pthread_set_name_np(pthread_self(), "XPS360 Launcher");
    const size_t free_at_start = FreeFlexibleMiB();
    mkdir(kDir, 0777);
    TitleCache* cache = new TitleCache();  // lives as long as the process
    cache->Load();
    GameLibrary library;
    uint32_t generation = 1;
    // 5r: the prepare pass gets every list.
    auto feed_prepare = [&] {
      std::vector<xps360::prepare::Entry> entries;
      for (const Game& g : library.games()) {
        // ui8: a game whose drive is not connected waits (no boot file).
        entries.push_back({g.key, g.missing ? std::string() : g.exe_path, g.size, g.mtime});
      }
      xps360::prepare::SetGames(entries);
    };
    auto scan = [&] {
      library.Scan(*cache);
      feed_prepare();
      std::string names;
      for (const Game& g : library.games()) names += " [" + g.key + "]";
      XELOGI("XPS360 launcher: scan {}: {} games in {}:{}", generation,
             library.games().size(), kGames, names);
    };
    scan();
    std::string last = Trim(ReadSmallFile(std::string(kDir) + "/last.txt"));
    {
      // 5r: a prepare restart keeps the chosen game.
      const std::string once = std::string(kDir) + "/select.once";
      const std::string sel = Trim(ReadSmallFile(once));
      if (access(once.c_str(), F_OK) == 0) std::remove(once.c_str());
      if (!sel.empty()) last = sel;
    }
    // XPS360 ui1: the new UI, unless it asked for the old list once.
    const bool v2 = cvars::ps5_launcher_v2 && !ConsumeOldListOnce();

    View* view = nullptr;
    if (v2) {
      XELOGI("XPS360 ui: ps5_launcher_v2 on - the new launcher");
      app_context.CallInUIThreadSynchronous([&] {
        auto* vulkan = xe::ui::vulkan::VulkanProvider::Create(true, true).release();
        g_provider.reset(vulkan);
        if (!g_provider) return;
        g_presenter = g_provider->CreatePresenter();
        if (!g_presenter) return;
        window->SetPresenter(g_presenter.get());
        view = xps360::xui::CreateMetroHome(
            window, g_presenter.get(), vulkan->vulkan_device(),
            uint32_t(std::clamp(cvars::ps5_launcher_v2_height, 540, 2160)));
        if (view) view->SetGames(library.games(), last, generation, library.error());
      });
      if (!view) {
        XELOGE("XPS360 ui: the new launcher could not start (provider {}, "
               "presenter {})",
               bool(g_provider), bool(g_presenter));
        xe::FlushLog();
        return;
      }
    } else {
      LauncherView* imgui_view = nullptr;
      app_context.CallInUIThreadSynchronous([&] {
        g_provider = xe::ui::vulkan::VulkanProvider::Create(true, true);
        if (!g_provider) return;
        g_presenter = g_provider->CreatePresenter();
        if (!g_presenter) return;
        window->SetPresenter(g_presenter.get());
        g_imgui = std::make_unique<xe::ui::ImGuiDrawer>(window, 0);
        imgui_view = new LauncherView(g_imgui.get(), window);  // owned by the drawer
        imgui_view->SetGames(library.games(), last, generation, library.error());
        g_immediate = g_provider->CreateImmediateDrawer();
        if (g_immediate) {
          g_immediate->SetPresenter(g_presenter.get());
          g_imgui->SetPresenterAndImmediateDrawer(g_presenter.get(),
                                                  g_immediate.get());
          imgui_view->SetImmediateDrawer(g_immediate.get());
        }
      });
      if (!imgui_view || !g_immediate) {
        XELOGE("XPS360 launcher: no Vulkan presenter (provider {}, presenter {})",
               bool(g_provider), bool(g_presenter));
        xe::FlushLog();
        return;
      }
      view = imgui_view;
    }
    XELOGI("XPS360 launcher: on screen, flexible memory {} MiB free ({} MiB "
           "used by the launcher; all of it goes with the restart)",
           FreeFlexibleMiB(), free_at_start - FreeFlexibleMiB());
    xe::FlushLog();
    std::thread(ReadTitles, view, library.games(), cache, generation).detach();
    xps360::prepare::Start();  // 5r

    RemotePad remote;
    auto last_live = std::chrono::steady_clock::now();
    auto last_poll = last_live;
    auto last_look = last_live;
    std::string signature = GamesSignature();
    for (;;) {
      usleep(50000);
      // Step lengths in real time: a sleep can run long on the console, and a
      // 200 ms press held 400 ms became two moves (key repeat).
      const auto poll_now = std::chrono::steady_clock::now();
      remote.Poll(int(std::chrono::duration_cast<std::chrono::milliseconds>(
                          poll_now - last_poll)
                          .count()));
      last_poll = poll_now;
      const std::string key = view->TakeLaunch();
      if (key == kOldListKey) {
        xps360::prepare::Interrupt();  // 5r, as for a game start
        RestartToOldList(view->SelectedKey());  // ui1 (xps360_start.cc)
        view->LaunchFailed("The app could not restart itself.");
      } else if (!key.empty()) {
        RestartInto(view, key);
      }
      const auto now = std::chrono::steady_clock::now();
      xps360::prepare::SetFocus(view->SelectedKey());  // 5r: chosen game first
      // 5r: this process prepared its game and another waits. XPS360 go3
      // (user): never restart the launcher for it - that new process opened
      // on Home after 15 s idle, wherever the user was. The next game is
      // prepared by the next launcher process (after a game is started).
      if (xps360::prepare::WantsRestart()) {
        static bool told = false;
        if (!told) {
          told = true;
          XELOGI("XPS360 go3: prepare pass - next game waits for the next "
                 "launcher start (no restart while the launcher shows)");
        }
      }
      // Games added, removed or still being copied in: list them again.
      if (now - last_look >= std::chrono::seconds(3)) {
        last_look = now;
        const std::string sig = GamesSignature();
        if (sig != signature) {
          signature = sig;
          ++generation;
          scan();
          view->SetGames(library.games(), last, generation, library.error());
          std::thread(ReadTitles, view, library.games(), cache, generation)
              .detach();
        }
      }
      if (now - last_live >= std::chrono::seconds(1)) {
        last_live = now;
        if (xps360::DevHooks() &&  // XPS360 rel1
            access("/data/xps360/live.on", F_OK) == 0) {
          view->WriteLive();
        }
      }
    }
  }).detach();
}

}  // namespace xps360::launcher