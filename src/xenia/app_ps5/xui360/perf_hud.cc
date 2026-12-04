/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 performance overlay (gset). See perf_hud.h.                          *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/perf_hud.h"

#include <pthread.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "xenia/app_ps5/xps360_aot.h"  // CpnLastShare10 (native share)
#include "xenia/app_ps5/xui360/canvas.h"
#include "xenia/app_ps5/xui360/i18n.h"  // XPS360 lang
#include "xenia/app_ps5/xui360/renderer.h"
#include "xenia/base/cvar.h"
#include "xenia/base/xps360_release.h"  // XPS360 rel1
#include "xenia/base/logging.h"
#include "xenia/base/xps360_stats.h"
#include "xenia/base/xps360_timeline.h"  // ThreadTimes
#include "xenia/base/xps360_vclock.h"
#include "xenia/ui/vulkan/vulkan_presenter.h"

DEFINE_int32(ps5_perf_overlay, 0,
             "XPS360 gset: the performance overlay in games: 0 off, 1 FPS only "
             "(a small counter in the top-left corner), 2 full stats (frame "
             "time graph, shown fps / frame generation, GPU, CPUs, native code, "
             "compiles, draws, memory, resolution). Drawn at the TV's "
             "resolution after the picture, never into a generated frame.",
             "XPS360");
DEFINE_int32(ps5_perf_overlay_game, -1,
             "XPS360 gset: one game's own performance overlay (its toml, or the "
             "Guide for this session): -1 = Default (ps5_perf_overlay), "
             "else 0-2 as that option.",
             "XPS360");
DEFINE_bool(ps5_perf_overlay_temp, false,
            "XPS360 gset: the full overlay also shows the console's CPU "
            "temperature (libkernel sceKernelGetCpuTemperature, read once a "
            "second). Off until proven on the console.",
            "XPS360");
DEFINE_bool(ps5_perf_overlay_cpu_check, false,
            "XPS360 dx: while the full overlay is up, every 5 s log the app's "
            "CPU as the kernel's scheduler counts it (kinfo_proc ki_runtime of "
            "every thread, the busiest named) next to the overlay's getrusage "
            "figure.",
            "XPS360");
DECLARE_int32(draw_resolution_scale_x);  // gpu/texture_cache.cc
DECLARE_int32(draw_resolution_scale_y);

extern "C" int32_t sceKernelAvailableFlexibleMemorySize(size_t* available);
extern "C" int sceKernelGetCpuTemperature(int* temperature);
extern "C" void __real_pthread_set_name_np(pthread_t thread, const char* name);

namespace xe::ui::vulkan {
bool Xps360FrameGenOn();  // ui/vulkan/xps360_fgen.inc
extern std::atomic<uint64_t> xps360_fg_generated_total;  // XPS360 gset
}  // namespace xe::ui::vulkan
// app_ps5/way3_ps5.cc: the way-3 (native) compile tier's queue counters.
namespace way3tier {
extern std::atomic<uint64_t> g_queued, g_compiled, g_failed;
}  // namespace way3tier

namespace xps360::xui::perfhud {

namespace {

namespace vk = xe::ui::vulkan;
namespace st = xe::xps360_stats;
namespace vc = xe::xps360_vclock;
using Clock = std::chrono::steady_clock;

int64_t NowUs() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             Clock::now().time_since_epoch())
      .count();
}

std::string Thousands(uint64_t v) {
  std::string s = std::to_string(v);
  for (int i = int(s.size()) - 3; i > 0; i -= 3) s.insert(size_t(i), ",");
  return s;
}

constexpr int kGraph = 120;     // frames in the graph
constexpr int kGuestCpus = 6;   // the 360's hardware threads

// XPS360 dx (ps5_perf_overlay_cpu_check): the app's CPU from the scheduler's
// per-thread run time (kinfo_proc ki_runtime, us), to check the overlay's
// getrusage figure against; logs the total and the busiest threads.
void CpuCheck(int64_t now_us, double overlay_cores) {
  static int64_t last_us = 0;
  static uint64_t last_ru = 0;
  static std::map<int, uint64_t> last_rt;
  if (now_us - last_us < 5000000) return;
  uint64_t u[4] = {};
  const uint64_t ru = st::Usage(true, u) ? u[0] + u[1] : 0;
  static std::vector<xps360::timeline::ThreadTime> th(512);
  const int n = xps360::timeline::ThreadTimes(th.data(), int(th.size()));
  if (n < 0) {
    XELOGI("XPS360 dx cpu check: sysctl failed");
    last_us = now_us;
    return;
  }
  std::map<int, uint64_t> rt;
  std::vector<std::pair<uint64_t, std::string>> busy;
  uint64_t total = 0;
  for (int i = 0; i < n; ++i) {
    rt[th[i].tid] = th[i].runtime_us;
    auto it = last_rt.find(th[i].tid);
    if (last_us && it != last_rt.end() && th[i].runtime_us >= it->second) {
      const uint64_t d = th[i].runtime_us - it->second;
      total += d;
      busy.push_back({d, th[i].name});
    }
  }
  if (last_us) {
    const double wall = double(now_us - last_us);
    std::sort(busy.begin(), busy.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    std::string top;
    for (size_t i = 0; i < busy.size() && i < 12; ++i) {
      top += fmt::format("{}{} {:.0f}%", i ? ", " : "", busy[i].second,
                         100.0 * double(busy[i].first) / wall);
    }
    XELOGI("XPS360 dx cpu check: overlay {:.2f} cores (getrusage, 1 s) | "
           "getrusage {:.2f} cores and scheduler {:.2f} cores (ki_runtime, {} "
           "entries) over the same {:.1f} s | busiest: {}",
           overlay_cores, double(ru - last_ru) / wall, double(total) / wall, n,
           wall / 1e6, top);
  }
  last_ru = ru;
  last_rt.swap(rt);
  last_us = now_us;
}

// One reading of the counters (4 a second).
struct Reading {
  int64_t us = 0;
  uint64_t tick = 0;
  uint64_t frames = 0, flips = 0, gpu_ns = 0, cp_exec = 0, draws = 0;
  uint64_t pipelines = 0, w3_done = 0, generated = 0;
  uint64_t cpu[kGuestCpus] = {};
  uint64_t proc_us = 0, paints = 0;
  bool proc_ok = false;
};

class Hud final : public vk::Xps360PaintHud {
 public:
  explicit Hud(vk::VulkanDevice* device) : device_(device) {}

  // Any thread: the renderer, made once on its own thread.
  void EnsureRenderer() {
    if (init_started_.exchange(true)) return;
    std::thread([this] {
      __real_pthread_set_name_np(pthread_self(), "XPS360 perf HUD init");
      const auto t0 = Clock::now();
      auto r = std::make_unique<Renderer>(device_, true);
      // XPS360 lang: its words' glyphs first (the full overlay once), so the
      // upload below has them: the paint thread never uploads.
      {
        DrawList warm;
        BuildInto(warm, 2, 1080);
      }
      if (!r->Initialize() || !r->UploadNow()) {
        XELOGE("XPS360 gset: performance overlay renderer failed - no overlay");
        return;
      }
      renderer_.store(r.release(), std::memory_order_release);
      XELOGI("XPS360 gset: performance overlay ready in {} ms",
             std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0)
                 .count());
    }).detach();
  }

  void Xps360HudPrepare(VkCommandBuffer cmd, uint64_t submission) override {
    Renderer* r = renderer_.load(std::memory_order_acquire);
    if (!r || !Mode()) return;
    r->HudPrepare(cmd, submission);
    prepared_ = submission;
  }

  void Xps360HudDraw(VkCommandBuffer cmd, VkRenderPass pass, VkFormat format,
                     uint32_t width, uint32_t height, uint64_t submission,
                     uint32_t guest_width, uint32_t guest_height,
                     bool generated) override {
    const int mode = Mode();
    Renderer* r = renderer_.load(std::memory_order_acquire);
    if (!mode || !r || prepared_ != submission || !width || !height) return;
    const int64_t t0 = NowUs();
    if (guest_width && guest_height) {
      guest_w_ = guest_width;
      guest_h_ = guest_height;
    }
    out_w_ = width;
    out_h_ = height;
    ++paints_;
    if (generated) ++generated_paints_;
    TakeFrames();
    // Light: the picture is rebuilt only when the numbers change (4 a
    // second) or the mode / TV size does; other paints redraw the same list.
    const bool sampled = t0 - last_.us >= 250000;
    if (sampled) Sample(t0, mode);
    if (sampled || list_.vertices.empty() || built_mode_ != mode || built_h_ != height) {
      list_.Clear();
      BuildInto(list_, mode, height);
      built_mode_ = mode;
      built_h_ = height;
    }
    // XPS360 lang: new glyphs (another language's words, the Guide's) reach
    // this renderer's atlas before the pass (outside it; no queue is held
    // here).
    if (r->GlyphsStale()) r->UploadNow();
    const bool ok = r->DrawInPass(cmd, pass, width, height, list_, submission);
    // Cost: this paint's CPU time (build + record); the GPU's from the
    // renderer's timestamps (a paint kHudRing back).
    const double ms = double(NowUs() - t0) / 1000.0;
    cost_sum_ += ms;
    cost_max_ = std::max(cost_max_, ms);
    gpu_sum_ += r->hud_gpu_ms();
    gpu_max_ = std::max(gpu_max_, double(r->hud_gpu_ms()));
    ++cost_n_;
    last_cost_ms_ = ms;
    if (!ok) ++failed_;
    if (t0 - log_us_ >= 10000000) {
      if (log_us_ && cost_n_) {
        XELOGI("XPS360 perf overlay: mode {} ({}), {} paints in 10 s ({} "
               "generated), cost CPU avg {:.3f} max {:.3f} ms, GPU avg {:.3f} max "
               "{:.3f} ms, {} vertices, {}x{} format {}, {} not drawn",
               mode, mode == 1 ? "FPS" : "full", cost_n_, generated_paints_,
               cost_sum_ / cost_n_, cost_max_, gpu_sum_ / cost_n_, gpu_max_,
               list_.vertices.size(), width, height, int(format), failed_);
      }
      log_us_ = t0;
      cost_sum_ = cost_max_ = gpu_sum_ = gpu_max_ = 0;
      cost_n_ = failed_ = 0;
      generated_paints_ = 0;
    }
  }

  // The overlay's picture into |list| for a target |height| high.
  void BuildInto(DrawList& list, int mode, uint32_t height) {
    // ov2: XPSemu's counter at its own sizes (1080p units, scaled).
    Canvas cv(list, float(height));
    cv.SetMirror(false);  // XPS360 lang: stays where it is set, any language
    DrawCounter(cv, mode);
  }

 private:
  // XPS360 gset test tool: while /data/xps360/hudshot.on exists the overlay
  // is also drawn into the game's output image (the Guide's path), so the
  // live / burst / L3+R3 captures - which read that image, not the TV's -
  // show it. Frame generation idles meanwhile, as with the Guide up.
  class Mirror final : public vk::Xps360GuestOutputOverlay {
   public:
    Mirror(Hud* hud, vk::VulkanDevice* device) : hud_(hud), device_(device) {}
    bool Xps360Record(VkImage image, VkImageView view, uint64_t version,
                      uint32_t width, uint32_t height, bool fresh_frame) override {
      if (failed_ || !fresh_frame) return false;
      if (!renderer_) {
        auto r = std::make_unique<Renderer>(device_, true);
        if (!r->Initialize()) {
          failed_ = true;
          return false;
        }
        renderer_ = std::move(r);
      }
      const int mode = Mode();
      if (!mode) return false;
      list_.Clear();
      hud_->BuildInto(list_, mode, height);
      return renderer_->Record(image, view, version, width, height, list_);
    }
    void Xps360Submit() override { renderer_->Submit(); }

   private:
    Hud* hud_;
    vk::VulkanDevice* device_;
    std::unique_ptr<Renderer> renderer_;
    DrawList list_;
    bool failed_ = false;
  };

  void CheckMirror(int64_t now_us) {
    if (now_us - mirror_check_us_ < 1000000) return;
    mirror_check_us_ = now_us;
    const bool want = xps360::DevHooks() &&  // XPS360 rel1
                      access("/data/xps360/hudshot.on", F_OK) == 0;
    vk::Xps360GuestOutputOverlay* cur =
        vk::xps360_guest_output_overlay.load(std::memory_order_acquire);
    if (want && !cur) {
      if (!mirror_) mirror_ = new Mirror(this, device_);
      vk::xps360_guest_output_overlay.store(mirror_, std::memory_order_release);
      XELOGI("XPS360 gset: hudshot.on - overlay mirrored into the game's output");
    } else if (!want && mirror_ && cur == mirror_) {
      vk::xps360_guest_output_overlay.store(nullptr, std::memory_order_release);
      XELOGI("XPS360 gset: hudshot.on gone - mirror off");
    }
  }

  // New guest frame times from the governor's swap ring (written by the GPU
  // thread on every guest swap; 16 deep, so 4 paints a second would do).
  void TakeFrames() {
    auto& s = vc::governor::swap_state;
    const uint32_t pos = s.ring_pos;
    const uint32_t count = s.ring_count;
    if (!count) return;
    if (!ring_seen_) {
      ring_seen_ = true;
      ring_pos_ = pos;
      return;
    }
    uint32_t n = (pos + 16 - ring_pos_) % 16;
    const uint64_t freq = vc::TickFrequency();
    for (uint32_t i = 0; i < n && freq; ++i) {
      const uint64_t dt = s.ring[(ring_pos_ + i) % 16];
      graph_[graph_pos_] = float(double(dt) * 1000.0 / double(freq));
      graph_pos_ = (graph_pos_ + 1) % kGraph;
      graph_n_ = std::min(graph_n_ + 1, kGraph);
    }
    ring_pos_ = pos;
  }

  Reading Read(int64_t us) const {
    Reading r;
    r.us = us;
    r.tick = vc::Ticks();
    r.frames = st::frame.load(std::memory_order_relaxed);
    r.flips = vc::flip_total.load(std::memory_order_relaxed);
    r.gpu_ns = st::gpu_ns_total.load(std::memory_order_relaxed);
    r.cp_exec = st::cp_exec_ticks.load(std::memory_order_relaxed);
    r.draws = st::draws.load();
    r.pipelines = st::pipeline_count.load(std::memory_order_relaxed);
    r.w3_done = way3tier::g_compiled.load(std::memory_order_relaxed) +
                way3tier::g_failed.load(std::memory_order_relaxed);
    r.generated = vk::xps360_fg_generated_total.load(std::memory_order_relaxed);
    for (int c = 0; c < kGuestCpus; ++c) {
      r.cpu[c] = st::guest_cpu_busy_ticks[c].load(std::memory_order_relaxed);
    }
    r.paints = paints_;
    // Process CPU time (user + system, getrusage). Not XPSemu's
    // CLOCK_PROCESS_CPUTIME_ID: on the console that reads a flat 100 %.
    uint64_t u[4] = {};
    if (st::Usage(true, u)) {
      r.proc_us = u[0] + u[1];
      r.proc_ok = true;
    }
    return r;
  }

  void Sample(int64_t now_us, int mode) {
    CheckMirror(now_us);  // test tool (hudshot.on)
    const Reading cur = Read(now_us);
    if (last_.us) {
      const double s = std::max(1e-3, double(cur.us - last_.us) / 1e6);
      const double ticks = std::max(1.0, double(cur.tick - last_.tick));
      const double frames = double(cur.frames - last_.frames);
      // fps and shown over the last second (4 readings back): a 250 ms
      // window swings 28 / 32 in a steady 30 fps game.
      const Reading& old = win_[win_pos_];
      if (old.us && cur.us > old.us) {
        const double ws = double(cur.us - old.us) / 1e6;
        fps_ = double(cur.frames - old.frames) / ws;
        shown_ = double(cur.flips - old.flips) / ws;
        display_ = double(cur.paints - old.paints) / ws;
        // XPS360 fg2x (issue #12): the pictures a second with frame
        // generation - the game's frames plus the generated ones, same 1 s.
        gen_1s_ = double(cur.generated - old.generated) / ws;
      } else {
        fps_ = frames / s;
        shown_ = double(cur.flips - last_.flips) / s;
        gen_1s_ = double(cur.generated - last_.generated) / s;
      }
      gpu_ms_ = frames > 0 ? double(cur.gpu_ns - last_.gpu_ns) / 1e6 / frames : 0;
      gpu_busy_ = 100.0 * double(cur.cp_exec - last_.cp_exec) / ticks;
      draws_ = frames > 0 ? double(cur.draws - last_.draws) / frames : 0;
      pipes_rate_ = double(cur.pipelines - last_.pipelines) / s;
      w3_rate_ = double(cur.w3_done - last_.w3_done) / s;
      gen_rate_ = double(cur.generated - last_.generated) / s;
      for (int c = 0; c < kGuestCpus; ++c) {
        cpu_[c] = std::clamp(100.0 * double(cur.cpu[c] - last_.cpu[c]) / ticks, 0.0, 100.0);
      }
      // App CPU (process CPU time / wall time) over the same 1 s window as
      // the fps: a 250 ms slice jumps with every compile burst.
      if (old.us && old.proc_ok && cur.proc_ok && cur.us > old.us) {
        app_cores_ = double(cur.proc_us - old.proc_us) / double(cur.us - old.us);
      } else {
        app_cores_ = cur.proc_ok && last_.proc_ok
                         ? double(cur.proc_us - last_.proc_us) / 1e6 / s
                         : -1;
      }
      frame_ms_ = fps_ > 0.5 ? 1000.0 / fps_ : 0;
      if (mode == 2 && cvars::ps5_perf_overlay_cpu_check) {
        CpuCheck(now_us, app_cores_);
      }
    }
    last_ = cur;
    win_[win_pos_] = cur;
    win_pos_ = (win_pos_ + 1) % kWindow;
    fg_on_ = vk::Xps360FrameGenOn();
    fg_engaged_ = vc::governor::fg_active.load(std::memory_order_relaxed) != 0;
    if (mode == 2) {
      const uint64_t q = way3tier::g_queued.load(std::memory_order_relaxed);
      w3_waiting_ = q > cur.w3_done ? int64_t(q - cur.w3_done) : 0;
      creating_ = st::dtg_creating.load(std::memory_order_relaxed);
      native10_ = xps360_aot::CpnLastShare10();
      size_t avail = 0;
      if (sceKernelAvailableFlexibleMemorySize(&avail) == 0) free_mb_ = int64_t(avail >> 20);
      generated_total_ = cur.generated;
      if (cvars::ps5_perf_overlay_temp && now_us - temp_us_ >= 1000000) {
        temp_us_ = now_us;
        int t = 0;
        const int rc = sceKernelGetCpuTemperature(&t);
        temp_ = rc == 0 && t > 0 && t < 130 ? t : -1;
        if (!temp_logged_) {
          temp_logged_ = true;
          XELOGI("XPS360 gset: sceKernelGetCpuTemperature: rc {:08X}, value {}",
                 uint32_t(rc), t);
        }
      }
    }
  }

  // ov2: XPSemu's FPS counter, as it is (its quick menu's DrawCounter):
  // a dark green translucent box (0,20,0 at 60 %, round 10) at 30,30 of a
  // 1080p screen, 28 px text, 34 px lines, 14 px padding; the first line
  // "NN FPS" green / yellow / red by speed, the others white. Full adds
  // its rows (shown fps with frame gen, frame time, display fps, CPU, free
  // memory, the console + resolution) filled with XPS360's numbers.
  void DrawCounter(Canvas& cv, int mode) {
    const float s = 720.0f / 1080.0f;  // XPSemu's 1080p units -> ours
    const bool full = mode == 2;
    // XPS360 fg2x (issue #12): with frame generation making pictures the
    // counter shows both, the game's fps -> the pictures a second ("30 -> 60
    // FPS"); "30 FPS FG" read as frame generation not working. Generated
    // pictures in the last second, not the engaged flag of this moment (a
    // single quick frame clears it for one frame).
    const bool fg = fg_on_ && (fg_engaged_ || gen_1s_ >= 1.0);
    const int pictures = int(std::lround(fps_ + gen_1s_));
    std::string lines[8];
    int n = 0;
    // XPS360 lang: the labels in the app language (numbers and units as
    // they are).
    using xps360::xui::i18n::TF;
    lines[n++] = fg ? fmt::format("{} → {} FPS", int(fps_ + 0.5), pictures)
                    : fmt::format("{} FPS", int(fps_ + 0.5));
    if (full && fg) lines[n++] = TF("Shown  {} FPS", pictures);
    if (full) {
      lines[n++] = TF("Frame time  {:.0f} ms", frame_ms_);
      lines[n++] = TF("Display  {} FPS", int(std::lround(display_)));
      // XPS360 dx: in cores (the app runs on several; "480% of a core" read
      // as a broken number).
      if (app_cores_ >= 0) {
        lines[n++] = TF("CPU  {:.1f} cores", app_cores_);
      }
      if (free_mb_ >= 0) lines[n++] = TF("Free memory  {} MB", free_mb_);
      lines[n++] = TF("Xbox 360 512 MB  -  x{} resolution",
                      std::max(1, int(cvars::draw_resolution_scale_x)));
    }
    const Font f = Font::kSemilight;
    const float size = 28 * s, pad = 14 * s, line = 34 * s;
    float w = 0;
    // XPSemu's font is Roboto Condensed; ours (Selawik) is narrowed to the
    // same width with the canvas's horizontal scale.
    constexpr float kCondensed = 0.86f;
    for (int i = 0; i < n; ++i) w = std::max(w, Canvas::Measure(f, size, lines[i]) * kCondensed);
    const float x0 = 30 * s, y0 = 30 * s;
    const float bw = w + 2 * pad, bh = n * line + 2 * pad - 6 * s;
    cv.Rect(x0, y0, bw, bh, Color{0, 20, 0, 153}, 10 * s);
    const Color col = fps_ >= 28   ? Color{205, 245, 45, 255}
                      : fps_ >= 18 ? Color{255, 210, 60, 255}
                                   : Color{255, 90, 70, 255};
    // ImGui places a line by its top; the baseline sits ~0.8 em below.
    Canvas::Xform narrow;
    narrow.sx = kCondensed;
    narrow.tx = (x0 + pad) * (1 - kCondensed);
    cv.SetTransform(narrow);
    for (int i = 0; i < n; ++i) {
      cv.Text(f, size, x0 + pad, y0 + pad + i * line + size * 0.86f,
              i == 0 ? col : Color{255, 255, 255, 230}, lines[i]);
    }
    cv.ResetTransform();
  }

  vk::VulkanDevice* device_;
  std::atomic<bool> init_started_{false};
  std::atomic<Renderer*> renderer_{nullptr};
  // Paint thread only.
  uint64_t prepared_ = UINT64_MAX;
  DrawList list_;
  int built_mode_ = -1;
  uint32_t built_h_ = 0;
  Reading last_;
  static constexpr int kWindow = 4;  // readings: 1 s for fps / shown
  Reading win_[kWindow];
  int win_pos_ = 0;
  double fps_ = 0, shown_ = 0, frame_ms_ = 0, gpu_ms_ = 0, gpu_busy_ = 0,
         draws_ = 0, pipes_rate_ = 0, w3_rate_ = 0, gen_rate_ = 0, app_cores_ = -1;
  double gen_1s_ = 0;  // XPS360 fg2x: generated pictures a second (1 s)
  double cpu_[kGuestCpus] = {};
  double display_ = 0;  // paints a second (XPSemu's Display)
  int64_t w3_waiting_ = 0, creating_ = 0, free_mb_ = -1;
  int native10_ = -1, temp_ = -1;
  int64_t temp_us_ = 0;
  bool temp_logged_ = false;
  uint64_t generated_total_ = 0;
  bool fg_on_ = false, fg_engaged_ = false;
  uint32_t guest_w_ = 0, guest_h_ = 0, out_w_ = 0, out_h_ = 0;
  Mirror* mirror_ = nullptr;  // test tool, never freed
  int64_t mirror_check_us_ = 0;
  float graph_[kGraph] = {};
  int graph_pos_ = 0, graph_n_ = 0;
  uint32_t ring_pos_ = 0;
  bool ring_seen_ = false;
  uint64_t paints_ = 0, generated_paints_ = 0;
  int64_t log_us_ = 0;
  double cost_sum_ = 0, cost_max_ = 0, gpu_sum_ = 0, gpu_max_ = 0, last_cost_ms_ = 0;
  uint64_t cost_n_ = 0, failed_ = 0;
};

Hud* g_hud = nullptr;

void Publish() {
  if (!g_hud) return;
  const int mode = Mode();
  if (mode) g_hud->EnsureRenderer();
  vk::xps360_paint_hud.store(mode ? g_hud : nullptr, std::memory_order_release);
}

}  // namespace

int Mode() {
  const int m = cvars::ps5_perf_overlay_game >= 0 ? int(cvars::ps5_perf_overlay_game)
                                                  : int(cvars::ps5_perf_overlay);
  return std::clamp(m, 0, 2);
}

void SetMode(int mode) {
  cvars::ps5_perf_overlay_game = std::clamp(mode, 0, 2);
  XELOGI("XPS360 gset: performance overlay {} (this session)",
         mode == 0 ? "off" : mode == 1 ? "FPS" : "full");
  Publish();
}

void Start(vk::VulkanDevice* device) {
  if (g_hud || !device) return;
  g_hud = new Hud(device);  // lives as long as the process
  XELOGI("XPS360 gset: performance overlay {} (ps5_perf_overlay {}, game {})",
         Mode() == 0 ? "off" : Mode() == 1 ? "FPS" : "full",
         int(cvars::ps5_perf_overlay), int(cvars::ps5_perf_overlay_game));
  Publish();
}

}  // namespace xps360::xui::perfhud
