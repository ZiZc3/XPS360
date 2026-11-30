/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 pq: the picture-quality pack (see xps360_pq.h). Included by        *
 * vulkan_presenter.cc (PS5 only): the cvars, the live values, and the       *
 * presenter side - the upscaling choice (bilinear / FSR 1 EASU) and CAS at *
 * the TV's size (Edge's CAS, or FSR's RCAS), the Guide's paused-frame hook, *
 * and the test tool's                                                        *
 * parts (GPU time of the guest output paint, crops of the TV picture).      *
 ******************************************************************************
 */

#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "third_party/stb/stb_image_write.h"
#include "xenia/ui/vulkan/xps360_pq.h"

DEFINE_int32(ps5_aniso, 16,
             "XPS360 pq: anisotropic filtering forced on the game's textures: "
             "16 = 16x, 0 = the game's own. Only for textures the game filters "
             "trilinear (point-sampled and point-mip ones are never touched; "
             "see ps5_aniso_point_mip).",
             "XPS360");
DEFINE_int32(ps5_aniso_game, -1,
             "XPS360 pq: this game's anisotropic filtering (for a game's toml): "
             "-1 = as all games (ps5_aniso), 0 = the game's own, 16 = 16x.",
             "XPS360");
DEFINE_int32(ps5_aa, 2,
             "XPS360 pq: anti-aliasing on the game's picture at its own size "
             "(never on the Guide / toasts): 0 = off, 1 = FXAA, 2 = SMAA.",
             "XPS360");
DEFINE_int32(ps5_aa_game, -1,
             "XPS360 pq: this game's anti-aliasing (for a game's toml): -1 = as "
             "all games (ps5_aa), 0 = off, 1 = FXAA, 2 = SMAA.",
             "XPS360");
DEFINE_bool(ps5_cas, true,
            "XPS360 pq: AMD FidelityFX CAS sharpening of the game's picture at "
            "the TV's size (with FSR 1: its RCAS at the CAS strength).",
            "XPS360");
DEFINE_int32(ps5_cas_game, -1,
             "XPS360 pq: this game's CAS (for a game's toml): -1 = as all games "
             "(ps5_cas), 0 = off, 1 = on.",
             "XPS360");
DEFINE_int32(ps5_cas_strength, 50,
             "XPS360 pq: CAS strength, 0..100 %.", "XPS360");
DEFINE_int32(ps5_cas_strength_game, -1,
             "XPS360 pq: this game's CAS strength (for a game's toml): -1 = as "
             "all games (ps5_cas_strength), else 0..100 %.",
             "XPS360");
DEFINE_double(ps5_gamma, 1.0,
              "XPS360 pq: brightness of the game's picture as a gamma, "
              "0.80..1.40: 1.00 = as the game draws it, above = brighter "
              "(on top of the game's own gamma ramp; never on the Guide).",
              "XPS360");
DEFINE_double(ps5_gamma_game, 0.0,
              "XPS360 pq: this game's brightness (for a game's toml): 0 = as "
              "all games (ps5_gamma), else 0.80..1.40.",
              "XPS360");
DEFINE_int32(ps5_upscale, 0,
             "XPS360 pq: how the game's picture is scaled to the TV: 0 = "
             "standard (bilinear), 1 = AMD FidelityFX Super Resolution 1 (EASU; "
             "sharpening is CAS's alone, see ps5_fsr_rcas).",
             "XPS360");
DEFINE_bool(ps5_fsr_rcas, false,
            "XPS360 pqlive: FSR 1's own RCAS sharpening after the upscale while "
            "CAS is off and no overlay is up (the first pq builds did this; off "
            "= Sharpening Off really means no sharpening).",
            "XPS360");
DEFINE_int32(ps5_upscale_game, -1,
             "XPS360 pq: this game's upscaling (for a game's toml): -1 = as all "
             "games (ps5_upscale), 0 = standard, 1 = FSR 1.",
             "XPS360");
DEFINE_bool(ps5_pq_test, false,
            "XPS360 pq test tool: /data/xps360/pq.cmd (live changes, shots, "
            "crops of the TV picture; the swapchain is made copyable), and "
            "'XPS360 pq present:' GPU time lines of the guest output paint.",
            "XPS360");

namespace xps360::pq {
namespace {
constexpr int kUnset = -1;
std::atomic<int> g_live_aniso{kUnset}, g_live_aa{kUnset}, g_live_cas{kUnset},
    g_live_strength{kUnset}, g_live_gamma_milli{kUnset}, g_live_upscale{kUnset};

int Pick(int live, int game, int all) {
  if (live != kUnset) return live;
  if (game >= 0) return game;
  return all;
}
}  // namespace

int Aniso() {
  return Pick(g_live_aniso.load(std::memory_order_relaxed),
              cvars::ps5_aniso_game, cvars::ps5_aniso) > 0
             ? 16
             : 0;
}
int Aa() {
  return std::clamp(Pick(g_live_aa.load(std::memory_order_relaxed),
                         cvars::ps5_aa_game, cvars::ps5_aa),
                    0, 2);
}
bool Cas() {
  return Pick(g_live_cas.load(std::memory_order_relaxed), cvars::ps5_cas_game,
              cvars::ps5_cas ? 1 : 0) > 0;
}
int CasStrength() {
  return std::clamp(Pick(g_live_strength.load(std::memory_order_relaxed),
                         cvars::ps5_cas_strength_game, cvars::ps5_cas_strength),
                    0, 100);
}
double Gamma() {
  const int live = g_live_gamma_milli.load(std::memory_order_relaxed);
  double g = live != kUnset ? live / 1000.0
             : cvars::ps5_gamma_game > 0.0 ? cvars::ps5_gamma_game
                                           : cvars::ps5_gamma;
  if (!(g > 0.0)) g = 1.0;  // NaN too
  return std::clamp(g, 0.8, 1.4);
}
int Upscale() {
  return std::clamp(Pick(g_live_upscale.load(std::memory_order_relaxed),
                         cvars::ps5_upscale_game, cvars::ps5_upscale),
                    0, 1);
}

void SetAniso(int value) { g_live_aniso.store(value > 0 ? 16 : 0); }
void SetAa(int value) { g_live_aa.store(std::clamp(value, 0, 2)); }
void SetCas(bool on) { g_live_cas.store(on ? 1 : 0); }
void SetCasStrength(int percent) {
  g_live_strength.store(std::clamp(percent, 0, 100));
}
void SetGamma(double gamma) {
  if (!(gamma > 0.0)) gamma = 1.0;
  g_live_gamma_milli.store(int(std::lround(std::clamp(gamma, 0.8, 1.4) * 1000.0)));
}
void SetUpscale(int value) { g_live_upscale.store(std::clamp(value, 0, 1)); }
void ResetLive() {
  g_live_aniso.store(kUnset);
  g_live_aa.store(kUnset);
  g_live_cas.store(kUnset);
  g_live_strength.store(kUnset);
  g_live_gamma_milli.store(kUnset);
  g_live_upscale.store(kUnset);
}

std::string Describe() {
  static const char* const kAa[3] = {"off", "FXAA", "SMAA"};
  char b[160];
  std::snprintf(b, sizeof(b), "AF %s, AA %s, CAS %s, gamma %.2f, %s",
                Aniso() ? "16x" : "game's", kAa[Aa()],
                Cas() ? (std::to_string(CasStrength()) + " %").c_str() : "off",
                Gamma(), Upscale() ? "FSR 1" : "standard scaling");
  return b;
}

// XPS360 pqlive: the Guide's repaints while the game is paused.
namespace {
std::atomic<HeldRecorder> g_held_recorder{nullptr};
}  // namespace
void SetHeldRecorder(HeldRecorder recorder) { g_held_recorder.store(recorder); }
bool RecordHeld(void* command_buffer, void* frame_image, uint32_t w,
                uint32_t h) {
  const HeldRecorder r = g_held_recorder.load();
  return r && command_buffer && frame_image && r(command_buffer, frame_image, w, h);
}

// ------------------------------------------------------------ test tool
namespace {
struct CropRequest {
  std::string name;
  int x = 0, y = 0, w = 0, h = 0;
};
std::mutex g_crop_mutex;
std::vector<CropRequest> g_crop_requests;
}  // namespace

std::string TestTick() {
  if (!cvars::ps5_pq_test) return std::string();
  FILE* f = std::fopen("/data/xps360/pq.cmd", "r");
  if (!f) return std::string();
  std::string shot;
  char line[200];
  while (std::fgets(line, sizeof(line), f)) {
    char what[32] = {}, a[96] = {};
    double v = 0;
    int x = 0, y = 0, w = 0, h = 0;
    if (std::sscanf(line, "set %31s %lf", what, &v) == 2) {
      const std::string k = what;
      if (k == "aniso") SetAniso(int(v));
      else if (k == "aa") SetAa(int(v));
      else if (k == "cas") SetCas(v != 0);
      else if (k == "cas_strength") SetCasStrength(int(v));
      else if (k == "gamma") SetGamma(v);
      else if (k == "upscale") SetUpscale(int(v));
      else if (k == "rcas") cvars::ps5_fsr_rcas = v != 0;  // XPS360 pqlive
      XELOGI("XPS360 pq: test set {} {} -> {}", k, v, Describe());
    } else if (std::strncmp(line, "reset", 5) == 0) {
      ResetLive();
      XELOGI("XPS360 pq: test reset -> {}", Describe());
    } else if (std::sscanf(line, "shot %95s", a) == 1) {
      shot = a;
    } else if (std::sscanf(line, "crop %95s %d %d %d %d", a, &x, &y, &w, &h) ==
               5) {
      std::lock_guard<std::mutex> lock(g_crop_mutex);
      g_crop_requests.push_back({a, x, y, w, h});
    }
  }
  std::fclose(f);
  std::remove("/data/xps360/pq.cmd");
  return shot;
}

}  // namespace xps360::pq

namespace xe {
namespace ui {
namespace vulkan {
namespace xps360_pq {

// The guest output image the presenter paints next has the in-game overlay
// on it (set by the refresher, read by the paint; one frame of lag at most).
std::atomic<bool> overlay_drawn{false};
// The swapchain was made with TRANSFER_SRC (ps5_pq_test): crops possible.
bool swapchain_copyable = false;

VkImageUsageFlags SwapchainUsage(VkImageUsageFlags supported) {
  swapchain_copyable =
      cvars::ps5_pq_test && (supported & VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
  return swapchain_copyable ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0;
}

// The paint's config from the pq values: FSR 1 only when the frame really
// gets upscaled (else Edge would sharpen with CAS after the overlay);
// XPS360 pqlive: no RCAS (CAS is the one sharpener: Sharpening Off = none),
// unless ps5_fsr_rcas - then RCAS while CAS is off and no overlay is up.
// XPS360 dx: Sharpening is done here, at the TV's size - Edge's CAS (CAS up
// to 2x, then bilinear) or, with FSR 1, its RCAS at the strength. On the
// game's 720p frame before a 3x stretch every sharpened texel became a 3x3
// block (DOA4: "pixelated"). With an overlay on the frame the game-size pass
// sharpens instead (Guide UI unsharpened, its paused preview unchanged).
void PaintConfig(Presenter::GuestOutputPaintConfig& config, uint32_t fb_w,
                 uint32_t fb_h, uint32_t out_w, uint32_t out_h) {
  using Effect = Presenter::GuestOutputPaintConfig::Effect;
  static int logged = -1;
  const int up = ::xps360::pq::Upscale();
  const bool upscaling = fb_w < out_w || fb_h < out_h;
  const bool fsr = up == 1 && upscaling;
  const bool overlay = overlay_drawn.load(std::memory_order_relaxed);
  const bool tv_cas = ::xps360::pq::Cas() && !overlay;
  const float sharpness = float(::xps360::pq::CasStrength()) / 100.0f;
  bool rcas = false;
  if (fsr) {
    config.SetEffect(Effect::kFsr);
    // RCAS: 0 stops = strongest, 2 = none to see (AMD); 50 % -> 1 stop.
    if (tv_cas) {
      rcas = true;
      config.SetFsrSharpnessReduction(2.0f * (1.0f - sharpness));
    } else if (cvars::ps5_fsr_rcas && !::xps360::pq::Cas() && !overlay) {
      rcas = true;  // Edge's default RCAS strength
    }
  } else {
    config.SetEffect(tv_cas ? Effect::kCas : Effect::kBilinear);
    config.SetCasAdditionalSharpness(sharpness);  // lerp(8, 5) as ffx_cas.h
  }
  config.SetXps360NoRcas(!rcas);
  const int strength = ::xps360::pq::CasStrength();
  const int state = (fsr ? 1 : 0) | (rcas ? 2 : 0) | (tv_cas ? 4 : 0) |
                    (tv_cas ? strength << 3 : 0);
  if (state != logged) {
    logged = state;
    XELOGI("XPS360 pq: TV picture {}x{} -> {}x{}: {}{}", fb_w, fb_h, out_w,
           out_h,
           fsr ? (rcas ? "FSR 1 EASU + RCAS" : "FSR 1 EASU (no RCAS)")
               : (tv_cas ? "CAS at the TV's size" : "bilinear"),
           tv_cas ? fmt::format(" ({} %)", strength) : std::string());
  }
}

// ---- GPU time of the guest output paint (ps5_pq_test) ----
struct Meter {
  bool init = false, failed = false;
  VkQueryPool pool = VK_NULL_HANDLE;
  double period = 1.0;
  static constexpr uint32_t kSlots = 8;
  uint64_t slot_sub[kSlots] = {};
  bool slot_used[kSlots] = {};
  double sum_ms = 0, max_ms = 0;
  uint32_t n = 0;
  std::string what;
};
Meter g_meter;

template <typename Flow>
std::string FlowText(const Flow& flow);
template <typename Flow>
void MeterBegin(const VulkanDevice* device, VkCommandBuffer cb, uint64_t sub,
                uint64_t completed, const Flow& flow) {
  if (!cvars::ps5_pq_test) return;
  Meter& m = g_meter;
  const auto& dfn = device->functions();
  if (!m.init && !m.failed) {
    m.period = device->properties().timestampPeriod;
    VkQueryPoolCreateInfo qi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = Meter::kSlots * 2;
    if (!m.period || dfn.vkCreateQueryPool(device->device(), &qi, nullptr,
                                           &m.pool) != VK_SUCCESS) {
      m.failed = true;
      return;
    }
    m.init = true;
  }
  if (!m.init) return;
  // Results of finished paints.
  for (uint32_t s = 0; s < Meter::kSlots; ++s) {
    if (!m.slot_used[s] || m.slot_sub[s] > completed) continue;
    uint64_t ts[2];
    if (dfn.vkGetQueryPoolResults(device->device(), m.pool, s * 2, 2,
                                  sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
      const double ms = ts[1] > ts[0] ? double(ts[1] - ts[0]) * m.period / 1e6 : 0;
      m.sum_ms += ms;
      m.max_ms = std::max(m.max_ms, ms);
      if (++m.n >= 300) {
        XELOGI("XPS360 pq present: guest output paint {:.3f} ms a frame (max "
               "{:.3f}) over {} paints: {}",
               m.sum_ms / m.n, m.max_ms, m.n, m.what);
        m.sum_ms = m.max_ms = 0;
        m.n = 0;
      }
    }
    m.slot_used[s] = false;
  }
  const uint32_t s = uint32_t(sub % Meter::kSlots);
  if (m.slot_used[s]) return;  // still in flight
  dfn.vkCmdResetQueryPool(cb, m.pool, s * 2, 2);
  dfn.vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, m.pool, s * 2);
  m.slot_sub[s] = sub;
  m.slot_used[s] = true;
  m.what = FlowText(flow);
}
void MeterEnd(const VulkanDevice* device, VkCommandBuffer cb, uint64_t sub) {
  Meter& m = g_meter;
  if (!cvars::ps5_pq_test || !m.init) return;
  const uint32_t s = uint32_t(sub % Meter::kSlots);
  if (!m.slot_used[s] || m.slot_sub[s] != sub) return;
  device->functions().vkCmdWriteTimestamp(
      cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, m.pool, s * 2 + 1);
}
// A template: the flow type is protected in Presenter (deduced, not named).
template <typename Flow>
std::string FlowText(const Flow& flow) {
  std::string t;
  for (size_t i = 0; i < flow.effect_count; ++i) {
    static const char* const kNames[] = {
        "bilinear", "bilinear+dither", "CAS", "CAS+dither", "CAS resample",
        "CAS resample+dither", "EASU", "RCAS", "RCAS+dither"};
    const size_t e = size_t(flow.effects[i]);
    t += (i ? " > " : "") +
         std::string(e < sizeof(kNames) / sizeof(kNames[0]) ? kNames[e] : "?") +
         " " + std::to_string(flow.effect_output_sizes[i].first) + "x" +
         std::to_string(flow.effect_output_sizes[i].second);
  }
  return t;
}

// ---- crops of the TV picture (ps5_pq_test) ----
struct Crop {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  void* mapped = nullptr;
  bool busy = false;
  uint64_t sub = 0;
  uint32_t w = 0, h = 0;
  VkFormat format = VK_FORMAT_UNDEFINED;
  std::string name;
};
Crop g_crop;
constexpr VkDeviceSize kCropBytes = 1280 * 720 * 4;

void CropRecord(const VulkanDevice* device, VkCommandBuffer cb, VkImage image,
                VkExtent2D extent, VkFormat format, uint64_t sub,
                uint64_t completed) {
  if (!cvars::ps5_pq_test) return;
  const auto& dfn = device->functions();
  Crop& c = g_crop;
  if (c.busy && completed >= c.sub) {
    // Done: convert to RGB and save off this thread.
    std::vector<uint8_t> rgb(size_t(c.w) * c.h * 3);
    const uint32_t* px = static_cast<const uint32_t*>(c.mapped);
    for (size_t i = 0; i < size_t(c.w) * c.h; ++i) {
      const uint32_t v = px[i];
      uint8_t r, g, b;
      switch (c.format) {
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_SRGB:
          b = v & 0xFF; g = (v >> 8) & 0xFF; r = (v >> 16) & 0xFF;
          break;
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
          r = uint8_t(((v & 0x3FF) * 255 + 511) / 1023);
          g = uint8_t((((v >> 10) & 0x3FF) * 255 + 511) / 1023);
          b = uint8_t((((v >> 20) & 0x3FF) * 255 + 511) / 1023);
          break;
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
          b = uint8_t(((v & 0x3FF) * 255 + 511) / 1023);
          g = uint8_t((((v >> 10) & 0x3FF) * 255 + 511) / 1023);
          r = uint8_t((((v >> 20) & 0x3FF) * 255 + 511) / 1023);
          break;
        default:
          r = v & 0xFF; g = (v >> 8) & 0xFF; b = (v >> 16) & 0xFF;
          break;
      }
      rgb[i * 3] = r;
      rgb[i * 3 + 1] = g;
      rgb[i * 3 + 2] = b;
    }
    std::thread([rgb = std::move(rgb), w = c.w, h = c.h, name = c.name,
                 fmt = int(c.format)] {
      mkdir("/data/xps360/pq", 0777);
      const std::string path = "/data/xps360/pq/" + name + ".png";
      const int ok = stbi_write_png(path.c_str(), int(w), int(h), 3, rgb.data(),
                                    int(w * 3));
      XELOGI("XPS360 pq: crop {} {}x{} (swapchain format {}) {}", path, w, h,
             fmt, ok ? "saved" : "FAILED");
    }).detach();
    c.busy = false;
  }
  if (c.busy || !swapchain_copyable) return;
  ::xps360::pq::CropRequest req;
  {
    std::lock_guard<std::mutex> lock(::xps360::pq::g_crop_mutex);
    if (::xps360::pq::g_crop_requests.empty()) return;
    req = ::xps360::pq::g_crop_requests.front();
    ::xps360::pq::g_crop_requests.erase(::xps360::pq::g_crop_requests.begin());
  }
  if (!c.buffer) {
    uint32_t type = 0;
    VkDeviceSize size = 0;
    if (!util::CreateDedicatedAllocationBuffer(
            device, kCropBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            util::MemoryPurpose::kReadback, c.buffer, c.memory, &type, &size) ||
        dfn.vkMapMemory(device->device(), c.memory, 0, VK_WHOLE_SIZE, 0,
                        &c.mapped) != VK_SUCCESS) {
      XELOGE("XPS360 pq: no crop buffer");
      return;
    }
  }
  const int x = std::clamp(req.x, 0, int(extent.width) - 1);
  const int y = std::clamp(req.y, 0, int(extent.height) - 1);
  c.w = uint32_t(std::clamp(req.w, 1, std::min(1280, int(extent.width) - x)));
  c.h = uint32_t(std::clamp(req.h, 1, std::min(720, int(extent.height) - y)));
  c.format = format;
  c.name = req.name;
  VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  b.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
  b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = image;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                           nullptr, 1, &b);
  VkBufferImageCopy region = {};
  region.bufferRowLength = c.w;
  region.bufferImageHeight = c.h;
  region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.imageOffset = {x, y, 0};
  region.imageExtent = {c.w, c.h, 1};
  dfn.vkCmdCopyImageToBuffer(cb, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             c.buffer, 1, &region);
  b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  b.dstAccessMask = 0;
  b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
  dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr,
                           0, nullptr, 1, &b);
  VkBufferMemoryBarrier hb = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  hb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  hb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  hb.srcQueueFamilyIndex = hb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  hb.buffer = c.buffer;
  hb.size = VK_WHOLE_SIZE;
  dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &hb, 0,
                           nullptr);
  c.busy = true;
  c.sub = sub;
}

}  // namespace xps360_pq
}  // namespace vulkan
}  // namespace ui
}  // namespace xe
