/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 pq: the picture-quality pack (see xps360_pq.h). Included by        *
 * vulkan_presenter.cc (PS5 only): the cvars, the live values, and the       *
 * presenter side - the upscaling choice (bilinear / FSR 1 EASU / NVIDIA    *
 * NIS, XPS360 nis: NVIDIA's NVScaler as a compute pass) and CAS at          *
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

// XPS360 nis: NVIDIA Image Scaling SDK v1.0.3 (MIT, ui/vulkan/nis/LICENSE.txt):
// NIS_Config.h for NVScalerUpdateConfig and the coef_scale / coef_usm tables,
// and the NVScaler compute shader built from nis/xps360_nis_main.glsl.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#include "xenia/ui/vulkan/nis/NIS_Config.h"
#pragma clang diagnostic pop
#include "xenia/ui/vulkan/nis/xps360_nis_spv.h"
#include "xenia/ui/vulkan/nis/xps360_nis_sharpen_spv.h"  // XPS360 nisfix
// XPS360 sgsr: Qualcomm Snapdragon Game Super Resolution 1 (BSD-3-Clause,
// ui/vulkan/sgsr/LICENSE.txt), a compute pass in the NIS slot.
#include "xenia/ui/vulkan/sgsr/xps360_sgsr_spv.h"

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
             "(never on the Guide / toasts): 0 = off, 1 = Intel CMAA 2 (FXAA "
             "before v1.5), 2 = SMAA, 3 = SMAA Ultra.",
             "XPS360");
DEFINE_int32(ps5_aa_game, -1,
             "XPS360 pq: this game's anti-aliasing (for a game's toml): -1 = as "
             "all games (ps5_aa), 0 = off, 1 = Intel CMAA 2, 2 = SMAA, 3 = SMAA "
             "Ultra.",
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
             "sharpening is CAS's alone, see ps5_fsr_rcas), 2 = NVIDIA Image "
             "Scaling (NIS; its sharpness is the CAS strength, no CAS on top), "
             "3 = Snapdragon Game Super Resolution (SGSR 1: edges only, plain "
             "bilinear elsewhere; its edge sharpness follows the Sharpening "
             "strength).",
             "XPS360");
// XPS360 nisfix ("a lot of pixels in the background after NIS"): NVScaler
// sharpens with taps of the GAME's pixels, so on a 720p game every texel it
// sharpened became a 3x3 speck on a 4K TV - the old CAS-at-720p bug. Now
// NVScaler only scales (sharpness 0), straight to the TV's size, and
// NVIDIA's own sharpen-only pass (NVSharpen) sharpens at the TV's size at
// the Sharpening strength. Both false = the first NIS builds (A/B tests).
DEFINE_bool(ps5_nis_direct, true,
            "XPS360 nisfix: NVIDIA NIS scales straight to the TV's size "
            "(false = up to 2x, then a bilinear stretch; for A/B tests).",
            "XPS360");
DEFINE_bool(ps5_nis_tv_sharpen, true,
            "XPS360 nisfix: NVIDIA NIS sharpens at the TV's size (NVSharpen "
            "after a scale-only NVScaler); false = NVScaler sharpens the "
            "game's pixels as it scales (the first NIS builds; A/B tests).",
            "XPS360");
// XPS360 shimmer ("background pixels flicker a little"): NVSharpen at the
// TV's size sharpens far harder than CAS at the same slider value (DOA5
// forest, 720p -> 4K, the same frame: Sharpening 50 % = 2.04x the 4K-pixel
// contrast of plain scaling, CAS 50 % = 1.19x, FSR 1 RCAS 50 % = 1.86x), and
// that contrast is the game's 720p aliasing made brighter: the pixels that
// change frame to frame went 1.6 % (NIS, no sharpening) -> 2.6 % (50 %)
// -> 5.8 % (100 %). The slider now drives NVSharpen at this fraction:
// Sharpening 50 % = NVIDIA's 0.25 (1.57x, like FSR 1 + RCAS), 100 % =
// NVIDIA's 0.5 (the old 50 %). 1.0 = the old mapping (A/B tests).
DEFINE_double(ps5_nis_sharpen_scale, 0.5,
              "XPS360 shimmer: NVIDIA NIS sharpness = the Sharpening strength "
              "x this (0.5: 50 % -> NVIDIA's 0.25; 1.0 = the first NIS "
              "builds, sharper but more shimmer on a 720p game).",
              "XPS360");
// XPS360 sgsr2 (user: "make sure it has no pixels like 720p FSR / NIS"):
// SGSR decides edge / no edge once per GAME pixel; at 720p -> 4K (3.3x) that
// block showed as steps along curved edges (Halo 3 logo, 4K crops). SGSR is
// made for up to 2x, so it scales at most this much in one step, then a
// second step reaches the TV's size.
DEFINE_double(ps5_sgsr_max_scale, 2.0,
              "XPS360 sgsr2: Snapdragon GSR scales at most this much in one "
              "step (Qualcomm's range; 16 = straight to the TV, A/B tests).",
              "XPS360");
DEFINE_int32(ps5_sgsr_stage2, 0,
             "XPS360 sgsr2: the second step to the TV's size: 0 = smooth "
             "(bilinear), 1 = Snapdragon GSR again (no extra sharpening).",
             "XPS360");
DEFINE_bool(ps5_fsr_rcas, false,
            "XPS360 pqlive: FSR 1's own RCAS sharpening after the upscale while "
            "CAS is off and no overlay is up (the first pq builds did this; off "
            "= Sharpening Off really means no sharpening).",
            "XPS360");
DEFINE_int32(ps5_upscale_game, -1,
             "XPS360 pq: this game's upscaling (for a game's toml): -1 = as all "
             "games (ps5_upscale), 0 = standard, 1 = FSR 1, 2 = NVIDIA NIS, "
             "3 = Snapdragon GSR.",
             "XPS360");
// XPS360 dbnd / crt (v1.5, both off by default).
DEFINE_int32(ps5_deband, 0,
             "XPS360 dbnd: debanding on the game's picture (0 off, 1 on): smooth "
             "colour fades (skies, fog, glow) where the game shows stripes; "
             "edges and texture detail are kept.",
             "XPS360");
DEFINE_int32(ps5_deband_game, -1,
             "XPS360 dbnd: this game's debanding (-1 = as all games).", "XPS360");
DEFINE_int32(ps5_crt, 0,
             "XPS360 crt: CRT filter on the TV picture (0 off, 1 light, 2 "
             "strong): scanlines on the game's lines and darker corners. Not on "
             "the Guide.",
             "XPS360");
DEFINE_int32(ps5_crt_game, -1,
             "XPS360 crt: this game's CRT filter (-1 = as all games).", "XPS360");
DEFINE_bool(ps5_pq_test, false,
            "XPS360 pq test tool: /data/xps360/pq.cmd (live changes, shots, "
            "crops of the TV picture; the swapchain is made copyable), and "
            "'XPS360 pq present:' GPU time lines of the guest output paint.",
            "XPS360");

namespace xps360::pq {
namespace {
constexpr int kUnset = -1;
std::atomic<int> g_live_aniso{kUnset}, g_live_aa{kUnset}, g_live_cas{kUnset},
    g_live_strength{kUnset}, g_live_gamma_milli{kUnset}, g_live_upscale{kUnset},
    g_live_deband{kUnset}, g_live_crt{kUnset};  // XPS360 dbnd, crt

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
                    0, 3)  /* XPS360 smu: 3 = SMAA Ultra */;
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
                    0, 3);  // XPS360 nis: 2 = NVIDIA NIS; sgsr: 3 = Snapdragon GSR
}

// XPS360 dbnd / crt.
int Deband() {
  return std::clamp(Pick(g_live_deband.load(std::memory_order_relaxed),
                         cvars::ps5_deband_game, cvars::ps5_deband),
                    0, 1);
}
int Crt() {
  return std::clamp(Pick(g_live_crt.load(std::memory_order_relaxed),
                         cvars::ps5_crt_game, cvars::ps5_crt),
                    0, 2);
}
void SetDeband(int value) { g_live_deband.store(std::clamp(value, 0, 1)); }
void SetCrt(int value) { g_live_crt.store(std::clamp(value, 0, 2)); }

void SetAniso(int value) { g_live_aniso.store(value > 0 ? 16 : 0); }
void SetAa(int value) { g_live_aa.store(std::clamp(value, 0, 3)); }  // XPS360 smu
void SetCas(bool on) { g_live_cas.store(on ? 1 : 0); }
void SetCasStrength(int percent) {
  g_live_strength.store(std::clamp(percent, 0, 100));
}
void SetGamma(double gamma) {
  if (!(gamma > 0.0)) gamma = 1.0;
  g_live_gamma_milli.store(int(std::lround(std::clamp(gamma, 0.8, 1.4) * 1000.0)));
}
void SetUpscale(int value) { g_live_upscale.store(std::clamp(value, 0, 3)); }
void ResetLive() {
  g_live_aniso.store(kUnset);
  g_live_aa.store(kUnset);
  g_live_cas.store(kUnset);
  g_live_strength.store(kUnset);
  g_live_gamma_milli.store(kUnset);
  g_live_upscale.store(kUnset);
  g_live_deband.store(kUnset);  // XPS360 dbnd
  g_live_crt.store(kUnset);     // XPS360 crt
}

std::string Describe() {
  static const char* const kAa[4] = {"off", "CMAA2", "SMAA",
                                     "SMAA Ultra"};  // XPS360 cmaa2, smu
  static const char* const kUp[4] = {"standard scaling", "FSR 1",
                                     "NVIDIA NIS",  // XPS360 nis
                                     "Snapdragon GSR"};  // XPS360 sgsr
  char b[160];
  std::snprintf(b, sizeof(b), "AF %s, AA %s, CAS %s, gamma %.2f, %s",
                Aniso() ? "16x" : "game's", kAa[Aa()],
                Cas() ? (std::to_string(CasStrength()) + " %").c_str() : "off",
                Gamma(), kUp[Upscale()]);
  if (Deband()) std::strncat(b, ", deband", sizeof(b) - std::strlen(b) - 1);  // XPS360 dbnd
  if (Crt()) {  // XPS360 crt
    std::strncat(b, Crt() == 2 ? ", CRT strong" : ", CRT light",
                 sizeof(b) - std::strlen(b) - 1);
  }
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
      else if (k == "deband") SetDeband(int(v));  // XPS360 dbnd
      else if (k == "crt") SetCrt(int(v));        // XPS360 crt
      else if (k == "rcas") cvars::ps5_fsr_rcas = v != 0;  // XPS360 pqlive
      else if (k == "nis_direct") cvars::ps5_nis_direct = v != 0;  // XPS360 nisfix
      else if (k == "nis_tv_sharpen") cvars::ps5_nis_tv_sharpen = v != 0;
      else if (k == "nis_sharpen_scale") cvars::ps5_nis_sharpen_scale = v;  // XPS360 shimmer
      else if (k == "sgsr_max") cvars::ps5_sgsr_max_scale = v;  // XPS360 sgsr2
      else if (k == "sgsr_stage2") cvars::ps5_sgsr_stage2 = int(v);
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

// ---- XPS360 nis: NVIDIA Image Scaling (NVScaler), a compute pass ----
// The presenter's effects are fragment passes; NIS is NVIDIA's compute shader
// (tiles in shared memory), kept as NVIDIA wrote it. The flow puts it first
// (kXps360Nis: the game's frame -> intermediate image 0 at the TV's size,
// XPS360 nisfix; ps5_nis_direct = false: up to 2x), then Edge's bilinear
// pass to the TV (1:1 when NIS made the TV's size). The presenter
// calls NisRecord in place of that effect's render pass. Made on the first
// paint with ps5_upscale = 2; if anything fails, PaintConfig falls back to the
// standard path (logged once).
struct Nis {
  bool tried = false, ok = false;
  VkSampler sampler = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  // A ring of sets, one per paint: a set is rewritten only after the paint
  // that used it is done on the GPU.
  static constexpr uint32_t kRing = 8;
  VkDescriptorSet sets[kRing] = {};
  uint64_t set_sub[kRing] = {};
  // coef_scale / coef_usm (NIS_Config.h): 2x64 RGBA32F each, made once.
  VkImage coef[2] = {};
  VkDeviceMemory coef_memory[2] = {};
  VkImageView coef_view[2] = {};
  VkBuffer staging = VK_NULL_HANDLE;
  VkDeviceMemory staging_memory = VK_NULL_HANDLE;
  bool uploaded = false;
  uint64_t staging_sub = 0;
  float sharpness = 0.0f;  // 0..1, set by PaintConfig
  // XPS360 nisfix: NVSharpen at the TV's size after a scale-only NVScaler
  // (into |tmp|, the TV's size), with its own ring of sets.
  bool tv_sharpen = false;  // set by PaintConfig
  VkPipeline sharpen_pipeline = VK_NULL_HANDLE;
  VkDescriptorSet sharpen_sets[kRing] = {};
  VkImage tmp = VK_NULL_HANDLE;
  VkDeviceMemory tmp_memory = VK_NULL_HANDLE;
  VkImageView tmp_view = VK_NULL_HANDLE;
  uint32_t tmp_w = 0, tmp_h = 0;
  uint64_t tmp_sub = 0;
  // XPS360 sgsr: Snapdragon GSR 1 in this slot (the same layout and sets:
  // bindings 0-2, its own 32 bytes of push constants), straight to the
  // TV's size; no NVSharpen after it. Set by PaintConfig.
  VkPipeline sgsr_pipeline = VK_NULL_HANDLE;
  bool sgsr = false;
  float sgsr_edge_sharpness = 1.0f;
  // XPS360 sgsr2: the middle image (at most ps5_sgsr_max_scale x the game).
  VkImage mid = VK_NULL_HANDLE;
  VkDeviceMemory mid_memory = VK_NULL_HANDLE;
  VkImageView mid_view = VK_NULL_HANDLE;
  uint32_t mid_w = 0, mid_h = 0;
  uint64_t mid_sub = 0;
};
Nis g_nis;

void NisRelease(const VulkanDevice* device) {
  Nis& n = g_nis;
  if (!device) return;
  const auto& dfn = device->functions();
  const VkDevice d = device->device();
  util::DestroyAndNullHandle(dfn.vkDestroyPipeline, d, n.pipeline);
  util::DestroyAndNullHandle(dfn.vkDestroyPipeline, d, n.sharpen_pipeline);
  util::DestroyAndNullHandle(dfn.vkDestroyPipeline, d, n.sgsr_pipeline);  // XPS360 sgsr
  util::DestroyAndNullHandle(dfn.vkDestroyImageView, d, n.mid_view);  // XPS360 sgsr2
  util::DestroyAndNullHandle(dfn.vkDestroyImage, d, n.mid);
  util::DestroyAndNullHandle(dfn.vkFreeMemory, d, n.mid_memory);
  n.mid_w = n.mid_h = 0;
  util::DestroyAndNullHandle(dfn.vkDestroyImageView, d, n.tmp_view);
  util::DestroyAndNullHandle(dfn.vkDestroyImage, d, n.tmp);
  util::DestroyAndNullHandle(dfn.vkFreeMemory, d, n.tmp_memory);
  n.tmp_w = n.tmp_h = 0;
  util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, d, n.layout);
  util::DestroyAndNullHandle(dfn.vkDestroyDescriptorPool, d, n.pool);
  util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout, d,
                             n.set_layout);
  util::DestroyAndNullHandle(dfn.vkDestroySampler, d, n.sampler);
  for (int i = 0; i < 2; ++i) {
    util::DestroyAndNullHandle(dfn.vkDestroyImageView, d, n.coef_view[i]);
    util::DestroyAndNullHandle(dfn.vkDestroyImage, d, n.coef[i]);
    util::DestroyAndNullHandle(dfn.vkFreeMemory, d, n.coef_memory[i]);
  }
  util::DestroyAndNullHandle(dfn.vkDestroyBuffer, d, n.staging);
  util::DestroyAndNullHandle(dfn.vkFreeMemory, d, n.staging_memory);
  for (VkDescriptorSet& s : n.sets) s = VK_NULL_HANDLE;
  for (VkDescriptorSet& s : n.sharpen_sets) s = VK_NULL_HANDLE;
  n.ok = false;
  n.uploaded = false;
}

bool NisCreate(const VulkanDevice* device) {
  Nis& n = g_nis;
  const auto& dfn = device->functions();
  const VkDevice d = device->device();

  VkSamplerCreateInfo si = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  si.magFilter = VK_FILTER_LINEAR;
  si.minFilter = VK_FILTER_LINEAR;
  si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  si.addressModeU = si.addressModeV = si.addressModeW =
      VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  si.maxLod = 0.0f;
  if (dfn.vkCreateSampler(d, &si, nullptr, &n.sampler) != VK_SUCCESS) {
    return false;
  }

  // The bindings of nis/xps360_nis_main.glsl.
  VkDescriptorSetLayoutBinding b[5] = {};
  const VkDescriptorType types[5] = {
      VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE};
  for (uint32_t i = 0; i < 5; ++i) {
    b[i].binding = i;
    b[i].descriptorType = types[i];
    b[i].descriptorCount = 1;
    b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo li = {
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  li.bindingCount = 5;
  li.pBindings = b;
  if (dfn.vkCreateDescriptorSetLayout(d, &li, nullptr, &n.set_layout) !=
      VK_SUCCESS) {
    return false;
  }
  VkPushConstantRange pc = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
  static_assert(sizeof(NISConfig) >= 128, "NISConfig: 32 values of 4 bytes");
  VkPipelineLayoutCreateInfo pli = {
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pli.setLayoutCount = 1;
  pli.pSetLayouts = &n.set_layout;
  pli.pushConstantRangeCount = 1;
  pli.pPushConstantRanges = &pc;
  if (dfn.vkCreatePipelineLayout(d, &pli, nullptr, &n.layout) != VK_SUCCESS) {
    return false;
  }

  // NVScaler, and NVSharpen (XPS360 nisfix), the same layout.
  auto make = [&](const uint32_t* code, size_t size, VkPipeline& out) {
    VkShaderModuleCreateInfo mi = {
        VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = size;
    mi.pCode = code;
    VkShaderModule module = VK_NULL_HANDLE;
    if (dfn.vkCreateShaderModule(d, &mi, nullptr, &module) != VK_SUCCESS) {
      return false;
    }
    VkComputePipelineCreateInfo ci = {
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.layout = n.layout;
    const VkResult pr =
        dfn.vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &ci, nullptr, &out);
    dfn.vkDestroyShaderModule(d, module, nullptr);
    return pr == VK_SUCCESS;
  };
  if (!make(kXps360NisSpv, sizeof(kXps360NisSpv), n.pipeline) ||
      !make(kXps360NisSharpenSpv, sizeof(kXps360NisSharpenSpv),
            n.sharpen_pipeline) ||
      !make(kXps360SgsrSpv, sizeof(kXps360SgsrSpv), n.sgsr_pipeline)) {  // XPS360 sgsr
    return false;
  }

  VkDescriptorPoolSize ps[3] = {
      {VK_DESCRIPTOR_TYPE_SAMPLER, 2 * Nis::kRing},
      {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 6 * Nis::kRing},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 * Nis::kRing}};
  VkDescriptorPoolCreateInfo dpi = {
      VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpi.maxSets = 2 * Nis::kRing;
  dpi.poolSizeCount = 3;
  dpi.pPoolSizes = ps;
  if (dfn.vkCreateDescriptorPool(d, &dpi, nullptr, &n.pool) != VK_SUCCESS) {
    return false;
  }
  VkDescriptorSetLayout layouts[Nis::kRing];
  for (VkDescriptorSetLayout& l : layouts) l = n.set_layout;
  VkDescriptorSetAllocateInfo ai = {
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  ai.descriptorPool = n.pool;
  ai.descriptorSetCount = Nis::kRing;
  ai.pSetLayouts = layouts;
  if (dfn.vkAllocateDescriptorSets(d, &ai, n.sets) != VK_SUCCESS ||
      dfn.vkAllocateDescriptorSets(d, &ai, n.sharpen_sets) != VK_SUCCESS) {
    return false;
  }

  // The coefficient textures: texel (x, phase) = coef[phase][x * 4 .. + 3],
  // as NIS_Scaler.h's LoadFilterBanksSh reads them (kFilterSize 8 -> 2 texels).
  static_assert(sizeof(coef_scale) == 64 * 8 * 4 &&
                    sizeof(coef_usm) == 64 * 8 * 4,
                "NIS coefficient tables: 64 phases x 8 floats");
  constexpr VkDeviceSize kTable = sizeof(coef_scale);
  if (!util::CreateDedicatedAllocationBuffer(
          device, kTable * 2, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
          util::MemoryPurpose::kUpload, n.staging, n.staging_memory)) {
    return false;
  }
  void* mapped = nullptr;
  if (dfn.vkMapMemory(d, n.staging_memory, 0, VK_WHOLE_SIZE, 0, &mapped) !=
      VK_SUCCESS) {
    return false;
  }
  std::memcpy(mapped, coef_scale, kTable);
  std::memcpy(static_cast<uint8_t*>(mapped) + kTable, coef_usm, kTable);
  VkMappedMemoryRange range = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
  range.memory = n.staging_memory;
  range.size = VK_WHOLE_SIZE;
  dfn.vkFlushMappedMemoryRanges(d, 1, &range);
  dfn.vkUnmapMemory(d, n.staging_memory);
  for (int i = 0; i < 2; ++i) {
    VkImageCreateInfo ii = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    ii.extent = {2, 64, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (!util::CreateDedicatedAllocationImage(device, ii,
                                              util::MemoryPurpose::kDeviceLocal,
                                              n.coef[i], n.coef_memory[i])) {
      return false;
    }
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = n.coef[i];
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (dfn.vkCreateImageView(d, &vi, nullptr, &n.coef_view[i]) !=
        VK_SUCCESS) {
      return false;
    }
  }
  return true;
}

// Before PaintConfig: makes NIS's objects the first time NIS is chosen.
void NisInit(const VulkanDevice* device) {
  Nis& n = g_nis;
  // XPS360 sgsr: Snapdragon GSR (3) uses this slot's objects too.
  if (n.tried || ::xps360::pq::Upscale() < 2) return;
  n.tried = true;
  n.ok = NisCreate(device);
  if (n.ok) {
    XELOGI("XPS360 nis: NVIDIA Image Scaling + Snapdragon GSR ready (compute)");
  } else {
    NisRelease(device);
    XELOGE("XPS360 nis: NVIDIA Image Scaling could not be set up - standard "
           "scaling instead");
  }
}

// Records NVScaler from |src_view| (SHADER_READ_ONLY_OPTIMAL, last read or
// written for fragment shaders) to |dst| (an intermediate image, any old
// contents), leaving |dst| in SHADER_READ_ONLY_OPTIMAL for the next fragment
// pass, as Edge's intermediate render pass does. |await| waits for a paint
// submission (for a descriptor set still in use: rare, the ring is 8 deep).
template <typename Await>
void NisRecord(const VulkanDevice* device, VkCommandBuffer cb,
               VkImageView src_view, uint32_t src_w, uint32_t src_h,
               VkImage dst, VkImageView dst_view, uint32_t dst_w,
               uint32_t dst_h, uint64_t sub, uint64_t completed,
               Await&& await) {
  Nis& n = g_nis;
  const auto& dfn = device->functions();
  const VkDevice d = device->device();

  if (n.staging && n.uploaded && completed >= n.staging_sub) {
    util::DestroyAndNullHandle(dfn.vkDestroyBuffer, d, n.staging);
    util::DestroyAndNullHandle(dfn.vkFreeMemory, d, n.staging_memory);
  }
  VkImageMemoryBarrier ib[3] = {};
  for (VkImageMemoryBarrier& x : ib) {
    x.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    x.srcQueueFamilyIndex = x.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    x.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  }
  if (!n.uploaded) {
    // The coefficient tables, once.
    for (int i = 0; i < 2; ++i) {
      ib[i].srcAccessMask = 0;
      ib[i].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      ib[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      ib[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      ib[i].image = n.coef[i];
    }
    dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 2, ib);
    for (int i = 0; i < 2; ++i) {
      VkBufferImageCopy region = {};
      region.bufferOffset = VkDeviceSize(i) * sizeof(coef_scale);
      region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      region.imageExtent = {2, 64, 1};
      dfn.vkCmdCopyBufferToImage(cb, n.staging, n.coef[i],
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                 &region);
      ib[i].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      ib[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      ib[i].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      ib[i].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
    dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                             nullptr, 0, nullptr, 2, ib);
    n.uploaded = true;
    n.staging_sub = sub;
  }

  // XPS360 nisfix: sharpening at the TV's size - NVScaler (scale only) into
  // |tmp|, then NVSharpen |tmp| -> |dst|. Else NVScaler alone into |dst|.
  const bool two = n.tv_sharpen && n.sharpness > 0.0f && !n.sgsr;  // XPS360 sgsr: one pass
  if (two && (n.tmp_w != dst_w || n.tmp_h != dst_h || !n.tmp)) {
    if (n.tmp && n.tmp_sub > completed) await(n.tmp_sub);
    util::DestroyAndNullHandle(dfn.vkDestroyImageView, d, n.tmp_view);
    util::DestroyAndNullHandle(dfn.vkDestroyImage, d, n.tmp);
    util::DestroyAndNullHandle(dfn.vkFreeMemory, d, n.tmp_memory);
    n.tmp_w = n.tmp_h = 0;
    VkImageCreateInfo ti = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ti.imageType = VK_IMAGE_TYPE_2D;
    ti.format = VulkanPresenter::kGuestOutputFormat;
    ti.extent = {dst_w, dst_h, 1};
    ti.mipLevels = 1;
    ti.arrayLayers = 1;
    ti.samples = VK_SAMPLE_COUNT_1_BIT;
    ti.tiling = VK_IMAGE_TILING_OPTIMAL;
    ti.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    ti.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ti.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (util::CreateDedicatedAllocationImage(device, ti,
                                             util::MemoryPurpose::kDeviceLocal,
                                             n.tmp, n.tmp_memory)) {
      VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
      vi.image = n.tmp;
      vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
      vi.format = ti.format;
      vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      if (dfn.vkCreateImageView(d, &vi, nullptr, &n.tmp_view) == VK_SUCCESS) {
        n.tmp_w = dst_w;
        n.tmp_h = dst_h;
      }
    }
    XELOGI("XPS360 nisfix: TV-size sharpen image {}x{} {}", dst_w, dst_h,
           n.tmp_w ? "made" : "FAILED - NVScaler sharpens instead");
  }
  const bool sharpen_tv = two && n.tmp_w;

  // The descriptor sets of this paint.
  const uint32_t slot = uint32_t(sub % Nis::kRing);
  if (n.set_sub[slot] > completed) await(n.set_sub[slot]);
  n.set_sub[slot] = sub;
  auto write_set = [&](VkDescriptorSet set, VkImageView in, VkImageView out) {
    VkDescriptorImageInfo ii[5] = {};
    ii[0].sampler = n.sampler;
    ii[1] = {VK_NULL_HANDLE, in, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    ii[2] = {VK_NULL_HANDLE, out, VK_IMAGE_LAYOUT_GENERAL};
    ii[3] = {VK_NULL_HANDLE, n.coef_view[0],
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    ii[4] = {VK_NULL_HANDLE, n.coef_view[1],
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w[5] = {};
    const VkDescriptorType types[5] = {
        VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE};
    for (uint32_t i = 0; i < 5; ++i) {
      w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      w[i].dstSet = set;
      w[i].dstBinding = i;
      w[i].descriptorCount = 1;
      w[i].descriptorType = types[i];
      w[i].pImageInfo = &ii[i];
    }
    dfn.vkUpdateDescriptorSets(d, 5, w, 0, nullptr);
  };
  write_set(n.sets[slot], src_view, sharpen_tv ? n.tmp_view : dst_view);
  if (sharpen_tv) write_set(n.sharpen_sets[slot], n.tmp_view, dst_view);

  // The game's frame: ready for fragment shaders (the refresher's barrier,
  // chained here) -> also for this compute read. The destination (and the
  // TV-size image): whatever read it last (the previous paint's bilinear /
  // sharpen pass) -> compute writes.
  ib[0] = ib[2];
  ib[0].srcAccessMask = 0;
  ib[0].dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  ib[0].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  ib[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
  ib[0].image = dst;
  ib[1] = ib[0];
  ib[1].image = n.tmp;
  VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  dfn.vkCmdPipelineBarrier(cb,
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                           nullptr, sharpen_tv ? 2 : 1, ib);

  if (n.sgsr) {
    // XPS360 sgsr: Snapdragon GSR 1, the game's frame -> the TV's size.
    // XPS360 sgsr2: in steps of at most ps5_sgsr_max_scale (see the cvar).
    const double max_scale = std::max(1.0, double(cvars::ps5_sgsr_max_scale));
    const uint32_t mw = std::min(dst_w, uint32_t(std::lround(src_w * max_scale)));
    const uint32_t mh = std::min(dst_h, uint32_t(std::lround(src_h * max_scale)));
    bool staged = mw < dst_w || mh < dst_h;
    if (staged && (n.mid_w != mw || n.mid_h != mh || !n.mid)) {
      if (n.mid && n.mid_sub > completed) await(n.mid_sub);
      util::DestroyAndNullHandle(dfn.vkDestroyImageView, d, n.mid_view);
      util::DestroyAndNullHandle(dfn.vkDestroyImage, d, n.mid);
      util::DestroyAndNullHandle(dfn.vkFreeMemory, d, n.mid_memory);
      n.mid_w = n.mid_h = 0;
      VkImageCreateInfo ti = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
      ti.imageType = VK_IMAGE_TYPE_2D;
      ti.format = VulkanPresenter::kGuestOutputFormat;
      ti.extent = {mw, mh, 1};
      ti.mipLevels = 1;
      ti.arrayLayers = 1;
      ti.samples = VK_SAMPLE_COUNT_1_BIT;
      ti.tiling = VK_IMAGE_TILING_OPTIMAL;
      ti.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
      ti.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      ti.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      if (util::CreateDedicatedAllocationImage(device, ti,
                                               util::MemoryPurpose::kDeviceLocal,
                                               n.mid, n.mid_memory)) {
        VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = n.mid;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = ti.format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (dfn.vkCreateImageView(d, &vi, nullptr, &n.mid_view) == VK_SUCCESS) {
          n.mid_w = mw;
          n.mid_h = mh;
        }
      }
      XELOGI("XPS360 sgsr2: middle image {}x{} {}", mw, mh,
             n.mid_w ? "made" : "FAILED - one step");
    }
    staged = staged && n.mid_w;
    struct Push {
      float viewport[4];
      float dst[2];
      float edge_sharpness;
      float edge_threshold;
    };
    static_assert(sizeof(Push) == 32, "SGSR push constants");
    auto run = [&](VkDescriptorSet set, uint32_t in_w, uint32_t in_h, uint32_t out_w,
                   uint32_t out_h, float sharpness, float threshold) {
      const Push push = {{1.0f / float(in_w), 1.0f / float(in_h), float(in_w), float(in_h)},
                         {float(out_w), float(out_h)},
                         sharpness,
                         threshold};
      dfn.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, n.sgsr_pipeline);
      dfn.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, n.layout, 0, 1,
                                  &set, 0, nullptr);
      dfn.vkCmdPushConstants(cb, n.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                             sizeof(push), &push);
      dfn.vkCmdDispatch(cb, (out_w + 7) / 8, (out_h + 7) / 8, 1);
    };
    if (!staged) {
      run(n.sets[slot], src_w, src_h, dst_w, dst_h, n.sgsr_edge_sharpness,
          8.0f / 255.0f);
    } else {
      // Game -> middle (SGSR), then middle -> TV: bilinear (an edge
      // threshold nothing reaches) or SGSR with no extra sharpening.
      write_set(n.sets[slot], src_view, n.mid_view);
      write_set(n.sharpen_sets[slot], n.mid_view, dst_view);
      VkImageMemoryBarrier mb2 = ib[2];
      mb2.srcAccessMask = 0;
      mb2.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      mb2.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      mb2.newLayout = VK_IMAGE_LAYOUT_GENERAL;
      mb2.image = n.mid;
      dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr,
                               0, nullptr, 1, &mb2);
      run(n.sets[slot], src_w, src_h, mw, mh, n.sgsr_edge_sharpness, 8.0f / 255.0f);
      mb2.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      mb2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      mb2.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
      mb2.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr,
                               0, nullptr, 1, &mb2);
      const bool sgsr_again = cvars::ps5_sgsr_stage2 == 1;
      run(n.sharpen_sets[slot], mw, mh, dst_w, dst_h, 1.0f,
          sgsr_again ? 8.0f / 255.0f : 1.0e9f);
      n.mid_sub = sub;
    }
  } else {
  // With the TV-size sharpen, NVScaler only scales.
  const float scaler_sharpness = sharpen_tv ? 0.0f : n.sharpness;
  NISConfig config = {};
  NVScalerUpdateConfig(config, scaler_sharpness, 0, 0, src_w, src_h, src_w,
                       src_h, 0, 0, dst_w, dst_h, dst_w, dst_h,
                       NISHDRMode::None);
  if (scaler_sharpness <= 0.0f) {
    // Sharpening Off / 0 %: NVIDIA's 0 still leaves a small sharpen term
    // (strength max 0.025); zero it so NIS is the pure scaler.
    config.kSharpStrengthMin = 0.0f;
    config.kSharpStrengthScale = 0.0f;
  }
  dfn.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, n.pipeline);
  dfn.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, n.layout, 0,
                              1, &n.sets[slot], 0, nullptr);
  dfn.vkCmdPushConstants(cb, n.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 128,
                         &config);
  // NIS_BLOCK_WIDTH x NIS_BLOCK_HEIGHT output pixels a group (the shader's).
  dfn.vkCmdDispatch(cb, (dst_w + 31) / 32, (dst_h + 23) / 24, 1);

  if (sharpen_tv) {
    // NVScaler's writes -> NVSharpen's reads of the TV-size image.
    ib[1].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    ib[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    ib[1].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    ib[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                             nullptr, 0, nullptr, 1, &ib[1]);
    NISConfig sharpen = {};
    NVSharpenUpdateConfig(sharpen, n.sharpness, 0, 0, dst_w, dst_h, dst_w,
                          dst_h, 0, 0, NISHDRMode::None);
    dfn.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                          n.sharpen_pipeline);
    dfn.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, n.layout,
                                0, 1, &n.sharpen_sets[slot], 0, nullptr);
    dfn.vkCmdPushConstants(cb, n.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 128,
                           &sharpen);
    // NVSharpen: 32x32 output pixels a group.
    dfn.vkCmdDispatch(cb, (dst_w + 31) / 32, (dst_h + 31) / 32, 1);
    n.tmp_sub = sub;
  }
  }  // XPS360 sgsr: else (NVIDIA NIS)

  ib[0].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  ib[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  ib[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
  ib[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0,
                           nullptr, 0, nullptr, 1, ib);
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
  // XPS360 nis: NVScaler only scales up (never down along an axis); with no
  // real upscale (1:1) or if NIS could not be set up, the standard path below.
  // XPS360 sgsr: Snapdragon GSR (3) takes the same compute slot.
  const bool nis = (up == 2 || up == 3) && upscaling && fb_w <= out_w &&
                   fb_h <= out_h && g_nis.ok;
  const bool sgsr = nis && up == 3;
  const bool overlay = overlay_drawn.load(std::memory_order_relaxed);
  const bool tv_cas = ::xps360::pq::Cas() && !overlay;
  const float sharpness = float(::xps360::pq::CasStrength()) / 100.0f;
  bool rcas = false;
  if (nis) {
    // NIS sharpens as it scales, at the Sharpening strength: the one
    // sharpener (no CAS / RCAS on top). Sharpening Off, or an overlay on the
    // frame (Guide UI unsharpened; the game-size pass sharpens then, as with
    // FSR): NVIDIA's 0 % = no sharpening.
    config.SetEffect(Effect::kXps360Nis);
    // XPS360 shimmer: the slider at ps5_nis_sharpen_scale (see the cvar).
    const double nis_scale =
        std::clamp(double(cvars::ps5_nis_sharpen_scale), 0.0, 1.0);
    g_nis.sharpness = tv_cas ? float(sharpness * nis_scale) : 0.0f;
    g_nis.tv_sharpen = cvars::ps5_nis_tv_sharpen;  // XPS360 nisfix
    // XPS360 sgsr: its edge sharpness 1.0 (no sharpening; the edges still
    // come out clean) .. 2.0 (Qualcomm's default) by the Sharpening strength.
    g_nis.sgsr = sgsr;
    g_nis.sgsr_edge_sharpness = tv_cas ? 1.0f + sharpness : 1.0f;
  } else if (fsr) {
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
                    (tv_cas ? strength << 3 : 0) | (nis ? 1 << 12 : 0) |
                    (up == 2 && !g_nis.ok ? 1 << 13 : 0) |
                    (nis && cvars::ps5_nis_direct ? 1 << 14 : 0) |  // XPS360 nisfix
                    (nis && cvars::ps5_nis_tv_sharpen ? 1 << 15 : 0) |
                    (sgsr ? 1 << 16 : 0);  // XPS360 sgsr
  if (state != logged) {
    logged = state;
    XELOGI("XPS360 pq: TV picture {}x{} -> {}x{}: {}{}", fb_w, fb_h, out_w,
           out_h,
           sgsr ? (tv_cas ? "Snapdragon GSR (edge sharpness" : "Snapdragon GSR (edge sharpness 1.00")
           : nis ? (tv_cas ? "NVIDIA NIS (sharpness" : "NVIDIA NIS (no sharpening)")
           : fsr ? (rcas ? "FSR 1 EASU + RCAS" : "FSR 1 EASU (no RCAS)")
                 : (tv_cas ? "CAS at the TV's size" : "bilinear"),
           sgsr ? fmt::format("{}), straight to the TV's size",
                              tv_cas ? fmt::format(" {:.2f} = {} %",
                                                   g_nis.sgsr_edge_sharpness, strength)
                                     : std::string())
           : nis ? (tv_cas ? fmt::format(" {} % = NVIDIA {:.2f})", strength,
                                       g_nis.sharpness)
                         : std::string()) +
                     // XPS360 nisfix: one pass to the TV, or 2x + bilinear
                     (cvars::ps5_nis_direct ? ", straight to the TV's size"
                                            : ", 2x then bilinear") +
                     (tv_cas ? (cvars::ps5_nis_tv_sharpen
                                    ? ", sharpened at the TV's size (NVSharpen)"
                                    : ", sharpened by NVScaler on the game's pixels")
                             : "")
           : tv_cas ? fmt::format(" ({} %)", strength)
                    : std::string());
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
        "CAS resample+dither", "EASU", "RCAS", "RCAS+dither",
        "NIS / SGSR compute"};  // XPS360 nis, sgsr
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
