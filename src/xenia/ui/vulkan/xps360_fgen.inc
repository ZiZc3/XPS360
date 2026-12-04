/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 fgen: frame generation with MihawkGen (mihawkgen/, PS5_MihawkGen by *
 * Mihawk, GPL-3.0-or-later), ported from XPSemu (XOG ui/fg_xog.cc +           *
 * swapchain.c). Included by vulkan_presenter.cc (PS5 only).                  *
 *                                                                            *
 * A game that runs at a steady 30 fps on the ~60 Hz display gets one         *
 * generated frame between two real ones: when real frame N arrives, the     *
 * guest output thread paints MihawkGen's frame between N-1 and N first      *
 * (t = 0.5), then N itself. The swapchain is FIFO, so each shows for one    *
 * vblank: 60 pictures a second, the real frame one vblank later than        *
 * before. The generated paint is tagged guest frame 0 for the governor's    *
 * flip pacing (base/xps360_vclock.h FlipWaits: no wait for it).             *
 *                                                                            *
 * Rules (the user's): only a steady 30 (8 frames, 7 of 8 within a fifth of  *
 * the median, the median 1.7-2.3 display vblanks; 6 of 8 to go on); never   *
 * above 60 (one generated frame per real frame, only at ~2 vblanks a frame);*
 * a game at 60 (1 vblank) leaves it idle; a gap over 100 ms (load, pause)    *
 * starts over; idle while the in-game Guide / toast overlay is up (the      *
 * overlay is drawn into the real frames only, so it stays on top and is     *
 * never interpolated).                                                      *
 *                                                                            *
 * Network: the weights are compiled in (mihawkgen/network_fgw.h, 1.7 MB).   *
 * Cvars: ps5_frame_gen (false), ps5_frame_gen_game (-1 = as all games; for  *
 * a game's toml / the dashboard's Game Options), ps5_frame_gen_dump (0, a   *
 * test tool: N triples of real / generated / real frames as PPM in          *
 * /data/xps360/fg). Log: "XPS360 fgen:" status every 10 s while on.         *
 *                                                                            *
 * XPS360 lsfg (2026-11-30, v1.2, issue #4): two more methods behind the same *
 * pacing, copy and present (ps5_frame_gen_method; xps360_fgen_methods.h):   *
 * 1 = Lossless Scaling frame generation (the player's own Lossless.dll in   *
 * /data/xps360/lossless), 2 = AMD FSR 3 frame interpolation - both adapted  *
 * from PS5SX2 by Swordpdf. MihawkGen (0) stays parked behind                 *
 * ps5_frame_gen_allowed; 1 and 2 are not. The new real frame is copied into *
 * the generator's frame image and the generator runs on it (it keeps its own *
 * history); in the generated paint its frame (halfway between the last two)  *
 * is copied into `out` and drawn. Everything else above (30 fps only, the   *
 * Guide, the back-off, one generated frame per real one) is the same.       *
 ******************************************************************************
 */

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "xenia/ui/vulkan/mihawkgen/framegen.h"
#include "xenia/ui/vulkan/mihawkgen/network_fgw.h"
#include "xenia/ui/vulkan/xps360_fgen_vk.h"
#include "xenia/ui/vulkan/xps360_fgen_methods.h"  // XPS360 lsfg

// XPS360 fg2x: what the TV said about 120 Hz (app_ps5/vclock_ps5.cc): -2 =
// never asked - the driver asks only when the app's param.json declares
// high-frame-rate output.
extern "C" int xps360_tv_120hz_answer;

DEFINE_bool(ps5_frame_gen, false,
            "XPS360 fgen: frame generation (MihawkGen, GPL-3.0-or-later). A "
            "game at a steady 30 fps is shown at 60: one generated frame "
            "between two real ones. Idle at 60 fps, while uneven and while the "
            "Guide is up. Off by default.",
            "XPS360");
// XPS360 fgoff (user 2026-11-25: frame generation parked "until some other
// day"): the master switch. False = frame generation never runs, whatever
// ps5_frame_gen / ps5_frame_gen_game say, and its rows are hidden. The code
// stays in the tree, dormant.
DEFINE_bool(ps5_frame_gen_allowed, false,
            "XPS360 fgoff: frame generation may run at all (parked: false wins "
            "over ps5_frame_gen and ps5_frame_gen_game).",
            "XPS360");
DEFINE_int32(ps5_frame_gen_game, -1,
             "XPS360 fgen: this game's frame generation (for a game's toml): "
             "-1 = as all games (ps5_frame_gen), 0 = off, 1 = on with "
             "ps5_frame_gen_method, 2 = on with Lossless Scaling, 3 = on with "
             "AMD FSR 3 (XPS360 lsfg: 1 + the method).",
             "XPS360");
// XPS360 lsfg: which generator. 0 (the default) is MihawkGen, which is
// parked (ps5_frame_gen_allowed), so ps5_frame_gen = true alone still
// generates nothing; the dashboard writes 1 or 2 with it.
DEFINE_int32(ps5_frame_gen_method, 0,
             "XPS360 lsfg: the frame generation method: 0 = MihawkGen (parked: "
             "needs ps5_frame_gen_allowed), 1 = Lossless Scaling (your own "
             "Lossless.dll in /data/xps360/lossless), 2 = AMD FSR 3 frame "
             "interpolation.",
             "XPS360");
DEFINE_int32(ps5_frame_gen_dump, 0,
             "XPS360 fgen test tool: save N triples (real frame before, "
             "generated, real frame after) as PPM in /data/xps360/fg, one "
             "every 2 s while generating, once /data/xps360/fg.go exists. "
             "0 = off.",
             "XPS360");
DEFINE_bool(ps5_frame_gen_deghost, true,
            "XPS360 fgen (fix 2b): 16x16 tiles where MihawkGen only cross-faded "
            "two different real pixels (double HUD text / markers, Halo 4's "
            "swaying HUD) are shown from the next real frame, feathered. False "
            "= MihawkGen's there.",
            "XPS360");
DEFINE_int32(ps5_frame_gen_safe, 0,
             "XPS360 fgen (fgpol): a generated frame where too much of the "
             "picture matches neither real frame (smears, double images) is "
             "replaced by the previous real frame for 4 frames (an even 30 "
             "there instead of artefacts). 0 = always MihawkGen's, 1 = only "
             "bad failures (fast camera turns; over 2% of the picture), 2 = "
             "strict (also ghost halos round walking people; over 0.6%).",
             "XPS360");
// XPS360 fgfix: Lossless Scaling / FSR 3 through MihawkGen's resolve pass
// (scene cut, static pixels from the real frame, broken tiles replaced
// locally; never the whole frame).
DEFINE_bool(ps5_frame_gen_cleanup, true,
            "XPS360 fgfix: Lossless Scaling / AMD FSR 3 frames cleaned up: "
            "scene cuts, static pixels (HUD) and broken tiles from the real "
            "frame (false: the frame as the generator made it).",
            "XPS360");
// XPS360 lsfgperf: test knob - Lossless Scaling's optical flow size.
DEFINE_double(ps5_frame_gen_lsfg_flow, 0.0,
              "XPS360 lsfgperf: Lossless Scaling's optical flow at this share "
              "of the frame's size (0.25-1; 0 = automatic).",
              "XPS360");
// XPS360 lsfgq: Lossless Scaling's shader set.
DEFINE_bool(ps5_frame_gen_lsfg_quality, true,
            "XPS360 lsfgq: Lossless Scaling frame generation with its quality "
            "shader set (four channels: fewer broken edges; more GPU). False = "
            "the performance set.",
            "XPS360");
DEFINE_bool(ps5_frame_gen_keep_static, true,
            "XPS360 fgen (fix 2): pixels that did not change between the two "
            "real frames (the HUD, menus, text) are shown from the real frame, "
            "not MihawkGen's (no HUD ghosting). False = MihawkGen's everywhere.",
            "XPS360");

namespace xe {
namespace ui {
namespace vulkan {
// The resolve pass (xps360_fgen_resolve.comp, glslangValidator -V).
#include "xenia/ui/vulkan/xps360_fgen_resolve_spv.h"
}  // namespace vulkan
}  // namespace ui
}  // namespace xe

namespace xe {
namespace ui {
namespace vulkan {

bool Xps360FrameGenAllowed() { return cvars::ps5_frame_gen_allowed; }
// XPS360 lsfg: the method this game runs, -1 = off. MihawkGen only with
// ps5_frame_gen_allowed (XPS360 fgoff); Lossless Scaling and FSR 3 always.
int32_t Xps360FrameGenMethod() {
  const int32_t game = cvars::ps5_frame_gen_game;
  int32_t method;
  if (game >= 2) {
    method = game - 1;
  } else if (game == 0 || (game < 0 && !cvars::ps5_frame_gen)) {
    return -1;
  } else {
    method = cvars::ps5_frame_gen_method;
  }
  if (method == fgm::kMethodLossless || method == fgm::kMethodFsr3) {
    return method;
  }
  if (method == fgm::kMethodMihawkGen && cvars::ps5_frame_gen_allowed) {
    return method;
  }
  return -1;
}
bool Xps360FrameGenOn() { return Xps360FrameGenMethod() >= 0; }
// XPS360 gset: generated frames made this process (the performance overlay).
std::atomic<uint64_t> xps360_fg_generated_total{0};

struct VulkanPresenter::Xps360Fg {
  enum State : uint32_t {
    kWarming,
    kUneven,
    kIdle60,
    kOtherRate,
    kGuide,
    kGenerating,
    kFailed,
    kBackedOff,
    kStateCount
  };
  static constexpr const char* kStateNames[kStateCount] = {
      "warming up", "uneven", "60 fps (idle)", "not 30 fps", "Guide up",
      "generating", "failed", "backed off (off for the session)"};
  static constexpr uint32_t kHistory = 8;
  // Per slot: the cut counter (16 B) + one float per 16x16 tile (4K: 32400).
  static constexpr uint32_t kCountStride = 160 * 1024;
  static constexpr uint32_t kSlots = PaintContext::kSubmissionCount;

  // ---- Vulkan (paint thread)
  fg_context* ctx = nullptr;
  bool failed = false;
  bool vk_loaded = false;
  uint32_t w = 0, h = 0;
  // gen: MihawkGen's frame; out: what is shown (the resolve pass: scene cut
  // and static pixels from the real frame).
  std::shared_ptr<GuestOutputImage> hist[2], gen, out;
  VkSampler sampler = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
  VkPipeline resolve = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkDescriptorSet sets[kSlots] = {};
  VkBuffer count_buffer = VK_NULL_HANDLE;  // one uint a slot (256 B apart)
  VkDeviceMemory count_memory = VK_NULL_HANDLE;
  // fgpol: the frame verdicts read back (32 B counts + 16 B state a slot).
  VkBuffer rb_buffer = VK_NULL_HANDLE;
  VkDeviceMemory rb_memory = VK_NULL_HANDLE;
  uint32_t* rb_map = nullptr;
  bool rb_written[kSlots] = {};
  bool state_cleared = false;
  uint32_t fallbacks = 0, judged = 0;
  double bad_sum = 0.0, bad_max = 0.0, motion_sum = 0.0;
  // back-off (fix 3): 10 s windows that could not hold the cadence
  uint32_t bad_windows = 0;
  bool backed_off = false;
  uint64_t late_seen = 0;
  uint64_t hist_serial[2] = {};
  uint32_t newest = 0;  // hist[newest] holds the newest copied frame
  VkQueryPool queries = VK_NULL_HANDLE;
  bool query_written[kSlots] = {};
  double ns_per_tick = 0.0;
  PFN_vkGetQueryPoolResults get_query_results = nullptr;
  PFN_vkDestroyQueryPool destroy_query_pool = nullptr;

  // ---- pacing (guest output thread, under the paint mode lock)
  bool was_on = false;
  uint64_t serial = 0;  // new real frames since the start
  uint64_t last_tick = 0;
  uint64_t history[kHistory] = {};
  uint32_t count = 0;
  bool engaged = false;
  uint32_t state = kWarming;
  bool copy_pending = false;
  uint64_t pending_serial = 0;
  uint32_t hold = 1;  // XPS360 fg120b: the band in use (vblanks a picture)

  // ---- status, every 10 s
  uint64_t status_tick = 0;
  uint32_t real = 0, generated = 0, states[kStateCount] = {};
  // XPS360 fg2x: frames after a hitch (a late frame) generated through, quick
  // frames (well under the band after the one before) shown as they are, and
  // the Guide's repaints (no longer counted as real frames).
  uint32_t hitches = 0, quick = 0, guide_paints = 0;
  double gpu_sum = 0.0, gpu_max = 0.0;
  uint32_t gpu_n = 0;
  double rate = 0.0;

  // ---- dump (test tool)
  VkBuffer dump_buffer = VK_NULL_HANDLE;
  VkDeviceMemory dump_memory = VK_NULL_HANDLE;
  void* dump_map = nullptr;
  uint64_t dump_size = 0;
  uint64_t dump_submission = 0;  // nonzero: a copy waits for its submission
  uint64_t dump_last_tick = 0;
  int32_t dumps_done = 0;
  uint32_t dump_w = 0, dump_h = 0;
  bool first_logged = false;
  bool dump_armed = false;
  uint64_t dump_go_check = 0;

  // ---- XPS360 fgfix: the shown-sequence test tool (/data/xps360/fgseq.go:
  // the next kSeq pictures handed to the presenter, in submission order).
  static constexpr uint32_t kSeq = 10;
  VkBuffer seq_buffer = VK_NULL_HANDLE;
  VkDeviceMemory seq_memory = VK_NULL_HANDLE;
  void* seq_map = nullptr;
  uint64_t seq_size = 0;
  uint32_t seq_left = 0, seq_n = 0, seq_w = 0, seq_h = 0, seq_runs = 0;
  uint64_t seq_submission = 0, seq_go_check = 0;
  bool seq_rgba8[kSeq] = {}, seq_gen[kSeq] = {};
  uint64_t seq_tag[kSeq] = {}, seq_serial[kSeq] = {};

  // ---- XPS360 lsfg: the other methods (Lossless Scaling, FSR 3)
  int32_t method = -1;                   // the method in use (-1: off)
  std::unique_ptr<fgm::Generator> other;  // its generator (paint thread)
  bool method_failed[3] = {};            // could not start: off this session
  uint64_t fed_serial = 0;  // the last real frame given to `other`
  uint32_t fed_run = 0;     // frames given in a row since its reset
  // XPS360 fgfix: Xps360FgSetup makes only the resolve pass and its images
  // (no MihawkGen context) - for the other methods' cleanup.
  bool resolve_only = false;
  // XPS360 fgfix: the order on screen. The generated picture made from real
  // frames A and B must come after A and before B. The paint that gets B
  // first (fresh: a guest frame tag above the last one fed) feeds it and
  // shows the generated picture; the next paint shows B itself (its copy in
  // hist[newest], whatever newer frame the mailbox holds by then). With the
  // guest output thread painting, B arrives in the generated paint (as
  // before); with the UI thread painting (after the Guide, an overlay), B
  // often arrived only in the real paint after the generated one was already
  // made from the frame before - the picture went back half a frame after
  // the newer one was shown: the flicker.
  // What the next paints show, in order (one a paint): the generated
  // picture (`out`) or a real frame (hist[slot]). A new frame queues its
  // generated picture and itself behind a real frame not shown yet, so a
  // frame that arrives a paint early never skips the one before.
  uint64_t fed_tag = 0;
  uint32_t q_n = 0;
  bool q_gen[3] = {};
  uint32_t q_slot[3] = {};
  // Lossless Scaling's optical flow above 2560x1440 (PS5SX2 318): the full
  // size first, 75 % then 50 % once the game falls short of 30 with it
  // (kept in /data/xps360/cache/lsfg-flow.txt).
  float lsfg_flow = 1.0f;
  bool lsfg_flow_read = false;
  uint32_t lsfg_short = 0;
  // XPS360 lsfgq: the quality set could not be made: the performance set
  // for this session (not tried again every frame).
  bool lsfgq_failed = false;
  // XPS360 lsfgperf: the paint thread's time recording a method's frame
  // (copy in, the generator's passes, copy out), for the status line.
  double cpu_sum = 0.0, cpu_max = 0.0;
  uint32_t cpu_n = 0;

  void ResetPacing(uint32_t why) {
    count = 0;
    engaged = false;
    state = why;
    copy_pending = false;
  }
};

namespace {
void Xps360FgImageBarrier(const VulkanDevice::Functions& dfn,
                          VkCommandBuffer cb, VkImage image,
                          VkImageLayout from, VkImageLayout to,
                          VkPipelineStageFlags src_stage,
                          VkAccessFlags src_access,
                          VkPipelineStageFlags dst_stage,
                          VkAccessFlags dst_access) {
  VkImageMemoryBarrier b = {};
  b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  b.srcAccessMask = src_access;
  b.dstAccessMask = dst_access;
  b.oldLayout = from;
  b.newLayout = to;
  b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = image;
  b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  b.subresourceRange.levelCount = 1;
  b.subresourceRange.layerCount = 1;
  dfn.vkCmdPipelineBarrier(cb, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr,
                           1, &b);
}

// One PPM (8-bit RGB) from a 32-bit image's rows: A2B10G10R10 or RGBA8.
void Xps360FgWritePpm(const std::string& path, const uint32_t* px, uint32_t w,
                      uint32_t h, bool a2b10g10r10) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return;
  std::fprintf(f, "P6\n%u %u\n255\n", w, h);
  std::vector<uint8_t> row(size_t(w) * 3);
  for (uint32_t y = 0; y < h; ++y) {
    for (uint32_t x = 0; x < w; ++x) {
      const uint32_t v = px[size_t(y) * w + x];
      if (a2b10g10r10) {
        row[x * 3 + 0] = uint8_t(((v >> 0) & 1023) * 255 / 1023);
        row[x * 3 + 1] = uint8_t(((v >> 10) & 1023) * 255 / 1023);
        row[x * 3 + 2] = uint8_t(((v >> 20) & 1023) * 255 / 1023);
      } else {
        row[x * 3 + 0] = uint8_t(v);
        row[x * 3 + 1] = uint8_t(v >> 8);
        row[x * 3 + 2] = uint8_t(v >> 16);
      }
    }
    std::fwrite(row.data(), 1, row.size(), f);
  }
  std::fclose(f);
}
}  // namespace

void VulkanPresenter::Xps360FgDeleter::operator()(Xps360Fg* fg) const {
  delete fg;
}

void VulkanPresenter::Xps360FgRelease() {
  Xps360Fg* f = xps360_fg_.get();
  if (!f) return;
  const VulkanDevice::Functions& dfn = vulkan_device_->functions();
  const VkDevice device = vulkan_device_->device();
  // Nothing of ours may still be in use on the GPU.
  const uint64_t upcoming =
      paint_context_.completion_timeline.GetUpcomingSubmission();
  if (upcoming > 1) {
    paint_context_.completion_timeline.AwaitSubmissionAndUpdateCompleted(
        upcoming - 1);
  }
  if (f->ctx) {
    fg_context_destroy(f->ctx);
    f->ctx = nullptr;
  }
  f->other.reset();  // XPS360 lsfg
  f->fed_run = 0;
  f->fed_tag = 0;  // XPS360 fgfix
  f->q_n = 0;
  if (f->queries && f->destroy_query_pool) {
    f->destroy_query_pool(device, f->queries, nullptr);
  }
  f->queries = VK_NULL_HANDLE;
  for (bool& q : f->query_written) q = false;
  if (f->dump_buffer) {
    dfn.vkDestroyBuffer(device, f->dump_buffer, nullptr);
    f->dump_buffer = VK_NULL_HANDLE;
  }
  if (f->dump_memory) {
    dfn.vkFreeMemory(device, f->dump_memory, nullptr);
    f->dump_memory = VK_NULL_HANDLE;
  }
  f->dump_map = nullptr;
  f->dump_submission = 0;
  // XPS360 fgfix: the shown-sequence tool's buffer (a capture in progress is
  // dropped).
  if (f->seq_buffer) dfn.vkDestroyBuffer(device, f->seq_buffer, nullptr);
  if (f->seq_memory) dfn.vkFreeMemory(device, f->seq_memory, nullptr);
  f->seq_buffer = VK_NULL_HANDLE;
  f->seq_memory = VK_NULL_HANDLE;
  f->seq_map = nullptr;
  f->seq_size = 0;
  f->seq_left = f->seq_n = 0;
  f->seq_submission = 0;
  if (f->resolve) dfn.vkDestroyPipeline(device, f->resolve, nullptr);
  if (f->pipeline_layout) {
    dfn.vkDestroyPipelineLayout(device, f->pipeline_layout, nullptr);
  }
  if (f->pool) dfn.vkDestroyDescriptorPool(device, f->pool, nullptr);
  if (f->set_layout) {
    dfn.vkDestroyDescriptorSetLayout(device, f->set_layout, nullptr);
  }
  if (f->sampler) dfn.vkDestroySampler(device, f->sampler, nullptr);
  if (f->count_buffer) dfn.vkDestroyBuffer(device, f->count_buffer, nullptr);
  if (f->count_memory) dfn.vkFreeMemory(device, f->count_memory, nullptr);
  if (f->rb_buffer) dfn.vkDestroyBuffer(device, f->rb_buffer, nullptr);
  if (f->rb_memory) dfn.vkFreeMemory(device, f->rb_memory, nullptr);
  f->rb_buffer = VK_NULL_HANDLE;
  f->rb_memory = VK_NULL_HANDLE;
  f->rb_map = nullptr;
  for (bool& q : f->rb_written) q = false;
  f->state_cleared = false;
  f->resolve = VK_NULL_HANDLE;
  f->pipeline_layout = VK_NULL_HANDLE;
  f->pool = VK_NULL_HANDLE;
  f->set_layout = VK_NULL_HANDLE;
  f->sampler = VK_NULL_HANDLE;
  f->count_buffer = VK_NULL_HANDLE;
  f->count_memory = VK_NULL_HANDLE;
  for (VkDescriptorSet& s : f->sets) s = VK_NULL_HANDLE;
  f->hist[0].reset();
  f->hist[1].reset();
  f->gen.reset();
  f->out.reset();
  f->hist_serial[0] = f->hist_serial[1] = 0;
  f->w = f->h = 0;
}

bool VulkanPresenter::Xps360FgSetup(uint32_t width, uint32_t height) {
  Xps360Fg& f = *xps360_fg_;
  if (f.failed) return false;
  if (f.ctx && !f.resolve_only && f.w == width && f.h == height) return true;
  const auto t0 = std::chrono::steady_clock::now();
  Xps360FgRelease();
  const VulkanInstance* instance = vulkan_device_->vulkan_instance();
  const VulkanInstance::Functions& ifn = instance->functions();
  const VkDevice device = vulkan_device_->device();
  auto fail = [&](const char* what) {
    XELOGE("XPS360 fgen: frame generation could not start at {}x{}: {} - off "
           "for this session",
           width, height, what);
    Xps360FgRelease();
    f.failed = true;
    f.state = Xps360Fg::kFailed;
    return false;
  };
  if (!f.vk_loaded) {
    if (!Xps360FgenLoadVulkan(ifn.vkGetInstanceProcAddr, instance->instance(),
                              ifn.vkGetDeviceProcAddr, device)) {
      return fail("a Vulkan function MihawkGen needs is missing");
    }
    f.get_query_results = reinterpret_cast<PFN_vkGetQueryPoolResults>(
        ifn.vkGetDeviceProcAddr(device, "vkGetQueryPoolResults"));
    f.destroy_query_pool = reinterpret_cast<PFN_vkDestroyQueryPool>(
        ifn.vkGetDeviceProcAddr(device, "vkDestroyQueryPool"));
    f.vk_loaded = true;
  }
  f.hist[0] = GuestOutputImage::Create(vulkan_device_, width, height,
                                       kGuestOutputFormat,
                                       VK_IMAGE_USAGE_TRANSFER_DST_BIT);
  f.hist[1] = GuestOutputImage::Create(vulkan_device_, width, height,
                                       kGuestOutputFormat,
                                       VK_IMAGE_USAGE_TRANSFER_DST_BIT);
  // fgfix: TRANSFER_DST - the other methods' frame is copied in.
  f.gen = GuestOutputImage::Create(vulkan_device_, width, height,
                                   VK_FORMAT_R8G8B8A8_UNORM,
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT);
  f.out = GuestOutputImage::Create(vulkan_device_, width, height,
                                   VK_FORMAT_R8G8B8A8_UNORM,
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT);
  if (!f.hist[0] || !f.hist[1] || !f.gen || !f.out) return fail("no images");
  {
    // The resolve pass: layout, pipeline, sets, the cut counters.
    const VulkanDevice::Functions& dfn = vulkan_device_->functions();
    VkSamplerCreateInfo si = {};
    si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    si.magFilter = si.minFilter = VK_FILTER_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW =
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.maxLod = 0.0f;
    VkDescriptorSetLayoutBinding b[6] = {};
    for (uint32_t i = 0; i < 6; ++i) {
      b[i].binding = i;
      b[i].descriptorCount = 1;
      b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
      b[i].descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                            : i == 3 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                     : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    VkDescriptorSetLayoutCreateInfo li = {};
    li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    li.bindingCount = 6;
    li.pBindings = b;
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 48};
    VkDescriptorPoolSize ps[3] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 3 * Xps360Fg::kSlots},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, Xps360Fg::kSlots},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * Xps360Fg::kSlots}};
    VkDescriptorPoolCreateInfo pi = {};
    pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pi.maxSets = Xps360Fg::kSlots;
    pi.poolSizeCount = 3;
    pi.pPoolSizes = ps;
    if (dfn.vkCreateSampler(device, &si, nullptr, &f.sampler) != VK_SUCCESS ||
        dfn.vkCreateDescriptorSetLayout(device, &li, nullptr, &f.set_layout) !=
            VK_SUCCESS ||
        dfn.vkCreateDescriptorPool(device, &pi, nullptr, &f.pool) !=
            VK_SUCCESS) {
      return fail("the resolve pass's layout");
    }
    VkPipelineLayoutCreateInfo pli = {};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &f.set_layout;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pr;
    VkShaderModuleCreateInfo mi = {};
    mi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    mi.codeSize = sizeof(kXps360FgResolveSpv);
    mi.pCode = kXps360FgResolveSpv;
    VkShaderModule module = VK_NULL_HANDLE;
    if (dfn.vkCreatePipelineLayout(device, &pli, nullptr, &f.pipeline_layout) !=
            VK_SUCCESS ||
        dfn.vkCreateShaderModule(device, &mi, nullptr, &module) != VK_SUCCESS) {
      return fail("the resolve pass's shader");
    }
    VkComputePipelineCreateInfo ci = {};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.layout = f.pipeline_layout;
    const VkResult pr_result = dfn.vkCreateComputePipelines(
        device, VK_NULL_HANDLE, 1, &ci, nullptr, &f.resolve);
    dfn.vkDestroyShaderModule(device, module, nullptr);
    if (pr_result != VK_SUCCESS) return fail("the resolve pipeline");
    VkDescriptorSetLayout layouts[Xps360Fg::kSlots];
    for (VkDescriptorSetLayout& l : layouts) l = f.set_layout;
    VkDescriptorSetAllocateInfo ai = {};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = f.pool;
    ai.descriptorSetCount = Xps360Fg::kSlots;
    ai.pSetLayouts = layouts;
    if (dfn.vkAllocateDescriptorSets(device, &ai, f.sets) != VK_SUCCESS) {
      return fail("the resolve pass's sets");
    }
    if (!util::CreateDedicatedAllocationBuffer(
            vulkan_device_, Xps360Fg::kCountStride * Xps360Fg::kSlots + 256,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            util::MemoryPurpose::kDeviceLocal, f.count_buffer,
            f.count_memory)) {
      return fail("the cut counters");
    }
    void* rb = nullptr;
    if (util::CreateDedicatedAllocationBuffer(
            vulkan_device_, 64 * Xps360Fg::kSlots,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT, util::MemoryPurpose::kReadback,
            f.rb_buffer, f.rb_memory) &&
        dfn.vkMapMemory(device, f.rb_memory, 0, VK_WHOLE_SIZE, 0, &rb) ==
            VK_SUCCESS) {
      f.rb_map = static_cast<uint32_t*>(rb);
    }
  }
  if (f.resolve_only) {  // XPS360 fgfix: the resolve pass only
    f.w = width;
    f.h = height;
    f.hist_serial[0] = f.hist_serial[1] = 0;
    return true;
  }
  fg_create_info info = {};
  info.device = device;
  info.physical_device = vulkan_device_->physical_device();
  info.width = width;
  info.height = height;
  info.slots = Xps360Fg::kSlots;
  info.output_format = VK_FORMAT_R8G8B8A8_UNORM;
  char error[256] = "";
  if (fg_context_create(&info, &f.ctx, error, sizeof(error)) != VK_SUCCESS) {
    f.ctx = nullptr;
    XELOGE("XPS360 fgen: MihawkGen: {}", error);
    return fail("MihawkGen's context");
  }
  if (fg_context_load_network(f.ctx, kXps360FgNetwork, kXps360FgNetworkBytes,
                              error, sizeof(error)) != VK_SUCCESS ||
      !fg_method_available(f.ctx, FG_METHOD_NEURAL)) {
    XELOGE("XPS360 fgen: MihawkGen network: {}", error);
    return fail("MihawkGen's network");
  }
  // GPU time of each generated frame: two timestamps a slot.
  VkQueryPoolCreateInfo qi = {};
  qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
  qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qi.queryCount = Xps360Fg::kSlots * 2;
  const VulkanDevice::Functions& dfn = vulkan_device_->functions();
  if (!f.get_query_results || !f.destroy_query_pool ||
      dfn.vkCreateQueryPool(device, &qi, nullptr, &f.queries) != VK_SUCCESS) {
    f.queries = VK_NULL_HANDLE;
  }
  f.ns_per_tick = double(vulkan_device_->properties().timestampPeriod);
  f.w = width;
  f.h = height;
  f.hist_serial[0] = f.hist_serial[1] = 0;
  XELOGI("XPS360 fgen: MihawkGen (neural, {} passes) ready at {}x{} in {} ms "
         "(timestamps {})",
         fg_neural_pass_count(f.ctx), width, height,
         std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now() - t0)
             .count(),
         f.queries ? "on" : "off");
  return true;
}

// The guest output thread, once for each new real frame, before its paint.
// True: paint a generated frame first.
bool VulkanPresenter::Xps360FgBeforePaint() {
  const int32_t method = Xps360FrameGenMethod();  // XPS360 lsfg
  const bool on = method >= 0;
  if (!on && !xps360_fg_) return false;
  if (!xps360_fg_) {
    xps360_fg_.reset(new Xps360Fg());
  }
  Xps360Fg& f = *xps360_fg_;
  const uint64_t now = xps360_vclock::Ticks();
  const uint64_t freq = xps360_vclock::TickFrequency();
  if (on != f.was_on || (on && method != f.method)) {
    f.was_on = on;
    XELOGI("XPS360 fgen: frame generation {}{} (ps5_frame_gen {}, "
           "ps5_frame_gen_game {}, ps5_frame_gen_method {}, "
           "ps5_frame_gen_allowed {})",
           on ? "on: " : "off", on ? fgm::MethodName(method) : "",
           cvars::ps5_frame_gen, cvars::ps5_frame_gen_game,
           cvars::ps5_frame_gen_method, cvars::ps5_frame_gen_allowed);
    if (on) {
      // XPS360 fg2x (issue #12: "fg120: asking for 120 Hz", then 59940 mHz
      // and no TV answer line at all): the output rate frame generation
      // works with, and why.
      const uint64_t p =
          xps360_vclock::display_period_ticks.load(std::memory_order_relaxed);
      const double hz = p ? double(freq) / double(p) : 0.0;
      XELOGI("XPS360 fgen: output {:.2f} Hz; 120 Hz: {}", hz,
             xps360_tv_120hz_answer == -2
                 ? "never asked - this install's param.json does not declare "
                   "120 Hz output (an older package updated in place: "
                   "install the full package again)"
             : xps360_tv_120hz_answer > 0
                 ? (hz > 100.0 ? "the TV supports it, in use"
                               : "the TV supports it, not asked for this "
                                 "start (ps5_120hz_fps_patches off or the "
                                 "trainer on)")
                 : "the TV does not support it (" +
                       std::to_string(xps360_tv_120hz_answer) + ")");
    }
    // XPS360 lsfg: another method - the paint thread makes its generator
    // (the old one is freed there, Xps360FgRecord).
    f.method = method;
    f.fed_run = 0;
    f.ResetPacing(Xps360Fg::kWarming);
    f.last_tick = 0;
    f.status_tick = now;
    if (method == fgm::kMethodLossless) {
      // What Lossless.dll and the device give, once, for the log.
      const fgm::LosslessProbe& p = fgm::ProbeLossless();
      if (!p.ok) {
        XELOGW("XPS360 lsfg: Lossless Scaling frame generation is "
               "unavailable: {}: {}{} - frame generation stays off",
               p.path, p.status,
               p.installed ? ""
                           : " (copy your own Lossless.dll from the Lossless "
                             "Scaling Steam app into /data/xps360/lossless)");
      } else {
        XELOGI("XPS360 lsfg: {}: {} bytes, {} shaders read in {:.0f} ms "
               "(SPIR-V {}.{}; capabilities: {}); device: {}",
               p.path, p.bytes, p.shaders, p.ms, (p.spirv_version >> 16) & 0xff,
               (p.spirv_version >> 8) & 0xff, p.capabilities,
               fgm::LosslessDeviceState().asked
                   ? fgm::LosslessDeviceState().text
                   : std::string("not asked for at start-up"));
      }
    }
  }
  if (!on) {
    f.method = -1;  // XPS360 lsfg
    xps360_vclock::governor::fg_active.store(0, std::memory_order_relaxed);
    return false;
  }
  const uint64_t len = f.last_tick ? now - f.last_tick : 0;
  f.last_tick = now;
  ++f.serial;
  // Status line every 10 s.
  if (now - f.status_tick >= 10 * freq) {
    const double s = double(now - f.status_tick) / double(freq);
    uint32_t top = 0;
    for (uint32_t i = 1; i < Xps360Fg::kStateCount; ++i) {
      if (f.states[i] > f.states[top]) top = i;
    }
    const uint64_t late_now =
        xps360_vclock::governor::fg_late.load(std::memory_order_relaxed);
    const uint64_t late = late_now - f.late_seen;
    f.late_seen = late_now;
    XELOGI("XPS360 fgen: status: {} real + {} generated frames in {:.1f} s "
           "(game {:.1f} fps, {:.1f} pictures a second), GPU {:.3f} ms a "
           "generated frame (max {:.3f}, n {}), late flips {}, {}x{}, mostly {}",
           f.real, f.generated, s, f.rate, double(f.real + f.generated) / s,
           f.gpu_n ? f.gpu_sum / f.gpu_n : 0.0, f.gpu_max, f.gpu_n, late, f.w,
           f.h, Xps360Fg::kStateNames[top]);
    // XPS360 fg2x: how the cadence held. A steady 30 fps game on a 60 Hz TV
    // (or 120 Hz) wants generated = real; each frame without one is counted
    // by why.
    XELOGI("XPS360 fgen: pacing: {} of {} real frames got a generated one "
           "(band {} vblank{} a picture); not generated: warming {}, uneven "
           "{}, other rate {}, 60 fps {}; {} late frames (hitches) generated "
           "through, {} quick frames shown as they are; {} Guide repaints",
           f.generated, f.real, f.hold, f.hold == 1 ? "" : "s",
           f.states[Xps360Fg::kWarming], f.states[Xps360Fg::kUneven],
           f.states[Xps360Fg::kOtherRate], f.states[Xps360Fg::kIdle60],
           f.hitches, f.quick, f.guide_paints);
    f.hitches = f.quick = f.guide_paints = 0;
    // fgpol: the frames' verdicts (GPU, read back a few frames later).
    XELOGI("XPS360 fgen: quality: {} of {} generated frames fell back to the "
           "real frame (safe {}), failed area mean {:.2f}% max "
           "{:.2f}%, motion mean {:.1f}",
           f.fallbacks, f.judged, cvars::ps5_frame_gen_safe,
           f.judged ? 100.0 * f.bad_sum / f.judged : 0.0, 100.0 * f.bad_max,
           f.judged ? f.motion_sum / f.judged : 0.0);
    f.fallbacks = f.judged = 0;
    f.bad_sum = f.bad_max = f.motion_sum = 0.0;
    if (f.cpu_n) {
      XELOGI("XPS360 lsfgperf: {} recorded {} frames, paint thread {:.3f} ms "
             "a frame (max {:.3f})",
             fgm::MethodName(f.method), f.cpu_n, f.cpu_sum / f.cpu_n,
             f.cpu_max);
    }
    f.cpu_sum = f.cpu_max = 0.0;
    f.cpu_n = 0;
    // XPS360 lsfg (PS5SX2 318): Lossless Scaling above 2560x1440 - two
    // windows in a row generating with the game under 28.5 fps: the optical
    // flow at 75 %, then 50 % of the frame's size (made again at the next
    // paint), kept for the next games. Before the back-off counts it.
    bool flow_stepped = false;
    if (f.method == fgm::kMethodLossless && top == Xps360Fg::kGenerating &&
        uint64_t(f.w) * f.h > 2560u * 1440u && f.lsfg_flow > 0.5f) {
      f.lsfg_short = f.rate < 28.5 ? f.lsfg_short + 1 : 0;
      if (f.lsfg_short >= 2) {
        f.lsfg_short = 0;
        const float was = f.lsfg_flow;
        f.lsfg_flow = f.lsfg_flow > 0.75f ? 0.75f : 0.5f;
        flow_stepped = true;
        f.bad_windows = 0;
        XELOGW("XPS360 lsfg: the game ran at {:.1f} fps for 20 s with the "
               "optical flow at {:.0f}% of the frame's size: {:.0f}% from now "
               "on (kept in /data/xps360/cache/lsfg-flow.txt)",
               f.rate, was * 100.0f, f.lsfg_flow * 100.0f);
        mkdir("/data/xps360/cache", 0777);
        if (FILE* lf = std::fopen("/data/xps360/cache/lsfg-flow.txt", "wb")) {
          std::fprintf(lf, "%ux%u %.2f\n", f.w, f.h, f.lsfg_flow);
          std::fclose(lf);
        }
      }
    }
    // XPS360 fgen fix 3, back-off: a window that generated most of the time
    // but could not hold the cadence (the game under 28.5 fps, or over 5% of
    // the pictures waiting 2+ vblanks for their turn). Three in a row: off
    // for the session.
    if (!f.backed_off && top == Xps360Fg::kGenerating && !flow_stepped) {
      const bool bad =
          f.rate < 28.5 || double(late) > 0.05 * double(f.generated + 1);
      f.bad_windows = bad ? f.bad_windows + 1 : 0;
      if (f.bad_windows >= 3) {
        f.backed_off = true;
        XELOGW("XPS360 fgen: backing off - frame generation could not hold "
               "the cadence for 30 s (game {:.1f} fps, {} late flips in the "
               "last 10 s): off for this session",
               f.rate, late);
      }
    }
    f.status_tick = now;
    f.real = f.generated = 0;
    f.gpu_sum = f.gpu_max = 0.0;
    f.gpu_n = 0;
    for (uint32_t& c : f.states) c = 0;
  }
  auto idle = [&](uint32_t why) {
    f.engaged = false;
    f.state = why;
    f.copy_pending = false;
    ++f.states[why];
    xps360_vclock::governor::fg_active.store(0, std::memory_order_relaxed);
    return false;
  };
  // XPS360 fg2x: with the Guide up the UI thread repaints the game's last
  // frame 60 times a second and each repaint came here as a "real frame"
  // (issue #12's log: "814 real + 46 generated ... 85.9 pictures a second,
  // mostly Guide up" - more than a 60 Hz TV can show). Counted apart now.
  const bool guide_up =
      xps360_guest_output_overlay.load(std::memory_order_acquire) != nullptr;
  if (guide_up) {
    ++f.guide_paints;
  } else {
    ++f.real;
  }
  // XPS360 lsfg: `failed` is MihawkGen's; the others fail one by one.
  if (f.method == fgm::kMethodMihawkGen ? f.failed
                                        : f.method_failed[f.method]) {
    return idle(Xps360Fg::kFailed);
  }
  if (f.backed_off) return idle(Xps360Fg::kBackedOff);
  if (guide_up) {
    f.count = 0;
    return idle(Xps360Fg::kGuide);
  }
  // XPS360 fg2x: only a real pause (loading, a menu stall: a quarter of a
  // second) starts the measuring over. A hitch (one late frame, 50-250 ms)
  // used to throw the 8 frames of history away (100 ms) or fail the
  // evenness test for the next 8 frames - each one cost 8-11 generated
  // pictures (Lossless Scaling also re-feeds 2 frames after any gap), the
  // 44-57 pictures a second windows of issue #12 in a 2D scroller.
  if (!len || len > freq / 4) {
    f.count = 0;
    return idle(Xps360Fg::kWarming);
  }
  f.history[f.count++ % Xps360Fg::kHistory] = len;
  if (f.count < Xps360Fg::kHistory) return idle(Xps360Fg::kWarming);
  uint64_t sorted[Xps360Fg::kHistory];
  std::copy(f.history, f.history + Xps360Fg::kHistory, sorted);
  std::sort(sorted, sorted + Xps360Fg::kHistory);
  const uint64_t median =
      (sorted[Xps360Fg::kHistory / 2 - 1] + sorted[Xps360Fg::kHistory / 2]) /
      2;
  // XPS360 fg120b: the game's own frame time (governor, from its swaps)
  // when fresh; the presenter's arrivals only as the fallback.
  uint64_t game_ticks = median;
  {
    const uint64_t gt = xps360_vclock::governor::game_frame_ticks.load(
        std::memory_order_relaxed);
    const uint64_t at = xps360_vclock::governor::game_frame_at.load(
        std::memory_order_relaxed);
    if (gt && at && now >= at && now - at < freq / 10) game_ticks = gt;
  }
  f.rate = double(freq) / double(game_ticks);
  uint64_t period =
      xps360_vclock::display_period_ticks.load(std::memory_order_relaxed);
  if (!period) period = uint64_t(double(freq) / 59.94);
  const double r = double(game_ticks) / double(period);
  // A game at 60 (one vblank a frame): idle, nothing copied or made.
  if (r < 1.5) return idle(Xps360Fg::kIdle60);
  // Only 30 on the ~60 Hz display: never more than 60 pictures a second.
  // fix 1: 1.88-2.12 (a game a little faster than 30 would pile pictures up
  // behind the one-vblank-each flip rule).
  // XPS360 fg120: on the ~120 Hz display (xps360_main.cc asks for it while
  // frame generation is on) 2 vblanks a frame is a 60 fps game: real,
  // generated, real... a vblank each, 120 shown. 4 vblanks a frame is a 30
  // fps game: each picture held 2 vblanks (governor fg_hold), 60 shown.
  // fg120b: the band follows the game's rate (30 <-> 60 at once, with a
  // little hysteresis: a band in use is kept within +-0.2 / 0.4 vblanks).
  const bool hz120 = period * 100 < freq;
  uint32_t hold;
  if (hz120 && r >= (f.hold == 2 ? 3.6 : 3.76) &&
      r <= (f.hold == 2 ? 4.4 : 4.24)) {
    hold = 2;
  } else if (r >= (f.hold == 1 ? 1.8 : 1.88) &&
             r <= (f.hold == 1 ? 2.2 : 2.12)) {
    hold = 1;
  } else {
    return idle(Xps360Fg::kOtherRate);
  }
  if (hold != f.hold) {
    // The presenter's arrivals change rate now: measure them again (8
    // frames) before generating in the new band.
    XELOGI("XPS360 fg120b: game at {:.1f} fps: pictures held {} vblank{} "
           "each now (was {})",
           f.rate, hold, hold == 1 ? "" : "s", f.hold);
    f.hold = hold;
    f.count = 0;
    return idle(Xps360Fg::kWarming);
  }
  // XPS360 fg2x: evenness counts only QUICK frames - ones that came less
  // than 3/4 of the band after the frame before (1.5 vblanks at hold 1, 3 at
  // hold 2): two flips would then share one picture slot and pile up. A
  // late frame (a hitch) is no reason to stop: its generated picture still
  // goes between the two real ones, a vblank each. Was: 7 (to start) / 6 (to
  // stay) of the last 8 intervals within a fifth of their median, so a
  // single hitch (a long interval, then a short catch-up one) idled it for
  // up to 8 frames, and the frames after it lost their feed too.
  const uint64_t quick_ticks = period * hold * 3 / 2;
  uint32_t quick = 0;
  for (uint64_t v : f.history) quick += v < quick_ticks;
  if (quick > (f.engaged ? 2u : 1u)) return idle(Xps360Fg::kUneven);
  xps360_vclock::governor::fg_hold.store(hold, std::memory_order_relaxed);
  f.engaged = true;
  f.copy_pending = true;  // fed either way: the next frame can generate
  f.pending_serial = f.serial;
  if (len < quick_ticks) {
    // This frame came quickly: shown as it is (still given to the generator
    // so the chain goes on), no generated picture before it.
    f.state = Xps360Fg::kUneven;
    ++f.states[Xps360Fg::kUneven];
    ++f.quick;
    xps360_vclock::governor::fg_active.store(0, std::memory_order_relaxed);
    return false;
  }
  f.state = Xps360Fg::kGenerating;
  ++f.states[Xps360Fg::kGenerating];
  if (len > game_ticks + game_ticks / 4) ++f.hitches;
  // A generated frame needs the previous real frame copied already.
  bool make = f.hist_serial[f.newest] == f.serial - 1 && f.ctx;
  if (f.method != fgm::kMethodMihawkGen) {
    // XPS360 lsfg: the generator was given the previous real frame and
    // enough before it to make the one between that and this.
    make = f.other && f.other->method() == f.method &&
           f.fed_serial == f.serial - 1 &&
           f.fed_run >= f.other->frames_before_output();
  }
  // fix 1: the flip wrap gives every picture a vblank of its own.
  xps360_vclock::governor::fg_active.store(make ? 1 : 0,
                                           std::memory_order_relaxed);
  return make;
}

// In PaintAndPresentImpl, before the guest output is drawn: copies a new real
// frame for the next pair and, in the generated paint, records MihawkGen.
// Returns the image to draw.
std::shared_ptr<VulkanPresenter::GuestOutputImage>
VulkanPresenter::Xps360FgRecord(VkCommandBuffer cb,
                                std::shared_ptr<GuestOutputImage> src,
                                uint64_t submission, uint64_t& gov_frame) {
  Xps360Fg& f = *xps360_fg_;
  const VulkanDevice::Functions& dfn = vulkan_device_->functions();
  const VkDevice device = vulkan_device_->device();
  // A finished dump copy: write the files (off this thread).
  if (f.dump_submission &&
      paint_context_.completion_timeline.UpdateAndGetCompletedSubmission() >=
          f.dump_submission) {
    f.dump_submission = 0;
    VkMappedMemoryRange range = {};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = f.dump_memory;
    range.size = VK_WHOLE_SIZE;
    dfn.vkInvalidateMappedMemoryRanges(device, 1, &range);
    const size_t n = size_t(f.dump_w) * f.dump_h;
    auto data = std::make_shared<std::vector<uint32_t>>(n * 3);
    std::memcpy(data->data(), f.dump_map, n * 3 * 4);
    const uint32_t dw = f.dump_w, dh = f.dump_h;
    const int32_t index = ++f.dumps_done;
    std::thread([data, dw, dh, index, n] {
      mkdir("/data/xps360/fg", 0777);
      const std::string base = fmt::format("/data/xps360/fg/fg{:02}", index);
      Xps360FgWritePpm(base + "-1-real.ppm", data->data(), dw, dh, true);
      Xps360FgWritePpm(base + "-2-generated.ppm", data->data() + n, dw, dh,
                       false);
      Xps360FgWritePpm(base + "-3-real.ppm", data->data() + n * 2, dw, dh,
                       true);
      XELOGI("XPS360 fgen: dump {} written ({}-1/2/3 .ppm, {}x{})", index,
             base, dw, dh);
    }).detach();
  }
  const bool gen = xps360_fg_generated_paint_;
  const uint64_t entry_tag = gov_frame;  // fgfix: the guest frame acquired
  // XPS360 fgfix: test tool - the pictures this paint and the next ones hand
  // to the presenter (copied after this function's own work, in submission
  // order = flip order), written as fgseq/sNN-<run>-<g|r>.ppm.
  if (f.seq_submission &&
      paint_context_.completion_timeline.UpdateAndGetCompletedSubmission() >=
          f.seq_submission) {
    f.seq_submission = 0;
    VkMappedMemoryRange range = {};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = f.seq_memory;
    range.size = VK_WHOLE_SIZE;
    dfn.vkInvalidateMappedMemoryRanges(device, 1, &range);
    const size_t n = size_t(f.seq_w) * f.seq_h;
    auto data = std::make_shared<std::vector<uint32_t>>(n * f.seq_n);
    std::memcpy(data->data(), f.seq_map, n * f.seq_n * 4);
    std::vector<uint8_t> rgba8(f.seq_rgba8, f.seq_rgba8 + f.seq_n);
    std::vector<uint8_t> gens(f.seq_gen, f.seq_gen + f.seq_n);
    std::string tags;
    for (uint32_t i = 0; i < f.seq_n; ++i) {
      tags += fmt::format(" {}{}/{}", f.seq_gen[i] ? "g" : "r", f.seq_tag[i],
                          f.seq_serial[i]);
    }
    XELOGI("XPS360 fgfix: shown sequence {}: picture/guest frame/serial{}",
           f.seq_runs + 1, tags);
    const uint32_t sw = f.seq_w, sh = f.seq_h, cnt = f.seq_n,
                   run = ++f.seq_runs;
    std::thread([data, rgba8, gens, sw, sh, cnt, run, n] {
      mkdir("/data/xps360/fgseq", 0777);
      for (uint32_t i = 0; i < cnt; ++i) {
        Xps360FgWritePpm(fmt::format("/data/xps360/fgseq/s{}-{:02}-{}.ppm",
                                     run, i, gens[i] ? "g" : "r"),
                         data->data() + n * i, sw, sh, !rgba8[i]);
      }
      XELOGI("XPS360 fgfix: shown sequence {} written ({} pictures)", run,
             cnt);
    }).detach();
  }
  if (!f.seq_left && !f.seq_submission) {
    const uint64_t t = xps360_vclock::Ticks();
    if (t - f.seq_go_check > xps360_vclock::TickFrequency()) {
      f.seq_go_check = t;
      if (access("/data/xps360/fgseq.go", F_OK) == 0) {
        unlink("/data/xps360/fgseq.go");
        f.seq_left = Xps360Fg::kSeq;
        f.seq_n = 0;
        XELOGI("XPS360 fgfix: shown sequence armed");
      }
    }
  }
  auto Xps360FgSeq = [&](std::shared_ptr<GuestOutputImage> img,
                         bool generated) {
    if (!f.seq_left || !img) return img;
    const VkExtent2D e = img->extent();
    if (f.seq_n == 0) {
      const uint64_t size = uint64_t(e.width) * e.height * 4 * Xps360Fg::kSeq;
      if (f.seq_size != size) {
        if (f.seq_buffer) dfn.vkDestroyBuffer(device, f.seq_buffer, nullptr);
        if (f.seq_memory) dfn.vkFreeMemory(device, f.seq_memory, nullptr);
        f.seq_buffer = VK_NULL_HANDLE;
        f.seq_memory = VK_NULL_HANDLE;
        f.seq_map = nullptr;
        f.seq_size = 0;
        if (util::CreateDedicatedAllocationBuffer(
                vulkan_device_, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                util::MemoryPurpose::kReadback, f.seq_buffer, f.seq_memory) &&
            dfn.vkMapMemory(device, f.seq_memory, 0, VK_WHOLE_SIZE, 0,
                            &f.seq_map) == VK_SUCCESS) {
          f.seq_size = size;
        } else {
          f.seq_left = 0;
          return img;
        }
      }
      f.seq_w = e.width;
      f.seq_h = e.height;
    }
    if (e.width != f.seq_w || e.height != f.seq_h) return img;
    Xps360FgImageBarrier(dfn, cb, img->image(),
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_ACCESS_MEMORY_WRITE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferImageCopy bc = {};
    bc.bufferOffset = VkDeviceSize(e.width) * e.height * 4 * f.seq_n;
    bc.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    bc.imageSubresource.layerCount = 1;
    bc.imageExtent = {e.width, e.height, 1};
    dfn.vkCmdCopyImageToBuffer(cb, img->image(),
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               f.seq_buffer, 1, &bc);
    Xps360FgImageBarrier(dfn, cb, img->image(),
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
    VkBufferMemoryBarrier bb = {};
    bb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    bb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    bb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bb.buffer = f.seq_buffer;
    bb.size = VK_WHOLE_SIZE;
    dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &bb,
                             0, nullptr);
    f.seq_rgba8[f.seq_n] = img == f.out;  // RGBA8; the game's are A2B10G10R10
    f.seq_gen[f.seq_n] = generated;
    f.seq_tag[f.seq_n] = entry_tag;
    f.seq_serial[f.seq_n] = f.pending_serial;
    ++f.seq_n;
    if (--f.seq_left == 0) f.seq_submission = submission;
    return img;
  };
  // XPS360 fgfix: the resolve pass's verdict read back (fgpol) and the pass
  // itself, for MihawkGen and the other methods alike (f.gen holds the
  // generated frame, f.hist the two real ones, f.out gets the picture).
  auto Xps360FgReadVerdict = [&](uint32_t slot) {
  if (f.rb_map && f.rb_written[slot]) {
    VkMappedMemoryRange range = {};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = f.rb_memory;
    range.size = VK_WHOLE_SIZE;
    dfn.vkInvalidateMappedMemoryRanges(device, 1, &range);
    const uint32_t* c = f.rb_map + slot * 16;
    const double grid = double(((f.w + 7) / 8) * ((f.h + 7) / 8));
    const double bad = double(c[2]) / grid;
    ++f.judged;
    f.fallbacks += c[4] ? 1 : 0;
    f.bad_sum += bad;
    f.bad_max = std::max(f.bad_max, bad);
    f.motion_sum += double(c[3]) / grid;
    f.rb_written[slot] = false;
  }
  };
  auto Xps360FgResolve = [&](uint32_t slot, uint32_t deghost_bits,
                             uint32_t safe_level) {
    GuestOutputImage& out = *f.out;
    GuestOutputImage& gimg = *f.gen;
  {
    // XPS360 fgen fix 2: the resolve pass - scene cut = the next real frame,
    // static pixels (HUD, menus) from the real frame.
    Xps360FgImageBarrier(dfn, cb, gimg.image(), VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_SHADER_WRITE_BIT |
                             VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
    const VkDeviceSize count_offset =
        VkDeviceSize(slot) * Xps360Fg::kCountStride;
    dfn.vkCmdFillBuffer(cb, f.count_buffer, count_offset, 32, 0);
    const VkDeviceSize state_offset =
        VkDeviceSize(Xps360Fg::kCountStride) * Xps360Fg::kSlots;
    if (!f.state_cleared) {
      f.state_cleared = true;
      dfn.vkCmdFillBuffer(cb, f.count_buffer, state_offset, 256, 0);
    }
    VkBufferMemoryBarrier bm = {};
    bm.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    bm.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    bm.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    bm.srcQueueFamilyIndex = bm.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bm.buffer = f.count_buffer;
    bm.offset = 0;
    bm.size = VK_WHOLE_SIZE;
    dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                             nullptr, 1, &bm, 0, nullptr);
    VkDescriptorImageInfo ii[4] = {
        {f.sampler, f.hist[f.newest ^ 1]->view(),
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {f.sampler, f.hist[f.newest]->view(),
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {f.sampler, gimg.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, out.view(), VK_IMAGE_LAYOUT_GENERAL}};
    VkDescriptorBufferInfo bi[2] = {
        {f.count_buffer, count_offset, Xps360Fg::kCountStride},
        {f.count_buffer, state_offset, 256}};
    VkWriteDescriptorSet wr[6] = {};
    for (uint32_t i = 0; i < 6; ++i) {
      wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      wr[i].dstSet = f.sets[slot];
      wr[i].dstBinding = i;
      wr[i].descriptorCount = 1;
      wr[i].descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                             : i == 3 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                      : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      if (i < 4) {
        wr[i].pImageInfo = &ii[i];
      } else {
        wr[i].pBufferInfo = &bi[i - 4];
      }
    }
    dfn.vkUpdateDescriptorSets(device, 6, wr, 0, nullptr);
    struct {
      int32_t w, h;
      uint32_t mode, grid_total;
      float static_lo, static_hi, cut_fraction;
      uint32_t static_on;
      int32_t tiles_x, tiles_y;
      uint32_t deghost_on, safe_on;
    } pc;
    const uint32_t gx = (f.w + 7) / 8, gy = (f.h + 7) / 8;
    pc.w = int32_t(f.w);
    pc.h = int32_t(f.h);
    pc.grid_total = gx * gy;
    pc.static_lo = 2.5f / 255.0f;
    pc.static_hi = 10.0f / 255.0f;
    pc.cut_fraction = 0.6f;
    pc.static_on = cvars::ps5_frame_gen_keep_static ? 1 : 0;
    pc.tiles_x = int32_t((f.w + 15) / 16);
    pc.tiles_y = int32_t((f.h + 15) / 16);
    pc.deghost_on = deghost_bits;
    pc.safe_on = safe_level;
    dfn.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, f.resolve);
    dfn.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                f.pipeline_layout, 0, 1, &f.sets[slot], 0,
                                nullptr);
    // fgpol: the de-ghost tiles first; the grid (mode 0) judges the picture
    // mode 1 will show, which reads them.
    if (pc.deghost_on) {
      pc.mode = 2;
      dfn.vkCmdPushConstants(cb, f.pipeline_layout,
                             VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
      dfn.vkCmdDispatch(cb, (uint32_t(pc.tiles_x) + 7) / 8,
                        (uint32_t(pc.tiles_y) + 7) / 8, 1);
      VkBufferMemoryBarrier tm = bm;
      tm.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      tm.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                               nullptr, 1, &tm, 0, nullptr);
    }
    pc.mode = 0;
    dfn.vkCmdPushConstants(cb, f.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pc), &pc);
    dfn.vkCmdDispatch(cb, (gx + 7) / 8, (gy + 7) / 8, 1);
    bm.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    bm.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                             nullptr, 1, &bm, 0, nullptr);
    // fgpol: the frame's verdict (one thread).
    pc.mode = 4;
    dfn.vkCmdPushConstants(cb, f.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pc), &pc);
    dfn.vkCmdDispatch(cb, 1, 1, 1);
    dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                             nullptr, 1, &bm, 0, nullptr);
    pc.mode = 1;
    dfn.vkCmdPushConstants(cb, f.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pc), &pc);
    dfn.vkCmdDispatch(cb, gx, gy, 1);
    if (f.rb_map) {
      VkBufferMemoryBarrier tb = bm;
      tb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      tb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
      dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr,
                               1, &tb, 0, nullptr);
      VkBufferCopy cp[2] = {{count_offset, VkDeviceSize(slot) * 64, 32},
                            {state_offset, VkDeviceSize(slot) * 64 + 32, 16}};
      dfn.vkCmdCopyBuffer(cb, f.count_buffer, f.rb_buffer, 2, cp);
      VkBufferMemoryBarrier hb = {};
      hb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
      hb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      hb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
      hb.srcQueueFamilyIndex = hb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      hb.buffer = f.rb_buffer;
      hb.size = VK_WHOLE_SIZE;
      dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1,
                               &hb, 0, nullptr);
      f.rb_written[slot] = true;
    }
  }
  };
  if (!f.copy_pending && !gen && !f.q_n) {
    return Xps360FgSeq(src, false);
  }
  if (f.method == fgm::kMethodLossless || f.method == fgm::kMethodFsr3) {
    // ---- XPS360 lsfg: Lossless Scaling / AMD FSR 3.
    // XPS360 fgfix: fed only when the frame is new; shown through the queue.
    auto show_next = [&]() {
      if (gen) gov_frame = 0;  // the generated slot, as before
      if (!f.q_n) return Xps360FgSeq(src, false);
      const bool is_gen = f.q_gen[0];
      const uint32_t q_slot = f.q_slot[0];
      for (uint32_t i = 1; i < f.q_n; ++i) {
        f.q_gen[i - 1] = f.q_gen[i];
        f.q_slot[i - 1] = f.q_slot[i];
      }
      --f.q_n;
      if (is_gen) return Xps360FgSeq(f.out, true);
      return Xps360FgSeq(f.hist[q_slot] ? f.hist[q_slot] : src, false);
    };
    const bool fresh =
        f.copy_pending && (entry_tag == 0 || entry_tag > f.fed_tag);
    if (!fresh) return show_next();
    f.copy_pending = false;
    {
      // A generated picture not shown yet would be overwritten: start over.
      // Of the real frames waiting, only the last stays (the next feed
      // writes the other copy).
      bool any_gen = false;
      for (uint32_t i = 0; i < f.q_n; ++i) any_gen |= f.q_gen[i];
      if (any_gen) {
        f.q_n = 0;
      } else if (f.q_n > 1) {
        f.q_slot[0] = f.q_slot[f.q_n - 1];
        f.q_gen[0] = false;
        f.q_n = 1;
      }
    }
    const int32_t m = f.method;
    if (f.method_failed[m]) return Xps360FgSeq(src, false);
    const VkExtent2D ext = src->extent();
    const bool big = uint64_t(ext.width) * ext.height > 2560u * 1440u;
    if (m == fgm::kMethodLossless && big && !f.lsfg_flow_read) {
      f.lsfg_flow_read = true;
      if (FILE* lf = std::fopen("/data/xps360/cache/lsfg-flow.txt", "rb")) {
        unsigned fw = 0, fh = 0;
        float flow = 0.0f;
        if (std::fscanf(lf, "%ux%u %f", &fw, &fh, &flow) == 3 &&
            fw == ext.width && fh == ext.height && flow >= 0.5f &&
            flow < 1.0f) {
          f.lsfg_flow = flow >= 0.74f ? 0.75f : 0.5f;
        }
        std::fclose(lf);
      }
    }
    float flow = m == fgm::kMethodLossless && big ? f.lsfg_flow : 1.0f;
    if (m == fgm::kMethodLossless && cvars::ps5_frame_gen_lsfg_flow > 0.0) {
      flow = float(std::clamp(cvars::ps5_frame_gen_lsfg_flow, 0.25, 1.0));
    }
    const bool want_q = m == fgm::kMethodLossless &&
                        cvars::ps5_frame_gen_lsfg_quality && !f.lsfgq_failed;
    if (!f.other || f.other->method() != m || f.other->width() != ext.width ||
        f.other->height() != ext.height ||
        (m == fgm::kMethodLossless && f.other->flow_scale() != flow) ||
        (m == fgm::kMethodLossless && f.other->quality() != want_q)) {
      const auto t0 = std::chrono::steady_clock::now();
      Xps360FgRelease();  // waits for the GPU, frees the old generator
      std::string error;
      // XPS360 fgfix: MihawkGen's resolve pass (and its real-frame copies)
      // for the cleanup, made first (Xps360FgSetup frees what was there).
      const bool mihawk_failed = f.failed;
      f.resolve_only = true;
      f.failed = false;  // MihawkGen's own flag, put back below
      const bool resolve_ok = Xps360FgSetup(ext.width, ext.height);
      f.failed = mihawk_failed;
      if (!resolve_ok) {
        error = "the cleanup pass could not be made";
      } else if (m == fgm::kMethodLossless && !fgm::LosslessDeviceOk(error)) {
        // error says why (no DLL, the device lacks a feature, ...)
      } else if (m == fgm::kMethodLossless) {
        f.other = fgm::CreateLossless(vulkan_device_, ext.width, ext.height,
                                      kGuestOutputFormat, flow, want_q, error);
        if (f.other && want_q && !f.other->quality()) f.lsfgq_failed = true;
      } else {
        f.other = fgm::CreateFsr3(vulkan_device_, ext.width, ext.height,
                                  kGuestOutputFormat, big, error);
      }
      if (!f.other) {
        f.method_failed[m] = true;
        f.state = Xps360Fg::kFailed;
        XELOGE("XPS360 lsfg: {} frame generation could not start at {}x{}: "
               "{} - off for this session",
               fgm::MethodName(m), ext.width, ext.height, error);
        return Xps360FgSeq(src, false);
      }
      f.w = ext.width;
      f.h = ext.height;
      f.fed_run = 0;
      XELOGI("XPS360 lsfg: {} ready at {}x{} in {} ms (frames in format {}; "
             "{}{})",
             fgm::MethodName(m), ext.width, ext.height,
             std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - t0)
                 .count(),
             int(kGuestOutputFormat), f.other->notes(),
             m == fgm::kMethodLossless
                 ? fmt::format("; the optical flow at {:.0f}% of the frame's "
                               "size; the {} shader set",
                               flow * 100.0f,
                               f.other->quality() ? "quality" : "performance")
                 : std::string());
    }
    fgm::Generator& g = *f.other;
    const auto cpu_t0 = std::chrono::steady_clock::now();  // lsfgperf
    const bool reset = f.fed_run == 0 || f.fed_serial + 1 != f.pending_serial;
    if (reset) f.fed_run = 0;
    // The new real frame into the generator's frame image (it keeps the one
    // before; this one held the frame before that, fully overwritten).
    const VkImage in = g.Begin(cb, reset);  // fgfix: the reset first
    Xps360FgImageBarrier(dfn, cb, src->image(),
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_ACCESS_MEMORY_WRITE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT);
    Xps360FgImageBarrier(dfn, cb, in, VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT);
    VkImageCopy region = {};
    region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.srcSubresource.layerCount = 1;
    region.dstSubresource = region.srcSubresource;
    region.extent = {ext.width, ext.height, 1};
    dfn.vkCmdCopyImage(cb, src->image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       in, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
    {
      // XPS360 fgfix: the real frame for the cleanup pass too (as MihawkGen
      // keeps its pair: hist[newest] the newest).
      const uint32_t to = f.newest ^ 1;
      GuestOutputImage& dst = *f.hist[to];
      Xps360FgImageBarrier(dfn, cb, dst.image(), VK_IMAGE_LAYOUT_UNDEFINED,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                           VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_ACCESS_TRANSFER_WRITE_BIT);
      dfn.vkCmdCopyImage(cb, src->image(),
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.image(),
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
      Xps360FgImageBarrier(dfn, cb, dst.image(),
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                               VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_ACCESS_SHADER_READ_BIT |
                               VK_ACCESS_TRANSFER_READ_BIT);
      f.newest = to;
      f.hist_serial[to] = f.pending_serial;
    }
    Xps360FgImageBarrier(dfn, cb, src->image(),
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
    Xps360FgImageBarrier(dfn, cb, in, VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
    const bool made = g.Record(cb, reset);
    {
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - cpu_t0)
                            .count();
      f.cpu_sum += ms;
      f.cpu_max = std::max(f.cpu_max, ms);
      ++f.cpu_n;
    }
    f.fed_serial = f.pending_serial;
    f.fed_tag = entry_tag;
    ++f.fed_run;
    {
      double mean = 0.0, max = 0.0;
      uint32_t n = 0;
      if (g.TakeGpuTime(mean, max, n) && n) {
        f.gpu_sum += mean * n;
        f.gpu_max = std::max(f.gpu_max, max);
        f.gpu_n += n;
      }
    }
    // Only the generated paint shows it (one real frame given while warming
    // up may make one too: not shown).
    // XPS360 fgfix: shown in whichever paint fed the new frame (the next
    // paint shows that frame); not made (warming up, a reset): the frame.
    if (!made) {
      f.q_gen[f.q_n] = false;
      f.q_slot[f.q_n] = f.newest;
      ++f.q_n;
      return show_next();
    }
    GuestOutputImage& out = *f.out;
    // XPS360 fgfix: the generated frame into `gen`, then MihawkGen's resolve
    // pass makes the picture in `out`: a scene cut = the new real frame,
    // static pixels (HUD, menus) from the real frame, and - only here -
    // broken tiles (a misplaced block, a torn edge) replaced locally by the
    // real frame, feathered. No whole-frame fallback (safe 0): the rest
    // stays generated, so motion stays at 60. ps5_frame_gen_cleanup = false:
    // the generator's frame as it is.
    const uint32_t slot = uint32_t(submission % Xps360Fg::kSlots);
    const bool cleanup = cvars::ps5_frame_gen_cleanup &&
                         f.hist_serial[f.newest] == f.pending_serial &&
                         f.hist_serial[f.newest ^ 1] + 1 == f.pending_serial;
    GuestOutputImage& gimg = *f.gen;
    const VkImage gen_dst = cleanup ? gimg.image() : out.image();
    Xps360FgImageBarrier(dfn, cb, gen_dst, VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT);
    dfn.vkCmdCopyImage(cb, g.OutputImage(), VK_IMAGE_LAYOUT_GENERAL, gen_dst,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    Xps360FgImageBarrier(dfn, cb, gen_dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT |
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT |
                             VK_ACCESS_SHADER_READ_BIT);
    if (cleanup) {
      Xps360FgImageBarrier(dfn, cb, out.image(), VK_IMAGE_LAYOUT_UNDEFINED,
                           VK_IMAGE_LAYOUT_GENERAL,
                           VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_ACCESS_SHADER_WRITE_BIT);
      Xps360FgReadVerdict(slot);
      Xps360FgResolve(slot, 2u, 0u);  // broken tiles only, no 30 fallback
    }
    // XPS360 fgfix: the dump test tool for these methods too (the older
    // real frame, the generated one, the newer real frame; armed by
    // /data/xps360/fg.go as for MihawkGen).
    bool dump =
        cvars::ps5_frame_gen_dump > f.dumps_done && !f.dump_submission &&
        (!f.dump_last_tick ||
         xps360_vclock::Ticks() - f.dump_last_tick >
             2 * xps360_vclock::TickFrequency() / 4);
    if (dump && !f.dump_armed) {
      dump = false;
      const uint64_t t = xps360_vclock::Ticks();
      if (t - f.dump_go_check > xps360_vclock::TickFrequency()) {
        f.dump_go_check = t;
        if (access("/data/xps360/fg.go", F_OK) == 0) {
          f.dump_armed = true;
          XELOGI("XPS360 fgen: dumps armed by /data/xps360/fg.go");
        }
      }
    }
    if (dump) {
      const uint64_t size = uint64_t(f.w) * f.h * 4 * 3;
      if (f.dump_size != size) {
        if (f.dump_buffer) dfn.vkDestroyBuffer(device, f.dump_buffer, nullptr);
        if (f.dump_memory) dfn.vkFreeMemory(device, f.dump_memory, nullptr);
        f.dump_buffer = VK_NULL_HANDLE;
        f.dump_memory = VK_NULL_HANDLE;
        f.dump_map = nullptr;
        f.dump_size = 0;
        if (util::CreateDedicatedAllocationBuffer(
                vulkan_device_, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                util::MemoryPurpose::kReadback, f.dump_buffer,
                f.dump_memory) &&
            dfn.vkMapMemory(device, f.dump_memory, 0, VK_WHOLE_SIZE, 0,
                            &f.dump_map) == VK_SUCCESS) {
          f.dump_size = size;
        } else {
          XELOGE("XPS360 fgen: no readback buffer for the dump");
        }
      }
      if (f.dump_size == size) {
        VkMemoryBarrier mb = {};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT |
                           VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        dfn.vkCmdPipelineBarrier(cb,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT |
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                                 nullptr, 0, nullptr);
        VkBufferImageCopy bc = {};
        bc.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        bc.imageSubresource.layerCount = 1;
        bc.imageExtent = {f.w, f.h, 1};
        const VkDeviceSize one = VkDeviceSize(f.w) * f.h * 4;
        bc.bufferOffset = 0;
        dfn.vkCmdCopyImageToBuffer(cb, g.OlderFrameImage(),
                                   VK_IMAGE_LAYOUT_GENERAL, f.dump_buffer, 1,
                                   &bc);
        bc.bufferOffset = one;
        dfn.vkCmdCopyImageToBuffer(cb, out.image(), VK_IMAGE_LAYOUT_GENERAL,
                                   f.dump_buffer, 1, &bc);  // fgfix: shown
        bc.bufferOffset = one * 2;
        dfn.vkCmdCopyImageToBuffer(cb, in, VK_IMAGE_LAYOUT_GENERAL,
                                   f.dump_buffer, 1, &bc);
        VkBufferMemoryBarrier bb = {};
        bb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        bb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.buffer = f.dump_buffer;
        bb.size = VK_WHOLE_SIZE;
        dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1,
                                 &bb, 0, nullptr);
        f.dump_submission = submission;
        f.dump_last_tick = xps360_vclock::Ticks();
        f.dump_w = f.w;
        f.dump_h = f.h;
      }
    }
    // The picture (GENERAL: the copy or the resolve pass wrote it) to the
    // paint's shaders (fragment, or NIS's compute).
    Xps360FgImageBarrier(dfn, cb, out.image(), VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_SHADER_WRITE_BIT |
                             VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
    ++f.generated;
    xps360_fg_generated_total.fetch_add(1, std::memory_order_relaxed);
    // The governor's flip pacing leaves the generated slot alone (fgfix: the
    // slot, whatever it shows).
    if (gen) gov_frame = 0;
    if (!f.first_logged) {
      f.first_logged = true;
      XELOGI("XPS360 lsfg: first generated frame ({}, {}x{})",
             fgm::MethodName(m), f.w, f.h);
    }
    f.q_gen[f.q_n] = true;
    f.q_slot[f.q_n] = 0;
    ++f.q_n;
    f.q_gen[f.q_n] = false;
    f.q_slot[f.q_n] = f.newest;
    ++f.q_n;
    return show_next();
  }
  const VkExtent2D ext = src->extent();
  f.resolve_only = false;  // fgfix: MihawkGen's own setup
  if (!Xps360FgSetup(ext.width, ext.height)) {
    f.copy_pending = false;
    return Xps360FgSeq(src, false);
  }
  const uint32_t slot = uint32_t(submission % Xps360Fg::kSlots);
  if (f.copy_pending) {
    const uint32_t to = f.newest ^ 1;
    GuestOutputImage& dst = *f.hist[to];
    Xps360FgImageBarrier(dfn, cb, src->image(),
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_ACCESS_MEMORY_WRITE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT);
    Xps360FgImageBarrier(dfn, cb, dst.image(), VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT);
    VkImageCopy region = {};
    region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.srcSubresource.layerCount = 1;
    region.dstSubresource = region.srcSubresource;
    region.extent = {ext.width, ext.height, 1};
    dfn.vkCmdCopyImage(cb, src->image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       dst.image(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                       &region);
    Xps360FgImageBarrier(dfn, cb, src->image(),
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
    Xps360FgImageBarrier(dfn, cb, dst.image(),
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
    f.newest = to;
    f.hist_serial[to] = f.pending_serial;
    f.copy_pending = false;
  }
  if (!gen || f.hist_serial[f.newest] != f.pending_serial ||
      f.hist_serial[f.newest ^ 1] + 1 != f.pending_serial) {
    return Xps360FgSeq(src, false);
  }
  // This slot's last timestamps (its submission has completed: the paint
  // ring waits for it before its command buffer is reused).
  if (f.queries && f.query_written[slot]) {
    uint64_t ts[2] = {};
    if (f.get_query_results(device, f.queries, slot * 2, 2, sizeof(ts), ts,
                            sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) ==
            VK_SUCCESS &&
        ts[1] > ts[0]) {
      const double ms = double(ts[1] - ts[0]) * f.ns_per_tick / 1e6;
      if (ms < 100.0) {
        f.gpu_sum += ms;
        f.gpu_max = std::max(f.gpu_max, ms);
        ++f.gpu_n;
      }
    }
    f.query_written[slot] = false;
  }
  Xps360FgReadVerdict(slot);  // fgfix: shared with FSR 3 / Lossless
  GuestOutputImage& out = *f.out;
  GuestOutputImage& gimg = *f.gen;
  Xps360FgImageBarrier(dfn, cb, gimg.image(), VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_GENERAL,
                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT);
  Xps360FgImageBarrier(dfn, cb, out.image(), VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_GENERAL,
                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT);
  if (f.queries) {
    dfn.vkCmdResetQueryPool(cb, f.queries, slot * 2, 2);
    xps360_fgvk_CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                  f.queries, slot * 2);
  }
  fg_frame_pair pair = {};
  pair.prev_color = f.hist[f.newest ^ 1]->view();
  pair.next_color = f.hist[f.newest]->view();
  pair.t = 0.5f;
  fg_record_generate(f.ctx, cb, slot, FG_METHOD_NEURAL, &pair, gimg.view());
  // XPS360 fgen fix 2 (fgfix: a lambda, shared with FSR 3 / Lossless): the
  // resolve pass.
  Xps360FgResolve(slot, cvars::ps5_frame_gen_deghost ? 1u : 0u,
                  uint32_t(std::clamp<int32_t>(cvars::ps5_frame_gen_safe, 0, 2)));
  if (f.queries) {
    xps360_fgvk_CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                  f.queries, slot * 2 + 1);
    f.query_written[slot] = true;
  }
  // Test tool: copy the triple for the files.
  // Armed by /data/xps360/fg.go (looked for once a second), so a test can
  // reach the scene first.
  bool dump =
      cvars::ps5_frame_gen_dump > f.dumps_done && !f.dump_submission &&
      (!f.dump_last_tick ||
       xps360_vclock::Ticks() - f.dump_last_tick >
           2 * xps360_vclock::TickFrequency());
  if (dump && !f.dump_armed) {
    dump = false;
    const uint64_t t = xps360_vclock::Ticks();
    if (t - f.dump_go_check > xps360_vclock::TickFrequency()) {
      f.dump_go_check = t;
      if (access("/data/xps360/fg.go", F_OK) == 0) {
        f.dump_armed = true;
        XELOGI("XPS360 fgen: dumps armed by /data/xps360/fg.go");
      }
    }
  }
  if (dump) {
    const uint64_t size = uint64_t(f.w) * f.h * 4 * 3;
    if (f.dump_size != size) {
      if (f.dump_buffer) dfn.vkDestroyBuffer(device, f.dump_buffer, nullptr);
      if (f.dump_memory) dfn.vkFreeMemory(device, f.dump_memory, nullptr);
      f.dump_buffer = VK_NULL_HANDLE;
      f.dump_memory = VK_NULL_HANDLE;
      f.dump_map = nullptr;
      f.dump_size = 0;
      if (util::CreateDedicatedAllocationBuffer(
              vulkan_device_, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
              util::MemoryPurpose::kReadback, f.dump_buffer, f.dump_memory) &&
          dfn.vkMapMemory(device, f.dump_memory, 0, VK_WHOLE_SIZE, 0,
                          &f.dump_map) == VK_SUCCESS) {
        f.dump_size = size;
      } else {
        XELOGE("XPS360 fgen: no readback buffer for the dump");
      }
    }
    if (f.dump_size == size) {
      VkBufferImageCopy bc = {};
      bc.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
      bc.imageSubresource.layerCount = 1;
      bc.imageExtent = {f.w, f.h, 1};
      const VkDeviceSize one = VkDeviceSize(f.w) * f.h * 4;
      Xps360FgImageBarrier(dfn, cb, out.image(), VK_IMAGE_LAYOUT_GENERAL,
                           VK_IMAGE_LAYOUT_GENERAL,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_ACCESS_SHADER_WRITE_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_ACCESS_TRANSFER_READ_BIT);
      for (uint32_t i = 0; i < 2; ++i) {
        Xps360FgImageBarrier(dfn, cb, f.hist[i]->image(),
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_ACCESS_TRANSFER_READ_BIT);
      }
      bc.bufferOffset = 0;
      dfn.vkCmdCopyImageToBuffer(cb, f.hist[f.newest ^ 1]->image(),
                                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                 f.dump_buffer, 1, &bc);
      bc.bufferOffset = one;
      dfn.vkCmdCopyImageToBuffer(cb, out.image(), VK_IMAGE_LAYOUT_GENERAL,
                                 f.dump_buffer, 1, &bc);
      bc.bufferOffset = one * 2;
      dfn.vkCmdCopyImageToBuffer(cb, f.hist[f.newest]->image(),
                                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                 f.dump_buffer, 1, &bc);
      for (uint32_t i = 0; i < 2; ++i) {
        Xps360FgImageBarrier(dfn, cb, f.hist[i]->image(),
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT);
      }
      VkBufferMemoryBarrier bb = {};
      bb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
      bb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      bb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
      bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      bb.buffer = f.dump_buffer;
      bb.size = VK_WHOLE_SIZE;
      dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1,
                               &bb, 0, nullptr);
      f.dump_submission = submission;
      f.dump_last_tick = xps360_vclock::Ticks();
      f.dump_w = f.w;
      f.dump_h = f.h;
    }
    Xps360FgImageBarrier(dfn, cb, out.image(), VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
  } else {
    Xps360FgImageBarrier(dfn, cb, out.image(), VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
  }
  ++f.generated;
  xps360_fg_generated_total.fetch_add(1, std::memory_order_relaxed);  // gset
  gov_frame = 0;  // the governor's flip pacing leaves it alone
  if (!f.first_logged) {
    f.first_logged = true;
    XELOGI("XPS360 fgen: first generated frame ({}x{}, slot {})", f.w, f.h,
           slot);
  }
  return Xps360FgSeq(f.out, true);
}

}  // namespace vulkan
}  // namespace ui
}  // namespace xe
