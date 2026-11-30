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
             "-1 = as all games (ps5_frame_gen), 0 = off, 1 = on.",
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
bool Xps360FrameGenOn() {
  if (!cvars::ps5_frame_gen_allowed) return false;  // XPS360 fgoff
  return cvars::ps5_frame_gen_game >= 0 ? cvars::ps5_frame_gen_game != 0
                                        : cvars::ps5_frame_gen;
}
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

  // ---- status, every 10 s
  uint64_t status_tick = 0;
  uint32_t real = 0, generated = 0, states[kStateCount] = {};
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
  if (f.ctx && f.w == width && f.h == height) return true;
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
  f.gen = GuestOutputImage::Create(vulkan_device_, width, height,
                                   VK_FORMAT_R8G8B8A8_UNORM, 0);
  f.out = GuestOutputImage::Create(vulkan_device_, width, height,
                                   VK_FORMAT_R8G8B8A8_UNORM, 0);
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
  const bool on = Xps360FrameGenOn();
  if (!on && !xps360_fg_) return false;
  if (!xps360_fg_) {
    xps360_fg_.reset(new Xps360Fg());
  }
  Xps360Fg& f = *xps360_fg_;
  const uint64_t now = xps360_vclock::Ticks();
  const uint64_t freq = xps360_vclock::TickFrequency();
  if (on != f.was_on) {
    f.was_on = on;
    XELOGI("XPS360 fgen: frame generation {} (ps5_frame_gen {}, "
           "ps5_frame_gen_game {}, ps5_frame_gen_allowed {})",
           on ? "on" : "off", cvars::ps5_frame_gen, cvars::ps5_frame_gen_game,
           cvars::ps5_frame_gen_allowed);
    f.ResetPacing(Xps360Fg::kWarming);
    f.last_tick = 0;
    f.status_tick = now;
  }
  if (!on) {
    xps360_vclock::governor::fg_active.store(0, std::memory_order_relaxed);
    return false;
  }
  const uint64_t len = f.last_tick ? now - f.last_tick : 0;
  f.last_tick = now;
  ++f.serial;
  ++f.real;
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
    // fgpol: the frames' verdicts (GPU, read back a few frames later).
    XELOGI("XPS360 fgen: quality: {} of {} generated frames fell back to the "
           "real frame (safe {}), failed area mean {:.2f}% max "
           "{:.2f}%, motion mean {:.1f}",
           f.fallbacks, f.judged, cvars::ps5_frame_gen_safe,
           f.judged ? 100.0 * f.bad_sum / f.judged : 0.0, 100.0 * f.bad_max,
           f.judged ? f.motion_sum / f.judged : 0.0);
    f.fallbacks = f.judged = 0;
    f.bad_sum = f.bad_max = f.motion_sum = 0.0;
    // XPS360 fgen fix 3, back-off: a window that generated most of the time
    // but could not hold the cadence (the game under 28.5 fps, or over 5% of
    // the pictures waiting 2+ vblanks for their turn). Three in a row: off
    // for the session.
    if (!f.backed_off && top == Xps360Fg::kGenerating) {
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
  if (f.failed) return idle(Xps360Fg::kFailed);
  if (f.backed_off) return idle(Xps360Fg::kBackedOff);
  if (xps360_guest_output_overlay.load(std::memory_order_acquire)) {
    f.count = 0;
    return idle(Xps360Fg::kGuide);
  }
  if (!len || len > freq / 10) {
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
  uint32_t even = 0;
  for (uint64_t v : f.history) {
    const uint64_t off = v > median ? v - median : median - v;
    even += off * 5 < median;  // within a fifth
  }
  f.rate = double(freq) / double(median);
  if (even < (f.engaged ? 6u : 7u)) return idle(Xps360Fg::kUneven);
  uint64_t period =
      xps360_vclock::display_period_ticks.load(std::memory_order_relaxed);
  if (!period) period = uint64_t(double(freq) / 59.94);
  const double r = double(median) / double(period);
  // A game at 60 (one vblank a frame): idle, nothing copied or made.
  if (r < 1.5) return idle(Xps360Fg::kIdle60);
  // Only 30 on the ~60 Hz display: never more than 60 pictures a second.
  // fix 1: 1.88-2.12 (a game a little faster than 30 would pile pictures up
  // behind the one-vblank-each flip rule).
  if (r < 1.88 || r > 2.12) return idle(Xps360Fg::kOtherRate);
  f.engaged = true;
  f.state = Xps360Fg::kGenerating;
  ++f.states[Xps360Fg::kGenerating];
  f.copy_pending = true;
  f.pending_serial = f.serial;
  // A generated frame needs the previous real frame copied already.
  const bool make = f.hist_serial[f.newest] == f.serial - 1 && f.ctx;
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
  if (!f.copy_pending && !gen) return src;
  const VkExtent2D ext = src->extent();
  if (!Xps360FgSetup(ext.width, ext.height)) {
    f.copy_pending = false;
    return src;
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
    return src;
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
  {
    // XPS360 fgen fix 2: the resolve pass - scene cut = the next real frame,
    // static pixels (HUD, menus) from the real frame.
    Xps360FgImageBarrier(dfn, cb, gimg.image(), VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_WRITE_BIT,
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
    pc.deghost_on = cvars::ps5_frame_gen_deghost ? 1 : 0;
    pc.safe_on = uint32_t(std::clamp<int32_t>(cvars::ps5_frame_gen_safe, 0, 2));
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
  return f.out;
}

}  // namespace vulkan
}  // namespace ui
}  // namespace xe
