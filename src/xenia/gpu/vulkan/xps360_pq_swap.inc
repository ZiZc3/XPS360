/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 pq: the passes on the game's frame (see ui/vulkan/xps360_pq.h).    *
 * Included by vulkan_command_processor.cc. Runs in the swap's guest output  *
 * refresher after Edge's gamma ramp (its FXAA stays off) and before the     *
 * bug recorder and the in-game overlay (drawn on the image after this        *
 * submission): the overlay is never anti-aliased, sharpened or brightened. *
 *                                                                            *
 *   copy guest output -> frame image                                         *
 *   FXAA (ps5_aa = 1): one pass; SMAA (2): edges -> weights -> blend, into   *
 *   the guest output                                                         *
 *   CAS / brightness: (copy again after SMAA) frame image -> guest output    *
 *                                                                            *
 * All of our images stay in GENERAL; one memory barrier between passes.     *
 * Nothing runs (no copy, no barrier) while AA is off, CAS is off and         *
 * the gamma is 1.00. Anisotropic filtering: ApplyAniso() at every swap sets *
 * Edge's anisotropic_override (5 = 16x) or puts back the configured value.  *
 * GPU time: the h4 meter (ps5_h4_gpu_meter) names the passes "pq ...".      *
 *                                                                            *
 * XPS360 pqlive: while an overlay is on the frame (Guide, keyboard, toast)  *
 * the game's frame is also kept raw (before our passes). When the Guide     *
 * pauses the game, the overlay's repaints call HeldRecord (the pq.h         *
 * RecordHeld hook): a changed AA / CAS / brightness runs the passes again   *
 * on the raw frame with the overlay's own images and command buffer, so the *
 * picture behind the Guide changes at once, both ways.                      *
 ******************************************************************************
 */

#include <chrono>

#include "xenia/ui/vulkan/xps360_pq.h"

DECLARE_int32(anisotropic_override);

// XPS360 pqlive: set by the presenter (ui/vulkan/xps360_pq.inc) before the
// refresher runs: this frame gets the in-game overlay drawn on it.
namespace xe::ui::vulkan::xps360_pq {
extern std::atomic<bool> overlay_drawn;
}  // namespace xe::ui::vulkan::xps360_pq

namespace xe {
namespace gpu {
namespace vulkan {
namespace xps360_pq {
namespace shaders {
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/xps360_pq_finish_cs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/xps360_pq_fxaa_cs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/xps360_pq_smaa_blend_cs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/xps360_pq_smaa_edge_cs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/xps360_pq_smaa_weight_cs.h"
}  // namespace shaders
// SMAA's precomputed textures (iryoku/smaa Textures/, MIT).
#include "xenia/gpu/vulkan/xps360_smaa_areatex.h"
#include "xenia/gpu/vulkan/xps360_smaa_searchtex.h"

struct Push {
  float rt[4];
  uint32_t size[2];
  float cas_peak;
  float inv_gamma;
  uint32_t cas_on;
  uint32_t gamma_on;
  uint32_t pad[2];
};
static_assert(sizeof(Push) == 48, "pq push constants");

struct Img {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
};

enum Pass : uint32_t { kEdge, kWeight, kBlend, kFinish, kFxaa, kPassCount };
constexpr uint32_t kFrames = 3;  // VulkanCommandProcessor::kMaxFramesInFlight
// XPS360 pqlive: + 2 rows for the paused-frame passes (one may be in flight
// while the other is rewritten).
constexpr uint32_t kSetRows = kFrames + 2;

struct State {
  bool tried = false, ok = false;
  const ui::vulkan::VulkanDevice* device = nullptr;
  VkSampler linear = VK_NULL_HANDLE, point = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkPipeline pipes[kPassCount] = {};
  VkDescriptorSet sets[kSetRows][kPassCount] = {};
  // XPS360 pqlive: the raw frame (GPU thread writes; the overlay thread reads
  // it after raw_gen, once no game frame came for a while).
  Img raw;
  bool raw_fresh = false;
  std::atomic<bool> ready{false}, tex_ready{false};
  std::atomic<uint64_t> raw_gen{0};
  std::atomic<uint32_t> raw_key{~0u}, raw_wh{0};
  std::atomic<int64_t> raw_ms{0};
  // XPS360 pqlive, overlay thread only: the paused-frame images and state.
  Img h_color, h_edges, h_weights, h_out;
  uint32_t hw = 0, hh = 0, h_row = kFrames;
  bool h_fresh = false, h_tex = false;
  uint64_t held_gen = 0;
  uint32_t held_key = ~0u;
  std::vector<std::pair<int64_t, Img>> h_trash;
  Img area, search;
  bool tex_uploaded = false;
  VkBuffer staging = VK_NULL_HANDLE;
  VkDeviceMemory staging_memory = VK_NULL_HANDLE;
  uint64_t staging_submission = 0;
  // Frame-sized images: a copy of the frame, SMAA edges, SMAA weights.
  Img color, edges, weights;
  uint32_t w = 0, h = 0;
  bool sized_fresh = false;  // just made: needs the GENERAL transition
  std::vector<std::pair<uint64_t, Img>> trash;
  // Anisotropic filtering.
  bool aniso_saved = false;
  int32_t aniso_configured = -1;
  int aniso_applied = -1;
  // Change log.
  uint32_t logged_state = ~0u;
  uint64_t frames = 0;
};
State g;

void DestroyImg(const ui::vulkan::VulkanDevice* device, Img& i) {
  const auto& dfn = device->functions();
  const VkDevice dev = device->device();
  if (i.view) dfn.vkDestroyImageView(dev, i.view, nullptr);
  if (i.image) dfn.vkDestroyImage(dev, i.image, nullptr);
  if (i.memory) dfn.vkFreeMemory(dev, i.memory, nullptr);
  i = Img();
}

bool MakeImg(const ui::vulkan::VulkanDevice* device, uint32_t w, uint32_t h,
             VkFormat format, VkImageUsageFlags usage, Img& out) {
  VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = format;
  ci.extent = {w, h, 1};
  ci.mipLevels = 1;
  ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = usage;
  ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (!ui::vulkan::util::CreateDedicatedAllocationImage(
          device, ci, ui::vulkan::util::MemoryPurpose::kDeviceLocal, out.image,
          out.memory)) {
    return false;
  }
  VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = out.image;
  vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vi.format = format;
  vi.components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                   VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
  vi.subresourceRange = ui::vulkan::util::InitializeSubresourceRange();
  if (device->functions().vkCreateImageView(device->device(), &vi, nullptr,
                                            &out.view) != VK_SUCCESS) {
    DestroyImg(device, out);
    return false;
  }
  return true;
}

bool Init(const ui::vulkan::VulkanDevice* device) {
  const auto& dfn = device->functions();
  const VkDevice dev = device->device();
  g.device = device;
  VkSamplerCreateInfo si = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  si.magFilter = si.minFilter = VK_FILTER_LINEAR;
  si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  si.addressModeU = si.addressModeV = si.addressModeW =
      VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  si.maxLod = 0.0f;
  if (dfn.vkCreateSampler(dev, &si, nullptr, &g.linear) != VK_SUCCESS) {
    return false;
  }
  si.magFilter = si.minFilter = VK_FILTER_NEAREST;
  if (dfn.vkCreateSampler(dev, &si, nullptr, &g.point) != VK_SUCCESS) {
    return false;
  }
  VkDescriptorSetLayoutBinding b[8] = {};
  for (uint32_t i = 0; i < 8; ++i) {
    b[i].binding = i;
    b[i].descriptorCount = 1;
    b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    b[i].descriptorType = i < 2   ? VK_DESCRIPTOR_TYPE_SAMPLER
                          : i < 7 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                                  : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  }
  VkSampler immutable[2] = {g.linear, g.point};
  b[0].pImmutableSamplers = &immutable[0];
  b[1].pImmutableSamplers = &immutable[1];
  VkDescriptorSetLayoutCreateInfo dsl = {
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dsl.bindingCount = 8;
  dsl.pBindings = b;
  if (dfn.vkCreateDescriptorSetLayout(dev, &dsl, nullptr, &g.set_layout) !=
      VK_SUCCESS) {
    return false;
  }
  constexpr uint32_t kSets = kSetRows * kPassCount;
  VkDescriptorPoolSize sizes[3] = {{VK_DESCRIPTOR_TYPE_SAMPLER, 2 * kSets},
                                   {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 5 * kSets},
                                   {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kSets}};
  VkDescriptorPoolCreateInfo pi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pi.maxSets = kSets;
  pi.poolSizeCount = 3;
  pi.pPoolSizes = sizes;
  if (dfn.vkCreateDescriptorPool(dev, &pi, nullptr, &g.pool) != VK_SUCCESS) {
    return false;
  }
  VkDescriptorSetLayout layouts[kSets];
  for (auto& l : layouts) l = g.set_layout;
  VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  ai.descriptorPool = g.pool;
  ai.descriptorSetCount = kSets;
  ai.pSetLayouts = layouts;
  if (dfn.vkAllocateDescriptorSets(dev, &ai, &g.sets[0][0]) != VK_SUCCESS) {
    return false;
  }
  VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
  VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  li.setLayoutCount = 1;
  li.pSetLayouts = &g.set_layout;
  li.pushConstantRangeCount = 1;
  li.pPushConstantRanges = &range;
  if (dfn.vkCreatePipelineLayout(dev, &li, nullptr, &g.layout) != VK_SUCCESS) {
    return false;
  }
  struct {
    const uint32_t* code;
    size_t size;
    const char* name;
  } const progs[kPassCount] = {
      {shaders::xps360_pq_smaa_edge_cs, sizeof(shaders::xps360_pq_smaa_edge_cs),
       "pq smaa edges"},
      {shaders::xps360_pq_smaa_weight_cs,
       sizeof(shaders::xps360_pq_smaa_weight_cs), "pq smaa weights"},
      {shaders::xps360_pq_smaa_blend_cs, sizeof(shaders::xps360_pq_smaa_blend_cs),
       "pq smaa blend"},
      {shaders::xps360_pq_finish_cs, sizeof(shaders::xps360_pq_finish_cs),
       "pq cas+gamma"},
      {shaders::xps360_pq_fxaa_cs, sizeof(shaders::xps360_pq_fxaa_cs),
       "pq fxaa"}};
  for (uint32_t i = 0; i < kPassCount; ++i) {
    g.pipes[i] = ui::vulkan::util::CreateComputePipeline(device, g.layout,
                                                         progs[i].code,
                                                         progs[i].size);
    if (!g.pipes[i]) {
      XELOGE("XPS360 pq: the {} pipeline failed - picture passes off",
             progs[i].name);
      return false;
    }
    xps360_h4::Name(g.pipes[i], progs[i].name, 0);
  }
  if (!MakeImg(device, AREATEX_WIDTH, AREATEX_HEIGHT, VK_FORMAT_R8G8_UNORM,
               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
               g.area) ||
      !MakeImg(device, SEARCHTEX_WIDTH, SEARCHTEX_HEIGHT, VK_FORMAT_R8_UNORM,
               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
               g.search)) {
    XELOGE("XPS360 pq: no SMAA textures - picture passes off");
    return false;
  }
  XELOGI("XPS360 pq: picture passes ready (FXAA, SMAA 1x, CAS, brightness)");
  return true;
}

// Frame-sized images for |w| x |h|; the old ones go when their last use is done.
bool Size(uint32_t w, uint32_t h, uint64_t current_sub) {
  if (g.w == w && g.h == h && g.color.image) return true;
  for (Img* i : {&g.color, &g.edges, &g.weights}) {
    if (i->image) g.trash.push_back({current_sub, *i});
    *i = Img();
  }
  g.w = g.h = 0;
  const VkImageUsageFlags rw =
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
  if (!MakeImg(g.device, w, h, VK_FORMAT_A2B10G10R10_UNORM_PACK32,
               rw | VK_IMAGE_USAGE_TRANSFER_DST_BIT, g.color) ||
      !MakeImg(g.device, w, h, VK_FORMAT_R8G8_UNORM, rw, g.edges) ||
      !MakeImg(g.device, w, h, VK_FORMAT_R8G8B8A8_UNORM, rw, g.weights)) {
    XELOGE("XPS360 pq: no {}x{} images - picture passes skipped", w, h);
    for (Img* i : {&g.color, &g.edges, &g.weights}) DestroyImg(g.device, *i);
    return false;
  }
  g.w = w;
  g.h = h;
  g.sized_fresh = true;
  XELOGI("XPS360 pq: frame images {}x{}", w, h);
  return true;
}

void ToGeneral(DeferredCommandBuffer& dcb, std::initializer_list<VkImage> images) {
  VkImageMemoryBarrier b[4] = {};
  uint32_t n = 0;
  for (VkImage i : images) {
    VkImageMemoryBarrier& x = b[n++];
    x.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    x.srcAccessMask = 0;
    x.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                      VK_ACCESS_TRANSFER_WRITE_BIT;
    x.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    x.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    x.srcQueueFamilyIndex = x.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    x.image = i;
    x.subresourceRange = ui::vulkan::util::InitializeSubresourceRange();
  }
  dcb.CmdVkPipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT |
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           0, 0, nullptr, 0, nullptr, n, b);
}

void Barrier(DeferredCommandBuffer& dcb, VkPipelineStageFlags src,
             VkAccessFlags src_access, VkPipelineStageFlags dst,
             VkAccessFlags dst_access) {
  VkMemoryBarrier m = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, src_access,
                       dst_access};
  dcb.CmdVkPipelineBarrier(src, dst, 0, 1, &m, 0, nullptr, 0, nullptr);
}

void UploadTextures(DeferredCommandBuffer& dcb, uint64_t current_sub) {
  const auto& dfn = g.device->functions();
  const VkDeviceSize area_bytes = sizeof(areaTexBytes);
  const VkDeviceSize size = area_bytes + sizeof(searchTexBytes);
  uint32_t type = 0;
  VkDeviceSize mem_size = 0;
  void* map = nullptr;
  if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
          g.device, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
          ui::vulkan::util::MemoryPurpose::kUpload, g.staging, g.staging_memory,
          &type, &mem_size) ||
      dfn.vkMapMemory(g.device->device(), g.staging_memory, 0, VK_WHOLE_SIZE, 0,
                      &map) != VK_SUCCESS) {
    return;
  }
  std::memcpy(map, areaTexBytes, sizeof(areaTexBytes));
  std::memcpy(static_cast<uint8_t*>(map) + area_bytes, searchTexBytes,
              sizeof(searchTexBytes));
  ui::vulkan::util::FlushMappedMemoryRange(g.device, g.staging_memory, type, 0,
                                           mem_size, size);
  dfn.vkUnmapMemory(g.device->device(), g.staging_memory);
  ToGeneral(dcb, {g.area.image, g.search.image});
  VkBufferImageCopy r = {};
  r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  r.imageExtent = {AREATEX_WIDTH, AREATEX_HEIGHT, 1};
  dcb.CmdVkCopyBufferToImage(g.staging, g.area.image, VK_IMAGE_LAYOUT_GENERAL, 1,
                             &r);
  r.bufferOffset = area_bytes;
  r.imageExtent = {SEARCHTEX_WIDTH, SEARCHTEX_HEIGHT, 1};
  dcb.CmdVkCopyBufferToImage(g.staging, g.search.image, VK_IMAGE_LAYOUT_GENERAL,
                             1, &r);
  g.staging_submission = current_sub;
  g.tex_uploaded = true;
}

// GPU thread, at every swap: Edge's anisotropic_override from ps5_aniso.
void ApplyAniso() {
  if (!g.aniso_saved) {
    g.aniso_saved = true;
    g.aniso_configured = cvars::anisotropic_override;
  }
  const int want = ::xps360::pq::Aniso();
  if (want == g.aniso_applied) return;
  g.aniso_applied = want;
  // 5 = xenos::AnisoFilter::kMax_16_1 (Edge: linear + mipmapped samplers only).
  cvars::anisotropic_override = want ? 5 : g.aniso_configured;
  XELOGI("XPS360 pq: anisotropic filtering {} (anisotropic_override {})",
         want ? "16x on linear mipmapped textures" : "as the game asks",
         cvars::anisotropic_override);
}

// ------------------------------------------------------------ pqlive
// What the passes on a frame depend on (not AF / upscaling: not ours here).
uint32_t PassKey() {
  const bool cas = ::xps360::pq::Cas();
  const double gamma = ::xps360::pq::Gamma();
  const bool gamma_on = std::fabs(gamma - 1.0) > 0.004;
  return uint32_t(::xps360::pq::Aa()) | (cas ? 4u : 0u) |
         (cas ? uint32_t(::xps360::pq::CasStrength()) << 3 : 0u) |
         (gamma_on ? uint32_t(std::lround(gamma * 100.0)) << 10 : 0u);
}
int64_t NowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
// No game frame for this long = the game is paused (the Guide's own
// repaints draw its last frame); a raw frame this old is long done on the GPU.
constexpr int64_t kHeldAfterMs = 150;

// GPU thread: keeps the raw frame (overlay up), |key| = what it gets now.
void CaptureRaw(DeferredCommandBuffer& dcb, VkImage guest_image, uint32_t w,
                uint32_t h, uint64_t current_sub, uint32_t key) {
  if (g.raw_wh.load(std::memory_order_relaxed) != (w << 16 | h) || !g.raw.image) {
    if (g.raw.image) g.trash.push_back({current_sub, g.raw});
    g.raw = Img();
    g.raw_wh.store(0);
    if (!MakeImg(g.device, w, h, VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                 g.raw)) {
      XELOGE("XPS360 pqlive: no {}x{} raw frame image", w, h);
      return;
    }
    g.raw_wh.store(w << 16 | h);
    ToGeneral(dcb, {g.raw.image});
  }
  Barrier(dcb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
  VkImageCopy c = {};
  c.srcSubresource = c.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  c.extent = {w, h, 1};
  dcb.CmdVkCopyImage(guest_image, VK_IMAGE_LAYOUT_GENERAL, g.raw.image,
                     VK_IMAGE_LAYOUT_GENERAL, 1, &c);
  // Chains the copy into the release barrier's compute source stage.
  Barrier(dcb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  g.raw_key.store(key, std::memory_order_relaxed);
  g.raw_ms.store(NowMs(), std::memory_order_relaxed);
  g.raw_gen.fetch_add(1, std::memory_order_release);
}

// Overlay thread: (re)writes a free row of descriptor sets for the paused
// passes' images (the other row may still be read by a submitted repaint).
void HeldWriteRow() {
  g.h_row = g.h_row == kFrames ? kFrames + 1 : kFrames;
  g.h_tex = g.tex_ready.load(std::memory_order_acquire);
  auto img = [](VkImageView v) {
    return VkDescriptorImageInfo{VK_NULL_HANDLE, v, VK_IMAGE_LAYOUT_GENERAL};
  };
  const VkDescriptorImageInfo color = img(g.h_color.view),
                              edges = img(g.h_edges.view),
                              area = img(g.area.view), search = img(g.search.view),
                              weights = img(g.h_weights.view),
                              out = img(g.h_out.view);
  VkWriteDescriptorSet wr[16] = {};
  uint32_t nw = 0;
  auto write = [&](uint32_t pass, uint32_t binding, const VkDescriptorImageInfo* info) {
    VkWriteDescriptorSet& x = wr[nw++];
    x.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    x.dstSet = g.sets[g.h_row][pass];
    x.dstBinding = binding;
    x.descriptorCount = 1;
    x.descriptorType = binding == 7 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                    : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    x.pImageInfo = info;
  };
  write(kEdge, 2, &color);
  write(kEdge, 7, &edges);
  if (g.h_tex) {
    write(kWeight, 3, &edges);
    write(kWeight, 4, &area);
    write(kWeight, 5, &search);
    write(kWeight, 7, &weights);
  }
  write(kBlend, 2, &color);
  write(kBlend, 6, &weights);
  write(kBlend, 7, &out);
  write(kFxaa, 2, &color);
  write(kFxaa, 7, &out);
  write(kFinish, 2, &color);
  write(kFinish, 7, &out);
  g.device->functions().vkUpdateDescriptorSets(g.device->device(), nw, wr, 0,
                                               nullptr);
}

// Overlay thread: the paused passes' images for |w| x |h|.
bool HeldSize(uint32_t w, uint32_t h) {
  const int64_t now = NowMs();
  for (size_t i = 0; i < g.h_trash.size();) {
    if (now - g.h_trash[i].first > 3000) {  // its repaints are long done
      DestroyImg(g.device, g.h_trash[i].second);
      g.h_trash[i] = g.h_trash.back();
      g.h_trash.pop_back();
    } else {
      ++i;
    }
  }
  if (g.hw == w && g.hh == h && g.h_out.image) {
    if (!g.h_tex && g.tex_ready.load(std::memory_order_acquire)) HeldWriteRow();
    return true;
  }
  for (Img* i : {&g.h_color, &g.h_edges, &g.h_weights, &g.h_out}) {
    if (i->image) g.h_trash.push_back({now, *i});
    *i = Img();
  }
  g.hw = g.hh = 0;
  const VkImageUsageFlags rw =
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
  const VkImageUsageFlags copy =
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  if (!MakeImg(g.device, w, h, VK_FORMAT_A2B10G10R10_UNORM_PACK32, rw | copy,
               g.h_color) ||
      !MakeImg(g.device, w, h, VK_FORMAT_R8G8_UNORM, rw, g.h_edges) ||
      !MakeImg(g.device, w, h, VK_FORMAT_R8G8B8A8_UNORM, rw, g.h_weights) ||
      !MakeImg(g.device, w, h, VK_FORMAT_A2B10G10R10_UNORM_PACK32, rw | copy,
               g.h_out)) {
    XELOGE("XPS360 pqlive: no {}x{} paused-frame images", w, h);
    for (Img* i : {&g.h_color, &g.h_edges, &g.h_weights, &g.h_out}) {
      DestroyImg(g.device, *i);
    }
    return false;
  }
  g.hw = w;
  g.hh = h;
  g.h_fresh = true;
  HeldWriteRow();
  return true;
}

// Overlay thread (pq.h RecordHeld): the passes again on the paused frame.
bool HeldRecord(void* command_buffer, void* frame_image, uint32_t w, uint32_t h) {
  if (!g.ready.load(std::memory_order_acquire)) return false;
  const uint64_t gen = g.raw_gen.load(std::memory_order_acquire);
  if (!gen || g.raw_wh.load(std::memory_order_relaxed) != (w << 16 | h)) {
    return false;
  }
  if (NowMs() - g.raw_ms.load(std::memory_order_relaxed) < kHeldAfterMs) {
    return false;  // the game draws: its own frames get the new values
  }
  if (gen != g.held_gen) {
    // The frame copy under the Guide is that frame as the game's swap did it.
    g.held_gen = gen;
    g.held_key = g.raw_key.load(std::memory_order_relaxed);
  }
  const uint32_t key = PassKey();
  if (key == g.held_key) return false;
  if (!HeldSize(w, h)) return false;
  const VkCommandBuffer cmd = static_cast<VkCommandBuffer>(command_buffer);
  const VkImage dst = static_cast<VkImage>(frame_image);
  const auto& dfn = g.device->functions();
  const int aa = ::xps360::pq::Aa();
  const bool cas = ::xps360::pq::Cas();
  const int strength = ::xps360::pq::CasStrength();
  const double gamma = ::xps360::pq::Gamma();
  const bool gamma_on = std::fabs(gamma - 1.0) > 0.004;
  const bool smaa = aa == 2 && g.h_tex;
  const bool fxaa = aa == 1;
  const bool finish = cas || gamma_on;
  auto barrier = [&](VkPipelineStageFlags src, VkAccessFlags src_access,
                     VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) {
    VkMemoryBarrier m = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, src_access,
                         dst_access};
    dfn.vkCmdPipelineBarrier(cmd, src, dst_stage, 0, 1, &m, 0, nullptr, 0,
                             nullptr);
  };
  if (g.h_fresh) {
    g.h_fresh = false;
    VkImageMemoryBarrier b[4] = {};
    uint32_t n = 0;
    for (VkImage i : {g.h_color.image, g.h_edges.image, g.h_weights.image,
                      g.h_out.image}) {
      VkImageMemoryBarrier& x = b[n++];
      x.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
      x.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                        VK_ACCESS_TRANSFER_WRITE_BIT;
      x.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      x.newLayout = VK_IMAGE_LAYOUT_GENERAL;
      x.srcQueueFamilyIndex = x.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      x.image = i;
      x.subresourceRange = ui::vulkan::util::InitializeSubresourceRange();
    }
    dfn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT |
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, n, b);
  }
  // An earlier repaint's passes on these images are done first.
  barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
          VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
              VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
  VkImageCopy c = {};
  c.srcSubresource = c.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  c.extent = {w, h, 1};
  auto copy = [&](VkImage from, VkImage to) {
    barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    dfn.vkCmdCopyImage(cmd, from, VK_IMAGE_LAYOUT_GENERAL, to,
                       VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  };
  Push push = {};
  push.rt[0] = 1.0f / float(w);
  push.rt[1] = 1.0f / float(h);
  push.rt[2] = float(w);
  push.rt[3] = float(h);
  push.size[0] = w;
  push.size[1] = h;
  push.cas_peak = -1.0f / (8.0f + (5.0f - 8.0f) * (float(strength) / 100.0f));
  push.inv_gamma = float(1.0 / gamma);
  push.cas_on = cas ? 1 : 0;
  push.gamma_on = gamma_on ? 1 : 0;
  const uint32_t gx = (w + 7) / 8, gy = (h + 7) / 8;
  auto dispatch = [&](Pass p) {
    dfn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipes[p]);
    dfn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g.layout, 0,
                                1, &g.sets[g.h_row][p], 0, nullptr);
    dfn.vkCmdPushConstants(cmd, g.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(push), &push);
    dfn.vkCmdDispatch(cmd, gx, gy, 1);
  };
  auto compute_to_compute = [&] {
    barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  };
  VkImage result = g.raw.image;  // nothing on: the game's frame as it drew it
  if (smaa || fxaa || finish) {
    copy(g.raw.image, g.h_color.image);
    if (smaa) {
      dispatch(kEdge);
      compute_to_compute();
      dispatch(kWeight);
      compute_to_compute();
      dispatch(kBlend);
      if (finish) copy(g.h_out.image, g.h_color.image);
    }
    if (fxaa) {
      dispatch(kFxaa);
      if (finish) copy(g.h_out.image, g.h_color.image);
    }
    if (finish) dispatch(kFinish);
    result = g.h_out.image;
  }
  // Result -> the overlay's frame copy (the texture drawn under the Guide).
  barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
  VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.srcAccessMask = 0;
  b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = dst;
  b.subresourceRange = ui::vulkan::util::InitializeSubresourceRange();
  dfn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                           nullptr, 1, &b);
  dfn.vkCmdCopyImage(cmd, result, VK_IMAGE_LAYOUT_GENERAL, dst,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  dfn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr,
                           0, nullptr, 1, &b);
  g.held_key = key;
  XELOGI("XPS360 pqlive: paused frame redone {}x{}: {}{}", w, h,
         ::xps360::pq::Describe(),
         aa == 2 && !smaa ? " (SMAA textures not up yet: no AA)" : "");
  return true;
}

// The guest output image is in GENERAL, last written by a compute shader
// (Edge's gamma / FXAA dispatch), barriers submitted. Leaves it the same way.
uint32_t Run(const ui::vulkan::VulkanDevice* device, DeferredCommandBuffer& dcb,
         VkImage guest_image, VkImageView guest_view, uint32_t w, uint32_t h,
         uint32_t frame_index, uint64_t current_sub, uint64_t completed_sub) {
  uint32_t dispatch_count = 0;
  const int aa = ::xps360::pq::Aa();
  // XPS360 dx: CAS here (the game's size) only with an overlay on the frame;
  // else the presenter sharpens at the TV's size (ui/vulkan/xps360_pq.inc).
  const bool cas = ::xps360::pq::Cas() &&
                   ui::vulkan::xps360_pq::overlay_drawn.load(
                       std::memory_order_relaxed);
  const int strength = ::xps360::pq::CasStrength();
  const double gamma = ::xps360::pq::Gamma();
  const bool gamma_on = std::fabs(gamma - 1.0) > 0.004;
  {
    const uint32_t state = uint32_t(aa) | (cas ? 4u : 0u) | uint32_t(strength) << 3 |
                           uint32_t(std::lround(gamma * 100.0)) << 10 |
                           uint32_t(::xps360::pq::Aniso()) << 20 |
                           uint32_t(::xps360::pq::Upscale()) << 25;
    if (state != g.logged_state) {
      g.logged_state = state;
      XELOGI("XPS360 pq: {} (frame {}x{})", ::xps360::pq::Describe(), w, h);
    }
  }
  // Old images whose last use is done.
  for (size_t i = 0; i < g.trash.size();) {
    if (g.trash[i].first <= completed_sub) {
      DestroyImg(device, g.trash[i].second);
      g.trash[i] = g.trash.back();
      g.trash.pop_back();
    } else {
      ++i;
    }
  }
  if (g.staging && g.staging_submission <= completed_sub) {
    device->functions().vkDestroyBuffer(device->device(), g.staging, nullptr);
    device->functions().vkFreeMemory(device->device(), g.staging_memory, nullptr);
    g.staging = VK_NULL_HANDLE;
    g.staging_memory = VK_NULL_HANDLE;
  }
  // XPS360 fxaa: ps5_aa = 1 is this pass, with this file's own layout. (The
  // old GPU page faults came from our FXAA shader put into Edge's FXAA
  // pipeline, whose layout it does not match - Edge's swap FXAA stays off.)
  const bool smaa = aa == 2;
  const bool fxaa = aa == 1;
  const bool finish = cas || gamma_on;
  // XPS360 pqlive: with an overlay on the frame, keep it raw for the Guide's
  // paused repaints (and have SMAA's textures ready for them).
  const bool keep_raw = ui::vulkan::xps360_pq::overlay_drawn.load(
                            std::memory_order_relaxed) &&
                        w < 65536 && h < 65536;
  if ((!smaa && !fxaa && !finish && !keep_raw) || !w || !h) return 0;
  if (!g.tried) {
    g.tried = true;
    g.ok = Init(device);
    if (g.ok) {
      g.ready.store(true, std::memory_order_release);
      ::xps360::pq::SetHeldRecorder(&HeldRecord);
    }
  }
  if (!g.ok) return 0;
  if (keep_raw) {
    if (!g.tex_uploaded) UploadTextures(dcb, current_sub);
    g.tex_ready.store(g.tex_uploaded, std::memory_order_release);
    CaptureRaw(dcb, guest_image, w, h, current_sub, PassKey());
  }
  if (!smaa && !fxaa && !finish) return 0;
  if (!Size(w, h, current_sub)) return 0;
  if (smaa && !g.tex_uploaded) {
    UploadTextures(dcb, current_sub);
    if (!g.tex_uploaded) return 0;
  }
  const auto& dfn = device->functions();
  frame_index %= kFrames;

  // Descriptors of this frame's passes.
  auto img = [](VkImageView v) {
    return VkDescriptorImageInfo{VK_NULL_HANDLE, v, VK_IMAGE_LAYOUT_GENERAL};
  };
  const VkDescriptorImageInfo color = img(g.color.view), edges = img(g.edges.view),
                              area = img(g.area.view), search = img(g.search.view),
                              weights = img(g.weights.view),
                              guest = img(guest_view);
  VkWriteDescriptorSet wr[kPassCount * 6] = {};
  uint32_t nw = 0;
  auto write = [&](uint32_t pass, uint32_t binding, const VkDescriptorImageInfo* info) {
    VkWriteDescriptorSet& x = wr[nw++];
    x.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    x.dstSet = g.sets[frame_index][pass];
    x.dstBinding = binding;
    x.descriptorCount = 1;
    x.descriptorType = binding == 7 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                    : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    x.pImageInfo = info;
  };
  if (smaa) {
    write(kEdge, 2, &color);
    write(kEdge, 7, &edges);
    write(kWeight, 3, &edges);
    write(kWeight, 4, &area);
    write(kWeight, 5, &search);
    write(kWeight, 7, &weights);
    write(kBlend, 2, &color);
    write(kBlend, 6, &weights);
    write(kBlend, 7, &guest);
  }
  if (fxaa) {
    write(kFxaa, 2, &color);
    write(kFxaa, 7, &guest);
  }
  if (finish) {
    write(kFinish, 2, &color);
    write(kFinish, 7, &guest);
  }
  dfn.vkUpdateDescriptorSets(device->device(), nw, wr, 0, nullptr);

  Push push = {};
  push.rt[0] = 1.0f / float(w);
  push.rt[1] = 1.0f / float(h);
  push.rt[2] = float(w);
  push.rt[3] = float(h);
  push.size[0] = w;
  push.size[1] = h;
  // CAS: peak = -1 / lerp(8, 5, sharpness) (ffx_cas.h CasSetup).
  push.cas_peak = -1.0f / (8.0f + (5.0f - 8.0f) * (float(strength) / 100.0f));
  push.inv_gamma = float(1.0 / gamma);
  push.cas_on = cas ? 1 : 0;
  push.gamma_on = gamma_on ? 1 : 0;
  const uint32_t gx = (w + 7) / 8, gy = (h + 7) / 8;

  // The h4 GPU meter (ps5_h4_gpu_meter) times our dispatches by name only in
  // command buffers that carry an h4 label: a no-op label (kind 0).
  if (xps360_h4::on.load(std::memory_order_relaxed)) {
    dcb.CmdXps360H4(0, 0, 0, 0);
  }
  if (g.sized_fresh) {
    g.sized_fresh = false;
    ToGeneral(dcb, {g.color.image, g.edges.image, g.weights.image});
  }
  auto copy_frame = [&] {
    // Guest output (compute write) -> our frame image (last read by compute).
    Barrier(dcb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    VkImageCopy c = {};
    c.srcSubresource = c.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    c.extent = {w, h, 1};
    dcb.CmdVkCopyImage(guest_image, VK_IMAGE_LAYOUT_GENERAL, g.color.image,
                       VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    Barrier(dcb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  };
  auto dispatch = [&](Pass p) {
    dcb.CmdVkBindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, g.pipes[p]);
    dcb.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, g.layout, 0, 1,
                                &g.sets[frame_index][p], 0, nullptr);
    dcb.CmdVkPushConstants(g.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(push), &push);
    dcb.CmdVkDispatch(gx, gy, 1);
    ++dispatch_count;
  };
  auto compute_to_compute = [&] {
    Barrier(dcb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  };
  copy_frame();
  if (smaa) {
    dispatch(kEdge);
    compute_to_compute();
    dispatch(kWeight);
    compute_to_compute();
    dispatch(kBlend);
    if (finish) copy_frame();
  }
  if (fxaa) {
    dispatch(kFxaa);
    if (finish) copy_frame();
  }
  if (finish) dispatch(kFinish);
  ++g.frames;
  return dispatch_count;
}

}  // namespace xps360_pq
}  // namespace vulkan
}  // namespace gpu
}  // namespace xe
