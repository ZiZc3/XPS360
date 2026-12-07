/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 renderer (ui1). See renderer.h.                                      *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/renderer.h"

#include <algorithm>
#include <cstring>

#include "third_party/stb/stb_image.h"
#include "xenia/app_ps5/xui360/assets/icons_atlas.h"
#include "xenia/app_ps5/xui360/assets/ui_sans_msdf.h"
#include "xenia/app_ps5/xui360/assets/xui_shaders.h"
#include "xenia/app_ps5/xui360/glyph_cache.h"  // XPS360 lang
#include "xenia/base/logging.h"
#include "xenia/ui/vulkan/vulkan_device.h"
#include "xenia/ui/vulkan/vulkan_util.h"
#include "xenia/ui/vulkan/xps360_pq.h"  // XPS360 pqlive

namespace xps360::xui {

namespace util = xe::ui::vulkan::util;
using xe::ui::vulkan::VulkanDevice;

namespace {
constexpr uint32_t kSlots = 3;
constexpr uint32_t kMaxTextures = 512;
}  // namespace

Vertex* DrawList::AddQuad(TextureId texture) {
  if (batches.empty() ||
      (texture != kAnyTexture && batches.back().texture != kAnyTexture &&
       batches.back().texture != texture)) {
    batches.push_back({texture, uint32_t(vertices.size()), 0});
  } else if (texture != kAnyTexture && batches.back().texture == kAnyTexture) {
    batches.back().texture = texture;
  }
  batches.back().count += 6;
  vertices.resize(vertices.size() + 6);
  return &vertices[vertices.size() - 6];
}

struct Renderer::Texture {
  int width = 0, height = 0;
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkDescriptorSet set = VK_NULL_HANDLE;
  std::vector<uint8_t> pixels;  // until uploaded
  // XPS360 lang: the glyph atlas (R8, sampled RRR1) is updated in place: a
  // band of rows [up_y0, up_y1) at a time, after its first whole upload.
  uint32_t bytes_per_pixel = 4;
  int up_y0 = 0, up_y1 = 0;
  bool initialized = false;
  bool external = false;  // XPS360 olay: someone else's view, not destroyed here
};

struct Renderer::Slot {
  VkCommandPool command_pool = VK_NULL_HANDLE;  // one per slot (reset whole)
  VkCommandBuffer command_buffer = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  bool submitted = false;
  bool timed = false;
  VkBuffer vertex_buffer = VK_NULL_HANDLE;
  VkDeviceMemory vertex_memory = VK_NULL_HANDLE;
  uint32_t vertex_memory_type = 0;
  VkDeviceSize vertex_capacity = 0, vertex_memory_size = 0;
  void* vertex_mapping = nullptr;
  struct Staging {
    VkBuffer buffer;
    VkDeviceMemory memory;
  };
  std::vector<Staging> staging;  // freed when the fence says done
};

Renderer::Renderer(VulkanDevice* device, bool overlay)
    : device_(device), overlay_(overlay) {}

Renderer::~Renderer() {
  // The launcher never tears down (the process restarts); best effort.
  if (!device_) return;
  WaitAllSlots();
  const auto& dfn = device_->functions();
  const VkDevice dev = device_->device();
  for (auto& slot : slots_) {
    for (auto& s : slot->staging) {
      dfn.vkDestroyBuffer(dev, s.buffer, nullptr);
      dfn.vkFreeMemory(dev, s.memory, nullptr);
    }
    if (slot->vertex_buffer) dfn.vkDestroyBuffer(dev, slot->vertex_buffer, nullptr);
    if (slot->vertex_memory) dfn.vkFreeMemory(dev, slot->vertex_memory, nullptr);
    if (slot->fence) dfn.vkDestroyFence(dev, slot->fence, nullptr);
    if (slot->command_pool) {
      dfn.vkDestroyCommandPool(dev, slot->command_pool, nullptr);
    }
  }
  for (auto& t : textures_) {
    if (!t) continue;
    if (t->external) continue;  // XPS360 olay
    if (t->view) dfn.vkDestroyImageView(dev, t->view, nullptr);
    if (t->image) dfn.vkDestroyImage(dev, t->image, nullptr);
    if (t->memory) dfn.vkFreeMemory(dev, t->memory, nullptr);
  }
  for (auto& fb : framebuffers_) {
    dfn.vkDestroyFramebuffer(dev, fb.framebuffer, nullptr);
  }
  for (auto& l : levels_) {  // ui4 (the backdrop's texture has no image)
    if (l.image) dfn.vkDestroyImage(dev, l.image, nullptr);
    if (l.memory) dfn.vkFreeMemory(dev, l.memory, nullptr);
  }
  // XPS360 xbla: the frame copy (its texture has no image either).
  if (frame_copy_.image) dfn.vkDestroyImage(dev, frame_copy_.image, nullptr);
  if (frame_copy_.memory) dfn.vkFreeMemory(dev, frame_copy_.memory, nullptr);
  // XPS360 gset: the overlay's in-pass pipeline(s), vertex ring, timer.
  for (auto& b : hud_buffers_) {
    if (b.buffer) dfn.vkDestroyBuffer(dev, b.buffer, nullptr);
    if (b.memory) dfn.vkFreeMemory(dev, b.memory, nullptr);
  }
  if (hud_pipeline_) dfn.vkDestroyPipeline(dev, hud_pipeline_, nullptr);
  for (VkPipeline p : hud_retired_) dfn.vkDestroyPipeline(dev, p, nullptr);
  if (hud_query_pool_) dfn.vkDestroyQueryPool(dev, hud_query_pool_, nullptr);
  if (query_pool_) dfn.vkDestroyQueryPool(dev, query_pool_, nullptr);
  if (descriptor_pool_) dfn.vkDestroyDescriptorPool(dev, descriptor_pool_, nullptr);
  if (sampler_) dfn.vkDestroySampler(dev, sampler_, nullptr);
  if (pipeline_) dfn.vkDestroyPipeline(dev, pipeline_, nullptr);
  if (pipeline_layout_) dfn.vkDestroyPipelineLayout(dev, pipeline_layout_, nullptr);
  if (set_layout_) dfn.vkDestroyDescriptorSetLayout(dev, set_layout_, nullptr);
  if (render_pass_) dfn.vkDestroyRenderPass(dev, render_pass_, nullptr);
  if (layer_pipeline_) dfn.vkDestroyPipeline(dev, layer_pipeline_, nullptr);  // XPS360 olay
  if (layer_pass_) dfn.vkDestroyRenderPass(dev, layer_pass_, nullptr);
}

bool Renderer::Initialize() {
  const auto& dfn = device_->functions();
  const VkDevice dev = device_->device();

  // Render pass straight into the guest-output image (A2B10G10R10). It is
  // fully overwritten every frame (UNDEFINED), and left as the presenter
  // expects it (VulkanPresenter::kGuestOutputInternal*).
  VkAttachmentDescription attachment = {};
  attachment.format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
  attachment.samples = VK_SAMPLE_COUNT_1_BIT;
  // ui4 overlay: on top of the game's frame, which its refresher left in the
  // presenter's layout (kGuestOutputInternalLayout = SHADER_READ_ONLY).
  attachment.loadOp =
      overlay_ ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
  attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  attachment.initialLayout = overlay_ ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                      : VK_IMAGE_LAYOUT_UNDEFINED;
  attachment.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  VkAttachmentReference color_ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
  VkSubpassDescription subpass = {};
  subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
  subpass.colorAttachmentCount = 1;
  subpass.pColorAttachments = &color_ref;
  VkSubpassDependency deps[2] = {};
  // The presenter's (and the capture's) earlier reads of this image.
  deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
  deps[0].dstSubpass = 0;
  deps[0].srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_TRANSFER_BIT |
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  deps[0].srcAccessMask = 0;
  deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  if (overlay_) {
    // The game's writes (compute, then its release barrier to the fragment
    // stage; or our backdrop blits) before our load + blend.
    deps[0].srcStageMask |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    deps[0].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_TRANSFER_WRITE_BIT;
    deps[0].dstAccessMask |= VK_ACCESS_COLOR_ATTACHMENT_READ_BIT;
  }
  deps[1].srcSubpass = 0;
  deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
  deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  deps[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_TRANSFER_BIT;
  deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
  VkRenderPassCreateInfo rp = {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
  rp.attachmentCount = 1;
  rp.pAttachments = &attachment;
  rp.subpassCount = 1;
  rp.pSubpasses = &subpass;
  rp.dependencyCount = 2;
  rp.pDependencies = deps;
  if (dfn.vkCreateRenderPass(dev, &rp, nullptr, &render_pass_) != VK_SUCCESS) {
    XELOGE("XPS360 ui: render pass failed");
    return false;
  }

  VkDescriptorSetLayoutBinding binding = {};
  binding.binding = 0;
  binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  binding.descriptorCount = 1;
  binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
  VkDescriptorSetLayoutCreateInfo sl = {
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  sl.bindingCount = 1;
  sl.pBindings = &binding;
  if (dfn.vkCreateDescriptorSetLayout(dev, &sl, nullptr, &set_layout_) !=
      VK_SUCCESS) {
    return false;
  }
  VkPushConstantRange push = {VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float) * 2};
  VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 1;
  pl.pSetLayouts = &set_layout_;
  pl.pushConstantRangeCount = 1;
  pl.pPushConstantRanges = &push;
  if (dfn.vkCreatePipelineLayout(dev, &pl, nullptr, &pipeline_layout_) !=
      VK_SUCCESS) {
    return false;
  }
  if (!CreatePipeline()) return false;

  VkSamplerCreateInfo sc = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  sc.magFilter = VK_FILTER_LINEAR;
  sc.minFilter = VK_FILTER_LINEAR;
  sc.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  sc.addressModeU = sc.addressModeV = sc.addressModeW =
      VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sc.maxLod = 0.0f;
  if (dfn.vkCreateSampler(dev, &sc, nullptr, &sampler_) != VK_SUCCESS) {
    return false;
  }
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                             kMaxTextures};
  VkDescriptorPoolCreateInfo dp = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dp.maxSets = kMaxTextures;
  dp.poolSizeCount = 1;
  dp.pPoolSizes = &ps;
  if (dfn.vkCreateDescriptorPool(dev, &dp, nullptr, &descriptor_pool_) !=
      VK_SUCCESS) {
    return false;
  }
  VkCommandPoolCreateInfo cp = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cp.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
  cp.queueFamilyIndex = device_->queue_family_graphics_compute();
  if (device_->properties().timestampPeriod > 0.0f) {
    VkQueryPoolCreateInfo qp = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qp.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qp.queryCount = kSlots * 2;
    if (dfn.vkCreateQueryPool(dev, &qp, nullptr, &query_pool_) != VK_SUCCESS) {
      query_pool_ = VK_NULL_HANDLE;
    }
  }
  for (uint32_t i = 0; i < kSlots; ++i) {
    auto slot = std::make_unique<Slot>();
    if (dfn.vkCreateCommandPool(dev, &cp, nullptr, &slot->command_pool) !=
        VK_SUCCESS) {
      return false;
    }
    VkCommandBufferAllocateInfo ca = {
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ca.commandPool = slot->command_pool;
    ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ca.commandBufferCount = 1;
    if (dfn.vkAllocateCommandBuffers(dev, &ca, &slot->command_buffer) !=
        VK_SUCCESS) {
      return false;
    }
    VkFenceCreateInfo fc = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (dfn.vkCreateFence(dev, &fc, nullptr, &slot->fence) != VK_SUCCESS) {
      return false;
    }
    if (!EnsureVertexCapacity(*slot, 256 * 1024)) return false;
    slots_.push_back(std::move(slot));
  }

  // The text atlas, texture 0.
  int w = 0, h = 0, n = 0;
  uint8_t* px = stbi_load_from_memory(ui_sans::kPng, int(ui_sans::kPngSize),
                                      &w, &h, &n, 4);
  if (!px) {
    XELOGE("XPS360 ui: the text atlas did not decode");
    return false;
  }
  const TextureId atlas = CreateTexture(w, h, px);
  stbi_image_free(px);
  if (atlas != 0) return false;
  // The icon atlas, texture 1 (Fluent UI icons + Kenney's button symbols).
  px = stbi_load_from_memory(icons::kPng, int(icons::kPngSize), &w, &h, &n, 4);
  if (!px) {
    XELOGE("XPS360 ui: the icon atlas did not decode");
    return false;
  }
  const TextureId icon_atlas = CreateTexture(w, h, px);
  stbi_image_free(px);
  if (icon_atlas != kIconAtlas) return false;
  // XPS360 lang: texture 2 is the run-time glyph atlas (glyph_cache.h),
  // made when the first glyph arrives (never for English-only text).
  static_assert(glyphs::kAtlasTexture == 2, "glyph atlas id");
  textures_.push_back(nullptr);
  XELOGI("XPS360 ui: renderer ready (text atlas {}x{}, {} glyphs, GPU timer {})",
         w, h, ui_sans::kGlyphCount, query_pool_ ? "on" : "off");
  return true;
}

bool Renderer::CreatePipeline() {
  return CreatePipelineFor(render_pass_, &pipeline_);  // XPS360 gset
}

bool Renderer::CreatePipelineFor(VkRenderPass render_pass, VkPipeline* out) {
  const auto& dfn = device_->functions();
  const VkDevice dev = device_->device();
  VkShaderModule vs = util::CreateShaderModule(device_, shaders::k_vert,
                                               sizeof(shaders::k_vert));
  VkShaderModule fs = util::CreateShaderModule(device_, shaders::k_frag,
                                               sizeof(shaders::k_frag));
  if (!vs || !fs) {
    XELOGE("XPS360 ui: shader modules failed");
    return false;
  }
  VkPipelineShaderStageCreateInfo stages[2] = {};
  stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
  stages[0].module = vs;
  stages[0].pName = "main";
  stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
  stages[1].module = fs;
  stages[1].pName = "main";
  VkVertexInputBindingDescription vb = {0, sizeof(Vertex),
                                        VK_VERTEX_INPUT_RATE_VERTEX};
  VkVertexInputAttributeDescription va[6] = {
      {0, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, x)},
      {1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, u)},
      {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, lx)},
      {3, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(Vertex, rgba)},
      {4, 0, VK_FORMAT_R32_UINT, offsetof(Vertex, kind)},
      {5, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Vertex, p)},
  };
  VkPipelineVertexInputStateCreateInfo vi = {
      VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  vi.vertexBindingDescriptionCount = 1;
  vi.pVertexBindingDescriptions = &vb;
  vi.vertexAttributeDescriptionCount = 6;
  vi.pVertexAttributeDescriptions = va;
  VkPipelineInputAssemblyStateCreateInfo ia = {
      VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  VkPipelineViewportStateCreateInfo vp = {
      VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  vp.viewportCount = 1;
  vp.scissorCount = 1;
  VkPipelineRasterizationStateCreateInfo rs = {
      VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  rs.polygonMode = VK_POLYGON_MODE_FILL;
  rs.cullMode = VK_CULL_MODE_NONE;
  rs.frontFace = VK_FRONT_FACE_CLOCKWISE;
  rs.lineWidth = 1.0f;
  VkPipelineMultisampleStateCreateInfo ms = {
      VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
  VkPipelineColorBlendAttachmentState ba = {};
  ba.blendEnable = VK_TRUE;
  ba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
  ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
  ba.colorBlendOp = VK_BLEND_OP_ADD;
  ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
  ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
  ba.alphaBlendOp = VK_BLEND_OP_ADD;
  ba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                      VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
  VkPipelineColorBlendStateCreateInfo cb = {
      VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  cb.attachmentCount = 1;
  cb.pAttachments = &ba;
  VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
  VkPipelineDynamicStateCreateInfo ds = {
      VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  ds.dynamicStateCount = 2;
  ds.pDynamicStates = dyn;
  VkGraphicsPipelineCreateInfo gp = {
      VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  gp.stageCount = 2;
  gp.pStages = stages;
  gp.pVertexInputState = &vi;
  gp.pInputAssemblyState = &ia;
  gp.pViewportState = &vp;
  gp.pRasterizationState = &rs;
  gp.pMultisampleState = &ms;
  gp.pColorBlendState = &cb;
  gp.pDynamicState = &ds;
  gp.layout = pipeline_layout_;
  gp.renderPass = render_pass;  // XPS360 gset
  gp.subpass = 0;
  const VkResult r = dfn.vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gp,
                                                   nullptr, out);
  dfn.vkDestroyShaderModule(dev, vs, nullptr);
  dfn.vkDestroyShaderModule(dev, fs, nullptr);
  if (r != VK_SUCCESS) {
    XELOGE("XPS360 ui: pipeline failed ({})", int(r));
    return false;
  }
  return true;
}

bool Renderer::EnsureVertexCapacity(Slot& slot, size_t bytes) {
  if (slot.vertex_capacity >= bytes) return true;
  const auto& dfn = device_->functions();
  const VkDevice dev = device_->device();
  if (slot.vertex_buffer) {
    dfn.vkDestroyBuffer(dev, slot.vertex_buffer, nullptr);
    dfn.vkFreeMemory(dev, slot.vertex_memory, nullptr);
    slot.vertex_buffer = VK_NULL_HANDLE;
    slot.vertex_memory = VK_NULL_HANDLE;
  }
  VkDeviceSize size = 64 * 1024;
  while (size < bytes) size *= 2;
  if (!util::CreateDedicatedAllocationBuffer(
          device_, size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
          util::MemoryPurpose::kUpload, slot.vertex_buffer, slot.vertex_memory,
          &slot.vertex_memory_type, &slot.vertex_memory_size)) {
    XELOGE("XPS360 ui: vertex buffer of {} KiB failed", size >> 10);
    slot.vertex_capacity = 0;
    return false;
  }
  if (dfn.vkMapMemory(dev, slot.vertex_memory, 0, VK_WHOLE_SIZE, 0,
                      &slot.vertex_mapping) != VK_SUCCESS) {
    return false;
  }
  slot.vertex_capacity = size;
  return true;
}

TextureId Renderer::CreateTexture(int width, int height, const uint8_t* rgba) {
  if ((textures_.size() >= kMaxTextures && free_ids_.empty()) || width <= 0 ||
      height <= 0) {
    return kAnyTexture;
  }
  const auto& dfn = device_->functions();
  const VkDevice dev = device_->device();
  auto t = std::make_unique<Texture>();
  t->width = width;
  t->height = height;
  VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ic.imageType = VK_IMAGE_TYPE_2D;
  ic.format = VK_FORMAT_R8G8B8A8_UNORM;
  ic.extent = {uint32_t(width), uint32_t(height), 1};
  ic.mipLevels = 1;
  ic.arrayLayers = 1;
  ic.samples = VK_SAMPLE_COUNT_1_BIT;
  ic.tiling = VK_IMAGE_TILING_OPTIMAL;
  ic.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  ic.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  ic.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (!util::CreateDedicatedAllocationImage(device_, ic,
                                            util::MemoryPurpose::kDeviceLocal,
                                            t->image, t->memory)) {
    return kAnyTexture;
  }
  VkImageViewCreateInfo vc = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vc.image = t->image;
  vc.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vc.format = VK_FORMAT_R8G8B8A8_UNORM;
  vc.subresourceRange = util::InitializeSubresourceRange();
  if (dfn.vkCreateImageView(dev, &vc, nullptr, &t->view) != VK_SUCCESS) {
    dfn.vkDestroyImage(dev, t->image, nullptr);
    dfn.vkFreeMemory(dev, t->memory, nullptr);
    return kAnyTexture;
  }
  VkDescriptorSetAllocateInfo da = {
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  da.descriptorPool = descriptor_pool_;
  da.descriptorSetCount = 1;
  da.pSetLayouts = &set_layout_;
  if (!free_sets_.empty()) {
    t->set = free_sets_.back();  // a freed texture's set, rewritten below
    free_sets_.pop_back();
  } else if (dfn.vkAllocateDescriptorSets(dev, &da, &t->set) != VK_SUCCESS) {
    dfn.vkDestroyImageView(dev, t->view, nullptr);
    dfn.vkDestroyImage(dev, t->image, nullptr);
    dfn.vkFreeMemory(dev, t->memory, nullptr);
    return kAnyTexture;
  }
  VkDescriptorImageInfo ii = {sampler_, t->view,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  w.dstSet = t->set;
  w.dstBinding = 0;
  w.descriptorCount = 1;
  w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  w.pImageInfo = &ii;
  dfn.vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
  t->pixels.assign(rgba, rgba + size_t(width) * height * 4);
  t->up_y1 = height;  // XPS360 lang
  texture_bytes_ += uint64_t(width) * height * 4;
  TextureId id;
  if (!free_ids_.empty()) {
    id = free_ids_.back();
    free_ids_.pop_back();
    textures_[id] = std::move(t);
  } else {
    id = TextureId(textures_.size());
    textures_.push_back(std::move(t));
  }
  pending_uploads_.push_back(id);
  return id;
}

void Renderer::DestroyTexture(TextureId id) {
  if (id == 0 || id >= textures_.size() || !textures_[id]) return;
  pending_destroys_.push_back({id, frame_});
}

void Renderer::ReleaseTextures(bool all) {
  const auto& dfn = device_->functions();
  const VkDevice dev = device_->device();
  for (size_t i = 0; i < pending_destroys_.size();) {
    const auto [id, when] = pending_destroys_[i];
    if (!all && when + kSlots > frame_) {
      ++i;
      continue;
    }
    if (auto& t = textures_[id]) {
      if (!t->external) {  // XPS360 olay: not ours to destroy
        texture_bytes_ -= uint64_t(t->width) * t->height * 4;
        dfn.vkDestroyImageView(dev, t->view, nullptr);
        dfn.vkDestroyImage(dev, t->image, nullptr);
        dfn.vkFreeMemory(dev, t->memory, nullptr);
      }
      free_sets_.push_back(t->set);
      t.reset();
      free_ids_.push_back(id);
    }
    pending_destroys_[i] = pending_destroys_.back();
    pending_destroys_.pop_back();
  }
}

VkFramebuffer Renderer::FramebufferFor(VkImageView view, uint64_t version,
                                       uint32_t width, uint32_t height,
                                       VkRenderPass pass) {
  if (!pass) pass = render_pass_;  // XPS360 olay: or the layer's pass
  for (const Framebuffer& fb : framebuffers_) {
    if (fb.view == view && fb.version == version && fb.width == width &&
        fb.height == height && fb.pass == pass) {
      return fb.framebuffer;
    }
  }
  const auto& dfn = device_->functions();
  const VkDevice dev = device_->device();
  if (framebuffers_.size() >= 10) {  // XPS360 olay: + the layers (was 6)
    // A new guest-output image set (resize): nothing old may still be in use.
    WaitAllSlots();
    for (auto& fb : framebuffers_) {
      dfn.vkDestroyFramebuffer(dev, fb.framebuffer, nullptr);
    }
    framebuffers_.clear();
  }
  VkFramebufferCreateInfo fc = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
  fc.renderPass = pass;
  fc.attachmentCount = 1;
  fc.pAttachments = &view;
  fc.width = width;
  fc.height = height;
  fc.layers = 1;
  VkFramebuffer framebuffer;
  if (dfn.vkCreateFramebuffer(dev, &fc, nullptr, &framebuffer) != VK_SUCCESS) {
    return VK_NULL_HANDLE;
  }
  framebuffers_.push_back({view, version, width, height, framebuffer, pass});
  return framebuffer;
}

void Renderer::WaitAllSlots() {
  const auto& dfn = device_->functions();
  for (auto& slot : slots_) {
    if (slot->submitted) {
      dfn.vkWaitForFences(device_->device(), 1, &slot->fence, VK_TRUE,
                          UINT64_MAX);
    }
  }
}

bool Renderer::Render(VkImage image, VkImageView view, uint64_t image_version,
                      uint32_t width, uint32_t height, const DrawList& list) {
  if (!Record(image, view, image_version, width, height, list)) return false;
  return Submit();
}

// ui4: the backdrop chain - level 0 is half the frame, each next one half
// again, down to <= 160 px wide. The last level is a texture (frosted glass).
bool Renderer::EnsureBackdrop(uint32_t width, uint32_t height) {
  if (!levels_.empty() && backdrop_src_w_ == width && backdrop_src_h_ == height) {
    return true;
  }
  const auto& dfn = device_->functions();
  const VkDevice dev = device_->device();
  WaitAllSlots();
  for (auto& l : levels_) {
    if (l.image) dfn.vkDestroyImage(dev, l.image, nullptr);
    if (l.memory) dfn.vkFreeMemory(dev, l.memory, nullptr);
  }
  levels_.clear();
  backdrop_ready_ = false;
  uint32_t w = width, h = height;
  do {
    w = std::max(1u, w / 2);
    h = std::max(1u, h / 2);
    Level l;
    l.w = w;
    l.h = h;
    VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ic.imageType = VK_IMAGE_TYPE_2D;
    ic.format = VK_FORMAT_R8G8B8A8_UNORM;
    ic.extent = {w, h, 1};
    ic.mipLevels = 1;
    ic.arrayLayers = 1;
    ic.samples = VK_SAMPLE_COUNT_1_BIT;
    ic.tiling = VK_IMAGE_TILING_OPTIMAL;
    ic.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ic.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ic.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (!util::CreateDedicatedAllocationImage(device_, ic,
                                              util::MemoryPurpose::kDeviceLocal,
                                              l.image, l.memory)) {
      XELOGE("XPS360 ui: backdrop level {}x{} failed", w, h);
      levels_.push_back(l);
      return false;
    }
    levels_.push_back(l);
  } while (w > 160 && levels_.size() < 8);  // ~160 px: a strong frost
  // The last level as a texture: own view + descriptor set, image owned here.
  const Level& last = levels_.back();
  if (backdrop_id_ == kAnyTexture) {
    auto t = std::make_unique<Texture>();
    VkDescriptorSetAllocateInfo da = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    da.descriptorPool = descriptor_pool_;
    da.descriptorSetCount = 1;
    da.pSetLayouts = &set_layout_;
    if (dfn.vkAllocateDescriptorSets(dev, &da, &t->set) != VK_SUCCESS) {
      return false;
    }
    backdrop_id_ = TextureId(textures_.size());
    textures_.push_back(std::move(t));
  }
  Texture& t = *textures_[backdrop_id_];
  if (t.view) dfn.vkDestroyImageView(dev, t.view, nullptr);
  t.view = VK_NULL_HANDLE;
  t.width = int(last.w);
  t.height = int(last.h);
  VkImageViewCreateInfo vc = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vc.image = last.image;
  vc.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vc.format = VK_FORMAT_R8G8B8A8_UNORM;
  vc.subresourceRange = util::InitializeSubresourceRange();
  if (dfn.vkCreateImageView(dev, &vc, nullptr, &t.view) != VK_SUCCESS) {
    return false;
  }
  VkDescriptorImageInfo ii = {sampler_, t.view,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet wr = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  wr.dstSet = t.set;
  wr.dstBinding = 0;
  wr.descriptorCount = 1;
  wr.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  wr.pImageInfo = &ii;
  dfn.vkUpdateDescriptorSets(dev, 1, &wr, 0, nullptr);
  backdrop_src_w_ = width;
  backdrop_src_h_ = height;
  backdrop_w_ = int(last.w);
  backdrop_h_ = int(last.h);
  uint64_t bytes = 0;
  for (const Level& l : levels_) bytes += uint64_t(l.w) * l.h * 4;
  XELOGI("XPS360 ui: backdrop chain {} levels from {}x{} to {}x{} ({} KiB)",
         levels_.size(), width, height, last.w, last.h, bytes >> 10);
  return true;
}

void Renderer::RecordBackdrop(VkCommandBuffer cmd, VkImage image) {
  const auto& dfn = device_->functions();
  auto barrier = [&](VkImage img, VkImageLayout from, VkImageLayout to,
                     VkAccessFlags src_access, VkAccessFlags dst_access,
                     VkPipelineStageFlags src_stage,
                     VkPipelineStageFlags dst_stage) {
    VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = util::InitializeSubresourceRange();
    dfn.vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0,
                             nullptr, 1, &b);
  };
  // The game's frame: from the presenter's layout to a copy source.
  barrier(image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
          VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
          VK_ACCESS_TRANSFER_READ_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
              VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
              VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT);
  VkImage src = image;
  uint32_t sw = backdrop_src_w_, sh = backdrop_src_h_;
  for (size_t i = 0; i < levels_.size(); ++i) {
    const Level& l = levels_[i];
    // Last frame's reads of it (as a copy source or a texture) are done.
    barrier(l.image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkImageBlit blit = {};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[1] = {int32_t(sw), int32_t(sh), 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[1] = {int32_t(l.w), int32_t(l.h), 1};
    dfn.vkCmdBlitImage(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, l.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit,
                       VK_FILTER_LINEAR);
    const bool last = i + 1 == levels_.size();
    barrier(l.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            last ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                 : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            last ? VK_ACCESS_SHADER_READ_BIT : VK_ACCESS_TRANSFER_READ_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            last ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
                 : VK_PIPELINE_STAGE_TRANSFER_BIT);
    src = l.image;
    sw = l.w;
    sh = l.h;
  }
  // The game's frame back to the presenter's layout (our pass loads it).
  barrier(image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
              VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
  backdrop_ready_ = true;
}

// XPS360 xbla: the whole frame, same size and format as the guest output
// (A2B10G10R10), as a texture of its own (image owned here, like the
// backdrop's).
bool Renderer::EnsureFrameCopy(uint32_t width, uint32_t height) {
  if (frame_copy_.image && frame_copy_.w == width && frame_copy_.h == height) {
    return true;
  }
  const auto& dfn = device_->functions();
  const VkDevice dev = device_->device();
  WaitAllSlots();
  frame_ready_ = false;
  if (frame_copy_.image) dfn.vkDestroyImage(dev, frame_copy_.image, nullptr);
  if (frame_copy_.memory) dfn.vkFreeMemory(dev, frame_copy_.memory, nullptr);
  frame_copy_ = Level();
  VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ic.imageType = VK_IMAGE_TYPE_2D;
  ic.format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
  ic.extent = {width, height, 1};
  ic.mipLevels = 1;
  ic.arrayLayers = 1;
  ic.samples = VK_SAMPLE_COUNT_1_BIT;
  ic.tiling = VK_IMAGE_TILING_OPTIMAL;
  ic.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  ic.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  ic.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (!util::CreateDedicatedAllocationImage(device_, ic,
                                            util::MemoryPurpose::kDeviceLocal,
                                            frame_copy_.image, frame_copy_.memory)) {
    XELOGE("XPS360 xbla: frame copy {}x{} failed", width, height);
    frame_copy_ = Level();
    return false;
  }
  frame_copy_.w = width;
  frame_copy_.h = height;
  if (frame_id_ == kAnyTexture) {
    auto t = std::make_unique<Texture>();
    VkDescriptorSetAllocateInfo da = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    da.descriptorPool = descriptor_pool_;
    da.descriptorSetCount = 1;
    da.pSetLayouts = &set_layout_;
    if (dfn.vkAllocateDescriptorSets(dev, &da, &t->set) != VK_SUCCESS) {
      return false;
    }
    frame_id_ = TextureId(textures_.size());
    textures_.push_back(std::move(t));
  }
  Texture& t = *textures_[frame_id_];
  if (t.view) dfn.vkDestroyImageView(dev, t.view, nullptr);
  t.view = VK_NULL_HANDLE;
  t.width = int(width);
  t.height = int(height);
  VkImageViewCreateInfo vc = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vc.image = frame_copy_.image;
  vc.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vc.format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
  vc.subresourceRange = util::InitializeSubresourceRange();
  if (dfn.vkCreateImageView(dev, &vc, nullptr, &t.view) != VK_SUCCESS) {
    return false;
  }
  VkDescriptorImageInfo ii = {sampler_, t.view,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet wr = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  wr.dstSet = t.set;
  wr.dstBinding = 0;
  wr.descriptorCount = 1;
  wr.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  wr.pImageInfo = &ii;
  dfn.vkUpdateDescriptorSets(dev, 1, &wr, 0, nullptr);
  XELOGI("XPS360 xbla: overlay frame copy {}x{} ({} KiB)", width, height,
         (uint64_t(width) * height * 4) >> 10);
  return true;
}

void Renderer::RecordFrameCopy(VkCommandBuffer cmd, VkImage image) {
  const auto& dfn = device_->functions();
  auto barrier = [&](VkImage img, VkImageLayout from, VkImageLayout to,
                     VkAccessFlags src_access, VkAccessFlags dst_access,
                     VkPipelineStageFlags src_stage,
                     VkPipelineStageFlags dst_stage) {
    VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = util::InitializeSubresourceRange();
    dfn.vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0,
                             nullptr, 1, &b);
  };
  barrier(image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
          VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
          VK_ACCESS_TRANSFER_READ_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
              VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
              VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT);
  // Last frame's reads of the copy (as a texture) are done.
  barrier(frame_copy_.image, VK_IMAGE_LAYOUT_UNDEFINED,
          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT);
  VkImageCopy region = {};
  region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.extent = {frame_copy_.w, frame_copy_.h, 1};
  dfn.vkCmdCopyImage(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     frame_copy_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                     &region);
  barrier(frame_copy_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
  barrier(image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
              VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
  frame_ready_ = true;
}

bool Renderer::Record(VkImage image, VkImageView view, uint64_t image_version,
                      uint32_t width, uint32_t height, const DrawList& list,
                      bool snapshot, bool copy_frame, const LayerTarget* layer) {
  const auto& dfn = device_->functions();
  // XPS360 olay: into the overlay's own layer (its pass, size and pipeline).
  if (layer && !(overlay_ && EnsureLayerPass())) return false;
  const VkDevice dev = device_->device();
  const uint32_t slot_index = uint32_t(frame_ % kSlots);
  Slot& slot = *slots_[slot_index];
  if (slot.submitted) {
    dfn.vkWaitForFences(dev, 1, &slot.fence, VK_TRUE, UINT64_MAX);
    dfn.vkResetFences(dev, 1, &slot.fence);
    slot.submitted = false;
    if (slot.timed && query_pool_) {
      uint64_t ts[2] = {};
      if (dfn.vkGetQueryPoolResults(dev, query_pool_, slot_index * 2, 2,
                                    sizeof(ts), ts, sizeof(uint64_t),
                                    VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
          ts[1] >= ts[0]) {
        gpu_ms_ = float(double(ts[1] - ts[0]) *
                        device_->properties().timestampPeriod * 1e-6);
      }
    }
    for (auto& s : slot.staging) {
      dfn.vkDestroyBuffer(dev, s.buffer, nullptr);
      dfn.vkFreeMemory(dev, s.memory, nullptr);
    }
    slot.staging.clear();
  }
  ReleaseTextures(false);
  SyncGlyphs();  // XPS360 lang
  const bool backdrop =
      overlay_ && snapshot && image != VK_NULL_HANDLE && EnsureBackdrop(width, height);
  const bool frame_copy = overlay_ && copy_frame && image != VK_NULL_HANDLE &&
                          EnsureFrameCopy(width, height);  // XPS360 xbla
  const size_t vbytes = list.vertices.size() * sizeof(Vertex);
  if (!EnsureVertexCapacity(slot, std::max<size_t>(vbytes, 1))) return false;
  if (vbytes) {
    std::memcpy(slot.vertex_mapping, list.vertices.data(), vbytes);
    util::FlushMappedMemoryRange(device_, slot.vertex_memory,
                                 slot.vertex_memory_type, 0,
                                 slot.vertex_memory_size, vbytes);
  }
  const uint32_t tw = layer ? layer->width : width;   // XPS360 olay: the target
  const uint32_t th = layer ? layer->height : height;
  VkFramebuffer framebuffer =
      layer ? FramebufferFor(layer->view, layer->version, tw, th, layer_pass_)
            : FramebufferFor(view, image_version, width, height);
  if (!framebuffer) return false;

  VkCommandBuffer cmd = slot.command_buffer;
  dfn.vkResetCommandPool(dev, slot.command_pool, 0);
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  dfn.vkBeginCommandBuffer(cmd, &bi);
  slot.timed = query_pool_ != VK_NULL_HANDLE;
  if (slot.timed) {
    dfn.vkCmdResetQueryPool(cmd, query_pool_, slot_index * 2, 2);
    dfn.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool_,
                            slot_index * 2);
  }

  RecordUploads(cmd, slot);  // XPS360 gset: shared with UploadNow

  // XPS360 xbla: the game's frame, whole, for the overlay's own repaints.
  if (frame_copy) RecordFrameCopy(cmd, image);
  // XPS360 pqlive: a repaint while the game is paused: the picture options
  // changed in the Guide are run again on that frame (no-op otherwise).
  if (overlay_ && !copy_frame && frame_ready_ && frame_copy_.image) {
    ::xps360::pq::RecordHeld(cmd, frame_copy_.image, frame_copy_.w,
                             frame_copy_.h);
  }
  // ui4: the game's frame, small, for the frosted backdrop.
  if (backdrop) RecordBackdrop(cmd, image);

  VkClearValue clear = {};
  clear.color.float32[3] = layer ? 0.0f : 1.0f;  // XPS360 olay: transparent
  VkRenderPassBeginInfo rb = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
  rb.renderPass = layer ? layer_pass_ : render_pass_;
  rb.framebuffer = framebuffer;
  rb.renderArea.extent = {tw, th};
  rb.clearValueCount = 1;
  rb.pClearValues = &clear;
  dfn.vkCmdBeginRenderPass(cmd, &rb, VK_SUBPASS_CONTENTS_INLINE);
  VkViewport viewport = {0.0f, 0.0f, float(tw), float(th), 0.0f, 1.0f};
  dfn.vkCmdSetViewport(cmd, 0, 1, &viewport);
  VkRect2D scissor = {{0, 0}, {tw, th}};
  dfn.vkCmdSetScissor(cmd, 0, 1, &scissor);
  dfn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                        layer ? layer_pipeline_ : pipeline_);
  const float inv_size[2] = {1.0f / float(tw), 1.0f / float(th)};
  dfn.vkCmdPushConstants(cmd, pipeline_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0,
                         sizeof(inv_size), inv_size);
  VkDeviceSize offset = 0;
  dfn.vkCmdBindVertexBuffers(cmd, 0, 1, &slot.vertex_buffer, &offset);
  draws_ = 0;
  TextureId bound = kAnyTexture;
  for (const Batch& b : list.batches) {
    if (!b.count) continue;
    TextureId want = b.texture == kAnyTexture ? 0 : b.texture;
    if (want >= textures_.size() || !textures_[want]) want = 0;
    if (want == backdrop_id_ && !backdrop_ready_) continue;  // ui4
    if (want == frame_id_ && !frame_ready_) continue;        // XPS360 xbla
    if (want != bound) {
      dfn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  pipeline_layout_, 0, 1, &textures_[want]->set,
                                  0, nullptr);
      bound = want;
    }
    dfn.vkCmdDraw(cmd, b.count, 1, b.first, 0);
    ++draws_;
  }
  dfn.vkCmdEndRenderPass(cmd);
  if (slot.timed) {
    dfn.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                            query_pool_, slot_index * 2 + 1);
  }
  dfn.vkEndCommandBuffer(cmd);
  recorded_ = true;
  recorded_slot_ = slot_index;
  return true;
}

// XPS360 gset: texture uploads (new icons, the atlases): staging -> image.
void Renderer::RecordUploads(VkCommandBuffer cmd, Slot& slot) {
  const auto& dfn = device_->functions();
  const VkDevice dev = device_->device();
  for (TextureId id : pending_uploads_) {
    if (id >= textures_.size() || !textures_[id] ||
        textures_[id]->pixels.empty()) {
      continue;  // destroyed before its upload
    }
    Texture& t = *textures_[id];
    const VkDeviceSize bytes = t.pixels.size();
    // XPS360 lang: an in-place update waits for the frames reading it.
    const bool keep = t.initialized;
    Slot::Staging st = {};
    VkDeviceSize mem_size = 0;
    uint32_t mem_type = 0;
    if (!util::CreateDedicatedAllocationBuffer(
            device_, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            util::MemoryPurpose::kUpload, st.buffer, st.memory, &mem_type,
            &mem_size)) {
      XELOGE("XPS360 ui: texture staging of {} KiB failed", bytes >> 10);
      continue;
    }
    void* map = nullptr;
    if (dfn.vkMapMemory(dev, st.memory, 0, VK_WHOLE_SIZE, 0, &map) == VK_SUCCESS) {
      std::memcpy(map, t.pixels.data(), size_t(bytes));
      util::FlushMappedMemoryRange(device_, st.memory, mem_type, 0, mem_size,
                                   bytes);
      dfn.vkUnmapMemory(dev, st.memory);
    }
    VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = keep ? VK_ACCESS_SHADER_READ_BIT : 0;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.oldLayout = keep ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = t.image;
    b.subresourceRange = util::InitializeSubresourceRange();
    dfn.vkCmdPipelineBarrier(cmd,
                             keep ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT
                                  : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &b);
    VkBufferImageCopy region = {};
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.layerCount = 1;
    region.imageOffset = {0, t.up_y0, 0};
    region.imageExtent = {uint32_t(t.width), uint32_t(t.up_y1 - t.up_y0), 1};
    dfn.vkCmdCopyBufferToImage(cmd, st.buffer, t.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    dfn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0,
                             nullptr, 0, nullptr, 1, &b);
    slot.staging.push_back(st);
    std::vector<uint8_t>().swap(t.pixels);
    t.initialized = true;  // XPS360 lang
  }
  pending_uploads_.clear();
}

// XPS360 gset: the atlases (and any texture made so far) uploaded now, on
// this thread, so DrawInPass never needs a transfer inside a render pass.
bool Renderer::UploadNow() {
  SyncGlyphs();  // XPS360 lang
  if (pending_uploads_.empty()) return true;
  const auto& dfn = device_->functions();
  const VkDevice dev = device_->device();
  const uint32_t slot_index = uint32_t(frame_ % kSlots);
  Slot& slot = *slots_[slot_index];
  if (slot.submitted) {
    dfn.vkWaitForFences(dev, 1, &slot.fence, VK_TRUE, UINT64_MAX);
    dfn.vkResetFences(dev, 1, &slot.fence);
    slot.submitted = false;
  }
  for (auto& s : slot.staging) {
    dfn.vkDestroyBuffer(dev, s.buffer, nullptr);
    dfn.vkFreeMemory(dev, s.memory, nullptr);
  }
  slot.staging.clear();
  VkCommandBuffer cmd = slot.command_buffer;
  dfn.vkResetCommandPool(dev, slot.command_pool, 0);
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  dfn.vkBeginCommandBuffer(cmd, &bi);
  RecordUploads(cmd, slot);
  dfn.vkEndCommandBuffer(cmd);
  VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd;
  VkResult r;
  {
    VulkanDevice::Queue::Acquisition queue =
        device_->AcquireQueue(device_->queue_family_graphics_compute(), 0);
    r = device_->SubmitAndUpdateLost(queue.queue(), 1, &si, slot.fence);
  }
  if (r != VK_SUCCESS) {
    XELOGE("XPS360 gset: overlay upload submit failed ({})", int(r));
    return false;
  }
  dfn.vkWaitForFences(dev, 1, &slot.fence, VK_TRUE, UINT64_MAX);
  dfn.vkResetFences(dev, 1, &slot.fence);
  for (auto& s : slot.staging) {
    dfn.vkDestroyBuffer(dev, s.buffer, nullptr);
    dfn.vkFreeMemory(dev, s.memory, nullptr);
  }
  slot.staging.clear();
  return true;
}

void Renderer::HudPrepare(VkCommandBuffer cmd, uint64_t ring) {
  const auto& dfn = device_->functions();
  const VkDevice dev = device_->device();
  if (!hud_query_pool_ && device_->properties().timestampPeriod > 0.0f) {
    VkQueryPoolCreateInfo qp = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qp.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qp.queryCount = kHudRing * 2;
    if (dfn.vkCreateQueryPool(dev, &qp, nullptr, &hud_query_pool_) != VK_SUCCESS) {
      hud_query_pool_ = VK_NULL_HANDLE;
    }
  }
  if (!hud_query_pool_) return;
  const uint32_t i = uint32_t(ring % kHudRing);
  HudBuffer& b = hud_buffers_[i];
  if (b.timed) {
    // This slot's last use was kHudRing paints ago: finished (the presenter
    // keeps at most 3 in flight). Not ready = skipped, never waited for.
    uint64_t ts[2] = {};
    if (dfn.vkGetQueryPoolResults(dev, hud_query_pool_, i * 2, 2, sizeof(ts), ts,
                                  sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) ==
            VK_SUCCESS &&
        ts[1] >= ts[0]) {
      hud_gpu_ms_ = float(double(ts[1] - ts[0]) *
                          device_->properties().timestampPeriod * 1e-6);
    }
    b.timed = false;
  }
  dfn.vkCmdResetQueryPool(cmd, hud_query_pool_, i * 2, 2);
}

bool Renderer::DrawInPass(VkCommandBuffer cmd, VkRenderPass pass, uint32_t width,
                          uint32_t height, const DrawList& list, uint64_t ring) {
  if (!pending_uploads_.empty() || list.vertices.empty() || !pass) return false;
  const auto& dfn = device_->functions();
  const VkDevice dev = device_->device();
  if (pass != hud_pass_) {
    if (hud_pipeline_) hud_retired_.push_back(hud_pipeline_);  // maybe in flight
    hud_pipeline_ = VK_NULL_HANDLE;
    hud_pass_ = pass;
    if (!CreatePipelineFor(pass, &hud_pipeline_)) {
      hud_pipeline_ = VK_NULL_HANDLE;
      return false;
    }
    XELOGI("XPS360 gset: overlay pipeline for the swapchain pass ({}x{})", width,
           height);
  }
  if (!hud_pipeline_) return false;
  const uint32_t i = uint32_t(ring % kHudRing);
  HudBuffer& b = hud_buffers_[i];
  const size_t vbytes = list.vertices.size() * sizeof(Vertex);
  if (b.capacity < vbytes) {
    // Its last use was kHudRing paints ago (finished): safe to replace.
    if (b.buffer) {
      dfn.vkDestroyBuffer(dev, b.buffer, nullptr);
      dfn.vkFreeMemory(dev, b.memory, nullptr);
      b.buffer = VK_NULL_HANDLE;
      b.memory = VK_NULL_HANDLE;
    }
    VkDeviceSize size = 64 * 1024;
    while (size < vbytes) size *= 2;
    if (!util::CreateDedicatedAllocationBuffer(
            device_, size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            util::MemoryPurpose::kUpload, b.buffer, b.memory, &b.memory_type,
            &b.memory_size) ||
        dfn.vkMapMemory(dev, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapping) !=
            VK_SUCCESS) {
      XELOGE("XPS360 gset: overlay vertex buffer failed");
      b.capacity = 0;
      return false;
    }
    b.capacity = size;
  }
  std::memcpy(b.mapping, list.vertices.data(), vbytes);
  util::FlushMappedMemoryRange(device_, b.memory, b.memory_type, 0, b.memory_size,
                               vbytes);
  if (hud_query_pool_) {
    dfn.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                            hud_query_pool_, i * 2);
  }
  VkViewport viewport = {0.0f, 0.0f, float(width), float(height), 0.0f, 1.0f};
  dfn.vkCmdSetViewport(cmd, 0, 1, &viewport);
  VkRect2D scissor = {{0, 0}, {width, height}};
  dfn.vkCmdSetScissor(cmd, 0, 1, &scissor);
  dfn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, hud_pipeline_);
  const float inv_size[2] = {1.0f / float(width), 1.0f / float(height)};
  dfn.vkCmdPushConstants(cmd, pipeline_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0,
                         sizeof(inv_size), inv_size);
  VkDeviceSize offset = 0;
  dfn.vkCmdBindVertexBuffers(cmd, 0, 1, &b.buffer, &offset);
  TextureId bound = kAnyTexture;
  for (const Batch& batch : list.batches) {
    if (!batch.count) continue;
    TextureId want = batch.texture == kAnyTexture ? 0 : batch.texture;
    if (want >= textures_.size() || !textures_[want] || !textures_[want]->set) {
      want = 0;
    }
    if (want == backdrop_id_ || want == frame_id_) continue;
    if (want != bound) {
      dfn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  pipeline_layout_, 0, 1, &textures_[want]->set,
                                  0, nullptr);
      bound = want;
    }
    dfn.vkCmdDraw(cmd, batch.count, 1, batch.first, 0);
  }
  if (hud_query_pool_) {
    dfn.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                            hud_query_pool_, i * 2 + 1);
    b.timed = true;
  }
  return true;
}

// XPS360 lang: the glyph atlas rows that changed since this renderer last
// looked, queued as an upload (the first time: the whole atlas).
void Renderer::SyncGlyphs() {
  int y0 = 0, y1 = 0;
  uint64_t now = 0;
  if (!glyphs::Changes(glyph_version_, &y0, &y1, &now)) {
    glyph_version_ = now;
    return;
  }
  const TextureId id = glyphs::kAtlasTexture;
  if (id >= textures_.size()) return;
  if (!textures_[id] && !CreateGlyphTexture()) {
    glyph_version_ = now;  // no atlas: the glyphs stay invisible
    return;
  }
  Texture& t = *textures_[id];
  if (!t.initialized) {
    y0 = 0;
    y1 = t.height;
  }
  if (!t.pixels.empty()) {
    // An upload still queued: widen it.
    y0 = std::min(y0, t.up_y0);
    y1 = std::max(y1, t.up_y1);
  }
  t.pixels.resize(size_t(y1 - y0) * size_t(t.width));
  glyphs::CopyRows(y0, y1, t.pixels.data());
  t.up_y0 = y0;
  t.up_y1 = y1;
  if (std::find(pending_uploads_.begin(), pending_uploads_.end(), id) ==
      pending_uploads_.end()) {
    pending_uploads_.push_back(id);
  }
  glyph_version_ = now;
}

bool Renderer::GlyphsStale() const { return glyphs::Version() != glyph_version_; }

bool Renderer::CreateGlyphTexture() {
  const auto& dfn = device_->functions();
  const VkDevice dev = device_->device();
  auto t = std::make_unique<Texture>();
  t->width = glyphs::kAtlasWidth;
  t->height = glyphs::kAtlasHeight;
  t->bytes_per_pixel = 1;
  VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ic.imageType = VK_IMAGE_TYPE_2D;
  ic.format = VK_FORMAT_R8_UNORM;
  ic.extent = {uint32_t(t->width), uint32_t(t->height), 1};
  ic.mipLevels = 1;
  ic.arrayLayers = 1;
  ic.samples = VK_SAMPLE_COUNT_1_BIT;
  ic.tiling = VK_IMAGE_TILING_OPTIMAL;
  ic.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  ic.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  ic.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (!util::CreateDedicatedAllocationImage(device_, ic,
                                            util::MemoryPurpose::kDeviceLocal,
                                            t->image, t->memory)) {
    XELOGE("XPS360 lang: glyph atlas image failed");
    return false;
  }
  VkImageViewCreateInfo vc = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vc.image = t->image;
  vc.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vc.format = VK_FORMAT_R8_UNORM;
  // The text shader takes the median of r, g, b: a one-channel distance
  // field read as r, r, r.
  vc.components = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R,
                   VK_COMPONENT_SWIZZLE_ONE};
  vc.subresourceRange = util::InitializeSubresourceRange();
  VkDescriptorSetAllocateInfo da = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  da.descriptorPool = descriptor_pool_;
  da.descriptorSetCount = 1;
  da.pSetLayouts = &set_layout_;
  if (dfn.vkCreateImageView(dev, &vc, nullptr, &t->view) != VK_SUCCESS ||
      dfn.vkAllocateDescriptorSets(dev, &da, &t->set) != VK_SUCCESS) {
    if (t->view) dfn.vkDestroyImageView(dev, t->view, nullptr);
    dfn.vkDestroyImage(dev, t->image, nullptr);
    dfn.vkFreeMemory(dev, t->memory, nullptr);
    XELOGE("XPS360 lang: glyph atlas view / set failed");
    return false;
  }
  VkDescriptorImageInfo ii = {sampler_, t->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  w.dstSet = t->set;
  w.dstBinding = 0;
  w.descriptorCount = 1;
  w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  w.pImageInfo = &ii;
  dfn.vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
  texture_bytes_ += uint64_t(t->width) * t->height;
  textures_[glyphs::kAtlasTexture] = std::move(t);
  XELOGI("XPS360 lang: glyph atlas {}x{} made", glyphs::kAtlasWidth, glyphs::kAtlasHeight);
  return true;
}

bool Renderer::Submit() {
  if (!recorded_) return false;
  recorded_ = false;
  Slot& slot = *slots_[recorded_slot_];
  VkCommandBuffer cmd = slot.command_buffer;
  VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd;
  VkResult r;
  {
    // The refresher must use graphics/compute queue 0 (VulkanPresenter).
    VulkanDevice::Queue::Acquisition queue =
        device_->AcquireQueue(device_->queue_family_graphics_compute(), 0);
    r = device_->SubmitAndUpdateLost(queue.queue(), 1, &si, slot.fence);
  }
  if (r != VK_SUCCESS) {
    XELOGE("XPS360 ui: submit failed ({})", int(r));
    return false;
  }
  slot.submitted = true;
  ++frame_;
  return true;
}

// XPS360 olay: the in-game overlay's own layer - an RGBA8 render pass that
// starts transparent and leaves the image for the presenter's paint to sample
// (SHADER_READ_ONLY), and the UI pipeline for it. Made on first use.
bool Renderer::EnsureLayerPass() {
  if (layer_pipeline_) return true;
  const auto& dfn = device_->functions();
  const VkDevice dev = device_->device();
  if (!layer_pass_) {
    VkAttachmentDescription a = {};
    a.format = VK_FORMAT_R8G8B8A8_UNORM;
    a.samples = VK_SAMPLE_COUNT_1_BIT;
    a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    a.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    a.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkAttachmentReference ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sp = {};
    sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sp.colorAttachmentCount = 1;
    sp.pColorAttachments = &ref;
    VkSubpassDependency d[2] = {};
    // The paint's earlier reads of this layer, then its next reads of ours.
    d[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    d[0].dstSubpass = 0;
    d[0].srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    d[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    d[0].srcAccessMask = 0;
    d[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    d[1].srcSubpass = 0;
    d[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    d[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    d[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    d[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    d[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    VkRenderPassCreateInfo rp = {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rp.attachmentCount = 1;
    rp.pAttachments = &a;
    rp.subpassCount = 1;
    rp.pSubpasses = &sp;
    rp.dependencyCount = 2;
    rp.pDependencies = d;
    if (dfn.vkCreateRenderPass(dev, &rp, nullptr, &layer_pass_) != VK_SUCCESS) {
      XELOGE("XPS360 olay: layer render pass failed");
      layer_pass_ = VK_NULL_HANDLE;
      return false;
    }
  }
  if (!CreatePipelineFor(layer_pass_, &layer_pipeline_)) {
    XELOGE("XPS360 olay: layer pipeline failed");
    layer_pipeline_ = VK_NULL_HANDLE;
    return false;
  }
  XELOGI("XPS360 olay: overlay layer pass ready");
  return true;
}

TextureId Renderer::AddExternalTexture(VkImageView view, int width, int height) {
  if (!view || (textures_.size() >= kMaxTextures && free_ids_.empty())) {
    return kAnyTexture;
  }
  const auto& dfn = device_->functions();
  const VkDevice dev = device_->device();
  auto t = std::make_unique<Texture>();
  t->width = width;
  t->height = height;
  t->view = view;
  t->external = true;
  t->initialized = true;
  if (!free_sets_.empty()) {
    t->set = free_sets_.back();
    free_sets_.pop_back();
  } else {
    VkDescriptorSetAllocateInfo da = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    da.descriptorPool = descriptor_pool_;
    da.descriptorSetCount = 1;
    da.pSetLayouts = &set_layout_;
    if (dfn.vkAllocateDescriptorSets(dev, &da, &t->set) != VK_SUCCESS) {
      return kAnyTexture;
    }
  }
  VkDescriptorImageInfo ii = {sampler_, view,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  w.dstSet = t->set;
  w.dstBinding = 0;
  w.descriptorCount = 1;
  w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  w.pImageInfo = &ii;
  dfn.vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
  TextureId id;
  if (!free_ids_.empty()) {
    id = free_ids_.back();
    free_ids_.pop_back();
    textures_[id] = std::move(t);
  } else {
    id = TextureId(textures_.size());
    textures_.push_back(std::move(t));
  }
  return id;
}

}  // namespace xps360::xui
