// XPS360 GPL: VK_EXT_graphics_pipeline_library fast links (ps5_gpl, default
// OFF - new features land off). Included at the end of
// vulkan_pipeline_cache.cc inside namespace xe::gpu::vulkan (patch section
// "gpl"); the cvars are defined at file scope by the same section.
//
// Why: with the ubershader off (2026-11-20), a draw whose pipeline is new is
// late-bound (7s) and its submission waits for the driver to compile the
// whole VS+PS pipeline (Halo 3 fresh: 302 compiles at ~142 ms, 61
// submissions waited 14.3 s, longest 1.5 s). Most new pipelines reuse a
// vertex or pixel shader an earlier pipeline already compiled; GPL compiles
// each part once and links new combinations in about a millisecond, the way
// DXVK does it:
//  - four library parts per pipeline, each keyed by exactly what goes into
//    it: vertex input interface (topology, primitive restart), pre-
//    rasterization (VS [+ GS] module + translation, viewport, rasterization
//    state, layout, render target formats), fragment shader (PS module +
//    translation, depth / stencil, multisample, layout, formats), fragment
//    output (blend attachments, multisample, formats);
//  - each part built once (other threads wait for it), with the
//    VkPipelineCache (P2 file) so the next launch gets it back from disk;
//  - the draw's pipeline = a fast link of the four parts (no
//    VK_PIPELINE_CREATE_LINK_TIME_OPTIMIZATION_BIT_EXT, no cache);
//  - the optimized monolithic pipeline is compiled by the 5n optimizer
//    thread (lowest priority, into the VkPipelineCache) and swapped in with a
//    compare-exchange; the fast one is destroyed after its submission;
//  - a pipeline the VkPipelineCache already has (replay, second launch) is
//    taken from it directly (FAIL_ON_PIPELINE_COMPILE_REQUIRED probe);
//  - prefetch: when a pipeline is queued with both shaders translated (7s
//    translates them at the draw), "Vulkan Pipeline GPL" threads start its
//    fragment and pre-rasterization parts at once, before a creation thread
//    reaches it.
// Same shader modules, same state structs: only the split into parts
// differs. Anything this code doesn't know (an unknown pNext, dynamic state,
// stage flags, tessellation, FSI, placeholders, PS-less pipelines) takes the
// normal monolithic path.

struct VulkanPipelineCache::Xps360GplState {
  enum Kind { kVertexInput, kPreRaster, kFragment, kOutput, kKinds };
  struct Lib {
    VkPipeline pipeline = VK_NULL_HANDLE;
    bool done = false;
    uint64_t ns = 0;
  };
  bool enabled = false;
  std::mutex mutex;
  std::condition_variable cond;
  std::unordered_map<std::string, Lib> libs[kKinds];
  // Prefetch.
  std::mutex job_mutex;
  std::condition_variable job_cond;
  std::deque<PipelineCreationArguments> jobs;
  bool stop = false;
  std::vector<std::unique_ptr<xe::threading::Thread>> threads;
  // Counters.
  std::atomic<uint64_t> links{0}, link_ns{0}, link_max_ns{0}, cache_hits{0},
      fallbacks{0}, built[kKinds] = {}, built_ns[kKinds] = {},
      reused[kKinds] = {}, failed[kKinds] = {}, prefetch_queued{0},
      prefetch_run{0}, prefetch_built{0}, stalls{0}, stall_ns{0},
      stall_max_ns{0}, stall_lines{0}, log_ns{0}, logged_links{0};
  // Link time histogram: < 0.5, < 1, < 2, < 5, < 10, >= 10 ms.
  std::atomic<uint64_t> link_hist[6] = {};
  // Whole GPL creation (parts + link) histogram, same buckets.
  std::atomic<uint64_t> total_hist[6] = {};
};

namespace {
uint64_t Xps360GplNowNs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}
void Xps360GplMax(std::atomic<uint64_t>& slot, uint64_t value) {
  uint64_t old = slot.load(std::memory_order_relaxed);
  while (value > old && !slot.compare_exchange_weak(old, value)) {
  }
}
int Xps360GplBucket(uint64_t ns) {
  if (ns < 500000) return 0;
  if (ns < 1000000) return 1;
  if (ns < 2000000) return 2;
  if (ns < 5000000) return 3;
  if (ns < 10000000) return 4;
  return 5;
}
// Key builder: plain values only (never a pointer that could be reused).
struct Xps360GplKey {
  std::string s;
  template <typename T>
  void Put(const T& v) {
    static_assert(std::is_trivially_copyable<T>::value, "POD only");
    s.append(reinterpret_cast<const char*>(&v), sizeof(v));
  }
  void PutHandle(uint64_t h) { Put(h); }
};
}  // namespace

void VulkanPipelineCache::Xps360GplInit() {
  if (xps360_gpl_) {
    return;
  }
  xps360_gpl_ = new Xps360GplState();
  const ui::vulkan::VulkanDevice* const vulkan_device =
      command_processor_.GetVulkanDevice();
  if (!cvars::ps5_gpl) {
    return;
  }
  if (!vulkan_device->xps360_gpl_) {
    XELOGW("XPS360 GPL: ps5_gpl is on, but the device has no "
           "VK_EXT_graphics_pipeline_library (or graphicsPipelineLibrary is "
           "not supported) - off, pipelines compile as before");
    return;
  }
  if (!vulkan_device->xps360_gpl_fast_linking_) {
    XELOGW("XPS360 GPL: the driver says graphicsPipelineLibraryFastLinking = "
           "false (a link would compile) - off, pipelines compile as before");
    return;
  }
  // XPS360 GPL2: Halo 3 fresh with gpl-a (2026-11-20): while fast-linked
  // pipelines drew, the main menu showed only its starfield (scene, logo and
  // panels missing ~10 s) until the optimizer swapped monolithic ones in.
  // XPS360 GPL3: the fast links now take no PS epilog (fragment shader and
  // fragment output in one part) and no implicit primitive ID (RADV p3i), so
  // on the host model they emit the monolithic pipeline's registers. Still
  // behind the switch until the console shows the Halo 3 menu right with it.
  if (!cvars::ps5_gpl_fast_link) {
    XELOGW("XPS360 GPL: ps5_gpl is on, but fast-linked pipelines draw wrong "
           "on this driver (Halo 3 menu, 2026-11-20) - GPL stays off; "
           "ps5_gpl_fast_link = true only to reproduce that bug");
    return;
  }
  if (render_target_cache_.GetPath() ==
      RenderTargetCache::Path::kPixelShaderInterlock) {
    XELOGW("XPS360 GPL: off on the FSI render target path");
    return;
  }
  xps360_gpl_->enabled = true;
  XELOGI("XPS360 GPL: on - new pipelines are fast-linked from library parts "
         "(vertex input, pre-rasterization, fragment shader, fragment "
         "output), optimized ones swapped in by the optimizer thread; "
         "prefetch threads {}",
         std::max(0, int(cvars::ps5_gpl_prefetch_threads)));
}

bool VulkanPipelineCache::Xps360GplEnabled() const {
  return xps360_gpl_ && xps360_gpl_->enabled;
}

// One library part: built once, waited for by everyone else. Returns null if
// it failed (that pipeline then takes the monolithic path).
VkPipeline VulkanPipelineCache::Xps360GplPart(
    int kind, const std::string& key, const VkGraphicsPipelineCreateInfo& info,
    VkGraphicsPipelineLibraryFlagsEXT flags,
    const VkPipelineRenderingCreateInfo* rendering, uint64_t* part_ns) {
  Xps360GplState& g = *xps360_gpl_;
  const uint64_t t0 = Xps360GplNowNs();
  std::unique_lock<std::mutex> lock(g.mutex);
  auto emplaced = g.libs[kind].try_emplace(key);
  // A reference stays valid across rehashes (an iterator would not).
  Xps360GplState::Lib& lib = emplaced.first->second;
  if (!emplaced.second) {
    g.cond.wait(lock, [&lib]() { return lib.done; });
    g.reused[kind].fetch_add(1, std::memory_order_relaxed);
    *part_ns += Xps360GplNowNs() - t0;
    return lib.pipeline;
  }
  lock.unlock();

  VkGraphicsPipelineLibraryCreateInfoEXT library_info = {
      VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT};
  library_info.pNext = const_cast<VkPipelineRenderingCreateInfo*>(rendering);
  library_info.flags = flags;
  VkGraphicsPipelineCreateInfo part = info;
  part.pNext = &library_info;
  part.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
  const ui::vulkan::VulkanDevice* const vulkan_device =
      command_processor_.GetVulkanDevice();
  VkPipeline pipeline = VK_NULL_HANDLE;
  const VkResult result =
      vulkan_device->functions().vkCreateGraphicsPipelines(
          vulkan_device->device(), vk_pipeline_cache_, 1, &part, nullptr,
          &pipeline);
  const uint64_t ns = Xps360GplNowNs() - t0;
  if (result != VK_SUCCESS) {
    pipeline = VK_NULL_HANDLE;
    if (g.failed[kind].fetch_add(1, std::memory_order_relaxed) < 16) {
      XELOGW("XPS360 GPL: library part {} failed (VkResult {})", kind,
             int(result));
    }
  } else {
    g.built[kind].fetch_add(1, std::memory_order_relaxed);
    g.built_ns[kind].fetch_add(ns, std::memory_order_relaxed);
    if (xps360_gpl_prefetch) {
      g.prefetch_built.fetch_add(1, std::memory_order_relaxed);
    }
  }
  lock.lock();
  lib.pipeline = pipeline;
  lib.ns = ns;
  lib.done = true;
  lock.unlock();
  g.cond.notify_all();
  *part_ns += ns;
  return pipeline;
}

// Splits a complete monolithic create info into the four parts and gets
// them. False = this pipeline can't be split (or a part failed).
bool VulkanPipelineCache::Xps360GplParts(
    const PipelineCreationArguments& args,
    const VkGraphicsPipelineCreateInfo& info,
    const VkPipelineRenderingCreateInfo* rendering, bool fragment_first,
    VkPipeline libs_out[4], uint64_t* part_ns) {
  // What the split understands - anything else is the monolithic path.
  if (info.stageCount < 2 || info.stageCount > 3 || info.pTessellationState ||
      !info.pVertexInputState || !info.pInputAssemblyState ||
      !info.pViewportState || !info.pRasterizationState ||
      !info.pMultisampleState || !info.pDepthStencilState ||
      !info.pColorBlendState || !info.pDynamicState) {
    return false;
  }
  const VkPipelineShaderStageCreateInfo* stages = info.pStages;
  for (uint32_t i = 0; i < info.stageCount; ++i) {
    if (stages[i].pNext || stages[i].flags || stages[i].pSpecializationInfo ||
        stages[i].module == VK_NULL_HANDLE) {
      return false;
    }
  }
  if (stages[0].stage != VK_SHADER_STAGE_VERTEX_BIT ||
      stages[info.stageCount - 1].stage != VK_SHADER_STAGE_FRAGMENT_BIT ||
      (info.stageCount == 3 &&
       stages[1].stage != VK_SHADER_STAGE_GEOMETRY_BIT)) {
    return false;
  }
  const VkPipelineVertexInputStateCreateInfo& vi = *info.pVertexInputState;
  const VkPipelineInputAssemblyStateCreateInfo& ia =
      *info.pInputAssemblyState;
  const VkPipelineViewportStateCreateInfo& vp = *info.pViewportState;
  const VkPipelineRasterizationStateCreateInfo& rs = *info.pRasterizationState;
  const VkPipelineMultisampleStateCreateInfo& ms = *info.pMultisampleState;
  const VkPipelineDepthStencilStateCreateInfo& ds = *info.pDepthStencilState;
  const VkPipelineColorBlendStateCreateInfo& cb = *info.pColorBlendState;
  if (vi.pNext || vi.flags || vi.vertexBindingDescriptionCount ||
      vi.vertexAttributeDescriptionCount || ia.pNext || ia.flags ||
      vp.pNext || vp.flags || vp.pViewports || vp.pScissors || rs.pNext ||
      rs.flags || ds.pNext || ds.flags || cb.pNext || cb.flags ||
      ms.flags || (rendering && rendering->pNext)) {
    return false;
  }
  const VkSampleLocationsInfoEXT* sample_locations = nullptr;
  bool sample_locations_enable = false;
  if (ms.pNext) {
    const auto* sl =
        static_cast<const VkPipelineSampleLocationsStateCreateInfoEXT*>(
            ms.pNext);
    if (sl->sType !=
            VK_STRUCTURE_TYPE_PIPELINE_SAMPLE_LOCATIONS_STATE_CREATE_INFO_EXT ||
        sl->pNext || sl->sampleLocationsInfo.pNext ||
        sl->sampleLocationsInfo.sampleLocationsCount > 64) {
      return false;
    }
    sample_locations_enable = sl->sampleLocationsEnable != VK_FALSE;
    sample_locations = &sl->sampleLocationsInfo;
  }
  // Dynamic state by the part it belongs to.
  VkDynamicState dyn_pre[8], dyn_frag[8], dyn_out[8];
  uint32_t n_pre = 0, n_frag = 0, n_out = 0;
  const VkPipelineDynamicStateCreateInfo& dy = *info.pDynamicState;
  if (dy.pNext || dy.flags || dy.dynamicStateCount > 8) {
    return false;
  }
  for (uint32_t i = 0; i < dy.dynamicStateCount; ++i) {
    switch (dy.pDynamicStates[i]) {
      case VK_DYNAMIC_STATE_VIEWPORT:
      case VK_DYNAMIC_STATE_SCISSOR:
      case VK_DYNAMIC_STATE_DEPTH_BIAS:
        dyn_pre[n_pre++] = dy.pDynamicStates[i];
        break;
      case VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK:
      case VK_DYNAMIC_STATE_STENCIL_WRITE_MASK:
      case VK_DYNAMIC_STATE_STENCIL_REFERENCE:
        dyn_frag[n_frag++] = dy.pDynamicStates[i];
        break;
      case VK_DYNAMIC_STATE_BLEND_CONSTANTS:
        dyn_out[n_out++] = dy.pDynamicStates[i];
        break;
      default:
        return false;
    }
  }

  // Copies: the description is packed (no references to its fields).
  const PipelineDescription& d = args.pipeline->first;
  const uint64_t d_vs_hash = d.vertex_shader_hash;
  const uint64_t d_vs_mod = d.vertex_shader_modification;
  const uint64_t d_ps_hash = d.pixel_shader_hash;
  const uint64_t d_ps_mod = d.pixel_shader_modification;
  // Render target interface: render pass or dynamic rendering formats.
  Xps360GplKey rt;
  rt.PutHandle(uint64_t(info.renderPass));
  rt.Put(info.subpass);
  if (rendering) {
    rt.Put(rendering->viewMask);
    rt.Put(rendering->colorAttachmentCount);
    for (uint32_t i = 0; i < rendering->colorAttachmentCount; ++i) {
      rt.Put(rendering->pColorAttachmentFormats[i]);
    }
    rt.Put(rendering->depthAttachmentFormat);
    rt.Put(rendering->stencilAttachmentFormat);
  } else {
    rt.Put(uint32_t(0xFFFFFFFFu));
  }
  // Multisample state (in the fragment shader and the output parts, which
  // must be identical).
  Xps360GplKey msk;
  msk.Put(ms.rasterizationSamples);
  msk.Put(ms.sampleShadingEnable);
  msk.Put(ms.minSampleShading);
  msk.Put(ms.pSampleMask ? ms.pSampleMask[0] : uint32_t(0xFFFFFFFFu));
  msk.Put(ms.alphaToCoverageEnable);
  msk.Put(ms.alphaToOneEnable);
  msk.Put(uint32_t(sample_locations ? 1 : 0));
  if (sample_locations) {
    msk.Put(uint32_t(sample_locations_enable));
    msk.Put(sample_locations->sampleLocationsPerPixel);
    msk.Put(sample_locations->sampleLocationGridSize);
    msk.Put(sample_locations->sampleLocationsCount);
    for (uint32_t i = 0; i < sample_locations->sampleLocationsCount; ++i) {
      msk.Put(sample_locations->pSampleLocations[i]);
    }
  }

  // Vertex input interface.
  Xps360GplKey k_vi;
  k_vi.Put(ia.topology);
  k_vi.Put(ia.primitiveRestartEnable);
  VkGraphicsPipelineCreateInfo p_vi = {
      VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  p_vi.pVertexInputState = &vi;
  p_vi.pInputAssemblyState = &ia;
  p_vi.basePipelineIndex = -1;

  // Pre-rasterization shaders.
  Xps360GplKey k_pre;
  k_pre.Put(d_vs_hash);
  k_pre.Put(d_vs_mod);
  k_pre.Put(info.stageCount);
  for (uint32_t i = 0; i + 1 < info.stageCount; ++i) {
    k_pre.Put(stages[i].stage);
    k_pre.PutHandle(uint64_t(stages[i].module));
  }
  k_pre.Put(vp.viewportCount);
  k_pre.Put(vp.scissorCount);
  k_pre.Put(rs.depthClampEnable);
  k_pre.Put(rs.rasterizerDiscardEnable);
  k_pre.Put(rs.polygonMode);
  k_pre.Put(rs.cullMode);
  k_pre.Put(rs.frontFace);
  k_pre.Put(rs.depthBiasEnable);
  k_pre.Put(rs.depthBiasConstantFactor);
  k_pre.Put(rs.depthBiasClamp);
  k_pre.Put(rs.depthBiasSlopeFactor);
  k_pre.Put(rs.lineWidth);
  k_pre.Put(n_pre);
  for (uint32_t i = 0; i < n_pre; ++i) {
    k_pre.Put(dyn_pre[i]);
  }
  k_pre.PutHandle(uint64_t(info.layout));
  k_pre.s += rt.s;
  VkPipelineDynamicStateCreateInfo dy_pre = {
      VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  dy_pre.dynamicStateCount = n_pre;
  dy_pre.pDynamicStates = dyn_pre;
  VkGraphicsPipelineCreateInfo p_pre = {
      VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  p_pre.stageCount = info.stageCount - 1;
  p_pre.pStages = stages;
  p_pre.pViewportState = &vp;
  p_pre.pRasterizationState = &rs;
  p_pre.pDynamicState = &dy_pre;
  p_pre.layout = info.layout;
  p_pre.renderPass = info.renderPass;
  p_pre.subpass = info.subpass;
  p_pre.basePipelineIndex = -1;

  // Fragment shader.
  Xps360GplKey k_frag;
  k_frag.Put(d_ps_hash);
  k_frag.Put(d_ps_mod);
  k_frag.PutHandle(uint64_t(stages[info.stageCount - 1].module));
  k_frag.Put(ds.depthTestEnable);
  k_frag.Put(ds.depthWriteEnable);
  k_frag.Put(ds.depthCompareOp);
  k_frag.Put(ds.depthBoundsTestEnable);
  k_frag.Put(ds.stencilTestEnable);
  k_frag.Put(ds.front);
  k_frag.Put(ds.back);
  k_frag.Put(ds.minDepthBounds);
  k_frag.Put(ds.maxDepthBounds);
  k_frag.Put(n_frag);
  for (uint32_t i = 0; i < n_frag; ++i) {
    k_frag.Put(dyn_frag[i]);
  }
  k_frag.PutHandle(uint64_t(info.layout));
  k_frag.s += msk.s;
  k_frag.s += rt.s;
  VkPipelineDynamicStateCreateInfo dy_frag = {
      VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  dy_frag.dynamicStateCount = n_frag;
  dy_frag.pDynamicStates = dyn_frag;
  VkGraphicsPipelineCreateInfo p_frag = {
      VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  p_frag.stageCount = 1;
  p_frag.pStages = &stages[info.stageCount - 1];
  p_frag.pDepthStencilState = &ds;
  p_frag.pMultisampleState = &ms;
  p_frag.pDynamicState = &dy_frag;
  p_frag.layout = info.layout;
  p_frag.renderPass = info.renderPass;
  p_frag.subpass = info.subpass;
  p_frag.basePipelineIndex = -1;

  // Fragment output interface.
  Xps360GplKey k_out;
  k_out.Put(cb.logicOpEnable);
  k_out.Put(cb.logicOp);
  k_out.Put(cb.attachmentCount);
  for (uint32_t i = 0; i < cb.attachmentCount; ++i) {
    k_out.Put(cb.pAttachments[i]);
  }
  for (uint32_t i = 0; i < 4; ++i) {
    k_out.Put(cb.blendConstants[i]);
  }
  k_out.Put(n_out);
  for (uint32_t i = 0; i < n_out; ++i) {
    k_out.Put(dyn_out[i]);
  }
  k_out.s += msk.s;
  k_out.s += rt.s;
  // XPS360 GPL3: the fragment shader part carries the fragment output
  // interface too (one part, both flags), so RADV compiles the pixel shader
  // knowing its colour outputs - no PS epilog, no jump at the end of every
  // pixel shader, the exports the monolithic pipeline has. Its key gets the
  // output state; fragment parts were hardly shared anyway (GPL2: 197 built
  // for 211 links).
  k_frag.s += k_out.s;
  VkDynamicState dyn_fo[16];
  uint32_t n_fo = 0;
  for (uint32_t i = 0; i < n_frag; ++i) {
    dyn_fo[n_fo++] = dyn_frag[i];
  }
  for (uint32_t i = 0; i < n_out; ++i) {
    dyn_fo[n_fo++] = dyn_out[i];
  }
  VkPipelineDynamicStateCreateInfo dy_fo = {
      VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  dy_fo.dynamicStateCount = n_fo;
  dy_fo.pDynamicStates = dyn_fo;
  p_frag.pColorBlendState = &cb;
  p_frag.pDynamicState = &dy_fo;
  VkPipelineDynamicStateCreateInfo dy_out = {
      VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  dy_out.dynamicStateCount = n_out;
  dy_out.pDynamicStates = dyn_out;
  VkGraphicsPipelineCreateInfo p_out = {
      VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  p_out.pColorBlendState = &cb;
  p_out.pMultisampleState = &ms;
  p_out.pDynamicState = &dy_out;
  p_out.renderPass = info.renderPass;
  p_out.subpass = info.subpass;
  p_out.basePipelineIndex = -1;

  // The expensive parts first; a prefetch thread starts with the fragment
  // shader so it works next to a creation thread doing pre-rasterization.
  // XPS360 GPL3: no separate fragment output part (it is in the fragment one).
  const int order_normal[3] = {Xps360GplState::kPreRaster,
                               Xps360GplState::kFragment,
                               Xps360GplState::kVertexInput};
  const int order_fragment[3] = {Xps360GplState::kFragment,
                                 Xps360GplState::kPreRaster,
                                 Xps360GplState::kVertexInput};
  const int* order = fragment_first ? order_fragment : order_normal;
  libs_out[Xps360GplState::kOutput] = VK_NULL_HANDLE;
  for (int o = 0; o < 3; ++o) {
    const int kind = order[o];
    VkPipeline lib = VK_NULL_HANDLE;
    switch (kind) {
      case Xps360GplState::kVertexInput:
        lib = Xps360GplPart(
            kind, k_vi.s, p_vi,
            VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT,
            nullptr, part_ns);
        break;
      case Xps360GplState::kPreRaster:
        lib = Xps360GplPart(
            kind, k_pre.s, p_pre,
            VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT,
            rendering, part_ns);
        break;
      case Xps360GplState::kFragment:
        lib = Xps360GplPart(
            kind, k_frag.s, p_frag,
            VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT |
                VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT,
            rendering, part_ns);
        break;
      default:
        lib = Xps360GplPart(
            kind, k_out.s, p_out,
            VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT,
            rendering, part_ns);
        break;
    }
    if (lib == VK_NULL_HANDLE) {
      return false;
    }
    libs_out[kind] = lib;
  }
  return true;
}

bool VulkanPipelineCache::Xps360GplCreate(
    const PipelineCreationArguments& args,
    const VkGraphicsPipelineCreateInfo& info,
    const VkPipelineRenderingCreateInfo* rendering, VkPipeline* pipeline_out,
    bool* fast_out) {
  if (!Xps360GplEnabled()) {
    return false;
  }
  Xps360GplState& g = *xps360_gpl_;
  const ui::vulkan::VulkanDevice* const vulkan_device =
      command_processor_.GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  const uint64_t t0 = Xps360GplNowNs();
  const uint64_t vs_hash = args.vertex_shader->shader().ucode_data_hash();
  const uint64_t ps_hash =
      args.pixel_shader ? args.pixel_shader->shader().ucode_data_hash() : 0;

  // 1. Whole optimized pipeline already in the VkPipelineCache (the replay,
  //    a second launch): take it, no link.
  VkGraphicsPipelineCreateInfo probe = info;
  probe.flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkResult result = dfn.vkCreateGraphicsPipelines(
      device, vk_pipeline_cache_, 1, &probe, nullptr, &pipeline);
  if (result == VK_SUCCESS) {
    g.cache_hits.fetch_add(1, std::memory_order_relaxed);
    XPS360P2Note(true, Xps360GplNowNs() - t0, vs_hash, ps_hash);
    *pipeline_out = pipeline;
    *fast_out = false;
    return true;
  }
  if (result != VK_PIPELINE_COMPILE_REQUIRED) {
    g.fallbacks.fetch_add(1, std::memory_order_relaxed);
    return false;
  }

  // 2. The four parts (built now, by a prefetch thread, or long ago).
  VkPipeline libs[4] = {};
  uint64_t part_ns = 0;
  if (!Xps360GplParts(args, info, rendering, false, libs, &part_ns)) {
    g.fallbacks.fetch_add(1, std::memory_order_relaxed);
    return false;
  }

  // 3. Fast link: no link-time optimization, no cache.
  const uint64_t link_t0 = Xps360GplNowNs();
  VkPipelineLibraryCreateInfoKHR library_info = {
      VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR};
  library_info.pNext = const_cast<VkPipelineRenderingCreateInfo*>(rendering);
  // XPS360 GPL3: vertex input, pre-rasterization, fragment shader + output.
  library_info.libraryCount = 3;
  library_info.pLibraries = libs;
  VkGraphicsPipelineCreateInfo link = {
      VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  link.pNext = &library_info;
  link.flags = 0;
  link.layout = info.layout;
  link.renderPass = info.renderPass;
  link.subpass = info.subpass;
  link.basePipelineIndex = -1;
  pipeline = VK_NULL_HANDLE;
  result = dfn.vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &link,
                                         nullptr, &pipeline);
  const uint64_t now = Xps360GplNowNs();
  if (result != VK_SUCCESS || pipeline == VK_NULL_HANDLE) {
    if (g.fallbacks.fetch_add(1, std::memory_order_relaxed) < 16) {
      XELOGW("XPS360 GPL: fast link failed (VkResult {}), VS {:016X} PS "
             "{:016X} - monolithic compile",
             int(result), vs_hash, ps_hash);
    }
    return false;
  }
  const uint64_t link_ns = now - link_t0;
  g.links.fetch_add(1, std::memory_order_relaxed);
  g.link_ns.fetch_add(link_ns, std::memory_order_relaxed);
  Xps360GplMax(g.link_max_ns, link_ns);
  g.link_hist[Xps360GplBucket(link_ns)].fetch_add(1,
                                                  std::memory_order_relaxed);
  g.total_hist[Xps360GplBucket(now - t0)].fetch_add(
      1, std::memory_order_relaxed);
  // A creation that still had to compile (or wait for) a part = the compile
  // stall GPL could not remove.
  if (part_ns >= 5000000) {
    g.stalls.fetch_add(1, std::memory_order_relaxed);
    g.stall_ns.fetch_add(part_ns, std::memory_order_relaxed);
    Xps360GplMax(g.stall_max_ns, part_ns);
    if (g.stall_lines.fetch_add(1, std::memory_order_relaxed) < 100) {
      XELOGI("XPS360 GPL stall: {:.1f} ms compiling / waiting for library "
             "parts, link {:.2f} ms (VS {:016X} PS {:016X})",
             double(part_ns) / 1e6, double(link_ns) / 1e6, vs_hash, ps_hash);
    }
  }
  *pipeline_out = pipeline;
  *fast_out = true;
  Xps360GplLog(false);
  return true;
}

void VulkanPipelineCache::Xps360GplPrefetch(
    const PipelineCreationArguments& args) {
  if (!Xps360GplEnabled() || cvars::ps5_gpl_prefetch_threads <= 0) {
    return;
  }
  // Only what the creation path would split, with both shaders translated
  // (7s translates them at the draw).
  if (args.tessellation_vertex_shader != VK_NULL_HANDLE ||
      !args.vertex_shader->is_translated() ||
      !args.vertex_shader->is_valid() ||
      (args.pixel_shader && (!args.pixel_shader->is_translated() ||
                             !args.pixel_shader->is_valid()))) {
    return;
  }
  Xps360GplState& g = *xps360_gpl_;
  std::lock_guard<std::mutex> lock(g.job_mutex);
  if (g.stop) {
    return;
  }
  if (g.threads.empty()) {
    const int n = std::min(4, int(cvars::ps5_gpl_prefetch_threads));
    for (int i = 0; i < n; ++i) {
      auto thread = xe::threading::Thread::Create(
          {}, [this]() { Xps360GplPrefetchMain(); });
      if (!thread) {
        break;
      }
      // "Vulkan Pipeline" prefix: the pipeline-creation priority (5v/6h).
      thread->set_name("Vulkan Pipeline GPL");
      g.threads.push_back(std::move(thread));
    }
  }
  g.jobs.push_back(args);
  g.prefetch_queued.fetch_add(1, std::memory_order_relaxed);
  g.job_cond.notify_one();
}

void VulkanPipelineCache::Xps360GplPrefetchMain() {
  Xps360GplState& g = *xps360_gpl_;
  for (;;) {
    PipelineCreationArguments job;
    {
      std::unique_lock<std::mutex> lock(g.job_mutex);
      g.job_cond.wait(lock, [&g]() { return g.stop || !g.jobs.empty(); });
      if (g.stop) {
        return;
      }
      job = g.jobs.front();
      g.jobs.pop_front();
    }
    // The pipeline may be built already (a creation thread was faster).
    if (job.pipeline->second.pipeline.load(std::memory_order_acquire) !=
        VK_NULL_HANDLE) {
      continue;
    }
    // Same layout the creation thread will use, or nothing (never a part
    // with another layout).
    const PipelineLayoutProvider* layout =
        GetGuestGraphicsPipelineLayout(job.vertex_shader, job.pixel_shader);
    if (!layout || layout != job.pipeline->second.pipeline_layout.load(
                                 std::memory_order_acquire)) {
      continue;
    }
    g.prefetch_run.fetch_add(1, std::memory_order_relaxed);
    xps360_gpl_prefetch = true;
    VkPipeline unused = VK_NULL_HANDLE;
    EnsurePipelineCreated(job, VK_NULL_HANDLE, VK_NULL_HANDLE, &unused);
    xps360_gpl_prefetch = false;
  }
}

// From EnsurePipelineCreated in prefetch mode: the parts only.
void VulkanPipelineCache::Xps360GplPrefetchParts(
    const PipelineCreationArguments& args,
    const VkGraphicsPipelineCreateInfo& info,
    const VkPipelineRenderingCreateInfo* rendering) {
  if (!Xps360GplEnabled()) {
    return;
  }
  VkPipeline libs[4] = {};
  uint64_t part_ns = 0;
  Xps360GplParts(args, info, rendering, true, libs, &part_ns);
}

void VulkanPipelineCache::Xps360GplLog(bool force) {
  if (!xps360_gpl_ || !xps360_gpl_->enabled) {
    return;
  }
  Xps360GplState& g = *xps360_gpl_;
  const uint64_t now = Xps360GplNowNs();
  uint64_t last = g.log_ns.load(std::memory_order_relaxed);
  if (!force && now - last < 10000000000ull) {
    return;
  }
  if (!g.log_ns.compare_exchange_strong(last, now)) {
    return;
  }
  const uint64_t links = g.links.load(std::memory_order_relaxed);
  if (!force && links == g.logged_links.load(std::memory_order_relaxed)) {
    return;
  }
  g.logged_links.store(links, std::memory_order_relaxed);
  size_t opt_waiting;
  {
    std::lock_guard<std::mutex> lock(xps360_opt_mutex_);
    opt_waiting = xps360_opt_queue_.size();
  }
  auto ms_each = [&g](int kind) {
    const uint64_t n = g.built[kind].load(std::memory_order_relaxed);
    return n ? double(g.built_ns[kind].load(std::memory_order_relaxed)) /
                   double(n) / 1e6
             : 0.0;
  };
  auto h = [](const std::atomic<uint64_t>* a, int i) {
    return a[i].load(std::memory_order_relaxed);
  };
  XELOGI(
      "XPS360 GPL: {} fast links ({:.2f} ms each, worst {:.1f} ms; link ms "
      "<0.5/<1/<2/<5/<10/>=10: {}/{}/{}/{}/{}/{}; whole creation incl. parts: "
      "{}/{}/{}/{}/{}/{}), {} whole pipelines from the VkPipelineCache, {} "
      "fallbacks to a monolithic compile; parts built: vertex input {}, "
      "pre-rasterization {} ({:.1f} ms each), fragment shader {} ({:.1f} ms "
      "each), fragment output {}; parts reused {}/{}/{}/{}; prefetch {} "
      "queued, {} run, {} parts built by it; compile stalls left: {} "
      "creations waited >= 5 ms for parts ({:.1f} s, longest {:.1f} ms); "
      "optimized swaps {} ({} dropped, {} waiting)",
      links,
      links ? double(g.link_ns.load(std::memory_order_relaxed)) /
                  double(links) / 1e6
            : 0.0,
      double(g.link_max_ns.load(std::memory_order_relaxed)) / 1e6,
      h(g.link_hist, 0), h(g.link_hist, 1), h(g.link_hist, 2),
      h(g.link_hist, 3), h(g.link_hist, 4), h(g.link_hist, 5),
      h(g.total_hist, 0), h(g.total_hist, 1), h(g.total_hist, 2),
      h(g.total_hist, 3), h(g.total_hist, 4), h(g.total_hist, 5),
      g.cache_hits.load(std::memory_order_relaxed),
      g.fallbacks.load(std::memory_order_relaxed),
      g.built[0].load(std::memory_order_relaxed),
      g.built[1].load(std::memory_order_relaxed), ms_each(1),
      g.built[2].load(std::memory_order_relaxed), ms_each(2),
      g.built[3].load(std::memory_order_relaxed),
      g.reused[0].load(std::memory_order_relaxed),
      g.reused[1].load(std::memory_order_relaxed),
      g.reused[2].load(std::memory_order_relaxed),
      g.reused[3].load(std::memory_order_relaxed),
      g.prefetch_queued.load(std::memory_order_relaxed),
      g.prefetch_run.load(std::memory_order_relaxed),
      g.prefetch_built.load(std::memory_order_relaxed),
      g.stalls.load(std::memory_order_relaxed),
      double(g.stall_ns.load(std::memory_order_relaxed)) / 1e9,
      double(g.stall_max_ns.load(std::memory_order_relaxed)) / 1e6,
      xps360_opt_swaps_.load(std::memory_order_relaxed),
      xps360_opt_dropped_.load(std::memory_order_relaxed), opt_waiting);
}

// Prefetch threads stop (storage shutdown); they start again on the next
// prefetch once XPS360P2Start re-allows them.
void VulkanPipelineCache::Xps360GplStop() {
  if (!xps360_gpl_) {
    return;
  }
  Xps360GplState& g = *xps360_gpl_;
  {
    std::lock_guard<std::mutex> lock(g.job_mutex);
    g.stop = true;
    g.jobs.clear();
  }
  g.job_cond.notify_all();
  for (auto& thread : g.threads) {
    xe::threading::Wait(thread.get(), false);
  }
  g.threads.clear();
  Xps360GplLog(true);
}

void VulkanPipelineCache::Xps360GplAllow() {
  if (!xps360_gpl_) {
    return;
  }
  std::lock_guard<std::mutex> lock(xps360_gpl_->job_mutex);
  xps360_gpl_->stop = false;
}

// After the creation threads are gone: the library parts.
void VulkanPipelineCache::Xps360GplDestroy() {
  if (!xps360_gpl_) {
    return;
  }
  Xps360GplStop();
  const ui::vulkan::VulkanDevice* const vulkan_device =
      command_processor_.GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  for (auto& libs : xps360_gpl_->libs) {
    for (auto& entry : libs) {
      if (entry.second.pipeline != VK_NULL_HANDLE) {
        dfn.vkDestroyPipeline(device, entry.second.pipeline, nullptr);
      }
    }
    libs.clear();
  }
  delete xps360_gpl_;
  xps360_gpl_ = nullptr;
}
