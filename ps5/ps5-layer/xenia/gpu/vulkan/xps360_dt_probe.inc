// XPS360 dt-a: console probe of the direct translator (ps5_direct_probe,
// OFF). Included at the end of vulkan_pipeline_cache.cc (namespace
// xe::gpu::vulkan, PS5 only). Core: gpu/xps360_dt_core.h + gpu/xps360_dt_ps.h.
//
// What it answers: does machine code written by our own translator
// (no SPIR-V, no NIR, no ACO) draw on the PS5 exactly like today's path?
// The route is the study's template route: today's stage object of the
// same shader (SPIR-V -> driver) is the template; its blob
// (vkGetShaderBinaryDataEXT) gives the ABI (user SGPRs, PS input VGPRs, the
// epilog, NGG form); our code replaces its main binary's code (VGPR count,
// RSRC1, BLAKE3) and vkCreateShadersEXT(BINARY) makes the direct object.
//
// Nothing of it is ever shown on screen: one low-priority thread draws, in
// its own 64x64 RGBA32F targets with its own constants, every covered shader
// twice (today's object, the direct object) over one full-screen triangle
// and compares every word. Run order: the constant-colour sanity PS, then
// each pixel shader the game loads that the probe covers (ALU-only, see
// xps360_dt_ps.h), then - once, 30 s after the start with the queue empty -
// the direct pass-through VS (ps5_direct_probe_vs).
//
// Logs (only when on): "XPS360 dt: on ...", per shader "XPS360 dt: PS hash
// ..." (instructions, emit us, template ms, direct create us, compare
// result), "XPS360 dt: refused hash ... - reason" (first 64), summary
// "XPS360 dt: frame F | ..." every 256 swaps when something changed.

// Cvars ps5_direct_probe / ps5_direct_probe_vs: top of vulkan_pipeline_cache.cc
// (patch section dta); includes there too (global scope).

namespace {
namespace xps360_dtp {

inline uint64_t NowNs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}

constexpr uint32_t kW = 64, kH = 64, kRts = 4;
constexpr uint32_t kUboSlot = 4096;  // per binding of the constants set

struct Compare {
  uint32_t values = 0, differ = 0, nan_only = 0;
  double max_error = 0.0;
  int first_rt = -1;
  uint32_t first_x = 0, first_y = 0, first_a = 0, first_b = 0;
  bool equal() const { return differ == nan_only; }
};

}  // namespace xps360_dtp
}  // namespace

struct VulkanPipelineCache::Xps360DtState {
  VulkanPipelineCache* cache = nullptr;
  const ui::vulkan::VulkanDevice* vd = nullptr;
  VkDevice dev = VK_NULL_HANDLE;
  bool vs_check = true;

  std::mutex mutex;
  std::condition_variable cond;
  struct Job {
    uint64_t hash;
    std::vector<uint32_t> ucode;  // host-endian
  };
  std::deque<Job> queue;
  std::unordered_set<uint64_t> seen;
  bool stop = false;
  std::thread thread;
  uint64_t start_ns = 0;

  // Entry points.
  PFN_vkCreateShadersEXT create = nullptr;
  PFN_vkDestroyShaderEXT destroy = nullptr;
  PFN_vkGetShaderBinaryDataEXT get_binary = nullptr;
  PFN_vkCmdBindShadersEXT bind_shaders = nullptr;
  PFN_vkCmdSetViewportWithCount set_viewport = nullptr;
  PFN_vkCmdSetScissorWithCount set_scissor = nullptr;
  PFN_vkCmdSetRasterizerDiscardEnable set_discard = nullptr;
  PFN_vkCmdSetCullMode set_cull = nullptr;
  PFN_vkCmdSetFrontFace set_front = nullptr;
  PFN_vkCmdSetDepthTestEnable set_depth_test = nullptr;
  PFN_vkCmdSetDepthWriteEnable set_depth_write = nullptr;
  PFN_vkCmdSetDepthCompareOp set_depth_op = nullptr;
  PFN_vkCmdSetDepthBoundsTestEnable set_depth_bounds = nullptr;
  PFN_vkCmdSetDepthBiasEnable set_depth_bias = nullptr;
  PFN_vkCmdSetStencilTestEnable set_stencil = nullptr;
  PFN_vkCmdSetPolygonModeEXT set_polygon = nullptr;
  PFN_vkCmdSetRasterizationSamplesEXT set_samples = nullptr;
  PFN_vkCmdSetSampleMaskEXT set_sample_mask = nullptr;
  PFN_vkCmdSetAlphaToCoverageEnableEXT set_a2c = nullptr;
  PFN_vkCmdSetColorBlendEnableEXT set_blend = nullptr;
  PFN_vkCmdSetColorBlendEquationEXT set_blend_eq = nullptr;
  PFN_vkCmdSetColorWriteMaskEXT set_write_mask = nullptr;
  PFN_vkCmdSetPrimitiveTopology set_topology = nullptr;
  PFN_vkCmdSetPrimitiveRestartEnable set_restart = nullptr;
  PFN_vkCmdSetVertexInputEXT set_vertex_input = nullptr;
  PFN_vkCmdSetDepthClampEnableEXT set_depth_clamp = nullptr;
  PFN_vkCmdSetSampleLocationsEnableEXT set_sample_locations = nullptr;
  PFN_vkCmdBeginRendering begin_rendering = nullptr;
  PFN_vkCmdEndRendering end_rendering = nullptr;

  // Vulkan objects (probe thread).
  bool ready = false;
  VkDescriptorSetLayout set_layouts[4] = {};
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkDescriptorSet constants_set = VK_NULL_HANDLE;
  VkBuffer ubo = VK_NULL_HANDLE;
  VkDeviceMemory ubo_mem = VK_NULL_HANDLE;
  VkImage img[xps360_dtp::kRts] = {};
  VkDeviceMemory img_mem[xps360_dtp::kRts] = {};
  VkImageView view[xps360_dtp::kRts] = {};
  VkBuffer rb = VK_NULL_HANDLE;
  VkDeviceMemory rb_mem = VK_NULL_HANDLE;
  VkCommandPool cmd_pool = VK_NULL_HANDLE;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkShaderEXT probe_vs = VK_NULL_HANDLE, probe_ps_const = VK_NULL_HANDLE,
              probe_ps_show = VK_NULL_HANDLE;
  bool gpu_lost = false;

  // Counters (probe thread writes, GPU thread reads for the summary).
  std::atomic<uint64_t> a_loaded{0}, a_tried{0}, a_equal{0}, a_equal_nan{0},
      a_mismatch{0}, a_failed{0}, a_emit_ns{0}, a_emit_max_ns{0},
      a_create_ns{0}, a_create_max_ns{0}, a_tmpl_ns{0}, a_instr{0};
  std::mutex reasons_mutex;
  std::map<std::string, uint64_t> reasons;  // refused before any draw
  std::atomic<uint32_t> lines{0}, refuse_lines{0};
  uint64_t log_stamp = 0, log_swaps = 0;
  // Written by the probe thread, read by the GPU thread: under
  // reasons_mutex (SetSanity / the summary).
  std::string sanity_ps = "not run", sanity_vs = "not run";
  void SetSanity(std::string& field, const std::string& value) {
    std::lock_guard<std::mutex> lock(reasons_mutex);
    field = value;
  }

  void Refuse(uint64_t hash, const std::string& why) {
    {
      std::lock_guard<std::mutex> lock(reasons_mutex);
      ++reasons[why];
    }
    if (refuse_lines.fetch_add(1, std::memory_order_relaxed) < 64) {
      XELOGI("XPS360 dt: refused {:016X} - {}", hash, why);
    }
  }
  static void Max(std::atomic<uint64_t>& m, uint64_t v) {
    uint64_t cur = m.load(std::memory_order_relaxed);
    while (v > cur && !m.compare_exchange_weak(cur, v)) {
    }
  }

  // ---------------------------------------------------------------- setup
  bool LoadFunctions() {
    const auto gpa = vd->vulkan_instance()->functions().vkGetDeviceProcAddr;
    bool ok = true;
    auto get = [&](const char* name, const char* alt) -> PFN_vkVoidFunction {
      PFN_vkVoidFunction f = gpa(dev, name);
      if (!f && alt) f = gpa(dev, alt);
      if (!f) {
        XELOGW("XPS360 dt: no {}", name);
        ok = false;
      }
      return f;
    };
#define XPS360_DT_FN(member, type, name, alt) \
  member = reinterpret_cast<type>(get(name, alt));
    XPS360_DT_FN(create, PFN_vkCreateShadersEXT, "vkCreateShadersEXT", nullptr)
    XPS360_DT_FN(destroy, PFN_vkDestroyShaderEXT, "vkDestroyShaderEXT", nullptr)
    XPS360_DT_FN(get_binary, PFN_vkGetShaderBinaryDataEXT, "vkGetShaderBinaryDataEXT", nullptr)
    XPS360_DT_FN(bind_shaders, PFN_vkCmdBindShadersEXT, "vkCmdBindShadersEXT", nullptr)
    XPS360_DT_FN(set_viewport, PFN_vkCmdSetViewportWithCount, "vkCmdSetViewportWithCount", "vkCmdSetViewportWithCountEXT")
    XPS360_DT_FN(set_scissor, PFN_vkCmdSetScissorWithCount, "vkCmdSetScissorWithCount", "vkCmdSetScissorWithCountEXT")
    XPS360_DT_FN(set_discard, PFN_vkCmdSetRasterizerDiscardEnable, "vkCmdSetRasterizerDiscardEnable", "vkCmdSetRasterizerDiscardEnableEXT")
    XPS360_DT_FN(set_cull, PFN_vkCmdSetCullMode, "vkCmdSetCullMode", "vkCmdSetCullModeEXT")
    XPS360_DT_FN(set_front, PFN_vkCmdSetFrontFace, "vkCmdSetFrontFace", "vkCmdSetFrontFaceEXT")
    XPS360_DT_FN(set_depth_test, PFN_vkCmdSetDepthTestEnable, "vkCmdSetDepthTestEnable", "vkCmdSetDepthTestEnableEXT")
    XPS360_DT_FN(set_depth_write, PFN_vkCmdSetDepthWriteEnable, "vkCmdSetDepthWriteEnable", "vkCmdSetDepthWriteEnableEXT")
    XPS360_DT_FN(set_depth_op, PFN_vkCmdSetDepthCompareOp, "vkCmdSetDepthCompareOp", "vkCmdSetDepthCompareOpEXT")
    XPS360_DT_FN(set_depth_bounds, PFN_vkCmdSetDepthBoundsTestEnable, "vkCmdSetDepthBoundsTestEnable", "vkCmdSetDepthBoundsTestEnableEXT")
    XPS360_DT_FN(set_depth_bias, PFN_vkCmdSetDepthBiasEnable, "vkCmdSetDepthBiasEnable", "vkCmdSetDepthBiasEnableEXT")
    XPS360_DT_FN(set_stencil, PFN_vkCmdSetStencilTestEnable, "vkCmdSetStencilTestEnable", "vkCmdSetStencilTestEnableEXT")
    XPS360_DT_FN(set_polygon, PFN_vkCmdSetPolygonModeEXT, "vkCmdSetPolygonModeEXT", nullptr)
    XPS360_DT_FN(set_samples, PFN_vkCmdSetRasterizationSamplesEXT, "vkCmdSetRasterizationSamplesEXT", nullptr)
    XPS360_DT_FN(set_sample_mask, PFN_vkCmdSetSampleMaskEXT, "vkCmdSetSampleMaskEXT", nullptr)
    XPS360_DT_FN(set_a2c, PFN_vkCmdSetAlphaToCoverageEnableEXT, "vkCmdSetAlphaToCoverageEnableEXT", nullptr)
    XPS360_DT_FN(set_blend, PFN_vkCmdSetColorBlendEnableEXT, "vkCmdSetColorBlendEnableEXT", nullptr)
    XPS360_DT_FN(set_blend_eq, PFN_vkCmdSetColorBlendEquationEXT, "vkCmdSetColorBlendEquationEXT", nullptr)
    XPS360_DT_FN(set_write_mask, PFN_vkCmdSetColorWriteMaskEXT, "vkCmdSetColorWriteMaskEXT", nullptr)
    XPS360_DT_FN(set_topology, PFN_vkCmdSetPrimitiveTopology, "vkCmdSetPrimitiveTopology", "vkCmdSetPrimitiveTopologyEXT")
    XPS360_DT_FN(set_restart, PFN_vkCmdSetPrimitiveRestartEnable, "vkCmdSetPrimitiveRestartEnable", "vkCmdSetPrimitiveRestartEnableEXT")
    XPS360_DT_FN(set_vertex_input, PFN_vkCmdSetVertexInputEXT, "vkCmdSetVertexInputEXT", nullptr)
    XPS360_DT_FN(begin_rendering, PFN_vkCmdBeginRendering, "vkCmdBeginRendering", "vkCmdBeginRenderingKHR")
    XPS360_DT_FN(end_rendering, PFN_vkCmdEndRendering, "vkCmdEndRendering", "vkCmdEndRenderingKHR")
#undef XPS360_DT_FN
    // Only when the matching feature is on (as the 5s probe).
    set_depth_clamp = reinterpret_cast<PFN_vkCmdSetDepthClampEnableEXT>(
        gpa(dev, "vkCmdSetDepthClampEnableEXT"));
    set_sample_locations =
        reinterpret_cast<PFN_vkCmdSetSampleLocationsEnableEXT>(
            gpa(dev, "vkCmdSetSampleLocationsEnableEXT"));
    return ok;
  }

  // The probe's constants: system constants with alpha test "always", no
  // alpha to coverage, no gamma, no 7e3, colour exponent biases 1 / 2 /
  // 0.5 / 1; 256 pixel float constants with mixed values (zeros of both
  // signs, a denormal, infinities, one NaN, large and small magnitudes).
  void FillConstants(uint8_t* p) {
    using ST = SpirvShaderTranslator;
    std::memset(p, 0, xps360_dtp::kUboSlot * 6);
    auto* sys = reinterpret_cast<ST::SystemConstants*>(p);
    sys->flags = 7u << ST::kSysFlag_AlphaPassIfLess_Shift;
    sys->color_exp_bias[0] = 1.0f;
    sys->color_exp_bias[1] = 2.0f;
    sys->color_exp_bias[2] = 0.5f;
    sys->color_exp_bias[3] = 1.0f;
    float* fc = reinterpret_cast<float*>(
        p + xps360_dtp::kUboSlot * ST::kConstantBufferFloatPixel);
    for (uint32_t i = 0; i < 256 * 4; ++i) {
      const int k = int((i * 2654435761u) >> 20) % 41 - 20;
      fc[i] = float(k) * 0.173f + float(i % 7) * 0.031f;
    }
    const uint32_t special[] = {0x00000000u, 0x80000000u, 0x00000400u,
                                0x7F800000u, 0xFF800000u, 0x7FC00000u,
                                0x7E967699u, 0x0D000000u, 0x3F800000u,
                                0xBF800000u};
    for (uint32_t i = 0; i < sizeof(special) / 4; ++i) {
      // Specials in a few constants' components, not in every one.
      std::memcpy(&fc[(i * 37 % 64) * 4 + (i % 4)], &special[i], 4);
    }
  }

  bool Setup() {
    using namespace ui::vulkan;
    const VulkanDevice::Functions& dfn = vd->functions();
    if (!vd->xps360_shader_object_) {
      XELOGW("XPS360 dt: off - shader objects are not enabled on the device "
             "(ps5_shader_objects)");
      return false;
    }
    if (!LoadFunctions()) {
      return false;
    }
    if (!cache->command_processor_.Xps360SsStageSetLayouts(false, 0, 0,
                                                            set_layouts)) {
      XELOGW("XPS360 dt: off - no set layouts");
      return false;
    }
    VkPipelineLayoutCreateInfo lci = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.setLayoutCount = 4;
    lci.pSetLayouts = set_layouts;
    if (dfn.vkCreatePipelineLayout(dev, &lci, nullptr, &layout) != VK_SUCCESS) {
      return false;
    }
    // Constants: one host-visible buffer, one slot per binding.
    if (!util::CreateDedicatedAllocationBuffer(
            vd, xps360_dtp::kUboSlot * 6, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            util::MemoryPurpose::kUpload, ubo, ubo_mem)) {
      return false;
    }
    void* mapped = nullptr;
    if (dfn.vkMapMemory(dev, ubo_mem, 0, VK_WHOLE_SIZE, 0, &mapped) !=
        VK_SUCCESS) {
      return false;
    }
    FillConstants(static_cast<uint8_t*>(mapped));
    VkMappedMemoryRange mr = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    mr.memory = ubo_mem;
    mr.size = VK_WHOLE_SIZE;
    dfn.vkFlushMappedMemoryRanges(dev, 1, &mr);
    dfn.vkUnmapMemory(dev, ubo_mem);
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 6};
    VkDescriptorPoolCreateInfo pci = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pci.maxSets = 1;
    pci.poolSizeCount = 1;
    pci.pPoolSizes = &ps;
    if (dfn.vkCreateDescriptorPool(dev, &pci, nullptr, &pool) != VK_SUCCESS) {
      return false;
    }
    VkDescriptorSetAllocateInfo ai = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &set_layouts[SpirvShaderTranslator::kDescriptorSetConstants];
    if (dfn.vkAllocateDescriptorSets(dev, &ai, &constants_set) != VK_SUCCESS) {
      return false;
    }
    VkDescriptorBufferInfo bi[6];
    VkWriteDescriptorSet wr[6];
    for (uint32_t i = 0; i < 6; ++i) {
      bi[i] = {ubo, VkDeviceSize(xps360_dtp::kUboSlot) * i,
               VkDeviceSize(xps360_dtp::kUboSlot)};
      wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      wr[i].dstSet = constants_set;
      wr[i].dstBinding = i;
      wr[i].descriptorCount = 1;
      wr[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
      wr[i].pBufferInfo = &bi[i];
    }
    dfn.vkUpdateDescriptorSets(dev, 6, wr, 0, nullptr);
    // Targets + readback.
    for (uint32_t i = 0; i < xps360_dtp::kRts; ++i) {
      VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
      ic.imageType = VK_IMAGE_TYPE_2D;
      ic.format = VK_FORMAT_R32G32B32A32_SFLOAT;
      ic.extent = {xps360_dtp::kW, xps360_dtp::kH, 1};
      ic.mipLevels = 1;
      ic.arrayLayers = 1;
      ic.samples = VK_SAMPLE_COUNT_1_BIT;
      ic.tiling = VK_IMAGE_TILING_OPTIMAL;
      ic.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
      if (!util::CreateDedicatedAllocationImage(
              vd, ic, util::MemoryPurpose::kDeviceLocal, img[i], img_mem[i])) {
        return false;
      }
      VkImageViewCreateInfo vci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
      vci.image = img[i];
      vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
      vci.format = ic.format;
      vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      if (dfn.vkCreateImageView(dev, &vci, nullptr, &view[i]) != VK_SUCCESS) {
        return false;
      }
    }
    if (!util::CreateDedicatedAllocationBuffer(
            vd, VkDeviceSize(xps360_dtp::kW) * xps360_dtp::kH * 16 * xps360_dtp::kRts,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT, util::MemoryPurpose::kReadback,
            rb, rb_mem)) {
      return false;
    }
    VkCommandPoolCreateInfo cpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = vd->queue_family_graphics_compute();
    if (dfn.vkCreateCommandPool(dev, &cpi, nullptr, &cmd_pool) != VK_SUCCESS) {
      return false;
    }
    VkCommandBufferAllocateInfo cai = {
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = cmd_pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    if (dfn.vkAllocateCommandBuffers(dev, &cai, &cmd) != VK_SUCCESS) {
      return false;
    }
    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (dfn.vkCreateFence(dev, &fci, nullptr, &fence) != VK_SUCCESS) {
      return false;
    }
    // The probe's own three SPIR-V shaders (templates of the sanity checks).
    const std::vector<uint32_t> vs = xps360_dt::ProbeVertexSpirv();
    const std::vector<uint32_t> psc = xps360_dt::ProbeFragmentSpirv(false);
    const std::vector<uint32_t> pss = xps360_dt::ProbeFragmentSpirv(true);
    probe_vs = Spirv(false, vs.data(), vs.size() * 4);
    probe_ps_const = Spirv(true, psc.data(), psc.size() * 4);
    probe_ps_show = Spirv(true, pss.data(), pss.size() * 4);
    if (!probe_vs || !probe_ps_const || !probe_ps_show) {
      XELOGW("XPS360 dt: off - the probe's own shaders did not compile");
      return false;
    }
    return true;
  }

  void Teardown() {
    const ui::vulkan::VulkanDevice::Functions& dfn = vd->functions();
    if (destroy) {
      for (VkShaderEXT s : {probe_vs, probe_ps_const, probe_ps_show}) {
        if (s) destroy(dev, s, nullptr);
      }
    }
    if (fence) dfn.vkDestroyFence(dev, fence, nullptr);
    if (cmd_pool) dfn.vkDestroyCommandPool(dev, cmd_pool, nullptr);
    if (rb) dfn.vkDestroyBuffer(dev, rb, nullptr);
    if (rb_mem) dfn.vkFreeMemory(dev, rb_mem, nullptr);
    for (uint32_t i = 0; i < xps360_dtp::kRts; ++i) {
      if (view[i]) dfn.vkDestroyImageView(dev, view[i], nullptr);
      if (img[i]) dfn.vkDestroyImage(dev, img[i], nullptr);
      if (img_mem[i]) dfn.vkFreeMemory(dev, img_mem[i], nullptr);
    }
    if (pool) dfn.vkDestroyDescriptorPool(dev, pool, nullptr);
    if (ubo) dfn.vkDestroyBuffer(dev, ubo, nullptr);
    if (ubo_mem) dfn.vkFreeMemory(dev, ubo_mem, nullptr);
    if (layout) dfn.vkDestroyPipelineLayout(dev, layout, nullptr);
  }

  // ---------------------------------------------------------------- objects
  VkShaderEXT Make(bool fragment, VkShaderCodeTypeEXT type, const void* code,
                   size_t size, VkResult* result = nullptr) {
    VkShaderCreateInfoEXT ci = {VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT};
    ci.stage =
        fragment ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT;
    ci.nextStage = fragment ? 0 : VK_SHADER_STAGE_FRAGMENT_BIT;
    ci.codeType = type;
    ci.codeSize = size;
    ci.pCode = code;
    ci.pName = "main";
    ci.setLayoutCount = 4;
    ci.pSetLayouts = set_layouts;
    VkShaderEXT s = VK_NULL_HANDLE;
    const VkResult r = create(dev, 1, &ci, nullptr, &s);
    if (result) *result = r;
    return r == VK_SUCCESS ? s : VK_NULL_HANDLE;
  }
  VkShaderEXT Spirv(bool fragment, const void* code, size_t size) {
    return Make(fragment, VK_SHADER_CODE_TYPE_SPIRV_EXT, code, size);
  }
  bool Blob(VkShaderEXT s, std::vector<uint8_t>& out) {
    size_t n = 0;
    if (get_binary(dev, s, &n, nullptr) != VK_SUCCESS || !n) return false;
    out.resize(n);
    return get_binary(dev, s, &n, out.data()) == VK_SUCCESS;
  }

  // ---------------------------------------------------------------- drawing
  // One full-screen triangle into |rts| RGBA32F targets (cleared to a
  // canary), read back into |out| (rts * 64 * 64 * 4 words).
  bool Draw(VkShaderEXT vs, VkShaderEXT ps, uint32_t rts,
            std::vector<uint32_t>& out) {
    using namespace ui::vulkan;
    const VulkanDevice::Functions& dfn = vd->functions();
    if (gpu_lost) return false;
    dfn.vkResetCommandPool(dev, cmd_pool, 0);
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    dfn.vkBeginCommandBuffer(cmd, &bi);
    VkImageMemoryBarrier b[xps360_dtp::kRts];
    for (uint32_t i = 0; i < rts; ++i) {
      b[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
      b[i].srcQueueFamilyIndex = b[i].dstQueueFamilyIndex =
          VK_QUEUE_FAMILY_IGNORED;
      b[i].image = img[i];
      b[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      b[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      b[i].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      b[i].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    }
    dfn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                             0, nullptr, 0, nullptr, rts, b);
    VkRenderingAttachmentInfo att[xps360_dtp::kRts];
    for (uint32_t i = 0; i < rts; ++i) {
      att[i] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
      att[i].imageView = view[i];
      att[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      att[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      att[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      att[i].clearValue.color.uint32[0] = 0x7FBADBADu;  // canary NaN
      att[i].clearValue.color.uint32[1] = 0x7FBADBADu;
      att[i].clearValue.color.uint32[2] = 0x7FBADBADu;
      att[i].clearValue.color.uint32[3] = 0x7FBADBADu;
    }
    VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {xps360_dtp::kW, xps360_dtp::kH}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = rts;
    ri.pColorAttachments = att;
    begin_rendering(cmd, &ri);
    VkViewport vp = {0.f, 0.f, float(xps360_dtp::kW), float(xps360_dtp::kH),
                     0.f, 1.f};
    VkRect2D sc = {{0, 0}, {xps360_dtp::kW, xps360_dtp::kH}};
    set_viewport(cmd, 1, &vp);
    set_scissor(cmd, 1, &sc);
    set_discard(cmd, VK_FALSE);
    set_cull(cmd, VK_CULL_MODE_NONE);
    set_front(cmd, VK_FRONT_FACE_COUNTER_CLOCKWISE);
    set_depth_test(cmd, VK_FALSE);
    set_depth_write(cmd, VK_FALSE);
    set_depth_op(cmd, VK_COMPARE_OP_ALWAYS);
    set_depth_bounds(cmd, VK_FALSE);
    set_depth_bias(cmd, VK_FALSE);
    set_stencil(cmd, VK_FALSE);
    set_polygon(cmd, VK_POLYGON_MODE_FILL);
    set_samples(cmd, VK_SAMPLE_COUNT_1_BIT);
    VkSampleMask smask = ~0u;
    set_sample_mask(cmd, VK_SAMPLE_COUNT_1_BIT, &smask);
    set_a2c(cmd, VK_FALSE);
    if (vd->properties().depthClamp && set_depth_clamp) {
      set_depth_clamp(cmd, VK_FALSE);
    }
    if (vd->extensions().ext_EXT_sample_locations && set_sample_locations) {
      set_sample_locations(cmd, VK_FALSE);
    }
    VkBool32 blend[xps360_dtp::kRts] = {};
    VkColorComponentFlags wm[xps360_dtp::kRts];
    VkColorBlendEquationEXT eq[xps360_dtp::kRts];
    for (uint32_t i = 0; i < rts; ++i) {
      wm[i] = 0xF;
      eq[i] = {VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
               VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD};
    }
    set_blend(cmd, 0, rts, blend);
    set_blend_eq(cmd, 0, rts, eq);
    set_write_mask(cmd, 0, rts, wm);
    set_topology(cmd, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    set_restart(cmd, VK_FALSE);
    set_vertex_input(cmd, 0, nullptr, 0, nullptr);
    VkShaderStageFlagBits stages[5] = {
        VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
        VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
        VK_SHADER_STAGE_GEOMETRY_BIT, VK_SHADER_STAGE_FRAGMENT_BIT};
    VkShaderEXT bound[5] = {vs, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
                            ps};
    bind_shaders(cmd, 5, stages, bound);
    const uint32_t dyn_offsets[6] = {};
    dfn.vkCmdBindDescriptorSets(
        cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
        SpirvShaderTranslator::kDescriptorSetConstants, 1, &constants_set, 6,
        dyn_offsets);
    dfn.vkCmdDraw(cmd, 3, 1, 0, 0);
    end_rendering(cmd);
    for (uint32_t i = 0; i < rts; ++i) {
      b[i].oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      b[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
      b[i].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
      b[i].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    }
    dfn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, rts, b);
    for (uint32_t i = 0; i < rts; ++i) {
      VkBufferImageCopy cp = {};
      cp.bufferOffset = VkDeviceSize(i) * xps360_dtp::kW * xps360_dtp::kH * 16;
      cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      cp.imageExtent = {xps360_dtp::kW, xps360_dtp::kH, 1};
      dfn.vkCmdCopyImageToBuffer(cmd, img[i],
                                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1,
                                 &cp);
    }
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    dfn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr,
                             0, nullptr);
    dfn.vkEndCommandBuffer(cmd);
    dfn.vkResetFences(dev, 1, &fence);
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VkResult r;
    {
      VulkanDevice::Queue::Acquisition qa =
          vd->AcquireQueue(vd->queue_family_graphics_compute(), 0);
      r = dfn.vkQueueSubmit(qa.queue(), 1, &si, fence);
    }
    if (r != VK_SUCCESS) {
      XELOGW("XPS360 dt: submit failed ({})", int(r));
      return false;
    }
    r = dfn.vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ull);
    if (r != VK_SUCCESS) {
      XELOGW("XPS360 dt: draw did not finish in 5 s ({}) - the probe stops "
             "drawing",
             int(r));
      gpu_lost = true;
      return false;
    }
    void* mapped = nullptr;
    dfn.vkMapMemory(dev, rb_mem, 0, VK_WHOLE_SIZE, 0, &mapped);
    VkMappedMemoryRange mr = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    mr.memory = rb_mem;
    mr.size = VK_WHOLE_SIZE;
    dfn.vkInvalidateMappedMemoryRanges(dev, 1, &mr);
    const size_t words = size_t(rts) * xps360_dtp::kW * xps360_dtp::kH * 4;
    out.assign(static_cast<const uint32_t*>(mapped),
               static_cast<const uint32_t*>(mapped) + words);
    dfn.vkUnmapMemory(dev, rb_mem);
    return true;
  }

  static xps360_dtp::Compare CompareWords(const std::vector<uint32_t>& a,
                                          const std::vector<uint32_t>& b,
                                          uint32_t rt_mask) {
    xps360_dtp::Compare c;
    const size_t per_rt = size_t(xps360_dtp::kW) * xps360_dtp::kH * 4;
    for (uint32_t rt = 0; rt < xps360_dtp::kRts; ++rt) {
      if (!(rt_mask >> rt & 1)) continue;
      for (size_t i = 0; i < per_rt; ++i) {
        const size_t k = rt * per_rt + i;
        if (k >= a.size() || k >= b.size()) break;
        ++c.values;
        if (a[k] == b[k]) continue;
        ++c.differ;
        float fa, fb;
        std::memcpy(&fa, &a[k], 4);
        std::memcpy(&fb, &b[k], 4);
        if (std::isnan(fa) && std::isnan(fb)) {
          ++c.nan_only;
        } else {
          const double e = std::isfinite(fa) && std::isfinite(fb)
                               ? std::fabs(double(fa) - double(fb))
                               : INFINITY;
          c.max_error = std::max(c.max_error, e);
        }
        if (c.first_rt < 0) {
          c.first_rt = int(rt);
          c.first_x = uint32_t(i / 4) % xps360_dtp::kW;
          c.first_y = uint32_t(i / 4) / xps360_dtp::kW;
          c.first_a = a[k];
          c.first_b = b[k];
        }
      }
    }
    return c;
  }
  static std::string Describe(const xps360_dtp::Compare& c) {
    if (!c.differ) return fmt::format("EQUAL ({} words)", c.values);
    if (c.equal())
      return fmt::format("EQUAL except NaN bits in {} of {} words", c.nan_only,
                         c.values);
    return fmt::format(
        "MISMATCH: {} of {} words differ ({} NaN-only), max error {}, first "
        "RT{} pixel ({},{}) today {:08X} direct {:08X}",
        c.differ, c.values, c.nan_only, c.max_error, c.first_rt, c.first_x,
        c.first_y, c.first_a, c.first_b);
  }

  // ---------------------------------------------------------------- checks
  void SanityPs() {
    xps360_dt::Template t;
    std::vector<uint8_t> blob;
    if (!Blob(probe_ps_const, blob) ||
        !xps360_dt::ParseTemplate(blob.data(), blob.size(),
                                  xps360_dt::R::kStageFragment, t)) {
      SetSanity(sanity_ps, "template unreadable: " + t.error);
      XELOGW("XPS360 dt: sanity PS - {}", sanity_ps);
      return;
    }
    LogTemplate("sanity PS template", t);
    std::vector<uint32_t> code;
    uint32_t nv = 0, ns = 0;
    std::string err;
    std::vector<uint8_t> direct_blob;
    if (!xps360_dt::EmitConstColorPs(t, xps360_dt::kProbeConstColor, code, nv,
                                     ns, err) ||
        !xps360_dt::BuildBlob(t, code, nv, ns, direct_blob)) {
      SetSanity(sanity_ps, "not written: " + err);
      XELOGW("XPS360 dt: sanity PS - {}", sanity_ps);
      return;
    }
    VkResult r;
    const uint64_t t0 = xps360_dtp::NowNs();
    VkShaderEXT direct = Make(true, VK_SHADER_CODE_TYPE_BINARY_EXT,
                              direct_blob.data(), direct_blob.size(), &r);
    const uint64_t t1 = xps360_dtp::NowNs();
    if (!direct) {
      SetSanity(sanity_ps, fmt::format("vkCreateShadersEXT(BINARY) = {}", int(r)));
      XELOGW("XPS360 dt: sanity PS - {}", sanity_ps);
      return;
    }
    std::vector<uint32_t> a, b;
    if (Draw(probe_vs, probe_ps_const, 1, a) &&
        Draw(probe_vs, direct, 1, b)) {
      xps360_dtp::Compare c = CompareWords(a, b, 1);
      // Today's output must be the constant itself (the check checks itself).
      uint32_t expect[4];
      std::memcpy(expect, xps360_dt::kProbeConstColor, 16);
      const bool today_right = a.size() >= 4 && a[0] == expect[0] &&
                               a[1] == expect[1] && a[2] == expect[2] &&
                               a[3] == expect[3];
      SetSanity(sanity_ps, fmt::format("{} - {} instructions, direct create {:.0f} us, "
                              "today's pixel 0 {}",
                              Describe(c), code.size(), (t1 - t0) / 1e3,
                              today_right ? "is the constant" : "WRONG"));
    } else {
      SetSanity(sanity_ps, "draw failed");
    }
    XELOGI("XPS360 dt: sanity PS (constant colour, epilog jump): {}",
           sanity_ps);
    destroy(dev, direct, nullptr);
  }

  void SanityVs() {
    xps360_dt::Template t;
    std::vector<uint8_t> blob;
    if (!Blob(probe_vs, blob) ||
        !xps360_dt::ParseTemplate(blob.data(), blob.size(),
                                  xps360_dt::R::kStageVertex, t)) {
      SetSanity(sanity_vs, "template unreadable: " + t.error);
      XELOGW("XPS360 dt: sanity VS - {}", sanity_vs);
      return;
    }
    LogTemplate("sanity VS template", t);
    std::vector<uint32_t> code;
    uint32_t nv = 0, ns = 0;
    std::string err;
    std::vector<uint8_t> direct_blob;
    if (!xps360_dt::EmitPassThroughVs(t, code, nv, ns, err) ||
        !xps360_dt::BuildBlob(t, code, nv, ns, direct_blob)) {
      SetSanity(sanity_vs, "not written: " + err);
      XELOGW("XPS360 dt: sanity VS - {}", sanity_vs);
      return;
    }
    VkResult r;
    VkShaderEXT direct = Make(false, VK_SHADER_CODE_TYPE_BINARY_EXT,
                              direct_blob.data(), direct_blob.size(), &r);
    if (!direct) {
      SetSanity(sanity_vs, fmt::format("vkCreateShadersEXT(BINARY) = {}", int(r)));
      XELOGW("XPS360 dt: sanity VS - {}", sanity_vs);
      return;
    }
    XELOGI("XPS360 dt: VS sanity starting (direct NGG vertex shader, {} "
           "instructions) - if the console hangs right now, it was this draw",
           code.size());
    std::vector<uint32_t> a, b;
    if (Draw(probe_vs, probe_ps_show, 4, a) &&
        Draw(direct, probe_ps_show, 4, b)) {
      SetSanity(sanity_vs, Describe(CompareWords(a, b, 0xF)));
    } else {
      SetSanity(sanity_vs, gpu_lost ? "draw did not finish" : "draw failed");
    }
    XELOGI("XPS360 dt: sanity VS (pass-through, NGG + primitive ID, 16 "
           "interpolators shown by a SPIR-V PS): {}",
           sanity_vs);
    destroy(dev, direct, nullptr);
  }

  void LogTemplate(const char* what, const xps360_dt::Template& t) {
    bool hi_found;
    const uint32_t hi = xps360_dt::Address32Hi(t, &hi_found);
    XELOGI("XPS360 dt: {}: wave{} vgprs {} sgprs {} lds {} float_mode {:X} "
           "rsrc1 {:08X} rsrc2 {:08X} ps_input_ena {:X} user SGPRs {} ngg {} "
           "pass-through {} culling {} primitive ID {} epilog {} params {} "
           "code {} bytes, address hi {:X} ({})",
           what, t.wave_size, t.num_vgprs, t.num_sgprs, t.lds_size,
           t.float_mode, t.rsrc1, t.rsrc2, t.ps_input_ena, t.num_user_sgprs,
           t.is_ngg, t.ngg_passthrough, t.ngg_culling, t.export_prim_id,
           t.has_epilog, t.param_exports, t.exec_size, hi,
           hi_found ? "from its code" : "pinned driver value");
  }

  void CheckPixelShader(SpirvShaderTranslator& translator,
                        xps360_dt::DirectPixelTranslator& dt, Job& job) {
    StringBuffer disasm;
    VulkanShader clone(vd, xenos::ShaderType::kPixel, job.hash,
                       job.ucode.data(), job.ucode.size(),
                       std::endian::native);
    clone.AnalyzeUcode(disasm);
    std::string why;
    if (!xps360_dt::DirectPixelTranslator::Covers(clone, why)) {
      Refuse(job.hash, why);
      return;
    }
    const uint64_t mod = xps360_dt::ProbePixelModification(clone);
    auto* tr = static_cast<VulkanShader::VulkanTranslation*>(
        clone.GetOrCreateTranslation(mod));
    if (!tr || !translator.TranslateAnalyzedShader(*tr)) {
      Refuse(job.hash, "SPIR-V translation failed");
      return;
    }
    const std::vector<uint8_t>& spirv = tr->translated_binary();
    const uint64_t t0 = xps360_dtp::NowNs();
    VkShaderEXT today = Spirv(true, spirv.data(), spirv.size());
    const uint64_t t1 = xps360_dtp::NowNs();
    if (!today) {
      Refuse(job.hash, "today's stage object failed");
      return;
    }
    a_tmpl_ns.fetch_add(t1 - t0, std::memory_order_relaxed);
    std::vector<uint8_t> blob;
    xps360_dt::Template t;
    if (!Blob(today, blob) ||
        !xps360_dt::ParseTemplate(blob.data(), blob.size(),
                                  xps360_dt::R::kStageFragment, t)) {
      Refuse(job.hash, "template unreadable: " + t.error);
      destroy(dev, today, nullptr);
      return;
    }
    // Direct code from the same parsed ucode (own translation object).
    const uint64_t e0 = xps360_dtp::NowNs();
    auto* tr2 = clone.GetOrCreateTranslation(mod | (uint64_t(1) << 63));
    dt.SetTemplate(&t, mod);
    bool ok = tr2 && dt.TranslateAnalyzedShader(*tr2) && dt.ok();
    std::vector<uint8_t> direct_blob;
    ok = ok && xps360_dt::BuildBlob(t, dt.code(), dt.num_vgprs(),
                                    dt.num_sgprs(), direct_blob);
    const uint64_t e1 = xps360_dtp::NowNs();
    if (!ok) {
      Refuse(job.hash, "direct: " + (dt.ok() ? std::string("blob") : dt.error()));
      destroy(dev, today, nullptr);
      return;
    }
    VkResult r;
    const uint64_t c0 = xps360_dtp::NowNs();
    VkShaderEXT direct = Make(true, VK_SHADER_CODE_TYPE_BINARY_EXT,
                              direct_blob.data(), direct_blob.size(), &r);
    const uint64_t c1 = xps360_dtp::NowNs();
    a_tried.fetch_add(1, std::memory_order_relaxed);
    a_emit_ns.fetch_add(e1 - e0, std::memory_order_relaxed);
    Max(a_emit_max_ns, e1 - e0);
    a_instr.fetch_add(dt.instructions(), std::memory_order_relaxed);
    if (!direct) {
      a_failed.fetch_add(1, std::memory_order_relaxed);
      XELOGW("XPS360 dt: PS {:016X}: vkCreateShadersEXT(BINARY) = {}",
             job.hash, int(r));
      destroy(dev, today, nullptr);
      return;
    }
    a_create_ns.fetch_add(c1 - c0, std::memory_order_relaxed);
    Max(a_create_max_ns, c1 - c0);
    const uint32_t written = clone.writes_color_targets() & 0xF;
    const uint32_t rts = 32 - __builtin_clz(written);
    std::vector<uint32_t> a, b;
    std::string result;
    bool mismatch = false;
    if (Draw(probe_vs, today, rts, a) && Draw(probe_vs, direct, rts, b)) {
      const xps360_dtp::Compare c = CompareWords(a, b, written);
      result = Describe(c);
      if (!c.differ) {
        a_equal.fetch_add(1, std::memory_order_relaxed);
      } else if (c.equal()) {
        a_equal_nan.fetch_add(1, std::memory_order_relaxed);
      } else {
        a_mismatch.fetch_add(1, std::memory_order_relaxed);
        mismatch = true;
      }
    } else {
      a_failed.fetch_add(1, std::memory_order_relaxed);
      result = gpu_lost ? "draw did not finish" : "draw failed";
      mismatch = true;
    }
    if (mismatch || lines.fetch_add(1, std::memory_order_relaxed) < 400) {
      XELOGI("XPS360 dt: PS {:016X}: {} instructions, {} VGPRs, emit {:.1f} "
             "us, template (today's object) {:.1f} ms, direct create {:.0f} us, "
             "targets {:X}: {}{}",
             job.hash, dt.instructions(), dt.num_vgprs(), (e1 - e0) / 1e3,
             (t1 - t0) / 1e6, (c1 - c0) / 1e3, written, result,
             mismatch ? " -> refused for this run" : "");
    }
    destroy(dev, direct, nullptr);
    destroy(dev, today, nullptr);
  }

  void Main() {
    xe::threading::set_name("XPS360 dt probe");
    scePthreadSetprio(pthread_self(), 740);
    std::unique_ptr<SpirvShaderTranslator> translator;
    xps360_dt::DirectPixelTranslator dt;
    bool vs_done = !vs_check;
    for (;;) {
      Job job;
      bool have = false;
      {
        std::unique_lock<std::mutex> lock(mutex);
        cond.wait_for(lock, std::chrono::seconds(1),
                      [&] { return stop || !queue.empty(); });
        if (stop) return;
        if (!queue.empty()) {
          job = std::move(queue.front());
          queue.pop_front();
          have = true;
        }
      }
      if (!ready) {
        if (!have) continue;
        // First job: everything is set up by now (a draw loaded a shader).
        if (!Setup()) {
          XELOGW("XPS360 dt: setup failed - the probe stays idle");
          std::lock_guard<std::mutex> lock(mutex);
          stop = true;
          return;
        }
        ready = true;
        translator = cache->CreateTranslator();
        translator->Xps360SetFixedInterfaceLocations(true);
        SanityPs();
      }
      if (gpu_lost) continue;
      if (have) {
        xps360_cch::Scope xps360_cch_scope;
        CheckPixelShader(*translator, dt, job);
      } else if (!vs_done &&
                 xps360_dtp::NowNs() - start_ns > 30000000000ull) {
        vs_done = true;
        SanityVs();
      }
    }
  }
};

void VulkanPipelineCache::Xps360DtInit() {
  if (!cvars::ps5_direct_probe || xps360_dt_) {
    return;
  }
  auto* s = new Xps360DtState();
  s->cache = this;
  s->vd = command_processor_.GetVulkanDevice();
  s->dev = s->vd->device();
  s->vs_check = cvars::ps5_direct_probe_vs;
  s->start_ns = xps360_dtp::NowNs();
  xps360_dt_ = s;
  s->thread = std::thread([s] { s->Main(); });
  XELOGI("XPS360 dt: on - direct translator probe (dt-a): every covered "
         "pixel shader the game loads is drawn off screen twice (today's "
         "stage object / direct code) and compared; nothing reaches the "
         "screen. Coverage: ALU-only pixel shaders (no textures, kill, "
         "flow control, predication, relative addressing, depth output); "
         "VS check {}",
         s->vs_check ? "on (30 s after start)" : "off");
}

void VulkanPipelineCache::Xps360DtShutdown() {
  Xps360DtState* s = xps360_dt_;
  if (!s) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(s->mutex);
    s->stop = true;
  }
  s->cond.notify_all();
  if (s->thread.joinable()) {
    s->thread.join();
  }
  s->Teardown();
  delete s;
  xps360_dt_ = nullptr;
}

void VulkanPipelineCache::Xps360DtNote(VulkanShader* shader) {
  Xps360DtState* s = xps360_dt_;
  if (shader->type() != xenos::ShaderType::kPixel) {
    return;
  }
  s->a_loaded.fetch_add(1, std::memory_order_relaxed);
  std::lock_guard<std::mutex> lock(s->mutex);
  if (s->stop || s->queue.size() >= 4096 ||
      !s->seen.insert(shader->ucode_data_hash()).second) {
    return;
  }
  s->queue.push_back(
      {shader->ucode_data_hash(),
       std::vector<uint32_t>(shader->ucode_dwords(),
                             shader->ucode_dwords() + shader->ucode_dword_count())});
  s->cond.notify_one();
}

void VulkanPipelineCache::Xps360DtSwap(uint64_t frame) {
  Xps360DtState* s = xps360_dt_;
  if (!s || ++s->log_swaps < 256) {
    return;
  }
  s->log_swaps = 0;
  const uint64_t tried = s->a_tried.load(std::memory_order_relaxed);
  std::string reasons, sanity_ps, sanity_vs;
  uint64_t refused = 0;
  {
    std::lock_guard<std::mutex> lock(s->reasons_mutex);
    sanity_ps = s->sanity_ps;
    sanity_vs = s->sanity_vs;
    for (const auto& r : s->reasons) {
      refused += r.second;
      reasons += fmt::format("{}{} {}", reasons.empty() ? "" : ", ", r.second,
                             r.first);
    }
  }
  const uint64_t stamp = tried * 1000003ull + refused;
  if (stamp == s->log_stamp) {
    return;
  }
  s->log_stamp = stamp;
  size_t waiting;
  {
    std::lock_guard<std::mutex> lock(s->mutex);
    waiting = s->queue.size();
  }
  const double n = double(std::max<uint64_t>(tried, 1));
  XELOGI(
      "XPS360 dt: frame {} | pixel shaders loaded {}, waiting {} | tried {}: "
      "equal {}, equal but NaN bits {}, MISMATCH {}, failed {} | emit mean "
      "{:.1f} us max {:.1f} us ({:.0f} instructions mean) | direct create mean "
      "{:.0f} us max {:.0f} us | today's object compile mean {:.1f} ms | "
      "refused {}: {} | sanity PS: {} | sanity VS: {}",
      frame, s->a_loaded.load(std::memory_order_relaxed), waiting, tried,
      s->a_equal.load(std::memory_order_relaxed),
      s->a_equal_nan.load(std::memory_order_relaxed),
      s->a_mismatch.load(std::memory_order_relaxed),
      s->a_failed.load(std::memory_order_relaxed),
      s->a_emit_ns.load(std::memory_order_relaxed) / n / 1e3,
      s->a_emit_max_ns.load(std::memory_order_relaxed) / 1e3,
      s->a_instr.load(std::memory_order_relaxed) / n,
      s->a_create_ns.load(std::memory_order_relaxed) / n / 1e3,
      s->a_create_max_ns.load(std::memory_order_relaxed) / 1e3,
      s->a_tmpl_ns.load(std::memory_order_relaxed) / n / 1e6, refused,
      reasons.empty() ? "none" : reasons, sanity_ps, sanity_vs);
}
