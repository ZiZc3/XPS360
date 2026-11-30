// XPS360 vss (SpeedShader v1.1): vertex stand-ins. Included at the end of
// vulkan_pipeline_cache.cc inside namespace xe::gpu::vulkan, after
// xps360_ss_stages.inc (patch section "vss"). Switch: ps5_vs_standin
// (xps360_ss_cvars.inc), OFF. Does not need ps5_speedshader; it needs
// ps5_dead_raster (the draws it serves) and ps5_late_bind (where it hooks).
//
// The problem (SPEEDSHADER-VS-STUDY.md, PROGRESS ss-c): the worst freezes left
// in Halo 3 are the first compiles of a few giant vertex shaders drawn
// without a pixel shader (memory export, point lists). The disc holds their
// bodies (vertex-fetch instructions blank); D3D fills the fetches in at run
// time, so the real hash is never known ahead.
//
// What this does:
//  - radar (kernel/xps360_ss_radar.inc, xps360_ss::vs_sink): every vertex
//    microcode the scan thread finds in the game's files comes here; one
//    entry per body hash (fetches zeroed);
//  - a body that exports to memory is translated in the "layout as data"
//    fetch mode (gpu/xps360_vss_fetch.inc) and compiled into a vertex-only
//    rasterizer-discard pipeline on one low-priority thread, biggest first -
//    BEFORE the game draws with it. No attachment state is needed for such a
//    pipeline (dynamic rendering + rasterizer discard), so nothing about the
//    draw is guessed except the vertex modification (the default of a
//    point-list draw; checked at the draw) and the pipeline layout (from the
//    body's own texture bindings; checked at the draw);
//  - at a draw whose real pipeline is still compiling (the 7s decision,
//    dead-raster draws only): the real shader's fetches are mapped to the
//    disc body's on the CPU (xps360_vss_layout.h, exactness rules - refused
//    otherwise), the block goes into a slot of a small uniform buffer, and
//    the draw is recorded with the stand-in pipeline + that slot as set 4.
//    No wait. The real pipeline is built on the creation threads as always
//    and every later draw uses it as soon as it exists.
// Stand-ins live only here: nothing is written to the shader storage, the
// pipeline storage or Edge's VkPipelineCache (the driver's own disk cache
// keys them by their own code).

static_assert(xps360_vss::kDescriptorSet ==
                  uint32_t(SpirvShaderTranslator::kDescriptorSetCount),
              "The fetch-layout block is the set right after Edge's own");

namespace xps360_vss_impl {

inline uint64_t NowNs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}

std::atomic<VulkanPipelineCache::Xps360VssState*> g_state{nullptr};

enum Reason : uint32_t {
  kOk,
  kNoBody,        // the body was never found in the game's files
  kNotExport,     // found, but no stand-in is made for it (see the counters)
  kNotReady,      // found, the stand-in is not compiled yet
  kFailed,        // the stand-in failed to translate / compile
  kRules,         // the exactness rules (xps360_vss::Refusal, counted apart)
  kAnalysis,      // the two programs' analysis differs
  kBindings,      // texture / sampler bindings differ
  kModification,  // the draw's vertex modification is not the stand-in's
  kLayout,        // the draw's pipeline layout is not the stand-in's base
  kSlots,         // no free block slot
  kReasonCount,
};

inline const char* ReasonName(uint32_t reason) {
  static const char* const kNames[kReasonCount] = {
      "ok",
      "body not found on the disc",
      "body found, no stand-in made",
      "stand-in not compiled yet",
      "stand-in failed",
      "exactness rules",
      "analysis differs",
      "bindings differ",
      "modification",
      "pipeline layout",
      "no free slot"};
  return reason < kReasonCount ? kNames[reason] : "?";
}

// What Edge's analysis says about two programs with the same body must be
// the same wherever the translation reads it (the vertex-fetch constant
// bitmap aside: the disc copy names stream 95 only).
bool AnalysisEqual(const Shader& a, const Shader& b) {
  if (a.ucode_dword_count() != b.ucode_dword_count() ||
      a.cf_pair_index_bound() != b.cf_pair_index_bound()) {
    return false;
  }
  const Shader::ConstantRegisterMap& ca = a.constant_register_map();
  const Shader::ConstantRegisterMap& cb = b.constant_register_map();
  if (std::memcmp(ca.float_bitmap, cb.float_bitmap, sizeof(ca.float_bitmap)) ||
      ca.loop_bitmap != cb.loop_bitmap ||
      std::memcmp(ca.bool_bitmap, cb.bool_bitmap, sizeof(ca.bool_bitmap)) ||
      ca.float_count != cb.float_count ||
      ca.float_dynamic_addressing != cb.float_dynamic_addressing) {
    return false;
  }
  if (a.register_static_address_bound() != b.register_static_address_bound() ||
      a.uses_register_dynamic_addressing() !=
          b.uses_register_dynamic_addressing() ||
      a.writes_interpolators() != b.writes_interpolators() ||
      a.writes_point_size_edge_flag_kill_vertex() !=
          b.writes_point_size_edge_flag_kill_vertex() ||
      a.memexport_eM_written() != b.memexport_eM_written() ||
      a.memexport_eM_potentially_written_before_end() !=
          b.memexport_eM_potentially_written_before_end() ||
      a.uses_subroutine_calls() != b.uses_subroutine_calls() ||
      a.memexport_stream_constants() != b.memexport_stream_constants() ||
      a.label_addresses() != b.label_addresses() ||
      a.point_fetch_coordinate_registers() !=
          b.point_fetch_coordinate_registers() ||
      a.uses_texture_fetch_instruction_results() !=
          b.uses_texture_fetch_instruction_results() ||
      a.texture_bindings().size() != b.texture_bindings().size()) {
    return false;
  }
  for (const uint32_t label : a.label_addresses()) {
    if (a.GetRegisterComponentsWrittenBeforeReentering(label) !=
        b.GetRegisterComponentsWrittenBeforeReentering(label)) {
      return false;
    }
  }
  const uint32_t instruction_count = uint32_t(a.ucode_dword_count() / 3);
  for (uint32_t i = 0; i < instruction_count; ++i) {
    if (a.IsAluVectorResultRoundingSensitive(i) !=
            b.IsAluVectorResultRoundingSensitive(i) ||
        a.IsAluScalarResultRoundingSensitive(i) !=
            b.IsAluScalarResultRoundingSensitive(i)) {
      return false;
    }
  }
  const auto& ma = a.cf_memexport_info();
  const auto& mb = b.cf_memexport_info();
  if (ma.size() != mb.size()) {
    return false;
  }
  for (size_t i = 0; i < ma.size(); ++i) {
    if (ma[i].eM_potentially_written_before !=
            mb[i].eM_potentially_written_before ||
        ma[i].eM_potentially_written_by_exec !=
            mb[i].eM_potentially_written_by_exec) {
      return false;
    }
  }
  return true;
}

bool BindingsEqual(const VulkanShader& a, const VulkanShader& b) {
  const auto& ta = a.GetTextureBindingsAfterTranslation();
  const auto& tb = b.GetTextureBindingsAfterTranslation();
  const auto& sa = a.GetSamplerBindingsAfterTranslation();
  const auto& sb = b.GetSamplerBindingsAfterTranslation();
  if (ta.size() != tb.size() || sa.size() != sb.size()) {
    return false;
  }
  for (size_t i = 0; i < ta.size(); ++i) {
    if (ta[i].fetch_constant != tb[i].fetch_constant ||
        ta[i].dimension != tb[i].dimension ||
        ta[i].is_signed != tb[i].is_signed) {
      return false;
    }
  }
  for (size_t i = 0; i < sa.size(); ++i) {
    if (sa[i].fetch_constant != sb[i].fetch_constant ||
        sa[i].mag_filter != sb[i].mag_filter ||
        sa[i].min_filter != sb[i].min_filter ||
        sa[i].mip_filter != sb[i].mip_filter ||
        sa[i].aniso_filter != sb[i].aniso_filter) {
      return false;
    }
  }
  return true;
}

}  // namespace xps360_vss_impl

struct VulkanPipelineCache::Xps360VssState {
  using Modification = SpirvShaderTranslator::Modification;
  static constexpr uint32_t kSlots = 64;
  static constexpr size_t kMaxBodies = 8192;

  enum : uint32_t {
    kFound,     // waiting for the worker's look at it
    kSkipped,   // no stand-in is made (|skip| says why)
    kCompiling,
    kReady,
    kFailedState,
  };
  enum : uint8_t {
    kSkipNone,
    kSkipNotExport,
    kSkipTooMany,
    kSkipDynamic,
    kSkipBudget,
  };

  struct Body {
    uint64_t hash = 0;
    uint64_t order = 0;
    std::vector<uint32_t> ucode;  // host-endian, as on the disc
    std::vector<xps360_vss::Site> sites;
    std::atomic<uint32_t> state{kFound};
    uint8_t skip = kSkipNone;
    // Valid once kReady (written by the worker before the state).
    std::unique_ptr<VulkanShader> shader;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    const PipelineLayoutProvider* base_layout = nullptr;
    uint64_t modification = 0;
    size_t spirv_bytes = 0;
    double translate_ms = 0.0, driver_ms = 0.0;
    uint64_t found_ns = 0, ready_ns = 0;
  };

  // One real vertex shader a draw asked a stand-in for (GPU thread).
  struct Served {
    Body* body = nullptr;
    uint32_t reason = xps360_vss_impl::kOk;
    uint32_t rule = xps360_vss::kExact;
    bool decided = false;  // |reason| is final
    bool swapped = false;
    int32_t slot = -1;
    uint64_t modification = 0;
    uint64_t draws = 0;
    uint64_t first_ns = 0, first_frame = 0;
    const Pipeline* first_pipeline = nullptr;
  };

  VulkanPipelineCache* cache = nullptr;
  const ui::vulkan::VulkanDevice* vd = nullptr;
  VkDevice device = VK_NULL_HANDLE;
  bool force = false, quick = true, yield_on = true, own_radar = false,
       allow_constants = false;
  uint32_t max_compiled = 0;
  int priority = 740;

  // The block slots.
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  uint32_t memory_type = 0;
  VkDeviceSize memory_size = 0;
  uint8_t* mapping = nullptr;
  VkDescriptorSet sets[kSlots] = {};
  uint32_t slots_used = 0;  // GPU thread

  // Guards the body table, the waiting list and the layout map.
  std::mutex mutex;
  std::condition_variable cond;
  std::unordered_map<uint64_t, std::unique_ptr<Body>> bodies;
  std::vector<Body*> waiting;
  std::map<std::pair<VkDescriptorSetLayout, VkDescriptorSetLayout>,
           VkPipelineLayout>
      layouts;
  bool stop = false;
  std::thread worker;

  // GPU thread.
  std::unordered_map<uint64_t, Served> served;
  uint64_t n_draws = 0, n_shaders = 0, n_swaps = 0, n_forced = 0;
  uint64_t n_refused[xps360_vss_impl::kReasonCount] = {};
  uint64_t n_rule[xps360_vss::kRefusalCount] = {};
  uint32_t first_lines = 0, swap_lines = 0;
  uint64_t log_swaps = 0, log_stamp = 0;
  // Any thread.
  std::atomic<uint64_t> a_found{0}, a_duplicates{0}, a_unreadable{0}, a_plain{0},
      a_dropped{0}, a_export{0}, a_compiled{0}, a_failed{0},
      a_skip_not_export{0}, a_skip_too_many{0}, a_skip_dynamic{0},
      a_skip_budget{0}, a_compile_ns{0}, a_worst_ns{0}, a_translate_ns{0},
      a_spirv_bytes{0}, a_yield_ms{0};
  std::atomic<uint32_t> a_ready_lines{0};

  // Scan thread: one vertex microcode found in a game file.
  void Found(const uint8_t* ucode_be, uint32_t size, uint64_t order) {
    if (size < 24 || (size & 3) || size > (2048u * 12 + 12)) {
      a_unreadable.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    std::vector<uint32_t> ucode(size / 4);
    for (size_t i = 0; i < ucode.size(); ++i) {
      ucode[i] = (uint32_t(ucode_be[i * 4]) << 24) |
                 (uint32_t(ucode_be[i * 4 + 1]) << 16) |
                 (uint32_t(ucode_be[i * 4 + 2]) << 8) |
                 uint32_t(ucode_be[i * 4 + 3]);
    }
    std::vector<xps360_vss::Site> sites;
    if (!xps360_vss::FindSites(ucode.data(), ucode.size(), sites)) {
      a_unreadable.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    // Without a vertex fetch the file may not say whether it is a vertex or
    // a pixel shader: only what allocates a memory export is kept (taken as
    // a vertex shader; a pixel shader among them is compiled for nothing
    // and never asked for).
    if (sites.empty() &&
        !xps360_vss::HasMemoryExportAlloc(ucode.data(), ucode.size())) {
      a_plain.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    const uint64_t hash =
        xps360_vss::BodyHash(ucode.data(), ucode.size(), sites);
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (bodies.count(hash)) {
        a_duplicates.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      if (bodies.size() >= kMaxBodies) {
        a_dropped.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      auto body = std::make_unique<Body>();
      body->hash = hash;
      body->order = order;
      body->ucode = std::move(ucode);
      body->sites = std::move(sites);
      body->found_ns = xps360_vss_impl::NowNs();
      waiting.push_back(body.get());
      bodies.emplace(hash, std::move(body));
    }
    a_found.fetch_add(1, std::memory_order_relaxed);
    cond.notify_one();
  }

  static void Sink(const uint8_t* ucode_be, uint32_t size, uint64_t order) {
    if (Xps360VssState* s =
            xps360_vss_impl::g_state.load(std::memory_order_acquire)) {
      s->Found(ucode_be, size, order);
    }
  }

  void Skip(Body* body, uint8_t why, std::atomic<uint64_t>& counter) {
    body->skip = why;
    std::vector<uint32_t>().swap(body->ucode);
    body->shader.reset();
    counter.fetch_add(1, std::memory_order_relaxed);
    body->state.store(kSkipped, std::memory_order_release);
  }

  // The stand-in's pipeline layout: Edge's four sets for a vertex shader with
  // these bindings and no pixel shader, then the block's set.
  VkPipelineLayout LayoutFor(size_t textures, size_t samplers) {
    VkDescriptorSetLayout set_layouts[xps360_vss::kDescriptorSet + 1] = {};
    if (!cache->command_processor_.Xps360SsStageSetLayouts(
            true, textures, samplers, set_layouts)) {
      return VK_NULL_HANDLE;
    }
    set_layouts[xps360_vss::kDescriptorSet] = set_layout;
    const auto key = std::make_pair(
        set_layouts[SpirvShaderTranslator::kDescriptorSetTexturesVertex],
        set_layouts[SpirvShaderTranslator::kDescriptorSetTexturesPixel]);
    std::lock_guard<std::mutex> lock(mutex);
    auto it = layouts.find(key);
    if (it != layouts.end()) {
      return it->second;
    }
    VkPipelineLayoutCreateInfo ci = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    ci.setLayoutCount = xps360_vss::kDescriptorSet + 1;
    ci.pSetLayouts = set_layouts;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    if (vd->functions().vkCreatePipelineLayout(device, &ci, nullptr,
                                               &layout) != VK_SUCCESS) {
      return VK_NULL_HANDLE;
    }
    layouts.emplace(key, layout);
    return layout;
  }

  // Worker: analyses one body and, when it is one a stand-in is made for,
  // translates and compiles it.
  void Compile(SpirvShaderTranslator& translator, StringBuffer& disasm,
               Body* body) {
    // XPS360 cc-b: the job's allocations from an arena of its own (no-op
    // with ps5_cc_heap off).
    xps360_cch::Scope xps360_cch_scope;
    const ui::vulkan::VulkanDevice::Functions& dfn = vd->functions();
    auto shader = std::make_unique<VulkanShader>(
        vd, xenos::ShaderType::kVertex, body->hash, body->ucode.data(),
        body->ucode.size(), std::endian::native);
    shader->AnalyzeUcode(disasm);
    // First scope: draws without a pixel shader made for their memory export
    // (ps5_dead_raster's draws) - bodies that export nothing are not theirs.
    if (!shader->memexport_eM_written()) {
      Skip(body, kSkipNotExport, a_skip_not_export);
      return;
    }
    a_export.fetch_add(1, std::memory_order_relaxed);
    if (body->sites.size() > xps360_vss::kMaxFetches) {
      Skip(body, kSkipTooMany, a_skip_too_many);
      return;
    }
    if (shader->uses_register_dynamic_addressing()) {
      // The register count comes from SQ_PROGRAM_CNTL at the draw.
      Skip(body, kSkipDynamic, a_skip_dynamic);
      return;
    }
    if (a_compiled.load(std::memory_order_relaxed) +
            a_failed.load(std::memory_order_relaxed) >=
        max_compiled) {
      Skip(body, kSkipBudget, a_skip_budget);
      return;
    }
    // The modification a point-list draw without clip planes gives this
    // shader (GuestSpirvShaderCache::GetVertexShaderModification); the draw
    // checks it has exactly this one.
    Modification modification(translator.GetDefaultVertexShaderModification(
        0, Shader::HostVertexShaderType::kVertex));
    modification.vertex.output_point_parameters =
        (shader->writes_point_size_edge_flag_kill_vertex() & 0b001) ? 1 : 0;
    modification.vertex.vertex_kill_and =
        (shader->writes_point_size_edge_flag_kill_vertex() & 0b100) ? 1 : 0;
    body->modification = modification.value;
    body->state.store(kCompiling, std::memory_order_release);

    const uint64_t t0 = xps360_vss_impl::NowNs();
    auto* translation = static_cast<VulkanShader::VulkanTranslation*>(
        shader->GetOrCreateTranslation(modification.value));
    bool ok = translation && translator.TranslateAnalyzedShader(*translation) &&
              translation->is_valid() &&
              !translation->translated_binary().empty();
    const uint64_t t1 = xps360_vss_impl::NowNs();
    VkPipeline pipeline = VK_NULL_HANDLE;
    size_t spirv_bytes = 0;
    if (ok) {
      const std::vector<uint8_t>& code = translation->translated_binary();
      spirv_bytes = code.size();
      const size_t textures =
          shader->GetTextureBindingsAfterTranslation().size();
      const size_t samplers =
          shader->GetSamplerBindingsAfterTranslation().size();
      body->base_layout =
          cache->command_processor_.GetPipelineLayout(0, 0, textures, samplers);
      body->layout = LayoutFor(textures, samplers);
      ok = body->base_layout && body->layout != VK_NULL_HANDLE;
      VkShaderModule module = VK_NULL_HANDLE;
      if (ok) {
        VkShaderModuleCreateInfo mi = {
            VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = code.size();
        mi.pCode = reinterpret_cast<const uint32_t*>(code.data());
        ok = dfn.vkCreateShaderModule(device, &mi, nullptr, &module) ==
             VK_SUCCESS;
      }
      if (ok) {
        // CreateVulkanPipeline's dead-raster pipeline: the vertex stage
        // alone, points, rasterizer discard, Edge's dynamic states. No
        // attachment formats: with rasterizer discard the pipeline has no
        // fragment output state, so it fits any render pass instance.
        VkPipelineShaderStageCreateInfo stage = {
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
        stage.module = module;
        stage.pName = "main";
        VkPipelineVertexInputStateCreateInfo vertex_input = {
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo input_assembly = {
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
        VkPipelineViewportStateCreateInfo viewport = {
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        viewport.viewportCount = 1;
        viewport.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rasterization = {
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rasterization.rasterizerDiscardEnable = VK_TRUE;
        rasterization.polygonMode = VK_POLYGON_MODE_FILL;
        rasterization.cullMode = VK_CULL_MODE_NONE;
        rasterization.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rasterization.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo multisample = {
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo depth_stencil = {
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        VkPipelineColorBlendStateCreateInfo color_blend = {
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        static const VkDynamicState kDynamicStates[] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
            VK_DYNAMIC_STATE_DEPTH_BIAS,
            VK_DYNAMIC_STATE_BLEND_CONSTANTS,
            VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
            VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
            VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        };
        VkPipelineDynamicStateCreateInfo dynamic = {
            VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dynamic.dynamicStateCount =
            uint32_t(sizeof(kDynamicStates) / sizeof(kDynamicStates[0]));
        dynamic.pDynamicStates = kDynamicStates;
        VkPipelineRenderingCreateInfo rendering = {
            VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        VkGraphicsPipelineCreateInfo ci = {
            VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        ci.pNext = &rendering;
        ci.flags = quick ? VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT : 0;
        ci.stageCount = 1;
        ci.pStages = &stage;
        ci.pVertexInputState = &vertex_input;
        ci.pInputAssemblyState = &input_assembly;
        ci.pViewportState = &viewport;
        ci.pRasterizationState = &rasterization;
        ci.pMultisampleState = &multisample;
        ci.pDepthStencilState = &depth_stencil;
        ci.pColorBlendState = &color_blend;
        ci.pDynamicState = &dynamic;
        ci.layout = body->layout;
        ci.renderPass = VK_NULL_HANDLE;
        ci.basePipelineIndex = -1;
        // No VkPipelineCache of Edge's: a stand-in never reaches its storage.
        ok = dfn.vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &ci,
                                           nullptr, &pipeline) == VK_SUCCESS &&
             pipeline != VK_NULL_HANDLE;
        dfn.vkDestroyShaderModule(device, module, nullptr);
      }
      // The SPIR-V is not needed any more (the clone stays for its analysis
      // and bindings).
      translation->SetOptimizedBinary(std::vector<uint8_t>());
    }
    const uint64_t t2 = xps360_vss_impl::NowNs();
    if (!ok) {
      a_failed.fetch_add(1, std::memory_order_relaxed);
      XELOGW("XPS360 vss: stand-in FAILED: body {:016X}, {} fetches, {} bytes "
             "of SPIR-V ({})",
             body->hash, body->sites.size(), spirv_bytes,
             spirv_bytes ? "pipeline" : "translation");
      body->shader.reset();
      body->state.store(kFailedState, std::memory_order_release);
      return;
    }
    body->shader = std::move(shader);
    body->pipeline = pipeline;
    body->spirv_bytes = spirv_bytes;
    body->translate_ms = double(t1 - t0) / 1e6;
    body->driver_ms = double(t2 - t1) / 1e6;
    body->ready_ns = t2;
    body->state.store(kReady, std::memory_order_release);
    a_compiled.fetch_add(1, std::memory_order_relaxed);
    a_translate_ns.fetch_add(t1 - t0, std::memory_order_relaxed);
    a_compile_ns.fetch_add(t2 - t1, std::memory_order_relaxed);
    a_spirv_bytes.fetch_add(spirv_bytes, std::memory_order_relaxed);
    uint64_t worst = a_worst_ns.load(std::memory_order_relaxed);
    while (t2 - t1 > worst &&
           !a_worst_ns.compare_exchange_weak(worst, t2 - t1)) {
    }
    if (body->driver_ms >= 100.0 ||
        a_ready_lines.load(std::memory_order_relaxed) < 48) {
      a_ready_lines.fetch_add(1, std::memory_order_relaxed);
      XELOGI("XPS360 vss: stand-in compiled ahead: body {:016X}, {} fetches, "
             "{} bytes of microcode, {} bytes of SPIR-V, translate {:.1f} ms, "
             "driver {:.1f} ms ({}), ready {:.0f} ms after it was found in the "
             "game's files",
             body->hash, body->sites.size(), body->ucode.size() * 4,
             spirv_bytes, body->translate_ms, body->driver_ms,
             quick ? "no optimisation" : "optimised",
             double(t2 - body->found_ns) / 1e6);
    }
  }

  void WorkerMain() {
    xe::threading::set_name("XPS360 VSS stand-in");
    scePthreadSetprio(pthread_self(), priority);
    std::unique_ptr<SpirvShaderTranslator> translator =
        cache->CreateTranslator();
    translator->Xps360SetVertexLayoutAsData(true);
    StringBuffer disasm;
    for (;;) {
      Body* body = nullptr;
      {
        std::unique_lock<std::mutex> lock(mutex);
        cond.wait(lock, [this] { return stop || !waiting.empty(); });
        if (stop) {
          return;
        }
        if (yield_on &&
            xps360_ss::pipelines_busy.load(std::memory_order_relaxed)) {
          // The game's real pipelines are being built: they go first.
          lock.unlock();
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
          a_yield_ms.fetch_add(2, std::memory_order_relaxed);
          continue;
        }
        // The biggest first: the giants are what this is for.
        size_t best = 0;
        for (size_t i = 1; i < waiting.size(); ++i) {
          if (waiting[i]->ucode.size() > waiting[best]->ucode.size()) {
            best = i;
          }
        }
        body = waiting[best];
        waiting[best] = waiting.back();
        waiting.pop_back();
      }
      Compile(*translator, disasm, body);
    }
  }

  // GPU thread: the first time a draw asks for |shader|.
  void Decide(Served& served, const VulkanShader& shader,
              uint64_t modification) {
    using namespace xps360_vss_impl;
    served.modification = modification;
    served.decided = true;
    std::vector<xps360_vss::Site> sites;
    if (!xps360_vss::FindSites(shader.ucode_dwords(),
                               shader.ucode_dword_count(), sites)) {
      served.reason = kNoBody;
      return;
    }
    const uint64_t hash = xps360_vss::BodyHash(
        shader.ucode_dwords(), shader.ucode_dword_count(), sites);
    Body* body = nullptr;
    {
      std::lock_guard<std::mutex> lock(mutex);
      auto it = bodies.find(hash);
      if (it != bodies.end()) {
        body = it->second.get();
      }
    }
    served.body = body;
    if (!body) {
      // May still be found (the scan runs behind the game's reads).
      served.reason = kNoBody;
      served.decided = false;
      return;
    }
    const uint32_t state = body->state.load(std::memory_order_acquire);
    if (state == kSkipped) {
      served.reason = kNotExport;
      return;
    }
    if (state == kFailedState) {
      served.reason = kFailed;
      return;
    }
    if (state != kReady) {
      served.reason = kNotReady;
      served.decided = false;
      return;
    }
    if (body->ucode.size() != shader.ucode_dword_count() ||
        body->sites.size() != sites.size()) {
      served.reason = kRules;
      served.rule = xps360_vss::kSites;
      return;
    }
    for (size_t i = 0; i < sites.size(); ++i) {
      if (sites[i].address != body->sites[i].address ||
          sites[i].exec != body->sites[i].exec) {
        served.reason = kRules;
        served.rule = xps360_vss::kSites;
        return;
      }
    }
    uint32_t block[xps360_vss::kBlockVectors * 4];
    const xps360_vss::Refusal rule = xps360_vss::BuildBlock(
        shader.ucode_dwords(), body->ucode.data(), sites, block,
        allow_constants);
    if (rule != xps360_vss::kExact) {
      served.reason = kRules;
      served.rule = rule;
      return;
    }
    if (!shader.is_ucode_analyzed() ||
        !AnalysisEqual(shader, *body->shader)) {
      served.reason = kAnalysis;
      return;
    }
    if (!shader.bindings_ready() || !BindingsEqual(shader, *body->shader)) {
      served.reason = kBindings;
      return;
    }
    if (modification != body->modification) {
      served.reason = kModification;
      return;
    }
    if (slots_used >= kSlots) {
      served.reason = kSlots;
      return;
    }
    served.slot = int32_t(slots_used++);
    std::memcpy(mapping + size_t(served.slot) * xps360_vss::kBlockBytes, block,
                xps360_vss::kBlockBytes);
    ui::vulkan::util::FlushMappedMemoryRange(
        vd, memory, memory_type,
        VkDeviceSize(served.slot) * xps360_vss::kBlockBytes, memory_size,
        xps360_vss::kBlockBytes);
    served.reason = kOk;
  }
};

void VulkanPipelineCache::Xps360VssInit() {
  if (!cvars::ps5_vs_standin || xps360_vss_) {
    return;
  }
  const ui::vulkan::VulkanDevice* vd = command_processor_.GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vd->functions();
  const bool host_rt = render_target_cache_.GetPath() ==
                       RenderTargetCache::Path::kHostRenderTargets;
  const bool dynamic_rendering =
      cvars::vulkan_dynamic_rendering && vd->properties().dynamicRendering;
  if (!host_rt || !dynamic_rendering) {
    XELOGW("XPS360 vss: off - host render targets {}, dynamic rendering {} "
           "(a stand-in pipeline is built before its render pass is known)",
           host_rt, dynamic_rendering);
    return;
  }
  auto s = std::make_unique<Xps360VssState>();
  s->cache = this;
  s->vd = vd;
  s->device = vd->device();
  s->force = cvars::ps5_vs_standin_force;
  s->quick = cvars::ps5_vs_standin_quick;
  s->yield_on = cvars::ps5_vs_standin_yield;
  s->allow_constants = cvars::ps5_vs_standin_constants;
  s->max_compiled = cvars::ps5_vs_standin_max;
  s->priority = std::clamp(cvars::ps5_vs_standin_priority, 256, 767);
  // The block slots: one uniform buffer, one descriptor set per slot.
  bool ok = true;
  {
    VkDescriptorSetLayoutBinding binding = {};
    binding.binding = xps360_vss::kBinding;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    VkDescriptorSetLayoutCreateInfo li = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = 1;
    li.pBindings = &binding;
    ok = dfn.vkCreateDescriptorSetLayout(s->device, &li, nullptr,
                                         &s->set_layout) == VK_SUCCESS;
  }
  if (ok) {
    VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                 Xps360VssState::kSlots};
    VkDescriptorPoolCreateInfo pi = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = Xps360VssState::kSlots;
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &size;
    ok = dfn.vkCreateDescriptorPool(s->device, &pi, nullptr, &s->pool) ==
         VK_SUCCESS;
  }
  const VkDeviceSize buffer_bytes =
      VkDeviceSize(Xps360VssState::kSlots) * xps360_vss::kBlockBytes;
  ok = ok && ui::vulkan::util::CreateDedicatedAllocationBuffer(
                 vd, buffer_bytes, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                 ui::vulkan::util::MemoryPurpose::kUpload, s->buffer,
                 s->memory, &s->memory_type, &s->memory_size);
  if (ok) {
    void* mapping = nullptr;
    ok = dfn.vkMapMemory(s->device, s->memory, 0, VK_WHOLE_SIZE, 0,
                         &mapping) == VK_SUCCESS &&
         mapping;
    s->mapping = static_cast<uint8_t*>(mapping);
  }
  if (ok) {
    std::memset(s->mapping, 0, size_t(buffer_bytes));
    VkDescriptorSetLayout set_layouts[Xps360VssState::kSlots];
    for (VkDescriptorSetLayout& set_layout : set_layouts) {
      set_layout = s->set_layout;
    }
    VkDescriptorSetAllocateInfo ai = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = s->pool;
    ai.descriptorSetCount = Xps360VssState::kSlots;
    ai.pSetLayouts = set_layouts;
    ok = dfn.vkAllocateDescriptorSets(s->device, &ai, s->sets) == VK_SUCCESS;
  }
  if (ok) {
    VkDescriptorBufferInfo infos[Xps360VssState::kSlots];
    VkWriteDescriptorSet writes[Xps360VssState::kSlots];
    for (uint32_t i = 0; i < Xps360VssState::kSlots; ++i) {
      infos[i].buffer = s->buffer;
      infos[i].offset = VkDeviceSize(i) * xps360_vss::kBlockBytes;
      infos[i].range = xps360_vss::kBlockBytes;
      writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      writes[i].dstSet = s->sets[i];
      writes[i].dstBinding = xps360_vss::kBinding;
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
      writes[i].pBufferInfo = &infos[i];
    }
    dfn.vkUpdateDescriptorSets(s->device, Xps360VssState::kSlots, writes, 0,
                               nullptr);
  }
  if (!ok) {
    XELOGW("XPS360 vss: off - the block buffer / descriptor sets could not be "
           "made");
    if (s->mapping) {
      dfn.vkUnmapMemory(s->device, s->memory);
    }
    if (s->buffer != VK_NULL_HANDLE) {
      dfn.vkDestroyBuffer(s->device, s->buffer, nullptr);
    }
    if (s->memory != VK_NULL_HANDLE) {
      dfn.vkFreeMemory(s->device, s->memory, nullptr);
    }
    if (s->pool != VK_NULL_HANDLE) {
      dfn.vkDestroyDescriptorPool(s->device, s->pool, nullptr);
    }
    if (s->set_layout != VK_NULL_HANDLE) {
      dfn.vkDestroyDescriptorSetLayout(s->device, s->set_layout, nullptr);
    }
    return;
  }
  Xps360VssState* raw = s.release();
  xps360_vss_ = raw;
  xps360_vss_force_ = raw->force;
  xps360_vss_impl::g_state.store(raw, std::memory_order_release);
  raw->worker = std::thread([raw] { raw->WorkerMain(); });
  // The radar: v1's scan (kernel/xps360_ss_radar.inc). When ps5_ss_radar has
  // it running, only the vertex sink is added; else it is started here with
  // the three readers and no pixel-shader sink.
  xps360_ss::vs_sink.store(&Xps360VssState::Sink, std::memory_order_release);
  if (!xps360_ss::radar_readers.load(std::memory_order_acquire)) {
    raw->own_radar = true;
    xps360_ss::radar_priority.store(
        std::clamp(cvars::ps5_ss_radar_priority, 256, 767),
        std::memory_order_relaxed);
    xps360_ss::radar_scan_cap_bytes.store(
        uint64_t(cvars::ps5_ss_radar_scan_mb) << 20, std::memory_order_relaxed);
    xps360_ss::radar_deflate_cap_bytes.store(
        uint64_t(cvars::ps5_ss_radar_deflate_mb) << 20,
        std::memory_order_relaxed);
    xps360_ss::radar_pair.store(false, std::memory_order_relaxed);
    xps360_ss::radar_sweep_cap_bytes.store(0, std::memory_order_relaxed);
    xps360_ss::radar_stop.store(false, std::memory_order_relaxed);
    xps360_ss::radar_readers.store(xps360_ss::kReaderContainer |
                                       xps360_ss::kReaderHeaderless |
                                       xps360_ss::kReaderDeflate,
                                   std::memory_order_release);
  }
  XELOGI("XPS360 vss: on - vertex stand-ins for draws without a pixel shader "
         "that only export to memory (ps5_dead_raster {} - needed, as is "
         "ps5_late_bind), radar {}, at most {} stand-ins a launch, compile "
         "thread at priority {}, {} compile, stands back while real pipelines "
         "build {}, forced {}, fetches with constant components served {}, "
         "{} block slots of {} bytes",
         cvars::ps5_dead_raster,
         raw->own_radar ? "started here (vertex microcode only)"
                        : "ps5_ss_radar's",
         raw->max_compiled, raw->priority,
         raw->quick ? "no-optimisation" : "optimised", raw->yield_on,
         raw->force, raw->allow_constants, Xps360VssState::kSlots,
         xps360_vss::kBlockBytes);
}

void VulkanPipelineCache::Xps360VssShutdown() {
  Xps360VssState* s = xps360_vss_;
  if (!s) {
    return;
  }
  // The scan thread first: it calls into this state.
  xps360_ss::vs_sink.store(nullptr, std::memory_order_release);
  xps360_ss::radar_readers.store(0, std::memory_order_release);
  xps360_ss::radar_stop.store(true, std::memory_order_release);
  for (int i = 0; i < 3000 && xps360_ss::radar_thread_alive.load(
                                  std::memory_order_acquire);
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  xps360_vss_impl::g_state.store(nullptr, std::memory_order_release);
  Xps360VssLog(0, true);
  {
    std::lock_guard<std::mutex> lock(s->mutex);
    s->stop = true;
  }
  s->cond.notify_all();
  if (s->worker.joinable()) {
    s->worker.join();
  }
  const ui::vulkan::VulkanDevice::Functions& dfn = s->vd->functions();
  for (auto& pair : s->bodies) {
    if (pair.second->pipeline != VK_NULL_HANDLE) {
      dfn.vkDestroyPipeline(s->device, pair.second->pipeline, nullptr);
    }
  }
  for (auto& pair : s->layouts) {
    dfn.vkDestroyPipelineLayout(s->device, pair.second, nullptr);
  }
  dfn.vkUnmapMemory(s->device, s->memory);
  dfn.vkDestroyBuffer(s->device, s->buffer, nullptr);
  dfn.vkFreeMemory(s->device, s->memory, nullptr);
  dfn.vkDestroyDescriptorPool(s->device, s->pool, nullptr);
  dfn.vkDestroyDescriptorSetLayout(s->device, s->set_layout, nullptr);
  xps360_vss_ = nullptr;
  xps360_vss_force_ = false;
  delete s;
}

bool VulkanPipelineCache::Xps360VssPrepare(
    VulkanShader::VulkanTranslation* vertex_translation, Pipeline* pipeline,
    bool forced, uint64_t frame, Xps360VssBind& bind) {
  using namespace xps360_vss_impl;
  Xps360VssState& s = *xps360_vss_;
  const VulkanShader& shader =
      static_cast<const VulkanShader&>(vertex_translation->shader());
  const uint64_t modification = vertex_translation->modification();
  auto inserted = s.served.try_emplace(shader.ucode_data_hash());
  Xps360VssState::Served& served = inserted.first->second;
  const bool first = inserted.second;
  if (first) {
    served.first_ns = NowNs();
    served.first_frame = frame;
  }
  const uint32_t reason_before = served.reason;
  const bool was_decided = served.decided;
  if (!served.decided) {
    s.Decide(served, shader, modification);
  }
  uint32_t reason = served.reason;
  Xps360VssState::Body* body = served.body;
  if (reason == kOk) {
    // Per draw: the same modification and the layout the stand-in was built
    // on (another render pass or state does not change either).
    if (modification != served.modification) {
      reason = kModification;
    } else if (pipeline->pipeline_layout.load(std::memory_order_acquire) !=
               body->base_layout) {
      reason = kLayout;
    }
  }
  // One line per shader at its first draw, and when a late stand-in starts
  // to serve it.
  if ((first || (!was_decided && reason == kOk && reason_before != kOk)) &&
      s.first_lines < 96) {
    ++s.first_lines;
    const double now_ms = double(NowNs()) / 1e6;
    if (reason == kOk) {
      XELOGI("XPS360 vss: {} VS {:016X} ({} bytes of microcode, {} fetches) "
             "at frame {}: SERVED by the stand-in of body {:016X} ({} bytes "
             "of SPIR-V, compiled in {:.0f} ms) - it was ready {:.0f} ms "
             "before this draw, its body found {:.0f} ms before{}",
             first ? "first draw of" : "late start for", shader.ucode_data_hash(),
             shader.ucode_dword_count() * 4, body->sites.size(), frame,
             body->hash, body->spirv_bytes,
             body->translate_ms + body->driver_ms,
             now_ms - double(body->ready_ns) / 1e6,
             now_ms - double(body->found_ns) / 1e6,
             forced ? " (forced: the real pipeline exists)" : "");
    } else {
      XELOGI("XPS360 vss: first draw of VS {:016X} ({} bytes of microcode) at "
             "frame {}: NOT served - {}{}{}; body {}",
             shader.ucode_data_hash(), shader.ucode_dword_count() * 4, frame,
             ReasonName(reason), reason == kRules ? ": " : "",
             reason == kRules ? xps360_vss::RefusalName(served.rule) : "",
             body ? fmt::format("{:016X} found {:.0f} ms before this draw",
                                body->hash,
                                now_ms - double(body->found_ns) / 1e6)
                  : std::string("unknown"));
    }
  }
  if (reason != kOk) {
    ++s.n_refused[reason];
    if (reason == kRules) {
      ++s.n_rule[served.rule];
    }
    return false;
  }
  if (!served.draws) {
    ++s.n_shaders;
    served.first_pipeline = pipeline;
    if (!first) {
      // Served from a later draw on: the swap time counts from here.
      served.first_ns = NowNs();
      served.first_frame = frame;
    }
  }
  ++served.draws;
  ++s.n_draws;
  if (forced) {
    ++s.n_forced;
  }
  bind.pipeline = body->pipeline;
  bind.layout = body->layout;
  bind.set = s.sets[served.slot];
  return true;
}

void VulkanPipelineCache::Xps360VssSwap(uint64_t frame) {
  Xps360VssState* s = xps360_vss_;
  if (!s) {
    return;
  }
  // Swaps: a shader a stand-in drew for whose real pipeline exists now.
  if (s->n_shaders > s->n_swaps) {
    for (auto& pair : s->served) {
      Xps360VssState::Served& served = pair.second;
      if (served.swapped || !served.draws || !served.first_pipeline ||
          served.first_pipeline->pipeline.load(std::memory_order_acquire) ==
              VK_NULL_HANDLE) {
        continue;
      }
      served.swapped = true;
      ++s->n_swaps;
      if (s->swap_lines < 96) {
        ++s->swap_lines;
        XELOGI("XPS360 vss: swap: VS {:016X} - its real pipeline is built, "
               "{:.0f} ms and {} frames after the first stand-in draw; {} "
               "draws were served by the stand-in{}",
               pair.first,
               double(xps360_vss_impl::NowNs() - served.first_ns) / 1e6,
               frame - served.first_frame, served.draws,
               s->force ? " (forced: they go on)" : "");
      }
    }
  }
  if (!(++s->log_swaps & 255)) {
    Xps360VssLog(frame, false);
  }
}

void VulkanPipelineCache::Xps360VssLog(uint64_t frame, bool force) {
  using namespace xps360_vss_impl;
  Xps360VssState* s = xps360_vss_;
  if (!s) {
    return;
  }
  const uint64_t found = s->a_found.load(std::memory_order_relaxed);
  const uint64_t compiled = s->a_compiled.load(std::memory_order_relaxed);
  uint64_t refused = 0;
  for (const uint64_t n : s->n_refused) {
    refused += n;
  }
  const uint64_t stamp = found * 31 + compiled * 7 + s->n_draws + refused +
                         s->n_swaps * 3 +
                         s->a_skip_not_export.load(std::memory_order_relaxed);
  if (!force && stamp == s->log_stamp) {
    return;
  }
  s->log_stamp = stamp;
  size_t waiting = 0;
  {
    std::lock_guard<std::mutex> lock(s->mutex);
    waiting = s->waiting.size();
  }
  std::string reasons;
  for (uint32_t i = 1; i < kReasonCount; ++i) {
    if (s->n_refused[i]) {
      reasons += fmt::format("{}{} {}", reasons.empty() ? "" : ", ",
                             ReasonName(i), s->n_refused[i]);
    }
  }
  std::string rules;
  for (uint32_t i = 1; i < xps360_vss::kRefusalCount; ++i) {
    if (s->n_rule[i]) {
      rules += fmt::format("{}{} {}", rules.empty() ? "" : ", ",
                           xps360_vss::RefusalName(i), s->n_rule[i]);
    }
  }
  const double compile_ms =
      double(s->a_compile_ns.load(std::memory_order_relaxed)) / 1e6;
  XELOGI("XPS360 vss: frame {} | bodies found {} ({} again in other files, {} "
         "unreadable, {} over the table; {} fetch-less programs without a "
         "memory export left out), {} waiting for a look | memory "
         "export bodies {}: stand-ins compiled ahead {} ({:.1f} ms each, worst "
         "{:.0f} ms, {} KiB of SPIR-V, translation {:.0f} ms in all), failed "
         "{}; none made for: no memory export {}, too many fetches {}, "
         "dynamic registers {}, over the budget {} | draws served by a "
         "stand-in {} ({} shaders, {} forced), swaps to the real pipeline {} "
         "| draws refused: {}{}{} | stood back {} ms for real pipelines, {} "
         "of {} slots",
         frame, found, s->a_duplicates.load(std::memory_order_relaxed),
         s->a_unreadable.load(std::memory_order_relaxed),
         s->a_dropped.load(std::memory_order_relaxed),
         s->a_plain.load(std::memory_order_relaxed), waiting,
         s->a_export.load(std::memory_order_relaxed), compiled,
         compiled ? compile_ms / double(compiled) : 0.0,
         double(s->a_worst_ns.load(std::memory_order_relaxed)) / 1e6,
         s->a_spirv_bytes.load(std::memory_order_relaxed) >> 10,
         double(s->a_translate_ns.load(std::memory_order_relaxed)) / 1e6,
         s->a_failed.load(std::memory_order_relaxed),
         s->a_skip_not_export.load(std::memory_order_relaxed),
         s->a_skip_too_many.load(std::memory_order_relaxed),
         s->a_skip_dynamic.load(std::memory_order_relaxed),
         s->a_skip_budget.load(std::memory_order_relaxed), s->n_draws,
         s->n_shaders, s->n_forced, s->n_swaps,
         reasons.empty() ? "none" : reasons, rules.empty() ? "" : " | rules: ",
         rules, s->a_yield_ms.load(std::memory_order_relaxed), s->slots_used,
         Xps360VssState::kSlots);
}
