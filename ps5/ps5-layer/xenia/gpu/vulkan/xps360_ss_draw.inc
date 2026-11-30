// XPS360 ss (SpeedShader v1), draw side. Included by
// vulkan_command_processor.cc at global scope right after
// xps360_uber_draw.inc (patch section "ss"): it reuses 5u's dynamic-state
// function table (g_xps360_uber_fn) and executor (Xps360UberExecute), but
// nothing of the uber path itself - ps5_uber stays off, no interpreter.
//
// IssueDraw (patch): where 7s would late-bind a pipeline that is still
// compiling, VulkanPipelineCache::Xps360SsPrepare is asked first. If it takes
// the draw, one "ss bind" command is recorded right before the draw instead
// of the late pipeline bind; descriptor sets, constants, viewport, depth
// bias, blend constants and stencil masks are recorded by Edge exactly as
// for a pipeline draw (the stage objects use Edge's own set layouts).
// EndSubmission: Xps360SsAwait waits until every bind of the submission can
// be replayed - both stage objects compiled, or the real pipeline built.
// Replay: Xps360SsExecute binds the real pipeline if it exists by then,
// else the stage objects + every state dynamically.
//
// Switching between the two kinds of draws:
//  - after an ss draw Edge's "current pipeline" is forgotten and viewport +
//    scissor are recorded again (the stage objects need the with-count
//    calls; the same values go through both);
//  - a real pipeline bound later brings all its static state; the states
//    Edge keeps dynamic for pipelines (viewport, scissor, depth bias, blend
//    constants, stencil masks and reference) are never touched by the ss
//    executor except viewport/scissor;
//  - an ss bind sets every state it needs each time (nothing is assumed to
//    be left from an earlier bind).

DECLARE_bool(ps5_speedshader);
DECLARE_bool(ps5_ss_race);
DECLARE_bool(ps5_ss_quick);
DECLARE_bool(ps5_direct_shaders);  // dt-b (vulkan_pipeline_cache.cc)
DECLARE_bool(ps5_direct_verify);

namespace xe {
namespace gpu {
namespace vulkan {

std::atomic<uint64_t> g_xps360_ss_replay_stage{0};
std::atomic<uint64_t> g_xps360_ss_replay_pipeline{0};
std::atomic<uint64_t> g_xps360_ss_replay_dropped{0};

bool Xps360SsExecute(VkCommandBuffer command_buffer,
                     PFN_vkCmdBindPipeline bind_pipeline,
                     const Xps360SsBind& bind) {
  const VkPipeline pipeline = bind.pipeline->load(std::memory_order_acquire);
  const VkShaderEXT vertex =
      bind.vertex->shader.load(std::memory_order_acquire);
  const VkShaderEXT fragment =
      bind.fragment ? bind.fragment->shader.load(std::memory_order_acquire)
                    : VK_NULL_HANDLE;
  const bool stages_ready =
      vertex != VK_NULL_HANDLE &&
      (!bind.fragment || fragment != VK_NULL_HANDLE);
  // dt-b: binds with a direct stage are counted (draws served, swaps).
  const bool direct =
      bind.vertex->origin == Xps360SsStage::kDirect ||
      (bind.fragment && bind.fragment->origin == Xps360SsStage::kDirect);
  if (pipeline != VK_NULL_HANDLE && (!bind.force || !stages_ready)) {
    bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    g_xps360_ss_replay_pipeline.fetch_add(1, std::memory_order_relaxed);
    if (direct) Xps360DtdNoteReplay(bind.pipeline_entry, true);
    return true;
  }
  if (direct && stages_ready) Xps360DtdNoteReplay(bind.pipeline_entry, false);
  if (!stages_ready) {
    g_xps360_ss_replay_dropped.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  Xps360UberState state = bind.state;
  state.vertex_shader = vertex;
  state.geometry_shader = VK_NULL_HANDLE;
  state.fragment_shader = fragment;
  state.xps360_7b_stamp = 0;
  state.xps360_7b_stamp_only = 0;
  Xps360UberExecute(command_buffer, state);
  g_xps360_ss_replay_stage.fetch_add(1, std::memory_order_relaxed);
  return true;
}

// The four set layouts a stage object of one shader is created with: Edge's
// shared-memory and constants sets, its own texture set, the empty layout
// for the other stage's texture set. Any thread.
bool VulkanCommandProcessor::Xps360SsStageSetLayouts(
    bool vertex, size_t texture_count, size_t sampler_count,
    VkDescriptorSetLayout* layouts_out) {
  const auto* layout = static_cast<const PipelineLayout*>(
      vertex ? GetPipelineLayout(0, 0, texture_count, sampler_count)
             : GetPipelineLayout(texture_count, sampler_count, 0, 0));
  if (!layout) {
    return false;
  }
  layouts_out[SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram] =
      descriptor_set_layout_shared_memory_and_edram_;
  layouts_out[SpirvShaderTranslator::kDescriptorSetConstants] =
      descriptor_set_layout_constants_;
  layouts_out[SpirvShaderTranslator::kDescriptorSetTexturesVertex] =
      layout->descriptor_set_layout_textures_vertex_ref();
  layouts_out[SpirvShaderTranslator::kDescriptorSetTexturesPixel] =
      layout->descriptor_set_layout_textures_pixel_ref();
  return true;
}

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

namespace {

// The dynamic-state functions of VK_EXT_shader_object / extended dynamic
// state 3 (the table 5u's executor uses; Xps360UberInit only fills it with
// ps5_uber on).
bool Xps360SsLoadFunctions(const xe::ui::vulkan::VulkanDevice* vd) {
  using namespace xe::gpu::vulkan;
  Xps360UberFunctions& f = g_xps360_uber_fn;
  if (f.vkCmdBindShadersEXT) {
    return true;
  }
  const auto gpa = vd->vulkan_instance()->functions().vkGetDeviceProcAddr;
  const VkDevice dev = vd->device();
  Xps360UberFunctions t = {};
  bool missing = false;
#define XPS360_SS_FN(name, ext)                                            \
  t.name = reinterpret_cast<PFN_##name>(gpa(dev, #name));                 \
  if (!t.name) t.name = reinterpret_cast<PFN_##name>(gpa(dev, #name ext)); \
  if (!t.name) {                                                            \
    XELOGW("XPS360 ss: no {}", #name);                                      \
    missing = true;                                                         \
  }
  XPS360_SS_FN(vkCmdBindShadersEXT, "")
  XPS360_SS_FN(vkCmdSetViewportWithCount, "EXT")
  XPS360_SS_FN(vkCmdSetScissorWithCount, "EXT")
  XPS360_SS_FN(vkCmdSetRasterizerDiscardEnable, "EXT")
  XPS360_SS_FN(vkCmdSetCullMode, "EXT")
  XPS360_SS_FN(vkCmdSetFrontFace, "EXT")
  XPS360_SS_FN(vkCmdSetDepthTestEnable, "EXT")
  XPS360_SS_FN(vkCmdSetDepthWriteEnable, "EXT")
  XPS360_SS_FN(vkCmdSetDepthCompareOp, "EXT")
  XPS360_SS_FN(vkCmdSetDepthBoundsTestEnable, "EXT")
  XPS360_SS_FN(vkCmdSetDepthBiasEnable, "EXT")
  XPS360_SS_FN(vkCmdSetStencilTestEnable, "EXT")
  XPS360_SS_FN(vkCmdSetStencilOp, "EXT")
  XPS360_SS_FN(vkCmdSetPrimitiveTopology, "EXT")
  XPS360_SS_FN(vkCmdSetPrimitiveRestartEnable, "EXT")
  XPS360_SS_FN(vkCmdSetVertexInputEXT, "")
  XPS360_SS_FN(vkCmdSetPolygonModeEXT, "")
  XPS360_SS_FN(vkCmdSetRasterizationSamplesEXT, "")
  XPS360_SS_FN(vkCmdSetSampleMaskEXT, "")
  XPS360_SS_FN(vkCmdSetAlphaToCoverageEnableEXT, "")
  XPS360_SS_FN(vkCmdSetAlphaToOneEnableEXT, "")
  XPS360_SS_FN(vkCmdSetLogicOpEnableEXT, "")
  XPS360_SS_FN(vkCmdSetDepthClampEnableEXT, "")
  XPS360_SS_FN(vkCmdSetSampleLocationsEnableEXT, "")
  XPS360_SS_FN(vkCmdSetSampleLocationsEXT, "")
  XPS360_SS_FN(vkCmdSetColorBlendEnableEXT, "")
  XPS360_SS_FN(vkCmdSetColorBlendEquationEXT, "")
  XPS360_SS_FN(vkCmdSetColorWriteMaskEXT, "")
  XPS360_SS_FN(vkCmdSetLineWidth, "")
#undef XPS360_SS_FN
  if (missing) {
    return false;
  }
  // XPS360 dt-j: tessellated stage-object draws (ps5_direct_tess); optional -
  // without them no tessellated draw takes the stage objects.
  t.vkCmdSetPatchControlPointsEXT = reinterpret_cast<PFN_vkCmdSetPatchControlPointsEXT>(
      gpa(dev, "vkCmdSetPatchControlPointsEXT"));
  t.vkCmdSetTessellationDomainOriginEXT =
      reinterpret_cast<PFN_vkCmdSetTessellationDomainOriginEXT>(
          gpa(dev, "vkCmdSetTessellationDomainOriginEXT"));
  // Edge enables neither alphaToOne nor logicOp (as in Xps360UberInit).
  t.depth_clamp_feature = vd->properties().depthClamp;
  t.alpha_to_one_feature = false;
  t.logic_op_feature = false;
  t.sample_locations_ext = vd->extensions().ext_EXT_sample_locations;
  f = t;
  return true;
}

// SetupContext: after Xps360UberInit.
void Xps360SsSetup(const xe::ui::vulkan::VulkanDevice* vd,
                   xe::gpu::vulkan::VulkanPipelineCache* cache,
                   bool bindless_all) {
  // dt-b: the direct translator draws through this path too; without
  // ps5_speedshader the store runs in its direct-only form (no SPIR-V stage
  // objects, no radar).
  if (!(cvars::ps5_speedshader || cvars::ps5_direct_shaders ||
        cvars::ps5_direct_verify) ||
      !cache) {
    return;
  }
  if (cvars::ps5_uber) {
    XELOGW("XPS360 ss: off - ps5_uber is on (the two are kept apart)");
    return;
  }
  if (vd->xps360_shader_object_) {
    Xps360SsLoadFunctions(vd);
  }
  cache->Xps360SsInit(bindless_all);
}

// The ss binds recorded in the open submission (GPU thread).
std::vector<xe::gpu::vulkan::Xps360SsBind> xps360_ss_pending;

inline void Xps360SsNote(const xe::gpu::vulkan::Xps360SsBind& bind) {
  // The same pair as the last note: nothing new to wait for.
  if (!xps360_ss_pending.empty()) {
    const xe::gpu::vulkan::Xps360SsBind& last = xps360_ss_pending.back();
    if (last.pipeline == bind.pipeline && last.vertex == bind.vertex &&
        last.fragment == bind.fragment) {
      return;
    }
  }
  xps360_ss_pending.push_back(bind);
}

// At the end of a submission, before its replay: every ss bind can be
// replayed - both of its stage objects are compiled or its real pipeline is
// built. A stage that failed to compile falls back to 7s' way (the pipeline
// is built now).
void Xps360SsAwait(xe::gpu::vulkan::VulkanPipelineCache& cache,
                   uint64_t submission, uint64_t frame) {
  using xe::gpu::vulkan::Xps360SsStage;
  if (xps360_ss_pending.empty()) {
    return;
  }
  const uint64_t t0 = Xps360LateNowNs();
  uint32_t vertex_only = 0, pixel_only = 0, both = 0, fallback = 0;
  bool urgent = false, pc_boosted = false;
  for (auto it = xps360_ss_pending.rbegin(); it != xps360_ss_pending.rend();
       ++it) {
    const xe::gpu::vulkan::Xps360SsBind& bind = *it;
    auto state_of = [](const Xps360SsStage* stage) {
      return stage ? stage->state.load(std::memory_order_acquire)
                   : uint32_t(Xps360SsStage::kReady);
    };
    auto pipeline_ready = [&bind] {
      return bind.pipeline->load(std::memory_order_acquire) != VK_NULL_HANDLE;
    };
    uint32_t vs = state_of(bind.vertex), ps = state_of(bind.fragment);
    if ((vs == Xps360SsStage::kReady && ps == Xps360SsStage::kReady) ||
        (pipeline_ready() && !bind.force)) {
      continue;
    }
    const bool wait_vs = vs != Xps360SsStage::kReady;
    const bool wait_ps = ps != Xps360SsStage::kReady;
    ++(wait_vs && wait_ps ? both : wait_vs ? vertex_only : pixel_only);
    // Round 2: what this submission waits for is compiled first.
    xe::gpu::vulkan::Xps360SsUrgent(wait_vs ? bind.vertex : nullptr,
                                    wait_ps ? bind.fragment : nullptr);
    urgent = true;
    auto* raced =
        static_cast<xe::gpu::vulkan::VulkanPipelineCache::Pipeline*>(
            bind.pipeline_entry);
    if (cvars::ps5_ss_race && !bind.force) {
      // Round 2: the real pipeline races the stage objects with everything
      // a 7s wait would give it.
      cache.Xps360PrioritizePipeline(raced);
      if (!pc_boosted) {
        pc_boosted = cache.Xps360PcBoost(true);
      }
      if (!cvars::ps5_ss_quick &&
          raced->creation_pending.load(std::memory_order_acquire) &&
          !pipeline_ready()) {
        cache.ExpeditePipeline(raced);
      }
    }
    bool expedited = false;
    for (;;) {
      vs = state_of(bind.vertex);
      ps = state_of(bind.fragment);
      if (vs == Xps360SsStage::kReady && ps == Xps360SsStage::kReady) {
        break;
      }
      if (pipeline_ready() && !bind.force) {
        break;
      }
      if (vs == Xps360SsStage::kFailed || ps == Xps360SsStage::kFailed) {
        if (pipeline_ready()) {
          break;
        }
        auto* pipeline =
            static_cast<xe::gpu::vulkan::VulkanPipelineCache::Pipeline*>(
                bind.pipeline_entry);
        if (!pipeline->creation_pending.load(std::memory_order_acquire)) {
          break;  // failed too: its draws are dropped at replay
        }
        if (!expedited) {
          expedited = true;
          ++fallback;
        }
        cache.ExpeditePipeline(pipeline);
        continue;
      }
      if (Xps360LateNowNs() - t0 > 20000000000ull) {
        break;  // 20 s: replayed as it is
      }
      // [v2] ps5_direct_async: a queued direct translation (this bind's
      // stages first) runs here rather than the GPU thread sleeping.
      if (xe::gpu::vulkan::Xps360DtdHelp(wait_vs ? bind.vertex : nullptr,
                                         wait_ps ? bind.fragment : nullptr)) {
        continue;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }
  xps360_ss_pending.clear();
  if (urgent) {
    xe::gpu::vulkan::Xps360SsUrgentEnd();
  }
  if (pc_boosted) {
    cache.Xps360PcBoost(false);
  }
  if (!(vertex_only + pixel_only + both)) {
    return;
  }
  const double ms = double(Xps360LateNowNs() - t0) / 1e6;
  cache.Xps360SsNoteWait(ms, vertex_only, pixel_only, both, fallback);
  static uint32_t lines = 0;
  if (cvars::ps5_sync_log_ms && ms >= double(cvars::ps5_sync_log_ms) &&
      lines < 200) {
    ++lines;
    XELOGI("XPS360 ss wait: submission {} (frame {}) waited {:.1f} ms for "
           "stage objects: {} binds for the VS, {} for the PS, {} for both, "
           "{} fell back to the pipeline",
           submission, frame, ms, vertex_only, pixel_only, both, fallback);
  }
}

}  // namespace
