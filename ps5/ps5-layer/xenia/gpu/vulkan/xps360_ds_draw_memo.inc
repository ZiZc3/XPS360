// XPS360 DS - draw speed: "remember the last draw" (DRAW-SPEED.md).
// Included by vulkan_command_processor.cc at global scope after
// xps360_a5_replay.inc (patch section DS).
//
// The GPU Commands thread spends ~2.4 us a draw translating Xenos state, over
// ~40 functions. ~69% of GTA IV's draws change no render register and no
// shader since the draw before (the 2y "clean" count), yet IssueDraw computed
// shader modifications, translations, the pipeline description + its hash
// lookup, the viewport and the sampler list again for each of them.
//
// One generation number (CommandProcessor::xps360_ds_gen_) moves on every
// CHANGED non-constant register, whatever the path: WriteRegister (type-0,
// SET_CONSTANT, LOAD_*, the 2l bulk runs, the 3i split replay, the A5
// catch-up rewind) and a whole register-file restore. Each memo stores the
// generation it was computed at plus every non-register input (shader
// pointers, VGT_DRAW_INITIATOR - written straight into the register file by
// DRAW_INDX -, primitive-processing results, render pass, draw scale, the
// render-target Update count). Equal = the function would return the same.
//   - shader modifications (GetCurrentVertex/PixelShaderModification)
//   - translations (exact key: shader + modification, any generation)
//   - ConfigurePipeline (description + hash lookup -> the same Pipeline*;
//     a found pipeline has no other side effect than its first manifest
//     record, which the first call already made)
//   - the viewport (GetViewportInfoArgs Setup + SetupRegisterValues)
//   - the sampler list (same shader, fetch-constant generation, submission)
// 2z (render-target Update skip) and 3e (system constants: state part kept,
// only per-draw fields refreshed = queue 6b) now test the generation instead
// of the 2y flag. The flag was spent by draws that returned early (no-op,
// pending skips), so the next draw could reuse state from an older draw
// (the 6r audit's flicker). The generation cannot be spent.
// Both default OFF since 2026-11-19 (new process; DS is suspected of the NG3
// white cutscenes). On: ps5_draw_memo = true (memos), ps5_ds_gen = true
// (2z/3e on the generation instead of the 2y flag).
// Log every 10 s: "XPS360 DS draw speed: ..." (ps5_ds_stats).

#if XE_PLATFORM_PS5

DEFINE_bool(ps5_draw_memo, false,  // XPS360 DS cvars
            "XPS360 DS: reuse the last draw's shader modifications, "
            "translations, pipeline, viewport and sampler list when no render "
            "register, shader or other input changed (pure speed-up). "
            "Default off (not through the check set yet).",
            "XPS360");
DEFINE_bool(ps5_ds_gen, false,
            "XPS360 DS: 2z render-target and 3e system-constant reuse test the "
            "register generation (cannot be spent by early-returning draws) "
            "instead of the 2y clean flag. Default off (2y flag).",
            "XPS360");
// XPS360 pdc mask: VGT_DRAW_INITIATOR carries the draw's index count in bits
// 16-31 (num_indices), so a key with the whole word misses on almost every
// draw (MC driving: 70 % of draws change no register, yet the pipeline and
// modification memos hit 4 %). Shader modifications never read the initiator
// and the pipeline description reads only prim_type (draw_util::
// IsPrimitivePolygonal); the host primitive / VS type / reset from primitive
// processing are in the key on their own. With this on, the keys hold bits
// 0-15 (prim_type, source_select, major_mode, index_size, not_eop).
DEFINE_bool(ps5_pdc_memo_mask, false,  // XPS360 pdc mask cvar
            "XPS360 pdc: the DS pipeline / shader-modification memo keys "
            "ignore the index count in VGT_DRAW_INITIATOR (bits 16-31; not "
            "read by either). Needs ps5_draw_memo. Default off.",
            "XPS360");
DEFINE_bool(ps5_ds_stats, true,
            "XPS360 DS: every 10 s log IssueDraw's average time a draw (1 draw "
            "in 16 timed) and how often each memo was reused.",
            "XPS360");
DECLARE_int32(anisotropic_override);

namespace xe {
namespace gpu {
namespace vulkan {
namespace xps360_ds {
enum : uint32_t {
  kDraws,
  kTimed,
  kGenChanged,
  kModHit,
  kModMiss,
  kTrHit,
  kTrMiss,
  kPipeHit,
  kPipeMiss,
  kVpHit,
  kVpMiss,
  kSampHit,
  kSampMiss,
  kRtSkip,
  kScSkip,
};
inline double Pct(uint64_t a, uint64_t b) {
  return b ? 100.0 * double(a) / double(b) : 0.0;
}
}  // namespace xps360_ds

uint64_t VulkanCommandProcessor::Xps360DsEnter() {
  if (xps360_ds_depth_++) {
    return 0;  // the 5u redo calls IssueDraw again: counted once
  }
  uint64_t* const n = xps360_ds_n_;
  const uint64_t draw = n[xps360_ds::kDraws]++;
  if (xps360_ds_gen_ != xps360_ds_last_gen_) {
    xps360_ds_last_gen_ = xps360_ds_gen_;
    ++n[xps360_ds::kGenChanged];
  }
  if ((draw & 1023) == 0) {
    Xps360DsReport();
  }
  // One draw in 16 timed: two rdtsc on every draw would cost ~2% themselves.
  if (!cvars::ps5_ds_stats || (draw & 15)) {
    return 0;
  }
  return __builtin_ia32_rdtsc();
}

void VulkanCommandProcessor::Xps360DsExit(uint64_t t0) {
  --xps360_ds_depth_;
  if (t0 && !xps360_ds_depth_) {
    xps360_ds_ticks_ += __builtin_ia32_rdtsc() - t0;
    ++xps360_ds_n_[xps360_ds::kTimed];
  }
}

void VulkanCommandProcessor::Xps360DsReport() {
  const uint64_t now = __builtin_ia32_rdtsc();
  const uint64_t frequency = xe::Clock::host_tick_frequency_platform();
  if (!xps360_ds_report_tick_) {
    xps360_ds_report_tick_ = now;
    xps360_ds_report_frame_ = frame_current_;
    return;
  }
  if (now - xps360_ds_report_tick_ < frequency * 10) {
    return;
  }
  using namespace xps360_ds;
  uint64_t* const n = xps360_ds_n_;
  if (cvars::ps5_ds_stats && n[kDraws]) {
    const double seconds =
        double(now - xps360_ds_report_tick_) / double(frequency);
    const uint64_t frames =
        std::max<uint64_t>(1, frame_current_ - xps360_ds_report_frame_);
    const double us_draw =
        n[kTimed] ? double(xps360_ds_ticks_) * 1e6 / double(frequency) /
                        double(n[kTimed])
                  : 0.0;
    const double draws_frame = double(n[kDraws]) / double(frames);
    XELOGI(
        "XPS360 DS draw speed: last {:.1f} s: {:.0f} draws a frame, IssueDraw "
        "{:.2f} us a draw (~{:.2f} ms a frame; 1 draw in 16 timed); draws "
        "with no register change since the last draw {:.0f}%; reused: "
        "render targets (2z) {:.0f}%, system constants (3e) {:.0f}%, pipeline "
        "{:.0f}%, shader modifications {:.0f}%, translations {:.0f}%, "
        "viewport {:.0f}%, sampler lists {:.0f}% (memo {}, generation {})",
        seconds, draws_frame, us_draw, us_draw * draws_frame / 1000.0,
        Pct(n[kDraws] - n[kGenChanged], n[kDraws]), Pct(n[kRtSkip], n[kDraws]),
        Pct(n[kScSkip], n[kDraws]), Pct(n[kPipeHit], n[kPipeHit] + n[kPipeMiss]),
        Pct(n[kModHit], n[kModHit] + n[kModMiss]),
        Pct(n[kTrHit], n[kTrHit] + n[kTrMiss]),
        Pct(n[kVpHit], n[kVpHit] + n[kVpMiss]),
        Pct(n[kSampHit], n[kSampHit] + n[kSampMiss]),
        cvars::ps5_draw_memo ? "on" : "off",
        cvars::ps5_ds_gen ? "on" : "off");
  }
  std::memset(xps360_ds_n_, 0, sizeof(xps360_ds_n_));
  xps360_ds_ticks_ = 0;
  xps360_ds_report_tick_ = now;
  xps360_ds_report_frame_ = frame_current_;
}

void VulkanCommandProcessor::Xps360DsReset() {
  // Shaders, translations and pipelines go away with the pipeline cache.
  xps360_ds_mod_valid_ = false;
  xps360_ds_pipe_ = nullptr;
  xps360_ds_vp_valid_ = false;
  std::memset(xps360_ds_tr_, 0, sizeof(xps360_ds_tr_));
  Xps360DsSamplersReset();
  xps360_ds_rt_gen_ = 0;
  xps360_ds_sc_gen_ = 0;
  ++xps360_ds_gen_;
  ++xps360_ds_fetch_gen_;
  xps360_rpl::ResetSlots();  // XPS360 rpl: slots name shaders / pipelines
  xps360_rp2::ResetRecs();   // XPS360 rp2: records name them too
  Xps360DpReset();           // XPS360 dp: plans name them too
}

bool VulkanCommandProcessor::Xps360DsRtClean() const {
  if (xps360_dp::f.on) {  // XPS360 dp R: the render-target version
    return xps360_ds_rt_gen_ == Xps360DpKey(xps360_dp::iR);
  }
  if (!cvars::ps5_ds_gen) {
    return xps360_draw_clean_;
  }
  return xps360_ds_rt_gen_ == xps360_ds_gen_;
}

void VulkanCommandProcessor::Xps360DsRtStore() {
  xps360_ds_rt_gen_ = Xps360DpKey(xps360_dp::iR);  // XPS360 dp R (gen when off)
  ++xps360_ds_rt_epoch_;
}

bool VulkanCommandProcessor::Xps360DsScClean() {
  if (xps360_dp::f.on) {  // XPS360 dp S: the system-constant version
    const bool v = xps360_ds_sc_gen_ == Xps360DpKey(xps360_dp::iS) &&
                   xps360_ds_sc_vs_ == active_vertex_shader() &&
                   xps360_ds_sc_ps_ == active_pixel_shader();
    xps360_dp_sc_plan_hit_ = v;
    Xps360DpNote(xps360_dp::iS, v, xps360_dp_sc_gen_at_);
    return v;
  }
  xps360_dp_sc_plan_hit_ = false;
  if (!cvars::ps5_ds_gen) {
    return xps360_draw_clean_;
  }
  return xps360_ds_sc_gen_ == xps360_ds_gen_ &&
         xps360_ds_sc_vs_ == active_vertex_shader() &&
         xps360_ds_sc_ps_ == active_pixel_shader();
}

void VulkanCommandProcessor::Xps360DsScStore() {
  xps360_ds_sc_gen_ = Xps360DpKey(xps360_dp::iS);  // XPS360 dp S (gen when off)
  xps360_dp_sc_gen_at_ = xps360_ds_gen_;
  xps360_ds_sc_vs_ = active_vertex_shader();
  xps360_ds_sc_ps_ = active_pixel_shader();
}

VulkanCommandProcessor::Xps360DsModKey VulkanCommandProcessor::Xps360DsModKeyOf(
    const VulkanShader* vertex_shader, const VulkanShader* pixel_shader,
    const PrimitiveProcessor::ProcessingResult& primitive_processing_result,
    uint32_t interpolator_mask, uint32_t ps_param_gen_pos,
    reg::RB_DEPTHCONTROL normalized_depth_control,
    uint32_t normalized_color_mask, bool apply_host_depth_polygon_offset) {
  Xps360DsModKey key;
  std::memset(&key, 0, sizeof(key));
  // IsDrawScaleNative() is a function of RB_SURFACE_INFO: the generation.
  key.gen = Xps360DpKey(xps360_dp::iF);  // XPS360 dp F (gen when off)
  if (xps360_dp::f.on) {
    // XPS360 dp F: the shader-control registers move no version - their
    // values (read by Get*ShaderModification) are in the key instead.
    const uint32_t* const sq =
        &register_file_->values[XE_GPU_REG_SQ_PROGRAM_CNTL];
    key.rt_epoch = uint64_t(sq[0]) | (uint64_t(sq[1]) << 32);
    key.pad = sq[2];
  }
  key.vs = vertex_shader;
  key.ps = pixel_shader;
  key.initiator = register_file_->values[XE_GPU_REG_VGT_DRAW_INITIATOR] &
                  (cvars::ps5_pdc_memo_mask ? 0xFFFFu : 0xFFFFFFFFu);
  key.host_vs_type =
      uint32_t(primitive_processing_result.host_vertex_shader_type);
  key.interpolator_mask = interpolator_mask;
  key.param_gen_pos = ps_param_gen_pos;
  key.depth_control = normalized_depth_control.value;
  key.color_mask = normalized_color_mask;
  key.apply_offset = uint32_t(apply_host_depth_polygon_offset);
  return key;
}

bool VulkanCommandProcessor::Xps360DsModsFind(
    const Xps360DsModKey& key, SpirvShaderTranslator::Modification& vertex_out,
    SpirvShaderTranslator::Modification& pixel_out) {
  if (!cvars::ps5_draw_memo) {
    return false;
  }
  if (xps360_ds_mod_valid_ &&
      !std::memcmp(&key, &xps360_ds_mod_key_, sizeof(key)) &&
      !(xps360_dp::f.on && xps360_dp::VerifyNow(xps360_dp::iF) &&
        Xps360DpModsCheckArm())) {  // XPS360 dp verify: the full path
    vertex_out.value = xps360_ds_mod_vs_;
    pixel_out.value = xps360_ds_mod_ps_;
    ++xps360_ds_n_[xps360_ds::kModHit];
    if (xps360_rpl::g.cur_slot) {  // XPS360 rpl: keep this position's slot
      Xps360DsModKey k0 = key;
      k0.gen = 0;
      xps360_rpl::ModStore(&k0, uint32_t(sizeof(k0)), uint64_t(vertex_out.value),
                           uint64_t(pixel_out.value), false);
      ++xps360_rpl::g.r.mod_single;
    }
    return true;
  }
  if (xps360_rpl::g.cur_slot) {  // XPS360 rpl mods: R2 / R1 slot
    static_assert(sizeof(Xps360DsModKey) <= xps360_rpl::kModKeyMax,
                  "XPS360 rpl: mod key size");
    Xps360DsModKey k0 = key;
    k0.gen = 0;
    uint64_t vs = 0, ps = 0;
    if (xps360_rpl::ModLookup(&k0, uint32_t(sizeof(k0)), &vs, &ps) == 1) {
      vertex_out.value = decltype(vertex_out.value)(vs);
      pixel_out.value = decltype(pixel_out.value)(ps);
      xps360_ds_mod_key_ = key;  // the single-slot memo follows
      xps360_ds_mod_vs_ = vertex_out.value;
      xps360_ds_mod_ps_ = pixel_out.value;
      xps360_ds_mod_valid_ = true;
      ++xps360_ds_n_[xps360_ds::kModHit];
      return true;
    }
    // 2 = verify: the real path runs, Xps360DsModsStore compares.
  }
  ++xps360_ds_n_[xps360_ds::kModMiss];
  return false;
}

bool VulkanCommandProcessor::Xps360DpModsCheckArm() {
  xps360_dp_mods_check_ = true;
  xps360_dp_mods_vs_ = xps360_ds_mod_vs_;
  xps360_dp_mods_ps_ = xps360_ds_mod_ps_;
  return true;
}

void VulkanCommandProcessor::Xps360DsModsStore(
    const Xps360DsModKey& key,
    const SpirvShaderTranslator::Modification& vertex,
    const SpirvShaderTranslator::Modification& pixel) {
  if (xps360_dp_mods_check_) {  // XPS360 dp verify: plan vs full
    xps360_dp_mods_check_ = false;
    Xps360DpVerified(xps360_dp::iF);
    if (uint64_t(vertex.value) != uint64_t(xps360_dp_mods_vs_) ||
        uint64_t(pixel.value) != uint64_t(xps360_dp_mods_ps_)) {
      Xps360DpBad(xps360_dp::iF,
                  fmt::format("shader modifications VS {:016X}/{:016X} PS "
                              "{:016X}/{:016X} (full/plan)",
                              uint64_t(vertex.value),
                              uint64_t(xps360_dp_mods_vs_),
                              uint64_t(pixel.value),
                              uint64_t(xps360_dp_mods_ps_))
                      .c_str());
    }
  }
  xps360_ds_mod_key_ = key;
  xps360_ds_mod_vs_ = vertex.value;
  xps360_ds_mod_ps_ = pixel.value;
  xps360_ds_mod_valid_ = true;
  if (xps360_rpl::g.cur_slot) {  // XPS360 rpl mods store (+ verify compare)
    Xps360DsModKey k0 = key;
    k0.gen = 0;
    xps360_rpl::ModStore(&k0, uint32_t(sizeof(k0)), uint64_t(vertex.value),
                         uint64_t(pixel.value), true);
  }
}

VulkanShader::VulkanTranslation* VulkanCommandProcessor::Xps360DsTranslation(
    VulkanShader* shader, uint64_t modification) {
  if (!cvars::ps5_draw_memo) {
    return static_cast<VulkanShader::VulkanTranslation*>(
        shader->GetOrCreateTranslation(modification));
  }
  // Exact key (translations live as long as their shader): any generation.
  uint64_t h = (uint64_t(uintptr_t(shader)) >> 4) ^ (modification * 0x9E3779B97F4A7C15ull);
  h ^= h >> 29;
  Xps360DsTr& e = xps360_ds_tr_[h & (kXps360DsTrSlots - 1)];
  if (e.shader == shader && e.modification == modification && e.translation) {
    ++xps360_ds_n_[xps360_ds::kTrHit];
    return e.translation;
  }
  ++xps360_ds_n_[xps360_ds::kTrMiss];
  VulkanShader::VulkanTranslation* translation =
      static_cast<VulkanShader::VulkanTranslation*>(
          shader->GetOrCreateTranslation(modification));
  e.shader = shader;
  e.modification = modification;
  e.translation = translation;
  return translation;
}

bool VulkanCommandProcessor::Xps360DsConfigurePipeline(
    VulkanShader::VulkanTranslation* vertex_shader,
    VulkanShader::VulkanTranslation* pixel_shader,
    const PrimitiveProcessor::ProcessingResult& primitive_processing_result,
    reg::RB_DEPTHCONTROL normalized_depth_control,
    uint32_t normalized_color_mask,
    VulkanRenderTargetCache::RenderPassKey render_pass_key, bool zpd_total,
    bool viz_survey, const AsyncPipelinePlan& async_plan,
    VulkanPipelineCache::Pipeline** pipeline_out) {
  xps360_ds3_pipe_hit_ = false;  // XPS360 ds3 B2: set on a memo hit below
  if (!cvars::ps5_draw_memo) {
    return pipeline_cache_->ConfigurePipeline(
        vertex_shader, pixel_shader, primitive_processing_result,
        normalized_depth_control, normalized_color_mask, render_pass_key,
        zpd_total, viz_survey, async_plan, pipeline_out);
  }
  // Everything GetCurrentStateDescription reads: the registers (generation),
  // the translations, these primitive-processing fields and the render pass.
  // The draw scale (geometry-shader choice for points) is a function of
  // RB_SURFACE_INFO, so the generation covers it.
  Xps360DsPipeKey key;
  std::memset(&key, 0, sizeof(key));
  key.gen = Xps360DpKey(xps360_dp::iP);  // XPS360 dp P (gen when off)
  key.vs_translation = vertex_shader;
  key.ps_translation = pixel_shader;
  key.initiator = register_file_->values[XE_GPU_REG_VGT_DRAW_INITIATOR] &
                  (cvars::ps5_pdc_memo_mask ? 0xFFFFu : 0xFFFFFFFFu);
  key.host_primitive_type =
      uint32_t(primitive_processing_result.host_primitive_type);
  key.host_vs_type =
      uint32_t(primitive_processing_result.host_vertex_shader_type);
  key.reset = uint32_t(primitive_processing_result.host_primitive_reset_enabled);
  key.depth_control = normalized_depth_control.value;
  key.color_mask = normalized_color_mask;
  key.render_pass = render_pass_key.key;
  // XPS360 fsx ds key: the ss3 dead-raster choice changes the pipeline too.
  key.flags = uint32_t(zpd_total) | (uint32_t(viz_survey) << 1) |
              (uint32_t(pipeline_cache_->Xps360DeadRaster()) << 2);
  // XPS360 fsx ds ready: reuse only a created, real pipeline - a pending one
  // or a placeholder goes through ConfigurePipeline (async plan, holds,
  // stand-ins, swaps).
  if (xps360_ds_pipe_ &&
      !std::memcmp(&key, &xps360_ds_pipe_key_, sizeof(key)) &&
      xps360_ds_pipe_->pipeline.load(std::memory_order_acquire) !=
          VK_NULL_HANDLE &&
      !xps360_ds_pipe_->creation_pending.load(std::memory_order_acquire) &&
      !xps360_ds_pipe_->is_placeholder.load(std::memory_order_acquire) &&
      !Xps360DpPipeVerifyArm()) {  // XPS360 dp P (verify: the full path)
    Xps360DpNote(xps360_dp::iP, true, xps360_dp_pipe_gen_at_);
    *pipeline_out = xps360_ds_pipe_;
    ++xps360_ds_n_[xps360_ds::kPipeHit];
    xps360_ds3_pipe_hit_ = true;  // XPS360 ds3 B2 hit
    if (xps360_rpl::g.cur_slot) {  // XPS360 rpl: keep this position's slot
      Xps360DsPipeKey k0 = key;
      k0.gen = 0;
      xps360_rpl::PipeStore(&k0, uint32_t(sizeof(k0)), xps360_ds_pipe_, false);
      ++xps360_rpl::g.r.pipe_single;
    }
    return true;
  }
  if (xps360_rpl::g.cur_slot) {  // XPS360 rpl pipeline: R2 / R1 slot
    static_assert(sizeof(Xps360DsPipeKey) <= xps360_rpl::kPipeKeyMax,
                  "XPS360 rpl: pipeline key size");
    Xps360DsPipeKey k0 = key;
    k0.gen = 0;
    void* p = nullptr;
    const int r = xps360_rpl::PipeLookup(&k0, uint32_t(sizeof(k0)), &p);
    if (r) {
      auto* pl = static_cast<VulkanPipelineCache::Pipeline*>(p);
      // the same rule as the single slot: only a created, real pipeline
      const bool ready =
          pl && pl->pipeline.load(std::memory_order_acquire) != VK_NULL_HANDLE &&
          !pl->creation_pending.load(std::memory_order_acquire) &&
          !pl->is_placeholder.load(std::memory_order_acquire);
      if (!ready) {
        xps360_rpl::PipeNotReady();
        xps360_rpl::g.pend.pipe_on = false;
      } else if (r == 1) {
        *pipeline_out = pl;
        ++xps360_ds_n_[xps360_ds::kPipeHit];
        xps360_ds3_pipe_hit_ = true;  // XPS360 ds3 B2 hit (same pipeline rule)
        xps360_ds_pipe_key_ = key;    // the single-slot memo follows
        xps360_ds_pipe_ = pl;
        return true;
      }
      // r == 2 = verify: ConfigurePipeline below, PipeStore compares.
    }
  }
  ++xps360_ds_n_[xps360_ds::kPipeMiss];
  if (!xps360_dp_pipe_check_) {
    Xps360DpNote(xps360_dp::iP, false, 0);
  }
  xps360_ds_pipe_ = nullptr;
  if (!pipeline_cache_->ConfigurePipeline(
          vertex_shader, pixel_shader, primitive_processing_result,
          normalized_depth_control, normalized_color_mask, render_pass_key,
          zpd_total, viz_survey, async_plan, pipeline_out)) {
    xps360_rpl::g.pend.pipe_on = false;  // XPS360 rpl: nothing to compare
    xps360_dp_pipe_check_ = false;
    return false;
  }
  xps360_ds_pipe_key_ = key;
  xps360_ds_pipe_ = *pipeline_out;
  xps360_dp_pipe_gen_at_ = xps360_ds_gen_;
  if (xps360_dp_pipe_check_) {  // XPS360 dp verify: plan vs full
    xps360_dp_pipe_check_ = false;
    Xps360DpVerified(xps360_dp::iP);
    if (*pipeline_out != xps360_dp_pipe_saved_) {
      Xps360DpBad(xps360_dp::iP, "a different pipeline");
    }
  }
  if (xps360_rpl::g.cur_slot) {  // XPS360 rpl pipeline store (+ verify compare)
    Xps360DsPipeKey k0 = key;
    k0.gen = 0;
    xps360_rpl::PipeStore(&k0, uint32_t(sizeof(k0)), *pipeline_out, true);
  }
  return true;
}

bool VulkanCommandProcessor::Xps360DpPipeVerifyArm() {
  if (!xps360_dp::f.on || !xps360_dp::VerifyNow(xps360_dp::iP)) {
    return false;
  }
  Xps360DpNote(xps360_dp::iP, true, xps360_dp_pipe_gen_at_);
  xps360_dp_pipe_check_ = true;
  xps360_dp_pipe_saved_ = xps360_ds_pipe_;
  return true;
}

VulkanCommandProcessor::Xps360DsVpKey VulkanCommandProcessor::Xps360DsVpKeyOf(
    uint32_t draw_resolution_scale_x, uint32_t draw_resolution_scale_y,
    reg::RB_DEPTHCONTROL normalized_depth_control,
    const VulkanShader* pixel_shader,
    VulkanRenderTargetCache::RenderPassKey render_pass_key,
    int32_t window_offset_tiles) {
  // GetViewportInfoArgs::Setup's inputs (pixel shader = writes depth; render
  // pass = sample locations) + SetupRegisterValues' registers (generation).
  Xps360DsVpKey key;
  std::memset(&key, 0, sizeof(key));
  key.gen = Xps360DpKey(xps360_dp::iV);  // XPS360 dp V (gen when off)
  key.ps = pixel_shader;
  key.scale_x = draw_resolution_scale_x;
  key.scale_y = draw_resolution_scale_y;
  key.depth_control = normalized_depth_control.value;
  key.render_pass = render_pass_key.key;
  key.window_nonzero = uint32_t(window_offset_tiles != 0);
  return key;
}

bool VulkanCommandProcessor::Xps360DsVpFind(const Xps360DsVpKey& key) {
  if (!cvars::ps5_draw_memo) {
    return false;
  }
  if (xps360_ds_vp_valid_ &&
      !std::memcmp(&key, &xps360_ds_vp_key_, sizeof(key))) {
    Xps360DpNote(xps360_dp::iV, true, xps360_dp_vp_gen_at_);
    if (xps360_dp::f.on && xps360_dp::VerifyNow(xps360_dp::iV)) {
      // XPS360 dp verify: the full path, Xps360DsVpStore compares.
      xps360_dp_vp_check_ = true;
      xps360_dp_vp_saved_ = previous_viewport_info_;
      ++xps360_ds_n_[xps360_ds::kVpMiss];
      return false;
    }
    ++xps360_ds_n_[xps360_ds::kVpHit];
    return true;
  }
  Xps360DpNote(xps360_dp::iV, false, 0);
  ++xps360_ds_n_[xps360_ds::kVpMiss];
  return false;
}

void VulkanCommandProcessor::Xps360DsVpStore(const Xps360DsVpKey& key) {
  // previous_viewport_info_ now holds this key's viewport.
  xps360_ds_vp_key_ = key;
  xps360_ds_vp_valid_ = true;
  xps360_dp_vp_gen_at_ = xps360_ds_gen_;
  if (xps360_dp_vp_check_) {  // XPS360 dp verify: plan vs full
    xps360_dp_vp_check_ = false;
    Xps360DpVerified(xps360_dp::iV);
    if (std::memcmp(&xps360_dp_vp_saved_, &previous_viewport_info_,
                    sizeof(previous_viewport_info_))) {
      Xps360DpBad(xps360_dp::iV, "viewport info");
    }
  }
}

bool VulkanCommandProcessor::Xps360DsSamplersSame(uint32_t j,
                                                  const VulkanShader* shader) {
  Xps360DsSamp& m = xps360_ds_samp_[j];
  if (!cvars::ps5_draw_memo || !shader) {
    m.valid = false;  // the caller clears and refills the list now
    return false;
  }
  // Same shader + no fetch constant changed + same submission: the list
  // (parameters and VkSamplers already used in this submission) is current.
  if (m.valid && m.shader == shader &&
      m.fetch_gen == xps360_ds_fetch_gen_ &&
      m.submission == GetCurrentSubmission() &&
      m.aniso == uint32_t(cvars::anisotropic_override) &&
      shader->bindings_ready()) {
    ++xps360_ds_n_[xps360_ds::kSampHit];
    return true;
  }
  ++xps360_ds_n_[xps360_ds::kSampMiss];
  m.valid = false;  // the caller clears and refills the list now
  return false;
}

void VulkanCommandProcessor::Xps360DsSamplersStore(
    const VulkanShader* vertex_shader, const VulkanShader* pixel_shader,
    const bool* samplers_gathered) {
  const uint64_t submission = GetCurrentSubmission();
  for (uint32_t j = 0; j < 2; ++j) {
    const VulkanShader* shader = j ? pixel_shader : vertex_shader;
    Xps360DsSamp& m = xps360_ds_samp_[j];
    m.valid = shader != nullptr && samplers_gathered[j];
    m.shader = shader;
    m.fetch_gen = xps360_ds_fetch_gen_;
    m.submission = submission;
    m.aniso = uint32_t(cvars::anisotropic_override);
  }
}

void VulkanCommandProcessor::Xps360DsSamplersReset() {
  xps360_ds_samp_[0].valid = false;
  xps360_ds_samp_[1].valid = false;
}

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XE_PLATFORM_PS5
