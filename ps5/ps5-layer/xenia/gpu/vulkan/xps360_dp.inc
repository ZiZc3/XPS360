/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 dp (2026-11-25): the Draw Plan, VulkanCommandProcessor parts (see    *
 * xenia/gpu/xps360_dp.h). Included by vulkan_command_processor.cc after the  *
 * ds3 code. Everything as before unless ps5_draw_plan is on.                 *
 ******************************************************************************
 */

namespace xe {
namespace gpu {
namespace vulkan {

#if XE_PLATFORM_PS5
// The hardware numbers xps360_dp.h's table uses.
static_assert(XE_GPU_REG_COHER_DEST_BASE_0 == 0x2006 &&
                  XE_GPU_REG_COHER_DEST_BASE_7 == 0x200D &&
                  XE_GPU_REG_PA_SC_SCREEN_SCISSOR_TL == 0x200E &&
                  XE_GPU_REG_PA_SC_SCREEN_SCISSOR_BR == 0x200F &&
                  XE_GPU_REG_PA_SC_WINDOW_SCISSOR_TL == 0x2081 &&
                  XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR == 0x2082 &&
                  XE_GPU_REG_PA_SC_CLIPRECT_RULE == 0x2083 &&
                  XE_GPU_REG_PA_SC_CLIPRECT_3_BR == 0x208B,
              "XPS360 dp: scissor register numbers");
static_assert(XE_GPU_REG_VGT_MAX_VTX_INDX == 0x2100 &&
                  XE_GPU_REG_VGT_INDX_OFFSET == 0x2102 &&
                  XE_GPU_REG_VGT_MULTI_PRIM_IB_RESET_INDX == 0x2103 &&
                  XE_GPU_REG_RB_COLOR_MASK == 0x2104 &&
                  XE_GPU_REG_RB_BLEND_RED == 0x2105 &&
                  XE_GPU_REG_RB_BLEND_ALPHA == 0x2108 &&
                  XE_GPU_REG_RB_FOG_COLOR_RED == 0x2109 &&
                  XE_GPU_REG_RB_FOG_COLOR_BLUE == 0x210B &&
                  XE_GPU_REG_RB_STENCILREFMASK_BF == 0x210C &&
                  XE_GPU_REG_RB_STENCILREFMASK == 0x210D &&
                  XE_GPU_REG_RB_ALPHA_REF == 0x210E &&
                  XE_GPU_REG_PA_CL_VPORT_XSCALE == 0x210F &&
                  XE_GPU_REG_PA_CL_VPORT_ZOFFSET == 0x2114,
              "XPS360 dp: 0x2100 block register numbers");
static_assert(XE_GPU_REG_SQ_PROGRAM_CNTL == 0x2180 &&
                  XE_GPU_REG_SQ_CONTEXT_MISC == 0x2181 &&
                  XE_GPU_REG_SQ_INTERPOLATOR_CNTL == 0x2182 &&
                  XE_GPU_REG_PA_CL_VTE_CNTL == 0x2206 &&
                  XE_GPU_REG_PA_SU_POINT_SIZE == 0x2280 &&
                  XE_GPU_REG_PA_SU_POINT_MINMAX == 0x2281 &&
                  XE_GPU_REG_VGT_HOS_MAX_TESS_LEVEL == 0x2286 &&
                  XE_GPU_REG_VGT_HOS_MIN_TESS_LEVEL == 0x2287 &&
                  XE_GPU_REG_PA_SU_VTX_CNTL == 0x2302 &&
                  XE_GPU_REG_RB_COPY_CONTROL == 0x2318 &&
                  XE_GPU_REG_RB_COLOR_DEST_MASK == 0x2326 &&
                  XE_GPU_REG_PA_SU_POLY_OFFSET_FRONT_SCALE == 0x2380 &&
                  XE_GPU_REG_PA_SU_POLY_OFFSET_BACK_OFFSET == 0x2383 &&
                  XE_GPU_REG_PA_CL_POINT_X_RAD == 0x2384 &&
                  XE_GPU_REG_PA_CL_POINT_CULL_RAD == 0x2387 &&
                  XE_GPU_REG_PA_CL_UCP_0_X == 0x2388 &&
                  XE_GPU_REG_PA_CL_UCP_5_W == 0x239F &&
                  XE_GPU_REG_SHADER_CONSTANT_000_X == 0x4000,
              "XPS360 dp: other register numbers");

namespace {
// Version for decision i (tagged), or the old generation with the plan off.
// S (and D) use the plan only on the host render-target path (the fragment
// shader interlock system constants read more registers).
inline bool Xps360DpHostRt(const RenderTargetCache& rtc) {
  return rtc.GetPath() == RenderTargetCache::Path::kHostRenderTargets;
}
}  // namespace

uint64_t VulkanCommandProcessor::Xps360DpKey(uint32_t i) const {
  if (!xps360_dp::f.on ||
      (i == xps360_dp::iS && !Xps360DpHostRt(*render_target_cache_))) {
    return xps360_ds_gen_;
  }
  return xps360_dp_ver_[i] | xps360_dp::kTag;
}

void VulkanCommandProcessor::Xps360DpNote(uint32_t i, bool hit,
                                          uint64_t gen_at) {
  if (!xps360_dp::f.on) return;
  if (hit) {
    ++xps360_dp::g.hit[i];
    if (gen_at != xps360_ds_gen_) ++xps360_dp::g.extra[i];
  } else {
    ++xps360_dp::g.miss[i];
  }
}

void VulkanCommandProcessor::Xps360DpBad(uint32_t i, const char* what) {
  ++xps360_dp::g.bad[i];
  ++xps360_dp::total_bad;
  if (xps360_dp::bad_logs < 40) {
    ++xps360_dp::bad_logs;
    XELOGE("XPS360 dp verify: DIFFERENT {} ({}) | frame {} | versions F{} P{} "
           "R{} V{} D{} S{} gen {} | VS {:016X}",
           xps360_dp::kName[i], what, frame_current_, xps360_dp_ver_[0],
           xps360_dp_ver_[1], xps360_dp_ver_[2], xps360_dp_ver_[3],
           xps360_dp_ver_[4], xps360_dp_ver_[5], xps360_ds_gen_,
           active_vertex_shader()
               ? static_cast<const Shader*>(active_vertex_shader())
                     ->ucode_data_hash()
               : 0);
  }
}

void VulkanCommandProcessor::Xps360DpVerified(uint32_t i) {
  ++xps360_dp::g.verified[i];
  ++xps360_dp::total_verified;
}

// ---------------------------------------------------------------------------
// Draw entry (every IssueDraw, before anything reads the registers).
void VulkanCommandProcessor::Xps360DpDrawBegin() {
  if (xps360_dp::f.meter) ++xps360_dp::g.draws;
  if (xps360_dp::f.census) xps360_dp::CensusDraw();
}

// ---------------------------------------------------------------------------
// F: the front analysis. The same calls, in the same order, as IssueDraw's
// own code between the VIZ test and the host polygon offset.
bool VulkanCommandProcessor::Xps360DpFrontCompute(Xps360DpFront& o) {
  const RegisterFile& regs = *register_file_;
  o.viz_survey = draw_util::IsVIZSurveyDraw(regs);
  const xenos::EdramMode edram_mode =
      regs.Get<reg::RB_MODECONTROL>().edram_mode;
  if (edram_mode == xenos::EdramMode::kCopy ||
      regs.Get<reg::RB_SURFACE_INFO>().surface_pitch == 0) {
    return false;  // IssueCopy / no draw: IssueDraw's own path
  }
  auto vertex_shader = static_cast<VulkanShader*>(active_vertex_shader());
  if (!vertex_shader) {
    return false;
  }
  pipeline_cache_->AnalyzeShaderUcode(*vertex_shader);
  o.primitive_polygonal = draw_util::IsPrimitivePolygonal(regs);
  o.is_rasterization_done =
      draw_util::IsRasterizationPotentiallyDone(regs, o.primitive_polygonal);
  VulkanShader* pixel_shader = nullptr;
  if (o.is_rasterization_done &&
      edram_mode == xenos::EdramMode::kColorDepth) {
    pixel_shader = static_cast<VulkanShader*>(active_pixel_shader());
    if (pixel_shader) {
      pipeline_cache_->AnalyzeShaderUcode(*pixel_shader);
      if (!draw_util::IsPixelShaderNeededWithRasterization(*pixel_shader,
                                                           regs)) {
        pixel_shader = nullptr;
      }
    }
  }
  o.pixel_shader = pixel_shader;
  o.ps_param_gen_pos = UINT32_MAX;
  o.interpolator_mask =
      pixel_shader ? (vertex_shader->writes_interpolators() &
                      pixel_shader->GetInterpolatorInputMask(
                          regs.Get<reg::SQ_PROGRAM_CNTL>(),
                          regs.Get<reg::SQ_CONTEXT_MISC>(), o.ps_param_gen_pos))
                   : 0;
  const reg::RB_DEPTHCONTROL depth = draw_util::GetNormalizedDepthControl(regs);
  o.depth_control = depth.value;
  o.color_mask = pixel_shader ? draw_util::GetNormalizedColorMask(
                                    regs, pixel_shader->writes_color_targets())
                              : 0;
  o.offset = draw_util::HostDepthPolygonOffset();
  o.apply_offset =
      pixel_shader && !pixel_shader->writes_depth() &&
      render_target_cache_->GetPath() ==
          RenderTargetCache::Path::kHostRenderTargets &&
      draw_util::GetHostDepthPolygonOffsetIfNeeded(
          regs, o.primitive_polygonal, depth, o.color_mask, o.offset);
  if (!o.apply_offset) {
    o.offset = draw_util::HostDepthPolygonOffset();
  }
  return true;
}

const VulkanCommandProcessor::Xps360DpFront*
VulkanCommandProcessor::Xps360DpFrontGet() {
  if (!xps360_dp::f.on || !cvars::ps5_draw_memo) {
    return nullptr;
  }
  const void* const vs = active_vertex_shader();
  const void* const ps = active_pixel_shader();
  if (!vs) {
    return nullptr;
  }
  const uint32_t initiator =
      register_file_->values[XE_GPU_REG_VGT_DRAW_INITIATOR] & 0xFFFFu;
  const uint32_t* const sq =
      &register_file_->values[XE_GPU_REG_SQ_PROGRAM_CNTL];  // + MISC, INTERP
  const uint64_t ver = xps360_dp_ver_[xps360_dp::iF] | xps360_dp::kTag;
  uint64_t h = (uint64_t(uintptr_t(vs)) >> 4) * 0x9E3779B97F4A7C15ull;
  h ^= (uint64_t(uintptr_t(ps)) >> 4) * 0xC2B2AE3D27D4EB4Full;
  h ^= initiator;
  h ^= h >> 31;
  Xps360DpFront& e = xps360_dp_front_[h & (kXps360DpFrontSlots - 1)];
  if (e.valid && e.ver == ver && e.vs == vs && e.ps_active == ps &&
      e.initiator == initiator && e.sq[0] == sq[0] && e.sq[1] == sq[1] &&
      e.sq[2] == sq[2]) {
    Xps360DpNote(xps360_dp::iF, true, e.gen_at);
    if (xps360_dp::VerifyNow(xps360_dp::iF)) {
      Xps360DpFront fresh = e;
      const bool ok = Xps360DpFrontCompute(fresh);
      Xps360DpVerified(xps360_dp::iF);
      const bool same =
          ok && fresh.viz_survey == e.viz_survey &&
          fresh.primitive_polygonal == e.primitive_polygonal &&
          fresh.is_rasterization_done == e.is_rasterization_done &&
          fresh.pixel_shader == e.pixel_shader &&
          fresh.interpolator_mask == e.interpolator_mask &&
          fresh.ps_param_gen_pos == e.ps_param_gen_pos &&
          fresh.depth_control == e.depth_control &&
          fresh.color_mask == e.color_mask &&
          fresh.apply_offset == e.apply_offset &&
          !std::memcmp(&fresh.offset, &e.offset, sizeof(e.offset));
      if (!same) {
        Xps360DpBad(xps360_dp::iF,
                    fmt::format("ok {} viz {}/{} poly {}/{} raster {}/{} ps "
                                "{}/{} interp {:X}/{:X} depth {:08X}/{:08X} "
                                "color {:X}/{:X} offset {}/{}",
                                ok, fresh.viz_survey, e.viz_survey,
                                fresh.primitive_polygonal,
                                e.primitive_polygonal,
                                fresh.is_rasterization_done,
                                e.is_rasterization_done,
                                fresh.pixel_shader != nullptr,
                                e.pixel_shader != nullptr,
                                fresh.interpolator_mask, e.interpolator_mask,
                                fresh.depth_control, e.depth_control,
                                fresh.color_mask, e.color_mask,
                                fresh.apply_offset, e.apply_offset)
                        .c_str());
        if (!ok) {
          e.valid = false;
          return nullptr;
        }
        e = fresh;  // the full result
      }
    }
    return &e;
  }
  Xps360DpNote(xps360_dp::iF, false, 0);
  Xps360DpFront fresh;
  if (!Xps360DpFrontCompute(fresh)) {
    return nullptr;
  }
  fresh.ver = ver;
  fresh.vs = vs;
  fresh.ps_active = ps;
  fresh.initiator = initiator;
  fresh.sq[0] = sq[0];
  fresh.sq[1] = sq[1];
  fresh.sq[2] = sq[2];
  fresh.gen_at = xps360_ds_gen_;
  fresh.valid = true;
  e = fresh;
  return &e;
}

// ---------------------------------------------------------------------------
// D: UpdateDynamicState is skipped while nothing it reads moved and nothing
// is pending (every update-needed flag clear = the command buffer has the
// last call's state; BeginSubmission and the ss draws set them).
bool VulkanCommandProcessor::Xps360DpDynamicSkip(
    const draw_util::ViewportInfo& viewport_info, bool primitive_polygonal,
    reg::RB_DEPTHCONTROL normalized_depth_control,
    uint32_t draw_resolution_scale_x, uint32_t draw_resolution_scale_y,
    bool depth_bias_in_pixel_shader, bool window_offset_in_edram) {
  if (!xps360_dp::f.on || !Xps360DpHostRt(*render_target_cache_)) {
    return false;
  }
  Xps360DpDynKey key;
  std::memset(&key, 0, sizeof(key));
  key.ver = xps360_dp_ver_[xps360_dp::iD] | xps360_dp::kTag;
  static_assert(sizeof(key.viewport) >= sizeof(viewport_info),
                "XPS360 dp: viewport key size");
  std::memcpy(key.viewport, &viewport_info, sizeof(viewport_info));
  key.depth_control = normalized_depth_control.value;
  key.scale_x = draw_resolution_scale_x;
  key.scale_y = draw_resolution_scale_y;
  key.flags = uint32_t(primitive_polygonal) |
              (uint32_t(depth_bias_in_pixel_shader) << 1) |
              (uint32_t(window_offset_in_edram) << 2);
  const bool pending =
      dynamic_viewport_update_needed_ || dynamic_scissor_update_needed_ ||
      dynamic_depth_bias_update_needed_ ||
      dynamic_blend_constants_update_needed_ ||
      dynamic_stencil_compare_mask_front_update_needed_ ||
      dynamic_stencil_compare_mask_back_update_needed_ ||
      dynamic_stencil_write_mask_front_update_needed_ ||
      dynamic_stencil_write_mask_back_update_needed_ ||
      dynamic_stencil_reference_front_update_needed_ ||
      dynamic_stencil_reference_back_update_needed_;
  if (!pending && xps360_dp_dyn_valid_ &&
      !std::memcmp(&key, &xps360_dp_dyn_key_, sizeof(key))) {
    Xps360DpNote(xps360_dp::iD, true, xps360_dp_dyn_gen_);
    if (xps360_dp::VerifyNow(xps360_dp::iD)) {
      // The full call must record nothing.
      const size_t before = deferred_command_buffer_.Xps360Length();
      UpdateDynamicState(viewport_info, primitive_polygonal,
                         normalized_depth_control, draw_resolution_scale_x,
                         draw_resolution_scale_y, depth_bias_in_pixel_shader,
                         window_offset_in_edram);
      Xps360DpVerified(xps360_dp::iD);
      if (deferred_command_buffer_.Xps360Length() != before) {
        Xps360DpBad(xps360_dp::iD,
                    fmt::format("full call recorded {} bytes",
                                deferred_command_buffer_.Xps360Length() -
                                    before)
                        .c_str());
      }
    }
    return true;
  }
  Xps360DpNote(xps360_dp::iD, false, 0);
  // The caller runs UpdateDynamicState now: afterwards the command buffer
  // holds this key's state.
  xps360_dp_dyn_key_ = key;
  xps360_dp_dyn_valid_ = true;
  xps360_dp_dyn_gen_ = xps360_ds_gen_;
  return false;
}

// ---------------------------------------------------------------------------
// R: 2z gate (verify: a hit runs Update and compares what it gives).
bool VulkanCommandProcessor::Xps360DpRtGate(bool same) {
  if (!xps360_dp::f.on) return same;
  Xps360DpNote(xps360_dp::iR, same, xps360_dp_rt_gen_);
  if (same && xps360_dp::VerifyNow(xps360_dp::iR)) {
    xps360_dp_rt_check_ = true;
    xps360_dp_rt_pass_ = render_target_cache_->last_update_render_pass_key().key;
    xps360_dp_rt_fb_ = render_target_cache_->last_update_framebuffer();
    xps360_dp_rt_scale_ = (render_target_cache_->GetDrawScaleX() << 16) |
                          render_target_cache_->GetDrawScaleY();
    return false;
  }
  return same;
}

void VulkanCommandProcessor::Xps360DpRtAfterUpdate() {
  xps360_dp_rt_gen_ = xps360_ds_gen_;
  if (!xps360_dp_rt_check_) return;
  xps360_dp_rt_check_ = false;
  Xps360DpVerified(xps360_dp::iR);
  const uint32_t pass = render_target_cache_->last_update_render_pass_key().key;
  const void* fb = render_target_cache_->last_update_framebuffer();
  const uint32_t scale = (render_target_cache_->GetDrawScaleX() << 16) |
                         render_target_cache_->GetDrawScaleY();
  if (pass != xps360_dp_rt_pass_ || fb != xps360_dp_rt_fb_ ||
      scale != xps360_dp_rt_scale_) {
    Xps360DpBad(xps360_dp::iR,
                fmt::format("render pass {:08X}/{:08X} framebuffer {} "
                            "scale {:X}/{:X} (full/plan)",
                            pass, xps360_dp_rt_pass_,
                            fb == xps360_dp_rt_fb_ ? "same" : "differ", scale,
                            xps360_dp_rt_scale_)
                    .c_str());
  }
}

// ---------------------------------------------------------------------------
// S: system constants with the verify (a 3e fast-path hit is redone through
// the full update from the same state and the two results compared).
void VulkanCommandProcessor::Xps360DpSystemConstants(
    bool primitive_polygonal,
    const PrimitiveProcessor::ProcessingResult& primitive_processing_result,
    bool shader_32bit_index_dma, const draw_util::ViewportInfo& viewport_info,
    uint32_t used_texture_mask, reg::RB_DEPTHCONTROL normalized_depth_control,
    uint32_t normalized_color_mask,
    const draw_util::HostDepthPolygonOffset* host_depth_polygon_offset,
    int32_t window_offset_tiles) {
  if (!xps360_dp::f.on || !xps360_dp::f.verify) {
    UpdateSystemConstantValues(
        primitive_polygonal, primitive_processing_result,
        shader_32bit_index_dma, viewport_info, used_texture_mask,
        normalized_depth_control, normalized_color_mask,
        host_depth_polygon_offset, window_offset_tiles);
    return;
  }
  const SpirvShaderTranslator::SystemConstants before = system_constants_;
  const uint32_t cb_before = current_constant_buffers_up_to_date_;
  const bool fetch_before = xps360_fetch_written_;
  const bool stale_before = xps360_sc_count_stale_;
  const uint64_t skips_before = xps360_ds_n_[xps360_ds::kScSkip];
  UpdateSystemConstantValues(primitive_polygonal, primitive_processing_result,
                             shader_32bit_index_dma, viewport_info,
                             used_texture_mask, normalized_depth_control,
                             normalized_color_mask, host_depth_polygon_offset,
                             window_offset_tiles);
  const bool fast = xps360_ds_n_[xps360_ds::kScSkip] != skips_before;
  if (!fast || !xps360_dp_sc_plan_hit_ ||
      !xps360_dp::VerifyNow(xps360_dp::iS)) {
    return;
  }
  const SpirvShaderTranslator::SystemConstants plan = system_constants_;
  const uint32_t cb_plan = current_constant_buffers_up_to_date_;
  system_constants_ = before;
  current_constant_buffers_up_to_date_ = cb_before;
  xps360_fetch_written_ = fetch_before;
  xps360_sc_count_stale_ = stale_before;
  xps360_sc_valid_ = false;  // the full update this time
  UpdateSystemConstantValues(primitive_polygonal, primitive_processing_result,
                             shader_32bit_index_dma, viewport_info,
                             used_texture_mask, normalized_depth_control,
                             normalized_color_mask, host_depth_polygon_offset,
                             window_offset_tiles);
  Xps360DpVerified(xps360_dp::iS);
  // The count the 3e path keeps lazily (4g) is not a decision.
  SpirvShaderTranslator::SystemConstants plan_cmp = plan;
  plan_cmp.vertex_index_count = system_constants_.vertex_index_count;
  if (std::memcmp(&plan_cmp, &system_constants_, sizeof(plan_cmp))) {
    const uint8_t* a = reinterpret_cast<const uint8_t*>(&plan_cmp);
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&system_constants_);
    size_t at = 0;
    while (at < sizeof(plan_cmp) && a[at] == b[at]) ++at;
    Xps360DpBad(xps360_dp::iS,
                fmt::format("system constants differ from byte {} of {}", at,
                            sizeof(plan_cmp))
                    .c_str());
  }
  // Dirty if either path found it dirty.
  current_constant_buffers_up_to_date_ &= cb_plan;
}

// ---------------------------------------------------------------------------
void VulkanCommandProcessor::Xps360DpReset() {
  for (Xps360DpFront& e : xps360_dp_front_) e.valid = false;
  xps360_dp_dyn_valid_ = false;
  xps360_dp_rt_check_ = false;
  xps360_dp::BumpAll(xps360_dp_ver_);
}

void VulkanCommandProcessor::Xps360DpOnSwap() {
  namespace dp = xps360_dp;
  static bool logged = false;
  static uint64_t frames = 0;
  const bool was_on = dp::f.on;
  dp::f.on = cvars::ps5_draw_plan;
  dp::f.verify = cvars::ps5_draw_plan_verify;
  dp::f.meter = cvars::ps5_draw_plan_meter || cvars::ps5_gpt_meter;
  dp::f.census = cvars::ps5_draw_plan_census;
  if (!logged || was_on != dp::f.on) {
    logged = true;
    XELOGI("XPS360 dp: Draw Plan {} (ps5_draw_plan; needs ps5_draw_memo {}), "
           "verify 1 in {} (ps5_draw_plan_verify), census {}",
           dp::f.on ? "ON" : "off", cvars::ps5_draw_memo ? "on" : "OFF",
           dp::f.verify, dp::f.census ? "on" : "off");
  }
  if (!dp::f.meter) {
    frames = 0;
    dp::g = dp::Counters();
    return;
  }
  if (++frames < 300) return;
  const double nf = double(frames);
  std::string s = fmt::format(
      "XPS360 dp: per frame over {} swaps | draws {:.0f} | plan {}", frames,
      double(dp::g.draws) / nf, dp::f.on ? "on" : "off");
  for (uint32_t i = 0; i < dp::kCount; ++i) {
    const uint64_t n = dp::g.hit[i] + dp::g.miss[i];
    s += fmt::format(" | {} hit {:.0f} miss {:.0f} ({:.1f}%) extra {:.0f}",
                     dp::kName[i], double(dp::g.hit[i]) / nf,
                     double(dp::g.miss[i]) / nf,
                     n ? 100.0 * double(dp::g.hit[i]) / double(n) : 0.0,
                     double(dp::g.extra[i]) / nf);
    if (dp::f.verify) {
      s += fmt::format(" verified {} bad {}", dp::g.verified[i], dp::g.bad[i]);
    }
  }
  if (dp::f.verify) {
    s += fmt::format(" | since launch verified {} bad {}", dp::total_verified,
                     dp::total_bad);
  }
  if (dp::f.census) {
    // Top 24 registers by changes a frame.
    uint32_t top[24] = {}, topn[24] = {};
    for (uint32_t r = 0; r < dp::kStateRegs; ++r) {
      const uint32_t c = dp::census_count[r];
      if (!c || c <= topn[23]) continue;
      uint32_t k = 23;
      while (k > 0 && topn[k - 1] < c) {
        top[k] = top[k - 1];
        topn[k] = topn[k - 1];
        --k;
      }
      top[k] = r;
      topn[k] = c;
    }
    s += " | census";
    for (uint32_t k = 0; k < 24 && topn[k]; ++k) {
      s += fmt::format(" {:04X}:{:.0f}/{:X}", top[k], double(topn[k]) / nf,
                       dp::kMask[top[k]]);
    }
    std::memset(dp::census_count, 0, sizeof(dp::census_count));
  }
  XELOGI("{}", s);
  dp::g = dp::Counters();
  frames = 0;
}
#endif  // XE_PLATFORM_PS5

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe
