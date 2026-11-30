// XPS360 rp2 (2026-11-22): R2 v2 band replay - the VulkanCommandProcessor
// parts. See xps360_rp2.h for what is reused, what always runs and the proofs.
// Included by vulkan_command_processor.cc at global scope after
// xps360_ds3.inc (patch section rp2). API for the R1 v2 helper (rp3):
// K:/hydroid-work/tmp/rp2/API.md.

#if XE_PLATFORM_PS5

DEFINE_bool(ps5_rpl_tile_full, false,  // XPS360 rp2 cvars
            "XPS360 rp2: R2 v2 band replay - a draw at the same IB position "
            "later in the same frame (predicated-tiling bands) with the same "
            "full render state reuses the first band's shader modifications, "
            "sampler lists, pipeline and texture descriptor sets; everything "
            "with side effects runs for real. Needs ps5_rpl_tile + "
            "ps5_draw_memo. Default off.",
            "GPU");
DEFINE_bool(ps5_rp2_inject, true,
            "XPS360 rp2: with ps5_rpl_tile_full, put the first band's texture "
            "descriptor sets in place of the writes (image views and samplers "
            "proven equal). False = only the decisions are reused.",
            "GPU");

namespace xe {
namespace gpu {
namespace vulkan {

namespace {
template <typename T>
inline uint64_t Xps360Rp2H(T v) {
  uint64_t r = 0;
  std::memcpy(&r, &v, sizeof(v) < sizeof(r) ? sizeof(v) : sizeof(r));
  return r;
}
inline void Xps360Rp2Sig(const PrimitiveProcessor::ProcessingResult& pr,
                         uint32_t* sig) {
  sig[0] = uint32_t(pr.host_primitive_type);
  sig[1] = uint32_t(pr.index_buffer_type);
  sig[2] = uint32_t(pr.host_index_format);
  sig[3] = uint32_t(pr.host_primitive_reset_enabled);
  sig[4] = uint32_t(pr.tessellation_mode);
  sig[5] = uint32_t(pr.host_vertex_shader_type);
}
}  // namespace

bool VulkanCommandProcessor::Xps360Rp2Find(
    uint32_t i, const Xps360DsModKey& key, const VulkanShader* vertex_shader,
    const VulkanShader* pixel_shader,
    const PrimitiveProcessor::ProcessingResult& pr, bool memexport_used,
    bool viz_survey) {
  using namespace xps360_rp2;
  xps360_rp2_pend_ = false;
  xps360_rp2_rec_ = nullptr;
  xps360_rpl::Slot* s = xps360_rpl::g.cur_slot;
  if (!s || i) {
    return false;
  }
  // Plain draws only (the record is taken for these alone, see the header).
  if (memexport_used || viz_survey || active_segment_.report_measuring() ||
      debug_markers_enabled_ || cvars::log_draws || xps360_capture_active ||
      xps360_debug_skip.load(std::memory_order_relaxed) || xps360_uber_ ||
      !vertex_shader->bindings_ready() ||
      (pixel_shader && !pixel_shader->bindings_ready())) {
    ++g.c.miss_plain;
    return false;
  }
  Rec* r = RecFor(s);
  if (!r) {
    return false;
  }
  xps360_rp2_rec_ = r;
  xps360_rp2_key_ = key;
  xps360_rp2_key_.gen = 0;
  if (!Same(r, s)) {
    ++g.c.miss_empty;
    return false;
  }
  const bool same_frame = r->frame_no == xps360_rpl::g.frame_no &&
                          r->frame_cur == frame_current_;
  if (same_frame ? !g.tile : !g.allow_cross) {
    ++g.c.miss_frame;
    return false;
  }
  uint64_t a, b;
  xps360_rpl::CurF(a, b);
  if (a != r->fa || b != r->fb) {
    ++g.c.miss_state;
    return false;
  }
  if (r->key_n != sizeof(xps360_rp2_key_) ||
      std::memcmp(r->key, &xps360_rp2_key_, sizeof(xps360_rp2_key_))) {
    ++g.c.miss_key;
    return false;
  }
  uint32_t sig[6];
  Xps360Rp2Sig(pr, sig);
  if (std::memcmp(sig, r->sig, sizeof(sig))) {
    ++g.c.miss_prim;
    return false;
  }
  // Sampler parameters are a function of their fetch slots' words, the
  // binding (same shader) and two cvars.
  if (r->aniso != int32_t(cvars::anisotropic_override) ||
      r->allow_invalid != uint32_t(cvars::gpu_allow_invalid_fetch_constants)) {
    ++g.c.miss_fetch;
    return false;
  }
  {
    const uint32_t* const w0 =
        register_file_->values + XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0;
    uint32_t mask = r->fetch_mask, k = 0, f;
    while (xe::bit_scan_forward(mask, &f)) {
      mask &= mask - 1;
      if (std::memcmp(w0 + f * 6, r->fetch + k * 6, sizeof(uint32_t) * 6)) {
        ++g.c.miss_fetch;
        return false;
      }
      ++k;
    }
  }
  if (VerifyDue(!same_frame)) {
    xps360_rp2_pend_ = true;  // the real path runs; Xps360Rp2End compares
    return false;
  }
  ++(same_frame ? g.c.hits : g.c.hits_cross);
  return true;
}

bool VulkanCommandProcessor::Xps360Rp2Mods(
    SpirvShaderTranslator::Modification& vertex_out,
    SpirvShaderTranslator::Modification& pixel_out) {
  const auto* r = static_cast<const xps360_rp2::Rec*>(xps360_rp2_rec_);
  vertex_out.value = decltype(vertex_out.value)(r->mod_vs);
  pixel_out.value = decltype(pixel_out.value)(r->mod_ps);
  // The single-slot DS memo follows (as the rpl slot hit does).
  xps360_ds_mod_key_ = xps360_rp2_key_;
  xps360_ds_mod_key_.gen = xps360_ds_gen_;
  xps360_ds_mod_vs_ = vertex_out.value;
  xps360_ds_mod_ps_ = pixel_out.value;
  xps360_ds_mod_valid_ = true;
  return true;
}

bool VulkanCommandProcessor::Xps360Rp2Samplers(uint32_t j,
                                               const VulkanShader* shader) {
  using namespace xps360_rp2;
  const auto* r = static_cast<const Rec*>(xps360_rp2_rec_);
  if (!shader || !r) {
    return false;
  }
  std::vector<std::pair<VulkanTextureCache::SamplerParameters, VkSampler>>&
      list = j ? current_samplers_pixel_ : current_samplers_vertex_;
  const uint32_t n = r->ns[j];
  if (n != shader->GetSamplerBindingsAfterTranslation().size()) {
    return false;
  }
  // Same submission and no sampler destroyed since (5k generation): the
  // record's VkSamplers are this submission's. Otherwise UseSampler again.
  const bool same = r->submission == GetCurrentSubmission() &&
                    r->set_gen == xps360_set_reuse_generation_.load(
                                      std::memory_order_relaxed);
  list.resize(n);
  for (uint32_t k = 0; k < n; ++k) {
    VulkanTextureCache::SamplerParameters p;
    p.value = r->samp_param[j][k];
    VkSampler h;
    if (same) {
      std::memcpy(&h, &r->samp_handle[j][k], sizeof(h));
    } else {
      bool overflowed = false;
      h = texture_cache_->UseSampler(p, overflowed);
      if (h == VK_NULL_HANDLE) {
        ++g.c.samp_fail;
        list.clear();  // the real gather refills it
        return false;
      }
    }
    list[k] = std::make_pair(p, h);
  }
  ++(same ? g.c.samp_rec : g.c.samp_reused);
  return true;
}

bool VulkanCommandProcessor::Xps360Rp2Pipeline(
    uint32_t render_pass_key, VulkanPipelineCache::Pipeline** pipeline_out) {
  if (!xps360_rp2_hit_) {
    return false;
  }
  const auto* r = static_cast<const xps360_rp2::Rec*>(xps360_rp2_rec_);
  auto* pl = static_cast<VulkanPipelineCache::Pipeline*>(r->pipeline);
  const bool ready =
      pl && r->rp_key == render_pass_key &&
      pl->pipeline.load(std::memory_order_acquire) != VK_NULL_HANDLE &&
      !pl->creation_pending.load(std::memory_order_acquire) &&
      !pl->is_placeholder.load(std::memory_order_acquire);
  if (!ready) {
    ++xps360_rp2::g.c.pipe_real;  // ConfigurePipeline with the real inputs
    return false;
  }
  *pipeline_out = pl;
  xps360_ds3_pipe_hit_ = false;  // B2 keys on the DS memo's own hit
  ++xps360_rp2::g.c.pipe_rec;
  return true;
}

// Views + samplers of a stage equal the record's (= the set's contents).
bool VulkanCommandProcessor::Xps360Rp2StageSame(uint32_t j,
                                                const VulkanShader* shader,
                                                const void* rec) {
  const auto* r = static_cast<const xps360_rp2::Rec*>(rec);
  const auto& textures = shader->GetTextureBindingsAfterTranslation();
  const auto& list = j ? current_samplers_pixel_ : current_samplers_vertex_;
  if (textures.size() != r->nv[j] || list.size() != r->ns[j]) {
    return false;
  }
  for (uint32_t k = 0; k < r->ns[j]; ++k) {
    if (list[k].first.value != r->samp_param[j][k] ||
        Xps360Rp2H(list[k].second) != r->samp_handle[j][k]) {
      return false;
    }
  }
  for (uint32_t k = 0; k < r->nv[j]; ++k) {
    const auto& t = textures[k];
    if (Xps360Rp2H(texture_cache_->GetActiveBindingOrNullImageView(
            t.fetch_constant, t.dimension, bool(t.is_signed))) !=
        r->view[j][k]) {
      return false;
    }
  }
  return true;
}

void VulkanCommandProcessor::Xps360Rp2Inject(
    const VulkanShader* vertex_shader, const VulkanShader* pixel_shader,
    const VulkanPipelineCache::Pipeline* pipeline, bool flags_ok) {
  using namespace xps360_rp2;
  const auto* r = static_cast<const Rec*>(xps360_rp2_rec_);
  if (!g.inject || !r) {
    return;
  }
  // Transient sets live until their frame completes; a destroyed view /
  // sampler moves the 5k generation; ds2 owns the handles on stage 2;
  // bindless pixel sets carry per-draw slot indices in a uniform buffer.
  if (!flags_ok || xps360_ds2_mode_ || (xps360_bindless_ && !xps360_bindless_uber_only_) ||
      r->frame_cur != frame_current_ || r->frame_no != xps360_rpl::g.frame_no ||
      r->set_gen != xps360_set_reuse_generation_.load(std::memory_order_relaxed) ||
      pipeline != r->pipeline ||
      static_cast<const void*>(current_guest_graphics_pipeline_layout_) != r->layout) {
    ++g.c.inject_refused;
    return;
  }
  const VulkanShader* shaders[2] = {vertex_shader, pixel_shader};
  uint32_t mask = 0;
  bool any = false;
  for (uint32_t j = 0; j < 2; ++j) {
    const VulkanShader* sh = shaders[j];
    if (!sh || (sh->GetTextureBindingsAfterTranslation().empty() &&
                sh->GetSamplerBindingsAfterTranslation().empty())) {
      continue;
    }
    // All stages with bindings or none: clearing a slot's change bit for one
    // stage could hide it from the other stage's set.
    if (!r->set_ok[j] || !Xps360Rp2StageSame(j, sh, r)) {
      ++g.c.inject_refused;
      return;
    }
    mask |= sh->GetUsedTextureMaskAfterTranslation();
    any = true;
  }
  if (!any) {
    return;
  }
  for (uint32_t j = 0; j < 2; ++j) {
    const VulkanShader* sh = shaders[j];
    if (!sh || !r->set_ok[j]) {
      continue;
    }
    const uint32_t index =
        j ? uint32_t(SpirvShaderTranslator::kDescriptorSetTexturesPixel)
          : uint32_t(SpirvShaderTranslator::kDescriptorSetTexturesVertex);
    VkDescriptorSet h;
    std::memcpy(&h, &r->set[j], sizeof(h));
    if (current_graphics_descriptor_sets_[index] != h) {
      current_graphics_descriptor_sets_[index] = h;
      current_graphics_descriptor_sets_bound_up_to_date_ &=
          ~(UINT32_C(1) << index);
    }
    current_graphics_descriptor_set_values_up_to_date_ |= UINT32_C(1) << index;
    if (j) {
      current_textures_pixel_shader_ = pixel_shader;
      current_written_samplers_pixel_ = current_samplers_pixel_;
    } else {
      current_textures_vertex_shader_ = vertex_shader;
      current_written_samplers_vertex_ = current_samplers_vertex_;
    }
  }
  // The views were proven equal to the sets' contents.
  texture_cache_->ResetTextureBindingsChanged(mask);
  ++g.c.injected;
}

void VulkanCommandProcessor::Xps360Rp2End(
    uint64_t vs_mod, uint64_t ps_mod,
    const VulkanPipelineCache::Pipeline* pipeline, VkPipeline bound_pipeline,
    const VulkanShader* vertex_shader, const VulkanShader* pixel_shader,
    const PrimitiveProcessor::ProcessingResult& pr, uint32_t render_pass_key,
    bool plain, size_t p0, VkPipeline ctx) {
  using namespace xps360_rp2;
  auto* r = static_cast<Rec*>(xps360_rp2_rec_);
  const bool hit = xps360_rp2_hit_;
  const bool pend = xps360_rp2_pend_;
  xps360_rp2_rec_ = nullptr;
  xps360_rp2_hit_ = false;
  xps360_rp2_pend_ = false;
  xps360_rpl::Slot* s = xps360_rpl::g.cur_slot;
  if (!r || !s || !g.on) {
    return;
  }
  const uint64_t hash = deferred_command_buffer_.Xps360Rp2StreamHash(
      p0, Xps360Rp2H(shared_memory_->buffer()),
      Xps360Rp2H(shared_memory_->host_buffer()));
  const uint64_t ctx_h = Xps360Rp2H(ctx);
  if (hit) {
    // Produced words of the replayed draw vs the band-1 record.
    if (!r->stream_ok || r->stream_ctx != ctx_h) {
      ++g.c.stream_ctx;
    } else if (r->stream_hash == hash) {
      ++g.c.stream_same;
    } else {
      ++g.c.stream_diff;
      if (g.diff_logs < 8) {
        ++g.diff_logs;
        XELOGI("XPS360 rp2: replayed draw's command words differ from the "
               "record (IB {:08X} len {} draw {}, same bound pipeline before)",
               s->ptr, s->len, s->ord);
      }
    }
    return;
  }
  if (pend && Same(r, s)) {
    // Verify: the real path's results against what the record would give.
    const char* what = nullptr;
    if (!plain) {
      what = "draw kind (not a plain real-pipeline draw)";
    } else if (vs_mod != r->mod_vs || ps_mod != r->mod_ps) {
      what = "shader modifications";
    } else if (render_pass_key == r->rp_key &&
               (pipeline != r->pipeline ||
                Xps360Rp2H(bound_pipeline) != r->vk_pipeline)) {
      what = "pipeline";
    } else {
      const VulkanShader* shaders[2] = {vertex_shader, pixel_shader};
      for (uint32_t j = 0; j < 2 && !what; ++j) {
        if (!shaders[j]) continue;
        const auto& list = j ? current_samplers_pixel_ : current_samplers_vertex_;
        // Handles only where the hit would have reused them (same
        // submission, no sampler destroyed since). Texture views are not
        // compared: a changed view only refuses the injection (host test:
        // comparing them gives false differences after a texture re-make).
        const bool handles =
            r->submission == GetCurrentSubmission() &&
            r->set_gen ==
                xps360_set_reuse_generation_.load(std::memory_order_relaxed);
        bool same = list.size() == r->ns[j];
        for (uint32_t k = 0; same && k < r->ns[j]; ++k) {
          same = list[k].first.value == r->samp_param[j][k] &&
                 (!handles ||
                  Xps360Rp2H(list[k].second) == r->samp_handle[j][k]);
        }
        if (!same) {
          what = j ? "pixel sampler list" : "vertex sampler list";
        }
      }
      if (!what && r->stream_ok && r->stream_ctx == ctx_h &&
          r->stream_hash != hash) {
        what = "produced command words";
      }
    }
    if (what) {
      xps360_rp2::Bad(s, what);
    } else {
      xps360_rpl::CheckF(s);  // the incremental state hash vs the registers
    }
    if (!xps360_rpl::g.rpl) {
      return;
    }
  }
  // Store this real-path draw as the position's record.
  if (!plain || !pipeline ||
      pipeline->pipeline.load(std::memory_order_acquire) != bound_pipeline ||
      pipeline->is_placeholder.load(std::memory_order_acquire) ||
      pipeline->creation_pending.load(std::memory_order_acquire)) {
    r->valid = 0;
    ++g.c.store_refused;
    return;
  }
  const VulkanShader* shaders[2] = {vertex_shader, pixel_shader};
  uint32_t fmask = 0;
  for (uint32_t j = 0; j < 2; ++j) {
    if (!shaders[j]) {
      r->ns[j] = 0;
      r->nv[j] = 0;
      r->set_ok[j] = 0;
      continue;
    }
    const auto& sb = shaders[j]->GetSamplerBindingsAfterTranslation();
    const auto& tb = shaders[j]->GetTextureBindingsAfterTranslation();
    const auto& list = j ? current_samplers_pixel_ : current_samplers_vertex_;
    if (sb.size() > kMaxS || tb.size() > kMaxS || list.size() != sb.size()) {
      r->valid = 0;
      ++g.c.store_refused;
      return;
    }
    for (const auto& b : sb) fmask |= UINT32_C(1) << b.fetch_constant;
    r->ns[j] = uint8_t(list.size());
    for (uint32_t k = 0; k < list.size(); ++k) {
      r->samp_param[j][k] = list[k].first.value;
      r->samp_handle[j][k] = Xps360Rp2H(list[k].second);
    }
    r->nv[j] = uint8_t(tb.size());
    for (uint32_t k = 0; k < tb.size(); ++k) {
      r->view[j][k] = Xps360Rp2H(texture_cache_->GetActiveBindingOrNullImageView(
          tb[k].fetch_constant, tb[k].dimension, bool(tb[k].is_signed)));
    }
    const uint32_t index =
        j ? uint32_t(SpirvShaderTranslator::kDescriptorSetTexturesPixel)
          : uint32_t(SpirvShaderTranslator::kDescriptorSetTexturesVertex);
    r->set_ok[j] = uint8_t(
        !xps360_ds2_mode_ && (!tb.empty() || !sb.empty()) &&
        (current_graphics_descriptor_set_values_up_to_date_ >> index) & 1);
    r->set[j] = Xps360Rp2H(current_graphics_descriptor_sets_[index]);
  }
  if (uint32_t(__builtin_popcount(fmask)) > kMaxFetch) {
    r->valid = 0;
    ++g.c.store_refused;
    return;
  }
  {
    const uint32_t* const w0 =
        register_file_->values + XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0;
    uint32_t mask = fmask, k = 0, f;
    while (xe::bit_scan_forward(mask, &f)) {
      mask &= mask - 1;
      std::memcpy(r->fetch + k * 6, w0 + f * 6, sizeof(uint32_t) * 6);
      ++k;
    }
  }
  r->fetch_mask = fmask;
  r->ptr = s->ptr;
  r->len = s->len;
  r->ord = s->ord;
  r->frame_no = xps360_rpl::g.frame_no;
  r->frame_cur = frame_current_;
  r->submission = GetCurrentSubmission();
  r->set_gen = xps360_set_reuse_generation_.load(std::memory_order_relaxed);
  xps360_rpl::CurF(r->fa, r->fb);
  static_assert(sizeof(Xps360DsModKey) <= kKeyMax, "XPS360 rp2: key size");
  std::memcpy(r->key, &xps360_rp2_key_, sizeof(xps360_rp2_key_));
  r->key_n = uint32_t(sizeof(xps360_rp2_key_));
  Xps360Rp2Sig(pr, r->sig);
  r->mod_vs = vs_mod;
  r->mod_ps = ps_mod;
  r->pipeline = const_cast<VulkanPipelineCache::Pipeline*>(pipeline);
  r->vk_pipeline = Xps360Rp2H(bound_pipeline);
  r->layout = current_guest_graphics_pipeline_layout_;
  r->rp_key = render_pass_key;
  r->aniso = int32_t(cvars::anisotropic_override);
  r->allow_invalid = uint32_t(cvars::gpu_allow_invalid_fetch_constants);
  r->stream_hash = hash;
  r->stream_ctx = ctx_h;
  r->stream_ok = 1;
  r->valid = 1;
  ++g.c.stores;
}

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XE_PLATFORM_PS5
