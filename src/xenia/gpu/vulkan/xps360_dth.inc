// XPS360 dt-h, pipeline-cache side (included at the end of
// vulkan_pipeline_cache.cc, patch section "dth").
//
// ps5_lazy_spirv (OFF): with ps5_late_bind (7s) every new shader of a
// late-bound draw was translated ucode -> SPIR-V on the GPU thread, only for
// its texture / sampler bindings (the pipeline itself is built on a creation
// thread, the direct translator does not use that translation at all). In
// the burst frames that is the whole frame: Forza f3307 284 ms with 96 new
// shaders (4.9 MB of SPIR-V) and 0 draws waiting, f4131 300 ms (84 shaders),
// Halo f5951 284 ms (52 shaders, 5.3 MB), MC f694 (214 shaders) - the guest
// spins on the GPU meanwhile. With the switch on, a shader nobody has
// translated yet gets its binding lists from the analysed ucode
// (xps360_dth::Gather, Edge's own rules, host-checked equal on the 5-title
// corpus), adopted through ss3's SpirvShader::Xps360AdoptBindings + the
// layout ids (Xps360BindingLayoutSetup), and the translation is left to the
// pipeline's creation thread (as ps5_ss_bindings did for stage-thread
// translations). Every later real translation compares its own lists with
// the adopted ones (ss3 t-check): "XPS360 ss3 bindings MISMATCH" must never
// appear. A shader whose bindings a real translation published first keeps
// the old path (its layout ids may still be in the making on another thread).
//
// Meter (always counted, printed with ps5_direct_wait_log on frames >= 100
// ms): "XPS360 dt-h translate: ..." = SPIR-V translations on the GPU thread
// vs other threads in the frame, and what the switch took off the GPU thread.

// (cvars declared in gpu/vulkan/xps360_dth.h, global scope)

namespace xps360_dth_lazy {
// GPU thread only.
struct LazyState {
  std::unordered_set<const void*> adopted;
  uint64_t f_new[2] = {}, f_again = 0, f_old = 0, f_lost = 0, f_none = 0;
  uint64_t f_gather_ns = 0;
  uint64_t r_new[2] = {}, r_again = 0, r_old = 0, r_lost = 0, r_none = 0;
  uint64_t lines = 0;
  bool start_logged = false;
};
inline LazyState g_lazy;
}  // namespace xps360_dth_lazy

void VulkanPipelineCache::Xps360DthInit() {
  xps360_dth_lazy_ = cvars::ps5_lazy_spirv && cvars::ps5_late_bind;
  xps360_dth_state_ = xps360_dth_lazy_ ? 1 : 0;
  if (xps360_dth_lazy_) {
    // The ss3 check in SpirvShaderTranslator::PostTranslation.
    xe::xps360_ss::bindings_check.store(true, std::memory_order_relaxed);
  }
  XELOGI("XPS360 dt-h: lazy SPIR-V {} (ps5_lazy_spirv{}: a new shader of a "
         "late-bound draw gets its texture / sampler bindings from the "
         "analysed ucode and is translated to SPIR-V by its pipeline's "
         "creation thread, not the GPU thread; every later translation is "
         "checked against them); translate meter on stutter frames {}",
         xps360_dth_lazy_ ? "ON" : "off",
         cvars::ps5_lazy_spirv && !cvars::ps5_late_bind
             ? " - needs ps5_late_bind"
             : "",
         cvars::ps5_direct_wait_log ? "ON" : "off (ps5_direct_wait_log)");
}

// GPU thread, a late-bound draw: true = |shader|'s bindings are known without
// translating it here (its translation is left to the creation thread).
bool VulkanPipelineCache::Xps360DthBindingsFor(VulkanShader* shader) {
  xps360_dth_lazy::LazyState& s = xps360_dth_lazy::g_lazy;
  const uint32_t kind = shader->type() == xenos::ShaderType::kPixel ? 1 : 0;
  if (s.adopted.count(shader)) {
    // A modification of a shader adopted before: bindings and layout ids are
    // complete.
    ++s.f_again;
    ++s.r_again;
    return true;
  }
  if (shader->bindings_ready()) {
    // A real translation published them (its layout ids maybe not yet).
    ++s.f_old;
    ++s.r_old;
    return false;
  }
  const uint64_t t0 = ::xps360_dth::NowNs();
  xe::gpu::xps360_dth::GatheredBindings gathered;
  if (!xe::gpu::xps360_dth::Gather(*shader, gathered)) {
    ++s.f_none;
    ++s.r_none;
    return false;
  }
  if (!shader->Xps360AdoptBindings(gathered.textures, gathered.samplers,
                                   gathered.used_texture_mask)) {
    // A translation of this shader is publishing its own right now.
    ++s.f_lost;
    ++s.r_lost;
    return false;
  }
  // Nobody has translated it, nobody set up its layout ids: done here,
  // complete before the draw goes on (as ss3's handover).
  Xps360BindingLayoutSetup(*shader);
  s.adopted.insert(shader);
  s.f_gather_ns += ::xps360_dth::NowNs() - t0;
  ++s.f_new[kind];
  ++s.r_new[kind];
  return true;
}

// GPU thread, every swap (vulkan_command_processor.cc, next to the ss3 swap).
void VulkanPipelineCache::Xps360DthSwap(uint32_t frame_us, uint64_t frame) {
  ::xps360_dth::TranslateMeter& m = ::xps360_dth::g_translate;
  if (!m.gpu_known.load(std::memory_order_relaxed)) {
    m.gpu_thread = std::this_thread::get_id();
    m.gpu_known.store(true, std::memory_order_release);
  }
  if (xps360_dth_state_ < 0) {
    Xps360DthInit();
  }
  xps360_dth_lazy::LazyState& s = xps360_dth_lazy::g_lazy;
  uint64_t n[2], bytes[2], ns[2], mx[2];
  for (int k = 0; k < 2; ++k) {
    n[k] = m.n[k].exchange(0, std::memory_order_relaxed);
    bytes[k] = m.bytes[k].exchange(0, std::memory_order_relaxed);
    ns[k] = m.ns[k].exchange(0, std::memory_order_relaxed);
    mx[k] = m.max_ns[k].exchange(0, std::memory_order_relaxed);
  }
  if (cvars::ps5_direct_wait_log && frame_us >= 100000 && s.lines < 400) {
    ++s.lines;
    XELOGI(
        "XPS360 dt-h translate: frame {} ({:.1f} ms) | ucode->SPIR-V on the "
        "GPU thread {} shaders ({} KB, {:.1f} ms, longest {:.2f} ms), on other "
        "threads {} ({} KB, {:.1f} ms) | lazy SPIR-V {}: bindings from the "
        "ucode for {} new VS + {} new PS ({:.0f} us), {} more modifications "
        "left to the creation threads, {} kept the old path (bindings "
        "published by a real translation first), {} lost the race, {} not "
        "gathered | run: GPU thread {} shaders {:.0f} ms, other threads {} "
        "{:.0f} ms; lazy {} VS + {} PS, again {}, old path {}",
        frame, frame_us / 1000.0, n[0], bytes[0] / 1024, double(ns[0]) / 1e6,
        double(mx[0]) / 1e6, n[1], bytes[1] / 1024, double(ns[1]) / 1e6,
        xps360_dth_lazy_ ? "ON" : "off", s.f_new[0], s.f_new[1],
        double(s.f_gather_ns) / 1e3, s.f_again, s.f_old, s.f_lost, s.f_none,
        m.run_n[0].load(std::memory_order_relaxed),
        double(m.run_ns[0].load(std::memory_order_relaxed)) / 1e6,
        m.run_n[1].load(std::memory_order_relaxed),
        double(m.run_ns[1].load(std::memory_order_relaxed)) / 1e6,
        s.r_new[0], s.r_new[1], s.r_again, s.r_old);
  }
  s.f_new[0] = s.f_new[1] = 0;
  s.f_again = s.f_old = s.f_lost = s.f_none = 0;
  s.f_gather_ns = 0;
}
