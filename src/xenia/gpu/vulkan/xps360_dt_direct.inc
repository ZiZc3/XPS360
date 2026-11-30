// XPS360 dt-b: the direct translator in the draw path (W8) and its console
// self-check (W10). Included at the end of vulkan_pipeline_cache.cc
// (namespace xe::gpu::vulkan, PS5 only), after the dt-a probe. Library:
// gpu/xps360_dt/ (dtw W1-W3 + W6, dtf W4/W5), template route:
// gpu/xps360_dt_tmpl.h. Cvars (top of vulkan_pipeline_cache.cc, patch "dtb"):
//
//  ps5_direct_shaders (false): a draw whose pipeline is still compiling (the
//    7s late bind) is drawn with stage objects whose machine code the direct
//    translator wrote, at once, through the ss stage-object path; the real
//    pipeline keeps compiling on the creation threads and is bound as soon as
//    it exists (ss replay = the swap). A stage the direct translator refuses
//    (for any reason) keeps today's path for its draws. Without
//    ps5_speedshader the ss store runs "direct-only" (no SPIR-V stage objects
//    of game shaders): a draw goes direct only if all its stages are direct.
//  ps5_direct_verify (false): every direct stage is first checked on a
//    low-priority thread: its object and today's object (Edge's SPIR-V of the
//    same stage, compiled by the driver) are drawn off screen into 64x64
//    RGBA32F targets with the same synthetic inputs (constants, a 1 MiB
//    shared-memory stand-in, small 2D-array / 3D / cube textures) and every
//    word is compared; a mismatch puts the stage on the run's "never direct"
//    list. Verify alone = compare only, nothing new on screen. Verify + show
//    = a stage is drawn direct only after it passed (until then, and after a
//    mismatch, its draws keep today's path); with ps5_speedshader on, verified
//    stages are not shown (the SPIR-V stage compile owns them).
//
// Templates (one per interface class, xps360_dt_tmpl.h): [dt-c] vertex and
// pixel shaders both get a synthetic SPIR-V template with the class's
// interface (the VS one reads the subgroup invocation ID, so the driver never
// compiles it with NGG culling); a PS whose own dry run fails is skipped and
// the class waits for its next shader. "XPS360 dt template:" lines give every
// class's result and the exact reason of a failure. Resolution scale > 1 is
// translated (PsParamGen, power-of-two scales).
// Built on the dt thread; while a class has none, its stages keep today's
// path ("template pending"). No direct blob or template is ever written to
// today's shader / pipeline storage.
//
// [dt-d] (all off = dt-c): ps5_direct_inline_template builds a class's
// template on the GPU thread at its first draw (no "template pending");
// ps5_direct_inline_verify runs the self-check there, right before a stage's
// first use (shown at once when it passed); ps5_direct_mixed gives refused
// stages a background SPIR-V stage object in the direct-only store so draws
// pairing it with a direct stage are drawn at once; ps5_direct_wait_log logs
// per frame >= 100 ms which draws went to their pipeline and why.
//
// Logs (only when on): "XPS360 dt: frame F | direct VS / PS served ..." every
// 256 frames when something changed; "XPS360 dt verify: VS|PS hash ..." per
// checked stage (first 300 + every mismatch); "XPS360 dt: refused hash ..."
// (first 64).

namespace {
namespace xps360_dtd {

inline uint64_t NowNs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}
constexpr uint32_t kW = 64, kH = 64, kRts = 4, kUboSlot = 4096;
constexpr uint32_t kSharedBytes = 1u << 20;
constexpr uint32_t kCanary = 0x7FBADBADu;
inline uint64_t StageKey(uint64_t hash, uint64_t mod, bool pixel) {
  return hash ^ (mod * 0x9E3779B97F4A7C15ull) ^ (pixel ? 0x5053ull << 48 : 0);
}
// The translation runs in the default float environment whatever the
// calling thread's MXCSR (the host check ran there).
struct FpDefault {
  uint32_t saved;
  FpDefault() : saved(_mm_getcsr()) { _mm_setcsr(0x1F80u); }
  ~FpDefault() { _mm_setcsr(saved); }
};

// [v2] A private translation of the game's analysed shader: no clone and no
// second AnalyzeUcode per direct stage (host: -17 us a stage, -60 % of the
// first-use time with the other v2 cuts). The analysis is read-only after
// the shader's first use; Edge's own translations stay in the shader's map,
// this one is never in it (any thread may hold one). Quiet(): marked invalid
// at the end of the direct translation, so Edge's "Shader ... translated
// successfully" line is not logged for it (756 lines in a dt-d Halo run; the
// direct result is the translator's StageCode, not this object's validity).
struct DtTranslation final : Shader::Translation {
  DtTranslation(Shader& s, uint64_t m) : Shader::Translation(s, m) {}
  static void Quiet(Shader::Translation& t) {
    static_cast<DtTranslation&>(t).MakeInvalid();
  }
};

}  // namespace xps360_dtd
}  // namespace

std::atomic<VulkanPipelineCache::Xps360DtdState*> g_xps360_dtd{nullptr};

struct VulkanPipelineCache::Xps360DtdState {
  enum : uint8_t { kNone, kPending, kReady, kFailed };
  enum : uint8_t { kDirectUntried = 0, kDirectRefused = 1, kDirectVerifying = 2 };
  VulkanPipelineCache* cache = nullptr;
  const ui::vulkan::VulkanDevice* vd = nullptr;
  VkDevice dev = VK_NULL_HANDLE;
  bool show = false, verify = false, ss_on = false;
  PFN_vkCreateShadersEXT create = nullptr;
  PFN_vkDestroyShaderEXT destroy = nullptr;
  PFN_vkGetShaderBinaryDataEXT get_binary = nullptr;
  dt::TranslatorOptions opt;
  uint32_t shared_binding_count = 1;
  // GPU thread.
  std::unique_ptr<dt::DirectTranslator> gpu_tr;
  StringBuffer gpu_disasm;
  std::unordered_set<uint64_t> verify_queued;

  // [v2] ps5_direct_async: one stage's direct translation (template of its
  // class first when needed, translate, blob, vkCreateShadersEXT) on a
  // worker thread. |shader| = the game's analysed shader (lives until the
  // cache's Shutdown, which stops the workers first).
  struct AsyncJob {
    Xps360SsStage* stage = nullptr;
    VulkanShader* shader = nullptr;
    xps360_dtb::Iface f;
    uint64_t hash = 0;
    uint64_t queued_ns = 0;
  };

  struct Class {
    std::atomic<uint8_t> state{kNone};
    uint32_t tries = 0;
    bool pixel = false;
    xps360_dt::Template t;
    dt::TemplateAbi abi;
    // [dt-c] Under |mutex|: why the class failed (kFailed), and the shaders
    // whose own dry run failed (they never go direct; the class tries the
    // next shader instead of queueing the same one again).
    std::string why;
    std::unordered_map<uint64_t, std::string> bad;
    // [v2] Under |mutex|: async jobs of this class waiting for the template
    // another worker is building (queued again, at the front, when it ends).
    std::vector<AsyncJob> waiting;
  };
  // [dt-c] "XPS360 dt template:" lines (first 200).
  std::atomic<uint32_t> template_lines{0};
  struct Job {
    bool verify = false;
    Xps360SsStage* stage = nullptr;
    xps360_dtb::Iface f;
    uint64_t hash = 0;
    std::vector<uint32_t> ucode;
  };
  std::mutex mutex;  // classes, jobs, never
  std::condition_variable cond;
  std::unordered_map<uint64_t, std::unique_ptr<Class>> classes;
  std::deque<Job> jobs;
  std::unordered_set<uint64_t> never;
  bool stop = false;
  std::thread thread;

  // Counters (any thread).
  std::atomic<uint64_t> a_served[2] = {}, a_tr_ns[2] = {}, a_tr_max_ns[2] = {},
                        a_create_ns{0}, a_create_max_ns{0}, a_templates[2] = {},
                        a_template_ns{0}, a_template_failed{0}, a_v_equal{0},
                        a_v_nan{0}, a_v_mismatch{0}, a_v_failed{0},
                        a_v_empty{0}, a_v_shown{0}, a_draws_direct{0},
                        a_draws_swapped{0};
  std::mutex reasons_mutex;
  std::map<std::string, uint64_t> reasons[2];
  std::atomic<uint32_t> refuse_lines{0}, verify_lines{0};
  // [dt-d] ps5_direct_inline_template / ps5_direct_inline_verify /
  // ps5_direct_mixed / ps5_direct_wait_log (all off = dt-c).
  bool inline_template = false, inline_verify = false, mixed = false,
       wait_log = false;
  // GPU thread: Edge's translator for the inline self-check (today's object).
  std::unique_ptr<SpirvShaderTranslator> gpu_edge;
  std::atomic<uint64_t> a_inline_templates{0}, a_inline_template_ns{0},
      a_inline_template_max_ns{0}, a_inline_verifies{0}, a_inline_verify_ns{0},
      a_inline_verify_max_ns{0}, a_mixed_served{0}, a_mixed_blocked{0},
      a_mixed_queued{0};
  // [dt-d] Why a stage is not direct (wait log): the last reason per stage.
  std::mutex why_mutex;
  std::unordered_map<const void*, std::string> why_of;
  void SetWhy(const void* stage, const std::string& why) {
    if (!wait_log || !stage) return;
    std::lock_guard<std::mutex> lock(why_mutex);
    why_of[stage] = why.size() > 72 ? why.substr(0, 72) : why;
  }
  // [dt-d] GPU thread: the draws of the current frame that went to their
  // pipeline (the 7s wait) and why; logged for frames >= 100 ms.
  std::map<std::string, uint32_t> frame_why;
  std::unordered_set<const void*> frame_pipelines;
  uint32_t frame_waits = 0, stutter_lines = 0;
  uint64_t frame_t0 = 0;
  // [dt-e] The same reasons summed over every stutter frame of the run (the
  // 256-frame dt-d line), and how many stutter frames / draws that is.
  std::map<std::string, uint64_t> run_why;
  uint64_t run_stutter_frames = 0, run_stutter_draws = 0;
  double run_stutter_ms = 0.0;
  // [v2] ps5_direct_async (off = dt-e): workers, their queue, counters.
  enum : uint8_t { kDirectInFlight = 3 };  // Xps360SsStage::direct: on a worker
  bool async = false;
  std::mutex amutex;  // aq, astop (never held while |mutex| is wanted)
  std::condition_variable acond;
  std::deque<AsyncJob> aq;
  bool astop = false;
  std::vector<std::thread> aworkers;
  std::atomic<uint64_t> a_async_jobs{0}, a_async_ns{0}, a_async_max_ns{0},
      a_async_latency_ns{0}, a_async_latency_max_ns{0}, a_async_helped{0},
      a_async_refused{0}, a_async_parked{0}, a_async_depth_max{0};
  // Swaps (GPU thread: Prepare + replay).
  std::mutex swap_mutex;
  std::unordered_map<const void*, uint64_t> first_direct_ns;
  uint64_t swaps = 0;
  double saved_ms = 0.0, saved_max_ms = 0.0;
  uint64_t log_swaps = 0, log_stamp = 0;
  // [dt-f] background optimised pipelines (ps5_direct_bg_throttle /
  // ps5_direct_no_optimise): pipelines of draws served by stage objects,
  // offered to the creation queue's background list once (GPU thread).
  bool bg = false, bg_never = false;
  std::unordered_set<const void*> bg_seen;
  uint64_t bg_offered = 0, bg_demoted = 0, bg_log_stamp = 0;
  // [dt-g] CPU / lock meter of the stutter frames (GPU thread, every swap):
  // the previous swap's counters, and the TSC rate measured against the
  // steady clock.
  static constexpr int kDtg = 24;
  uint64_t g_prev[kDtg] = {};
  bool g_have = false;
  uint64_t g_tsc0 = 0, g_ns0 = 0;

  // |log|: a line (first 64); temporary reasons (template pending, bindings
  // not known yet) are counted per draw and not logged.
  void Refuse(bool pixel, uint64_t hash, const std::string& why, bool log = true) {
    {
      std::lock_guard<std::mutex> lock(reasons_mutex);
      ++reasons[pixel][why];
    }
    if (log && refuse_lines.fetch_add(1, std::memory_order_relaxed) < 64) {
      XELOGI("XPS360 dt: refused {} {:016X} - {}", pixel ? "PS" : "VS", hash,
             why);
    }
  }
  static void Max(std::atomic<uint64_t>& m, uint64_t v) {
    uint64_t cur = m.load(std::memory_order_relaxed);
    while (v > cur && !m.compare_exchange_weak(cur, v)) {
    }
  }

  // [dt-j] ps5_direct_tess: a stage interface of a domain shader.
  static bool IsTes(const xps360_dtb::Iface& f) {
    return !f.pixel &&
           Shader::IsHostVertexShaderTypeDomain(
               SpirvShaderTranslator::Modification(f.modification)
                   .vertex.host_vertex_shader_type);
  }
  // [dt-j] Edge's fixed tessellation stages as stage objects (created once,
  // in the background, at the start with ps5_direct_tess): the host VS
  // (0 indexed, 1 adaptive; next stage the hull shader) and the hull shaders
  // [PipelineTessellationMode - 1][PipelineTessellationPatchType - 1] as
  // GetTessellationControlShader picks them (1-control-point variants for
  // discrete / continuous, the adaptive ones).
  std::thread tess_thread;
  std::atomic<int> tess_state{0};  // 0 not started, 1 building, 2 ready, 3 failed
  VkShaderEXT tess_vs[2] = {};
  VkShaderEXT tess_tcs[3][2] = {};
  uint64_t tess_build_ns = 0;
  std::string tess_why;
  std::atomic<uint64_t> a_tess_draws{0};
  // [dt-j2] ps5_direct_tess_mode: 0 direct domain shader, 1 Edge's SPIR-V
  // domain shader as a stage object (the same fixed host VS + hull stages:
  // separates "fixed stages / driver path hang" from "direct TES hang"),
  // 2 build only (fixed stages + direct TES made, draws keep their
  // pipeline). Hang guard: a marker file is written before the first
  // tessellated stage-object draw is submitted and removed when that
  // submission completed; a run that finds it (same mode) starts with
  // tessellation off (ps5_direct_tess_force ignores it).
  uint32_t tess_mode = 0;
  bool tess_marker = false, tess_done_logged = false;
  uint64_t tess_marker_submission = 0;
  uint32_t tess_draw_lines = 0;
  uint64_t a_tess_spirv = 0, a_tess_build_only = 0;
  std::unique_ptr<SpirvShaderTranslator> tess_edge;
  static constexpr const char* kTessMarker = "/data/xps360/dtj-tess-inflight.txt";
  void BuildTessStages() {
    const uint64_t t0 = xps360_dtd::NowNs();
    VkDescriptorSetLayout layouts[4];
    bool ok = Layouts(false, 0, 0, layouts);
    if (!ok) tess_why = "set layouts";
    auto make = [&](const uint32_t* code, size_t bytes, VkShaderStageFlagBits stage,
                    VkShaderStageFlags next, VkShaderEXT& out) {
      if (!ok) return;
      VkShaderCreateInfoEXT ci = {VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT};
      ci.stage = stage;
      ci.nextStage = next;
      ci.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
      ci.codeSize = bytes;
      ci.pCode = code;
      ci.pName = "main";
      ci.setLayoutCount = 4;
      ci.pSetLayouts = layouts;
      const VkResult r = create(dev, 1, &ci, nullptr, &out);
      if (r != VK_SUCCESS) {
        out = VK_NULL_HANDLE;
        ok = false;
        tess_why = fmt::format("vkCreateShadersEXT = {}", int(r));
      }
    };
    const VkShaderStageFlagBits kV = VK_SHADER_STAGE_VERTEX_BIT,
                                kC = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
    const VkShaderStageFlags kNextC = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
                             kNextE = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
    make(::shaders::tessellation_indexed_vs, sizeof(::shaders::tessellation_indexed_vs),
         kV, kNextC, tess_vs[0]);
    make(::shaders::tessellation_adaptive_vs, sizeof(::shaders::tessellation_adaptive_vs),
         kV, kNextC, tess_vs[1]);
    make(::shaders::discrete_triangle_1cp_hs, sizeof(::shaders::discrete_triangle_1cp_hs),
         kC, kNextE, tess_tcs[0][0]);
    make(::shaders::discrete_quad_1cp_hs, sizeof(::shaders::discrete_quad_1cp_hs),
         kC, kNextE, tess_tcs[0][1]);
    make(::shaders::continuous_triangle_1cp_hs,
         sizeof(::shaders::continuous_triangle_1cp_hs), kC, kNextE, tess_tcs[1][0]);
    make(::shaders::continuous_quad_1cp_hs, sizeof(::shaders::continuous_quad_1cp_hs),
         kC, kNextE, tess_tcs[1][1]);
    make(::shaders::adaptive_triangle_hs, sizeof(::shaders::adaptive_triangle_hs),
         kC, kNextE, tess_tcs[2][0]);
    make(::shaders::adaptive_quad_hs, sizeof(::shaders::adaptive_quad_hs), kC,
         kNextE, tess_tcs[2][1]);
    tess_build_ns = xps360_dtd::NowNs() - t0;
    tess_state.store(ok ? 2 : 3, std::memory_order_release);
    XELOGI("XPS360 dt-j: fixed tessellation stage objects (2 host VS + 6 hull "
           "shaders) {} in {:.1f} ms{}{}",
           ok ? "READY" : "FAILED", tess_build_ns / 1e6, ok ? "" : " - ",
           ok ? "" : tess_why);
  }
  void DestroyTessStages() {
    if (tess_thread.joinable()) tess_thread.join();
    for (VkShaderEXT& v : tess_vs)
      if (v) { destroy(dev, v, nullptr); v = VK_NULL_HANDLE; }
    for (auto& m : tess_tcs)
      for (VkShaderEXT& v : m)
        if (v) { destroy(dev, v, nullptr); v = VK_NULL_HANDLE; }
  }

  bool Layouts(bool pixel, uint32_t t, uint32_t s, VkDescriptorSetLayout* l) {
    return cache->command_processor_.Xps360SsStageSetLayouts(!pixel, t, s, l);
  }
  // [dt-j] |tes|: a domain shader (tessellation evaluation stage object).
  VkShaderEXT Make(bool pixel, VkShaderCodeTypeEXT type, const void* code,
                   size_t size, uint32_t t, uint32_t s, VkResult* res = nullptr,
                   bool tes = false) {
    VkDescriptorSetLayout layouts[4];
    if (!Layouts(pixel, t, s, layouts)) {
      if (res) *res = VK_ERROR_UNKNOWN;
      return VK_NULL_HANDLE;
    }
    VkShaderCreateInfoEXT ci = {VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT};
    ci.stage = pixel ? VK_SHADER_STAGE_FRAGMENT_BIT
               : tes ? VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT
                     : VK_SHADER_STAGE_VERTEX_BIT;
    ci.nextStage = pixel ? 0 : VK_SHADER_STAGE_FRAGMENT_BIT;
    ci.codeType = type;
    ci.codeSize = size;
    ci.pCode = code;
    ci.pName = "main";
    ci.setLayoutCount = 4;
    ci.pSetLayouts = layouts;
    VkShaderEXT sh = VK_NULL_HANDLE;
    const VkResult r = create(dev, 1, &ci, nullptr, &sh);
    if (res) *res = r;
    return r == VK_SUCCESS ? sh : VK_NULL_HANDLE;
  }

  // The direct object of one stage from its class template. |real| gives
  // Edge's binding lists. Any thread with its own translator.
  bool Build(dt::DirectTranslator& tr, StringBuffer& disasm, const Class& c,
             const xps360_dtb::Iface& f, uint64_t hash, const uint32_t* ucode,
             size_t dwords, const SpirvShader* real, VkShaderEXT& out,
             std::string& why, uint64_t* tr_ns, uint64_t* create_ns) {
    out = VK_NULL_HANDLE;
    const uint64_t t0 = xps360_dtd::NowNs();
    xps360_dtb::Made made;
    bool ok;
    if (real && real->is_ucode_analyzed()) {
      // [v2] the analysed shader itself, through a private translation.
      xps360_dtd::DtTranslation translation(const_cast<SpirvShader&>(*real),
                                            f.modification);
      xps360_dtd::FpDefault fp;
      tr.QuietNext(&xps360_dtd::DtTranslation::Quiet);
      ok = xps360_dtb::MakeDirect(tr, c.t, c.abi, f, translation, *real, made, why);
    } else {
      // dt-d route (no analysed shader at hand): a private analysed copy.
      VulkanShader clone(vd, f.pixel ? xenos::ShaderType::kPixel
                                     : xenos::ShaderType::kVertex,
                         hash, ucode, dwords, std::endian::native);
      clone.AnalyzeUcode(disasm);
      if (!clone.is_ucode_analyzed()) {
        why = "invalid ucode";
        return false;
      }
      auto* translation = clone.GetOrCreateTranslation(f.modification);
      xps360_dtd::FpDefault fp;
      ok = translation &&
           xps360_dtb::MakeDirect(tr, c.t, c.abi, f, *translation, clone, made, why);
      if (!translation) why = "no translation";
    }
    const uint64_t t1 = xps360_dtd::NowNs();
    if (tr_ns) *tr_ns = t1 - t0;
    if (!ok) {
      return false;
    }
    VkResult r;
    out = Make(f.pixel, VK_SHADER_CODE_TYPE_BINARY_EXT, made.blob.data(),
               made.blob.size(), f.textures, f.samplers, &r, IsTes(f));
    if (create_ns) *create_ns = xps360_dtd::NowNs() - t1;
    if (!out) {
      why = fmt::format("vkCreateShadersEXT(BINARY) = {}", int(r));
      return false;
    }
    return true;
  }

  // ------------------------------------------------------------- templates
  // [dt-d] |inline_build|: on the GPU thread at the class's first need
  // (ps5_direct_inline_template), with the GPU thread's translator.
  void BuildTemplate(const xps360_dtb::Iface& jf, uint64_t jhash,
                     const uint32_t* jucode, size_t jdwords,
                     dt::DirectTranslator& tr, StringBuffer& disasm,
                     bool inline_build = false,
                     const SpirvShader* real = nullptr) {
    struct {
      const xps360_dtb::Iface& f;
      uint64_t hash;
    } job = {jf, jhash};
    Class* c;
    {
      std::lock_guard<std::mutex> lock(mutex);
      c = classes[job.f.key].get();
    }
    const uint64_t t0 = xps360_dtd::NowNs();
    std::string why;
    std::vector<uint32_t> spirv;
    // [v2] the analysed shader itself when the caller has it (no clone).
    std::unique_ptr<VulkanShader> clone;
    std::unique_ptr<xps360_dtd::DtTranslation> own_tr;
    Shader::Translation* translation = nullptr;
    bool ok;
    if (real && real->is_ucode_analyzed()) {
      own_tr = std::make_unique<xps360_dtd::DtTranslation>(
          const_cast<SpirvShader&>(*real), job.f.modification);
      translation = own_tr.get();
      ok = true;
    } else {
      clone = std::make_unique<VulkanShader>(
          vd, job.f.pixel ? xenos::ShaderType::kPixel : xenos::ShaderType::kVertex,
          job.hash, jucode, jdwords, std::endian::native);
      clone->AnalyzeUcode(disasm);
      translation = clone->GetOrCreateTranslation(job.f.modification);
      ok = clone->is_ucode_analyzed() && translation;
    }
    if (ok && job.f.pixel) {
      xps360_dtb::PsFlags fl;
      xps360_dtd::FpDefault fp;
      if (own_tr) tr.QuietNext(&xps360_dtd::DtTranslation::Quiet);
      ok = xps360_dtb::DryRunPs(tr, job.f, *translation, fl, why);
      if (ok) spirv = xps360_dtb::SyntheticPsTemplate(job.f, fl);
      else why = "dry run: " + why;
    } else if (ok) {
      // [dt-c] Synthetic VS template (no NGG culling, xps360_dt_tmpl.h).
      // [dt-j] Domain shaders: the synthetic TES template.
      spirv = IsTes(job.f) ? xps360_dtb::SyntheticTesTemplate(job.f)
                           : xps360_dtb::SyntheticVsTemplate(job.f);
    } else {
      why = "invalid ucode";
    }
    if (ok) {
      VkResult r;
      VkShaderEXT s = Make(job.f.pixel, VK_SHADER_CODE_TYPE_SPIRV_EXT,
                           spirv.data(), spirv.size() * 4, job.f.textures,
                           job.f.samplers, &r, IsTes(job.f));
      std::vector<uint8_t> blob;
      size_t n = 0;
      ok = s && get_binary(dev, s, &n, nullptr) == VK_SUCCESS && n;
      if (ok) {
        blob.resize(n);
        ok = get_binary(dev, s, &n, blob.data()) == VK_SUCCESS;
      }
      if (s) destroy(dev, s, nullptr);
      if (!ok) {
        why = fmt::format("template object = {}", int(r));
      } else if (!xps360_dt::ParseTemplate(
                     blob.data(), blob.size(),
                     job.f.pixel ? 4 : IsTes(job.f) ? xps360_dtb::kStageTessEval : 0,
                     c->t)) {
        ok = false;
        why = "template unreadable: " + c->t.error;
      } else {
        ok = xps360_dtb::FillAbi(c->t, job.f, c->abi, why);
        // [dt-e] rollback switch: depth-only PS classes refused as in dt-d.
        if (ok && c->abi.ps.no_epilog && !cvars::ps5_direct_no_epilog) {
          ok = false;
          why = "PS template without epilog";
        }
      }
    }
    const uint64_t dt_ns = xps360_dtd::NowNs() - t0;
    a_template_ns.fetch_add(dt_ns, std::memory_order_relaxed);
    if (inline_build) {
      a_inline_templates.fetch_add(1, std::memory_order_relaxed);
      a_inline_template_ns.fetch_add(dt_ns, std::memory_order_relaxed);
      Max(a_inline_template_max_ns, dt_ns);
    }
    const char* kind = job.f.pixel ? "PS" : "VS";
    if (ok) {
      a_templates[job.f.pixel].fetch_add(1, std::memory_order_relaxed);
      if (template_lines.fetch_add(1, std::memory_order_relaxed) < 200) {
        XELOGI("XPS360 dt template: {} class {:016X} READY from {:016X} mod "
               "{:016X} in {:.1f} ms{}: {} user SGPRs, first free s{}, "
               "params {}, LDS {}, NGG culling {}, textures {} / samplers {}",
               kind, job.f.key, job.hash, job.f.modification, dt_ns / 1e6,
               inline_build ? " (inline, GPU thread)" : "",
               c->t.num_user_sgprs, c->abi.first_free_sgpr, c->t.param_exports,
               c->t.lds_size, c->t.ngg_culling, job.f.textures, job.f.samplers);
      }
      c->state.store(kReady, std::memory_order_release);
      return;
    }
    a_template_failed.fetch_add(1, std::memory_order_relaxed);
    // [dt-c] A shader whose own dry run failed (PS) never goes direct and
    // must not block its class: it is remembered, the class waits for the
    // next shader (up to 16 such shaders). Any other failure is the
    // template's own (the synthetic SPIR-V, the driver's form, FillAbi):
    // the class fails, with its reason in the log and the counters.
    const bool own = why.rfind("dry run", 0) == 0;
    bool failed;
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (own) c->bad[job.hash] = why;
      failed = !own || ++c->tries >= 16;
      if (failed) c->why = own ? "16 shaders: " + why : why;
    }
    Refuse(job.f.pixel, job.hash, "template: " + why);
    if (failed || template_lines.fetch_add(1, std::memory_order_relaxed) < 200) {
      XELOGI("XPS360 dt template: {} class {:016X} {} from {:016X} mod {:016X} "
             "in {:.1f} ms - {}",
             kind, job.f.key, failed ? "FAILED" : "skips its shader", job.hash,
             job.f.modification, dt_ns / 1e6, why);
    }
    c->state.store(failed ? kFailed : kNone, std::memory_order_release);
  }

  // --------------------------------------------------------------- verify
  // Vulkan objects of the self-check (dt thread).
  bool v_ready = false, v_failed = false, v_lost = false;
  PFN_vkCmdBindShadersEXT bind_shaders = nullptr;
  PFN_vkCmdBeginRendering begin_rendering = nullptr;
  PFN_vkCmdEndRendering end_rendering = nullptr;
  PFN_vkFreeDescriptorSets free_sets = nullptr;
  VkBuffer ubo = VK_NULL_HANDLE, shared = VK_NULL_HANDLE, rb = VK_NULL_HANDLE,
           staging = VK_NULL_HANDLE;
  VkDeviceMemory ubo_mem = VK_NULL_HANDLE, shared_mem = VK_NULL_HANDLE,
                 rb_mem = VK_NULL_HANDLE, staging_mem = VK_NULL_HANDLE;
  uint8_t* ubo_map = nullptr;
  VkImage img[2 * xps360_dtd::kRts] = {}, tex_img[3] = {};
  VkDeviceMemory img_mem[2 * xps360_dtd::kRts] = {}, tex_mem[3] = {};
  VkImageView view[2 * xps360_dtd::kRts] = {}, tex_view[3] = {};
  VkSampler sampler = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkDescriptorSet set0 = VK_NULL_HANDLE, set1 = VK_NULL_HANDLE;
  VkCommandPool cmd_pool = VK_NULL_HANDLE;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkShaderEXT probe_vs = VK_NULL_HANDLE, show_ps = VK_NULL_HANDLE;
  std::map<uint64_t, VkPipelineLayout> pipeline_layouts;

  // Fragment shader of the VS check: out_k = sum of the interpolators i with
  // i % 4 == k (locations 0..15, fixed interface).
  static std::vector<uint32_t> ShowSpirv() {
    xps360_dtb::SpvOut s;
    auto& T = s.types;
    auto& B = s.body;
    const uint32_t main = s.Id();
    s.Op(s.caps, 17, {1});
    s.Op(s.mem, 14, {0, 1});
    const uint32_t t_void = s.Id(), t_fn = s.Id(), t_f32 = s.Id(), t_v4 = s.Id();
    s.Op(T, 19, {t_void});
    s.Op(T, 33, {t_fn, t_void});
    s.Op(T, 22, {t_f32, 32});
    s.Op(T, 23, {t_v4, t_f32, 4});
    const uint32_t p_in = s.Id(), p_out = s.Id();
    s.Op(T, 32, {p_in, 1, t_v4});
    s.Op(T, 32, {p_out, 3, t_v4});
    uint32_t in[16], out[4];
    std::vector<uint32_t> ep = {4, main};
    for (uint32_t w : xps360_dtb::SpvOut::Str("main")) ep.push_back(w);
    for (uint32_t i = 0; i < 16; ++i) {
      in[i] = s.Id();
      s.Op(T, 59, {p_in, in[i], 1});
      s.Op(s.decor, 71, {in[i], 30, i});
      ep.push_back(in[i]);
    }
    for (uint32_t k = 0; k < 4; ++k) {
      out[k] = s.Id();
      s.Op(T, 59, {p_out, out[k], 3});
      s.Op(s.decor, 71, {out[k], 30, k});
      ep.push_back(out[k]);
    }
    s.OpV(s.entry, 15, ep);
    s.Op(s.modes, 16, {main, 7});
    s.Op(B, 54, {t_void, main, 0, t_fn});
    s.Op(B, 248, {s.Id()});
    uint32_t v[16];
    for (uint32_t i = 0; i < 16; ++i) {
      v[i] = s.Id();
      s.Op(B, 61, {t_v4, v[i], in[i]});
    }
    for (uint32_t k = 0; k < 4; ++k) {
      uint32_t acc = v[k];
      for (uint32_t i = k + 4; i < 16; i += 4) {
        uint32_t r = s.Id();
        s.Op(B, 129, {t_v4, r, acc, v[i]});
        acc = r;
      }
      s.Op(B, 62, {out[k], acc});
    }
    s.Op(B, 253, {});
    s.Op(B, 56, {});
    return s.Finish();
  }

  bool VerifySetup() {
    using namespace ui::vulkan;
    const VulkanDevice::Functions& dfn = vd->functions();
    const auto gpa = vd->vulkan_instance()->functions().vkGetDeviceProcAddr;
    bind_shaders = reinterpret_cast<PFN_vkCmdBindShadersEXT>(
        gpa(dev, "vkCmdBindShadersEXT"));
    begin_rendering = reinterpret_cast<PFN_vkCmdBeginRendering>(
        gpa(dev, "vkCmdBeginRendering"));
    if (!begin_rendering)
      begin_rendering = reinterpret_cast<PFN_vkCmdBeginRendering>(
          gpa(dev, "vkCmdBeginRenderingKHR"));
    end_rendering = reinterpret_cast<PFN_vkCmdEndRendering>(
        gpa(dev, "vkCmdEndRendering"));
    if (!end_rendering)
      end_rendering = reinterpret_cast<PFN_vkCmdEndRendering>(
          gpa(dev, "vkCmdEndRenderingKHR"));
    free_sets = reinterpret_cast<PFN_vkFreeDescriptorSets>(
        gpa(dev, "vkFreeDescriptorSets"));
    if (!bind_shaders || !begin_rendering || !end_rendering || !free_sets ||
        !g_xps360_uber_fn.vkCmdSetViewportWithCount) {
      XELOGW("XPS360 dt verify: off - missing dynamic-state functions");
      return false;
    }
    if (!util::CreateDedicatedAllocationBuffer(
            vd, xps360_dtd::kUboSlot * 6, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            util::MemoryPurpose::kUpload, ubo, ubo_mem) ||
        dfn.vkMapMemory(dev, ubo_mem, 0, VK_WHOLE_SIZE, 0,
                        reinterpret_cast<void**>(&ubo_map)) != VK_SUCCESS) {
      return false;
    }
    if (!util::CreateDedicatedAllocationBuffer(
            vd, xps360_dtd::kSharedBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            util::MemoryPurpose::kUpload, shared, shared_mem)) {
      return false;
    }
    {
      // Shared memory stand-in: small floats (vertex data) with a few
      // integer / special words.
      uint32_t* m = nullptr;
      if (dfn.vkMapMemory(dev, shared_mem, 0, VK_WHOLE_SIZE, 0,
                          reinterpret_cast<void**>(&m)) != VK_SUCCESS) {
        return false;
      }
      for (uint32_t i = 0; i < xps360_dtd::kSharedBytes / 4; ++i) {
        const int k = int((i * 2654435761u) >> 22) % 33 - 16;
        float f = float(k) * 0.0625f;
        uint32_t w;
        std::memcpy(&w, &f, 4);
        if (i % 97 == 5) w = i * 0x01010101u;  // packed-format words
        m[i] = w;
      }
      VkMappedMemoryRange mr = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
      mr.memory = shared_mem;
      mr.size = VK_WHOLE_SIZE;
      dfn.vkFlushMappedMemoryRanges(dev, 1, &mr);
      dfn.vkUnmapMemory(dev, shared_mem);
    }
    for (uint32_t i = 0; i < 2 * xps360_dtd::kRts; ++i) {
      VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
      ic.imageType = VK_IMAGE_TYPE_2D;
      ic.format = VK_FORMAT_R32G32B32A32_SFLOAT;
      ic.extent = {xps360_dtd::kW, xps360_dtd::kH, 1};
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
    // Textures: 4x4 RGBA8 2D array (1 layer), 3D (4 deep), cube.
    const VkImageViewType vtypes[3] = {VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                                       VK_IMAGE_VIEW_TYPE_3D,
                                       VK_IMAGE_VIEW_TYPE_CUBE};
    const uint32_t layers[3] = {1, 1, 6}, depth[3] = {1, 4, 1};
    for (uint32_t i = 0; i < 3; ++i) {
      VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
      ic.flags = i == 2 ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
      ic.imageType = i == 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
      ic.format = VK_FORMAT_R8G8B8A8_UNORM;
      ic.extent = {4, 4, depth[i]};
      ic.mipLevels = 1;
      ic.arrayLayers = layers[i];
      ic.samples = VK_SAMPLE_COUNT_1_BIT;
      ic.tiling = VK_IMAGE_TILING_OPTIMAL;
      ic.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      if (!util::CreateDedicatedAllocationImage(
              vd, ic, util::MemoryPurpose::kDeviceLocal, tex_img[i], tex_mem[i])) {
        return false;
      }
      VkImageViewCreateInfo vci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
      vci.image = tex_img[i];
      vci.viewType = vtypes[i];
      vci.format = ic.format;
      vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers[i]};
      if (dfn.vkCreateImageView(dev, &vci, nullptr, &tex_view[i]) != VK_SUCCESS) {
        return false;
      }
    }
    VkSamplerCreateInfo sci = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = sci.addressModeV = sci.addressModeW =
        VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.maxLod = 0.25f;
    if (dfn.vkCreateSampler(dev, &sci, nullptr, &sampler) != VK_SUCCESS) {
      return false;
    }
    if (!util::CreateDedicatedAllocationBuffer(
            vd, VkDeviceSize(xps360_dtd::kW) * xps360_dtd::kH * 16 * 2 *
                    xps360_dtd::kRts,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT, util::MemoryPurpose::kReadback,
            rb, rb_mem)) {
      return false;
    }
    if (!util::CreateDedicatedAllocationBuffer(
            vd, 4096, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            util::MemoryPurpose::kUpload, staging, staging_mem)) {
      return false;
    }
    VkDescriptorPoolSize ps[4] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 8},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 64},
        {VK_DESCRIPTOR_TYPE_SAMPLER, 64}};
    VkDescriptorPoolCreateInfo pci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pci.maxSets = 8;
    pci.poolSizeCount = 4;
    pci.pPoolSizes = ps;
    if (dfn.vkCreateDescriptorPool(dev, &pci, nullptr, &pool) != VK_SUCCESS) {
      return false;
    }
    VkDescriptorSetLayout l[4];
    if (!Layouts(true, 0, 0, l)) return false;
    VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &l[SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram];
    if (dfn.vkAllocateDescriptorSets(dev, &ai, &set0) != VK_SUCCESS) return false;
    ai.pSetLayouts = &l[SpirvShaderTranslator::kDescriptorSetConstants];
    if (dfn.vkAllocateDescriptorSets(dev, &ai, &set1) != VK_SUCCESS) return false;
    std::vector<VkDescriptorBufferInfo> sbi(shared_binding_count,
                                            {shared, 0, VK_WHOLE_SIZE});
    VkWriteDescriptorSet w0 = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w0.dstSet = set0;
    w0.dstBinding = 0;
    w0.descriptorCount = shared_binding_count;
    w0.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w0.pBufferInfo = sbi.data();
    dfn.vkUpdateDescriptorSets(dev, 1, &w0, 0, nullptr);
    VkDescriptorBufferInfo bi[6];
    VkWriteDescriptorSet wr[6];
    for (uint32_t i = 0; i < 6; ++i) {
      bi[i] = {ubo, VkDeviceSize(xps360_dtd::kUboSlot) * i,
               VkDeviceSize(xps360_dtd::kUboSlot)};
      wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      wr[i].dstSet = set1;
      wr[i].dstBinding = i;
      wr[i].descriptorCount = 1;
      wr[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
      wr[i].pBufferInfo = &bi[i];
    }
    dfn.vkUpdateDescriptorSets(dev, 6, wr, 0, nullptr);
    VkCommandPoolCreateInfo cpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = vd->queue_family_graphics_compute();
    if (dfn.vkCreateCommandPool(dev, &cpi, nullptr, &cmd_pool) != VK_SUCCESS) {
      return false;
    }
    VkCommandBufferAllocateInfo cai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = cmd_pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    if (dfn.vkAllocateCommandBuffers(dev, &cai, &cmd) != VK_SUCCESS) return false;
    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (dfn.vkCreateFence(dev, &fci, nullptr, &fence) != VK_SUCCESS) return false;
    const std::vector<uint32_t> vs = xps360_dt::ProbeVertexSpirv();
    const std::vector<uint32_t> show = ShowSpirv();
    probe_vs = Make(false, VK_SHADER_CODE_TYPE_SPIRV_EXT, vs.data(), vs.size() * 4, 0, 0);
    show_ps = Make(true, VK_SHADER_CODE_TYPE_SPIRV_EXT, show.data(), show.size() * 4, 0, 0);
    if (!probe_vs || !show_ps) return false;
    // Texture contents: one upload.
    uint8_t* sm = nullptr;
    if (dfn.vkMapMemory(dev, staging_mem, 0, VK_WHOLE_SIZE, 0,
                        reinterpret_cast<void**>(&sm)) != VK_SUCCESS) {
      return false;
    }
    for (uint32_t i = 0; i < 4096; ++i) sm[i] = uint8_t((i * 37 + (i >> 4) * 11) & 0xFF);
    VkMappedMemoryRange mr = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    mr.memory = staging_mem;
    mr.size = VK_WHOLE_SIZE;
    dfn.vkFlushMappedMemoryRanges(dev, 1, &mr);
    dfn.vkUnmapMemory(dev, staging_mem);
    dfn.vkResetCommandPool(dev, cmd_pool, 0);
    VkCommandBufferBeginInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    dfn.vkBeginCommandBuffer(cmd, &cbi);
    for (uint32_t i = 0; i < 3; ++i) {
      VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
      b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.image = tex_img[i];
      b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers[i]};
      b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      dfn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                               nullptr, 1, &b);
      VkBufferImageCopy cp = {};
      cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers[i]};
      cp.imageExtent = {4, 4, depth[i]};
      dfn.vkCmdCopyBufferToImage(cmd, staging, tex_img[i],
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
      b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      dfn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, 0, 0, nullptr,
                               0, nullptr, 1, &b);
    }
    dfn.vkEndCommandBuffer(cmd);
    return Submit();
  }

  bool Submit() {
    const ui::vulkan::VulkanDevice::Functions& dfn = vd->functions();
    dfn.vkResetFences(dev, 1, &fence);
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VkResult r;
    {
      ui::vulkan::VulkanDevice::Queue::Acquisition qa =
          vd->AcquireQueue(vd->queue_family_graphics_compute(), 0);
      r = dfn.vkQueueSubmit(qa.queue(), 1, &si, fence);
    }
    if (r != VK_SUCCESS) return false;
    r = dfn.vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ull);
    if (r != VK_SUCCESS) {
      XELOGW("XPS360 dt verify: a check draw did not finish in 5 s ({}) - the "
             "self-check stops",
             int(r));
      v_lost = true;
      return false;
    }
    return true;
  }

  VkPipelineLayout PipelineLayout(bool pixel, uint32_t t, uint32_t s) {
    const uint64_t k = (uint64_t(pixel) << 40) | (uint64_t(t) << 20) | s;
    auto it = pipeline_layouts.find(k);
    if (it != pipeline_layouts.end()) return it->second;
    VkDescriptorSetLayout l[4];
    VkPipelineLayout pl = VK_NULL_HANDLE;
    if (Layouts(pixel, t, s, l)) {
      VkPipelineLayoutCreateInfo lci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
      lci.setLayoutCount = 4;
      lci.pSetLayouts = l;
      if (vd->functions().vkCreatePipelineLayout(dev, &lci, nullptr, &pl) !=
          VK_SUCCESS) {
        pl = VK_NULL_HANDLE;
      }
    }
    pipeline_layouts[k] = pl;
    return pl;
  }

  // The check's constants: system (alpha test always, exponent biases, NDC
  // identity), float (VS: small values; PS: with specials, as dt-a), bool /
  // loop (alternating bools, 3-trip loops), fetch (vertex constants into the
  // shared-memory stand-in, 4x4 RGBA8 texture constants by binding kind).
  void FillConstants(const VulkanShader& clone, bool pixel) {
    using ST = SpirvShaderTranslator;
    uint8_t* p = ubo_map;
    std::memset(p, 0, xps360_dtd::kUboSlot * 6);
    auto* sys = reinterpret_cast<ST::SystemConstants*>(p + xps360_dtd::kUboSlot * ST::kConstantBufferSystem);
    sys->flags = 7u << ST::kSysFlag_AlphaPassIfLess_Shift;
    for (uint32_t i = 0; i < 3; ++i) sys->ndc_scale[i] = 1.0f;
    sys->color_exp_bias[0] = 1.0f;
    sys->color_exp_bias[1] = 2.0f;
    sys->color_exp_bias[2] = 0.5f;
    sys->color_exp_bias[3] = 1.0f;
    float* fc = reinterpret_cast<float*>(
        p + xps360_dtd::kUboSlot *
                (pixel ? ST::kConstantBufferFloatPixel : ST::kConstantBufferFloatVertex));
    for (uint32_t i = 0; i < 256 * 4; ++i) {
      const int k = int((i * 2654435761u) >> 20) % 41 - 20;
      fc[i] = pixel ? float(k) * 0.173f + float(i % 7) * 0.031f
                    : float(k) * 0.03125f + (i % 4 == 3 ? 1.0f : 0.0f);
    }
    if (pixel) {
      const uint32_t special[] = {0x00000000u, 0x80000000u, 0x00000400u,
                                  0x7F800000u, 0xFF800000u, 0x7FC00000u,
                                  0x7E967699u, 0x0D000000u, 0x3F800000u,
                                  0xBF800000u};
      for (uint32_t i = 0; i < sizeof(special) / 4; ++i)
        std::memcpy(&fc[(i * 37 % 64) * 4 + (i % 4)], &special[i], 4);
    }
    uint32_t* bl = reinterpret_cast<uint32_t*>(p + xps360_dtd::kUboSlot * ST::kConstantBufferBoolLoop);
    for (uint32_t i = 0; i < 8; ++i) bl[i] = 0x5A5A5A5Au ^ (i * 0x11111111u);
    for (uint32_t i = 0; i < 32; ++i) bl[8 + i] = 0x00010003u;
    uint32_t* fw = reinterpret_cast<uint32_t*>(p + xps360_dtd::kUboSlot * ST::kConstantBufferFetch);
    for (const auto& vb : clone.vertex_bindings()) {
      const uint32_t i = vb.fetch_constant;
      if (i >= 96) continue;
      fw[i * 2] = 3u | ((0x1000u >> 2) << 2);  // vertex, byte 0x1000
      fw[i * 2 + 1] = (0x20000u << 2);          // endian 0, 128K dwords
    }
    for (const auto& tb : clone.GetTextureBindingsAfterTranslation()) {
      uint32_t* t = fw + tb.fetch_constant * 6;
      uint32_t dim = 1, d2 = 3u | (3u << 13);
      if (tb.dimension == xenos::FetchOpDimension::k3DOrStacked) {
        dim = 2;
        d2 = 3u | (3u << 11) | (3u << 22);
      } else if (tb.dimension == xenos::FetchOpDimension::kCube) {
        dim = 3;
        d2 |= 5u << 26;
      }
      t[0] = 2;                         // texture, unsigned, wrap
      t[1] = 6;                         // k_8_8_8_8
      t[2] = d2;
      t[3] = (0x688u << 1) | (1u << 19) | (1u << 21);  // xyzw, linear
      t[4] = 0;
      t[5] = dim << 9;
    }
    VkMappedMemoryRange mr = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    mr.memory = ubo_mem;
    mr.size = VK_WHOLE_SIZE;
    vd->functions().vkFlushMappedMemoryRanges(dev, 1, &mr);
  }

  void Record(VkShaderEXT vs, VkShaderEXT ps, uint32_t rt_base, uint32_t rts,
              uint32_t vertices, VkPipelineLayout pl, VkDescriptorSet tex_set,
              bool pixel) {
    const ui::vulkan::VulkanDevice::Functions& dfn = vd->functions();
    const Xps360UberFunctions& f = g_xps360_uber_fn;
    VkImageMemoryBarrier b[xps360_dtd::kRts];
    for (uint32_t i = 0; i < rts; ++i) {
      b[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
      b[i].srcQueueFamilyIndex = b[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b[i].image = img[rt_base + i];
      b[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      b[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      b[i].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      b[i].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    }
    dfn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0,
                             nullptr, 0, nullptr, rts, b);
    VkRenderingAttachmentInfo att[xps360_dtd::kRts];
    for (uint32_t i = 0; i < rts; ++i) {
      att[i] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
      att[i].imageView = view[rt_base + i];
      att[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      att[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      att[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      for (uint32_t c = 0; c < 4; ++c)
        att[i].clearValue.color.uint32[c] = xps360_dtd::kCanary;
    }
    VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {xps360_dtd::kW, xps360_dtd::kH}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = rts;
    ri.pColorAttachments = att;
    begin_rendering(cmd, &ri);
    VkViewport vp = {0.f, 0.f, float(xps360_dtd::kW), float(xps360_dtd::kH), 0.f, 1.f};
    VkRect2D sc = {{0, 0}, {xps360_dtd::kW, xps360_dtd::kH}};
    f.vkCmdSetViewportWithCount(cmd, 1, &vp);
    f.vkCmdSetScissorWithCount(cmd, 1, &sc);
    f.vkCmdSetRasterizerDiscardEnable(cmd, VK_FALSE);
    f.vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
    f.vkCmdSetFrontFace(cmd, VK_FRONT_FACE_COUNTER_CLOCKWISE);
    f.vkCmdSetDepthTestEnable(cmd, VK_FALSE);
    f.vkCmdSetDepthWriteEnable(cmd, VK_FALSE);
    f.vkCmdSetDepthCompareOp(cmd, VK_COMPARE_OP_ALWAYS);
    f.vkCmdSetDepthBoundsTestEnable(cmd, VK_FALSE);
    f.vkCmdSetDepthBiasEnable(cmd, VK_FALSE);
    f.vkCmdSetStencilTestEnable(cmd, VK_FALSE);
    f.vkCmdSetPolygonModeEXT(cmd, VK_POLYGON_MODE_FILL);
    f.vkCmdSetRasterizationSamplesEXT(cmd, VK_SAMPLE_COUNT_1_BIT);
    VkSampleMask smask = ~0u;
    f.vkCmdSetSampleMaskEXT(cmd, VK_SAMPLE_COUNT_1_BIT, &smask);
    f.vkCmdSetAlphaToCoverageEnableEXT(cmd, VK_FALSE);
    if (f.alpha_to_one_feature) f.vkCmdSetAlphaToOneEnableEXT(cmd, VK_FALSE);
    if (f.logic_op_feature) f.vkCmdSetLogicOpEnableEXT(cmd, VK_FALSE);
    if (f.depth_clamp_feature) f.vkCmdSetDepthClampEnableEXT(cmd, VK_FALSE);
    if (f.sample_locations_ext) f.vkCmdSetSampleLocationsEnableEXT(cmd, VK_FALSE);
    f.vkCmdSetLineWidth(cmd, 1.0f);
    VkBool32 blend[xps360_dtd::kRts] = {};
    VkColorComponentFlags wm[xps360_dtd::kRts];
    VkColorBlendEquationEXT eq[xps360_dtd::kRts];
    for (uint32_t i = 0; i < rts; ++i) {
      wm[i] = 0xF;
      eq[i] = {VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
               VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD};
    }
    f.vkCmdSetColorBlendEnableEXT(cmd, 0, rts, blend);
    f.vkCmdSetColorBlendEquationEXT(cmd, 0, rts, eq);
    f.vkCmdSetColorWriteMaskEXT(cmd, 0, rts, wm);
    f.vkCmdSetPrimitiveTopology(cmd, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    f.vkCmdSetPrimitiveRestartEnable(cmd, VK_FALSE);
    f.vkCmdSetVertexInputEXT(cmd, 0, nullptr, 0, nullptr);
    VkShaderStageFlagBits stages[5] = {
        VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
        VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, VK_SHADER_STAGE_GEOMETRY_BIT,
        VK_SHADER_STAGE_FRAGMENT_BIT};
    VkShaderEXT bound[5] = {vs, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, ps};
    bind_shaders(cmd, 5, stages, bound);
    const uint32_t dyn[6] = {};
    VkDescriptorSet sets[2] = {set0, set1};
    dfn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 2,
                                sets, 6, dyn);
    if (tex_set) {
      dfn.vkCmdBindDescriptorSets(
          cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl,
          pixel ? SpirvShaderTranslator::kDescriptorSetTexturesPixel
                : SpirvShaderTranslator::kDescriptorSetTexturesVertex,
          1, &tex_set, 0, nullptr);
    }
    dfn.vkCmdDraw(cmd, vertices, 1, 0, 0);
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
      cp.bufferOffset = VkDeviceSize(rt_base + i) * xps360_dtd::kW * xps360_dtd::kH * 16;
      cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      cp.imageExtent = {xps360_dtd::kW, xps360_dtd::kH, 1};
      dfn.vkCmdCopyImageToBuffer(cmd, img[rt_base + i],
                                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &cp);
    }
  }

  // [dt-d] True: the stage passed and is shown direct from now on. Runs on
  // the dt thread (a job) or, with ps5_direct_inline_verify, on the GPU
  // thread right before the stage's first use (then nothing else uses the
  // self-check's Vulkan objects: no verify job is ever queued).
  struct UcodeView {
    const uint32_t* p;
    size_t n;
    const uint32_t* data() const { return p; }
    size_t size() const { return n; }
  };
  bool Verify(Xps360SsStage* stage, const xps360_dtb::Iface& f, uint64_t hash,
              const uint32_t* ucode, size_t dwords, SpirvShaderTranslator& edge,
              dt::DirectTranslator& tr, StringBuffer& disasm) {
    struct {
      uint64_t hash;
      UcodeView ucode;
    } job = {hash, {ucode, dwords}};
    const ui::vulkan::VulkanDevice::Functions& dfn = vd->functions();
    auto fail = [&](const std::string& why, bool count_failed) {
      if (count_failed) a_v_failed.fetch_add(1, std::memory_order_relaxed);
      Refuse(f.pixel, job.hash, "verify: " + why);
      SetWhy(stage, "verify: " + why);
      stage->direct.store(kDirectRefused, std::memory_order_release);
    };
    if (v_lost || v_failed) {
      fail("self-check stopped", false);
      return false;
    }
    if (!v_ready) {
      v_ready = VerifySetup();
      if (!v_ready) {
        v_failed = true;
        XELOGW("XPS360 dt verify: setup failed - every stage stays on today's path");
        fail("self-check setup failed", false);
        return false;
      }
    }
    Class* c;
    {
      std::lock_guard<std::mutex> lock(mutex);
      c = classes[f.key].get();
    }
    // Today's object: Edge's SPIR-V of the same stage.
    VulkanShader clone(vd, f.pixel ? xenos::ShaderType::kPixel
                                   : xenos::ShaderType::kVertex,
                       job.hash, job.ucode.data(), job.ucode.size(),
                       std::endian::native);
    clone.AnalyzeUcode(disasm);
    auto* translation = clone.GetOrCreateTranslation(f.modification);
    if (!translation || !edge.TranslateAnalyzedShader(*translation)) {
      fail("SPIR-V translation failed", true);
      return false;
    }
    const std::vector<uint8_t> spirv = translation->translated_binary();
    const uint64_t t0 = xps360_dtd::NowNs();
    VkShaderEXT today = Make(f.pixel, VK_SHADER_CODE_TYPE_SPIRV_EXT,
                             spirv.data(), spirv.size(), f.textures, f.samplers);
    const uint64_t t1 = xps360_dtd::NowNs();
    if (!today) {
      fail("today's object failed", true);
      return false;
    }
    VkShaderEXT direct;
    std::string why;
    uint64_t tr_ns = 0, cr_ns = 0;
    if (!Build(tr, disasm, *c, f, job.hash, job.ucode.data(), job.ucode.size(),
               &clone, direct, why, &tr_ns, &cr_ns)) {
      destroy(dev, today, nullptr);
      fail(why, false);
      return false;
    }
    // Texture set of the stage.
    VkDescriptorSet tex_set = VK_NULL_HANDLE;
    VkPipelineLayout pl = PipelineLayout(f.pixel, f.textures, f.samplers);
    bool ok = pl != VK_NULL_HANDLE;
    if (ok && (f.textures || f.samplers)) {
      VkDescriptorSetLayout l[4];
      ok = Layouts(f.pixel, f.textures, f.samplers, l);
      VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
      ai.descriptorPool = pool;
      ai.descriptorSetCount = 1;
      ai.pSetLayouts = &l[f.pixel ? SpirvShaderTranslator::kDescriptorSetTexturesPixel
                                  : SpirvShaderTranslator::kDescriptorSetTexturesVertex];
      ok = ok && dfn.vkAllocateDescriptorSets(dev, &ai, &tex_set) == VK_SUCCESS;
      if (ok) {
        const auto& tb = clone.GetTextureBindingsAfterTranslation();
        std::vector<VkDescriptorImageInfo> ii(f.textures + f.samplers);
        std::vector<VkWriteDescriptorSet> w(f.textures + f.samplers);
        for (uint32_t i = 0; i < f.textures + f.samplers; ++i) {
          const bool is_img = i < f.textures;
          uint32_t kind = 0;
          if (is_img && i < tb.size()) {
            kind = tb[i].dimension == xenos::FetchOpDimension::k3DOrStacked ? 1
                   : tb[i].dimension == xenos::FetchOpDimension::kCube      ? 2
                                                                            : 0;
          }
          ii[i] = {is_img ? VK_NULL_HANDLE : sampler,
                   is_img ? tex_view[kind] : VK_NULL_HANDLE,
                   is_img ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                          : VK_IMAGE_LAYOUT_UNDEFINED};
          w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
          w[i].dstSet = tex_set;
          w[i].dstBinding = i;
          w[i].descriptorCount = 1;
          w[i].descriptorType = is_img ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                                       : VK_DESCRIPTOR_TYPE_SAMPLER;
          w[i].pImageInfo = &ii[i];
        }
        dfn.vkUpdateDescriptorSets(dev, uint32_t(w.size()), w.data(), 0, nullptr);
      }
    }
    std::vector<uint32_t> words;
    uint32_t rts = 4, mask = 0xF;
    if (ok) {
      FillConstants(clone, f.pixel);
      if (f.pixel) {
        const uint32_t used = SpirvShaderTranslator::Modification(f.modification)
                                  .pixel.color_targets_used &
                              clone.writes_color_targets() & 0xF;
        mask = used;
        rts = used ? 32 - __builtin_clz(used) : 0;
      }
      dfn.vkResetCommandPool(dev, cmd_pool, 0);
      VkCommandBufferBeginInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
      cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
      dfn.vkBeginCommandBuffer(cmd, &cbi);
      const uint32_t vertices = f.pixel ? 3 : 96;
      Record(f.pixel ? probe_vs : today, f.pixel ? today : show_ps, 0, rts,
             vertices, pl, tex_set, f.pixel);
      Record(f.pixel ? probe_vs : direct, f.pixel ? direct : show_ps,
             xps360_dtd::kRts, rts, vertices, pl, tex_set, f.pixel);
      VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
      dfn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr,
                               0, nullptr);
      dfn.vkEndCommandBuffer(cmd);
      ok = rts && Submit();
      if (ok) {
        void* m = nullptr;
        dfn.vkMapMemory(dev, rb_mem, 0, VK_WHOLE_SIZE, 0, &m);
        VkMappedMemoryRange mr = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        mr.memory = rb_mem;
        mr.size = VK_WHOLE_SIZE;
        dfn.vkInvalidateMappedMemoryRanges(dev, 1, &mr);
        const size_t n = size_t(2) * xps360_dtd::kRts * xps360_dtd::kW * xps360_dtd::kH * 4;
        words.assign(static_cast<const uint32_t*>(m), static_cast<const uint32_t*>(m) + n);
        dfn.vkUnmapMemory(dev, rb_mem);
      }
    }
    if (tex_set) free_sets(dev, pool, 1, &tex_set);
    destroy(dev, today, nullptr);
    if (!ok) {
      destroy(dev, direct, nullptr);
      fail(v_lost ? "check draw did not finish" : rts ? "check draw failed"
                                                      : "no colour target to compare",
           rts != 0);
      return false;
    }
    // Word compare (today = first half, direct = second half).
    const size_t per_rt = size_t(xps360_dtd::kW) * xps360_dtd::kH * 4;
    const size_t half = per_rt * xps360_dtd::kRts;
    uint64_t values = 0, differ = 0, nan_only = 0, covered = 0;
    double max_error = 0.0;
    size_t first = SIZE_MAX;
    for (uint32_t rt = 0; rt < xps360_dtd::kRts; ++rt) {
      if (!(mask >> rt & 1)) continue;
      for (size_t i = 0; i < per_rt; ++i) {
        const size_t k = rt * per_rt + i;
        const uint32_t a = words[k], b = words[half + k];
        ++values;
        if (a != xps360_dtd::kCanary) ++covered;
        if (a == b) continue;
        ++differ;
        float fa, fb;
        std::memcpy(&fa, &a, 4);
        std::memcpy(&fb, &b, 4);
        if (std::isnan(fa) && std::isnan(fb)) {
          ++nan_only;
          continue;
        }
        max_error = std::max(max_error, std::isfinite(fa) && std::isfinite(fb)
                                            ? std::fabs(double(fa) - double(fb))
                                            : INFINITY);
        if (first == SIZE_MAX) first = k;
      }
    }
    const bool equal = differ == nan_only;
    std::string result;
    if (!equal) {
      a_v_mismatch.fetch_add(1, std::memory_order_relaxed);
      const size_t px = (first % per_rt) / 4;
      result = fmt::format(
          "MISMATCH: {} of {} words differ ({} NaN-only), {} pixels, max error "
          "{}, first RT{} ({},{}) today {:08X} direct {:08X} -> never direct "
          "this run",
          differ, values, nan_only, (differ - nan_only + 3) / 4, max_error,
          first / per_rt, px % xps360_dtd::kW, px / xps360_dtd::kW, words[first],
          words[half + first]);
      std::lock_guard<std::mutex> lock(mutex);
      never.insert(xps360_dtd::StageKey(job.hash, f.modification, f.pixel));
    } else if (!covered) {
      a_v_empty.fetch_add(1, std::memory_order_relaxed);
      result = "EQUAL but nothing drawn (not shown)";
    } else {
      (nan_only ? a_v_nan : a_v_equal).fetch_add(1, std::memory_order_relaxed);
      result = nan_only ? fmt::format("EQUAL except NaN bits ({} of {} words)",
                                      nan_only, values)
                        : fmt::format("EQUAL ({} words, {} covered)", values, covered);
    }
    const bool pass = equal && covered;
    if (!pass || verify_lines.fetch_add(1, std::memory_order_relaxed) < 300) {
      XELOGI("XPS360 dt verify: {} {:016X} mod {:016X}: translate {:.1f} us, "
             "direct create {:.0f} us, today's object {:.1f} ms: {}",
             f.pixel ? "PS" : "VS", job.hash, f.modification, tr_ns / 1e3,
             cr_ns / 1e3, (t1 - t0) / 1e6, result);
    }
    if (pass && show && !ss_on) {
      // Shown from now on (direct-only store: nothing else writes the stage).
      stage->origin = Xps360SsStage::kDirect;
      stage->shader.store(direct, std::memory_order_release);
      stage->state.store(Xps360SsStage::kReady, std::memory_order_release);
      a_v_shown.fetch_add(1, std::memory_order_relaxed);
      a_served[f.pixel].fetch_add(1, std::memory_order_relaxed);
      return true;
    }
    destroy(dev, direct, nullptr);
    if (!pass) {
      SetWhy(stage, equal ? "verify: nothing drawn"
                          : "never direct (verify MISMATCH)");
      stage->direct.store(kDirectRefused, std::memory_order_release);
    } else {
      SetWhy(stage, show ? "verified, not shown (ss on)"
                         : "verified (verify only)");
    }
    return false;
  }

  void VerifyTeardown() {
    if (!dev) return;
    const ui::vulkan::VulkanDevice::Functions& dfn = vd->functions();
    if (probe_vs) destroy(dev, probe_vs, nullptr);
    if (show_ps) destroy(dev, show_ps, nullptr);
    for (auto& pl : pipeline_layouts)
      if (pl.second) dfn.vkDestroyPipelineLayout(dev, pl.second, nullptr);
    if (fence) dfn.vkDestroyFence(dev, fence, nullptr);
    if (cmd_pool) dfn.vkDestroyCommandPool(dev, cmd_pool, nullptr);
    if (pool) dfn.vkDestroyDescriptorPool(dev, pool, nullptr);
    if (sampler) dfn.vkDestroySampler(dev, sampler, nullptr);
    for (uint32_t i = 0; i < 2 * xps360_dtd::kRts; ++i) {
      if (view[i]) dfn.vkDestroyImageView(dev, view[i], nullptr);
      if (img[i]) dfn.vkDestroyImage(dev, img[i], nullptr);
      if (img_mem[i]) dfn.vkFreeMemory(dev, img_mem[i], nullptr);
    }
    for (uint32_t i = 0; i < 3; ++i) {
      if (tex_view[i]) dfn.vkDestroyImageView(dev, tex_view[i], nullptr);
      if (tex_img[i]) dfn.vkDestroyImage(dev, tex_img[i], nullptr);
      if (tex_mem[i]) dfn.vkFreeMemory(dev, tex_mem[i], nullptr);
    }
    for (VkBuffer b : {ubo, shared, rb, staging})
      if (b) dfn.vkDestroyBuffer(dev, b, nullptr);
    for (VkDeviceMemory m : {ubo_mem, shared_mem, rb_mem, staging_mem})
      if (m) dfn.vkFreeMemory(dev, m, nullptr);
  }

  // ------------------------------------------------------------- [v2] async
  // One job on this thread (a worker, or the GPU thread helping in
  // Xps360SsAwait). The stage ends kReady (direct object) or kFailed
  // (refused for the run: Xps360SsAwait then waits for the draw's pipeline,
  // as 7s would have), or the job is parked on its class while another
  // thread builds that class's template.
  void RunAsync(AsyncJob& job, dt::DirectTranslator& tr, StringBuffer& disasm) {
    const uint64_t t0 = xps360_dtd::NowNs();
    {
      const uint64_t lat = t0 - job.queued_ns;
      a_async_latency_ns.fetch_add(lat, std::memory_order_relaxed);
      Max(a_async_latency_max_ns, lat);
    }
    const bool pixel = job.f.pixel;
    auto finish = [&] {
      const uint64_t ns = xps360_dtd::NowNs() - t0;
      a_async_jobs.fetch_add(1, std::memory_order_relaxed);
      a_async_ns.fetch_add(ns, std::memory_order_relaxed);
      Max(a_async_max_ns, ns);
    };
    auto fail = [&](const std::string& why) {
      Refuse(pixel, job.hash, why, true);
      SetWhy(job.stage, why);
      a_async_refused.fetch_add(1, std::memory_order_relaxed);
      job.stage->direct.store(kDirectRefused, std::memory_order_release);
      job.stage->state.store(Xps360SsStage::kFailed, std::memory_order_release);
      finish();
    };
    Class* c;
    bool build = false;
    std::string refuse_why;
    {
      std::lock_guard<std::mutex> lock(mutex);
      std::unique_ptr<Class>& slot = classes[job.f.key];
      if (!slot) {
        slot = std::make_unique<Class>();
        slot->pixel = pixel;
      }
      c = slot.get();
      const uint8_t cs = c->state.load(std::memory_order_acquire);
      auto b = c->bad.find(job.hash);
      if (cs == kFailed) {
        refuse_why = "class template failed: " + c->why;
      } else if (b != c->bad.end()) {
        refuse_why = "template: " + b->second;
      } else if (cs == kPending) {
        c->waiting.push_back(job);
        a_async_parked.fetch_add(1, std::memory_order_relaxed);
        return;
      } else if (cs == kNone) {
        c->state.store(kPending, std::memory_order_release);
        build = true;
      }
    }
    if (!refuse_why.empty()) {
      fail(refuse_why);
      return;
    }
    if (build) {
      BuildTemplate(job.f, job.hash, job.shader->ucode_data().data(),
                    job.shader->ucode_data().size(), tr, disasm, false, job.shader);
      std::vector<AsyncJob> wake;
      uint8_t cs;
      {
        std::lock_guard<std::mutex> lock(mutex);
        wake.swap(c->waiting);
        cs = c->state.load(std::memory_order_acquire);
        auto b = c->bad.find(job.hash);
        if (cs == kFailed) refuse_why = "class template failed: " + c->why;
        else if (cs != kReady)
          refuse_why = b != c->bad.end() ? "template: " + b->second
                                         : "template: shader's own dry run failed";
      }
      if (!wake.empty()) {
        {
          std::lock_guard<std::mutex> lock(amutex);
          for (auto it = wake.rbegin(); it != wake.rend(); ++it) aq.push_front(*it);
        }
        acond.notify_all();
      }
      if (!refuse_why.empty()) {
        fail(refuse_why);
        return;
      }
    }
    VkShaderEXT obj;
    std::string why;
    uint64_t tr_ns = 0, cr_ns = 0;
    if (!Build(tr, disasm, *c, job.f, job.hash, job.shader->ucode_data().data(),
               job.shader->ucode_data().size(), job.shader, obj, why, &tr_ns,
               &cr_ns)) {
      fail(why);
      return;
    }
    a_tr_ns[pixel].fetch_add(tr_ns, std::memory_order_relaxed);
    Max(a_tr_max_ns[pixel], tr_ns);
    a_create_ns.fetch_add(cr_ns, std::memory_order_relaxed);
    Max(a_create_max_ns, cr_ns);
    a_served[pixel].fetch_add(1, std::memory_order_relaxed);
    job.stage->origin = Xps360SsStage::kDirect;
    job.stage->shader.store(obj, std::memory_order_release);
    job.stage->state.store(Xps360SsStage::kReady, std::memory_order_release);
    finish();
  }

  // Takes the next job (the awaited stages' first, when given). amutex free.
  bool TakeAsync(AsyncJob& out, const Xps360SsStage* want_a,
                 const Xps360SsStage* want_b) {
    std::lock_guard<std::mutex> lock(amutex);
    if (aq.empty()) return false;
    if (want_a || want_b) {
      for (auto it = aq.begin(); it != aq.end(); ++it) {
        if (it->stage == want_a || it->stage == want_b) {
          out = *it;
          aq.erase(it);
          return true;
        }
      }
    }
    out = aq.front();
    aq.pop_front();
    return true;
  }

  void AsyncMain(uint32_t index, int priority) {
    xe::threading::set_name(fmt::format("XPS360 dt w{}", index));
    scePthreadSetprio(pthread_self(), priority);
    dt::DirectTranslator tr(dt::TemplateAbi(), opt);
    StringBuffer disasm;
    for (;;) {
      AsyncJob job;
      {
        std::unique_lock<std::mutex> lock(amutex);
        acond.wait(lock, [&] { return astop || !aq.empty(); });
        if (astop) return;
        job = aq.front();
        aq.pop_front();
      }
      xps360_cch::Scope xps360_cch_scope;
      RunAsync(job, tr, disasm);
    }
  }

  // ------------------------------------------------------------- thread
  void Main() {
    xe::threading::set_name("XPS360 dt");
    scePthreadSetprio(pthread_self(), 720);
    std::unique_ptr<SpirvShaderTranslator> edge = cache->CreateTranslator();
    edge->Xps360SetFixedInterfaceLocations(true);
    dt::DirectTranslator tr(dt::TemplateAbi(), opt);
    StringBuffer disasm;
    for (;;) {
      Job job;
      {
        std::unique_lock<std::mutex> lock(mutex);
        cond.wait(lock, [&] { return stop || !jobs.empty(); });
        if (stop) return;
        job = std::move(jobs.front());
        jobs.pop_front();
      }
      xps360_cch::Scope xps360_cch_scope;
      if (job.verify) {
        Verify(job.stage, job.f, job.hash, job.ucode.data(), job.ucode.size(),
               *edge, tr, disasm);
      } else {
        BuildTemplate(job.f, job.hash, job.ucode.data(), job.ucode.size(), tr,
                      disasm);
      }
    }
  }
};

void Xps360DtdNoteReplay(const void* pipeline_entry, bool pipeline_bound) {
  VulkanPipelineCache::Xps360DtdState* s =
      g_xps360_dtd.load(std::memory_order_acquire);
  if (!s) return;
  if (!pipeline_bound) {
    s->a_draws_direct.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  s->a_draws_swapped.fetch_add(1, std::memory_order_relaxed);
  std::lock_guard<std::mutex> lock(s->swap_mutex);
  auto it = s->first_direct_ns.find(pipeline_entry);
  if (it == s->first_direct_ns.end()) return;
  const double ms = double(xps360_dtd::NowNs() - it->second) / 1e6;
  ++s->swaps;
  s->saved_ms += ms;
  s->saved_max_ms = std::max(s->saved_max_ms, ms);
  s->first_direct_ns.erase(it);
}

// [v2] xps360_ss.h: Xps360SsAwait (GPU thread, end of a submission) runs one
// queued direct job itself instead of sleeping - the stages it waits for
// first. False: nothing queued (or ps5_direct_async off).
bool Xps360DtdHelp(const Xps360SsStage* want_a, const Xps360SsStage* want_b) {
  VulkanPipelineCache::Xps360DtdState* s =
      g_xps360_dtd.load(std::memory_order_acquire);
  if (!s || !s->async) return false;
  VulkanPipelineCache::Xps360DtdState::AsyncJob job;
  if (!s->TakeAsync(job, want_a, want_b)) return false;
  s->a_async_helped.fetch_add(1, std::memory_order_relaxed);
  xps360_cch::Scope xps360_cch_scope;
  s->RunAsync(job, *s->gpu_tr, s->gpu_disasm);
  return true;
}

void VulkanPipelineCache::Xps360DtdNoteDraw(const Pipeline* pipeline) {
  Xps360DtdState* s = xps360_dtd_;
  if (pipeline->pipeline.load(std::memory_order_acquire) != VK_NULL_HANDLE) {
    return;
  }
  std::lock_guard<std::mutex> lock(s->swap_mutex);
  if (s->first_direct_ns.size() < 65536) {
    s->first_direct_ns.emplace(pipeline, xps360_dtd::NowNs());
  }
}

// [dt-f] GPU thread (Xps360SsPrepare, draw taken by the stage objects): the
// draw's optimised pipeline is not urgent - once per pipeline it is moved to
// the creation queue's background list (unordered publish, taken only when
// nothing urgent is queued, by at most ps5_direct_bg_threads threads at
// ps5_direct_bg_priority, after ps5_direct_bg_quiet_ms without new direct
// stages; never with ps5_direct_no_optimise). A later draw that waits for it
// (7s / failed stage) prioritizes or expedites it as before.
void VulkanPipelineCache::Xps360DtfDemote(const Pipeline* pipeline) {
  Xps360DtdState* s = xps360_dtd_;
  if (!s || !s->bg) return;
  if (pipeline->pipeline.load(std::memory_order_acquire) != VK_NULL_HANDLE) {
    return;
  }
  if (s->bg_seen.size() >= (1u << 20) || !s->bg_seen.insert(pipeline).second) {
    return;
  }
  ++s->bg_offered;
  if (creation_queue_.Xps360BgDemote(
          [pipeline](const PipelineCreationArguments& request) {
            return &request.pipeline->second == pipeline;
          })) {
    ++s->bg_demoted;
  }
}

// [dt-g] GPU thread, IssueDraw after the stage-object decision: the request
// ConfigurePipeline held for this draw (ps5_direct_bg_hold_ms) is urgent
// unless Xps360DtfDemote just moved it to the background. Early returns
// before this point leave it to the hold's timeout.
void VulkanPipelineCache::Xps360DtgHoldDone() {
  const void* held = xps360_dtg_held_;
  if (!held) return;
  xps360_dtg_held_ = nullptr;
  creation_queue_.Xps360Release(
      [held](const PipelineCreationArguments& request) {
        return &request.pipeline->second == held;
      });
}

// GPU thread (Xps360SsPrepare): makes |stage| direct if it can (show), or
// queues what it waits for (template, self-check). True = ready now.
bool VulkanPipelineCache::Xps360DtdStage(Xps360SsStage* stage,
                                         VulkanShader& shader,
                                         uint64_t stage_modification) {
  Xps360DtdState& s = *xps360_dtd_;
  if (stage->state.load(std::memory_order_acquire) == Xps360SsStage::kReady) {
    return true;
  }
  if (stage->direct.load(std::memory_order_acquire) != Xps360DtdState::kDirectUntried) {
    return false;
  }
  // [dt-f] a new stage = a burst of new shaders is going on: background
  // optimised pipelines wait for ps5_direct_bg_quiet_ms without new stages.
  if (s.bg) creation_queue_.Xps360BgActivity();
  const bool pixel = shader.type() == xenos::ShaderType::kPixel;
  const uint64_t hash = shader.ucode_data_hash();
  auto refuse = [&](const std::string& why, bool for_run) {
    s.Refuse(pixel, hash, why, for_run);
    s.SetWhy(stage, why);
    if (for_run) {
      stage->direct.store(Xps360DtdState::kDirectRefused, std::memory_order_release);
    }
    return false;
  };
  if (!shader.is_ucode_analyzed()) return refuse("invalid ucode", true);
  // [dt-g] ps5_rects_in_vs: a rectangle-list VS (Edge's
  // kRectangleListAsTriangleStrip: the guest body run 3 times + the corner
  // construction) has no direct head yet - refused before any template work,
  // so ps5_direct_mixed gives it a SPIR-V stage object at once.
  // [dt-h] ps5_direct_rects: the direct rect head (6-run loop + Edge's corner
  // construction, TranslatorOptions::direct_rects) - the refusal stays when off.
  if (!pixel && !s.opt.direct_rects &&
      SpirvShaderTranslator::Modification(stage_modification)
              .vertex.host_vertex_shader_type ==
          Shader::HostVertexShaderType::kRectangleListAsTriangleStrip) {
    return refuse("rectangle list VS (no direct rect head: SPIR-V stage object)",
                  true);
  }
  // [dt-k] ps5_lines_in_vs: a wide-line VS (the guest body for both ends of
  // the segment + Edge's line GS in the VS) goes direct only with
  // ps5_direct_lines (TranslatorOptions::direct_lines, the line head);
  // refused before any template work otherwise, so ps5_direct_mixed gives it
  // a SPIR-V stage object at once.
  if (!pixel && !s.opt.direct_lines &&
      xps360_dtk::IsLineVs(SpirvShaderTranslator::Modification(stage_modification)
                               .vertex.host_vertex_shader_type)) {
    return refuse("wide-line VS (ps5_direct_lines off: SPIR-V stage object)",
                  true);
  }
  // [dt-j] Domain shaders only with ps5_direct_tess (TranslatorOptions::
  // direct_tess); the self-check has no tessellated draw (not verified).
  if (!pixel && Shader::IsHostVertexShaderTypeDomain(
                    SpirvShaderTranslator::Modification(stage_modification)
                        .vertex.host_vertex_shader_type)) {
    if (!s.opt.direct_tess) return refuse("domain shader (ps5_direct_tess off)", true);
    if (s.verify) return refuse("domain shader: not covered by the self-check", true);
  }
  if (!shader.bindings_ready()) return refuse("bindings not known yet", false);
  const xps360_dtb::Iface f = xps360_dtb::MakeIface(
      shader, stage_modification, shader.GetTextureBindingsAfterTranslation().size(),
      shader.GetSamplerBindingsAfterTranslation().size());
  if (s.tess_mode == 1 && Xps360DtdState::IsTes(f)) {
    // [dt-j2] ps5_direct_tess_mode 1: Edge's own SPIR-V domain shader (fixed
    // interface locations, as the ss stage objects) as a TES stage object -
    // the draw path and the fixed host VS / hull stages exactly as mode 0,
    // only the domain shader is the driver's.
    if (!s.tess_edge) {
      s.tess_edge = CreateTranslator();
      s.tess_edge->Xps360SetFixedInterfaceLocations(true);
    }
    VulkanShader clone(s.vd, xenos::ShaderType::kVertex, hash,
                       shader.ucode_data().data(), shader.ucode_data().size(),
                       std::endian::native);
    clone.AnalyzeUcode(s.gpu_disasm);
    auto* translation = clone.GetOrCreateTranslation(stage_modification);
    if (!translation || !s.tess_edge->TranslateAnalyzedShader(*translation)) {
      return refuse("domain shader (mode 1): SPIR-V translation failed", true);
    }
    const std::vector<uint8_t> spirv = translation->translated_binary();
    VkResult r;
    VkShaderEXT obj = s.Make(false, VK_SHADER_CODE_TYPE_SPIRV_EXT, spirv.data(),
                             spirv.size(), f.textures, f.samplers, &r, true);
    if (!obj) {
      return refuse(fmt::format("domain shader (mode 1): SPIR-V stage object = {}",
                                int(r)),
                    true);
    }
    ++s.a_tess_spirv;
    stage->origin = Xps360SsStage::kFromDraw;
    stage->shader.store(obj, std::memory_order_release);
    stage->state.store(Xps360SsStage::kReady, std::memory_order_release);
    return true;
  }
  // Quick refusals before any template work.
  // dt-c: memexport direct only with ps5_direct_memexport (W7); the export
  // stores go through one shared-memory V# (set 0 binding 0, whole buffer).
  if (shader.memexport_eM_written()) {
    if (!s.opt.direct_memexport) return refuse("memexport (W7)", true);
    if (s.shared_binding_count != 1) {
      return refuse("memexport: shared memory split over bindings", true);
    }
  }
  if (!pixel && f.vertex_fetch && s.shared_binding_count != 1) {
    return refuse("shared memory split over bindings", true);
  }
  if (s.async) {
    // [v2] ps5_direct_async: no translation / template work here. The stage
    // goes to the workers (kCompiling + "in flight"); Xps360SsPrepare takes
    // the draw (its ss bind is replayed at the end of the submission), and
    // Xps360SsAwait waits for the stage there - helping with the queue - or,
    // if a worker refuses it (kFailed), for the draw's pipeline.
    stage->direct.store(Xps360DtdState::kDirectInFlight, std::memory_order_release);
    stage->state.store(Xps360SsStage::kCompiling, std::memory_order_release);
    s.SetWhy(stage, "direct translation on a worker");
    Xps360DtdState::AsyncJob job;
    job.stage = stage;
    job.shader = &shader;
    job.f = f;
    job.hash = hash;
    job.queued_ns = xps360_dtd::NowNs();
    size_t depth;
    {
      std::lock_guard<std::mutex> lock(s.amutex);
      s.aq.push_back(job);
      depth = s.aq.size();
    }
    s.acond.notify_one();
    Xps360DtdState::Max(s.a_async_depth_max, depth);
    return false;
  }
  Xps360DtdState::Class* c;
  bool build_inline = false;
  auto queue_verify = [&] {
    // Mutex held.
    stage->direct.store(Xps360DtdState::kDirectVerifying, std::memory_order_release);
    s.SetWhy(stage, "verify pending (dt thread)");
    Xps360DtdState::Job job;
    job.verify = true;
    job.stage = stage;
    job.f = f;
    job.hash = hash;
    job.ucode = shader.ucode_data();
    s.jobs.push_back(std::move(job));
    s.cond.notify_one();
  };
  {
    std::lock_guard<std::mutex> lock(s.mutex);
    if (s.never.count(xps360_dtd::StageKey(hash, stage_modification, pixel))) {
      return refuse("never direct (self-check mismatch)", true);
    }
    std::unique_ptr<Xps360DtdState::Class>& slot = s.classes[f.key];
    if (!slot) {
      slot = std::make_unique<Xps360DtdState::Class>();
      slot->pixel = pixel;
    }
    c = slot.get();
    const uint8_t cs = c->state.load(std::memory_order_acquire);
    if (cs == Xps360DtdState::kFailed) {
      // [dt-c] with the class's reason (the counters show why).
      return refuse("class template failed: " + c->why, true);
    }
    if (cs != Xps360DtdState::kReady) {
      // [dt-c] This shader's own dry run already failed: never direct, and
      // not queued again (the class waits for another shader).
      auto b = c->bad.find(hash);
      if (b != c->bad.end()) return refuse("template: " + b->second, true);
      if (cs == Xps360DtdState::kNone) {
        c->state.store(Xps360DtdState::kPending, std::memory_order_release);
        if (s.inline_template) {
          // [dt-d] built right here, below (outside the lock).
          build_inline = true;
        } else {
          Xps360DtdState::Job job;
          job.f = f;
          job.hash = hash;
          job.ucode = shader.ucode_data();
          s.jobs.push_back(std::move(job));
          s.cond.notify_one();
        }
      }
      if (!build_inline) return refuse("template pending", false);
    } else if (s.verify && !s.inline_verify) {
      queue_verify();
      return false;
    }
  }
  if (build_inline) {
    // [dt-d] ps5_direct_inline_template: the class template at its first
    // need, on this thread (a few ms - the draw would otherwise wait for its
    // pipeline). Only this thread sets a class pending in this mode, so no
    // other thread builds it meanwhile.
    s.BuildTemplate(f, hash, shader.ucode_data().data(),
                    shader.ucode_data().size(), *s.gpu_tr, s.gpu_disasm, true,
                    &shader);  // [v2] no clone
    std::lock_guard<std::mutex> lock(s.mutex);
    const uint8_t cs = c->state.load(std::memory_order_acquire);
    if (cs != Xps360DtdState::kReady) {
      // BuildTemplate counted and logged the reason.
      std::string why = cs == Xps360DtdState::kFailed
                            ? "class template failed: " + c->why
                            : "template: shader's own dry run failed";
      auto b = c->bad.find(hash);
      if (cs != Xps360DtdState::kFailed && b != c->bad.end()) {
        why = "template: " + b->second;
      }
      s.SetWhy(stage, why);
      stage->direct.store(Xps360DtdState::kDirectRefused, std::memory_order_release);
      return false;
    }
    if (s.verify && !s.inline_verify) {
      queue_verify();
      return false;
    }
  }
  if (s.verify && s.inline_verify) {
    // [dt-d] ps5_direct_inline_verify: checked right here, before the
    // stage's first use; with ps5_direct_shaders it is shown at once when it
    // passed (verified stages reach the screen before the pipeline swap).
    stage->direct.store(Xps360DtdState::kDirectVerifying, std::memory_order_release);
    if (!s.gpu_edge) {
      s.gpu_edge = CreateTranslator();
      s.gpu_edge->Xps360SetFixedInterfaceLocations(true);
    }
    const uint64_t t0 = xps360_dtd::NowNs();
    const bool shown =
        s.Verify(stage, f, hash, shader.ucode_data().data(),
                 shader.ucode_data().size(), *s.gpu_edge, *s.gpu_tr,
                 s.gpu_disasm);
    const uint64_t ns = xps360_dtd::NowNs() - t0;
    s.a_inline_verifies.fetch_add(1, std::memory_order_relaxed);
    s.a_inline_verify_ns.fetch_add(ns, std::memory_order_relaxed);
    Xps360DtdState::Max(s.a_inline_verify_max_ns, ns);
    return shown;
  }
  if (!s.show) return false;
  VkShaderEXT obj;
  std::string why;
  uint64_t tr_ns = 0, cr_ns = 0;
  if (!s.Build(*s.gpu_tr, s.gpu_disasm, *c, f, hash, shader.ucode_data().data(),
               shader.ucode_data().size(), &shader, obj, why, &tr_ns, &cr_ns)) {
    return refuse(why, true);
  }
  s.a_tr_ns[pixel].fetch_add(tr_ns, std::memory_order_relaxed);
  Xps360DtdState::Max(s.a_tr_max_ns[pixel], tr_ns);
  s.a_create_ns.fetch_add(cr_ns, std::memory_order_relaxed);
  Xps360DtdState::Max(s.a_create_max_ns, cr_ns);
  s.a_served[pixel].fetch_add(1, std::memory_order_relaxed);
  stage->origin = Xps360SsStage::kDirect;
  stage->shader.store(obj, std::memory_order_release);
  stage->state.store(Xps360SsStage::kReady, std::memory_order_release);
  return true;
}

// [dt-j] Prepare (GPU thread): Edge's fixed stages of a tessellated draw
// (|mode| PipelineTessellationMode, |patch| PipelineTessellationPatchType) as
// CreateVulkanPipeline picks them: the host VS (adaptive: edge factors from
// the index buffer, else the indices), the hull shader
// (GetTessellationControlShader with use_control_point_count = adaptive) and
// the patch control points (adaptive 3 / 4, else 1). False: not built (yet).
bool VulkanPipelineCache::Xps360DtjFixedStages(uint32_t mode, uint32_t patch,
                                               VkShaderEXT* vs, VkShaderEXT* tcs,
                                               uint32_t* cps) {
  Xps360DtdState* s = xps360_dtd_;
  if (!s || !s->opt.direct_tess ||
      s->tess_state.load(std::memory_order_acquire) != 2 || mode < 1 ||
      mode > 3 || patch < 1 || patch > 2) {
    return false;
  }
  const bool adaptive = mode == uint32_t(PipelineTessellationMode::kAdaptive);
  *vs = s->tess_vs[adaptive ? 1 : 0];
  *tcs = s->tess_tcs[mode - 1][patch - 1];
  *cps = adaptive
             ? (patch == uint32_t(PipelineTessellationPatchType::kTriangle) ? 3u : 4u)
             : 1u;
  if (!*vs || !*tcs) return false;
  s->a_tess_draws.fetch_add(1, std::memory_order_relaxed);
  return true;
}

// [dt-j2] Prepare (GPU thread): a tessellated draw is about to take the stage
// objects. False (ps5_direct_tess_mode 2, build only): it keeps its pipeline.
// The first draws are logged with everything bound; before the first one is
// submitted the hang-guard marker is written (removed in Xps360DtdLog once
// that submission completed).
bool VulkanPipelineCache::Xps360DtjNoteDraw(const Xps360SsStage* tes,
                                            const Xps360SsStage* ps,
                                            uint32_t mode, uint32_t patch,
                                            uint32_t control_points) {
  Xps360DtdState* s = xps360_dtd_;
  if (!s) return false;
  const uint64_t submission = command_processor_.GetCurrentSubmission();
  if (s->tess_draw_lines < 12) {
    ++s->tess_draw_lines;
    XELOGI("XPS360 dt-j2: tessellated draw {} through stage objects{}: submission "
           "{} (completed {}), tess mode {} patch {} control points {}, domain "
           "shader {:016X} mod {:016X} ({}), PS {:016X} ({})",
           s->tess_draw_lines, s->tess_mode == 2 ? " - BUILD ONLY, kept its pipeline" : "",
           submission, command_processor_.GetCompletedSubmission(), mode, patch,
           control_points, tes->ucode_hash, tes->modification,
           tes->origin == Xps360SsStage::kDirect ? "direct" : "SPIR-V stage object",
           ps ? ps->ucode_hash : 0,
           !ps ? "none" : ps->origin == Xps360SsStage::kDirect ? "direct"
                        : ps->origin == Xps360SsStage::kFixed  ? "fixed"
                                                               : "SPIR-V");
  }
  if (s->tess_mode == 2) {
    ++s->a_tess_build_only;
    return false;
  }
  if (!s->tess_marker) {
    s->tess_marker = true;
    s->tess_marker_submission = submission;
    if (FILE* mf = fopen(Xps360DtdState::kTessMarker, "wb")) {
      fprintf(mf, "mode %u submission %llu domain shader %016llX\n", s->tess_mode,
              (unsigned long long)submission, (unsigned long long)tes->ucode_hash);
      fflush(mf);
      fclose(mf);
    }
    XELOGI("XPS360 dt-j2: first tessellated stage-object draw in submission {} - "
           "hang-guard marker {} written (removed when it completes)",
           submission, Xps360DtdState::kTessMarker);
  }
  return true;
}

// [dt-d] Prepare (GPU thread): a draw that goes to its pipeline (the 7s
// wait) - why, for the stutter-frame log (ps5_direct_wait_log) and the mixed
// counters. |ss_reason|: the ss refusal (xps360_ss_impl::Reason); |vertex| /
// |fragment|: the draw's stages for a kDirect refusal (else null).
void VulkanPipelineCache::Xps360DtdNoteWait(uint32_t ss_reason,
                                            const Xps360SsStage* vertex,
                                            const Xps360SsStage* fragment,
                                            const void* pipeline) {
  Xps360DtdState* s = xps360_dtd_;
  if (!s) return;
  using namespace xps360_ss_impl;
  auto ready = [](const Xps360SsStage* st) {
    return !st || st->state.load(std::memory_order_acquire) == Xps360SsStage::kReady;
  };
  if (ss_reason == kDirect && vertex && ready(vertex) != ready(fragment)) {
    s->a_mixed_blocked.fetch_add(1, std::memory_order_relaxed);
  }
  if (!s->wait_log) return;
  ++s->frame_waits;
  if (pipeline && s->frame_pipelines.size() < 4096) s->frame_pipelines.insert(pipeline);
  // [dt-e] geometry / query split by kind (xps360_ss_impl::Reason order);
  // the kinds with no direct path say why.
  static const char* const kNames[] = {
      "ok", "ss: state not mappable", "ss: geometry (other host VS type)",
      "ss: tessellation (no direct path: Edge's hull / domain stages)",
      "ss: query draw (ps5_direct_query off)", "ss: memexport", "ss: no PS",
      "ss: interface", "ss: refused", "ss: not compiled", "direct",
      "ss: point sprites (ps5_direct_points off)",
      "ss: rectangle list (no direct path: expansion geometry shader)",
      "ss: quad list (no direct path: expansion geometry shader)",
      "ss: wide lines (no direct path: expansion geometry shader)",
      "ss: query draw with ZPD total counter (no direct path)",
      "ss: VIZ survey draw (no direct path)",
      "ss: point sprites through the geometry shader (ps5_points_vs_fix off "
      "or memexport VS)",
      "ss: tessellation (ps5_direct_tess: fixed host VS / hull stage objects "
      "not ready, or not the direct-only store)"};
  static_assert(sizeof(kNames) / sizeof(kNames[0]) == kReasonCount,
                "dt-e: one wait-log name per ss reason");
  if (ss_reason != kDirect || !vertex) {
    ++s->frame_why[ss_reason < sizeof(kNames) / sizeof(kNames[0])
                       ? kNames[ss_reason]
                       : "ss: other"];
    return;
  }
  auto why = [&](const Xps360SsStage* st) -> std::string {
    const uint8_t d = st->direct.load(std::memory_order_acquire);
    if (d == Xps360DtdState::kDirectVerifying) return "verify pending";
    std::string w;
    {
      std::lock_guard<std::mutex> lock(s->why_mutex);
      auto it = s->why_of.find(st);
      if (it != s->why_of.end()) w = it->second;
    }
    if (w.empty()) {
      w = d == Xps360DtdState::kDirectRefused ? "refused"
          : st->state.load(std::memory_order_acquire) == Xps360SsStage::kCompiling
              ? "SPIR-V stage object compiling"
              : "not offered to the direct translator";
    }
    return w;
  };
  const bool vr = ready(vertex), pr = ready(fragment);
  const char* kind = !vr && !pr ? "both stages" : "one stage (other ready)";
  if (!vr) ++s->frame_why[fmt::format("{} VS: {}", kind, why(vertex))];
  if (!pr) ++s->frame_why[fmt::format("{} PS: {}", kind, why(fragment))];
}

void VulkanPipelineCache::Xps360DtdNoteMixed() {
  if (xps360_dtd_) xps360_dtd_->a_mixed_served.fetch_add(1, std::memory_order_relaxed);
}

void VulkanPipelineCache::Xps360DtdNoteMixedQueued() {
  if (xps360_dtd_) xps360_dtd_->a_mixed_queued.fetch_add(1, std::memory_order_relaxed);
}

void VulkanPipelineCache::Xps360DtdInit() {
  // [dt-g] lean texture watch (memory_ps5.cc), independent of the direct
  // translator.
  xps360_stats::x7k_lean = cvars::ps5_tex_watch_lean;
  XELOGI("XPS360 dt-g: lean texture watch {} (ps5_tex_watch_lean: no inline "
         "flush of the gathered 7k protections inside the caller's locks, "
         "span cap 65536), rectangle lists expanded in the vertex shader {} "
         "(ps5_rects_in_vs: no geometry shader; memory-export VS keep it; "
         "with the direct translator the draws take a SPIR-V vertex stage "
         "object)",
         cvars::ps5_tex_watch_lean ? "ON" : "off",
         cvars::ps5_rects_in_vs ? "ON" : "off");
  if (!(cvars::ps5_direct_shaders || cvars::ps5_direct_verify) || xps360_dtd_) {
    return;
  }
  const ui::vulkan::VulkanDevice* vd = command_processor_.GetVulkanDevice();
  if (!xps360_ss_) {
    XELOGW("XPS360 dt: off - the stage-object store did not start (shader "
           "objects, host render targets, no bindless textures needed)");
    return;
  }
  auto s = std::make_unique<Xps360DtdState>();
  s->cache = this;
  s->vd = vd;
  s->dev = vd->device();
  const auto gpa = vd->vulkan_instance()->functions().vkGetDeviceProcAddr;
  s->create = reinterpret_cast<PFN_vkCreateShadersEXT>(gpa(s->dev, "vkCreateShadersEXT"));
  s->destroy = reinterpret_cast<PFN_vkDestroyShaderEXT>(gpa(s->dev, "vkDestroyShaderEXT"));
  s->get_binary = reinterpret_cast<PFN_vkGetShaderBinaryDataEXT>(
      gpa(s->dev, "vkGetShaderBinaryDataEXT"));
  if (!s->create || !s->destroy || !s->get_binary) {
    XELOGW("XPS360 dt: off - no shader-object functions");
    return;
  }
  s->show = cvars::ps5_direct_shaders;
  s->verify = cvars::ps5_direct_verify;
  s->ss_on = cvars::ps5_speedshader;
  const SpirvShaderTranslator::Features features(vd);
  s->shared_binding_count =
      1u << SpirvShaderTranslator::GetSharedMemoryStorageBufferCountLog2(
          features.max_storage_buffer_range);
  s->opt = xps360_dtb::MakeOptions(
      features, render_target_cache_.msaa_2x_attachments_supported(),
      render_target_cache_.GetPath() == RenderTargetCache::Path::kPixelShaderInterlock,
      precise_interpolation_supported(), render_target_cache_.draw_resolution_scale_x(),
      render_target_cache_.draw_resolution_scale_y(),
      cvars::ps5_direct_memexport &&
          cvars::ps5_direct_memexport_unsafe);  // dt-c W7 (h4 crash gate)
  // [dt-c] Edge's fetch configuration cvars (point snap is refused by dtf;
  // the others change the fetch code exactly as in Edge's translator).
  s->opt.fetch.point_snap = cvars::texture_point_snap;
  s->opt.fetch.scaled_texture_offsets = cvars::draw_resolution_scaled_texture_offsets;
  s->opt.fetch.border_color_frac = cvars::texture_border_color_frac;
  // [dt-d] dtd WQM: ACO-exact helper lanes (true, library default); false =
  // dt-c's policy (refusal of divergent flow with fetches + widen).
  s->opt.wqm_aco_exact = cvars::ps5_direct_wqm_exact;
  // [v2] fetch tails as one loop over the components (host: -32 % fetch code,
  // bit-exact); false = dt-e's unrolled tails.
  s->opt.fetch.tail_loop = cvars::ps5_direct_tail_loop;
  // [dt-h] rectangle-list VS through the direct rect head (off = refused).
  s->opt.direct_rects = cvars::ps5_direct_rects;
  if (s->opt.direct_rects)
    XELOGI("XPS360 dt-h: direct rect head ON (ps5_direct_rects: rectangle-list "
           "VS translated directly - the guest body runs 6 times in one loop, "
           "Edge's corner construction; ps5_rects_in_vs needed for such draws)");
  // [dt-k] wide-line VS through the direct line head (off = refused).
  static_assert(dt::kLineFlagStripShift == xps360_dtk::kLineFlagStripShift &&
                    dt::kLineFlagLoopShift == xps360_dtk::kLineFlagLoopShift,
                "XPS360 dt-k: line flag bits");
  s->opt.direct_lines = cvars::ps5_direct_lines;
  XELOGI("XPS360 dt-k: wide lines in the vertex shader {} (ps5_lines_in_vs: "
         "Edge's line geometry shader done in the VS at resolution scale > 1; "
         "memory-export VS / user clip planes / strips with primitive reset "
         "keep the GS), direct line head {} (ps5_direct_lines)",
         cvars::ps5_lines_in_vs ? "ON" : "off",
         s->opt.direct_lines ? "ON" : "off");
  // [dt-j] domain shaders through the direct translator + Edge's fixed host
  // VS / hull shaders as stage objects (direct-only store, show mode).
  s->opt.direct_tess = cvars::ps5_direct_tess;
  bool tess_on = s->opt.direct_tess && s->show && !s->verify &&
                       !cvars::ps5_speedshader &&
                       g_xps360_uber_fn.vkCmdSetPatchControlPointsEXT &&
                       g_xps360_uber_fn.vkCmdSetTessellationDomainOriginEXT &&
                       vd->properties().tessellationShader;
  XELOGI("XPS360 dt-j: tessellation through stage objects {} (ps5_direct_tess "
         "{}: the guest VS as a direct domain shader, Edge's host VS + hull "
         "shaders as fixed stage objects; needs ps5_direct_shaders without "
         "the self-check and ps5_speedshader off; dynamic patch control "
         "points {}, domain origin {}, tessellation {})",
         tess_on ? "ON" : "off", cvars::ps5_direct_tess ? "on" : "off",
         g_xps360_uber_fn.vkCmdSetPatchControlPointsEXT ? "yes" : "NO",
         g_xps360_uber_fn.vkCmdSetTessellationDomainOriginEXT ? "yes" : "NO",
         vd->properties().tessellationShader ? "yes" : "NO");
  s->tess_mode = std::min<uint32_t>(cvars::ps5_direct_tess_mode, 2u);
  bool tess_guarded = false;
  if (tess_on && s->tess_mode != 2) {
    // [dt-j2] hang guard: the previous run's first tessellated stage-object
    // submission never completed (marker left) in this mode.
    if (FILE* mf = fopen(Xps360DtdState::kTessMarker, "rb")) {
      char buf[128] = {};
      fread(buf, 1, sizeof(buf) - 1, mf);
      fclose(mf);
      unsigned prev_mode = 99;
      sscanf(buf, "mode %u", &prev_mode);
      if (prev_mode == s->tess_mode && !cvars::ps5_direct_tess_force) {
        tess_on = false;
        tess_guarded = true;
      }
      XELOGW("XPS360 dt-j2: HANG GUARD - {} holds '{}': a previous run's first "
             "tessellated stage-object submission never completed (GPU hang?){}",
             Xps360DtdState::kTessMarker, std::string(buf),
             tess_guarded ? "; tessellation through stage objects OFF in this "
                            "mode for this run (ps5_direct_tess_force = true or "
                            "deleting the file retries)"
                          : " - another mode or ps5_direct_tess_force: tried again");
    }
  }
  XELOGI("XPS360 dt-j2: tessellation mode {} ({}){}", s->tess_mode,
         s->tess_mode == 0   ? "direct domain shader"
         : s->tess_mode == 1 ? "Edge's SPIR-V domain shader as a stage object + "
                               "the fixed host VS / hull stages"
                             : "build only: fixed stages + direct domain shaders "
                               "made, every tessellated draw keeps its pipeline",
         tess_guarded ? " - OFF by the hang guard" : "");
  if (!tess_on) s->opt.direct_tess = false;
  // [dt-d] all off = dt-c.
  s->inline_template = cvars::ps5_direct_inline_template;
  s->inline_verify = cvars::ps5_direct_inline_verify && s->verify;
  s->mixed = cvars::ps5_direct_mixed;
  s->wait_log = cvars::ps5_direct_wait_log;
  xps360_stats::dtg_meter_on.store(s->wait_log);  // [dt-g] swap-thread meter
  s->gpu_tr =std::make_unique<dt::DirectTranslator>(dt::TemplateAbi(), s->opt);
  Xps360DtdState* raw = s.release();
  xps360_dtd_ = raw;
  g_xps360_dtd.store(raw, std::memory_order_release);
  raw->thread = std::thread([raw] { raw->Main(); });
  if (raw->opt.direct_tess) {
    // [dt-j] the fixed stages, once, off the GPU thread (low priority; the
    // first tessellated draws keep their pipeline until they exist).
    raw->tess_state.store(1, std::memory_order_release);
    raw->tess_thread = std::thread([raw] {
      scePthreadSetprio(pthread_self(), 760);
      raw->BuildTessStages();
    });
  }
  // [v2] ps5_direct_async: needs ps5_direct_shaders without the self-check
  // (the verify modes keep dt-d's code).
  raw->async = cvars::ps5_direct_async && raw->show && !raw->verify && !raw->ss_on;
  if (raw->async) {
    const uint32_t n = std::clamp<uint32_t>(cvars::ps5_direct_workers, 1u, 6u);
    const int prio = std::clamp(cvars::ps5_direct_worker_priority, 256, 767);
    for (uint32_t i = 0; i < n; ++i) {
      raw->aworkers.emplace_back([raw, i, prio] { raw->AsyncMain(i, prio); });
    }
    XELOGI("XPS360 dt-v2: ASYNC - direct stages are translated on {} worker "
           "threads (priority {}), the draw only records its bind; the end of "
           "the submission waits for them (and helps); templates on the "
           "workers too; translation route without the shader copy",
           n, prio);
  } else {
    XELOGI("XPS360 dt-v2: async off (ps5_direct_async {}, show {}, verify {}) - "
           "direct stages are made on the GPU thread at the draw (dt-d); "
           "translation route without the shader copy",
           cvars::ps5_direct_async, raw->show, raw->verify);
  }
  // [dt-f] background optimised pipelines of draws served direct (only the
  // direct-only store: with ss on, draws are served by SPIR-V objects too).
  raw->bg_never = cvars::ps5_direct_no_optimise && raw->show && !raw->ss_on;
  raw->bg = (cvars::ps5_direct_bg_throttle || raw->bg_never) && raw->show &&
            !raw->ss_on;
  if (raw->bg) {
    const uint32_t threads = std::clamp<uint32_t>(cvars::ps5_direct_bg_threads, 1u, 8u);
    const int prio = std::clamp(cvars::ps5_direct_bg_priority, 256, 767);
    creation_queue_.Xps360BgConfigure(threads, prio,
                                      uint64_t(cvars::ps5_direct_bg_quiet_ms) * 1000000ull,
                                      raw->bg_never);
    XELOGI("XPS360 dt-f: background pipelines ON - the optimised pipeline of a "
           "draw served by stage objects is built only when no urgent pipeline "
           "is queued, by at most {} threads at priority {}, after {} ms without "
           "new direct stages{}; urgent pipelines (draws not served direct) keep "
           "their order and priority",
           threads, prio, cvars::ps5_direct_bg_quiet_ms,
           raw->bg_never ? "; NEVER BUILT (ps5_direct_no_optimise, W12 GPU-cost "
                           "diagnostic: compare 'GPU work' in the XPS360 frame "
                           "lines)"
                         : "");
  } else {
    XELOGI("XPS360 dt-f: background pipelines off (ps5_direct_bg_throttle {}, "
           "ps5_direct_no_optimise {}, show {}, ss {})",
           cvars::ps5_direct_bg_throttle, cvars::ps5_direct_no_optimise,
           raw->show, raw->ss_on);
  }
  // [dt-g] hold: a new pipeline request waits (ps5_direct_bg_hold_ms at
  // most) until its draw decided whether stage objects serve it - so the
  // background list gets it before a creation thread takes it as urgent
  // (dt-f: 214 of 302 were taken first). A request already being built when
  // its draw turns out direct-served gets the background priority.
  xps360_dtg_hold_ = raw->bg && cvars::ps5_direct_bg_hold_ms > 0;
  creation_queue_.Xps360HoldConfigure(
      xps360_dtg_hold_
          ? uint64_t(std::min<uint32_t>(cvars::ps5_direct_bg_hold_ms, 100u)) *
                1000000ull
          : 0);
  XELOGI("XPS360 dt-g: pipeline hold {} (ps5_direct_bg_hold_ms {} with "
         "background pipelines {}): a new pipeline is not taken by a creation "
         "thread until its draw decided (stage objects -> background, else "
         "urgent) or the hold ran out; a direct-served pipeline already being "
         "built gets the background priority",
         xps360_dtg_hold_ ? "ON" : "off", cvars::ps5_direct_bg_hold_ms,
         raw->bg ? "on" : "off");
  XELOGI("XPS360 dt-f: point sprites expanded in the vertex shader {} "
         "(ps5_points_vs_fix with ps5_points_in_vs; memory-export VS keep the "
         "geometry shader), texture watch protections applied on the GPU "
         "Submit thread {} (ps5_tex_async_watch); rectangle lists keep their "
         "pipeline (no direct path)",
         cvars::ps5_points_vs_fix ? "ON" : "off",
         cvars::ps5_tex_async_watch ? "ON" : "off");
  XELOGI("XPS360 dt-d: templates {}, self-check {}, mixed draws {}, stutter "
         "wait log {}, WQM {}",
         raw->inline_template ? "INLINE (GPU thread, at first need)"
                              : "on the dt thread (template pending)",
         !raw->verify ? "off"
         : raw->inline_verify ? "INLINE (GPU thread, before first use)"
                              : "on the dt thread",
         raw->mixed ? (raw->ss_on ? "ON (ss on: SPIR-V stage objects anyway)"
                                  : "ON (refused stages get a SPIR-V stage "
                                    "object in the background)")
                    : "off",
         raw->wait_log ? "ON (frames >= 100 ms)" : "off",
         raw->opt.wqm_aco_exact ? "ACO-exact (dtd)" : "dt-c policy");
  XELOGI("XPS360 dt-e: point sprites (VS-expanded) {}, occlusion-query draws "
         "{}, pixel shaders of depth-only passes (no epilog) {}; rectangle / "
         "quad lists, wide lines, tessellation, ZPD total / VIZ survey draws "
         "keep their pipeline",
         cvars::ps5_direct_points ? "ON (stage objects / direct)" : "off",
         cvars::ps5_direct_query ? "ON (stage objects / direct)" : "off",
         cvars::ps5_direct_no_epilog ? "direct" : "refused (dt-d)");
  XELOGI("XPS360 dt: on (dt-c) - direct translator {}{}; store {}; templates "
         "per interface class on the dt thread (VS + PS synthetic, VS without "
         "NGG culling); W7 memexport {}; full draw index {}, resolution scale "
         "{}x{}, point snap {}",
         raw->show ? "SHOWS direct stages" : "shows nothing",
         raw->verify ? (raw->show ? (raw->ss_on ? ", self-check ON (verified "
                                                  "stages not shown: ss on)"
                                                : ", self-check ON (a stage is "
                                                  "shown only after it passed)")
                                  : ", self-check ON (verify only)")
                     : ", no self-check",
         raw->ss_on ? "ss (ps5_speedshader)" : "direct-only",
         raw->opt.direct_memexport
             ? "ON (ps5_direct_memexport: memexport draws may go direct)"
             : "off (refused)",
         raw->opt.full_draw_index_uint32, raw->opt.draw_resolution_scale_x,
         raw->opt.draw_resolution_scale_y, raw->opt.fetch.point_snap);
}

void VulkanPipelineCache::Xps360DtdShutdown() {
  Xps360DtdState* s = xps360_dtd_;
  if (!s) return;
  g_xps360_dtd.store(nullptr, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lock(s->mutex);
    s->stop = true;
  }
  s->cond.notify_all();
  if (s->thread.joinable()) s->thread.join();
  {
    // [v2] async workers (a running job finishes first).
    std::lock_guard<std::mutex> lock(s->amutex);
    s->astop = true;
  }
  s->acond.notify_all();
  for (std::thread& w : s->aworkers)
    if (w.joinable()) w.join();
  s->VerifyTeardown();
  s->DestroyTessStages();  // [dt-j]
  // Direct stage objects are destroyed with the ss store (its stages).
  if (s->bg) creation_queue_.Xps360BgConfigure(0, 767, 0, false);  // [dt-f]
  xps360_dtg_hold_ = false;  // [dt-g]
  xps360_dtg_held_ = nullptr;
  creation_queue_.Xps360HoldConfigure(0);
  delete s;
  xps360_dtd_ = nullptr;
}

// [dt-g] GPU thread, every swap (with ps5_direct_wait_log): counters since
// the previous swap; on a stutter frame (|print|) one line of where the CPU
// time went and who held the global lock:
// - busy time by thread group: guest CPUs (their dispatch threads running
//   guest code), the GPU thread, pipeline creation threads (all / background
//   requests, most at once), the 5n optimizer, the direct translator's jobs;
//   their sum over the frame = threads wanting a core, vs the title CPUs;
// - the host thread of the swapping guest CPU: CPU time and context switches
//   (involuntary = another thread took its core), the GPU thread's own, and
//   the whole process's CPU time (getrusage; 0 where the console reads 0);
// - global lock: held in all, by the GPU thread, the top 3 holders (link
//   addresses for llvm-symbolizer against llvm-pie.elf), contended waits;
// - 7k flushes made inline under the caller's locks (overlap / cap), and the
//   lean watch's own applies / skipped flushes.
void VulkanPipelineCache::Xps360DtgMeter(uint64_t frame, double ms, bool print) {
  Xps360DtdState* s = xps360_dtd_;
  if (!s) return;
  namespace st = xps360_stats;
  st::tl_gpu_thread = true;
  uint64_t c[Xps360DtdState::kDtg] = {};
  for (int i = 0; i < st::kGuestCpus; ++i) c[0] += st::guest_cpu_busy_ticks[i].load();
  c[1] = st::cp_exec_ticks.load();
  c[2] = st::dtg_create_ticks.load();
  c[3] = st::dtg_create_bg_ticks.load();
  c[4] = xps360_opt_ns_.load();
  c[5] = s->a_async_ns.load();
  c[6] = st::dtg_swap_cpu_us.load();
  c[7] = st::dtg_swap_ivcsw.load();
  c[8] = st::dtg_swap_vcsw.load();
  uint64_t u[4] = {};
  if (st::Usage(false, u)) {
    c[9] = u[0] + u[1];
    c[10] = u[1];
    c[11] = u[2];
  }
  if (st::Usage(true, u)) c[12] = u[0] + u[1];
  c[13] = st::lock_hold_ticks.load();
  c[14] = st::gpu_hold_ticks.load();
  c[15] = st::x7k_overlap_flushes.load();
  c[16] = st::x7k_overlap_sys.load();
  c[17] = st::x7k_overlap_ticks.load();
  c[18] = st::x7k_cap_flushes.load();
  c[19] = st::x7k_cap_sys.load();
  c[20] = st::x7k_cap_ticks.load();
  c[21] = st::x7k_lean_applies.load();
  c[22] = st::x7k_lean_skips.load();
  c[23] = st::lock_wait_ticks.load();
  // Per-frame holders (always taken, so the next frame starts at 0).
  std::pair<uint64_t, uintptr_t> top[3] = {};
  for (auto& h : st::hold_sites) {
    const uint64_t t = h.fticks.exchange(0, std::memory_order_relaxed);
    const uintptr_t a = h.site.load(std::memory_order_relaxed);
    if (!t || !a) continue;
    for (int k = 0; k < 3; ++k) {
      if (t > top[k].first) {
        for (int m = 2; m > k; --m) top[m] = top[m - 1];
        top[k] = {t, a};
        break;
      }
    }
  }
  const int64_t at_once = st::dtg_creating_max.exchange(
      st::dtg_creating.load(std::memory_order_relaxed), std::memory_order_relaxed);
  const uint64_t tsc = st::Ticks(), ns = xps360_dtd::NowNs();
  if (!s->g_tsc0) {
    s->g_tsc0 = tsc;
    s->g_ns0 = ns;
  }
  if (print && s->g_have && ns > s->g_ns0 + 1000000ull) {
    const double tpm = double(tsc - s->g_tsc0) / (double(ns - s->g_ns0) / 1e6);
    uint64_t d[Xps360DtdState::kDtg];
    for (int k = 0; k < Xps360DtdState::kDtg; ++k) d[k] = c[k] - s->g_prev[k];
    const double guest = d[0] / tpm, gpu = d[1] / tpm, create = d[2] / tpm,
                 create_bg = d[3] / tpm, opt = d[4] / 1e6, dt = d[5] / 1e6;
    const double sum = guest + gpu + create + opt + dt;
    const uint32_t cpus = std::max(1u, xe::threading::logical_processor_count());
    std::string holders;
    for (const auto& h : top) {
      if (!h.first) break;
      holders += fmt::format(" {:x}:{:.1f}ms", uint64_t(h.second - 0x400000),
                             h.first / tpm);
    }
    XELOGI("XPS360 dt-g cpu: frame {} ({:.1f} ms): busy ms - guest CPUs {:.0f}, "
           "GPU thread {:.0f}, pipeline creation {:.0f} (background {:.0f}, at "
           "most {} at once), optimizer {:.0f}, direct translator jobs {:.0f} = "
           "{:.1f} threads wanting a core on average ({} CPUs) | swapping guest "
           "CPU's host thread: CPU {:.0f} ms, involuntary switches {} (voluntary "
           "{}) | GPU thread: CPU {:.0f} ms (kernel {:.1f}), involuntary {} | "
           "process CPU {:.0f} ms | global lock held {:.1f} ms (GPU thread "
           "{:.1f}), waited {:.1f} ms, top holders{} | 7k inline flushes: "
           "overlap {} ({} calls, {:.1f} ms), cap {} ({} calls, {:.1f} ms); lean "
           "applies {}, skipped flushes {}",
           frame, ms, guest, gpu, create, create_bg, at_once, opt, dt,
           ms > 0 ? sum / ms : 0.0, cpus, d[6] / 1e3, d[7], d[8], d[9] / 1e3,
           d[10] / 1e3, d[11], d[12] / 1e3, d[13] / tpm, d[14] / tpm,
           d[23] / tpm, holders.empty() ? " none" : holders, d[15], d[16],
           d[17] / tpm, d[18], d[19], d[20] / tpm, d[21], d[22]);
  }
  for (int k = 0; k < Xps360DtdState::kDtg; ++k) s->g_prev[k] = c[k];
  s->g_have = true;
}

void VulkanPipelineCache::Xps360DtdLog(uint64_t frame) {
  Xps360DtdState* s = xps360_dtd_;
  if (!s) return;
  if (s->tess_marker && !s->tess_done_logged &&
      command_processor_.GetCompletedSubmission() >= s->tess_marker_submission) {
    // [dt-j2] the first tessellated stage-object submission finished.
    s->tess_done_logged = true;
    remove(Xps360DtdState::kTessMarker);
    XELOGI("XPS360 dt-j2: the first tessellated stage-object submission {} "
           "COMPLETED on the GPU (frame {}) - hang-guard marker removed",
           s->tess_marker_submission, frame);
  }
  if (s->opt.direct_tess) {
    // [dt-j] tessellated draws that found the fixed stages (each such draw
    // then takes the stage objects if its domain shader is direct).
    static uint64_t tess_logged = 0;
    const uint64_t n = s->a_tess_draws.load(std::memory_order_relaxed);
    if (n != tess_logged && (frame & 255) == 0) {
      tess_logged = n;
      XELOGI("XPS360 dt-j: frame {} | tessellated draws offered to stage "
             "objects {} (fixed stages {}) | dt-j2 mode {}: SPIR-V domain "
             "shaders {}, build-only draws kept {}, first submission {} {}",
             frame, n,
             s->tess_state.load() == 2 ? "ready" : s->tess_state.load() == 3 ? "FAILED" : "building",
             s->tess_mode, s->a_tess_spirv, s->a_tess_build_only,
             s->tess_marker_submission,
             !s->tess_marker ? "none" : s->tess_done_logged ? "completed" : "IN FLIGHT");
    }
  }
  if (s->wait_log) {
    // [dt-d] Stutter frames (>= 100 ms swap to swap): the draws that went to
    // their pipeline (7s wait) in that frame and why (first 300 frames).
    const uint64_t now = xps360_dtd::NowNs();
    const double ms = s->frame_t0 ? double(now - s->frame_t0) / 1e6 : 0.0;
    s->frame_t0 = now;
    if (ms >= 100.0) {
      // [dt-e] run totals (every stutter frame, also past the 300 lines).
      ++s->run_stutter_frames;
      s->run_stutter_draws += s->frame_waits;
      s->run_stutter_ms += ms;
      for (const auto& w : s->frame_why) s->run_why[w.first] += w.second;
    }
    if (ms >= 100.0 && s->stutter_lines < 300) {
      ++s->stutter_lines;
      std::vector<std::pair<uint32_t, std::string>> top;
      for (const auto& w : s->frame_why) top.emplace_back(w.second, w.first);
      std::sort(top.begin(), top.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });
      std::string text;
      for (size_t i = 0; i < top.size() && i < 12; ++i) {
        text += fmt::format("{}{} {}", i ? ", " : "", top[i].first, top[i].second);
      }
      if (top.size() > 12) text += fmt::format(", ... ({} more reasons)", top.size() - 12);
      // [dt-f] the creation queue right now (urgent / background).
      std::string bgq;
      if (s->bg) {
        const auto b = creation_queue_.Xps360BgSnapshot();
        bgq = fmt::format(" | pipeline queue: urgent {}, background {} (running "
                          "{}, started {}, promoted {})",
                          b.urgent, b.deferred, b.running, b.started, b.promoted);
      }
      XELOGI("XPS360 dt stutter: frame {} took {:.1f} ms: {} draws went to their "
             "pipeline ({} pipelines){}{}{}",
             frame, ms, s->frame_waits, s->frame_pipelines.size(),
             text.empty() ? "" : ": ", text, bgq);
    }
    Xps360DtgMeter(frame, ms, ms >= 100.0 && s->stutter_lines <= 300);
    s->frame_why.clear();
    s->frame_pipelines.clear();
    s->frame_waits = 0;
  }
  if (++s->log_swaps < 256) return;
  s->log_swaps = 0;
  if (s->bg) {
    // [dt-f] background optimised pipelines, when anything moved.
    const auto b = creation_queue_.Xps360BgSnapshot();
    const uint64_t stamp = s->bg_offered * 1000003ull + b.started * 7919ull +
                           b.promoted * 131ull + b.deferred +
                           b.held_n * 524287ull + b.lowered * 8191ull;  // [dt-g]
    if (stamp != s->bg_log_stamp) {
      s->bg_log_stamp = stamp;
      XELOGI("XPS360 dt-f bg: frame {} | pipelines of direct-served draws "
             "offered {}, moved to the background {} | started {} (waited "
             "mean {:.0f} ms, max {:.0f} ms), promoted {} (a draw waited for "
             "it) | queue now: urgent {}, background {}, background running {}{}"
             " | dt-g hold: held {} (now {}), moved from the hold {}, released "
             "urgent {}, ran out {} | already building when found direct: {} "
             "(lowered to the background priority {})",
             frame, s->bg_offered, s->bg_demoted, b.started,
             b.started ? b.delay_ns / double(b.started) / 1e6 : 0.0,
             b.delay_max_ns / 1e6, b.promoted, b.urgent, b.deferred, b.running,
             s->bg_never ? " | never built (ps5_direct_no_optimise)" : "",
             b.held_n, b.held_now, b.from_held, b.released, b.expired,
             b.taken_found, b.lowered);
    }
  }
  const uint64_t vs = s->a_served[0].load(std::memory_order_relaxed),
                 ps = s->a_served[1].load(std::memory_order_relaxed);
  std::string reasons[2];
  uint64_t refused[2] = {};
  {
    std::lock_guard<std::mutex> lock(s->reasons_mutex);
    for (int p = 0; p < 2; ++p)
      for (const auto& r : s->reasons[p]) {
        refused[p] += r.second;
        reasons[p] += fmt::format("{}{} {}", reasons[p].empty() ? "" : ", ",
                                  r.second, r.first);
      }
  }
  const uint64_t verified = s->a_v_equal.load() + s->a_v_nan.load() +
                            s->a_v_mismatch.load() + s->a_v_empty.load();
  const uint64_t stamp = (vs + ps) * 1000003ull + refused[0] + refused[1] +
                         verified * 7919 + s->a_draws_direct.load() +
                         s->run_stutter_frames * 104729ull;  // [dt-e]
  if (stamp == s->log_stamp) return;
  s->log_stamp = stamp;
  uint64_t swaps;
  double saved, saved_max;
  {
    std::lock_guard<std::mutex> lock(s->swap_mutex);
    swaps = s->swaps;
    saved = s->saved_ms;
    saved_max = s->saved_max_ms;
  }
  size_t classes, ready = 0, waiting;
  {
    std::lock_guard<std::mutex> lock(s->mutex);
    classes = s->classes.size();
    for (const auto& c : s->classes)
      if (c.second->state.load() == Xps360DtdState::kReady) ++ready;
    waiting = s->jobs.size();
  }
  XELOGI(
      "XPS360 dt: frame {} | direct VS served {}, PS served {} | translate "
      "mean VS {:.1f} us PS {:.1f} us, max {:.0f} / {:.0f} us | create mean "
      "{:.0f} us max {:.0f} us | draws served before the swap {}, after {} | "
      "swaps {}, time the pipelines were still compiling {:.0f} ms (longest "
      "{:.1f} ms) | templates {} VS + {} PS ({} classes, {} ready, {} failed, "
      "mean {:.1f} ms), dt queue {} | verify: equal {}, equal but NaN bits "
      "{}, nothing drawn {}, MISMATCH {}, failed {}, shown {} | refused VS "
      "{}: {} | refused PS {}: {}",
      frame, vs, ps,
      vs ? s->a_tr_ns[0].load() / double(vs) / 1e3 : 0.0,
      ps ? s->a_tr_ns[1].load() / double(ps) / 1e3 : 0.0,
      s->a_tr_max_ns[0].load() / 1e3, s->a_tr_max_ns[1].load() / 1e3,
      (vs + ps) ? s->a_create_ns.load() / double(vs + ps) / 1e3 : 0.0,
      s->a_create_max_ns.load() / 1e3, s->a_draws_direct.load(),
      s->a_draws_swapped.load(), swaps, saved, saved_max,
      s->a_templates[0].load(), s->a_templates[1].load(), classes, ready,
      s->a_template_failed.load(),
      (s->a_templates[0].load() + s->a_templates[1].load() +
       s->a_template_failed.load())
          ? s->a_template_ns.load() /
                double(s->a_templates[0].load() + s->a_templates[1].load() +
                       s->a_template_failed.load()) /
                1e6
          : 0.0,
      waiting, s->a_v_equal.load(), s->a_v_nan.load(), s->a_v_empty.load(),
      s->a_v_mismatch.load(), s->a_v_failed.load(), s->a_v_shown.load(),
      refused[0], reasons[0].empty() ? "none" : reasons[0], refused[1],
      reasons[1].empty() ? "none" : reasons[1]);
  // [dt-d] inline work on the GPU thread and the mixed draws.
  const uint64_t it = s->a_inline_templates.load(), iv = s->a_inline_verifies.load();
  // [dt-e] with the wait log: the run's stutter frames and, summed over all
  // of them, the draws that went to their pipeline by reason.
  std::string run;
  if (s->wait_log) {
    std::vector<std::pair<uint64_t, std::string>> top;
    for (const auto& w : s->run_why) top.emplace_back(w.second, w.first);
    std::sort(top.begin(), top.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    run = fmt::format(" | run total: {} stutter frames ({:.0f} ms), {} draws "
                      "went to their pipeline in them",
                      s->run_stutter_frames, s->run_stutter_ms,
                      s->run_stutter_draws);
    for (size_t i = 0; i < top.size() && i < 16; ++i) {
      run += fmt::format("{}{} {}", i ? ", " : ": ", top[i].first, top[i].second);
    }
    if (top.size() > 16) run += fmt::format(", ... ({} more reasons)", top.size() - 16);
  }
  XELOGI("XPS360 dt-d: frame {} | inline templates {} (mean {:.2f} ms, max {:.2f} "
         "ms) | inline verifies {} (mean {:.1f} ms, max {:.1f} ms) | mixed "
         "draws (one direct stage + one SPIR-V stage object) served {}, "
         "blocked {} (one stage ready, the other not: the draw went to its "
         "pipeline), SPIR-V stage objects queued for them {}{}",
         frame, it, it ? s->a_inline_template_ns.load() / double(it) / 1e6 : 0.0,
         s->a_inline_template_max_ns.load() / 1e6, iv,
         iv ? s->a_inline_verify_ns.load() / double(iv) / 1e6 : 0.0,
         s->a_inline_verify_max_ns.load() / 1e6, s->a_mixed_served.load(),
         s->a_mixed_blocked.load(), s->a_mixed_queued.load(), run);
  if (s->async) {
    // [v2] the workers.
    const uint64_t n = s->a_async_jobs.load();
    size_t depth;
    {
      std::lock_guard<std::mutex> lock(s->amutex);
      depth = s->aq.size();
    }
    XELOGI("XPS360 dt-v2: frame {} | async jobs done {} (refused {}), job mean "
           "{:.2f} ms max {:.2f} ms (template + translate + create), queued "
           "to start mean {:.2f} ms max {:.1f} ms | run by the GPU thread while "
           "a submission waited {} | parked behind a class template {} | queue "
           "now {}, max {}",
           frame, n, s->a_async_refused.load(),
           n ? s->a_async_ns.load() / double(n) / 1e6 : 0.0,
           s->a_async_max_ns.load() / 1e6,
           n ? s->a_async_latency_ns.load() / double(n) / 1e6 : 0.0,
           s->a_async_latency_max_ns.load() / 1e6, s->a_async_helped.load(),
           s->a_async_parked.load(), depth, s->a_async_depth_max.load());
  }
}
