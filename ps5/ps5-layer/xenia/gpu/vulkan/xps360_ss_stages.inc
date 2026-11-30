// XPS360 ss (SpeedShader v1): the stage-object store. Included at the end of
// vulkan_pipeline_cache.cc inside namespace xe::gpu::vulkan (patch section
// "ss"); switches in xps360_ss_cvars.inc, draw side in xps360_ss_draw.inc,
// radar scan in kernel/xps360_ss_radar.inc.
//
// One stage object = one shader (ucode hash) in one "stage modification",
// compiled alone as an unlinked VK_EXT_shader_object:
//  - the translation is the real translator's, with two differences that
//    make it valid for ANY partner: every interpolator sits at the location
//    of its own index (Xps360SetFixedInterfaceLocations; a pipeline packs
//    them by the pair's common mask), and the interpolator mask is the
//    shader's OWN one - a vertex shader exports all it writes, a pixel shader
//    declares all it may read (inputs nobody writes read zero, see the
//    report). Every other modification bit is the draw's real one.
//  - set layouts: Edge's set 0 (shared memory) and 1 (constants) plus the
//    shader's own texture set; the other stage's set is the empty layout.
//  - compiled on "Vulkan Pipeline SS" threads from a private copy of the
//    ucode (nothing of Edge's shader objects is touched off the GPU thread).
// The real VulkanShader translations and pipelines are not changed at all.
//
// Radar: pixel-shader microcode the scan thread finds is analysed and
// compiled ahead in the variants the draws seen so far use most (state
// templates: depth mode, colour targets, centroid pattern, scale); a later
// draw that needs exactly that (hash, modification) finds it ready.

namespace xps360_ss_impl {

inline uint64_t NowNs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}

inline uint64_t Fnv(const void* data, size_t size,
                    uint64_t h = 0xCBF29CE484222325ull) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < size; ++i) {
    h ^= p[i];
    h *= 0x100000001B3ull;
  }
  return h;
}

// Round 2: bytes of driver binaries written to / read from the cache.
std::atomic<uint64_t> g_bin_stored_bytes{0}, g_bin_loaded_bytes{0};
// Driver binaries of stage objects, one small file each.
constexpr const char* kBinDir = "/data/xps360/cache/ss";
constexpr uint32_t kBinMagic = 0x31535358;  // "XSS1"
struct BinHeader {
  uint32_t magic;
  uint32_t reserved;
  uint64_t key;
  uint64_t size;
  uint64_t checksum;
};
inline void BinPath(char (&path)[128], uint64_t key) {
  snprintf(path, sizeof(path), "%s/%016llX.bin", kBinDir,
           static_cast<unsigned long long>(key));
}
inline void* BinLoad(uint64_t key, size_t& size) {
  char path[128];
  BinPath(path, key);
  FILE* f = fopen(path, "rb");
  if (!f) {
    return nullptr;
  }
  BinHeader hd = {};
  void* blob = nullptr;
  bool ok = fread(&hd, sizeof(hd), 1, f) == 1 && hd.magic == kBinMagic &&
            hd.key == key && hd.size && hd.size < (64u << 20);
  if (ok) {
    blob = std::aligned_alloc(16, (hd.size + 15) & ~size_t(15));
    ok = blob && fread(blob, 1, hd.size, f) == hd.size &&
         Fnv(blob, hd.size) == hd.checksum;
  }
  fclose(f);
  if (!ok) {
    std::free(blob);
    remove(path);
    return nullptr;
  }
  size = hd.size;
  g_bin_loaded_bytes.fetch_add(hd.size, std::memory_order_relaxed);
  return blob;
}
inline void BinDrop(uint64_t key) {
  char path[128];
  BinPath(path, key);
  remove(path);
}
inline bool BinStore(PFN_vkGetShaderBinaryDataEXT get, VkDevice device,
                     VkShaderEXT shader, uint64_t key) {
  size_t size = 0;
  if (get(device, shader, &size, nullptr) != VK_SUCCESS || !size) {
    return false;
  }
  std::vector<uint8_t> file(sizeof(BinHeader) + size);
  if (get(device, shader, &size, file.data() + sizeof(BinHeader)) !=
      VK_SUCCESS) {
    return false;
  }
  BinHeader hd = {kBinMagic, 0, key, uint64_t(size),
                  Fnv(file.data() + sizeof(BinHeader), size)};
  std::memcpy(file.data(), &hd, sizeof(hd));
  char path[128], tmp[136];
  BinPath(path, key);
  snprintf(tmp, sizeof(tmp), "%s.tmp", path);
  if (!xps360::writer::WriteWholeFile(tmp, file.data(),
                                      sizeof(BinHeader) + size, false) ||
      rename(tmp, path) != 0) {
    remove(tmp);
    return false;
  }
  g_bin_stored_bytes.fetch_add(size, std::memory_order_relaxed);
  return true;
}

enum Reason : uint32_t {
  kOk,
  kState,         // not the last configured pipeline / state not mappable
  kGeometry,      // points, rectangles, quads, lines (expansion shaders)
  kTessellation,
  kQuery,         // occlusion report / ZPD Total / VIZ survey draws
  kMemexport,
  kPsless,        // no pixel shader and ps5_ss_psless off
  kInterface,     // interpolator sanity check or ps5_ss_iface_strict
  kRefused,       // ps5_ss_refuse
  kNotCompiled,   // round 2, ps5_ss_take: no stage of the draw exists yet
  kDirect,        // dt-b direct-only: a stage the direct translator lacks
  // dt-e: kGeometry / kQuery split by kind (the log says which; the ss
  // summary still counts them under geometry / query).
  kGeomPoints,    // point sprites expanded in the VS, ps5_direct_points off
  kGeomRect,      // rectangle list: Edge's expansion geometry shader
  kGeomQuad,      // quad list: Edge's expansion geometry shader
  kGeomLine,      // lines widened by a geometry shader (resolution scale > 1)
  kQueryZpd,      // ZPD Total hybrid draw (counter written by the PS)
  kQueryViz,      // VIZ survey draw
  // dt-f: what dt-e logged as "geometry (other host VS type)" - point sprites
  // the primitive processor sends through the point geometry shader (the 1x
  // switch ps5_points_in_vs is wired to the quad-list argument, so points
  // were never VS-expanded; ps5_points_vs_fix expands them in the VS).
  kGeomPointsGs,
  // dt-j: a tessellated draw with ps5_direct_tess on that cannot take the
  // stage objects (Edge's fixed host VS / hull stage objects not created,
  // the speedshader store not in its direct-only form, a line domain).
  kTessNotReady,
  kReasonCount,
};

std::atomic<VulkanPipelineCache::Xps360SsState*> g_radar_state{nullptr};
// Round 2: the store itself, for the draw side's urgency calls.
std::atomic<VulkanPipelineCache::Xps360SsState*> g_state{nullptr};

}  // namespace xps360_ss_impl

struct VulkanPipelineCache::Xps360SsState {
  using Modification = SpirvShaderTranslator::Modification;
  using DSMode = SpirvShaderTranslator::Modification::DepthStencilMode;

  VulkanPipelineCache* cache = nullptr;
  const ui::vulkan::VulkanDevice* vd = nullptr;
  VkDevice device = VK_NULL_HANDLE;
  PFN_vkCreateShadersEXT create = nullptr;
  PFN_vkDestroyShaderEXT destroy = nullptr;
  PFN_vkGetShaderBinaryDataEXT get_binary = nullptr;
  bool draws = false, psless = false, force = false, radar = false,
       strict = false, bin_on = false, probe = false;
  // dt-b: the store without ps5_speedshader, for the direct translator only
  // (real stages are never compiled from SPIR-V here; a draw is taken only
  // when all its stages exist).
  bool direct_only = false;
  uint32_t refuse_mask = 0;
  uint64_t bin_salt = 0;
  uint32_t radar_variants = 1, radar_max = 0;
  int radar_priority = 740;
  // Round 2.
  bool headers = false, blind = false, quick = false;
  uint32_t neighbours = 0;
  int demand_priority = 700;

  struct Key {
    uint64_t hash;
    uint64_t modification;
    bool operator==(const Key& other) const {
      return hash == other.hash && modification == other.modification;
    }
  };
  struct KeyHasher {
    size_t operator()(const Key& key) const {
      return size_t(key.hash ^ (key.modification * 0x9E3779B97F4A7C15ull));
    }
  };
  struct Job {
    Xps360SsStage* stage;
    std::vector<uint32_t> ucode;  // host-endian copy
    uint32_t fixed_mode;          // kFixed stages: the DepthStencilMode
  };
  struct Blob {
    uint64_t hash;
    std::vector<uint8_t> ucode_be;
    uint8_t reader;
  };
  struct Known {
    uint8_t reader;
    uint8_t compiled;  // variants compiled ahead
    uint8_t state;     // 0 waiting, 1 analysed, 2 not predictable / not PS
    // Round 2: the container header's register values (ps5_ss_radar_headers),
    // where the shader sits in the game's files, whether a draw used it.
    uint8_t has_header;
    uint8_t drawn;
    uint32_t program_cntl, context_misc, interpolator_cntl;
    uint64_t order;
  };
  // What the draws seen so far looked like. |by_writes|: how many of the
  // samples came from a shader writing exactly that set of colour targets.
  struct Template {
    uint32_t mode, targets, centroid_all, scale_native, msaa;
    uint64_t count;
    uint32_t by_writes[16];
  };

  // Guards the maps, the queues and the templates.
  std::mutex mutex;
  std::condition_variable demand_cond, radar_cond;
  std::unordered_map<Key, std::unique_ptr<Xps360SsStage>, KeyHasher>
      stages[2];  // 0 vertex, 1 pixel
  std::deque<Job> demand;
  // Round 2 (ps5_ss_take): stages of draws left to their pipeline - compiled
  // for later draws, below everything else, when the demand queue is empty.
  std::deque<Job> background;
  uint32_t take_mode = 0;
  uint64_t n_background = 0;
  // Found, not compiled ahead yet: by place in the game's files (order key).
  // Taken: first what a loaded shader's neighbourhood put in |radar_hot|,
  // then the newest (|radar_stack|, from the back). Keys in the two lists may
  // be gone from the map already.
  std::map<uint64_t, Blob> radar_blobs;
  std::vector<uint64_t> radar_stack;
  std::deque<uint64_t> radar_hot;
  std::unordered_map<uint64_t, Known> radar_known;
  std::vector<Template> templates;
  uint64_t template_total = 0;
  bool stop = false;
  // Fragment objects for draws without a pixel shader: empty depth-only,
  // float24 truncating, float24 rounding.
  Xps360SsStage* fixed[3] = {};
  std::vector<std::thread> threads;

  // GPU thread.
  std::unordered_set<const Pipeline*> drawn_pipelines;
  uint64_t n_draws = 0, n_draws_ready = 0, n_iface_zero = 0;
  uint64_t n_refused[xps360_ss_impl::kReasonCount] = {};
  uint64_t n_hit_ready = 0, n_hit_late = 0, n_variant_miss = 0,
           n_not_compiled = 0, n_unseen = 0, n_ps_first = 0;
  uint64_t n_loads_ps = 0, n_loads_known = 0;
  uint64_t n_promoted = 0;  // under the mutex
  uint64_t n_waits = 0, n_wait_vs = 0, n_wait_ps = 0, n_wait_both = 0,
           n_wait_fallback = 0;
  double wait_ms = 0.0, wait_max_ms = 0.0;
  uint32_t probe_lines = 0;
  uint64_t log_swaps = 0, log_stamp = 0;
  // Any thread.
  std::atomic<uint64_t> a_compiled[2] = {}, a_compile_ns[2] = {},
                        a_worst_ns[2] = {}, a_translate_ns{0}, a_bin_hits{0},
                        a_failed{0}, a_radar_compiled{0}, a_radar_ns{0},
                        a_radar_dropped{0}, a_radar_not_ps{0},
                        a_radar_unpredictable{0}, a_radar_blobs{0},
                        a_radar_by_reader[3] = {}, a_spirv_bytes{0};
  std::atomic<uint32_t> a_stage_lines{0};
  // Round 2. The float24 depth mode of this host (0 = no conversion in the
  // pixel shader) and whether the game was seen with a float depth buffer:
  // the variant compiled ahead before any draw has shown one.
  uint32_t float24_mode = 0;
  std::atomic<bool> a_float_depth_seen{false};
  std::atomic<uint64_t> a_radar_headers{0}, a_radar_header_updates{0},
      a_radar_prior{0}, a_radar_learned{0}, a_radar_drawn_skips{0};
  // Round 3 (ps5_ss_bindings): the texture / sampler bindings of every
  // shader a compile thread has translated (its private copy; they do not
  // depend on the modification), by microcode hash. The GPU thread hands
  // them to the game's shader so it need not translate it for a draw.
  struct Bindings {
    std::vector<VulkanShader::TextureBinding> textures;
    std::vector<VulkanShader::SamplerBinding> samplers;
    uint32_t used_texture_mask = 0;
  };
  bool bindings_on = false;
  // Round 3: compile-ahead and background compiles stand back while the
  // game's real pipelines are being built (ps5_ss_yield); the prior variant
  // takes the MSAA mode most draws so far had (ps5_ss_radar_msaa_prior).
  bool yield_on = false, msaa_prior = false;
  std::atomic<uint64_t> a_yield_ms{0};
  std::atomic<bool> a_stop{false};
  std::mutex bindings_mutex;
  std::unordered_map<uint64_t, Bindings> bindings[2];  // 0 vertex, 1 pixel
  // GPU thread: shaders whose bindings were handed over (and their layout
  // ids set up) here.
  std::unordered_set<const VulkanShader*> bindings_adopted;
  uint64_t n_bind_adopted[2] = {}, n_bind_none[2] = {}, n_bind_again[2] = {},
           n_bind_lost = 0;

  static const char* ReasonName(uint32_t reason) {
    static const char* const kNames[xps360_ss_impl::kReasonCount] = {
        "ok",        "state",     "geometry shader", "tessellation", "query",
        "memexport", "no pixel shader", "interface", "refused",
        "nothing compiled yet", "no direct stage",
        "geometry: points", "geometry: rectangles", "geometry: quads",
        "geometry: wide lines", "query: ZPD total", "query: VIZ survey",
        "geometry: point sprites (geometry shader)",
        "tessellation: fixed stages not ready"};
    return kNames[reason];
  }

  Xps360SsStage* FindOrCreate(uint32_t kind, const Key& key, uint8_t origin,
                              bool* created) {
    auto it = stages[kind].find(key);
    if (it != stages[kind].end()) {
      *created = false;
      return it->second.get();
    }
    auto stage = std::make_unique<Xps360SsStage>();
    stage->ucode_hash = key.hash;
    stage->modification = key.modification;
    stage->pixel = uint8_t(kind);
    stage->origin = origin;
    Xps360SsStage* raw = stage.get();
    stages[kind].emplace(key, std::move(stage));
    *created = true;
    return raw;
  }

  // Translates (private clone of the shader, fixed interface locations) and
  // creates the stage object. Worker threads.
  void Compile(SpirvShaderTranslator& translator, StringBuffer& disasm,
               Xps360SsStage* stage, const uint32_t* ucode, size_t dwords,
               uint32_t fixed_mode) {
    // XPS360 cc-b: the job's allocations from an arena of its own (no-op
    // with ps5_cc_heap off).
    xps360_cch::Scope xps360_cch_scope;
    const uint64_t t0 = xps360_ss_impl::NowNs();
    std::vector<uint8_t> code;
    size_t textures = 0, samplers = 0;
    bool ok = true;
    if (stage->origin == Xps360SsStage::kFixed) {
      code = translator.CreateDepthOnlyFragmentShader(DSMode(fixed_mode),
                                                      false, false, 0);
    } else {
      VulkanShader clone(vd,
                         stage->pixel ? xenos::ShaderType::kPixel
                                      : xenos::ShaderType::kVertex,
                         stage->ucode_hash, ucode, dwords,
                         std::endian::native);
      clone.AnalyzeUcode(disasm);
      auto* translation = static_cast<VulkanShader::VulkanTranslation*>(
          clone.GetOrCreateTranslation(stage->modification));
      ok = translation && translator.TranslateAnalyzedShader(*translation);
      if (ok) {
        code = translation->translated_binary();
        textures = clone.GetTextureBindingsAfterTranslation().size();
        samplers = clone.GetSamplerBindingsAfterTranslation().size();
        if (bindings_on) {
          // Round 3: known from now on, before the driver compile below.
          std::lock_guard<std::mutex> lock(bindings_mutex);
          auto& known = bindings[stage->pixel ? 1 : 0];
          if (!known.count(stage->ucode_hash)) {
            Bindings found;
            found.textures = clone.GetTextureBindingsAfterTranslation();
            found.samplers = clone.GetSamplerBindingsAfterTranslation();
            found.used_texture_mask =
                clone.GetUsedTextureMaskAfterTranslation();
            known.emplace(stage->ucode_hash, std::move(found));
          }
        }
      }
    }
    const uint64_t t1 = xps360_ss_impl::NowNs();
    VkShaderEXT shader = VK_NULL_HANDLE;
    bool from_binary = false, store_binary = false;
    uint64_t key = 0;
    VkDescriptorSetLayout layouts[4] = {};
    ok = ok && !code.empty() &&
         cache->command_processor_.Xps360SsStageSetLayouts(
             !stage->pixel, textures, samplers, layouts);
    if (ok) {
      VkShaderCreateInfoEXT ci = {VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT};
      ci.stage = stage->pixel ? VK_SHADER_STAGE_FRAGMENT_BIT
                              : VK_SHADER_STAGE_VERTEX_BIT;
      // Vertex: only the "next is the fragment shader" build (no geometry or
      // tessellation variants - those draws keep the pipeline path).
      ci.nextStage = stage->pixel ? 0 : VK_SHADER_STAGE_FRAGMENT_BIT;
      ci.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
      ci.codeSize = code.size();
      ci.pCode = code.data();
      ci.pName = "main";
      ci.setLayoutCount = 4;
      ci.pSetLayouts = layouts;
      if (quick) {
        // ps5_ss_quick: our driver's private "no optimisation" bit for
        // shader objects (patch level p3g; other drivers ignore the bit).
        ci.flags |= VkShaderCreateFlagsEXT(0x20000000u);
      }
      if (bin_on) {
        key = xps360_ss_impl::Fnv(code.data(), code.size(), bin_salt);
        const uint64_t extra[4] = {uint64_t(ci.stage) |
                                       (quick ? uint64_t(1) << 40 : 0),
                                   uint64_t(ci.nextStage),
                                   uint64_t(textures), uint64_t(samplers)};
        key = xps360_ss_impl::Fnv(extra, sizeof(extra), key);
        size_t bin_size = 0;
        if (void* bin = xps360_ss_impl::BinLoad(key, bin_size)) {
          VkShaderCreateInfoEXT bci = ci;
          bci.codeType = VK_SHADER_CODE_TYPE_BINARY_EXT;
          bci.codeSize = bin_size;
          bci.pCode = bin;
          if (create(device, 1, &bci, nullptr, &shader) == VK_SUCCESS &&
              shader != VK_NULL_HANDLE) {
            from_binary = true;
          } else {
            shader = VK_NULL_HANDLE;
            xps360_ss_impl::BinDrop(key);
          }
          std::free(bin);
        }
      }
      if (!from_binary) {
        const VkResult result = create(device, 1, &ci, nullptr, &shader);
        ok = result == VK_SUCCESS && shader != VK_NULL_HANDLE;
        store_binary = ok && bin_on;
      }
    }
    const uint64_t t2 = xps360_ss_impl::NowNs();
    const uint32_t kind = stage->pixel;
    if (!ok) {
      a_failed.fetch_add(1, std::memory_order_relaxed);
      stage->state.store(Xps360SsStage::kFailed, std::memory_order_release);
      XELOGW("XPS360 ss stage FAILED: {} {:016X} modification {:016X} ({} "
             "bytes of SPIR-V)",
             kind ? "PS" : "VS", stage->ucode_hash, stage->modification,
             code.size());
      return;
    }
    stage->shader.store(shader, std::memory_order_release);
    stage->state.store(Xps360SsStage::kReady, std::memory_order_release);
    if (store_binary) {
      // Round 2: after the stage is published - a draw waiting for it does
      // not wait for the file (and the driver time below is the compile).
      xps360_ss_impl::BinStore(get_binary, device, shader, key);
    }
    a_translate_ns.fetch_add(t1 - t0, std::memory_order_relaxed);
    a_spirv_bytes.fetch_add(code.size(), std::memory_order_relaxed);
    if (from_binary) {
      a_bin_hits.fetch_add(1, std::memory_order_relaxed);
    } else {
      const uint64_t ns = t2 - t1;
      a_compiled[kind].fetch_add(1, std::memory_order_relaxed);
      a_compile_ns[kind].fetch_add(ns, std::memory_order_relaxed);
      uint64_t worst = a_worst_ns[kind].load(std::memory_order_relaxed);
      while (ns > worst &&
             !a_worst_ns[kind].compare_exchange_weak(worst, ns)) {
      }
    }
    if (stage->origin == Xps360SsStage::kFromRadar) {
      a_radar_compiled.fetch_add(1, std::memory_order_relaxed);
      a_radar_ns.fetch_add(t2 - t0, std::memory_order_relaxed);
    }
    // Per-stage cost: the first 40 always, 600 with the probe, and every
    // slow one (>= 250 ms).
    const double driver_ms = double(t2 - t1) / 1e6;
    const uint32_t line_cap = probe ? 600u : 40u;
    if (driver_ms >= 250.0 ||
        a_stage_lines.load(std::memory_order_relaxed) < line_cap) {
      a_stage_lines.fetch_add(1, std::memory_order_relaxed);
      XELOGI("XPS360 ss stage: {} {:016X} modification {:016X}, {} bytes of "
             "SPIR-V, translate {:.2f} ms, driver {:.1f} ms ({}), {}",
             stage->origin == Xps360SsStage::kFixed ? "PS-less FS"
             : kind                                 ? "PS"
                                                    : "VS",
             stage->ucode_hash, stage->modification, code.size(),
             double(t1 - t0) / 1e6, driver_ms,
             from_binary ? "binary cache" : "compiled",
             stage->origin == Xps360SsStage::kFromRadar ? "radar, ahead"
             : stage->origin == Xps360SsStage::kFixed   ? "start"
                                                        : "a draw waits");
    }
  }

  std::unique_ptr<SpirvShaderTranslator> MakeTranslator() {
    std::unique_ptr<SpirvShaderTranslator> translator =
        cache->CreateTranslator();
    translator->Xps360SetFixedInterfaceLocations(true);
    return translator;
  }

  void DemandMain(uint32_t index) {
    // "Vulkan Pipeline" prefix: the pipeline-creation priority.
    xe::threading::set_name(fmt::format("Vulkan Pipeline SS {}", index));
    std::unique_ptr<SpirvShaderTranslator> translator = MakeTranslator();
    StringBuffer disasm;
    {
      std::lock_guard<std::mutex> lock(mutex);
      demand_threads.push_back(pthread_self());
      if (demand_priority != 700) {
        scePthreadSetprio(pthread_self(), demand_priority);
      }
    }
    for (;;) {
      Job job;
      bool low = false;
      {
        std::unique_lock<std::mutex> lock(mutex);
        demand_cond.wait(lock, [&] {
          return stop || !demand.empty() || !background.empty();
        });
        if (stop) {
          return;
        }
        if (demand.empty() && yield_on &&
            xps360_ss::pipelines_busy.load(std::memory_order_relaxed)) {
          // Round 3: background work waits for the real pipelines.
          lock.unlock();
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
          a_yield_ms.fetch_add(2, std::memory_order_relaxed);
          continue;
        }
        if (!demand.empty()) {
          job = std::move(demand.front());
          demand.pop_front();
        } else {
          job = std::move(background.front());
          background.pop_front();
          low = !boosted;
          if (low) {
            scePthreadSetprio(pthread_self(), radar_priority);
          }
        }
        job.stage->state.store(Xps360SsStage::kCompiling,
                               std::memory_order_release);
      }
      Compile(*translator, disasm, job.stage, job.ucode.data(),
              job.ucode.size(), job.fixed_mode);
      if (low) {
        std::lock_guard<std::mutex> lock(mutex);
        scePthreadSetprio(pthread_self(),
                          boosted ? boost_priority : demand_priority);
      }
    }
  }

  // Round 2: the next shader to compile ahead. Mutex held.
  bool RadarTake(Blob& out) {
    while (!radar_hot.empty()) {
      const uint64_t key = radar_hot.front();
      radar_hot.pop_front();
      auto it = radar_blobs.find(key);
      if (it != radar_blobs.end()) {
        out = std::move(it->second);
        radar_blobs.erase(it);
        return true;
      }
    }
    while (!radar_stack.empty()) {
      const uint64_t key = radar_stack.back();
      radar_stack.pop_back();
      auto it = radar_blobs.find(key);
      if (it != radar_blobs.end()) {
        out = std::move(it->second);
        radar_blobs.erase(it);
        return true;
      }
    }
    if (!radar_blobs.empty()) {
      auto it = std::prev(radar_blobs.end());
      out = std::move(it->second);
      radar_blobs.erase(it);
      return true;
    }
    return false;
  }

  // Round 2: the game loaded (is about to draw with) the shader |hash|.
  // Shaders stored next to it in the game's files belong to the same
  // material / level part and are far more likely to be drawn soon than the
  // average one (Halo 3: the 84 used of 1664 in one map sit in a few runs),
  // so the waiting ones around it go first. Mutex held.
  void RadarPromote(uint64_t hash) {
    auto known = radar_known.find(hash);
    if (known == radar_known.end() || !neighbours ||
        radar_hot.size() > 8192) {
      return;
    }
    const uint64_t key = known->second.order;
    const uint64_t file = key >> 40;
    auto at = radar_blobs.lower_bound(key);
    if (at != radar_blobs.end() && at->first == key) {
      radar_hot.push_front(key);
      ++n_promoted;
    }
    auto it = at;
    for (uint32_t i = 0; i < neighbours && it != radar_blobs.end(); ++it) {
      if (it->first == key) {
        continue;
      }
      if ((it->first >> 40) != file) {
        break;
      }
      radar_hot.push_back(it->first);
      ++n_promoted;
      ++i;
    }
    it = at;
    for (uint32_t i = 0; i < neighbours && it != radar_blobs.begin(); ++i) {
      --it;
      if ((it->first >> 40) != file) {
        break;
      }
      radar_hot.push_back(it->first);
      ++n_promoted;
    }
  }

  struct Pick {
    uint32_t mode, targets, centroid_all, scale_native, msaa;
    bool prior;
  };

  // One pixel shader the radar found: analysed, then compiled ahead in the
  // variant(s) it will most likely be drawn in.
  //  - With its container header (round 2): param gen (on/off, position),
  //    the dynamic register count and the centroid pattern are the values
  //    the game's D3D writes when it binds the shader - exact (Halo 3 replay:
  //    209 of 209 first draws).
  //  - Depth/stencil mode, colour targets bound and MSAA are the draw's:
  //    taken from the draws seen so far of shaders writing the same colour
  //    targets; before 4 such draws, the prior: float24 mode when the game
  //    has shown a float depth buffer, every written target bound, no MSAA.
  void RadarBlob(SpirvShaderTranslator& translator, StringBuffer& disasm,
                 Blob& blob) {
    const size_t dwords = blob.ucode_be.size() / 4;
    std::vector<uint32_t> ucode(dwords);
    for (size_t i = 0; i < dwords; ++i) {
      const uint8_t* p = blob.ucode_be.data() + i * 4;
      ucode[i] = (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) |
                 (uint32_t(p[2]) << 8) | uint32_t(p[3]);
    }
    Known header = {};
    {
      std::lock_guard<std::mutex> lock(mutex);
      auto known = radar_known.find(blob.hash);
      if (known != radar_known.end()) {
        header = known->second;
      }
    }
    if (header.drawn) {
      // The game drew it meanwhile: its real variant exists (or is being
      // compiled for the draw); a guess is of no use any more.
      a_radar_drawn_skips.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    const bool with_header = headers && header.has_header;
    reg::SQ_PROGRAM_CNTL program_cntl = {};
    reg::SQ_CONTEXT_MISC context_misc = {};
    reg::SQ_INTERPOLATOR_CNTL interpolator_cntl = {};
    program_cntl.value = header.program_cntl;
    context_misc.value = header.context_misc;
    interpolator_cntl.value = header.interpolator_cntl;
    uint32_t own_mask = 0, writes_targets = 0, dynamic_registers = 0,
             param_gen_pos = UINT32_MAX;
    bool writes_depth = false, usable = true;
    {
      VulkanShader probe_shader(vd, xenos::ShaderType::kPixel, blob.hash,
                                ucode.data(), dwords, std::endian::native);
      probe_shader.AnalyzeUcode(disasm);
      if (!probe_shader.vertex_bindings().empty() ||
          probe_shader.memexport_eM_written()) {
        a_radar_not_ps.fetch_add(1, std::memory_order_relaxed);
        usable = false;
      } else if (probe_shader.uses_register_dynamic_addressing() &&
                 !with_header) {
        // Its register count (a modification bit) comes from SQ_PROGRAM_CNTL
        // at the draw.
        a_radar_unpredictable.fetch_add(1, std::memory_order_relaxed);
        usable = false;
      } else {
        if (with_header) {
          // The same two calls as the draw's, on the header's values.
          dynamic_registers = probe_shader.GetDynamicAddressableRegisterCount(
              program_cntl.ps_num_reg);
          own_mask = probe_shader.GetInterpolatorInputMask(
              program_cntl, context_misc, param_gen_pos);
        } else {
          const uint32_t count =
              std::min(uint32_t(xenos::kMaxInterpolators),
                       probe_shader.register_static_address_bound());
          own_mask = (uint32_t(1) << count) - 1;
        }
        writes_targets = probe_shader.writes_color_targets();
        writes_depth = probe_shader.writes_depth();
      }
    }
    std::vector<Pick> picked;
    {
      std::lock_guard<std::mutex> lock(mutex);
      auto known = radar_known.find(blob.hash);
      if (known != radar_known.end()) {
        known->second.state = usable ? 1 : 2;
      }
      if (!usable) {
        return;
      }
      // Templates of shaders writing the same targets, most used first.
      std::vector<const Template*> same;
      uint64_t same_total = 0;
      for (const Template& t : templates) {
        if (t.by_writes[writes_targets & 15]) {
          same.push_back(&t);
          same_total += t.by_writes[writes_targets & 15];
        }
      }
      const uint32_t w = writes_targets & 15;
      std::sort(same.begin(), same.end(),
                [w](const Template* a, const Template* b) {
                  return a->by_writes[w] > b->by_writes[w];
                });
      if (same_total >= 4 || !blind) {
        if (same_total < 4) {
          // Round-1 way (ps5_ss_radar_blind off): the most used templates.
          same.clear();
          for (const Template& t : templates) {
            same.push_back(&t);
          }
          std::sort(same.begin(), same.end(),
                    [](const Template* a, const Template* b) {
                      return a->count > b->count;
                    });
        }
        for (const Template* t : same) {
          if (picked.size() >= radar_variants) {
            break;
          }
          picked.push_back(Pick{t->mode, t->targets, t->centroid_all,
                                t->scale_native, t->msaa, false});
        }
      }
      if (blind && picked.size() < radar_variants) {
        Pick prior = {a_float_depth_seen.load(std::memory_order_relaxed)
                          ? float24_mode
                          : uint32_t(DSMode::kNoModifiers),
                      15, 0, 0, uint32_t(xenos::MsaaSamples::k1X), true};
        if (msaa_prior) {
          // Round 3: the MSAA mode of the most used template so far.
          uint64_t most = 0;
          for (const Template& t : templates) {
            if (t.count > most) {
              most = t.count;
              prior.msaa = t.msaa;
            }
          }
        }
        bool have = false;
        for (const Pick& p : picked) {
          have = have || (p.mode == prior.mode &&
                          (p.targets & w) == (prior.targets & w) &&
                          p.msaa == prior.msaa && !p.scale_native);
        }
        if (!have) {
          picked.push_back(prior);
        }
      }
    }
    for (const Pick& t : picked) {
      Modification m(
          translator.GetDefaultPixelShaderModification(dynamic_registers));
      m.pixel.interpolator_mask = own_mask;
      uint32_t centroid_all = t.centroid_all;
      if (with_header) {
        centroid_all = ~xenos::GetInterpolatorSamplingPattern(
                           xenos::MsaaSamples(t.msaa),
                           context_misc.sc_sample_cntl,
                           interpolator_cntl.sampling_pattern) &
                       ((uint32_t(1) << xenos::kMaxInterpolators) - 1);
      }
      m.pixel.interpolators_centroid = own_mask & centroid_all;
      if (param_gen_pos < xenos::kMaxInterpolators) {
        // Point lists (the third bit) never come here: they keep the
        // pipeline path (geometry shader).
        m.pixel.param_gen_enable = 1;
        m.pixel.param_gen_interpolator = param_gen_pos;
        m.pixel.param_gen_point = 0;
      }
      DSMode mode = DSMode(t.mode);
      if (writes_depth) {
        // The shader polygon offset is never applied to a shader that writes
        // depth itself (apply_host_depth_polygon_offset).
        if (mode == DSMode::kPolygonOffset) {
          mode = DSMode::kNoModifiers;
        } else if (mode == DSMode::kFloat24TruncatingPolygonOffset) {
          mode = DSMode::kFloat24Truncating;
        } else if (mode == DSMode::kFloat24RoundingPolygonOffset) {
          mode = DSMode::kFloat24Rounding;
        }
      }
      m.pixel.depth_stencil_mode = mode;
      m.pixel.rt0_blend_rgb_factor_for_premult = xenos::BlendFactor::kOne;
      m.pixel.rt0_blend_a_factor_for_premult = xenos::BlendFactor::kOne;
      m.pixel.color_targets_used = writes_targets & t.targets;
      m.pixel.resolution_scale_native = t.scale_native;
      Xps360SsStage* stage;
      {
        std::lock_guard<std::mutex> lock(mutex);
        if (stop) {
          return;
        }
        if (a_radar_compiled.load(std::memory_order_relaxed) >= radar_max) {
          a_radar_dropped.fetch_add(1, std::memory_order_relaxed);
          return;
        }
        auto known = radar_known.find(blob.hash);
        if (known != radar_known.end() && known->second.drawn) {
          a_radar_drawn_skips.fetch_add(1, std::memory_order_relaxed);
          return;
        }
        bool created = false;
        stage = FindOrCreate(1, Key{blob.hash, m.value},
                             Xps360SsStage::kFromRadar, &created);
        if (!created) {
          continue;
        }
        stage->state.store(Xps360SsStage::kCompiling,
                           std::memory_order_release);
        stage->worker.store(uint64_t(reinterpret_cast<uintptr_t>(
                                pthread_self())),
                            std::memory_order_release);
      }
      (t.prior ? a_radar_prior : a_radar_learned)
          .fetch_add(1, std::memory_order_relaxed);
      Compile(translator, disasm, stage, ucode.data(), dwords, 0);
      stage->worker.store(0, std::memory_order_release);
      // A draw may have raised this thread while it waited for the stage.
      scePthreadSetprio(pthread_self(), radar_priority);
      std::lock_guard<std::mutex> lock(mutex);
      auto known = radar_known.find(blob.hash);
      if (known != radar_known.end() && known->second.compiled < 255) {
        ++known->second.compiled;
      }
    }
  }

  void RadarMain(uint32_t index) {
    xe::threading::set_name(fmt::format("XPS360 SS radar compile {}", index));
    scePthreadSetprio(pthread_self(), radar_priority);
    std::unique_ptr<SpirvShaderTranslator> translator = MakeTranslator();
    StringBuffer disasm;
    for (;;) {
      Blob blob;
      // Round 3: no compile-ahead while the real pipelines are being built.
      while (yield_on && !a_stop.load(std::memory_order_relaxed) &&
             xps360_ss::pipelines_busy.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        a_yield_ms.fetch_add(2, std::memory_order_relaxed);
      }
      {
        std::unique_lock<std::mutex> lock(mutex);
        // Round 1 (ps5_ss_radar_blind off): nothing is compiled ahead before
        // a few real draws have shown which variants this game uses.
        radar_cond.wait(lock, [&] {
          return stop ||
                 (!radar_blobs.empty() && (blind || template_total >= 4));
        });
        if (stop) {
          return;
        }
        if (!RadarTake(blob)) {
          continue;
        }
      }
      RadarBlob(*translator, disasm, blob);
    }
  }

  // Scan thread (kernel/xps360_ss_radar.inc). |ucode_be| null: only the
  // header of a shader handed over before.
  void RadarFound(const uint8_t* ucode_be, uint32_t size, uint64_t hash,
                  uint32_t reader, const xps360_ss::BlobInfo* info) {
    const uint32_t reader_index =
        reader == xps360_ss::kReaderContainer    ? 0
        : reader == xps360_ss::kReaderHeaderless ? 1
                                                 : 2;
    std::lock_guard<std::mutex> lock(mutex);
    if (stop) {
      return;
    }
    auto known = radar_known.find(hash);
    if (known != radar_known.end()) {
      if (info && info->has_header && !known->second.has_header) {
        known->second.has_header = 1;
        known->second.program_cntl = info->program_cntl;
        known->second.context_misc = info->context_misc;
        known->second.interpolator_cntl = info->interpolator_cntl;
        a_radar_headers.fetch_add(1, std::memory_order_relaxed);
        a_radar_header_updates.fetch_add(1, std::memory_order_relaxed);
      }
      return;
    }
    if (!ucode_be || !size || (size & 3)) {
      return;
    }
    Known entry = {};
    entry.reader = uint8_t(reader_index);
    uint64_t order = info ? info->order : 0;
    if (info && info->has_header) {
      entry.has_header = 1;
      entry.program_cntl = info->program_cntl;
      entry.context_misc = info->context_misc;
      entry.interpolator_cntl = info->interpolator_cntl;
      a_radar_headers.fetch_add(1, std::memory_order_relaxed);
    }
    a_radar_blobs.fetch_add(1, std::memory_order_relaxed);
    a_radar_by_reader[reader_index].fetch_add(1, std::memory_order_relaxed);
    if (radar_blobs.size() >= 20000) {
      radar_known.emplace(hash, entry);
      a_radar_dropped.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    while (radar_blobs.count(order)) {
      ++order;  // two shaders at one place (packed archives): next free key
    }
    entry.order = order;
    radar_known.emplace(hash, entry);
    Blob blob;
    blob.hash = hash;
    blob.ucode_be.assign(ucode_be, ucode_be + size);
    blob.reader = uint8_t(reader_index);
    radar_blobs.emplace(order, std::move(blob));
    radar_stack.push_back(order);
    radar_cond.notify_one();
  }
  static void RadarSink(const uint8_t* ucode_be, uint32_t size, uint64_t hash,
                        uint32_t reader, const xps360_ss::BlobInfo* info) {
    if (Xps360SsState* s =
            xps360_ss_impl::g_radar_state.load(std::memory_order_acquire)) {
      s->RadarFound(ucode_be, size, hash, reader, info);
    }
  }

  // Round 2 (ps5_ss_wait_boost): a submission waits for these stages - their
  // queued jobs go to the front and the compile threads above the other
  // compile work until Xps360SsUrgentEnd.
  std::vector<pthread_t> demand_threads;
  bool wait_boost = false, boosted = false;
  int boost_priority = 690;
  void Urgent(const Xps360SsStage* vertex, const Xps360SsStage* fragment) {
    std::lock_guard<std::mutex> lock(mutex);
    for (const Xps360SsStage* stage : {fragment, vertex}) {
      if (!stage ||
          stage->state.load(std::memory_order_acquire) !=
              Xps360SsStage::kQueued) {
        continue;
      }
      bool moved = false;
      for (auto it = demand.begin(); it != demand.end(); ++it) {
        if (it->stage == stage) {
          if (it != demand.begin()) {
            Job job = std::move(*it);
            demand.erase(it);
            demand.push_front(std::move(job));
          }
          moved = true;
          break;
        }
      }
      for (auto it = background.begin(); !moved && it != background.end();
           ++it) {
        if (it->stage == stage) {
          Job job = std::move(*it);
          background.erase(it);
          demand.push_front(std::move(job));
          demand_cond.notify_all();
          break;
        }
      }
    }
    // Also lifts a thread that compiles one of them as background work.
    if (!boosted) {
      boosted = true;
      for (pthread_t thread : demand_threads) {
        scePthreadSetprio(thread,
                          wait_boost ? boost_priority : demand_priority);
      }
    }
  }
  void UrgentEnd() {
    std::lock_guard<std::mutex> lock(mutex);
    if (boosted) {
      boosted = false;
      for (pthread_t thread : demand_threads) {
        scePthreadSetprio(thread, demand_priority);
      }
    }
  }
};

// xps360_ss.h: called by the draw side (Xps360SsAwait).
void Xps360SsUrgent(const Xps360SsStage* vertex,
                    const Xps360SsStage* fragment) {
  if (VulkanPipelineCache::Xps360SsState* s =
          xps360_ss_impl::g_state.load(std::memory_order_acquire)) {
    s->Urgent(vertex, fragment);
  }
}
void Xps360SsUrgentEnd() {
  if (VulkanPipelineCache::Xps360SsState* s =
          xps360_ss_impl::g_state.load(std::memory_order_acquire)) {
    s->UrgentEnd();
  }
}

void VulkanPipelineCache::Xps360SsInit(bool bindless_all) {
  const bool direct_only = !cvars::ps5_speedshader &&
                           (cvars::ps5_direct_shaders || cvars::ps5_direct_verify);
  if ((!cvars::ps5_speedshader && !direct_only) || xps360_ss_) {
    return;
  }
  const ui::vulkan::VulkanDevice* vd = command_processor_.GetVulkanDevice();
  const bool host_rt = render_target_cache_.GetPath() ==
                       RenderTargetCache::Path::kHostRenderTargets;
  if (!vd->xps360_shader_object_ || !host_rt || bindless_all ||
      !g_xps360_uber_fn.vkCmdBindShadersEXT) {
    XELOGW("XPS360 ss: off - shader objects {}, host render targets {}, "
           "bindless pixel textures {}, dynamic-state functions {}",
           vd->xps360_shader_object_, host_rt, bindless_all,
           g_xps360_uber_fn.vkCmdBindShadersEXT != nullptr);
    return;
  }
  const auto& ifn = vd->vulkan_instance()->functions();
  auto s = std::make_unique<Xps360SsState>();
  s->cache = this;
  s->vd = vd;
  s->device = vd->device();
  s->create = reinterpret_cast<PFN_vkCreateShadersEXT>(
      ifn.vkGetDeviceProcAddr(s->device, "vkCreateShadersEXT"));
  s->destroy = reinterpret_cast<PFN_vkDestroyShaderEXT>(
      ifn.vkGetDeviceProcAddr(s->device, "vkDestroyShaderEXT"));
  s->get_binary = reinterpret_cast<PFN_vkGetShaderBinaryDataEXT>(
      ifn.vkGetDeviceProcAddr(s->device, "vkGetShaderBinaryDataEXT"));
  if (!s->create || !s->destroy) {
    XELOGW("XPS360 ss: off - no vkCreateShadersEXT");
    return;
  }
  s->draws = cvars::ps5_ss_draws || direct_only;
  s->psless = cvars::ps5_ss_psless;
  s->force = cvars::ps5_ss_force && s->draws && !direct_only;
  s->radar = cvars::ps5_ss_radar && !direct_only;
  s->direct_only = direct_only;
  s->strict = cvars::ps5_ss_iface_strict;
  s->probe = cvars::ps5_ss_probe;
  s->refuse_mask = cvars::ps5_ss_refuse;
  s->radar_variants = std::clamp(cvars::ps5_ss_radar_variants, 1u, 4u);
  s->radar_max = cvars::ps5_ss_radar_max;
  s->radar_priority = std::clamp(cvars::ps5_ss_radar_priority, 256, 767);
  s->headers = cvars::ps5_ss_radar_headers;
  s->blind = cvars::ps5_ss_radar_blind;
  s->neighbours = std::min(cvars::ps5_ss_radar_neighbours, 64u);
  s->quick = cvars::ps5_ss_quick;
  s->demand_priority = std::clamp(cvars::ps5_ss_priority, 256, 767);
  s->wait_boost = cvars::ps5_ss_wait_boost;
  // Quick stage objects win the race against a quick pipeline often enough;
  // optimised ones do not (round 1), so they are only used when reused.
  s->take_mode = std::min(cvars::ps5_ss_take, 3u);
  s->yield_on = cvars::ps5_ss_yield;
  s->msaa_prior = cvars::ps5_ss_radar_msaa_prior;
  xps360_ss::radar_sweep_archives.store(cvars::ps5_ss_radar_sweep_archives,
                                        std::memory_order_relaxed);
  s->boost_priority = std::clamp(cvars::ps5_ss_boost_priority, 256, 767);
  // Round 3: bindings handed over only where a draw can be late-bound.
  s->bindings_on = cvars::ps5_ss_bindings;
  if (cvars::depth_float24_convert_in_pixel_shader) {
    s->float24_mode =
        uint32_t(cvars::depth_float24_round
                     ? SpirvShaderTranslator::Modification::DepthStencilMode::
                           kFloat24Rounding
                     : SpirvShaderTranslator::Modification::DepthStencilMode::
                           kFloat24Truncating);
  }
  if (cvars::ps5_ss_binary_cache && s->get_binary &&
      ifn.vkGetPhysicalDeviceProperties2) {
    // The driver's identity: its binaries are only good for the same build.
    VkPhysicalDeviceShaderObjectPropertiesEXT sop = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 p2 = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &sop;
    ifn.vkGetPhysicalDeviceProperties2(vd->physical_device(), &p2);
    uint64_t h = xps360_ss_impl::Fnv(sop.shaderBinaryUUID, VK_UUID_SIZE);
    h = xps360_ss_impl::Fnv(&sop.shaderBinaryVersion,
                            sizeof(sop.shaderBinaryVersion), h);
    h = xps360_ss_impl::Fnv(p2.properties.pipelineCacheUUID, VK_UUID_SIZE, h);
    h = xps360_ss_impl::Fnv(&p2.properties.driverVersion,
                            sizeof(p2.properties.driverVersion), h);
    const uint64_t version = 1;
    s->bin_salt = xps360_ss_impl::Fnv(&version, sizeof(version), h);
    mkdir("/data/xps360/cache", 0777);
    mkdir(xps360_ss_impl::kBinDir, 0777);
    s->bin_on = true;
  }
  Xps360SsState* raw = s.release();
  xps360_ss_ = raw;
  xps360_ss_impl::g_state.store(raw, std::memory_order_release);
  xps360_ss_draws_ = raw->draws;
  xps360_ss_force_ = raw->force;
  xps360_ss_bindings_ = raw->bindings_on;
  xps360_ss::bindings_check.store(raw->bindings_on,
                                  std::memory_order_relaxed);
  if (raw->draws && raw->psless) {
    using DSMode = SpirvShaderTranslator::Modification::DepthStencilMode;
    static const DSMode kModes[3] = {DSMode::kNoModifiers,
                                     DSMode::kFloat24Truncating,
                                     DSMode::kFloat24Rounding};
    std::lock_guard<std::mutex> lock(raw->mutex);
    for (uint32_t i = 0; i < 3; ++i) {
      bool created = false;
      // Hash 0 can't be a guest shader's; the mode makes the key.
      raw->fixed[i] = raw->FindOrCreate(
          1, Xps360SsState::Key{0, uint64_t(kModes[i]) | (uint64_t(1) << 63)},
          Xps360SsStage::kFixed, &created);
      raw->demand.push_back(
          Xps360SsState::Job{raw->fixed[i], {}, uint32_t(kModes[i])});
    }
  }
  // dt-b direct-only: one thread for the three fixed PS-less objects.
  const int demand_threads =
      raw->direct_only ? 1
                       : raw->draws ? std::clamp(cvars::ps5_ss_threads, 1, 8) : 0;
  const int radar_threads =
      raw->radar ? std::clamp(cvars::ps5_ss_radar_threads, 0, 4) : 0;
  for (int i = 0; i < demand_threads; ++i) {
    raw->threads.emplace_back([raw, i] { raw->DemandMain(uint32_t(i)); });
  }
  for (int i = 0; i < radar_threads; ++i) {
    raw->threads.emplace_back([raw, i] { raw->RadarMain(uint32_t(i)); });
  }
  uint32_t readers = 0;
  if (raw->radar) {
    readers = (cvars::ps5_ss_radar_container ? xps360_ss::kReaderContainer
                                             : 0) |
              (cvars::ps5_ss_radar_headerless ? xps360_ss::kReaderHeaderless
                                              : 0) |
              (cvars::ps5_ss_radar_deflate ? xps360_ss::kReaderDeflate : 0);
    xps360_ss_impl::g_radar_state.store(raw, std::memory_order_release);
    xps360_ss::radar_priority.store(raw->radar_priority,
                                    std::memory_order_relaxed);
    xps360_ss::radar_scan_cap_bytes.store(
        uint64_t(cvars::ps5_ss_radar_scan_mb) << 20,
        std::memory_order_relaxed);
    xps360_ss::radar_deflate_cap_bytes.store(
        uint64_t(cvars::ps5_ss_radar_deflate_mb) << 20,
        std::memory_order_relaxed);
    xps360_ss::radar_pair.store(raw->headers && cvars::ps5_ss_radar_pair,
                                std::memory_order_relaxed);
    xps360_ss::radar_sweep_cap_bytes.store(
        uint64_t(cvars::ps5_ss_radar_sweep_mb) << 20,
        std::memory_order_relaxed);
    xps360_ss::blob_sink.store(&Xps360SsState::RadarSink,
                               std::memory_order_release);
    xps360_ss::radar_stop.store(false, std::memory_order_relaxed);
    xps360_ss::radar_readers.store(readers, std::memory_order_release);
  }
  if (raw->direct_only) {
    XELOGI("XPS360 ss: direct-only store for the direct translator (dt-b) - "
           "ps5_speedshader is off: no SPIR-V stage objects of game shaders, "
           "no radar; a late-bound draw takes the stage-object path only when "
           "the direct translator made all its stages");
  }
  XELOGI("XPS360 ss: on - stage-object draws {} ({} compile threads, PS-less "
         "{}, forced {}, strict interface {}, refuse mask {:X}), binary "
         "cache {}, radar {} (readers: container {}, headerless {}, deflate "
         "{}; {} compile-ahead threads at priority {}, {} variant(s) a "
         "shader, at most {} a launch, scan cap {} MiB), late bind {}",
         raw->draws ? "on" : "off", demand_threads, raw->psless, raw->force,
         raw->strict, raw->refuse_mask, raw->bin_on ? "on" : "off",
         raw->radar ? "on" : "off",
         (readers & xps360_ss::kReaderContainer) != 0,
         (readers & xps360_ss::kReaderHeaderless) != 0,
         (readers & xps360_ss::kReaderDeflate) != 0, radar_threads,
         raw->radar_priority, raw->radar_variants, raw->radar_max,
         cvars::ps5_ss_radar_scan_mb, "needed for the draws (ps5_late_bind)");
  XELOGI("XPS360 ss round 2: container headers {} (detached pairing {}), "
         "compile ahead before the first draws {} (float24 depth mode of "
         "this host {}), neighbours of a loaded shader first {}, quick "
         "stage objects {} (needs driver p3g), compile threads at priority "
         "{}, {} while a submission waits",
         raw->headers, raw->headers && cvars::ps5_ss_radar_pair, raw->blind,
         raw->float24_mode, raw->neighbours, raw->quick,
         raw->demand_priority,
         raw->wait_boost ? raw->boost_priority : raw->demand_priority);
  XELOGI("XPS360 ss round 3: stand back while real pipelines build {} "
         "(ps5_ss_yield), take mode {}, prior variant with the game's usual "
         "MSAA {}, small archives swept whole {}",
         raw->yield_on, raw->take_mode, raw->msaa_prior,
         cvars::ps5_ss_radar_sweep_archives);
  if (raw->bindings_on) {
    XELOGI("XPS360 ss round 3: bindings handed over - a shader a stage thread "
           "has translated is not translated on the GPU thread for a "
           "late-bound draw (its pipeline's creation thread does it); every "
           "later translation is checked against them");
  }
}

bool VulkanPipelineCache::Xps360SsBindingsFor(VulkanShader* shader) {
  Xps360SsState& s = *xps360_ss_;
  const uint32_t kind = shader->type() == xenos::ShaderType::kPixel ? 1 : 0;
  if (s.bindings_adopted.count(shader)) {
    // Another modification of a shader handed over before: its bindings and
    // layout ids are complete.
    ++s.n_bind_again[kind];
    return true;
  }
  if (shader->bindings_ready()) {
    // A real translation published them; it sets up the layout ids itself
    // (maybe not yet): as before.
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(s.bindings_mutex);
    auto it = s.bindings[kind].find(shader->ucode_data_hash());
    if (it == s.bindings[kind].end()) {
      ++s.n_bind_none[kind];
      return false;
    }
    if (!shader->Xps360AdoptBindings(it->second.textures, it->second.samplers,
                                     it->second.used_texture_mask)) {
      // A translation of this shader is publishing its bindings right now.
      ++s.n_bind_lost;
      return false;
    }
  }
  // Nobody has translated this shader yet (the adoption won), so nobody has
  // set up its layout ids either: done here, complete before the draw goes on.
  Xps360BindingLayoutSetup(*shader);
  s.bindings_adopted.insert(shader);
  ++s.n_bind_adopted[kind];
  return true;
}

void VulkanPipelineCache::Xps360SsShutdown() {
  Xps360SsState* s = xps360_ss_;
  if (!s) {
    return;
  }
  // The scan thread first: it calls into this state.
  xps360_ss::radar_readers.store(0, std::memory_order_release);
  xps360_ss::blob_sink.store(nullptr, std::memory_order_release);
  xps360_ss::radar_stop.store(true, std::memory_order_release);
  for (int i = 0; i < 3000 && xps360_ss::radar_thread_alive.load(
                                  std::memory_order_acquire);
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  xps360_ss_impl::g_radar_state.store(nullptr, std::memory_order_release);
  xps360_ss_impl::g_state.store(nullptr, std::memory_order_release);
  Xps360SsLog(0, true);
  {
    std::lock_guard<std::mutex> lock(s->mutex);
    s->stop = true;
    s->a_stop.store(true, std::memory_order_relaxed);
  }
  s->demand_cond.notify_all();
  s->radar_cond.notify_all();
  for (std::thread& thread : s->threads) {
    if (thread.joinable()) {
      thread.join();
    }
  }
  for (auto& map : s->stages) {
    for (auto& pair : map) {
      const VkShaderEXT shader =
          pair.second->shader.load(std::memory_order_acquire);
      if (shader != VK_NULL_HANDLE) {
        s->destroy(s->device, shader, nullptr);
      }
    }
  }
  xps360_ss_ = nullptr;
  xps360_ss_draws_ = false;
  xps360_ss_force_ = false;
  xps360_ss_bindings_ = false;
  xps360_ss::bindings_check.store(false, std::memory_order_relaxed);
  delete s;
}

uint32_t VulkanPipelineCache::Xps360SsPrepare(
    VulkanShader::VulkanTranslation* vertex_translation,
    VulkanShader::VulkanTranslation* pixel_translation, Pipeline* pipeline,
    Shader::HostVertexShaderType host_vertex_shader_type, bool memexport,
    bool occlusion_report, Xps360SsBind& bind) {
  using namespace xps360_ss_impl;
  using Modification = SpirvShaderTranslator::Modification;
  using DSMode = SpirvShaderTranslator::Modification::DepthStencilMode;
  Xps360SsState& s = *xps360_ss_;
  auto refuse = [&s, this, pipeline](uint32_t reason) {
    ++s.n_refused[reason];
    // dt-d: why the draw goes to its pipeline (kDirect: noted below with
    // its stages).
    if (xps360_dtd_ && reason != kDirect) {
      Xps360DtdNoteWait(reason, nullptr, nullptr, pipeline);
    }
    return reason;
  };
  std::memset(static_cast<void*>(&bind), 0, sizeof(bind));
  if (!last_pipeline_ || &last_pipeline_->second != pipeline) {
    return refuse(kState);
  }
  const PipelineDescription& d = last_pipeline_->first;
  // dt-j (ps5_direct_tess): a tessellated draw goes through stage objects
  // when the store is direct-only (no SPIR-V stage object can be a domain
  // shader) and Edge's fixed host VS + hull shader exist as stage objects:
  // the guest VS is the direct domain shader in the TES slot.
  const bool tess =
      Shader::IsHostVertexShaderTypeDomain(host_vertex_shader_type) ||
      d.tessellation_mode != PipelineTessellationMode::kNone;
  VkShaderEXT tess_vs = VK_NULL_HANDLE, tess_tcs = VK_NULL_HANDLE;
  uint32_t tess_cps = 0;
  if (tess) {
    if (!cvars::ps5_direct_tess || !xps360_dtd_) {
      return refuse(kTessellation);
    }
    if (!s.direct_only ||
        !Shader::IsHostVertexShaderTypeDomain(host_vertex_shader_type) ||
        d.tessellation_mode == PipelineTessellationMode::kNone ||
        !Xps360DtjFixedStages(uint32_t(d.tessellation_mode),
                              uint32_t(d.tessellation_patch), &tess_vs,
                              &tess_tcs, &tess_cps)) {
      return refuse(kTessNotReady);
    }
  }
  // dt-e: point sprites expanded in the vertex shader (ps5_points_in_vs,
  // Edge's kPointListAsTriangleStrip: no geometry shader, a triangle strip
  // with restart from Edge's own index buffer) are plain stage-object draws
  // with ps5_direct_points; the direct translator has that VS head (W6).
  // Rectangle / quad lists and wide lines keep their pipeline: Edge expands
  // them with a geometry shader, and separately compiled VS + GS stage
  // objects draw them wrong on the PS5 driver (5z / 6e / 6s).
  const bool points_vs =
      host_vertex_shader_type ==
          Shader::HostVertexShaderType::kPointListAsTriangleStrip &&
      d.geometry_shader == PipelineGeometryShader::kNone;
  if (points_vs && !cvars::ps5_direct_points) {
    return refuse(kGeomPoints);
  }
  // dt-g: rectangle lists expanded in the VS (ps5_rects_in_vs, Edge's
  // kRectangleListAsTriangleStrip: no geometry shader, a triangle strip with
  // restart from Edge's own index buffer, as the points above) are plain
  // stage-object draws; the direct translator refuses the VS (no rect head),
  // so with ps5_direct_mixed its SPIR-V vertex stage object pairs with the
  // direct pixel stage.
  const bool rects_vs =
      cvars::ps5_rects_in_vs &&
      host_vertex_shader_type ==
          Shader::HostVertexShaderType::kRectangleListAsTriangleStrip &&
      d.geometry_shader == PipelineGeometryShader::kNone;
  // dt-k: wide lines expanded in the VS (ps5_lines_in_vs: Edge's line GS
  // done in the vertex shader, Edge's builtin two-triangle strip) - plain
  // stage-object draws; the direct translator takes the VS with
  // ps5_direct_lines (else a SPIR-V vertex stage object, ps5_direct_mixed).
  const bool lines_vs =
      cvars::ps5_lines_in_vs &&
      host_vertex_shader_type ==
          Shader::HostVertexShaderType::kLineListAsTriangleStrip &&
      d.geometry_shader == PipelineGeometryShader::kNone;
  if ((host_vertex_shader_type != Shader::HostVertexShaderType::kVertex &&
       !points_vs && !rects_vs && !lines_vs && !tess) ||
      d.geometry_shader != PipelineGeometryShader::kNone) {
    switch (d.geometry_shader) {
      case PipelineGeometryShader::kRectangleList:
        return refuse(kGeomRect);
      case PipelineGeometryShader::kQuadList:
        return refuse(kGeomQuad);
      case PipelineGeometryShader::kLineList:
        return refuse(kGeomLine);
      case PipelineGeometryShader::kPointList:
        // dt-f: point sprites through the point geometry shader (the
        // primitive processor did not expand them in the VS).
        return refuse(kGeomPointsGs);
      default:
        return refuse(kGeometry);
    }
  }
  // dt-e: a draw inside an occlusion query whose samples the host query
  // counts (no ZPD Total counter in its PS, no VIZ survey) is an ordinary
  // draw: binding stage objects inside an active query is plain Vulkan, the
  // query is begun / ended around it by Edge as for a pipeline draw.
  if (d.viz_survey) {
    return refuse(cvars::ps5_direct_query ? kQueryViz : kQuery);
  }
  if (d.zpd_total) {
    return refuse(cvars::ps5_direct_query ? kQueryZpd : kQuery);
  }
  if (occlusion_report && !cvars::ps5_direct_query) {
    return refuse(kQuery);
  }
  // dt-c: a memory-export draw may go direct (ps5_direct_memexport, W7); its
  // memexport stages are made by the direct translator only, never compiled
  // from SPIR-V by this store (below). Off: refused as before.
  if (memexport && !(xps360_dtd_ && cvars::ps5_direct_memexport &&
                     cvars::ps5_direct_memexport_unsafe)) {  // h4 crash gate
    return refuse(kMemexport);
  }
  if (!pixel_translation && !s.psless) {
    return refuse(kPsless);
  }
  // Every other field of the description becomes dynamic state (the same
  // mapping as CreateVulkanPipeline) or is refused there.
  bind.state.tess_allowed = tess ? 1 : 0;  // dt-j: patch lists mapped
  if (!Xps360UberFillState(bind.state) || bind.state.geometry_type) {
    return refuse(kState);
  }
  if (tess) {
    // dt-j: Edge's fixed stages, replayed by Xps360UberExecute (the stage's
    // object goes to the TES slot).
    bind.state.tess_vertex_shader = tess_vs;
    bind.state.tess_control_shader = tess_tcs;
    bind.state.patch_control_points = tess_cps;
  }

  VulkanShader& vertex_shader =
      static_cast<VulkanShader&>(vertex_translation->shader());
  Modification vertex_modification(vertex_translation->modification());
  const uint32_t pair_mask = vertex_modification.vertex.interpolator_mask;
  const uint32_t vertex_writes = vertex_shader.writes_interpolators();
  vertex_modification.vertex.interpolator_mask = vertex_writes;

  VulkanShader* pixel_shader = nullptr;
  Modification pixel_real(0), pixel_modification(0);
  uint32_t centroid_all = 0;
  if (pixel_translation) {
    pixel_shader = static_cast<VulkanShader*>(&pixel_translation->shader());
    pixel_real = Modification(pixel_translation->modification());
    pixel_modification = pixel_real;
    const RegisterFile& regs = register_file_;
    uint32_t param_gen_pos = UINT32_MAX;
    const uint32_t own_mask = pixel_shader->GetInterpolatorInputMask(
        regs.Get<reg::SQ_PROGRAM_CNTL>(), regs.Get<reg::SQ_CONTEXT_MISC>(),
        param_gen_pos);
    centroid_all = ~xenos::GetInterpolatorSamplingPattern(
                       regs.Get<reg::RB_SURFACE_INFO>().msaa_samples,
                       regs.Get<reg::SQ_CONTEXT_MISC>().sc_sample_cntl,
                       regs.Get<reg::SQ_INTERPOLATOR_CNTL>()
                           .sampling_pattern) &
                   ((uint32_t(1) << xenos::kMaxInterpolators) - 1);
    // The pair's masks must be what the own masks give: otherwise the stage
    // modification below would not mean the same as the real one.
    if (pixel_real.pixel.interpolator_mask != (vertex_writes & own_mask) ||
        pair_mask != (vertex_writes & own_mask) ||
        pixel_real.pixel.interpolators_centroid !=
            (pixel_real.pixel.interpolator_mask & centroid_all)) {
      return refuse(kInterface);
    }
    if (own_mask & ~vertex_writes) {
      // Inputs no vertex output feeds: zero from the driver for unlinked
      // objects, zero registers in the pipeline's shader.
      if (s.strict) {
        return refuse(kInterface);
      }
      ++s.n_iface_zero;
    }
    pixel_modification.pixel.interpolator_mask = own_mask;
    pixel_modification.pixel.interpolators_centroid = own_mask & centroid_all;
  } else if (pair_mask) {
    return refuse(kInterface);
  }

  if (s.refuse_mask) {
    bool blending = false;
    for (uint32_t i = 0; i < bind.state.color_attachment_count; ++i) {
      blending = blending || bind.state.blend_enable[i];
    }
    if (((s.refuse_mask & 1) && bind.state.samples != VK_SAMPLE_COUNT_1_BIT) ||
        ((s.refuse_mask & 2) && !pixel_translation) ||
        ((s.refuse_mask & 4) && blending) ||
        ((s.refuse_mask & 8) && pixel_translation &&
         (pixel_real.pixel.depth_stencil_mode != DSMode::kNoModifiers ||
          pixel_shader->writes_depth())) ||
        ((s.refuse_mask & 16) && bind.state.stencil_test) ||
        ((s.refuse_mask & 32) &&
         !vertex_shader.GetTextureBindingsAfterTranslation().empty())) {
      return refuse(kRefused);
    }
  }

  Xps360SsStage* vertex_stage;
  Xps360SsStage* pixel_stage = nullptr;
  bool vertex_new = false, pixel_new = false, left = false;
  bool mx_refused = false;  // dt-c: memexport stage not direct (ss on)
  {
    std::lock_guard<std::mutex> lock(s.mutex);
    vertex_stage = s.FindOrCreate(
        0,
        Xps360SsState::Key{vertex_shader.ucode_data_hash(),
                           vertex_modification.value},
        Xps360SsStage::kFromDraw, &vertex_new);
    if (pixel_translation) {
      const uint64_t pixel_hash = pixel_shader->ucode_data_hash();
      pixel_stage = s.FindOrCreate(
          1, Xps360SsState::Key{pixel_hash, pixel_modification.value},
          Xps360SsStage::kFromDraw, &pixel_new);
      if (!pixel_stage->drawn) {
        // First draw with this pixel stage: what the radar had for it, and
        // one more sample of the variants this game uses.
        ++s.n_ps_first;
        if (s.radar) {
          if (pixel_stage->origin == Xps360SsStage::kFromRadar) {
            if (pixel_stage->state.load(std::memory_order_acquire) ==
                Xps360SsStage::kReady) {
              ++s.n_hit_ready;
            } else {
              ++s.n_hit_late;
            }
          } else {
            auto known = s.radar_known.find(pixel_hash);
            if (known == s.radar_known.end()) {
              ++s.n_unseen;
            } else if (known->second.compiled) {
              ++s.n_variant_miss;
            } else {
              ++s.n_not_compiled;
            }
          }
        }
        if (s.radar) {
          auto known = s.radar_known.find(pixel_hash);
          if (known != s.radar_known.end()) {
            known->second.drawn = 1;
          }
        }
        // Round 2 (headers): param gen and premultiply say nothing against
        // the draw's depth mode / targets / MSAA, so every draw is a sample.
        if (!pixel_modification.pixel.fsi_no_blending_or_zpd_total &&
            (s.headers ||
             (!pixel_modification.pixel.param_gen_enable &&
              pixel_modification.pixel.rt0_blend_rgb_factor_for_premult ==
                  xenos::BlendFactor::kOne &&
              pixel_modification.pixel.rt0_blend_a_factor_for_premult ==
                  xenos::BlendFactor::kOne))) {
          Xps360SsState::Template t = {};
          t.mode = uint32_t(pixel_modification.pixel.depth_stencil_mode);
          t.targets = uint32_t(pixel_modification.pixel.color_targets_used);
          // With headers the pattern is the shader's own: not part of a
          // template (MSAA on/off is).
          t.centroid_all = s.headers ? 0 : centroid_all;
          t.scale_native =
              uint32_t(pixel_modification.pixel.resolution_scale_native);
          t.msaa = uint32_t(
              register_file_.Get<reg::RB_SURFACE_INFO>().msaa_samples);
          t.count = 1;
          const uint32_t writes = pixel_shader->writes_color_targets() & 15;
          bool found = false;
          for (Xps360SsState::Template& have : s.templates) {
            if (have.mode == t.mode && have.targets == t.targets &&
                have.centroid_all == t.centroid_all &&
                have.scale_native == t.scale_native && have.msaa == t.msaa) {
              ++have.count;
              ++have.by_writes[writes];
              found = true;
              break;
            }
          }
          if (!found && s.templates.size() < 64) {
            t.by_writes[writes] = 1;
            s.templates.push_back(t);
          }
          ++s.template_total;
        }
      }
    } else {
      // CreateVulkanPipeline's choice for a draw without a pixel shader.
      if (bind.state.float24_substitute) {
        pixel_stage = s.fixed[bind.state.float24_substitute ==
                                      uint32_t(DSMode::kFloat24Rounding)
                                  ? 2
                                  : 1];
      } else if (!d.depth_write_enable) {
        pixel_stage = s.fixed[0];
      }
    }
    // Round 2 (ps5_ss_take): is the draw worth taking? 1: not when none of
    // its own stages exists yet - both would be compiled from nothing
    // against a quick pipeline that is already on its way (measured: the
    // pipeline wins); 2: only when nothing has to be waited for. Stages of a
    // draw left to its pipeline are still compiled, as background work.
    auto ready = [](const Xps360SsStage* stage) {
      return !stage || stage->state.load(std::memory_order_acquire) ==
                           Xps360SsStage::kReady;
    };
    if (!s.force) {
      if (s.take_mode == 1) {
        left = vertex_new && (pixel_new || !pixel_translation);
      } else if (s.take_mode == 2) {
        left = !ready(vertex_stage) || !ready(pixel_stage);
      } else if (s.take_mode == 3) {
        // Round 3: the pixel stage must exist (the big compile, the radar's
        // work); a missing vertex stage is compiled for the draw. Without a
        // pixel shader the vertex stage is the whole pipeline: must exist.
        left = pixel_translation ? !ready(pixel_stage) : !ready(vertex_stage);
      }
    }
    // dt-b: with the direct translator on, new stages are offered to it
    // first (below, outside the lock); only what it cannot make is queued
    // for a SPIR-V compile - and nothing in the direct-only store.
    if (!xps360_dtd_) {
      std::deque<Xps360SsState::Job>& queue = left ? s.background : s.demand;
      if (vertex_new) {
        queue.push_back(Xps360SsState::Job{vertex_stage,
                                           vertex_shader.ucode_data(), 0});
      }
      if (pixel_new) {
        queue.push_back(Xps360SsState::Job{pixel_stage,
                                           pixel_shader->ucode_data(), 0});
      }
      if (left) {
        s.n_background += (vertex_new ? 1 : 0) + (pixel_new ? 1 : 0);
      }
    }
  }
  if (xps360_dtd_ || s.direct_only) {
    // dt-b: the direct translator (gpu/vulkan/xps360_dt_direct.inc).
    auto ready = [](const Xps360SsStage* stage) {
      return !stage || stage->state.load(std::memory_order_acquire) ==
                           Xps360SsStage::kReady;
    };
    if (xps360_dtd_) {
      if (!ready(vertex_stage) && (s.direct_only || vertex_new)) {
        Xps360DtdStage(vertex_stage, vertex_shader, vertex_modification.value);
      }
      if (pixel_translation && !ready(pixel_stage) &&
          (s.direct_only || pixel_new)) {
        Xps360DtdStage(pixel_stage, *pixel_shader, pixel_modification.value);
      }
    }
    if (s.direct_only) {
      // Never a SPIR-V stage of a game shader here: all stages exist (direct
      // or the fixed PS-less ones), or the draw keeps 7s.
      // [v2] ps5_direct_async: a stage on a dt worker (direct 3, kCompiling)
      // counts as there - Xps360SsAwait waits for it (or, refused: kFailed,
      // for the pipeline) at the end of the submission.
      auto takeable = [&ready](const Xps360SsStage* stage) {
        return ready(stage) ||
               (stage->direct.load(std::memory_order_acquire) == 3 &&
                stage->state.load(std::memory_order_acquire) ==
                    Xps360SsStage::kCompiling);
      };
      if (!takeable(vertex_stage) || !takeable(pixel_stage)) {
        // dt-d (ps5_direct_mixed): a game stage the direct translator
        // refused for the run gets a SPIR-V stage object in the background
        // (never waited for: this draw keeps its pipeline); later draws
        // pairing it with a direct stage go through the stage objects at
        // once. Memory-export stages never (as with ss + direct).
        if (xps360_dtd_ && cvars::ps5_direct_mixed) {
          bool queued = false;
          auto offer = [&](Xps360SsStage* st, VulkanShader* sh) {
            if (!st || !sh || st->origin == Xps360SsStage::kFixed ||
                st->spirv_queued || ready(st) ||
                st->direct.load(std::memory_order_acquire) != 1 ||
                sh->memexport_eM_written()) {
              return;
            }
            // dt-j: a domain shader never gets a SPIR-V stage object (the
            // store compiles vertex stages only).
            if (!st->pixel &&
                Shader::IsHostVertexShaderTypeDomain(
                    Modification(st->modification).vertex.host_vertex_shader_type)) {
              return;
            }
            st->spirv_queued = true;
            std::lock_guard<std::mutex> lock(s.mutex);
            s.background.push_back(
                Xps360SsState::Job{st, sh->ucode_data(), 0});
            ++s.n_background;
            queued = true;
            Xps360DtdNoteMixedQueued();
          };
          offer(vertex_stage, &vertex_shader);
          offer(pixel_stage, pixel_translation ? pixel_shader : nullptr);
          if (queued) {
            s.demand_cond.notify_all();
          }
        }
        vertex_stage->drawn = true;
        if (pixel_stage) {
          pixel_stage->drawn = true;
        }
        Xps360DtdNoteWait(kDirect, vertex_stage, pixel_stage, pipeline);
        return refuse(kDirect);
      }
      if (xps360_dtd_ && pixel_stage &&
          pixel_stage->origin != Xps360SsStage::kFixed &&
          (vertex_stage->origin == Xps360SsStage::kDirect) !=
              (pixel_stage->origin == Xps360SsStage::kDirect)) {
        Xps360DtdNoteMixed();  // dt-d: one direct + one SPIR-V stage object
      }
      left = false;
      vertex_new = pixel_new = false;
    } else {
      // ss + direct: what the direct translator could not make is compiled
      // from SPIR-V as before.
      vertex_new = vertex_new && !ready(vertex_stage);
      pixel_new = pixel_new && !ready(pixel_stage);
      if (ready(vertex_stage) && ready(pixel_stage)) {
        left = false;
      }
      // dt-c: a stage that writes memory the direct translator did not make
      // is not compiled from SPIR-V here (the draw keeps 7s, as before W7);
      // the draw's other new stage is still queued.
      if (memexport) {
        const bool mx_vs = vertex_shader.memexport_eM_written() != 0;
        const bool mx_ps =
            pixel_shader && pixel_shader->memexport_eM_written() != 0;
        if ((mx_vs && !ready(vertex_stage)) || (mx_ps && !ready(pixel_stage))) {
          mx_refused = true;
          left = true;
        }
        if (mx_vs) {
          vertex_new = false;
        }
        if (mx_ps) {
          pixel_new = false;
        }
      }
      std::lock_guard<std::mutex> lock(s.mutex);
      std::deque<Xps360SsState::Job>& queue = left ? s.background : s.demand;
      if (vertex_new) {
        queue.push_back(Xps360SsState::Job{vertex_stage,
                                           vertex_shader.ucode_data(), 0});
      }
      if (pixel_new) {
        queue.push_back(Xps360SsState::Job{pixel_stage,
                                           pixel_shader->ucode_data(), 0});
      }
      if (left) {
        s.n_background += (vertex_new ? 1 : 0) + (pixel_new ? 1 : 0);
      }
    }
  }
  if (vertex_new || pixel_new) {
    s.demand_cond.notify_all();
    if (pixel_new && s.radar) {
      s.radar_cond.notify_all();
    }
  }
  if (left) {
    if (pixel_stage) {
      pixel_stage->drawn = true;  // counted once in the radar's numbers
    }
    return refuse(mx_refused ? kMemexport : kNotCompiled);
  }
  // A radar thread (low priority) is compiling what this draw needs.
  if (pixel_stage) {
    const uint64_t worker =
        pixel_stage->worker.load(std::memory_order_acquire);
    if (worker &&
        pixel_stage->state.load(std::memory_order_acquire) !=
            Xps360SsStage::kReady) {
      scePthreadSetprio(
          reinterpret_cast<pthread_t>(static_cast<uintptr_t>(worker)), 700);
    }
  }
  if (s.probe && s.probe_lines < 600) {
    auto line = [&](const Xps360SsStage* stage, const Modification& real,
                    const Modification& mine) {
      if (stage->drawn || s.probe_lines >= 600) {
        return;
      }
      ++s.probe_lines;
      if (!stage->pixel) {
        XELOGI("XPS360 ss probe: VS {:016X} modification {:016X} (stage "
               "{:016X}): interpolators pair {:04X} / own {:04X}, host type "
               "{}, clip planes {}{}, vertex kill and {}, point parameters "
               "{}, dynamic registers {}; draw has a pixel shader: {}; stage "
               "{}",
               stage->ucode_hash, real.value, mine.value,
               uint32_t(real.vertex.interpolator_mask),
               uint32_t(mine.vertex.interpolator_mask),
               uint32_t(real.vertex.host_vertex_shader_type),
               uint32_t(real.vertex.user_clip_plane_count),
               real.vertex.user_clip_plane_cull ? " (cull)" : "",
               uint32_t(real.vertex.vertex_kill_and),
               uint32_t(real.vertex.output_point_parameters),
               uint32_t(real.vertex.dynamic_addressable_register_count),
               pixel_translation != nullptr,
               stage->state.load(std::memory_order_acquire) ==
                       Xps360SsStage::kReady
                   ? "ready"
                   : "to compile");
      } else {
        XELOGI("XPS360 ss probe: PS {:016X} modification {:016X} (stage "
               "{:016X}): interpolators pair {:04X} / own {:04X}, centroid "
               "{:04X}, depth/stencil mode {}, colour targets {:X}, param "
               "gen {} (interpolator {}, point {}), premultiply rgb {} a "
               "{}, native scale {}, dynamic registers {}; stage {} ({})",
               stage->ucode_hash, real.value, mine.value,
               uint32_t(real.pixel.interpolator_mask),
               uint32_t(mine.pixel.interpolator_mask),
               uint32_t(mine.pixel.interpolators_centroid),
               uint32_t(real.pixel.depth_stencil_mode),
               uint32_t(real.pixel.color_targets_used),
               uint32_t(real.pixel.param_gen_enable),
               uint32_t(real.pixel.param_gen_interpolator),
               uint32_t(real.pixel.param_gen_point),
               uint32_t(real.pixel.rt0_blend_rgb_factor_for_premult),
               uint32_t(real.pixel.rt0_blend_a_factor_for_premult),
               uint32_t(real.pixel.resolution_scale_native),
               uint32_t(real.pixel.dynamic_addressable_register_count),
               stage->state.load(std::memory_order_acquire) ==
                       Xps360SsStage::kReady
                   ? "ready"
                   : "to compile",
               stage->origin == Xps360SsStage::kFromRadar ? "radar" : "draw");
      }
    };
    line(vertex_stage, Modification(vertex_translation->modification()),
         vertex_modification);
    if (pixel_translation) {
      line(pixel_stage, pixel_real, pixel_modification);
    }
  }
  vertex_stage->drawn = true;
  if (pixel_stage) {
    pixel_stage->drawn = true;
  }
  // dt-j2: first-draw log + hang-guard marker; build-only mode keeps the
  // pipeline.
  if (tess && !Xps360DtjNoteDraw(vertex_stage, pixel_stage,
                                 uint32_t(d.tessellation_mode),
                                 uint32_t(d.tessellation_patch), tess_cps)) {
    return refuse(kTessNotReady);
  }
  bind.pipeline = &pipeline->pipeline;
  bind.pipeline_entry = pipeline;
  // [v2] a stage still on a dt worker (direct 3) counts as direct here.
  auto direct_or_flight = [](const Xps360SsStage* st) {
    return st && (st->origin == Xps360SsStage::kDirect ||
                  st->direct.load(std::memory_order_acquire) == 3);
  };
  if (xps360_dtd_ &&
      (direct_or_flight(vertex_stage) || direct_or_flight(pixel_stage))) {
    Xps360DtdNoteDraw(pipeline);  // dt-b: first direct draw of the pipeline
  }
  if (xps360_dtd_ && s.direct_only) {
    // dt-f (ps5_direct_bg_throttle / ps5_direct_no_optimise): this draw is
    // served by stage objects, so its pipeline is not urgent: background.
    Xps360DtfDemote(pipeline);
  }
  bind.vertex = vertex_stage;
  bind.fragment = pixel_stage;
  bind.force = s.force ? 1 : 0;
  ++s.n_draws;
  if (vertex_stage->state.load(std::memory_order_acquire) ==
          Xps360SsStage::kReady &&
      (!pixel_stage || pixel_stage->state.load(std::memory_order_acquire) ==
                           Xps360SsStage::kReady)) {
    ++s.n_draws_ready;
  }
  if (s.drawn_pipelines.size() < 100000) {
    s.drawn_pipelines.insert(pipeline);
  }
  return kOk;
}

void VulkanPipelineCache::Xps360SsNoteWait(double ms, uint32_t vertex_only,
                                           uint32_t pixel_only, uint32_t both,
                                           uint32_t fallback) {
  Xps360SsState& s = *xps360_ss_;
  ++s.n_waits;
  s.wait_ms += ms;
  s.wait_max_ms = std::max(s.wait_max_ms, ms);
  s.n_wait_vs += vertex_only;
  s.n_wait_ps += pixel_only;
  s.n_wait_both += both;
  s.n_wait_fallback += fallback;
}

void VulkanPipelineCache::Xps360SsNoteLoad(uint64_t hash, bool pixel) {
  Xps360SsState& s = *xps360_ss_;
  if (!pixel || !s.radar) {
    return;
  }
  ++s.n_loads_ps;
  bool promoted = false;
  {
    std::lock_guard<std::mutex> lock(s.mutex);
    if (s.radar_known.count(hash)) {
      ++s.n_loads_known;
      const uint64_t before = s.n_promoted;
      s.RadarPromote(hash);
      promoted = s.n_promoted != before;
    }
  }
  if (promoted) {
    s.radar_cond.notify_all();
  }
}

void VulkanPipelineCache::Xps360SsSwap(uint64_t frame) {
  Xps360SsState* s = xps360_ss_;
  if (!s) {
    return;
  }
  // Round 2: has the game set up a float depth buffer (draws with depth
  // then use the float24 mode)? Looked at once a frame until seen.
  if (s->radar && s->blind && s->float24_mode &&
      !s->a_float_depth_seen.load(std::memory_order_relaxed) &&
      register_file_.Get<reg::RB_DEPTH_INFO>().depth_format ==
          xenos::DepthRenderTargetFormat::kD24FS8) {
    s->a_float_depth_seen.store(true, std::memory_order_relaxed);
    XELOGI("XPS360 ss radar: float depth buffer seen at frame {} - shaders "
           "are compiled ahead in the float24 depth mode from now on",
           frame);
  }
  if (++s->log_swaps & 255) {
    return;
  }
  Xps360SsLog(frame, false);
}

void VulkanPipelineCache::Xps360SsLog(uint64_t frame, bool force) {
  using namespace xps360_ss_impl;
  Xps360SsState& s = *xps360_ss_;
  auto load = [](const std::atomic<uint64_t>& a) {
    return a.load(std::memory_order_relaxed);
  };
  const uint64_t replay_stage = load(g_xps360_ss_replay_stage);
  const uint64_t replay_pipeline = load(g_xps360_ss_replay_pipeline);
  const uint64_t compiled = load(s.a_compiled[0]) + load(s.a_compiled[1]);
  uint64_t refused = 0;
  for (uint32_t i = 1; i < kReasonCount; ++i) {
    refused += s.n_refused[i];
  }
  // Nothing new since the last line: no line.
  const uint64_t stamp = s.n_draws + refused + compiled + replay_stage +
                         load(s.a_bin_hits) + load(s.a_radar_blobs) +
                         load(xps360_ss::scan_bytes) + s.n_loads_ps;
  if (!force && stamp == s.log_stamp) {
    return;
  }
  s.log_stamp = stamp;
  size_t queue_demand, queue_radar;
  uint64_t stage_count[2];
  uint64_t promoted;
  {
    std::lock_guard<std::mutex> lock(s.mutex);
    promoted = s.n_promoted;
    queue_demand = s.demand.size();
    queue_radar = s.radar_blobs.size();
    stage_count[0] = s.stages[0].size();
    stage_count[1] = s.stages[1].size();
  }
  uint64_t pipelines_ready = 0;
  for (const Pipeline* p : s.drawn_pipelines) {
    if (p->pipeline.load(std::memory_order_acquire) != VK_NULL_HANDLE) {
      ++pipelines_ready;
    }
  }
  auto each_ms = [&](uint32_t kind) {
    const uint64_t n = load(s.a_compiled[kind]);
    return n ? double(load(s.a_compile_ns[kind])) / 1e6 / double(n) : 0.0;
  };
  XELOGI("XPS360 ss: frame {} | stage objects: VS {} compiled ({:.1f} ms "
         "each, worst {:.0f}), PS {} ({:.1f} ms each, worst {:.0f}), {} from "
         "the binary cache, {} failed, {} MiB of SPIR-V, translation {:.0f} "
         "ms in all; known {} VS / {} PS; waiting {} | draws with stage "
         "objects {} ({} ready at the draw), submissions that waited {} "
         "({:.0f} ms, longest {:.1f}; binds waiting for VS only {}, PS only "
         "{}, both {}, failed stage -> pipeline {}), zero-fed inputs {} | "
         "kept on the old path {}: state {}, geometry shader {}, "
         "tessellation {}, query {}, memexport {}, no pixel shader {}, "
         "interface {}, refused {} | replay: stage objects {}, real pipeline "
         "{}, dropped {}; real pipelines ready {} of {} stage-drawn",
         frame, load(s.a_compiled[0]), each_ms(0),
         double(load(s.a_worst_ns[0])) / 1e6, load(s.a_compiled[1]),
         each_ms(1), double(load(s.a_worst_ns[1])) / 1e6, load(s.a_bin_hits),
         load(s.a_failed), load(s.a_spirv_bytes) >> 20,
         double(load(s.a_translate_ns)) / 1e6, stage_count[0], stage_count[1],
         queue_demand, s.n_draws, s.n_draws_ready, s.n_waits, s.wait_ms,
         s.wait_max_ms, s.n_wait_vs, s.n_wait_ps, s.n_wait_both,
         s.n_wait_fallback, s.n_iface_zero, refused, s.n_refused[kState],
         s.n_refused[kGeometry] + s.n_refused[kGeomPoints] +
             s.n_refused[kGeomRect] + s.n_refused[kGeomQuad] +
             s.n_refused[kGeomLine] + s.n_refused[kGeomPointsGs],
         s.n_refused[kTessellation],
         s.n_refused[kQuery] + s.n_refused[kQueryZpd] + s.n_refused[kQueryViz],
         s.n_refused[kMemexport], s.n_refused[kPsless],
         s.n_refused[kInterface], s.n_refused[kRefused], replay_stage,
         replay_pipeline, load(g_xps360_ss_replay_dropped), pipelines_ready,
         s.drawn_pipelines.size());
  uint64_t background_made, background_waiting;
  {
    std::lock_guard<std::mutex> lock(s.mutex);
    background_made = s.n_background;
    background_waiting = s.background.size();
  }
  XELOGI("XPS360 ss round 2: frame {} | draws left to their pipeline "
         "because no stage of theirs was compiled yet {} (ps5_ss_take {}); "
         "their stages compiled in the background {} ({} waiting) | driver "
         "binaries: {} KiB written to the cache, {} KiB read from it | quick "
         "stage objects {}",
         frame, s.n_refused[kNotCompiled], s.take_mode, background_made,
         background_waiting, load(g_bin_stored_bytes) >> 10,
         load(g_bin_loaded_bytes) >> 10, s.quick);
  if (s.yield_on) {
    XELOGI("XPS360 ss round 3: frame {} | compile-ahead and background "
           "compiles stood back {} ms (thread time) while real pipelines were "
           "built",
           frame, load(s.a_yield_ms));
  }
  if (s.bindings_on) {
    size_t known[2];
    {
      std::lock_guard<std::mutex> lock(s.bindings_mutex);
      known[0] = s.bindings[0].size();
      known[1] = s.bindings[1].size();
    }
    XELOGI("XPS360 ss round 3: frame {} | bindings known from stage threads: "
           "{} VS / {} PS | shaders not translated on the GPU thread for "
           "their first late-bound draw: {} VS / {} PS (again for another "
           "modification {} / {}); translated there as before (nothing "
           "known yet): {} VS / {} PS; lost a race {} | translations checked "
           "against handed-over bindings {}, MISMATCHES {} (must be 0)",
           frame, known[0], known[1], s.n_bind_adopted[0],
           s.n_bind_adopted[1], s.n_bind_again[0], s.n_bind_again[1],
           s.n_bind_none[0], s.n_bind_none[1], s.n_bind_lost,
           load(xps360_ss::bindings_checked),
           load(xps360_ss::bindings_mismatch));
  }
  if (!s.radar) {
    return;
  }
  const uint64_t radar_compiled = load(s.a_radar_compiled);
  const uint64_t firsts =
      s.n_hit_ready + s.n_hit_late + s.n_variant_miss + s.n_not_compiled +
      s.n_unseen;
  XELOGI("XPS360 ss radar: frame {} | scanned {} MiB in {:.1f} s ({} files, "
         "{} blocks waiting, {} reads of skipped files, {} past the cap, {} "
         "read errors) | found {} pixel shaders (container {}, headerless "
         "{}, deflate {}; containers: {} VS left, {} blank or not code, {} "
         "cut; headerless VS left {}; deflate: {} streams of {} tries, {} -> "
         "{} MiB, {} too long) | compiled ahead {} ({:.1f} ms each), {} not "
         "a usable PS, {} not predictable (dynamic registers), {} over the "
         "budget, {} waiting, {} template(s) from {} samples | first draw of "
         "a pixel stage {}: radar had it ready {}, still compiling {}, other "
         "variant {}, found but not compiled {}, never seen {} (hit rate {:.0f} "
         "%) | pixel shaders loaded by the game {}, already found then {}",
         frame, load(xps360_ss::scan_bytes) >> 20,
         double(load(xps360_ss::scan_ns)) / 1e9, load(xps360_ss::scan_files),
         load(xps360_ss::scan_blocks_waiting), load(xps360_ss::reads_refused),
         load(xps360_ss::reads_over_cap), load(xps360_ss::read_errors),
         load(s.a_radar_blobs), load(s.a_radar_by_reader[0]),
         load(s.a_radar_by_reader[1]), load(s.a_radar_by_reader[2]),
         load(xps360_ss::containers_vs), load(xps360_ss::containers_blank),
         load(xps360_ss::containers_cut), load(xps360_ss::headerless_vs),
         load(xps360_ss::deflate_streams), load(xps360_ss::deflate_tries),
         load(xps360_ss::deflate_in_bytes) >> 20,
         load(xps360_ss::deflate_out_bytes) >> 20,
         load(xps360_ss::deflate_long), radar_compiled,
         radar_compiled ? double(load(s.a_radar_ns)) / 1e6 /
                              double(radar_compiled)
                        : 0.0,
         load(s.a_radar_not_ps), load(s.a_radar_unpredictable),
         load(s.a_radar_dropped), queue_radar, s.templates.size(),
         s.template_total, firsts, s.n_hit_ready, s.n_hit_late,
         s.n_variant_miss, s.n_not_compiled, s.n_unseen,
         firsts ? 100.0 * double(s.n_hit_ready) / double(firsts) : 0.0,
         s.n_loads_ps, s.n_loads_known);
  XELOGI("XPS360 ss radar round 2: frame {} | {} of the found shaders came "
         "with their container header ({} headers arrived later; detached "
         "containers kept {}, bare microcode paired {}, handed over without "
         "a header {}) | compiled ahead in the prior variant {}, in a "
         "learned variant {} (float depth seen {}), {} skipped (drawn "
         "meanwhile), {} put first as neighbours of a loaded shader, {} "
         "small shader file(s) scanned whole",
         frame, load(s.a_radar_headers), load(s.a_radar_header_updates),
         load(xps360_ss::detached_containers),
         load(xps360_ss::headerless_paired),
         load(xps360_ss::headerless_unpaired), load(s.a_radar_prior),
         load(s.a_radar_learned),
         s.a_float_depth_seen.load(std::memory_order_relaxed),
         load(s.a_radar_drawn_skips), promoted, load(xps360_ss::sweeps));
}
