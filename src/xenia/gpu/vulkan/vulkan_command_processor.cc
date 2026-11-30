/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/gpu/vulkan/vulkan_command_processor.h"
#include "xenia/base/clock.h"  // XPS360
#include "xenia/base/xps360_stats.h"  // XPS360
#if XE_PLATFORM_PS5
#include "xenia/base/xps360_gamefix.h"  // XPS360 f2perf include
#endif
#include "xenia/base/xps360_p1.h"  // XPS360 4b (include)
#include "xenia/base/xps360_manifest.h"  // XPS360 5a include
#include "xenia/base/xps360_timeline.h"  // XPS360 5y include
#include "xenia/base/xps360_xd.h"  // XPS360 xd p-include
#if XE_PLATFORM_PS5  // XPS360 5g include
#include <sys/resource.h>
#include "xenia/gpu/xps360_gpt_meter.h"  // XPS360 gpt include
#include "xenia/gpu/xps360_fsx.h"  // XPS360 fsx include
#include "xenia/gpu/xps360_ds3.h"  // XPS360 ds3 include
#include "xenia/gpu/xps360_rpl.h"  // XPS360 rpl include
#include "xenia/gpu/vulkan/xps360_rp2.h"  // XPS360 rp2 include
#include "xenia/gpu/xps360_rp3.h"  // XPS360 rp3 include
#include "xenia/gpu/xps360_dtk_lines.h"  // XPS360 dt-k include
#include "xenia/gpu/vulkan/xps360_h4.h"  // XPS360 h4 include
uint64_t XPS360SyscallGpuKernelCalls();  // app_ps5/syscall_stats_ps5.cc
#endif

#include <cstdarg>
#if defined(__AVX2__)  // XPS360 5g (intrinsics)
#include <immintrin.h>
#endif
#include <cstdint>
#include <cstring>

#include "xenia/base/assert.h"
#include "xenia/base/byte_order.h"
#include "xenia/base/logging.h"
#include "xenia/base/math.h"
#include "xenia/base/profiling.h"
#include "xenia/gpu/draw_util.h"
#include "xenia/gpu/gpu_flags.h"
#include "xenia/gpu/packet_disassembler.h"
#include "xenia/gpu/registers.h"
#include "xenia/gpu/shader.h"
#include "xenia/gpu/spirv_fsi_system_constants.h"
#include "xenia/gpu/spirv_shader_translator.h"
#include "xenia/gpu/vulkan/vulkan_pipeline_cache.h"
#include <atomic>  // XPS360 GPU run 2
extern std::atomic<int> xps360_capture_request;  // xps360_main.cc
int xps360_capture_active = 0;
int xps360_capture_draws = 0;
#include <array>
#include <vector>
#include <cstdio>
#include <sys/stat.h>
std::vector<std::array<uint32_t, 4>> xps360_capture_resolves;  // GPU run 4
static int xps360_dump_in = 0;
static int xps360_dump_serial = 0;
extern std::atomic<uint32_t> xps360_debug_skip;  // xps360_main.cc, GPU run 3
#include "xenia/gpu/vulkan/vulkan_query_pool.h"
#include "xenia/gpu/vulkan/vulkan_render_target_cache.h"
#include "xenia/gpu/vulkan/vulkan_shader.h"
#include "xenia/gpu/vulkan/vulkan_shared_memory.h"
#include "xenia/gpu/xenos.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/user_module.h"
#include "xenia/ui/vulkan/vulkan_presenter.h"
#include "xenia/ui/vulkan/vulkan_util.h"

DECLARE_bool(clear_memory_page_state);
DEFINE_bool(ps5_mx_batch, false,  // XPS360 h4 mx cvar
            "XPS360 h4 mx: memory-export draws (vertex shader only, no pixel "
            "shader) that follow a memexport draw of the same vertex shader "
            "skip Edge's shared-memory barrier between them (and so the "
            "render pass break): their waves run side by side. The run's "
            "writes are covered by the next barrier (first other draw, "
            "compute, copy). Halo 4 menu particles: 419 one-wave draws a "
            "frame drawn one after another (58 GPU ms). 'XPS360 mx batch:' "
            "every 300 swaps.",
            "XPS360");
DEFINE_bool(ps5_mx_skip_pending, false,  // XPS360 h4 mx skip cvar
            "XPS360 h4: a memory-export draw the stage objects refuse "
            "(memexport, point sprites through the geometry shader) is "
            "skipped while its pipeline still compiles, instead of the late "
            "bind that makes the submission wait for it. Halo 4: 0.3-1.2 s "
            "stutters when new particle effects appear. 'XPS360 mx skip:' "
            "every 300 swaps.",
            "XPS360");
static uint64_t xps360_mx_skip_draws = 0;  // XPS360 h4 mx skip count
DEFINE_uint32(ps5_h4_gpu_meter, 0,  // XPS360 h4 cvar
              "XPS360 h4: GPU pass meter - one frame every this many swaps "
              "gets a GPU timestamp after every draw / dispatch / copy / "
              "clear / barrier / render pass begin and end; every 10 metered "
              "frames 'XPS360 h4 gpu:' lines: per-frame GPU ms by kind and "
              "the top draws (VS / PS), dispatches (texture load / resolve "
              "pipeline + resolve address), copies. 0 = off.",
              "XPS360");
DECLARE_bool(ps5_skip_same_constants);  // XPS360 1t (app_ps5)
DECLARE_bool(ps5_async_submit);  // XPS360 2j (app_ps5)
DECLARE_bool(ps5_tex_async_watch);  // XPS360 dt-f decl (pipeline cache)
DECLARE_bool(ps5_lines_in_vs);  // XPS360 dt-k decl (pipeline cache)
// XPS360 5h: textures ahead, in frames the GPU thread mostly waits.
DEFINE_int32(ps5_prefetch_min_idle_ms, 12,  // XPS360 5h loading only
             "XPS360 5h: load recorded textures ahead only after a frame "
             "in which the GPU thread waited this long for the game.",
             "GPU");
DEFINE_int32(ps5_prefetch_loading_draws, 1500,  // XPS360 5q
             "XPS360 5q: a frame with fewer draws than this counts as a "
             "loading-screen frame (5h prefetch runs only after one).",
             "GPU");
DEFINE_int32(ps5_prefetch_max_ms, 8,
             "XPS360 5h: most milliseconds a swap spends loading recorded "
             "textures ahead (half of the last frame's wait). 0 = off.",
             "GPU");
DECLARE_bool(ps5_clamp_7e3);  // XPS360 3h (app_ps5)
DECLARE_bool(ps5_sysconst_split);  // XPS360 3e (app_ps5)
// XPS360 4e (sysconst key once).
DEFINE_bool(ps5_sysconst_key_once, true,
            "XPS360: the 3e system-constant key (and the clip-plane zero "
            "check) is compared once a draw, inline, not by two memcmp calls. "
            "Off: as before.",
            "XPS360");
namespace {
// Equal bytes, compared as 32-bit words without an early exit (so no bcmp /
// memcmp call is made of it). n is a multiple of 4.
inline bool Xps360WordsEqual(const void* a, const void* b, size_t n) {
  const uint8_t* pa = static_cast<const uint8_t*>(a);
  const uint8_t* pb = static_cast<const uint8_t*>(b);
  uint32_t diff = 0;
  for (size_t i = 0; i < n; i += 4) {
    uint32_t wa, wb;
    __builtin_memcpy(&wa, pa + i, 4);
    __builtin_memcpy(&wb, pb + i, 4);
    diff |= wa ^ wb;
  }
  return diff == 0;
}
}  // namespace
// XPS360 4g (cvars).
DEFINE_bool(ps5_ring_inplace, true,
            "XPS360: constant register packets are applied straight from the "
            "command ring (no copy into a stack array). Off: as before.",
            "XPS360");
DEFINE_bool(ps5_reg_same_fast, true,
            "XPS360: a register packet writing the value a plain register "
            "already holds skips the WriteRegister call. Off: as before.",
            "XPS360");
DEFINE_bool(ps5_sysconst_on_change, true,
            "XPS360: VGT index / tessellation / clip registers mark the "
            "system constants dirty only when their value changes. Off: on "
            "every write, as before.",
            "XPS360");
DEFINE_bool(ps5_sysconst_count_lazy, true,
            "XPS360: a new vertex index count re-uploads the system constants "
            "only for draws whose shaders read it. Off: every change.",
            "XPS360");
DEFINE_bool(ps5_fetch_reuse, true,
            "XPS360: a fetch-constant block equal to one of the frame's last "
            "4 uploads (compared by changed slots only) reuses its buffer "
            "offset. Off: upload whenever dirty.",
            "XPS360");
// XPS360 4h (cvars).
DEFINE_bool(ps5_submit_batch, true,
            "XPS360: the GPU Submit thread replays every job already queued "
            "and submits them as one batch (one driver submission). Off: one "
            "submission per job.",
            "XPS360");
DEFINE_bool(ps5_submit_hold, false,  // off: -2 fps on the GTA IV drive
            "XPS360: an optional submission end (primary buffer end, mid-frame) "
            "without resolves, query copies or staged readbacks is replayed at "
            "once but submitted with the next job (or a wait, a drain, the "
            "deadline). Off: submitted at once.",
            "XPS360");
DEFINE_uint32(ps5_submit_hold_max, 3,
              "XPS360: most jobs ps5_submit_hold keeps back (1-3).", "XPS360");
DEFINE_uint32(ps5_submit_hold_us, 4000,
              "XPS360: longest ps5_submit_hold keeps a job back (us).",
              "XPS360");
DEFINE_bool(ps5_submit_hold_adopt, true,
            "XPS360: the swap's submission takes the held jobs (their command "
            "buffers first in its batch). Off: they are submitted on their own "
            "before it.",
            "XPS360");
DECLARE_uint32(ps5_queue_ring_prewait_kb);  // XPS360 4g (ui/vulkan)
DEFINE_bool(ps5_swap_async, true,  // XPS360 5k (swap async cvar)
            "XPS360: the swap's submission is replayed and submitted on "
            "the GPU Submit thread like the others (the presenter's "
            "fence and painting follow it in queue order). Off: on the "
            "GPU thread, after waiting for the worker (Edge order).",
            "XPS360");
DEFINE_bool(ps5_clean_after_sysconst, true,  // XPS360 6r clean cvar
            "XPS360 6r: the 2y clean-draw flag is cleared only once a draw has "
            "updated its system constants (a draw skipped earlier no longer "
            "hides its register changes from 3e / 2z).",
            "XPS360");
DEFINE_bool(ps5_texture_set_reuse, true,  // XPS360 5k (cvar)
            "XPS360: a draw whose pixel textures + samplers equal a set "
            "already written this frame binds that set again (no new "
            "descriptor set, no descriptor write). Off: Edge (a new set "
            "whenever they differ from the previous draw's).",
            "XPS360");
DEFINE_bool(ps5_pdc_vs_set_reuse, false,  // XPS360 pdc vs set cvar
            "XPS360 pdc: vertex-shader texture sets reuse a set written this "
            "frame with the same textures + samplers too (5k does it for "
            "pixel sets; needs ps5_texture_set_reuse). Default off.",
            "XPS360");
// XPS360 5n cvars: a cold first launch without flashes.
DEFINE_bool(ps5_frame_hold, false,  // XPS360 6h hold off
            "XPS360: a frame with draws skipped for a compiling pipeline is "
            "not shown: the last complete frame stays on screen (5n). Off "
            "(6h default): the frame is shown without those draws "
            "(ps5_skip_pending) - a per-game choice for games whose skipped "
            "draws flash.",
            "XPS360");
DEFINE_bool(ps5_skip_pending, true,
            "XPS360 6h: a draw whose pipeline is still compiling is skipped "
            "quietly (no stand-in pipeline compiled on the GPU thread), with "
            "or without ps5_frame_hold. Off with the hold off: Edge's "
            "stand-ins.",
            "XPS360");
DEFINE_uint32(ps5_must_wait, 0,
              "XPS360 6h: which of Edge's reasons to wait still compile the "
              "pipeline on the GPU thread (bits: 1 small render target, 2 "
              "pixel memexport, 4 new memexport VS, 8 new VS not drawn "
              "recently, 16 storage warm-up). The rest is created on the "
              "creation threads and skipped until ready. Occlusion-query "
              "draws and readback_resolve outside zero-copy always wait.",
              "XPS360");
DEFINE_bool(ps5_blue_detect, false,  // XPS360 bf cvar
            "XPS360 bf: log front buffers with one colour far above the "
            "others ('XPS360 bf tint:') plus the last 32 resolves. Off.",
            "XPS360");
namespace xps360_bf {  // XPS360 bf ring
struct Res {
  uint64_t frame, draws;
  uint32_t addr, len, ctl, dinfo, dpitch, surf, ci[4], di, clr, clrlo;
};
static Res ring[32];
static uint32_t pos = 0;
static uint64_t last_draws = 0;
static uint32_t logged = 0;
}  // namespace xps360_bf
DEFINE_uint32(ps5_flash_detect_px, 128,
              "XPS360 6h: pixels of the front buffer the flash detector reads "
              "per swap (was 512); 0 = detector off.",
              "XPS360");
DEFINE_bool(ps5_occlusion_stand_in, false,  // XPS360 6h occlusion cvar (6h c off)
            "XPS360 6h: an occlusion-query draw whose pipeline isn't ready "
            "draws with Edge's stand-in (counted as visible) even when the "
            "uber path could take it, instead of waiting for the pipeline. "
            "Off: uber or wait (before 6h).",
            "XPS360");
DEFINE_bool(vulkan_coalesce_float_constant_copies, true,
            "XPS360 6h: copy runs of consecutive used float constants with "
            "one memcpy each (was one 16-byte copy per constant).",
            "XPS360");
#include <bit>
namespace {
// XPS360 6h: whether a draw with no ready pipeline is skipped (no stand-in).
inline bool Xps360SkipPending() {
  return cvars::ps5_frame_hold || cvars::ps5_skip_pending;
}
uint64_t xps360_6h_lean_drops = 0;
// XPS360 6h: Edge's reason to wait, or nullptr when ps5_must_wait drops it.
const char* Xps360LeanWaitReason(const char* reason, bool full_readback) {
  if (!reason || full_readback) {
    return reason;
  }
  uint32_t bit = 0;
  if (!std::strcmp(reason, "small render target")) {
    bit = 1;
  } else if (!std::strcmp(reason, "pixel memexport")) {
    bit = 2;
  } else if (!std::strcmp(reason, "new memexport VS")) {
    bit = 4;
  } else if (!std::strcmp(reason, "new VS, not drawn recently")) {
    bit = 8;
  } else if (!std::strcmp(reason, "storage warm-up")) {
    bit = 16;
  }
  if (!bit || (cvars::ps5_must_wait & bit)) {
    return reason;
  }
  ++xps360_6h_lean_drops;
  if (xps360_6h_lean_drops <= 16 || !(xps360_6h_lean_drops & 1023)) {
    XELOGI("XPS360 6h lean: a '{}' draw is not waited for (created on the "
           "creation threads, skipped until ready); {} so far",
           reason, xps360_6h_lean_drops);
  }
  return nullptr;
}
// XPS360 6h coalesce: the used float constants of one 64-constant block
// (bit i = constant i), packed in order, one memcpy per run of set bits.
inline uint8_t* Xps360CopyFloatConstantRuns(uint8_t* dst, uint64_t map,
                                             const uint32_t* src) {
  while (map) {
    const uint32_t start = uint32_t(std::countr_zero(map));
    const uint32_t run = uint32_t(std::countr_one(map >> start));
    std::memcpy(dst, src + (size_t(start) << 2), size_t(run) * 16);
    dst += size_t(run) * 16;
    map = run >= 64 ? 0 : map & ~(((uint64_t(1) << run) - 1) << start);
  }
  return dst;
}
}  // namespace
DEFINE_uint32(ps5_frame_hold_after, 1,
              "XPS360: frames also held after the last incomplete one (effects "
              "that read the previous frame).",
              "XPS360");
DEFINE_uint32(ps5_frame_hold_max_ms, 2000,
              "XPS360: longest hold in a row; then an incomplete frame is "
              "shown anyway.",
              "XPS360");
namespace {
// Draws skipped for a compiling pipeline (or drawn by a stand-in). GPU thread.
uint64_t xps360_5n_incomplete = 0;
struct Xps360HoldState {
  uint64_t seen = 0;
  uint32_t since = 1000;
  bool holding = false;
  uint64_t start_ns = 0, pipes0 = 0;
  uint32_t held = 0;
  uint64_t holds = 0, held_total = 0, forced = 0, max_ms = 0;
};
Xps360HoldState xps360_hold;
uint64_t Xps360HoldNowNs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}
// At the swap: whether this frame keeps the last complete one on screen.
bool Xps360FrameHold() {
  Xps360HoldState& h = xps360_hold;
  const uint64_t n = xps360_5n_incomplete;
  const uint64_t d = n - h.seen;
  h.seen = n;
  if (!cvars::ps5_frame_hold) {
    return false;
  }
  h.since = d ? 0 : std::min(h.since + 1, uint32_t(1000));
  const uint64_t now = Xps360HoldNowNs();
  const uint64_t pipes = xe::xps360_stats::pipeline_count.load();
  if (h.since <= cvars::ps5_frame_hold_after) {
    if (!h.holding) {
      h.holding = true;
      h.start_ns = now;
      h.held = 0;
      h.pipes0 = pipes;
      ++h.holds;
    }
    if (now - h.start_ns < uint64_t(cvars::ps5_frame_hold_max_ms) * 1000000) {
      ++h.held;
      ++h.held_total;
      return true;
    }
    ++h.forced;
    XELOGI("XPS360 5n hold: limit {} ms after {} frames, frame shown anyway "
           "({} skipped draws in it); {} pipelines compiled meanwhile",
           cvars::ps5_frame_hold_max_ms, h.held, d, pipes - h.pipes0);
    h.start_ns = now;
    h.held = 0;
    h.pipes0 = pipes;
    return false;
  }
  if (h.holding) {
    h.holding = false;
    const uint64_t ms = (now - h.start_ns) / 1000000;
    h.max_ms = std::max(h.max_ms, ms);
    XELOGI("XPS360 5n hold: {} frames held, {} ms (last complete frame on "
           "screen); {} pipelines compiled meanwhile; totals {} holds, {} "
           "frames, longest {} ms, {} shown at the limit",
           h.held, ms, pipes - h.pipes0, h.holds, h.held_total, h.max_ms,
           h.forced);
  }
  return false;
}
}  // namespace
#include "xenia/gpu/vulkan/xps360_ss3_cp.inc"  // XPS360 ss3 c-include
#include "xenia/gpu/vulkan/xps360_cc_meter.h"  // XPS360 cc-a c-include
DEFINE_bool(ps5_late_bind, true,  // XPS360 7s cvar
            "XPS360 7s: with the uber path off, a draw whose pipeline is "
            "still compiling is recorded anyway and binds its pipeline when "
            "the submission is replayed; the submission waits for the "
            "frame's new pipelines (built in parallel on the creation "
            "threads). No skipped draws, no incomplete frames. Off: 6h lean "
            "skips.",
            "XPS360");
DECLARE_uint32(ps5_sync_log_ms);  // XPS360 7s (6f cvar, defined below)
#include <thread>
#include <unordered_set>
namespace {
// XPS360 7s state (GPU thread): pipelines late-bound in the open submission.
std::vector<xe::gpu::vulkan::VulkanPipelineCache::Pipeline*> xps360_7s_late;
std::unordered_set<const void*> xps360_7s_late_set;
struct Xps360LateStats {
  uint64_t draws = 0, pipelines = 0, waits = 0, failed = 0, lines = 0;
  double wait_ms = 0.0, max_ms = 0.0;
  uint64_t last_ns = 0, waits_at_line = 0;
} xps360_7s;
uint64_t Xps360LateNowNs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}
// A late-bound draw: its pipeline goes to the front of the creation queue
// once per submission.
void Xps360LateNote(xe::gpu::vulkan::VulkanPipelineCache& cache,
                    xe::gpu::vulkan::VulkanPipelineCache::Pipeline* p) {
  ++xps360_7s.draws;
  if (xps360_7s_late_set.insert(p).second) {
    xps360_7s_late.push_back(p);
    ++xps360_7s.pipelines;
    cache.Xps360PrioritizePipeline(p);
  }
}
// At the end of a submission, before its replay: every late-bound pipeline
// is built (or failed). Newest first, so the GPU thread builds what the
// creation threads haven't taken yet.
void Xps360LateAwait(xe::gpu::vulkan::VulkanPipelineCache& cache,
                     uint64_t submission, uint64_t frame) {
  if (xps360_7s_late.empty()) {
    return;
  }
  const uint64_t t0 = Xps360LateNowNs();
  uint32_t waited = 0, failed = 0;
  bool xps360_pc_boosted = false;  // XPS360 pc late
  for (auto it = xps360_7s_late.rbegin(); it != xps360_7s_late.rend(); ++it) {
    xe::gpu::vulkan::VulkanPipelineCache::Pipeline* p = *it;
    if (p->pipeline.load(std::memory_order_acquire) != VK_NULL_HANDLE) {
      continue;
    }
    ++waited;
    if (!xps360_pc_boosted) {  // XPS360 pc boost
      xps360_pc_boosted = cache.Xps360PcBoost(true);
    }
    for (uint32_t spin = 0;
         p->pipeline.load(std::memory_order_acquire) == VK_NULL_HANDLE &&
         p->creation_pending.load(std::memory_order_acquire);
         ++spin) {
      cache.ExpeditePipeline(p);
      if (p->pipeline.load(std::memory_order_acquire) != VK_NULL_HANDLE ||
          !p->creation_pending.load(std::memory_order_acquire)) {
        break;
      }
      if (Xps360LateNowNs() - t0 > 20000000000ull) {
        break;  // 20 s: replayed without it (its draws dropped).
      }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    if (p->pipeline.load(std::memory_order_acquire) == VK_NULL_HANDLE) {
      ++failed;
    }
  }
  if (xps360_pc_boosted) {  // XPS360 pc restore
    cache.Xps360PcBoost(false);
  }
  const uint64_t now = Xps360LateNowNs();
  const double ms = double(now - t0) / 1e6;
  const uint32_t count = uint32_t(xps360_7s_late.size());
  xps360_7s_late.clear();
  xps360_7s_late_set.clear();
  if (failed) {
    xps360_7s.failed += failed;
    XELOGW("XPS360 7s failed: {} late-bound pipelines not built at "
           "submission {} (their draws dropped); {} so far",
           failed, submission, xps360_7s.failed);
  }
  if (!waited) {
    return;
  }
  ++xps360_7s.waits;
  xps360_7s.wait_ms += ms;
  xps360_7s.max_ms = std::max(xps360_7s.max_ms, ms);
  if (cvars::ps5_sync_log_ms && ms >= double(cvars::ps5_sync_log_ms) &&
      xps360_7s.lines < 200) {
    ++xps360_7s.lines;
    XELOGI("XPS360 7s late: submission {} (frame {}) waited {:.1f} ms for {} "
           "of its {} late-bound pipelines",
           submission, frame, ms, waited, count);
  }
  if (now - xps360_7s.last_ns >= 5000000000ull &&
      xps360_7s.waits != xps360_7s.waits_at_line) {
    xps360_7s.last_ns = now;
    xps360_7s.waits_at_line = xps360_7s.waits;
    XELOGI("XPS360 7s totals: {} late-bound draws, {} pipelines, {} "
           "submissions waited {:.0f} ms (longest {:.1f} ms), {} failed{}",
           xps360_7s.draws, xps360_7s.pipelines, xps360_7s.waits,
           xps360_7s.wait_ms, xps360_7s.max_ms, xps360_7s.failed,
           cache.Xps360PcSummary());  // XPS360 pc totals
  }
}
}  // namespace
DEFINE_bool(ps5_occlusion_skip, true,  // XPS360 6j cvars
            "XPS360 6j: an occlusion-query draw whose pipeline isn't ready is "
            "skipped (created on the creation threads) and its report counts "
            "as visible (last real result, at least 1 sample) instead of "
            "waiting for the pipeline on the GPU thread.",
            "XPS360");
DEFINE_bool(ps5_7w_zc_open_only, true,  // XPS360 7w cvar
            "XPS360 7w: a zero-copy fence hold (7u) waits only for a "
            "submission that was really opened; a draw that recorded nothing "
            "while none was open no longer holds the fence for the 1 s "
            "backstop. Off: as 7u.",
            "XPS360");
DEFINE_uint32(ps5_lean_hold_rearm_frames, 60,  // XPS360 7u re-arm cvar
              "XPS360 7u: after a lean hold reached its limit, holds are "
              "allowed again after this many frames even without a clean "
              "frame in between; 0 = only after a clean frame (before).",
              "XPS360");
DEFINE_uint32(ps5_lean_hold_frames, 2,
              "XPS360 6j: with the hold off, a frame with a risky skipped draw "
              "(a draw Edge would wait for, or a full-screen pass) is not "
              "shown for at most this many frames in a row; 0 = off.",
              "XPS360");
DEFINE_uint32(ps5_lean_hold_scene_frames, 16,  // XPS360 6s scene frames
              "XPS360 6j: the same limit when the first held frame had at "
              "least ps5_lean_hold_scene_skips risky skips (a scene cut). "
              "6s: 16 (was 6).",
              "XPS360");
DEFINE_uint32(ps5_lean_hold_skips, 16,  // XPS360 6s any-skip cvar
              "XPS360 6s: a frame with at least this many skipped draws of "
              "any kind (pipeline not ready, no uber) is held like a frame "
              "with a risky skip (6j limits). 0 = only 6j's risky skips.",
              "XPS360");
DEFINE_uint32(ps5_8h_hold_max_ms, 0,  // XPS360 8h hold time cvar
              "XPS360 8h: a 6j lean hold shows the frame anyway once it has "
              "held this many ms (on top of its frame limit); 0 = frames only. "
              "Default 0 (off) until the check set passes; was 250.",
              "XPS360");
DEFINE_uint32(ps5_lean_hold_scene_skips, 8,
              "XPS360 6j: risky skips in one frame that make it a scene cut.",
              "XPS360");
#include <unordered_set>
namespace {
// GPU thread. Risky skipped draws (counter), occlusion skips, lean holds.
uint64_t xps360_6j_risky = 0, xps360_6j_risky_logged = 0;
uint64_t xps360_6j_occlusion = 0;
std::unordered_set<const void*> xps360_6j_prioritized;
struct Xps360LeanHoldState {
  uint64_t seen = 0;
  uint32_t streak = 0, limit = 0, first_skips = 0;
  bool spent = false;
  uint64_t start_ns = 0, holds = 0, held_total = 0, at_limit = 0;
};
Xps360LeanHoldState xps360_6j_hold;
// At a skip: a draw whose skip leaves a wrong picture.
void Xps360RiskySkip(xe::gpu::vulkan::VulkanPipelineCache& cache,
                     xe::gpu::vulkan::VulkanPipelineCache::Pipeline* pipeline,
                     const char* why, const xe::gpu::RenderTargetCache& rtc,
                     uint64_t vs, uint64_t ps, uint32_t vertices) {
  ++xps360_6j_risky;
  const bool prio = xps360_6j_prioritized.size() < 65536 &&
                    xps360_6j_prioritized.insert(pipeline).second &&
                    cache.Xps360PrioritizePipeline(pipeline);
  if (++xps360_6j_risky_logged <= 32 ||
      !(xps360_6j_risky_logged & 1023)) {
    XELOGI("XPS360 6j risky skip: {} into {}, VS {:016X} PS {:016X}, {} "
           "vertices; pipeline {}; {} so far",
           why, rtc.GetLastUpdateDrawTargetName(), vs, ps, vertices,
           prio ? "moved to the front" : "already in front / building",
           xps360_6j_risky_logged);
  }
}
void Xps360OcclusionSkip(uint64_t vs, uint64_t ps) {
  ++xps360_6j_occlusion;
  if (xps360_6j_occlusion <= 16 || !(xps360_6j_occlusion & 1023)) {
    XELOGI("XPS360 6j occlusion: draw skipped (pipeline not ready, VS "
           "{:016X} PS {:016X}), its report counts as visible; {} so far",
           vs, ps, xps360_6j_occlusion);
  }
}
// At the swap: whether this frame keeps the last shown one on screen.
bool Xps360LeanHold() {
  Xps360LeanHoldState& h = xps360_6j_hold;
  uint64_t d = xps360_6j_risky - h.seen;
  h.seen = xps360_6j_risky;
  {
    // XPS360 6s any-skip hold: many skipped draws of any kind count too.
    static uint64_t xps360_6s_any_seen = 0;
    const uint64_t xps360_any = xps360_5n_incomplete - xps360_6s_any_seen;
    xps360_6s_any_seen = xps360_5n_incomplete;
    if (cvars::ps5_lean_hold_skips && xps360_any >= cvars::ps5_lean_hold_skips) {
      d = std::max(d, xps360_any);
    }
  }
  if (!cvars::ps5_lean_hold_frames || cvars::ps5_frame_hold) {
    h.streak = 0;
    h.spent = false;
    return false;
  }
  const uint64_t now = Xps360HoldNowNs();
  if (!d) {
    if (h.streak) {
      XELOGI("XPS360 6j hold: {} frames held, {} ms ({} risky skips in the "
             "first); totals {} holds, {} frames, {} shown at the limit",
             h.streak, (now - h.start_ns) / 1000000, h.first_skips, h.holds,
             h.held_total, h.at_limit);
    }
    h.streak = 0;
    h.spent = false;
    return false;
  }
  if (h.spent) {
    // XPS360 7u re-arm: frames since the limit was reached.
    static uint64_t xps360_7u_spent_at = 0;
    static uint64_t xps360_7u_spent_frames = 0;
    if (xps360_7u_spent_at != h.at_limit) {
      xps360_7u_spent_at = h.at_limit;
      xps360_7u_spent_frames = 0;
    }
    if (!cvars::ps5_lean_hold_rearm_frames ||
        ++xps360_7u_spent_frames < cvars::ps5_lean_hold_rearm_frames) {
      return false;
    }
    h.spent = false;
  }
  if (!h.streak) {
    h.first_skips = uint32_t(std::min<uint64_t>(d, UINT32_MAX));
    h.limit = d >= cvars::ps5_lean_hold_scene_skips
                  ? std::max(cvars::ps5_lean_hold_scene_frames,
                             cvars::ps5_lean_hold_frames)
                  : cvars::ps5_lean_hold_frames;
    h.start_ns = now;
    ++h.holds;
  }
  // XPS360 8h hold time: never longer than ps5_8h_hold_max_ms.
  if (h.streak < h.limit &&
      (!h.streak || !cvars::ps5_8h_hold_max_ms ||
       now - h.start_ns < uint64_t(cvars::ps5_8h_hold_max_ms) * 1000000ull)) {
    ++h.streak;
    ++h.held_total;
    return true;
  }
  ++h.at_limit;
  XELOGI("XPS360 6j hold: limit {} frames reached ({} ms, {} risky skips in "
         "the first, {} in this one), frames shown again until a clean one",
         h.limit, (now - h.start_ns) / 1000000, h.first_skips, d);
  h.streak = 0;
  h.spent = true;
  return false;
}
}  // namespace
// XPS360 6f block: draws with a reason to wait, off the GPU thread.
DEFINE_uint32(ps5_async_wait_draws, 5,  // XPS360 6f r2 cvar (bit 2)
              "XPS360: draws Edge compiles on the GPU thread only because "
              "their vertex shader is new (new memexport VS, or new VS into a "
              "render target not drawn recently) are created on the creation "
              "threads, skipped and their frame held until they draw for real, "
              "when the uber path can't take them. Bit 0: tessellated draws; "
              "bit 1: any other; bit 2: uber candidates the uber path "
              "could not draw (modules not ready). 0 = Edge (compile on the "
              "GPU thread).",  // XPS360 6f r2 help
              "XPS360");
DEFINE_uint32(ps5_sync_log_ms, 20,
              "XPS360: log each draw whose pipeline work on the GPU thread "
              "(sync compile or awaited pipeline) took at least this many ms "
              "('XPS360 6f sync'); 0 = off.",
              "XPS360");
namespace {
struct Xps360SyncStats {
  // Per (kind, reason): draws and ms of GPU-thread pipeline work >= the log
  // threshold, since the last totals line.
  const char* kind[12] = {};
  const char* reason[12] = {};
  uint32_t n[12] = {};
  double ms[12] = {};
  uint32_t lines = 0;
  // Draws sent to the creation threads instead (tessellated, other).
  uint64_t async_tess = 0, async_other = 0;
  uint64_t async_fallback = 0;  // XPS360 6f r2 stat: uber fallbacks skipped.
  // Frames held for debts; debts cleared by a real draw / ready but not
  // drawn again / pipeline failed / timed out.
  uint64_t debt_frames = 0, debt_drawn = 0, debt_not_again = 0,
           debt_failed = 0, debt_timeout = 0;
  uint64_t last_ns = 0;
  bool any = false;
};
Xps360SyncStats xps360_6f;
struct Xps360Debt {
  const std::atomic<VkPipeline>* pipeline;
  const std::atomic<bool>* pending;
  uint64_t vs;
  uint64_t start_ns;
  uint32_t ready_swaps;
};
std::vector<Xps360Debt> xps360_6f_debt;
double Xps360TicksMs(uint64_t ticks) {
  return double(ticks) * 1000.0 / double(xe::Clock::QueryHostTickFrequency());
}
bool Xps360NewVsReason(const char* reason) {
  return reason && (!std::strcmp(reason, "new memexport VS") ||
                    !std::strcmp(reason, "new VS, not drawn recently"));
}
void Xps360SyncNote(const char* kind, double ms, const char* reason,
                    const std::string& target, uint64_t vs, uint32_t vs_type,
                    uint32_t prim, uint64_t ps, bool uber_candidate) {
  Xps360SyncStats& s = xps360_6f;
  s.any = true;
  for (uint32_t i = 0; i < 12; ++i) {
    if (!s.kind[i] || (s.kind[i] == kind && s.reason[i] == reason)) {
      s.kind[i] = kind;
      s.reason[i] = reason;
      ++s.n[i];
      s.ms[i] += ms;
      break;
    }
  }
  if (s.lines < 400) {
    ++s.lines;
    XELOGI(
        "XPS360 6f sync: {} {:.1f} ms on the GPU thread for a draw into {} "
        "({}): VS {:016X} type {} prim {}, PS {:016X}, uber candidate {}",
        kind, ms, target, reason, vs, vs_type, prim, ps,
        uber_candidate ? 1 : 0);
  }
}
void Xps360DebtAdd(const xe::gpu::vulkan::VulkanPipelineCache::Pipeline* p,
                   uint64_t vs) {
  for (const Xps360Debt& d : xps360_6f_debt) {
    if (d.pipeline == &p->pipeline) {
      return;
    }
  }
  if (xps360_6f_debt.size() >= 64) {
    return;
  }
  xps360_6f_debt.push_back({&p->pipeline, &p->creation_pending, vs,
                            Xps360HoldNowNs(), 0});
}
void Xps360DebtDrawn(const std::atomic<VkPipeline>* p) {
  for (size_t i = 0; i < xps360_6f_debt.size(); ++i) {
    if (xps360_6f_debt[i].pipeline == p) {
      xps360_6f_debt[i] = xps360_6f_debt.back();
      xps360_6f_debt.pop_back();
      ++xps360_6f.debt_drawn;
      return;
    }
  }
}
// At the swap, before the 5n hold decision: open debts keep the frame held.
void Xps360AsyncWaitSwap() {
  Xps360SyncStats& s = xps360_6f;
  const uint64_t now = Xps360HoldNowNs();
  bool hold = false;
  for (size_t i = 0; i < xps360_6f_debt.size();) {
    Xps360Debt& d = xps360_6f_debt[i];
    const bool ready =
        d.pipeline->load(std::memory_order_acquire) != VK_NULL_HANDLE;
    const char* drop = nullptr;
    if (!ready && !d.pending->load(std::memory_order_acquire)) {
      drop = "pipeline failed";
      ++s.debt_failed;
    } else if (ready && ++d.ready_swaps > 2) {
      drop = "ready 2 frames, not drawn again";
      ++s.debt_not_again;
    } else if (now - d.start_ns >
               uint64_t(cvars::ps5_frame_hold_max_ms) * 1000000) {
      drop = "hold limit";
      ++s.debt_timeout;
    }
    if (drop) {
      XELOGI("XPS360 6f debt: VS {:016X} dropped after {} ms ({})", d.vs,
             (now - d.start_ns) / 1000000, drop);
      xps360_6f_debt[i] = xps360_6f_debt.back();
      xps360_6f_debt.pop_back();
      continue;
    }
    hold = true;
    ++i;
  }
  if (hold) {
    ++xps360_5n_incomplete;
    ++s.debt_frames;
  }
  if (!s.any || now - s.last_ns < 5000000000ull) {
    return;
  }
  s.last_ns = now;
  s.any = false;
  std::string t;
  for (uint32_t i = 0; i < 12 && s.kind[i]; ++i) {
    t += fmt::format("{} '{}' {} draws {:.0f} ms; ", s.kind[i], s.reason[i],
                     s.n[i], s.ms[i]);
    s.kind[i] = nullptr;
    s.reason[i] = nullptr;
    s.n[i] = 0;
    s.ms[i] = 0.0;
  }
  XELOGI(
      "XPS360 6f sync totals (5 s, >= {} ms each): {}| sent to the creation "
      "threads instead (total): tessellated {}, other {}, uber fallbacks {}; "
      "debts: frames held {}, drawn {}, not drawn again {}, failed {}, hold "
      "limit {}",  // XPS360 6f r2 totals
      cvars::ps5_sync_log_ms, t.empty() ? std::string("none ") : t,
      s.async_tess, s.async_other, s.async_fallback, s.debt_frames,
      s.debt_drawn,
      s.debt_not_again, s.debt_failed, s.debt_timeout);
}
}  // namespace
namespace {
// XPS360 4g: registers whose same-value write still does something
// (CommandProcessor::WriteRegister's special list).
inline bool Xps360SideEffectRegister(uint32_t index) {
  using namespace xe::gpu;
  return (index - uint32_t(XE_GPU_REG_SCRATCH_REG0) < 8) ||
         index == uint32_t(XE_GPU_REG_COHER_STATUS_HOST) ||
         (index - uint32_t(XE_GPU_REG_DC_LUT_RW_INDEX)) <=
             uint32_t(XE_GPU_REG_DC_LUT_30_COLOR - XE_GPU_REG_DC_LUT_RW_INDEX);
}
// XPS360 4g (fetch reuse): the snapshot of an uploaded fetch block; no libc
// memcpy call (no_builtin keeps the loop from becoming one).
__attribute__((noinline, no_builtin("memcpy"))) void Xps360CopyFetchBlock(
    uint32_t* dst, const uint32_t* src) {
  for (uint32_t i = 0; i < 6 * 32; i += 4) {
    dst[i] = src[i];
    dst[i + 1] = src[i + 1];
    dst[i + 2] = src[i + 2];
    dst[i + 3] = src[i + 3];
  }
}
}  // namespace
DEFINE_bool(ps5_shader_object_probe, false,  // XPS360 5s probe
            "XPS360: at GPU setup, draw with shader objects only (no "
            "pipeline) and log whether it worked (needs ps5_shader_objects).",
            "XPS360");
#include "xenia/gpu/vulkan/xps360_shader_object_probe.inc"
DEFINE_bool(ps5_uber_tfetch, false,  // XPS360 5t cvars
            "XPS360: ubershader texture fetch (bindless set also visible to "
            "vertex shaders); off until the uber path is integrated.",
            "XPS360");
DEFINE_bool(ps5_uber_tfetch_selftest, false,
            "XPS360: at GPU setup, compare the ubershader texture fetch with "
            "the SPIR-V translator on synthetic texture instructions (log "
            "'XPS360 5t selftest').",
            "XPS360");
DECLARE_bool(spirv_fine_derivatives);
#include "xenia/gpu/vulkan/xps360_uber_tfetch.inc"
#include "xenia/gpu/vulkan/xps360_uber_draw.inc"  // XPS360 5u code
#include "xenia/gpu/vulkan/xps360_ss_draw.inc"  // XPS360 ss c-include
#include "xenia/gpu/vulkan/xps360_bugrec.inc"  // XPS360 6a include
#include "xenia/gpu/vulkan/xps360_pq_swap.inc"  // XPS360 pq include
#include "xenia/gpu/vulkan/xps360_s5_meter.inc"  // XPS360 S5 include
#include "xenia/gpu/vulkan/xps360_a5_replay.inc"  // XPS360 A5 include
#include "xenia/gpu/vulkan/xps360_ds_draw_memo.inc"  // XPS360 DS include
DECLARE_bool(ps5_bindless_textures);  // XPS360 3g (app_ps5)
DECLARE_bool(ps5_5x_measure);  // XPS360 6n (texture_cache.cc)
DEFINE_bool(ps5_sampler_memo, true,  // XPS360 6n cvars
            "XPS360 6n: remember sampler parameters + the VkSampler per fetch "
            "constant words, skip the per-draw sampler lookups while the "
            "sampler is already used in this submission.",
            "GPU");
DECLARE_bool(ps5_skip_same_rt_update);  // XPS360 2z (app_ps5)
DECLARE_bool(execute_unclipped_draw_vs_on_cpu);  // XPS360 6w extent cvar
DEFINE_bool(ps5_rt_skip_extent_check, true,
            "XPS360 6w: 2z (ps5_skip_same_rt_update) never skips the render "
            "target update of a draw with clipping disabled, whose EDRAM "
            "extent Edge estimates from its vertices (a full-screen quad after "
            "a bar quad with the same state claimed only the bar's rows: torn "
            "frames, white flashes at scene cuts). Off: as before.",
            "GPU");
DECLARE_bool(ps5_small_resolve_sync);  // XPS360 2w (app_ps5)
DECLARE_bool(ps5_auto_readback);  // XPS360 3m (app_ps5)
DECLARE_uint32(ps5_auto_readback_max_kb);  // XPS360 3m (app_ps5)
DECLARE_bool(ps5_resolve_to_texture);  // XPS360 3m: 3d's switch
DECLARE_bool(ps5_skip_noop_draws);  // XPS360 2v (app_ps5)
DECLARE_bool(ps5_zc_fence_hold);  // XPS360 7u (gpu/command_processor.cc)
DECLARE_bool(ps5_pin_gpu_threads);  // XPS360 2u (app_ps5)
extern "C" int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
#include "xenia/base/threading.h"  // XPS360 2j
DECLARE_uint32(ps5_readback_max_kb);  // XPS360 1u (app_ps5)
// XPS360 8a cvars (resolution scaling; the scale is set in app_ps5)
DEFINE_bool(ps5_8a_scaled_mirror, true,
            "XPS360 8a: under zero-copy with a resolution scale above 1x, a "
            "scaled resolve the CPU may read (<= ps5_auto_readback_max_kb, or "
            "a destination the 6t read watch learned) is also written to guest "
            "RAM at 1x (GPU downscale); 3m staging takes only unscaled "
            "resolves.",
            "XPS360");
DECLARE_int32(draw_resolution_scale_x);  // XPS360 8a (boot log)
DECLARE_int32(draw_resolution_scale_y);  // XPS360 8a (boot log)
DEFINE_bool(ps5_auto_read_watch, true,  // XPS360 6t cvars
            "XPS360 6t: under zero-copy, a resolve the CPU has read within the "
            "last second (learned from read faults) gets Edge's read watch, so "
            "the CPU waits for its GPU work; others only as a probe "
            "(ps5_read_watch_new_frames, then every ps5_read_watch_probe_frames "
            "frames). Off: no watch (2p) unless ps5_zero_copy_read_watch.",
            "XPS360");
DEFINE_uint32(ps5_read_watch_new_frames, 120,
              "XPS360 6t: a destination seen for the first time is armed for "
              "this many frames (new render-to-texture targets, e.g. built "
              "while loading).",
              "XPS360");
DEFINE_uint32(ps5_read_watch_probe_frames, 120,
              "XPS360 6t: an unread destination is armed again (probe) once "
              "every N frames; 0 = never after the first arms.",
              "XPS360");
DEFINE_bool(ps5_read_watch_probe_write_wait, false,
            "XPS360 6t: a CPU write through a probe arm also waits for the "
            "resolve (as Edge); off: only reads wait.",
            "XPS360");
DEFINE_bool(ps5_partial_resolve_prefill, true,  // XPS360 7g cvar
            "XPS360 7g: a staged small resolve (3m) whose rectangle covers "
            "only part of its destination range first fills its ring slot "
            "from guest RAM, so the copy back keeps the bytes around the "
            "rectangle. Off: stale ring bytes are copied over them (before "
            "7g).",
            "XPS360");
DEFINE_bool(ps5_rtt_real_pipeline, false,  // XPS360 7p cvar (OFF: see PROGRESS 7p)
            "XPS360 7p: draws into a render target whose resolved picture a "
            "texture fetch has read (render to texture) never use an uber "
            "stand-in or a skip; they wait for the real pipeline (expedited). "
            "OFF by default: Halo 3 fresh got GPU-thread compile stalls (4.7 s) "
            "and DOA4's black menu was not fixed by it.",
            "XPS360");
DEFINE_bool(ps5_rtt_standin_log, true,
            "XPS360 7g: log resolves that follow uber stand-in or skipped "
            "draws (diagnostic only).",
            "XPS360");
DEFINE_bool(ps5_ar_safe_copy, true,
            "XPS360 6t: the 3m late copy keeps 256-byte blocks the CPU wrote "
            "after the resolve, and fires the texture watches over the range "
            "when a texture load touched it while the copy was pending.",
            "XPS360");
DECLARE_uint32(ps5_mid_frame_submit_draws);  // XPS360 3n (app_ps5)
#include "xenia/gpu/vulkan/xps360_8o_mf_auto.inc"  // XPS360 8o include
#include "xenia/gpu/vulkan/xps360_gpt_meter.inc"  // XPS360 gpt cvars include
#include "xenia/gpu/vulkan/xps360_ds2.inc"  // XPS360 ds2 code include
#include "xenia/gpu/vulkan/xps360_ds3.inc"  // XPS360 ds3 code include
#include "xenia/gpu/vulkan/xps360_dp.inc"  // XPS360 dp code include
#include "xenia/gpu/vulkan/xps360_rp2.inc"  // XPS360 rp2 code include
#include "xenia/gpu/vulkan/xps360_rp3.inc"  // XPS360 rp3 code include
DECLARE_bool(gpu_debug_markers);
DECLARE_bool(memexport_enable);
DECLARE_bool(submit_on_primary_buffer_end);

DEFINE_bool(
    vulkan_dynamic_rendering, true,
    "Use VK_KHR_dynamic_rendering instead of traditional render passes. "
    "May improve or worsen performance depending on driver. Requires Vulkan "
    "1.3 or VK_KHR_dynamic_rendering extension support.",
    "Vulkan");

DEFINE_bool(vulkan_depth_bias_force_unorm, true,
            "Apply the depth bias in constant units on float depth buffers "
            "where VK_EXT_depth_bias_control supports it, so the bias keeps "
            "its absolute size at every depth. Otherwise, the bias unit of a "
            "float depth buffer shrinks with the depth, and decals may "
            "Z-fight, especially with reversed depth.",
            "Vulkan");

namespace xe {
namespace gpu {
namespace vulkan {

// Generated with `xb buildshaders`.
namespace shaders {
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/apply_gamma_pwl_cs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/apply_gamma_pwl_fxaa_luma_cs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/apply_gamma_table_cs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/apply_gamma_table_fxaa_luma_cs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/fxaa_cs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/fxaa_extreme_cs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/resolve_downscale_cs.h"
}  // namespace shaders

constexpr VkDescriptorPoolSize
    VulkanCommandProcessor::kDescriptorPoolSizeUniformBufferDynamic = {
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
        SpirvShaderTranslator::kConstantBufferCount*
            kLinkedTypeDescriptorPoolSetCount};

constexpr VkDescriptorPoolSize
    VulkanCommandProcessor::kDescriptorPoolSizeStorageBuffer = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kLinkedTypeDescriptorPoolSetCount};

constexpr VkDescriptorPoolSize
    VulkanCommandProcessor::kDescriptorPoolSizeStorageBufferAndImage[2] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kLinkedTypeDescriptorPoolSetCount},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kLinkedTypeDescriptorPoolSetCount}};

// 2x descriptors for texture images because of unsigned and signed bindings.
constexpr VkDescriptorPoolSize
    VulkanCommandProcessor::kDescriptorPoolSizeTextures[2] = {
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         2 * kLinkedTypeDescriptorPoolSetCount},
        {VK_DESCRIPTOR_TYPE_SAMPLER, kLinkedTypeDescriptorPoolSetCount},
};

VulkanCommandProcessor::VulkanCommandProcessor(
    VulkanGraphicsSystem* graphics_system, kernel::KernelState* kernel_state)
    : CommandProcessor(graphics_system, kernel_state),
      completion_timeline_(static_cast<const ui::vulkan::VulkanProvider*>(
                               graphics_system->provider())
                               ->vulkan_device(),
                           "cp"),
      deferred_command_buffer_(*this),
      transient_descriptor_allocator_uniform_buffer_(
          static_cast<const ui::vulkan::VulkanProvider*>(
              graphics_system->provider())
              ->vulkan_device(),
          &kDescriptorPoolSizeUniformBufferDynamic, 1,
          kLinkedTypeDescriptorPoolSetCount),
      transient_descriptor_allocator_storage_buffer_(
          static_cast<const ui::vulkan::VulkanProvider*>(
              graphics_system->provider())
              ->vulkan_device(),
          &kDescriptorPoolSizeStorageBuffer, 1,
          kLinkedTypeDescriptorPoolSetCount),
      transient_descriptor_allocator_storage_buffer_and_image_(
          static_cast<const ui::vulkan::VulkanProvider*>(
              graphics_system->provider())
              ->vulkan_device(),
          kDescriptorPoolSizeStorageBufferAndImage, 2,
          kLinkedTypeDescriptorPoolSetCount),
      transient_descriptor_allocator_textures_(
          static_cast<const ui::vulkan::VulkanProvider*>(
              graphics_system->provider())
              ->vulkan_device(),
          kDescriptorPoolSizeTextures,
          uint32_t(xe::countof(kDescriptorPoolSizeTextures)),
          kLinkedTypeDescriptorPoolSetCount) {}

VulkanCommandProcessor::~VulkanCommandProcessor() = default;

void VulkanCommandProcessor::UpdateDebugMarkersEnabled() {
  // Enable debug markers if the CVAR is set or RenderDoc is detected.
  debug_markers_enabled_ = IsGpuDebugMarkersEnabled();
}

void VulkanCommandProcessor::PushDebugMarker(const char* format, ...) {
  if (!debug_markers_enabled_) {
    return;
  }
  char label[256];
  va_list args;
  va_start(args, format);
  vsnprintf(label, sizeof(label), format, args);
  va_end(args);
  deferred_command_buffer_.CmdVkBeginDebugUtilsLabelEXT(label);
}

void VulkanCommandProcessor::PopDebugMarker() {
  if (!debug_markers_enabled_) {
    return;
  }
  deferred_command_buffer_.CmdVkEndDebugUtilsLabelEXT();
}

void VulkanCommandProcessor::InsertDebugMarker(const char* format, ...) {
  if (!debug_markers_enabled_) {
    return;
  }
  char label[256];
  va_list args;
  va_start(args, format);
  vsnprintf(label, sizeof(label), format, args);
  va_end(args);
  deferred_command_buffer_.CmdVkInsertDebugUtilsLabelEXT(label);
}

void VulkanCommandProcessor::ClearCaches() {
  CommandProcessor::ClearCaches();
  cache_clear_requested_ = true;
}

void VulkanCommandProcessor::InvalidateGpuMemory() {
  shared_memory_->InvalidateAllPages();
}

void VulkanCommandProcessor::ClearReadbackBuffers() {
  if (AwaitAllQueueOperationsCompletion()) {
    ClearReadbackStagingBuffers();
    // Their staging buffers are gone, so there is nothing left to copy out.
    memexport_staged_.clear();
  }
}

void VulkanCommandProcessor::TracePlaybackWroteMemory(uint32_t base_ptr,
                                                      uint32_t length) {
  shared_memory_->MemoryInvalidationCallback(base_ptr, length, true);
  primitive_processor_->MemoryInvalidationCallback(base_ptr, length, true);
}

void VulkanCommandProcessor::InitializeShaderStorage(
    const std::filesystem::path& cache_root, uint32_t title_id, bool blocking,
    std::function<void()> completion_callback) {
  CommandProcessor::InitializeShaderStorage(cache_root, title_id, blocking,
                                            nullptr);
  pipeline_cache_->InitializeShaderStorage(cache_root, title_id, blocking,
                                           std::move(completion_callback));
}

void VulkanCommandProcessor::RestoreEdramSnapshot(const void* snapshot) {
  // Starting a new frame because descriptors may be needed.
  if (!BeginSubmission(true)) {
    return;
  }
  render_target_cache_->RestoreEdramSnapshot(snapshot);
}

void VulkanCommandProcessor::PollCompletedSubmission() {
  // Strict ZPD can skip unnecessary work here that can wait for the next full
  // CheckSubmissionCompletionAndDeviceLoss and it's not needed for retirement.
  if (device_lost_) {
    return;
  }
  completion_timeline_.AwaitSubmissionAndUpdateCompleted(
      GetCompletedSubmission());
  PumpQueryResolves();
}

std::string VulkanCommandProcessor::MakeTitleStateSuffix() const {
  if (!render_target_cache_) {
    return {};
  }
  std::ostringstream suffix;
  switch (render_target_cache_->GetPath()) {
    case RenderTargetCache::Path::kHostRenderTargets:
      suffix << " - FBO";
      break;
    case RenderTargetCache::Path::kPixelShaderInterlock:
      suffix << " - FSI";
      break;
    default:
      break;
  }
  uint32_t draw_resolution_scale_x =
      texture_cache_ ? texture_cache_->draw_resolution_scale_x() : 1;
  uint32_t draw_resolution_scale_y =
      texture_cache_ ? texture_cache_->draw_resolution_scale_y() : 1;
  if (draw_resolution_scale_x > 1 || draw_resolution_scale_y > 1) {
    suffix << ' ' << draw_resolution_scale_x << 'x' << draw_resolution_scale_y;
  }
  return suffix.str();
}

bool VulkanCommandProcessor::SetupContext() {
  if (!CommandProcessor::SetupContext()) {
    XELOGE("Failed to initialize base command processor context");
    return false;
  }

  // Check if debug markers should be enabled (CVAR or RenderDoc detection).
  UpdateDebugMarkersEnabled();
  if (debug_markers_enabled_) {
    XELOGI("GPU debug markers enabled for RenderDoc/debug tools");
  }

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  const ui::vulkan::VulkanDevice::Properties& device_properties =
      vulkan_device->properties();

  // The unconditional inclusion of the vertex shader stage also covers the case
  // of manual index / factor buffer fetch (the system constants and the shared
  // memory are needed for that) in the tessellation vertex shader when
  // fullDrawIndexUint32 is not supported.
  guest_shader_pipeline_stages_ = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
  guest_shader_vertex_stages_ = VK_SHADER_STAGE_VERTEX_BIT;
  if (device_properties.tessellationShader) {
    guest_shader_pipeline_stages_ |=
        VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT;
    guest_shader_vertex_stages_ |= VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
  }
  if (!device_properties.vertexPipelineStoresAndAtomics) {
    // For memory export from vertex shaders converted to compute shaders.
    guest_shader_pipeline_stages_ |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    guest_shader_vertex_stages_ |= VK_SHADER_STAGE_COMPUTE_BIT;
  }

  // 16384 is bigger than any single uniform buffer that Xenia needs, but is the
  // minimum maxUniformBufferRange, thus the safe minimum amount.
  uniform_buffer_pool_ = std::make_unique<ui::vulkan::VulkanUploadBufferPool>(
      vulkan_device, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
      xe::align(std::max(ui::GraphicsUploadBufferPool::kDefaultPageSize,
                         size_t(16384)),
                size_t(device_properties.minUniformBufferOffsetAlignment)));

  // Descriptor set layouts that don't depend on the setup of other subsystems.
  VkShaderStageFlags guest_shader_stages =
      guest_shader_vertex_stages_ | VK_SHADER_STAGE_FRAGMENT_BIT;
  // Empty.
  VkDescriptorSetLayoutCreateInfo descriptor_set_layout_create_info;
  descriptor_set_layout_create_info.sType =
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  descriptor_set_layout_create_info.pNext = nullptr;
  descriptor_set_layout_create_info.flags = 0;
  descriptor_set_layout_create_info.bindingCount = 0;
  descriptor_set_layout_create_info.pBindings = nullptr;
  if (dfn.vkCreateDescriptorSetLayout(
          device, &descriptor_set_layout_create_info, nullptr,
          &descriptor_set_layout_empty_) != VK_SUCCESS) {
    XELOGE("Failed to create an empty Vulkan descriptor set layout");
    return false;
  }
  // Guest draw constants.
  VkDescriptorSetLayoutBinding descriptor_set_layout_bindings_constants
      [SpirvShaderTranslator::kConstantBufferCount] = {};
  for (uint32_t i = 0; i < SpirvShaderTranslator::kConstantBufferCount; ++i) {
    VkDescriptorSetLayoutBinding& constants_binding =
        descriptor_set_layout_bindings_constants[i];
    constants_binding.binding = i;
    constants_binding.descriptorType =
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    constants_binding.descriptorCount = 1;
    constants_binding.pImmutableSamplers = nullptr;
  }
  descriptor_set_layout_bindings_constants
      [SpirvShaderTranslator::kConstantBufferSystem]
          .stageFlags =
      // Visible to the vertex/domain stages for user clip planes and to the
      // control/eval/vertex stages for tessellation, plus the usual guest
      // stages.
      guest_shader_stages | guest_shader_vertex_stages_ |
      (device_properties.tessellationShader
           ? (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
              VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT)
           : 0) |
      (device_properties.geometryShader ? VK_SHADER_STAGE_GEOMETRY_BIT : 0);
  descriptor_set_layout_bindings_constants
      [SpirvShaderTranslator::kConstantBufferFloatVertex]
          .stageFlags = guest_shader_vertex_stages_;
  descriptor_set_layout_bindings_constants
      [SpirvShaderTranslator::kConstantBufferFloatPixel]
          .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
  descriptor_set_layout_bindings_constants
      [SpirvShaderTranslator::kConstantBufferBoolLoop]
          .stageFlags = guest_shader_stages;
  descriptor_set_layout_bindings_constants
      [SpirvShaderTranslator::kConstantBufferFetch]
          .stageFlags = guest_shader_stages;
  descriptor_set_layout_bindings_constants
      [SpirvShaderTranslator::kConstantBufferTextureIndices]
          .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;  // XPS360 3g
  descriptor_set_layout_create_info.bindingCount =
      uint32_t(xe::countof(descriptor_set_layout_bindings_constants));
  descriptor_set_layout_create_info.pBindings =
      descriptor_set_layout_bindings_constants;
  if (dfn.vkCreateDescriptorSetLayout(
          device, &descriptor_set_layout_create_info, nullptr,
          &descriptor_set_layout_constants_) != VK_SUCCESS) {
    XELOGE(
        "Failed to create a Vulkan descriptor set layout for guest draw "
        "constant buffers");
    return false;
  }
  // Transient: one storage buffer. Kept identically defined to the render
  // target cache's storage buffer layout - sets from both are bound into the
  // same slots, and stage flags are part of layout compatibility.
  VkDescriptorSetLayoutBinding descriptor_set_layout_binding_transient;
  descriptor_set_layout_binding_transient.binding = 0;
  descriptor_set_layout_binding_transient.descriptorType =
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  descriptor_set_layout_binding_transient.descriptorCount = 1;
  descriptor_set_layout_binding_transient.stageFlags =
      VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;
  descriptor_set_layout_binding_transient.pImmutableSamplers = nullptr;
  descriptor_set_layout_create_info.bindingCount = 1;
  descriptor_set_layout_create_info.pBindings =
      &descriptor_set_layout_binding_transient;
  if (dfn.vkCreateDescriptorSetLayout(
          device, &descriptor_set_layout_create_info, nullptr,
          &descriptor_set_layouts_single_transient_[size_t(
              SingleTransientDescriptorLayout::kStorageBuffer)]) !=
      VK_SUCCESS) {
    XELOGE(
        "Failed to create a Vulkan descriptor set layout for a storage buffer");
    return false;
  }
  // Transient: the texture load scratch buffer plus the image the compute blit
  // writes, replacing vkCmdCopyBufferToImage.
  VkDescriptorSetLayoutBinding
      descriptor_set_layout_bindings_storage_buffer_and_image[2] = {};
  descriptor_set_layout_bindings_storage_buffer_and_image[0].binding = 0;
  descriptor_set_layout_bindings_storage_buffer_and_image[0].descriptorType =
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  descriptor_set_layout_bindings_storage_buffer_and_image[0].descriptorCount =
      1;
  descriptor_set_layout_bindings_storage_buffer_and_image[0].stageFlags =
      VK_SHADER_STAGE_COMPUTE_BIT;
  descriptor_set_layout_bindings_storage_buffer_and_image[1].binding = 1;
  descriptor_set_layout_bindings_storage_buffer_and_image[1].descriptorType =
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  descriptor_set_layout_bindings_storage_buffer_and_image[1].descriptorCount =
      1;
  descriptor_set_layout_bindings_storage_buffer_and_image[1].stageFlags =
      VK_SHADER_STAGE_COMPUTE_BIT;
  descriptor_set_layout_create_info.bindingCount = 2;
  descriptor_set_layout_create_info.pBindings =
      descriptor_set_layout_bindings_storage_buffer_and_image;
  if (dfn.vkCreateDescriptorSetLayout(
          device, &descriptor_set_layout_create_info, nullptr,
          &descriptor_set_layouts_single_transient_[size_t(
              SingleTransientDescriptorLayout::
                  kStorageBufferAndStorageImage)]) != VK_SUCCESS) {
    XELOGE(
        "Failed to create a Vulkan descriptor set layout for a storage buffer "
        "and a storage image");
    return false;
  }

  shared_memory_ = std::make_unique<VulkanSharedMemory>(
      *this, *memory_, trace_writer_, guest_shader_pipeline_stages_);
  if (!shared_memory_->Initialize()) {
    XELOGE("Failed to initialize shared memory");
    return false;
  }

  // Read-watch consumption tracking for resolves.
  InitResolveReadWatch();
  resolve_read_callback_ = memory_->RegisterPhysicalMemoryReadCallback(
      ResolveReadCallbackThunk, this);

  primitive_processor_ = std::make_unique<VulkanPrimitiveProcessor>(
      *register_file_, *memory_, trace_writer_, *shared_memory_, *this);
  if (!primitive_processor_->Initialize()) {
    XELOGE("Failed to initialize the geometric primitive processor");
    return false;
  }

  uint32_t shared_memory_binding_count_log2 =
      SpirvShaderTranslator::GetSharedMemoryStorageBufferCountLog2(
          device_properties.maxStorageBufferRange);
  uint32_t shared_memory_binding_count = UINT32_C(1)
                                         << shared_memory_binding_count_log2;

  // Requires the transient descriptor set layouts.
  // Get draw resolution scale and clamp based on device capabilities
  uint32_t draw_resolution_scale_x, draw_resolution_scale_y;
  bool draw_resolution_scale_not_clamped =
      TextureCache::GetConfigDrawResolutionScale(draw_resolution_scale_x,
                                                 draw_resolution_scale_y);
  // Check if sparse binding is supported for resolution scaling
  bool has_sparse_binding = device_properties.sparseBinding &&
                            device_properties.sparseResidencyBuffer;
  if (!TextureCache::ClampDrawResolutionScaleToMaxSupported(
          draw_resolution_scale_x, draw_resolution_scale_y, has_sparse_binding,
          0)) {
    draw_resolution_scale_not_clamped = false;
  }
  if (!draw_resolution_scale_not_clamped) {
    XELOGW(
        "The requested draw resolution scale is not supported by the device or "
        "the emulator, reducing to {}x{}",
        draw_resolution_scale_x, draw_resolution_scale_y);
  }

  render_target_cache_ = std::make_unique<VulkanRenderTargetCache>(
      *register_file_, *memory_, trace_writer_, draw_resolution_scale_x,
      draw_resolution_scale_y, *this);
  if (!render_target_cache_->Initialize(shared_memory_binding_count)) {
    XELOGE("Failed to initialize the render target cache");
    return false;
  }

  // Shared memory, EDRAM, and ZPD counter descriptor set layout.
  bool edram_fragment_shader_interlock =
      render_target_cache_->GetPath() ==
      RenderTargetCache::Path::kPixelShaderInterlock;
  zpd_hybrid_supported_ =
      cvars::occlusion_query_full_counters &&
      !edram_fragment_shader_interlock &&
      device_properties.fragmentStoresAndAtomics &&
      device_properties.sampleRateShading &&
      shared_memory_binding_count <
          device_properties.maxPerStageDescriptorStorageBuffers;
  bool zpd_counter_binding_used =
      edram_fragment_shader_interlock || zpd_hybrid_supported_;
  VkDescriptorSetLayoutBinding
      shared_memory_and_edram_descriptor_set_layout_bindings[3];
  shared_memory_and_edram_descriptor_set_layout_bindings[0].binding = 0;
  shared_memory_and_edram_descriptor_set_layout_bindings[0].descriptorType =
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  shared_memory_and_edram_descriptor_set_layout_bindings[0].descriptorCount =
      shared_memory_binding_count;
  shared_memory_and_edram_descriptor_set_layout_bindings[0].stageFlags =
      guest_shader_stages;
  shared_memory_and_edram_descriptor_set_layout_bindings[0].pImmutableSamplers =
      nullptr;
  VkDescriptorSetLayoutCreateInfo
      shared_memory_and_edram_descriptor_set_layout_create_info;
  shared_memory_and_edram_descriptor_set_layout_create_info.sType =
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  shared_memory_and_edram_descriptor_set_layout_create_info.pNext = nullptr;
  shared_memory_and_edram_descriptor_set_layout_create_info.flags = 0;
  shared_memory_and_edram_descriptor_set_layout_create_info.pBindings =
      shared_memory_and_edram_descriptor_set_layout_bindings;
  if (zpd_counter_binding_used) {
    // ZPD counter, used by FSI and hybrid queries.
    VkDescriptorSetLayoutBinding& zpd_counter_binding =
        shared_memory_and_edram_descriptor_set_layout_bindings[1];
    zpd_counter_binding.binding = 1;
    zpd_counter_binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    zpd_counter_binding.descriptorCount = 1;
    zpd_counter_binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    zpd_counter_binding.pImmutableSamplers = nullptr;
  }
  if (edram_fragment_shader_interlock) {
    // EDRAM.
    VkDescriptorSetLayoutBinding& edram_binding =
        shared_memory_and_edram_descriptor_set_layout_bindings[2];
    edram_binding.binding = 2;
    edram_binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    edram_binding.descriptorCount = 1;
    edram_binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    edram_binding.pImmutableSamplers = nullptr;
  }
  shared_memory_and_edram_descriptor_set_layout_create_info.bindingCount =
      1 + uint32_t(zpd_counter_binding_used) +
      uint32_t(edram_fragment_shader_interlock);
  if (dfn.vkCreateDescriptorSetLayout(
          device, &shared_memory_and_edram_descriptor_set_layout_create_info,
          nullptr,
          &descriptor_set_layout_shared_memory_and_edram_) != VK_SUCCESS) {
    XELOGE(
        "Failed to create a Vulkan descriptor set layout for the shared memory "
        "and the EDRAM");
    return false;
  }

  // XPS360 3g: decided before any translator exists - translated pixel
  // shaders and every guest pipeline layout depend on it.
  g_xps360_bindless_pixel_textures = false;
  xps360_bindless_ = false;
#if XE_PLATFORM_PS5
  if (cvars::ps5_bindless_textures && !Xps360BindlessCreate()) {
    XELOGW("XPS360 3g: bindless textures unavailable, using descriptor sets");
  }
  // XPS360 5u bindless: the uber draws' own use of the 3g set.
  xps360_bindless_uber_only_ = false;
  if (!xps360_bindless_ && cvars::ps5_uber && Xps360BindlessCreate()) {
    g_xps360_bindless_pixel_textures = false;
    xps360_bindless_uber_only_ = true;
  }
#endif
#if XE_PLATFORM_PS5
  Xps360Ds2Init();  // XPS360 ds2 init
#endif
  pipeline_cache_ = std::make_unique<VulkanPipelineCache>(
      *this, *register_file_, *render_target_cache_,
      guest_shader_vertex_stages_, zpd_hybrid_supported_);
  if (!pipeline_cache_->Initialize()) {
    XELOGE("Failed to initialize the graphics pipeline cache");
    return false;
  }

  // Requires the transient descriptor set layouts.
  // Use the same draw resolution scale as render target cache
  texture_cache_ = VulkanTextureCache::Create(
      *register_file_, *shared_memory_, draw_resolution_scale_x,
      draw_resolution_scale_y, *this, guest_shader_pipeline_stages_);
  if (!texture_cache_) {
    XELOGE("Failed to initialize the texture cache");
    return false;
  }
#if XE_PLATFORM_PS5
  {  // XPS360 8a (boot log): the resolution scale this launch really runs at.
    const uint32_t req_x =
        uint32_t(std::max(INT32_C(1), cvars::draw_resolution_scale_x));
    const uint32_t req_y =
        uint32_t(std::max(INT32_C(1), cvars::draw_resolution_scale_y));
    std::string why;
    if (draw_resolution_scale_x != req_x || draw_resolution_scale_y != req_y) {
      why = !has_sparse_binding
                ? " - FELL BACK: the Vulkan device has no sparse binding "
                  "(sparseBinding + sparseResidencyBuffer), which scaled "
                  "resolves need"
                : " - FELL BACK: above the emulator's maximum per axis";
    }
    const bool scaled =
        draw_resolution_scale_x > 1 || draw_resolution_scale_y > 1;
    const std::string memory =
        !scaled ? std::string("none (1x)")
        : texture_cache_->xps360_sparse_scaled_resolve()
            ? fmt::format("sparse buffers, 16 MB pieces on demand ({} MB "
                          "address space)",
                          (uint64_t(SharedMemory::kBufferSize) *
                           draw_resolution_scale_x * draw_resolution_scale_y) >>
                              20)
            : std::string("plain 256 MB buffers (sparse not used: "
                          "tiled_shared_memory off or sparse buffer creation "
                          "failed)");
    XELOGI("XPS360 8a resolution: {}x{} active = {}x{} from 1280x720; "
           "requested {}x{} ({}){}; scaled resolve memory: {}; EDRAM buffer "
           "{} MB; render path {}",
           draw_resolution_scale_x, draw_resolution_scale_y,
           1280 * draw_resolution_scale_x, 720 * draw_resolution_scale_y,
           req_x, req_y,
           xps360_8a_resolution_note[0] ? xps360_8a_resolution_note
                                        : "settings",
           why, memory,
           (uint64_t(xenos::kEdramSizeBytes) * draw_resolution_scale_x *
            draw_resolution_scale_y) >> 20,
           render_target_cache_->GetPath() ==
                   RenderTargetCache::Path::kHostRenderTargets
               ? "performance (host render targets)"
               : "accuracy (FSI)");
    // Bug clips (meta.txt): what really runs.
    const size_t used =
        strnlen(xps360_8a_resolution_note, sizeof(xps360_8a_resolution_note));
    std::snprintf(xps360_8a_resolution_note + used,
                  sizeof(xps360_8a_resolution_note) - used, " | active %ux%u%s",
                  draw_resolution_scale_x, draw_resolution_scale_y,
                  why.empty() ? "" : " (fell back)");
  }
#endif

  // Fallback for query segment normalization when no draw pinned a scale.
  zpd_draw_resolution_scale_x_ = draw_resolution_scale_x;
  zpd_draw_resolution_scale_y_ = draw_resolution_scale_y;

  // Holds the counter binding until the counter buffer replaces it. Queries
  // only open after that so shaders never index it and one slot is enough.
  const VkDeviceSize zpd_counter_sink_range = XenosZPDReport::kCounterSizeBytes;
  if (zpd_counter_binding_used &&
      !ui::vulkan::util::CreateDedicatedAllocationBuffer(
          vulkan_device, zpd_counter_sink_range,
          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
          ui::vulkan::util::MemoryPurpose::kDeviceLocal,
          zpd_counter_sink_buffer_, zpd_counter_sink_buffer_memory_)) {
    XELOGE("Failed to create the ZPD counter sink buffer");
    return false;
  }

  // Shared memory, EDRAM, and ZPD counter common bindings. A second set
  // (binding 0 -> host-imported buffer) is allocated for memexport routing when
  // the host buffer is available.
  const bool create_host_shared_memory_set =
      shared_memory_->host_buffer() != VK_NULL_HANDLE;
  const uint32_t shared_memory_set_count =
      create_host_shared_memory_set ? 2u : 1u;
  VkDescriptorPoolSize descriptor_pool_sizes[1];
  descriptor_pool_sizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  descriptor_pool_sizes[0].descriptorCount =
      shared_memory_set_count *
      (shared_memory_binding_count + uint32_t(edram_fragment_shader_interlock) +
       uint32_t(zpd_counter_binding_used));
  VkDescriptorPoolCreateInfo descriptor_pool_create_info;
  descriptor_pool_create_info.sType =
      VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  descriptor_pool_create_info.pNext = nullptr;
  descriptor_pool_create_info.flags = 0;
  descriptor_pool_create_info.maxSets = shared_memory_set_count;
  descriptor_pool_create_info.poolSizeCount = 1;
  descriptor_pool_create_info.pPoolSizes = descriptor_pool_sizes;
  if (dfn.vkCreateDescriptorPool(device, &descriptor_pool_create_info, nullptr,
                                 &shared_memory_and_edram_descriptor_pool_) !=
      VK_SUCCESS) {
    XELOGE(
        "Failed to create the Vulkan descriptor pool for shared memory and "
        "EDRAM");
    return false;
  }
  VkDescriptorSetAllocateInfo descriptor_set_allocate_info;
  descriptor_set_allocate_info.sType =
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  descriptor_set_allocate_info.pNext = nullptr;
  descriptor_set_allocate_info.descriptorPool =
      shared_memory_and_edram_descriptor_pool_;
  descriptor_set_allocate_info.descriptorSetCount = 1;
  descriptor_set_allocate_info.pSetLayouts =
      &descriptor_set_layout_shared_memory_and_edram_;
  if (dfn.vkAllocateDescriptorSets(device, &descriptor_set_allocate_info,
                                   &shared_memory_and_edram_descriptor_set_) !=
      VK_SUCCESS) {
    XELOGE(
        "Failed to allocate the Vulkan descriptor set for shared memory and "
        "EDRAM");
    return false;
  }
  if (create_host_shared_memory_set) {
    if (dfn.vkAllocateDescriptorSets(
            device, &descriptor_set_allocate_info,
            &shared_memory_host_and_edram_descriptor_set_) != VK_SUCCESS) {
      XELOGE(
          "Failed to allocate the host-imported Vulkan descriptor set for "
          "shared memory memexport routing");
      return false;
    }
  }
  // Writes binding 0 (shared memory, split across shared_memory_binding_count
  // sub-ranges) and, when used, binding 1 (ZPD counter placeholder) and
  // binding 2 (EDRAM, FSI only) of one shared-memory/EDRAM set.
  // shared_memory_buffer selects the device-local buffer or the host-imported
  // buffer.
  auto write_shared_memory_and_edram_set = [&](VkDescriptorSet set,
                                               VkBuffer shared_memory_buffer) {
    VkDescriptorBufferInfo
        shared_memory_descriptor_buffers_info[SharedMemory::kBufferSize /
                                              (128 << 20)];
    uint32_t shared_memory_binding_range =
        SharedMemory::kBufferSize >> shared_memory_binding_count_log2;
    for (uint32_t i = 0; i < shared_memory_binding_count; ++i) {
      VkDescriptorBufferInfo& info = shared_memory_descriptor_buffers_info[i];
      info.buffer = shared_memory_buffer;
      info.offset = shared_memory_binding_range * i;
      info.range = shared_memory_binding_range;
    }
    VkWriteDescriptorSet write_descriptor_sets[3];
    VkWriteDescriptorSet& write_shared_memory = write_descriptor_sets[0];
    write_shared_memory.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write_shared_memory.pNext = nullptr;
    write_shared_memory.dstSet = set;
    write_shared_memory.dstBinding = 0;
    write_shared_memory.dstArrayElement = 0;
    write_shared_memory.descriptorCount = shared_memory_binding_count;
    write_shared_memory.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write_shared_memory.pImageInfo = nullptr;
    write_shared_memory.pBufferInfo = shared_memory_descriptor_buffers_info;
    write_shared_memory.pTexelBufferView = nullptr;
    uint32_t write_count = 1;
    VkDescriptorBufferInfo zpd_counter_descriptor_buffer_info;
    if (zpd_counter_binding_used) {
      // ZPD counter - kept valid until the real counter buffer is ready.
      zpd_counter_descriptor_buffer_info.buffer = zpd_counter_sink_buffer_;
      zpd_counter_descriptor_buffer_info.offset = 0;
      zpd_counter_descriptor_buffer_info.range = zpd_counter_sink_range;
      VkWriteDescriptorSet& write_zpd_counter =
          write_descriptor_sets[write_count++];
      write_zpd_counter.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      write_zpd_counter.pNext = nullptr;
      write_zpd_counter.dstSet = set;
      write_zpd_counter.dstBinding = 1;
      write_zpd_counter.dstArrayElement = 0;
      write_zpd_counter.descriptorCount = 1;
      write_zpd_counter.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      write_zpd_counter.pImageInfo = nullptr;
      write_zpd_counter.pBufferInfo = &zpd_counter_descriptor_buffer_info;
      write_zpd_counter.pTexelBufferView = nullptr;
    }
    VkDescriptorBufferInfo edram_descriptor_buffer_info;
    if (edram_fragment_shader_interlock) {
      edram_descriptor_buffer_info.buffer =
          render_target_cache_->edram_buffer();
      edram_descriptor_buffer_info.offset = 0;
      edram_descriptor_buffer_info.range = VK_WHOLE_SIZE;
      VkWriteDescriptorSet& write_edram = write_descriptor_sets[write_count++];
      write_edram.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      write_edram.pNext = nullptr;
      write_edram.dstSet = set;
      write_edram.dstBinding = 2;
      write_edram.dstArrayElement = 0;
      write_edram.descriptorCount = 1;
      write_edram.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      write_edram.pImageInfo = nullptr;
      write_edram.pBufferInfo = &edram_descriptor_buffer_info;
      write_edram.pTexelBufferView = nullptr;
    }
    dfn.vkUpdateDescriptorSets(device, write_count, write_descriptor_sets, 0,
                               nullptr);
  };
  write_shared_memory_and_edram_set(shared_memory_and_edram_descriptor_set_,
                                    shared_memory_->buffer());
  if (create_host_shared_memory_set) {
    write_shared_memory_and_edram_set(
        shared_memory_host_and_edram_descriptor_set_,
        shared_memory_->host_buffer());
  }
  if (zpd_counter_binding_used) {
    zpd_counter_descriptor_buffer_ = zpd_counter_sink_buffer_;
    zpd_counter_descriptor_range_ = zpd_counter_sink_range;
  }

  // Swap objects.

  // Gamma ramp, either device-local and host-visible at once, or separate
  // device-local texel buffer and host-visible upload buffer.
  gamma_ramp_256_entry_table_current_frame_ = UINT32_MAX;
  gamma_ramp_pwl_current_frame_ = UINT32_MAX;
  // Try to create a device-local host-visible buffer first, to skip copying.
  constexpr uint32_t kGammaRampSize256EntryTable = sizeof(uint32_t) * 256;
  constexpr uint32_t kGammaRampSizePWL = sizeof(uint16_t) * 2 * 3 * 128;
  constexpr uint32_t kGammaRampSize =
      kGammaRampSize256EntryTable + kGammaRampSizePWL;
  VkBufferCreateInfo gamma_ramp_host_visible_buffer_create_info;
  gamma_ramp_host_visible_buffer_create_info.sType =
      VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  gamma_ramp_host_visible_buffer_create_info.pNext = nullptr;
  gamma_ramp_host_visible_buffer_create_info.flags = 0;
  gamma_ramp_host_visible_buffer_create_info.size =
      kGammaRampSize * kMaxFramesInFlight;
  gamma_ramp_host_visible_buffer_create_info.usage =
      VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT;
  gamma_ramp_host_visible_buffer_create_info.sharingMode =
      VK_SHARING_MODE_EXCLUSIVE;
  gamma_ramp_host_visible_buffer_create_info.queueFamilyIndexCount = 0;
  gamma_ramp_host_visible_buffer_create_info.pQueueFamilyIndices = nullptr;
  if (dfn.vkCreateBuffer(device, &gamma_ramp_host_visible_buffer_create_info,
                         nullptr, &gamma_ramp_buffer_) == VK_SUCCESS) {
    bool use_gamma_ramp_host_visible_buffer = false;
    VkMemoryRequirements gamma_ramp_host_visible_buffer_memory_requirements;
    dfn.vkGetBufferMemoryRequirements(
        device, gamma_ramp_buffer_,
        &gamma_ramp_host_visible_buffer_memory_requirements);
    uint32_t gamma_ramp_host_visible_buffer_memory_types =
        gamma_ramp_host_visible_buffer_memory_requirements.memoryTypeBits &
        (vulkan_device->memory_types().device_local &
         vulkan_device->memory_types().host_visible);
    VkMemoryAllocateInfo gamma_ramp_host_visible_buffer_memory_allocate_info;
    // Prefer a host-uncached (because it's write-only) memory type, but try a
    // host-cached host-visible device-local one as well.
    if (xe::bit_scan_forward(
            gamma_ramp_host_visible_buffer_memory_types &
                ~vulkan_device->memory_types().host_cached,
            &(gamma_ramp_host_visible_buffer_memory_allocate_info
                  .memoryTypeIndex)) ||
        xe::bit_scan_forward(
            gamma_ramp_host_visible_buffer_memory_types,
            &(gamma_ramp_host_visible_buffer_memory_allocate_info
                  .memoryTypeIndex))) {
      VkMemoryAllocateInfo*
          gamma_ramp_host_visible_buffer_memory_allocate_info_last =
              &gamma_ramp_host_visible_buffer_memory_allocate_info;
      gamma_ramp_host_visible_buffer_memory_allocate_info.sType =
          VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      gamma_ramp_host_visible_buffer_memory_allocate_info.pNext = nullptr;
      gamma_ramp_host_visible_buffer_memory_allocate_info.allocationSize =
          gamma_ramp_host_visible_buffer_memory_requirements.size;
      VkMemoryDedicatedAllocateInfo
          gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info;
      if (vulkan_device->extensions().ext_1_1_KHR_dedicated_allocation) {
        gamma_ramp_host_visible_buffer_memory_allocate_info_last->pNext =
            &gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info;
        gamma_ramp_host_visible_buffer_memory_allocate_info_last =
            reinterpret_cast<VkMemoryAllocateInfo*>(
                &gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info);
        gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info.sType =
            VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info.pNext =
            nullptr;
        gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info.image =
            VK_NULL_HANDLE;
        gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info.buffer =
            gamma_ramp_buffer_;
      }
      if (dfn.vkAllocateMemory(
              device, &gamma_ramp_host_visible_buffer_memory_allocate_info,
              nullptr, &gamma_ramp_buffer_memory_) == VK_SUCCESS) {
        if (dfn.vkBindBufferMemory(device, gamma_ramp_buffer_,
                                   gamma_ramp_buffer_memory_,
                                   0) == VK_SUCCESS) {
          if (dfn.vkMapMemory(device, gamma_ramp_buffer_memory_, 0,
                              VK_WHOLE_SIZE, 0,
                              &gamma_ramp_upload_mapping_) == VK_SUCCESS) {
            use_gamma_ramp_host_visible_buffer = true;
            gamma_ramp_upload_memory_size_ =
                gamma_ramp_host_visible_buffer_memory_allocate_info
                    .allocationSize;
            gamma_ramp_upload_memory_type_ =
                gamma_ramp_host_visible_buffer_memory_allocate_info
                    .memoryTypeIndex;
          }
        }
        if (!use_gamma_ramp_host_visible_buffer) {
          dfn.vkFreeMemory(device, gamma_ramp_buffer_memory_, nullptr);
          gamma_ramp_buffer_memory_ = VK_NULL_HANDLE;
        }
      }
    }
    if (!use_gamma_ramp_host_visible_buffer) {
      dfn.vkDestroyBuffer(device, gamma_ramp_buffer_, nullptr);
      gamma_ramp_buffer_ = VK_NULL_HANDLE;
    }
  }
  if (gamma_ramp_buffer_ == VK_NULL_HANDLE) {
    // Create separate buffers for the shader and uploading.
    if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
            vulkan_device, kGammaRampSize,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT,
            ui::vulkan::util::MemoryPurpose::kDeviceLocal, gamma_ramp_buffer_,
            gamma_ramp_buffer_memory_)) {
      XELOGE("Failed to create the gamma ramp buffer");
      return false;
    }
    if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
            vulkan_device, kGammaRampSize * kMaxFramesInFlight,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            ui::vulkan::util::MemoryPurpose::kUpload, gamma_ramp_upload_buffer_,
            gamma_ramp_upload_buffer_memory_, &gamma_ramp_upload_memory_type_,
            &gamma_ramp_upload_memory_size_)) {
      XELOGE("Failed to create the gamma ramp upload buffer");
      return false;
    }
    if (dfn.vkMapMemory(device, gamma_ramp_upload_buffer_memory_, 0,
                        VK_WHOLE_SIZE, 0,
                        &gamma_ramp_upload_mapping_) != VK_SUCCESS) {
      XELOGE("Failed to map the gamma ramp upload buffer");
      return false;
    }
  }

  // Gamma ramp buffer views.
  uint32_t gamma_ramp_frame_count =
      gamma_ramp_upload_buffer_ == VK_NULL_HANDLE ? kMaxFramesInFlight : 1;
  VkBufferViewCreateInfo gamma_ramp_buffer_view_create_info;
  gamma_ramp_buffer_view_create_info.sType =
      VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
  gamma_ramp_buffer_view_create_info.pNext = nullptr;
  gamma_ramp_buffer_view_create_info.flags = 0;
  gamma_ramp_buffer_view_create_info.buffer = gamma_ramp_buffer_;
  // 256-entry table.
  gamma_ramp_buffer_view_create_info.format =
      VK_FORMAT_A2B10G10R10_UNORM_PACK32;
  gamma_ramp_buffer_view_create_info.range = kGammaRampSize256EntryTable;
  for (uint32_t i = 0; i < gamma_ramp_frame_count; ++i) {
    gamma_ramp_buffer_view_create_info.offset = kGammaRampSize * i;
    if (dfn.vkCreateBufferView(device, &gamma_ramp_buffer_view_create_info,
                               nullptr, &gamma_ramp_buffer_views_[i * 2]) !=
        VK_SUCCESS) {
      XELOGE("Failed to create a 256-entry table gamma ramp buffer view");
      return false;
    }
  }
  // Piecewise linear.
  gamma_ramp_buffer_view_create_info.format = VK_FORMAT_R16G16_UINT;
  gamma_ramp_buffer_view_create_info.range = kGammaRampSizePWL;
  for (uint32_t i = 0; i < gamma_ramp_frame_count; ++i) {
    gamma_ramp_buffer_view_create_info.offset =
        kGammaRampSize * i + kGammaRampSize256EntryTable;
    if (dfn.vkCreateBufferView(device, &gamma_ramp_buffer_view_create_info,
                               nullptr, &gamma_ramp_buffer_views_[i * 2 + 1]) !=
        VK_SUCCESS) {
      XELOGE("Failed to create a PWL gamma ramp buffer view");
      return false;
    }
  }

  // Swap descriptor set layouts.
  VkDescriptorSetLayoutBinding swap_descriptor_set_layout_binding;
  swap_descriptor_set_layout_binding.binding = 0;
  swap_descriptor_set_layout_binding.descriptorCount = 1;
  swap_descriptor_set_layout_binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  swap_descriptor_set_layout_binding.pImmutableSamplers = nullptr;
  VkDescriptorSetLayoutCreateInfo swap_descriptor_set_layout_create_info;
  swap_descriptor_set_layout_create_info.sType =
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  swap_descriptor_set_layout_create_info.pNext = nullptr;
  swap_descriptor_set_layout_create_info.flags = 0;
  swap_descriptor_set_layout_create_info.bindingCount = 1;
  swap_descriptor_set_layout_create_info.pBindings =
      &swap_descriptor_set_layout_binding;
  swap_descriptor_set_layout_binding.descriptorType =
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
  if (dfn.vkCreateDescriptorSetLayout(
          device, &swap_descriptor_set_layout_create_info, nullptr,
          &swap_descriptor_set_layout_sampled_image_) != VK_SUCCESS) {
    XELOGE(
        "Failed to create the presentation sampled image descriptor set "
        "layout");
    return false;
  }
  swap_descriptor_set_layout_binding.descriptorType =
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
  if (dfn.vkCreateDescriptorSetLayout(
          device, &swap_descriptor_set_layout_create_info, nullptr,
          &swap_descriptor_set_layout_uniform_texel_buffer_) != VK_SUCCESS) {
    XELOGE(
        "Failed to create the presentation uniform texel buffer descriptor set "
        "layout");
    return false;
  }
  swap_descriptor_set_layout_binding.descriptorType =
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  if (dfn.vkCreateDescriptorSetLayout(
          device, &swap_descriptor_set_layout_create_info, nullptr,
          &swap_descriptor_set_layout_storage_image_) != VK_SUCCESS) {
    XELOGE(
        "Failed to create the presentation storage image descriptor set "
        "layout");
    return false;
  }
  // FXAA source descriptor set layout (combined image sampler for linear
  // filtering).
  swap_descriptor_set_layout_binding.descriptorType =
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  if (dfn.vkCreateDescriptorSetLayout(
          device, &swap_descriptor_set_layout_create_info, nullptr,
          &fxaa_source_descriptor_set_layout_) != VK_SUCCESS) {
    XELOGE("Failed to create the FXAA source descriptor set layout");
    return false;
  }

  // Swap descriptor pool.
  std::array<VkDescriptorPoolSize, 4> swap_descriptor_pool_sizes;
  VkDescriptorPoolCreateInfo swap_descriptor_pool_create_info;
  swap_descriptor_pool_create_info.sType =
      VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  swap_descriptor_pool_create_info.pNext = nullptr;
  swap_descriptor_pool_create_info.flags = 0;
  swap_descriptor_pool_create_info.maxSets = 0;
  swap_descriptor_pool_create_info.poolSizeCount = 0;
  swap_descriptor_pool_create_info.pPoolSizes =
      swap_descriptor_pool_sizes.data();
  {
    VkDescriptorPoolSize& swap_descriptor_pool_size_sampled_image =
        swap_descriptor_pool_sizes[swap_descriptor_pool_create_info
                                       .poolSizeCount++];
    swap_descriptor_pool_size_sampled_image.type =
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    // Source images.
    swap_descriptor_pool_size_sampled_image.descriptorCount =
        kMaxFramesInFlight;
    swap_descriptor_pool_create_info.maxSets += kMaxFramesInFlight;
  }
  // 256-entry table and PWL gamma ramps. If the gamma ramp buffer is
  // host-visible, for multiple frames.
  uint32_t gamma_ramp_buffer_view_count = 2 * gamma_ramp_frame_count;
  {
    VkDescriptorPoolSize& swap_descriptor_pool_size_uniform_texel_buffer =
        swap_descriptor_pool_sizes[swap_descriptor_pool_create_info
                                       .poolSizeCount++];
    swap_descriptor_pool_size_uniform_texel_buffer.type =
        VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
    swap_descriptor_pool_size_uniform_texel_buffer.descriptorCount =
        gamma_ramp_buffer_view_count;
    swap_descriptor_pool_create_info.maxSets += gamma_ramp_buffer_view_count;
  }
  // Destination storage images for compute shader output.
  // Also includes storage image for writing to FXAA source (gamma+luma output).
  {
    VkDescriptorPoolSize& swap_descriptor_pool_size_storage_image =
        swap_descriptor_pool_sizes[swap_descriptor_pool_create_info
                                       .poolSizeCount++];
    swap_descriptor_pool_size_storage_image.type =
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    swap_descriptor_pool_size_storage_image.descriptorCount =
        kMaxFramesInFlight * 2;  // dest + FXAA source storage
    swap_descriptor_pool_create_info.maxSets += kMaxFramesInFlight * 2;
  }
  // FXAA source combined image samplers.
  {
    VkDescriptorPoolSize& swap_descriptor_pool_size_combined_image_sampler =
        swap_descriptor_pool_sizes[swap_descriptor_pool_create_info
                                       .poolSizeCount++];
    swap_descriptor_pool_size_combined_image_sampler.type =
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    swap_descriptor_pool_size_combined_image_sampler.descriptorCount =
        kMaxFramesInFlight;
    swap_descriptor_pool_create_info.maxSets += kMaxFramesInFlight;
  }
  if (dfn.vkCreateDescriptorPool(device, &swap_descriptor_pool_create_info,
                                 nullptr,
                                 &swap_descriptor_pool_) != VK_SUCCESS) {
    XELOGE("Failed to create the presentation descriptor pool");
    return false;
  }

  // Swap descriptor set allocation.
  VkDescriptorSetAllocateInfo swap_descriptor_set_allocate_info;
  swap_descriptor_set_allocate_info.sType =
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  swap_descriptor_set_allocate_info.pNext = nullptr;
  swap_descriptor_set_allocate_info.descriptorPool = swap_descriptor_pool_;
  swap_descriptor_set_allocate_info.descriptorSetCount = 1;
  swap_descriptor_set_allocate_info.pSetLayouts =
      &swap_descriptor_set_layout_uniform_texel_buffer_;
  for (uint32_t i = 0; i < gamma_ramp_buffer_view_count; ++i) {
    if (dfn.vkAllocateDescriptorSets(device, &swap_descriptor_set_allocate_info,
                                     &swap_descriptors_gamma_ramp_[i]) !=
        VK_SUCCESS) {
      XELOGE("Failed to allocate the gamma ramp descriptor sets");
      return false;
    }
  }
  swap_descriptor_set_allocate_info.pSetLayouts =
      &swap_descriptor_set_layout_sampled_image_;
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    if (dfn.vkAllocateDescriptorSets(device, &swap_descriptor_set_allocate_info,
                                     &swap_descriptors_source_[i]) !=
        VK_SUCCESS) {
      XELOGE(
          "Failed to allocate the presentation source image descriptor sets");
      return false;
    }
  }
  swap_descriptor_set_allocate_info.pSetLayouts =
      &swap_descriptor_set_layout_storage_image_;
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    if (dfn.vkAllocateDescriptorSets(device, &swap_descriptor_set_allocate_info,
                                     &swap_descriptors_dest_[i]) !=
        VK_SUCCESS) {
      XELOGE(
          "Failed to allocate the presentation destination image descriptor "
          "sets");
      return false;
    }
  }
  swap_descriptor_set_allocate_info.pSetLayouts =
      &fxaa_source_descriptor_set_layout_;
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    if (dfn.vkAllocateDescriptorSets(device, &swap_descriptor_set_allocate_info,
                                     &fxaa_source_descriptors_[i]) !=
        VK_SUCCESS) {
      XELOGE("Failed to allocate the FXAA source image descriptor sets");
      return false;
    }
  }
  // Allocate storage image descriptor sets for writing to FXAA source.
  swap_descriptor_set_allocate_info.pSetLayouts =
      &swap_descriptor_set_layout_storage_image_;
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    if (dfn.vkAllocateDescriptorSets(device, &swap_descriptor_set_allocate_info,
                                     &fxaa_source_storage_descriptors_[i]) !=
        VK_SUCCESS) {
      XELOGE("Failed to allocate the FXAA source storage descriptor sets");
      return false;
    }
  }

  // Gamma ramp descriptor sets.
  VkWriteDescriptorSet gamma_ramp_write_descriptor_set;
  gamma_ramp_write_descriptor_set.sType =
      VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  gamma_ramp_write_descriptor_set.pNext = nullptr;
  gamma_ramp_write_descriptor_set.dstBinding = 0;
  gamma_ramp_write_descriptor_set.dstArrayElement = 0;
  gamma_ramp_write_descriptor_set.descriptorCount = 1;
  gamma_ramp_write_descriptor_set.descriptorType =
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
  gamma_ramp_write_descriptor_set.pImageInfo = nullptr;
  gamma_ramp_write_descriptor_set.pBufferInfo = nullptr;
  for (uint32_t i = 0; i < gamma_ramp_buffer_view_count; ++i) {
    gamma_ramp_write_descriptor_set.dstSet = swap_descriptors_gamma_ramp_[i];
    gamma_ramp_write_descriptor_set.pTexelBufferView =
        &gamma_ramp_buffer_views_[i];
    dfn.vkUpdateDescriptorSets(device, 1, &gamma_ramp_write_descriptor_set, 0,
                               nullptr);
  }

  // Gamma ramp application compute pipeline layout.
  std::array<VkDescriptorSetLayout, kSwapApplyGammaDescriptorSetCount>
      swap_apply_gamma_descriptor_set_layouts{};
  swap_apply_gamma_descriptor_set_layouts[kSwapApplyGammaDescriptorSetRamp] =
      swap_descriptor_set_layout_uniform_texel_buffer_;
  swap_apply_gamma_descriptor_set_layouts[kSwapApplyGammaDescriptorSetSource] =
      swap_descriptor_set_layout_sampled_image_;
  swap_apply_gamma_descriptor_set_layouts[kSwapApplyGammaDescriptorSetDest] =
      swap_descriptor_set_layout_storage_image_;
  VkPushConstantRange swap_apply_gamma_push_constant_range;
  swap_apply_gamma_push_constant_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  swap_apply_gamma_push_constant_range.offset = 0;
  swap_apply_gamma_push_constant_range.size = sizeof(ApplyGammaConstants);
  VkPipelineLayoutCreateInfo swap_apply_gamma_pipeline_layout_create_info;
  swap_apply_gamma_pipeline_layout_create_info.sType =
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  swap_apply_gamma_pipeline_layout_create_info.pNext = nullptr;
  swap_apply_gamma_pipeline_layout_create_info.flags = 0;
  swap_apply_gamma_pipeline_layout_create_info.setLayoutCount =
      uint32_t(swap_apply_gamma_descriptor_set_layouts.size());
  swap_apply_gamma_pipeline_layout_create_info.pSetLayouts =
      swap_apply_gamma_descriptor_set_layouts.data();
  swap_apply_gamma_pipeline_layout_create_info.pushConstantRangeCount = 1;
  swap_apply_gamma_pipeline_layout_create_info.pPushConstantRanges =
      &swap_apply_gamma_push_constant_range;
  if (dfn.vkCreatePipelineLayout(
          device, &swap_apply_gamma_pipeline_layout_create_info, nullptr,
          &swap_apply_gamma_pipeline_layout_) != VK_SUCCESS) {
    XELOGE("Failed to create the gamma ramp application pipeline layout");
    return false;
  }

  // Gamma ramp application compute pipelines.
  VkShaderModule swap_apply_gamma_table_shader_module =
      ui::vulkan::util::CreateShaderModule(
          vulkan_device, shaders::apply_gamma_table_cs,
          sizeof(shaders::apply_gamma_table_cs));
  VkShaderModule swap_apply_gamma_pwl_shader_module =
      ui::vulkan::util::CreateShaderModule(vulkan_device,
                                           shaders::apply_gamma_pwl_cs,
                                           sizeof(shaders::apply_gamma_pwl_cs));
  VkShaderModule swap_apply_gamma_table_fxaa_luma_shader_module =
      ui::vulkan::util::CreateShaderModule(
          vulkan_device, shaders::apply_gamma_table_fxaa_luma_cs,
          sizeof(shaders::apply_gamma_table_fxaa_luma_cs));
  VkShaderModule swap_apply_gamma_pwl_fxaa_luma_shader_module =
      ui::vulkan::util::CreateShaderModule(
          vulkan_device, shaders::apply_gamma_pwl_fxaa_luma_cs,
          sizeof(shaders::apply_gamma_pwl_fxaa_luma_cs));
  if (swap_apply_gamma_table_shader_module == VK_NULL_HANDLE ||
      swap_apply_gamma_pwl_shader_module == VK_NULL_HANDLE ||
      swap_apply_gamma_table_fxaa_luma_shader_module == VK_NULL_HANDLE ||
      swap_apply_gamma_pwl_fxaa_luma_shader_module == VK_NULL_HANDLE) {
    XELOGE(
        "Failed to create the gamma ramp application compute shader modules");
    if (swap_apply_gamma_table_shader_module != VK_NULL_HANDLE) {
      dfn.vkDestroyShaderModule(device, swap_apply_gamma_table_shader_module,
                                nullptr);
    }
    if (swap_apply_gamma_pwl_shader_module != VK_NULL_HANDLE) {
      dfn.vkDestroyShaderModule(device, swap_apply_gamma_pwl_shader_module,
                                nullptr);
    }
    if (swap_apply_gamma_table_fxaa_luma_shader_module != VK_NULL_HANDLE) {
      dfn.vkDestroyShaderModule(
          device, swap_apply_gamma_table_fxaa_luma_shader_module, nullptr);
    }
    if (swap_apply_gamma_pwl_fxaa_luma_shader_module != VK_NULL_HANDLE) {
      dfn.vkDestroyShaderModule(
          device, swap_apply_gamma_pwl_fxaa_luma_shader_module, nullptr);
    }
    return false;
  }

  VkComputePipelineCreateInfo swap_apply_gamma_pipeline_create_info;
  swap_apply_gamma_pipeline_create_info.sType =
      VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  swap_apply_gamma_pipeline_create_info.pNext = nullptr;
  swap_apply_gamma_pipeline_create_info.flags = 0;
  swap_apply_gamma_pipeline_create_info.stage.sType =
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  swap_apply_gamma_pipeline_create_info.stage.pNext = nullptr;
  swap_apply_gamma_pipeline_create_info.stage.flags = 0;
  swap_apply_gamma_pipeline_create_info.stage.stage =
      VK_SHADER_STAGE_COMPUTE_BIT;
  swap_apply_gamma_pipeline_create_info.stage.pName = "main";
  swap_apply_gamma_pipeline_create_info.stage.pSpecializationInfo = nullptr;
  swap_apply_gamma_pipeline_create_info.layout =
      swap_apply_gamma_pipeline_layout_;
  swap_apply_gamma_pipeline_create_info.basePipelineHandle = VK_NULL_HANDLE;
  swap_apply_gamma_pipeline_create_info.basePipelineIndex = -1;

  swap_apply_gamma_pipeline_create_info.stage.module =
      swap_apply_gamma_table_shader_module;
  VkResult swap_apply_gamma_pipeline_256_entry_table_create_result =
      dfn.vkCreateComputePipelines(
          device, VK_NULL_HANDLE, 1, &swap_apply_gamma_pipeline_create_info,
          nullptr, &swap_apply_gamma_256_entry_table_pipeline_);
  swap_apply_gamma_pipeline_create_info.stage.module =
      swap_apply_gamma_pwl_shader_module;
  VkResult swap_apply_gamma_pipeline_pwl_create_result =
      dfn.vkCreateComputePipelines(device, VK_NULL_HANDLE, 1,
                                   &swap_apply_gamma_pipeline_create_info,
                                   nullptr, &swap_apply_gamma_pwl_pipeline_);
  swap_apply_gamma_pipeline_create_info.stage.module =
      swap_apply_gamma_table_fxaa_luma_shader_module;
  VkResult swap_apply_gamma_pipeline_256_entry_table_fxaa_luma_create_result =
      dfn.vkCreateComputePipelines(
          device, VK_NULL_HANDLE, 1, &swap_apply_gamma_pipeline_create_info,
          nullptr, &swap_apply_gamma_256_entry_table_fxaa_luma_pipeline_);
  swap_apply_gamma_pipeline_create_info.stage.module =
      swap_apply_gamma_pwl_fxaa_luma_shader_module;
  VkResult swap_apply_gamma_pipeline_pwl_fxaa_luma_create_result =
      dfn.vkCreateComputePipelines(
          device, VK_NULL_HANDLE, 1, &swap_apply_gamma_pipeline_create_info,
          nullptr, &swap_apply_gamma_pwl_fxaa_luma_pipeline_);
  dfn.vkDestroyShaderModule(device, swap_apply_gamma_table_shader_module,
                            nullptr);
  dfn.vkDestroyShaderModule(device, swap_apply_gamma_pwl_shader_module,
                            nullptr);
  dfn.vkDestroyShaderModule(
      device, swap_apply_gamma_table_fxaa_luma_shader_module, nullptr);
  dfn.vkDestroyShaderModule(
      device, swap_apply_gamma_pwl_fxaa_luma_shader_module, nullptr);
  if (swap_apply_gamma_pipeline_256_entry_table_create_result != VK_SUCCESS ||
      swap_apply_gamma_pipeline_pwl_create_result != VK_SUCCESS ||
      swap_apply_gamma_pipeline_256_entry_table_fxaa_luma_create_result !=
          VK_SUCCESS ||
      swap_apply_gamma_pipeline_pwl_fxaa_luma_create_result != VK_SUCCESS) {
    XELOGE("Failed to create the gamma ramp application compute pipelines");
    return false;
  }

  // FXAA sampler (linear filtering, clamp to edge).
  VkSamplerCreateInfo fxaa_sampler_create_info;
  fxaa_sampler_create_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  fxaa_sampler_create_info.pNext = nullptr;
  fxaa_sampler_create_info.flags = 0;
  fxaa_sampler_create_info.magFilter = VK_FILTER_LINEAR;
  fxaa_sampler_create_info.minFilter = VK_FILTER_LINEAR;
  fxaa_sampler_create_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  fxaa_sampler_create_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  fxaa_sampler_create_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  fxaa_sampler_create_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  fxaa_sampler_create_info.mipLodBias = 0.0f;
  fxaa_sampler_create_info.anisotropyEnable = VK_FALSE;
  fxaa_sampler_create_info.maxAnisotropy = 1.0f;
  fxaa_sampler_create_info.compareEnable = VK_FALSE;
  fxaa_sampler_create_info.compareOp = VK_COMPARE_OP_NEVER;
  fxaa_sampler_create_info.minLod = 0.0f;
  fxaa_sampler_create_info.maxLod = 0.0f;
  fxaa_sampler_create_info.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
  fxaa_sampler_create_info.unnormalizedCoordinates = VK_FALSE;
  if (dfn.vkCreateSampler(device, &fxaa_sampler_create_info, nullptr,
                          &fxaa_sampler_) != VK_SUCCESS) {
    XELOGE("Failed to create the FXAA sampler");
    return false;
  }

  // FXAA pipeline layout.
  // set=0: destination storage image (rgb10_a2)
  // set=1: source combined image sampler (FXAA source with luma in alpha)
  std::array<VkDescriptorSetLayout, 2> fxaa_descriptor_set_layouts = {
      swap_descriptor_set_layout_storage_image_,
      fxaa_source_descriptor_set_layout_,
  };
  VkPushConstantRange fxaa_push_constant_range;
  fxaa_push_constant_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  fxaa_push_constant_range.offset = 0;
  fxaa_push_constant_range.size = sizeof(FxaaConstants);
  VkPipelineLayoutCreateInfo fxaa_pipeline_layout_create_info;
  fxaa_pipeline_layout_create_info.sType =
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  fxaa_pipeline_layout_create_info.pNext = nullptr;
  fxaa_pipeline_layout_create_info.flags = 0;
  fxaa_pipeline_layout_create_info.setLayoutCount =
      uint32_t(fxaa_descriptor_set_layouts.size());
  fxaa_pipeline_layout_create_info.pSetLayouts =
      fxaa_descriptor_set_layouts.data();
  fxaa_pipeline_layout_create_info.pushConstantRangeCount = 1;
  fxaa_pipeline_layout_create_info.pPushConstantRanges =
      &fxaa_push_constant_range;
  if (dfn.vkCreatePipelineLayout(device, &fxaa_pipeline_layout_create_info,
                                 nullptr,
                                 &fxaa_pipeline_layout_) != VK_SUCCESS) {
    XELOGE("Failed to create the FXAA pipeline layout");
    return false;
  }

  // FXAA compute pipelines.
  VkShaderModule fxaa_shader_module = ui::vulkan::util::CreateShaderModule(
      vulkan_device, shaders::fxaa_cs, sizeof(shaders::fxaa_cs));
  VkShaderModule fxaa_extreme_shader_module =
      ui::vulkan::util::CreateShaderModule(vulkan_device,
                                           shaders::fxaa_extreme_cs,
                                           sizeof(shaders::fxaa_extreme_cs));
  if (fxaa_shader_module == VK_NULL_HANDLE ||
      fxaa_extreme_shader_module == VK_NULL_HANDLE) {
    XELOGE("Failed to create the FXAA compute shader modules");
    if (fxaa_shader_module != VK_NULL_HANDLE) {
      dfn.vkDestroyShaderModule(device, fxaa_shader_module, nullptr);
    }
    if (fxaa_extreme_shader_module != VK_NULL_HANDLE) {
      dfn.vkDestroyShaderModule(device, fxaa_extreme_shader_module, nullptr);
    }
    return false;
  }

  VkComputePipelineCreateInfo fxaa_pipeline_create_info;
  fxaa_pipeline_create_info.sType =
      VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  fxaa_pipeline_create_info.pNext = nullptr;
  fxaa_pipeline_create_info.flags = 0;
  fxaa_pipeline_create_info.stage.sType =
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  fxaa_pipeline_create_info.stage.pNext = nullptr;
  fxaa_pipeline_create_info.stage.flags = 0;
  fxaa_pipeline_create_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  fxaa_pipeline_create_info.stage.pName = "main";
  fxaa_pipeline_create_info.stage.pSpecializationInfo = nullptr;
  fxaa_pipeline_create_info.layout = fxaa_pipeline_layout_;
  fxaa_pipeline_create_info.basePipelineHandle = VK_NULL_HANDLE;
  fxaa_pipeline_create_info.basePipelineIndex = -1;

  fxaa_pipeline_create_info.stage.module = fxaa_shader_module;
  VkResult fxaa_pipeline_create_result = dfn.vkCreateComputePipelines(
      device, VK_NULL_HANDLE, 1, &fxaa_pipeline_create_info, nullptr,
      &fxaa_pipeline_);
  fxaa_pipeline_create_info.stage.module = fxaa_extreme_shader_module;
  VkResult fxaa_extreme_pipeline_create_result = dfn.vkCreateComputePipelines(
      device, VK_NULL_HANDLE, 1, &fxaa_pipeline_create_info, nullptr,
      &fxaa_extreme_pipeline_);
  dfn.vkDestroyShaderModule(device, fxaa_shader_module, nullptr);
  dfn.vkDestroyShaderModule(device, fxaa_extreme_shader_module, nullptr);
  if (fxaa_pipeline_create_result != VK_SUCCESS ||
      fxaa_extreme_pipeline_create_result != VK_SUCCESS) {
    XELOGE("Failed to create the FXAA compute pipelines");
    return false;
  }

  // Resolve downscale compute shader for scaled resolution readback.
  // Descriptor set layout: binding 0 = source storage buffer,
  //                        binding 1 = destination storage buffer.
  {
    std::array<VkDescriptorSetLayoutBinding, 2> resolve_downscale_bindings;
    // Source buffer (readonly).
    resolve_downscale_bindings[0].binding = 0;
    resolve_downscale_bindings[0].descriptorType =
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    resolve_downscale_bindings[0].descriptorCount = 1;
    resolve_downscale_bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    resolve_downscale_bindings[0].pImmutableSamplers = nullptr;
    // Destination buffer (writeonly).
    resolve_downscale_bindings[1].binding = 1;
    resolve_downscale_bindings[1].descriptorType =
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    resolve_downscale_bindings[1].descriptorCount = 1;
    resolve_downscale_bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    resolve_downscale_bindings[1].pImmutableSamplers = nullptr;

    VkDescriptorSetLayoutCreateInfo resolve_downscale_set_layout_create_info;
    resolve_downscale_set_layout_create_info.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    resolve_downscale_set_layout_create_info.pNext = nullptr;
    resolve_downscale_set_layout_create_info.flags = 0;
    resolve_downscale_set_layout_create_info.bindingCount =
        uint32_t(resolve_downscale_bindings.size());
    resolve_downscale_set_layout_create_info.pBindings =
        resolve_downscale_bindings.data();
    if (dfn.vkCreateDescriptorSetLayout(
            device, &resolve_downscale_set_layout_create_info, nullptr,
            &resolve_downscale_descriptor_set_layout_) != VK_SUCCESS) {
      XELOGE("Failed to create the resolve downscale descriptor set layout");
      return false;
    }

    // Pipeline layout with push constants.
    VkPushConstantRange resolve_downscale_push_constant_range;
    resolve_downscale_push_constant_range.stageFlags =
        VK_SHADER_STAGE_COMPUTE_BIT;
    resolve_downscale_push_constant_range.offset = 0;
    resolve_downscale_push_constant_range.size =
        sizeof(ResolveDownscaleConstants);

    VkPipelineLayoutCreateInfo resolve_downscale_pipeline_layout_create_info;
    resolve_downscale_pipeline_layout_create_info.sType =
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    resolve_downscale_pipeline_layout_create_info.pNext = nullptr;
    resolve_downscale_pipeline_layout_create_info.flags = 0;
    resolve_downscale_pipeline_layout_create_info.setLayoutCount = 1;
    resolve_downscale_pipeline_layout_create_info.pSetLayouts =
        &resolve_downscale_descriptor_set_layout_;
    resolve_downscale_pipeline_layout_create_info.pushConstantRangeCount = 1;
    resolve_downscale_pipeline_layout_create_info.pPushConstantRanges =
        &resolve_downscale_push_constant_range;
    if (dfn.vkCreatePipelineLayout(
            device, &resolve_downscale_pipeline_layout_create_info, nullptr,
            &resolve_downscale_pipeline_layout_) != VK_SUCCESS) {
      XELOGE("Failed to create the resolve downscale pipeline layout");
      return false;
    }

    // Compute pipeline.
    VkShaderModule resolve_downscale_shader_module =
        ui::vulkan::util::CreateShaderModule(
            vulkan_device, shaders::resolve_downscale_cs,
            sizeof(shaders::resolve_downscale_cs));
    if (resolve_downscale_shader_module == VK_NULL_HANDLE) {
      XELOGE("Failed to create the resolve downscale shader module");
      return false;
    }

    VkComputePipelineCreateInfo resolve_downscale_pipeline_create_info;
    resolve_downscale_pipeline_create_info.sType =
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    resolve_downscale_pipeline_create_info.pNext = nullptr;
    resolve_downscale_pipeline_create_info.flags = 0;
    resolve_downscale_pipeline_create_info.stage.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    resolve_downscale_pipeline_create_info.stage.pNext = nullptr;
    resolve_downscale_pipeline_create_info.stage.flags = 0;
    resolve_downscale_pipeline_create_info.stage.stage =
        VK_SHADER_STAGE_COMPUTE_BIT;
    resolve_downscale_pipeline_create_info.stage.module =
        resolve_downscale_shader_module;
    resolve_downscale_pipeline_create_info.stage.pName = "main";
    resolve_downscale_pipeline_create_info.stage.pSpecializationInfo = nullptr;
    resolve_downscale_pipeline_create_info.layout =
        resolve_downscale_pipeline_layout_;
    resolve_downscale_pipeline_create_info.basePipelineHandle = VK_NULL_HANDLE;
    resolve_downscale_pipeline_create_info.basePipelineIndex = -1;

    VkResult resolve_downscale_pipeline_result = dfn.vkCreateComputePipelines(
        device, VK_NULL_HANDLE, 1, &resolve_downscale_pipeline_create_info,
        nullptr, &resolve_downscale_pipeline_);
    dfn.vkDestroyShaderModule(device, resolve_downscale_shader_module, nullptr);
    if (resolve_downscale_pipeline_result != VK_SUCCESS) {
      XELOGE("Failed to create the resolve downscale compute pipeline");
      return false;
    }

    // Descriptor pool chain for resolve downscale shader.
    // Uses pool chain to avoid mid-frame GPU stalls on pool exhaustion.
    // Each pool has 64 sets with 2 storage buffers each.
    VkDescriptorPoolSize resolve_downscale_pool_size;
    resolve_downscale_pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    resolve_downscale_pool_size.descriptorCount = 128;  // 64 sets * 2 buffers
    resolve_downscale_descriptor_pool_chain_ =
        std::make_unique<ui::vulkan::VulkanDescriptorPoolChain>(
            vulkan_device, 0, 64, &resolve_downscale_pool_size, 1,
            resolve_downscale_descriptor_set_layout_);
  }

  // Initialize the occlusion query pool and resources.
  host_query_pool_ = std::make_unique<VulkanQueryPool>();
  EnsureQueryResources();
  CreateGpuTimeQueryPool();

  // Just not to expose uninitialized memory.
  std::memset(&system_constants_, 0, sizeof(system_constants_));
  // ZPD counter uses UINT32_MAX as its skip sentinel outside query draws.
  system_constants_.zpd_fsi_counter_index = UINT32_MAX;
  zpd_counter_index_force_update_ = true;

  if (cvars::ps5_shader_object_probe) {  // XPS360 5s run
    Xps360ShaderObjectProbe(vulkan_device);
  }
  if (cvars::ps5_uber_tfetch_selftest) {  // XPS360 5t run
    Xps360UberTfetchSelfTest(vulkan_device);
  }
  Xps360UberInit();  // XPS360 5u init
  Xps360SsSetup(vulkan_device, pipeline_cache_.get(),  // XPS360 ss c-init
                xps360_bindless_ && !xps360_bindless_uber_only_);
  if (pipeline_cache_) {
    pipeline_cache_->Xps360VssInit();  // XPS360 vss c-init (after the radar's)
#if XE_PLATFORM_PS5
    pipeline_cache_->Xps360DtInit();  // XPS360 dt-a c-init (ps5_direct_probe)
    pipeline_cache_->Xps360DtdInit();  // XPS360 dt-b c-init (after the ss store)
#endif
  }

  return true;
}

void VulkanCommandProcessor::ShutdownContext() {
#if XE_PLATFORM_PS5
  Xps360Ds2Stop();  // XPS360 ds2 stop: stage 2 drained and joined first
  Xps360SubmitStop();  // XPS360 2j
#endif
  AwaitAllQueueOperationsCompletion();

  ResetResolveReadWatch();
#if XE_PLATFORM_PS5
  Xps360ArShutdown();  // XPS360 3m
#endif
  DestroyResolveFaultCopy();

  ShutdownQueryResources();
  host_query_pool_.reset();

  ShutdownVIZQueryResources();

  if (gpu_time_untimed_submissions_) {
    XELOGW("GPU busy total is missing {} submission(s) with no free query slot",
           gpu_time_untimed_submissions_);
  }
  DestroyGpuTimeQueryPool();

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  DestroyScratchBuffer();

  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         swap_apply_gamma_pwl_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyPipeline, device,
      swap_apply_gamma_256_entry_table_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyPipeline, device, swap_apply_gamma_pwl_fxaa_luma_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyPipeline, device,
      swap_apply_gamma_256_entry_table_fxaa_luma_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device,
                                         swap_apply_gamma_pipeline_layout_);

  // FXAA cleanup.
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         fxaa_extreme_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         fxaa_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device,
                                         fxaa_pipeline_layout_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroySampler, device,
                                         fxaa_sampler_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImageView, device,
                                         fxaa_source_image_view_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImage, device,
                                         fxaa_source_image_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                         fxaa_source_memory_);
  fxaa_source_width_ = 0;
  fxaa_source_height_ = 0;
  fxaa_source_last_submission_ = 0;
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout,
                                         device,
                                         fxaa_source_descriptor_set_layout_);

  // Resolve downscale cleanup.
  ClearReadbackStagingBuffers();
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device,
                                         resolve_downscale_buffer_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                         resolve_downscale_buffer_memory_);
  resolve_downscale_buffer_size_ = 0;
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         resolve_downscale_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device,
                                         resolve_downscale_pipeline_layout_);
  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyDescriptorSetLayout, device,
      resolve_downscale_descriptor_set_layout_);
  resolve_downscale_descriptor_pool_chain_.reset();

  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorPool, device,
                                         swap_descriptor_pool_);

  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyDescriptorSetLayout, device,
      swap_descriptor_set_layout_storage_image_);
  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyDescriptorSetLayout, device,
      swap_descriptor_set_layout_uniform_texel_buffer_);
  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyDescriptorSetLayout, device,
      swap_descriptor_set_layout_sampled_image_);
  for (VkBufferView& gamma_ramp_buffer_view : gamma_ramp_buffer_views_) {
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBufferView, device,
                                           gamma_ramp_buffer_view);
  }
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device,
                                         gamma_ramp_upload_buffer_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                         gamma_ramp_upload_buffer_memory_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device,
                                         gamma_ramp_buffer_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                         gamma_ramp_buffer_memory_);

  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyDescriptorPool, device,
      shared_memory_and_edram_descriptor_pool_);
  // Both sets are freed with the pool - drop the routing handle so it stays
  // null (routing disabled) until the pool is recreated.
  shared_memory_host_and_edram_descriptor_set_ = VK_NULL_HANDLE;
  ResetMemexportPages();
  memexport_staged_.clear();
  zpd_counter_descriptor_buffer_ = VK_NULL_HANDLE;
  zpd_counter_descriptor_range_ = 0;
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device,
                                         zpd_counter_sink_buffer_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                         zpd_counter_sink_buffer_memory_);

  texture_cache_.reset();

  pipeline_cache_.reset();

  render_target_cache_.reset();

  primitive_processor_.reset();

  shared_memory_.reset();

  ClearTransientDescriptorPools();

  for (const auto& pipeline_layout_pair : pipeline_layouts_) {
    dfn.vkDestroyPipelineLayout(
        device, pipeline_layout_pair.second.GetPipelineLayout(), nullptr);
  }
  pipeline_layouts_.clear();
  for (const auto& descriptor_set_layout_pair :
       descriptor_set_layouts_textures_) {
    dfn.vkDestroyDescriptorSetLayout(device, descriptor_set_layout_pair.second,
                                     nullptr);
  }
  descriptor_set_layouts_textures_.clear();

  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyDescriptorSetLayout, device,
      descriptor_set_layout_shared_memory_and_edram_);
  for (VkDescriptorSetLayout& descriptor_set_layout_single_transient :
       descriptor_set_layouts_single_transient_) {
    ui::vulkan::util::DestroyAndNullHandle(
        dfn.vkDestroyDescriptorSetLayout, device,
        descriptor_set_layout_single_transient);
  }
  Xps360UberShutdown();  // XPS360 5u shutdown
  Xps360BindlessDestroy();  // XPS360 3g
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout,
                                         device,
                                         descriptor_set_layout_constants_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout,
                                         device, descriptor_set_layout_empty_);

  uniform_buffer_pool_.reset();

  sparse_bind_wait_stage_mask_ = 0;
  sparse_buffer_binds_.clear();
  sparse_memory_binds_.clear();

  deferred_command_buffer_.Reset();
  for (const auto& command_buffer_pair : command_buffers_submitted_) {
    dfn.vkDestroyCommandPool(device, command_buffer_pair.second.pool, nullptr);
  }
  command_buffers_submitted_.clear();
  for (const CommandBuffer& command_buffer : command_buffers_writable_) {
    dfn.vkDestroyCommandPool(device, command_buffer.pool, nullptr);
  }
  command_buffers_writable_.clear();

  for (const auto& destroy_pair : destroy_framebuffers_) {
    dfn.vkDestroyFramebuffer(device, destroy_pair.second, nullptr);
  }
  destroy_framebuffers_.clear();
  for (const auto& destroy_pair : destroy_buffers_) {
    dfn.vkDestroyBuffer(device, destroy_pair.second, nullptr);
  }
  destroy_buffers_.clear();
  for (const auto& destroy_pair : destroy_image_views_) {
    dfn.vkDestroyImageView(device, destroy_pair.second, nullptr);
  }
  destroy_image_views_.clear();
  for (const auto& destroy_pair : destroy_images_) {
    dfn.vkDestroyImage(device, destroy_pair.second, nullptr);
  }
  destroy_images_.clear();
  for (const auto& destroy_pair : destroy_memory_) {
    dfn.vkFreeMemory(device, destroy_pair.second, nullptr);
  }
  destroy_memory_.clear();

  std::memset(closed_frame_submissions_, 0, sizeof(closed_frame_submissions_));
  frame_completed_ = 0;
  frame_current_ = 1;
  frame_open_ = false;

  for (const auto& semaphore : submissions_in_flight_semaphores_) {
    dfn.vkDestroySemaphore(device, semaphore.second, nullptr);
  }
  submissions_in_flight_semaphores_.clear();
  current_submission_wait_stage_masks_.clear();
  for (VkSemaphore semaphore : current_submission_wait_semaphores_) {
    dfn.vkDestroySemaphore(device, semaphore, nullptr);
  }
  current_submission_wait_semaphores_.clear();
  submission_open_ = false;

  for (VkSemaphore semaphore : semaphores_free_) {
    dfn.vkDestroySemaphore(device, semaphore, nullptr);
  }
  semaphores_free_.clear();

  device_lost_ = false;
  Xps360DsReset();  // XPS360 DS reset
  xps360_fsx::ImReset();  // XPS360 fsx memo reset
  xps360_ds3::ImReset();  // XPS360 ds3 memo reset (shaders deleted)
  xps360_ds3::ImmReset();
  std::memset(xps360_ds3_c1_, 0, sizeof(xps360_ds3_c1_));

  CommandProcessor::ShutdownContext();
}

void VulkanCommandProcessor::WriteRegister(uint32_t index, uint32_t value) {
#if XE_PLATFORM_PS5
  // XPS360 4g (sysconst on change): the old value, before anything stores.
  const bool xps360_same_value = cvars::ps5_sysconst_on_change &&
                                 index < RegisterFile::kRegisterCount &&
                                 register_file_->values[index] == value;
#endif
#if XE_PLATFORM_PS5
  if (!xps360_split_replaying_ && index < RegisterFile::kRegisterCount) {
    Xps360CountRegWrite(index, register_file_->values[index] != value);  // XPS360 3i step 0
  }
#endif
#if XE_PLATFORM_PS5
  if (index < XE_GPU_REG_SHADER_CONSTANT_000_X &&
      register_file_->values[index] != value) {
    xps360_state_written_ = true;  // XPS360 2y
    ++xps360_ds_gen_;  // XPS360 DS gen (WriteRegister)
    xps360_dp::Bump(xps360_dp_ver_, xps360_dp::kMask[index]);  // XPS360 dp versions
    if (xps360_dp::f.census) xps360_dp::CensusMark(index);
    if (xps360_rpl::g.f_on) {  // XPS360 rpl hash: old -> new, before the store
      xps360_rpl::NoteChange(index, register_file_->values[index], value);
    }
  } else if (index >= XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 &&
             index <= XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5 &&
             register_file_->values[index] != value) {
    xps360_fetch_written_ = true;  // XPS360 3e
    ++xps360_ds_fetch_gen_;  // XPS360 DS fetch gen (WriteRegister)
    xps360_fetch_changed_slots_ |=  // XPS360 4g (fetch slots)
        UINT32_C(1) << ((index - XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0) / 6);
  }
#endif
#if XE_PLATFORM_PS5
  // XPS360 1t: same bits into a shader constant change nothing.
  // Float 0x4000-0x47FF, fetch 0x4800-0x48BF, bool/loop 0x4900-0x4927.
  if (index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
      index <= XE_GPU_REG_SHADER_CONSTANT_LOOP_31 &&
      cvars::ps5_skip_same_constants &&
      register_file_->values[index] == value) {
    if (index <= XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5 ||
        index >= XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031) {
      return;
    }
  }
#endif
  CommandProcessor::WriteRegister(index, value);

  if (index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
      index <= XE_GPU_REG_SHADER_CONSTANT_511_W) {
    if (frame_open_) {
      uint32_t float_constant_index =
          (index - XE_GPU_REG_SHADER_CONSTANT_000_X) >> 2;
      if (float_constant_index >= 256) {
        float_constant_index -= 256;
        if (current_float_constant_map_pixel_[float_constant_index >> 6] &
            (1ull << (float_constant_index & 63))) {
          current_constant_buffers_up_to_date_ &= ~(
              UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatPixel);
        }
      } else {
        if (current_float_constant_map_vertex_[float_constant_index >> 6] &
            (1ull << (float_constant_index & 63))) {
          current_constant_buffers_up_to_date_ &= ~(
              UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatVertex);
        }
      }
    }
  } else if (index >= XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031 &&
             index <= XE_GPU_REG_SHADER_CONSTANT_LOOP_31) {
    current_constant_buffers_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferBoolLoop);
  } else if (index >= XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 &&
             index <= XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5) {
    current_constant_buffers_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFetch);
    if (texture_cache_) {
      texture_cache_->TextureFetchConstantWritten(
          (index - XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0) / 6);
    }
  } else if (index == XE_GPU_REG_VGT_MAX_VTX_INDX ||
             index == XE_GPU_REG_VGT_MIN_VTX_INDX ||
             index == XE_GPU_REG_VGT_INDX_OFFSET ||
             index == XE_GPU_REG_VGT_DMA_SIZE ||
             index == XE_GPU_REG_VGT_HOS_MAX_TESS_LEVEL ||
             index == XE_GPU_REG_VGT_HOS_MIN_TESS_LEVEL) {
    // Tessellation factor range and index parameters are in the system
    // constants buffer.
#if XE_PLATFORM_PS5
    // XPS360 4g (sysconst on change): the same value changes nothing in them.
    if (xps360_same_value) {
      ++xps360_g4_vgt_skips_;
      return;
    }
#endif
    current_constant_buffers_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferSystem);
  } else if ((index >= XE_GPU_REG_PA_CL_UCP_0_X &&
              index <= XE_GPU_REG_PA_CL_UCP_5_W) ||
             index == XE_GPU_REG_PA_CL_CLIP_CNTL) {
    // User clip planes are in the system constants buffer.
#if XE_PLATFORM_PS5
    if (xps360_same_value) {  // XPS360 4g (sysconst on change, clip)
      ++xps360_g4_vgt_skips_;
      return;
    }
#endif
    current_constant_buffers_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferSystem);
  }
}
void VulkanCommandProcessor::WriteRegistersFromMem(uint32_t start_index,
                                                   uint32_t* base,
                                                   uint32_t num_registers) {
#if XE_PLATFORM_PS5
  if (xps360_split_a_) {  // XPS360 3i: LOAD_ALU_CONSTANT into the front file
    Xps360FrontWriteRangeBE(start_index, base, num_registers);
    return;
  }
  // XPS360 fsx alu bulk: float / fetch constant runs from guest RAM through
  // the same bulk apply as SET_CONSTANT runs from the ring (2l, guest byte
  // order, same-value skip, dirty maps, fetch slots) - not one WriteRegister
  // call a dword.
  if (cvars::ps5_fsx_alu_bulk && cvars::ps5_skip_same_constants &&
      num_registers && num_registers <= 2048) {
    const uint32_t xps360_end = start_index + num_registers;
    const bool xps360_floats =
        start_index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
        xps360_end <= XE_GPU_REG_SHADER_CONSTANT_511_W + 1;
    const bool xps360_fetches =
        start_index >= XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 &&
        xps360_end <= XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5 + 1;
    if (xps360_floats || xps360_fetches) {
      Xps360ApplyConstantRun<true>(start_index, base, num_registers,
                                   xps360_floats);
      xps360_fsx::NoteAluBulk(num_registers);
      return;
    }
  }
#endif
  for (uint32_t i = 0; i < num_registers; ++i) {
    uint32_t data = xe::load_and_swap<uint32_t>(base + i);
    VulkanCommandProcessor::WriteRegister(start_index + i, data);
  }
}
void VulkanCommandProcessor::SparseBindBuffer(
    VkBuffer buffer, uint32_t bind_count, const VkSparseMemoryBind* binds,
    VkPipelineStageFlags wait_stage_mask) {
  if (!bind_count) {
    return;
  }
  SparseBufferBind& buffer_bind = sparse_buffer_binds_.emplace_back();
  buffer_bind.buffer = buffer;
  buffer_bind.bind_offset = sparse_memory_binds_.size();
  buffer_bind.bind_count = bind_count;
  sparse_memory_binds_.reserve(sparse_memory_binds_.size() + bind_count);
  sparse_memory_binds_.insert(sparse_memory_binds_.end(), binds,
                              binds + bind_count);
  sparse_bind_wait_stage_mask_ |= wait_stage_mask;
}

void VulkanCommandProcessor::OnGammaRamp256EntryTableValueWritten() {
  gamma_ramp_256_entry_table_current_frame_ = UINT32_MAX;
}

void VulkanCommandProcessor::OnGammaRampPWLValueWritten() {
  gamma_ramp_pwl_current_frame_ = UINT32_MAX;
}

bool VulkanCommandProcessor::CreateReadbackStagingBuffer(
    ReadbackStagingBuffer& buffer, uint32_t size) {
  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
          vulkan_device, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
          ui::vulkan::util::MemoryPurpose::kReadback, buffer.buffer,
          buffer.memory, &buffer.memory_type, &buffer.memory_size)) {
    XELOGE("Failed to create a {} KB readback staging buffer", size >> 10);
    return false;
  }
  if (dfn.vkMapMemory(device, buffer.memory, 0, VK_WHOLE_SIZE, 0,
                      &buffer.mapped) != VK_SUCCESS) {
    buffer.mapped = nullptr;
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                           buffer.memory);
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device,
                                           buffer.buffer);
    return false;
  }
  return true;
}

void VulkanCommandProcessor::DestroyReadbackStagingBuffer(
    ReadbackStagingBuffer& buffer) {
  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  if (buffer.mapped != nullptr) {
    dfn.vkUnmapMemory(device, buffer.memory);
    buffer.mapped = nullptr;
  }
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device,
                                         buffer.buffer);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                         buffer.memory);
}

// The copy into a staging buffer is recorded, so it has to drain first.
void VulkanCommandProcessor::PrepareReadbackStagingEviction() {
  AwaitAllQueueOperationsCompletion();
}

// Orders a copy into a staging buffer against the previous one into the same
// buffer, which may still be in flight from when the slot last came around.
void VulkanCommandProcessor::OrderReadbackStagingWrite(
    VkBuffer staging_buffer) {
  PushBufferMemoryBarrier(
      staging_buffer, 0, VK_WHOLE_SIZE, VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
      VK_ACCESS_TRANSFER_WRITE_BIT, VK_QUEUE_FAMILY_IGNORED,
      VK_QUEUE_FAMILY_IGNORED, false);
}

// Makes a completed GPU write to a staging buffer visible to the CPU read that
// follows. A no-op on a coherent memory type.
void VulkanCommandProcessor::InvalidateReadbackStaging(
    const ReadbackStagingBuffer& buffer) {
  if (buffer.memory == VK_NULL_HANDLE) {
    return;
  }
  ui::vulkan::util::InvalidateMappedMemoryRange(
      GetVulkanDevice(), buffer.memory, buffer.memory_type, 0,
      buffer.memory_size);
}

bool VulkanCommandProcessor::FaultCopyResolveToGuestRam(
    const std::vector<std::pair<uint32_t, uint32_t>>& ranges) {
  if (ranges.empty() || device_lost_) {
    return false;
  }
  ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  if (resolve_fault_command_pool_ == VK_NULL_HANDLE) {
    VkCommandPoolCreateInfo command_pool_create_info = {
        VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    command_pool_create_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    command_pool_create_info.queueFamilyIndex =
        vulkan_device->queue_family_graphics_compute();
    if (dfn.vkCreateCommandPool(device, &command_pool_create_info, nullptr,
                                &resolve_fault_command_pool_) != VK_SUCCESS) {
      XELOGE("VulkanCommandProcessor: Failed to create the fault copy pool");
      resolve_fault_command_pool_ = VK_NULL_HANDLE;
      return false;
    }
    VkCommandBufferAllocateInfo command_buffer_allocate_info = {
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    command_buffer_allocate_info.commandPool = resolve_fault_command_pool_;
    command_buffer_allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_buffer_allocate_info.commandBufferCount = 1;
    const VkFenceCreateInfo fence_create_info = {
        VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (dfn.vkAllocateCommandBuffers(device, &command_buffer_allocate_info,
                                     &resolve_fault_command_buffer_) !=
            VK_SUCCESS ||
        dfn.vkCreateFence(device, &fence_create_info, nullptr,
                          &resolve_fault_fence_) != VK_SUCCESS) {
      XELOGE(
          "VulkanCommandProcessor: Failed to create the fault copy command "
          "buffer");
      DestroyResolveFaultCopy();
      return false;
    }
  }
  if (dfn.vkResetCommandPool(device, resolve_fault_command_pool_, 0) !=
      VK_SUCCESS) {
    return false;
  }
  VkCommandBufferBeginInfo begin_info = {
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (dfn.vkBeginCommandBuffer(resolve_fault_command_buffer_, &begin_info) !=
      VK_SUCCESS) {
    return false;
  }
  VkMemoryBarrier memory_barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  bool staging = false;
  // XPS360 xd3 p-direct: a mapped (host-visible) shared memory buffer is read
  // by the CPU below once the GPU is done - no copy, as under zero-copy.
  const bool xps360_direct =
      !shared_memory_->is_zero_copy() && shared_memory_->Xps360Mapped();
  if (shared_memory_->is_zero_copy() || xps360_direct) {
    // With zero-copy the resolve wrote guest RAM itself, so there is nothing
    // to copy, only its writes to make visible to the host.
    memory_barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    memory_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    dfn.vkCmdPipelineBarrier(resolve_fault_command_buffer_,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &memory_barrier,
                             0, nullptr, 0, nullptr);
  } else {
    // Barriers apply across submissions in submission order, so these order the
    // copy after the GPU thread's earlier writes, including the resolve, and
    // before whatever it submits later. A global barrier, as this can't know
    // what its submissions have in flight.
    memory_barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    memory_barrier.dstAccessMask =
        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    dfn.vkCmdPipelineBarrier(resolve_fault_command_buffer_,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                             &memory_barrier, 0, nullptr, 0, nullptr);
    // Without the host buffer, the ranges are packed into a readback buffer and
    // copied out to guest RAM here once the GPU is done.
    VkBuffer dest = shared_memory_->host_buffer();
    staging = dest == VK_NULL_HANDLE;
    resolve_fault_copy_regions_.clear();
    VkDeviceSize staging_offset = 0;
    for (const auto& range : ranges) {
      VkBufferCopy& region = resolve_fault_copy_regions_.emplace_back();
      region.srcOffset = range.first;
      region.dstOffset = staging ? staging_offset : range.first;
      region.size = range.second;
      staging_offset += range.second;
    }
    if (staging) {
      if (!EnsureResolveFaultReadback(uint32_t(staging_offset))) {
        dfn.vkEndCommandBuffer(resolve_fault_command_buffer_);
        return false;
      }
      dest = resolve_fault_readback_.buffer;
    }
    dfn.vkCmdCopyBuffer(resolve_fault_command_buffer_, shared_memory_->buffer(),
                        dest, uint32_t(resolve_fault_copy_regions_.size()),
                        resolve_fault_copy_regions_.data());
    memory_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    memory_barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT |
                                   VK_ACCESS_MEMORY_WRITE_BIT |
                                   VK_ACCESS_HOST_READ_BIT;
    dfn.vkCmdPipelineBarrier(
        resolve_fault_command_buffer_, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
        &memory_barrier, 0, nullptr, 0, nullptr);
  }
  if (dfn.vkEndCommandBuffer(resolve_fault_command_buffer_) != VK_SUCCESS) {
    return false;
  }
  VkSubmitInfo submit_info = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit_info.commandBufferCount = 1;
  submit_info.pCommandBuffers = &resolve_fault_command_buffer_;
  VkResult submit_result;
  {
#if XE_PLATFORM_PS5
    ui::vulkan::VulkanDevice::Queue::Xps360SourceScope xps360_src(
        ui::vulkan::VulkanDevice::Queue::kXps360SrcFaultCopy);  // XPS360 4h
#endif
    ui::vulkan::VulkanDevice::Queue::Acquisition queue_acquisition =
        vulkan_device->AcquireQueue(
            vulkan_device->queue_family_graphics_compute(), 0);
    submit_result = dfn.vkQueueSubmit(queue_acquisition.queue(), 1,
                                      &submit_info, resolve_fault_fence_);
  }
  if (submit_result != VK_SUCCESS) {
    return false;
  }
  VkResult wait_result = dfn.vkWaitForFences(device, 1, &resolve_fault_fence_,
                                             VK_TRUE, UINT64_MAX);
  dfn.vkResetFences(device, 1, &resolve_fault_fence_);
  if (wait_result != VK_SUCCESS) {
    return false;
  }
  if (xps360_direct) {  // XPS360 xd3 p-read
    uint64_t xps360_bytes = 0;
    for (const auto& range : ranges) {
      shared_memory_->Xps360InvalidateMapped(range.first, range.second);
      std::memcpy(memory_->TranslatePhysical(range.first),
                  shared_memory_->Xps360Mapped() + range.first, range.second);
      xps360_bytes += range.second;
    }
    xps360_xd::hv_direct.fetch_add(1, std::memory_order_relaxed);
    xps360_xd::hv_direct_bytes.fetch_add(xps360_bytes,
                                         std::memory_order_relaxed);
  }
  if (staging) {
    InvalidateReadbackStaging(resolve_fault_readback_);
    CopyPackedRangesToGuestRam(resolve_fault_readback_.mapped, ranges);
  }
  return true;
}

bool VulkanCommandProcessor::EnsureResolveFaultReadback(uint32_t size) {
  if (resolve_fault_readback_.buffer != VK_NULL_HANDLE &&
      resolve_fault_readback_size_ >= size) {
    return true;
  }
  // No copy into it is in flight, so it can go right away.
  DestroyReadbackStagingBuffer(resolve_fault_readback_);
  resolve_fault_readback_size_ = 0;
  uint32_t buffer_size = AlignReadbackBufferSize(size);
  if (!CreateReadbackStagingBuffer(resolve_fault_readback_, buffer_size)) {
    return false;
  }
  resolve_fault_readback_size_ = buffer_size;
  return true;
}

void VulkanCommandProcessor::DestroyResolveFaultCopy() {
  // Every copy is awaited before returning, so nothing is in flight.
  DestroyReadbackStagingBuffer(resolve_fault_readback_);
  resolve_fault_readback_size_ = 0;
  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  if (resolve_fault_fence_ != VK_NULL_HANDLE) {
    dfn.vkDestroyFence(device, resolve_fault_fence_, nullptr);
    resolve_fault_fence_ = VK_NULL_HANDLE;
  }
  // Frees the command buffer with it.
  if (resolve_fault_command_pool_ != VK_NULL_HANDLE) {
    dfn.vkDestroyCommandPool(device, resolve_fault_command_pool_, nullptr);
    resolve_fault_command_pool_ = VK_NULL_HANDLE;
  }
  resolve_fault_command_buffer_ = VK_NULL_HANDLE;
}

}  // namespace vulkan
}  // namespace gpu
namespace ui::vulkan {
extern std::atomic<uint64_t> g_xps360_fence_wait_us;
}  // namespace ui::vulkan
namespace gpu {
namespace vulkan {
// XPS360: read by the FPS overlay in the PS5 app.
std::atomic<uint32_t> g_xps360_guest_swaps{0};
std::atomic<uint32_t> g_xps360_last_frame_us{0};

// XPS360 6k: per-frame GPU work / uber draws for the stutter line
// (g_xps360_uber_draw_count lives in xps360_uber_draw.inc).
extern uint64_t g_xps360_uber_draw_count;
static uint64_t xps360_6k_gpu_ns = 0, xps360_6k_uber = 0;

void VulkanCommandProcessor::IssueSwap(uint32_t frontbuffer_ptr,
                                       uint32_t frontbuffer_width,
                                       uint32_t frontbuffer_height) {
  SCOPE_profile_cpu_f("gpu");
  xps360_gpt::OnSwap();  // XPS360 gpt swap: the per-frame line
  xps360_fsx::OnSwap();  // XPS360 fsx swap: the lines
  xps360_ds3::OnSwap();  // XPS360 ds3 swap: switches + the line
  Xps360DpOnSwap();  // XPS360 dp swap: switches + the line
  xps360_rpl::OnSwap();  // XPS360 rpl swap: frame end, switches, the lines
  xps360_rp2::OnSwap();  // XPS360 rp2 swap: switch + the line
  xps360_rp3_glue::OnSwap();  // XPS360 rp3 swap: switch + the line
#if XE_PLATFORM_PS5
  xps360_pq::ApplyAniso();  // XPS360 pq swap: ps5_aniso -> anisotropic_override
#endif
#if XE_PLATFORM_PS5
  // XPS360 f2perf swap: the GPU thread's CPU time for Fable II's dynamic 60.
  if (xe::xps360_gamefix::dyn60_armed.load(std::memory_order_relaxed)) {
    struct rusage f2_ru;
    if (getrusage(RUSAGE_THREAD, &f2_ru) == 0) {
      xps360_stats::gpu_thread_cpu_us.store(
          uint64_t(f2_ru.ru_utime.tv_sec + f2_ru.ru_stime.tv_sec) * 1000000u +
              uint64_t(f2_ru.ru_utime.tv_usec + f2_ru.ru_stime.tv_usec),
          std::memory_order_relaxed);
    }
  }
#endif
#if XE_PLATFORM_PS5
  Xps360Ds2OnSwap();  // XPS360 ds2 swap: the meter line
#endif
  xps360_gpt::Scope xps360_gpt_swap(xps360_gpt::kSwap);
  {
    // For the FPS overlay (xps360_main.cc): swap count and the last frame's
    // time in microseconds.
    static auto xps360_last_swap = std::chrono::steady_clock::now();
    const auto xps360_now = std::chrono::steady_clock::now();
    g_xps360_last_frame_us.store(uint32_t(
        std::chrono::duration_cast<std::chrono::microseconds>(
            xps360_now - xps360_last_swap)
            .count()));
    xps360_last_swap = xps360_now;
    {
      // XPS360 2t: a frame over 25 ms (with loads) says what it spent the time on.
      namespace st = xps360_stats;
      static uint64_t p_exec, p_wait, p_pipes, p_pipe_ticks, p_loads,
          p_load_bytes, p_hot, p_draws, p_faults, p_lock;
      const uint64_t exec = st::cp_exec_ticks.load(), wait = st::cp_wait_ticks.load(),
                     pipes = st::pipeline_count.load(),
                     pipe_ticks = st::pipeline_ticks.load(),
                     loads = st::texture_loads.load(),
                     load_bytes = st::texture_load_bytes.load(),
                     hot = st::hot_reloads.load(), draws = st::draws.load(),
                     faults = st::watch_faults.load(),
                     lock = st::lock_wait_ticks.load();
      const uint32_t frame_us = g_xps360_last_frame_us.load();
      // XPS360 4f: limit = max(25 ms, 1.5x the running average frame).
      static double xps360_avg_frame_us = 16667.0;
      const uint32_t xps360_limit_us = uint32_t(
          std::max(25000.0, xps360_avg_frame_us * 1.5));
      const bool xps360_is_stutter = frame_us > xps360_limit_us;
      if (frame_us > 0 && frame_us < 200000) {
        xps360_avg_frame_us += (double(frame_us) - xps360_avg_frame_us) / 64.0;
      }
      Xps360Ss3Swap(frame_us, frame_current_);  // XPS360 ss3 c-swap
#if XE_PLATFORM_PS5
      Xps360AtSwap(frame_us, xps360_is_stutter);  // XPS360 at swap
#endif
      pipeline_cache_->Xps360DthSwap(frame_us, frame_current_);  // XPS360 dt-h c-swap
      xps360_cc::Swap(frame_current_, frame_us);  // XPS360 cc-a c-swap
      if (xps360_is_stutter && p_draws) {
        const double tpm =
            double(xe::Clock::host_tick_frequency_platform()) / 1000.0;
        XELOGI(
            "XPS360 stutter: frame {:.1f} ms: GPU thread busy {:.1f} ms, "
            "waiting for the guest {:.1f} ms; pipelines compiled {} ({:.1f} "
            "ms); textures loaded {} ({:.0f} KB); hot reloads {}; draws {}; "
            "page faults {}; lock waits {:.1f} ms; GPU work done {:.1f} ms, "
            "uber draws {} (XPS360 6k)",
            frame_us / 1000.0, double(exec - p_exec) / tpm,
            double(wait - p_wait) / tpm, pipes - p_pipes,
            double(pipe_ticks - p_pipe_ticks) / tpm, loads - p_loads,
            double(load_bytes - p_load_bytes) / 1024.0, hot - p_hot,
            draws - p_draws, faults - p_faults, double(lock - p_lock) / tpm,
            double(gpu_time_total_ns_ - xps360_6k_gpu_ns) / 1e6,
            g_xps360_uber_draw_count - xps360_6k_uber);  // XPS360 6k
        // The biggest texture loads of this frame.
        const uint32_t this_frame = st::frame.load();
        st::LoadRecord top[6] = {};
        for (const st::LoadRecord& r : st::load_ring) {
          if (r.frame + 1 < this_frame || !r.size) continue;
          for (int k = 0; k < 6; ++k) {
            if (r.size > top[k].size) {
              for (int m = 5; m > k; --m) top[m] = top[m - 1];
              top[k] = r;
              break;
            }
          }
        }
        std::string loads;
        for (const st::LoadRecord& r : top) {
          if (!r.size) break;
          loads += fmt::format(" {:08X} {}x{} fmt{} {}KB{};", r.address,
                               r.width, r.height, r.format, r.size >> 10,
                               r.mips ? "+mips" : "");
        }
        XELOGI("XPS360 stutter loads:{}", loads);
        {  // XPS360 7e stutter textures: where the texture work went
          const st::Snap7e n = st::Now7e(), &q = st::prev7e;
          XELOGI(
              "XPS360 7e stutter textures: GPU thread in texture loads {:.1f} "
              "ms, creating {} textures {:.1f} ms, its lock waits {:.1f} ms; "
              "page protections {} ({} system calls, {:.1f} ms, all threads)",
              double(n.load - q.load) / tpm, n.creates - q.creates,
              double(n.create - q.create) / tpm, double(n.lock - q.lock) / tpm,
              n.prot - q.prot, n.prot_sys - q.prot_sys,
              double(n.prot_ticks - q.prot_ticks) / tpm);
          // XPS360 7k protect batch line
          static uint64_t k7k_g = 0, k7k_f = 0, k7k_s = 0;
          const uint64_t g = st::protect_7k_gathered.load(),
                         f = st::protect_7k_flushes.load(),
                         s = st::protect_7k_syscalls.load();
          XELOGI(
              "XPS360 7k protect batch: {} texture watch protections gathered, "
              "{} flushes, {} system calls (launch: {} -> {} calls)",
              g - k7k_g, f - k7k_f, s - k7k_s, g, s);
          k7k_g = g; k7k_f = f; k7k_s = s;
          // XPS360 dt-f T0 line: protection calls by size, 7k flush on the
          // GPU thread vs the GPU Submit thread (T1), batched loads, load
          // barrier points, scratch regrows.
          static uint64_t t0p[20] = {};
          uint64_t t0n[20];
          for (int b = 0; b < 4; ++b) {
            t0n[b] = st::prot_hist_n[b].load();
            t0n[4 + b] = st::prot_hist_ticks[b].load();
          }
          t0n[8] = st::protect_7k_inline_ticks.load();
          t0n[9] = st::protect_7k_worker_ticks.load();
          t0n[10] = st::protect_7k_worker_applies.load();
          t0n[11] = st::texture_batch_ticks.load();
          t0n[12] = st::texture_batch_textures.load();
          t0n[13] = st::texture_batch_calls.load();
          t0n[14] = st::texture_watch_ticks.load();
          t0n[15] = st::texture_load_barriers.load();
          t0n[16] = st::scratch_regrows.load();
          t0n[17] = st::scratch_regrow_bytes.load();
          uint64_t d[20];
          for (int k = 0; k < 18; ++k) d[k] = t0n[k] - t0p[k];
          auto per = [&](int b) {
            return d[b] ? double(d[4 + b]) / tpm * 1000.0 / double(d[b]) : 0.0;
          };
          XELOGI(
              "XPS360 dt-f T0 textures: protection calls by size (host pages) "
              "1: {} ({:.1f} us each), 2-4: {} ({:.1f}), 5-16: {} ({:.1f}), "
              "17+: {} ({:.1f}) | 7k flush on the GPU thread {:.1f} ms, on the "
              "GPU Submit thread {:.1f} ms ({} submissions) | batched loads: "
              "{} calls, {} textures, {:.1f} ms (watch block {:.1f} ms) | load "
              "barrier points {} | scratch regrows {} ({} KB)",
              d[0], per(0), d[1], per(1), d[2], per(2), d[3], per(3),
              double(d[8]) / tpm, double(d[9]) / tpm, d[10], d[13], d[12],
              double(d[11]) / tpm, double(d[14]) / tpm, d[15], d[16],
              d[17] >> 10);
          for (int k = 0; k < 18; ++k) t0p[k] = t0n[k];
        }
      }
      xps360_split::StutterNote(  // XPS360 3j: A/B split of a long frame
          xps360_is_stutter && p_draws,  // XPS360 4f
          double(xe::Clock::host_tick_frequency_platform()) / 1000.0,
          frame_us / 1000.0);
      xps360_6k_gpu_ns = gpu_time_total_ns_;  // XPS360 6k
      xps360_6k_uber = g_xps360_uber_draw_count;
      p_exec = exec; p_wait = wait; p_pipes = pipes; p_pipe_ticks = pipe_ticks;
      p_loads = loads; p_load_bytes = load_bytes; p_hot = hot; p_draws = draws;
      p_faults = faults; p_lock = lock;
      st::prev7e = st::Now7e();  // XPS360 7e prev
    }
    g_xps360_guest_swaps.fetch_add(1, std::memory_order_relaxed);
    XPS360_TIMELINE_ONCE("first guest swap (IssueSwap)");  // XPS360 5y swap
    // XPS360 8n breath: the GPU backlog at this swap.
    xps360_stats::breath_submission.store(GetCurrentSubmission(),
                                          std::memory_order_relaxed);
    xps360_stats::breath_completed.store(GetCompletedSubmission(),
                                         std::memory_order_relaxed);
    Xps360MfAutoSwap();  // XPS360 8o swap
    xe::xps360_xd::SwapTick();  // XPS360 xd p-swap
    pipeline_cache_->Xps360SsSwap(frame_current_);  // XPS360 ss c-swap
    pipeline_cache_->Xps360VssSwap(frame_current_);  // XPS360 vss c-swap
#if XE_PLATFORM_PS5
    pipeline_cache_->Xps360DtSwap(frame_current_);  // XPS360 dt-a c-swap
    pipeline_cache_->Xps360DtdLog(frame_current_);  // XPS360 dt-b c-swap
#endif
    xps360_stats::frame.fetch_add(1, std::memory_order_relaxed);  // XPS360 2r
    {
      // XPS360 3c: brightness of the previous front buffer.
      namespace st = xps360_stats;
      static uint32_t prev_ptr = 0, prev_size = 0;
      static double avg = -1.0;
      static uint64_t p_loads, p_hot, p_noop, p_rt, p_res;
      const uint64_t loads = st::texture_loads.load(), hot = st::hot_reloads.load(),
                     noop = st::noop_draws.load(), rt = st::rt_update_skips.load();
      const uint64_t res = xps360_resolve_counter_;
      const uint32_t xps360_6h_px =  // XPS360 6h flash px
          std::min<uint32_t>(cvars::ps5_flash_detect_px, 4096);
      if (prev_ptr && prev_size >= 4096 && xps360_6h_px) {
        const uint8_t* fb = memory_->TranslatePhysical(prev_ptr);
        uint64_t sum = 0;
        for (uint32_t k = 0; k < xps360_6h_px; ++k) {
          const uint32_t off =
              (uint32_t(uint64_t(prev_size - 4) * k / xps360_6h_px)) & ~3u;
          const uint8_t* px = fb + off;
          sum += uint32_t(px[1]) + px[2] + px[3];
        }
        const double mean = double(sum) / (double(xps360_6h_px) * 3.0 * 255.0);
        if (cvars::ps5_blue_detect) {  // XPS360 bf tint block
          uint64_t ch[4] = {};
          const uint32_t n = 1024;
          for (uint32_t k = 0; k < n; ++k) {
            const uint32_t off =
                (uint32_t(uint64_t(prev_size - 4) * k / n)) & ~3u;
            for (int c = 0; c < 4; ++c) ch[c] += fb[off + c];
          }
          double m[4];
          for (int c = 0; c < 4; ++c) m[c] = double(ch[c]) / (n * 255.0);
          // Lanes 1..3 are the colour lanes of a big-endian ARGB word (lane 0
          // alpha); the test runs on all three ways the colour may sit.
          int best = -1;
          for (int c = 0; c < 4; ++c) {
            double others = 0;
            int cnt = 0;
            for (int o = 0; o < 4; ++o) {
              if (o == c || o == 3) continue;  // XPS360 bf lanes v2: lane 3 = alpha
              others = std::max(others, m[o]);
              ++cnt;
            }
            if (c != 3 && cnt && m[c] > 0.20 &&
                others < m[c] * 0.5) {  // XPS360 bf lanes v2 test
              best = c;
            }
          }
          static uint64_t bf_prev_frame = 0;
          static uint64_t bf_last_tint = 0;  // XPS360 bf auto
          if (best >= 0) {
            const uint64_t fr = st::frame.load();
            if (fr > bf_last_tint + 10) {
              xps360_6a::Auto("blue flash");
            }
            bf_last_tint = fr;
          }
          if (best >= 0 && xps360_bf::logged < 400) {
            ++xps360_bf::logged;
            const auto& rf = *register_file_;
            const uint32_t fo = XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0;
            XELOGI("XPS360 bf tint: frame {} fb {:08X} {}x{} lanes {:.2f} "
                   "{:.2f} {:.2f} {:.2f} (lane {} high); fetch0 {:08X} {:08X} "
                   "{:08X} {:08X} {:08X} {:08X}",
                   st::frame.load(), prev_ptr, frontbuffer_width,
                   frontbuffer_height, m[0], m[1], m[2], m[3], best,
                   rf[fo + 0], rf[fo + 1], rf[fo + 2], rf[fo + 3], rf[fo + 4],
                   rf[fo + 5]);
            if (st::frame.load() > bf_prev_frame + 1 ||
                xps360_bf::logged <= 2) {
              // A new tinted run: the last 32 resolves, oldest first.
              for (uint32_t k = 0; k < 32; ++k) {
                const xps360_bf::Res& r =
                    xps360_bf::ring[(xps360_bf::pos + k) & 31];
                if (!r.len && !r.frame) continue;
                XELOGI("XPS360 bf res: frame {} draws {} -> {:08X} +{} KB "
                       "ctl {:08X} dinfo {:08X} dpitch {:08X} surf {:08X} "
                       "ci {:08X} {:08X} {:08X} {:08X} di {:08X} clr {:08X} "
                       "{:08X}",
                       r.frame, r.draws, r.addr, r.len >> 10, r.ctl, r.dinfo,
                       r.dpitch, r.surf, r.ci[0], r.ci[1], r.ci[2], r.ci[3],
                       r.di, r.clr, r.clrlo);
              }
            }
            bf_prev_frame = st::frame.load();
          }
          static uint32_t bf_every = 0;  // a lane sample every 600 swaps
          if (!(++bf_every % 600)) {
            XELOGI("XPS360 bf lanes: frame {} fb {:08X} {:.2f} {:.2f} {:.2f} "
                   "{:.2f}",
                   st::frame.load(), prev_ptr, m[0], m[1], m[2], m[3]);
          }
        }
        if (avg >= 0.0 && mean > 0.75 && mean > avg * 2.0 + 0.1) {
          XELOGI(
              "XPS360 flash: frame {} brightness {:.2f} (recent {:.2f}); this "
              "frame: textures loaded {}, hot reloads {}, no-op draws skipped "
              "{}, render-target updates skipped {}, resolves {}",
              st::frame.load(), mean, avg, loads - p_loads, hot - p_hot,
              noop - p_noop, rt - p_rt, res - p_res);
          xps360_6a::Auto("white-flash");  // XPS360 6a auto (3c)
        }
        // XPS360 5i flash: a dark flash (one frame far under the recent).
        static uint32_t xps360_dark = 0;
        if (avg > 0.12 && mean < avg * 0.33) {
          if (++xps360_dark <= 50) {
            XELOGI(
                "XPS360 flash: dark frame {} brightness {:.2f} (recent {:.2f}); "
                "this frame: textures loaded {}, resolves {}",
                st::frame.load(), mean, avg, loads - p_loads, res - p_res);
            xps360_6a::Auto("dark-flash");  // XPS360 6a auto (5i)
          }
        }
        avg = avg < 0.0 ? mean : avg * 0.9 + mean * 0.1;
      }
      p_loads = loads; p_hot = hot; p_noop = noop; p_rt = rt; p_res = res;
      prev_ptr = frontbuffer_ptr;
      prev_size = frontbuffer_width * frontbuffer_height * 4;
    }
    {
      // XPS360 2y: exposure watch (GTA IV's 1x1 luminance results).
      static float prev[2] = {0, 0};
      const uint32_t addrs[2] = {0x03F1F000, 0x03F1D000};
      for (int k = 0; k < 2; ++k) {
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(
            memory_->TranslatePhysical(addrs[k]));
        float le, be;
        std::memcpy(&le, &raw, 4);
        const uint32_t swapped = xe::byte_swap(raw);
        std::memcpy(&be, &swapped, 4);
        const float v = std::isfinite(be) && std::fabs(be) < 1e6f ? be : le;
        const bool bad = !std::isfinite(v) ||
                         (prev[k] > 1e-6f && (v > prev[k] * 8 || v < prev[k] / 8));
        if (bad) {
          XELOGI("XPS360 exposure jump: {:08X} {} -> {} (raw {:08X}) frame {}",
                 addrs[k], prev[k], v, raw, xps360_stats::frame.load());
        }
        prev[k] = v;
      }
    }
    if (xps360_stats::frame.load() % 300 == 0) {  // XPS360 2x
      namespace st = xps360_stats;
      const uint32_t f = st::frame.load() - 1;
      std::string resolves, loads;
      uint32_t n_resolves = 0, n_loads = 0, n_trips = 0;
      uint64_t resolve_bytes = 0, load_bytes = 0, trip_bytes = 0;
      for (const st::ResolveRecord& r : st::resolve_ring) {
        if (r.frame != f || !r.size) continue;
        ++n_resolves;
        resolve_bytes += r.size;
        resolves += fmt::format(" {:08X}:{}KB", r.address, r.size >> 10);
      }
      for (const st::LoadRecord& l : st::load_ring) {
        if (l.frame != f || !l.size) continue;
        ++n_loads;
        load_bytes += l.size;
        bool trip = false;
        for (const st::ResolveRecord& r : st::resolve_ring) {
          if (r.frame == f && r.size && l.address < r.address + r.size &&
              r.address < l.address + l.size) {
            trip = true;
            break;
          }
        }
        if (trip) {
          ++n_trips;
          trip_bytes += l.size;
        }
        loads += fmt::format(" {:08X}:{}x{}f{}:{}KB{}", l.address, l.width,
                             l.height, l.format, l.size >> 10, trip ? "*" : "");
      }
      XELOGI("XPS360 resolves frame {}: {} resolves {} KB:{}", f, n_resolves,
             resolve_bytes >> 10, resolves);
      XELOGI("XPS360 loads frame {}: {} loads {} KB, {} round trips {} KB (*):{}",
             f, n_loads, load_bytes >> 10, n_trips, trip_bytes >> 10, loads);
    }
    // Every 60 swaps: the guest frame rate over that stretch.
    static uint32_t xps360_swaps = 0;
    static auto xps360_window = std::chrono::steady_clock::now();
    ++xps360_swaps;
    {  // XPS360 h4 swap: one metered frame every N swaps, lines every 10
      const uint32_t h4n = cvars::ps5_h4_gpu_meter;
      xps360_h4::on.store(h4n, std::memory_order_relaxed);
      static uint32_t h4_windows = 0;
      if (xps360_h4::rec) {
        xps360_h4::rec = false;
        if (++h4_windows >= 10) {
          xps360_h4::Report(h4_windows);
          h4_windows = 0;
        }
      }
      if (h4n && !(xps360_swaps % h4n)) {
        xps360_h4::rec = true;
      }
      if (cvars::ps5_mx_skip_pending && !(xps360_swaps % 300)) {
        static uint64_t mxs0 = 0;  // XPS360 h4 mx skip line
        if (xps360_mx_skip_draws != mxs0) {
          XELOGI("XPS360 mx skip: {} memory-export draws skipped while their "
                 "pipeline compiled (last 300 swaps), {} in all",
                 xps360_mx_skip_draws - mxs0, xps360_mx_skip_draws);
        }
        mxs0 = xps360_mx_skip_draws;
      }
      if (cvars::ps5_mx_batch && !(xps360_swaps % 300)) {  // XPS360 h4 mx line
        static uint64_t mx_s0 = 0, mx_k0 = 0;
        XELOGI("XPS360 mx batch: last 300 swaps: memexport barriers skipped "
               "{:.1f} a frame, runs started {:.1f} a frame",
               (shared_memory_->xps360_mx_skipped - mx_s0) / 300.0,
               (shared_memory_->xps360_mx_kept - mx_k0) / 300.0);
        mx_s0 = shared_memory_->xps360_mx_skipped;
        mx_k0 = shared_memory_->xps360_mx_kept;
      }
    }
    // GPU run 2: frame capture, one whole frame from this swap on.
    if (xps360_capture_active) {
      XELOGI("XPS360 capture: frame end ({} draws)", xps360_capture_draws);
      xps360_capture_active = 0;
      xps360_dump_in = 30;
    }
    if (xps360_dump_in && !--xps360_dump_in) {
      // GPU run 4: the resolved buffers, raw (Xenos tiled), for the PC.
      mkdir("/data/xps360/capture", 0777);
      ++xps360_dump_serial;
      int k = 0;
      for (const auto& r : xps360_capture_resolves) {
        const std::string path = fmt::format(
            "/data/xps360/capture/c{}_{:02}_{:08X}_{}x{}.bin", xps360_dump_serial, k++,
            r[0], r[2], r[3]);
        if (FILE* f = std::fopen(path.c_str(), "wb")) {
          std::fwrite(memory_->TranslatePhysical(r[0]), 1, r[1], f);
          std::fclose(f);
        }
      }
      XELOGI("XPS360 capture: {} resolved buffers saved (set c{})",
             xps360_capture_resolves.size(), xps360_dump_serial);
      xps360_capture_resolves.clear();
    }
    if (xps360_dump_in == 30 && frontbuffer_ptr) {  // capture ended this swap
      xps360_capture_resolves.push_back(
          {frontbuffer_ptr, frontbuffer_width * frontbuffer_height * 4,
           frontbuffer_width, frontbuffer_height | 0x80000000u});
      XELOGI("XPS360 capture: front buffer {:08X} {}x{}", frontbuffer_ptr,
             frontbuffer_width, frontbuffer_height);
    }
    if (xps360_capture_request.exchange(0)) {
      xps360_capture_active = 1;
      xps360_capture_draws = 0;
      XELOGI("XPS360 capture: frame start (guest swap {})", xps360_swaps);
    }
    if (xps360_swaps <= 5 || !(xps360_swaps % 60)) {
      const auto now = std::chrono::steady_clock::now();
      const double ms =
          std::chrono::duration<double, std::milli>(now - xps360_window)
              .count();
      xps360_window = now;
      // Where a frame goes (run 26: every thread mostly waiting): real GPU
      // work (timestamp queries), the time spent blocked on GPU fences, and
      // the submissions, each per frame over the window.
      static uint64_t xps360_gpu_ns_start = 0, xps360_sub_start = 0;
      static uint64_t xps360_wait_us_start = 0;
      const uint64_t wait_us =
          ui::vulkan::g_xps360_fence_wait_us.load(std::memory_order_relaxed);
      const uint64_t subs = GetCurrentSubmission();
      const double frames = xps360_swaps <= 5 ? 1.0 : 60.0;
      XELOGI("XPS360 frame: guest swap #{} {}x{}, {:.1f} fps over the last "
             "{} swaps; per frame: {:.1f} ms total, GPU work {:.1f} ms, "
             "waiting on GPU fences {:.1f} ms, {:.1f} submissions",
             xps360_swaps, frontbuffer_width, frontbuffer_height,
             xps360_swaps <= 5 ? 0.0 : 60000.0 / ms, int(frames), ms / frames,
             (gpu_time_total_ns_ - xps360_gpu_ns_start) / 1e6 / frames,
             (wait_us - xps360_wait_us_start) / 1e3 / frames,
             (subs - xps360_sub_start) / frames);
      xps360_gpu_ns_start = gpu_time_total_ns_;
      xps360_wait_us_start = wait_us;
      xps360_sub_start = subs;
      if (cvars::ps5_mid_frame_submit_draws) {  // XPS360 3n
        static uint64_t mf_change_start = 0, mf_forced_start = 0;
        XELOGI("XPS360 mid-frame submits: per frame {:.2f} at a render target "
               "change, {:.2f} mid-pass (every {} draws)",
               (xps360_mf_at_change_ - mf_change_start) / frames,
               (xps360_mf_forced_ - mf_forced_start) / frames,
               uint32_t(cvars::ps5_mid_frame_submit_draws));
        mf_change_start = xps360_mf_at_change_;
        mf_forced_start = xps360_mf_forced_;
      }
      // XPS360 run 30: per frame, in ms, from the counters in xps360_stats.h.
      static uint64_t prev[11 + xps360_stats::kGuestCpus] = {};
      uint64_t cur[11 + xps360_stats::kGuestCpus] = {
          xps360_stats::cp_exec_ticks.load(),
          xps360_stats::cp_wait_ticks.load(),
          xps360_stats::pipeline_count.load(),
          xps360_stats::pipeline_ticks.load(),
          xps360_stats::lock_contended.load(),
          xps360_stats::lock_wait_ticks.load(),
          xps360_stats::mutex_contended.load(),
          xps360_stats::mutex_wait_ticks.load(),
          0, 0, 0};
      for (int c = 0; c < xps360_stats::kGuestCpus; ++c) {
        cur[11 + c] = xps360_stats::guest_cpu_busy_ticks[c].load();
      }
      const double tpm =
          double(xe::Clock::host_tick_frequency_platform()) / 1000.0;
      auto d = [&](int i) { return double(cur[i] - prev[i]); };
      std::string cpus;
      for (int c = 0; c < 6; ++c) {
        cpus += fmt::format(" {:.0f}%", 100.0 * d(11 + c) / tpm / ms);
      }
      XELOGI("XPS360 time: per frame: GPU thread executing {:.1f} ms, waiting "
             "for the guest {:.1f} ms; pipelines compiled {:.1f} ({:.1f} ms); "
             "global lock {:.1f} waits ({:.2f} ms); mutex {:.1f} waits "
             "({:.2f} ms); guest CPUs busy{}",
             d(0) / tpm / frames, d(1) / tpm / frames, d(2) / frames,
             d(3) / tpm / frames, d(4) / frames, d(5) / tpm / frames,
             d(6) / frames, d(7) / tpm / frames, cpus);
      std::memcpy(prev, cur, sizeof(cur));
      {  // XPS360 6h waits line (only when the GPU thread waited)
        static uint64_t p_mx = 0, p_mx_us = 0;
        if (xps360_6h_mx_waits_ != p_mx) {
          XELOGI("XPS360 6h waits: memexport output waited for {} times "
                 "({:.1f} ms) in the last {} swaps; total {} "
                 "(memexport_await_pixel_exports {})",
                 xps360_6h_mx_waits_ - p_mx,
                 (xps360_6h_mx_us_ - p_mx_us) / 1000.0, int(frames),
                 xps360_6h_mx_waits_,
                 cvars::memexport_await_pixel_exports ? "on" : "off");
        }
        p_mx = xps360_6h_mx_waits_;
        p_mx_us = xps360_6h_mx_us_;
      }
#if XE_PLATFORM_PS5
      if (xps360_swaps > 5) {  // XPS360 5g: GPU thread user/kernel time
        static uint64_t p_user = 0, p_sys = 0, p_calls = 0;
        static long p_vcsw = 0, p_ivcsw = 0;
        static bool have = false;
        struct rusage ru;
        if (getrusage(RUSAGE_THREAD, &ru) == 0) {
          const uint64_t user = uint64_t(ru.ru_utime.tv_sec) * 1000000u +
                                uint64_t(ru.ru_utime.tv_usec);
          const uint64_t sys = uint64_t(ru.ru_stime.tv_sec) * 1000000u +
                               uint64_t(ru.ru_stime.tv_usec);
          const uint64_t calls = XPS360SyscallGpuKernelCalls();
          if (have) {
            XELOGI("XPS360 5g GPU thread: per frame: user {:.2f} ms, kernel "
                   "{:.2f} ms ({:.1f}% of the frame, {:.1f}% of its CPU "
                   "time); kernel calls {:.1f} (counted wrappers; plus the "
                   "swap's driver submission); context switches {:.1f} "
                   "voluntary, {:.1f} involuntary",
                   (user - p_user) / 1000.0 / frames,
                   (sys - p_sys) / 1000.0 / frames,
                   100.0 * (sys - p_sys) / 1000.0 / ms,
                   (user - p_user + sys - p_sys)
                       ? 100.0 * double(sys - p_sys) /
                             double(user - p_user + sys - p_sys)
                       : 0.0,
                   (calls - p_calls) / frames,
                   (ru.ru_nvcsw - p_vcsw) / frames,
                   (ru.ru_nivcsw - p_ivcsw) / frames);
          }
          have = true;
          p_user = user;
          p_sys = sys;
          p_calls = calls;
          p_vcsw = ru.ru_nvcsw;
          p_ivcsw = ru.ru_nivcsw;
        }
      }
#endif
      // GPU run 1: the GPU thread's per-draw work, per frame.
      {
        static uint64_t p[6] = {};
        const uint64_t c[6] = {
            xps360_stats::draws.load(),
            xps360_stats::desc_const_writes.load(),
            xps360_stats::desc_tex_vertex_writes.load(),
            xps360_stats::desc_tex_pixel_writes.load(),
            xps360_stats::desc_binds.load(),
            xps360_stats::desc_update_ticks.load()};
        const double tpm2 =
            double(xe::Clock::host_tick_frequency_platform()) / 1000.0;
        XELOGI("XPS360 draws: per frame: {:.0f} draws; descriptor sets written: "
               "constants {:.0f}, vertex textures {:.0f}, pixel textures {:.0f}; "
               "binds {:.0f}; vkUpdateDescriptorSets {:.2f} ms",
               (c[0] - p[0]) / frames, (c[1] - p[1]) / frames,
               (c[2] - p[2]) / frames, (c[3] - p[3]) / frames,
               (c[4] - p[4]) / frames, (c[5] - p[5]) / tpm2 / frames);
        std::memcpy(p, c, sizeof(c));
      }
      xps360_split::Report(frames);  // XPS360 3i: split sync points + log size
      xps360_split::ReportThreads(  // XPS360 3j: the A/B thread line
          frames, double(xe::Clock::host_tick_frequency_platform()) / 1000.0);
      // XPS360 run 31: write-watch cost and the global lock's holders.
      {
        static uint64_t p_faults = 0, p_fault_ticks = 0, p_prot = 0,
                        p_prot_ticks = 0, p_hold = 0;
        const uint64_t faults = xps360_stats::watch_faults.load();
        const uint64_t fault_ticks = xps360_stats::watch_fault_ticks.load();
        const uint64_t prot = xps360_stats::protect_calls.load();
        const uint64_t prot_ticks = xps360_stats::protect_ticks.load();
        const uint64_t hold = xps360_stats::lock_hold_ticks.load();
        std::vector<std::pair<uint64_t, uint32_t>> sites;
        std::string top;
        for (auto& s : xps360_stats::hold_sites) {
          const uintptr_t a = s.site.load(std::memory_order_relaxed);
          const uint64_t t = s.ticks.exchange(0);
          const uint64_t c = s.count.exchange(0);
          if (a && t) sites.push_back({t, uint32_t(a - 0x400000)});
          (void)c;
        }
        std::sort(sites.rbegin(), sites.rend());
        for (size_t k = 0; k < sites.size() && k < 8; ++k) {
          top += fmt::format(" {:x}:{:.2f}ms", sites[k].second,
                             sites[k].first / tpm / frames);
        }
        static uint64_t p_sys = 0, p_skip = 0;
        const uint64_t sys = xps360_stats::protect_syscalls.load();
        const uint64_t skip = xps360_stats::protect_skipped.load();
        XELOGI("XPS360 locks: per frame: watch faults {:.1f} ({:.2f} ms), "
               "protect calls {:.1f} ({:.2f} ms; kernel calls {:.1f}, "
               "skipped {:.1f}), global lock held {:.1f} ms; "
               "longest holders (link addr:ms/frame){}",
               (faults - p_faults) / frames,
               (fault_ticks - p_fault_ticks) / tpm / frames,
               (prot - p_prot) / frames, (prot_ticks - p_prot_ticks) / tpm / frames,
               (sys - p_sys) / frames, (skip - p_skip) / frames,
               (hold - p_hold) / tpm / frames, top);
        p_sys = sys;
        p_skip = skip;
        p_faults = faults;
        p_fault_ticks = fault_ticks;
        p_prot = prot;
        p_prot_ticks = prot_ticks;
        p_hold = hold;
      }
    }
  }
  EndZPDFrame();

  // Before the presenter check, so the paths that return early end the frame
  // too.
  NoteResolveFrame();

  CollectCompletedGpuTimeQueries();
  static constexpr uint32_t kRenderPassWindowFrames = 60;
  if (++render_pass_window_frames_ >= kRenderPassWindowFrames) {
    uint64_t submissions_now = GetCurrentSubmission();
    COUNT_profile_set(
        "gpu/command_buffers_per_frame",
        int64_t((submissions_now - gpu_time_submissions_window_start_) /
                render_pass_window_frames_));
    gpu_time_submissions_window_start_ = submissions_now;
    COUNT_profile_set(
        "gpu/render_passes_per_frame",
        int64_t((render_passes_total_ - render_passes_window_start_) /
                render_pass_window_frames_));
    render_passes_window_start_ = render_passes_total_;

    COUNT_profile_set("gpu/gpu_busy_us_per_frame",
                      int64_t((gpu_time_total_ns_ - gpu_time_window_start_ns_) /
                              (uint64_t(1000) * render_pass_window_frames_)));
    gpu_time_window_start_ns_ = gpu_time_total_ns_;

    render_pass_window_frames_ = 0;
  }

  ui::Presenter* presenter = graphics_system_->presenter();
  if (!presenter) {
    return;
  }

  // In case the swap command is the only one in the frame.
  if (!BeginSubmission(true)) {
    return;
  }

#if XE_PLATFORM_PS5
  {  // XPS360 5h: recorded textures ahead while the game keeps us waiting
    static uint64_t xps360_p_wait = 0;
    const uint64_t xps360_wait =
        xps360_stats::cp_wait_ticks.load(std::memory_order_relaxed);
    const double xps360_idle_ms =
        double(xps360_wait - xps360_p_wait) /
        (double(xe::Clock::host_tick_frequency_platform()) / 1000.0);
    xps360_p_wait = xps360_wait;
    const bool xps360_idle = cvars::ps5_prefetch_max_ms > 0 &&
                             xps360_idle_ms >= cvars::ps5_prefetch_min_idle_ms;
    // XPS360 5h stop after gameplay: 600 busy frames in a row end the list.
    static uint32_t xps360_busy_frames = 0;
    xps360_busy_frames = xps360_idle ? 0 : xps360_busy_frames + 1;
    // XPS360 5q prefetch: loading frames only; 300 gameplay frames in all end it.
    static uint64_t xps360_p_draws = 0;
    const uint64_t xps360_draws_now = xps360_stats::draws.load();
    const uint64_t xps360_frame_draws = xps360_draws_now - xps360_p_draws;
    xps360_p_draws = xps360_draws_now;
    const bool xps360_loading =
        xps360_frame_draws < uint64_t(cvars::ps5_prefetch_loading_draws);
    static uint32_t xps360_play_frames = 0;
    if (!xps360_loading) {
      ++xps360_play_frames;
    }
    texture_cache_->Xps360Prefetch(
        (xps360_busy_frames >= 600 || xps360_play_frames >= 300)
            ? -1.0
            : (xps360_idle && xps360_loading)
                  ? std::min(xps360_idle_ms * 0.5,
                             double(cvars::ps5_prefetch_max_ms))
                  : 0.0);
  }
#endif

  // Obtaining the actual front buffer size to pass to RefreshGuestOutput,
  // resolution-scaled if it's a resolve destination, or not otherwise.
  uint32_t frontbuffer_width_scaled, frontbuffer_height_scaled;
  xenos::TextureFormat frontbuffer_format;
  VkImageView swap_texture_view = texture_cache_->RequestSwapTexture(
      frontbuffer_width_scaled, frontbuffer_height_scaled, frontbuffer_format);
  if (swap_texture_view == VK_NULL_HANDLE) {
    return;
  }

  auto aspect = graphics_system_->GetScaledAspectRatio();

#if XE_PLATFORM_PS5
  Xps360AsyncWaitSwap();  // XPS360 6f swap: open debts keep the frame held.
  // XPS360 5n swap: an incomplete frame keeps the last complete one on screen.
  // XPS360 6j swap: the lean hold (risky skips, a few frames at most).
  const bool xps360_6j_h5n = Xps360FrameHold();
  const bool xps360_6j_lean = Xps360LeanHold();
  {
    // XPS360 6s shown: incomplete frames that reach the screen.
    static uint64_t xps360_6s_seen = 0, xps360_6s_risky_seen = 0;
    static uint64_t xps360_6s_shown = 0, xps360_6s_frames = 0;
    const uint64_t d = xps360_5n_incomplete - xps360_6s_seen;
    const uint64_t r = xps360_6j_risky - xps360_6s_risky_seen;
    xps360_6s_seen = xps360_5n_incomplete;
    xps360_6s_risky_seen = xps360_6j_risky;
    ++xps360_6s_frames;
    if (d && !xps360_6j_h5n && !xps360_6j_lean) {
      ++xps360_6s_shown;
      if (xps360_6s_shown <= 64 || !(xps360_6s_shown & 255)) {
        XELOGI("XPS360 6s shown incomplete: swap {} shown with {} skipped "
               "draws ({} risky); totals {} of {} swaps",
               xps360_6s_frames, d, r, xps360_6s_shown, xps360_6s_frames);
      }
    }
  }
  if (!xps360_6j_h5n && !xps360_6j_lean)
#endif
  presenter->RefreshGuestOutput(
      frontbuffer_width_scaled, frontbuffer_height_scaled, aspect.first,
      aspect.second,
      [this, frontbuffer_width_scaled, frontbuffer_height_scaled,
       frontbuffer_format, swap_texture_view](
          ui::Presenter::GuestOutputRefreshContext& context) -> bool {
        // In case the swap command is the only one in the frame.
        if (!BeginSubmission(true)) {
          return false;
        }

        auto& vulkan_context = static_cast<
            ui::vulkan::VulkanPresenter::VulkanGuestOutputRefreshContext&>(
            context);
        uint64_t guest_output_image_version = vulkan_context.image_version();

        const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
        const ui::vulkan::VulkanDevice::Functions& dfn =
            vulkan_device->functions();
        const VkDevice device = vulkan_device->device();

        uint32_t swap_frame_index =
            uint32_t(frame_current_ % kMaxFramesInFlight);

        // This is according to D3D::InitializePresentationParameters from a
        // game executable, which initializes the 256-entry table gamma ramp for
        // 8_8_8_8 output and the PWL gamma ramp for 2_10_10_10.
        // TODO(Triang3l): Choose between the table and PWL based on
        // DC_LUTA_CONTROL, support both for all formats (and also different
        // increments for PWL).
        bool use_pwl_gamma_ramp =
            frontbuffer_format == xenos::TextureFormat::k_2_10_10_10 ||
            frontbuffer_format ==
                xenos::TextureFormat::k_2_10_10_10_AS_16_16_16_16;

        SwapPostEffect swap_post_effect = GetActualSwapPostEffect();
#if XE_PLATFORM_PS5
        // XPS360 pq: ps5_aa (FXAA / SMAA) is our own pass (xps360_pq::Run);
        // XPS360 fxaa: Edge's swap FXAA stays off while ps5_aa is ours.
        if (::xps360::pq::Aa() != 0) {
          swap_post_effect = SwapPostEffect::kNone;
        }
#endif
        bool use_fxaa = swap_post_effect == SwapPostEffect::kFxaa ||
                        swap_post_effect == SwapPostEffect::kFxaaExtreme;

        if (use_fxaa) {
          // Make sure the texture of the correct size is available for FXAA.
          if (fxaa_source_image_ != VK_NULL_HANDLE &&
              (fxaa_source_width_ != frontbuffer_width_scaled ||
               fxaa_source_height_ != frontbuffer_height_scaled)) {
            // Need to resize the FXAA source texture.
            if (GetCompletedSubmission() < fxaa_source_last_submission_) {
              // Still in use - defer destruction.
              destroy_memory_.emplace_back(fxaa_source_last_submission_,
                                           fxaa_source_memory_);
              destroy_images_.emplace_back(fxaa_source_last_submission_,
                                           fxaa_source_image_);
              destroy_image_views_.emplace_back(fxaa_source_last_submission_,
                                                fxaa_source_image_view_);
            } else {
              dfn.vkDestroyImageView(device, fxaa_source_image_view_, nullptr);
              dfn.vkDestroyImage(device, fxaa_source_image_, nullptr);
              dfn.vkFreeMemory(device, fxaa_source_memory_, nullptr);
            }
            fxaa_source_image_ = VK_NULL_HANDLE;
            fxaa_source_image_view_ = VK_NULL_HANDLE;
            fxaa_source_memory_ = VK_NULL_HANDLE;
            fxaa_source_width_ = 0;
            fxaa_source_height_ = 0;
            fxaa_source_last_submission_ = 0;
          }
          if (fxaa_source_image_ == VK_NULL_HANDLE) {
            // Create the FXAA source texture.
            VkImageCreateInfo fxaa_source_image_create_info;
            fxaa_source_image_create_info.sType =
                VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            fxaa_source_image_create_info.pNext = nullptr;
            fxaa_source_image_create_info.flags = 0;
            fxaa_source_image_create_info.imageType = VK_IMAGE_TYPE_2D;
            fxaa_source_image_create_info.format = kFxaaSourceFormat;
            fxaa_source_image_create_info.extent.width =
                frontbuffer_width_scaled;
            fxaa_source_image_create_info.extent.height =
                frontbuffer_height_scaled;
            fxaa_source_image_create_info.extent.depth = 1;
            fxaa_source_image_create_info.mipLevels = 1;
            fxaa_source_image_create_info.arrayLayers = 1;
            fxaa_source_image_create_info.samples = VK_SAMPLE_COUNT_1_BIT;
            fxaa_source_image_create_info.tiling = VK_IMAGE_TILING_OPTIMAL;
            fxaa_source_image_create_info.usage =
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            fxaa_source_image_create_info.sharingMode =
                VK_SHARING_MODE_EXCLUSIVE;
            fxaa_source_image_create_info.queueFamilyIndexCount = 0;
            fxaa_source_image_create_info.pQueueFamilyIndices = nullptr;
            fxaa_source_image_create_info.initialLayout =
                VK_IMAGE_LAYOUT_UNDEFINED;
            if (dfn.vkCreateImage(device, &fxaa_source_image_create_info,
                                  nullptr, &fxaa_source_image_) != VK_SUCCESS) {
              XELOGE("Failed to create the FXAA source image");
              use_fxaa = false;
            } else {
              VkMemoryRequirements fxaa_source_memory_requirements;
              dfn.vkGetImageMemoryRequirements(
                  device, fxaa_source_image_, &fxaa_source_memory_requirements);
              VkMemoryAllocateInfo fxaa_source_memory_allocate_info;
              fxaa_source_memory_allocate_info.sType =
                  VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
              fxaa_source_memory_allocate_info.pNext = nullptr;
              fxaa_source_memory_allocate_info.allocationSize =
                  fxaa_source_memory_requirements.size;
              fxaa_source_memory_allocate_info.memoryTypeIndex =
                  ui::vulkan::util::ChooseMemoryType(
                      vulkan_device->memory_types(),
                      fxaa_source_memory_requirements.memoryTypeBits,
                      ui::vulkan::util::MemoryPurpose::kDeviceLocal);
              if (fxaa_source_memory_allocate_info.memoryTypeIndex ==
                      UINT32_MAX ||
                  dfn.vkAllocateMemory(
                      device, &fxaa_source_memory_allocate_info, nullptr,
                      &fxaa_source_memory_) != VK_SUCCESS) {
                XELOGE("Failed to allocate FXAA source image memory");
                dfn.vkDestroyImage(device, fxaa_source_image_, nullptr);
                fxaa_source_image_ = VK_NULL_HANDLE;
                use_fxaa = false;
              } else if (dfn.vkBindImageMemory(device, fxaa_source_image_,
                                               fxaa_source_memory_,
                                               0) != VK_SUCCESS) {
                XELOGE("Failed to bind FXAA source image memory");
                dfn.vkFreeMemory(device, fxaa_source_memory_, nullptr);
                fxaa_source_memory_ = VK_NULL_HANDLE;
                dfn.vkDestroyImage(device, fxaa_source_image_, nullptr);
                fxaa_source_image_ = VK_NULL_HANDLE;
                use_fxaa = false;
              } else {
                VkImageViewCreateInfo fxaa_source_image_view_create_info;
                fxaa_source_image_view_create_info.sType =
                    VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                fxaa_source_image_view_create_info.pNext = nullptr;
                fxaa_source_image_view_create_info.flags = 0;
                fxaa_source_image_view_create_info.image = fxaa_source_image_;
                fxaa_source_image_view_create_info.viewType =
                    VK_IMAGE_VIEW_TYPE_2D;
                fxaa_source_image_view_create_info.format = kFxaaSourceFormat;
                fxaa_source_image_view_create_info.components.r =
                    VK_COMPONENT_SWIZZLE_IDENTITY;
                fxaa_source_image_view_create_info.components.g =
                    VK_COMPONENT_SWIZZLE_IDENTITY;
                fxaa_source_image_view_create_info.components.b =
                    VK_COMPONENT_SWIZZLE_IDENTITY;
                fxaa_source_image_view_create_info.components.a =
                    VK_COMPONENT_SWIZZLE_IDENTITY;
                fxaa_source_image_view_create_info.subresourceRange.aspectMask =
                    VK_IMAGE_ASPECT_COLOR_BIT;
                fxaa_source_image_view_create_info.subresourceRange
                    .baseMipLevel = 0;
                fxaa_source_image_view_create_info.subresourceRange.levelCount =
                    1;
                fxaa_source_image_view_create_info.subresourceRange
                    .baseArrayLayer = 0;
                fxaa_source_image_view_create_info.subresourceRange.layerCount =
                    1;
                if (dfn.vkCreateImageView(
                        device, &fxaa_source_image_view_create_info, nullptr,
                        &fxaa_source_image_view_) != VK_SUCCESS) {
                  XELOGE("Failed to create the FXAA source image view");
                  dfn.vkFreeMemory(device, fxaa_source_memory_, nullptr);
                  fxaa_source_memory_ = VK_NULL_HANDLE;
                  dfn.vkDestroyImage(device, fxaa_source_image_, nullptr);
                  fxaa_source_image_ = VK_NULL_HANDLE;
                  use_fxaa = false;
                } else {
                  fxaa_source_width_ = frontbuffer_width_scaled;
                  fxaa_source_height_ = frontbuffer_height_scaled;
                }
              }
            }
          }
        }

        // FXAA can result in more than 8 bits of precision.
        context.SetIs8bpc(!use_pwl_gamma_ramp && !use_fxaa);

        // Update the gamma ramp if it's out of date.
        uint32_t& gamma_ramp_frame_index_ref =
            use_pwl_gamma_ramp ? gamma_ramp_pwl_current_frame_
                               : gamma_ramp_256_entry_table_current_frame_;
        if (gamma_ramp_frame_index_ref == UINT32_MAX) {
          constexpr uint32_t kGammaRampSize256EntryTable =
              sizeof(uint32_t) * 256;
          constexpr uint32_t kGammaRampSizePWL = sizeof(uint16_t) * 2 * 3 * 128;
          constexpr uint32_t kGammaRampSize =
              kGammaRampSize256EntryTable + kGammaRampSizePWL;
          uint32_t gamma_ramp_offset_in_frame =
              use_pwl_gamma_ramp ? kGammaRampSize256EntryTable : 0;
          uint32_t gamma_ramp_upload_offset =
              kGammaRampSize * swap_frame_index + gamma_ramp_offset_in_frame;
          uint32_t gamma_ramp_size = use_pwl_gamma_ramp
                                         ? kGammaRampSizePWL
                                         : kGammaRampSize256EntryTable;
          void* gamma_ramp_frame_upload =
              reinterpret_cast<uint8_t*>(gamma_ramp_upload_mapping_) +
              gamma_ramp_upload_offset;
          if (std::endian::native != std::endian::little &&
              use_pwl_gamma_ramp) {
            // R16G16 is first R16, where the shader expects the base, and
            // second G16, where the delta should be, but gamma_ramp_pwl_rgb()
            // is an array of 32-bit DC_LUT_PWL_DATA registers - swap 16 bits in
            // each 32.
            auto gamma_ramp_pwl_upload =
                reinterpret_cast<reg::DC_LUT_PWL_DATA*>(
                    gamma_ramp_frame_upload);
            const reg::DC_LUT_PWL_DATA* gamma_ramp_pwl = gamma_ramp_pwl_rgb();
            for (size_t i = 0; i < 128 * 3; ++i) {
              reg::DC_LUT_PWL_DATA& gamma_ramp_pwl_upload_entry =
                  gamma_ramp_pwl_upload[i];
              reg::DC_LUT_PWL_DATA gamma_ramp_pwl_entry = gamma_ramp_pwl[i];
              gamma_ramp_pwl_upload_entry.base = gamma_ramp_pwl_entry.delta;
              gamma_ramp_pwl_upload_entry.delta = gamma_ramp_pwl_entry.base;
            }
          } else {
            std::memcpy(
                gamma_ramp_frame_upload,
                use_pwl_gamma_ramp
                    ? static_cast<const void*>(gamma_ramp_pwl_rgb())
                    : static_cast<const void*>(gamma_ramp_256_entry_table()),
                gamma_ramp_size);
          }
          bool gamma_ramp_has_upload_buffer =
              gamma_ramp_upload_buffer_memory_ != VK_NULL_HANDLE;
          ui::vulkan::util::FlushMappedMemoryRange(
              vulkan_device,
              gamma_ramp_has_upload_buffer ? gamma_ramp_upload_buffer_memory_
                                           : gamma_ramp_buffer_memory_,
              gamma_ramp_upload_memory_type_, gamma_ramp_upload_offset,
              gamma_ramp_upload_memory_size_, gamma_ramp_size);
          if (gamma_ramp_has_upload_buffer) {
            // Copy from the host-visible buffer to the device-local one.
            PushBufferMemoryBarrier(
                gamma_ramp_buffer_, gamma_ramp_offset_in_frame, gamma_ramp_size,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_READ_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_QUEUE_FAMILY_IGNORED,
                VK_QUEUE_FAMILY_IGNORED, false);
            SubmitBarriers(true);
            InsertDebugMarker("Gamma Ramp Upload: %u bytes",
                              static_cast<uint32_t>(gamma_ramp_size));
            VkBufferCopy gamma_ramp_buffer_copy;
            gamma_ramp_buffer_copy.srcOffset = gamma_ramp_upload_offset;
            gamma_ramp_buffer_copy.dstOffset = gamma_ramp_offset_in_frame;
            gamma_ramp_buffer_copy.size = gamma_ramp_size;
            deferred_command_buffer_.CmdVkCopyBuffer(gamma_ramp_upload_buffer_,
                                                     gamma_ramp_buffer_, 1,
                                                     &gamma_ramp_buffer_copy);
            PushBufferMemoryBarrier(
                gamma_ramp_buffer_, gamma_ramp_offset_in_frame, gamma_ramp_size,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, false);
          }
          // The device-local, but not host-visible, gamma ramp buffer doesn't
          // have per-frame sets of gamma ramps.
          gamma_ramp_frame_index_ref =
              gamma_ramp_has_upload_buffer ? 0 : swap_frame_index;
        }

        // Track FXAA source texture submission.
        if (use_fxaa) {
          fxaa_source_last_submission_ = GetCurrentSubmission();
        }

        // Determine the destination image for gamma application.
        // If FXAA is enabled, gamma writes to the FXAA source texture.
        // Otherwise, it writes directly to the guest output.
        VkImage apply_gamma_dest_image =
            use_fxaa ? fxaa_source_image_ : vulkan_context.image();
        VkImageView apply_gamma_dest_image_view =
            use_fxaa ? fxaa_source_image_view_ : vulkan_context.image_view();

        // Transition destination image for compute shader storage image write.
        if (use_fxaa) {
          // FXAA source - transition from undefined (we'll be overwriting).
          PushImageMemoryBarrier(apply_gamma_dest_image,
                                 ui::vulkan::util::InitializeSubresourceRange(),
                                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                 VK_ACCESS_SHADER_WRITE_BIT,
                                 VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_GENERAL);
        } else if (vulkan_context.image_ever_written_previously()) {
          // Guest output - insert a barrier after the last presenter's usage.
          // Will be overwriting all the contents, so oldLayout can be
          // UNDEFINED.
          PushImageMemoryBarrier(
              apply_gamma_dest_image,
              ui::vulkan::util::InitializeSubresourceRange(),
              ui::vulkan::VulkanPresenter::kGuestOutputInternalStageMask,
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
              ui::vulkan::VulkanPresenter::kGuestOutputInternalAccessMask,
              VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
              VK_IMAGE_LAYOUT_GENERAL);
        } else {
          // Guest output - first write to the image, just transition.
          PushImageMemoryBarrier(apply_gamma_dest_image,
                                 ui::vulkan::util::InitializeSubresourceRange(),
                                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                 VK_ACCESS_SHADER_WRITE_BIT,
                                 VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_GENERAL);
        }

        // End the current render pass before inserting barriers.
        SubmitBarriers(true);

        PushDebugMarker("Apply Gamma Ramp: %s%s",
                        use_pwl_gamma_ramp ? "PWL" : "256-entry table",
                        use_fxaa ? " (with FXAA luma)" : "");

        // Select the appropriate gamma pipeline.
        VkPipeline gamma_pipeline;
        if (use_pwl_gamma_ramp) {
          gamma_pipeline = use_fxaa ? swap_apply_gamma_pwl_fxaa_luma_pipeline_
                                    : swap_apply_gamma_pwl_pipeline_;
        } else {
          gamma_pipeline =
              use_fxaa ? swap_apply_gamma_256_entry_table_fxaa_luma_pipeline_
                       : swap_apply_gamma_256_entry_table_pipeline_;
        }
        deferred_command_buffer_.CmdVkBindPipeline(
            VK_PIPELINE_BIND_POINT_COMPUTE, gamma_pipeline);

        // Update the source descriptor set with the swap texture.
        VkDescriptorSet swap_descriptor_source =
            swap_descriptors_source_[swap_frame_index];
        VkDescriptorImageInfo swap_descriptor_source_image_info;
        swap_descriptor_source_image_info.sampler = VK_NULL_HANDLE;
        swap_descriptor_source_image_info.imageView = swap_texture_view;
        swap_descriptor_source_image_info.imageLayout =
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkWriteDescriptorSet swap_descriptor_source_write;
        swap_descriptor_source_write.sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        swap_descriptor_source_write.pNext = nullptr;
        swap_descriptor_source_write.dstSet = swap_descriptor_source;
        swap_descriptor_source_write.dstBinding = 0;
        swap_descriptor_source_write.dstArrayElement = 0;
        swap_descriptor_source_write.descriptorCount = 1;
        swap_descriptor_source_write.descriptorType =
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        swap_descriptor_source_write.pImageInfo =
            &swap_descriptor_source_image_info;
        swap_descriptor_source_write.pBufferInfo = nullptr;
        swap_descriptor_source_write.pTexelBufferView = nullptr;

        // Update the destination descriptor set with the destination image.
        // When FXAA is enabled, use a separate descriptor set for writing to
        // FXAA source to avoid the issue where both passes would use the same
        // descriptor set (which gets updated twice before submission).
        VkDescriptorSet swap_descriptor_dest =
            use_fxaa ? fxaa_source_storage_descriptors_[swap_frame_index]
                     : swap_descriptors_dest_[swap_frame_index];
        VkDescriptorImageInfo swap_descriptor_dest_image_info;
        swap_descriptor_dest_image_info.sampler = VK_NULL_HANDLE;
        swap_descriptor_dest_image_info.imageView = apply_gamma_dest_image_view;
        swap_descriptor_dest_image_info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkWriteDescriptorSet swap_descriptor_dest_write;
        swap_descriptor_dest_write.sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        swap_descriptor_dest_write.pNext = nullptr;
        swap_descriptor_dest_write.dstSet = swap_descriptor_dest;
        swap_descriptor_dest_write.dstBinding = 0;
        swap_descriptor_dest_write.dstArrayElement = 0;
        swap_descriptor_dest_write.descriptorCount = 1;
        swap_descriptor_dest_write.descriptorType =
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        swap_descriptor_dest_write.pImageInfo =
            &swap_descriptor_dest_image_info;
        swap_descriptor_dest_write.pBufferInfo = nullptr;
        swap_descriptor_dest_write.pTexelBufferView = nullptr;

        std::array<VkWriteDescriptorSet, 2> swap_descriptor_writes = {
            swap_descriptor_source_write, swap_descriptor_dest_write};
        dfn.vkUpdateDescriptorSets(device,
                                   uint32_t(swap_descriptor_writes.size()),
                                   swap_descriptor_writes.data(), 0, nullptr);

        // Set push constants.
        ApplyGammaConstants apply_gamma_constants;
        apply_gamma_constants.size[0] = frontbuffer_width_scaled;
        apply_gamma_constants.size[1] = frontbuffer_height_scaled;
        apply_gamma_constants.color_space = swap_color_space_;
        deferred_command_buffer_.CmdVkPushConstants(
            swap_apply_gamma_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
            sizeof(apply_gamma_constants), &apply_gamma_constants);

        // Bind descriptor sets.
        std::array<VkDescriptorSet, kSwapApplyGammaDescriptorSetCount>
            swap_descriptor_sets{};
        swap_descriptor_sets[kSwapApplyGammaDescriptorSetRamp] =
            swap_descriptors_gamma_ramp_[2 * gamma_ramp_frame_index_ref +
                                         uint32_t(use_pwl_gamma_ramp)];
        swap_descriptor_sets[kSwapApplyGammaDescriptorSetSource] =
            swap_descriptor_source;
        swap_descriptor_sets[kSwapApplyGammaDescriptorSetDest] =
            swap_descriptor_dest;
        // TODO(Triang3l): Red / blue swap without imageViewFormatSwizzle.
        deferred_command_buffer_.CmdVkBindDescriptorSets(
            VK_PIPELINE_BIND_POINT_COMPUTE, swap_apply_gamma_pipeline_layout_,
            0, uint32_t(swap_descriptor_sets.size()),
            swap_descriptor_sets.data(), 0, nullptr);

        // Dispatch compute shader. Local size is 16x8.
        uint32_t group_count_x = (frontbuffer_width_scaled + 15) / 16;
        uint32_t group_count_y = (frontbuffer_height_scaled + 7) / 8;
        ++submission_in_progress_.dispatch_count;
        deferred_command_buffer_.CmdVkDispatch(group_count_x, group_count_y, 1);

        PopDebugMarker();

        // Apply FXAA if enabled.
        if (use_fxaa) {
          PushDebugMarker("FXAA: %s",
                          swap_post_effect == SwapPostEffect::kFxaaExtreme
                              ? "Extreme"
                              : "Standard");

          // Transition FXAA source from storage image write to sampled read.
          // Transition guest output to storage image write.
          PushImageMemoryBarrier(
              fxaa_source_image_,
              ui::vulkan::util::InitializeSubresourceRange(),
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
              VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
          if (vulkan_context.image_ever_written_previously()) {
            PushImageMemoryBarrier(
                vulkan_context.image(),
                ui::vulkan::util::InitializeSubresourceRange(),
                ui::vulkan::VulkanPresenter::kGuestOutputInternalStageMask,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                ui::vulkan::VulkanPresenter::kGuestOutputInternalAccessMask,
                VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL);
          } else {
            PushImageMemoryBarrier(
                vulkan_context.image(),
                ui::vulkan::util::InitializeSubresourceRange(),
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL);
          }
          SubmitBarriers(true);

          // Bind FXAA pipeline.
          deferred_command_buffer_.CmdVkBindPipeline(
              VK_PIPELINE_BIND_POINT_COMPUTE,
              swap_post_effect == SwapPostEffect::kFxaaExtreme
                  ? fxaa_extreme_pipeline_
                  : fxaa_pipeline_);

          // Update FXAA source descriptor (combined image sampler).
          VkDescriptorSet fxaa_source_descriptor =
              fxaa_source_descriptors_[swap_frame_index];
          VkDescriptorImageInfo fxaa_source_descriptor_image_info;
          fxaa_source_descriptor_image_info.sampler = fxaa_sampler_;
          fxaa_source_descriptor_image_info.imageView = fxaa_source_image_view_;
          fxaa_source_descriptor_image_info.imageLayout =
              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
          VkWriteDescriptorSet fxaa_source_descriptor_write;
          fxaa_source_descriptor_write.sType =
              VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
          fxaa_source_descriptor_write.pNext = nullptr;
          fxaa_source_descriptor_write.dstSet = fxaa_source_descriptor;
          fxaa_source_descriptor_write.dstBinding = 0;
          fxaa_source_descriptor_write.dstArrayElement = 0;
          fxaa_source_descriptor_write.descriptorCount = 1;
          fxaa_source_descriptor_write.descriptorType =
              VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
          fxaa_source_descriptor_write.pImageInfo =
              &fxaa_source_descriptor_image_info;
          fxaa_source_descriptor_write.pBufferInfo = nullptr;
          fxaa_source_descriptor_write.pTexelBufferView = nullptr;

          // Update FXAA destination descriptor (guest output image).
          VkDescriptorSet fxaa_dest_descriptor =
              swap_descriptors_dest_[swap_frame_index];
          VkDescriptorImageInfo fxaa_dest_descriptor_image_info;
          fxaa_dest_descriptor_image_info.sampler = VK_NULL_HANDLE;
          fxaa_dest_descriptor_image_info.imageView =
              vulkan_context.image_view();
          fxaa_dest_descriptor_image_info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
          VkWriteDescriptorSet fxaa_dest_descriptor_write;
          fxaa_dest_descriptor_write.sType =
              VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
          fxaa_dest_descriptor_write.pNext = nullptr;
          fxaa_dest_descriptor_write.dstSet = fxaa_dest_descriptor;
          fxaa_dest_descriptor_write.dstBinding = 0;
          fxaa_dest_descriptor_write.dstArrayElement = 0;
          fxaa_dest_descriptor_write.descriptorCount = 1;
          fxaa_dest_descriptor_write.descriptorType =
              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
          fxaa_dest_descriptor_write.pImageInfo =
              &fxaa_dest_descriptor_image_info;
          fxaa_dest_descriptor_write.pBufferInfo = nullptr;
          fxaa_dest_descriptor_write.pTexelBufferView = nullptr;

          std::array<VkWriteDescriptorSet, 2> fxaa_descriptor_writes = {
              fxaa_source_descriptor_write, fxaa_dest_descriptor_write};
          dfn.vkUpdateDescriptorSets(device,
                                     uint32_t(fxaa_descriptor_writes.size()),
                                     fxaa_descriptor_writes.data(), 0, nullptr);

          // Set FXAA push constants.
          FxaaConstants fxaa_constants;
          fxaa_constants.size[0] = frontbuffer_width_scaled;
          fxaa_constants.size[1] = frontbuffer_height_scaled;
          fxaa_constants.size_inv[0] =
              1.0f / static_cast<float>(frontbuffer_width_scaled);
          fxaa_constants.size_inv[1] =
              1.0f / static_cast<float>(frontbuffer_height_scaled);
          deferred_command_buffer_.CmdVkPushConstants(
              fxaa_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
              sizeof(fxaa_constants), &fxaa_constants);

          // Bind FXAA descriptor sets.
          std::array<VkDescriptorSet, 2> fxaa_descriptor_sets = {
              fxaa_dest_descriptor, fxaa_source_descriptor};
          deferred_command_buffer_.CmdVkBindDescriptorSets(
              VK_PIPELINE_BIND_POINT_COMPUTE, fxaa_pipeline_layout_, 0,
              uint32_t(fxaa_descriptor_sets.size()),
              fxaa_descriptor_sets.data(), 0, nullptr);

          // Dispatch FXAA compute shader.
          ++submission_in_progress_.dispatch_count;
          deferred_command_buffer_.CmdVkDispatch(group_count_x, group_count_y,
                                                 1);

          PopDebugMarker();
        }

#if XE_PLATFORM_PS5
        // XPS360 6a record: the presented frame into the bug recorder's ring.
        SubmitBarriers(true);
        // XPS360 pq: SMAA / CAS / brightness on the game's frame, before the
        // bug recorder and the in-game overlay.
        submission_in_progress_.dispatch_count += xps360_pq::Run(
            vulkan_device, deferred_command_buffer_, vulkan_context.image(),
            vulkan_context.image_view(), frontbuffer_width_scaled,
            frontbuffer_height_scaled, swap_frame_index, GetCurrentSubmission(),
            GetCompletedSubmission());
        xps360_6a::Record(
            vulkan_device, deferred_command_buffer_,
            vulkan_context.image_view(), guest_output_image_version,
            frontbuffer_width_scaled, frontbuffer_height_scaled,
            GetCurrentSubmission(), GetCompletedSubmission(),
            xps360_resolve_counter_, xps360_uber_ ? xps360_uber_->draws : 0,
            render_target_cache_->GetPath() ==
                RenderTargetCache::Path::kPixelShaderInterlock);
#endif
        // Insert the release barrier - transition from GENERAL to the
        // presenter's expected layout.
        PushImageMemoryBarrier(
            vulkan_context.image(),
            ui::vulkan::util::InitializeSubresourceRange(),
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            ui::vulkan::VulkanPresenter::kGuestOutputInternalStageMask,
            VK_ACCESS_SHADER_WRITE_BIT,
            ui::vulkan::VulkanPresenter::kGuestOutputInternalAccessMask,
            VK_IMAGE_LAYOUT_GENERAL,
            ui::vulkan::VulkanPresenter::kGuestOutputInternalLayout);

        // Need to submit all the commands before giving the image back to the
        // presenter so it can submit its own commands for displaying it to the
        // queue, and also need to submit the release barrier.
#if XE_PLATFORM_PS5
        // XPS360 5k (swap async): the presenter's fence goes with the job.
        if (cvars::ps5_swap_async && cvars::ps5_async_submit) {
          xps360_swap_fence_fn_ = vulkan_context.xps360_fence_submit;
        }
        xps360_swap_fence_taken_ = false;
        EndSubmission(true);
        vulkan_context.xps360_fence_taken = xps360_swap_fence_taken_;
        xps360_swap_fence_taken_ = false;
        xps360_swap_fence_fn_ = nullptr;
#else
        EndSubmission(true);
#endif
        return true;
      });

  // End the frame even if did not present for any reason (the image refresher
  // was not called), to prevent leaking per-frame resources.
  EndSubmission(true);
}

void VulkanCommandProcessor::OnPrimaryBufferEnd() {
  // Pump any completed resolves now since the guest is likely about to poll.
  PumpQueryResolves();
  PumpPendingRetire();

  if (cvars::submit_on_primary_buffer_end && submission_open_ &&
      !scratch_buffer_used_) {
#if XE_PLATFORM_PS5
    xps360_end_reason_ =  // XPS360 4h (reason: primary end)
        ui::vulkan::VulkanDevice::Queue::kXps360SrcPrimaryEnd;
#endif
    EndSubmission(false);
  }
}

bool VulkanCommandProcessor::PushBufferMemoryBarrier(
    VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size,
    VkPipelineStageFlags src_stage_mask, VkPipelineStageFlags dst_stage_mask,
    VkAccessFlags src_access_mask, VkAccessFlags dst_access_mask,
    uint32_t src_queue_family_index, uint32_t dst_queue_family_index,
    bool skip_if_equal) {
  if (skip_if_equal && src_stage_mask == dst_stage_mask &&
      src_access_mask == dst_access_mask &&
      src_queue_family_index == dst_queue_family_index) {
    return false;
  }

  // Separate different barriers for overlapping buffer ranges into different
  // pipeline barrier commands.
  for (const VkBufferMemoryBarrier& other_buffer_memory_barrier :
       pending_barriers_buffer_memory_barriers_) {
    if (other_buffer_memory_barrier.buffer != buffer ||
        (size != VK_WHOLE_SIZE &&
         offset + size <= other_buffer_memory_barrier.offset) ||
        (other_buffer_memory_barrier.size != VK_WHOLE_SIZE &&
         other_buffer_memory_barrier.offset +
                 other_buffer_memory_barrier.size <=
             offset)) {
      continue;
    }
    if (other_buffer_memory_barrier.offset == offset &&
        other_buffer_memory_barrier.size == size &&
        other_buffer_memory_barrier.srcAccessMask == src_access_mask &&
        other_buffer_memory_barrier.dstAccessMask == dst_access_mask &&
        other_buffer_memory_barrier.srcQueueFamilyIndex ==
            src_queue_family_index &&
        other_buffer_memory_barrier.dstQueueFamilyIndex ==
            dst_queue_family_index) {
      // The barrier is already pending.
      current_pending_barrier_.src_stage_mask |= src_stage_mask;
      current_pending_barrier_.dst_stage_mask |= dst_stage_mask;
      return true;
    }
    SplitPendingBarrier();
    break;
  }

  current_pending_barrier_.src_stage_mask |= src_stage_mask;
  current_pending_barrier_.dst_stage_mask |= dst_stage_mask;
  VkBufferMemoryBarrier& buffer_memory_barrier =
      pending_barriers_buffer_memory_barriers_.emplace_back();
  buffer_memory_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
  buffer_memory_barrier.pNext = nullptr;
  buffer_memory_barrier.srcAccessMask = src_access_mask;
  buffer_memory_barrier.dstAccessMask = dst_access_mask;
  buffer_memory_barrier.srcQueueFamilyIndex = src_queue_family_index;
  buffer_memory_barrier.dstQueueFamilyIndex = dst_queue_family_index;
  buffer_memory_barrier.buffer = buffer;
  buffer_memory_barrier.offset = offset;
  buffer_memory_barrier.size = size;
  return true;
}

bool VulkanCommandProcessor::PushImageMemoryBarrier(
    VkImage image, const VkImageSubresourceRange& subresource_range,
    VkPipelineStageFlags src_stage_mask, VkPipelineStageFlags dst_stage_mask,
    VkAccessFlags src_access_mask, VkAccessFlags dst_access_mask,
    VkImageLayout old_layout, VkImageLayout new_layout,
    uint32_t src_queue_family_index, uint32_t dst_queue_family_index,
    bool skip_if_equal, const VkSampleLocationsInfoEXT* sample_locations) {
  if (skip_if_equal && src_stage_mask == dst_stage_mask &&
      src_access_mask == dst_access_mask && old_layout == new_layout &&
      src_queue_family_index == dst_queue_family_index) {
    return false;
  }

  // Separate different barriers for overlapping image subresource ranges into
  // different pipeline barrier commands.
  for (const VkImageMemoryBarrier& other_image_memory_barrier :
       pending_barriers_image_memory_barriers_) {
    if (other_image_memory_barrier.image != image ||
        !(other_image_memory_barrier.subresourceRange.aspectMask &
          subresource_range.aspectMask) ||
        (subresource_range.levelCount != VK_REMAINING_MIP_LEVELS &&
         subresource_range.baseMipLevel + subresource_range.levelCount <=
             other_image_memory_barrier.subresourceRange.baseMipLevel) ||
        (other_image_memory_barrier.subresourceRange.levelCount !=
             VK_REMAINING_MIP_LEVELS &&
         other_image_memory_barrier.subresourceRange.baseMipLevel +
                 other_image_memory_barrier.subresourceRange.levelCount <=
             subresource_range.baseMipLevel) ||
        (subresource_range.layerCount != VK_REMAINING_ARRAY_LAYERS &&
         subresource_range.baseArrayLayer + subresource_range.layerCount <=
             other_image_memory_barrier.subresourceRange.baseArrayLayer) ||
        (other_image_memory_barrier.subresourceRange.layerCount !=
             VK_REMAINING_ARRAY_LAYERS &&
         other_image_memory_barrier.subresourceRange.baseArrayLayer +
                 other_image_memory_barrier.subresourceRange.layerCount <=
             subresource_range.baseArrayLayer)) {
      continue;
    }
    if (other_image_memory_barrier.pNext == sample_locations &&
        other_image_memory_barrier.subresourceRange.aspectMask ==
            subresource_range.aspectMask &&
        other_image_memory_barrier.subresourceRange.baseMipLevel ==
            subresource_range.baseMipLevel &&
        other_image_memory_barrier.subresourceRange.levelCount ==
            subresource_range.levelCount &&
        other_image_memory_barrier.subresourceRange.baseArrayLayer ==
            subresource_range.baseArrayLayer &&
        other_image_memory_barrier.subresourceRange.layerCount ==
            subresource_range.layerCount &&
        other_image_memory_barrier.srcAccessMask == src_access_mask &&
        other_image_memory_barrier.dstAccessMask == dst_access_mask &&
        other_image_memory_barrier.oldLayout == old_layout &&
        other_image_memory_barrier.newLayout == new_layout &&
        other_image_memory_barrier.srcQueueFamilyIndex ==
            src_queue_family_index &&
        other_image_memory_barrier.dstQueueFamilyIndex ==
            dst_queue_family_index) {
      // The barrier is already pending.
      current_pending_barrier_.src_stage_mask |= src_stage_mask;
      current_pending_barrier_.dst_stage_mask |= dst_stage_mask;
      return true;
    }
    SplitPendingBarrier();
    break;
  }

  current_pending_barrier_.src_stage_mask |= src_stage_mask;
  current_pending_barrier_.dst_stage_mask |= dst_stage_mask;
  VkImageMemoryBarrier& image_memory_barrier =
      pending_barriers_image_memory_barriers_.emplace_back();
  image_memory_barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  image_memory_barrier.pNext = sample_locations;
  image_memory_barrier.srcAccessMask = src_access_mask;
  image_memory_barrier.dstAccessMask = dst_access_mask;
  image_memory_barrier.oldLayout = old_layout;
  image_memory_barrier.newLayout = new_layout;
  image_memory_barrier.srcQueueFamilyIndex = src_queue_family_index;
  image_memory_barrier.dstQueueFamilyIndex = dst_queue_family_index;
  image_memory_barrier.image = image;
  image_memory_barrier.subresourceRange = subresource_range;
  return true;
}

bool VulkanCommandProcessor::SubmitBarriers(bool force_end_render_pass) {
  assert_true(submission_open_);
  SplitPendingBarrier();
  if (pending_barriers_.empty()) {
    if (force_end_render_pass) {
      EndRenderPass();
    }
    return false;
  }
  EndRenderPass();
  for (auto it = pending_barriers_.cbegin(); it != pending_barriers_.cend();
       ++it) {
    auto it_next = std::next(it);
    bool is_last = it_next == pending_barriers_.cend();
    // .data() + offset, not &[offset], for buffer and image barriers, because
    // if there are no buffer or image memory barriers in the last pipeline
    // barriers, the offsets may be equal to the sizes of the vectors.
    deferred_command_buffer_.CmdVkPipelineBarrier(
        it->src_stage_mask ? it->src_stage_mask
                           : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        it->dst_stage_mask ? it->dst_stage_mask
                           : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
        0, 0, nullptr,
        uint32_t((is_last ? pending_barriers_buffer_memory_barriers_.size()
                          : it_next->buffer_memory_barriers_offset) -
                 it->buffer_memory_barriers_offset),
        pending_barriers_buffer_memory_barriers_.data() +
            it->buffer_memory_barriers_offset,
        uint32_t((is_last ? pending_barriers_image_memory_barriers_.size()
                          : it_next->image_memory_barriers_offset) -
                 it->image_memory_barriers_offset),
        pending_barriers_image_memory_barriers_.data() +
            it->image_memory_barriers_offset);
  }
  pending_barriers_.clear();
  pending_barriers_buffer_memory_barriers_.clear();
  pending_barriers_image_memory_barriers_.clear();
  current_pending_barrier_.buffer_memory_barriers_offset = 0;
  current_pending_barrier_.image_memory_barriers_offset = 0;
  return true;
}

void VulkanCommandProcessor::SubmitBarriersAndEnterRenderTargetCacheRenderPass(
    VkRenderPass render_pass,
    const VulkanRenderTargetCache::Framebuffer* framebuffer) {
  SCOPE_profile_cpu_f("gpu");
  SubmitBarriers(false);

  const ui::vulkan::VulkanDevice* vulkan_device = GetVulkanDevice();
  bool use_dynamic_rendering = cvars::vulkan_dynamic_rendering &&
                               vulkan_device->properties().dynamicRendering;

  // Check if we can stay in the current render pass.
  if (use_dynamic_rendering) {
    // For dynamic rendering, compare framebuffer directly.
    if (in_render_pass_ && current_framebuffer_ == framebuffer &&
        current_render_pass_ == VK_NULL_HANDLE) {
      return;
    }
  } else {
    if (current_render_pass_ == render_pass &&
        current_framebuffer_ == framebuffer) {
      return;
    }
  }

  // End current render pass/rendering if active, via EndRenderPass so any open
  // occlusion query segment is closed first. A query begun inside the pass must
  // be ended before the pass is.
  EndRenderPass();

  // Clear released ZPD counter slots while no pass is open, so a hybrid query
  // opening inside this pass finds a clean slot without breaking it.
  if (host_query_pool_ && host_query_pool_->has_dirty_counters()) {
    host_query_pool_->FlushCounterClears(deferred_command_buffer_);
  }

  current_render_pass_ = use_dynamic_rendering ? VK_NULL_HANDLE : render_pass;
  current_framebuffer_ = framebuffer;

  if (use_dynamic_rendering) {
    // Use dynamic rendering - construct VkRenderingInfo from render targets.
    // The PSI ("accuracy") path emulates EDRAM via SSBOs and uses no real
    // attachments (mirrors the zero-attachment fsi_render_pass_).
    VkRenderingAttachmentInfo color_attachments[xenos::kMaxColorRenderTargets];
    VkRenderingAttachmentInfo depth_attachment = {};
    VkRenderingAttachmentInfo stencil_attachment = {};
    uint32_t color_attachment_count = 0;

    bool has_depth = false;
    bool has_stencil = false;
    if (render_target_cache_->GetPath() ==
        RenderTargetCache::Path::kHostRenderTargets) {
      render_target_cache_->GetLastUpdateRenderingAttachments(
          color_attachments, &color_attachment_count, &depth_attachment,
          &stencil_attachment);
      has_depth =
          depth_attachment.sType == VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      has_stencil = stencil_attachment.sType ==
                    VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    }

    VkRenderingInfo rendering_info = {};
    rendering_info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering_info.renderArea.offset.x = 0;
    rendering_info.renderArea.offset.y = 0;
    rendering_info.renderArea.extent = framebuffer->host_extent;
    rendering_info.layerCount = 1;
    rendering_info.colorAttachmentCount = color_attachment_count;
    rendering_info.pColorAttachments =
        color_attachment_count ? color_attachments : nullptr;
    rendering_info.pDepthAttachment = has_depth ? &depth_attachment : nullptr;
    rendering_info.pStencilAttachment =
        has_stencil ? &stencil_attachment : nullptr;

    deferred_command_buffer_.CmdVkBeginRendering(&rendering_info);
  } else {
    // Use traditional render pass.
    VkRenderPassBeginInfo render_pass_begin_info;
    render_pass_begin_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    render_pass_begin_info.pNext = nullptr;
    render_pass_begin_info.renderPass = render_pass;
    render_pass_begin_info.framebuffer = framebuffer->framebuffer;
    render_pass_begin_info.renderArea.offset.x = 0;
    render_pass_begin_info.renderArea.offset.y = 0;
    // TODO(Triang3l): Actual dirty width / height in the deferred command
    // buffer.
    render_pass_begin_info.renderArea.extent = framebuffer->host_extent;
    render_pass_begin_info.clearValueCount = 0;
    render_pass_begin_info.pClearValues = nullptr;
    // The sample locations for automatic depth layout transitions and for the
    // subpass rasterization state when variableSampleLocations is false.
    deferred_command_buffer_.CmdVkBeginRenderPass(
        &render_pass_begin_info, VK_SUBPASS_CONTENTS_INLINE,
        framebuffer->render_pass_key.depth_and_color_used
            ? render_target_cache_->GetSampleLocationsInfo(
                  framebuffer->render_pass_key.msaa_samples, true)
            : nullptr,
        (framebuffer->render_pass_key.depth_and_color_used & 1) != 0);
  }
  in_render_pass_ = true;
  ++render_passes_total_;

  // Resume any pending ZPD segment now that the pass is open.
  OpenQuerySegment(false);
}

void VulkanCommandProcessor::SubmitBarriersAndEnterRenderTargetCacheRenderPass(
    VkRenderPass render_pass,
    const VulkanRenderTargetCache::Framebuffer* framebuffer,
    VkImageView transfer_dest_view, bool transfer_dest_is_depth) {
  SCOPE_profile_cpu_f("gpu");
  SubmitBarriers(false);

  const ui::vulkan::VulkanDevice* vulkan_device = GetVulkanDevice();
  bool use_dynamic_rendering = cvars::vulkan_dynamic_rendering &&
                               vulkan_device->properties().dynamicRendering;

  // Check if we can stay in the current render pass.
  if (use_dynamic_rendering) {
    // For dynamic rendering, compare framebuffer directly.
    if (in_render_pass_ && current_framebuffer_ == framebuffer &&
        current_render_pass_ == VK_NULL_HANDLE) {
      return;
    }
  } else {
    if (current_render_pass_ == render_pass &&
        current_framebuffer_ == framebuffer) {
      return;
    }
  }

  // End current render pass/rendering if active, via EndRenderPass so any open
  // occlusion query segment is closed first. A query begun inside the pass must
  // be ended before the pass is.
  EndRenderPass();

  current_render_pass_ = use_dynamic_rendering ? VK_NULL_HANDLE : render_pass;
  current_framebuffer_ = framebuffer;

  if (use_dynamic_rendering) {
    // Use dynamic rendering for transfers - construct VkRenderingInfo from
    // the transfer destination.
    VkRenderingAttachmentInfo color_attachment = {};
    VkRenderingAttachmentInfo depth_attachment = {};
    VkRenderingAttachmentInfo stencil_attachment = {};

    if (transfer_dest_is_depth) {
      depth_attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      depth_attachment.pNext = nullptr;
      depth_attachment.imageView = transfer_dest_view;
      depth_attachment.imageLayout =
          VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
      depth_attachment.resolveMode = VK_RESOLVE_MODE_NONE;
      depth_attachment.resolveImageView = VK_NULL_HANDLE;
      depth_attachment.resolveImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      depth_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      depth_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      depth_attachment.clearValue = {};
      // Stencil uses the same attachment.
      stencil_attachment = depth_attachment;
    } else {
      color_attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      color_attachment.pNext = nullptr;
      color_attachment.imageView = transfer_dest_view;
      color_attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      color_attachment.resolveMode = VK_RESOLVE_MODE_NONE;
      color_attachment.resolveImageView = VK_NULL_HANDLE;
      color_attachment.resolveImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      color_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      color_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      color_attachment.clearValue = {};
    }

    VkRenderingInfo rendering_info = {};
    rendering_info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering_info.renderArea.offset.x = 0;
    rendering_info.renderArea.offset.y = 0;
    rendering_info.renderArea.extent = framebuffer->host_extent;
    rendering_info.layerCount = 1;
    rendering_info.colorAttachmentCount = transfer_dest_is_depth ? 0 : 1;
    rendering_info.pColorAttachments =
        transfer_dest_is_depth ? nullptr : &color_attachment;
    rendering_info.pDepthAttachment =
        transfer_dest_is_depth ? &depth_attachment : nullptr;
    rendering_info.pStencilAttachment =
        transfer_dest_is_depth ? &stencil_attachment : nullptr;

    deferred_command_buffer_.CmdVkBeginRendering(&rendering_info);
  } else {
    // Use traditional render pass.
    VkRenderPassBeginInfo render_pass_begin_info;
    render_pass_begin_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    render_pass_begin_info.pNext = nullptr;
    render_pass_begin_info.renderPass = render_pass;
    render_pass_begin_info.framebuffer = framebuffer->framebuffer;
    render_pass_begin_info.renderArea.offset.x = 0;
    render_pass_begin_info.renderArea.offset.y = 0;
    render_pass_begin_info.renderArea.extent = framebuffer->host_extent;
    render_pass_begin_info.clearValueCount = 0;
    render_pass_begin_info.pClearValues = nullptr;
    // The sample locations for automatic depth layout transitions and for the
    // subpass rasterization state when variableSampleLocations is false.
    deferred_command_buffer_.CmdVkBeginRenderPass(
        &render_pass_begin_info, VK_SUBPASS_CONTENTS_INLINE,
        framebuffer->render_pass_key.depth_and_color_used
            ? render_target_cache_->GetSampleLocationsInfo(
                  framebuffer->render_pass_key.msaa_samples, true)
            : nullptr,
        (framebuffer->render_pass_key.depth_and_color_used & 1) != 0);
  }
  in_render_pass_ = true;
  ++render_passes_total_;

  OpenQuerySegment(false);
}

void VulkanCommandProcessor::EndRenderPass() {
  SCOPE_profile_cpu_f("gpu");
  assert_true(submission_open_);
  if (!in_render_pass_) {
    return;
  }
  // Close native Vulkan occlusion queries before ending the pass. FSI counter
  // segments don't use vkCmdBeginQuery / vkCmdEndQuery and can stay logically
  // open across render passes.
  if (active_segment_.segment_active && !active_query_is_fsi_) {
    CloseQuerySegment();
  }
  // Use current_render_pass_ to determine which end command to use.
  // VK_NULL_HANDLE means we used dynamic rendering, otherwise traditional.
  if (current_render_pass_ == VK_NULL_HANDLE) {
    deferred_command_buffer_.CmdVkEndRendering();
  } else {
    deferred_command_buffer_.CmdVkEndRenderPass();
  }
  current_render_pass_ = VK_NULL_HANDLE;
  current_framebuffer_ = nullptr;
  in_render_pass_ = false;

  RecordVIZPredicateCopies();
}

void VulkanCommandProcessor::DestroyScratchImageWhenIdle(
    VkImage image, VkImageView image_view, VkDeviceMemory memory) {
  // GetCurrentSubmission() only grows, so the deques stay sorted by it.
  uint64_t submission_current = GetCurrentSubmission();
  if (image_view != VK_NULL_HANDLE) {
    destroy_image_views_.emplace_back(submission_current, image_view);
  }
  if (image != VK_NULL_HANDLE) {
    destroy_images_.emplace_back(submission_current, image);
  }
  if (memory != VK_NULL_HANDLE) {
    destroy_memory_.emplace_back(submission_current, memory);
  }
}

void VulkanCommandProcessor::DestroyFramebufferWhenIdle(
    VkFramebuffer framebuffer) {
  if (framebuffer != VK_NULL_HANDLE) {
    destroy_framebuffers_.emplace_back(GetCurrentSubmission(), framebuffer);
  }
}

VkDescriptorSet VulkanCommandProcessor::AllocateSingleTransientDescriptor(
    SingleTransientDescriptorLayout transient_descriptor_layout) {
  assert_true(frame_open_);
  VkDescriptorSet descriptor_set;
  std::vector<VkDescriptorSet>& transient_descriptors_free =
      single_transient_descriptors_free_[size_t(transient_descriptor_layout)];
  if (!transient_descriptors_free.empty()) {
    descriptor_set = transient_descriptors_free.back();
    transient_descriptors_free.pop_back();
  } else {
    const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
    const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
    const VkDevice device = vulkan_device->device();
    ui::vulkan::LinkedTypeDescriptorSetAllocator*
        transient_descriptor_allocator;
    VkDescriptorPoolSize descriptor_counts[2];
    uint32_t descriptor_count_count = 1;
    switch (transient_descriptor_layout) {
      case SingleTransientDescriptorLayout::kStorageBuffer:
        transient_descriptor_allocator =
            &transient_descriptor_allocator_storage_buffer_;
        descriptor_counts[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        descriptor_counts[0].descriptorCount = 1;
        break;
      case SingleTransientDescriptorLayout::kStorageBufferAndStorageImage:
        transient_descriptor_allocator =
            &transient_descriptor_allocator_storage_buffer_and_image_;
        descriptor_counts[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        descriptor_counts[0].descriptorCount = 1;
        descriptor_counts[1].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        descriptor_counts[1].descriptorCount = 1;
        descriptor_count_count = 2;
        break;
      default:
        transient_descriptor_allocator =
            &transient_descriptor_allocator_uniform_buffer_;
        descriptor_counts[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        descriptor_counts[0].descriptorCount = 1;
        break;
    }
    descriptor_set = transient_descriptor_allocator->Allocate(
        GetSingleTransientDescriptorLayout(transient_descriptor_layout),
        descriptor_counts, descriptor_count_count);
    if (descriptor_set == VK_NULL_HANDLE) {
      return VK_NULL_HANDLE;
    }
  }
  UsedSingleTransientDescriptor used_descriptor;
  used_descriptor.frame = frame_current_;
  used_descriptor.layout = transient_descriptor_layout;
  used_descriptor.set = descriptor_set;
  single_transient_descriptors_used_.emplace_back(used_descriptor);
  return descriptor_set;
}

VkDescriptorSetLayout VulkanCommandProcessor::GetTextureDescriptorSetLayout(
    bool is_vertex, size_t texture_count, size_t sampler_count) {
  size_t binding_count = texture_count + sampler_count;
  if (!binding_count) {
    return descriptor_set_layout_empty_;
  }

  TextureDescriptorSetLayoutKey texture_descriptor_set_layout_key;
  texture_descriptor_set_layout_key.texture_count = uint32_t(texture_count);
  texture_descriptor_set_layout_key.sampler_count = uint32_t(sampler_count);
  texture_descriptor_set_layout_key.is_vertex = uint32_t(is_vertex);
  auto it_existing =
      descriptor_set_layouts_textures_.find(texture_descriptor_set_layout_key);
  if (it_existing != descriptor_set_layouts_textures_.end()) {
    return it_existing->second;
  }

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  descriptor_set_layout_bindings_.clear();
  descriptor_set_layout_bindings_.reserve(binding_count);
  VkShaderStageFlags stage_flags =
      is_vertex ? guest_shader_vertex_stages_ : VK_SHADER_STAGE_FRAGMENT_BIT;
  for (size_t i = 0; i < texture_count; ++i) {
    VkDescriptorSetLayoutBinding& descriptor_set_layout_binding =
        descriptor_set_layout_bindings_.emplace_back();
    descriptor_set_layout_binding.binding = uint32_t(i);
    descriptor_set_layout_binding.descriptorType =
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    descriptor_set_layout_binding.descriptorCount = 1;
    descriptor_set_layout_binding.stageFlags = stage_flags;
  }
  for (size_t i = 0; i < sampler_count; ++i) {
    VkDescriptorSetLayoutBinding& descriptor_set_layout_binding =
        descriptor_set_layout_bindings_.emplace_back();
    descriptor_set_layout_binding.binding = uint32_t(texture_count + i);
    descriptor_set_layout_binding.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    descriptor_set_layout_binding.descriptorCount = 1;
    descriptor_set_layout_binding.stageFlags = stage_flags;
  }
  VkDescriptorSetLayoutCreateInfo descriptor_set_layout_create_info;
  descriptor_set_layout_create_info.sType =
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  descriptor_set_layout_create_info.pNext = nullptr;
  descriptor_set_layout_create_info.flags = 0;
  descriptor_set_layout_create_info.bindingCount = uint32_t(binding_count);
  descriptor_set_layout_create_info.pBindings =
      descriptor_set_layout_bindings_.data();
  VkDescriptorSetLayout texture_descriptor_set_layout;
  if (dfn.vkCreateDescriptorSetLayout(
          device, &descriptor_set_layout_create_info, nullptr,
          &texture_descriptor_set_layout) != VK_SUCCESS) {
    return VK_NULL_HANDLE;
  }
  descriptor_set_layouts_textures_.emplace(texture_descriptor_set_layout_key,
                                           texture_descriptor_set_layout);
  return texture_descriptor_set_layout;
}

const VulkanPipelineCache::PipelineLayoutProvider*
VulkanCommandProcessor::GetPipelineLayout(size_t texture_count_pixel,
                                          size_t sampler_count_pixel,
                                          size_t texture_count_vertex,
                                          size_t sampler_count_vertex) {
  if (xps360_bindless_ && !xps360_bindless_uber_only_) {  // XPS360 5u bl1
    // XPS360 3g: one pixel-texture set layout (the bindless one) for all.
    texture_count_pixel = 0;
    sampler_count_pixel = 0;
  }
  PipelineLayoutKey pipeline_layout_key;
  pipeline_layout_key.texture_count_pixel = uint16_t(texture_count_pixel);
  pipeline_layout_key.sampler_count_pixel = uint16_t(sampler_count_pixel);
  pipeline_layout_key.texture_count_vertex = uint16_t(texture_count_vertex);
  pipeline_layout_key.sampler_count_vertex = uint16_t(sampler_count_vertex);
  // Called from the draw thread and from pipeline creation threads (deferred
  // translation), and reads/writes the shared layout maps +
  // GetTextureDescriptor SetLayout (only called from here), so serialize the
  // whole lookup+create.
  std::lock_guard<std::mutex> layouts_lock(pipeline_layouts_mutex_);
  {
    auto it = pipeline_layouts_.find(pipeline_layout_key);
    if (it != pipeline_layouts_.end()) {
      return &it->second;
    }
  }

  VkDescriptorSetLayout descriptor_set_layout_textures_vertex =
      GetTextureDescriptorSetLayout(true, texture_count_vertex,
                                    sampler_count_vertex);
  if (descriptor_set_layout_textures_vertex == VK_NULL_HANDLE) {
    XELOGE(
        "Failed to obtain a Vulkan descriptor set layout for {} sampled images "
        "and {} samplers for guest vertex shaders",
        texture_count_vertex, sampler_count_vertex);
    return nullptr;
  }
  VkDescriptorSetLayout descriptor_set_layout_textures_pixel =
      GetTextureDescriptorSetLayout(false, texture_count_pixel,
                                    sampler_count_pixel);
  if (xps360_bindless_ && !xps360_bindless_uber_only_) {  // XPS360 5u bl2
    descriptor_set_layout_textures_pixel = xps360_bindless_layout_;  // XPS360 3g
  }
  if (descriptor_set_layout_textures_pixel == VK_NULL_HANDLE) {
    XELOGE(
        "Failed to obtain a Vulkan descriptor set layout for {} sampled images "
        "and {} samplers for guest pixel shaders",
        texture_count_pixel, sampler_count_pixel);
    return nullptr;
  }

  VkDescriptorSetLayout
      descriptor_set_layouts[SpirvShaderTranslator::kDescriptorSetCount];
  // Immutable layouts.
  descriptor_set_layouts
      [SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram] =
          descriptor_set_layout_shared_memory_and_edram_;
  descriptor_set_layouts[SpirvShaderTranslator::kDescriptorSetConstants] =
      descriptor_set_layout_constants_;
  // Mutable layouts.
  descriptor_set_layouts[SpirvShaderTranslator::kDescriptorSetTexturesVertex] =
      descriptor_set_layout_textures_vertex;
  descriptor_set_layouts[SpirvShaderTranslator::kDescriptorSetTexturesPixel] =
      descriptor_set_layout_textures_pixel;

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  VkPipelineLayoutCreateInfo pipeline_layout_create_info;
  pipeline_layout_create_info.sType =
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipeline_layout_create_info.pNext = nullptr;
  pipeline_layout_create_info.flags = 0;
  pipeline_layout_create_info.setLayoutCount =
      uint32_t(xe::countof(descriptor_set_layouts));
  pipeline_layout_create_info.pSetLayouts = descriptor_set_layouts;
  pipeline_layout_create_info.pushConstantRangeCount = 0;
  pipeline_layout_create_info.pPushConstantRanges = nullptr;
  VkPipelineLayout pipeline_layout;
  if (dfn.vkCreatePipelineLayout(device, &pipeline_layout_create_info, nullptr,
                                 &pipeline_layout) != VK_SUCCESS) {
    XELOGE(
        "Failed to create a Vulkan pipeline layout for guest drawing with {} "
        "pixel shader and {} vertex shader textures",
        texture_count_pixel, texture_count_vertex);
    return nullptr;
  }
  auto emplaced_pair = pipeline_layouts_.emplace(
      std::piecewise_construct, std::forward_as_tuple(pipeline_layout_key),
      std::forward_as_tuple(pipeline_layout,
                            descriptor_set_layout_textures_vertex,
                            descriptor_set_layout_textures_pixel));
  // unordered_map insertion doesn't invalidate element references.
  return &emplaced_pair.first->second;
}

VulkanCommandProcessor::ScratchBufferAcquisition
VulkanCommandProcessor::AcquireScratchGpuBuffer(
    VkDeviceSize size, VkPipelineStageFlags initial_stage_mask,
    VkAccessFlags initial_access_mask) {
  assert_true(submission_open_);
  assert_false(scratch_buffer_used_);
  if (!submission_open_ || scratch_buffer_used_ || !size) {
    return ScratchBufferAcquisition();
  }

  uint64_t submission_current = GetCurrentSubmission();

  if (scratch_buffer_ != VK_NULL_HANDLE && size <= scratch_buffer_size_) {
    // Already used previously - transition.
    PushBufferMemoryBarrier(scratch_buffer_, 0, VK_WHOLE_SIZE,
                            scratch_buffer_last_stage_mask_, initial_stage_mask,
                            scratch_buffer_last_access_mask_,
                            initial_access_mask);
    scratch_buffer_last_stage_mask_ = initial_stage_mask;
    scratch_buffer_last_access_mask_ = initial_access_mask;
    scratch_buffer_last_usage_submission_ = submission_current;
    scratch_buffer_used_ = true;
    return ScratchBufferAcquisition(*this, scratch_buffer_, initial_stage_mask,
                                    initial_access_mask);
  }

  size = xe::align(size, kScratchBufferSizeIncrement);
  xps360_stats::Add(xps360_stats::scratch_regrows, 1);  // XPS360 dt-f T0 scratch
  xps360_stats::Add(xps360_stats::scratch_regrow_bytes, size);

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();

  VkDeviceMemory new_scratch_buffer_memory;
  VkBuffer new_scratch_buffer;
  // VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT for
  // texture loading.
  if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
          vulkan_device, size,
          VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
          ui::vulkan::util::MemoryPurpose::kDeviceLocal, new_scratch_buffer,
          new_scratch_buffer_memory)) {
    XELOGE(
        "VulkanCommandProcessor: Failed to create a {} MB scratch GPU buffer",
        size >> 20);
    return ScratchBufferAcquisition();
  }

  if (GetCompletedSubmission() >= scratch_buffer_last_usage_submission_) {
    const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
    const VkDevice device = vulkan_device->device();
    if (scratch_buffer_ != VK_NULL_HANDLE) {
      dfn.vkDestroyBuffer(device, scratch_buffer_, nullptr);
    }
    if (scratch_buffer_memory_ != VK_NULL_HANDLE) {
      dfn.vkFreeMemory(device, scratch_buffer_memory_, nullptr);
    }
  } else {
    if (scratch_buffer_ != VK_NULL_HANDLE) {
      destroy_buffers_.emplace_back(scratch_buffer_last_usage_submission_,
                                    scratch_buffer_);
    }
    if (scratch_buffer_memory_ != VK_NULL_HANDLE) {
      destroy_memory_.emplace_back(scratch_buffer_last_usage_submission_,
                                   scratch_buffer_memory_);
    }
  }

  scratch_buffer_memory_ = new_scratch_buffer_memory;
  scratch_buffer_ = new_scratch_buffer;
  scratch_buffer_size_ = size;
  // Not used yet, no need for a barrier.
  scratch_buffer_last_stage_mask_ = initial_stage_mask;
  scratch_buffer_last_access_mask_ = initial_access_mask;
  scratch_buffer_last_usage_submission_ = submission_current;
  scratch_buffer_used_ = true;
  return ScratchBufferAcquisition(*this, new_scratch_buffer, initial_stage_mask,
                                  initial_access_mask);
}

void VulkanCommandProcessor::BindExternalGraphicsPipeline(
    VkPipeline pipeline, bool keep_dynamic_depth_bias,
    bool keep_dynamic_blend_constants, bool keep_dynamic_stencil_mask_ref) {
  if (!keep_dynamic_depth_bias) {
    dynamic_depth_bias_update_needed_ = true;
  }
  if (!keep_dynamic_blend_constants) {
    dynamic_blend_constants_update_needed_ = true;
  }
  if (!keep_dynamic_stencil_mask_ref) {
    dynamic_stencil_compare_mask_front_update_needed_ = true;
    dynamic_stencil_compare_mask_back_update_needed_ = true;
    dynamic_stencil_write_mask_front_update_needed_ = true;
    dynamic_stencil_write_mask_back_update_needed_ = true;
    dynamic_stencil_reference_front_update_needed_ = true;
    dynamic_stencil_reference_back_update_needed_ = true;
  }
  if (current_external_graphics_pipeline_ == pipeline) {
    return;
  }
  deferred_command_buffer_.CmdVkBindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS,
                                             pipeline);
  current_external_graphics_pipeline_ = pipeline;
  current_guest_graphics_pipeline_ = VK_NULL_HANDLE;
  current_guest_graphics_pipeline_layout_ = VK_NULL_HANDLE;
}

void VulkanCommandProcessor::BindExternalComputePipeline(VkPipeline pipeline) {
  if (current_external_compute_pipeline_ == pipeline) {
    return;
  }
  deferred_command_buffer_.CmdVkBindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE,
                                             pipeline);
  current_external_compute_pipeline_ = pipeline;
}

void VulkanCommandProcessor::SetViewport(const VkViewport& viewport) {
  if (!dynamic_viewport_update_needed_) {
    dynamic_viewport_update_needed_ |= dynamic_viewport_.x != viewport.x;
    dynamic_viewport_update_needed_ |= dynamic_viewport_.y != viewport.y;
    dynamic_viewport_update_needed_ |=
        dynamic_viewport_.width != viewport.width;
    dynamic_viewport_update_needed_ |=
        dynamic_viewport_.height != viewport.height;
    dynamic_viewport_update_needed_ |=
        dynamic_viewport_.minDepth != viewport.minDepth;
    dynamic_viewport_update_needed_ |=
        dynamic_viewport_.maxDepth != viewport.maxDepth;
  }
  if (dynamic_viewport_update_needed_) {
    dynamic_viewport_ = viewport;
    deferred_command_buffer_.CmdVkSetViewport(0, 1, &dynamic_viewport_);
    dynamic_viewport_update_needed_ = false;
  }
}

void VulkanCommandProcessor::SetScissor(const VkRect2D& scissor) {
  if (!dynamic_scissor_update_needed_) {
    dynamic_scissor_update_needed_ |=
        dynamic_scissor_.offset.x != scissor.offset.x;
    dynamic_scissor_update_needed_ |=
        dynamic_scissor_.offset.y != scissor.offset.y;
    dynamic_scissor_update_needed_ |=
        dynamic_scissor_.extent.width != scissor.extent.width;
    dynamic_scissor_update_needed_ |=
        dynamic_scissor_.extent.height != scissor.extent.height;
  }
  if (dynamic_scissor_update_needed_) {
    dynamic_scissor_ = scissor;
    deferred_command_buffer_.CmdVkSetScissor(0, 1, &dynamic_scissor_);
    dynamic_scissor_update_needed_ = false;
  }
}

Shader* VulkanCommandProcessor::LoadShader(xenos::ShaderType shader_type,
                                           const uint32_t* host_address,
                                           uint32_t dword_count) {
#if XE_PLATFORM_PS5
  // XPS360 5a: shader loads into the manifest (ucode hash = the key of Edge's
  // shader storage, guest address, dwords, type).
  // XPS360 fsx imload memo: the same address, size, type and bytes as a load
  // remembered here = the Shader* the ucode hash lookup returns (its first
  // load already went into the manifest).
  if (xps360_ds3::f.a3) {  // XPS360 ds3 A3 load: page / content memo
    return Xps360Ds3LoadShader(shader_type, host_address, dword_count);
  }
  if (cvars::ps5_fsx_imload_memo) {
    if (void* xps360_fsx_hit = xps360_fsx::ImFind(uint32_t(shader_type),
                                                  host_address, dword_count)) {
      return static_cast<Shader*>(xps360_fsx_hit);
    }
  }
  Shader* shader =
      pipeline_cache_->LoadShader(shader_type, host_address, dword_count);
  if (cvars::ps5_fsx_imload_memo && shader) {
    xps360_fsx::ImStore(uint32_t(shader_type), host_address, dword_count,
                        shader);
  }
  if (shader && xe::xps360_manifest::On()) {
    xe::xps360_manifest::RecordShader(
        shader->ucode_data_hash(), memory_->HostToGuestVirtual(host_address),
        dword_count, shader_type == xenos::ShaderType::kVertex ? 0 : 1);
  }
  return shader;
#else
  return pipeline_cache_->LoadShader(shader_type, host_address, dword_count);
#endif
}

#if XE_PLATFORM_PS5
// XPS360 3n: mid-frame submission. Before a draw: after N draws in this
// submission, end it at the first draw whose render-target registers differ
// from the previous draw's (a render pass change). Nothing of this draw is
// recorded yet, so it is the same as a resolve's split between two draws.
void VulkanCommandProcessor::Xps360MidFrameBeforeDraw() {
  const uint32_t n = Xps360MfDraws();  // XPS360 8o before
  if (!n) {
    return;
  }
  const uint32_t* v = register_file_->values;
  uint64_t key = 0xCBF29CE484222325ull;
  for (uint32_t r : {uint32_t(XE_GPU_REG_RB_SURFACE_INFO),
                     uint32_t(XE_GPU_REG_RB_COLOR_INFO),
                     uint32_t(XE_GPU_REG_RB_DEPTH_INFO),
                     uint32_t(XE_GPU_REG_RB_COLOR1_INFO),
                     uint32_t(XE_GPU_REG_RB_COLOR2_INFO),
                     uint32_t(XE_GPU_REG_RB_COLOR3_INFO),
                     uint32_t(XE_GPU_REG_RB_MODECONTROL)}) {
    key = (key ^ v[r]) * 0x100000001B3ull;
  }
  const bool changed = key != xps360_mf_rt_key_;
  xps360_mf_rt_key_ = key;
  if (changed && xps360_mf_draws_ >= n && submission_open_ && frame_open_ &&
      !scratch_buffer_used_ &&
      xps360_mf_submission_ == GetCurrentSubmission()) {
    ++xps360_mf_at_change_;
    xps360_mf_draws_ = 0;
    xps360_end_reason_ =  // XPS360 4h (reason: mid-frame)
        ui::vulkan::VulkanDevice::Queue::kXps360SrcMidFrame;
    EndSubmission(false);
  }
}

// After a recorded draw: count it; a pass that runs on past N * 1.5 draws is
// split here (mid-pass), so one huge pass still reaches the GPU early.
void VulkanCommandProcessor::Xps360MidFrameAfterDraw() {
  ++xps360_8o_frame_draws_;  // XPS360 8o after
  if (cvars::ps5_gpt_submit_us) {
    // XPS360 gpt split: a submission recorded for ps5_gpt_submit_us (with
    // ps5_gpt_submit_min_draws draws) goes to the GPU now, at the same point
    // and under the same checks as the 3n mid-pass split below.
    static uint64_t gpt_submission = 0, gpt_t0 = 0;
    static uint32_t gpt_draws = 0;
    static const uint64_t gpt_ticks_per_us =
        std::max<uint64_t>(xe::Clock::host_tick_frequency_platform() / 1000000, 1);
    const uint64_t gpt_current = GetCurrentSubmission();
    if (gpt_current != gpt_submission) {
      gpt_submission = gpt_current;
      gpt_t0 = xps360_stats::Ticks();
      gpt_draws = 0;
    }
    ++gpt_draws;
    // XPS360 pd: the clock every 8th draw only.
    if (!(gpt_draws & 7) && gpt_draws >= cvars::ps5_gpt_submit_min_draws &&
        xps360_stats::Ticks() - gpt_t0 >=
            gpt_ticks_per_us * cvars::ps5_gpt_submit_us &&
        submission_open_ && frame_open_ && !scratch_buffer_used_) {
      xps360_end_reason_ =  // XPS360 4h (reason: mid-frame)
          ui::vulkan::VulkanDevice::Queue::kXps360SrcMidFrame;
      EndSubmission(false);
      ++xps360_gpt::g_w.splits;
      return;
    }
  }
  const uint32_t n = Xps360MfDraws();
  if (!n) {
    return;
  }
  const uint64_t submission = GetCurrentSubmission();
  if (submission != xps360_mf_submission_) {
    xps360_mf_submission_ = submission;
    xps360_mf_draws_ = 0;
  }
  ++xps360_mf_draws_;
  if (xps360_mf_draws_ >= n + n / 2 && submission_open_ && frame_open_ &&
      !scratch_buffer_used_) {
    ++xps360_mf_forced_;
    xps360_mf_draws_ = 0;
    xps360_end_reason_ =  // XPS360 4h (reason: mid-pass)
        ui::vulkan::VulkanDevice::Queue::kXps360SrcMidFrame;
    EndSubmission(false);
  }
}
#endif  // XPS360 3n

bool VulkanCommandProcessor::IssueDraw(xenos::PrimitiveType prim_type,
                                       uint32_t index_count,
                                       IndexBufferInfo* index_buffer_info,
                                       bool major_mode_explicit) {
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES
#if XE_PLATFORM_PS5
  xps360_stats::Add(xps360_stats::draws, 1);
  xps360_zc_work_submission_ = GetCurrentSubmission();  // XPS360 7u work
  struct Xps360DsLeave {  // XPS360 DS timing
    VulkanCommandProcessor* p;
    uint64_t t0;
    ~Xps360DsLeave() { p->Xps360DsExit(t0); }
  } xps360_ds_leave{this, Xps360DsEnter()};
  // XPS360 gpt draw: the draw's sections switch the category (laps below);
  // leaving IssueDraw puts the caller's back.
  xps360_gpt::Scope xps360_gpt_draw(xps360_gpt::kSetup);
  xps360_gpt::CountDraw();
  // XPS360 fsx draw: IssueDraw's own time apart in the PM4 profile; draws in
  // this submission for the fence kick.
  xps360_fsx::OpMeter xps360_fsx_draw_op(129);
  if (xps360_fsx_sub_ != GetCurrentSubmission()) {
    xps360_fsx_sub_ = GetCurrentSubmission();
    xps360_fsx_sub_draws_ = 0;
  }
  ++xps360_fsx_sub_draws_;
  {
    // XPS360 2y: no state change since the previous draw?
    const void* vs = active_vertex_shader();
    const void* ps = active_pixel_shader();
    xps360_draw_clean_ =
        !xps360_state_written_ && vs == xps360_last_vs_ && ps == xps360_last_ps_;
    if (xps360_draw_clean_) {
      xps360_stats::Add(xps360_stats::clean_draws, 1);
    }
    if (!cvars::ps5_clean_after_sysconst) {  // XPS360 6r clean top
      xps360_state_written_ = false;
      xps360_last_vs_ = vs;
      xps360_last_ps_ = ps;
    }
  }
  Xps360DpDrawBegin();  // XPS360 dp draw
#endif
  XPS360_LAP_START();  // XPS360 2n
  const Xps360Ss3DrawScope xps360_ss3_draw_scope;  // XPS360 ss3 c-scope

  const RegisterFile& regs = *register_file_;
  // XPS360 dp front: the analysis below (VIZ, rasterization, pixel shader,
  // interpolators, depth / colour masks, polygon offset) while no register it
  // reads changed; null = IssueDraw's own code.
  const Xps360DpFront* const xps360_dp_f = Xps360DpFrontGet();

  // VIZ survey geometry associated with a specific 0:63 ID.
  // draw_util keeps it normalized, so it only counts coverage here.
  const bool viz_survey = xps360_dp_f ? xps360_dp_f->viz_survey
                                      : draw_util::IsVIZSurveyDraw(regs);

  xenos::EdramMode edram_mode = regs.Get<reg::RB_MODECONTROL>().edram_mode;
  if (edram_mode == xenos::EdramMode::kCopy) {
    // Special copy handling.
    if (viz_survey) {
      OnVIZSurveyDraw(false);
      return true;
    }
    return IssueCopy();
  }

  if (regs.Get<reg::RB_SURFACE_INFO>().surface_pitch == 0) {
    // Doesn't actually draw. Matches the Direct3D 12 backend.
    // TODO(Triang3l): Do something so memexport still works in this case maybe?
    // Unlikely that zero would even really be legal though.
    return true;
  }
#if XE_PLATFORM_PS5
  Xps360MidFrameBeforeDraw();  // XPS360 3n: may end the submission here
#endif

  const ui::vulkan::VulkanDevice::Properties& device_properties =
      GetVulkanDevice()->properties();

  memexport_ranges_.clear();

  // Vertex shader analysis.
  auto vertex_shader = static_cast<VulkanShader*>(active_vertex_shader());
  if (!vertex_shader) {
    // Always need a vertex shader.
    return false;
  }
  XPS360_LAP("IssueDraw 01 setup + VIZ");  // XPS360 2n
  xps360_gpt::Lap(xps360_gpt::kShader);  // XPS360 gpt lap 01
  pipeline_cache_->AnalyzeShaderUcode(*vertex_shader);
  // TODO(Triang3l): If the shader uses memory export, but
  // vertexPipelineStoresAndAtomics is not supported, convert the vertex shader
  // to a compute shader and dispatch it after the draw if the draw doesn't use
  // tessellation.
  const bool memexport_used_vertex =
      vertex_shader->memexport_eM_written() != 0 &&
      device_properties.vertexPipelineStoresAndAtomics;
  if (memexport_used_vertex) {
    draw_util::AddMemExportRanges(regs, *vertex_shader, memexport_ranges_);
  }

  // Pixel shader analysis.
  bool primitive_polygonal = xps360_dp_f  // XPS360 dp analysis
                                 ? xps360_dp_f->primitive_polygonal
                                 : draw_util::IsPrimitivePolygonal(regs);
  bool is_rasterization_done =
      xps360_dp_f ? xps360_dp_f->is_rasterization_done
                  : draw_util::IsRasterizationPotentiallyDone(
                        regs, primitive_polygonal);
  VulkanShader* pixel_shader = nullptr;
  if (xps360_dp_f) {  // XPS360 dp pixel shader (analysed when planned)
    pixel_shader = xps360_dp_f->pixel_shader;
    if (!is_rasterization_done && !memexport_used_vertex) {
      return true;  // This draw has no effect (as below).
    }
  } else if (is_rasterization_done) {
    // See xenos::EdramMode for explanation why the pixel shader is only used
    // when it's kColorDepth here.
    if (edram_mode == xenos::EdramMode::kColorDepth) {
      pixel_shader = static_cast<VulkanShader*>(active_pixel_shader());
      if (pixel_shader) {
        pipeline_cache_->AnalyzeShaderUcode(*pixel_shader);
        if (!draw_util::IsPixelShaderNeededWithRasterization(*pixel_shader,
                                                             regs)) {
          pixel_shader = nullptr;
        }
      }
    }
  } else {
    // Disabling pixel shader for this case is also required by the pipeline
    // cache.
    if (!memexport_used_vertex) {
      // This draw has no effect.
      return true;
    }
  }
  const bool memexport_used_pixel = pixel_shader &&
                                    pixel_shader->memexport_eM_written() != 0 &&
                                    device_properties.fragmentStoresAndAtomics;
  const bool memexport_used = memexport_used_vertex || memexport_used_pixel;
  if (memexport_used_pixel) {
    draw_util::AddMemExportRanges(regs, *pixel_shader, memexport_ranges_);
  }
  // Exports land in guest RAM through the host buffer.
  if (cvars::memexport_enable &&
      shared_memory_host_and_edram_descriptor_set_ != VK_NULL_HANDLE) {
    for (const draw_util::MemExportRange& memexport_range : memexport_ranges_) {
      ProvideResolveOutputForGpuWrite(memexport_range.base_address_dwords << 2,
                                      memexport_range.size_bytes);
    }
  }

  // A draw contributing to its VIZ ID without the kill bit counts
  // at hi-Z before the pixel shader can reject anything.
  if (!viz_survey && pixel_shader &&
      (pixel_shader->kills_pixels() ||
       (pixel_shader->writes_color_target(0) &&
        draw_util::DoesCoverageDependOnAlpha(
            regs.Get<reg::RB_COLORCONTROL>())))) {
    OnVIZSurveyDraw(false);
  }

  uint32_t ps_param_gen_pos =  // XPS360 dp interpolators
      xps360_dp_f ? xps360_dp_f->ps_param_gen_pos : UINT32_MAX;
  uint32_t interpolator_mask =
      xps360_dp_f ? xps360_dp_f->interpolator_mask :
      pixel_shader ? (vertex_shader->writes_interpolators() &
                      pixel_shader->GetInterpolatorInputMask(
                          regs.Get<reg::SQ_PROGRAM_CNTL>(),
                          regs.Get<reg::SQ_CONTEXT_MISC>(), ps_param_gen_pos))
                   : 0;

  PrimitiveProcessor::ProcessingResult primitive_processing_result;
  SpirvShaderTranslator::Modification vertex_shader_modification;
  SpirvShaderTranslator::Modification pixel_shader_modification;
  VulkanShader::VulkanTranslation* vertex_shader_translation;
  VulkanShader::VulkanTranslation* pixel_shader_translation;
  AsyncPipelineDraw async_draw;
  uint32_t normalized_color_mask;
  reg::RB_DEPTHCONTROL normalized_depth_control;
  draw_util::HostDepthPolygonOffset host_depth_polygon_offset;
  bool apply_host_depth_polygon_offset = false;
  bool zpd_hybrid = false;
  // A skipped occlusion query draw counts nothing and gets what it tests
  // culled. A placeholder mostly overcounts as it skips the guest shader's
  // pixel kills. Surveys never count for a report.
  bool skip_allowed = true;
  // Per shader (vertex, pixel), whether its samplers were gathered.
  bool samplers_gathered[2] = {};
  // XPS360 5u draw vars: the draw could be drawn by the uber shaders if its
  // pipeline isn't ready (then created asynchronously, no stand-in), and is.
  bool xps360_uber_candidate = false;
  bool xps360_uber_draw = false;

  // Two iterations because a submission (even the current one - in which case
  // it needs to be ended, and a new one must be started) may need to be awaited
  // in case of a sampler count overflow, and if that happens, all subsystem
  // updates done previously must be performed again because the updates done
  // before the awaiting may be referencing objects destroyed by
  // CompletedSubmissionUpdated.
  for (uint32_t i = 0; i < 2; ++i) {
    if (!BeginSubmission(true)) {
      return false;
    }

  XPS360_LAP("IssueDraw 02 shader analysis + memexport");  // XPS360 2n
  xps360_gpt::Lap(xps360_gpt::kPrim);  // XPS360 gpt lap 02
    // Process primitives.
    // XPS360 dt-f points set: a memory-export VS keeps the point GS.
    primitive_processor_->Xps360SetPointsKeepGs(memexport_used_vertex);
    // XPS360 dt-g rects set: and the rectangle GS (ps5_rects_in_vs).
    primitive_processor_->Xps360SetRectsKeepGs(memexport_used_vertex);
    // XPS360 dt-k lines set: resolution-scaled wide lines (Edge's line GS)
    // expanded in the VS; memory-export VS and user clip planes keep the GS.
    {
      const auto xps360_clip = regs.Get<reg::PA_CL_CLIP_CNTL>();
      primitive_processor_->Xps360SetLinesVs(
          cvars::ps5_lines_in_vs && !memexport_used_vertex &&
          GetVulkanDevice()->properties().geometryShader &&
          (render_target_cache_->GetDrawScaleX() > 1 ||
           render_target_cache_->GetDrawScaleY() > 1) &&
          (xps360_clip.clip_disable || !xps360_clip.ucp_ena));
    }
    if (!primitive_processor_->Process(primitive_processing_result)) {
      return false;
    }
    if (!primitive_processing_result.host_draw_vertex_count) {
      // Nothing to draw.
      return true;
    }
    // TODO(Triang3l): Geometry-type-specific vertex shader, vertex shader as
    // compute.
    // Skip unsupported host vertex shader types (but allow tessellation types
    // through - they will be handled in pipeline creation or rejected there if
    // not fully supported yet). Both AsTriangleStrip fallbacks are needed on
    // hosts without geometry shader support (MoltenVK / MoltenVK-like); the
    // SPIR-V translator and pipeline cache both handle them end-to-end.
    if (primitive_processing_result.host_vertex_shader_type !=
            Shader::HostVertexShaderType::kVertex &&
        primitive_processing_result.host_vertex_shader_type !=
            Shader::HostVertexShaderType::kPointListAsTriangleStrip &&
        primitive_processing_result.host_vertex_shader_type !=
            Shader::HostVertexShaderType::kRectangleListAsTriangleStrip &&
        !xps360_dtk::IsLineVs(  // XPS360 dt-k type
            primitive_processing_result.host_vertex_shader_type) &&
        !Shader::IsHostVertexShaderTypeDomain(
            primitive_processing_result.host_vertex_shader_type)) {
      return false;
    }

    if (xps360_dp_f) {  // XPS360 dp masks
      normalized_depth_control.value = xps360_dp_f->depth_control;
      normalized_color_mask = xps360_dp_f->color_mask;
    } else {
    normalized_depth_control = draw_util::GetNormalizedDepthControl(regs);

    // Compute which color render targets are used.
    normalized_color_mask =
        pixel_shader ? draw_util::GetNormalizedColorMask(
                           regs, pixel_shader->writes_color_targets())
                     : 0;
    }
#if XE_PLATFORM_PS5
    // XPS360 2v: nothing this draw does can be seen.
    if (cvars::ps5_skip_noop_draws && !normalized_color_mask &&
        !memexport_used && !viz_survey &&
        !active_segment_.report_measuring() &&
        !(normalized_depth_control.z_enable &&
          normalized_depth_control.z_write_enable) &&
        !normalized_depth_control.stencil_enable) {
      xps360_stats::Add(xps360_stats::noop_draws, 1);
      return true;
    }
#endif
    if (xps360_dp_f) {  // XPS360 dp offset
      apply_host_depth_polygon_offset = xps360_dp_f->apply_offset;
      host_depth_polygon_offset = xps360_dp_f->offset;
    } else
    apply_host_depth_polygon_offset =
        pixel_shader && !pixel_shader->writes_depth() &&
        render_target_cache_->GetPath() ==
            RenderTargetCache::Path::kHostRenderTargets &&
        draw_util::GetHostDepthPolygonOffsetIfNeeded(
            regs, primitive_polygonal, normalized_depth_control,
            normalized_color_mask, host_depth_polygon_offset);

    // Shader modifications.
#if XE_PLATFORM_PS5
    // XPS360 DS mods: the same registers and inputs as the last pair.
    const Xps360DsModKey xps360_ds_mod_key = Xps360DsModKeyOf(
        vertex_shader, pixel_shader, primitive_processing_result,
        interpolator_mask, ps_param_gen_pos, normalized_depth_control,
        normalized_color_mask, apply_host_depth_polygon_offset);
    // XPS360 rp3 cross: an older frame's record only inside a proven IB.
    xps360_rp2::g.allow_cross = ::xe::gpu::xps360_rp3::g.cross_ok;
    // XPS360 rp2 find: the first band's record of this IB position.
    xps360_rp2_hit_ = xps360_rp2::g.on &&
                      Xps360Rp2Find(i, xps360_ds_mod_key, vertex_shader,
                                    pixel_shader, primitive_processing_result,
                                    memexport_used, viz_survey);
    if (!(xps360_rp2_hit_ && Xps360Rp2Mods(vertex_shader_modification,
                                           pixel_shader_modification)) &&
        !Xps360DsModsFind(xps360_ds_mod_key, vertex_shader_modification,
                          pixel_shader_modification)) {
#endif
    vertex_shader_modification =
        pipeline_cache_->GetCurrentVertexShaderModification(
            *vertex_shader, primitive_processing_result.host_vertex_shader_type,
            interpolator_mask, ps_param_gen_pos != UINT32_MAX);
    pixel_shader_modification =
        pixel_shader ? pipeline_cache_->GetCurrentPixelShaderModification(
                           *pixel_shader, interpolator_mask, ps_param_gen_pos,
                           normalized_depth_control, normalized_color_mask,
                           apply_host_depth_polygon_offset)
                     : SpirvShaderTranslator::Modification(0);
#if XE_PLATFORM_PS5
      Xps360DsModsStore(xps360_ds_mod_key, vertex_shader_modification,
                        pixel_shader_modification);
    }
#endif
    skip_allowed = !active_segment_.report_measuring() || viz_survey;
    // Hybrid occlusion query draw, counting coverage into the Total counter.
    // Only depth or stencil tested draws w/o depth writes, so scene geometry
    // keeps early depth rejection, and nothing can fail without a test anyway.
    // Surveys never count for a report.
    zpd_hybrid = zpd_hybrid_supported_ && active_segment_.report_measuring() &&
                 !viz_survey && !normalized_depth_control.z_write_enable &&
                 (normalized_depth_control.z_enable ||
                  normalized_depth_control.stencil_enable);
    if (zpd_hybrid && pixel_shader) {
      pixel_shader_modification.pixel.set_zpd_total(true);
      // The counter buffer write disables early depth/stencil anyway.
      if (pixel_shader_modification.pixel.depth_stencil_mode ==
          SpirvShaderTranslator::Modification::DepthStencilMode::kEarlyHint) {
        pixel_shader_modification.pixel.depth_stencil_mode =
            SpirvShaderTranslator::Modification::DepthStencilMode::kNoModifiers;
      }
    }

    // Translate the shaders now to obtain the sampler bindings.
  XPS360_LAP("IssueDraw 03 primitive processing");  // XPS360 2n
  xps360_gpt::Lap(xps360_gpt::kShader);  // XPS360 gpt lap 03
#if XE_PLATFORM_PS5
    vertex_shader_translation =  // XPS360 DS translations
        Xps360DsTranslation(vertex_shader, vertex_shader_modification.value);
    pixel_shader_translation =
        pixel_shader ? Xps360DsTranslation(pixel_shader,
                                           pixel_shader_modification.value)
                     : nullptr;
#else
    vertex_shader_translation = static_cast<VulkanShader::VulkanTranslation*>(
        vertex_shader->GetOrCreateTranslation(
            vertex_shader_modification.value));
    pixel_shader_translation =
        pixel_shader ? static_cast<VulkanShader::VulkanTranslation*>(
                           pixel_shader->GetOrCreateTranslation(
                               pixel_shader_modification.value))
                     : nullptr;
#endif
    // The interpreter additionally needs a single shared memory binding and
    // full 32-bit indices.
    async_draw.async_available = pipeline_cache_->IsAsyncCreationAvailable();
    async_draw.skip_allowed = skip_allowed;
    async_draw.has_pixel_shader = pixel_shader != nullptr;
    async_draw.placeholder_supported = true;
    async_draw.interpreter_eligible =
        pipeline_cache_->IsUcodeInterpreterAvailable() &&
        device_properties.fullDrawIndexUint32 &&
        SpirvShaderTranslator::GetSharedMemoryStorageBufferCountLog2(
            device_properties.maxStorageBufferRange) == 0 &&
        CanInterpretVertexShader(
            *vertex_shader, active_vertex_shader_ucode_address_,
            primitive_processing_result.host_vertex_shader_type,
            primitive_processing_result.host_primitive_type,
            vertex_shader_modification.vertex.z_clip_distances ||
                vertex_shader_modification.vertex.guard_band_clip_distances ||
                vertex_shader_modification.vertex.discard_band_cull_distances);
#if XE_PLATFORM_PS5
    // XPS360 5n draw: no stand-ins (their pipelines compile on this thread and
    // what they draw is wrong); the draw is skipped and its frame held. An
    // occlusion-query draw can't be skipped (it would cull what it tests): it
    // keeps Edge's stand-in (fast compiled, overcounts = visible), frame held.
    if (Xps360SkipPending() && skip_allowed) {
      async_draw.placeholder_supported = false;
      async_draw.interpreter_eligible = false;
    }
    // XPS360 6j occlusion async: skipped until ready, counted as visible.
    if (Xps360SkipPending() && !skip_allowed && cvars::ps5_occlusion_skip) {
      async_draw.placeholder_supported = false;
      async_draw.interpreter_eligible = false;
      async_draw.has_pixel_shader = true;
    }
    // XPS360 5u plan: an uber-drawable draw needs no stand-in.
    xps360_uber_candidate =
        xps360_uber_ &&
        // XPS360 dt-g uber rects: the uber VS has no rectangle expansion.
        primitive_processing_result.host_vertex_shader_type !=
            Shader::HostVertexShaderType::kRectangleListAsTriangleStrip &&
        // XPS360 dt-k uber lines: nor the line expansion.
        !xps360_dtk::IsLineVs(
            primitive_processing_result.host_vertex_shader_type) &&
        Xps360UberCandidate(vertex_shader, pixel_shader,
                                            vertex_shader_modification,
                                            pixel_shader_modification,
                                            primitive_processing_result);
    if (xps360_uber_candidate &&  // XPS360 6h occlusion stand-in
        (skip_allowed || !cvars::ps5_occlusion_stand_in)) {
      async_draw.placeholder_supported = false;
      async_draw.interpreter_eligible = false;
      // XPS360 5u nops: a PS-less draw too is created asynchronously.
      async_draw.has_pixel_shader = true;
    }
#endif
    // The shaders the draw's thread readies are translated now for their
    // sampler bindings. Whether the draw can use a stand-in is known only once
    // the render targets are updated, so this assumes it can unless the
    // storage warm-up runs. ConfigurePipeline translates what a pipeline it
    // creates now needs, and the draw is redone if that leaves samplers out.
    async_draw.stand_in_allowed = !pipeline_cache_->IsStorageWarmUpRunning();
    async_draw.vertex_shader_translated =
        vertex_shader_translation->is_translated();
    AsyncPipelinePlan translation_plan = PlanAsyncPipeline(async_draw);
#if XE_PLATFORM_PS5
    // XPS360 7s translate: a draw that may be late-bound needs its bindings
    // now (the creation thread only builds the pipeline).
    if (cvars::ps5_late_bind && !xps360_uber_ && Xps360SkipPending() &&
        translation_plan.async) {
      translation_plan.vertex_shader_on_draw_thread = true;
      translation_plan.pixel_shader_on_draw_thread = pixel_shader != nullptr;
      // XPS360 ss3 c-bindings: a shader whose bindings a stage thread's
      // translation already gave is not translated here - its pipeline's
      // creation thread does that (ps5_ss_bindings).
      if (pipeline_cache_->Xps360SsBindings()) {
        const bool xps360_vs_have =
            vertex_shader_translation->is_translated() ||
            pipeline_cache_->Xps360SsBindingsFor(vertex_shader);
        const bool xps360_ps_have =
            !pixel_shader || pixel_shader_translation->is_translated() ||
            pipeline_cache_->Xps360SsBindingsFor(pixel_shader);
        if (xps360_ss3.on) {
          xps360_ss3.handed +=
              (xps360_vs_have && !vertex_shader_translation->is_translated()
                   ? 1
                   : 0) +
              (pixel_shader && xps360_ps_have &&
                       !pixel_shader_translation->is_translated()
                   ? 1
                   : 0);
        }
        translation_plan.pixel_shader_on_draw_thread = !xps360_ps_have;
        translation_plan.vertex_shader_on_draw_thread =
            !xps360_vs_have || !xps360_ps_have;
      }
      // XPS360 dt-h c-lazy: a shader nobody has translated yet gets its
      // bindings from the analysed ucode (ps5_lazy_spirv) and is not
      // translated here - its pipeline's creation thread does that.
      if (pipeline_cache_->Xps360DthLazy()) {
        const bool xps360_dth_vs =
            vertex_shader_translation->is_translated() ||
            pipeline_cache_->Xps360DthBindingsFor(vertex_shader);
        const bool xps360_dth_ps =
            !pixel_shader || pixel_shader_translation->is_translated() ||
            pipeline_cache_->Xps360DthBindingsFor(pixel_shader);
        translation_plan.pixel_shader_on_draw_thread =
            translation_plan.pixel_shader_on_draw_thread && !xps360_dth_ps;
        translation_plan.vertex_shader_on_draw_thread =
            translation_plan.vertex_shader_on_draw_thread &&
            (!xps360_dth_vs || translation_plan.pixel_shader_on_draw_thread);
      }
    }
    // XPS360 ss3 c-translate-meter.
    const uint64_t xps360_ss3_t0 = xps360_ss3.on ? Xps360Ss3Ns() : 0;
    if (xps360_ss3_t0 && translation_plan.vertex_shader_on_draw_thread) {
      xps360_ss3.translated +=
          (vertex_shader_translation->is_translated() ? 0 : 1) +
          (translation_plan.pixel_shader_on_draw_thread &&
                   pixel_shader_translation &&
                   !pixel_shader_translation->is_translated()
               ? 1
               : 0);
    }
#endif
    if (translation_plan.vertex_shader_on_draw_thread &&
        !pipeline_cache_->EnsureShadersTranslated(
            vertex_shader_translation,
            translation_plan.pixel_shader_on_draw_thread
                ? pixel_shader_translation
                : nullptr)) {
      return false;
    }
#if XE_PLATFORM_PS5
    if (xps360_ss3_t0) {  // XPS360 ss3 c-translate-meter end
      xps360_ss3.translate_ns += Xps360Ss3Ns() - xps360_ss3_t0;
    }
#endif

    xps360_gpt::Lap(xps360_gpt::kSamplers);  // XPS360 gpt lap 04b
    // Obtain the samplers. Note that the bindings don't depend on the shader
    // modification, so if on the second iteration of this loop it becomes
    // different for some reason (like a race condition with the guest in index
    // buffer processing in the primitive processor resulting in different host
    // vertex shader types), the bindings will stay the same.
    // TODO(Triang3l): Sampler caching and reuse for adjacent draws within one
    // submission.
    uint32_t samplers_overflowed_count = 0;
    for (uint32_t j = 0; j < 2; ++j) {
      std::vector<std::pair<VulkanTextureCache::SamplerParameters, VkSampler>>&
          shader_samplers =
              j ? current_samplers_pixel_ : current_samplers_vertex_;
#if XE_PLATFORM_PS5
      // XPS360 DS samplers: same shader, fetch constants and submission as
      // the last gather - the list and its samplers are still current.
      if (!i && xps360_rp2_hit_ &&  // XPS360 rp2 samplers: the record's list
          Xps360Rp2Samplers(j, j ? pixel_shader : vertex_shader)) {
        samplers_gathered[j] = true;
        continue;
      }
      if (!i && Xps360DsSamplersSame(j, j ? pixel_shader : vertex_shader)) {
        samplers_gathered[j] = true;
        continue;
      }
#endif
      if (!i) {
        shader_samplers.clear();
      }
      const VulkanShader* shader = j ? pixel_shader : vertex_shader;
      if (!shader) {
        continue;
      }
      // Don't read a shader's sampler bindings while a creation thread is still
      // populating them (an async draw leaves some shaders to it). If the bound
      // pipeline ends up running this shader the draw is redone below.
      if (!shader->bindings_ready()) {
        if (!i) {
          shader_samplers.clear();
        }
        continue;
      }
      const std::vector<VulkanShader::SamplerBinding>& shader_sampler_bindings =
          shader->GetSamplerBindingsAfterTranslation();
      if (!i) {
        samplers_gathered[j] = true;
        shader_samplers.reserve(shader_sampler_bindings.size());
        for (const VulkanShader::SamplerBinding& shader_sampler_binding :
             shader_sampler_bindings) {
#if XE_PLATFORM_PS5
          if (cvars::ps5_sampler_memo) {  // XPS360 6n sampler memo (gather)
            VulkanTextureCache::SamplerParameters xps360_parameters;
            const VkSampler xps360_sampler = Xps360SamplerFromMemo(
                shader_sampler_binding, xps360_parameters);
            shader_samplers.emplace_back(xps360_parameters, xps360_sampler);
            continue;
          }
#endif
          shader_samplers.emplace_back(
              texture_cache_->GetSamplerParameters(shader_sampler_binding),
              VK_NULL_HANDLE);
        }
      }
      for (std::pair<VulkanTextureCache::SamplerParameters, VkSampler>&
               shader_sampler_pair : shader_samplers) {
#if XE_PLATFORM_PS5
        // XPS360 6n sampler memo: already used in this submission.
        if (!i && shader_sampler_pair.second != VK_NULL_HANDLE) {
          continue;
        }
#endif
        // UseSampler calls are needed even on the second iteration in case the
        // submission was broken (and thus the last usage submission indices for
        // the used samplers need to be updated) due to an overflow within one
        // submission. Though sampler overflow is a very rare situation overall.
        bool sampler_overflowed;
        VkSampler shader_sampler = texture_cache_->UseSampler(
            shader_sampler_pair.first, sampler_overflowed);
        shader_sampler_pair.second = shader_sampler;
        if (shader_sampler == VK_NULL_HANDLE) {
          if (!sampler_overflowed || i) {
            // If !sampler_overflowed, just failed to create a sampler for some
            // reason.
            // If i == 1, an overflow has happened twice, can't recover from it
            // anymore (would enter an infinite loop otherwise if the number of
            // attempts was not limited to 2). Possibly too many unique samplers
            // in one draw, or failed to await submission completion.
            return false;
          }
          ++samplers_overflowed_count;
        }
      }
    }
    if (!samplers_overflowed_count) {
#if XE_PLATFORM_PS5
      Xps360DsSamplersStore(vertex_shader, pixel_shader,  // XPS360 DS samplers store
                            samplers_gathered);
#endif
      break;
    }
#if XE_PLATFORM_PS5
    Xps360DsSamplersReset();
#endif
    assert_zero(i);
    // Free space for as many samplers as how many haven't been allocated
    // successfully - obtain the submission index that needs to be awaited to
    // reuse `samplers_overflowed_count` slots. This must be done after all the
    // UseSampler calls, not inside the loop calling UseSampler, because earlier
    // UseSampler calls may "mark for deletion" some samplers that later
    // UseSampler calls in the loop may actually demand.
    uint64_t sampler_overflow_await_submission =
        texture_cache_->GetSubmissionToAwaitOnSamplerOverflow(
            samplers_overflowed_count);
    assert_true(sampler_overflow_await_submission <= GetCurrentSubmission());
    CheckSubmissionCompletionAndDeviceLoss(sampler_overflow_await_submission);
  }

  // Put the window offset into the EDRAM bases when possible.
  int32_t window_offset_tiles = render_target_cache_->GetWindowOffsetTiles(
      regs, normalized_depth_control, normalized_color_mask, frame_current_);

  XPS360_LAP("IssueDraw 04 translations + samplers");  // XPS360 2n
  xps360_gpt::Lap(xps360_gpt::kRt);  // XPS360 gpt lap 04
  // Set up the render targets - this may perform dispatches and draws.
#if XE_PLATFORM_PS5
  // XPS360 2z: same inputs as the previous draw's Update, nothing in between.
  bool xps360_rt_same =  // XPS360 dp R: not const (the gate below)
      cvars::ps5_skip_same_rt_update &&
      Xps360DsRtClean() /* XPS360 DS 2z gen */ && xps360_rt_valid_ &&
      xps360_rt_resolves_ == xps360_resolve_counter_ &&
      xps360_rt_frame_ == frame_current_ &&
      xps360_rt_submission_ == GetCurrentSubmission() &&
      xps360_rt_raster_ == is_rasterization_done &&
      xps360_rt_depth_ == normalized_depth_control.value &&
      xps360_rt_color_ == normalized_color_mask &&
      xps360_rt_window_ == window_offset_tiles &&
      xps360_rt_vs_ == vertex_shader &&
      // XPS360 6w extent: a vertex-estimated extent may differ (2z doesn't
      // see vertices or float constants) - Update claims this draw's rows.
      !(cvars::ps5_rt_skip_extent_check &&
        cvars::execute_unclipped_draw_vs_on_cpu &&
        regs.Get<reg::PA_CL_CLIP_CNTL>().clip_disable);
  xps360_rt_same = Xps360DpRtGate(xps360_rt_same);  // XPS360 dp R gate
  if (xps360_rt_same) {
    xps360_stats::Add(xps360_stats::rt_update_skips, 1);
    ++xps360_ds_n_[xps360_ds::kRtSkip];  // XPS360 DS count 2z
    ++render_target_cache_->xps360_2z_skips_;  // XPS360 6w owner log (2z)
  } else {
    xps360_rt_valid_ = false;
#endif
  if (!render_target_cache_->Update(
          is_rasterization_done, normalized_depth_control,
          normalized_color_mask, *vertex_shader, window_offset_tiles)) {
    return false;
  }
#if XE_PLATFORM_PS5
    xps360_rt_valid_ = true;
    xps360_rt_resolves_ = xps360_resolve_counter_;
    xps360_rt_frame_ = frame_current_;
    xps360_rt_submission_ = GetCurrentSubmission();
    xps360_rt_raster_ = is_rasterization_done;
    xps360_rt_depth_ = normalized_depth_control.value;
    xps360_rt_color_ = normalized_color_mask;
    xps360_rt_window_ = window_offset_tiles;
    xps360_rt_vs_ = vertex_shader;
    Xps360DsRtStore();  // XPS360 DS 2z store
    Xps360DpRtAfterUpdate();  // XPS360 dp R after Update (verify compare)
  }
#endif
  const char* stand_in_wait_reason =
      render_target_cache_->GetPipelineStandInWaitReason(
          frame_current_, *vertex_shader, pixel_shader, memexport_used_vertex,
          memexport_used_pixel, pipeline_cache_->IsStorageWarmUpRunning());
#if XE_PLATFORM_PS5
  // XPS360 6j reason: Edge's own reason to wait, before lean mode drops it.
  const char* const xps360_6j_edge_reason = stand_in_wait_reason;
  stand_in_wait_reason = Xps360LeanWaitReason(  // XPS360 6h must wait
      stand_in_wait_reason, IsReadbackResolveEnabled());
  // XPS360 7p must wait: a render-to-texture target keeps what is drawn into
  // it - no uber stand-in, no skip; the real pipeline (expedited).
  if (cvars::ps5_rtt_real_pipeline && xps360_7p_target_count_ &&
      Xps360RttDrawTarget(normalized_color_mask,
                          normalized_depth_control.z_enable ||
                              normalized_depth_control.stencil_enable)) {
    ++xps360_7p_draws_;
    if (!stand_in_wait_reason) {
      stand_in_wait_reason = "7p render-to-texture target";
    }
    if (xps360_uber_candidate) {
      xps360_uber_candidate = false;
      ++xps360_7p_waits_;
    }
    if (frame_current_ >= xps360_7p_line_frame_ + 600 && xps360_7p_waits_) {
      xps360_7p_line_frame_ = frame_current_;
      XELOGI("XPS360 7p: {} draws into render-to-texture targets so far, {} "
             "of them uber-eligible (real pipeline path instead); {} "
             "targets; frame {}",
             xps360_7p_draws_, xps360_7p_waits_, xps360_7p_target_count_,
             frame_current_);
    }
  }
#endif
#if XE_PLATFORM_PS5
  // XPS360 6f async: a new-VS reason the uber path can't take - created on
  // the creation threads, skipped, frame held until it draws for real.
  const uint64_t xps360_6f_t0 = xps360_stats::Ticks();  // XPS360 pd 6f clock
  const char* const xps360_6f_reason = stand_in_wait_reason;
  bool xps360_6f_async = false;
  if (stand_in_wait_reason && cvars::ps5_async_wait_draws &&
      !xps360_uber_candidate && skip_allowed && Xps360SkipPending() &&
      async_draw.async_available &&
      Xps360NewVsReason(stand_in_wait_reason)) {
    const bool tess = Shader::IsHostVertexShaderTypeDomain(
        primitive_processing_result.host_vertex_shader_type);
    if (cvars::ps5_async_wait_draws & (tess ? 1u : 2u)) {
      xps360_6f_async = true;
      stand_in_wait_reason = nullptr;
      ++(tess ? xps360_6f.async_tess : xps360_6f.async_other);
    }
  }
#endif

  // Create the pipeline (for this, need the render pass from the render target
  // cache), translating the shaders - doing this now to obtain the used
  // textures.
  VulkanRenderTargetCache::RenderPassKey render_pass_key =
      render_target_cache_->last_update_render_pass_key();
  async_draw.stand_in_allowed = stand_in_wait_reason == nullptr;
  async_draw.vertex_shader_translated =
      vertex_shader_translation->is_translated();
  // XPS360 5u async: the uber draw stands in whatever the reason to wait -
  // the pipeline is always created on the creation threads.
  if (xps360_uber_candidate) {
    async_draw.stand_in_allowed = true;
  }
  const AsyncPipelinePlan async_plan = PlanAsyncPipeline(async_draw);
  VulkanPipelineCache::Pipeline* pipeline;
  XPS360_LAP("IssueDraw 05 render targets");  // XPS360 2n
  xps360_gpt::Lap(xps360_gpt::kShader);  // XPS360 gpt lap 05
  uint64_t inline_work_start = BeginInlinePipelineWork(stand_in_wait_reason);
#if XE_PLATFORM_PS5
  // XPS360 ss3 c-dead: a point-list draw made only for its vertex shader's
  // memory export - 2v's "nothing this draw does can be seen" test, with the
  // export. Its pipeline rasterizes nothing (ps5_dead_raster).
  const bool xps360_dead_raster =
      cvars::ps5_dead_raster && memexport_used_vertex && !pixel_shader &&
      !primitive_processing_result.IsTessellated() &&
      primitive_processing_result.host_vertex_shader_type ==
          Shader::HostVertexShaderType::kVertex &&
      primitive_processing_result.host_primitive_type ==
          xenos::PrimitiveType::kPointList &&
      !normalized_color_mask && !viz_survey && !zpd_hybrid &&
      !active_segment_.report_measuring() &&
      !(normalized_depth_control.z_enable &&
        normalized_depth_control.z_write_enable) &&
      !normalized_depth_control.stencil_enable &&
      render_target_cache_->GetPath() ==
          RenderTargetCache::Path::kHostRenderTargets;
  pipeline_cache_->Xps360SetDeadRaster(xps360_dead_raster);
  if (xps360_dead_raster) {
    Xps360Ss3DeadRaster(vertex_shader->ucode_data_hash(),
                        primitive_processing_result.host_draw_vertex_count,
                        render_pass_key.key, frame_current_);
  }
  const uint64_t xps360_ss3_c0 = xps360_ss3.on ? Xps360Ss3Ns() : 0;
  if (!Xps360Rp2Pipeline(render_pass_key.key, &pipeline) &&  // XPS360 rp2 pipeline
      !Xps360DsConfigurePipeline(  // XPS360 DS pipeline
#else
  if (!pipeline_cache_->ConfigurePipeline(
#endif
          vertex_shader_translation, pixel_shader_translation,
          primitive_processing_result, normalized_depth_control,
          normalized_color_mask, render_pass_key, zpd_hybrid, viz_survey,
          async_plan, &pipeline)) {
    XELOGE("IssueDraw: ConfigurePipeline failed for VS={:016X} PS={:016X}",
           vertex_shader->ucode_data_hash(),
           pixel_shader ? pixel_shader->ucode_data_hash() : 0);
    return false;
  }
  EndInlinePipelineWork(inline_work_start, *render_target_cache_,
                        stand_in_wait_reason, *vertex_shader, pixel_shader);
#if XE_PLATFORM_PS5
  pipeline_cache_->Xps360SetDeadRaster(false);  // XPS360 ss3 c-dead-end
  if (xps360_ss3_c0) {
    xps360_ss3.configure_ns += Xps360Ss3Ns() - xps360_ss3_c0;
  }
#endif
#if XE_PLATFORM_PS5
  {  // XPS360 6f measure: ConfigurePipeline's work on this thread.
    const double ms =
        Xps360TicksMs(xps360_stats::Ticks() - xps360_6f_t0);  // XPS360 pd 6f end
    if (cvars::ps5_sync_log_ms && ms >= double(cvars::ps5_sync_log_ms)) {
      Xps360SyncNote(
          "compile", ms,
          xps360_6f_async ? "6f async"
                          : (xps360_6f_reason ? xps360_6f_reason : "none"),
          render_target_cache_->GetLastUpdateDrawTargetName(),
          vertex_shader->ucode_data_hash(),
          uint32_t(primitive_processing_result.host_vertex_shader_type),
          uint32_t(primitive_processing_result.host_primitive_type),
          pixel_shader ? pixel_shader->ucode_data_hash() : 0,
          xps360_uber_candidate);
    }
    if (xps360_6f_async &&
        pipeline->pipeline.load(std::memory_order_acquire) == VK_NULL_HANDLE) {
      Xps360DebtAdd(pipeline, vertex_shader->ucode_data_hash());
    }
  }
#endif

  bool xps360_7s_late = false;  // XPS360 7s flag
  // XPS360 ss c-flag: the draw binds stage objects of its real shaders (or
  // its real pipeline if that exists when the submission is replayed).
  bool xps360_ss_draw = false;
  Xps360SsBind xps360_ss_bind;
  xps360_ss_bind.force = 0;
  // XPS360 vss c-flag: the draw binds the stand-in of its vertex shader (it
  // rides on xps360_ss_draw: no skip, no wait, no placeholder; the real
  // pipeline itself when that exists by the time the draw is recorded).
  Xps360VssBind xps360_vss_bind;
#if XE_PLATFORM_PS5
  // XPS360 5u take: pipeline not ready - the uber shaders draw it (counts as
  // complete, no hold, no wait). Otherwise 5n / Edge as before.
  xps360_uber_texture_mask_ = 0;
  if (xps360_uber_candidate &&
      (pipeline->pipeline.load(std::memory_order_acquire) == VK_NULL_HANDLE ||
       cvars::ps5_uber_force ||
       g_xps360_uber_force_file)) {  // XPS360 5z force2
    // XPS360 6s forced flag: the real pipeline is ready (forced uber).
    g_xps360_6s_forced =
        pipeline->pipeline.load(std::memory_order_acquire) != VK_NULL_HANDLE;
    // XPS360 7b gate: a refused uber draw must take a skip path below (6f r2
    // fallback or 5n skip), never AwaitDrawPipeline.
    g_xps360_7b_refused = false;
    g_xps360_7b_verts = primitive_processing_result.host_draw_vertex_count;
    g_xps360_7b_can_skip =
        Xps360SkipPending() &&
        pipeline->creation_pending.load(std::memory_order_acquire) &&
        ((!stand_in_wait_reason &&
          (skip_allowed || cvars::ps5_occlusion_skip)) ||
         (skip_allowed && (cvars::ps5_async_wait_draws & 4) &&
          Xps360NewVsReason(stand_in_wait_reason)));
    xps360_uber_draw =
        Xps360UberPrepare(vertex_shader, pixel_shader,
                          vertex_shader_modification,
                          pixel_shader_modification, interpolator_mask);
  }
  Xps360UberLog();
  // XPS360 6f r2 fallback: an uber candidate the uber path couldn't draw
  // (modules not ready yet) with a new-VS reason - skipped, held, a debt; not
  // awaited on this thread.
  if (!xps360_uber_draw && xps360_uber_candidate &&
      (cvars::ps5_async_wait_draws & 4) && skip_allowed &&
      Xps360SkipPending() && Xps360NewVsReason(stand_in_wait_reason) &&
      pipeline->pipeline.load(std::memory_order_acquire) == VK_NULL_HANDLE &&
      pipeline->creation_pending.load(std::memory_order_acquire)) {
    ++xps360_6f.async_fallback;
    Xps360DebtAdd(pipeline, vertex_shader->ucode_data_hash());
    ++xps360_5n_incomplete;
    Xps360RiskySkip(*pipeline_cache_, pipeline,  // XPS360 6j fallback risky
                    xps360_6j_edge_reason ? xps360_6j_edge_reason
                                          : "uber fallback",
                    *render_target_cache_, vertex_shader->ucode_data_hash(),
                    pixel_shader ? pixel_shader->ucode_data_hash() : 0,
                    primitive_processing_result.host_draw_vertex_count);
    OnVIZSurveyDraw(false);
    return true;
  }
  // XPS360 7s late decision: uber off - a draw whose pipeline is still compiling is
  // recorded with a late pipeline bind instead of skipped (occlusion-query
  // draws too: their report is then measured for real).
  if (!xps360_uber_draw && cvars::ps5_late_bind && !xps360_uber_ &&
      Xps360SkipPending() && !stand_in_wait_reason &&
      pipeline->pipeline.load(std::memory_order_acquire) == VK_NULL_HANDLE &&
      pipeline->creation_pending.load(std::memory_order_acquire) &&
      samplers_gathered[0] && (!pixel_shader || samplers_gathered[1]) &&
      pipeline_cache_->Xps360LateLayout(vertex_shader_translation,
                                        pixel_shader_translation, pipeline)) {
    // XPS360 ss c-take: stage objects instead of the wait for the pipeline
    // (which is still built on the creation threads, not expedited).
    const Xps360Ss3PrepareScope xps360_ss3_prepare_scope;  // XPS360 ss3 c-prep
    // XPS360 vss c-take: a memory-export-only draw whose vertex shader has a
    // stand-in compiled ahead is drawn with that now - no wait.
    if (xps360_dead_raster && pipeline_cache_->Xps360VssOn() &&
        pipeline_cache_->Xps360VssPrepare(vertex_shader_translation, pipeline,
                                          false, frame_current_,
                                          xps360_vss_bind)) {
      xps360_ss_draw = true;
    } else
    if (pipeline_cache_->Xps360SsDraws() &&
        !pipeline_cache_->Xps360SsPrepare(
            vertex_shader_translation, pixel_shader_translation, pipeline,
            primitive_processing_result.host_vertex_shader_type,
            memexport_used, !skip_allowed, xps360_ss_bind)) {
      xps360_ss_draw = true;
    } else if (cvars::ps5_mx_skip_pending && memexport_used &&
               skip_allowed) {
      // XPS360 h4 mx skip draw: no late bind - the 5n skip below takes it.
      ++xps360_mx_skip_draws;
    } else {
      xps360_7s_late = true;
      Xps360LateNote(*pipeline_cache_, pipeline);
    }
  }
  // XPS360 dt-g hold c-done: the request held for this draw is urgent now
  // unless the stage objects took the draw (then it is in the background).
  pipeline_cache_->Xps360DtgHoldDone();
  // XPS360 vss c-force (ps5_vs_standin_force, diagnostic): a ready
  // pipeline's dead-raster draw through its stand-in too.
  if (!xps360_ss_draw && !xps360_7s_late && !xps360_uber_draw &&
      !xps360_uber_ && xps360_dead_raster &&
      pipeline_cache_->Xps360VssForce() && !stand_in_wait_reason &&
      pipeline->pipeline.load(std::memory_order_acquire) != VK_NULL_HANDLE &&
      !pipeline->is_placeholder.load(std::memory_order_acquire) &&
      samplers_gathered[0] && vertex_shader_translation->is_translated() &&
      pipeline_cache_->Xps360VssPrepare(vertex_shader_translation, pipeline,
                                        true, frame_current_,
                                        xps360_vss_bind)) {
    xps360_ss_draw = true;
    xps360_ss_bind.force = 1;
  }
  // XPS360 ss forced (ps5_ss_force, diagnostic): a ready pipeline's draw
  // through its stage objects too.
  if (!xps360_ss_draw && !xps360_7s_late && !xps360_uber_draw &&
      !xps360_uber_ && pipeline_cache_->Xps360SsForce() &&
      !stand_in_wait_reason &&
      pipeline->pipeline.load(std::memory_order_acquire) != VK_NULL_HANDLE &&
      !pipeline->is_placeholder.load(std::memory_order_acquire) &&
      samplers_gathered[0] && (!pixel_shader || samplers_gathered[1]) &&
      vertex_shader_translation->is_translated() &&
      (!pixel_shader_translation || pixel_shader_translation->is_translated()) &&
      !pipeline_cache_->Xps360SsPrepare(
          vertex_shader_translation, pixel_shader_translation, pipeline,
          primitive_processing_result.host_vertex_shader_type, memexport_used,
          !skip_allowed, xps360_ss_bind)) {
    xps360_ss_draw = true;
  }
  // XPS360 5n skip: a pipeline still compiling - skip quietly, hold the frame.
  // XPS360 6j skip: occlusion-query draws too (report counted as visible);
  // risky skips (Edge's reason to wait, full-screen pass) hold the frame
  // briefly in lean mode.
  if (!xps360_ss_draw &&  // XPS360 ss c-noskip
      !xps360_uber_draw && !xps360_7s_late &&  // XPS360 7s no skip
      Xps360SkipPending() && !stand_in_wait_reason &&
      (skip_allowed || cvars::ps5_occlusion_skip) &&
      pipeline->pipeline.load(std::memory_order_acquire) == VK_NULL_HANDLE &&
      pipeline->creation_pending.load(std::memory_order_acquire)) {
    if (!skip_allowed) {
      zpd_current_report_.xps360_unmeasured = true;
      Xps360OcclusionSkip(vertex_shader->ucode_data_hash(),
                          pixel_shader ? pixel_shader->ucode_data_hash() : 0);
    }
    if (xps360_6j_edge_reason || g_xps360_7b_refused ||  // XPS360 7b risky
        // XPS360 7u risky: depth / stencil writers and rect / quad lists too.
        ((normalized_color_mask ||
          (normalized_depth_control.z_enable &&
           normalized_depth_control.z_write_enable) ||
          normalized_depth_control.stencil_enable) &&
         (primitive_processing_result.host_draw_vertex_count <= 6 ||
          primitive_processing_result.host_primitive_type ==
              xenos::PrimitiveType::kRectangleList ||
          primitive_processing_result.host_primitive_type ==
              xenos::PrimitiveType::kQuadList))) {
      Xps360RiskySkip(*pipeline_cache_, pipeline,
                      xps360_6j_edge_reason ? xps360_6j_edge_reason
                      : g_xps360_7b_refused ? "7b heavy uber pair"
                                            : "full-screen pass",
                      *render_target_cache_, vertex_shader->ucode_data_hash(),
                      pixel_shader ? pixel_shader->ucode_data_hash() : 0,
                      primitive_processing_result.host_draw_vertex_count);
    }
    ++xps360_5n_incomplete;
    OnVIZSurveyDraw(false);
    return true;
  }
#endif
  // If async mode is active, this may be a placeholder pipeline. The real
  // pipeline will be swapped in by the creation thread when ready.
  if (!xps360_ss_draw &&  // XPS360 ss c-noawait
      !xps360_uber_draw && !xps360_7s_late &&  // XPS360 5u await, 7s
      !AwaitDrawPipeline(
          *render_target_cache_, stand_in_wait_reason, skip_allowed,
          *vertex_shader, pixel_shader,
          [&]() {
            return pipeline->pipeline.load(std::memory_order_acquire) !=
                   VK_NULL_HANDLE;
          },
          [&]() {
            return pipeline->creation_pending.load(std::memory_order_acquire);
          },
          [&]() {
#if XE_PLATFORM_PS5
            // XPS360 6f await: the wait for a pipeline on this thread.
            const uint64_t t = xe::Clock::QueryHostTickCount();
            pipeline_cache_->ExpeditePipeline(pipeline);
            const double ms =
                Xps360TicksMs(xe::Clock::QueryHostTickCount() - t);
            if (cvars::ps5_sync_log_ms &&
                ms >= double(cvars::ps5_sync_log_ms)) {
              Xps360SyncNote(
                  "await", ms,
                  stand_in_wait_reason
                      ? stand_in_wait_reason
                      : (skip_allowed ? "none" : "occlusion query"),
                  render_target_cache_->GetLastUpdateDrawTargetName(),
                  vertex_shader->ucode_data_hash(),
                  uint32_t(
                      primitive_processing_result.host_vertex_shader_type),
                  uint32_t(primitive_processing_result.host_primitive_type),
                  pixel_shader ? pixel_shader->ucode_data_hash() : 0,
                  xps360_uber_candidate);
            }
#else
            pipeline_cache_->ExpeditePipeline(pipeline);
#endif
          })) {
    OnVIZSurveyDraw(false);
    return true;
  }
  VkPipeline current_pipeline =
      pipeline->pipeline.load(std::memory_order_acquire);
  if (current_pipeline != VK_NULL_HANDLE) {
    xps360_7s_late = false;  // XPS360 7s ready meanwhile
    if (!xps360_ss_bind.force) {
      xps360_ss_draw = false;  // XPS360 ss c-ready: the pipeline itself
    }
  }
  // Whether the placeholder pipeline is bound rather than the real one. Derived
  // from the handle actually bound so it stays consistent with current_pipeline
  // when a creation thread swaps in the real pipeline mid-draw.
  bool bound_is_placeholder =
      !xps360_ss_draw &&  // XPS360 ss c-noplaceholder
      !xps360_uber_draw && !xps360_7s_late &&  // XPS360 5u placeholder, 7s
      current_pipeline ==
      pipeline->placeholder_pipeline.load(std::memory_order_acquire);
  // The interpreter placeholder (interpreter VS + no-op PS) also needs its
  // ucode location + full float constants fed to it.
  bool interpreter_placeholder =
      bound_is_placeholder &&
      pipeline->uses_interpreter.load(std::memory_order_acquire);
  // Any placeholder draw binds the placeholder pixel shader, which never
  // samples. Its pixel textures and samplers must not be bound as the
  // placeholder pipeline's layout has none.
  bool placeholder_pixel_shader = bound_is_placeholder;
#if XE_PLATFORM_PS5
  if (bound_is_placeholder) {
    ++xps360_5n_incomplete;  // XPS360 5n placeholder
  }
  // XPS360 6f drawn: a held draw drew for real - its debt is paid.
  if (!xps360_6f_debt.empty() && !bound_is_placeholder) {  // XPS360 6f r2 paid
    Xps360DebtDrawn(&pipeline->pipeline);
  }
#endif
  // The interpreter reads the guest ucode from shared memory by its program
  // address. A cached interpreter placeholder reused for an inline
  // (IM_LOAD_IMMEDIATE, address 0) shader can't be fed, so skip until the real
  // pipeline is ready rather than interpret from address 0.
  if (active_vertex_shader_ucode_address_ == 0 && interpreter_placeholder) {
    OnVIZSurveyDraw(false);
    return true;
  }
  // A creation thread may have finished a shader the bound pipeline runs after
  // its samplers were gathered. Redo the draw to gather them.
  if (!xps360_uber_draw &&  // XPS360 5u redo
      ((!samplers_gathered[0] && !interpreter_placeholder) ||
       (pixel_shader && !samplers_gathered[1] && !placeholder_pixel_shader))) {
    return IssueDraw(prim_type, index_count, index_buffer_info,
                     major_mode_explicit);
  }

  // Push debug marker with Xbox 360 draw context for RenderDoc annotation.
  // Done early so texture loads appear nested under the draw that uses them.
  if (debug_markers_enabled_ || cvars::log_draws) {
    char label[draw_util::kDebugMarkerLabelMaxLength];
    draw_util::FormatDrawDebugMarker(
        label, sizeof(label), prim_type, primitive_processing_result,
        vertex_shader ? vertex_shader->ucode_data_hash() : 0,
        pixel_shader ? pixel_shader->ucode_data_hash() : 0);
    PushDebugMarker("%s", label);
  }

  // Update the textures before most other work in the submission because
  // samplers depend on this (and in case of sampler overflow in a submission,
  // submissions must be split) - may perform dispatches and copying.
  // Only read after-translation state for shaders whose bindings are ready (not
  // being populated by a creation thread for an async draw).
  uint32_t used_texture_mask =
      (vertex_shader->bindings_ready()
           ? vertex_shader->GetUsedTextureMaskAfterTranslation()
           : 0) |
      (pixel_shader != nullptr && pixel_shader->bindings_ready()
           ? pixel_shader->GetUsedTextureMaskAfterTranslation()
           : 0);
  XPS360_LAP("IssueDraw 06 pipeline");  // XPS360 2n
  xps360_gpt::Lap(xps360_gpt::kTextures);  // XPS360 gpt lap 06
  if (xps360_uber_draw) {  // XPS360 5u textures: what the uber draw fetches
    used_texture_mask = xps360_uber_texture_mask_;
  }
  texture_cache_->RequestTextures(used_texture_mask |
                                  xps360_uber_texture_mask_);  // XPS360 5t mask
  xps360_gpt::Lap(xps360_gpt::kTexTail);  // XPS360 ds3 lap 06b (tex-tail)
  if (cvars::ps5_rtt_real_pipeline) {  // XPS360 7p textures
    Xps360RttNoteTextures(used_texture_mask | xps360_uber_texture_mask_);
  }
  if (xps360_uber_draw && !Xps360UberFillTable()) {
    // Sampler overflow: this one draw is skipped and its frame held (5n).
    PopDebugMarker();
    Xps360UberAfterDraw();
    ++xps360_5n_incomplete;
    OnVIZSurveyDraw(false);
    return true;
  }
#if XE_PLATFORM_PS5
  if (uint32_t skip = xps360_debug_skip.load(std::memory_order_relaxed)) {
    const RegisterFile& sr = *register_file_;
    bool skip_draw = false;
    if ((skip & 1) && ((sr[XE_GPU_REG_RB_COLORCONTROL] >> 4) & 1)) skip_draw = true;
    if ((skip & 2) && ((sr[XE_GPU_REG_RB_SURFACE_INFO] >> 16) & 3)) skip_draw = true;
    if ((skip & 8) && prim_type == xenos::PrimitiveType::kPointList) skip_draw = true;
    if (skip & 4) {
      uint32_t sm = used_texture_mask, si;
      while (xe::bit_scan_forward(sm, &si)) {
        sm &= ~(UINT32_C(1) << si);
        const uint32_t f = XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + si * 6;
        const uint32_t w = (sr[f + 2] & 0x1FFF) + 1;
        const uint32_t h = ((sr[f + 2] >> 13) & 0x1FFF) + 1;
        if ((sr[f] & 3) == 2 && w <= 32 && h <= 32) skip_draw = true;
      }
    }
    if (skip_draw) {
      if (xps360_capture_active) {
        XELOGI("XPS360 capture draw {}: SKIPPED by debug switch {:X}",
               xps360_capture_draws++, skip);
      }
      return true;
    }
  }
  if (xps360_capture_active) {
    const RegisterFile& cr = *register_file_;
    std::string tex;
    uint32_t tm = used_texture_mask, ti;
    while (xe::bit_scan_forward(tm, &ti)) {
      tm &= ~(UINT32_C(1) << ti);
      const uint32_t f = XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + ti * 6;
      tex += fmt::format(" t{}:{:08X}.{:08X}.{:08X}.{:08X}.{:08X}.{:08X}", ti, cr[f],
                         cr[f + 1], cr[f + 2], cr[f + 3], cr[f + 4], cr[f + 5]);
    }
    XELOGI("XPS360 capture draw {}: prim {} count {} vs {:016X} ps {:016X} "
           "colorctl {:08X} surface {:08X} color0 {:08X} color1 {:08X} "
           "depth {:08X} depthctl {:08X} blend0 {:08X} cmask {:08X} "
           "psize {:08X} pminmax {:08X} scissor {:08X}{}",
           xps360_capture_draws++, uint32_t(prim_type), index_count,
           vertex_shader ? vertex_shader->ucode_data_hash() : 0,
           pixel_shader ? pixel_shader->ucode_data_hash() : 0,
           cr[XE_GPU_REG_RB_COLORCONTROL], cr[XE_GPU_REG_RB_SURFACE_INFO],
           cr[XE_GPU_REG_RB_COLOR_INFO], cr[XE_GPU_REG_RB_COLOR1_INFO],
           cr[XE_GPU_REG_RB_DEPTH_INFO], cr[XE_GPU_REG_RB_DEPTHCONTROL],
           cr[XE_GPU_REG_RB_BLENDCONTROL0], cr[XE_GPU_REG_RB_COLOR_MASK],
           cr[XE_GPU_REG_PA_SU_POINT_SIZE], cr[XE_GPU_REG_PA_SU_POINT_MINMAX],
           cr[XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR], tex);
  }
#endif

  // XPS360 rp2 p0: where this draw's state-part commands start, and the
  // pipeline bound before them (bind elision context).
  const size_t xps360_rp2_p0 =
      xps360_rp2::g.on ? deferred_command_buffer_.Xps360Length() : 0;
  const VkPipeline xps360_rp2_ctx = current_guest_graphics_pipeline_;
  // Update the graphics pipeline, and if the new graphics pipeline has a
  // different layout, invalidate incompatible descriptor sets before updating
  // current_guest_graphics_pipeline_layout_.
  // XPS360 ds3 B2 skip: a DS pipeline memo hit whose pipeline and layout are
  // the bound ones has nothing to bind or to invalidate.
  const bool xps360_ds3_b2 =
      xps360_ds3::f.b2 && xps360_ds3_pipe_hit_ && !xps360_ss_draw &&
      !xps360_7s_late && !xps360_uber_draw &&
      current_guest_graphics_pipeline_ == current_pipeline &&
      current_guest_graphics_pipeline_layout_ ==
          pipeline->pipeline_layout.load(std::memory_order_acquire);
  if (xps360_ds3::f.b2) {
    ++(xps360_ds3_b2 ? xps360_ds3::g.b2_skips : xps360_ds3::g.b2_full);
  }
  if (xps360_ds3_b2) {
    // Bound already (pipeline and layout): nothing recorded.
  } else if (xps360_ss_draw) {  // XPS360 ss c-pipebind: bound right before the draw
    current_guest_graphics_pipeline_ = VK_NULL_HANDLE;
    current_external_graphics_pipeline_ = VK_NULL_HANDLE;
  } else if (xps360_7s_late) {  // XPS360 7s bind
    deferred_command_buffer_.CmdXps360BindPipelineLate(&pipeline->pipeline);
    current_guest_graphics_pipeline_ = VK_NULL_HANDLE;
    current_external_graphics_pipeline_ = VK_NULL_HANDLE;
  } else if (!xps360_uber_draw &&  // XPS360 5u pipebind
      current_guest_graphics_pipeline_ != current_pipeline) {
    deferred_command_buffer_.CmdVkBindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS,
                                               current_pipeline);
    current_guest_graphics_pipeline_ = current_pipeline;
    current_external_graphics_pipeline_ = VK_NULL_HANDLE;
  }
  auto pipeline_layout = static_cast<const PipelineLayout*>(
      pipeline->pipeline_layout.load(std::memory_order_acquire));
  if (!xps360_uber_draw &&  // XPS360 5u layout
      current_guest_graphics_pipeline_layout_ != pipeline_layout) {
    if (current_guest_graphics_pipeline_layout_) {
      // Keep descriptor set layouts for which the new pipeline layout is
      // compatible with the previous one (pipeline layouts are compatible for
      // set N if set layouts 0 through N are compatible).
      uint32_t descriptor_sets_kept =
          uint32_t(SpirvShaderTranslator::kDescriptorSetCount);
      if (current_guest_graphics_pipeline_layout_
              ->descriptor_set_layout_textures_vertex_ref() !=
          pipeline_layout->descriptor_set_layout_textures_vertex_ref()) {
        descriptor_sets_kept = std::min(
            descriptor_sets_kept,
            uint32_t(SpirvShaderTranslator::kDescriptorSetTexturesVertex));
      }
      if (current_guest_graphics_pipeline_layout_
              ->descriptor_set_layout_textures_pixel_ref() !=
          pipeline_layout->descriptor_set_layout_textures_pixel_ref()) {
        descriptor_sets_kept = std::min(
            descriptor_sets_kept,
            uint32_t(SpirvShaderTranslator::kDescriptorSetTexturesPixel));
      }
      // Invalidate descriptor set bindings for incompatible sets.
      current_graphics_descriptor_sets_bound_up_to_date_ &=
          (UINT32_C(1) << descriptor_sets_kept) - 1;
    } else {
      // No or unknown pipeline layout previously bound - all bindings are in an
      // indeterminate state.
      current_graphics_descriptor_sets_bound_up_to_date_ = 0;
    }
    current_guest_graphics_pipeline_layout_ = pipeline_layout;
  }

  bool host_render_targets_used = render_target_cache_->GetPath() ==
                                  RenderTargetCache::Path::kHostRenderTargets;

  // Get dynamic rasterizer state.
  draw_util::ViewportInfo viewport_info;

  // Just handling maxViewportDimensions is enough - viewportBoundsRange[1] must
  // be at least 2 * max(maxViewportDimensions[0...1]) - 1, and
  // maxViewportDimensions must be greater than or equal to the size of the
  // largest possible framebuffer attachment (if the viewport has positive
  // offset and is between maxViewportDimensions and viewportBoundsRange[1],
  // GetHostViewportInfo will adjust ndc_scale/ndc_offset to clamp it, and the
  // clamped range will be outside the largest possible framebuffer anyway.
  // FIXME(Triang3l): Possibly handle maxViewportDimensions and
  // viewportBoundsRange separately because when using fragment shader
  // interlocks, framebuffers are not used, while the range may be wider than
  // dimensions? Though viewport bigger than 4096 - the smallest possible
  // maximum dimension (which is below the 8192 texture size limit on the Xbox
  // 360) - and with offset, is probably a situation that never happens in real
  // life. Or even disregard the viewport bounds range in the fragment shader
  // interlocks case completely - apply the viewport and the scissor offset
  // directly to pixel address and to things like ps_param_gen.

  // Resolution scale of this draw, which may be 1x1 because of
  // draw_resolution_scale_threshold, which the divisors have to match too.
  uint32_t draw_resolution_scale_x = render_target_cache_->GetDrawScaleX();
  uint32_t draw_resolution_scale_y = render_target_cache_->GetDrawScaleY();
  // Consumer VIZ draws run under conditional rendering instead of blocking.
  // The predicate value may still need copying outside a pass, so bind it
  // before the segment opens: the pass ending would close it.
  VkDeviceSize predicate_offset = 0;
  const VkBuffer predicate_buffer = BindVIZPredicate(predicate_offset);
  // Segments can't mix scales, hybrid query Total counting, or VIZ IDs.
  // The resolved sample count is divided by one scale area per segment.
  XPS360_LAP("IssueDraw 07 textures + bind pipeline");  // XPS360 2n
  xps360_gpt::Lap(xps360_gpt::kSetup);  // XPS360 gpt lap 07
  // Needs to be split before the counter index goes into system constants.
  UpdateQuerySegment(draw_resolution_scale_x * draw_resolution_scale_y,
                     zpd_hybrid, viz_survey);
#if XE_PLATFORM_PS5
  // XPS360 DS viewport: same registers and inputs as the last computed one.
  const Xps360DsVpKey xps360_ds_vp_key = Xps360DsVpKeyOf(
      draw_resolution_scale_x, draw_resolution_scale_y,
      normalized_depth_control, pixel_shader, render_pass_key,
      window_offset_tiles);
  if (Xps360DsVpFind(xps360_ds_vp_key)) {
    viewport_info = previous_viewport_info_;
  } else {
#endif
  draw_util::GetViewportInfoArgs gviargs{};
  // XPS360 5g: the divide-by-1 helper built once, not for every draw.
  static const divisors::MagicDiv xps360_div1(1);
  gviargs.Setup(
      draw_resolution_scale_x, draw_resolution_scale_y,
      draw_resolution_scale_x > 1
          ? texture_cache_->draw_resolution_scale_x_divisor()
          : xps360_div1,
      draw_resolution_scale_y > 1
          ? texture_cache_->draw_resolution_scale_y_divisor()
          : xps360_div1,
      false, device_properties.maxViewportDimensions[0],
      device_properties.maxViewportDimensions[1], true,
      normalized_depth_control,
      host_render_targets_used &&
          render_target_cache_->depth_float24_convert_in_pixel_shader(),
      host_render_targets_used, pixel_shader && pixel_shader->writes_depth(),
      !host_render_targets_used ||
          render_target_cache_->GetSampleLocationsInfo(
              render_pass_key.msaa_samples,
              render_pass_key.depth_and_color_used) != nullptr);
  gviargs.SetupRegisterValues(regs, window_offset_tiles != 0,
                              pipeline_cache_->raw_clipping_supported());
  // The host clips at the Z planes without depthClamp.
  gviargs.depth_clamped &= uint32_t(device_properties.depthClamp);

  if (gviargs == previous_viewport_info_args_) {
    viewport_info = previous_viewport_info_;
  } else {
    draw_util::GetHostViewportInfo(&gviargs, viewport_info);
    previous_viewport_info_args_ = gviargs;
    previous_viewport_info_ = viewport_info;
  }
#if XE_PLATFORM_PS5
    Xps360DsVpStore(xps360_ds_vp_key);  // XPS360 DS viewport store
  }
#endif
  XPS360_LAP("IssueDraw 08 queries + viewport");  // XPS360 2n
  xps360_gpt::Lap(xps360_gpt::kSysConst);  // XPS360 gpt lap 08
  // Update dynamic graphics pipeline state.
  // XPS360 dp D: skipped while nothing it reads moved (nothing pending).
  if (!Xps360DpDynamicSkip(viewport_info, primitive_polygonal,
                           normalized_depth_control, draw_resolution_scale_x,
                           draw_resolution_scale_y,
                           apply_host_depth_polygon_offset,
                           window_offset_tiles != 0))
  UpdateDynamicState(viewport_info, primitive_polygonal,
                     normalized_depth_control, draw_resolution_scale_x,
                     draw_resolution_scale_y, apply_host_depth_polygon_offset,
                     window_offset_tiles != 0);

  auto vgt_draw_initiator = regs.Get<reg::VGT_DRAW_INITIATOR>();

  // Whether to load the guest 32-bit (usually big-endian) vertex index
  // indirectly in the vertex shader if full 32-bit indices are not supported by
  // the host.
  bool shader_32bit_index_dma =
      !device_properties.fullDrawIndexUint32 &&
      primitive_processing_result.index_buffer_type ==
          PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA &&
      vgt_draw_initiator.index_size == xenos::IndexFormat::kInt32 &&
      primitive_processing_result.host_vertex_shader_type ==
          Shader::HostVertexShaderType::kVertex;

  XPS360_LAP("IssueDraw 09 dynamic state");  // XPS360 2n
  xps360_gpt::Lap(xps360_gpt::kVfetch);  // XPS360 gpt lap 09
  // Update system constants before uploading them.
  Xps360DpSystemConstants(  // XPS360 dp S (+ verify), else as before
      primitive_polygonal, primitive_processing_result, shader_32bit_index_dma,
      viewport_info, used_texture_mask, normalized_depth_control,
      normalized_color_mask,
      apply_host_depth_polygon_offset ? &host_depth_polygon_offset : nullptr,
      window_offset_tiles);
#if XE_PLATFORM_PS5
  if (cvars::ps5_clean_after_sysconst) {  // XPS360 6r clean consumed
    xps360_state_written_ = false;
    xps360_last_vs_ = active_vertex_shader();
    xps360_last_ps_ = active_pixel_shader();
  }
#endif

  {
    uint32_t ucode_base_dwords = 0, cf_instr_count = 0;
    if (interpreter_placeholder) {
      uint32_t ucode_address = active_vertex_shader_ucode_address_;
      ucode_base_dwords = ucode_address >> 2;
      cf_instr_count = vertex_shader->cf_pair_index_bound() * 2;
      shared_memory_->RequestBufferRange(
          ucode_address,
          uint32_t(vertex_shader->ucode_dword_count()) * sizeof(uint32_t));
    }
    if (system_constants_.interpreter_ucode_base_dwords != ucode_base_dwords ||
        system_constants_.interpreter_cf_instr_count != cf_instr_count) {
      system_constants_.interpreter_ucode_base_dwords = ucode_base_dwords;
      system_constants_.interpreter_cf_instr_count = cf_instr_count;
      current_constant_buffers_up_to_date_ &=
          ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferSystem);
    }
  }

  // Two-buffer memexport routing: producer and geometry-consumer draws use the
  // host-imported buffer (aliasing guest RAM) so memexport output stays CPU
  // coherent (fixing the page false-sharing clobber) and consumers read it
  // directly. Only texture-sampled ranges are copied into the device buffer
  // (EnsureMemexportRangeInDeviceBuffer). Off without the host buffer, where
  // the staging readback carries the output instead, and when memexport_enable
  // asks for device-local output.
  bool route_to_host = false;
  if (cvars::memexport_enable &&
      shared_memory_host_and_edram_descriptor_set_ != VK_NULL_HANDLE) {
    route_to_host =
        memexport_used ||
        (any_memexport_pages_written_ &&
         ((primitive_processing_result.index_buffer_type ==
               PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA &&
           IsMemexportRange(
               primitive_processing_result.guest_index_base,
               primitive_processing_result.guest_draw_vertex_count *
                   uint32_t(sizeof(uint32_t)))) ||
          VertexFetchInMemexportRange(regs, *vertex_shader)));
  }
  {
    // Select this draw's shared-memory set, forcing a re-bind only if it
    // changed. Both sets are pre-written, so the values-up-to-date bits stay
    // set (never cleared here - the flush asserts on them); only the bound-set
    // tracking is touched.
    VkDescriptorSet shared_memory_set =
        route_to_host ? shared_memory_host_and_edram_descriptor_set_
                      : shared_memory_and_edram_descriptor_set_;
    if (current_graphics_descriptor_sets_
            [SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram] !=
        shared_memory_set) {
      current_graphics_descriptor_sets_
          [SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram] =
              shared_memory_set;
      current_graphics_descriptor_sets_bound_up_to_date_ &=
          ~(UINT32_C(1)
            << SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram);
    }
  }

  // Update uniform buffers and descriptor sets after binding the pipeline with
  // the new layout. XPS360 5u bindings: an uber draw binds its own right
  // before drawing.
  if (xps360_rp2_hit_) {  // XPS360 rp2 inject: the record's texture sets
    Xps360Rp2Inject(vertex_shader, pixel_shader, pipeline,
                    !xps360_uber_draw && !xps360_ss_draw && !xps360_7s_late &&
                        !bound_is_placeholder && !interpreter_placeholder &&
                        !placeholder_pixel_shader);
  }
  if (!xps360_uber_draw &&
      !UpdateBindings(vertex_shader, pixel_shader, interpreter_placeholder,
                      placeholder_pixel_shader)) {
    return false;
  }

  // Ensure vertex buffers are resident.
  //
  // Use the vertex_fetch_bitmap instead of vertex_bindings() to avoid using
  // cached/stale vertex binding indices. The bitmap is populated during shader
  // translation and represents which fetch constant indices the shader actually
  // references, allowing us to check the current register values at draw time.
  const Shader::ConstantRegisterMap& constant_map_vertex =
      vertex_shader->constant_register_map();
  {
    uint32_t vfetch_addresses[96];
    uint32_t vfetch_sizes[96];
    uint32_t vfetch_current_queued = 0;
    for (uint32_t i = 0;
         i < xe::countof(constant_map_vertex.vertex_fetch_bitmap); ++i) {
      uint32_t vfetch_bits_remaining =
          constant_map_vertex.vertex_fetch_bitmap[i];
      uint32_t j;
      while (xe::bit_scan_forward(vfetch_bits_remaining, &j)) {
        vfetch_bits_remaining = xe::clear_lowest_bit(vfetch_bits_remaining);
        uint32_t vfetch_index = i * 32 + j;
        xenos::xe_gpu_vertex_fetch_t vfetch_constant =
            regs.GetVertexFetch(vfetch_index);
        switch (vfetch_constant.type) {
          case xenos::FetchConstantType::kVertex:
            break;
          case xenos::FetchConstantType::kInvalidVertex:
            if (cvars::gpu_allow_invalid_fetch_constants) {
              break;
            }
            XELOGW(
                "Vertex fetch constant {} ({:08X} {:08X}) has \"invalid\" "
                "type! "
                "This is incorrect behavior, but you can try bypassing this by "
                "launching Xenia with "
                "--gpu_allow_invalid_fetch_constants=true.",
                vfetch_index, vfetch_constant.dword_0, vfetch_constant.dword_1);
            return false;
          default:
            // Type is kTexture (2) or kInvalidTexture (3) - completely wrong
            // for vertex data
            if (cvars::gpu_allow_invalid_fetch_constants) {
              XELOGW(
                  "Vertex fetch constant {} ({:08X} {:08X}) has wrong type {} "
                  "(texture fetch constant in vertex slot) - allowing due to "
                  "--gpu_allow_invalid_fetch_constants=true. This will likely "
                  "crash or produce garbage!",
                  vfetch_index, vfetch_constant.dword_0,
                  vfetch_constant.dword_1,
                  static_cast<uint32_t>(vfetch_constant.type));
              break;
            }
            XELOGW(
                "Vertex fetch constant {} ({:08X} {:08X}) is completely "
                "invalid! Type={} - this slot contains a texture fetch "
                "constant (type 2), not a vertex fetch constant (type 0). "
                "This may indicate the shader is reading from the wrong fetch "
                "constant index, or the game has a bug.",
                vfetch_index, vfetch_constant.dword_0, vfetch_constant.dword_1,
                static_cast<uint32_t>(vfetch_constant.type));
            return false;
        }
        // Mask to physical like the shader - the guest may use a mirror window.
        vfetch_addresses[vfetch_current_queued] =
            xenos::CpuToGpu(vfetch_constant.address << 2) >> 2;
        vfetch_sizes[vfetch_current_queued++] = vfetch_constant.size;
      }
    }

    if (vfetch_current_queued) {
      // Pre-acquire the critical region so we're not repeatedly re-acquiring
      // it in RequestRange - SharedMemory tracks dirty pages and only uploads
      // what actually changed, making redundant calls cheap under a hoisted
      // lock.
      // XPS360 1o: unwatched buffers need no lock at all.
      global_unique_lock_type shared_memory_request_range_hoisted;
#if XE_PLATFORM_PS5
      if (!shared_memory_->xps360_buffers_unwatched())
#endif
        shared_memory_request_range_hoisted = global_critical_region::Acquire();

      for (uint32_t i = 0; i < vfetch_current_queued; ++i) {
        if (!shared_memory_->RequestBufferRange(vfetch_addresses[i] << 2,
                                          vfetch_sizes[i] << 2)) {
          XELOGE(
              "Failed to request vertex buffer at 0x{:08X} (size {}) in the "
              "shared memory",
              vfetch_addresses[i] << 2, vfetch_sizes[i] << 2);
          return false;
        }
      }
    }
  }

  // Synchronize the memory pages backing memory scatter export streams, and
  // calculate the range that includes the streams for the buffer barrier.
  uint32_t memexport_extent_start = UINT32_MAX, memexport_extent_end = 0;
  for (const draw_util::MemExportRange& memexport_range : memexport_ranges_) {
    uint32_t memexport_range_base_bytes = memexport_range.base_address_dwords
                                          << 2;
    // Host-routed producers write output to host_buffer_ (guest RAM), not the
    // device buffer, so this upload is redundant. It also drops the draw when
    // the guest committed only part of the declared capacity, so skip it.
    if (!route_to_host &&
        !shared_memory_->RequestRange(memexport_range_base_bytes,
                                      memexport_range.size_bytes)) {
      XELOGE(
          "Failed to request memexport stream at 0x{:08X} (size {}) in the "
          "shared memory",
          memexport_range_base_bytes, memexport_range.size_bytes);
      return false;
    }
    memexport_extent_start =
        std::min(memexport_extent_start, memexport_range_base_bytes);
    memexport_extent_end =
        std::max(memexport_extent_end,
                 memexport_range_base_bytes + memexport_range.size_bytes);
  }

  // Insert the shared memory barrier if needed.
  // TODO(Triang3l): Find some PM4 command that can be used for indication of
  // when memexports should be awaited instead of inserting the barrier in Use
  // every time if memory export was done in the previous draw?
  if (memexport_extent_start < memexport_extent_end) {
    if (cvars::ps5_mx_batch && memexport_used_vertex && !pixel_shader) {
      shared_memory_->xps360_mx_key =  // XPS360 h4 mx key
          vertex_shader->ucode_data_hash();
    }
    shared_memory_->Use(
        VulkanSharedMemory::Usage::kGuestDrawReadWrite,
        std::make_pair(memexport_extent_start,
                       memexport_extent_end - memexport_extent_start));
  } else {
    shared_memory_->Use(VulkanSharedMemory::Usage::kRead);
  }

  // After all commands that may dispatch, copy or insert barriers, submit the
  // barriers (may end the render pass), and (re)enter the render pass before
  // drawing.
  uint32_t zpd_hybrid_index_before_render_pass =
      active_segment_.hybrid ? active_query_index_ : UINT32_MAX;
  XPS360_LAP("IssueDraw 10 constants + vertex fetch");  // XPS360 2n
  xps360_gpt::Lap(xps360_gpt::kRt);  // XPS360 gpt lap 10
  SubmitBarriersAndEnterRenderTargetCacheRenderPass(
      render_target_cache_->last_update_render_pass(),
      render_target_cache_->last_update_framebuffer());
  uint32_t zpd_hybrid_index_after_render_pass =
      active_segment_.hybrid ? active_query_index_ : UINT32_MAX;
  if (zpd_hybrid && zpd_hybrid_index_after_render_pass !=
                        zpd_hybrid_index_before_render_pass) {
    UpdateSystemConstantValues(
        primitive_polygonal, primitive_processing_result,
        shader_32bit_index_dma, viewport_info, used_texture_mask,
        normalized_depth_control, normalized_color_mask,
        apply_host_depth_polygon_offset ? &host_depth_polygon_offset : nullptr,
        window_offset_tiles);
    if (!xps360_uber_draw &&  // XPS360 5u zpd
        !UpdateBindings(vertex_shader, pixel_shader, interpreter_placeholder,
                        placeholder_pixel_shader)) {
      return false;
    }
  }

  // Track for device-lost diagnostics.
  ++submission_in_progress_.draw_count;
  submission_in_progress_.last_vs_hash = vertex_shader->ucode_data_hash();
  submission_in_progress_.last_ps_hash =
      pixel_shader ? pixel_shader->ucode_data_hash() : 0;
  submission_in_progress_.last_render_pass_key =
      render_target_cache_->last_update_render_pass_key().key;

  XPS360_LAP("IssueDraw 11 render pass + bindings");  // XPS360 2n
  xps360_gpt::Lap(xps360_gpt::kRecord);  // XPS360 gpt lap 11
  if (xps360_uber_draw) {
    Xps360UberBind();  // XPS360 5u draw: shader objects, state, sets, push
  }
  if (xps360_ss_draw && xps360_vss_bind.pipeline != VK_NULL_HANDLE) {
    // XPS360 vss c-bind: the stand-in pipeline and its fetch-layout set
    // (set 4; sets 0-3 were bound by Edge with the real pipeline's layout,
    // which the stand-in's layout repeats).
    deferred_command_buffer_.CmdVkBindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS,
                                               xps360_vss_bind.pipeline);
    deferred_command_buffer_.CmdVkBindDescriptorSets(
        VK_PIPELINE_BIND_POINT_GRAPHICS, xps360_vss_bind.layout,
        uint32_t(SpirvShaderTranslator::kDescriptorSetCount), 1,
        &xps360_vss_bind.set, 0, nullptr);
  } else
  if (xps360_ss_draw) {  // XPS360 ss c-bind
    xps360_ss_bind.state.viewport = dynamic_viewport_;
    xps360_ss_bind.state.scissor = dynamic_scissor_;
    deferred_command_buffer_.CmdXps360Ss(xps360_ss_bind);
    Xps360SsNote(xps360_ss_bind);
  }
  if (xps360_h4::rec) {  // XPS360 h4 label draw
    deferred_command_buffer_.CmdXps360H4(
        1, vertex_shader->ucode_data_hash(),
        pixel_shader ? pixel_shader->ucode_data_hash() : 0,
        primitive_processing_result.host_draw_vertex_count);
  }
  // Draw.
  OnVIZSurveyDraw(true);
  if (xps360_uber_draw && g_xps360_6s_expand_draw) {  // XPS360 6s expand draw
    if (predicate_buffer != VK_NULL_HANDLE) {
      deferred_command_buffer_.CmdVkBeginConditionalRenderingEXT(
          predicate_buffer, predicate_offset, 0);
    }
    deferred_command_buffer_.CmdVkDraw(g_xps360_6s_expand_draw, 1, 0, 0);
    if (predicate_buffer != VK_NULL_HANDLE) {
      deferred_command_buffer_.CmdVkEndConditionalRenderingEXT();
    }
  } else if (primitive_processing_result.index_buffer_type ==
          PrimitiveProcessor::ProcessedIndexBufferType::kNone ||
      shader_32bit_index_dma) {
    if (predicate_buffer != VK_NULL_HANDLE) {
      deferred_command_buffer_.CmdVkBeginConditionalRenderingEXT(
          predicate_buffer, predicate_offset, 0);
    }
    deferred_command_buffer_.CmdVkDraw(
        primitive_processing_result.host_draw_vertex_count, 1, 0, 0);
    if (predicate_buffer != VK_NULL_HANDLE) {
      deferred_command_buffer_.CmdVkEndConditionalRenderingEXT();
    }
  } else {
    std::pair<VkBuffer, VkDeviceSize> index_buffer;
    switch (primitive_processing_result.index_buffer_type) {
      case PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA:
        index_buffer.first = route_to_host ? shared_memory_->host_buffer()
                                           : shared_memory_->buffer();
        index_buffer.second = primitive_processing_result.guest_index_base;
        break;
      case PrimitiveProcessor::ProcessedIndexBufferType::kHostConverted:
        index_buffer = primitive_processor_->GetConvertedIndexBuffer(
            primitive_processing_result.host_index_buffer_handle);
        break;
      case PrimitiveProcessor::ProcessedIndexBufferType::kHostBuiltinForAuto:
      case PrimitiveProcessor::ProcessedIndexBufferType::kHostBuiltinForDMA:
        index_buffer = primitive_processor_->GetBuiltinIndexBuffer(
            primitive_processing_result.host_index_buffer_handle);
        break;
      default:
        assert_unhandled_case(primitive_processing_result.index_buffer_type);
        return false;
    }
    deferred_command_buffer_.CmdVkBindIndexBuffer(
        index_buffer.first, index_buffer.second,
        primitive_processing_result.host_index_format ==
                xenos::IndexFormat::kInt16
            ? VK_INDEX_TYPE_UINT16
            : VK_INDEX_TYPE_UINT32);
    if (predicate_buffer != VK_NULL_HANDLE) {
      deferred_command_buffer_.CmdVkBeginConditionalRenderingEXT(
          predicate_buffer, predicate_offset, 0);
    }
    deferred_command_buffer_.CmdVkDrawIndexed(
        primitive_processing_result.host_draw_vertex_count, 1, 0, 0, 0);
    if (predicate_buffer != VK_NULL_HANDLE) {
      deferred_command_buffer_.CmdVkEndConditionalRenderingEXT();
    }
  }

  // Pop debug marker for draw call.
  XPS360_LAP("IssueDraw 12 draw recording");  // XPS360 2n
  xps360_gpt::Lap(xps360_gpt::kSetup);  // XPS360 gpt lap 12
  PopDebugMarker();
  if (xps360_uber_draw) {
    Xps360UberAfterDraw();  // XPS360 5u after
  }
  if (xps360_ss_draw) {  // XPS360 ss c-after
    // Whatever the replay binds for this draw, Edge binds its next pipeline
    // itself and records viewport + scissor again.
    current_guest_graphics_pipeline_ = VK_NULL_HANDLE;
    current_external_graphics_pipeline_ = VK_NULL_HANDLE;
    dynamic_viewport_update_needed_ = true;
    dynamic_scissor_update_needed_ = true;
  }

  // Invalidate textures in memexported memory and watch for changes.
  for (const draw_util::MemExportRange& memexport_range : memexport_ranges_) {
    shared_memory_->RangeWrittenByGpu(memexport_range.base_address_dwords << 2,
                                      memexport_range.size_bytes,
                                      !route_to_host);
  }

  if (!memexport_ranges_.empty()) {
    if (route_to_host || shared_memory_->is_zero_copy()) {
      // Producer draw: output lands in guest RAM (host_buffer_, or buffer_
      // under zero-copy) with no readback needed. Just record the written pages
      // for fences and coherency requests. With the host buffer, consumers then
      // route to it (geometry) or copy their own range into the device buffer
      // on demand (texture loads).
      for (const draw_util::MemExportRange& memexport_range :
           memexport_ranges_) {
        MarkMemexportPagesWritten(
            memexport_range.base_address_dwords << 2,
            memexport_range.size_bytes,
            IsMemexportAwaited(memexport_used_vertex, memexport_used_pixel));
      }
    } else if (cvars::memexport_enable) {
      // There is no host buffer to route to and buffer_ is device-local. The
      // CPU only sees the output if it is read back.
      StageMemexportReadback();
    }
  }

#if XE_PLATFORM_PS5
  if (xps360_rp2::g.on) {  // XPS360 rp2 end: record / verify / stream meter
    Xps360Rp2End(uint64_t(vertex_shader_modification.value),
                 uint64_t(pixel_shader_modification.value), pipeline,
                 current_pipeline, vertex_shader, pixel_shader,
                 primitive_processing_result, uint32_t(render_pass_key.key),
                 !xps360_uber_draw && !xps360_ss_draw && !xps360_7s_late &&
                     !bound_is_placeholder && !interpreter_placeholder,
                 xps360_rp2_p0, xps360_rp2_ctx);
  }
  Xps360MidFrameAfterDraw();  // XPS360 3n: counts the draw, may split mid-pass
#endif
  return true;
}

// Records copies of this draw's export output into staging buffers. The copy
// out waits, so it is deferred to FlushMemexportStagingReadback, where one wait
// covers every producer since the last one.
void VulkanCommandProcessor::StageMemexportReadback() {
  if (memexport_ranges_.empty()) {
    return;
  }
  shared_memory_->Use(VulkanSharedMemory::Usage::kRead);
  SubmitBarriers(true);
  VkBuffer device_buffer = shared_memory_->buffer();
  for (const draw_util::MemExportRange& memexport_range : memexport_ranges_) {
    uint32_t base_bytes = memexport_range.base_address_dwords << 2;
    if (base_bytes >= SharedMemory::kBufferSize) {
      continue;
    }
    uint32_t size_bytes = std::min(memexport_range.size_bytes,
                                   SharedMemory::kBufferSize - base_bytes);
    // The declared capacity can run past what the guest committed, and the
    // copy out would write guest memory that isn't there.
    size_bytes = WritableGuestRangeLength(base_bytes, size_bytes);
    if (!size_bytes) {
      continue;
    }
    uint64_t key = MakeReadbackResolveKey(base_bytes, size_bytes);
    ReadbackStagingSlot* slot = AcquireReadbackStagingSlot(key, size_bytes);
    if (slot == nullptr) {
      continue;
    }
    VkBuffer staging_buffer = slot->buffer.buffer;
    OrderReadbackStagingWrite(staging_buffer);
    SubmitBarriers(true);
    InsertDebugMarker("Memexport Readback (staging): 0x%08X, %u bytes",
                      base_bytes, size_bytes);
    VkBufferCopy copy_region = {};
    copy_region.srcOffset = base_bytes;
    copy_region.dstOffset = 0;
    copy_region.size = size_bytes;
    deferred_command_buffer_.CmdVkCopyBuffer(device_buffer, staging_buffer, 1,
                                             &copy_region);
    if (shared_memory_->Xps360Mapped()) {  // XPS360 xd3 p-copied
      // Memexport output still goes through a GPU copy (counted only).
      xps360_xd::hv_copied.fetch_add(1, std::memory_order_relaxed);
      xps360_xd::hv_copied_bytes.fetch_add(size_bytes,
                                           std::memory_order_relaxed);
    }
    // Its buffer now holds the newer output, so keep one entry, at the back -
    // copy out order is what decides overlapping ranges.
    std::erase_if(memexport_staged_, [key](const MemexportStagedRange& staged) {
      return staged.key == key;
    });
    memexport_staged_.push_back({key, base_bytes, size_bytes, 0});
    // The fence and coherency waits are driven by the page marks. Staged output
    // is awaited from either stage, as only a wait copies it before frame end.
    MarkMemexportPagesWritten(base_bytes, size_bytes,
                              IsMemexportAwaited(true, true));
  }
}

void VulkanCommandProcessor::FlushMemexportStagingReadback() {
  if (memexport_staged_.empty()) {
    return;
  }
  // Staged output is about to reach guest RAM, so no fence need await it.
  memexport_fence_pending_ = false;
  memexport_await_pending_ = false;
  // Staging copies are recorded in the submission of the export they copy.
  AwaitMemexportSubmission(memexport_last_submission_);
  if (GetCompletedSubmission() < memexport_last_submission_) {
    XELOGE(
        "VulkanCommandProcessor: Failed to complete the submission for "
        "memexport staging readback");
    memexport_staged_.clear();
    return;
  }
  for (const MemexportStagedRange& staged : memexport_staged_) {
    ReadbackStagingSlot* slot = FindReadbackStagingSlot(staged.key);
    if (slot == nullptr) {
      continue;
    }
    // The guest may have decommitted the range since the draw that staged it.
    uint32_t length = WritableGuestRangeLength(staged.address, staged.length);
    if (!length) {
      continue;
    }
    const ReadbackStagingBuffer& staging = slot->buffer;
    InvalidateReadbackStaging(staging);
    ReadbackStagingToGuestRam(staging, staged.offset, staged.address, length);
  }
  memexport_staged_.clear();
}

bool VulkanCommandProcessor::EnsureMemexportRangeInDeviceBuffer(
    uint32_t base_bytes, uint32_t size_bytes, bool whole_range) {
  // Readers of the device buffer need memexport output copied across from
  // host_buffer_ (guest RAM), where it actually lives. Doing it on the GPU
  // keeps it ordered against the writes that produced it, which a CPU read
  // cannot be.
  if (!cvars::memexport_enable ||
      shared_memory_host_and_edram_descriptor_set_ == VK_NULL_HANDLE ||
      !GatherMemexportCopyRuns(base_bytes, size_bytes, whole_range)) {
    return false;
  }
  // The barriers span the runs.
  base_bytes = memexport_copy_runs_.front().first;
  size_bytes = memexport_copy_runs_.back().first +
               memexport_copy_runs_.back().second - base_bytes;
  VkBuffer host_buffer = shared_memory_->host_buffer();
  VkBuffer device_buffer = shared_memory_->buffer();
  if (host_buffer == VK_NULL_HANDLE) {
    return false;
  }

  const VkPipelineStageFlags read_stages =
      VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | guest_shader_pipeline_stages_ |
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
  const VkAccessFlags read_access = VK_ACCESS_INDEX_READ_BIT |
                                    VK_ACCESS_SHADER_READ_BIT |
                                    VK_ACCESS_TRANSFER_READ_BIT;

  // Order the writes on host_buffer_ before the transfer read (the producers
  // may have run several draws ago, so barrier host_buffer_ explicitly rather
  // than relying on Use's last-usage tracking), and prior device-buffer reads
  // before the transfer write into it. Resolves write host_buffer_ by transfer,
  // not just memexport shaders, so both source masks are needed.
  shared_memory_->Use(VulkanSharedMemory::Usage::kRead);
  PushBufferMemoryBarrier(
      host_buffer, VkDeviceSize(base_bytes), VkDeviceSize(size_bytes),
      guest_shader_pipeline_stages_ | VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
      VK_ACCESS_TRANSFER_READ_BIT);
  PushBufferMemoryBarrier(device_buffer, VkDeviceSize(base_bytes),
                          VkDeviceSize(size_bytes), read_stages,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, read_access,
                          VK_ACCESS_TRANSFER_WRITE_BIT);
  SubmitBarriers(true);

  memexport_copy_regions_.clear();
  for (const auto& run : memexport_copy_runs_) {
    VkBufferCopy& copy_region = memexport_copy_regions_.emplace_back();
    copy_region.srcOffset = run.first;
    copy_region.dstOffset = run.first;
    copy_region.size = run.second;
  }
  deferred_command_buffer_.CmdVkCopyBuffer(
      host_buffer, device_buffer, uint32_t(memexport_copy_regions_.size()),
      memexport_copy_regions_.data());

  // Make the copied data visible to the following read.
  PushBufferMemoryBarrier(device_buffer, VkDeviceSize(base_bytes),
                          VkDeviceSize(size_bytes),
                          VK_PIPELINE_STAGE_TRANSFER_BIT, read_stages,
                          VK_ACCESS_TRANSFER_WRITE_BIT, read_access);
  return true;
}

void VulkanCommandProcessor::ResolveReadCallbackThunk(
    void* context, uint32_t physical_address, uint32_t length,
    Memory::PhysicalAccess access) {
  auto command_processor = static_cast<VulkanCommandProcessor*>(context);
  switch (access) {
    case Memory::PhysicalAccess::kRead:
      command_processor->MarkResolvePagesRead(physical_address, length);
      break;
    case Memory::PhysicalAccess::kWrite:
      command_processor->PrepareResolvePagesForWrite(physical_address, length);
      break;
    case Memory::PhysicalAccess::kDiscard:
      command_processor->DiscardResolvePages(physical_address, length);
      break;
  }
}

// Downscales a scaled resolve's output into resolve_downscale_buffer_, made
// readable by transfers, inside a debug marker scope the caller closes.
bool VulkanCommandProcessor::DownscaleScaledResolve(
    uint32_t written_address, const ScaledResolveReadbackInfo& scaled_info) {
  uint32_t pixel_size_log2 = scaled_info.pixel_size_log2;
  uint32_t tile_count = scaled_info.tile_count;
  uint32_t readback_length = scaled_info.readback_length;
  uint32_t scale_x = scaled_info.scale_x;
  uint32_t scale_y = scaled_info.scale_y;
  uint64_t scaled_start = scaled_info.scaled_start;
  uint64_t scaled_readback_length = scaled_info.scaled_readback_length;

  // Get scaled resolve buffer (works for both sparse and simple buffer modes)
  VkBuffer scaled_buffer = texture_cache_->GetCurrentScaledResolveBuffer();
  if (scaled_buffer == VK_NULL_HANDLE) {
    XELOGE("VulkanCommandProcessor: No scaled resolve buffer available");
    return false;
  }

  // Calculate offset within the buffer using the buffer's base address.
  // GetCurrentScaledResolveBufferBaseOffset() returns:
  // - For sparse buffers: buffer_index << 30 (same as D3D12's 1GB chunks)
  // - For simple buffers: the buffer's range_start_scaled
  uint64_t buffer_base =
      texture_cache_->GetCurrentScaledResolveBufferBaseOffset();
  if (scaled_start < buffer_base) {
    XELOGE(
        "VulkanCommandProcessor: Scaled address {} is before buffer start {}",
        scaled_start, buffer_base);
    return false;
  }
  uint64_t source_offset = scaled_start - buffer_base;

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  // Ensure intermediate buffer for GPU downscaling is large enough
  uint32_t downscale_buffer_size = AlignReadbackBufferSize(readback_length);
  if (downscale_buffer_size > resolve_downscale_buffer_size_) {
    // Clean up old buffer
    if (resolve_downscale_buffer_ != VK_NULL_HANDLE) {
      if (!AwaitAllQueueOperationsCompletion()) {
        XELOGE(
            "VulkanCommandProcessor: Failed to wait for GPU before "
            "destroying old downscale buffer");
        return false;
      }
      dfn.vkDestroyBuffer(device, resolve_downscale_buffer_, nullptr);
      dfn.vkFreeMemory(device, resolve_downscale_buffer_memory_, nullptr);
      resolve_downscale_buffer_ = VK_NULL_HANDLE;
      resolve_downscale_buffer_memory_ = VK_NULL_HANDLE;
      resolve_downscale_buffer_size_ = 0;
    }

    VkBufferCreateInfo buffer_info = {};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = downscale_buffer_size;
    buffer_info.usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (dfn.vkCreateBuffer(device, &buffer_info, nullptr,
                           &resolve_downscale_buffer_) != VK_SUCCESS) {
      XELOGE("VulkanCommandProcessor: Failed to create {} MB downscale buffer",
             downscale_buffer_size >> 20);
      return false;
    }

    VkMemoryRequirements memory_requirements;
    dfn.vkGetBufferMemoryRequirements(device, resolve_downscale_buffer_,
                                      &memory_requirements);

    const uint32_t memory_type_index = ui::vulkan::util::ChooseMemoryType(
        vulkan_device->memory_types(), memory_requirements.memoryTypeBits,
        ui::vulkan::util::MemoryPurpose::kDeviceLocal);

    if (memory_type_index == UINT32_MAX) {
      XELOGE(
          "VulkanCommandProcessor: Failed to find memory type for downscale "
          "buffer");
      dfn.vkDestroyBuffer(device, resolve_downscale_buffer_, nullptr);
      resolve_downscale_buffer_ = VK_NULL_HANDLE;
      return false;
    }

    VkMemoryAllocateInfo memory_info = {};
    memory_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    memory_info.allocationSize = memory_requirements.size;
    memory_info.memoryTypeIndex = memory_type_index;

    if (dfn.vkAllocateMemory(device, &memory_info, nullptr,
                             &resolve_downscale_buffer_memory_) != VK_SUCCESS) {
      XELOGE(
          "VulkanCommandProcessor: Failed to allocate downscale buffer "
          "memory");
      dfn.vkDestroyBuffer(device, resolve_downscale_buffer_, nullptr);
      resolve_downscale_buffer_ = VK_NULL_HANDLE;
      return false;
    }

    if (dfn.vkBindBufferMemory(device, resolve_downscale_buffer_,
                               resolve_downscale_buffer_memory_,
                               0) != VK_SUCCESS) {
      XELOGE("VulkanCommandProcessor: Failed to bind downscale buffer memory");
      dfn.vkFreeMemory(device, resolve_downscale_buffer_memory_, nullptr);
      dfn.vkDestroyBuffer(device, resolve_downscale_buffer_, nullptr);
      resolve_downscale_buffer_ = VK_NULL_HANDLE;
      resolve_downscale_buffer_memory_ = VK_NULL_HANDLE;
      return false;
    }

    resolve_downscale_buffer_size_ = downscale_buffer_size;
  }

  // Allocate descriptor set for source and destination buffers.
  // Uses pool chain to avoid mid-frame GPU stalls on pool exhaustion.
  VkDescriptorSet descriptor_set =
      resolve_downscale_descriptor_pool_chain_->Allocate(
          GetCurrentSubmission());
  if (descriptor_set == VK_NULL_HANDLE) {
    XELOGE(
        "VulkanCommandProcessor: Failed to allocate resolve downscale "
        "descriptor set from pool chain");
    return false;
  }

  // Ensure submission is open
  if (!BeginSubmission(true)) {
    XELOGE(
        "VulkanCommandProcessor: Failed to begin submission for scaled "
        "resolve readback");
    return false;
  }

  // Update descriptor set with buffer bindings
  // Bind source buffer at offset 0 to avoid alignment issues - offset is
  // passed via push constants and applied in the shader
  std::array<VkDescriptorBufferInfo, 2> buffer_infos;
  buffer_infos[0].buffer = scaled_buffer;
  buffer_infos[0].offset = 0;
  buffer_infos[0].range = VK_WHOLE_SIZE;
  // Destination buffer (intermediate device-local buffer)
  buffer_infos[1].buffer = resolve_downscale_buffer_;
  buffer_infos[1].offset = 0;
  buffer_infos[1].range = readback_length;

  std::array<VkWriteDescriptorSet, 2> descriptor_writes;
  descriptor_writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  descriptor_writes[0].pNext = nullptr;
  descriptor_writes[0].dstSet = descriptor_set;
  descriptor_writes[0].dstBinding = 0;
  descriptor_writes[0].dstArrayElement = 0;
  descriptor_writes[0].descriptorCount = 1;
  descriptor_writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  descriptor_writes[0].pImageInfo = nullptr;
  descriptor_writes[0].pBufferInfo = &buffer_infos[0];
  descriptor_writes[0].pTexelBufferView = nullptr;

  descriptor_writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  descriptor_writes[1].pNext = nullptr;
  descriptor_writes[1].dstSet = descriptor_set;
  descriptor_writes[1].dstBinding = 1;
  descriptor_writes[1].dstArrayElement = 0;
  descriptor_writes[1].descriptorCount = 1;
  descriptor_writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  descriptor_writes[1].pImageInfo = nullptr;
  descriptor_writes[1].pBufferInfo = &buffer_infos[1];
  descriptor_writes[1].pTexelBufferView = nullptr;

  dfn.vkUpdateDescriptorSets(device, uint32_t(descriptor_writes.size()),
                             descriptor_writes.data(), 0, nullptr);

  // End any active render pass and submit barriers
  SubmitBarriers(true);

  // Barrier for source buffer - ensure resolve copy compute shader writes
  // are complete before readback compute shader reads. And the copy out of the
  // previous downscale before this one overwrites it.
  VkBufferMemoryBarrier pre_dispatch_barriers[2] = {};
  pre_dispatch_barriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
  pre_dispatch_barriers[0].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  pre_dispatch_barriers[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  pre_dispatch_barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  pre_dispatch_barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  pre_dispatch_barriers[0].buffer = scaled_buffer;
  pre_dispatch_barriers[0].offset = 0;
  pre_dispatch_barriers[0].size = VK_WHOLE_SIZE;
  pre_dispatch_barriers[1].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
  pre_dispatch_barriers[1].srcAccessMask = 0;
  pre_dispatch_barriers[1].dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  pre_dispatch_barriers[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  pre_dispatch_barriers[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  pre_dispatch_barriers[1].buffer = resolve_downscale_buffer_;
  pre_dispatch_barriers[1].offset = 0;
  pre_dispatch_barriers[1].size = readback_length;
  deferred_command_buffer_.CmdVkPipelineBarrier(
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 2,
      pre_dispatch_barriers, 0, nullptr);

  PushDebugMarker("Resolve Downscale: 0x%08X, %u bytes -> %u bytes",
                  written_address, uint32_t(scaled_readback_length),
                  readback_length);

  // Bind compute pipeline
  BindExternalComputePipeline(resolve_downscale_pipeline_);

  // Push constants
  ResolveDownscaleConstants constants;
  constants.scale_x = scale_x;
  constants.scale_y = scale_y;
  constants.pixel_size_log2 = pixel_size_log2;
  constants.tile_count = tile_count;
  constants.source_offset_bytes = static_cast<uint32_t>(source_offset);
  // Optionally sample from center of scaled block instead of top-left.
  constants.half_pixel_offset = (cvars::readback_resolve_half_pixel_offset &&
                                 (scale_x > 1 || scale_y > 1))
                                    ? 1
                                    : 0;
  deferred_command_buffer_.CmdVkPushConstants(
      resolve_downscale_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
      sizeof(constants), &constants);

  // Bind descriptor set
  deferred_command_buffer_.CmdVkBindDescriptorSets(
      VK_PIPELINE_BIND_POINT_COMPUTE, resolve_downscale_pipeline_layout_, 0, 1,
      &descriptor_set, 0, nullptr);

  // Dispatch compute shader - one thread group per 32x32 tile
  ++submission_in_progress_.dispatch_count;
  deferred_command_buffer_.CmdVkDispatch(tile_count, 1, 1);

  // Downscale compute-write -> transfer-read.
  VkBufferMemoryBarrier downscale_barrier = {};
  downscale_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
  downscale_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  downscale_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  downscale_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  downscale_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  downscale_barrier.buffer = resolve_downscale_buffer_;
  downscale_barrier.offset = 0;
  downscale_barrier.size = readback_length;
  deferred_command_buffer_.CmdVkPipelineBarrier(
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
      0, nullptr, 1, &downscale_barrier, 0, nullptr);
  return true;
}

// Writes a scaled resolve's output, downscaled, into the shared memory buffer,
// where a native resolve would have written it, so it can be read back like
// one. The resolve has already marked the range as written by the GPU.
bool VulkanCommandProcessor::MirrorScaledResolveToSharedMemory(
    uint32_t written_address, uint32_t written_length,
    reg::RB_COPY_DEST_INFO copy_dest_info, uint32_t& mirrored_length_out) {
  if (resolve_downscale_pipeline_ == VK_NULL_HANDLE) {
    return false;
  }
  ScaledResolveReadbackInfo scaled_info;
  if (!GetScaledResolveReadbackInfo(written_address, written_length,
                                    copy_dest_info, scaled_info)) {
    return false;
  }
  // Only for the memory backing the range, the pages are already valid.
  if (!shared_memory_->RequestRange(written_address,
                                    scaled_info.readback_length)) {
    return false;
  }
  if (!DownscaleScaledResolve(written_address, scaled_info)) {
    return false;
  }
  shared_memory_->Use(
      VulkanSharedMemory::Usage::kTransferDestination,
      std::make_pair(written_address, scaled_info.readback_length));
  SubmitBarriers(true);
  VkBufferCopy copy_region = {};
  copy_region.srcOffset = 0;
  copy_region.dstOffset = written_address;
  copy_region.size = scaled_info.readback_length;
  deferred_command_buffer_.CmdVkCopyBuffer(
      resolve_downscale_buffer_, shared_memory_->buffer(), 1, &copy_region);
  PopDebugMarker();
  texture_cache_->MarkScaledResolveMirrored(written_address,
                                            scaled_info.readback_length);
  mirrored_length_out = scaled_info.readback_length;
  return true;
}

#if XE_PLATFORM_PS5
// XPS360 3m: small resolves staged, then copied into guest RAM complete.
namespace {
int64_t Xps360ArNowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
}  // namespace

bool VulkanCommandProcessor::Xps360ArWants(uint32_t extent_length) const {
  return cvars::ps5_auto_readback && cvars::ps5_resolve_to_texture &&
         !xps360_ar_ring_failed_ && shared_memory_ &&
         shared_memory_->is_zero_copy() && extent_length &&
         cvars::ps5_auto_readback_max_kb &&
         extent_length <= uint64_t(cvars::ps5_auto_readback_max_kb) * 1024u;
}

bool VulkanCommandProcessor::Xps360ArStage(uint32_t dest_base,
                                           uint32_t extent_start,
                                           uint32_t extent_length,
                                           VkBuffer& buffer_out,
                                           uint32_t& offset_out,
                                           uint32_t& range_out,
                                           uint32_t rect_bytes) {  // XPS360 7g
  xps360_ar_open_ = false;
  if (!Xps360ArWants(extent_length) || extent_start < dest_base) {
    return false;
  }
  const uint32_t range = extent_start - dest_base + extent_length;
  if (range > kXps360ArRingSize / 4) {
    return false;
  }
  if (xps360_ar_ring_.buffer == VK_NULL_HANDLE) {
    const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
    const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
    if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
            vulkan_device, kXps360ArRingSize,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,  // XPS360 7g prefill dst
            ui::vulkan::util::MemoryPurpose::kReadback, xps360_ar_ring_.buffer,
            xps360_ar_ring_.memory, &xps360_ar_ring_.memory_type,
            &xps360_ar_ring_.memory_size) ||
        dfn.vkMapMemory(vulkan_device->device(), xps360_ar_ring_.memory, 0,
                        VK_WHOLE_SIZE, 0,
                        &xps360_ar_ring_.mapped) != VK_SUCCESS) {
      XELOGE("XPS360 3m: no {} KB staging ring, auto readback off",
             kXps360ArRingSize >> 10);
      DestroyReadbackStagingBuffer(xps360_ar_ring_);
      xps360_ar_ring_failed_ = true;
      return false;
    }
    XELOGI("XPS360 3m: auto readback on, {} KB ring, resolves <= {} KB",
           kXps360ArRingSize >> 10, cvars::ps5_auto_readback_max_kb);
  }
  const uint32_t align = uint32_t(std::max<VkDeviceSize>(
      GetVulkanDevice()->properties().minStorageBufferOffsetAlignment, 256));
  const uint32_t size = xe::align(range, align);
  uint32_t offset = UINT32_MAX;
  {
    std::lock_guard<std::mutex> lock(xps360_ar_mutex_);
    if (xps360_ar_entries_.empty()) {
      offset = 0;
    } else {
      // Used: [tail, head) around the ring; head == tail = full.
      const uint32_t tail = xps360_ar_entries_.front().slot_offset;
      const uint32_t head = xps360_ar_head_;
      if (head > tail) {
        if (head + size <= kXps360ArRingSize) {
          offset = head;
        } else if (size <= tail) {
          offset = 0;
        }
      } else if (head < tail && head + size <= tail) {
        offset = head;
      }
    }
    if (offset == UINT32_MAX) {
      ++xps360_ar_stats_.full;
      return false;
    }
  }
  xps360_ar_open_ = true;
  Xps360ArEntry& e = xps360_ar_open_entry_;
  e = {};
  e.address = extent_start;
  e.length = extent_length;
  e.slot_offset = offset;
  e.slot_size = size;
  e.data_offset = offset + (extent_start - dest_base);
  // XPS360 7g prefill: the rectangle covers only part of the extent - the
  // slot's extent starts as guest RAM (after every earlier GPU write), the
  // copy shader writes the rectangle over it, so the copy back keeps the
  // bytes around the rectangle. The slot's previous user has completed (an
  // entry leaves the ring only after its submission).
  if (cvars::ps5_partial_resolve_prefill && rect_bytes < extent_length) {
    shared_memory_->Use(VulkanSharedMemory::Usage::kRead);
    SubmitBarriers(true);
    VkBufferCopy region;
    region.srcOffset = extent_start;
    region.dstOffset = e.data_offset;
    region.size = extent_length;
    deferred_command_buffer_.CmdVkCopyBuffer(
        shared_memory_->buffer(), xps360_ar_ring_.buffer, 1, &region);
    PushBufferMemoryBarrier(
        xps360_ar_ring_.buffer, e.data_offset, extent_length,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, false);
    SubmitBarriers(true);
    ++xps360_7g_prefills_;
    xps360_7g_prefill_bytes_ += extent_length;
    if (xps360_7g_prefills_ <= 16 || !(xps360_7g_prefills_ & 4095)) {
      XELOGI("XPS360 7g partial resolve prefill engaged: reason resolve "
             "rectangle {} bytes covers only part of its {} byte destination "
             "range {:08X} (base {:08X}) - the bytes around it are kept from "
             "guest RAM; {} so far",
             rect_bytes, extent_length, extent_start, dest_base,
             xps360_7g_prefills_);
    }
    const uint64_t now = xe::Clock::QueryHostTickCount();
    if (now - xps360_7g_line_ticks_ >=
        10 * xe::Clock::QueryHostTickFrequency()) {
      xps360_7g_line_ticks_ = now;
      XELOGI("XPS360 7g partial resolve prefill: {} so far, {:.1f} MB",
             xps360_7g_prefills_,
             double(xps360_7g_prefill_bytes_) / (1024.0 * 1024.0));
    }
  }
  buffer_out = xps360_ar_ring_.buffer;
  offset_out = offset;
  range_out = range;
  return true;
}

void VulkanCommandProcessor::Xps360ArCommit(bool dispatched,
                                            bool textures_current) {
  if (!xps360_ar_open_) {
    return;
  }
  xps360_ar_open_ = false;
  if (!dispatched) {
    return;  // nothing recorded, the slot stays free
  }
  Xps360ArEntry e = xps360_ar_open_entry_;
  e.submission = GetCurrentSubmission();
  e.staged_ns = Xps360ArNowNs();
  e.gpu_copy = !textures_current;
  PushBufferMemoryBarrier(
      xps360_ar_ring_.buffer, e.slot_offset, e.slot_size,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
      VK_ACCESS_SHADER_WRITE_BIT,
      VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT,
      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, false);
  if (e.gpu_copy) {
    // No texture holds it: later draws load it from guest RAM, so it goes
    // there on the GPU timeline, as without 3m.
    shared_memory_->Use(VulkanSharedMemory::Usage::kTransferDestination,
                        std::make_pair(e.address, e.length));
    SubmitBarriers(true);
    VkBufferCopy region;
    region.srcOffset = e.data_offset;
    region.dstOffset = e.address;
    region.size = e.length;
    deferred_command_buffer_.CmdVkCopyBuffer(
        xps360_ar_ring_.buffer, shared_memory_->buffer(), 1, &region);
  } else {
    SubmitBarriers(true);
    xps360_ar_last_staged_ = true;
    // XPS360 6t snap: what guest RAM holds before the copy lands; a block that
    // differs at retire was written by the CPU after the resolve.
    if (cvars::ps5_ar_safe_copy) {
      if (!xps360_ar_snap_) {
        xps360_ar_snap_ = std::make_unique<uint8_t[]>(kXps360ArRingSize);
      }
      std::memcpy(xps360_ar_snap_.get() + e.data_offset,
                  memory_->TranslatePhysical<const uint8_t*>(e.address),
                  e.length);
      e.snapped = true;
    }
  }
  std::lock_guard<std::mutex> lock(xps360_ar_mutex_);
  if (e.gpu_copy) {
    ++xps360_ar_stats_.gpu_fallbacks;
  }
  xps360_ar_entries_.push_back(e);
  xps360_ar_head_ = e.slot_offset + e.slot_size;
}

// After every resolve: one that wrote guest RAM directly (big, 3d missed, 3m
// off) makes older staged results under it stale - drop them.
void VulkanCommandProcessor::Xps360ArAfterResolve(uint32_t address,
                                                  uint32_t length) {
  const bool staged = xps360_ar_last_staged_;
  xps360_ar_last_staged_ = false;
  if (staged || !length) {
    return;
  }
  std::lock_guard<std::mutex> lock(xps360_ar_mutex_);
  for (Xps360ArEntry& e : xps360_ar_entries_) {
    if (!e.gpu_copy && !e.cancelled && address < e.address + e.length &&
        e.address < address + length) {
      e.cancelled = true;
      ++xps360_ar_stats_.cancelled;
    }
  }
}

void VulkanCommandProcessor::Xps360ArRetire(bool all) {
  if (xps360_ar_ring_.buffer == VK_NULL_HANDLE) {
    return;
  }
  const uint64_t completed = GetCompletedSubmission();
  const int64_t now_ns = Xps360ArNowNs();
  std::unique_lock<std::mutex> lock(xps360_ar_mutex_);  // XPS360 6t unique
  bool invalidated = false;
  Xps360ArStats& st = xps360_ar_stats_;
  while (!xps360_ar_entries_.empty()) {
    const Xps360ArEntry& e = xps360_ar_entries_.front();
    if (!all && e.submission > completed) {
      break;
    }
    if (!e.gpu_copy && !e.cancelled) {
      if (!invalidated) {
        ui::vulkan::util::InvalidateMappedMemoryRange(
            GetVulkanDevice(), xps360_ar_ring_.memory,
            xps360_ar_ring_.memory_type, 0, xps360_ar_ring_.memory_size);
        invalidated = true;
      }
      // physical_membase_: the view the GPU imports, never write-protected
      // (SetPhysicalAliasSkipHostProtect), so no watch fires - the textures
      // 3d made current stay current.
      // XPS360 6t copy: skip blocks the CPU wrote since the resolve, keep
      // later staged snapshots of these bytes in step, fire texture watches
      // if a texture loaded the old bytes while this was pending.
      uint8_t* const xps360_dst = memory_->TranslatePhysical<uint8_t*>(e.address);
      const uint8_t* const xps360_src =
          static_cast<const uint8_t*>(xps360_ar_ring_.mapped) + e.data_offset;
      bool xps360_fire = e.xps360_fire;
      if (e.snapped && xps360_ar_snap_) {
        const uint8_t* const xps360_snap = xps360_ar_snap_.get() + e.data_offset;
        for (uint32_t o = 0; o < e.length; o += 256) {
          const uint32_t n = std::min<uint32_t>(256, e.length - o);
          if (std::memcmp(xps360_dst + o, xps360_snap + o, n)) {
            xps360_ar_kept_.fetch_add(1, std::memory_order_relaxed);
            xps360_fire = true;
          } else {
            std::memcpy(xps360_dst + o, xps360_src + o, n);
          }
        }
        for (Xps360ArEntry& later : xps360_ar_entries_) {
          if (&later == &e || !later.snapped || later.gpu_copy ||
              later.cancelled || later.address >= e.address + e.length ||
              e.address >= later.address + later.length) {
            continue;
          }
          const uint32_t a = std::max(e.address, later.address);
          const uint32_t b =
              std::min(e.address + e.length, later.address + later.length);
          std::memcpy(xps360_ar_snap_.get() + later.data_offset +
                          (a - later.address),
                      xps360_dst + (a - e.address), b - a);
        }
      } else {
        std::memcpy(xps360_dst, xps360_src, e.length);
      }
      if (xps360_fire) {
        xps360_ar_fire_.emplace_back(e.address, e.length);
      }
      ++st.copies;
      st.bytes += e.length;
      st.max_delay_ns = std::max(st.max_delay_ns, now_ns - e.staged_ns);
      st.max_behind = std::max<uint64_t>(
          st.max_behind, GetCurrentSubmission() - e.submission);
    }
    xps360_ar_entries_.pop_front();
  }
  if (!xps360_ar_fire_.empty()) {  // XPS360 6t fire after the copies
    // Outside xps360_ar_mutex_: FireWatches takes the global lock.
    std::vector<std::pair<uint32_t, uint32_t>> xps360_fire_now;
    xps360_fire_now.swap(xps360_ar_fire_);
    lock.unlock();
    for (const auto& r : xps360_fire_now) {
      shared_memory_->Xps360FireWatches(r.first, r.second);
      xps360_ar_fired_.fetch_add(1, std::memory_order_relaxed);
    }
    lock.lock();
  }
  if (!st.window_start_ns) {
    st.window_start_ns = now_ns;
  } else if (now_ns - st.window_start_ns >= 2000000000) {
    const double seconds = double(now_ns - st.window_start_ns) * 1e-9;
    if (st.copies || st.gpu_fallbacks || st.full || st.cancelled) {
      XELOGI(
          "XPS360 3m auto readback: {:.0f} copies/s, {:.1f} KB/s, max delay "
          "{:.2f} ms ({} submissions), gpu fallbacks {:.0f}/s, ring full "
          "{:.0f}/s, dropped {:.0f}/s, pending {}",
          double(st.copies) / seconds,
          double(st.bytes) / 1024.0 / seconds,
          double(st.max_delay_ns) * 1e-6, st.max_behind,
          double(st.gpu_fallbacks) / seconds, double(st.full) / seconds,
          double(st.cancelled) / seconds, xps360_ar_entries_.size());
    }
    st = Xps360ArStats();
    st.window_start_ns = now_ns;
  }
}

void VulkanCommandProcessor::Xps360ArShutdown() {
  xps360_ar_open_ = false;
  Xps360ArRetire(true);  // every queue operation has completed
  DestroyReadbackStagingBuffer(xps360_ar_ring_);
}

// XPS360 6t NoteLoad: a texture loading guest RAM a pending 3m copy will
// replace gets the old bytes; the copy fires its watch once it lands.
void VulkanCommandProcessor::Xps360ArNoteLoad(uint32_t base,
                                              uint32_t base_size,
                                              uint32_t mips,
                                              uint32_t mips_size) {
  if (!cvars::ps5_ar_safe_copy || xps360_ar_ring_.buffer == VK_NULL_HANDLE) {
    return;
  }
  std::lock_guard<std::mutex> lock(xps360_ar_mutex_);
  for (Xps360ArEntry& e : xps360_ar_entries_) {
    if (e.gpu_copy || e.cancelled) {
      continue;
    }
    if ((base_size && base < e.address + e.length &&
         e.address < base + base_size) ||
        (mips_size && mips < e.address + e.length &&
         e.address < mips + mips_size)) {
      e.xps360_fire = true;
    }
  }
}

// XPS360 6t auto read watch: see patch section 6t. GPU thread, IssueCopy.
void VulkanCommandProcessor::Xps360AutoReadWatch(uint32_t address,
                                                 uint32_t length) {
  Xps360RwStats& st = xps360_rw_stats_;
  ++st.resolves;
  xps360_6t_probe_write_wait_ = cvars::ps5_read_watch_probe_write_wait;
  const uint64_t key = MakeReadbackResolveKey(address, length);
  const bool read_before = TakeResolveRead(key);
  const bool read_recently = ResolveReadRecently(key, read_before);
  if (xps360_rw_probes_.size() >= 8192) {
    xps360_rw_probes_.clear();
  }
  auto probe_it = xps360_rw_probes_.find(key);
  if (probe_it == xps360_rw_probes_.end()) {
    probe_it = xps360_rw_probes_.emplace(key, Xps360RwProbe()).first;
    probe_it->second.first_frame = resolve_frame_index_;
  }
  Xps360RwProbe& probe = probe_it->second;
  if (read_before && !probe.learned_logged) {
    probe.learned_logged = true;
    ++st.learned_new;
    static uint32_t learned_logs = 0;
    if (learned_logs < 64) {
      ++learned_logs;
      XELOGI("XPS360 6t learned: resolve {:08X} {} KB is read by the CPU "
             "(armed from now on while it is read)",
             address, (length + 1023) >> 10);
    }
  }
  bool arm = read_recently;
  const bool probe_arm =
      !arm && (resolve_frame_index_ - probe.first_frame <
                   cvars::ps5_read_watch_new_frames ||
               (cvars::ps5_read_watch_probe_frames &&
                resolve_frame_index_ - probe.last_arm_frame >=
                    cvars::ps5_read_watch_probe_frames));
  arm = arm || probe_arm;
  if (arm && !IsResolveDestinationResident(address, length)) {
    arm = false;
    ++st.not_resident;
  }
  if (arm) {
    ++probe.arms;
    probe.last_arm_frame = resolve_frame_index_;
    NoteResolveForReadback(address, length, false);
    if (probe_arm) {
      std::lock_guard<std::mutex> lock(resolve_read_mutex_);
      auto it = resolve_owners_.find(key);
      if (it != resolve_owners_.end()) {
        it->second.xps360_probe = true;
      }
      ++st.armed_probe;
    } else {
      ++st.armed_read;
    }
  } else {
    // Passive: owns its pages, not armed. A CPU read through an older arm
    // still teaches the key and waits for this resolve; nothing else waits.
    ++st.passive;
    SetResolvePageOwner(address, length, key);
    std::lock_guard<std::mutex> lock(resolve_read_mutex_);
    if (resolve_owners_.size() >= kMaxResolveOwners) {
      PruneResolveOwners();
    }
    ResolveOwner& owner = resolve_owners_[key];
    owner.address = address;
    owner.length = length;
    owner.submission = GetCurrentSubmission();
    owner.frame = resolve_frame_index_;
    owner.copyable = true;
    owner.in_guest_ram = false;
    owner.rearm_pending = false;
    owner.clip_first_page = false;
    owner.clip_last_page = false;
    owner.xps360_probe = true;
    owner.xps360_passive = true;
  }
  const int64_t now_ns = Xps360ArNowNs();
  if (!st.window_start_ns) {
    st.window_start_ns = now_ns;
  } else if (now_ns - st.window_start_ns >= 2000000000) {
    const double s = double(now_ns - st.window_start_ns) * 1e-9;
    size_t learned_keys = 0;
    for (const auto& p : xps360_rw_probes_) {
      learned_keys += p.second.learned_logged ? 1 : 0;
    }
    XELOGI(
        "XPS360 6t read watch: {:.0f} resolves/s, armed {:.1f}/s read + "
        "{:.1f}/s probe, passive {:.0f}/s, waits {:.1f}/s, probe writes not "
        "waited {:.1f}/s, keys {} ({} learned, {} new), 3m blocks kept "
        "{:.1f}/s, fired {:.1f}/s",
        double(st.resolves) / s, double(st.armed_read) / s,
        double(st.armed_probe) / s, double(st.passive) / s,
        double(xps360_6t_waits_.exchange(0, std::memory_order_relaxed)) / s,
        double(xps360_6t_write_skips_.exchange(0, std::memory_order_relaxed)) /
            s,
        xps360_rw_probes_.size(), learned_keys, st.learned_new,
        double(xps360_ar_kept_.exchange(0, std::memory_order_relaxed)) / s,
        double(xps360_ar_fired_.exchange(0, std::memory_order_relaxed)) / s);
    st = Xps360RwStats();
    st.window_start_ns = now_ns;
  }
}
#endif  // XPS360 3m

#if XE_PLATFORM_PS5
// XPS360 7p: render-to-texture targets (see vulkan_command_processor.h).
static inline uint32_t Xps360RttPageSlot(uint32_t page) {
  return (page * 2654435761u) >> 22;  // 1024 slots
}
// A surface by its registers (EDRAM base incl. bit 11, depth, pitch, MSAA):
// the same at the resolve and at the draws, window offset not applied.
static inline uint32_t Xps360RttKey(const RegisterFile& regs, uint32_t base,
                                    bool depth) {
  const auto si = regs.Get<reg::RB_SURFACE_INFO>();
  return 0x80000000u | (base & 0xFFFu) | (uint32_t(depth) << 12) |
         ((si.surface_pitch & 0x3FFFu) << 13) |
         (uint32_t(si.msaa_samples) << 27);
}
void VulkanCommandProcessor::Xps360RttNoteResolve(uint32_t address,
                                                  uint32_t length) {
  if (!length) {
    return;
  }
  const RegisterFile& regs = *register_file_;
  const auto cc = regs.Get<reg::RB_COPY_CONTROL>();
  const bool depth = cc.copy_src_select >= xenos::kMaxColorRenderTargets;
  const uint32_t base =
      depth ? regs.Get<reg::RB_DEPTH_INFO>().value
            : regs.Get<reg::RB_COLOR_INFO>(
                      reg::RB_COLOR_INFO::rt_register_indices
                          [cc.copy_src_select & 3])
                  .value;
  const uint32_t page = (address & 0x1FFFFFFFu) >> 12;
  Xps360RttDest& d = xps360_7p_dest_[Xps360RttPageSlot(page)];
  d.page = page;
  d.target = Xps360RttKey(regs, base, depth);
  d.frame = frame_current_;
}
bool VulkanCommandProcessor::Xps360RttDrawTarget(
    uint32_t normalized_color_mask, bool depth_used) {
  const RegisterFile& regs = *register_file_;
  for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
    if ((normalized_color_mask >> (4 * i)) & 0xFu) {
      const uint32_t base =
          regs.Get<reg::RB_COLOR_INFO>(
                  reg::RB_COLOR_INFO::rt_register_indices[i])
              .value;
      if (Xps360RttIsTarget(Xps360RttKey(regs, base, false))) return true;
    }
  }
  return depth_used &&
         Xps360RttIsTarget(
             Xps360RttKey(regs, regs.Get<reg::RB_DEPTH_INFO>().value, true));
}
bool VulkanCommandProcessor::Xps360RttIsTarget(uint32_t target) const {
  if (!target || !xps360_7p_target_count_) {
    return false;
  }
  uint32_t i = (target * 2654435761u) >> 25;  // 128 slots
  for (uint32_t n = 0; n < 128; ++n, i = (i + 1) & 127) {
    if (xps360_7p_targets_[i] == target) return true;
    if (!xps360_7p_targets_[i]) return false;
  }
  return false;
}
void VulkanCommandProcessor::Xps360RttNoteTextures(uint32_t used_texture_mask) {
  const RegisterFile& regs = *register_file_;
  uint32_t mask = used_texture_mask;
  while (mask) {
    const uint32_t fc = uint32_t(std::countr_zero(mask));
    mask &= mask - 1;
    const uint32_t* f =
        &regs.values[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + fc * 6];
    if ((f[0] & 3u) != uint32_t(xenos::FetchConstantType::kTexture)) {
      continue;
    }
    const uint32_t page = (f[1] >> 12) & 0x1FFFFu;
    const Xps360RttDest& d = xps360_7p_dest_[Xps360RttPageSlot(page)];
    // A kept picture: sampled 8+ frames after its last resolve.
    if (d.page != page || !d.target || frame_current_ < d.frame + 8 ||
        Xps360RttIsTarget(d.target)) {
      continue;
    }
    if (xps360_7p_target_count_ >= 96) {
      continue;  // table full (keeps probing short)
    }
    uint32_t i = (d.target * 2654435761u) >> 25;
    while (xps360_7p_targets_[i]) i = (i + 1) & 127;
    xps360_7p_targets_[i] = d.target;
    ++xps360_7p_target_count_;
    if (++xps360_7p_logged_ <= 64) {
      XELOGI("XPS360 7p render-to-texture target learned: {} at EDRAM base "
             "{} tiles, pitch {} px, MSAA {} (kept picture {:08X}, resolved "
             "at frame {}, read by texture fetch constant {} at frame {}); "
             "its draws now wait for their real pipeline; {} targets",
             ((d.target >> 12) & 1u) ? "depth" : "color", d.target & 0xFFFu,
             (d.target >> 13) & 0x3FFFu, 1u << ((d.target >> 27) & 3u),
             page << 12, d.frame, fc, frame_current_, xps360_7p_target_count_);
    }
  }
}
#endif

bool VulkanCommandProcessor::IssueCopy() {
  xps360_gpt::Scope xps360_gpt_fn(xps360_gpt::kResolve);  // XPS360 gpt fn resolve
  xps360_fsx::OpMeter xps360_fsx_copy_op(130);  // XPS360 fsx copy
#if XE_PLATFORM_PS5
  xps360_split::Bump(xps360_split::kResolves);  // XPS360 3i step 0
#endif
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  if (!BeginSubmission(true)) {
    return false;
  }

  // Push debug marker for resolve operation.
  if (debug_markers_enabled_) {
    PushDebugMarker("IssueCopy (Resolve)");
  }
  if (xps360_h4::rec) {  // XPS360 h4 label resolve
    deferred_command_buffer_.CmdXps360H4(
        2, (*register_file_)[XE_GPU_REG_RB_COPY_DEST_BASE], 0, 0);
  }

  uint32_t written_address, written_length;
  reg::RB_COPY_DEST_INFO copy_dest_info;
  bool is_scaled;
  if (!render_target_cache_->Resolve(*memory_, *shared_memory_, *texture_cache_,
                                     written_address, written_length,
                                     &copy_dest_info, &is_scaled)) {
    if (debug_markers_enabled_) {
      PopDebugMarker();
    }
    return false;
  }
  ++submission_in_progress_.resolve_count;
#if XE_PLATFORM_PS5
  const bool xps360_6t_staged = xps360_ar_last_staged_;  // XPS360 6t staged
  if (cvars::ps5_rtt_real_pipeline) {  // XPS360 7p resolve
    Xps360RttNoteResolve(written_address, written_length);
  }
  Xps360ArAfterResolve(written_address, written_length);  // XPS360 3m
  if (cvars::ps5_blue_detect) {  // XPS360 bf note
    const auto& rf = *register_file_;
    xps360_bf::Res& r = xps360_bf::ring[xps360_bf::pos++ & 31];
    const uint64_t dr = xps360_stats::draws.load(std::memory_order_relaxed);
    r.frame = frame_current_;
    r.draws = dr - xps360_bf::last_draws;
    xps360_bf::last_draws = dr;
    r.addr = written_address;
    r.len = written_length;
    r.ctl = rf[XE_GPU_REG_RB_COPY_CONTROL];
    r.dinfo = rf[XE_GPU_REG_RB_COPY_DEST_INFO];
    r.dpitch = rf[XE_GPU_REG_RB_COPY_DEST_PITCH];
    r.surf = rf[XE_GPU_REG_RB_SURFACE_INFO];
    r.ci[0] = rf[XE_GPU_REG_RB_COLOR_INFO];
    r.ci[1] = rf[XE_GPU_REG_RB_COLOR1_INFO];
    r.ci[2] = rf[XE_GPU_REG_RB_COLOR2_INFO];
    r.ci[3] = rf[XE_GPU_REG_RB_COLOR3_INFO];
    r.di = rf[XE_GPU_REG_RB_DEPTH_INFO];
    r.clr = rf[XE_GPU_REG_RB_COLOR_CLEAR];
    r.clrlo = rf[XE_GPU_REG_RB_COLOR_CLEAR_LO];
  }
  {
    // XPS360 7g stand-ins: a resolve after uber or skipped draws (diagnostic).
    const uint64_t uber = g_xps360_uber_draw_count - xps360_7g_uber_seen_;
    const uint64_t skips = xps360_5n_incomplete - xps360_7g_skips_seen_;
    xps360_7g_uber_seen_ = g_xps360_uber_draw_count;
    xps360_7g_skips_seen_ = xps360_5n_incomplete;
    // XPS360 7g once: a destination not resolved in the last 120 frames
    // (a one-time render-to-texture pass, e.g. a menu background snapshot).
    bool once = false;
    if (cvars::ps5_rtt_standin_log && written_length) {
      Xps360OnceSlot& slot =
          xps360_7g_once_[((written_address >> 12) * 2654435761u) >> 23];
      once = slot.address != written_address ||
             frame_current_ - slot.frame > 120;
      slot.address = written_address;
      slot.frame = frame_current_;
      if (once && !uber && !skips && written_length >= (64u << 10) &&
          ++xps360_7g_once_logged_ <= 64) {
        XELOGI("XPS360 7g one-time resolve: {:08X} +{} KB (format {}), no "
               "stand-in or skipped draw before it; frame {}",
               written_address, written_length >> 10,
               uint32_t(copy_dest_info.copy_dest_format), frame_current_);
      }
    }
    if (cvars::ps5_rtt_standin_log && (uber || skips) && written_length) {
      ++xps360_7g_standin_logged_;
      if (xps360_7g_standin_logged_ <= 32 ||
          !(xps360_7g_standin_logged_ & 1023)) {
        XELOGI("XPS360 7g resolve after stand-ins: resolve to {:08X} +{} KB "
               "(format {}, {}) follows {} uber and {} skipped draws since "
               "the previous resolve; frame {}; {} so far",
               written_address, written_length >> 10,
               uint32_t(copy_dest_info.copy_dest_format),
               once ? "one-time destination" : "recurring destination", uber,
               skips, frame_current_, xps360_7g_standin_logged_);
      }
    }
  }
#endif

  // The resolve wrote the device buffer. Drop any stale memexport marks so the
  // output isn't overwritten with guest RAM by a later texture load.
  ClearMemexportPages(written_address, written_length);

#if XE_PLATFORM_PS5
  xps360_stats::NoteResolve(written_address, written_length);  // XPS360 2x
  ++xps360_resolve_counter_;  // XPS360 2z
  // XPS360 2w: the next guest signal waits for this small resolve to finish.
  if (cvars::ps5_small_resolve_sync && cvars::shared_memory_zero_copy &&
      written_length > 0 &&
      written_length <= cvars::ps5_readback_max_kb * 1024u) {
    xps360_small_resolve_submission_ = GetCurrentSubmission();
    xps360_stats::Add(xps360_stats::small_resolves, 1);
  }
#endif
#if XE_PLATFORM_PS5
  // XPS360 8a (mirror): a scaled resolve lands only in the scaled buffer; one
  // the CPU may read also goes to guest RAM at 1x (GPU-ordered, in place
  // under zero-copy, as an unscaled resolve does).
  if (is_scaled && written_length > 0 && cvars::ps5_8a_scaled_mirror &&
      !IsReadbackResolveEnabled() && shared_memory_->is_zero_copy()) {
    static uint64_t xps360_8a_mirrored = 0, xps360_8a_failed = 0;
    bool want = cvars::ps5_auto_readback_max_kb &&
                written_length <=
                    uint64_t(cvars::ps5_auto_readback_max_kb) * 1024u;
    bool learned = false;
    if (!want) {
      auto it = xps360_rw_probes_.find(
          MakeReadbackResolveKey(written_address, written_length));
      learned = it != xps360_rw_probes_.end() && it->second.learned_logged;
      want = learned;
    }
    uint32_t mirrored_length = 0;
    if (want && MirrorScaledResolveToSharedMemory(
                    written_address, written_length, copy_dest_info,
                    mirrored_length)) {
      ++xps360_8a_mirrored;
      if (xps360_8a_mirrored <= 8 || !(xps360_8a_mirrored & 8191)) {
        XELOGI("XPS360 8a scaled resolve mirrored to guest RAM: {:08X} {} KB "
               "({}); {} so far",
               written_address, (mirrored_length + 1023) >> 10,
               learned ? "the CPU reads it (6t learned)" : "small",
               xps360_8a_mirrored);
      }
      is_scaled = false;
      written_length = mirrored_length;
    } else if (want && ++xps360_8a_failed <= 8) {
      XELOGW("XPS360 8a: scaled resolve {:08X} {} KB could not be mirrored to "
             "guest RAM (the CPU sees the old contents)",
             written_address, (written_length + 1023) >> 10);
    }
  }
#endif
  if (IsReadbackResolveEnabled() && written_length > 0 &&
#if XE_PLATFORM_PS5
      // XPS360 1u: big resolves aren't read back by games.
      (!cvars::ps5_readback_max_kb ||
       written_length <= cvars::ps5_readback_max_kb * 1024u) &&
#endif
      IsResolveDestinationResident(written_address, written_length)) {
    // A CPU access copies the output into guest RAM out of the shared memory
    // buffer, so scaled output has to be there too. With zero-copy that buffer
    // is guest RAM, where native resolves land in place as well.
    if (is_scaled) {
      uint32_t mirrored_length;
      if (MirrorScaledResolveToSharedMemory(written_address, written_length,
                                            copy_dest_info, mirrored_length)) {
        is_scaled = false;
        written_length = mirrored_length;
      }
    }
    NoteResolveForReadback(written_address, written_length, is_scaled);
  }
#if XE_PLATFORM_PS5
  // XPS360 6t auto: zero-copy without the per-game watch; 3m's staged
  // resolves land through 3m.
  else if (cvars::ps5_auto_read_watch && written_length > 0 &&
           (!is_scaled || cvars::ps5_8a_scaled_mirror) &&  // XPS360 8a learn
           !xps360_6t_staged && !IsReadbackResolveEnabled() &&
           shared_memory_->is_zero_copy()) {
    Xps360AutoReadWatch(written_address, written_length);
  }
#endif

  // Pop debug marker for resolve operation.
  if (debug_markers_enabled_) {
    PopDebugMarker();
  }

  SubmitRequestedResolve();

  return true;
}

void VulkanCommandProcessor::EnsureQueryResources() {
  // VIZ surveys need the pool even when ZPD reports are faked.
  if ((zpd_mode_ == ZPDMode::kFake && !cvars::occlusion_query_viz) ||
      !host_query_pool_) {
    return;
  }

  bool can_recreate =
      zpd_current_report_.handle == kInvalidReportHandle &&
      !active_segment_.segment_active && active_query_index_ == UINT32_MAX &&
      !active_query_is_fsi_ && !host_query_pool_->has_pending_resolve_batch() &&
      query_resolves_in_flight_.empty();

  bool fsi_path = render_target_cache_ &&
                  render_target_cache_->GetPath() ==
                      RenderTargetCache::Path::kPixelShaderInterlock;
  zpd_fsi_path_ = fsi_path;

  // Hybrid queries need the counter too.
  if (host_query_pool_->EnsureInitialized(GetVulkanDevice(), kQueryPoolCapacity,
                                          can_recreate,
                                          fsi_path || zpd_hybrid_supported_) &&
      host_query_pool_->counter_initialized()) {
    VkBuffer counter_buffer = host_query_pool_->counter_buffer();
    VkDeviceSize counter_range =
        XenosZPDReport::kCounterSizeBytes * host_query_pool_->capacity();
    if (zpd_counter_descriptor_buffer_ != counter_buffer ||
        zpd_counter_descriptor_range_ != counter_range) {
      VkDescriptorBufferInfo counter_descriptor_buffer_info;
      counter_descriptor_buffer_info.buffer = counter_buffer;
      counter_descriptor_buffer_info.offset = 0;
      counter_descriptor_buffer_info.range = counter_range;

      // Mirror binding 1 to the host-imported routing set too, so a routed
      // draw reads the same counter.
      VkWriteDescriptorSet counter_descriptor_writes[2];
      uint32_t counter_descriptor_write_count = 0;
      for (VkDescriptorSet set :
           {shared_memory_and_edram_descriptor_set_,
            shared_memory_host_and_edram_descriptor_set_}) {
        if (set == VK_NULL_HANDLE) {
          continue;
        }
        VkWriteDescriptorSet& counter_descriptor_write =
            counter_descriptor_writes[counter_descriptor_write_count++];
        counter_descriptor_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        counter_descriptor_write.pNext = nullptr;
        counter_descriptor_write.dstSet = set;
        counter_descriptor_write.dstBinding = 1;
        counter_descriptor_write.dstArrayElement = 0;
        counter_descriptor_write.descriptorCount = 1;
        counter_descriptor_write.descriptorType =
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        counter_descriptor_write.pImageInfo = nullptr;
        counter_descriptor_write.pBufferInfo = &counter_descriptor_buffer_info;
        counter_descriptor_write.pTexelBufferView = nullptr;
      }

      const ui::vulkan::VulkanDevice::Functions& dfn =
          GetVulkanDevice()->functions();
      dfn.vkUpdateDescriptorSets(GetVulkanDevice()->device(),
                                 counter_descriptor_write_count,
                                 counter_descriptor_writes, 0, nullptr);

      zpd_counter_descriptor_buffer_ = counter_buffer;
      zpd_counter_descriptor_range_ = counter_range;
    }
  } else if (fsi_path && !IsQueryPoolReady()) {
    XELOGW(
        "ZPD/Vulkan: Counter resources unavailable; keeping counter "
        "index sentinel active");
  }
  zpd_counter_index_force_update_ = true;
}

bool VulkanCommandProcessor::IsQueryPoolReady() const {
  if (!host_query_pool_ || !host_query_pool_->fbo_initialized()) {
    return false;
  }
  if (!zpd_fsi_path_) {
    return true;
  }
  VkDeviceSize counter_range =
      XenosZPDReport::kCounterSizeBytes * host_query_pool_->capacity();
  return host_query_pool_->counter_initialized() &&
         zpd_counter_descriptor_buffer_ == host_query_pool_->counter_buffer() &&
         zpd_counter_descriptor_range_ == counter_range;
}

bool VulkanCommandProcessor::CanOpenQuery() const {
  if (!submission_open_) {
    return false;
  }
  return (render_target_cache_ &&
          render_target_cache_->GetPath() ==
              RenderTargetCache::Path::kPixelShaderInterlock) ||
         in_render_pass_;
}

CommandProcessor::QueryOpenResult VulkanCommandProcessor::OpenQuery(
    bool can_close_submission) {
  bool use_fsi_path = zpd_fsi_path_ && host_query_pool_->counter_initialized();

  if (!BeginSubmission(true)) {
    return QueryOpenResult::kFailed;
  }

  if (!use_fsi_path && !in_render_pass_) {
    return QueryOpenResult::kDeferred;
  }

  // Strict mode can't guess, so wait for the oldest in-flight resolve to hand
  // a slot back. If it's still in the open submission, flip submissions once,
  // reentering the render pass, and try again.
  bool retried_after_submission_flip = false;
  while (true) {
    bool is_pool_exhausted = !host_query_pool_->has_free_indices();

    if (is_pool_exhausted) {
      PumpQueryResolves();
      is_pool_exhausted = !host_query_pool_->has_free_indices();
    }

    if (is_pool_exhausted && zpd_mode_ != ZPDMode::kStrict) {
      return QueryOpenResult::kPoolExhausted;
    }

    uint64_t wait_for = 0;
    if (is_pool_exhausted && !query_resolves_in_flight_.empty()) {
      wait_for = query_resolves_in_flight_.front().submission;
    }

    if (wait_for == 0) {
      break;
    }

    if (submission_open_ && wait_for == GetCurrentSubmission()) {
      if (retried_after_submission_flip || !can_close_submission) {
        return QueryOpenResult::kDeferred;
      }

      VkRenderPass saved_render_pass = VK_NULL_HANDLE;
      const VulkanRenderTargetCache::Framebuffer* saved_framebuffer = nullptr;
      if (in_render_pass_) {
        saved_render_pass = current_render_pass_;
        saved_framebuffer = current_framebuffer_;
        EndRenderPass();
      }
#if XE_PLATFORM_PS5
      xps360_end_reason_ =  // XPS360 4h (reason: query pool)
          ui::vulkan::VulkanDevice::Queue::kXps360SrcQuery;
#endif
      if (!EndSubmission(false)) {
        return QueryOpenResult::kFailed;
      }
      if (!BeginSubmission(true)) {
        return QueryOpenResult::kFailed;
      }

      if (saved_framebuffer) {
        // The pass entry won't try to open a segment while this is opening.
        SubmitBarriersAndEnterRenderTargetCacheRenderPass(saved_render_pass,
                                                          saved_framebuffer);
        if (!in_render_pass_) {
          return QueryOpenResult::kDeferred;
        }
      }

      retried_after_submission_flip = true;
      continue;
    }

    uint64_t completed_submission = GetCompletedSubmission();
    if (wait_for > completed_submission) {
      if (cvars::occlusion_query_log) {
        XELOGI("ZPD: Stall awaiting submission={} completed_before={}",
               wait_for, completed_submission);
      }
      completion_timeline_.AwaitSubmissionAndUpdateCompleted(wait_for);
      PumpQueryResolves();
    }

    break;
  }

  if (!use_fsi_path && !in_render_pass_) {
    return QueryOpenResult::kDeferred;
  }

  if (!host_query_pool_->AcquireQueryIndex(active_query_index_,
                                           active_query_generation_)) {
    return QueryOpenResult::kFailed;
  }

  active_query_is_fsi_ = use_fsi_path;
  active_segment_.hybrid = !use_fsi_path && zpd_hybrid_supported_ &&
                           active_segment_.count_total &&
                           host_query_pool_->counter_initialized();

  // FSI queries don't use Vulkan occlusion queries at all.
  // While the segment is open, the translated pixel shader accumulates depth/
  // stencil outcomes into one counter slot selected via zpd_counter_index.
  // Clear the slot here if it's still dirty so a recycled index never inherits
  // old counts.
  if (active_query_is_fsi_) {
    if (host_query_pool_->IsCounterDirty(active_query_index_)) {
      if (in_render_pass_) {
        VkRenderPass saved_render_pass = current_render_pass_;
        const VulkanRenderTargetCache::Framebuffer* saved_framebuffer =
            current_framebuffer_;
        EndRenderPass();
        host_query_pool_->ClearCounter(deferred_command_buffer_,
                                       active_query_index_);
        SubmitBarriersAndEnterRenderTargetCacheRenderPass(saved_render_pass,
                                                          saved_framebuffer);
      } else {
        host_query_pool_->ClearCounter(deferred_command_buffer_,
                                       active_query_index_);
      }
    }
    zpd_counter_index_force_update_ = true;
    return QueryOpenResult::kOpened;
  }

  if (active_segment_.hybrid) {
    // Dirty slots are cleared in bulk before the next render pass begins, so
    // wait for that rather than splitting this one.
    if (host_query_pool_->IsCounterDirty(active_query_index_)) {
      host_query_pool_->ReleaseQueryIndex(active_query_index_,
                                          active_query_generation_);
      active_query_index_ = UINT32_MAX;
      active_query_generation_ = 0;
      active_segment_.hybrid = false;
      return QueryOpenResult::kDeferred;
    }
    zpd_counter_index_force_update_ = true;
  }

  host_query_pool_->BeginQuery(deferred_command_buffer_, active_query_index_,
                               /*precise=*/active_segment_.report);
  return QueryOpenResult::kOpened;
}

bool VulkanCommandProcessor::CloseQuery(ReportHandle report_handle,
                                        const VIZQueryHandle& viz,
                                        uint64_t& out_submission) {
  if (!active_query_is_fsi_ && !in_render_pass_) {
    XELOGW("ZPD: Split segment requested outside render pass");
    return false;
  }

  if (active_query_is_fsi_) {
    host_query_pool_->QueueQueryResolve(active_query_index_, true);
  } else {
    host_query_pool_->EndQuery(deferred_command_buffer_, active_query_index_);
    host_query_pool_->QueueQueryResolve(active_query_index_, false);
    if (active_segment_.hybrid) {
      host_query_pool_->QueueQueryResolve(active_query_index_, true);
    }
  }

  if (viz.generation != kInvalidVIZGeneration) {
    if (CanArmVIZPredicate(viz.id, viz.generation) &&
        EnsureVIZPredicateBuffer()) {
      // The copy into the ID's predicate waits for a pass boundary, or for a
      // consumer draw that can't. A newer survey on the same ID replaces the
      // queued copy, so the older generation can't be consumed.
      PendingVIZCopy* queued = nullptr;
      for (PendingVIZCopy& copy : viz_pending_copies_) {
        if (copy.id == viz.id) {
          queued = &copy;
          break;
        }
      }
      if (!queued) {
        queued = &viz_pending_copies_.emplace_back();
        queued->id = viz.id;
      }
      queued->query_index = active_query_index_;
      queued->fsi = active_query_is_fsi_;
      ArmVIZPredicate(viz.id, viz.generation);
    } else {
      BlockVIZPredicate(viz.id, viz.generation);
    }
  }

  PendingQueryResolve resolve;
  resolve.submission = GetCurrentSubmission();
  resolve.query_index = active_query_index_;
  resolve.query_generation = active_query_generation_;
  resolve.scale_area = GetZPDScaleArea();
  resolve.fsi = active_query_is_fsi_;
  resolve.hybrid = active_segment_.hybrid;
  resolve.report_handle = report_handle;
  resolve.viz = viz;
  query_resolves_in_flight_.push_back(resolve);

  out_submission = resolve.submission;

  active_query_index_ = UINT32_MAX;
  active_query_generation_ = 0;
  if (active_query_is_fsi_ || active_segment_.hybrid) {
    zpd_counter_index_force_update_ = true;
  }
  active_query_is_fsi_ = false;
  return true;
}

void VulkanCommandProcessor::PumpQueryResolves() {
  if (!host_query_pool_ || query_resolves_in_flight_.empty()) {
    return;
  }

  uint64_t completed = GetCompletedSubmission();
  if (query_resolves_in_flight_.front().submission > completed) {
    return;
  }

  // Invalidate CPU cache before reading results on non-coherent memory.
  host_query_pool_->InvalidateReadback();

  while (!query_resolves_in_flight_.empty() &&
         query_resolves_in_flight_.front().submission <= completed) {
    PendingQueryResolve resolve = query_resolves_in_flight_.front();
    query_resolves_in_flight_.pop_front();

    if (!host_query_pool_->GenerationMatches(resolve.query_index,
                                             resolve.query_generation)) {
      continue;
    }
    XenosZPDReport raw_counts = host_query_pool_->GetQueryReadbackValue(
        resolve.query_index, resolve.fsi, resolve.hybrid);
    if (cvars::occlusion_query_log) {
      XELOGI("ZPD/Vulkan: Resolved {} segment index={} z_pass={}",
             resolve.fsi ? "FSI" : (resolve.hybrid ? "hybrid" : "native"),
             resolve.query_index, raw_counts.z_pass);
    }
    host_query_pool_->ReleaseQueryIndex(resolve.query_index,
                                        resolve.query_generation);
    if (resolve.report_handle != kInvalidReportHandle) {
      OnZPDQueryResolved(resolve.report_handle, raw_counts, resolve.scale_area);
    }
    if (resolve.viz.generation != kInvalidVIZGeneration) {
      OnVIZQueryResolved(resolve.viz.id, resolve.viz.generation,
                         raw_counts.z_pass != 0);
    }
  }
}

bool VulkanCommandProcessor::AwaitQueryResolve(ReportHandle report_handle,
                                               uint64_t wait_for_submission) {
  assert_not_zero(wait_for_submission);

  // The resolve is still in the open submission.
  if (wait_for_submission >= GetCurrentSubmission()) {
    if (!submission_open_) {
      return false;
    }
    EndRenderPass();
#if XE_PLATFORM_PS5
    xps360_end_reason_ =  // XPS360 4h (reason: query await)
        ui::vulkan::VulkanDevice::Queue::kXps360SrcQuery;
#endif
    if (!EndSubmission(false)) {
      return false;
    }
  }

  if (wait_for_submission > GetCompletedSubmission()) {
    completion_timeline_.AwaitSubmissionAndUpdateCompleted(wait_for_submission);
  }

  PumpQueryResolves();

  const ZPDReport* report = FindZPDReport(report_handle);
  return !report || !report->pending_segments;
}

bool VulkanCommandProcessor::EnsureVIZPredicateBuffer() {
  if (viz_predicate_buffer_ != VK_NULL_HANDLE) {
    return true;
  }
  if (viz_predicate_buffer_failed_) {
    // Don't retry and relog on every close.
    return false;
  }

  const ui::vulkan::VulkanDevice* vulkan_device = GetVulkanDevice();
  if (!vulkan_device->properties().conditionalRendering) {
    return false;
  }

  if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
          vulkan_device, sizeof(uint32_t) * uint32_t(viz_queries_.size()),
          VK_BUFFER_USAGE_TRANSFER_DST_BIT |
              VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT,
          ui::vulkan::util::MemoryPurpose::kDeviceLocal, viz_predicate_buffer_,
          viz_predicate_buffer_memory_)) {
    XELOGE("VIZ/Vulkan: Failed to create the predicate buffer");
    viz_predicate_buffer_ = VK_NULL_HANDLE;
    viz_predicate_buffer_memory_ = VK_NULL_HANDLE;
    viz_predicate_buffer_failed_ = true;
    return false;
  }

  return true;
}

void VulkanCommandProcessor::RecordVIZPredicateCopies() {
  if (viz_pending_copies_.empty()) {
    return;
  }

  if (in_render_pass_) {
    // Copies aren't valid inside a render pass, so end it. The draw that
    // needed the predicate value enters its own pass afterwards. Ending the
    // pass records the copies.
    EndRenderPass();
    return;
  }

  bool counter_copies = false;
  for (const PendingVIZCopy& copy : viz_pending_copies_) {
    counter_copies |= copy.fsi;
  }

  const VkBuffer counter_buffer =
      counter_copies ? host_query_pool_->counter_buffer() : VK_NULL_HANDLE;
  // We might still be reading predicates, and earlier copies might still be
  // writing them. Both have to settle first.
  VkBufferMemoryBarrier barriers[2];
  barriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
  barriers[0].pNext = nullptr;
  barriers[0].srcAccessMask = VK_ACCESS_CONDITIONAL_RENDERING_READ_BIT_EXT |
                              VK_ACCESS_TRANSFER_WRITE_BIT;
  barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barriers[0].buffer = viz_predicate_buffer_;
  barriers[0].offset = 0;
  barriers[0].size = VK_WHOLE_SIZE;
  barriers[1] = barriers[0];
  barriers[1].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  barriers[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  barriers[1].buffer = counter_buffer;
  const VkPipelineStageFlags counter_stage_mask =
      counter_copies ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : 0;
  const uint32_t barrier_count = counter_copies ? 2 : 1;
  deferred_command_buffer_.CmdVkPipelineBarrier(
      VK_PIPELINE_STAGE_CONDITIONAL_RENDERING_BIT_EXT |
          VK_PIPELINE_STAGE_TRANSFER_BIT | counter_stage_mask,
      VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, barrier_count, barriers, 0,
      nullptr);

  // 32 bit results with the query wait folded into the copy. Non-zero draws.
  for (const PendingVIZCopy& copy : viz_pending_copies_) {
    const VkDeviceSize predicate_offset =
        VkDeviceSize(copy.id) * sizeof(uint32_t);
    if (copy.fsi) {
      VkBufferCopy region;
      region.srcOffset =
          VkDeviceSize(copy.query_index) * XenosZPDReport::kCounterSizeBytes +
          XenosZPDReport::kZPass * sizeof(uint32_t);
      region.dstOffset = predicate_offset;
      region.size = sizeof(uint32_t);
      deferred_command_buffer_.CmdVkCopyBuffer(
          counter_buffer, viz_predicate_buffer_, 1, &region);
      continue;
    }
    deferred_command_buffer_.CmdVkCopyQueryPoolResults(
        host_query_pool_->query_pool(), copy.query_index, 1,
        viz_predicate_buffer_, predicate_offset, sizeof(uint32_t),
        VK_QUERY_RESULT_WAIT_BIT);
  }

  viz_pending_copies_.clear();

  // Make the values visible to conditional rendering.
  // Hand the counter back to the fragment shaders.
  barriers[0].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  barriers[0].dstAccessMask = VK_ACCESS_CONDITIONAL_RENDERING_READ_BIT_EXT;
  barriers[1].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  barriers[1].dstAccessMask =
      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  deferred_command_buffer_.CmdVkPipelineBarrier(
      VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_CONDITIONAL_RENDERING_BIT_EXT | counter_stage_mask, 0,
      0, nullptr, barrier_count, barriers, 0, nullptr);
}

VkBuffer VulkanCommandProcessor::BindVIZPredicate(VkDeviceSize& offset_out) {
  if (viz_predicate_buffer_ == VK_NULL_HANDLE || !IsVIZPredicateArmed()) {
    return VK_NULL_HANDLE;
  }

  for (const PendingVIZCopy& copy : viz_pending_copies_) {
    if (copy.id == viz_draw_predicate_.id) {
      // The value is still queued and this draw needs it, even at the cost of
      // splitting the pass. Everything queued rides the same split.
      RecordVIZPredicateCopies();
      break;
    }
  }

  offset_out = VkDeviceSize(viz_draw_predicate_.id) * sizeof(uint32_t);
  return viz_predicate_buffer_;
}

void VulkanCommandProcessor::AwaitVIZQueryResolve(
    uint64_t wait_for_submission) {
  if (wait_for_submission >= GetCurrentSubmission()) {
    return;
  }

  if (wait_for_submission > GetCompletedSubmission()) {
    completion_timeline_.AwaitSubmissionAndUpdateCompleted(wait_for_submission);
  }

  PumpQueryResolves();
}

void VulkanCommandProcessor::InitializeTrace() {
  CommandProcessor::InitializeTrace();

  if (!BeginSubmission(true)) {
    return;
  }
  bool render_target_cache_submitted =
      render_target_cache_->InitializeTraceSubmitDownloads();
  bool shared_memory_submitted =
      shared_memory_->InitializeTraceSubmitDownloads();
  if (!render_target_cache_submitted && !shared_memory_submitted) {
    return;
  }
  AwaitAllQueueOperationsCompletion();
  if (render_target_cache_submitted) {
    render_target_cache_->InitializeTraceCompleteDownloads();
  }
  if (shared_memory_submitted) {
    shared_memory_->InitializeTraceCompleteDownloads();
  }
}

bool VulkanCommandProcessor::DumpEdramSnapshotToFile(
    const std::filesystem::path& path) {
  if (!BeginSubmission(true)) {
    return false;
  }
  if (!render_target_cache_->InitializeTraceSubmitDownloads()) {
    return false;
  }
  AwaitAllQueueOperationsCompletion();
  return render_target_cache_->WriteEdramSnapshotToFile(path);
}

void VulkanCommandProcessor::LogRecentSubmissions(const char* context) {
  XELOGE(
      "VulkanCommandProcessor: recent submission history ({}) - oldest first, "
      "current in-progress last:",
      context);
  // Walk the ring starting from the oldest entry.
  for (size_t i = 0; i < kSubmissionHistorySize; ++i) {
    const SubmissionSummary& s =
        submission_history_[(submission_history_next_ + i) %
                            kSubmissionHistorySize];
    if (!s.submission_index) {
      continue;
    }
    XELOGE(
        "  sub {:>5} frame {:>5}: draws={} dispatches={} resolves={} "
        "VS={:016X} PS={:016X} RP=0x{:08X}",
        s.submission_index, s.frame_index, s.draw_count, s.dispatch_count,
        s.resolve_count, s.last_vs_hash, s.last_ps_hash,
        uint32_t(s.last_render_pass_key));
  }
  if (submission_open_) {
    const SubmissionSummary& s = submission_in_progress_;
    XELOGE(
        "  sub {:>5} frame {:>5} (in-progress): draws={} dispatches={} "
        "resolves={} VS={:016X} PS={:016X} RP=0x{:08X}",
        s.submission_index, s.frame_index, s.draw_count, s.dispatch_count,
        s.resolve_count, s.last_vs_hash, s.last_ps_hash,
        uint32_t(s.last_render_pass_key));
  }
}

void VulkanCommandProcessor::CheckSubmissionCompletionAndDeviceLoss(
    uint64_t await_submission) {
  xps360_gpt::Scope xps360_gpt_fn(xps360_gpt::kGpuWait);  // XPS360 gpt fn gpu
  // Only report once, no need to retry a wait that won't succeed anyway.
  if (device_lost_) {
    return;
  }

  if (await_submission >= GetCurrentSubmission()) {
    if (submission_open_) {
#if XE_PLATFORM_PS5
      xps360_end_reason_ =  // XPS360 4h (reason: await)
          ui::vulkan::VulkanDevice::Queue::kXps360SrcAwait;
#endif
      EndSubmission(false);
    }
    // A submission won't be ended if it hasn't been started, or if ending
    // has failed - clamp the index.
    await_submission = GetCurrentSubmission() - 1;
  }

  completion_timeline_.AwaitSubmissionAndUpdateCompleted(await_submission);

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();

  if (vulkan_device->IsLost()) {
    XELOGE(
        "VulkanCommandProcessor: device lost observed in submission-check - "
        "awaiting submission {}, current {}, completed {}, in-flight {}, "
        "frame {} (frame_open: {}, submission_open: {})",
        await_submission, GetCurrentSubmission(), GetCompletedSubmission(),
        command_buffers_submitted_.size(), frame_current_, frame_open_,
        submission_open_);
    LogRecentSubmissions("submission-check");
    device_lost_ = true;
    graphics_system_->OnHostGpuLossFromAnyThread(true);
    return;
  }

  const uint64_t completed_submission = GetCompletedSubmission();

  // Reclaim semaphores.
  while (!submissions_in_flight_semaphores_.empty()) {
    const auto& semaphore_submission =
        submissions_in_flight_semaphores_.front();
    if (semaphore_submission.first > completed_submission) {
      break;
    }
    semaphores_free_.push_back(semaphore_submission.second);
    submissions_in_flight_semaphores_.pop_front();
  }

  // Reclaim command pools.
  while (!command_buffers_submitted_.empty()) {
    const auto& command_buffer_pair = command_buffers_submitted_.front();
    if (command_buffer_pair.first > completed_submission) {
      break;
    }
    command_buffers_writable_.push_back(command_buffer_pair.second);
    command_buffers_submitted_.pop_front();
  }

  shared_memory_->CompletedSubmissionUpdated();

  primitive_processor_->CompletedSubmissionUpdated();

  render_target_cache_->CompletedSubmissionUpdated();

  texture_cache_->CompletedSubmissionUpdated(completed_submission);
#if XE_PLATFORM_PS5
  Xps360ArRetire(false);  // XPS360 3m
#endif

  // Reclaim descriptor pools that the GPU has finished using.
  if (resolve_downscale_descriptor_pool_chain_) {
    resolve_downscale_descriptor_pool_chain_->Reclaim(completed_submission);
  }

  PumpQueryResolves();
  PumpPendingRetire();

  // Destroy objects scheduled for destruction.
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  while (!destroy_framebuffers_.empty()) {
    const auto& destroy_pair = destroy_framebuffers_.front();
    if (destroy_pair.first > completed_submission) {
      break;
    }
    dfn.vkDestroyFramebuffer(device, destroy_pair.second, nullptr);
    destroy_framebuffers_.pop_front();
  }
  while (!destroy_buffers_.empty()) {
    const auto& destroy_pair = destroy_buffers_.front();
    if (destroy_pair.first > completed_submission) {
      break;
    }
    dfn.vkDestroyBuffer(device, destroy_pair.second, nullptr);
    destroy_buffers_.pop_front();
  }
  while (!destroy_image_views_.empty()) {
    const auto& destroy_pair = destroy_image_views_.front();
    if (destroy_pair.first > completed_submission) {
      break;
    }
    dfn.vkDestroyImageView(device, destroy_pair.second, nullptr);
    destroy_image_views_.pop_front();
  }
  while (!destroy_images_.empty()) {
    const auto& destroy_pair = destroy_images_.front();
    if (destroy_pair.first > completed_submission) {
      break;
    }
    dfn.vkDestroyImage(device, destroy_pair.second, nullptr);
    destroy_images_.pop_front();
  }
  while (!destroy_memory_.empty()) {
    const auto& destroy_pair = destroy_memory_.front();
    if (destroy_pair.first > completed_submission) {
      break;
    }
    dfn.vkFreeMemory(device, destroy_pair.second, nullptr);
    destroy_memory_.pop_front();
  }
}

bool VulkanCommandProcessor::BeginSubmission(bool is_guest_command) {
  xps360_gpt::Scope xps360_gpt_fn(xps360_gpt::kSubmit);  // XPS360 gpt fn begin
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  if (device_lost_) {
    return false;
  }

  bool is_opening_frame = is_guest_command && !frame_open_;
  if (submission_open_ && !is_opening_frame) {
    return true;
  }

  // Check the fence - needed for all kinds of submissions (to reclaim transient
  // resources early) and specifically for frames (not to queue too many), and
  // await the availability of the current frame. Also check whether the device
  // is still available, and whether the await was successful.
  uint64_t await_submission =
      is_opening_frame
          ? closed_frame_submissions_[frame_current_ % kMaxFramesInFlight]
          : 0;
  CheckSubmissionCompletionAndDeviceLoss(await_submission);
  const uint64_t completed_submission = GetCompletedSubmission();
  if (device_lost_ || completed_submission < await_submission) {
    return false;
  }

  if (is_opening_frame) {
    // Update the completed frame index, also obtaining the actual completed
    // frame number (since the CPU may be actually less than 3 frames behind)
    // before reclaiming resources tracked with the frame number.
    frame_completed_ = std::max(frame_current_, uint64_t(kMaxFramesInFlight)) -
                       kMaxFramesInFlight;
    for (uint64_t frame = frame_completed_ + 1; frame < frame_current_;
         ++frame) {
      if (closed_frame_submissions_[frame % kMaxFramesInFlight] >
          completed_submission) {
        break;
      }
      frame_completed_ = frame;
    }
  }

  if (!submission_open_) {
#if XE_PLATFORM_PS5
    // XPS360 ds2 begin sync: the reclaims below free what stage 2 used.
    Xps360Ds2Sync(xps360_ds2::kReasonBegin);
    Xps360Ds2Reclaim();
#endif
    submission_open_ = true;

    submission_in_progress_ = SubmissionSummary{};
    submission_in_progress_.submission_index = GetCurrentSubmission();
    submission_in_progress_.frame_index = frame_current_;

    // Start a new deferred command buffer - will submit it to the real one in
    // the end of the submission.
    deferred_command_buffer_.Reset();
    if (shared_memory_) {  // XPS360 xd2 p-open
      shared_memory_->Xps360OnSubmissionOpened();
    }

    // Reset cached state of the command buffer.
    dynamic_viewport_update_needed_ = true;
    dynamic_scissor_update_needed_ = true;
    dynamic_depth_bias_update_needed_ = true;
    dynamic_blend_constants_update_needed_ = true;
    dynamic_stencil_compare_mask_front_update_needed_ = true;
    dynamic_stencil_compare_mask_back_update_needed_ = true;
    dynamic_stencil_write_mask_front_update_needed_ = true;
    dynamic_stencil_write_mask_back_update_needed_ = true;
    dynamic_stencil_reference_front_update_needed_ = true;
    dynamic_stencil_reference_back_update_needed_ = true;
    current_render_pass_ = VK_NULL_HANDLE;
    current_framebuffer_ = nullptr;
    in_render_pass_ = false;
    current_guest_graphics_pipeline_ = VK_NULL_HANDLE;
    current_external_graphics_pipeline_ = VK_NULL_HANDLE;
    current_external_compute_pipeline_ = VK_NULL_HANDLE;
    current_guest_graphics_pipeline_layout_ = nullptr;
    current_graphics_descriptor_sets_bound_up_to_date_ = 0;

    primitive_processor_->BeginSubmission();

    texture_cache_->BeginSubmission(GetCurrentSubmission());
  }

  if (is_opening_frame) {
    frame_open_ = true;

    // Log guest ZPD report stats every 100 frames.
    if (GetZPDMode() != ZPDMode::kFake && cvars::occlusion_query_log &&
        host_query_pool_ && host_query_pool_->capacity() &&
        frame_current_ - zpd_stats_.last_log_frame >= 100) {
      XELOGI(
          "Occlusion Query Stats (last 100 frames): "
          "ReportsQueued={}, ReportsRetired={}, SegBegun={}, SegEnded={}, "
          "PoolExhausted={}, Failed={}, SpeculativeCorrections={}, "
          "RetiresAbandoned={}",
          zpd_stats_.reports_queued, zpd_stats_.reports_retired,
          zpd_stats_.segments_begun, zpd_stats_.segments_ended,
          zpd_stats_.pool_exhausted, zpd_stats_.failed,
          zpd_stats_.speculative_corrections, zpd_stats_.retires_abandoned);

      zpd_stats_.Reset(frame_current_);
    }

    // Reset bindings that depend on transient data.
    std::memset(current_float_constant_map_vertex_, 0,
                sizeof(current_float_constant_map_vertex_));
    std::memset(current_float_constant_map_pixel_, 0,
                sizeof(current_float_constant_map_pixel_));
    std::memset(current_graphics_descriptor_sets_, 0,
                sizeof(current_graphics_descriptor_sets_));
    current_constant_buffers_up_to_date_ = 0;
    current_graphics_descriptor_sets_
        [SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram] =
            shared_memory_and_edram_descriptor_set_;
    current_graphics_descriptor_set_values_up_to_date_ =
        UINT32_C(1)
        << SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram;

    // Reclaim pool pages - no need to do this every small submission since some
    // may be reused.
    // FIXME(Triang3l): This will result in a memory leak if the guest is not
    // presenting.
    uniform_buffer_pool_->Reclaim(frame_completed_);
    while (!single_transient_descriptors_used_.empty()) {
      const UsedSingleTransientDescriptor& used_transient_descriptor =
          single_transient_descriptors_used_.front();
      if (used_transient_descriptor.frame > frame_completed_) {
        break;
      }
      single_transient_descriptors_free_[size_t(
                                             used_transient_descriptor.layout)]
          .push_back(used_transient_descriptor.set);
      single_transient_descriptors_used_.pop_front();
    }
    while (!constants_transient_descriptors_used_.empty()) {
      const std::pair<uint64_t, VkDescriptorSet>& used_transient_descriptor =
          constants_transient_descriptors_used_.front();
      if (used_transient_descriptor.first > frame_completed_) {
        break;
      }
      constants_transient_descriptors_free_.push_back(
          used_transient_descriptor.second);
      constants_transient_descriptors_used_.pop_front();
    }
    while (!texture_transient_descriptor_sets_used_.empty()) {
      const UsedTextureTransientDescriptorSet& used_transient_descriptor_set =
          texture_transient_descriptor_sets_used_.front();
      if (used_transient_descriptor_set.frame > frame_completed_) {
        break;
      }
#if XE_PLATFORM_PS5
      // XPS360 5g: free set back through the direct table.
      Xps360FreeSets(used_transient_descriptor_set.layout)
          .push_back(used_transient_descriptor_set.set);
#else
      auto it = texture_transient_descriptor_sets_free_.find(
          used_transient_descriptor_set.layout);
      if (it == texture_transient_descriptor_sets_free_.end()) {
        it =
            texture_transient_descriptor_sets_free_
                .emplace(
                    std::piecewise_construct,
                    std::forward_as_tuple(used_transient_descriptor_set.layout),
                    std::forward_as_tuple())
                .first;
      }
      it->second.push_back(used_transient_descriptor_set.set);
#endif
      texture_transient_descriptor_sets_used_.pop_front();
    }

    primitive_processor_->BeginFrame();

    texture_cache_->BeginFrame();

    render_target_cache_->AdvanceRenderTargetUseFrame();
  }

  return true;
}

void VulkanCommandProcessor::CreateGpuTimeQueryPool() {
  ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  if (!vulkan_device->properties().timestampPeriod) {
    XELOGW("Vulkan: no timestamp support, GPU busy time will not be reported");
    return;
  }
  VkQueryPoolCreateInfo pool_info = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  pool_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
  pool_info.queryCount = kGpuTimeQuerySubmissions * 2;
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  if (dfn.vkCreateQueryPool(vulkan_device->device(), &pool_info, nullptr,
                            &gpu_time_query_pool_) != VK_SUCCESS) {
    XELOGE("Vulkan: failed to create the GPU time query pool");
    gpu_time_query_pool_ = VK_NULL_HANDLE;
  }
}

void VulkanCommandProcessor::DestroyGpuTimeQueryPool() {
  if (gpu_time_query_pool_ == VK_NULL_HANDLE) {
    return;
  }
  ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  vulkan_device->functions().vkDestroyQueryPool(vulkan_device->device(),
                                                gpu_time_query_pool_, nullptr);
  gpu_time_query_pool_ = VK_NULL_HANDLE;
}

void VulkanCommandProcessor::CollectCompletedGpuTimeQueries() {
  if (gpu_time_query_pool_ == VK_NULL_HANDLE) {
    return;
  }
  ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const double period = vulkan_device->properties().timestampPeriod;
  const uint64_t completed = GetCompletedSubmission();
  for (uint32_t slot = 0; slot < kGpuTimeQuerySubmissions; ++slot) {
    uint64_t submission = gpu_time_query_submissions_[slot];
    if (!submission || submission > completed) {
      continue;
    }
    uint64_t timestamps[2] = {};
    if (dfn.vkGetQueryPoolResults(vulkan_device->device(), gpu_time_query_pool_,
                                  slot * 2, 2, sizeof(timestamps), timestamps,
                                  sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
        timestamps[1] > timestamps[0]) {
      gpu_time_total_ns_ += uint64_t((timestamps[1] - timestamps[0]) * period);
      xps360_stats::gpu_ns_total.store(gpu_time_total_ns_,
                                       std::memory_order_relaxed);  // XPS360 gset
    }
    gpu_time_query_submissions_[slot] = 0;
  }
}

#if XE_PLATFORM_PS5
// XPS360 2j: the GPU Submit thread.
void VulkanCommandProcessor::Xps360SubmitWait() {
  xps360_gpt::Scope xps360_gpt_fn(xps360_gpt::kSubmitWait);  // XPS360 gpt fn drain
  if (!xps360_submit_thread_.joinable()) {
    return;
  }
  std::unique_lock<std::mutex> lock(xps360_submit_mutex_);
  if (xps360_submit_queued_) {
    // XPS360 4h (drain lets held jobs go): none is held while a drain waits.
    xps360_submit_release_ = true;
    xps360_submit_cv_.notify_all();
    const uint64_t t0 = xps360_stats::Ticks();
    xps360_submit_cv_.wait(lock, [this] { return !xps360_submit_queued_; });
    xps360_submit_wait_ticks_ += xps360_stats::Ticks() - t0;
    xps360_submit_release_ = false;
  }
}

void VulkanCommandProcessor::Xps360SubmitDrain() {
  Xps360SubmitWait();
  if (xps360_resolve_end_pending_) {
    xps360_resolve_end_pending_ = false;
    // A resolve recorded since the handoff keeps its own flag.
    const bool unsubmitted_owner = resolve_unsubmitted_owner_;
    OnResolveSubmissionEnded();
    resolve_unsubmitted_owner_ = unsubmitted_owner;
  }
}

void VulkanCommandProcessor::Xps360SubmitStop() {
  if (!xps360_submit_thread_.joinable()) {
    return;
  }
  Xps360SubmitDrain();
  {
    std::lock_guard<std::mutex> lock(xps360_submit_mutex_);
    xps360_submit_quit_ = true;
  }
  xps360_submit_cv_.notify_all();
  xps360_submit_thread_.join();
}

void VulkanCommandProcessor::Xps360SubmitThreadMain() {
  xe::threading::set_name("GPU Submit");
  if (cvars::ps5_pin_gpu_threads) {  // XPS360 2u
    scePthreadSetaffinity(pthread_self(), uint64_t(1) << 8);
  }
  if (cvars::ps5_submit_batch || cvars::ps5_submit_hold) {
    Xps360SubmitThreadMainBatched();  // XPS360 4h (batched worker)
    return;
  }
  for (;;) {
    {
      std::unique_lock<std::mutex> lock(xps360_submit_mutex_);
      xps360_submit_cv_.wait(lock, [this] {
        return xps360_submit_queued_ || xps360_submit_quit_;
      });
      if (!xps360_submit_queued_) {
        return;
      }
    }
    Xps360SubmitRun(xps360_submit_head_);
    xps360_submit_head_ = (xps360_submit_head_ + 1) % kXps360SubmitJobs;
    {
      std::lock_guard<std::mutex> lock(xps360_submit_mutex_);
      --xps360_submit_queued_;
    }
    xps360_submit_cv_.notify_all();
  }
}

void VulkanCommandProcessor::Xps360SubmitRun(uint32_t slot) {
  Xps360SubmitJob& job = xps360_submit_jobs_[slot];
  // XPS360 dt-f T1 run: the watches before anything of the job runs.
  xe::memory::ps5::ProtectBatchApply(job.xps360_t1_spans);
  job.xps360_t1_spans = nullptr;
  DeferredCommandBuffer& dcb = *xps360_submit_dcbs_[slot];
  ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  const VkCommandBuffer cb = job.command_buffer.buffer;
  bool ok = dfn.vkResetCommandPool(device, job.command_buffer.pool, 0) ==
            VK_SUCCESS;
  if (ok) {
    VkCommandBufferBeginInfo begin_info = {
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    ok = dfn.vkBeginCommandBuffer(cb, &begin_info) == VK_SUCCESS;
  }
  if (ok) {
    if (job.gpu_time) {
      dfn.vkCmdResetQueryPool(cb, gpu_time_query_pool_, job.gpu_time_slot * 2,
                              2);
      dfn.vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                              gpu_time_query_pool_, job.gpu_time_slot * 2);
    }
    {
      // XPS360 S5 meter (record): Mesa turning our commands into PM4.
      xps360_s5::Scope xps360_s5_record(xps360_s5::record_ticks);
      dcb.Execute(cb);
    }
    if (host_query_pool_ && (!job.query_resolve_indices.empty() ||
                             !job.query_counter_indices.empty())) {
      host_query_pool_->Xps360RecordResolveBatchFrom(  // XPS360 2m
          cb, job.query_resolve_indices, job.query_counter_indices);
    }
    if (job.gpu_time) {
      dfn.vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                              gpu_time_query_pool_, job.gpu_time_slot * 2 + 1);
    }
    ok = dfn.vkEndCommandBuffer(cb) == VK_SUCCESS;
  }
  dcb.Reset();
  VkResult result = VK_ERROR_INITIALIZATION_FAILED;
  // XPS360 4g (submit prewait): semaphore signals and ring room, unlocked.
  ui::vulkan::VulkanDevice::Queue::Xps360Prewait(
      uint32_t(job.wait_semaphores.size()), job.wait_semaphores.data(),
      cvars::ps5_queue_ring_prewait_kb * 256);
  {
    ui::vulkan::VulkanDevice::Queue::Xps360SourceScope xps360_src(
        job.xps360_reason);  // XPS360 4h (source, one job)
    ui::vulkan::VulkanDevice::Queue::Acquisition queue_acquisition =
        vulkan_device->AcquireQueue(
            vulkan_device->queue_family_graphics_compute(), 0);
    if (ok) {
      VkSubmitInfo submit_info = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
      if (!job.wait_semaphores.empty()) {
        submit_info.waitSemaphoreCount = uint32_t(job.wait_semaphores.size());
        submit_info.pWaitSemaphores = job.wait_semaphores.data();
        submit_info.pWaitDstStageMask = job.wait_stage_masks.data();
      }
      submit_info.commandBufferCount = 1;
      submit_info.pCommandBuffers = &cb;
      // XPS360 S5 meter (submit): RADV ring copy + SubmitDcb.
      xps360_s5::submits.fetch_add(1, std::memory_order_relaxed);
      xps360_s5::Scope xps360_s5_submit(xps360_s5::submit_ticks);
      result = dfn.vkQueueSubmit(queue_acquisition.queue(), 1, &submit_info,
                                 job.fence);
    }
    if (result != VK_SUCCESS) {
      // Signal the fence anyway, so no wait on it lasts forever.
      dfn.vkQueueSubmit(queue_acquisition.queue(), 0, nullptr, job.fence);
    }
  }
  if (result != VK_SUCCESS) {
    XELOGE("XPS360 GPU Submit: submission {} failed (VkResult {})",
           job.submission_index, int32_t(result));
    xps360_submit_failed_.store(true);
  }
  resolve_submitted_through_.store(job.submission_index,
                                   std::memory_order_release);
  Xps360RunAfterSubmit(job);  // XPS360 5k (swap async): single job
}

// XPS360 4h (batched worker): Xps360SubmitRun's replay and submit apart,
// so several replayed jobs go to the queue as one batch.
bool VulkanCommandProcessor::Xps360SubmitRecord(uint32_t slot) {
  Xps360SubmitJob& job = xps360_submit_jobs_[slot];
  // XPS360 dt-f T1 record: the watches before anything of the job runs.
  xe::memory::ps5::ProtectBatchApply(job.xps360_t1_spans);
  job.xps360_t1_spans = nullptr;
  DeferredCommandBuffer& dcb = *xps360_submit_dcbs_[slot];
  ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  const VkCommandBuffer cb = job.command_buffer.buffer;
  bool ok = dfn.vkResetCommandPool(device, job.command_buffer.pool, 0) ==
            VK_SUCCESS;
  if (ok) {
    VkCommandBufferBeginInfo begin_info = {
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    ok = dfn.vkBeginCommandBuffer(cb, &begin_info) == VK_SUCCESS;
  }
  if (ok) {
    if (job.gpu_time) {
      dfn.vkCmdResetQueryPool(cb, gpu_time_query_pool_, job.gpu_time_slot * 2,
                              2);
      dfn.vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                              gpu_time_query_pool_, job.gpu_time_slot * 2);
    }
    {
      // XPS360 S5 meter (record): Mesa turning our commands into PM4.
      xps360_s5::Scope xps360_s5_record(xps360_s5::record_ticks);
      dcb.Execute(cb);
    }
    if (host_query_pool_ && (!job.query_resolve_indices.empty() ||
                             !job.query_counter_indices.empty())) {
      host_query_pool_->Xps360RecordResolveBatchFrom(  // XPS360 2m
          cb, job.query_resolve_indices, job.query_counter_indices);
    }
    if (job.gpu_time) {
      dfn.vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                              gpu_time_query_pool_, job.gpu_time_slot * 2 + 1);
    }
    ok = dfn.vkEndCommandBuffer(cb) == VK_SUCCESS;
  }
  dcb.Reset();
  job.xps360_recorded = ok;
  return ok;
}

// One vkQueueSubmit for the replayed jobs (one VkSubmitInfo: one driver
// submission), the last job's fence on it, the others' fences after it in
// the same hold (fence-only: the driver submits nothing for those).
void VulkanCommandProcessor::Xps360SubmitBatch(const uint32_t* slots,
                                               uint32_t count, uint32_t cause) {
  if (!count) {
    return;
  }
  ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  VkCommandBuffer cbs[kXps360SubmitJobs];
  uint32_t cb_count = 0;
  std::vector<VkSemaphore> waits;
  std::vector<VkPipelineStageFlags> masks;
  for (uint32_t i = 0; i < count; ++i) {
    const Xps360SubmitJob& job = xps360_submit_jobs_[slots[i]];
    if (job.xps360_recorded) {
      cbs[cb_count++] = job.command_buffer.buffer;
    }
    waits.insert(waits.end(), job.wait_semaphores.begin(),
                 job.wait_semaphores.end());
    masks.insert(masks.end(), job.wait_stage_masks.begin(),
                 job.wait_stage_masks.end());
  }
  const Xps360SubmitJob& last = xps360_submit_jobs_[slots[count - 1]];
  // 4g: semaphore signals and ring room, without the lock.
  ui::vulkan::VulkanDevice::Queue::Xps360Prewait(
      uint32_t(waits.size()), waits.data(),
      cvars::ps5_queue_ring_prewait_kb * 256);
  VkResult result = VK_ERROR_INITIALIZATION_FAILED;
  {
    ui::vulkan::VulkanDevice::Queue::Xps360SourceScope src(last.xps360_reason);
    ui::vulkan::VulkanDevice::Queue::Acquisition queue_acquisition =
        vulkan_device->AcquireQueue(
            vulkan_device->queue_family_graphics_compute(), 0);
    if (cb_count) {
      VkSubmitInfo submit_info = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
      if (!waits.empty()) {
        submit_info.waitSemaphoreCount = uint32_t(waits.size());
        submit_info.pWaitSemaphores = waits.data();
        submit_info.pWaitDstStageMask = masks.data();
      }
      submit_info.commandBufferCount = cb_count;
      submit_info.pCommandBuffers = cbs;
      // XPS360 S5 meter (submit): RADV ring copy + SubmitDcb.
      xps360_s5::submits.fetch_add(1, std::memory_order_relaxed);
      xps360_s5::Scope xps360_s5_submit(xps360_s5::submit_ticks);
      result = dfn.vkQueueSubmit(queue_acquisition.queue(), 1, &submit_info,
                                 last.fence);
    }
    if (result != VK_SUCCESS) {
      // Signal the fence anyway, so no wait on it lasts forever.
      dfn.vkQueueSubmit(queue_acquisition.queue(), 0, nullptr, last.fence);
    }
    for (uint32_t i = 0; i + 1 < count; ++i) {
      dfn.vkQueueSubmit(queue_acquisition.queue(), 0, nullptr,
                        xps360_submit_jobs_[slots[i]].fence);
    }
  }
  for (uint32_t i = 0; i < count; ++i) {  // XPS360 5k (swap async): batch
    Xps360RunAfterSubmit(xps360_submit_jobs_[slots[i]]);
  }
  bool failed = result != VK_SUCCESS;
  for (uint32_t i = 0; i < count; ++i) {
    failed |= !xps360_submit_jobs_[slots[i]].xps360_recorded;
  }
  if (failed) {
    XELOGE("XPS360 GPU Submit: submissions {}-{} failed (VkResult {})",
           xps360_submit_jobs_[slots[0]].submission_index,
           last.submission_index, int32_t(result));
    xps360_submit_failed_.store(true);
  }
  resolve_submitted_through_.store(last.submission_index,
                                   std::memory_order_release);
  xps360_stats::h4_jobs.fetch_add(count, std::memory_order_relaxed);
  xps360_stats::h4_batches.fetch_add(1, std::memory_order_relaxed);
  if (cause < 4) {
    xps360_stats::h4_cause[cause].fetch_add(1, std::memory_order_relaxed);
  }
}

void VulkanCommandProcessor::Xps360SubmitThreadMainBatched() {
  using Clock = std::chrono::steady_clock;
  Clock::time_point hold_since{};
  uint32_t batch[kXps360SubmitJobs];
  for (;;) {
    uint32_t slot = UINT32_MAX;
    uint32_t count = 0, cause = 0;
    {
      std::unique_lock<std::mutex> lock(xps360_submit_mutex_);
      for (;;) {
        if (xps360_submit_queued_ > xps360_submit_held_) {
          slot = xps360_submit_head_;
          break;
        }
        if (xps360_submit_held_) {
          if (xps360_submit_release_ || xps360_submit_flush_held_ ||
              xps360_submit_quit_) {
            cause = 1;
            break;
          }
          const Clock::time_point deadline =
              hold_since +
              std::chrono::microseconds(cvars::ps5_submit_hold_us);
          if (Clock::now() >= deadline) {
            cause = 2;
            break;
          }
          xps360_submit_cv_.wait_until(lock, deadline);
          continue;
        }
        xps360_submit_flush_held_ = false;
        if (xps360_submit_quit_) {
          return;
        }
        xps360_submit_cv_.wait(lock);
      }
      if (slot == UINT32_MAX) {
        // The held jobs go: out of reach of a swap adopting them.
        count = xps360_submit_held_;
        for (uint32_t i = 0; i < count; ++i) {
          batch[i] = xps360_submit_batch_[i];
        }
        xps360_submit_held_ = 0;
        xps360_submit_flush_held_ = false;
        xps360_held_first_index_.store(0, std::memory_order_release);
      }
    }
    if (slot != UINT32_MAX) {
      Xps360SubmitRecord(slot);
      xps360_submit_head_ = (xps360_submit_head_ + 1) % kXps360SubmitJobs;
      const Xps360SubmitJob& job = xps360_submit_jobs_[slot];
      bool hold = false;
      {
        std::lock_guard<std::mutex> lock(xps360_submit_mutex_);
        const uint32_t held = xps360_submit_held_;
        // Jobs queued behind this one, not replayed yet.
        const bool more = xps360_submit_queued_ > held + 1;
        const uint32_t limit = std::min<uint32_t>(
            std::max<uint32_t>(cvars::ps5_submit_hold_max, 1),
            kXps360SubmitJobs - 1);
        const bool waited_for =
            job.submission_index <=
            xps360_await_target_.load(std::memory_order_acquire);
        const bool may_hold =
            cvars::ps5_submit_hold && job.xps360_holdable && !waited_for &&
            !xps360_submit_release_ && !xps360_submit_flush_held_;
        if (!xps360_submit_quit_ && held + 1 < kXps360SubmitJobs) {
          if (cvars::ps5_submit_batch && more) {
            hold = true;
          } else if (may_hold && held + 1 <= limit) {
            hold = true;
          }
        }
        if (hold) {
          xps360_submit_batch_[held] = slot;
          xps360_submit_held_ = held + 1;
          if (!held) {
            hold_since = Clock::now();
            xps360_held_first_index_.store(job.submission_index,
                                           std::memory_order_release);
          }
          xps360_stats::h4_held.fetch_add(1, std::memory_order_relaxed);
        } else {
          for (uint32_t i = 0; i < held; ++i) {
            batch[i] = xps360_submit_batch_[i];
          }
          batch[held] = slot;
          count = held + 1;
          xps360_submit_held_ = 0;
          xps360_held_first_index_.store(0, std::memory_order_release);
          // Why the held ones go (UINT32_MAX: none was held).
          cause = !held ? UINT32_MAX
                  : !(cvars::ps5_submit_hold && job.xps360_holdable) ? 0
                  : (waited_for || xps360_submit_release_ ||
                     xps360_submit_flush_held_)
                      ? 1
                      : 3;
          xps360_submit_flush_held_ = false;
        }
      }
      if (hold) {
        xps360_submit_cv_.notify_all();  // a swap may adopt it now
        continue;
      }
    }
    Xps360SubmitBatch(batch, count, cause);
    {
      std::lock_guard<std::mutex> lock(xps360_submit_mutex_);
      xps360_submit_queued_ -= count;
    }
    xps360_submit_cv_.notify_all();
  }
}

// The swap (GPU thread): waits until every handed-over job is replayed and
// takes the held ones for its own submission. 0: none held (nothing queued).
uint32_t VulkanCommandProcessor::Xps360SubmitAdopt(uint32_t* slots) {
  xps360_gpt::Scope xps360_gpt_fn(xps360_gpt::kSubmitWait);  // XPS360 gpt fn adopt
  std::unique_lock<std::mutex> lock(xps360_submit_mutex_);
  if (!xps360_submit_queued_) {
    return 0;
  }
  const uint64_t t0 = xps360_stats::Ticks();
  xps360_submit_cv_.wait(lock, [this] {
    return xps360_submit_queued_ == xps360_submit_held_;
  });
  xps360_submit_wait_ticks_ += xps360_stats::Ticks() - t0;
  const uint32_t count = xps360_submit_held_;
  for (uint32_t i = 0; i < count; ++i) {
    slots[i] = xps360_submit_batch_[i];
  }
  xps360_submit_held_ = 0;
  xps360_submit_queued_ -= count;
  xps360_held_first_index_.store(0, std::memory_order_release);
  return count;
}

// Any thread about to wait for `submission`: held jobs at or below it go now,
// and no job at or below it is held from now on.
void VulkanCommandProcessor::Xps360SubmitReleaseFor(uint64_t submission) {
  uint64_t target = xps360_await_target_.load(std::memory_order_relaxed);
  while (submission > target &&
         !xps360_await_target_.compare_exchange_weak(
             target, submission, std::memory_order_acq_rel)) {
  }
  // Under the mutex: the worker decides to hold under it too, so either it
  // sees the new target or its held job is seen here.
  bool flush = false;
  {
    std::lock_guard<std::mutex> lock(xps360_submit_mutex_);
    const uint64_t first =
        xps360_held_first_index_.load(std::memory_order_acquire);
    if (xps360_submit_held_ && first && submission >= first) {
      xps360_submit_flush_held_ = true;
      flush = true;
    }
  }
  if (flush) {
    xps360_submit_cv_.notify_all();
  }
}

void VulkanCommandProcessor::Xps360SubmitLog() {
  if ((xps360_async_submits_ + xps360_sync_submits_) % 2000 != 0) {
    return;
  }
  const double tpm =
      double(xe::Clock::host_tick_frequency_platform()) / 1000.0;
  XELOGI(
      "XPS360 GPU Submit thread: {} submissions handed over, {} done in "
      "order on the GPU thread; GPU thread waited {:.1f} ms for it in total",
      xps360_async_submits_, xps360_sync_submits_,
      double(xps360_submit_wait_ticks_) / tpm);
}
#endif  // XPS360 2j

#if XE_PLATFORM_PS5
// XPS360 2k: end the submission with the resolves, hand it to the GPU Submit
// thread, and have the fence held until that thread has submitted it.
// XPS360 7u need: the last submission holding a draw (it reads guest RAM in
// place under zero-copy when it runs).
// XPS360 fsx kick def: the open submission holding the draws a zero-copy-held
// fence waits for goes to the GPU now (no drain of the GPU Submit thread, as
// a guest fence's resolve submission), when it has ps5_fsx_fence_kick_draws.
bool VulkanCommandProcessor::Xps360FsxFenceKick(uint64_t zc_submission) {
  const uint64_t current = GetCurrentSubmission();
  if (!submission_open_ || !frame_open_ || scratch_buffer_used_ ||
      zc_submission < current || xps360_fsx_sub_ != current ||
      xps360_fsx_sub_draws_ < cvars::ps5_fsx_fence_kick_draws) {
    return false;
  }
  xps360_end_reason_ =  // XPS360 4h (reason: guest fence)
      ui::vulkan::VulkanDevice::Queue::kXps360SrcGuestFence;
  if (!EndSubmission(false)) {
    return false;
  }
  xps360_fsx_sub_draws_ = 0;
  Xps360SubmitReleaseFor(GetCurrentSubmission() - 1);
  return true;
}

uint64_t VulkanCommandProcessor::Xps360TakeSignalZeroCopyNeed() {
  if (!cvars::ps5_zc_fence_hold || !shared_memory_ ||
      !shared_memory_->is_zero_copy()) {
    return 0;
  }
  // XPS360 7w open only: the mark is set at the top of IssueDraw, before the
  // draw opens a submission. On the current submission while none is open, the
  // draw recorded nothing - nothing could end or complete it but the 1 s
  // backstop. Wait for the last submission that exists instead.
  uint64_t need = xps360_zc_work_submission_;
  const uint64_t current = GetCurrentSubmission();
  if (cvars::ps5_7w_zc_open_only && need && need >= current &&
      !submission_open_) {
    need = current - 1;
    xps360_zc_work_submission_ = need;
    if (++xps360_7w_unopened_ <= 8 || (xps360_7w_unopened_ & 4095) == 0) {
      XELOGI("XPS360 7w zero-copy fence: its draws opened no submission "
             "(submission {} not open) - waits for submission {} instead "
             "({} so far)",
             current, need, xps360_7w_unopened_);
    }
  }
  return need;
}

void VulkanCommandProcessor::Xps360SubmitResolvesForGuestFence() {
  if (!cvars::ps5_async_submit) {
    SubmitResolvesForGuestSync();
    return;
  }
  if (!resolve_unsubmitted_owner_ && !xps360_resolve_end_pending_) {
    return;
  }
  if (resolve_unsubmitted_owner_ && submission_open_) {
    xps360_end_reason_ =  // XPS360 4h (reason: guest fence)
        ui::vulkan::VulkanDevice::Queue::kXps360SrcGuestFence;
    EndSubmission(false);
  }
  xps360_signal_need_submitted_ = GetCurrentSubmission() - 1;
  // XPS360 4h (guest fence lets held jobs go): the held signal waits for the
  // last handed-over job to be submitted.
  Xps360SubmitReleaseFor(xps360_signal_need_submitted_);
}
#endif  // XPS360 2k

bool VulkanCommandProcessor::EndSubmission(bool is_swap) {
  xps360_gpt::Scope xps360_gpt_fn(xps360_gpt::kSubmit);  // XPS360 gpt fn end
#if XE_PLATFORM_PS5
  // XPS360 ds2 end sync: every record of this submission done (its Outs are
  // replayed with the stream; the pools are flushed / reset below).
  Xps360Ds2Sync(xps360_ds2::kReasonSubmit);
#endif
  ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  // Make sure everything needed for submitting exist.
  if (submission_open_) {
    if (!sparse_memory_binds_.empty() && semaphores_free_.empty()) {
      VkSemaphoreCreateInfo semaphore_create_info;
      semaphore_create_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
      semaphore_create_info.pNext = nullptr;
      semaphore_create_info.flags = 0;
      VkSemaphore semaphore;
      if (dfn.vkCreateSemaphore(device, &semaphore_create_info, nullptr,
                                &semaphore) != VK_SUCCESS) {
        XELOGE("Failed to create a Vulkan semaphore");
        return false;
      }
      semaphores_free_.push_back(semaphore);
    }
    if (command_buffers_writable_.empty()) {
      CommandBuffer command_buffer;
      VkCommandPoolCreateInfo command_pool_create_info;
      command_pool_create_info.sType =
          VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
      command_pool_create_info.pNext = nullptr;
      command_pool_create_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
      command_pool_create_info.queueFamilyIndex =
          vulkan_device->queue_family_graphics_compute();
      if (dfn.vkCreateCommandPool(device, &command_pool_create_info, nullptr,
                                  &command_buffer.pool) != VK_SUCCESS) {
        XELOGE("Failed to create a Vulkan command pool");
        return false;
      }
      VkCommandBufferAllocateInfo command_buffer_allocate_info;
      command_buffer_allocate_info.sType =
          VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
      command_buffer_allocate_info.pNext = nullptr;
      command_buffer_allocate_info.commandPool = command_buffer.pool;
      command_buffer_allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      command_buffer_allocate_info.commandBufferCount = 1;
      if (dfn.vkAllocateCommandBuffers(device, &command_buffer_allocate_info,
                                       &command_buffer.buffer) != VK_SUCCESS) {
        XELOGE("Failed to allocate a Vulkan command buffer");
        dfn.vkDestroyCommandPool(device, command_buffer.pool, nullptr);
        return false;
      }
      command_buffers_writable_.push_back(command_buffer);
    }
  }

  // XPS360 7k flush: gathered texture watch protections reach the kernel
  // before the command buffer that loads those textures is submitted.
  // XPS360 dt-f T1 flush: a submission handed to the GPU Submit thread takes
  // its spans along (ps5_tex_async_watch; applied there before its replay);
  // the sync path flushes them below, before its own submit.
  const bool xps360_t1 = cvars::ps5_tex_async_watch && submission_open_ &&
                         cvars::ps5_async_submit &&
                         (!is_swap || bool(xps360_swap_fence_fn_));
  if (!xps360_t1) {
    xe::memory::ps5::ProtectBatchFlush();
  }
  bool is_closing_frame = is_swap && frame_open_;
#if XE_PLATFORM_PS5
  // XPS360 4h (reason): why this submission ends; taken and reset here.
  const uint32_t xps360_reason =
      is_swap ? uint32_t(ui::vulkan::VulkanDevice::Queue::kXps360SrcSwap)
      : xps360_end_reason_
          ? xps360_end_reason_
          : uint32_t(ui::vulkan::VulkanDevice::Queue::kXps360SrcEndOther);
  xps360_end_reason_ = 0;
#endif

  if (is_closing_frame) {
    primitive_processor_->EndFrame();
  }

  if (submission_open_) {
    assert_false(scratch_buffer_used_);

    EndRenderPass();

    render_target_cache_->EndSubmission();

    primitive_processor_->EndSubmission();

    shared_memory_->EndSubmission();

    pipeline_cache_->EndSubmission();
    // XPS360 7s await: late-bound pipelines built before the replay.
    // XPS360 ss3 c-await-meter: the two waits, per frame.
    const uint64_t xps360_ss3_w0 = xps360_ss3.on ? Xps360Ss3Ns() : 0;
    Xps360LateAwait(*pipeline_cache_, GetCurrentSubmission(), frame_current_);
    const uint64_t xps360_ss3_w1 = xps360_ss3_w0 ? Xps360Ss3Ns() : 0;
    // XPS360 ss c-await: this submission's stage objects compiled.
    Xps360SsAwait(*pipeline_cache_, GetCurrentSubmission(), frame_current_);
    if (xps360_ss3_w0) {
      xps360_ss3.late_wait_ns += xps360_ss3_w1 - xps360_ss3_w0;
      xps360_ss3.stage_wait_ns += Xps360Ss3Ns() - xps360_ss3_w1;
    }

    uniform_buffer_pool_->FlushWrites();

    // Submit sparse binds earlier, before executing the deferred command
    // buffer, to reduce latency.
    if (!sparse_memory_binds_.empty()) {
      sparse_buffer_bind_infos_temp_.clear();
      sparse_buffer_bind_infos_temp_.reserve(sparse_buffer_binds_.size());
      for (const SparseBufferBind& sparse_buffer_bind : sparse_buffer_binds_) {
        VkSparseBufferMemoryBindInfo& sparse_buffer_bind_info =
            sparse_buffer_bind_infos_temp_.emplace_back();
        sparse_buffer_bind_info.buffer = sparse_buffer_bind.buffer;
        sparse_buffer_bind_info.bindCount = sparse_buffer_bind.bind_count;
        sparse_buffer_bind_info.pBinds =
            sparse_memory_binds_.data() + sparse_buffer_bind.bind_offset;
      }
      assert_false(semaphores_free_.empty());
      VkSemaphore bind_sparse_semaphore = semaphores_free_.back();
      VkBindSparseInfo bind_sparse_info;
      bind_sparse_info.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
      bind_sparse_info.pNext = nullptr;
      bind_sparse_info.waitSemaphoreCount = 0;
      bind_sparse_info.pWaitSemaphores = nullptr;
      bind_sparse_info.bufferBindCount =
          uint32_t(sparse_buffer_bind_infos_temp_.size());
      bind_sparse_info.pBufferBinds =
          !sparse_buffer_bind_infos_temp_.empty()
              ? sparse_buffer_bind_infos_temp_.data()
              : nullptr;
      bind_sparse_info.imageOpaqueBindCount = 0;
      bind_sparse_info.pImageOpaqueBinds = nullptr;
      bind_sparse_info.imageBindCount = 0;
      bind_sparse_info.pImageBinds = 0;
      bind_sparse_info.signalSemaphoreCount = 1;
      bind_sparse_info.pSignalSemaphores = &bind_sparse_semaphore;
      VkResult bind_sparse_result;
      {
#if XE_PLATFORM_PS5
        ui::vulkan::VulkanDevice::Queue::Xps360SourceScope xps360_src(
            ui::vulkan::VulkanDevice::Queue::kXps360SrcSparse);  // XPS360 4h
#endif
        ui::vulkan::VulkanDevice::Queue::Acquisition queue_acquisition =
            vulkan_device->AcquireQueue(
                vulkan_device->queue_family_sparse_binding(), 0);
        bind_sparse_result = dfn.vkQueueBindSparse(
            queue_acquisition.queue(), 1, &bind_sparse_info, VK_NULL_HANDLE);
      }
      if (bind_sparse_result != VK_SUCCESS) {
        XELOGE("Failed to submit Vulkan sparse binds");
        return false;
      }
      current_submission_wait_semaphores_.push_back(bind_sparse_semaphore);
      semaphores_free_.pop_back();
      current_submission_wait_stage_masks_.push_back(
          sparse_bind_wait_stage_mask_);
      sparse_bind_wait_stage_mask_ = 0;
      sparse_buffer_binds_.clear();
      sparse_memory_binds_.clear();
    }
    // Can't cross command buffer boundaries. Close the active segment first.
    CloseQuerySegment();
    RecordVIZPredicateCopies();

    SubmitBarriers(true);

#if XE_PLATFORM_PS5
    // XPS360 2j: hand the replay and submit to the GPU Submit thread.
    if (cvars::ps5_async_submit &&  // XPS360 2m: with query copies
        (!is_swap || xps360_swap_fence_fn_)) {  // XPS360 5k (swap async)
      if (!xps360_submit_thread_.joinable()) {
        for (auto& dcb : xps360_submit_dcbs_) {
          dcb = std::make_unique<DeferredCommandBuffer>(*this);
        }
        // XPS360 4h (await hook): a wait on a held job lets it go.
        completion_timeline_.Xps360SetAwaitHook(
            [this](uint64_t submission) { Xps360SubmitReleaseFor(submission); });
        xps360_submit_thread_ =
            std::thread([this] { Xps360SubmitThreadMain(); });
      }
      {
        // A free slot; the GPU thread waits only when all are queued.
        std::unique_lock<std::mutex> lock(xps360_submit_mutex_);
        if (xps360_submit_queued_ >= kXps360SubmitJobs) {
          // XPS360 4h (no free slot): held jobs go now.
          xps360_submit_flush_held_ = true;
          xps360_submit_cv_.notify_all();
          // XPS360 gpt slot wait: all GPU Submit thread slots are queued.
          xps360_gpt::Scope xps360_gpt_slot(xps360_gpt::kSubmitWait);
          const uint64_t t0 = xps360_stats::Ticks();
          xps360_submit_cv_.wait(lock, [this] {
            return xps360_submit_queued_ < kXps360SubmitJobs;
          });
          xps360_submit_wait_ticks_ += xps360_stats::Ticks() - t0;
        }
      }
      if (xps360_submit_failed_.load()) {
        return false;
      }
      assert_false(command_buffers_writable_.empty());
      const uint32_t xps360_slot = xps360_submit_tail_;
      xps360_submit_tail_ = (xps360_submit_tail_ + 1) % kXps360SubmitJobs;
      Xps360SubmitJob& job = xps360_submit_jobs_[xps360_slot];
      job.command_buffer = command_buffers_writable_.back();
      CollectCompletedGpuTimeQueries();
      const bool gpu_time_pool = gpu_time_query_pool_ != VK_NULL_HANDLE;
      job.gpu_time_slot = gpu_time_query_slot_;
      job.gpu_time =
          gpu_time_pool && !gpu_time_query_submissions_[job.gpu_time_slot];
      if (gpu_time_pool && !job.gpu_time) {
        ++gpu_time_untimed_submissions_;
      }
      job.submission_index = GetCurrentSubmission();
      if (job.gpu_time) {
        gpu_time_query_submissions_[job.gpu_time_slot] = job.submission_index;
        gpu_time_query_slot_ =
            (gpu_time_query_slot_ + 1) % kGpuTimeQuerySubmissions;
      }
      {
        auto fence_acquisition =
            completion_timeline_.AcquireFenceForSubmission();
        if (!fence_acquisition) {
          XELOGE("XPS360 GPU Submit: no fence for submission {}",
                 job.submission_index);
          return false;
        }
        job.fence = fence_acquisition->GetFenceForSubmitting();
      }  // Now pending in the timeline; the submission index moves on.
      job.wait_semaphores = current_submission_wait_semaphores_;
      if (host_query_pool_) {
        host_query_pool_->Xps360TakeResolveBatch(  // XPS360 2m
            job.query_resolve_indices, job.query_counter_indices);
      }
      job.wait_stage_masks = current_submission_wait_stage_masks_;
      // XPS360 4h (holdable): an optional end with no resolve, query copy or
      // staged readback in it may wait for the next submission.
      job.xps360_reason = xps360_reason;
      job.xps360_t1_spans =  // XPS360 dt-f T1 take
          xps360_t1 ? xe::memory::ps5::ProtectBatchTake() : nullptr;
      job.xps360_holdable = false;
      job.xps360_after_submit = nullptr;
      if (is_swap) {  // XPS360 5k (swap async): the presenter's fence after it
        job.xps360_after_submit = std::move(xps360_swap_fence_fn_);
        xps360_swap_fence_fn_ = nullptr;
        xps360_swap_fence_taken_ = true;
      }
      job.xps360_recorded = false;
      if ((xps360_reason ==
               ui::vulkan::VulkanDevice::Queue::kXps360SrcPrimaryEnd ||
           xps360_reason ==
               ui::vulkan::VulkanDevice::Queue::kXps360SrcMidFrame) &&
          !resolve_unsubmitted_owner_ && job.query_resolve_indices.empty() &&
          job.query_counter_indices.empty()) {
        std::lock_guard<std::mutex> ar_lock(xps360_ar_mutex_);
        job.xps360_holdable =
            xps360_ar_entries_.empty() ||
            xps360_ar_entries_.back().submission < job.submission_index;
      }
      xps360_submit_dcbs_[xps360_slot]->SwapStream(deferred_command_buffer_);
      current_submission_wait_stage_masks_.clear();
      for (VkSemaphore semaphore : current_submission_wait_semaphores_) {
        submissions_in_flight_semaphores_.emplace_back(job.submission_index,
                                                       semaphore);
      }
      current_submission_wait_semaphores_.clear();
      // Resolves in it count as submitted once the worker has submitted.
      // Only a handoff carrying a watched resolve makes guest syncs wait for
      // the worker (agent hole 1: every handoff did, ~5 ms a frame).
      if (resolve_unsubmitted_owner_) {
        xps360_resolve_end_pending_ = true;
        resolve_unsubmitted_owner_ = false;
      }
      command_buffers_submitted_.emplace_back(job.submission_index,
                                              job.command_buffer);
      command_buffers_writable_.pop_back();
      {
        std::lock_guard<std::mutex> lock(xps360_submit_mutex_);
        ++xps360_submit_queued_;
      }
      xps360_submit_cv_.notify_one();

      submission_history_[submission_history_next_] = submission_in_progress_;
      submission_history_next_ =
          (submission_history_next_ + 1) % kSubmissionHistorySize;
      if (resolve_downscale_descriptor_pool_chain_) {
        resolve_downscale_descriptor_pool_chain_->EndSubmission(
            job.submission_index);
      }
      submission_open_ = false;
      PumpQueryResolves();
      PumpPendingRetire();
      ++xps360_async_submits_;
      Xps360SubmitLog();
      if (is_swap) {
        goto xps360_swap_handed;  // XPS360 5k (swap async): close the frame
      }
      return true;
    }
    if (xps360_t1) {  // XPS360 dt-f T1 sync
      xe::memory::ps5::ProtectBatchFlush();
    }
    // In order: the submit thread's job goes to the queue first.
    // XPS360 4h (swap adopts held): jobs the GPU Submit thread replayed and
    // holds go out in this submission, their command buffers first.
    uint32_t xps360_adopted_count = 0;
    if (is_swap && cvars::ps5_submit_hold_adopt &&
        xps360_submit_thread_.joinable()) {
      xps360_adopted_count = Xps360SubmitAdopt(xps360_adopted_);
    }
    if (!xps360_adopted_count) {
      Xps360SubmitDrain();
    }
    ++xps360_sync_submits_;
    Xps360SubmitLog();
#endif

    assert_false(command_buffers_writable_.empty());
    CommandBuffer command_buffer = command_buffers_writable_.back();
    if (dfn.vkResetCommandPool(device, command_buffer.pool, 0) != VK_SUCCESS) {
      XELOGE("Failed to reset a Vulkan command pool");
      return false;
    }
    VkCommandBufferBeginInfo command_buffer_begin_info;
    command_buffer_begin_info.sType =
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    command_buffer_begin_info.pNext = nullptr;
    command_buffer_begin_info.flags =
        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    command_buffer_begin_info.pInheritanceInfo = nullptr;
    if (dfn.vkBeginCommandBuffer(command_buffer.buffer,
                                 &command_buffer_begin_info) != VK_SUCCESS) {
      XELOGE("Failed to begin a Vulkan command buffer");
      return false;
    }
    // Bracket the whole submission. Recycle finished slots first, or a frame
    // with more submissions than slots leaves the later ones untimed.
    CollectCompletedGpuTimeQueries();
    const bool gpu_time_pool_available = gpu_time_query_pool_ != VK_NULL_HANDLE;
    const uint32_t gpu_time_slot = gpu_time_query_slot_;
    const bool gpu_time_recorded =
        gpu_time_pool_available && !gpu_time_query_submissions_[gpu_time_slot];
    if (gpu_time_pool_available && !gpu_time_recorded) {
      ++gpu_time_untimed_submissions_;
    }
    if (gpu_time_recorded) {
      dfn.vkCmdResetQueryPool(command_buffer.buffer, gpu_time_query_pool_,
                              gpu_time_slot * 2, 2);
      dfn.vkCmdWriteTimestamp(command_buffer.buffer,
                              VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                              gpu_time_query_pool_, gpu_time_slot * 2);
    }

    deferred_command_buffer_.Execute(command_buffer.buffer);

    // Record query resolves before submitting.
    if (host_query_pool_) {
      host_query_pool_->RecordResolveBatch(command_buffer.buffer);
    }
    if (gpu_time_recorded) {
      dfn.vkCmdWriteTimestamp(command_buffer.buffer,
                              VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                              gpu_time_query_pool_, gpu_time_slot * 2 + 1);
      gpu_time_query_submissions_[gpu_time_slot] = GetCurrentSubmission();
      gpu_time_query_slot_ =
          (gpu_time_query_slot_ + 1) % kGpuTimeQuerySubmissions;
    }
    if (dfn.vkEndCommandBuffer(command_buffer.buffer) != VK_SUCCESS) {
      XELOGE("Failed to end a Vulkan command buffer");
      return false;
    }

    const uint64_t submission_index = GetCurrentSubmission();

    VkSubmitInfo submit_info = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    if (!current_submission_wait_semaphores_.empty()) {
      submit_info.waitSemaphoreCount =
          uint32_t(current_submission_wait_semaphores_.size());
      submit_info.pWaitSemaphores = current_submission_wait_semaphores_.data();
      submit_info.pWaitDstStageMask =
          current_submission_wait_stage_masks_.data();
    }
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &command_buffer.buffer;
#if XE_PLATFORM_PS5
    // XPS360 4h (swap batch): the adopted jobs' command buffers and waits,
    // then this submission's.
    VkCommandBuffer xps360_cbs[kXps360SubmitJobs + 1];
    std::vector<VkSemaphore> xps360_waits;
    std::vector<VkPipelineStageFlags> xps360_masks;
    if (xps360_adopted_count) {
      uint32_t cb_count = 0;
      for (uint32_t i = 0; i < xps360_adopted_count; ++i) {
        const Xps360SubmitJob& adopted = xps360_submit_jobs_[xps360_adopted_[i]];
        if (adopted.xps360_recorded) {
          xps360_cbs[cb_count++] = adopted.command_buffer.buffer;
        }
        xps360_waits.insert(xps360_waits.end(), adopted.wait_semaphores.begin(),
                            adopted.wait_semaphores.end());
        xps360_masks.insert(xps360_masks.end(),
                            adopted.wait_stage_masks.begin(),
                            adopted.wait_stage_masks.end());
      }
      xps360_cbs[cb_count++] = command_buffer.buffer;
      xps360_waits.insert(xps360_waits.end(),
                          current_submission_wait_semaphores_.begin(),
                          current_submission_wait_semaphores_.end());
      xps360_masks.insert(xps360_masks.end(),
                          current_submission_wait_stage_masks_.begin(),
                          current_submission_wait_stage_masks_.end());
      submit_info.commandBufferCount = cb_count;
      submit_info.pCommandBuffers = xps360_cbs;
      submit_info.waitSemaphoreCount = uint32_t(xps360_waits.size());
      submit_info.pWaitSemaphores =
          xps360_waits.empty() ? nullptr : xps360_waits.data();
      submit_info.pWaitDstStageMask =
          xps360_masks.empty() ? nullptr : xps360_masks.data();
    }
    ui::vulkan::VulkanDevice::Queue::Xps360SourceScope xps360_src(
        xps360_reason);
#endif
    const VkResult submit_result = completion_timeline_.AcquireFenceAndSubmit(
        vulkan_device->queue_family_graphics_compute(), 0, 1, &submit_info);
#if XE_PLATFORM_PS5
    if (xps360_adopted_count) {
      // Their fences, after it (fence-only: no driver submission).
      {
        ui::vulkan::VulkanDevice::Queue::Xps360SourceScope held_src(
            ui::vulkan::VulkanDevice::Queue::kXps360SrcHeldFences);
        ui::vulkan::VulkanDevice::Queue::Acquisition queue_acquisition =
            vulkan_device->AcquireQueue(
                vulkan_device->queue_family_graphics_compute(), 0);
        for (uint32_t i = 0; i < xps360_adopted_count; ++i) {
          dfn.vkQueueSubmit(queue_acquisition.queue(), 0, nullptr,
                            xps360_submit_jobs_[xps360_adopted_[i]].fence);
        }
      }
      for (uint32_t i = 0; i < xps360_adopted_count; ++i) {
        const Xps360SubmitJob& adopted = xps360_submit_jobs_[xps360_adopted_[i]];
        if (!adopted.xps360_recorded) {
          XELOGE("XPS360 GPU Submit: submission {} failed to replay",
                 adopted.submission_index);
          xps360_submit_failed_.store(true);
        }
      }
      // The swap's own OnResolveSubmissionEnded below covers them.
      for (uint32_t i = 0; i < xps360_adopted_count; ++i) {  // XPS360 5k
        Xps360RunAfterSubmit(xps360_submit_jobs_[xps360_adopted_[i]]);
      }
      xps360_resolve_end_pending_ = false;
      xps360_stats::h4_adopt_swaps.fetch_add(1, std::memory_order_relaxed);
      xps360_stats::h4_adopted.fetch_add(xps360_adopted_count,
                                         std::memory_order_relaxed);
    }
#endif
    if (submit_result != VK_SUCCESS) {
      XELOGE(
          "VulkanCommandProcessor: Failed to submit a Vulkan command buffer - "
          "VkResult: {} (0x{:08X}), submission: {} (completed: {}, in-flight: "
          "{}), frame: {} (frame_open: {}, is_closing_frame: {}), "
          "wait_semaphores: {}, draw_resolution_scale: {}x{}",
          static_cast<int32_t>(submit_result),
          static_cast<uint32_t>(submit_result), GetCurrentSubmission(),
          GetCompletedSubmission(), command_buffers_submitted_.size(),
          frame_current_, frame_open_, is_closing_frame,
          submit_info.waitSemaphoreCount,
          render_target_cache_ ? render_target_cache_->draw_resolution_scale_x()
                               : 0,
          render_target_cache_ ? render_target_cache_->draw_resolution_scale_y()
                               : 0);
      if (submit_result == VK_ERROR_DEVICE_LOST) {
        XELOGE(
            "VK_ERROR_DEVICE_LOST - GPU crashed or hung. This may be caused by "
            "an invalid shader, out-of-bounds memory access, or driver bug.");
      }
      LogRecentSubmissions("submit-failure");
      if (vulkan_device->IsLost() && !device_lost_) {
        device_lost_ = true;
        graphics_system_->OnHostGpuLossFromAnyThread(true);
      }
      return false;
    }
    current_submission_wait_stage_masks_.clear();
    for (VkSemaphore semaphore : current_submission_wait_semaphores_) {
      submissions_in_flight_semaphores_.emplace_back(submission_index,
                                                     semaphore);
    }
    current_submission_wait_semaphores_.clear();
    resolve_submitted_through_.store(submission_index,
                                     std::memory_order_release);
    OnResolveSubmissionEnded();
    command_buffers_submitted_.emplace_back(submission_index, command_buffer);
    command_buffers_writable_.pop_back();

    submission_history_[submission_history_next_] = submission_in_progress_;
    submission_history_next_ =
        (submission_history_next_ + 1) % kSubmissionHistorySize;

    // Mark descriptor pool chains with submission index for reclaim tracking.
    if (resolve_downscale_descriptor_pool_chain_) {
      resolve_downscale_descriptor_pool_chain_->EndSubmission(submission_index);
    }

    submission_open_ = false;

    // Process any query resolves that completed with this submission.
    PumpQueryResolves();
    PumpPendingRetire();
  }

#if XE_PLATFORM_PS5
xps360_swap_handed:  // XPS360 5k (swap async label)
#endif
  if (is_closing_frame) {
    if (cvars::clear_memory_page_state) {
      shared_memory_->SetSystemPageBlocksValidWithGpuDataWritten();
    }

    frame_open_ = false;
    // Submission already closed now, so minus 1.
    closed_frame_submissions_[(frame_current_++) % kMaxFramesInFlight] =
        GetCurrentSubmission() - 1;
    // Backstop for export output no fence or coherency request has asked for,
    // so it can't sit staged indefinitely.
    FlushMemexportStagingReadback();
    EvictOldReadbackStaging();

    if (cache_clear_requested_ && AwaitAllQueueOperationsCompletion()) {
      cache_clear_requested_ = false;

      DestroyScratchBuffer();

      assert_true(command_buffers_submitted_.empty());
      for (const CommandBuffer& command_buffer : command_buffers_writable_) {
        dfn.vkDestroyCommandPool(device, command_buffer.pool, nullptr);
      }
      command_buffers_writable_.clear();

      ClearTransientDescriptorPools();

      uniform_buffer_pool_->ClearCache();

      texture_cache_->ClearCache();

      render_target_cache_->ClearCache();

      // Not clearing the pipeline layouts and the descriptor set layouts as
      // they're referenced by pipelines, which are not destroyed.

      primitive_processor_->ClearCache();

      shared_memory_->ClearCache();
    }
  }

  return true;
}

void VulkanCommandProcessor::ClearTransientDescriptorPools() {
#if XE_PLATFORM_PS5
  // XPS360 5g: the direct table points into the map being cleared.
  std::memset(xps360_free_sets_table_, 0, sizeof(xps360_free_sets_table_));
#endif
  texture_transient_descriptor_sets_free_.clear();
  texture_transient_descriptor_sets_used_.clear();
  transient_descriptor_allocator_textures_.Reset();

  constants_transient_descriptors_free_.clear();
  constants_transient_descriptors_used_.clear();
  for (std::vector<VkDescriptorSet>& transient_descriptors_free :
       single_transient_descriptors_free_) {
    transient_descriptors_free.clear();
  }
  single_transient_descriptors_used_.clear();
  transient_descriptor_allocator_storage_buffer_.Reset();
  transient_descriptor_allocator_storage_buffer_and_image_.Reset();
  transient_descriptor_allocator_uniform_buffer_.Reset();
}

void VulkanCommandProcessor::SplitPendingBarrier() {
  size_t pending_buffer_memory_barrier_count =
      pending_barriers_buffer_memory_barriers_.size();
  size_t pending_image_memory_barrier_count =
      pending_barriers_image_memory_barriers_.size();
  if (!current_pending_barrier_.src_stage_mask &&
      !current_pending_barrier_.dst_stage_mask &&
      current_pending_barrier_.buffer_memory_barriers_offset >=
          pending_buffer_memory_barrier_count &&
      current_pending_barrier_.image_memory_barriers_offset >=
          pending_image_memory_barrier_count) {
    return;
  }
  pending_barriers_.emplace_back(current_pending_barrier_);
  current_pending_barrier_.src_stage_mask = 0;
  current_pending_barrier_.dst_stage_mask = 0;
  current_pending_barrier_.buffer_memory_barriers_offset =
      pending_buffer_memory_barrier_count;
  current_pending_barrier_.image_memory_barriers_offset =
      pending_image_memory_barrier_count;
}

void VulkanCommandProcessor::DestroyScratchBuffer() {
  assert_false(scratch_buffer_used_);

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  scratch_buffer_last_usage_submission_ = 0;
  scratch_buffer_last_access_mask_ = 0;
  scratch_buffer_last_stage_mask_ = 0;
  scratch_buffer_size_ = 0;
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device,
                                         scratch_buffer_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                         scratch_buffer_memory_);
}

void VulkanCommandProcessor::UpdateDynamicState(
    const draw_util::ViewportInfo& viewport_info, bool primitive_polygonal,
    reg::RB_DEPTHCONTROL normalized_depth_control,
    uint32_t draw_resolution_scale_x, uint32_t draw_resolution_scale_y,
    bool depth_bias_in_pixel_shader, bool window_offset_in_edram) {
  xps360_gpt::Scope xps360_gpt_fn(xps360_gpt::kSysConst);  // XPS360 gpt fn dynamic
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  const RegisterFile& regs = *register_file_;

  // Window parameters.
  // http://ftp.tku.edu.tw/NetBSD/NetBSD-current/xsrc/external/mit/xf86-video-ati/dist/src/r600_reg_auto_r6xx.h
  // See r200UpdateWindow:
  // https://github.com/freedreno/mesa/blob/master/src/mesa/drivers/dri/r200/r200_state.c
  auto pa_sc_window_offset = regs.Get<reg::PA_SC_WINDOW_OFFSET>();

  // Viewport.
  VkViewport viewport;
  if (viewport_info.xy_extent[0] && viewport_info.xy_extent[1]) {
    viewport.x = float(viewport_info.xy_offset[0]);
    viewport.y = float(viewport_info.xy_offset[1]);
    viewport.width = float(viewport_info.xy_extent[0]);
    viewport.height = float(viewport_info.xy_extent[1]);
  } else {
    // Vulkan viewport width must be greater than 0.0f, but the Xenia  viewport
    // may be empty for various reasons - set the viewport to outside the
    // framebuffer.
    viewport.x = -1.0f;
    viewport.y = -1.0f;
    viewport.width = 1.0f;
    viewport.height = 1.0f;
  }
  viewport.minDepth = viewport_info.z_min;
  viewport.maxDepth = viewport_info.z_max;
  SetViewport(viewport);

  // Scissor.
  draw_util::Scissor scissor;
  draw_util::GetScissor(regs, scissor, true, window_offset_in_edram);
  // Scale the scissor to match the render target resolution scale
  scissor.offset[0] *= draw_resolution_scale_x;
  scissor.offset[1] *= draw_resolution_scale_y;
  scissor.extent[0] *= draw_resolution_scale_x;
  scissor.extent[1] *= draw_resolution_scale_y;
  VkRect2D scissor_rect;
  scissor_rect.offset.x = int32_t(scissor.offset[0]);
  scissor_rect.offset.y = int32_t(scissor.offset[1]);
  scissor_rect.extent.width = scissor.extent[0];
  scissor_rect.extent.height = scissor.extent[1];
  SetScissor(scissor_rect);

  if (render_target_cache_->GetPath() ==
      RenderTargetCache::Path::kHostRenderTargets) {
    // Depth bias.
    const ui::vulkan::VulkanDevice::Properties& device_properties =
        GetVulkanDevice()->properties();
    const bool depth_bias_force_unorm =
        cvars::vulkan_depth_bias_force_unorm &&
        device_properties.depthBiasControl &&
        device_properties.leastRepresentableValueForceUnormRepresentation &&
        device_properties.depthBiasExact;
    float depth_bias_constant_factor, depth_bias_slope_factor;
    if (depth_bias_in_pixel_shader) {
      depth_bias_constant_factor = 0.0f;
      depth_bias_slope_factor = 0.0f;
    } else {
      draw_util::GetPreferredFacePolygonOffset(regs, primitive_polygonal,
                                               depth_bias_slope_factor,
                                               depth_bias_constant_factor);
      const bool depth_float24 = regs.Get<reg::RB_DEPTH_INFO>().depth_format ==
                                 xenos::DepthRenderTargetFormat::kD24FS8;
      depth_bias_constant_factor *=
          depth_float24 ? draw_util::kD3D10PolygonOffsetFactorFloat24
                        : draw_util::kD3D10PolygonOffsetFactorUnorm24;
      if (depth_bias_force_unorm && depth_float24) {
        // With a constant bias unit, the host 0...0.5 depth range no longer
        // lowers the exponent (see kD3D10PolygonOffsetFactorFloat24).
        depth_bias_constant_factor *= 0.5f;
      }
      // With non-square resolution scaling, make sure the worst-case impact is
      // reverted (slope only along the scaled axis), thus max. Per-draw scale
      // so native draws get the guest bias as is. More bias is better than less
      // bias; less bias means Z fighting with the background is more likely.
      depth_bias_slope_factor *=
          xenos::kPolygonOffsetScaleSubpixelUnit *
          float(std::max(draw_resolution_scale_x, draw_resolution_scale_y));
    }
    // std::memcmp instead of != so in case of NaN, every draw won't be
    // invalidating it.
    dynamic_depth_bias_update_needed_ |=
        std::memcmp(&dynamic_depth_bias_constant_factor_,
                    &depth_bias_constant_factor, sizeof(float)) != 0;
    dynamic_depth_bias_update_needed_ |=
        std::memcmp(&dynamic_depth_bias_slope_factor_, &depth_bias_slope_factor,
                    sizeof(float)) != 0;
    if (dynamic_depth_bias_update_needed_) {
      dynamic_depth_bias_constant_factor_ = depth_bias_constant_factor;
      dynamic_depth_bias_slope_factor_ = depth_bias_slope_factor;
      if (depth_bias_force_unorm) {
        deferred_command_buffer_.CmdVkSetDepthBias2EXT(
            dynamic_depth_bias_constant_factor_, 0.0f,
            dynamic_depth_bias_slope_factor_,
            VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT,
            true);
      } else {
        deferred_command_buffer_.CmdVkSetDepthBias(
            dynamic_depth_bias_constant_factor_, 0.0f,
            dynamic_depth_bias_slope_factor_);
      }
      dynamic_depth_bias_update_needed_ = false;
    }

    // Blend constants.
    float blend_constants[] = {
        regs.Get<float>(XE_GPU_REG_RB_BLEND_RED),
        regs.Get<float>(XE_GPU_REG_RB_BLEND_GREEN),
        regs.Get<float>(XE_GPU_REG_RB_BLEND_BLUE),
        regs.Get<float>(XE_GPU_REG_RB_BLEND_ALPHA),
    };
    dynamic_blend_constants_update_needed_ |=
        std::memcmp(dynamic_blend_constants_, blend_constants,
                    sizeof(float) * 4) != 0;
    if (dynamic_blend_constants_update_needed_) {
      std::memcpy(dynamic_blend_constants_, blend_constants, sizeof(float) * 4);
      deferred_command_buffer_.CmdVkSetBlendConstants(dynamic_blend_constants_);
      dynamic_blend_constants_update_needed_ = false;
    }

    // Stencil masks and references.
    // Due to pretty complex conditions involving registers not directly related
    // to stencil (primitive type, culling), changing the values only when
    // stencil is actually needed. However, due to the way dynamic state needs
    // to be set in Vulkan, which doesn't take into account whether the state
    // actually has effect on drawing, and because the masks and the references
    // are always dynamic in Xenia guest pipelines, they must be set in the
    // command buffer before any draw.
    if (normalized_depth_control.stencil_enable) {
      Register stencil_ref_mask_front_reg, stencil_ref_mask_back_reg;
      if (primitive_polygonal && normalized_depth_control.backface_enable) {
        if (GetVulkanDevice()->properties().separateStencilMaskRef) {
          stencil_ref_mask_front_reg = XE_GPU_REG_RB_STENCILREFMASK;
          stencil_ref_mask_back_reg = XE_GPU_REG_RB_STENCILREFMASK_BF;
        } else {
          // Choose the back face values only if drawing only back faces.
          auto pa_su_sc_mode_cntl = regs.Get<reg::PA_SU_SC_MODE_CNTL>();
          stencil_ref_mask_front_reg =
              (pa_su_sc_mode_cntl.cull_front && !pa_su_sc_mode_cntl.cull_back)
                  ? XE_GPU_REG_RB_STENCILREFMASK_BF
                  : XE_GPU_REG_RB_STENCILREFMASK;
          stencil_ref_mask_back_reg = stencil_ref_mask_front_reg;
        }
      } else {
        stencil_ref_mask_front_reg = XE_GPU_REG_RB_STENCILREFMASK;
        stencil_ref_mask_back_reg = XE_GPU_REG_RB_STENCILREFMASK;
      }
      auto stencil_ref_mask_front =
          regs.Get<reg::RB_STENCILREFMASK>(stencil_ref_mask_front_reg);
      auto stencil_ref_mask_back =
          regs.Get<reg::RB_STENCILREFMASK>(stencil_ref_mask_back_reg);
      // Compare mask.
      dynamic_stencil_compare_mask_front_update_needed_ |=
          dynamic_stencil_compare_mask_front_ !=
          stencil_ref_mask_front.stencilmask;
      dynamic_stencil_compare_mask_front_ = stencil_ref_mask_front.stencilmask;
      dynamic_stencil_compare_mask_back_update_needed_ |=
          dynamic_stencil_compare_mask_back_ !=
          stencil_ref_mask_back.stencilmask;
      dynamic_stencil_compare_mask_back_ = stencil_ref_mask_back.stencilmask;
      // Write mask.
      dynamic_stencil_write_mask_front_update_needed_ |=
          dynamic_stencil_write_mask_front_ !=
          stencil_ref_mask_front.stencilwritemask;
      dynamic_stencil_write_mask_front_ =
          stencil_ref_mask_front.stencilwritemask;
      dynamic_stencil_write_mask_back_update_needed_ |=
          dynamic_stencil_write_mask_back_ !=
          stencil_ref_mask_back.stencilwritemask;
      dynamic_stencil_write_mask_back_ = stencil_ref_mask_back.stencilwritemask;
      // Reference.
      dynamic_stencil_reference_front_update_needed_ |=
          dynamic_stencil_reference_front_ != stencil_ref_mask_front.stencilref;
      dynamic_stencil_reference_front_ = stencil_ref_mask_front.stencilref;
      dynamic_stencil_reference_back_update_needed_ |=
          dynamic_stencil_reference_back_ != stencil_ref_mask_back.stencilref;
      dynamic_stencil_reference_back_ = stencil_ref_mask_back.stencilref;
    }
    // Using VK_STENCIL_FACE_FRONT_AND_BACK for higher safety when running on
    // the Vulkan portability subset without separateStencilMaskRef.
    if (dynamic_stencil_compare_mask_front_update_needed_ ||
        dynamic_stencil_compare_mask_back_update_needed_) {
      if (dynamic_stencil_compare_mask_front_ ==
          dynamic_stencil_compare_mask_back_) {
        deferred_command_buffer_.CmdVkSetStencilCompareMask(
            VK_STENCIL_FACE_FRONT_AND_BACK,
            dynamic_stencil_compare_mask_front_);
      } else {
        if (dynamic_stencil_compare_mask_front_update_needed_) {
          deferred_command_buffer_.CmdVkSetStencilCompareMask(
              VK_STENCIL_FACE_FRONT_BIT, dynamic_stencil_compare_mask_front_);
        }
        if (dynamic_stencil_compare_mask_back_update_needed_) {
          deferred_command_buffer_.CmdVkSetStencilCompareMask(
              VK_STENCIL_FACE_BACK_BIT, dynamic_stencil_compare_mask_back_);
        }
      }
      dynamic_stencil_compare_mask_front_update_needed_ = false;
      dynamic_stencil_compare_mask_back_update_needed_ = false;
    }
    if (dynamic_stencil_write_mask_front_update_needed_ ||
        dynamic_stencil_write_mask_back_update_needed_) {
      if (dynamic_stencil_write_mask_front_ ==
          dynamic_stencil_write_mask_back_) {
        deferred_command_buffer_.CmdVkSetStencilWriteMask(
            VK_STENCIL_FACE_FRONT_AND_BACK, dynamic_stencil_write_mask_front_);
      } else {
        if (dynamic_stencil_write_mask_front_update_needed_) {
          deferred_command_buffer_.CmdVkSetStencilWriteMask(
              VK_STENCIL_FACE_FRONT_BIT, dynamic_stencil_write_mask_front_);
        }
        if (dynamic_stencil_write_mask_back_update_needed_) {
          deferred_command_buffer_.CmdVkSetStencilWriteMask(
              VK_STENCIL_FACE_BACK_BIT, dynamic_stencil_write_mask_back_);
        }
      }
      dynamic_stencil_write_mask_front_update_needed_ = false;
      dynamic_stencil_write_mask_back_update_needed_ = false;
    }
    if (dynamic_stencil_reference_front_update_needed_ ||
        dynamic_stencil_reference_back_update_needed_) {
      if (dynamic_stencil_reference_front_ == dynamic_stencil_reference_back_) {
        deferred_command_buffer_.CmdVkSetStencilReference(
            VK_STENCIL_FACE_FRONT_AND_BACK, dynamic_stencil_reference_front_);
      } else {
        if (dynamic_stencil_reference_front_update_needed_) {
          deferred_command_buffer_.CmdVkSetStencilReference(
              VK_STENCIL_FACE_FRONT_BIT, dynamic_stencil_reference_front_);
        }
        if (dynamic_stencil_reference_back_update_needed_) {
          deferred_command_buffer_.CmdVkSetStencilReference(
              VK_STENCIL_FACE_BACK_BIT, dynamic_stencil_reference_back_);
        }
      }
      dynamic_stencil_reference_front_update_needed_ = false;
      dynamic_stencil_reference_back_update_needed_ = false;
    }
  }

  // TODO(Triang3l): VK_EXT_extended_dynamic_state and
  // VK_EXT_extended_dynamic_state2.
}

void VulkanCommandProcessor::UpdateSystemConstantValues(
    bool primitive_polygonal,
    const PrimitiveProcessor::ProcessingResult& primitive_processing_result,
    bool shader_32bit_index_dma, const draw_util::ViewportInfo& viewport_info,
    uint32_t used_texture_mask, reg::RB_DEPTHCONTROL normalized_depth_control,
    uint32_t normalized_color_mask,
    const draw_util::HostDepthPolygonOffset* host_depth_polygon_offset,
    int32_t window_offset_tiles) {
  xps360_gpt::Scope xps360_gpt_fn(xps360_gpt::kSysConst);  // XPS360 gpt fn sysconst
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES
#if XE_PLATFORM_PS5
  {
    // XPS360 3e: state part unchanged (textures per draw) -> refresh only the per-draw fields.
    Xps360ScStateKey key;
    std::memset(&key, 0, sizeof(key));
    key.primitive_polygonal = primitive_polygonal;
    key.shader_32bit_index_dma = shader_32bit_index_dma;
    key.host_vertex_shader_type =
        uint32_t(primitive_processing_result.host_vertex_shader_type);
    key.index_buffer_type = uint32_t(primitive_processing_result.index_buffer_type);
    key.used_texture_mask = used_texture_mask;
    key.depth_control = normalized_depth_control.value;
    key.color_mask = normalized_color_mask;
    key.window_offset_tiles = window_offset_tiles;
    key.has_depth_offset = host_depth_polygon_offset != nullptr;
    if (host_depth_polygon_offset) {
      static_assert(sizeof(key.depth_offset) >= sizeof(*host_depth_polygon_offset));
      std::memcpy(key.depth_offset, host_depth_polygon_offset,
                  sizeof(*host_depth_polygon_offset));
    }
    static_assert(sizeof(key.viewport) >= sizeof(viewport_info));
    std::memcpy(key.viewport, &viewport_info, sizeof(viewport_info));
    // Why the fast path missed (counted, 3e diagnostics).
    // XPS360 4e (key compare): once, inline (off: two memcmp calls).
    static_assert(sizeof(key) % 4 == 0);
    const bool xps360_key_once = cvars::ps5_sysconst_key_once;
    const bool xps360_key_same =
        xps360_key_once && xps360_sc_valid_ &&
        Xps360WordsEqual(&key, &xps360_sc_key_, sizeof(key));
    const bool xps360_ds_sc_clean = Xps360DsScClean();  // XPS360 DS 3e gen
    if (!xps360_ds_sc_clean) xps360_stats::Add(xps360_stats::sc_miss_state, 1);
    else if (xps360_sc_valid_ &&
             (xps360_key_once
                  ? !xps360_key_same
                  : std::memcmp(&key, &xps360_sc_key_, sizeof(key)) != 0))
      xps360_stats::Add(xps360_stats::sc_miss_key, 1);
    const bool state_same =
        cvars::ps5_sysconst_split && xps360_ds_sc_clean && xps360_sc_valid_ &&
        xps360_sc_resolves_ == xps360_resolve_counter_ &&
        !zpd_counter_index_force_update_ &&
        !active_segment_.report_measuring() &&
        !primitive_processing_result.IsTessellated() &&
        // XPS360 dt-k fast: the line flags follow the guest primitive type.
        !xps360_dtk::IsLineVs(
            primitive_processing_result.host_vertex_shader_type) &&
        (xps360_key_once ? xps360_key_same
                         : !std::memcmp(&key, &xps360_sc_key_, sizeof(key)));
    const bool fetch_written = xps360_fetch_written_;
    xps360_fetch_written_ = false;
    if (state_same) {
      bool dirty = false;
      if (fetch_written) {
        // Textures changed: their signs, scale bits, host swizzles and
        // resolution-scaled bits, as in the full update below.
        uint32_t textures_remaining = used_texture_mask;
        uint32_t texture_index;
        uint32_t textures_resolved = 0;
        const bool shader_swizzle =
            !GetVulkanDevice()->properties().imageViewFormatSwizzle;
        while (xe::bit_scan_forward(textures_remaining, &texture_index)) {
          textures_remaining &= ~(UINT32_C(1) << texture_index);
          uint32_t& signs_uint =
              system_constants_.texture_swizzled_signs[texture_index >> 2];
          const uint32_t signs_shift = 8 * (texture_index & 3);
          const uint32_t signs_shifted =
              uint32_t(texture_cache_->GetActiveTextureSwizzledSigns(
                  texture_index))
              << signs_shift;
          const uint32_t signs_mask = ((UINT32_C(1) << 8) - 1) << signs_shift;
          dirty |= (signs_uint & signs_mask) != signs_shifted;
          signs_uint = (signs_uint & ~signs_mask) | signs_shifted;
          const uint32_t scale_bits =
              texture_cache_->GetActiveIntegerScaleBits(texture_index);
          dirty |= system_constants_.texture_integer_scale_bits[texture_index] !=
                   scale_bits;
          system_constants_.texture_integer_scale_bits[texture_index] =
              scale_bits;
          if (shader_swizzle) {
            uint32_t& swz_uint =
                system_constants_.texture_swizzles[texture_index >> 1];
            const uint32_t swz_shift = 12 * (texture_index & 1);
            const uint32_t swz_shifted =
                uint32_t(texture_cache_->GetActiveTextureHostSwizzle(
                    texture_index))
                << swz_shift;
            const uint32_t swz_mask = ((UINT32_C(1) << 12) - 1) << swz_shift;
            dirty |= (swz_uint & swz_mask) != swz_shifted;
            swz_uint = (swz_uint & ~swz_mask) | swz_shifted;
          }
          textures_resolved |=
              uint32_t(texture_cache_->IsActiveTextureResolutionScaled(
                  texture_index))
              << texture_index;
        }
        dirty |= system_constants_.textures_resolved != textures_resolved;
        system_constants_.textures_resolved = textures_resolved;
      }
      if (system_constants_.flags &
          (SpirvShaderTranslator::kSysFlag_VertexIndexLoad |
           SpirvShaderTranslator::kSysFlag_ComputeOrPrimitiveVertexIndexLoad)) {
        dirty |= system_constants_.vertex_index_load_address !=
                 primitive_processing_result.guest_index_base;
        system_constants_.vertex_index_load_address =
            primitive_processing_result.guest_index_base;
      }
      const bool is_vs_expansion_draw =
          primitive_processing_result.host_vertex_shader_type ==
              Shader::HostVertexShaderType::kPointListAsTriangleStrip ||
          primitive_processing_result.host_vertex_shader_type ==
              Shader::HostVertexShaderType::kRectangleListAsTriangleStrip ||
          xps360_dtk::IsLineVs(  // XPS360 dt-k count 3e
              primitive_processing_result.host_vertex_shader_type);
      const uint32_t vertex_index_count =
          is_vs_expansion_draw
              ? primitive_processing_result.guest_draw_vertex_count
              : primitive_processing_result.host_draw_vertex_count;
      // XPS360 4g (count lazy, 3e path): only the shaders below read it.
      const bool xps360_count_read =
          !cvars::ps5_sysconst_count_lazy ||
          primitive_processing_result.host_vertex_shader_type !=
              Shader::HostVertexShaderType::kVertex ||
          !GetVulkanDevice()->properties().fullDrawIndexUint32 ||
          (system_constants_.flags &
           (SpirvShaderTranslator::kSysFlag_VertexIndexLoad |
            SpirvShaderTranslator::kSysFlag_ComputeOrPrimitiveVertexIndexLoad));
      if (xps360_count_read) {
        dirty |= xps360_sc_count_stale_ ||
                 system_constants_.vertex_index_count != vertex_index_count;
      } else if (system_constants_.vertex_index_count != vertex_index_count) {
        xps360_sc_count_stale_ = true;
        ++xps360_g4_count_lazy_;
      }
      system_constants_.vertex_index_count = vertex_index_count;
      dirty |= system_constants_.vertex_index_endian !=
               primitive_processing_result.host_shader_index_endian;
      system_constants_.vertex_index_endian =
          primitive_processing_result.host_shader_index_endian;
      if (dirty) {
        current_constant_buffers_up_to_date_ &=
            ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferSystem);
      }
      xps360_stats::Add(xps360_stats::sysconst_skips, 1);
      ++xps360_ds_n_[xps360_ds::kScSkip];  // XPS360 DS count 3e
      return;
    }
    xps360_sc_key_ = key;
    xps360_sc_valid_ = true;
    Xps360DsScStore();  // XPS360 DS 3e store
    xps360_sc_resolves_ = xps360_resolve_counter_;
  }
#endif

  const RegisterFile& regs = *register_file_;
  auto pa_cl_vte_cntl = regs.Get<reg::PA_CL_VTE_CNTL>();
  auto rb_alpha_ref = regs.Get<float>(XE_GPU_REG_RB_ALPHA_REF);
  auto rb_colorcontrol = regs.Get<reg::RB_COLORCONTROL>();
  auto rb_depth_info = regs.Get<reg::RB_DEPTH_INFO>();
  auto rb_surface_info = regs.Get<reg::RB_SURFACE_INFO>();
  auto vgt_draw_initiator = regs.Get<reg::VGT_DRAW_INITIATOR>();
  auto vgt_indx_offset = regs.Get<int32_t>(XE_GPU_REG_VGT_INDX_OFFSET);

  bool edram_fragment_shader_interlock =
      render_target_cache_->GetPath() ==
      RenderTargetCache::Path::kPixelShaderInterlock;
  // Resolution scale of this draw.
  // 1x1 with draw_resolution_scale_threshold (FSI only).
  uint32_t draw_resolution_scale_x = render_target_cache_->GetDrawScaleX();
  uint32_t draw_resolution_scale_y = render_target_cache_->GetDrawScaleY();

  // Get the color info register values for each render target. Also, for FSI,
  // exclude components that don't exist in the format from the write mask.
  // Don't exclude fully overlapping render targets, however - two render
  // targets with the same base address are used in the lighting pass of
  // 4D5307E6, for example, with the needed one picked with dynamic control
  // flow.
  // The color info registers are also read by the non-FSI gamma flag and color
  // exponent bias below.
  reg::RB_COLOR_INFO color_infos[xenos::kMaxColorRenderTargets];
  for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
    color_infos[i] = regs.Get<reg::RB_COLOR_INFO>(
        reg::RB_COLOR_INFO::rt_register_indices[i]);
  }

  bool dirty = false;

  // Flags.
  uint32_t flags = 0;
  // Vertex index shader loading.
  if (shader_32bit_index_dma) {
    flags |= SpirvShaderTranslator::kSysFlag_VertexIndexLoad;
  }
  if (primitive_processing_result.index_buffer_type ==
      PrimitiveProcessor::ProcessedIndexBufferType::kHostBuiltinForDMA) {
    flags |= SpirvShaderTranslator::kSysFlag_ComputeOrPrimitiveVertexIndexLoad;
    if (vgt_draw_initiator.index_size == xenos::IndexFormat::kInt32) {
      flags |= SpirvShaderTranslator ::
          kSysFlag_ComputeOrPrimitiveVertexIndexLoad32Bit;
    }
  }
  // W0 division control.
  // http://www.x.org/docs/AMD/old/evergreen_3D_registers_v2.pdf
  // 8: VTX_XY_FMT = true: the incoming XY have already been multiplied by 1/W0.
  //               = false: multiply the X, Y coordinates by 1/W0.
  // 9: VTX_Z_FMT = true: the incoming Z has already been multiplied by 1/W0.
  //              = false: multiply the Z coordinate by 1/W0.
  // 10: VTX_W0_FMT = true: the incoming W0 is not 1/W0. Perform the reciprocal
  //                        to get 1/W0.
  if (pa_cl_vte_cntl.vtx_xy_fmt) {
    flags |= SpirvShaderTranslator::kSysFlag_XYDividedByW;
  }
  if (pa_cl_vte_cntl.vtx_z_fmt) {
    flags |= SpirvShaderTranslator::kSysFlag_ZDividedByW;
  }
  if (pa_cl_vte_cntl.vtx_w0_fmt) {
    flags |= SpirvShaderTranslator::kSysFlag_WNotReciprocal;
  }
  // Whether the primitive is polygonal, and gl_FrontFacing matters.
  if (primitive_polygonal) {
    flags |= SpirvShaderTranslator::kSysFlag_PrimitivePolygonal;
  }
  // Primitive type.
  if (draw_util::IsPrimitiveLine(regs)) {
    flags |= SpirvShaderTranslator::kSysFlag_PrimitiveLine;
  }
  // MSAA sample count.
  flags |= uint32_t(rb_surface_info.msaa_samples)
           << SpirvShaderTranslator::kSysFlag_MsaaSamples_Shift;
  // Depth format.
  if (rb_depth_info.depth_format == xenos::DepthRenderTargetFormat::kD24FS8) {
    flags |= SpirvShaderTranslator::kSysFlag_DepthFloat24;
  }
  // Alpha test.
  xenos::CompareFunction alpha_test_function =
      rb_colorcontrol.alpha_test_enable ? rb_colorcontrol.alpha_func
                                        : xenos::CompareFunction::kAlways;
  flags |= uint32_t(alpha_test_function)
           << SpirvShaderTranslator::kSysFlag_AlphaPassIfLess_Shift;
  // Gamma writing. When gamma is stored as unorm16, the host render target
  // holds linear values (blended in linear space) and the linear -> gamma
  // encode happens on the EDRAM store, so the pixel shader must not pre-encode.
  if (!edram_fragment_shader_interlock &&
      !render_target_cache_->gamma_render_target_as_unorm16()) {
    for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
      if (color_infos[i].color_format ==
          xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA) {
        flags |= SpirvShaderTranslator::kSysFlag_ConvertColor0ToGamma << i;
      }
    }
  }
#if XE_PLATFORM_PS5
  // XPS360 3h: 7e3 colour targets get the Xbox 360 clamp in the pixel shader.
  if (!edram_fragment_shader_interlock && cvars::ps5_clamp_7e3) {
    for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
      if (color_infos[i].color_format ==
              xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT ||
          color_infos[i].color_format ==
              xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16) {
        flags |= SpirvShaderTranslator::kSysFlag_Color0Is7e3 << i;
      }
    }
  }
#endif
  if (edram_fragment_shader_interlock) {
    // Fragment shader interlock (EDRAM ROP) flag bits and EDRAM constants. The
    // ZPD occlusion counter slot is selected here from Vulkan-specific query
    // state and passed into the shared helper.
    uint32_t zpd_fsi_counter_index = UINT32_MAX;
    if (active_query_index_ != UINT32_MAX && active_query_is_fsi_ &&
        host_query_pool_->counter_initialized()) {
      zpd_fsi_counter_index = active_query_index_;
      if (active_segment_.viz.generation != kInvalidVIZGeneration) {
        zpd_fsi_counter_index |= XenosZPDReport::kCounterIndexFirstCopyOnly;
      }
    }
    dirty |= zpd_counter_index_force_update_;
    zpd_counter_index_force_update_ = false;
    WriteFragmentShaderInterlockSystemConstants(
        system_constants_, flags, dirty, regs, primitive_polygonal,
        normalized_depth_control, normalized_color_mask,
        draw_resolution_scale_x, draw_resolution_scale_y, zpd_fsi_counter_index,
        window_offset_tiles);
  } else {
    // Hybrid queries on the host render target path count pre-test coverage
    // into the same counter slot from the pixel shader.
    uint32_t zpd_counter_index = UINT32_MAX;
    if (active_query_index_ != UINT32_MAX && active_segment_.hybrid &&
        host_query_pool_->counter_initialized()) {
      zpd_counter_index = active_query_index_;
    }
    dirty |= zpd_counter_index_force_update_ ||
             system_constants_.zpd_fsi_counter_index != zpd_counter_index;
    system_constants_.zpd_fsi_counter_index = zpd_counter_index;
    zpd_counter_index_force_update_ = false;
  }
  // XPS360 dt-k flags: list / strip / loop of a VS-expanded wide line.
  if (xps360_dtk::IsLineVs(primitive_processing_result.host_vertex_shader_type)) {
    flags |= xps360_dtk::LineFlags(vgt_draw_initiator.prim_type);
  }
  dirty |= system_constants_.flags != flags;
  system_constants_.flags = flags;

  // Index buffer address for loading in the shaders.
  if (flags &
      (SpirvShaderTranslator::kSysFlag_VertexIndexLoad |
       SpirvShaderTranslator::kSysFlag_ComputeOrPrimitiveVertexIndexLoad)) {
    dirty |= system_constants_.vertex_index_load_address !=
             primitive_processing_result.guest_index_base;
    system_constants_.vertex_index_load_address =
        primitive_processing_result.guest_index_base;
  }

  // Guest-side vertex index count, used for bounds-safe shared-memory loads in
  // VS expansion (kPointListAsTriangleStrip / kRectangleListAsTriangleStrip)
  // and in the full 32-bit index DMA load path. Out-of-bounds lanes read 0
  // instead of random memory, which otherwise produces scattered/skewed
  // geometry when expansion fans out past the guest draw count.
  const bool is_vs_expansion_draw =
      primitive_processing_result.host_vertex_shader_type ==
          Shader::HostVertexShaderType::kPointListAsTriangleStrip ||
      primitive_processing_result.host_vertex_shader_type ==
          Shader::HostVertexShaderType::kRectangleListAsTriangleStrip ||
      xps360_dtk::IsLineVs(  // XPS360 dt-k count full
          primitive_processing_result.host_vertex_shader_type);
  const uint32_t vertex_index_count =
      is_vs_expansion_draw ? primitive_processing_result.guest_draw_vertex_count
                           : primitive_processing_result.host_draw_vertex_count;
#if XE_PLATFORM_PS5
  {
    // XPS360 4g (count lazy, full path).
    const bool xps360_count_read =
        !cvars::ps5_sysconst_count_lazy ||
        primitive_processing_result.host_vertex_shader_type !=
            Shader::HostVertexShaderType::kVertex ||
        !GetVulkanDevice()->properties().fullDrawIndexUint32 ||
        (flags &
         (SpirvShaderTranslator::kSysFlag_VertexIndexLoad |
          SpirvShaderTranslator::kSysFlag_ComputeOrPrimitiveVertexIndexLoad));
    if (xps360_count_read) {
      dirty |= xps360_sc_count_stale_ ||
               system_constants_.vertex_index_count != vertex_index_count;
    } else if (system_constants_.vertex_index_count != vertex_index_count) {
      xps360_sc_count_stale_ = true;
      ++xps360_g4_count_lazy_;
    }
  }
#else
  dirty |= system_constants_.vertex_index_count != vertex_index_count;
#endif
  system_constants_.vertex_index_count = vertex_index_count;

  // Index or tessellation edge factor buffer endianness.
  dirty |= system_constants_.vertex_index_endian !=
           primitive_processing_result.host_shader_index_endian;
  system_constants_.vertex_index_endian =
      primitive_processing_result.host_shader_index_endian;

  // Vertex index offset.
  dirty |= system_constants_.vertex_base_index != vgt_indx_offset;
  system_constants_.vertex_base_index = vgt_indx_offset;

  // Conversion to host normalized device coordinates.
  for (uint32_t i = 0; i < 3; ++i) {
    dirty |= system_constants_.ndc_scale[i] != viewport_info.ndc_scale[i];
    dirty |= system_constants_.ndc_offset[i] != viewport_info.ndc_offset[i];
    system_constants_.ndc_scale[i] = viewport_info.ndc_scale[i];
    system_constants_.ndc_offset[i] = viewport_info.ndc_offset[i];
  }

  float guard_band_clip_adj[] = {
      regs.Get<float>(XE_GPU_REG_PA_CL_GB_HORZ_CLIP_ADJ),
      regs.Get<float>(XE_GPU_REG_PA_CL_GB_VERT_CLIP_ADJ)};
  float guard_band_discard_adj[] = {
      regs.Get<float>(XE_GPU_REG_PA_CL_GB_HORZ_DISC_ADJ),
      regs.Get<float>(XE_GPU_REG_PA_CL_GB_VERT_DISC_ADJ)};
  for (uint32_t i = 0; i < 2; ++i) {
    dirty |= system_constants_.guard_band_clip_adj[i] != guard_band_clip_adj[i];
    system_constants_.guard_band_clip_adj[i] = guard_band_clip_adj[i];
    dirty |= system_constants_.guard_band_discard_adj[i] !=
             guard_band_discard_adj[i];
    system_constants_.guard_band_discard_adj[i] = guard_band_discard_adj[i];
  }

  // User clip planes, for vertex and domain shaders.
  auto pa_cl_clip_cntl = regs.Get<reg::PA_CL_CLIP_CNTL>();
  if (!pa_cl_clip_cntl.clip_disable && pa_cl_clip_cntl.ucp_ena) {
    float* user_clip_plane_write_ptr = system_constants_.user_clip_planes[0];
    uint32_t user_clip_planes_remaining = pa_cl_clip_cntl.ucp_ena;
    uint32_t user_clip_plane_index;
    while (xe::bit_scan_forward(user_clip_planes_remaining,
                                &user_clip_plane_index)) {
      user_clip_planes_remaining =
          xe::clear_lowest_bit(user_clip_planes_remaining);
      // Validate plane index is within bounds (0-5).
      assert(user_clip_plane_index < 6);
      if (user_clip_plane_index >= 6) {
        continue;
      }
      const void* user_clip_plane_regs =
          &regs[XE_GPU_REG_PA_CL_UCP_0_X + user_clip_plane_index * 4];
      if (std::memcmp(user_clip_plane_write_ptr, user_clip_plane_regs,
                      4 * sizeof(float))) {
        dirty = true;
        std::memcpy(user_clip_plane_write_ptr, user_clip_plane_regs,
                    4 * sizeof(float));
      }
      user_clip_plane_write_ptr += 4;
    }
  } else {
    constexpr float kZeroPlanes[6][4] = {};
    // XPS360 4e (zero planes): inline with ps5_sysconst_key_once.
    if (cvars::ps5_sysconst_key_once
            ? !Xps360WordsEqual(system_constants_.user_clip_planes, kZeroPlanes,
                                sizeof(system_constants_.user_clip_planes))
            : std::memcmp(system_constants_.user_clip_planes, kZeroPlanes,
                          sizeof(system_constants_.user_clip_planes)) != 0) {
      dirty = true;
      std::memset(system_constants_.user_clip_planes, 0,
                  sizeof(system_constants_.user_clip_planes));
    }
  }

  // Window offset carried in the EDRAM bases.
  float param_gen_window_offset[2] = {0.0f, 0.0f};
  if (window_offset_tiles) {
    auto pa_sc_window_offset = regs.Get<reg::PA_SC_WINDOW_OFFSET>();
    param_gen_window_offset[0] = float(pa_sc_window_offset.window_x_offset);
    param_gen_window_offset[1] = float(pa_sc_window_offset.window_y_offset);
  }
  for (uint32_t i = 0; i < 2; ++i) {
    dirty |= system_constants_.param_gen_window_offset[i] !=
             param_gen_window_offset[i];
    system_constants_.param_gen_window_offset[i] = param_gen_window_offset[i];
  }

  // Tessellation constants. The factor range has 1.0 added per Xbox 360 docs.
  // fractional_even partitioning needs a minimum of 2.0.
  {
    float tess_min = regs.Get<float>(XE_GPU_REG_VGT_HOS_MIN_TESS_LEVEL) + 1.0f;
    float tess_max = regs.Get<float>(XE_GPU_REG_VGT_HOS_MAX_TESS_LEVEL) + 1.0f;
    dirty |= system_constants_.tessellation_factor_range[0] != tess_min;
    dirty |= system_constants_.tessellation_factor_range[1] != tess_max;
    system_constants_.tessellation_factor_range[0] = tess_min;
    system_constants_.tessellation_factor_range[1] = tess_max;
    uint32_t tess_vie = static_cast<uint32_t>(
        primitive_processing_result.host_shader_index_endian);
    uint32_t tess_vio = regs[XE_GPU_REG_VGT_INDX_OFFSET];
    uint32_t tess_vmin = regs[XE_GPU_REG_VGT_MIN_VTX_INDX];
    uint32_t tess_vmax = regs[XE_GPU_REG_VGT_MAX_VTX_INDX];
    dirty |= system_constants_.tessellation_vertex_index_endian != tess_vie;
    dirty |= system_constants_.tessellation_vertex_index_offset != tess_vio;
    dirty |=
        system_constants_.tessellation_vertex_index_min_max[0] != tess_vmin;
    dirty |=
        system_constants_.tessellation_vertex_index_min_max[1] != tess_vmax;
    system_constants_.tessellation_vertex_index_endian = tess_vie;
    system_constants_.tessellation_vertex_index_offset = tess_vio;
    system_constants_.tessellation_vertex_index_min_max[0] = tess_vmin;
    system_constants_.tessellation_vertex_index_min_max[1] = tess_vmax;
  }

  // Point size, and the NDC size of a guest pixel, which the line geometry
  // shader also uses to expand resolution-scaled lines to 1 guest pixel wide.
  if (vgt_draw_initiator.prim_type == xenos::PrimitiveType::kPointList ||
      vgt_draw_initiator.prim_type == xenos::PrimitiveType::kLineList ||
      vgt_draw_initiator.prim_type == xenos::PrimitiveType::kLineStrip ||
      vgt_draw_initiator.prim_type == xenos::PrimitiveType::kLineLoop) {
    auto pa_su_point_minmax = regs.Get<reg::PA_SU_POINT_MINMAX>();
    auto pa_su_point_size = regs.Get<reg::PA_SU_POINT_SIZE>();
    float point_vertex_diameter_min =
        float(pa_su_point_minmax.min_size) * (2.0f / 16.0f);
    float point_vertex_diameter_max =
        float(pa_su_point_minmax.max_size) * (2.0f / 16.0f);
    float point_constant_diameter_x =
        float(pa_su_point_size.width) * (2.0f / 16.0f);
    float point_constant_diameter_y =
        float(pa_su_point_size.height) * (2.0f / 16.0f);
    dirty |= system_constants_.point_vertex_diameter_min !=
             point_vertex_diameter_min;
    dirty |= system_constants_.point_vertex_diameter_max !=
             point_vertex_diameter_max;
    dirty |= system_constants_.point_constant_diameter[0] !=
             point_constant_diameter_x;
    dirty |= system_constants_.point_constant_diameter[1] !=
             point_constant_diameter_y;
    system_constants_.point_vertex_diameter_min = point_vertex_diameter_min;
    system_constants_.point_vertex_diameter_max = point_vertex_diameter_max;
    system_constants_.point_constant_diameter[0] = point_constant_diameter_x;
    system_constants_.point_constant_diameter[1] = point_constant_diameter_y;
    // 2 because 1 in the NDC is half of the viewport's axis, 0.5 for diameter
    // to radius conversion to avoid multiplying the per-vertex diameter by an
    // additional constant in the shader.
    float point_screen_diameter_to_ndc_radius_x =
        (/* 0.5f * 2.0f * */ float(draw_resolution_scale_x)) /
        std::max(viewport_info.xy_extent[0], uint32_t(1));
    float point_screen_diameter_to_ndc_radius_y =
        (/* 0.5f * 2.0f * */ float(draw_resolution_scale_y)) /
        std::max(viewport_info.xy_extent[1], uint32_t(1));
    dirty |= system_constants_.point_screen_diameter_to_ndc_radius[0] !=
             point_screen_diameter_to_ndc_radius_x;
    dirty |= system_constants_.point_screen_diameter_to_ndc_radius[1] !=
             point_screen_diameter_to_ndc_radius_y;
    system_constants_.point_screen_diameter_to_ndc_radius[0] =
        point_screen_diameter_to_ndc_radius_x;
    system_constants_.point_screen_diameter_to_ndc_radius[1] =
        point_screen_diameter_to_ndc_radius_y;
  }

  // Texture signedness / gamma.
  {
    uint32_t textures_remaining = used_texture_mask;
    uint32_t texture_index;
    while (xe::bit_scan_forward(textures_remaining, &texture_index)) {
      textures_remaining &= ~(UINT32_C(1) << texture_index);
      uint32_t& texture_signs_uint =
          system_constants_.texture_swizzled_signs[texture_index >> 2];
      uint32_t texture_signs_shift = 8 * (texture_index & 3);
      uint8_t texture_signs =
          texture_cache_->GetActiveTextureSwizzledSigns(texture_index);
      uint32_t texture_signs_shifted = uint32_t(texture_signs)
                                       << texture_signs_shift;
      uint32_t texture_signs_mask = ((UINT32_C(1) << 8) - 1)
                                    << texture_signs_shift;
      dirty |=
          (texture_signs_uint & texture_signs_mask) != texture_signs_shifted;
      texture_signs_uint =
          (texture_signs_uint & ~texture_signs_mask) | texture_signs_shifted;
      uint32_t texture_integer_scale_bits =
          texture_cache_->GetActiveIntegerScaleBits(texture_index);
      dirty |= system_constants_.texture_integer_scale_bits[texture_index] !=
               texture_integer_scale_bits;
      system_constants_.texture_integer_scale_bits[texture_index] =
          texture_integer_scale_bits;
    }
  }

  // Texture host swizzle in the shader.
  if (!GetVulkanDevice()->properties().imageViewFormatSwizzle) {
    uint32_t textures_remaining = used_texture_mask;
    uint32_t texture_index;
    while (xe::bit_scan_forward(textures_remaining, &texture_index)) {
      textures_remaining &= ~(UINT32_C(1) << texture_index);
      uint32_t& texture_swizzles_uint =
          system_constants_.texture_swizzles[texture_index >> 1];
      uint32_t texture_swizzle_shift = 12 * (texture_index & 1);
      uint32_t texture_swizzle =
          texture_cache_->GetActiveTextureHostSwizzle(texture_index);
      uint32_t texture_swizzle_shifted = uint32_t(texture_swizzle)
                                         << texture_swizzle_shift;
      uint32_t texture_swizzle_mask = ((UINT32_C(1) << 12) - 1)
                                      << texture_swizzle_shift;
      dirty |= (texture_swizzles_uint & texture_swizzle_mask) !=
               texture_swizzle_shifted;
      texture_swizzles_uint = (texture_swizzles_uint & ~texture_swizzle_mask) |
                              texture_swizzle_shifted;
    }
  }

  // Textures resolution scaled - which textures are from scaled resolve
  // operations.
  {
    uint32_t textures_resolved = 0;
    uint32_t textures_remaining = used_texture_mask;
    uint32_t texture_index;
    while (xe::bit_scan_forward(textures_remaining, &texture_index)) {
      textures_remaining &= ~(UINT32_C(1) << texture_index);
      textures_resolved |=
          uint32_t(
              texture_cache_->IsActiveTextureResolutionScaled(texture_index))
          << texture_index;
    }
    dirty |= system_constants_.textures_resolved != textures_resolved;
    system_constants_.textures_resolved = textures_resolved;
  }

  // Alpha test.
  dirty |= system_constants_.alpha_test_reference != rb_alpha_ref;
  system_constants_.alpha_test_reference = rb_alpha_ref;

  // Alpha to coverage.
  uint32_t alpha_to_mask = rb_colorcontrol.alpha_to_mask_enable
                               ? (rb_colorcontrol.value >> 24) | (1 << 8)
                               : 0;
  dirty |= system_constants_.alpha_to_mask != alpha_to_mask;
  system_constants_.alpha_to_mask = alpha_to_mask;

  // Color exponent bias.
  for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
    reg::RB_COLOR_INFO color_info = color_infos[i];
    // Exponent bias is in bits 20:25 of RB_COLOR_INFO.
    int32_t color_exp_bias = color_info.color_exp_bias;
    float color_exp_bias_scale;
    *reinterpret_cast<int32_t*>(&color_exp_bias_scale) =
        UINT32_C(0x3F800000) + (color_exp_bias << 23);
    if (render_target_cache_->GetPath() ==
            RenderTargetCache::Path::kHostRenderTargets &&
        (color_info.color_format == xenos::ColorRenderTargetFormat::k_16_16 &&
             !render_target_cache_->IsFixedRG16TruncatedToMinus1To1() ||
         color_info.color_format ==
                 xenos::ColorRenderTargetFormat::k_16_16_16_16 &&
             !render_target_cache_->IsFixedRGBA16TruncatedToMinus1To1())) {
      // Remap to -1...1 by scaling the output values by 1024/32767, losing
      // blending correctness, but getting the full range apart from -32,
      // which SNORM folds into -32767/1024.
      color_exp_bias_scale *= 1024.0f / 32767.0f;
    }
    dirty |= system_constants_.color_exp_bias[i] != color_exp_bias_scale;
    system_constants_.color_exp_bias[i] = color_exp_bias_scale;
  }

  if (!edram_fragment_shader_interlock && host_depth_polygon_offset) {
    draw_util::HostDepthPolygonOffset polygon_offset =
        *host_depth_polygon_offset;
    float scale_factor =
        float(std::max(draw_resolution_scale_x, draw_resolution_scale_y));
    polygon_offset.front_scale *= scale_factor;
    polygon_offset.back_scale *= scale_factor;
    dirty |= system_constants_.edram_poly_offset_front_scale !=
             polygon_offset.front_scale;
    system_constants_.edram_poly_offset_front_scale =
        polygon_offset.front_scale;
    dirty |= system_constants_.edram_poly_offset_front_offset !=
             polygon_offset.front_offset;
    system_constants_.edram_poly_offset_front_offset =
        polygon_offset.front_offset;
    dirty |= system_constants_.edram_poly_offset_back_scale !=
             polygon_offset.back_scale;
    system_constants_.edram_poly_offset_back_scale = polygon_offset.back_scale;
    dirty |= system_constants_.edram_poly_offset_back_offset !=
             polygon_offset.back_offset;
    system_constants_.edram_poly_offset_back_offset =
        polygon_offset.back_offset;
  }

  if (dirty) {
    current_constant_buffers_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferSystem);
  }
}

bool VulkanCommandProcessor::UpdateBindings(const VulkanShader* vertex_shader,
                                            const VulkanShader* pixel_shader,
                                            bool interpreter_placeholder,
                                            bool placeholder_pixel_shader) {
  xps360_gpt::Scope xps360_gpt_fn(xps360_gpt::kBind);  // XPS360 gpt fn bindings
#if XE_PLATFORM_PS5
  if (xps360_ds2_mode_) {  // XPS360 ds2 begin: this draw's record
    Xps360Ds2Begin();
  }
#endif
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  const RegisterFile& regs = *register_file_;
  XPS360_LAP_START();  // XPS360 3b

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  // Invalidate constant buffers and descriptors for changed data.

  // Float constants.
  // These are the constant base addresses/ranges for shaders.
  // We have these hardcoded right now cause nothing seems to differ on the Xbox
  // 360 (however, OpenGL ES on Adreno 200 on Android has different ranges).
  assert_true(regs[XE_GPU_REG_SQ_VS_CONST] == 0x000FF000 ||
              regs[XE_GPU_REG_SQ_VS_CONST] == 0x00000000);
  assert_true(regs[XE_GPU_REG_SQ_PS_CONST] == 0x000FF100 ||
              regs[XE_GPU_REG_SQ_PS_CONST] == 0x00000000);
  // Check if the float constant layout is still the same and get the counts.
  const Shader::ConstantRegisterMap& float_constant_map_vertex =
      vertex_shader->constant_register_map();
  uint32_t float_constant_count_vertex = float_constant_map_vertex.float_count;
  for (uint32_t i = 0; i < 4; ++i) {
    if (current_float_constant_map_vertex_[i] !=
        float_constant_map_vertex.float_bitmap[i]) {
      current_float_constant_map_vertex_[i] =
          float_constant_map_vertex.float_bitmap[i];
      // If no float constants at all, any buffer can be reused for them, so not
      // invalidating.
      if (float_constant_count_vertex) {
        current_constant_buffers_up_to_date_ &=
            ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatVertex);
      }
    }
  }
  // The interpreter needs all 256 float constants unpacked; switching between
  // that and a shader's packed subset must re-upload.
  if (interpreter_placeholder != float_constants_vertex_are_full_) {
    current_constant_buffers_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatVertex);
    float_constants_vertex_are_full_ = interpreter_placeholder;
  }
  uint32_t float_constant_count_pixel = 0;
  if (pixel_shader != nullptr) {
    const Shader::ConstantRegisterMap& float_constant_map_pixel =
        pixel_shader->constant_register_map();
    float_constant_count_pixel = float_constant_map_pixel.float_count;
    for (uint32_t i = 0; i < 4; ++i) {
      if (current_float_constant_map_pixel_[i] !=
          float_constant_map_pixel.float_bitmap[i]) {
        current_float_constant_map_pixel_[i] =
            float_constant_map_pixel.float_bitmap[i];
        if (float_constant_count_pixel) {
          current_constant_buffers_up_to_date_ &= ~(
              UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatPixel);
        }
      }
    }
  } else {
    std::memset(current_float_constant_map_pixel_, 0,
                sizeof(current_float_constant_map_pixel_));
  }

  XPS360_LAP("UpdateBindings 1 constant maps");  // XPS360 3b
  // Write the new constant buffers.
  constexpr uint32_t kAllConstantBuffersMask =
      (UINT32_C(1) << SpirvShaderTranslator::kConstantBufferCount) - 1;
  assert_zero(current_constant_buffers_up_to_date_ & ~kAllConstantBuffersMask);
  // The bindings are dynamic, so a new suballocation only changes the offsets
  // passed when binding the set. The set itself has to be rewritten only when a
  // pool page or a size changes.
  bool constant_buffer_offsets_changed = false;
  if ((current_constant_buffers_up_to_date_ & kAllConstantBuffersMask) !=
      kAllConstantBuffersMask) {
    constant_buffer_offsets_changed = true;
    size_t uniform_buffer_alignment =
        size_t(vulkan_device->properties().minUniformBufferOffsetAlignment);
    auto request_constant_buffer = [&](uint32_t index,
                                       size_t size) -> uint8_t* {
      uint8_t* mapping;
#if XE_PLATFORM_PS5
      if (xps360_ds2_own_constants_) {  // XPS360 ds2 cb payload
        // ps5_ds2_constants: stage 2 requests, copies and tracks the buffer;
        // the bytes (only the used float constants) go into the record.
        mapping = Xps360Ds2Payload(
            index, uint32_t(size),
            Xps360Ds2DataSize(index, uint32_t(size), interpreter_placeholder));
      } else
#endif
      {
      VkBuffer buffer = VK_NULL_HANDLE;
      VkDeviceSize offset = 0;
      mapping = uniform_buffer_pool_->Request(
          frame_current_, size, uniform_buffer_alignment, buffer, offset);
      if (!mapping) {
        return nullptr;
      }
      VkDescriptorBufferInfo& buffer_info =
          current_constant_buffer_infos_[index];
      if (buffer_info.buffer != buffer ||
          buffer_info.range != VkDeviceSize(size)) {
        buffer_info.buffer = buffer;
        buffer_info.range = VkDeviceSize(size);
        current_graphics_descriptor_set_values_up_to_date_ &=
            ~(UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetConstants);
      }
      current_constant_buffer_dynamic_offsets_[index] = uint32_t(offset);
      }
      current_constant_buffers_up_to_date_ |= UINT32_C(1) << index;
#if XE_PLATFORM_PS5
      if (cvars::ps5_5x_measure) {  // XPS360 5x measure: constant buffer rewrites (6n gate d)
        int k = index == SpirvShaderTranslator::kConstantBufferSystem       ? 0
                : index == SpirvShaderTranslator::kConstantBufferFloatVertex ? 1
                : index == SpirvShaderTranslator::kConstantBufferFloatPixel  ? 2
                : index == SpirvShaderTranslator::kConstantBufferBoolLoop    ? 3
                                                                             : -1;
        if (k >= 0) {
          xps360_stats::Add(xps360_stats::x5_cb_writes[k], 1);
        }
        if (k == 1) {
          xps360_stats::Add(xps360_stats::x5_float_bytes,
                            interpreter_placeholder
                                ? 4096u
                                : 16u * float_constant_count_vertex);
        } else if (k == 2) {
          xps360_stats::Add(xps360_stats::x5_float_bytes,
                            16u * float_constant_count_pixel);
        }
      }
#endif
      return mapping;
    };
  XPS360_LAP("UpdateBindings 2a constant setup");  // XPS360 3b
#if XE_PLATFORM_PS5
    // (5x's marker kept so 5x stays applied: was
    // const uint64_t xps360_x5_t0 = xps360_stats::Ticks();  // XPS360 5x measure)
    const uint64_t xps360_x5_t0 =  // XPS360 5x measure (6n gate e)
        cvars::ps5_5x_measure ? xps360_stats::Ticks() : 0;
#endif
    // System constants.
    if (!(current_constant_buffers_up_to_date_ &
          (UINT32_C(1) << SpirvShaderTranslator::kConstantBufferSystem))) {
      uint8_t* mapping = request_constant_buffer(
          SpirvShaderTranslator::kConstantBufferSystem,
          sizeof(SpirvShaderTranslator::SystemConstants));
      if (!mapping) {
        return false;
      }
      std::memcpy(mapping, &system_constants_,
                  sizeof(SpirvShaderTranslator::SystemConstants));
#if XE_PLATFORM_PS5
      xps360_sc_count_stale_ = false;  // XPS360 4g (uploaded with the count)
      ++xps360_g4_sc_uploads_;
#endif
    }
  XPS360_LAP("UpdateBindings 2b system constants");  // XPS360 3b
    // Vertex shader float constants.
    if (!(current_constant_buffers_up_to_date_ &
          (UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatVertex))) {
      // Even if the shader doesn't need any float constants, a valid binding
      // must still be provided (the pipeline layout always has float constants,
      // for both the vertex shader and the pixel shader), so if the first draw
      // in the frame doesn't have float constants at all, still allocate a
      // dummy buffer.
      // The interpreter indexes all 256 float constants by raw index, so upload
      // the full contiguous register file rather than the packed subset.
      size_t float_constants_size =
          interpreter_placeholder
              ? sizeof(float) * 4 * 256
#if XE_PLATFORM_PS5
              // GPU run 1: fixed range (see patch 2a); only the used
              // constants are copied below.
              : sizeof(float) * 4 * 256;
#else
              : sizeof(float) * 4 *
                    std::max(float_constant_count_vertex, UINT32_C(1));
#endif
      uint8_t* mapping = request_constant_buffer(
          SpirvShaderTranslator::kConstantBufferFloatVertex,
          float_constants_size);
      if (!mapping) {
        return false;
      }
      if (interpreter_placeholder) {
        std::memcpy(mapping, &regs[XE_GPU_REG_SHADER_CONSTANT_000_X],
                    sizeof(float) * 4 * 256);
      } else {
        for (uint32_t i = 0; i < 4; ++i) {
          uint64_t float_constant_map_entry =
              current_float_constant_map_vertex_[i];
#if XE_PLATFORM_PS5
          if (cvars::vulkan_coalesce_float_constant_copies) {  // XPS360 6h coalesce VS
            mapping = Xps360CopyFloatConstantRuns(
                mapping, float_constant_map_entry,
                &regs[XE_GPU_REG_SHADER_CONSTANT_000_X + (i << 8)]);
            continue;
          }
#endif
          uint32_t float_constant_index;
          while (xe::bit_scan_forward(float_constant_map_entry,
                                      &float_constant_index)) {
            float_constant_map_entry &= ~(1ull << float_constant_index);
            std::memcpy(mapping,
                        &regs[XE_GPU_REG_SHADER_CONSTANT_000_X + (i << 8) +
                              (float_constant_index << 2)],
                        sizeof(float) * 4);
            mapping += sizeof(float) * 4;
          }
        }
      }
    }
  XPS360_LAP("UpdateBindings 2c vertex float constants");  // XPS360 3b
    // Pixel shader float constants.
    if (!(current_constant_buffers_up_to_date_ &
          (UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatPixel))) {
#if XE_PLATFORM_PS5
      size_t float_constants_size = sizeof(float) * 4 * 256;  // patch 2a
#else
      size_t float_constants_size =
          sizeof(float) * 4 * std::max(float_constant_count_pixel, UINT32_C(1));
#endif
      uint8_t* mapping = request_constant_buffer(
          SpirvShaderTranslator::kConstantBufferFloatPixel,
          float_constants_size);
      if (!mapping) {
        return false;
      }
      for (uint32_t i = 0; i < 4; ++i) {
        uint64_t float_constant_map_entry =
            current_float_constant_map_pixel_[i];
#if XE_PLATFORM_PS5
        if (cvars::vulkan_coalesce_float_constant_copies) {  // XPS360 6h coalesce PS
          mapping = Xps360CopyFloatConstantRuns(
              mapping, float_constant_map_entry,
              &regs[XE_GPU_REG_SHADER_CONSTANT_256_X + (i << 8)]);
          continue;
        }
#endif
        uint32_t float_constant_index;
        while (xe::bit_scan_forward(float_constant_map_entry,
                                    &float_constant_index)) {
          float_constant_map_entry &= ~(1ull << float_constant_index);
          std::memcpy(mapping,
                      &regs[XE_GPU_REG_SHADER_CONSTANT_256_X + (i << 8) +
                            (float_constant_index << 2)],
                      sizeof(float) * 4);
          mapping += sizeof(float) * 4;
        }
      }
    }
  XPS360_LAP("UpdateBindings 2d pixel float constants");  // XPS360 3b
    // Bool and loop constants.
    if (!(current_constant_buffers_up_to_date_ &
          (UINT32_C(1) << SpirvShaderTranslator::kConstantBufferBoolLoop))) {
      constexpr size_t kBoolLoopConstantsSize = sizeof(uint32_t) * (8 + 32);
      uint8_t* mapping = request_constant_buffer(
          SpirvShaderTranslator::kConstantBufferBoolLoop,
          kBoolLoopConstantsSize);
      if (!mapping) {
        return false;
      }
      std::memcpy(mapping, &regs[XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031],
                  kBoolLoopConstantsSize);
    }
  XPS360_LAP("UpdateBindings 2e bool/loop constants");  // XPS360 3b
#if XE_PLATFORM_PS5
    if (cvars::ps5_5x_measure) {  // XPS360 6n gate f
    xps360_stats::Add(xps360_stats::x5_const_ticks,  // XPS360 5x measure end
                      xps360_stats::Ticks() - xps360_x5_t0);
    }
#endif
    // Fetch constants.
    if (!(current_constant_buffers_up_to_date_ &
          (UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFetch))) {
      constexpr size_t kFetchConstantsSize = sizeof(uint32_t) * 6 * 32;
#if XE_PLATFORM_PS5
      // XPS360 4g (fetch reuse): one of this frame's last 4 uploads that
      // equals the registers - compared only in the slots written since it.
      const uint32_t* const xps360_fetch_now =
          &regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0];
      bool xps360_fetch_reused = false;
      if (cvars::ps5_fetch_reuse) {
        const uint32_t changed = xps360_fetch_changed_slots_;
        xps360_fetch_changed_slots_ = 0;
        for (Xps360FetchUpload& upload : xps360_fetch_uploads_) {
          upload.diverged |= changed;
          if (xps360_fetch_reused || upload.frame != frame_current_ ||
              upload.buffer == VK_NULL_HANDLE ||
              __builtin_popcount(upload.diverged) > 8) {
            continue;
          }
          uint32_t slots = upload.diverged;
          uint32_t diff = 0;
          while (slots && !diff) {
            const uint32_t slot = uint32_t(__builtin_ctz(slots));
            slots &= slots - 1;
            const uint32_t* const a = xps360_fetch_now + slot * 6;
            const uint32_t* const b = upload.values + slot * 6;
            for (uint32_t i = 0; i < 6; ++i) {
              diff |= a[i] ^ b[i];
            }
          }
          if (diff) {
            continue;
          }
          upload.diverged = 0;
#if XE_PLATFORM_PS5
          if (xps360_ds2_own_constants_) {  // XPS360 ds2 fetch reuse
            // Stage 2 binds the buffer it uploaded for this slot.
            Xps360Ds2Payload(SpirvShaderTranslator::kConstantBufferFetch,
                             uint32_t(kFetchConstantsSize), 0);
            Xps360Ds2TagLast(uint16_t(
                xps360_ds2::kTagReuse |
                uint32_t(&upload - xps360_fetch_uploads_)));
            current_constant_buffers_up_to_date_ |=
                UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFetch;
            xps360_fetch_reused = true;
            ++xps360_g4_fetch_reuses_;
            continue;
          }
#endif
          VkDescriptorBufferInfo& buffer_info = current_constant_buffer_infos_
              [SpirvShaderTranslator::kConstantBufferFetch];
          if (buffer_info.buffer != upload.buffer ||
              buffer_info.range != VkDeviceSize(kFetchConstantsSize)) {
            buffer_info.buffer = upload.buffer;
            buffer_info.range = VkDeviceSize(kFetchConstantsSize);
            current_graphics_descriptor_set_values_up_to_date_ &= ~(
                UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetConstants);
          }
          current_constant_buffer_dynamic_offsets_
              [SpirvShaderTranslator::kConstantBufferFetch] = upload.offset;
          current_constant_buffers_up_to_date_ |=
              UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFetch;
          xps360_fetch_reused = true;
          ++xps360_g4_fetch_reuses_;
        }
      }
      if (!xps360_fetch_reused) {
#endif
      uint8_t* mapping = request_constant_buffer(
          SpirvShaderTranslator::kConstantBufferFetch, kFetchConstantsSize);
      if (!mapping) {
        return false;
      }
      std::memcpy(mapping, &regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0],
                  kFetchConstantsSize);
#if XE_PLATFORM_PS5
      ++xps360_g4_fetch_uploads_;
      if (cvars::ps5_fetch_reuse) {
        Xps360FetchUpload& upload =
            xps360_fetch_uploads_[xps360_fetch_upload_next_++ & 3];
        upload.frame = frame_current_;
#if XE_PLATFORM_PS5
        if (xps360_ds2_own_constants_) {  // XPS360 ds2 fetch store
          // Stage 2 keeps this slot's buffer / offset (the upload's tag).
          upload.buffer = (VkBuffer)(uintptr_t)1;
          upload.offset = 0;
          Xps360Ds2TagLast(uint16_t(&upload - xps360_fetch_uploads_));
        } else
#endif
        {
        upload.buffer = current_constant_buffer_infos_
            [SpirvShaderTranslator::kConstantBufferFetch].buffer;
        upload.offset = current_constant_buffer_dynamic_offsets_
            [SpirvShaderTranslator::kConstantBufferFetch];
        }
        upload.diverged = 0;
        Xps360CopyFetchBlock(upload.values, xps360_fetch_now);
      }
      }
#endif
    }
  }

  XPS360_LAP("UpdateBindings 2f fetch constants");  // XPS360 3b
#if XE_PLATFORM_PS5
  if (++xps360_g4_calls_ >= 256) {  // XPS360 4g (counters)
    xps360_g4_calls_ = 0;
    xps360_stats::Add(xps360_stats::g4_sc_uploads, xps360_g4_sc_uploads_);
    xps360_stats::Add(xps360_stats::g4_fetch_uploads, xps360_g4_fetch_uploads_);
    xps360_stats::Add(xps360_stats::g4_fetch_reuses, xps360_g4_fetch_reuses_);
    xps360_stats::Add(xps360_stats::g4_count_lazy, xps360_g4_count_lazy_);
    xps360_stats::Add(xps360_stats::g4_vgt_skips, xps360_g4_vgt_skips_);
    xps360_stats::Add(xps360_stats::g4_reg_fast, xps360_g4_reg_fast_);
    xps360_g4_sc_uploads_ = xps360_g4_fetch_uploads_ = 0;
    xps360_g4_fetch_reuses_ = xps360_g4_count_lazy_ = 0;
    xps360_g4_vgt_skips_ = xps360_g4_reg_fast_ = 0;
  }
#endif
  // Textures and samplers. Only read a shader's binding lists when its bindings
  // are ready - an async draw doesn't translate here, so a creation thread may
  // still be populating them (reading size()/contents would race). Binding the
  // reference is fine; only size()/iteration touch the racing buffer.
  bool vertex_bindings_ready = vertex_shader->bindings_ready();
  const std::vector<VulkanShader::SamplerBinding>& samplers_vertex =
      vertex_shader->GetSamplerBindingsAfterTranslation();
  const std::vector<VulkanShader::TextureBinding>& textures_vertex =
      vertex_shader->GetTextureBindingsAfterTranslation();
  uint32_t sampler_count_vertex =
      vertex_bindings_ready ? uint32_t(samplers_vertex.size()) : 0;
  uint32_t texture_count_vertex =
      vertex_bindings_ready ? uint32_t(textures_vertex.size()) : 0;
  const std::vector<VulkanShader::SamplerBinding>* samplers_pixel;
  const std::vector<VulkanShader::TextureBinding>* textures_pixel;
  uint32_t sampler_count_pixel, texture_count_pixel;
  if (pixel_shader && pixel_shader->bindings_ready()) {
    samplers_pixel = &pixel_shader->GetSamplerBindingsAfterTranslation();
    textures_pixel = &pixel_shader->GetTextureBindingsAfterTranslation();
    sampler_count_pixel = uint32_t(samplers_pixel->size());
    texture_count_pixel = uint32_t(textures_pixel->size());
  } else {
    samplers_pixel = nullptr;
    textures_pixel = nullptr;
    sampler_count_pixel = 0;
    texture_count_pixel = 0;
  }
  // Placeholder pipelines were built with a layout matching only what their
  // placeholder shaders access, so don't bind texture sets they lack (which
  // could otherwise happen if the real shaders finished translating mid-draw).
  // The no-op placeholder PS never samples; the interpreter VS never samples.
  if (placeholder_pixel_shader) {
    sampler_count_pixel = 0;
    texture_count_pixel = 0;
  }
  if (interpreter_placeholder) {
    sampler_count_vertex = 0;
    texture_count_vertex = 0;
  }
  // Reuse the texture and sampler descriptor sets across draws while their
  // contents stay valid. A set becomes stale when the shader (and thus its
  // binding list) changes, when a used texture's host image view changes, or
  // when a sampler changes. The validity bits are cleared at the start of every
  // frame, and the transient sets aren't recycled until the frame completes, so
  // a kept set's handle is always still alive.
  uint32_t textures_changed = texture_cache_->texture_bindings_changed();
  uint32_t used_texture_mask_vertex =
      vertex_bindings_ready
          ? vertex_shader->GetUsedTextureMaskAfterTranslation()
          : 0;
  uint32_t used_texture_mask_pixel =
      (pixel_shader && pixel_shader->bindings_ready())
          ? pixel_shader->GetUsedTextureMaskAfterTranslation()
          : 0;
  if ((current_graphics_descriptor_set_values_up_to_date_ &
       (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesVertex)) &&
      (current_textures_vertex_shader_ != vertex_shader ||
       (textures_changed & used_texture_mask_vertex) ||
       current_written_samplers_vertex_ != current_samplers_vertex_)) {
    current_graphics_descriptor_set_values_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesVertex);
  }
  if ((current_graphics_descriptor_set_values_up_to_date_ &
       (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel)) &&
      (current_textures_pixel_shader_ != pixel_shader ||
       (textures_changed & used_texture_mask_pixel) ||
       current_written_samplers_pixel_ != current_samplers_pixel_)) {
    current_graphics_descriptor_set_values_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel);
  }
  texture_cache_->ResetTextureBindingsChanged(used_texture_mask_vertex |
                                              used_texture_mask_pixel);

  {
    // XPS360 3g: slot-index buffer of the pixel shader's bindings. Rewritten
    // exactly when the old path would have written a pixel texture set; with
    // bindless off only a dummy binding (once a frame) for the set layout.
    constexpr uint32_t kIndexBuffer =
        SpirvShaderTranslator::kConstantBufferTextureIndices;
    constexpr uint32_t kPixelSetBit =
        UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel;
    bool pixel_has_bindings = texture_count_pixel || sampler_count_pixel;
    bool pixel_stale =
        xps360_bindless_ && !xps360_bindless_uber_only_ &&  // XPS360 5u bl3
        !(current_graphics_descriptor_set_values_up_to_date_ & kPixelSetBit);
    if (!(current_constant_buffers_up_to_date_ &
          (UINT32_C(1) << kIndexBuffer)) ||
        (pixel_stale && pixel_has_bindings)) {
      size_t index_buffer_size =
          xps360_bindless_ && !xps360_bindless_uber_only_  // XPS360 5u bl4
              ? SpirvShaderTranslator::kBindlessIndexBufferSize
                           : sizeof(uint32_t) * 4;
      uint8_t* index_mapping;
#if XE_PLATFORM_PS5
      if (xps360_ds2_own_constants_) {  // XPS360 ds2 index payload
        // The dummy buffer's bytes are never read (bindless off): none copied.
        index_mapping = Xps360Ds2Payload(
            kIndexBuffer, uint32_t(index_buffer_size),
            (xps360_bindless_ && !xps360_bindless_uber_only_)
                ? uint32_t(index_buffer_size)
                : 0);
      } else
#endif
      {
      VkBuffer index_buffer = VK_NULL_HANDLE;
      VkDeviceSize index_buffer_offset = 0;
      index_mapping = uniform_buffer_pool_->Request(
          frame_current_, index_buffer_size,
          size_t(vulkan_device->properties().minUniformBufferOffsetAlignment),
          index_buffer, index_buffer_offset);
      if (!index_mapping) {
        return false;
      }
      VkDescriptorBufferInfo& index_buffer_info =
          current_constant_buffer_infos_[kIndexBuffer];
      if (index_buffer_info.buffer != index_buffer ||
          index_buffer_info.range != VkDeviceSize(index_buffer_size)) {
        index_buffer_info.buffer = index_buffer;
        index_buffer_info.range = VkDeviceSize(index_buffer_size);
        current_graphics_descriptor_set_values_up_to_date_ &=
            ~(UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetConstants);
      }
      current_constant_buffer_dynamic_offsets_[kIndexBuffer] =
          uint32_t(index_buffer_offset);
      }
      current_constant_buffers_up_to_date_ |= UINT32_C(1) << kIndexBuffer;
      constant_buffer_offsets_changed = true;
      if (xps360_bindless_ && !xps360_bindless_uber_only_) {  // XPS360 5u bl5
        uint32_t* indices = reinterpret_cast<uint32_t*>(index_mapping);
        for (uint32_t i = 0; i < texture_count_pixel; ++i) {
          const VulkanShader::TextureBinding& texture_binding =
              (*textures_pixel)[i];
          indices[i] = Xps360BindlessViewSlot(
              texture_cache_->GetActiveBindingOrNullImageView(
                  texture_binding.fetch_constant, texture_binding.dimension,
                  bool(texture_binding.is_signed)),
              texture_binding.dimension);
        }
        uint32_t sampler_index_count = std::min(
            sampler_count_pixel, uint32_t(current_samplers_pixel_.size()));
        for (uint32_t i = 0; i < sampler_index_count; ++i) {
          indices[SpirvShaderTranslator::kBindlessIndexSamplerBase + i] =
              Xps360BindlessSamplerSlot(current_samplers_pixel_[i].second);
        }
        Xps360BindlessFlushWrites();
      }
    }
    if (pixel_stale && pixel_has_bindings) {
      current_textures_pixel_shader_ = pixel_shader;
      current_written_samplers_pixel_ = current_samplers_pixel_;
      current_graphics_descriptor_sets_
          [SpirvShaderTranslator::kDescriptorSetTexturesPixel] =
              xps360_bindless_set_;
#if XE_PLATFORM_PS5
      // XPS360 ds2 bindless: stage 1's own handle for the pixel set again.
      xps360_ds2_produced_ &=
          ~(UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel);
#endif
      current_graphics_descriptor_set_values_up_to_date_ |= kPixelSetBit;
    }
  }

  XPS360_LAP("UpdateBindings 3 texture set validity");  // XPS360 3b
  // Make sure new descriptor sets are bound to the command buffer.

  current_graphics_descriptor_sets_bound_up_to_date_ &=
      current_graphics_descriptor_set_values_up_to_date_;

  // Fill the texture and sampler write image infos.

  bool write_vertex_textures =
      (texture_count_vertex || sampler_count_vertex) &&
      !(current_graphics_descriptor_set_values_up_to_date_ &
        (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesVertex));
  bool write_pixel_textures =
      (texture_count_pixel || sampler_count_pixel) &&
      !(current_graphics_descriptor_set_values_up_to_date_ &
        (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel));
  descriptor_write_image_info_.clear();
  descriptor_write_image_info_.reserve(
      (write_vertex_textures ? texture_count_vertex + sampler_count_vertex
                             : 0) +
      (write_pixel_textures ? texture_count_pixel + sampler_count_pixel : 0));
  size_t vertex_texture_image_info_offset = descriptor_write_image_info_.size();
  if (write_vertex_textures && texture_count_vertex) {
    for (const VulkanShader::TextureBinding& texture_binding :
         textures_vertex) {
      VkDescriptorImageInfo& descriptor_image_info =
          descriptor_write_image_info_.emplace_back();
      descriptor_image_info.imageView =
          texture_cache_->GetActiveBindingOrNullImageView(
              texture_binding.fetch_constant, texture_binding.dimension,
              bool(texture_binding.is_signed));
      descriptor_image_info.imageLayout =
          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
  }
  size_t vertex_sampler_image_info_offset = descriptor_write_image_info_.size();
  if (write_vertex_textures && sampler_count_vertex) {
    for (const std::pair<VulkanTextureCache::SamplerParameters, VkSampler>&
             sampler_pair : current_samplers_vertex_) {
      VkDescriptorImageInfo& descriptor_image_info =
          descriptor_write_image_info_.emplace_back();
      descriptor_image_info.sampler = sampler_pair.second;
    }
  }
  size_t pixel_texture_image_info_offset = descriptor_write_image_info_.size();
  if (write_pixel_textures && texture_count_pixel) {
    for (const VulkanShader::TextureBinding& texture_binding :
         *textures_pixel) {
      VkDescriptorImageInfo& descriptor_image_info =
          descriptor_write_image_info_.emplace_back();
      descriptor_image_info.imageView =
          texture_cache_->GetActiveBindingOrNullImageView(
              texture_binding.fetch_constant, texture_binding.dimension,
              bool(texture_binding.is_signed));
      descriptor_image_info.imageLayout =
          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
  }
  size_t pixel_sampler_image_info_offset = descriptor_write_image_info_.size();
  if (write_pixel_textures && sampler_count_pixel) {
    for (const std::pair<VulkanTextureCache::SamplerParameters, VkSampler>&
             sampler_pair : current_samplers_pixel_) {
      VkDescriptorImageInfo& descriptor_image_info =
          descriptor_write_image_info_.emplace_back();
      descriptor_image_info.sampler = sampler_pair.second;
    }
  }

  XPS360_LAP("UpdateBindings 4 image infos");  // XPS360 3b
#if XE_PLATFORM_PS5
  if (xps360_ds2_mode_) {  // XPS360 ds2 finish: steps 5-6 go to stage 2
    return Xps360Ds2Finish(vertex_shader, pixel_shader, write_vertex_textures,
                           write_pixel_textures, texture_count_vertex,
                           sampler_count_vertex, texture_count_pixel,
                           sampler_count_pixel,
                           constant_buffer_offsets_changed);
  }
#endif
  // Write the new descriptor sets.

  // Consecutive bindings updated via a single VkWriteDescriptorSet must have
  // identical stage flags, but for the constants they vary. Plus vertex and
  // pixel texture images and samplers.
  std::array<VkWriteDescriptorSet,
             SpirvShaderTranslator::kConstantBufferCount + 2 * 2>
      write_descriptor_sets;
  uint32_t write_descriptor_set_count = 0;
  uint32_t write_descriptor_set_bits = 0;
  assert_not_zero(
      current_graphics_descriptor_set_values_up_to_date_ &
      (UINT32_C(1)
       << SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram));
  // Constant buffers.
  if (!(current_graphics_descriptor_set_values_up_to_date_ &
        (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetConstants))) {
    VkDescriptorSet constants_descriptor_set;
    if (!constants_transient_descriptors_free_.empty()) {
      constants_descriptor_set = constants_transient_descriptors_free_.back();
      constants_transient_descriptors_free_.pop_back();
    } else {
      VkDescriptorPoolSize constants_descriptor_count;
      constants_descriptor_count.type =
          VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
      constants_descriptor_count.descriptorCount =
          SpirvShaderTranslator::kConstantBufferCount;
      constants_descriptor_set =
          transient_descriptor_allocator_uniform_buffer_.Allocate(
              descriptor_set_layout_constants_, &constants_descriptor_count, 1);
      if (constants_descriptor_set == VK_NULL_HANDLE) {
        return false;
      }
    }
    constants_transient_descriptors_used_.emplace_back(
        frame_current_, constants_descriptor_set);
    // Consecutive bindings updated via a single VkWriteDescriptorSet must have
    // identical stage flags, but for the constants they vary.
    for (uint32_t i = 0; i < SpirvShaderTranslator::kConstantBufferCount; ++i) {
      VkWriteDescriptorSet& write_constants =
          write_descriptor_sets[write_descriptor_set_count++];
      write_constants.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      write_constants.pNext = nullptr;
      write_constants.dstSet = constants_descriptor_set;
      write_constants.dstBinding = i;
      write_constants.dstArrayElement = 0;
      write_constants.descriptorCount = 1;
      write_constants.descriptorType =
          VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
      write_constants.pImageInfo = nullptr;
      write_constants.pBufferInfo = &current_constant_buffer_infos_[i];
      write_constants.pTexelBufferView = nullptr;
    }
    write_descriptor_set_bits |=
        UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetConstants;
    current_graphics_descriptor_sets_
        [SpirvShaderTranslator::kDescriptorSetConstants] =
            constants_descriptor_set;
  }
  // Vertex shader textures and samplers.
#if XE_PLATFORM_PS5
  // XPS360 pdc vs set find: the same textures + samplers already in a vertex
  // set written this frame (5k for vertex sets): bind that set again.
  uint64_t xps360_pdc_vs_hash = 0;
  if (write_vertex_textures && cvars::ps5_pdc_vs_set_reuse &&
      cvars::ps5_texture_set_reuse) {
    const VkDescriptorSet xps360_pdc_reused = Xps360SetReuseFind(
        texture_count_vertex, sampler_count_vertex,
        descriptor_write_image_info_.data() + vertex_texture_image_info_offset,
        descriptor_write_image_info_.data() + vertex_sampler_image_info_offset,
        xps360_pdc_vs_hash, true);
    if (xps360_pdc_reused != VK_NULL_HANDLE) {
      current_graphics_descriptor_sets_
          [SpirvShaderTranslator::kDescriptorSetTexturesVertex] =
              xps360_pdc_reused;
      current_graphics_descriptor_set_values_up_to_date_ |=
          UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesVertex;
      current_textures_vertex_shader_ = vertex_shader;
      current_written_samplers_vertex_ = current_samplers_vertex_;
      write_vertex_textures = false;
    }
  }
#endif
  if (write_vertex_textures) {
    VkWriteDescriptorSet* write_textures =
        write_descriptor_sets.data() + write_descriptor_set_count;
    uint32_t texture_descriptor_set_write_count = WriteTransientTextureBindings(
        true, texture_count_vertex, sampler_count_vertex,
        current_guest_graphics_pipeline_layout_
            ->descriptor_set_layout_textures_vertex_ref(),
        descriptor_write_image_info_.data() + vertex_texture_image_info_offset,
        descriptor_write_image_info_.data() + vertex_sampler_image_info_offset,
        write_textures);
    if (!texture_descriptor_set_write_count) {
      return false;
    }
    write_descriptor_set_count += texture_descriptor_set_write_count;
    write_descriptor_set_bits |=
        UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesVertex;
    current_graphics_descriptor_sets_
        [SpirvShaderTranslator::kDescriptorSetTexturesVertex] =
            write_textures[0].dstSet;
    // Remember what this set was written for, to reuse it in later draws.
    current_textures_vertex_shader_ = vertex_shader;
    current_written_samplers_vertex_ = current_samplers_vertex_;
#if XE_PLATFORM_PS5
    if (xps360_pdc_vs_hash) {  // XPS360 pdc vs set store
      Xps360SetReuseStore(
          texture_count_vertex, sampler_count_vertex,
          descriptor_write_image_info_.data() + vertex_texture_image_info_offset,
          descriptor_write_image_info_.data() + vertex_sampler_image_info_offset,
          xps360_pdc_vs_hash, write_textures[0].dstSet, true);
    }
#endif
  }
  // Pixel shader textures and samplers.
#if XE_PLATFORM_PS5
  // XPS360 5k: the same textures + samplers already in a set written this
  // frame: bind that set again.
  uint64_t xps360_pixel_set_hash = 0;
  if (write_pixel_textures && cvars::ps5_texture_set_reuse) {
    const VkDescriptorSet xps360_reused = Xps360SetReuseFind(
        texture_count_pixel, sampler_count_pixel,
        descriptor_write_image_info_.data() + pixel_texture_image_info_offset,
        descriptor_write_image_info_.data() + pixel_sampler_image_info_offset,
        xps360_pixel_set_hash);
    if (xps360_reused != VK_NULL_HANDLE) {
      current_graphics_descriptor_sets_
          [SpirvShaderTranslator::kDescriptorSetTexturesPixel] = xps360_reused;
      current_graphics_descriptor_set_values_up_to_date_ |=
          UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel;
      current_textures_pixel_shader_ = pixel_shader;
      current_written_samplers_pixel_ = current_samplers_pixel_;
      write_pixel_textures = false;
    }
  }
#endif
  if (write_pixel_textures) {
    VkWriteDescriptorSet* write_textures =
        write_descriptor_sets.data() + write_descriptor_set_count;
    uint32_t texture_descriptor_set_write_count = WriteTransientTextureBindings(
        false, texture_count_pixel, sampler_count_pixel,
        current_guest_graphics_pipeline_layout_
            ->descriptor_set_layout_textures_pixel_ref(),
        descriptor_write_image_info_.data() + pixel_texture_image_info_offset,
        descriptor_write_image_info_.data() + pixel_sampler_image_info_offset,
        write_textures);
    if (!texture_descriptor_set_write_count) {
      return false;
    }
    write_descriptor_set_count += texture_descriptor_set_write_count;
    write_descriptor_set_bits |=
        UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel;
    current_graphics_descriptor_sets_
        [SpirvShaderTranslator::kDescriptorSetTexturesPixel] =
            write_textures[0].dstSet;
    // Remember what this set was written for, to reuse it in later draws.
    current_textures_pixel_shader_ = pixel_shader;
    current_written_samplers_pixel_ = current_samplers_pixel_;
#if XE_PLATFORM_PS5
    if (xps360_pixel_set_hash) {  // XPS360 5k: remember the new set
      Xps360SetReuseStore(
          texture_count_pixel, sampler_count_pixel,
          descriptor_write_image_info_.data() + pixel_texture_image_info_offset,
          descriptor_write_image_info_.data() + pixel_sampler_image_info_offset,
          xps360_pixel_set_hash, write_textures[0].dstSet);
    }
#endif
  }
  // Write.
  if (write_descriptor_set_count) {
    dfn.vkUpdateDescriptorSets(device, write_descriptor_set_count,
                               write_descriptor_sets.data(), 0, nullptr);
#if XE_PLATFORM_PS5
    // XPS360 5k: no clock reads around the write (keeps 2-era marker:
    // xps360_stats::desc_update_ticks, stays 0).
    if (write_descriptor_set_bits &
        (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetConstants)) {
      xps360_stats::Add(xps360_stats::desc_const_writes, 1);
    }
    if (write_descriptor_set_bits &
        (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesVertex)) {
      xps360_stats::Add(xps360_stats::desc_tex_vertex_writes, 1);
    }
    if (write_descriptor_set_bits &
        (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel)) {
      xps360_stats::Add(xps360_stats::desc_tex_pixel_writes, 1);
    }
#endif
  }
  XPS360_LAP("UpdateBindings 5 set allocation + vkUpdateDescriptorSets");  // XPS360 3b
  // Only make valid if all descriptor sets have been allocated and written
  // successfully.
  current_graphics_descriptor_set_values_up_to_date_ |=
      write_descriptor_set_bits;

  // Dynamic offsets are supplied when binding, so a moved suballocation needs a
  // rebind even though the set itself is unchanged.
  if (constant_buffer_offsets_changed) {
    current_graphics_descriptor_sets_bound_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetConstants);
  }

  XPS360_LAP("UpdateBindings 6 validity bits");  // XPS360 3b
  // Bind the new descriptor sets.
  uint32_t descriptor_sets_needed =
      (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetCount) - 1;
  if (!texture_count_vertex && !sampler_count_vertex) {
    descriptor_sets_needed &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesVertex);
  }
  if (!texture_count_pixel && !sampler_count_pixel) {
    descriptor_sets_needed &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel);
  }
  uint32_t descriptor_sets_remaining =
      descriptor_sets_needed &
      ~current_graphics_descriptor_sets_bound_up_to_date_;
  uint32_t descriptor_set_index;
  while (
      xe::bit_scan_forward(descriptor_sets_remaining, &descriptor_set_index)) {
    uint32_t descriptor_set_mask_tzcnt =
        xe::tzcnt(~(descriptor_sets_remaining |
                    ((UINT32_C(1) << descriptor_set_index) - 1)));
    // The constants are the only dynamic bindings, so their offsets are passed
    // only by the command covering that set.
    bool binds_constants =
        descriptor_set_index <=
            uint32_t(SpirvShaderTranslator::kDescriptorSetConstants) &&
        uint32_t(SpirvShaderTranslator::kDescriptorSetConstants) <
            descriptor_set_mask_tzcnt;
    // TODO(Triang3l): Bind to compute for memexport emulation without vertex
    // shader memory stores.
#if XE_PLATFORM_PS5
    xps360_stats::Add(xps360_stats::desc_binds, 1);
#endif
    deferred_command_buffer_.CmdVkBindDescriptorSets(
        VK_PIPELINE_BIND_POINT_GRAPHICS,
        current_guest_graphics_pipeline_layout_->GetPipelineLayout(),
        descriptor_set_index, descriptor_set_mask_tzcnt - descriptor_set_index,
        current_graphics_descriptor_sets_ + descriptor_set_index,
        binds_constants ? uint32_t(SpirvShaderTranslator::kConstantBufferCount)
                        : 0,
        binds_constants ? current_constant_buffer_dynamic_offsets_ : nullptr);
    if (descriptor_set_mask_tzcnt >= 32) {
      break;
    }
    descriptor_sets_remaining &=
        ~((UINT32_C(1) << descriptor_set_mask_tzcnt) - 1);
  }
  current_graphics_descriptor_sets_bound_up_to_date_ |= descriptor_sets_needed;

  return true;
}

uint32_t VulkanCommandProcessor::WriteTransientTextureBindings(
    bool is_vertex, uint32_t texture_count, uint32_t sampler_count,
    VkDescriptorSetLayout descriptor_set_layout,
    const VkDescriptorImageInfo* texture_image_info,
    const VkDescriptorImageInfo* sampler_image_info,
    VkWriteDescriptorSet* descriptor_set_writes_out) {
  assert_true(frame_open_);
  if (!texture_count && !sampler_count) {
    return 0;
  }
  TextureDescriptorSetLayoutKey texture_descriptor_set_layout_key;
  texture_descriptor_set_layout_key.texture_count = texture_count;
  texture_descriptor_set_layout_key.sampler_count = sampler_count;
  texture_descriptor_set_layout_key.is_vertex = uint32_t(is_vertex);
  VkDescriptorSet texture_descriptor_set;
#if XE_PLATFORM_PS5
  // XPS360 5g: free set taken through the direct table.
  std::vector<VkDescriptorSet>& xps360_free_sets =
      Xps360FreeSets(texture_descriptor_set_layout_key);
  if (!xps360_free_sets.empty()) {
    texture_descriptor_set = xps360_free_sets.back();
    xps360_free_sets.pop_back();
  } else {
#else
  auto textures_free_it = texture_transient_descriptor_sets_free_.find(
      texture_descriptor_set_layout_key);
  if (textures_free_it != texture_transient_descriptor_sets_free_.end() &&
      !textures_free_it->second.empty()) {
    texture_descriptor_set = textures_free_it->second.back();
    textures_free_it->second.pop_back();
  } else {
#endif
    std::array<VkDescriptorPoolSize, 2> texture_descriptor_counts;
    uint32_t texture_descriptor_counts_count = 0;
    if (texture_count) {
      VkDescriptorPoolSize& texture_descriptor_count =
          texture_descriptor_counts[texture_descriptor_counts_count++];
      texture_descriptor_count.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
      texture_descriptor_count.descriptorCount = texture_count;
    }
    if (sampler_count) {
      VkDescriptorPoolSize& texture_descriptor_count =
          texture_descriptor_counts[texture_descriptor_counts_count++];
      texture_descriptor_count.type = VK_DESCRIPTOR_TYPE_SAMPLER;
      texture_descriptor_count.descriptorCount = sampler_count;
    }
    assert_not_zero(texture_descriptor_counts_count);
    texture_descriptor_set = transient_descriptor_allocator_textures_.Allocate(
        descriptor_set_layout, texture_descriptor_counts.data(),
        texture_descriptor_counts_count);
    if (texture_descriptor_set == VK_NULL_HANDLE) {
      return 0;
    }
  }
  UsedTextureTransientDescriptorSet& used_texture_descriptor_set =
      texture_transient_descriptor_sets_used_.emplace_back();
  used_texture_descriptor_set.frame = frame_current_;
  used_texture_descriptor_set.layout = texture_descriptor_set_layout_key;
  used_texture_descriptor_set.set = texture_descriptor_set;
  uint32_t descriptor_set_write_count = 0;
  if (texture_count) {
    VkWriteDescriptorSet& descriptor_set_write =
        descriptor_set_writes_out[descriptor_set_write_count++];
    descriptor_set_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    descriptor_set_write.pNext = nullptr;
    descriptor_set_write.dstSet = texture_descriptor_set;
    descriptor_set_write.dstBinding = 0;
    descriptor_set_write.dstArrayElement = 0;
    descriptor_set_write.descriptorCount = texture_count;
    descriptor_set_write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    descriptor_set_write.pImageInfo = texture_image_info;
    descriptor_set_write.pBufferInfo = nullptr;
    descriptor_set_write.pTexelBufferView = nullptr;
  }
  if (sampler_count) {
    VkWriteDescriptorSet& descriptor_set_write =
        descriptor_set_writes_out[descriptor_set_write_count++];
    descriptor_set_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    descriptor_set_write.pNext = nullptr;
    descriptor_set_write.dstSet = texture_descriptor_set;
    descriptor_set_write.dstBinding = texture_count;
    descriptor_set_write.dstArrayElement = 0;
    descriptor_set_write.descriptorCount = sampler_count;
    descriptor_set_write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    descriptor_set_write.pImageInfo = sampler_image_info;
    descriptor_set_write.pBufferInfo = nullptr;
    descriptor_set_write.pTexelBufferView = nullptr;
  }
  assert_not_zero(descriptor_set_write_count);
  return descriptor_set_write_count;
}

// XPS360 5k: texture descriptor set reuse within the frame.
namespace {
inline uint64_t Xps360SetReuseMix(uint64_t h, uint64_t v) {
  h = (h ^ v) * 0x9E3779B97F4A7C15ull;
  return h ^ (h >> 32);
}
}  // namespace
VkDescriptorSet VulkanCommandProcessor::Xps360SetReuseFind(
    uint32_t texture_count, uint32_t sampler_count,
    const VkDescriptorImageInfo* textures,
    const VkDescriptorImageInfo* samplers, uint64_t& hash_out,
    bool xps360_vertex) {  // XPS360 pdc vs find sig
  if (!xps360_set_reuse_) {
    // XPS360 pdc vs table: second half = vertex sets (2 x 32 KB; the pixel
    // half is the same 32 KB as before).
    xps360_set_reuse_ =
        std::make_unique<Xps360SetReuseEntry[]>(2 * kXps360SetReuseSlots);
    xps360_set_reuse_offsets_ =
        std::make_unique<uint32_t[]>(2 * kXps360SetReuseSlots);
    xps360_set_reuse_handles_.reserve(1u << 16);
  }
  if (xps360_set_reuse_frame_ != frame_current_) {
    // A new frame: last frame's sets go back to the free lists.
    xps360_set_reuse_frame_ = frame_current_;
    xps360_set_reuse_generation_.fetch_add(1, std::memory_order_relaxed);
    xps360_set_reuse_handles_.clear();
    static uint32_t xps360_frames = 0;
    if (++xps360_frames % 600 == 0) {
      XELOGI(
          "XPS360 5k set reuse: per frame {:.0f} pixel texture sets reused, "
          "{:.0f} written; {:.1f} drops (view/sampler destroyed); vertex "
          "texture sets (ps5_pdc_vs_set_reuse {}) {:.0f} reused, {:.0f} "
          "written",
          xps360_set_reuse_hits_ / 600.0, xps360_set_reuse_misses_ / 600.0,
          xps360_set_reuse_drops_ / 600.0,
          cvars::ps5_pdc_vs_set_reuse ? "on" : "off",  // XPS360 pdc vs log
          xps360_pdc_vs_hits_ / 600.0, xps360_pdc_vs_misses_ / 600.0);
      xps360_pdc_vs_hits_ = xps360_pdc_vs_misses_ = 0;
      xps360_set_reuse_hits_ = xps360_set_reuse_misses_ = 0;
      xps360_set_reuse_drops_ = 0;
    }
  }
  const uint32_t counts = texture_count | sampler_count << 8 |
                        uint32_t(xps360_vertex) << 16;  // XPS360 pdc vs counts
  // Independent multiplies summed (no serial chain: a chained mix per handle
  // was ~150 cycles of latency a lookup in run g5k3), one mix at the end.
  uint64_t h = uint64_t(counts) * 0x2545F4914F6CDD1Dull;
  for (uint32_t i = 0; i < texture_count; ++i) {
    h += (uint64_t(textures[i].imageView) + i * 0x10001u) *
         0xFF51AFD7ED558CCDull;
  }
  for (uint32_t i = 0; i < sampler_count; ++i) {
    h += (uint64_t(samplers[i].sampler) + i * 0x1000193u) *
         0xC4CEB9FE1A85EC53ull;
  }
  h = Xps360SetReuseMix(h, h >> 29);
  h = Xps360SetReuseMix(
      h, xps360_set_reuse_generation_.load(std::memory_order_relaxed));
  h |= 1;
  hash_out = h;
  const uint32_t slot = (uint32_t(h >> 17) & (kXps360SetReuseSlots - 1)) +
                        (xps360_vertex ? kXps360SetReuseSlots : 0);  // XPS360 pdc vs slot f
  const Xps360SetReuseEntry& e = xps360_set_reuse_[slot];
  if (e.key == h && e.set != VK_NULL_HANDLE &&
      xps360_set_reuse_offsets_[slot] + texture_count + sampler_count <=
          xps360_set_reuse_handles_.size()) {
    const uint64_t* p =
        xps360_set_reuse_handles_.data() + xps360_set_reuse_offsets_[slot];
    bool same = true;
    for (uint32_t i = 0; same && i < texture_count; ++i) {
      same = p[i] == uint64_t(textures[i].imageView);
    }
    for (uint32_t i = 0; same && i < sampler_count; ++i) {
      same = p[texture_count + i] == uint64_t(samplers[i].sampler);
    }
    if (same) {
      ++(xps360_vertex ? xps360_pdc_vs_hits_ : xps360_set_reuse_hits_);  // XPS360 pdc vs hitmiss
      return e.set;
    }
  }
  ++(xps360_vertex ? xps360_pdc_vs_misses_ : xps360_set_reuse_misses_);
  return VK_NULL_HANDLE;
}
void VulkanCommandProcessor::Xps360SetReuseStore(
    uint32_t texture_count, uint32_t sampler_count,
    const VkDescriptorImageInfo* textures,
    const VkDescriptorImageInfo* samplers, uint64_t hash,
    VkDescriptorSet set, bool xps360_vertex) {  // XPS360 pdc vs store sig
  if (!xps360_set_reuse_ || xps360_set_reuse_frame_ != frame_current_) {
    return;
  }
  const uint32_t slot =
      (uint32_t(hash >> 17) & (kXps360SetReuseSlots - 1)) +
      (xps360_vertex ? kXps360SetReuseSlots : 0);  // XPS360 pdc vs slot s
  Xps360SetReuseEntry& e = xps360_set_reuse_[slot];
  e.key = hash;  // includes the generation of the Find just before
  e.set = set;
  xps360_set_reuse_offsets_[slot] = uint32_t(xps360_set_reuse_handles_.size());
  for (uint32_t i = 0; i < texture_count; ++i) {
    xps360_set_reuse_handles_.push_back(uint64_t(textures[i].imageView));
  }
  for (uint32_t i = 0; i < sampler_count; ++i) {
    xps360_set_reuse_handles_.push_back(uint64_t(samplers[i].sampler));
  }
}

// XPS360 3g: bindless pixel-shader textures. See patch_src_ps5.py 3g.
bool VulkanCommandProcessor::Xps360BindlessCreate() {
  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  const ui::vulkan::VulkanDevice::Properties& properties =
      vulkan_device->properties();
  constexpr uint32_t kImages = SpirvShaderTranslator::kBindlessImageCount;
  constexpr uint32_t kSamplers = SpirvShaderTranslator::kBindlessSamplerCount;
  if (!properties.shaderSampledImageArrayDynamicIndexing ||
      !properties.descriptorBindingPartiallyBound ||
      !properties.descriptorBindingSampledImageUpdateAfterBind ||
      properties.maxPerStageDescriptorSampledImages < kImages + 256 ||
      properties.maxPerStageDescriptorSamplers < kSamplers + 256) {
    XELOGW(
        "XPS360 3g: no descriptor indexing (dynamic indexing {}, partially "
        "bound {}, update after bind {}, {} images, {} samplers per stage)",
        properties.shaderSampledImageArrayDynamicIndexing,
        properties.descriptorBindingPartiallyBound,
        properties.descriptorBindingSampledImageUpdateAfterBind,
        properties.maxPerStageDescriptorSampledImages,
        properties.maxPerStageDescriptorSamplers);
    return false;
  }
  VkDescriptorSetLayoutBinding bindings[2] = {};
  bindings[0].binding = 0;
  bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
  bindings[0].descriptorCount = kImages;
  // XPS360 5t stages: vertex textures of the uber VS index the same set.
  const VkShaderStageFlags xps360_bindless_stages =
      VK_SHADER_STAGE_FRAGMENT_BIT |
      ((cvars::ps5_uber_tfetch || cvars::ps5_uber)  // XPS360 5u stages
           ? VK_SHADER_STAGE_VERTEX_BIT
           : 0);
  bindings[0].stageFlags = xps360_bindless_stages;
  bindings[1].binding = 1;
  bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
  bindings[1].descriptorCount = kSamplers;
  bindings[1].stageFlags = xps360_bindless_stages;
  VkDescriptorBindingFlags binding_flags[2] = {
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
          VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
          VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT};
  VkDescriptorSetLayoutBindingFlagsCreateInfo binding_flags_info = {
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
  binding_flags_info.bindingCount = 2;
  binding_flags_info.pBindingFlags = binding_flags;
  VkDescriptorSetLayoutCreateInfo layout_info = {
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  layout_info.pNext = &binding_flags_info;
  layout_info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
  layout_info.bindingCount = 2;
  layout_info.pBindings = bindings;
  if (dfn.vkCreateDescriptorSetLayout(device, &layout_info, nullptr,
                                      &xps360_bindless_layout_) != VK_SUCCESS) {
    xps360_bindless_layout_ = VK_NULL_HANDLE;
    XELOGW("XPS360 3g: bindless set layout creation failed");
    return false;
  }
  VkDescriptorPoolSize pool_sizes[2] = {
      {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kImages},
      {VK_DESCRIPTOR_TYPE_SAMPLER, kSamplers}};
  VkDescriptorPoolCreateInfo pool_info = {
      VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pool_info.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
  pool_info.maxSets = 1;
  pool_info.poolSizeCount = 2;
  pool_info.pPoolSizes = pool_sizes;
  if (dfn.vkCreateDescriptorPool(device, &pool_info, nullptr,
                                 &xps360_bindless_pool_) != VK_SUCCESS) {
    xps360_bindless_pool_ = VK_NULL_HANDLE;
    XELOGW("XPS360 3g: bindless descriptor pool creation failed");
    Xps360BindlessDestroy();
    return false;
  }
  VkDescriptorSetAllocateInfo allocate_info = {
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  allocate_info.descriptorPool = xps360_bindless_pool_;
  allocate_info.descriptorSetCount = 1;
  allocate_info.pSetLayouts = &xps360_bindless_layout_;
  if (dfn.vkAllocateDescriptorSets(device, &allocate_info,
                                   &xps360_bindless_set_) != VK_SUCCESS) {
    xps360_bindless_set_ = VK_NULL_HANDLE;
    XELOGW("XPS360 3g: bindless descriptor set allocation failed");
    Xps360BindlessDestroy();
    return false;
  }
  xps360_bindless_ = true;
  g_xps360_bindless_pixel_textures = true;
  XELOGI("XPS360 3g: bindless pixel textures on ({} images, {} samplers)",
         kImages, kSamplers);
  return true;
}

void VulkanCommandProcessor::Xps360BindlessDestroy() {
  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  // The set goes with its pool.
  xps360_bindless_set_ = VK_NULL_HANDLE;
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorPool, device,
                                         xps360_bindless_pool_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout,
                                         device, xps360_bindless_layout_);
  xps360_bindless_ = false;
  g_xps360_bindless_pixel_textures = false;
  xps360_bl_view_slots_.clear();
  xps360_bl_sampler_slots_.clear();
  xps360_bl_free_views_.clear();
  xps360_bl_free_samplers_.clear();
  xps360_bl_next_view_ = 0;
  xps360_bl_next_sampler_ = 0;
  for (uint32_t& null_slot : xps360_bl_null_slots_) {
    null_slot = UINT32_MAX;
  }
  xps360_bl_pending_.clear();
  std::memset(xps360_bl_view_cache_, 0, sizeof(xps360_bl_view_cache_));
}

uint32_t VulkanCommandProcessor::Xps360BindlessViewSlot(
    VkImageView view, xenos::FetchOpDimension dimension) {
  uint32_t kind = dimension == xenos::FetchOpDimension::k3DOrStacked ? 2
                  : dimension == xenos::FetchOpDimension::kCube      ? 1
                                                                     : 0;
  if (xps360_bl_null_slots_[kind] == UINT32_MAX) {
    // The null views get their slots before anything can overflow.
    VkImageView null_view = texture_cache_->Xps360NullImageView(dimension);
    uint32_t null_slot = xps360_bl_next_view_++;
    xps360_bl_view_slots_.emplace(null_view, null_slot);
    xps360_bl_pending_.push_back({0, null_slot, null_view, VK_NULL_HANDLE});
    xps360_bl_null_slots_[kind] = null_slot;
  }
  if (view == VK_NULL_HANDLE) {
    return xps360_bl_null_slots_[kind];
  }
  uint64_t handle = (uint64_t)view;
  Xps360BindlessCacheEntry& cache_entry =
      xps360_bl_view_cache_[(handle ^ (handle >> 6) ^ (handle >> 12)) & 63];
  if (cache_entry.handle == handle) {
    return cache_entry.slot;
  }
  uint32_t slot;
  auto it = xps360_bl_view_slots_.find(view);
  if (it != xps360_bl_view_slots_.end()) {
    slot = it->second;
  } else {
    if (!xps360_bl_free_views_.empty()) {
      slot = xps360_bl_free_views_.back();
      xps360_bl_free_views_.pop_back();
    } else if (xps360_bl_next_view_ < SpirvShaderTranslator::kBindlessImageCount) {
      slot = xps360_bl_next_view_++;
    } else {
      if (!xps360_bl_overflow_logged_) {
        xps360_bl_overflow_logged_ = true;
        XELOGE("XPS360 3g: out of bindless image slots, using null textures");
      }
      return xps360_bl_null_slots_[kind];
    }
    xps360_bl_view_slots_.emplace(view, slot);
    xps360_bl_pending_.push_back({0, slot, view, VK_NULL_HANDLE});
  }
  cache_entry.handle = handle;
  cache_entry.slot = slot;
  return slot;
}

// XPS360 6n: sampler memo. GetSamplerParameters depends only on the fetch
// constant words, the binding's filter overrides and anisotropic_override
// (kept in the key too). A hit used in this submission returns the sampler
// (UseSampler already moved it in the LRU); an older hit skips only
// GetSamplerParameters.
VkSampler VulkanCommandProcessor::Xps360SamplerFromMemo(
    const VulkanShader::SamplerBinding& binding,
    VulkanTextureCache::SamplerParameters& parameters_out) {
  if (xps360_ds3::f.c1) {  // XPS360 ds3 C1 entry: per-slot word memo
    return Xps360Ds3SamplerFromSlot(binding, parameters_out);
  }
  const uint32_t* const w =
      &register_file_->values[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 +
                              binding.fetch_constant * 6];
  const uint32_t bits =
      0x80000000u | uint32_t(binding.mag_filter) |
      (uint32_t(binding.min_filter) << 3) | (uint32_t(binding.mip_filter) << 6) |
      (uint32_t(binding.aniso_filter) << 9) |
      ((uint32_t(cvars::anisotropic_override + 1) & 0xFF) << 13);
  uint32_t h = w[0] * 0x9E3779B1u ^ w[1] * 0x85EBCA77u ^ w[2] * 0xC2B2AE3Du ^
               w[3] * 0x27D4EB2Fu ^ w[4] * 0x165667B1u ^ w[5] * 0xD3A2646Cu ^
               bits;
  h ^= h >> 15;
  h ^= h >> 7;
  Xps360SamplerMemo& m =
      xps360_sampler_memo_[h & (kXps360SamplerMemoSlots - 1)];
  const uint64_t submission = GetCurrentSubmission();
  if (m.binding_bits == bits && m.fetch[0] == w[0] && m.fetch[1] == w[1] &&
      m.fetch[2] == w[2] && m.fetch[3] == w[3] && m.fetch[4] == w[4] &&
      m.fetch[5] == w[5]) {
    parameters_out.value = m.parameters;
    if (m.submission == submission && m.sampler != VK_NULL_HANDLE) {
      return m.sampler;
    }
  } else {
    parameters_out = texture_cache_->GetSamplerParameters(binding);
    std::memcpy(m.fetch, w, sizeof(m.fetch));
    m.binding_bits = bits;
    m.parameters = parameters_out.value;
  }
  bool overflowed;
  const VkSampler sampler =
      texture_cache_->UseSampler(parameters_out, overflowed);
  m.sampler = sampler;
  m.submission = sampler != VK_NULL_HANDLE ? submission : 0;
  // VK_NULL_HANDLE: IssueDraw's UseSampler loop retries and handles overflow.
  return sampler;
}

uint32_t VulkanCommandProcessor::Xps360BindlessSamplerSlot(VkSampler sampler) {
  if (sampler == VK_NULL_HANDLE) {
    // Overflowed UseSampler - any valid sampler is better than none.
    return 0;
  }
  // XPS360 6n: handle -> slot cache in front of the map.
  const uint64_t xps360_handle = (uint64_t)sampler;
  Xps360BindlessCacheEntry& xps360_cache_entry = xps360_bl_sampler_cache_
      [(xps360_handle ^ (xps360_handle >> 6) ^ (xps360_handle >> 12)) & 63];
  if (xps360_cache_entry.handle == xps360_handle) {
    return xps360_cache_entry.slot;
  }
  auto it = xps360_bl_sampler_slots_.find(sampler);
  if (it != xps360_bl_sampler_slots_.end()) {
    xps360_cache_entry.handle = xps360_handle;
    xps360_cache_entry.slot = it->second;
    return it->second;
  }
  uint32_t slot;
  if (!xps360_bl_free_samplers_.empty()) {
    slot = xps360_bl_free_samplers_.back();
    xps360_bl_free_samplers_.pop_back();
  } else if (xps360_bl_next_sampler_ <
             SpirvShaderTranslator::kBindlessSamplerCount) {
    slot = xps360_bl_next_sampler_++;
  } else {
    if (!xps360_bl_overflow_logged_) {
      xps360_bl_overflow_logged_ = true;
      XELOGE("XPS360 3g: out of bindless sampler slots");
    }
    return 0;
  }
  xps360_bl_sampler_slots_.emplace(sampler, slot);
  xps360_bl_pending_.push_back({1, slot, VK_NULL_HANDLE, sampler});
  return slot;
}

void VulkanCommandProcessor::Xps360BindlessFlushWrites() {
  if (xps360_bl_pending_.empty()) {
    return;
  }
  size_t write_count = xps360_bl_pending_.size();
  xps360_bl_write_infos_.resize(write_count);
  xps360_bl_writes_.resize(write_count);
  for (size_t i = 0; i < write_count; ++i) {
    const Xps360BindlessWrite& pending = xps360_bl_pending_[i];
    VkDescriptorImageInfo& image_info = xps360_bl_write_infos_[i];
    image_info.sampler = pending.sampler;
    image_info.imageView = pending.view;
    image_info.imageLayout = pending.binding
                                 ? VK_IMAGE_LAYOUT_UNDEFINED
                                 : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkWriteDescriptorSet& write = xps360_bl_writes_[i];
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.pNext = nullptr;
    write.dstSet = xps360_bindless_set_;
    write.dstBinding = pending.binding;
    write.dstArrayElement = pending.slot;
    write.descriptorCount = 1;
    write.descriptorType = pending.binding ? VK_DESCRIPTOR_TYPE_SAMPLER
                                           : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    write.pImageInfo = &image_info;
    write.pBufferInfo = nullptr;
    write.pTexelBufferView = nullptr;
  }
  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  vulkan_device->functions().vkUpdateDescriptorSets(
      vulkan_device->device(), uint32_t(write_count), xps360_bl_writes_.data(),
      0, nullptr);
  xps360_bl_pending_.clear();
}

void VulkanCommandProcessor::Xps360BindlessForgetView(VkImageView view) {
#if XE_PLATFORM_PS5
  // XPS360 ds2 forget view: no record may still name the view.
  Xps360Ds2Sync(xps360_ds2::kReasonForget);
#endif
  Xps360SetReuseDrop();  // XPS360 5k: a view handle may be recycled
  if (!xps360_bindless_ || view == VK_NULL_HANDLE) {
    return;
  }
  auto it = xps360_bl_view_slots_.find(view);
  if (it == xps360_bl_view_slots_.end()) {
    return;
  }
  // The texture is past its last GPU use, so nothing pending reads the slot;
  // the next write to it goes to a slot no submitted work uses (update after
  // bind allows that while the set is bound).
  xps360_bl_free_views_.push_back(it->second);
  xps360_bl_view_slots_.erase(it);
  std::memset(xps360_bl_view_cache_, 0, sizeof(xps360_bl_view_cache_));
  // Belt and braces: recompute the current draw's indices.
  current_graphics_descriptor_set_values_up_to_date_ &=
      ~(UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel);
}

void VulkanCommandProcessor::Xps360BindlessForgetSampler(VkSampler sampler) {
#if XE_PLATFORM_PS5
  // XPS360 ds2 forget sampler: no record may still name the sampler.
  Xps360Ds2Sync(xps360_ds2::kReasonForget);
#endif
  Xps360SetReuseDrop();  // XPS360 5k: a sampler handle may be recycled
  // XPS360 6n: the memo and the slot cache may hold the handle.
  std::memset(xps360_sampler_memo_, 0, sizeof(xps360_sampler_memo_));
  std::memset(xps360_ds3_c1_, 0, sizeof(xps360_ds3_c1_));  // XPS360 ds3 C1 forget
  std::memset(xps360_bl_sampler_cache_, 0, sizeof(xps360_bl_sampler_cache_));
  if (!xps360_bindless_ || sampler == VK_NULL_HANDLE) {
    return;
  }
  auto it = xps360_bl_sampler_slots_.find(sampler);
  if (it == xps360_bl_sampler_slots_.end()) {
    return;
  }
  xps360_bl_free_samplers_.push_back(it->second);
  xps360_bl_sampler_slots_.erase(it);
  current_graphics_descriptor_set_values_up_to_date_ &=
      ~(UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel);
}

#if XE_PLATFORM_PS5
// XPS360 2l: constant register packets in bulk.
// XPS360 3i: shared apply body - Xps360ApplyConstantRun is used by this ring
// path (guest order) and by the split's replay (host order, from the log).
void VulkanCommandProcessor::WriteRegisterRangeFromRing(xe::RingBuffer* ring,
                                                        uint32_t base,
                                                        uint32_t num_registers) {
  if (xps360_split_a_) {
    // XPS360 3i: type-0 / SET_CONSTANT* into the front file.
    Xps360FrontWriteRangeFromRing(ring, base, num_registers);
    return;
  }
  const uint32_t end = base + num_registers;
  const bool floats = base >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
                      end <= XE_GPU_REG_SHADER_CONSTANT_511_W + 1;
  const bool fetches = base >= XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 &&
                       end <= XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5 + 1;
  if (!cvars::ps5_skip_same_constants || !(floats || fetches) ||
      num_registers > 2048) {
    // XPS360 4g (same-value fast path): a plain register already holding
    // the value - WriteRegister would only count it.
    const bool xps360_fast =
        cvars::ps5_reg_same_fast && cvars::ps5_sysconst_on_change;
#if !defined(XPS360_SPLIT_STATS) || !XPS360_SPLIT_STATS
    // XPS360 ds3 A1 entry: the class table (same effects, see xps360_ds3.h).
    if (xps360_ds3::f.a1 && xps360_fast && cvars::ps5_skip_same_constants &&
        !xps360_split_replaying_) {
      Xps360Ds3Type0Ring(ring, base, num_registers);
      return;
    }
    ++xps360_ds3::g.a1_old;
#endif
    for (uint32_t i = 0; i < num_registers; ++i) {
      const uint32_t data = ring->ReadAndSwap<uint32_t>();
      const uint32_t index = base + i;
      if (xps360_fast && index < XE_GPU_REG_SHADER_CONSTANT_000_X &&
          register_file_->values[index] == data &&
          !Xps360SideEffectRegister(index)) {
        if (!xps360_split_replaying_) {
          Xps360CountRegWrite(index, false);
        }
        ++xps360_g4_reg_fast_;
        continue;
      }
      VulkanCommandProcessor::WriteRegister(index, data);
    }
    return;
  }
  if (cvars::ps5_ring_inplace) {
    // XPS360 4g (ring in place): the run read where it lies in the ring,
    // swapped as it is applied; a run across the ring's end is two calls.
    const RingBuffer::ReadRange range =
        ring->BeginRead(num_registers * sizeof(uint32_t));
    const uint32_t first = uint32_t(range.first_length / sizeof(uint32_t));
    Xps360ApplyConstantRun<true>(
        base, reinterpret_cast<const uint32_t*>(range.first), first, floats);
    if (range.second && range.second_length) {
      Xps360ApplyConstantRun<true>(
          base + first, reinterpret_cast<const uint32_t*>(range.second),
          uint32_t(range.second_length / sizeof(uint32_t)), floats);
    }
    ring->EndRead(range);
    return;
  }
  alignas(32) uint32_t data[2048];
  ring->Read(reinterpret_cast<uint8_t*>(data),
             num_registers * sizeof(uint32_t));
  Xps360ApplyConstantRun<true>(base, data, num_registers, floats);
}

void VulkanCommandProcessor::Xps360ApplyRegisterRun(uint32_t base,
                                                    const uint32_t* host_values,
                                                    uint32_t n) {
  // XPS360 3i: B applying one run from the log - the same choice as above.
  const uint32_t end = base + n;
  const bool floats = base >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
                      end <= XE_GPU_REG_SHADER_CONSTANT_511_W + 1;
  const bool fetches = base >= XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 &&
                       end <= XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5 + 1;
  if (!cvars::ps5_skip_same_constants || !(floats || fetches) || n > 2048) {
    for (uint32_t i = 0; i < n; ++i) {
      VulkanCommandProcessor::WriteRegister(base + i, host_values[i]);
    }
    return;
  }
  Xps360ApplyConstantRun<false>(base, host_values, n, floats);
}

template <bool kGuestOrder>
void VulkanCommandProcessor::Xps360ApplyConstantRun(uint32_t base,
                                                    const uint32_t* data,
                                                    uint32_t num_registers,
                                                    bool floats) {
  uint32_t* const values = register_file_->values;
  if (floats) {
    uint64_t changed[8] = {};
    uint32_t xps360_first = 0;
#if defined(__AVX2__) && (!defined(XPS360_SPLIT_STATS) || !XPS360_SPLIT_STATS)
    {  // XPS360 5g: float constants 8 at a time
      const __m256i bswap = _mm256_setr_epi8(
          3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7,
          6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
      uint32_t i = 0;
      for (; i + 8 <= num_registers; i += 8) {
        __m256i v = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(data + i));
        if (kGuestOrder) v = _mm256_shuffle_epi8(v, bswap);
        uint32_t* const dst = values + base + i;
        const __m256i old =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst));
        uint32_t ne = ~uint32_t(_mm256_movemask_ps(
                          _mm256_castsi256_ps(_mm256_cmpeq_epi32(v, old)))) &
                      0xFFu;
        if (!ne) continue;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), v);
        while (ne) {
          const uint32_t lane = uint32_t(__builtin_ctz(ne));
          ne &= ne - 1;
          const uint32_t constant =
              (base + i + lane - XE_GPU_REG_SHADER_CONSTANT_000_X) >> 2;
          changed[constant >> 6] |= uint64_t(1) << (constant & 63);
        }
      }
      xps360_first = i;
    }
#endif
    for (uint32_t i = xps360_first; i < num_registers; ++i) {
      const uint32_t value = kGuestOrder ? xe::byte_swap(data[i]) : data[i];
      const uint32_t index = base + i;
      if (kGuestOrder) {
        Xps360CountRegWrite(index, values[index] != value);  // XPS360 3i step 0
      }
      if (values[index] != value) {
        values[index] = value;
        const uint32_t constant = (index - XE_GPU_REG_SHADER_CONSTANT_000_X) >> 2;
        changed[constant >> 6] |= uint64_t(1) << (constant & 63);
      }
    }
    if (frame_open_) {
      uint64_t vertex_hit = 0, pixel_hit = 0;
      for (uint32_t i = 0; i < 4; ++i) {
        vertex_hit |= changed[i] & current_float_constant_map_vertex_[i];
        pixel_hit |= changed[4 + i] & current_float_constant_map_pixel_[i];
      }
      if (vertex_hit) {
        current_constant_buffers_up_to_date_ &=
            ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatVertex);
      }
      if (pixel_hit) {
        current_constant_buffers_up_to_date_ &=
            ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatPixel);
      }
    }
    return;
  }
  uint32_t last_fetch = UINT32_MAX;
  for (uint32_t i = 0; i < num_registers; ++i) {
    const uint32_t value = kGuestOrder ? xe::byte_swap(data[i]) : data[i];
    const uint32_t index = base + i;
    if (kGuestOrder) {
      Xps360CountRegWrite(index, values[index] != value);  // XPS360 3i step 0
    }
    if (values[index] == value) {
      continue;
    }
    values[index] = value;
    xps360_fetch_written_ = true;  // XPS360 3e (bulk path)
    ++xps360_ds_fetch_gen_;  // XPS360 DS fetch gen (bulk)
    xps360_fetch_changed_slots_ |=  // XPS360 4g (fetch slots, bulk)
        UINT32_C(1) << ((index - XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0) / 6);
    current_constant_buffers_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFetch);
    const uint32_t fetch = (index - XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0) / 6;
    if (texture_cache_ && fetch != last_fetch) {
      texture_cache_->TextureFetchConstantWritten(fetch);
      last_fetch = fetch;
    }
  }
}
#endif  // XPS360 2l

#define COMMAND_PROCESSOR VulkanCommandProcessor
#include "../pm4_command_processor_implement.h"
#undef COMMAND_PROCESSOR
}  // namespace vulkan
}  // namespace gpu
}  // namespace xe
