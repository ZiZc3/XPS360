// XPS360 ss (SpeedShader v1): stage objects of the game's REAL shaders.
//
// Today a draw whose pipeline isn't compiled waits for it (7s late bind), and
// a pipeline is (vertex shader, pixel shader, all state, render pass), so
// nothing can be compiled before the draw. Here every translated vertex
// shader and every translated pixel shader is also compiled on its own, as an
// unlinked VK_EXT_shader_object ("stage object"): no partner, no state. A
// draw whose pipeline isn't ready binds the two stage objects and sets every
// fixed-function state dynamically (5u's state mapping and executor); it
// waits only for a stage object that isn't compiled yet. The real pipeline is
// still created on the creation threads and is bound as soon as it exists.
//
// This header: one stage object and the deferred command that binds a pair
// (DeferredCommandBuffer::CmdXps360Ss, replayed by Xps360SsExecute).

#ifndef XENIA_GPU_VULKAN_XPS360_SS_H_
#define XENIA_GPU_VULKAN_XPS360_SS_H_

#include <atomic>
#include <cstdint>

#include "xenia/gpu/vulkan/xps360_uber_state.h"
#include "xenia/ui/vulkan/vulkan_api.h"

namespace xe {
namespace gpu {
namespace vulkan {

struct Xps360SsStage {
  enum : uint32_t { kQueued, kCompiling, kReady, kFailed };
  // kDirect (dt-b): the object came from the direct translator
  // (gpu/vulkan/xps360_dt_direct.inc), not from SPIR-V.
  enum : uint8_t { kFromDraw, kFromRadar, kFixed, kDirect };
  // dt-b: direct translator state of the stage (0 untried, 1 refused for
  // the run, 2 waiting for its self-check).
  std::atomic<uint8_t> direct{0};
  std::atomic<VkShaderEXT> shader{VK_NULL_HANDLE};
  std::atomic<uint32_t> state{kQueued};
  // pthread of the radar worker compiling it (a draw that needs it raises
  // that thread's priority), 0 = none.
  std::atomic<uint64_t> worker{0};
  uint64_t ucode_hash = 0;
  uint64_t modification = 0;
  uint8_t pixel = 0;
  uint8_t origin = kFromDraw;
  // GPU thread only: a draw has asked for it.
  bool drawn = false;
  // dt-d (ps5_direct_mixed, direct-only store, GPU thread): the stage was
  // refused by the direct translator and queued for a SPIR-V stage object.
  bool spirv_queued = false;
};

struct Xps360SsBind {
  // The draw's real pipeline (VulkanPipelineCache::Pipeline::pipeline): bound
  // instead of the stage objects once it exists, unless |force|.
  const std::atomic<VkPipeline>* pipeline;
  // The VulkanPipelineCache::Pipeline that atomic belongs to.
  void* pipeline_entry;
  const Xps360SsStage* vertex;
  // Null = no fragment shader (depth-only draw that writes depth).
  const Xps360SsStage* fragment;
  uint32_t force;
  // Shaders filled at replay; viewport and scissor right before the draw.
  Xps360UberState state;
};

// Replays one bind. False: nothing could be bound (neither the pipeline nor
// both stage objects exist - creation failed), the draws up to the next bind
// are dropped, as for 7s.
bool Xps360SsExecute(VkCommandBuffer command_buffer,
                     PFN_vkCmdBindPipeline bind_pipeline,
                     const Xps360SsBind& bind);

// Round 2 (xps360_ss_stages.inc): a submission waits for these stages - their
// compiles go first (and the compile threads up, ps5_ss_wait_boost) until
// Xps360SsUrgentEnd. GPU thread; no-ops while the store does not exist.
void Xps360SsUrgent(const Xps360SsStage* vertex,
                    const Xps360SsStage* fragment);
void Xps360SsUrgentEnd();

// Replay counters (any thread): stage objects bound, the real pipeline bound
// instead, dropped.
extern std::atomic<uint64_t> g_xps360_ss_replay_stage;
extern std::atomic<uint64_t> g_xps360_ss_replay_pipeline;
extern std::atomic<uint64_t> g_xps360_ss_replay_dropped;

// dt-b (gpu/vulkan/xps360_dt_direct.inc): a replayed bind with a direct
// stage - drawn with the direct objects (|pipeline_bound| false) or with its
// real pipeline, which has arrived since (the swap). No-op while the direct
// translator is off.
void Xps360DtdNoteReplay(const void* pipeline_entry, bool pipeline_bound);

// [v2] (gpu/vulkan/xps360_dt_direct.inc, ps5_direct_async): Xps360SsAwait
// runs one queued direct-translation job on the GPU thread (|want_a| /
// |want_b|'s first) instead of sleeping. False: none queued / async off.
// Xps360SsStage::direct 3 = in flight on a dt worker (state kCompiling).
bool Xps360DtdHelp(const Xps360SsStage* want_a, const Xps360SsStage* want_b);

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_VULKAN_XPS360_SS_H_
