// XPS360 dt-h: ucode -> SPIR-V translation meter (which thread pays for
// Edge's SPIR-V translations, per frame) - shared by the pipeline cache's
// TranslateAnalyzedShader (every thread) and the per-swap line
// (gpu/vulkan/xps360_dth.inc). Always counted (two clock reads per
// translation); printed only on frames >= 100 ms with ps5_direct_wait_log.

#ifndef XENIA_GPU_VULKAN_XPS360_DTH_H_
#define XENIA_GPU_VULKAN_XPS360_DTH_H_

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>

#include "xenia/base/cvar.h"

DECLARE_bool(ps5_lazy_spirv);       // vulkan_pipeline_cache.cc (dth)
DECLARE_bool(ps5_late_bind);        // vulkan_command_processor.cc (7s)
DECLARE_bool(ps5_direct_wait_log);  // vulkan_pipeline_cache.cc (dt-d)

namespace xps360_dth {

inline uint64_t NowNs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}

struct TranslateMeter {
  // [0] = the GPU thread (the thread that swaps), [1] = every other thread.
  std::atomic<uint64_t> n[2] = {}, bytes[2] = {}, ns[2] = {};
  std::atomic<uint64_t> max_ns[2] = {};
  // Whole run (GPU thread / others).
  std::atomic<uint64_t> run_n[2] = {}, run_ns[2] = {};
  std::atomic<bool> gpu_known{false};
  std::thread::id gpu_thread;
};
inline TranslateMeter g_translate;

// One finished ucode -> SPIR-V translation (VulkanPipelineCache::
// TranslateAnalyzedShader, any thread).
inline void NoteTranslation(uint64_t ns, uint64_t bytes) {
  TranslateMeter& m = g_translate;
  const int k = m.gpu_known.load(std::memory_order_acquire) &&
                        std::this_thread::get_id() == m.gpu_thread
                    ? 0
                    : 1;
  m.n[k].fetch_add(1, std::memory_order_relaxed);
  m.bytes[k].fetch_add(bytes, std::memory_order_relaxed);
  m.ns[k].fetch_add(ns, std::memory_order_relaxed);
  m.run_n[k].fetch_add(1, std::memory_order_relaxed);
  m.run_ns[k].fetch_add(ns, std::memory_order_relaxed);
  uint64_t mx = m.max_ns[k].load(std::memory_order_relaxed);
  while (ns > mx &&
         !m.max_ns[k].compare_exchange_weak(mx, ns, std::memory_order_relaxed)) {
  }
}

}  // namespace xps360_dth

#endif  // XENIA_GPU_VULKAN_XPS360_DTH_H_
