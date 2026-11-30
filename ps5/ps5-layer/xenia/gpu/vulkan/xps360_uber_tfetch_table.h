// XPS360 5t (ubershader plan P3b): the CPU side of the ubershader's texture
// fetch - which textures and samplers an interpreted draw can fetch, read
// from the analyzed ucode (Shader::AnalyzeUcode's texture bindings, no SPIR-V
// translation), and the per-draw slot table the GPU side
// (shaders/xps360_uber_tfetch.hlsli) reads.
//
// Per uber draw (P4):
//   1. Xps360UberTfetchRequest request;
//      Xps360UberTfetchGather(vertex_shader, request);
//      Xps360UberTfetchGather(pixel_shader, request);   // once per shader pair
//   2. OR request.used_texture_mask into the mask passed to
//      texture_cache_->RequestTextures (VulkanCommandProcessor::
//      xps360_uber_texture_mask_ does it in IssueDraw), so every texture the
//      draw can fetch is loaded.
//   3. VulkanCommandProcessor::Xps360UberTfetchFillTable(request, table)
//      writes the 1 KB table (bindless image + sampler slots, flags) into a
//      uniform buffer bound at set 1 binding 5 for the uber draw, and the
//      bindless set (XPS360 3g) at set 3.
// Everything is inert unless the uber path calls it (ps5_uber_tfetch).

#ifndef XENIA_GPU_VULKAN_XPS360_UBER_TFETCH_TABLE_H_
#define XENIA_GPU_VULKAN_XPS360_UBER_TFETCH_TABLE_H_

#include <cstdint>
#include <vector>

#include "xenia/gpu/shader.h"
#include "xenia/gpu/spirv_shader.h"

namespace xe {
namespace gpu {
namespace vulkan {

// Keep in sync with XE_UBER_TFT_* in shaders/xps360_uber_tfetch.hlsli.
constexpr uint32_t kXps360UberTftImageBase = 0;     // [fc * 6 + kind * 2 + s]
constexpr uint32_t kXps360UberTftSamplerBase = 192; // (key << 16) | slot
constexpr uint32_t kXps360UberTftSamplerMax = 32;
constexpr uint32_t kXps360UberTftSamplerCount = 224;
constexpr uint32_t kXps360UberTftFlags = 225;
constexpr uint32_t kXps360UberTftSize = 256;  // uints (1 KB)
constexpr uint32_t kXps360UberTftFlagPointSnap = 1;
constexpr uint32_t kXps360UberTftFlagBorderColorFrac = 2;
constexpr uint32_t kXps360UberTftFlagResScaledOffsets = 4;
constexpr uint32_t kXps360UberTftFlagShaderSwizzle = 8;
constexpr uint32_t kXps360UberTftFlagFineDerivatives = 16;
// Image kinds = the 3g bindless arrays: 0 2D array, 1 cube, 2 3D.
constexpr uint32_t kXps360UberTexKindCount = 3;

struct Xps360UberTfetchRequest {
  // Fetch constants whose textures the draw samples (RequestTextures).
  uint32_t used_texture_mask = 0;
  // Per fetch constant, bit (kind * 2 + signed) = that view is needed.
  uint8_t image_needs[32] = {};
  // Unique samplers (the translator's SamplerBinding after its aniso clamp).
  std::vector<SpirvShader::SamplerBinding> samplers;
  // More than kXps360UberTftSamplerMax samplers: the extra fetches return 0
  // (the translator's "too many bindings" case).
  bool sampler_overflow = false;

  void Clear() {
    used_texture_mask = 0;
    for (uint8_t& needs : image_needs) needs = 0;
    samplers.clear();
    sampler_overflow = false;
  }
};

// The 14-bit sampler key the GPU side builds from the instruction.
inline uint32_t Xps360UberTfetchSamplerKey(
    const SpirvShader::SamplerBinding& binding) {
  return uint32_t(binding.fetch_constant) |
         (uint32_t(binding.mag_filter) << 5) |
         (uint32_t(binding.min_filter) << 7) |
         (uint32_t(binding.mip_filter) << 9) |
         (uint32_t(binding.aniso_filter) << 11);
}

// Adds what one analyzed shader (vertex or pixel) can fetch. The shader must
// have been through AnalyzeUcode.
void Xps360UberTfetchGather(const Shader& shader,
                            Xps360UberTfetchRequest& request);

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_VULKAN_XPS360_UBER_TFETCH_TABLE_H_
