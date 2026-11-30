// XPS360 dt-h: a shader's texture / sampler binding lists straight from its
// analysed microcode, by Edge's own rules, without a SPIR-V translation.
//
// Edge gathers the lists while translating a shader (SpirvShaderTranslator::
// ProcessTextureFetchInstruction -> FindOrAddSamplerBinding /
// FindOrAddTextureBinding, published in PostTranslation); they do not depend
// on the modification. The ucode analysis (Shader::GatherTextureFetchInformation)
// already keeps every texture fetch instruction in program order (setTexLOD /
// setGradients left out), so the lists can be rebuilt from it with the same
// tests the translator makes before it asks for a binding:
//   - nothing to fetch (no used non-zero component; getWeights drops W):
//     no binding;
//   - getGradients and getBorderColorFrac: no texture needed, no binding;
//   - getCompTexLOD with explicit LOD or register gradients: translation
//     error, zeros, no binding;
//   - getWeights: no binding;
//   - otherwise: sampler (fetch constant, mag, min, mip - linear for
//     getCompTexLOD -, aniso only with a computed LOD, clamped to 16:1),
//     then the unsigned and signed 2D-array / cube image (1D -> 2D, stacked ->
//     2D), then for 3D / stacked the unsigned and signed 3D image.
// The caller adopts the lists (SpirvShader::Xps360AdoptBindings, ss3) and
// leaves the translation to the pipeline's creation thread; every later real
// translation compares its own lists with them (ss3 t-check, "bindings
// MISMATCH"). Host-checked against Edge's translator on the 5-title corpus
// (K:\hydroid-work\tmp\dth\bg).
//
// Header-only, no state: used by vulkan_pipeline_cache.cc (patch section
// "dth") and by the host test.

#ifndef XENIA_GPU_XPS360_DTH_BINDINGS_H_
#define XENIA_GPU_XPS360_DTH_BINDINGS_H_

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "xenia/gpu/spirv_shader.h"
#include "xenia/gpu/ucode.h"
#include "xenia/gpu/xenos.h"

namespace xe {
namespace gpu {
namespace xps360_dth {

struct GatheredBindings {
  std::vector<SpirvShader::TextureBinding> textures;
  std::vector<SpirvShader::SamplerBinding> samplers;
  uint32_t used_texture_mask = 0;
};

// Edge's bindless pixel-texture caps (SpirvShaderTranslator
// kBindlessIndexTextureMax / kBindlessIndexSamplerMax): past them the
// translator stops adding; such a shader keeps the old path (false).
constexpr size_t kMaxTextures = 96;
constexpr size_t kMaxSamplers = 32;

inline size_t AddTexture(GatheredBindings& b, uint32_t fetch_constant,
                         xenos::FetchOpDimension dimension, bool is_signed) {
  if (dimension == xenos::FetchOpDimension::k1D) {
    dimension = xenos::FetchOpDimension::k2D;
  }
  for (size_t i = 0; i < b.textures.size(); ++i) {
    const SpirvShader::TextureBinding& t = b.textures[i];
    if (uint32_t(t.fetch_constant) == fetch_constant &&
        t.dimension == dimension && (t.is_signed != 0) == is_signed) {
      return i;
    }
  }
  SpirvShader::TextureBinding& t = b.textures.emplace_back();
  std::memset(&t, 0, sizeof(t));  // stable bytes (hashed / memcmp'd)
  t.fetch_constant = fetch_constant;
  t.dimension = dimension;
  t.is_signed = is_signed ? 1 : 0;
  b.used_texture_mask |= UINT32_C(1) << fetch_constant;
  return b.textures.size() - 1;
}

inline size_t AddSampler(GatheredBindings& b, uint32_t fetch_constant,
                         xenos::TextureFilter mag, xenos::TextureFilter min,
                         xenos::TextureFilter mip, xenos::AnisoFilter aniso) {
  if (aniso != xenos::AnisoFilter::kUseFetchConst) {
    aniso = std::min(aniso, xenos::AnisoFilter::kMax_16_1);
  }
  for (size_t i = 0; i < b.samplers.size(); ++i) {
    const SpirvShader::SamplerBinding& s = b.samplers[i];
    if (uint32_t(s.fetch_constant) == fetch_constant && s.mag_filter == mag &&
        s.min_filter == min && s.mip_filter == mip && s.aniso_filter == aniso) {
      return i;
    }
  }
  SpirvShader::SamplerBinding& s = b.samplers.emplace_back();
  std::memset(&s, 0, sizeof(s));
  s.fetch_constant = fetch_constant;
  s.mag_filter = mag;
  s.min_filter = min;
  s.mip_filter = mip;
  s.aniso_filter = aniso;
  return b.samplers.size() - 1;
}

// False: not gathered (not analysed, or over the bindless caps) - keep the
// old path for this shader.
inline bool Gather(const Shader& shader, GatheredBindings& out) {
  out.textures.clear();
  out.samplers.clear();
  out.used_texture_mask = 0;
  if (!shader.is_ucode_analyzed()) {
    return false;
  }
  const bool pixel = shader.type() == xenos::ShaderType::kPixel;
  for (const Shader::TextureBinding& tb : shader.texture_bindings()) {
    const ParsedTextureFetchInstruction& in = tb.fetch_instr;
    uint32_t nonzero = in.GetNonZeroResultComponents();
    switch (in.opcode) {
      case ucode::FetchOpcode::kTextureFetch:
      case ucode::FetchOpcode::kGetTextureComputedLod:
      case ucode::FetchOpcode::kGetTextureGradients:
      case ucode::FetchOpcode::kGetTextureBorderColorFrac:
        break;
      case ucode::FetchOpcode::kGetTextureWeights:
        nonzero &= ~uint32_t(0b1000);
        break;
      default:
        // setTexLOD / setGradients are not in the analysis list; anything
        // else is a translation error in Edge (no binding).
        nonzero = 0;
        break;
    }
    if (!nonzero) {
      continue;
    }
    if (in.opcode == ucode::FetchOpcode::kGetTextureGradients ||
        in.opcode == ucode::FetchOpcode::kGetTextureBorderColorFrac ||
        in.opcode == ucode::FetchOpcode::kGetTextureWeights) {
      continue;
    }
    // ShaderTranslator::TextureFetchUsesComputedLod.
    const bool computed = in.attributes.use_computed_lod &&
                          (pixel || in.attributes.use_register_gradients);
    const bool lod_query =
        in.opcode == ucode::FetchOpcode::kGetTextureComputedLod;
    if (lod_query && (!computed || in.attributes.use_register_gradients)) {
      continue;
    }
    const uint32_t fc = in.operands[1].storage_index;
    AddSampler(out, fc, in.attributes.mag_filter, in.attributes.min_filter,
               lod_query ? xenos::TextureFilter::kLinear
                         : in.attributes.mip_filter,
               computed ? in.attributes.aniso_filter
                        : xenos::AnisoFilter::kDisabled);
    const xenos::FetchOpDimension d2 =
        in.dimension == xenos::FetchOpDimension::k3DOrStacked
            ? xenos::FetchOpDimension::k2D
            : in.dimension;
    AddTexture(out, fc, d2, false);
    AddTexture(out, fc, d2, true);
    if (in.dimension == xenos::FetchOpDimension::k3DOrStacked) {
      AddTexture(out, fc, xenos::FetchOpDimension::k3DOrStacked, false);
      AddTexture(out, fc, xenos::FetchOpDimension::k3DOrStacked, true);
    }
  }
  return out.textures.size() <= kMaxTextures &&
         out.samplers.size() <= kMaxSamplers;
}

}  // namespace xps360_dth
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_XPS360_DTH_BINDINGS_H_
