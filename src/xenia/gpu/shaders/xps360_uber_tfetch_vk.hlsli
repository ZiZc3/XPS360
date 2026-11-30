// XPS360 5t (ubershader plan P3b): the Vulkan side of the texture fetch hooks
// (xps360_uber_tfetch.hlsli) - XPS360 3g's bindless set and the per-draw slot
// table. Include after xps360_uber_interface.hlsli and before
// xps360_uber_tfetch.hlsli.
//
// The front-end defines first:
//   XE_UBER_TFETCH_PIXEL  1 in the pixel shader, 0 in the vertex shader (no
//                         implicit LOD / derivatives / LOD query outside a PS)
//   uint XeUberTfetchFetchWord(uint fetch_const, uint word);  // set 1 b4
//   uint XeUberTfetchSysDword(uint dword_index);              // set 1 b0
// (the front-end owns the system / fetch constant buffers).
//
// Bindings (same as translated shaders with ps5_bindless_textures):
//   set 3 binding 0  sampled images: 2D array / cube / 3D arrays aliased
//   set 3 binding 1  samplers
//   set 1 binding 5  the slot table (kConstantBufferTextureIndices; the uber
//                    draw binds Xps360UberTfetchTable's 1 KB there)
// The bindless set layout must include VK_SHADER_STAGE_VERTEX_BIT for vertex
// textures (patch section 5t does that when ps5_uber_tfetch is on).

#ifndef XPS360_UBER_TFETCH_VK_HLSLI_
#define XPS360_UBER_TFETCH_VK_HLSLI_

#ifndef XE_UBER_TFETCH_PIXEL
#define XE_UBER_TFETCH_PIXEL 1
#endif

#define XE_UBER_BINDLESS_IMAGE_COUNT 32768
#define XE_UBER_BINDLESS_SAMPLER_COUNT 4096

[[vk::binding(0, 3)]] Texture2DArray<float4>
    xe_uber_images_2d[XE_UBER_BINDLESS_IMAGE_COUNT];
[[vk::binding(0, 3)]] TextureCube<float4>
    xe_uber_images_cube[XE_UBER_BINDLESS_IMAGE_COUNT];
[[vk::binding(0, 3)]] Texture3D<float4>
    xe_uber_images_3d[XE_UBER_BINDLESS_IMAGE_COUNT];
[[vk::binding(1, 3)]] SamplerState
    xe_uber_samplers[XE_UBER_BINDLESS_SAMPLER_COUNT];
[[vk::binding(5, 1)]] cbuffer XeUberTfetchTableBuffer {
  uint4 xe_uber_tfetch_table[64];
};

uint XeUberTfetchTable(uint index) {
  return xe_uber_tfetch_table[index >> 2u][index & 3u];
}

float XeUberDdx(float v) {
#if XE_UBER_TFETCH_PIXEL
  // The translator's OpDPdxCoarse / OpDPdxFine (cvar spirv_fine_derivatives).
  float fine = ddx_fine(v);
  float coarse = ddx_coarse(v);
  return (XeUberTfetchTable(225u) & 16u) != 0u ? fine : coarse;
#else
  return 0.0;
#endif
}
float XeUberDdy(float v) {
#if XE_UBER_TFETCH_PIXEL
  float fine = ddy_fine(v);
  float coarse = ddy_coarse(v);
  return (XeUberTfetchTable(225u) & 16u) != 0u ? fine : coarse;
#else
  return 0.0;
#endif
}

float4 XeUberTexSample(uint kind, uint image_slot, uint sampler_slot,
                       float3 coords, uint mode, float lod_or_bias,
                       float3 grad_h, float3 grad_v) {
  SamplerState s = xe_uber_samplers[sampler_slot];
  if (kind == 2u) {
    Texture3D<float4> t = xe_uber_images_3d[image_slot];
    if (mode == 2u) return t.SampleGrad(s, coords, grad_h, grad_v);
#if XE_UBER_TFETCH_PIXEL
    if (mode == 1u) return t.SampleBias(s, coords, lod_or_bias);
#endif
    return t.SampleLevel(s, coords, lod_or_bias);
  }
  if (kind == 1u) {
    TextureCube<float4> t = xe_uber_images_cube[image_slot];
    if (mode == 2u) return t.SampleGrad(s, coords, grad_h, grad_v);
#if XE_UBER_TFETCH_PIXEL
    if (mode == 1u) return t.SampleBias(s, coords, lod_or_bias);
#endif
    return t.SampleLevel(s, coords, lod_or_bias);
  }
  Texture2DArray<float4> t = xe_uber_images_2d[image_slot];
  if (mode == 2u) return t.SampleGrad(s, coords, grad_h.xy, grad_v.xy);
#if XE_UBER_TFETCH_PIXEL
  if (mode == 1u) return t.SampleBias(s, coords, lod_or_bias);
#endif
  return t.SampleLevel(s, coords, lod_or_bias);
}

float XeUberTexQueryLod(uint kind, uint image_slot, uint sampler_slot,
                        float3 coords) {
#if XE_UBER_TFETCH_PIXEL
  SamplerState s = xe_uber_samplers[sampler_slot];
  if (kind == 2u) {
    return xe_uber_images_3d[image_slot].CalculateLevelOfDetailUnclamped(
        s, coords);
  }
  if (kind == 1u) {
    return xe_uber_images_cube[image_slot].CalculateLevelOfDetailUnclamped(
        s, coords);
  }
  return xe_uber_images_2d[image_slot].CalculateLevelOfDetailUnclamped(
      s, coords.xy);
#else
  return 0.0;
#endif
}

#endif  // XPS360_UBER_TFETCH_VK_HLSLI_
