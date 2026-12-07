// XPS360 pq: picture-quality passes on the game's frame, at its own size, in
// the swap (gpu/vulkan/xps360_pq_swap.inc): after Edge's gamma ramp (+ FXAA),
// before the in-game overlay is drawn on it and before the presenter scales
// it to the TV. One descriptor set layout for every pass:
//   0 linear clamp sampler, 1 point clamp sampler,
//   2 the frame (a copy of the guest output), 3 SMAA edges, 4 SMAA area
//   texture, 5 SMAA search texture, 6 SMAA blend weights,
//   7 the pass's storage output.
// SMAA 1x (xps360_smaa.hlsli = SMAA.hlsl, MIT, Jorge Jimenez, Jose I.
// Echevarria, Belen Masia, Fernando Navarro, Diego Gutierrez) as ported to
// XPSemu (colour edge detection, SMAA_PRESET_HIGH), here as compute passes.

struct XePqPush {
  float4 rt;        // 1/w, 1/h, w, h (SMAA_RT_METRICS)
  uint2 size;       // w, h
  float cas_peak;   // CAS: -1 / lerp(8, 5, sharpness)
  float inv_gamma;  // 1 / ps5_gamma
  uint cas_on;
  uint gamma_on;
  uint pad0;
  uint pad1;
};
[[vk::push_constant]] ConstantBuffer<XePqPush> xe_pq;

[[vk::binding(0, 0)]] SamplerState xe_pq_linear;
[[vk::binding(1, 0)]] SamplerState xe_pq_point;
[[vk::binding(2, 0)]] Texture2D<float4> xe_pq_color;
[[vk::binding(3, 0)]] Texture2D<float4> xe_pq_edges;
[[vk::binding(4, 0)]] Texture2D<float4> xe_pq_area;
[[vk::binding(5, 0)]] Texture2D<float4> xe_pq_search;
[[vk::binding(6, 0)]] Texture2D<float4> xe_pq_blend;

#define SMAA_CUSTOM_SL 1
// XPS360 smu: Anti-aliasing 3 = SMAA Ultra (its edge + weight passes are
// built with XPS360_SMAA_ULTRA; the blend pass is the same for both).
#if XPS360_SMAA_ULTRA
#define SMAA_PRESET_ULTRA 1
#else
#define SMAA_PRESET_HIGH 1
#endif
#define SMAA_RT_METRICS xe_pq.rt
#define SMAATexture2D(tex) Texture2D<float4> tex
#define SMAATexturePass2D(tex) tex
#define SMAASampleLevelZero(tex, coord) tex.SampleLevel(xe_pq_linear, coord, 0)
#define SMAASampleLevelZeroPoint(tex, coord) tex.SampleLevel(xe_pq_point, coord, 0)
#define SMAASampleLevelZeroOffset(tex, coord, offset) \
  tex.SampleLevel(xe_pq_linear, coord, 0, offset)
#define SMAASample(tex, coord) tex.SampleLevel(xe_pq_linear, coord, 0)
#define SMAASamplePoint(tex, coord) tex.SampleLevel(xe_pq_point, coord, 0)
#define SMAASampleOffset(tex, coord, offset) \
  tex.SampleLevel(xe_pq_linear, coord, 0, offset)
#define SMAA_FLATTEN [flatten]
#define SMAA_BRANCH [branch]
// Compute has no discard: an edge pass that finds no edge writes zero.
#define discard return float2(0.0, 0.0)
#include "xps360_smaa.hlsli"
#undef discard

float2 XePqUv(uint2 p) { return (float2(p) + 0.5) * xe_pq.rt.xy; }
