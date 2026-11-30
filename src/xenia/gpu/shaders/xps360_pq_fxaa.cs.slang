// XE_NO_MSL
// XPS360 pq: FXAA (NVIDIA FXAA 3.11 by Timothy Lottes, BSD-3-Clause,
// third_party/fxaa) as one of our passes, tuned as XPSemu's FXAA (PCSX2's
// tuning): edges only - no sub-pixel blur, so texture detail stays - with the
// high quality search (preset 39); luma = green. Frame copy -> guest output.
// Bindings: xps360_pq_common.hlsli's set (8x8 groups, push constants XePqPush).
// Never put this module into Edge's FXAA pipeline (fxaa_pipeline_layout_:
// set 0 storage image, set 1 combined sampler, 16-byte push) - the layouts do
// not match and the GPU faults (XPS360 fxaa, 2026-11-23).
#include "xps360_pq_common.hlsli"

#define FXAA_PC 1
#define FXAA_HLSL_5 1
#define FXAA_GREEN_AS_LUMA 1
#define FXAA_QUALITY__PRESET 39
#include "../../../../third_party/fxaa/FXAA3_11.h"

[[vk::binding(7, 0)]] [[vk::image_format("rgb10_a2")]] RWTexture2D<float4> xe_pq_out;

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (any(id.xy >= xe_pq.size)) {
    return;
  }
  FxaaTex t;
  t.smpl = xe_pq_linear;
  t.tex = xe_pq_color;
  float2 rcp = xe_pq.rt.xy;
  float3 c = FxaaPixelShader(
                 (float2(id.xy) + 0.5) * rcp,
                 (float2(id.xy).xyxy + float2(0.0, 1.0).xxyy) * rcp.xyxy, t, t, t,
                 rcp, float2(-0.5, 0.5).xxyy * rcp.xyxy,
                 float2(-2.0, 2.0).xxyy * rcp.xyxy,
                 float2(8.0, -4.0).xxyy * rcp.xyxy, 0.0, 0.063, 0.0312, 8.0,
                 0.125, 0.05, float4(1.0, -1.0, 0.25, -0.25))
                 .rgb;
  xe_pq_out[id.xy] = float4(c, 1.0);
}
