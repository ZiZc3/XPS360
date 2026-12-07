// XE_NO_MSL
// XPS360 smu: SMAA Ultra edges (threshold 0.05) - the High pass with SMAA_PRESET_ULTRA.
#define XPS360_SMAA_ULTRA 1
// XPS360 pq: SMAA 1x pass 1 - colour edges of the frame into an RG8 image.
#include "xps360_pq_common.hlsli"

[[vk::binding(7, 0)]] [[vk::image_format("rg8")]] RWTexture2D<float4> xe_pq_out;

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (any(id.xy >= xe_pq.size)) {
    return;
  }
  float2 uv = XePqUv(id.xy);
  float4 offset[3];
  SMAAEdgeDetectionVS(uv, offset);
  float2 e = SMAAColorEdgeDetectionPS(uv, offset, xe_pq_color);
  xe_pq_out[id.xy] = float4(e, 0.0, 0.0);
}
