// XE_NO_MSL
// XPS360 smu: SMAA Ultra weights (search 32 / diagonal 16) - the High pass with SMAA_PRESET_ULTRA.
#define XPS360_SMAA_ULTRA 1
// XPS360 pq: SMAA 1x pass 2 - blending weights from the edges (area and
// search textures) into an RGBA8 image.
#include "xps360_pq_common.hlsli"

[[vk::binding(7, 0)]] [[vk::image_format("rgba8")]] RWTexture2D<float4> xe_pq_out;

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (any(id.xy >= xe_pq.size)) {
    return;
  }
  float2 uv = XePqUv(id.xy);
  float2 pixcoord;
  float4 offset[3];
  SMAABlendingWeightCalculationVS(uv, pixcoord, offset);
  xe_pq_out[id.xy] = SMAABlendingWeightCalculationPS(
      uv, pixcoord, offset, xe_pq_edges, xe_pq_area, xe_pq_search,
      float4(0.0, 0.0, 0.0, 0.0));
}
