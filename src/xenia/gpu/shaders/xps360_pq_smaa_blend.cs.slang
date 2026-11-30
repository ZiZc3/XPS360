// XE_NO_MSL
// XPS360 pq: SMAA 1x pass 3 - the frame blended with its neighbours by the
// weights, into the guest output (A2B10G10R10).
#include "xps360_pq_common.hlsli"

[[vk::binding(7, 0)]] [[vk::image_format("rgb10_a2")]] RWTexture2D<float4> xe_pq_out;

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (any(id.xy >= xe_pq.size)) {
    return;
  }
  float2 uv = XePqUv(id.xy);
  float4 offset;
  SMAANeighborhoodBlendingVS(uv, offset);
  float4 c = SMAANeighborhoodBlendingPS(uv, offset, xe_pq_color, xe_pq_blend);
  xe_pq_out[id.xy] = float4(c.rgb, 1.0);
}
