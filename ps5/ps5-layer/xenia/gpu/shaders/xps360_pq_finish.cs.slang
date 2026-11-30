// XE_NO_MSL
// XPS360 pq: the last pass on the game's frame, into the guest output:
//  - AMD FidelityFX CAS (Contrast Adaptive Sharpening, ffx_cas.h, MIT,
//    Copyright (c) 2019 Advanced Micro Devices, Inc.) at the frame's own size
//    (its no-scaling path), written again in our own code as XPSemu's
//    swapchain.c CAS: each pixel sharpened by its cross of 4, the weight per
//    channel from how far the 3x3 neighbourhood's soft min / max sit from 0
//    and 1 (less where the contrast is already high: no halos on edges);
//  - the brightness slider: out = in ^ (1 / ps5_gamma), on top of the game's
//    own gamma ramp (applied once, before this pass).
#include "xps360_pq_common.hlsli"

[[vk::binding(7, 0)]] [[vk::image_format("rgb10_a2")]] RWTexture2D<float4> xe_pq_out;

float3 XePqTexel(int2 p) {
  int2 top = int2(xe_pq.size) - 1;
  return xe_pq_color.Load(int3(clamp(p, int2(0, 0), top), 0)).rgb;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (any(id.xy >= xe_pq.size)) {
    return;
  }
  int2 p = int2(id.xy);
  float3 e = XePqTexel(p);
  float3 c = e;
  [branch] if (xe_pq.cas_on != 0u) {
    //  a b c
    //  d e f
    //  g h i
    float3 a = XePqTexel(p + int2(-1, -1));
    float3 b = XePqTexel(p + int2(0, -1));
    float3 cc = XePqTexel(p + int2(1, -1));
    float3 d = XePqTexel(p + int2(-1, 0));
    float3 f = XePqTexel(p + int2(1, 0));
    float3 g = XePqTexel(p + int2(-1, 1));
    float3 h = XePqTexel(p + int2(0, 1));
    float3 i = XePqTexel(p + int2(1, 1));
    // Soft min / max: the cross plus the whole 3x3 (range 0..2).
    float3 mn = min(min(min(d, e), min(f, b)), h);
    float3 mn2 = min(mn, min(min(a, cc), min(g, i)));
    mn += mn2;
    float3 mx = max(max(max(d, e), max(f, b)), h);
    float3 mx2 = max(mx, max(max(a, cc), max(g, i)));
    mx += mx2;
    float3 amp = saturate(min(mn, 2.0 - mx) / max(mx, 1.0 / 65536.0));
    amp = sqrt(amp);
    float3 w = amp * xe_pq.cas_peak;
    float3 rcp_w = 1.0 / (1.0 + 4.0 * w);
    c = saturate((b * w + d * w + f * w + h * w + e) * rcp_w);
  }
  [branch] if (xe_pq.gamma_on != 0u) {
    c = pow(max(c, 0.0), xe_pq.inv_gamma);
  }
  xe_pq_out[id.xy] = float4(c, 1.0);
}
