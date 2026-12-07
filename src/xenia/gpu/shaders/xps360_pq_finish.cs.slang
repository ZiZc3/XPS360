// XE_NO_MSL
// XPS360 pq: the last pass on the game's frame, into the guest output:
//  - AMD FidelityFX CAS (Contrast Adaptive Sharpening, ffx_cas.h, MIT,
//    Copyright (c) 2019 Advanced Micro Devices, Inc.) at the frame's own size
//    (its no-scaling path), written again in our own code as XPSemu's
//    swapchain.c CAS: each pixel sharpened by its cross of 4, the weight per
//    channel from how far the 3x3 neighbourhood's soft min / max sit from 0
//    and 1 (less where the contrast is already high: no halos on edges);
//  - the brightness slider: out = in ^ (1 / ps5_gamma), on top of the game's
//    own gamma ramp (applied once, before this pass);
//  - XPS360 dbnd: debanding first (pad0 = on): 4 taps at a random angle and
//    distance (4-16 px, fixed per pixel); when every tap is within a band step
//    (2/255) of the pixel, the pixel becomes their average plus a tiny dither
//    (+-0.5/255) - colour fades lose their stripes; edges and texture detail
//    (bigger steps) are left alone.
#include "xps360_pq_common.hlsli"

[[vk::binding(7, 0)]] [[vk::image_format("rgb10_a2")]] RWTexture2D<float4> xe_pq_out;

float3 XePqTexel(int2 p) {
  int2 top = int2(xe_pq.size) - 1;
  return xe_pq_color.Load(int3(clamp(p, int2(0, 0), top), 0)).rgb;
}

// XPS360 dbnd.
float XePqHash(uint2 p) {
  uint h = p.x * 1973u + p.y * 9277u + 0x9E3779B9u;
  h = (h ^ (h >> 15u)) * 0x85EBCA6Bu;
  h = (h ^ (h >> 13u)) * 0xC2B2AE35u;
  h ^= h >> 16u;
  return float(h & 0xFFFFu) / 65535.0;
}
float3 XePqDeband(int2 p, float3 e) {
  const uint2 u = uint2(p);
  const float ang = XePqHash(u) * 6.2831853;
  const float rad = 4.0 + XePqHash(u + uint2(7919u, 104729u)) * 12.0;
  const int2 o = int2(round(float2(cos(ang), sin(ang)) * rad));
  const float3 s1 = XePqTexel(p + o), s2 = XePqTexel(p - o);
  const float3 s3 = XePqTexel(p + int2(-o.y, o.x)), s4 = XePqTexel(p + int2(o.y, -o.x));
  const float3 d = max(max(abs(s1 - e), abs(s2 - e)), max(abs(s3 - e), abs(s4 - e)));
  const float kStep = 2.0 / 255.0;
  if (any(d >= kStep.xxx)) {
    return e;  // an edge or real detail
  }
  const float n = XePqHash(u + uint2(31337u, 7u)) - 0.5;
  return saturate((s1 + s2 + s3 + s4) * 0.25 + n / 255.0);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (any(id.xy >= xe_pq.size)) {
    return;
  }
  int2 p = int2(id.xy);
  float3 e = XePqTexel(p);
  [branch] if (xe_pq.pad0 != 0u) {
    e = XePqDeband(p, e);  // XPS360 dbnd
  }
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
