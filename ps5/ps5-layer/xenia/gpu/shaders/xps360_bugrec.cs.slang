// XE_NO_MSL
// XPS360 6a bug recorder: one presented frame (the guest output image, after
// gamma / FXAA) downscaled into the rolling ring as BC1 blocks (4 bits per
// pixel), plus per-workgroup colour statistics for the anomaly check.
// One thread = one 4x4 BC1 block of the downscaled frame; each downscaled
// pixel is the average of 4 point samples of the source (a 2x2 box at 2:1).
//
// Slot layout (dwords from slot_dword): blocks_x * blocks_y * 2 dwords of BC1
// (endpoints, then indices), row-major; stats at stats_dword: 8 dwords per
// workgroup (magenta, green, luma sum 0..255, near-white, near-black, pixels).

struct XeBugPush {
  uint2 src_size;
  uint2 dst_size;   // multiples of 4
  uint slot_dword;
  uint stats_dword;
  uint groups_x;
  uint pad0;
};
[[vk::push_constant]] ConstantBuffer<XeBugPush> xe_bug;
[[vk::binding(0, 0)]] Texture2D<float4> xe_bug_src;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> xe_bug_ring;

groupshared uint xe_bug_stats[6];

float3 XeBugLoad(float2 pos) {
  int2 p = int2(min(uint2(pos), xe_bug.src_size - 1u));
  return xe_bug_src.Load(int3(p, 0)).rgb;
}

uint XeBugPack565(float3 c) {
  c = saturate(c);
  uint r = uint(c.r * 31.0 + 0.5);
  uint g = uint(c.g * 63.0 + 0.5);
  uint b = uint(c.b * 31.0 + 0.5);
  return (r << 11u) | (g << 5u) | b;
}

float3 XeBugUnpack565(uint v) {
  return float3(float((v >> 11u) & 31u) / 31.0, float((v >> 5u) & 63u) / 63.0,
                float(v & 31u) / 31.0);
}

[numthreads(8, 8, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID,
          uint local_index : SV_GroupIndex) {
  if (local_index < 6u) {
    xe_bug_stats[local_index] = 0u;
  }
  GroupMemoryBarrierWithGroupSync();

  uint2 blocks = xe_bug.dst_size >> 2u;
  uint2 block = group.xy * 8u + local.xy;
  uint magenta = 0u, green = 0u, luma = 0u, white = 0u, black = 0u, count = 0u;
  if (block.x < blocks.x && block.y < blocks.y) {
    float2 scale = float2(xe_bug.src_size) / float2(xe_bug.dst_size);
    float3 px[16];
    float3 lo = float3(1.0, 1.0, 1.0);
    float3 hi = float3(0.0, 0.0, 0.0);
    [unroll]
    for (uint i = 0u; i < 16u; ++i) {
      float2 d = float2(block * 4u + uint2(i & 3u, i >> 2u));
      float2 s0 = (d + 0.25) * scale;
      float2 s1 = (d + 0.75) * scale;
      float3 c = (XeBugLoad(s0) + XeBugLoad(float2(s1.x, s0.y)) +
                  XeBugLoad(float2(s0.x, s1.y)) + XeBugLoad(s1)) * 0.25;
      c = saturate(c);
      px[i] = c;
      lo = min(lo, c);
      hi = max(hi, c);
      float cmin = min(c.r, min(c.g, c.b));
      float cmax = max(c.r, max(c.g, c.b));
      if (min(c.r, c.b) - c.g > 0.35) {
        ++magenta;
      }
      if (c.g > 0.45 && c.g - max(c.r, c.b) > 0.35) {
        ++green;
      }
      luma += uint(dot(c, float3(0.299, 0.587, 0.114)) * 255.0 + 0.5);
      if (cmin > 0.92) {
        ++white;
      }
      if (cmax < 0.03) {
        ++black;
      }
    }
    count = 16u;

    // Range fit along the bounding box diagonal that follows the colours'
    // covariance (red/green flipped against blue when anti-correlated).
    float3 center = (lo + hi) * 0.5;
    float cov_rb = 0.0, cov_gb = 0.0;
    [unroll]
    for (uint i = 0u; i < 16u; ++i) {
      float3 t = px[i] - center;
      cov_rb += t.r * t.b;
      cov_gb += t.g * t.b;
    }
    if (cov_rb < 0.0) {
      float t = hi.r;
      hi.r = lo.r;
      lo.r = t;
    }
    if (cov_gb < 0.0) {
      float t = hi.g;
      hi.g = lo.g;
      lo.g = t;
    }
    float3 inset = (hi - lo) * (1.0 / 16.0);
    hi -= inset;
    lo += inset;
    uint c0 = XeBugPack565(hi);
    uint c1 = XeBugPack565(lo);
    if (c0 < c1) {
      uint t = c0;
      c0 = c1;
      c1 = t;
    }
    uint indices = 0u;
    if (c0 != c1) {
      float3 e0 = XeBugUnpack565(c0);
      float3 e1 = XeBugUnpack565(c1);
      float3 dir = e0 - e1;
      float inv = 1.0 / max(dot(dir, dir), 1e-8);
      [unroll]
      for (uint i = 0u; i < 16u; ++i) {
        float t = saturate(dot(px[i] - e1, dir) * inv);
        uint q = uint(t * 3.0 + 0.5);  // 0 = c1 .. 3 = c0
        // BC1 codes: 0 = c0, 1 = c1, 2 = 2/3 c0 + 1/3 c1, 3 = 1/3 c0 + 2/3 c1.
        uint code = q == 3u ? 0u : (q == 0u ? 1u : (q == 2u ? 2u : 3u));
        indices |= code << (2u * i);
      }
    }
    uint out_dword = xe_bug.slot_dword + (block.y * blocks.x + block.x) * 2u;
    xe_bug_ring[out_dword] = c0 | (c1 << 16u);
    xe_bug_ring[out_dword + 1u] = indices;
  }

  InterlockedAdd(xe_bug_stats[0], magenta);
  InterlockedAdd(xe_bug_stats[1], green);
  InterlockedAdd(xe_bug_stats[2], luma);
  InterlockedAdd(xe_bug_stats[3], white);
  InterlockedAdd(xe_bug_stats[4], black);
  InterlockedAdd(xe_bug_stats[5], count);
  GroupMemoryBarrierWithGroupSync();
  if (local_index < 6u) {
    xe_bug_ring[xe_bug.stats_dword +
                (group.y * xe_bug.groups_x + group.x) * 8u + local_index] =
        xe_bug_stats[local_index];
  }
}
