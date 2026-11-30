// XE_NO_MSL
// XPS360 5t self-test pixel shader (ps5_uber_tfetch_selftest): runs one
// texture-unit instruction through xps360_uber_tfetch.hlsli the way the
// ubershader core will, for comparison with the same instruction translated by
// SpirvShaderTranslator (gpu/vulkan/xps360_uber_tfetch_selftest.inc).
// Inputs mirror the synthetic guest pixel shader the self-test translates:
//   r0 = interpolator 0 (coordinates), r1.x -> setTexLOD,
//   r2 -> setGradientH, r3 -> setGradientV, then the instruction into r4,
//   oC0 = r4.

#include "xps360_uber_interface.hlsli"

#define XE_UBER_TFETCH_PIXEL 1

[[vk::binding(0, 1)]] cbuffer XeUberTestSystem { uint4 xe_test_sys[64]; };
[[vk::binding(4, 1)]] cbuffer XeUberTestFetch { uint4 xe_test_fetch[48]; };

uint XeUberTfetchFetchWord(uint fetch_const, uint word) {
  uint dword = fetch_const * 6u + word;
  return xe_test_fetch[dword >> 2u][dword & 3u];
}
uint XeUberTfetchSysDword(uint dword_index) {
  return xe_test_sys[dword_index >> 2u][dword_index & 3u];
}

#include "xps360_uber_tfetch_vk.hlsli"
#include "xps360_uber_tfetch.hlsli"

struct XeUberTestPush {
  uint4 words_and_fetch_const;  // w0 w1 w2 fetch constant
};
[[vk::push_constant]] ConstantBuffer<XeUberTestPush> xe_test_push;

struct PSIn {
  float4 r0 : TEXCOORD0;
  float4 r1 : TEXCOORD1;
  float4 r2 : TEXCOORD2;
  float4 r3 : TEXCOORD3;
};

float XeUberTestComponent(float4 v, uint c) {
  return c == 0u ? v.x : (c == 1u ? v.y : (c == 2u ? v.z : v.w));
}

float4 main(PSIn input) : SV_Target0 {
  XeUberTextureInstruction instr;
  instr.words = xe_test_push.words_and_fetch_const.xyz;
  instr.opcode = instr.words.x & 31u;
  instr.fetch_const = xe_test_push.words_and_fetch_const.w;
  // Source swizzle: 2 bits per component, absolute (as the core does).
  uint src_swizzle = instr.words.x >> 26u;
  instr.coords = float4(XeUberTestComponent(input.r0, src_swizzle & 3u),
                        XeUberTestComponent(input.r0, (src_swizzle >> 2u) & 3u),
                        XeUberTestComponent(input.r0, (src_swizzle >> 4u) & 3u),
                        0.0);
  instr.state.lod = input.r1.x;
  instr.state.gradient_h = input.r2;
  instr.state.gradient_v = input.r3;
  instr.stage = XE_UBER_STAGE_PIXEL;
  float4 fetched = XeUberTextureFetch(instr);
  // dst_swiz (the core's job): 0-3 xyzw, 4 = 0, 5 = 1, 7 = keep (r4 = 0).
  float4 r4 = float4(0.0, 0.0, 0.0, 0.0);
  [unroll] for (uint c = 0u; c < 4u; ++c) {
    uint s = (instr.words.y >> (3u * c)) & 7u;
    if (s < 4u) r4[c] = XeUberTestComponent(fetched, s);
    else if (s == 4u) r4[c] = 0.0;
    else if (s == 5u) r4[c] = 1.0;
  }
  return r4;
}
