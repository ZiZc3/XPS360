// XPS360 ubershader (plan UBERSHADER-PLAN.md, 5u): what the uber VS and PS
// share - the uber draw's own descriptor set 1 and the push constants. The
// uber draw does not use Edge's constant set: P4 (gpu/vulkan/
// xps360_uber_draw.inc) uploads one block per draw with FULL float constants
// for both stages and points every binding of its own set 1 into it.
//
//   set 0 binding 0  shared memory (Edge's set; vertex fetch + memexport,
//                    declared by the VS only)
//   set 1 binding 0  SpirvShaderTranslator::SystemConstants (176 dwords)
//   set 1 binding 1  vertex float constants c0-c255 (not packed)
//   set 1 binding 2  pixel float constants c256-c511 (not packed)
//   set 1 binding 3  bool + loop constants
//   set 1 binding 4  fetch constants
//   set 1 binding 5  5t's texture slot table (xps360_uber_tfetch_vk.hlsli)
//   set 1 binding 6  the ucode arena: every shader the uber path runs,
//                    host-endian dwords, uploaded once per shader
//   set 3            3g's bindless images + samplers (5t)

#ifndef XPS360_UBER_COMMON_HLSLI_
#define XPS360_UBER_COMMON_HLSLI_

[[vk::binding(0, 1)]] cbuffer XeUberSystem { uint4 xe_sys[44]; };
[[vk::binding(1, 1)]] cbuffer XeUberFloatVs { float4 xe_float_vs[256]; };
[[vk::binding(2, 1)]] cbuffer XeUberFloatPs { float4 xe_float_ps[256]; };
[[vk::binding(3, 1)]] cbuffer XeUberBoolLoop { uint4 xe_bool_loop[10]; };
[[vk::binding(4, 1)]] cbuffer XeUberFetch { uint4 xe_fetch[48]; };
[[vk::binding(6, 1)]] ByteAddressBuffer xe_uber_ucode;

// Push constants, both stages (P4 fills them, keep in sync with
// Xps360UberPush in gpu/vulkan/xps360_uber_draw.inc).
struct XeUberDraw {
  uint vs_ucode;           // VS ucode: first dword in the arena
  uint ps_ucode;           // PS ucode: first dword in the arena
  uint interpolator_mask;  // VS writes & PS reads (packed in this order)
  uint vs_flags;           // XE_UBER_VS_*
  uint ps_flags;           // XE_UBER_PS_*
  uint ps_flags2;          // centroid mask (0:15), premult factors, depth mode
  // XPS360 6s: rectangle / quad lists expanded in the VS (no geometry
  // shader): bits 0-1 = 0 none, 1 rectangles, 2 quads; bits 2-3 = guest
  // index source 0 auto (position), 1 16-bit, 2 32-bit from index_base.
  uint expand;
  uint index_base;         // guest index buffer byte address (physical)
};
[[vk::push_constant]] ConstantBuffer<XeUberDraw> xe_uber_draw;

// vs_flags.
#define XE_UBER_EXPAND_RECT 1u          // XPS360 6s expand kinds
#define XE_UBER_EXPAND_QUAD 2u
#define XE_UBER_VS_POINT_SIZE 1u        // write the point size output
#define XE_UBER_VS_KILL_AND 2u          // vertex kill = cull distance
#define XE_UBER_VS_CLIP_CULL 4u         // user planes cull, not clip
#define XE_UBER_VS_CLIP_COUNT_SHIFT 8u  // user clip plane count (0-6), 3 bits

// ps_flags.
#define XE_UBER_PS_RUN 1u                    // a guest PS to interpret
#define XE_UBER_PS_WRITES_COLOR_SHIFT 1u     // static color targets (4 bits)
#define XE_UBER_PS_PARAM_GEN 0x20u           // PsParamGen into a register
#define XE_UBER_PS_PARAM_GEN_REG_SHIFT 6u    // its register (4 bits)
#define XE_UBER_PS_PARAM_GEN_POINT 0x400u    // point primitive (not eligible)
#define XE_UBER_PS_WRITES_DEPTH 0x800u       // oDepth
#define XE_UBER_PS_EARLY_TESTS 0x1000u       // translator's early tests mode
#define XE_UBER_PS_NATIVE_2X 0x2000u         // native 2x MSAA (A2C mapping)
// ps_flags2.
#define XE_UBER_PS2_PREMULT_RGB_SHIFT 16u    // xenos::BlendFactor (5 bits)
#define XE_UBER_PS2_PREMULT_A_SHIFT 21u      // xenos::BlendFactor (5 bits)
#define XE_UBER_PS2_DEPTH_MODE_SHIFT 26u     // Modification::DepthStencilMode

// SpirvShaderTranslator::SystemConstants dword offsets (static_assert'ed in
// xps360_uber_draw.inc).
#define XE_UBER_SYS_FLAGS 0u
#define XE_UBER_SYS_VERTEX_INDEX_ENDIAN 3u
#define XE_UBER_SYS_VERTEX_BASE_INDEX 4u
#define XE_UBER_SYS_NDC_SCALE 8u
#define XE_UBER_SYS_NDC_OFFSET 12u
#define XE_UBER_SYS_POINT_VERTEX_DIAMETER_MIN 11u  // XPS360 6e
#define XE_UBER_SYS_POINT_VERTEX_DIAMETER_MAX 15u
#define XE_UBER_SYS_ALPHA_TEST_REFERENCE 45u
#define XE_UBER_SYS_ALPHA_TO_MASK 46u
#define XE_UBER_SYS_COLOR_EXP_BIAS 52u
#define XE_UBER_SYS_POLY_OFFSET_FRONT_SCALE 56u
#define XE_UBER_SYS_POLY_OFFSET_BACK_SCALE 57u
#define XE_UBER_SYS_POLY_OFFSET_FRONT_OFFSET 58u
#define XE_UBER_SYS_POLY_OFFSET_BACK_OFFSET 59u
#define XE_UBER_SYS_BLEND_CONSTANT 100u
#define XE_UBER_SYS_USER_CLIP_PLANES 104u
#define XE_UBER_SYS_PARAM_GEN_WINDOW_OFFSET 172u

// SpirvShaderTranslator kSysFlag_* bits.
#define XE_UBER_SYSF_XY_DIVIDED_BY_W (1u << 3)
#define XE_UBER_SYSF_Z_DIVIDED_BY_W (1u << 4)
#define XE_UBER_SYSF_W_NOT_RECIPROCAL (1u << 5)
#define XE_UBER_SYSF_PRIMITIVE_POLYGONAL (1u << 6)
#define XE_UBER_SYSF_PRIMITIVE_LINE (1u << 7)
#define XE_UBER_SYSF_MSAA_SAMPLES_SHIFT 8u
#define XE_UBER_SYSF_DEPTH_FLOAT24 (1u << 10)
#define XE_UBER_SYSF_ALPHA_PASS_SHIFT 11u
#define XE_UBER_SYSF_GAMMA_SHIFT 14u
#define XE_UBER_SYSF_7E3_SHIFT 25u

uint XeSysDword(uint i) { return xe_sys[i >> 2u][i & 3u]; }
float XeSysFloat(uint i) { return asfloat(XeSysDword(i)); }

// Core hooks shared by both stages.
bool XeUberBoolConst(uint a) {
  uint word = a >> 5u;
  return ((xe_bool_loop[word >> 2u][word & 3u] >> (a & 31u)) & 1u) != 0u;
}
uint XeUberLoopConst(uint index) {
  uint word = 8u + index;
  return xe_bool_loop[word >> 2u][word & 3u];
}
// 5t's tfetch hooks.
uint XeUberTfetchFetchWord(uint fetch_const, uint word) {
  uint d = fetch_const * 6u + word;
  return xe_fetch[d >> 2u][d & 3u];
}
uint XeUberTfetchSysDword(uint dword_index) { return XeSysDword(dword_index); }

// GLSL NClamp (NaN -> the low bound).
float XeNClamp(float v, float lo, float hi) {
  return (v >= lo) ? min(v, hi) : lo;
}

#endif  // XPS360_UBER_COMMON_HLSLI_
