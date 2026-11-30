// XPS360 ubershader (plan K:\hydroid-work\tmp\ubershader_plan.md, section 5s+):
// the contract between the shared ALU/CF core (xps360_uber_core.hlsli, P2,
// owner: 5s agent), the front-ends (xps360_uber.vs.slang / xps360_uber.ps.slang)
// and the texture fetch implementation (xps360_uber_tfetch.hlsli, P3b helper).
//
// Include order in a front-end:
//   1. #include "xps360_uber_interface.hlsli"   (this file: types + constants)
//   2. define the data hooks listed under "HOOKS" below
//   3. #include "xps360_uber_tfetch.hlsli"       (defines XeUberTextureFetch)
//   4. #include "xps360_uber_core.hlsli"         (calls the hooks)
//
// Everything is Slang/HLSL (compiled to SPIR-V for the PS5; the same files
// also compile to C++ with slangc -target cpp for the PC parity harness, so
// no SPIR-V-only intrinsics outside the hooks).

#ifndef XPS360_UBER_INTERFACE_HLSLI_
#define XPS360_UBER_INTERFACE_HLSLI_

// [unroll] in Slang / HLSL; the C++ harness defines it empty.
#ifndef XE_UNROLL
#define XE_UNROLL [unroll]
#endif

// P0: no shader of GTA V / Halo 3 / GTA IV uses more than 32 temporaries.
// A front-end may define a smaller file (register-count variants: a small
// file stays out of scratch memory on RADV).
#ifndef XE_UBER_REG_COUNT
#define XE_UBER_REG_COUNT 32u
#endif
#define XE_UBER_MAX_INTERPOLATORS 16u

// Shader stage the core runs as (passed to hooks).
#define XE_UBER_STAGE_VERTEX 0u
#define XE_UBER_STAGE_PIXEL 1u

// Fetch opcodes (ucode::FetchOpcode, low 5 bits of fetch dword 0).
#define XE_UBER_FETCH_VERTEX 0u
#define XE_UBER_FETCH_TEXTURE 1u
#define XE_UBER_FETCH_GET_BORDER_COLOR_FRAC 16u
#define XE_UBER_FETCH_GET_COMP_TEX_LOD 17u
#define XE_UBER_FETCH_GET_GRADIENTS 18u
#define XE_UBER_FETCH_GET_WEIGHTS 19u
#define XE_UBER_FETCH_SET_TEX_LOD 24u
#define XE_UBER_FETCH_SET_GRADIENTS_H 25u
#define XE_UBER_FETCH_SET_GRADIENTS_V 26u

// Per-invocation texture state the core keeps: written by setTexLOD /
// setGradientH / setGradientV (the core handles those three opcodes itself),
// read by the texture fetch for use_reg_lod / use_reg_gradients.
struct XeUberTextureState {
  float lod;          // setTexLOD source component
  float4 gradient_h;  // setGradientH source (xyz used)
  float4 gradient_v;  // setGradientV source (xyz used)
};

// One texture-unit instruction handed to XeUberTextureFetch.
//   opcode        XE_UBER_FETCH_TEXTURE or one of the GET_* opcodes above.
//   fetch_const   texture fetch constant index 0..31 (dword 0 bits 20-24).
//   words         the raw instruction (host-endian ucode dwords 0..2,
//                 ucode::TextureFetchInstruction layout):
//                   w0: opcode:5 src_reg:6 src_reg_am:1 dst_reg:6 dst_reg_am:1
//                       fetch_valid_only:1 const_index:5 tx_coord_denorm:1
//                       src_swiz:6 (3 x 2 bits)
//                   w1: dst_swiz:12 mag:2 min:2 mip:2 aniso:3 arbitrary:3
//                       vol_mag:2 vol_min:2 use_comp_lod:1 use_reg_lod:1 unk:1
//                       is_predicated:1
//                   w2: use_reg_gradients:1 sample_location:1 lod_bias:7 (s)
//                       unused:5 dimension:2 offset_x:5 offset_y:5
//                       offset_z:5 (signed, half-texel units) pred_condition:1
//   coords        the source register ALREADY swizzled by src_swiz (the core
//                 applies src_reg_am / aL-relative addressing and src_swiz);
//                 .xyz = coordinates (as the shader computed them), .w = the
//                 4th source component (unused by most dimensions).
//   state         setTexLOD / setGradient* values of this invocation.
//   stage         XE_UBER_STAGE_VERTEX or XE_UBER_STAGE_PIXEL (vertex shaders
//                 have no implicit derivatives: use LOD 0 unless use_reg_lod /
//                 use_reg_gradients / use_comp_lod say otherwise).
// Returns the raw fetched value BEFORE dst_swiz: the core applies dst_swiz
// (3 bits per component: 0-3 = xyzw, 4 = 0.0, 5 = 1.0, 7 = keep) and the
// write to dst_reg (dst_reg_am / aL-relative). For the GET_* opcodes the
// return value is what the instruction produces (as the SPIR-V translator's
// ProcessTextureFetchInstruction does).
struct XeUberTextureInstruction {
  uint opcode;
  uint fetch_const;
  uint3 words;
  float4 coords;
  XeUberTextureState state;
  uint stage;
};

// ---------------------------------------------------------------------------
// HOOKS the front-end defines BEFORE including the core (all per draw):
//   uint   XeUberUcodeLoad(uint dword_index);        // host-endian ucode dword
//   float4 XeUberFloatConst(uint index);             // c[0..255] of this stage
//   bool   XeUberBoolConst(uint index);              // b[0..255]
//   uint   XeUberLoopConst(uint index);              // i[0..31], raw register
//                                                    // (count:8 start:8 step:8)
//   uint4  XeUberGatherVertex(uint fetch_const_index, uint index,
//                             uint stride_dwords, int offset_dwords);
//                                                    // VS only: 4 dwords
//                                                    // of the element, already
//                                                    // endian-swapped
//   void   XeUberExport(uint export_register, float4 value, uint write_mask);
//                                                    // ucode::ExportRegister
//                                                    // numbering (VS: 62 pos,
//                                                    // 0-15 interpolators, 63
//                                                    // point size/kill; PS:
//                                                    // 0-3 colors, 61 depth)
//   void   XeUberKill();                             // PS: demote this pixel
//                                                    // to a helper (NOT
//                                                    // discard: the core keeps
//                                                    // running and later
//                                                    // implicit-derivative
//                                                    // fetches need the quad)
//   uint   XeUberLaneMin(uint v);                    // VS / harness: v; PS:
//                                                    // WaveActiveMin(v) (5z:
//                                                    // divergent forward jumps)
//   bool   XeUberAnyLane(bool v);                    // VS / harness: v; PS:
//                                                    // WaveActiveAnyTrue(v).
//                                                    // Predicate-conditioned
//                                                    // control flow enters if
//                                                    // any invocation passes
//                                                    // (Xenos sequencer), so
//                                                    // tfetch stays in uniform
//                                                    // flow; texture ops run
//                                                    // even when predicated
//                                                    // off (only the write is
//                                                    // dropped).
// and the texture fetch (P3b, xps360_uber_tfetch.hlsli; its own front-end
// hooks - fetch constant / system constant / slot table words, sampling,
// ddx/ddy - come with xps360_uber_tfetch_vk.hlsli on the PS5):
//   float4 XeUberTextureFetch(XeUberTextureInstruction instr);
// ---------------------------------------------------------------------------

#endif  // XPS360_UBER_INTERFACE_HLSLI_
