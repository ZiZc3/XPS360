/**
 * XPS360 dt-a: the direct translator's code writers (probe scope).
 *  - Enc: RDNA2 / gfx10.3 instruction encoder (encodings checked with LLVM's
 *    gfx1030 disassembler in the dt study, K:/hydroid-work/tmp/dt);
 *  - EmitConstColorPs / EmitPassThroughVs: the sanity shaders' direct code,
 *    written for the ABI their own template shows (user SGPR places from the
 *    blob, the PS epilog convention of ACO's create_fs_jump_to_epilog);
 *  - DirectPixelTranslator: Xenos pixel shaders, ALU only, straight to
 *    machine code from Edge's parsed instructions (ShaderTranslator), with
 *    Edge's semantics op by op (spirv_shader_translator_alu.cc).
 * Probe scope: everything this does not cover is refused with a reason, never
 * guessed. Shared by the console probe and the PC check.
 */
#ifndef XENIA_GPU_XPS360_DT_PS_H_
#define XENIA_GPU_XPS360_DT_PS_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "xenia/gpu/shader_translator.h"
#include "xenia/gpu/spirv_shader_translator.h"
#include "xenia/gpu/xps360_dt_core.h"

namespace xps360_dt {

// ============================================================ encoder
enum : uint32_t {
  kVccLo = 106,
  kM0 = 124,
  kSNull = 125,
  kExecLo = 126,
  kIc0 = 128,  // inline integer 0
  kF05 = 240, kFm05 = 241, kF1 = 242, kFm1 = 243, kF2 = 244, kFm2 = 245,
  kF4 = 246, kFm4 = 247,
  kLit = 255,
};

struct Src {
  uint32_t code = kIc0;
  bool neg = false, abs = false;
  bool lit = false;
  uint32_t litv = 0;
};
inline Src SV(uint32_t vgpr) { Src s; s.code = 256 + vgpr; return s; }
inline Src SS(uint32_t sgpr) { Src s; s.code = sgpr; return s; }
inline Src SBits(uint32_t bits) {
  Src s;
  if (bits <= 64) { s.code = 128 + bits; return s; }
  if (int32_t(bits) < 0 && int32_t(bits) >= -16) {
    s.code = uint32_t(192 - int32_t(bits));
    return s;
  }
  switch (bits) {
    case 0x3F000000u: s.code = kF05; return s;
    case 0xBF000000u: s.code = kFm05; return s;
    case 0x3F800000u: s.code = kF1; return s;
    case 0xBF800000u: s.code = kFm1; return s;
    case 0x40000000u: s.code = kF2; return s;
    case 0xC0000000u: s.code = kFm2; return s;
    case 0x40800000u: s.code = kF4; return s;
    case 0xC0800000u: s.code = kFm4; return s;
  }
  s.code = kLit;
  s.lit = true;
  s.litv = bits;
  return s;
}
inline Src SF(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  // +0.0 is the inline integer 0 (same bits); other floats by their bits.
  return SBits(b);
}
inline bool IsV(const Src& s) { return s.code >= 256; }
inline bool IsScalarOperand(const Src& s) { return s.code < 128 || s.lit; }

namespace op {
// VOP2
constexpr uint32_t kCndmask = 1, kAddF32 = 3, kSubF32 = 4, kMulLegacy = 7,
                   kMulF32 = 8, kMinF32 = 0xF, kMaxF32 = 0x10, kAndB32 = 0x1B,
                   kOrB32 = 0x1C, kXorB32 = 0x1D;
// VOP1
constexpr uint32_t kMov = 1, kFract = 0x20, kTrunc = 0x21, kFloor = 0x24,
                   kExp = 0x25, kLog = 0x27, kRcp = 0x2A, kRsq = 0x2E,
                   kSqrt = 0x33, kSin = 0x35, kCos = 0x36;
// VOPC f32
constexpr uint32_t kCmpLt = 1, kCmpEq = 2, kCmpLe = 3, kCmpGt = 4,
                   kCmpGe = 6, kCmpNeq = 0xD;
// SOP1 / SOP2 / SOPC / SOPP
constexpr uint32_t kSMovB32 = 3, kSMovB64 = 4, kSSetpcB64 = 0x20;
constexpr uint32_t kSEndpgm = 1, kSWaitcnt = 0xC, kSNop = 0, kSSendmsg = 0x10;
// SMEM
constexpr uint32_t kSLoadX4 = 2, kSBufLoadX4 = 0xA;
}  // namespace op

class Enc {
 public:
  std::vector<uint32_t> w;
  uint32_t instructions = 0;
  uint32_t max_vgpr = 0, max_sgpr = 0;

  void UseV(uint32_t v, uint32_t n = 1) { max_vgpr = std::max(max_vgpr, v + n); }
  void UseS(uint32_t s, uint32_t n = 1) {
    if (s < 106) max_sgpr = std::max(max_sgpr, s + n);
  }
  void UseSrc(const Src& s) {
    if (IsV(s)) UseV(s.code - 256);
    else if (s.code < 106) UseS(s.code);
  }
  void Lit(const Src* s, int n) {
    for (int i = 0; i < n; ++i) {
      if (s[i].lit) {
        w.push_back(s[i].litv);
        return;
      }
    }
  }
  // VOP3 (also the long form of VOP1 / VOP2 / VOPC).
  void Vop3(uint32_t opc, uint32_t vdst, Src a, Src b, Src c, int nsrc,
            bool clamp = false, bool sdst_is_sgpr = false) {
    const uint32_t absm = (a.abs ? 1 : 0) | (b.abs ? 2 : 0) | (c.abs ? 4 : 0);
    const uint32_t negm = (a.neg ? 1 : 0) | (b.neg ? 2 : 0) | (c.neg ? 4 : 0);
    w.push_back((0x35u << 26) | (opc << 16) | (clamp ? 1u << 15 : 0) |
                (absm << 8) | (vdst & 0xFF));
    w.push_back((negm << 29) | ((nsrc > 2 ? c.code : 0) << 18) |
                ((nsrc > 1 ? b.code : 0) << 9) | a.code);
    Src s[3] = {a, b, c};
    Lit(s, nsrc);
    for (int i = 0; i < nsrc; ++i) UseSrc(s[i]);
    if (sdst_is_sgpr) UseS(vdst, 2); else UseV(vdst);
    ++instructions;
  }
  // VOP2 when encodable, else VOP3.
  void Vop2(uint32_t opc, uint32_t vdst, Src a, Src b, bool clamp = false) {
    if (!clamp && !a.neg && !a.abs && !b.neg && !b.abs && IsV(b)) {
      w.push_back((opc << 25) | (vdst << 17) | ((b.code - 256) << 9) | a.code);
      Lit(&a, 1);
      UseSrc(a);
      UseSrc(b);
      UseV(vdst);
      ++instructions;
      return;
    }
    Vop3(0x100 + opc, vdst, a, b, Src(), 2, clamp);
  }
  void Vop1(uint32_t opc, uint32_t vdst, Src a) {
    if (a.neg || a.abs) {
      Vop3(0x180 + opc, vdst, a, Src(), Src(), 1);
      return;
    }
    w.push_back((0x3Fu << 25) | (vdst << 17) | (opc << 9) | a.code);
    Lit(&a, 1);
    UseSrc(a);
    UseV(vdst);
    ++instructions;
  }
  // Compare into VCC (VOPC when encodable, else VOP3 with sdst VCC).
  void Cmp(uint32_t opc, Src a, Src b) {
    if (!a.neg && !a.abs && !b.neg && !b.abs && IsV(b)) {
      w.push_back((0x3Eu << 25) | (opc << 17) | ((b.code - 256) << 9) | a.code);
      Lit(&a, 1);
      UseSrc(a);
      UseSrc(b);
      ++instructions;
      return;
    }
    Vop3(opc, kVccLo, a, b, Src(), 2, false, true);
  }
  // d = vcc ? t : f
  void Sel(uint32_t vdst, Src f, Src t) {
    if (!f.neg && !f.abs && !t.neg && !t.abs && IsV(t)) {
      w.push_back((op::kCndmask << 25) | (vdst << 17) | ((t.code - 256) << 9) |
                  f.code);
      Lit(&f, 1);
      UseSrc(f);
      UseSrc(t);
      UseV(vdst);
      ++instructions;
      return;
    }
    Vop3(0x100 + op::kCndmask, vdst, f, t, SS(kVccLo), 3);
  }
  void Sop1(uint32_t opc, uint32_t sdst, Src a) {
    w.push_back((0x17Du << 23) | (sdst << 16) | (opc << 8) | a.code);
    Lit(&a, 1);
    UseS(sdst, opc == op::kSMovB64 ? 2 : 1);
    UseSrc(a);
    ++instructions;
  }
  void Sopp(uint32_t opc, uint32_t imm) {
    w.push_back((0x17Fu << 23) | (opc << 16) | (imm & 0xFFFF));
    ++instructions;
  }
  void Smem(uint32_t opc, uint32_t sdata, uint32_t sbase, uint32_t offset,
            uint32_t dwords) {
    w.push_back((0x3Du << 26) | (opc << 18) | (sdata << 6) | (sbase >> 1));
    w.push_back((kSNull << 25) | (offset & 0x1FFFFF));
    UseS(sdata, dwords);
    UseS(sbase, 2);
    ++instructions;
  }
  void Interp(uint32_t opc, uint32_t vdst, uint32_t vsrc, uint32_t attr,
              uint32_t chan) {
    w.push_back((0x32u << 26) | (vdst << 18) | (opc << 16) | (attr << 10) |
                (chan << 8) | vsrc);
    UseV(vdst);
    UseV(vsrc);
    ++instructions;
  }
  void Exp(uint32_t tgt, uint32_t en, const uint32_t v[4], bool done, bool vm) {
    w.push_back((0x3Eu << 26) | (vm ? 1u << 12 : 0) | (done ? 1u << 11 : 0) |
                (tgt << 4) | en);
    w.push_back((v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0]);
    for (int i = 0; i < 4; ++i) if (en >> i & 1) UseV(v[i]);
    ++instructions;
  }
  void WaitLgkm0() {
    // gfx10: vmcnt [3:0]+[15:14] = 63 (no wait), expcnt [6:4] = 7, lgkm 0.
    Sopp(op::kSWaitcnt, 0xF | (3u << 14) | (7u << 4) | (0u << 8));
  }
  void WaitAll0() { Sopp(op::kSWaitcnt, 0); }
};

// The hi half of every 32-bit driver address: from the template's own code
// (the s_mov_b32 s[odd], hi before its s_setpc_b64 / pointer use), else the
// pinned driver's RADV_PS5_ADDRESS32_HI (2; radv_ps5_platform.h).
inline uint32_t Address32Hi(const Template& t, bool* found) {
  *found = false;
  for (size_t i = 0; i < t.code.size(); ++i) {
    const uint32_t x = t.code[i];
    if ((x >> 23) == 0x17D && ((x >> 8) & 0xFF) == op::kSSetpcB64) {
      const uint32_t pair = x & 0xFF;
      for (size_t j = i; j-- > 0 && j + 64 > i;) {
        const uint32_t y = t.code[j];
        if ((y >> 28) == 0xB && ((y >> 23) & 0x1F) == 0 &&
            ((y >> 16) & 0x7F) == pair + 1) {
          // s_movk_i32 (SOPK 0): sign-extended 16-bit immediate.
          *found = true;
          return uint32_t(int32_t(int16_t(y & 0xFFFF)));
        }
        if ((y >> 23) == 0x17D && ((y >> 8) & 0xFF) == op::kSMovB32 &&
            ((y >> 16) & 0x7F) == pair + 1) {
          const uint32_t src = y & 0xFF;
          if (src >= 128 && src <= 192) {
            *found = true;
            return src - 128;
          }
          if (src == kLit && j + 1 < t.code.size()) {
            *found = true;
            return t.code[j + 1];
          }
        }
      }
    }
  }
  return 2;
}

// VGPR places of the PS inputs (ac_compact_ps_vgpr_args order) for
// SPI_PS_INPUT_ENA |ena|: persp_sample 2, persp_center 2, persp_centroid 2,
// pull_model 3, linear_sample 2, linear_center 2, linear_centroid 2,
// line_stipple 1, pos x/y/z/w 1 each, front_face, ancillary,
// sample_coverage, pos_fixed_pt.
inline uint32_t PsInputVgpr(uint32_t ena, uint32_t bit) {
  static const uint8_t kSize[16] = {2, 2, 2, 3, 2, 2, 2, 1,
                                    1, 1, 1, 1, 1, 1, 1, 1};
  uint32_t v = 0;
  for (uint32_t i = 0; i < bit; ++i)
    if (ena >> i & 1) v += kSize[i];
  return v;
}
inline uint32_t PsInputVgprCount(uint32_t ena) { return PsInputVgpr(ena, 16); }

// The end of every direct PS: colour k in staging[k*4..] (only |written|
// targets) moved to v[4k..4k+3] (ACO's create_fs_jump_to_epilog: no depth /
// stencil / sample mask exports here), then s_setpc_b64 to the epilog.
inline bool EmitPsEpilogJump(const Template& t, Enc& e, uint32_t written,
                             const uint32_t* staging, uint32_t hi,
                             uint32_t sgpr_tmp_pair, std::string& err) {
  const UserSgpr& epc = t.ud[R::kUdEpilogPc];
  if (!t.has_epilog || epc.idx < 0) {
    err = "template has no PS epilog";
    return false;
  }
  if (t.Bit(R::kInfoPsWritesZByte, R::kInfoPsWritesZBit) ||
      t.Bit(R::kInfoPsWritesStencilByte, R::kInfoPsWritesStencilBit)) {
    err = "template exports depth / stencil";
    return false;
  }
  // Edge's alpha to coverage exports a sample mask first (v0): the probe's
  // system constants switch A2C off, where Edge's mask is all ones.
  const bool mask = t.Bit(R::kInfoPsWritesSampleMaskByte,
                          R::kInfoPsWritesSampleMaskBit);
  const uint32_t base = mask ? 1 : 0;
  for (uint32_t rt = 0; rt < 4; ++rt) {
    if (!(written >> rt & 1)) continue;
    for (uint32_t c = 0; c < 4; ++c) {
      if (staging[rt * 4 + c] != base + rt * 4 + c)
        e.Vop1(op::kMov, base + rt * 4 + c, SV(staging[rt * 4 + c]));
    }
  }
  if (mask) e.Vop1(op::kMov, 0, SBits(0xFFFFFFFFu));
  e.Sop1(op::kSMovB32, sgpr_tmp_pair, SS(uint32_t(epc.idx)));
  e.Sop1(op::kSMovB32, sgpr_tmp_pair + 1, SBits(hi));
  e.Sop1(op::kSSetpcB64, 0, SS(sgpr_tmp_pair));
  return true;
}

// Sanity PS: one colour target, a constant.
inline bool EmitConstColorPs(const Template& t, const float color[4],
                             std::vector<uint32_t>& code, uint32_t& num_vgprs,
                             uint32_t& num_sgprs, std::string& err) {
  if (!t.ok || t.stage != R::kStageFragment) { err = "bad template"; return false; }
  Enc e;
  const uint32_t vb = std::max<uint32_t>(16, PsInputVgprCount(t.ps_input_ena));
  uint32_t staging[16];
  for (uint32_t c = 0; c < 4; ++c) {
    staging[c] = vb + c;
    e.Vop1(op::kMov, vb + c, SF(color[c]));
  }
  bool found;
  const uint32_t hi = Address32Hi(t, &found);
  if (!EmitPsEpilogJump(t, e, 1, staging, hi, 100, err)) return false;
  code = e.w;
  num_vgprs = std::max(e.max_vgpr, PsInputVgprCount(t.cfg_ps_input_ena));
  num_sgprs = std::max<uint32_t>(e.max_sgpr, 102);
  return true;
}

// Sanity VS: the probe VS (ProbeVertexSpirv) written directly, for the NGG
// form its template has on the PS5 driver: not pass-through, because an
// unlinked vertex shader exports the primitive ID in case (no per-primitive
// NGG parameters on the PS5): gs_alloc_req by wave 0, primitive export,
// provoking vertex's primitive ID through LDS, barrier, position + params +
// primitive ID param. Sequence and registers as ACO writes it for the same
// template (host check out/dth.err); the pipeline-statistics query (GDS add
// behind an ngg_state bit) is left out - the probe draws outside queries.
inline bool EmitPassThroughVs(const Template& t, std::vector<uint32_t>& code,
                              uint32_t& num_vgprs, uint32_t& num_sgprs,
                              std::string& err) {
  if (!t.ok || t.stage != R::kStageVertex) { err = "bad template"; return false; }
  if (t.wave_size != 64) { err = "not wave64"; return false; }
  if (!t.is_ngg || t.ngg_passthrough || t.ngg_culling || t.has_prolog ||
      t.merged_separately) {
    err = "template not the NGG form this writer knows (pass-through / culling / prolog)";
    return false;
  }
  if (!t.export_prim_id) { err = "template without the implicit primitive ID"; return false; }
  const UserSgpr& state = t.ud[R::kUdNggState];
  const UserSgpr& base = t.ud[R::kUdVsBaseVertex];
  if (state.idx < 0 || base.idx < 0) { err = "template without ngg_state / base vertex"; return false; }
  // NGG: user SGPRs start at s8 (6 system SGPRs + 2 null after the ring
  // offsets); s2 gs_tg_info, s3 merged_wave_info.
  const uint32_t s_state = 8 + uint32_t(state.idx), s_base = 8 + uint32_t(base.idx);
  uint8_t param[kProbeInterpolators];
  for (uint32_t i = 0; i < kProbeInterpolators; ++i) {
    param[i] = t.param_offset[R::kVaryingSlotVar0 + i];
    if (param[i] >= 32) { err = "interpolator without a param slot"; return false; }
  }
  const uint8_t prim_param = t.param_offset[21];  // VARYING_SLOT_PRIMITIVE_ID
  if (prim_param >= 32) { err = "no primitive ID param"; return false; }
  Enc e;
  auto sop2 = [&](uint32_t opc, uint32_t d, Src a, Src b) {
    e.w.push_back((2u << 30) | (opc << 23) | (d << 16) | (b.code << 8) | a.code);
    Src s[2] = {a, b};
    e.Lit(s, 2);
    e.UseS(d, opc == 0x29 ? 2 : 1);
    ++e.instructions;
  };
  auto sopc = [&](uint32_t opc, Src a, Src b) {
    e.w.push_back((0x17Eu << 23) | (opc << 16) | (b.code << 8) | a.code);
    Src s[2] = {a, b};
    e.Lit(s, 2);
    ++e.instructions;
  };
  auto ds = [&](uint32_t opc, uint32_t vdst, uint32_t addr, uint32_t data) {
    e.w.push_back((0x36u << 26) | (opc << 18));
    e.w.push_back((vdst << 24) | (data << 8) | addr);
    e.UseV(vdst);
    e.UseV(addr);
    e.UseV(data);
    ++e.instructions;
  };
  constexpr uint32_t kSBfeU32 = 0x27, kSBfeU64 = 0x29, kSLshl = 0x1E,
                     kSOr = 0x10, kSCselect64 = 0xB;
  constexpr uint32_t kSCmpEqU32 = 6, kSCmpLtI32 = 4;
  const uint32_t wait_exp0 = 0xF | (3u << 14) | (0u << 4) | (0x3Fu << 8);
  e.Sopp(0xF, 3);  // s_setprio 3
  // gs_alloc_req from wave 0 of the subgroup: m0 = verts | prims << 12.
  sop2(kSBfeU32, 100, SS(3), SBits(24 | (4u << 16)));
  sopc(kSCmpEqU32, SS(100), SBits(0));
  const size_t skip_alloc = e.w.size();
  e.Sopp(4, 0);  // s_cbranch_scc0
  sop2(kSBfeU32, 101, SS(2), SBits(22 | (9u << 16)));
  sop2(kSLshl, 101, SS(101), SBits(12));
  sop2(kSBfeU32, 102, SS(2), SBits(12 | (9u << 16)));
  e.Sopp(op::kSWaitcnt, wait_exp0);
  sop2(kSOr, kM0, SS(101), SS(102));
  e.Sopp(op::kSSendmsg, 9);  // gs_alloc_req
  e.w[skip_alloc] |= uint32_t(e.w.size() - skip_alloc - 1);
  // Primitive export: lanes below the primitive count (merged_wave_info
  // bits 8..14).
  sop2(kSLshl, 101, SS(3), SBits(8));
  e.Sopp(op::kSWaitcnt, wait_exp0);
  sop2(kSBfeU64, kExecLo, SBits(0xFFFFFFFFu), SS(101));
  const size_t skip_prim = e.w.size();
  e.Sopp(8, 0);  // s_cbranch_execz
  e.Vop2(0x1B, 10, SBits(0xFFFF), SV(0));                 // idx0
  e.Vop2(0x16, 11, SBits(16), SV(0));                      // idx1
  e.Vop2(0x1B, 13, SBits(0xFFFF), SV(1));                 // idx2
  e.Vop3(0x36F, 12, SV(11), SBits(10), SV(10), 3);         // v_lshl_or_b32
  e.Vop3(0x36F, 12, SV(13), SBits(20), SV(12), 3);
  {
    const uint32_t v[4] = {12, 0, 0, 0};
    e.Exp(20, 1, v, true, false);  // prim, done
  }
  // The provoking vertex (ngg_state bits 3..5) keeps the primitive ID in LDS.
  sop2(kSBfeU32, 102, SS(s_state), SBits(3 | (3u << 16)));
  sopc(kSCmpLtI32, SS(102), SBits(2));
  sop2(kSCselect64, kVccLo, SBits(0xFFFFFFFFu), SBits(0));
  e.Sel(14, SV(13), SV(11));
  sopc(kSCmpLtI32, SS(102), SBits(1));
  sop2(kSCselect64, kVccLo, SBits(0xFFFFFFFFu), SBits(0));
  e.Sel(14, SV(14), SV(10));
  e.Vop2(0x1A, 14, SBits(2), SV(14));  // v_lshlrev_b32
  ds(0x0D, 0, 14, 2);                  // ds_write_b32 v14, v2 (gs_prim_id)
  e.w[skip_prim] |= uint32_t(e.w.size() - skip_prim - 1);
  e.Sopp(0x23, 0xFFE3);  // s_waitcnt_depctr vm_vsrc(0)
  e.Sopp(0xA, 0);        // s_barrier
  // Vertex part: lanes below the vertex count (bits 0..6).
  sop2(kSLshl, 101, SS(3), SBits(16));
  e.Sopp(op::kSWaitcnt, wait_exp0);
  sop2(kSBfeU64, kExecLo, SBits(0xFFFFFFFFu), SS(101));
  const size_t skip_vtx = e.w.size();
  e.Sopp(8, 0);
  e.Vop2(0x25, 6, SS(s_base), SV(5));  // vertex index = base + vertex_id
  e.Vop3(0x82, 96, SBits(1), SV(6), Src(), 2, false, true);  // is1 -> s[96:97]
  e.Vop3(0x82, kVccLo, SBits(2), SV(6), Src(), 2, false, true);  // is2 -> vcc
  // position (80..83)
  e.Vop3(0x101, 80, SF(-1.0f), SF(3.0f), SS(96), 3);
  e.Vop3(0x101, 81, SF(-1.0f), SF(3.0f), SS(kVccLo), 3);
  e.Vop1(op::kMov, 82, SF(0.5f));
  e.Vop1(op::kMov, 83, SF(1.0f));
  // interpolators (16..79): A, then C where is2, then B where is1.
  for (uint32_t i = 0; i < kProbeInterpolators; ++i) {
    float a[4], b[4], c[4];
    ProbeInterpolator(i, 0, a);
    ProbeInterpolator(i, 1, b);
    ProbeInterpolator(i, 2, c);
    for (uint32_t k = 0; k < 4; ++k) {
      const uint32_t v = 16 + i * 4 + k;
      e.Vop1(op::kMov, v, SF(a[k]));
      e.Vop3(0x101, v, SV(v), SF(c[k]), SS(kVccLo), 3);
      e.Vop3(0x101, v, SV(v), SF(b[k]), SS(96), 3);
    }
  }
  // primitive ID of this vertex's lane from LDS: thread id in the subgroup.
  sop2(kSBfeU32, 100, SS(3), SBits(24 | (4u << 16)));
  sop2(kSLshl, 100, SS(100), SBits(6));
  e.Vop3(0x365, 7, SBits(0xFFFFFFFFu), SS(100), Src(), 2);  // v_mbcnt_lo
  e.Vop3(0x366, 7, SBits(0xFFFFFFFFu), SV(7), Src(), 2);    // v_mbcnt_hi
  e.Vop2(0x1A, 7, SBits(2), SV(7));
  ds(0x36, 8, 7, 0);  // ds_read_b32 v8, v7
  e.WaitAll0();
  {
    const uint32_t p[4] = {80, 81, 82, 83};
    e.Exp(12, 0xF, p, true, false);  // pos0, done
    const uint32_t q[4] = {8, 0, 0, 0};
    e.Exp(32 + prim_param, 1, q, false, false);
    for (uint32_t i = 0; i < kProbeInterpolators; ++i) {
      const uint32_t v[4] = {16 + i * 4, 17 + i * 4, 18 + i * 4, 19 + i * 4};
      e.Exp(32 + param[i], 0xF, v, false, false);
    }
  }
  e.w[skip_vtx] |= uint32_t(e.w.size() - skip_vtx - 1);
  e.Sopp(op::kSEndpgm, 0);
  code = e.w;
  num_vgprs = std::max<uint32_t>(e.max_vgpr, 6);
  num_sgprs = std::max<uint32_t>(e.max_sgpr, 104);
  return true;
}
// The pixel-shader modification of the probe: what a host-render-target draw
// with every interpolator the shader may read (no param gen, no centroid),
// the targets it writes bound, no MIN/MAX pre-multiply, no depth modifiers.
inline uint64_t ProbePixelModification(const xe::gpu::Shader& s) {
  xe::gpu::SpirvShaderTranslator::Modification m(0);
  const uint32_t n = std::min<uint32_t>(s.register_static_address_bound(), 16);
  m.pixel.interpolator_mask = n ? (1u << n) - 1 : 0;
  m.pixel.color_targets_used = s.writes_color_targets() & 0xF;
  m.pixel.rt0_blend_rgb_factor_for_premult = xe::gpu::xenos::BlendFactor::kOne;
  m.pixel.rt0_blend_a_factor_for_premult = xe::gpu::xenos::BlendFactor::kOne;
  return m.value;
}

// ============================================================ pixel shaders
// Xenos pixel shader -> gfx10.3 wave64 code for the template's ABI.
// Coverage (probe): unconditional exec blocks only; ALU vector ops add mul
// mad max min seq sgt sge sne frc trunc floor cndeq cndge cndgt dp4 dp3
// dp2add; scalar adds subs addsprev subsprev muls mulsprev maxs mins seqs
// sgts sges snes frcs truncs floors exp log rcp rsq sqrt logc rcpc rcpf rsqc
// rsqf sin cos mulsc addsc subsc retain_prev (estimate-table ops only when
// not rounding-sensitive); operands: registers + float constants, absolute;
// results: registers + colour targets. Everything else is refused.
// The PS tail is Edge's FBO tail for system flags with alpha test "always",
// no gamma, no 7e3, any colour exponent bias - the probe's own constants
// (the direct code is never shown on screen in dt-a).
class DirectPixelTranslator : public xe::gpu::ShaderTranslator {
 public:
  using SysConst = xe::gpu::SpirvShaderTranslator::SystemConstants;

  // |hi|: Address32Hi of the template.
  void SetTemplate(const Template* t, uint64_t modification) {
    tmpl_ = t;
    modification_ = modification;
  }
  bool ok() const { return ok_; }
  const std::string& error() const { return error_; }
  const std::vector<uint32_t>& code() const { return e_.w; }
  uint32_t num_vgprs() const { return num_vgprs_; }
  uint32_t num_sgprs() const { return num_sgprs_; }
  uint32_t instructions() const { return e_.instructions; }

  // Shader-level coverage, before any translation.
  static bool Covers(const xe::gpu::Shader& s, std::string& why) {
    if (s.type() != xe::gpu::xenos::ShaderType::kPixel) { why = "not a pixel shader"; return false; }
    if (!s.is_ucode_analyzed()) { why = "invalid ucode"; return false; }
    if (s.kills_pixels()) { why = "kill"; return false; }
    if (s.writes_depth()) { why = "depth output"; return false; }
    if (s.uses_register_dynamic_addressing()) { why = "dynamic register addressing"; return false; }
    if (s.memexport_eM_written()) { why = "memexport"; return false; }
    if (s.uses_texture_fetch_instruction_results() || !s.texture_bindings().empty()) {
      why = "texture fetch";
      return false;
    }
    if (!s.writes_color_targets()) { why = "no colour output"; return false; }
    if (s.register_static_address_bound() > 32) { why = "over 32 registers"; return false; }
    return true;
  }

 protected:
  uint32_t GetModificationRegisterCount() const override {
    return current_shader().register_static_address_bound();
  }

  void Fail(const std::string& why) {
    if (ok_) {
      ok_ = false;
      error_ = why;
    }
  }

  // ---- register map
  uint32_t Reg(uint32_t reg, uint32_t c) const { return vb_ + reg * 4 + c; }
  uint32_t T(uint32_t i) const { return vt_ + i; }

  void StartTranslation() override {
    e_ = Enc();
    ok_ = true;
    error_.clear();
    const_sgpr_.clear();
    num_vgprs_ = num_sgprs_ = 0;
    if (!tmpl_ || !tmpl_->ok || tmpl_->stage != R::kStageFragment) {
      Fail("no template");
      return;
    }
    const Template& t = *tmpl_;
    if (t.wave_size != 64) { Fail("template not wave64"); return; }
    if (!t.has_epilog) { Fail("template without epilog"); return; }
    if (t.ud[R::kUdDynDesc].idx < 0) { Fail("template has no dynamic descriptors pointer"); return; }
    if (t.loads_dyn_offset_addr) { Fail("independent-set layout"); return; }
    const xe::gpu::Shader& s = current_shader();
    regs_ = s.register_static_address_bound();
    const uint32_t in_vgprs = PsInputVgprCount(t.ps_input_ena);
    vb_ = std::max<uint32_t>(16, in_vgprs);
    vt_ = vb_ + regs_ * 4;       // 16 temporaries
    vps_ = vt_ + 16;             // previous scalar
    vc_ = vps_ + 1;              // colour staging, 4 targets x 4
    if (vc_ + 16 > 256) { Fail("too many VGPRs"); return; }
    bool found_hi;
    hi_ = Address32Hi(t, &found_hi);
    // SGPRs: s[90:91] dynamic-descriptor pointer, s[92:95] system constants
    // V#, s[96:99] pixel float constants V#, s[100:101] epilog jump,
    // s[84:87] colour exponent biases, constants from s32 (4 each) to s83.
    const uint32_t prim_mask = t.num_user_sgprs;
    if (prim_mask >= 32) { Fail("user SGPRs over 32"); return; }
    e_.UseS(prim_mask, 1);
    e_.Sop1(op::kSMovB32, 90, SS(uint32_t(t.ud[R::kUdDynDesc].idx)));
    // ACO clears bit 0 of the dynamic-descriptors pointer before use
    // (s_bitset0_b32; the argument carries a flag there).
    e_.Sop1(0x1B, 90, SBits(0));
    e_.Sop1(op::kSMovB32, 91, SBits(hi_));
    using ST = xe::gpu::SpirvShaderTranslator;
    e_.Smem(op::kSLoadX4, 92, 90, uint32_t(ST::kConstantBufferSystem) * 16, 4);
    e_.Smem(op::kSLoadX4, 96, 90, uint32_t(ST::kConstantBufferFloatPixel) * 16, 4);
    e_.WaitLgkm0();
    e_.Smem(op::kSBufLoadX4, 84, 92, uint32_t(offsetof(SysConst, color_exp_bias)), 4);
    // Every absolute float constant the shader reads, once.
    const auto& crm = s.constant_register_map();
    uint32_t next = 32;
    for (uint32_t i = 0; i < 256; ++i) {
      if (!(crm.float_bitmap[i / 64] & (uint64_t(1) << (i % 64)))) continue;
      if (next + 4 > 84) { Fail("over 13 float constants"); return; }
      const uint32_t packed = crm.GetPackedFloatConstantIndex(i);
      e_.Smem(op::kSBufLoadX4, next, 96, packed * 16, 4);
      const_sgpr_[i] = next;
      next += 4;
    }
    if (crm.float_dynamic_addressing) { Fail("relative float constants"); return; }
    // Interpolators -> r0..: M0 = prim mask; v_interp p1 / p2 with the
    // persp_center barycentrics; attribute index = place among the inputs
    // the template reads (radv_emit_ps_inputs order: VAR inputs by slot).
    const uint32_t imask =
        regs_ ? ((1u << std::min<uint32_t>(regs_, 16)) - 1) : 0;
    const uint32_t tmpl_inputs = t.Get<uint32_t>(R::kInfoPsInputMask);
    const uint32_t tmpl_num = t.Get<uint32_t>(R::kInfoPsNumInputs);
    if (uint32_t(__builtin_popcount(tmpl_inputs)) != tmpl_num) {
      Fail("template has non-VAR PS inputs");
      return;
    }
    if (tmpl_inputs & ~imask) { Fail("template reads inputs outside the mask"); return; }
    const bool interp = tmpl_inputs != 0;
    if (interp && !(t.ps_input_ena & 2)) { Fail("template without persp_center"); return; }
    const uint32_t vi = PsInputVgpr(t.ps_input_ena, 1);
    if (interp) {
      e_.Sop1(op::kSMovB32, kM0, SS(prim_mask));
      e_.Sopp(op::kSNop, 0);
    }
    for (uint32_t r = 0; r < regs_; ++r) {
      const bool from_input = r < 16 && (tmpl_inputs >> r & 1);
      for (uint32_t c = 0; c < 4; ++c) {
        if (from_input) {
          const uint32_t attr = __builtin_popcount(tmpl_inputs & ((1u << r) - 1));
          e_.Interp(0, Reg(r, c), vi, attr, c);
          e_.Interp(1, Reg(r, c), vi + 1, attr, c);
        } else {
          e_.Vop1(op::kMov, Reg(r, c), SF(0.0f));
        }
      }
    }
    for (uint32_t i = 0; i < 16; ++i) e_.Vop1(op::kMov, vc_ + i, SF(0.0f));
    e_.Vop1(op::kMov, vps_, SF(0.0f));
    e_.WaitLgkm0();
  }

  // ---- operands
  Src Operand(const xe::gpu::InstructionOperand& o, uint32_t comp) {
    using namespace xe::gpu;
    if (o.storage_addressing_mode != InstructionStorageAddressingMode::kAbsolute) {
      Fail("relative operand");
      return SF(0.0f);
    }
    const uint32_t c = uint32_t(o.GetComponent(comp)) - uint32_t(SwizzleSource::kX);
    if (c > 3) { Fail("operand swizzle"); return SF(0.0f); }
    Src s;
    if (o.storage_source == InstructionStorageSource::kRegister) {
      if (o.storage_index >= regs_) { Fail("register out of range"); return SF(0.0f); }
      s = SV(Reg(o.storage_index, c));
    } else if (o.storage_source == InstructionStorageSource::kConstantFloat) {
      auto it = const_sgpr_.find(o.storage_index);
      if (it == const_sgpr_.end()) { Fail("unmapped constant"); return SF(0.0f); }
      s = SS(it->second + c);
    } else {
      Fail("operand source");
      return SF(0.0f);
    }
    s.abs = o.is_absolute_value;
    s.neg = o.is_negated;
    return s;
  }
  // gfx10 VOP3: at most |limit| (2) scalar values on the constant bus
  // (distinct SGPRs, the one literal) per instruction - extra ones through a
  // VGPR (a bit copy: the modifiers stay on the instruction).
  void Legalize(Src* s, int n, uint32_t limit = 2) {
    uint32_t sg[3];
    uint32_t nsg = 0;
    bool lit_used = false;
    uint32_t lit_val = 0;
    for (int i = 0; i < n; ++i) {
      if (!IsScalarOperand(s[i])) continue;
      bool fits = false;
      if (s[i].lit) {
        if (lit_used && s[i].litv == lit_val) {
          fits = true;
        } else if (!lit_used && nsg < limit) {
          lit_used = true;
          lit_val = s[i].litv;
          sg[nsg++] = 0xFFFFFFFFu;
          fits = true;
        }
      } else {
        for (uint32_t k = 0; k < nsg; ++k) fits |= sg[k] == s[i].code;
        if (!fits && nsg < limit) {
          sg[nsg++] = s[i].code;
          fits = true;
        }
      }
      if (fits) continue;
      const uint32_t tmp = T(12 + (i & 3));
      Src m = s[i];
      const bool ng = m.neg, ab = m.abs;
      m.neg = m.abs = false;
      e_.Vop1(op::kMov, tmp, m);
      s[i] = SV(tmp);
      s[i].neg = ng;
      s[i].abs = ab;
    }
  }
  // A modified value as plain bits in a VGPR (FAbs / FNegate are bit ops).
  void Materialize(uint32_t d, Src s) {
    if (!s.abs && !s.neg) {
      e_.Vop1(op::kMov, d, s);
      return;
    }
    Src m = s;
    m.abs = m.neg = false;
    Src v[2] = {SBits(0), m};
    if (s.abs && s.neg) {
      v[0] = SBits(0x80000000u);
      Legalize(v, 2);
      e_.Vop2(op::kOrB32, d, v[0], v[1]);
    } else if (s.abs) {
      v[0] = SBits(0x7FFFFFFFu);
      Legalize(v, 2);
      e_.Vop2(op::kAndB32, d, v[0], v[1]);
    } else {
      v[0] = SBits(0x80000000u);
      Legalize(v, 2);
      e_.Vop2(op::kXorB32, d, v[0], v[1]);
    }
  }
  void Bin(uint32_t opc, uint32_t d, Src a, Src b) {
    Src s[2] = {a, b};
    Legalize(s, 2);
    // VOP2 wants a VGPR second source: commutative ops swap.
    if (!IsV(s[1]) && IsV(s[0]) && opc != op::kSubF32) std::swap(s[0], s[1]);
    e_.Vop2(opc, d, s[0], s[1]);
  }
  void Cmp(uint32_t opc, Src a, Src b) {
    Src s[2] = {a, b};
    Legalize(s, 2);
    e_.Cmp(opc, s[0], s[1]);
  }
  void Sel(uint32_t d, Src f, Src t) {
    Src s[2] = {f, t};
    Legalize(s, 2, 1);  // VCC takes one constant-bus slot
    e_.Sel(d, s[0], s[1]);
  }
  // Edge's multiply: zero-guarded (fmulz = v_mul_legacy_f32) unless both
  // operands are the same value.
  void Mul(uint32_t d, Src a, Src b, bool zero_guard) {
    Bin(zero_guard ? op::kMulLegacy : op::kMulF32, d, a, b);
  }

  // ---- control flow (probe: straight line only)
  void ProcessLabel(uint32_t) override {}
  void ProcessExecInstructionBegin(
      const xe::gpu::ParsedExecInstruction& instr) override {
    if (instr.type != xe::gpu::ParsedExecInstruction::Type::kUnconditional)
      Fail("conditional / predicated exec");
  }
  void ProcessExecInstructionEnd(
      const xe::gpu::ParsedExecInstruction& instr) override {
    if (instr.is_end) ended_ = true;
  }
  void ProcessLoopStartInstruction(const xe::gpu::ParsedLoopStartInstruction&) override { Fail("loop"); }
  void ProcessLoopEndInstruction(const xe::gpu::ParsedLoopEndInstruction&) override { Fail("loop"); }
  void ProcessCallInstruction(const xe::gpu::ParsedCallInstruction&) override { Fail("call"); }
  void ProcessReturnInstruction(const xe::gpu::ParsedReturnInstruction&) override { Fail("return"); }
  void ProcessJumpInstruction(const xe::gpu::ParsedJumpInstruction&) override { Fail("jump"); }
  void ProcessAllocInstruction(const xe::gpu::ParsedAllocInstruction& instr,
                               uint8_t) override {
    if (instr.type == xe::gpu::ucode::AllocType::kMemory) Fail("memexport alloc");
  }
  void ProcessVertexFetchInstruction(const xe::gpu::ParsedVertexFetchInstruction&) override { Fail("vertex fetch"); }
  void ProcessTextureFetchInstruction(const xe::gpu::ParsedTextureFetchInstruction&) override { Fail("texture fetch"); }

  // ---- results
  void Store(const xe::gpu::InstructionResult& r, const uint32_t val[4]) {
    using namespace xe::gpu;
    const uint32_t wm = r.GetUsedWriteMask();
    if (!wm) return;
    uint32_t dst[4];
    switch (r.storage_target) {
      case InstructionStorageTarget::kRegister:
        if (r.storage_addressing_mode != InstructionStorageAddressingMode::kAbsolute) {
          Fail("relative register write");
          return;
        }
        if (r.storage_index >= regs_) { Fail("register write out of range"); return; }
        for (uint32_t i = 0; i < 4; ++i) dst[i] = Reg(r.storage_index, i);
        break;
      case InstructionStorageTarget::kColor:
        if (r.storage_index > 3) { Fail("colour index"); return; }
        for (uint32_t i = 0; i < 4; ++i) dst[i] = vc_ + r.storage_index * 4 + i;
        break;
      case InstructionStorageTarget::kNone:
        return;
      default:
        Fail("result target");
        return;
    }
    // Values first into temporaries when a destination is also a source of
    // another component (swizzled stores of one register to itself).
    uint32_t src[4] = {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    for (uint32_t i = 0; i < 4; ++i) {
      if (!(wm >> i & 1)) continue;
      const uint32_t sw = uint32_t(r.components[i]);
      if (sw <= 3) src[i] = val[sw];
    }
    for (uint32_t i = 0; i < 4; ++i) {
      if (!(wm >> i & 1)) continue;
      const uint32_t sw = uint32_t(r.components[i]);
      if (sw > 3) {
        // kZero / kOne constant component.
        e_.Vop1(op::kMov, dst[i], SF(sw == uint32_t(SwizzleSource::k1) ? 1.0f : 0.0f));
      } else if (r.is_clamped) {
        // NClamp(x, 0, 1): v_max_f32 x, x with clamp (DX10_CLAMP: NaN -> 0).
        e_.Vop2(op::kMaxF32, dst[i], SV(src[i]), SV(src[i]), true);
      } else if (src[i] != dst[i]) {
        e_.Vop1(op::kMov, dst[i], SV(src[i]));
      }
    }
  }

  // ---- ALU
  void ProcessAluInstruction(const xe::gpu::ParsedAluInstruction& instr,
                             uint8_t) override {
    using namespace xe::gpu;
    if (!ok_ || instr.IsNop()) return;
    if (instr.is_predicated) { Fail("predicated instruction"); return; }
    const Shader& sh = current_shader();
    const uint32_t addr = current_instruction_address();
    // Values are computed into T(0..3) (vector) and T(4) (scalar) and only
    // stored after both ops ran (Edge: both read the old registers).
    using VO = ucode::AluVectorOpcode;
    const InstructionResult& vr = instr.vector_and_constant_result;
    const uint32_t used = vr.GetUsedResultComponents();
    uint32_t vval[4] = {T(0), T(1), T(2), T(3)};
    auto A = [&](int k, uint32_t c) { return Operand(instr.vector_operands[k], c); };
    if (used) {
      // Pixel shaders never round toward zero (RoundsTowardZero: VS only).
      const uint32_t same =
          instr.vector_operand_count >= 2
              ? instr.vector_operands[0].GetIdenticalComponents(instr.vector_operands[1])
              : 0;
      switch (instr.vector_opcode) {
        case VO::kAdd:
          for (uint32_t c = 0; c < 4; ++c)
            if (used >> c & 1) Bin(op::kAddF32, vval[c], A(0, c), A(1, c));
          break;
        case VO::kMul:
        case VO::kMad:
          for (uint32_t c = 0; c < 4; ++c) {
            if (!(used >> c & 1)) continue;
            Mul(vval[c], A(0, c), A(1, c), !(same >> c & 1));
            if (instr.vector_opcode == VO::kMad)
              Bin(op::kAddF32, vval[c], SV(vval[c]), A(2, c));
          }
          break;
        case VO::kMax:
        case VO::kMin:
          for (uint32_t c = 0; c < 4; ++c) {
            if (!(used >> c & 1)) continue;
            if (same >> c & 1) {
              Materialize(vval[c], A(0, c));
            } else {
              Cmp(instr.vector_opcode == VO::kMax ? op::kCmpGe : op::kCmpLt,
                  A(0, c), A(1, c));
              Sel(vval[c], A(1, c), A(0, c));
            }
          }
          break;
        case VO::kSeq:
        case VO::kSgt:
        case VO::kSge:
        case VO::kSne: {
          const uint32_t cmp = instr.vector_opcode == VO::kSeq   ? op::kCmpEq
                               : instr.vector_opcode == VO::kSgt ? op::kCmpGt
                               : instr.vector_opcode == VO::kSge ? op::kCmpGe
                                                                 : op::kCmpNeq;
          for (uint32_t c = 0; c < 4; ++c) {
            if (!(used >> c & 1)) continue;
            Cmp(cmp, A(0, c), A(1, c));
            Sel(vval[c], SF(0.0f), SF(1.0f));
          }
        } break;
        case VO::kFrc:
        case VO::kTrunc:
        case VO::kFloor:
          for (uint32_t c = 0; c < 4; ++c)
            if (used >> c & 1)
              e_.Vop1(instr.vector_opcode == VO::kFrc     ? op::kFract
                      : instr.vector_opcode == VO::kTrunc ? op::kTrunc
                                                          : op::kFloor,
                      vval[c], A(0, c));
          break;
        case VO::kCndEq:
        case VO::kCndGe:
        case VO::kCndGt: {
          const uint32_t cmp = instr.vector_opcode == VO::kCndEq   ? op::kCmpEq
                               : instr.vector_opcode == VO::kCndGe ? op::kCmpGe
                                                                   : op::kCmpGt;
          for (uint32_t c = 0; c < 4; ++c) {
            if (!(used >> c & 1)) continue;
            Cmp(cmp, A(0, c), SF(0.0f));
            Sel(vval[c], A(2, c), A(1, c));
          }
        } break;
        case VO::kDp4:
        case VO::kDp3:
        case VO::kDp2Add: {
          const uint32_t n = instr.vector_opcode == VO::kDp4   ? 4
                             : instr.vector_opcode == VO::kDp3 ? 3
                                                               : 2;
          const uint32_t acc = T(4), prod = T(5);
          for (uint32_t c = 0; c < n; ++c) {
            Mul(c ? prod : acc, A(0, c), A(1, c), !(same >> c & 1));
            if (c) Bin(op::kAddF32, acc, SV(acc), SV(prod));
          }
          if (instr.vector_opcode == VO::kDp2Add)
            Bin(op::kAddF32, acc, SV(acc), A(2, 0));
          for (uint32_t c = 0; c < 4; ++c) vval[c] = acc;
        } break;
        default:
          Fail(std::string("vector op ") + std::to_string(int(instr.vector_opcode)));
          return;
      }
    } else if (instr.vector_opcode == VO::kMaxA ||
               ucode::GetAluVectorOpcodeInfo(instr.vector_opcode).changed_state) {
      Fail("state-changing vector op");
      return;
    }

    // ---- scalar
    using SO = ucode::AluScalarOpcode;
    auto B = [&](int k, uint32_t c) { return Operand(instr.scalar_operands[k], c); };
    const bool srs = sh.IsAluScalarResultRoundingSensitive(addr);
    const uint32_t sres = T(8);
    bool writes_ps = true;
    const InstructionOperand& so0 = instr.scalar_operands[0];
    const bool xy_same = so0.GetComponent(0) == so0.GetComponent(1);
    auto estimate = [&](uint32_t opc, Src x) {
      if (srs) { Fail("rounding-sensitive estimate op"); return; }
      e_.Vop1(opc, sres, x);
    };
    auto clamp_inf = [&](float neg_to, float pos_to) {
      // r == -inf ? neg_to : r ; r == +inf ? pos_to : r (ordered equals)
      Cmp(op::kCmpEq, SV(sres), SBits(0xFF800000u));
      Sel(sres, SV(sres), SF(neg_to));
      Cmp(op::kCmpEq, SV(sres), SBits(0x7F800000u));
      Sel(sres, SV(sres), SF(pos_to));
    };
    switch (instr.scalar_opcode) {
      case SO::kAdds: Bin(op::kAddF32, sres, B(0, 0), B(0, 1)); break;
      case SO::kSubs: Bin(op::kSubF32, sres, B(0, 0), B(0, 1)); break;
      case SO::kAddsPrev: Bin(op::kAddF32, sres, B(0, 0), SV(vps_)); break;
      case SO::kSubsPrev: Bin(op::kSubF32, sres, B(0, 0), SV(vps_)); break;
      case SO::kMuls: Mul(sres, B(0, 0), B(0, 1), !xy_same); break;
      case SO::kMulsPrev: Mul(sres, B(0, 0), SV(vps_), true); break;
      case SO::kMaxs:
      case SO::kMins:
        if (xy_same) {
          Materialize(sres, B(0, 0));
        } else {
          Cmp(instr.scalar_opcode == SO::kMaxs ? op::kCmpGe : op::kCmpLt,
              B(0, 0), B(0, 1));
          Sel(sres, B(0, 1), B(0, 0));
        }
        break;
      case SO::kSeqs:
      case SO::kSgts:
      case SO::kSges:
      case SO::kSnes: {
        const uint32_t cmp = instr.scalar_opcode == SO::kSeqs   ? op::kCmpEq
                             : instr.scalar_opcode == SO::kSgts ? op::kCmpGt
                             : instr.scalar_opcode == SO::kSges ? op::kCmpGe
                                                                : op::kCmpNeq;
        Cmp(cmp, B(0, 0), SF(0.0f));
        Sel(sres, SF(0.0f), SF(1.0f));
      } break;
      case SO::kFrcs: e_.Vop1(op::kFract, sres, B(0, 0)); break;
      case SO::kTruncs: e_.Vop1(op::kTrunc, sres, B(0, 0)); break;
      case SO::kFloors: e_.Vop1(op::kFloor, sres, B(0, 0)); break;
      case SO::kSin:
      case SO::kCos:
        // ACO's fsin / fcos: v_sin / v_cos of x * 1/(2 pi).
        Bin(op::kMulF32, T(9), B(0, 0), SBits(0x3E22F983u));
        e_.Vop1(instr.scalar_opcode == SO::kSin ? op::kSin : op::kCos, sres, SV(T(9)));
        break;
      case SO::kExp: estimate(op::kExp, B(0, 0)); break;
      case SO::kLog: estimate(op::kLog, B(0, 0)); break;
      case SO::kSqrt: estimate(op::kSqrt, B(0, 0)); break;
      case SO::kRsq: estimate(op::kRsq, B(0, 0)); break;
      case SO::kRcp: estimate(op::kRcp, B(0, 0)); break;
      case SO::kLogc:
        estimate(op::kLog, B(0, 0));
        Cmp(op::kCmpEq, SV(sres), SBits(0xFF800000u));
        Sel(sres, SV(sres), SBits(0xFF7FFFFFu));
        break;
      case SO::kRcpc:
      case SO::kRsqc:
        estimate(instr.scalar_opcode == SO::kRcpc ? op::kRcp : op::kRsq, B(0, 0));
        clamp_inf(-3.402823466e+38f, 3.402823466e+38f);
        break;
      case SO::kRcpf:
      case SO::kRsqf:
        estimate(instr.scalar_opcode == SO::kRcpf ? op::kRcp : op::kRsq, B(0, 0));
        Cmp(op::kCmpEq, SV(sres), SBits(0x7F800000u));
        Sel(sres, SV(sres), SF(0.0f));
        Cmp(op::kCmpEq, SV(sres), SBits(0xFF800000u));
        Sel(sres, SV(sres), SBits(0x80000000u));
        break;
      case SO::kMulsc0:
      case SO::kMulsc1:
        Mul(sres, B(0, 0), B(1, 0),
            !(instr.scalar_operands[0].GetIdenticalComponents(instr.scalar_operands[1]) & 1));
        break;
      case SO::kAddsc0:
      case SO::kAddsc1: Bin(op::kAddF32, sres, B(0, 0), B(1, 0)); break;
      case SO::kSubsc0:
      case SO::kSubsc1: Bin(op::kSubF32, sres, B(0, 0), B(1, 0)); break;
      case SO::kRetainPrev: writes_ps = false; break;
      default:
        Fail(std::string("scalar op ") + std::to_string(int(instr.scalar_opcode)));
        return;
    }
    if (!ok_) return;
    if (writes_ps) e_.Vop1(op::kMov, vps_, SV(sres));
    Store(vr, vval);
    const uint32_t sv[4] = {vps_, vps_, vps_, vps_};
    Store(instr.scalar_result, sv);
  }

  std::vector<uint8_t> CompleteTranslation() override {
    if (ok_ && !ended_) {
      // The parser always ends with an end exec; nothing to do.
    }
    if (ok_) {
      const Template& t = *tmpl_;
      const uint32_t written = current_shader().writes_color_targets() & 0xF;
      // Edge's FBO tail (flags: alpha test always, no gamma, no 7e3):
      // colour *= colour_exp_bias[rt] (NoContraction fmul).
      uint32_t staging[16];
      for (uint32_t rt = 0; rt < 4; ++rt) {
        for (uint32_t c = 0; c < 4; ++c) {
          staging[rt * 4 + c] = vc_ + rt * 4 + c;
          if (written >> rt & 1)
            Bin(op::kMulF32, vc_ + rt * 4 + c, SV(vc_ + rt * 4 + c), SS(84 + rt));
        }
      }
      std::string err;
      if (!EmitPsEpilogJump(t, e_, written, staging, hi_, 100, err)) Fail(err);
      num_vgprs_ = std::max(e_.max_vgpr, PsInputVgprCount(t.cfg_ps_input_ena));
      num_sgprs_ = std::max<uint32_t>(e_.max_sgpr, 102);
    }
    std::vector<uint8_t> out(e_.w.size() * 4);
    if (!out.empty()) std::memcpy(out.data(), e_.w.data(), out.size());
    return out;
  }

 private:
  const Template* tmpl_ = nullptr;
  uint64_t modification_ = 0;
  Enc e_;
  bool ok_ = true, ended_ = false;
  std::string error_;
  uint32_t regs_ = 0, vb_ = 0, vt_ = 0, vps_ = 0, vc_ = 0, hi_ = 2;
  uint32_t num_vgprs_ = 0, num_sgprs_ = 0;
  std::map<uint32_t, uint32_t> const_sgpr_;
};

}  // namespace xps360_dt

#endif  // XENIA_GPU_XPS360_DT_PS_H_
