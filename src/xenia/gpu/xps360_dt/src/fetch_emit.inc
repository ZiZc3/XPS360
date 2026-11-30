// XPS360 Direct translator - W4 / W5 fetch emitters (see fetch_emit.h).
// Every block names the part of Edge's spirv_shader_translator_fetch.cc it
// reproduces (SPEC-FETCH.md section) and the instruction ACO picks there
// (FETCH-ISA.md).
#include "xenia/gpu/xps360_dt/dtf/fetch_emit.h"

#include <cmath>
#include <cstddef>
#include <cstring>

#include "xenia/gpu/spirv_shader_translator.h"
#include "xenia/gpu/xenos.h"

namespace dtf {

using dt::Builder;
using dt::Op;
using dt::Src;
namespace reg = dt::reg;
using namespace xe::gpu;
using FO = ucode::FetchOpcode;
using Dim = xenos::FetchOpDimension;

namespace {
// Scratch SGPR layout (S_ + ...), see fetch_emit.h / INTEGRATION.md.
constexpr uint16_t kImgU = 0, kImgS = 8, kSmp = 16, kW2 = 20, kSigns = 24,
                   kBits = 25, kExecSave = 26, kD3 = 28, kSS = 29, kMask = 30;
// Persistent SGPRs: fetch V#, system V#, shared memory V#, texture set.
constexpr uint16_t kPFetch = 0, kPSys = 4, kPShared = 8, kPTex = 12;
// Persistent VGPRs: vfetch address / bound, tfetch LOD, gradients h / v.
constexpr uint16_t kVAddr = 0, kVBound = 1, kVLod = 2, kVGradH = 3, kVGradV = 6;

float BitsF(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

bool IsPow2(uint32_t x) { return x && !(x & (x - 1)); }
uint32_t Log2(uint32_t x) { return uint32_t(__builtin_ctz(x)); }
uint32_t Popc(uint32_t x) { return uint32_t(__builtin_popcount(x)); }
}  // namespace

uint32_t FetchEmitter::SysOffsetSwizzledSigns() {
  return uint32_t(offsetof(SpirvShaderTranslator::SystemConstants,
                           texture_swizzled_signs));
}
uint32_t FetchEmitter::SysOffsetTexturesResolved() {
  return uint32_t(offsetof(SpirvShaderTranslator::SystemConstants,
                           textures_resolved));
}
uint32_t FetchEmitter::SysOffsetIntegerScaleBits() {
  return uint32_t(offsetof(SpirvShaderTranslator::SystemConstants,
                           texture_integer_scale_bits));
}

void FetchEmitter::Begin(FetchHost* host, const FetchAbi& abi,
                         const FetchConfig& cfg, const FetchRegs& regs,
                         bool vertex_shader) {
  h_ = host;
  abi_ = abi;
  cfg_ = cfg;
  cfg_.pixel_shader = !vertex_shader;
  regs_ = regs;
  vs_ = vertex_shader;
  tex_.clear();
  smp_.clear();
  patches_.clear();
  stats_ = FetchStats();
  used_wqm_ = false;
  wqm_open_ = false;
  active_ = false;
}

void FetchEmitter::LoadDesc(const dt::DescSource& d, uint16_t dst) {
  Builder& b = h_->B();
  switch (d.kind) {
    case dt::DescSource::Kind::kUserSgpr:
      b.S1(Op::s_mov_b64, dst, Src::S(d.sgpr));
      b.S1(Op::s_mov_b64, uint16_t(dst + 2), Src::S(uint16_t(d.sgpr + 2)));
      break;
    case dt::DescSource::Kind::kSetPointer:
      // [dt-b] low bits cleared (RADV's dynamic-descriptor pointer flag).
      b.S2(Op::s_and_b32, dst, Src::S(d.sgpr), Src::U(0xFFFFFFFCu));
      b.S1(Op::s_mov_b32, uint16_t(dst + 1), Src::U(abi_.address32_hi));
      b.Smem(Op::s_load_dwordx4, dst, dst, d.offset);
      break;
    default:
      break;
  }
}

void FetchEmitter::Prologue() {
  Builder& b = h_->B();
  active_ = true;
  uint16_t p = regs_.persist_sgpr;
  LoadDesc(abi_.fetch_constants, uint16_t(p + kPFetch));
  LoadDesc(abi_.system_constants, uint16_t(p + kPSys));
  LoadDesc(abi_.shared_memory, uint16_t(p + kPShared));
  switch (abi_.textures.kind) {
    case dt::DescSource::Kind::kUserSgpr:
      b.S1(Op::s_mov_b64, uint16_t(p + kPTex), Src::S(abi_.textures.sgpr));
      break;
    case dt::DescSource::Kind::kSetPointer:
      b.S2(Op::s_and_b32, uint16_t(p + kPTex), Src::S(abi_.textures.sgpr),
           Src::U(0xFFFFFFFCu));  // [dt-b] as LoadDesc
      b.S1(Op::s_mov_b32, uint16_t(p + kPTex + 1), Src::U(abi_.address32_hi));
      break;
    default:
      break;
  }
  // Edge initialises var_main_tfetch_lod_ / _gradients_h_ / _v_ to 0.
  uint16_t v = regs_.persist_vgpr;
  for (uint16_t k = kVLod; k < kVGradV + 3; ++k)
    b.V1(Op::v_mov_b32, uint16_t(v + k), Src::U(0));
}

uint16_t FetchEmitter::TmpN(uint32_t n) {
  uint16_t f = h_->Tmp();
  for (uint32_t k = 1; k < n; ++k) h_->Tmp();
  return f;
}

Src FetchEmitter::VgprOf(Src s) {
  if (s.IsVgpr() && !s.HasMods()) return s;
  uint16_t t = h_->Tmp();
  h_->B().Mov(t, s);
  return Src::V(t);
}

void FetchEmitter::UniformMask(uint16_t dst) {
  Builder& b = h_->B();
  b.S2(b.MaskOp(Op::s_cselect_b32, Op::s_cselect_b64), dst,
       Src::Code(reg::kIntM1), Src::U(0));
}

// PS: exec = wqm(exec) for the fetch (Edge's derivatives / implicit LOD and
// the "helpers follow" policy); the saved exec is restored by StoreFetch.
void FetchEmitter::BeginWqm(bool needed) {
  wqm_open_ = false;
  if (vs_) return;
  if (!needed && !cfg_.wqm_all_pixel_fetches) return;
  Builder& b = h_->B();
  b.MaskMov(uint16_t(S_ + kExecSave), Src::S(reg::kExecLo));
  b.MaskWqm(reg::kExecLo, Src::S(reg::kExecLo));
  wqm_open_ = true;
  used_wqm_ = true;
}

void FetchEmitter::StoreFetch(const InstructionResult& r, const Src val[4]) {
  if (!wqm_open_) {
    h_->Store(r, val);
    return;
  }
  Builder& b = h_->B();
  if (cfg_.wqm_store_exec_only) {
    // [dt-d] ACO-exact: back to the saved exec, store there only.
    b.MaskMov(reg::kExecLo, Src::S(uint16_t(S_ + kExecSave)));
    h_->Store(r, val);
    wqm_open_ = false;
    return;
  }
  // Result lanes = the exact lanes + the helper (not live) lanes of active
  // quads; then back to the exact exec.
  uint16_t save = uint16_t(S_ + kExecSave), m = uint16_t(S_ + kMask);
  b.MaskAndn2(m, Src::S(reg::kExecLo), Src::S(h_->LiveMask()));
  b.MaskOr(reg::kExecLo, Src::S(save), Src::S(m));
  h_->Store(r, val);
  b.MaskMov(reg::kExecLo, Src::S(save));
  wqm_open_ = false;
}

// ------------------------------------------------------------- bindings
size_t FetchEmitter::FindOrAddTexture(uint32_t fc, Dim dim, bool is_signed) {
  if (dim == Dim::k1D) dim = Dim::k2D;
  for (size_t i = 0; i < tex_.size(); ++i)
    if (tex_[i].fetch_constant == fc && tex_[i].dimension == dim &&
        tex_[i].is_signed == is_signed)
      return i;
  tex_.push_back({fc, dim, is_signed});
  return tex_.size() - 1;
}
size_t FetchEmitter::FindOrAddSampler(uint32_t fc, xenos::TextureFilter mag,
                                      xenos::TextureFilter min,
                                      xenos::TextureFilter mip,
                                      xenos::AnisoFilter aniso) {
  if (aniso != xenos::AnisoFilter::kUseFetchConst)
    aniso = std::min(aniso, xenos::AnisoFilter::kMax_16_1);
  for (size_t i = 0; i < smp_.size(); ++i) {
    const SamplerBinding& s = smp_[i];
    if (s.fetch_constant == fc && s.mag == mag && s.min == min &&
        s.mip == mip && s.aniso == aniso)
      return i;
  }
  smp_.push_back({fc, mag, min, mip, aniso});
  return smp_.size() - 1;
}
void FetchEmitter::LoadImage(uint16_t dst, size_t binding) {
  h_->B().Smem(Op::s_load_dwordx8, dst, uint16_t(regs_.persist_sgpr + kPTex), 0);
  patches_.push_back({h_->P().insts.size() - 1, false, uint32_t(binding)});
}
void FetchEmitter::LoadSampler(uint16_t dst, size_t binding) {
  h_->B().Smem(Op::s_load_dwordx4, dst, uint16_t(regs_.persist_sgpr + kPTex), 0);
  patches_.push_back({h_->P().insts.size() - 1, true, uint32_t(binding)});
}
void FetchEmitter::Finish() {
  uint32_t t = uint32_t(tex_.size());
  for (const Patch& p : patches_) {
    uint32_t off = abi_.textures.offset;
    off += p.sampler ? t * abi_.image_binding_bytes + p.index * abi_.sampler_binding_bytes
                     : p.index * abi_.image_binding_bytes;
    h_->P().insts[p.inst].imm = off;
  }
}

// ====================================================================== W4
// ProcessVertexFetchInstruction (SPEC-FETCH 2).
void FetchEmitter::VertexFetch(const ParsedVertexFetchInstruction& in) {
  Builder& b = h_->B();
  const auto& a = in.attributes;
  ++stats_.vfetch;
  if (!active_) { h_->Fail("fetch emitter not set up"); return; }
  size_t i0 = h_->P().insts.size();
  struct Count { size_t i0; FetchEmitter* e; ~Count() { e->stats_.i_vfetch += uint32_t(e->h_->P().insts.size() - i0); } } cnt{i0, this};
  h_->Predicate(in.is_predicated, in.predicate_condition);
  uint32_t used = in.result.GetUsedResultComponents();
  uint32_t needed = xenos::GetVertexFormatNeededWords(a.data_format, used);
  Src val[4] = {Src::U(0), Src::U(0), Src::U(0), Src::U(0)};
  if (!needed && in.is_mini_fetch) {
    h_->Store(in.result, val);
    return;
  }
  S_ = h_->ScratchSgprs();
  const uint16_t P = regs_.persist_sgpr, PV = regs_.persist_vgpr;
  const uint16_t w0 = uint16_t(S_ + 20), w1 = uint16_t(S_ + 21),
                 base = uint16_t(S_ + 22), end = uint16_t(S_ + 23),
                 sel = uint16_t(S_ + 24);
  uint32_t vf = in.operands[1].storage_index;
  b.Smem(Op::s_buffer_load_dwordx2, w0, uint16_t(P + kPFetch), vf * 8);
  uint16_t vaddr = uint16_t(PV + kVAddr), vbound = uint16_t(PV + kVBound);
  if (!in.is_mini_fetch) {
    // base = (w0 >> 2) & 0x7FFFFFF, end = base + ((w1 >> 2) & 0xFFFFFF).
    b.S2(Op::s_bfe_u32, base, Src::S(w0), Src::U((27u << 16) | 2));
    b.S2(Op::s_bfe_u32, end, Src::S(w1), Src::U((24u << 16) | 2));
    b.S2(Op::s_add_u32, end, Src::S(base), Src::S(end));
    // Per-lane copies (Edge's function variables: a predicated full fetch
    // leaves the other lanes' address / bound as they were).
    b.V1(Op::v_mov_b32, vbound, Src::S(end));
    if (a.stride) {
      Src idx = h_->Operand(in.operands[0], 0);
      uint16_t t = h_->Tmp();
      if (a.is_index_rounded) {
        // + 0.5 (NC FAdd, stage rounding), floor, ConvertFToS.
        b.V2(Op::v_add_f32, t, idx, Src::F(0.5f));
        b.V1(Op::v_cvt_flr_i32_f32, t, Src::V(t));
      } else {
        b.V1(Op::v_cvt_flr_i32_f32, t, idx);
      }
      if (a.stride == 1) {
        b.V2(Op::v_add_nc_u32, vaddr, Src::S(base), Src::V(t));
      } else if (IsPow2(a.stride)) {
        b.V3(Op::v_lshl_add_u32, vaddr, Src::V(t), Src::U(Log2(a.stride)),
             Src::S(base));
      } else {
        b.V2(Op::v_mul_lo_u32, t, Src::V(t), Src::U(a.stride));
        b.V2(Op::v_add_nc_u32, vaddr, Src::S(base), Src::V(t));
      }
    } else {
      b.V1(Op::v_mov_b32, vaddr, Src::S(base));
    }
  }
  if (!needed) {
    h_->Store(in.result, val);
    return;
  }
  // Endian selector for v_perm_b32 (Edge's two swap blocks branch-free):
  // none 0x03020100, 8in16 0x02030001, 8in32 0x00010203, 16in32 0x01000302
  // = 0x03020100 ^ (g * 0x01010101) with g = e ^ (e >> 1).
  const uint16_t gt = uint16_t(S_ + 25);
  b.S2(Op::s_and_b32, sel, Src::S(w1), Src::U(3));
  b.S2(Op::s_lshr_b32, gt, Src::S(sel), Src::U(1));
  b.S2(Op::s_xor_b32, sel, Src::S(sel), Src::S(gt));
  b.S2(Op::s_mul_i32, sel, Src::S(sel), Src::U(0x01010101u));
  b.S2(Op::s_xor_b32, sel, Src::S(sel), Src::U(0x03020100u));
  // One merged load of words [lo, hi] at address + offset + lo.
  uint32_t lo = uint32_t(__builtin_ctz(needed)), hi = 31 - uint32_t(__builtin_clz(needed));
  uint32_t n = hi - lo + 1;
  uint16_t data = TmpN(n);
  uint16_t ba = h_->Tmp();
  int64_t first = int64_t(a.offset) + int64_t(lo);
  uint32_t imm = 0;
  b.V2(Op::v_lshlrev_b32, ba, Src::U(2), Src::V(vaddr));
  if (first >= 0 && first * 4 <= 4095 - 12) {
    imm = uint32_t(first * 4);
  } else {
    b.V2(Op::v_add_nc_u32, ba, Src::U(uint32_t(first * 4)), Src::V(ba));
  }
  static const Op kLoad[4] = {Op::buffer_load_dword, Op::buffer_load_dwordx2,
                              Op::buffer_load_dwordx3, Op::buffer_load_dwordx4};
  b.Mubuf(kLoad[n - 1], data, ba, uint16_t(P + kPShared), imm, dt::kBufOffen);
  uint16_t words[4] = {0, 0, 0, 0};
  for (uint32_t w = lo; w <= hi; ++w) {
    if (!(needed & (1u << w))) continue;
    uint16_t d = uint16_t(data + (w - lo));
    // Bound check, upper bound only: uint(address + offset + w) < end.
    int32_t wo = a.offset + int32_t(w);
    Src aw = Src::V(vaddr);
    if (wo) {
      uint16_t t = h_->Tmp();
      b.V2(Op::v_add_nc_u32, t, Src::U(uint32_t(wo)), Src::V(vaddr));
      aw = Src::V(t);
    }
    b.Cmp(Op::v_cmp_lt_u32, reg::kVccLo, aw, Src::V(vbound));
    b.Cnd(d, Src::U(0), Src::V(d), reg::kVccLo);
    b.V3(Op::v_perm_b32, d, Src::V(d), Src::V(d), Src::S(sel));
    words[w] = d;
  }
  // Decode (SPEC-FETCH 2.4).
  uint32_t ufc = used & ((1u << xenos::GetVertexFormatComponentCount(a.data_format)) - 1);
  bool packed = false;
  int widths[4] = {}, offsets[4] = {};
  uint32_t pwords[4] = {};
  bool have = false;
  switch (a.data_format) {
    case xenos::VertexFormat::k_8_8_8_8:
      packed = true; widths[0] = widths[1] = widths[2] = widths[3] = 8;
      offsets[1] = 8; offsets[2] = 16; offsets[3] = 24; break;
    case xenos::VertexFormat::k_2_10_10_10:
      packed = true; widths[0] = widths[1] = widths[2] = 10; widths[3] = 2;
      offsets[1] = 10; offsets[2] = 20; offsets[3] = 30; break;
    case xenos::VertexFormat::k_10_11_11:
      packed = true; widths[0] = widths[1] = 11; widths[2] = 10;
      offsets[1] = 11; offsets[2] = 22; break;
    case xenos::VertexFormat::k_11_11_10:
      packed = true; widths[0] = 10; widths[1] = widths[2] = 11;
      offsets[1] = 10; offsets[2] = 21; break;
    case xenos::VertexFormat::k_16_16:
      packed = true; widths[0] = widths[1] = 16; offsets[1] = 16; break;
    case xenos::VertexFormat::k_16_16_16_16:
      packed = true; widths[0] = widths[1] = widths[2] = widths[3] = 16;
      offsets[1] = offsets[3] = 16; pwords[2] = pwords[3] = 1; break;
    case xenos::VertexFormat::k_16_16_FLOAT:
    case xenos::VertexFormat::k_16_16_16_16_FLOAT:
      // UnpackHalf2x16 -> v_cvt_f32_f16 (high half shifted down first).
      for (uint32_t c = 0; c < 4; ++c) {
        if (!(ufc & (1u << c))) continue;
        uint16_t t = h_->Tmp();
        uint16_t w = words[c >> 1];
        if (c & 1) {
          b.V2(Op::v_lshrrev_b32, t, Src::U(16), Src::V(w));
          b.V1(Op::v_cvt_f32_f16, t, Src::V(t));
        } else {
          b.V1(Op::v_cvt_f32_f16, t, Src::V(w));
        }
        val[c] = Src::V(t);
      }
      have = true;
      break;
    case xenos::VertexFormat::k_32:
    case xenos::VertexFormat::k_32_32:
    case xenos::VertexFormat::k_32_32_32_32:
      for (uint32_t c = 0; c < 4; ++c) {
        if (!(ufc & (1u << c))) continue;
        uint16_t t = h_->Tmp();
        b.V1(a.is_signed ? Op::v_cvt_f32_i32 : Op::v_cvt_f32_u32, t,
             Src::V(words[c]));
        if (!a.is_integer) {
          if (a.is_signed) {
            if (a.signed_rf_mode ==
                xenos::SignedRepeatingFractionMode::kZeroClampMinusOne) {
              b.V2(Op::v_mul_f32, t, Src::F(1.0f / 2147483647.0f), Src::V(t));
            } else {
              b.V2(Op::v_mul_f32, t, Src::F(1.0f / 2147483647.5f), Src::V(t));
              b.V2(Op::v_add_f32, t, Src::V(t), Src::F(0.5f / 2147483647.5f));
            }
          } else {
            b.V2(Op::v_mul_f32, t, Src::F(1.0f / 4294967295.0f), Src::V(t));
          }
        }
        val[c] = Src::V(t);
      }
      have = true;
      break;
    case xenos::VertexFormat::k_32_FLOAT:
    case xenos::VertexFormat::k_32_32_FLOAT:
    case xenos::VertexFormat::k_32_32_32_32_FLOAT:
    case xenos::VertexFormat::k_32_32_32_FLOAT:
      for (uint32_t c = 0; c < 4; ++c)
        if (ufc & (1u << c)) val[c] = Src::V(words[c]);
      have = true;
      break;
    default:
      break;
  }
  if (packed) {
    for (uint32_t c = 0; c < 4; ++c) {
      if (!(ufc & (1u << c))) continue;
      uint16_t w = words[pwords[c]];
      uint16_t t = h_->Tmp();
      uint32_t off = uint32_t(offsets[c]), wid = uint32_t(widths[c]);
      if (a.is_signed) {
        if (off + wid == 32)
          b.V2(Op::v_ashrrev_i32, t, Src::U(off), Src::V(w));
        else
          b.V3(Op::v_bfe_i32, t, Src::V(w), Src::U(off), Src::U(wid));
        b.V1(Op::v_cvt_f32_i32, t, Src::V(t));
      } else if (wid == 8 && !(off & 7)) {
        static const Op kUb[4] = {Op::v_cvt_f32_ubyte0, Op::v_cvt_f32_ubyte1,
                                  Op::v_cvt_f32_ubyte2, Op::v_cvt_f32_ubyte3};
        b.V1(kUb[off >> 3], t, Src::V(w));
      } else {
        if (off + wid == 32)
          b.V2(Op::v_lshrrev_b32, t, Src::U(off), Src::V(w));
        else
          b.V3(Op::v_bfe_u32, t, Src::V(w), Src::U(off), Src::U(wid));
        b.V1(Op::v_cvt_f32_u32, t, Src::V(t));
      }
      if (!a.is_integer) {
        // Scale = translate-time constant (host CPU, RTE): double-rounding
        // through double is exact for a quotient.
        double inv;
        if (a.is_signed) {
          inv = double((uint32_t(1) << (wid - 1)) - 1);
          if (a.signed_rf_mode == xenos::SignedRepeatingFractionMode::kNoZero)
            inv = double(float(inv) + 0.5f);
        } else {
          inv = double((uint32_t(1) << wid) - 1);
        }
        float scale = float(1.0 / inv);
        b.V2(Op::v_mul_f32, t, Src::F(scale), Src::V(t));
        if (a.is_signed) {
          if (a.signed_rf_mode ==
              xenos::SignedRepeatingFractionMode::kZeroClampMinusOne)
            b.V2(Op::v_max_f32, t, Src::F(-1.0f), Src::V(t));
          else
            b.V2(Op::v_add_f32, t, Src::V(t), Src::F(0.5f * scale));
        }
      }
      val[c] = Src::V(t);
    }
    have = true;
  }
  if (have && a.exp_adjust) {
    float f = std::ldexp(1.0f, a.exp_adjust);
    for (uint32_t c = 0; c < 4; ++c) {
      if (!(ufc & (1u << c))) continue;
      uint16_t t = h_->Tmp();
      b.V2(Op::v_mul_f32, t, Src::F(f), val[c]);
      val[c] = Src::V(t);
    }
  }
  h_->Store(in.result, val);
}

// ====================================================================== W5
// ddx / ddy of c (coarse, ACO's DPP lowering): d = c - c[quad lane 0]
// (v_subrev_f32 quad_perm:[0,0,0,0]), gh = d[lane 1] * sh, gv = d[lane 2] * sv
// (v_mul_f32 quad_perm:[1,1,1,1] / [2,2,2,2]).
void FetchEmitter::Deriv(uint16_t c, uint16_t sh, uint16_t sv, uint16_t gh,
                         uint16_t gv) {
  Builder& b = h_->B();
  uint32_t mark = h_->TmpMark();
  uint16_t d = h_->Tmp();
  b.Dpp(Op::v_subrev_f32, d, Src::V(c), Src::V(c),
        dt::DppImm(dt::DppQuadPerm(0, 0, 0, 0), true, true));
  b.Dpp(Op::v_mul_f32, gh, Src::V(d), Src::V(sh),
        dt::DppImm(dt::DppQuadPerm(1, 1, 1, 1), true, true));
  b.Dpp(Op::v_mul_f32, gv, Src::V(d), Src::V(sv),
        dt::DppImm(dt::DppQuadPerm(2, 2, 2, 2), true, true));
  h_->TmpRelease(mark);
}

void FetchEmitter::TextureFetch(const ParsedTextureFetchInstruction& in) {
  Builder& b = h_->B();
  const uint16_t PV = regs_.persist_vgpr;
  if (!active_) {
    // A shader whose only fetches are setTexLOD / setGradient* (no
    // bindings, no results): the state is never read.
    switch (in.opcode) {
      case FO::kSetTextureLod: case FO::kSetTextureGradientsHorz:
      case FO::kSetTextureGradientsVert:
        return;
      default:
        h_->Fail("fetch emitter not set up");
        return;
    }
  }
  // setTexLOD / setGradientH / setGradientV (SPEC-FETCH 3.2).
  switch (in.opcode) {
    case FO::kSetTextureLod:
      h_->Predicate(in.is_predicated, in.predicate_condition);
      b.Mov(uint16_t(PV + kVLod), h_->Operand(in.operands[0], 0));
      return;
    case FO::kSetTextureGradientsHorz:
    case FO::kSetTextureGradientsVert: {
      h_->Predicate(in.is_predicated, in.predicate_condition);
      uint16_t g = uint16_t(PV + (in.opcode == FO::kSetTextureGradientsHorz ? kVGradH : kVGradV));
      Src s[3];
      for (uint32_t i = 0; i < 3; ++i) s[i] = h_->Operand(in.operands[0], i);
      // Parallel copy (an operand component may be another gradient VGPR).
      uint16_t t[3];
      for (uint32_t i = 0; i < 3; ++i) { t[i] = h_->Tmp(); b.Mov(t[i], s[i]); }
      for (uint32_t i = 0; i < 3; ++i) b.V1(Op::v_mov_b32, uint16_t(g + i), Src::V(t[i]));
      return;
    }
    default:
      break;
  }
  ++stats_.tfetch;
  h_->Predicate(in.is_predicated, in.predicate_condition);
  TextureFetchBody(in);
}

void FetchEmitter::TextureFetchBody(const ParsedTextureFetchInstruction& in) {
  Builder& b = h_->B();
  dt::Program& prog = h_->P();
  const uint16_t P = regs_.persist_sgpr, PV = regs_.persist_vgpr;
  const auto& at = in.attributes;
  uint32_t used = in.result.GetUsedResultComponents();
  uint32_t nonzero = in.GetNonZeroResultComponents();
  switch (in.opcode) {
    case FO::kGetTextureBorderColorFrac:
      if (!cfg_.border_color_frac || in.dimension == Dim::kCube) nonzero = 0;
      else { h_->Fail("getBCF (refused in v1)"); return; }
      break;
    case FO::kGetTextureWeights:
      nonzero &= ~uint32_t(0b1000);
      break;
    default:
      break;
  }
  Src zero4[4] = {Src::U(0), Src::U(0), Src::U(0), Src::U(0)};
  if (!nonzero) {
    // Edge quirk: no used component -> nothing stored at all.
    if (used) h_->Store(in.result, zero4);
    return;
  }
  if (cfg_.fine_derivatives) { h_->Fail("fine derivatives (refused)"); return; }
  S_ = h_->ScratchSgprs();
  Src val[4] = {Src::U(0), Src::U(0), Src::U(0), Src::U(0)};
  const size_t sec_start = prog.insts.size();

  // ---------------------------------------------------------- getGradients
  if (in.opcode == FO::kGetTextureGradients) {
    if (vs_) {  // no derivatives in a vertex shader (Edge: OpDPdx in VS is invalid)
      h_->Fail("getGradients in a vertex shader");
      return;
    }
    BeginWqm(true);
    Src x = VgprOf(h_->Operand(in.operands[0], 0));
    Src y = VgprOf(h_->Operand(in.operands[0], 1));
    for (uint32_t k = 0; k < 2; ++k) {
      uint16_t c = (k ? y : x).reg - reg::kVgpr0;
      uint16_t d = h_->Tmp();
      b.Dpp(Op::v_subrev_f32, d, Src::V(c), Src::V(c),
            dt::DppImm(dt::DppQuadPerm(0, 0, 0, 0), true, true));
      for (uint32_t j = 0; j < 2; ++j) {
        uint32_t comp = k * 2 + j;  // x: ddx(x), y: ddy(x), z: ddx(y), w: ddy(y)
        if (!(nonzero & (1u << comp))) continue;
        uint16_t r = h_->Tmp();
        b.Dpp(Op::v_mov_b32, r, Src::V(d), Src::V(d),
              dt::DppImm(j ? dt::DppQuadPerm(2, 2, 2, 2) : dt::DppQuadPerm(1, 1, 1, 1), true, true));
        val[comp] = Src::V(r);
      }
    }
    StoreFetch(in.result, val);
    return;
  }

  bool computed = at.use_computed_lod && (!vs_ || at.use_register_gradients);
  const bool is_lodq = in.opcode == FO::kGetTextureComputedLod;
  if (is_lodq && (!computed || at.use_register_gradients)) {
    // Edge: translation error, zeros (no bindings); helper lanes too, as
    // every other pixel-shader fetch result.
    BeginWqm(false);
    StoreFetch(in.result, zero4);
    return;
  }
  const bool is_tfetch = in.opcode == FO::kTextureFetch;
  const bool is_weights = in.opcode == FO::kGetTextureWeights;
  Dim cdim = in.dimension == Dim::k1D && in.operands[0].component_count > 1
                 ? Dim::k2D : in.dimension;
  if (cfg_.point_snap && in.CanSnapToTexelCenter(computed)) {
    h_->Fail("texture_point_snap (refused)");
    return;
  }
  bool use_lod_bias = computed && !at.use_register_gradients &&
                      (in.dimension == Dim::kCube || in.dimension == Dim::k3DOrStacked);
  if (in.dimension == Dim::kCube && computed && !use_lod_bias) {
    h_->Fail("cube with register gradients (not done)");
    return;
  }
  uint32_t fc = in.operands[1].storage_index;

  // ---- bindings (Edge's order: sampler, then 2D-array / cube u, s, then 3D)
  size_t smp_i = 0, img2_u = 0, img2_s = 0, img3_u = 0, img3_s = 0;
  if (!is_weights) {
    smp_i = FindOrAddSampler(fc, at.mag_filter, at.min_filter,
                             is_lodq ? xenos::TextureFilter::kLinear : at.mip_filter,
                             computed ? at.aniso_filter : xenos::AnisoFilter::kDisabled);
    Dim d2 = in.dimension == Dim::k3DOrStacked ? Dim::k2D : in.dimension;
    img2_u = FindOrAddTexture(fc, d2, false);
    img2_s = FindOrAddTexture(fc, d2, true);
    if (in.dimension == Dim::k3DOrStacked) {
      img3_u = FindOrAddTexture(fc, Dim::k3DOrStacked, false);
      img3_s = FindOrAddTexture(fc, Dim::k3DOrStacked, true);
    }
  }

  // ---- offsets (translate-time, host CPU float math as Edge)
  float offv[3] = {0, 0, 0};
  if (!is_lodq) {
    const float ro = kTextureCoordEpsilon;  // point_snap refused above
    switch (cdim) {
      case Dim::k1D:
        offv[0] = at.offset_x + ro;
        if (is_weights) offv[0] -= 0.5f;
        break;
      case Dim::k2D:
        offv[0] = at.offset_x + ro;
        offv[1] = at.offset_y + ro;
        if (is_weights) { offv[0] -= 0.5f; offv[1] -= 0.5f; }
        break;
      case Dim::k3DOrStacked:
        offv[0] = at.offset_x + ro;
        offv[1] = at.offset_y + ro;
        offv[2] = at.offset_z + ro;
        if (is_weights) { offv[0] -= 0.5f; offv[1] -= 0.5f; offv[2] -= 0.5f; }
        break;
      case Dim::kCube:
        offv[0] = at.offset_x + ro;
        offv[1] = at.offset_y + ro;
        if (is_weights) { offv[0] -= 0.5f; offv[1] -= 0.5f; }
        else offv[2] = at.offset_z;
        break;
    }
  }
  uint32_t off_nz = 0;
  for (uint32_t i = 0; i < 3; ++i) if (offv[i] != 0.0f) off_nz |= 1u << i;

  uint32_t size_needed = 0;
  bool d3_needed = false;
  if (is_weights) {
    if (!at.unnormalized_coordinates) {
      switch (cdim) {
        case Dim::k1D: size_needed |= 1; break;
        case Dim::k2D: case Dim::kCube: size_needed |= nonzero & 3; break;
        case Dim::k3DOrStacked: size_needed |= nonzero & 7; break;
      }
    }
  } else {
    size_needed |= off_nz;
    switch (cdim) {
      case Dim::k1D: size_needed |= 1; break;
      case Dim::k2D:
        if (in.dimension == Dim::k1D || at.unnormalized_coordinates) size_needed |= 3;
        break;
      case Dim::k3DOrStacked:
        d3_needed = true;
        size_needed |= at.unnormalized_coordinates ? 7 : 4;
        break;
      case Dim::kCube:
        if (at.unnormalized_coordinates) size_needed |= 3;
        size_needed &= 3;
        break;
    }
  }
  if (in.dimension == Dim::k3DOrStacked && size_needed) d3_needed = true;
  // Stacked layer filtering decided per lane: not done.
  bool vmag_fc = at.vol_mag_filter == xenos::TextureFilter::kUseFetchConst;
  bool vmin_fc = at.vol_min_filter == xenos::TextureFilter::kUseFetchConst;
  bool vmag_lin = at.vol_mag_filter == xenos::TextureFilter::kLinear;
  bool vmin_lin = at.vol_min_filter == xenos::TextureFilter::kLinear;
  if (is_tfetch && in.dimension == Dim::k3DOrStacked && computed && !use_lod_bias &&
      (vmag_fc || vmin_fc || vmag_lin != vmin_lin)) {
    h_->Fail("stacked layer filter from gradients (not done)");
    return;
  }

  // ---- WQM (PS): derivatives of our own (DPP) or implicit-LOD samples /
  // LOD queries. 1D fetches ignore register gradients (always derivatives).
  bool dpp_derivs = is_tfetch && computed && !use_lod_bias &&
                    (!at.use_register_gradients || cdim == Dim::k1D);
  if (dpp_derivs && vs_) { h_->Fail("derivatives in a vertex shader"); return; }
  BeginWqm(dpp_derivs || use_lod_bias || is_lodq);

  // ---- scalar loads: fetch constant words 2..5, signs, scale bits, resolved
  const uint16_t W2 = uint16_t(S_ + kW2), W3 = uint16_t(S_ + kW2 + 1),
                 W4 = uint16_t(S_ + kW2 + 2), W5 = uint16_t(S_ + kW2 + 3);
  const uint16_t SIG = uint16_t(S_ + kSigns), BITS = uint16_t(S_ + kBits),
                 D3 = uint16_t(S_ + kD3), SSG = uint16_t(S_ + kSS),
                 MASK = uint16_t(S_ + kMask);
  b.Smem(Op::s_buffer_load_dwordx4, W2, uint16_t(P + kPFetch), fc * 24 + 8);
  bool resolved_used = cfg_.scaled_texture_offsets && (cfg_.scale_x > 1 || cfg_.scale_y > 1);
  uint16_t RES = uint16_t(S_ + 0);  // phase A temp
  if (is_tfetch || is_lodq) {
    b.Smem(Op::s_buffer_load_dword, SIG, uint16_t(P + kPSys),
           SysOffsetSwizzledSigns() + (fc >> 2) * 4);
  }
  if (is_tfetch) {
    b.Smem(Op::s_buffer_load_dword, BITS, uint16_t(P + kPSys),
           SysOffsetIntegerScaleBits() + fc * 4);
  }
  if (resolved_used && size_needed)
    b.Smem(Op::s_buffer_load_dword, RES, uint16_t(P + kPSys), SysOffsetTexturesResolved());

  // ---- data dimension, sizes (uniform; SALU) -> float sizes (VGPR)
  if (d3_needed) {
    b.S2(Op::s_bfe_u32, D3, Src::S(W5), Src::U((2u << 16) | 9));
    b.SC(Op::s_cmp_eq_u32, Src::S(D3), Src::U(uint32_t(xenos::DataDimension::k3D)));
    b.S2(Op::s_cselect_b32, D3, Src::U(1), Src::U(0));
  }
  uint16_t sizef[3] = {0, 0, 0}, rcp[3] = {0, 0, 0};
  bool have_rcp[3] = {false, false, false};
  // 1D: the 24-bit width - 1 (wide remap) stays in W1D; IS1D = data is 1D.
  const uint16_t W1D = uint16_t(S_ + 7), IS1D = uint16_t(S_ + 9);
  bool have_1d_width = false;
  if (size_needed && in.dimension == Dim::k1D) {
    b.S2(Op::s_bfe_u32, W1D, Src::S(W2), Src::U((24u << 16) | 0));
    b.S2(Op::s_bfe_u32, IS1D, Src::S(W5), Src::U((2u << 16) | 9));
    b.SC(Op::s_cmp_eq_u32, Src::S(IS1D), Src::U(uint32_t(xenos::DataDimension::k1D)));
    b.S2(Op::s_cselect_b32, IS1D, Src::U(1), Src::U(0));
    have_1d_width = cdim == Dim::k2D || (size_needed & 1);
  }
  {
    const uint16_t t0 = uint16_t(S_ + 1), t1 = uint16_t(S_ + 2), lvl = uint16_t(S_ + 3),
                   mx = uint16_t(S_ + 4);
    bool mip_grid = is_tfetch && in.dimension == Dim::k2D && at.unnormalized_coordinates;
    if (mip_grid && size_needed) {
      b.S2(Op::s_bfe_u32, lvl, Src::S(W4), Src::U((4u << 16) | 2));
      b.S2(Op::s_bfe_u32, mx, Src::S(W4), Src::U((4u << 16) | 6));
    }
    for (uint32_t i = 0; i < 3; ++i) {
      if (!(size_needed & (1u << i))) continue;
      auto bfe = [&](uint16_t d, uint32_t off, uint32_t w) {
        b.S2(Op::s_bfe_u32, d, Src::S(W2), Src::U((w << 16) | off));
      };
      switch (cdim) {
        case Dim::k1D:
          b.S1(Op::s_mov_b32, t0, Src::S(W1D));
          break;
        case Dim::k2D: case Dim::kCube:
          bfe(t0, i ? 13 : 0, 13);
          if (in.dimension == Dim::k1D) {
            // Promoted 1D (xy source): 1D data -> width from 24 bits, height 1.
            b.SC(Op::s_cmp_lg_u32, Src::S(IS1D), Src::U(0));
            b.S2(Op::s_cselect_b32, t0, i ? Src::U(0) : Src::S(W1D), Src::S(t0));
          }
          break;
        case Dim::k3DOrStacked: {
          static const uint32_t o3[3] = {0, 11, 22}, w3[3] = {11, 11, 10};
          static const uint32_t os[3] = {0, 13, 26}, ws[3] = {13, 13, 6};
          bfe(t0, o3[i], w3[i]);
          bfe(t1, os[i], ws[i]);
          b.SC(Op::s_cmp_lg_u32, Src::S(D3), Src::U(0));
          b.S2(Op::s_cselect_b32, t0, Src::S(t0), Src::S(t1));
          break;
        }
        default:
          break;
      }
      b.S2(Op::s_add_u32, t0, Src::S(t0), Src::U(1));
      if (mip_grid) {
        // HZB mip grid: size = max(size >> level, 1) if min level == max level.
        b.S2(Op::s_lshr_b32, t1, Src::S(t0), Src::S(lvl));
        b.S2(Op::s_max_u32, t1, Src::S(t1), Src::U(1));
        b.SC(Op::s_cmp_eq_u32, Src::S(lvl), Src::S(mx));
        b.S2(Op::s_cselect_b32, t0, Src::S(t1), Src::S(t0));
      }
      uint32_t sc = i == 0 ? cfg_.scale_x : (i == 1 ? cfg_.scale_y : 1);
      if (resolved_used && i < 2 && sc > 1) {
        // size * scale (exact: < 2^16) if the texture is a scaled resolve.
        b.S2(Op::s_mul_i32, t1, Src::S(t0), Src::U(sc));
        b.SC(Op::s_bitcmp1_b32, Src::S(RES), Src::U(fc));
        b.S2(Op::s_cselect_b32, t0, Src::S(t1), Src::S(t0));
      }
      sizef[i] = h_->Tmp();
      b.V1(Op::v_cvt_f32_u32, sizef[i], Src::S(t0));
    }
  }
  // The float size itself is only read again by the stacked z (and by
  // getWeights, which returns before any division): elsewhere the
  // reciprocal replaces it in place.
  bool keep_size2 = in.dimension == Dim::k3DOrStacked && !at.unnormalized_coordinates;
  auto Rcp = [&](uint32_t i) -> uint16_t {
    if (!have_rcp[i]) {
      rcp[i] = (i == 2 && keep_size2) ? h_->Tmp() : sizef[i];
      b.V1(Op::v_rcp_f32, rcp[i], Src::V(sizef[i]));
      have_rcp[i] = true;
    }
    return rcp[i];
  };

  // ---- getWeights (SPEC-FETCH 3.7): fract(c (* size) (+ off)), no texture
  if (is_weights) {
    for (uint32_t i = 0; i < 3; ++i) {
      if (!(nonzero & (1u << i))) continue;
      Src c = h_->Operand(in.operands[0], i);
      uint16_t t = h_->Tmp();
      Src r = c;
      if (!at.unnormalized_coordinates) {
        b.V2(Op::v_mul_f32, t, r, Src::V(sizef[i]));
        r = Src::V(t);
      }
      if (offv[i] != 0.0f) {
        b.V2(Op::v_add_f32, t, r, Src::F(offv[i]));
        r = Src::V(t);
      }
      b.V1(Op::v_fract_f32, t, r);
      val[i] = Src::V(t);
    }
    StoreFetch(in.result, val);
    return;
  }

  // ---- signs (SALU): SSG = signed-component bits (2c) of nonzero components
  uint32_t nzm = 0;
  for (uint32_t c = 0; c < 4; ++c) if (nonzero & (1u << c)) nzm |= 1u << (2 * c);
  b.S2(Op::s_bfe_u32, SIG, Src::S(SIG), Src::U((8u << 16) | (8 * (fc & 3))));
  b.S2(Op::s_lshr_b32, SSG, Src::S(SIG), Src::U(1));
  b.S2(Op::s_andn2_b32, SSG, Src::S(SIG), Src::S(SSG));
  b.S2(Op::s_and_b32, SSG, Src::S(SSG), Src::U(nzm));

  bool is3dim = in.dimension == Dim::k3DOrStacked;
  // ---- sample address layout
  // kind: Lod (image_sample_l: coords, lod), Bias (image_sample_b: bias,
  // coords), Grad (image_sample_d: dx..., dy..., coords).
  enum { kLod, kBias, kGrad } kind = use_lod_bias ? kBias : (computed ? kGrad : kLod);
  // Non-3D tfetch: one address block, filled in place (no copies before the
  // MIMG): [bias] [dx.x dx.y dy.x dy.y] x y layer|face [lod].
  uint16_t A = 0;
  int a_c = -1, a_l = -1;
  if (is_tfetch && !is3dim) {
    uint32_t n = (kind == kGrad ? 4 : 0) + 3 + (kind != kGrad ? 1 : 0);
    A = TmpN(n);
    a_c = kind == kBias ? 1 : (kind == kGrad ? 4 : 0);
    a_l = kind == kBias ? 0 : (kind == kLod ? 3 : -1);
  }

  // ---- LOD (TextureFetchLod): sext(w4, 12, 10) / 32 (+ reg LOD) (+ bias)
  const uint16_t t0 = uint16_t(S_ + 5), t1 = uint16_t(S_ + 6);
  uint16_t lod = a_l >= 0 ? uint16_t(A + a_l) : h_->Tmp();
  if (!is_lodq) {
  b.S2(Op::s_bfe_i32, t0, Src::S(W4), Src::U((10u << 16) | 12));
  b.V1(Op::v_cvt_f32_i32, lod, Src::S(t0));
  b.V2(Op::v_mul_f32, lod, Src::F(1.0f / 32.0f), Src::V(lod));
  if (at.use_register_lod)
    b.V2(Op::v_add_f32, lod, Src::V(uint16_t(PV + kVLod)), Src::V(lod));
  if (at.lod_bias != 0.0f) b.V2(Op::v_add_f32, lod, Src::V(lod), Src::F(at.lod_bias));
  if (use_lod_bias) {
    b.S2(Op::s_bfe_i32, t0, Src::S(W4), Src::U((5u << 16) | 22));
    b.S2(Op::s_bfe_i32, t1, Src::S(W4), Src::U((5u << 16) | 27));
    b.S2(Op::s_max_i32, t0, Src::S(t0), Src::S(t1));
    uint16_t t = h_->Tmp();
    b.V1(Op::v_cvt_f32_i32, t, Src::S(t0));
    b.V2(Op::v_add_f32, lod, Src::V(lod), Src::V(t));
  }
  }

  // ---- descriptors (issued now, consumed by the samples)
  LoadSampler(uint16_t(S_ + kSmp), smp_i);
  uint32_t ng2 = kind == kGrad ? 4 : 0, ng3 = kind == kGrad ? 6 : 0;
  uint32_t pre = kind == kBias ? 1 : 0, post = kind == kLod ? 1 : 0;

  size_t sec = prog.insts.size();
  auto section = [&](uint32_t& acc) {
    acc += uint32_t(prog.insts.size() - sec);
    sec = prog.insts.size();
  };
  stats_.i_setup += uint32_t(sec - sec_start);
  // ---- coordinates (SPEC-FETCH 3.8)
  uint16_t co[3] = {0, 0, 0};
  uint32_t ncoord = xenos::GetFetchOpDimensionComponentCount(cdim);
  for (uint32_t i = 0; i < ncoord; ++i) {
    // x / y straight into the address block; the cube face (z) is an input
    // of the direction only.
    co[i] = (A && i < 2) ? uint16_t(A + a_c + i) : h_->Tmp();
    b.Mov(co[i], h_->Operand(in.operands[0], i));
  }
  if (cdim == Dim::k1D) {  // y of the 2D-array sample (wide remap row)
    co[1] = A ? uint16_t(A + a_c + 1) : h_->Tmp();
    b.V1(Op::v_mov_b32, co[1], Src::U(0));
  }
  if (A && in.dimension != Dim::kCube)  // 2D array layer 0
    b.V1(Op::v_mov_b32, uint16_t(A + a_c + 2), Src::U(0));
  uint16_t x_orig = co[0];
  if (in.dimension == Dim::k1D && have_1d_width) {
    x_orig = h_->Tmp();
    b.V1(Op::v_mov_b32, x_orig, Src::V(co[0]));
  }
  // Uniform "resolved" lane mask.
  bool res_mask = false;
  for (uint32_t i = 0; i <= uint32_t(cdim != Dim::k1D); ++i) {
    if (at.unnormalized_coordinates) {
      uint32_t sc = i ? cfg_.scale_y : cfg_.scale_x;
      if (resolved_used && sc > 1) {
        if (!res_mask) {
          b.SC(Op::s_bitcmp1_b32, Src::S(RES), Src::U(fc));
          UniformMask(MASK);
          res_mask = true;
        }
        uint16_t t = h_->Tmp();
        b.V2(Op::v_mul_f32, t, Src::V(co[i]), Src::F(float(sc)));
        b.Cnd(co[i], Src::V(co[i]), Src::V(t), MASK);
      }
      if (offv[i] != 0.0f) b.V2(Op::v_add_f32, co[i], Src::V(co[i]), Src::F(offv[i]));
      b.V2(Op::v_mul_f32, co[i], Src::V(co[i]), Src::V(Rcp(i)));
    } else if (offv[i] != 0.0f) {
      uint16_t k = h_->Tmp();
      b.V2(Op::v_mul_f32, k, Src::F(offv[i]), Src::V(Rcp(i)));
      b.V2(Op::v_add_f32, co[i], Src::V(co[i]), Src::V(k));
    }
  }
  // Wide 1D (1D data, width > 8192): x / y in the 8192-wide row grid.
  if (in.dimension == Dim::k1D && have_1d_width) {
    int32_t skip = prog.NewLabel();
    const uint16_t cnd = uint16_t(S_ + 10);
    b.SC(Op::s_cmp_gt_u32, Src::S(W1D), Src::U(xenos::kTexture2DCubeMaxWidthHeight - 1));
    b.S2(Op::s_cselect_b32, cnd, Src::S(IS1D), Src::U(0));
    b.SC(Op::s_cmp_lg_u32, Src::S(cnd), Src::U(0));
    b.Branch(Op::s_cbranch_scc0, skip);
    uint32_t mark = h_->TmpMark();
    uint16_t ow = h_->Tmp(), rows = h_->Tmp(), lx = h_->Tmp(), row = h_->Tmp();
    const float rw = float(xenos::kTexture2DCubeMaxWidthHeight);
    const float irw = 1.0f / rw;  // rcp of a power of two: exact
    b.S2(Op::s_add_u32, cnd, Src::S(W1D), Src::U(1));
    b.V1(Op::v_cvt_f32_u32, ow, Src::S(cnd));
    // rows = min(ceil(ow / 8192), 128)
    b.V2(Op::v_mul_f32, rows, Src::V(ow), Src::F(irw));
    b.V1(Op::v_ceil_f32, rows, Src::V(rows));
    b.V2(Op::v_min_f32, rows, Src::V(rows), Src::F(float(xenos::kTexture1DWideMaxRows)));
    Src lxs = Src::V(x_orig);
    if (!at.unnormalized_coordinates) {
      b.V2(Op::v_mul_f32, lx, lxs, Src::V(ow));
      lxs = Src::V(lx);
    }
    if (offv[0] != 0.0f) {
      b.V2(Op::v_add_f32, lx, lxs, Src::F(offv[0]));
      lxs = Src::V(lx);
    }
    // row = floor(lx / 8192); x = (lx - row * 8192) / 8192;
    // y = (row + 0.5) / rows.
    b.V2(Op::v_mul_f32, row, lxs, Src::F(irw));
    b.V1(Op::v_floor_f32, row, Src::V(row));
    b.V2(Op::v_mul_f32, ow, Src::V(row), Src::F(rw));
    b.V2(Op::v_sub_f32, ow, lxs, Src::V(ow));
    b.V2(Op::v_mul_f32, co[0], Src::V(ow), Src::F(irw));
    b.V2(Op::v_add_f32, row, Src::V(row), Src::F(0.5f));
    b.V1(Op::v_rcp_f32, rows, Src::V(rows));
    b.V2(Op::v_mul_f32, co[1], Src::V(row), Src::V(rows));
    h_->TmpRelease(mark);
    prog.Bind(skip);
  }
  // Cube: SC / TC 1..2 -> -1..1, face = clamp(z (+ off), 0, 5), direction.
  if (in.dimension == Dim::kCube) {
    for (uint32_t i = 0; i < 2; ++i)
      b.V3(Op::v_fma_f32, co[i], Src::V(co[i]), Src::F(2.0f), Src::F(-3.0f));
    // The hardware coordinates (ACO's lowering, below) stay; the direction
    // temps are released.
    uint16_t cs, ct, cid;
    if (A) {
      cs = uint16_t(A + a_c); ct = uint16_t(A + a_c + 1); cid = uint16_t(A + a_c + 2);
    } else {
      cs = h_->Tmp(); ct = h_->Tmp(); cid = h_->Tmp();
    }
    uint32_t cmark = h_->TmpMark();
    uint16_t f = h_->Tmp();
    Src face = Src::V(co[2]);
    if (offv[2] != 0.0f) {
      b.V2(Op::v_add_f32, f, face, Src::F(offv[2]));
      face = Src::V(f);
    }
    b.V2(Op::v_max_f32, f, face, Src::U(0));
    b.V2(Op::v_min_f32, f, Src::V(f), Src::F(5.0f));
    b.V1(Op::v_cvt_u32_f32, f, Src::V(f));
    uint16_t ax = h_->Tmp();
    b.V2(Op::v_lshrrev_b32, ax, Src::U(1), Src::V(f));
    b.V2(Op::v_and_b32, f, Src::U(1), Src::V(f));
    const uint16_t mneg = uint16_t(S_ + 8), ma0 = uint16_t(S_ + 10), ma1 = uint16_t(S_ + 12);
    b.Cmp(Op::v_cmp_ne_u32, mneg, Src::V(f), Src::U(0));
    b.Cmp(Op::v_cmp_eq_u32, ma0, Src::V(ax), Src::U(0));
    b.Cmp(Op::v_cmp_eq_u32, ma1, Src::V(ax), Src::U(1));
    uint16_t sg = h_->Tmp();
    b.Cnd(sg, Src::F(1.0f), Src::F(-1.0f), mneg);
    Src sc = Src::V(co[0]), tc = Src::V(co[1]);
    uint16_t x = h_->Tmp(), y = h_->Tmp(), z = h_->Tmp(), t = h_->Tmp();
    // x = a0 ? sign : (a1 ? sc : (neg ? -sc : sc))
    b.Cnd(t, sc, sc.Neg(), mneg);
    b.Cnd(t, Src::V(t), sc, ma1);
    b.Cnd(x, Src::V(t), Src::V(sg), ma0);
    // y = a0 ? -tc : (a1 ? sign : -tc)
    b.Cnd(t, tc.Neg(), Src::V(sg), ma1);
    b.Cnd(y, Src::V(t), tc.Neg(), ma0);
    // z = a0 ? (neg ? sc : -sc) : (a1 ? (neg ? -tc : tc) : sign)
    b.Cnd(t, tc, tc.Neg(), mneg);
    b.Cnd(t, Src::V(sg), Src::V(t), ma1);
    uint16_t z0 = h_->Tmp();
    b.Cnd(z0, sc.Neg(), sc, mneg);
    b.Cnd(z, Src::V(t), Src::V(z0), ma0);
    // ACO's cube lowering: v_cube* + rcp(|ma|) + fma(sc, rcp, 1.5).
    uint16_t ma = h_->Tmp();
    b.V3(Op::v_cubema_f32, ma, Src::V(x), Src::V(y), Src::V(z));
    b.V3(Op::v_cubesc_f32, cs, Src::V(x), Src::V(y), Src::V(z));
    b.V3(Op::v_cubetc_f32, ct, Src::V(x), Src::V(y), Src::V(z));
    b.V3(Op::v_cubeid_f32, cid, Src::V(x), Src::V(y), Src::V(z));
    b.V1(Op::v_rcp_f32, ma, Src::V(ma).Abs());
    b.V3(Op::v_fma_f32, cs, Src::V(cs), Src::V(ma), Src::F(1.5f));
    b.V3(Op::v_fma_f32, ct, Src::V(ct), Src::V(ma), Src::F(1.5f));
    h_->TmpRelease(cmark);
    co[0] = cs; co[1] = ct; co[2] = cid;
  }

  // ---- 3D / stacked z (uniform data_is_3d: both forms, select)
  uint16_t z3 = 0, zs = 0;
  if (is3dim) {
    if (at.unnormalized_coordinates) {
      // z + off; 3D: / size (stacked: the layer as is).
      if (offv[2] != 0.0f) b.V2(Op::v_add_f32, co[2], Src::V(co[2]), Src::F(offv[2]));
      zs = co[2];
      z3 = h_->Tmp();
      b.V2(Op::v_mul_f32, z3, Src::V(co[2]), Src::V(Rcp(2)));
    } else {
      // stacked: clamp(z * size (+ off), 0, size - 1); 3D: z + off / size
      // (only with an offset).
      uint16_t r2 = offv[2] != 0.0f ? Rcp(2) : 0;
      uint32_t mark = h_->TmpMark();
      zs = h_->Tmp();
      uint16_t sm1 = h_->Tmp();
      b.V2(Op::v_mul_f32, zs, Src::V(co[2]), Src::V(sizef[2]));
      if (offv[2] != 0.0f) b.V2(Op::v_add_f32, zs, Src::V(zs), Src::F(offv[2]));
      b.V2(Op::v_add_f32, sm1, Src::F(-1.0f), Src::V(sizef[2]));
      b.V2(Op::v_max_f32, zs, Src::V(zs), Src::U(0));
      b.V2(Op::v_min_f32, zs, Src::V(zs), Src::V(sm1));
      if (offv[2] != 0.0f) {
        b.V2(Op::v_mul_f32, sm1, Src::F(offv[2]), Src::V(r2));
        b.V2(Op::v_add_f32, co[2], Src::V(co[2]), Src::V(sm1));
      }
      h_->TmpRelease(mark + 1);
      z3 = co[2];
    }
  }

  // ---- getCompTexLOD (SPEC-FETCH 3.9): image_get_lod dmask:y on the signed
  // view if all four signs are signed (0x55), else the unsigned one.
  if (is_lodq) {
    uint16_t res = h_->Tmp();
    int32_t ls = prog.NewLabel(), le = prog.NewLabel();
    auto lodq = [&](bool sgn) {
      uint16_t img = uint16_t(S_ + kImgU);
      Src addr[3];
      uint32_t na = 0, dim = 5;
      size_t bind = sgn ? img2_s : img2_u;
      addr[na++] = Src::V(co[0]);
      addr[na++] = Src::V(co[1]);
      if (in.dimension == Dim::kCube) { addr[na++] = Src::V(co[2]); dim = 3; }
      auto emit = [&](uint32_t n, uint32_t d, size_t bi) {
        LoadImage(img, bi);
        uint32_t mark = h_->TmpMark();
        uint16_t a = TmpN(n);
        for (uint32_t k = 0; k < n; ++k) b.Mov(uint16_t(a + k), addr[k]);
        dt::Inst& mi = b.Mimg(Op::image_get_lod, res, a, img, uint16_t(S_ + kSmp), 0x2, uint8_t(d));
        mi.imm = n;
        ++stats_.samples;
        h_->TmpRelease(mark);
      };
      if (is3dim) {
        int32_t l2 = prog.NewLabel(), l3 = prog.NewLabel();
        b.SC(Op::s_cmp_lg_u32, Src::S(D3), Src::U(0));
        b.Branch(Op::s_cbranch_scc0, l2);
        addr[2] = Src::V(z3);
        emit(3, 2, sgn ? img3_s : img3_u);
        b.Branch(Op::s_branch, l3);
        prog.Bind(l2);
        emit(2, 5, bind);
        prog.Bind(l3);
      } else {
        emit(na, dim, bind);
      }
    };
    b.SC(Op::s_cmp_eq_u32, Src::S(SIG), Src::U(0x55));
    b.Branch(Op::s_cbranch_scc1, ls);
    lodq(false);
    b.Branch(Op::s_branch, le);
    prog.Bind(ls);
    lodq(true);
    prog.Bind(le);
    val[0] = Src::V(res);
    StoreFetch(in.result, val);
    return;
  }

  // ---- gradients (SPEC-FETCH 3.10.5)
  uint16_t gh[3] = {0, 0, 0}, gv[3] = {0, 0, 0};
  uint32_t ngrad = 0;
  if (kind == kGrad) {
    uint16_t sh = h_->Tmp(), sv = h_->Tmp();
    b.S2(Op::s_bfe_i32, t0, Src::S(W4), Src::U((5u << 16) | 22));
    b.S2(Op::s_bfe_i32, t1, Src::S(W4), Src::U((5u << 16) | 27));
    b.V1(Op::v_cvt_f32_i32, sh, Src::S(t0));
    b.V1(Op::v_cvt_f32_i32, sv, Src::S(t1));
    b.V2(Op::v_add_f32, sh, Src::V(lod), Src::V(sh));
    b.V2(Op::v_add_f32, sv, Src::V(lod), Src::V(sv));
    b.V1(Op::v_exp_f32, sh, Src::V(sh));
    b.V1(Op::v_exp_f32, sv, Src::V(sv));
    ngrad = is3dim ? 3 : 2;
    for (uint32_t i = 0; i < ngrad; ++i) {
      gh[i] = A ? uint16_t(A + i) : h_->Tmp();
      gv[i] = A ? uint16_t(A + 2 + i) : h_->Tmp();
    }
    if (cdim == Dim::k1D) {
      // 1D: always the derivatives (register gradients ignored), y too.
      for (uint32_t i = 0; i < 2; ++i) Deriv(co[i], sh, sv, gh[i], gv[i]);
    } else if (cdim == Dim::k2D) {
      if (at.use_register_gradients) {
        for (uint32_t i = 0; i < 2; ++i) {
          // Edge quirk (2D only): h from gradients_v_, v from gradients_h_.
          Src rh = Src::V(uint16_t(PV + kVGradV + i)), rv = Src::V(uint16_t(PV + kVGradH + i));
          if (at.unnormalized_coordinates) {
            b.V2(Op::v_mul_f32, gh[i], rh, Src::V(Rcp(i)));
            b.V2(Op::v_mul_f32, gv[i], rv, Src::V(Rcp(i)));
            rh = Src::V(gh[i]);
            rv = Src::V(gv[i]);
          }
          b.V2(Op::v_mul_f32, gh[i], rh, Src::V(sh));
          b.V2(Op::v_mul_f32, gv[i], rv, Src::V(sv));
        }
      } else {
        for (uint32_t i = 0; i < 2; ++i) Deriv(co[i], sh, sv, gh[i], gv[i]);
      }
    } else if (is3dim) {
      // Register gradients only (auto LOD takes the bias path): h -> h.
      // The z gradient uses the 3D form (divided by the 3D or stacked size).
      for (uint32_t i = 0; i < 3; ++i) {
        Src rh = Src::V(uint16_t(PV + kVGradH + i)), rv = Src::V(uint16_t(PV + kVGradV + i));
        if (at.unnormalized_coordinates) {
          b.V2(Op::v_mul_f32, gh[i], rh, Src::V(Rcp(i)));
          b.V2(Op::v_mul_f32, gv[i], rv, Src::V(Rcp(i)));
          rh = Src::V(gh[i]);
          rv = Src::V(gv[i]);
        }
        b.V2(Op::v_mul_f32, gh[i], rh, Src::V(sh));
        b.V2(Op::v_mul_f32, gv[i], rv, Src::V(sv));
      }
    }
  }

  section(stats_.i_coord);
  // ---- signs: any_unsigned (SSG != nzm), any_signed (SSG != 0)
  uint32_t dmask = nonzero & 0xF;
  uint32_t nres = Popc(dmask);
  uint16_t ru = TmpN(nres), rs = TmpN(nres);
  auto comp_of = [&](uint16_t base, uint32_t c) {
    return uint16_t(base + Popc(dmask & ((1u << c) - 1)));
  };
  auto sample = [&](Op op, uint32_t dim, uint16_t img, uint16_t dst,
                    const Src* addr, uint32_t na) {
    uint32_t mark = h_->TmpMark();
    bool in_place = true;
    for (uint32_t k = 0; k < na; ++k)
      in_place &= addr[k].IsVgpr() && !addr[k].HasMods() &&
                  addr[k].reg == uint16_t(addr[0].reg + k);
    uint16_t a;
    if (in_place) {
      a = uint16_t(addr[0].reg - dt::reg::kVgpr0);
    } else {
      a = TmpN(na);
      for (uint32_t k = 0; k < na; ++k) b.Mov(uint16_t(a + k), addr[k]);
    }
    dt::Inst& mi = b.Mimg(op, dst, a, img, uint16_t(S_ + kSmp), uint8_t(dmask), uint8_t(dim));
    mi.imm = na;
    ++stats_.samples;
    h_->TmpRelease(mark);
  };
  // One view's sample(s) for the current data dimension.
  auto emit_view = [&](bool sgn, bool d3path, uint16_t dst) {
    uint16_t img = uint16_t(S_ + (sgn ? kImgS : kImgU));
    Src addr[12];
    uint32_t na = 0;
    if (kind == kBias) addr[na++] = Src::V(lod);
    if (in.dimension == Dim::kCube) {
      addr[na++] = Src::V(co[0]);
      addr[na++] = Src::V(co[1]);
      addr[na++] = Src::V(co[2]);
      if (kind == kLod) addr[na++] = Src::V(lod);
      LoadImage(img, sgn ? img2_s : img2_u);
      sample(kind == kBias ? Op::image_sample_b : Op::image_sample_l, 3, img, dst, addr, na);
      return;
    }
    if (is3dim && d3path) {
      if (kind == kGrad)
        for (uint32_t i = 0; i < 3; ++i) addr[na++] = Src::V(gh[i]);
      if (kind == kGrad)
        for (uint32_t i = 0; i < 3; ++i) addr[na++] = Src::V(gv[i]);
      addr[na++] = Src::V(co[0]);
      addr[na++] = Src::V(co[1]);
      addr[na++] = Src::V(z3);
      if (kind == kLod) addr[na++] = Src::V(lod);
      LoadImage(img, sgn ? img3_s : img3_u);
      Op op = kind == kBias ? Op::image_sample_b : (kind == kGrad ? Op::image_sample_d : Op::image_sample_l);
      sample(op, 2, img, dst, addr, na);
      return;
    }
    if (kind == kGrad) { addr[na++] = Src::V(gh[0]); addr[na++] = Src::V(gh[1]); }
    if (kind == kGrad) { addr[na++] = Src::V(gv[0]); addr[na++] = Src::V(gv[1]); }
    addr[na++] = Src::V(co[0]);
    addr[na++] = Src::V(co[1]);
    addr[na++] = A ? Src::V(uint16_t(A + a_c + 2)) : Src::U(0);  // layer (stacked: below)
    if (kind == kLod) addr[na++] = Src::V(lod);
    LoadImage(img, sgn ? img2_s : img2_u);
    Op op = kind == kBias ? Op::image_sample_b : (kind == kGrad ? Op::image_sample_d : Op::image_sample_l);
    if (!is3dim) {
      sample(op, 5, img, dst, addr, na);
      return;
    }
    // Stacked: layer = z (- 0.5 if the layer filter is linear), samples at
    // floor(layer) (and floor + 1, lerp by fract(layer)).
    (void)pre; (void)post; (void)ng2; (void)ng3;
    uint32_t li = na - (kind == kLod ? 2 : 1);
    uint32_t mark = h_->TmpMark();
    uint16_t layer = h_->Tmp(), l0 = h_->Tmp();
    bool dyn_r = vmag_fc;  // runtime (w4 bit 0), else translate-time vmag_lin
    bool any_lin = dyn_r || vmag_lin;
    if (dyn_r) {
      b.V2(Op::v_add_f32, layer, Src::F(-0.5f), Src::V(zs));
      b.SC(Op::s_bitcmp1_b32, Src::S(W4), Src::U(0));
      UniformMask(MASK);
      b.Cnd(layer, Src::V(zs), Src::V(layer), MASK);
    } else if (vmag_lin) {
      b.V2(Op::v_add_f32, layer, Src::F(-0.5f), Src::V(zs));
    } else {
      b.V1(Op::v_mov_b32, layer, Src::V(zs));
    }
    b.V1(Op::v_floor_f32, l0, Src::V(layer));
    addr[li] = Src::V(l0);
    sample(op, 5, img, dst, addr, na);
    if (any_lin) {
      int32_t skip = prog.NewLabel();
      if (dyn_r) {
        b.SC(Op::s_bitcmp1_b32, Src::S(W4), Src::U(0));
        b.Branch(Op::s_cbranch_scc0, skip);
      }
      uint16_t second = TmpN(nres), l1 = h_->Tmp(), fr = h_->Tmp();
      b.V2(Op::v_add_f32, l1, Src::V(l0), Src::F(1.0f));
      addr[li] = Src::V(l1);
      sample(op, 5, img, second, addr, na);
      b.V1(Op::v_fract_f32, fr, Src::V(layer));
      for (uint32_t k = 0; k < nres; ++k) {
        uint16_t f = uint16_t(dst + k), s2 = uint16_t(second + k);
        b.V2(Op::v_sub_f32, s2, Src::V(s2), Src::V(f));
        b.V2(Op::v_mul_f32, s2, Src::V(s2), Src::V(fr));
        b.V2(Op::v_add_f32, f, Src::V(f), Src::V(s2));
      }
      prog.Bind(skip);
    }
    h_->TmpRelease(mark);
  };
  auto emit_views = [&](bool d3path) {
    // unsigned view if any nonzero component is not signed
    int32_t lu = prog.NewLabel(), ls = prog.NewLabel();
    b.SC(Op::s_cmp_eq_u32, Src::S(SSG), Src::U(nzm));
    b.Branch(Op::s_cbranch_scc1, lu);
    emit_view(false, d3path, ru);
    prog.Bind(lu);
    b.SC(Op::s_cmp_eq_u32, Src::S(SSG), Src::U(0));
    b.Branch(Op::s_cbranch_scc1, ls);
    emit_view(true, d3path, rs);
    prog.Bind(ls);
  };
  if (is3dim) {
    // 3D image or stacked 2D array, by the data dimension (uniform branch).
    int32_t l_st = prog.NewLabel(), l_end = prog.NewLabel();
    b.SC(Op::s_cmp_lg_u32, Src::S(D3), Src::U(0));
    b.Branch(Op::s_cbranch_scc0, l_st);
    emit_views(true);
    b.Branch(Op::s_branch, l_end);
    prog.Bind(l_st);
    emit_views(false);
    prog.Bind(l_end);
  } else {
    emit_views(false);
  }

  section(stats_.i_sample);
  uint16_t r[4] = {0, 0, 0, 0};
  if (cfg_.tail_loop && nres >= 2) {
    TailLoop(in, nonzero, dmask, nres, ru, rs, computed, r);
  } else {
  // ---- per component: sign conversion (SPEC-FETCH 3.12)
  // Phase C scalar temps: S_ + 0..19 (descriptors no longer needed).
  for (uint32_t c = 0; c < 4; ++c) {
    if (!(nonzero & (1u << c))) continue;
    uint16_t u = comp_of(ru, c), s = comp_of(rs, c);
    r[c] = h_->Tmp();
    const uint16_t sg = uint16_t(S_ + 0), q = uint16_t(S_ + 1), m2 = uint16_t(S_ + 2),
                   m4 = uint16_t(S_ + 4), m6 = uint16_t(S_ + 6);
    b.S2(Op::s_bfe_u32, sg, Src::S(SIG), Src::U((2u << 16) | (2 * c)));
    // signed: the signed view's component
    b.SC(Op::s_cmp_eq_u32, Src::S(sg), Src::U(1));
    UniformMask(MASK);
    b.Cnd(r[c], Src::V(u), Src::V(s), MASK);
    uint32_t mark = h_->TmpMark();
    // unsigned biased: wm1 = bits >> 6c & 15; half = 2^wm1;
    // exact = (u * (half * 2 - 1) - half) / (half - 1); plain = u * 2 - 1.
    {
      int32_t skip = prog.NewLabel();
      b.SC(Op::s_cmp_eq_u32, Src::S(sg), Src::U(2));
      b.Branch(Op::s_cbranch_scc0, skip);
      b.S2(Op::s_bfe_u32, q, Src::S(BITS), Src::U((4u << 16) | (6 * c)));
      b.S2(Op::s_lshl_b32, m2, Src::U(1), Src::S(q));
      uint16_t half = h_->Tmp(), k = h_->Tmp(), den = h_->Tmp(), ex = h_->Tmp();
      b.V1(Op::v_cvt_f32_u32, half, Src::S(m2));
      b.V3(Op::v_fma_f32, k, Src::V(half), Src::F(2.0f), Src::F(-1.0f));
      b.V2(Op::v_add_f32, den, Src::F(-1.0f), Src::V(half));
      b.V1(Op::v_rcp_f32, den, Src::V(den));
      b.V2(Op::v_mul_f32, ex, Src::V(u), Src::V(k));
      b.V2(Op::v_sub_f32, ex, Src::V(ex), Src::V(half));
      b.V2(Op::v_mul_f32, ex, Src::V(ex), Src::V(den));
      b.V3(Op::v_fma_f32, k, Src::V(u), Src::F(2.0f), Src::F(-1.0f));
      b.SC(Op::s_cmp_lg_u32, Src::S(q), Src::U(0));
      UniformMask(MASK);
      b.Cnd(r[c], Src::V(k), Src::V(ex), MASK);
      prog.Bind(skip);
      h_->TmpRelease(mark);
    }
    // gamma: PWLGammaToLinear(u)
    {
      int32_t skip = prog.NewLabel();
      b.SC(Op::s_cmp_eq_u32, Src::S(sg), Src::U(3));
      b.Branch(Op::s_cbranch_scc0, skip);
      uint16_t g = h_->Tmp(), sc = h_->Tmp(), of = h_->Tmp(), t2 = h_->Tmp(), t3 = h_->Tmp();
      // NClamp(u, 0, 1) (NaN -> 0, -0 -> +0): max(0, u) with clamp.
      b.V2(Op::v_max_f32, g, Src::U(0), Src::V(u), true);
      b.Cmp(Op::v_cmp_le_f32, m2, Src::F(192.0f / 255.0f), Src::V(g));
      b.Cmp(Op::v_cmp_le_f32, m4, Src::F(64.0f / 255.0f), Src::V(g));
      b.Cmp(Op::v_cmp_le_f32, m6, Src::F(96.0f / 255.0f), Src::V(g));
      b.Cnd(t2, Src::F(4.0f / 1024.0f), Src::F(8.0f / 1024.0f), m2);   // scale_32
      b.Cnd(t3, Src::F(1.0f / 1024.0f), Src::F(2.0f / 1024.0f), m4);   // scale_10
      b.Cnd(sc, Src::V(t3), Src::V(t2), m6);
      b.Cnd(t2, Src::F(-256.0f), Src::F(-1024.0f), m2);                // offset_32
      b.Cnd(t3, Src::U(0), Src::F(-64.0f), m4);                        // offset_10
      b.Cnd(of, Src::V(t3), Src::V(t2), m6);
      b.V2(Op::v_mul_f32, t2, Src::V(g), Src::F(255.0f * 1024.0f));
      b.V2(Op::v_mul_f32, t2, Src::V(t2), Src::V(sc));
      b.V2(Op::v_add_f32, t2, Src::V(t2), Src::V(of));
      b.V2(Op::v_mul_f32, t3, Src::V(t2), Src::V(sc));
      b.V1(Op::v_trunc_f32, t3, Src::V(t3));
      b.V2(Op::v_add_f32, t2, Src::V(t2), Src::V(t3));
      b.V2(Op::v_mul_f32, r[c], Src::V(t2), Src::F(1.0f / 1023.0f));
      prog.Bind(skip);
      h_->TmpRelease(mark);
    }
  }

  section(stats_.i_sign);
  // ---- num_format / integer scale bits (SPEC-FETCH 3.13), if bits & 0x3FFFFFF
  {
    int32_t l_end = prog.NewLabel(), l_int = prog.NewLabel();
    b.S2(Op::s_and_b32, uint16_t(S_ + 0), Src::S(BITS), Src::U(0x3FFFFFFu));
    b.Branch(Op::s_cbranch_scc0, l_end);
    b.SC(Op::s_bitcmp1_b32, Src::S(BITS), Src::U(24));
    b.Branch(Op::s_cbranch_scc0, l_int);
    bool aps = in.AllowsPointSampling(computed);
    const uint16_t q = uint16_t(S_ + 1), q2 = uint16_t(S_ + 2), mp = uint16_t(S_ + 4);
    // Normalized num_format.
    {
      uint32_t mark = h_->TmpMark();
      uint16_t nr[4] = {0, 0, 0, 0};
      for (uint32_t c = 0; c < 4; ++c) if (nonzero & (1u << c)) nr[c] = r[c];
      if (aps) {
        int32_t skip = prog.NewLabel();
        b.S2(Op::s_and_b32, uint16_t(S_ + 0), Src::S(BITS), Src::U(0xFFFFFFu));
        b.Branch(Op::s_cbranch_scc0, skip);
        for (uint32_t c = 0; c < 4; ++c) {
          if (!(nonzero & (1u << c))) continue;
          // lb = bits >> 6c & 63; p = 2 << (lb & 15);
          // texel = rndne(v * (p - 1)); snapped = texel * (p + 1) / (p * p);
          // v = (lb - 1) < 15 ? snapped : v.
          b.S2(Op::s_bfe_u32, q, Src::S(BITS), Src::U((6u << 16) | (6 * c)));
          b.S2(Op::s_and_b32, q2, Src::S(q), Src::U(15));
          b.S2(Op::s_lshl_b32, q2, Src::U(2), Src::S(q2));
          uint16_t p = h_->Tmp(), t = h_->Tmp(), k = h_->Tmp();
          b.V1(Op::v_cvt_f32_u32, p, Src::S(q2));
          b.V2(Op::v_add_f32, k, Src::F(-1.0f), Src::V(p));
          b.V2(Op::v_mul_f32, t, Src::V(r[c]), Src::V(k));
          b.V1(Op::v_rndne_f32, t, Src::V(t));
          b.V2(Op::v_add_f32, k, Src::F(1.0f), Src::V(p));
          b.V2(Op::v_mul_f32, t, Src::V(t), Src::V(k));
          b.V2(Op::v_mul_f32, k, Src::V(p), Src::V(p));
          b.V1(Op::v_rcp_f32, k, Src::V(k));
          b.V2(Op::v_mul_f32, t, Src::V(t), Src::V(k));
          b.S2(Op::s_sub_u32, q, Src::S(q), Src::U(1));
          b.SC(Op::s_cmp_lt_u32, Src::S(q), Src::U(15));
          UniformMask(mp);
          b.Cnd(r[c], Src::V(r[c]), Src::V(t), mp);
          h_->TmpRelease(mark);
        }
        prog.Bind(skip);
      }
      for (uint32_t c = 0; c < 4; ++c) {
        if (!(nonzero & (1u << c))) continue;
        // rounded = rndne(v * 65536) / 65536 if ls == 0; max(v, -1) if ls == 2.
        b.S2(Op::s_bfe_u32, q, Src::S(BITS), Src::U((2u << 16) | (6 * c + 4)));
        uint16_t t = h_->Tmp();
        b.V2(Op::v_mul_f32, t, Src::V(r[c]), Src::F(65536.0f));
        b.V1(Op::v_rndne_f32, t, Src::V(t));
        b.V2(Op::v_mul_f32, t, Src::V(t), Src::F(1.0f / 65536.0f));
        b.SC(Op::s_cmp_eq_u32, Src::S(q), Src::U(0));
        UniformMask(mp);
        b.Cnd(r[c], Src::V(r[c]), Src::V(t), mp);
        b.V2(Op::v_max_f32, t, Src::V(r[c]), Src::F(-1.0f));
        b.SC(Op::s_cmp_eq_u32, Src::S(q), Src::U(2));
        UniformMask(mp);
        b.Cnd(r[c], Src::V(r[c]), Src::V(t), mp);
        h_->TmpRelease(mark);
      }
      (void)nr;
      b.Branch(Op::s_branch, l_end);
    }
    // Integer num_format: v * scale + offset (NC), rndne if point (bit 26).
    prog.Bind(l_int);
    {
      uint32_t mark = h_->TmpMark();
      for (uint32_t c = 0; c < 4; ++c) {
        if (!(nonzero & (1u << c))) continue;
        // sb = bits >> 6c & 63; shift = (sb & 15) + 1 - ((sb >> 4) - 1 < 2);
        // scale = (1 << shift) - 1; offset = min(scale, 0.5) - 0.5;
        // scale = max(scale, 0.5).
        const uint16_t sb = uint16_t(S_ + 1), sh = uint16_t(S_ + 2), hv = uint16_t(S_ + 3);
        b.S2(Op::s_bfe_u32, sb, Src::S(BITS), Src::U((6u << 16) | (6 * c)));
        b.S2(Op::s_and_b32, sh, Src::S(sb), Src::U(15));
        b.S2(Op::s_add_u32, sh, Src::S(sh), Src::U(1));
        b.S2(Op::s_lshr_b32, hv, Src::S(sb), Src::U(4));
        b.S2(Op::s_sub_u32, hv, Src::S(hv), Src::U(1));
        b.SC(Op::s_cmp_lt_u32, Src::S(hv), Src::U(2));
        b.S2(Op::s_cselect_b32, hv, Src::U(1), Src::U(0));
        b.S2(Op::s_sub_u32, sh, Src::S(sh), Src::S(hv));
        b.S2(Op::s_lshl_b32, sh, Src::U(1), Src::S(sh));
        b.S2(Op::s_sub_u32, sh, Src::S(sh), Src::U(1));
        uint16_t sf = h_->Tmp(), so = h_->Tmp();
        b.V1(Op::v_cvt_f32_u32, sf, Src::S(sh));
        b.V2(Op::v_min_f32, so, Src::V(sf), Src::F(0.5f));
        b.V2(Op::v_sub_f32, so, Src::V(so), Src::F(0.5f));
        b.V2(Op::v_max_f32, sf, Src::V(sf), Src::F(0.5f));
        b.V2(Op::v_mul_f32, r[c], Src::V(r[c]), Src::V(sf));
        b.V2(Op::v_add_f32, r[c], Src::V(r[c]), Src::V(so));
        if (aps) {
          uint16_t t = h_->Tmp();
          b.V1(Op::v_rndne_f32, t, Src::V(r[c]));
          b.SC(Op::s_bitcmp1_b32, Src::S(BITS), Src::U(26));
          UniformMask(mp);
          b.Cnd(r[c], Src::V(r[c]), Src::V(t), mp);
        }
        h_->TmpRelease(mark);
      }
    }
    prog.Bind(l_end);
  }
  }  // !tail_loop

  section(stats_.i_numfmt);
  // ---- exponent bias: * ldexp(1, sext(w3, 13, 6)) (SPEC-FETCH 3.14)
  {
    uint16_t e = uint16_t(S_ + 0);
    b.S2(Op::s_bfe_i32, e, Src::S(W3), Src::U((6u << 16) | 13));
    uint16_t eb = h_->Tmp();
    b.V2(Op::v_ldexp_f32, eb, Src::F(1.0f), Src::S(e));
    for (uint32_t c = 0; c < 4; ++c) {
      if (!(nonzero & (1u << c))) continue;
      b.V2(Op::v_mul_f32, r[c], Src::V(r[c]), Src::V(eb));
      val[c] = Src::V(r[c]);
    }
  }
  StoreFetch(in.result, val);
  section(stats_.i_store);
}

// [v2] FetchConfig::tail_loop (nres >= 2). The same operations as the
// unrolled tails above, per component, in a uniform loop: CC = the
// component (its bit fields: SIG 2c, BITS 6c), M0 = its rank (the VGPR of
// r / ru: base + M0, read with v_movrels, written with v_movreld). The
// components are independent, so running all sign selects first and the
// rare blocks after them (and aps + rounding per component instead of aps
// for all, then rounding for all) gives the same values. Active lanes only,
// as the unrolled code (VALU, exec unchanged).
void FetchEmitter::TailLoop(const ParsedTextureFetchInstruction& in, uint32_t nonzero,
                            uint32_t dmask, uint32_t nres, uint16_t ru, uint16_t rs,
                            bool computed, uint16_t r[4]) {
  Builder& b = h_->B();
  dt::Program& prog = h_->P();
  const uint16_t SIG = uint16_t(S_ + kSigns), BITS = uint16_t(S_ + kBits),
                 MASK = uint16_t(S_ + kMask);
  const uint16_t CC = uint16_t(S_ + 8), O = uint16_t(S_ + 9), T = uint16_t(S_ + 10);
  auto comp_of = [&](uint16_t base, uint32_t c) {
    return uint16_t(base + Popc(dmask & ((1u << c) - 1)));
  };
  const uint16_t rb = TmpN(nres);
  for (uint32_t c = 0; c < 4; ++c)
    if (nonzero & (1u << c)) r[c] = comp_of(rb, c);
  // ---- signed view select, unrolled (common, 4 instructions a component).
  for (uint32_t c = 0; c < 4; ++c) {
    if (!(nonzero & (1u << c))) continue;
    const uint16_t sg = uint16_t(S_ + 0);
    b.S2(Op::s_bfe_u32, sg, Src::S(SIG), Src::U((2u << 16) | (2 * c)));
    b.SC(Op::s_cmp_eq_u32, Src::S(sg), Src::U(1));
    UniformMask(MASK);
    b.Cnd(r[c], Src::V(comp_of(ru, c)), Src::V(comp_of(rs, c)), MASK);
  }
  const uint32_t nz = nonzero & 0xF;
  const uint32_t first = uint32_t(__builtin_ctz(nz)), last = 31u - uint32_t(__builtin_clz(nz));
  const bool contiguous = (nz >> first) == ((1u << (last - first + 1)) - 1);
  // One loop over the components; |body(rr, uu)| works on rr = r[c] (and uu
  // = ru[c] when |with_u|) and must fall through at its end.
  auto comp_loop = [&](bool with_u, auto&& body) {
    int32_t l_top = prog.NewLabel(), l_next = prog.NewLabel();
    b.S1(Op::s_mov_b32, CC, Src::U(first));
    b.S1(Op::s_mov_b32, reg::kM0, Src::U(0));
    prog.Bind(l_top);
    if (!contiguous) {
      b.SC(Op::s_bitcmp1_b32, Src::U(nz), Src::S(CC));
      b.Branch(Op::s_cbranch_scc0, l_next);
    }
    uint32_t mark = h_->TmpMark();
    uint16_t rr = h_->Tmp(), uu = 0;
    b.V1(Op::v_movrels_b32, rr, Src::V(rb));
    if (with_u) {
      uu = h_->Tmp();
      b.V1(Op::v_movrels_b32, uu, Src::V(ru));
    }
    body(rr, uu);
    b.V1(Op::v_movreld_b32, rb, Src::V(rr));
    h_->TmpRelease(mark);
    b.S2(Op::s_add_u32, reg::kM0, Src::S(reg::kM0), Src::U(1));
    prog.Bind(l_next);
    b.S2(Op::s_add_u32, CC, Src::S(CC), Src::U(1));
    b.SC(Op::s_cmp_lt_u32, Src::S(CC), Src::U(last + 1));
    b.Branch(Op::s_cbranch_scc1, l_top);
  };
  // ---- rare sign conversions (sg 2 = unsigned biased, 3 = gamma): any?
  {
    uint32_t rare = 0;
    for (uint32_t c = 0; c < 4; ++c)
      if (nz & (1u << c)) rare |= 2u << (2 * c);
    int32_t l_done = prog.NewLabel();
    b.S2(Op::s_and_b32, T, Src::S(SIG), Src::U(rare));
    b.Branch(Op::s_cbranch_scc0, l_done);
    comp_loop(true, [&](uint16_t rr, uint16_t u) {
      const uint16_t sg = uint16_t(S_ + 0), q = uint16_t(S_ + 1), m2 = uint16_t(S_ + 2),
                     m4 = uint16_t(S_ + 4), m6 = uint16_t(S_ + 6);
      int32_t l_end = prog.NewLabel();
      b.S2(Op::s_lshl_b32, O, Src::S(CC), Src::U(1));
      b.S2(Op::s_or_b32, O, Src::S(O), Src::U(2u << 16));
      b.S2(Op::s_bfe_u32, sg, Src::S(SIG), Src::S(O));
      b.SC(Op::s_cmp_lt_u32, Src::S(sg), Src::U(2));
      b.Branch(Op::s_cbranch_scc1, l_end);
      uint32_t mark = h_->TmpMark();
      {
        int32_t skip = prog.NewLabel();
        b.SC(Op::s_cmp_eq_u32, Src::S(sg), Src::U(2));
        b.Branch(Op::s_cbranch_scc0, skip);
        b.S2(Op::s_mul_i32, O, Src::S(CC), Src::U(6));
        b.S2(Op::s_or_b32, O, Src::S(O), Src::U(4u << 16));
        b.S2(Op::s_bfe_u32, q, Src::S(BITS), Src::S(O));
        b.S2(Op::s_lshl_b32, m2, Src::U(1), Src::S(q));
        uint16_t half = h_->Tmp(), k = h_->Tmp(), den = h_->Tmp(), ex = h_->Tmp();
        b.V1(Op::v_cvt_f32_u32, half, Src::S(m2));
        b.V3(Op::v_fma_f32, k, Src::V(half), Src::F(2.0f), Src::F(-1.0f));
        b.V2(Op::v_add_f32, den, Src::F(-1.0f), Src::V(half));
        b.V1(Op::v_rcp_f32, den, Src::V(den));
        b.V2(Op::v_mul_f32, ex, Src::V(u), Src::V(k));
        b.V2(Op::v_sub_f32, ex, Src::V(ex), Src::V(half));
        b.V2(Op::v_mul_f32, ex, Src::V(ex), Src::V(den));
        b.V3(Op::v_fma_f32, k, Src::V(u), Src::F(2.0f), Src::F(-1.0f));
        b.SC(Op::s_cmp_lg_u32, Src::S(q), Src::U(0));
        UniformMask(MASK);
        b.Cnd(rr, Src::V(k), Src::V(ex), MASK);
        prog.Bind(skip);
        h_->TmpRelease(mark);
      }
      {
        int32_t skip = prog.NewLabel();
        b.SC(Op::s_cmp_eq_u32, Src::S(sg), Src::U(3));
        b.Branch(Op::s_cbranch_scc0, skip);
        uint16_t g = h_->Tmp(), sc = h_->Tmp(), of = h_->Tmp(), t2 = h_->Tmp(), t3 = h_->Tmp();
        b.V2(Op::v_max_f32, g, Src::U(0), Src::V(u), true);
        b.Cmp(Op::v_cmp_le_f32, m2, Src::F(192.0f / 255.0f), Src::V(g));
        b.Cmp(Op::v_cmp_le_f32, m4, Src::F(64.0f / 255.0f), Src::V(g));
        b.Cmp(Op::v_cmp_le_f32, m6, Src::F(96.0f / 255.0f), Src::V(g));
        b.Cnd(t2, Src::F(4.0f / 1024.0f), Src::F(8.0f / 1024.0f), m2);
        b.Cnd(t3, Src::F(1.0f / 1024.0f), Src::F(2.0f / 1024.0f), m4);
        b.Cnd(sc, Src::V(t3), Src::V(t2), m6);
        b.Cnd(t2, Src::F(-256.0f), Src::F(-1024.0f), m2);
        b.Cnd(t3, Src::U(0), Src::F(-64.0f), m4);
        b.Cnd(of, Src::V(t3), Src::V(t2), m6);
        b.V2(Op::v_mul_f32, t2, Src::V(g), Src::F(255.0f * 1024.0f));
        b.V2(Op::v_mul_f32, t2, Src::V(t2), Src::V(sc));
        b.V2(Op::v_add_f32, t2, Src::V(t2), Src::V(of));
        b.V2(Op::v_mul_f32, t3, Src::V(t2), Src::V(sc));
        b.V1(Op::v_trunc_f32, t3, Src::V(t3));
        b.V2(Op::v_add_f32, t2, Src::V(t2), Src::V(t3));
        b.V2(Op::v_mul_f32, rr, Src::V(t2), Src::F(1.0f / 1023.0f));
        prog.Bind(skip);
        h_->TmpRelease(mark);
      }
      prog.Bind(l_end);
    });
    prog.Bind(l_done);
  }
  // ---- num_format / integer scale bits (SPEC-FETCH 3.13), if bits & 0x3FFFFFF
  {
    int32_t l_end = prog.NewLabel(), l_int = prog.NewLabel();
    b.S2(Op::s_and_b32, uint16_t(S_ + 0), Src::S(BITS), Src::U(0x3FFFFFFu));
    b.Branch(Op::s_cbranch_scc0, l_end);
    b.SC(Op::s_bitcmp1_b32, Src::S(BITS), Src::U(24));
    b.Branch(Op::s_cbranch_scc0, l_int);
    const bool aps = in.AllowsPointSampling(computed);
    const uint16_t q = uint16_t(S_ + 1), q2 = uint16_t(S_ + 2), mp = uint16_t(S_ + 4);
    // Normalized num_format: point snap (aps, bits & 0xFFFFFF) then rounding.
    comp_loop(false, [&](uint16_t rr, uint16_t) {
      uint32_t mark = h_->TmpMark();
      b.S2(Op::s_mul_i32, O, Src::S(CC), Src::U(6));
      if (aps) {
        int32_t skip = prog.NewLabel();
        b.S2(Op::s_and_b32, T, Src::S(BITS), Src::U(0xFFFFFFu));
        b.Branch(Op::s_cbranch_scc0, skip);
        b.S2(Op::s_or_b32, T, Src::S(O), Src::U(6u << 16));
        b.S2(Op::s_bfe_u32, q, Src::S(BITS), Src::S(T));
        b.S2(Op::s_and_b32, q2, Src::S(q), Src::U(15));
        b.S2(Op::s_lshl_b32, q2, Src::U(2), Src::S(q2));
        uint16_t p = h_->Tmp(), t = h_->Tmp(), k = h_->Tmp();
        b.V1(Op::v_cvt_f32_u32, p, Src::S(q2));
        b.V2(Op::v_add_f32, k, Src::F(-1.0f), Src::V(p));
        b.V2(Op::v_mul_f32, t, Src::V(rr), Src::V(k));
        b.V1(Op::v_rndne_f32, t, Src::V(t));
        b.V2(Op::v_add_f32, k, Src::F(1.0f), Src::V(p));
        b.V2(Op::v_mul_f32, t, Src::V(t), Src::V(k));
        b.V2(Op::v_mul_f32, k, Src::V(p), Src::V(p));
        b.V1(Op::v_rcp_f32, k, Src::V(k));
        b.V2(Op::v_mul_f32, t, Src::V(t), Src::V(k));
        b.S2(Op::s_sub_u32, q, Src::S(q), Src::U(1));
        b.SC(Op::s_cmp_lt_u32, Src::S(q), Src::U(15));
        UniformMask(mp);
        b.Cnd(rr, Src::V(rr), Src::V(t), mp);
        h_->TmpRelease(mark);
        prog.Bind(skip);
      }
      // rounded = rndne(v * 65536) / 65536 if ls == 0; max(v, -1) if ls == 2.
      b.S2(Op::s_add_u32, T, Src::S(O), Src::U((2u << 16) | 4u));
      b.S2(Op::s_bfe_u32, q, Src::S(BITS), Src::S(T));
      uint16_t t = h_->Tmp();
      b.V2(Op::v_mul_f32, t, Src::V(rr), Src::F(65536.0f));
      b.V1(Op::v_rndne_f32, t, Src::V(t));
      b.V2(Op::v_mul_f32, t, Src::V(t), Src::F(1.0f / 65536.0f));
      b.SC(Op::s_cmp_eq_u32, Src::S(q), Src::U(0));
      UniformMask(mp);
      b.Cnd(rr, Src::V(rr), Src::V(t), mp);
      b.V2(Op::v_max_f32, t, Src::V(rr), Src::F(-1.0f));
      b.SC(Op::s_cmp_eq_u32, Src::S(q), Src::U(2));
      UniformMask(mp);
      b.Cnd(rr, Src::V(rr), Src::V(t), mp);
      h_->TmpRelease(mark);
    });
    b.Branch(Op::s_branch, l_end);
    // Integer num_format: v * scale + offset (NC), rndne if point (bit 26).
    prog.Bind(l_int);
    comp_loop(false, [&](uint16_t rr, uint16_t) {
      uint32_t mark = h_->TmpMark();
      const uint16_t sb = uint16_t(S_ + 1), sh = uint16_t(S_ + 2), hv = uint16_t(S_ + 3);
      b.S2(Op::s_mul_i32, O, Src::S(CC), Src::U(6));
      b.S2(Op::s_or_b32, O, Src::S(O), Src::U(6u << 16));
      b.S2(Op::s_bfe_u32, sb, Src::S(BITS), Src::S(O));
      b.S2(Op::s_and_b32, sh, Src::S(sb), Src::U(15));
      b.S2(Op::s_add_u32, sh, Src::S(sh), Src::U(1));
      b.S2(Op::s_lshr_b32, hv, Src::S(sb), Src::U(4));
      b.S2(Op::s_sub_u32, hv, Src::S(hv), Src::U(1));
      b.SC(Op::s_cmp_lt_u32, Src::S(hv), Src::U(2));
      b.S2(Op::s_cselect_b32, hv, Src::U(1), Src::U(0));
      b.S2(Op::s_sub_u32, sh, Src::S(sh), Src::S(hv));
      b.S2(Op::s_lshl_b32, sh, Src::U(1), Src::S(sh));
      b.S2(Op::s_sub_u32, sh, Src::S(sh), Src::U(1));
      uint16_t sf = h_->Tmp(), so = h_->Tmp();
      b.V1(Op::v_cvt_f32_u32, sf, Src::S(sh));
      b.V2(Op::v_min_f32, so, Src::V(sf), Src::F(0.5f));
      b.V2(Op::v_sub_f32, so, Src::V(so), Src::F(0.5f));
      b.V2(Op::v_max_f32, sf, Src::V(sf), Src::F(0.5f));
      b.V2(Op::v_mul_f32, rr, Src::V(rr), Src::V(sf));
      b.V2(Op::v_add_f32, rr, Src::V(rr), Src::V(so));
      if (aps) {
        uint16_t t = h_->Tmp();
        b.V1(Op::v_rndne_f32, t, Src::V(rr));
        b.SC(Op::s_bitcmp1_b32, Src::S(BITS), Src::U(26));
        UniformMask(mp);
        b.Cnd(rr, Src::V(rr), Src::V(t), mp);
      }
      h_->TmpRelease(mark);
    });
    prog.Bind(l_end);
  }
}

}  // namespace dtf
