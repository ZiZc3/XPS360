// XPS360 Direct translator - W7 memory export emitter (see mx_emit.h).
//
// Every construct names the SPIR-V of Edge's ExportToMemory it reproduces.
// Instruction choice where the bits depend on it (the float part of the
// fixed-point packing) follows what ACO selects for Edge's SPIR-V: OpIsNan
// -> v_cmp_u_f32 + v_cndmask, FClamp -> min / max (here v_med3_f32: equal on
// the NaN-free values the flush leaves), NoContraction FMul / FAdd ->
// v_mul_f32 / v_add_f32 in the stage's float mode, ConvertFToS / FToU ->
// v_cvt_i32_f32 / v_cvt_u32_f32 (saturating, NaN -> 0). The +-0.5 select
// (FOrdLessThan + OpSelect) is a copysign (v_bfi_b32): it differs from the
// select only for -0, where both round to the integer 0 (see README-W7).
// Everything else is integer and bit-exact by construction.
#include "xenia/gpu/xps360_dt/dtm/mx_emit.h"

#include <cstring>

#include "xenia/gpu/shader.h"
#include "xenia/gpu/ucode.h"
#include "xenia/gpu/xenos.h"

namespace dtm {

using namespace dt;
// [dt-c] one translation unit (lib.inc / unity): the other sources' using
// directives make xe::gpu::reg visible too - dt's register names win here.
namespace reg = ::dt::reg;
using xe::gpu::xenos::ColorFormat;

namespace {
uint32_t FBits(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  return b;
}
constexpr uint32_t kPosInf = 0x7F800000u, kNegInf = 0xFF800000u,
                   kOne = 0x3F800000u, kMinusOne = 0xBF800000u;
}  // namespace

// ------------------------------------------------------------- the table
void mxtab::Build(uint32_t out[64 * 16]) {
  std::memset(out, 0, 64 * 16 * 4);
  auto fixed = [&](ColorFormat f, std::initializer_list<uint32_t> widths,
                   uint32_t size_log2) {
    uint32_t* e = out + uint32_t(f) * 16;
    e[0] = kKindFixed | (size_log2 << 8);
    uint32_t w[4] = {0, 0, 0, 0}, n = 0;
    for (uint32_t x : widths) w[n++] = x;
    uint32_t off = 0;
    for (uint32_t c = 0; c < 4; ++c) {
      if (c >= 1 && c < n) {
        e[c] = ((1u << w[c]) - 1u) << off;  // insert mask
        e[3 + c] = off;                     // shift
      }
      e[8 + c] = c < n ? FBits(float((1u << (w[c] - 1)) - 1)) : kOne;
      e[12 + c] = c < n ? FBits(float((1u << w[c]) - 1)) : kOne;
      if (c < n) off += w[c];
    }
  };
  fixed(ColorFormat::k_8, {8}, 0);
  fixed(ColorFormat::k_8_A, {8}, 0);
  fixed(ColorFormat::k_8_B, {8}, 0);
  fixed(ColorFormat::k_1_5_5_5, {5, 5, 5, 1}, 1);
  fixed(ColorFormat::k_5_6_5, {5, 6, 5}, 1);
  fixed(ColorFormat::k_6_5_5, {5, 5, 6}, 1);
  fixed(ColorFormat::k_8_8_8_8, {8, 8, 8, 8}, 2);
  fixed(ColorFormat::k_8_8_8_8_A, {8, 8, 8, 8}, 2);
  fixed(ColorFormat::k_8_8_8_8_AS_16_16_16_16, {8, 8, 8, 8}, 2);
  fixed(ColorFormat::k_2_10_10_10, {10, 10, 10, 2}, 2);
  fixed(ColorFormat::k_2_10_10_10_AS_16_16_16_16, {10, 10, 10, 2}, 2);
  fixed(ColorFormat::k_8_8, {8, 8}, 1);
  fixed(ColorFormat::k_4_4_4_4, {4, 4, 4, 4}, 1);
  fixed(ColorFormat::k_10_11_11, {11, 11, 10}, 2);
  fixed(ColorFormat::k_10_11_11_AS_16_16_16_16, {11, 11, 10}, 2);
  fixed(ColorFormat::k_11_11_10, {10, 11, 11}, 2);
  fixed(ColorFormat::k_11_11_10_AS_16_16_16_16, {10, 11, 11}, 2);
  fixed(ColorFormat::k_16, {16}, 1);
  fixed(ColorFormat::k_16_16, {16, 16}, 2);
  {
    // k_16_16_16_16: two dwords, BitFieldInsert(x, y, 16, 16) and (z, w).
    uint32_t* e = out + uint32_t(ColorFormat::k_16_16_16_16) * 16;
    e[0] = kKindFixed | (3u << 8);
    e[1] = 0xFFFF0000u;
    e[4] = 16;
    e[7] = 0xFFFFFFFFu;
    for (uint32_t c = 0; c < 4; ++c) {
      e[8 + c] = FBits(32767.0f);
      e[12 + c] = FBits(65535.0f);
    }
  }
  auto f16 = [&](ColorFormat f, uint32_t size_log2, bool second, bool dw1) {
    uint32_t* e = out + uint32_t(f) * 16;
    e[0] = kKindF16 | (size_log2 << 8);
    e[1] = second ? 0xFFFFu : 0;
    e[7] = dw1 ? 0xFFFFFFFFu : 0;
  };
  f16(ColorFormat::k_16_FLOAT, 1, false, false);
  f16(ColorFormat::k_16_16_FLOAT, 2, true, false);
  f16(ColorFormat::k_16_16_16_16_FLOAT, 3, true, true);
  out[uint32_t(ColorFormat::k_32_FLOAT) * 16] = kKindF32 | (2u << 8);
  out[uint32_t(ColorFormat::k_32_32_FLOAT) * 16] = kKindF32 | (3u << 8);
  out[uint32_t(ColorFormat::k_32_32_32_32_FLOAT) * 16] = kKindF32 | (4u << 8);
}

// ------------------------------------------------------------- setup
uint32_t MxEmitter::CountExportSites(const void* shader_ptr) {
  using namespace xe::gpu;
  const Shader& sh = *static_cast<const Shader*>(shader_ptr);
  if (!sh.memexport_eM_written()) return 0;
  uint32_t n = 0;
  const auto& info = sh.cf_memexport_info();
  const uint32_t* uc = sh.ucode_data().data();
  for (uint32_t i = 0; i < sh.cf_pair_index_bound(); ++i) {
    ucode::ControlFlowInstruction ab[2];
    ucode::UnpackControlFlowInstructions(uc + i * 3, ab);
    for (uint32_t j = 0; j < 2; ++j) {
      uint32_t idx = i * 2 + j;
      if (ab[j].opcode() == ucode::ControlFlowOpcode::kAlloc &&
          idx < info.size() && info[idx].eM_potentially_written_before)
        ++n;
    }
  }
  if (sh.memexport_eM_potentially_written_before_end()) ++n;
  if (sh.type() == xenos::ShaderType::kPixel && sh.kills_pixels()) n += 2;
  return n;
}

void MxEmitter::Begin(MxHost* host, const MxAbi& abi, const MxConfig& cfg,
                      const MxRegs& regs, bool vertex, uint8_t eM_written,
                      uint32_t export_sites) {
  host_ = host;
  abi_ = abi;
  cfg_ = cfg;
  regs_ = regs;
  vertex_ = vertex;
  mw_ = abi.wave64 ? 2 : 1;
  eM_written_ = eM_written & 0x1F;
  sites_ = export_sites;
  stats_ = MxStats();
  inline_ = !cfg.never_inline && (cfg.always_inline || export_sites <= 1);
  stats_.inlined = inline_;
  body_needed_ = false;
  body_label_ = -1;
  table_offset_ = -1;
  kill_pending_ = false;
  if (!active()) return;
  if (cfg_.needs_allowed_mask && cfg_.allowed_mask_sgpr < 0)
    host_->Fail("memexport: needs the export-allowed mask from the head (W6)");
  if (abi_.shared_memory.kind == DescSource::Kind::kNone)
    host_->Fail("memexport: no shared-memory descriptor");
  body_label_ = host_->P().NewLabel();
}

uint32_t MxEmitter::Table() {
  if (table_offset_ < 0) {
    uint32_t t[64 * 16];
    mxtab::Build(t);
    table_offset_ = int32_t(host_->AddConstData(t, 64 * 16));
  }
  return uint32_t(table_offset_);
}

void MxEmitter::Prologue() {
  if (!active()) return;
  Builder& B = b();
  // ResetUcodeInvocationStateInMain: eA = 0, eM# = 0, written = 0.
  eA_ = host_->ExportVgpr(-1);
  for (int c = 0; c < 4; ++c) B.Mov(uint16_t(eA_ + c), Src::U(0));
  for (uint32_t i = 0; i < 5; ++i) {
    if (!(eM_written_ >> i & 1)) continue;
    eM_[i] = host_->ExportVgpr(int(i));
    for (int c = 0; c < 4; ++c) B.Mov(uint16_t(eM_[i] + c), Src::U(0));
  }
  B.Mov(WVgpr(), Src::U(0));
  if (!vertex_) B.MaskMov(KillMask(), Src::U(0));
}

void MxEmitter::LoadSmem(uint16_t dst) {
  Builder& B = b();
  const DescSource& d = abi_.shared_memory;
  if (d.kind == DescSource::Kind::kUserSgpr) {
    B.S1(Op::s_mov_b64, dst, Src::S(d.sgpr));
    B.S1(Op::s_mov_b64, uint16_t(dst + 2), Src::S(uint16_t(d.sgpr + 2)));
  } else if (d.kind == DescSource::Kind::kSetPointer) {
    // [dt-c] low bits cleared as dt-b's LoadDesc / dtf: RADV's
    // dynamic-descriptor pointer carries a flag in bit 0 (ACO s_bitset0_b32).
    B.S2(Op::s_and_b32, dst, Src::S(d.sgpr), Src::U(0xFFFFFFFCu));
    B.S1(Op::s_mov_b32, uint16_t(dst + 1), Src::U(abi_.address32_hi));
    B.Smem(Op::s_load_dwordx4, dst, dst, d.offset);
  }
}

// ------------------------------------------------------------- hooks
void MxEmitter::OnStoreExportData(uint32_t eM) {
  if (!active() || eM >= 5 || !(eM_written_ >> eM & 1)) return;
  b().V2(Op::v_or_b32, WVgpr(), Src::U(1u << eM), Src::V(WVgpr()));
}

void MxEmitter::OnKill(uint16_t, uint8_t export_eM) {
  // The lanes killed by an instruction are live_before & ~live_after; the
  // translator calls OnKill once before the instruction's first kill.
  if (!active() || vertex_ || kill_pending_) return;
  kill_pending_ = true;
  kill_eM_ = export_eM;
  b().MaskMov(KillMask(), Src::S(host_->LiveMask()));
}

void MxEmitter::AfterAluInstruction() {
  if (!kill_pending_) return;
  kill_pending_ = false;
  if (!kill_eM_) return;
  // Lanes this instruction killed: their outstanding export (KillPixel runs
  // it for them before they stop; they are not live any more).
  b().MaskAndn2(KillMask(), Src::S(KillMask()), Src::S(host_->LiveMask()));
  ExportSite(kill_eM_, int(KillMask()));
  host_->Invalidate();
}

void MxEmitter::Alloc(bool start, uint8_t export_eM) {
  if (!active()) return;
  Builder& B = b();
  export_eM &= eM_written_;
  if (export_eM) {
    ExportSite(export_eM);
    // data_written = 0, eM# of the export = 0 (Edge's "break dependencies").
    B.Mov(WVgpr(), Src::U(0));
    for (uint32_t i = 0; i < 5; ++i)
      if (export_eM >> i & 1)
        for (int c = 0; c < 4; ++c) B.Mov(uint16_t(eM_[i] + c), Src::U(0));
  }
  if (start)
    for (int c = 0; c < 4; ++c) B.Mov(uint16_t(eA_ + c), Src::U(0));
  host_->Invalidate();
}

void MxEmitter::End(uint8_t export_eM) {
  if (!active()) return;
  export_eM &= eM_written_;
  if (!export_eM) return;
  ExportSite(export_eM);
  host_->Invalidate();
}

// One export point: exec = the lanes at it. Saves / restores exec.
void MxEmitter::ExportSite(uint8_t export_eM, int lanes) {
  Builder& B = b();
  Program& P = host_->P();
  uint16_t X = host_->ScratchSgprs();
  uint16_t ret = X, save = uint16_t(X + 2), set = uint16_t(X + 4);
  ++stats_.export_points;
  size_t n0 = P.insts.size();
  int32_t skip = P.NewLabel();
  B.MaskMov(save, Src::S(reg::kExecLo));
  // Stores only for invocations that are not helpers / killed (PS), and
  // where the head allows it (W6: host vertex of the guest primitive,
  // centre pixel at resolution scale). A kill export names its lanes.
  if (lanes >= 0)
    B.MaskMov(reg::kExecLo, Src::S(uint16_t(lanes)));
  else if (!vertex_)
    B.MaskAnd(reg::kExecLo, Src::S(reg::kExecLo), Src::S(host_->LiveMask()));
  if (cfg_.allowed_mask_sgpr >= 0)
    B.MaskAnd(reg::kExecLo, Src::S(reg::kExecLo),
              Src::S(uint16_t(cfg_.allowed_mask_sgpr)));
  B.Branch(Op::s_cbranch_execz, skip);
  B.S1(Op::s_mov_b32, set, Src::U(export_eM));
  if (inline_) {
    EmitBody(set);
  } else {
    body_needed_ = true;
    Inst& g = B.Emit(Op::s_getpc_b64);
    g.dst = ret;
    g.nsrc = 0;
    g.aux = 0x6E71;  // tag: code-label address fixup (label = body)
    g.label = body_label_;
    B.S2(Op::s_add_u32, ret, Src::S(ret), Src::U(0x12345678u));  // patched
    B.S2(Op::s_addc_u32, uint16_t(ret + 1), Src::S(uint16_t(ret + 1)),
         Src::U(0));
    B.S1(Op::s_swappc_b64, ret, Src::S(ret));
  }
  P.Bind(skip);
  B.MaskMov(reg::kExecLo, Src::S(save));
  stats_.call_instrs += uint32_t(P.insts.size() - n0);
}

void MxEmitter::Finish() {
  if (!active() || inline_ || !body_needed_) return;
  Program& P = host_->P();
  size_t n0 = P.insts.size();
  P.Bind(body_label_);
  uint16_t X = host_->ScratchSgprs();
  EmitBody(uint16_t(X + 4));
  b().S1(Op::s_setpc_b64, reg::kNull, Src::S(X));
  stats_.body_instrs = uint32_t(P.insts.size() - n0);
}

// ------------------------------------------------------------- the body
// Register map (X = scratch SGPRs, W = work VGPRs):
//   X+0 ret, X+2 saved exec, X+4 export set (caller)
//   X+6 acc, X+8 group, X+10 rest, X+12 mask temp, X+14 table address,
//   X+16..23 table entry words 0-7, X+24..27 scales, X+28 format word,
//   X+29 lo, X+30 hi, X+31 perm selector; VCC lo/hi as scalar temps.
//   W+0 index, W+1 count, W+2 eA.x * 4, W+3 element 0 byte address,
//   W+4 / W+6 swapped x / z, W+8..11 per component, W+12..15 packed dwords,
//   W+16..23 temps.
namespace {
struct Regs {
  uint16_t acc, grp, rest, m, tab, p, s, f, lo, hi, sel, t1, t2;
  uint16_t vidx, vcnt, vax, vaddr, c0, c2, q, d, t;
};
Regs MakeRegs(uint16_t X, uint16_t W) {
  Regs r;
  r.acc = uint16_t(X + 6); r.grp = uint16_t(X + 8); r.rest = uint16_t(X + 10);
  r.m = uint16_t(X + 12); r.tab = uint16_t(X + 14); r.p = uint16_t(X + 16);
  r.s = uint16_t(X + 24); r.f = uint16_t(X + 28); r.lo = uint16_t(X + 29);
  r.hi = uint16_t(X + 30); r.sel = uint16_t(X + 31);
  r.t1 = reg::kVccLo; r.t2 = reg::kVccHi;
  r.vidx = W; r.vcnt = uint16_t(W + 1); r.vax = uint16_t(W + 2);
  r.vaddr = uint16_t(W + 3); r.c0 = uint16_t(W + 4); r.c2 = uint16_t(W + 6);
  r.q = uint16_t(W + 8); r.d = uint16_t(W + 12); r.t = uint16_t(W + 16);
  return r;
}
}  // namespace

void MxEmitter::EmitBody(uint16_t set) {
  Builder& B = b();
  Program& P = host_->P();
  Regs r = MakeRegs(host_->ScratchSgprs(), host_->WorkVgprs());
  Src exec = Src::S(reg::kExecLo);
  int32_t done = P.NewLabel(), loop = P.NewLabel();
  // Lanes with any exported eM# written (eM_indices_to_store != 0 needs a
  // written bit; the export set is uniform, the written bits per lane).
  B.V2(Op::v_and_b32, r.t, Src::S(set), Src::V(WVgpr()));
  B.Cmp(Op::v_cmp_ne_u32, r.acc, Src::U(0), Src::V(r.t));
  B.MaskAnd(reg::kExecLo, exec, Src::S(r.acc));
  B.Branch(Op::s_cbranch_execz, done);
  // all((eA >> uvec4(30, 23, 20, 23)) == uvec4(1, 0x96, 0x4B0, 0x96))
  static const uint32_t kShift[4] = {30, 23, 20, 23},
                        kValue[4] = {1, 0x96, 0x4B0, 0x96};
  for (int c = 0; c < 4; ++c) {
    B.V2(Op::v_lshrrev_b32, r.t, Src::U(kShift[c]), Src::V(uint16_t(eA_ + c)));
    B.Cmp(Op::v_cmp_eq_u32, c ? r.m : r.acc, Src::U(kValue[c]), Src::V(r.t));
    if (c) B.MaskAnd(r.acc, Src::S(r.acc), Src::S(r.m));
  }
  B.MaskAnd(reg::kExecLo, exec, Src::S(r.acc));
  B.Branch(Op::s_cbranch_execz, done);
  // eM0 index (eA.y bits 0:22), stored count clamp(eA.w[0:22] - index, 0, 5),
  // stream base * 4 (eA.x << 2 drops the upper bits).
  B.V2(Op::v_and_b32, r.vidx, Src::U(0x7FFFFFu), Src::V(uint16_t(eA_ + 1)));
  B.V2(Op::v_and_b32, r.vcnt, Src::U(0x7FFFFFu), Src::V(uint16_t(eA_ + 3)));
  B.V2(Op::v_sub_nc_u32, r.vcnt, Src::V(r.vcnt), Src::V(r.vidx));
  B.V3(Op::v_med3_i32, r.vcnt, Src::V(r.vcnt), Src::U(0), Src::U(5));
  B.V2(Op::v_lshlrev_b32, r.vax, Src::U(2), Src::V(eA_));
  // Waterfall over the format word (eA.z): one group per distinct value.
  P.Bind(loop);
  B.V1(Op::v_readfirstlane_b32, r.f, Src::V(uint16_t(eA_ + 2)));
  B.Cmp(Op::v_cmp_eq_u32, r.m, Src::S(r.f), Src::V(uint16_t(eA_ + 2)));
  B.AndSaveExec(r.rest, Src::S(r.m));
  B.MaskMov(r.grp, exec);
  EmitGroup(set);
  B.MaskAndn2(reg::kExecLo, Src::S(r.rest), Src::S(r.grp));
  B.Branch(Op::s_cbranch_execnz, loop);
  P.Bind(done);
}

void MxEmitter::EmitGroup(uint16_t set) {
  Builder& B = b();
  Program& P = host_->P();
  Regs r = MakeRegs(host_->ScratchSgprs(), host_->WorkVgprs());
  int32_t gdone = P.NewLabel();
  // Table entry of the format (bits 8:13), scales by signedness (bit 16).
  // (The table address is set per group: its SGPRs hold the V# at stores.)
  host_->EmitConstAddress(r.tab, Table());
  B.S2(Op::s_bfe_u32, r.t1, Src::S(r.f), Src::U((6u << 16) | 8));
  B.S2(Op::s_lshl_b32, r.t1, Src::S(r.t1), Src::U(6));
  B.Smem(Op::s_load_dwordx8, r.p, r.tab, 0, r.t1);
  B.SC(Op::s_bitcmp1_b32, Src::S(r.f), Src::U(16));
  B.S2(Op::s_cselect_b32, r.t2, Src::U(32), Src::U(48));
  B.S2(Op::s_add_u32, r.t1, Src::S(r.t1), Src::S(r.t2));
  B.Smem(Op::s_load_dwordx4, r.s, r.tab, 0, r.t1);
  // Not an exported format: element size 5, nothing stored.
  B.S2(Op::s_and_b32, r.t1, Src::S(r.p), Src::U(0xFF));
  B.SC(Op::s_cmp_eq_u32, Src::S(r.t1), Src::U(0));
  B.Branch(Op::s_cbranch_scc1, gdone);
  // Normalization (bit 17 clear = normalized): clamp bounds and scales; the
  // unnormalized path is clamp(-inf, +inf) and a scale of 1 (exact).
  B.SC(Op::s_bitcmp1_b32, Src::S(r.f), Src::U(16));
  B.S2(Op::s_cselect_b32, r.t2, Src::F(-1.0f), Src::U(0));
  B.SC(Op::s_bitcmp1_b32, Src::S(r.f), Src::U(17));
  B.S2(Op::s_cselect_b32, r.lo, Src::U(kNegInf), Src::S(r.t2));
  B.S2(Op::s_cselect_b32, r.hi, Src::U(kPosInf), Src::F(1.0f));
  for (int c = 0; c < 4; ++c)
    B.S2(Op::s_cselect_b32, uint16_t(r.s + c), Src::F(1.0f),
         Src::S(uint16_t(r.s + c)));
  // Endian (bits 0:2): 8in64 / 8in128 swap dwords, then 8in32; byte
  // permutation selector 0x03020100 ^ (g * 0x01010101), g = 8in16 1,
  // 8in32 3, 16in32 2, other 0.
  B.S2(Op::s_and_b32, r.t1, Src::S(r.f), Src::U(7));
  B.SC(Op::s_cmp_eq_u32, Src::S(r.t1), Src::U(4));
  B.S2(Op::s_cselect_b32, r.t1, Src::U(2), Src::S(r.t1));
  B.SC(Op::s_cmp_eq_u32, Src::S(r.t1), Src::U(5));
  B.S2(Op::s_cselect_b32, r.t1, Src::U(2), Src::S(r.t1));
  B.SC(Op::s_cmp_gt_u32, Src::S(r.t1), Src::U(3));
  B.S2(Op::s_cselect_b32, r.t1, Src::U(0), Src::S(r.t1));
  B.S2(Op::s_lshr_b32, r.t2, Src::S(r.t1), Src::U(1));
  B.S2(Op::s_xor_b32, r.t1, Src::S(r.t1), Src::S(r.t2));
  B.S2(Op::s_mul_i32, r.t1, Src::S(r.t1), Src::U(0x01010101u));
  B.S2(Op::s_xor_b32, r.sel, Src::S(r.t1), Src::U(0x03020100u));
  // Element 0 address: ((eA.x << 2) + (index << size_log2)) & 0x1FFFFFFF.
  B.S2(Op::s_bfe_u32, r.t1, Src::S(r.p), Src::U((8u << 16) | 8));
  B.V2(Op::v_lshlrev_b32, r.vaddr, Src::S(r.t1), Src::V(r.vidx));
  B.V2(Op::v_add_nc_u32, r.vaddr, Src::V(r.vaddr), Src::V(r.vax));
  B.V2(Op::v_and_b32, r.vaddr, Src::U(0x1FFFFFFFu), Src::V(r.vaddr));
  for (uint32_t i = 0; i < 5; ++i)
    if (eM_written_ >> i & 1) EmitElement(i, set);
  P.Bind(gdone);
}

void MxEmitter::EmitElement(uint32_t i, uint16_t set) {
  Builder& B = b();
  Program& P = host_->P();
  Regs r = MakeRegs(host_->ScratchSgprs(), host_->WorkVgprs());
  uint16_t em = eM_[i];
  int32_t skip = P.NewLabel(), swp = P.NewLabel(), swd = P.NewLabel(),
          kf16 = P.NewLabel(), kf32 = P.NewLabel(), packed = P.NewLabel(),
          uns = P.NewLabel(), cvd = P.NewLabel(), n4 = P.NewLabel(),
          n5 = P.NewLabel();
  // eM# i of the export set, lanes with its written bit and i < count.
  B.SC(Op::s_bitcmp1_b32, Src::S(set), Src::U(i));
  B.Branch(Op::s_cbranch_scc0, skip);
  B.MaskMov(reg::kExecLo, Src::S(r.grp));
  B.Cmp(Op::v_cmp_lt_u32, r.m, Src::U(i), Src::V(r.vcnt));
  B.V2(Op::v_and_b32, r.t, Src::U(1u << i), Src::V(WVgpr()));
  B.Cmp(Op::v_cmp_ne_u32, r.acc, Src::U(0), Src::V(r.t));
  B.MaskAnd(reg::kExecLo, Src::S(r.m), Src::S(r.acc));
  B.Branch(Op::s_cbranch_execz, skip);
  // Red / blue swap (bit 19): zyxw.
  B.SC(Op::s_bitcmp1_b32, Src::S(r.f), Src::U(19));
  B.Branch(Op::s_cbranch_scc1, swp);
  B.Mov(r.c0, Src::V(em));
  B.Mov(r.c2, Src::V(uint16_t(em + 2)));
  B.Branch(Op::s_branch, swd);
  P.Bind(swp);
  B.Mov(r.c0, Src::V(uint16_t(em + 2)));
  B.Mov(r.c2, Src::V(em));
  P.Bind(swd);
  uint16_t C[4] = {r.c0, uint16_t(em + 1), r.c2, uint16_t(em + 3)};
  // Kind.
  B.S2(Op::s_and_b32, r.t1, Src::S(r.p), Src::U(0xFF));
  B.SC(Op::s_cmp_eq_u32, Src::S(r.t1), Src::U(mxtab::kKindF32));
  B.Branch(Op::s_cbranch_scc1, kf32);
  B.SC(Op::s_cmp_eq_u32, Src::S(r.t1), Src::U(mxtab::kKindF16));
  B.Branch(Op::s_cbranch_scc1, kf16);
  // ---- fixed point (pack_8_16_32 / k_16_16_16_16)
  for (int c = 0; c < 4; ++c) {
    uint16_t q = uint16_t(r.q + c);
    // OpIsNan -> 0
    B.Cmp(Op::v_cmp_u_f32, r.m, Src::V(C[c]), Src::V(C[c]));
    B.Cnd(q, Src::V(C[c]), Src::U(0), r.m);
    // FClamp(x, lo, hi) * max (normalized), x * 1 (not)
    B.V3(Op::v_med3_f32, q, Src::V(q), Src::S(r.lo), Src::S(r.hi));
    B.V2(Op::v_mul_f32, q, Src::V(q), Src::S(uint16_t(r.s + c)));
    // + (x < 0 ? -0.5 : 0.5)
    B.V3(Op::v_bfi_b32, r.t, Src::U(0x80000000u), Src::V(q), Src::F(0.5f));
    B.V2(Op::v_add_f32, q, Src::V(q), Src::V(r.t));
  }
  B.SC(Op::s_bitcmp1_b32, Src::S(r.f), Src::U(16));
  B.Branch(Op::s_cbranch_scc0, uns);
  for (int c = 0; c < 4; ++c)
    B.V1(Op::v_cvt_i32_f32, uint16_t(r.q + c), Src::V(uint16_t(r.q + c)));
  B.Branch(Op::s_branch, cvd);
  P.Bind(uns);
  for (int c = 0; c < 4; ++c)
    B.V1(Op::v_cvt_u32_f32, uint16_t(r.q + c), Src::V(uint16_t(r.q + c)));
  P.Bind(cvd);
  // OpBitFieldInsert of components 1..3 at their offsets (masks 0 for
  // missing components); the upper bits stay those of component 0.
  B.V2(Op::v_lshlrev_b32, r.t, Src::S(uint16_t(r.p + 4)), Src::V(uint16_t(r.q + 1)));
  B.V3(Op::v_bfi_b32, r.d, Src::S(uint16_t(r.p + 1)), Src::V(r.t), Src::V(r.q));
  B.V2(Op::v_lshlrev_b32, r.t, Src::S(uint16_t(r.p + 5)), Src::V(uint16_t(r.q + 2)));
  B.V3(Op::v_bfi_b32, r.d, Src::S(uint16_t(r.p + 2)), Src::V(r.t), Src::V(r.d));
  B.V2(Op::v_lshlrev_b32, r.t, Src::S(uint16_t(r.p + 6)), Src::V(uint16_t(r.q + 3)));
  B.V3(Op::v_bfi_b32, r.d, Src::S(uint16_t(r.p + 3)), Src::V(r.t), Src::V(r.d));
  // k_16_16_16_16 dword 1 = BitFieldInsert(z, w, 16, 16).
  B.V2(Op::v_lshlrev_b32, r.t, Src::U(16), Src::V(uint16_t(r.q + 3)));
  B.V3(Op::v_bfi_b32, uint16_t(r.d + 1), Src::U(0xFFFF0000u), Src::V(r.t),
       Src::V(uint16_t(r.q + 2)));
  B.V2(Op::v_and_b32, uint16_t(r.d + 1), Src::S(uint16_t(r.p + 7)),
       Src::V(uint16_t(r.d + 1)));
  B.Mov(uint16_t(r.d + 2), Src::U(0));
  B.Mov(uint16_t(r.d + 3), Src::U(0));
  B.Branch(Op::s_branch, packed);
  // ---- PackFloat16x2ExtendedRange (integer encoding, per component)
  P.Bind(kf16);
  {
    uint16_t mag = r.t, nrm = uint16_t(r.t + 1), sh = uint16_t(r.t + 2),
             den = uint16_t(r.t + 3), rnd = uint16_t(r.t + 4);
    for (int c = 0; c < 4; ++c) {
      uint16_t q = uint16_t(r.q + c);
      B.V2(Op::v_and_b32, mag, Src::U(0x7FFFFFFFu), Src::V(C[c]));
      // normal = min((mag - (112 << 23) + (1 << 12)) >> 13, 0x7FFF)
      B.V2(Op::v_add_nc_u32, nrm, Src::U(0xC8001000u), Src::V(mag));
      B.V2(Op::v_lshrrev_b32, nrm, Src::U(13), Src::V(nrm));
      B.V2(Op::v_min_u32, nrm, Src::U(0x7FFFu), Src::V(nrm));
      // shift = min(126 - (mag >> 23), 31)
      B.V2(Op::v_lshrrev_b32, sh, Src::U(23), Src::V(mag));
      B.V2(Op::v_sub_nc_u32, sh, Src::U(126), Src::V(sh));
      B.V2(Op::v_min_u32, sh, Src::U(31), Src::V(sh));
      // denormal = ((mag & 0x7FFFFF) | 0x800000) + (1 << (shift - 1)) >> shift
      B.V3(Op::v_bfe_u32, den, Src::V(mag), Src::U(0), Src::U(23));
      B.V2(Op::v_or_b32, den, Src::U(0x800000u), Src::V(den));
      B.V2(Op::v_add_nc_u32, rnd, Src::U(0xFFFFFFFFu), Src::V(sh));
      B.V2(Op::v_lshlrev_b32, rnd, Src::V(rnd), Src::U(1));
      B.V2(Op::v_add_nc_u32, den, Src::V(den), Src::V(rnd));
      B.V2(Op::v_lshrrev_b32, den, Src::V(sh), Src::V(den));
      // magnitude >= 0x38800000 ? normal : denormal, | sign
      B.Cmp(Op::v_cmp_le_u32, r.m, Src::U(0x38800000u), Src::V(mag));
      B.Cnd(q, Src::V(den), Src::V(nrm), r.m);
      B.V2(Op::v_lshrrev_b32, rnd, Src::U(16), Src::V(C[c]));
      B.V3(Op::v_and_or_b32, q, Src::V(rnd), Src::U(0x8000u), Src::V(q));
    }
    // dword 0 = x | y << 16 (k_16_FLOAT: y = f16(0) = 0), dword 1 = z | w << 16
    B.V2(Op::v_and_b32, r.t, Src::S(uint16_t(r.p + 1)), Src::V(uint16_t(r.q + 1)));
    B.V3(Op::v_lshl_or_b32, r.d, Src::V(r.t), Src::U(16), Src::V(r.q));
    B.V3(Op::v_lshl_or_b32, uint16_t(r.d + 1), Src::V(uint16_t(r.q + 3)),
         Src::U(16), Src::V(uint16_t(r.q + 2)));
    B.V2(Op::v_and_b32, uint16_t(r.d + 1), Src::S(uint16_t(r.p + 7)),
         Src::V(uint16_t(r.d + 1)));
    B.Mov(uint16_t(r.d + 2), Src::U(0));
    B.Mov(uint16_t(r.d + 3), Src::U(0));
    B.Branch(Op::s_branch, packed);
  }
  // ---- 32-bit floats: the swapped vector as bits (all four dwords).
  P.Bind(kf32);
  for (int c = 0; c < 4; ++c) B.Mov(uint16_t(r.d + c), Src::V(C[c]));
  P.Bind(packed);
  // ---- EndianSwap128Uint4: 8in64 yxwz, 8in128 wzyx, then the 32-bit swap.
  {
    uint16_t d0 = r.d, d1 = uint16_t(r.d + 1), d2 = uint16_t(r.d + 2),
             d3 = uint16_t(r.d + 3), t = r.t;
    B.S2(Op::s_and_b32, r.t1, Src::S(r.f), Src::U(7));
    B.SC(Op::s_cmp_eq_u32, Src::S(r.t1), Src::U(4));
    B.Branch(Op::s_cbranch_scc0, n4);
    B.Mov(t, Src::V(d0)); B.Mov(d0, Src::V(d1)); B.Mov(d1, Src::V(t));
    B.Mov(t, Src::V(d2)); B.Mov(d2, Src::V(d3)); B.Mov(d3, Src::V(t));
    P.Bind(n4);
    B.SC(Op::s_cmp_eq_u32, Src::S(r.t1), Src::U(5));
    B.Branch(Op::s_cbranch_scc0, n5);
    B.Mov(t, Src::V(d0)); B.Mov(d0, Src::V(d3)); B.Mov(d3, Src::V(t));
    B.Mov(t, Src::V(d1)); B.Mov(d1, Src::V(d2)); B.Mov(d2, Src::V(t));
    P.Bind(n5);
    for (int c = 0; c < 4; ++c) {
      uint16_t d = uint16_t(r.d + c);
#ifndef DTM_MUTATE
      B.V3(Op::v_perm_b32, d, Src::V(d), Src::V(d), Src::S(r.sel));
#endif
    }
  }
  // ---- stores by element size (StoreUint32ToSharedMemory); the V# goes
  // into the mask temp + table address quad (both dead here).
  uint16_t vsharp = r.m;
  LoadSmem(vsharp);
  {
    int32_t s1 = P.NewLabel(), s2 = P.NewLabel(), s3 = P.NewLabel(),
            s4 = P.NewLabel();
    B.S2(Op::s_bfe_u32, r.t1, Src::S(r.p), Src::U((8u << 16) | 8));
    // [h4] Lanes whose element would end past the 512 MiB shared memory are
    // dropped (the eM0 address is masked to 0x1FFFFFFF, eM1.. add to it).
    // Edge's SPIR-V stores get that drop from the robust buffer bounds; here
    // the page after the buffer was written: GPU page fault, MEMVIOL at the
    // buffer + 512 MiB (Halo 4 intro, in-engine switch, app killed).
    B.Mov(r.t, Src::U(i + 1));
    B.V2(Op::v_lshlrev_b32, r.t, Src::S(r.t1), Src::V(r.t));
    B.V2(Op::v_add_nc_u32, r.t, Src::V(r.vaddr), Src::V(r.t));
    B.Cmp(Op::v_cmp_ge_u32, r.acc, Src::U(0x20000000u), Src::V(r.t));
    B.MaskAnd(reg::kExecLo, Src::S(reg::kExecLo), Src::S(r.acc));
    B.Branch(Op::s_cbranch_execz, skip);
    B.SC(Op::s_cmp_eq_u32, Src::S(r.t1), Src::U(2));
    B.Branch(Op::s_cbranch_scc1, s2);
    B.SC(Op::s_cmp_eq_u32, Src::S(r.t1), Src::U(4));
    B.Branch(Op::s_cbranch_scc1, s4);
    B.SC(Op::s_cmp_eq_u32, Src::S(r.t1), Src::U(3));
    B.Branch(Op::s_cbranch_scc1, s3);
    B.SC(Op::s_cmp_eq_u32, Src::S(r.t1), Src::U(1));
    B.Branch(Op::s_cbranch_scc1, s1);
    // Sub-dword: AtomicAnd(~mask) then AtomicOr(value & mask) on the dword.
    auto subdword = [&](uint32_t elem_bytes, uint32_t mask) {
      uint16_t a = r.t, sft = uint16_t(r.t + 1), val = uint16_t(r.t + 2),
               msk = uint16_t(r.t + 3);
      if (i) B.V2(Op::v_add_nc_u32, a, Src::U(i * elem_bytes), Src::V(r.vaddr));
      else B.Mov(a, Src::V(r.vaddr));
      B.V2(Op::v_and_b32, sft, Src::U(elem_bytes == 1 ? 3u : 2u), Src::V(a));
      B.V2(Op::v_lshlrev_b32, sft, Src::U(3), Src::V(sft));
      B.V2(Op::v_lshlrev_b32, val, Src::V(sft), Src::V(r.d));
      B.V2(Op::v_lshlrev_b32, msk, Src::V(sft), Src::U(mask));
      B.V2(Op::v_and_b32, val, Src::V(val), Src::V(msk));
      B.V1(Op::v_not_b32, msk, Src::V(msk));
      B.V2(Op::v_and_b32, a, Src::U(0xFFFFFFFCu), Src::V(a));
      B.Mubuf(Op::buffer_atomic_and, msk, a, vsharp, 0, kBufOffen);
      B.Mubuf(Op::buffer_atomic_or, val, a, vsharp, 0, kBufOffen);
    };
    subdword(1, 0xFFu);
    B.Branch(Op::s_branch, skip);
    P.Bind(s1);
    subdword(2, 0xFFFFu);
    B.Branch(Op::s_branch, skip);
    P.Bind(s2);
    B.Mubuf(Op::buffer_store_dword, r.d, r.vaddr, vsharp, 4 * i, kBufOffen);
    B.Branch(Op::s_branch, skip);
    P.Bind(s3);
    B.Mubuf(Op::buffer_store_dwordx2, r.d, r.vaddr, vsharp, 8 * i, kBufOffen);
    B.Branch(Op::s_branch, skip);
    P.Bind(s4);
    B.Mubuf(Op::buffer_store_dwordx4, r.d, r.vaddr, vsharp, 16 * i, kBufOffen);
  }
  P.Bind(skip);
}

}  // namespace dtm
