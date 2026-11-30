// XPS360 Direct translator - instruction builder (physical registers).
// Emits into a Program; picks nothing about encodings (the assembler chooses
// VOP1/VOP2/VOPC vs VOP3), but legalizes the gfx10 constant bus (at most two
// scalar values - SGPRs or one literal - per VALU instruction) by moving the
// excess into scratch VGPRs given by the caller.
#pragma once
#include <cstdint>

#include "xenia/gpu/xps360_dt/dt/ir.h"

namespace dt {

class Builder {
 public:
  Builder() = default;
  void Init(Program* p, bool wave64, uint16_t scratch_vgpr0,
            uint16_t scratch_vgpr1) {
    p_ = p;
    wave64_ = wave64;
    scratch_[0] = scratch_vgpr0;
    scratch_[1] = scratch_vgpr1;
  }
  bool wave64() const { return wave64_; }
  Program& program() { return *p_; }

  // Lane-mask register helpers (wave64: SGPR pairs, wave32: single SGPRs).
  uint16_t vcc() const { return reg::kVccLo; }
  uint16_t exec() const { return reg::kExecLo; }
  Op MaskOp(Op b32, Op b64) const { return wave64_ ? b64 : b32; }

  Inst& Emit(Op op) {
    p_->insts.emplace_back();
    Inst& i = p_->insts.back();
    i.op = op;
    return i;
  }

  // ---- VALU
  // Generic VALU: VOP1 (1 source), VOP2 (2), VOP3 (2-3). vdst is a VGPR index.
  Inst& Valu(Op op, uint16_t vdst, Src a, Src b = Src(), Src c = Src(),
             int nsrc = -1, bool clamp = false) {
    if (nsrc < 0) {
      Fmt f = Info(op).fmt;
      nsrc = f == Fmt::VOP1 ? 1 : (f == Fmt::VOP2 ? 2 : 3);
    }
    Src s[3] = {a, b, c};
    Legalize(s, nsrc);
    Inst& i = Emit(op);
    i.dst = reg::V(vdst);
    i.nsrc = uint8_t(nsrc);
    for (int k = 0; k < nsrc; ++k) i.src[k] = s[k];
    i.clamp = clamp;
    return i;
  }
  Inst& V1(Op op, uint16_t vdst, Src a, bool clamp = false) {
    return Valu(op, vdst, a, Src(), Src(), 1, clamp);
  }
  Inst& V2(Op op, uint16_t vdst, Src a, Src b, bool clamp = false) {
    return Valu(op, vdst, a, b, Src(), 2, clamp);
  }
  Inst& V3(Op op, uint16_t vdst, Src a, Src b, Src c, bool clamp = false) {
    return Valu(op, vdst, a, b, c, 3, clamp);
  }
  // [dtf hook H1] DPP16 VOP1 / VOP2 (src0 read through the DPP lane select;
  // both sources VGPRs; imm = DppImm(...)).
  Inst& Dpp(Op op, uint16_t vdst, Src a, Src b, uint32_t dpp_imm) {
    Inst& i = Emit(op);
    i.dst = reg::V(vdst);
    i.nsrc = Info(op).fmt == Fmt::VOP1 ? 1 : 2;
    i.src[0] = a;
    i.src[1] = b;
    i.aux = kValuDpp;
    i.imm = dpp_imm;
    return i;
  }
  // Move; float sign modifiers become bit operations (FAbs / FNegate are
  // exact sign-bit edits, the same bits ACO gets by folding modifiers).
  Inst& Mov(uint16_t vdst, Src a) {
    if (!a.HasMods()) return V1(Op::v_mov_b32, vdst, a);
    Src s = a;
    s.neg = s.abs = false;
    if (a.abs && a.neg) return V2(Op::v_or_b32, vdst, Src::U(0x80000000u), s);
    if (a.abs) return V2(Op::v_and_b32, vdst, Src::U(0x7FFFFFFFu), s);
    return V2(Op::v_xor_b32, vdst, Src::U(0x80000000u), s);
  }
  // v_cndmask_b32 vdst, f (mask bit 0), t (mask bit 1), mask.
  Inst& Cnd(uint16_t vdst, Src f, Src t, uint16_t mask) {
    // The lane mask is an SGPR read too: one constant-bus slot is left.
    Src s[3] = {f, t, Src::S(mask)};
    Legalize(s, 2, mask);
    Inst& i = Emit(Op::v_cndmask_b32);
    i.dst = reg::V(vdst);
    i.nsrc = 3;
    i.src[0] = s[0];
    i.src[1] = s[1];
    i.src[2] = s[2];
    return i;
  }
  // VOPC compare into a lane mask (VCC or an SGPR / pair).
  Inst& Cmp(Op op, uint16_t sdst, Src a, Src b) {
    Src s[2] = {a, b};
    Legalize(s, 2);
    Inst& i = Emit(op);
    i.dst = sdst;
    i.nsrc = 2;
    i.src[0] = s[0];
    i.src[1] = s[1];
    return i;
  }

  // ---- SALU
  Inst& S1(Op op, uint16_t sdst, Src a) {
    Inst& i = Emit(op);
    i.dst = sdst;
    i.nsrc = 1;
    i.src[0] = a;
    return i;
  }
  Inst& S2(Op op, uint16_t sdst, Src a, Src b) {
    Inst& i = Emit(op);
    i.dst = sdst;
    i.nsrc = 2;
    i.src[0] = a;
    i.src[1] = b;
    return i;
  }
  Inst& SC(Op op, Src a, Src b) {
    Inst& i = Emit(op);
    i.nsrc = 2;
    i.src[0] = a;
    i.src[1] = b;
    return i;
  }
  Inst& SK(Op op, uint16_t sdst, uint16_t simm) {
    Inst& i = Emit(op);
    i.dst = sdst;
    i.imm = simm;
    return i;
  }
  Inst& SP(Op op, uint16_t simm = 0) {
    Inst& i = Emit(op);
    i.imm = simm;
    return i;
  }
  Inst& Branch(Op op, int32_t label) {
    Inst& i = Emit(op);
    i.label = label;
    return i;
  }
  // Lane-mask moves / logic with the wave size's width.
  Inst& MaskMov(uint16_t d, Src a) {
    return S1(MaskOp(Op::s_mov_b32, Op::s_mov_b64), d, a);
  }
  Inst& MaskAnd(uint16_t d, Src a, Src b) {
    return S2(MaskOp(Op::s_and_b32, Op::s_and_b64), d, a, b);
  }
  Inst& MaskOr(uint16_t d, Src a, Src b) {
    return S2(MaskOp(Op::s_or_b32, Op::s_or_b64), d, a, b);
  }
  Inst& MaskAndn2(uint16_t d, Src a, Src b) {
    return S2(MaskOp(Op::s_andn2_b32, Op::s_andn2_b64), d, a, b);
  }
  Inst& MaskOrn2(uint16_t d, Src a, Src b) {
    return S2(MaskOp(Op::s_orn2_b32, Op::s_orn2_b64), d, a, b);
  }
  Inst& MaskXor(uint16_t d, Src a, Src b) {
    return S2(MaskOp(Op::s_xor_b32, Op::s_xor_b64), d, a, b);
  }
  Inst& MaskNot(uint16_t d, Src a) {
    return S1(MaskOp(Op::s_not_b32, Op::s_not_b64), d, a);
  }
  Inst& MaskWqm(uint16_t d, Src a) {
    return S1(MaskOp(Op::s_wqm_b32, Op::s_wqm_b64), d, a);
  }
  Inst& AndSaveExec(uint16_t d, Src a) {
    return S1(MaskOp(Op::s_and_saveexec_b32, Op::s_and_saveexec_b64), d, a);
  }
  // exec = exec & ~a (s_andn1_saveexec: EXEC = ~S0 & EXEC).
  Inst& AndNotSaveExec(uint16_t d, Src a) {
    return S1(MaskOp(Op::s_andn1_saveexec_b32, Op::s_andn1_saveexec_b64), d,
              a);
  }
  // Full lane mask constant.
  Src AllLanes() const { return Src::Code(reg::kIntM1); }

  // ---- SMEM: sbase = SGPR pair (address) or quad (buffer descriptor).
  Inst& Smem(Op op, uint16_t sdata, uint16_t sbase, uint32_t offset,
             uint16_t soffset = reg::kNull) {
    Inst& i = Emit(op);
    i.dst = sdata;
    i.nsrc = 2;
    i.src[0] = Src::S(sbase);
    i.src[1] = Src::Code(soffset);
    i.imm = offset;
    return i;
  }
  // ---- MUBUF (vdata VGPR index, vaddr VGPR index, srsrc SGPR quad base).
  Inst& Mubuf(Op op, uint16_t vdata, uint16_t vaddr, uint16_t srsrc,
              uint32_t offset, uint16_t flags, uint16_t soffset = reg::kInt0) {
    Inst& i = Emit(op);
    i.dst = reg::V(vdata);
    i.nsrc = 3;
    i.src[0] = Src::V(vaddr);
    i.src[1] = Src::S(srsrc);
    i.src[2] = Src::Code(soffset);
    i.imm = offset;
    i.aux = flags;
    return i;
  }
  // ---- MIMG (non-NSA): vaddr = first address VGPR.
  Inst& Mimg(Op op, uint16_t vdata, uint16_t vaddr, uint16_t srsrc,
             uint16_t ssamp, uint8_t dmask, uint8_t dim, uint16_t flags = 0) {
    Inst& i = Emit(op);
    i.dst = reg::V(vdata);
    i.nsrc = 3;
    i.src[0] = Src::V(vaddr);
    i.src[1] = Src::S(srsrc);
    i.src[2] = Src::S(ssamp);
    i.aux = uint16_t((dmask & 0xF) | ((dim & 7) << 4) | flags);
    return i;
  }
  // ---- EXP
  Inst& Exp(uint8_t target, uint8_t en, const uint16_t* vgprs, bool done,
            bool vm) {
    Inst& i = Emit(Op::exp);
    i.imm = target;
    i.nsrc = 4;
    for (int k = 0; k < 4; ++k) i.src[k] = Src::V(vgprs[k]);
    i.aux = uint16_t((en & 0xF) | (done ? kExpDone : 0) | (vm ? kExpVm : 0));
    return i;
  }
  // ---- VINTRP (M0 = primitive mask / attribute base, set by the caller).
  Inst& Vintrp(Op op, uint16_t vdst, uint16_t vsrc, uint8_t attr,
               uint8_t chan) {
    Inst& i = Emit(op);
    i.dst = reg::V(vdst);
    i.nsrc = 1;
    i.src[0] = Src::V(vsrc);
    i.imm = attr;
    i.aux = chan;
    return i;
  }
  // ---- DS
  Inst& Ds(Op op, uint16_t vdst, uint16_t addr, uint16_t data0,
           uint16_t offset) {
    Inst& i = Emit(op);
    i.dst = reg::V(vdst);
    i.nsrc = 2;
    i.src[0] = Src::V(addr);
    i.src[1] = Src::V(data0);
    i.imm = offset;
    return i;
  }

  // Constant bus legalization (gfx10: two scalar values, one literal value).
  void Legalize(Src* s, int n, int reserved_sgpr = -1) {
    uint16_t sg[3];
    int nsg = 0;
    if (reserved_sgpr >= 0) sg[nsg++] = uint16_t(reserved_sgpr);
    bool have_lit = false;
    uint32_t lit = 0;
    int used_scratch = 0;
    for (int k = 0; k < n; ++k) {
      if (!reg::UsesConstantBus(s[k].reg)) continue;
      bool ok;
      if (s[k].reg == reg::kLiteral) {
        if (have_lit) {
          ok = lit == s[k].lit;
        } else {
          ok = nsg < 2;
          if (ok) { have_lit = true; lit = s[k].lit; sg[nsg++] = 0xFFFF; }
        }
      } else {
        ok = false;
        for (int j = 0; j < nsg; ++j) ok |= sg[j] == s[k].reg;
        if (!ok && nsg < 2) { sg[nsg++] = s[k].reg; ok = true; }
      }
      if (ok) continue;
      Src m = s[k];
      m.neg = m.abs = false;
      uint16_t t = scratch_[used_scratch++ & 1];
      Inst& i = Emit(Op::v_mov_b32);
      i.dst = reg::V(t);
      i.nsrc = 1;
      i.src[0] = m;
      Src r = Src::V(t);
      r.neg = s[k].neg;
      r.abs = s[k].abs;
      s[k] = r;
      ++moves_;
    }
  }
  uint32_t legalization_moves() const { return moves_; }

 private:
  Program* p_ = nullptr;
  bool wave64_ = true;
  uint16_t scratch_[2] = {0, 0};
  uint32_t moves_ = 0;
};

// Mirrored compare (a op b == b mirror(op) a).
Op MirrorCmp(Op op);

}  // namespace dt
