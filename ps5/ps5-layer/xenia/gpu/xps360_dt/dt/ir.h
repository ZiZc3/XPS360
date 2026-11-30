// XPS360 Direct translator - machine instruction list with physical
// registers (what the emitters build; the passes and the assembler consume).
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>

#include "xenia/gpu/xps360_dt/dt/isa.h"

namespace dt {

// One source operand: a 9-bit operand code (SGPR / special / inline
// constant / literal / VGPR via reg::V) plus VOP3 modifiers.
struct Src {
  uint16_t reg = reg::kInt0;
  bool neg = false, abs = false;
  uint32_t lit = 0;  // value when reg == reg::kLiteral

  static Src V(uint16_t vgpr) { Src s; s.reg = reg::V(vgpr); return s; }
  static Src S(uint16_t sgpr) { Src s; s.reg = sgpr; return s; }
  static Src Code(uint16_t code) { Src s; s.reg = code; return s; }
  // Integer constant: inline when -16..64, else literal.
  static Src U(uint32_t v) {
    Src s;
    int32_t i = int32_t(v);
    if (i >= 0 && i <= 64) s.reg = uint16_t(128 + i);
    else if (i < 0 && i >= -16) s.reg = uint16_t(192 - i);
    else { s.reg = reg::kLiteral; s.lit = v; }
    return s;
  }
  // Float constant for float operations: inline when one of the hardware
  // float inline constants (or +0), else literal.
  static Src F(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    Src s;
    switch (b) {
      case 0x00000000u: s.reg = reg::kInt0; return s;
      case 0x3F000000u: s.reg = reg::kF05; return s;
      case 0xBF000000u: s.reg = reg::kFM05; return s;
      case 0x3F800000u: s.reg = reg::kF1; return s;
      case 0xBF800000u: s.reg = reg::kFM1; return s;
      case 0x40000000u: s.reg = reg::kF2; return s;
      case 0xC0000000u: s.reg = reg::kFM2; return s;
      case 0x40800000u: s.reg = reg::kF4; return s;
      case 0xC0800000u: s.reg = reg::kFM4; return s;
      case 0x3E22F983u: s.reg = reg::kInvPi2; return s;
      default: s.reg = reg::kLiteral; s.lit = b; return s;
    }
  }
  static Src FBits(uint32_t b) { float f; std::memcpy(&f, &b, 4); return F(f); }
  Src Neg(bool n = true) const { Src s = *this; s.neg ^= n; return s; }
  Src Abs() const { Src s = *this; s.abs = true; s.neg = false; return s; }
  bool IsVgpr() const { return reg::IsVgpr(reg); }
  bool IsLiteral() const { return reg == reg::kLiteral; }
  bool HasMods() const { return neg || abs; }
  bool operator==(const Src& o) const {
    return reg == o.reg && neg == o.neg && abs == o.abs &&
           (reg != reg::kLiteral || lit == o.lit);
  }
};

// Auxiliary flag bits (meaning depends on the format).
enum : uint16_t {
  // MUBUF / MTBUF
  kBufOffen = 1 << 0, kBufIdxen = 1 << 1, kBufGlc = 1 << 2, kBufDlc = 1 << 3,
  kBufSlc = 1 << 4,
  // EXP
  kExpDone = 1 << 4, kExpVm = 1 << 5, kExpCompr = 1 << 6,  // bits 0-3 = en
  // SMEM
  kSmemGlc = 1 << 0, kSmemDlc = 1 << 1,
  // MIMG: dmask bits 0-3, dim bits 4-6, unorm bit 7, a16 bit 8, d16 bit 9
  kMimgUnorm = 1 << 7,
  // [dtf hook H1] VOP1 / VOP2: DPP16 on src0 (imm = DppImm(...)); src0 and
  // src1 must be VGPRs, modifiers go into the DPP dword.
  kValuDpp = 1 << 15,
};

// [dtf hook H1] DPP16 control in Inst::imm: dpp_ctrl [8:0], bound_ctrl [9],
// fi [10], bank_mask [19:16], row_mask [23:20].
constexpr uint32_t DppImm(uint32_t ctrl, bool bound_ctrl = true,
                          bool fi = false, uint32_t row_mask = 0xF,
                          uint32_t bank_mask = 0xF) {
  return (ctrl & 0x1FF) | (bound_ctrl ? 1u << 9 : 0) | (fi ? 1u << 10 : 0) |
         ((bank_mask & 0xF) << 16) | ((row_mask & 0xF) << 20);
}
// quad_perm:[a,b,c,d] dpp_ctrl value.
constexpr uint32_t DppQuadPerm(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  return (a & 3) | ((b & 3) << 2) | ((c & 3) << 4) | ((d & 3) << 6);
}

struct Inst {
  Op op = Op::s_nop;
  // Destination: VGPR (reg::V) / SGPR / lane mask (VOPC: VCC or SGPR base).
  // VMEM/DS: vdata (also for stores). SMEM: sdata.
  uint16_t dst = 0;
  uint8_t nsrc = 0;
  bool clamp = false;
  uint16_t aux = 0;
  uint32_t imm = 0;      // SOPP/SOPK simm16, SMEM/MUBUF offset, EXP target,
                         // VINTRP attr (chan in aux), MTBUF format
  int32_t label = -1;    // branch target label
  Src src[4];
};

// Program: instructions + labels. Owned by a translator; vectors keep their
// capacity between shaders (no allocation per instruction in steady state).
struct Program {
  std::vector<Inst> insts;
  std::vector<int32_t> labels;  // label id -> instruction index (or -1)
  void Clear() {
    insts.clear();
    labels.clear();
  }
  int32_t NewLabel() {
    labels.push_back(-1);
    return int32_t(labels.size() - 1);
  }
  void Bind(int32_t label) { labels[size_t(label)] = int32_t(insts.size()); }
};

}  // namespace dt
