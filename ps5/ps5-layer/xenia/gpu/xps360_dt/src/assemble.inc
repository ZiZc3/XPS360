// XPS360 Direct translator - gfx10.3 encoder.
#include <cstring>

#include "xenia/gpu/xps360_dt/dt/builder.h"
#include "xenia/gpu/xps360_dt/dt/passes.h"

namespace dt {
namespace {

enum class VForm : uint8_t { kVop1, kVop2, kVopc, kVop3 };

struct VEnc {
  VForm form;
  uint16_t code;  // opcode in the chosen form
  Src s[3];
  int n;
};

bool NoMods(const Src& s) { return !s.neg && !s.abs; }

VEnc ChooseValu(const Inst& in) {
  const OpInfo& oi = Info(in.op);
  VEnc e;
  e.n = in.nsrc;
  for (int k = 0; k < 3; ++k) e.s[k] = in.src[k];
  bool mods = false;
  for (int k = 0; k < e.n; ++k) mods |= !NoMods(e.s[k]);
  switch (oi.fmt) {
    case Fmt::VOP1:
      if (!mods && !in.clamp) { e.form = VForm::kVop1; e.code = oi.code; }
      else { e.form = VForm::kVop3; e.code = uint16_t(0x180 + oi.code); }
      return e;
    case Fmt::VOP2: {
      if (in.op == Op::v_cndmask_b32) {
        if (!mods && e.s[2].reg == reg::kVccLo && e.s[1].IsVgpr()) {
          e.form = VForm::kVop2; e.code = oi.code; e.n = 2;
        } else {
          e.form = VForm::kVop3; e.code = uint16_t(0x100 + oi.code);
        }
        return e;
      }
      if (!mods && !in.clamp) {
        if (!e.s[1].IsVgpr() && e.s[0].IsVgpr() &&
            (oi.flags & kOpCommutative))
          std::swap(e.s[0], e.s[1]);
        if (e.s[1].IsVgpr()) { e.form = VForm::kVop2; e.code = oi.code; return e; }
      }
      e.form = VForm::kVop3;
      e.code = uint16_t(0x100 + oi.code);
      return e;
    }
    case Fmt::VOPC: {
      Op op = in.op;
      if (!mods && in.dst == reg::kVccLo) {
        if (!e.s[1].IsVgpr() && e.s[0].IsVgpr()) {
          std::swap(e.s[0], e.s[1]);
          op = MirrorCmp(op);
        }
        if (e.s[1].IsVgpr()) {
          e.form = VForm::kVopc;
          e.code = Info(op).code;
          return e;
        }
      }
      e.form = VForm::kVop3;
      e.code = oi.code;
      return e;
    }
    default:
      e.form = VForm::kVop3;
      e.code = oi.code;
      return e;
  }
}

bool HasLiteral(const Src* s, int n, uint32_t* lit) {
  for (int k = 0; k < n; ++k)
    if (s[k].reg == reg::kLiteral) { *lit = s[k].lit; return true; }
  return false;
}

uint32_t SmemDwords(Op op) {
  switch (op) {
    case Op::s_load_dword: case Op::s_buffer_load_dword: return 1;
    case Op::s_load_dwordx2: case Op::s_buffer_load_dwordx2: return 2;
    case Op::s_load_dwordx4: case Op::s_buffer_load_dwordx4: return 4;
    case Op::s_load_dwordx8: case Op::s_buffer_load_dwordx8: return 8;
    default: return 16;
  }
}

}  // namespace

uint32_t EncodedSize(const Inst& in) {
  const OpInfo& oi = Info(in.op);
  uint32_t lit;
  switch (oi.fmt) {
    case Fmt::SOP1: case Fmt::SOP2: case Fmt::SOPC:
      return 1 + (HasLiteral(in.src, in.nsrc, &lit) ? 1 : 0);
    case Fmt::SOPK: case Fmt::SOPP: case Fmt::VINTRP:
      return 1;
    case Fmt::SMEM: case Fmt::DS: case Fmt::MUBUF: case Fmt::MTBUF:
    case Fmt::MIMG: case Fmt::EXP:
      return 2;
    default: {
      if (in.aux & kValuDpp) return 2;  // [dtf hook H1] VOP1/VOP2 + DPP16
      VEnc e = ChooseValu(in);
      uint32_t base = e.form == VForm::kVop3 ? 2 : 1;
      return base + (HasLiteral(e.s, e.n, &lit) ? 1 : 0);
    }
  }
}

static bool EncodeOne(const Inst& in, std::vector<uint32_t>& w,
                      int32_t branch_rel) {
  const OpInfo& oi = Info(in.op);
  uint32_t lit = 0;
  bool has_lit;
  switch (oi.fmt) {
    case Fmt::SOP1:
      has_lit = HasLiteral(in.src, 1, &lit);
      w.push_back((0x17Du << 23) | (uint32_t(in.dst & 0x7F) << 16) |
                  (uint32_t(oi.code) << 8) | (in.nsrc ? in.src[0].reg & 0xFF : 0));
      if (has_lit) w.push_back(lit);
      return true;
    case Fmt::SOP2:
      has_lit = HasLiteral(in.src, 2, &lit);
      w.push_back((2u << 30) | (uint32_t(oi.code) << 23) |
                  (uint32_t(in.dst & 0x7F) << 16) |
                  (uint32_t(in.src[1].reg & 0xFF) << 8) | (in.src[0].reg & 0xFF));
      if (has_lit) w.push_back(lit);
      return true;
    case Fmt::SOPC:
      has_lit = HasLiteral(in.src, 2, &lit);
      w.push_back((0x17Eu << 23) | (uint32_t(oi.code) << 16) |
                  (uint32_t(in.src[1].reg & 0xFF) << 8) | (in.src[0].reg & 0xFF));
      if (has_lit) w.push_back(lit);
      return true;
    case Fmt::SOPK:
      w.push_back((0xBu << 28) | (uint32_t(oi.code) << 23) |
                  (uint32_t(in.dst & 0x7F) << 16) | (in.imm & 0xFFFF));
      return true;
    case Fmt::SOPP: {
      uint32_t imm = in.imm & 0xFFFF;
      if (oi.flags & kOpBranch) {
        if (branch_rel < -32768 || branch_rel > 32767) return false;
        imm = uint32_t(branch_rel) & 0xFFFF;
      }
      w.push_back((0x17Fu << 23) | (uint32_t(oi.code) << 16) | imm);
      return true;
    }
    case Fmt::SMEM: {
      uint32_t soff = in.src[1].reg & 0x7F;
      w.push_back((0x3Du << 26) | (uint32_t(oi.code) << 18) |
                  ((in.aux & kSmemGlc) ? 1u << 16 : 0) |
                  ((in.aux & kSmemDlc) ? 1u << 14 : 0) |
                  (uint32_t(in.dst & 0x7F) << 6) | ((in.src[0].reg & 0x7F) >> 1));
      w.push_back((soff << 25) | (in.imm & 0x1FFFFF));
      return true;
    }
    case Fmt::VINTRP:
      w.push_back((0x32u << 26) | (uint32_t(in.dst - reg::kVgpr0) << 18) |
                  (uint32_t(oi.code) << 16) | ((in.imm & 0x3F) << 10) |
                  ((in.aux & 3) << 8) | ((in.src[0].reg - reg::kVgpr0) & 0xFF));
      return true;
    case Fmt::DS:
      w.push_back((0x36u << 26) | (uint32_t(oi.code) << 18) | (in.imm & 0xFFFF));
      {
        bool store = (oi.flags & kOpStore) != 0;
        bool has_data = store || in.op == Op::ds_bpermute_b32;
        w.push_back((store ? 0u : uint32_t((in.dst - reg::kVgpr0) & 0xFF) << 24) |
                    (has_data ? uint32_t((in.src[1].reg - reg::kVgpr0) & 0xFF) << 8 : 0u) |
                    ((in.src[0].reg - reg::kVgpr0) & 0xFF));
      }
      return true;
    case Fmt::MUBUF:
      w.push_back((0x38u << 26) | ((uint32_t(oi.code) & 0x7F) << 18) |
                  ((uint32_t(oi.code) >> 7) << 25) |
                  ((in.aux & kBufDlc) ? 1u << 15 : 0) |
                  ((in.aux & kBufGlc) ? 1u << 14 : 0) |
                  ((in.aux & kBufIdxen) ? 1u << 13 : 0) |
                  ((in.aux & kBufOffen) ? 1u << 12 : 0) | (in.imm & 0xFFF));
      w.push_back((uint32_t(in.src[2].reg & 0xFF) << 24) |
                  ((in.aux & kBufSlc) ? 1u << 22 : 0) |
                  (uint32_t((in.src[1].reg & 0x7F) >> 2) << 16) |
                  (uint32_t((in.dst - reg::kVgpr0) & 0xFF) << 8) |
                  ((in.src[0].reg - reg::kVgpr0) & 0xFF));
      return true;
    case Fmt::MTBUF:
      // aux format: buffer flags; dfmt/nfmt unified format in bits [6:0] of
      // the upper half of imm (imm = offset | format << 16).
      w.push_back((0x3Au << 26) | (((in.imm >> 16) & 0x7F) << 19) |
                  ((uint32_t(oi.code) & 7) << 16) |
                  ((in.aux & kBufDlc) ? 1u << 15 : 0) |
                  ((in.aux & kBufGlc) ? 1u << 14 : 0) |
                  ((in.aux & kBufIdxen) ? 1u << 13 : 0) |
                  ((in.aux & kBufOffen) ? 1u << 12 : 0) | (in.imm & 0xFFF));
      w.push_back((uint32_t(in.src[2].reg & 0xFF) << 24) |
                  ((in.aux & kBufSlc) ? 1u << 22 : 0) |
                  (((uint32_t(oi.code) >> 3) & 1) << 21) |
                  (uint32_t((in.src[1].reg & 0x7F) >> 2) << 16) |
                  (uint32_t((in.dst - reg::kVgpr0) & 0xFF) << 8) |
                  ((in.src[0].reg - reg::kVgpr0) & 0xFF));
      return true;
    case Fmt::MIMG:
      w.push_back((0x3Cu << 26) | ((uint32_t(oi.code) & 0x7F) << 18) |
                  ((in.aux & kMimgUnorm) ? 1u << 12 : 0) |
                  (uint32_t(in.aux & 0xF) << 8) |
                  (uint32_t((in.aux >> 4) & 7) << 3) |
                  ((uint32_t(oi.code) >> 7) & 1));
      w.push_back(((oi.flags & kOpSample) ? uint32_t((in.src[2].reg & 0x7F) >> 2) << 21 : 0u) |
                  (uint32_t((in.src[1].reg & 0x7F) >> 2) << 16) |
                  (uint32_t((in.dst - reg::kVgpr0) & 0xFF) << 8) |
                  ((in.src[0].reg - reg::kVgpr0) & 0xFF));
      return true;
    case Fmt::EXP: {
      w.push_back((0x3Eu << 26) | ((in.aux & kExpVm) ? 1u << 12 : 0) |
                  ((in.aux & kExpDone) ? 1u << 11 : 0) |
                  ((in.aux & kExpCompr) ? 1u << 10 : 0) |
                  ((in.imm & 0x3F) << 4) | (in.aux & 0xF));
      uint32_t v = 0;
      for (int k = 0; k < 4; ++k)
        v |= uint32_t((in.src[k].reg - reg::kVgpr0) & 0xFF) << (8 * k);
      w.push_back(v);
      return true;
    }
    default:
      break;
  }
  // VALU
  uint32_t vdst = in.dst >= reg::kVgpr0 ? uint32_t(in.dst - reg::kVgpr0)
                                        : uint32_t(in.dst);
  if (in.aux & kValuDpp) {
    // [dtf hook H1] DPP16: src0 field = 0xFA, then the DPP dword (src0 VGPR,
    // dpp_ctrl, fi, bound_ctrl, src0/src1 neg/abs, bank/row masks).
    if (!in.src[0].IsVgpr()) return false;
    if (oi.fmt == Fmt::VOP1) {
      w.push_back((0x3Fu << 25) | ((vdst & 0xFF) << 17) |
                  (uint32_t(oi.code) << 9) | 0xFAu);
    } else if (oi.fmt == Fmt::VOP2) {
      if (!in.src[1].IsVgpr()) return false;
      w.push_back((uint32_t(oi.code) << 25) | ((vdst & 0xFF) << 17) |
                  (uint32_t((in.src[1].reg - reg::kVgpr0) & 0xFF) << 9) | 0xFAu);
    } else {
      return false;
    }
    uint32_t c = in.imm;
    w.push_back(uint32_t((in.src[0].reg - reg::kVgpr0) & 0xFF) |
                ((c & 0x1FF) << 8) | (((c >> 10) & 1) << 18) |
                (((c >> 9) & 1) << 19) | (in.src[0].neg ? 1u << 20 : 0) |
                (in.src[0].abs ? 1u << 21 : 0) |
                (oi.fmt == Fmt::VOP2 && in.src[1].neg ? 1u << 22 : 0) |
                (oi.fmt == Fmt::VOP2 && in.src[1].abs ? 1u << 23 : 0) |
                (((c >> 16) & 0xF) << 24) | (((c >> 20) & 0xF) << 28));
    return true;
  }
  VEnc e = ChooseValu(in);
  has_lit = HasLiteral(e.s, e.n, &lit);
  switch (e.form) {
    case VForm::kVop1:
      w.push_back((0x3Fu << 25) | ((vdst & 0xFF) << 17) |
                  (uint32_t(e.code) << 9) | (e.s[0].reg & 0x1FF));
      break;
    case VForm::kVop2:
      w.push_back((uint32_t(e.code) << 25) | ((vdst & 0xFF) << 17) |
                  (uint32_t((e.s[1].reg - reg::kVgpr0) & 0xFF) << 9) |
                  (e.s[0].reg & 0x1FF));
      break;
    case VForm::kVopc:
      w.push_back((0x3Eu << 25) | (uint32_t(e.code) << 17) |
                  (uint32_t((e.s[1].reg - reg::kVgpr0) & 0xFF) << 9) |
                  (e.s[0].reg & 0x1FF));
      break;
    case VForm::kVop3: {
      uint32_t absm = 0, negm = 0;
      for (int k = 0; k < e.n; ++k) {
        absm |= e.s[k].abs ? 1u << k : 0;
        negm |= e.s[k].neg ? 1u << k : 0;
      }
      w.push_back((0x35u << 26) | (uint32_t(e.code) << 16) |
                  (in.clamp ? 1u << 15 : 0) | (absm << 8) | (vdst & 0xFF));
      uint32_t s0 = e.n > 0 ? e.s[0].reg & 0x1FF : 0;
      uint32_t s1 = e.n > 1 ? e.s[1].reg & 0x1FF : 0;
      uint32_t s2 = e.n > 2 ? e.s[2].reg & 0x1FF : 0;
      w.push_back((negm << 29) | (s2 << 18) | (s1 << 9) | s0);
      break;
    }
  }
  if (has_lit) w.push_back(lit);
  return true;
}

bool Assemble(const Program& p, std::vector<uint32_t>& out, AsmStats* st,
              std::vector<uint32_t>& offs) {
  out.clear();
  offs.resize(p.insts.size() + 1);
  uint32_t pos = 0;
  for (size_t i = 0; i < p.insts.size(); ++i) {
    offs[i] = pos;
    pos += EncodedSize(p.insts[i]);
  }
  offs[p.insts.size()] = pos;
  out.reserve(pos);
  for (size_t i = 0; i < p.insts.size(); ++i) {
    const Inst& in = p.insts[i];
    int32_t rel = 0;
    if ((Info(in.op).flags & kOpBranch) && in.label >= 0) {
      int32_t t = p.labels[size_t(in.label)];
      if (t < 0) return false;
      rel = int32_t(offs[size_t(t)]) - int32_t(offs[i] + 1);
    }
    if (!EncodeOne(in, out, rel)) return false;
    if (st) {
      ++st->instrs;
      switch (Info(in.op).fmt) {
        case Fmt::SOPP:
          if (Info(in.op).flags & kOpBranch) ++st->branch;
          else if (in.op == Op::s_waitcnt) ++st->waits;
          else if (in.op == Op::s_nop) ++st->nops;
          else ++st->salu;
          break;
        case Fmt::SOP1: case Fmt::SOP2: case Fmt::SOPC: case Fmt::SOPK:
          ++st->salu; break;
        case Fmt::SMEM: ++st->smem; break;
        case Fmt::MUBUF: case Fmt::MTBUF: case Fmt::MIMG: case Fmt::DS:
          ++st->vmem; break;
        case Fmt::EXP: ++st->exp; break;
        default: ++st->valu; break;
      }
    }
  }
  return true;
}

}  // namespace dt
