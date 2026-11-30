// XPS360 Direct translator - opcode table.
#include "xenia/gpu/xps360_dt/dt/builder.h"
#include "xenia/gpu/xps360_dt/dt/isa.h"

namespace dt {

const OpInfo kOpInfo[size_t(Op::kCount)] = {
#define DT_X(name, fmt, code, flags) {#name, Fmt::fmt, code, uint16_t(flags)},
    DT_OPCODES(DT_X)
#undef DT_X
};

Op MirrorCmp(Op op) {
  switch (op) {
    case Op::v_cmp_lt_f32: return Op::v_cmp_gt_f32;
    case Op::v_cmp_gt_f32: return Op::v_cmp_lt_f32;
    case Op::v_cmp_le_f32: return Op::v_cmp_ge_f32;
    case Op::v_cmp_ge_f32: return Op::v_cmp_le_f32;
    case Op::v_cmp_nge_f32: return Op::v_cmp_nle_f32;
    case Op::v_cmp_nle_f32: return Op::v_cmp_nge_f32;
    case Op::v_cmp_ngt_f32: return Op::v_cmp_nlt_f32;
    case Op::v_cmp_nlt_f32: return Op::v_cmp_ngt_f32;
    case Op::v_cmp_lt_i32: return Op::v_cmp_gt_i32;
    case Op::v_cmp_gt_i32: return Op::v_cmp_lt_i32;
    case Op::v_cmp_le_i32: return Op::v_cmp_ge_i32;
    case Op::v_cmp_ge_i32: return Op::v_cmp_le_i32;
    case Op::v_cmp_lt_u32: return Op::v_cmp_gt_u32;
    case Op::v_cmp_gt_u32: return Op::v_cmp_lt_u32;
    case Op::v_cmp_le_u32: return Op::v_cmp_ge_u32;
    case Op::v_cmp_ge_u32: return Op::v_cmp_le_u32;
    default: return op;  // eq, lg, neq, nlg, o, u, ne: symmetric
  }
}

}  // namespace dt
