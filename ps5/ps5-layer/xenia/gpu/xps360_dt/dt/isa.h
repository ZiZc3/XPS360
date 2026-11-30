// XPS360 Direct translator - gfx10.3 (RDNA2) instruction set subset.
// Every opcode the emitters use, with its encoding format and gfx10 opcode
// number. The numbers are checked against LLVM's gfx1030 assembler by
// test/enc_check (all entries, both directions).
#pragma once
#include <cstdint>

namespace dt {

enum class Fmt : uint8_t {
  SOP1, SOP2, SOPK, SOPC, SOPP, SMEM,
  VOP1, VOP2, VOP3, VOPC, VINTRP, DS, MUBUF, MTBUF, MIMG, EXP,
};

// Flags.
enum : uint16_t {
  kOpCommutative = 1 << 0,   // VOP2: src0/src1 may be swapped
  kOpFloat = 1 << 1,         // float operands: float inline constants
  kOpWritesScc = 1 << 2,
  kOpReadsScc = 1 << 3,
  kOpDst64 = 1 << 4,         // 64-bit scalar destination
  kOpSrc64 = 1 << 5,         // 64-bit scalar sources
  kOpBranch = 1 << 6,        // SOPP with a PC-relative target
  kOpNoDst = 1 << 7,
  kOpReadsVcc = 1 << 8,      // VOP2 v_cndmask (implicit VCC)
  kOpVop3Only = 1 << 9,      // VOP3 opcode without a VOP1/2/C form
  kOpStore = 1 << 10,        // VMEM/DS store (no destination)
  kOpLoad = 1 << 11,
  kOpSample = 1 << 12,
  kOpReadsExec = 1 << 13,
  kOpWritesExec = 1 << 14,
  kOpLaneMaskDst = 1 << 15,  // VOPC / VOP3 compare: lane-mask destination
};

// X(name, format, gfx10 opcode, flags)
// VOP3 opcodes of VOP2/VOP1/VOPC instructions are derived: VOP2 +0x100,
// VOP1 +0x180, VOPC +0x000.
#define DT_OPCODES(X)                                                        \
  /* ---- SOP1 */                                                            \
  X(s_mov_b32, SOP1, 0x03, 0)                                                \
  X(s_mov_b64, SOP1, 0x04, kOpDst64 | kOpSrc64)                              \
  X(s_not_b32, SOP1, 0x07, kOpWritesScc)                                     \
  X(s_not_b64, SOP1, 0x08, kOpWritesScc | kOpDst64 | kOpSrc64)               \
  X(s_wqm_b32, SOP1, 0x09, kOpWritesScc)                                     \
  X(s_wqm_b64, SOP1, 0x0A, kOpWritesScc | kOpDst64 | kOpSrc64)               \
  X(s_bcnt1_i32_b64, SOP1, 0x10, kOpWritesScc | kOpSrc64)                    \
  X(s_getpc_b64, SOP1, 0x1F, kOpDst64)                                       \
  X(s_setpc_b64, SOP1, 0x20, kOpSrc64 | kOpNoDst | kOpBranch)                \
  X(s_swappc_b64, SOP1, 0x21, kOpDst64 | kOpSrc64) /* [dtm hook M1] */       \
  X(s_and_saveexec_b64, SOP1, 0x24,                                          \
    kOpWritesScc | kOpDst64 | kOpSrc64 | kOpReadsExec | kOpWritesExec)       \
  X(s_andn2_saveexec_b64, SOP1, 0x27,                                        \
    kOpWritesScc | kOpDst64 | kOpSrc64 | kOpReadsExec | kOpWritesExec)       \
  X(s_andn1_saveexec_b64, SOP1, 0x37,                                        \
    kOpWritesScc | kOpDst64 | kOpSrc64 | kOpReadsExec | kOpWritesExec)       \
  X(s_andn1_saveexec_b32, SOP1, 0x44,                                        \
    kOpWritesScc | kOpReadsExec | kOpWritesExec)                             \
  X(s_and_saveexec_b32, SOP1, 0x3C,                                          \
    kOpWritesScc | kOpReadsExec | kOpWritesExec)                             \
  X(s_andn2_saveexec_b32, SOP1, 0x3F,                                        \
    kOpWritesScc | kOpReadsExec | kOpWritesExec)                             \
  /* ---- SOP2 */                                                            \
  X(s_add_u32, SOP2, 0x00, kOpWritesScc)                                     \
  X(s_sub_u32, SOP2, 0x01, kOpWritesScc)                                     \
  X(s_add_i32, SOP2, 0x02, kOpWritesScc)                                     \
  X(s_sub_i32, SOP2, 0x03, kOpWritesScc)                                     \
  X(s_addc_u32, SOP2, 0x04, kOpWritesScc | kOpReadsScc)                      \
  X(s_min_i32, SOP2, 0x06, kOpWritesScc)                                     \
  X(s_min_u32, SOP2, 0x07, kOpWritesScc)                                     \
  X(s_max_i32, SOP2, 0x08, kOpWritesScc)                                     \
  X(s_max_u32, SOP2, 0x09, kOpWritesScc)                                     \
  X(s_cselect_b32, SOP2, 0x0A, kOpReadsScc)                                  \
  X(s_cselect_b64, SOP2, 0x0B, kOpReadsScc | kOpDst64 | kOpSrc64)            \
  X(s_and_b32, SOP2, 0x0E, kOpWritesScc)                                     \
  X(s_and_b64, SOP2, 0x0F, kOpWritesScc | kOpDst64 | kOpSrc64)               \
  X(s_or_b32, SOP2, 0x10, kOpWritesScc)                                      \
  X(s_or_b64, SOP2, 0x11, kOpWritesScc | kOpDst64 | kOpSrc64)                \
  X(s_xor_b32, SOP2, 0x12, kOpWritesScc)                                     \
  X(s_xor_b64, SOP2, 0x13, kOpWritesScc | kOpDst64 | kOpSrc64)               \
  X(s_andn2_b32, SOP2, 0x14, kOpWritesScc)                                   \
  X(s_andn2_b64, SOP2, 0x15, kOpWritesScc | kOpDst64 | kOpSrc64)             \
  X(s_orn2_b32, SOP2, 0x16, kOpWritesScc)                                    \
  X(s_orn2_b64, SOP2, 0x17, kOpWritesScc | kOpDst64 | kOpSrc64)              \
  X(s_lshl_b32, SOP2, 0x1E, kOpWritesScc)                                    \
  X(s_lshr_b32, SOP2, 0x20, kOpWritesScc)                                    \
  X(s_ashr_i32, SOP2, 0x22, kOpWritesScc)                                    \
  X(s_mul_i32, SOP2, 0x26, 0)                                                \
  X(s_bfe_u32, SOP2, 0x27, kOpWritesScc)                                     \
  X(s_bfe_i32, SOP2, 0x28, kOpWritesScc)                                     \
  X(s_bfe_u64, SOP2, 0x29, kOpWritesScc | kOpDst64 | kOpSrc64)               \
  /* ---- SOPK */                                                            \
  X(s_movk_i32, SOPK, 0x00, 0)                                               \
  X(s_waitcnt_vscnt, SOPK, 0x17, kOpNoDst)                                   \
  /* ---- SOPC */                                                            \
  X(s_cmp_eq_i32, SOPC, 0x00, kOpWritesScc | kOpNoDst)                       \
  X(s_cmp_lg_i32, SOPC, 0x01, kOpWritesScc | kOpNoDst)                       \
  X(s_cmp_gt_i32, SOPC, 0x02, kOpWritesScc | kOpNoDst)                       \
  X(s_cmp_ge_i32, SOPC, 0x03, kOpWritesScc | kOpNoDst)                       \
  X(s_cmp_lt_i32, SOPC, 0x04, kOpWritesScc | kOpNoDst)                       \
  X(s_cmp_le_i32, SOPC, 0x05, kOpWritesScc | kOpNoDst)                       \
  X(s_cmp_eq_u32, SOPC, 0x06, kOpWritesScc | kOpNoDst)                       \
  X(s_cmp_lg_u32, SOPC, 0x07, kOpWritesScc | kOpNoDst)                       \
  X(s_cmp_gt_u32, SOPC, 0x08, kOpWritesScc | kOpNoDst)                       \
  X(s_cmp_ge_u32, SOPC, 0x09, kOpWritesScc | kOpNoDst)                       \
  X(s_cmp_lt_u32, SOPC, 0x0A, kOpWritesScc | kOpNoDst)                       \
  X(s_cmp_le_u32, SOPC, 0x0B, kOpWritesScc | kOpNoDst)                       \
  X(s_bitcmp0_b32, SOPC, 0x0C, kOpWritesScc | kOpNoDst)                      \
  X(s_bitcmp1_b32, SOPC, 0x0D, kOpWritesScc | kOpNoDst)                      \
  X(s_cmp_lg_u64, SOPC, 0x13, kOpWritesScc | kOpNoDst | kOpSrc64)            \
  /* ---- SOPP */                                                            \
  X(s_nop, SOPP, 0x00, kOpNoDst)                                             \
  X(s_endpgm, SOPP, 0x01, kOpNoDst)                                          \
  X(s_branch, SOPP, 0x02, kOpNoDst | kOpBranch)                              \
  X(s_cbranch_scc0, SOPP, 0x04, kOpNoDst | kOpBranch | kOpReadsScc)          \
  X(s_cbranch_scc1, SOPP, 0x05, kOpNoDst | kOpBranch | kOpReadsScc)          \
  X(s_cbranch_vccz, SOPP, 0x06, kOpNoDst | kOpBranch)                        \
  X(s_cbranch_vccnz, SOPP, 0x07, kOpNoDst | kOpBranch)                       \
  X(s_cbranch_execz, SOPP, 0x08, kOpNoDst | kOpBranch | kOpReadsExec)        \
  X(s_cbranch_execnz, SOPP, 0x09, kOpNoDst | kOpBranch | kOpReadsExec)       \
  X(s_waitcnt, SOPP, 0x0C, kOpNoDst)                                         \
  X(s_sendmsg, SOPP, 0x10, kOpNoDst)                                         \
  X(s_setprio, SOPP, 0x0F, kOpNoDst)                                         \
  X(s_barrier, SOPP, 0x0A, kOpNoDst)                                         \
  X(s_waitcnt_depctr, SOPP, 0x23, kOpNoDst)                                  \
  X(s_round_mode, SOPP, 0x24, kOpNoDst) /* [dt-k] */                         \
  /* ---- SMEM */                                                            \
  X(s_load_dword, SMEM, 0x00, kOpLoad)                                       \
  X(s_load_dwordx2, SMEM, 0x01, kOpLoad)                                     \
  X(s_load_dwordx4, SMEM, 0x02, kOpLoad)                                     \
  X(s_load_dwordx8, SMEM, 0x03, kOpLoad)                                     \
  X(s_load_dwordx16, SMEM, 0x04, kOpLoad)                                    \
  X(s_buffer_load_dword, SMEM, 0x08, kOpLoad)                                \
  X(s_buffer_load_dwordx2, SMEM, 0x09, kOpLoad)                              \
  X(s_buffer_load_dwordx4, SMEM, 0x0A, kOpLoad)                              \
  X(s_buffer_load_dwordx8, SMEM, 0x0B, kOpLoad)                              \
  X(s_buffer_load_dwordx16, SMEM, 0x0C, kOpLoad)                             \
  /* ---- VOP2 */                                                            \
  X(v_cndmask_b32, VOP2, 0x01, kOpReadsVcc)                                  \
  X(v_add_f32, VOP2, 0x03, kOpCommutative | kOpFloat)                        \
  X(v_sub_f32, VOP2, 0x04, kOpFloat)                                         \
  X(v_subrev_f32, VOP2, 0x05, kOpFloat)                                      \
  X(v_mul_legacy_f32, VOP2, 0x07, kOpCommutative | kOpFloat)                 \
  X(v_mul_f32, VOP2, 0x08, kOpCommutative | kOpFloat)                        \
  X(v_mul_u32_u24, VOP2, 0x0B, kOpCommutative)                               \
  X(v_min_f32, VOP2, 0x0F, kOpCommutative | kOpFloat)                        \
  X(v_max_f32, VOP2, 0x10, kOpCommutative | kOpFloat)                        \
  X(v_min_i32, VOP2, 0x11, kOpCommutative)                                   \
  X(v_max_i32, VOP2, 0x12, kOpCommutative)                                   \
  X(v_min_u32, VOP2, 0x13, kOpCommutative)                                   \
  X(v_max_u32, VOP2, 0x14, kOpCommutative)                                   \
  X(v_lshrrev_b32, VOP2, 0x16, 0)                                            \
  X(v_ashrrev_i32, VOP2, 0x18, 0)                                            \
  X(v_lshlrev_b32, VOP2, 0x1A, 0)                                            \
  X(v_and_b32, VOP2, 0x1B, kOpCommutative)                                   \
  X(v_or_b32, VOP2, 0x1C, kOpCommutative)                                    \
  X(v_xor_b32, VOP2, 0x1D, kOpCommutative)                                   \
  X(v_add_nc_u32, VOP2, 0x25, kOpCommutative)                                \
  X(v_sub_nc_u32, VOP2, 0x26, 0)                                             \
  X(v_subrev_nc_u32, VOP2, 0x27, 0)                                          \
  /* ---- VOP1 */                                                            \
  X(v_nop, VOP1, 0x00, kOpNoDst)                                             \
  X(v_mov_b32, VOP1, 0x01, 0)                                                \
  X(v_readfirstlane_b32, VOP1, 0x02, 0)                                      \
  X(v_cvt_f32_i32, VOP1, 0x05, 0)                                            \
  X(v_cvt_f32_u32, VOP1, 0x06, 0)                                            \
  X(v_cvt_u32_f32, VOP1, 0x07, kOpFloat)                                     \
  X(v_cvt_i32_f32, VOP1, 0x08, kOpFloat)                                     \
  X(v_cvt_f32_f16, VOP1, 0x0B, 0)                                            \
  X(v_cvt_flr_i32_f32, VOP1, 0x0D, kOpFloat)                                 \
  X(v_cvt_f32_ubyte0, VOP1, 0x11, 0)                                         \
  X(v_cvt_f32_ubyte1, VOP1, 0x12, 0)                                         \
  X(v_cvt_f32_ubyte2, VOP1, 0x13, 0)                                         \
  X(v_cvt_f32_ubyte3, VOP1, 0x14, 0)                                         \
  X(v_fract_f32, VOP1, 0x20, kOpFloat)                                       \
  X(v_trunc_f32, VOP1, 0x21, kOpFloat)                                       \
  X(v_ceil_f32, VOP1, 0x22, kOpFloat)                                        \
  X(v_rndne_f32, VOP1, 0x23, kOpFloat)                                       \
  X(v_floor_f32, VOP1, 0x24, kOpFloat)                                       \
  X(v_exp_f32, VOP1, 0x25, kOpFloat)                                         \
  X(v_log_f32, VOP1, 0x27, kOpFloat)                                         \
  X(v_rcp_f32, VOP1, 0x2A, kOpFloat)                                         \
  X(v_rsq_f32, VOP1, 0x2E, kOpFloat)                                         \
  X(v_sqrt_f32, VOP1, 0x33, kOpFloat)                                        \
  X(v_sin_f32, VOP1, 0x35, kOpFloat)                                         \
  X(v_cos_f32, VOP1, 0x36, kOpFloat)                                         \
  X(v_not_b32, VOP1, 0x37, 0)                                                \
  X(v_ffbh_u32, VOP1, 0x39, 0)                                               \
  X(v_movreld_b32, VOP1, 0x42, 0)                                            \
  X(v_movrels_b32, VOP1, 0x43, 0)                                            \
  /* ---- VOPC (f32 / i32 / u32, VCC or SGPR-pair destination) */            \
  X(v_cmp_lt_f32, VOPC, 0x01, kOpFloat | kOpLaneMaskDst)                     \
  X(v_cmp_eq_f32, VOPC, 0x02, kOpFloat | kOpLaneMaskDst)                     \
  X(v_cmp_le_f32, VOPC, 0x03, kOpFloat | kOpLaneMaskDst)                     \
  X(v_cmp_gt_f32, VOPC, 0x04, kOpFloat | kOpLaneMaskDst)                     \
  X(v_cmp_lg_f32, VOPC, 0x05, kOpFloat | kOpLaneMaskDst)                     \
  X(v_cmp_ge_f32, VOPC, 0x06, kOpFloat | kOpLaneMaskDst)                     \
  X(v_cmp_o_f32, VOPC, 0x07, kOpFloat | kOpLaneMaskDst)                      \
  X(v_cmp_u_f32, VOPC, 0x08, kOpFloat | kOpLaneMaskDst)                      \
  X(v_cmp_nge_f32, VOPC, 0x09, kOpFloat | kOpLaneMaskDst)                    \
  X(v_cmp_nlg_f32, VOPC, 0x0A, kOpFloat | kOpLaneMaskDst)                    \
  X(v_cmp_ngt_f32, VOPC, 0x0B, kOpFloat | kOpLaneMaskDst)                    \
  X(v_cmp_nle_f32, VOPC, 0x0C, kOpFloat | kOpLaneMaskDst)                    \
  X(v_cmp_neq_f32, VOPC, 0x0D, kOpFloat | kOpLaneMaskDst)                    \
  X(v_cmp_nlt_f32, VOPC, 0x0E, kOpFloat | kOpLaneMaskDst)                    \
  X(v_cmp_lt_i32, VOPC, 0x81, kOpLaneMaskDst)                                \
  X(v_cmp_eq_i32, VOPC, 0x82, kOpLaneMaskDst)                                \
  X(v_cmp_le_i32, VOPC, 0x83, kOpLaneMaskDst)                                \
  X(v_cmp_gt_i32, VOPC, 0x84, kOpLaneMaskDst)                                \
  X(v_cmp_ne_i32, VOPC, 0x85, kOpLaneMaskDst)                                \
  X(v_cmp_ge_i32, VOPC, 0x86, kOpLaneMaskDst)                                \
  X(v_cmp_lt_u32, VOPC, 0xC1, kOpLaneMaskDst)                                \
  X(v_cmp_eq_u32, VOPC, 0xC2, kOpLaneMaskDst)                                \
  X(v_cmp_le_u32, VOPC, 0xC3, kOpLaneMaskDst)                                \
  X(v_cmp_gt_u32, VOPC, 0xC4, kOpLaneMaskDst)                                \
  X(v_cmp_ne_u32, VOPC, 0xC5, kOpLaneMaskDst)                                \
  X(v_cmp_ge_u32, VOPC, 0xC6, kOpLaneMaskDst)                                \
  /* ---- VOP3 only */                                                       \
  X(v_mad_u32_u24, VOP3, 0x143, kOpVop3Only)                                 \
  X(v_cubeid_f32, VOP3, 0x144, kOpVop3Only | kOpFloat)                       \
  X(v_cubesc_f32, VOP3, 0x145, kOpVop3Only | kOpFloat)                       \
  X(v_cubetc_f32, VOP3, 0x146, kOpVop3Only | kOpFloat)                       \
  X(v_cubema_f32, VOP3, 0x147, kOpVop3Only | kOpFloat)                       \
  X(v_bfe_u32, VOP3, 0x148, kOpVop3Only)                                     \
  X(v_bfe_i32, VOP3, 0x149, kOpVop3Only)                                     \
  X(v_bfi_b32, VOP3, 0x14A, kOpVop3Only)                                     \
  X(v_fma_f32, VOP3, 0x14B, kOpVop3Only | kOpFloat)                          \
  X(v_alignbit_b32, VOP3, 0x14E, kOpVop3Only)                                \
  X(v_min3_f32, VOP3, 0x151, kOpVop3Only | kOpFloat)                         \
  X(v_min3_u32, VOP3, 0x153, kOpVop3Only)                                    \
  X(v_max3_f32, VOP3, 0x154, kOpVop3Only | kOpFloat)                         \
  X(v_max3_u32, VOP3, 0x156, kOpVop3Only)                                    \
  X(v_med3_f32, VOP3, 0x157, kOpVop3Only | kOpFloat)                         \
  X(v_med3_i32, VOP3, 0x158, kOpVop3Only)                                    \
  X(v_med3_u32, VOP3, 0x159, kOpVop3Only)                                    \
  X(v_mul_lo_u32, VOP3, 0x169, kOpVop3Only)                                  \
  X(v_mul_hi_u32, VOP3, 0x16A, kOpVop3Only)                                  \
  X(v_perm_b32, VOP3, 0x344, kOpVop3Only)                                    \
  X(v_lshl_add_u32, VOP3, 0x346, kOpVop3Only)                                \
  X(v_add_lshl_u32, VOP3, 0x347, kOpVop3Only)                                \
  X(v_readlane_b32, VOP3, 0x360, kOpVop3Only)                                \
  X(v_writelane_b32, VOP3, 0x361, kOpVop3Only)                               \
  X(v_ldexp_f32, VOP3, 0x362, kOpVop3Only | kOpFloat)                        \
  X(v_mbcnt_lo_u32_b32, VOP3, 0x365, kOpVop3Only)                            \
  X(v_mbcnt_hi_u32_b32, VOP3, 0x366, kOpVop3Only)                            \
  X(v_bcnt_u32_b32, VOP3, 0x364, kOpVop3Only)                                \
  X(v_add3_u32, VOP3, 0x36D, kOpVop3Only)                                    \
  X(v_lshl_or_b32, VOP3, 0x36F, kOpVop3Only)                                 \
  X(v_and_or_b32, VOP3, 0x371, kOpVop3Only)                                  \
  X(v_or3_b32, VOP3, 0x372, kOpVop3Only)                                     \
  /* ---- VINTRP */                                                          \
  X(v_interp_p1_f32, VINTRP, 0x00, 0)                                        \
  X(v_interp_p2_f32, VINTRP, 0x01, 0)                                        \
  X(v_interp_mov_f32, VINTRP, 0x02, 0)                                       \
  /* ---- DS */                                                              \
  X(ds_write_b32, DS, 0x0D, kOpStore | kOpNoDst)                             \
  X(ds_read_b32, DS, 0x36, kOpLoad)                                          \
  X(ds_bpermute_b32, DS, 0xB3, kOpLoad)                                      \
  /* ---- MUBUF */                                                           \
  X(buffer_load_ubyte, MUBUF, 0x08, kOpLoad)                                 \
  X(buffer_load_ushort, MUBUF, 0x0A, kOpLoad)                                \
  X(buffer_load_dword, MUBUF, 0x0C, kOpLoad)                                 \
  X(buffer_load_dwordx2, MUBUF, 0x0D, kOpLoad)                               \
  X(buffer_load_dwordx4, MUBUF, 0x0E, kOpLoad)                               \
  X(buffer_load_dwordx3, MUBUF, 0x0F, kOpLoad)                               \
  X(buffer_store_dword, MUBUF, 0x1C, kOpStore | kOpNoDst)                    \
  X(buffer_store_dwordx2, MUBUF, 0x1D, kOpStore | kOpNoDst)                  \
  X(buffer_store_dwordx4, MUBUF, 0x1E, kOpStore | kOpNoDst)                  \
  X(buffer_store_dwordx3, MUBUF, 0x1F, kOpStore | kOpNoDst)                  \
  X(buffer_atomic_and, MUBUF, 0x39, kOpStore | kOpNoDst) /* [dtm hook M1] */ \
  X(buffer_atomic_or, MUBUF, 0x3A, kOpStore | kOpNoDst)  /* [dtm hook M1] */ \
  /* ---- MTBUF */                                                           \
  X(tbuffer_load_format_x, MTBUF, 0x00, kOpLoad)                             \
  X(tbuffer_load_format_xyzw, MTBUF, 0x03, kOpLoad)                          \
  /* ---- MIMG */                                                            \
  X(image_sample, MIMG, 0x20, kOpLoad | kOpSample)                           \
  X(image_sample_d, MIMG, 0x22, kOpLoad | kOpSample)                         \
  X(image_sample_l, MIMG, 0x24, kOpLoad | kOpSample)                         \
  X(image_sample_b, MIMG, 0x25, kOpLoad | kOpSample)                         \
  X(image_sample_lz, MIMG, 0x27, kOpLoad | kOpSample)                        \
  X(image_get_lod, MIMG, 0x60, kOpLoad | kOpSample)                          \
  X(image_load, MIMG, 0x00, kOpLoad)                                         \
  /* ---- EXP */                                                             \
  X(exp, EXP, 0x00, kOpNoDst)

enum class Op : uint16_t {
#define DT_X(name, fmt, code, flags) name,
  DT_OPCODES(DT_X)
#undef DT_X
  kCount
};

struct OpInfo {
  const char* name;
  Fmt fmt;
  uint16_t code;
  uint16_t flags;
};

extern const OpInfo kOpInfo[size_t(Op::kCount)];
inline const OpInfo& Info(Op op) { return kOpInfo[size_t(op)]; }

// ---- operand codes (9-bit source field / 7-bit SGPR destination field).
namespace reg {
constexpr uint16_t kVccLo = 106, kVccHi = 107, kM0 = 124, kNull = 125,
                   kExecLo = 126, kExecHi = 127, kInt0 = 128, kIntM1 = 193,
                   kF05 = 240, kFM05 = 241, kF1 = 242, kFM1 = 243, kF2 = 244,
                   kFM2 = 245, kF4 = 246, kFM4 = 247, kInvPi2 = 248,
                   kVccz = 251, kExecz = 252, kScc = 253, kLiteral = 255,
                   kVgpr0 = 256;
constexpr uint16_t V(uint16_t n) { return uint16_t(kVgpr0 + n); }
constexpr bool IsVgpr(uint16_t r) { return r >= kVgpr0; }
constexpr bool IsSgpr(uint16_t r) { return r < 106; }
// Reads the scalar constant bus (SGPR, VCC, M0, EXEC, literal).
constexpr bool UsesConstantBus(uint16_t r) {
  return r < 128 || r == kLiteral || r == kVccz || r == kExecz || r == kScc;
}
}  // namespace reg

// s_waitcnt immediate (gfx10): vmcnt [3:0] + [15:14], expcnt [6:4],
// lgkmcnt [13:8]. Use kNoWait (-1) for a counter that is not waited on.
constexpr int kNoWait = -1;
constexpr uint16_t WaitcntImm(int vm, int exp, int lgkm) {
  uint32_t v = vm < 0 ? 63u : uint32_t(vm);
  uint32_t e = exp < 0 ? 7u : uint32_t(exp);
  uint32_t l = lgkm < 0 ? 63u : uint32_t(lgkm);
  return uint16_t((v & 0xF) | ((v >> 4) << 14) | (e << 4) | (l << 8));
}

// EXP targets.
namespace exp_tgt {
constexpr uint8_t kMrt0 = 0, kMrtZ = 8, kNull = 9, kPos0 = 12, kPrim = 20,
                  kParam0 = 32;
}

}  // namespace dt
