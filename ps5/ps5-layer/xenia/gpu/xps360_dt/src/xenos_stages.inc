// XPS360 Direct translator - W6: vertex / pixel shader heads and tails.
//
// Edge's semantics (spirv_shader_translator.cc StartVertexOrTessEval-
// ShaderInMain / CompleteVertexOrTessEvalShaderInMain /
// StartFragmentShaderInMain, spirv_shader_translator_rb.cc
// CompleteFragmentShaderInMain / _DSV_DepthTo24Bit / FSI_AlphaToMask for
// the FBO render target path the console uses), each construct with the
// instruction ACO selects for it (out/aco_w6: host RADV, whole Edge shaders
// per interface variant). What the driver adds around Edge's code (the NGG
// frame of an unlinked VS, the PS epilog convention, RADV's line-smoothing
// alpha for dynamic state) follows the template ABI the probe reads.
#include <cstddef>
#include <cstring>

#include "xenia/gpu/xps360_dt/dt/xenos_translator.h"
#include "xenia/gpu/spirv_shader_translator.h"
#include "xenia/gpu/xenos.h"

namespace dt {

using namespace xe::gpu;
using ST = SpirvShaderTranslator;
using SC = SpirvShaderTranslator::SystemConstants;
using Mod = SpirvShaderTranslator::Modification;

namespace {
constexpr uint32_t kSignBit = 0x80000000u;
uint32_t FBits(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  return b;
}
}  // namespace

// Interface features of the first version (refused ones keep today's path).
bool DirectTranslator::StagesSupported() {
  if (!full_mode()) return true;
  Mod m(mod_);
  if (opt_.edram_fsi) { Fail("FSI render target path"); return false; }
  // [dt-c] Draw resolution scale > 1 (FBO path): Edge's shaders differ only
  // in the pixel shader's PsParamGen (|floor(FragCoord)| * (1 / scale)),
  // the guest-pixel-centre fetch (texture_point_snap: dtf refuses it), PS
  // memexport (dtm: centre-pixel mask) and the fetch offsets (dtf, the
  // translator scale). PsParamGen is exact here for power-of-two scales
  // (the multiply is exact, ACO's mul + add or fma give the same bits).
  if (is_pixel_shader() && m.pixel.param_gen_enable &&
      m.pixel.param_gen_interpolator < register_count()) {
    for (uint32_t sc : {ScaleX(), ScaleY()}) {
      if (sc & (sc - 1)) {
        Fail("PsParamGen at a resolution scale that is not a power of two");
        return false;
      }
    }
  }
  // [dt-c] memexport goes direct only with TranslatorOptions::direct_memexport
  // (W7, dtm::MxEmitter; the cvar ps5_direct_memexport).
  if (current_shader().memexport_eM_written() && !opt_.direct_memexport) {
    Fail("memexport (W7)");
    return false;
  }
  if (is_vertex_shader() && tes_) {
    // [dt-j] Domain shader (Edge's StartVertexOrTessEvalShaderInMain, TES
    // part). Line domains: Edge does not implement them (assert). Fewer than
    // 2 registers: Edge writes r1 anyway (out of its register array).
    auto t = m.vertex.host_vertex_shader_type;
    if (t != Shader::HostVertexShaderType::kTriangleDomainCPIndexed &&
        t != Shader::HostVertexShaderType::kTriangleDomainPatchIndexed &&
        t != Shader::HostVertexShaderType::kQuadDomainCPIndexed &&
        t != Shader::HostVertexShaderType::kQuadDomainPatchIndexed) {
      Fail("domain shader: line domain");
      return false;
    }
    if (register_count() && register_count() < 2) {
      Fail("domain shader with fewer than 2 registers");
      return false;
    }
    if (current_shader().memexport_eM_written()) {
      Fail("memexport in a domain shader");
      return false;
    }
    if (!abi_.vs.tes || abi_.vs.sgpr_tcs_offchip_layout < 0) {
      Fail("domain shader template without the TES frame");
      return false;
    }
    return true;
  }
  if (is_vertex_shader()) {
    auto t = m.vertex.host_vertex_shader_type;
    // [dt-h] rectangle lists with TranslatorOptions::direct_rects.
    if (t == Shader::HostVertexShaderType::kRectangleListAsTriangleStrip &&
        opt_.direct_rects) {
      if (abi_.shared_memory.kind == DescSource::Kind::kNone) {
        Fail("rect-list VS template without the shared memory set");
        return false;
      }
    } else if (t == Shader::HostVertexShaderType::kLineListAsTriangleStrip &&
               opt_.direct_lines) {
      // [dt-k] wide lines (the console keeps the geometry shader for draws
      // with user clip planes / memexport: refused here too).
      if (abi_.shared_memory.kind == DescSource::Kind::kNone) {
        Fail("wide-line VS template without the shared memory set");
        return false;
      }
      if (m.vertex.user_clip_plane_count) {
        Fail("wide-line VS with user clip planes");
        return false;
      }
      if (m.vertex.output_point_parameters) {
        Fail("wide-line VS with point parameters");
        return false;
      }
      if (current_shader().memexport_eM_written()) {
        Fail("memexport in a wide-line VS");
        return false;
      }
    } else if (t != Shader::HostVertexShaderType::kVertex &&
        t != Shader::HostVertexShaderType::kPointListAsTriangleStrip) {
      Fail("host vertex shader type (rect list / tessellation / compute)");
      return false;
    }
    if (t == Shader::HostVertexShaderType::kVertex &&
        !opt_.full_draw_index_uint32) {
      Fail("vertex index without fullDrawIndexUint32");
      return false;
    }
    // [dt-e] The point-list head loads guest indices through the shared
    // memory set: a template without it would leave that V# unloaded.
    if (t == Shader::HostVertexShaderType::kPointListAsTriangleStrip &&
        abi_.shared_memory.kind == DescSource::Kind::kNone) {
      Fail("point-list VS template without the shared memory set");
      return false;
    }
    if (abi_.vs.sgpr_base_vertex < 0 || abi_.vs.sgpr_ngg_state < 0) {
      Fail("VS template without base vertex / NGG state");
      return false;
    }
  } else {
    auto dm = m.pixel.depth_stencil_mode;
    if (dm == Mod::DepthStencilMode::kPolygonOffset ||
        dm == Mod::DepthStencilMode::kFloat24TruncatingPolygonOffset ||
        dm == Mod::DepthStencilMode::kFloat24RoundingPolygonOffset) {
      Fail("polygon offset depth modes (derivatives)");
      return false;
    }
    if (m.pixel.zpd_total()) { Fail("ZPD total counting"); return false; }
    if (opt_.precise_barycentric && !m.pixel.param_gen_point) {
      Fail("precise barycentric interpolation");
      return false;
    }
    if (abi_.ps.sgpr_epilog_pc < 0 && !abi_.ps.no_epilog) {
      Fail("PS template without epilog");
      return false;
    }
  }
  return true;
}

uint16_t DirectTranslator::SysLoad(uint32_t offset, uint32_t dwords,
                                   uint16_t dst) {
  Op op = dwords == 1 ? Op::s_buffer_load_dword
        : dwords == 2 ? Op::s_buffer_load_dwordx2
        : dwords == 4 ? Op::s_buffer_load_dwordx4
                      : Op::s_buffer_load_dwordx8;
  uint16_t base = plan_.desc_sys;
  if (sys_on_use_) {
    // [dt-c] No persistent V#: build it from the template's descriptor
    // source into sys_quad_ (a free scratch quad at every call site).
    base = sys_quad_;
    const DescSource& d = abi_.system_constants;
    if (d.kind == DescSource::Kind::kUserSgpr) {
      b_.S1(Op::s_mov_b64, base, Src::S(d.sgpr));
      b_.S1(Op::s_mov_b64, uint16_t(base + 2), Src::S(uint16_t(d.sgpr + 2)));
    } else {
      b_.S2(Op::s_and_b32, base, Src::S(d.sgpr), Src::U(0xFFFFFFFCu));
      b_.S1(Op::s_mov_b32, uint16_t(base + 1), Src::U(abi_.address32_hi));
      b_.Smem(Op::s_load_dwordx4, base, base, d.offset);
    }
  }
  b_.Smem(op, dst, base, offset);
  return dst;
}

// [dt-c] Edge's GetCurrentDrawResolutionScaleX / Y: the draw's scale, 1 for
// the pixel shader of a draw the scale threshold keeps native (FBO path).
uint32_t DirectTranslator::ScaleX() const {
  if (!opt_.edram_fsi && is_pixel_shader() &&
      Mod(mod_).pixel.resolution_scale_native)
    return 1;
  return opt_.draw_resolution_scale_x;
}
uint32_t DirectTranslator::ScaleY() const {
  if (!opt_.edram_fsi && is_pixel_shader() &&
      Mod(mod_).pixel.resolution_scale_native)
    return 1;
  return opt_.draw_resolution_scale_y;
}

// Edge's EndianSwap32Uint with a uniform endian value (xenos::Endian).
void DirectTranslator::EmitEndianSwap(uint16_t v, uint16_t e, uint16_t t) {
  int32_t no8 = prog_.NewLabel(), do8 = prog_.NewLabel(),
          no16 = prog_.NewLabel(), do16 = prog_.NewLabel();
  // 8-in-16 (also the first half of 8-in-32).
  b_.SC(Op::s_cmp_eq_u32, Src::S(e), Src::U(1));
  b_.Branch(Op::s_cbranch_scc1, do8);
  b_.SC(Op::s_cmp_eq_u32, Src::S(e), Src::U(2));
  b_.Branch(Op::s_cbranch_scc0, no8);
  prog_.Bind(do8);
  b_.V2(Op::v_lshrrev_b32, t, Src::U(8), Src::V(v));
  b_.V2(Op::v_and_b32, t, Src::U(0x00FF00FFu), Src::V(t));
  b_.V2(Op::v_and_b32, v, Src::U(0x00FF00FFu), Src::V(v));
  b_.V2(Op::v_lshlrev_b32, v, Src::U(8), Src::V(v));
  b_.V2(Op::v_or_b32, v, Src::V(v), Src::V(t));
  prog_.Bind(no8);
  // 16-in-32 (the second half of 8-in-32).
  b_.SC(Op::s_cmp_eq_u32, Src::S(e), Src::U(2));
  b_.Branch(Op::s_cbranch_scc1, do16);
  b_.SC(Op::s_cmp_eq_u32, Src::S(e), Src::U(3));
  b_.Branch(Op::s_cbranch_scc0, no16);
  prog_.Bind(do16);
  b_.V3(Op::v_alignbit_b32, v, Src::V(v), Src::V(v), Src::U(16));
  prog_.Bind(no16);
}

// ------------------------------------------------------------- VS
// The NGG frame of the template (probe dt-a, EmitPassThroughVs): wave 0
// asks for the subgroup's output space, the primitive lanes export the
// vertex indices and leave the primitive ID at the provoking vertex in LDS,
// then exec = the vertex lanes for the shader body.
void DirectTranslator::EmitVsFrameStart() {
  const TemplateAbi::Vs& v = abi_.vs;
  uint16_t s0 = uint16_t(plan_.stmp), s1 = uint16_t(plan_.stmp + 1),
           s2 = uint16_t(plan_.stmp + 2);
  uint16_t mwi = v.sgpr_merged_wave_info, tg = v.sgpr_gs_tg_info;
  b_.SP(Op::s_setprio, 3);
  int32_t skip_alloc = prog_.NewLabel();
  b_.S2(Op::s_bfe_u32, s0, Src::S(mwi), Src::U(24 | (4u << 16)));
  b_.SC(Op::s_cmp_eq_u32, Src::S(s0), Src::U(0));
  b_.Branch(Op::s_cbranch_scc0, skip_alloc);
  b_.S2(Op::s_bfe_u32, s1, Src::S(tg), Src::U(22 | (9u << 16)));
  b_.S2(Op::s_lshl_b32, s1, Src::S(s1), Src::U(12));
  b_.S2(Op::s_bfe_u32, s2, Src::S(tg), Src::U(12 | (9u << 16)));
  b_.S2(Op::s_or_b32, reg::kM0, Src::S(s1), Src::S(s2));
  b_.SP(Op::s_sendmsg, 9);  // GS_ALLOC_REQ
  prog_.Bind(skip_alloc);
  // Primitive lanes (merged_wave_info bits 8..14).
  int32_t skip_prim = prog_.NewLabel();
  b_.S2(Op::s_lshl_b32, s1, Src::S(mwi), Src::U(8));
  b_.S2(Op::s_bfe_u64, reg::kExecLo, Src::U(0xFFFFFFFFu), Src::S(s1));
  b_.Branch(Op::s_cbranch_execz, skip_prim);
  if (tes_) {
    // [dt-j] Domain shader, NGG pass-through (ACO's TES frame, probe dt-j):
    // v0 already holds the packed primitive; the primitive ID parameter is
    // the patch ID VGPR (exported in the tail), nothing goes through LDS.
    uint16_t pv[4] = {0, 0, 0, 0};
    b_.Exp(exp_tgt::kPrim, 1, pv, true, false);
    prog_.Bind(skip_prim);
    b_.S2(Op::s_lshl_b32, s1, Src::S(mwi), Src::U(16));
    b_.S2(Op::s_bfe_u64, reg::kExecLo, Src::U(0xFFFFFFFFu), Src::S(s1));
    b_.Branch(Op::s_cbranch_execz, vs_skip_label_);
    return;
  }
  uint16_t t0 = plan_.tmp, t1 = uint16_t(plan_.tmp + 1),
           t2 = uint16_t(plan_.tmp + 2), t3 = uint16_t(plan_.tmp + 3),
           t4 = uint16_t(plan_.tmp + 4);
  b_.V2(Op::v_and_b32, t0, Src::U(0xFFFF), Src::V(v.vgpr_vtx01));
  b_.V2(Op::v_lshrrev_b32, t1, Src::U(16), Src::V(v.vgpr_vtx01));
  b_.V2(Op::v_and_b32, t3, Src::U(0xFFFF), Src::V(v.vgpr_vtx23));
  b_.V3(Op::v_lshl_or_b32, t2, Src::V(t1), Src::U(10), Src::V(t0));
  b_.V3(Op::v_lshl_or_b32, t2, Src::V(t3), Src::U(20), Src::V(t2));
  {
    uint16_t pv[4] = {t2, t2, t2, t2};
    b_.Exp(exp_tgt::kPrim, 1, pv, true, false);
  }
  if (v.export_prim_id) {
    // Provoking vertex (ngg_state bits 3..5) keeps the primitive ID.
    b_.S2(Op::s_bfe_u32, s2, Src::S(uint16_t(v.sgpr_ngg_state)),
          Src::U(3 | (3u << 16)));
    b_.SC(Op::s_cmp_lt_i32, Src::S(s2), Src::U(2));
    b_.S2(Op::s_cselect_b64, reg::kVccLo, Src::U(0xFFFFFFFFu), Src::U(0));
    b_.Cnd(t4, Src::V(t3), Src::V(t1), reg::kVccLo);
    b_.SC(Op::s_cmp_lt_i32, Src::S(s2), Src::U(1));
    b_.S2(Op::s_cselect_b64, reg::kVccLo, Src::U(0xFFFFFFFFu), Src::U(0));
    b_.Cnd(t4, Src::V(t4), Src::V(t0), reg::kVccLo);
    b_.V2(Op::v_lshlrev_b32, t4, Src::U(2), Src::V(t4));
    b_.Ds(Op::ds_write_b32, 0, t4, v.vgpr_prim_id, 0);
  }
  prog_.Bind(skip_prim);
  b_.SP(Op::s_waitcnt_depctr, 0xFFE3);
  b_.SP(Op::s_barrier, 0);
  // Vertex lanes (bits 0..6) run the shader.
  b_.S2(Op::s_lshl_b32, s1, Src::S(mwi), Src::U(16));
  b_.S2(Op::s_bfe_u64, reg::kExecLo, Src::U(0xFFFFFFFFu), Src::S(s1));
  b_.Branch(Op::s_cbranch_execz, vs_skip_label_);
}

void DirectTranslator::EmitVsHead() {
  Mod m(mod_);
  const RegPlan& p = plan_;
  // Edge: registers and the interpolators zeroed, point size / edge flag /
  // kill = (-1, 0, 0) when the shader writes the point size or the kill.
  for (uint32_t r = 0; r < p.r_count; ++r)
    for (uint32_t c = 0; c < 4; ++c) b_.Mov(R(r, c), Src::U(0));
  uint32_t im = m.vertex.interpolator_mask;
  for (uint32_t i = 0; i < 16; ++i)
    if (im >> i & 1)
      for (uint32_t c = 0; c < 4; ++c)
        b_.Mov(Slot(StageSlot(uint32_t(StageSlot::kInterp0) + i), c),
               Src::U(0));
  for (uint32_t c = 0; c < 4; ++c) b_.Mov(Slot(StageSlot::kPosition, c), Src::U(0));
  if (current_shader().writes_point_size_edge_flag_kill_vertex() & 0b101) {
    b_.Mov(Slot(StageSlot::kPointSize, 0), Src::F(-1.0f));
    b_.Mov(Slot(StageSlot::kPointSize, 1), Src::U(0));
    b_.Mov(Slot(StageSlot::kPointSize, 2), Src::U(0));
    b_.Mov(Slot(StageSlot::kPointSize, 3), Src::U(0));
  }
  if (tes_) {  // [dt-j]
    EmitTesHead();
    return;
  }
  // gl_VertexIndex = base vertex + vertex id.
  uint16_t vi = vs_index_vgpr_;
  b_.V2(Op::v_add_nc_u32, vi, Src::S(uint16_t(abi_.vs.sgpr_base_vertex)),
        Src::V(abi_.vs.vgpr_vertex_id));
  if (!p.r_count) return;
  uint16_t sys = uint16_t(p.const_tmp);  // 12 SGPRs free before the body
  // flags, load address, count, endian, base index (dwords 0..4).
  SysLoad(0, 4, sys);
  SysLoad(16, 1, uint16_t(sys + 4));
  if (rect_) {
    // [dt-h] the 3 guest vertex indices; r0.x is written per run (the loop).
    EmitRectIndexLoads(sys);
    return;
  }
  if (line_) {
    // [dt-k] the 2 guest vertex indices; r0.x is written per run (the loop).
    EmitLineIndexLoads(sys);
    return;
  }
  uint16_t idx = Tmp(), t = Tmp();
  if (m.vertex.host_vertex_shader_type ==
      Shader::HostVertexShaderType::kPointListAsTriangleStrip) {
    // Point index = strip vertex index / 4, loaded from the index buffer
    // (guest memory) when the draw has one, 0 past the guest vertex count.
    uint16_t inb = STmp(), ld = STmp();
    b_.V2(Op::v_lshrrev_b32, idx, Src::U(2), Src::V(vi));
    b_.Cmp(Op::v_cmp_gt_u32, inb, Src::S(uint16_t(sys + 2)), Src::V(idx));
    int32_t skip = prog_.NewLabel();
    b_.SC(Op::s_bitcmp1_b32, Src::S(sys),
          Src::U(ST::kSysFlag_ComputeOrPrimitiveVertexIndexLoad_Shift));
    b_.Branch(Op::s_cbranch_scc0, skip);
    b_.AndSaveExec(ld, Src::S(inb));
    {
      int32_t is16 = prog_.NewLabel(), have = prog_.NewLabel();
      uint16_t addr = Tmp(), dw = Tmp();
      uint16_t sh = STmp();
      b_.S2(Op::s_bfe_u32, sh, Src::S(sys),
            Src::U(ST::kSysFlag_ComputeOrPrimitiveVertexIndexLoad32Bit_Shift |
                   (1u << 16)));
      b_.S2(Op::s_add_u32, sh, Src::S(sh), Src::U(1));  // 32-bit: 2, else 1
      b_.V3(Op::v_lshl_add_u32, addr, Src::V(idx), Src::S(sh),
            Src::S(uint16_t(sys + 1)));
      b_.V2(Op::v_and_b32, t, Src::U(0xFFFFFFFCu), Src::V(addr));
      b_.Mubuf(Op::buffer_load_dword, dw, t, plan_.desc_shared, 0, kBufOffen);
      b_.SC(Op::s_cmp_eq_u32, Src::S(sh), Src::U(2));
      b_.Branch(Op::s_cbranch_scc0, is16);
      b_.Mov(idx, Src::V(dw));
      b_.Branch(Op::s_branch, have);
      prog_.Bind(is16);
      // 16-bit index: bits ((address & 2) << 3) .. +16.
      b_.V2(Op::v_and_b32, t, Src::U(2), Src::V(addr));
      b_.V2(Op::v_lshlrev_b32, t, Src::U(3), Src::V(t));
      b_.V3(Op::v_bfe_u32, idx, Src::V(dw), Src::V(t), Src::U(16));
      prog_.Bind(have);
      EmitEndianSwap(idx, uint16_t(sys + 3), t);
    }
    b_.MaskMov(reg::kExecLo, Src::S(ld));
    prog_.Bind(skip);
    b_.Cnd(idx, Src::U(0), Src::V(idx), inb);
  } else {
    // fullDrawIndexUint32: the index as Vulkan gives it, endian-swapped.
    b_.Mov(idx, Src::V(vi));
    EmitEndianSwap(idx, uint16_t(sys + 3), t);
  }
  b_.V2(Op::v_add_nc_u32, idx, Src::S(uint16_t(sys + 4)), Src::V(idx));
  b_.V1(Op::v_cvt_f32_i32, R(0, 0), Src::V(idx));
}

// [dt-j] Domain shader head: Edge's StartVertexOrTessEvalShaderInMain (TES
// part) - r0 / r1 from gl_TessCoord and the per-control-point index input
// (xe_in_control_point_index, location 0, written by Edge's hull shader),
// with what ACO emits for the template's loads (probe dt-j, acoprobe_tess):
//   gl_TessCoord = (u, v, 1 - (u + v)) for triangles (v_add_f32 u, v then
//   v_sub_f32 1.0, x), (u, v, 0) for quads;
//   control point i = buffer_load_dword(off-chip ring V# from the ring
//   offsets + 0x60, rel_patch_id * (patch vertices * 16) + i * 16 +
//   (attribute stride / 256) * 256 * slot(location 0), soffset = the ring
//   offset SGPR) - TCS_OFFCHIP_LAYOUT fields as RADV's cmd buffer packs them.
void DirectTranslator::EmitTesHead() {
  Mod m(mod_);
  const RegPlan& p = plan_;
  const TemplateAbi::Vs& v = abi_.vs;
  if (!p.r_count) return;  // Edge: only `if (register_count())`
  using HT = Shader::HostVertexShaderType;
  const HT t = m.vertex.host_vertex_shader_type;
  const bool tri = t == HT::kTriangleDomainCPIndexed ||
                   t == HT::kTriangleDomainPatchIndexed;
  const uint32_t ncp = t == HT::kTriangleDomainCPIndexed ? 3u
                     : t == HT::kQuadDomainCPIndexed     ? 4u
                                                         : 1u;
  // Ring V# and the layout fields (12 scratch SGPRs before the body).
  const uint16_t q = uint16_t(p.const_tmp), a = uint16_t(q + 4),
                 c = uint16_t(q + 5);
  const uint16_t lay = uint16_t(v.sgpr_tcs_offchip_layout);
  // ACO: s_bitset0_b32 bit 0 of the ring offsets' low dword.
  b_.S2(Op::s_and_b32, q, Src::S(v.sgpr_ring_offsets), Src::U(0xFFFFFFFEu));
  b_.S1(Op::s_mov_b32, uint16_t(q + 1),
        Src::S(uint16_t(v.sgpr_ring_offsets + 1)));
  b_.Smem(Op::s_load_dwordx4, q, q, 0x60);  // RING_HS_TESS_OFFCHIP * 16
  b_.S2(Op::s_bfe_u32, a, Src::S(lay), Src::U(7 | (5u << 16)));
  b_.S2(Op::s_lshl_b32, a, Src::S(a), Src::U(4));
  b_.S2(Op::s_add_u32, a, Src::S(a), Src::U(16));  // patch vertices * 16
  b_.S2(Op::s_bfe_u32, c, Src::S(lay), Src::U(12 | (5u << 16)));
  b_.S2(Op::s_mul_i32, c, Src::S(c), Src::U(256u * v.tes_attr_slot));
  const uint16_t base = Tmp();
  b_.V2(Op::v_mul_lo_u32, base, Src::V(v.vgpr_tes_rel_patch), Src::S(a));
  b_.V2(Op::v_add_nc_u32, base, Src::S(c), Src::V(base));
  uint16_t cp[4];
  for (uint32_t i = 0; i < ncp; ++i) {
    cp[i] = Tmp();
    b_.Mubuf(Op::buffer_load_dword, cp[i], base, q, 16 * i,
             kBufOffen | kBufGlc | kBufDlc, v.sgpr_offchip_offset);
  }
  const uint16_t tu = v.vgpr_tes_u, tv = v.vgpr_tes_v;
  uint16_t tz = 0;
  if (tri) {
    tz = Tmp();
    b_.V2(Op::v_add_f32, tz, Src::V(tu), Src::V(tv));
    b_.V2(Op::v_sub_f32, tz, Src::F(1.0f), Src::V(tz));
  }
  switch (t) {
    case HT::kTriangleDomainCPIndexed:
    case HT::kTriangleDomainPatchIndexed:
      // gl_TessCoord.xyz -> r0.zyx, r0.w = 1.
      b_.Mov(R(0, 0), Src::V(tz));
      b_.Mov(R(0, 1), Src::V(tv));
      b_.Mov(R(0, 2), Src::V(tu));
      b_.Mov(R(0, 3), Src::F(1.0f));
      if (t == HT::kTriangleDomainPatchIndexed) {
        b_.Mov(R(1, 0), Src::V(cp[0]));  // patch index
        b_.Mov(R(1, 1), Src::U(0));      // identity swizzle indicator
      } else {
        for (uint32_t i = 0; i < 3; ++i) b_.Mov(R(1, i), Src::V(cp[i]));
      }
      break;
    case HT::kQuadDomainCPIndexed:
      // r0 = (u, v, control point 0, 0), r1.xyz = control points 1..3.
      b_.Mov(R(0, 0), Src::V(tu));
      b_.Mov(R(0, 1), Src::V(tv));
      b_.Mov(R(0, 2), Src::V(cp[0]));
      b_.Mov(R(0, 3), Src::U(0));
      for (uint32_t i = 1; i <= 3; ++i) b_.Mov(R(1, i - 1), Src::V(cp[i]));
      break;
    default:
      // Quad patch-indexed: r0 = (patch index, u, v, 1), r1.x = 0.
      b_.Mov(R(0, 0), Src::V(cp[0]));
      b_.Mov(R(0, 1), Src::V(tu));
      b_.Mov(R(0, 2), Src::V(tv));
      b_.Mov(R(0, 3), Src::F(1.0f));
      b_.Mov(R(1, 0), Src::U(0));
      break;
  }
}

void DirectTranslator::EmitVsTail() {
  Mod m(mod_);
  const RegPlan& p = plan_;
  const TemplateAbi::Vs& v = abi_.vs;
  ntmp_ = nstmp_ = 0;
  sys_quad_ = p.bools;  // [dt-c] bool constants are dead in the tail
  uint32_t writes_pts = current_shader().writes_point_size_edge_flag_kill_vertex();
  bool points = m.vertex.host_vertex_shader_type ==
                Shader::HostVertexShaderType::kPointListAsTriangleStrip;
  uint16_t sys = uint16_t(p.const_tmp);  // 12 SGPRs
  SysLoad(0, 1, sys);                      // flags
  SysLoad(offsetof(SC, ndc_scale), 8, uint16_t(sys + 4));  // scale, dmin, offset, dmax
  uint16_t px = Slot(StageSlot::kPosition, 0), py = Slot(StageSlot::kPosition, 1),
           pz = Slot(StageSlot::kPosition, 2), pw = Slot(StageSlot::kPosition, 3);
  uint16_t x = Tmp(), y = Tmp(), z = Tmp(), w = Tmp(), t = Tmp();
  b_.Mov(w, Src::V(pw));
  // W: the shader may give 1/W.
  int32_t l1 = prog_.NewLabel();
  b_.SC(Op::s_bitcmp1_b32, Src::S(sys), Src::U(ST::kSysFlag_WNotReciprocal_Shift));
  b_.Branch(Op::s_cbranch_scc1, l1);
  b_.V1(Op::v_rcp_f32, w, Src::V(pw));  // OpFDiv(1, w) -> frcp
  prog_.Bind(l1);
  b_.Mov(x, Src::V(px));
  b_.Mov(y, Src::V(py));
  b_.Mov(z, Src::V(pz));
  int32_t l2 = prog_.NewLabel(), l3 = prog_.NewLabel();
  b_.SC(Op::s_bitcmp1_b32, Src::S(sys), Src::U(ST::kSysFlag_XYDividedByW_Shift));
  b_.Branch(Op::s_cbranch_scc0, l2);
  b_.V2(Op::v_mul_f32, x, Src::V(px), Src::V(w));
  b_.V2(Op::v_mul_f32, y, Src::V(py), Src::V(w));
  prog_.Bind(l2);
  b_.SC(Op::s_bitcmp1_b32, Src::S(sys), Src::U(ST::kSysFlag_ZDividedByW_Shift));
  b_.Branch(Op::s_cbranch_scc0, l3);
  b_.V2(Op::v_mul_f32, z, Src::V(pz), Src::V(w));
  prog_.Bind(l3);
  // Clip / cull distances on the clip-space position (OpDot: ACO's
  // v_mul_f32 + 3 x v_fmac_f32, x first).
  uint32_t nplanes = m.vertex.user_clip_plane_count;
  bool cull = m.vertex.user_clip_plane_cull;
  bool kill_and = m.vertex.vertex_kill_and;
  uint32_t nclip = cull ? 0 : nplanes;
  uint32_t ndist = nplanes + (kill_and ? 1 : 0);
  uint16_t dist = ndist ? uint16_t(p.tmp + 8) : 0;  // up to 7 VGPRs
  ntmp_ = std::max<uint32_t>(ntmp_, 16);
  uint16_t pl = uint16_t(p.stmp);  // 4 SGPRs per plane (stmp 0..3)
  for (uint32_t i = 0; i < nplanes; ++i) {
    SysLoad(offsetof(SC, user_clip_planes) + 16 * i, 4, pl);
    uint16_t d = uint16_t(dist + i);
    b_.V2(Op::v_mul_f32, d, Src::S(pl), Src::V(x));
    b_.V3(Op::v_fma_f32, d, Src::S(uint16_t(pl + 1)), Src::V(y), Src::V(d));
    b_.V3(Op::v_fma_f32, d, Src::S(uint16_t(pl + 2)), Src::V(z), Src::V(d));
    b_.V3(Op::v_fma_f32, d, Src::S(uint16_t(pl + 3)), Src::V(w), Src::V(d));
  }
  // NDC: xyz * scale + offset * w.
  uint16_t sc = uint16_t(sys + 4), of = uint16_t(sys + 8);
  uint16_t xyz[3] = {x, y, z};
  for (uint32_t c = 0; c < 3; ++c) {
    b_.V2(Op::v_mul_f32, t, Src::S(uint16_t(of + c)), Src::V(w));
    b_.V2(Op::v_mul_f32, xyz[c], Src::S(uint16_t(sc + c)), Src::V(xyz[c]));
    b_.V2(Op::v_add_f32, xyz[c], Src::V(xyz[c]), Src::V(t));
  }
  // Vertex kill (oPts.z bits 0:30 != 0).
  uint16_t line_killed = 0;  // [dt-k] this end killed (kill "and"), SGPR mask
  if (writes_pts & 0b100) {
    uint16_t k = STmp();
    b_.V2(Op::v_and_b32, t, Src::U(0x7FFFFFFFu),
          Src::V(Slot(StageSlot::kPointSize, 2)));
    b_.Cmp(Op::v_cmp_ne_u32, k, Src::U(0), Src::V(t));
    if (kill_and && line_) {
      // [dt-k] wide line: the GS culls when both ends are killed (below);
      // the expanded vertices carry no cull distance (the GS outputs none).
      uint32_t ki = nclip + (cull ? nplanes : 0);
      b_.Mov(uint16_t(dist + ki), Src::U(0));
      line_killed = k;
    } else if (kill_and) {
      uint32_t ki = nclip + (cull ? nplanes : 0);
      b_.Cnd(uint16_t(dist + ki), Src::U(0), Src::F(-1.0f), k);
    } else {
      b_.Cnd(w, Src::V(w), Src::U(0x7FC00000u), k);
    }
  } else if (kill_and) {
    // Edge writes the kill cull distance only with an oPts.z write.
    b_.Mov(uint16_t(dist + nclip + (cull ? nplanes : 0)), Src::U(0));
  }
  // Point size / sprite.
  uint16_t psize = 0;
  bool out_psize = m.vertex.output_point_parameters && !points;
  if (out_psize) {
    psize = Tmp();
    if (writes_pts & 0b001) b_.Mov(psize, Src::V(Slot(StageSlot::kPointSize, 0)));
    else b_.Mov(psize, Src::F(-1.0f));
  }
  uint16_t pcx = 0, pcy = 0;
  if (points) {
    // point constant diameter, ndc radius: the estimate descriptor quad
    // (free in the tail; not in the scalar-temp range).
    uint16_t d = uint16_t(p.est_desc);
    SysLoad(offsetof(SC, point_constant_diameter), 4, d);
    uint16_t rx = Tmp(), ry = Tmp(), posx = STmp(), posy = STmp();
    b_.Mov(rx, Src::S(d));
    b_.Mov(ry, Src::S(uint16_t(d + 1)));
    if (writes_pts & 0b001) {
      uint16_t ge = STmp();
      uint16_t vd = Slot(StageSlot::kPointSize, 0);
      b_.Cmp(Op::v_cmp_ge_f32, ge, Src::V(vd), Src::U(0));
      b_.Cnd(rx, Src::V(rx), Src::V(vd), ge);
      b_.Cnd(ry, Src::V(ry), Src::V(vd), ge);
    }
    b_.V2(Op::v_mul_f32, rx, Src::V(rx), Src::S(uint16_t(d + 2)));
    b_.V2(Op::v_mul_f32, ry, Src::V(ry), Src::S(uint16_t(d + 3)));
    b_.V2(Op::v_mul_f32, rx, Src::V(rx), Src::V(w));
    b_.V2(Op::v_mul_f32, ry, Src::V(ry), Src::V(w));
    b_.V2(Op::v_and_b32, t, Src::U(2), Src::V(vs_index_vgpr_));
    b_.Cmp(Op::v_cmp_ne_u32, posx, Src::U(0), Src::V(t));
    b_.V2(Op::v_and_b32, t, Src::U(1), Src::V(vs_index_vgpr_));
    b_.Cmp(Op::v_cmp_ne_u32, posy, Src::U(0), Src::V(t));
    b_.Cnd(t, Src::V(rx).Neg(), Src::V(rx), posx);
    b_.V2(Op::v_add_f32, x, Src::V(x), Src::V(t));
    b_.Cnd(t, Src::V(ry).Neg(), Src::V(ry), posy);
    b_.V2(Op::v_add_f32, y, Src::V(y), Src::V(t));
    if (m.vertex.output_point_parameters) {
      pcx = Tmp();
      pcy = Tmp();
      b_.Cnd(pcx, Src::U(0), Src::F(1.0f), posx);
      b_.Cnd(pcy, Src::U(0), Src::F(1.0f), posy);
    }
  }
  if (line_) EmitLineExpand(x, y, z, w, line_killed);  // [dt-k]
  // ---- exports (the template's layout): positions, then parameters.
  uint8_t cm = v.clip_cull_pos_mask;
  uint32_t npos = 1 + ((cm & 0x0F) ? 1 : 0) + ((cm & 0xF0) ? 1 : 0);
  uint16_t zero = Tmp();
  b_.Mov(zero, Src::U(0));
  auto dsrc = [&](uint32_t k) -> uint16_t {
    return k < ndist ? uint16_t(dist + k) : zero;
  };
  {
    uint16_t pv[4] = {x, y, z, w};
    b_.Exp(exp_tgt::kPos0, 0xF, pv, npos == 1, false);
  }
  uint32_t pos_i = 1;
  for (uint32_t half = 0; half < 2; ++half) {
    uint8_t en = uint8_t((cm >> (4 * half)) & 0xF);
    if (!en) continue;
    uint16_t dv[4];
    for (uint32_t c = 0; c < 4; ++c) dv[c] = dsrc(half * 4 + c);
    b_.Exp(uint8_t(exp_tgt::kPos0 + pos_i), en, dv, pos_i + 1 == npos, false);
    ++pos_i;
  }
  for (uint32_t half = 0; half < 2; ++half) {
    if (v.clip_param[half] == 0xFF) continue;
    uint16_t dv[4];
    for (uint32_t c = 0; c < 4; ++c) dv[c] = dsrc(half * 4 + c);
    uint8_t en = uint8_t((cm >> (4 * half)) & 0xF);
    b_.Exp(uint8_t(exp_tgt::kParam0 + v.clip_param[half]), en ? en : 0xF, dv,
           false, false);
  }
  uint32_t im = m.vertex.interpolator_mask;
  for (uint32_t i = 0; i < 16; ++i) {
    if (!(im >> i & 1) || v.interp_param[i] == 0xFF) continue;
    uint16_t iv[4];
    for (uint32_t c = 0; c < 4; ++c)
      iv[c] = Slot(StageSlot(uint32_t(StageSlot::kInterp0) + i), c);
    b_.Exp(uint8_t(exp_tgt::kParam0 + v.interp_param[i]), 0xF, iv, false,
           false);
  }
  if (v.point_param != 0xFF) {
    if (out_psize) {
      uint16_t pv[4] = {psize, psize, psize, psize};
      b_.Exp(uint8_t(exp_tgt::kParam0 + v.point_param), 0x1, pv, false, false);
    } else if (points && m.vertex.output_point_parameters) {
      uint16_t pv[4] = {pcx, pcy, pcy, pcy};
      b_.Exp(uint8_t(exp_tgt::kParam0 + v.point_param), 0x3, pv, false, false);
    }
  }
  if (tes_ && v.export_prim_id && v.prim_id_param != 0xFF) {
    // [dt-j] Domain shader: gl_PrimitiveID of the PS = the patch ID of the
    // vertex (ACO: exp v8 en:r param), no LDS.
    uint16_t pv[4] = {v.vgpr_tes_patch_id, v.vgpr_tes_patch_id,
                      v.vgpr_tes_patch_id, v.vgpr_tes_patch_id};
    b_.Exp(uint8_t(exp_tgt::kParam0 + v.prim_id_param), 0x1, pv, false, false);
  } else if (v.export_prim_id && v.prim_id_param != 0xFF) {
    // This vertex's primitive ID from LDS (thread id in the subgroup).
    uint16_t s0 = STmp(), a = Tmp(), d = Tmp();
    b_.S2(Op::s_bfe_u32, s0, Src::S(v.sgpr_merged_wave_info),
          Src::U(24 | (4u << 16)));
    b_.S2(Op::s_lshl_b32, s0, Src::S(s0), Src::U(6));
    b_.V2(Op::v_mbcnt_lo_u32_b32, a, Src::U(0xFFFFFFFFu), Src::S(s0));
    b_.V2(Op::v_mbcnt_hi_u32_b32, a, Src::U(0xFFFFFFFFu), Src::V(a));
    b_.V2(Op::v_lshlrev_b32, a, Src::U(2), Src::V(a));
    b_.Ds(Op::ds_read_b32, d, a, 0, 0);
    uint16_t pv[4] = {d, d, d, d};
    b_.Exp(uint8_t(exp_tgt::kParam0 + v.prim_id_param), 0x1, pv, false, false);
  }
}

// ------------------------------------------------------------- PS
void DirectTranslator::EmitPsHead() {
  Mod m(mod_);
  const RegPlan& p = plan_;
  const TemplateAbi::Ps& a = abi_.ps;
  uint32_t pg = (m.pixel.param_gen_enable &&
                 m.pixel.param_gen_interpolator < register_count())
                    ? m.pixel.param_gen_interpolator
                    : UINT32_MAX;
  uint32_t im = m.pixel.interpolator_mask, cen = m.pixel.interpolators_centroid;
  bool any = (im & ((p.r_count >= 16 ? 0xFFFFu : ((1u << p.r_count) - 1)))) != 0 ||
             (pg != UINT32_MAX && m.pixel.param_gen_point);
  if (any && a.sgpr_prim_mask >= 0) {
    b_.S1(Op::s_mov_b32, reg::kM0, Src::S(uint16_t(a.sgpr_prim_mask)));
  }
  // [dt-d] RADV's bc_optimize (ac_nir_lower_ps_late, when the stage enables
  // both PERSP_CENTER and PERSP_CENTROID): the hardware does not compute the
  // centroid barycentrics when the wave holds only fully covered quads and
  // says so in PRIM_MASK bit 31; the shader then uses the center ones
  // (ACO: s_bitcmp1_b32 prim_mask, 31 + v_cndmask per component). Without
  // it the centroid VGPRs are stale on the console (fully covered waves:
  // the dt-c verify MISMATCH on centroid shaders, 3 of 4 pixels).
  uint8_t centroid_bary = a.vgpr_persp_centroid;
  bool any_centroid = false;
  for (uint32_t r = 0; r < p.r_count && r < 16; ++r)
    if (r != pg && (im >> r & 1) && (cen >> r & 1) && a.interp_attr[r] != 0xFF)
      any_centroid = true;
  if (any_centroid && a.vgpr_persp_centroid != 0xFF && a.vgpr_persp_center != 0xFF &&
      a.sgpr_prim_mask >= 0) {
    uint16_t cond = STmp();
    uint16_t sel = Tmp();
    Tmp();  // the pair
    b_.SC(Op::s_bitcmp1_b32, Src::S(uint16_t(a.sgpr_prim_mask)), Src::U(31));
    b_.S2(b_.MaskOp(Op::s_cselect_b32, Op::s_cselect_b64), cond,
          Src::Code(reg::kIntM1), Src::U(0));
    for (uint16_t k = 0; k < 2; ++k)
      b_.Cnd(uint16_t(sel + k), Src::V(uint16_t(a.vgpr_persp_centroid + k)),
             Src::V(uint16_t(a.vgpr_persp_center + k)), cond);
    centroid_bary = uint8_t(sel);  // VGPR index (Vintrp takes the number)
  }
  auto interp = [&](uint16_t dst, uint8_t attr, uint32_t c, bool centroid) {
    uint8_t bary = centroid && a.vgpr_persp_centroid != 0xFF
                       ? centroid_bary : a.vgpr_persp_center;
    b_.Vintrp(Op::v_interp_p1_f32, dst, bary, attr, uint8_t(c));
    b_.Vintrp(Op::v_interp_p2_f32, dst, uint8_t(bary + 1), attr, uint8_t(c));
  };
  for (uint32_t r = 0; r < p.r_count; ++r) {
    if (r == pg) continue;
    bool in = r < 16 && (im >> r & 1) && a.interp_attr[r] != 0xFF;
    for (uint32_t c = 0; c < 4; ++c) {
      if (in) interp(R(r, c), a.interp_attr[r], c, (cen >> r & 1) != 0);
      else b_.Mov(R(r, c), Src::U(0));
    }
  }
  // Colour / depth staging zeroed (Edge's Function variables), oC0 written
  // mask cleared.
  uint32_t cw = current_shader().writes_color_targets();
  for (uint32_t i = 0; i < 4; ++i)
    if (cw >> i & 1)
      for (uint32_t c = 0; c < 4; ++c)
        b_.Mov(Slot(StageSlot(uint32_t(StageSlot::kColor0) + i), c), Src::U(0));
  if (current_shader().writes_depth())
    b_.Mov(Slot(StageSlot::kDepth, 0), Src::U(0));
  if (cw & 1) b_.MaskMov(p.rt0_written, Src::U(0));
  if (pg == UINT32_MAX) return;
  // PsParamGen (no resolution scale): x = |floor(x)| + window x, back-facing
  // in the sign (polygons), y = |floor(y)| + window y, point in the sign, z =
  // point S (saturated) or line in the sign, w = point T or 0.
  uint16_t sys = uint16_t(p.const_tmp);
  SysLoad(0, 1, sys);
  SysLoad(offsetof(SC, param_gen_window_offset), 2, uint16_t(sys + 2));
  uint16_t gx = R(pg, 0), gy = R(pg, 1), gz = R(pg, 2), gw = R(pg, 3);
  uint16_t fx = Tmp(), fy = Tmp();
  // gl_FragCoord.xy = POS_FIXED_PT + 0.5 (ACO's load_frag_coord).
  b_.V2(Op::v_and_b32, fx, Src::U(0xFFFF), Src::V(a.vgpr_pos_fixed));
  b_.V2(Op::v_lshrrev_b32, fy, Src::U(16), Src::V(a.vgpr_pos_fixed));
  b_.V1(Op::v_cvt_f32_u32, fx, Src::V(fx));
  b_.V1(Op::v_cvt_f32_u32, fy, Src::V(fy));
  b_.V2(Op::v_add_f32, fx, Src::F(0.5f), Src::V(fx));
  b_.V2(Op::v_add_f32, fy, Src::F(0.5f), Src::V(fy));
  b_.V1(Op::v_floor_f32, fx, Src::V(fx));
  b_.V1(Op::v_floor_f32, fy, Src::V(fy));
  // [dt-c] Resolution scale: |floor(x)| * (1 / scale), then the window
  // offset (Edge: OpFMul after the floor; power-of-two scales only).
  const uint32_t sx = ScaleX(), sy = ScaleY();
  if (sx > 1) {
    b_.V2(Op::v_mul_f32, fx, Src::F(1.0f / float(sx)), Src::V(fx).Abs());
    b_.V2(Op::v_add_f32, gx, Src::S(uint16_t(sys + 2)), Src::V(fx));
  } else {
    b_.V2(Op::v_add_f32, gx, Src::S(uint16_t(sys + 2)), Src::V(fx).Abs());
  }
  if (sy > 1) {
    b_.V2(Op::v_mul_f32, fy, Src::F(1.0f / float(sy)), Src::V(fy).Abs());
    b_.V2(Op::v_add_f32, gy, Src::S(uint16_t(sys + 3)), Src::V(fy));
  } else {
    b_.V2(Op::v_add_f32, gy, Src::S(uint16_t(sys + 3)), Src::V(fy).Abs());
  }
  if (!m.pixel.param_gen_point) {
    uint16_t sel = STmp(), np = STmp();
    // front: FRONT_FACE > 0 (ACO load_front_face: v_cmp_lt_f32 0, ff).
    b_.Cmp(Op::v_cmp_lt_f32, sel, Src::U(0), Src::V(a.vgpr_front_face));
    b_.SC(Op::s_bitcmp0_b32, Src::S(sys), Src::U(ST::kSysFlag_PrimitivePolygonal_Shift));
    b_.S2(Op::s_cselect_b64, np, Src::U(0xFFFFFFFFu), Src::U(0));
    b_.MaskOr(sel, Src::S(sel), Src::S(np));
    uint16_t t = Tmp();
    b_.V2(Op::v_xor_b32, t, Src::U(kSignBit), Src::V(gx));
    b_.Cnd(gx, Src::V(t), Src::V(gx), sel);
    uint16_t ln = STmp();
    b_.SC(Op::s_bitcmp1_b32, Src::S(sys), Src::U(ST::kSysFlag_PrimitiveLine_Shift));
    b_.S2(Op::s_cselect_b32, ln, Src::U(kSignBit), Src::U(0));
    b_.Mov(gz, Src::S(ln));
    b_.Mov(gw, Src::U(0));
  } else {
    b_.V2(Op::v_xor_b32, gy, Src::U(kSignBit), Src::V(gy));
    uint8_t pa = a.point_coord_attr;
    if (pa == 0xFF) { Fail("PS template without point coordinates"); return; }
    interp(gz, pa, 0, false);
    interp(gw, pa, 1, false);
    // NClamp(pc, 0, 1) -> fsat -> v_add_f32 x, 0 clamp (ACO).
    b_.V2(Op::v_add_f32, gz, Src::V(gz), Src::U(0), true);
    b_.V2(Op::v_add_f32, gw, Src::V(gw), Src::U(0), true);
  }
}

void DirectTranslator::EmitPsTail() {
  Mod m(mod_);
  const RegPlan& p = plan_;
  const TemplateAbi::Ps& a = abi_.ps;
  ntmp_ = nstmp_ = 0;
  sys_quad_ = p.bools;  // [dt-c] bool constants are dead in the tail
  const Shader& sh = current_shader();
  uint32_t cw = sh.writes_color_targets();
  uint32_t used = cw & m.pixel.color_targets_used;
  bool w64 = abi_.wave64;
  uint16_t sys = uint16_t(p.const_tmp);
  SysLoad(0, 1, sys);  // flags
  // ---- alpha test + alpha to coverage, for the lanes that wrote oC0.
  bool a2c_block = (cw & 1) && !ps_early_;
  uint16_t smask = 0;
  if (a2c_block) {
    smask = Tmp();
    b_.Mov(smask, Src::U(0xFFFFFFFFu));  // (written lanes; others undefined)
    uint16_t save = STmp();
    b_.MaskMov(save, Src::S(reg::kExecLo));
    b_.MaskAnd(reg::kExecLo, Src::S(reg::kExecLo), Src::S(p.rt0_written));
    int32_t done = prog_.NewLabel();
    b_.Branch(Op::s_cbranch_execz, done);
    uint16_t alpha = Slot(StageSlot::kColor0, 3);
    uint16_t func = uint16_t(sys + 1), ref = uint16_t(sys + 2);
    b_.S2(Op::s_bfe_u32, func, Src::S(sys),
          Src::U(ST::kSysFlag_AlphaPassIfLess_Shift | (3u << 16)));
    int32_t no_test = prog_.NewLabel();
    b_.SC(Op::s_cmp_eq_u32, Src::S(func), Src::U(7));  // kAlways
    b_.Branch(Op::s_cbranch_scc1, no_test);
    SysLoad(offsetof(SC, alpha_test_reference), 1, ref);
    uint16_t pass = STmp(), c = STmp(), bitm = STmp();
    int32_t not_ne = prog_.NewLabel(), have = prog_.NewLabel();
    b_.SC(Op::s_cmp_eq_u32, Src::S(func), Src::U(5));  // kNotEqual
    b_.Branch(Op::s_cbranch_scc0, not_ne);
    b_.Cmp(Op::v_cmp_neq_f32, pass, Src::S(ref), Src::V(alpha));
    b_.Branch(Op::s_branch, have);
    prog_.Bind(not_ne);
    // less (bit 0): a < ref; equal (bit 1); greater (bit 2).
    const Op ops[3] = {Op::v_cmp_gt_f32, Op::v_cmp_eq_f32, Op::v_cmp_lt_f32};
    b_.MaskMov(pass, Src::U(0));
    for (uint32_t i = 0; i < 3; ++i) {
      b_.Cmp(ops[i], c, Src::S(ref), Src::V(alpha));
      b_.SC(Op::s_bitcmp1_b32, Src::S(func), Src::U(i));
      b_.S2(w64 ? Op::s_cselect_b64 : Op::s_cselect_b32, bitm,
            Src::U(0xFFFFFFFFu), Src::U(0));
      b_.MaskAnd(c, Src::S(c), Src::S(bitm));
      b_.MaskOr(pass, Src::S(pass), Src::S(c));
    }
    prog_.Bind(have);
    // OpKill for the failing lanes.
    b_.MaskAndn2(c, Src::S(reg::kExecLo), Src::S(pass));
    b_.MaskAndn2(p.live, Src::S(p.live), Src::S(c));
    b_.MaskAnd(reg::kExecLo, Src::S(reg::kExecLo), Src::S(pass));
    b_.Branch(Op::s_cbranch_execz, done);
    prog_.Bind(no_test);
    // Alpha to coverage (FBO): dither offset from the pixel position.
    uint16_t a2m = uint16_t(sys + 3);
    SysLoad(offsetof(SC, alpha_to_mask), 1, a2m);
    int32_t no_a2c = prog_.NewLabel();
    b_.SC(Op::s_cmp_eq_u32, Src::S(a2m), Src::U(0));
    b_.Branch(Op::s_cbranch_scc1, no_a2c);
    {
      uint16_t xi = Tmp(), yi = Tmp(), off = Tmp(), thr = Tmp(), cov = Tmp(),
               t = Tmp();
      // ConvertFToU(gl_FragCoord.xy) & 1 = the integer pixel position & 1.
      b_.V2(Op::v_and_b32, xi, Src::U(1), Src::V(a.vgpr_pos_fixed));
      b_.V3(Op::v_bfe_u32, yi, Src::V(a.vgpr_pos_fixed), Src::U(16), Src::U(1));
      b_.V3(Op::v_lshl_or_b32, off, Src::V(xi), Src::U(1), Src::V(yi));
      b_.V2(Op::v_lshlrev_b32, off, Src::U(1), Src::V(off));
      b_.V3(Op::v_bfe_u32, off, Src::S(a2m), Src::V(off), Src::U(2));
      b_.V1(Op::v_cvt_f32_u32, off, Src::V(off));
      b_.Mov(cov, Src::U(0));
      uint16_t ms = uint16_t(sys + 4);
      b_.S2(Op::s_bfe_u32, ms, Src::S(sys),
            Src::U(ST::kSysFlag_MsaaSamples_Shift | (2u << 16)));
      auto sample = [&](uint32_t s, float base, float scale) {
        uint16_t ge = STmp();
        b_.V2(Op::v_mul_f32, thr, Src::F(-scale), Src::V(off));
        b_.V2(Op::v_add_f32, thr, Src::F(base), Src::V(thr));
        b_.Cmp(Op::v_cmp_ge_f32, ge, Src::V(alpha), Src::V(thr));
        b_.V2(Op::v_or_b32, t, Src::U(1u << s), Src::V(cov));
        b_.Cnd(cov, Src::V(cov), Src::V(t), ge);
        --nstmp_;
      };
      int32_t l1x = prog_.NewLabel(), l2x = prog_.NewLabel(),
              lend = prog_.NewLabel();
      b_.SC(Op::s_cmp_eq_u32, Src::S(ms), Src::U(0));
      b_.Branch(Op::s_cbranch_scc1, l1x);
      b_.SC(Op::s_cmp_eq_u32, Src::S(ms), Src::U(2));
      b_.Branch(Op::s_cbranch_scc0, l2x);
      sample(0, 0.75f, 1.0f / 16.0f);
      sample(1, 0.25f, 1.0f / 16.0f);
      sample(2, 0.5f, 1.0f / 16.0f);
      sample(3, 1.0f, 1.0f / 16.0f);
      b_.Branch(Op::s_branch, lend);
      prog_.Bind(l2x);
      if (opt_.native_2x_msaa_with_attachments) {
        sample(1, 0.5f, 1.0f / 8.0f);
        sample(0, 1.0f, 1.0f / 8.0f);
      } else {
        sample(0, 0.5f, 1.0f / 8.0f);
        sample(3, 1.0f, 1.0f / 8.0f);
      }
      b_.Branch(Op::s_branch, lend);
      prog_.Bind(l1x);
      sample(0, 1.0f, 1.0f / 4.0f);
      prog_.Bind(lend);
      b_.Mov(smask, Src::V(cov));
      // Discard if no sample is covered (OpKill).
      uint16_t z = STmp();
      b_.Cmp(Op::v_cmp_eq_u32, z, Src::U(0), Src::V(cov));
      b_.MaskAndn2(p.live, Src::S(p.live), Src::S(z));
    }
    prog_.Bind(no_a2c);
    prog_.Bind(done);
    b_.MaskAnd(reg::kExecLo, Src::S(save), Src::S(p.live));
    nstmp_ = 0;  // the block's masks are dead now
  }
  // ---- colours: exponent bias, gamma, 7e3 clamp (Edge's FBO branch).
  uint16_t bias = uint16_t(sys + 4);  // 4 SGPRs
  if (cw) SysLoad(offsetof(SC, color_exp_bias), 4, bias);
  for (uint32_t i = 0; i < 4; ++i) {
    if (!(cw >> i & 1)) continue;
    uint16_t c[4];
    for (uint32_t k = 0; k < 4; ++k)
      c[k] = Slot(StageSlot(uint32_t(StageSlot::kColor0) + i), k);
    for (uint32_t k = 0; k < 4; ++k)
      b_.V2(Op::v_mul_f32, c[k], Src::S(uint16_t(bias + i)), Src::V(c[k]));
    int32_t no_gamma = prog_.NewLabel();
    b_.SC(Op::s_bitcmp1_b32, Src::S(sys),
          Src::U(ST::kSysFlag_ConvertColor0ToGamma_Shift + i));
    b_.Branch(Op::s_cbranch_scc0, no_gamma);
    for (uint32_t k = 0; k < 3; ++k) {
      // LinearToPWLGamma (not pre-saturated): NClamp -> v_add_f32 x, 0 clamp.
      uint16_t s = Tmp(), sc = Tmp(), of = Tmp(), m3 = STmp(), m1 = STmp(),
               m2 = STmp();
      b_.V2(Op::v_add_f32, s, Src::V(c[k]), Src::U(0), true);
      b_.Cmp(Op::v_cmp_le_f32, m3, Src::F(512.0f / 1023.0f), Src::V(s));
      b_.Cmp(Op::v_cmp_le_f32, m1, Src::F(64.0f / 1023.0f), Src::V(s));
      b_.Cmp(Op::v_cmp_le_f32, m2, Src::F(128.0f / 1023.0f), Src::V(s));
      uint16_t s32 = Tmp(), s10 = Tmp(), o32 = Tmp(), o10 = Tmp();
      b_.Cnd(s32, Src::F(1023.0f / 4.0f), Src::F(1023.0f / 8.0f), m3);
      b_.Cnd(o32, Src::F(64.0f / 255.0f), Src::F(128.0f / 255.0f), m3);
      b_.Cnd(s10, Src::F(1023.0f), Src::F(1023.0f / 2.0f), m1);
      b_.Cnd(o10, Src::U(0), Src::F(32.0f / 255.0f), m1);
      b_.Cnd(sc, Src::V(s10), Src::V(s32), m2);
      b_.Cnd(of, Src::V(o10), Src::V(o32), m2);
      // trunc(linear * scale) * (1 / 255) + offset.
      b_.V2(Op::v_mul_f32, s, Src::V(s), Src::V(sc));
      b_.V1(Op::v_trunc_f32, s, Src::V(s));
      b_.V2(Op::v_mul_f32, s, Src::F(1.0f / 255.0f), Src::V(s));
      b_.V2(Op::v_add_f32, c[k], Src::V(s), Src::V(of));
      ntmp_ -= 7;
      nstmp_ -= 3;
    }
    prog_.Bind(no_gamma);
    int32_t no_7e3 = prog_.NewLabel();
    b_.SC(Op::s_bitcmp1_b32, Src::S(sys),
          Src::U(ST::kSysFlag_Color0Is7e3_Shift + i));
    b_.Branch(Op::s_cbranch_scc0, no_7e3);
    for (uint32_t k = 0; k < 3; ++k)
      b_.V3(Op::v_med3_f32, c[k], Src::F(31.875f), Src::U(0), Src::V(c[k]));
    b_.V2(Op::v_add_f32, c[3], Src::V(c[3]), Src::U(0), true);
    prog_.Bind(no_7e3);
  }
  nstmp_ = 0;
  // ---- RT0 pre-multiply for MIN / MAX blending (FBO copy).
  uint16_t outc[4][4];
  for (uint32_t i = 0; i < 4; ++i)
    for (uint32_t k = 0; k < 4; ++k)
      outc[i][k] = (cw >> i & 1)
                       ? Slot(StageSlot(uint32_t(StageSlot::kColor0) + i), k)
                       : 0;
  if (used & 1) {
    auto rgbf = m.pixel.rt0_blend_rgb_factor_for_premult;
    auto af = m.pixel.rt0_blend_a_factor_for_premult;
    using BF = xenos::BlendFactor;
    uint16_t* c = outc[0];
    uint16_t bc = uint16_t(p.stmp + 8);  // blend constant (4)
    bool need_bc = false;
    for (BF f : {rgbf, af})
      need_bc |= f == BF::kConstantColor || f == BF::kConstantAlpha ||
                 f == BF::kOneMinusConstantColor ||
                 f == BF::kOneMinusConstantAlpha;
    if (need_bc) SysLoad(offsetof(SC, edram_blend_constant), 4, bc);
    // Factor component k (k = 3: alpha) as a source operand.
    auto factor = [&](BF f, uint32_t k) -> Src {
      uint16_t t;
      switch (f) {
        case BF::kZero: return Src::U(0);
        case BF::kSrcColor: return Src::V(c[k]);
        case BF::kOneMinusSrcColor:
          t = Tmp(); b_.V2(Op::v_sub_f32, t, Src::F(1.0f), Src::V(c[k]));
          return Src::V(t);
        case BF::kSrcAlpha: return Src::V(c[3]);
        case BF::kOneMinusSrcAlpha:
          t = Tmp(); b_.V2(Op::v_sub_f32, t, Src::F(1.0f), Src::V(c[3]));
          return Src::V(t);
        case BF::kConstantColor: return Src::S(uint16_t(bc + k));
        case BF::kConstantAlpha: return Src::S(uint16_t(bc + 3));
        case BF::kOneMinusConstantColor:
          t = Tmp(); b_.V2(Op::v_sub_f32, t, Src::F(1.0f), Src::S(uint16_t(bc + k)));
          return Src::V(t);
        case BF::kOneMinusConstantAlpha:
          t = Tmp(); b_.V2(Op::v_sub_f32, t, Src::F(1.0f), Src::S(uint16_t(bc + 3)));
          return Src::V(t);
        default: return Src::F(1.0f);
      }
    };
    if (rgbf != BF::kOne) {
      // Factors read the pre-multiply colour: compute them all first.
      Src f[3];
      for (uint32_t k = 0; k < 3; ++k) f[k] = factor(rgbf, k);
      uint16_t r[3];
      for (uint32_t k = 0; k < 3; ++k) {
        r[k] = Tmp();
        b_.V2(Op::v_mul_f32, r[k], Src::V(c[k]), f[k]);
      }
      for (uint32_t k = 0; k < 3; ++k) c[k] = r[k];
    }
    if (af != BF::kOne) {
      // (After the RGB multiply: Edge's alpha factor reads the colour with
      // the new RGB and the original alpha.)
      Src f = factor(af, 3);
      uint16_t r = Tmp();
      b_.V2(Op::v_mul_f32, r, Src::V(c[3]), f);
      c[3] = r;
    }
  }
  // ---- depth (CompleteFragmentShader_DSV_DepthTo24Bit).
  auto dm = m.pixel.depth_stencil_mode;
  bool f24 = dm == Mod::DepthStencilMode::kFloat24Truncating ||
             dm == Mod::DepthStencilMode::kFloat24Rounding;
  bool depth_out = sh.writes_depth() || f24;
  uint16_t dv = 0;
  if (depth_out) {
    dv = Tmp();
    if (sh.writes_depth()) {
      b_.Mov(dv, Src::V(Slot(StageSlot::kDepth, 0)));
    } else {
      // NClamp(z * 2, 0, 1): the clamp bit on the multiply (ACO).
      b_.V2(Op::v_mul_f32, dv, Src::F(2.0f), Src::V(a.vgpr_pos_z), true);
    }
    if (!f24) {
      uint16_t h = Tmp(), s = STmp();
      b_.V2(Op::v_mul_f32, h, Src::F(0.5f), Src::V(dv));
      b_.SC(Op::s_bitcmp1_b32, Src::S(sys), Src::U(ST::kSysFlag_DepthFloat24_Shift));
      b_.S2(w64 ? Op::s_cselect_b64 : Op::s_cselect_b32, s, Src::U(0xFFFFFFFFu),
            Src::U(0));
      b_.Cnd(dv, Src::V(dv), Src::V(h), s);
    } else if (dm == Mod::DepthStencilMode::kFloat24Truncating) {
      // Representable (>= 0x2E800000): clear max(116 - exponent, 3) low
      // bits, * 0.5; else 0.
      uint16_t e = Tmp(), msk = Tmp(), rep = STmp();
      b_.V3(Op::v_bfe_u32, e, Src::V(dv), Src::U(23), Src::U(8));
      b_.V2(Op::v_sub_nc_u32, e, Src::U(116), Src::V(e));
      b_.V2(Op::v_max_i32, e, Src::U(3), Src::V(e));
      b_.V2(Op::v_lshlrev_b32, msk, Src::V(e), Src::U(0xFFFFFFFFu));
      b_.V2(Op::v_and_b32, msk, Src::V(msk), Src::V(dv));
      b_.V2(Op::v_mul_f32, msk, Src::F(0.5f), Src::V(msk));
      b_.Cmp(Op::v_cmp_le_u32, rep, Src::U(0x2E800000u), Src::V(dv));
      b_.Cnd(dv, Src::U(0), Src::V(msk), rep);
    } else {
      // Round trip through 20e4, nearest even (PreClampedDepthTo20e4 +
      // Depth20e4To32 with the 0...0.5 remap); integer ops are exact.
      uint16_t f = dv, den = Tmp(), sh2 = Tmp(), b = Tmp(), t = Tmp();
      uint16_t small = STmp();
      // denormal: ((f & 0x7FFFFF) | 0x800000) >> min(113 - (f >> 23), 24)
      b_.V2(Op::v_and_b32, den, Src::U(0x7FFFFFu), Src::V(f));
      b_.V2(Op::v_or_b32, den, Src::U(0x800000u), Src::V(den));
      b_.V2(Op::v_lshrrev_b32, sh2, Src::U(23), Src::V(f));
      b_.V2(Op::v_sub_nc_u32, sh2, Src::U(113), Src::V(sh2));
      b_.V2(Op::v_min_u32, sh2, Src::U(24), Src::V(sh2));
      b_.V2(Op::v_lshrrev_b32, den, Src::V(sh2), Src::V(den));
      // normal: f - (112 << 23)
      b_.V2(Op::v_sub_nc_u32, b, Src::V(f), Src::U(112u << 23));
      b_.Cmp(Op::v_cmp_gt_u32, small, Src::U(0x38800000u), Src::V(f));
      b_.Cnd(b, Src::V(b), Src::V(den), small);
      // round: b += 3 + ((b >> 3) & 1); f24 = (b >> 3) & 0xFFFFFF
      b_.V3(Op::v_bfe_u32, t, Src::V(b), Src::U(3), Src::U(1));
      b_.V3(Op::v_add3_u32, b, Src::V(b), Src::U(3), Src::V(t));
      b_.V3(Op::v_bfe_u32, b, Src::V(b), Src::U(3), Src::U(24));
      // Depth20e4To32 (remap 0...0.5: bias 111): exponent e = b >> 20 (4),
      // mantissa m = b & 0xFFFFF.
      uint16_t ex = Tmp(), mn = Tmp(), msb = Tmp(), dm2 = Tmp(), de = Tmp();
      uint16_t nz = STmp(), isn = STmp();
      b_.V3(Op::v_bfe_u32, ex, Src::V(b), Src::U(20), Src::U(4));
      b_.V2(Op::v_and_b32, mn, Src::U(0xFFFFFu), Src::V(b));
      // findMSB(m) (31 - clz; -1 for 0 -> ignored by the selects below).
      b_.V1(Op::v_ffbh_u32, msb, Src::V(mn));
      b_.V2(Op::v_sub_nc_u32, msb, Src::U(31), Src::V(msb));
      // denormal: e' = msb - 19, m' = m << (20 - msb)
      b_.V2(Op::v_sub_nc_u32, de, Src::V(msb), Src::U(19));
      b_.V2(Op::v_sub_nc_u32, t, Src::U(20), Src::V(msb));
      b_.V2(Op::v_lshlrev_b32, dm2, Src::V(t), Src::V(mn));
      b_.Cmp(Op::v_cmp_ne_u32, nz, Src::U(0), Src::V(mn));
      b_.Cnd(de, Src::U(uint32_t(-int32_t(111))), Src::V(de), nz);
      b_.Cnd(dm2, Src::U(0), Src::V(dm2), nz);
      b_.Cmp(Op::v_cmp_ne_u32, isn, Src::U(0), Src::V(ex));
      b_.Cnd(ex, Src::V(de), Src::V(ex), isn);
      b_.Cnd(mn, Src::V(dm2), Src::V(mn), isn);
      // f32 = (mantissa | (e + 111) << 20) << 3 (bitfield insert of 8 bits)
      b_.V2(Op::v_add_nc_u32, ex, Src::U(111), Src::V(ex));
      b_.V2(Op::v_and_b32, ex, Src::U(0xFF), Src::V(ex));
      b_.V2(Op::v_and_b32, mn, Src::U(0xFFFFFu), Src::V(mn));
      b_.V3(Op::v_lshl_or_b32, t, Src::V(ex), Src::U(20), Src::V(mn));
      b_.V2(Op::v_lshlrev_b32, dv, Src::U(3), Src::V(t));
    }
  }
  // ---- RADV: poly-line smoothing alpha (dynamic PS state).
  if ((used & 1) && a.sgpr_ps_state >= 0) {
    uint16_t pst = uint16_t(a.sgpr_ps_state);
    uint16_t cnt = Tmp(), s = STmp(), t = Tmp();
    b_.Mov(cnt, Src::U(1));
    if (a.vgpr_sample_coverage != 0xFF) {
      b_.SC(Op::s_bitcmp1_b32, Src::S(pst), Src::U(26));
      b_.S2(w64 ? Op::s_cselect_b64 : Op::s_cselect_b32, s, Src::U(0xFFFFFFFFu),
            Src::U(0));
      b_.Cnd(cnt, Src::V(cnt), Src::V(a.vgpr_sample_coverage), s);
    }
    b_.V2(Op::v_bcnt_u32_b32, cnt, Src::V(cnt), Src::U(0));
    b_.V1(Op::v_cvt_f32_u32, cnt, Src::V(cnt));
    b_.V2(Op::v_mul_f32, cnt, Src::F(0.25f), Src::V(cnt));
    b_.V2(Op::v_mul_f32, t, Src::V(outc[0][3]), Src::V(cnt));
    uint16_t b2 = uint16_t(sys + 8);
    b_.S2(Op::s_bfe_u32, b2, Src::S(pst), Src::U(4 | (2u << 16)));
    b_.SC(Op::s_cmp_eq_u32, Src::S(b2), Src::U(3));
    b_.S2(w64 ? Op::s_cselect_b64 : Op::s_cselect_b32, s, Src::U(0xFFFFFFFFu),
          Src::U(0));
    uint16_t na = Tmp();
    b_.Cnd(na, Src::V(outc[0][3]), Src::V(t), s);
    outc[0][3] = na;
  }
  // ---- epilog layout: depth, sample mask, colours (4 a target index).
  bool smask_out = a2c_block;
  out_.ps_exports_depth = depth_out;
  out_.ps_exports_sample_mask = smask_out;
  out_.ps_color_targets = uint8_t(used);
  if (a.no_epilog) {
    // [dt-e] No colour target written = no epilog (RADV): the shader exports
    // MRTZ itself as ac_nir_lower_ps_late / ACO do on gfx10.3 - the last
    // export with done + valid mask, exec = the live lanes:
    //   depth only            32_R          en 0x1, x = depth
    //   depth + sample mask   32_ABGR       en 0x5, x = depth, z = mask
    //   sample mask only      UINT16_ABGR   compressed, en 0xC, vsrc1 = mask
    //   nothing, can kill     null export (done, valid mask)
    //   nothing, no kill      no export
    if (used) { Fail("colour targets with a template without epilog"); return; }
    const bool kill = kill_seen_ || ((cw & 1) && !ps_early_);
    b_.MaskMov(reg::kExecLo, Src::S(p.live));
    uint16_t ev[4];
    if (depth_out || smask_out) {
      uint16_t d0 = depth_out ? dv : smask;
      for (auto& r : ev) r = d0;
      uint8_t en = 0;
      bool compr = false;
      if (depth_out) {
        en = 0x1;
        if (smask_out) { ev[2] = smask; en |= 0x4; }
      } else {
        ev[1] = smask;
        en = 0xC;
        compr = true;
      }
      Inst& e = b_.Exp(exp_tgt::kMrtZ, en, ev, true, true);
      if (compr) e.aux |= kExpCompr;
    } else if (kill) {
      uint16_t z = Tmp();
      for (auto& r : ev) r = z;
      b_.Exp(exp_tgt::kNull, 0, ev, true, true);
    }
    return;
  }
  uint32_t base = (depth_out ? 1 : 0) + (smask_out ? 1 : 0);
  // Parallel move: stage everything above the epilog range first.
  uint16_t hi = p.vgpr_end;
  std::vector<std::pair<uint16_t, uint16_t>> mv;  // dst, src
  if (depth_out) mv.push_back({0, dv});
  if (smask_out) mv.push_back({uint16_t(depth_out ? 1 : 0), smask});
  for (uint32_t i = 0; i < 4; ++i)
    if (used >> i & 1)
      for (uint32_t k = 0; k < 4; ++k)
        mv.push_back({uint16_t(base + i * 4 + k), outc[i][k]});
  for (size_t k = 0; k < mv.size(); ++k)
    b_.Mov(uint16_t(hi + k), Src::V(mv[k].second));
  for (size_t k = 0; k < mv.size(); ++k)
    b_.Mov(mv[k].first, Src::V(uint16_t(hi + k)));
  plan_.vgpr_end = uint16_t(std::max<uint32_t>(hi + uint32_t(mv.size()),
                                               base + 16));
  b_.MaskMov(reg::kExecLo, Src::S(p.live));
  uint16_t pc = uint16_t(p.stmp + 14);
  b_.S1(Op::s_mov_b32, pc, Src::S(uint16_t(a.sgpr_epilog_pc)));
  b_.S1(Op::s_mov_b32, uint16_t(pc + 1), Src::U(a.epilog_pc_hi));
  Inst& j = b_.Emit(Op::s_setpc_b64);
  j.nsrc = 1;
  j.src[0] = Src::S(pc);
}

// ------------------------------------------------------------- VS rect head
// [dt-h] Edge's kRectangleListAsTriangleStrip (StartVertexOrTessEvalShader-
// InMain, the rect loop of StartTranslation / CompleteTranslation,
// CompleteVertexOrTessEvalShaderInMain). Edge runs the guest body for the
// rectangle's 3 guest vertices, keeps every run's position and
// interpolators, picks the diagonal from the host-converted XY edge lengths
// and builds the strip vertex: v0 / v1 / v2 / (v1 - v0) + v2.
// Here the body is emitted once inside a uniform 6-iteration loop: runs
// 0..2 = guest vertices 0..2 (positions P0..P2 kept; the position output
// carries over from run to run as Edge's output variable does), then the
// diagonal (vi0, vi1, vi2 per lane), runs 3..5 = guest vertices vi0, vi1,
// vi2 of the lane (the body is a function of r0.x and the constants: the
// same values as Edge's runs vi0..vi2), folded into one interpolator bank in
// Edge's operation order. Every run starts from Edge's
// ResetUcodeInvocationStateInMain + ResetVertexShaderInvocationStateInMain;
// the point size / kill outputs of run 2 (Edge's final values) are kept.

// The 3 guest indices of this host vertex's rectangle (rect = gl_VertexIndex
// >> 2, guest vertex = rect * 3 + i): Edge's load (index buffer in shared
// memory, 16 / 32-bit, endian) when enabled and in bounds, 0 out of bounds,
// + vertex_base_index.
void DirectTranslator::EmitRectIndexLoads(uint16_t sys) {
  uint16_t vi = vs_index_vgpr_;
  uint16_t base = Tmp(), idx = Tmp(), t = Tmp(), addr = Tmp(), dw = Tmp();
  b_.V2(Op::v_lshrrev_b32, base, Src::U(2), Src::V(vi));
  // OpIMul(rect, 3) (rect < 2^30: no wrap) = rect << 1 + rect.
  b_.V3(Op::v_lshl_add_u32, base, Src::V(base), Src::U(1), Src::V(base));
  uint16_t inb = STmp(), ld = STmp(), sh = STmp();
  b_.S2(Op::s_bfe_u32, sh, Src::S(sys),
        Src::U(ST::kSysFlag_ComputeOrPrimitiveVertexIndexLoad32Bit_Shift |
               (1u << 16)));
  b_.S2(Op::s_add_u32, sh, Src::S(sh), Src::U(1));  // 32-bit: 2, else 1
  for (uint32_t i = 0; i < 3; ++i) {
    if (i) b_.V2(Op::v_add_nc_u32, idx, Src::U(i), Src::V(base));
    else b_.Mov(idx, Src::V(base));
    b_.Cmp(Op::v_cmp_gt_u32, inb, Src::S(uint16_t(sys + 2)), Src::V(idx));
    int32_t skip = prog_.NewLabel();
    b_.SC(Op::s_bitcmp1_b32, Src::S(sys),
          Src::U(ST::kSysFlag_ComputeOrPrimitiveVertexIndexLoad_Shift));
    b_.Branch(Op::s_cbranch_scc0, skip);
    b_.AndSaveExec(ld, Src::S(inb));
    {
      int32_t is16 = prog_.NewLabel(), have = prog_.NewLabel();
      b_.V3(Op::v_lshl_add_u32, addr, Src::V(idx), Src::S(sh),
            Src::S(uint16_t(sys + 1)));
      b_.V2(Op::v_and_b32, t, Src::U(0xFFFFFFFCu), Src::V(addr));
      b_.Mubuf(Op::buffer_load_dword, dw, t, plan_.desc_shared, 0, kBufOffen);
      b_.SC(Op::s_cmp_eq_u32, Src::S(sh), Src::U(2));
      b_.Branch(Op::s_cbranch_scc0, is16);
      b_.Mov(idx, Src::V(dw));
      b_.Branch(Op::s_branch, have);
      prog_.Bind(is16);
      b_.V2(Op::v_and_b32, t, Src::U(2), Src::V(addr));
      b_.V2(Op::v_lshlrev_b32, t, Src::U(3), Src::V(t));
      b_.V3(Op::v_bfe_u32, idx, Src::V(dw), Src::V(t), Src::U(16));
      prog_.Bind(have);
      EmitEndianSwap(idx, uint16_t(sys + 3), t);
    }
    b_.MaskMov(reg::kExecLo, Src::S(ld));
    prog_.Bind(skip);
    b_.Cnd(idx, Src::U(0), Src::V(idx), inb);
    b_.V2(Op::v_add_nc_u32, uint16_t(rect_g_ + i), Src::S(uint16_t(sys + 4)),
          Src::V(idx));
  }
}

// Loop top: exec = the vertex lanes, Edge's per-run reset, r0.x.
void DirectTranslator::EmitRectIterStart() {
  const RegPlan& p = plan_;
  Mod m(mod_);
  ntmp_ = nstmp_ = 0;
  b_.MaskMov(reg::kExecLo, Src::S(rect_exec_));
  // ResetUcodeInvocationStateInMain: p0, loop counts, aL, a0, previous
  // scalar, vfetch address / bound, tfetch LOD / gradients.
  b_.MaskMov(p.pred, Src::U(0));
  b_.MaskMov(p.live, Src::S(reg::kExecLo));
  for (uint32_t k = 0; k < (has_loops_ ? 4u : 1u); ++k)
    b_.S1(Op::s_mov_b32, uint16_t(p.al + k), Src::U(0));
  if (has_loops_)
    for (uint32_t k = 0; k < 4; ++k)
      b_.S1(Op::s_mov_b32, uint16_t(p.loop_cnt + k), Src::U(0));
  for (uint32_t k = 0; k < nmasks_; ++k)
    b_.MaskMov(MaskSgpr(int16_t(k)), Src::U(0));
  if (nunsafe_) b_.S1(Op::s_mov_b32, p.cf_defer_sp, Src::U(0));
  b_.Mov(p.a0, Src::U(0));
  b_.Mov(p.ps, Src::U(0));
  if (p.fetch_vgpr)
    for (uint32_t k = 0; k < uint32_t(dtf::FetchRegs::kPersistVgprs); ++k)
      b_.Mov(uint16_t(p.fetch_vgpr + k), Src::U(0));
  // ResetVertexShaderInvocationStateInMain: point size / edge flag / kill,
  // registers, interpolators (not the position).
  if (current_shader().writes_point_size_edge_flag_kill_vertex() & 0b101) {
    b_.Mov(Slot(StageSlot::kPointSize, 0), Src::F(-1.0f));
    for (uint32_t c = 1; c < 4; ++c) b_.Mov(Slot(StageSlot::kPointSize, c), Src::U(0));
  }
  for (uint32_t r = 0; r < p.r_count; ++r)
    for (uint32_t c = 0; c < 4; ++c) b_.Mov(R(r, c), Src::U(0));
  uint32_t im = m.vertex.interpolator_mask;
  for (uint32_t i = 0; i < 16; ++i)
    if (im >> i & 1)
      for (uint32_t c = 0; c < 4; ++c)
        b_.Mov(Slot(StageSlot(uint32_t(StageSlot::kInterp0) + i), c), Src::U(0));
  if (!p.r_count) return;
  // r0.x = float(guest index of this run): slot it % 3 (runs 3..5: the
  // lane's vi0..vi2, written over the slots after run 2).
  uint16_t k = STmp();
  b_.S2(Op::s_sub_u32, k, Src::S(rect_it_), Src::U(3));
  b_.SC(Op::s_cmp_lt_u32, Src::S(rect_it_), Src::U(3));
  b_.S2(Op::s_cselect_b32, k, Src::S(rect_it_), Src::S(k));
  int32_t n1 = prog_.NewLabel(), n2 = prog_.NewLabel(), done = prog_.NewLabel();
  b_.SC(Op::s_cmp_eq_u32, Src::S(k), Src::U(0));
  b_.Branch(Op::s_cbranch_scc0, n1);
  b_.V1(Op::v_cvt_f32_i32, R(0, 0), Src::V(rect_g_));
  b_.Branch(Op::s_branch, done);
  prog_.Bind(n1);
  b_.SC(Op::s_cmp_eq_u32, Src::S(k), Src::U(1));
  b_.Branch(Op::s_cbranch_scc0, n2);
  b_.V1(Op::v_cvt_f32_i32, R(0, 0), Src::V(uint16_t(rect_g_ + 1)));
  b_.Branch(Op::s_branch, done);
  prog_.Bind(n2);
  b_.V1(Op::v_cvt_f32_i32, R(0, 0), Src::V(uint16_t(rect_g_ + 2)));
  prog_.Bind(done);
  ntmp_ = nstmp_ = 0;
}

void DirectTranslator::RectMasks(uint16_t vi, uint16_t z0, uint16_t z1) {
  b_.Cmp(Op::v_cmp_eq_u32, z0, Src::U(0), Src::V(vi));
  b_.Cmp(Op::v_cmp_eq_u32, z1, Src::U(1), Src::V(vi));
}

// After run 2 (P0..P2 known): the diagonal. Edge: XY converted as the
// geometry-shader path sees it (W / XY flags, ndc scale / offset), squared
// edge lengths e_i = dot(c[(2 + i) % 3] - c[(1 + i) % 3]) (OpDot: ACO's
// v_mul_f32 x + v_fma_f32 y, as the clip distances), vi0 = e0 > e1 && e0 >
// e2 ? 0 : e1 > e2 ? 1 : 2, vi1 / vi2 the next ones. Then the run slots get
// the guest indices of vi0..vi2.
void DirectTranslator::EmitRectDiagonal() {
  const RegPlan& p = plan_;
  uint16_t sys = uint16_t(p.const_tmp);
  uint16_t sv = sys_quad_;
  sys_quad_ = p.est_desc;  // free here (not inside the body)
  SysLoad(0, 1, sys);
  SysLoad(offsetof(SC, ndc_scale), 8, uint16_t(sys + 4));  // scale, dmin, offset, dmax
  sys_quad_ = sv;
  uint16_t sc = uint16_t(sys + 4), of = uint16_t(sys + 8);
  uint16_t cv[3][2];
  uint16_t w = Tmp(), t = Tmp();
  for (uint32_t j = 0; j < 3; ++j) {
    uint16_t px = uint16_t(rect_p_ + 4 * j), py = uint16_t(px + 1),
             pw = uint16_t(px + 3);
    uint16_t x = Tmp(), y = Tmp();
    cv[j][0] = x;
    cv[j][1] = y;
    b_.Mov(w, Src::V(pw));
    int32_t l1 = prog_.NewLabel(), l2 = prog_.NewLabel();
    b_.SC(Op::s_bitcmp1_b32, Src::S(sys), Src::U(ST::kSysFlag_WNotReciprocal_Shift));
    b_.Branch(Op::s_cbranch_scc1, l1);
    b_.V1(Op::v_rcp_f32, w, Src::V(pw));  // OpFDiv(1, w) -> frcp
    prog_.Bind(l1);
    b_.Mov(x, Src::V(px));
    b_.Mov(y, Src::V(py));
    b_.SC(Op::s_bitcmp1_b32, Src::S(sys), Src::U(ST::kSysFlag_XYDividedByW_Shift));
    b_.Branch(Op::s_cbranch_scc0, l2);
    b_.V2(Op::v_mul_f32, x, Src::V(px), Src::V(w));
    b_.V2(Op::v_mul_f32, y, Src::V(py), Src::V(w));
    prog_.Bind(l2);
    // xy * ndc_scale.xy + ndc_offset.xy * w (NoContraction).
    b_.V2(Op::v_mul_f32, x, Src::V(x), Src::S(sc));
    b_.V2(Op::v_mul_f32, t, Src::S(of), Src::V(w));
    b_.V2(Op::v_add_f32, x, Src::V(x), Src::V(t));
    b_.V2(Op::v_mul_f32, y, Src::V(y), Src::S(uint16_t(sc + 1)));
    b_.V2(Op::v_mul_f32, t, Src::S(uint16_t(of + 1)), Src::V(w));
    b_.V2(Op::v_add_f32, y, Src::V(y), Src::V(t));
  }
  uint16_t e[3];
  for (uint32_t i = 0; i < 3; ++i) {
    const uint16_t* a = cv[(1 + i) % 3];
    const uint16_t* bb = cv[(2 + i) % 3];
    uint16_t ex = Tmp(), ey = Tmp();
    e[i] = Tmp();
    b_.V2(Op::v_sub_f32, ex, Src::V(bb[0]), Src::V(a[0]));
    b_.V2(Op::v_sub_f32, ey, Src::V(bb[1]), Src::V(a[1]));
    b_.V2(Op::v_mul_f32, e[i], Src::V(ex), Src::V(ex));
    b_.V3(Op::v_fma_f32, e[i], Src::V(ey), Src::V(ey), Src::V(e[i]));
  }
  uint16_t c01 = STmp(), c02 = STmp(), c12 = STmp();
  b_.Cmp(Op::v_cmp_gt_f32, c01, Src::V(e[0]), Src::V(e[1]));
  b_.Cmp(Op::v_cmp_gt_f32, c02, Src::V(e[0]), Src::V(e[2]));
  b_.Cmp(Op::v_cmp_gt_f32, c12, Src::V(e[1]), Src::V(e[2]));
  b_.MaskAnd(c01, Src::S(c01), Src::S(c02));
  b_.Cnd(rect_vi_, Src::U(2), Src::U(1), c12);
  b_.Cnd(rect_vi_, Src::V(rect_vi_), Src::U(0), c01);
  if (!p.r_count) return;
  // Run slots 0..2 = guest indices of vi0, vi1, vi2.
  uint16_t z0 = c02, z1 = c12;
  RectMasks(rect_vi_, z0, z1);
  uint16_t g[3] = {rect_g_, uint16_t(rect_g_ + 1), uint16_t(rect_g_ + 2)};
  uint16_t n[3] = {Tmp(), Tmp(), Tmp()};
  for (uint32_t k = 0; k < 3; ++k) {
    // vi_k == vi0 + k (wrapped): z0 -> g[k], z1 -> g[k + 1], else g[k + 2].
    b_.Cnd(n[k], Src::V(g[(k + 2) % 3]), Src::V(g[(k + 1) % 3]), z1);
    b_.Cnd(n[k], Src::V(n[k]), Src::V(g[k]), z0);
  }
  for (uint32_t k = 0; k < 3; ++k) b_.Mov(g[k], Src::V(n[k]));
}

// End of a run (exec = the vertex lanes): keep / fold this run's outputs,
// then the next run or out of the loop.
void DirectTranslator::EmitRectIterEnd() {
  Mod m(mod_);
  ntmp_ = nstmp_ = 0;
  b_.MaskMov(reg::kExecLo, Src::S(rect_exec_));
  uint32_t im = m.vertex.interpolator_mask;
  int32_t n0 = prog_.NewLabel(), n1 = prog_.NewLabel(), n2 = prog_.NewLabel(),
          n3 = prog_.NewLabel(), is5 = prog_.NewLabel(), done = prog_.NewLabel();
  auto keep_pos = [&](uint32_t j) {
    for (uint32_t c = 0; c < 4; ++c)
      b_.Mov(uint16_t(rect_p_ + 4 * j + c), Src::V(Slot(StageSlot::kPosition, c)));
  };
  b_.SC(Op::s_cmp_eq_u32, Src::S(rect_it_), Src::U(0));
  b_.Branch(Op::s_cbranch_scc0, n0);
  keep_pos(0);
  b_.Branch(Op::s_branch, done);
  prog_.Bind(n0);
  b_.SC(Op::s_cmp_eq_u32, Src::S(rect_it_), Src::U(1));
  b_.Branch(Op::s_cbranch_scc0, n1);
  keep_pos(1);
  b_.Branch(Op::s_branch, done);
  prog_.Bind(n1);
  b_.SC(Op::s_cmp_eq_u32, Src::S(rect_it_), Src::U(2));
  b_.Branch(Op::s_cbranch_scc0, n2);
  keep_pos(2);
  if (rect_pts_)
    for (uint32_t c = 0; c < 4; ++c)
      b_.Mov(uint16_t(rect_pts_ + c), Src::V(Slot(StageSlot::kPointSize, c)));
  EmitRectDiagonal();
  ntmp_ = nstmp_ = 0;
  b_.Branch(Op::s_branch, done);
  prog_.Bind(n2);
  b_.SC(Op::s_cmp_eq_u32, Src::S(rect_it_), Src::U(3));
  b_.Branch(Op::s_cbranch_scc0, n3);
  {
    uint32_t a = 0;
    for (uint32_t i = 0; i < 16; ++i)
      if (im >> i & 1)
        for (uint32_t c = 0; c < 4; ++c, ++a)
          b_.Mov(uint16_t(rect_a_ + a),
                 Src::V(Slot(StageSlot(uint32_t(StageSlot::kInterp0) + i), c)));
  }
  b_.Branch(Op::s_branch, done);
  prog_.Bind(n3);
  {
    // Strip vertex s = gl_VertexIndex & 3.
    uint16_t s = Tmp(), t = Tmp();
    uint16_t m1 = STmp(), m2 = STmp(), m3 = STmp();
    b_.V2(Op::v_and_b32, s, Src::U(3), Src::V(vs_index_vgpr_));
    b_.Cmp(Op::v_cmp_eq_u32, m1, Src::U(1), Src::V(s));
    b_.Cmp(Op::v_cmp_eq_u32, m2, Src::U(2), Src::V(s));
    b_.Cmp(Op::v_cmp_eq_u32, m3, Src::U(3), Src::V(s));
    b_.SC(Op::s_cmp_eq_u32, Src::S(rect_it_), Src::U(4));
    b_.Branch(Op::s_cbranch_scc0, is5);
    // Run 4 = vi1: s == 1 -> v1; s == 3 -> v1 - v0 (OpFSub(v1, v0)).
    uint32_t a = 0;
    for (uint32_t i = 0; i < 16; ++i)
      if (im >> i & 1)
        for (uint32_t c = 0; c < 4; ++c, ++a) {
          uint16_t A = uint16_t(rect_a_ + a);
          uint16_t I = Slot(StageSlot(uint32_t(StageSlot::kInterp0) + i), c);
          b_.V2(Op::v_sub_f32, t, Src::V(I), Src::V(A));
          b_.Cnd(A, Src::V(A), Src::V(I), m1);
          b_.Cnd(A, Src::V(A), Src::V(t), m3);
        }
    b_.Branch(Op::s_branch, done);
    prog_.Bind(is5);
    // Run 5 = vi2: s == 2 -> v2; s == 3 -> (v1 - v0) + v2 (OpFAdd).
    a = 0;
    for (uint32_t i = 0; i < 16; ++i)
      if (im >> i & 1)
        for (uint32_t c = 0; c < 4; ++c, ++a) {
          uint16_t A = uint16_t(rect_a_ + a);
          uint16_t I = Slot(StageSlot(uint32_t(StageSlot::kInterp0) + i), c);
          b_.V2(Op::v_add_f32, t, Src::V(A), Src::V(I));
          b_.Cnd(A, Src::V(A), Src::V(I), m2);
          b_.Cnd(A, Src::V(A), Src::V(t), m3);
        }
  }
  prog_.Bind(done);
  b_.S2(Op::s_add_u32, rect_it_, Src::S(rect_it_), Src::U(1));
  b_.SC(Op::s_cmp_lt_u32, Src::S(rect_it_), Src::U(6));
  InvalidateConstQuads();
  b_.Branch(Op::s_cbranch_scc1, rect_top_);
  ntmp_ = nstmp_ = 0;
}

// After the loop: the strip vertex's position / interpolators / run-2 point
// size and kill in the slots the tail reads.
void DirectTranslator::EmitRectFinal() {
  Mod m(mod_);
  ntmp_ = nstmp_ = 0;
  b_.MaskMov(reg::kExecLo, Src::S(rect_exec_));
  b_.MaskMov(plan_.live, Src::S(rect_exec_));
  uint32_t im = m.vertex.interpolator_mask;
  {
    uint32_t a = 0;
    for (uint32_t i = 0; i < 16; ++i)
      if (im >> i & 1)
        for (uint32_t c = 0; c < 4; ++c, ++a)
          b_.Mov(Slot(StageSlot(uint32_t(StageSlot::kInterp0) + i), c),
                 Src::V(uint16_t(rect_a_ + a)));
  }
  if (rect_pts_)
    for (uint32_t c = 0; c < 4; ++c)
      b_.Mov(Slot(StageSlot::kPointSize, c), Src::V(uint16_t(rect_pts_ + c)));
  // Any NaN in the 3 guest positions (OpIsNan: unordered self-compare).
  uint16_t nan = STmp(), t1 = STmp();
  for (uint32_t k = 0; k < 12; ++k) {
    uint16_t v = uint16_t(rect_p_ + k);
    b_.Cmp(Op::v_cmp_u_f32, k ? t1 : nan, Src::V(v), Src::V(v));
    if (k) b_.MaskOr(nan, Src::S(nan), Src::S(t1));
  }
  uint16_t z0 = STmp(), z1 = STmp(), m0 = STmp(), mm1 = STmp(), m3 = STmp();
  RectMasks(rect_vi_, z0, z1);
  uint16_t s = Tmp();
  b_.V2(Op::v_and_b32, s, Src::U(3), Src::V(vs_index_vgpr_));
  b_.Cmp(Op::v_cmp_eq_u32, m0, Src::U(0), Src::V(s));
  b_.Cmp(Op::v_cmp_eq_u32, mm1, Src::U(1), Src::V(s));
  b_.Cmp(Op::v_cmp_eq_u32, m3, Src::U(3), Src::V(s));
  uint16_t v0 = Tmp(), v1 = Tmp(), v2 = Tmp(), v3 = Tmp();
  for (uint32_t c = 0; c < 4; ++c) {
    uint16_t P[3] = {uint16_t(rect_p_ + c), uint16_t(rect_p_ + 4 + c),
                     uint16_t(rect_p_ + 8 + c)};
    uint16_t vv[3] = {v0, v1, v2};
    for (uint32_t k = 0; k < 3; ++k) {
      b_.Cnd(vv[k], Src::V(P[(k + 2) % 3]), Src::V(P[(k + 1) % 3]), z1);
      b_.Cnd(vv[k], Src::V(vv[k]), Src::V(P[k]), z0);
    }
    b_.V2(Op::v_sub_f32, v3, Src::V(v1), Src::V(v0));
    b_.V2(Op::v_add_f32, v3, Src::V(v3), Src::V(v2));
    uint16_t d = Slot(StageSlot::kPosition, c);
    // s == 3 ? v3 : s == 0 ? v0 : s == 1 ? v1 : v2; NaN -> 0 / 0.
    b_.Cnd(d, Src::V(v2), Src::V(v1), mm1);
    b_.Cnd(d, Src::V(d), Src::V(v0), m0);
    b_.Cnd(d, Src::V(d), Src::V(v3), m3);
    b_.Cnd(d, Src::V(d), Src::U(0xFFC00000u), nan);
  }
  ntmp_ = nstmp_ = 0;
}

// ------------------------------------------------------------- VS lines
// [dt-k] Wide lines without the geometry shader (the dt-k Edge-side
// kLineListAsTriangleStrip, spirv_shader_translator.cc + xps360_dtk_lines.inc).
// Host vertex = 4 * segment + corner (the builtin two-triangle-strip index
// buffer with restarts, Edge's GS output order): corner 0 / 1 = both sides of
// the segment's first end, 2 / 3 = of its second end. The guest body runs
// twice in one uniform loop: run 0 for the end this host vertex does NOT
// belong to (Edge's tail transform applied there, its host position and kill
// kept), run 1 for its own end (the outputs stay where the tail reads them;
// the position output carries over from run 0 as Edge's output variable).
// The tail then does Edge's line geometry shader (spirv_builtin_geometry_
// shader.cc kLineList) with ACO's instructions for it (probe acoprobe_lines:
// rcp(w), x * rcp(w), * rcp(half pixel), sub, mul, add, sqrt, cmp 0 < len,
// rcp(len), the corner offsets) - the GS's float mode is round to nearest
// (s_round_mode 0 around its products / sums, ACO's mode switch of a merged
// VS + GS), rcp / sqrt in the VS mode as Edge's line VS computes them.

// The 2 guest indices of this host vertex's segment (segment = gl_VertexIndex
// >> 2): list 2s / 2s + 1, strip s / s + 1, loop s / (s + 1 == count ? 0 :
// s + 1) by the dt-k flag bits; run 0 = the other end, run 1 = this corner's
// end (corner >> 1); each Edge's load (index buffer in shared memory, 16 /
// 32-bit, endian) when enabled and in bounds, 0 out of bounds, + base index.
void DirectTranslator::EmitLineIndexLoads(uint16_t sys) {
  uint16_t vi = vs_index_vgpr_;
  uint16_t sg = Tmp(), i0 = Tmp(), i1 = Tmp(), idx = Tmp(), t = Tmp(),
           addr = Tmp(), dw = Tmp(), ix[2] = {Tmp(), Tmp()};
  b_.V2(Op::v_lshrrev_b32, sg, Src::U(2), Src::V(vi));
  uint16_t cm = STmp(), wrap = STmp(), e1 = STmp();
  int32_t not_list = prog_.NewLabel(), have = prog_.NewLabel(),
          no_loop = prog_.NewLabel();
  b_.S2(Op::s_and_b32, cm, Src::S(sys),
        Src::U((1u << kLineFlagStripShift) | (1u << kLineFlagLoopShift)));
  b_.SC(Op::s_cmp_eq_u32, Src::S(cm), Src::U(0));
  b_.Branch(Op::s_cbranch_scc0, not_list);
  b_.V2(Op::v_lshlrev_b32, i0, Src::U(1), Src::V(sg));
  b_.V2(Op::v_add_nc_u32, i1, Src::U(1), Src::V(i0));
  b_.Branch(Op::s_branch, have);
  prog_.Bind(not_list);
  b_.Mov(i0, Src::V(sg));
  b_.V2(Op::v_add_nc_u32, i1, Src::U(1), Src::V(sg));
  b_.SC(Op::s_bitcmp1_b32, Src::S(sys), Src::U(kLineFlagLoopShift));
  b_.Branch(Op::s_cbranch_scc0, no_loop);
  b_.Cmp(Op::v_cmp_eq_u32, wrap, Src::S(uint16_t(sys + 2)), Src::V(i1));
  b_.Cnd(i1, Src::V(i1), Src::U(0), wrap);
  prog_.Bind(no_loop);
  prog_.Bind(have);
  b_.V2(Op::v_and_b32, t, Src::U(2), Src::V(vi));
  b_.Cmp(Op::v_cmp_ne_u32, e1, Src::U(0), Src::V(t));
  b_.Cnd(ix[0], Src::V(i1), Src::V(i0), e1);  // run 0: the other end
  b_.Cnd(ix[1], Src::V(i0), Src::V(i1), e1);  // run 1: this end
  uint16_t inb = STmp(), ld = STmp(), sh = STmp();
  b_.S2(Op::s_bfe_u32, sh, Src::S(sys),
        Src::U(ST::kSysFlag_ComputeOrPrimitiveVertexIndexLoad32Bit_Shift |
               (1u << 16)));
  b_.S2(Op::s_add_u32, sh, Src::S(sh), Src::U(1));  // 32-bit: 2, else 1
  for (uint32_t i = 0; i < 2; ++i) {
    b_.Mov(idx, Src::V(ix[i]));
    b_.Cmp(Op::v_cmp_gt_u32, inb, Src::S(uint16_t(sys + 2)), Src::V(idx));
    int32_t skip = prog_.NewLabel();
    b_.SC(Op::s_bitcmp1_b32, Src::S(sys),
          Src::U(ST::kSysFlag_ComputeOrPrimitiveVertexIndexLoad_Shift));
    b_.Branch(Op::s_cbranch_scc0, skip);
    b_.AndSaveExec(ld, Src::S(inb));
    {
      int32_t is16 = prog_.NewLabel(), have16 = prog_.NewLabel();
      b_.V3(Op::v_lshl_add_u32, addr, Src::V(idx), Src::S(sh),
            Src::S(uint16_t(sys + 1)));
      b_.V2(Op::v_and_b32, t, Src::U(0xFFFFFFFCu), Src::V(addr));
      b_.Mubuf(Op::buffer_load_dword, dw, t, plan_.desc_shared, 0, kBufOffen);
      b_.SC(Op::s_cmp_eq_u32, Src::S(sh), Src::U(2));
      b_.Branch(Op::s_cbranch_scc0, is16);
      b_.Mov(idx, Src::V(dw));
      b_.Branch(Op::s_branch, have16);
      prog_.Bind(is16);
      b_.V2(Op::v_and_b32, t, Src::U(2), Src::V(addr));
      b_.V2(Op::v_lshlrev_b32, t, Src::U(3), Src::V(t));
      b_.V3(Op::v_bfe_u32, idx, Src::V(dw), Src::V(t), Src::U(16));
      prog_.Bind(have16);
      EmitEndianSwap(idx, uint16_t(sys + 3), t);
    }
    b_.MaskMov(reg::kExecLo, Src::S(ld));
    prog_.Bind(skip);
    b_.Cnd(idx, Src::U(0), Src::V(idx), inb);
    b_.V2(Op::v_add_nc_u32, uint16_t(line_g_ + i), Src::S(uint16_t(sys + 4)),
          Src::V(idx));
  }
}

// Loop top: exec = the vertex lanes, Edge's per-run reset, r0.x.
void DirectTranslator::EmitLineIterStart() {
  const RegPlan& p = plan_;
  Mod m(mod_);
  ntmp_ = nstmp_ = 0;
  b_.MaskMov(reg::kExecLo, Src::S(line_exec_));
  // ResetUcodeInvocationStateInMain (as EmitRectIterStart).
  b_.MaskMov(p.pred, Src::U(0));
  b_.MaskMov(p.live, Src::S(reg::kExecLo));
  for (uint32_t k = 0; k < (has_loops_ ? 4u : 1u); ++k)
    b_.S1(Op::s_mov_b32, uint16_t(p.al + k), Src::U(0));
  if (has_loops_)
    for (uint32_t k = 0; k < 4; ++k)
      b_.S1(Op::s_mov_b32, uint16_t(p.loop_cnt + k), Src::U(0));
  for (uint32_t k = 0; k < nmasks_; ++k)
    b_.MaskMov(MaskSgpr(int16_t(k)), Src::U(0));
  if (nunsafe_) b_.S1(Op::s_mov_b32, p.cf_defer_sp, Src::U(0));
  b_.Mov(p.a0, Src::U(0));
  b_.Mov(p.ps, Src::U(0));
  if (p.fetch_vgpr)
    for (uint32_t k = 0; k < uint32_t(dtf::FetchRegs::kPersistVgprs); ++k)
      b_.Mov(uint16_t(p.fetch_vgpr + k), Src::U(0));
  // ResetVertexShaderInvocationStateInMain: point size / edge flag / kill,
  // registers, interpolators (not the position).
  if (current_shader().writes_point_size_edge_flag_kill_vertex() & 0b101) {
    b_.Mov(Slot(StageSlot::kPointSize, 0), Src::F(-1.0f));
    for (uint32_t c = 1; c < 4; ++c) b_.Mov(Slot(StageSlot::kPointSize, c), Src::U(0));
  }
  for (uint32_t r = 0; r < p.r_count; ++r)
    for (uint32_t c = 0; c < 4; ++c) b_.Mov(R(r, c), Src::U(0));
  uint32_t im = m.vertex.interpolator_mask;
  for (uint32_t i = 0; i < 16; ++i)
    if (im >> i & 1)
      for (uint32_t c = 0; c < 4; ++c)
        b_.Mov(Slot(StageSlot(uint32_t(StageSlot::kInterp0) + i), c), Src::U(0));
  if (!p.r_count) return;
  int32_t n0 = prog_.NewLabel(), done = prog_.NewLabel();
  b_.SC(Op::s_cmp_eq_u32, Src::S(line_it_), Src::U(0));
  b_.Branch(Op::s_cbranch_scc0, n0);
  b_.V1(Op::v_cvt_f32_i32, R(0, 0), Src::V(line_g_));
  b_.Branch(Op::s_branch, done);
  prog_.Bind(n0);
  b_.V1(Op::v_cvt_f32_i32, R(0, 0), Src::V(uint16_t(line_g_ + 1)));
  prog_.Bind(done);
  ntmp_ = nstmp_ = 0;
}

// End of a run (exec = the vertex lanes): after run 0 the other end's host
// position (Edge's CompleteVertexOrTessEvalShaderInMain transform, the same
// instructions as EmitVsTail; no user clip planes on this path) and kill.
void DirectTranslator::EmitLineIterEnd() {
  const RegPlan& p = plan_;
  Mod m(mod_);
  ntmp_ = nstmp_ = 0;
  b_.MaskMov(reg::kExecLo, Src::S(line_exec_));
  int32_t not0 = prog_.NewLabel();
  b_.SC(Op::s_cmp_eq_u32, Src::S(line_it_), Src::U(0));
  b_.Branch(Op::s_cbranch_scc0, not0);
  {
    uint16_t sys = uint16_t(p.const_tmp);
    uint16_t sv = sys_quad_;
    sys_quad_ = p.est_desc;  // free here (not inside the body)
    SysLoad(0, 1, sys);
    SysLoad(offsetof(SC, ndc_scale), 8, uint16_t(sys + 4));
    sys_quad_ = sv;
    uint16_t px = Slot(StageSlot::kPosition, 0), py = Slot(StageSlot::kPosition, 1),
             pz = Slot(StageSlot::kPosition, 2), pw = Slot(StageSlot::kPosition, 3);
    uint16_t x = uint16_t(line_q_), y = uint16_t(line_q_ + 1),
             z = uint16_t(line_q_ + 2), w = uint16_t(line_q_ + 3), t = Tmp();
    b_.Mov(w, Src::V(pw));
    int32_t l1 = prog_.NewLabel(), l2 = prog_.NewLabel(), l3 = prog_.NewLabel();
    b_.SC(Op::s_bitcmp1_b32, Src::S(sys), Src::U(ST::kSysFlag_WNotReciprocal_Shift));
    b_.Branch(Op::s_cbranch_scc1, l1);
    b_.V1(Op::v_rcp_f32, w, Src::V(pw));  // OpFDiv(1, w) -> frcp
    prog_.Bind(l1);
    b_.Mov(x, Src::V(px));
    b_.Mov(y, Src::V(py));
    b_.Mov(z, Src::V(pz));
    b_.SC(Op::s_bitcmp1_b32, Src::S(sys), Src::U(ST::kSysFlag_XYDividedByW_Shift));
    b_.Branch(Op::s_cbranch_scc0, l2);
    b_.V2(Op::v_mul_f32, x, Src::V(px), Src::V(w));
    b_.V2(Op::v_mul_f32, y, Src::V(py), Src::V(w));
    prog_.Bind(l2);
    b_.SC(Op::s_bitcmp1_b32, Src::S(sys), Src::U(ST::kSysFlag_ZDividedByW_Shift));
    b_.Branch(Op::s_cbranch_scc0, l3);
    b_.V2(Op::v_mul_f32, z, Src::V(pz), Src::V(w));
    prog_.Bind(l3);
    uint16_t sc = uint16_t(sys + 4), of = uint16_t(sys + 8);
    uint16_t xyz[3] = {x, y, z};
    for (uint32_t c = 0; c < 3; ++c) {
      b_.V2(Op::v_mul_f32, t, Src::S(uint16_t(of + c)), Src::V(w));
      b_.V2(Op::v_mul_f32, xyz[c], Src::S(uint16_t(sc + c)), Src::V(xyz[c]));
      b_.V2(Op::v_add_f32, xyz[c], Src::V(xyz[c]), Src::V(t));
    }
    b_.Mov(line_k_, Src::U(0));
    if (current_shader().writes_point_size_edge_flag_kill_vertex() & 0b100) {
      uint16_t k = STmp();
      b_.V2(Op::v_and_b32, t, Src::U(0x7FFFFFFFu),
            Src::V(Slot(StageSlot::kPointSize, 2)));
      b_.Cmp(Op::v_cmp_ne_u32, k, Src::U(0), Src::V(t));
      if (m.vertex.vertex_kill_and) b_.Cnd(line_k_, Src::U(0), Src::U(1), k);
      else b_.Cnd(w, Src::V(w), Src::U(0x7FC00000u), k);
    }
  }
  prog_.Bind(not0);
  b_.S2(Op::s_add_u32, line_it_, Src::S(line_it_), Src::U(1));
  b_.SC(Op::s_cmp_lt_u32, Src::S(line_it_), Src::U(2));
  InvalidateConstQuads();
  b_.Branch(Op::s_cbranch_scc1, line_top_);
  ntmp_ = nstmp_ = 0;
}

// In the tail, on this end's host position (x, y, z, w) after Edge's
// transform and kill: Edge's line GS for the segment (P0, P1) = (this, other)
// or (other, this), the corner's side, written back into x, y (z, w stay);
// a dropped segment (NaN position, both ends killed with the kill "and",
// zero / NaN length) gets a NaN position on all 4 corners.
void DirectTranslator::EmitLineExpand(uint16_t x, uint16_t y, uint16_t z,
                                      uint16_t w, uint16_t own_killed) {
  const RegPlan& p = plan_;
  uint16_t h = uint16_t(p.est_desc);  // half guest pixel in the NDC (x, y)
  SysLoad(offsetof(SC, point_screen_diameter_to_ndc_radius), 2, h);
  uint16_t vi = vs_index_vgpr_;
  // test_line_break (host check of the check): 1 = corner sides swapped,
  // 2 = no round-to-nearest mode, 3 = >= 0 length test.
  const int brk = opt_.test_line_break;
  uint16_t t = Tmp();
  uint16_t e1 = STmp(), side = STmp(), dis = STmp(), t1 = STmp(), pos = STmp();
  b_.V2(Op::v_and_b32, t, Src::U(2), Src::V(vi));
  b_.Cmp(Op::v_cmp_ne_u32, e1, Src::U(0), Src::V(t));
  b_.V2(Op::v_and_b32, t, Src::U(1), Src::V(vi));
  b_.Cmp(brk == 1 ? Op::v_cmp_eq_u32 : Op::v_cmp_ne_u32, side, Src::U(0),
         Src::V(t));
  uint16_t own[4] = {x, y, z, w};
  uint16_t P0[4], P1[4];
  for (uint32_t c = 0; c < 4; ++c) {
    P0[c] = Tmp();
    P1[c] = Tmp();
    b_.Cnd(P0[c], Src::V(own[c]), Src::V(uint16_t(line_q_ + c)), e1);
    b_.Cnd(P1[c], Src::V(uint16_t(line_q_ + c)), Src::V(own[c]), e1);
  }
  // Discard: any NaN in either position (OpIsNan), both ends killed.
  for (uint32_t k = 0; k < 8; ++k) {
    uint16_t v = k < 4 ? P0[k] : P1[k - 4];
    b_.Cmp(Op::v_cmp_u_f32, k ? t1 : dis, Src::V(v), Src::V(v));
    if (k) b_.MaskOr(dis, Src::S(dis), Src::S(t1));
  }
  if (own_killed) {
    b_.Cmp(Op::v_cmp_ne_u32, t1, Src::U(0), Src::V(line_k_));
    b_.MaskAnd(t1, Src::S(t1), Src::S(own_killed));
    b_.MaskOr(dis, Src::S(dis), Src::S(t1));
  }
  // Registers reused as the values die (13 work VGPRs in all).
  uint16_t rw0 = Tmp(), rw1 = Tmp(), rhx = Tmp(), rhy = Tmp();
  b_.V1(Op::v_rcp_f32, rw0, Src::V(P0[3]));
  b_.V1(Op::v_rcp_f32, rw1, Src::V(P1[3]));
  b_.V1(Op::v_rcp_f32, rhx, Src::S(h));
  b_.V1(Op::v_rcp_f32, rhy, Src::S(uint16_t(h + 1)));
  const uint32_t kRte = 0, kVs = 3;  // round32 RNE / RTZ, round16_64 RNE
  if (brk != 2) b_.SP(Op::s_round_mode, kRte);
  const uint16_t px0 = P0[0], py0 = P0[1], px1 = P1[0], py1 = P1[1];
  b_.V2(Op::v_mul_f32, px0, Src::V(P0[0]), Src::V(rw0));
  b_.V2(Op::v_mul_f32, py0, Src::V(P0[1]), Src::V(rw0));
  b_.V2(Op::v_mul_f32, px1, Src::V(P1[0]), Src::V(rw1));
  b_.V2(Op::v_mul_f32, py1, Src::V(P1[1]), Src::V(rw1));
  b_.V2(Op::v_mul_f32, px0, Src::V(px0), Src::V(rhx));
  b_.V2(Op::v_mul_f32, py0, Src::V(py0), Src::V(rhy));
  b_.V2(Op::v_mul_f32, px1, Src::V(px1), Src::V(rhx));
  b_.V2(Op::v_mul_f32, py1, Src::V(py1), Src::V(rhy));
  const uint16_t dx = P0[2], dy = P0[3], l2 = P1[2], u = P1[3];
  b_.V2(Op::v_sub_f32, dx, Src::V(px1), Src::V(px0));
  b_.V2(Op::v_sub_f32, dy, Src::V(py1), Src::V(py0));
  b_.V2(Op::v_mul_f32, l2, Src::V(dx), Src::V(dx));
  b_.V2(Op::v_mul_f32, u, Src::V(dy), Src::V(dy));
  b_.V2(Op::v_add_f32, l2, Src::V(l2), Src::V(u));
  if (brk != 2) b_.SP(Op::s_round_mode, kVs);
  const uint16_t len = rw0, inv = rw1;
  b_.V1(Op::v_sqrt_f32, len, Src::V(l2));
  b_.V1(Op::v_rcp_f32, inv, Src::V(len));
  b_.Cmp(brk == 3 ? Op::v_cmp_le_f32 : Op::v_cmp_lt_f32, pos, Src::U(0),
         Src::V(len));
  if (brk != 2) b_.SP(Op::s_round_mode, kRte);
  const uint16_t ox = rhx, oy = rhy, tt = P0[0], uu = P0[1], xa = P1[0],
                 xs = P1[1], ya = P1[2], ys = P1[3];
  b_.V2(Op::v_mul_f32, ox, Src::V(dy), Src::V(inv));
  b_.V2(Op::v_mul_f32, ox, Src::S(h), Src::V(ox));
  b_.V2(Op::v_mul_f32, oy, Src::V(dx), Src::V(inv));
  b_.V2(Op::v_mul_f32, oy, Src::S(uint16_t(h + 1)), Src::V(oy));
  b_.V2(Op::v_mul_f32, tt, Src::V(ox), Src::V(w));
  b_.V2(Op::v_mul_f32, uu, Src::V(oy), Src::V(w));
  b_.V2(Op::v_add_f32, xa, Src::V(x), Src::V(tt));
  b_.V2(Op::v_sub_f32, xs, Src::V(x), Src::V(tt));
  b_.V2(Op::v_add_f32, ya, Src::V(y), Src::V(uu));
  b_.V2(Op::v_sub_f32, ys, Src::V(y), Src::V(uu));
  if (brk != 2) b_.SP(Op::s_round_mode, kVs);
  // Corner side 0 = Edge's OpFSub of ((-dy / len) * hx) * w: x + tt, y - uu;
  // side 1 = its OpFAdd: x - tt, y + uu.
  b_.Cnd(x, Src::V(xa), Src::V(xs), side);
  b_.Cnd(y, Src::V(ys), Src::V(ya), side);
  b_.MaskOrn2(dis, Src::S(dis), Src::S(pos));  // or not (0 < len)
  const uint16_t outs[4] = {x, y, z, w};
  for (uint16_t c : outs) b_.Cnd(c, Src::V(c), Src::U(0x7FC00000u), dis);
}
}  // namespace dt
