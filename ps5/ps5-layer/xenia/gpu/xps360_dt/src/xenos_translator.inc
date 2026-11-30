// XPS360 Direct translator - Xenos to gfx10.3 (see xenos_translator.h).
// Each ALU lowering names the SPIR-V construct of Edge's
// spirv_shader_translator_alu.cc it reproduces and the instruction ACO picks
// for it (ALU-TABLE.md has the full table and the probe evidence).
#include "xenia/gpu/xps360_dt/dt/xenos_translator.h"

#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <cmath>
#include <cstring>
#ifdef DT_PROF
#include <ctime>
#endif

#include "xenia/gpu/spirv_shader_translator.h"
#include "xenia/gpu/xenos.h"

namespace dt {

using namespace xe::gpu;
using VO = ucode::AluVectorOpcode;
using SO = ucode::AluScalarOpcode;

namespace {
constexpr uint32_t kFltMax = 0x7F7FFFFFu, kFltMaxNeg = 0xFF7FFFFFu,
                   kInf = 0x7F800000u, kNegInf = 0xFF800000u;
// Raw buffer descriptor dword 3 for gfx10 (dst_sel xyzw, 32_FLOAT, RAW OOB,
// resource level 1) - what ACO builds for p_constaddr constant data.
constexpr uint32_t kRawBufDword3 = 0x31016FACu;
}  // namespace

DirectTranslator::DirectTranslator(const TemplateAbi& abi,
                                   const TranslatorOptions& opt)
    : abi_(abi), opt_(opt) {
  opt_.passes.wave64 = abi.wave64;
  prog_.insts.reserve(4096);
}

uint32_t DirectTranslator::GetModificationRegisterCount() const {
  // The same modification value as Edge's SPIR-V path (the direct stage is
  // per (shader, modification) like today).
  SpirvShaderTranslator::Modification m(current_translation().modification());
  return is_vertex_shader() ? m.vertex.dynamic_addressable_register_count
                            : m.pixel.dynamic_addressable_register_count;
}

void DirectTranslator::Fail(const char* why) {
  if (!out_.error) out_.error = why;
}

uint16_t DirectTranslator::Tmp() {
  if (ntmp_ >= uint32_t(RegPlan::kTmpVgprs)) {
    Fail("out of work VGPRs");
    return plan_.tmp;
  }
  return uint16_t(plan_.tmp + ntmp_++);
}
uint16_t DirectTranslator::STmp() {
  uint32_t w = abi_.wave64 ? 2 : 1;
  if ((nstmp_ + 1) * w > 16) {
    Fail("out of scalar temps");
    return plan_.stmp;
  }
  return uint16_t(plan_.stmp + w * nstmp_++);
}

uint16_t DirectTranslator::Slot(StageSlot s, uint32_t c) {
  int16_t& v = out_.slot_vgpr[size_t(s)];
  if (v < 0) {
    v = int16_t(plan_.vgpr_end);
    plan_.vgpr_end = uint16_t(plan_.vgpr_end + 4);
    if (plan_.vgpr_end > 256) Fail("out of VGPRs (staging)");
  }
  return uint16_t(v + c);
}

// ------------------------------------------------------------- prologue
#ifdef DT_PROF
uint64_t DirectTranslator::ProfNow() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}
#define DT_PROF_MARK(field)              \
  do {                                   \
    uint64_t n_ = ProfNow();             \
    prof_.field = n_ - prof_.t;          \
    prof_.t = n_;                        \
  } while (0)
#else
#define DT_PROF_MARK(field) \
  do {                      \
  } while (0)
#endif

void DirectTranslator::StartTranslation() {
#ifdef DT_PROF
  prof_ = Prof();
  prof_.t = ProfNow();
#endif
  prog_.Clear();
  arena_.Reset();
  out_ = StageCode();
  for (auto& s : out_.slot_vgpr) s = -1;
  const Shader& sh = current_shader();
  bool w64 = abi_.wave64;
  b_.Init(&prog_, w64, 0, 0);
  exec_depth_ = 0;
  pred_open_ = exec_pred_open_ = exec_cond_open_ = false;
  exec_pred_written_ = false;
  kill_seen_ = false;
  const_data_.clear();
  getpc_fixups_.clear();
  for (auto& o : est_table_offset_) o = -1;
  for (auto& c : const_slot_) c = -1;
  InvalidateConstQuads();
  quad_used_ = 0;
  // [v2] The quads' LRU ages start fresh: before, they carried over from the
  // previous translation on this translator, so the same stage could get a
  // different (equally correct) quad choice depending on what the thread
  // translated before - code not reproducible across threads / runs.
  quad_age_[0] = quad_age_[1] = quad_age_[2] = 0;
  age_ = 0;
  cf_labels_.assign(sh.cf_pair_index_bound() * 2 + 2, -1);
  end_label_ = prog_.NewLabel();
  mod_ = current_translation().modification();
  {
    SpirvShaderTranslator::Modification m(mod_);
    ps_early_ = !opt_.edram_fsi && is_pixel_shader() &&
                m.pixel.depth_stencil_mode ==
                    SpirvShaderTranslator::Modification::DepthStencilMode::kEarlyHint &&
                !m.pixel.zpd_total() && sh.implicit_early_z_write_allowed();
  }
  standins_ = opt_.test_mode || opt_.fetch_standins;
  vs_skip_label_ = prog_.NewLabel();
  // [dt-h] rect head (TranslatorOptions::direct_rects).
  rect_ = full_mode() && is_vertex_shader() && opt_.direct_rects &&
          SpirvShaderTranslator::Modification(mod_).vertex.host_vertex_shader_type ==
              Shader::HostVertexShaderType::kRectangleListAsTriangleStrip;
  rect_g_ = rect_vi_ = rect_p_ = rect_pts_ = rect_a_ = 0;
  rect_it_ = rect_exec_ = 0;
  rect_top_ = -1;
  // [dt-k] wide-line head (TranslatorOptions::direct_lines).
  line_ = full_mode() && is_vertex_shader() && opt_.direct_lines &&
          SpirvShaderTranslator::Modification(mod_).vertex.host_vertex_shader_type ==
              Shader::HostVertexShaderType::kLineListAsTriangleStrip;
  line_g_ = line_q_ = line_k_ = 0;
  line_it_ = line_exec_ = 0;
  line_top_ = -1;
  // [dt-j] domain shader (TranslatorOptions::direct_tess).
  tes_ = full_mode() && is_vertex_shader() && opt_.direct_tess &&
         Shader::IsHostVertexShaderTypeDomain(
             SpirvShaderTranslator::Modification(mod_).vertex.host_vertex_shader_type);
  StagesSupported();
  AnalyzeControlFlow();

  // ---- register plan
  RegPlan& p = plan_;
  p = RegPlan();
  uint32_t regs = register_count();
  if (regs > 64) regs = 64;
  p.r_count = uint16_t(regs);
  p.r_base = abi_.first_free_vgpr;
  p.ps = uint16_t(p.r_base + regs * 4);
  p.a0 = uint16_t(p.ps + 1);
  p.tmp = uint16_t(p.a0 + 1);
  // [dtf hook H4] fetch emitter VGPRs (only when the shader fetches).
  bool fetches = opt_.direct_fetch &&
                 (!sh.vertex_bindings().empty() || !sh.texture_bindings().empty() ||
                  sh.uses_texture_fetch_instruction_results());
  if (fetches) {
    p.fetch_vgpr = p.tmp;
    p.tmp = uint16_t(p.tmp + dtf::FetchRegs::kPersistVgprs);
  }
  p.legal = uint16_t(p.tmp + RegPlan::kTmpVgprs);
  p.staging = uint16_t(p.legal + 2);
  p.vgpr_end = p.staging;
  if (nunsafe_) {
    p.cf_state_vgpr = p.vgpr_end;
    p.cf_defer_vgpr = uint16_t(p.vgpr_end + 1);
    p.vgpr_end = uint16_t(p.vgpr_end + 2);
  }
  if (standins_) {
    lane16_ = p.vgpr_end;
    p.vgpr_end = uint16_t(p.vgpr_end + 1);
  }
  if (full_mode() && is_vertex_shader()) {
    vs_index_vgpr_ = p.vgpr_end;
    p.vgpr_end = uint16_t(p.vgpr_end + 1);
  }
  if (rect_) {
    // [dt-h] 3 guest indices, vi0, P0..P2, run-2 point size / kill, the
    // interpolator fold bank.
    rect_g_ = p.vgpr_end;
    rect_vi_ = uint16_t(p.vgpr_end + 3);
    rect_p_ = uint16_t(p.vgpr_end + 4);
    p.vgpr_end = uint16_t(p.vgpr_end + 16);
    if (sh.writes_point_size_edge_flag_kill_vertex() & 0b101) {
      rect_pts_ = p.vgpr_end;
      p.vgpr_end = uint16_t(p.vgpr_end + 4);
    }
    rect_a_ = p.vgpr_end;
    p.vgpr_end = uint16_t(
        p.vgpr_end +
        4 * __builtin_popcount(
                SpirvShaderTranslator::Modification(mod_).vertex.interpolator_mask &
                0xFFFFu));
  }
  if (line_) {
    // [dt-k] 2 run indices, the other end's host position, its kill.
    line_g_ = p.vgpr_end;
    line_q_ = uint16_t(p.vgpr_end + 2);
    line_k_ = uint16_t(p.vgpr_end + 6);
    p.vgpr_end = uint16_t(p.vgpr_end + 7);
  }
  b_.Init(&prog_, w64, p.legal, uint16_t(p.legal + 1));

  uint32_t mw = w64 ? 2 : 1;
  // [dt-c] The persistent system-constant V# (4 SGPRs) is dropped when the
  // stage would not fit with it (giant memexport VS etc.): SysLoad then
  // builds it at each use. Host check: --sysonuse forces it.
  sys_on_use_ = full_mode() && opt_.test_sys_on_use;
  sys_quad_ = 0;
  const RegPlan plan_vgprs = p;
 relayout:
  p = plan_vgprs;
  uint32_t s = abi_.first_free_sgpr;
  // [dt-c] Lane masks are 64-bit SGPR pairs: even-aligned (gfx10 forces the
  // low bit of a 64-bit SGPR operand to 0). Real templates end their user
  // SGPRs at an odd index for ~8 % of the stages (dbh: VS 8 + 7 user SGPRs =
  // first free s15): without this, pred / live / exec_save sat at odd
  // indices and the hardware used s14.. instead (clobbering the template's
  // last user SGPR, pred and live overlapping). Host ABIs used even starts.
  s = (s + mw - 1) & ~(mw - 1);
  p.pred = uint8_t(s); s += mw;
  p.live = uint8_t(s); s += mw;
  p.exec_save = uint8_t(s); s += mw * RegPlan::kExecDepth;
  s = (s + 3) & ~3u;
  p.desc_float = uint8_t(s); s += 4;
  p.desc_bool = uint8_t(s); s += 4;
  if (standins_) { p.desc_test = uint8_t(s); s += 4; }  // host check only
  // [dt-b] The system-constant / shared-memory V#s come before const_tmp:
  // the fetch emitter uses const_tmp .. stmp + 16 (32 SGPRs, contiguous,
  // INTEGRATION H4) as per-fetch scratch, and the tails read desc_sys after
  // the fetches.
  if (full_mode()) {
    if (!sys_on_use_) { p.desc_sys = uint8_t(s); s += 4; }
    if ((is_vertex_shader() && SpirvShaderTranslator::Modification(mod_).vertex.host_vertex_shader_type ==
                                  Shader::HostVertexShaderType::kPointListAsTriangleStrip) ||
        rect_ || line_) {  // [dt-h] rect / [dt-k] line index loads too
      p.desc_shared = uint8_t(s);  // point-list index loads only
      s += 4;
    }
  }
  p.const_tmp = uint8_t(s); s += 12;
  p.est_desc = uint8_t(s); s += 4;
  p.stmp = uint8_t(s); s += 16;
  p.bools = uint8_t(s); s += 8;
  p.al = uint8_t(s); s += has_loops_ ? 4 : 1;
  if (has_loops_) { p.loop_cnt = uint8_t(s); s += 4; }
  if (nunsafe_) p.cf_defer_sp = uint8_t(s++);
  s = (s + mw - 1) & ~(mw - 1);  // lane masks are even-aligned pairs
  if (full_mode() && is_pixel_shader() && (sh.writes_color_targets() & 1)) {
    p.rt0_written = uint8_t(s);
    s += mw;
  }
  p.cf_masks = uint8_t(s);
  p.cf_mask_count = uint8_t(nmasks_);
  s += nmasks_ * mw;
  if (rect_) {  // [dt-h] vertex lanes (pair), iteration counter
    rect_exec_ = uint16_t(s);
    s += mw;
    rect_it_ = uint16_t(s);
    s += 1;
  }
  if (line_) {  // [dt-k] vertex lanes (pair), run counter
    s = (s + mw - 1) & ~(mw - 1);
    line_exec_ = uint16_t(s);
    s += mw;
    line_it_ = uint16_t(s);
    s += 1;
  }
  s = (s + 3) & ~3u;
  if (fetches) {  // [dtf hook H4]
    p.fetch_sgpr = uint8_t(s);
    s += dtf::FetchRegs::kPersistSgprs;
  }
  // [dtm hook M3] memexport: the written-bits VGPR; PS: the kill-export
  // lane mask SGPR (pair).
  bool mx = opt_.direct_memexport && sh.memexport_eM_written();
  // [dt-c] W6 heads now exist: the export-allowed mask of point-list host
  // vertices (Edge: gl_VertexIndex & 3 == 0) gets its own lane-mask pair.
  bool mx_points =
      mx && full_mode() && is_vertex_shader() &&
      SpirvShaderTranslator::Modification(mod_).vertex.host_vertex_shader_type ==
          Shader::HostVertexShaderType::kPointListAsTriangleStrip;
  if (mx) {
    p.mx_vgpr = p.vgpr_end;
    p.vgpr_end = uint16_t(p.vgpr_end + 1);
    if (mx_points) {
      s = (s + mw - 1) & ~(mw - 1);
      p.mx_sgpr = uint8_t(s);
      s += mw;
      s = (s + 3) & ~3u;  // the constant cache quads stay 4-aligned
    } else if (!is_vertex_shader()) {
      s = (s + mw - 1) & ~(mw - 1);
      p.mx_sgpr = uint8_t(s);
      s += dtm::MxRegs::PersistSgprs(sh.memexport_eM_written(), false, w64);
      s = (s + 3) & ~3u;  // the constant cache quads stay 4-aligned
    }
  }
  if (s > 106 && full_mode() && !sys_on_use_) {
    sys_on_use_ = true;
    goto relayout;
  }
  p.const_cache = uint8_t(s);
  uint32_t avail = s < 104 ? (104 - s) / 4 : 0;
  const Shader::ConstantRegisterMap& crm = sh.constant_register_map();
  uint32_t ncache = 0;
  for (auto& c : const_slot_) c = -1;
  if (!crm.float_dynamic_addressing) {
    for (uint32_t i = 0; i < 256 && ncache < avail &&
                         ncache < opt_.max_cached_constants;
         ++i)
      if (crm.float_bitmap[i / 64] & (uint64_t(1) << (i % 64)))
        const_slot_[i] = int16_t(ncache++);
  }
  p.const_cache_count = uint8_t(ncache);
  s += ncache * 4;
  p.sgpr_end = uint8_t(s);
  if (s > 106) Fail("out of SGPRs");

  // ---- descriptors
  auto load_desc = [&](const DescSource& d, uint8_t dst) {
    switch (d.kind) {
      case DescSource::Kind::kUserSgpr:
        b_.S1(Op::s_mov_b64, dst, Src::S(d.sgpr));
        b_.S1(Op::s_mov_b64, uint16_t(dst + 2), Src::S(uint16_t(d.sgpr + 2)));
        break;
      case DescSource::Kind::kSetPointer:
        // 32-bit set pointer -> 64-bit address in the destination pair.
        // [dt-b] Low bits cleared: RADV's dynamic-descriptor pointer carries
        // a flag in bit 0 (ACO: s_bitset0_b32); set pointers are aligned.
        b_.S2(Op::s_and_b32, dst, Src::S(d.sgpr), Src::U(0xFFFFFFFCu));
        b_.S1(Op::s_mov_b32, uint16_t(dst + 1), Src::U(abi_.address32_hi));
        b_.Smem(Op::s_load_dwordx4, dst, dst, d.offset);
        break;
      default:
        break;
    }
  };
  load_desc(abi_.float_constants, p.desc_float);
  bool any_bool = crm.loop_bitmap != 0;
  for (uint32_t i = 0; i < 8; ++i) any_bool |= crm.bool_bitmap[i] != 0;
  load_desc(abi_.bool_loop_constants, p.desc_bool);
  if (standins_) load_desc(abi_.test_fetch_buffer, p.desc_test);  // host check
  sys_quad_ = p.est_desc;  // [dt-c] heads / body (tails: bools)
  if (full_mode()) {
    if (!sys_on_use_) load_desc(abi_.system_constants, p.desc_sys);
    if (p.desc_shared) load_desc(abi_.shared_memory, p.desc_shared);
  }
  // Bool constants (8 dwords) - always loaded: cheap, and exec conditions
  // may use any.
  b_.Smem(Op::s_buffer_load_dwordx8, p.bools, p.desc_bool, 0);
  (void)any_bool;
  // Cached float constants.
  for (uint32_t i = 0; i < 256; ++i) {
    if (const_slot_[i] < 0) continue;
    uint32_t packed = crm.GetPackedFloatConstantIndex(i);
    b_.Smem(Op::s_buffer_load_dwordx4,
            uint16_t(p.const_cache + 4 * const_slot_[i]), p.desc_float,
            packed * 16);
  }
  // VS: the template's NGG frame first (exec = the vertex lanes after it).
  if (full_mode() && is_vertex_shader() && !out_.error) EmitVsFrameStart();
  // State: p0 = false, live = exec, a0 = 0, aL = 0, ps = 0.
  b_.MaskMov(p.pred, Src::U(0));
  b_.MaskMov(p.live, Src::S(reg::kExecLo));
  // Edge's ResetUcodeInvocationStateInMain: loop counts / aL stacks zero.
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
  if (standins_) {
    // lane * 16 for the fetch stand-ins.
    b_.V2(Op::v_mbcnt_lo_u32_b32, lane16_, Src::U(0xFFFFFFFFu), Src::U(0));
    if (w64)
      b_.V2(Op::v_mbcnt_hi_u32_b32, lane16_, Src::U(0xFFFFFFFFu),
            Src::V(lane16_));
    b_.V2(Op::v_lshlrev_b32, lane16_, Src::U(4), Src::V(lane16_));
  }
  out_.float_mode = is_vertex_shader() ? 0xC3 : 0xC0;
  // [dtf hook H2] fetch emitter prologue (V# loads, LOD / gradient state).
  if (fetches && !out_.error) {
    dtf::FetchAbi fa;
    fa.wave64 = w64;
    fa.address32_hi = abi_.address32_hi;
    fa.fetch_constants = abi_.fetch_constants;
    fa.system_constants = abi_.system_constants;
    fa.shared_memory = abi_.shared_memory;
    fa.textures = abi_.textures;
    fa.image_binding_bytes = abi_.image_binding_bytes;
    fa.sampler_binding_bytes = abi_.sampler_binding_bytes;
    dtf::FetchRegs fr;
    fr.persist_sgpr = p.fetch_sgpr;
    fr.persist_vgpr = p.fetch_vgpr;
    dtf::FetchConfig fc = opt_.fetch;
    fc.pixel_shader = is_pixel_shader();
    // [dt-d] ACO-exact WQM: exec carries the helper lanes that run a fetch.
    if (opt_.wqm_aco_exact && is_pixel_shader()) fc.wqm_store_exec_only = true;
    fetch_.Begin(&fetch_host_, fa, fc, fr, is_vertex_shader());
    fetch_.Prologue();
  } else {
    fetch_.Begin(&fetch_host_, dtf::FetchAbi(), opt_.fetch, dtf::FetchRegs(),
                 is_vertex_shader());
  }
  // [dt-b WQM, INTEGRATION 1] A pixel shader with texture fetches runs its
  // ALU in whole quads from the start (ACO's s_wqm_b64 exec at entry), so the
  // helper lanes compute the coordinates the derivatives / implicit LODs
  // read; the epilog narrows exec to the live lanes again.
  ps_wqm_ = fetches && is_pixel_shader() && !out_.error &&
            (!sh.texture_bindings().empty() ||
             sh.uses_texture_fetch_instruction_results());
  // [dt-d] ACO-exact (wqm_aco_exact): from here on a helper lane is an
  // ordinary lane of exec - it follows its own predicates / CF masks like
  // the live lanes (ACO: branch exec = exec & cond, also in WQM), only the
  // side effects check `live`. W3's lane masks therefore hold helpers too,
  // and divergent flow needs nothing more. The dt-b policy (helpers follow
  // their quad, WqmWiden) cannot keep helpers in divergent CF masks: refused.
  if (ps_wqm_ && divergent_ && !opt_.wqm_aco_exact)
    Fail("divergent flow with texture fetches (WQM)");
  if (ps_wqm_) b_.MaskWqm(reg::kExecLo, Src::S(reg::kExecLo));
  // W6 heads: Edge's invocation state in main.
  if (full_mode() && !out_.error) {
    ntmp_ = nstmp_ = 0;
    if (is_vertex_shader()) EmitVsHead();
    else EmitPsHead();
    ntmp_ = nstmp_ = 0;
    InvalidateConstQuads();
  }
  // [dtm hook M5] memexport emitter: eA / eM# / written = 0, the V#.
  {
    dtm::MxAbi ma;
    ma.wave64 = w64;
    ma.address32_hi = abi_.address32_hi;
    ma.shared_memory = abi_.shared_memory;
    dtm::MxRegs mr;
    mr.persist_sgpr = mx_points ? 0 : p.mx_sgpr;  // PS: kill-export mask
    mr.persist_vgpr = p.mx_vgpr;
    dtm::MxConfig mc = opt_.mx;
    if (mx_points && !out_.error) {
      // [dt-c] Edge's memexport_allowed_for_host_vertex_of_guest_primitive
      // for kPointListAsTriangleStrip: (gl_VertexIndex & 3) == 0, one host
      // vertex per point (exec = the vertex lanes here; v_cmp writes 0 for
      // the others, and every export ANDs exec anyway).
      ntmp_ = nstmp_ = 0;
      uint16_t t = Tmp();
      b_.V2(Op::v_and_b32, t, Src::U(3), Src::V(vs_index_vgpr_));
      b_.Cmp(Op::v_cmp_eq_u32, p.mx_sgpr, Src::U(0), Src::V(t));
      ntmp_ = nstmp_ = 0;
      mc.allowed_mask_sgpr = p.mx_sgpr;
    }
    if (mx) {
      // Edge's main_memexport_allowed_ (host vertex of the guest primitive)
      // and the centre-pixel check at resolution scale come from the head.
      SpirvShaderTranslator::Modification m(
          current_translation().modification());
      if (is_vertex_shader()) {
        auto hv = m.vertex.host_vertex_shader_type;
        if (hv == Shader::HostVertexShaderType::kRectangleListAsTriangleStrip)
          Fail("memexport: rectangle list expansion (W6)");
        else if (hv != Shader::HostVertexShaderType::kVertex)
          mc.needs_allowed_mask = true;
      } else if (ScaleX() > 1 || ScaleY() > 1) {  // [dt-c] Edge's current scale
        mc.needs_allowed_mask = true;
      }
    }
    mx_.Begin(&mx_host_, ma, mc, mr, is_vertex_shader(),
              mx ? sh.memexport_eM_written() : 0,
              mx ? dtm::MxEmitter::CountExportSites(&sh) : 0);
    mx_.Prologue();
  }
  if (rect_ && !out_.error) {
    // [dt-h] the run loop (exec = the vertex lanes after the head).
    b_.MaskMov(rect_exec_, Src::S(reg::kExecLo));
    b_.S1(Op::s_mov_b32, rect_it_, Src::U(0));
    rect_top_ = prog_.NewLabel();
    InvalidateConstQuads();
    prog_.Bind(rect_top_);
    EmitRectIterStart();
    InvalidateConstQuads();
  }
  if (line_ && !out_.error) {
    // [dt-k] the run loop (exec = the vertex lanes after the head).
    b_.MaskMov(line_exec_, Src::S(reg::kExecLo));
    b_.S1(Op::s_mov_b32, line_it_, Src::U(0));
    line_top_ = prog_.NewLabel();
    InvalidateConstQuads();
    prog_.Bind(line_top_);
    EmitLineIterStart();
    InvalidateConstQuads();
  }
  DT_PROF_MARK(start);
}

// [dtm hook M5] constant-data address for the memexport format table (the
// same s_getpc fixup as the estimate tables).
void DirectTranslator::MxHostImpl::EmitConstAddress(uint16_t q,
                                                     uint32_t offset) {
  t_->getpc_fixups_.push_back({t_->prog_.insts.size(), int(offset)});
  Inst& g = t_->b_.Emit(Op::s_getpc_b64);
  g.dst = q;
  g.nsrc = 0;
  g.aux = 0x6E70;
  t_->b_.S2(Op::s_add_u32, q, Src::S(q), Src::U(0x12345678u));  // patched
  t_->b_.S2(Op::s_addc_u32, uint16_t(q + 1), Src::S(uint16_t(q + 1)),
            Src::U(0));
}

// ------------------------------------------------------------- epilogue
std::vector<uint8_t> DirectTranslator::CompleteTranslation() {
  DT_PROF_MARK(walk);
  ClosePredication();
  while (exec_depth_ > 0) PopExec();
  prog_.Bind(end_label_);
  if (nunsafe_) EmitDeferredDispatch();
  // All lanes reconverge (lanes done by an exece export too); killed lanes
  // stay off.
  b_.MaskMov(reg::kExecLo, Src::S(plan_.live));
  if (rect_ && kill_seen_) Fail("kill in a rectangle-list VS");  // [dt-h]
  if (rect_ && !out_.error) {
    // [dt-h] end of a run: fold, loop; then the strip vertex's outputs.
    EmitRectIterEnd();
    EmitRectFinal();
  }
  if (line_ && kill_seen_) Fail("kill in a wide-line VS");  // [dt-k]
  if (line_ && !out_.error) {
    // [dt-k] end of a run: run 0 keeps the other end; loop; then all the
    // vertex lanes again for the tail.
    EmitLineIterEnd();
    ntmp_ = nstmp_ = 0;
    b_.MaskMov(reg::kExecLo, Src::S(line_exec_));
    b_.MaskMov(plan_.live, Src::S(line_exec_));
  }
  // [dtm hook M5] Edge: "Write data for the last memexport" (all lanes),
  // before CompleteVertexOrTessEvalShaderInMain / CompleteFragmentShaderInMain
  // (Edge's order; the tails start from fresh scratch SGPRs / constant quads).
  mx_.End(current_shader().memexport_eM_potentially_written_before_end());
  if (full_mode() && !out_.error) {
    // W6 tails: Edge's CompleteVertexOrTessEvalShaderInMain /
    // CompleteFragmentShaderInMain, then the template's exports / epilog.
    InvalidateConstQuads();
    if (is_vertex_shader()) EmitVsTail();
    else EmitPsTail();
  }
  prog_.Bind(vs_skip_label_);
  b_.SP(Op::s_endpgm);
  mx_.Finish();  // [dtm hook M5] the shared export body after the program
  for (auto& l : prog_.labels)
    if (l < 0) l = int32_t(prog_.insts.size()) - 1;
  fetch_.Finish();  // [dtf hook H2] descriptor offsets

  DT_PROF_MARK(tails);
  InsertWaitsAndHazards(prog_, opt_.passes, pass_scratch_);
  DT_PROF_MARK(passes);
  out_.stats = AsmStats();
  if (!Assemble(prog_, out_.code, &out_.stats, asm_scratch_)) {
    Fail("assembler: branch out of range");
  }
  DT_PROF_MARK(assemble);
  out_.code_dwords = uint32_t(out_.code.size());
  // Constant data (estimate tables) after the code, 16-byte aligned, then
  // patch the s_getpc-relative offsets (a literal in the following s_add).
  while (out_.code.size() & 3) out_.code.push_back(0xBF800000u);  // s_nop 0
  uint32_t data_base = uint32_t(out_.code.size());
  out_.code.insert(out_.code.end(), const_data_.begin(), const_data_.end());
  size_t fx = 0;
  for (size_t inst = 0; inst < prog_.insts.size() && fx < getpc_fixups_.size();
       ++inst) {
    if (prog_.insts[inst].op != Op::s_getpc_b64 ||
        prog_.insts[inst].aux != 0x6E70)
      continue;
    auto& f = getpc_fixups_[fx++];
    // The s_add_u32 with the literal follows the s_getpc_b64.
    // Byte offset = data - (getpc address + 4).
    // find the dword position of instruction `inst` + 1 (the s_add_u32)
    // and its literal (second dword).
    uint32_t pos = asm_scratch_[inst];
    uint32_t add_pos = asm_scratch_[inst + 1];
    uint32_t target = (data_base + uint32_t(f.second)) * 4;
    out_.code[add_pos + 1] = target - (pos + 1) * 4;
  }
  // [dtm hook M5] code-label fixups (s_getpc_b64 tagged 0x6E71: call of the
  // shared memexport body): byte offset label - (getpc + 4).
  for (size_t inst = 0; inst < prog_.insts.size(); ++inst) {
    const Inst& gi = prog_.insts[inst];
    if (gi.op != Op::s_getpc_b64 || gi.aux != 0x6E71 || gi.label < 0) continue;
    uint32_t pos = asm_scratch_[inst];
    uint32_t add_pos = asm_scratch_[inst + 1];
    uint32_t target = asm_scratch_[size_t(prog_.labels[size_t(gi.label)])] * 4;
    out_.code[add_pos + 1] = target - (pos + 1) * 4;
  }
  if (opt_.record_listing) {
    auto opnd = [](const Src& s) {
      char b[32];
      if (s.IsVgpr()) snprintf(b, sizeof(b), "v%u", s.reg - reg::kVgpr0);
      else if (s.reg < 106) snprintf(b, sizeof(b), "s%u", s.reg);
      else if (s.reg == reg::kLiteral) snprintf(b, sizeof(b), "0x%x", s.lit);
      else if (s.reg >= 128 && s.reg <= 208) snprintf(b, sizeof(b), "%d", s.reg <= 192 ? s.reg - 128 : 192 - s.reg);
      else snprintf(b, sizeof(b), "#%u", s.reg);
      std::string r = b;
      if (s.abs) r = "|" + r + "|";
      if (s.neg) r = "-" + r;
      return r;
    };
    for (const Inst& in : prog_.insts) {
      std::string l = Info(in.op).name;
      Src dd; dd.reg = in.dst;
      l += " " + opnd(dd) + " <-";
      for (int k = 0; k < in.nsrc; ++k) l += (k ? ", " : " ") + opnd(in.src[k]);
      if (in.clamp) l += " clamp";
      out_.listing.push_back(l);
    }
  }
  out_.plan = plan_;
  out_.num_vgprs = plan_.vgpr_end;
  out_.num_sgprs = plan_.sgpr_end;
  // [dt-b] Also the tail's alpha test / alpha to coverage discard (Edge
  // demotes there): what the template's can_discard must say.
  out_.uses_kill = kill_seen_ ||
                   (is_pixel_shader() && !opt_.test_mode &&
                    (current_shader().writes_color_targets() & 1) && !ps_early_);
  out_.ok = out_.error == nullptr;
  std::vector<uint8_t> bytes(out_.code.size() * 4);
  std::memcpy(bytes.data(), out_.code.data(), bytes.size());
  DT_PROF_MARK(rest);
  return bytes;
}

// [v2] QuietNext.
void DirectTranslator::PostTranslation() {
  auto fn = post_fn_;
  post_fn_ = nullptr;
  if (fn) fn(current_translation());
}

// ------------------------------------------------------------- operands
uint16_t DirectTranslator::ConstQuad(uint32_t index) {
  if (index < 256 && const_slot_[index] >= 0)
    return uint16_t(plan_.const_cache + 4 * const_slot_[index]);
  // Reuse a quad loaded earlier in the same straight-line run (scalar loads
  // ignore exec, so only branches / labels invalidate it).
  for (int k = 0; k < 3; ++k)
    if (quad_const_[k] == int32_t(index)) {
      quad_used_ |= 1u << k;
      quad_age_[k] = ++age_;
      return uint16_t(plan_.const_tmp + 4 * k);
    }
  int pick = -1;
  for (int k = 0; k < 3; ++k)
    if (!(quad_used_ >> k & 1) && (pick < 0 || quad_age_[k] < quad_age_[pick]))
      pick = k;
  if (pick < 0) {
    Fail("too many uncached constants in one instruction");
    return plan_.const_tmp;
  }
  quad_used_ |= 1u << pick;
  quad_const_[pick] = int32_t(index);
  quad_age_[pick] = ++age_;
  uint16_t q = uint16_t(plan_.const_tmp + 4 * pick);
  uint32_t packed =
      current_shader().constant_register_map().GetPackedFloatConstantIndex(
          index);
  if (packed == UINT32_MAX) packed = 0;
  b_.Smem(Op::s_buffer_load_dwordx4, q, plan_.desc_float, packed * 16);
  return q;
}

// clamp(aL + base, 0, count - 1) in an SGPR (Edge's SClamp).
uint16_t DirectTranslator::ClampedIndexSgpr(uint32_t base, uint32_t count) {
  uint16_t t = STmp();
  b_.S2(Op::s_add_i32, t, Src::S(plan_.al), Src::U(base));
  b_.S2(Op::s_max_i32, t, Src::S(t), Src::U(0));
  b_.S2(Op::s_min_i32, t, Src::S(t), Src::U(count ? count - 1 : 0));
  return t;
}
// clamp(a0 + base, 0, count - 1) per lane.
uint16_t DirectTranslator::ClampedA0Vgpr(uint32_t base, uint32_t count) {
  uint16_t t = Tmp();
  b_.V2(Op::v_add_nc_u32, t, Src::U(base), Src::V(plan_.a0));
  b_.V3(Op::v_med3_i32, t, Src::V(t), Src::U(0), Src::U(count ? count - 1 : 0));
  return t;
}

DirectTranslator::Operand DirectTranslator::LoadOperand(
    const InstructionOperand& o) {
  Operand r;
  const Shader::ConstantRegisterMap& crm =
      current_shader().constant_register_map();
  switch (o.storage_source) {
    case InstructionStorageSource::kRegister:
      if (o.storage_addressing_mode ==
          InstructionStorageAddressingMode::kAbsolute) {
        for (int c = 0; c < 4; ++c) r.c[c] = Src::V(R(o.storage_index, c));
      } else {
        // aL relative: M0 = clamp(aL + i) * 4, v_movrels from r0.c.
        uint16_t idx = ClampedIndexSgpr(o.storage_index, register_count());
        b_.S2(Op::s_lshl_b32, reg::kM0, Src::S(idx), Src::U(2));
        for (int c = 0; c < 4; ++c) {
          uint16_t t = Tmp();
          b_.V1(Op::v_movrels_b32, t, Src::V(R(0, c)));
          r.c[c] = Src::V(t);
        }
      }
      break;
    case InstructionStorageSource::kConstantFloat:
      if (o.storage_addressing_mode ==
          InstructionStorageAddressingMode::kAbsolute) {
        uint16_t q = ConstQuad(o.storage_index);
        for (int c = 0; c < 4; ++c) r.c[c] = Src::S(uint16_t(q + c));
      } else if (o.storage_addressing_mode ==
                 InstructionStorageAddressingMode::kLoopRelative) {
        // Uniform index: s_buffer_load with an SGPR offset.
        uint16_t idx = ClampedIndexSgpr(o.storage_index, crm.float_count);
        b_.S2(Op::s_lshl_b32, idx, Src::S(idx), Src::U(4));
        int pick = -1;
        for (int k = 0; k < 3; ++k)
          if (!(quad_used_ >> k & 1) && (pick < 0 || quad_age_[k] < quad_age_[pick]))
            pick = k;
        if (pick < 0) { Fail("too many constant loads"); break; }
        quad_used_ |= 1u << pick;
        quad_const_[pick] = -1;  // dynamic contents
        quad_age_[pick] = ++age_;
        uint16_t q = uint16_t(plan_.const_tmp + 4 * pick);
        b_.Smem(Op::s_buffer_load_dwordx4, q, plan_.desc_float, 0, idx);
        for (int c = 0; c < 4; ++c) r.c[c] = Src::S(uint16_t(q + c));
      } else {
        // a0 relative: per-lane buffer load of the constant.
        uint16_t idx = ClampedA0Vgpr(o.storage_index, crm.float_count);
        b_.V2(Op::v_lshlrev_b32, idx, Src::U(4), Src::V(idx));
        uint16_t t = Tmp();
        Tmp(); Tmp(); Tmp();
        b_.Mubuf(Op::buffer_load_dwordx4, t, idx, plan_.desc_float, 0,
                 kBufOffen);
        for (int c = 0; c < 4; ++c) r.c[c] = Src::V(uint16_t(t + c));
      }
      break;
    default:
      Fail("fetch constant as ALU operand");
      break;
  }
  return r;
}

// Swizzled component i of an operand with its modifiers (abs, then neg).
Src DirectTranslator::Comp(const Operand& op, const InstructionOperand& o,
                           uint32_t i) const {
  uint32_t c = uint32_t(o.GetComponent(i));
  Src s = op.c[c & 3];
  if (o.is_absolute_value) s.abs = true;
  if (o.is_negated) s.neg = !s.neg;
  return s;
}

// ------------------------------------------------------------- exec
void DirectTranslator::PushExec() {
  if (exec_depth_ >= RegPlan::kExecDepth) {
    Fail("exec stack");
    return;
  }
  ++exec_depth_;
}
void DirectTranslator::PopExec() {
  if (exec_depth_ <= 0) return;
  --exec_depth_;
  uint16_t save =
      uint16_t(plan_.exec_save + exec_depth_ * (abi_.wave64 ? 2 : 1));
  if (kill_seen_) {
    // Lanes of fully killed quads stay off (ACO's demote keeps WQM lanes).
    uint16_t t = STmp();
    b_.MaskWqm(t, Src::S(plan_.live));
    b_.MaskAnd(reg::kExecLo, Src::S(save), Src::S(t));
    --nstmp_;
  } else {
    b_.MaskMov(reg::kExecLo, Src::S(save));
  }
}

// Instruction-level predication (Edge's UpdateInstructionPredication).
void DirectTranslator::SetPredication(bool predicated, bool condition) {
  if (!predicated) {
    ClosePredication();
    return;
  }
  if (pred_open_) {
    if (pred_cond_ == condition) return;
    ClosePredication();
  }
  // Inside a predicated exec with the same condition and no setp since: the
  // exec mask already is the predicate.
  if (exec_pred_open_ && !exec_pred_written_ && exec_pred_cond_ == condition)
    return;
  uint16_t save =
      uint16_t(plan_.exec_save + exec_depth_ * (abi_.wave64 ? 2 : 1));
  PushExec();
  if (condition) b_.AndSaveExec(save, Src::S(plan_.pred));
  else b_.AndNotSaveExec(save, Src::S(plan_.pred));
  WqmWiden();
  pred_open_ = true;
  pred_cond_ = condition;
}

// [dt-b WQM, INTEGRATION 2] In a pixel shader with texture fetches a
// predicated exec keeps the helper lanes of every quad any lane of which
// runs: exec = exact | (wqm(exact) & ~live) - helpers follow their quad, as
// ACO's WQM code does, so a later derivative sees defined coordinates.
// [dt-d] Not ACO's behaviour (a helper whose own predicate is false keeps its
// old values there, ACO only ANDs exec with the condition): only with
// wqm_aco_exact off.
void DirectTranslator::WqmWiden() {
  if (!ps_wqm_ || opt_.wqm_aco_exact) return;
  uint16_t t = STmp();
  b_.MaskWqm(t, Src::S(reg::kExecLo));
  b_.MaskAndn2(t, Src::S(t), Src::S(plan_.live));
  b_.MaskOr(reg::kExecLo, Src::S(reg::kExecLo), Src::S(t));
  --nstmp_;
}
void DirectTranslator::ClosePredication() {
  if (!pred_open_) return;
  PopExec();
  pred_open_ = false;
}

// p0 = cmp(a, b) for active lanes, unchanged for inactive ones.
// (Lanes outside exec at depth 0 - waiting in a CF mask or ended by a
// predicated exece - keep their p0 too.)
void DirectTranslator::WritePredicate(Op cmp, Src a, Src b) {
  if (exec_depth_ == 0 && !divergent_ && !lanes_may_be_done_) {
    b_.Cmp(cmp, plan_.pred, a, b);
  } else {
    uint16_t t = STmp();
    b_.Cmp(cmp, t, a, b);
    WritePredicateMask(t);
  }
}
void DirectTranslator::WritePredicateMask(uint16_t m) {
  if (exec_depth_ == 0 && !divergent_ && !lanes_may_be_done_) {
    b_.MaskMov(plan_.pred, Src::S(m));
  } else {
    b_.MaskAndn2(plan_.pred, Src::S(plan_.pred), Src::S(reg::kExecLo));
    b_.MaskOr(plan_.pred, Src::S(plan_.pred), Src::S(m));
  }
  if (exec_pred_open_) exec_pred_written_ = true;
}

// Edge's KillPixel (demote): live &= ~cond; exec &= wqm(live).
void DirectTranslator::Kill(uint16_t cond) {
  kill_seen_ = true;
  mx_.OnKill(cond, mx_eM_before_);  // [dtm hook M5] live before the kill
  b_.MaskAndn2(plan_.live, Src::S(plan_.live), Src::S(cond));
  uint16_t t = STmp();
  b_.MaskWqm(t, Src::S(plan_.live));
  b_.MaskAnd(reg::kExecLo, Src::S(reg::kExecLo), Src::S(t));
  // Divergent flow with loops: when every active quad is dead, go straight to
  // the next point where waiting lanes resume (running the CF in between
  // with no lanes would move the uniform loop state for nobody).
  if (divergent_ && has_loops_) {
    InvalidateConstQuads();
    b_.Branch(Op::s_cbranch_execz, NextResumeLabel(cur_cf_ + 1));
  }
}

// ------------------------------------------------------------- CF
// W3 control flow, Edge's semantics (spirv_shader_translator.cc: the main
// loop with a program-counter switch, UpdateExecConditionals,
// ProcessLoopStart/EndInstruction, ProcessJumpInstruction; calls and returns
// are not implemented there - no-ops, their labels just fall through).
//
// Mapping: the wave walks the CF program in order with exec = the lanes at
// the current position. Uniform flow (bool / unconditional jumps, loop
// counts from constants) moves the whole wave. Divergent flow keeps the
// lanes that are elsewhere in SGPR lane masks:
//  - forward predicated jump: the taking lanes wait in the target's mask
//    and join at the target label (exec |= mask);
//  - backward predicated jump / predicated loop break: the lanes that go on
//    are parked at the jump (loop end) while the others run the region again
//    (s_cbranch_execnz back); when none goes back the parked lanes resume;
//  - when exec becomes empty, the wave skips to the next resume point.
// The loop counter / aL stacks stay uniform (SGPRs, shifted like Edge's
// uint4 / int4 stacks, zero-trip loops push without popping as in Edge):
// divergent flow that could leave lanes with different loop states (a
// divergent jump across a loop instruction) is refused.
namespace {
bool IsLoopOp(ucode::ControlFlowOpcode o) {
  return o == ucode::ControlFlowOpcode::kLoopStart ||
         o == ucode::ControlFlowOpcode::kLoopEnd;
}
}  // namespace

void DirectTranslator::AnalyzeControlFlow() {
  using CO = ucode::ControlFlowOpcode;
  const Shader& sh = current_shader();
  const uint32_t* uc = sh.ucode_data().data();
  uint32_t pairs = sh.cf_pair_index_bound();
  ncf_ = pairs * 2;
  cfi_.resize(ncf_);
  for (uint32_t i = 0; i < pairs; ++i)
    ucode::UnpackControlFlowInstructions(uc + i * 3, &cfi_[i * 2]);
  divergent_ = has_loops_ = lanes_may_be_done_ = false;
  pend_mask_.assign(ncf_ + 1, -1);
  park_mask_.assign(ncf_ + 1, -1);
  resume_.assign(ncf_ + 1, 0);
  unsafe_.assign(ncf_ + 1, 0);
  unsafe_slot_.assign(ncf_ + 1, -1);
  nunsafe_ = 0;
  nmasks_ = 0;
  cur_cf_ = 0;
  auto is_pred_jmp = [&](const ucode::ControlFlowInstruction& c) {
    return c.opcode() == CO::kCondJmp && !c.cond_jmp.is_unconditional() &&
           c.cond_jmp.is_predicated();
  };
  for (uint32_t i = 0; i < ncf_; ++i) {
    const auto& c = cfi_[i];
    switch (c.opcode()) {
      case CO::kLoopStart: has_loops_ = true; break;
      case CO::kLoopEnd:
        has_loops_ = true;
        if (c.loop_end.is_predicated_break()) divergent_ = true;
        break;
      case CO::kCondJmp:
        if (is_pred_jmp(c)) {
          if (c.cond_jmp.address() >= ncf_) lanes_may_be_done_ = true;
          else divergent_ = true;
        }
        break;
      case CO::kCondExecPredEnd: lanes_may_be_done_ = true; break;
      default: break;
    }
  }
  if (!divergent_) return;
  auto loop_between = [&](uint32_t lo, uint32_t hi) {  // in [lo, hi)
    for (uint32_t k = lo; k < hi && k < ncf_; ++k)
      if (IsLoopOp(cfi_[k].opcode())) return true;
    return false;
  };
  // Lane-mask live ranges [lo, hi] in CF indices (for slot sharing).
  struct Mask { uint32_t lo, hi; bool park; uint32_t at; };
  std::vector<Mask> masks;
  std::vector<int32_t> pend_of(ncf_ + 1, -1), park_of(ncf_ + 1, -1);
  // Park regions (lanes wait at their end while the wave runs them again):
  // backward predicated jumps and predicated-break loops. The region must
  // hold no loop instruction - the lanes that went round again would come
  // back with another loop state than the parked ones.
  for (uint32_t i = 0; i < ncf_; ++i) {
    const auto& c = cfi_[i];
    uint32_t lo;
    if (c.opcode() == CO::kLoopEnd && c.loop_end.is_predicated_break()) {
      lo = c.loop_end.address();
      if (lo > i || loop_between(lo, i)) {
        Fail("divergent flow: predicated loop break around a loop");
        return;
      }
    } else if (is_pred_jmp(c) && c.cond_jmp.address() <= i) {
      lo = c.cond_jmp.address();
      if (loop_between(lo, i)) {
        Fail("divergent flow: backward predicated jump around a loop");
        return;
      }
    } else {
      continue;
    }
    resume_[i] = 1;
    park_of[i] = int32_t(masks.size());
    masks.push_back({lo, i, true, i});
  }
  auto in_park_region = [&](uint32_t k, uint32_t* region_lo) {
    for (const Mask& m : masks)
      if (m.park && k >= m.lo && k <= m.hi) { *region_lo = m.lo; return true; }
    return false;
  };
  // Forward predicated jumps: the taking lanes wait at the target. Lanes on
  // both sides must have the same loop state there (no loop instruction in
  // between), and a park region is not entered from outside (its lanes
  // would resume with the state of the wave that went round).
  for (uint32_t i = 0; i < ncf_; ++i) {
    const auto& c = cfi_[i];
    if (!is_pred_jmp(c)) continue;
    uint32_t t = c.cond_jmp.address();
    if (t >= ncf_ || t <= i) continue;
    // Across a loop instruction the lanes may meet with different loop
    // states (Edge pushes without popping on a zero-trip loop; jumping in or
    // out of a loop): a state-checked join.
    if (loop_between(i + 1, t)) unsafe_[t] = 1;
    uint32_t rlo;
    if (in_park_region(t, &rlo) && i < rlo) {
      Fail("divergent flow: jump into a re-run region");
      return;
    }
    resume_[t] = 1;
    if (pend_of[t] < 0) {
      pend_of[t] = int32_t(masks.size());
      masks.push_back({i, t, false, t});
    } else {
      Mask& m = masks[size_t(pend_of[t])];
      m.lo = std::min(m.lo, i);
    }
  }
  // Uniform jumps. Forward over a resume point: the jumping lanes wait at the
  // target too (same rules as a predicated jump). Otherwise the whole wave
  // moves - also over loops, nobody waits in between. Backward out of a
  // park region: refused.
  for (bool changed = true; changed;) {
    changed = false;
    for (uint32_t i = 0; i < ncf_; ++i) {
      const auto& c = cfi_[i];
      if (c.opcode() != CO::kCondJmp || is_pred_jmp(c)) continue;
      uint32_t t = c.cond_jmp.address();
      if (t >= ncf_ || t <= i) continue;
      bool over = false;
      for (uint32_t k = i + 1; k < t; ++k) over |= resume_[k] != 0;
      if (!over) continue;
      if (loop_between(i + 1, t)) unsafe_[t] = 1;
      if (pend_of[t] < 0) {
        resume_[t] = 1;
        pend_of[t] = int32_t(masks.size());
        masks.push_back({i, t, false, t});
        changed = true;
      } else {
        Mask& m = masks[size_t(pend_of[t])];
        m.lo = std::min(m.lo, i);
      }
    }
  }
  for (uint32_t i = 0; i < ncf_; ++i) {
    const auto& c = cfi_[i];
    if (c.opcode() != CO::kCondJmp || is_pred_jmp(c)) continue;
    uint32_t t = c.cond_jmp.address();
    uint32_t rlo;
    if (t <= i && in_park_region(i, &rlo) && t < rlo) {
      Fail("divergent flow: jump back out of a re-run region");
      return;
    }
  }
  // A mask stays live while the wave runs a region again that started
  // before it (backward jumps / loop back edges inside its range).
  for (bool changed = true; changed;) {
    changed = false;
    for (Mask& m : masks)
      for (uint32_t i = 0; i < ncf_; ++i) {
        const auto& c = cfi_[i];
        uint32_t t;
        if (c.opcode() == CO::kCondJmp) t = c.cond_jmp.address();
        else if (c.opcode() == CO::kLoopEnd) t = c.loop_end.address();
        else continue;
        if (t <= i && i >= m.lo && i <= m.hi && t < m.lo) {
          m.lo = t;
          changed = true;
        }
      }
  }
  // Slots: masks whose live ranges do not overlap share an SGPR pair.
  std::vector<std::pair<uint32_t, uint32_t>> slot_hi;  // per slot: ranges
  std::vector<std::vector<size_t>> slot_masks;
  std::vector<int16_t> slot_of(masks.size(), -1);
  std::vector<size_t> order(masks.size());
  for (size_t k = 0; k < masks.size(); ++k) order[k] = k;
  std::sort(order.begin(), order.end(),
            [&](size_t a, size_t b) { return masks[a].lo < masks[b].lo; });
  for (size_t k : order) {
    int16_t s = -1;
    for (size_t q = 0; q < slot_masks.size() && s < 0; ++q) {
      bool clash = false;
      for (size_t o : slot_masks[q])
        clash |= !(masks[k].hi < masks[o].lo || masks[o].hi < masks[k].lo);
      if (!clash) s = int16_t(q);
    }
    if (s < 0) {
      s = int16_t(slot_masks.size());
      slot_masks.emplace_back();
    }
    slot_masks[size_t(s)].push_back(k);
    slot_of[k] = s;
  }
  nmasks_ = uint32_t(slot_masks.size());
  for (size_t k = 0; k < masks.size(); ++k) {
    if (masks[k].park) park_mask_[masks[k].at] = slot_of[k];
    else pend_mask_[masks[k].at] = slot_of[k];
  }
  if (nmasks_ > 12) Fail("divergent flow: too many lane masks");
  for (uint32_t i = 0; i < ncf_; ++i) {
    if (resume_[i] && cf_labels_[i] < 0) cf_labels_[i] = prog_.NewLabel();
    if (unsafe_[i]) unsafe_slot_[i] = int16_t(nunsafe_++);
  }
  if (nunsafe_ > 8) Fail("divergent flow: too many state-checked joins");
}

// ---- state-checked joins (see AnalyzeControlFlow)
void DirectTranslator::SaveLoopState(uint32_t slot) {
  const RegPlan& p = plan_;
  for (uint32_t k = 0; k < 8; ++k) {
    Inst& i = b_.Emit(Op::v_writelane_b32);
    i.dst = reg::V(p.cf_state_vgpr);
    i.nsrc = 2;
    i.src[0] = Src::S(uint16_t(k < 4 ? p.loop_cnt + k : p.al + k - 4));
    i.src[1] = Src::U(slot * 8 + k);
  }
}
void DirectTranslator::CompareLoopState(uint32_t slot) {
  const RegPlan& p = plan_;
  uint16_t acc = uint16_t(p.stmp + 12), t = uint16_t(p.stmp + 13);
  for (uint32_t k = 0; k < 8; ++k) {
    Inst& i = b_.Emit(Op::v_readlane_b32);
    i.dst = t;
    i.nsrc = 2;
    i.src[0] = Src::V(p.cf_state_vgpr);
    i.src[1] = Src::U(slot * 8 + k);
    uint16_t cur = uint16_t(k < 4 ? p.loop_cnt + k : p.al + k - 4);
    if (k == 0) {
      b_.S2(Op::s_xor_b32, acc, Src::S(t), Src::S(cur));
    } else {
      b_.S2(Op::s_xor_b32, t, Src::S(t), Src::S(cur));
      b_.S2(Op::s_or_b32, acc, Src::S(acc), Src::S(t));  // SCC = differs
    }
  }
}
void DirectTranslator::RestoreLoopState(uint32_t slot) {
  const RegPlan& p = plan_;
  for (uint32_t k = 0; k < 8; ++k) {
    Inst& i = b_.Emit(Op::v_readlane_b32);
    i.dst = uint16_t(k < 4 ? p.loop_cnt + k : p.al + k - 4);
    i.nsrc = 2;
    i.src[0] = Src::V(p.cf_state_vgpr);
    i.src[1] = Src::U(slot * 8 + k);
  }
}
void DirectTranslator::PushDeferred(uint16_t mask, int32_t state_slot,
                                    uint32_t resume_cf, int32_t on_full) {
  const RegPlan& p = plan_;
  uint16_t base = uint16_t(p.stmp + 14), lane = uint16_t(p.stmp + 15),
           t = uint16_t(p.stmp + 13);
  int32_t full = on_full >= 0 ? on_full : prog_.NewLabel();
  b_.SC(Op::s_cmp_ge_u32, Src::S(p.cf_defer_sp), Src::U(5));
  b_.Branch(Op::s_cbranch_scc1, full);
  b_.S2(Op::s_mul_i32, base, Src::S(p.cf_defer_sp), Src::U(11));
  auto put = [&](Src v, uint32_t k) {
    b_.S2(Op::s_add_u32, lane, Src::S(base), Src::U(k));
    Inst& i = b_.Emit(Op::v_writelane_b32);
    i.dst = reg::V(p.cf_defer_vgpr);
    i.nsrc = 2;
    i.src[0] = v;
    i.src[1] = Src::S(lane);
  };
  put(Src::S(mask), 0);
  put(Src::S(uint16_t(mask + 1)), 1);
  for (uint32_t k = 0; k < 8; ++k) {
    if (state_slot < 0) {
      put(Src::S(uint16_t(k < 4 ? p.loop_cnt + k : p.al + k - 4)), 2 + k);
    } else {
      Inst& i = b_.Emit(Op::v_readlane_b32);
      i.dst = t;
      i.nsrc = 2;
      i.src[0] = Src::V(p.cf_state_vgpr);
      i.src[1] = Src::U(uint32_t(state_slot) * 8 + k);
      put(Src::S(t), 2 + k);
    }
  }
  put(Src::U(resume_cf), 10);
  b_.S2(Op::s_add_u32, p.cf_defer_sp, Src::S(p.cf_defer_sp), Src::U(1));
  int32_t done = prog_.NewLabel();
  b_.Branch(Op::s_branch, done);
  // Stack full (5 groups with different loop states waiting at once): the
  // group goes on with the others - not exact, never seen.
  if (on_full < 0) {
    prog_.Bind(full);
    b_.MaskOr(reg::kExecLo, Src::S(reg::kExecLo), Src::S(mask));
  }
  prog_.Bind(done);
}
// take (SGPR pair) joins the lanes waiting at target.
void DirectTranslator::AddToPending(uint32_t t, uint16_t take) {
  uint16_t m = MaskSgpr(pend_mask_[t]);
  if (!unsafe_[t]) {
    b_.MaskOr(m, Src::S(m), Src::S(take));
    return;
  }
  // First lanes: their loop state is kept with the mask; later lanes with
  // another state are deferred.
  uint32_t slot = uint32_t(unsafe_slot_[t]);
  int32_t none = prog_.NewLabel(), add = prog_.NewLabel(),
          nonempty = prog_.NewLabel();
  b_.SC(Op::s_cmp_lg_u64, Src::S(take), Src::U(0));
  b_.Branch(Op::s_cbranch_scc0, none);
  b_.SC(Op::s_cmp_lg_u64, Src::S(m), Src::U(0));
  b_.Branch(Op::s_cbranch_scc1, nonempty);
  SaveLoopState(slot);
  b_.Branch(Op::s_branch, add);
  prog_.Bind(nonempty);
  CompareLoopState(slot);
  b_.Branch(Op::s_cbranch_scc0, add);
  {
    // Different state: defer these lanes (they resume at the target with
    // the current state); PushDeferred's full path ORs into exec, so
    // remove them from exec in both cases below.
    PushDeferred(take, -1, t, add);
    b_.Branch(Op::s_branch, none);
  }
  prog_.Bind(add);
  b_.MaskOr(m, Src::S(m), Src::S(take));
  prog_.Bind(none);
}
// Label cf: the lanes waiting here join the wave.
void DirectTranslator::EmitJoin(uint32_t cf) {
  uint16_t m = MaskSgpr(pend_mask_[cf]);
  if (!unsafe_[cf]) {
    b_.MaskOr(reg::kExecLo, Src::S(reg::kExecLo), Src::S(m));
    b_.MaskMov(m, Src::U(0));
    return;
  }
  uint32_t slot = uint32_t(unsafe_slot_[cf]);
  int32_t done = prog_.NewLabel(), both = prog_.NewLabel(),
          clr = prog_.NewLabel(), defer = prog_.NewLabel();
  b_.SC(Op::s_cmp_lg_u64, Src::S(m), Src::U(0));
  b_.Branch(Op::s_cbranch_scc0, done);
  b_.SC(Op::s_cmp_lg_u64, Src::S(reg::kExecLo), Src::U(0));
  b_.Branch(Op::s_cbranch_scc1, both);
  // Nobody here: the waiting lanes go on with their state.
  b_.MaskMov(reg::kExecLo, Src::S(m));
  RestoreLoopState(slot);
  b_.Branch(Op::s_branch, clr);
  prog_.Bind(both);
  CompareLoopState(slot);
  b_.Branch(Op::s_cbranch_scc1, defer);
  b_.MaskOr(reg::kExecLo, Src::S(reg::kExecLo), Src::S(m));
  b_.Branch(Op::s_branch, clr);
  prog_.Bind(defer);
  PushDeferred(m, int32_t(slot), cf, -1);
  prog_.Bind(clr);
  b_.MaskMov(m, Src::U(0));
  prog_.Bind(done);
}
// At the end: run the deferred groups from their joins, one by one.
void DirectTranslator::EmitDeferredDispatch() {
  const RegPlan& p = plan_;
  int32_t fin = prog_.NewLabel();
  uint16_t base = uint16_t(p.stmp + 14), lane = uint16_t(p.stmp + 15),
           ex = uint16_t(p.stmp + 0), id = uint16_t(p.stmp + 13);
  b_.SC(Op::s_cmp_eq_u32, Src::S(p.cf_defer_sp), Src::U(0));
  b_.Branch(Op::s_cbranch_scc1, fin);
  b_.S2(Op::s_sub_u32, p.cf_defer_sp, Src::S(p.cf_defer_sp), Src::U(1));
  b_.S2(Op::s_mul_i32, base, Src::S(p.cf_defer_sp), Src::U(11));
  auto get = [&](uint16_t d, uint32_t k) {
    b_.S2(Op::s_add_u32, lane, Src::S(base), Src::U(k));
    Inst& i = b_.Emit(Op::v_readlane_b32);
    i.dst = d;
    i.nsrc = 2;
    i.src[0] = Src::V(p.cf_defer_vgpr);
    i.src[1] = Src::S(lane);
  };
  get(ex, 0);
  get(uint16_t(ex + 1), 1);
  for (uint32_t k = 0; k < 8; ++k)
    get(uint16_t(k < 4 ? p.loop_cnt + k : p.al + k - 4), 2 + k);
  get(id, 10);
  b_.MaskMov(reg::kExecLo, Src::S(ex));
  InvalidateConstQuads();
  for (uint32_t i = 0; i < ncf_; ++i) {
    if (!unsafe_[i]) continue;
    b_.SC(Op::s_cmp_eq_u32, Src::S(id), Src::U(i));
    b_.Branch(Op::s_cbranch_scc1, TargetLabel(i));
  }
  prog_.Bind(fin);
}
int32_t DirectTranslator::TargetLabel(uint32_t cf) {
  if (cf >= ncf_ || cf >= cf_labels_.size()) return end_label_;
  if (cf_labels_[cf] < 0) cf_labels_[cf] = prog_.NewLabel();
  return cf_labels_[cf];
}
int32_t DirectTranslator::NextResumeLabel(uint32_t cf) {
  for (uint32_t k = cf; k < ncf_; ++k)
    if (resume_[k]) return TargetLabel(k);
  return end_label_;
}
// exec may have become empty: go to the next point where lanes resume.
void DirectTranslator::SkipIfExecEmpty(uint32_t next_cf) {
  InvalidateConstQuads();
  b_.Branch(Op::s_cbranch_execz, NextResumeLabel(next_cf));
}

void DirectTranslator::ProcessControlFlowInstructionBegin(uint32_t cf_index) {
  cur_cf_ = cf_index;
  // Only jump / call targets get a label (Edge's label_addresses), plus the
  // W3 resume points.
  if (cf_index >= cf_labels_.size()) return;
  const auto& la = current_shader().label_addresses();
  if (la.find(cf_index) == la.end() && cf_labels_[cf_index] < 0) return;
  if (cf_labels_[cf_index] < 0) cf_labels_[cf_index] = prog_.NewLabel();
  ClosePredication();
  InvalidateConstQuads();
  prog_.Bind(cf_labels_[cf_index]);
  if (cf_index < pend_mask_.size() && pend_mask_[cf_index] >= 0)
    EmitJoin(cf_index);
}
void DirectTranslator::ProcessExecInstructionBegin(
    const ParsedExecInstruction& in) {
  ClosePredication();
  ntmp_ = nstmp_ = 0;
  switch (in.type) {
    case ParsedExecInstruction::Type::kConditional: {
      // Uniform: skip the exec when the bool constant differs.
      uint32_t i = in.bool_constant_index;
      b_.SC(Op::s_bitcmp1_b32, Src::S(uint16_t(plan_.bools + (i >> 5))),
            Src::U(i & 31));
      InvalidateConstQuads();
      exec_cond_label_ = prog_.NewLabel();
      b_.Branch(in.condition ? Op::s_cbranch_scc0 : Op::s_cbranch_scc1,
                exec_cond_label_);
      exec_cond_open_ = true;
      break;
    }
    case ParsedExecInstruction::Type::kPredicated: {
      uint16_t save =
          uint16_t(plan_.exec_save + exec_depth_ * (abi_.wave64 ? 2 : 1));
      PushExec();
      if (in.condition) b_.AndSaveExec(save, Src::S(plan_.pred));
      else b_.AndNotSaveExec(save, Src::S(plan_.pred));
      WqmWiden();  // [dt-b WQM]
      exec_pred_open_ = true;
      exec_pred_cond_ = in.condition;
      exec_pred_written_ = false;
      break;
    }
    default:
      break;
  }
}

void DirectTranslator::ProcessExecInstructionEnd(
    const ParsedExecInstruction& in) {
  ClosePredication();
  if (in.is_end) {
    // exece: the lanes that ran the exec are done (Edge branches to the
    // main loop merge from inside the exec's conditional): for a predicated
    // exece the others continue, exec = saved & ~ran.
    if (exec_pred_open_) {
      --exec_depth_;
      uint16_t save =
          uint16_t(plan_.exec_save + exec_depth_ * (abi_.wave64 ? 2 : 1));
      b_.MaskAndn2(reg::kExecLo, Src::S(save), Src::S(reg::kExecLo));
      exec_pred_open_ = false;
      if (divergent_) SkipIfExecEmpty(cur_cf_ + 1);
      else b_.Branch(Op::s_cbranch_execz, end_label_);
    } else if (divergent_) {
      // Lanes waiting elsewhere go on: these are done.
      b_.MaskMov(reg::kExecLo, Src::U(0));
      InvalidateConstQuads();
      b_.Branch(Op::s_branch, NextResumeLabel(cur_cf_ + 1));
    } else {
      b_.Branch(Op::s_branch, end_label_);
    }
  }
  if (exec_pred_open_) {
    PopExec();
    exec_pred_open_ = false;
  }
  if (exec_cond_open_) {
    InvalidateConstQuads();
    prog_.Bind(exec_cond_label_);
    exec_cond_open_ = false;
  }
}

// loop il, L: push count = c & 0xFF and aL = (c >> 8) & 0xFF (repeat: keep
// aL), skip to L when the count is 0 (Edge pushes without popping then).
void DirectTranslator::ProcessLoopStartInstruction(
    const ParsedLoopStartInstruction& in) {
  ClosePredication();
  ntmp_ = nstmp_ = 0;
  const RegPlan& p = plan_;
  uint16_t lc = STmp();
  b_.Smem(Op::s_buffer_load_dword, lc, p.desc_bool,
          32 + 4 * (in.loop_constant_index & 31));
  for (int k = 3; k > 0; --k) {
    b_.S1(Op::s_mov_b32, uint16_t(p.loop_cnt + k),
          Src::S(uint16_t(p.loop_cnt + k - 1)));
    b_.S1(Op::s_mov_b32, uint16_t(p.al + k), Src::S(uint16_t(p.al + k - 1)));
  }
  b_.S2(Op::s_bfe_u32, p.loop_cnt, Src::S(lc), Src::U(8u << 16));
  if (!in.is_repeat)
    b_.S2(Op::s_bfe_u32, p.al, Src::S(lc), Src::U((8u << 16) | 8));
  b_.SC(Op::s_cmp_eq_u32, Src::S(p.loop_cnt), Src::U(0));
  InvalidateConstQuads();
  b_.Branch(Op::s_cbranch_scc1, TargetLabel(in.loop_skip_address));
}

// endloop il, L: count - 1; continue (back to L) while it is not 0 (and, for
// a predicated break, for the lanes whose p0 does not break): store the
// count, aL += sext(c >> 16 & 0xFF); else pop both stacks.
void DirectTranslator::ProcessLoopEndInstruction(
    const ParsedLoopEndInstruction& in) {
  ClosePredication();
  ntmp_ = nstmp_ = 0;
  const RegPlan& p = plan_;
  bool w64 = abi_.wave64;
  uint16_t t = STmp(), lc = STmp();
  int32_t brk = prog_.NewLabel();
  int32_t body = TargetLabel(in.loop_body_address);
  b_.S2(Op::s_sub_u32, t, Src::S(p.loop_cnt), Src::U(1));
  int16_t park = cur_cf_ < park_mask_.size() ? park_mask_[cur_cf_] : -1;
  if (in.is_predicated_break && park >= 0) {
    uint16_t c = STmp(), k = STmp(), pm = MaskSgpr(park);
    // Lanes going on: break if p0 == condition.
    if (in.predicate_condition)
      b_.MaskAndn2(c, Src::S(reg::kExecLo), Src::S(p.pred));
    else
      b_.MaskAnd(c, Src::S(reg::kExecLo), Src::S(p.pred));
    b_.SC(Op::s_cmp_lg_u32, Src::S(t), Src::U(0));
    b_.S2(w64 ? Op::s_cselect_b64 : Op::s_cselect_b32, c, Src::S(c),
          Src::U(0));
    b_.MaskAndn2(k, Src::S(reg::kExecLo), Src::S(c));
    b_.MaskOr(pm, Src::S(pm), Src::S(k));
    b_.MaskAnd(reg::kExecLo, Src::S(c), Src::S(reg::kExecLo));
    b_.Branch(Op::s_cbranch_scc0, brk);
  } else {
    if (in.is_predicated_break) Fail("predicated loop break without a mask");
    b_.SC(Op::s_cmp_lg_u32, Src::S(t), Src::U(0));
    b_.Branch(Op::s_cbranch_scc0, brk);
    b_.Branch(Op::s_cbranch_execz, brk);
  }
  // Continue.
  b_.S1(Op::s_mov_b32, p.loop_cnt, Src::S(t));
  b_.Smem(Op::s_buffer_load_dword, lc, p.desc_bool,
          32 + 4 * (in.loop_constant_index & 31));
  b_.S2(Op::s_bfe_i32, lc, Src::S(lc), Src::U((8u << 16) | 16));
  b_.S2(Op::s_add_i32, p.al, Src::S(p.al), Src::S(lc));
  InvalidateConstQuads();
  b_.Branch(Op::s_branch, body);
  // Break: pop (YZW -> XYZ, W = 0).
  prog_.Bind(brk);
  if (in.is_predicated_break && park >= 0) {
    uint16_t pm = MaskSgpr(park);
    b_.MaskMov(reg::kExecLo, Src::S(pm));
    b_.MaskMov(pm, Src::U(0));
  }
  for (int k = 0; k < 3; ++k) {
    b_.S1(Op::s_mov_b32, uint16_t(p.loop_cnt + k),
          Src::S(uint16_t(p.loop_cnt + k + 1)));
    b_.S1(Op::s_mov_b32, uint16_t(p.al + k), Src::S(uint16_t(p.al + k + 1)));
  }
  b_.S1(Op::s_mov_b32, uint16_t(p.loop_cnt + 3), Src::U(0));
  b_.S1(Op::s_mov_b32, uint16_t(p.al + 3), Src::U(0));
}

// Edge's SPIR-V path has no calls / returns (the virtual no-op): the call
// target and the return point are labels only, the call falls through.
void DirectTranslator::ProcessCallInstruction(const ParsedCallInstruction&) {}
void DirectTranslator::ProcessReturnInstruction(
    const ParsedReturnInstruction&) {}

void DirectTranslator::ProcessJumpInstruction(const ParsedJumpInstruction& in) {
  ClosePredication();
  InvalidateConstQuads();
  ntmp_ = nstmp_ = 0;
  uint32_t j = cur_cf_, t = in.target_address;
  int32_t target = TargetLabel(t);
  bool forward = t > j;
  const RegPlan& p = plan_;
  if (in.type == ParsedJumpInstruction::Type::kPredicated) {
    // Per lane: jump if p0 == condition.
    uint16_t take = STmp();
    if (in.condition)
      b_.MaskAnd(take, Src::S(reg::kExecLo), Src::S(p.pred));
    else
      b_.MaskAndn2(take, Src::S(reg::kExecLo), Src::S(p.pred));
    if (forward) {
      if (t < ncf_ && pend_mask_[t] >= 0) AddToPending(t, take);
      b_.MaskAndn2(reg::kExecLo, Src::S(reg::kExecLo), Src::S(take));
      SkipIfExecEmpty(j + 1);
    } else {
      int16_t park = park_mask_[j];
      if (park < 0) { Fail("backward predicated jump without a mask"); return; }
      uint16_t pm = MaskSgpr(park), k = STmp();
      b_.MaskAndn2(k, Src::S(reg::kExecLo), Src::S(take));
      b_.MaskOr(pm, Src::S(pm), Src::S(k));
      b_.MaskMov(reg::kExecLo, Src::S(take));
      b_.Branch(Op::s_cbranch_execnz, target);
      b_.MaskMov(reg::kExecLo, Src::S(pm));
      b_.MaskMov(pm, Src::U(0));
    }
    return;
  }
  // Uniform jump (unconditional or bool constant).
  int32_t not_taken = -1;
  if (in.type == ParsedJumpInstruction::Type::kConditional) {
    uint32_t i = in.bool_constant_index;
    b_.SC(Op::s_bitcmp1_b32, Src::S(uint16_t(p.bools + (i >> 5))),
          Src::U(i & 31));
    not_taken = prog_.NewLabel();
    b_.Branch(in.condition ? Op::s_cbranch_scc0 : Op::s_cbranch_scc1,
              not_taken);
  }
  if (!forward) {
    // Back: the lanes here run the region again (none: nobody to run it).
    b_.Branch(Op::s_cbranch_execnz, target);
  } else if (divergent_ && t < ncf_ && pend_mask_[t] >= 0) {
    // Resume points in between: these lanes wait at the target.
    uint16_t take = STmp();
    b_.MaskMov(take, Src::S(reg::kExecLo));
    AddToPending(t, take);
    b_.MaskMov(reg::kExecLo, Src::U(0));
    b_.Branch(Op::s_branch, NextResumeLabel(j + 1));
  } else if (divergent_ && t >= ncf_) {
    // To the end: these lanes are done, waiting ones go on.
    b_.MaskMov(reg::kExecLo, Src::U(0));
    b_.Branch(Op::s_branch, NextResumeLabel(j + 1));
  } else {
    b_.Branch(Op::s_branch, target);
  }
  if (not_taken >= 0) prog_.Bind(not_taken);
}
void DirectTranslator::ProcessAllocInstruction(const ParsedAllocInstruction& in,
                                               uint8_t export_eM) {
  // [dtm hook M5] Edge's ProcessAllocInstruction: export, reset written /
  // eM# (export set), eA (memory alloc).
  if (mx_.active()) {
    ClosePredication();
    ntmp_ = nstmp_ = 0;
    mx_.Alloc(in.type == ucode::AllocType::kMemory, export_eM);
    return;
  }
  if (export_eM && !opt_.test_mode) Fail("memexport (W7)");
}

// ------------------------------------------------------------- fetch
void DirectTranslator::FetchStandIn(const InstructionResult& r,
                                    bool predicated, bool condition) {
  if (current_instruction_address() > opt_.test_stop_address) return;
  ntmp_ = nstmp_ = 0;
  quad_used_ = 0;
  SetPredication(predicated, condition);
  uint32_t wm = r.GetUsedWriteMask();
  if (!wm) return;
  uint16_t t = Tmp();
  Tmp(); Tmp(); Tmp();
  uint16_t so = STmp();
  b_.S1(Op::s_mov_b32, so, Src::U(current_instruction_address() * 1024));
  b_.Mubuf(Op::buffer_load_dwordx4, t, lane16_, plan_.desc_test, 0, kBufOffen,
           so);
  Src val[4];
  for (int c = 0; c < 4; ++c) val[c] = Src::V(uint16_t(t + c));
  int fold[4] = {-1, -1, -1, -1};
  StoreResult(r, val, 0, true, fold);
}

// [dtf hook H2] per fetch: fresh work registers, the constant-quad cache is
// invalid (the emitter's scratch SGPRs overlap const_tmp / est_desc / stmp).
void DirectTranslator::BeginFetchInstruction() {
  ntmp_ = nstmp_ = 0;
  quad_used_ = 0;
  InvalidateConstQuads();
}

void DirectTranslator::ProcessVertexFetchInstruction(
    const ParsedVertexFetchInstruction& in) {
  if (opt_.direct_fetch) {  // [dtf hook H2]
    if (current_instruction_address() > opt_.test_stop_address) return;
    BeginFetchInstruction();
    fetch_.VertexFetch(in);
    return;
  }
  if (!standins_) { Fail("vertex fetch (W4)"); return; }
  FetchStandIn(in.result, in.is_predicated, in.predicate_condition);
}
void DirectTranslator::ProcessTextureFetchInstruction(
    const ParsedTextureFetchInstruction& in) {
  if (opt_.direct_fetch) {  // [dtf hook H2]
    if (current_instruction_address() > opt_.test_stop_address) return;
    BeginFetchInstruction();
    fetch_.TextureFetch(in);
    return;
  }
  if (!standins_) { Fail("texture fetch (W5)"); return; }
  if (!in.has_result()) {
    SetPredication(in.is_predicated, in.predicate_condition);
    return;
  }
  FetchStandIn(in.result, in.is_predicated, in.predicate_condition);
}

// ------------------------------------------------------------- store
// Edge's StoreResult: saturate (NClamp -> ACO: clamp bit folded into the
// producing instruction, else v_add_f32 x, 0 clamp), constant 0/1
// components, write mask, swizzle; aL-relative registers via v_movreld.
// val[k]: value of result component k (pre-swizzle). fold[k]: instruction
// index producing val[k] where a clamp bit may be set, -1 if none.
void DirectTranslator::StoreResult(const InstructionResult& r, const Src* val,
                                   int, bool value_present, const int* fold) {
  uint32_t wm = r.GetUsedWriteMask();
  if (!wm) return;
  uint16_t dst[4];
  bool relative = false;
  switch (r.storage_target) {
    case InstructionStorageTarget::kRegister:
      if (r.storage_addressing_mode !=
          InstructionStorageAddressingMode::kAbsolute) {
        relative = true;
        uint16_t idx = ClampedIndexSgpr(r.storage_index, register_count());
        b_.S2(Op::s_lshl_b32, reg::kM0, Src::S(idx), Src::U(2));
        for (int c = 0; c < 4; ++c) dst[c] = R(0, c);
      } else {
        for (int c = 0; c < 4; ++c) dst[c] = R(r.storage_index, c);
      }
      break;
    case InstructionStorageTarget::kInterpolator:
      // Edge: interpolators outside the modification's mask have no output
      // variable - nothing is stored.
      if (full_mode() &&
          !((SpirvShaderTranslator::Modification(mod_).vertex.interpolator_mask >>
             (r.storage_index & 15)) & 1))
        return;
      for (int c = 0; c < 4; ++c)
        dst[c] = Slot(StageSlot(uint32_t(StageSlot::kInterp0) +
                                (r.storage_index & 15)), c);
      break;
    case InstructionStorageTarget::kPosition:
      for (int c = 0; c < 4; ++c) dst[c] = Slot(StageSlot::kPosition, c);
      break;
    case InstructionStorageTarget::kPointSizeEdgeFlagKillVertex:
      // Edge's variable exists only with a point size or kill write.
      if (full_mode() &&
          !(current_shader().writes_point_size_edge_flag_kill_vertex() & 0b101))
        return;
      for (int c = 0; c < 4; ++c) dst[c] = Slot(StageSlot::kPointSize, c);
      break;
    case InstructionStorageTarget::kColor:
      for (int c = 0; c < 4; ++c)
        dst[c] = Slot(StageSlot(uint32_t(StageSlot::kColor0) +
                                (r.storage_index & 3)), c);
      // Edge's color_written (the alpha test / A2C run for these lanes).
      if (full_mode() && (r.storage_index & 3) == 0 && plan_.rt0_written)
        b_.MaskOr(plan_.rt0_written, Src::S(plan_.rt0_written),
                  Src::S(reg::kExecLo));
      break;
    case InstructionStorageTarget::kDepth:
      for (int c = 0; c < 4; ++c) dst[c] = Slot(StageSlot::kDepth, c);
      break;
    case InstructionStorageTarget::kExportAddress:
      for (int c = 0; c < 4; ++c) dst[c] = Slot(StageSlot::kExportAddress, c);
      break;
    case InstructionStorageTarget::kExportData:
      for (int c = 0; c < 4; ++c)
        dst[c] = Slot(StageSlot(uint32_t(StageSlot::kExportData0) +
                                (r.storage_index % 5)), c);
      mx_.OnStoreExportData(r.storage_index % 5);  // [dtm hook M5] written
      break;
    default:
      return;
  }
  uint32_t const_values;
  uint32_t const_comps = r.GetUsedConstantComponents(const_values);
  // Edge (StoreResult, value == NoResult): every written component becomes
  // a constant, the constant-1 ones stay 1 (dt-d: was all 0 - "max oN._111"
  // + a scalar write to oN.x lost the 1s, the dt-c console VS MISMATCHes).
  if (!value_present) const_comps = wm;
  // Parallel-move safety: a value read from a destination VGPR written by an
  // earlier component of this store (max-as-move with a swizzle, dst) is
  // copied to a temp first.
  Src vals[4];
  for (int k = 0; k < 4; ++k) vals[k] = val[k];
  if (!relative) {
    for (uint32_t i = 0; i < 4; ++i) {
      if (!(wm & (1u << i)) || (const_comps & (1u << i))) continue;
      uint32_t k = uint32_t(r.components[i]) & 3;
      if (!vals[k].IsVgpr()) continue;
      bool clobbered = false;
      for (uint32_t j = 0; j < i; ++j)
        if ((wm & (1u << j)) && !(vals[uint32_t(r.components[j]) & 3].IsVgpr() &&
                                  vals[uint32_t(r.components[j]) & 3].reg == reg::V(dst[j]) &&
                                  !vals[uint32_t(r.components[j]) & 3].HasMods()) &&
            reg::V(dst[j]) == vals[k].reg)
          clobbered = true;
      if (clobbered) {
        uint16_t t = Tmp();
        Src m = vals[k];
        m.neg = m.abs = false;
        b_.Mov(t, m);
        Src n = Src::V(t);
        n.neg = vals[k].neg;
        n.abs = vals[k].abs;
        vals[k] = n;
      }
    }
  }
  val = vals;
  // Depth: NClamp(x, 0, 1) unless saturated already (Edge's kDepth store).
  bool clamp = r.is_clamped ||
               r.storage_target == InstructionStorageTarget::kDepth;
  // Clamped values per result component (computed once per component).
  Src cl[4];
  bool cl_done[4] = {false, false, false, false};
  for (uint32_t i = 0; i < 4; ++i) {
    if (!(wm & (1u << i))) continue;
    Src s;
    if (const_comps & (1u << i)) {
      s = Src::F((const_values >> i) & 1 ? 1.0f : 0.0f);
    } else {
      uint32_t k = uint32_t(r.components[i]) & 3;
      s = val[k];
      if (clamp) {
        if (!cl_done[k]) {
          if (fold[k] >= 0) {
            prog_.insts[size_t(fold[k])].clamp = true;
            cl[k] = s;
          } else {
            uint16_t t = Tmp();
            b_.V2(Op::v_add_f32, t, s, Src::U(0), true);
            cl[k] = Src::V(t);
          }
          cl_done[k] = true;
        }
        s = cl[k];
      }
    }
    if (relative) {
      b_.V1(Op::v_movreld_b32, dst[i], s);
    } else if (!(s.IsVgpr() && !s.HasMods() && s.reg == reg::V(dst[i]))) {
      b_.Mov(dst[i], s);
    }
  }
  if (full_mode() &&
      r.storage_target == InstructionStorageTarget::kPointSizeEdgeFlagKillVertex &&
      (wm & 1)) {
    // Edge: point size = SMin(max, SMax(min, size)) as signed integers
    // (non-negative; the R400 clamp: -NaN..-0 to the minimum, +NaN to max).
    uint16_t lim = STmp();
    SysLoad(offsetof(SpirvShaderTranslator::SystemConstants,
                     point_vertex_diameter_min),
            1, lim);
    SysLoad(offsetof(SpirvShaderTranslator::SystemConstants,
                     point_vertex_diameter_max),
            1, uint16_t(lim + 1));
    b_.V2(Op::v_max_i32, dst[0], Src::S(lim), Src::V(dst[0]));
    b_.V2(Op::v_min_i32, dst[0], Src::S(uint16_t(lim + 1)), Src::V(dst[0]));
  }
}

// ------------------------------------------------------------- ALU
void DirectTranslator::ProcessAluInstruction(const ParsedAluInstruction& in,
                                             uint8_t eM_before) {
  if (in.IsNop()) return;
  if (current_instruction_address() > opt_.test_stop_address) return;
  // [dtm hook M5] the export set of a kill in this instruction; a kill and
  // an eA / eM# write in one instruction would need the export between the
  // kill and the stores (Edge's order): refused.
  mx_eM_before_ = eM_before;
  if (mx_.active()) {
    bool kills = in.vector_opcode == VO::kKillEq ||
                 in.vector_opcode == VO::kKillGt ||
                 in.vector_opcode == VO::kKillGe ||
                 in.vector_opcode == VO::kKillNe ||
                 in.scalar_opcode == SO::kKillsEq ||
                 in.scalar_opcode == SO::kKillsGt ||
                 in.scalar_opcode == SO::kKillsGe ||
                 in.scalar_opcode == SO::kKillsNe ||
                 in.scalar_opcode == SO::kKillsOne;
    auto exp_target = [](const InstructionResult& r) {
      return r.GetUsedWriteMask() &&
             (r.storage_target == InstructionStorageTarget::kExportAddress ||
              r.storage_target == InstructionStorageTarget::kExportData);
    };
    if (kills && !is_vertex_shader() && eM_before &&
        (exp_target(in.vector_and_constant_result) ||
         exp_target(in.scalar_result)))
      Fail("memexport: kill and eA / eM# write in one instruction");
  }
  ntmp_ = nstmp_ = 0;
  quad_used_ = 0;
  SetPredication(in.is_predicated, in.predicate_condition);

  const InstructionResult& vr = in.vector_and_constant_result;
  const InstructionResult& sr = in.scalar_result;
  // May the vector result go straight into its destination register?
  // Only when no operand of either operation reads that register (all
  // reads must see the old values) and no relative register access exists.
  bool reads_dest = false, rel = false;
  auto chk = [&](const InstructionOperand& o) {
    if (o.storage_source != InstructionStorageSource::kRegister) return;
    if (o.storage_addressing_mode != InstructionStorageAddressingMode::kAbsolute)
      rel = true;
    if (vr.storage_target == InstructionStorageTarget::kRegister &&
        o.storage_index == vr.storage_index)
      reads_dest = true;
  };
  for (uint32_t i = 0; i < in.vector_operand_count; ++i) chk(in.vector_operands[i]);
  for (uint32_t i = 0; i < in.scalar_operand_count; ++i) chk(in.scalar_operands[i]);
  bool direct[4] = {false, false, false, false};
  if (vr.storage_target == InstructionStorageTarget::kRegister &&
      vr.storage_addressing_mode == InstructionStorageAddressingMode::kAbsolute &&
      !reads_dest && !rel && !vr.is_clamped) {
    uint32_t wm = vr.GetUsedWriteMask();
    for (uint32_t i = 0; i < 4; ++i)
      direct[i] = (wm >> i & 1) && uint32_t(vr.components[i]) == i;
  }

  Src vval[4];
  int vfold[4] = {-1, -1, -1, -1};
  bool pw_v = false;
  bool vector_present = false;
  {
    uint32_t used = vr.GetUsedResultComponents();
    bool changes =
        ucode::GetAluVectorOpcodeInfo(in.vector_opcode).changed_state != 0;
    if (used || changes) {
      vector_present = true;
      EmitVector(in, vval, vfold, &pw_v, direct);
    }
  }

  // Scalar: computed into ps unless the op reads ps.
  bool reads_ps = in.scalar_opcode == SO::kAddsPrev ||
                  in.scalar_opcode == SO::kMulsPrev ||
                  in.scalar_opcode == SO::kMulsPrev2 ||
                  in.scalar_opcode == SO::kSubsPrev ||
                  in.scalar_opcode == SO::kRetainPrev;
  bool pw_s = false;
  int sfold = -1;
  Src sval = EmitScalar(in, reads_ps ? Tmp() : plan_.ps, &pw_s, &sfold);

  // ps first (the scalar value may be an operand register the vector store
  // overwrites), then the stores: vector, then scalar (Edge's order).
  if (in.scalar_opcode != SO::kRetainPrev) {
    if (!(sval.IsVgpr() && !sval.HasMods() && sval.reg == reg::V(plan_.ps)))
      b_.Mov(plan_.ps, sval);
  }
  sval = Src::V(plan_.ps);
  StoreResult(vr, vval, 0, vector_present && vr.GetUsedResultComponents(),
              vfold);
  Src sv4[4] = {sval, sval, sval, sval};
  // The scalar value also lives in ps, so ACO cannot fold its clamp.
  int nofold[4] = {-1, -1, -1, -1};
  StoreResult(sr, sv4, 0, true, nofold);
  (void)sfold;
  if (pw_v || pw_s) ClosePredication();
  mx_.AfterAluInstruction();  // [dtm hook M5] export of the killed lanes
}

// Vector op. val[k] receives result component k. fold[k] = instruction
// index whose clamp bit can implement saturate for that component, 0xFFFF
// if none.
void DirectTranslator::EmitVector(const ParsedAluInstruction& in, Src* val,
                                  int* fold, bool* pw,
                                  const bool direct[4]) {
  const InstructionResult& vr = in.vector_and_constant_result;
  uint32_t used = vr.GetUsedResultComponents();
  for (int k = 0; k < 4; ++k) fold[k] = -1;
  // Destination VGPR for result component k (direct when allowed: result
  // component k is written to dest component k unswizzled).
  auto dest = [&](uint32_t k) -> uint16_t {
    if (direct[k]) return R(vr.storage_index, k);
    return Tmp();
  };
  auto last = [&]() { return int(prog_.insts.size() - 1); };
  Operand op[3];
  uint32_t nops = in.vector_operand_count;
  if (in.vector_opcode == VO::kCube) nops = 1;
  for (uint32_t i = 0; i < nops; ++i) op[i] = LoadOperand(in.vector_operands[i]);
  auto A = [&](int i, uint32_t c) {
    return Comp(op[i], in.vector_operands[i], c);
  };
  uint32_t identical = in.vector_operands[0].GetIdenticalComponents(
      in.vector_operands[1]);
  Src zero = Src::U(0), one = Src::F(1.0f);

  switch (in.vector_opcode) {
    case VO::kAdd:
      // AluAdd: OpFAdd (NoContraction) -> v_add_f32.
      for (uint32_t k = 0; k < 4; ++k) {
        if (!(used >> k & 1)) continue;
        uint16_t d = dest(k);
        b_.V2(Op::v_add_f32, d, A(0, k), A(1, k));
        val[k] = Src::V(d); fold[k] = last();
      }
      break;
    case VO::kMul:
    case VO::kMad:
      // AluMultiply + ZeroIfAnyOperandIsZero -> fmulz -> v_mul_legacy_f32;
      // identical operands keep OpFMul -> v_mul_f32. Mad: + AluAdd.
      for (uint32_t k = 0; k < 4; ++k) {
        if (!(used >> k & 1)) continue;
        uint16_t d = dest(k);
        b_.V2((identical >> k & 1) ? Op::v_mul_f32 : Op::v_mul_legacy_f32, d,
              A(0, k), A(1, k));
        if (in.vector_opcode == VO::kMad)
          b_.V2(Op::v_add_f32, d, Src::V(d), A(2, k));
        val[k] = Src::V(d); fold[k] = last();
      }
      break;
    case VO::kMax:
    case VO::kMin:
    case VO::kMaxA: {
      bool maxa = in.vector_opcode == VO::kMaxA;
      if (maxa) {
        // a0 = ConvertFToS(NClamp(Floor(w + 0.5), -256, 255)).
        uint16_t t = Tmp();
        b_.V2(Op::v_add_f32, t, A(0, 3), Src::F(0.5f));
        b_.V1(Op::v_floor_f32, t, Src::V(t));
        // NClamp -> v_med3_f32 255, -256, x (ACO operand order, probe maxa_rel)
        b_.V3(Op::v_med3_f32, t, Src::F(255.0f), Src::F(-256.0f), Src::V(t));
        b_.V1(Op::v_cvt_i32_f32, plan_.a0, Src::V(t));
      }
      // Select(a >= b / a < b, a, b) -> v_cmp + v_cndmask; identical
      // components are plain moves.
      for (uint32_t k = 0; k < 4; ++k) {
        if (!(used >> k & 1)) continue;
        if (identical >> k & 1) { val[k] = A(0, k); continue; }
        uint16_t m = STmp();
        b_.Cmp(in.vector_opcode == VO::kMin ? Op::v_cmp_lt_f32 : Op::v_cmp_ge_f32,
               m, A(0, k), A(1, k));
        uint16_t d = dest(k);
        b_.Cnd(d, A(1, k), A(0, k), m);
        --nstmp_;
        val[k] = Src::V(d);
      }
      break;
    }
    case VO::kSeq: case VO::kSgt: case VO::kSge: case VO::kSne: {
      Op c = in.vector_opcode == VO::kSeq ? Op::v_cmp_eq_f32
           : in.vector_opcode == VO::kSgt ? Op::v_cmp_gt_f32
           : in.vector_opcode == VO::kSge ? Op::v_cmp_ge_f32
                                          : Op::v_cmp_neq_f32;
      for (uint32_t k = 0; k < 4; ++k) {
        if (!(used >> k & 1)) continue;
        uint16_t m = STmp();
        b_.Cmp(c, m, A(0, k), A(1, k));
        uint16_t d = dest(k);
        b_.Cnd(d, zero, one, m);
        --nstmp_;
        val[k] = Src::V(d);
      }
      break;
    }
    case VO::kFrc: case VO::kTrunc: case VO::kFloor:
      for (uint32_t k = 0; k < 4; ++k) {
        if (!(used >> k & 1)) continue;
        uint16_t d = dest(k);
        // VS frc: Edge's RoundsTowardZero path emits x - Floor(x); NIR folds
        // it to ffract, so ACO emits v_fract_f32 in both stages.
        b_.V1(in.vector_opcode == VO::kFrc     ? Op::v_fract_f32
              : in.vector_opcode == VO::kTrunc ? Op::v_trunc_f32
                                               : Op::v_floor_f32,
              d, A(0, k));
        val[k] = Src::V(d); fold[k] = last();
      }
      break;
    case VO::kCndEq: case VO::kCndGe: case VO::kCndGt: {
      Op c = in.vector_opcode == VO::kCndEq ? Op::v_cmp_eq_f32
           : in.vector_opcode == VO::kCndGe ? Op::v_cmp_ge_f32
                                            : Op::v_cmp_gt_f32;
      for (uint32_t k = 0; k < 4; ++k) {
        if (!(used >> k & 1)) continue;
        uint16_t m = STmp();
        b_.Cmp(c, m, A(0, k), zero);
        uint16_t d = dest(k);
        b_.Cnd(d, A(2, k), A(1, k), m);
        --nstmp_;
        val[k] = Src::V(d);
      }
      break;
    }
    case VO::kDp4: case VO::kDp3: case VO::kDp2Add: {
      // Products in order (fmulz where the operands differ), summed left to
      // right with OpFAdd, dp2add adds src2.x last.
      uint32_t n = in.vector_opcode == VO::kDp4 ? 4
                 : in.vector_opcode == VO::kDp3 ? 3 : 2;
      bool all_direct = true;
      uint32_t first = 4;
      for (uint32_t k = 0; k < 4; ++k)
        if (used >> k & 1) { if (first == 4) first = k; all_direct &= direct[k]; }
      uint16_t acc = (first < 4 && direct[first]) ? R(vr.storage_index, first)
                                                  : Tmp();
      uint16_t prod = Tmp();
      for (uint32_t c = 0; c < n; ++c) {
        uint16_t d = c == 0 ? acc : prod;
        b_.V2((identical >> c & 1) ? Op::v_mul_f32 : Op::v_mul_legacy_f32, d,
              A(0, c), A(1, c));
        if (c) b_.V2(Op::v_add_f32, acc, Src::V(acc), Src::V(prod));
      }
      if (in.vector_opcode == VO::kDp2Add)
        b_.V2(Op::v_add_f32, acc, Src::V(acc), A(2, 0));
      int f = last();
      for (uint32_t k = 0; k < 4; ++k) { val[k] = Src::V(acc); fold[k] = f; }
      (void)all_direct;
      break;
    }
    case VO::kCube: {
      // Operand .z_xy: x = comp 2, y = comp 3 (src1 order in the operand),
      // z = comp 0 (Edge: operand[i] = vector[(i + 1) % 3] of 0b1101).
      Src x = A(0, 2), y = A(0, 3), z = A(0, 0);
      Src ax = x.Abs(), ay = y.Abs(), az = z.Abs();
      const InstructionOperand& o0 = in.vector_operands[0];
      if (o0.is_absolute_value && !o0.is_negated) { ax = x; ay = y; az = z; }
      uint16_t mz = STmp(), my = STmp(), t = STmp();
      // ma_z = |z| >= |x| && |z| >= |y|; ma_y = |y| >= |x|.
      b_.Cmp(Op::v_cmp_ge_f32, mz, az, ax);
      b_.Cmp(Op::v_cmp_ge_f32, t, az, ay);
      b_.MaskAnd(mz, Src::S(mz), Src::S(t));
      b_.Cmp(Op::v_cmp_ge_f32, my, ay, ax);
      // Per component: z case, y case, x case.
      // tc: z: -y, y: y<0 ? -z : z, x: -y
      // sc: z: z<0 ? -x : x, y: x, x: x<0 ? z : -z
      // ma: z, y, x (times 2)
      // id: z<0?5:4, y<0?3:2, x<0?1:0
      // Sign tests once each (ACO CSEs them; v_cmp_lt x, 0 == v_cmp_gt 0, x).
      uint16_t xn = 0xFFFF, yn = 0xFFFF, zn = 0xFFFF;
      auto neg_mask = [&](uint16_t& m, Src v) {
        if (m == 0xFFFF) { m = STmp(); b_.Cmp(Op::v_cmp_lt_f32, m, v, zero); }
        return m;
      };
      for (uint32_t k = 0; k < 4; ++k) {
        if (!(used >> k & 1)) continue;
        uint16_t d = dest(k);
        uint16_t vy = Tmp(), vx = Tmp();
        if (k == 0) {
          // tc: z major -y; y major y<0 ? -z : z; x major -y
          b_.Cnd(vy, z, z.Neg(), neg_mask(yn, y));
          b_.Cnd(d, y.Neg(), Src::V(vy), my);
          b_.Cnd(d, Src::V(d), y.Neg(), mz);
        } else if (k == 1) {
          // sc: z major z<0 ? -x : x; y major x; x major x<0 ? z : -z
          b_.Cnd(vx, z.Neg(), z, neg_mask(xn, x));
          b_.Cnd(vy, Src::V(vx), x, my);
          b_.Cnd(d, x, x.Neg(), neg_mask(zn, z));
          b_.Cnd(d, Src::V(vy), Src::V(d), mz);
        } else if (k == 2) {
          b_.Cnd(vy, x, y, my);
          b_.Cnd(d, Src::V(vy), z, mz);
          b_.V2(Op::v_mul_f32, d, Src::F(2.0f), Src::V(d));
          fold[k] = last();
        } else {
          b_.Cnd(vx, zero, one, neg_mask(xn, x));
          b_.Cnd(vy, Src::F(2.0f), Src::FBits(0x40400000u), neg_mask(yn, y));
          b_.Cnd(vy, Src::V(vx), Src::V(vy), my);
          b_.Cnd(d, Src::F(4.0f), Src::FBits(0x40A00000u), neg_mask(zn, z));
          b_.Cnd(d, Src::V(vy), Src::V(d), mz);
        }
        val[k] = Src::V(d);
      }
      break;
    }    case VO::kMax4: {
      // NMax chain over the distinct swizzled components in xyzw order
      // (FIXME in Edge: NMax) -> v_max_f32.
      uint32_t comps = 0;
      for (uint32_t i = 0; i < 4; ++i)
        comps |= 1u << (uint32_t(in.vector_operands[0].GetComponent(i)) & 3);
      // ACO merges the first three into v_max3_f32 (probe ps/vs.max4).
      uint16_t d = dest(0);
      Src cs[4];
      int nc = 0;
      for (uint32_t c = 0; c < 4; ++c) {
        if (!(comps >> c & 1)) continue;
        Src s = op[0].c[c];
        if (in.vector_operands[0].is_absolute_value) s.abs = true;
        if (in.vector_operands[0].is_negated) s.neg = !s.neg;
        cs[nc++] = s;
      }
      if (nc == 1) b_.Mov(d, cs[0]);
      else if (nc == 2) b_.V2(Op::v_max_f32, d, cs[0], cs[1]);
      else {
        b_.V3(Op::v_max3_f32, d, cs[0], cs[1], cs[2]);
        if (nc == 4) b_.V2(Op::v_max_f32, d, Src::V(d), cs[3]);
      }
      int f = last();
      for (uint32_t k = 0; k < 4; ++k) { val[k] = Src::V(d); fold[k] = f; }
      break;
    }
    case VO::kSetpEqPush: case VO::kSetpNePush: case VO::kSetpGtPush:
    case VO::kSetpGePush: {
      Op c = in.vector_opcode == VO::kSetpEqPush ? Op::v_cmp_eq_f32
           : in.vector_opcode == VO::kSetpNePush ? Op::v_cmp_neq_f32
           : in.vector_opcode == VO::kSetpGtPush ? Op::v_cmp_gt_f32
                                                 : Op::v_cmp_ge_f32;
      // p0 = src0.w == 0 && src1.w op 0
      uint16_t m1 = STmp(), m2 = STmp();
      b_.Cmp(Op::v_cmp_eq_f32, m1, A(0, 3), zero);
      b_.Cmp(c, m2, A(1, 3), zero);
      b_.MaskAnd(m1, Src::S(m1), Src::S(m2));
      WritePredicateMask(m1);
      *pw = true;
      if (used) {
        // ((src0.x == 0 && src1.x op 0) ? -1 : src0.x) + 1
        b_.Cmp(Op::v_cmp_eq_f32, m1, A(0, 0), zero);
        b_.Cmp(c, m2, A(1, 0), zero);
        b_.MaskAnd(m1, Src::S(m1), Src::S(m2));
        uint16_t d = dest(0);
        b_.Cnd(d, A(0, 0), Src::F(-1.0f), m1);
        b_.V2(Op::v_add_f32, d, Src::V(d), one);
        int f = last();
        for (uint32_t k = 0; k < 4; ++k) { val[k] = Src::V(d); fold[k] = f; }
      }
      break;
    }
    case VO::kKillEq: case VO::kKillGt: case VO::kKillGe: case VO::kKillNe: {
      Op c = in.vector_opcode == VO::kKillEq ? Op::v_cmp_eq_f32
           : in.vector_opcode == VO::kKillGt ? Op::v_cmp_gt_f32
           : in.vector_opcode == VO::kKillGe ? Op::v_cmp_ge_f32
                                             : Op::v_cmp_neq_f32;
      uint16_t m = STmp(), t = STmp();
      for (uint32_t k = 0; k < 4; ++k) {
        b_.Cmp(c, k ? t : m, A(0, k), A(1, k));
        if (k) b_.MaskOr(m, Src::S(m), Src::S(t));
      }
      uint16_t d = dest(0);
      b_.Cnd(d, zero, one, m);
      Kill(m);
      for (uint32_t k = 0; k < 4; ++k) val[k] = Src::V(d);
      break;
    }
    case VO::kDst: {
      // (1, src0.y * src1.y (fmulz unless identical), src0.z, src1.w)
      if (used & 1) val[0] = one;
      if (used & 2) {
        uint16_t d = dest(1);
        b_.V2((identical >> 1 & 1) ? Op::v_mul_f32 : Op::v_mul_legacy_f32, d,
              A(0, 1), A(1, 1));
        val[1] = Src::V(d); fold[1] = last();
      }
      if (used & 4) val[2] = A(0, 2);
      if (used & 8) val[3] = A(1, 3);
      break;
    }
    default:
      Fail("unknown vector op");
      break;
  }
}

// Scalar op into `into` (a VGPR) - returns the value.
Src DirectTranslator::EmitScalar(const ParsedAluInstruction& in, uint16_t into,
                                 bool* pw, int* fold) {
  *fold = -1;
  Operand op[2];
  for (uint32_t i = 0; i < in.scalar_operand_count; ++i)
    op[i] = LoadOperand(in.scalar_operands[i]);
  const InstructionOperand& o0 = in.scalar_operands[0];
  auto Bc = [&](int i, uint32_t c) {
    return Comp(op[i], in.scalar_operands[i], c);
  };
  // GetOperandScalarXY: a = .x, b = .y (the same value when the swizzle
  // components are equal).
  bool ab_same = in.scalar_operand_count &&
                 o0.GetComponent(0) == o0.GetComponent(1);
  Src zero = Src::U(0), one = Src::F(1.0f);
  Src ps = Src::V(plan_.ps);
  uint16_t d = into;
  auto last = [&]() { return int(prog_.insts.size() - 1); };
  bool rs = current_shader().IsAluScalarResultRoundingSensitive(
      current_instruction_address());
  switch (in.scalar_opcode) {
    case SO::kAdds:
      b_.V2(Op::v_add_f32, d, Bc(0, 0), ab_same ? Bc(0, 0) : Bc(0, 1));
      *fold = last();
      return Src::V(d);
    case SO::kSubs:
      b_.V2(Op::v_sub_f32, d, Bc(0, 0), ab_same ? Bc(0, 0) : Bc(0, 1));
      return Src::V(d);
    case SO::kAddsPrev:
      b_.V2(Op::v_add_f32, d, Bc(0, 0), ps);
      return Src::V(d);
    case SO::kSubsPrev:
      b_.V2(Op::v_sub_f32, d, Bc(0, 0), ps);
      return Src::V(d);
    case SO::kMuls:
      b_.V2(ab_same ? Op::v_mul_f32 : Op::v_mul_legacy_f32, d, Bc(0, 0),
            Bc(0, 1));
      return Src::V(d);
    case SO::kMulsPrev:
      b_.V2(Op::v_mul_legacy_f32, d, Bc(0, 0), ps);
      return Src::V(d);
    case SO::kMulsPrev2: {
      // ps != -FLT_MAX && -|ps| >= -FLT_MAX && -|b| >= -FLT_MAX && b > 0
      //   ? fmulz(a, ps) : -FLT_MAX
      Src b = Bc(0, 1);
      Src a = (o0.GetComponent(0) != o0.GetComponent(1)) ? Bc(0, 0) : b;
      uint16_t m = STmp(), t = STmp();
      Src nmax = Src::FBits(kFltMaxNeg);
      b_.Cmp(Op::v_cmp_neq_f32, m, ps, nmax);
      b_.Cmp(Op::v_cmp_ge_f32, t, ps.Abs().Neg(), nmax);
      b_.MaskAnd(m, Src::S(m), Src::S(t));
      Src bn = b;
      bn.abs = true; bn.neg = true;
      b_.Cmp(Op::v_cmp_ge_f32, t, bn, nmax);
      b_.MaskAnd(m, Src::S(m), Src::S(t));
      b_.Cmp(Op::v_cmp_gt_f32, t, b, zero);
      b_.MaskAnd(m, Src::S(m), Src::S(t));
      uint16_t p = Tmp();
      b_.V2(Op::v_mul_legacy_f32, p, a, ps);
      b_.Cnd(d, nmax, Src::V(p), m);
      return Src::V(d);
    }
    case SO::kMaxs: case SO::kMins: case SO::kMaxAs: case SO::kMaxAsf: {
      Src a = Bc(0, 0), b = ab_same ? a : Bc(0, 1);
      if (in.scalar_opcode == SO::kMaxAs || in.scalar_opcode == SO::kMaxAsf) {
        uint16_t t = Tmp();
        if (in.scalar_opcode == SO::kMaxAs) {
          b_.V2(Op::v_add_f32, t, a, Src::F(0.5f));
          b_.V1(Op::v_floor_f32, t, Src::V(t));
        } else {
          b_.V1(Op::v_floor_f32, t, a);
        }
        b_.V3(Op::v_med3_f32, t, Src::F(255.0f), zero, Src::V(t));
        b_.V1(Op::v_cvt_i32_f32, plan_.a0, Src::V(t));
      }
      if (ab_same) return a;
      uint16_t m = STmp();
      b_.Cmp(in.scalar_opcode == SO::kMins ? Op::v_cmp_lt_f32 : Op::v_cmp_ge_f32,
             m, a, b);
      b_.Cnd(d, b, a, m);
      return Src::V(d);
    }
    case SO::kSeqs: case SO::kSgts: case SO::kSges: case SO::kSnes: {
      Op c = in.scalar_opcode == SO::kSeqs ? Op::v_cmp_eq_f32
           : in.scalar_opcode == SO::kSgts ? Op::v_cmp_gt_f32
           : in.scalar_opcode == SO::kSges ? Op::v_cmp_ge_f32
                                           : Op::v_cmp_neq_f32;
      uint16_t m = STmp();
      b_.Cmp(c, m, Bc(0, 0), zero);
      b_.Cnd(d, zero, one, m);
      return Src::V(d);
    }
    case SO::kFrcs:
      // VS (RoundsTowardZero): Edge emits x - Floor(x); NIR folds it to
      // ffract -> v_fract_f32 as in the pixel shader (probe vs.frcs).
      b_.V1(Op::v_fract_f32, d, Bc(0, 0));
      return Src::V(d);
    case SO::kTruncs: b_.V1(Op::v_trunc_f32, d, Bc(0, 0)); return Src::V(d);
    case SO::kFloors: b_.V1(Op::v_floor_f32, d, Bc(0, 0)); return Src::V(d);
    case SO::kSin: case SO::kCos: {
      // fsin/fcos: v_mul_f32 1/(2 pi) (inline constant), v_sin/v_cos.
      uint16_t t = Tmp();
      b_.V2(Op::v_mul_f32, t, Src::Code(reg::kInvPi2), Bc(0, 0));
      b_.V1(in.scalar_opcode == SO::kSin ? Op::v_sin_f32 : Op::v_cos_f32, d,
            Src::V(t));
      return Src::V(d);
    }
    case SO::kExp: case SO::kLog: case SO::kSqrt: case SO::kRsq:
    case SO::kRcp: case SO::kLogc: case SO::kRcpc: case SO::kRcpf:
    case SO::kRsqc: case SO::kRsqf: {
      int e;  // ScalarEstimateOp: 0 rcp 1 rsq 2 sqrt 3 exp 4 log
      switch (in.scalar_opcode) {
        case SO::kRcp: case SO::kRcpc: case SO::kRcpf: e = 0; break;
        case SO::kRsq: case SO::kRsqc: case SO::kRsqf: e = 1; break;
        case SO::kSqrt: e = 2; break;
        case SO::kExp: e = 3; break;
        default: e = 4; break;
      }
      Src x = Bc(0, 0);
      Src r;
      uint16_t t2 = Tmp();
      uint16_t m = STmp();
      if (rs) {
        r = ScalarEstimate(e, x);
      } else {
        static const Op kHw[5] = {Op::v_rcp_f32, Op::v_rsq_f32, Op::v_sqrt_f32,
                                  Op::v_exp_f32, Op::v_log_f32};
        uint16_t t = (in.scalar_opcode == SO::kExp || in.scalar_opcode == SO::kLog ||
                      in.scalar_opcode == SO::kSqrt || in.scalar_opcode == SO::kRsq ||
                      in.scalar_opcode == SO::kRcp) ? d : t2;
        b_.V1(kHw[e], t, x);
        r = Src::V(t);
      }
      switch (in.scalar_opcode) {
        case SO::kLogc:
          b_.Cmp(Op::v_cmp_eq_f32, m, r, Src::FBits(kNegInf));
          b_.Cnd(d, r, Src::FBits(kFltMaxNeg), m);
          return Src::V(d);
        case SO::kRcpc: case SO::kRsqc: {
          uint16_t t = t2;
          b_.Cmp(Op::v_cmp_eq_f32, m, r, Src::FBits(kNegInf));
          b_.Cnd(t, r, Src::FBits(kFltMaxNeg), m);
          b_.Cmp(Op::v_cmp_eq_f32, m, Src::V(t), Src::FBits(kInf));
          b_.Cnd(d, Src::V(t), Src::FBits(kFltMax), m);
          return Src::V(d);
        }
        case SO::kRcpf: case SO::kRsqf: {
          uint16_t t = t2;
          b_.Cmp(Op::v_cmp_eq_f32, m, r, Src::FBits(kInf));
          b_.Cnd(t, r, zero, m);
          b_.Cmp(Op::v_cmp_eq_f32, m, Src::V(t), Src::FBits(kNegInf));
          b_.Cnd(d, Src::V(t), Src::U(0x80000000u), m);
          return Src::V(d);
        }
        default:
          if (!(r.IsVgpr() && r.reg == reg::V(d))) b_.Mov(d, r);
          return Src::V(d);
      }
    }
    case SO::kSetpEq: case SO::kSetpNe: case SO::kSetpGt: case SO::kSetpGe: {
      Op c = in.scalar_opcode == SO::kSetpEq ? Op::v_cmp_eq_f32
           : in.scalar_opcode == SO::kSetpNe ? Op::v_cmp_neq_f32
           : in.scalar_opcode == SO::kSetpGt ? Op::v_cmp_gt_f32
                                             : Op::v_cmp_ge_f32;
      uint16_t m = STmp();
      b_.Cmp(c, m, Bc(0, 0), zero);
      WritePredicateMask(m);
      *pw = true;
      b_.Cnd(d, one, zero, m);
      return Src::V(d);
    }
    case SO::kSetpInv: {
      // p0 = a == 1; r = p0 ? 0 : (a == 0 ? 1 : a)
      Src a = Bc(0, 0);
      uint16_t m = STmp(), t = Tmp();
      b_.Cmp(Op::v_cmp_eq_f32, m, a, zero);
      b_.Cnd(t, a, one, m);
      b_.Cmp(Op::v_cmp_eq_f32, m, a, one);
      WritePredicateMask(m);
      *pw = true;
      b_.Cnd(d, Src::V(t), zero, m);
      return Src::V(d);
    }
    case SO::kSetpPop: {
      // t = a - 1; p0 = t <= 0; r = p0 ? 0 : t
      uint16_t t = Tmp(), m = STmp();
      b_.V2(Op::v_sub_f32, t, Bc(0, 0), one);
      b_.Cmp(Op::v_cmp_le_f32, m, Src::V(t), zero);
      WritePredicateMask(m);
      *pw = true;
      b_.Cnd(d, Src::V(t), zero, m);
      return Src::V(d);
    }
    case SO::kSetpClr: {
      // p0 = false (all active lanes); r = FLT_MAX. Edge stores the
      // predicate but does not flag predicate_written.
      uint16_t m = STmp();
      b_.MaskMov(m, Src::U(0));
      bool saved = exec_pred_written_;
      WritePredicateMask(m);
      exec_pred_written_ = saved;
      b_.Mov(d, Src::FBits(kFltMax));
      return Src::V(d);
    }
    case SO::kSetpRstr: {
      Src a = Bc(0, 0);
      uint16_t m = STmp();
      b_.Cmp(Op::v_cmp_eq_f32, m, a, zero);
      WritePredicateMask(m);
      *pw = true;
      b_.Cnd(d, a, zero, m);
      return Src::V(d);
    }
    case SO::kKillsEq: case SO::kKillsGt: case SO::kKillsGe: case SO::kKillsNe:
    case SO::kKillsOne: {
      Op c = in.scalar_opcode == SO::kKillsEq ? Op::v_cmp_eq_f32
           : in.scalar_opcode == SO::kKillsGt ? Op::v_cmp_gt_f32
           : in.scalar_opcode == SO::kKillsGe ? Op::v_cmp_ge_f32
           : in.scalar_opcode == SO::kKillsNe ? Op::v_cmp_neq_f32
                                              : Op::v_cmp_eq_f32;
      uint16_t m = STmp();
      b_.Cmp(c, m, Bc(0, 0), in.scalar_opcode == SO::kKillsOne ? one : zero);
      b_.Cnd(d, zero, one, m);
      Kill(m);
      return Src::V(d);
    }
    case SO::kMulsc0: case SO::kMulsc1: {
      bool same = in.scalar_operands[0].GetIdenticalComponents(
                      in.scalar_operands[1]) & 1;
      b_.V2(same ? Op::v_mul_f32 : Op::v_mul_legacy_f32, d, Bc(0, 0), Bc(1, 0));
      return Src::V(d);
    }
    case SO::kAddsc0: case SO::kAddsc1:
      b_.V2(Op::v_add_f32, d, Bc(0, 0), Bc(1, 0));
      return Src::V(d);
    case SO::kSubsc0: case SO::kSubsc1:
      b_.V2(Op::v_sub_f32, d, Bc(0, 0), Bc(1, 0));
      return Src::V(d);
    case SO::kRetainPrev:
      return ps;
    default:
      Fail("unknown scalar op");
      return ps;
  }
}

// Edge's ScalarEstimate (rounding-sensitive rcp/rsq/sqrt/exp/log): the
// console's bit-exact estimate, integer ops only - any exact integer
// implementation gives the same bits. The per-segment coefficients are
// constant data after the code, read with a per-lane buffer load through a
// descriptor built from s_getpc_b64 (ACO's p_constaddr route).
// The ~60-op sequence is built on virtual registers and then mapped onto
// the free work VGPRs / scalar temps by a linear scan (last-use frees).
namespace {
constexpr uint16_t kVirt = 0x400;   // virtual VGPR codes: kVirt + id
struct EstNode {
  Op op;
  int16_t dst;      // virtual VGPR or mask id
  int16_t mask;     // cndmask: virtual mask id
  uint8_t n;
  Src s[3];
};
}  // namespace

Src DirectTranslator::ScalarEstimate(int e, Src x) {
  static const xenos::ScalarEstimate* kEst[5] = {
      &xenos::kRcpEstimate, &xenos::kRsqEstimate, &xenos::kSqrtEstimate,
      &xenos::kExpEstimate, &xenos::kLogEstimate};
  const xenos::ScalarEstimate& est = *kEst[e];
  if (est_table_offset_[e] < 0) {
    est_table_offset_[e] = int32_t(const_data_.size());
    for (uint32_t s = 0; s < 32; ++s)
      for (uint32_t c = 0; c < 4; ++c)
        const_data_.push_back(est.coefficients[s][c]);
  }
  // Descriptor: s_getpc_b64 q; s_add_u32 q, q, lit; s_addc_u32 q+1, q+1, 0;
  // q+1 &= 0xFFFF (stride 0); q+2 = 512 bytes; q+3 = raw format.
  uint16_t q = plan_.est_desc;
  getpc_fixups_.push_back({prog_.insts.size(), est_table_offset_[e]});
  {
    Inst& g = b_.Emit(Op::s_getpc_b64);
    g.dst = q;
    g.nsrc = 0;
    g.aux = 0x6E70;  // tag: constant-data address fixup follows
  }
  b_.S2(Op::s_add_u32, q, Src::S(q), Src::U(0x12345678u));  // patched
  b_.S2(Op::s_addc_u32, uint16_t(q + 1), Src::S(uint16_t(q + 1)), Src::U(0));
  b_.S2(Op::s_and_b32, uint16_t(q + 1), Src::S(uint16_t(q + 1)),
        Src::U(0xFFFFu));
  b_.S1(Op::s_mov_b32, uint16_t(q + 2), Src::U(512));
  b_.S1(Op::s_mov_b32, uint16_t(q + 3), Src::U(kRawBufDword3));

  // ---- build on virtual registers
  EstNode* nodes = arena_.New<EstNode>(160);
  int nn = 0;
  int nv = 0, nm = 0;
  auto V = [](int id) { Src s; s.reg = uint16_t(kVirt + id); return s; };
  auto U = [](uint32_t v) { return Src::U(v); };
  auto node = [&](Op op, Src a, Src b = Src(), Src c = Src(), int n = 2) {
    EstNode& d = nodes[nn++];
    d.op = op; d.n = uint8_t(n); d.s[0] = a; d.s[1] = b; d.s[2] = c;
    d.dst = int16_t(nv++);
    d.mask = -1;
    return V(d.dst);
  };
  auto shr = [&](Src a, uint32_t s) { return node(Op::v_lshrrev_b32, U(s), a); };
  auto shl = [&](Src a, uint32_t s) { return node(Op::v_lshlrev_b32, U(s), a); };
  auto andc = [&](Src a, uint32_t m) { return node(Op::v_and_b32, U(m), a); };
  auto orr = [&](Src a, Src b) { return node(Op::v_or_b32, a, b); };
  auto xorc = [&](Src a, uint32_t m) { return node(Op::v_xor_b32, U(m), a); };
  auto add = [&](Src a, Src b) { return node(Op::v_add_nc_u32, a, b); };
  auto sub = [&](Src a, Src b) { return node(Op::v_sub_nc_u32, a, b); };
  auto mul = [&](Src a, Src b) { return node(Op::v_mul_lo_u32, a, b, Src(), 2); };
  auto umin = [&](Src a, Src b) { return node(Op::v_min_u32, a, b); };
  auto umax = [&](Src a, Src b) { return node(Op::v_max_u32, a, b); };
  auto lshrv = [&](Src amount, Src a) { return node(Op::v_lshrrev_b32, amount, a); };
  auto lshlv = [&](Src amount, Src a) { return node(Op::v_lshlrev_b32, amount, a); };
  auto cmp = [&](Op c, Src a, Src b) {
    EstNode& d = nodes[nn++];
    d.op = c; d.n = 2; d.s[0] = a; d.s[1] = b;
    d.dst = int16_t(nm++);
    d.mask = -2;  // marks a compare (dst is a mask id)
    return int(d.dst);
  };
  auto sel = [&](int m, Src t, Src f) {
    EstNode& d = nodes[nn++];
    d.op = Op::v_cndmask_b32; d.n = 2; d.s[0] = f; d.s[1] = t;
    d.dst = int16_t(nv++);
    d.mask = int16_t(m);
    return V(d.dst);
  };
  auto round_to_odd_1 = [&](Src a) { return orr(shr(a, 1), andc(a, 1)); };
  auto shift_right_sticky = [&](Src a, uint32_t s) {
    return orr(shl(shr(a, s), 1), umin(andc(a, (1u << s) - 1), U(1)));
  };
  auto split_linear = [&](Src c1, Src off, uint32_t low, uint32_t s) {
    Src hi = mul(c1, shr(off, low));
    Src lo = shr(mul(c1, andc(off, (1u << low) - 1)), low);
    return shr(add(hi, lo), s);
  };

  // Input bits with the operand modifiers applied (FAbs / FNegate as bit
  // operations: same bits as ACO's folded modifiers).
  Src bits;
  {
    Src s = x;
    s.neg = s.abs = false;
    bits = node(Op::v_mov_b32, s, Src(), Src(), 1);
    if (x.abs) bits = andc(bits, 0x7FFFFFFFu);
    if (x.neg) bits = xorc(bits, 0x80000000u);
  }
  Src sign = andc(bits, 0x80000000u);
  int is_neg = cmp(Op::v_cmp_ne_u32, sign, U(0));
  Src exponent = andc(shr(bits, 23), 0xFF);
  int is_e0 = cmp(Op::v_cmp_eq_u32, exponent, U(0));
  int is_e255 = cmp(Op::v_cmp_eq_u32, exponent, U(0xFF));
  Src segment, offset, exp_int, exp_frac;
  switch (e) {
    case 0: case 4:
      segment = andc(shr(bits, 18), 0x1F);
      offset = andc(bits, 0x3FFFF);
      break;
    case 1: case 2:
      segment = xorc(andc(shr(bits, 19), 0x1F), 0x10);
      offset = andc(bits, 0x7FFFF);
      break;
    default: {
      Src signif = orr(andc(bits, 0x7FFFFF), U(0x800000));
      Src sr = node(Op::v_med3_u32, sub(U(127), umin(exponent, U(127))), U(0),
                    U(24), 3);
      Src sl = umin(sub(umax(exponent, U(127)), U(127)), U(7));
      Src fixed = lshlv(sl, lshrv(sr, signif));
      exp_int = shr(fixed, 23);
      exp_frac = andc(fixed, 0x7FFFFF);
      Src mi = sel(is_neg, xorc(exp_frac, 0x7FFFFF), exp_frac);
      segment = shr(mi, 18);
      offset = andc(mi, 0x3FFFF);
      break;
    }
  }
  // Coefficient load (fixed quad) - marker node with op buffer_load_dwordx4.
  uint16_t co = Tmp();
  Tmp(); Tmp(); Tmp();
  Src caddr = shl(segment, 4);
  {
    EstNode& d = nodes[nn++];
    d.op = Op::buffer_load_dwordx4; d.n = 1; d.s[0] = caddr;
    d.dst = -1; d.mask = -1;
  }
  Src C0 = Src::V(co), C1 = Src::V(uint16_t(co + 1)),
      C2 = Src::V(uint16_t(co + 2)), C3 = Src::V(uint16_t(co + 3));
  Src sq_in = shift_right_sticky(offset, est.square_input_shift);
  Src square = round_to_odd_1(shr(mul(sq_in, sq_in), est.square_shift));
  Src square_coarse = shl(round_to_odd_1(shr(square, est.square_coarse_shift)),
                          est.square_coarse_shift + 1);
  Src cubic = mul(C3, shift_right_sticky(offset, est.block_shift));
  if (est.cubic_rounds_up) cubic = add(cubic, U((1u << est.cubic_shift) - 1));
  cubic = round_to_odd_1(shr(cubic, est.cubic_shift));
  Src quadratic = mul(C2, square);
  Src cubic_term = mul(cubic, square_coarse);
  Src result;
  switch (e) {
    case 0: case 1: {
      uint32_t ob = e == 0 ? 18 : 19;
      Src higher = add(C0, shr(sub(quadratic, cubic_term), ob - 3));
      Src mant = shr(sub(higher, add(split_linear(C1, offset, 12, ob - 12), U(1))), 1);
      if (e == 1) {
        result = add(shl(sub(U(189), shr(add(exponent, U(1)), 1)), 23), mant);
        result = sel(is_e255, U(0), result);
        result = sel(is_neg, U(0xFFC00000u), result);
      } else {
        Src mag = add(shl(sub(U(252), exponent), 23), mant);
        int ge = cmp(Op::v_cmp_ge_i32, mag, U(1u << 23));
        result = sel(ge, orr(sign, mag), U(0));
        result = sel(is_e255, sign, result);
      }
      result = sel(is_e0, orr(sign, U(0x7F800000u)), result);
      break;
    }
    case 2: {
      Src higher = sub(C0, shr(add(sub(quadratic, cubic_term), U(0x7FFF)), 15));
      Src mant = andc(shr(add(split_linear(C1, offset, 12, 6), higher), 2), 0x7FFFFF);
      result = orr(shl(shr(add(exponent, U(127)), 1), 23), mant);
      result = sel(is_e255, bits, result);
      result = sel(is_neg, U(0xFFC00000u), result);
      result = sel(is_e0, sign, result);
      break;
    }
    case 3: {
      Src higher = add(C0, shr(add(quadratic, cubic_term), 14));
      Src llow = add(mul(C1, andc(offset, 0x1FF)), shl(andc(higher, 3), 17));
      Src lhigh = add(mul(C1, shr(offset, 9)), shr(llow, 9));
      Src mant = andc(add(shr(higher, 2), shr(lhigh, 10)), 0x7FFFFF);
      Src positive = orr(shl(add(exp_int, U(127)), 23), mant);
      int ge126 = cmp(Op::v_cmp_ge_u32, exp_int, U(126));
      Src negative = sel(ge126, U(0), orr(shl(sub(U(126), exp_int), 23), mant));
      int lt127 = cmp(Op::v_cmp_lt_u32, exp_int, U(127));
      Src neg_exact = sel(lt127, shl(sub(U(127), exp_int), 23), U(0));
      int fz = cmp(Op::v_cmp_eq_u32, exp_frac, U(0));
      result = sel(is_neg, sel(fz, neg_exact, negative), positive);
      int big = cmp(Op::v_cmp_ge_u32, exponent, U(127 + 7));
      result = sel(big, sel(is_neg, U(0), U(0x7F800000u)), result);
      result = sel(is_e0, U(0x3F800000u), result);
      break;
    }
    default: {
      Src mlog = sub(add(C0, split_linear(C1, offset, 9, 8)),
                     shr(add(sub(quadratic, cubic_term), U(0x7FFF)), 15));
      int below = cmp(Op::v_cmp_lt_u32, exponent, U(127));
      Src mag = sel(below, orr(shl(sub(U(126), exponent), 25), xorc(mlog, 0x1FFFFFF)),
                    orr(shl(sub(exponent, U(127)), 25), mlog));
      // msb = min(FindUMsb(mag), 31) = min(31 - ffbh(mag), 31), ffbh(0) = ~0
      Src fb = node(Op::v_ffbh_u32, mag, Src(), Src(), 1);
      Src msb = umin(sub(U(31), fb), U(31));
      Src signif = lshlv(sub(U(23), umin(msb, U(23))),
                         lshrv(sub(umax(msb, U(23)), U(23)), mag));
      result = orr(sel(below, U(0x80000000u), U(0)),
                   orr(shl(add(msb, U(102)), 23), andc(signif, 0x7FFFFF)));
      int mz = cmp(Op::v_cmp_eq_u32, mag, U(0));
      result = sel(mz, U(0), result);
      result = sel(is_e255, bits, result);
      result = sel(is_neg, U(0xFFC00000u), result);
      result = sel(is_e0, U(0xFF800000u), result);
      break;
    }
  }
  int nan = cmp(Op::v_cmp_gt_u32, andc(bits, 0x7FFFFFFFu), U(0x7F800000u));
  result = sel(nan, bits, result);

  // ---- liveness: last use of each virtual VGPR / mask
  int16_t* vlast = arena_.New<int16_t>(size_t(nv) + 1);
  int16_t* mlast = arena_.New<int16_t>(size_t(nm) + 1);
  for (int i = 0; i < nv; ++i) vlast[i] = -1;
  for (int i = 0; i < nm; ++i) mlast[i] = -1;
  for (int i = 0; i < nn; ++i) {
    for (int k = 0; k < nodes[i].n; ++k)
      if (nodes[i].s[k].reg >= kVirt) vlast[nodes[i].s[k].reg - kVirt] = int16_t(i);
    if (nodes[i].op == Op::v_cndmask_b32 && nodes[i].mask >= 0)
      mlast[nodes[i].mask] = int16_t(i);
  }
  int res_id = result.reg - kVirt;
  vlast[res_id] = int16_t(nn);  // the result lives on
  // pools
  uint16_t vfree[96];
  int nvf = 0;
  // keep 4 work VGPRs for the caller (saturate / store copies after this)
  while (ntmp_ + 4 < uint32_t(RegPlan::kTmpVgprs) && nvf < 96)
    vfree[nvf++] = uint16_t(plan_.tmp + ntmp_++);
  uint16_t mfree[17];
  int nmf = 0;
  uint32_t mw = abi_.wave64 ? 2 : 1;
  while ((nstmp_ + 1) * mw <= 16 && nmf < 15) mfree[nmf++] = uint16_t(plan_.stmp + mw * nstmp_++);
  // the integer compares need masks in SGPRs: VCC is also free here
  mfree[nmf++] = reg::kVccLo;
  uint16_t* vphys = arena_.New<uint16_t>(size_t(nv) + 1);
  uint16_t* mphys = arena_.New<uint16_t>(size_t(nm) + 1);
  auto map = [&](Src s) {
    if (s.reg >= kVirt) {
      Src r = Src::V(vphys[s.reg - kVirt]);
      r.neg = s.neg; r.abs = s.abs;
      return r;
    }
    return s;
  };
  for (int i = 0; i < nn; ++i) {
    EstNode& d = nodes[i];
    Src s[3];
    for (int k = 0; k < d.n; ++k) s[k] = map(d.s[k]);
    // free sources whose last use is this node (before allocating dst, so
    // the destination may reuse a source register)
    for (int k = 0; k < d.n; ++k)
      if (d.s[k].reg >= kVirt && vlast[d.s[k].reg - kVirt] == i) {
        int id = d.s[k].reg - kVirt;
        bool dup = false;
        for (int j = 0; j < k; ++j) dup |= d.s[j].reg == d.s[k].reg;
        if (!dup) vfree[nvf++] = vphys[id];
      }
    uint16_t cnd_mask = 0;
    if (d.op == Op::v_cndmask_b32) {
      cnd_mask = mphys[d.mask];
      if (mlast[d.mask] == i) mfree[nmf++] = cnd_mask;
    }
    if (d.op == Op::buffer_load_dwordx4) {
      b_.Mubuf(Op::buffer_load_dwordx4, co, uint16_t(s[0].reg - reg::kVgpr0),
               q, 0, kBufOffen);
      continue;
    }
    if (d.mask == -2) {
      if (!nmf) { Fail("estimate: out of masks"); return Src::V(co); }
      uint16_t m = mfree[--nmf];
      mphys[d.dst] = m;
      b_.Cmp(d.op, m, s[0], s[1]);
      if (mlast[d.dst] < 0) mfree[nmf++] = m;
      continue;
    }
    if (!nvf) { Fail("estimate: out of VGPRs"); return Src::V(co); }
    uint16_t v = vfree[--nvf];
    vphys[d.dst] = v;
    if (d.op == Op::v_cndmask_b32) b_.Cnd(v, s[0], s[1], cnd_mask);
    else if (d.n == 1) b_.V1(d.op, v, s[0]);
    else if (d.n == 2) b_.V2(d.op, v, s[0], s[1]);
    else b_.V3(d.op, v, s[0], s[1], s[2]);
    if (vlast[d.dst] < 0) vfree[nvf++] = v;  // dead value
  }
  return Src::V(vphys[res_id]);
}

}  // namespace dt
