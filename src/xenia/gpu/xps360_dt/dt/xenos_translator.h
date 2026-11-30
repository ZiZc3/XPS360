// XPS360 Direct translator - Xenos ucode (Edge's parsed instructions) to
// gfx10.3 machine code. One pass, fixed register map, ACO's instruction
// choice for every SPIR-V construct Edge's SpirvShaderTranslator emits.
//
// Scope of this version (work packages W1 + W2):
//  - every vector and scalar ALU operation, co-issue, instruction and exec
//    predication, a0 / aL relative operands, saturate, export staging;
//  - control flow: unconditional / bool-conditional / predicated execs,
//    exec_end, bool / unconditional jumps. Loops, calls and predicated
//    jumps (W3) are only "linearized" for the host check (see Options);
//  - fetches (W4/W5) and the VS/PS tails (W6) are NOT translated: with
//    Options::test_mode each fetch reads a stand-in value from a test buffer
//    so the ALU parts of real shaders can be checked.
//
// Thread safety: no global state; one translator object per worker thread.
#pragma once
#include <cstdint>
#include <vector>

#include "xenia/gpu/xps360_dt/dt/abi.h"
#include "xenia/gpu/xps360_dt/dt/arena.h"
#include "xenia/gpu/xps360_dt/dt/builder.h"
#include "xenia/gpu/xps360_dt/dt/ir.h"
#include "xenia/gpu/xps360_dt/dtf/fetch_emit.h"
#include "xenia/gpu/xps360_dt/dtm/mx_emit.h"
#include "xenia/gpu/shader_translator.h"

namespace dt {

// [dt-k] System-constant flag bits of a wide-line draw (the free bits 29 / 30
// of SystemConstants::flags; xenia/gpu/xps360_dtk_lines.h has the same):
// line strip (segment i = vertices i, i + 1), line loop (as a strip, the last
// segment back to vertex 0); neither = line list (vertices 2i, 2i + 1).
constexpr uint32_t kLineFlagStripShift = 29;
constexpr uint32_t kLineFlagLoopShift = 30;

struct TranslatorOptions {
  // Host ALU check mode: fetches read stand-ins from abi.test_fetch_buffer
  // (dword (addr * 64 + lane) * 4 + c), loops / calls / predicated jumps
  // are linearized (body once, aL = 0, jump not taken), initial temps are
  // preloaded by the test, and the epilogue is s_endpgm with the export
  // values left in their staging VGPRs.
  bool test_mode = false;
  // gfx10.3 hazard options.
  PassOptions passes;
  // Float constants cached in SGPRs in the prologue (the rest are loaded at
  // use with s_buffer_load + wait).
  uint32_t max_cached_constants = 8;
  // Debug: fill StageCode::listing (op names + operands).
  bool record_listing = false;
  // Debug (host check bisection): ALU/fetch instructions at ucode addresses
  // above this are skipped.
  uint32_t test_stop_address = UINT32_MAX;
  // W6 host check: real heads / tails (not test_mode), but fetches still
  // read the stand-in buffer (the W4 / W5 hooks: ProcessVertexFetch /
  // ProcessTextureFetch are the only places that change).
  bool fetch_standins = false;
  // Edge's translator configuration of the console build (Features from
  // the PS5 RADV, VulkanPipelineCache::CreateTranslator).
  bool full_draw_index_uint32 = true;
  bool native_2x_msaa_with_attachments = true;
  bool precise_barycentric = false;  // precise_interpolation && barycentric
  bool edram_fsi = false;            // FSI render target path
  uint32_t draw_resolution_scale_x = 1, draw_resolution_scale_y = 1;
  // [dtf hook H2] fetches through dtf::FetchEmitter (W4/W5) instead of the
  // test stand-ins / refusal; fetch configuration (resolution scale etc.).
  bool direct_fetch = false;
  dtf::FetchConfig fetch;
  // [dt-b W7 hook, dtm hook M4] memory export (eA / eM#, W7) through
  // dtm::MxEmitter. Off: shaders that write memory are refused ("memexport
  // (W7)") and keep today's path. mx = the emitter configuration (W6's
  // export-allowed mask, inlining).
  bool direct_memexport = false;
  dtm::MxConfig mx;
  // [dt-c] Host check: always build the system-constant V# at each use
  // (the layout a stage gets only when the persistent one does not fit).
  bool test_sys_on_use = false;
  // [dt-d] Helper lanes of a pixel shader with texture fetches exactly as
  // ACO's WQM handling runs Edge's SPIR-V: exec = wqm(exec) at the entry,
  // then every lane - helper or not - follows its OWN control flow
  // (predication, predicated jumps / breaks, exece; demoted lanes go on as
  // helpers), fetch results are written to the executing lanes only, side
  // effects (exports, memexport) only in live lanes. Divergent flow with
  // texture fetches is translated. false = the dt-b policy (helpers follow
  // their quad in predication, divergent flow with texture fetches refused).
  bool wqm_aco_exact = true;
  // [dt-h] Rectangle-list vertex shaders (Edge's kRectangleListAsTriangleStrip:
  // the guest body run for the 3 guest vertices + the strip corner built in
  // the VS). false = refused as before ("host vertex shader type").
  bool direct_rects = false;
  // [dt-j] Domain shaders (Edge's tessellation evaluation stage: the guest VS
  // with r0 / r1 from gl_TessCoord and the hull shader's control point
  // indices). false = refused as before ("host vertex shader type").
  bool direct_tess = false;
  // [dt-k] Wide-line vertex shaders (the dt-k kLineListAsTriangleStrip:
  // the guest body run for both line ends, the line geometry shader's
  // expansion done in the VS). false = refused as before.
  bool direct_lines = false;
  // [dt-k] host check of the check only: a deliberately broken line head
  // (1 corner sides swapped, 2 no round-to-nearest mode, 3 >= 0 length).
  int test_line_break = 0;
};

class DirectTranslator : public xe::gpu::ShaderTranslator {
 public:
  DirectTranslator(const TemplateAbi& abi, const TranslatorOptions& opt);
  // Result of the last TranslateAnalyzedShader.
  const StageCode& result() const { return out_; }
  // [dtf hook H6] Edge's binding lists as the fetch emitter built them
  // (must equal the template SPIR-V translation's).
  const dtf::FetchEmitter& fetch_emitter() const { return fetch_; }
  // [dtm hook M4] memexport emitter (statistics).
  const dtm::MxEmitter& mx_emitter() const { return mx_; }
  // The template of the next translations (one translator per worker
  // thread; the build round sets the ABI of the template it pairs with).
  void set_abi(const TemplateAbi& abi) { abi_ = abi; opt_.passes.wave64 = abi.wave64; }
  // [v2] |fn| is called once, at the end of the next translation (Edge's
  // PostTranslation, before its "translated successfully" log line), with
  // that translation; then cleared. The console marks its private
  // translations invalid there (no log line per direct stage; the direct
  // result is StageCode, the Translation's validity is not used).
  void QuietNext(void (*fn)(xe::gpu::Shader::Translation&)) { post_fn_ = fn; }
#ifdef DT_PROF
  // [v2] host profile of the last translation (ns per phase).
  struct Prof {
    uint64_t start = 0, walk = 0, tails = 0, passes = 0, assemble = 0, rest = 0;
    uint64_t t = 0;
  };
  Prof prof_;
  static uint64_t ProfNow();
#endif

 protected:
  uint32_t GetModificationRegisterCount() const override;
  void StartTranslation() override;
  std::vector<uint8_t> CompleteTranslation() override;
  void PostTranslation() override;
  void ProcessControlFlowInstructionBegin(uint32_t cf_index) override;
  void ProcessExecInstructionBegin(
      const xe::gpu::ParsedExecInstruction& instr) override;
  void ProcessExecInstructionEnd(
      const xe::gpu::ParsedExecInstruction& instr) override;
  void ProcessLoopStartInstruction(
      const xe::gpu::ParsedLoopStartInstruction& instr) override;
  void ProcessLoopEndInstruction(
      const xe::gpu::ParsedLoopEndInstruction& instr) override;
  void ProcessCallInstruction(
      const xe::gpu::ParsedCallInstruction& instr) override;
  void ProcessReturnInstruction(
      const xe::gpu::ParsedReturnInstruction& instr) override;
  void ProcessJumpInstruction(
      const xe::gpu::ParsedJumpInstruction& instr) override;
  void ProcessAllocInstruction(const xe::gpu::ParsedAllocInstruction& instr,
                               uint8_t export_eM) override;
  void ProcessVertexFetchInstruction(
      const xe::gpu::ParsedVertexFetchInstruction& instr) override;
  void ProcessTextureFetchInstruction(
      const xe::gpu::ParsedTextureFetchInstruction& instr) override;
  void ProcessAluInstruction(
      const xe::gpu::ParsedAluInstruction& instr,
      uint8_t memexport_eM_potentially_written_before) override;

 private:
  // ---- registers
  uint16_t R(uint32_t r, uint32_t c) const {
    return uint16_t(plan_.r_base + r * 4 + c);
  }
  uint16_t Tmp();                 // per-instruction work VGPR
  uint16_t STmp();                // per-instruction scalar temp (lane mask)
  uint16_t Slot(StageSlot s, uint32_t c);
  void Fail(const char* why);

  // ---- operands
  struct Operand {
    Src c[4];  // per swizzled component (index 0..3 = operand component i)
  };
  Operand LoadOperand(const xe::gpu::InstructionOperand& o);
  Src Comp(const Operand& op, const xe::gpu::InstructionOperand& o,
           uint32_t i) const;
  uint16_t ConstQuad(uint32_t index);  // SGPR quad holding float constant
  uint16_t ClampedIndexSgpr(uint32_t base_index, uint32_t count);
  uint16_t ClampedA0Vgpr(uint32_t base_index, uint32_t count);

  // ---- predication / exec
  void SetPredication(bool predicated, bool condition);
  void ClosePredication();
  void PushExec();
  void PopExec();
  void WritePredicate(Op cmp, Src a, Src b);
  void WritePredicateMask(uint16_t mask);  // mask in an SGPR (pair)
  void Kill(uint16_t cond_mask);
  void WqmWiden();  // [dt-b] helper lanes follow their quad (ps_wqm_, !wqm_aco_exact)
  bool ps_wqm_ = false;  // [dt-b] PS with texture fetches: whole-quad exec

  // ---- control flow (W3)
  // Pre-pass over the CF program: decides whether lanes can diverge at the
  // CF level (predicated jumps / predicated loop breaks), which CF indices
  // are resume points (lanes waiting there in a mask), and refuses flow
  // whose lanes could disagree on the uniform loop state.
  void AnalyzeControlFlow();
  int32_t TargetLabel(uint32_t cf);     // label of a CF index (end if past)
  int32_t NextResumeLabel(uint32_t cf); // first resume point >= cf, or end
  uint16_t MaskSgpr(int16_t idx) const {
    return uint16_t(plan_.cf_masks + idx * (abi_.wave64 ? 2 : 1));
  }
  void SkipIfExecEmpty(uint32_t next_cf);
  void SaveLoopState(uint32_t slot);
  void CompareLoopState(uint32_t slot);          // SCC = differs
  void RestoreLoopState(uint32_t slot);
  // Pushes (mask, loop state from SGPRs or a join slot, resume cf) to the
  // deferred stack (skipped when full: the group then merges, inexact).
  void PushDeferred(uint16_t mask, int32_t state_slot, uint32_t resume_cf,
                    int32_t on_full);
  void AddToPending(uint32_t target, uint16_t take);
  void EmitJoin(uint32_t cf);
  void EmitDeferredDispatch();

  // ---- W6 heads / tails (xenos_stages.cc)
  bool full_mode() const { return !opt_.test_mode; }
  bool StagesSupported();          // refuses interface features not done
  void EmitVsFrameStart();         // NGG: alloc req, prim export, barrier
  void EmitVsHead();               // vertex index -> r0.x, state init
  void EmitVsTail();               // position, clip/cull, kill, points
  void EmitPsHead();               // interpolators, param gen
  void EmitPsTail();               // alpha test, A2C, colours, depth
  void EmitEndianSwap(uint16_t v, uint16_t endian_sgpr, uint16_t t);
  uint16_t SysLoad(uint32_t offset, uint32_t dwords, uint16_t dst_sgpr);
  uint16_t TailTmp() { return Tmp(); }
  // [dt-h] rect head: the guest body runs 6 times in one uniform loop -
  // iterations 0..2 for guest vertices 0..2 (positions kept), 3..5 for the
  // lane's diagonal order vi0..vi2 (interpolators folded into one bank).
  void EmitRectIndexLoads(uint16_t sys);  // g0..g2 (in EmitVsHead)
  void EmitRectIterStart();               // loop top: per-run reset + r0
  void EmitRectIterEnd();                 // per-iteration fold + back edge
  void EmitRectDiagonal();                // after iteration 2: vi0, g[vi]
  void EmitRectFinal();                   // position / interpolators selected
  void RectMasks(uint16_t vi, uint16_t z0, uint16_t z1);  // vi == 0 / 1
  // [dt-k] wide-line head: the guest body runs twice in one uniform loop -
  // run 0 for the line end this host vertex does NOT belong to (its host
  // position and kill kept), run 1 for its own end (outputs stay); the tail
  // then does Edge's line geometry shader math on both host positions.
  void EmitLineIndexLoads(uint16_t sys);  // g_other, g_own (in EmitVsHead)
  void EmitLineIterStart();               // loop top: per-run reset + r0
  void EmitLineIterEnd();                 // run 0: other end's host position
  void EmitLineExpand(uint16_t x, uint16_t y, uint16_t z, uint16_t w,
                      uint16_t own_killed);  // the GS math (in the tail)

  // ---- ALU
  void EmitVector(const xe::gpu::ParsedAluInstruction& in, Src* val,
                  int* clamp_inst, bool* pred_written,
                  const bool direct_ok[4]);
  Src EmitScalar(const xe::gpu::ParsedAluInstruction& in, uint16_t into,
                 bool* pred_written, int* clamp_inst);
  Src ScalarEstimate(int op, Src x);
  void StoreResult(const xe::gpu::InstructionResult& r, const Src* val,
                   int clamp_inst_component_mask_unused, bool value_present,
                   const int* fold_inst);
  void FetchStandIn(const xe::gpu::InstructionResult& r, bool predicated,
                    bool condition);

  TemplateAbi abi_;
  TranslatorOptions opt_;
  void (*post_fn_)(xe::gpu::Shader::Translation&) = nullptr;  // [v2] QuietNext
  Program prog_;
  Builder b_;
  StageCode out_;
  RegPlan plan_;
  Arena arena_;
  std::vector<Inst> pass_scratch_;
  std::vector<uint32_t> asm_scratch_;

  // per-translation state
  uint32_t ntmp_ = 0, nstmp_ = 0;
  int exec_depth_ = 0;          // exec stack entries in use
  bool pred_open_ = false;      // instruction-level predication
  bool pred_cond_ = false;
  bool exec_pred_open_ = false; // exec-level predication (cond exec pred)
  bool exec_pred_cond_ = false;
  bool exec_pred_written_ = false;
  bool exec_cond_open_ = false; // bool-constant exec skip
  int32_t exec_cond_label_ = -1;
  bool kill_seen_ = false;
  int32_t end_label_ = -1;
  uint16_t lane16_ = 0;         // test mode: lane * 16
  std::vector<int32_t> cf_labels_;   // cf index -> label
  // W3 control-flow analysis (per translation).
  std::vector<xe::gpu::ucode::ControlFlowInstruction> cfi_;
  uint32_t ncf_ = 0;                 // CF instruction count (2 * pairs)
  uint32_t cur_cf_ = 0;              // CF index being translated
  bool divergent_ = false;           // lanes may sit in CF masks
  bool has_loops_ = false;
  bool lanes_may_be_done_ = false;   // predicated exece / jump to the end
  std::vector<int16_t> pend_mask_;   // cf index -> mask slot (lanes waiting)
  std::vector<int16_t> park_mask_;   // cf index -> mask slot (lanes parked)
  std::vector<uint8_t> resume_;      // cf index is a resume point
  // State-checked joins (lanes may arrive with different loop states): the
  // waiting lanes' loop state is kept in VGPR lanes (cf_state_vgpr, 8 a
  // join); a group whose state differs is deferred (cf_defer_vgpr stack,
  // 11 dwords a record) and run from the join after the others ended.
  std::vector<uint8_t> unsafe_;
  std::vector<int16_t> unsafe_slot_;
  uint32_t nunsafe_ = 0;
  uint32_t nmasks_ = 0;
  // W6 per-translation interface (from the modification).
  uint64_t mod_ = 0;
  bool ps_early_ = false;         // kEarlyHint: no alpha test / A2C
  bool writes_rt0_dyn_ = false;   // PS writes oC0 (rt0_written mask used)
  uint16_t vs_index_vgpr_ = 0;    // VS: gl_VertexIndex (base + vertex id)
  int32_t vs_skip_label_ = -1;    // VS: past the vertex part (no vertex lanes)
  // [dt-h] rect head state (rect_ = this VS is a rectangle-list VS).
  bool rect_ = false;
  // [dt-j] this VS is a domain shader (tessellation evaluation).
  bool tes_ = false;
  void EmitTesHead();  // r0 / r1 from the tess coordinates + control points
  uint16_t rect_g_ = 0;     // 3 VGPRs: guest vertex index per run slot
  uint16_t rect_vi_ = 0;    // 1 VGPR: vi0 (0..2), the diagonal's first vertex
  uint16_t rect_p_ = 0;     // 12 VGPRs: positions of guest vertices 0..2
  uint16_t rect_pts_ = 0;   // 4 VGPRs: point size / kill of run 2 (if written)
  uint16_t rect_a_ = 0;     // 4 VGPRs per interpolator: the fold bank
  uint16_t rect_it_ = 0;    // SGPR: iteration 0..5
  uint16_t rect_exec_ = 0;  // SGPR (pair): the vertex lanes
  int32_t rect_top_ = -1;   // label: loop top
  // [dt-k] wide-line head state (line_ = this VS is a wide-line VS).
  bool line_ = false;
  uint16_t line_g_ = 0;     // 2 VGPRs: guest index of run 0 (other) / 1 (own)
  uint16_t line_q_ = 0;     // 4 VGPRs: the other end's host position
  uint16_t line_k_ = 0;     // 1 VGPR: the other end killed (kill "and"), 0 / 1
  uint16_t line_it_ = 0;    // SGPR: run 0..1
  uint16_t line_exec_ = 0;  // SGPR (pair): the vertex lanes
  int32_t line_top_ = -1;   // label: loop top
  bool standins_ = false;         // fetches read the stand-in buffer
  // [dt-c] The system-constant V# is not kept (the stage would be out of
  // SGPRs with it): SysLoad builds it from the template's set pointer into
  // sys_quad_ (est_desc in heads / body, bools in the tails) at each use.
  bool sys_on_use_ = false;
  uint16_t sys_quad_ = 0;
  uint32_t ScaleX() const;        // Edge's GetCurrentDrawResolutionScaleX
  uint32_t ScaleY() const;
  int16_t const_slot_[256];          // float constant -> cache slot
  // Uncached-constant quads: constant held (-1 none), use mask of the
  // current instruction, LRU age.
  int32_t quad_const_[3] = {-1, -1, -1};
  uint32_t quad_age_[3] = {0, 0, 0};
  uint32_t quad_used_ = 0, age_ = 0;
  void InvalidateConstQuads() { quad_const_[0] = quad_const_[1] = quad_const_[2] = -1; }
  std::vector<uint32_t> const_data_; // appended after the code
  int32_t est_table_offset_[5];      // dword offset of each estimate table
  std::vector<std::pair<size_t, int>> getpc_fixups_;

  // [dtf hook H2] the fetch emitter and its view of this translator.
  class FetchHostImpl : public dtf::FetchHost {
   public:
    explicit FetchHostImpl(DirectTranslator* t) : t_(t) {}
    Builder& B() override { return t_->b_; }
    Program& P() override { return t_->prog_; }
    uint16_t Tmp() override { return t_->Tmp(); }
    uint32_t TmpMark() override { return t_->ntmp_; }
    void TmpRelease(uint32_t m) override { t_->ntmp_ = m; }
    uint16_t ScratchSgprs() override { return t_->plan_.const_tmp; }
    Src Operand(const xe::gpu::InstructionOperand& o, uint32_t i) override {
      return t_->Comp(t_->LoadOperand(o), o, i);
    }
    void Store(const xe::gpu::InstructionResult& r, const Src val[4]) override {
      int fold[4] = {-1, -1, -1, -1};
      t_->StoreResult(r, val, 0, true, fold);
    }
    void Predicate(bool p, bool c) override { t_->SetPredication(p, c); }
    uint16_t LiveMask() override { return t_->plan_.live; }
    void Fail(const char* why) override { t_->Fail(why); }
   private:
    DirectTranslator* t_;
  };
  FetchHostImpl fetch_host_{this};
  dtf::FetchEmitter fetch_;
  void BeginFetchInstruction();

  // [dtm hook M4] the memexport emitter and its view of this translator.
  class MxHostImpl : public dtm::MxHost {
   public:
    explicit MxHostImpl(DirectTranslator* t) : t_(t) {}
    Builder& B() override { return t_->b_; }
    Program& P() override { return t_->prog_; }
    uint16_t ExportVgpr(int slot) override {
      return t_->Slot(slot < 0 ? StageSlot::kExportAddress
                               : StageSlot(uint32_t(StageSlot::kExportData0) +
                                           uint32_t(slot)),
                      0);
    }
    uint16_t WorkVgprs() override { return t_->plan_.tmp; }
    uint16_t ScratchSgprs() override { return t_->plan_.const_tmp; }
    uint16_t LiveMask() override { return t_->plan_.live; }
    uint32_t AddConstData(const uint32_t* w, uint32_t n) override {
      uint32_t o = uint32_t(t_->const_data_.size());
      t_->const_data_.insert(t_->const_data_.end(), w, w + n);
      return o;
    }
    void EmitConstAddress(uint16_t pair, uint32_t offset) override;
    void Invalidate() override { t_->InvalidateConstQuads(); }
    void Fail(const char* why) override { t_->Fail(why); }
   private:
    DirectTranslator* t_;
  };
  MxHostImpl mx_host_{this};
  dtm::MxEmitter mx_;
  uint8_t mx_eM_before_ = 0;  // the current ALU instruction's export set
};

}  // namespace dt
