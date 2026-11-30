// XPS360 Direct translator - W7: memory export (eA / eM#) to gfx10.3 machine
// code, as a module on top of dtw's builder / register plan (like dtf's
// fetch emitters). Semantics = Edge's SPIR-V path:
//  - spirv_shader_translator.cc StoreResult (kExportAddress / kExportData:
//    eA / eM# variables, the "eM# written" bits), ProcessAllocInstruction
//    (export at `alloc`, reset of the written bits / eM# / eA),
//    ResetUcodeInvocationStateInMain (all zero), the end-of-shader export,
//  - spirv_shader_translator_memexport.cc ExportToMemory (address check,
//    red/blue swap, numeric format, packing of every ColorFormat Edge
//    supports, extended-range float16, 128-bit endian swap, eM0 index /
//    count clamp, element-size stores with the AtomicAnd / AtomicOr byte
//    replacement for 8- and 16-bit elements),
//  - spirv_shader_translator_alu.cc KillPixel (export for the lanes being
//    killed, before they stop).
//
// Code shape: the export itself is one shared body per shader (emitted after
// s_endpgm by Finish, entered with s_swappc_b64 from each export point, or
// inlined when the shader has a single export point). Lanes are grouped by
// their format word (waterfall over v_readfirstlane: one iteration when all
// lanes use the same stream, as real shaders do); per group the format, sign,
// normalization, swap and endian are uniform (SALU + uniform branches); the
// per-format constants come from a 64-entry table in the constant data.
//
// Thread safety: no global state; one emitter per translator.
#pragma once
#include <cstdint>
#include <vector>

#include "xenia/gpu/xps360_dt/dt/abi.h"
#include "xenia/gpu/xps360_dt/dt/builder.h"
#include "xenia/gpu/xps360_dt/dt/ir.h"

namespace dtm {

// What the translator provides (dtw's DirectTranslator implements it with
// the hooks in INTEGRATION.md).
class MxHost {
 public:
  virtual ~MxHost() = default;
  virtual dt::Builder& B() = 0;
  virtual dt::Program& P() = 0;
  // Staging VGPR quad of eA (slot = -1) or eM# i (slot = i); allocates it.
  virtual uint16_t ExportVgpr(int slot) = 0;
  // First of the 40 per-instruction work VGPRs (free at instruction
  // boundaries) and the 32 scratch SGPRs (const_tmp .. stmp + 16, 4-aligned).
  virtual uint16_t WorkVgprs() = 0;
  virtual uint16_t ScratchSgprs() = 0;
  // Not-killed lane mask (PS; VS: all lanes that started).
  virtual uint16_t LiveMask() = 0;
  // Appends constant data after the code; returns its dword offset.
  virtual uint32_t AddConstData(const uint32_t* words, uint32_t count) = 0;
  // s_getpc_b64 pair; s_add_u32 pair, pair, <patched byte offset of the
  // constant data at `offset`>; s_addc_u32 pair + 1, pair + 1, 0.
  virtual void EmitConstAddress(uint16_t pair, uint32_t offset) = 0;
  // The register state the host caches across instructions (uncached
  // constant quads etc.) is invalid after the emitter ran code.
  virtual void Invalidate() = 0;
  virtual void Fail(const char* why) = 0;
};

struct MxAbi {
  bool wave64 = true;
  uint32_t address32_hi = 0;
  dt::DescSource shared_memory;  // Edge set 0 binding 0 (xe_shared_memory)
  // Bytes of the shared-memory buffer (num_records in the V#): Edge binds
  // 512 MiB; only for documentation, the V# carries it.
};

struct MxConfig {
  // Host vertex shader type / resolution scale need a per-lane "export
  // allowed" mask from W6's heads (Edge's main_memexport_allowed_ and the
  // centre-pixel check): an SGPR (pair) holding it, or -1 = none (then such
  // translations are refused).
  int allowed_mask_sgpr = -1;
  bool needs_allowed_mask = false;
  // Debug / measurement: always inline the body at every export point /
  // never (a shared body even for one export point).
  bool always_inline = false;
  bool never_inline = false;
};

struct MxRegs {
  // One VGPR for the whole shader: Edge's xe_var_memexport_data_written
  // (bit i = eM# i written, per lane). PS only: an SGPR (pair) for the
  // kill-export mask. The shared-memory V# is loaded by the export body when
  // it stores.
  uint16_t persist_vgpr = 0;
  uint16_t persist_sgpr = 0;
  static uint32_t PersistSgprs(uint8_t, bool vertex, bool wave64) {
    return vertex ? 0 : (wave64 ? 2 : 1);
  }
};

struct MxStats {
  uint32_t export_points = 0;   // alloc / kill / end sites with an export
  uint32_t body_instrs = 0;     // instructions of the shared body
  uint32_t call_instrs = 0;     // instructions at the export points
  bool inlined = false;
};

class MxEmitter {
 public:
  // Per translation. eM_written = Shader::memexport_eM_written(),
  // export_sites = number of export points the translation will emit
  // (from the CF memexport info, see CountExportSites).
  void Begin(MxHost* host, const MxAbi& abi, const MxConfig& cfg,
             const MxRegs& regs, bool vertex, uint8_t eM_written,
             uint32_t export_sites);
  bool active() const { return eM_written_ != 0; }
  // Shader start (after the descriptors / live mask): shared-memory V#,
  // eA = eM# = 0, written = 0 (ResetUcodeInvocationStateInMain).
  void Prologue();
  // StoreResult to eM# i with a non-empty write mask (exec = the lanes that
  // stored): written_i |= exec.
  void OnStoreExportData(uint32_t eM);
  // Pixel kill: lanes in `cond` (an SGPR lane mask) are about to be killed;
  // call BEFORE the live mask is updated. export_eM = Edge's
  // eM_potentially_written_before of the instruction.
  void OnKill(uint16_t cond, uint8_t export_eM);
  // After the ALU instruction's stores: the export for the lanes killed by
  // it (Edge exports them inside KillPixel, before the instruction stores;
  // instructions that kill and write eA / eM# are refused).
  void AfterAluInstruction();
  // `alloc` (exec = the lanes at this CF point): export_eM as Edge passes
  // it, start = alloc of memory type in a shader that writes eM#.
  void Alloc(bool start, uint8_t export_eM);
  // End of the shader (exec = all not-killed lanes): Edge's
  // memexport_eM_potentially_written_before_end export.
  void End(uint8_t export_eM);
  // After s_endpgm: the shared export body (when not inlined).
  void Finish();
  const MxStats& stats() const { return stats_; }

  // Export points Edge's translation emits for a shader: allocs with a
  // non-zero eM_potentially_written_before, kill instructions with one, the
  // end mask.
  static uint32_t CountExportSites(const void* shader /* xe::gpu::Shader */);

 private:
  dt::Builder& b() { return host_->B(); }
  uint16_t WVgpr() const { return regs_.persist_vgpr; }
  uint16_t KillMask() const { return regs_.persist_sgpr; }
  // Loads the shared-memory V# into a 4-aligned SGPR quad.
  void LoadSmem(uint16_t dst);
  // One export with exec = the lanes to consider; `set` = export_eM.
  // lanes = SGPR (pair) with the lanes to export (kill), -1 = exec (& live).
  void ExportSite(uint8_t export_eM, int lanes = -1);
  void EmitBody(uint16_t set_sgpr);
  void EmitGroup(uint16_t set_sgpr);
  void EmitElement(uint32_t eM, uint16_t set_sgpr);
  uint32_t Table();

  MxHost* host_ = nullptr;
  MxAbi abi_;
  MxConfig cfg_;
  MxRegs regs_;
  MxStats stats_;
  bool vertex_ = true;
  uint32_t mw_ = 2;
  uint8_t eM_written_ = 0;
  uint32_t sites_ = 0;
  bool inline_ = false;
  int32_t body_label_ = -1;
  bool body_needed_ = false;
  int32_t table_offset_ = -1;
  uint8_t kill_eM_ = 0;
  bool kill_pending_ = false;
  uint16_t eA_ = 0, eM_[5] = {0, 0, 0, 0, 0};
};

// Entry layout of the per-format table (16 dwords, index = ColorFormat).
namespace mxtab {
enum : uint32_t {
  kKindNone = 0, kKindFixed = 1, kKindF16 = 2, kKindF32 = 3,
};
// word 0: kind | size_log2 << 8; 1..3: component 1..3 insert masks (fixed),
// f16: word 1 = mask of the second half (0 for k_16_FLOAT); 4..6: component
// 1..3 shifts; 7: mask for dword 1 (64-bit formats); 8..11: signed scales,
// 12..15: unsigned scales (float bits).
void Build(uint32_t out[64 * 16]);
}  // namespace mxtab

}  // namespace dtm
