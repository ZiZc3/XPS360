// XPS360 Direct translator - W4 (vertex fetch) + W5 (texture fetch) emitters.
//
// Turns Edge's parsed fetch instructions (ParsedVertexFetchInstruction /
// ParsedTextureFetchInstruction) into gfx10.3 machine code through dtw's
// Builder, reproducing the values Edge's SPIR-V path
// (spirv_shader_translator_fetch.cc) gets from ACO: same operation order,
// the same hardware instruction where the bits depend on it (v_rcp_f32 +
// v_mul_f32 for every FDiv, v_exp_f32, DPP quad_perm derivatives, v_cube*,
// image_sample_l / _b / _d), the cheapest value-equal form elsewhere
// (branch-free v_perm endian swap, one merged buffer_load per fetch,
// uniform SALU for everything that only depends on fetch / system
// constants). Spec: SPEC-FETCH.md, oracle: src/fetch_eval.h.
//
// The emitter is a separate module: it talks to the translator only through
// FetchHost (registers, operands, result store, predication) and owns its
// fixed registers (FetchRegs). INTEGRATION.md lists what dtw must provide.
//
// Thread safety: no global state; one emitter per translator object.
#pragma once
#include <cstdint>
#include <vector>

#include "xenia/gpu/xps360_dt/dt/abi.h"
#include "xenia/gpu/xps360_dt/dt/builder.h"
#include "xenia/gpu/xps360_dt/dt/ir.h"
#include "xenia/gpu/shader.h"

namespace dtf {

// Translator / device configuration a translation is made under (the same
// fields as fe::TexConfig, plus the WQM policy).
struct FetchConfig {
  bool pixel_shader = true;
  uint32_t scale_x = 1, scale_y = 1;  // draw resolution scale
  bool point_snap = false;            // cvars::texture_point_snap (refused)
  bool scaled_texture_offsets = true; // cvars::draw_resolution_scaled_texture_offsets
  bool border_color_frac = true;      // cvars::texture_border_color_frac
  bool fine_derivatives = false;      // cvars::spirv_fine_derivatives (refused)
  // PS: run every fetch with exec = wqm(exec) and also write the result to
  // the helper lanes of active quads (lanes outside the live mask), so
  // dependent fetches see defined coordinates in helper lanes (what ACO's
  // WQM pass gives the SPIR-V path). When false only the fetches that take
  // derivatives themselves widen exec.
  bool wqm_all_pixel_fetches = true;
  // [dt-d] ACO-exact helper lanes: the host's exec already holds the helper
  // lanes that run this fetch (whole-quad exec from the PS entry, each helper
  // following its own control flow as ACO's WQM exec does). The result is
  // then written to the saved exec only - a helper lane outside it (its own
  // predicate / CF elsewhere) keeps its old register value, as in ACO. The
  // widened exec still computes the quad's coordinates for the derivatives.
  bool wqm_store_exec_only = false;
  // [v2] The rare per-component tails of a texture fetch with 2+ result
  // components (biased / gamma sign conversion, num_format, integer scale)
  // run as one uniform loop over the components (v_movrels / v_movreld by
  // the component's rank, its bit fields at run-time offsets) instead of
  // one copy per component: less fetch code, same results bit for bit. The
  // common case (no rare component) is cheaper too (one SALU test instead
  // of two compare-branches per component). false = dt-d's code.
  bool tail_loop = true;
};

// Where the fetch buffers come from (filled from the template ABI).
struct FetchAbi {
  bool wave64 = true;
  uint32_t address32_hi = 0;
  dt::DescSource fetch_constants;   // Edge set 1, kConstantBufferFetch (UBO V#)
  dt::DescSource system_constants;  // Edge set 1, kConstantBufferSystem (UBO V#)
  dt::DescSource shared_memory;     // Edge set 0, xe_shared_memory (SSBO V#)
  // Texture set (2 = VS, 3 = PS): kSetPointer = 32-bit set pointer in SGPR
  // `sgpr` (+ address32_hi), kUserSgpr = 64-bit address in sgpr, sgpr + 1.
  // `offset` = byte offset of binding 0 in that set.
  dt::DescSource textures;
  // RADV layout of Edge's texture set: images first (binding i), samplers
  // after all images (binding T + j).
  uint32_t image_binding_bytes = 64;
  uint32_t sampler_binding_bytes = 16;
};

// Fixed registers the host reserves for the fetch emitters for the whole
// translation.
struct FetchRegs {
  static constexpr int kPersistSgprs = 16;  // 4-aligned
  static constexpr int kPersistVgprs = 9;
  static constexpr int kScratchSgprs = 32;  // 4-aligned, per fetch
  uint16_t persist_sgpr = 0;
  uint16_t persist_vgpr = 0;
};

// What the translator provides (dtw's DirectTranslator implements it; the
// host check has its own small one).
class FetchHost {
 public:
  virtual ~FetchHost() = default;
  virtual dt::Builder& B() = 0;
  virtual dt::Program& P() = 0;
  // Per-instruction work VGPRs: consecutive calls return consecutive VGPRs.
  virtual uint16_t Tmp() = 0;
  virtual uint32_t TmpMark() = 0;         // current work-VGPR position
  virtual void TmpRelease(uint32_t m) = 0;  // back to a mark (same instruction)
  // 32 SGPRs (FetchRegs::kScratchSgprs), 4-aligned, free for one fetch
  // instruction (the host must not keep anything there across it).
  virtual uint16_t ScratchSgprs() = 0;
  // Swizzled operand component i (absolute / aL-relative register), with
  // the operand's abs / neg as Src modifiers.
  virtual dt::Src Operand(const xe::gpu::InstructionOperand& o, uint32_t i) = 0;
  // Edge's StoreResult for a fetch result: val[k] = result component k
  // (pre-swizzle); 0 / 1 / keep handled by the host.
  virtual void Store(const xe::gpu::InstructionResult& r, const dt::Src val[4]) = 0;
  // Instruction predication (Edge's UpdateInstructionPredication).
  virtual void Predicate(bool predicated, bool condition) = 0;
  // Not-killed lanes (PS), SGPR (pair).
  virtual uint16_t LiveMask() = 0;
  virtual void Fail(const char* why) = 0;
};

// Edge's binding keys (SpirvShader::TextureBinding / SamplerBinding).
struct TexBinding {
  uint32_t fetch_constant;
  xe::gpu::xenos::FetchOpDimension dimension;  // 2D (also 1D), 3D, cube
  bool is_signed;
};
struct SamplerBinding {
  uint32_t fetch_constant;
  xe::gpu::xenos::TextureFilter mag, min, mip;
  xe::gpu::xenos::AnisoFilter aniso;
};

struct FetchStats {
  uint32_t vfetch = 0, tfetch = 0, samples = 0;
  // Emitted instructions (before waits) per part of the texture fetch.
  uint32_t i_vfetch = 0, i_setup = 0, i_coord = 0, i_sample = 0, i_sign = 0,
           i_numfmt = 0, i_store = 0;
};

class FetchEmitter {
 public:
  void Begin(FetchHost* host, const FetchAbi& abi, const FetchConfig& cfg,
             const FetchRegs& regs, bool vertex_shader);
  // Descriptor loads + register state; at the end of the prologue (before
  // the first instruction, outside any branch).
  void Prologue();
  void VertexFetch(const xe::gpu::ParsedVertexFetchInstruction& in);
  void TextureFetch(const xe::gpu::ParsedTextureFetchInstruction& in);
  // Patches the descriptor offsets (sampler offsets depend on the final
  // image binding count). Call before the wait / hazard pass.
  void Finish();

  const std::vector<TexBinding>& texture_bindings() const { return tex_; }
  const std::vector<SamplerBinding>& sampler_bindings() const { return smp_; }
  const FetchStats& stats() const { return stats_; }
  bool used_wqm() const { return used_wqm_; }

  // Byte offsets of Edge's SystemConstants fields the fetches read.
  static uint32_t SysOffsetSwizzledSigns();
  static uint32_t SysOffsetTexturesResolved();
  static uint32_t SysOffsetIntegerScaleBits();

 private:
  struct Patch {
    size_t inst;
    bool sampler;
    uint32_t index;
  };
  size_t FindOrAddTexture(uint32_t fc, xe::gpu::xenos::FetchOpDimension dim,
                          bool is_signed);
  size_t FindOrAddSampler(uint32_t fc, xe::gpu::xenos::TextureFilter mag,
                          xe::gpu::xenos::TextureFilter min,
                          xe::gpu::xenos::TextureFilter mip,
                          xe::gpu::xenos::AnisoFilter aniso);
  void LoadDesc(const dt::DescSource& d, uint16_t dst);
  void LoadImage(uint16_t dst, size_t binding);
  void LoadSampler(uint16_t dst, size_t binding);
  uint16_t TmpN(uint32_t n);
  dt::Src VgprOf(dt::Src s);  // materialize into a VGPR (modifiers applied)
  void UniformMask(uint16_t dst);  // dst = SCC ? all lanes : 0
  void BeginWqm(bool needed);
  void StoreFetch(const xe::gpu::InstructionResult& r, const dt::Src val[4]);
  void Deriv(uint16_t c, uint16_t sh, uint16_t sv, uint16_t gh, uint16_t gv);
  void TextureFetchBody(const xe::gpu::ParsedTextureFetchInstruction& in);
  // [v2] FetchConfig::tail_loop: sign select + the rare per-component tails
  // as uniform loops; fills r[c] (rank-consecutive VGPRs) for the bias / store.
  void TailLoop(const xe::gpu::ParsedTextureFetchInstruction& in, uint32_t nonzero,
                uint32_t dmask, uint32_t nres, uint16_t ru, uint16_t rs, bool computed,
                uint16_t r[4]);

  FetchHost* h_ = nullptr;
  FetchAbi abi_;
  FetchConfig cfg_;
  FetchRegs regs_;
  bool vs_ = false;
  std::vector<TexBinding> tex_;
  std::vector<SamplerBinding> smp_;
  std::vector<Patch> patches_;
  FetchStats stats_;
  bool used_wqm_ = false;
  // per fetch
  uint16_t S_ = 0;          // scratch SGPR base
  bool wqm_open_ = false;   // exec saved at S_ + 26
  bool active_ = false;     // Prologue ran
};

}  // namespace dtf
