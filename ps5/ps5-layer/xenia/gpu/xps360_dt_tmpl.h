/**
 * XPS360 dt-b: the direct translator's template route for real stages
 * (W8). Shared by the console (gpu/vulkan/xps360_dt_direct.inc) and the PC
 * check (K:/hydroid-work/tmp/dtb/dbh.cc); no Vulkan in here.
 *
 *  - Class: the interface of one stage (stage modification without the
 *    register count, texture / sampler layout, the shader facts Edge's
 *    SPIR-V interface depends on). One template per class: the driver's own
 *    stage object of the first shader seen in it (Edge's SPIR-V, fixed
 *    interface locations), its blob read with vkGetShaderBinaryDataEXT.
 *  - FillAbi: dt::TemplateAbi from the template (user SGPRs, NGG frame,
 *    parameter slots, PS input VGPRs / attributes, epilog) after checking
 *    that the template has exactly the interface the class asks for.
 *  - MakeDirect: dtw + dtf translation for that ABI, the stage checks
 *    (epilog key, kill, binding lists against Edge's), the blob
 *    (xps360_dt::BuildBlob). Any difference refuses (today's path).
 */
#ifndef XENIA_GPU_XPS360_DT_TMPL_H_
#define XENIA_GPU_XPS360_DT_TMPL_H_

#include <cstdint>
#include <string>
#include <vector>

#include "xenia/gpu/spirv_shader.h"
#include "xenia/gpu/spirv_shader_translator.h"
#include "xenia/gpu/xps360_dt/dt/abi.h"
#include "xenia/gpu/xps360_dt/dt/xenos_translator.h"
#include "xenia/gpu/xps360_dt_core.h"
#include "xenia/gpu/xps360_dt_ps.h"
#include "xenia/gpu/xps360_dt_radv2.h"

namespace xps360_dtb {

namespace R = xps360_dt_radv;
namespace R2 = xps360_dt_radv2;
using xps360_dt::Template;

constexpr uint32_t kSlotPrimitiveId = 21;  // VARYING_SLOT_PRIMITIVE_ID
constexpr uint32_t kSlotClipDist0 = 17, kSlotClipDist1 = 18;
constexpr uint32_t kSlotPsiz = 12;
// [dt-j] AC_UD_TCS_OFFCHIP_LAYOUT (= AC_UD_VS_MAX_UD, radv_shader_args.h of
// the pinned Mesa) and MESA_SHADER_TESS_EVAL.
constexpr uint32_t kUdTcsOffchipLayout = 25;
constexpr uint32_t kStageTessEval = 2;

// [dt-j] The template's own code reads the hull shader's outputs the way the
// direct TES head does (dt::DirectTranslator::EmitTesHead, from ACO's code
// for Edge's TES on the pinned Mesa): ring V# loaded from s[0:1] + 0x60, the
// TCS_OFFCHIP_LAYOUT fields 0x50007 (patch vertices - 1) and 0x5000C
// (attribute stride / 256), location 0 at slot 4 (v_lshl_add_u32 x, 10, y),
// buffer_load_dword offen glc dlc with soffset s4. A driver that lays the
// ring out differently fails here and the class keeps today's path.
inline bool TesLoadsKnown(const Template& t) {
  bool ring = false, f7 = false, fc = false, shift = false, load = false;
  const std::vector<uint32_t>& c = t.code;
  for (size_t i = 0; i < c.size(); ++i) {
    const uint32_t w = c[i];
    const uint32_t w1 = i + 1 < c.size() ? c[i + 1] : 0;
    // SMEM s_load_dwordx4 (op 2), sbase s[0:1], immediate 0x60.
    if ((w >> 26) == 0x3D && ((w >> 18) & 0xFF) == 2 && (w & 0x3F) == 0 &&
        (w1 & 0x1FFFFF) == 0x60)
      ring = true;
    // SOP2 s_bfe_u32 (0x27) with a literal (ssrc1 255).
    if ((w >> 30) == 2 && ((w >> 23) & 0x7F) == 0x27 && ((w >> 8) & 0xFF) == 255) {
      if (w1 == 0x50007u) f7 = true;
      if (w1 == 0x5000Cu) fc = true;
    }
    // VOP3 v_lshl_add_u32 (0x346) with src1 = inline constant 10.
    if ((w >> 26) == 0x35 && ((w >> 16) & 0x3FF) == 0x346 &&
        ((w1 >> 9) & 0x1FF) == 128 + 10)
      shift = true;
    // MUBUF buffer_load_dword (0x0C), offen, glc, dlc, soffset s4.
    if ((w >> 26) == 0x38 && ((w >> 18) & 0xFF) == 0x0C && ((w >> 12) & 1) &&
        ((w >> 14) & 1) && ((w >> 15) & 1) && (w1 >> 24) == 4)
      load = true;
  }
  return ring && f7 && fc && shift && load;
}

// What a direct stage asks of its template.
struct Iface {
  bool pixel = false;
  uint64_t modification = 0;   // the stage modification (ss's)
  uint32_t interp_mask = 0;    // VS: written, PS: read (Edge's mask)
  uint32_t centroid = 0;       // PS
  bool point = false;          // VS point size param / PS point coordinates
  uint32_t clip_cull_mask = 0; // VS: packed clip then cull distances
  uint32_t textures = 0, samplers = 0;  // the texture set's layout
  bool vertex_fetch = false;   // VS reads shared memory
  bool memexport = false;      // [dt-c] writes memory (W7: the shared-memory set)
  bool sample_rate = false;    // PS: Edge's IsSampleRate (float24 depth from FragCoord)
  bool early = false;          // PS: Edge's EarlyFragmentTests
  // Class key: everything above plus the shader facts Edge's interface
  // follows (colour targets written, depth, kill, early-Z permission, point
  // / kill outputs).
  uint64_t key = 0;
};

inline uint64_t Mix(uint64_t h, uint64_t v) {
  h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
  return h * 0xFF51AFD7ED558CCDull;
}

// |shader| analysed, |stage_modification| the ss stage modification.
inline Iface MakeIface(const xe::gpu::Shader& shader, uint64_t stage_modification,
                       size_t textures, size_t samplers) {
  using Mod = xe::gpu::SpirvShaderTranslator::Modification;
  Iface f;
  f.pixel = shader.type() == xe::gpu::xenos::ShaderType::kPixel;
  f.modification = stage_modification;
  f.textures = uint32_t(textures);
  f.samplers = uint32_t(samplers);
  Mod m(stage_modification);
  Mod k(stage_modification);
  if (f.pixel) {
    f.interp_mask = m.pixel.interpolator_mask;
    f.centroid = m.pixel.interpolators_centroid;
    f.point = m.pixel.param_gen_enable && m.pixel.param_gen_point;
    using DSM = Mod::DepthStencilMode;
    const bool f24 = m.pixel.depth_stencil_mode == DSM::kFloat24Truncating ||
                     m.pixel.depth_stencil_mode == DSM::kFloat24Rounding;
    f.sample_rate = f24 && !shader.writes_depth();
    f.early = m.pixel.depth_stencil_mode == DSM::kEarlyHint && !m.pixel.zpd_total() &&
              shader.implicit_early_z_write_allowed();
    k.pixel.dynamic_addressable_register_count = 0;
  } else {
    f.interp_mask = m.vertex.interpolator_mask;
    f.point = m.vertex.output_point_parameters;
    uint32_t n = m.vertex.user_clip_plane_count;
    bool cull = m.vertex.user_clip_plane_cull;
    uint32_t nclip = cull ? 0 : n;
    uint32_t ncull = (cull ? n : 0) + (m.vertex.vertex_kill_and ? 1 : 0);
    f.clip_cull_mask = ((1u << nclip) - 1) | (((1u << ncull) - 1) << nclip);
    f.vertex_fetch = !shader.vertex_bindings().empty();
    // [dt-e] Point sprites expanded in the VS read the guest index buffer
    // through shared memory too: the template must have that set.
    if (m.vertex.host_vertex_shader_type ==
        xe::gpu::Shader::HostVertexShaderType::kPointListAsTriangleStrip)
      f.vertex_fetch = true;
    // [dt-h] rect-list VS (direct rect head): the same for its 3 indices.
    if (m.vertex.host_vertex_shader_type ==
        xe::gpu::Shader::HostVertexShaderType::kRectangleListAsTriangleStrip)
      f.vertex_fetch = true;
    // [dt-k] wide-line VS (direct line head): its 2 indices per segment.
    if (m.vertex.host_vertex_shader_type ==
        xe::gpu::Shader::HostVertexShaderType::kLineListAsTriangleStrip)
      f.vertex_fetch = true;
    f.memexport = shader.memexport_eM_written() != 0;
    k.vertex.dynamic_addressable_register_count = 0;
  }
  uint64_t h = Mix(f.pixel ? 0x5053 : 0x5653, k.value);
  h = Mix(h, uint64_t(textures) | (uint64_t(samplers) << 16));
  h = Mix(h, uint64_t(shader.writes_color_targets() & 15) |
                 (uint64_t(shader.writes_depth()) << 4) |
                 (uint64_t(shader.kills_pixels()) << 5) |
                 (uint64_t(shader.implicit_early_z_write_allowed()) << 6) |
                 (uint64_t(f.vertex_fetch) << 7) |
                 (uint64_t(shader.writes_point_size_edge_flag_kill_vertex()) << 8) |
                 (uint64_t(shader.memexport_eM_written() != 0) << 12));
  f.key = h;
  return f;
}

inline uint32_t Rank(uint32_t mask, uint32_t bit) {
  return uint32_t(__builtin_popcount(mask & ((1u << bit) - 1)));
}

// The template ABI. False + |why|: this template can't serve the class.
inline bool FillAbi(const Template& t, const Iface& f, dt::TemplateAbi& abi,
                    std::string& why) {
  using ST = xe::gpu::SpirvShaderTranslator;
  abi = dt::TemplateAbi();
  if (!t.ok) { why = "template unreadable"; return false; }
  if (t.wave_size != 64) { why = "template not wave64"; return false; }
  if (t.loads_dyn_offset_addr || t.loads_push || t.inline_push_mask) {
    why = "template uses push constants / offset address";
    return false;
  }
  if (t.ud[R::kUdIndirectDesc].idx >= 0) { why = "template has indirect descriptor sets"; return false; }
  if (t.ud[R::kUdDynDesc].idx < 0) { why = "template without the constants pointer"; return false; }
  if (t.scratch) { why = "template uses scratch"; return false; }
  if (t.lds_size && f.pixel) { why = "PS template uses LDS"; return false; }
  const uint32_t base = f.pixel ? 0 : 8;  // NGG: user SGPRs from s8
  abi.wave64 = true;
  bool hi_found;
  abi.address32_hi = xps360_dt::Address32Hi(t, &hi_found);
  const uint8_t dyn = uint8_t(base + t.ud[R::kUdDynDesc].idx);
  auto ubo = [&](uint32_t binding) {
    dt::DescSource d;
    d.kind = dt::DescSource::Kind::kSetPointer;
    d.sgpr = dyn;
    d.offset = binding * 16;
    return d;
  };
  abi.float_constants = ubo(f.pixel ? ST::kConstantBufferFloatPixel
                                    : ST::kConstantBufferFloatVertex);
  abi.bool_loop_constants = ubo(ST::kConstantBufferBoolLoop);
  abi.system_constants = ubo(ST::kConstantBufferSystem);
  abi.fetch_constants = ubo(ST::kConstantBufferFetch);
  const xps360_dt::UserSgpr& s0 = t.sets[ST::kDescriptorSetSharedMemoryAndEdram];
  if (s0.idx >= 0) {
    if (s0.count != 1) { why = "shared memory set pointer not 32-bit"; return false; }
    abi.shared_memory.kind = dt::DescSource::Kind::kSetPointer;
    abi.shared_memory.sgpr = uint8_t(base + s0.idx);
    abi.shared_memory.offset = 0;
  } else if (f.vertex_fetch) {
    why = "template without the shared memory set";
    return false;
  }
  const xps360_dt::UserSgpr& st =
      t.sets[f.pixel ? ST::kDescriptorSetTexturesPixel : ST::kDescriptorSetTexturesVertex];
  if (st.idx >= 0) {
    abi.textures.sgpr = uint8_t(base + st.idx);
    abi.textures.offset = 0;
    if (st.count == 1) abi.textures.kind = dt::DescSource::Kind::kSetPointer;
    else if (st.count == 2) abi.textures.kind = dt::DescSource::Kind::kUserSgpr;
    else { why = "texture set pointer size"; return false; }
  } else if (f.textures) {
    why = "template without the texture set";
    return false;
  }
  abi.image_binding_bytes = 64;
  abi.sampler_binding_bytes = 16;
  // [dt-j] Domain shader (tessellation evaluation) classes.
  const bool tes =
      !f.pixel && xe::gpu::Shader::IsHostVertexShaderTypeDomain(
                      ST::Modification(f.modification).vertex.host_vertex_shader_type);
  if (tes) {
    if (!t.is_ngg || !t.ngg_passthrough || t.ngg_culling || t.has_prolog ||
        t.merged_separately || !t.export_prim_id) {
      why = "TES template not the NGG pass-through form (prim ID, no culling):";
      if (!t.is_ngg) why += " not NGG";
      if (!t.ngg_passthrough) why += " not passthrough";
      if (t.ngg_culling) why += " NGG culling";
      if (t.merged_separately) why += " merged separately";
      if (!t.export_prim_id) why += " no prim ID export";
      return false;
    }
    if (t.lds_size) { why = "TES template uses LDS"; return false; }
    if (t.ud[kUdTcsOffchipLayout].idx < 0) {
      why = "TES template without TCS_OFFCHIP_LAYOUT";
      return false;
    }
    if (t.main()[R::kInfoWritesPointSize]) {
      why = "TES template writes gl_PointSize";
      return false;
    }
    if (!TesLoadsKnown(t)) {
      why = "TES template input loads not the known form";
      return false;
    }
    abi.first_free_sgpr = uint8_t(base + t.num_user_sgprs);
    abi.first_free_vgpr = 9;  // v0-v4 NGG, v5-v8 u, v, rel patch, patch ID
    abi.vs.tes = true;
    abi.vs.sgpr_tcs_offchip_layout = int8_t(base + t.ud[kUdTcsOffchipLayout].idx);
  }
  if (!f.pixel) {
    if (tes) goto vs_params;  // [dt-j] the VS frame checks are not the TES's
    if (!t.is_ngg || t.ngg_passthrough || t.ngg_culling || t.has_prolog ||
        t.merged_separately || !t.export_prim_id) {
      // [dt-c] The exact form, for the log (the console's driver compiles an
      // unlinked VS with <= 8 / 12 params with NGG culling).
      why = "VS template not the NGG form (prim ID, no culling / prolog):";
      if (!t.is_ngg) why += " not NGG";
      if (t.ngg_passthrough) why += " passthrough";
      if (t.ngg_culling) why += " NGG culling";
      if (t.has_prolog) why += " vertex prolog";
      if (t.merged_separately) why += " merged separately";
      if (!t.export_prim_id) why += " no prim ID export";
      return false;
    }
    if (t.ud[R::kUdNggState].idx < 0 || t.ud[R::kUdVsBaseVertex].idx < 0) {
      why = "VS template without NGG state / base vertex";
      return false;
    }
    if (t.main()[R::kInfoWritesPointSize]) {
      why = "VS template writes gl_PointSize";
      return false;
    }
    abi.first_free_sgpr = uint8_t(base + t.num_user_sgprs);
    abi.first_free_vgpr = 9;  // v0-v4 NGG, v5-v8 vertex inputs
    abi.vs.sgpr_ngg_state = int8_t(base + t.ud[R::kUdNggState].idx);
    abi.vs.sgpr_base_vertex = int8_t(base + t.ud[R::kUdVsBaseVertex].idx);
  vs_params:
    abi.vs.export_prim_id = true;
    abi.vs.prim_id_param = t.param_offset[kSlotPrimitiveId];
    if (abi.vs.prim_id_param >= 32) { why = "no primitive ID param"; return false; }
    uint32_t params = 1;
    for (uint32_t slot = 0; slot < R::kVaryingSlotMax; ++slot) {
      const uint8_t p = t.param_offset[slot];
      const bool exported = p < 32;
      // [dt-c] An unlinked VS also exports its clip / cull distances as
      // params (RADV export_clip_cull_dists; no Edge PS reads them): taken,
      // the tail writes them (W6 clip_param).
      if (slot == kSlotClipDist0 || slot == kSlotClipDist1) {
        const uint32_t half = slot - kSlotClipDist0;
        if (!exported) continue;
        if (!((f.clip_cull_mask >> (4 * half)) & 0xF)) {
          why = "VS template exports a clip / cull param the stage does not";
          return false;
        }
        abi.vs.clip_param[half] = p;
        ++params;
        continue;
      }
      bool want = slot == kSlotPrimitiveId;
      if (slot >= R::kVaryingSlotVar0 && slot < R::kVaryingSlotVar0 + 16)
        want = (f.interp_mask >> (slot - R::kVaryingSlotVar0)) & 1;
      if (slot == R::kVaryingSlotVar0 + 16) want = f.point;
      if (exported != want) {
        why = std::string(exported ? "VS template exports a param the stage does not"
                                   : "VS template lacks a param of the stage") +
              " (slot " + std::to_string(slot) + ")";
        return false;
      }
      if (!exported || slot == kSlotPrimitiveId) continue;
      ++params;
      if (slot == R::kVaryingSlotVar0 + 16) abi.vs.point_param = p;
      else abi.vs.interp_param[slot - R::kVaryingSlotVar0] = p;
    }
    if (params != t.param_exports) { why = "VS param count"; return false; }
    const uint32_t cm = uint32_t(t.main()[R::kInfoClipDistMask]) |
                        uint32_t(t.main()[R2::kInfoCullDistMask]);
    if (cm != f.clip_cull_mask) { why = "VS clip / cull distances differ"; return false; }
    abi.vs.clip_cull_pos_mask = uint8_t(cm);
    return true;
  }
  // Pixel shader.
  // [dt-e] RADV gives a PS an epilog only when it writes a colour target
  // (radv_nir_shader_info: has_epilog && colors_written): a class with no
  // target written (depth-only passes) has none - the direct code then
  // exports MRTZ / null itself (TemplateAbi::Ps::no_epilog).
  const bool no_epi = !t.has_epilog && t.Get<uint32_t>(R::kInfoPsColorsWritten) == 0;
  if ((!t.has_epilog || t.ud[R::kUdEpilogPc].idx < 0) && !no_epi) {
    why = "PS template without epilog";
    return false;
  }
  if (t.ps_input_ena != t.cfg_ps_input_ena) { why = "PS input enable differs"; return false; }
  // Sample rate: the template carries Edge's construct for it (a Sample-
  // decorated FragCoord when IsSampleRate); the driver's uses_sample_shading
  // bit does not follow that construct, so it is not compared.
  if (t.Bit(R2::kInfoPsEarlyFragmentTestByte, R2::kInfoPsEarlyFragmentTestBit) != f.early) {
    why = "PS template early fragment tests differ";
    return false;
  }
  if (t.Bit(R2::kInfoPsWritesMemoryByte, R2::kInfoPsWritesMemoryBit) ||
      t.Bit(R::kInfoPsPopsByte, R::kInfoPsPopsBit) ||
      t.Bit(R2::kInfoPsPostDepthCoverageByte, R2::kInfoPsPostDepthCoverageBit) ||
      t.Bit(R::kInfoPsPrimIdInputByte, R::kInfoPsPrimIdInputBit) ||
      t.Bit(R::kInfoPsHasPcoordByte, R::kInfoPsHasPcoordBit) ||
      t.Bit(R::kInfoPsWritesStencilByte, R::kInfoPsWritesStencilBit)) {
    why = "PS template: memory / POPS / prim ID / point coord / stencil";
    return false;
  }
  const bool mrtz = t.Bit(R::kInfoPsWritesZByte, R::kInfoPsWritesZBit) ||
                    t.Bit(R::kInfoPsWritesSampleMaskByte, R::kInfoPsWritesSampleMaskBit);
  if (mrtz && !no_epi && !t.Bit(R::kInfoPsMrtzViaEpilogByte, R::kInfoPsMrtzViaEpilogBit)) {
    why = "PS template exports depth / mask itself";
    return false;
  }
  const uint32_t inputs = t.Get<uint32_t>(R::kInfoPsInputMask);
  const uint32_t want_inputs = f.interp_mask | (f.point ? (1u << 16) : 0);
  if (uint32_t(__builtin_popcount(inputs)) != t.Get<uint32_t>(R::kInfoPsNumInputs)) {
    why = "PS template has non-VAR inputs";
    return false;
  }
  if (inputs != want_inputs) { why = "PS template inputs differ (DCE)"; return false; }
  const uint32_t ena = t.ps_input_ena;
  if ((inputs & 0xFFFF) && !(ena & 2)) { why = "PS template without persp_center"; return false; }
  if ((f.centroid & inputs) && !(ena & 4)) { why = "PS template without persp_centroid"; return false; }
  abi.first_free_sgpr = uint8_t(t.num_user_sgprs + 1);
  abi.first_free_vgpr = uint8_t(xps360_dt::PsInputVgprCount(ena));
  abi.ps.sgpr_prim_mask = int8_t(t.num_user_sgprs);
  abi.ps.sgpr_epilog_pc = no_epi ? int8_t(-1) : t.ud[R::kUdEpilogPc].idx;
  abi.ps.no_epilog = no_epi;
  abi.ps.epilog_pc_hi = abi.address32_hi;
  abi.ps.sgpr_ps_state = t.ud[R::kUdPsState].idx;
  auto vg = [&](uint32_t bit) -> uint8_t {
    return (ena >> bit & 1) ? uint8_t(xps360_dt::PsInputVgpr(ena, bit)) : 0xFF;
  };
  abi.ps.vgpr_persp_center = vg(1);
  abi.ps.vgpr_persp_centroid = vg(2);
  abi.ps.vgpr_pos_z = vg(10);
  abi.ps.vgpr_front_face = vg(12);
  abi.ps.vgpr_sample_coverage = vg(14);
  abi.ps.vgpr_pos_fixed = vg(15);
  for (uint32_t i = 0; i < 16; ++i)
    if (inputs >> i & 1) abi.ps.interp_attr[i] = uint8_t(Rank(inputs, i));
  if (f.point) abi.ps.point_coord_attr = uint8_t(Rank(inputs, 16));
  return true;
}

// The stage's code against its template (epilog key, kill).
inline bool CheckStage(const Template& t, const Iface& f, const dt::StageCode& sc,
                       std::string& why) {
  if (!f.pixel) return true;
  const uint32_t cw = t.Get<uint32_t>(R::kInfoPsColorsWritten);
  uint32_t targets = 0;
  for (uint32_t k = 0; k < 8; ++k)
    if ((cw >> (4 * k)) & 0xF) targets |= 1u << k;
  if (targets != sc.ps_color_targets) { why = "PS colour targets differ from the template"; return false; }
  if (t.Bit(R::kInfoPsWritesZByte, R::kInfoPsWritesZBit) != sc.ps_exports_depth) {
    why = "PS depth export differs from the template";
    return false;
  }
  if (t.Bit(R::kInfoPsWritesSampleMaskByte, R::kInfoPsWritesSampleMaskBit) !=
      sc.ps_exports_sample_mask) {
    why = "PS sample mask export differs from the template";
    return false;
  }
  if (t.can_discard != sc.uses_kill) { why = "PS kill differs from the template"; return false; }
  return true;
}

// Edge's binding lists (the command processor writes descriptors by them)
// against the fetch emitter's.
inline bool SameBindings(const xe::gpu::SpirvShader& real, const dtf::FetchEmitter& fe,
                         std::string& why) {
  const auto& rt = real.GetTextureBindingsAfterTranslation();
  const auto& rs = real.GetSamplerBindingsAfterTranslation();
  const auto& dt_ = fe.texture_bindings();
  const auto& ds = fe.sampler_bindings();
  if (rt.size() != dt_.size() || rs.size() != ds.size()) {
    why = "binding lists differ (count)";
    return false;
  }
  for (size_t i = 0; i < rt.size(); ++i) {
    if (rt[i].fetch_constant != dt_[i].fetch_constant ||
        rt[i].dimension != dt_[i].dimension ||
        bool(rt[i].is_signed) != dt_[i].is_signed) {
      why = "texture binding lists differ";
      return false;
    }
  }
  for (size_t i = 0; i < rs.size(); ++i) {
    if (rs[i].fetch_constant != ds[i].fetch_constant ||
        rs[i].mag_filter != ds[i].mag || rs[i].min_filter != ds[i].min ||
        rs[i].mip_filter != ds[i].mip || rs[i].aniso_filter != ds[i].aniso) {
      why = "sampler binding lists differ";
      return false;
    }
  }
  return true;
}

// Edge's console configuration for the direct translator.
inline dt::TranslatorOptions MakeOptions(
    const xe::gpu::SpirvShaderTranslator::Features& features,
    bool msaa_2x_attachments, bool fsi, bool precise_interpolation,
    uint32_t scale_x, uint32_t scale_y, bool direct_memexport = false) {
  dt::TranslatorOptions o;
  o.full_draw_index_uint32 = features.full_draw_index_uint32;
  o.native_2x_msaa_with_attachments = msaa_2x_attachments;
  o.precise_barycentric = precise_interpolation && features.fragment_shader_barycentric;
  o.edram_fsi = fsi;
  o.draw_resolution_scale_x = scale_x;
  o.draw_resolution_scale_y = scale_y;
  o.direct_fetch = true;
  o.fetch.scale_x = scale_x;
  o.fetch.scale_y = scale_y;
  // dt-c: W7 memexport (dtm::MxEmitter) only with ps5_direct_memexport.
  o.direct_memexport = direct_memexport;
  return o;
}

struct Made {
  std::vector<uint8_t> blob;
  uint32_t instructions = 0, vgprs = 0, sgprs = 0;
};

// Translates |translation| (of a private analysed copy of the shader) for
// the template; |real| = the game's shader (its binding lists), may be the
// same object. Refusal reasons are short, stable strings (log counters).
inline bool MakeDirect(dt::DirectTranslator& tr, const Template& t,
                       const dt::TemplateAbi& abi, const Iface& f,
                       xe::gpu::Shader::Translation& translation,
                       const xe::gpu::SpirvShader& real, Made& out,
                       std::string& why) {
  tr.set_abi(abi);
  tr.TranslateAnalyzedShader(translation);
  const dt::StageCode& sc = tr.result();
  if (sc.error) { why = sc.error; return false; }
  if (!CheckStage(t, f, sc, why)) return false;
  if (!SameBindings(real, tr.fetch_emitter(), why)) return false;
  if (tr.fetch_emitter().texture_bindings().size() != f.textures ||
      tr.fetch_emitter().sampler_bindings().size() != f.samplers) {
    why = "binding counts differ from the layout";
    return false;
  }
  if (sc.float_mode != (f.pixel ? 0xC0 : 0xC3) || t.float_mode != sc.float_mode) {
    why = "float mode differs from the template";
    return false;
  }
  if (sc.num_vgprs > 256) { why = "over 256 VGPRs"; return false; }
  out.instructions = sc.stats.instrs;
  out.vgprs = sc.num_vgprs;
  out.sgprs = sc.num_sgprs;
  if (!xps360_dt::BuildBlob(t, sc.code, sc.num_vgprs, sc.num_sgprs, out.blob)) {
    why = "blob";
    return false;
  }
  return true;
}

// ------------------------------------------------------------------------
// Pixel-shader templates are written here, not taken from a game shader:
// the driver drops interpolator inputs a shader never reads (dead code), so
// a real shader's template would not fit the next shader of its class (PC
// check: 85 % of the classes). The synthetic one reads every input of the
// class, the constants and (with textures) the texture set, and has Edge's
// execution modes for the class (early fragment tests / DepthReplacing /
// DepthLess / sample rate as Edge decides them) and the depth / sample mask
// / colour exports and discard of the direct code (dtw, written from
// Edge's); CheckStage then compares the driver's view of it with the code.
struct PsFlags {
  uint32_t colors = 0;  // colour targets exported
  bool depth = false, sample_mask = false, discard = false;
  bool depth_less = false;
};

// What the direct code of |translation| exports (a translation with a
// stand-in ABI; the flags do not depend on the ABI).
inline bool DryRunPs(dt::DirectTranslator& tr, const Iface& f,
                     xe::gpu::Shader::Translation& translation, PsFlags& out,
                     std::string& why) {
  dt::TemplateAbi a;
  a.first_free_sgpr = 16;
  a.first_free_vgpr = 16;
  a.address32_hi = 2;
  dt::DescSource d;
  d.kind = dt::DescSource::Kind::kSetPointer;
  d.sgpr = 3;
  a.float_constants = a.bool_loop_constants = a.system_constants = a.fetch_constants = d;
  a.textures = d;
  a.textures.sgpr = 4;
  a.ps.sgpr_prim_mask = 5;
  a.ps.sgpr_epilog_pc = 6;
  a.ps.epilog_pc_hi = 2;
  a.ps.vgpr_persp_center = 0;
  a.ps.vgpr_persp_centroid = 2;
  a.ps.vgpr_pos_z = 4;
  a.ps.vgpr_front_face = 5;
  a.ps.vgpr_sample_coverage = 6;
  a.ps.vgpr_pos_fixed = 7;
  const uint32_t inputs = f.interp_mask | (f.point ? (1u << 16) : 0);
  for (uint32_t i = 0; i < 16; ++i)
    if (inputs >> i & 1) a.ps.interp_attr[i] = uint8_t(Rank(inputs, i));
  if (f.point) a.ps.point_coord_attr = uint8_t(Rank(inputs, 16));
  tr.set_abi(a);
  tr.TranslateAnalyzedShader(translation);
  const dt::StageCode& sc = tr.result();
  if (sc.error) { why = sc.error; return false; }
  out.colors = sc.ps_color_targets;
  out.depth = sc.ps_exports_depth;
  out.sample_mask = sc.ps_exports_sample_mask;
  out.discard = sc.uses_kill;
  using Mod = xe::gpu::SpirvShaderTranslator::Modification;
  Mod m(f.modification);
  out.depth_less = out.depth && f.sample_rate &&
                   m.pixel.depth_stencil_mode == Mod::DepthStencilMode::kFloat24Truncating;
  return true;
}

class SpvOut {
 public:
  uint32_t Id() { return next_++; }
  void Op(std::vector<uint32_t>& to, uint32_t op, std::initializer_list<uint32_t> a) {
    to.push_back((uint32_t(a.size() + 1) << 16) | op);
    to.insert(to.end(), a.begin(), a.end());
  }
  void OpV(std::vector<uint32_t>& to, uint32_t op, const std::vector<uint32_t>& a) {
    to.push_back((uint32_t(a.size() + 1) << 16) | op);
    to.insert(to.end(), a.begin(), a.end());
  }
  static std::vector<uint32_t> Str(const char* s) {
    std::vector<uint32_t> o((std::strlen(s) + 4) / 4, 0);
    std::memcpy(o.data(), s, std::strlen(s));
    return o;
  }
  std::vector<uint32_t> Finish() {
    std::vector<uint32_t> o = {0x07230203u, 0x00010000u, 0, next_, 0};
    for (auto* s : {&caps, &ext, &mem, &entry, &modes, &decor, &types, &body})
      o.insert(o.end(), s->begin(), s->end());
    return o;
  }
  std::vector<uint32_t> caps, ext, mem, entry, modes, decor, types, body;

 private:
  uint32_t next_ = 1;
};

// The SPIR-V of the synthetic pixel-shader template of class |f|.
inline std::vector<uint32_t> SyntheticPsTemplate(const Iface& f, const PsFlags& fl) {
  using ST = xe::gpu::SpirvShaderTranslator;
  SpvOut s;
  auto& T = s.types;
  auto& B = s.body;
  const uint32_t main = s.Id();
  s.Op(s.caps, 17, {1});     // Shader
  s.Op(s.caps, 17, {4465});  // DenormFlushToZero
  s.Op(s.caps, 17, {4466});  // SignedZeroInfNanPreserve
  s.Op(s.caps, 17, {4467});  // RoundingModeRTE
  s.OpV(s.ext, 10, SpvOut::Str("SPV_KHR_float_controls"));
  if (fl.discard) {
    s.Op(s.caps, 17, {5379});
    s.OpV(s.ext, 10, SpvOut::Str("SPV_EXT_demote_to_helper_invocation"));
  }
  if (f.sample_rate) s.Op(s.caps, 17, {35});  // SampleRateShading
  s.Op(s.mem, 14, {0, 1});
  const uint32_t t_void = s.Id(), t_fn = s.Id(), t_f32 = s.Id(), t_v4 = s.Id(),
                 t_v3 = s.Id(), t_i32 = s.Id(), t_bool = s.Id();
  s.Op(T, 19, {t_void});
  s.Op(T, 33, {t_fn, t_void});
  s.Op(T, 22, {t_f32, 32});
  s.Op(T, 23, {t_v4, t_f32, 4});
  s.Op(T, 23, {t_v3, t_f32, 3});
  s.Op(T, 21, {t_i32, 32, 1});
  s.Op(T, 20, {t_bool});
  auto ptr = [&](uint32_t sc, uint32_t type) {
    uint32_t id = s.Id();
    s.Op(T, 32, {id, sc, type});
    return id;
  };
  auto var = [&](uint32_t p, uint32_t sc) {
    uint32_t id = s.Id();
    s.Op(T, 59, {p, id, sc});
    return id;
  };
  auto cf = [&](float v) {
    uint32_t b, id = s.Id();
    std::memcpy(&b, &v, 4);
    s.Op(T, 43, {t_f32, id, b});
    return id;
  };
  const uint32_t c0 = cf(0.0f), c1 = cf(1.0f);
  const uint32_t ci0 = s.Id();
  s.Op(T, 43, {t_i32, ci0, 0});
  const uint32_t ci1 = s.Id();
  s.Op(T, 43, {t_i32, ci1, 1});
  const uint32_t zero4 = s.Id();
  s.Op(T, 44, {t_v4, zero4, c0, c0, c0, c0});
  const uint32_t p_in_v4 = ptr(1, t_v4), p_out_v4 = ptr(3, t_v4),
                 p_in_bool = ptr(1, t_bool), p_out_f32 = ptr(3, t_f32);
  std::vector<uint32_t> iface, inputs;
  for (uint32_t i = 0; i < 17; ++i) {
    const bool in = i < 16 ? (f.interp_mask >> i & 1) != 0 : f.point;
    if (!in) continue;
    uint32_t v = var(p_in_v4, 1);
    s.Op(s.decor, 71, {v, 30, i});
    if (i < 16 && (f.centroid >> i & 1)) s.Op(s.decor, 71, {v, 16});
    inputs.push_back(v);
    iface.push_back(v);
  }
  const uint32_t fc = var(p_in_v4, 1);
  s.Op(s.decor, 71, {fc, 11, 15});
  if (f.sample_rate) s.Op(s.decor, 71, {fc, 17});
  iface.push_back(fc);
  const uint32_t ff = var(p_in_bool, 1);
  s.Op(s.decor, 71, {ff, 11, 17});
  iface.push_back(ff);
  uint32_t outs[8] = {};
  for (uint32_t k = 0; k < 8; ++k) {
    if (!(fl.colors >> k & 1)) continue;
    outs[k] = var(p_out_v4, 3);
    s.Op(s.decor, 71, {outs[k], 30, k});
    iface.push_back(outs[k]);
  }
  uint32_t depth = 0, mask = 0, p_out_i32 = 0;
  if (fl.depth) {
    depth = var(p_out_f32, 3);
    s.Op(s.decor, 71, {depth, 11, 22});
    iface.push_back(depth);
  }
  if (fl.sample_mask) {
    const uint32_t arr = s.Id();
    s.Op(T, 28, {arr, t_i32, ci1});
    const uint32_t p_arr = ptr(3, arr);
    p_out_i32 = ptr(3, t_i32);
    mask = var(p_arr, 3);
    s.Op(s.decor, 71, {mask, 11, 20});
    iface.push_back(mask);
  }
  // Constants (set 1, the system constants binding): the dynamic-descriptor
  // pointer.
  const uint32_t t_blk = s.Id();
  s.Op(T, 30, {t_blk, t_v4});
  s.Op(s.decor, 71, {t_blk, 2});
  s.Op(s.decor, 72, {t_blk, 0, 35, 0});
  const uint32_t p_blk = ptr(2, t_blk), p_u_v4 = ptr(2, t_v4);
  const uint32_t ubo = var(p_blk, 2);
  s.Op(s.decor, 71, {ubo, 34, uint32_t(ST::kDescriptorSetConstants)});
  s.Op(s.decor, 71, {ubo, 33, uint32_t(ST::kConstantBufferSystem)});
  uint32_t img = 0, smp = 0, t_img = 0, t_smp = 0, t_si = 0;
  if (f.textures && f.samplers) {
    t_img = s.Id();
    s.Op(T, 25, {t_img, t_f32, 1, 0, 1, 0, 1, 0});  // 2D array, sampled
    t_smp = s.Id();
    s.Op(T, 26, {t_smp});
    t_si = s.Id();
    s.Op(T, 27, {t_si, t_img});
    img = var(ptr(0, t_img), 0);
    smp = var(ptr(0, t_smp), 0);
    s.Op(s.decor, 71, {img, 34, uint32_t(ST::kDescriptorSetTexturesPixel)});
    s.Op(s.decor, 71, {img, 33, 0});
    s.Op(s.decor, 71, {smp, 34, uint32_t(ST::kDescriptorSetTexturesPixel)});
    s.Op(s.decor, 71, {smp, 33, f.textures});
  }
  std::vector<uint32_t> ep = {4, main};
  for (uint32_t w : SpvOut::Str("main")) ep.push_back(w);
  ep.insert(ep.end(), iface.begin(), iface.end());
  s.OpV(s.entry, 15, ep);
  s.Op(s.modes, 16, {main, 7});
  if (f.early) s.Op(s.modes, 16, {main, 9});
  if (fl.depth) s.Op(s.modes, 16, {main, 12});
  if (fl.depth_less) s.Op(s.modes, 16, {main, 15});
  s.Op(s.modes, 16, {main, 4460, 32});
  s.Op(s.modes, 16, {main, 4461, 32});
  s.Op(s.modes, 16, {main, 4462, 32});
  // Body: every input / builtin / constant / texel summed into the outputs.
  s.Op(B, 54, {t_void, main, 0, t_fn});
  s.Op(B, 248, {s.Id()});
  uint32_t acc = zero4;
  auto add = [&](uint32_t v) {
    uint32_t r = s.Id();
    s.Op(B, 129, {t_v4, r, acc, v});
    acc = r;
  };
  for (uint32_t v : inputs) {
    uint32_t l = s.Id();
    s.Op(B, 61, {t_v4, l, v});
    add(l);
  }
  {
    uint32_t l = s.Id();
    s.Op(B, 61, {t_v4, l, fc});
    add(l);
    uint32_t b = s.Id(), x = s.Id(), v = s.Id();
    s.Op(B, 61, {t_bool, b, ff});
    s.Op(B, 169, {t_f32, x, b, c1, c0});
    s.Op(B, 80, {t_v4, v, x, x, x, x});
    add(v);
    uint32_t pc = s.Id(), u = s.Id();
    s.Op(B, 65, {p_u_v4, pc, ubo, ci0});
    s.Op(B, 61, {t_v4, u, pc});
    add(u);
  }
  if (img) {
    uint32_t li = s.Id(), ls = s.Id(), si = s.Id(), co = s.Id(), r = s.Id();
    s.Op(B, 61, {t_img, li, img});
    s.Op(B, 61, {t_smp, ls, smp});
    s.Op(B, 86, {t_si, si, li, ls});
    s.Op(B, 79, {t_v3, co, acc, acc, 0, 1, 2});
    s.Op(B, 88, {t_v4, r, si, co, 2, c0});  // Lod 0
    add(r);
  }
  if (fl.discard) {
    uint32_t x = s.Id(), c = s.Id(), l1 = s.Id(), l2 = s.Id();
    s.Op(B, 81, {t_f32, x, acc, 0});
    s.Op(B, 184, {t_bool, c, x, c0});
    s.Op(B, 247, {l2, 0});
    s.Op(B, 250, {c, l1, l2});
    s.Op(B, 248, {l1});
    s.Op(B, 5380, {});
    s.Op(B, 249, {l2});
    s.Op(B, 248, {l2});
  }
  for (uint32_t k = 0; k < 8; ++k)
    if (outs[k]) s.Op(B, 62, {outs[k], acc});
  if (depth) {
    uint32_t z = s.Id();
    s.Op(B, 81, {t_f32, z, acc, 2});
    s.Op(B, 62, {depth, z});
  }
  if (mask) {
    uint32_t w = s.Id(), i = s.Id(), p = s.Id();
    s.Op(B, 81, {t_f32, w, acc, 3});
    s.Op(B, 110, {t_i32, i, w});
    s.Op(B, 65, {p_out_i32, p, mask, ci0});
    s.Op(B, 62, {p, i});
  }
  s.Op(B, 253, {});
  s.Op(B, 56, {});
  return s.Finish();
}

// ------------------------------------------------------------------------
// [dt-c] Vertex-shader templates are written here too. The console's driver
// (RADV, use_ngg_culling on gfx10.3) compiles an unlinked VS with NGG
// culling when it has at most nggc_max_ps_params (8 / 12) params: the
// direct code is written for the non-culling NGG frame, so 85-100 % of the
// VS classes were refused on the console ("not the NGG form: NGG culling";
// the PC check ran with RADV_DEBUG=nonggc). radv_consider_culling() never
// culls a shader that reads SubgroupLocalInvocationId (the ID changes after
// culling): the synthetic template reads it into every output, so the
// driver builds the plain NGG form (implicit primitive ID, no culling).
// Interface as Edge's (fixed locations): gl_VertexIndex, interpolator i at
// location i, point size (float) / point coordinates (vec2) at location 16,
// gl_PerVertex {Position, ClipDistance[n], CullDistance[n]}, the constants
// (set 1, the system binding), shared memory (set 0 binding 0) when the
// class fetches vertices, the vertex texture set when it has textures; float
// controls as Edge's VS (RTZ, denormals flushed: float mode 0xC3).
inline std::vector<uint32_t> SyntheticVsTemplate(const Iface& f) {
  using ST = xe::gpu::SpirvShaderTranslator;
  using Mod = ST::Modification;
  const Mod m(f.modification);
  const bool point_list = m.vertex.host_vertex_shader_type ==
                          xe::gpu::Shader::HostVertexShaderType::kPointListAsTriangleStrip;
  const uint32_t n = m.vertex.user_clip_plane_count;
  const bool cull = m.vertex.user_clip_plane_cull;
  const uint32_t nclip = cull ? 0 : n;
  const uint32_t ncull = (cull ? n : 0) + (m.vertex.vertex_kill_and ? 1 : 0);
  SpvOut s;
  auto& T = s.types;
  auto& B = s.body;
  const uint32_t main = s.Id();
  s.Op(s.caps, 17, {1});     // Shader
  if (nclip) s.Op(s.caps, 17, {32});  // ClipDistance
  if (ncull) s.Op(s.caps, 17, {33});  // CullDistance
  s.Op(s.caps, 17, {61});    // GroupNonUniform
  s.Op(s.caps, 17, {4465});  // DenormFlushToZero
  s.Op(s.caps, 17, {4466});  // SignedZeroInfNanPreserve
  s.Op(s.caps, 17, {4468});  // RoundingModeRTZ
  s.OpV(s.ext, 10, SpvOut::Str("SPV_KHR_float_controls"));
  s.Op(s.mem, 14, {0, 1});
  const uint32_t t_void = s.Id(), t_fn = s.Id(), t_f32 = s.Id(), t_v4 = s.Id(),
                 t_v3 = s.Id(), t_v2 = s.Id(), t_i32 = s.Id(), t_u32 = s.Id(),
                 t_iv3 = s.Id();
  s.Op(T, 19, {t_void});
  s.Op(T, 33, {t_fn, t_void});
  s.Op(T, 22, {t_f32, 32});
  s.Op(T, 23, {t_v4, t_f32, 4});
  s.Op(T, 23, {t_v3, t_f32, 3});
  s.Op(T, 23, {t_v2, t_f32, 2});
  s.Op(T, 21, {t_i32, 32, 1});
  s.Op(T, 21, {t_u32, 32, 0});
  s.Op(T, 23, {t_iv3, t_i32, 3});
  auto ptr = [&](uint32_t sc, uint32_t type) {
    uint32_t id = s.Id();
    s.Op(T, 32, {id, sc, type});
    return id;
  };
  auto var = [&](uint32_t p, uint32_t sc) {
    uint32_t id = s.Id();
    s.Op(T, 59, {p, id, sc});
    return id;
  };
  auto cu = [&](uint32_t v) {
    uint32_t id = s.Id();
    s.Op(T, 43, {t_u32, id, v});
    return id;
  };
  const uint32_t c0f = s.Id();
  s.Op(T, 43, {t_f32, c0f, 0});
  const uint32_t ci0 = s.Id();
  s.Op(T, 43, {t_i32, ci0, 0});
  std::vector<uint32_t> iface;
  // Inputs: gl_VertexIndex, gl_SubgroupLocalInvocationID.
  const uint32_t vi = var(ptr(1, t_i32), 1);
  s.Op(s.decor, 71, {vi, 11, 42});
  iface.push_back(vi);
  const uint32_t sid = var(ptr(1, t_u32), 1);
  s.Op(s.decor, 71, {sid, 11, 41});
  iface.push_back(sid);
  // Outputs.
  const uint32_t p_out_v4 = ptr(3, t_v4);
  std::vector<uint32_t> interps;
  for (uint32_t i = 0; i < 16; ++i) {
    if (!(f.interp_mask >> i & 1)) continue;
    uint32_t v = var(p_out_v4, 3);
    s.Op(s.decor, 71, {v, 30, i});
    interps.push_back(v);
    iface.push_back(v);
  }
  uint32_t point_var = 0;
  if (f.point) {
    point_var = var(ptr(3, point_list ? t_v2 : t_f32), 3);
    s.Op(s.decor, 71, {point_var, 30, 16});
    iface.push_back(point_var);
  }
  std::vector<uint32_t> members = {t_v4};
  uint32_t m_clip = 0, m_cull = 0;
  if (nclip) {
    const uint32_t a = s.Id();
    s.Op(T, 28, {a, t_f32, cu(nclip)});
    m_clip = uint32_t(members.size());
    members.push_back(a);
  }
  if (ncull) {
    const uint32_t a = s.Id();
    s.Op(T, 28, {a, t_f32, cu(ncull)});
    m_cull = uint32_t(members.size());
    members.push_back(a);
  }
  const uint32_t t_pv = s.Id();
  {
    std::vector<uint32_t> a = {t_pv};
    a.insert(a.end(), members.begin(), members.end());
    s.OpV(T, 30, a);
  }
  s.Op(s.decor, 71, {t_pv, 2});                 // Block
  s.Op(s.decor, 72, {t_pv, 0, 11, 0});          // Position
  if (nclip) s.Op(s.decor, 72, {t_pv, m_clip, 11, 3});
  if (ncull) s.Op(s.decor, 72, {t_pv, m_cull, 11, 4});
  const uint32_t pv = var(ptr(3, t_pv), 3);
  iface.push_back(pv);
  // Constants: set 1, the system binding (the dynamic-descriptor pointer).
  const uint32_t t_blk = s.Id();
  s.Op(T, 30, {t_blk, t_v4});
  s.Op(s.decor, 71, {t_blk, 2});
  s.Op(s.decor, 72, {t_blk, 0, 35, 0});
  const uint32_t p_u_v4 = ptr(2, t_v4);
  const uint32_t ubo = var(ptr(2, t_blk), 2);
  s.Op(s.decor, 71, {ubo, 34, uint32_t(ST::kDescriptorSetConstants)});
  s.Op(s.decor, 71, {ubo, 33, uint32_t(ST::kConstantBufferSystem)});
  // Shared memory: set 0 binding 0, uint[] (storage buffer); also for a
  // memexport class (W7 stores through the same set).
  uint32_t ssbo = 0, p_sb_u32 = 0;
  if (f.vertex_fetch || f.memexport) {
    const uint32_t t_ra = s.Id();
    s.Op(T, 29, {t_ra, t_u32});
    s.Op(s.decor, 71, {t_ra, 6, 4});            // ArrayStride 4
    const uint32_t t_sb = s.Id();
    s.Op(T, 30, {t_sb, t_ra});
    s.Op(s.decor, 71, {t_sb, 2});               // Block
    s.Op(s.decor, 72, {t_sb, 0, 35, 0});
    s.Op(s.decor, 72, {t_sb, 0, 24});           // NonWritable
    p_sb_u32 = ptr(12, t_u32);
    ssbo = var(ptr(12, t_sb), 12);
    s.Op(s.decor, 71, {ssbo, 34, uint32_t(ST::kDescriptorSetSharedMemoryAndEdram)});
    s.Op(s.decor, 71, {ssbo, 33, 0});
  }
  // Vertex textures: image binding 0 (2D array), sampler binding |textures|.
  uint32_t img = 0, smp = 0, t_img = 0, t_smp = 0, t_si = 0;
  if (f.textures) {
    t_img = s.Id();
    s.Op(T, 25, {t_img, t_f32, 1, 0, 1, 0, 1, 0});
    img = var(ptr(0, t_img), 0);
    s.Op(s.decor, 71, {img, 34, uint32_t(ST::kDescriptorSetTexturesVertex)});
    s.Op(s.decor, 71, {img, 33, 0});
    if (f.samplers) {
      t_smp = s.Id();
      s.Op(T, 26, {t_smp});
      t_si = s.Id();
      s.Op(T, 27, {t_si, t_img});
      smp = var(ptr(0, t_smp), 0);
      s.Op(s.decor, 71, {smp, 34, uint32_t(ST::kDescriptorSetTexturesVertex)});
      s.Op(s.decor, 71, {smp, 33, f.textures});
    }
  }
  std::vector<uint32_t> ep = {0, main};  // Vertex
  for (uint32_t w : SpvOut::Str("main")) ep.push_back(w);
  ep.insert(ep.end(), iface.begin(), iface.end());
  s.OpV(s.entry, 15, ep);
  s.Op(s.modes, 16, {main, 4460, 32});  // DenormFlushToZero
  s.Op(s.modes, 16, {main, 4461, 32});  // SignedZeroInfNanPreserve
  s.Op(s.modes, 16, {main, 4463, 32});  // RoundingModeRTZ
  // Body.
  s.Op(B, 54, {t_void, main, 0, t_fn});
  s.Op(B, 248, {s.Id()});
  auto splat = [&](uint32_t x) {
    uint32_t v = s.Id();
    s.Op(B, 80, {t_v4, v, x, x, x, x});
    return v;
  };
  uint32_t acc;
  {
    uint32_t pc = s.Id(), u = s.Id();
    s.Op(B, 65, {p_u_v4, pc, ubo, ci0});
    s.Op(B, 61, {t_v4, u, pc});
    acc = u;
  }
  auto add = [&](uint32_t v) {
    uint32_t r = s.Id();
    s.Op(B, 129, {t_v4, r, acc, v});
    acc = r;
  };
  const uint32_t idx = s.Id(), fi = s.Id(), sv = s.Id(), fs = s.Id();
  s.Op(B, 61, {t_i32, idx, vi});
  s.Op(B, 111, {t_f32, fi, idx});   // OpConvertSToF
  add(splat(fi));
  s.Op(B, 61, {t_u32, sv, sid});
  s.Op(B, 112, {t_f32, fs, sv});    // OpConvertUToF
  add(splat(fs));
  if (ssbo) {
    uint32_t pc = s.Id(), w = s.Id(), x = s.Id();
    s.Op(B, 65, {p_sb_u32, pc, ssbo, ci0, idx});
    s.Op(B, 61, {t_u32, w, pc});
    s.Op(B, 124, {t_f32, x, w});    // OpBitcast
    add(splat(x));
  }
  if (img) {
    uint32_t li = s.Id(), r = s.Id();
    s.Op(B, 61, {t_img, li, img});
    if (smp) {
      uint32_t ls = s.Id(), si = s.Id(), co = s.Id();
      s.Op(B, 61, {t_smp, ls, smp});
      s.Op(B, 86, {t_si, si, li, ls});
      s.Op(B, 79, {t_v3, co, acc, acc, 0, 1, 2});
      s.Op(B, 88, {t_v4, r, si, co, 2, c0f});   // Lod 0
    } else {
      uint32_t co = s.Id();
      s.Op(B, 80, {t_iv3, co, idx, idx, ci0});
      s.Op(B, 95, {t_v4, r, li, co, 2, ci0});   // OpImageFetch, Lod 0
    }
    add(r);
  }
  for (uint32_t v : interps) s.Op(B, 62, {v, acc});
  if (point_var) {
    uint32_t x = s.Id();
    if (point_list) s.Op(B, 79, {t_v2, x, acc, acc, 0, 1});
    else s.Op(B, 81, {t_f32, x, acc, 0});
    s.Op(B, 62, {point_var, x});
  }
  {
    uint32_t pp = s.Id();
    s.Op(B, 65, {p_out_v4, pp, pv, ci0});
    s.Op(B, 62, {pp, acc});
  }
  const uint32_t p_out_f32 = (nclip || ncull) ? ptr(3, t_f32) : 0;
  auto dists = [&](uint32_t member, uint32_t count) {
    for (uint32_t k = 0; k < count; ++k) {
      uint32_t x = s.Id(), pp = s.Id();
      s.Op(B, 81, {t_f32, x, acc, k & 3});
      s.Op(B, 65, {p_out_f32, pp, pv, cu(member), cu(k)});
      s.Op(B, 62, {pp, x});
    }
  };
  if (nclip) dists(m_clip, nclip);
  if (ncull) dists(m_cull, ncull);
  s.Op(B, 253, {});
  s.Op(B, 56, {});
  std::vector<uint32_t> out = s.Finish();
  out[1] = 0x00010300u;  // SPIR-V 1.3 (GroupNonUniform)
  return out;
}

// ------------------------------------------------------------------------
// [dt-j] Domain-shader (tessellation evaluation) templates, written like the
// VS ones: Edge's TES interface (spirv_shader_translator.cc
// StartVertexOrTessEvalShaderBeforeMain: xe_in_control_point_index float[n]
// at location 0 - n = 3 / 4 for the CP-indexed triangle / quad domains, 1
// for the patch-indexed ones - and gl_TessCoord; Edge's execution modes:
// Triangles / Quads, SpacingEqual for discrete tessellation else
// SpacingFractionalEven, VertexOrderCw), the outputs / constants / shared
// memory / vertex textures of the VS template, float controls as Edge's VS.
// It reads SubgroupLocalInvocationId into every output, so the driver never
// builds the NGG culling form (radv_consider_culling), and every control
// point, so its code shows the ring loads TesLoadsKnown checks.
inline uint32_t TesControlPoints(const Iface& f) {
  using HT = xe::gpu::Shader::HostVertexShaderType;
  const auto t =
      xe::gpu::SpirvShaderTranslator::Modification(f.modification).vertex.host_vertex_shader_type;
  return t == HT::kTriangleDomainCPIndexed ? 3u : t == HT::kQuadDomainCPIndexed ? 4u : 1u;
}

inline std::vector<uint32_t> SyntheticTesTemplate(const Iface& f) {
  using ST = xe::gpu::SpirvShaderTranslator;
  using Mod = ST::Modification;
  using HT = xe::gpu::Shader::HostVertexShaderType;
  const Mod m(f.modification);
  const HT ht = m.vertex.host_vertex_shader_type;
  const bool quad = ht == HT::kQuadDomainCPIndexed || ht == HT::kQuadDomainPatchIndexed;
  const uint32_t ncp = TesControlPoints(f);
  const uint32_t n = m.vertex.user_clip_plane_count;
  const bool cull = m.vertex.user_clip_plane_cull;
  const uint32_t nclip = cull ? 0 : n;
  const uint32_t ncull = (cull ? n : 0) + (m.vertex.vertex_kill_and ? 1 : 0);
  SpvOut s;
  auto& T = s.types;
  auto& B = s.body;
  const uint32_t main = s.Id();
  s.Op(s.caps, 17, {1});     // Shader
  s.Op(s.caps, 17, {3});     // Tessellation
  if (nclip) s.Op(s.caps, 17, {32});
  if (ncull) s.Op(s.caps, 17, {33});
  s.Op(s.caps, 17, {61});    // GroupNonUniform
  s.Op(s.caps, 17, {4465});  // DenormFlushToZero
  s.Op(s.caps, 17, {4466});  // SignedZeroInfNanPreserve
  s.Op(s.caps, 17, {4468});  // RoundingModeRTZ
  s.OpV(s.ext, 10, SpvOut::Str("SPV_KHR_float_controls"));
  s.Op(s.mem, 14, {0, 1});
  const uint32_t t_void = s.Id(), t_fn = s.Id(), t_f32 = s.Id(), t_v4 = s.Id(),
                 t_v3 = s.Id(), t_i32 = s.Id(), t_u32 = s.Id(), t_iv3 = s.Id();
  s.Op(T, 19, {t_void});
  s.Op(T, 33, {t_fn, t_void});
  s.Op(T, 22, {t_f32, 32});
  s.Op(T, 23, {t_v4, t_f32, 4});
  s.Op(T, 23, {t_v3, t_f32, 3});
  s.Op(T, 21, {t_i32, 32, 1});
  s.Op(T, 21, {t_u32, 32, 0});
  s.Op(T, 23, {t_iv3, t_i32, 3});
  auto ptr = [&](uint32_t sc, uint32_t type) {
    uint32_t id = s.Id();
    s.Op(T, 32, {id, sc, type});
    return id;
  };
  auto var = [&](uint32_t p, uint32_t sc) {
    uint32_t id = s.Id();
    s.Op(T, 59, {p, id, sc});
    return id;
  };
  auto cu = [&](uint32_t v) {
    uint32_t id = s.Id();
    s.Op(T, 43, {t_u32, id, v});
    return id;
  };
  auto ci = [&](uint32_t v) {
    uint32_t id = s.Id();
    s.Op(T, 43, {t_i32, id, v});
    return id;
  };
  const uint32_t c0f = s.Id();
  s.Op(T, 43, {t_f32, c0f, 0});
  const uint32_t ci0 = ci(0);
  std::vector<uint32_t> iface;
  // Inputs: control point indices (location 0), gl_TessCoord,
  // gl_SubgroupLocalInvocationID.
  const uint32_t t_cpa = s.Id();
  s.Op(T, 28, {t_cpa, t_f32, cu(ncp)});
  const uint32_t cpv = var(ptr(1, t_cpa), 1);
  s.Op(s.decor, 71, {cpv, 30, 0});
  iface.push_back(cpv);
  const uint32_t tc = var(ptr(1, t_v3), 1);
  s.Op(s.decor, 71, {tc, 11, 13});
  iface.push_back(tc);
  const uint32_t sid = var(ptr(1, t_u32), 1);
  s.Op(s.decor, 71, {sid, 11, 41});
  iface.push_back(sid);
  // Outputs (as the VS template).
  const uint32_t p_out_v4 = ptr(3, t_v4);
  std::vector<uint32_t> interps;
  for (uint32_t i = 0; i < 16; ++i) {
    if (!(f.interp_mask >> i & 1)) continue;
    uint32_t v = var(p_out_v4, 3);
    s.Op(s.decor, 71, {v, 30, i});
    interps.push_back(v);
    iface.push_back(v);
  }
  uint32_t point_var = 0;
  if (f.point) {
    point_var = var(ptr(3, t_f32), 3);
    s.Op(s.decor, 71, {point_var, 30, 16});
    iface.push_back(point_var);
  }
  std::vector<uint32_t> members = {t_v4};
  uint32_t m_clip = 0, m_cull = 0;
  if (nclip) {
    const uint32_t a = s.Id();
    s.Op(T, 28, {a, t_f32, cu(nclip)});
    m_clip = uint32_t(members.size());
    members.push_back(a);
  }
  if (ncull) {
    const uint32_t a = s.Id();
    s.Op(T, 28, {a, t_f32, cu(ncull)});
    m_cull = uint32_t(members.size());
    members.push_back(a);
  }
  const uint32_t t_pv = s.Id();
  {
    std::vector<uint32_t> a = {t_pv};
    a.insert(a.end(), members.begin(), members.end());
    s.OpV(T, 30, a);
  }
  s.Op(s.decor, 71, {t_pv, 2});
  s.Op(s.decor, 72, {t_pv, 0, 11, 0});
  if (nclip) s.Op(s.decor, 72, {t_pv, m_clip, 11, 3});
  if (ncull) s.Op(s.decor, 72, {t_pv, m_cull, 11, 4});
  const uint32_t pv = var(ptr(3, t_pv), 3);
  iface.push_back(pv);
  const uint32_t t_blk = s.Id();
  s.Op(T, 30, {t_blk, t_v4});
  s.Op(s.decor, 71, {t_blk, 2});
  s.Op(s.decor, 72, {t_blk, 0, 35, 0});
  const uint32_t p_u_v4 = ptr(2, t_v4);
  const uint32_t ubo = var(ptr(2, t_blk), 2);
  s.Op(s.decor, 71, {ubo, 34, uint32_t(ST::kDescriptorSetConstants)});
  s.Op(s.decor, 71, {ubo, 33, uint32_t(ST::kConstantBufferSystem)});
  uint32_t ssbo = 0, p_sb_u32 = 0;
  if (f.vertex_fetch || f.memexport) {
    const uint32_t t_ra = s.Id();
    s.Op(T, 29, {t_ra, t_u32});
    s.Op(s.decor, 71, {t_ra, 6, 4});
    const uint32_t t_sb = s.Id();
    s.Op(T, 30, {t_sb, t_ra});
    s.Op(s.decor, 71, {t_sb, 2});
    s.Op(s.decor, 72, {t_sb, 0, 35, 0});
    s.Op(s.decor, 72, {t_sb, 0, 24});
    p_sb_u32 = ptr(12, t_u32);
    ssbo = var(ptr(12, t_sb), 12);
    s.Op(s.decor, 71, {ssbo, 34, uint32_t(ST::kDescriptorSetSharedMemoryAndEdram)});
    s.Op(s.decor, 71, {ssbo, 33, 0});
  }
  uint32_t img = 0, smp = 0, t_img = 0, t_smp = 0, t_si = 0;
  if (f.textures) {
    t_img = s.Id();
    s.Op(T, 25, {t_img, t_f32, 1, 0, 1, 0, 1, 0});
    img = var(ptr(0, t_img), 0);
    s.Op(s.decor, 71, {img, 34, uint32_t(ST::kDescriptorSetTexturesVertex)});
    s.Op(s.decor, 71, {img, 33, 0});
    if (f.samplers) {
      t_smp = s.Id();
      s.Op(T, 26, {t_smp});
      t_si = s.Id();
      s.Op(T, 27, {t_si, t_img});
      smp = var(ptr(0, t_smp), 0);
      s.Op(s.decor, 71, {smp, 34, uint32_t(ST::kDescriptorSetTexturesVertex)});
      s.Op(s.decor, 71, {smp, 33, f.textures});
    }
  }
  std::vector<uint32_t> ep = {2, main};  // TessellationEvaluation
  for (uint32_t w : SpvOut::Str("main")) ep.push_back(w);
  ep.insert(ep.end(), iface.begin(), iface.end());
  s.OpV(s.entry, 15, ep);
  s.Op(s.modes, 16, {main, quad ? 24u : 22u});  // Quads / Triangles
  s.Op(s.modes, 16, {main, m.vertex.tessellation_mode ==
                                   xe::gpu::xenos::TessellationMode::kDiscrete
                               ? 1u    // SpacingEqual
                               : 2u});  // SpacingFractionalEven
  s.Op(s.modes, 16, {main, 4});         // VertexOrderCw
  s.Op(s.modes, 16, {main, 4460, 32});
  s.Op(s.modes, 16, {main, 4461, 32});
  s.Op(s.modes, 16, {main, 4463, 32});
  s.Op(B, 54, {t_void, main, 0, t_fn});
  s.Op(B, 248, {s.Id()});
  auto splat = [&](uint32_t x) {
    uint32_t v = s.Id();
    s.Op(B, 80, {t_v4, v, x, x, x, x});
    return v;
  };
  uint32_t acc;
  {
    uint32_t pc = s.Id(), u = s.Id();
    s.Op(B, 65, {p_u_v4, pc, ubo, ci0});
    s.Op(B, 61, {t_v4, u, pc});
    acc = u;
  }
  auto add = [&](uint32_t v) {
    uint32_t r = s.Id();
    s.Op(B, 129, {t_v4, r, acc, v});
    acc = r;
  };
  const uint32_t sv = s.Id(), fs = s.Id(), idx = s.Id();
  s.Op(B, 61, {t_u32, sv, sid});
  s.Op(B, 112, {t_f32, fs, sv});  // OpConvertUToF
  add(splat(fs));
  s.Op(B, 124, {t_i32, idx, sv});  // OpBitcast
  {
    uint32_t l = s.Id();
    s.Op(B, 61, {t_v3, l, tc});
    for (uint32_t k = 0; k < 3; ++k) {
      uint32_t x = s.Id();
      s.Op(B, 81, {t_f32, x, l, k});
      add(splat(x));
    }
  }
  const uint32_t p_in_f32 = ptr(1, t_f32);
  for (uint32_t i = 0; i < ncp; ++i) {
    uint32_t pc = s.Id(), x = s.Id();
    s.Op(B, 65, {p_in_f32, pc, cpv, ci(i)});
    s.Op(B, 61, {t_f32, x, pc});
    add(splat(x));
  }
  if (ssbo) {
    uint32_t pc = s.Id(), w = s.Id(), x = s.Id();
    s.Op(B, 65, {p_sb_u32, pc, ssbo, ci0, sv});
    s.Op(B, 61, {t_u32, w, pc});
    s.Op(B, 124, {t_f32, x, w});
    add(splat(x));
  }
  if (img) {
    uint32_t li = s.Id(), r = s.Id();
    s.Op(B, 61, {t_img, li, img});
    if (smp) {
      uint32_t ls = s.Id(), si = s.Id(), co = s.Id();
      s.Op(B, 61, {t_smp, ls, smp});
      s.Op(B, 86, {t_si, si, li, ls});
      s.Op(B, 79, {t_v3, co, acc, acc, 0, 1, 2});
      s.Op(B, 88, {t_v4, r, si, co, 2, c0f});
    } else {
      uint32_t co = s.Id();
      s.Op(B, 80, {t_iv3, co, idx, idx, ci0});
      s.Op(B, 95, {t_v4, r, li, co, 2, ci0});
    }
    add(r);
  }
  for (uint32_t v : interps) s.Op(B, 62, {v, acc});
  if (point_var) {
    uint32_t x = s.Id();
    s.Op(B, 81, {t_f32, x, acc, 0});
    s.Op(B, 62, {point_var, x});
  }
  {
    uint32_t pp = s.Id();
    s.Op(B, 65, {p_out_v4, pp, pv, ci0});
    s.Op(B, 62, {pp, acc});
  }
  const uint32_t p_out_f32 = (nclip || ncull) ? ptr(3, t_f32) : 0;
  auto dists = [&](uint32_t member, uint32_t count) {
    for (uint32_t k = 0; k < count; ++k) {
      uint32_t x = s.Id(), pp = s.Id();
      s.Op(B, 81, {t_f32, x, acc, k & 3});
      s.Op(B, 65, {p_out_f32, pp, pv, cu(member), cu(k)});
      s.Op(B, 62, {pp, x});
    }
  };
  if (nclip) dists(m_clip, nclip);
  if (ncull) dists(m_cull, ncull);
  s.Op(B, 253, {});
  s.Op(B, 56, {});
  std::vector<uint32_t> out = s.Finish();
  out[1] = 0x00010300u;
  return out;
}

}  // namespace xps360_dtb

#endif  // XENIA_GPU_XPS360_DT_TMPL_H_
