/**
 * XPS360 dt-a: the direct translator's core, shared by the console probe
 * (gpu/vulkan/xps360_dt_probe.inc) and the PC check (K:/hydroid-work/tmp/dta).
 * No Vulkan and no emulator types in here:
 *  - SPIR-V of the probe's own three shaders (pass-through VS, constant-colour
 *    PS, interpolator-show PS), written word by word;
 *  - an RDNA2 (gfx10.3) instruction encoder, wave64;
 *  - the template route: read a RADV shader-object blob
 *    (vkGetShaderBinaryDataEXT), put other machine code into its main binary
 *    (code, VGPR count, RSRC1), recompute its BLAKE3, write the blob that
 *    vkCreateShadersEXT(VK_SHADER_CODE_TYPE_BINARY_EXT) takes;
 *  - the direct code of the sanity shaders (from the template's own ABI:
 *    user SGPR places read from the blob's shader info).
 * Field offsets of the pinned driver's structs: gpu/xps360_dt_radv.h
 * (generated from the p3i Mesa tree by K:/hydroid-work/tmp/dta/dtoff.c).
 */
#ifndef XENIA_GPU_XPS360_DT_CORE_H_
#define XENIA_GPU_XPS360_DT_CORE_H_

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "xenia/gpu/xps360_dt_radv.h"

extern "C" void _mesa_blake3_compute(const void* data, size_t size,
                                     unsigned char out[32]);

namespace xps360_dt {

// ============================================================ SPIR-V writer
class SpvWriter {
 public:
  uint32_t Id() { return next_++; }
  // One instruction into a section.
  static void Op(std::vector<uint32_t>& to, uint32_t opcode,
                 std::initializer_list<uint32_t> args) {
    to.push_back((uint32_t(args.size() + 1) << 16) | opcode);
    to.insert(to.end(), args.begin(), args.end());
  }
  static void OpV(std::vector<uint32_t>& to, uint32_t opcode,
                  const std::vector<uint32_t>& args) {
    to.push_back((uint32_t(args.size() + 1) << 16) | opcode);
    to.insert(to.end(), args.begin(), args.end());
  }
  static std::vector<uint32_t> Str(const char* s) {
    std::vector<uint32_t> out;
    size_t n = std::strlen(s) + 1;
    out.resize((n + 3) / 4, 0);
    std::memcpy(out.data(), s, n);
    return out;
  }
  uint32_t F(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    uint32_t id = Id();
    Op(types, 43, {t_f32, id, bits});
    return id;
  }
  uint32_t Vec4(float a, float b, float c, float d) {
    uint32_t x = F(a), y = F(b), z = F(c), w = F(d);
    uint32_t id = Id();
    Op(types, 44, {t_vec4, id, x, y, z, w});
    return id;
  }
  std::vector<uint32_t> Finish() {
    std::vector<uint32_t> out = {0x07230203u, 0x00010000u, 0, next_, 0};
    for (auto* s : {&head, &decor, &types, &body}) {
      out.insert(out.end(), s->begin(), s->end());
    }
    return out;
  }
  void Types() {
    t_void = Id();
    Op(types, 19, {t_void});
    t_fn = Id();
    Op(types, 33, {t_fn, t_void});
    t_f32 = Id();
    Op(types, 22, {t_f32, 32});
    t_vec4 = Id();
    Op(types, 23, {t_vec4, t_f32, 4});
    t_i32 = Id();
    Op(types, 21, {t_i32, 32, 1});
    t_bool = Id();
    Op(types, 20, {t_bool});
    t_bvec4 = Id();
    Op(types, 23, {t_bvec4, t_bool, 4});
    t_out_vec4 = Id();
    Op(types, 32, {t_out_vec4, 3, t_vec4});
    t_in_vec4 = Id();
    Op(types, 32, {t_in_vec4, 1, t_vec4});
    t_in_i32 = Id();
    Op(types, 32, {t_in_i32, 1, t_i32});
  }

  std::vector<uint32_t> head, decor, types, body;
  uint32_t t_void = 0, t_fn = 0, t_f32 = 0, t_vec4 = 0, t_i32 = 0, t_bool = 0,
           t_bvec4 = 0, t_out_vec4 = 0, t_in_vec4 = 0, t_in_i32 = 0;

 private:
  uint32_t next_ = 1;
};

// The probe's vertex data: vertex v of the one full-screen triangle
// (-1,-1) (3,-1) (-1,3) writes interpolator i = kInterp[i][v]. Mixed signs,
// magnitudes, exact zeros (row 13), huge (14) and tiny (15) values.
inline void ProbeInterpolator(uint32_t i, uint32_t v, float out[4]) {
  if (i == 13) {
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    if (v == 1) out[1] = 1.0f;
    return;
  }
  if (i == 14) {
    const float big[3] = {1.0e20f, -3.0e19f, 7.0e18f};
    for (uint32_t c = 0; c < 4; ++c) out[c] = big[(v + c) % 3] * float(c + 1);
    return;
  }
  if (i == 15) {
    const float tiny[3] = {1.0e-20f, -2.5e-21f, 4.0e-19f};
    for (uint32_t c = 0; c < 4; ++c) out[c] = tiny[(v + c) % 3] * float(c + 1);
    return;
  }
  for (uint32_t c = 0; c < 4; ++c) {
    const float base = float(int(i * 7 + c * 3 + v * 5) % 11 - 5);
    out[c] = base * (0.37f + 0.11f * float(c)) + (v == 2 ? 0.625f : -0.125f) +
             float(i) * 0.0625f;
  }
}
constexpr uint32_t kProbeInterpolators = 16;
constexpr float kProbeConstColor[4] = {0.25f, -1.5f, 3.0f, 1.0f};

// Pass-through VS: position from the vertex index, 16 vec4 outputs at
// locations 0..15 (the fixed interface of the ss translators).
inline std::vector<uint32_t> ProbeVertexSpirv() {
  SpvWriter s;
  const uint32_t glmain = s.Id();
  s.Types();
  const uint32_t c1 = s.Id(), c2 = s.Id();
  SpvWriter::Op(s.types, 43, {s.t_i32, c1, 1});
  SpvWriter::Op(s.types, 43, {s.t_i32, c2, 2});
  const uint32_t f3 = s.F(3.0f), fm1 = s.F(-1.0f), fh = s.F(0.5f),
                 f1 = s.F(1.0f);
  uint32_t k[kProbeInterpolators][3];
  for (uint32_t i = 0; i < kProbeInterpolators; ++i) {
    for (uint32_t v = 0; v < 3; ++v) {
      float x[4];
      ProbeInterpolator(i, v, x);
      k[i][v] = s.Vec4(x[0], x[1], x[2], x[3]);
    }
  }
  const uint32_t pos = s.Id(), vid = s.Id();
  SpvWriter::Op(s.types, 59, {s.t_out_vec4, pos, 3});
  SpvWriter::Op(s.types, 59, {s.t_in_i32, vid, 1});
  uint32_t outs[kProbeInterpolators];
  for (uint32_t i = 0; i < kProbeInterpolators; ++i) {
    outs[i] = s.Id();
    SpvWriter::Op(s.types, 59, {s.t_out_vec4, outs[i], 3});
    SpvWriter::Op(s.decor, 71, {outs[i], 30, i});
  }
  SpvWriter::Op(s.decor, 71, {pos, 11, 0});   // BuiltIn Position
  SpvWriter::Op(s.decor, 71, {vid, 11, 42});  // BuiltIn VertexIndex
  SpvWriter::Op(s.head, 17, {1});             // Capability Shader
  SpvWriter::Op(s.head, 14, {0, 1});          // Logical GLSL450
  std::vector<uint32_t> ep = {0, glmain};
  for (uint32_t w : SpvWriter::Str("main")) ep.push_back(w);
  ep.push_back(pos);
  ep.push_back(vid);
  for (uint32_t i = 0; i < kProbeInterpolators; ++i) ep.push_back(outs[i]);
  SpvWriter::OpV(s.head, 15, ep);
  auto& b = s.body;
  SpvWriter::Op(b, 54, {s.t_void, glmain, 0, s.t_fn});
  SpvWriter::Op(b, 248, {s.Id()});
  const uint32_t v = s.Id(), is1 = s.Id(), is2 = s.Id(), x = s.Id(),
                 y = s.Id(), p = s.Id(), b1 = s.Id(), b2 = s.Id();
  SpvWriter::Op(b, 61, {s.t_i32, v, vid});
  SpvWriter::Op(b, 170, {s.t_bool, is1, v, c1});
  SpvWriter::Op(b, 170, {s.t_bool, is2, v, c2});
  SpvWriter::Op(b, 169, {s.t_f32, x, is1, f3, fm1});
  SpvWriter::Op(b, 169, {s.t_f32, y, is2, f3, fm1});
  SpvWriter::Op(b, 80, {s.t_vec4, p, x, y, fh, f1});
  SpvWriter::Op(b, 62, {pos, p});
  SpvWriter::Op(b, 80, {s.t_bvec4, b1, is1, is1, is1, is1});
  SpvWriter::Op(b, 80, {s.t_bvec4, b2, is2, is2, is2, is2});
  for (uint32_t i = 0; i < kProbeInterpolators; ++i) {
    const uint32_t t = s.Id(), u = s.Id();
    SpvWriter::Op(b, 169, {s.t_vec4, t, b2, k[i][2], k[i][0]});
    SpvWriter::Op(b, 169, {s.t_vec4, u, b1, k[i][1], t});
    SpvWriter::Op(b, 62, {outs[i], u});
  }
  SpvWriter::Op(b, 253, {});
  SpvWriter::Op(b, 56, {});
  return s.Finish();
}

// Fragment shaders of the probe: |show| = out_i = interpolator i (i < 4),
// else out0 = kProbeConstColor.
inline std::vector<uint32_t> ProbeFragmentSpirv(bool show) {
  SpvWriter s;
  const uint32_t glmain = s.Id();
  s.Types();
  const uint32_t n = show ? 4 : 1;
  uint32_t outs[4] = {}, ins[4] = {};
  for (uint32_t i = 0; i < n; ++i) {
    outs[i] = s.Id();
    SpvWriter::Op(s.types, 59, {s.t_out_vec4, outs[i], 3});
    SpvWriter::Op(s.decor, 71, {outs[i], 30, i});
    if (show) {
      ins[i] = s.Id();
      SpvWriter::Op(s.types, 59, {s.t_in_vec4, ins[i], 1});
      SpvWriter::Op(s.decor, 71, {ins[i], 30, i});
    }
  }
  const uint32_t color =
      show ? 0
           : s.Vec4(kProbeConstColor[0], kProbeConstColor[1],
                    kProbeConstColor[2], kProbeConstColor[3]);
  SpvWriter::Op(s.head, 17, {1});
  SpvWriter::Op(s.head, 14, {0, 1});
  std::vector<uint32_t> ep = {4, glmain};
  for (uint32_t w : SpvWriter::Str("main")) ep.push_back(w);
  for (uint32_t i = 0; i < n; ++i) {
    ep.push_back(outs[i]);
    if (show) ep.push_back(ins[i]);
  }
  SpvWriter::OpV(s.head, 15, ep);
  SpvWriter::Op(s.head, 16, {glmain, 7});  // OriginUpperLeft
  auto& b = s.body;
  SpvWriter::Op(b, 54, {s.t_void, glmain, 0, s.t_fn});
  SpvWriter::Op(b, 248, {s.Id()});
  for (uint32_t i = 0; i < n; ++i) {
    if (show) {
      const uint32_t v = s.Id();
      SpvWriter::Op(b, 61, {s.t_vec4, v, ins[i]});
      SpvWriter::Op(b, 62, {outs[i], v});
    } else {
      SpvWriter::Op(b, 62, {outs[i], color});
    }
  }
  SpvWriter::Op(b, 253, {});
  SpvWriter::Op(b, 56, {});
  return s.Finish();
}

// ============================================================ the template
namespace R = xps360_dt_radv;

struct UserSgpr {
  int8_t idx = -1;
  uint8_t count = 0;
};

// The main binary of a shader-object blob and what the direct code needs
// from its shader info / config. Everything is read; nothing is assumed.
struct Template {
  bool ok = false;
  std::string error;
  std::vector<uint8_t> blob;   // the whole vkGetShaderBinaryDataEXT blob
  size_t main_offset = 0;      // of the main radv_shader_binary in |blob|
  uint32_t main_size = 0;
  // From the binary.
  uint32_t stage = 0, wave_size = 0;
  uint32_t num_vgprs = 0, num_sgprs = 0, lds_size = 0, scratch = 0;
  uint32_t float_mode = 0, rsrc1 = 0, rsrc2 = 0;
  uint32_t ps_input_ena = 0, ps_input_addr = 0, cfg_ps_input_ena = 0;
  uint32_t code_size = 0, exec_size = 0;
  uint32_t desc_set_used = 0;
  uint64_t inline_push_mask = 0;
  bool is_ngg = false, ngg_passthrough = false, ngg_culling = false,
       has_epilog = false, has_prolog = false, loads_dyn_offsets = false,
       loads_dyn_offset_addr = false, loads_push = false, merged_separately = false,
       export_prim_id = false, can_discard = false;
  uint32_t param_exports = 0;
  uint8_t param_offset[R::kVaryingSlotMax] = {};
  UserSgpr sets[R::kMaxSets];
  UserSgpr ud[R::kMaxUd];
  uint32_t num_user_sgprs = 0;  // highest end of any user SGPR location
  std::vector<uint32_t> code;   // the template's own code (exec part)

  const uint8_t* main() const { return blob.data() + main_offset; }
  template <typename T>
  T Get(uint32_t off) const {
    T v;
    std::memcpy(&v, main() + off, sizeof(T));
    return v;
  }
  bool Bit(uint32_t byte, uint32_t bit) const {
    return (main()[byte] >> bit) & 1;
  }
};

inline bool ParseTemplate(const void* data, size_t size, uint32_t want_stage,
                          Template& t) {
  t = Template();
  const uint8_t* p = static_cast<const uint8_t*>(data);
  t.blob.assign(p, p + size);
  // uuid, metadata, has_main, blake3, size, binary
  const size_t head = R::kUuidSize + R::kMetadataSize;
  if (size < head + 4 + R::kBlake3Size + 4 + R::kLegacySize) {
    t.error = "blob too small";
    return false;
  }
  uint32_t has_main;
  std::memcpy(&has_main, p + head, 4);
  if (has_main != 1) {
    t.error = "no main binary";
    return false;
  }
  std::memcpy(&t.main_size, p + head + 4 + R::kBlake3Size, 4);
  t.main_offset = head + 4 + R::kBlake3Size + 4;
  if (t.main_offset + t.main_size > size || t.main_size < R::kLegacySize) {
    t.error = "main binary size";
    return false;
  }
  if (t.Get<uint32_t>(R::kType) != 0) {
    t.error = "not a legacy binary";
    return false;
  }
  if (t.Get<uint32_t>(R::kTotalSize) != t.main_size) {
    t.error = "total_size mismatch (struct layout?)";
    return false;
  }
  t.stage = t.main()[R::kInfoStageByte];
  t.wave_size = t.main()[R::kInfoWaveSize];
  if (t.stage != want_stage) {
    t.error = "stage " + std::to_string(t.stage);
    return false;
  }
  if (t.wave_size != 32 && t.wave_size != 64) {
    t.error = "wave size " + std::to_string(t.wave_size);
    return false;
  }
  t.num_sgprs = t.Get<uint32_t>(R::kCfgNumSgprs);
  t.num_vgprs = t.Get<uint32_t>(R::kCfgNumVgprs);
  t.lds_size = t.Get<uint32_t>(R::kCfgLdsSize);
  t.scratch = t.Get<uint32_t>(R::kCfgScratch);
  t.float_mode = t.Get<uint32_t>(R::kCfgFloatMode);
  t.rsrc1 = t.Get<uint32_t>(R::kCfgRsrc1);
  t.rsrc2 = t.Get<uint32_t>(R::kCfgRsrc2);
  t.cfg_ps_input_ena = t.Get<uint32_t>(R::kCfgSpiPsInputEna);
  t.ps_input_ena = t.Get<uint32_t>(R::kInfoPsInputEna);
  t.ps_input_addr = t.Get<uint32_t>(R::kInfoPsInputAddr);
  t.desc_set_used = t.Get<uint32_t>(R::kInfoDescSetUsed);
  t.inline_push_mask = t.Get<uint64_t>(R::kInfoInlinePushMask);
  t.is_ngg = t.Bit(R::kInfoIsNggByte, R::kInfoIsNggBit);
  t.ngg_passthrough =
      t.Bit(R::kInfoIsNggPassthroughByte, R::kInfoIsNggPassthroughBit);
  t.ngg_culling = t.Bit(R::kInfoHasNggCullingByte, R::kInfoHasNggCullingBit);
  t.has_epilog = t.Bit(R::kInfoPsHasEpilogByte, R::kInfoPsHasEpilogBit);
  t.can_discard = t.Bit(R::kInfoPsCanDiscardByte, R::kInfoPsCanDiscardBit);
  t.has_prolog = t.Bit(R::kInfoVsHasPrologByte, R::kInfoVsHasPrologBit);
  t.loads_dyn_offsets =
      t.Bit(R::kInfoLoadsDynOffsetsByte, R::kInfoLoadsDynOffsetsBit);
  t.loads_dyn_offset_addr =
      t.Bit(R::kInfoLoadsDynOffAddrByte, R::kInfoLoadsDynOffAddrBit);
  t.loads_push = t.Bit(R::kInfoLoadsPushConstsByte, R::kInfoLoadsPushConstsBit);
  t.merged_separately =
      t.Bit(R::kInfoMergedSeparatelyByte, R::kInfoMergedSeparatelyBit);
  t.export_prim_id = t.main()[R::kInfoExportPrimId] != 0;
  t.param_exports = t.main()[R::kInfoParamExports];
  std::memcpy(t.param_offset, t.main() + R::kInfoParamOffsets,
              R::kVaryingSlotMax);
  t.num_user_sgprs = 0;
  for (uint32_t i = 0; i < R::kMaxSets; ++i) {
    t.sets[i].idx = int8_t(t.main()[R::kInfoUdDescSets + i * 2]);
    t.sets[i].count = t.main()[R::kInfoUdDescSets + i * 2 + 1];
    if (t.sets[i].idx >= 0) {
      t.num_user_sgprs =
          std::max<uint32_t>(t.num_user_sgprs, t.sets[i].idx + t.sets[i].count);
    }
  }
  for (uint32_t i = 0; i < R::kMaxUd; ++i) {
    t.ud[i].idx = int8_t(t.main()[R::kInfoUdShaderData + i * 2]);
    t.ud[i].count = t.main()[R::kInfoUdShaderData + i * 2 + 1];
    if (t.ud[i].idx >= 0) {
      t.num_user_sgprs =
          std::max<uint32_t>(t.num_user_sgprs, t.ud[i].idx + t.ud[i].count);
    }
  }
  t.code_size = t.Get<uint32_t>(R::kLegCodeSize);
  t.exec_size = t.Get<uint32_t>(R::kLegExecSize);
  const uint32_t stats = t.Get<uint32_t>(R::kLegStatsSize);
  if (R::kLegData + stats + t.code_size > t.main_size || t.exec_size > t.code_size) {
    t.error = "code sizes";
    return false;
  }
  t.code.resize(t.exec_size / 4);
  std::memcpy(t.code.data(), t.main() + R::kLegData + stats, t.exec_size & ~3u);
  t.ok = true;
  return true;
}

// The blob with |code| as the main binary's code. num_vgprs: what the code
// uses (rounded up here); the template's float mode, LDS, scratch, user SGPR
// layout and shader info stay. Its IR / disassembly / statistics / debug
// sections are dropped (sizes 0). |blob_out| is ready for
// vkCreateShadersEXT(BINARY).
inline bool BuildBlob(const Template& t, const std::vector<uint32_t>& code,
                      uint32_t num_vgprs, uint32_t num_sgprs,
                      std::vector<uint8_t>& blob_out) {
  // gfx10 instruction prefetch reads past the end: s_code_end padding to a
  // 64-byte line plus three more lines (what ACO appends).
  std::vector<uint32_t> padded = code;
  const uint32_t exec_bytes = uint32_t(code.size() * 4);
  while ((padded.size() * 4) % 64) padded.push_back(0xBF9F0000u);
  for (int i = 0; i < 48; ++i) padded.push_back(0xBF9F0000u);
  const uint32_t code_bytes = uint32_t(padded.size() * 4);
  const uint32_t main_size = R::kLegacySize + code_bytes;
  std::vector<uint8_t> main(main_size, 0);
  std::memcpy(main.data(), t.main(), R::kLegacySize);
  auto put = [&](uint32_t off, uint32_t v) { std::memcpy(&main[off], &v, 4); };
  const uint32_t granule = t.wave_size == 32 ? 8 : 4;
  uint32_t vgprs = std::max<uint32_t>(num_vgprs, 1);
  vgprs = (vgprs + 7) & ~7u;
  if (vgprs > 256) return false;
  // The input VGPRs the hardware loads are counted by the driver at create.
  put(R::kCfgNumVgprs, vgprs);
  put(R::kCfgNumSgprs, std::max(num_sgprs, t.num_sgprs));
  put(R::kCfgRsrc1, (t.rsrc1 & ~0x3Fu) | ((vgprs - 1) / granule));
  put(R::kTotalSize, main_size);
  put(R::kLegCodeSize, code_bytes);
  put(R::kLegExecSize, exec_bytes);
  put(R::kLegIrSize, 0);
  put(R::kLegDisasmSize, 0);
  put(R::kLegStatsSize, 0);
  put(R::kLegDebugInfoSize, 0);
  std::memcpy(&main[R::kLegData], padded.data(), code_bytes);
  unsigned char hash[32];
  _mesa_blake3_compute(main.data(), main.size(), hash);
  // Prefix (uuid, metadata, has_main) + new hash + size + binary + the rest
  // of the template blob (other variants, geometry-as-compute data) as is.
  const size_t prefix = R::kUuidSize + R::kMetadataSize + 4;
  // The next blob field is a uint32, read 4-aligned (blob_read_uint32): the
  // template's padding after its main binary is skipped; ours ends aligned.
  const size_t rest = std::min(t.blob.size(),
                               (t.main_offset + t.main_size + 3) & ~size_t(3));
  blob_out.clear();
  blob_out.insert(blob_out.end(), t.blob.begin(), t.blob.begin() + prefix);
  blob_out.insert(blob_out.end(), hash, hash + 32);
  const uint8_t* ms = reinterpret_cast<const uint8_t*>(&main_size);
  blob_out.insert(blob_out.end(), ms, ms + 4);
  blob_out.insert(blob_out.end(), main.begin(), main.end());
  blob_out.insert(blob_out.end(), t.blob.begin() + rest, t.blob.end());
  return true;
}

}  // namespace xps360_dt

#endif  // XENIA_GPU_XPS360_DT_CORE_H_
