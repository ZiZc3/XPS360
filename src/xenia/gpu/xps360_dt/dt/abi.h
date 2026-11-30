// XPS360 Direct translator - the interface the template ABI plugs into, the
// register plan and the per-stage result.
//
// The console probe (round dt-a) decides the real template ABI: which user
// SGPRs carry the descriptor set pointers, where Edge's buffers sit in the
// sets, which VGPRs the hardware fills (vertex id, barycentrics), the PS
// epilog. Everything the emitter needs from it is in TemplateAbi; nothing
// else in the library assumes a layout.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "xenia/gpu/xps360_dt/dt/passes.h"

namespace dt {

// Where a buffer descriptor (V#, 4 dwords) comes from.
struct DescSource {
  enum class Kind : uint8_t {
    kNone,
    kUserSgpr,    // already in SGPRs s[sgpr..sgpr+3] at shader start
    kSetPointer,  // s_load_dwordx4 from a 32-bit set pointer + offset
  };
  Kind kind = Kind::kNone;
  uint8_t sgpr = 0;      // kUserSgpr: first SGPR; kSetPointer: pointer SGPR
  uint32_t offset = 0;   // kSetPointer: byte offset of the V# in the set
};

struct TemplateAbi {
  bool wave64 = true;
  // SGPRs [0, first_free_sgpr) and VGPRs [0, first_free_vgpr) belong to the
  // template (user SGPRs, system SGPRs, hardware input VGPRs).
  uint8_t first_free_sgpr = 16;
  uint8_t first_free_vgpr = 4;
  // RADV's 32-bit descriptor set pointers get these high address bits.
  uint32_t address32_hi = 0;
  // Edge's buffers (vulkan_command_processor's layout: float constants of
  // the stage, bool/loop constants, system constants, fetch constants,
  // shared memory).
  DescSource float_constants;
  DescSource bool_loop_constants;
  DescSource system_constants;
  DescSource fetch_constants;
  DescSource shared_memory;
  // Test only: the fetch stand-in buffer (host ALU check), see Options.
  DescSource test_fetch_buffer;
  // [dtf hook H5] Texture set of the stage (Edge set 2 VS / 3 PS):
  // kSetPointer = 32-bit set pointer SGPR (+ address32_hi), offset = byte
  // offset of binding 0; RADV binding sizes (images first, then samplers).
  DescSource textures;
  uint32_t image_binding_bytes = 64;
  uint32_t sampler_binding_bytes = 16;

  // ---- W6: the template stage's frame (what the probe reads from the
  // template blob; 0xFF / -1 = not there).
  // Vertex shader: NGG as the PS5 driver compiles an unlinked VS (no
  // culling, not pass-through: wave 0 sends GS_ALLOC_REQ, primitive export
  // of the vertex indices, the provoking vertex's primitive ID through LDS,
  // a barrier, then the vertex part with the position / parameter exports
  // and the primitive ID parameter) - probe round dt-a, EQUAL on the PS5.
  struct Vs {
    uint8_t sgpr_gs_tg_info = 2, sgpr_merged_wave_info = 3;
    int8_t sgpr_ngg_state = -1;    // user SGPR (absolute index)
    int8_t sgpr_base_vertex = -1;  // user SGPR: gl_VertexIndex base
    uint8_t vgpr_vtx01 = 0, vgpr_vtx23 = 1, vgpr_prim_id = 2,
            vgpr_vertex_id = 5;
    bool export_prim_id = true;    // implicit primitive ID parameter
    uint8_t prim_id_param = 0xFF;
    uint8_t interp_param[16];      // Edge interpolator i -> param index
    uint8_t point_param = 0xFF;    // xe_out_point_size / _coordinates
    uint8_t clip_param[2] = {0xFF, 0xFF};  // CLIP_DIST0/1 also as params
    // Clip / cull distances (packed clip then cull, Edge's order) that the
    // template exports as pos1 (0-3) / pos2 (4-7).
    uint8_t clip_cull_pos_mask = 0;
    // [dt-j] Domain (tessellation evaluation) shader as the PS5 driver
    // compiles an unlinked TES: NGG pass-through (v0 = the packed primitive,
    // exported as is), the primitive ID parameter = the patch ID VGPR, the
    // TCS outputs read from the off-chip ring (descriptor at ring offsets
    // s[0:1] + 0x60, s4 = the ring offset, TCS_OFFCHIP_LAYOUT user SGPR:
    // patch vertices - 1 bits 7..11, attribute stride / 256 bits 12..16;
    // Edge's location 0 at slot tes_attr_slot of RADV's unlinked map).
    bool tes = false;
    int8_t sgpr_tcs_offchip_layout = -1;
    uint8_t sgpr_ring_offsets = 0, sgpr_offchip_offset = 4;
    uint8_t vgpr_tes_u = 5, vgpr_tes_v = 6, vgpr_tes_rel_patch = 7,
            vgpr_tes_patch_id = 8;
    uint8_t tes_attr_slot = 4;
    Vs() { for (auto& p : interp_param) p = 0xFF; }
  } vs;
  // Pixel shader: RADV's PS epilog convention (radv_declare_ps_epilog_args /
  // ACO create_fs_jump_to_epilog): depth, stencil, sample mask VGPRs, then 4
  // VGPRs per colour target index (unused ones keep their slots), and
  // s_setpc_b64 to the epilog address in a user SGPR.
  struct Ps {
    int8_t sgpr_prim_mask = -1;    // M0 for v_interp
    int8_t sgpr_epilog_pc = -1;
    uint32_t epilog_pc_hi = 0;     // high address bits of the epilog
    int8_t sgpr_ps_state = -1;     // RADV dynamic PS state (line smoothing)
    // [dt-e] A PS that writes no colour target has no epilog (RADV:
    // has_epilog && colors_written): it exports MRTZ itself (depth 32_R, or
    // depth + sample mask 32_ABGR), a null export when it can kill, else
    // nothing (ac_nir_lower_ps_late), then s_endpgm.
    bool no_epilog = false;
    // Hardware input VGPRs (from SPI_PS_INPUT_ENA, ac_compact order).
    uint8_t vgpr_persp_center = 0xFF, vgpr_persp_centroid = 0xFF,
            vgpr_pos_z = 0xFF, vgpr_front_face = 0xFF,
            vgpr_sample_coverage = 0xFF, vgpr_pos_fixed = 0xFF;
    uint8_t interp_attr[16];       // Edge interpolator i -> attribute index
    uint8_t point_coord_attr = 0xFF;
    Ps() { for (auto& a : interp_attr) a = 0xFF; }
  } ps;
};

// Fixed register plan of one translation (filled by the translator).
struct RegPlan {
  // VGPRs
  uint16_t r_base = 0;      // Xenos r0.x; r[i].c = r_base + 4 i + c
  uint16_t r_count = 0;
  uint16_t ps = 0;          // previous scalar
  uint16_t a0 = 0;          // a0 (signed int, per lane)
  uint16_t tmp = 0;         // kTmpVgprs work VGPRs
  uint16_t legal = 0;       // 2 VGPRs for constant-bus legalization
  uint16_t staging = 0;     // first export staging VGPR
  uint16_t vgpr_end = 0;    // VGPR count used
  // SGPRs (wave64: lane masks are pairs)
  uint8_t pred = 0;         // p0 lane mask
  uint8_t live = 0;         // not-killed lane mask (PS)
  uint8_t exec_save = 0;    // exec stack, kExecDepth entries
  uint8_t stmp = 0;         // 8 scalar temps
  uint8_t desc_float = 0;   // float constant V# (4)
  uint8_t desc_bool = 0;    // bool/loop constant V# (4)
  uint8_t desc_test = 0;    // test fetch V# (4)
  uint8_t bools = 0;        // 8 dwords of bool constants
  uint8_t al = 0;           // aL stack (uniform): al..al+3 with loops, top first
  uint8_t loop_cnt = 0;     // loop count stack, 4 SGPRs (shaders with loops)
  uint8_t cf_masks = 0;     // W3 lane masks (pending at labels / parked)
  uint8_t cf_mask_count = 0;
  uint8_t cf_defer_sp = 0;  // deferred-group stack pointer (state-checked joins)
  uint16_t cf_state_vgpr = 0, cf_defer_vgpr = 0;  // 0 = none
  uint8_t const_cache = 0;  // cached float constants, 4 SGPRs each
  uint8_t const_cache_count = 0;
  uint8_t const_tmp = 0;    // 3 x 4 SGPRs for uncached constants
  uint8_t est_desc = 0;     // 4 SGPRs: constant-data descriptor (estimates)
  // [dtf hook H4] fetch emitter registers: 16 SGPRs (V#s, texture set) and
  // 9 VGPRs (vfetch address / bound, tfetch LOD / gradients) for the whole
  // shader; per fetch it uses const_tmp .. stmp + 16 (32 SGPRs) as scratch.
  uint8_t fetch_sgpr = 0;
  uint16_t fetch_vgpr = 0;
  uint8_t desc_sys = 0;     // system constants V# (W6 heads / tails)
  uint8_t desc_shared = 0;  // shared memory V# (point-list index loads)
  uint8_t rt0_written = 0;  // PS: lanes that stored oC0 (Edge's color_written)
  // [dtm hook M3] memexport registers of shaders that write eM#: 1 VGPR (the
  // eM# written bits), PS: 2 SGPRs (kill-export lane mask); the export body
  // uses the 40 work VGPRs and the 32 scratch SGPRs (const_tmp .. stmp + 16).
  uint8_t mx_sgpr = 0;
  uint16_t mx_vgpr = 0;
  uint8_t sgpr_end = 0;
  static constexpr int kTmpVgprs = 40;
  // Exec save stack: a predicated exec + instruction predication inside it.
  static constexpr int kExecDepth = 2;
};

// Export staging slot ids (for the host check and the epilogue).
enum class StageSlot : uint8_t {
  kPosition, kInterp0, kPointSize = kInterp0 + 16, kColor0, kDepth = kColor0 + 4,
  kExportAddress, kExportData0, kCount = kExportData0 + 5
};

struct StageCode {
  bool ok = false;
  const char* error = nullptr;   // why not translated (unsupported feature)
  std::vector<uint32_t> code;    // machine code + constant data
  uint32_t code_dwords = 0;      // instructions only (constant data after)
  uint16_t num_vgprs = 0, num_sgprs = 0;
  // ac_shader_config float_mode byte: round32 [1:0], round16_64 [3:2],
  // denorm32 [5:4], denorm16_64 [7:6]. VS: RTZ + FTZ = 0xC3, PS: 0xC0.
  uint8_t float_mode = 0xC0;
  bool uses_kill = false;
  // PS: what the epilog receives (VGPR 0.. in this order), for the template
  // check and the host test: depth, sample mask, colour targets (mask).
  bool ps_exports_depth = false, ps_exports_sample_mask = false;
  uint8_t ps_color_targets = 0;
  AsmStats stats;
  RegPlan plan;
  int16_t slot_vgpr[size_t(StageSlot::kCount)];  // -1 = never written
  // Debug (TranslatorOptions::record_listing): one line per instruction.
  std::vector<std::string> listing;
};

}  // namespace dt
