// XPS360 5u (ubershader plan P4): draws whose pipeline isn't compiled yet go
// through the uber VS + uber PS (gpu/shaders/xps360_uber*.slang) as shader
// objects with every fixed-function state dynamic, instead of being skipped
// (5n frame hold) or waiting for a synchronous compile. The real pipeline is
// created on the creation threads meanwhile and swaps in by itself (every
// draw checks it first). Included by vulkan_command_processor.cc (patch
// section 5u) at global scope, after 5t's xps360_uber_tfetch.inc.
//
// Resources (Xps360UberInit, at SetupContext; ps5_uber):
//  - uber descriptor set 1 (xps360_uber_common.hlsli): six dynamic uniform
//    buffers pointing into a 16 MiB ring (one 11 KiB block per uber draw:
//    system constants, both stages' FULL float constants, bool/loop, fetch,
//    5t's texture slot table) and the ucode arena (16 MiB storage buffer:
//    every shader the uber path runs, host-endian, uploaded once).
//  - pipeline layout: Edge's set 0 (shared memory) + set 1 above + an empty
//    set 2 + 3g's bindless set 3, push constants XeUberDraw (24 bytes).
//  - the shader objects (uber VS, 3 uber PS modules), compiled on a
//    background thread at boot ("XPS360 5u: shader objects ready").
// Per draw: Xps360UberCandidate (cheap, before ConfigurePipeline: the draw
// would be drawable, so its pipeline is created asynchronously with no
// stand-in), Xps360UberPrepare (pipeline not ready: state + modules + arena
// + ring block), Xps360UberFillTable (after RequestTextures), Xps360UberBind
// (right before the draw), Xps360UberAfterDraw (Edge's binding tracking
// forgotten). Not covered (keep 5n's path): FSI, geometry-shader and
// tessellated primitives (points, rectangles, quads, lines), pixel shader
// memexport, ZPD Total counting, more than 32 temporaries.

#include <cctype>  // XPS360 5z
#include <cstdio>
#include <algorithm>  // XPS360 6e
#include "xenia/base/xps360_release.h"  // XPS360 rel1
#include <thread>
#include <vector>

#include "xenia/base/threading.h"
#include "xenia/gpu/vulkan/xps360_uber_bincache.inc"  // XPS360 6l

// XPS360 uber off (2026-11-20, user decision "ubershader OFF from now"): the
// Halo 3 console bisect (K:\hydroid-work\tmp\h3c\bis) proved the ubershader
// ON (commit 05eba3112) causes the Halo 3 first-cutscene crash and the night
// intro "sun": play2/7n-a/play4/play5 good, play6 bad, play6 + ps5_uber =
// false good, 8d-a + ps5_uber = false at 2x good. It was also behind NG3's
// cutscene breakage, DOA5's flicker and the hold/refusal patches (8e/8h).
// Off, a draw whose pipeline is still compiling takes 7s late bind (the
// submission waits for it) - VK_EXT_graphics_pipeline_library (ps5_gpl)
// shortens that wait. Code kept; ps5_uber = true brings it back.
DEFINE_bool(ps5_uber, false,  // XPS360 5u cvars, 6e on; OFF 2026-11-20 (Halo 3 bisect)
            "XPS360: draws whose pipeline is still compiling are drawn by the "
            "Xenos ucode interpreter (uber VS + PS as shader objects) instead "
            "of being skipped or waited for (needs ps5_shader_objects). OFF "
            "since 2026-11-20: the Halo 3 bisect proved it causes the Halo 3 "
            "cutscene crash and 'sun' bug.",
            "XPS360");
DEFINE_bool(ps5_uber_force, false,  // XPS360 5z
            "XPS360 diagnostic: every draw the uber path can take is drawn by "
            "the uber shaders even when its pipeline is ready (picture A/B).",
            "XPS360");
DEFINE_bool(ps5_uber_log_pairs, false,  // XPS360 5z
            "XPS360 diagnostic: log every new uber VS/PS pair with its module, "
            "flags and render state.",
            "XPS360");
DEFINE_string(ps5_uber_exclude_ps, "",  // XPS360 5z
              "XPS360 diagnostic: comma-separated pixel shader ucode hashes "
              "(hex) the uber path refuses (bisecting a picture bug).",
              "XPS360");
DEFINE_uint32(ps5_uber_exclude_modules, 0,  // XPS360 5z
               "XPS360 diagnostic: bit mask of uber modules (Xps360UberModule) "
               "the uber path refuses (bit 31: memexport vertex shaders; 6e: bit 28 "
               "VIZ-predicated draws, bit 27 draws with a window offset).",
               "XPS360");
DEFINE_uint32(ps5_uber_exclude_rt_formats, 0,  // XPS360 5z
              "XPS360 diagnostic: bit mask of guest colour render target "
              "formats; uber draws into any of them are refused (bit 16 = a "
              "depth buffer, bit 17 = MSAA).",
              "XPS360");
DEFINE_bool(ps5_uber_scratch, true,  // XPS360 5z
            "XPS360: let the uber path run shaders with more than 16 "
            "temporaries (32-register modules, register file in scratch "
            "memory; off = such draws keep 5n's path).",
            "XPS360");
DEFINE_bool(ps5_uber_sample_rate_msaa_only, true,  // XPS360 5z
            "XPS360: the per-sample float24 depth uber PS only for MSAA "
            "draws; single-sampled draws use the pixel-rate one.",
            "XPS360");
DEFINE_uint32(ps5_uber_budget_ms, 33,  // XPS360 6k
              "XPS360: GPU budget for uber draws. When a frame with uber draws "
              "took more PS5 GPU time than this (or 1.5x the game's frames "
              "without uber draws), the next frames draw only as many uber "
              "draws as fit; the rest are skipped like a draw whose pipeline "
              "is not ready (0 = no budget).",
              "XPS360");
// XPS360 7t: the 6k budget judged the frame's WHOLE GPU time. DOA5 fresh:
// frames with 16-64 uber draws but 36-270 ms of GPU work (uber measured by
// 7b: 24-45 ms, the rest new pipelines' first frames / non-uber work) shrank
// the cap to 16-30 and refused 1295 uber draws in one second (skipped, frames
// shown incomplete). With 7b's per-draw timestamps the budget now counts
// only what uber costs: base GPU time + measured uber GPU time.
DEFINE_bool(ps5_7t_budget_uber_time, true,
            "XPS360 7t: the 6k uber budget shrinks only when the measured "
            "uber GPU time (7b timestamps) takes the frame over its target, "
            "not for slow non-uber GPU work; a draw it refuses that the skip "
            "path can't take is drawn (never awaited). Off: 6k as before.",
            "XPS360");
DEFINE_bool(ps5_uber_per_sample, false,  // XPS360 6k
            "XPS360: MSAA float24 uber draws run the interpreter per sample "
            "(exact edge depth, ~4x the GPU cost at 4x MSAA). Off: the "
            "pixel-rate depth module (the stand-in lasts until the real "
            "pipeline is ready).",
            "XPS360");
DEFINE_bool(ps5_uber_gs, true,  // XPS360 5z
            "XPS360: points, rectangles and quads through the uber path with "
            "the built-in expansion geometry shaders (forced uber shows "
            "garbage with them in the Halo 3 menu; off sends them to "
            "synchronous compiles - Halo 3 fresh got much worse).",
            "XPS360");
DEFINE_bool(ps5_uber_gs_rect_quad, true,  // XPS360 6e, 6s on
            "XPS360: rectangle and quad lists through the uber path (needs "
            "ps5_uber_gs). 6e: off - the geometry shaders drew a white sheet "
            "over the Halo 3 menu. 6s: on, expanded in the uber VS "
            "(ps5_uber_rect_quad_vs) instead.",
            "XPS360");
DEFINE_bool(ps5_uber_rect_quad_vs, true,  // XPS360 6s
            "XPS360: uber rectangle and quad lists are expanded in the uber "
            "vertex shader (6 host vertices a primitive, Edge's GS "
            "construction, guest indices read from memory) - no geometry "
            "shader. Off: the expansion geometry shaders (NGG on the PS5: "
            "white sheet / hang in Halo 3).",
            "XPS360");
DEFINE_bool(ps5_uber_gs_linked, false,  // XPS360 6s
            "XPS360: rectangle and quad lists draw with the uber VS and the "
            "expansion geometry shader created LINKED (one merged VS+GS "
            "shader object pair, 16-register VS). Off: the separately "
            "compiled VS + GS (the PS5 RADV's separate NGG geometry path "
            "draws rectangles/quads wrong - white sheet, GPU hang).",
            "XPS360");
DEFINE_bool(ps5_uber_force_gs_only, false,  // XPS360 6s
            "XPS360 diagnostic: forced uber (ps5_uber_force / uber.force) "
            "takes only draws with an expansion geometry shader (points, "
            "rectangles, quads); every other draw keeps its pipeline.",
            "XPS360");
DEFINE_uint32(ps5_uber_compile_threads, 4,  // XPS360 6e
              "XPS360: threads compiling the uber shader objects at boot "
              "(1-8, pipeline-creation priority).",
              "XPS360");
DEFINE_bool(ps5_uber_log, true,
            "XPS360: a once-a-second line of uber draw counts.", "XPS360");
DEFINE_bool(ps5_uber_report_draws, true,  // XPS360 6k, 6s on
            "XPS360: let the uber path take draws inside an occlusion query "
            "report (6s: on; the report is then retired as 6j's skipped "
            "occlusion draws are: the last real result, at least 1 sample, so "
            "a missing hybrid Total count never reads 'occluded'). Off: they "
            "keep Edge's path = skipped until their pipeline is ready (fresh "
            "Naruto: ~14,000-46,000 skipped draws a second at scene starts).",
            "XPS360");

#include "xenia/gpu/vulkan/xps360_uber_cost.inc"  // XPS360 7b

namespace xps360_5u {
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/xps360_uber_dsample_ps.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/xps360_uber_depth_ps.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/xps360_uber_ps.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/xps360_uber_r16_ps.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/xps360_uber_depth_r16_ps.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/xps360_uber_r8_ps.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/xps360_uber_depth_r8_ps.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/xps360_uber_dsample_r16_ps.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/xps360_uber_dsample_r8_ps.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/xps360_uber_vs16_vs.h"
}  // namespace xps360_5u

// XPS360 7u NoContraction: Slang drops `precise`, so the uber SPIR-V let the
// driver fuse a*b+c into one FMA where the real pipeline's translated shader
// (NoContraction on its maths) rounds twice. The same mesh then got different
// last-bit positions / depth from an uber stand-in pass and a real-pipeline
// pass, and EQUAL / LEQUAL multi-pass draws flickered. Every float
// arithmetic result in the uber modules gets NoContraction before the driver
// sees it (the 6l binary cache keys on the code, so old binaries are not
// reused). Off: ps5_uber_no_contraction = false.
DEFINE_bool(ps5_uber_no_contraction, true,
            "XPS360 7u: decorate every float add/sub/mul/div/dot in the uber "
            "shaders NoContraction (no fused FMA), as the translated shaders "
            "are. Off: as compiled.",
            "XPS360");
namespace xps360_7u {
inline std::vector<uint32_t> NoContraction(const uint32_t* code, size_t bytes,
                                           uint32_t* added) {
  const size_t n = bytes / 4;
  std::vector<uint32_t> copy(code, code + n);
  if (n < 5 || code[0] != 0x07230203u) {
    return copy;
  }
  const uint32_t bound = code[3];
  std::vector<uint8_t> has(bound, 0);
  std::vector<uint32_t> ids;
  size_t first_annotation = 0, first_type = 0;
  for (size_t i = 5; i < n;) {
    const uint32_t op = code[i] & 0xFFFF, len = code[i] >> 16;
    if (!len || i + len > n) {
      return copy;  // malformed: leave it alone
    }
    switch (op) {
      case 71:  // OpDecorate
        if (len >= 3 && code[i + 2] == 42 && code[i + 1] < bound) {
          has[code[i + 1]] = 1;  // already NoContraction
        }
        [[fallthrough]];
      case 72:    // OpMemberDecorate
      case 73:    // OpDecorationGroup
      case 74:    // OpGroupDecorate
      case 75:    // OpGroupMemberDecorate
      case 332:   // OpDecorateId
      case 5632:  // OpDecorateString
      case 5633:  // OpMemberDecorateString
        if (!first_annotation) first_annotation = i;
        break;
      case 129:  // OpFAdd
      case 131:  // OpFSub
      case 133:  // OpFMul
      case 136:  // OpFDiv
      case 142:  // OpVectorTimesScalar
      case 143:  // OpMatrixTimesScalar
      case 144:  // OpVectorTimesMatrix
      case 145:  // OpMatrixTimesVector
      case 146:  // OpMatrixTimesMatrix
      case 148:  // OpDot
        if (len >= 3 && code[i + 2] < bound) ids.push_back(code[i + 2]);
        break;
      default:
        // Types (OpTypeVoid 19 .. OpTypeForwardPointer 39), constants
        // (41 .. 52), OpVariable (59): the annotation section ends before.
        if (!first_type &&
            ((op >= 19 && op <= 39) || (op >= 41 && op <= 52) || op == 59)) {
          first_type = i;
        }
        break;
    }
    i += len;
  }
  const size_t at = first_annotation ? first_annotation : first_type;
  if (!at || ids.empty()) {
    return copy;
  }
  std::vector<uint32_t> out;
  out.reserve(n + ids.size() * 3);
  out.insert(out.end(), code, code + at);
  for (const uint32_t id : ids) {
    if (has[id]) continue;
    has[id] = 1;
    out.push_back((3u << 16) | 71u);  // OpDecorate %id NoContraction
    out.push_back(id);
    out.push_back(42u);
    ++*added;
  }
  out.insert(out.end(), code + at, code + n);
  return out;
}
}  // namespace xps360_7u

namespace xe {
namespace gpu {
namespace vulkan {

Xps360UberFunctions g_xps360_uber_fn = {};
// XPS360 5z: /data/xps360/uber.force present = ps5_uber_force at run time
// (checked once a second; a picture A/B from one point of a scripted run).
bool g_xps360_uber_force_file = false;
// XPS360 6s: the current uber candidate's pipeline is ready (a forced draw).
bool g_xps360_6s_forced = false;
// XPS360 6s VS expansion: the candidate's guest index source (0 auto, 1
// 16-bit, 2 32-bit; UINT32_MAX = not expandable), its address and the host
// vertex count; Prepare sets the draw's host vertex count (0 = not expanded).
uint32_t g_xps360_6s_index_source = UINT32_MAX;
uint32_t g_xps360_6s_index_base = 0;
uint32_t g_xps360_6s_guest_vertices = 0;
uint32_t g_xps360_6s_expand_draw = 0;
// XPS360 6k: uber draws since start (the stutter line's per-frame count).
uint64_t g_xps360_uber_draw_count = 0;

void Xps360UberExecute(VkCommandBuffer cb, const Xps360UberState& s) {
  const Xps360UberFunctions& f = g_xps360_uber_fn;
  // XPS360 7b: GPU time of the uber draw (begin / end timestamps).
  if (s.xps360_7b_stamp && f.vkCmdWriteTimestamp) {
    f.vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                          s.xps360_7b_pool, s.xps360_7b_stamp - 1);
  }
  if (s.xps360_7b_stamp_only) {
    return;
  }
  static const VkShaderStageFlagBits kStages[5] = {
      VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
      VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, VK_SHADER_STAGE_GEOMETRY_BIT,
      VK_SHADER_STAGE_FRAGMENT_BIT};
  // XPS360 dt-j: a tessellated stage-object draw (ps5_direct_tess): Edge's
  // fixed host VS + hull shader, the domain shader in the TES slot.
  const bool tess = s.patch_control_points && s.tess_vertex_shader &&
                    s.tess_control_shader &&
                    f.vkCmdSetPatchControlPointsEXT &&
                    f.vkCmdSetTessellationDomainOriginEXT;
  const VkShaderEXT shaders[5] = {
      tess ? s.tess_vertex_shader : s.vertex_shader,
      tess ? s.tess_control_shader : VK_NULL_HANDLE,
      tess ? s.vertex_shader : VK_NULL_HANDLE, s.geometry_shader,
      s.fragment_shader};
  f.vkCmdBindShadersEXT(cb, 5, kStages, shaders);
  if (tess) {
    // VkPipelineTessellationStateCreateInfo of CreateVulkanPipeline (no
    // domain origin struct = upper left).
    f.vkCmdSetPatchControlPointsEXT(cb, s.patch_control_points);
    f.vkCmdSetTessellationDomainOriginEXT(
        cb, VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT);
  }
  f.vkCmdSetViewportWithCount(cb, 1, &s.viewport);
  f.vkCmdSetScissorWithCount(cb, 1, &s.scissor);
  f.vkCmdSetRasterizerDiscardEnable(cb, VK_FALSE);
  f.vkCmdSetCullMode(cb, s.cull_mode);
  f.vkCmdSetFrontFace(cb, s.front_face);
  f.vkCmdSetDepthTestEnable(cb, s.depth_test);
  f.vkCmdSetDepthWriteEnable(cb, s.depth_write);
  f.vkCmdSetDepthCompareOp(cb, s.depth_compare);
  f.vkCmdSetDepthBoundsTestEnable(cb, VK_FALSE);
  f.vkCmdSetDepthBiasEnable(cb, s.depth_bias);
  f.vkCmdSetStencilTestEnable(cb, s.stencil_test);
  f.vkCmdSetStencilOp(cb, VK_STENCIL_FACE_FRONT_BIT, s.stencil_ops[0][0],
                      s.stencil_ops[0][1], s.stencil_ops[0][2],
                      s.stencil_compare[0]);
  f.vkCmdSetStencilOp(cb, VK_STENCIL_FACE_BACK_BIT, s.stencil_ops[1][0],
                      s.stencil_ops[1][1], s.stencil_ops[1][2],
                      s.stencil_compare[1]);
  f.vkCmdSetPrimitiveTopology(cb, s.topology);
  f.vkCmdSetPrimitiveRestartEnable(cb, s.primitive_restart);
  f.vkCmdSetVertexInputEXT(cb, 0, nullptr, 0, nullptr);
  f.vkCmdSetPolygonModeEXT(cb, s.polygon_mode);
  f.vkCmdSetLineWidth(cb, 1.0f);
  f.vkCmdSetRasterizationSamplesEXT(cb, s.samples);
  f.vkCmdSetSampleMaskEXT(cb, s.samples, &s.sample_mask);
  f.vkCmdSetAlphaToCoverageEnableEXT(cb, VK_FALSE);
  if (f.alpha_to_one_feature) {
    f.vkCmdSetAlphaToOneEnableEXT(cb, VK_FALSE);
  }
  if (f.logic_op_feature) {
    f.vkCmdSetLogicOpEnableEXT(cb, VK_FALSE);
  }
  if (f.depth_clamp_feature) {
    f.vkCmdSetDepthClampEnableEXT(cb, s.depth_clamp);
  }
  if (f.sample_locations_ext) {
    f.vkCmdSetSampleLocationsEnableEXT(cb, s.sample_locations);
    if (s.sample_locations) {
      VkSampleLocationsInfoEXT info = {
          VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT};
      info.sampleLocationsPerPixel = s.sample_locations_per_pixel;
      info.sampleLocationGridSize = s.sample_location_grid;
      info.sampleLocationsCount = s.sample_location_count;
      info.pSampleLocations = s.sample_location_values;
      f.vkCmdSetSampleLocationsEXT(cb, &info);
    }
  }
  if (s.color_attachment_count) {
    f.vkCmdSetColorBlendEnableEXT(cb, 0, s.color_attachment_count,
                                  s.blend_enable);
    f.vkCmdSetColorBlendEquationEXT(cb, 0, s.color_attachment_count,
                                    s.blend_equation);
    f.vkCmdSetColorWriteMaskEXT(cb, 0, s.color_attachment_count,
                                s.write_mask);
  }
}

// Keep in sync with xps360_uber_common.hlsli.
struct Xps360UberPush {
  uint32_t vs_ucode;
  uint32_t ps_ucode;
  uint32_t interpolator_mask;
  uint32_t vs_flags;
  uint32_t ps_flags;
  uint32_t ps_flags2;
  uint32_t expand;      // XPS360 6s: VS expansion kind + index source
  uint32_t index_base;  // XPS360 6s: guest index buffer byte address
};
static_assert(sizeof(Xps360UberPush) == 32);
// Dword offsets the shaders hard-code (XE_UBER_SYS_*).
static_assert(offsetof(SpirvShaderTranslator::SystemConstants, flags) == 0);
static_assert(offsetof(SpirvShaderTranslator::SystemConstants,
                       vertex_index_endian) == 3 * 4);
static_assert(offsetof(SpirvShaderTranslator::SystemConstants,
                       vertex_base_index) == 4 * 4);
static_assert(offsetof(SpirvShaderTranslator::SystemConstants, ndc_scale) ==
              8 * 4);
static_assert(offsetof(SpirvShaderTranslator::SystemConstants, ndc_offset) ==
              12 * 4);
static_assert(offsetof(SpirvShaderTranslator::SystemConstants,  // XPS360 6e
                       point_vertex_diameter_min) == 11 * 4);
static_assert(offsetof(SpirvShaderTranslator::SystemConstants,
                       point_vertex_diameter_max) == 15 * 4);
static_assert(offsetof(SpirvShaderTranslator::SystemConstants,
                       alpha_test_reference) == 45 * 4);
static_assert(offsetof(SpirvShaderTranslator::SystemConstants,
                       alpha_to_mask) == 46 * 4);
static_assert(offsetof(SpirvShaderTranslator::SystemConstants,
                       color_exp_bias) == 52 * 4);
static_assert(offsetof(SpirvShaderTranslator::SystemConstants,
                       edram_poly_offset_front_scale) == 56 * 4);
static_assert(offsetof(SpirvShaderTranslator::SystemConstants,
                       edram_blend_constant) == 100 * 4);
static_assert(offsetof(SpirvShaderTranslator::SystemConstants,
                       user_clip_planes) == 104 * 4);
static_assert(offsetof(SpirvShaderTranslator::SystemConstants,
                       param_gen_window_offset) == 172 * 4);
static_assert(sizeof(SpirvShaderTranslator::SystemConstants) <= 44 * 16);
static_assert(SpirvShaderTranslator::kSysFlag_PrimitivePolygonal_Shift == 6);
static_assert(SpirvShaderTranslator::kSysFlag_DepthFloat24_Shift == 10);
static_assert(SpirvShaderTranslator::kSysFlag_AlphaPassIfLess_Shift == 11);
static_assert(SpirvShaderTranslator::kSysFlag_ConvertColor0ToGamma_Shift == 14);
static_assert(SpirvShaderTranslator::kSysFlag_Color0Is7e3_Shift == 25);

// One uber draw's constant block in the ring.
constexpr uint32_t kXps360UberSysOffset = 0;
constexpr uint32_t kXps360UberSysSize = 44 * 16;
constexpr uint32_t kXps360UberFloatVsOffset = 768;
constexpr uint32_t kXps360UberFloatPsOffset = 768 + 4096;
constexpr uint32_t kXps360UberFloatSize = 4096;
constexpr uint32_t kXps360UberBoolLoopOffset = 768 + 8192;
constexpr uint32_t kXps360UberBoolLoopSize = 160;
constexpr uint32_t kXps360UberFetchOffset = 768 + 8192 + 256;
constexpr uint32_t kXps360UberFetchSize = 768;
constexpr uint32_t kXps360UberTableOffset = 768 + 8192 + 256 + 768;
constexpr uint32_t kXps360UberTableSize = kXps360UberTftSize * 4;
constexpr uint32_t kXps360UberBlockSize = 11264;
static_assert(kXps360UberTableOffset + kXps360UberTableSize <=
              kXps360UberBlockSize);
constexpr uint32_t kXps360UberRingChunk = 1u << 20;
// XPS360 6s: 64 (was 16) - a scene start with a few thousand uber draws in
// one submission ran out of ring ("ring/arena" fallbacks = skipped draws).
constexpr uint32_t kXps360UberRingChunks = 64;
constexpr uint32_t kXps360UberArenaBytes = 16u << 20;

enum Xps360UberModule : uint32_t {
  kXps360UberVs,
  kXps360UberPs,
  kXps360UberPsDepth,
  kXps360UberPsDepthSample,
  // Register-count variants (16 temporaries: no scratch memory on RADV).
  kXps360UberPs16,
  kXps360UberPsDepth16,
  kXps360UberPs8,
  kXps360UberPsDepth8,
  // XPS360 5z: per-sample depth variants without scratch memory.
  kXps360UberPsDepthSample16,
  kXps360UberPsDepthSample8,
  // XPS360 5z: the uber VS with 16 temporaries (no scratch memory).
  kXps360UberVs16,
  // Built-in primitive expansion geometry shaders for the uber VS outputs.
  kXps360UberGsPoint,
  kXps360UberGsPointSize,
  kXps360UberGsRect,
  kXps360UberGsQuad,
  // XPS360 6s: 16-register VS + rectangle / quad GS created linked (pairs:
  // VS then its GS).
  kXps360UberVsRectL,
  kXps360UberGsRectL,
  kXps360UberVsQuadL,
  kXps360UberGsQuadL,
  kXps360UberModuleCount,
};

struct Xps360UberTicks {
  uint64_t& sum;
  uint64_t start;
  explicit Xps360UberTicks(uint64_t& s)
      : sum(s), start(xe::Clock::QueryHostTickCount()) {}
  ~Xps360UberTicks() { sum += xe::Clock::QueryHostTickCount() - start; }
};

struct VulkanCommandProcessor::Xps360UberResources {
  VkDescriptorSetLayout set1_layout = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkDescriptorSet set1 = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkBuffer ring = VK_NULL_HANDLE;
  VkDeviceMemory ring_memory = VK_NULL_HANDLE;
  uint32_t ring_memory_type = 0;
  uint8_t* ring_mapping = nullptr;
  uint64_t chunk_submission[kXps360UberRingChunks] = {};
  uint32_t chunk = 0, chunk_used = 0;
  VkBuffer arena = VK_NULL_HANDLE;
  VkDeviceMemory arena_memory = VK_NULL_HANDLE;
  uint32_t arena_memory_type = 0;
  uint8_t* arena_mapping = nullptr;
  uint32_t arena_used_dwords = 0;
  // XPS360 7u: keyed by ucode hash (+ dword count), not Shader* - a freed
  // shader's address can come back as another shader after a pipeline-cache
  // clear and would run the old ucode. Full arena: no new entries until the
  // GPU is past every draw that read it (arena_reset_after), then it starts
  // over.
  std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> arena_offsets;
  uint64_t arena_reset_after = 0;  // 0 = no reset pending
  uint64_t arena_resets = 0;
  VkShaderEXT modules[kXps360UberModuleCount] = {};
  std::atomic<bool> module_ready[kXps360UberModuleCount] = {};
  std::thread compile_thread;
  std::atomic<bool> stop{false};
  // Texture requests per shader pair (analysis only, no translation).
  std::unordered_map<uint64_t, Xps360UberTfetchRequest> requests;
  // The current draw.
  Xps360UberState state;
  Xps360UberPush push;
  uint32_t block_offset = 0;
  const Xps360UberTfetchRequest* request = nullptr;
  // Counters for the once-a-second line.
  uint64_t log_ticks = 0;
  uint32_t draws = 0, rejects_state = 0, rejects_module = 0,
           rejects_ring = 0, rejects_table = 0;
  // XPS360 6k: per pair, when it was first drawn by uber (host ticks).
  std::unordered_map<uint64_t, uint64_t> pairs_seen;
  uint32_t new_pairs = 0;
  // XPS360 6k: this second's uber draws by kind: PS-less, inside an
  // occlusion report, memexport VS, geometry shader, 32-register VS or PS,
  // per-sample PS, pair first drawn > 5 s ago; report draws refused.
  uint32_t kinds[7] = {};
  mutable uint32_t report_refused = 0;
  uint64_t old_pair = 0;  // one old pair seen this second (for the log)
  // XPS360 6k budget: uber draws this / the last frame, the cap per frame,
  // the frame and GPU time at the last frame boundary, GPU ms per frame
  // without uber draws (average), draws refused by the cap this second.
  uint32_t frame_draws = 0, prev_frame_draws = 0;
  uint32_t cap = UINT32_MAX;
  uint64_t budget_frame = 0, budget_gpu_ns = 0;
  double base_gpu_ms = 0.0;
  uint32_t rejects_budget = 0, cap_low = UINT32_MAX;
  // XPS360 7t: measured uber ms at the last budget boundary; boundaries over
  // target only through non-uber GPU work; refusals not made (no skip path).
  double budget_uber_ms = 0.0;
  uint64_t budget_not_uber = 0, budget_kept = 0;
  // XPS360 6s: rectangle/quad draws refused (VS over 16 registers, linked).
  uint32_t rejects_linked_regs = 0;
  // XPS360 5z: uber draws standing in for Edge's float24 substitute PS.
  uint32_t float24_substitutes = 0;
  // Draws the uber path can't take (Xps360UberCandidate), by reason:
  // modules not ready, host VS type, primitive, VS, PS, PS-less float24;
  // and the last primitive type refused.
  mutable uint32_t not_candidate[6] = {};
  // GPU-thread CPU time of the uber steps (host ticks): prepare, table, bind.
  uint64_t cpu_ticks[3] = {};
  mutable uint32_t last_refused_primitive = 0;
  mutable uint32_t last_refused_vs_type = 0;
  // XPS360 7b: uber draw GPU times, pair costs, the cost guard.
  Xps360UberCost cost;
  uint64_t cost_collect_frame = UINT64_MAX;
  uint64_t cost_line_ticks = 0;
};

void VulkanCommandProcessor::Xps360UberInit() {
  if (!cvars::ps5_uber) {
    return;
  }
  const ui::vulkan::VulkanDevice* vd = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vd->functions();
  const VkDevice dev = vd->device();
  if (!vd->xps360_shader_object_ ||
      render_target_cache_->GetPath() !=
          RenderTargetCache::Path::kHostRenderTargets) {
    XELOGW(
        "XPS360 5u: uber path off - shader objects {}, host render targets {}",
        vd->xps360_shader_object_,
        render_target_cache_->GetPath() ==
            RenderTargetCache::Path::kHostRenderTargets);
    return;
  }
  const auto gpa = vd->vulkan_instance()->functions().vkGetDeviceProcAddr;
  Xps360UberFunctions& f = g_xps360_uber_fn;
  bool missing = false;
#define XPS360_5U_FN(name, ext)                                         \
  f.name = reinterpret_cast<PFN_##name>(gpa(dev, #name));              \
  if (!f.name) f.name = reinterpret_cast<PFN_##name>(gpa(dev, #name ext)); \
  if (!f.name) {                                                         \
    XELOGW("XPS360 5u: no {}", #name);                                   \
    missing = true;                                                      \
  }
  XPS360_5U_FN(vkCmdBindShadersEXT, "")
  XPS360_5U_FN(vkCmdSetViewportWithCount, "EXT")
  XPS360_5U_FN(vkCmdSetScissorWithCount, "EXT")
  XPS360_5U_FN(vkCmdSetRasterizerDiscardEnable, "EXT")
  XPS360_5U_FN(vkCmdSetCullMode, "EXT")
  XPS360_5U_FN(vkCmdSetFrontFace, "EXT")
  XPS360_5U_FN(vkCmdSetDepthTestEnable, "EXT")
  XPS360_5U_FN(vkCmdSetDepthWriteEnable, "EXT")
  XPS360_5U_FN(vkCmdSetDepthCompareOp, "EXT")
  XPS360_5U_FN(vkCmdSetDepthBoundsTestEnable, "EXT")
  XPS360_5U_FN(vkCmdSetDepthBiasEnable, "EXT")
  XPS360_5U_FN(vkCmdSetStencilTestEnable, "EXT")
  XPS360_5U_FN(vkCmdSetStencilOp, "EXT")
  XPS360_5U_FN(vkCmdSetPrimitiveTopology, "EXT")
  XPS360_5U_FN(vkCmdSetPrimitiveRestartEnable, "EXT")
  XPS360_5U_FN(vkCmdSetVertexInputEXT, "")
  XPS360_5U_FN(vkCmdSetPolygonModeEXT, "")
  XPS360_5U_FN(vkCmdSetRasterizationSamplesEXT, "")
  XPS360_5U_FN(vkCmdSetSampleMaskEXT, "")
  XPS360_5U_FN(vkCmdSetAlphaToCoverageEnableEXT, "")
  XPS360_5U_FN(vkCmdSetAlphaToOneEnableEXT, "")
  XPS360_5U_FN(vkCmdSetLogicOpEnableEXT, "")
  XPS360_5U_FN(vkCmdSetDepthClampEnableEXT, "")
  XPS360_5U_FN(vkCmdSetSampleLocationsEnableEXT, "")
  XPS360_5U_FN(vkCmdSetSampleLocationsEXT, "")
  XPS360_5U_FN(vkCmdSetColorBlendEnableEXT, "")
  XPS360_5U_FN(vkCmdSetColorBlendEquationEXT, "")
  XPS360_5U_FN(vkCmdSetColorWriteMaskEXT, "")
  XPS360_5U_FN(vkCmdSetLineWidth, "")
#undef XPS360_5U_FN
  auto pvkCreateShadersEXT = reinterpret_cast<PFN_vkCreateShadersEXT>(
      gpa(dev, "vkCreateShadersEXT"));
  if (missing || !pvkCreateShadersEXT || !xps360_bindless_) {
    XELOGW("XPS360 5u: uber path off - functions missing {}, bindless set {}",
           missing || !pvkCreateShadersEXT, xps360_bindless_);
    return;
  }
  // Edge enables neither alphaToOne nor logicOp.
  f.depth_clamp_feature = vd->properties().depthClamp;
  f.alpha_to_one_feature = false;
  f.logic_op_feature = false;
  f.sample_locations_ext = vd->extensions().ext_EXT_sample_locations;

  auto u = std::make_unique<Xps360UberResources>();
  const VkShaderStageFlags stages = VK_SHADER_STAGE_VERTEX_BIT |
                                    VK_SHADER_STAGE_GEOMETRY_BIT |
                                    VK_SHADER_STAGE_FRAGMENT_BIT;
  // Set 1.
  VkDescriptorSetLayoutBinding b[7] = {};
  for (uint32_t i = 0; i < 7; ++i) {
    b[i].binding = i;
    b[i].descriptorType = i < 6 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                                : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    b[i].descriptorCount = 1;
    b[i].stageFlags = stages;
  }
  VkDescriptorSetLayoutCreateInfo lci = {
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  lci.bindingCount = 7;
  lci.pBindings = b;
  bool ok = dfn.vkCreateDescriptorSetLayout(dev, &lci, nullptr,
                                            &u->set1_layout) == VK_SUCCESS;
  VkDescriptorPoolSize ps[2] = {
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 6},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
  VkDescriptorPoolCreateInfo pci = {
      VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pci.maxSets = 1;
  pci.poolSizeCount = 2;
  pci.pPoolSizes = ps;
  ok = ok && dfn.vkCreateDescriptorPool(dev, &pci, nullptr, &u->pool) ==
                 VK_SUCCESS;
  if (ok) {
    VkDescriptorSetAllocateInfo ai = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = u->pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &u->set1_layout;
    ok = dfn.vkAllocateDescriptorSets(dev, &ai, &u->set1) == VK_SUCCESS;
  }
  // Pipeline layout (also the shader objects' interface).
  VkDescriptorSetLayout set_layouts[4] = {
      descriptor_set_layout_shared_memory_and_edram_, u->set1_layout,
      descriptor_set_layout_empty_, xps360_bindless_layout_};
  VkPushConstantRange pcr = {stages, 0, sizeof(Xps360UberPush)};
  // The geometry shaders' SPIR-V (built here: needs the pipeline cache's
  // float controls).
  std::vector<unsigned int> gs_code[4] = {
      pipeline_cache_->Xps360UberGeometrySpirv(1, false),
      pipeline_cache_->Xps360UberGeometrySpirv(1, true),
      pipeline_cache_->Xps360UberGeometrySpirv(2, false),
      pipeline_cache_->Xps360UberGeometrySpirv(3, false)};
  VkPipelineLayoutCreateInfo plci = {
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  plci.setLayoutCount = 4;
  plci.pSetLayouts = set_layouts;
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pcr;
  ok = ok && dfn.vkCreatePipelineLayout(dev, &plci, nullptr, &u->layout) ==
                 VK_SUCCESS;
  // Ring + arena (host-visible, persistently mapped).
  auto make_buffer = [&](VkDeviceSize size, VkBufferUsageFlags usage,
                         VkBuffer& buffer, VkDeviceMemory& memory,
                         uint32_t& type, uint8_t*& mapping) {
    if (!ok) return;
    ok = ui::vulkan::util::CreateDedicatedAllocationBuffer(
        vd, size, usage, ui::vulkan::util::MemoryPurpose::kUpload, buffer,
        memory, &type);
    void* m = nullptr;
    ok = ok && dfn.vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, &m) ==
                   VK_SUCCESS;
    mapping = static_cast<uint8_t*>(m);
  };
  make_buffer(VkDeviceSize(kXps360UberRingChunk) * kXps360UberRingChunks,
              VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, u->ring, u->ring_memory,
              u->ring_memory_type, u->ring_mapping);
  make_buffer(kXps360UberArenaBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
              u->arena, u->arena_memory, u->arena_memory_type,
              u->arena_mapping);
  if (ok) {
    VkDescriptorBufferInfo infos[7] = {
        {u->ring, kXps360UberSysOffset, kXps360UberSysSize},
        {u->ring, kXps360UberFloatVsOffset, kXps360UberFloatSize},
        {u->ring, kXps360UberFloatPsOffset, kXps360UberFloatSize},
        {u->ring, kXps360UberBoolLoopOffset, kXps360UberBoolLoopSize},
        {u->ring, kXps360UberFetchOffset, kXps360UberFetchSize},
        {u->ring, kXps360UberTableOffset, kXps360UberTableSize},
        {u->arena, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet w[7] = {};
    for (uint32_t i = 0; i < 7; ++i) {
      w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      w[i].dstSet = u->set1;
      w[i].dstBinding = i;
      w[i].descriptorCount = 1;
      w[i].descriptorType = b[i].descriptorType;
      w[i].pBufferInfo = &infos[i];
    }
    // The dynamic offsets are relative to these bases: the bases are the
    // block's sub-offsets, the dynamic offset is the block's.
    for (uint32_t i = 0; i < 6; ++i) {
      infos[i].offset = 0;
    }
    dfn.vkUpdateDescriptorSets(dev, 7, w, 0, nullptr);
  }
  if (!ok) {
    XELOGW("XPS360 5u: uber path off - resource creation failed");
    xps360_uber_ = std::move(u);
    Xps360UberShutdown();
    return;
  }
  // Shader objects on a background thread (one-time driver compile, ~2 s
  // each on the PS5; the uber path starts when the VS and a PS are ready).
  Xps360UberResources* ur = u.get();
  xps360_uber_ = std::move(u);
  ur->compile_thread = std::thread([this, ur, vd, pvkCreateShadersEXT,
                                    set_layouts0 = set_layouts[0],
                                    set_layouts1 = set_layouts[1],
                                    set_layouts2 = set_layouts[2],
                                    set_layouts3 = set_layouts[3], pcr,
                                    gs0 = std::move(gs_code[0]),
                                    gs1 = std::move(gs_code[1]),
                                    gs2 = std::move(gs_code[2]),
                                    gs3 = std::move(gs_code[3])]() {
    VkDescriptorSetLayout layouts[4] = {set_layouts0, set_layouts1,
                                        set_layouts2, set_layouts3};
    struct Code {
      const uint32_t* code;
      size_t size;
      VkShaderStageFlagBits stage;
      const char* name;
    };
    // XPS360 7u NoContraction copies of every module's SPIR-V.
    uint32_t xps360_nc_added = 0;
    auto xps360_nc = [&](const uint32_t* c, size_t b) {
      return cvars::ps5_uber_no_contraction
                 ? xps360_7u::NoContraction(c, b, &xps360_nc_added)
                 : std::vector<uint32_t>(c, c + b / 4);
    };
#define XPS360_NC(arr) xps360_nc(arr, sizeof(arr))
    const std::vector<uint32_t> nc_vs = XPS360_NC(xps360_5s::xps360_uber_vs);
    const std::vector<uint32_t> nc_ps = XPS360_NC(xps360_5u::xps360_uber_ps);
    const std::vector<uint32_t> nc_ps_d =
        XPS360_NC(xps360_5u::xps360_uber_depth_ps);
    const std::vector<uint32_t> nc_ps_ds =
        XPS360_NC(xps360_5u::xps360_uber_dsample_ps);
    const std::vector<uint32_t> nc_ps16 =
        XPS360_NC(xps360_5u::xps360_uber_r16_ps);
    const std::vector<uint32_t> nc_ps_d16 =
        XPS360_NC(xps360_5u::xps360_uber_depth_r16_ps);
    const std::vector<uint32_t> nc_ps8 = XPS360_NC(xps360_5u::xps360_uber_r8_ps);
    const std::vector<uint32_t> nc_ps_d8 =
        XPS360_NC(xps360_5u::xps360_uber_depth_r8_ps);
    const std::vector<uint32_t> nc_ps_ds16 =
        XPS360_NC(xps360_5u::xps360_uber_dsample_r16_ps);
    const std::vector<uint32_t> nc_ps_ds8 =
        XPS360_NC(xps360_5u::xps360_uber_dsample_r8_ps);
    const std::vector<uint32_t> nc_vs16 =
        XPS360_NC(xps360_5u::xps360_uber_vs16_vs);
#undef XPS360_NC
    const std::vector<uint32_t> nc_gs0 = xps360_nc(gs0.data(), gs0.size() * 4);
    const std::vector<uint32_t> nc_gs1 = xps360_nc(gs1.data(), gs1.size() * 4);
    const std::vector<uint32_t> nc_gs2 = xps360_nc(gs2.data(), gs2.size() * 4);
    const std::vector<uint32_t> nc_gs3 = xps360_nc(gs3.data(), gs3.size() * 4);
    XELOGI("XPS360 7u uber NoContraction: {} float results decorated ({})",
           xps360_nc_added,
           cvars::ps5_uber_no_contraction
               ? "on"
               : "off (ps5_uber_no_contraction = false)");
#define XPS360_NCC(v) v.data(), v.size() * 4
    const Code codes[kXps360UberModuleCount] = {
        {XPS360_NCC(nc_vs), VK_SHADER_STAGE_VERTEX_BIT, "VS"},
        {XPS360_NCC(nc_ps), VK_SHADER_STAGE_FRAGMENT_BIT, "PS"},
        {XPS360_NCC(nc_ps_d), VK_SHADER_STAGE_FRAGMENT_BIT, "PS depth"},
        {XPS360_NCC(nc_ps_ds), VK_SHADER_STAGE_FRAGMENT_BIT,
         "PS depth per sample"},
        {XPS360_NCC(nc_ps16), VK_SHADER_STAGE_FRAGMENT_BIT, "PS 16 registers"},
        {XPS360_NCC(nc_ps_d16), VK_SHADER_STAGE_FRAGMENT_BIT,
         "PS depth 16 registers"},
        {XPS360_NCC(nc_ps8), VK_SHADER_STAGE_FRAGMENT_BIT, "PS 8 registers"},
        {XPS360_NCC(nc_ps_d8), VK_SHADER_STAGE_FRAGMENT_BIT,
         "PS depth 8 registers"},
        {XPS360_NCC(nc_ps_ds16), VK_SHADER_STAGE_FRAGMENT_BIT,
         "PS depth per sample 16 registers"},
        {XPS360_NCC(nc_ps_ds8), VK_SHADER_STAGE_FRAGMENT_BIT,
         "PS depth per sample 8 registers"},
        {XPS360_NCC(nc_vs16), VK_SHADER_STAGE_VERTEX_BIT, "VS 16 registers"},
        {XPS360_NCC(nc_gs0), VK_SHADER_STAGE_GEOMETRY_BIT, "GS points"},
        {XPS360_NCC(nc_gs1), VK_SHADER_STAGE_GEOMETRY_BIT,
         "GS points with size"},
        {XPS360_NCC(nc_gs2), VK_SHADER_STAGE_GEOMETRY_BIT, "GS rectangles"},
        {XPS360_NCC(nc_gs3), VK_SHADER_STAGE_GEOMETRY_BIT, "GS quads"},
        {XPS360_NCC(nc_vs16), VK_SHADER_STAGE_VERTEX_BIT,
         "VS 16 registers + GS rectangles, linked"},
        {XPS360_NCC(nc_gs2), VK_SHADER_STAGE_GEOMETRY_BIT,
         "GS rectangles, linked"},
        {XPS360_NCC(nc_vs16), VK_SHADER_STAGE_VERTEX_BIT,
         "VS 16 registers + GS quads, linked"},
        {XPS360_NCC(nc_gs3), VK_SHADER_STAGE_GEOMETRY_BIT, "GS quads, linked"},
    };
#undef XPS360_NCC
    // XPS360 6s: the linked pairs are compiled by their VS entry (the GS
    // entries are not listed).
    static const uint32_t kOrder[] = {
        kXps360UberVs16,        kXps360UberPs16,      kXps360UberPs8,
        kXps360UberPs,          kXps360UberVsRectL,   kXps360UberGsPoint,
        kXps360UberGsPointSize, kXps360UberVsQuadL,   kXps360UberGsRect,
        kXps360UberGsQuad,      kXps360UberPsDepth16,
        kXps360UberPsDepth8,    kXps360UberPsDepthSample16,
        kXps360UberPsDepthSample8, kXps360UberPsDepth, kXps360UberPsDepthSample,
        kXps360UberVs};
    // XPS360 6e: the modules compile in parallel on ps5_uber_compile_threads
    // workers (in kOrder: the no-scratch VS/PS first), not one after another
    // (fresh Halo 3: ~60 s until the last one, "module" fallbacks till then).
    std::atomic<uint32_t> xps360_next{0};
    // XPS360 6l: driver binaries from the last launch (xps360_uber_bincache).
    const xps360_6l::BinCache xps360_bin = xps360_6l::Init(vd);
    std::atomic<uint32_t> xps360_bin_hits{0}, xps360_bin_misses{0};
    const uint64_t xps360_bin_t0 = xe::Clock::QueryHostTickCount();
    auto xps360_work = [&]() {
    xe::threading::set_name("Vulkan Pipeline Uber");
    while (!ur->stop) {
      const uint32_t oi = xps360_next.fetch_add(1);
      if (oi >= uint32_t(sizeof(kOrder) / sizeof(kOrder[0]))) {
        break;
      }
      const uint32_t i = kOrder[oi];
      if ((i == kXps360UberVsRectL || i == kXps360UberVsQuadL) &&
          !cvars::ps5_uber_gs_linked) {
        continue;
      }
      if (i == kXps360UberVsRectL || i == kXps360UberVsQuadL) {
        // XPS360 6s: VS + GS created together with LINK_STAGE, so RADV
        // compiles them as one merged NGG shader (as for a pipeline); the
        // binaries are cached one per object like the other modules.
        const uint32_t gi = i + 1;
        VkShaderCreateInfoEXT lci[2] = {
            {VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT},
            {VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT}};
        const uint32_t lm[2] = {i, gi};
        for (uint32_t k = 0; k < 2; ++k) {
          lci[k].flags = VK_SHADER_CREATE_LINK_STAGE_BIT_EXT;
          lci[k].stage = codes[lm[k]].stage;
          lci[k].nextStage = k == 0 ? VK_SHADER_STAGE_GEOMETRY_BIT
                                    : VK_SHADER_STAGE_FRAGMENT_BIT;
          lci[k].codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
          lci[k].codeSize = codes[lm[k]].size;
          lci[k].pCode = codes[lm[k]].code;
          lci[k].pName = "main";
          lci[k].setLayoutCount = 4;
          lci[k].pSetLayouts = layouts;
          lci[k].pushConstantRangeCount = 1;
          lci[k].pPushConstantRanges = &pcr;
        }
        const uint64_t lt0 = xe::Clock::QueryHostTickCount();
        VkShaderEXT lsh[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
        uint64_t lkey[2] = {};
        bool lfrom_bin = false;
        auto pvkDestroyShaderEXT = reinterpret_cast<PFN_vkDestroyShaderEXT>(
            vd->vulkan_instance()->functions().vkGetDeviceProcAddr(
                vd->device(), "vkDestroyShaderEXT"));
        if (xps360_bin.on) {
          void* lbin[2] = {};
          size_t lsize[2] = {};
          for (uint32_t k = 0; k < 2; ++k) {
            lkey[k] = xps360_6l::Key(xps360_bin, lci[k], lm[k],
                                     uint32_t(sizeof(Xps360UberPush)));
            lbin[k] = xps360_6l::Load(lkey[k], lsize[k]);
          }
          if (lbin[0] && lbin[1]) {
            VkShaderCreateInfoEXT bci[2] = {lci[0], lci[1]};
            for (uint32_t k = 0; k < 2; ++k) {
              bci[k].codeType = VK_SHADER_CODE_TYPE_BINARY_EXT;
              bci[k].codeSize = lsize[k];
              bci[k].pCode = lbin[k];
            }
            const VkResult br =
                pvkCreateShadersEXT(vd->device(), 2, bci, nullptr, lsh);
            if (br == VK_SUCCESS && lsh[0] && lsh[1]) {
              lfrom_bin = true;
            } else {
              XELOGW("XPS360 6s: uber {} binaries refused ({}) - SPIR-V "
                     "compile", codes[i].name, int(br));
              for (uint32_t k = 0; k < 2; ++k) {
                if (lsh[k] && pvkDestroyShaderEXT) {
                  pvkDestroyShaderEXT(vd->device(), lsh[k], nullptr);
                }
                lsh[k] = VK_NULL_HANDLE;
                xps360_6l::Drop(lkey[k]);
              }
            }
          }
          std::free(lbin[0]);
          std::free(lbin[1]);
        }
        VkResult lr = VK_SUCCESS;
        if (!lfrom_bin) {
          lr = pvkCreateShadersEXT(vd->device(), 2, lci, nullptr, lsh);
        }
        const double lms = double(xe::Clock::QueryHostTickCount() - lt0) *
                           1000.0 /
                           double(xe::Clock::QueryHostTickFrequency());
        if (lr != VK_SUCCESS || !lsh[0] || !lsh[1]) {
          XELOGW("XPS360 6s: uber {} failed ({}) after {:.0f} ms",
                 codes[i].name, int(lr), lms);
          for (uint32_t k = 0; k < 2; ++k) {
            if (lsh[k] && pvkDestroyShaderEXT) {
              pvkDestroyShaderEXT(vd->device(), lsh[k], nullptr);
            }
          }
          continue;
        }
        if (xps360_bin.on) {
          if (lfrom_bin) {
            xps360_bin_hits.fetch_add(2);
          } else {
            xps360_bin_misses.fetch_add(2);
            xps360_6l::Store(xps360_bin, vd->device(), lsh[0], lkey[0]);
            xps360_6l::Store(xps360_bin, vd->device(), lsh[1], lkey[1]);
          }
        }
        ur->modules[i] = lsh[0];
        ur->modules[gi] = lsh[1];
        ur->module_ready[gi].store(true, std::memory_order_release);
        ur->module_ready[i].store(true, std::memory_order_release);
        XELOGI("XPS360 6s: uber {} ready ({:.0f} ms{})", codes[i].name, lms,
               lfrom_bin ? ", 6l binary cache" : "");
        continue;
      }
      VkShaderCreateInfoEXT ci = {VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT};
      ci.stage = codes[i].stage;
      ci.nextStage =
          codes[i].stage == VK_SHADER_STAGE_VERTEX_BIT
              ? VK_SHADER_STAGE_GEOMETRY_BIT | VK_SHADER_STAGE_FRAGMENT_BIT
              : (codes[i].stage == VK_SHADER_STAGE_GEOMETRY_BIT
                     ? VK_SHADER_STAGE_FRAGMENT_BIT
                     : 0);
      if (!codes[i].size) {
        continue;
      }
      ci.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
      ci.codeSize = codes[i].size;
      ci.pCode = codes[i].code;
      ci.pName = "main";
      ci.setLayoutCount = 4;
      ci.pSetLayouts = layouts;
      ci.pushConstantRangeCount = 1;
      ci.pPushConstantRanges = &pcr;
      uint64_t t0 = xe::Clock::QueryHostTickCount();
      VkShaderEXT sh = VK_NULL_HANDLE;
      // XPS360 6l: the cached driver binary first; any error = SPIR-V.
      const uint64_t xps360_key =
          xps360_bin.on ? xps360_6l::Key(xps360_bin, ci, i,
                                         uint32_t(sizeof(Xps360UberPush)))
                        : 0;
      bool xps360_from_bin = false;
      if (xps360_bin.on) {
        size_t bin_size = 0;
        void* bin = xps360_6l::Load(xps360_key, bin_size);
        if (bin) {
          VkShaderCreateInfoEXT bci = ci;
          bci.codeType = VK_SHADER_CODE_TYPE_BINARY_EXT;
          bci.codeSize = bin_size;
          bci.pCode = bin;
          const VkResult br =
              pvkCreateShadersEXT(vd->device(), 1, &bci, nullptr, &sh);
          std::free(bin);
          if (br == VK_SUCCESS && sh != VK_NULL_HANDLE) {
            xps360_from_bin = true;
          } else {
            XELOGW("XPS360 6l: uber {} binary refused ({}) - SPIR-V compile",
                   codes[i].name, int(br));
            sh = VK_NULL_HANDLE;
            xps360_6l::Drop(xps360_key);
          }
        }
      }
      VkResult r = VK_SUCCESS;
      if (!xps360_from_bin) {
        r = pvkCreateShadersEXT(vd->device(), 1, &ci, nullptr, &sh);
      }
      double ms = double(xe::Clock::QueryHostTickCount() - t0) * 1000.0 /
                  double(xe::Clock::QueryHostTickFrequency());
      if (r == VK_SUCCESS && xps360_bin.on) {
        if (xps360_from_bin) {
          xps360_bin_hits.fetch_add(1);
        } else {
          xps360_bin_misses.fetch_add(1);
          xps360_6l::Store(xps360_bin, vd->device(), sh, xps360_key);
        }
      }
      if (r != VK_SUCCESS) {
        XELOGW("XPS360 5u: uber {} shader object failed ({}) after {:.0f} ms",
               codes[i].name, int(r), ms);
        continue;
      }
      ur->modules[i] = sh;
      ur->module_ready[i].store(true, std::memory_order_release);
      XELOGI("XPS360 5u: uber {} shader object ready ({} KB SPIR-V, {:.0f} ms{})",
             codes[i].name, codes[i].size / 1024, ms,
             xps360_from_bin ? ", 6l binary cache" : "");
    }
    };
    const uint32_t xps360_n = std::max(
        1u, std::min(cvars::ps5_uber_compile_threads, 8u));
    std::vector<std::thread> xps360_workers;
    for (uint32_t w = 1; w < xps360_n; ++w) {
      xps360_workers.emplace_back(xps360_work);
    }
    xps360_work();
    for (std::thread& t : xps360_workers) {
      t.join();
    }
    if (xps360_bin.on) {  // XPS360 6l
      XELOGI("XPS360 6l: uber modules all done in {:.0f} ms: {} from the "
             "binary cache, {} compiled from SPIR-V (saved for next launch)",
             double(xe::Clock::QueryHostTickCount() - xps360_bin_t0) * 1000.0 /
                 double(xe::Clock::QueryHostTickFrequency()),
             xps360_bin_hits.load(), xps360_bin_misses.load());
    }
  });
  {  // XPS360 7b: timestamp ring for uber draw GPU times.
    Xps360UberCost& c = xps360_uber_->cost;
    f.vkCmdWriteTimestamp = dfn.vkCmdWriteTimestamp;
    if (vd->properties().hostQueryReset && dfn.vkResetQueryPool &&
        f.vkCmdWriteTimestamp) {
      VkQueryPoolCreateInfo qi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
      qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
      qi.queryCount = kXps360CostSlots * 2;
      if (dfn.vkCreateQueryPool(dev, &qi, nullptr, &c.pool) == VK_SUCCESS) {
        dfn.vkResetQueryPool(dev, c.pool, 0, qi.queryCount);
        c.period_ns = vd->properties().timestampPeriod;
      } else {
        c.pool = VK_NULL_HANDLE;
      }
    }
    XELOGI("XPS360 7b: uber draw timing {}, cost guard {} (heavy {} ms, "
           "frame budget {} ms; engages when seen)",
           c.pool != VK_NULL_HANDLE ? "on" : "unavailable",
           cvars::ps5_uber_cost_guard ? "on" : "off (measure only)",
           cvars::ps5_uber_heavy_ms, cvars::ps5_uber_budget_ms);
  }
  XELOGI("XPS360 5u: uber path on (ring {} MiB, ucode arena {} MiB)",
         kXps360UberRingChunk * kXps360UberRingChunks >> 20,
         kXps360UberArenaBytes >> 20);
}

void VulkanCommandProcessor::Xps360UberShutdown() {
  if (!xps360_uber_) {
    return;
  }
  Xps360UberResources& u = *xps360_uber_;
  u.stop = true;
  if (u.compile_thread.joinable()) {
    u.compile_thread.join();
  }
  const ui::vulkan::VulkanDevice* vd = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vd->functions();
  const VkDevice dev = vd->device();
  auto pvkDestroyShaderEXT = reinterpret_cast<PFN_vkDestroyShaderEXT>(
      vd->vulkan_instance()->functions().vkGetDeviceProcAddr(
          dev, "vkDestroyShaderEXT"));
  for (VkShaderEXT& m : u.modules) {
    if (m != VK_NULL_HANDLE && pvkDestroyShaderEXT) {
      pvkDestroyShaderEXT(dev, m, nullptr);
    }
    m = VK_NULL_HANDLE;
  }
  if (u.layout) dfn.vkDestroyPipelineLayout(dev, u.layout, nullptr);
  if (u.pool) dfn.vkDestroyDescriptorPool(dev, u.pool, nullptr);
  if (u.set1_layout) dfn.vkDestroyDescriptorSetLayout(dev, u.set1_layout, nullptr);
  if (u.ring) dfn.vkDestroyBuffer(dev, u.ring, nullptr);
  if (u.ring_memory) dfn.vkFreeMemory(dev, u.ring_memory, nullptr);
  if (u.arena) dfn.vkDestroyBuffer(dev, u.arena, nullptr);
  if (u.cost.pool) dfn.vkDestroyQueryPool(dev, u.cost.pool, nullptr);  // 7b
  if (u.arena_memory) dfn.vkFreeMemory(dev, u.arena_memory, nullptr);
  xps360_uber_.reset();
}

// Registers above 32 are outside the uber core's file (P0: no shader of the
// measured titles needs them).
static bool Xps360UberRegistersFit(const Shader& shader,
                                   uint32_t dynamic_count) {
  constexpr uint32_t kRegs = 32;  // XE_UBER_REG_COUNT
  return shader.register_static_address_bound() <= kRegs &&
         dynamic_count <= kRegs;
}

bool VulkanCommandProcessor::Xps360UberCandidate(
    const VulkanShader* vs, const VulkanShader* ps,
    SpirvShaderTranslator::Modification vsm,
    SpirvShaderTranslator::Modification psm,
    const PrimitiveProcessor::ProcessingResult& ppr) const {
  if (!xps360_uber_) {
    return false;
  }
  const Xps360UberResources& u = *xps360_uber_;
  // XPS360 5z: the no-scratch modules load first (16-register VS + PS).
  if (!u.module_ready[kXps360UberVs16].load(std::memory_order_acquire) ||
      !u.module_ready[kXps360UberPs16].load(std::memory_order_acquire)) {
    ++u.not_candidate[0];
    return false;
  }
  // XPS360 6k: occlusion query reports keep Edge's path (the uber PS has no
  // ZPD Total counting).
  if (!cvars::ps5_uber_report_draws && active_segment_.report_measuring()) {
    ++u.report_refused;
    return false;
  }
  if (ppr.host_vertex_shader_type != Shader::HostVertexShaderType::kVertex) {
    ++u.not_candidate[1];
    u.last_refused_vs_type = uint32_t(ppr.host_vertex_shader_type);
    return false;
  }
  switch (ppr.host_primitive_type) {
    case xenos::PrimitiveType::kTriangleList:
    case xenos::PrimitiveType::kTriangleStrip:
    case xenos::PrimitiveType::kTriangleFan:
      break;
    case xenos::PrimitiveType::kPointList:
    case xenos::PrimitiveType::kRectangleList:
    case xenos::PrimitiveType::kQuadList:
      // XPS360 5z: geometry shaders run as compute on the PS5 RADV; under
      // forced uber they draw garbage (Halo 3 menu) - ps5_uber_gs = false
      // keeps them on 5n's path.
      if (!cvars::ps5_uber_gs) {
        ++u.not_candidate[2];
        u.last_refused_primitive = uint32_t(ppr.host_primitive_type);
        return false;
      }
      // Expanded by the built-in geometry shaders (PS-less points: plain
      // points), which take the vertex kill as their one cull distance - not
      // the user planes in cull mode.
      if (vsm.vertex.user_clip_plane_cull ||
          (!cvars::ps5_uber_gs_rect_quad &&  // XPS360 6e
           ppr.host_primitive_type != xenos::PrimitiveType::kPointList)) {
        ++u.not_candidate[2];
        u.last_refused_primitive = uint32_t(ppr.host_primitive_type);
        return false;
      }
      // XPS360 6s: rectangle / quad lists without a pixel shader (depth-only
      // full-screen passes, float24 depth substitute) stay off the uber path:
      // through it they left a wrong depth buffer (Halo 3 forced uber: white
      // sheet over the menu, over-bright sky in the night intro - gone with
      // only these excluded, run s6_h3_noPSless). They are skipped/held.
      if (!ps && ppr.host_primitive_type != xenos::PrimitiveType::kPointList) {
        ++u.not_candidate[2];
        u.last_refused_primitive = uint32_t(ppr.host_primitive_type);
        return false;
      }
      // XPS360 6s: VS expansion reads the guest indices itself - auto or
      // guest DMA indices without primitive reset only.
      g_xps360_6s_index_source = UINT32_MAX;
      if (ppr.host_primitive_type != xenos::PrimitiveType::kPointList &&
          cvars::ps5_uber_rect_quad_vs) {
        if (ppr.host_primitive_reset_enabled) {
        } else if (ppr.index_buffer_type ==
                   PrimitiveProcessor::ProcessedIndexBufferType::kNone) {
          g_xps360_6s_index_source = 0;
        } else if (ppr.index_buffer_type ==
                   PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA) {
          g_xps360_6s_index_source =
              ppr.host_index_format == xenos::IndexFormat::kInt16 ? 1 : 2;
        }
        if (g_xps360_6s_index_source == UINT32_MAX) {
          ++u.not_candidate[2];
          u.last_refused_primitive = uint32_t(ppr.host_primitive_type);
          return false;
        }
        g_xps360_6s_index_base = ppr.guest_index_base;
        g_xps360_6s_guest_vertices = ppr.host_draw_vertex_count;
      }
      break;
    default:
      ++u.not_candidate[2];
      u.last_refused_primitive = uint32_t(ppr.host_primitive_type);
      return false;
  }
  // Memory export from the uber VS needs vertex stores (as the translator).
  if (!vs->is_ucode_analyzed() ||
      (vs->memexport_eM_written() &&
       !GetVulkanDevice()->properties().vertexPipelineStoresAndAtomics) ||
      !Xps360UberRegistersFit(*vs,
                              vsm.vertex.dynamic_addressable_register_count)) {
    ++u.not_candidate[3];
    return false;
  }
  // XPS360 5z: diagnostic exclusion list.
  if (ps && !cvars::ps5_uber_exclude_ps.empty()) {
    char hash[17];
    std::snprintf(hash, sizeof(hash), "%016llX",
                  (unsigned long long)ps->ucode_data_hash());
    std::string list = cvars::ps5_uber_exclude_ps;
    for (char& c : list) c = char(std::toupper((unsigned char)c));
    if (list.find(hash) != std::string::npos) {
      ++u.not_candidate[4];
      return false;
    }
  }
  // XPS360 5z: more than 16 temporaries needs a 32-register module, whose
  // register file spills to scratch memory - those draws come out as garbage
  // on the PS5 (GTA V vault explosion), so they keep 5n's path.
  if (!cvars::ps5_uber_scratch &&
      (!u.module_ready[kXps360UberVs16].load(std::memory_order_acquire) ||
       std::max(vs->register_static_address_bound(),
                uint32_t(vsm.vertex.dynamic_addressable_register_count)) >
           16)) {
    ++u.not_candidate[3];
    return false;
  }
  if (ps && !cvars::ps5_uber_scratch &&
      std::max(ps->register_static_address_bound(),
               uint32_t(psm.pixel.dynamic_addressable_register_count)) > 16) {
    ++u.not_candidate[4];
    return false;
  }
  if (ps) {
    if (!ps->is_ucode_analyzed() || ps->memexport_eM_written() ||
        !Xps360UberRegistersFit(*ps,
                                psm.pixel.dynamic_addressable_register_count) ||
        psm.pixel.zpd_total() || psm.pixel.param_gen_point) {
      ++u.not_candidate[4];
      return false;
    }
  }
  // XPS360 5z: without a pixel shader, Edge's float24 substitute fragment
  // shader is replaced by the uber depth PS (Xps360UberPrepare); the counter
  // not_candidate[5] stays 0.
  return true;
}


// XPS360 6k budget: frame boundary (from Xps360UberPrepare and from every
// draw's Xps360UberLog, so frames without uber draws feed the average).
template <typename Resources>
static void Xps360UberBudgetFrame(Resources& u, uint64_t frame,
                                  uint64_t gpu_total_ns) {
  if (frame != u.budget_frame) {
    const uint64_t ns = gpu_total_ns;
    const uint64_t frames = frame > u.budget_frame ? frame - u.budget_frame : 1;
    const double gpu_all_ms =
        double(ns - u.budget_gpu_ns) / 1e6 / double(frames);
    const uint32_t recent = std::max(u.frame_draws, u.prev_frame_draws);
    if (!recent) {
      u.base_gpu_ms += (gpu_all_ms - u.base_gpu_ms) * 0.05;
    }
    const double target = std::max(double(cvars::ps5_uber_budget_ms),
                                   1.5 * u.base_gpu_ms);
    // XPS360 7t: uber's own share (7b timestamps completed since the last
    // boundary) on top of the game's usual GPU time.
    double gpu_ms = gpu_all_ms;
    if (cvars::ps5_7t_budget_uber_time && u.cost.pool != VK_NULL_HANDLE) {
      const double uber_ms =
          (u.cost.uber_ms_total - u.budget_uber_ms) / double(frames);
      gpu_ms = std::min(gpu_all_ms, u.base_gpu_ms + uber_ms);
      if (recent && gpu_all_ms > target && gpu_ms <= target) {
        ++u.budget_not_uber;
      }
    }
    u.budget_uber_ms = u.cost.uber_ms_total;
    if (recent && gpu_ms > target) {
      const double fit = double(recent) * target / gpu_ms * 0.8;
      u.cap = std::max(16u, std::min(u.cap, uint32_t(fit)));
    } else if (u.cap != UINT32_MAX) {
      u.cap = u.cap > 100000u ? UINT32_MAX : u.cap + std::max(u.cap / 4, 16u);
    }
    u.cap_low = std::min(u.cap_low, u.cap);
    u.prev_frame_draws = u.frame_draws;
    u.frame_draws = 0;
    u.budget_frame = frame;
    u.budget_gpu_ns = ns;
  }
}

bool VulkanCommandProcessor::Xps360UberPrepare(
    const VulkanShader* vs, const VulkanShader* ps,
    SpirvShaderTranslator::Modification vsm,
    SpirvShaderTranslator::Modification psm, uint32_t interpolator_mask) {
  Xps360UberResources& u = *xps360_uber_;
  Xps360UberTicks ticks(u.cpu_ticks[0]);
  Xps360UberState& st = u.state;
  // XPS360 6k budget: heavy uber shading (10-30x a compiled pipeline) must
  // not stretch frames for long. At each new frame, the GPU time completed
  // since the last boundary decides the cap: over the target with uber
  // draws in the last two frames = shrink to what fits, else grow back.
  if (cvars::ps5_uber_budget_ms) {
    // XPS360 7t: this frame's completed uber timestamps first, so the
    // budget sees them (7b collects once a frame).
    if (uint64_t(frame_current_) != u.cost_collect_frame) {
      u.cost_collect_frame = uint64_t(frame_current_);
      Xps360CostCollect(u.cost, GetVulkanDevice(), GetCompletedSubmission());
    }
    Xps360UberBudgetFrame(u, uint64_t(frame_current_), gpu_time_total_ns_);
    if (u.frame_draws >= u.cap) {
      // XPS360 7t: refuse only what the skip path takes (else the draw
      // would wait for its pipeline on the GPU thread); a refusal holds
      // the frame like a risky skip.
      if (cvars::ps5_7t_budget_uber_time && !g_xps360_7b_can_skip) {
        ++u.budget_kept;
      } else if (g_xps360_7b_can_skip && !Xps360HoldCanHide()) {
        // XPS360 8h: the hold can't hide this frame - draw it (the 7b2 cap
        // still bounds the frame in Xps360CostGate below).
        Xps360HoldDrawn(uint64_t(frame_current_), "6k budget");
      } else {
        ++u.rejects_budget;
        if (cvars::ps5_7t_cost_refusal_hold) {
          g_xps360_7b_refused = true;
          ++u.cost.refused_held;
        }
        return false;
      }
    }
  }
  if (!pipeline_cache_->Xps360UberFillState(st)) {
    ++u.rejects_state;
    return false;
  }
  // XPS360 6s diagnostic: forced uber for expansion-GS draws only.
  if (g_xps360_6s_forced && cvars::ps5_uber_force_gs_only &&
      !st.geometry_type) {
    return false;
  }
  // XPS360 6e diagnostics: bit 28 = draws under a VIZ predicate (conditional
  // rendering, predicated tiling), bit 27 = draws with a window offset.
  if (((cvars::ps5_uber_exclude_modules & 0x10000000u) &&
       IsVIZPredicateArmed()) ||
      ((cvars::ps5_uber_exclude_modules & 0x08000000u) &&
       xps360_rt_window_ != 0)) {
    ++u.rejects_module;
    return false;
  }
  // Pixel shader module.
  using DSMode = SpirvShaderTranslator::Modification::DepthStencilMode;
  // XPS360 5z: no pixel shader - Edge's float24 substitute mode, if any.
  DSMode mode = ps ? psm.pixel.depth_stencil_mode
                   : DSMode(st.float24_substitute);
  bool float24 = mode == DSMode::kFloat24Truncating ||
                 mode == DSMode::kFloat24Rounding ||
                 mode == DSMode::kFloat24TruncatingPolygonOffset ||
                 mode == DSMode::kFloat24RoundingPolygonOffset;
  bool poly = mode == DSMode::kPolygonOffset ||
              mode == DSMode::kFloat24TruncatingPolygonOffset ||
              mode == DSMode::kFloat24RoundingPolygonOffset;
  bool writes_depth = ps && ps->writes_depth();
  uint32_t module = kXps360UberPs;
  if (writes_depth || float24 || poly) {
    module = (float24 && !writes_depth) ? kXps360UberPsDepthSample
                                        : kXps360UberPsDepth;
    // XPS360 5z: per-sample shading only matters with more than one sample;
    // single-sampled draws take the pixel-rate depth module
    // (ps5_uber_sample_rate_msaa_only).
    if (module == kXps360UberPsDepthSample &&
        ((cvars::ps5_uber_sample_rate_msaa_only &&
          st.samples == VK_SAMPLE_COUNT_1_BIT) ||
         !cvars::ps5_uber_per_sample)) {  // XPS360 6k
      module = kXps360UberPsDepth;
    }
  }
  // 16 temporaries are enough for most pixel shaders - the small file is
  // much faster (no scratch); the 32 one stays the fallback.
  uint32_t regs_needed =
      ps ? std::max(ps->register_static_address_bound(),
                    uint32_t(psm.pixel.dynamic_addressable_register_count))
         : 0;
  if (regs_needed <= 16) {
    // XPS360 5z: the per-sample depth module has small variants too.
    uint32_t m16 = module == kXps360UberPs        ? kXps360UberPs16
                   : module == kXps360UberPsDepth ? kXps360UberPsDepth16
                                                  : kXps360UberPsDepthSample16;
    uint32_t m8 = module == kXps360UberPs        ? kXps360UberPs8
                  : module == kXps360UberPsDepth ? kXps360UberPsDepth8
                                                 : kXps360UberPsDepthSample8;
    uint32_t small_module = regs_needed <= 8 ? m8 : m16;
    if (!u.module_ready[small_module].load(std::memory_order_acquire) &&
        regs_needed <= 8) {
      small_module = m16;
    }
    if (u.module_ready[small_module].load(std::memory_order_acquire)) {
      module = small_module;
    }
  }
  if (!u.module_ready[module].load(std::memory_order_acquire)) {
    ++u.rejects_module;
    return false;
  }

  // XPS360 5z: the 16-register VS (no scratch) whenever it is enough.
  uint32_t vs_regs =
      std::max(vs->register_static_address_bound(),
               uint32_t(vsm.vertex.dynamic_addressable_register_count));
  st.vertex_shader =
      (vs_regs <= 16 &&
       u.module_ready[kXps360UberVs16].load(std::memory_order_acquire))
          ? u.modules[kXps360UberVs16]
          : u.modules[kXps360UberVs];
  if (st.vertex_shader == VK_NULL_HANDLE ||
      (st.vertex_shader == u.modules[kXps360UberVs] &&
       !u.module_ready[kXps360UberVs].load(std::memory_order_acquire))) {
    ++u.rejects_module;
    return false;
  }
  st.fragment_shader = u.modules[module];
  st.geometry_shader = VK_NULL_HANDLE;
  uint32_t gs_module_used = 0;  // XPS360 5z
  // XPS360 6s expand: rectangles / quads as a plain triangle list from the
  // uber VS (6 host vertices a primitive), no geometry shader.
  uint32_t xps360_expand = 0;
  g_xps360_6s_expand_draw = 0;
  if (st.geometry_type >= 2 && cvars::ps5_uber_rect_quad_vs) {
    if (g_xps360_6s_index_source == UINT32_MAX) {
      ++u.rejects_module;
      return false;
    }
    const uint32_t per = st.geometry_type == 2 ? 3 : 4;
    xps360_expand = (st.geometry_type == 2 ? 1u : 2u) |
                    (g_xps360_6s_index_source << 2);
    g_xps360_6s_expand_draw = g_xps360_6s_guest_vertices / per * 6;
    st.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    st.primitive_restart = VK_FALSE;
  } else if (st.geometry_type) {
    uint32_t gs_module =
        st.geometry_type == 1
            ? (vsm.vertex.output_point_parameters ? kXps360UberGsPointSize
                                                  : kXps360UberGsPoint)
            : (st.geometry_type == 2 ? kXps360UberGsRect : kXps360UberGsQuad);
    // XPS360 6s: rectangles / quads with the linked VS + GS pair (the
    // separately compiled pair draws them wrong on the PS5 RADV).
    if (st.geometry_type >= 2 && cvars::ps5_uber_gs_linked) {
      const uint32_t vs_l =
          st.geometry_type == 2 ? kXps360UberVsRectL : kXps360UberVsQuadL;
      if (vs_regs > 16) {
        ++u.rejects_linked_regs;
        return false;
      }
      gs_module = vs_l + 1;
      if (!u.module_ready[vs_l].load(std::memory_order_acquire)) {
        ++u.rejects_module;
        return false;
      }
      st.vertex_shader = u.modules[vs_l];
    }
    if (!u.module_ready[gs_module].load(std::memory_order_acquire)) {
      ++u.rejects_module;
      return false;
    }
    st.geometry_shader = u.modules[gs_module];
    gs_module_used = gs_module;
  }
  if (cvars::ps5_uber_exclude_modules || cvars::ps5_uber_exclude_rt_formats) {
    // XPS360 5z: diagnostic exclusions (picture bisecting).
    VulkanRenderTargetCache::RenderPassKey rp =
        render_target_cache_->last_update_render_pass_key();
    uint32_t formats = 0;
    const uint32_t f[4] = {uint32_t(rp.color_0_view_format),
                           uint32_t(rp.color_1_view_format),
                           uint32_t(rp.color_2_view_format),
                           uint32_t(rp.color_3_view_format)};
    for (uint32_t i = 0; i < 4; ++i) {
      if (rp.depth_and_color_used & (2u << i)) formats |= 1u << (f[i] & 15);
    }
    if (rp.depth_and_color_used & 1u) formats |= 1u << 16;
    if (uint32_t(rp.msaa_samples)) formats |= 1u << 17;
    if (((cvars::ps5_uber_exclude_modules >> module) & 1u) ||
        // bit 30: draws without a pixel shader.
        ((cvars::ps5_uber_exclude_modules & 0x40000000u) && !ps) ||
        // bit 31: vertex shaders with memory export.
        ((cvars::ps5_uber_exclude_modules & 0x80000000u) &&
         vs->memexport_eM_written()) ||
        (st.geometry_type &&
         ((cvars::ps5_uber_exclude_modules >> gs_module_used) & 1u)) ||
        (formats & cvars::ps5_uber_exclude_rt_formats)) {
      ++u.rejects_module;
      return false;
    }
  }
  // Ucode into the arena (once per shader).
  // XPS360 7u: a full arena starts over once the GPU is past its readers.
  if (u.arena_reset_after && GetCompletedSubmission() >= u.arena_reset_after) {
    u.arena_offsets.clear();
    u.arena_used_dwords = 0;
    u.arena_reset_after = 0;
    ++u.arena_resets;
    XELOGI("XPS360 7u uber ucode arena full: started over ({} times)",
           u.arena_resets);
  }
  auto arena = [&](const VulkanShader* shader, uint32_t& offset) -> bool {
    const uint32_t count = uint32_t(shader->ucode_dword_count());
    const uint64_t key = shader->ucode_data_hash();
    auto it = u.arena_offsets.find(key);
    if (it != u.arena_offsets.end() && it->second.second == count &&
        !u.arena_reset_after) {
      offset = it->second.first;
      return true;
    }
    if (u.arena_reset_after) {
      return false;  // waiting for the GPU before the arena starts over
    }
    if ((u.arena_used_dwords + count) * 4 > kXps360UberArenaBytes) {
      // Everything recorded so far (this submission included) may read it.
      u.arena_reset_after = GetCurrentSubmission();
      return false;
    }
    offset = u.arena_used_dwords;
    std::memcpy(u.arena_mapping + size_t(offset) * 4, shader->ucode_dwords(),
                size_t(count) * 4);
    ui::vulkan::util::FlushMappedMemoryRange(
        GetVulkanDevice(), u.arena_memory, u.arena_memory_type,
        VkDeviceSize(offset) * 4, kXps360UberArenaBytes,
        VkDeviceSize(count) * 4);
    u.arena_used_dwords += count;
    u.arena_offsets[key] = {offset, count};
    return true;
  };
  Xps360UberPush& p = u.push;
  if (!arena(vs, p.vs_ucode) || (ps && !arena(ps, p.ps_ucode))) {
    ++u.rejects_ring;
    return false;
  }
  // Ring block (a chunk is reused once the GPU is done with its last draw).
  uint64_t submission = GetCurrentSubmission();
  if (u.chunk_used + kXps360UberBlockSize > kXps360UberRingChunk) {
    uint32_t next = (u.chunk + 1) % kXps360UberRingChunks;
    if (u.chunk_submission[next] > GetCompletedSubmission()) {
      ++u.rejects_ring;
      return false;
    }
    u.chunk = next;
    u.chunk_used = 0;
  }
  u.block_offset = u.chunk * kXps360UberRingChunk + u.chunk_used;
  u.chunk_used += kXps360UberBlockSize;
  u.chunk_submission[u.chunk] = submission;
  // Texture request per shader pair.
  uint64_t pair_key = vs->ucode_data_hash() * 31 +
                      (ps ? ps->ucode_data_hash() : 0);
  auto rit = u.requests.find(pair_key);
  if (rit == u.requests.end()) {
    Xps360UberTfetchRequest request;
    Xps360UberTfetchGather(*vs, request);
    if (ps) {
      Xps360UberTfetchGather(*ps, request);
    }
    rit = u.requests.emplace(pair_key, std::move(request)).first;
  }
  u.request = &rit->second;
  if (cvars::ps5_uber_exclude_modules & 0x20000000u) {
    // XPS360 5z diagnostic, bit 29: vertex shaders that fetch textures.
    Xps360UberTfetchRequest vs_request;
    Xps360UberTfetchGather(*vs, vs_request);
    if (vs_request.used_texture_mask) {
      ++u.rejects_module;
      return false;
    }
  }
  // XPS360 7b2: the draw's pixel area and blending for the cost prediction
  // (the dynamic scissor is set later, in UpdateDynamicState).
  uint32_t xps360_7b2_area = 0;
  bool xps360_7b2_blend = false;
  {
    draw_util::Scissor sc;
    draw_util::GetScissor(*register_file_, sc, true);
    xps360_7b2_area = uint32_t(
        std::min<uint64_t>(uint64_t(sc.extent[0]) * sc.extent[1] *
                               render_target_cache_->GetDrawScaleX() *
                               render_target_cache_->GetDrawScaleY(),
                           UINT32_MAX));
    for (uint32_t i = 0; i < std::min(st.color_attachment_count, 4u); ++i) {
      xps360_7b2_blend |= st.blend_enable[i] != VK_FALSE;
    }
  }
  // XPS360 7b gate: heavy pairs / the frame's predicted uber GPU budget;
  // 7b2: the predicted uber cost cap from frame 1.
  if (!Xps360CostGate(u.cost, uint64_t(frame_current_), u.base_gpu_ms,
                      pair_key, vs->ucode_data_hash(),
                      ps ? ps->ucode_data_hash() : 0,
                      ps ? uint32_t(ps->ucode_dword_count()) : 0, module,
                      uint32_t(st.samples),
                      uint32_t(std::popcount(u.request->used_texture_mask)),
                      st.geometry_type != 0, g_xps360_6s_forced,
                      xps360_7b2_area, xps360_7b2_blend)) {
    return false;
  }
  xps360_uber_texture_mask_ = u.request->used_texture_mask;
  bool xps360_new_pair = false;  // XPS360 5z
  {
    // XPS360 6k: kinds of uber draws (what the guest could see differently).
    const uint64_t now = xe::Clock::QueryHostTickCount();
    auto pit = u.pairs_seen.emplace(pair_key, now);
    if (pit.second) {
      ++u.new_pairs;
      xps360_new_pair = true;
    } else if (now - pit.first->second >
               5 * xe::Clock::QueryHostTickFrequency()) {
      ++u.kinds[6];
      u.old_pair = pair_key;
    }
    if (!ps) ++u.kinds[0];
    if (active_segment_.report_measuring()) {
      ++u.kinds[1];
      // XPS360 6s report: counted as visible at least (6j's rule).
      zpd_current_report_.xps360_unmeasured = true;
    }
    if (vs->memexport_eM_written()) ++u.kinds[2];
    if (st.geometry_type) ++u.kinds[3];
    if (st.vertex_shader == u.modules[kXps360UberVs] ||
        module == kXps360UberPs || module == kXps360UberPsDepth ||
        module == kXps360UberPsDepthSample) {
      ++u.kinds[4];
    }
    if (module == kXps360UberPsDepthSample ||
        module == kXps360UberPsDepthSample16 ||
        module == kXps360UberPsDepthSample8) {
      ++u.kinds[5];
    }
  }
  // Push constants.
  p.expand = xps360_expand;  // XPS360 6s expand
  p.index_base = g_xps360_6s_index_base;
  p.interpolator_mask = interpolator_mask;
  p.vs_flags = (uint32_t(vsm.vertex.user_clip_plane_count) << 8) |
               (vsm.vertex.user_clip_plane_cull ? 4u : 0u) |
               (vsm.vertex.vertex_kill_and ? 2u : 0u);
  p.ps_flags = 0;
  p.ps_flags2 = 0;
  if (ps) {
    p.ps_flags = 1u | (ps->writes_color_targets() << 1) |
                 (psm.pixel.param_gen_enable
                      ? (0x20u | (uint32_t(psm.pixel.param_gen_interpolator)
                                  << 6))
                      : 0u) |
                 (writes_depth ? 0x800u : 0u) |
                 (mode == DSMode::kEarlyHint &&
                          ps->implicit_early_z_write_allowed()
                      ? 0x1000u
                      : 0u) |
                 (render_target_cache_->IsMsaa2xSupported(true) ? 0x2000u
                                                                : 0u);
    p.ps_flags2 =
        (psm.pixel.interpolators_centroid & 0xFFFFu) |
        (uint32_t(psm.pixel.rt0_blend_rgb_factor_for_premult) << 16) |
        (uint32_t(psm.pixel.rt0_blend_a_factor_for_premult) << 21) |
        (uint32_t(mode) << 26);
  } else {
    // Premultiply factors kOne; XPS360 5z: the float24 substitute's mode.
    p.ps_flags2 = (1u << 16) | (1u << 21) | (uint32_t(mode) << 26);
    if (st.float24_substitute) {
      ++u.float24_substitutes;
    }
  }
  if (xps360_new_pair && cvars::ps5_uber_log_pairs) {
    // XPS360 5z: what a new pair draws with (picture bisecting).
    VulkanRenderTargetCache::RenderPassKey rp =
        render_target_cache_->last_update_render_pass_key();
    XELOGI(
        "XPS360 5z pair: VS {:016X} PS {:016X} module {} gs {} vsf {:X} psf "
        "{:X} psf2 {:X} mask {:X}; rp {:08X} (msaa {}, used {:X}, depth {}, "
        "colors {} {} {} {}); samples {} colors {}; blend {}{}{}{} wmask "
        "{:X}{:X}{:X}{:X}; eq0 {} {} {} / {} {} {}; depth t{} w{} op {}; "
        "stencil {}; f24 {}",
        vs->ucode_data_hash(), ps ? ps->ucode_data_hash() : 0, module,
        st.geometry_type, p.vs_flags, p.ps_flags, p.ps_flags2,
        p.interpolator_mask, rp.key, uint32_t(rp.msaa_samples),
        uint32_t(rp.depth_and_color_used), uint32_t(rp.depth_format),
        uint32_t(rp.color_0_view_format), uint32_t(rp.color_1_view_format),
        uint32_t(rp.color_2_view_format), uint32_t(rp.color_3_view_format),
        uint32_t(st.samples), st.color_attachment_count, st.blend_enable[0],
        st.blend_enable[1], st.blend_enable[2], st.blend_enable[3],
        st.write_mask[0], st.write_mask[1], st.write_mask[2], st.write_mask[3],
        uint32_t(st.blend_equation[0].srcColorBlendFactor),
        uint32_t(st.blend_equation[0].dstColorBlendFactor),
        uint32_t(st.blend_equation[0].colorBlendOp),
        uint32_t(st.blend_equation[0].srcAlphaBlendFactor),
        uint32_t(st.blend_equation[0].dstAlphaBlendFactor),
        uint32_t(st.blend_equation[0].alphaBlendOp), st.depth_test,
        st.depth_write, uint32_t(st.depth_compare), st.stencil_test,
        st.float24_substitute);
  }
  return true;
}

bool VulkanCommandProcessor::Xps360UberFillTable() {
  Xps360UberResources& u = *xps360_uber_;
  Xps360UberTicks ticks(u.cpu_ticks[1]);
  uint32_t* table = reinterpret_cast<uint32_t*>(
      u.ring_mapping + u.block_offset + kXps360UberTableOffset);
  if (!u.request->used_texture_mask && u.request->samplers.empty()) {
    std::memset(table, 0, kXps360UberTableSize);
    // XPS360 8a: the flags still carry the draw resolution scale (the pixel
    // shader's param gen reads it: host -> guest pixel position). Only the
    // scale bits: at 1x the table stays all zero as before.
    table[kXps360UberTftFlags] =
        (std::min(texture_cache_->draw_resolution_scale_x(), 15u) << 8) |
        (std::min(texture_cache_->draw_resolution_scale_y(), 15u) << 12);
    return true;
  }
  if (!Xps360UberTfetchFillTable(*u.request, table)) {
    ++u.rejects_table;
    return false;
  }
  return true;
}

void VulkanCommandProcessor::Xps360UberBind() {
  Xps360UberResources& u = *xps360_uber_;
  Xps360UberTicks ticks(u.cpu_ticks[2]);
  const RegisterFile& regs = *register_file_;
  uint8_t* block = u.ring_mapping + u.block_offset;
  std::memcpy(block + kXps360UberSysOffset, &system_constants_,
              sizeof(SpirvShaderTranslator::SystemConstants));
  std::memcpy(block + kXps360UberFloatVsOffset,
              &regs[XE_GPU_REG_SHADER_CONSTANT_000_X], kXps360UberFloatSize);
  std::memcpy(block + kXps360UberFloatPsOffset,
              &regs[XE_GPU_REG_SHADER_CONSTANT_256_X], kXps360UberFloatSize);
  std::memcpy(block + kXps360UberBoolLoopOffset,
              &regs[XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031],
              kXps360UberBoolLoopSize);
  std::memcpy(block + kXps360UberFetchOffset,
              &regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0],
              kXps360UberFetchSize);
  ui::vulkan::util::FlushMappedMemoryRange(
      GetVulkanDevice(), u.ring_memory, u.ring_memory_type, u.block_offset,
      VkDeviceSize(kXps360UberRingChunk) * kXps360UberRingChunks,
      kXps360UberBlockSize);
  Xps360UberState& st = u.state;
  st.viewport = dynamic_viewport_;
  st.scissor = dynamic_scissor_;
  {  // XPS360 7b: begin timestamp of this uber draw.
    Xps360UberCost& c = u.cost;
    st.xps360_7b_stamp = 0;
    st.xps360_7b_stamp_only = 0;
    st.xps360_7b_pool = c.pool;
    c.open_slot = -1;
    if (c.pending_valid) {
      c.pending_valid = false;
      const uint32_t idx = uint32_t(c.write % kXps360CostSlots);
      if (c.slots[idx].used) {
        ++c.unmeasured;
      } else {
        Xps360CostEntry& e = c.slots[idx];
        e = c.pending;
        e.submission = GetCurrentSubmission();
        e.area = st.scissor.extent.width * st.scissor.extent.height;
        e.used = 1;
        ++c.write;
        st.xps360_7b_stamp = 1 + idx * 2;
        c.open_slot = int32_t(idx);
      }
    }
  }
  deferred_command_buffer_.CmdXps360Uber(st);
  st.xps360_7b_stamp = 0;
  const uint32_t base = u.block_offset;
  const uint32_t offsets[6] = {
      base + kXps360UberSysOffset,      base + kXps360UberFloatVsOffset,
      base + kXps360UberFloatPsOffset,  base + kXps360UberBoolLoopOffset,
      base + kXps360UberFetchOffset,    base + kXps360UberTableOffset};
  const VkDescriptorSet sets01[2] = {
      current_graphics_descriptor_sets_
          [SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram],
      u.set1};
  deferred_command_buffer_.CmdVkBindDescriptorSets(
      VK_PIPELINE_BIND_POINT_GRAPHICS, u.layout, 0, 2, sets01, 6, offsets);
  deferred_command_buffer_.CmdVkBindDescriptorSets(
      VK_PIPELINE_BIND_POINT_GRAPHICS, u.layout, 3, 1, &xps360_bindless_set_,
      0, nullptr);
  deferred_command_buffer_.CmdVkPushConstants(
      u.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
      sizeof(Xps360UberPush), &u.push);
  ++u.draws;
  ++g_xps360_uber_draw_count;  // XPS360 6k
  ++u.frame_draws;
}

void VulkanCommandProcessor::Xps360UberAfterDraw() {
  // The shader-object draw replaced the bound pipeline, descriptor sets and
  // viewport/scissor flavor: Edge rebinds all of it for its next draw.
  current_guest_graphics_pipeline_ = VK_NULL_HANDLE;
  current_external_graphics_pipeline_ = VK_NULL_HANDLE;
  current_guest_graphics_pipeline_layout_ = nullptr;
  current_graphics_descriptor_sets_bound_up_to_date_ = 0;
  dynamic_viewport_update_needed_ = true;
  dynamic_scissor_update_needed_ = true;
  xps360_uber_texture_mask_ = 0;
  // XPS360 7b: end timestamp of the uber draw just recorded.
  Xps360UberCost& c = xps360_uber_->cost;
  if (c.open_slot >= 0) {
    Xps360UberState s = xps360_uber_->state;
    s.xps360_7b_pool = c.pool;
    s.xps360_7b_stamp = 2 + uint32_t(c.open_slot) * 2;
    s.xps360_7b_stamp_only = 1;
    deferred_command_buffer_.CmdXps360Uber(s);
    c.open_slot = -1;
  }
}

void VulkanCommandProcessor::Xps360UberLog() {
  if (!xps360_uber_) {
    return;
  }
  Xps360UberResources& u = *xps360_uber_;
  // XPS360 7t: collect the uber timestamps before the 6k boundary.
  if (uint64_t(frame_current_) != u.cost_collect_frame) {  // XPS360 7b
    u.cost_collect_frame = uint64_t(frame_current_);
    Xps360CostCollect(u.cost, GetVulkanDevice(), GetCompletedSubmission());
  }
  if (cvars::ps5_uber_budget_ms) {  // XPS360 6k
    Xps360UberBudgetFrame(u, uint64_t(frame_current_), gpu_time_total_ns_);
  }
  uint64_t now = xe::Clock::QueryHostTickCount();
  if (u.cost.any &&  // XPS360 7b: totals every 10 s
      now - u.cost_line_ticks >= 10 * xe::Clock::QueryHostTickFrequency()) {
    Xps360UberCost& c = u.cost;
    c.any = false;
    u.cost_line_ticks = now;
    XELOGI("XPS360 7b uber cost: {} uber draws measured ({} not), {} pairs "
           "({} heavy); refused: heavy pair {}, frame budget {}; kept (not "
           "skippable) {}; guard {}; worst draw {:.1f} ms, worst uber frame "
           "{:.1f} ms; first-draw prior {:.2f} / full-screen {:.2f} ms",
           c.measured, c.unmeasured, c.pairs.size(), c.heavy_pairs,
           c.refused_heavy, c.refused_frame, c.refused_noskip,
           c.engaged ? (cvars::ps5_uber_cost_guard ? "engaged" : "seen, off")
                     : "not engaged",
           c.worst_draw_ms, c.worst_frame_ms, c.prior_ms[0], c.prior_ms[1]);
    XELOGI("XPS360 7b2 uber cap: {} frames capped at {} ms predicted, {} "
           "uber draws refused; model c0 {:.3f} ms (rectangles {:.3f}), "
           "measured/model mesh {:.2f} full-screen {:.2f}",
           c.cap_frames, cvars::ps5_uber_cap_ms, c.refused_cap, c.c0_ms,
           c.c0_rect_ms,
           Xps360CapRatio(c, 0), Xps360CapRatio(c, 1));
    XELOGI("XPS360 7t uber refusals: cap frame factor x{:.2f} (from {} "
           "measured frames); cost refusals held as risky {}; 6k budget "
           "boundaries over target only by non-uber GPU work {} (cap kept), "
           "6k refusals not made (no skip path, drawn) {}",
           c.frame_corr, c.corr_frames, c.refused_held, u.budget_not_uber,
           u.budget_kept);
  }
  if (now - u.log_ticks < xe::Clock::QueryHostTickFrequency()) {
    return;
  }
  {
    // XPS360 5z: the run-time force switch.
    FILE* ff = xps360::DevHooks()  // XPS360 rel1
                   ? std::fopen("/data/xps360/uber.force", "rb")
                   : nullptr;
    bool force = ff != nullptr;
    if (ff) std::fclose(ff);
    if (force != g_xps360_uber_force_file) {
      XELOGI("XPS360 5z: uber force file {}", force ? "on" : "off");
      g_xps360_uber_force_file = force;
    }
  }
  if (!cvars::ps5_uber_log) {
    u.log_ticks = now;
    return;
  }
  u.log_ticks = now;
  const double tick_ms = 1000.0 / double(xe::Clock::QueryHostTickFrequency());
  auto ms = [tick_ms](uint64_t t) { return double(t) * tick_ms; };
  if (!u.draws && !u.rejects_state && !u.rejects_module && !u.rejects_ring &&
      !u.rejects_table && !u.report_refused && !u.rejects_budget) {
    return;
  }
  // XPS360 6k: kinds of this second's uber draws.
  XELOGI(
      "XPS360 6k uber kinds: PS-less {}, in a query report {}, memexport VS "
      "{}, GS {}, 32-register {}, per-sample PS {}, pairs older than 5 s {} "
      "(e.g. {:016X}); query-report draws kept off uber {}; over the GPU "
      "budget {} (lowest cap {}, GPU ms per frame without uber {:.1f}); "
      "6s rect/quad refused (VS over 16 registers) {}",
      u.kinds[0], u.kinds[1], u.kinds[2], u.kinds[3], u.kinds[4], u.kinds[5],
      u.kinds[6], u.old_pair, u.report_refused, u.rejects_budget,
      u.cap_low == UINT32_MAX ? -1 : int64_t(u.cap_low), u.base_gpu_ms,
      u.rejects_linked_regs);
  u.rejects_linked_regs = 0;  // XPS360 6s
  u.rejects_budget = 0;
  u.cap_low = UINT32_MAX;
  for (uint32_t& n : u.kinds) {
    n = 0;
  }
  u.report_refused = 0;
  u.old_pair = 0;
  XELOGI(
      "XPS360 5u uber: {} draws, {} new VS/PS pairs (frame {}); fallbacks: "
      "state {}, module {}, ring/arena {}, textures {}; arena {} KB; not "
      "drawable: not ready {}, VS type {} (last {}), primitive {} (last {}), "
      "VS {}, PS "
      "{}, PS-less float24 {}; float24 substitutes {}; GPU-thread CPU ms: "
      "prepare {:.2f}, table "
      "{:.2f}, bind {:.2f}",
      u.draws, u.new_pairs, frame_current_, u.rejects_state, u.rejects_module,
      u.rejects_ring, u.rejects_table, u.arena_used_dwords / 256,
      u.not_candidate[0], u.not_candidate[1], u.last_refused_vs_type,
      u.not_candidate[2],
      u.last_refused_primitive, u.not_candidate[3], u.not_candidate[4],
      u.not_candidate[5], u.float24_substitutes, ms(u.cpu_ticks[0]),
      ms(u.cpu_ticks[1]),
      ms(u.cpu_ticks[2]));
  u.cpu_ticks[0] = u.cpu_ticks[1] = u.cpu_ticks[2] = 0;
  for (uint32_t& n : u.not_candidate) {
    n = 0;
  }
  u.draws = u.new_pairs = u.float24_substitutes = 0;
  u.rejects_state = u.rejects_module = u.rejects_ring = u.rejects_table = 0;
}

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe
