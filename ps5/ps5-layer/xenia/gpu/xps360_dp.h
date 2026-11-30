/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 dp (2026-11-25): X-GPU step 1, the Draw Plan.                        *
 *                                                                            *
 * The DS memos ("remember the last draw") were keyed by ONE register         *
 * generation that moves on any changed render register, so a draw that only *
 * moved its index offset, alpha reference, blend constants, scissor or       *
 * viewport lost every memo (pipeline, shader modifications, viewport, render *
 * target update, system-constant state part).                                *
 *                                                                            *
 * Here the render registers (0x0000-0x3FFF) are split into blocks, and every *
 * per-draw decision has its own version that moves only when a register of  *
 * a block that decision reads changes (read sets from the code: see the     *
 * table below and DP-NOTES in PROGRESS). A register not listed moves every  *
 * decision (as the old generation did), so an unknown read is always safe.  *
 * The versions move in exactly the places the DS generation moves           *
 * (WriteRegister, the ds3 A1 class-table flush, a register-file restore,    *
 * the DS reset), so registers stored without WriteRegister (the draw        *
 * packet's initiator / DMA words) stay explicit parts of the keys as before.*
 *                                                                            *
 * Decisions (bit = version index):                                           *
 *   F front     viz / rasterization / pixel-shader-needed / interpolators,  *
 *               normalized depth + colour mask, host polygon offset, the    *
 *               shader modifications                                         *
 *   P pipeline  the DS pipeline memo (GetCurrentStateDescription)            *
 *   R rt        2z render-target Update skip (Update + EstimateMaxY)         *
 *   V viewport  the DS viewport memo (SetupRegisterValues)                   *
 *   D dynamic   UpdateDynamicState skipped when nothing it reads moved       *
 *   S sysconst  3e system-constant state part                                *
 *                                                                            *
 * ps5_draw_plan (off = DS as before), ps5_draw_plan_verify N (1 in N plan   *
 * hits of each decision also run the full path and compare; mismatches are *
 * logged and the full result is used), ps5_draw_plan_meter ("XPS360 dp:"   *
 * line every 300 swaps), ps5_draw_plan_census (top changed registers).       *
 ******************************************************************************
 */

#ifndef XENIA_GPU_XPS360_DP_H_
#define XENIA_GPU_XPS360_DP_H_

#include <array>
#include <cstdint>
#include <cstring>

#ifndef XPS360_DP_HOST_TEST
#include "xenia/base/cvar.h"

DECLARE_bool(ps5_draw_plan);
DECLARE_uint32(ps5_draw_plan_verify);
DECLARE_bool(ps5_draw_plan_meter);
DECLARE_bool(ps5_draw_plan_census);
#endif

namespace xe {
namespace gpu {
namespace xps360_dp {

enum : uint8_t {
  kF = 1u << 0,  // front: analysis + depth/colour masks + modifications
  kP = 1u << 1,  // pipeline
  kR = 1u << 2,  // render targets (2z)
  kV = 1u << 3,  // viewport
  kD = 1u << 4,  // dynamic state
  kS = 1u << 5,  // system constants (3e state part)
  kAll = 0x3F,
};
enum : uint32_t { iF, iP, iR, iV, iD, iS, kCount };
constexpr uint32_t kStateRegs = 0x4000;  // below the float constants
// Mode tag: a DS key holding a version never equals one holding the old
// generation (switching the cvar at a swap can't make a false hit).
constexpr uint64_t kTag = uint64_t(1) << 63;

// Which decisions read a register (hardware register numbers; the .inc
// static_asserts them against register_table.inc). Read sets, from the code:
//  F: IsVIZSurveyDraw, IsRasterizationPotentiallyDone, IsPrimitivePolygonal,
//     IsPixelShaderNeededWithRasterization, GetInterpolatorInputMask,
//     GetNormalizedDepthControl / ColorMask, GetHostDepthPolygonOffsetIfNeeded,
//     DoesCoverageDependOnAlpha, Get{Vertex,Pixel}ShaderModification
//     (+ IsDrawScaleNative).
//  P: GetCurrentStateDescription, WritePipelineRenderTargetDescription,
//     IsPrimitivePolygonal (+ draw scale).
//  R: RenderTargetCache::Update, GetScissor, EstimateMaxY.
//  V: GetViewportInfoArgs::SetupRegisterValues.
//  D: UpdateDynamicState, GetScissor, GetPreferredFacePolygonOffset.
//  S: UpdateSystemConstantValues (host render-target path), IsPrimitiveLine.
// Every register not in this list: all decisions.
constexpr std::array<uint8_t, kStateRegs> BuildMask() {
  std::array<uint8_t, kStateRegs> m{};
  for (uint32_t i = 0; i < kStateRegs; ++i) m[i] = kAll;
  auto set = [&m](uint32_t first, uint32_t last, uint8_t v) {
    for (uint32_t i = first; i <= last; ++i) m[i] = v;
  };
  set(0x2006, 0x200D, kR);       // COHER_DEST_BASE_0..7 (no draw reads; R kept)
  set(0x200E, 0x200F, kR | kD);  // PA_SC_SCREEN_SCISSOR_TL/BR
  set(0x2081, 0x2082, kR | kD);  // PA_SC_WINDOW_SCISSOR_TL/BR
  set(0x2083, 0x208B, kR | kD);  // PA_SC_CLIPRECT_* (no reads seen)
  set(0x2100, 0x2102, kS);       // VGT_MAX/MIN_VTX_INDX, VGT_INDX_OFFSET
  set(0x2103, 0x2103, kS);       // VGT_MULTI_PRIM_IB_RESET_INDX (prim. proc.)
  set(0x2104, 0x2104, kF);       // RB_COLOR_MASK
  set(0x2105, 0x2108, kD);       // RB_BLEND_RED/GREEN/BLUE/ALPHA
  set(0x2109, 0x210B, kS);       // RB_FOG_COLOR_* (no reads seen)
  set(0x210C, 0x210D, kD);       // RB_STENCILREFMASK_BF, RB_STENCILREFMASK
  set(0x210E, 0x210E, kS);       // RB_ALPHA_REF
  set(0x210F, 0x2114, kV | kR);  // PA_CL_VPORT_* (EstimateMaxY reads Y)
  // SQ_PROGRAM_CNTL, SQ_CONTEXT_MISC, SQ_INTERPOLATOR_CNTL: read by F only
  // and written with every shader change - their VALUES are in F's keys (the
  // front plan and the modification memo), so they move no version and the
  // plans of alternating shader pairs stay.
  set(0x2180, 0x2182, 0);
  set(0x2206, 0x2206, kV | kR | kS);  // PA_CL_VTE_CNTL
  set(0x2280, 0x2281, kS);            // PA_SU_POINT_SIZE / MINMAX
  set(0x2286, 0x2287, kS);            // VGT_HOS_MAX/MIN_TESS_LEVEL
  set(0x2302, 0x2302, kV | kR | kS);  // PA_SU_VTX_CNTL
  set(0x2318, 0x2326, kR);  // RB_COPY_*, clears, sample count, dest mask
  set(0x2380, 0x2383, kF | kD);  // PA_SU_POLY_OFFSET_*
  set(0x2384, 0x2387, kS);       // PA_CL_POINT_* (no reads seen)
  set(0x2388, 0x239F, kS);       // PA_CL_UCP_0_X .. 5_W
  return m;
}
inline constexpr std::array<uint8_t, kStateRegs> kMask = BuildMask();

inline void Bump(uint64_t* ver, uint32_t m) {
  while (m) {
    ++ver[__builtin_ctz(m)];
    m &= m - 1;
  }
}
inline void BumpAll(uint64_t* ver) {
  for (uint32_t i = 0; i < kCount; ++i) ++ver[i];
}

// ---- switches (GPU thread; refreshed at every guest swap) ------------------
struct Flags {
  bool on = false, meter = false, census = false;
  uint32_t verify = 0;
};
inline Flags f;

// ---- counters (GPU thread) -------------------------------------------------
struct Counters {
  uint64_t draws = 0;
  uint64_t hit[kCount] = {}, miss[kCount] = {};
  uint64_t extra[kCount] = {};  // hits the old single generation would miss
  uint64_t verified[kCount] = {}, bad[kCount] = {};
};
inline Counters g;
inline uint64_t total_bad = 0;      // since launch
inline uint64_t total_verified = 0;
inline uint32_t bad_logs = 0;       // mismatch lines left to print
inline uint32_t verify_tick[kCount] = {};
inline const char* const kName[kCount] = {"front", "pipeline", "rt",
                                          "viewport", "dynamic", "sysconst"};
// 1 in N hits of decision i are verified.
inline bool VerifyNow(uint32_t i) {
  if (!f.verify) return false;
  if (++verify_tick[i] < f.verify) return false;
  verify_tick[i] = 0;
  return true;
}

// ---- census: which state registers change between draws --------------------
inline uint64_t census_dirty[kStateRegs / 64] = {};
inline uint32_t census_count[kStateRegs] = {};
inline void CensusMark(uint32_t index) {
  census_dirty[index >> 6] |= uint64_t(1) << (index & 63);
}
inline void CensusDraw() {
  for (uint32_t w = 0; w < kStateRegs / 64; ++w) {
    uint64_t b = census_dirty[w];
    if (!b) continue;
    census_dirty[w] = 0;
    while (b) {
      ++census_count[w * 64 + __builtin_ctzll(b)];
      b &= b - 1;
    }
  }
}

}  // namespace xps360_dp
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_XPS360_DP_H_
