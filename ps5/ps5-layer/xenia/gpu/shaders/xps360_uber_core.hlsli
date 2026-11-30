// XPS360 ubershader core (plan K:\hydroid-work\tmp\ubershader_plan.md, P2):
// one Xenos ucode interpreter for vertex and pixel shaders. A port of Edge's
// CPU ShaderInterpreter (shader_interpreter.cc, Triang3l) semantics:
//  - control flow: exec / cond_exec (bool, predicate, predicate clean),
//    loop_start / loop_end (aL, repeat, predicated break), cond_call / return
//    (4 deep), cond_jmp, alloc (nop), end of program;
//  - ALU: all 30 vector + 51 scalar opcodes, Direct3D 9 multiply (0 * x = +0),
//    denormal flush of sources, round toward zero in vertex shaders
//    (alu_round_toward_zero), bit-exact Xenos rcp / rsq / sqrt / exp / log
//    (xenos.cc estimates), a0 / aL relative constants and temporaries,
//    predication, exports, pixel kill;
//  - vertex fetch: every Xenos vertex format, signed / normalized / repeating
//    fraction modes, exp_adjust, vfetch_mini;
//  - texture unit: tfetch and the get* opcodes through XeUberTextureFetch (P3b),
//    setTexLOD / setGradient* kept here.
// Contract and hooks: xps360_uber_interface.hlsli. Compiles as Slang to
// SPIR-V (PS5) and to C++ (slangc -target cpp) for the PC parity harness.

#ifndef XPS360_UBER_CORE_HLSLI_
#define XPS360_UBER_CORE_HLSLI_

#include "xps360_uber_xenos_tables.hlsli"

#ifndef XE_UNROLL
#define XE_UNROLL [unroll]
#endif

#ifndef XE_UBER_MEMEXPORT
#define XE_UBER_MEMEXPORT 0  // front-end: XeUberMemExportReset / Flush
#endif

#ifndef XE_UBER_MAX_CF_STEPS
#define XE_UBER_MAX_CF_STEPS 65536u  // backstop against malformed loops
#endif

static float4 xe_r[XE_UBER_REG_COUNT];
static int xe_a0;
static float xe_ps;    // previous scalar
static bool xe_p0;     // predicate
static uint xe_loop_depth;
static uint xe_loop_const[4];
static uint xe_loop_iter[4];
static uint xe_call_depth;
static uint xe_call_ret[4];
static uint xe_vf_fc;      // last full vfetch: fetch constant, index, stride
static uint xe_vf_index;
static uint xe_vf_stride;
static XeUberTextureState xe_tex;
static uint xe_stage;
static bool xe_killed;
// XPS360 5z: control flow stays uniform across the wave (one ucode fetch for
// all lanes), so per-lane predicated exec / exece run with a lane mask, as the
// translator's per-invocation branches: xe_lane_active = this lane executes
// the current exec block, xe_lane_live = this lane has not reached its end of
// program (a predicated exece ends only the lanes that pass).
static bool xe_lane_active;
static bool xe_lane_live;
// A lane that took a divergent forward cond_jmp waits for the shared control
// flow to reach its target (XE_UBER_NO_RESUME = running).
#define XE_UBER_NO_RESUME 0xFFFFFFFFu
static uint xe_lane_resume;
bool XeLaneRunning() {
  return xe_lane_live && xe_lane_resume == XE_UBER_NO_RESUME;
}

//-----------------------------------------------------------------------------
// Bits and small helpers.
//-----------------------------------------------------------------------------
uint XeBits(uint v, uint first, uint count) {
  return (v >> first) & ((1u << count) - 1u);
}
int XeSBits(uint v, uint first, uint count) {
  return int(v << (32u - first - count)) >> (32u - count);
}
float XeFlushDenormal(float v) {
  uint b = asuint(v);
  b &= (b & 0x7F800000u) != 0u ? 0xFFFFFFFFu : 0x80000000u;
  return asfloat(b);
}
bool XeIsNan(float v) { return (asuint(v) & 0x7FFFFFFFu) > 0x7F800000u; }
bool XeIsInf(float v) { return (asuint(v) & 0x7FFFFFFFu) == 0x7F800000u; }
bool XeIsFinite(float v) { return (asuint(v) & 0x7F800000u) != 0x7F800000u; }
static const float XE_FLT_MAX = 3.402823466e+38;

// aL of the innermost loop (IPR2015-00325 range).
int XeLoopAddress() {
  if (xe_loop_depth == 0u) {
    return 0;
  }
  uint c = xe_loop_const[xe_loop_depth - 1u];
  int start = int(XeBits(c, 8u, 8u));
  int step = XeSBits(c, 16u, 8u);
  int v = int(xe_loop_iter[xe_loop_depth - 1u]) * step + start;
  return clamp(v, -256, 256);
}

// Temporaries: address & 127 as Edge; beyond the 32 kept, reads are 0 and
// writes are dropped (P0: no shader of the measured titles goes there).
uint XeTempIndex(uint address, bool relative) {
  return uint(int(address) + (relative ? XeLoopAddress() : 0)) & 127u;
}
float4 XeTempGet(uint index) {
  // One indexed read (in range: min), no select chain over the file.
  float4 v = xe_r[index < XE_UBER_REG_COUNT ? index : XE_UBER_REG_COUNT - 1u];
  return index < XE_UBER_REG_COUNT ? v : float4(0.0, 0.0, 0.0, 0.0);
}
void XeTempSet(uint index, float4 value, uint mask) {
  if (index >= XE_UBER_REG_COUNT) {
    return;
  }
  float4 c = xe_r[index];
  if ((mask & 1u) != 0u) c.x = value.x;
  if ((mask & 2u) != 0u) c.y = value.y;
  if ((mask & 4u) != 0u) c.z = value.z;
  if ((mask & 8u) != 0u) c.w = value.w;
  xe_r[index] = c;
}
float XeComp(float4 v, uint c) {
  return c == 0u ? v.x : (c == 1u ? v.y : (c == 2u ? v.z : v.w));
}
// ALU swizzle: 2 bits per component, relative to the component index.
uint XeSwizzled(uint swizzle, uint component) {
  return ((swizzle >> (2u * component)) + component) & 3u;
}
float4 XeConst(uint address, bool relative, bool relative_is_a0) {
  int index = int(address);
  if (relative) {
    index += relative_is_a0 ? xe_a0 : XeLoopAddress();
  }
  if (index < 0) {
    return float4(0.0, 0.0, 0.0, 0.0);
  }
  return XeUberFloatConst(uint(index));
}

//-----------------------------------------------------------------------------
// Xenos arithmetic (vertex shaders round toward zero as the translator).
//-----------------------------------------------------------------------------
float XeRoundTowardZero(float rounded, bool rounded_away, float a, float b) {
  if (XeIsInf(rounded) && XeIsFinite(a) && XeIsFinite(b)) {
    return rounded < 0.0 ? -XE_FLT_MAX : XE_FLT_MAX;
  }
  return rounded_away ? asfloat(asuint(rounded) - 1u) : rounded;
}
float XeAdd(float a, float b) {
  precise float sum = a + b;
  if (xe_stage != XE_UBER_STAGE_VERTEX) {
    return sum;
  }
  precise float b_rounded = sum - a;
  precise float error = (a - (sum - b_rounded)) + (b - b_rounded);
  return XeRoundTowardZero(
      sum, sum != 0.0 && error != 0.0 && ((error < 0.0) != (sum < 0.0)), a, b);
}
float XeSub(float a, float b) { return XeAdd(a, -b); }
float XeMulRaw(float a, float b) {
  precise float product = a * b;
  if (xe_stage != XE_UBER_STAGE_VERTEX) {
    return product;
  }
  // The exact product minus the rounded one (one rounding in fma).
  precise float error = fma(a, b, -product);
  // Only a finite product can have rounded away (inf / NaN: fma gives NaN).
  bool away = XeIsFinite(product) && product != 0.0 && error != 0.0 &&
              ((error < 0.0) != (product < 0.0));
  return XeRoundTowardZero(product, away, a, b);
}
// Direct3D 9: 0 (or a flushed denormal) times anything is +0.
float XeMul(float a, float b) {
  return (a != 0.0 && b != 0.0) ? XeMulRaw(a, b) : 0.0;
}

uint XeRoundToOdd1(uint v) { return (v >> 1u) | (v & 1u); }
uint XeShiftRightSticky(uint v, uint shift) {
  return ((v >> shift) << 1u) | uint((v & ((1u << shift) - 1u)) != 0u);
}
// GetEstimateTerms of xenos.cc: x = square, y = square_coarse, z = cubic.
uint3 XeEstimateTerms(uint sqin, uint sq, uint sqc, uint blk, uint cub,
                      uint cubup, uint c3, uint offset) {
  uint square_input = XeShiftRightSticky(offset, sqin);
  uint square = XeRoundToOdd1((square_input * square_input) >> sq);
  uint square_coarse = XeRoundToOdd1(square >> sqc) << (sqc + 1u);
  uint cubic = c3 * XeShiftRightSticky(offset, blk);
  if (cubup != 0u) {
    cubic += (1u << cub) - 1u;
  }
  return uint3(square, square_coarse, XeRoundToOdd1(cubic >> cub));
}
uint XeRcpCoef(uint s, uint i) { return xe_uber_rcp_coef[s * 4u + i]; }
uint XeRsqCoef(uint s, uint i) { return xe_uber_rsq_coef[s * 4u + i]; }
uint XeSqrtCoef(uint s, uint i) { return xe_uber_sqrt_coef[s * 4u + i]; }
uint XeExpCoef(uint s, uint i) { return xe_uber_exp_coef[s * 4u + i]; }
uint XeLogCoef(uint s, uint i) { return xe_uber_log_coef[s * 4u + i]; }

uint XeRcpMantissa(uint segment, uint offset) {
  uint3 t = XeEstimateTerms(XE_UBER_RCP_SQIN, XE_UBER_RCP_SQ, XE_UBER_RCP_SQC,
                            XE_UBER_RCP_BLK, XE_UBER_RCP_CUB,
                            XE_UBER_RCP_CUBUP, XeRcpCoef(segment, 3u), offset);
  uint higher = XeRcpCoef(segment, 0u) +
                ((XeRcpCoef(segment, 2u) * t.x - t.z * t.y) >> (18u - 3u));
  uint c1 = XeRcpCoef(segment, 1u);
  uint linear = (c1 * (offset >> 12u) + ((c1 * (offset & 0xFFFu)) >> 12u)) >>
                (18u - 12u);
  return (higher - (linear + 1u)) >> 1u;
}
uint XeRsqMantissa(uint segment, uint offset) {
  uint3 t = XeEstimateTerms(XE_UBER_RSQ_SQIN, XE_UBER_RSQ_SQ, XE_UBER_RSQ_SQC,
                            XE_UBER_RSQ_BLK, XE_UBER_RSQ_CUB,
                            XE_UBER_RSQ_CUBUP, XeRsqCoef(segment, 3u), offset);
  uint higher = XeRsqCoef(segment, 0u) +
                ((XeRsqCoef(segment, 2u) * t.x - t.z * t.y) >> (19u - 3u));
  uint c1 = XeRsqCoef(segment, 1u);
  uint linear = (c1 * (offset >> 12u) + ((c1 * (offset & 0xFFFu)) >> 12u)) >>
                (19u - 12u);
  return (higher - (linear + 1u)) >> 1u;
}
float XeRcp(float value) {
  uint bits = asuint(value);
  uint sign = bits & 0x80000000u;
  uint exponent = (bits >> 23u) & 0xFFu;
  uint result;
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    result = bits;
  } else if (exponent == 0u) {
    result = sign | 0x7F800000u;
  } else if (exponent == 0xFFu) {
    result = sign;
  } else {
    int magnitude = (252 - int(exponent)) * (1 << 23) +
                    int(XeRcpMantissa((bits >> 18u) & 0x1Fu, bits & 0x3FFFFu));
    result = magnitude >= (1 << 23) ? (sign | uint(magnitude)) : 0u;
  }
  return asfloat(result);
}
float XeRsq(float value) {
  uint bits = asuint(value);
  uint sign = bits & 0x80000000u;
  uint exponent = (bits >> 23u) & 0xFFu;
  uint result;
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    result = bits;
  } else if (exponent == 0u) {
    result = sign | 0x7F800000u;
  } else if (sign != 0u) {
    result = 0xFFC00000u;
  } else if (exponent == 0xFFu) {
    result = 0u;
  } else {
    result = ((189u - ((exponent + 1u) >> 1u)) << 23u) +
             XeRsqMantissa(((bits >> 19u) & 0x1Fu) ^ 0x10u, bits & 0x7FFFFu);
  }
  return asfloat(result);
}
float XeSqrt(float value) {
  uint bits = asuint(value);
  uint exponent = (bits >> 23u) & 0xFFu;
  uint result;
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    result = bits;
  } else if (exponent == 0u) {
    result = bits & 0x80000000u;
  } else if ((bits & 0x80000000u) != 0u) {
    result = 0xFFC00000u;
  } else if (exponent == 0xFFu) {
    result = bits;
  } else {
    uint s = ((bits >> 19u) & 0x1Fu) ^ 0x10u;
    uint offset = bits & 0x7FFFFu;
    uint3 t = XeEstimateTerms(XE_UBER_SQRT_SQIN, XE_UBER_SQRT_SQ,
                              XE_UBER_SQRT_SQC, XE_UBER_SQRT_BLK,
                              XE_UBER_SQRT_CUB, XE_UBER_SQRT_CUBUP,
                              XeSqrtCoef(s, 3u), offset);
    uint higher =
        XeSqrtCoef(s, 0u) -
        ((XeSqrtCoef(s, 2u) * t.x - t.z * t.y + 0x7FFFu) >> 15u);
    uint c1 = XeSqrtCoef(s, 1u);
    uint linear =
        (c1 * (offset >> 12u) + ((c1 * (offset & 0xFFFu)) >> 12u)) >> 6u;
    result = (((exponent + 127u) >> 1u) << 23u) |
             (((linear + higher) >> 2u) & 0x7FFFFFu);
  }
  return asfloat(result);
}
uint XeExpMantissa(uint fraction) {
  uint s = fraction >> 18u;
  uint offset = fraction & 0x3FFFFu;
  uint3 t = XeEstimateTerms(XE_UBER_EXP_SQIN, XE_UBER_EXP_SQ, XE_UBER_EXP_SQC,
                            XE_UBER_EXP_BLK, XE_UBER_EXP_CUB,
                            XE_UBER_EXP_CUBUP, XeExpCoef(s, 3u), offset);
  uint higher = XeExpCoef(s, 0u) +
                ((XeExpCoef(s, 2u) * t.x + t.z * t.y) >> 14u);
  uint c1 = XeExpCoef(s, 1u);
  uint linear_low = c1 * (offset & 0x1FFu) + ((higher & 3u) << 17u);
  uint linear_high = c1 * (offset >> 9u) + (linear_low >> 9u);
  return ((higher >> 2u) + (linear_high >> 10u)) & 0x7FFFFFu;
}
float XeExp(float value) {
  uint bits = asuint(value);
  bool negative = (bits & 0x80000000u) != 0u;
  uint exponent = (bits >> 23u) & 0xFFu;
  uint result;
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    result = bits;
  } else if (exponent == 0u) {
    result = 0x3F800000u;
  } else if (exponent >= 127u + 7u) {
    result = negative ? 0u : 0x7F800000u;
  } else {
    uint significand = (bits & 0x7FFFFFu) | 0x800000u;
    uint fixedv = exponent >= 127u ? (significand << (exponent - 127u))
                  : (127u - exponent < 24u
                         ? (significand >> (127u - exponent))
                         : 0u);
    uint integer = fixedv >> 23u;
    uint fraction = fixedv & 0x7FFFFFu;
    if (!negative) {
      result = ((127u + integer) << 23u) | XeExpMantissa(fraction);
    } else if (fraction == 0u) {
      result = integer < 127u ? ((127u - integer) << 23u) : 0u;
    } else if (integer >= 126u) {
      result = 0u;
    } else {
      result = ((126u - integer) << 23u) | XeExpMantissa(0x7FFFFFu - fraction);
    }
  }
  return asfloat(result);
}
float XeLog(float value) {
  uint bits = asuint(value);
  uint exponent = (bits >> 23u) & 0xFFu;
  uint result;
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    result = bits;
  } else if (exponent == 0u) {
    result = 0xFF800000u;
  } else if ((bits & 0x80000000u) != 0u) {
    result = 0xFFC00000u;
  } else if (exponent == 0xFFu) {
    result = bits;
  } else {
    uint s = (bits >> 18u) & 0x1Fu;
    uint offset = bits & 0x3FFFFu;
    uint3 t = XeEstimateTerms(XE_UBER_LOG_SQIN, XE_UBER_LOG_SQ, XE_UBER_LOG_SQC,
                              XE_UBER_LOG_BLK, XE_UBER_LOG_CUB,
                              XE_UBER_LOG_CUBUP, XeLogCoef(s, 3u), offset);
    uint c1 = XeLogCoef(s, 1u);
    uint linear =
        (c1 * (offset >> 9u) + ((c1 * (offset & 0x1FFu)) >> 9u)) >> 8u;
    uint mantissa_log =
        XeLogCoef(s, 0u) + linear -
        ((XeLogCoef(s, 2u) * t.x - t.z * t.y + 0x7FFFu) >> 15u);
    uint magnitude;
    uint sign;
    if (exponent >= 127u) {
      magnitude = ((exponent - 127u) << 25u) | mantissa_log;
      sign = 0u;
    } else {
      magnitude = ((126u - exponent) << 25u) | (mantissa_log ^ 0x1FFFFFFu);
      sign = 0x80000000u;
    }
    if (magnitude == 0u) {
      result = 0u;
    } else {
      uint msb = uint(firstbithigh(magnitude));
      uint significand = msb >= 23u ? (magnitude >> (msb - 23u))
                                    : (magnitude << (23u - msb));
      result = sign | ((msb + 102u) << 23u) | (significand & 0x7FFFFFu);
    }
  }
  return asfloat(result);
}

//-----------------------------------------------------------------------------
// Fetch.
//-----------------------------------------------------------------------------
// Xenos half: no infinity / NaN, denormals flushed.
float XeHalfToFloat(uint h) {
  uint mantissa = h & 0x3FFu;
  uint exponent = (h >> 10u) & 0x1Fu;
  if (exponent == 0u) {
    mantissa = 0u;
    exponent = uint(-112);
  }
  return asfloat(((h & 0x8000u) << 16u) | ((exponent + 112u) << 23u) |
                 (mantissa << 13u));
}

// Destination swizzle of a fetch (3 bits: 0-3 xyzw, 4 = 0, 5 = 1, 6 = 0, 7 =
// keep) into dst (aL-relative when dst_rel).
void XeStoreFetch(uint dst, bool dst_rel, uint swizzle, float4 v) {
  uint index = XeTempIndex(dst, dst_rel);
  float4 r = XeTempGet(index);
  uint mask = 0u;
  float4 o = r;
  XE_UNROLL for (uint c = 0u; c < 4u; ++c) {
    uint s = (swizzle >> (3u * c)) & 7u;
    float x = s < 4u ? XeComp(v, s) : (s == 5u ? 1.0 : 0.0);
    if (s != 7u) {
      mask |= 1u << c;
      if (c == 0u) o.x = x;
      if (c == 1u) o.y = x;
      if (c == 2u) o.z = x;
      if (c == 3u) o.w = x;
    }
  }
  XeTempSet(index, o, mask);
}

// One component of a packed format: width, offset in its dword.
float XePacked(uint dw, uint width, uint offset, bool is_signed,
               bool normalized, bool no_zero) {
  float v;
  if (is_signed) {
    v = float(int(dw << (32u - (width + offset))) >> (32u - width));
    if (normalized) {
      v = no_zero ? (v + 0.5) * 2.0 / float((1u << width) - 1u)
                  : max(-1.0, v / float((1u << (width - 1u)) - 1u));
    }
  } else {
    v = float((dw >> offset) & ((1u << width) - 1u));
    if (normalized) {
      v /= float((1u << width) - 1u);
    }
  }
  return v;
}

void XeVertexFetch(uint w0, uint w1, uint w2) {
  bool is_mini = XeBits(w1, 30u, 1u) != 0u;
  if (!is_mini) {
    uint src = XeBits(w0, 5u, 6u);
    bool src_rel = XeBits(w0, 11u, 1u) != 0u;
    uint src_comp = XeBits(w0, 30u, 2u);
    bool rounded = XeBits(w1, 15u, 1u) != 0u;
    float iv = XeComp(XeTempGet(XeTempIndex(src, src_rel)), src_comp);
    xe_vf_index = uint(int(floor(iv + (rounded ? 0.5 : 0.0))));
    xe_vf_fc = XeBits(w0, 20u, 5u) * 3u + XeBits(w0, 25u, 2u);
    xe_vf_stride = XeBits(w2, 0u, 8u);
  }
  uint format = XeBits(w1, 16u, 6u);
  bool is_signed = XeBits(w1, 12u, 1u) != 0u;
  bool normalized = XeBits(w1, 13u, 1u) == 0u;
  bool no_zero = XeBits(w1, 14u, 1u) != 0u;
  int exp_adjust = XeSBits(w1, 24u, 6u);
  int offset = XeSBits(w2, 8u, 23u);
  uint d_swizzle = XeBits(w1, 0u, 12u);
  uint4 d = XeUberGatherVertex(xe_vf_fc, xe_vf_index, xe_vf_stride, offset);
  float4 v = float4(0.0, 0.0, 0.0, 0.0);
  switch (format) {
    case 6u:  // 8_8_8_8
      v = float4(XePacked(d.x, 8u, 0u, is_signed, normalized, no_zero),
                 XePacked(d.x, 8u, 8u, is_signed, normalized, no_zero),
                 XePacked(d.x, 8u, 16u, is_signed, normalized, no_zero),
                 XePacked(d.x, 8u, 24u, is_signed, normalized, no_zero));
      break;
    case 7u:  // 2_10_10_10
      v = float4(XePacked(d.x, 10u, 0u, is_signed, normalized, no_zero),
                 XePacked(d.x, 10u, 10u, is_signed, normalized, no_zero),
                 XePacked(d.x, 10u, 20u, is_signed, normalized, no_zero),
                 XePacked(d.x, 2u, 30u, is_signed, normalized, no_zero));
      break;
    case 16u:  // 10_11_11
      v = float4(XePacked(d.x, 11u, 0u, is_signed, normalized, no_zero),
                 XePacked(d.x, 11u, 11u, is_signed, normalized, no_zero),
                 XePacked(d.x, 10u, 22u, is_signed, normalized, no_zero), 0.0);
      break;
    case 17u:  // 11_11_10
      v = float4(XePacked(d.x, 10u, 0u, is_signed, normalized, no_zero),
                 XePacked(d.x, 11u, 10u, is_signed, normalized, no_zero),
                 XePacked(d.x, 11u, 21u, is_signed, normalized, no_zero), 0.0);
      break;
    case 25u:  // 16_16
      v = float4(XePacked(d.x, 16u, 0u, is_signed, normalized, no_zero),
                 XePacked(d.x, 16u, 16u, is_signed, normalized, no_zero), 0.0,
                 0.0);
      break;
    case 26u:  // 16_16_16_16
      v = float4(XePacked(d.x, 16u, 0u, is_signed, normalized, no_zero),
                 XePacked(d.x, 16u, 16u, is_signed, normalized, no_zero),
                 XePacked(d.y, 16u, 0u, is_signed, normalized, no_zero),
                 XePacked(d.y, 16u, 16u, is_signed, normalized, no_zero));
      break;
    case 31u:  // 16_16_FLOAT
      v = float4(XeHalfToFloat(d.x & 0xFFFFu), XeHalfToFloat(d.x >> 16u), 0.0,
                 0.0);
      break;
    case 32u:  // 16_16_16_16_FLOAT
      v = float4(XeHalfToFloat(d.x & 0xFFFFu), XeHalfToFloat(d.x >> 16u),
                 XeHalfToFloat(d.y & 0xFFFFu), XeHalfToFloat(d.y >> 16u));
      break;
    case 33u:  // 32
    case 34u:  // 32_32
    case 35u:  // 32_32_32_32
      if (is_signed) {
        v = float4(float(int(d.x)), float(int(d.y)), float(int(d.z)),
                   float(int(d.w)));
        if (normalized) {
          v = no_zero ? (v + 0.5) / 2147483647.5 : v / 2147483647.0;
        }
      } else {
        v = float4(float(d.x), float(d.y), float(d.z), float(d.w));
        if (normalized) {
          v /= 4294967295.0;
        }
      }
      break;
    case 36u:  // 32_FLOAT
    case 37u:  // 32_32_FLOAT
    case 38u:  // 32_32_32_32_FLOAT
    case 57u:  // 32_32_32_FLOAT
      v = asfloat(d);
      break;
    default:
      break;
  }
  if (exp_adjust != 0) {
    v *= exp2(float(exp_adjust));
  }
  XeStoreFetch(XeBits(w0, 12u, 6u), XeBits(w0, 18u, 1u) != 0u, d_swizzle, v);
}

void XeTextureUnit(uint opcode, uint w0, uint w1, uint w2, bool write) {
  uint src = XeBits(w0, 5u, 6u);
  bool src_rel = XeBits(w0, 11u, 1u) != 0u;
  uint src_swizzle = XeBits(w0, 26u, 6u);
  float4 r = XeTempGet(XeTempIndex(src, src_rel));
  float4 coords = float4(XeComp(r, src_swizzle & 3u),
                         XeComp(r, (src_swizzle >> 2u) & 3u),
                         XeComp(r, (src_swizzle >> 4u) & 3u), r.w);
  if (opcode == XE_UBER_FETCH_SET_TEX_LOD) {
    if (write) xe_tex.lod = coords.x;
    return;
  }
  if (opcode == XE_UBER_FETCH_SET_GRADIENTS_H) {
    if (write) xe_tex.gradient_h = coords;
    return;
  }
  if (opcode == XE_UBER_FETCH_SET_GRADIENTS_V) {
    if (write) xe_tex.gradient_v = coords;
    return;
  }
  XeUberTextureInstruction instr;
  instr.opcode = opcode;
  instr.fetch_const = XeBits(w0, 20u, 5u);
  instr.words = uint3(w0, w1, w2);
  instr.coords = coords;
  instr.state = xe_tex;
  instr.stage = xe_stage;
  float4 v = XeUberTextureFetch(instr);
  if (!write) {
    return;
  }
  XeStoreFetch(XeBits(w0, 12u, 6u), XeBits(w0, 18u, 1u) != 0u,
               XeBits(w1, 0u, 12u), v);
}

void XeFetch(uint addr) {
  uint w0 = XeUberUcodeLoad(addr * 3u);
  uint w1 = XeUberUcodeLoad(addr * 3u + 1u);
  uint w2 = XeUberUcodeLoad(addr * 3u + 2u);
  // Predication: is_predicated w1 bit 31, condition w2 bit 31.
  bool pass = xe_lane_active &&
              ((w1 >> 31u) == 0u || (((w2 >> 31u) != 0u) == xe_p0));
  uint opcode = w0 & 0x1Fu;
  if (opcode == XE_UBER_FETCH_VERTEX) {
    if (pass) {
      XeVertexFetch(w0, w1, w2);
    }
  } else {
    // Texture ops run whatever the predicate (implicit derivatives need the
    // whole quad at the fetch); a failed predicate drops only the write.
    XeTextureUnit(opcode, w0, w1, w2, pass);
  }
}

//-----------------------------------------------------------------------------
// ALU.
//-----------------------------------------------------------------------------
float4 XeSource(uint reg, bool is_temp, uint swizzle, bool negate,
                bool const_rel, bool rel_is_a0) {
  float4 s;
  bool absolute = false;
  if (is_temp) {
    s = XeTempGet(XeTempIndex(reg & 0x3Fu, (reg & 0x40u) != 0u));
    absolute = (reg & 0x80u) != 0u;
  } else {
    s = XeConst(reg, const_rel, rel_is_a0);
  }
  float4 o;
  // XPS360 6e: identity swizzle (the common case) skips the per-component
  // select chains; the swizzle is wave-uniform (ucode), so this branch is too.
  if (swizzle == 0u) {
    o = s;
  } else {
    o.x = XeComp(s, XeSwizzled(swizzle, 0u));
    o.y = XeComp(s, XeSwizzled(swizzle, 1u));
    o.z = XeComp(s, XeSwizzled(swizzle, 2u));
    o.w = XeComp(s, XeSwizzled(swizzle, 3u));
  }
  o.x = XeFlushDenormal(o.x);
  o.y = XeFlushDenormal(o.y);
  o.z = XeFlushDenormal(o.z);
  o.w = XeFlushDenormal(o.w);
  if (absolute) {
    o = abs(o);
  }
  return negate ? -o : o;
}

float4 XeSelect4(bool4 c, float4 a, float4 b) {
  return float4(c.x ? a.x : b.x, c.y ? a.y : b.y, c.z ? a.z : b.z,
                c.w ? a.w : b.w);
}
float XeMax(float a, float b) { return a >= b ? a : b; }
float XeMin(float a, float b) { return a < b ? a : b; }
float XeDpTerm(float a, float b) {
  precise float p = a * b;
  return (a != 0.0 && b != 0.0) ? p : 0.0;
}

void XeAlu(uint addr) {
  uint w0 = XeUberUcodeLoad(addr * 3u);
  uint w1 = XeUberUcodeLoad(addr * 3u + 1u);
  uint w2 = XeUberUcodeLoad(addr * 3u + 2u);
  // Lanes outside the current (predicated) exec block do nothing.
  if (!xe_lane_active) {
    return;
  }
  // Predication: is_predicated w1 bit 28, condition w1 bit 27.
  if (XeBits(w1, 28u, 1u) != 0u && (XeBits(w1, 27u, 1u) != 0u) != xe_p0) {
    return;
  }
  uint vector_dest = XeBits(w0, 0u, 6u);
  bool vector_dest_rel = XeBits(w0, 6u, 1u) != 0u;
  uint scalar_dest = XeBits(w0, 8u, 6u);
  bool scalar_dest_rel = XeBits(w0, 14u, 1u) != 0u;
  bool is_export = XeBits(w0, 15u, 1u) != 0u;
  uint vector_mask = XeBits(w0, 16u, 4u);
  uint scalar_mask = XeBits(w0, 20u, 4u);
  bool vector_clamp = XeBits(w0, 24u, 1u) != 0u;
  bool scalar_clamp = XeBits(w0, 25u, 1u) != 0u;
  uint scalar_opc = XeBits(w0, 26u, 6u);
  uint swz3 = XeBits(w1, 0u, 8u);
  uint swz2 = XeBits(w1, 8u, 8u);
  uint swz1 = XeBits(w1, 16u, 8u);
  bool neg3 = XeBits(w1, 24u, 1u) != 0u;
  bool neg2 = XeBits(w1, 25u, 1u) != 0u;
  bool neg1 = XeBits(w1, 26u, 1u) != 0u;
  bool rel_is_a0 = XeBits(w1, 29u, 1u) != 0u;
  bool const1_rel = XeBits(w1, 30u, 1u) != 0u;
  bool const0_rel = XeBits(w1, 31u, 1u) != 0u;
  uint reg3 = XeBits(w2, 0u, 8u);
  uint reg2 = XeBits(w2, 8u, 8u);
  uint reg1 = XeBits(w2, 16u, 8u);
  uint vector_opc = XeBits(w2, 24u, 5u);
  bool sel3 = XeBits(w2, 29u, 1u) != 0u;
  bool sel2 = XeBits(w2, 30u, 1u) != 0u;
  bool sel1 = XeBits(w2, 31u, 1u) != 0u;
  // Constant addressing per source (ucode.h src_const_is_addressed).
  bool addr1 = const0_rel;
  bool addr2 = sel1 ? const0_rel : const1_rel;
  bool addr3 = (sel1 && sel2) ? const0_rel : const1_rel;

  uint vmask = is_export ? (vector_mask & ~scalar_mask) : vector_mask;
  uint smask = is_export ? (scalar_mask & ~vector_mask) : scalar_mask;

  // Vector operation.
  float4 a = XeSource(reg1, sel1, swz1, neg1, addr1, rel_is_a0);
  float4 b = XeSource(reg2, sel2, swz2, neg2, addr2, rel_is_a0);
  float4 c = XeSource(reg3, sel3, swz3, neg3, addr3, rel_is_a0);
  float4 v = float4(0.0, 0.0, 0.0, 0.0);
  bool kill = false;
  switch (vector_opc) {
    case 0u: v = float4(XeAdd(a.x, b.x), XeAdd(a.y, b.y), XeAdd(a.z, b.z),
                        XeAdd(a.w, b.w)); break;
    case 1u: v = float4(XeMul(a.x, b.x), XeMul(a.y, b.y), XeMul(a.z, b.z),
                        XeMul(a.w, b.w)); break;
    case 2u: v = float4(XeMax(a.x, b.x), XeMax(a.y, b.y), XeMax(a.z, b.z),
                        XeMax(a.w, b.w)); break;
    case 3u: v = float4(XeMin(a.x, b.x), XeMin(a.y, b.y), XeMin(a.z, b.z),
                        XeMin(a.w, b.w)); break;
    case 4u: v = XeSelect4(a == b, 1.0, 0.0); break;
    case 5u: v = XeSelect4(a > b, 1.0, 0.0); break;
    case 6u: v = XeSelect4(a >= b, 1.0, 0.0); break;
    case 7u: v = XeSelect4(a != b, 1.0, 0.0); break;
    case 8u: v = float4(XeSub(a.x, floor(a.x)), XeSub(a.y, floor(a.y)),
                        XeSub(a.z, floor(a.z)), XeSub(a.w, floor(a.w))); break;
    case 9u: v = trunc(a); break;
    case 10u: v = floor(a); break;
    case 11u: v = float4(XeAdd(XeMul(a.x, b.x), c.x), XeAdd(XeMul(a.y, b.y), c.y),
                         XeAdd(XeMul(a.z, b.z), c.z),
                         XeAdd(XeMul(a.w, b.w), c.w)); break;
    case 12u: v = XeSelect4(a == 0.0, b, c); break;
    case 13u: v = XeSelect4(a >= 0.0, b, c); break;
    case 14u: v = XeSelect4(a > 0.0, b, c); break;
    case 15u: {
      precise float d = 0.0;
      d += XeDpTerm(a.x, b.x);
      d += XeDpTerm(a.y, b.y);
      d += XeDpTerm(a.z, b.z);
      d += XeDpTerm(a.w, b.w);
      v = float4(d, d, d, d);
    } break;
    case 16u: {
      precise float d = 0.0;
      d += XeDpTerm(a.x, b.x);
      d += XeDpTerm(a.y, b.y);
      d += XeDpTerm(a.z, b.z);
      v = float4(d, d, d, d);
    } break;
    case 17u: {
      precise float d = 0.0;
      d += XeDpTerm(a.x, b.x);
      d += XeDpTerm(a.y, b.y);
      d += c.x;
      v = float4(d, d, d, d);
    } break;
    case 18u: {  // cube; operand a is .z_xy
      float x = a.z, y = a.w, z = a.x;
      float xa = abs(x), ya = abs(y), za = abs(z);
      if (za >= xa && za >= ya) {
        bool zn = z < 0.0;
        v = float4(-y, zn ? -x : x, z, zn ? 5.0 : 4.0);
      } else if (ya >= xa) {
        bool yn = y < 0.0;
        v = float4(yn ? -z : z, x, y, yn ? 3.0 : 2.0);
      } else {
        bool xn = x < 0.0;
        v = float4(-y, xn ? z : -z, x, xn ? 1.0 : 0.0);
      }
      v.z *= 2.0;
    } break;
    case 19u: {
      float m;
      if (a.x >= a.y && a.x >= a.z && a.x >= a.w) m = a.x;
      else if (a.y >= a.z && a.y >= a.w) m = a.y;
      else if (a.z >= a.w) m = a.z;
      else m = a.w;
      v = float4(m, m, m, m);
    } break;
    case 20u: case 21u: case 22u: case 23u: {
      bool cw = vector_opc == 20u ? b.w == 0.0
              : vector_opc == 21u ? b.w != 0.0
              : vector_opc == 22u ? b.w > 0.0 : b.w >= 0.0;
      bool cx = vector_opc == 20u ? b.x == 0.0
              : vector_opc == 21u ? b.x != 0.0
              : vector_opc == 22u ? b.x > 0.0 : b.x >= 0.0;
      xe_p0 = a.w == 0.0 && cw;
      float x = (a.x == 0.0 && cx) ? 0.0 : a.x + 1.0;
      v = float4(x, x, x, x);
    } break;
    case 24u: case 25u: case 26u: case 27u: {
      bool4 k = vector_opc == 24u ? (a == b)
              : vector_opc == 25u ? (a > b)
              : vector_opc == 26u ? (a >= b) : (a != b);
      bool any_k = k.x || k.y || k.z || k.w;
      kill = any_k;
      float x = any_k ? 1.0 : 0.0;
      v = float4(x, x, x, x);
    } break;
    case 28u: v = float4(1.0, XeMul(a.y, b.y), a.z, b.w); break;
    case 29u: {
      xe_a0 = int(floor(clamp(a.w, -256.0, 255.0) + 0.5));
      v = float4(XeMax(a.x, b.x), XeMax(a.y, b.y), XeMax(a.z, b.z),
                 XeMax(a.w, b.w));
    } break;
    default: break;
  }

  // Scalar operation operands.
  bool vector_3_operands = vector_opc == 11u || vector_opc == 12u ||
                           vector_opc == 13u || vector_opc == 14u ||
                           vector_opc == 17u;
  float s0 = 0.0, s1 = 0.0;
  if (scalar_opc >= 42u && scalar_opc <= 47u) {
    // mulsc / addsc / subsc: c#.w and r#.x (no absolute, negate on both).
    float4 cs = XeConst(reg3, addr3, rel_is_a0);
    s0 = XeFlushDenormal(XeComp(cs, XeSwizzled(swz3, 3u)));
    uint treg = (scalar_opc & 1u) | ((sel3 ? 1u : 0u) << 1u) | (swz3 & 0x3Cu);
    s1 = XeFlushDenormal(XeComp(XeTempGet(XeTempIndex(treg, false)),
                                XeSwizzled(swz3, 0u)));
    if (neg3) {
      s0 = -s0;
      s1 = -s1;
    }
  } else {
    float4 ss;
    bool absolute = false;
    if (sel3) {
      ss = XeTempGet(XeTempIndex(reg3 & 0x3Fu, (reg3 & 0x40u) != 0u));
      absolute = (reg3 & 0x80u) != 0u;
    } else {
      ss = XeConst(reg3, addr3, rel_is_a0);
    }
    s0 = XeFlushDenormal(XeComp(ss, XeSwizzled(swz3, 3u)));
    s1 = XeFlushDenormal(
        XeComp(ss, XeSwizzled(swz3, vector_3_operands ? 2u : 0u)));
    if (absolute) {
      s0 = abs(s0);
      s1 = abs(s1);
    }
    if (neg3) {
      s0 = -s0;
      s1 = -s1;
    }
  }
  float ps = xe_ps;
  bool skill = false;
  switch (scalar_opc) {
    case 0u: case 44u: case 45u: ps = XeAdd(s0, s1); break;
    case 1u: ps = XeAdd(s0, ps); break;
    case 2u: case 42u: case 43u: ps = XeMul(s0, s1); break;
    case 3u: ps = XeMul(s0, ps); break;
    case 4u:
      if (ps == -XE_FLT_MAX || !XeIsFinite(ps) || !XeIsFinite(s1) ||
          s1 <= 0.0) {
        ps = -XE_FLT_MAX;
      } else {
        ps = XeMul(s0, ps);
      }
      break;
    case 5u: ps = XeMax(s0, s1); break;
    case 6u: ps = XeMin(s0, s1); break;
    case 7u: ps = s0 == 0.0 ? 1.0 : 0.0; break;
    case 8u: ps = s0 > 0.0 ? 1.0 : 0.0; break;
    case 9u: ps = s0 >= 0.0 ? 1.0 : 0.0; break;
    case 10u: ps = s0 != 0.0 ? 1.0 : 0.0; break;
    case 11u: ps = XeSub(s0, floor(s0)); break;
    case 12u: ps = trunc(s0); break;
    case 13u: ps = floor(s0); break;
    case 14u: ps = XeExp(s0); break;
    case 15u: ps = XeLog(s0); if (XeIsInf(ps) && ps < 0.0) ps = -XE_FLT_MAX; break;
    case 16u: ps = XeLog(s0); break;
    case 17u: ps = XeRcp(s0);
      if (XeIsInf(ps)) ps = ps < 0.0 ? -XE_FLT_MAX : XE_FLT_MAX; break;
    case 18u: ps = XeRcp(s0);
      if (XeIsInf(ps)) ps = ps < 0.0 ? -0.0 : 0.0; break;
    case 19u: ps = XeRcp(s0); break;
    case 20u: ps = XeRsq(s0);
      if (XeIsInf(ps)) ps = ps < 0.0 ? -XE_FLT_MAX : XE_FLT_MAX; break;
    case 21u: ps = XeRsq(s0);
      if (XeIsInf(ps)) ps = ps < 0.0 ? -0.0 : 0.0; break;
    case 22u: ps = XeRsq(s0); break;
    case 23u:
      xe_a0 = int(floor(clamp(s0, -256.0, 255.0) + 0.5));
      ps = XeMax(s0, s1);
      break;
    case 24u:
      xe_a0 = int(floor(clamp(s0, -256.0, 255.0)));
      ps = XeMax(s0, s1);
      break;
    case 25u: case 46u: case 47u: ps = XeSub(s0, s1); break;
    case 26u: ps = XeSub(s0, ps); break;
    case 27u: xe_p0 = s0 == 0.0; ps = xe_p0 ? 0.0 : 1.0; break;
    case 28u: xe_p0 = s0 != 0.0; ps = xe_p0 ? 0.0 : 1.0; break;
    case 29u: xe_p0 = s0 > 0.0; ps = xe_p0 ? 0.0 : 1.0; break;
    case 30u: xe_p0 = s0 >= 0.0; ps = xe_p0 ? 0.0 : 1.0; break;
    case 31u:
      xe_p0 = s0 == 1.0;
      ps = xe_p0 ? 0.0 : (s0 == 0.0 ? 1.0 : s0);
      break;
    case 32u: {
      float n = XeSub(s0, 1.0);
      xe_p0 = n <= 0.0;
      ps = xe_p0 ? 0.0 : n;
    } break;
    case 33u: xe_p0 = false; ps = XE_FLT_MAX; break;
    case 34u: xe_p0 = s0 == 0.0; ps = xe_p0 ? 0.0 : s0; break;
    case 35u: skill = s0 == 0.0; ps = skill ? 1.0 : 0.0; break;
    case 36u: skill = s0 > 0.0; ps = skill ? 1.0 : 0.0; break;
    case 37u: skill = s0 >= 0.0; ps = skill ? 1.0 : 0.0; break;
    case 38u: skill = s0 != 0.0; ps = skill ? 1.0 : 0.0; break;
    case 39u: skill = s0 == 1.0; ps = skill ? 1.0 : 0.0; break;
    case 40u: ps = XeSqrt(s0); break;
    case 48u: ps = sin(s0); break;
    case 49u: ps = cos(s0); break;
    default: break;  // retain_prev and unused opcodes
  }
  xe_ps = ps;
  if ((kill || skill) && xe_stage == XE_UBER_STAGE_PIXEL) {
    xe_killed = true;
    XeUberKill();
  }

  if (vector_clamp) {
    v = saturate(v);
  }
  float sr = scalar_clamp ? saturate(ps) : ps;
  if (is_export) {
    uint c0mask = scalar_dest_rel ? (0xFu & ~(vector_mask | scalar_mask)) : 0u;
    uint c1mask = vector_mask & scalar_mask;
    float4 e;
    e.x = (vmask & 1u) != 0u ? v.x : ((smask & 1u) != 0u ? sr : ((c1mask & 1u) != 0u ? 1.0 : 0.0));
    e.y = (vmask & 2u) != 0u ? v.y : ((smask & 2u) != 0u ? sr : ((c1mask & 2u) != 0u ? 1.0 : 0.0));
    e.z = (vmask & 4u) != 0u ? v.z : ((smask & 4u) != 0u ? sr : ((c1mask & 4u) != 0u ? 1.0 : 0.0));
    e.w = (vmask & 8u) != 0u ? v.w : ((smask & 8u) != 0u ? sr : ((c1mask & 8u) != 0u ? 1.0 : 0.0));
    XeUberExport(vector_dest, e, vmask | smask | c0mask | c1mask);
  } else {
    if (vmask != 0u) {
      XeTempSet(XeTempIndex(vector_dest, vector_dest_rel), v, vmask);
    }
    if (smask != 0u) {
      XeTempSet(XeTempIndex(scalar_dest, scalar_dest_rel),
                float4(sr, sr, sr, sr), smask);
    }
  }
}

//-----------------------------------------------------------------------------
// Control flow.
//-----------------------------------------------------------------------------
bool XeBoolConstSet(uint address) { return XeUberBoolConst(address); }

// Before calling: xe_r[] holds the stage's inputs (VS: r0.x = vertex index;
// PS: interpolators / param gen). Exports go through XeUberExport.
void XeUberRun(uint stage) {
  xe_stage = stage;
  xe_a0 = 0;
  xe_ps = 0.0;
  xe_p0 = false;
  xe_loop_depth = 0u;
  xe_call_depth = 0u;
  xe_vf_fc = 0u;
  xe_vf_index = 0u;
  xe_vf_stride = 0u;
  xe_tex.lod = 0.0;
  xe_tex.gradient_h = float4(0.0, 0.0, 0.0, 0.0);
  xe_tex.gradient_v = float4(0.0, 0.0, 0.0, 0.0);
  xe_killed = false;
  xe_lane_active = true;
  xe_lane_live = true;
  xe_lane_resume = XE_UBER_NO_RESUME;
#if XE_UBER_MEMEXPORT
  XeUberMemExportReset();
#endif
  uint cf_index = 0u;
  for (uint step = 0u; step < XE_UBER_MAX_CF_STEPS; ++step) {
    if (xe_lane_resume == cf_index) {
      xe_lane_resume = XE_UBER_NO_RESUME;  // the jump target is reached
    }
    uint pair = cf_index >> 1u;
    uint d0, d1;
    if ((cf_index & 1u) != 0u) {
      uint p1 = XeUberUcodeLoad(pair * 3u + 1u);
      uint p2 = XeUberUcodeLoad(pair * 3u + 2u);
      d0 = (p1 >> 16u) | (p2 << 16u);
      d1 = p2 >> 16u;
    } else {
      d0 = XeUberUcodeLoad(pair * 3u);
      d1 = XeUberUcodeLoad(pair * 3u + 1u) & 0xFFFFu;
    }
    uint opcode = (d1 >> 12u) & 0xFu;
    uint next = cf_index + 1u;
    bool ended = false;
    if (opcode >= 1u && opcode <= 6u || opcode == 13u || opcode == 14u) {
      bool run = true;
      bool lane_pass = true;
      if (opcode == 3u || opcode == 4u || opcode == 13u || opcode == 14u) {
        run = ((d1 >> 10u) & 1u) == (XeBoolConstSet(XeBits(d1, 2u, 8u)) ? 1u : 0u);
      } else if (opcode == 5u || opcode == 6u) {
        // The block runs when any live lane passes; the lanes that don't are
        // masked off inside it (the translator branches per invocation - the
        // instructions inside are NOT predicated themselves).
        lane_pass = (((d1 >> 10u) & 1u) != 0u) == xe_p0;
        run = XeUberAnyLane(lane_pass && XeLaneRunning());
      } else {
        run = run && XeUberAnyLane(XeLaneRunning());
      }
      if (run) {
        xe_lane_active = XeLaneRunning() && lane_pass;
        uint address = XeBits(d0, 0u, 12u);
        uint count = XeBits(d0, 12u, 3u);
        uint sequence = XeBits(d0, 16u, 12u);
        for (uint i = 0u; i < count; ++i) {
          if (((sequence >> (2u * i)) & 1u) != 0u) {
            XeFetch(address + i);
          } else {
            XeAlu(address + i);
          }
        }
        if (opcode == 2u || opcode == 4u || opcode == 6u || opcode == 14u) {
          // exece: the lanes that ran it are done; the program ends when no
          // live lane is left.
          if (xe_lane_active) {
            xe_lane_live = false;
            xe_lane_active = false;
          }
          ended = !XeUberAnyLane(xe_lane_live);
        }
        xe_lane_active = XeLaneRunning();
      }
    } else if (opcode == 7u) {  // loop_start
      uint target = XeBits(d0, 0u, 13u);
      bool repeat = XeBits(d0, 13u, 1u) != 0u;
      uint loop_id = XeBits(d0, 16u, 5u);
      if (xe_loop_depth >= 4u) {
        next = target;
      } else {
        uint lc = XeUberLoopConst(loop_id);
        uint d = xe_loop_depth;
        xe_loop_const[d] = lc;
        if (!repeat) {
          xe_loop_iter[d] = 0u;
        }
        if (xe_loop_iter[d] >= (lc & 0xFFu)) {
          next = target;
        } else {
          ++xe_loop_depth;
        }
      }
    } else if (opcode == 8u) {  // loop_end
      if (xe_loop_depth != 0u) {
        uint d = xe_loop_depth - 1u;
        uint it = ++xe_loop_iter[d];
        bool pred_break = XeBits(d0, 21u, 1u) != 0u;
        bool cond = ((d1 >> 10u) & 1u) != 0u;
        if (it < (xe_loop_const[d] & 0xFFu) &&
            (!pred_break || XeUberAnyLane(cond != xe_p0))) {
          next = XeBits(d0, 0u, 13u);
        } else {
          --xe_loop_depth;
        }
      }
    } else if (opcode == 11u) {  // cond_jmp
      uint target = XeBits(d0, 0u, 13u);
      bool lane_take = true;
      if (XeBits(d0, 13u, 1u) == 0u) {
        bool cond = ((d1 >> 10u) & 1u) != 0u;
        lane_take = XeBits(d0, 14u, 1u) != 0u
                        ? cond == xe_p0
                        : cond == XeBoolConstSet(XeBits(d1, 2u, 8u));
      }
      bool running = XeLaneRunning();
      if (target > cf_index) {
        // Forward: the shared flow goes to the earliest point a live lane
        // needs - the next instruction while any running lane doesn't jump,
        // a waiting lane's target, or this target. Running lanes that jump
        // further wait for their target (the translator branches per
        // invocation).
        uint n = XeUberAnyLane(running && !lane_take) ? cf_index + 1u : target;
        uint waiting = XeUberLaneMin(xe_lane_live ? xe_lane_resume
                                                  : XE_UBER_NO_RESUME);
        n = waiting < n ? waiting : n;
        if (running && lane_take && n != target) {
          xe_lane_resume = target;
        }
        next = n;
      } else if (XeUberAnyLane(running && lane_take)) {
        next = target;  // backward (rare): any running lane takes it
      }
    } else if (opcode == 9u) {  // cond_call
      bool take = true;
      if (XeBits(d0, 13u, 1u) == 0u) {
        bool cond = ((d1 >> 10u) & 1u) != 0u;
        if (XeBits(d0, 14u, 1u) != 0u) {
          take = XeUberAnyLane(cond == xe_p0);
        } else {
          take = cond == XeBoolConstSet(XeBits(d1, 2u, 8u));
        }
      }
      if (take) {
        if (opcode == 9u) {
          if (xe_call_depth < 4u) {
            xe_call_ret[xe_call_depth++] = cf_index + 1u;
            next = XeBits(d0, 0u, 13u);
          }
        } else {
          next = XeBits(d0, 0u, 13u);
        }
      }
    } else if (opcode == 10u) {  // return
      if (xe_call_depth != 0u) {
        next = xe_call_ret[--xe_call_depth];
      }
    }
#if XE_UBER_MEMEXPORT
    // alloc (12): the eM# written since the previous one are exported
    // (SpirvShaderTranslator::ProcessAllocInstruction).
    if (opcode == 12u) {
      XeUberMemExportFlush();
    }
#endif
    // nop (0), alloc (12), mark_vs_fetch_done (15): nothing else.
    if (ended) {
      break;
    }
    cf_index = next;
  }
#if XE_UBER_MEMEXPORT
  XeUberMemExportFlush();  // the last memexport
#endif
}

#endif  // XPS360_UBER_CORE_HLSLI_
