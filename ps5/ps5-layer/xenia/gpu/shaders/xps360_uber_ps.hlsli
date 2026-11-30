// XPS360 uber pixel shader (ubershader plan P3a, 5u): runs ANY guest pixel
// shader by interpreting its ucode (xps360_uber_core.hlsli), for draws whose
// pipeline is not compiled yet. A shader object compiled once at boot, no
// pipeline per state. Variants (the few things SPIR-V can't make dynamic):
//   XE_UBER_PS_DEPTH   1 = writes gl_FragDepth (oDepth, float24 conversion,
//                          shader polygon offset), 0 = no depth output.
//   XE_UBER_PS_SAMPLE  1 = runs per sample (float24 from the raster depth
//                          with MSAA, SpirvShaderTranslator::IsSampleRate).
//
// Structure (an FSI EDRAM back-end, plan P3c, adds a third "Complete" step):
//   1. XeUberPsStart     - SpirvShaderTranslator::StartFragmentShaderInMain:
//                          interpolators by mask (+ centroid per mask bit),
//                          PsParamGen.
//   2. XeUberRun         - the shared ucode core; exports to xe_ps_color[] /
//                          xe_ps_depth, kill = demote to helper.
//   3. XeUberPsCompleteHostRt - CompleteFragmentShaderInMain's host render
//                          target path: alpha test, alpha to coverage, exp
//                          bias, PWL gamma, 7e3 clamp, MIN/MAX premultiply,
//                          CompleteFragmentShader_DSV_DepthTo24Bit.
// Not covered (not eligible, P4 checks): FSI, ZPD Total counting, point
// sprites (param_gen_point), barycentric interpolation (the PS5 has none).

#ifndef XE_UBER_PS_DEPTH
#define XE_UBER_PS_DEPTH 0
#endif
#ifndef XE_UBER_PS_SAMPLE
#define XE_UBER_PS_SAMPLE 0
#endif

#include "xps360_uber_interface.hlsli"
#include "xps360_uber_common.hlsli"

// Core hooks.
uint XeUberUcodeLoad(uint dword_index) {
  return xe_uber_ucode.Load((xe_uber_draw.ps_ucode + dword_index) << 2u);
}
float4 XeUberFloatConst(uint index) {
  return index < 256u ? xe_float_ps[index] : float4(0.0, 0.0, 0.0, 0.0);
}
uint4 XeUberGatherVertex(uint fetch_const_index, uint index,
                         uint stride_dwords, int offset_dwords) {
  return uint4(0u, 0u, 0u, 0u);  // vfetch is vertex-only
}

static float4 xe_ps_color[4];
static uint xe_ps_color_written;
static float xe_ps_depth;
void XeUberExport(uint reg, float4 v, uint mask) {
  if (reg < 4u) {
    float4 o = xe_ps_color[reg];
    xe_ps_color[reg] = float4((mask & 1u) != 0u ? v.x : o.x,
                              (mask & 2u) != 0u ? v.y : o.y,
                              (mask & 4u) != 0u ? v.z : o.z,
                              (mask & 8u) != 0u ? v.w : o.w);
    xe_ps_color_written |= 1u << reg;
  } else if (reg == 61u && (mask & 1u) != 0u) {
    // Depth outside [0, 1] clamped, NaN -> 0 (the translator's StoreResult).
    xe_ps_depth = XeNClamp(v.x, 0.0, 1.0);
  }
}
void XeUberKill() {
  // Demote, not discard: the core keeps running and later implicit-derivative
  // fetches need the whole quad (the translator's OpDemoteToHelperInvocation).
  spirv_asm {
    OpCapability DemoteToHelperInvocation;
    OpExtension "SPV_EXT_demote_to_helper_invocation";
    OpDemoteToHelperInvocation
  };
}
bool XeUberAnyLane(bool v) { return WaveActiveAnyTrue(v); }
uint XeUberLaneMin(uint v) { return WaveActiveMin(v); }  // XPS360 5z

#define XE_UBER_TFETCH_PIXEL 1
#include "xps360_uber_tfetch_vk.hlsli"
#include "xps360_uber_tfetch.hlsli"
#include "xps360_uber_core.hlsli"

struct XeUberPsIn {
  float4 interp[16] : TEXCOORD0;
  float4 pos : SV_Position;
  bool front : SV_IsFrontFace;
#if XE_UBER_PS_SAMPLE
  uint sample_index : SV_SampleIndex;  // forces per-sample invocations
#endif
};

struct XeUberPsOut {
  float4 c0 : SV_Target0;
  float4 c1 : SV_Target1;
  float4 c2 : SV_Target2;
  float4 c3 : SV_Target3;
#if XE_UBER_PS_DEPTH
  float depth : SV_Depth;
#endif
  uint coverage : SV_Coverage;
};

//-----------------------------------------------------------------------------
// 1. Start.
//-----------------------------------------------------------------------------
float XeUberFlipSign(float v) { return asfloat(asuint(v) ^ 0x80000000u); }

// Interpolator p of the packed set, at centroid when asked (in main: the
// interpolation functions need the input variable itself).
#define XE_UBER_PS_INTERP(p)                                \
  if (remaining != 0u) {                                    \
    uint g = firstbitlow(remaining);                        \
    remaining &= remaining - 1u;                            \
    float4 v = input.interp[p];                             \
    if (((centroid >> g) & 1u) != 0u) {                     \
      v = EvaluateAttributeAtCentroid(input.interp[p]);     \
    }                                                       \
    if (g != param_gen_reg) {                               \
      XeTempSet(g, v, 0xFu);                                \
    }                                                       \
  }

void XeUberPsStart(XeUberPsIn input) {
  uint ps_flags = xe_uber_draw.ps_flags;
  bool param_gen = (ps_flags & XE_UBER_PS_PARAM_GEN) != 0u;
  uint param_gen_reg = param_gen
      ? ((ps_flags >> XE_UBER_PS_PARAM_GEN_REG_SHIFT) & 15u) : 0xFFFFFFFFu;
  if (param_gen) {
    uint flags = XeSysDword(XE_UBER_SYS_FLAGS);
    bool point = (ps_flags & XE_UBER_PS_PARAM_GEN_POINT) != 0u;
    // XPS360 8a: draw resolution scale (slot table flags bits 8:11 / 12:15,
    // set for every uber draw): host pixel -> guest pixel after truncating,
    // as the translator does (x * (1 / scale)).
    uint res_flags = XeUberTfetchTable(XE_UBER_TFT_FLAGS);
    uint res_scale_x = (res_flags >> 8) & 15u;
    uint res_scale_y = (res_flags >> 12) & 15u;
    // X - pixel X .0 in the magnitude, back-facing in the sign bit.
    float x = abs(floor(input.pos.x));
    if (res_scale_x > 1u) {
      x *= 1.0 / float(res_scale_x);
    }
    x += XeSysFloat(XE_UBER_SYS_PARAM_GEN_WINDOW_OFFSET);
    if (!point && (flags & XE_UBER_SYSF_PRIMITIVE_POLYGONAL) != 0u &&
        !input.front) {
      x = XeUberFlipSign(x);
    }
    // Y - pixel Y .0 in the magnitude, point in the sign bit.
    float y = abs(floor(input.pos.y));
    if (res_scale_y > 1u) {
      y *= 1.0 / float(res_scale_y);
    }
    y += XeSysFloat(XE_UBER_SYS_PARAM_GEN_WINDOW_OFFSET + 1u);
    if (point) {
      y = XeUberFlipSign(y);
    }
    // Z - line in the sign bit (point S/T never reach here: points are not
    // eligible), W - 0.
    float z = asfloat((flags & XE_UBER_SYSF_PRIMITIVE_LINE) != 0u
                          ? 0x80000000u : 0u);
    XeTempSet(param_gen_reg, float4(x, y, z, 0.0), 0xFu);
  }
}

//-----------------------------------------------------------------------------
// 3. Host render target completion.
//-----------------------------------------------------------------------------
// SpirvShaderTranslator::LinearToPWLGamma (not pre-saturated).
float3 XeUberLinearToPwlGamma(float3 linear) {
  float3 l = float3(XeNClamp(linear.x, 0.0, 1.0), XeNClamp(linear.y, 0.0, 1.0),
                    XeNClamp(linear.z, 0.0, 1.0));
  float3 r;
  XE_UNROLL for (uint i = 0u; i < 3u; ++i) {
    float c = l[i];
    float scale, offset;
    if (c >= 128.0 / 1023.0) {
      bool p3 = c >= 512.0 / 1023.0;
      scale = p3 ? 1023.0 / 8.0 : 1023.0 / 4.0;
      offset = p3 ? 128.0 / 255.0 : 64.0 / 255.0;
    } else {
      bool p1 = c >= 64.0 / 1023.0;
      scale = p1 ? 1023.0 / 2.0 : 1023.0;
      offset = p1 ? 32.0 / 255.0 : 0.0;
    }
    precise float t = trunc(c * scale);
    precise float g = t * (1.0 / 255.0) + offset;
    r[i] = g;
  }
  return r;
}

// The translator's premultiply factor (get_factor_value), RGB or alpha.
float3 XeUberPremultFactorRgb(uint factor, float4 src) {
  float4 bc = float4(XeSysFloat(XE_UBER_SYS_BLEND_CONSTANT),
                     XeSysFloat(XE_UBER_SYS_BLEND_CONSTANT + 1u),
                     XeSysFloat(XE_UBER_SYS_BLEND_CONSTANT + 2u),
                     XeSysFloat(XE_UBER_SYS_BLEND_CONSTANT + 3u));
  switch (factor) {
    case 0u: return float3(0.0, 0.0, 0.0);
    case 4u: return src.rgb;
    case 5u: return float3(1.0, 1.0, 1.0) - src.rgb;
    case 6u: return src.aaa;
    case 7u: return float3(1.0, 1.0, 1.0) - src.aaa;
    case 12u: return bc.rgb;
    case 14u: return bc.aaa;
    case 13u: return float3(1.0, 1.0, 1.0) - bc.rgb;
    case 15u: return float3(1.0, 1.0, 1.0) - bc.aaa;
    default: return float3(1.0, 1.0, 1.0);
  }
}
float XeUberPremultFactorA(uint factor, float4 src) {
  float bca = XeSysFloat(XE_UBER_SYS_BLEND_CONSTANT + 3u);
  switch (factor) {
    case 0u: return 0.0;
    case 4u: return src.a;
    case 5u: return 1.0 - src.a;
    case 6u: return src.a;
    case 7u: return 1.0 - src.a;
    case 12u: return bca;
    case 14u: return bca;
    case 13u: return 1.0 - bca;
    case 15u: return 1.0 - bca;
    default: return 1.0;
  }
}

float4 XeUberColorOut(uint rt, uint flags) {
  float4 c = xe_ps_color[rt];
  // Exponent bias after the alpha tests (they need the shader's alpha).
  precise float4 biased = c * XeSysFloat(XE_UBER_SYS_COLOR_EXP_BIAS + rt);
  c = biased;
  if (((flags >> (XE_UBER_SYSF_GAMMA_SHIFT + rt)) & 1u) != 0u) {
    c.rgb = XeUberLinearToPwlGamma(c.rgb);
  }
  if (((flags >> (XE_UBER_SYSF_7E3_SHIFT + rt)) & 1u) != 0u) {
    // XPS360 3h: RGB to [0, 31.875], alpha to [0, 1], NaN -> 0.
    c = float4(XeNClamp(c.r, 0.0, 31.875), XeNClamp(c.g, 0.0, 31.875),
               XeNClamp(c.b, 0.0, 31.875), XeNClamp(c.a, 0.0, 1.0));
  }
  if (rt == 0u) {
    uint f_rgb = (xe_uber_draw.ps_flags2 >> XE_UBER_PS2_PREMULT_RGB_SHIFT) & 31u;
    uint f_a = (xe_uber_draw.ps_flags2 >> XE_UBER_PS2_PREMULT_A_SHIFT) & 31u;
    float4 src = c;
    if (f_rgb != 1u) {
      c.rgb = src.rgb * XeUberPremultFactorRgb(f_rgb, src);
    }
    if (f_a != 1u) {
      c.a = src.a * XeUberPremultFactorA(f_a, src);
    }
  }
  return c;
}

// Alpha to coverage sample test (FSI_AlphaToMaskSample, host path).
uint XeUberA2cSample(uint sample, float base, float offset, float scale,
                     float alpha) {
  precise float threshold = base + offset * -scale;
  return alpha >= threshold ? (1u << sample) : 0u;
}

#if XE_UBER_PS_DEPTH
// PreClampedDepthTo20e4 (round to nearest even, no remap).
uint XeUberDepthTo20e4(float d) {
  uint f = asuint(d);
  uint denormal = ((f & 0x7FFFFFu) | 0x800000u) >> min(113u - (f >> 23u), 24u);
  uint normal = f - (112u << 23u);
  uint biased = f < 0x38800000u ? denormal : normal;
  biased = biased + 3u + ((biased >> 3u) & 1u);
  return (biased >> 3u) & 0xFFFFFFu;
}
// Depth20e4To32 (remapped to 0...0.5).
float XeUberDepth20e4To32Half(uint f24) {
  uint e = (f24 >> 20u) & 0xFu;
  uint m = f24 & 0xFFFFFu;
  uint msb = uint(firstbithigh(m));
  uint de = msb - 19u;
  uint dm = m << ((20u - msb) & 31u);
  if (m == 0u) {
    de = uint(-111);
    dm = 0u;
  }
  uint fe = e != 0u ? e : de;
  uint fm = e != 0u ? m : dm;
  uint shifted = (fm & ~(0xFFu << 20u)) | (((fe + 111u) & 0xFFu) << 20u);
  return asfloat(shifted << 3u);
}
#endif

XeUberPsOut XeUberPsCompleteHostRt(XeUberPsIn input, float depth_slope) {
  XeUberPsOut o;
  uint ps_flags = xe_uber_draw.ps_flags;
  uint flags = XeSysDword(XE_UBER_SYS_FLAGS);
  uint writes_color = (ps_flags >> XE_UBER_PS_WRITES_COLOR_SHIFT) & 0xFu;
  o.coverage = 0xFFFFFFFFu;
  // Alpha test and alpha to coverage, only when render target 0 was written
  // on this pixel's path (the Direct3D 9 rule).
  if ((writes_color & 1u) != 0u &&
      (ps_flags & XE_UBER_PS_EARLY_TESTS) == 0u &&
      (xe_ps_color_written & 1u) != 0u) {
    float alpha = xe_ps_color[0].w;
    uint func = (flags >> XE_UBER_SYSF_ALPHA_PASS_SHIFT) & 7u;
    if (func != 7u) {  // not "always"
      float reference = XeSysFloat(XE_UBER_SYS_ALPHA_TEST_REFERENCE);
      bool pass;
      if (func == 5u) {
        pass = !(alpha == reference);  // "not equal" is true for NaN
      } else {
        pass = ((func & 1u) != 0u && alpha < reference) ||
               ((func & 2u) != 0u && alpha == reference) ||
               ((func & 4u) != 0u && alpha > reference);
      }
      if (!pass) {
        discard;
      }
    }
    uint a2m = XeSysDword(XE_UBER_SYS_ALPHA_TO_MASK);
    if (a2m != 0u) {
      uint fx = uint(input.pos.x);
      uint fy = uint(input.pos.y);
      uint index = (fy & 1u) | ((fx & 1u) << 1u);
      float offset = float((a2m >> (index * 2u)) & 3u);
      uint msaa = (flags >> XE_UBER_SYSF_MSAA_SAMPLES_SHIFT) & 3u;
      uint coverage;
      if (msaa == 2u) {
        coverage = XeUberA2cSample(0u, 0.75, offset, 1.0 / 16.0, alpha) |
                   XeUberA2cSample(1u, 0.25, offset, 1.0 / 16.0, alpha) |
                   XeUberA2cSample(2u, 0.5, offset, 1.0 / 16.0, alpha) |
                   XeUberA2cSample(3u, 1.0, offset, 1.0 / 16.0, alpha);
      } else if (msaa != 0u) {
        if ((ps_flags & XE_UBER_PS_NATIVE_2X) != 0u) {
          coverage = XeUberA2cSample(1u, 0.5, offset, 1.0 / 8.0, alpha) |
                     XeUberA2cSample(0u, 1.0, offset, 1.0 / 8.0, alpha);
        } else {
          coverage = XeUberA2cSample(0u, 0.5, offset, 1.0 / 8.0, alpha) |
                     XeUberA2cSample(3u, 1.0, offset, 1.0 / 8.0, alpha);
        }
      } else {
        coverage = XeUberA2cSample(0u, 1.0, offset, 1.0 / 4.0, alpha);
      }
      o.coverage = coverage;
      if (coverage == 0u) {
        discard;
      }
    }
  }
  // Colors (targets the shader never writes get 0; their write mask is 0).
  o.c0 = (writes_color & 1u) != 0u ? XeUberColorOut(0u, flags) : float4(0.0, 0.0, 0.0, 0.0);
  o.c1 = (writes_color & 2u) != 0u ? XeUberColorOut(1u, flags) : float4(0.0, 0.0, 0.0, 0.0);
  o.c2 = (writes_color & 4u) != 0u ? XeUberColorOut(2u, flags) : float4(0.0, 0.0, 0.0, 0.0);
  o.c3 = (writes_color & 8u) != 0u ? XeUberColorOut(3u, flags) : float4(0.0, 0.0, 0.0, 0.0);
#if XE_UBER_PS_DEPTH
  // CompleteFragmentShader_DSV_DepthTo24Bit.
  uint mode = (xe_uber_draw.ps_flags2 >> XE_UBER_PS2_DEPTH_MODE_SHIFT) & 7u;
  bool writes_depth = (ps_flags & XE_UBER_PS_WRITES_DEPTH) != 0u;
  bool float24 = mode == 2u || mode == 3u || mode == 5u || mode == 6u;
  bool poly_offset = (mode == 4u || mode == 5u || mode == 6u) && !writes_depth;
  float depth;
  if (writes_depth) {
    depth = xe_ps_depth;
  } else {
    float host_depth = input.pos.z;
    if (poly_offset) {
      bool front = input.front;
      float scale = XeSysFloat(front ? XE_UBER_SYS_POLY_OFFSET_FRONT_SCALE
                                     : XE_UBER_SYS_POLY_OFFSET_BACK_SCALE);
      float offset = XeSysFloat(front ? XE_UBER_SYS_POLY_OFFSET_FRONT_OFFSET
                                      : XE_UBER_SYS_POLY_OFFSET_BACK_OFFSET);
      precise float poly = depth_slope * scale + offset;
      precise float biased = host_depth + poly;
      host_depth = biased;
    }
    depth = float24 ? XeNClamp(host_depth * 2.0, 0.0, 1.0) : host_depth;
  }
  if (!float24) {
    if (writes_depth && (flags & XE_UBER_SYSF_DEPTH_FLOAT24) != 0u) {
      depth *= 0.5;
    }
    o.depth = depth;
  } else if (mode == 2u || mode == 5u) {
    // Truncating: drop the mantissa bits float24 lacks, 0...1 -> 0...0.5.
    uint bits = asuint(depth);
    if (bits >= 0x2E800000u) {
      int trunc_bits = max(116 - int((bits >> 23u) & 0xFFu), 3);
      bits &= ~((1u << uint(trunc_bits)) - 1u);
      o.depth = asfloat(bits) * 0.5;
    } else {
      o.depth = 0.0;
    }
  } else {
    o.depth = XeUberDepth20e4To32Half(XeUberDepthTo20e4(depth));
  }
#endif
  return o;
}

//-----------------------------------------------------------------------------
// main
//-----------------------------------------------------------------------------
XeUberPsOut main(XeUberPsIn input) {
  float depth_slope = 0.0;
#if XE_UBER_PS_DEPTH
  // The polygon offset needs the triangle's slope before any guest control
  // flow or kill (the translator's coarse derivatives at the start).
  depth_slope = max(abs(ddx_coarse(input.pos.z)), abs(ddy_coarse(input.pos.z)));
#endif
  XE_UNROLL for (uint i = 0u; i < XE_UBER_REG_COUNT; ++i) {
    xe_r[i] = float4(0.0, 0.0, 0.0, 0.0);
  }
  {
    // The vertex shader packed the interpolators in mask order (location p
    // = the p-th set bit); centroid is chosen per guest interpolator.
    uint ps_flags = xe_uber_draw.ps_flags;
    uint param_gen_reg = (ps_flags & XE_UBER_PS_PARAM_GEN) != 0u
        ? ((ps_flags >> XE_UBER_PS_PARAM_GEN_REG_SHIFT) & 15u) : 0xFFFFFFFFu;
    uint remaining = xe_uber_draw.interpolator_mask & 0xFFFFu;
    uint centroid = xe_uber_draw.ps_flags2 & 0xFFFFu;
    XE_UBER_PS_INTERP(0) XE_UBER_PS_INTERP(1) XE_UBER_PS_INTERP(2)
    XE_UBER_PS_INTERP(3) XE_UBER_PS_INTERP(4) XE_UBER_PS_INTERP(5)
    XE_UBER_PS_INTERP(6) XE_UBER_PS_INTERP(7) XE_UBER_PS_INTERP(8)
    XE_UBER_PS_INTERP(9) XE_UBER_PS_INTERP(10) XE_UBER_PS_INTERP(11)
    XE_UBER_PS_INTERP(12) XE_UBER_PS_INTERP(13) XE_UBER_PS_INTERP(14)
    XE_UBER_PS_INTERP(15)
  }
  XeUberPsStart(input);
  xe_ps_color[0] = float4(0.0, 0.0, 0.0, 0.0);
  xe_ps_color[1] = float4(0.0, 0.0, 0.0, 0.0);
  xe_ps_color[2] = float4(0.0, 0.0, 0.0, 0.0);
  xe_ps_color[3] = float4(0.0, 0.0, 0.0, 0.0);
  xe_ps_color_written = 0u;
  xe_ps_depth = 0.0;
  if ((xe_uber_draw.ps_flags & XE_UBER_PS_RUN) != 0u) {
    XeUberRun(XE_UBER_STAGE_PIXEL);
  }
  return XeUberPsCompleteHostRt(input, depth_slope);
}
