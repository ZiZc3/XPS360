// XPS360 5t (ubershader plan P3b): Xenos texture-unit instructions for the
// ubershader, decoded at runtime from the raw instruction dwords.
//
// A line-by-line port of SpirvShaderTranslator::ProcessTextureFetchInstruction,
// TextureFetchLod, SampleTexture, QueryTextureLod, TextureBorderColorFrac and
// PWLGammaToLinear (src/xenia/gpu/spirv_shader_translator_fetch.cc), so that a
// draw looks the same while it runs interpreted and after its translated
// pipeline swaps in. Everything the translator decides at translation time
// (from the instruction) is decided here from the instruction words; the rest
// reads the same fetch / system constants at runtime.
//
// Contract: xps360_uber_interface.hlsli. Include order in a front-end:
//   xps360_uber_interface.hlsli -> hooks (or xps360_uber_tfetch_vk.hlsli) ->
//   this file -> xps360_uber_core.hlsli.
//
// HOOKS this file needs (xps360_uber_tfetch_vk.hlsli implements all of them
// for Vulkan; a C++ harness can stub them):
//   uint   XeUberTfetchFetchWord(uint fetch_const, uint word);  // dword 0..5
//   uint   XeUberTfetchSysDword(uint dword_index);  // system constants, raw
//   uint   XeUberTfetchTable(uint index);           // per-draw slot table
//   float4 XeUberTexSample(uint kind, uint image_slot, uint sampler_slot,
//                          float3 coords, uint mode, float lod_or_bias,
//                          float3 grad_h, float3 grad_v);
//            kind: XE_UBER_TEX_KIND_*; coords: 2D array = xy + layer in z,
//            cube / 3D = xyz; mode: XE_UBER_TEX_MODE_*; gradients .xy for the
//            2D array kind, .xyz otherwise.
//   float  XeUberTexQueryLod(uint kind, uint image_slot, uint sampler_slot,
//                            float3 coords);  // OpImageQueryLod .y; 2D: .xy
//   float  XeUberDdx(float v);  float XeUberDdy(float v);  // 0 outside a PS
//
// Not covered (the translator's own gaps are kept, not fixed):
//   - point-snap "guest pixel center" deltas (only with draw resolution scale
//     > 1 AND texture_point_snap, which is off; XPS360 8a scales by default
//     now): the snap uses the host pixel's texel.
//   - getWeights ignores LOD/filters, as the translator does.

#ifndef XPS360_UBER_TFETCH_HLSLI_
#define XPS360_UBER_TFETCH_HLSLI_

// Per-draw slot table (uints), filled by gpu/vulkan/xps360_uber_tfetch_table.cc
// (keep in sync: Xps360UberTfetchTable).
#define XE_UBER_TFT_IMAGE_BASE 0u      // [fc * 6 + kind * 2 + signed], 192
#define XE_UBER_TFT_SAMPLER_BASE 192u  // 32 x ((key << 16) | sampler slot)
#define XE_UBER_TFT_SAMPLER_MAX 32u
#define XE_UBER_TFT_SAMPLER_COUNT 224u
#define XE_UBER_TFT_FLAGS 225u
#define XE_UBER_TFT_SIZE 256u
// Flags.
#define XE_UBER_TFT_FLAG_POINT_SNAP 1u          // cvar texture_point_snap
#define XE_UBER_TFT_FLAG_BORDER_COLOR_FRAC 2u   // cvar texture_border_color_frac
#define XE_UBER_TFT_FLAG_RES_SCALED_OFFSETS 4u  // draw_resolution_scaled_texture_offsets
#define XE_UBER_TFT_FLAG_SHADER_SWIZZLE 8u      // !imageViewFormatSwizzle
#define XE_UBER_TFT_FLAG_FINE_DERIVATIVES 16u   // cvar spirv_fine_derivatives
// Bits 8:11 draw resolution scale X, 12:15 Y.

// Image kinds = XPS360 3g bindless arrays (Xps360BindlessViewSlot).
#define XE_UBER_TEX_KIND_2D_ARRAY 0u
#define XE_UBER_TEX_KIND_CUBE 1u
#define XE_UBER_TEX_KIND_3D 2u
#define XE_UBER_TEX_MODE_LOD 0u
#define XE_UBER_TEX_MODE_BIAS 1u
#define XE_UBER_TEX_MODE_GRAD 2u

// SpirvShaderTranslator::SystemConstants dword offsets (static_assert'ed in
// xps360_uber_tfetch_table.cc).
#define XE_UBER_SYS_TEXTURE_SWIZZLED_SIGNS 20u
#define XE_UBER_SYS_TEXTURE_SWIZZLES 28u
#define XE_UBER_SYS_TEXTURES_RESOLVED 44u
#define XE_UBER_SYS_TEXTURE_INTEGER_SCALE_BITS 140u

// xenos enums.
#define XE_UBER_FILTER_POINT 0u
#define XE_UBER_FILTER_LINEAR 1u
#define XE_UBER_FILTER_BASEMAP 2u
#define XE_UBER_FILTER_FETCH_CONST 3u
#define XE_UBER_ANISO_DISABLED 0u
#define XE_UBER_ANISO_MAX_16_1 5u
#define XE_UBER_ANISO_FETCH_CONST 7u
#define XE_UBER_DIM_1D 0u
#define XE_UBER_DIM_2D 1u
#define XE_UBER_DIM_3D_OR_STACKED 2u
#define XE_UBER_DIM_CUBE 3u
#define XE_UBER_SIGN_UNSIGNED 0u
#define XE_UBER_SIGN_SIGNED 1u
#define XE_UBER_SIGN_UNSIGNED_BIASED 2u
#define XE_UBER_SIGN_GAMMA 3u
#define XE_UBER_DATA_DIM_1D 0u
#define XE_UBER_DATA_DIM_3D 2u

// Fixed point texture coordinate ULP (kTextureCoordEpsilon).
#define XE_UBER_TEXTURE_COORD_EPSILON (1.5 / 1024.0)

uint XeUberTfUBits(uint v, uint offset, uint count) {
  return (v >> offset) & ((count >= 32u) ? 0xFFFFFFFFu : ((1u << count) - 1u));
}
int XeUberTfSBits(uint v, uint offset, uint count) {
  return int(v << (32u - offset - count)) >> int(32u - count);
}
// GLSL.std.450 NMin / NMax / NClamp: a NaN operand gives the other one.
float XeUberTfNMax(float a, float b) {
  if (isnan(a)) return b;
  if (isnan(b)) return a;
  return max(a, b);
}
float XeUberTfNMin(float a, float b) {
  if (isnan(a)) return b;
  if (isnan(b)) return a;
  return min(a, b);
}
float XeUberTfNClamp(float x, float lo, float hi) {
  return XeUberTfNMin(XeUberTfNMax(x, lo), hi);
}
// ldexp(1.0, e) for the 6-bit exponent bias (exact).
float XeUberTfExp2Int(int e) { return asfloat(uint(e + 127) << 23); }

// GLSL.std.450 RoundEven (HLSL round() becomes Round, away from zero).
float XeUberTfRoundEven(float x) {
  __target_switch {
    case spirv:
      return spirv_asm { result:$$float = OpExtInst glsl450 RoundEven $x };
    default: {
      float r = floor(x + 0.5);
      if (r - x == 0.5 && frac(r * 0.5) != 0.0) r -= 1.0;
      return r;
    }
  }
}
float4 XeUberTfRoundEven4(float4 v) {
  return float4(XeUberTfRoundEven(v.x), XeUberTfRoundEven(v.y),
                XeUberTfRoundEven(v.z), XeUberTfRoundEven(v.w));
}

// Arithmetic the translator marks NoContraction (createNoContractionBinOp):
// the same decoration here, so RADV doesn't fuse it into an FMA either way.
// (Slang ignores HLSL `precise` for SPIR-V.)
float XeUberTfMul(float a, float b) {
  __target_switch {
    case spirv:
      return spirv_asm {
        %r:$$float = OpFMul $a $b;
        OpDecorate %r NoContraction;
        result:$$float = OpCopyObject %r
      };
    default:
      return a * b;
  }
}
float XeUberTfAdd(float a, float b) {
  __target_switch {
    case spirv:
      return spirv_asm {
        %r:$$float = OpFAdd $a $b;
        OpDecorate %r NoContraction;
        result:$$float = OpCopyObject %r
      };
    default:
      return a + b;
  }
}
float XeUberTfSub(float a, float b) {
  __target_switch {
    case spirv:
      return spirv_asm {
        %r:$$float = OpFSub $a $b;
        OpDecorate %r NoContraction;
        result:$$float = OpCopyObject %r
      };
    default:
      return a - b;
  }
}
float XeUberTfDiv(float a, float b) {
  __target_switch {
    case spirv:
      return spirv_asm {
        %r:$$float = OpFDiv $a $b;
        OpDecorate %r NoContraction;
        result:$$float = OpCopyObject %r
      };
    default:
      return a / b;
  }
}
float4 XeUberTfMul4(float4 a, float4 b) {
  __target_switch {
    case spirv:
      return spirv_asm {
        %r:$$float4 = OpFMul $a $b;
        OpDecorate %r NoContraction;
        result:$$float4 = OpCopyObject %r
      };
    default:
      return a * b;
  }
}
float4 XeUberTfAdd4(float4 a, float4 b) {
  __target_switch {
    case spirv:
      return spirv_asm {
        %r:$$float4 = OpFAdd $a $b;
        OpDecorate %r NoContraction;
        result:$$float4 = OpCopyObject %r
      };
    default:
      return a + b;
  }
}
float4 XeUberTfSub4(float4 a, float4 b) {
  __target_switch {
    case spirv:
      return spirv_asm {
        %r:$$float4 = OpFSub $a $b;
        OpDecorate %r NoContraction;
        result:$$float4 = OpCopyObject %r
      };
    default:
      return a - b;
  }
}
float4 XeUberTfDiv4(float4 a, float4 b) {
  __target_switch {
    case spirv:
      return spirv_asm {
        %r:$$float4 = OpFDiv $a $b;
        OpDecorate %r NoContraction;
        result:$$float4 = OpCopyObject %r
      };
    default:
      return a / b;
  }
}
float3 XeUberTfMul3s(float3 a, float b) {
  return float3(XeUberTfMul(a.x, b), XeUberTfMul(a.y, b), XeUberTfMul(a.z, b));
}

// SpirvShaderTranslator::PWLGammaToLinear (scalar, not pre-saturated).
float XeUberTfPWLGammaToLinear(float gamma_in) {
  float gamma = XeUberTfNClamp(gamma_in, 0.0, 1.0);
  bool at_least_3 = gamma >= (192.0 / 255.0);
  float scale_3_or_2 = at_least_3 ? (8.0 / 1024.0) : (4.0 / 1024.0);
  float offset_3_or_2 = at_least_3 ? -1024.0 : -256.0;
  bool at_least_1 = gamma >= (64.0 / 255.0);
  float scale_1_or_0 = at_least_1 ? (2.0 / 1024.0) : (1.0 / 1024.0);
  float offset_1_or_0 = at_least_1 ? -64.0 : 0.0;
  bool at_least_2 = gamma >= (96.0 / 255.0);
  float scale = at_least_2 ? scale_3_or_2 : scale_1_or_0;
  float offset = at_least_2 ? offset_3_or_2 : offset_1_or_0;
  float linear_value = XeUberTfMul(gamma, 255.0 * 1024.0);
  linear_value = XeUberTfMul(linear_value, scale);
  linear_value = XeUberTfAdd(linear_value, offset);
  float linear_step = XeUberTfMul(linear_value, scale);
  linear_value = XeUberTfAdd(linear_value, trunc(linear_step));
  linear_value = XeUberTfMul(linear_value, 1.0 / 1023.0);
  return linear_value;
}

// Sampler key: fetch constant 0:4, mag 5:6, min 7:8, mip 9:10, aniso 11:13
// (the translator's SamplerBinding after its aniso clamp).
uint XeUberTfSamplerKey(uint fetch_const, uint mag, uint min_filter, uint mip,
                        uint aniso) {
  return fetch_const | (mag << 5u) | (min_filter << 7u) | (mip << 9u) |
         (aniso << 11u);
}
// The bindless sampler slot, or 0xFFFFFFFF if the table lacks the key (the
// translator's "too many bindings" case: the fetch returns 0).
uint XeUberTfFindSampler(uint key) {
  uint count = min(XeUberTfetchTable(XE_UBER_TFT_SAMPLER_COUNT),
                   XE_UBER_TFT_SAMPLER_MAX);
  [loop] for (uint i = 0u; i < count; ++i) {
    uint entry = XeUberTfetchTable(XE_UBER_TFT_SAMPLER_BASE + i);
    if ((entry >> 16u) == key) {
      return entry & 0xFFFFu;
    }
  }
  return 0xFFFFFFFFu;
}
uint XeUberTfImageSlot(uint fetch_const, uint kind, bool is_signed) {
  return XeUberTfetchTable(XE_UBER_TFT_IMAGE_BASE + fetch_const * 6u +
                           kind * 2u + (is_signed ? 1u : 0u));
}

// SampleTexture: unsigned and signed results, each only if needed (else 0).
void XeUberTfSamplePair(uint kind, uint image_unsigned, uint image_signed,
                        uint sampler_slot, float3 coords, uint mode,
                        float lod_or_bias, float3 grad_h, float3 grad_v,
                        bool is_any_unsigned, bool is_any_signed,
                        out float4 result_unsigned, out float4 result_signed) {
  result_unsigned = float4(0.0, 0.0, 0.0, 0.0);
  result_signed = float4(0.0, 0.0, 0.0, 0.0);
  if (is_any_unsigned) {
    result_unsigned = XeUberTexSample(kind, image_unsigned, sampler_slot,
                                      coords, mode, lod_or_bias, grad_h, grad_v);
  }
  if (is_any_signed) {
    result_signed = XeUberTexSample(kind, image_signed, sampler_slot, coords,
                                    mode, lod_or_bias, grad_h, grad_v);
  }
}

float XeUberTfDdx(float v) { return XeUberDdx(v); }
float XeUberTfDdy(float v) { return XeUberDdy(v); }

// TextureFetchLod: fetch constant LOD + register LOD + instruction LOD bias.
float XeUberTfFetchLod(uint word_4, bool use_register_lod, float register_lod,
                       float lod_bias) {
  float lod = XeUberTfMul(float(XeUberTfSBits(word_4, 12u, 10u)), 1.0 / 32.0);
  if (use_register_lod) {
    lod = XeUberTfAdd(register_lod, lod);
  }
  if (lod_bias != 0.0) {
    lod = XeUberTfAdd(lod, lod_bias);
  }
  return lod;
}

// ---------------------------------------------------------------------------
// getBCF (TextureBorderColorFrac).
// ---------------------------------------------------------------------------
void XeUberTfBorderLevel(uint level, uint axis_count, uint size[3],
                         bool data_is_3d, uint word_0, bool xy_linear,
                         bool z_linear, float coordinates[3],
                         bool unnormalized, float offsets[3],
                         out uint lane_0, out uint lanes_1_3) {
  bool taps_inside[3][2];
  uint tap_1_weights[3];
  uint axis_inside[3];
  [unroll] for (uint i = 0u; i < 3u; ++i) {
    taps_inside[i][0] = true;
    taps_inside[i][1] = true;
    tap_1_weights[i] = 0u;
    axis_inside[i] = 0u;
    if (i >= axis_count) {
      continue;
    }
    uint axis_size = max(size[i] >> level, 1u);
    if (i == 2u) {
      axis_size = data_is_3d ? axis_size : size[i];
    }
    uint clamp_mode = XeUberTfUBits(word_0, 10u + 3u * i, 3u);
    bool clamp_mirror_once = (clamp_mode & 5u) == 5u;
    bool linear = (i == 2u) ? z_linear : xy_linear;
    float coordinate_scaled =
        XeUberTfMul(XeUberTfNClamp(coordinates[i], -1.5, 1.5), float(1 << 24));
    int coordinate_24 = int(coordinate_scaled);
    uint64_t texel_product =
        uint64_t(uint(abs(coordinate_24))) * uint64_t(axis_size);
    uint product_hi = uint(texel_product >> 32u);
    uint product_lo = uint(texel_product & 0xFFFFFFFFull);
    int texel_64 = int((product_hi << 14u) | (product_lo >> 18u));
    texel_64 = (coordinate_24 < 0) ? -texel_64 : texel_64;
    if (unnormalized) {
      float texel_unnormalized = XeUberTfMul(
          XeUberTfNClamp(coordinates[i], -1.5 * float(1 << 24),
                         1.5 * float(1 << 24)),
          64.0);
      texel_64 = clamp_mirror_once ? texel_64 : int(texel_unnormalized);
    }
    if (offsets[i] != 0.0) {
      texel_64 += int(offsets[i] * 64.0);
    }
    int size_64 = int(axis_size << 6u);
    texel_64 = (clamp_mode == 4u) ? clamp(texel_64, 0, size_64) : texel_64;
    texel_64 = (clamp_mode == 5u) ? min(abs(texel_64), size_64) : texel_64;
    int tap_0_64 = linear ? (texel_64 - 32) : texel_64;
    tap_1_weights[i] = linear ? (uint(tap_0_64) & 63u) : 0u;
    int tap_0 = tap_0_64 >> 6;
    bool clamp_uses_border =
        clamp_mode >= 6u || (linear && clamp_mode >= 4u);
    [unroll] for (uint j = 0u; j < 2u; ++j) {
      int tap = (j != 0u) ? (tap_0 + 1) : tap_0;
      tap = clamp_mirror_once ? (tap ^ (tap >> 31)) : tap;
      taps_inside[i][j] = !(clamp_uses_border && uint(tap) >= axis_size);
    }
    axis_inside[i] = (taps_inside[i][0] ? (64u - tap_1_weights[i]) : 0u) +
                     (taps_inside[i][1] ? tap_1_weights[i] : 0u);
  }
  uint inside_xy = (axis_count > 1u) ? (axis_inside[0] * axis_inside[1])
                                     : (axis_inside[0] * 64u);
  uint border_xy_255 = (4096u - inside_xy) * 255u;
  lane_0 = (border_xy_255 >> 8u) << 4u;
  lanes_1_3 = border_xy_255 >> 4u;
  if (axis_count > 2u) {
    uint tv0 = taps_inside[2][0] ? lane_0 : (255u << 8u);
    uint tv1 = taps_inside[2][1] ? lane_0 : (255u << 8u);
    lane_0 = (tv0 * (64u - tap_1_weights[2]) + tv1 * tap_1_weights[2]) >> 6u;
    tv0 = taps_inside[2][0] ? lanes_1_3 : (255u << 8u);
    tv1 = taps_inside[2][1] ? lanes_1_3 : (255u << 8u);
    lanes_1_3 =
        (tv0 * (64u - tap_1_weights[2]) + tv1 * tap_1_weights[2]) >> 6u;
  }
}

float XeUberTfLaneToFloat(uint lane) {
  uint rounding = 128u + ((lane >> 15u) << 7u);
  return XeUberTfMul(float((lane * 257u + rounding) >> 8u), 1.0 / 65536.0);
}

float4 XeUberTfBorderColorFrac(XeUberTextureInstruction instr,
                               uint axis_count, bool unnormalized,
                               bool computed_lod) {
  uint w1 = instr.words.y;
  uint w2 = instr.words.z;
  uint fc = instr.fetch_const;
  uint word_0 = XeUberTfetchFetchWord(fc, 0u);
  uint word_2 = XeUberTfetchFetchWord(fc, 2u);
  uint word_3 = XeUberTfetchFetchWord(fc, 3u);
  uint word_4 = XeUberTfetchFetchWord(fc, 4u);
  uint word_5 = XeUberTfetchFetchWord(fc, 5u);
  float coordinates[3] = {instr.coords.x, instr.coords.y, instr.coords.z};

  uint data_dimension = XeUberTfUBits(word_5, 9u, 2u);
  bool data_is_1d = data_dimension == XE_UBER_DATA_DIM_1D;
  bool data_is_3d = data_dimension == XE_UBER_DATA_DIM_3D;
  uint size[3];
  size[0] = data_is_3d ? XeUberTfUBits(word_2, 0u, 11u)
                       : (data_is_1d ? XeUberTfUBits(word_2, 0u, 24u)
                                     : XeUberTfUBits(word_2, 0u, 13u));
  size[1] = data_is_3d ? XeUberTfUBits(word_2, 11u, 11u)
                       : (data_is_1d ? 0u : XeUberTfUBits(word_2, 13u, 13u));
  size[2] = data_is_3d ? XeUberTfUBits(word_2, 22u, 10u)
                       : XeUberTfUBits(word_2, 26u, 6u);
  [unroll] for (uint s = 0u; s < 3u; ++s) {
    size[s] += 1u;
  }

  uint mag_filter = XeUberTfUBits(w1, 12u, 2u);
  uint min_filter = XeUberTfUBits(w1, 14u, 2u);
  uint mip_filter = XeUberTfUBits(w1, 16u, 2u);
  uint vol_mag_filter = XeUberTfUBits(w1, 24u, 2u);
  uint vol_min_filter = XeUberTfUBits(w1, 26u, 2u);
  bool mag_linear = (mag_filter != XE_UBER_FILTER_FETCH_CONST)
                        ? (mag_filter == XE_UBER_FILTER_LINEAR)
                        : (XeUberTfUBits(word_3, 19u, 2u) == XE_UBER_FILTER_LINEAR);
  bool min_linear = (min_filter != XE_UBER_FILTER_FETCH_CONST)
                        ? (min_filter == XE_UBER_FILTER_LINEAR)
                        : (XeUberTfUBits(word_3, 21u, 2u) == XE_UBER_FILTER_LINEAR);
  bool filter_lod_dependent = mag_filter != min_filter ||
                              mag_filter == XE_UBER_FILTER_FETCH_CONST;
  bool vol_mag_linear = false, vol_min_linear = false;
  if (axis_count > 2u) {
    vol_mag_linear = (vol_mag_filter != XE_UBER_FILTER_FETCH_CONST)
                         ? (vol_mag_filter == XE_UBER_FILTER_LINEAR)
                         : (XeUberTfUBits(word_4, 0u, 1u) == XE_UBER_FILTER_LINEAR);
    vol_min_linear = (vol_min_filter != XE_UBER_FILTER_FETCH_CONST)
                         ? (vol_min_filter == XE_UBER_FILTER_LINEAR)
                         : (XeUberTfUBits(word_4, 1u, 1u) == XE_UBER_FILTER_LINEAR);
    filter_lod_dependent = filter_lod_dependent ||
                           vol_mag_filter != vol_min_filter ||
                           vol_mag_filter == XE_UBER_FILTER_FETCH_CONST;
  }

  // The derivatives are taken unconditionally (all lanes, uniform flow).
  float derivatives[2][3];
  [unroll] for (uint dj = 0u; dj < 3u; ++dj) {
    derivatives[0][dj] = XeUberTfDdx(coordinates[dj]);
    derivatives[1][dj] = XeUberTfDdy(coordinates[dj]);
  }

  float lod = 0.0;
  if (filter_lod_dependent || mip_filter != XE_UBER_FILTER_BASEMAP) {
    lod = XeUberTfFetchLod(word_4, ((w1 >> 29u) & 1u) != 0u, instr.state.lod,
                           float(XeUberTfSBits(w2, 2u, 7u)) * (1.0 / 16.0));
    if (computed_lod) {
      bool use_register_gradients = (w2 & 1u) != 0u;
      float direction_lods[2];
      [unroll] for (uint i = 0u; i < 2u; ++i) {
        float4 register_gradient =
            (i != 0u) ? instr.state.gradient_v : instr.state.gradient_h;
        float length_squared = 0.0;
        [unroll] for (uint j = 0u; j < 3u; ++j) {
          if (j >= axis_count) {
            continue;
          }
          float gradient = use_register_gradients ? register_gradient[j]
                                                  : derivatives[i][j];
          if (!unnormalized) {
            gradient = XeUberTfMul(gradient, float(size[j]));
          }
          gradient = XeUberTfMul(gradient, gradient);
          if (j == 2u) {
            gradient = data_is_3d ? gradient : 0.0;
          }
          length_squared = (j != 0u) ? XeUberTfAdd(length_squared, gradient)
                                     : gradient;
        }
        float direction_lod = XeUberTfMul(log2(length_squared), 0.5);
        direction_lods[i] = XeUberTfAdd(
            direction_lod, float(XeUberTfSBits(word_4, 22u + 5u * i, 5u)));
      }
      lod = XeUberTfAdd(XeUberTfNMax(direction_lods[0], direction_lods[1]), lod);
    }
  }
  bool xy_linear = mag_linear;
  bool z_linear = vol_mag_linear;
  if (filter_lod_dependent) {
    bool is_minifying = lod > 0.0;
    xy_linear = is_minifying ? min_linear : mag_linear;
    if (axis_count > 2u) {
      z_linear = is_minifying ? vol_min_linear : vol_mag_linear;
    }
  }

  uint mip_min_level = XeUberTfUBits(word_4, 2u, 4u);
  uint mip_max_level = max(XeUberTfUBits(word_4, 6u, 4u), mip_min_level);
  uint level_0 = mip_min_level;
  bool has_level_1 = false;
  uint level_1 = 0u;
  float level_1_weight = 0.0;
  if (mip_filter != XE_UBER_FILTER_BASEMAP) {
    float lod_clamped =
        XeUberTfNClamp(lod, float(mip_min_level), float(mip_max_level));
    float lod_rounded = lod_clamped + 0.5;
    uint level_nearest = uint(floor(lod_rounded));
    if (mip_filter == XE_UBER_FILTER_POINT) {
      level_0 = level_nearest;
    } else {
      float lod_floor = floor(lod_clamped);
      uint level_floor = uint(lod_floor);
      level_1_weight = XeUberTfSub(lod_clamped, lod_floor);
      if (mip_filter == XE_UBER_FILTER_LINEAR) {
        level_0 = level_floor;
      } else {
        uint fetch_mip_filter = XeUberTfUBits(word_3, 23u, 2u);
        bool fetch_mip_linear = fetch_mip_filter == XE_UBER_FILTER_LINEAR;
        level_0 = (fetch_mip_filter == XE_UBER_FILTER_BASEMAP)
                      ? mip_min_level
                      : (fetch_mip_linear ? level_floor : level_nearest);
        level_1_weight = fetch_mip_linear ? level_1_weight : 0.0;
      }
      level_1 = min(level_0 + 1u, mip_max_level);
      has_level_1 = true;
    }
  }

  float offsets[3] = {float(XeUberTfSBits(w2, 16u, 5u)) * 0.5,
                      float(XeUberTfSBits(w2, 21u, 5u)) * 0.5,
                      float(XeUberTfSBits(w2, 26u, 5u)) * 0.5};
  uint lane_0, lanes_1_3;
  XeUberTfBorderLevel(level_0, axis_count, size, data_is_3d, word_0, xy_linear,
                      z_linear, coordinates, unnormalized, offsets, lane_0,
                      lanes_1_3);
  if (has_level_1) {
    uint lane_0_l1, lanes_1_3_l1;
    XeUberTfBorderLevel(level_1, axis_count, size, data_is_3d, word_0,
                        xy_linear, z_linear, coordinates, unnormalized,
                        offsets, lane_0_l1, lanes_1_3_l1);
    lane_0 = uint(lerp(float(lane_0), float(lane_0_l1), level_1_weight));
    lanes_1_3 =
        uint(lerp(float(lanes_1_3), float(lanes_1_3_l1), level_1_weight));
  }
  float lane_0_float = XeUberTfLaneToFloat(lane_0);
  float lanes_1_3_float = XeUberTfLaneToFloat(lanes_1_3);
  return float4(lane_0_float, lanes_1_3_float, lanes_1_3_float,
                lanes_1_3_float);
}

// ---------------------------------------------------------------------------
// The texture-unit instruction (tfetch, getCompTexLOD, getGradients,
// getWeights, getBCF). Returns the fetch result before dst_swiz; components
// the instruction never writes non-zero (and unused ones) are 0.
// ---------------------------------------------------------------------------
float4 XeUberTextureFetch(XeUberTextureInstruction instr) {
  uint w0 = instr.words.x;
  uint w1 = instr.words.y;
  uint w2 = instr.words.z;
  uint opcode = instr.opcode;
  uint fc = instr.fetch_const;
  uint table_flags = XeUberTfetchTable(XE_UBER_TFT_FLAGS);
  bool is_pixel = instr.stage == XE_UBER_STAGE_PIXEL;

  // Decoded attributes (ParseTextureFetchInstruction).
  uint dimension = XeUberTfUBits(w2, 14u, 2u);
  bool unnormalized = ((w0 >> 25u) & 1u) != 0u;
  uint mag_filter = XeUberTfUBits(w1, 12u, 2u);
  uint min_filter = XeUberTfUBits(w1, 14u, 2u);
  uint mip_filter = XeUberTfUBits(w1, 16u, 2u);
  uint aniso_filter = XeUberTfUBits(w1, 18u, 3u);
  uint vol_mag_filter = XeUberTfUBits(w1, 24u, 2u);
  uint vol_min_filter = XeUberTfUBits(w1, 26u, 2u);
  bool attr_use_computed_lod = ((w1 >> 28u) & 1u) != 0u;
  bool use_register_lod = ((w1 >> 29u) & 1u) != 0u;
  bool use_register_gradients = (w2 & 1u) != 0u;
  float lod_bias = float(XeUberTfSBits(w2, 2u, 7u)) * (1.0 / 16.0);
  float attr_offsets[3] = {float(XeUberTfSBits(w2, 16u, 5u)) * 0.5,
                           float(XeUberTfSBits(w2, 21u, 5u)) * 0.5,
                           float(XeUberTfSBits(w2, 26u, 5u)) * 0.5};
  // tfetch1D / getBCF1D with a 2-component source swizzle reads 2D.
  uint src_swizzle = w0 >> 26u;
  bool promoted_1d =
      (opcode == XE_UBER_FETCH_TEXTURE ||
       opcode == XE_UBER_FETCH_GET_BORDER_COLOR_FRAC) &&
      dimension == XE_UBER_DIM_1D &&
      (((src_swizzle >> 2u) & 3u) != (src_swizzle & 3u) ||
       ((src_swizzle >> 4u) & 3u) != (src_swizzle & 3u));

  // Used result components (the dst_swiz selects) and those not always zero
  // (GetNonZeroResultComponents).
  uint used_components = 0u;
  [unroll] for (uint uc = 0u; uc < 4u; ++uc) {
    uint select = (w1 >> (3u * uc)) & 7u;
    if (select < 4u) {
      used_components |= 1u << select;
    }
  }
  uint nonzero_components = 0u;
  if (opcode == XE_UBER_FETCH_TEXTURE ||
      opcode == XE_UBER_FETCH_GET_GRADIENTS ||
      opcode == XE_UBER_FETCH_GET_BORDER_COLOR_FRAC) {
    nonzero_components = 0xFu;
  } else if (opcode == XE_UBER_FETCH_GET_COMP_TEX_LOD) {
    nonzero_components = 0x1u;
  } else if (opcode == XE_UBER_FETCH_GET_WEIGHTS) {
    nonzero_components = (dimension == XE_UBER_DIM_1D)
                             ? 0x9u
                             : ((dimension == XE_UBER_DIM_3D_OR_STACKED) ? 0xFu
                                                                         : 0xBu);
    if (mip_filter == XE_UBER_FILTER_BASEMAP ||
        mip_filter == XE_UBER_FILTER_POINT) {
      nonzero_components &= ~0x8u;
    }
  }
  nonzero_components &= used_components;
  if (opcode == XE_UBER_FETCH_GET_BORDER_COLOR_FRAC &&
      ((table_flags & XE_UBER_TFT_FLAG_BORDER_COLOR_FRAC) == 0u ||
       dimension == XE_UBER_DIM_CUBE)) {
    nonzero_components = 0u;
  }
  if (opcode == XE_UBER_FETCH_GET_WEIGHTS) {
    // The mip lerp factor is not computed (translator FIXME).
    nonzero_components &= ~0x8u;
  }

  float4 zero4 = float4(0.0, 0.0, 0.0, 0.0);
  if (nonzero_components == 0u) {
    return zero4;  // only constant writes (uniform: depends on the words)
  }
  float result[4] = {0.0, 0.0, 0.0, 0.0};
  bool use_computed_lod =
      attr_use_computed_lod && (is_pixel || use_register_gradients);

  if (opcode == XE_UBER_FETCH_GET_GRADIENTS) {
    // Derivatives always computed (uniform flow), kept only where non-zero.
    float dxx = XeUberTfDdx(instr.coords.x);
    float dxy = XeUberTfDdy(instr.coords.x);
    float dyx = XeUberTfDdx(instr.coords.y);
    float dyy = XeUberTfDdy(instr.coords.y);
    result[0] = (nonzero_components & 1u) != 0u ? dxx : 0.0;
    result[1] = (nonzero_components & 2u) != 0u ? dxy : 0.0;
    result[2] = (nonzero_components & 4u) != 0u ? dyx : 0.0;
    result[3] = (nonzero_components & 8u) != 0u ? dyy : 0.0;
    return float4(result[0], result[1], result[2], result[3]);
  }
  if (opcode == XE_UBER_FETCH_GET_BORDER_COLOR_FRAC) {
    uint axis_count = (dimension == XE_UBER_DIM_1D)
                          ? (promoted_1d ? 2u : 1u)
                          : ((dimension == XE_UBER_DIM_2D) ? 2u : 3u);
    float4 bcf = XeUberTfBorderColorFrac(instr, axis_count, unnormalized,
                                         use_computed_lod);
    if (nonzero_components == 0u) {
      return zero4;
    }
    [unroll] for (uint bc = 0u; bc < 4u; ++bc) {
      result[bc] = ((nonzero_components >> bc) & 1u) != 0u ? bcf[bc] : 0.0;
    }
    return float4(result[0], result[1], result[2], result[3]);
  }
  if (opcode != XE_UBER_FETCH_TEXTURE &&
      opcode != XE_UBER_FETCH_GET_COMP_TEX_LOD &&
      opcode != XE_UBER_FETCH_GET_WEIGHTS) {
    return zero4;
  }
  if (opcode == XE_UBER_FETCH_GET_COMP_TEX_LOD &&
      (!use_computed_lod || use_register_gradients)) {
    return zero4;  // contradicts MSDN, the translator stores 0
  }

  uint coordinate_dimension = promoted_1d ? XE_UBER_DIM_2D : dimension;
  bool allows_point_sampling =
      mag_filter != XE_UBER_FILTER_LINEAR &&
      min_filter != XE_UBER_FILTER_LINEAR &&
      mip_filter != XE_UBER_FILTER_LINEAR &&
      (!use_computed_lod || aniso_filter == XE_UBER_ANISO_DISABLED ||
       aniso_filter == XE_UBER_ANISO_FETCH_CONST);
  bool point_snap = (table_flags & XE_UBER_TFT_FLAG_POINT_SNAP) != 0u &&
                    opcode == XE_UBER_FETCH_TEXTURE &&
                    dimension == XE_UBER_DIM_2D && !unnormalized &&
                    allows_point_sampling;

  // Bindings (FindOrAddSamplerBinding / FindOrAddTextureBinding).
  uint sampler_slot = 0u;
  uint image_2d_or_cube_unsigned = 0u, image_2d_or_cube_signed = 0u;
  uint image_3d_unsigned = 0u, image_3d_signed = 0u;
  uint kind_2d_or_cube = (dimension == XE_UBER_DIM_CUBE)
                             ? XE_UBER_TEX_KIND_CUBE
                             : XE_UBER_TEX_KIND_2D_ARRAY;
  if (opcode != XE_UBER_FETCH_GET_WEIGHTS) {
    uint key_aniso =
        use_computed_lod ? aniso_filter : XE_UBER_ANISO_DISABLED;
    if (key_aniso != XE_UBER_ANISO_FETCH_CONST) {
      key_aniso = min(key_aniso, XE_UBER_ANISO_MAX_16_1);
    }
    uint key_mip = (opcode == XE_UBER_FETCH_GET_COMP_TEX_LOD)
                       ? XE_UBER_FILTER_LINEAR
                       : mip_filter;
    sampler_slot = XeUberTfFindSampler(
        XeUberTfSamplerKey(fc, mag_filter, min_filter, key_mip, key_aniso));
    if (sampler_slot == 0xFFFFFFFFu) {
      return zero4;
    }
    image_2d_or_cube_unsigned = XeUberTfImageSlot(fc, kind_2d_or_cube, false);
    image_2d_or_cube_signed = XeUberTfImageSlot(fc, kind_2d_or_cube, true);
    image_3d_unsigned = XeUberTfImageSlot(fc, XE_UBER_TEX_KIND_3D, false);
    image_3d_signed = XeUberTfImageSlot(fc, XE_UBER_TEX_KIND_3D, true);
  }

  // Offsets (with the rounding epsilon).
  float offset_values[3] = {0.0, 0.0, 0.0};
  if (opcode != XE_UBER_FETCH_GET_COMP_TEX_LOD) {
    float rounding_offset = point_snap ? 0.0 : XE_UBER_TEXTURE_COORD_EPSILON;
    bool weights = opcode == XE_UBER_FETCH_GET_WEIGHTS;
    float o0 = attr_offsets[0] + rounding_offset;
    float o1 = attr_offsets[1] + rounding_offset;
    float o2 = attr_offsets[2] + rounding_offset;
    if (weights) {
      o0 = o0 - 0.5;
      o1 = o1 - 0.5;
      o2 = o2 - 0.5;
    }
    if (coordinate_dimension == XE_UBER_DIM_1D) {
      offset_values[0] = o0;
    } else if (coordinate_dimension == XE_UBER_DIM_2D) {
      offset_values[0] = o0;
      offset_values[1] = o1;
    } else if (coordinate_dimension == XE_UBER_DIM_3D_OR_STACKED) {
      offset_values[0] = o0;
      offset_values[1] = o1;
      offset_values[2] = o2;
    } else {
      offset_values[0] = o0;
      offset_values[1] = o1;
      if (!weights) {
        offset_values[2] = attr_offsets[2];
      }
    }
  }
  uint offsets_not_zero = (offset_values[0] != 0.0 ? 1u : 0u) |
                          (offset_values[1] != 0.0 ? 2u : 0u) |
                          (offset_values[2] != 0.0 ? 4u : 0u);

  // Which size components are needed (only those are scaled for resolution).
  uint size_needed_components = 0u;
  bool data_is_3d_needed = false;
  if (opcode == XE_UBER_FETCH_GET_WEIGHTS) {
    if (!unnormalized) {
      if (coordinate_dimension == XE_UBER_DIM_1D) {
        size_needed_components |= 1u;
      } else if (coordinate_dimension == XE_UBER_DIM_3D_OR_STACKED) {
        size_needed_components |= nonzero_components & 7u;
      } else {
        size_needed_components |= nonzero_components & 3u;
      }
    }
  } else {
    size_needed_components |= offsets_not_zero;
    if (coordinate_dimension == XE_UBER_DIM_1D) {
      size_needed_components |= 1u;
    } else if (coordinate_dimension == XE_UBER_DIM_2D) {
      if (dimension == XE_UBER_DIM_1D || unnormalized || point_snap) {
        size_needed_components |= 3u;
      }
    } else if (coordinate_dimension == XE_UBER_DIM_3D_OR_STACKED) {
      data_is_3d_needed = true;
      size_needed_components |= unnormalized ? 7u : 4u;
    } else {
      if (unnormalized) {
        size_needed_components |= 3u;
      }
      size_needed_components &= 3u;
    }
  }
  uint word_5 = XeUberTfetchFetchWord(fc, 5u);
  bool data_is_3d =
      XeUberTfUBits(word_5, 9u, 2u) == XE_UBER_DATA_DIM_3D;

  // Sizes (word 2, stored minus 1).
  uint word_2 = XeUberTfetchFetchWord(fc, 2u);
  uint word_4 = XeUberTfetchFetchWord(fc, 4u);
  uint size_uint[3] = {0u, 0u, 0u};
  bool has_size_1d = false;
  uint size_1d_width_minus_1 = 0u;
  if (coordinate_dimension == XE_UBER_DIM_1D) {
    size_uint[0] = XeUberTfUBits(word_2, 0u, 24u);
    size_1d_width_minus_1 = size_uint[0];
    has_size_1d = (size_needed_components & 1u) != 0u;
  } else if (coordinate_dimension == XE_UBER_DIM_3D_OR_STACKED) {
    size_uint[0] = data_is_3d ? XeUberTfUBits(word_2, 0u, 11u)
                              : XeUberTfUBits(word_2, 0u, 13u);
    size_uint[1] = data_is_3d ? XeUberTfUBits(word_2, 11u, 11u)
                              : XeUberTfUBits(word_2, 13u, 13u);
    size_uint[2] = data_is_3d ? XeUberTfUBits(word_2, 22u, 10u)
                              : XeUberTfUBits(word_2, 26u, 6u);
  } else {
    size_uint[0] = XeUberTfUBits(word_2, 0u, 13u);
    size_uint[1] = XeUberTfUBits(word_2, 13u, 13u);
    if (dimension == XE_UBER_DIM_1D) {
      // Promoted tfetch1D: the runtime dimension picks the size packing.
      bool constant_is_1d =
          XeUberTfUBits(word_5, 9u, 2u) == XE_UBER_DATA_DIM_1D;
      uint width_1d_minus_1 = XeUberTfUBits(word_2, 0u, 24u);
      size_uint[0] = constant_is_1d ? width_1d_minus_1 : size_uint[0];
      size_uint[1] = constant_is_1d ? 0u : size_uint[1];
      size_1d_width_minus_1 = width_1d_minus_1;
      has_size_1d = true;
    }
  }
  // HZB reducers: a 2D unnormalized fetch from a locked mip uses that mip's
  // size as the denominator.
  bool selected_mip_locked = false;
  uint selected_mip_level = 0u;
  if (opcode == XE_UBER_FETCH_TEXTURE && dimension == XE_UBER_DIM_2D &&
      unnormalized) {
    selected_mip_level = XeUberTfUBits(word_4, 2u, 4u);
    selected_mip_locked =
        selected_mip_level == XeUberTfUBits(word_4, 6u, 4u);
  }
  float size[3];
  [unroll] for (uint si = 0u; si < 3u; ++si) {
    uint size_plus_1 = size_uint[si] + 1u;
    if (selected_mip_locked) {
      size_plus_1 = max(size_plus_1 >> selected_mip_level, 1u);
    }
    size[si] = float(size_plus_1);
  }

  // Resolution-scaled resolve targets.
  uint scale_x = XeUberTfUBits(table_flags, 8u, 4u);
  uint scale_y = XeUberTfUBits(table_flags, 12u, 4u);
  bool resolution_scaled =
      (table_flags & XE_UBER_TFT_FLAG_RES_SCALED_OFFSETS) != 0u &&
      (scale_x > 1u || scale_y > 1u);
  bool is_texture_resolved =
      resolution_scaled &&
      ((XeUberTfetchSysDword(XE_UBER_SYS_TEXTURES_RESOLVED) >> fc) & 1u) != 0u;
  if (is_texture_resolved && size_needed_components != 0u) {
    if ((size_needed_components & 1u) != 0u && scale_x > 1u) {
      size[0] = XeUberTfMul(size[0], float(scale_x));
    }
    if ((size_needed_components & 2u) != 0u && scale_y > 1u) {
      size[1] = XeUberTfMul(size[1], float(scale_y));
    }
  }

  // Coordinates.
  float coordinates[3] = {0.0, 0.0, 0.0};
  {
    uint coordinates_needed;
    if (opcode == XE_UBER_FETCH_GET_WEIGHTS) {
      coordinates_needed = nonzero_components;
    } else {
      coordinates_needed =
          (coordinate_dimension == XE_UBER_DIM_1D)
              ? 1u
              : ((coordinate_dimension == XE_UBER_DIM_2D) ? 3u : 7u);
    }
    coordinates[0] = (coordinates_needed & 1u) != 0u ? instr.coords.x : 0.0;
    coordinates[1] = (coordinates_needed & 2u) != 0u ? instr.coords.y : 0.0;
    coordinates[2] = (coordinates_needed & 4u) != 0u ? instr.coords.z : 0.0;
  }

  if (opcode == XE_UBER_FETCH_GET_WEIGHTS) {
    [unroll] for (uint wi = 0u; wi < 3u; ++wi) {
      if (((nonzero_components >> wi) & 1u) == 0u) {
        continue;
      }
      float value = coordinates[wi];
      if (!unnormalized) {
        value = XeUberTfMul(value, size[wi]);
      }
      if (offset_values[wi] != 0.0) {
        value = XeUberTfAdd(value, offset_values[wi]);
      }
      result[wi] = frac(value);
    }
    return float4(result[0], result[1], result[2], result[3]);
  }

  // kTextureFetch or kGetTextureComputedLod.
  float coordinate_x_original = coordinates[0];
  [unroll] for (uint ni = 0u; ni < 2u; ++ni) {
    if (ni == 1u && coordinate_dimension == XE_UBER_DIM_1D) {
      continue;
    }
    if (unnormalized) {
      uint axis_scale = (ni != 0u) ? scale_y : scale_x;
      if (resolution_scaled && axis_scale > 1u) {
        float scaled_coordinate =
            XeUberTfMul(coordinates[ni], float(axis_scale));
        coordinates[ni] =
            is_texture_resolved ? scaled_coordinate : coordinates[ni];
      }
      if (offset_values[ni] != 0.0) {
        coordinates[ni] = XeUberTfAdd(coordinates[ni], offset_values[ni]);
      }
      coordinates[ni] = XeUberTfDiv(coordinates[ni], size[ni]);
    } else if (offset_values[ni] != 0.0) {
      float offset_normalized = XeUberTfDiv(offset_values[ni], size[ni]);
      coordinates[ni] = XeUberTfAdd(coordinates[ni], offset_normalized);
    }
  }
  // Wide 1D textures (> 8192) are 2D grids of 8192-texel rows.
  if (dimension == XE_UBER_DIM_1D && has_size_1d) {
    bool is_actually_1d =
        XeUberTfUBits(word_5, 9u, 2u) == XE_UBER_DATA_DIM_1D;
    bool is_wide = size_1d_width_minus_1 > (8192u - 1u);
    if (is_actually_1d && is_wide) {
      float original_width = float(size_1d_width_minus_1 + 1u);
      float row_count =
          XeUberTfNMin(ceil(XeUberTfDiv(original_width, 8192.0)), 128.0);
      float linear_x = coordinate_x_original;
      if (!unnormalized) {
        linear_x = XeUberTfMul(linear_x, original_width);
      }
      if (offset_values[0] != 0.0) {
        linear_x = XeUberTfAdd(linear_x, offset_values[0]);
      }
      float row_index = floor(XeUberTfDiv(linear_x, 8192.0));
      float x_in_row = XeUberTfSub(linear_x, XeUberTfMul(row_index, 8192.0));
      coordinates[0] = XeUberTfDiv(x_in_row, 8192.0);
      coordinates[1] =
          XeUberTfDiv(XeUberTfAdd(row_index, 0.5), row_count);
    }
  }
  if (dimension == XE_UBER_DIM_3D_OR_STACKED) {
    bool z_has_offset = offset_values[2] != 0.0;
    if (unnormalized) {
      if (z_has_offset) {
        coordinates[2] = XeUberTfAdd(coordinates[2], offset_values[2]);
      }
      if (data_is_3d) {
        coordinates[2] = XeUberTfDiv(coordinates[2], size[2]);
      }
    } else if (data_is_3d) {
      if (z_has_offset) {
        float z_offset_normalized = XeUberTfDiv(offset_values[2], size[2]);
        coordinates[2] = XeUberTfAdd(coordinates[2], z_offset_normalized);
      }
    } else {
      float z_stacked = XeUberTfMul(coordinates[2], size[2]);
      if (z_has_offset) {
        z_stacked = XeUberTfAdd(z_stacked, offset_values[2]);
      }
      float z_max = XeUberTfSub(size[2], 1.0);
      coordinates[2] = XeUberTfNClamp(z_stacked, 0.0, z_max);
    }
  } else if (dimension == XE_UBER_DIM_CUBE) {
    // SC/TC from 1...2 to -1...1, face from Z, then the axes remapped the
    // opposite way to the ALU cube instruction.
    [unroll] for (uint ci = 0u; ci < 2u; ++ci) {
      coordinates[ci] = XeUberTfAdd(XeUberTfMul(coordinates[ci], 2.0), -3.0);
    }
    float face_coordinate = coordinates[2];
    if (offset_values[2] != 0.0) {
      face_coordinate = XeUberTfAdd(face_coordinate, offset_values[2]);
    }
    uint face = uint(XeUberTfNClamp(face_coordinate, 0.0, 5.0));
    uint face_axis = face >> 1u;
    bool face_is_negative = (face & 1u) != 0u;
    float face_sign = face_is_negative ? -1.0 : 1.0;
    float sc = coordinates[0], tc = coordinates[1];
    float sc_negated = -sc, tc_negated = -tc;
    if (face_axis == 0u) {
      coordinates[0] = face_sign;
      coordinates[1] = tc_negated;
      coordinates[2] = face_is_negative ? sc : sc_negated;
    } else if (face_axis == 1u) {
      coordinates[0] = sc;
      coordinates[1] = face_sign;
      coordinates[2] = face_is_negative ? tc_negated : tc;
    } else {
      coordinates[0] = face_is_negative ? sc_negated : sc;
      coordinates[1] = tc_negated;
      coordinates[2] = face_sign;
    }
  }

  uint swizzled_signs_word = XeUberTfetchSysDword(
      XE_UBER_SYS_TEXTURE_SWIZZLED_SIGNS + (fc >> 2u));
  uint swizzled_signs_offset = 8u * (fc & 3u);

  if (opcode == XE_UBER_FETCH_GET_COMP_TEX_LOD) {
    bool all_signed =
        XeUberTfUBits(swizzled_signs_word, swizzled_signs_offset, 8u) ==
        (XE_UBER_SIGN_SIGNED * 0x55u);
    float lod_result;
    if (dimension == XE_UBER_DIM_3D_OR_STACKED && data_is_3d) {
      lod_result = XeUberTexQueryLod(
          XE_UBER_TEX_KIND_3D, all_signed ? image_3d_signed : image_3d_unsigned,
          sampler_slot, float3(coordinates[0], coordinates[1], coordinates[2]));
    } else {
      lod_result = XeUberTexQueryLod(
          kind_2d_or_cube,
          all_signed ? image_2d_or_cube_signed : image_2d_or_cube_unsigned,
          sampler_slot, float3(coordinates[0], coordinates[1], coordinates[2]));
    }
    result[0] = (nonzero_components & 1u) != 0u ? lod_result : 0.0;
    return float4(result[0], 0.0, 0.0, 0.0);
  }

  // kTextureFetch: per-component post-swizzle signedness.
  uint swizzled_signs[4] = {0u, 0u, 0u, 0u};
  bool result_is_signed[4] = {false, false, false, false};
  bool is_all_signed = true;
  bool is_any_signed = false;
  [unroll] for (uint sc_i = 0u; sc_i < 4u; ++sc_i) {
    if (((nonzero_components >> sc_i) & 1u) == 0u) {
      continue;
    }
    uint component_sign = XeUberTfUBits(
        swizzled_signs_word, swizzled_signs_offset + 2u * sc_i, 2u);
    swizzled_signs[sc_i] = component_sign;
    bool component_signed = component_sign == XE_UBER_SIGN_SIGNED;
    result_is_signed[sc_i] = component_signed;
    is_all_signed = is_all_signed && component_signed;
    is_any_signed = is_any_signed || component_signed;
  }
  bool is_any_unsigned = !is_all_signed;

  uint word_3 = XeUberTfetchFetchWord(fc, 3u);
  float lod = XeUberTfFetchLod(word_4, use_register_lod, instr.state.lod,
                               lod_bias);
  // Cube and 3D auto-LOD without register gradients: implicit LOD + bias.
  bool use_lod_bias = use_computed_lod && !use_register_gradients &&
                      (dimension == XE_UBER_DIM_CUBE ||
                       dimension == XE_UBER_DIM_3D_OR_STACKED);
  int grad_exp_adjust_h = XeUberTfSBits(word_4, 22u, 5u);
  int grad_exp_adjust_v = XeUberTfSBits(word_4, 27u, 5u);
  if (use_lod_bias) {
    lod = XeUberTfAdd(lod, float(max(grad_exp_adjust_h, grad_exp_adjust_v)));
  }

  // Implicit derivatives of the final coordinates, taken in uniform flow.
  float3 coordinates_ddx = float3(XeUberTfDdx(coordinates[0]),
                                  XeUberTfDdx(coordinates[1]),
                                  XeUberTfDdx(coordinates[2]));
  float3 coordinates_ddy = float3(XeUberTfDdy(coordinates[0]),
                                  XeUberTfDdy(coordinates[1]),
                                  XeUberTfDdy(coordinates[2]));
  float3 gradients_h = float3(0.0, 0.0, 0.0);
  float3 gradients_v = float3(0.0, 0.0, 0.0);
  bool use_gradients = use_computed_lod && !use_lod_bias;
  if (use_gradients) {
    float lod_gradient_scale_h =
        exp2(XeUberTfAdd(lod, float(grad_exp_adjust_h)));
    float lod_gradient_scale_v =
        exp2(XeUberTfAdd(lod, float(grad_exp_adjust_v)));
    if (coordinate_dimension == XE_UBER_DIM_1D) {
      gradients_h = XeUberTfMul3s(float3(coordinates_ddx.xy, 0.0),
                                  lod_gradient_scale_h);
      gradients_v = XeUberTfMul3s(float3(coordinates_ddy.xy, 0.0),
                                  lod_gradient_scale_v);
    } else if (coordinate_dimension == XE_UBER_DIM_2D) {
      if (use_register_gradients) {
        // As in the translator: the H vector is loaded from setGradientV and
        // the V vector from setGradientH (kept for parity).
        float2 gh = instr.state.gradient_v.xy;
        float2 gv = instr.state.gradient_h.xy;
        if (unnormalized) {
          gh = float2(XeUberTfDiv(gh.x, size[0]), XeUberTfDiv(gh.y, size[1]));
          gv = float2(XeUberTfDiv(gv.x, size[0]), XeUberTfDiv(gv.y, size[1]));
        }
        gradients_h = float3(gh, 0.0);
        gradients_v = float3(gv, 0.0);
      } else {
        gradients_h = float3(coordinates_ddx.xy, 0.0);
        gradients_v = float3(coordinates_ddy.xy, 0.0);
      }
      gradients_h = XeUberTfMul3s(gradients_h, lod_gradient_scale_h);
      gradients_v = XeUberTfMul3s(gradients_v, lod_gradient_scale_v);
    } else if (coordinate_dimension == XE_UBER_DIM_3D_OR_STACKED) {
      if (use_register_gradients) {
        gradients_h = instr.state.gradient_h.xyz;
        gradients_v = instr.state.gradient_v.xyz;
        if (unnormalized) {
          gradients_h = float3(XeUberTfDiv(gradients_h.x, size[0]),
                               XeUberTfDiv(gradients_h.y, size[1]),
                               XeUberTfDiv(gradients_h.z, size[2]));
          gradients_v = float3(XeUberTfDiv(gradients_v.x, size[0]),
                               XeUberTfDiv(gradients_v.y, size[1]),
                               XeUberTfDiv(gradients_v.z, size[2]));
        }
      } else {
        gradients_h = coordinates_ddx;
        gradients_v = coordinates_ddy;
      }
      gradients_h = XeUberTfMul3s(gradients_h, lod_gradient_scale_h);
      gradients_v = XeUberTfMul3s(gradients_v, lod_gradient_scale_v);
    } else {
      // Cube: only register gradients reach here.
      gradients_h =
          XeUberTfMul3s(instr.state.gradient_h.xyz, lod_gradient_scale_h);
      gradients_v =
          XeUberTfMul3s(instr.state.gradient_v.xyz, lod_gradient_scale_v);
    }
  }

  uint integer_scale_bits = XeUberTfetchSysDword(
      XE_UBER_SYS_TEXTURE_INTEGER_SCALE_BITS + fc);
  if (point_snap) {
    if ((integer_scale_bits & (1u << 26u)) != 0u) {
      [unroll] for (uint pi = 0u; pi < 2u; ++pi) {
        float snapped = floor(XeUberTfMul(coordinates[pi], size[pi]));
        coordinates[pi] = XeUberTfDiv(XeUberTfAdd(snapped, 0.5), size[pi]);
      }
    } else {
      [unroll] for (uint pi = 0u; pi < 2u; ++pi) {
        float epsilon_normalized =
            XeUberTfDiv(XE_UBER_TEXTURE_COORD_EPSILON, size[pi]);
        coordinates[pi] = XeUberTfAdd(coordinates[pi], epsilon_normalized);
      }
    }
  }

  // Sample.
  uint mode = use_lod_bias ? XE_UBER_TEX_MODE_BIAS
                           : (use_computed_lod ? XE_UBER_TEX_MODE_GRAD
                                               : XE_UBER_TEX_MODE_LOD);
  float4 sample_unsigned = zero4, sample_signed = zero4;
  if (dimension == XE_UBER_DIM_3D_OR_STACKED) {
    if (data_is_3d) {
      XeUberTfSamplePair(XE_UBER_TEX_KIND_3D, image_3d_unsigned,
                         image_3d_signed, sampler_slot,
                         float3(coordinates[0], coordinates[1], coordinates[2]),
                         mode, lod, gradients_h, gradients_v, is_any_unsigned,
                         is_any_signed, sample_unsigned, sample_signed);
    } else {
      // Stacked: 2D array, layers filtered in the shader.
      float3 stacked_gradients_h = float3(gradients_h.xy, 0.0);
      float3 stacked_gradients_v = float3(gradients_v.xy, 0.0);
      bool vol_mag_is_fetch_const = vol_mag_filter == XE_UBER_FILTER_FETCH_CONST;
      bool vol_min_is_fetch_const = vol_min_filter == XE_UBER_FILTER_FETCH_CONST;
      bool vol_mag_is_linear = vol_mag_filter == XE_UBER_FILTER_LINEAR;
      bool vol_min_is_linear = vol_min_filter == XE_UBER_FILTER_LINEAR;
      bool has_dynamic_filter = false;
      bool dynamic_filter_is_linear = false;
      if (use_gradients && (vol_mag_is_fetch_const || vol_min_is_fetch_const ||
                            vol_mag_is_linear != vol_min_is_linear)) {
        float layer_max_gradient = XeUberTfNMax(gradients_h.z, gradients_v.z);
        if (!unnormalized) {
          layer_max_gradient = XeUberTfMul(layer_max_gradient, size[2]);
        }
        bool is_minifying_z = layer_max_gradient < 1.0;
        bool mag_linear_loaded =
            vol_mag_is_fetch_const ? ((word_4 & 1u) != 0u) : vol_mag_is_linear;
        bool min_linear_loaded =
            vol_min_is_fetch_const ? ((word_4 & 2u) != 0u) : vol_min_is_linear;
        has_dynamic_filter = true;
        dynamic_filter_is_linear =
            is_minifying_z ? min_linear_loaded : mag_linear_loaded;
      } else if (vol_mag_is_fetch_const) {
        has_dynamic_filter = true;
        dynamic_filter_is_linear = (word_4 & 1u) != 0u;
      }
      float layer_coordinate = coordinates[2];
      if (has_dynamic_filter) {
        float layer_minus_half = XeUberTfSub(layer_coordinate, 0.5);
        layer_coordinate =
            dynamic_filter_is_linear ? layer_minus_half : layer_coordinate;
      } else if (vol_mag_is_linear) {
        layer_coordinate = XeUberTfSub(layer_coordinate, 0.5);
      }
      float layer_0 = floor(layer_coordinate);
      XeUberTfSamplePair(XE_UBER_TEX_KIND_2D_ARRAY, image_2d_or_cube_unsigned,
                         image_2d_or_cube_signed, sampler_slot,
                         float3(coordinates[0], coordinates[1], layer_0), mode,
                         lod, stacked_gradients_h, stacked_gradients_v,
                         is_any_unsigned, is_any_signed, sample_unsigned,
                         sample_signed);
      bool filter_layers =
          has_dynamic_filter ? dynamic_filter_is_linear : vol_mag_is_linear;
      if (filter_layers) {
        float layer_1 = layer_0 + 1.0;
        float layer_lerp_factor = frac(layer_coordinate);
        float4 layer_1_unsigned, layer_1_signed;
        XeUberTfSamplePair(XE_UBER_TEX_KIND_2D_ARRAY, image_2d_or_cube_unsigned,
                           image_2d_or_cube_signed, sampler_slot,
                           float3(coordinates[0], coordinates[1], layer_1),
                           mode, lod, stacked_gradients_h, stacked_gradients_v,
                           is_any_unsigned, is_any_signed, layer_1_unsigned,
                           layer_1_signed);
        if (is_any_unsigned) {
          float4 difference = XeUberTfMul4(
              XeUberTfSub4(layer_1_unsigned, sample_unsigned),
              float4(layer_lerp_factor, layer_lerp_factor, layer_lerp_factor,
                     layer_lerp_factor));
          sample_unsigned = XeUberTfAdd4(sample_unsigned, difference);
        }
        if (is_any_signed) {
          float4 difference = XeUberTfMul4(
              XeUberTfSub4(layer_1_signed, sample_signed),
              float4(layer_lerp_factor, layer_lerp_factor, layer_lerp_factor,
                     layer_lerp_factor));
          sample_signed = XeUberTfAdd4(sample_signed, difference);
        }
      }
    }
  } else {
    XeUberTfSamplePair(kind_2d_or_cube, image_2d_or_cube_unsigned,
                       image_2d_or_cube_signed, sampler_slot,
                       float3(coordinates[0], coordinates[1], coordinates[2]),
                       mode, lod, gradients_h, gradients_v, is_any_unsigned,
                       is_any_signed, sample_unsigned, sample_signed);
  }

  // Swizzle in the shader when image views can't (portability subset).
  bool shader_swizzle = (table_flags & XE_UBER_TFT_FLAG_SHADER_SWIZZLE) != 0u;
  if (shader_swizzle) {
    uint swizzle_word = XeUberTfetchSysDword(XE_UBER_SYS_TEXTURE_SWIZZLES +
                                             (fc >> 1u));
    uint swizzle_word_offset = 12u * (fc & 1u);
    [unroll] for (uint wi = 0u; wi < 4u; ++wi) {
      if (((nonzero_components >> wi) & 1u) == 0u) {
        continue;
      }
      uint bit_0 = 1u << (swizzle_word_offset + 3u * wi);
      bool swizzle_bit_0 = (swizzle_word & bit_0) != 0u;
      bool swizzle_bit_1 = (swizzle_word & (bit_0 << 1u)) != 0u;
      bool swizzle_bit_2 = (swizzle_word & (bit_0 << 2u)) != 0u;
      float4 source = result_is_signed[wi] ? sample_signed : sample_unsigned;
      float x_or_y = swizzle_bit_0 ? source.y : source.x;
      float z_or_w = swizzle_bit_0 ? source.w : source.z;
      float fetched = swizzle_bit_1 ? z_or_w : x_or_y;
      result[wi] = swizzle_bit_2 ? (swizzle_bit_0 ? 1.0 : 0.0) : fetched;
    }
  }

  // Signedness: signed, unsigned biased, gamma.
  [unroll] for (uint gi = 0u; gi < 4u; ++gi) {
    if (((nonzero_components >> gi) & 1u) == 0u) {
      continue;
    }
    float component_unsigned =
        shader_swizzle ? result[gi] : sample_unsigned[gi];
    float component = component_unsigned;
    uint sign = swizzled_signs[gi];
    if (sign == XE_UBER_SIGN_SIGNED && !shader_swizzle) {
      component = sample_signed[gi];
    } else if (sign == XE_UBER_SIGN_UNSIGNED_BIASED) {
      uint biased_width_minus_1 =
          XeUberTfUBits(integer_scale_bits, 6u * gi, 4u);
      float biased_half = float(1u << biased_width_minus_1);
      float biased_range = XeUberTfSub(XeUberTfMul(biased_half, 2.0), 1.0);
      float biased_exact = XeUberTfSub(
          XeUberTfMul(component_unsigned, biased_range), biased_half);
      biased_exact =
          XeUberTfDiv(biased_exact, XeUberTfSub(biased_half, 1.0));
      float biased_simple =
          XeUberTfAdd(XeUberTfMul(component_unsigned, 2.0), -1.0);
      component = biased_width_minus_1 != 0u ? biased_exact : biased_simple;
    } else if (sign == XE_UBER_SIGN_GAMMA) {
      component = XeUberTfPWLGammaToLinear(component_unsigned);
    }
    result[gi] = component;
  }

  // num_format conversion (GetIntegerScaleBits).
  float4 converted = float4(result[0], result[1], result[2], result[3]);
  if ((integer_scale_bits & ((1u << 26u) - 1u)) != 0u) {
    uint4 lane_shift = uint4(0u, 6u, 12u, 18u);
    uint4 lane_bits = (uint4(integer_scale_bits, integer_scale_bits,
                             integer_scale_bits, integer_scale_bits) >>
                       lane_shift) &
                      0x3Fu;
    if ((integer_scale_bits & (1u << 24u)) != 0u) {
      float4 normalized_result = converted;
      if (allows_point_sampling &&
          (integer_scale_bits & ((1u << 24u) - 1u)) != 0u) {
        uint4 width = lane_bits & 0xFu;
        float4 pow2_width = float4(uint4(2u, 2u, 2u, 2u) << width);
        float4 one4 = float4(1.0, 1.0, 1.0, 1.0);
        float4 texel = XeUberTfRoundEven4(
            XeUberTfMul4(converted, XeUberTfSub4(pow2_width, one4)));
        float4 snapped = XeUberTfDiv4(
            XeUberTfMul4(texel, XeUberTfAdd4(pow2_width, one4)),
            XeUberTfMul4(pow2_width, pow2_width));
        bool4 grid_lane = (lane_bits - 1u) < 15u;
        normalized_result = select(grid_lane, snapped, converted);
      }
      float4 rounded = XeUberTfRoundEven4(XeUberTfMul4(
          normalized_result, float4(65536.0, 65536.0, 65536.0, 65536.0)));
      rounded = XeUberTfMul4(rounded, float4(1.0 / 65536.0, 1.0 / 65536.0,
                                             1.0 / 65536.0, 1.0 / 65536.0));
      uint4 lane_signs = (uint4(integer_scale_bits, integer_scale_bits,
                                integer_scale_bits, integer_scale_bits) >>
                          (lane_shift + 4u)) &
                         3u;
      normalized_result = select(lane_signs == 0u, rounded, normalized_result);
      normalized_result =
          select(lane_signs == XE_UBER_SIGN_UNSIGNED_BIASED,
                 max(normalized_result, float4(-1.0, -1.0, -1.0, -1.0)),
                 normalized_result);
      converted = normalized_result;
    } else {
      uint4 scale_shift = (lane_bits & 0xFu) + 1u;
      bool4 scale_halved = ((lane_bits >> 4u) - 1u) < 2u;
      scale_shift = scale_shift - select(scale_halved, uint4(1u, 1u, 1u, 1u),
                                         uint4(0u, 0u, 0u, 0u));
      uint4 scale_uint = (uint4(1u, 1u, 1u, 1u) << scale_shift) - 1u;
      float4 scale_float = float4(scale_uint);
      float4 half4 = float4(0.5, 0.5, 0.5, 0.5);
      float4 scale_offset = XeUberTfSub4(min(scale_float, half4), half4);
      scale_float = max(scale_float, half4);
      float4 scaled_result =
          XeUberTfAdd4(XeUberTfMul4(converted, scale_float), scale_offset);
      if (allows_point_sampling && (integer_scale_bits & (1u << 26u)) != 0u) {
        scaled_result = XeUberTfRoundEven4(scaled_result);
      }
      converted = scaled_result;
    }
  }

  // Exponent bias (word 3 bits 13:18).
  float result_exponent_bias = XeUberTfExp2Int(XeUberTfSBits(word_3, 13u, 6u));
  [unroll] for (uint ei = 0u; ei < 4u; ++ei) {
    float biased = XeUberTfMul(converted[ei], result_exponent_bias);
    result[ei] = ((nonzero_components >> ei) & 1u) != 0u ? biased : 0.0;
  }
  return float4(result[0], result[1], result[2], result[3]);
}

#endif  // XPS360_UBER_TFETCH_HLSLI_
