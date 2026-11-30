// XPS360 5u (ubershader plan P5 item, needed for Halo 3: its memexport vertex
// shaders were the longest synchronous compiles of a fresh launch): memory
// export from the uber VS. A port of SpirvShaderTranslator::ExportToMemory
// (spirv_shader_translator_memexport.cc), decided at runtime from eA: address
// validation, red/blue swap, every format the translator packs (8 / 16 / 32
// bit fixed, 16 / 32 bit float, 16_16_16_16), the 128-bit endian swap, byte /
// word elements through atomics, eM0 index and the element count clamp.
//
// The front-end routes the core's exports 32 (eA) and 33-37 (eM0-4) to
// XeUberMemExportStore and defines XE_UBER_MEMEXPORT 1 before including the
// core, which then calls XeUberMemExportFlush at every alloc and at the end
// (the translator's ExportToMemory call sites for the host vertex type
// kVertex, where every host vertex is its guest vertex).
//
// Needs: RWByteAddressBuffer xe_shared_memory (set 0 binding 0).

#ifndef XPS360_UBER_MEMEXPORT_HLSLI_
#define XPS360_UBER_MEMEXPORT_HLSLI_

static float4 xe_mx_eA;
static float4 xe_mx_eM[5];
static uint xe_mx_written;

void XeUberMemExportReset() {
  xe_mx_eA = float4(0.0, 0.0, 0.0, 0.0);
  XE_UNROLL for (uint i = 0u; i < 5u; ++i) {
    xe_mx_eM[i] = float4(0.0, 0.0, 0.0, 0.0);
  }
  xe_mx_written = 0u;
}

float4 XeUberMaskedMerge(float4 old, float4 v, uint mask) {
  return float4((mask & 1u) != 0u ? v.x : old.x, (mask & 2u) != 0u ? v.y : old.y,
                (mask & 4u) != 0u ? v.z : old.z, (mask & 8u) != 0u ? v.w : old.w);
}

// Export registers 32 (eA) and 33-37 (eM0-eM4).
void XeUberMemExportStore(uint reg, float4 v, uint mask) {
  if (reg == 32u) {
    xe_mx_eA = XeUberMaskedMerge(xe_mx_eA, v, mask);
  } else if (reg >= 33u && reg <= 37u) {
    uint i = reg - 33u;
    XE_UNROLL for (uint j = 0u; j < 5u; ++j) {
      if (j == i) {
        xe_mx_eM[j] = XeUberMaskedMerge(xe_mx_eM[j], v, mask);
      }
    }
    xe_mx_written |= 1u << i;
  }
}

// GLSL BitFieldInsert.
uint XeUberBfi(uint base, uint insert, uint offset, uint count) {
  uint mask = (count >= 32u ? 0xFFFFFFFFu : ((1u << count) - 1u)) << offset;
  return (base & ~mask) | ((insert << offset) & mask);
}

// SpirvShaderTranslator::PackFloat16x2ExtendedRange, one lane.
uint XeUberF32ToF16Ext(float f) {
  uint bits = asuint(f);
  uint magnitude = bits & 0x7FFFFFFFu;
  uint normal = min((magnitude - (112u << 23u) + (1u << 12u)) >> 13u, 0x7FFFu);
  uint shift = min(126u - (magnitude >> 23u), 31u);
  uint denormal = (((magnitude & 0x7FFFFFu) | 0x800000u) +
                   (1u << ((shift - 1u) & 31u))) >> shift;
  return ((bits >> 16u) & 0x8000u) |
         (magnitude >= 0x38800000u ? normal : denormal);
}

float XeUberFlushNan(float v) {
  return (asuint(v) & 0x7FFFFFFFu) > 0x7F800000u ? 0.0 : v;
}

// pack_8_16_32: up to 4 components of the given widths into one dword.
uint XeUberPackFixed(float4 v, uint4 widths, uint count, bool is_signed,
                     bool is_norm) {
  uint packed = 0u;
  uint offset = 0u;
  XE_UNROLL for (uint c = 0u; c < 4u; ++c) {
    if (c < count) {
      float x = XeUberFlushNan(c == 0u ? v.x : (c == 1u ? v.y : (c == 2u ? v.z : v.w)));
      uint w = c == 0u ? widths.x : (c == 1u ? widths.y : (c == 2u ? widths.z : widths.w));
      uint q;
      if (is_signed) {
        if (is_norm) {
          precise float n = clamp(x, -1.0, 1.0) * float((1u << (w - 1u)) - 1u);
          x = n;
        }
        precise float r = x + (x < 0.0 ? -0.5 : 0.5);
        q = uint(int(r));
      } else {
        if (is_norm) {
          precise float n = clamp(x, 0.0, 1.0) * float((1u << w) - 1u);
          x = n;
        }
        precise float r = x + 0.5;
        q = uint(r);
      }
      packed = c == 0u ? q : XeUberBfi(packed, q, offset, w);
      offset += w;
    }
  }
  return packed;
}

// SpirvShaderTranslator::EndianSwap32Uint / EndianSwap128Uint4.
uint XeUberSwap32(uint v, uint e) {
  if (e == 1u) return ((v & 0x00FF00FFu) << 8u) | ((v >> 8u) & 0x00FF00FFu);
  if (e == 2u) {
    return (v >> 24u) | ((v >> 8u) & 0xFF00u) | ((v << 8u) & 0xFF0000u) |
           (v << 24u);
  }
  if (e == 3u) return (v >> 16u) | (v << 16u);
  return v;
}
uint4 XeUberSwap128(uint4 v, uint e) {
  if (e == 4u) v = v.yxwz;
  if (e == 5u) v = v.wzyx;
  if (e == 4u || e == 5u) e = 2u;
  return uint4(XeUberSwap32(v.x, e), XeUberSwap32(v.y, e), XeUberSwap32(v.z, e),
               XeUberSwap32(v.w, e));
}

void XeUberSharedStore(uint address_dwords, uint value) {
  xe_shared_memory.Store(address_dwords << 2u, value);
}
void XeUberSharedStoreMasked(uint address_dwords, uint value, uint replace) {
  uint old;
  xe_shared_memory.InterlockedAnd(address_dwords << 2u, ~replace, old);
  xe_shared_memory.InterlockedOr(address_dwords << 2u, value & replace, old);
}

void XeUberMemExportFlush() {
  uint written = xe_mx_written;
  xe_mx_written = 0u;
  if (written == 0u) {
    return;
  }
  uint4 eA = asuint(xe_mx_eA);
  if (!all((eA >> uint4(30u, 23u, 20u, 23u)) ==
           uint4(0x1u, 0x96u, 0x4B0u, 0x96u))) {
    return;
  }
  uint format_info = eA.z;
  bool swap_red_blue = (format_info & (1u << 19u)) != 0u;
  bool is_signed = (format_info & (1u << 16u)) != 0u;
  bool is_norm = (format_info & (1u << 17u)) == 0u;
  uint format = (format_info >> 8u) & 63u;
  uint endian = format_info & 7u;
  uint eM0_index = eA.y & 0x7FFFFFu;
  int count = clamp(int(eA.w & 0x7FFFFFu) - int(eM0_index), 0, 5);
  uint to_store = written & ((1u << uint(count)) - 1u);
  // Element size (log2 bytes), 5 = format not exported.
  uint size_log2 = 5u;
  switch (format) {
    case 2u: case 8u: case 9u: size_log2 = 0u; break;      // 8
    case 3u: case 4u: case 5u: case 10u: case 15u: case 24u: case 30u:
      size_log2 = 1u; break;
    case 6u: case 14u: case 50u: case 7u: case 54u: case 16u: case 55u:
    case 17u: case 56u: case 25u: case 31u: case 36u:
      size_log2 = 2u; break;
    case 26u: case 32u: case 37u: size_log2 = 3u; break;
    case 38u: size_log2 = 4u; break;
    default: break;
  }
  if (size_log2 == 5u) {
    return;
  }
  uint eM0_address_bytes = ((eA.x << 2u) + (eM0_index << size_log2)) &
                           0x1FFFFFFFu;
  XE_UNROLL for (uint i = 0u; i < 5u; ++i) {
    if ((to_store & (1u << i)) == 0u) {
      continue;
    }
    float4 v = xe_mx_eM[i];
    if (swap_red_blue) {
      v = v.zyxw;
    }
    uint4 p = uint4(0u, 0u, 0u, 0u);
    switch (format) {
      case 2u: case 8u: case 9u:
        p.x = XeUberPackFixed(v, uint4(8u, 0u, 0u, 0u), 1u, is_signed, is_norm);
        break;
      case 3u:
        p.x = XeUberPackFixed(v, uint4(5u, 5u, 5u, 1u), 4u, is_signed, is_norm);
        break;
      case 4u:
        p.x = XeUberPackFixed(v, uint4(5u, 6u, 5u, 0u), 3u, is_signed, is_norm);
        break;
      case 5u:
        p.x = XeUberPackFixed(v, uint4(5u, 5u, 6u, 0u), 3u, is_signed, is_norm);
        break;
      case 6u: case 14u: case 50u:
        p.x = XeUberPackFixed(v, uint4(8u, 8u, 8u, 8u), 4u, is_signed, is_norm);
        break;
      case 7u: case 54u:
        p.x = XeUberPackFixed(v, uint4(10u, 10u, 10u, 2u), 4u, is_signed,
                              is_norm);
        break;
      case 10u:
        p.x = XeUberPackFixed(v, uint4(8u, 8u, 0u, 0u), 2u, is_signed, is_norm);
        break;
      case 15u:
        p.x = XeUberPackFixed(v, uint4(4u, 4u, 4u, 4u), 4u, is_signed, is_norm);
        break;
      case 16u: case 55u:
        p.x = XeUberPackFixed(v, uint4(11u, 11u, 10u, 0u), 3u, is_signed,
                              is_norm);
        break;
      case 17u: case 56u:
        p.x = XeUberPackFixed(v, uint4(10u, 11u, 11u, 0u), 3u, is_signed,
                              is_norm);
        break;
      case 24u:
        p.x = XeUberPackFixed(v, uint4(16u, 0u, 0u, 0u), 1u, is_signed, is_norm);
        break;
      case 25u:
        p.x = XeUberPackFixed(v, uint4(16u, 16u, 0u, 0u), 2u, is_signed,
                              is_norm);
        break;
      case 26u:
        p.x = XeUberPackFixed(v.xyzw, uint4(16u, 16u, 0u, 0u), 2u, is_signed,
                              is_norm);
        p.y = XeUberPackFixed(v.zwxy, uint4(16u, 16u, 0u, 0u), 2u, is_signed,
                              is_norm);
        break;
      case 30u:
        p.x = XeUberF32ToF16Ext(v.x);
        break;
      case 31u:
        p.x = XeUberF32ToF16Ext(v.x) | (XeUberF32ToF16Ext(v.y) << 16u);
        break;
      case 32u:
        p.x = XeUberF32ToF16Ext(v.x) | (XeUberF32ToF16Ext(v.y) << 16u);
        p.y = XeUberF32ToF16Ext(v.z) | (XeUberF32ToF16Ext(v.w) << 16u);
        break;
      default:  // 36, 37, 38: 32-bit floats as they are
        p = asuint(v);
        break;
    }
    p = XeUberSwap128(p, endian);
    if (size_log2 == 0u) {
      uint address = eM0_address_bytes + i;
      uint shift = (address & 3u) << 3u;
      XeUberSharedStoreMasked(address >> 2u, p.x << shift, 0xFFu << shift);
    } else if (size_log2 == 1u) {
      uint address = (eM0_address_bytes >> 1u) + i;
      uint shift = (address & 1u) << 4u;
      XeUberSharedStoreMasked(address >> 1u, p.x << shift, 0xFFFFu << shift);
    } else if (size_log2 == 2u) {
      XeUberSharedStore((eM0_address_bytes >> 2u) + i, p.x);
    } else if (size_log2 == 3u) {
      uint address = (eM0_address_bytes >> 2u) + 2u * i;
      XeUberSharedStore(address, p.x);
      XeUberSharedStore(address + 1u, p.y);
    } else {
      uint address = (eM0_address_bytes >> 2u) + 4u * i;
      XeUberSharedStore(address, p.x);
      XeUberSharedStore(address + 1u, p.y);
      XeUberSharedStore(address + 2u, p.z);
      XeUberSharedStore(address + 3u, p.w);
    }
  }
}

#endif  // XPS360_UBER_MEMEXPORT_HLSLI_
