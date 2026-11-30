/**
 * XPS360 way 3: helpers for the PowerPC operations way-3 code runs through C
 * (run 79): the Xbox 360 vector formats (D3D pack/unpack), the vector
 * log2/pow2 estimates, lvlx/lvrx/stvlx/stvrx, MMIO and trap.
 *
 * Each one is Edge's JIT sequence (backend/x64/x64_seq_vector.cc,
 * x64_sequences.cc, x64_seq_memory.cc) instruction for instruction, reading
 * the JIT's own constant table, so the bits match the JIT by construction.
 * Vectors are in Edge's host layout (guest word k in lane k, guest byte j at
 * host byte j ^ 3).
 */
#include <immintrin.h>

#include <cstdint>
#include <cstring>

#include "xenia/base/logging.h"
#include "xenia/base/math.h"
#include "xenia/base/vec128.h"
#include "xenia/cpu/backend/x64/x64_emitter.h"
#include "xenia/cpu/mmio_handler.h"
#include "xenia/cpu/ppc/ppc_context.h"
#include "xenia/cpu/processor.h"
#include "xenia/memory.h"

namespace xe::cpu::backend::x64 {
const vec128_t* XPS360XmmConsts();  // patch 1zh: Edge's xmm_consts[]
}
namespace xe::cpu::backend {
uint64_t TrapDebugPrint(void* raw_context);
}

using namespace xe::cpu::backend::x64;

#define W3_TARGET __attribute__((target("avx2,fma,sse4.1,ssse3")))

namespace {
W3_TARGET inline __m128i C(XmmConst id) {
  return _mm_loadu_si128(reinterpret_cast<const __m128i*>(&XPS360XmmConsts()[id]));
}
W3_TARGET inline __m128 CF(XmmConst id) { return _mm_castsi128_ps(C(id)); }
// vblendvps(dst, a, b, mask) = mask ? b : a
W3_TARGET inline __m128 Blend(__m128 a, __m128 b, __m128 mask) {
  return _mm_blendv_ps(a, b, mask);
}

// EmitEstPoly: x2 = c[n-1]; x2 = x2 * x1 + c[k] for k = n-2..0 (FMA).
W3_TARGET inline __m128 EstPoly(__m128 x1, XmmConst first, int count) {
  __m128 x2 = CF(XmmConst(first + count - 1));
  for (int k = count - 2; k >= 0; k--) x2 = _mm_fmadd_ps(x2, x1, CF(XmmConst(first + k)));
  return x2;
}
// EmitEstGridSnap
W3_TARGET inline __m128 GridSnap(__m128 x2) {
  x2 = _mm_mul_ps(x2, CF(XMMEstScale));
  x2 = _mm_round_ps(x2, 0);
  return _mm_mul_ps(x2, CF(XMMEstUnscale));
}

// emit_fast_f16_unpack
W3_TARGET __m128i F16Unpack(__m128i src, XmmConst shuffle) {
  __m128i d = _mm_shuffle_epi8(src, C(shuffle));
  __m128i x1 = _mm_cvtepi16_epi32(d);
  __m128i x2 = _mm_cvtepu16_epi32(d);
  x2 = _mm_srli_epi32(x2, 10);
  __m128i x0 = _mm_cvtepi16_epi32(d);
  x0 = _mm_and_si128(x0, C(XMMSignMaskPS));
  x2 = _mm_and_si128(x2, C(XMMPermuteByteMask));
  __m128i x3 = _mm_slli_epi32(x2, 23);
  x3 = _mm_add_epi32(x3, C(XMMF16UnpackLCPI2));
  x2 = _mm_cmpeq_epi32(x2, C(XMMZero));
  x1 = _mm_slli_epi32(x1, 13);
  x1 = _mm_andnot_si128(x2, x1);
  x2 = _mm_andnot_si128(x2, x3);
  x1 = _mm_and_si128(x1, C(XMMF16UnpackLCPI3));
  x0 = _mm_or_si128(x1, x0);
  return _mm_or_si128(x0, x2);
}
// emit_fast_f16_pack
W3_TARGET __m128i F16Pack(__m128i src, XmmConst shuffle) {
  __m128i x1 = _mm_add_epi32(src, C(XMMF16PackLCPI0));
  __m128i x0 = _mm_srli_epi32(src, 13);
  x0 = _mm_slli_epi32(x0, 31);
  x0 = _mm_srli_epi32(x0, 31);
  x1 = _mm_add_epi32(x1, x0);
  __m128i x2 = _mm_and_si128(src, C(XMMAbsMaskPS));
  __m128i x3 = C(XMMF16PackLCPI2);
  x3 = _mm_cmpgt_epi32(x3, x2);
  x1 = _mm_srli_epi32(x1, 13);
  x2 = _mm_add_epi32(x2, C(XMMF16PackLCPI3));
  x0 = _mm_min_epu32(x2, C(XMMF16PackLCPI4));
  x2 = _mm_cmpeq_epi32(x2, x0);
  x0 = C(XMMF16PackLCPI5);
  x1 = _mm_and_si128(x1, x0);
  x1 = _mm_and_si128(x2, x1);
  x2 = _mm_setzero_si128();
  x1 = _mm_castps_si128(
      Blend(_mm_castsi128_ps(x0), _mm_castsi128_ps(x1), _mm_castsi128_ps(x3)));
  x0 = _mm_srli_epi32(src, 16);
  x0 = _mm_and_si128(x0, C(XMMF16PackLCPI6));
  x0 = _mm_castps_si128(_mm_or_ps(_mm_castsi128_ps(x1), _mm_castsi128_ps(x0)));
  __m128i d = _mm_packus_epi32(x0, x2);
  return _mm_shuffle_epi8(d, C(shuffle));
}
// The "add bias, sign-extend, NaN on overflow" tail of the unpackers.
W3_TARGET inline __m128i UnpackTail(__m128i d, int bits, XmmConst bias, XmmConst overflow) {
  d = _mm_slli_epi32(d, bits);
  d = _mm_srai_epi32(d, bits);
  d = _mm_add_epi32(d, C(bias));
  __m128 m = _mm_cmp_ps(_mm_castsi128_ps(d), CF(overflow), _CMP_EQ_OQ);
  return _mm_castps_si128(Blend(_mm_castsi128_ps(d), CF(XMMQNaN), m));
}
}  // namespace

extern "C" {

// ---- OPCODE_UNPACK (Xbox 360 formats), mode = flags & PACK_TYPE_MODE
W3_TARGET __m128i xps360_way3_unpack(__m128i src, uint32_t mode) {
  switch (mode) {
    case 0:  // D3DCOLOR
      return _mm_or_si128(_mm_shuffle_epi8(src, C(XMMUnpackD3DCOLOR)), C(XMMOne));
    case 1: {  // FLOAT16_2
      __m128i d = F16Unpack(src, XMMUnpackFLOAT16_2);
      return _mm_castps_si128(_mm_blend_ps(_mm_castsi128_ps(d), CF(XMMOne), 0b1000));
    }
    case 2:  // SHORT_4
      return UnpackTail(_mm_shuffle_epi8(src, C(XMMUnpackSHORT_4)), 16, XMM3333,
                        XMMUnpackSHORT_Overflow);
    case 3:  // FLOAT16_4
      return F16Unpack(src, XMMUnpackFLOAT16_4);
    case 4:  // SHORT_2
      return UnpackTail(_mm_shuffle_epi8(src, C(XMMUnpackSHORT_2)), 16, XMM3301,
                        XMMUnpackSHORT_Overflow);
    case 5: {  // UINT_2101010
      __m128 s = _mm_castsi128_ps(src);
      __m128i d = _mm_castps_si128(_mm_shuffle_ps(s, s, _MM_SHUFFLE(3, 3, 3, 3)));
      d = _mm_and_si128(d, C(XMMPackUINT_2101010_MaskPacked));
      d = _mm_srlv_epi32(d, C(XMMPackUINT_2101010_Shift));
      return UnpackTail(d, 22, XMM3331, XMMUnpackUINT_2101010_Overflow);
    }
    case 6: {  // ULONG_4202020
      __m128i d = _mm_shuffle_epi8(src, C(XMMUnpackULONG_4202020_Permute));
      __m128i x0 = _mm_srli_epi32(d, 4);
      __m128 df = _mm_shuffle_ps(_mm_castsi128_ps(d), _mm_castsi128_ps(x0),
                                 _MM_SHUFFLE(3, 2, 1, 0));
      df = _mm_shuffle_ps(df, df, _MM_SHUFFLE(3, 1, 2, 0));
      return UnpackTail(_mm_castps_si128(df), 12, XMM3331,
                        XMMUnpackULONG_4202020_Overflow);
    }
    default:
      return src;
  }
}

// ---- OPCODE_PACK (Xbox 360 formats)
W3_TARGET __m128i xps360_way3_pack(__m128i src, uint32_t mode) {
  __m128 s = _mm_castsi128_ps(src);
  switch (mode) {
    case 0: {  // D3DCOLOR: max before min (NaN -> 0)
      __m128 d = _mm_max_ps(s, CF(XMM3333));
      d = _mm_min_ps(d, CF(XMMPackD3DCOLORSat));
      return _mm_shuffle_epi8(_mm_castps_si128(d), C(XMMPackD3DCOLOR));
    }
    case 1: {  // FLOAT16_2 (Edge's EmulateFLOAT16_2)
      alignas(16) float a[4];
      alignas(16) uint16_t b[8];
      _mm_store_ps(a, s);
      std::memset(b, 0, sizeof(b));
      for (int k = 0; k < 2; k++) b[7 - k] = xe::float_to_xenos_half(a[k]);
      return _mm_load_si128(reinterpret_cast<const __m128i*>(b));
    }
    case 2:    // SHORT_4
    case 4: {  // SHORT_2
      __m128 d = _mm_max_ps(s, CF(XMMPackSHORT_Min));
      d = _mm_min_ps(d, CF(XMMPackSHORT_Max));
      return _mm_shuffle_epi8(_mm_castps_si128(d),
                              C(mode == 2 ? XMMPackSHORT_4 : XMMPackSHORT_2));
    }
    case 3:  // FLOAT16_4
      return F16Pack(src, XMMPackFLOAT16_4);
    case 5: {  // UINT_2101010
      __m128 d = _mm_max_ps(s, CF(XMMPackUINT_2101010_MinUnpacked));
      d = _mm_min_ps(d, CF(XMMPackUINT_2101010_MaxUnpacked));
      __m128i di = _mm_and_si128(_mm_castps_si128(d), C(XMMPackUINT_2101010_MaskUnpacked));
      di = _mm_sllv_epi32(di, C(XMMPackUINT_2101010_Shift));
      __m128 f = _mm_castsi128_ps(di);
      f = _mm_or_ps(f, _mm_shuffle_ps(f, f, _MM_SHUFFLE(2, 3, 0, 1)));
      f = _mm_or_ps(f, _mm_shuffle_ps(f, f, _MM_SHUFFLE(1, 0, 3, 2)));
      return _mm_castps_si128(f);
    }
    case 6: {  // ULONG_4202020
      __m128 d = _mm_max_ps(s, CF(XMMPackULONG_4202020_MinUnpacked));
      d = _mm_min_ps(d, CF(XMMPackULONG_4202020_MaxUnpacked));
      __m128i di = _mm_and_si128(_mm_castps_si128(d), C(XMMPackULONG_4202020_MaskUnpacked));
      __m128i x0 = _mm_slli_epi32(di, 4);
      di = _mm_shuffle_epi8(di, C(XMMPackULONG_4202020_PermuteXZ));
      x0 = _mm_shuffle_epi8(x0, C(XMMPackULONG_4202020_PermuteYW));
      return _mm_or_si128(di, x0);
    }
    default:
      return src;
  }
}

// ---- OPCODE_POW2 / OPCODE_LOG2 (vector estimates)
W3_TARGET __m128 xps360_way3_pow2(__m128 src) {
  __m128 x0 = _mm_round_ps(src, 1);  // floor
  __m128 x1 = _mm_sub_ps(src, x0);   // frac
  __m128 x2 = GridSnap(EstPoly(x1, XMMExp2Poly, 6));
  __m128i n = _mm_cvtps_epi32(x0);
  n = _mm_slli_epi32(n, 23);
  n = _mm_add_epi32(n, C(XMMOne));  // (127 + n) << 23
  x2 = _mm_mul_ps(x2, _mm_castsi128_ps(n));
  x2 = Blend(x2, CF(XMMFloatInf), _mm_cmp_ps(src, CF(XMMExp2Max), _CMP_GE_OS));
  x2 = Blend(x2, CF(XMMZero), _mm_cmp_ps(src, CF(XMMExp2Min), _CMP_LT_OS));
  __m128 nan = _mm_cmp_ps(src, src, _CMP_UNORD_Q);
  return Blend(x2, _mm_or_ps(src, CF(XMMQuietBit)), nan);
}
W3_TARGET __m128 xps360_way3_log2(__m128 src) {
  __m128i si = _mm_castps_si128(src);
  __m128i e = _mm_sub_epi32(_mm_srli_epi32(si, 23), C(XMMInt127));
  __m128 x0 = _mm_cvtepi32_ps(e);
  __m128 x1 = _mm_and_ps(src, CF(XMMMantissaMask));
  x1 = _mm_or_ps(x1, CF(XMMOne));
  x1 = _mm_sub_ps(x1, CF(XMMOne));
  __m128 x2 = EstPoly(x1, XMMLog2Poly, 7);
  x2 = _mm_add_ps(x2, x0);
  x2 = GridSnap(x2);
  x2 = Blend(x2, CF(XMMFloatInf), _mm_cmp_ps(src, CF(XMMFloatInf), _CMP_EQ_OQ));
  x2 = Blend(x2, CF(XMMQNaN), _mm_castsi128_ps(_mm_srai_epi32(si, 31)));
  __m128i zexp = _mm_cmpeq_epi32(_mm_and_si128(si, C(XMMFloatInf)), C(XMMZero));
  x2 = Blend(x2, CF(XMMFloatNegInf), _mm_castsi128_ps(zexp));
  __m128 nan = _mm_cmp_ps(src, src, _CMP_UNORD_Q);
  return Blend(x2, _mm_or_ps(src, CF(XMMQuietBit)), nan);
}

// ---- lvlx / lvrx / stvlx / stvrx. |block| = host address of the aligned
// 16-byte block, |off| = guest address & 15. Memory is guest byte order.
W3_TARGET __m128i xps360_way3_lvl(const uint8_t* block, uint32_t off) {
  alignas(16) uint8_t host[16] = {0};
  for (uint32_t j = 0; j + off < 16; ++j) host[j ^ 3] = block[off + j];
  return _mm_load_si128(reinterpret_cast<const __m128i*>(host));
}
W3_TARGET __m128i xps360_way3_lvr(const uint8_t* block, uint32_t off) {
  alignas(16) uint8_t host[16] = {0};
  if (off) {
    for (uint32_t j = 16 - off; j < 16; ++j) host[j ^ 3] = block[j - (16 - off)];
  }
  return _mm_load_si128(reinterpret_cast<const __m128i*>(host));
}
W3_TARGET void xps360_way3_stvl(uint8_t* block, uint32_t off, __m128i v) {
  alignas(16) uint8_t host[16];
  _mm_store_si128(reinterpret_cast<__m128i*>(host), v);
  for (uint32_t j = 0; j + off < 16; ++j) block[off + j] = host[j ^ 3];
}
W3_TARGET void xps360_way3_stvr(uint8_t* block, uint32_t off, __m128i v) {
  if (!off) return;
  alignas(16) uint8_t host[16];
  _mm_store_si128(reinterpret_cast<__m128i*>(host), v);
  for (uint32_t j = 16 - off; j < 16; ++j) block[j - (16 - off)] = host[j ^ 3];
}

// ---- MMIO: the range's own callbacks (looked up by address each time:
// cached code can't hold this run's heap pointers), values byte-swapped.
uint32_t xps360_way3_load_mmio(void* ctx, uint32_t address) {
  auto* c = static_cast<xe::cpu::ppc::PPCContext*>(ctx);
  xe::cpu::MMIORange* range = c->processor->memory()->LookupVirtualMappedRange(address);
  if (!range) return 0;
  return xe::byte_swap(range->read(ctx, range->callback_context, address));
}
void xps360_way3_store_mmio(void* ctx, uint32_t address, uint32_t value) {
  auto* c = static_cast<xe::cpu::ppc::PPCContext*>(ctx);
  xe::cpu::MMIORange* range = c->processor->memory()->LookupVirtualMappedRange(address);
  if (range) range->write(ctx, range->callback_context, address, xe::byte_swap(value));
}

// ---- TRAP (X64Emitter::Trap)
void xps360_way3_trap(void* ctx, uint32_t type) {
  switch (type) {
    case 20:
    case 26:
      xe::cpu::backend::TrapDebugPrint(ctx);
      break;
    case 0:
    case 22:
      XELOGE("tw/td forced trap hit! This should be a crash!");
      break;
    case 25:
      break;
    default:
      XELOGW("Unknown trap type {}", type);
      __builtin_trap();
  }
}

}  // extern "C"
