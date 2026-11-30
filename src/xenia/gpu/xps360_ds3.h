/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 ds3 (2026-11-22): draw-speed step 3 (DRAW-SPEED-PLAN.md). ALL OFF.  *
 *                                                                            *
 * A1 ps5_pm4_reg_class      type-0 register writes through a class table    *
 *                           (one switch a dword, the dirty bits once a packet)*
 * A2 ps5_pm4_fast_ib        one tight dispatch loop per indirect buffer, no  *
 *                           whole-IB prefetch (ps5_pm4_ib_prefetch bytes)    *
 * A3 ps5_imload_page_memo   IM_LOAD memo on the ucode pages' write           *
 *                           generation (no memcmp); IM_LOAD_IMMEDIATE memo on *
 *                           (size, first + last 8 dwords) + memcmp           *
 * A4 ps5_pm4_draw_fast      DRAW_INDX / DRAW_INDX_2 parsed from the IB words *
 *                           (inside A2's loop)                               *
 * B1 ps5_tb_cache_fine      TB cache with per-texture generations + a       *
 *                           texture-set generation, 16 slots (+ ps5_tb_verify)*
 * B2 ps5_ds_bind_skip       pipeline / layout bind block skipped on a DS     *
 *                           pipeline memo hit with both already bound        *
 * C1 ps5_sampler_word_memo  per fetch slot sampler memo on the fetch words   *
 *                           that feed the sampler (addresses as "zero or not")*
 * ps5_ds3 = true turns all seven on. ps5_ds3_meter: the "XPS360 ds3:" line   *
 * every 300 swaps (also written while ps5_gpt_meter is on).                  *
 *                                                                            *
 * The pure parts (A1 classes + apply, C1 key, the A3 tables) are host-tested *
 * (K:\hydroid-work\tmp\ds3\test, XPS360_DS3_HOST_TEST).                       *
 ******************************************************************************
 */

#ifndef XENIA_GPU_XPS360_DS3_H_
#define XENIA_GPU_XPS360_DS3_H_

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifndef XPS360_DS3_HOST_TEST
#include "third_party/fmt/include/fmt/format.h"
#include "xenia/base/clock.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"

DECLARE_bool(ps5_ds3);
DECLARE_bool(ps5_ds3_meter);
DECLARE_bool(ps5_pm4_reg_class);
DECLARE_uint32(ps5_pm4_reg_class_verify);
DECLARE_bool(ps5_pm4_fast_ib);
DECLARE_uint32(ps5_pm4_ib_prefetch);
DECLARE_bool(ps5_imload_page_memo);
DECLARE_uint32(ps5_imload_page_memo_verify);
DECLARE_bool(ps5_pm4_draw_fast);
DECLARE_bool(ps5_tb_cache_fine);
DECLARE_uint32(ps5_tb_verify);
DECLARE_bool(ps5_ds_bind_skip);
DECLARE_bool(ps5_sampler_word_memo);
DECLARE_uint32(ps5_sampler_word_memo_verify);
DECLARE_bool(ps5_gpt_meter);
DECLARE_bool(ps5_gpn_census);  // XPS360 rpl: holds A1 / A2 / A4 off
DECLARE_bool(ps5_rpl_tile);
DECLARE_bool(ps5_rpl_frame);
#endif

namespace xe {
namespace gpu {
namespace xps360_ds3 {

// ---- effective switches (GPU thread; refreshed at every guest swap) --------
struct Flags {
  bool a1 = false, a2 = false, a3 = false, a4 = false;
  bool b1 = false, b2 = false, c1 = false, meter = false;
  uint32_t a1_verify = 0, a3_verify = 0, b1_verify = 0, c1_verify = 0;
  uint32_t ib_prefetch = 0;
};
inline Flags f;

// ---- counters (GPU thread unless atomic) -----------------------------------
struct Counters {
  uint64_t a1_packets = 0, a1_dwords = 0, a1_special = 0, a1_old = 0;
  uint64_t a1_verified = 0, a1_bad = 0;
  uint64_t a2_ibs = 0, a2_fast = 0, a2_slow = 0;
  uint64_t a3_hits = 0, a3_misses = 0, a3_moved = 0, a3_armed = 0,
           a3_not_armed = 0, a3_noisy = 0, a3_verified = 0, a3_bad = 0;
  uint64_t a3i_hits = 0, a3i_misses = 0;
  uint64_t a4_draws = 0, a4_fallback = 0;
  uint64_t b1_hits = 0, b1_misses = 0, b1_tex_miss = 0, b1_verified = 0,
           b1_bad = 0, b1_stale = 0;
  uint64_t b2_skips = 0, b2_full = 0;
  uint64_t c1_hits = 0, c1_hits_sub = 0, c1_misses = 0, c1_verified = 0,
           c1_bad = 0;
};
inline Counters g;
inline std::atomic<uint64_t> g_page_bumps{0};   // A3 page generations moved
inline std::atomic<uint64_t> g_tex_moves{0};    // B1 per-texture moves
inline std::atomic<uint64_t> g_set_moves{0};    // B1 texture-set moves
inline uint32_t g_bad_logs = 0;                 // verify mismatch lines left

// ============================================================================
// A1: type-0 register class table.
// ============================================================================
enum RegClass : uint8_t {
  kStore = 0,   // register past the constants: the store is the only effect
  kPlain,       // state register (< float constants): store + 2y / DS gen
  kSysConst,    // VGT index / tessellation / clip: + system constants dirty
  kSpecial,     // scratch, COHER_STATUS_HOST, DC_LUT: the full WriteRegister
  kFloat,       // float constants: + the float map test
  kFetch,       // fetch constants: + fetch dirty, slot, texture cache note
  kBoolLoop,    // bool / loop constants: + bool / loop buffer dirty
};
constexpr uint32_t kRegs = 0x5003;  // RegisterFile::kRegisterCount

struct RegIdx {
  uint32_t scratch0, coher_status_host, dc_lut_rw_index, dc_lut_30_color;
  uint32_t float0, float_last, fetch0, fetch_last, bool0, loop_last;
  uint32_t vgt_max, vgt_min, vgt_indx_offset, vgt_dma_size, hos_max, hos_min;
  uint32_t ucp0, ucp_last, clip_cntl;
};

// The same order of tests as VulkanCommandProcessor::WriteRegister +
// CommandProcessor::WriteRegister.
inline void BuildClasses(uint8_t* cls, const RegIdx& r) {
  for (uint32_t i = 0; i < kRegs; ++i) {
    uint8_t c = kStore;
    if (i < r.float0) {
      const bool special =
          (i - r.scratch0 < 8) || i == r.coher_status_host ||
          (i - r.dc_lut_rw_index) <= (r.dc_lut_30_color - r.dc_lut_rw_index);
      const bool sys = i == r.vgt_max || i == r.vgt_min ||
                       i == r.vgt_indx_offset || i == r.vgt_dma_size ||
                       i == r.hos_max || i == r.hos_min ||
                       (i >= r.ucp0 && i <= r.ucp_last) || i == r.clip_cntl;
      c = special ? kSpecial : (sys ? kSysConst : kPlain);
    } else if (i <= r.float_last) {
      c = kFloat;
    } else if (i >= r.fetch0 && i <= r.fetch_last) {
      c = kFetch;
    } else if (i >= r.bool0 && i <= r.loop_last) {
      c = kBoolLoop;
    }
    cls[i] = c;
  }
}

// Constant-buffer bits (SpirvShaderTranslator::kConstantBuffer*).
struct CbBits {
  uint32_t float_vertex, float_pixel, bool_loop, fetch, system;
};

// What one packet changed besides the register file, applied by the caller
// once (or before a kSpecial write, which goes the full path).
struct A1State {
  uint32_t* values = nullptr;
  bool frame_open = false;
  const uint64_t* fmap_vertex = nullptr;  // current_float_constant_map_vertex_
  const uint64_t* fmap_pixel = nullptr;   // current_float_constant_map_pixel_
  // outputs
  uint32_t cb_clear = 0;     // bits to clear in current_constant_buffers_up_to_date_
  bool state = false;        // a kPlain / kSysConst dword changed (2y + DS gen)
  bool fetch = false;        // a fetch dword changed (3e + DS fetch gen)
  uint32_t slots = 0;        // changed fetch slots (4g + texture cache notes)
  uint64_t reg_fast = 0;     // 4g same-value plain skips (stats)
  // XPS360 dp: the Draw Plan decisions the changed registers move
  // (xps360_dp.h kMask; null = none) + the census bitset (null = off).
  const uint8_t* dp_mask = nullptr;
  uint64_t* census = nullptr;
  uint32_t dp = 0;
  void ClearOut() {
    cb_clear = 0;
    state = fetch = false;
    slots = 0;
    dp = 0;
  }
};

inline uint32_t Bswap(uint32_t v) { return __builtin_bswap32(v); }

// Applies n dwords (guest byte order) at base. special(index, value) is called
// for kSpecial registers and indices past the register file, after the caller
// flushed the outputs gathered so far. Returns the number of special calls.
template <bool kGuestOrder, class Special>
inline uint32_t A1Apply(const uint8_t* cls, const uint32_t* src, uint32_t base,
                        uint32_t n, A1State& s, const CbBits& cb,
                        Special&& special) {
  uint32_t* const values = s.values;
  uint32_t specials = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t v = kGuestOrder ? Bswap(src[i]) : src[i];
    const uint32_t index = base + i;
    if (index >= kRegs) {
      ++specials;
      special(index, v);
      continue;
    }
    const uint8_t c = cls[index];
    if (c == kSpecial) {
      ++specials;
      special(index, v);
      continue;
    }
    const uint32_t old = values[index];
    if (old == v) {
      if (c == kPlain || c == kSysConst) {
        ++s.reg_fast;
      }
      continue;  // kStore: the store would change nothing either
    }
    values[index] = v;
    switch (c) {
      case kPlain:
        s.state = true;
        if (s.dp_mask) {  // XPS360 dp versions
          s.dp |= s.dp_mask[index];
          if (s.census) s.census[index >> 6] |= uint64_t(1) << (index & 63);
        }
        break;
      case kSysConst:
        s.state = true;
        s.cb_clear |= UINT32_C(1) << cb.system;
        if (s.dp_mask) {  // XPS360 dp versions
          s.dp |= s.dp_mask[index];
          if (s.census) s.census[index >> 6] |= uint64_t(1) << (index & 63);
        }
        break;
      case kFloat:
        if (s.frame_open) {
          uint32_t k = (index - 0x4000u) >> 2;
          if (k >= 256) {
            k -= 256;
            if (s.fmap_pixel[k >> 6] & (uint64_t(1) << (k & 63))) {
              s.cb_clear |= UINT32_C(1) << cb.float_pixel;
            }
          } else if (s.fmap_vertex[k >> 6] & (uint64_t(1) << (k & 63))) {
            s.cb_clear |= UINT32_C(1) << cb.float_vertex;
          }
        }
        break;
      case kFetch:
        s.fetch = true;
        s.slots |= UINT32_C(1) << ((index - 0x4800u) / 6);
        s.cb_clear |= UINT32_C(1) << cb.fetch;
        break;
      case kBoolLoop:
        s.cb_clear |= UINT32_C(1) << cb.bool_loop;
        break;
      default:  // kStore
        break;
    }
  }
  return specials;
}

// ============================================================================
// A3: IM_LOAD memo on the ucode pages' write generation.
// ============================================================================
constexpr uint32_t kPages = 0x20000;  // 512 MB / 4 KB
inline std::unique_ptr<std::atomic<uint32_t>[]> page_gen;
// Pages this memo armed a write watch on (set before the arm, cleared when an
// invalidation reports them). A fault elsewhere must not unwatch them
// silently: the memory code unwatches up to 4 MB around a fault, limited by
// what every invalidation callback returns (UnwatchRange below).
inline std::unique_ptr<std::atomic<uint64_t>[]> page_armed;
inline void EnsurePages() {
  if (!page_gen) {
    page_gen.reset(new std::atomic<uint32_t>[kPages]);
    for (uint32_t i = 0; i < kPages; ++i) {
      page_gen[i].store(0, std::memory_order_relaxed);
    }
    page_armed.reset(new std::atomic<uint64_t>[kPages / 64]);
    for (uint32_t i = 0; i < kPages / 64; ++i) {
      page_armed[i].store(0, std::memory_order_relaxed);
    }
  }
}
inline void MarkArmed(uint32_t page0, uint32_t npages) {
  for (uint32_t p = page0; p < page0 + npages && p < kPages; ++p) {
    page_armed[p >> 6].fetch_or(uint64_t(1) << (p & 63),
                                std::memory_order_seq_cst);
  }
}
inline bool PageArmed(uint32_t p) {
  return (page_armed[p >> 6].load(std::memory_order_seq_cst) >> (p & 63)) & 1;
}
// Any thread (the CPU write fault / the GPU write note).
inline void BumpPages(uint32_t physical, uint32_t length) {
  std::atomic<uint32_t>* const t = page_gen.get();
  if (!t || !length) return;
  physical &= 0x1FFFFFFF;
  const uint64_t end = std::min<uint64_t>(uint64_t(physical) + length,
                                          uint64_t(0x20000000));
  if (end <= physical) return;
  const uint32_t first = physical >> 12;
  const uint32_t last = uint32_t((end - 1) >> 12);
  for (uint32_t p = first; p <= last; ++p) {
    t[p].fetch_add(1, std::memory_order_acq_rel);
  }
  g_page_bumps.fetch_add(last - first + 1, std::memory_order_relaxed);
}
// The invalidation callback (fault thread, global lock held): the reported
// pages moved (and are no longer watched); the range that may be unwatched
// with them stops before the nearest other page this memo armed (searched up
// to 4 MB each way, the memory code's own limit).
inline std::pair<uint32_t, uint32_t> Invalidated(uint32_t physical,
                                                 uint32_t length) {
  if (!page_gen || !length || physical >= 0x20000000u) {
    return std::make_pair(uint32_t(0), UINT32_MAX);
  }
  BumpPages(physical, length);
  const uint64_t end = std::min<uint64_t>(uint64_t(physical) + length,
                                          uint64_t(0x20000000));
  const uint32_t first = physical >> 12;
  const uint32_t last = uint32_t((end - 1) >> 12);
  for (uint32_t p = first; p <= last; ++p) {
    page_armed[p >> 6].fetch_and(~(uint64_t(1) << (p & 63)),
                                 std::memory_order_seq_cst);
  }
  constexpr uint32_t kReach = 1024;  // 4 MB of 4 KB pages
  uint32_t lo = first, hi = last;
  while (lo > 0 && first - lo < kReach && !PageArmed(lo - 1)) --lo;
  while (hi + 1 < kPages && hi - last < kReach && !PageArmed(hi + 1)) ++hi;
  return std::make_pair(lo << 12, (hi - lo + 1) << 12);
}

constexpr uint32_t kImSlots = 1024;
constexpr uint32_t kImMaxPages = 4;
struct ImEntry {
  const uint32_t* host = nullptr;
  uint32_t dwords = 0, type = 0;
  uint32_t page0 = 0, npages = 0;
  uint32_t gens[kImMaxPages] = {};
  void* shader = nullptr;
  uint32_t arms = 0;           // arms in this window (noisy pages)
  std::vector<uint32_t> bytes;  // for ps5_imload_page_memo_verify only
};
inline ImEntry im[kImSlots];
inline uint32_t ImSlotOf(const uint32_t* host, uint32_t dwords) {
  const uint64_t p = reinterpret_cast<uintptr_t>(host);
  return uint32_t((p >> 2) ^ (p >> 12) ^ (p >> 22) ^ dwords) & (kImSlots - 1);
}
// physical / page span of a ucode load; false if it can't be page-memoized.
inline bool ImSpan(uint32_t physical, uint32_t dwords, uint32_t& page0,
                   uint32_t& npages) {
  if (!dwords || dwords > 0x4000 || physical >= 0x20000000u ||
      uint64_t(physical) + uint64_t(dwords) * 4 > 0x20000000ull) {
    return false;
  }
  page0 = physical >> 12;
  npages = ((physical + dwords * 4 - 1) >> 12) - page0 + 1;
  return npages <= kImMaxPages;
}
inline void ImSnapshot(uint32_t page0, uint32_t npages, uint32_t* gens) {
  for (uint32_t i = 0; i < npages; ++i) {
    gens[i] = page_gen[page0 + i].load(std::memory_order_acquire);
  }
}
inline void* ImFind(uint32_t type, const uint32_t* host, uint32_t dwords) {
  if (!page_gen) return nullptr;
  ImEntry& e = im[ImSlotOf(host, dwords)];
  if (!e.shader || e.host != host || e.dwords != dwords || e.type != type) {
    return nullptr;
  }
  for (uint32_t i = 0; i < e.npages; ++i) {
    if (page_gen[e.page0 + i].load(std::memory_order_acquire) != e.gens[i]) {
      ++g.a3_moved;
      e.shader = nullptr;
      return nullptr;
    }
  }
  return e.shader;
}
inline void ImReset() {
  for (ImEntry& e : im) {
    e.shader = nullptr;
    e.host = nullptr;
    e.arms = 0;
    e.bytes.clear();
  }
}
inline void ImWindowReset() {
  for (ImEntry& e : im) e.arms = 0;
}

// IM_LOAD_IMMEDIATE (ucode in the command buffer): keyed by size, type and
// the first / last 8 dwords; a key hit is confirmed with a full compare.
constexpr uint32_t kImmSlots = 512;
struct ImmEntry {
  uint32_t dwords = 0, type = 0;
  void* shader = nullptr;
  std::vector<uint32_t> bytes;
};
inline ImmEntry imm[kImmSlots];
inline uint32_t ImmSlotOf(uint32_t type, const uint32_t* p, uint32_t dwords) {
  uint64_t h = uint64_t(dwords) * 0x9E3779B97F4A7C15ull + type;
  const uint32_t k = std::min<uint32_t>(dwords, 8);
  for (uint32_t i = 0; i < k; ++i) {
    h = (h ^ p[i]) * 0xFF51AFD7ED558CCDull;
    h = (h ^ p[dwords - 1 - i]) * 0xC4CEB9FE1A85EC53ull;
  }
  h ^= h >> 33;
  return uint32_t(h) & (kImmSlots - 1);
}
inline void* ImmFind(uint32_t type, const uint32_t* p, uint32_t dwords) {
  if (!dwords || dwords > 0x4000) return nullptr;
  const ImmEntry& e = imm[ImmSlotOf(type, p, dwords)];
  if (e.shader && e.dwords == dwords && e.type == type &&
      !std::memcmp(e.bytes.data(), p, size_t(dwords) * 4)) {
    return e.shader;
  }
  return nullptr;
}
inline void ImmStore(uint32_t type, const uint32_t* p, uint32_t dwords,
                     void* shader) {
  if (!shader || !dwords || dwords > 0x4000) return;
  ImmEntry& e = imm[ImmSlotOf(type, p, dwords)];
  e.dwords = dwords;
  e.type = type;
  e.shader = shader;
  e.bytes.assign(p, p + dwords);
}
inline void ImmReset() {
  for (ImmEntry& e : imm) {
    e.shader = nullptr;
    e.bytes.clear();
  }
}

// ============================================================================
// C1: the fetch words a sampler is a function of.
// ============================================================================
// GetSamplerParameters reads every field of the fetch constant except the
// texture addresses, of which only "base page zero or not" and "mip page
// zero or not" matter (GetSubresourcesFromFetchConstant: mip levels;
// BindingInfoFromFetchConstant: "no data" validity). base_address is dword_1
// bits 12-31 (page = bits 12-28), mip_address dword_5 bits 12-31.
inline void SamplerKeyWords(const uint32_t* w, uint32_t* key) {
  key[0] = w[0];
  key[1] = (w[1] & 0xFFFu) | ((w[1] & 0x1FFFF000u) ? 0x1000u : 0u);
  key[2] = w[2];
  key[3] = w[3];
  key[4] = w[4];
  key[5] = (w[5] & 0xFFFu) | ((w[5] & 0x1FFFF000u) ? 0x1000u : 0u);
}
constexpr uint32_t kC1Ways = 4;
struct C1Entry {
  uint32_t key[6];
  uint32_t binding_bits;  // 0 = empty
  uint32_t parameters;
  uint64_t sampler;  // VkSampler handle
  uint64_t submission;
};
struct C1Slot {
  C1Entry e[kC1Ways];
  uint32_t next;
};

// ============================================================================
// The switches and the line.
// ============================================================================
#ifndef XPS360_DS3_HOST_TEST
inline void Refresh() {
  const bool all = cvars::ps5_ds3;
  f.a1 = all || cvars::ps5_pm4_reg_class;
  f.a2 = all || cvars::ps5_pm4_fast_ib;
  f.a3 = all || cvars::ps5_imload_page_memo;
  f.a4 = all || cvars::ps5_pm4_draw_fast;
  f.b1 = all || cvars::ps5_tb_cache_fine;
  f.b2 = all || cvars::ps5_ds_bind_skip;
  f.c1 = all || cvars::ps5_sampler_word_memo;
  f.meter = cvars::ps5_ds3_meter || cvars::ps5_gpt_meter;
  f.a1_verify = cvars::ps5_pm4_reg_class_verify;
  f.a3_verify = cvars::ps5_imload_page_memo_verify;
  f.b1_verify = cvars::ps5_tb_verify;
  f.c1_verify = cvars::ps5_sampler_word_memo_verify;
  f.ib_prefetch = cvars::ps5_pm4_ib_prefetch;
  // XPS360 rpl: the census / replay state hash follows every changed register
  // through WriteRegister; A1 stores in place and A2 / A4 skip the IB hooks.
  if (cvars::ps5_gpn_census || cvars::ps5_rpl_tile || cvars::ps5_rpl_frame) {
    f.a1 = false;
    f.a2 = false;
    f.a4 = false;
  }
}

// Every guest swap (GPU thread).
inline void OnSwap() {
  static uint64_t frames = 0, window = 0;
  static bool logged = false;
  const Flags before = f;
  Refresh();
  if (!logged || before.a1 != f.a1 || before.a2 != f.a2 || before.a3 != f.a3 ||
      before.a4 != f.a4 || before.b1 != f.b1 || before.b2 != f.b2 ||
      before.c1 != f.c1) {
    logged = true;
    XELOGI(
        "XPS360 ds3: A1 type-0 class table {} (ps5_pm4_reg_class, verify 1 in "
        "{}), A2 fast IB loop {} (ps5_pm4_fast_ib, prefetch {} bytes), A3 "
        "IM_LOAD page memo {} (ps5_imload_page_memo, verify 1 in {}), A4 "
        "DRAW_INDX fast {} (ps5_pm4_draw_fast, inside A2), B1 TB per-texture "
        "generations {} (ps5_tb_cache_fine, needs ps5_tb_cache; verify 1 in "
        "{}), B2 bind skip {} (ps5_ds_bind_skip, needs ps5_draw_memo), C1 "
        "sampler word memo {} (ps5_sampler_word_memo, verify 1 in {}); "
        "umbrella ps5_ds3 {}",
        f.a1 ? "ON" : "off", f.a1_verify, f.a2 ? "ON" : "off", f.ib_prefetch,
        f.a3 ? "ON" : "off", f.a3_verify, f.a4 ? "ON" : "off",
        f.b1 ? "ON" : "off", f.b1_verify, f.b2 ? "ON" : "off",
        f.c1 ? "ON" : "off", f.c1_verify, cvars::ps5_ds3 ? "ON" : "off");
  }
  if (++window >= 600) {  // A3 noisy-page window
    window = 0;
    ImWindowReset();
  }
  if (!f.meter) {
    frames = 0;
    g = Counters();
    return;
  }
  if (++frames < 300) return;
  const double nf = double(frames);
  auto pf = [&](uint64_t v) { return double(v) / nf; };
  auto pct = [](uint64_t a, uint64_t b) {
    return (a + b) ? 100.0 * double(a) / double(a + b) : 0.0;
  };
  XELOGI(
      "XPS360 ds3: per frame over {} swaps | A1 type-0 packets {:.0f} "
      "(dwords {:.0f}, special {:.1f}, old path {:.0f}), verified {} bad {} | "
      "A2 IBs {:.1f}, packets fast {:.0f} / old {:.0f} | A3 IM_LOAD page memo "
      "hits {:.0f} misses {:.0f} ({:.1f}%), pages moved {:.1f}, armed {:.1f}, "
      "not armed {:.1f}, noisy {:.1f}, page moves {:.0f}/f, verified {} bad "
      "{}; IM_LOAD_IMM memo hits {:.0f} misses {:.0f} | A4 draws {:.0f}, "
      "fallback {:.1f} | B1 hits {:.0f} misses {:.0f} ({:.1f}%), texture-gen "
      "misses {:.1f}, texture moves {:.0f}/f, set moves {:.1f}/f, verified {} "
      "bad {} stale {} | B2 bind block skipped {:.0f} / full {:.0f} | C1 "
      "sampler hits {:.0f} (same submission {:.0f}) misses {:.0f} ({:.1f}%), "
      "verified {} bad {}",
      frames, pf(g.a1_packets), pf(g.a1_dwords), pf(g.a1_special),
      pf(g.a1_old), g.a1_verified, g.a1_bad, pf(g.a2_ibs), pf(g.a2_fast),
      pf(g.a2_slow), pf(g.a3_hits), pf(g.a3_misses),
      pct(g.a3_hits, g.a3_misses), pf(g.a3_moved), pf(g.a3_armed),
      pf(g.a3_not_armed), pf(g.a3_noisy),
      pf(g_page_bumps.exchange(0, std::memory_order_relaxed)), g.a3_verified,
      g.a3_bad, pf(g.a3i_hits), pf(g.a3i_misses), pf(g.a4_draws),
      pf(g.a4_fallback), pf(g.b1_hits), pf(g.b1_misses),
      pct(g.b1_hits, g.b1_misses), pf(g.b1_tex_miss),
      pf(g_tex_moves.exchange(0, std::memory_order_relaxed)),
      pf(g_set_moves.exchange(0, std::memory_order_relaxed)), g.b1_verified,
      g.b1_bad, g.b1_stale, pf(g.b2_skips), pf(g.b2_full), pf(g.c1_hits),
      pf(g.c1_hits_sub), pf(g.c1_misses), pct(g.c1_hits, g.c1_misses),
      g.c1_verified, g.c1_bad);
  g = Counters();
  frames = 0;
}
#endif

}  // namespace xps360_ds3
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_XPS360_DS3_H_
