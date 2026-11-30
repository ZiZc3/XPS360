// XPS360 rpl (2026-11-22): GPU-COMMANDS-NATIVE.md R0 census meter + R2 / R1
// slot replay of the draw translation decisions. ALL OFF by default.
//
// R0 ps5_gpn_census: one line every 300 swaps, "XPS360 gpn census: per frame
//   over N swaps | key=value ..." (read by K:/hydroid-work/tmp/gpn/
//   census_read.py): byte-identical indirect buffers per frame (XXH3 of each
//   IB at its first execution in the frame against the last frame), IB
//   re-runs in the same frame, predicated-tiling passes (bin select changes
//   between draws), draws from IBs vs the ring, constant sources, D3D
//   draw-shape share, and how many re-run / next-frame draws find the SAME
//   full render state as the draw at the same IB position before (= what R2 /
//   R1 can serve).
//
// R2 ps5_rpl_tile / R1 ps5_rpl_frame: a draw is identified by (IB pointer, IB
//   length, draw-packet ordinal inside that IB execution). Its translation
//   decisions (DS memo: shader modifications and the pipeline) are kept in a
//   slot with a 128-bit hash of the whole render state (registers 0x2000 -
//   0x3FFF without the tile / resolve / draw-packet registers) taken when they
//   were computed. When the same IB position draws again - a later
//   predicated-tiling band in the same frame (R2) or the next frame (R1) - and
//   the state hash and every non-register input (shaders, translations,
//   primitive processing, depth / colour mask, render pass, flags = the DS key
//   without its generation) are equal, the slot's result is used. The proof is
//   the state itself, not the stream: it holds whatever the bytes, the
//   predicates or the ring did in between.
//   The state hash is a sum of per-register hashes, updated on every CHANGED
//   register write (VulkanCommandProcessor::WriteRegister) and recomputed after
//   a whole register-file restore. Paths that write registers without
//   WriteRegister are held off while rpl runs (ds3 A1 / A2 / A4) or refuse it
//   (A5 rewind, 3i/3j split). Excluded registers (window offset, scissors,
//   copy / clear, VGT_DRAW_INITIATOR / DMA / EVENT written by the draw packet
//   itself) are not read by the memoized functions (GetCurrentStateDescription
//   + its helpers, GuestSpirvShaderCache::Get*ShaderModification); the
//   initiator is in the DS keys.
// Verify ps5_rpl_verify N: one slot hit in N takes the real path instead and
//   compares its result with the slot's, and recomputes the state hash from
//   the register file. A difference blacklists that IB pointer for the launch;
//   two differences turn rpl off for the launch.
//
// Host-tested: K:/hydroid-work/tmp/rpl/test (XPS360_RPL_HOST_TEST).

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>

#ifdef XPS360_RPL_HOST_TEST
#define XXH_INLINE_ALL
#include "xxhash.h"
#else
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/xxhash.h"
DECLARE_bool(ps5_gpn_census);
DECLARE_bool(ps5_rpl_tile);
DECLARE_bool(ps5_rpl_frame);
DECLARE_uint32(ps5_rpl_verify);
DECLARE_uint32(ps5_gpn_census_swaps);
DECLARE_bool(ps5_draw_memo);
DECLARE_bool(ps5_a5_replay);
DECLARE_uint32(ps5_gpu_split);
#endif

namespace xe {
namespace gpu {
namespace xps360_rpl {

constexpr uint32_t kDomFirst = 0x2000;  // render state
constexpr uint32_t kDomEnd = 0x4000;    // float constants start here
constexpr uint32_t kDomN = kDomEnd - kDomFirst;
constexpr uint32_t kSlots = 16384;  // draw positions (direct mapped)
constexpr uint32_t kIbTab = 8192;   // IBs a frame (open addressing)
constexpr uint32_t kSet = 4096;     // distinct-source sets a frame
constexpr uint32_t kStack = 8;
constexpr uint32_t kPassMax = 8;
constexpr uint32_t kBlack = 256;
constexpr uint32_t kModKeyMax = 64;
constexpr uint32_t kPipeKeyMax = 96;
// Not in the state hash (static_assert'ed against the XE_GPU_REG_ names in
// command_processor.cc): PA_SC_SCREEN_SCISSOR_TL/BR, PA_SC_WINDOW_OFFSET,
// PA_SC_WINDOW_SCISSOR_TL/BR, VGT_EVENT_INITIATOR, VGT_DMA_BASE/SIZE,
// VGT_DRAW_INITIATOR (stored by the packets without WriteRegister; the
// initiator is in the DS keys), RB_COPY_CONTROL/DEST_BASE/DEST_PITCH/
// DEST_INFO, RB_DEPTH_CLEAR, RB_COLOR_CLEAR/_LO, RB_COPY_FUNC/REF/MASK/
// SURFACE_SLICE.
constexpr uint32_t kExcluded[] = {0x200E, 0x200F, 0x2080, 0x2081, 0x2082,
                                  0x21F9, 0x21FA, 0x21FB, 0x21FC, 0x2318,
                                  0x2319, 0x231A, 0x231B, 0x231D, 0x231E,
                                  0x231F, 0x2320, 0x2321, 0x2322, 0x2323};
constexpr uint32_t kExcludedN = sizeof(kExcluded) / sizeof(kExcluded[0]);

inline uint64_t Mix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
inline uint64_t MixA(uint32_t r, uint32_t v) {
  return Mix64((uint64_t(r) << 32 | v) ^ 0x5A17C3D2E1F00B13ull);
}
inline uint64_t MixB(uint32_t r, uint32_t v) {
  return Mix64(((uint64_t(v) << 32) | (r * 0x9E3779B1u)) ^ 0xC2B2AE3D27D4EB4Full);
}
inline uint32_t Bswap(uint32_t v) { return __builtin_bswap32(v); }

struct Slot {
  uint32_t ptr, len, ord, used;
  // census: the state at this position's last draw
  uint64_t seen_a, seen_b;
  uint32_t seen_frame, seen_valid;
  // DS shader-modification decision
  uint64_t mod_a, mod_b;
  uint32_t mod_frame, mod_valid, mod_key_n, pad0;
  uint64_t mod_vs, mod_ps;
  uint8_t mod_key[kModKeyMax];
  // DS pipeline decision
  uint64_t pipe_a, pipe_b;
  uint32_t pipe_frame, pipe_valid, pipe_key_n, pad1;
  void* pipe;
  uint8_t pipe_key[kPipeKeyMax];
};

struct IbEnt {
  uint32_t ptr, len;
  uint64_t hash;
  uint32_t frame;  // 0 = empty
  uint8_t cls, pad[3];
};
struct SetEnt {
  uint64_t key;
  uint32_t frame, pad;
};

enum Cls : uint8_t { kNew = 0, kSame = 1, kMoved = 2 };

struct Level {
  uint32_t ptr, len, ord, stamp, entry_n;
  uint8_t cls, rerun, any_rerun, drawn;
};

// Per-window sums (divided by frames in the line).
struct Census {
  uint64_t frames, draws, pred_skip, ib, ib_dw, ib_same, ib_moved, ib_new,
      ib_draws_same, ib_draws_moved, ib_draws_new, ring_draws, ib_rerun,
      rerun_draws, bins, passes, pass_draws[kPassMax], const_t0, const_set,
      const_alu, alu_src, imload, imload_src, imimm, imimm_src, entry_regs,
      entry_ibs, shape, rerun_fcmp, rerun_fsame, frame_fcmp, frame_fsame,
      hash_bytes, full;
};
struct RplCounts {
  uint64_t slot_draws, mod_r2, mod_r1, mod_single, pipe_r2, pipe_r1,
      pipe_single, miss_empty, miss_state, miss_key, miss_mode, miss_notready,
      stores, verified, verify_bad, state_bad;
};

struct State {
  // switches (Refresh)
  bool on = false;      // any hook active
  bool census = false;  // R0 meter
  bool tile = false;    // R2: slots from earlier in this frame
  bool frame = false;   // R1: slots from earlier frames
  bool rpl = false;     // tile || frame, allowed
  bool f_on = false;    // state hash maintained
  bool f_dirty = true;  // recompute before use
  bool off_launch = false;
  bool inited = false;
  bool logged = false;
  uint32_t verify = 0;
  uint32_t swaps_line = 300;
  const char* refused = nullptr;
  // the register file (GPU thread)
  const uint32_t* regs = nullptr;
  uint64_t fa = 0, fb = 0;
  uint64_t incl[kDomN / 64] = {};
  uint32_t frame_no = 2;  // 0 = empty table entry; 1 = never "last frame"
  // tables
  std::unique_ptr<Slot[]> slots;
  std::unique_ptr<IbEnt[]> ibtab[2];
  std::unique_ptr<SetEnt[]> hashset[2];
  std::unique_ptr<SetEnt[]> set_alu, set_im, set_imm;
  std::unique_ptr<uint32_t[]> stamp;  // per domain register: IB execution id
  uint32_t stamp_next = 0;
  uint32_t ib_used = 0;
  // stream position
  uint32_t depth = 0;
  Level lv[kStack + 1];
  uint8_t shape_stage = 0;
  bool shape_broken = false;
  Slot* cur_slot = nullptr;  // the draw being issued (rpl on)
  uint64_t draw_serial = 0;
  // per frame passes
  bool fr_any = false;
  uint64_t fr_last_bin = 0;
  uint32_t fr_pass = 0, fr_bins_n = 0;
  uint64_t fr_bins[16];
  uint32_t fr_pass_draws[kPassMax];
  // verify + blacklist
  uint32_t verify_ctr[2] = {}, mismatches = 0;  // [0] mods, [1] pipeline
  uint32_t black[kBlack];
  uint32_t black_n = 0;
  struct Pending {
    Slot* slot;
    uint64_t serial, vs, ps;
    void* pipe;
    bool mod, pipe_on;
  } pend = {};
  // window
  uint32_t window = 0;
  Census c = {};
  RplCounts r = {};
  void (*log)(const char*) = nullptr;
};
inline State g;

inline void Log(const char* s) {
#ifdef XPS360_RPL_HOST_TEST
  if (g.log) g.log(s);
#else
  XELOGI("{}", s);
#endif
}

inline bool InDom(uint32_t r) {
  const uint32_t i = r - kDomFirst;
  return i < kDomN && ((g.incl[i >> 6] >> (i & 63)) & 1);
}

// excluded: registers the memoized functions do not read and that differ
// between tile passes or are written outside WriteRegister.
inline void Init(const uint32_t* excluded, uint32_t n_excluded) {
  for (auto& w : g.incl) w = ~uint64_t(0);
  for (uint32_t i = 0; i < n_excluded; ++i) {
    const uint32_t d = excluded[i] - kDomFirst;
    if (d < kDomN) g.incl[d >> 6] &= ~(uint64_t(1) << (d & 63));
  }
  if (!g.slots) {
    g.slots.reset(new Slot[kSlots]);
    std::memset(g.slots.get(), 0, sizeof(Slot) * kSlots);
    for (int i = 0; i < 2; ++i) {
      g.ibtab[i].reset(new IbEnt[kIbTab]);
      std::memset(g.ibtab[i].get(), 0, sizeof(IbEnt) * kIbTab);
      g.hashset[i].reset(new SetEnt[kIbTab]);
      std::memset(g.hashset[i].get(), 0, sizeof(SetEnt) * kIbTab);
    }
    for (auto* p : {&g.set_alu, &g.set_im, &g.set_imm}) {
      p->reset(new SetEnt[kSet]);
      std::memset(p->get(), 0, sizeof(SetEnt) * kSet);
    }
    g.stamp.reset(new uint32_t[kDomN]);
    std::memset(g.stamp.get(), 0, sizeof(uint32_t) * kDomN);
  }
  g.inited = true;
  g.f_dirty = true;
}

inline void RecomputeInto(uint64_t& a, uint64_t& b) {
  a = 0;
  b = 0;
  if (!g.regs) return;
  for (uint32_t r = kDomFirst; r < kDomEnd; ++r) {
    if (!InDom(r)) continue;
    a += MixA(r, g.regs[r]);
    b += MixB(r, g.regs[r]);
  }
}
inline void CurF(uint64_t& a, uint64_t& b) {
  if (g.f_dirty) {
    RecomputeInto(g.fa, g.fb);
    g.f_dirty = false;
  }
  a = g.fa;
  b = g.fb;
}
// A changed register write (old != nw), before the store.
inline void NoteChange(uint32_t r, uint32_t old, uint32_t nw) {
  if (!InDom(r)) return;
  g.fa += MixA(r, nw) - MixA(r, old);
  g.fb += MixB(r, nw) - MixB(r, old);
}

inline void ResetSlots() {
  if (!g.slots) return;
  for (uint32_t i = 0; i < kSlots; ++i) {
    g.slots[i].used = 0;
    g.slots[i].mod_valid = 0;
    g.slots[i].pipe_valid = 0;
    g.slots[i].seen_valid = 0;
  }
  g.cur_slot = nullptr;
  g.pend = {};
}

inline bool Blacklisted(uint32_t ptr) {
  for (uint32_t i = 0; i < g.black_n; ++i)
    if (g.black[i] == ptr) return true;
  return false;
}

// ---------------------------------------------------------------- switches
inline void SetFlags(bool census, bool tile, bool frame, uint32_t verify,
                     const char* refused) {
  const bool was_f = g.f_on;
  g.census = census;
  g.refused = refused;
  g.tile = tile;
  g.frame = frame;
  g.rpl = (tile || frame) && !refused && !g.off_launch;
  g.verify = verify;
  g.on = g.census || g.rpl;
  g.f_on = g.on;
  if (g.on && !g.inited) Init(kExcluded, kExcludedN);
  if (g.f_on && !was_f) {
    g.f_dirty = true;  // nothing tracked while off
    g.depth = 0;
    ResetSlots();
  }
  if (!g.rpl) g.cur_slot = nullptr;
}

#ifndef XPS360_RPL_HOST_TEST
inline void Refresh() {
  const char* refused = nullptr;
  if (cvars::ps5_rpl_tile || cvars::ps5_rpl_frame) {
    if (!cvars::ps5_draw_memo) refused = "needs ps5_draw_memo";
    else if (cvars::ps5_a5_replay) refused = "not with ps5_a5_replay";
    else if (cvars::ps5_gpu_split) refused = "not with ps5_gpu_split";
  }
  const bool census = cvars::ps5_gpn_census && !cvars::ps5_a5_replay &&
                      !cvars::ps5_gpu_split;
  g.swaps_line = std::max<uint32_t>(1, cvars::ps5_gpn_census_swaps);
  const bool before_c = g.census, before_t = g.tile, before_f = g.frame;
  SetFlags(census, cvars::ps5_rpl_tile, cvars::ps5_rpl_frame,
           cvars::ps5_rpl_verify, refused);
  if (!g.logged || before_c != g.census || before_t != g.tile ||
      before_f != g.frame) {
    g.logged = true;
    char b[400];
    std::snprintf(
        b, sizeof(b),
        "XPS360 rpl: census %s, tile replay (R2) %s, frame replay (R1) %s, "
        "verify 1 in %u%s%s (ds3 A1/A2/A4 held off while on; state hash over "
        "0x2000-0x3FFF)",
        g.census ? "ON" : "off", g.tile ? "ON" : "off",
        g.frame ? "ON" : "off", g.verify, g.refused ? " - REFUSED: " : "",
        g.refused ? g.refused : "");
    Log(b);
  }
}
#endif

// ------------------------------------------------------------ small sets
inline bool SetAdd(SetEnt* t, uint32_t n, uint64_t key) {
  // true = new this frame
  uint64_t h = Mix64(key);
  for (uint32_t p = 0; p < 16; ++p) {
    SetEnt& e = t[(h + p) & (n - 1)];
    if (e.frame != g.frame_no) {
      e.key = key;
      e.frame = g.frame_no;
      return true;
    }
    if (e.key == key) return false;
  }
  ++g.c.full;
  return false;
}

// ----------------------------------------------------------- the stream
// IB begin: ptr = guest physical, words = host pointer to the IB.
inline void IbBegin(uint32_t ptr, uint32_t count, const void* words,
                    const uint32_t* regs) {
  g.regs = regs;
  if (g.depth >= kStack) {
    ++g.depth;  // too deep: no slots / classes below
    return;
  }
  Level& parent = g.lv[g.depth];
  Level& L = g.lv[++g.depth];
  L.ptr = ptr;
  L.len = count;
  L.ord = 0;
  L.drawn = 0;
  L.entry_n = 0;
  L.stamp = ++g.stamp_next;
  L.rerun = 0;
  L.cls = kNew;
  L.any_rerun = g.depth > 1 ? parent.any_rerun : 0;
  if (!g.census) return;
  ++g.c.ib;
  g.c.ib_dw += count;
  IbEnt* cur = g.ibtab[g.frame_no & 1].get();
  const uint64_t hp = Mix64(ptr);
  for (uint32_t p = 0; p < 32; ++p) {
    IbEnt& e = cur[(hp + p) & (kIbTab - 1)];
    if (e.frame == g.frame_no && e.ptr == ptr && e.len == count) {
      L.rerun = 1;
      L.any_rerun = 1;
      L.cls = e.cls;
      ++g.c.ib_rerun;
      return;
    }
    if (e.frame != g.frame_no) {
      // first execution this frame
      const uint64_t hash = XXH3_64bits(words, size_t(count) * 4);
      g.c.hash_bytes += uint64_t(count) * 4;
      uint8_t cls = kNew;
      const IbEnt* last = g.ibtab[(g.frame_no - 1) & 1].get();
      for (uint32_t q = 0; q < 32; ++q) {
        const IbEnt& o = last[(hp + q) & (kIbTab - 1)];
        if (o.frame != g.frame_no - 1) break;
        if (o.ptr == ptr) {
          if (o.len == count && o.hash == hash) cls = kSame;
          break;
        }
      }
      if (cls == kNew) {
        const SetEnt* hs = g.hashset[(g.frame_no - 1) & 1].get();
        const uint64_t hh = Mix64(hash);
        for (uint32_t q = 0; q < 32; ++q) {
          const SetEnt& o = hs[(hh + q) & (kIbTab - 1)];
          if (o.frame != g.frame_no - 1) break;
          if (o.key == hash) {
            cls = kMoved;
            break;
          }
        }
      }
      e.ptr = ptr;
      e.len = count;
      e.hash = hash;
      e.frame = g.frame_no;
      e.cls = cls;
      L.cls = cls;
      (cls == kSame ? g.c.ib_same : cls == kMoved ? g.c.ib_moved : g.c.ib_new)++;
      SetEnt* hs = g.hashset[g.frame_no & 1].get();
      const uint64_t hh = Mix64(hash);
      for (uint32_t q = 0; q < 32; ++q) {
        SetEnt& o = hs[(hh + q) & (kIbTab - 1)];
        if (o.frame != g.frame_no) {
          o.key = hash;
          o.frame = g.frame_no;
          break;
        }
        if (o.key == hash) break;
      }
      return;
    }
  }
  ++g.c.full;
}

inline void IbEnd() {
  if (g.depth) --g.depth;
}

// Draw-shape stages: 0 start, 1 float constants, 2 shader bind (IM_LOAD /
// IMM / LOAD_ALU), 3 register groups / fetch / bool-loop, 4 BIN_MASK, draw.
inline void Shape(uint8_t s) {
  if (s < g.shape_stage) g.shape_broken = true;
  else g.shape_stage = s;
}

inline void Type0(uint32_t base, uint32_t count, bool one) {
  if (!g.census) return;
  const uint32_t n = one ? 1 : count;
  const uint32_t end = base + n;
  if (base >= 0x4000 && base < 0x4800) {
    Shape(1);
  } else if (base < 0x4000 || base >= 0x4800) {
    if (g.shape_stage > 3) g.shape_broken = true;
    else g.shape_stage = 3;
  }
  {  // float-constant dwords
    const uint32_t lo = std::max<uint32_t>(base, 0x4000);
    const uint32_t hi = std::min<uint32_t>(one ? base + 1 : end, 0x4800);
    if (hi > lo) g.c.const_t0 += one ? count : (hi - lo);
  }
  if (g.depth && g.depth <= kStack) {
    Level& L = g.lv[g.depth];
    if (!L.drawn && !L.rerun) {
      const uint32_t lo = std::max<uint32_t>(base, kDomFirst);
      const uint32_t hi = std::min<uint32_t>(end, kDomEnd);
      for (uint32_t r = lo; r < hi; ++r) {
        uint32_t& s = g.stamp[r - kDomFirst];
        if (s != L.stamp) {
          s = L.stamp;
          ++L.entry_n;
        }
      }
    }
  }
}

inline Slot* SlotFor(uint32_t ptr, uint32_t len, uint32_t ord) {
  const uint64_t h = Mix64((uint64_t(ptr) << 32) ^ (uint64_t(len) << 12) ^ ord);
  Slot& s = g.slots[h & (kSlots - 1)];
  if (!(s.used && s.ptr == ptr && s.len == len && s.ord == ord)) {
    s.used = 1;
    s.ptr = ptr;
    s.len = len;
    s.ord = ord;
    s.seen_valid = 0;
    s.mod_valid = 0;
    s.pipe_valid = 0;
  }
  return &s;
}

// An issued draw (predicate passed).
inline void Draw(uint32_t ord, uint64_t bin_select) {
  ++g.draw_serial;
  const bool in_ib = g.depth && g.depth <= kStack;
  Level* L = in_ib ? &g.lv[g.depth] : nullptr;
  if (g.census) {
    ++g.c.draws;
    if (!g.depth) {
      ++g.c.ring_draws;
    } else if (L) {
      (L->cls == kSame   ? g.c.ib_draws_same
       : L->cls == kMoved ? g.c.ib_draws_moved
                          : g.c.ib_draws_new)++;
      if (L->any_rerun) ++g.c.rerun_draws;
      if (!L->drawn && !L->rerun) {
        g.c.entry_regs += L->entry_n;
        ++g.c.entry_ibs;
      }
    }
    if (!g.shape_broken) ++g.c.shape;
    if (!g.fr_any || bin_select != g.fr_last_bin) {
      if (g.fr_any) ++g.fr_pass;
      g.fr_any = true;
      g.fr_last_bin = bin_select;
      bool seen = false;
      for (uint32_t i = 0; i < g.fr_bins_n; ++i)
        if (g.fr_bins[i] == bin_select) seen = true;
      if (!seen && g.fr_bins_n < 16) g.fr_bins[g.fr_bins_n++] = bin_select;
    }
    ++g.fr_pass_draws[std::min<uint32_t>(g.fr_pass, kPassMax - 1)];
  }
  g.shape_stage = 0;
  g.shape_broken = false;
  if (L) L->drawn = 1;
  if (!L) {
    g.cur_slot = nullptr;
    return;
  }
  Slot* s = SlotFor(L->ptr, L->len, ord);
  if (g.census) {
    uint64_t a, b;
    CurF(a, b);
    if (s->seen_valid) {
      if (s->seen_frame == g.frame_no) {
        ++g.c.rerun_fcmp;
        if (s->seen_a == a && s->seen_b == b) ++g.c.rerun_fsame;
      } else if (s->seen_frame + 1 == g.frame_no) {
        ++g.c.frame_fcmp;
        if (s->seen_a == a && s->seen_b == b) ++g.c.frame_fsame;
      }
    }
    s->seen_a = a;
    s->seen_b = b;
    s->seen_frame = g.frame_no;
    s->seen_valid = 1;
  }
  g.cur_slot = (g.rpl && !Blacklisted(L->ptr)) ? s : nullptr;
  if (g.cur_slot) ++g.r.slot_draws;
}

// Every type-3 packet, before the predicate test. data = host pointer to the
// packet's data dwords (guest order), avail = dwords readable there.
inline void Type3(uint32_t packet, uint32_t opcode, uint32_t count,
                  uint64_t bin_select, uint64_t bin_mask, const uint32_t* data,
                  uint32_t avail) {
  const bool pass = !(packet & 1) || (bin_select & bin_mask) != 0;
  if (opcode == 0x22 || opcode == 0x36) {  // DRAW_INDX, DRAW_INDX_2
    uint32_t ord = 0;
    if (g.depth && g.depth <= kStack) ord = g.lv[g.depth].ord++;
    if (!pass) {
      if (g.census) ++g.c.pred_skip;
      g.cur_slot = nullptr;
      return;
    }
    Draw(ord, bin_select);
    return;
  }
  if (!g.census || !pass) return;
  auto W = [&](uint32_t i) -> uint32_t {
    return (data && i < avail && i < count) ? Bswap(data[i]) : 0u;
  };
  switch (opcode) {
    case 0x10:  // NOP
      break;
    case 0x2D: {  // SET_CONSTANT
      g.c.const_set += count ? count - 1 : 0;
      if (((W(0) >> 16) & 0xFF) == 0) Shape(1);
      else if (g.shape_stage > 3) g.shape_broken = true;
      else g.shape_stage = 3;
    } break;
    case 0x2F: {  // LOAD_ALU_CONSTANT
      g.c.const_alu += W(2) & 0xFFF;
      if (data && avail >= 1 && SetAdd(g.set_alu.get(), kSet, W(0) & 0x3FFFFFFF))
        ++g.c.alu_src;
      Shape(2);
    } break;
    case 0x27: {  // IM_LOAD
      ++g.c.imload;
      if (data && avail >= 1 && SetAdd(g.set_im.get(), kSet, W(0) & ~3u))
        ++g.c.imload_src;
      Shape(2);
    } break;
    case 0x2B: {  // IM_LOAD_IMMEDIATE
      ++g.c.imimm;
      if (data && count >= 2) {
        const uint32_t n = std::min(avail, count) > 2 ? std::min(avail, count) - 2 : 0;
        uint64_t k = XXH3_64bits(data + 2, size_t(n) * 4) ^ (uint64_t(count) << 48);
        if (SetAdd(g.set_imm.get(), kSet, k)) ++g.c.imimm_src;
      }
      Shape(2);
    } break;
    case 0x50:  // SET_BIN_MASK
    case 0x60:  // SET_BIN_MASK_LO
    case 0x61:  // SET_BIN_MASK_HI
      Shape(4);
      break;
    default:
      g.shape_broken = true;
      break;
  }
}

// -------------------------------------------------------------- verify
inline void Bad(Slot* s, const char* what) {
  ++g.r.verify_bad;
  ++g.mismatches;
  if (s && !Blacklisted(s->ptr) && g.black_n < kBlack) g.black[g.black_n++] = s->ptr;
  char b[300];
  std::snprintf(b, sizeof(b),
                "XPS360 rpl verify: DIFFERENT %s - IB %08X len %u draw %u -> IB "
                "blacklisted for the launch (%u mismatches)",
                what, s ? s->ptr : 0, s ? s->len : 0, s ? s->ord : 0,
                g.mismatches);
  Log(b);
  if (g.mismatches >= 2 && !g.off_launch) {
    g.off_launch = true;
    g.rpl = false;
    g.on = g.census;
    g.f_on = g.on;
    g.cur_slot = nullptr;
    Log("XPS360 rpl: two verify mismatches - tile / frame replay OFF for this "
        "launch");
  }
}
// Recompute the state hash and compare with the incremental one.
inline bool CheckF(Slot* s) {
  uint64_t a, b;
  RecomputeInto(a, b);
  if (a == g.fa && b == g.fb) return true;
  ++g.r.state_bad;
  g.fa = a;
  g.fb = b;
  Bad(s, "state hash (a register path missed the hook)");
  return false;
}
// One counter per decision kind: a shared one would always pick the same kind
// (two lookups a draw; host test finding).
inline bool VerifyDue(int kind) {
  if (!g.verify) return false;
  if (++g.verify_ctr[kind] < g.verify) return false;
  g.verify_ctr[kind] = 0;
  ++g.r.verified;
  return true;
}

// ------------------------------------------- DS memo slots (rpl on only)
// 0 = miss, 1 = hit (vs / ps set), 2 = verify: take the real path; ModStore
// compares. key = the DS key with its generation zeroed.
inline int ModLookup(const void* key, uint32_t n, uint64_t* vs, uint64_t* ps) {
  Slot* s = g.cur_slot;
  if (!s) return 0;
  if (!s->mod_valid || s->mod_key_n != n) {
    ++g.r.miss_empty;
    return 0;
  }
  const bool same_frame = s->mod_frame == g.frame_no;
  if (same_frame ? !g.tile : !g.frame) {
    ++g.r.miss_mode;
    return 0;
  }
  uint64_t a, b;
  CurF(a, b);
  if (s->mod_a != a || s->mod_b != b) {
    ++g.r.miss_state;
    return 0;
  }
  if (std::memcmp(s->mod_key, key, n)) {
    ++g.r.miss_key;
    return 0;
  }
  if (VerifyDue(0)) {
    g.pend.slot = s;
    g.pend.serial = g.draw_serial;
    g.pend.vs = s->mod_vs;
    g.pend.ps = s->mod_ps;
    g.pend.mod = true;
    return 2;
  }
  *vs = s->mod_vs;
  *ps = s->mod_ps;
  ++(same_frame ? g.r.mod_r2 : g.r.mod_r1);
  return 1;
}
// After the real computation (or a single-slot DS hit): keep it in the slot.
inline void ModStore(const void* key, uint32_t n, uint64_t vs, uint64_t ps,
                     bool computed) {
  Slot* s = g.cur_slot;
  if (!s || n > kModKeyMax) return;
  if (computed && g.pend.mod) {
    g.pend.mod = false;
    if (g.pend.slot == s && g.pend.serial == g.draw_serial) {
      if (g.pend.vs != vs || g.pend.ps != ps) Bad(s, "shader modifications");
      else CheckF(s);
      if (!g.rpl) return;
    }
  }
  uint64_t a, b;
  CurF(a, b);
  s->mod_a = a;
  s->mod_b = b;
  s->mod_frame = g.frame_no;
  s->mod_key_n = n;
  std::memcpy(s->mod_key, key, n);
  s->mod_vs = vs;
  s->mod_ps = ps;
  s->mod_valid = 1;
  ++g.r.stores;
}
// Pipeline: the caller checks that the returned pipeline is created / real.
inline int PipeLookup(const void* key, uint32_t n, void** pipe) {
  Slot* s = g.cur_slot;
  if (!s) return 0;
  if (!s->pipe_valid || s->pipe_key_n != n) {
    ++g.r.miss_empty;
    return 0;
  }
  const bool same_frame = s->pipe_frame == g.frame_no;
  if (same_frame ? !g.tile : !g.frame) {
    ++g.r.miss_mode;
    return 0;
  }
  uint64_t a, b;
  CurF(a, b);
  if (s->pipe_a != a || s->pipe_b != b) {
    ++g.r.miss_state;
    return 0;
  }
  if (std::memcmp(s->pipe_key, key, n)) {
    ++g.r.miss_key;
    return 0;
  }
  *pipe = s->pipe;
  if (VerifyDue(1)) {
    g.pend.slot = s;
    g.pend.serial = g.draw_serial;
    g.pend.pipe = s->pipe;
    g.pend.pipe_on = true;
    return 2;
  }
  ++(same_frame ? g.r.pipe_r2 : g.r.pipe_r1);
  return 1;
}
inline void PipeNotReady() { ++g.r.miss_notready; }
inline void PipeStore(const void* key, uint32_t n, void* pipe, bool computed) {
  Slot* s = g.cur_slot;
  if (!s || n > kPipeKeyMax) return;
  if (computed && g.pend.pipe_on) {
    g.pend.pipe_on = false;
    if (g.pend.slot == s && g.pend.serial == g.draw_serial) {
      if (g.pend.pipe != pipe) Bad(s, "pipeline");
      else CheckF(s);
      if (!g.rpl) return;
    }
  }
  uint64_t a, b;
  CurF(a, b);
  s->pipe_a = a;
  s->pipe_b = b;
  s->pipe_frame = g.frame_no;
  s->pipe_key_n = n;
  std::memcpy(s->pipe_key, key, n);
  s->pipe = pipe;
  s->pipe_valid = 1;
  ++g.r.stores;
}

// ------------------------------------------------------------ the lines
inline void Line() {
  const double fr = double(std::max<uint64_t>(1, g.c.frames));
  const Census& c = g.c;
  if (g.census) {
    char pd[160];
    int o = 0;
    for (uint32_t i = 0; i < kPassMax; ++i) {
      o += std::snprintf(pd + o, sizeof(pd) - o, i ? ",%.0f" : "%.0f",
                         double(c.pass_draws[i]) / fr);
    }
    char b[1500];
    std::snprintf(
        b, sizeof(b),
        "XPS360 gpn census: per frame over %u swaps | draws=%.0f "
        "pred_skip=%.0f ib=%.0f ib_dw=%.0f ib_same=%.0f ib_moved=%.0f "
        "ib_new=%.0f ib_draws_same=%.0f ib_draws_moved=%.0f "
        "ib_draws_new=%.0f ring_draws=%.0f ib_rerun=%.0f rerun_draws=%.0f "
        "bins=%.1f passes=%.1f pass_draws=%s const_t0=%.0f const_set=%.0f "
        "const_alu=%.0f alu_src=%.0f imload=%.0f imload_src=%.0f imimm=%.0f "
        "imimm_src=%.0f entry_regs=%.1f draw_shape=%.3f rerun_fcmp=%.0f "
        "rerun_fsame=%.3f frame_fcmp=%.0f frame_fsame=%.3f hash_mb=%.2f "
        "full=%.0f",
        g.window, c.draws / fr, c.pred_skip / fr, c.ib / fr, c.ib_dw / fr,
        c.ib_same / fr, c.ib_moved / fr, c.ib_new / fr, c.ib_draws_same / fr,
        c.ib_draws_moved / fr, c.ib_draws_new / fr, c.ring_draws / fr,
        c.ib_rerun / fr, c.rerun_draws / fr, c.bins / fr, c.passes / fr, pd,
        c.const_t0 / fr, c.const_set / fr, c.const_alu / fr, c.alu_src / fr,
        c.imload / fr, c.imload_src / fr, c.imimm / fr, c.imimm_src / fr,
        c.entry_ibs ? double(c.entry_regs) / double(c.entry_ibs) : 0.0,
        c.draws ? double(c.shape) / double(c.draws) : 0.0, c.rerun_fcmp / fr,
        c.rerun_fcmp ? double(c.rerun_fsame) / double(c.rerun_fcmp) : 0.0,
        c.frame_fcmp / fr,
        c.frame_fcmp ? double(c.frame_fsame) / double(c.frame_fcmp) : 0.0,
        c.hash_bytes / fr / 1048576.0, c.full / fr);
    Log(b);
  }
  if (g.rpl || g.off_launch || g.r.slot_draws) {
    const RplCounts& r = g.r;
    char b[900];
    std::snprintf(
        b, sizeof(b),
        "XPS360 rpl: per frame over %u swaps | tile %s frame %s verify %u | "
        "slot draws %.0f | mods: R2 %.0f R1 %.0f single %.0f | pipeline: R2 "
        "%.0f R1 %.0f single %.0f | misses: empty %.0f state %.0f key %.0f "
        "mode %.0f not-ready %.0f | stores %.0f | verified %llu bad %llu "
        "state-drift %llu | blacklist %u | %s",
        g.window, g.tile ? "ON" : "off", g.frame ? "ON" : "off", g.verify,
        r.slot_draws / fr, r.mod_r2 / fr, r.mod_r1 / fr, r.mod_single / fr,
        r.pipe_r2 / fr, r.pipe_r1 / fr, r.pipe_single / fr,
        r.miss_empty / fr, r.miss_state / fr, r.miss_key / fr,
        r.miss_mode / fr, r.miss_notready / fr, r.stores / fr,
        (unsigned long long)r.verified, (unsigned long long)r.verify_bad,
        (unsigned long long)r.state_bad, g.black_n,
        g.off_launch ? "OFF for the launch" : (g.rpl ? "on" : "off"));
    Log(b);
  }
}

// Every guest swap (GPU thread): frame end.
inline void OnSwap() {
  if (g.on) {
    if (g.census) {
      ++g.c.frames;
      g.c.bins += g.fr_bins_n;
      g.c.passes += g.fr_any ? g.fr_pass + 1 : 0;
      for (uint32_t i = 0; i < kPassMax; ++i) g.c.pass_draws[i] += g.fr_pass_draws[i];
    } else {
      ++g.c.frames;
    }
    g.fr_any = false;
    g.fr_pass = 0;
    g.fr_bins_n = 0;
    std::memset(g.fr_pass_draws, 0, sizeof(g.fr_pass_draws));
    ++g.frame_no;
    if (g.frame_no == 0) g.frame_no = 2;  // 0 = empty table entry
    if (++g.window >= g.swaps_line) {
      Line();
      g.window = 0;
      g.c = {};
      g.r = {};
    }
  }
#ifndef XPS360_RPL_HOST_TEST
  Refresh();
#endif
}

}  // namespace xps360_rpl
}  // namespace gpu
}  // namespace xe
