// XPS360 rp3 (2026-11-22): GPU-COMMANDS-NATIVE.md 7.4 R1 v2 - cross-frame
// replay of an indirect buffer's draws. ALL OFF by default (ps5_rpl_frame_full).
//
// rp3 decides, per draw, whether the rp2 record of the draw at the same IB
// position (taken on an EARLIER frame) may be served. The record itself (the
// translation decisions of one real-path draw: shader modifications,
// translations, sampler lists, pipeline + the bind block) and its per-draw
// proof (full render-state hash, DS key, processing signature, sampler fetch
// words) are rp2's (xps360_rp2.h). On a cross-frame hit rp2 re-Uses the
// samplers in this submission and rebuilds the descriptor sets / uniform
// buffers through the normal UpdateBindings (the per-frame handles).
//
// The IB proof (all of it must hold, else the IB's draws go the normal path):
//  1. bytes: XXH3 of the IB words at its first execution in a frame equals the
//     recorded one, for ps5_rp3_proof_frames consecutive frames;
//  2. entry read-set: the fetch / bool / loop registers (0x4800-0x4927) the IB
//     did not write before its first draw + the bin select / mask at entry,
//     hashed at entry and compared with the record (the render state
//     0x2000-0x3FFF is the rpl state hash, compared per draw by rp2);
//  3. guest read-set: the ordered IM_LOAD results (the active shader pointers
//     after the packet = ucode identity) and LOAD_ALU sources (XXH3 of the
//     source bytes) compared item by item while the IB runs; a difference
//     taints the rest of the IB and re-records it;
//  4. side effects: the PM4 stream is NEVER skipped - every packet still runs
//     for real (exact replay of side effects). A packet with side effects
//     (resolve / EDRAM copy events, queries, interrupts, fences, memory
//     writes, waits, VIZ, unknown) taints its IB and every open parent from
//     that packet on (draws after it are not served); a child IB that ends
//     unproven or tainted taints its parent. Predicated-off packets do nothing.
// Verify: 1 in N proven IBs compares the whole fetch / bool / loop block at
// the first draw with the record's copy (catches a write path the tracking
// missed); the decision verify of cross-frame hits is rp2's (ps5_rpl_verify).
// A difference -> xps360_rpl::Bad (IB blacklisted, two = rpl / rp2 / rp3 off
// for the launch).
//
// Host-tested: K:/hydroid-work/tmp/rp3/test (XPS360_RP3_HOST_TEST).

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>

#ifdef XPS360_RP3_HOST_TEST
#ifndef XXH_INLINE_ALL
#define XXH_INLINE_ALL
#endif
#include "xxhash.h"
#else
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/xxhash.h"
DECLARE_bool(ps5_rpl_frame_full);
DECLARE_uint32(ps5_rp3_proof_frames);
DECLARE_uint32(ps5_rp3_verify);
DECLARE_bool(ps5_rp3_gate);
#endif

namespace xe {
namespace gpu {
namespace xps360_rp3 {

constexpr uint32_t kBFirst = 0x4800;  // fetch 0x4800-0x48BF, bool 0x4900-07,
constexpr uint32_t kBEnd = 0x4928;    // loop 0x4908-0x4927
constexpr uint32_t kBN = kBEnd - kBFirst;
constexpr uint32_t kBW = (kBN + 63) / 64;
constexpr uint32_t kRecs = 4096;  // IB positions (open addressing, 16 probes)
constexpr uint32_t kItems = 64;   // guest inputs an IB (more = tainted after)
constexpr uint32_t kStack = 8;

inline uint64_t Mix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
inline uint32_t Bswap(uint32_t v) { return __builtin_bswap32(v); }
#ifdef XPS360_RP3_HOST_TEST
inline int g_break = 0;  // host test: deliberate faults
#define XPS360_RP3_BRK(n) (::xe::gpu::xps360_rp3::g_break == (n))
#else
#define XPS360_RP3_BRK(n) false
#endif

enum RecState : uint8_t { kEmpty = 0, kRecording = 1, kRecorded = 2 };

struct Rec {
  uint32_t ptr, len;
  uint64_t hash;
  uint32_t seen_frame;  // last frame of a first execution
  uint32_t streak;      // consecutive frames with these bytes
  uint32_t rec_frame;   // frame the record was taken
  uint8_t state, has_entry, items_over, open;  // open = levels using it
  uint32_t n_items;
  uint64_t gen;  // record generation (global counter): a parent keeps it
  uint64_t rmask[kBW];  // entry read-set (1 = read before written)
  uint64_t ea, eb;      // its hash at entry (+ bin select / mask)
  uint64_t items[kItems];
  uint32_t first_b[kBN];  // block at the first draw (verify)
};

struct Level {
  Rec* rec;
  uint32_t ptr, len;
  uint32_t item;        // next guest input index
  uint64_t wmask[kBW];  // written before the first draw (this run)
  uint32_t entry_b[kBN];
  uint8_t recording;    // this run (re)records rec
  uint8_t proven;       // entry proof held at begin
  uint8_t tainted;      // a side effect / input difference happened
  uint8_t drawn;        // a draw happened in this level (incl. children)
  uint8_t verify;       // compare the block at the first draw
  uint8_t mismatch;     // re-record next time
  uint64_t entry_sel, entry_msk;
};

struct Counts {
  uint64_t ib_runs, proven, recorded, bytes_changed, entry_diff, input_diff,
      tainted, unproven_young, draws, draws_ok, draws_tainted, draws_unproven,
      over, verified, verify_bad, hash_bytes;
};

struct State {
  bool on = false;     // hooks active
  bool serve = false;  // cross_ok may be set
  bool gate = true;    // false = no IB proof (every IB draw ok; A/B only)
  bool off_launch = false;
  bool logged = false;
  uint32_t proof_frames = 2;
  uint32_t verify = 0, verify_ctr = 0;
  uint32_t frame_no = 2;
  uint64_t gen_next = 1;
  const uint32_t* regs = nullptr;
  std::unique_ptr<Rec[]> recs;
  uint32_t depth = 0;  // levels open (may exceed kStack: not tracked below)
  Level lv[kStack + 1];
  bool cross_ok = false;  // the draw being issued may take an older record
  uint32_t window = 0, swaps_line = 300;
  const char* refused = nullptr;
  Counts c = {};
  void (*log)(const char*) = nullptr;
  // shared blacklist / mismatch sink (xps360_rpl::Blacklisted / Bad)
  bool (*blacklisted)(uint32_t ptr) = nullptr;
  void (*bad)(uint32_t ptr, uint32_t len, const char* what) = nullptr;
};
inline State g;

inline void Log(const char* s) {
#ifdef XPS360_RP3_HOST_TEST
  if (g.log) g.log(s);
#else
  XELOGI("{}", s);
#endif
}

inline void Alloc() {
  if (!g.recs) {
    g.recs.reset(new Rec[kRecs]);
    std::memset(g.recs.get(), 0, sizeof(Rec) * kRecs);
  }
}
inline void ResetAll() {
  if (g.recs) {
    for (uint32_t i = 0; i < kRecs; ++i) {
      g.recs[i].state = kEmpty;
      g.recs[i].open = 0;
    }
  }
  g.depth = 0;
  g.cross_ok = false;
}

inline void SetFlags(bool on, bool gate, uint32_t proof_frames, uint32_t verify,
                     const char* refused) {
  const bool was = g.on;
  g.refused = refused;
  g.on = on && !refused && !g.off_launch;
  g.serve = g.on;
  g.gate = gate;
  g.proof_frames = std::max<uint32_t>(1, proof_frames);
  g.verify = verify;
  if (g.on) Alloc();
  if (g.on != was) ResetAll();
  if (!g.on) g.cross_ok = false;
}

inline void OffForLaunch() {
  g.off_launch = true;
  g.on = g.serve = false;
  g.cross_ok = false;
  g.depth = 0;
}

// ------------------------------------------------------------- helpers
inline void SetBits(uint64_t* m, uint32_t lo, uint32_t hi) {  // [lo, hi) in B
  lo = std::max(lo, kBFirst);
  hi = std::min(hi, kBEnd);
  for (uint32_t r = lo; r < hi; ++r) {
    const uint32_t d = r - kBFirst;
    m[d >> 6] |= uint64_t(1) << (d & 63);
  }
}
inline void EntryHash(const uint64_t* rmask, const uint32_t* b, uint64_t bin_sel,
                      uint64_t bin_mask, uint64_t& a, uint64_t& bb) {
  if (XPS360_RP3_BRK(6)) bin_sel = bin_mask = 0;
  a = Mix64(bin_sel ^ 0x51ED270B27Aull) + Mix64(bin_mask ^ 0x2545F4914F6CDD1Dull);
  bb = Mix64(bin_sel * 3 + 1) ^ Mix64(bin_mask * 5 + 7);
  for (uint32_t w = 0; w < kBW; ++w) {
    uint64_t m = rmask[w];
    while (m) {
      const uint32_t bit = uint32_t(__builtin_ctzll(m));
      m &= m - 1;
      const uint32_t d = w * 64 + bit;
      const uint64_t k = (uint64_t(d) << 32) | b[d];
      a += Mix64(k);
      bb += Mix64(k ^ 0xC2B2AE3D27D4EB4Full) * 0x9E3779B1u;
    }
  }
}

inline Rec* RecFor(uint32_t ptr, uint32_t len) {
  const uint64_t h = Mix64((uint64_t(ptr) << 20) ^ len);
  Rec* oldest = nullptr;
  for (uint32_t p = 0; p < 16; ++p) {
    Rec& r = g.recs[(h + p) & (kRecs - 1)];
    if (r.state != kEmpty && r.ptr == ptr && r.len == len) return &r;
    if (r.open) continue;  // used by an open level: never evicted
    if (r.state == kEmpty) {
      if (!oldest || oldest->state != kEmpty) oldest = &r;
    } else if (!oldest || (oldest->state != kEmpty &&
                           r.seen_frame < oldest->seen_frame)) {
      oldest = &r;
    }
  }
  if (!oldest) return nullptr;  // all 16 open: not tracked
  // replace an empty / the least recently seen entry
  Rec& r = *oldest;
  r.ptr = ptr;
  r.len = len;
  r.hash = 0;
  r.seen_frame = 0;
  r.streak = 0;
  r.rec_frame = 0;
  r.state = kRecording;
  r.has_entry = 0;
  r.n_items = 0;
  r.items_over = 0;
  return &r;
}

inline void TaintAll() {
  const uint32_t n = std::min(g.depth, kStack);
  for (uint32_t i = 1; i <= n; ++i) g.lv[i].tainted = 1;
}

// ----------------------------------------------------------- the stream
// IB begin (before any packet of it): ptr = guest physical, words = host
// pointer, regs = the register file, bin select / mask = the CP's.
inline void IbBegin(uint32_t ptr, uint32_t count, const void* words,
                    const uint32_t* regs, uint64_t bin_sel, uint64_t bin_mask,
                    const void* vs, const void* ps) {
  // the active shaders at entry are part of the entry state (draws before
  // the IB's own IM_LOADs use them)
  bin_mask ^= Mix64(uint64_t(uintptr_t(vs)) + 0x77) ^
              (Mix64(uint64_t(uintptr_t(ps)) + 0x99) << 1);
  g.regs = regs;
  if (g.depth >= kStack) {
    ++g.depth;
    TaintAll();  // too deep: nothing below is tracked
    return;
  }
  Level& L = g.lv[++g.depth];
  ++g.c.ib_runs;
  Rec* r = RecFor(ptr, count);
  L.rec = r;
  if (!r) {  // not tracked: its draws are never served
    std::memset(&L, 0, sizeof(L));
    L.ptr = ptr;
    L.len = count;
    L.tainted = 1;
    TaintAll();
    return;
  }
  ++r->open;
  L.ptr = ptr;
  L.len = count;
  L.item = 0;
  std::memset(L.wmask, 0, sizeof(L.wmask));
  L.recording = 0;
  L.proven = 0;
  L.tainted = 0;
  L.drawn = 0;
  L.verify = 0;
  L.mismatch = 0;
  const bool first_run = r->seen_frame != g.frame_no;
  if (first_run) {
    // first execution this frame: the byte proof
    const uint64_t h = XXH3_64bits(words, size_t(count) * 4);
    g.c.hash_bytes += uint64_t(count) * 4;
    if (r->seen_frame && r->hash == h && r->seen_frame + 1 == g.frame_no) {
      ++r->streak;
    } else {
      if (r->seen_frame) ++g.c.bytes_changed;
      r->hash = h;
      r->streak = 1;
      r->state = kRecording;  // old record describes other bytes
      r->has_entry = 0;
    }
    r->seen_frame = g.frame_no;
  }
  const uint32_t* b = regs + kBFirst;
  bool proven = false;
  if (r->state == kRecorded && r->has_entry && r->rec_frame != g.frame_no) {
    if (r->streak < g.proof_frames) {
      ++g.c.unproven_young;
    } else {
      uint64_t a, bb;
      EntryHash(r->rmask, b, bin_sel, bin_mask, a, bb);
      if (a == r->ea && bb == r->eb) {
        proven = true;
      } else {
        ++g.c.entry_diff;
      }
    }
  }
  if (proven) {
    L.proven = 1;
    ++g.c.proven;
    if (g.verify && ++g.verify_ctr >= g.verify) {
      g.verify_ctr = 0;
      L.verify = 1;
    }
  } else if (first_run) {
    // (re)record from the first run of the frame only: tile re-runs (other
    // bin select, R2 = rp2) never overwrite the frame's record
    L.recording = 1;
    r->state = kRecording;
    r->has_entry = 0;
    r->n_items = 0;
    r->items_over = 0;
    r->rec_frame = g.frame_no;
    r->gen = g.gen_next++;
    std::memcpy(L.entry_b, b, sizeof(L.entry_b));
    L.entry_sel = bin_sel;  // the bin state at entry is in the entry hash
    L.entry_msk = bin_mask;
  }
  if (!proven && !XPS360_RP3_BRK(8)) {
    // an unproven child: everything its parents do from here depends on it
    for (uint32_t i = 1; i < g.depth; ++i) g.lv[i].tainted = 1;
  }
}

inline void Item(uint64_t v);

// The first draw in a level (also through a child): the read-set is fixed.
inline void FirstDraw(Level& L) {
  L.drawn = 1;
  Rec* r = L.rec;
  if (!r) return;
  if (L.recording) {
    for (uint32_t w = 0; w < kBW; ++w) r->rmask[w] = ~L.wmask[w];
    const uint32_t tail = kBN & 63;
    if (tail) r->rmask[kBW - 1] &= (uint64_t(1) << tail) - 1;
    EntryHash(r->rmask, L.entry_b, L.entry_sel, L.entry_msk, r->ea, r->eb);
    r->has_entry = 1;
    std::memcpy(r->first_b, g.regs + kBFirst, sizeof(r->first_b));
  } else if (L.proven && L.verify && !L.tainted) {
    ++g.c.verified;
    if (std::memcmp(r->first_b, g.regs + kBFirst, sizeof(r->first_b))) {
      ++g.c.verify_bad;
      L.tainted = 1;
      L.mismatch = 1;
      char buf[200];
      std::snprintf(buf, sizeof(buf),
                    "XPS360 rp3 verify: DIFFERENT fetch/bool/loop block at the "
                    "first draw - IB %08X len %u",
                    L.ptr, L.len);
      Log(buf);
      if (g.bad) g.bad(L.ptr, L.len, "rp3 entry proof");
    }
  }
}

inline void IbEnd() {
  if (!g.depth) return;
  if (g.depth > kStack) {
    --g.depth;
    return;
  }
  Level& L = g.lv[g.depth];
  Rec* r = L.rec;
  const bool clean = r && L.proven && !L.tainted;
  if (!r) {
    // untracked level
  } else if (L.recording) {
    if (!L.drawn) {
      // no draw: nothing to serve; the read-set is the whole unwritten block
      FirstDraw(L);
      L.drawn = 0;
    }
    r->state = L.mismatch ? kRecording : kRecorded;
    ++g.c.recorded;
  } else if (L.mismatch) {
    r->state = kRecording;
    r->has_entry = 0;
  }
  if (L.tainted) ++g.c.tainted;
  if (r && r->open) --r->open;
  const uint64_t child_item =
      r ? Mix64((uint64_t(r->ptr) << 32 | r->len) ^ (r->gen * 0x9E3779B97F4A7C15ull))
        : 0xDEADull;
  --g.depth;
  if (g.depth && g.depth <= kStack) {
    Level& P = g.lv[g.depth];
    if (L.drawn && !P.drawn) FirstDraw(P);
    if (!clean && !XPS360_RP3_BRK(5)) P.tainted = 1;  // the child's effects are not proven
    // the child's record (bytes + entry + inputs) is an input of the parent:
    // a child re-recorded since the parent's record = a parent input change
    if (!XPS360_RP3_BRK(7)) Item(child_item);
  }
}

// Register writes from the stream: [base, base + n) (type-0 runs, SET_CONSTANT
// fetch / bool / loop / registers, SET_CONSTANT2, SET_SHADER_CONSTANTS,
// LOAD_ALU fetch / bool / loop). one = a type-0 one-register packet.
inline void Writes(uint32_t base, uint32_t n) {
  if (XPS360_RP3_BRK(1)) n += 4;  // host test fault: over-marks writes
  if (base >= kBEnd || base + n <= kBFirst) return;
  const uint32_t d = std::min(g.depth, kStack);
  for (uint32_t i = 1; i <= d; ++i) {
    Level& L = g.lv[i];
    if (!L.drawn) SetBits(L.wmask, base, base + n);
  }
}
inline void Type0(uint32_t base, uint32_t count, bool one) {
  if (!g.depth) return;
  Writes(base, one ? 1 : count);
}

// A guest input of the IB (in stream order).
inline void Item(uint64_t v) {
  if (!g.depth || g.depth > kStack) return;
  Level& L = g.lv[g.depth];
  Rec* r = L.rec;
  if (L.recording) {
    if (r->n_items < kItems) {
      r->items[r->n_items++] = v;
    } else {
      r->items_over = 1;
      L.tainted = 1;  // draws after this input are never served
    }
  } else if (L.proven && !L.tainted) {
    if ((L.item >= r->n_items || r->items[L.item] != v) && !XPS360_RP3_BRK(4)) {
      if (L.item >= r->n_items && r->items_over) ++g.c.over;
      else ++g.c.input_diff;
      TaintAll();      // this level and its parents (they depend on it)
      L.mismatch = 1;  // re-record the next time
    }
  }
  ++L.item;
}

inline uint32_t ConstBase(uint32_t type) {
  switch (type) {
    case 0: return 0x4000;
    case 1: return 0x4800;
    case 2: return 0x4900;
    case 3: return 0x4908;
    case 4: return 0x2000;
    default: return 0xFFFFFFFFu;
  }
}

inline bool PureOpcode(uint32_t op) {
  switch (op) {
    case 0x10:  // NOP
    case 0x2D:  // SET_CONSTANT
    case 0x55:  // SET_CONSTANT2
    case 0x56:  // SET_SHADER_CONSTANTS
    case 0x2F:  // LOAD_ALU_CONSTANT
    case 0x27:  // IM_LOAD
    case 0x2B:  // IM_LOAD_IMMEDIATE
    case 0x50:  // SET_BIN_MASK
    case 0x51:  // SET_BIN_SELECT
    case 0x60:  // SET_BIN_MASK_LO
    case 0x61:  // SET_BIN_MASK_HI
    case 0x62:  // SET_BIN_SELECT_LO
    case 0x63:  // SET_BIN_SELECT_HI
    case 0x5E:  // CONTEXT_UPDATE
    case 0x22:  // DRAW_INDX
    case 0x36:  // DRAW_INDX_2
    case 0x3F:  // INDIRECT_BUFFER
    case 0x37:  // INDIRECT_BUFFER_PFD
      return true;
    default:
      return false;
  }
}

// Every type-3 packet, before the predicate test. data = the packet's data
// dwords (guest order), avail = dwords readable there; alu_src = host pointer
// of a LOAD_ALU_CONSTANT source (else null), alu_ok = its range is inside
// guest physical memory.
inline void Type3(uint32_t packet, uint32_t opcode, uint32_t count,
                  uint64_t bin_select, uint64_t bin_mask, const uint32_t* data,
                  uint32_t avail, const void* alu_src, bool alu_ok) {
  g.cross_ok = false;
  const bool pass = !(packet & 1) || (bin_select & bin_mask) != 0;
  if (!pass && !XPS360_RP3_BRK(2)) return;  // skipped by the CP: no effect
  if (!g.depth) return;
  auto W = [&](uint32_t i) -> uint32_t {
    return (data && i < avail && i < count) ? Bswap(data[i]) : 0u;
  };
  if (!PureOpcode(opcode)) {
    if (!XPS360_RP3_BRK(3)) TaintAll();
    return;
  }
  switch (opcode) {
    case 0x22:
    case 0x36: {  // a draw (predicate passed)
      if (g.depth > kStack) return;
      Level& L = g.lv[g.depth];
      ++g.c.draws;
      const bool first = !L.drawn;
      if (first) {
        for (uint32_t i = 1; i <= g.depth; ++i)
          if (!g.lv[i].drawn) FirstDraw(g.lv[i]);
      }
      bool ok;
      if (!g.gate) {
        ok = true;
      } else {
        ok = L.proven && !L.tainted;
        if (L.proven && L.tainted) ++g.c.draws_tainted;
        if (!L.proven) ++g.c.draws_unproven;
      }
      if (ok && g.blacklisted && g.blacklisted(L.ptr)) ok = false;
      g.cross_ok = ok && g.serve;
      if (g.cross_ok) ++g.c.draws_ok;
    } break;
    case 0x2D: {  // SET_CONSTANT
      const uint32_t ot = W(0);
      const uint32_t base = ConstBase((ot >> 16) & 0xFF);
      if (base != 0xFFFFFFFFu && count > 1) Writes(base + (ot & 0x7FF), count - 1);
    } break;
    case 0x55:    // SET_CONSTANT2
    case 0x56: {  // SET_SHADER_CONSTANTS
      if (count > 1) Writes(W(0) & 0xFFFF, count - 1);
    } break;
    case 0x2F: {  // LOAD_ALU_CONSTANT
      const uint32_t ot = W(1);
      const uint32_t base = ConstBase((ot >> 16) & 0xFF);
      const uint32_t n = W(2) & 0xFFF;
      if (base != 0xFFFFFFFFu) Writes(base + (ot & 0x7FF), n);
      uint64_t v = 0x10AD;
      if (alu_src && alu_ok) {
        v = XXH3_64bits(alu_src, size_t(n) * 4) ^ (uint64_t(W(0) & 0x3FFFFFFF) << 20) ^ n;
        g.c.hash_bytes += uint64_t(n) * 4;
      } else {
        TaintAll();  // unknown source: not provable
      }
      Item(v);
    } break;
    default:
      break;
  }
}

// After a type-3 packet ran (passed or not). vs / ps = the active shaders.
inline void After3(uint32_t opcode, bool passed, const void* vs, const void* ps) {
  g.cross_ok = false;
  if (!passed || !g.depth) return;
  if (opcode == 0x27 || opcode == 0x2B) {
    Item(Mix64(uint64_t(uintptr_t(vs))) ^ (Mix64(uint64_t(uintptr_t(ps)) + 1) << 1));
  }
}

// The register file was restored / rewritten outside the stream.
inline void Restored() {
  if (g.on) TaintAll();
}

// ------------------------------------------------------------ the line
inline void Line(uint64_t rp2_cross_hits) {
  const double fr = double(std::max<uint32_t>(1, g.window));
  const Counts& c = g.c;
  char b[900];
  std::snprintf(
      b, sizeof(b),
      "XPS360 rp3: per frame over %u swaps | IB runs %.0f proven %.0f recorded "
      "%.0f young %.0f | misses: bytes %.1f entry %.1f input %.1f over %.1f | "
      "tainted %.1f | draws %.0f cross-ok %.0f (tainted %.0f unproven %.0f) | "
      "rp2 cross hits %.0f | hash %.2f MB | verified %llu bad %llu | gate %s "
      "proof frames %u | %s",
      g.window, c.ib_runs / fr, c.proven / fr, c.recorded / fr,
      c.unproven_young / fr, c.bytes_changed / fr, c.entry_diff / fr,
      c.input_diff / fr, c.over / fr, c.tainted / fr, c.draws / fr,
      c.draws_ok / fr, c.draws_tainted / fr, c.draws_unproven / fr,
      double(rp2_cross_hits) / fr, c.hash_bytes / fr / 1048576.0,
      (unsigned long long)c.verified, (unsigned long long)c.verify_bad,
      g.gate ? "on" : "OFF", g.proof_frames,
      g.off_launch ? "OFF for the launch" : (g.on ? "on" : "off"));
  Log(b);
}

// Every guest swap (GPU thread).
inline void OnSwap(uint64_t rp2_cross_hits) {
  if (!g.on) return;
  ++g.frame_no;
  if (g.frame_no == 0) g.frame_no = 2;
  g.depth = 0;  // a frame never ends inside an IB; be safe
  g.cross_ok = false;
  if (++g.window >= g.swaps_line) {
    Line(rp2_cross_hits);
    g.window = 0;
    g.c = {};
  }
}

}  // namespace xps360_rp3
}  // namespace gpu
}  // namespace xe
