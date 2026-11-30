// XPS360 rp2 (2026-11-22): GPU-COMMANDS-NATIVE.md 7.3 = R2 v2, the band
// replay of a predicated-tiling draw. ALL OFF by default (ps5_rpl_tile_full).
//
// rpl v1 reused two DS decisions (shader modifications, pipeline) at the same
// IB position. rp2 keeps a RECORD of one real-path draw at each position (an
// rpl slot) and, when the same position draws again later in the SAME frame
// (tile bands 2..N) with the same full render-state hash, the same DS key and
// the same inputs, IssueDraw takes the record's results instead of computing:
//   - the shader modifications (the DS mod memo follows),
//   - the sampler lists (parameters + VkSamplers; UseSampler again only when
//     the submission changed since the record - fsx fence kicks split them),
//   - the pipeline (ConfigurePipeline skipped when the render-pass key is the
//     record's and the pipeline is created, real, not pending),
//   - the texture descriptor sets (the record's set handles are put in place
//     of the writes when every texture binding's image view and every sampler
//     equals the record, same CP frame (transient sets live a frame), same 5k
//     view / sampler generation, ds2 off, bindless off).
// Everything with a side effect or a band-dependent input runs for real:
// primitive processing (index data, converted index buffers), the render
// target Update + render pass (re-entry after the band's resolve),
// RequestTextures (texture loads, usage marks), the pipeline / layout bind
// block, query segments, viewport, dynamic state, system constants (window
// offset), constant uploads + descriptor binds (UpdateBindings), vertex
// RequestBufferRange, shared memory Use, memexport, the draw commands.
// So the band's deferred commands are re-emitted by Edge's own emission code
// from the record's decisions: the per-band parts (viewport / scissor /
// system-constant offsets / handles) come out patched by construction, and
// pipeline / set bind elision follows the real previous draw. (Copying the
// recorded words instead would save at most Edge's emission, the gpt
// 'record' category: 0.11 ms a frame in Forza.)
//
// Eligible draws ("plain"): created real pipeline, no uber / ss / vss / 7s
// late / placeholder / interpreter, no memexport, no VIZ survey, no
// occlusion-query segment measuring (zpd), no debug markers / log_draws /
// capture / debug skip, uber mode off, shader bindings ready.
//
// Verify (ps5_rpl_verify N, own counter): 1 in N hits take the real path and
// every decision the record would have given is compared at the draw's end
// (modifications, pipeline + VkPipeline, sampler lists, texture image views)
// and the produced command words (Xps360Rp2StreamHash: the state part -
// pipeline binds, index binds, draws, conditional rendering, Xps360 binds -
// without the window part and the per-band handles) when the draw saw the
// same pipeline bound before it. A difference -> xps360_rpl::Bad (IB
// blacklisted; two = rpl and rp2 off for the launch). Every replayed draw's
// words are compared too (meter "stream same / diff").
//
// Host-tested: K:/hydroid-work/tmp/rp2/test (XPS360_RP2_HOST_TEST).

#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>

#include "xenia/gpu/xps360_rpl.h"

#ifndef XPS360_RP2_HOST_TEST
#include "xenia/base/cvar.h"
DECLARE_bool(ps5_rpl_tile_full);
DECLARE_bool(ps5_rp2_inject);
#endif

namespace xe {
namespace gpu {
namespace vulkan {
namespace xps360_rp2 {

constexpr uint32_t kRecs = 4096;   // records (direct mapped on the slot index)
constexpr uint32_t kMaxS = 16;     // samplers / texture bindings a stage
constexpr uint32_t kMaxFetch = 16; // fetch slots read by the samplers
constexpr uint32_t kKeyMax = 64;   // DS mod key bytes

struct Rec {
  uint32_t ptr, len, ord, valid;
  uint32_t frame_no, set_gen;
  uint64_t frame_cur, submission;
  uint64_t fa, fb;
  uint8_t key[kKeyMax];
  uint32_t key_n;
  uint32_t sig[6];  // host prim, index buffer type, index format, reset,
                    // tessellation mode, host vs type
  uint64_t mod_vs, mod_ps;
  void* pipeline;
  uint64_t vk_pipeline;
  const void* layout;
  uint32_t rp_key;
  int32_t aniso;
  uint32_t allow_invalid;
  uint32_t fetch_mask;
  uint32_t fetch[kMaxFetch * 6];
  uint8_t ns[2], nv[2], set_ok[2], stream_ok;
  uint32_t samp_param[2][kMaxS];
  uint64_t samp_handle[2][kMaxS];
  uint64_t view[2][kMaxS];
  uint64_t set[2];
  uint64_t stream_hash, stream_ctx;
};

struct Counts {
  uint64_t hits, hits_cross, pipe_rec, pipe_real, samp_rec, samp_reused,
      samp_fail, injected, inject_refused, miss_empty, miss_frame, miss_state,
      miss_key, miss_prim, miss_fetch, miss_plain, stores, store_refused,
      stream_same, stream_diff, stream_ctx, verified, verify_bad;
};

struct State {
  bool on = false;           // ps5_rpl_tile_full && rpl slots on
  bool inject = true;        // ps5_rp2_inject
  bool tile = false;         // same-frame hits allowed (ps5_rpl_tile_full)
  bool allow_cross = false;  // rp3 hook (R1 v2), per draw: records of older frames
  bool rp3_records = false;  // rp3 hook: keep records even with tile_full off
  uint32_t verify_ctr_cross = 0;  // cross-frame hits: own 1-in-N counter
  bool logged = false;
  uint32_t verify_ctr = 0;
  uint32_t window = 0;
  uint32_t diff_logs = 0, bad_logs = 0;
  std::unique_ptr<Rec[]> recs;
  Counts c = {};
  void (*log)(const char*) = nullptr;
};
inline State g;

inline void Log(const char* s) {
#ifdef XPS360_RP2_HOST_TEST
  if (g.log) g.log(s);
#else
  XELOGI("{}", s);
#endif
}

// The record of the current rpl slot (identity checked by the caller).
inline Rec* RecFor(const xps360_rpl::Slot* s) {
  if (!s || !xps360_rpl::g.slots) return nullptr;
  if (!g.recs) {
    g.recs.reset(new Rec[kRecs]);
    std::memset(g.recs.get(), 0, sizeof(Rec) * kRecs);
  }
  const uint32_t i = uint32_t(s - xps360_rpl::g.slots.get()) & (kRecs - 1);
  return &g.recs[i];
}
inline bool Same(const Rec* r, const xps360_rpl::Slot* s) {
  return r->valid && r->ptr == s->ptr && r->len == s->len && r->ord == s->ord;
}
inline void ResetRecs() {
  if (!g.recs) return;
  for (uint32_t i = 0; i < kRecs; ++i) g.recs[i].valid = 0;
}

inline bool VerifyDue(bool cross = false) {
  const uint32_t n = xps360_rpl::g.verify;
  if (!n) return false;
  uint32_t& ctr = cross ? g.verify_ctr_cross : g.verify_ctr;
  if (++ctr < n) return false;
  ctr = 0;
  ++g.c.verified;
  return true;
}

// Command-word normaliser pieces (the stream walker is in
// DeferredCommandBuffer::Xps360Rp2StreamHash; the host test uses these too).
inline uint64_t Mix(uint64_t h, uint64_t v) {
  return xps360_rpl::Mix64(h ^ (v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2)));
}
enum Kind : uint32_t {
  kKPipeline = 1,
  kKIndex = 2,
  kKDraw = 3,
  kKDrawIndexed = 4,
  kKCondBegin = 5,
  kKCondEnd = 6,
  kKVertexBuffers = 7,
  kKXps360 = 8,
};

// One kept command into the stream hash.
inline uint64_t Step(uint64_t h, uint32_t kind, uint64_t a, uint64_t b,
                     uint64_t c) {
  h = Mix(h, kind);
  h = Mix(h, a);
  h = Mix(h, b);
  return Mix(h, c);
}

inline void Bad(xps360_rpl::Slot* s, const char* what) {
  ++g.c.verify_bad;
  if (g.bad_logs < 24) {
    ++g.bad_logs;
    char b[240];
    std::snprintf(b, sizeof(b),
                  "XPS360 rp2 verify: DIFFERENT %s - IB %08X len %u draw %u", what,
                  s ? s->ptr : 0, s ? s->len : 0, s ? s->ord : 0);
    Log(b);
  }
  char w[96];
  std::snprintf(w, sizeof(w), "rp2 %s", what);
  xps360_rpl::Bad(s, w);  // blacklist the IB; two = off for the launch
}

inline void Line() {
  const double fr = double(g.window ? g.window : 1);
  const Counts& c = g.c;
  char b[1400];
  std::snprintf(
      b, sizeof(b),
      "XPS360 rp2: per frame over %u swaps | band replay %s inject %s verify "
      "%u | hits %.0f (cross-frame %.0f) | pipeline from record %.0f, real "
      "%.0f | samplers from record %.0f, re-used %.0f, failed %.0f | sets "
      "injected %.0f, refused %.0f | misses: empty %.0f frame %.0f state %.0f "
      "key %.0f prim %.0f fetch %.0f not-plain %.0f | stores %.0f refused "
      "%.0f | stream same %.0f diff %.0f other-ctx %.0f | verified %llu bad "
      "%llu | %s",
      g.window, g.on ? "ON" : "off", g.inject ? "on" : "off",
      xps360_rpl::g.verify, c.hits / fr, c.hits_cross / fr, c.pipe_rec / fr,
      c.pipe_real / fr, c.samp_rec / fr, c.samp_reused / fr, c.samp_fail / fr,
      c.injected / fr, c.inject_refused / fr, c.miss_empty / fr,
      c.miss_frame / fr, c.miss_state / fr, c.miss_key / fr, c.miss_prim / fr,
      c.miss_fetch / fr, c.miss_plain / fr, c.stores / fr,
      c.store_refused / fr, c.stream_same / fr, c.stream_diff / fr,
      c.stream_ctx / fr, (unsigned long long)c.verified,
      (unsigned long long)c.verify_bad,
      xps360_rpl::g.off_launch ? "OFF for the launch" : (g.on ? "on" : "off"));
  Log(b);
}

// Switches; host test calls it with explicit values.
inline void SetOn(bool want, bool inject) {
  const bool before = g.on;
  g.tile = want;
  g.on = (want || g.rp3_records) && xps360_rpl::g.rpl;
  g.inject = inject;
  if (g.on && !before) ResetRecs();
  if (!g.logged || before != g.on) {
    g.logged = true;
    char b[300];
    std::snprintf(b, sizeof(b),
                  "XPS360 rp2: band replay (R2 v2) %s, set injection %s%s",
                  g.on ? "ON" : "off", inject ? "on" : "off",
                  (want && !xps360_rpl::g.rpl)
                      ? " - needs ps5_rpl_tile (rpl slots) + ps5_draw_memo, "
                        "not refused / off for the launch"
                      : "");
    Log(b);
  }
}

// Every guest swap, after xps360_rpl::OnSwap (its window counter just moved).
inline void OnSwap() {
#ifndef XPS360_RP2_HOST_TEST
  SetOn(cvars::ps5_rpl_tile_full, cvars::ps5_rp2_inject);
#endif
  if (!g.on && !g.c.hits && !g.c.stores) return;
  if (++g.window >= xps360_rpl::g.swaps_line) {
    Line();
    g.window = 0;
    g.c = {};
  }
}

}  // namespace xps360_rp2
}  // namespace vulkan
}  // namespace gpu
}  // namespace xe
