// XPS360 TB - texture-binding cache (DRAW-SPEED.md, core GPU round).
// Included by vulkan_texture_cache.cc at global scope after its includes
// (patch section TB).
//
// What it skips: TextureCache::RequestTextures (6r hot recheck, outdated
// scan, per-slot re-key with the 6n slot memo / BindingInfoFromFetchConstant,
// FindOrCreateTexture with its scaled-resolve lookup under the global lock,
// LoadTexturesData with its 2r hot-page hashes, UpdateTextureBindingsImpl
// with GetView map finds) and VulkanTextureCache's usage loop (MarkAsUsed +
// SetUsage + barriers) - for a draw whose used fetch slots hold exactly the
// fetch words of an earlier draw in this submission, with nothing in the
// texture cache changed since. ~4,100 draws a frame in GTA IV re-key their
// slots between a few texture sets (A/B/A...), so most draws repeat one.
//
// Key (all must be equal): the used-slot mask, the 6 fetch words of every
// used slot, the submission index, the texture-cache generation, the 2r
// hot-page generation + "any page hot".
// Value: the TextureBinding of each used slot and its two image views - what
// the full path left in texture_bindings_ / vulkan_texture_bindings_.
//
// Why equal keys give the full path's result:
//  - Re-key: BindingInfoFromFetchConstant, the swizzle and the scale bits are
//    pure functions of the fetch words. FindOrCreateTexture is a function of
//    the key, the textures that exist and the scaled-resolve page marks: a
//    destroyed texture runs ResetTextureBindings first (eviction, 3f cap,
//    DestroyAllTextures, BeginFrame) and the scaled marks change only in
//    MarkRangeAsResolved / UnmarkScaledResolvePages - all move the
//    generation. A texture created since changes no existing key's result.
//  - Data: a texture becomes outdated only in Texture::WatchCallback (CPU
//    write, resolve write = RangeWrittenByGpu, 6t/7k watches, snapshots) and
//    Xps360MarkOutdated (2r hot hash) - both move the generation after
//    setting the flag. An entry is stored only when no generation move
//    happened during the full call and every bound texture was up to date,
//    not hot (2r/6r rechecks are then no-ops) and created (a failed create
//    is retried by the full path, so not cached).
//  - Usage: an entry is stored after the usage loop set every bound texture
//    to kGuestShaderSampled and marked it used in this submission (the key
//    holds the submission, so eviction can't take it while the GPU may use
//    it). Any SetUsage away from kGuestShaderSampled (upload, 3d copy, swap)
//    moves the generation, so the skipped barriers are never needed.
//  - Views: GetView is a pure function of the texture + swizzle + signedness
//    (views live as long as the texture).
//  - Off for a trace being written (RecordUsedTexturesInTrace) and for more
//    than 8 used slots.
// The DS sampler memo and the A5 replay don't read anything this changes: the
// samplers come from the fetch words (DS fetch generation), A5 hashes guest
// memory by the fetch words (Xps360FetchRanges) and its catch-up rewrites
// fetch constants through WriteRegister (the key compares the words).
// Off: ps5_tb_cache = false. Log every 10 s: "XPS360 TB texture bindings".

#if XE_PLATFORM_PS5

#include "xenia/base/clock.h"

// OFF by default (project rule 2026-11-19: new features land off until proven
// on the check set).
DEFINE_bool(ps5_tb_cache, false,  // XPS360 TB cvars
            "XPS360 TB: a draw whose texture fetch constants equal an earlier "
            "draw's in this submission, with no texture changed, reuses its "
            "texture bindings (pure speed-up). Off by default until proven.",
            "GPU");
DEFINE_bool(ps5_tb_stats, false,
            "XPS360 TB: every 10 s log the RequestTextures time a draw (1 "
            "call in 16 timed) even with the cache off (a baseline for A/B). "
            "With ps5_tb_cache on the line is always written.",
            "GPU");

namespace xe {
namespace gpu {
namespace vulkan {

namespace {
enum : uint32_t {
  kTbCalls,
  kTbHits,
  kTbMisses,
  kTbOff,
  kTbStores,
  kTbRefusedGen,
  kTbRefusedTexture,
  kTbHitTimed,
  kTbMissTimed,
};
// Field by field (TextureBinding has padding); keys are 16 bytes, no padding.
inline bool Xps360TbSameBinding(const void* a_key, uint32_t a_scale,
                                uint32_t a_swizzle, uint8_t a_signs,
                                const void* a_tex, const void* a_tex_signed,
                                const void* b_key, uint32_t b_scale,
                                uint32_t b_swizzle, uint8_t b_signs,
                                const void* b_tex, const void* b_tex_signed) {
  return a_tex == b_tex && a_tex_signed == b_tex_signed &&
         a_swizzle == b_swizzle && a_scale == b_scale && a_signs == b_signs &&
         !std::memcmp(a_key, b_key, 16);
}
}  // namespace

uint32_t VulkanTextureCache::Xps360TbIndex(uint32_t used_mask) const {
  const uint32_t* const w0 =
      register_file().values + XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0;
  uint64_t h = uint64_t(used_mask) * 0x9E3779B97F4A7C15ull;
  uint32_t mask = used_mask, i;
  while (xe::bit_scan_forward(mask, &i)) {
    mask &= mask - 1;
    const uint32_t* const w = w0 + i * 6;
    // Independent multiplies (no serial chain), one mix at the end.
    h += ((uint64_t(w[0]) << 32 | w[1]) * 0xFF51AFD7ED558CCDull) ^
         ((uint64_t(w[2]) << 32 | w[3]) * 0xC4CEB9FE1A85EC53ull) ^
         ((uint64_t(w[4]) << 32 | w[5]) * 0x2545F4914F6CDD1Dull);
  }
  h ^= h >> 29;
  h *= 0xBF58476D1CE4E5B9ull;
  h ^= h >> 32;
  return uint32_t(h) & (kXps360TbEntries - 1);
}

bool VulkanTextureCache::Xps360TbHit(uint32_t used_mask) {
  xps360_tb_index_ = UINT32_MAX;
  xps360_tb_verify_pending_ = false;  // XPS360 ds3 B1 verify
  uint64_t* const n = xps360_tb_n_;
  const uint64_t call = n[kTbCalls]++;
  if ((call & 1023) == 0) {
    Xps360TbReport();
  }
  xps360_tb_t0_ = ((cvars::ps5_tb_stats || cvars::ps5_tb_cache) && !(call & 15))
                      ? __builtin_ia32_rdtsc()
                      : 0;
  // XPS360 ds3 B1: per-texture generations + the texture-set generation,
  // 16 slots.
  const bool fine = xps360_ds3::f.b1;
  if (!cvars::ps5_tb_cache || !used_mask ||
      uint32_t(__builtin_popcount(used_mask)) >
          (fine ? kXps360TbMaxSlotsFine : kXps360TbMaxSlots) ||
      Xps360TbTraceOpen()) {
    ++n[kTbOff];
    return false;
  }
  if (!xps360_tb_) {
    xps360_tb_ = std::make_unique<Xps360TbEntry[]>(kXps360TbEntries);
  }
  const uint32_t index = Xps360TbIndex(used_mask);
  xps360_tb_index_ = index;
  const Xps360TbEntry& e = xps360_tb_[index];
  const uint32_t hot_key =
      xps360_stats::hot_generation.load(std::memory_order_relaxed) * 2u +
      uint32_t(xps360_stats::hot_pages.load(std::memory_order_relaxed) != 0);
  if (e.used_mask != used_mask || e.fine != fine ||
      e.gen != (fine ? Xps360TbSetGen() : Xps360TbGen()) ||
      e.submission != Xps360TbSubmission() || e.hot_key != hot_key) {
    ++n[kTbMisses];
    if (fine) ++xps360_ds3::g.b1_misses;
    return false;
  }
  const uint32_t* const w0 =
      register_file().values + XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0;
  {
    uint32_t mask = used_mask, i, k = 0;
    while (xe::bit_scan_forward(mask, &i)) {
      mask &= mask - 1;
      if (std::memcmp(e.slot[k++].fetch, w0 + i * 6, sizeof(uint32_t) * 6)) {
        ++n[kTbMisses];
        if (fine) ++xps360_ds3::g.b1_misses;
        return false;
      }
    }
  }
  if (fine) {
    // Each bound texture as it was when stored: not outdated since (watch /
    // 2r outdated), not moved away from shader-sampled.
    const uint32_t slots = uint32_t(__builtin_popcount(used_mask));
    for (uint32_t k = 0; k < slots; ++k) {
      const Xps360TbSlot& s = e.slot[k];
      if ((s.binding.texture &&
           s.binding.texture->xps360_tb_tex_gen.load(
               std::memory_order_acquire) != s.tex_gen[0]) ||
          (s.binding.texture_signed &&
           s.binding.texture_signed->xps360_tb_tex_gen.load(
               std::memory_order_acquire) != s.tex_gen[1])) {
        ++n[kTbMisses];
        ++xps360_ds3::g.b1_misses;
        ++xps360_ds3::g.b1_tex_miss;
        return false;
      }
      // XPS360 pd B1 stale fix: the store reads each texture's generation
      // AFTER the full path, so a watch that fired between the load and the
      // store (flag set, generation already bumped) left an entry whose
      // generation still matches an outdated texture - the hit skipped its
      // load (ds3 verify in Fable II: 'a cached texture was OUTDATED', ~1 in
      // 14k hits). An outdated bound texture is now always a miss.
      if (s.binding.key.is_valid &&
          (s.binding.texture || s.binding.texture_signed) &&
          IsBindingOutdatedForUse(s.binding)) {
        ++n[kTbMisses];
        ++xps360_ds3::g.b1_misses;
        ++xps360_ds3::g.b1_tex_miss;
        return false;
      }
    }
    if (xps360_ds3::f.b1_verify &&
        ++xps360_tb_verify_n_ >= xps360_ds3::f.b1_verify) {
      // Check mode: this hit runs the full path instead; Xps360TbStore
      // compares what it left with what the hit would have bound.
      xps360_tb_verify_n_ = 0;
      xps360_tb_verify_pending_ = true;
      xps360_tb_verify_mask_ = used_mask;
      xps360_tb_verify_stale_ = false;
      for (uint32_t k = 0; k < slots; ++k) {
        xps360_tb_verify_slots_[k] = e.slot[k];
        const TextureBinding& b = e.slot[k].binding;
        if (b.key.is_valid && (b.texture || b.texture_signed) &&
            IsBindingOutdatedForUse(b)) {
          xps360_tb_verify_stale_ = true;
        }
      }
      return false;
    }
    ++xps360_ds3::g.b1_hits;
  }
  // Hit: the bindings the full path would leave, and the change bits it would
  // report for the descriptor sets.
  TextureBinding* const bindings = Xps360TbBindings();
  uint32_t changed = 0;
  uint32_t mask = used_mask, i, k = 0;
  while (xe::bit_scan_forward(mask, &i)) {
    mask &= mask - 1;
    const Xps360TbSlot& s = e.slot[k++];
    TextureBinding& b = bindings[i];
    static_assert(sizeof(b.key) == 16, "XPS360 TB: key bytes");
    if (!Xps360TbSameBinding(&b.key, b.integer_scale_bits, b.host_swizzle,
                             b.swizzled_signs, b.texture, b.texture_signed,
                             &s.binding.key, s.binding.integer_scale_bits,
                             s.binding.host_swizzle, s.binding.swizzled_signs,
                             s.binding.texture, s.binding.texture_signed)) {
      b = s.binding;
      vulkan_texture_bindings_[i] = s.views;
      changed |= UINT32_C(1) << i;
    }
  }
  Xps360TbInSync() |= used_mask;
  texture_bindings_changed_ |= changed;
  ++n[kTbHits];
  if (xps360_tb_t0_) {
    xps360_tb_hit_ticks_ += __builtin_ia32_rdtsc() - xps360_tb_t0_;
    ++n[kTbHitTimed];
  }
  return true;
}

void VulkanTextureCache::Xps360TbStore(uint32_t used_mask, uint64_t gen0) {
  uint64_t* const n = xps360_tb_n_;
  if (xps360_tb_t0_) {
    xps360_tb_miss_ticks_ += __builtin_ia32_rdtsc() - xps360_tb_t0_;
    ++n[kTbMissTimed];
    xps360_tb_t0_ = 0;
  }
  const uint32_t index = xps360_tb_index_;
  xps360_tb_index_ = UINT32_MAX;
  const bool fine = xps360_ds3::f.b1;  // XPS360 ds3 B1 store
  if (xps360_tb_verify_pending_) {  // XPS360 ds3 B1 verify: full vs the hit
    xps360_tb_verify_pending_ = false;
    ++xps360_ds3::g.b1_verified;
    const TextureBinding* const vb = Xps360TbBindings();
    uint32_t vmask = xps360_tb_verify_mask_, vi, vk = 0, bad = 0;
    while (xe::bit_scan_forward(vmask, &vi)) {
      vmask &= vmask - 1;
      const Xps360TbSlot& s = xps360_tb_verify_slots_[vk++];
      const TextureBinding& b = vb[vi];
      if (!Xps360TbSameBinding(&b.key, b.integer_scale_bits, b.host_swizzle,
                               b.swizzled_signs, b.texture, b.texture_signed,
                               &s.binding.key, s.binding.integer_scale_bits,
                               s.binding.host_swizzle, s.binding.swizzled_signs,
                               s.binding.texture, s.binding.texture_signed) ||
          std::memcmp(&s.views, &vulkan_texture_bindings_[vi],
                      sizeof(s.views))) {
        bad |= UINT32_C(1) << vi;
      }
    }
    if (bad || xps360_tb_verify_stale_) {
      if (bad) ++xps360_ds3::g.b1_bad;
      if (xps360_tb_verify_stale_) ++xps360_ds3::g.b1_stale;
      if (xps360_ds3::g_bad_logs < 24) {
        ++xps360_ds3::g_bad_logs;
        XELOGE("XPS360 ds3 B1 verify: cached bindings {} for slots {:08X} "
               "(different {:08X}){}",
               bad ? "DIFFERENT from the full path" : "equal",
               xps360_tb_verify_mask_, bad,
               xps360_tb_verify_stale_
                   ? ", a cached texture was OUTDATED (the hit would have "
                     "skipped its load)"
                   : "");
      }
    }
  }
  if (index == UINT32_MAX || !xps360_tb_) {
    return;
  }
  Xps360TbEntry& e = xps360_tb_[index];
  // Anything that moved during the call (a load, an upload's usage change, a
  // watch firing on another thread): not stored, the next draw runs in full.
  // XPS360 ds3 B1: with per-texture generations only the texture-set
  // generation counts here; each bound texture's own one is taken below,
  // before its outdated check.
  if ((fine ? Xps360TbSetGen() : Xps360TbGen()) != gen0) {
    e.used_mask = 0;
    ++n[kTbRefusedGen];
    return;
  }
  const uint32_t hot_gen =
      xps360_stats::hot_generation.load(std::memory_order_relaxed);
  const bool hot_any =
      xps360_stats::hot_pages.load(std::memory_order_relaxed) != 0;
  const TextureBinding* const bindings = Xps360TbBindings();
  const uint32_t* const w0 =
      register_file().values + XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0;
  uint32_t mask = used_mask, i, k = 0;
  while (xe::bit_scan_forward(mask, &i)) {
    mask &= mask - 1;
    const TextureBinding& b = bindings[i];
    // XPS360 ds3 B1: the generations first (a watch firing after this read
    // moves them past the entry; one before it is seen as outdated below).
    const uint32_t tex_gen0 =
        b.texture ? b.texture->xps360_tb_tex_gen.load(std::memory_order_acquire)
                  : 0;
    const uint32_t tex_gen1 =
        b.texture_signed
            ? b.texture_signed->xps360_tb_tex_gen.load(std::memory_order_acquire)
            : 0;
    if (b.key.is_valid) {
      if (!b.texture && !b.texture_signed) {
        e.used_mask = 0;  // a failed create is retried by the full path
        ++n[kTbRefusedTexture];
        return;
      }
      if (IsBindingOutdatedForUse(b)) {
        e.used_mask = 0;
        ++n[kTbRefusedTexture];
        return;
      }
      const Texture* const textures[2] = {b.texture, b.texture_signed};
      for (const Texture* t : textures) {
        if (t && hot_any &&
            (t->xps360_hot || t->xps360_hot_generation != hot_gen)) {
          e.used_mask = 0;  // 2r hot pages: the full path hashes them
          ++n[kTbRefusedTexture];
          return;
        }
      }
    }
    Xps360TbSlot& s = e.slot[k++];
    std::memcpy(s.fetch, w0 + i * 6, sizeof(s.fetch));
    s.binding = b;
    s.views = vulkan_texture_bindings_[i];
    s.tex_gen[0] = tex_gen0;
    s.tex_gen[1] = tex_gen1;
  }
  e.used_mask = used_mask;
  e.fine = fine;
  e.gen = gen0;
  e.submission = Xps360TbSubmission();
  e.hot_key = hot_gen * 2u + uint32_t(hot_any);
  ++n[kTbStores];
}

void VulkanTextureCache::Xps360TbReport() {
  const uint64_t now = __builtin_ia32_rdtsc();
  const uint64_t frequency = xe::Clock::host_tick_frequency_platform();
  const uint64_t gen = Xps360TbGen();
  if (!xps360_tb_report_tick_) {
    xps360_tb_report_tick_ = now;
    xps360_tb_report_gen_ = gen;
    return;
  }
  if (now - xps360_tb_report_tick_ < frequency * 10) {
    return;
  }
  uint64_t* const n = xps360_tb_n_;
  if ((cvars::ps5_tb_stats || cvars::ps5_tb_cache) && n[kTbCalls]) {
    const double seconds =
        double(now - xps360_tb_report_tick_) / double(frequency);
    const double looked = double(n[kTbHits] + n[kTbMisses]);
    const double us_hit =
        n[kTbHitTimed] ? double(xps360_tb_hit_ticks_) * 1e6 /
                             double(frequency) / double(n[kTbHitTimed])
                       : 0.0;
    const double us_miss =
        n[kTbMissTimed] ? double(xps360_tb_miss_ticks_) * 1e6 /
                              double(frequency) / double(n[kTbMissTimed])
                        : 0.0;
    const double timed = double(n[kTbHitTimed] + n[kTbMissTimed]);
    const double us_avg =
        timed ? (us_hit * double(n[kTbHitTimed]) +
                 us_miss * double(n[kTbMissTimed])) /
                    timed
              : 0.0;
    XELOGI(
        "XPS360 TB texture bindings: last {:.1f} s: {:.0f} requests/s, hits "
        "{:.1f}% ({} of {} looked up; {} not cacheable: no textures, > {} "
        "slots or a trace), stored {}, not stored {} (texture cache changed "
        "during the call) + {} (outdated / hot / failed texture); "
        "RequestTextures a draw: hit {:.3f} us, full {:.3f} us, average "
        "{:.3f} us (1 in 16 timed); generation moved {:.0f}/s (cache {})",
        seconds, double(n[kTbCalls]) / seconds,
        looked ? 100.0 * double(n[kTbHits]) / looked : 0.0, n[kTbHits],
        uint64_t(looked), n[kTbOff], kXps360TbMaxSlots, n[kTbStores],
        n[kTbRefusedGen], n[kTbRefusedTexture], us_hit, us_miss, us_avg,
        double(gen - xps360_tb_report_gen_) / seconds,
        cvars::ps5_tb_cache ? "on" : "off");
  }
  std::memset(xps360_tb_n_, 0, sizeof(xps360_tb_n_));
  xps360_tb_hit_ticks_ = xps360_tb_miss_ticks_ = 0;
  xps360_tb_report_tick_ = now;
  xps360_tb_report_gen_ = gen;
}

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XE_PLATFORM_PS5
