/**
 * XPS360 at: async texture streaming (PLAN-ASYNC-TEXTURES.md, phases 0 + 3).
 *
 * Included by texture_cache.cc (file scope, after its cvars).
 *
 * A game that asks for hundreds of new textures in one frame (GTA IV
 * driving, Forza Horizon free roam) loads them all on the GPU thread before
 * that frame's draws: one long frame. With ps5_async_textures on (OFF by
 * default; per game in Game Options > Performance, "Async texture
 * streaming") the FIRST load of a plain texture waits once the GPU thread
 * has spent ps5_async_textures_budget_ms on texture loads in this frame: the
 * draw samples the null image (0,0,0,0) instead, and the texture loads at a
 * later draw (next frame's budget). After ps5_async_textures_max_frames
 * guest frames (or that many 1/60 s) on the placeholder it loads whatever
 * the budget says.
 *
 * Only plain, CPU-written textures ever wait (Xps360AtEligible): 2D, one
 * layer, wider and taller than 16, a colour format (8-bit RGBA / 565 / 1555 /
 * 4444 / DXT1-5 and their 16-bit expansions), at least
 * ps5_async_textures_min_kb, never loaded before, never sampled signed, not
 * a scaled resolve, not over a page the GPU wrote this session (resolves,
 * render-to-texture, memexport), and no scaled-resolve texture on the same
 * base page. Everything else (and every reload of a texture that already
 * has data) loads at once, as before.
 *
 * Measurement (always on, ~free): per frame the loads by kind (new plain =
 * would wait, new kept at once by the rules, GPU-written, reload), and every
 * 10 s an "XPS360 at" line with the frame-time histogram (1 ms buckets: p99
 * and stutters per minute are summed from it), deferrals, late loads and
 * forced loads. Stutter frames get an "XPS360 at stutter" line.
 */
#if XE_PLATFORM_PS5
DEFINE_bool(ps5_async_textures, false,
            "XPS360 at: async texture streaming. The first load of a big plain "
            "texture may wait a few frames (the draw shows nothing there) when "
            "the frame already spent its texture-load budget: fewer hitches "
            "where a game streams many textures at once. Per game (Game "
            "Options > Performance). Off by default.",
            "GPU");
DEFINE_double(ps5_async_textures_budget_ms, 2.0,
              "XPS360 at: GPU-thread time per frame for texture loads before "
              "new plain textures wait (ps5_async_textures).",
              "GPU");
DEFINE_uint32(ps5_async_textures_max_frames, 6,
              "XPS360 at: at most this many guest frames (or 1/60 s) on the "
              "placeholder; then the texture loads at once.",
              "GPU");
DEFINE_uint32(ps5_async_textures_min_kb, 64,
              "XPS360 at: smaller textures (base level) always load at once.",
              "GPU");

namespace xe {
namespace gpu {

namespace {
// GPU thread only.
struct Xps360AtCounts {
  uint32_t n[4] = {};   // 0 new plain, 1 new kept at once, 2 GPU-written, 3 reload
  uint64_t kb[4] = {};
  uint32_t deferred_textures = 0;  // first deferral of a texture
  uint32_t deferred_requests = 0;  // draw requests answered by the placeholder
  uint32_t late = 0;               // deferred textures loaded later
  uint32_t forced = 0;             // loaded at the cap, over the budget
  uint32_t max_wait_frames = 0;
  void Add(const Xps360AtCounts& o) {
    for (int i = 0; i < 4; ++i) {
      n[i] += o.n[i];
      kb[i] += o.kb[i];
    }
    deferred_textures += o.deferred_textures;
    deferred_requests += o.deferred_requests;
    late += o.late;
    forced += o.forced;
    max_wait_frames = std::max(max_wait_frames, o.max_wait_frames);
  }
};
Xps360AtCounts xps360_at_frame_counts, xps360_at_win_counts;
constexpr uint32_t kXps360AtBuckets = 301;  // 1 ms each, the last = 300+ ms
uint32_t xps360_at_hist[kXps360AtBuckets] = {};
uint64_t xps360_at_win_start = 0;
uint32_t xps360_at_win_frames = 0, xps360_at_win_stutters = 0,
         xps360_at_win_worst_us = 0;

bool Xps360AtColourFormat(xenos::TextureFormat f) {
  switch (f) {
    case xenos::TextureFormat::k_1_5_5_5:
    case xenos::TextureFormat::k_5_6_5:
    case xenos::TextureFormat::k_8_8_8_8:
    case xenos::TextureFormat::k_4_4_4_4:
    case xenos::TextureFormat::k_DXT1:
    case xenos::TextureFormat::k_DXT2_3:
    case xenos::TextureFormat::k_DXT4_5:
    case xenos::TextureFormat::k_8_8_8_8_AS_16_16_16_16:
    case xenos::TextureFormat::k_DXT1_AS_16_16_16_16:
    case xenos::TextureFormat::k_DXT2_3_AS_16_16_16_16:
    case xenos::TextureFormat::k_DXT4_5_AS_16_16_16_16:
      return true;
    default:
      return false;
  }
}
}  // namespace

// 0 = may wait, 1 = kept at once by the rules, 2 = GPU-written / resolve.
int TextureCache::Xps360AtEligible(const Texture& texture) const {
  const TextureKey& k = texture.key();
  if (k.scaled_resolve) return 2;
  const uint32_t base = k.base_page << 12, base_size = texture.GetGuestBaseSize();
  const uint32_t mips = k.mip_page << 12, mips_size = texture.GetGuestMipsSize();
  if ((base_size && Xps360GpuWroteRecently(base, base_size, UINT32_MAX)) ||
      (mips_size && Xps360GpuWroteRecently(mips, mips_size, UINT32_MAX))) {
    return 2;
  }
  auto same_page = xps360_by_base_page_.equal_range(uint32_t(k.base_page));
  for (auto it = same_page.first; it != same_page.second; ++it) {
    if (it->second != &texture && it->second->key().scaled_resolve) return 2;
  }
  if (texture.xps360_at_never || k.signed_separate ||
      k.dimension != xenos::DataDimension::k2DOrStacked ||
      k.GetDepthOrArraySize() != 1 || k.GetWidth() <= 16 ||
      k.GetHeight() <= 16 || !Xps360AtColourFormat(k.format) ||
      base_size < cvars::ps5_async_textures_min_kb * 1024u) {
    return 1;
  }
  return 0;
}

uint32_t TextureCache::Xps360AtFilter(Texture** textures, uint32_t n_textures) {
  const bool ctx = xps360_at_ctx_;
  const bool on = ctx && cvars::ps5_async_textures;
  // XPS360 pd: the clock and the budget window only while async is on (off,
  // nothing reads them; two clock reads per texture load batch saved).
  const uint64_t now = on ? xps360_stats::Ticks() : 0;
  const uint64_t freq = xe::Clock::host_tick_frequency_platform();
  const uint32_t frame = xps360_stats::frame.load(std::memory_order_relaxed);
  if (on && (frame != xps360_at_window_frame_ ||
             now - xps360_at_window_t0_ > freq / 60)) {
    xps360_at_window_frame_ = frame;
    xps360_at_window_t0_ = now;
    xps360_at_window_ticks_ = 0;
  }
  const uint64_t budget =
      uint64_t(std::max(0.0, double(cvars::ps5_async_textures_budget_ms)) *
               double(freq) / 1000.0);
  const uint32_t max_frames = cvars::ps5_async_textures_max_frames;
  Xps360AtCounts& c = xps360_at_frame_counts;
  uint32_t out = 0;
  for (uint32_t i = 0; i < n_textures; ++i) {
    Texture* t = textures[i];
    if (!t || (!t->base_outdated_lockless() && !t->mips_outdated_lockless())) {
      textures[out++] = t;
      continue;
    }
    int kind;
    bool may_wait = false;
    if (!t->xps360_at_loaded) {
      const int e = Xps360AtEligible(*t);
      may_wait = e == 0;
      kind = e;
    } else {
      kind = t->xps360_cpu_written ? 3 : 2;
    }
    if (on && may_wait) {
      const bool at_cap =
          t->xps360_at_pending &&
          (frame - t->xps360_at_since_frame >= max_frames ||
           now - t->xps360_at_since_ticks > freq * max_frames / 60);
      if (!at_cap && xps360_at_window_ticks_ >= budget) {
        if (!t->xps360_at_pending) {
          t->xps360_at_pending = true;
          t->xps360_at_since_frame = frame;
          t->xps360_at_since_ticks = now;
          ++c.deferred_textures;
        }
        ++c.deferred_requests;
        // No TB cache entry may keep this draw's placeholder binding.
        t->Xps360TbTexBump();
        Xps360TbBump();
        Xps360TbSetBump();
        continue;  // not loaded now: stays outdated, the draw shows null
      }
      if (at_cap) ++c.forced;
    }
    if (ctx) {
      ++c.n[kind];
      c.kb[kind] += (uint64_t(t->GetGuestBaseSize()) +
                     uint64_t(t->GetGuestMipsSize())) >> 10;
    }
    if (t->xps360_at_pending) {
      t->xps360_at_pending = false;
      ++c.late;
      c.max_wait_frames =
          std::max(c.max_wait_frames, frame - t->xps360_at_since_frame);
      t->Xps360TbTexBump();
      Xps360TbBump();
      Xps360TbSetBump();
    }
    t->xps360_at_loaded = true;
    textures[out++] = t;
  }
  return out;
}

void TextureCache::Xps360AtRebind(uint32_t used_texture_mask,
                                  uint32_t& bindings_changed) {
  uint32_t m = xps360_at_slots_ & used_texture_mask, index;
  while (xe::bit_scan_forward(m, &index)) {
    m = xe::clear_lowest_bit(m);
    const TextureBinding& b = texture_bindings_[index];
    const bool still =
        b.key.is_valid &&
        ((b.texture && b.texture->Xps360AtPlaceholder()) ||
         (b.texture_signed && b.texture_signed->Xps360AtPlaceholder()));
    if (!still) {
      // Loaded (or rebound): the real image view replaces the null one.
      bindings_changed |= UINT32_C(1) << index;
      xps360_at_slots_ &= ~(UINT32_C(1) << index);
    }
  }
}

TextureCache::Xps360AtTimer::Xps360AtTimer(TextureCache& cache)
    : cache_(cache),
      t0_(cvars::ps5_async_textures ? xps360_stats::Ticks() : 0) {}
TextureCache::Xps360AtTimer::~Xps360AtTimer() {
  if (t0_) {  // XPS360 pd: timed only while async is on
    cache_.xps360_at_window_ticks_ += xps360_stats::Ticks() - t0_;
  }
}

void Xps360AtSwap(uint32_t frame_us, bool stutter) {
  const Xps360AtCounts& f = xps360_at_frame_counts;
  if (stutter) {
    XELOGI(
        "XPS360 at stutter: frame {:.1f} ms: loads new plain {} ({} KB), new "
        "kept at once {} ({} KB), GPU-written {} ({} KB), reloads {} ({} KB); "
        "async {}: textures waiting {} (draw requests {}), loaded late {}, "
        "forced {}",
        frame_us / 1000.0, f.n[0], f.kb[0], f.n[1], f.kb[1], f.n[2], f.kb[2],
        f.n[3], f.kb[3], cvars::ps5_async_textures ? "on" : "off",
        f.deferred_textures, f.deferred_requests, f.late, f.forced);
  }
  xps360_at_win_counts.Add(f);
  xps360_at_frame_counts = Xps360AtCounts();
  ++xps360_at_hist[std::min<uint32_t>(frame_us / 1000, kXps360AtBuckets - 1)];
  ++xps360_at_win_frames;
  if (stutter) ++xps360_at_win_stutters;
  xps360_at_win_worst_us = std::max(xps360_at_win_worst_us, frame_us);
  const uint64_t now = xps360_stats::Ticks();
  const uint64_t freq = xe::Clock::host_tick_frequency_platform();
  if (!xps360_at_win_start) {
    xps360_at_win_start = now;
    return;
  }
  if (now - xps360_at_win_start < 10 * freq) return;
  uint32_t p99 = 0, seen = 0;
  const uint32_t at = xps360_at_win_frames - xps360_at_win_frames / 100;
  std::string hist;
  for (uint32_t i = 0; i < kXps360AtBuckets; ++i) {
    if (!xps360_at_hist[i]) continue;
    seen += xps360_at_hist[i];
    if (!p99 && seen >= at) p99 = i + 1;
    hist += fmt::format(" {}:{}", i, xps360_at_hist[i]);
  }
  const Xps360AtCounts& w = xps360_at_win_counts;
  XELOGI(
      "XPS360 at: 10 s: frames {}, p99 {} ms, worst {:.1f} ms, stutters {} | "
      "async {}: textures waiting {} (draw requests {}), loaded late {} (max "
      "{} frames), forced {} | loads: new plain {} ({} KB), new kept at once "
      "{} ({} KB), GPU-written {} ({} KB), reloads {} ({} KB) | ms:frames{}",
      xps360_at_win_frames, p99, xps360_at_win_worst_us / 1000.0,
      xps360_at_win_stutters, cvars::ps5_async_textures ? "on" : "off",
      w.deferred_textures, w.deferred_requests, w.late, w.max_wait_frames,
      w.forced, w.n[0], w.kb[0], w.n[1], w.kb[1], w.n[2], w.kb[2], w.n[3],
      w.kb[3], hist);
  xps360_at_win_counts = Xps360AtCounts();
  std::memset(xps360_at_hist, 0, sizeof(xps360_at_hist));
  xps360_at_win_frames = xps360_at_win_stutters = xps360_at_win_worst_us = 0;
  xps360_at_win_start = now;
}

}  // namespace gpu
}  // namespace xe
#endif  // XE_PLATFORM_PS5
