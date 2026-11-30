/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/gpu/texture_cache.h"
#include "xenia/base/xps360_stats.h"  // XPS360 2r
#include "xenia/base/xps360_manifest.h"  // XPS360 5a include
#include "xenia/base/xps360_timeline.h"  // XPS360 5y include
#include "xenia/base/xxhash.h"

#include "xenia/base/clock.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/math.h"
#include "xenia/base/profiling.h"
#include "xenia/gpu/gpu_flags.h"
#include "xenia/gpu/shared_memory.h"

#if XE_PLATFORM_PS5
DECLARE_uint32(ps5_texture_count_cap);  // XPS360 3f (app_ps5)
DEFINE_bool(ps5_7k_protect_batch, true,  // XPS360 7k cvar
            "XPS360 7k: write-watch protections of zero-copy texture loads are "
            "gathered and given to the kernel as few calls before the GPU "
            "thread submits (outside the global lock). false = one system "
            "call per protection at load time, as before.",
            "GPU");
DEFINE_bool(ps5_hot_hash_spans, true,  // XPS360 7c spans cvar
            "XPS360 7c: the hot-page hash of a texture covers only its bytes "
            "inside hot (unprotected) 16 KiB host pages; the rest keeps its "
            "watch. Off: the whole texture is hashed (6r).",
            "GPU");
DEFINE_bool(ps5_hot_recheck, true,  // XPS360 6r recheck cvar
            "XPS360 6r: textures over hot (unwatched, 2r) pages are re-hashed "
            "once per guest frame while bound, not only when loaded, and a "
            "hot page makes its whole 16 KiB host page hot.",
            "GPU");
DEFINE_bool(ps5_texture_slot_memo, true,  // XPS360 6n slot memo cvar
            "XPS360 6n: per fetch slot, remember the last 4 fetch constants' "
            "decoded binding and textures.",
            "GPU");
DEFINE_bool(ps5_5x_measure, false,  // XPS360 6n 5x off
            "XPS360 5x: per-draw texture/constant measurement counters (a memo "
            "table compare per re-keyed slot, atomics, clock reads).",
            "GPU");
DEFINE_uint32(ps5_texture_cap_keep_ms, 3000,  // XPS360 5q
              "XPS360 5q: textures used within this many ms are not "
              "evicted by ps5_texture_count_cap (until 2x the cap).",
              "GPU");
#endif
#include "xenia/gpu/xps360_async_tex.inc"  // XPS360 at include

DEFINE_bool(log_samplers, false,
            "Log the sampler parameters each backend derives from a fetch "
            "constant.",
            "GPU.Debug");

DEFINE_bool(log_texture_loads, false,
            "Log every texture upload with its guest key and the load "
            "shader the backend picked for it.",
            "GPU.Debug");

DEFINE_int32(
    draw_resolution_scale_x, 1,
    "Integer pixel width scale used for scaling the rendering resolution "
    "opaquely to the game.\n"
    "Values from 1 to 7 may be supported, depending on device capabilities. "
    "Requires sparse binding (Vulkan) or tiled resources (D3D12) for scales "
    "above 1x1. The emulator will automatically clamp to the maximum supported "
    "scale if the requested value exceeds device limits.\n"
    "Various effects and parts of game rendering pipelines may work "
    "incorrectly as pixels become ambiguous from the game's perspective and "
    "because half-pixel offset (which normally doesn't affect coverage when "
    "MSAA isn't used) becomes full-pixel.",
    "GPU");
DEFINE_int32(
    draw_resolution_scale_y, 1,
    "Integer pixel width scale used for scaling the rendering resolution "
    "opaquely to the game.\n"
    "See draw_resolution_scale_x for more information.",
    "GPU");
DEFINE_uint32(
    texture_cache_memory_limit_soft, 384,
    "Maximum host texture memory usage (in megabytes) above which old textures "
    "will be destroyed.",
    "GPU.Debug");
DEFINE_uint32(
    texture_cache_memory_limit_soft_lifetime, 30,
    "Seconds a texture should be unused to be considered old enough to be "
    "deleted if texture memory usage exceeds texture_cache_memory_limit_soft.",
    "GPU.Debug");
DEFINE_uint32(
    texture_cache_memory_limit_hard, 768,
    "Maximum host texture memory usage (in megabytes) above which textures "
    "will be destroyed as soon as possible.",
    "GPU.Debug");
DEFINE_uint32(
    texture_cache_memory_limit_render_to_texture, 24,
    "Part of the host texture memory budget (in megabytes) that will be scaled "
    "by the current drawing resolution scale.\n"
    "If texture_cache_memory_limit_soft, for instance, is 384, and this is 24, "
    "it will be assumed that the game will be using roughly 24 MB of "
    "render-to-texture (resolve) targets and 384 - 24 = 360 MB of regular "
    "textures - so with 2x2 resolution scaling, the soft limit will be 360 + "
    "96 MB, and with 3x3, it will be 360 + 216 MB.",
    "GPU.Debug");
DEFINE_bool(tiled_shared_memory, true,
            "Enable tiled/sparse resources for efficient large address space "
            "support. Disable for graphics debugger compatibility.",
            "GPU.Debug");

namespace xe {
namespace gpu {

const TextureCache::LoadShaderInfo
    TextureCache::load_shader_info_[kLoadShaderCount] = {
        {1, 4},   // k8bpb
        {2, 4},   // k16bpb
        {4, 3},   // k32bpb
        {8, 2},   // k64bpb
        {16, 1},  // k128bpb
        {2, 4},   // kR5G5B5A1ToB5G5R5A1
        {2, 4},   // kR5G6B5ToB5G6R5
        {2, 4},   // kR5G5B6ToB5G6R5WithRBGASwizzle
        {2, 4},   // kRGBA4ToBGRA4
        {2, 4},   // kRGBA4ToARGB4
        {4, 3},   // kGBGR8ToGRGB8
        {8, 3},   // kGBGR8ToRGB8
        {4, 3},   // kBGRG8ToRGBG8
        {8, 3},   // kBGRG8ToRGB8
        {8, 3},   // kR10G11B11ToRGBA16
        {8, 3},   // kR10G11B11ToRGBA16SNorm
        {8, 3},   // kR11G11B10ToRGBA16
        {8, 3},   // kR11G11B10ToRGBA16SNorm
        {2, 4},   // kR16UNormToFloat
        {2, 4},   // kR16SNormToFloat
        {4, 3},   // kRG16UNormToFloat
        {4, 3},   // kRG16SNormToFloat
        {8, 2},   // kRGBA16UNormToFloat
        {8, 2},   // kRGBA16SNormToFloat
        {4, 2},   // kDXT1ToRGBA8
        {4, 1},   // kDXT3ToRGBA8
        {4, 1},   // kDXT5ToRGBA8
        {2, 1},   // kDXNToRG8
        {1, 2},   // kDXT3A
        {2, 2},   // kDXT3AAs1111ToBGRA4
        {2, 2},   // kDXT3AAs1111ToARGB4
        {1, 2},   // kDXT5AToR8
        {2, 2},   // kCTX1
        {4, 3},   // kDepthUnorm
        {4, 3},   // kDepthFloat
};

TextureCache::TextureCache(const RegisterFile& register_file,
                           SharedMemory& shared_memory,
                           TraceWriter* trace_writer,
                           uint32_t draw_resolution_scale_x,
                           uint32_t draw_resolution_scale_y)
    : register_file_(register_file),
      shared_memory_(shared_memory),
      trace_writer_(trace_writer),
      draw_resolution_scale_x_(draw_resolution_scale_x),
      draw_resolution_scale_y_(draw_resolution_scale_y),
      draw_resolution_scale_x_divisor_(draw_resolution_scale_x),
      draw_resolution_scale_y_divisor_(draw_resolution_scale_y) {
  assert_true(draw_resolution_scale_x >= 1);
  assert_true(draw_resolution_scale_x <= kMaxDrawResolutionScaleAlongAxis);
  assert_true(draw_resolution_scale_y >= 1);
  assert_true(draw_resolution_scale_y <= kMaxDrawResolutionScaleAlongAxis);

  if (draw_resolution_scale_x > 1 || draw_resolution_scale_y > 1) {
    constexpr uint32_t kScaledResolvePageDwordCount =
        SharedMemory::kBufferSize / 4096 / 32;
    scaled_resolve_pages_ =
        std::unique_ptr<uint32_t[]>(new uint32_t[kScaledResolvePageDwordCount]);
    std::memset(scaled_resolve_pages_.get(), 0,
                kScaledResolvePageDwordCount * sizeof(uint32_t));
    std::memset(scaled_resolve_pages_l2_, 0, sizeof(scaled_resolve_pages_l2_));
    scaled_resolve_global_watch_handle_ = shared_memory.RegisterGlobalWatch(
        ScaledResolveGlobalWatchCallbackThunk, this);
  }
}

TextureCache::~TextureCache() {
  DestroyAllTextures(true);

  if (scaled_resolve_global_watch_handle_) {
    shared_memory().UnregisterGlobalWatch(scaled_resolve_global_watch_handle_);
  }
}

bool TextureCache::GetConfigDrawResolutionScale(uint32_t& x_out,
                                                uint32_t& y_out) {
  uint32_t config_x =
      uint32_t(std::max(INT32_C(1), cvars::draw_resolution_scale_x));
  uint32_t config_y =
      uint32_t(std::max(INT32_C(1), cvars::draw_resolution_scale_y));

  uint32_t clamped_x = std::min(kMaxDrawResolutionScaleAlongAxis, config_x);
  uint32_t clamped_y = std::min(kMaxDrawResolutionScaleAlongAxis, config_y);
  x_out = clamped_x;
  y_out = clamped_y;
  return clamped_x == config_x && clamped_y == config_y;
}

bool TextureCache::ClampDrawResolutionScaleToMaxSupported(
    uint32_t& scale_x, uint32_t& scale_y, bool sparse_bind_supported,
    uint32_t virtual_address_bits_per_resource) {
  // Without sparse/tiled resource support, resolution scaling is not possible
  // because the scaled address space exceeds what simple buffers can handle.
  if (!sparse_bind_supported) {
    bool was_clamped = scale_x > 1 || scale_y > 1;
    scale_x = 1;
    scale_y = 1;
    return !was_clamped;
  }

  // With sparse binding, limit based on virtual address space if specified.
  bool was_clamped = false;
  if (virtual_address_bits_per_resource > 0) {
    while (scale_x > 1 || scale_y > 1) {
      uint64_t highest_scaled_address =
          uint64_t(SharedMemory::kBufferSize) * (scale_x * scale_y) - 1;
      if (uint32_t(64) - xe::lzcnt(highest_scaled_address) <=
          virtual_address_bits_per_resource) {
        break;
      }
      // When reducing from a square size, prefer decreasing the horizontal
      // resolution as vertical resolution difference is visible more clearly in
      // perspective.
      was_clamped = true;
      if (scale_x >= scale_y) {
        --scale_x;
      } else {
        --scale_y;
      }
    }
  }

  return !was_clamped;
}

void TextureCache::LogSamplerParameters(uint32_t fetch_constant,
                                        uint32_t packed) const {
  if (!cvars::log_samplers) {
    return;
  }
  XELOGI(
      "log_samplers: fetch {}, value 0x{:08X}, clamp {}/{}/{}, border {}, "
      "linear mag {} min {} mip {}, aniso {}, mip min level {}, base map {}",
      fetch_constant, packed, packed & 0x7, (packed >> 3) & 0x7,
      (packed >> 6) & 0x7, (packed >> 9) & 0x3, (packed >> 11) & 0x1,
      (packed >> 12) & 0x1, (packed >> 13) & 0x1, (packed >> 14) & 0x7,
      (packed >> 17) & 0xF, (packed >> 21) & 0x1);
}

void TextureCache::LogTextureLoad(const TextureKey& key, uint32_t load_shader,
                                  bool load_base, bool load_mips) const {
  if (!cvars::log_texture_loads) {
    return;
  }
  XELOGI(
      "log_texture_loads: base 0x{:08X} mips 0x{:08X}, {}x{}x{}, {} mips, "
      "{}, pitch {}, {}{}{}, load shader {}, loading {}{}",
      key.base_page << 12, key.mip_page << 12, key.width_minus_1 + 1,
      key.height_minus_1 + 1, key.depth_or_array_size_minus_1 + 1,
      key.mip_max_level + 1, FormatInfo::GetName(key.format), key.pitch,
      key.tiled ? "tiled" : "linear", key.packed_mips ? ", packed mips" : "",
      key.signed_separate ? ", signed" : "", load_shader,
      load_base ? "base" : "", load_mips ? " mips" : "");
}

void TextureCache::ClearCache() { DestroyAllTextures(); }

void TextureCache::CompletedSubmissionUpdated(
    uint64_t completed_submission_index) {
  xps360_completed_submission_.store(  // XPS360 6w2 race (completed)
      completed_submission_index, std::memory_order_relaxed);
  // If memory usage is too high, destroy unused textures.
  uint64_t current_time = xe::Clock::QueryHostUptimeMillis();
  // texture_cache_memory_limit_render_to_texture is assumed to be included in
  // texture_cache_memory_limit_soft and texture_cache_memory_limit_hard, at 1x,
  // so subtracting 1 from the scale.
  uint32_t limit_scaled_resolve_add_mb =
      cvars::texture_cache_memory_limit_render_to_texture *
      (draw_resolution_scale_x() * draw_resolution_scale_y() - 1);
  uint32_t limit_soft_mb =
      cvars::texture_cache_memory_limit_soft + limit_scaled_resolve_add_mb;
  uint32_t limit_hard_mb =
      cvars::texture_cache_memory_limit_hard + limit_scaled_resolve_add_mb;
  uint32_t limit_soft_lifetime =
      cvars::texture_cache_memory_limit_soft_lifetime * 1000;
  bool destroyed_any = false;
#if XE_PLATFORM_PS5
  // XPS360 3f: over the cap, evict LRU textures down to cap - 1/16 (so the
  // bindings aren't reset every submission), ignoring the soft lifetime.
  const size_t xps360_cap = cvars::ps5_texture_count_cap;
  const size_t xps360_cap_target =
      (xps360_cap && textures_.size() > xps360_cap) ? xps360_cap - xps360_cap / 16
                                                    : SIZE_MAX;
  {
    static uint64_t xps360_count_log_time = 0;
    if (current_time - xps360_count_log_time >= 10000) {
      xps360_count_log_time = current_time;
      XELOGI("XPS360 textures: {} (cap {}), host {} MB, evicted by cap {}, "
             "mem recycle reused {} new {}",
             textures_.size(), xps360_cap,
             textures_total_host_memory_usage_ >> 20,
             xps360_stats::textures_evicted_by_cap.load(
                 std::memory_order_relaxed),
             xps360_stats::mem_recycle_hits.load(std::memory_order_relaxed),
             xps360_stats::mem_recycle_misses.load(std::memory_order_relaxed));
    }
  }
#endif
  while (texture_used_first_ != nullptr) {
    uint64_t total_host_memory_usage_mb =
        (textures_total_host_memory_usage_ + ((UINT32_C(1) << 20) - 1)) >> 20;
    bool limit_hard_exceeded = total_host_memory_usage_mb > limit_hard_mb;
#if XE_PLATFORM_PS5
    bool xps360_over_cap = textures_.size() > xps360_cap_target;
    // XPS360 5q cap keep: a texture used in the last few seconds stays (it is
    // still in view) unless the count is past twice the cap.
    if (xps360_over_cap && textures_.size() <= size_t(xps360_cap) * 2 &&
        texture_used_first_->last_usage_time() +
                cvars::ps5_texture_cap_keep_ms >
            current_time) {
      xps360_over_cap = false;
      static uint64_t xps360_keep_log_time = 0;
      if (current_time - xps360_keep_log_time >= 10000) {
        xps360_keep_log_time = current_time;
        XELOGI("XPS360 textures: kept over cap: {} textures, oldest used {} ms "
               "ago",
               textures_.size(),
               current_time - texture_used_first_->last_usage_time());
      }
    }
    limit_hard_exceeded |= xps360_over_cap;  // XPS360 3f
#endif
    if (total_host_memory_usage_mb <= limit_soft_mb && !limit_hard_exceeded) {
      break;
    }
    Texture* texture = texture_used_first_;
    if (texture->last_usage_submission_index() > completed_submission_index) {
      break;
    }
    if (!limit_hard_exceeded &&
        (texture->last_usage_time() + limit_soft_lifetime) > current_time) {
      break;
    }
    if (!destroyed_any) {
      destroyed_any = true;
      // The texture being destroyed might have been bound in the previous
      // submissions, and nothing has overwritten the binding yet, so completion
      // of the submission where the texture was last actually used on the GPU
      // doesn't imply that it's not bound currently. Reset bindings if
      // any texture has been destroyed.
      ResetTextureBindings();
    }
    // Remove the texture from the map and destroy it via its unique_ptr.
    auto found_texture_it = textures_.find(texture->key());
    assert_true(found_texture_it != textures_.end());
    if (found_texture_it != textures_.end()) {
      assert_true(found_texture_it->second.get() == texture);
#if XE_PLATFORM_PS5
      {  // XPS360 5g: clear the destroyed texture's memo slot only
        XPS360TextureMemo& m = xps360_texture_memo_
            [TextureKey::Hasher{}(texture->key()) & (kXps360MemoSlots - 1)];
        if (m.texture == texture) m.texture = nullptr;
      }
      for (auto& xps360_slot : xps360_slot_memo_) {  // XPS360 6n slot memo drop
        for (Xps360SlotMemoEntry& e : xps360_slot) {
          if (e.texture == texture) e.texture = nullptr;
          if (e.texture_signed == texture) e.texture_signed = nullptr;
        }
      }
      if (xps360_over_cap) {
        xps360_stats::Add(xps360_stats::textures_evicted_by_cap, 1);  // 3f
      }
#endif
#if XE_PLATFORM_PS5
      {  // XPS360 7c rtt index drop
        auto range = xps360_by_base_page_.equal_range(texture->key().base_page);
        for (auto it = range.first; it != range.second; ++it) {
          if (it->second == texture) {
            xps360_by_base_page_.erase(it);
            break;
          }
        }
      }
#endif
      textures_.erase(found_texture_it);
      // `texture` is invalid now.
    }
  }
  if (destroyed_any) {
    COUNT_profile_set("gpu/texture_cache/textures", textures_.size());
  }
}

void TextureCache::BeginSubmission(uint64_t new_submission_index) {
  assert_true(new_submission_index > current_submission_index_);
  current_submission_index_ = new_submission_index;
  current_submission_time_ = xe::Clock::QueryHostUptimeMillis();
}

void TextureCache::BeginFrame() {
  // In case there was a failure to create something in the previous frame, make
  // sure bindings are reset so a new attempt will surely be made if the texture
  // is requested again.
  ResetTextureBindings();
}

void TextureCache::MarkRangeAsResolved(uint32_t start_unscaled,
                                       uint32_t length_unscaled,
                                       bool resolution_scaled) {
  if (length_unscaled == 0) {
    return;
  }
  start_unscaled &= 0x1FFFFFFF;
  length_unscaled = std::min(length_unscaled, 0x20000000 - start_unscaled);

  if (IsDrawResolutionScaled()) {
    uint32_t page_first = start_unscaled >> 12;
    uint32_t page_last = (start_unscaled + length_unscaled - 1) >> 12;
    uint32_t block_first = page_first >> 5;
    uint32_t block_last = page_last >> 5;
    auto global_lock = global_critical_region_.Acquire();
    for (uint32_t i = block_first; i <= block_last; ++i) {
      uint32_t add_bits = UINT32_MAX;
      if (i == block_first) {
        add_bits &= ~((UINT32_C(1) << (page_first & 31)) - 1);
      }
      if (i == block_last && (page_last & 31) != 31) {
        add_bits &= (UINT32_C(1) << ((page_last & 31) + 1)) - 1;
      }
      if (resolution_scaled) {
        scaled_resolve_pages_[i] |= add_bits;
        scaled_resolve_pages_l2_[i >> 6] |= UINT64_C(1) << (i & 63);
      } else {
        // Native resolve data is in shared memory.
        // Clear the same way the CPU write watch does.
        scaled_resolve_pages_[i] &= ~add_bits;
        if (!scaled_resolve_pages_[i]) {
          scaled_resolve_pages_l2_[i >> 6] &= ~(UINT64_C(1) << (i & 63));
        }
      }
    }
#if XE_PLATFORM_PS5
    Xps360TbBump();  // XPS360 TB scaled marks
    Xps360TbSetBump();  // XPS360 ds3 B1 set (scaled marks)
#endif
    // What the shared memory buffer holds here isn't any earlier resolve's
    // output anymore. A scaled resolve mirrored there is recorded again after.
    for (auto it = scaled_resolve_extents_.begin();
         it != scaled_resolve_extents_.end() && it->first <= page_last;) {
      if (it->second >= page_first) {
        it = scaled_resolve_extents_.erase(it);
      } else {
        ++it;
      }
    }
  }

  // Invalidate textures. Toggling individual textures between scaled and
  // unscaled also relies on invalidation through shared memory.
  shared_memory().RangeWrittenByGpu(start_unscaled, length_unscaled);
}

void TextureCache::MarkScaledResolveMirrored(uint32_t start_unscaled,
                                             uint32_t length_unscaled) {
  if (!IsDrawResolutionScaled() || !length_unscaled) {
    return;
  }
  start_unscaled &= 0x1FFFFFFF;
  length_unscaled = std::min(length_unscaled, 0x20000000 - start_unscaled);
  uint32_t page_first = start_unscaled >> 12;
  uint32_t page_last = (start_unscaled + length_unscaled - 1) >> 12;
  auto global_lock = global_critical_region_.Acquire();
  // Past the limit, a CPU write unmarks only the pages it writes.
  if (scaled_resolve_extents_.size() >= kMaxScaledResolveExtents) {
    scaled_resolve_extents_.clear();
  }
  // Resolves at one base with different extents, like a downsampling chain,
  // keep the largest.
  auto extent = scaled_resolve_extents_.try_emplace(page_first, page_last);
  extent.first->second = std::max(extent.first->second, page_last);
}

uint32_t TextureCache::GuestToHostSwizzle(uint32_t guest_swizzle,
                                          uint32_t host_format_swizzle) {
  uint32_t host_swizzle = 0;
  for (uint32_t i = 0; i < 4; ++i) {
    uint32_t guest_swizzle_component = (guest_swizzle >> (3 * i)) & 0b111;
    uint32_t host_swizzle_component;
    if (guest_swizzle_component >= xenos::XE_GPU_TEXTURE_SWIZZLE_0) {
      // Get rid of 6 and 7 values (to prevent host GPU errors if the game has
      // something broken) the simple way - by changing them to 4 (0) and 5 (1).
      host_swizzle_component = guest_swizzle_component & 0b101;
    } else {
      host_swizzle_component =
          (host_format_swizzle >> (3 * guest_swizzle_component)) & 0b111;
    }
    host_swizzle |= host_swizzle_component << (3 * i);
  }
  return host_swizzle;
}

void TextureCache::RequestTextures(uint32_t used_texture_mask) {
  const auto& regs = register_file();

  // Clear the aggregate flag, but invalidate only actually used outdated
  // bindings below to avoid resyncing all slots on unrelated texture updates.
  {
    SCOPE_profile_cpu_i("gpu", "TextureCache::InvalidateOutdatedBindings");
    texture_became_outdated_.exchange(false, std::memory_order_acquire);
#if XE_PLATFORM_PS5
    if (cvars::ps5_5x_measure) {  // XPS360 6n 5x gate a
    xps360_stats::Add(xps360_stats::x5_tex_calls, 1);  // XPS360 5x measure
    xps360_stats::Add(xps360_stats::x5_slots_used,
                      uint64_t(__builtin_popcount(used_texture_mask)));
    }
#endif
#if XE_PLATFORM_PS5
    // XPS360 6r recheck: in-sync textures over hot pages have no watch to
    // mark them outdated; hash them once a guest frame.
    if (cvars::ps5_hot_recheck &&
        xps360_stats::hot_pages.load(std::memory_order_relaxed)) {
      const uint32_t xps360_frame =
          xps360_stats::frame.load(std::memory_order_relaxed);
      uint32_t xps360_in_sync = used_texture_mask & texture_bindings_in_sync_;
      uint32_t xps360_index;
      while (xe::bit_scan_forward(xps360_in_sync, &xps360_index)) {
        xps360_in_sync = xe::clear_lowest_bit(xps360_in_sync);
        const TextureBinding& xps360_binding = texture_bindings_[xps360_index];
        Texture* const xps360_textures[2] = {xps360_binding.texture,
                                             xps360_binding.texture_signed};
        for (Texture* xps360_texture : xps360_textures) {
          if (xps360_texture &&
              xps360_texture->xps360_recheck_frame != xps360_frame) {
            xps360_texture->xps360_recheck_frame = xps360_frame;
            Xps360HotCheck(*xps360_texture);
          }
        }
      }
    }
#endif
    InvalidateUsedOutdatedBindings(used_texture_mask);
  }

  // Update the texture keys and the textures.
  uint32_t bindings_changed = 0;
  uint32_t textures_remaining = used_texture_mask & ~texture_bindings_in_sync_;
  uint32_t index = 0;

  Texture* textures_to_load[64];  // max bits = 32, can be unsigned + signed
                                  // means max array size = 64
  uint32_t num_textures_to_load = 0;
  // Textures bound to multiple fetch constants are only loaded once.
  auto queue_texture_to_load = [&](Texture* texture) {
    for (uint32_t i = 0; i < num_textures_to_load; ++i) {
      if (textures_to_load[i] == texture) {
        return;
      }
    }
    textures_to_load[num_textures_to_load++] = texture;
  };
  {
    SCOPE_profile_cpu_i("gpu", "TextureCache::UpdateBindingKeys");
    while (xe::bit_scan_forward(textures_remaining, &index)) {
      uint32_t index_bit = UINT32_C(1) << index;
      textures_remaining = xe::clear_lowest_bit(textures_remaining);
      TextureBinding& binding = texture_bindings_[index];
      xenos::xe_gpu_texture_fetch_t fetch = regs.GetTextureFetch(index);
#if XE_PLATFORM_PS5
      if (cvars::ps5_5x_measure) {  // XPS360 5x measure: re-keyed slot (6n gate b)
        xps360_stats::Add(xps360_stats::x5_slots_rekeyed, 1);
        static uint32_t xps360_x5_memo[1024][6];
        uint32_t w[6];
        std::memcpy(w, &fetch, sizeof(w));
        uint32_t h = w[0] * 0x9E3779B1u ^ w[1] * 0x85EBCA77u ^
                     w[2] * 0xC2B2AE3Du ^ w[3] * 0x27D4EB2Fu ^
                     w[4] * 0x165667B1u ^ w[5];
        h = (h ^ (h >> 15) ^ (h >> 23)) & 1023;
        if (!std::memcmp(xps360_x5_memo[h], w, sizeof(w))) {
          xps360_stats::Add(xps360_stats::x5_memo_hits, 1);
        } else {
          std::memcpy(xps360_x5_memo[h], w, sizeof(w));
        }
      }
#endif
      TextureKey old_key = binding.key;
      uint32_t old_integer_scale_bits = binding.integer_scale_bits;
      uint8_t old_swizzled_signs = binding.swizzled_signs;
      const bool binding_was_outdated =
          old_key.is_valid && IsBindingOutdatedForUse(binding);
#if XE_PLATFORM_PS5
      // XPS360 6n slot memo: these fetch words decoded before in this slot?
      Xps360SlotMemoEntry* xps360_sm = nullptr;
      const bool xps360_sm_on =
          cvars::ps5_texture_slot_memo && !IsDrawResolutionScaled();
      if (xps360_sm_on) {
        uint32_t w[6];
        std::memcpy(w, &fetch, sizeof(w));
        for (Xps360SlotMemoEntry& e : xps360_slot_memo_[index]) {
          if (e.valid && e.fetch[0] == w[0] && e.fetch[1] == w[1] &&
              e.fetch[2] == w[2] && e.fetch[3] == w[3] && e.fetch[4] == w[4] &&
              e.fetch[5] == w[5]) {
            xps360_sm = &e;
            break;
          }
        }
      }
      if (xps360_sm) {
        binding.key = xps360_sm->key;
        binding.swizzled_signs = xps360_sm->swizzled_signs;
      } else
#endif
      BindingInfoFromFetchConstant(fetch, binding.key, &binding.swizzled_signs);
      texture_bindings_in_sync_ |= index_bit;
      if (!binding.key.is_valid) {
        if (old_key.is_valid) {
          bindings_changed |= index_bit;
        }
        binding.Reset();
        continue;
      }
      uint32_t old_host_swizzle = binding.host_swizzle;
#if XE_PLATFORM_PS5
      if (xps360_sm) {  // XPS360 6n slot memo: decoded swizzle + scale
        binding.host_swizzle = xps360_sm->host_swizzle;
        binding.integer_scale_bits = xps360_sm->integer_scale_bits;
      } else {
#endif
      binding.host_swizzle =
          GuestToHostSwizzle(fetch.swizzle, GetHostFormatSwizzle(binding.key));
      binding.integer_scale_bits =
          GetIntegerScaleBits(fetch, binding.swizzled_signs);
#if XE_PLATFORM_PS5
        if (xps360_sm_on) {  // XPS360 6n slot memo: remember this decode
          xps360_sm = &xps360_slot_memo_[index]
                                        [xps360_slot_memo_next_[index]++ & 3];
          std::memcpy(xps360_sm->fetch, &fetch, sizeof(xps360_sm->fetch));
          xps360_sm->key = binding.key;
          xps360_sm->texture = nullptr;
          xps360_sm->texture_signed = nullptr;
          xps360_sm->host_swizzle = binding.host_swizzle;
          xps360_sm->integer_scale_bits = binding.integer_scale_bits;
          xps360_sm->swizzled_signs = binding.swizzled_signs;
          xps360_sm->valid = 1;
        }
      }
#endif

      // Check if need to load the unsigned and the signed versions of the
      // texture (if the format is emulated with different host bit
      // representations for signed and unsigned - otherwise only the unsigned
      // one is loaded).
      bool key_changed = binding.key != old_key;
#if XE_PLATFORM_PS5
      if (key_changed && cvars::ps5_5x_measure) {  // XPS360 5x measure: key changed (6n gate c)
        xps360_stats::Add(xps360_stats::x5_key_changed, 1);
      }
#endif
      bool any_sign_was_not_signed =
          texture_util::IsAnySignNotSigned(old_swizzled_signs);
      bool any_sign_was_signed =
          texture_util::IsAnySignSigned(old_swizzled_signs);
      bool any_sign_is_not_signed =
          texture_util::IsAnySignNotSigned(binding.swizzled_signs);
      bool any_sign_is_signed =
          texture_util::IsAnySignSigned(binding.swizzled_signs);
      if (key_changed || binding.integer_scale_bits != old_integer_scale_bits ||
          binding.host_swizzle != old_host_swizzle ||
          any_sign_is_not_signed != any_sign_was_not_signed ||
          any_sign_is_signed != any_sign_was_signed) {
        bindings_changed |= index_bit;
      }
      bool load_unsigned_data = false, load_signed_data = false;
      if (IsSignedVersionSeparateForFormat(binding.key)) {
        // Can reuse previously loaded unsigned/signed versions if the key is
        // the same and the texture was previously bound as unsigned/signed
        // respectively (checking the previous values of signedness rather than
        // binding.texture != nullptr and binding.texture_signed != nullptr also
        // prevents repeated attempts to load the texture if it has failed to
        // load).
        if (any_sign_is_not_signed) {
          if (key_changed || !any_sign_was_not_signed) {
#if XE_PLATFORM_PS5
            binding.texture =  // XPS360 6n slot memo (unsigned, separate)
                Xps360SlotMemoTexture(xps360_sm, binding.key, false);
#else
            binding.texture = FindOrCreateTexture(binding.key);
#endif
            load_unsigned_data = true;
          } else if (binding_was_outdated && binding.texture != nullptr) {
            // Fetch constants unchanged but watched guest memory changed -
            // force a data upload against the same Texture*.
            load_unsigned_data = true;
          }
        } else {
          binding.texture = nullptr;
        }
        if (any_sign_is_signed) {
          if (key_changed || !any_sign_was_signed) {
            TextureKey signed_key = binding.key;
            signed_key.signed_separate = 1;
#if XE_PLATFORM_PS5
            binding.texture_signed =  // XPS360 6n slot memo (signed)
                Xps360SlotMemoTexture(xps360_sm, signed_key, true);
#else
            binding.texture_signed = FindOrCreateTexture(signed_key);
#endif
            load_signed_data = true;
          } else if (binding_was_outdated &&
                     binding.texture_signed != nullptr) {
            load_signed_data = true;
          }
        } else {
          binding.texture_signed = nullptr;
        }
      } else {
        // Same resource for both unsigned and signed, but descriptor formats
        // may be different.
        if (key_changed) {
#if XE_PLATFORM_PS5
          binding.texture =  // XPS360 6n slot memo (shared)
              Xps360SlotMemoTexture(xps360_sm, binding.key, false);
#else
          binding.texture = FindOrCreateTexture(binding.key);
#endif
          load_unsigned_data = true;
        } else if (binding_was_outdated && binding.texture != nullptr) {
          load_unsigned_data = true;
        }
        binding.texture_signed = nullptr;
      }
      if (load_unsigned_data && binding.texture != nullptr) {
#if XE_PLATFORM_PS5
        if (texture_util::IsAnySignSigned(binding.swizzled_signs)) {
          binding.texture->xps360_at_never = true;  // XPS360 at signed
        }
#endif
        queue_texture_to_load(binding.texture);
      }
      if (load_signed_data && binding.texture_signed != nullptr) {
        queue_texture_to_load(binding.texture_signed);
      }
    }
  }

#if XE_PLATFORM_PS5
  xps360_at_ctx_ = true;  // XPS360 at ctx: loads for a draw may wait
#endif
  LoadTexturesData(textures_to_load, num_textures_to_load);
#if XE_PLATFORM_PS5
  xps360_at_ctx_ = false;
  if (xps360_at_slots_) {
    Xps360AtRebind(used_texture_mask, bindings_changed);  // XPS360 at rebind
  }
#endif

  if (bindings_changed) {
    SCOPE_profile_cpu_i("gpu", "TextureCache::UpdateTextureBindings");
    UpdateTextureBindingsImpl(bindings_changed);
  }

  RecordUsedTexturesInTrace(used_texture_mask);
}

void TextureCache::RecordUsedTexturesInTrace(uint32_t used_texture_mask) {
  SCOPE_profile_cpu_f("gpu");
  if (!trace_writer_ || !trace_writer_->is_open()) {
    return;
  }
  // Only ranges the shared memory actually uploads are recorded, so a texture
  // still resident from an earlier frame would never reach the trace. The
  // writer drops ranges it has already written.
  uint32_t textures_remaining = used_texture_mask;
  uint32_t index = 0;
  while (xe::bit_scan_forward(textures_remaining, &index)) {
    textures_remaining = xe::clear_lowest_bit(textures_remaining);
    const TextureBinding& binding = texture_bindings_[index];
    if (!binding.key.is_valid) {
      continue;
    }
    const Texture* texture =
        binding.texture ? binding.texture : binding.texture_signed;
    if (!texture) {
      continue;
    }
    if (binding.key.base_page) {
      trace_writer_->WriteMemoryReadCached(
          binding.key.base_page << 12,
          xe::align(texture->GetGuestBaseSize(), UINT32_C(16)));
    }
    if (binding.key.mip_page) {
      trace_writer_->WriteMemoryReadCached(
          binding.key.mip_page << 12,
          xe::align(texture->GetGuestMipsSize(), UINT32_C(16)));
    }
  }
}

bool TextureCache::AnyUsedTextureRequestWorkPending(
    uint32_t used_texture_mask) const {
  if (!used_texture_mask) {
    return false;
  }
  // Any used slot that is out of sync needs work.
  if (used_texture_mask & ~texture_bindings_in_sync_) {
    return true;
  }
  // Any in-sync slot whose backing texture data is outdated also needs work.
  uint32_t used_in_sync = used_texture_mask & texture_bindings_in_sync_;
  uint32_t index = 0;
  while (xe::bit_scan_forward(used_in_sync, &index)) {
    used_in_sync = xe::clear_lowest_bit(used_in_sync);
    const TextureBinding& binding = texture_bindings_[index];
    if (binding.key.is_valid && IsBindingOutdatedForUse(binding)) {
      return true;
    }
  }
  return false;
}

bool TextureCache::IsBindingOutdatedForUse(
    const TextureBinding& binding) const {
  auto is_texture_outdated = [](const Texture* texture) {
    return texture && (texture->base_outdated_lockless() ||
                       texture->mips_outdated_lockless());
  };
  return is_texture_outdated(binding.texture) ||
         is_texture_outdated(binding.texture_signed);
}

// Clears the in-sync bit for used slots whose backing texture data is stale so
// the main RequestTextures loop reprocesses them (re-binding the same Texture*
// with fresh data uploaded via LoadTexturesData). Only used-and-outdated slots
// are touched; non-used and clean slots keep their cached state.
void TextureCache::InvalidateUsedOutdatedBindings(uint32_t used_texture_mask) {
  uint32_t used_in_sync = used_texture_mask & texture_bindings_in_sync_;
  uint32_t index = 0;
  while (xe::bit_scan_forward(used_in_sync, &index)) {
    uint32_t index_bit = UINT32_C(1) << index;
    used_in_sync = xe::clear_lowest_bit(used_in_sync);
    const TextureBinding& binding = texture_bindings_[index];
    if (IsBindingOutdatedForUse(binding)) {
      texture_bindings_in_sync_ &= ~index_bit;
    }
  }
}

const char* TextureCache::TextureKey::GetLogDimensionName(
    xenos::DataDimension dimension) {
  switch (dimension) {
    case xenos::DataDimension::k1D:
      return "1D";
    case xenos::DataDimension::k2DOrStacked:
      return "2D";
    case xenos::DataDimension::k3D:
      return "3D";
    case xenos::DataDimension::kCube:
      return "cube";
    default:
      assert_unhandled_case(dimension);
      return "unknown";
  }
}

void TextureCache::TextureKey::LogAction(const char* action) const {
  XELOGGPU(
      "{} {} {}{}x{}x{} {} {} texture with {} {}packed mip level{}, "
      "base at 0x{:08X} (pitch {}), mips at 0x{:08X}",
      action, tiled ? "tiled" : "linear", scaled_resolve ? "scaled " : "",
      GetWidth(), GetHeight(), GetDepthOrArraySize(), GetLogDimensionName(),
      FormatInfo::GetName(format), mip_max_level + 1, packed_mips ? "" : "un",
      mip_max_level != 0 ? "s" : "", base_page << 12, pitch << 5,
      mip_page << 12);
}

void TextureCache::Texture::LogAction(const char* action) const {
  XELOGGPU(
      "{} {} {}{}x{}x{} {} {} texture with {} {}packed mip level{}, "
      "base at 0x{:08X} (pitch {}, size 0x{:08X}), mips at 0x{:08X} (size "
      "0x{:08X})",
      action, key_.tiled ? "tiled" : "linear",
      key_.scaled_resolve ? "scaled " : "", key_.GetWidth(), key_.GetHeight(),
      key_.GetDepthOrArraySize(), key_.GetLogDimensionName(),
      FormatInfo::GetName(key_.format), key_.mip_max_level + 1,
      key_.packed_mips ? "" : "un", key_.mip_max_level != 0 ? "s" : "",
      key_.base_page << 12, key_.pitch << 5, GetGuestBaseSize(),
      key_.mip_page << 12, GetGuestMipsSize());
}

// The texture must be in the recent usage list. Place it in front now because
// after creation, the texture will likely be used immediately, and it should
// not be destroyed immediately after creation if dropping of old textures is
// performed somehow. The list is maintained by the Texture, not the
// TextureCache itself (unlike the `textures_` container).
TextureCache::Texture::Texture(TextureCache& texture_cache,
                               const TextureKey& key, bool track_usage)
    : texture_cache_(texture_cache),
      key_(key),
      guest_layout_(key.GetGuestLayout()),
      last_usage_submission_index_(texture_cache.current_submission_index_),
      last_usage_time_(texture_cache.current_submission_time_),
      used_previous_(track_usage ? texture_cache.texture_used_last_ : nullptr),
      used_next_(nullptr),
      in_usage_list_(track_usage) {
  if (track_usage) {
    if (texture_cache.texture_used_last_) {
      texture_cache.texture_used_last_->used_next_ = this;
    } else {
      texture_cache.texture_used_first_ = this;
    }
    texture_cache.texture_used_last_ = this;
  }

  // Never try to upload data that doesn't exist.
  base_outdated_ = guest_layout().base.level_data_extent_bytes != 0;
  mips_outdated_ = guest_layout().mips_total_extent_bytes != 0;
}

TextureCache::Texture::~Texture() {
  {
    // A watch fired by a guest thread unlinks its range and clears the handle
    // under the global lock, so check the handles under it too, or a stale
    // range would be unlinked twice, corrupting the watch free lists.
    auto global_lock = xe::global_critical_region::Acquire();
    if (mips_watch_handle_) {
      texture_cache().shared_memory().UnwatchMemoryRange(mips_watch_handle_);
    }
    if (base_watch_handle_) {
      texture_cache().shared_memory().UnwatchMemoryRange(base_watch_handle_);
    }
  }

  // Only remove from usage list if we were added to it (track_usage=true).
  if (in_usage_list_) {
    if (used_previous_) {
      used_previous_->used_next_ = used_next_;
    } else {
      texture_cache_.texture_used_first_ = used_next_;
    }
    if (used_next_) {
      used_next_->used_previous_ = used_previous_;
    } else {
      texture_cache_.texture_used_last_ = used_previous_;
    }
  }

  texture_cache_.UpdateTexturesTotalHostMemoryUsage(0, host_memory_usage_);
}

bool TextureCache::Texture::MakeUpToDateAndWatch(
    const global_unique_lock_type& global_lock) {
  SharedMemory& shared_memory = texture_cache().shared_memory();
  const bool watch_base = base_outdated_;
  const bool watch_mips = mips_outdated_;
  assert_true(global_lock.owns_lock());
  if (watch_base &&
      !shared_memory.IsRangeValid(
          key().base_page << 12, xe::align(GetGuestBaseSize(), UINT32_C(16)))) {
    return false;
  }
  if (watch_mips &&
      !shared_memory.IsRangeValid(
          key().mip_page << 12, xe::align(GetGuestMipsSize(), UINT32_C(16)))) {
    return false;
  }

  if (watch_base) {
    assert_not_zero(GetGuestBaseSize());
    base_outdated_ = false;
    base_watch_handle_ = shared_memory.WatchMemoryRange(
        key().base_page << 12, GetGuestBaseSize(), TextureCache::WatchCallback,
        this, nullptr, 0);
  }
  if (watch_mips) {
    assert_not_zero(GetGuestMipsSize());
    mips_outdated_ = false;
    mips_watch_handle_ = shared_memory.WatchMemoryRange(
        key().mip_page << 12, GetGuestMipsSize(), TextureCache::WatchCallback,
        this, nullptr, 1);
  }
  return true;
}

void TextureCache::Texture::MarkAsUsed() {
  // Textures not in usage tracking (track_usage=false) should not be linked.
  if (!in_usage_list_) {
    return;
  }
  assert_true(last_usage_submission_index_ <=
              texture_cache_.current_submission_index_);
  // This is called very frequently, don't relink unless needed for caching.
  if (last_usage_submission_index_ >=
      texture_cache_.current_submission_index_) {
    return;
  }
  last_usage_submission_index_ = texture_cache_.current_submission_index_;
  last_usage_time_ = texture_cache_.current_submission_time_;
  if (used_next_ == nullptr) {
    // Already the most recently used.
    return;
  }
  if (used_previous_ != nullptr) {
    used_previous_->used_next_ = used_next_;
  } else {
    texture_cache_.texture_used_first_ = used_next_;
  }
  used_next_->used_previous_ = used_previous_;
  used_previous_ = texture_cache_.texture_used_last_;
  used_next_ = nullptr;
  texture_cache_.texture_used_last_->used_next_ = this;
  texture_cache_.texture_used_last_ = this;
}

void TextureCache::Texture::WatchCallback(
    [[maybe_unused]] const global_unique_lock_type& global_lock, bool is_mip) {
  if (is_mip) {
    assert_not_zero(GetGuestMipsSize());
    mips_outdated_ = true;
    mips_watch_handle_ = nullptr;
  } else {
    assert_not_zero(GetGuestBaseSize());
    base_outdated_ = true;
    base_watch_handle_ = nullptr;
  }
}

void TextureCache::WatchCallback(const global_unique_lock_type& global_lock,
                                 void* context, void* data, uint64_t argument,
                                 bool invalidated_by_gpu) {
  Texture& texture = *static_cast<Texture*>(context);
  texture.WatchCallback(global_lock, argument != 0);
#if XE_PLATFORM_PS5
  texture.xps360_cpu_written = !invalidated_by_gpu;  // XPS360 6w snapshot (watch)
  // XPS360 6w2 race (watch): the CPU rewrites it while the GPU still has a
  // pending read of it (its last use is in a submission not completed yet).
  if (!invalidated_by_gpu &&
      texture.last_usage_submission_index() >
          texture.texture_cache().xps360_completed_submission_.load(
              std::memory_order_relaxed)) {
    texture.xps360_race_seen = true;
  }
#endif
  texture.texture_cache().texture_became_outdated_.store(
      true, std::memory_order_release);
#if XE_PLATFORM_PS5
  texture.Xps360TbTexBump();  // XPS360 ds3 B1 watch (after the flag)
  texture.texture_cache().Xps360TbBump();  // XPS360 TB watch
#endif
}

#if XE_PLATFORM_PS5
// XPS360 5h: hash of a texture's guest data (head + tail of the base level
// and its size), the same on record and replay.
uint64_t TextureCache::Xps360ContentHash(uint32_t base_address, uint32_t size) {
  if (!size || base_address >= 0x20000000u || size > 0x20000000u - base_address) {
    return 0;
  }
  const uint8_t* p =
      shared_memory().xps360_memory().TranslatePhysical(base_address);
  constexpr uint32_t kHead = 16384, kTail = 4096;
  uint64_t h = XXH3_64bits(p, std::min(size, kHead));
  if (size > kHead) {
    h ^= XXH3_64bits(p + size - kTail, kTail) * 0x9E3779B97F4A7C15ull;
  }
  return (h ^ size) | 1;  // never 0 (0 = not hashable)
}

void TextureCache::Xps360Prefetch(double budget_ms) {
  namespace mr = xe::xps360_manifest;
  const double tpm = double(xe::Clock::host_tick_frequency_platform()) / 1000.0;
  if (auto* list = mr::prefetch_list.exchange(nullptr, std::memory_order_acq_rel)) {
    xps360_prefetch_.clear();
    for (const mr::PrefetchTexture& p : *list) {
      Xps360PrefetchItem item;
      std::memcpy(&item.key, p.key, sizeof(item.key));
      item.content = p.content;
      item.size = p.size;
      if (item.key.is_valid && !item.key.scaled_resolve && item.key.base_page &&
          item.size && item.content) {
        xps360_prefetch_.push_back(item);
      }
    }
    delete list;
    xps360_prefetch_cursor_ = 0;
    xps360_prefetch_total_ = uint32_t(xps360_prefetch_.size());
    xps360_prefetch_start_ = xps360_prefetch_last_log_ = xps360_stats::Ticks();
    XELOGI("XPS360 5h prefetch: {} recorded textures to load ahead",
           xps360_prefetch_total_);
    xps360::timeline::Mark("5h texture prefetch list ready");  // XPS360 5y prefetch
  }
  if (xps360_prefetch_.empty()) {
    return;
  }
  const uint64_t now = xps360_stats::Ticks();
  auto log = [&](const char* why) {
    XELOGI("XPS360 5h prefetch ({}): loaded {} ({} MB) in {:.1f} ms, made by "
           "the game first {}, waiting for their data {} of {}; {} checks",
           why, xps360_prefetch_loaded_, xps360_prefetch_bytes_ >> 20,
           xps360_prefetch_ticks_ / tpm, xps360_prefetch_had_,
           xps360_prefetch_.size(), xps360_prefetch_total_,
           xps360_prefetch_checks_);
    xps360_prefetch_last_log_ = now;
  };
  if (now - xps360_prefetch_start_ > uint64_t(600000.0 * tpm)) {
    log("10 minutes, stopped");
    xps360_prefetch_.clear();
    xps360_prefetch_.shrink_to_fit();
    return;
  }
  if (budget_ms < 0.0) {  // XPS360 5h stop: gameplay reached
    log("gameplay reached, stopped");
    xps360_prefetch_.clear();
    xps360_prefetch_.shrink_to_fit();
    return;
  }
  if (budget_ms <= 0.0) {
    return;
  }
  const uint64_t end = now + uint64_t(budget_ms * tpm);
  const size_t n0 = xps360_prefetch_.size();
  uint32_t loaded_before = xps360_prefetch_loaded_;
  for (size_t checked = 0; checked < n0 && !xps360_prefetch_.empty();
       ++checked) {
    if (xps360_stats::Ticks() >= end) {
      break;
    }
    if (xps360_prefetch_cursor_ >= xps360_prefetch_.size()) {
      xps360_prefetch_cursor_ = 0;
    }
    Xps360PrefetchItem& item = xps360_prefetch_[xps360_prefetch_cursor_];
    ++xps360_prefetch_checks_;
    if (Xps360ContentHash(item.key.base_page << 12, item.size) != item.content) {
      ++xps360_prefetch_cursor_;  // its data isn't there (yet)
      continue;
    }
    if (Xps360FindTexture(item.key)) {
      ++xps360_prefetch_had_;
    } else if (textures_.size() < 5000) {
      Texture* texture = FindOrCreateTexture(item.key);
      if (texture && LoadTextureData(*texture)) {
        ++xps360_prefetch_loaded_;
        xps360_prefetch_bytes_ += item.size;
      }
    }
    item = xps360_prefetch_.back();
    xps360_prefetch_.pop_back();
  }
  xps360_prefetch_ticks_ += xps360_stats::Ticks() - now;
  if (xps360_prefetch_.empty()) {
    log("all done");
  } else if (xps360_prefetch_loaded_ != loaded_before &&
             now - xps360_prefetch_last_log_ > uint64_t(2000.0 * tpm)) {
    log("progress");
  }
}
#endif  // XPS360 5h

void TextureCache::DestroyAllTextures(bool from_destructor) {
  ResetTextureBindings(from_destructor);
#if XE_PLATFORM_PS5
  for (XPS360TextureMemo& m : xps360_texture_memo_) m.texture = nullptr;
  for (auto& xps360_slot : xps360_slot_memo_) {  // XPS360 6n slot memo clear
    for (Xps360SlotMemoEntry& e : xps360_slot) e.valid = 0;
  }
  xps360_by_base_page_.clear();  // XPS360 7c rtt index clear
#endif
  textures_.clear();
  COUNT_profile_set("gpu/texture_cache/textures", 0);
}

TextureCache::Texture* TextureCache::FindOrCreateTexture(TextureKey key) {
  SCOPE_profile_cpu_f("gpu");
  // Check if the texture is a scaled resolve texture.
  if (IsDrawResolutionScaled() && key.tiled &&
      IsScaledResolveSupportedForFormat(key)) {
    texture_util::TextureGuestLayout scaled_resolve_guest_layout =
        key.GetGuestLayout();
    if ((scaled_resolve_guest_layout.base.level_data_extent_bytes &&
         IsRangeScaledResolved(
             key.base_page << 12,
             scaled_resolve_guest_layout.base.level_data_extent_bytes)) ||
        (scaled_resolve_guest_layout.mips_total_extent_bytes &&
         IsRangeScaledResolved(
             key.mip_page << 12,
             scaled_resolve_guest_layout.mips_total_extent_bytes))) {
      key.scaled_resolve = 1;
    }
  }

  uint32_t host_width = key.GetWidth();
  uint32_t host_height = key.GetHeight();
  if (key.scaled_resolve) {
    host_width *= draw_resolution_scale_x();
    host_height *= draw_resolution_scale_y();
  }
  // With 3x resolution scaling, a 2D texture may become bigger than the
  // Direct3D 11 limit, and with 2x, a 3D one as well.
  // TODO(Triang3l): Skip mips on Vulkan in this case - the minimum requirement
  // there is 4096, which is below the Xenos maximum texture size of 8192.
  uint32_t max_host_width_height = GetMaxHostTextureWidthHeight(key.dimension);
  uint32_t max_host_depth_or_array_size =
      GetMaxHostTextureDepthOrArraySize(key.dimension);
  if (host_width > max_host_width_height ||
      host_height > max_host_width_height ||
      key.GetDepthOrArraySize() > max_host_depth_or_array_size) {
    return nullptr;
  }

  // Try to find an existing texture.
  // TODO(Triang3l): Reuse a texture with mip_page unchanged, but base_page
  // previously 0, now not 0, to save memory - common case in streaming.
#if XE_PLATFORM_PS5
  const size_t xps360_hash = TextureKey::Hasher{}(key);
  XPS360TextureMemo& xps360_memo =  // XPS360 5g: memo index
      xps360_texture_memo_[xps360_hash & (kXps360MemoSlots - 1)];
  if (xps360_memo.texture && xps360_memo.key == key) {
    return xps360_memo.texture;
  }
#endif
  auto found_texture_it = textures_.find(key);
  if (found_texture_it != textures_.end()) {
#if XE_PLATFORM_PS5
    xps360_memo.key = key;
    xps360_memo.texture = found_texture_it->second.get();
#endif
    return found_texture_it->second.get();
  }

  // Create the texture and add it to the map.
  Texture* texture;
  {
#if XE_PLATFORM_PS5
    const uint64_t xps360_7e_c0 = xps360_stats::Ticks();  // XPS360 7e create
#endif
    std::unique_ptr<Texture> new_texture = CreateTexture(key);
#if XE_PLATFORM_PS5
    xps360_stats::Add(xps360_stats::texture_create_ticks,
                      xps360_stats::Ticks() - xps360_7e_c0);
    xps360_stats::Add(xps360_stats::texture_creates, 1);
#endif
    if (!new_texture) {
      key.LogAction("Failed to create");
      return nullptr;
    }
    assert_true(new_texture->key() == key);
    texture =
        textures_.emplace(key, std::move(new_texture)).first->second.get();
#if XE_PLATFORM_PS5
    xps360_by_base_page_.emplace(uint32_t(key.base_page), texture);  // XPS360 7c rtt index add
#endif
  }
  COUNT_profile_set("gpu/texture_cache/textures", textures_.size());
#if XE_PLATFORM_PS5
  // XPS360 5a: texture created, into the manifest.
  if (xe::xps360_manifest::On()) {
    xe::xps360_manifest::RecordTexture(
        key.base_page << 12, texture->GetGuestBaseSize(), key.GetWidth(),
        key.GetHeight(), uint32_t(key.format), key.mip_max_level + 1);
    // XPS360 5h: full key + hash of the data it is created from.
    static_assert(sizeof(TextureKey) == 16, "XPS360 5h: key bytes");
    if (!key.scaled_resolve && key.base_page) {
      uint8_t key_bytes[16];
      std::memcpy(key_bytes, &key, sizeof(key_bytes));
      const uint32_t base_size = texture->GetGuestBaseSize();
      xe::xps360_manifest::RecordTextureKey(
          key_bytes, Xps360ContentHash(key.base_page << 12, base_size),
          base_size);
    }
  }
#endif
  texture->LogAction("Created");
  return texture;
}

uint32_t TextureCache::GetIntegerScaleBits(
    const xenos::xe_gpu_texture_fetch_t& fetch, uint8_t swizzled_signs) {
  const FormatInfo& format_info = *FormatInfo::Get(fetch.format);
  bool point_sampled = fetch.mag_filter == xenos::TextureFilter::kPoint &&
                       fetch.min_filter == xenos::TextureFilter::kPoint &&
                       (fetch.mip_filter == xenos::TextureFilter::kPoint ||
                        fetch.mip_filter == xenos::TextureFilter::kBaseMap) &&
                       fetch.aniso_filter == xenos::AnisoFilter::kDisabled;
  uint32_t scale_bits = point_sampled ? UINT32_C(1) << 26 : 0;

  if (!format_info.fixed) {
    return scale_bits;
  }

  if (!fetch.num_format) {
    scale_bits |= UINT32_C(1) << 24;
  }

  uint32_t last_stored_component = 0;
  for (uint32_t i = 1; i < 4; ++i) {
    if (format_info.component_bits[i]) {
      last_stored_component = i;
    }
  }

  for (uint32_t i = 0; i < 4; ++i) {
    uint32_t source_component = (fetch.swizzle >> (i * 3)) & 0b111;
    if (source_component >= xenos::XE_GPU_TEXTURE_SWIZZLE_0) {
      continue;
    }
    source_component = std::min(source_component, last_stored_component);

    xenos::TextureSign sign =
        xenos::TextureSign((swizzled_signs >> (i * 2)) & 0b11);

    uint8_t width = format_info.component_bits[source_component];
    if (!width || width > 16) {
      continue;
    }

    bool carries_width = true;
    if (sign == xenos::TextureSign::kGamma) {
      if (fetch.num_format) {
        continue;
      }
      carries_width = false;
    } else if (!fetch.num_format && sign == xenos::TextureSign::kUnsigned) {
      carries_width = point_sampled && width >= 4 && width <= 6;
    }

    uint32_t component_scale = uint32_t(sign) << 4;
    if (carries_width) {
      component_scale |= uint32_t(width - 1);
    }

    scale_bits |= component_scale << (i * 6);
  }

  return scale_bits;
}

#if XE_PLATFORM_PS5
// XPS360 2r: a texture over a hot (unprotected) page: hash its guest data at
// bind, mark it outdated when the bytes changed.
void TextureCache::Xps360HotCheck(Texture& texture) {
  if (!xps360_stats::hot_pages.load(std::memory_order_relaxed)) {
    return;
  }
  const TextureKey& key = texture.key();
  const uint32_t base_address = key.base_page << 12;
  const uint32_t base_size = texture.GetGuestBaseSize();
  const uint32_t mips_address = key.mip_page << 12;
  const uint32_t mips_size = key.mip_page ? texture.GetGuestMipsSize() : 0;
  const uint32_t generation =
      xps360_stats::hot_generation.load(std::memory_order_relaxed);
  bool newly_hot = false;
  if (texture.xps360_hot_generation != generation) {
    texture.xps360_hot_generation = generation;
    // XPS360 6r recheck: a hot 4 KiB page unprotects its whole 16 KiB host
    // page, so with ps5_hot_recheck the neighbours count as hot too.
    auto xps360_range_hot = [](uint32_t address, uint32_t size) {
      if (!size) {
        return false;
      }
      if (cvars::ps5_hot_recheck) {
        const uint32_t first = address & ~UINT32_C(0x3FFF);
        const uint32_t end = (address + size + 0x3FFF) & ~UINT32_C(0x3FFF);
        return xps360_stats::RangeHot(first, end - first);
      }
      return xps360_stats::RangeHot(address, size);
    };
    const bool hot = xps360_range_hot(base_address, base_size) ||
                     xps360_range_hot(mips_address, mips_size);
    newly_hot = hot && !texture.xps360_hot;
    texture.xps360_hot = hot;
  }
  if (!texture.xps360_hot) {
    return;
  }
  const uint64_t t0 = xps360_stats::Ticks();
  Memory& memory = shared_memory().xps360_memory();
  uint64_t hash = 0;
  uint64_t xps360_7c_bytes = uint64_t(base_size) + mips_size;
  if (cvars::ps5_hot_hash_spans && cvars::ps5_hot_recheck) {
    // XPS360 7c spans: only the bytes in hot host pages (the rest is watched).
    const uint32_t xps360_range[2][2] = {{base_address, base_size},
                                         {mips_address, mips_size}};
    if (texture.xps360_span_generation != generation) {
      texture.xps360_span_generation = generation;
      for (uint32_t r = 0; r < 2; ++r) {
        const uint32_t start = xps360_range[r][0];
        const uint32_t end = start + xps360_range[r][1];
        uint32_t count = 0;
        for (uint32_t page = start & ~UINT32_C(0x3FFF);
             xps360_range[r][1] && page < end; page += 0x4000) {
          if (!xps360_stats::RangeHot(page, 0x4000)) {
            continue;
          }
          const uint32_t lo = std::max(page, start);
          const uint32_t hi = std::min(page + 0x4000, end);
          if (count && texture.xps360_spans[r][count - 1][1] == lo) {
            texture.xps360_spans[r][count - 1][1] = hi;
          } else if (count < 4) {
            texture.xps360_spans[r][count][0] = lo;
            texture.xps360_spans[r][count][1] = hi;
            ++count;
          } else {
            count = 0xFF;
            break;
          }
        }
        texture.xps360_span_count[r] = uint8_t(count);
      }
    }
    xps360_7c_bytes = 0;
    for (uint32_t r = 0; r < 2; ++r) {
      const uint32_t count = texture.xps360_span_count[r];
      uint64_t range_hash = 0;
      if (count == 0xFF) {
        range_hash = XXH3_64bits(memory.TranslatePhysical(xps360_range[r][0]),
                                 xps360_range[r][1]);
        xps360_7c_bytes += xps360_range[r][1];
      } else {
        for (uint32_t k = 0; k < count; ++k) {
          const uint32_t lo = texture.xps360_spans[r][k][0];
          const uint32_t len = texture.xps360_spans[r][k][1] - lo;
          range_hash = range_hash * 0x9E3779B97F4A7C15ull ^
                       XXH3_64bits(memory.TranslatePhysical(lo), len);
          xps360_7c_bytes += len;
        }
      }
      hash ^= r ? range_hash * 0x9E3779B97F4A7C15ull : range_hash;
    }
  } else {
  if (base_size) {
    hash = XXH3_64bits(memory.TranslatePhysical(base_address), base_size);
  }
  if (mips_size) {
    hash ^= XXH3_64bits(memory.TranslatePhysical(mips_address), mips_size) *
            0x9E3779B97F4A7C15ull;
  }
  }
  xps360_stats::Add(xps360_stats::hot_hashes, 1);
  xps360_stats::Add(xps360_stats::hot_hash_bytes, xps360_7c_bytes);
  if (newly_hot || hash != texture.xps360_hash) {
    texture.xps360_hash = hash;
    texture.xps360_cpu_written = true;  // XPS360 6w snapshot (hot)
    texture.Xps360MarkOutdated();
    xps360_stats::Add(xps360_stats::hot_reloads, 1);
  }
  xps360_stats::Add(xps360_stats::hot_hash_ticks, xps360_stats::Ticks() - t0);
}
#endif  // XPS360 2r

void TextureCache::LoadTexturesData(Texture** textures, uint32_t n_textures) {
  SCOPE_profile_cpu_f("gpu");
#if XE_PLATFORM_PS5
  for (uint32_t i = 0; i < n_textures; ++i) {  // XPS360 2r
    if (textures[i]) {
      Xps360HotCheck(*textures[i]);
    }
  }
  n_textures = Xps360AtFilter(textures, n_textures);  // XPS360 at filter
  Xps360AtTimer xps360_at_timer(*this);
#endif
  assert_true(n_textures <= 64);
  if (n_textures < 2) {
    if (!n_textures) {
      return;
    } else {
      LoadTextureData(*textures[0]);
      return;
    }
  }
#if XE_PLATFORM_PS5
  xps360_stats::Scope7e xps360_dtf_batch(  // XPS360 dt-f T0 batch
      xps360_stats::texture_batch_ticks);
  xps360_stats::Add(xps360_stats::texture_batch_calls, 1);
#endif

  // Lockless pre-check: count how many textures appear outdated.
  // If none appear outdated, skip the lock entirely.
  uint32_t likely_outdated = 0;
  for (uint32_t i = 0; i < n_textures; ++i) {
    Texture* current = textures[i];
    if (current->base_outdated_lockless() ||
        current->mips_outdated_lockless()) {
      ++likely_outdated;
    }
  }
  if (likely_outdated == 0) {
    // All textures appear up-to-date, skip lock acquisition
    return;
  }

  uint64_t index_base_outdated = 0;
  uint64_t index_mips_outdated = 0;
  uint32_t nkept = 0;
  {
    SCOPE_profile_cpu_i("gpu", "TextureCache::OutdatedScanUnderLock");
    auto global_lock = global_critical_region_.Acquire();
    for (uint32_t i = 0; i < n_textures; ++i) {
      Texture* current = textures[i];

      auto base_outdated = current->base_outdated(global_lock);
      auto mips_outdated = current->mips_outdated(global_lock);

      index_base_outdated |= static_cast<uint64_t>(base_outdated) << i;
      index_mips_outdated |= static_cast<uint64_t>(mips_outdated) << i;
      if (!base_outdated && !mips_outdated) {
        textures[i] = nullptr;

      } else {
        nkept++;
      }
    }
  }

  if (nkept == 0) {
    return;
  }

  for (uint32_t i = 0; i < n_textures; ++i) {
    Texture* p_texture = textures[i];
    if (!p_texture) {
      continue;
    }
    textures[i] = nullptr;
    Texture& texture = *p_texture;

    TextureKey texture_key = texture.key();
    // Implementation may load multiple blocks at once via accesses of up to 128
    // bits (R32G32B32A32_UINT), so aligning the size to this value to make sure
    // if the texture is small (especially if it's linear), the last blocks
    // won't be cut off (hosts may return 0, 0, 0, 0 for the whole
    // R32G32B32A32_UINT access for the non-16-aligned tail even if 1...15 bytes
    // are actually provided for it).

    // Request uploading of the texture data to the shared memory.
    // This is also necessary when resolution scaling is used - the texture
    // cache relies on shared memory for invalidation of both unscaled and
    // scaled textures. Plus a texture may be unscaled partially, when only a
    // portion of its pages is invalidated, in this case we'll need the texture
    // from the shared memory to load the unscaled parts.
    // TODO(Triang3l): Load unscaled parts.
    {
      SCOPE_profile_cpu_i("gpu", "TextureCache::RequestGuestRanges");
#if XE_PLATFORM_PS5
      xe::memory::ps5::ProtectBatchScope xps360_7k_batch(  // XPS360 7k batch
          cvars::ps5_7k_protect_batch && !texture.xps360_cpu_written);
#endif
      if (index_base_outdated & (1ULL << i)) {
        if (!shared_memory().RequestRange(
                texture_key.base_page << 12,
                xe::align(texture.GetGuestBaseSize(), UINT32_C(16)))) {
          continue;
        }
      }
      if (index_mips_outdated & (1ULL << i)) {
        if (!shared_memory().RequestRange(
                texture_key.mip_page << 12,
                xe::align(texture.GetGuestMipsSize(), UINT32_C(16)))) {
          continue;
        }
      }
    }
    if (texture_key.scaled_resolve) {
      // Make sure all the scaled resolve memory is resident and accessible from
      // the shader, including any possible padding that hasn't yet been touched
      // by an actual resolve, but is still included in the texture size, so the
      // GPU won't be trying to access unmapped memory.
      if (!EnsureScaledResolveMemoryCommitted(texture_key.base_page << 12,
                                              texture.GetGuestBaseSize(), 4)) {
        continue;
      }
      if (!EnsureScaledResolveMemoryCommitted(texture_key.mip_page << 12,
                                              texture.GetGuestMipsSize(), 4)) {
        continue;
      }
    }

    // Actually load the texture data.
    if (!LoadTextureDataFromResidentMemoryImpl(
            texture, (index_base_outdated & (1ULL << i)) != 0,
            (index_mips_outdated & (1ULL << i)) != 0)) {
      continue;
    }

    // reque for makeuptodatandwatch
    textures[i] = &texture;
#if XE_PLATFORM_PS5
    xps360_stats::Add(xps360_stats::texture_batch_textures, 1);  // XPS360 dt-f T0 watch
#endif
  }
  {
#if XE_PLATFORM_PS5
    xps360_stats::Scope7e xps360_dtf_watch(xps360_stats::texture_watch_ticks);
#endif
    auto crit = global_critical_region_.Acquire();

    for (uint32_t i = 0; i < n_textures; ++i) {
      auto texture = textures[i];
      if (!texture) {
        continue;
      }
      // Mark the ranges as uploaded and watch them. This is needed for scaled
      // resolves as well to detect when the CPU wants to reuse the memory for a
      // regular texture or a vertex buffer, and thus the scaled resolve version
      // is not up to date anymore.
      if (!texture->MakeUpToDateAndWatch(crit)) {
        continue;
      }

      texture->LogAction("Loaded");
    }
  }
}
bool TextureCache::LoadTextureData(Texture& texture) {
  SCOPE_profile_cpu_f("gpu");
  // Lockless pre-check: if texture appears up-to-date, skip the lock.
  // This is safe because worst case is a false positive (we acquire lock
  // unnecessarily), never a false negative.
  if (!texture.base_outdated_lockless() && !texture.mips_outdated_lockless()) {
    return true;
  }
#if XE_PLATFORM_PS5
  xps360_stats::Scope7e xps360_7e_load(
      xps360_stats::texture_load_ticks);  // XPS360 7e load time
#endif

  // Check what needs to be uploaded.
  bool base_outdated, mips_outdated;
  {
    auto global_lock = global_critical_region_.Acquire();
    base_outdated = texture.base_outdated(global_lock);
    mips_outdated = texture.mips_outdated(global_lock);
  }
  if (!base_outdated && !mips_outdated) {
    return true;
  }

  TextureKey texture_key = texture.key();

  // Implementation may load multiple blocks at once via accesses of up to 128
  // bits (R32G32B32A32_UINT), so aligning the size to this value to make sure
  // if the texture is small (especially if it's linear), the last blocks won't
  // be cut off (hosts may return 0, 0, 0, 0 for the whole R32G32B32A32_UINT
  // access for the non-16-aligned tail even if 1...15 bytes are actually
  // provided for it).

  // Request uploading of the texture data to the shared memory.
  // This is also necessary when resolution scaling is used - the texture cache
  // relies on shared memory for invalidation of both unscaled and scaled
  // textures. Plus a texture may be unscaled partially, when only a portion of
  // its pages is invalidated, in this case we'll need the texture from the
  // shared memory to load the unscaled parts.
  // TODO(Triang3l): Load unscaled parts.
  {
#if XE_PLATFORM_PS5
  xe::memory::ps5::ProtectBatchScope xps360_7k_batch1(  // XPS360 7k batch1
      cvars::ps5_7k_protect_batch && !texture.xps360_cpu_written);
#endif
  if (base_outdated) {
    if (!shared_memory().RequestRange(
            texture_key.base_page << 12,
            xe::align(texture.GetGuestBaseSize(), UINT32_C(16)))) {
      return false;
    }
  }
  if (mips_outdated) {
    if (!shared_memory().RequestRange(
            texture_key.mip_page << 12,
            xe::align(texture.GetGuestMipsSize(), UINT32_C(16)))) {
      return false;
    }
  }
  }
  if (texture_key.scaled_resolve) {
    // Make sure all the scaled resolve memory is resident and accessible from
    // the shader, including any possible padding that hasn't yet been touched
    // by an actual resolve, but is still included in the texture size, so the
    // GPU won't be trying to access unmapped memory.
    if (!EnsureScaledResolveMemoryCommitted(texture_key.base_page << 12,
                                            texture.GetGuestBaseSize(), 4)) {
      return false;
    }
    if (!EnsureScaledResolveMemoryCommitted(texture_key.mip_page << 12,
                                            texture.GetGuestMipsSize(), 4)) {
      return false;
    }
  }

  // Actually load the texture data.
  if (!LoadTextureDataFromResidentMemoryImpl(texture, base_outdated,
                                             mips_outdated)) {
    return false;
  }

  // Mark the ranges as uploaded and watch them. This is needed for scaled
  // resolves as well to detect when the CPU wants to reuse the memory for a
  // regular texture or a vertex buffer, and thus the scaled resolve version is
  // not up to date anymore.
  if (!texture.MakeUpToDateAndWatch(global_critical_region_.Acquire())) {
    return false;
  }

  texture.LogAction("Loaded");

  return true;
}

#if XE_PLATFORM_PS5
void TextureCache::Xps360FetchRanges(  // XPS360 A5 ranges (definition)
    const xenos::xe_gpu_texture_fetch_t& fetch, uint32_t* base_address,
    uint32_t* base_size, uint32_t* mips_address, uint32_t* mips_size) {
  *base_address = *base_size = *mips_address = *mips_size = 0;
  TextureKey key;
  BindingInfoFromFetchConstant(fetch, key, nullptr);
  if (!key.is_valid) {
    return;
  }
  const texture_util::TextureGuestLayout layout = key.GetGuestLayout();
  if (key.base_page) {
    *base_address = key.base_page << 12;
    *base_size = layout.base.level_data_extent_bytes;
  }
  if (key.mip_page) {
    *mips_address = key.mip_page << 12;
    *mips_size = layout.mips_total_extent_bytes;
  }
}
#endif
void TextureCache::BindingInfoFromFetchConstant(
    const xenos::xe_gpu_texture_fetch_t& fetch, TextureKey& key_out,
    uint8_t* swizzled_signs_out) {
  // Reset the key and the signedness.
  key_out.MakeInvalid();
  if (swizzled_signs_out != nullptr) {
    *swizzled_signs_out =
        uint8_t(xenos::TextureSign::kUnsigned) * uint8_t(0b01010101);
  }

  switch (fetch.type) {
    case xenos::FetchConstantType::kTexture:
      break;
    case xenos::FetchConstantType::kInvalidTexture:
      if (cvars::gpu_allow_invalid_fetch_constants) {
        break;
      }
      XELOGW(
          "Texture fetch constant ({:08X} {:08X} {:08X} {:08X} {:08X} {:08X}) "
          "has \"invalid\" type! This is incorrect behavior, but you can try "
          "bypassing this by launching Xenia with "
          "--gpu_allow_invalid_fetch_constants=true.",
          fetch.dword_0, fetch.dword_1, fetch.dword_2, fetch.dword_3,
          fetch.dword_4, fetch.dword_5);
      return;
    default:
      XELOGW(
          "Texture fetch constant ({:08X} {:08X} {:08X} {:08X} {:08X} {:08X}) "
          "is completely invalid!",
          fetch.dword_0, fetch.dword_1, fetch.dword_2, fetch.dword_3,
          fetch.dword_4, fetch.dword_5);
      return;
  }

  uint32_t width_minus_1, height_minus_1, depth_or_array_size_minus_1;
  uint32_t base_page, mip_page, mip_max_level;
  texture_util::GetSubresourcesFromFetchConstant(
      fetch, &width_minus_1, &height_minus_1, &depth_or_array_size_minus_1,
      &base_page, &mip_page, nullptr, &mip_max_level);
  if (base_page == 0 && mip_page == 0 &&
      (fetch.swizzle & 0b110110110110) != 0b100100100100) {
    // No texture data at all. Any header taking every swizzle component from
    // literal 0s or 1s may still be valid. 4D530919 binds one as the dummy
    // alpha plane of Bink movies. Such examples get a texture with their
    // dimensions for LOD queries. Zero extents skip the upload and watches.
    return;
  }
  uint32_t pitch = fetch.pitch;
  if (fetch.dimension == xenos::DataDimension::k1D) {
    bool is_invalid_1d = false;
    // Handle wide 1D textures (> 8192 wide) by mapping them to a 2D grid.
    // The shader will convert 1D coordinates to 2D using the original width
    // from the fetch constant.
    if (width_minus_1 >= xenos::kTexture2DCubeMaxWidthHeight) {
      uint32_t total_width = width_minus_1 + 1;
      uint32_t row_width = xenos::kTexture2DCubeMaxWidthHeight;
      uint32_t num_rows = (total_width + row_width - 1) / row_width;
      // Cap the materialized rows - huge widths are index-space declarations
      // with little real data behind them, and the full extent may run past
      // the 512 MB physical space (making the load fail entirely). Kept in
      // sync with the shader-side row cap.
      num_rows = std::min(num_rows, xenos::kTexture1DWideMaxRows);
      width_minus_1 = row_width - 1;
      height_minus_1 = num_rows - 1;
      // Disable mipmaps for wide 1D textures. The shader's coordinate remapping
      // assumes base-level dimensions (num_rows), but at mip level N, the 2D
      // texture becomes (8192 >> N) x (num_rows >> N), which breaks the mapping
      // when num_rows >> N becomes 1 while the shader still expects multiple
      // rows. Mipmaps are rarely used with 1D lookup textures anyway.
      mip_max_level = 0;
      // The guest pitch is meaningless for a texture the guest believes is 1D
      // (the 9 bit field couldn't even express the line width).
      pitch = xenos::kTexture2DCubeMaxWidthHeight >> 5;
    }
    assert_false(fetch.tiled);
    if (fetch.tiled) {
      XELOGE(
          "1D texture has tiling enabled in the fetch constant, but this "
          "appears to be completely wrong - ignoring! Report the game to Xenia "
          "developers");
      is_invalid_1d = true;
    }
    assert_false(fetch.packed_mips);
    if (fetch.packed_mips) {
      XELOGE(
          "1D texture has packed mips enabled in the fetch constant, but this "
          "appears to be completely wrong - ignoring! Report the game to Xenia "
          "developers");
      is_invalid_1d = true;
    }
    if (is_invalid_1d) {
      return;
    }
  }

  xenos::TextureFormat format = GetBaseFormat(fetch.format);

  key_out.base_page = base_page;
  key_out.mip_page = mip_page;
  key_out.dimension = fetch.dimension;
  key_out.width_minus_1 = width_minus_1;
  key_out.height_minus_1 = height_minus_1;
  key_out.depth_or_array_size_minus_1 = depth_or_array_size_minus_1;
  key_out.pitch = pitch;
  key_out.mip_max_level = mip_max_level;
  key_out.tiled = fetch.tiled;
  key_out.packed_mips = fetch.packed_mips;
  key_out.format = format;
  key_out.endianness = fetch.endianness;

  key_out.is_valid = 1;

  if (swizzled_signs_out != nullptr) {
    *swizzled_signs_out = texture_util::SwizzleSigns(fetch);
  }
}

void TextureCache::ResetTextureBindings(bool from_destructor) {
#if XE_PLATFORM_PS5
  Xps360TbBump();  // XPS360 TB reset (destroys, BeginFrame)
  Xps360TbSetBump();  // XPS360 ds3 B1 set (reset)
#endif
  uint32_t bindings_reset = 0;
  for (size_t i = 0; i < texture_bindings_.size(); ++i) {
    TextureBinding& binding = texture_bindings_[i];
    if (!binding.key.is_valid) {
      continue;
    }
    binding.Reset();
    bindings_reset |= UINT32_C(1) << i;
  }
  texture_bindings_in_sync_ &= ~bindings_reset;
  if (!from_destructor && bindings_reset) {
    UpdateTextureBindingsImpl(bindings_reset);
  }
}

void TextureCache::UpdateTexturesTotalHostMemoryUsage(uint64_t add,
                                                      uint64_t subtract) {
  textures_total_host_memory_usage_ =
      textures_total_host_memory_usage_ - subtract + add;
  COUNT_profile_set("gpu/texture_cache/total_host_memory_usage_mb",
                    uint32_t((textures_total_host_memory_usage_ +
                              ((UINT32_C(1) << 20) - 1)) >>
                             20));
}

bool TextureCache::IsRangeScaledResolved(uint32_t start_unscaled,
                                         uint32_t length_unscaled) {
  if (!IsDrawResolutionScaled()) {
    return false;
  }

  start_unscaled = std::min(start_unscaled, SharedMemory::kBufferSize);
  length_unscaled =
      std::min(length_unscaled, SharedMemory::kBufferSize - start_unscaled);
  if (!length_unscaled) {
    return false;
  }

  // Two-level check for faster rejection since resolve targets are usually
  // placed in relatively small and localized memory portions (confirmed by
  // testing - pretty much all times the deeper level was entered, the texture
  // was a resolve target).
  uint32_t page_first = start_unscaled >> 12;
  uint32_t page_last = (start_unscaled + length_unscaled - 1) >> 12;
  uint32_t block_first = page_first >> 5;
  uint32_t block_last = page_last >> 5;
  uint32_t l2_block_first = block_first >> 6;
  uint32_t l2_block_last = block_last >> 6;
  auto global_lock = global_critical_region_.Acquire();
  for (uint32_t i = l2_block_first; i <= l2_block_last; ++i) {
    uint64_t l2_block = scaled_resolve_pages_l2_[i];
    if (i == l2_block_first) {
      l2_block &= ~((UINT64_C(1) << (block_first & 63)) - 1);
    }
    if (i == l2_block_last && (block_last & 63) != 63) {
      l2_block &= (UINT64_C(1) << ((block_last & 63) + 1)) - 1;
    }
    uint32_t block_relative_index;
    while (xe::bit_scan_forward(l2_block, &block_relative_index)) {
      l2_block &= ~(UINT64_C(1) << block_relative_index);
      uint32_t block_index = (i << 6) + block_relative_index;
      uint32_t check_bits = UINT32_MAX;
      if (block_index == block_first) {
        check_bits &= ~((UINT32_C(1) << (page_first & 31)) - 1);
      }
      if (block_index == block_last && (page_last & 31) != 31) {
        check_bits &= (UINT32_C(1) << ((page_last & 31) + 1)) - 1;
      }
      if (scaled_resolve_pages_[block_index] & check_bits) {
        return true;
      }
    }
  }
  return false;
}

void TextureCache::ScaledResolveGlobalWatchCallbackThunk(
    const global_unique_lock_type& global_lock, void* context,
    uint32_t address_first, uint32_t address_last, bool invalidated_by_gpu) {
  TextureCache* texture_cache = reinterpret_cast<TextureCache*>(context);
  texture_cache->ScaledResolveGlobalWatchCallback(
      global_lock, address_first, address_last, invalidated_by_gpu);
}

void TextureCache::ScaledResolveGlobalWatchCallback(
    const global_unique_lock_type& global_lock, uint32_t address_first,
    uint32_t address_last, bool invalidated_by_gpu) {
  assert_true(IsDrawResolutionScaled());
  if (invalidated_by_gpu) {
    // Resolves themselves do exactly the opposite of what this should do.
    return;
  }
  // Mark scaled resolve ranges as non-scaled. Textures themselves will be
  // invalidated by their shared memory watches.
  uint32_t page_first = address_first >> 12;
  uint32_t page_last = address_last >> 12;
  if (!UnmarkScaledResolvePages(page_first, page_last)) {
    return;
  }
  // The rest of any resolve the write lands in too. A texture over it would
  // otherwise still load from the scaled data, as a range counts as scaled if
  // any page of it is, and miss what the CPU wrote.
  for (auto it = scaled_resolve_extents_.begin();
       it != scaled_resolve_extents_.end() && it->first <= page_last;) {
    if (it->second < page_first) {
      ++it;
      continue;
    }
    UnmarkScaledResolvePages(it->first, it->second);
    it = scaled_resolve_extents_.erase(it);
  }
}

bool TextureCache::UnmarkScaledResolvePages(uint32_t resolve_page_first,
                                            uint32_t resolve_page_last) {
  bool unmarked = false;
  uint32_t resolve_block_first = resolve_page_first >> 5;
  uint32_t resolve_block_last = resolve_page_last >> 5;
  uint32_t resolve_l2_block_first = resolve_block_first >> 6;
  uint32_t resolve_l2_block_last = resolve_block_last >> 6;
  for (uint32_t i = resolve_l2_block_first; i <= resolve_l2_block_last; ++i) {
    uint64_t resolve_l2_block = scaled_resolve_pages_l2_[i];
    // Pre-mask to only process blocks within the write range.
    if (i == resolve_l2_block_first) {
      resolve_l2_block &= ~((UINT64_C(1) << (resolve_block_first & 63)) - 1);
    }
    if (i == resolve_l2_block_last && (resolve_block_last & 63) != 63) {
      resolve_l2_block &= (UINT64_C(1) << ((resolve_block_last & 63) + 1)) - 1;
    }
    uint32_t resolve_block_relative_index;
    while (
        xe::bit_scan_forward(resolve_l2_block, &resolve_block_relative_index)) {
      resolve_l2_block &= ~(UINT64_C(1) << resolve_block_relative_index);
      uint32_t resolve_block_index = (i << 6) + resolve_block_relative_index;
      uint32_t resolve_keep_bits = 0;
      if (resolve_block_index == resolve_block_first) {
        resolve_keep_bits |= (UINT32_C(1) << (resolve_page_first & 31)) - 1;
      }
      if (resolve_block_index == resolve_block_last &&
          (resolve_page_last & 31) != 31) {
        resolve_keep_bits |=
            ~((UINT32_C(1) << ((resolve_page_last & 31) + 1)) - 1);
      }
      if (scaled_resolve_pages_[resolve_block_index] & ~resolve_keep_bits) {
        unmarked = true;
#if XE_PLATFORM_PS5
        Xps360TbBump();  // XPS360 TB scaled unmark
        Xps360TbSetBump();  // XPS360 ds3 B1 set (scaled unmark)
#endif
      }
      scaled_resolve_pages_[resolve_block_index] &= resolve_keep_bits;
      if (scaled_resolve_pages_[resolve_block_index] == 0) {
        scaled_resolve_pages_l2_[i] &=
            ~(UINT64_C(1) << resolve_block_relative_index);
      }
    }
  }
  return unmarked;
}

}  // namespace gpu
}  // namespace xe
