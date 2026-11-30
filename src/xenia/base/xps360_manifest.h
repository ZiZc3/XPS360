/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * 5a. Manifest stage 1 (record only; master queue item 5, upgrade menu S1;  *
 * spec: docs/manifest/ README, FORMAT v1, INTEGRATION, ACCEPTANCE).         *
 *                                                                            *
 * The hot side of the recorder: what the game used this run (functions the *
 * CPU defines, shaders and pipelines the GPU thread uses, textures it       *
 * creates) goes into a fixed lock-free ring of 40-byte events. A hook costs *
 * one acquire load when recording is off; on, one CAS and four stores (no   *
 * lock, no malloc, no system call). Nothing here touches the disk: the      *
 * "XPS360 Manifest" thread (app_ps5/xps360_manifest.cc) drains the ring    *
 * every 100 ms, dedups, and writes the .xman file now and then.             *
 * A full ring drops the event and counts it (logged with every flush).      *
 ******************************************************************************
 */

#ifndef XENIA_BASE_XPS360_MANIFEST_H_
#define XENIA_BASE_XPS360_MANIFEST_H_

#include <atomic>
#include <cstdint>
#include <vector>  // 5h

namespace xe {
namespace xps360_manifest {

enum EventKind : uint8_t {
  kEventFunction = 1,  // a = address | code_size << 32, b = XXH3 of the code
  kEventHot = 2,       // a = address, b = profiler samples
  kEventShader = 3,    // a = ucode hash, b = address | dwords << 32, small = type
  kEventPipeline = 4,  // a = state hash, b = VS hash, c = PS hash, d = rp key
  kEventTexture = 5,   // a = address | size << 32,
                       // b = width | height << 16 | format << 32 | mips << 40
  kEventTextureKey = 6,  // 5h: a, b = the 16 key bytes, c = content hash,
                         // d = guest base size
};

// 5h (stage 3): a recorded texture to load ahead, handed from the manifest
// thread to the GPU thread (TextureCache::Xps360Prefetch). |key| is the
// texture cache's TextureKey bytes; |content| the hash of the guest data it
// was first loaded from (texture_cache.cc Xps360ContentHash). Metadata only:
// no game data is stored.
struct PrefetchTexture {
  uint8_t key[16];
  uint64_t content;
  uint32_t size;
  uint32_t usage;
};

struct alignas(8) Event {
  std::atomic<uint32_t> seq;
  uint8_t kind;
  uint8_t small;
  uint16_t reserved;
  uint32_t d;
  uint64_t a;
  uint64_t b;
  uint64_t c;
};
static_assert(sizeof(Event) == 40, "event layout");

constexpr uint32_t kRingSize = 16384;  // power of two: 640 KiB, made at start
constexpr uint32_t kFilterSize = 4096;  // shader first-sighting filter

// Set by Start (app_ps5/xps360_manifest.cc) before |on| is stored (release).
inline Event* ring = nullptr;
inline std::atomic<uint64_t>* filter = nullptr;
inline std::atomic<bool> on{false};
inline std::atomic<uint32_t> head{0};
inline std::atomic<uint64_t> dropped{0};

inline bool On() { return on.load(std::memory_order_acquire); }

// Vyukov's bounded queue, many producers, one consumer (the writer thread).
inline void Push(uint8_t kind, uint8_t small, uint64_t a, uint64_t b,
                 uint64_t c = 0, uint32_t d = 0) {
  uint32_t pos = head.load(std::memory_order_relaxed);
  Event* e;
  for (;;) {
    e = &ring[pos & (kRingSize - 1)];
    const uint32_t seq = e->seq.load(std::memory_order_acquire);
    const int32_t dif = int32_t(seq - pos);
    if (dif == 0) {
      if (head.compare_exchange_weak(pos, pos + 1,
                                     std::memory_order_relaxed)) {
        break;
      }
    } else if (dif < 0) {
      dropped.fetch_add(1, std::memory_order_relaxed);
      return;
    } else {
      pos = head.load(std::memory_order_relaxed);
    }
  }
  e->kind = kind;
  e->small = small;
  e->d = d;
  e->a = a;
  e->b = b;
  e->c = c;
  e->seq.store(pos + 1, std::memory_order_release);
}

// A guest function was defined (JIT, way 3 or a native door). |code_hash| is
// XXH3-64 of its guest code [address, address + code_size).
inline void RecordFunction(uint32_t address, uint32_t code_size,
                           uint64_t code_hash) {
  if (!On()) return;
  Push(kEventFunction, 0, uint64_t(address) | (uint64_t(code_size) << 32),
       code_hash);
}

// The sampling profiler saw a guest function running |samples| times.
inline void RecordHot(uint32_t address, uint32_t samples) {
  if (!On()) return;
  Push(kEventHot, 0, address, samples);
}

// The guest loaded a shader (every PM4 shader load: only a first sighting
// passes the direct-mapped filter; |type| 0 = vertex, 1 = pixel).
inline void RecordShader(uint64_t ucode_hash, uint32_t guest_address,
                         uint32_t dword_count, uint8_t type) {
  if (!On()) return;
  const uint64_t key = (ucode_hash ^ type) | 1;
  std::atomic<uint64_t>& slot =
      filter[uint32_t(key ^ (key >> 32) ^ (key >> 19)) & (kFilterSize - 1)];
  if (slot.load(std::memory_order_relaxed) == key) return;
  slot.store(key, std::memory_order_relaxed);
  Push(kEventShader, type, ucode_hash,
       uint64_t(guest_address) | (uint64_t(dword_count) << 32));
}

// A pipeline was used for the first time this run (the cache marks it).
inline void RecordPipeline(uint64_t state_hash, uint64_t vs_hash,
                           uint64_t ps_hash, uint32_t render_pass_key) {
  if (!On()) return;
  Push(kEventPipeline, 0, state_hash, vs_hash, ps_hash, render_pass_key);
}

// A texture was created (first load of that key since it was last evicted).
inline void RecordTexture(uint32_t guest_address, uint32_t size_bytes,
                          uint32_t width, uint32_t height, uint32_t format,
                          uint32_t mip_count) {
  if (!On()) return;
  Push(kEventTexture, 0,
       uint64_t(guest_address) | (uint64_t(size_bytes) << 32),
       uint64_t(width & 0xFFFF) | (uint64_t(height & 0xFFFF) << 16) |
           (uint64_t(format & 0xFF) << 32) | (uint64_t(mip_count & 0xFF) << 40));
}

// 5h: the full key of a created texture and the hash of the data it came
// from (once per texture object, GPU thread).
inline void RecordTextureKey(const uint8_t key[16], uint64_t content,
                             uint32_t size) {
  if (!On()) return;
  uint64_t lo, hi;
  __builtin_memcpy(&lo, key, 8);
  __builtin_memcpy(&hi, key + 8, 8);
  Push(kEventTextureKey, 0, lo, hi, content, size);
}

// 5h: the list to load ahead (the manifest thread allocates it once the
// game's earlier manifest is read; the GPU thread takes and frees it).
inline std::atomic<std::vector<PrefetchTexture>*> prefetch_list{nullptr};

}  // namespace xps360_manifest
}  // namespace xe

#endif  // XENIA_BASE_XPS360_MANIFEST_H_
