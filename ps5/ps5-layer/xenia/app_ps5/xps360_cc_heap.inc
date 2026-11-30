/**
 * XPS360 cc-b: private heap arenas for compile work (ps5_cc_heap). See
 * base/xps360_cc_heap.h. Included at the end of app_ps5/syscall_stats_ps5.cc.
 *
 * tools/link-title.sh renames six of the platform heap's link wraps in a copy
 * of libps5platform.a (__wrap_malloc -> xps360_plat_malloc, and calloc,
 * realloc, posix_memalign, aligned_alloc, memalign), so the title's
 * allocation calls reach the wraps below first; free, malloc_usable_size,
 * reallocf, reallocarray, getline and getdelim stay the platform's.
 *
 * The arenas: dlmalloc mspaces of the platform (create_mspace, exported by
 * its mspace.o), locked, their segments mapped by the platform's own
 * ps5p_heap_map inside the heap's range - so ps5_heap_owns() is true for
 * their blocks and the platform's free / realloc hand them to
 * mspace_free / mspace_realloc, which find the arena from the block's footer.
 * Which arena the calling thread uses: a pthread key (what the platform heap
 * itself reads on every allocation); no thread_local (6v: emulated TLS
 * allocates).
 */

#include "xenia/base/xps360_cc_heap.h"

extern "C" {
void* xps360_plat_malloc(size_t bytes);
void* xps360_plat_calloc(size_t count, size_t bytes);
void* xps360_plat_realloc(void* pointer, size_t bytes);
int xps360_plat_posix_memalign(void** out, size_t alignment, size_t bytes);
void* xps360_plat_aligned_alloc(size_t alignment, size_t bytes);
void* xps360_plat_memalign(size_t alignment, size_t bytes);
// The platform's dlmalloc (src/dlmalloc/mspace.c).
void* create_mspace(size_t capacity, int locked);
void* mspace_malloc(void* space, size_t bytes);
void* mspace_calloc(void* space, size_t count, size_t bytes);
void* mspace_memalign(void* space, size_t alignment, size_t bytes);
int mspace_trim(void* space, size_t pad);
size_t mspace_footprint(void* space);
size_t mspace_max_footprint(void* space);
}

namespace xps360_cch {
namespace {

constexpr int kArenas = 24;
// At the end of a job, an arena holding more than this gives back what it
// can, keeping kTrimPad free at its top.
constexpr size_t kTrimAbove = size_t(24) << 20;
constexpr size_t kTrimPad = size_t(4) << 20;

struct Arena {
  std::atomic<uint32_t> busy{0};
  std::atomic<void*> space{nullptr};
  // Written by the thread holding the arena only.
  uint64_t jobs = 0, allocations = 0, fallbacks = 0, trims = 0;
};
Arena g_arenas[kArenas];
std::atomic<bool> g_on{false};
pthread_key_t g_key;
std::atomic<uint64_t> g_no_arena{0}, g_create_failed{0};
std::atomic<uint64_t> g_peak_held{0};
uint64_t g_logged_peak = 0, g_frame_lines = 0;
// dt-a cap. g_keep: the limit in bytes; g_over: held was still over it
// after the last cap pass - Enter() makes no new arena meanwhile.
uint64_t g_keep = uint64_t(64) << 20;
std::atomic<bool> g_over{false};
std::atomic<uint64_t> g_held_back{0};
uint64_t g_cap_last_frame = 0, g_cap_lines = 0, g_cap_passes = 0;

inline Arena* Current() {
  if (!g_on.load(std::memory_order_relaxed)) return nullptr;
  return static_cast<Arena*>(pthread_getspecific(g_key));
}

uint64_t Held(uint64_t* peak_one, int* made) {
  uint64_t held = 0;
  *peak_one = 0;
  *made = 0;
  for (Arena& a : g_arenas) {
    void* s = a.space.load(std::memory_order_acquire);
    if (!s) continue;
    ++*made;
    held += mspace_footprint(s);
    *peak_one = std::max<uint64_t>(*peak_one, mspace_max_footprint(s));
  }
  return held;
}

}  // namespace

void Setup(bool on, uint32_t keep_mb) {
  static bool done = false;
  if (done) return;
  done = true;
  g_keep = uint64_t(keep_mb) << 20;
  if (!on) {
    XELOGI("XPS360 cc-b: ps5_cc_heap off");
    return;
  }
  if (pthread_key_create(&g_key, nullptr) != 0) {
    XELOGW("XPS360 cc-b: ps5_cc_heap ON but no thread key - stays off");
    return;
  }
  g_on.store(true, std::memory_order_release);
  XELOGI(
      "XPS360 cc-b: ps5_cc_heap ON - shader translation, pipeline creation "
      "and stand-in compiles allocate from up to {} arenas of their own "
      "(trim above {} MiB at the end of a job; dt-a cap: idle arenas "
      "trimmed when all hold more than {} MiB, no new arena while over it)",
      kArenas, kTrimAbove >> 20, keep_mb);
}

bool On() { return g_on.load(std::memory_order_relaxed); }

bool Enter() {
  if (!g_on.load(std::memory_order_relaxed)) return false;
  if (pthread_getspecific(g_key)) return false;  // nested
  const uintptr_t self = uintptr_t(pthread_self());
  const int start = int((self >> 4) % kArenas);
  for (int i = 0; i < kArenas; ++i) {
    Arena& a = g_arenas[(start + i) % kArenas];
    uint32_t idle = 0;
    if (a.busy.load(std::memory_order_relaxed) ||
        !a.busy.compare_exchange_strong(idle, 1, std::memory_order_acquire)) {
      continue;
    }
    void* s = a.space.load(std::memory_order_relaxed);
    if (!s && g_over.load(std::memory_order_relaxed)) {
      // dt-a cap: over the limit - an idle made arena may still come up in
      // the rest of the loop; no new one is made.
      a.busy.store(0, std::memory_order_release);
      continue;
    }
    if (!s) {
      s = create_mspace(0, 1);
      if (!s) {
        g_create_failed.fetch_add(1, std::memory_order_relaxed);
        a.busy.store(0, std::memory_order_release);
        return false;
      }
      a.space.store(s, std::memory_order_release);
    }
    ++a.jobs;
    pthread_setspecific(g_key, &a);
    return true;
  }
  if (g_over.load(std::memory_order_relaxed)) {
    g_held_back.fetch_add(1, std::memory_order_relaxed);
  } else {
    g_no_arena.fetch_add(1, std::memory_order_relaxed);
  }
  return false;
}

namespace {
// dt-a cap pass (GPU thread, at a swap): trims every idle arena to no free
// top. An arena is taken like a job takes it (busy 0 -> 1) for the trim, so
// no job allocates from it meanwhile.
void CapPass(uint64_t frame, uint64_t held_before) {
  int trimmed = 0, busy_skipped = 0;
  for (Arena& a : g_arenas) {
    void* s = a.space.load(std::memory_order_acquire);
    if (!s) continue;
    uint32_t idle = 0;
    if (!a.busy.compare_exchange_strong(idle, 1, std::memory_order_acquire)) {
      ++busy_skipped;
      continue;
    }
    mspace_trim(s, 0);
    ++a.trims;
    ++trimmed;
    a.busy.store(0, std::memory_order_release);
  }
  uint64_t peak_one;
  int made;
  const uint64_t held_after = Held(&peak_one, &made);
  const bool over = held_after > g_keep;
  g_over.store(over, std::memory_order_relaxed);
  ++g_cap_passes;
  if (g_cap_lines < 200) {
    ++g_cap_lines;
    XELOGI(
        "XPS360 cc heap cap: frame {} | held {:.1f} -> {:.1f} MiB ({} arenas "
        "trimmed, {} busy skipped, {} made) | limit {} MiB, {} | new arenas "
        "held back so far {}, passes {}",
        frame, held_before / 1048576.0, held_after / 1048576.0, trimmed,
        busy_skipped, made, g_keep >> 20,
        over ? "still over: no new arena until under" : "under",
        g_held_back.load(std::memory_order_relaxed), g_cap_passes);
  }
}
}  // namespace

void Leave(bool took) {
  if (!took) return;
  Arena* a = static_cast<Arena*>(pthread_getspecific(g_key));
  pthread_setspecific(g_key, nullptr);
  if (!a) return;
  void* s = a->space.load(std::memory_order_relaxed);
  if (mspace_footprint(s) > kTrimAbove) {
    mspace_trim(s, kTrimPad);
    ++a->trims;
  }
  a->busy.store(0, std::memory_order_release);
}

void Frame(uint64_t frame) {
  if (!g_on.load(std::memory_order_relaxed)) return;
  uint64_t peak_one;
  int made;
  const uint64_t held = Held(&peak_one, &made);
  uint64_t peak = g_peak_held.load(std::memory_order_relaxed);
  if (held > peak) {
    g_peak_held.store(held, std::memory_order_relaxed);
    peak = held;
  }
  // dt-a cap: over the limit and no job running (end of a burst), or 600
  // frames since the last pass (idle arenas only then). Between passes,
  // while over, at most one pass per 60 frames.
  if (held > g_keep) {
    int busy = 0;
    for (Arena& a : g_arenas) busy += a.busy.load(std::memory_order_relaxed) != 0;
    const uint64_t since = frame - g_cap_last_frame;
    if ((busy == 0 && since >= 60) || since >= 600) {
      g_cap_last_frame = frame;
      CapPass(frame, held);
    }
  } else if (g_over.load(std::memory_order_relaxed)) {
    g_over.store(false, std::memory_order_relaxed);  // freed below the limit
  }
  // A line when the peak grew by 16 MiB since the last one (cap 200).
  if (peak >= g_logged_peak + (uint64_t(16) << 20) && g_frame_lines < 200) {
    g_logged_peak = peak;
    ++g_frame_lines;
    MeterLine(frame);
  }
}

void MeterLine(uint64_t frame) {
  if (!g_on.load(std::memory_order_relaxed)) return;
  uint64_t peak_one;
  int made;
  const uint64_t held = Held(&peak_one, &made);
  uint64_t jobs = 0, allocations = 0, fallbacks = 0, trims = 0;
  int busy = 0;
  for (Arena& a : g_arenas) {
    jobs += a.jobs;
    allocations += a.allocations;
    fallbacks += a.fallbacks;
    trims += a.trims;
    busy += a.busy.load(std::memory_order_relaxed) != 0;
  }
  XELOGI(
      "XPS360 cc heap: frame {} | {} arenas made, {} in use now | held now "
      "{:.1f} MiB, peak {:.1f} MiB (largest one arena {:.1f} MiB) | jobs {}, "
      "allocations served {}, fallbacks {}, trims {} | no free arena {}, "
      "arena not made {}",
      frame, made, busy, held / 1048576.0,
      g_peak_held.load(std::memory_order_relaxed) / 1048576.0,
      peak_one / 1048576.0, jobs, allocations, fallbacks, trims,
      g_no_arena.load(std::memory_order_relaxed),
      g_create_failed.load(std::memory_order_relaxed));
}

}  // namespace xps360_cch

// ---- the allocation wraps (in front of the platform heap's) -----------------
extern "C" {

void* __wrap_malloc(size_t bytes) {
  if (xps360_cch::Arena* a = xps360_cch::Current()) {
    void* const s = a->space.load(std::memory_order_relaxed);
    if (void* p = mspace_malloc(s, bytes)) {
      ++a->allocations;
      return p;
    }
    ++a->fallbacks;
  }
  return xps360_plat_malloc(bytes);
}

void* __wrap_calloc(size_t count, size_t bytes) {
  if (xps360_cch::Arena* a = xps360_cch::Current()) {
    void* const s = a->space.load(std::memory_order_relaxed);
    if (void* p = mspace_calloc(s, count, bytes)) {
      ++a->allocations;
      return p;
    }
    ++a->fallbacks;
  }
  return xps360_plat_calloc(count, bytes);
}

void* __wrap_realloc(void* pointer, size_t bytes) {
  // A block resizes in its own arena (the platform's realloc, FOOTERS); only
  // a new block is this thread's to place.
  if (!pointer) return __wrap_malloc(bytes);
  return xps360_plat_realloc(pointer, bytes);
}

int __wrap_posix_memalign(void** out, size_t alignment, size_t bytes) {
  if (alignment >= sizeof(void*) && (alignment & (alignment - 1)) == 0) {
    if (xps360_cch::Arena* a = xps360_cch::Current()) {
      void* const s = a->space.load(std::memory_order_relaxed);
      if (void* p = mspace_memalign(s, alignment, bytes)) {
        ++a->allocations;
        *out = p;
        return 0;
      }
      ++a->fallbacks;
    }
  }
  return xps360_plat_posix_memalign(out, alignment, bytes);
}

void* __wrap_aligned_alloc(size_t alignment, size_t bytes) {
  if (alignment < sizeof(void*)) alignment = sizeof(void*);
  if ((alignment & (alignment - 1)) == 0) {
    if (xps360_cch::Arena* a = xps360_cch::Current()) {
      void* const s = a->space.load(std::memory_order_relaxed);
      if (void* p = mspace_memalign(s, alignment, bytes)) {
        ++a->allocations;
        return p;
      }
      ++a->fallbacks;
    }
  }
  return xps360_plat_aligned_alloc(alignment, bytes);
}

void* __wrap_memalign(size_t alignment, size_t bytes) {
  if (alignment < sizeof(void*)) alignment = sizeof(void*);
  if ((alignment & (alignment - 1)) == 0) {
    if (xps360_cch::Arena* a = xps360_cch::Current()) {
      void* const s = a->space.load(std::memory_order_relaxed);
      if (void* p = mspace_memalign(s, alignment, bytes)) {
        ++a->allocations;
        return p;
      }
      ++a->fallbacks;
    }
  }
  return xps360_plat_memalign(alignment, bytes);
}

}  // extern "C"
