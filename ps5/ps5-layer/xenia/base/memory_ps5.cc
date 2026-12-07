/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * PS5 host memory. Replaces memory_posix.cc on the console.                  *
 *                                                                            *
 * Console facts this is built on (probe v2-v4, 2026-11-13):                  *
 *  - Anonymous mmap is capped at ~384 MiB (the flexible budget); direct      *
 *    memory has 12 GiB. Big things live in direct memory.                    *
 *  - Direct memory maps at several addresses at once (aliases work), and a   *
 *    direct view can be placed FIXED inside a sceKernelReserveVirtualRange   *
 *    range (4 GiB reservations work up to 256 MiB alignment).               *
 *  - Protecting one view does not affect another view of the same memory.    *
 *  - Execute can't be granted at map time: map, then sceKernelMprotect RX.  *
 *    Plain mprotect is refused on direct memory; sceKernelMprotect works.    *
 *  - Protection works per 16 KiB page; 4 KiB requests silently widen.       *
 *  - MAP_FIXED|MAP_EXCL is NOT honoured: never map FIXED over space we do    *
 *    not own (probe v1 crashed doing that).                                  *
 *  - There is no /proc: protections are tracked here.                        *
 *                                                                            *
 * Model:                                                                     *
 *  - A "file mapping" is a sparse object of direct memory: 64 KiB chunks,    *
 *    allocated the first time any view of them is committed or touched.     *
 *    Every view of the object gets the chunk mapped at once, so aliases      *
 *    stay aliases. Untouched guest address space costs nothing (Xenia's      *
 *    mapping is 4.5 GiB; the 360 used 512 MiB).                              *
 *  - Views and big allocations sit in address space we reserved ourselves;   *
 *    a chunk not yet backed is reserved space, and its first touch is backed *
 *    by HandleDemandFault() from the exception handler.                      *
 *  - Small allocations (< 4 MiB, or ones asking for execute) stay on         *
 *    anonymous mmap, where RW -> mprotect RWX is proven to run.             *
 ******************************************************************************
 */

#include "xenia/base/memory.h"
#include "xenia/base/xps360_stats.h"

#include <sys/mman.h>
#include <sys/resource.h>  // XPS360 dt-g Usage
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <string>
#include <pthread.h>
#include <cerrno>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include <ps5platform/kernel.h>

#include "xenia/base/assert.h"
#include "xenia/base/logging.h"
#include "xenia/base/math.h"
#include "xenia/base/platform.h"

extern "C" int sceKernelVirtualQuery(const void* addr, int flags, void* info,
                                     size_t size);

namespace xe {
namespace memory {

namespace {

constexpr size_t kChunk = 0x10000;       // direct memory unit (64 KiB)
constexpr size_t kHostPage = 0x4000;     // protection unit (16 KiB)
constexpr size_t kDirectThreshold = 4u << 20;
constexpr int kGpuRW = PS5_KERNEL_PROT_GPU_READ | PS5_KERNEL_PROT_GPU_WRITE;

enum : uint8_t { kAccNone, kAccR, kAccRW, kAccRX, kAccRWX };

uint8_t ToAcc(PageAccess a) {
  switch (a) {
    case PageAccess::kReadOnly:
      return kAccR;
    case PageAccess::kReadWrite:
      return kAccRW;
    case PageAccess::kExecuteReadOnly:
      return kAccRX;
    case PageAccess::kExecuteReadWrite:
      return kAccRWX;
    default:
      return kAccNone;
  }
}

PageAccess FromAcc(uint8_t a) {
  switch (a) {
    case kAccR:
      return PageAccess::kReadOnly;
    case kAccRW:
      return PageAccess::kReadWrite;
    case kAccRX:
      return PageAccess::kExecuteReadOnly;
    case kAccRWX:
      return PageAccess::kExecuteReadWrite;
    default:
      return PageAccess::kNoAccess;
  }
}

int CpuBits(uint8_t a) {
  switch (a) {
    case kAccR:
      return PS5_KERNEL_PROT_CPU_READ;
    case kAccRW:
      return PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE;
    case kAccRX:
      return PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_EXEC;
    case kAccRWX:
      return PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE |
             PS5_KERNEL_PROT_CPU_EXEC;
    default:
      return 0;
  }
}

int PosixBits(uint8_t a) {
  switch (a) {
    case kAccR:
      return PROT_READ;
    case kAccRW:
      return PROT_READ | PROT_WRITE;
    case kAccRX:
      return PROT_READ | PROT_EXEC;
    case kAccRWX:
      return PROT_READ | PROT_WRITE | PROT_EXEC;
    default:
      return PROT_NONE;
  }
}

// A sparse direct-memory object: one physical chunk per 64 KiB, or -1.
struct Backing;

// One stretch of our address space: a view of a Backing, or a private
// allocation (then it owns a private Backing of its own).
struct Region {
  uintptr_t begin = 0, end = 0;
  Backing* backing = nullptr;
  size_t offset = 0;              // where begin sits in the backing
  bool owns_reservation = false;  // we reserved [begin, end) ourselves
  bool private_backing = false;   // AllocFixed: the backing dies with us
  bool gpu = false;               // map with GPU access (guest memory)
  std::vector<uint8_t> page_acc;  // per 16 KiB page, what the caller wants
};

struct Backing {
  size_t length = 0;
  bool exec_capable = false;
  std::vector<int64_t> chunk;  // physical start, -1 = not yet
  std::vector<Region*> views;
};

// Small allocations on anonymous mmap (flexible memory).
struct AnonRegion {
  uintptr_t begin = 0, end = 0;
  std::vector<uint8_t> page_acc;
};

// The memory lock, knowing whether this thread holds it. A demand fault on
// the thread that holds it is not ours to fix; on any other thread it waits
// for the lock (run 28: try_lock gave up whenever another thread happened to
// hold it - a thread start zeroing fresh guest memory crashed the app).
thread_local bool t_holds_lock = false;
class OwnedLock {
 public:
  void lock() {
    m_.lock();
    t_holds_lock = true;
    holder_.store(uintptr_t(pthread_self()), std::memory_order_relaxed);  // 5j
  }
  void unlock() {
    holder_.store(0, std::memory_order_relaxed);
    t_holds_lock = false;
    m_.unlock();
  }
  bool held_here() const { return t_holds_lock; }
  // XPS360 5j: the holding thread (stall dump; racy, diagnostics only).
  uintptr_t holder() const { return holder_.load(std::memory_order_relaxed); }

 private:
  std::mutex m_;
  std::atomic<uintptr_t> holder_{0};
};
OwnedLock g_lock;
std::map<uintptr_t, std::unique_ptr<Region>> g_regions;   // by begin
std::map<uintptr_t, AnonRegion> g_anon;                    // by begin
std::vector<std::unique_ptr<Backing>> g_backings;          // handle = index + 1
// Address ranges reserved for views (ReserveFileViewPages), by begin -> end.
std::map<uintptr_t, uintptr_t> g_view_holds;

Region* FindRegion(uintptr_t a) {
  auto it = g_regions.upper_bound(a);
  if (it == g_regions.begin()) return nullptr;
  --it;
  return a < it->second->end ? it->second.get() : nullptr;
}

AnonRegion* FindAnon(uintptr_t a) {
  auto it = g_anon.upper_bound(a);
  if (it == g_anon.begin()) return nullptr;
  --it;
  return a < it->second.end ? &it->second : nullptr;
}

Backing* BackingOf(FileMappingHandle h) {
  if (h <= 0 || size_t(h) > g_backings.size()) return nullptr;
  return g_backings[h - 1].get();
}

// Is [a, a+len) free address space? Asks the kernel; nothing of ours either.
bool RangeIsFree(uintptr_t a, size_t len) {
  struct {
    uint64_t start, end, offset;
    int32_t protection, memory_type;
    uint32_t bits;
    char name[32];
    uint32_t pad;
  } info;
  std::memset(&info, 0, sizeof(info));
  // flags 1: the first mapping at or after a.
  XELOGI("memory_ps5: query {:X} +{:X}", a, len);
  if (sceKernelVirtualQuery(reinterpret_cast<void*>(a), 1, &info,
                            sizeof(info)) != 0) {
    return true;  // nothing mapped at or after a
  }
  XELOGI("memory_ps5: first mapping at/after {:X}: {:X}-{:X}", a, info.start,
         info.end);
  return info.start >= a + len;
}

// Reserve [base, base+len), or anywhere when base is null. Never FIXED over
// space that isn't free.
uintptr_t Reserve(void* base, size_t len) {
  void* addr = base;
  int flags = 0;
  if (base) {
    if (!RangeIsFree(uintptr_t(base), len)) {
      XELOGI("memory_ps5: {:X} +{:X} is not free", uintptr_t(base), len);
      return 0;
    }
    flags = PS5_KERNEL_MAP_FIXED;
  }
  const int rc = sceKernelReserveVirtualRange(&addr, len, flags, base ? 0 : kChunk);
  XELOGI("memory_ps5: reserve {:X} +{:X} -> rc {:X} at {:X}", uintptr_t(base), len,
         uint32_t(rc), uintptr_t(addr));
  if (rc != 0) return 0;
  if (base && addr != base) {
    sceKernelMunmap(addr, len);
    return 0;
  }
  // XPS360 8c: RADV's PS5 sparse buffers map MAP_FIXED anywhere in
  // 0x40_0000_0000..0x80_0000_0000 without a free-range check (see 8b), so
  // nothing of ours may live there. Checked 2026-11-19: our reservations land
  // at 0x2_0000_0000+, guest memory at 0x4_1000_0000 / 0x5_1000_0000, JIT at
  // 0x8000_0000 / 0xA000_0000, thread contexts at 0x80_E000_0000+. Say so if
  // the kernel ever puts one inside.
  {
    const uintptr_t a = uintptr_t(addr);
    if (a < 0x8000000000ull && a + len > 0x4000000000ull) {
      static std::atomic<uint32_t> warned{0};
      if (warned.fetch_add(1) < 8) {
        XELOGW("XPS360 8c: reservation {:X} +{:X} is inside RADV's sparse "
               "region 40_00000000..80_00000000 (a 2x/3x sparse resolve "
               "buffer can overwrite it)", a, len);
      }
    }
  }
  return uintptr_t(addr);
}

// Put a stretch back to reserved space we own (after its views went).
void ReReserve(uintptr_t a, size_t len) {
  sceKernelMunmap(reinterpret_cast<void*>(a), len);
  void* addr = reinterpret_cast<void*>(a);
  if (sceKernelReserveVirtualRange(&addr, len, PS5_KERNEL_MAP_FIXED, 0) != 0 ||
      addr != reinterpret_cast<void*>(a)) {
    XELOGE("memory_ps5: could not re-reserve {:X} +{:X}", a, len);
  }
}

// XPS360 7m: a history of protection changes (shadow and kernel), written
// under g_lock, read racily by the fault report. Kinds: K = kernel call
// (ApplyProtect), S = shadow-only skip (already at target), G = 7k gathered,
// F = 7k flush kernel call, M = chunk mapped (MapChunkInto), m = its protect.
struct X7mRec {
  uint64_t t;
  uintptr_t a;
  uint32_t len;
  uint8_t acc, kind;
  int16_t rc;
  uint32_t tid;
};
constexpr size_t k7mRing = 8192;
X7mRec g_7m_ring[k7mRing];
std::atomic<uint64_t> g_7m_pos{0};
std::atomic<uint32_t> g_7m_tids{0};
thread_local uint32_t t_7m_tid = 0;
thread_local char t_7m_kind = 'K';
std::atomic<uint32_t> g_7m_fail_logs{0};
void X7mNote(uintptr_t a, size_t len, uint8_t acc, char kind, int rc) {
  if (!t_7m_tid) t_7m_tid = g_7m_tids.fetch_add(1) + 1;
  const uint64_t i = g_7m_pos.fetch_add(1, std::memory_order_relaxed);
  X7mRec& e = g_7m_ring[i % k7mRing];
  e.t = xps360_stats::Ticks();
  e.a = a;
  e.len = uint32_t(std::min<size_t>(len, 0xFFFFFFFFu));
  e.acc = acc;
  e.kind = uint8_t(kind);
  e.rc = int16_t(rc == 0 ? 0 : (rc & 0x7FFF) | 1);
  e.tid = t_7m_tid;
}

// Map one chunk of a backing into one region (the chunk must be in it).
// Each 16 KiB page then gets the access the region asked for.
void MapChunkInto(Backing* b, size_t ci, Region* r) {
  const size_t chunk_off = ci * kChunk;
  if (chunk_off + kChunk <= r->offset ||
      chunk_off >= r->offset + (r->end - r->begin))
    return;
  // The part of the chunk this region covers.
  const size_t lo = std::max(chunk_off, r->offset);
  const size_t hi = std::min(chunk_off + kChunk, r->offset + (r->end - r->begin));
  uintptr_t va = r->begin + (lo - r->offset);
  void* addr = reinterpret_cast<void*>(va);
  // Map readable+writable (+GPU), never exec: exec is a later protection
  // change on the console.
  int map_prot =
      PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE | (r->gpu ? kGpuRW : 0);
  int rc = sceKernelMapDirectMemory(&addr, hi - lo, map_prot,
                                    PS5_KERNEL_MAP_FIXED,
                                    b->chunk[ci] + int64_t(lo - chunk_off), 0);
  if (rc != 0 || addr != reinterpret_cast<void*>(va)) {
    XELOGE("memory_ps5: map chunk {} of backing at {:X} failed {:X}", ci, va,
           uint32_t(rc));
    return;
  }
  X7mNote(va, hi - lo, kAccRW, 'M', 0);  // XPS360 7m
  // Apply the page accesses the region holds (RW pages need nothing more).
  for (uintptr_t p = va; p < va + (hi - lo); p += kHostPage) {
    uint8_t acc = r->page_acc[(p - r->begin) / kHostPage];
    if (acc != kAccRW) {
      const int prc = sceKernelMprotect(reinterpret_cast<void*>(p), kHostPage,
                                        CpuBits(acc) | (r->gpu ? kGpuRW : 0));
      X7mNote(p, kHostPage, acc, 'm', prc);  // XPS360 7m
    }
  }
}

// Back one chunk (allocate if needed) and map it into every view of it.
bool EnsureChunk(Backing* b, size_t ci) {
  if (b->chunk[ci] >= 0) return true;
  int64_t phys = 0;
  int rc = sceKernelAllocateDirectMemory(0, sceKernelGetDirectMemorySize(),
                                         kChunk, kChunk,
                                         PS5_KERNEL_DIRECT_TYPE_CPU, &phys);
  if (rc != 0) {
    XELOGE("memory_ps5: out of direct memory ({:X})", uint32_t(rc));
    return false;
  }
  // Direct memory comes back holding whatever was there before (it is not
  // zero-filled as mmap'd memory is), and Xenia relies on fresh memory being
  // zero: guest allocations, and the JIT's indirection table, whose garbage
  // entries jumped into nonsense (runs 9 and 12: a read at -0x13 from the
  // code cache). Clear the chunk once, through a short RW mapping, before any
  // view shows it.
  {
    void* scratch = nullptr;
    if (sceKernelMapDirectMemory(&scratch, kChunk,
                                 PS5_KERNEL_PROT_CPU_READ |
                                     PS5_KERNEL_PROT_CPU_WRITE,
                                 0, phys, kChunk) == 0) {
      std::memset(scratch, 0, kChunk);
      sceKernelMunmap(scratch, kChunk);
    } else {
      XELOGE("memory_ps5: could not clear a new chunk");
    }
  }
  b->chunk[ci] = phys;
  for (Region* r : b->views) MapChunkInto(b, ci, r);
  return true;
}

// Commit [a, a+len) of a region: back its chunks.
bool CommitRange(Region* r, uintptr_t a, size_t len) {
  const size_t off_lo = r->offset + (a - r->begin);
  const size_t off_hi = off_lo + len;
  for (size_t ci = off_lo / kChunk; ci * kChunk < off_hi; ++ci) {
    if (!EnsureChunk(r->backing, ci)) return false;
  }
  return true;
}

void SetPages(std::vector<uint8_t>& acc, uintptr_t region_begin, uintptr_t a,
              size_t len, uint8_t v) {
  const size_t first = (a - region_begin) / kHostPage;
  const size_t last = (a + len - 1 - region_begin) / kHostPage;
  for (size_t i = first; i <= last && i < acc.size(); ++i) acc[i] = v;
}

// Logs the region, shadow and kernel state of a host page and the history
// entries that touched it (g_lock held, or a crash report).
void X7mDescribeLocked(uintptr_t page) {
  Region* r = FindRegion(page);
  void *ks = nullptr, *ke = nullptr;
  uint32_t kprot = 0;
  const int qrc = sceKernelQueryMemoryProtection(reinterpret_cast<void*>(page),
                                                 &ks, &ke, &kprot);
  if (r) {
    const size_t ci = (r->offset + (page - r->begin)) / kChunk;
    XELOGE("XPS360 7m page {:X}: region {:X}-{:X} offset {:X} gpu {}, shadow "
           "{}, chunk {} {}, kernel prot {:X} [{:X}-{:X}] rc {:X}",
           page, r->begin, r->end, r->offset, r->gpu,
           r->page_acc[(page - r->begin) / kHostPage], ci,
           ci < r->backing->chunk.size() && r->backing->chunk[ci] >= 0
               ? "backed"
               : "not backed",
           kprot, uintptr_t(ks), uintptr_t(ke), uint32_t(qrc));
  } else {
    XELOGE("XPS360 7m page {:X}: no region, kernel prot {:X} rc {:X}", page,
           kprot, uint32_t(qrc));
  }
  const uint64_t end = g_7m_pos.load(std::memory_order_relaxed);
  // Ticks per ms, measured here (a report, not a hot path).
  const auto c0 = std::chrono::steady_clock::now();
  const uint64_t r0 = xps360_stats::Ticks();
  while (std::chrono::steady_clock::now() - c0 < std::chrono::milliseconds(2)) {
  }
  const uint64_t now = xps360_stats::Ticks();
  const uint64_t tpm = std::max<uint64_t>(1, (now - r0) / 2);
  std::string hist;
  int shown = 0;
  for (uint64_t i = end; i > 0 && end - i < k7mRing && shown < 24; --i) {
    const X7mRec e = g_7m_ring[(i - 1) % k7mRing];
    if (e.a >= page + kHostPage || e.a + e.len <= page) continue;
    hist += fmt::format(" | {}ms {}{} {:X}+{:X} t{}{}",
                        (now - e.t) / tpm,
                        char(e.kind), e.acc, e.a, e.len, e.tid,
                        e.rc ? " FAILED" : "");
    ++shown;
  }
  XELOGE("XPS360 7m history of {:X} (newest first, {} of the last {} "
         "changes):{}",
         page, shown, std::min<uint64_t>(end, k7mRing), hist);
}

// Apply protection on the backed parts of [a, a+len) of a region. Run 34:
// consecutive backed chunks go to the kernel as ONE call (it was one call per
// 64 KiB chunk, ~30-44 us each on the console).
bool ApplyProtect(Region* r, uintptr_t a, size_t len, uint8_t acc) {
  bool ok = true;
  const uintptr_t lo = a & ~(kHostPage - 1);
  const uintptr_t hi = xe::round_up(a + len, kHostPage);
  uintptr_t run_start = 0;
  auto flush = [&](uintptr_t end) {
    if (!run_start) return;
    xps360_stats::Add(xps360_stats::protect_syscalls, 1);
    const uint64_t x_t0 = xps360_stats::Ticks();  // XPS360 dt-f T0 histogram
    const int rc =
        sceKernelMprotect(reinterpret_cast<void*>(run_start), end - run_start,
                          CpuBits(acc) | (r->gpu ? kGpuRW : 0));
    xps360_stats::NoteProtectCall((end - run_start) / kHostPage,
                                  xps360_stats::Ticks() - x_t0);
    X7mNote(run_start, end - run_start, acc, t_7m_kind, rc);
    if (rc != 0) {
      ok = false;
      // XPS360 7m: the shadow already holds the new access; say so.
      if (g_7m_fail_logs.fetch_add(1) < 16) {
        XELOGE("XPS360 7m: protect {:X} +{:X} acc {} failed rc {:X} (shadow "
               "and kernel now differ)",
               run_start, end - run_start, acc, uint32_t(rc));
      }
    }
    run_start = 0;
  };
  for (uintptr_t p = lo; p < hi;) {
    const size_t ci = (r->offset + (p - r->begin)) / kChunk;
    const uintptr_t chunk_end =
        r->begin + ((ci + 1) * kChunk - r->offset);
    const uintptr_t run_end = std::min(hi, chunk_end);
    if (r->backing->chunk[ci] >= 0) {
      if (!run_start) run_start = p;
    } else {
      flush(p);
    }
    p = run_end;
  }
  flush(hi);
  return ok;
}

Backing* NewBacking(size_t length, bool exec) {
  auto b = std::make_unique<Backing>();
  b->length = xe::round_up(length, kChunk);
  b->exec_capable = exec;
  b->chunk.assign(b->length / kChunk, -1);
  g_backings.push_back(std::move(b));
  return g_backings.back().get();
}

void FreeBacking(Backing* b) {
  for (size_t ci = 0; ci < b->chunk.size(); ++ci) {
    if (b->chunk[ci] >= 0) sceKernelReleaseDirectMemory(b->chunk[ci], kChunk);
    b->chunk[ci] = -1;
  }
}

// XPS360 7k: write-watch protections of texture loads, gathered and given to
// the kernel later as few calls (GTA IV's first gameplay frame: 1,258-1,507
// read-only protections, one system call each, ~35 us = 44-60 ms, made while
// the GPU thread held the global lock -> 63-90 ms of guest lock waits).
// Inside a batch scope (TextureCache::LoadTexturesData), a protection that
// makes pages read-only updates the shadow table at once but only records
// its span; the spans are flushed (sorted, merged over pages that already
// hold read-only, applied only where the shadow still says read-only) before
// the GPU thread submits its command buffer - the GPU reads those textures
// only after that, so a guest write in the gap is in the data it loads, as
// it would be with the watch armed. Any other protection call on this thread
// that touches the gathered address range flushes first.
struct X7kSpan {
  uintptr_t lo, hi;
};
thread_local int t_7k_depth = 0;
thread_local std::vector<X7kSpan>* t_7k_spans = nullptr;
thread_local uintptr_t t_7k_lo = UINTPTR_MAX, t_7k_hi = 0;
constexpr size_t k7kMaxSpans = 4096;
constexpr uintptr_t k7kMaxGap = 64 * kHostPage;  // 1 MiB of read-only pages

bool X7kPending() { return t_7k_spans && !t_7k_spans->empty(); }

// g_lock held.
void X7kFlushLocked() {
  if (!X7kPending()) return;
  const uint64_t t0 = xps360_stats::Ticks();
  const uint64_t sys0 = xps360_stats::protect_syscalls.load();
  std::vector<X7kSpan>& v = *t_7k_spans;
  t_7m_kind = 'F';  // XPS360 7m history
  std::sort(v.begin(), v.end(),
            [](const X7kSpan& a, const X7kSpan& b) { return a.lo < b.lo; });
  // Apply [lo, hi) of region r only where the shadow still holds read-only
  // (another thread may have opened a page again since it was gathered).
  auto apply = [](Region* r, uintptr_t lo, uintptr_t hi) {
    uintptr_t run = 0;
    for (uintptr_t p = lo; p < hi; p += kHostPage) {
      const bool ro = r->page_acc[(p - r->begin) / kHostPage] == kAccR;
      if (ro && !run) run = p;
      if (!ro && run) {
        ApplyProtect(r, run, p - run, kAccR);
        run = 0;
      }
    }
    if (run) ApplyProtect(r, run, hi - run, kAccR);
  };
  Region* r = nullptr;
  uintptr_t lo = 0, hi = 0;
  for (const X7kSpan& s : v) {
    if (r && s.lo >= r->begin && s.lo < r->end && s.lo <= hi + k7kMaxGap) {
      bool join = true;
      for (uintptr_t p = hi; p < s.lo && join; p += kHostPage) {
        join = r->page_acc[(p - r->begin) / kHostPage] == kAccR;
      }
      if (join) {
        hi = std::max(hi, std::min(s.hi, r->end));
        continue;
      }
    }
    if (r) apply(r, lo, hi);
    r = FindRegion(s.lo);  // looked up again: a view may have gone
    lo = s.lo;
    hi = r ? std::min(s.hi, r->end) : 0;
  }
  if (r) apply(r, lo, hi);
  t_7m_kind = 'K';
  xps360_stats::Add(xps360_stats::protect_7k_flushes, 1);
  xps360_stats::Add(xps360_stats::protect_7k_syscalls,
                    xps360_stats::protect_syscalls.load() - sys0);
  xps360_stats::Add(xps360_stats::protect_ticks, xps360_stats::Ticks() - t0);
  v.clear();
  t_7k_lo = UINTPTR_MAX;
  t_7k_hi = 0;
}

// XPS360 dt-f T1 (ps5_tex_async_watch): the spans of one submission, taken
// off the GPU thread (ProtectBatchTake) and applied by the GPU Submit thread
// right before it records / submits that submission (ProtectBatchApply). Same
// merge and the same shadow rule as X7kFlushLocked (only pages the shadow
// still holds read-only), but g_lock is taken per merged run, not for the
// whole list, so guest faults wait for one system call at most. g_lock NOT
// held on entry.
void X7kApplyTaken(std::vector<X7kSpan>& v) {
  if (v.empty()) return;
  const uint64_t t0 = xps360_stats::Ticks();
  const uint64_t sys0 = xps360_stats::protect_syscalls.load();
  std::sort(v.begin(), v.end(),
            [](const X7kSpan& a, const X7kSpan& b) { return a.lo < b.lo; });
  size_t i = 0;
  while (i < v.size()) {
    std::lock_guard<OwnedLock> guard(g_lock);
    t_7m_kind = 'F';  // XPS360 7m history
    Region* r = FindRegion(v[i].lo);  // looked up again: a view may have gone
    if (!r) {
      ++i;
      continue;
    }
    const uintptr_t lo = v[i].lo;
    uintptr_t hi = std::min(v[i].hi, r->end);
    ++i;
    while (i < v.size() && v[i].lo >= r->begin && v[i].lo < r->end &&
           v[i].lo <= hi + k7kMaxGap) {
      bool join = true;
      for (uintptr_t p = hi; p < v[i].lo && join; p += kHostPage) {
        join = r->page_acc[(p - r->begin) / kHostPage] == kAccR;
      }
      if (!join) break;
      hi = std::max(hi, std::min(v[i].hi, r->end));
      ++i;
    }
    uintptr_t run = 0;
    for (uintptr_t p = lo; p < hi; p += kHostPage) {
      const bool ro = r->page_acc[(p - r->begin) / kHostPage] == kAccR;
      if (ro && !run) run = p;
      if (!ro && run) {
        ApplyProtect(r, run, p - run, kAccR);
        run = 0;
      }
    }
    if (run) ApplyProtect(r, run, hi - run, kAccR);
    t_7m_kind = 'K';
  }
  xps360_stats::Add(xps360_stats::protect_7k_flushes, 1);
  xps360_stats::Add(xps360_stats::protect_7k_syscalls,
                    xps360_stats::protect_syscalls.load() - sys0);
  const uint64_t dt = xps360_stats::Ticks() - t0;
  xps360_stats::Add(xps360_stats::protect_ticks, dt);
  xps360_stats::Add(xps360_stats::protect_7k_worker_ticks, dt);
  xps360_stats::Add(xps360_stats::protect_7k_worker_applies, 1);
}

}  // namespace

size_t page_size() { return kHostPage; }
size_t allocation_granularity() { return kHostPage; }

// The code cache lives in direct memory, where the console refuses a writable
// and executable mapping (probe v3; run 9: a one-view RWX code cache stayed
// RW and the first jump into it faulted at 0xA00002B2). Edge then takes two
// views, RW to write and RX to run, which probe v4 proved on direct memory.
bool IsWritableExecutableMemorySupported() { return false; }

// ---------------------------------------------------------------- AllocFixed
void* AllocFixed(void* base_address, size_t length,
                 AllocationType allocation_type, PageAccess access) {
  const uint8_t acc = ToAcc(access);
  std::lock_guard<OwnedLock> guard(g_lock);

  // Commit inside something we already hold.
  if (base_address && allocation_type == AllocationType::kCommit) {
    const uintptr_t a = uintptr_t(base_address);
    if (Region* r = FindRegion(a)) {
      SetPages(r->page_acc, r->begin, a, length, acc);
      if (!CommitRange(r, a, length)) return nullptr;
      ApplyProtect(r, a, length, acc);
      return base_address;
    }
    if (AnonRegion* ar = FindAnon(a)) {
      SetPages(ar->page_acc, ar->begin, a, length, acc);
      const uintptr_t lo = a & ~(kHostPage - 1);
      const uintptr_t hi = xe::round_up(a + length, kHostPage);
      return mprotect(reinterpret_cast<void*>(lo), hi - lo, PosixBits(acc)) == 0
                 ? base_address
                 : nullptr;
    }
    XELOGE("memory_ps5: commit at {:X} outside any allocation", a);
    return nullptr;
  }

  const size_t len = xe::round_up(length, kHostPage);
  const bool exec = acc == kAccRX || acc == kAccRWX;

  // Small or executable: anonymous memory.
  if (len < kDirectThreshold || exec) {
    const bool commit = allocation_type != AllocationType::kReserve;
    void* p = mmap(base_address, len, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    if (base_address && p != base_address) {  // only a hint on the console
      munmap(p, len);
      return nullptr;
    }
    const uint8_t now = commit ? acc : kAccNone;
    if (now != kAccRW && mprotect(p, len, PosixBits(now)) != 0) {
      munmap(p, len);
      return nullptr;
    }
    AnonRegion ar;
    ar.begin = uintptr_t(p);
    ar.end = ar.begin + len;
    ar.page_acc.assign(len / kHostPage, now);
    g_anon[ar.begin] = std::move(ar);
    return p;
  }

  // Big: our own reservation, backed by direct memory as it is committed.
  const size_t rlen = xe::round_up(length, kChunk);
  const uintptr_t a = Reserve(base_address, rlen);
  if (!a) return nullptr;
  auto r = std::make_unique<Region>();
  r->begin = a;
  r->end = a + rlen;
  r->backing = NewBacking(rlen, false);
  r->private_backing = true;
  r->owns_reservation = true;
  r->page_acc.assign(rlen / kHostPage, kAccNone);
  r->backing->views.push_back(r.get());
  Region* rr = r.get();
  g_regions[a] = std::move(r);
  if (allocation_type != AllocationType::kReserve) {
    SetPages(rr->page_acc, rr->begin, a, length, acc);
    if (!CommitRange(rr, a, length)) return nullptr;
  }
  return reinterpret_cast<void*>(a);
}

bool DeallocFixed(void* base_address, size_t length,
                  DeallocationType deallocation_type) {
  const uintptr_t a = uintptr_t(base_address);
  if (deallocation_type == DeallocationType::kDecommit) {
    // Decommit keeps the backing (as memory_posix does): no access.
    return Protect(base_address, length, PageAccess::kNoAccess);
  }
  std::lock_guard<OwnedLock> guard(g_lock);
  if (auto it = g_anon.find(a); it != g_anon.end()) {
    const size_t len = it->second.end - it->second.begin;
    g_anon.erase(it);
    return munmap(base_address, len) == 0;
  }
  if (auto it = g_regions.find(a); it != g_regions.end() &&
                                   it->second->private_backing) {
    Region* r = it->second.get();
    sceKernelMunmap(base_address, r->end - r->begin);
    FreeBacking(r->backing);
    g_regions.erase(it);
    return true;
  }
  XELOGE("memory_ps5: release of {:X} that isn't an allocation", a);
  return false;
}

// ------------------------------------------------------------------ Protect
bool Protect(void* base_address, size_t length, PageAccess access,
             PageAccess* out_old_access) {
  // Run 31: count and time every protection change (the write-watch cost).
  struct Timer {
    uint64_t t0 = xps360_stats::Ticks();
    ~Timer() {
      xps360_stats::Add(xps360_stats::protect_calls, 1);
      xps360_stats::Add(xps360_stats::protect_ticks, xps360_stats::Ticks() - t0);
    }
  } timer;
  if (out_old_access) {
    size_t l = length;
    if (!QueryProtect(base_address, l, *out_old_access)) {
      *out_old_access = PageAccess::kReadWrite;
    }
  }
  const uintptr_t a = uintptr_t(base_address);
  const uint8_t acc = ToAcc(access);
  std::lock_guard<OwnedLock> guard(g_lock);
  if (Region* r = FindRegion(a)) {
    // Run 34: the page table is the shadow of what the kernel holds. Only the
    // pages whose protection really changes go to the kernel, as one span
    // from the first to the last changed page (the pages between already
    // hold the target). Edge re-arms watches over ranges that are mostly
    // armed, and 4 KiB guest units share one 16 KiB page.
    if (length == 0) return true;
    const bool x7k_gather = t_7k_depth > 0 && acc == kAccR;  // XPS360 7k
    // XPS360 dt-g lean (ps5_tex_watch_lean): a pending span's pages already
    // say read-only in the shadow, so only a read-only request could be
    // skipped against it - that one applies its own range to the kernel now
    // (below); any other request changes its pages in both, and the later
    // apply skips them (shadow rule). No inline flush of every pending span
    // inside the caller's locks.
    bool x7k_lean_apply = false;
    if (!x7k_gather && X7kPending() && a < t_7k_hi && a + length > t_7k_lo) {
      if (xps360_stats::x7k_lean) {
        x7k_lean_apply = acc == kAccR;
        if (!x7k_lean_apply) {
          xps360_stats::Add(xps360_stats::x7k_lean_skips, 1);
        }
      } else {
        const uint64_t g0 = xps360_stats::Ticks();  // XPS360 dt-g overlap meter
        const uint64_t s0 = xps360_stats::protect_syscalls.load();
        X7kFlushLocked();  // this call must see the kernel state up to date
        xps360_stats::Add(xps360_stats::x7k_overlap_flushes, 1);
        xps360_stats::Add(xps360_stats::x7k_overlap_sys,
                          xps360_stats::protect_syscalls.load() - s0);
        xps360_stats::Add(xps360_stats::x7k_overlap_ticks,
                          xps360_stats::Ticks() - g0);
      }
    }
    const size_t first = (a - r->begin) / kHostPage;
    const size_t last = std::min((a + length - 1 - r->begin) / kHostPage,
                                 r->page_acc.size() - 1);
    size_t changed_lo = SIZE_MAX, changed_hi = 0;
    for (size_t i = first; i <= last; ++i) {
      if (r->page_acc[i] != acc) {
        changed_lo = std::min(changed_lo, i);
        changed_hi = i;
        r->page_acc[i] = acc;
      }
    }
    if (x7k_lean_apply) {
      // XPS360 dt-g lean: every page of [first, last] says read-only now;
      // some may be in a pending span the kernel does not hold yet.
      xps360_stats::Add(xps360_stats::x7k_lean_applies, 1);
      X7mNote(a, length, acc, 'L', 0);  // XPS360 7m
      return ApplyProtect(r, r->begin + first * kHostPage,
                          (last - first + 1) * kHostPage, kAccR);
    }
    if (changed_lo == SIZE_MAX) {
      xps360_stats::Add(xps360_stats::protect_skipped, 1);
      X7mNote(a, length, acc, 'S', 0);  // XPS360 7m
      return true;
    }
    if (x7k_gather) {  // XPS360 7k: recorded, given to the kernel at the flush
      if (!t_7k_spans) t_7k_spans = new std::vector<X7kSpan>();
      const uintptr_t lo = r->begin + changed_lo * kHostPage;
      const uintptr_t hi = r->begin + (changed_hi + 1) * kHostPage;
      t_7k_spans->push_back({lo, hi});
      X7mNote(lo, hi - lo, acc, 'G', 0);  // XPS360 7m
      t_7k_lo = std::min(t_7k_lo, lo);
      t_7k_hi = std::max(t_7k_hi, hi);
      xps360_stats::Add(xps360_stats::protect_7k_gathered, 1);
      // XPS360 dt-g: the cap (65536 spans with ps5_tex_watch_lean), metered.
      if (t_7k_spans->size() >=
          (xps360_stats::x7k_lean ? size_t(65536) : k7kMaxSpans)) {
        const uint64_t g0 = xps360_stats::Ticks();
        const uint64_t s0 = xps360_stats::protect_syscalls.load();
        X7kFlushLocked();
        xps360_stats::Add(xps360_stats::x7k_cap_flushes, 1);
        xps360_stats::Add(xps360_stats::x7k_cap_sys,
                          xps360_stats::protect_syscalls.load() - s0);
        xps360_stats::Add(xps360_stats::x7k_cap_ticks,
                          xps360_stats::Ticks() - g0);
      }
      return true;
    }
    return ApplyProtect(r, r->begin + changed_lo * kHostPage,
                        (changed_hi - changed_lo + 1) * kHostPage, acc);
  }
  if (AnonRegion* ar = FindAnon(a)) {
    SetPages(ar->page_acc, ar->begin, a, length, acc);
    return mprotect(base_address, length, PosixBits(acc)) == 0;
  }
  // Something we didn't allocate (a stack, a library): the kernel call works
  // on every kind of mapping.
  return sceKernelMprotect(base_address, length, CpuBits(acc)) == 0;
}

bool QueryProtect(void* base_address, size_t& length, PageAccess& access_out) {
  const uintptr_t a = uintptr_t(base_address);
  std::lock_guard<OwnedLock> guard(g_lock);
  const std::vector<uint8_t>* acc = nullptr;
  uintptr_t begin = 0;
  if (Region* r = FindRegion(a)) {
    acc = &r->page_acc;
    begin = r->begin;
  } else if (AnonRegion* ar = FindAnon(a)) {
    acc = &ar->page_acc;
    begin = ar->begin;
  }
  if (acc) {
    size_t i = (a - begin) / kHostPage;
    const uint8_t v = (*acc)[i];
    size_t j = i + 1;
    while (j < acc->size() && (*acc)[j] == v) ++j;
    access_out = FromAcc(v);
    length = begin + j * kHostPage - a;
    return true;
  }
  void *s = nullptr, *e = nullptr;
  uint32_t prot = 0;
  if (sceKernelQueryMemoryProtection(base_address, &s, &e, &prot) != 0) {
    access_out = PageAccess::kNoAccess;
    length = 0;
    return false;
  }
  // The query does not show execute (probe v4): report what it shows.
  access_out = (prot & 2)   ? PageAccess::kReadWrite
               : (prot & 1) ? PageAccess::kReadOnly
                            : PageAccess::kNoAccess;
  length = uintptr_t(e) - a;
  return true;
}

// ------------------------------------------------------------- file mappings
FileMappingHandle CreateFileMappingHandle(const std::filesystem::path& path,
                                          size_t length, PageAccess access,
                                          bool commit) {
  std::lock_guard<OwnedLock> guard(g_lock);
  const bool exec = access == PageAccess::kExecuteReadOnly ||
                    access == PageAccess::kExecuteReadWrite;
  Backing* b = NewBacking(length, exec);
  XELOGI("memory_ps5: mapping object {} : {:X} bytes, exec {}, commit {}",
         g_backings.size(), length, exec, commit);
  if (commit) {
    for (size_t ci = 0; ci < b->chunk.size(); ++ci) {
      if (!EnsureChunk(b, ci)) return kFileMappingHandleInvalid;
    }
  }
  return FileMappingHandle(g_backings.size());  // index + 1
}

void CloseFileMappingHandle(FileMappingHandle handle,
                            const std::filesystem::path& path) {
  std::lock_guard<OwnedLock> guard(g_lock);
  Backing* b = BackingOf(handle);
  if (!b) return;
  if (b->views.empty()) FreeBacking(b);
  // Views still open keep the memory; it goes when the last one does.
}

void* MapFileView(FileMappingHandle handle, void* base_address, size_t length,
                  PageAccess access, size_t file_offset) {
  std::lock_guard<OwnedLock> guard(g_lock);
  Backing* b = BackingOf(handle);
  // Views start on a host page; Xenia masks guest offsets to 16 KiB on this
  // host, so a view can begin part-way into a 64 KiB chunk (MapChunkInto
  // maps just the part a view covers).
  if (!b || file_offset % kHostPage) {
    XELOGE("memory_ps5: view at offset {:X} not on a 16 KiB page", file_offset);
    return nullptr;
  }
  const size_t len = xe::round_up(length, kHostPage);
  uintptr_t a = 0;
  bool owns = false;
  if (base_address) {
    const uintptr_t want = uintptr_t(base_address);
    // Inside a hold made by ReserveFileViewPages: that space is ours.
    auto it = g_view_holds.upper_bound(want);
    if (it != g_view_holds.begin() && (--it, want + len <= it->second)) {
      a = want;
    } else {
      a = Reserve(base_address, len);
      owns = a != 0;
    }
  } else {
    a = Reserve(nullptr, len);
    owns = a != 0;
  }
  if (!a) return nullptr;
  auto r = std::make_unique<Region>();
  r->begin = a;
  r->end = a + len;
  r->backing = b;
  r->offset = file_offset;
  r->owns_reservation = owns;
  // Run 33: CPU-only unless it is the view Vulkan imports (MarkGpuView): a
  // protection change on GPU-mapped memory cost ~43 us, and Edge re-arms
  // watches in four mirror views.
  r->gpu = !b->exec_capable && ps5::g_gpu_all_views;
  r->page_acc.assign(len / kHostPage, ToAcc(access));
  Region* rr = r.get();
  g_regions[a] = std::move(r);
  b->views.push_back(rr);
  XELOGI("memory_ps5: view of object at {:X} +{:X} offset {:X} (owned {})", a,
         len, file_offset, owns);
  // Chunks already backed appear in the new view at once.
  for (size_t ci = file_offset / kChunk;
       ci * kChunk < file_offset + len && ci < b->chunk.size(); ++ci) {
    if (b->chunk[ci] >= 0) MapChunkInto(b, ci, rr);
  }
  return reinterpret_cast<void*>(a);
}

bool UnmapFileView(FileMappingHandle handle, void* base_address,
                   size_t length) {
  std::lock_guard<OwnedLock> guard(g_lock);
  auto it = g_regions.find(uintptr_t(base_address));
  if (it == g_regions.end()) return false;
  Region* r = it->second.get();
  Backing* b = r->backing;
  const size_t len = r->end - r->begin;
  if (r->owns_reservation) {
    sceKernelMunmap(base_address, len);
  } else {
    ReReserve(r->begin, len);  // back to the hold it came from
  }
  b->views.erase(std::remove(b->views.begin(), b->views.end(), r),
                 b->views.end());
  g_regions.erase(it);
  return true;
}

bool ReserveFileViewPages(void* base_address, size_t length) {
  std::lock_guard<OwnedLock> guard(g_lock);
  const uintptr_t a = Reserve(base_address, length);
  if (!a) return false;
  g_view_holds[a] = a + length;
  return true;
}

void* MapFileViewPages(FileMappingHandle handle, void* base_address,
                       size_t length, PageAccess access, size_t file_offset) {
  return MapFileView(handle, base_address, length, access, file_offset);
}

bool ReleaseFileViewPages(FileMappingHandle handle, void* base_address,
                          size_t length) {
  {
    std::lock_guard<OwnedLock> guard(g_lock);
    auto it = g_view_holds.find(uintptr_t(base_address));
    if (it != g_view_holds.end() && it->second == uintptr_t(base_address) + length) {
      g_view_holds.erase(it);
    }
  }
  // Views inside the range go first.
  std::vector<uintptr_t> inside;
  {
    std::lock_guard<OwnedLock> guard(g_lock);
    for (auto& [b, r] : g_regions) {
      if (b >= uintptr_t(base_address) && r->end <= uintptr_t(base_address) + length)
        inside.push_back(b);
    }
  }
  for (uintptr_t b : inside) UnmapFileView(handle, reinterpret_cast<void*>(b), 0);
  return sceKernelMunmap(base_address, length) == 0;
}

// ------------------------------------------------------------ demand faults
namespace ps5 {
// The guest window: one reservation the system places (no fixed-address
// guessing: on the console 0x200000000 is the heap and 0x800000000 the code),
// held for views, so Memory's views go inside it.
void* ReserveGuestWindow(size_t length) {
  std::lock_guard<OwnedLock> guard(g_lock);
  void* addr = nullptr;
  const int rc = sceKernelReserveVirtualRange(&addr, length, 0, 0x10000000);
  XELOGI("memory_ps5: guest window {:X} bytes -> rc {:X} at {:X}", length,
         uint32_t(rc), uintptr_t(addr));
  if (rc != 0 || !addr) return nullptr;
  g_view_holds[uintptr_t(addr)] = uintptr_t(addr) + length;
  return addr;
}

// XPS360 uwin (#24 The Dishwasher, XNA user mode): the user mode window used
// to be guessed at fixed 4 GB steps, and the free check reads a query error
// as free - at 0x8_0000_0000 (our own code) the FIXED reservation replaced the
// code and the system ended the process without a signal. The system places
// this one. RADV's sparse buffers own 0x40_0000_0000..0x80_0000_0000 (8c), so
// a placement there is held aside while the next one is asked for.
void* ReserveAlignedViewHold(size_t length, size_t alignment) {
  // The system refuses alignments over 256 MB and has no room for a span one
  // alignment longer, so each aligned address is offered as a hint without
  // FIXED: the system never puts a hinted reservation over anything, and one
  // that lands elsewhere goes back.
  std::lock_guard<OwnedLock> guard(g_lock);
  int tried = 0;
  for (uintptr_t base = alignment; base + length <= 0xFC00000000ull;
       base += alignment) {
    if (base < 0x8000000000ull && base + length > 0x4000000000ull) {
      continue;  // RADV's sparse range (8c)
    }
    void* addr = reinterpret_cast<void*>(base);
    const int rc = sceKernelReserveVirtualRange(&addr, length, 0, 0x10000000);
    ++tried;
    if (rc == 0 && uintptr_t(addr) == base) {
      XELOGI("memory_ps5: aligned hold {:X} bytes at {:X} ({} tries)", length,
             base, tried);
      g_view_holds[base] = base + length;
      return addr;
    }
    if (rc == 0 && addr) sceKernelMunmap(addr, length);
  }
  XELOGI("memory_ps5: no aligned hold of {:X} bytes ({} tries)", length, tried);
  return nullptr;
}

// XPS360 5j: the thread holding the memory lock (0 = free), for the stall dump.
uintptr_t LockHolder() { return g_lock.holder(); }

// Called first by the exception handler. A touch of a view chunk that has no
// memory yet: back it (in every view) and let the access retry.
bool HandleDemandFault(void* address) {
  const uintptr_t a = uintptr_t(address);
  // A fault while this thread holds the lock is not ours to fix; another
  // thread holding it is only a wait.
  if (g_lock.held_here()) return false;
  std::lock_guard<OwnedLock> guard(g_lock);
  Region* r = FindRegion(a);
  if (!r) return false;
  const size_t ci = (r->offset + (a - r->begin)) / kChunk;
  if (ci >= r->backing->chunk.size()) return false;
  if (r->backing->chunk[ci] >= 0) {
    // Backed already: a real protection fault (write-watch) - unless the
    // shadow says the page is open (XPS360 7m): then the kernel holds a
    // protection the shadow does not know of. Report how it got there and
    // give the page its shadow access again.
    const uintptr_t page = a & ~(kHostPage - 1);
    const uint8_t sh = r->page_acc[(page - r->begin) / kHostPage];
    if (sh != kAccRW && sh != kAccRWX) return false;
    void *ks = nullptr, *ke = nullptr;
    uint32_t kprot = 0;
    const int qrc = sceKernelQueryMemoryProtection(reinterpret_cast<void*>(page),
                                                   &ks, &ke, &kprot);
    if (qrc == 0 && (kprot & 3) == 3) {
      // XPS360 8m: shadow and kernel both say read/write, so this access
      // can no longer fault: it raced the backing of this chunk. The access
      // faulted while the chunk had no memory; another thread (an earlier
      // fault on the same chunk, or a commit) backed and mapped it while this
      // one waited for g_lock. Midnight Club LA boot (guest threads 7 and 8
      // start together; thread 8's XEvent::Initialize memset of a fresh
      // system-heap page faulted at 440261000, the chunk was mapped 'M' by
      // another thread meanwhile) and the Asura f2979 crash (same memset,
      // "chunk backed") halted the fiber with the global lock held = black
      // screen. Retry the access; a fault that keeps coming back at the same
      // address on this thread is not this race and is handed on.
      thread_local uintptr_t t_8m_addr = 0;
      thread_local uint32_t t_8m_count = 0;
      if (a == t_8m_addr) {
        if (++t_8m_count > 4) {
          t_8m_count = 0;
          return false;
        }
      } else {
        t_8m_addr = a;
        t_8m_count = 1;
      }
      static std::atomic<uint32_t> races{0};
      const uint32_t rn = races.fetch_add(1);
      if (rn < 8) {
        XELOGI("XPS360 8m: fault at {:X} raced the backing of its chunk on "
               "another thread (now read/write); access retried (#{})",
               a, rn + 1);
      }
      return true;
    }
    static std::atomic<uint32_t> heals{0};
    const uint32_t n = heals.fetch_add(1);
    if (n < 8) {
      XELOGE("XPS360 7m: fault at {:X}: shadow {} but kernel prot {:X} (query "
             "rc {:X}) - kernel and shadow differ; page given its shadow "
             "access again (#{})",
             a, sh, kprot, uint32_t(qrc), n + 1);
      X7mDescribeLocked(page);
    }
    const int prc = sceKernelMprotect(reinterpret_cast<void*>(page), kHostPage,
                                      CpuBits(sh) | (r->gpu ? kGpuRW : 0));
    X7mNote(page, kHostPage, sh, 'H', prc);
    return prc == 0;
  }
  return EnsureChunk(r->backing, ci);
}

// XPS360 7m: the crash tool's report on a faulting host address.
void DescribeHostFault(void* address) {
  const uintptr_t a = uintptr_t(address);
  if (g_lock.held_here()) {
    X7mDescribeLocked(a & ~(kHostPage - 1));
    return;
  }
  std::lock_guard<OwnedLock> guard(g_lock);
  X7mDescribeLocked(a & ~(kHostPage - 1));
}

bool g_gpu_all_views = false;

// XPS360 7k: watch-protection batch of this thread (see X7kFlushLocked).
void ProtectBatchBegin() { ++t_7k_depth; }
void ProtectBatchEnd() {
  if (t_7k_depth > 0) --t_7k_depth;
}
void ProtectBatchFlush() {
  if (!X7kPending()) return;
  const uint64_t t0 = xps360_stats::Ticks();  // XPS360 dt-f T0: incl. lock
  {
    std::lock_guard<OwnedLock> guard(g_lock);
    X7kFlushLocked();
  }
  xps360_stats::Add(xps360_stats::protect_7k_inline_ticks,
                    xps360_stats::Ticks() - t0);
}
// XPS360 dt-f T1: this thread's gathered spans, handed to another thread
// (nullptr when there are none). The shadow already says read-only; the
// kernel gets the protections when ProtectBatchApply runs.
void* ProtectBatchTake() {
  if (!X7kPending()) return nullptr;
  std::vector<X7kSpan>* v = t_7k_spans;
  t_7k_spans = nullptr;
  t_7k_lo = UINTPTR_MAX;
  t_7k_hi = 0;
  return v;
}
void ProtectBatchApply(void* taken) {
  if (!taken) return;
  std::vector<X7kSpan>* v = static_cast<std::vector<X7kSpan>*>(taken);
  X7kApplyTaken(*v);
  delete v;
}

// Run 33: give the view at |base| GPU access - the guest RAM view Vulkan
// imports (vulkan_shared_memory.cc). Its backed chunks are mapped again with
// the GPU bits (fixed mapping over the same direct memory), page accesses
// kept. Called at graphics setup, before any guest code runs.
bool MarkGpuView(void* base) {
  std::lock_guard<OwnedLock> guard(g_lock);
  Region* r = FindRegion(uintptr_t(base));
  if (!r) {
    XELOGE("memory_ps5: MarkGpuView {:X}: no view there", uintptr_t(base));
    return false;
  }
  if (r->gpu) return true;
  r->gpu = true;
  size_t remapped = 0;
  for (size_t ci = r->offset / kChunk;
       ci * kChunk < r->offset + (r->end - r->begin) &&
       ci < r->backing->chunk.size();
       ++ci) {
    if (r->backing->chunk[ci] >= 0) {
      MapChunkInto(r->backing, ci, r);
      ++remapped;
    }
  }
  XELOGI("memory_ps5: view {:X} +{:X} is the GPU view ({} chunks remapped)",
         r->begin, r->end - r->begin, remapped);
  return true;
}

// Guest fiber stacks (16 MiB each). Anonymous mmap on the console is capped at
// ~384 MiB in all (probe v2) and run 16 ran out at the second guest thread, so
// stacks come from direct memory instead: a reservation whose pages are all
// read/write except the lowest (the floor), backed 64 KiB at a time as the
// stack grows into it (HandleDemandFault; the handler runs on the sigaltstack).
// The top is backed now so the first frames never fault.
void* AllocFiberStack(size_t length, size_t floor_bytes, size_t initial) {
  std::lock_guard<OwnedLock> guard(g_lock);
  const size_t rlen = xe::round_up(length, kChunk);
  const uintptr_t a = Reserve(nullptr, rlen);
  if (!a) return nullptr;
  auto r = std::make_unique<Region>();
  r->begin = a;
  r->end = a + rlen;
  r->backing = NewBacking(rlen, false);
  r->private_backing = true;
  r->owns_reservation = true;
  r->page_acc.assign(rlen / kHostPage, kAccRW);
  SetPages(r->page_acc, a, a, xe::round_up(floor_bytes, kHostPage), kAccNone);
  r->backing->views.push_back(r.get());
  Region* rr = r.get();
  g_regions[a] = std::move(r);
  const size_t top = std::min(xe::round_up(initial, kChunk), rlen);
  if (!CommitRange(rr, a + rlen - top, top)) return nullptr;
  return reinterpret_cast<void*>(a);
}
}  // namespace ps5

}  // namespace memory

namespace xps360_stats {
// XPS360 dt-g: getrusage of this thread or of the process (log meters).
bool Usage(bool process, uint64_t out[4]) {
  struct rusage ru;
  if (getrusage(process ? RUSAGE_SELF : RUSAGE_THREAD, &ru) != 0) {
    return false;
  }
  out[0] = uint64_t(ru.ru_utime.tv_sec) * 1000000u + uint64_t(ru.ru_utime.tv_usec);
  out[1] = uint64_t(ru.ru_stime.tv_sec) * 1000000u + uint64_t(ru.ru_stime.tv_usec);
  out[2] = uint64_t(ru.ru_nivcsw);
  out[3] = uint64_t(ru.ru_nvcsw);
  return true;
}
}  // namespace xps360_stats
}  // namespace xe
