/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * Where the frame time goes, measured where threads wait (run 30). The      *
 * console's per-thread CPU clocks read 0 and its game threads never answer  *
 * a sampling signal, so the profile is counted at the spots that matter:    *
 *  - the global lock: contended acquisitions and the time they waited;      *
 *  - the GPU command thread: executing vs waiting for the guest;            *
 *  - pipeline compiles (vkCreateGraphicsPipelines), count and time;         *
 *  - each guest CPU (scheduler dispatch thread): time running guest code.   *
 * Every counter is one relaxed add of TSC ticks; the frame line every 60    *
 * swaps reads them (vulkan_command_processor.cc).                           *
 ******************************************************************************
 */

#ifndef XENIA_BASE_XPS360_STATS_H_
#define XENIA_BASE_XPS360_STATS_H_

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace xe {
namespace xps360_stats {

inline std::atomic<uint64_t> lock_contended{0};
inline std::atomic<uint64_t> lock_wait_ticks{0};
inline std::atomic<uint64_t> mutex_contended{0};
inline std::atomic<uint64_t> mutex_wait_ticks{0};
inline std::atomic<uint64_t> cp_exec_ticks{0};
inline std::atomic<uint64_t> cp_wait_ticks{0};
// XPS360 f2perf: the GPU thread's CPU time (us, getrusage at each swap), only
// while Fable II's dynamic 60 is armed (xps360_gamefix.h dyn60_armed).
inline std::atomic<uint64_t> gpu_thread_cpu_us{0};
inline std::atomic<uint64_t> pipeline_count{0};
inline std::atomic<uint64_t> pipeline_ticks{0};
// XPS360 gset: the GPU command thread's measured GPU time (timestamp
// queries), the total gpu_time_total_ns_ keeps - for the performance overlay.
inline std::atomic<uint64_t> gpu_ns_total{0};
constexpr int kGuestCpus = 8;
inline std::atomic<uint64_t> guest_cpu_busy_ticks[kGuestCpus];

// Write-watch cost (run 31): access-violation callbacks taken by guest
// memory, and every protection change our memory layer makes.
inline std::atomic<uint64_t> watch_faults{0};
inline std::atomic<uint64_t> watch_fault_ticks{0};
inline std::atomic<uint64_t> protect_calls{0};
inline std::atomic<uint64_t> protect_ticks{0};
// Run 34: protections that reached the kernel, and ones the shadow skipped.
inline std::atomic<uint64_t> protect_syscalls{0};
inline std::atomic<uint64_t> protect_skipped{0};
// 7k: texture-load watch protections gathered, flushes, their system calls.
inline std::atomic<uint64_t> protect_7k_gathered{0};
inline std::atomic<uint64_t> protect_7k_flushes{0};
inline std::atomic<uint64_t> protect_7k_syscalls{0};
// 2o: which guest pages fault, read or write (the per-frame ping-pong).
inline std::atomic<uint64_t> watch_faults_write{0};
struct FaultPage {
  std::atomic<uint32_t> page{0};  // guest address >> 12, 0 = free
  std::atomic<uint64_t> count{0};
  std::atomic<uint64_t> writes{0};
};
inline FaultPage fault_pages[128];
// 2r: hot-page demotion. Frame = guest swaps. A 4 KiB physical page that
// faulted in 3 frames in a row turns hot (and stays hot).
inline std::atomic<uint32_t> frame{0};
inline uint16_t page_last_frame[1 << 17];
inline uint8_t page_streak[1 << 17];
inline uint8_t page_hot[1 << 17];
inline std::atomic<uint32_t> hot_generation{0};
inline std::atomic<uint32_t> hot_pages{0};
// XPS360 8n last breath: submission numbers the GPU thread saw at its last
// guest swap (current, completed on the GPU); logged every second while
// frames are slow.
inline std::atomic<uint64_t> breath_submission{0}, breath_completed{0};
inline std::atomic<uint64_t> hot_hashes{0}, hot_hash_bytes{0}, hot_hash_ticks{0},
    hot_reloads{0};
inline void NoteFaultHeat(uint32_t physical) {
  const uint32_t p = (physical & 0x1FFFFFFF) >> 12;
  if (page_hot[p]) return;
  const uint16_t f = uint16_t(frame.load(std::memory_order_relaxed));
  if (page_last_frame[p] == f) return;
  page_streak[p] = page_last_frame[p] == uint16_t(f - 1) ? page_streak[p] + 1 : 1;
  page_last_frame[p] = f;
  if (page_streak[p] >= 3) {
    page_hot[p] = 1;
    hot_pages.fetch_add(1, std::memory_order_relaxed);
    hot_generation.fetch_add(1, std::memory_order_release);
  }
}
inline bool RangeHot(uint32_t physical, uint32_t length) {
  if (!length) return false;
  const uint32_t first = (physical & 0x1FFFFFFF) >> 12;
  const uint32_t last = std::min<uint32_t>(((physical & 0x1FFFFFFF) + length - 1) >> 12,
                                           (1u << 17) - 1);
  for (uint32_t p = first; p <= last; ++p) {
    if (page_hot[p]) return true;
  }
  return false;
}
// 2q: guest pages resolves wrote (and re-armed), same table shape.
inline FaultPage resolve_pages[128];
inline void NotePageIn(FaultPage* table, uint32_t guest_address, bool flag) {
  const uint32_t page = (guest_address >> 12) | 1u << 31;
  uint32_t slot = (page * 2654435761u) >> 25;
  for (int probe = 0; probe < 8; ++probe, slot = (slot + 1) & 127) {
    uint32_t cur = table[slot].page.load(std::memory_order_relaxed);
    if (cur == 0 && table[slot].page.compare_exchange_strong(cur, page)) {
      cur = page;
    }
    if (cur == page) {
      table[slot].count.fetch_add(1, std::memory_order_relaxed);
      if (flag) table[slot].writes.fetch_add(1, std::memory_order_relaxed);
      return;
    }
  }
}
inline void NoteFault(uint32_t guest_address, bool is_write) {
  if (is_write) watch_faults_write.fetch_add(1, std::memory_order_relaxed);
  const uint32_t page = (guest_address >> 12) | 1u << 31;
  uint32_t slot = (page * 2654435761u) >> 25;
  for (int probe = 0; probe < 8; ++probe, slot = (slot + 1) & 127) {
    uint32_t cur = fault_pages[slot].page.load(std::memory_order_relaxed);
    if (cur == 0 && fault_pages[slot].page.compare_exchange_strong(cur, page)) {
      cur = page;
    }
    if (cur == page) {
      fault_pages[slot].count.fetch_add(1, std::memory_order_relaxed);
      if (is_write) fault_pages[slot].writes.fetch_add(1, std::memory_order_relaxed);
      return;
    }
  }
}

// XPS360 5k: a counter only the GPU command thread adds to. A plain add,
// no locked instruction (a lock inc right after vkUpdateDescriptorSets waited
// for its descriptor stores to drain: ~0.3 ms a frame over all of them).
struct OwnCounter {
  std::atomic<uint64_t> v;
  constexpr OwnCounter(uint64_t x = 0) : v(x) {}
  uint64_t load(std::memory_order o = std::memory_order_relaxed) const {
    return v.load(o);
  }
};
inline void Add(OwnCounter& counter, uint64_t value) {
  counter.v.store(counter.v.load(std::memory_order_relaxed) + value,
                  std::memory_order_relaxed);
}
// GPU run 1: the GPU thread's per-draw work.
inline OwnCounter draws{0};
inline OwnCounter desc_const_writes{0};
inline OwnCounter desc_tex_vertex_writes{0};
inline OwnCounter desc_tex_pixel_writes{0};
inline OwnCounter desc_binds{0};
inline OwnCounter desc_update_ticks{0};
inline OwnCounter bindings_ticks{0};
inline OwnCounter desc_cache_hits{0};  // 2s
inline OwnCounter noop_draws{0};  // 2v
inline OwnCounter small_resolves{0};  // 2w
inline OwnCounter clean_draws{0};  // 2y
inline OwnCounter rt_update_skips{0};  // 2z
inline OwnCounter sysconst_skips{0};  // 3a
inline std::atomic<uint64_t> sc_miss_state{0}, sc_miss_fetch{0}, sc_miss_key{0};  // 3e
inline std::atomic<uint64_t> g4_sc_uploads{0}, g4_fetch_uploads{0},
    g4_fetch_reuses{0}, g4_count_lazy{0}, g4_vgt_skips{0},
    g4_reg_fast{0};  // 4g
// 4h: GPU Submit thread batching. Causes: [0] next job [1] a wait/drain
// [2] deadline [3] job limit.
inline std::atomic<uint64_t> h4_jobs{0}, h4_batches{0}, h4_held{0},
    h4_adopt_swaps{0}, h4_adopted{0};
inline std::atomic<uint64_t> h4_cause[4];  // 4h
inline std::atomic<uint64_t> rtt_copies{0}, rtt_fallbacks{0};  // 3d
// 5w: 3d fallbacks by reason (names: kRttReasonNames in syscall_stats_ps5.cc;
// set in Xps360ResolveToTexture's fallback lambda).
inline constexpr uint32_t kRttReasonCount = 40;
inline std::atomic<uint64_t> rtt_reasons[kRttReasonCount]{};  // 5w
// 5x measure (GPU thread only): texture slots used / re-keyed / key changed,
// fetch-constant memo hits (same 6 dwords seen recently), RequestTextures
// calls; constant buffers rewritten (system, float VS, float PS, bool/loop),
// float bytes copied, ticks in UpdateBindings' constant upload section.
inline std::atomic<uint64_t> x5_tex_calls{0}, x5_slots_used{0},
    x5_slots_rekeyed{0}, x5_key_changed{0}, x5_memo_hits{0};
inline std::atomic<uint64_t> x5_cb_writes[4]{}, x5_float_bytes{0},
    x5_const_ticks{0};
inline std::atomic<uint64_t> mem_recycle_hits{0}, mem_recycle_misses{0},
    textures_evicted_by_cap{0};  // 3f
inline std::atomic<uint64_t> texture_loads{0}, texture_load_bytes{0};  // 2t
// 2t: the last texture loads (GPU thread only), for the stutter line.
struct LoadRecord {
  uint32_t frame, address, size, width, height, format, mips;
};
inline LoadRecord load_ring[256];
inline uint32_t load_ring_next = 0;
// 2x: the last resolves (GPU thread only).
struct ResolveRecord {
  uint32_t frame, address, size;
};
inline ResolveRecord resolve_ring[128];
inline uint32_t resolve_ring_next = 0;
inline void NoteResolve(uint32_t address, uint32_t size) {
  resolve_ring[resolve_ring_next++ & 127] = {
      frame.load(std::memory_order_relaxed), address, size};
}
inline void NoteLoad(uint32_t address, uint32_t size, uint32_t width,
                     uint32_t height, uint32_t format, uint32_t mips) {
  load_ring[load_ring_next++ & 255] = {frame.load(std::memory_order_relaxed),
                                       address, size, width, height, format, mips};
}
inline uint64_t Ticks() { return __builtin_ia32_rdtsc(); }
inline void Add(std::atomic<uint64_t>& counter, uint64_t value) {
  counter.fetch_add(value, std::memory_order_relaxed);
}

// 7e: texture work on the GPU thread, for the "7e stutter textures" line:
// LoadTextureData when it loads (RequestRange + load dispatches + watch),
// CreateTexture (Vulkan image + memory + views), and this thread's own waits
// for contended locks (xps360_spin_lock).
inline std::atomic<uint64_t> texture_load_ticks{0}, texture_create_ticks{0},
    texture_creates{0};
inline thread_local uint64_t tl_lock_wait_ticks = 0;
struct Scope7e {
  explicit Scope7e(std::atomic<uint64_t>& slot) : slot_(slot), t0_(Ticks()) {}
  ~Scope7e() { Add(slot_, Ticks() - t0_); }
  Scope7e(const Scope7e&) = delete;
  Scope7e& operator=(const Scope7e&) = delete;
  std::atomic<uint64_t>& slot_;
  uint64_t t0_;
};
struct Snap7e {
  uint64_t load, create, creates, lock, prot, prot_sys, prot_ticks;
};
inline Snap7e Now7e() {
  return {texture_load_ticks.load(std::memory_order_relaxed),
          texture_create_ticks.load(std::memory_order_relaxed),
          texture_creates.load(std::memory_order_relaxed),
          tl_lock_wait_ticks,
          protect_calls.load(std::memory_order_relaxed),
          protect_syscalls.load(std::memory_order_relaxed),
          protect_ticks.load(std::memory_order_relaxed)};
}
inline Snap7e prev7e{};  // GPU thread only

// Who holds the global lock, and how long (run 31): total held time, and
// per call site (the lock() return address) every hold over ~5 us. The frame
// line prints the top sites as link addresses for llvm-symbolizer.
inline std::atomic<uint64_t> lock_hold_ticks{0};
struct HoldSite {
  std::atomic<uintptr_t> site{0};
  std::atomic<uint64_t> count{0};
  std::atomic<uint64_t> ticks{0};
  // XPS360 dt-g: the same, per frame (the GPU thread takes it every swap for
  // the stutter line's top holders).
  std::atomic<uint64_t> fticks{0};
};
constexpr int kHoldSites = 128;
inline HoldSite hold_sites[kHoldSites];
// XPS360 dt-g: global-lock hold time of the GPU command thread (it marks
// itself at every swap) - the share of the holds the guest waits behind.
inline thread_local bool tl_gpu_thread = false;
inline std::atomic<uint64_t> gpu_hold_ticks{0};
inline void NoteHold(uintptr_t site, uint64_t ticks) {
  Add(lock_hold_ticks, ticks);
  if (tl_gpu_thread) Add(gpu_hold_ticks, ticks);  // XPS360 dt-g
  if (ticks < 8000 || !site) return;
  const uint64_t h = (uint64_t(site) * 0x9E3779B97F4A7C15ull) >> 57;
  for (int probe = 0; probe < 16; ++probe) {
    HoldSite& s = hold_sites[(h + probe) & (kHoldSites - 1)];
    uintptr_t cur = s.site.load(std::memory_order_relaxed);
    if (cur == 0 && s.site.compare_exchange_strong(cur, site)) cur = site;
    if (cur != site) continue;
    Add(s.count, 1);
    Add(s.ticks, ticks);
    Add(s.fticks, ticks);  // XPS360 dt-g
    return;
  }
}

// XPS360 dt-f T0 texture meter (no behaviour change), printed on stutter
// frames ("XPS360 dt-f T0" line):
// - page-protection system calls by size (host pages in the call: 1, 2-4,
//   5-16, 17+), count and time, all threads (T2 input);
// - the 7k flush: time on the GPU thread (inline, with its lock wait) vs on
//   the GPU Submit thread (T1, ps5_tex_async_watch);
// - batched texture loads (LoadTexturesData, 2+ textures; the 7e load time
//   only covers single loads): whole time, textures, the watch block;
// - load barrier points (each ends an open render pass) and scratch-buffer
//   regrows.
inline std::atomic<uint64_t> prot_hist_n[4], prot_hist_ticks[4];
inline void NoteProtectCall(uint64_t pages, uint64_t ticks) {
  const int b = pages <= 1 ? 0 : pages <= 4 ? 1 : pages <= 16 ? 2 : 3;
  Add(prot_hist_n[b], 1);
  Add(prot_hist_ticks[b], ticks);
}
inline std::atomic<uint64_t> protect_7k_inline_ticks{0},
    protect_7k_worker_ticks{0}, protect_7k_worker_applies{0};
inline std::atomic<uint64_t> texture_batch_ticks{0}, texture_batch_textures{0},
    texture_batch_calls{0}, texture_watch_ticks{0}, texture_load_barriers{0},
    scratch_regrows{0}, scratch_regrow_bytes{0};

// XPS360 dt-g meters (log only) and the lean texture watch:
// - 7k flushes made inline on the gathering thread (memory_ps5.cc), by
//   cause: another protection call overlapping the gathered range, or the
//   span cap; count, system calls, ticks. They run inside the caller's
//   locks (PhysicalHeap::EnableAccessCallbacks holds the global lock), so
//   guest threads wait behind them.
// - x7k_lean (ps5_tex_watch_lean, set by the GPU code at start): no inline
//   flush for an overlapping call that is not a read-only request (the
//   shadow rule keeps the later apply exact), a read-only one applies only
//   its own range, and the span cap is 65536 instead of 4096.
inline bool x7k_lean = false;
inline std::atomic<uint64_t> x7k_overlap_flushes{0}, x7k_overlap_sys{0},
    x7k_overlap_ticks{0}, x7k_cap_flushes{0}, x7k_cap_sys{0},
    x7k_cap_ticks{0}, x7k_lean_applies{0}, x7k_lean_skips{0};
// - pipeline creation threads: time building (all / background requests),
//   how many build at once (now / the most since the GPU thread last took
//   it) - pipeline_creation_queue.h.
inline std::atomic<uint64_t> dtg_create_ticks{0}, dtg_create_bg_ticks{0};
inline std::atomic<int64_t> dtg_creating{0}, dtg_creating_max{0};
inline void DtgCreating(int64_t delta) {
  const int64_t now = dtg_creating.fetch_add(delta) + delta;
  int64_t cur = dtg_creating_max.load(std::memory_order_relaxed);
  while (now > cur && !dtg_creating_max.compare_exchange_weak(cur, now)) {
  }
}
// - the guest thread that swaps (xps360_6c.inc X6cOnSwap): its own CPU time
//   and context switches between its swaps (getrusage RUSAGE_THREAD).
inline std::atomic<uint64_t> dtg_swap_cpu_us{0}, dtg_swap_ivcsw{0},
    dtg_swap_vcsw{0};
// Set by the GPU code when the meter line is on (ps5_direct_wait_log).
inline std::atomic<bool> dtg_meter_on{false};
// getrusage of the calling thread (process = false) or of the process: user
// us, system us, involuntary and voluntary context switches. memory_ps5.cc.
bool Usage(bool process, uint64_t out[4]);

}  // namespace xps360_stats
}  // namespace xe

#endif  // XENIA_BASE_XPS360_STATS_H_
