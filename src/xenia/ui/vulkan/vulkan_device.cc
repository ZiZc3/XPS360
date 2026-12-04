/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2025 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/ui/vulkan/vulkan_device.h"

#include "xenia/base/assert.h"
#include "xenia/base/logging.h"
#include "xenia/base/platform.h"

#include <algorithm>
#include <cstdlib>  // XPS360 6s include
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#if XE_PLATFORM_PS5
#include <atomic>
#include <deque>
#include <map>
#include <mutex>
#include <utility>

#include "xenia/base/cvar.h"
#include "xenia/base/xps360_stats.h"  // XPS360 3f
#if XE_PLATFORM_PS5
#include "xenia/ui/vulkan/xps360_fgen_methods.h"  // XPS360 lsfg
namespace xe {
namespace ui {
namespace vulkan {
int32_t Xps360FrameGenMethod();  // xps360_fgen.inc
}  // namespace vulkan
}  // namespace ui
}  // namespace xe
#endif
#include "xenia/base/clock.h"  // XPS360 4e (queue table)

#if XE_PLATFORM_PS5
DEFINE_bool(ps5_queue_stats, true,
            "XPS360: per call site of the Vulkan queue lock, the waits for it "
            "and how long it was held (vkQueueSubmit / vkQueuePresentKHR), "
            "logged every 5 s as 'XPS360 4e queue'.",
            "XPS360");
DECLARE_bool(ps5_uber);  // XPS360 5u declare
DEFINE_bool(ps5_gpl, false,  // XPS360 GPL cvar
            "XPS360: new pipelines are fast-linked from "
            "VK_EXT_graphics_pipeline_library parts (vertex input, "
            "pre-rasterization, fragment shader, fragment output; each "
            "compiled once) and the optimized pipeline is swapped in later. "
            "Off: Edge's monolithic compile.",
            "XPS360");
DEFINE_string(ps5_radv_env, "",  // XPS360 6s env cvar
              "XPS360 6s: environment for the PS5 RADV, set before the device "
              "is created: NAME=value;NAME2=value (diagnostics).",
              "XPS360");
DEFINE_bool(ps5_shader_objects, true,  // XPS360 5s cvar, 6e on
            "XPS360: the device also enables VK_EXT_shader_object and "
            "VK_EXT_extended_dynamic_state3 (ubershader plan; off until the "
            "uber path is integrated).",
            "XPS360");
// XPS360 4g (queue cvars).
DEFINE_bool(ps5_queue_prewait, true,
            "XPS360: a queue submission waits for its semaphores' signals to "
            "be submitted (and the GPU Submit thread for driver ring room) "
            "before taking the queue lock, not inside vkQueueSubmit.",
            "XPS360");
DEFINE_uint32(ps5_queue_ring_prewait_kb, 2048,
              "XPS360: driver command-ring room (KiB) the GPU Submit thread "
              "waits for before taking the queue lock. 0: none.",
              "XPS360");
DEFINE_uint32(ps5_radv_ring_mib, 64,
              "XPS360: the driver's command ring in MiB (16-256), set before "
              "the device is made. 0: the driver's 16 MiB.",
              "XPS360");
DEFINE_uint32(ps5_radv_sleep_us, 100,
              "XPS360: the driver's sleep step (us) when it waits for the GPU "
              "after its 1.5 ms spin. 0: the driver's 1000.",
              "XPS360");
// The 4g driver's entry points (radv_p3b_patch.py). Weak: null with an older
// driver archive.
extern "C" {
__attribute__((weak)) int radv_ps5_xps360_wait_submitted(
    uint32_t count, const VkSemaphore* semaphores);
__attribute__((weak)) void radv_ps5_xps360_ring_prewait(uint32_t words);
__attribute__((weak)) unsigned radv_ps5_xps360_submit_stats(uint64_t* out,
                                                            unsigned count);
}
// XPS360 4h (driver entry points, radv_p3c_patch.py; weak).
extern "C" {
__attribute__((weak)) unsigned radv_ps5_xps360_flush_stats(uint64_t* out,
                                                           unsigned count);
__attribute__((weak)) unsigned radv_ps5_xps360_submit_totals(uint64_t* out,
                                                             unsigned count);
}
DEFINE_uint32(ps5_radv_flush_mode, 2,
              "XPS360: how the driver's submission words reach the GPU. 0: "
              "copied, then CLFLUSHOPT over every line (the driver's way); 1: "
              "streamed (non-temporal) copy, no flush; 2: probed on the first "
              "submission - no flush if the GPU reads unflushed words, else 1. "
              "Needs the 4h driver.",
              "XPS360");

namespace xe {
namespace ui {
namespace vulkan {
namespace {
struct Xps360QueueSite {
  std::atomic<uintptr_t> site{0};
  std::atomic<uint64_t> count{0}, waited{0}, held{0}, held_max{0};
};
constexpr int kXps360QueueSites = 16;
Xps360QueueSite g_xps360_queue_sites[kXps360QueueSites];
std::atomic<uint64_t> g_xps360_queue_last_report{0};
// XPS360 4g (prewait counters).
std::atomic<uint64_t> g_xps360_prewaits{0}, g_xps360_prewait_ticks{0};
// XPS360 4h (per-source table): queue calls, and the driver's submissions,
// AGC calls, words and flush+AGC ns made while the source held the lock.
struct Xps360SourceStats {
  std::atomic<uint64_t> calls{0}, drv{0}, agc{0}, words{0}, drv_ns{0},
      held{0};
};
Xps360SourceStats g_xps360_sources[VulkanDevice::Queue::kXps360SrcCount];
thread_local uint32_t t_xps360_depth = 0;  // recursive queue lock
thread_local uint32_t t_xps360_src = 0;
thread_local uint64_t t_xps360_totals[4];
void Xps360SourceEnter() {
  if (t_xps360_depth++) {
    return;
  }
  t_xps360_src = VulkanDevice::Queue::xps360_source_;
  if (!radv_ps5_xps360_submit_totals ||
      radv_ps5_xps360_submit_totals(t_xps360_totals, 4) != 4) {
    t_xps360_totals[0] = t_xps360_totals[1] = t_xps360_totals[2] =
        t_xps360_totals[3] = 0;
  }
}

Xps360QueueSite* Xps360QueueSiteFor(uintptr_t site) {
  for (auto& s : g_xps360_queue_sites) {
    uintptr_t cur = s.site.load(std::memory_order_relaxed);
    if (cur == 0 && s.site.compare_exchange_strong(cur, site)) cur = site;
    if (cur == site) return &s;
  }
  return nullptr;
}

void Xps360QueueReport(uint64_t now) {
  const double tpm =
      double(xe::Clock::host_tick_frequency_platform()) / 1000.0;
  uint64_t last = g_xps360_queue_last_report.load(std::memory_order_relaxed);
  if (last == 0) {
    g_xps360_queue_last_report.compare_exchange_strong(last, now);
    return;
  }
  const double ms = double(now - last) / tpm;
  if (ms < 5000.0 ||
      !g_xps360_queue_last_report.compare_exchange_strong(last, now)) {
    return;
  }
  const double s = ms / 1000.0;
  std::string line;
  for (auto& q : g_xps360_queue_sites) {
    const uintptr_t a = q.site.load(std::memory_order_relaxed);
    const uint64_t c = q.count.exchange(0), w = q.waited.exchange(0),
                   h = q.held.exchange(0), m = q.held_max.exchange(0);
    if (!a || !c) continue;
    line += fmt::format(" {:x}:{:.0f}/s:wait {:.2f}ms/s:held {:.2f}ms/s:max {:.2f}ms",
                        a - 0x400000, double(c) / s, double(w) / tpm / s,
                        double(h) / tpm / s, double(m) / tpm);
  }
  XELOGI("XPS360 4e queue: per lock site (link addr:acquisitions/s:wait:held:"
         "longest hold){}",
         line);
  {  // XPS360 4g (driver line)
    const uint64_t pw = g_xps360_prewaits.exchange(0),
                   pt = g_xps360_prewait_ticks.exchange(0);
    uint64_t r[11] = {};
    if (radv_ps5_xps360_submit_stats &&
        radv_ps5_xps360_submit_stats(r, 11) == 11) {
      XELOGI("XPS360 4g radv submit: {:.0f}/s, {:.0f} kwords/s; under the "
             "driver lock: claim (ring wait) {:.2f} ms/s (max {:.2f} ms), copy "
             "{:.2f} ms/s, flush+AGC {:.2f} ms/s; before it: semaphore wait "
             "{:.2f} ms/s, driver lock wait {:.2f} ms/s; longest submission "
             "{:.2f} ms; driver prewaits {:.2f} ms/s ({:.0f}/s); queue "
             "prewaits {:.2f} ms/s ({:.0f}/s)",
             double(r[0]) / s, double(r[1]) / 1024.0 / s, double(r[4]) / 1e6 / s,
             double(r[8]) / 1e6, double(r[5]) / 1e6 / s, double(r[6]) / 1e6 / s,
             double(r[2]) / 1e6 / s, double(r[3]) / 1e6 / s, double(r[7]) / 1e6,
             double(r[9]) / 1e6 / s, double(r[10]) / s, double(pt) / tpm / s,
             double(pw) / s);
    } else {
      XELOGI("XPS360 4g radv submit: no 4g driver; queue prewaits {:.2f} ms/s "
             "({:.0f}/s)",
             double(pt) / tpm / s, double(pw) / s);
    }
  }
  {  // XPS360 4h (per-source line)
    constexpr uint32_t n = VulkanDevice::Queue::kXps360SrcCount;
    static const char* const kNames[n] = {
        "other",       "swap",        "primary-end",     "mid-frame",
        "guest-sync",  "guest-fence", "query",           "await",
        "end-other",   "held-fences", "fence-only",      "refresher-fence",
        "paint",       "present",     "sparse",          "fault-copy"};
    uint64_t c[n], d[n], a[n], w[n], ns[n], h[n];
    for (uint32_t i = 0; i < n; ++i) {
      Xps360SourceStats& st = g_xps360_sources[i];
      c[i] = st.calls.exchange(0);
      d[i] = st.drv.exchange(0);
      a[i] = st.agc.exchange(0);
      w[i] = st.words.exchange(0);
      ns[i] = st.drv_ns.exchange(0);
      h[i] = st.held.exchange(0);
    }
    // Per frame = per swap; with no swaps in the window, per second.
    const double swaps = double(c[VulkanDevice::Queue::kXps360SrcSwap]) / s;
    const double per = swaps > 0.0 ? swaps * s : s;
    std::string src_line;
    uint64_t total_c = 0, total_d = 0;
    for (uint32_t i = 0; i < n; ++i) {
      if (!c[i]) continue;
      total_c += c[i];
      total_d += d[i];
      src_line += fmt::format(
          " {}:{:.2f}(drv {:.2f}, agc {:.0f}/s, {:.0f} kw/s, flush+AGC "
          "{:.2f} ms/s, lock {:.2f} ms/s)",
          kNames[i], double(c[i]) / per, double(d[i]) / per,
          double(a[i]) / s, double(w[i]) / 1024.0 / s, double(ns[i]) / 1e6 / s,
          double(h[i]) / tpm / s);
    }
    XELOGI("XPS360 4h submissions by source ({:.1f} swaps/s; per frame: queue "
           "calls {:.2f}, driver submissions {:.2f}):{}",
           swaps, double(total_c) / per, double(total_d) / per, src_line);
  }
  if (radv_ps5_xps360_flush_stats) {  // XPS360 4h (radv flush line)
    uint64_t f[8] = {};
    if (radv_ps5_xps360_flush_stats(f, 8) == 8) {
      static const char* const kModes[3] = {"flushed every line", "streamed",
                                            "copied, no flush (coherent)"};
      static const char* const kProbe[5] = {"not run", "coherent",
                                            "flushed round failed",
                                            "stale words ran", "timeout"};
      XELOGI("XPS360 4h radv flush: words {} (probe: {}); flush {:.2f} ms/s "
             "(longest {:.3f} ms), sceAgcDriverSubmitDcb {:.2f} ms/s for "
             "{:.0f} calls/s (longest {:.3f} ms), kick signal {:.2f} ms/s",
             kModes[std::min<uint64_t>(f[6], 2)],
             kProbe[std::min<uint64_t>(f[7], 4)], double(f[0]) / 1e6 / s,
             double(f[4]) / 1e6, double(f[1]) / 1e6 / s, double(f[3]) / s,
             double(f[5]) / 1e6, double(f[2]) / 1e6 / s);
    }
  }
  {  // XPS360 4h (batching line)
    namespace st = xe::xps360_stats;
    const uint64_t j = st::h4_jobs.exchange(0), b = st::h4_batches.exchange(0),
                   hd = st::h4_held.exchange(0),
                   as = st::h4_adopt_swaps.exchange(0),
                   ad = st::h4_adopted.exchange(0);
    uint64_t cs[4];
    for (int i = 0; i < 4; ++i) cs[i] = st::h4_cause[i].exchange(0);
    if (j || ad) {
      XELOGI("XPS360 4h submit batching: {:.0f} jobs/s in {:.0f} submissions/s "
             "({:.2f} each); held {:.0f}/s, let go by next job {:.0f}/s, a "
             "wait {:.0f}/s, deadline {:.0f}/s, limit {:.0f}/s; swaps took "
             "{:.0f} held jobs/s ({:.0f} swaps/s)",
             double(j) / s, double(b) / s, b ? double(j) / double(b) : 0.0,
             double(hd) / s, double(cs[0]) / s, double(cs[1]) / s,
             double(cs[2]) / s, double(cs[3]) / s, double(ad) / s,
             double(as) / s);
    }
  }
}
}  // namespace

__attribute__((noinline)) uintptr_t VulkanDevice::Queue::Xps360QueueAcquired(
    uint64_t t0) {
  if (!cvars::ps5_queue_stats) {
    return 0;
  }
  // Inlined Acquisition: the return address is in the function that took the
  // queue (AcquireFenceAndSubmit, Xps360SubmitRun, the presenter...).
  const uintptr_t site = reinterpret_cast<uintptr_t>(__builtin_return_address(0));
  Xps360QueueSite* s = Xps360QueueSiteFor(site);
  if (s) {
    s->count.fetch_add(1, std::memory_order_relaxed);
    s->waited.fetch_add(Xps360QueueTicks() - t0, std::memory_order_relaxed);
  }
  Xps360SourceEnter();  // XPS360 4h (source and driver totals at the lock)
  return site;
}

// XPS360 4h (attribute): the outermost hold of this thread ends.
__attribute__((noinline)) void VulkanDevice::Queue::Xps360QueueAttribute(
    uint64_t t_acquired) {
  if (!t_xps360_depth || --t_xps360_depth) {
    return;
  }
  uint64_t now[4] = {};
  if (radv_ps5_xps360_submit_totals) {
    radv_ps5_xps360_submit_totals(now, 4);
  }
  Xps360SourceStats& st = g_xps360_sources[std::min<uint32_t>(
      t_xps360_src, uint32_t(kXps360SrcCount) - 1)];
  st.calls.fetch_add(1, std::memory_order_relaxed);
  if (now[0] >= t_xps360_totals[0]) {
    st.drv.fetch_add(now[0] - t_xps360_totals[0], std::memory_order_relaxed);
    st.agc.fetch_add(now[1] - t_xps360_totals[1], std::memory_order_relaxed);
    st.words.fetch_add(now[2] - t_xps360_totals[2], std::memory_order_relaxed);
    st.drv_ns.fetch_add(now[3] - t_xps360_totals[3],
                        std::memory_order_relaxed);
  }
  st.held.fetch_add(Xps360QueueTicks() - t_acquired,
                    std::memory_order_relaxed);
}

__attribute__((noinline)) void VulkanDevice::Queue::Xps360QueueReleased(
    uintptr_t site, uint64_t t_acquired) {
  const uint64_t now = Xps360QueueTicks();
  const uint64_t held = now - t_acquired;
  Xps360QueueSite* s = Xps360QueueSiteFor(site);
  if (s) {
    s->held.fetch_add(held, std::memory_order_relaxed);
    uint64_t m = s->held_max.load(std::memory_order_relaxed);
    while (held > m &&
           !s->held_max.compare_exchange_weak(m, held, std::memory_order_relaxed)) {
    }
  }
  Xps360QueueReport(now);
}

// XPS360 4g (queue prewait).
void VulkanDevice::Queue::Xps360Prewait(uint32_t semaphore_count,
                                        const VkSemaphore* semaphores,
                                        uint32_t ring_words) {
  if (!cvars::ps5_queue_prewait) {
    return;
  }
  const bool semaphores_wait =
      semaphore_count && radv_ps5_xps360_wait_submitted;
  const bool ring_wait = ring_words && radv_ps5_xps360_ring_prewait;
  if (!semaphores_wait && !ring_wait) {
    return;
  }
  const uint64_t t0 = Xps360QueueTicks();
  if (semaphores_wait) {
    radv_ps5_xps360_wait_submitted(semaphore_count, semaphores);
  }
  if (ring_wait) {
    radv_ps5_xps360_ring_prewait(ring_words);
  }
  g_xps360_prewaits.fetch_add(1, std::memory_order_relaxed);
  g_xps360_prewait_ticks.fetch_add(Xps360QueueTicks() - t0,
                                   std::memory_order_relaxed);
}
}  // namespace vulkan
}  // namespace ui
}  // namespace xe
#endif  // XPS360 4e (queue table)

DECLARE_bool(ps5_memory_recycler);  // XPS360 3f (app_ps5)
#endif

namespace xe {
namespace ui {
namespace vulkan {

#if XE_PLATFORM_PS5
// XPS360 3f: device-memory recycler. See patch_src_ps5.py section 3f.
namespace xps360_recycler {

constexpr VkDeviceSize kPage = 16 * 1024;  // the console driver's page
constexpr VkDeviceSize kLargest = 48ull * 1024 * 1024;
constexpr VkDeviceSize kBudget = 128ull * 1024 * 1024;

PFN_vkAllocateMemory allocate_fn = nullptr;
PFN_vkFreeMemory free_fn = nullptr;
VkDevice installed_device = VK_NULL_HANDLE;
uint32_t recyclable_types = 0;  // memory types that are DEVICE_LOCAL only

using Key = std::pair<uint32_t, VkDeviceSize>;  // (memory type, rounded size)
struct Pooled {
  VkDeviceMemory memory;
  uint64_t serial;
};
std::mutex mutex;
// Allocations made through the recycler and still owned: memory -> key.
std::unordered_map<VkDeviceMemory, Key> live;
// Free memory by key; each list oldest first, reuse takes the newest.
std::map<Key, std::vector<Pooled>> pooled;
// Every entry ever pooled, oldest first; entries reused since are skipped.
std::deque<std::pair<uint64_t, Key>> order;
VkDeviceSize pooled_bytes = 0;
size_t pooled_count = 0;
uint64_t next_serial = 0;
uint64_t given_back = 0;
std::atomic<uint64_t> calls{0};

VkDeviceSize Rounded(VkDeviceSize size) {
  return (size + kPage - 1) & ~(kPage - 1);
}

// Under mutex: the oldest pooled entry goes back to the driver.
bool ReleaseOldestLocked() {
  while (!order.empty()) {
    const std::pair<uint64_t, Key> entry = order.front();
    order.pop_front();
    auto it = pooled.find(entry.second);
    // A list's front is its oldest entry; an older serial was reused since.
    if (it == pooled.end() || it->second.front().serial != entry.first) {
      continue;
    }
    const VkDeviceMemory memory = it->second.front().memory;
    it->second.erase(it->second.begin());
    if (it->second.empty()) pooled.erase(it);
    pooled_bytes -= entry.second.second;
    --pooled_count;
    ++given_back;
    free_fn(installed_device, memory, nullptr);
    return true;
  }
  return false;
}

// Under mutex: drops order entries for memory reused since (keeps it small).
void CompactOrderLocked() {
  if (order.size() < 4 * pooled_count + 4096) return;
  std::vector<std::pair<uint64_t, Key>> present;
  present.reserve(pooled_count);
  for (const auto& list : pooled) {
    for (const Pooled& p : list.second) present.emplace_back(p.serial, list.first);
  }
  std::sort(present.begin(), present.end(),
            [](const std::pair<uint64_t, Key>& a,
               const std::pair<uint64_t, Key>& b) { return a.first < b.first; });
  order.assign(present.begin(), present.end());
}

void MaybeLog() {
  if ((calls.fetch_add(1, std::memory_order_relaxed) & 4095) != 4095) return;
  VkDeviceSize held;
  size_t held_count;
  uint64_t back;
  size_t live_count;
  {
    std::lock_guard<std::mutex> lock(mutex);
    held = pooled_bytes;
    held_count = pooled_count;
    back = given_back;
    live_count = live.size();
  }
  XELOGI("XPS360 mem recycler: reused {} new {} given back {} held {} ({} MB) "
         "live {}",
         xps360_stats::mem_recycle_hits.load(std::memory_order_relaxed),
         xps360_stats::mem_recycle_misses.load(std::memory_order_relaxed), back,
         held_count, held >> 20, live_count);
}

VKAPI_ATTR VkResult VKAPI_CALL Allocate(VkDevice device,
                                        const VkMemoryAllocateInfo* info,
                                        const VkAllocationCallbacks* allocator,
                                        VkDeviceMemory* memory) {
  const VkBaseInStructure* next =
      static_cast<const VkBaseInStructure*>(info->pNext);
  // Only no extension structure or a lone dedicated-allocation hint. On RADV
  // requiresDedicatedAllocation is only set for shareable (external) images,
  // which come with export/import structures and so never get here.
  const bool plain =
      !next || (next->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO &&
                !next->pNext);
  if (device != installed_device || allocator || !plain ||
      info->memoryTypeIndex >= 32 ||
      !(recyclable_types & (UINT32_C(1) << info->memoryTypeIndex)) ||
      info->allocationSize > kLargest) {
    return allocate_fn(device, info, allocator, memory);
  }
  const VkDeviceSize size = Rounded(info->allocationSize);
  bool reused = false;
  {
    std::lock_guard<std::mutex> lock(mutex);
    // Same type, the same size or up to a quarter larger.
    auto it = pooled.lower_bound(Key(info->memoryTypeIndex, size));
    if (it != pooled.end() && it->first.first == info->memoryTypeIndex &&
        it->first.second <= size + size / 4) {
      const Key found = it->first;
      *memory = it->second.back().memory;
      it->second.pop_back();
      if (it->second.empty()) pooled.erase(it);
      pooled_bytes -= found.second;
      --pooled_count;
      CompactOrderLocked();
      live.emplace(*memory, found);
      reused = true;
    }
  }
  if (reused) {
    xps360_stats::Add(xps360_stats::mem_recycle_hits, 1);
    MaybeLog();
    return VK_SUCCESS;
  }
  // New memory. Without the dedicated hint (any image or buffer can take it
  // later; offset 0 of an allocation meets every alignment), rounded up.
  VkMemoryAllocateInfo plain_info = *info;
  plain_info.pNext = nullptr;
  plain_info.allocationSize = size;
  VkResult result = allocate_fn(device, &plain_info, nullptr, memory);
  if (result != VK_SUCCESS) {
    // Short of memory: give back everything pooled and try once more.
    {
      std::lock_guard<std::mutex> lock(mutex);
      while (ReleaseOldestLocked()) {
      }
    }
    result = allocate_fn(device, &plain_info, nullptr, memory);
    if (result != VK_SUCCESS) return result;
  }
  xps360_stats::Add(xps360_stats::mem_recycle_misses, 1);
  {
    std::lock_guard<std::mutex> lock(mutex);
    live.emplace(*memory, Key(info->memoryTypeIndex, size));
  }
  MaybeLog();
  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL Free(VkDevice device, VkDeviceMemory memory,
                                const VkAllocationCallbacks* allocator) {
  if (memory != VK_NULL_HANDLE && device == installed_device && !allocator) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = live.find(memory);
    if (it != live.end()) {
      const Key key = it->second;
      live.erase(it);
      while (pooled_bytes + key.second > kBudget && ReleaseOldestLocked()) {
      }
      const uint64_t serial = ++next_serial;
      pooled[key].push_back({memory, serial});
      order.emplace_back(serial, key);
      pooled_bytes += key.second;
      ++pooled_count;
      return;
    }
  }
  free_fn(device, memory, allocator);
}

void Install(VulkanDevice::Functions& dfn,
             const VkPhysicalDeviceMemoryProperties& properties,
             VkDevice device) {
  if (!cvars::ps5_memory_recycler || installed_device != VK_NULL_HANDLE ||
      !dfn.vkAllocateMemory || !dfn.vkFreeMemory) {
    return;
  }
  uint32_t types = 0;
  for (uint32_t i = 0; i < properties.memoryTypeCount && i < 32; ++i) {
    if (properties.memoryTypes[i].propertyFlags ==
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
      types |= UINT32_C(1) << i;
    }
  }
  XELOGI("XPS360 mem recycler: device-local-only types 0x{:X}{}", types,
         types ? "" : " - none, recycler off");
  if (!types) return;
  std::lock_guard<std::mutex> lock(mutex);
  recyclable_types = types;
  installed_device = device;
  allocate_fn = dfn.vkAllocateMemory;
  free_fn = dfn.vkFreeMemory;
  dfn.vkAllocateMemory = Allocate;
  dfn.vkFreeMemory = Free;
}

// Before vkDestroyDevice: pooled memory goes back to the driver.
void Uninstall(VkDevice device) {
  if (device == VK_NULL_HANDLE || device != installed_device) return;
  std::lock_guard<std::mutex> lock(mutex);
  while (ReleaseOldestLocked()) {
  }
  pooled.clear();
  order.clear();
  live.clear();
  pooled_bytes = 0;
  pooled_count = 0;
  installed_device = VK_NULL_HANDLE;
}

}  // namespace xps360_recycler
#endif  // XE_PLATFORM_PS5

template <typename Structure, VkStructureType StructureType>
struct VulkanFeatures {
  Structure supported = {StructureType};
  Structure enabled = {StructureType};

  void Link(VkPhysicalDeviceFeatures2& supported_features_2,
            VkDeviceCreateInfo& device_create_info) {
    supported.pNext = supported_features_2.pNext;
    supported_features_2.pNext = &supported;
    enabled.pNext = const_cast<void*>(device_create_info.pNext);
    device_create_info.pNext = &enabled;
  }
};

std::unique_ptr<VulkanDevice> VulkanDevice::CreateIfSupported(
    const VulkanInstance* const vulkan_instance,
    const VkPhysicalDevice physical_device, const bool with_gpu_emulation,
    const bool with_swapchain) {
  assert_not_null(vulkan_instance);
  assert_not_null(physical_device);

  const VulkanInstance::Functions& ifn = vulkan_instance->functions();

  // Get supported Vulkan 1.0 properties and features.

  VkPhysicalDeviceProperties properties = {};
  ifn.vkGetPhysicalDeviceProperties(physical_device, &properties);

  // From the VkApplicationInfo specification:
  //
  // "The Khronos validation layers will treat apiVersion as the highest API
  // version the application targets, and will validate API usage against the
  // minimum of that version and the implementation version (instance or device,
  // depending on context). If an application tries to use functionality from a
  // greater version than this, a validation error will be triggered."
  //
  // "Vulkan 1.0 implementations were required to return
  // VK_ERROR_INCOMPATIBLE_DRIVER if apiVersion was larger than 1.0."
  //
  // Make sure that all usages of the API version in Xenia receive the highest
  // minor version that Xenia has been tested on.
  // Libraries such as the Vulkan Memory Allocator also may expect a minor
  // version that is known to them.
  const uint32_t unclamped_api_version = properties.apiVersion;
  const uint32_t clamped_api_minor_version = std::min(
      VK_MAKE_API_VERSION(VK_API_VERSION_VARIANT(unclamped_api_version),
                          VK_API_VERSION_MAJOR(unclamped_api_version),
                          VK_API_VERSION_MINOR(unclamped_api_version), 0),
      vulkan_instance->api_version() >= VK_MAKE_API_VERSION(0, 1, 1, 0)
          ? kHighestUsedApiMinorVersion
          : VK_MAKE_API_VERSION(0, 1, 0, 0));
  properties.apiVersion =
      VK_MAKE_API_VERSION(VK_API_VERSION_VARIANT(clamped_api_minor_version),
                          VK_API_VERSION_MAJOR(clamped_api_minor_version),
                          VK_API_VERSION_MINOR(clamped_api_minor_version),
                          VK_API_VERSION_PATCH(unclamped_api_version));

  VkPhysicalDeviceFeatures supported_features = {};
  ifn.vkGetPhysicalDeviceFeatures(physical_device, &supported_features);

  if (with_gpu_emulation) {
    if (!supported_features.independentBlend) {
      // Not trivial to work around:
      // - Affects not only the blend equation, but also the color write mask.
      // - Can't reuse the blend state of the first attachment for all because
      //   some attachments may have a format that doesn't support blending.
      // - Not possible to split the draw into per-attachment draws because of
      //   depth / stencil.
      // Not supported only on the proprietary driver for the Qualcomm
      // Adreno 4xx, where the driver is largely experimental and doesn't expose
      // a lot of the functionality available in the hardware.
      XELOGW(
          "Vulkan device '{}' doesn't support the independentBlend feature "
          "required for GPU emulation",
          properties.deviceName);
      return nullptr;
    }
  }

  // Enable needed extensions.

  std::unique_ptr<VulkanDevice> device(
      new VulkanDevice(vulkan_instance, physical_device));

  const bool get_physical_device_properties2_supported =
      vulkan_instance->extensions().ext_1_1_KHR_get_physical_device_properties2;

  // Name pointers from `requested_extensions` will be used in the enabled
  // extensions vector.
  std::unordered_map<std::string, bool*> requested_extensions;

  const auto request_promoted_extension =
      [&](const char* const name, uint32_t const major, uint32_t const minor,
          bool* const supported_ptr) {
        assert_not_null(supported_ptr);
        if (properties.apiVersion >= VK_MAKE_API_VERSION(0, major, minor, 0)) {
          *supported_ptr = true;
        } else {
          requested_extensions.emplace(name, supported_ptr);
        }
      };

#define XE_UI_VULKAN_STRUCT_EXTENSION(name) \
  requested_extensions.emplace("VK_" #name, &device->extensions_.ext_##name);
#define XE_UI_VULKAN_LOCAL_EXTENSION(name) \
  requested_extensions.emplace("VK_" #name, &ext_##name);
#define XE_UI_VULKAN_STRUCT_PROMOTED_EXTENSION(name, major, minor) \
  request_promoted_extension(                                      \
      "VK_" #name, major, minor,                                   \
      &device->extensions_.ext_##major##_##minor##_##name);
#define XE_UI_VULKAN_LOCAL_PROMOTED_EXTENSION(name, major, minor) \
  request_promoted_extension("VK_" #name, major, minor,           \
                             &ext_##major##_##minor##_##name);

  bool ext_KHR_portability_subset = false;
  bool ext_1_2_KHR_driver_properties = false;
  if (get_physical_device_properties2_supported) {
    // #164. Must be enabled according to the specification if the physical
    // device is a portability subset one.
    XE_UI_VULKAN_LOCAL_EXTENSION(KHR_portability_subset)
    // #197
    XE_UI_VULKAN_LOCAL_PROMOTED_EXTENSION(KHR_driver_properties, 1, 2)
  }

  // Used by the Vulkan Memory Allocator and potentially by Xenia.
  // #128.
  XE_UI_VULKAN_STRUCT_PROMOTED_EXTENSION(KHR_dedicated_allocation, 1, 1)
  // #147. Also must be enabled for VK_KHR_dedicated_allocation and
  // VK_KHR_sampler_ycbcr_conversion.
  XE_UI_VULKAN_STRUCT_PROMOTED_EXTENSION(KHR_get_memory_requirements2, 1, 1)
  // #158. Also must be enabled for VK_KHR_sampler_ycbcr_conversion.
  XE_UI_VULKAN_STRUCT_PROMOTED_EXTENSION(KHR_bind_memory2, 1, 1)
  if (get_physical_device_properties2_supported) {
    // #238.
    XE_UI_VULKAN_STRUCT_EXTENSION(EXT_memory_budget)
  }
  if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 1, 0)) {
    // #414.
    XE_UI_VULKAN_STRUCT_PROMOTED_EXTENSION(KHR_maintenance4, 1, 3)
  }
  if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 1, 0)) {
    // #55. Dynamic rendering removes render pass/framebuffer overhead.
    XE_UI_VULKAN_STRUCT_PROMOTED_EXTENSION(KHR_dynamic_rendering, 1, 3)
  }

  if (with_swapchain) {
    // #2.
    XE_UI_VULKAN_STRUCT_EXTENSION(KHR_swapchain)
#if XE_PLATFORM_WIN32
    // #256. Windows-only extension to control fullscreen exclusive behavior.
    // Used to prevent HDR state corruption during fullscreen transitions.
    // Requires the VK_KHR_get_surface_capabilities2 instance extension.
    if (vulkan_instance->extensions().ext_KHR_get_surface_capabilities2) {
      XE_UI_VULKAN_STRUCT_EXTENSION(EXT_full_screen_exclusive)
    }
#endif
  }

  bool ext_1_2_KHR_sampler_mirror_clamp_to_edge = false;
  bool ext_1_2_EXT_host_query_reset = false;
  bool ext_1_2_KHR_shader_float16_int8 = false;
  bool ext_1_1_KHR_maintenance1 = false;
  bool ext_1_2_KHR_shader_float_controls = false;
  bool ext_EXT_fragment_shader_interlock = false;
  bool ext_1_3_EXT_shader_demote_to_helper_invocation = false;
  bool ext_1_3_KHR_dynamic_rendering = false;
  bool ext_EXT_non_seamless_cube_map = false;
  bool ext_EXT_custom_border_color = false;
  bool ext_1_3_EXT_subgroup_size_control = false;
  bool ext_KHR_fragment_shader_barycentric = false;
  bool ext_NV_fragment_shader_barycentric = false;
  if (with_gpu_emulation) {
    // #15.
    XE_UI_VULKAN_LOCAL_PROMOTED_EXTENSION(KHR_sampler_mirror_clamp_to_edge, 1,
                                          2)
    // #70. Must be enabled for VK_KHR_sampler_ycbcr_conversion.
    XE_UI_VULKAN_LOCAL_PROMOTED_EXTENSION(KHR_maintenance1, 1, 1)
    // #141.
    XE_UI_VULKAN_STRUCT_EXTENSION(EXT_shader_stencil_export)
    // #148.
    XE_UI_VULKAN_STRUCT_PROMOTED_EXTENSION(KHR_image_format_list, 1, 2)
    if (get_physical_device_properties2_supported) {
      // #144.
      XE_UI_VULKAN_STRUCT_EXTENSION(EXT_sample_locations)
      // #157.
      XE_UI_VULKAN_STRUCT_PROMOTED_EXTENSION(KHR_sampler_ycbcr_conversion, 1, 1)
      // #198. Also must be enabled for VK_KHR_spirv_1_4.
      XE_UI_VULKAN_LOCAL_PROMOTED_EXTENSION(KHR_shader_float_controls, 1, 2)
      XE_UI_VULKAN_LOCAL_PROMOTED_EXTENSION(EXT_host_query_reset, 1, 2)
      // #82.
      XE_UI_VULKAN_STRUCT_EXTENSION(EXT_conditional_rendering)
      // #83. Float16 and Int16 capabilities are declared by system shaders.
      XE_UI_VULKAN_LOCAL_PROMOTED_EXTENSION(KHR_shader_float16_int8, 1, 2)
      // #284.
      XE_UI_VULKAN_STRUCT_EXTENSION(EXT_depth_bias_control)
#if XE_PLATFORM_PS5
      if (cvars::ps5_shader_objects || cvars::ps5_uber) {  // XPS360 5s request + 5u
        XE_UI_VULKAN_STRUCT_EXTENSION(EXT_shader_object)
        XE_UI_VULKAN_STRUCT_EXTENSION(EXT_extended_dynamic_state3)
      }
      if (cvars::ps5_gpl) {  // XPS360 GPL request
        XE_UI_VULKAN_STRUCT_EXTENSION(KHR_pipeline_library)
        XE_UI_VULKAN_STRUCT_EXTENSION(EXT_graphics_pipeline_library)
      }
#endif
      // #252.
      XE_UI_VULKAN_LOCAL_EXTENSION(EXT_fragment_shader_interlock)
      // #55.
      XE_UI_VULKAN_LOCAL_PROMOTED_EXTENSION(KHR_dynamic_rendering, 1, 3)
      // #277.
      XE_UI_VULKAN_LOCAL_PROMOTED_EXTENSION(
          EXT_shader_demote_to_helper_invocation, 1, 3)
      // #423.
      XE_UI_VULKAN_LOCAL_EXTENSION(EXT_non_seamless_cube_map)
      // #288. Custom sampler border colors (for YCbCr border colors).
      XE_UI_VULKAN_LOCAL_EXTENSION(EXT_custom_border_color)
      // #226.
      XE_UI_VULKAN_LOCAL_PROMOTED_EXTENSION(EXT_subgroup_size_control, 1, 3)
      // #322 (KHR) / #203 (NV). Barycentric coordinates for manual
      // interpolation.
      XE_UI_VULKAN_LOCAL_EXTENSION(KHR_fragment_shader_barycentric)
      XE_UI_VULKAN_LOCAL_EXTENSION(NV_fragment_shader_barycentric)
    }
    if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 1, 0)) {
      // #237.
      XE_UI_VULKAN_STRUCT_PROMOTED_EXTENSION(KHR_spirv_1_4, 1, 2)
    }
    // #342. Driver-side fault description after VK_ERROR_DEVICE_LOST.
    if (get_physical_device_properties2_supported) {
      XE_UI_VULKAN_STRUCT_EXTENSION(EXT_device_fault)
    }
    // #179. Import guest RAM as device memory for a zero-copy shared-memory
    // buffer that aliases guest RAM.
    if (get_physical_device_properties2_supported) {
      XE_UI_VULKAN_STRUCT_EXTENSION(EXT_external_memory_host)
    }
  }

#undef XE_UI_VULKAN_STRUCT_EXTENSION
#undef XE_UI_VULKAN_LOCAL_EXTENSION
#undef XE_UI_VULKAN_STRUCT_PROMOTED_EXTENSION
#undef XE_UI_VULKAN_LOCAL_PROMOTED_EXTENSION

  std::vector<const char*> enabled_extensions;
  {
    uint32_t supported_extension_count = 0;
    const VkResult get_supported_extension_count_result =
        ifn.vkEnumerateDeviceExtensionProperties(
            physical_device, nullptr, &supported_extension_count, nullptr);
    if (get_supported_extension_count_result != VK_SUCCESS &&
        get_supported_extension_count_result != VK_INCOMPLETE) {
      XELOGW("Failed to get the Vulkan device '{}' extension count",
             properties.deviceName);
      return nullptr;
    }
    if (supported_extension_count) {
      std::vector<VkExtensionProperties> supported_extensions(
          supported_extension_count);
      if (ifn.vkEnumerateDeviceExtensionProperties(
              physical_device, nullptr, &supported_extension_count,
              supported_extensions.data()) != VK_SUCCESS) {
        XELOGW("Failed to get the Vulkan device '{}' extensions",
               properties.deviceName);
        return nullptr;
      }
      assert_true(supported_extension_count == supported_extensions.size());
      for (const VkExtensionProperties& supported_extension :
           supported_extensions) {
        const auto requested_extension_it =
            requested_extensions.find(supported_extension.extensionName);
        if (requested_extension_it == requested_extensions.cend()) {
          continue;
        }
        assert_not_null(requested_extension_it->second);
        if (!*requested_extension_it->second) {
          enabled_extensions.emplace_back(
              requested_extension_it->first.c_str());
          *requested_extension_it->second = true;
        }
      }
    }
    for (const auto& requested_extension : requested_extensions) {
      if (!*requested_extension.second) {
        XELOGI("Vulkan device extension not available: {}",
               requested_extension.first);
      }
    }
  }

  if (with_swapchain && !device->extensions_.ext_KHR_swapchain) {
    XELOGW("Vulkan device '{}' doesn't support swapchains",
           properties.deviceName);
    return nullptr;
  }

  VkDeviceCreateInfo device_create_info = {
      VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};

  device_create_info.enabledExtensionCount =
      uint32_t(enabled_extensions.size());
  device_create_info.ppEnabledExtensionNames = enabled_extensions.data();

  // Get supported Vulkan 1.1+ and extension properties and features.
  //
  // The property and feature structures are initialized to zero or to the
  // minimum / maximum requirements for the simplicity of handling unavailable
  // VK_KHR_get_physical_device_properties2.

  VkPhysicalDeviceProperties2 properties_2 = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};

  VkPhysicalDeviceFeatures2 supported_features_2 = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};

  VulkanFeatures<VkPhysicalDeviceVulkan11Features,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES>
      features_1_1;
  VulkanFeatures<VkPhysicalDeviceVulkan12Features,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES>
      features_1_2;
  VulkanFeatures<VkPhysicalDeviceHostQueryResetFeatures,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES>
      features_EXT_host_query_reset;
  VulkanFeatures<VkPhysicalDeviceShaderFloat16Int8Features,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES>
      features_KHR_shader_float16_int8;
  VulkanFeatures<VkPhysicalDeviceVulkan13Features,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES>
      features_1_3;
  VulkanFeatures<
      VkPhysicalDevicePortabilitySubsetFeaturesKHR,
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PORTABILITY_SUBSET_FEATURES_KHR>
      features_KHR_portability_subset;
  VkPhysicalDeviceDriverPropertiesKHR properties_1_2_KHR_driver_properties = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
  VkPhysicalDeviceSampleLocationsPropertiesEXT properties_EXT_sample_locations =
      {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLE_LOCATIONS_PROPERTIES_EXT};
  VkPhysicalDeviceFloatControlsProperties
      properties_1_2_KHR_shader_float_controls = {
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
  VulkanFeatures<
      VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT,
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT>
      features_EXT_fragment_shader_interlock;
  VulkanFeatures<
      VkPhysicalDeviceShaderDemoteToHelperInvocationFeaturesEXT,
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES_EXT>
      features_1_3_EXT_shader_demote_to_helper_invocation;
  VulkanFeatures<
      VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT,
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT>
      features_EXT_non_seamless_cube_map;
  VulkanFeatures<
      VkPhysicalDeviceCustomBorderColorFeaturesEXT,
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT>
      features_EXT_custom_border_color;
  VulkanFeatures<VkPhysicalDeviceDynamicRenderingFeatures,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES>
      features_1_3_KHR_dynamic_rendering;
  // Vulkan 1.1 core subgroup properties.
  VkPhysicalDeviceSubgroupProperties properties_subgroup = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
  // VK_EXT_subgroup_size_control (#226, promoted to 1.3).
  VkPhysicalDeviceSubgroupSizeControlProperties
      properties_1_3_EXT_subgroup_size_control = {
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
  VulkanFeatures<
      VkPhysicalDeviceSubgroupSizeControlFeatures,
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES>
      features_1_3_EXT_subgroup_size_control;
  // VK_KHR_fragment_shader_barycentric (#322) /
  // VK_NV_fragment_shader_barycentric (#203). KHR and NV share the same feature
  // structure type.
  VulkanFeatures<
      VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR,
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR>
      features_KHR_fragment_shader_barycentric;
  VulkanFeatures<VkPhysicalDeviceFaultFeaturesEXT,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT>
      features_EXT_device_fault;
  // VK_EXT_external_memory_host (#179) properties (host pointer import
  // alignment).
  VkPhysicalDeviceExternalMemoryHostPropertiesEXT
      properties_EXT_external_memory_host = {
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
  VulkanFeatures<
      VkPhysicalDeviceConditionalRenderingFeaturesEXT,
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT>
      features_EXT_conditional_rendering;
  VulkanFeatures<
      VkPhysicalDeviceDepthBiasControlFeaturesEXT,
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT>
      features_EXT_depth_bias_control;
  // XPS360 5s structs
  VulkanFeatures<VkPhysicalDeviceShaderObjectFeaturesEXT,
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT>
      features_EXT_shader_object;
  VulkanFeatures<
      VkPhysicalDeviceExtendedDynamicState3FeaturesEXT,
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT>
      features_EXT_extended_dynamic_state3;
  // XPS360 GPL structs
  VulkanFeatures<
      VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT,
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT>
      features_EXT_graphics_pipeline_library;
  VkPhysicalDeviceGraphicsPipelineLibraryPropertiesEXT
      properties_EXT_graphics_pipeline_library = {
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_PROPERTIES_EXT};

  if (get_physical_device_properties2_supported) {
    if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 1, 0)) {
      features_1_1.Link(supported_features_2, device_create_info);
    }
    if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 2, 0)) {
      features_1_2.Link(supported_features_2, device_create_info);
    } else {
      if (ext_1_2_EXT_host_query_reset) {
        features_EXT_host_query_reset.Link(supported_features_2,
                                           device_create_info);
      }
      if (ext_1_2_KHR_shader_float16_int8) {
        features_KHR_shader_float16_int8.Link(supported_features_2,
                                              device_create_info);
      }
    }
    if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 3, 0)) {
      features_1_3.Link(supported_features_2, device_create_info);
    } else {
      if (ext_1_3_EXT_shader_demote_to_helper_invocation) {
        features_1_3_EXT_shader_demote_to_helper_invocation.Link(
            supported_features_2, device_create_info);
      }
      if (ext_1_3_KHR_dynamic_rendering) {
        features_1_3_KHR_dynamic_rendering.Link(supported_features_2,
                                                device_create_info);
      }
    }
    if (ext_KHR_portability_subset) {
      features_KHR_portability_subset.Link(supported_features_2,
                                           device_create_info);
    }
    if (ext_1_2_KHR_driver_properties) {
      properties_1_2_KHR_driver_properties.pNext = properties_2.pNext;
      properties_2.pNext = &properties_1_2_KHR_driver_properties;
    }
    if (ext_1_2_KHR_shader_float_controls) {
      properties_1_2_KHR_shader_float_controls.pNext = properties_2.pNext;
      properties_2.pNext = &properties_1_2_KHR_shader_float_controls;
    }
    if (device->extensions_.ext_EXT_sample_locations) {
      properties_EXT_sample_locations.pNext = properties_2.pNext;
      properties_2.pNext = &properties_EXT_sample_locations;
    }
    if (ext_EXT_fragment_shader_interlock) {
      features_EXT_fragment_shader_interlock.Link(supported_features_2,
                                                  device_create_info);
    }
    if (ext_EXT_non_seamless_cube_map) {
      features_EXT_non_seamless_cube_map.Link(supported_features_2,
                                              device_create_info);
    }
    if (ext_EXT_custom_border_color) {
      features_EXT_custom_border_color.Link(supported_features_2,
                                            device_create_info);
    }
    // Subgroup properties are Vulkan 1.1 core.
    if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 1, 0)) {
      properties_subgroup.pNext = properties_2.pNext;
      properties_2.pNext = &properties_subgroup;
    }
    // VK_EXT_subgroup_size_control properties and features.
    if (ext_1_3_EXT_subgroup_size_control) {
      properties_1_3_EXT_subgroup_size_control.pNext = properties_2.pNext;
      properties_2.pNext = &properties_1_3_EXT_subgroup_size_control;
      // On Vulkan 1.3 these features come from VkPhysicalDeviceVulkan13Features
      // (linked above). The standalone structure must not also be in the chain.
      if (properties.apiVersion < VK_MAKE_API_VERSION(0, 1, 3, 0)) {
        features_1_3_EXT_subgroup_size_control.Link(supported_features_2,
                                                    device_create_info);
      }
    }
    // VK_KHR_fragment_shader_barycentric / VK_NV_fragment_shader_barycentric.
    if (ext_KHR_fragment_shader_barycentric ||
        ext_NV_fragment_shader_barycentric) {
      features_KHR_fragment_shader_barycentric.Link(supported_features_2,
                                                    device_create_info);
    }
    if (device->extensions_.ext_EXT_device_fault) {
      features_EXT_device_fault.Link(supported_features_2, device_create_info);
    }
    if (device->extensions_.ext_EXT_external_memory_host) {
      properties_EXT_external_memory_host.pNext = properties_2.pNext;
      properties_2.pNext = &properties_EXT_external_memory_host;
    }
    if (device->extensions_.ext_EXT_conditional_rendering) {
      features_EXT_conditional_rendering.Link(supported_features_2,
                                              device_create_info);
    }
    if (device->extensions_.ext_EXT_depth_bias_control) {
      features_EXT_depth_bias_control.Link(supported_features_2,
                                           device_create_info);
    }
    if (device->extensions_.ext_EXT_shader_object) {  // XPS360 5s link
      features_EXT_shader_object.Link(supported_features_2,
                                      device_create_info);
    }
    if (device->extensions_.ext_EXT_extended_dynamic_state3) {
      features_EXT_extended_dynamic_state3.Link(supported_features_2,
                                                device_create_info);
    }
    if (device->extensions_.ext_EXT_graphics_pipeline_library) {  // XPS360 GPL link
      features_EXT_graphics_pipeline_library.Link(supported_features_2,
                                                  device_create_info);
      properties_EXT_graphics_pipeline_library.pNext = properties_2.pNext;
      properties_2.pNext = &properties_EXT_graphics_pipeline_library;
    }
    ifn.vkGetPhysicalDeviceProperties2(physical_device, &properties_2);
    ifn.vkGetPhysicalDeviceFeatures2(physical_device, &supported_features_2);
    // Mirror supported deviceFault into the enabled struct so the driver
    // collects fault info during normal execution. Disable the extension flag
    // if the feature wasn't actually supported - vkGetDeviceFaultInfoEXT is
    // only valid to call when deviceFault was enabled at device creation.
    if (device->extensions_.ext_EXT_device_fault &&
        !features_EXT_device_fault.supported.deviceFault) {
      device->extensions_.ext_EXT_device_fault = false;
    }
    features_EXT_device_fault.enabled.deviceFault =
        features_EXT_device_fault.supported.deviceFault;
  }

  uint32_t queue_family_count = 0;
  ifn.vkGetPhysicalDeviceQueueFamilyProperties(physical_device,
                                               &queue_family_count, nullptr);
  std::vector<VkQueueFamilyProperties> queue_families(queue_family_count);
  ifn.vkGetPhysicalDeviceQueueFamilyProperties(
      physical_device, &queue_family_count, queue_families.data());

  device->queue_families_.resize(queue_family_count);

  uint32_t first_queue_family_graphics_compute_sparse_binding = UINT32_MAX;
  uint32_t first_queue_family_graphics_compute = UINT32_MAX;
  uint32_t first_queue_family_sparse_binding = UINT32_MAX;
  uint32_t first_queue_family_transfer = UINT32_MAX;
  bool has_presentation_queue_family = false;

  for (uint32_t queue_family_index = 0; queue_family_index < queue_family_count;
       ++queue_family_index) {
    QueueFamily& queue_family = device->queue_families_[queue_family_index];
    const VkQueueFamilyProperties& queue_family_properties =
        queue_families[queue_family_index];

    const VkQueueFlags queue_unsupported_flags =
        ~queue_family_properties.queueFlags;

    if (!(queue_unsupported_flags &
          (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) {
      first_queue_family_graphics_compute =
          std::min(queue_family_index, first_queue_family_graphics_compute);
    }

    if (with_gpu_emulation && supported_features.sparseBinding &&
        !(queue_unsupported_flags & VK_QUEUE_SPARSE_BINDING_BIT)) {
      first_queue_family_sparse_binding =
          std::min(queue_family_index, first_queue_family_sparse_binding);
      if (!(queue_unsupported_flags &
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) {
        first_queue_family_graphics_compute_sparse_binding =
            std::min(queue_family_index,
                     first_queue_family_graphics_compute_sparse_binding);
      }
    }

    // A transfer-only family (transfer supported, graphics and compute not) is
    // the dedicated DMA / copy engine, used for resolve readback copies.
    if (with_gpu_emulation &&
        !(queue_unsupported_flags & VK_QUEUE_TRANSFER_BIT) &&
        (queue_unsupported_flags & VK_QUEUE_GRAPHICS_BIT) &&
        (queue_unsupported_flags & VK_QUEUE_COMPUTE_BIT)) {
      first_queue_family_transfer =
          std::min(queue_family_index, first_queue_family_transfer);
    }

    if (with_swapchain) {
#if XE_PLATFORM_WIN32
      queue_family.may_support_presentation =
          vulkan_instance->extensions().ext_KHR_win32_surface &&
          ifn.vkGetPhysicalDeviceWin32PresentationSupportKHR(
              physical_device, queue_family_index);
#else
      queue_family.may_support_presentation = true;
#endif
      if (queue_family.may_support_presentation) {
        queue_family.queues.resize(
            std::max(size_t(1), queue_family.queues.size()));
        has_presentation_queue_family = true;
      }
    }
  }

  if (first_queue_family_graphics_compute == UINT32_MAX) {
    // Not valid according to the Vulkan specification, but for safety.
    XELOGW(
        "Vulkan device '{}' doesn't provide a graphics and compute queue "
        "family",
        properties.deviceName);
    return nullptr;
  }

  if (with_swapchain && !has_presentation_queue_family) {
    XELOGW(
        "Vulkan device '{}' doesn't provide a queue family that supports "
        "presentation",
        properties.deviceName);
    return nullptr;
  }

  // Get the queues to create.

  if (first_queue_family_sparse_binding == UINT32_MAX) {
    // Not valid not to provide a sparse binding queue if the sparseBinding
    // feature is supported according to the Vulkan specification, but for
    // safety and simplicity.
    supported_features.sparseBinding = VK_FALSE;
  }
  if (!supported_features.sparseBinding) {
    supported_features.sparseResidencyBuffer = VK_FALSE;
    supported_features.sparseResidencyImage2D = VK_FALSE;
    supported_features.sparseResidencyImage3D = VK_FALSE;
    supported_features.sparseResidency2Samples = VK_FALSE;
    supported_features.sparseResidency4Samples = VK_FALSE;
    supported_features.sparseResidency8Samples = VK_FALSE;
    supported_features.sparseResidency16Samples = VK_FALSE;
    supported_features.sparseResidencyAliased = VK_FALSE;
  }

  // Prefer using one queue for everything whenever possible for simplicity.
  // TODO(Triang3l): Research if separate queues for purposes like composition,
  // swapchain image presentation, and sparse binding, may be beneficial.

  if (first_queue_family_graphics_compute_sparse_binding != UINT32_MAX) {
    device->queue_family_graphics_compute_ =
        first_queue_family_graphics_compute_sparse_binding;
    device->queue_family_sparse_binding_ =
        first_queue_family_graphics_compute_sparse_binding;
  } else {
    device->queue_family_graphics_compute_ =
        first_queue_family_graphics_compute;
    device->queue_family_sparse_binding_ = first_queue_family_sparse_binding;
  }

  device->queue_families_[device->queue_family_graphics_compute_].queues.resize(
      std::max(size_t(1),
               device->queue_families_[device->queue_family_graphics_compute_]
                   .queues.size()));
  if (device->queue_family_sparse_binding_ != UINT32_MAX) {
    device->queue_families_[device->queue_family_sparse_binding_].queues.resize(
        std::max(size_t(1),
                 device->queue_families_[device->queue_family_sparse_binding_]
                     .queues.size()));
  }
  device->queue_family_transfer_ = first_queue_family_transfer;
  if (device->queue_family_transfer_ != UINT32_MAX) {
    device->queue_families_[device->queue_family_transfer_].queues.resize(
        std::max(size_t(1),
                 device->queue_families_[device->queue_family_transfer_]
                     .queues.size()));
    XELOGI(
        "VulkanDevice: using dedicated transfer queue family {} for readback",
        device->queue_family_transfer_);
  } else {
    XELOGI(
        "VulkanDevice: no dedicated transfer queue family; readback copies "
        "stay "
        "on the graphics queue");
  }

  size_t max_enabled_queues_per_family = 0;
  for (const QueueFamily& queue_family : device->queue_families_) {
    max_enabled_queues_per_family =
        std::max(queue_family.queues.size(), max_enabled_queues_per_family);
  }
  const std::vector<float> queue_priorities(max_enabled_queues_per_family,
                                            1.0f);
  std::vector<VkDeviceQueueCreateInfo> queue_create_infos;
  for (size_t queue_family_index = 0;
       queue_family_index < device->queue_families_.size();
       ++queue_family_index) {
    const QueueFamily& queue_family =
        device->queue_families_[queue_family_index];
    if (queue_family.queues.empty()) {
      continue;
    }
    VkDeviceQueueCreateInfo& queue_create_info =
        queue_create_infos.emplace_back();
    queue_create_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_create_info.pNext = nullptr;
    queue_create_info.flags = 0;
    queue_create_info.queueFamilyIndex = uint32_t(queue_family_index);
    queue_create_info.queueCount = uint32_t(queue_family.queues.size());
    queue_create_info.pQueuePriorities = queue_priorities.data();
  }
  device_create_info.queueCreateInfoCount = uint32_t(queue_create_infos.size());
  device_create_info.pQueueCreateInfos = queue_create_infos.data();

  // Enable needed features and copy the properties.
  //
  // Enabling only actually used features because drivers may take more optimal
  // paths when certain features are disabled. Also, in VK_EXT_shader_object,
  // the state that the application must set for the draw depends on which
  // features are enabled.

  device->properties_.apiVersion = properties.apiVersion;
  device->properties_.driverVersion = properties.driverVersion;
  device->properties_.vendorID = properties.vendorID;
  device->properties_.deviceID = properties.deviceID;
  std::strcpy(device->properties_.deviceName, properties.deviceName);

  XELOGI(
      "Vulkan device '{}': API {}.{}.{} ({}.{} used), vendor 0x{:04X}, device "
      "0x{:04X}, driver version 0x{:X}",
      properties.deviceName, VK_VERSION_MAJOR(unclamped_api_version),
      VK_VERSION_MINOR(unclamped_api_version),
      VK_VERSION_PATCH(properties.apiVersion),
      VK_VERSION_MAJOR(properties.apiVersion),
      VK_VERSION_MINOR(properties.apiVersion), properties.vendorID,
      properties.deviceID, properties.driverVersion);

  XELOGI("Enabled Vulkan device extensions:");
  for (uint32_t enabled_extension_index = 0;
       enabled_extension_index < device_create_info.enabledExtensionCount;
       ++enabled_extension_index) {
    XELOGI("* {}",
           device_create_info.ppEnabledExtensionNames[enabled_extension_index]);
  }

  XELOGI("Vulkan device properties and enabled features:");

  VkPhysicalDeviceFeatures enabled_features = {};
  device_create_info.pEnabledFeatures = &enabled_features;

#define XE_UI_VULKAN_LIMIT(name)                     \
  device->properties_.name = properties.limits.name; \
  XELOGI("* " #name ": {}", properties.limits.name);
#define XE_UI_VULKAN_ENUM_LIMIT(name, type)          \
  device->properties_.name = properties.limits.name; \
  XELOGI("* " #name ": {}", vk::to_string(vk::type(properties.limits.name)));
#define XE_UI_VULKAN_FEATURE(name)                    \
  enabled_features.name = supported_features.name;    \
  device->properties_.name = supported_features.name; \
  if (supported_features.name) {                      \
    XELOGI("* " #name);                               \
  }
#define XE_UI_VULKAN_PROPERTY_2(structure, name) \
  device->properties_.name = structure.name;     \
  XELOGI("* " #name ": {}", structure.name);
#define XE_UI_VULKAN_ENUM_PROPERTY_2(structure, name, type) \
  device->properties_.name = structure.name;                \
  XELOGI("* " #name ": {}", vk::to_string(vk::type(structure.name)));
#define XE_UI_VULKAN_FEATURE_2(structure, name)        \
  structure.enabled.name = structure.supported.name;   \
  device->properties_.name = structure.supported.name; \
  if (structure.supported.name) {                      \
    XELOGI("* " #name);                                \
  }
#define XE_UI_VULKAN_FEATURE_IMPLIED(name) \
  device->properties_.name = true;         \
  XELOGI("* " #name);

  if (ext_1_2_KHR_driver_properties) {
    XE_UI_VULKAN_ENUM_PROPERTY_2(properties_1_2_KHR_driver_properties, driverID,
                                 DriverId);
    XELOGI("* driverName: {}", properties_1_2_KHR_driver_properties.driverName);
    if (properties_1_2_KHR_driver_properties.driverInfo[0]) {
      XELOGI("* driverInfo: {}",
             properties_1_2_KHR_driver_properties.driverInfo);
    }
    XELOGI("* conformanceVersion: {}.{}.{}.{}",
           properties_1_2_KHR_driver_properties.conformanceVersion.major,
           properties_1_2_KHR_driver_properties.conformanceVersion.minor,
           properties_1_2_KHR_driver_properties.conformanceVersion.subminor,
           properties_1_2_KHR_driver_properties.conformanceVersion.patch);
  }

  XE_UI_VULKAN_LIMIT(maxImageDimension2D)
  XE_UI_VULKAN_LIMIT(maxImageDimension3D)
  XE_UI_VULKAN_LIMIT(maxImageDimensionCube)
  XE_UI_VULKAN_LIMIT(maxImageArrayLayers)
  XE_UI_VULKAN_LIMIT(maxStorageBufferRange)
  XE_UI_VULKAN_LIMIT(maxSamplerAllocationCount)
  XE_UI_VULKAN_LIMIT(maxPerStageDescriptorSamplers)
  XE_UI_VULKAN_LIMIT(maxPerStageDescriptorStorageBuffers)
  XE_UI_VULKAN_LIMIT(maxPerStageDescriptorSampledImages)
  XE_UI_VULKAN_LIMIT(maxPerStageResources)
  XE_UI_VULKAN_LIMIT(maxVertexOutputComponents)
  XE_UI_VULKAN_LIMIT(maxTessellationEvaluationOutputComponents)
  XE_UI_VULKAN_LIMIT(maxGeometryInputComponents)
  XE_UI_VULKAN_LIMIT(maxGeometryOutputComponents)
  XE_UI_VULKAN_LIMIT(maxFragmentInputComponents)
  XE_UI_VULKAN_LIMIT(maxFragmentCombinedOutputResources)
  XE_UI_VULKAN_LIMIT(maxSamplerAnisotropy)
  XE_UI_VULKAN_LIMIT(timestampPeriod)
  XE_UI_VULKAN_LIMIT(maxViewportDimensions[0])
  XE_UI_VULKAN_LIMIT(maxViewportDimensions[1])
  XE_UI_VULKAN_LIMIT(minUniformBufferOffsetAlignment)
  XE_UI_VULKAN_LIMIT(minStorageBufferOffsetAlignment)
  XE_UI_VULKAN_LIMIT(maxFramebufferWidth)
  XE_UI_VULKAN_LIMIT(maxFramebufferHeight)
  XE_UI_VULKAN_ENUM_LIMIT(framebufferColorSampleCounts, SampleCountFlags)
  XE_UI_VULKAN_ENUM_LIMIT(framebufferDepthSampleCounts, SampleCountFlags)
  XE_UI_VULKAN_ENUM_LIMIT(framebufferStencilSampleCounts, SampleCountFlags)
  XE_UI_VULKAN_ENUM_LIMIT(framebufferNoAttachmentsSampleCounts,
                          SampleCountFlags)
  XE_UI_VULKAN_ENUM_LIMIT(sampledImageColorSampleCounts, SampleCountFlags)
  XE_UI_VULKAN_ENUM_LIMIT(sampledImageIntegerSampleCounts, SampleCountFlags)
  XE_UI_VULKAN_ENUM_LIMIT(sampledImageDepthSampleCounts, SampleCountFlags)
  XE_UI_VULKAN_ENUM_LIMIT(sampledImageStencilSampleCounts, SampleCountFlags)
  XE_UI_VULKAN_LIMIT(standardSampleLocations)
  XE_UI_VULKAN_LIMIT(optimalBufferCopyOffsetAlignment)
  XE_UI_VULKAN_LIMIT(optimalBufferCopyRowPitchAlignment)
  XE_UI_VULKAN_LIMIT(nonCoherentAtomSize)

  if (with_gpu_emulation) {
    XE_UI_VULKAN_FEATURE(robustBufferAccess)
    XE_UI_VULKAN_FEATURE(fullDrawIndexUint32)
    XE_UI_VULKAN_FEATURE(independentBlend)
    XE_UI_VULKAN_FEATURE(geometryShader)
    XE_UI_VULKAN_FEATURE(tessellationShader)
    XE_UI_VULKAN_FEATURE(sampleRateShading)
    XE_UI_VULKAN_FEATURE(depthClamp)
    XE_UI_VULKAN_FEATURE(fillModeNonSolid)
    XE_UI_VULKAN_FEATURE(samplerAnisotropy)
    XE_UI_VULKAN_FEATURE(occlusionQueryPrecise)
    XE_UI_VULKAN_FEATURE(vertexPipelineStoresAndAtomics)
    XE_UI_VULKAN_FEATURE(fragmentStoresAndAtomics)
    XE_UI_VULKAN_FEATURE(shaderClipDistance)
    XE_UI_VULKAN_FEATURE(shaderCullDistance)
    XE_UI_VULKAN_FEATURE(shaderInt16)
    XE_UI_VULKAN_FEATURE(shaderFloat64)  // XPS360 dt-k float64
    XE_UI_VULKAN_FEATURE(sparseBinding)
    XE_UI_VULKAN_FEATURE(sparseResidencyBuffer)
    XE_UI_VULKAN_FEATURE(shaderSampledImageArrayDynamicIndexing)  // XPS360 3g
  }

  if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 2, 0)) {
    if (with_gpu_emulation) {
      XE_UI_VULKAN_FEATURE_2(features_1_2, samplerMirrorClampToEdge);
      XE_UI_VULKAN_FEATURE_2(features_1_2, uniformBufferStandardLayout);
      XE_UI_VULKAN_FEATURE_2(features_1_2, scalarBlockLayout);
      XE_UI_VULKAN_FEATURE_2(features_1_2, hostQueryReset);
      XE_UI_VULKAN_FEATURE_2(features_1_2, shaderFloat16);
      // XPS360 3g: bindless pixel-shader textures.
      XE_UI_VULKAN_FEATURE_2(features_1_2, descriptorBindingPartiallyBound);
      XE_UI_VULKAN_FEATURE_2(features_1_2,
                             descriptorBindingSampledImageUpdateAfterBind);
    }
  } else {
    if (ext_1_2_KHR_sampler_mirror_clamp_to_edge) {
      XE_UI_VULKAN_FEATURE_IMPLIED(samplerMirrorClampToEdge)
    }
    if (ext_1_2_EXT_host_query_reset && with_gpu_emulation) {
      XE_UI_VULKAN_FEATURE_2(features_EXT_host_query_reset, hostQueryReset);
    }
    if (ext_1_2_KHR_shader_float16_int8 && with_gpu_emulation) {
      XE_UI_VULKAN_FEATURE_2(features_KHR_shader_float16_int8, shaderFloat16);
    }
  }
  device->extensions_.ext_1_2_EXT_host_query_reset =
      ext_1_2_EXT_host_query_reset;
#if XE_PLATFORM_PS5
  // XPS360 lsfg device: Lossless Scaling frame generation's shaders (read
  // from Lossless.dll: what they declare), only when it is this game's
  // method; the default device is unchanged.
  if (with_gpu_emulation &&
      properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 2, 0) &&
      Xps360FrameGenMethod() == fgm::kMethodLossless &&
      fgm::ProbeLossless().ok) {
    const fgm::LosslessProbe& lp = fgm::ProbeLossless();
    fgm::LosslessDevice& ld = fgm::LosslessDeviceState();
    ld.asked = true;
    if (lp.needs_memory_model && features_1_2.supported.vulkanMemoryModel) {
      features_1_2.enabled.vulkanMemoryModel = VK_TRUE;
      features_1_2.enabled.vulkanMemoryModelDeviceScope =
          features_1_2.supported.vulkanMemoryModelDeviceScope;
    }
    if (lp.needs_float16) {
      features_1_2.enabled.shaderFloat16 |= features_1_2.supported.shaderFloat16;
    }
    if (lp.needs_int8) {
      features_1_2.enabled.shaderInt8 |= features_1_2.supported.shaderInt8;
    }
    if (lp.needs_int16) {
      enabled_features.shaderInt16 |= supported_features.shaderInt16;
    }
    if (lp.needs_extended_formats) {
      enabled_features.shaderStorageImageExtendedFormats =
          supported_features.shaderStorageImageExtendedFormats;
    }
    if (lp.needs_storage_read_without_format) {
      enabled_features.shaderStorageImageReadWithoutFormat =
          supported_features.shaderStorageImageReadWithoutFormat;
    }
    if (lp.needs_storage_write_without_format) {
      enabled_features.shaderStorageImageWriteWithoutFormat =
          supported_features.shaderStorageImageWriteWithoutFormat;
    }
    ld.memory_model = features_1_2.enabled.vulkanMemoryModel;
    ld.float16 = features_1_2.enabled.shaderFloat16;
    ld.int8 = features_1_2.enabled.shaderInt8;
    ld.int16 = enabled_features.shaderInt16;
    ld.extended_formats = enabled_features.shaderStorageImageExtendedFormats;
    ld.storage_read_without_format =
        enabled_features.shaderStorageImageReadWithoutFormat;
    ld.storage_write_without_format =
        enabled_features.shaderStorageImageWriteWithoutFormat;
    ld.text = std::string("vulkanMemoryModel ") +
              (ld.memory_model ? "on" : "off") + ", shaderFloat16 " +
              (ld.float16 ? "on" : "off") + ", shaderInt8 " +
              (ld.int8 ? "on" : "off") + ", shaderInt16 " +
              (ld.int16 ? "on" : "off") + ", storage images: extended " +
              "formats " + (ld.extended_formats ? "on" : "off") +
              ", read without format " +
              (ld.storage_read_without_format ? "on" : "off") +
              ", write without format " +
              (ld.storage_write_without_format ? "on" : "off");
    XELOGI("XPS360 lsfg device: Lossless Scaling chosen, {} read: {}",
           lp.path, ld.text);
  }
#endif

  // shaderDrawParameters (Vulkan 1.1). Needed by shaders reading SV_VertexID
  // with Direct3D semantics, which are compiled to VertexIndex minus BaseVertex
  // (declaring the DrawParameters SPIR-V capability). The guest output triangle
  // strip vertex shader used by the presenter is one such shader.
  if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 1, 0)) {
    features_1_1.enabled.shaderDrawParameters =
        features_1_1.supported.shaderDrawParameters;
    if (features_1_1.supported.shaderDrawParameters) {
      XELOGI("* shaderDrawParameters");
    }
  }

  if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 3, 0)) {
    if (with_gpu_emulation) {
      XE_UI_VULKAN_FEATURE_2(features_1_3, shaderDemoteToHelperInvocation);
      XE_UI_VULKAN_FEATURE_2(features_1_3, dynamicRendering);
    }
  } else {
    if (ext_1_3_EXT_shader_demote_to_helper_invocation) {
      if (with_gpu_emulation) {
        XE_UI_VULKAN_FEATURE_2(
            features_1_3_EXT_shader_demote_to_helper_invocation,
            shaderDemoteToHelperInvocation);
      }
    }
    if (ext_1_3_KHR_dynamic_rendering) {
      if (with_gpu_emulation) {
        XE_UI_VULKAN_FEATURE_2(features_1_3_KHR_dynamic_rendering,
                               dynamicRendering);
      }
    }
  }

  if (ext_KHR_portability_subset) {
    if (with_gpu_emulation) {
      XE_UI_VULKAN_FEATURE_2(features_KHR_portability_subset,
                             constantAlphaColorBlendFactors)
      XE_UI_VULKAN_FEATURE_2(features_KHR_portability_subset,
                             imageViewFormatReinterpretation)
      XE_UI_VULKAN_FEATURE_2(features_KHR_portability_subset,
                             imageViewFormatSwizzle)
      XE_UI_VULKAN_FEATURE_2(features_KHR_portability_subset, pointPolygons)
      XE_UI_VULKAN_FEATURE_2(features_KHR_portability_subset,
                             separateStencilMaskRef)
      XE_UI_VULKAN_FEATURE_2(features_KHR_portability_subset,
                             shaderSampleRateInterpolationFunctions)
      XE_UI_VULKAN_FEATURE_2(features_KHR_portability_subset, triangleFans)
    }
  } else {
    // Not a portability subset device.
    XE_UI_VULKAN_FEATURE_IMPLIED(constantAlphaColorBlendFactors)
    XE_UI_VULKAN_FEATURE_IMPLIED(imageViewFormatReinterpretation)
    XE_UI_VULKAN_FEATURE_IMPLIED(imageViewFormatSwizzle)
    XE_UI_VULKAN_FEATURE_IMPLIED(pointPolygons)
    XE_UI_VULKAN_FEATURE_IMPLIED(separateStencilMaskRef)
    XE_UI_VULKAN_FEATURE_IMPLIED(shaderSampleRateInterpolationFunctions)
    XE_UI_VULKAN_FEATURE_IMPLIED(triangleFans)
  }

  if (ext_1_2_KHR_shader_float_controls) {
    XE_UI_VULKAN_PROPERTY_2(properties_1_2_KHR_shader_float_controls,
                            shaderSignedZeroInfNanPreserveFloat32);
    XE_UI_VULKAN_PROPERTY_2(properties_1_2_KHR_shader_float_controls,
                            shaderDenormFlushToZeroFloat32);
    XE_UI_VULKAN_PROPERTY_2(properties_1_2_KHR_shader_float_controls,
                            shaderRoundingModeRTEFloat32);
    XE_UI_VULKAN_PROPERTY_2(properties_1_2_KHR_shader_float_controls,
                            shaderRoundingModeRTZFloat32);
  }

  if (ext_EXT_fragment_shader_interlock) {
    if (with_gpu_emulation) {
      XE_UI_VULKAN_FEATURE_2(features_EXT_fragment_shader_interlock,
                             fragmentShaderSampleInterlock)
      XE_UI_VULKAN_FEATURE_2(features_EXT_fragment_shader_interlock,
                             fragmentShaderPixelInterlock)
    }
  }

  if (device->extensions_.ext_EXT_sample_locations) {
    XE_UI_VULKAN_PROPERTY_2(properties_EXT_sample_locations,
                            sampleLocationSampleCounts);
    XE_UI_VULKAN_PROPERTY_2(properties_EXT_sample_locations,
                            variableSampleLocations);
  }

  if (ext_EXT_non_seamless_cube_map) {
    if (with_gpu_emulation) {
      XE_UI_VULKAN_FEATURE_2(features_EXT_non_seamless_cube_map,
                             nonSeamlessCubeMap)
    }
  }

  if (ext_EXT_custom_border_color) {
    if (with_gpu_emulation) {
      XE_UI_VULKAN_FEATURE_2(features_EXT_custom_border_color,
                             customBorderColors)
      XE_UI_VULKAN_FEATURE_2(features_EXT_custom_border_color,
                             customBorderColorWithoutFormat)
    }
  }

  // Vulkan 1.1 core subgroup properties.
  if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 1, 0)) {
    XE_UI_VULKAN_PROPERTY_2(properties_subgroup, subgroupSize);
    device->properties_.subgroupSupportedStages =
        properties_subgroup.supportedStages;
    XELOGI("* subgroupSupportedStages: {}",
           vk::to_string(
               vk::ShaderStageFlags(properties_subgroup.supportedStages)));
    device->properties_.subgroupSupportedOperations =
        properties_subgroup.supportedOperations;
    XELOGI("* subgroupSupportedOperations: {}",
           vk::to_string(vk::SubgroupFeatureFlags(
               properties_subgroup.supportedOperations)));
  }

  // VK_EXT_subgroup_size_control (#226, promoted to 1.3).
  if (ext_1_3_EXT_subgroup_size_control) {
    XE_UI_VULKAN_PROPERTY_2(properties_1_3_EXT_subgroup_size_control,
                            minSubgroupSize);
    XE_UI_VULKAN_PROPERTY_2(properties_1_3_EXT_subgroup_size_control,
                            maxSubgroupSize);
    if (with_gpu_emulation) {
      // On Vulkan 1.3 these are enabled through
      // VkPhysicalDeviceVulkan13Features.
      if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 3, 0)) {
        XE_UI_VULKAN_FEATURE_2(features_1_3, subgroupSizeControl);
        XE_UI_VULKAN_FEATURE_2(features_1_3, computeFullSubgroups);
      } else {
        XE_UI_VULKAN_FEATURE_2(features_1_3_EXT_subgroup_size_control,
                               subgroupSizeControl);
        XE_UI_VULKAN_FEATURE_2(features_1_3_EXT_subgroup_size_control,
                               computeFullSubgroups);
      }
    }
  }
  device->extensions_.ext_1_3_EXT_subgroup_size_control =
      ext_1_3_EXT_subgroup_size_control;

  // VK_EXT_external_memory_host (#179).
  if (device->extensions_.ext_EXT_external_memory_host) {
    XE_UI_VULKAN_PROPERTY_2(properties_EXT_external_memory_host,
                            minImportedHostPointerAlignment);
  }

  // VK_KHR_fragment_shader_barycentric (#322) /
  // VK_NV_fragment_shader_barycentric (#203).
  // MoltenVK advertises this, but SPIRV-Cross can't translate Xenia's
  // PerVertexKHR usage to MSL, so leave the shader path on its fallback.
  const bool driver_is_moltenvk =
      device->properties_.driverID == VK_DRIVER_ID_MOLTENVK;
  if ((ext_KHR_fragment_shader_barycentric ||
       ext_NV_fragment_shader_barycentric) &&
      !driver_is_moltenvk) {
    if (with_gpu_emulation) {
      XE_UI_VULKAN_FEATURE_2(features_KHR_fragment_shader_barycentric,
                             fragmentShaderBarycentric);
    }
  }
  device->extensions_.ext_KHR_fragment_shader_barycentric =
      (ext_KHR_fragment_shader_barycentric ||
       ext_NV_fragment_shader_barycentric) &&
      !driver_is_moltenvk;

  if (device->extensions_.ext_EXT_conditional_rendering) {
    if (with_gpu_emulation) {
      XE_UI_VULKAN_FEATURE_2(features_EXT_conditional_rendering,
                             conditionalRendering)
    }
  }

  if (device->extensions_.ext_EXT_depth_bias_control) {
    if (with_gpu_emulation) {
      XE_UI_VULKAN_FEATURE_2(features_EXT_depth_bias_control, depthBiasControl)
      XE_UI_VULKAN_FEATURE_2(features_EXT_depth_bias_control,
                             leastRepresentableValueForceUnormRepresentation)
      XE_UI_VULKAN_FEATURE_2(features_EXT_depth_bias_control, depthBiasExact)
    }
  }

  // XPS360 GPL enable: graphicsPipelineLibrary (needs VK_KHR_pipeline_library).
  if (device->extensions_.ext_EXT_graphics_pipeline_library) {
    features_EXT_graphics_pipeline_library.enabled.graphicsPipelineLibrary =
        features_EXT_graphics_pipeline_library.supported.graphicsPipelineLibrary;
    device->xps360_gpl_ =
        device->extensions_.ext_KHR_pipeline_library &&
        features_EXT_graphics_pipeline_library.supported
                .graphicsPipelineLibrary != VK_FALSE;
    device->xps360_gpl_fast_linking_ =
        properties_EXT_graphics_pipeline_library
            .graphicsPipelineLibraryFastLinking != VK_FALSE;
    XELOGI("* graphicsPipelineLibrary: {} (VK_KHR_pipeline_library {}), "
           "fast linking: {}, independent interpolation decoration: {}",
           device->xps360_gpl_, device->extensions_.ext_KHR_pipeline_library,
           device->xps360_gpl_fast_linking_,
           properties_EXT_graphics_pipeline_library
                   .graphicsPipelineLibraryIndependentInterpolationDecoration !=
               VK_FALSE);
  }
  // XPS360 5s enable: shaderObject, and every supported EDS3 feature.
  if (device->extensions_.ext_EXT_shader_object) {
    features_EXT_shader_object.enabled.shaderObject =
        features_EXT_shader_object.supported.shaderObject;
    device->xps360_shader_object_ =
        features_EXT_shader_object.supported.shaderObject != VK_FALSE;
    XELOGI("* shaderObject: {}", device->xps360_shader_object_);
  }
  if (device->extensions_.ext_EXT_extended_dynamic_state3) {
    void* const xps360_next = features_EXT_extended_dynamic_state3.enabled.pNext;
    features_EXT_extended_dynamic_state3.enabled =
        features_EXT_extended_dynamic_state3.supported;
    features_EXT_extended_dynamic_state3.enabled.pNext = xps360_next;
    device->xps360_eds3_ = features_EXT_extended_dynamic_state3.supported;
    device->xps360_eds3_.pNext = nullptr;
    XELOGI("* extendedDynamicState3: all supported features enabled");
  }

#undef XE_UI_VULKAN_LIMIT
#undef XE_UI_VULKAN_ENUM_LIMIT
#undef XE_UI_VULKAN_FEATURE
#undef XE_UI_VULKAN_PROPERTY_2
#undef XE_UI_VULKAN_ENUM_PROPERTY_2
#undef XE_UI_VULKAN_FEATURE_2

  // Create the device.

  // XPS360 6s env: driver environment from ps5_radv_env (diagnostics).
  if (!cvars::ps5_radv_env.empty()) {
    std::string xps360_env = cvars::ps5_radv_env;
    size_t xps360_pos = 0;
    while (xps360_pos <= xps360_env.size()) {
      size_t xps360_end = xps360_env.find(';', xps360_pos);
      if (xps360_end == std::string::npos) xps360_end = xps360_env.size();
      std::string xps360_item =
          xps360_env.substr(xps360_pos, xps360_end - xps360_pos);
      size_t xps360_eq = xps360_item.find('=');
      if (xps360_eq != std::string::npos && xps360_eq) {
        setenv(xps360_item.substr(0, xps360_eq).c_str(),
               xps360_item.substr(xps360_eq + 1).c_str(), 1);
        XELOGI("XPS360 6s env: {}", xps360_item);
      }
      xps360_pos = xps360_end + 1;
    }
  }
  const VkResult device_create_result = ifn.vkCreateDevice(
      physical_device, &device_create_info, nullptr, &device->device_);
  if (device_create_result != VK_SUCCESS) {
    XELOGE(
        "Failed to create a Vulkan logical device from the physical device "
        "'{}': {}",
        properties.deviceName, vk::to_string(vk::Result(device_create_result)));
    return nullptr;
  }

  // Load device functions.

  bool functions_loaded = true;

  Functions& dfn = device->functions_;

#define XE_UI_VULKAN_FUNCTION(name)                                   \
  functions_loaded &= (dfn.name = PFN_##name(ifn.vkGetDeviceProcAddr( \
                           device->device_, #name))) != nullptr;

  // Vulkan 1.0.
#include "xenia/ui/vulkan/functions/device_1_0.inc"

  // Extensions promoted to a Vulkan version supported by the device.
#define XE_UI_VULKAN_FUNCTION_PROMOTED(extension_name, core_name) \
  functions_loaded &=                                             \
      (dfn.core_name = PFN_##core_name(                           \
           ifn.vkGetDeviceProcAddr(device->device_, #core_name))) != nullptr;
  if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 1, 0)) {
#include "xenia/ui/vulkan/functions/device_1_1_khr_bind_memory2.inc"
#include "xenia/ui/vulkan/functions/device_1_1_khr_get_memory_requirements2.inc"
  }
  if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 2, 0)) {
#include "xenia/ui/vulkan/functions/device_1_2_ext_host_query_reset.inc"
  }
  if (properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 3, 0)) {
#include "xenia/ui/vulkan/functions/device_1_3_khr_dynamic_rendering.inc"
#include "xenia/ui/vulkan/functions/device_1_3_khr_maintenance4.inc"
  }
#undef XE_UI_VULKAN_FUNCTION_PROMOTED

  // Non-promoted extensions, and extensions promoted to a Vulkan version not
  // supported by the device.
#define XE_UI_VULKAN_FUNCTION_PROMOTED(extension_name, core_name) \
  functions_loaded &=                                             \
      (dfn.core_name = PFN_##core_name(ifn.vkGetDeviceProcAddr(   \
           device->device_, #extension_name))) != nullptr;
  if (properties.apiVersion < VK_MAKE_API_VERSION(0, 1, 1, 0)) {
    if (device->extensions_.ext_1_1_KHR_get_memory_requirements2) {
#include "xenia/ui/vulkan/functions/device_1_1_khr_get_memory_requirements2.inc"
    }
    if (device->extensions_.ext_1_1_KHR_bind_memory2) {
#include "xenia/ui/vulkan/functions/device_1_1_khr_bind_memory2.inc"
    }
  }
  if (properties.apiVersion < VK_MAKE_API_VERSION(0, 1, 2, 0)) {
    if (device->extensions_.ext_1_2_EXT_host_query_reset) {
#include "xenia/ui/vulkan/functions/device_1_2_ext_host_query_reset.inc"
    }
  }
  if (properties.apiVersion < VK_MAKE_API_VERSION(0, 1, 3, 0)) {
    if (device->extensions_.ext_1_3_KHR_maintenance4) {
#include "xenia/ui/vulkan/functions/device_1_3_khr_maintenance4.inc"
    }
    if (device->extensions_.ext_1_3_KHR_dynamic_rendering) {
#include "xenia/ui/vulkan/functions/device_1_3_khr_dynamic_rendering.inc"
    }
  }
  if (device->extensions_.ext_KHR_swapchain) {
#include "xenia/ui/vulkan/functions/device_khr_swapchain.inc"
  }
  if (device->extensions_.ext_EXT_conditional_rendering) {
#include "xenia/ui/vulkan/functions/device_ext_conditional_rendering.inc"
  }
  if (device->extensions_.ext_EXT_depth_bias_control) {
#include "xenia/ui/vulkan/functions/device_ext_depth_bias_control.inc"
  }
#undef XE_UI_VULKAN_FUNCTION_PROMOTED

#undef XE_UI_VULKAN_FUNCTION

  // Optional fault-info function pointer - failing to load is not fatal.
  if (device->extensions_.ext_EXT_device_fault) {
    device->vkGetDeviceFaultInfoEXT_ = PFN_vkGetDeviceFaultInfoEXT(
        ifn.vkGetDeviceProcAddr(device->device_, "vkGetDeviceFaultInfoEXT"));
    if (!device->vkGetDeviceFaultInfoEXT_) {
      device->extensions_.ext_EXT_device_fault = false;
    }
  }

  // Optional host-pointer import function - failing to load disables zero-copy.
  if (device->extensions_.ext_EXT_external_memory_host) {
    device->vkGetMemoryHostPointerPropertiesEXT_ =
        PFN_vkGetMemoryHostPointerPropertiesEXT(ifn.vkGetDeviceProcAddr(
            device->device_, "vkGetMemoryHostPointerPropertiesEXT"));
    if (!device->vkGetMemoryHostPointerPropertiesEXT_) {
      device->extensions_.ext_EXT_external_memory_host = false;
    }
  }

  if (!functions_loaded) {
    XELOGE("Failed to get all Vulkan device function pointers for '{}'",
           properties.deviceName);
    return nullptr;
  }

#if XE_PLATFORM_PS5
  {
    // XPS360 3f: before anything (VMA, caches) copies the function pointers.
    VkPhysicalDeviceMemoryProperties recycler_memory_properties;
    ifn.vkGetPhysicalDeviceMemoryProperties(physical_device,
                                            &recycler_memory_properties);
    xps360_recycler::Install(dfn, recycler_memory_properties, device->device_);
  }
#endif

  // Get the queues.

  for (size_t queue_family_index = 0;
       queue_family_index < device->queue_families_.size();
       ++queue_family_index) {
    QueueFamily& queue_family = device->queue_families_[queue_family_index];
    for (size_t queue_index = 0; queue_index < queue_family.queues.size();
         ++queue_index) {
      VkQueue queue;
      dfn.vkGetDeviceQueue(device->device_, uint32_t(queue_family_index),
                           uint32_t(queue_index), &queue);
      queue_family.queues[queue_index] = std::make_unique<Queue>(queue);
    }
  }

  // Get the memory types.

  VkPhysicalDeviceMemoryProperties memory_properties;
  ifn.vkGetPhysicalDeviceMemoryProperties(physical_device, &memory_properties);
  for (uint32_t memory_type_index = 0;
       memory_type_index < memory_properties.memoryTypeCount;
       ++memory_type_index) {
    const uint32_t memory_type_bit = uint32_t(1) << memory_type_index;
    const VkMemoryPropertyFlags memory_type_flags =
        memory_properties.memoryTypes[memory_type_index].propertyFlags;
    if (memory_type_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
      device->memory_types_.device_local |= memory_type_bit;
    }
    if (memory_type_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
      device->memory_types_.host_visible |= memory_type_bit;
    }
    if (memory_type_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) {
      device->memory_types_.host_coherent |= memory_type_bit;
    }
    if (memory_type_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) {
      device->memory_types_.host_cached |= memory_type_bit;
    }
    // Detect ReBAR/SAM memory (both device-local and host-visible)
    if ((memory_type_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
        (memory_type_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
      uint32_t heap_index =
          memory_properties.memoryTypes[memory_type_index].heapIndex;
      VkDeviceSize heap_size = memory_properties.memoryHeaps[heap_index].size;
      // Require at least 256MB to consider this usable ReBAR memory.
      // Smaller heaps aren't worth using for staging buffers.
      constexpr VkDeviceSize kMinRebarHeapSize = 256 * 1024 * 1024;
      if (heap_size >= kMinRebarHeapSize) {
        device->memory_types_.device_local_host_visible |= memory_type_bit;
        XELOGI(
            "Vulkan memory type {}: HOST_VISIBLE | DEVICE_LOCAL (ReBAR/SAM), "
            "heap {} ({} MB)",
            memory_type_index, heap_index, heap_size >> 20);
      } else {
        XELOGI(
            "Vulkan memory type {}: HOST_VISIBLE | DEVICE_LOCAL but heap {} "
            "too small ({} MB < 256 MB), not using as ReBAR",
            memory_type_index, heap_index, heap_size >> 20);
      }
    }
  }

  return device;
}

VulkanDevice::~VulkanDevice() {
  if (device_) {
#if XE_PLATFORM_PS5
    xps360_recycler::Uninstall(device_);  // XPS360 3f
#endif
    vulkan_instance_->functions().vkDestroyDevice(device_, nullptr);
  }
}

VulkanDevice::VulkanDevice(const VulkanInstance* const vulkan_instance,
                           const VkPhysicalDevice physical_device)
    : vulkan_instance_(vulkan_instance), physical_device_(physical_device) {
  assert_not_null(vulkan_instance);
  assert_not_null(physical_device);
}

void VulkanDevice::LogFaultInfo() {
  if (!extensions_.ext_EXT_device_fault || !vkGetDeviceFaultInfoEXT_) {
    return;
  }
  // Log only once, even if many observers call us.
  if (fault_info_logged_.test_and_set(std::memory_order_acq_rel)) {
    return;
  }

  // First pass: counts only.
  VkDeviceFaultCountsEXT counts = {VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
  if (vkGetDeviceFaultInfoEXT_(device_, &counts, nullptr) != VK_SUCCESS) {
    XELOGE("VK_EXT_device_fault: failed to query fault info counts");
    return;
  }

  std::vector<VkDeviceFaultAddressInfoEXT> address_infos(
      counts.addressInfoCount);
  std::vector<VkDeviceFaultVendorInfoEXT> vendor_infos(counts.vendorInfoCount);
  VkDeviceFaultInfoEXT info = {VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT};
  info.pAddressInfos = address_infos.empty() ? nullptr : address_infos.data();
  info.pVendorInfos = vendor_infos.empty() ? nullptr : vendor_infos.data();
  // Skip vendor binary - we don't have a place to dump it anyway.
  counts.vendorBinarySize = 0;
  if (vkGetDeviceFaultInfoEXT_(device_, &counts, &info) != VK_SUCCESS) {
    XELOGE("VK_EXT_device_fault: failed to query fault info");
    return;
  }

  XELOGE("VK_EXT_device_fault: \"{}\" - {} address(es), {} vendor code(s)",
         info.description, counts.addressInfoCount, counts.vendorInfoCount);
  for (uint32_t i = 0; i < counts.addressInfoCount; ++i) {
    const VkDeviceFaultAddressInfoEXT& a = address_infos[i];
    const char* type_name = "unknown";
    switch (a.addressType) {
      case VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT:
        type_name = "none";
        break;
      case VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT:
        type_name = "read-invalid";
        break;
      case VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT:
        type_name = "write-invalid";
        break;
      case VK_DEVICE_FAULT_ADDRESS_TYPE_EXECUTE_INVALID_EXT:
        type_name = "execute-invalid";
        break;
      case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_UNKNOWN_EXT:
        type_name = "instruction-pointer-unknown";
        break;
      case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_INVALID_EXT:
        type_name = "instruction-pointer-invalid";
        break;
      case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_FAULT_EXT:
        type_name = "instruction-pointer-fault";
        break;
      default:
        break;
    }
    XELOGE("  fault addr: 0x{:016X} (precision ±0x{:X}) type={}",
           a.reportedAddress, a.addressPrecision, type_name);
  }
  for (uint32_t i = 0; i < counts.vendorInfoCount; ++i) {
    const VkDeviceFaultVendorInfoEXT& v = vendor_infos[i];
    XELOGE("  vendor code: {} fault=0x{:016X} \"{}\"", v.vendorFaultCode,
           v.vendorFaultData, v.description);
  }
}

}  // namespace vulkan
}  // namespace ui
}  // namespace xe
