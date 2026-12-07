// XPS360 h4: GPU pass meter (header-only).
// One guest frame every ps5_h4_gpu_meter swaps gets a GPU timestamp
// (bottom of pipe) after every draw, dispatch, copy, clear, barrier and
// render pass begin / end in its command buffers. The time between two
// timestamps goes to what was recorded in between: a game draw (VS / PS
// hashes, from a label the GPU thread records at the draw), an Edge draw
// without a label (render target transfers: the bound pipeline), a compute
// dispatch (named pipeline: texture load / resolve copy / dump ...), a copy,
// a clear, a barrier. Every 10 metered frames: 'XPS360 h4 gpu:' lines with
// the per-frame ms by kind and the top entries. Off (0): nothing recorded.
#ifndef XENIA_GPU_VULKAN_XPS360_H4_H_
#define XENIA_GPU_VULKAN_XPS360_H4_H_

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "xenia/base/logging.h"
#include "xenia/ui/vulkan/vulkan_device.h"

namespace xe {
namespace gpu {
namespace vulkan {
namespace xps360_h4 {

// Kinds of a timed interval.
enum Kind : uint32_t {
  kKDraw = 0,      // labelled game draw: a = VS hash, b = PS hash
  kKEdgeDraw,      // draw without a label: a = bound graphics pipeline
  kKDispatch,      // a = compute pipeline, b = context (0 none, 1 draw, 2 resolve)
  kKCopy,          // copy buffer / image, buffer to image, blit, fill
  kKClear,         // clear attachments / color image
  kKPassBegin,     // render pass begin (load ops, layout changes)
  kKPassEnd,       // render pass end (store ops)
  kKBarrier,       // pipeline barrier (cache flushes, waits)
  kKCount
};
inline const char* KindName(uint32_t k) {
  static const char* const n[] = {"game draws", "edge draws", "dispatches",
                                  "copies",     "clears",     "pass begins",
                                  "pass ends",  "barriers"};
  return k < kKCount ? n[k] : "?";
}

// Set from the cvar on the GPU thread at every swap; read by Execute.
inline std::atomic<uint32_t> on{0};
// GPU thread: draws / resolves of this frame record labels.
inline bool rec = false;

// Compute pipeline names (handle -> "load 12" etc.), set at creation.
inline std::mutex name_mutex;
inline std::unordered_map<uint64_t, std::string>& Names() {
  static std::unordered_map<uint64_t, std::string> m;
  return m;
}
template <typename P>
inline void Name(P pipeline, const char* what, uint64_t index) {
  if (!pipeline) return;
  std::lock_guard<std::mutex> l(name_mutex);
  Names()[uint64_t(uintptr_t(pipeline))] =
      std::string(what) + " " + std::to_string(index);
}
inline std::string NameOf(uint64_t h) {
  std::lock_guard<std::mutex> l(name_mutex);
  auto it = Names().find(h);
  if (it != Names().end()) return it->second;
  char b[32];
  std::snprintf(b, sizeof(b), "pipe %llX", (unsigned long long)h);
  return b;
}

struct Tag {
  uint32_t kind;
  uint32_t count;  // vertices (draws), groups (dispatch)
  uint64_t a, b;
};

constexpr uint32_t kMaxStamps = 4096;
constexpr uint32_t kPools = 32;

struct Cb {
  VkQueryPool pool = VK_NULL_HANDLE;
  uint32_t n = 0;  // timestamps written (index 0 = start)
  bool pending = false;
  uint32_t overflow = 0;
  std::vector<Tag> tags;  // tags[i] = interval ending at timestamp i
};

struct Entry {
  uint64_t ns = 0;
  uint64_t n = 0;
  uint64_t count = 0;
};
struct KeyHash {
  size_t operator()(const std::pair<uint64_t, uint64_t>& k) const {
    return size_t(k.first * 0x9E3779B97F4A7C15ull ^ (k.second + 0x632BE59BD9B4E019ull) ^
                  (k.second >> 29));
  }
};

struct State {
  bool init = false;
  bool failed = false;
  double period = 1.0;
  Cb cbs[kPools];
  // Execute-side (one replay thread at a time: the GPU thread or the GPU
  // Submit thread).
  Cb* cur = nullptr;
  int depth = 0;
  uint32_t label_kind = 0;  // 0 none, 1 draw, 2 resolve
  uint64_t label_a = 0, label_b = 0;
  uint32_t label_count = 0;
  uint64_t gfx_pipe = 0, cs_pipe = 0;
  uint32_t skipped_busy = 0;
  // Totals (under mutex).
  std::mutex m;
  uint64_t kind_ns[kKCount] = {};
  uint64_t kind_n[kKCount] = {};
  std::unordered_map<std::pair<uint64_t, uint64_t>, Entry, KeyHash> by_key[kKCount];
  uint64_t cbs_done = 0, overflow = 0;
};
inline State& S() {
  static State s;
  return s;
}

inline void Init(ui::vulkan::VulkanDevice* device) {
  State& s = S();
  if (s.init || s.failed) return;
  const auto& dfn = device->functions();
  s.period = device->properties().timestampPeriod;
  if (!s.period) {
    s.failed = true;
    XELOGW("XPS360 h4 gpu: no timestamps, the meter stays off");
    return;
  }
  VkQueryPoolCreateInfo info = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  info.queryType = VK_QUERY_TYPE_TIMESTAMP;
  info.queryCount = kMaxStamps + 1;
  for (Cb& c : s.cbs) {
    if (dfn.vkCreateQueryPool(device->device(), &info, nullptr, &c.pool) !=
        VK_SUCCESS) {
      s.failed = true;
      XELOGW("XPS360 h4 gpu: query pool creation failed, the meter stays off");
      return;
    }
    c.tags.resize(kMaxStamps + 1);
  }
  s.init = true;
}

// Results of finished metered command buffers (replay thread).
inline void Collect(ui::vulkan::VulkanDevice* device) {
  State& s = S();
  if (!s.init) return;
  const auto& dfn = device->functions();
  static uint64_t ts[kMaxStamps + 1];
  for (Cb& c : s.cbs) {
    if (!c.pending || c.n < 2) {
      if (c.pending && c.n < 2) c.pending = false;
      continue;
    }
    if (dfn.vkGetQueryPoolResults(device->device(), c.pool, 0, c.n,
                                  sizeof(uint64_t) * c.n, ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) {
      continue;  // not ready yet
    }
    std::lock_guard<std::mutex> l(s.m);
    for (uint32_t i = 1; i < c.n; ++i) {
      const uint64_t d = ts[i] > ts[i - 1] ? ts[i] - ts[i - 1] : 0;
      const uint64_t ns = uint64_t(double(d) * s.period);
      const Tag& t = c.tags[i];
      s.kind_ns[t.kind] += ns;
      ++s.kind_n[t.kind];
      Entry& e = s.by_key[t.kind][{t.a, t.b}];
      e.ns += ns;
      ++e.n;
      e.count += t.count;
    }
    ++s.cbs_done;
    s.overflow += c.overflow;
    c.pending = false;
  }
}

// Start of a top-level Execute that holds labels.
template <typename F>
inline void Begin(ui::vulkan::VulkanDevice* device, const F& dfn,
                  VkCommandBuffer cb) {
  State& s = S();
  Init(device);
  if (!s.init) return;
  Collect(device);
  Cb* c = nullptr;
  for (Cb& x : s.cbs) {
    if (!x.pending) {
      c = &x;
      break;
    }
  }
  if (!c) {
    ++s.skipped_busy;
    return;
  }
  dfn.vkCmdResetQueryPool(cb, c->pool, 0, kMaxStamps + 1);
  dfn.vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->pool, 0);
  c->n = 1;
  c->overflow = 0;
  s.cur = c;
  s.label_kind = 0;
}

template <typename F>
inline void Stamp(const F& dfn, VkCommandBuffer cb, uint32_t kind, uint64_t a,
                  uint64_t b, uint32_t count) {
  State& s = S();
  Cb& c = *s.cur;
  if (c.n > kMaxStamps) {
    ++c.overflow;
    return;
  }
  dfn.vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c.pool,
                          c.n);
  c.tags[c.n] = Tag{kind, count, a, b};
  ++c.n;
}

inline void End() {
  State& s = S();
  if (s.cur) {
    s.cur->pending = true;
    s.cur = nullptr;
  }
}

// GPU thread, every swap: the lines every 10 metered frames.
inline void Report(uint32_t metered_frames) {
  State& s = S();
  std::lock_guard<std::mutex> l(s.m);
  const double f = metered_frames ? double(metered_frames) : 1.0;
  uint64_t total = 0;
  for (uint32_t k = 0; k < kKCount; ++k) total += s.kind_ns[k];
  std::string kinds;
  for (uint32_t k = 0; k < kKCount; ++k) {
    kinds += fmt::format(" | {} {:.2f} ms ({:.0f})", KindName(k),
                         s.kind_ns[k] / 1e6 / f, s.kind_n[k] / f);
  }
  XELOGI(
      "XPS360 h4 gpu: {} metered frames, {} command buffers ({} skipped, "
      "{} over {} stamps); per frame GPU {:.2f} ms:{}",
      metered_frames, s.cbs_done, s.skipped_busy, s.overflow, kMaxStamps,
      total / 1e6 / f, kinds);
  struct Row {
    uint32_t kind;
    uint64_t a, b;
    Entry e;
  };
  std::vector<Row> rows;
  for (uint32_t k = 0; k < kKCount; ++k) {
    for (const auto& kv : s.by_key[k]) {
      rows.push_back(Row{k, kv.first.first, kv.first.second, kv.second});
    }
  }
  std::sort(rows.begin(), rows.end(),
            [](const Row& x, const Row& y) { return x.e.ns > y.e.ns; });
  std::string top;
  for (size_t i = 0; i < rows.size() && i < 64; ++i) {  // XPS360 cmaa2: 64 (was 24)
    const Row& r = rows[i];
    std::string what;
    switch (r.kind) {
      case kKDraw:
        what = fmt::format("draw VS {:016X} PS {:016X}", r.a, r.b);
        break;
      case kKEdgeDraw:
        what = fmt::format("edge draw {}", NameOf(r.a));
        break;
      case kKDispatch:
        what = fmt::format("dispatch {} ({})", NameOf(r.a),
                           r.b == 2 ? "resolve" : r.b == 1 ? "draw" : "-");
        break;
      default:
        what = fmt::format("{} #{:X}/{:X}", KindName(r.kind), r.a, r.b);
        break;
    }
    top += fmt::format(" | {} {:.2f} ms x{:.1f} cnt {:.0f}", what,
                       r.e.ns / 1e6 / f, r.e.n / f, r.e.count / f);
  }
  XELOGI("XPS360 h4 gpu top (per frame):{}", top);
  for (uint32_t k = 0; k < kKCount; ++k) {
    s.kind_ns[k] = 0;
    s.kind_n[k] = 0;
    s.by_key[k].clear();
  }
  s.cbs_done = 0;
  s.overflow = 0;
  s.skipped_busy = 0;
}

}  // namespace xps360_h4
}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_VULKAN_XPS360_H4_H_
