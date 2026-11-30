/**
 * XPS360 cc-a: compile-cost meter (ps5_cc_meter, default off, log only).
 *
 * Every pipeline Edge's creation path makes (VulkanPipelineCache::
 * EnsurePipelineCreated -> vkCreateGraphicsPipelines) notes: the emulator's
 * own wall time around the create call(s), the driver's
 * VkPipelineCreationFeedback duration (RADV: its compile incl. cache search;
 * not the pipeline object set-up after it), cache hit or not, quick
 * (unoptimised) or not, and the time this thread spent in sched_yield /
 * the 6v backoff sleeps meanwhile (the title heap's spin locks; see
 * base/xps360_cc_meter.h). At each swap, a frame in which 10 or more
 * pipelines were made prints one "XPS360 cc meter" summary line and one
 * "XPS360 cc pipe" line per driver compile (first 128 of the frame).
 * wall - driver = what the console spends outside the driver's compile
 * (upload, winsys, emulator, the first cache-only try of ps5_fast_pipelines).
 */
#ifndef XENIA_GPU_VULKAN_XPS360_CC_METER_H_
#define XENIA_GPU_VULKAN_XPS360_CC_METER_H_

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

#include "xenia/base/clock.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/xps360_cc_meter.h"
#include "xenia/base/xps360_cc_heap.h"  // XPS360 cc-b

DECLARE_bool(ps5_cc_meter);
DECLARE_bool(ps5_quick_lite);

namespace xps360_cc {

struct Pipe {
  uint64_t vs = 0, ps = 0;
  uint64_t start_ns = 0, end_ns = 0;  // steady clock
  uint64_t driver_ns = 0;             // creation feedback (valid only)
  uint64_t yield_ticks = 0;
  uint32_t yields = 0;
  bool quick = false, hit = false, feedback_valid = false;
};

struct Meter {
  std::mutex mutex;
  std::vector<Pipe> pipes;
  uint64_t frame_start_ns = 0;
  uint64_t summary_lines = 0, pipe_lines = 0;
};
inline Meter meter;

inline uint64_t NowNs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}

// A creation thread, after its create call (successful, not a GPL link).
inline void Note(const Pipe& p) {
  std::lock_guard<std::mutex> lock(meter.mutex);
  if (meter.pipes.size() < 4096) meter.pipes.push_back(p);
}

// The GPU thread, at every swap.
inline void Swap(uint64_t frame, uint32_t frame_us) {
  xps360_cch::Frame(frame);  // XPS360 cc-b: ps5_cc_heap's peak line (if on)
  if (!cvars::ps5_cc_meter) return;
  std::vector<Pipe> pipes;
  uint64_t frame_start;
  {
    std::lock_guard<std::mutex> lock(meter.mutex);
    pipes.swap(meter.pipes);
    frame_start = meter.frame_start_ns;
    meter.frame_start_ns = NowNs();
  }
  if (pipes.size() < 10 || meter.summary_lines >= 600) return;
  ++meter.summary_lines;
  const double ticks_per_ms =
      double(xe::Clock::host_tick_frequency_platform()) / 1000.0;
  std::sort(pipes.begin(), pipes.end(),
            [](const Pipe& a, const Pipe& b) { return a.start_ns < b.start_ns; });
  uint32_t compiled = 0, quick = 0, hits = 0, no_feedback = 0;
  uint64_t yields = 0;
  double wall = 0, driver = 0, wall_fb = 0, wall_max = 0, yield_ms = 0,
         hit_wall = 0;
  for (const Pipe& p : pipes) {
    const double w = double(p.end_ns - p.start_ns) / 1e6;
    if (p.hit) {
      ++hits;
      hit_wall += w;
      continue;
    }
    ++compiled;
    quick += p.quick;
    wall += w;
    wall_max = std::max(wall_max, w);
    if (p.feedback_valid) {
      driver += double(p.driver_ns) / 1e6;
      wall_fb += w;
    } else {
      ++no_feedback;
    }
    yields += p.yields;
    yield_ms += double(p.yield_ticks) / ticks_per_ms;
  }
  // How many were being made at once: the most, and on average over the
  // time any was being made.
  std::vector<std::pair<uint64_t, int>> edges;
  edges.reserve(pipes.size() * 2);
  for (const Pipe& p : pipes) {
    edges.emplace_back(p.start_ns, 1);
    edges.emplace_back(p.end_ns, -1);
  }
  std::sort(edges.begin(), edges.end());
  int now = 0, most = 0;
  uint64_t busy_ns = 0, sum_ns = 0, last = 0;
  for (const auto& e : edges) {
    if (now > 0) {
      busy_ns += e.first - last;
      sum_ns += uint64_t(now) * (e.first - last);
    }
    now += e.second;
    most = std::max(most, now);
    last = e.first;
  }
  XELOGI(
      "XPS360 cc meter: frame {} ({:.1f} ms): {} new pipelines - {} compiled "
      "by the driver ({} quick, lite {}), {} from the VkPipelineCache ({:.2f} "
      "ms each) | compiled: wall sum {:.1f} ms (mean {:.1f}, max {:.1f}); "
      "driver feedback sum {:.1f} ms over {} -> outside the driver's compile "
      "{:.1f} ms ({:.0f}% of their wall) | heap-lock yields in compiles: {} "
      "({:.1f} ms, {:.1f}% of compile wall) | being made at once: up to {}, "
      "{:.1f} on average",
      frame, frame_us / 1000.0, pipes.size(), compiled, quick,
      cvars::ps5_quick_lite ? "on" : "off", hits,
      hits ? hit_wall / hits : 0.0, wall, compiled ? wall / compiled : 0.0,
      wall_max, driver, compiled - no_feedback, wall_fb - driver,
      wall_fb > 0 ? 100.0 * (wall_fb - driver) / wall_fb : 0.0, yields,
      yield_ms, wall > 0 ? 100.0 * yield_ms / wall : 0.0, most,
      busy_ns ? double(sum_ns) / double(busy_ns) : 0.0);
  xps360_cch::MeterLine(frame);  // XPS360 cc-b: the arenas (if on)
  uint32_t printed = 0;
  for (const Pipe& p : pipes) {
    if (p.hit) continue;
    if (printed >= 128 || meter.pipe_lines >= 12000) break;
    ++printed;
    ++meter.pipe_lines;
    int others = 0;
    for (const Pipe& q : pipes) {
      if (&q != &p && q.start_ns < p.end_ns && q.end_ns > p.start_ns) {
        ++others;
      }
    }
    const double w = double(p.end_ns - p.start_ns) / 1e6;
    const double d = double(p.driver_ns) / 1e6;
    XELOGI(
        "XPS360 cc pipe: frame {} VS {:016X} PS {:016X} {} | wall {:.1f} ms, "
        "driver {} | heap yields {} ({:.2f} ms) | started {:+.1f} ms into the "
        "frame, {} others made meanwhile",
        frame, p.vs, p.ps, p.quick ? "quick" : "optimised", w,
        p.feedback_valid ? fmt::format("{:.1f} ms (+{:.1f} outside)", d, w - d)
                         : std::string("no feedback"),
        p.yields, double(p.yield_ticks) / ticks_per_ms,
        frame_start ? (double(int64_t(p.start_ns - frame_start)) / 1e6) : 0.0,
        others);
  }
}

}  // namespace xps360_cc

#endif  // XENIA_GPU_VULKAN_XPS360_CC_METER_H_
