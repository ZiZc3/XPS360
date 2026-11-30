/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xd: four speed switches studied from another Android emulator project     *
 * (written our own way), every one OFF by default, each its own cvar:       *
 *   1 ps5_dcb_cursor          - deferred command buffer length = a cursor   *
 *   2 ps5_shmem_hoist_uploads - shared-memory uploads at the submission head*
 *   3 ps5_shmem_host_visible  - dense shared-memory buffer mapped for reads *
 *   4 ps5_poll_park           - guest memory-poll self-loops spin, then park*
 * The counters below say what each one did; one "XPS360 xd" line every     *
 * 256 guest swaps (GPU thread, IssueSwap) prints the deltas of the ones on. *
 * Hot-path counters are plain per-object numbers folded in here at a calm  *
 * point (a buffer Reset, an episode end), never an atomic per command.      *
 ******************************************************************************
 */

#ifndef XENIA_BASE_XPS360_XD_H_
#define XENIA_BASE_XPS360_XD_H_

#include <atomic>
#include <cstdint>
#include <string>

#include "third_party/fmt/include/fmt/format.h"
#include "xenia/base/logging.h"

namespace xe {
namespace xps360_xd {

// Which switches are live (set where each one starts).
inline std::atomic<bool> dcb_on{false}, hoist_on{false}, hostvis_on{false},
    park_on{false};

// 1: commands written, 8-byte words written, times the buffer grew.
inline std::atomic<uint64_t> dcb_commands{0}, dcb_words{0}, dcb_grows{0};
// 2: upload copies recorded at the submission head vs kept in place (the
// pages changed while the submission was open, or nothing allowed it).
inline std::atomic<uint64_t> hoist_uploads{0}, hoist_bytes{0}, hoist_kept{0},
    hoist_kept_bytes{0}, hoist_submissions{0};
// 3: resolve read-backs served from the mapped buffer vs copied by the GPU.
inline std::atomic<uint64_t> hv_direct{0}, hv_direct_bytes{0}, hv_copied{0},
    hv_copied_bytes{0};
// 4: self-loops given the park call when compiled (JIT / native), runtime:
// waits that outlived the spin phase, preempt requests (another fiber was
// ready), sleeps and their measured length, long waits that could not park
// (the fiber holds the global lock), waits that ended inside the spin phase.
inline std::atomic<uint64_t> park_loops_jit{0}, park_loops_native{0},
    park_rejected{0}, park_long{0}, park_yields{0}, park_sleeps{0},
    park_sleep_ticks{0}, park_declined{0}, park_short{0};
inline std::atomic<double> park_ticks_per_us{0.0};

// Called by the GPU thread at every guest swap.
inline void SwapTick() {
  static uint32_t swaps = 0;
  if (++swaps < 256) {
    return;
  }
  swaps = 0;
  const bool d = dcb_on.load(std::memory_order_relaxed);
  const bool h = hoist_on.load(std::memory_order_relaxed);
  const bool v = hostvis_on.load(std::memory_order_relaxed);
  const bool p = park_on.load(std::memory_order_relaxed);
  if (!d && !h && !v && !p) {
    return;
  }
  // Previous totals (this function only runs on the GPU thread).
  static uint64_t l[24] = {};
  auto delta = [](std::atomic<uint64_t>& c, uint64_t& last) {
    uint64_t now = c.load(std::memory_order_relaxed);
    uint64_t d = now - last;
    last = now;
    return d;
  };
  std::string line = "XPS360 xd: last 256 swaps";
  if (d) {
    uint64_t c = delta(dcb_commands, l[0]), w = delta(dcb_words, l[1]),
             g = delta(dcb_grows, l[2]);
    line += fmt::format(
        " | dcb cursor: {} commands ({:.1f} per swap), {:.1f} MiB recorded, "
        "{} vector resizes skipped, {} grows",
        c, c / 256.0, w * 8.0 / 1048576.0, c > g ? c - g : 0, g);
  }
  if (h) {
    uint64_t u = delta(hoist_uploads, l[3]), ub = delta(hoist_bytes, l[4]),
             k = delta(hoist_kept, l[5]), kb = delta(hoist_kept_bytes, l[6]),
             s = delta(hoist_submissions, l[7]);
    line += fmt::format(
        " | hoist: {} uploads at the submission head ({} KiB, {} submissions; "
        "each = one render-pass break saved), {} kept in place ({} KiB)",
        u, ub >> 10, s, k, kb >> 10);
  }
  if (v) {
    uint64_t dd = delta(hv_direct, l[8]), db = delta(hv_direct_bytes, l[9]),
             cc = delta(hv_copied, l[10]), cb = delta(hv_copied_bytes, l[11]);
    line += fmt::format(
        " | hostvis: {} read-backs read straight from the mapped buffer ({} "
        "KiB), {} copied by the GPU ({} KiB)",
        dd, db >> 10, cc, cb >> 10);
  }
  if (p) {
    uint64_t lj = park_loops_jit.load(std::memory_order_relaxed);
    uint64_t ln = park_loops_native.load(std::memory_order_relaxed);
    uint64_t rj = park_rejected.load(std::memory_order_relaxed);
    uint64_t lg = delta(park_long, l[12]), y = delta(park_yields, l[13]),
             sl = delta(park_sleeps, l[14]),
             st = delta(park_sleep_ticks, l[15]),
             dc = delta(park_declined, l[16]), sh = delta(park_short, l[17]);
    double tpu = park_ticks_per_us.load(std::memory_order_relaxed);
    double ms = tpu > 0.0 ? st / tpu / 1000.0 : 0.0;
    line += fmt::format(
        " | park: loops with the park call JIT {} native {} (self-loops left "
        "alone {}); waits ended while spinning {}, long waits {}, yields to a "
        "ready fiber {}, sleeps {} ({:.1f} ms parked, {:.0f} us each), "
        "not parked (global lock held) {}",
        lj, ln, rj, sh, lg, y, sl, ms, sl ? ms * 1000.0 / sl : 0.0, dc);
  }
  XELOGI("{}", line);
}

}  // namespace xps360_xd
}  // namespace xe

#endif  // XENIA_BASE_XPS360_XD_H_
