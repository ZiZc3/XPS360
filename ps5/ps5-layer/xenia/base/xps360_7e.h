/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * 7e: loading / streaming hitches, measured (patch section 7e).               *
 *  - Edge's storage-timing model (vfs/device.cc, storage_request_timing):     *
 *    a 360 hard disk, 6 ms a seek + 35 MB/s, ONE queue per device. A read    *
 *    completes only when every request booked before it would have. The     *
 *    guest thread of a synchronous read parks until then (the 6c slow-frame *
 *    line counts that as "delay", not "I/O"; the host read is ~1 ms).        *
 *    Meter: vfs/xps360_drive_7e.inc. Guard (ps5_7e_drive_guard, detector):   *
 *    engages the first time a synchronous read parks >= ps5_7e_drive_queue_ms*
 *    behind OTHER requests; then a request completes at now + its own cost  *
 *    (seek + transfer): never sooner than the drive could do that one        *
 *    request (the model's purpose, UEFA CL 06-07), but not behind others.  *
 *  - Host read time of every guest read (kernel/xps360_6m.inc End).          *
 *  - XMA decode on guest threads (use_dedicated_xma_thread off).            *
 *  - Texture work on the GPU thread for the stutter line (xps360_stats.h).   *
 ******************************************************************************
 */
#pragma once

#include <atomic>
#include <cstdint>
#include <string>

#include "xenia/base/clock.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"

DECLARE_bool(ps5_7e_drive_guard);
DECLARE_uint32(ps5_7e_drive_queue_ms);

namespace xe {
namespace x7e {

inline void Max(std::atomic<uint64_t>& m, uint64_t v) {
  uint64_t o = m.load(std::memory_order_relaxed);
  while (v > o &&
         !m.compare_exchange_weak(o, v, std::memory_order_relaxed)) {
  }
}

inline double TicksPerMs() {
  static const double tpm =
      double(xe::Clock::host_tick_frequency_platform()) / 1000.0;
  return tpm;
}

// One booking of the drive model, as Reserve made it on this host thread.
struct DriveReq {
  double own_ms = 0.0;    // seek + transfer of this request alone
  double queue_ms = 0.0;  // waiting behind requests booked before it
  uint32_t bytes = 0;
  bool valid = false;
};
inline thread_local DriveReq tl_last;
// Read and clear right after ReserveDriveTime (before any fiber switch).
inline DriveReq TakeLast() {
  DriveReq r = tl_last;
  tl_last = DriveReq{};
  return r;
}

// 7e2 (user, 2026-11-19): a general speed-up, so ON from the start for every
// game (no detector): each request completes at its own drive cost, never
// queued behind others. ps5_7e_drive_guard=false restores Edge's queue.
inline std::atomic<bool> guard_engaged{true};
inline std::atomic<uint64_t> park_count{0}, park_us{0}, park_max_us{0},
    park_queue_us{0};
inline std::atomic<uint32_t> park_lines{0};

// A synchronous read's park on the model (AwaitDriveTime), measured; the
// guard's detector.
template <typename Fn>
inline void SyncPark(const DriveReq& req, uint64_t deadline_ms,
                     const std::string& name, Fn&& await) {
  if (!deadline_ms || !req.valid) {
    await();
    return;
  }
  const uint64_t t0 = xe::Clock::host_tick_count_platform();
  await();
  const double parked_ms =
      double(xe::Clock::host_tick_count_platform() - t0) / TicksPerMs();
  const uint64_t us = uint64_t(parked_ms * 1000.0);
  park_count.fetch_add(1, std::memory_order_relaxed);
  park_us.fetch_add(us, std::memory_order_relaxed);
  park_queue_us.fetch_add(uint64_t(req.queue_ms * 1000.0),
                          std::memory_order_relaxed);
  Max(park_max_us, us);
  const double limit = double(cvars::ps5_7e_drive_queue_ms);
  if (parked_ms >= limit &&
      park_lines.fetch_add(1, std::memory_order_relaxed) < 24) {
    XELOGI(
        "XPS360 7e drive park: a synchronous {} KB read of '{}' parked its "
        "thread {:.1f} ms (own cost {:.1f} ms, booked {:.1f} ms behind other "
        "requests){}",
        req.bytes >> 10, name, parked_ms, req.own_ms, req.queue_ms,
        guard_engaged.load(std::memory_order_relaxed) ? "; guard engaged"
                                                      : "");
  }
  if (cvars::ps5_7e_drive_guard && req.queue_ms >= limit &&
      parked_ms >= limit &&
      !guard_engaged.exchange(true, std::memory_order_relaxed)) {
    XELOGI(
        "XPS360 7e drive guard engaged: reason a synchronous {} KB read of "
        "'{}' parked its guest thread {:.1f} ms, {:.1f} ms of it behind other "
        "requests (its own drive cost {:.1f} ms, host read ~1 ms); from now a "
        "request completes at its own cost, not behind others",
        req.bytes >> 10, name, parked_ms, req.queue_ms, req.own_ms);
  }
}

// Host read time of guest reads (kernel/xps360_6m.inc End).
inline std::atomic<uint64_t> host_reads{0}, host_read_bytes{0},
    host_read_us{0}, host_read_max_us{0};

// XMA decode run inline on the guest thread that kicked the context.
inline std::atomic<uint64_t> xma_calls{0}, xma_us{0}, xma_max_us{0};
inline std::atomic<uint32_t> xma_lines{0};
inline std::atomic<uint64_t> xma_last_log{0};
template <typename Fn>
inline void XmaDecode(uint32_t context_id, Fn&& work) {
  const uint64_t t0 = xe::Clock::host_tick_count_platform();
  work();
  const uint64_t t1 = xe::Clock::host_tick_count_platform();
  const double ms = double(t1 - t0) / TicksPerMs();
  const uint64_t us = uint64_t(ms * 1000.0);
  xma_calls.fetch_add(1, std::memory_order_relaxed);
  xma_us.fetch_add(us, std::memory_order_relaxed);
  Max(xma_max_us, us);
  if (ms >= 8.0 && xma_lines.fetch_add(1, std::memory_order_relaxed) < 16) {
    XELOGI("XPS360 7e slow xma decode: context {} took {:.1f} ms on the guest "
           "thread that kicked it",
           context_id, ms);
  }
  uint64_t last = xma_last_log.load(std::memory_order_relaxed);
  const uint64_t every = uint64_t(TicksPerMs() * 10000.0);
  if (t1 - last >= every &&
      xma_last_log.compare_exchange_strong(last, t1,
                                           std::memory_order_relaxed)) {
    if (last) {
      const uint64_t calls = xma_calls.exchange(0, std::memory_order_relaxed);
      const uint64_t total = xma_us.exchange(0, std::memory_order_relaxed);
      const uint64_t mx = xma_max_us.exchange(0, std::memory_order_relaxed);
      const double secs = double(t1 - last) / (TicksPerMs() * 1000.0);
      XELOGI("XPS360 7e xma ({:.0f} s): {} decodes on guest threads, {:.1f} "
             "ms total ({:.2f} ms/s), longest {:.2f} ms",
             secs, calls, total / 1000.0, total / 1000.0 / secs, mx / 1000.0);
    }
  }
}

}  // namespace x7e
}  // namespace xe
