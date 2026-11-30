/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/vfs/device.h"

#include <algorithm>

#include "xenia/base/clock.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/xps360_7e.h"  // XPS360 7e include
#include "xenia/base/xps360_7h.h"  // XPS360 7h include

DEFINE_bool(ps5_7e_drive_guard, true,
            "XPS360 7e: when a synchronous read parked its guest thread behind "
            "other requests of the storage-timing model (>= "
            "ps5_7e_drive_queue_ms), requests complete at their own cost "
            "instead of queueing. false = Edge's model unchanged.",
            "XPS360");
DEFINE_uint32(ps5_7e_drive_queue_ms, 33,
              "XPS360 7e: queue wait of a synchronous read that engages the "
              "drive guard (and the park / wait log lines).",
              "XPS360");

DEFINE_bool(storage_request_timing, false,
            "Make reads from the launched title's storage take as long as a "
            "console drive would. Disable to read at host speed. XPS360 7h: "
            "off by default (host speed); titles that need it are listed in "
            "base/xps360_7h.h and keep it on.",
            "Storage");

namespace xe {
namespace vfs {

namespace {
// Positioning and rotational latency, unscaled since scaling reopens the races.
constexpr double kSeekMs = 6.0;
// A 360 hard disk, which is what installed content is read from.
constexpr double kBytesPerMs = 35000.0;
// Caps the backlog so a mis-modeled title runs slow rather than compounding.
// Must stay above the cost of one large request, around a second.
constexpr double kMaxQueuedAheadMs = 4000.0;
}  // namespace

#include "xenia/vfs/xps360_drive_7e.inc"  // XPS360 7e drive meter

void DriveTiming::Configure() { enabled_ = true; }

uint64_t DriveTiming::Reserve(const Entry* entry, uint64_t offset,
                              size_t length) {
  if (!enabled_ ||
      !x7h::DriveModelOn(cvars::storage_request_timing)) {  // XPS360 7h title
    return 0;
  }

  std::lock_guard<std::mutex> lock(lock_);
  const bool seek = entry != head_entry_ || offset != head_offset_;
  head_entry_ = entry;
  head_offset_ = offset + length;
  const double ms = (seek ? kSeekMs : 0.0) + double(length) / kBytesPerMs;

  const double now = double(Clock::QueryHostUptimeMillis());
  // Past the cap this moves the queue backwards, deliberately dropping what an
  // in-flight request still had reserved.
  const double start =
      std::min(std::max(now, free_at_ms_), now + kMaxQueuedAheadMs);
  free_at_ms_ = start + ms;
  // XPS360 7e drive book: meter + guard (the model's queue stays as before,
  // the guard only changes the completion handed back).
  return x7e_drive::Book(entry, offset, length, seek, now, start, ms,
                         free_at_ms_);
}

Device::Device(const std::string_view mount_path) : mount_path_(mount_path) {}
Device::~Device() = default;

}  // namespace vfs
}  // namespace xe
