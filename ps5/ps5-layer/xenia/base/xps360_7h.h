/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * 7h: loading at PS5 speed. Edge's storage-timing model (vfs/device.cc,       *
 *    upstream 5e9eae601 / e987fd7f5, 2026-09-17) charges every read of the   *
 *    launched title's storage a fake 360 drive cost (6 ms a seek + 35 MB/s). *
 *    Upstream added it for ONE title, UEFA Champions League 2006-2007, whose *
 *    loader breaks when a read completes instantly (cube textures lose their *
 *    sharing, physical memory runs out at match load). Every other game just *
 *    loads at drive speed (DOA4: 92 s of fake drive time in a 275 s session, *
 *    5.6 s of real host reads). The reference and canary have no model.      *
 *    -> storage_request_timing defaults to false (host speed for all games); *
 *    the model stays on only for the titles below (or storage_request_timing *
 *    = true in a toml).                                                      *
 ******************************************************************************
 */
#pragma once

#include <atomic>
#include <cstdint>

namespace xe {
namespace x7h {

// Title ID of the running 360 title, set where the emulator reads it from the
// xex (emulator.cc), read by DriveTiming::Reserve.
inline std::atomic<uint32_t> title_id{0};

// Titles whose loaders need reads to take real drive time.
inline bool TitleNeedsDriveModel(uint32_t id) {
  switch (id) {
    case 0x45410811:  // UEFA Champions League 2006-2007 (upstream's reason)
      return true;
    default:
      return false;
  }
}

inline bool DriveModelOn(bool storage_request_timing) {
  return storage_request_timing ||
         TitleNeedsDriveModel(title_id.load(std::memory_order_relaxed));
}

}  // namespace x7h
}  // namespace xe
