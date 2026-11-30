// XPS360 6h: background work during play (REFERENCE-STUTTER-STUDY.md item 3).
// The AOT pacer (app_ps5/xps360_precompile.cc) knows whether the game is
// loading or playing and how busy way 3 is; in play, way 3 and the JIT bulk
// (kernel/xps360_6c.inc) share ps5_bg_play_cap threads. The pacer publishes
// how many bulk compiles may run at once; the bulk threads count themselves.
#ifndef XENIA_BASE_XPS360_BG_H_
#define XENIA_BASE_XPS360_BG_H_

#include <atomic>

namespace xps360_bg {
// Bulk JIT compiles allowed at once (no cap until the pacer says otherwise).
inline std::atomic<int> bulk_allowed{64};
// Bulk JIT compiles running now (changed under the 6c ahead lock).
inline int bulk_active = 0;
inline bool BulkMayRun() {
  return bulk_active < bulk_allowed.load(std::memory_order_relaxed);
}
// XPS360 bjt: the pacer's phase (-1 = no pacer step yet; 0 boot (no frame),
// 1 loading, 2 play, 3 guest busy, 4 load unknown) and the frame-time
// governor's compile hold, for the boot JIT window (kernel/xps360_6c.inc).
inline std::atomic<int> phase{-1};
inline std::atomic<bool> gov_hold{false};
}  // namespace xps360_bg

#endif  // XENIA_BASE_XPS360_BG_H_
