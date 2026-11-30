/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 ui5: the in-game Guide's pause (ps5_guide_pause), the way XPSemu's  *
 * quick menu pauses: the guest CPUs park at a safe point (between fibers,    *
 * GuestScheduler::RunLoop), the guest clock stands still (Clock::            *
 * Xps360FreezeGuestClock: mftb / system time continue from where they were, *
 * no jump), no vblank interrupts (GraphicsSystem::MarkVblank) and the audio  *
 * pump stops (AudioSystem::Pause; the PS5 port plays silence). The GPU       *
 * thread idles by itself (no guest work arrives). Off = one relaxed load per *
 * dispatch-loop pass and per vblank.                                          *
 ******************************************************************************
 */

#ifndef XENIA_BASE_XPS360_PAUSE_H_
#define XENIA_BASE_XPS360_PAUSE_H_

#include <atomic>
#include <cstdint>

namespace xe::xps360_pause {

// 1 while the game is paused (set by app_ps5/xps360_main.cc GuidePause).
inline std::atomic<uint32_t> paused{0};
// Guest dispatch loops started, and how many sit parked now.
inline std::atomic<int32_t> loops{0};
inline std::atomic<int32_t> parked{0};

}  // namespace xe::xps360_pause

#endif  // XENIA_BASE_XPS360_PAUSE_H_
