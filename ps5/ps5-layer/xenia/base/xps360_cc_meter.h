/**
 * XPS360 cc-a: compile-cost meter (ps5_cc_meter, log only), the part the
 * heap's sched_yield wrapper sees (app_ps5/syscall_stats_ps5.cc).
 *
 * A pipeline creation thread takes a slot around its vkCreateGraphicsPipelines
 * call; while it holds it, every sched_yield of that thread (the title heap's
 * arena spin locks yield every 64 tries, PROGRESS 6v; the 6v backoff sleeps
 * are inside the same call) adds its time and a count to the slot. No lock,
 * no allocation, no thread_local (the wrapper runs inside the heap's lock
 * loop). With no slot taken the wrapper pays one relaxed load.
 */
#ifndef XENIA_BASE_XPS360_CC_METER_H_
#define XENIA_BASE_XPS360_CC_METER_H_

#include <pthread.h>

#include <atomic>
#include <cstdint>

namespace xps360_cc {

constexpr int kSlots = 32;
struct Slot {
  std::atomic<uintptr_t> thread{0};
  std::atomic<uint64_t> yield_ticks{0};
  std::atomic<uint32_t> yields{0};
};
inline std::atomic<uint32_t> slots_taken{0};
inline Slot slots[kSlots];

// The creation thread, before its create call. -1: no slot free (not counted).
inline int Enter() {
  const uintptr_t self = uintptr_t(pthread_self());
  for (int i = 0; i < kSlots; ++i) {
    uintptr_t free_slot = 0;
    if (slots[i].thread.load(std::memory_order_relaxed) == 0 &&
        slots[i].thread.compare_exchange_strong(free_slot, self,
                                                std::memory_order_acq_rel)) {
      slots[i].yield_ticks.store(0, std::memory_order_relaxed);
      slots[i].yields.store(0, std::memory_order_relaxed);
      slots_taken.fetch_add(1, std::memory_order_acq_rel);
      return i;
    }
  }
  return -1;
}
// The creation thread, after its create call: what its yields cost.
inline void Leave(int i, uint64_t* yield_ticks, uint32_t* yields) {
  *yield_ticks = 0;
  *yields = 0;
  if (i < 0 || i >= kSlots) return;
  *yield_ticks = slots[i].yield_ticks.load(std::memory_order_relaxed);
  *yields = slots[i].yields.load(std::memory_order_relaxed);
  slots_taken.fetch_sub(1, std::memory_order_acq_rel);
  slots[i].thread.store(0, std::memory_order_release);
}
// The sched_yield wrapper: the calling thread's slot, or null.
inline Slot* Find() {
  if (!slots_taken.load(std::memory_order_relaxed)) return nullptr;
  const uintptr_t self = uintptr_t(pthread_self());
  for (int i = 0; i < kSlots; ++i) {
    if (slots[i].thread.load(std::memory_order_relaxed) == self) {
      return &slots[i];
    }
  }
  return nullptr;
}

}  // namespace xps360_cc

#endif  // XENIA_BASE_XPS360_CC_METER_H_
