// XPS360 6m: where an offloaded host I/O call spends its time. Fresh Halo 3
// with ps5_jit_offload stalled ~20 s at the level load: its ASYNC_IO thread's
// host calls took ~960 ms each (1919 / 480 / 320 = multiples of one ~960 ms
// step) where the same load without offload took 17-45 ms per call. The I/O
// worker (GuestScheduler::RunBlockingCall) times each call; XFile marks the
// phases of a read / write here (thread-local, the worker's own), so a slow
// call says: file lock wait, resolve-output pages (edge pages / callbacks,
// may wait for the GPU), the host syscall itself, thread CPU time, faults and
// context switches (CPU starvation vs a sleep in the kernel).
#pragma once

#include <cstdint>

#include "xenia/base/clock.h"

namespace xe {
namespace kernel {
namespace x6m {

struct Tag {
  const char* op = nullptr;  // "read", "write", "scatter", null = other
  uint32_t bytes = 0;
  uint64_t lock = 0;   // raw ticks: waiting for the file lock
  uint64_t edge = 0;   // read: resolve-output edge pages before the read
  uint64_t host = 0;   // the host read / write itself
  uint64_t cb = 0;     // physical-memory callbacks (global lock + resolves)
  bool physical = false;
};

inline Tag& CurrentTag() {
  static thread_local Tag tag;
  return tag;
}

// Adds the scope's raw ticks to |slot|.
class Span {
 public:
  explicit Span(uint64_t& slot)
      : slot_(slot), t0_(Clock::host_tick_count_raw()) {}
  ~Span() { slot_ += Clock::host_tick_count_raw() - t0_; }
  Span(const Span&) = delete;
  Span& operator=(const Span&) = delete;

 private:
  uint64_t& slot_;
  uint64_t t0_;
};

inline void Mark(const char* op, uint32_t bytes) {
  Tag& t = CurrentTag();
  t.op = op;
  t.bytes = bytes;
}

}  // namespace x6m
}  // namespace kernel
}  // namespace xe
