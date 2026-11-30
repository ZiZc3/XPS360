// XPS360 S5 meter (S5-AGC-PLAN.md step 0). Included by
// vulkan_command_processor.cc at global scope before xps360_a5_replay.inc
// (patch section S5; A5's swap hook calls Report).
//
// What an AGC / raw-PM4 fast path could save at most: the CPU time Mesa RADV
// spends turning our recorded commands into PM4 (the DeferredCommandBuffer
// replay into a VkCommandBuffer on the GPU Submit thread) and the submission
// itself (RADV's ring copy + sceAgcDriverSubmitDcb). Both run on the GPU
// Submit thread; the GPU Commands thread (Xenos translation, the frame's
// limit) is shown next to them. Measures only, changes nothing.
// Off: ps5_s5_meter = false.

DEFINE_bool(ps5_s5_meter, true,  // XPS360 S5 meter cvar
            "XPS360 S5: every 10 s log the GPU Submit thread's time in Mesa "
            "command recording and in vkQueueSubmit per frame (the most an "
            "AGC fast path could save). Measures only.",
            "XPS360");

namespace xe {
namespace gpu {
namespace vulkan {
namespace xps360_s5 {

std::atomic<uint64_t> record_ticks{0}, submit_ticks{0}, submits{0};

struct Scope {
  explicit Scope(std::atomic<uint64_t>& acc)
      : acc_(cvars::ps5_s5_meter ? &acc : nullptr),
        t0_(acc_ ? xps360_stats::Ticks() : 0) {}
  ~Scope() {
    if (acc_) {
      acc_->fetch_add(xps360_stats::Ticks() - t0_, std::memory_order_relaxed);
    }
  }
  std::atomic<uint64_t>* acc_;
  uint64_t t0_;
};

// GPU thread, once a swap.
void Report() {
  if (!cvars::ps5_s5_meter) {
    return;
  }
  static uint32_t frames = 0;
  static uint64_t p_rec = 0, p_sub = 0, p_n = 0, p_exec = 0;
  static auto last = std::chrono::steady_clock::now();
  ++frames;
  const auto now = std::chrono::steady_clock::now();
  if (now - last < std::chrono::seconds(10)) {
    return;
  }
  last = now;
  const double tpm = double(xe::Clock::host_tick_frequency_platform()) / 1000.0;
  const uint64_t rec = record_ticks.load(std::memory_order_relaxed);
  const uint64_t sub = submit_ticks.load(std::memory_order_relaxed);
  const uint64_t n = submits.load(std::memory_order_relaxed);
  const uint64_t exec =
      xps360_stats::cp_exec_ticks.load(std::memory_order_relaxed);
  const double f = double(std::max<uint32_t>(frames, 1));
  XELOGI(
      "XPS360 S5 meter: per frame over the last 10 s ({} frames): Mesa "
      "command recording {:.2f} ms + vkQueueSubmit {:.2f} ms ({:.1f} "
      "submissions) on the GPU Submit thread; GPU Commands thread busy "
      "{:.2f} ms (Xenos translation - an AGC path does not remove it)",
      frames, double(rec - p_rec) / tpm / f, double(sub - p_sub) / tpm / f,
      double(n - p_n) / f, double(exec - p_exec) / tpm / f);
  p_rec = rec;
  p_sub = sub;
  p_n = n;
  p_exec = exec;
  frames = 0;
}

}  // namespace xps360_s5
}  // namespace vulkan
}  // namespace gpu
}  // namespace xe
