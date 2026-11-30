// XPS360 8o - mid-frame submits only while frames run late (2026-11-20).
//
// Why (Midnight Club LA 545407F8, logs K:\hydroid-work\tmp\mclub3):
// - The guest render thread (tid 15, 82412F98) spins until guest fences are
//   written. Under zero-copy the 7u hold writes them only after the GPU has
//   finished the draws before them (3140 of 4096 fences held, avg 4-7 ms).
// - Edge records the whole frame into one or two submissions (primary end /
//   guest sync), so the GPU starts only after the GPU Commands thread has
//   translated most of the frame. Frame time = translation + GPU work + tail,
//   not the larger of the two:
//     2x f3778: GPU thread CPU 22.4 ms + GPU 16.8 ms -> 42.3 ms (23.7 fps)
//     1x f3178: GPU thread CPU 21.5 ms + GPU  8.7 ms -> 41.4 ms (24.1 fps)
//   and every frame with CPU + GPU under ~30 ms holds 33.3 ms (30 fps).
// - 3n (ps5_mid_frame_submit_draws) ends the submission every N draws so the
//   GPU works beside the translation, but it is a fixed global switch (off
//   since P0: one frame = one or two submissions is cheaper when frames are
//   on time).
//
// 8o: with ps5_8o_mf_auto the 3n split (same code, same split points: a
// render-target change after N draws, or mid-pass after 1.5 N) runs with
// N = ps5_8o_mf_draws only while frames are late: a guest frame longer than
// the governor's cadence (K display vblanks) + 1/16 with >= 2 N draws engages
// it for the next 600 guest swaps; every further late frame re-arms it.
// Games whose frames are on time never see an extra submission.
// ps5_mid_frame_submit_draws != 0 still wins (fixed 3n, as before).
//
// Correctness: a 3n split is the same as a resolve's split between two draws
// (nothing of the next draw is recorded yet; open render pass, scratch buffer
// and frame checks are 3n's). The 7k texture-watch flush runs before every
// submission, as it does for resolves.

#if XE_PLATFORM_PS5

#include "xenia/base/xps360_vclock.h"

// OFF by default (project rule 2026-11-19: new features land off).
DEFINE_bool(ps5_8o_mf_auto, false,  // XPS360 8o cvars
            "XPS360 8o: end the GPU submission every ps5_8o_mf_draws draws "
            "(3n split points) only while guest frames run late, so the GPU "
            "starts the frame while it is still translated. Off by default.",
            "GPU");
DEFINE_uint32(ps5_8o_mf_draws, 800,
              "XPS360 8o: draws per mid-frame submission while 8o is engaged "
              "(3n split: next render-target change, or mid-pass at 1.5x).",
              "GPU");
DEFINE_uint32(ps5_8o_mf_hold_swaps, 600,
              "XPS360 8o: guest swaps 8o stays engaged after a late frame.",
              "GPU");

namespace xe {
namespace gpu {
namespace vulkan {

uint32_t VulkanCommandProcessor::Xps360MfDraws() const {
  const uint32_t fixed = cvars::ps5_mid_frame_submit_draws;
  if (fixed) {
    return fixed;
  }
  return xps360_8o_engaged_ ? std::max(uint32_t(cvars::ps5_8o_mf_draws), 64u)
                            : 0u;
}

// Once per guest swap (IssueSwap).
void VulkanCommandProcessor::Xps360MfAutoSwap() {
  if (!cvars::ps5_8o_mf_auto) {
    return;
  }
  namespace vc = xe::xps360_vclock;
  const uint64_t now = vc::Ticks();
  const uint64_t draws = xps360_8o_frame_draws_;
  xps360_8o_frame_draws_ = 0;
  ++xps360_8o_swaps_;
  const uint64_t last = xps360_8o_last_swap_;
  xps360_8o_last_swap_ = now;
  if (xps360_8o_engaged_) {
    ++xps360_8o_swaps_engaged_;
  }
  if (last && now > last) {
    uint64_t period = vc::display_period_ticks.load(std::memory_order_relaxed);
    if (!period) {
      period = vc::TickFrequency() / 60;
    }
    const uint32_t k =
        std::max(vc::governor::cadence.load(std::memory_order_relaxed), 1u);
    const uint64_t target = uint64_t(k) * period;
    const uint64_t interval = now - last;
    const uint32_t n = std::max(uint32_t(cvars::ps5_8o_mf_draws), 64u);
    if (interval > target + target / 16 && draws >= uint64_t(n) * 2) {
      ++xps360_8o_late_;
      xps360_8o_until_ = xps360_8o_swaps_ + cvars::ps5_8o_mf_hold_swaps;
      if (!xps360_8o_engaged_) {
        ++xps360_8o_engages_;
        if (xps360_8o_engages_ <= 4 || (xps360_8o_engages_ & 63) == 0) {
          XELOGI("XPS360 8o mid-frame auto engaged: reason guest frame {:.1f} "
                 "ms over the {:.1f} ms target (x{}) with {} draws - splits "
                 "every {} draws for the next {} swaps ({} engages so far)",
                 double(interval) * 1000.0 / double(vc::TickFrequency()),
                 double(target) * 1000.0 / double(vc::TickFrequency()), k,
                 draws, n, uint32_t(cvars::ps5_8o_mf_hold_swaps),
                 xps360_8o_engages_);
        }
      }
    }
  }
  xps360_8o_engaged_ = xps360_8o_swaps_ < xps360_8o_until_;
  // Every ~10 s of swaps at 30 fps.
  if (xps360_8o_swaps_ - xps360_8o_log_swaps_ >= 300) {
    const double swaps = double(xps360_8o_swaps_ - xps360_8o_log_swaps_);
    XELOGI("XPS360 8o mid-frame auto: {} | last {} swaps: engaged {}, late "
           "frames {}; per frame {:.2f} splits at a render-target change, "
           "{:.2f} mid-pass (every {} draws)",
           xps360_8o_engaged_ ? "engaged" : "idle", uint64_t(swaps),
           xps360_8o_swaps_engaged_, xps360_8o_late_,
           double(xps360_mf_at_change_ - xps360_8o_log_change_) / swaps,
           double(xps360_mf_forced_ - xps360_8o_log_forced_) / swaps,
           std::max(uint32_t(cvars::ps5_8o_mf_draws), 64u));
    xps360_8o_log_swaps_ = xps360_8o_swaps_;
    xps360_8o_log_change_ = xps360_mf_at_change_;
    xps360_8o_log_forced_ = xps360_mf_forced_;
    xps360_8o_swaps_engaged_ = 0;
    xps360_8o_late_ = 0;
  }
}

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XE_PLATFORM_PS5
