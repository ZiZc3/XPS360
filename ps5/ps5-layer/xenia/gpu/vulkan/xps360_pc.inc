// XPS360 pc: pipeline-compile waits (2026-11-20). Included at the end of
// vulkan_pipeline_cache.cc inside namespace xe::gpu::vulkan (patch section
// "pc"); the cvars are defined at file scope by the same section.
//
// Measured offline (tools/pcomp: Edge's translator + host RADV/ACO of the PS5
// Mesa fork, the titles' own .xsh/.xpso; K:\hydroid-work\tmp\pcomp):
//  - our SPIR-V translation is ~1-2 % of a pipeline's cost (0.1-0.4 ms a
//    shader); the driver is the rest: NIR ~79 % (nir_opt_algebraic alone
//    31 %), ACO ~21 % on Halo 3's 1.5 s depth-only VS (42.5k SPIR-V words);
//  - RADV scales linearly over threads (no lock: 5.4x on 6 threads), and the
//    console logs agree (compile ms / frame ms 3-5.6 in bursts);
//  - but a compile on the console takes 1.8-2.1x the host time alone and
//    2.7-3.0x in a burst: the creation threads (700, FIFO, no time slicing at
//    equal priority) share the CPUs with the guest CPUs at the same 700.
// ps5_pc_wait_boost (default OFF): while the GPU thread waits at a
// submission end for its late-bound pipelines (7s), the creation threads run
// at ps5_pc_boost_priority (690: above the guest CPUs and the GPU thread,
// below audio 650 and the 7r JIT hold 640); back to their own priority when
// the wait ends. The guest is waiting for that submission anyway. Same
// pipelines, same order: only the scheduling changes.

namespace {
struct Xps360PcState {
  std::mutex mutex;
  bool on = false;
  int n = 0;
  pthread_t threads[32];
  int restore[32];
  uint64_t t0 = 0;
  uint64_t boosts = 0, boosted_threads = 0, failed = 0;
  uint64_t boosted_ns = 0, max_ns = 0;
  bool told = false;
} xps360_pc;
uint64_t Xps360PcNowNs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}
}  // namespace

bool VulkanPipelineCache::Xps360PcBoost(bool on) {
  if (on && !cvars::ps5_pc_wait_boost) {
    return false;
  }
  std::lock_guard<std::mutex> lock(xps360_pc.mutex);
  if (on) {
    if (xps360_pc.on) {
      return false;
    }
    const int prio = std::min(767, std::max(256, cvars::ps5_pc_boost_priority));
    xps360_pc.n = 0;
    creation_queue_.Xps360ForEachLiveThread([&](xe::threading::Thread* t) {
      if (xps360_pc.n >= 32) {
        return;
      }
      const pthread_t th = reinterpret_cast<pthread_t>(t->native_handle());
      int policy = 0;
      sched_param sp{};
      if (pthread_getschedparam(th, &policy, &sp) != 0) {
        ++xps360_pc.failed;
        return;
      }
      if (sp.sched_priority <= prio) {
        return;  // already at least that high
      }
      if (scePthreadSetprio(th, prio) != 0) {
        ++xps360_pc.failed;
        return;
      }
      xps360_pc.threads[xps360_pc.n] = th;
      xps360_pc.restore[xps360_pc.n] = sp.sched_priority;
      ++xps360_pc.n;
    });
    if (!xps360_pc.told) {
      xps360_pc.told = true;
      XELOGI("XPS360 pc: wait boost on - {} creation threads to priority {} "
             "while a submission waits for its pipelines (from {})",
             xps360_pc.n, prio, xps360_pc.n ? xps360_pc.restore[0] : 0);
    }
    xps360_pc.on = true;
    xps360_pc.t0 = Xps360PcNowNs();
    ++xps360_pc.boosts;
    xps360_pc.boosted_threads += uint64_t(xps360_pc.n);
    return true;
  }
  if (!xps360_pc.on) {
    return false;
  }
  // Only threads still in the pool (a thread that left was joined).
  creation_queue_.Xps360ForEachLiveThread([&](xe::threading::Thread* t) {
    const pthread_t th = reinterpret_cast<pthread_t>(t->native_handle());
    for (int i = 0; i < xps360_pc.n; ++i) {
      if (pthread_equal(xps360_pc.threads[i], th)) {
        scePthreadSetprio(th, xps360_pc.restore[i]);
        break;
      }
    }
  });
  xps360_pc.n = 0;
  xps360_pc.on = false;
  const uint64_t ns = Xps360PcNowNs() - xps360_pc.t0;
  xps360_pc.boosted_ns += ns;
  xps360_pc.max_ns = std::max(xps360_pc.max_ns, ns);
  return true;
}

std::string VulkanPipelineCache::Xps360PcSummary() {
  std::string s;
  if (cvars::ps5_pc_wait_boost) {
    std::lock_guard<std::mutex> lock(xps360_pc.mutex);
    s += fmt::format(
        "; pc boost: {} waits boosted ({:.1f} threads each, {:.0f} ms, "
        "longest {:.1f} ms, {} refused)",
        xps360_pc.boosts,
        xps360_pc.boosts ? double(xps360_pc.boosted_threads) /
                               double(xps360_pc.boosts)
                         : 0.0,
        double(xps360_pc.boosted_ns) / 1e6, double(xps360_pc.max_ns) / 1e6,
        xps360_pc.failed);
  }
  if (cvars::ps5_fast_pipelines) {
    const uint64_t fn = xps360_fast_n_.load(), on = xps360_opt_n_.load();
    s += fmt::format(
        "; 5n fast: {} fast ({:.1f} ms each, worst {:.1f} ms), {} optimized, "
        "{} swapped in",
        fn, fn ? double(xps360_fast_ns_.load()) / double(fn) / 1e6 : 0.0,
        double(xps360_fast_max_ns_.load()) / 1e6, on,
        xps360_opt_swaps_.load());
  }
  return s;
}
