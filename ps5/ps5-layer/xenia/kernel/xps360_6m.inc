// XPS360 6m: slow offloaded host I/O calls, explained (see xps360_6m.h).
// Included by guest_scheduler.cc right after xps360_6c.inc, inside namespace
// xe::kernel. Headers (sys/resource.h, time.h, xps360_6m.h) and the PS5
// affinity import are at the top of guest_scheduler.cc ("XPS360 6m include").
//
// RunBlockingCall brackets every call with Begin/End. Begin clears the
// worker's tag and, with ps5_6m_io_probe, samples thread CPU time + rusage
// (2 syscalls on the I/O worker, never on a guest CPU or the GPU thread). End
// logs "XPS360 6m slow I/O:" for a call over ps5_6m_slow_io_ms: the phases
// XFile marked, CPU time vs wall (a thread that waited for a core has wall >>
// cpu and involuntary switches; a sleep in the kernel has voluntary ones), page
// faults, the worker's affinity, and what the JIT offload was doing then.

namespace x6m {

struct Probe {
  bool on = false;
  timespec cpu0{};
  struct rusage ru0 {};
};

static std::atomic<uint32_t> s_slow_lines{0};
static std::atomic<uint64_t> s_calls{0}, s_slow{0};

static void Begin(Probe& p) {
  CurrentTag() = Tag{};
  p.on = cvars::ps5_6m_io_probe;
  if (!p.on) {
    return;
  }
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &p.cpu0);
  getrusage(RUSAGE_THREAD, &p.ru0);
}

static void End(Probe& p, uint64_t started, uint64_t finished,
                uint64_t queued_for) {
  {  // XPS360 7e host reads: the host read of every guest read
    const Tag& t7 = CurrentTag();
    if (t7.op && t7.op[0] != 'w' && x6c::g_tpus > 0.0) {
      const uint64_t us = uint64_t(double(t7.host) / x6c::g_tpus);
      xe::x7e::host_reads.fetch_add(1, std::memory_order_relaxed);
      xe::x7e::host_read_bytes.fetch_add(t7.bytes, std::memory_order_relaxed);
      xe::x7e::host_read_us.fetch_add(us, std::memory_order_relaxed);
      xe::x7e::Max(xe::x7e::host_read_max_us, us);
    }
  }
  if (!p.on) {
    return;
  }
  s_calls.fetch_add(1, std::memory_order_relaxed);
  const double tpms = x6c::g_tpus * 1000.0;
  const double wall_ms = (finished - started) / tpms;
  if (wall_ms < double(cvars::ps5_6m_slow_io_ms)) {
    return;
  }
  s_slow.fetch_add(1, std::memory_order_relaxed);
  timespec cpu1{};
  struct rusage ru1 {};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu1);
  getrusage(RUSAGE_THREAD, &ru1);
  const double cpu_ms = (cpu1.tv_sec - p.cpu0.tv_sec) * 1000.0 +
                        (cpu1.tv_nsec - p.cpu0.tv_nsec) / 1e6;
  const Tag& t = CurrentTag();
  size_t pool_busy = 0, pool_queue = 0, pool_threads = 0;
  {
    std::lock_guard<std::mutex> lock(x6c::p_lock);
    pool_busy = x6c::p_busy;
    pool_queue = x6c::p_queue->size();
    pool_threads = x6c::p_threads->size();
  }
  uint64_t affinity = 0;
#if XE_PLATFORM_PS5
  scePthreadGetaffinity(pthread_self(), &affinity);
#endif
  const uint32_t n = s_slow_lines.fetch_add(1, std::memory_order_relaxed) + 1;
  if (n > 120 && (n & 31)) {
    return;
  }
  XELOGW(
      "XPS360 6m slow I/O #{}: {} {} B{}: wall {:.1f} ms (queued {:.2f}), "
      "cpu {:.1f} ms; file lock {:.1f}, edge pages {:.1f}, host call {:.1f}, "
      "callbacks {:.1f}, rest {:.1f} ms; faults minor {} major {}, switches "
      "voluntary {} involuntary {}, blocks in {} out {}; affinity {:X}; JIT "
      "offload: fibers parked {}, pool busy {} queued {} threads {}; slow "
      "{} of {} calls",
      n, t.op ? t.op : "other", t.bytes, t.physical ? " (physical)" : "",
      wall_ms, queued_for / tpms, cpu_ms, t.lock / tpms, t.edge / tpms,
      t.host / tpms, t.cb / tpms,
      std::max(0.0, wall_ms - (t.lock + t.edge + t.host + t.cb) / tpms),
      ru1.ru_minflt - p.ru0.ru_minflt, ru1.ru_majflt - p.ru0.ru_majflt,
      ru1.ru_nvcsw - p.ru0.ru_nvcsw, ru1.ru_nivcsw - p.ru0.ru_nivcsw,
      ru1.ru_inblock - p.ru0.ru_inblock, ru1.ru_oublock - p.ru0.ru_oublock,
      affinity, x6c::g_off_now.load(std::memory_order_relaxed), pool_busy,
      pool_queue, pool_threads, s_slow.load(std::memory_order_relaxed),
      s_calls.load(std::memory_order_relaxed));
}

}  // namespace x6m
