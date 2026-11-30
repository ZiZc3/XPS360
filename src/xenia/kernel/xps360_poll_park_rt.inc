// XPS360 xd4 (ps5_poll_park): the park helper poll loops call on their
// loop-back path (cpu/ppc/xps360_poll_park.inc instruments them; the JIT
// reaches this through xps360_poll_park_handler, way 3 through
// xps360_way3_poll_park). Included by guest_scheduler.cc.
//
// One wait = one episode, kept per guest context: calls closer together than
// kGapUs belong to the same wait, a context change or a gap starts a new one.
// Young episodes return at once (the loop spins as before). Once an episode
// has run ps5_poll_park_spin_us:
//  - the fiber holds the global lock: no park (others need that lock; the
//    loop spins exactly as before) - counted as "not parked";
//  - another fiber at this priority or above is ready on this guest CPU: the
//    preempt flag is raised, so the loop's own preempt check at the top of
//    the next iteration switches fibers (the scheduler's safe point, the same
//    one the time slice uses);
//  - otherwise the host thread sleeps ps5_poll_park_us. The sleep is
//    bounded, so progress never depends on a wake-up; a fiber made ready
//    meanwhile waits at most that long (its preempt flag is checked right
//    after).

// Included inside namespace xe::kernel, after ClampPriority; the cvars are
// declared at the top of guest_scheduler.cc.

bool GuestScheduler::Xps360ReadyAtOrAbove(XThread* self) const {
  const int cpu = t_current_cpu;
  if (cpu < 0 || cpu >= kMaxCpus || !self) {
    return false;
  }
  const uint32_t summary =
      cpus_[cpu].ready_summary.load(std::memory_order_relaxed);
  return (summary >> ClampPriority(self->priority())) != 0;
}

namespace {

constexpr uint64_t kXdGapUs = 200;
double g_xd_ticks_per_us = 0.0;
uint64_t g_xd_spin_ticks = 0, g_xd_gap_ticks = 0;

struct XdEpisode {
  const void* context = nullptr;
  uint64_t start = 0, last = 0;
  bool long_wait = false;
};
thread_local XdEpisode t_xd_episode;

void Xps360PollPark(void* raw_context) {
  if (!cvars::ps5_poll_park || !g_xd_spin_ticks) {
    return;  // way-3 code compiled with it on, run with it off: no change
  }
  XdEpisode& ep = t_xd_episode;
  uint64_t now = Clock::host_tick_count_raw();
  if (ep.context != raw_context || now - ep.last > g_xd_gap_ticks) {
    if (ep.context && !ep.long_wait) {
      xps360_xd::park_short.fetch_add(1, std::memory_order_relaxed);
    }
    ep.context = raw_context;
    ep.start = now;
    ep.long_wait = false;
  }
  ep.last = now;
  if (now - ep.start < g_xd_spin_ticks) {
    return;
  }
  if (!ep.long_wait) {
    ep.long_wait = true;
    xps360_xd::park_long.fetch_add(1, std::memory_order_relaxed);
  }
  if (xe::global_critical_region::is_held_by_current_thread()) {
    xps360_xd::park_declined.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  auto* context = static_cast<xe::cpu::ppc::PPCContext*>(raw_context);
  if (XThread* self = XThread::GetCurrentFiberThread()) {
    // At DISPATCH_LEVEL (a DPC, a guest spinlock held) the console does not
    // switch either, and a sleep there would hold up every CPU spinning on
    // that lock: such waits spin on, as before.
    const bool in_user_code =
        self->user_mode() && self->user_mode()->in_user_code;
    if (!in_user_code) {
      auto* kpcr = context->TranslateVirtualGPR<X_KPCR*>(context->r[13]);
      if (kpcr && kpcr->current_irql >= 2) {
        xps360_xd::park_declined.fetch_add(1, std::memory_order_relaxed);
        return;
      }
    }
    GuestScheduler* scheduler = self->kernel_state()->guest_scheduler();
    if (scheduler && scheduler->Xps360ReadyAtOrAbove(self)) {
      context->preempt_requested = 1;  // switched at the loop's preempt check
      xps360_xd::park_yields.fetch_add(1, std::memory_order_relaxed);
      return;
    }
  }
  xe::threading::NanoSleep(int64_t(cvars::ps5_poll_park_us) * 1000);
  const uint64_t after = Clock::host_tick_count_raw();
  xps360_xd::park_sleeps.fetch_add(1, std::memory_order_relaxed);
  xps360_xd::park_sleep_ticks.fetch_add(after - now,
                                        std::memory_order_relaxed);
  ep.last = after;
}

}  // namespace

// From EnsureStarted, with the scheduler's tick calibration.
void Xps360PollParkStart(double ticks_per_us) {
  if (!cvars::ps5_poll_park) {
    return;
  }
  if (ticks_per_us <= 0.0) {
    XELOGW("XPS360 xd4 park: on, but the tick counter did not calibrate - "
           "poll loops keep spinning");
    return;
  }
  g_xd_ticks_per_us = ticks_per_us;
  g_xd_spin_ticks =
      uint64_t(ticks_per_us * std::max<uint32_t>(1, cvars::ps5_poll_park_spin_us));
  g_xd_gap_ticks = uint64_t(ticks_per_us * kXdGapUs);
  xps360_xd::park_ticks_per_us.store(ticks_per_us, std::memory_order_relaxed);
  xps360_xd::park_on.store(true, std::memory_order_relaxed);
  xe::cpu::backend::xps360_poll_park_handler = &Xps360PollPark;
  XELOGI("XPS360 xd4 park: on - poll loops spin {} us, then switch to a ready "
         "fiber or sleep {} us at a time (JIT and way-3 code compiled from "
         "now on; the \"XPS360 xd\" line every 256 swaps counts them)",
         cvars::ps5_poll_park_spin_us, cvars::ps5_poll_park_us);
}
