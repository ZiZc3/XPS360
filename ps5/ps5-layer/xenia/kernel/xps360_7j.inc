// XPS360 7j: where a guest CPU's "system / wait" time goes (GTA IV CPU 0:
// 28.6 % of the profile sat at one libkernel syscall return). Included by
// guest_scheduler.cc (patch section 7j) inside namespace xe::kernel, after
// xps360_6c.inc (uses x6c::g_tpus). Counters only, with
// guest_scheduler_stats (on by default); one line a second:
//   "XPS360 7j sched: cpu N park P ms/s (K parks, wake latency L us) spin S
//    ms/s repoll R/s T ms/s | ..."  per guest CPU
//   "XPS360 7j re-readies/s (fruitless = blocked again within 20 us): ..."
// park  = dispatch thread asleep in the kernel (nothing ready on that CPU)
// spin  = the 4b idle spin before parking
// wake latency = a waker's ready_event Set to the parked thread running again
// re-ready reasons: a parked fiber taken off the blocked list by a re-poll:
//   timer/thread/obj = ungated single-object waits by type, delay = alertable
//   delay, multi = untracked multi-wait, fence, none = no object (spin-yield,
//   I/O, socket), force = 64 ms backstop, epoch = its object was signalled,
//   deadline = timeout, apc = an APC is pending.

namespace x7j {
constexpr int kCpus = 8;
constexpr int kReasons = 12;
static const char* const kReasonNames[kReasons] = {
    "timer", "thread", "obj",   "delay",    "multi", "fence",
    "none",  "force",  "epoch", "deadline", "apc",   "?"};
struct alignas(64) PerCpu {
  std::atomic<uint64_t> park_ticks{0};
  std::atomic<uint64_t> parks{0};
  std::atomic<uint64_t> spin_ticks{0};
  std::atomic<uint64_t> wake_tick{0};  // stamped by the waker that Set()s
  std::atomic<uint64_t> lat_ticks{0};
  std::atomic<uint64_t> lat_n{0};
  std::atomic<uint64_t> repoll_n{0};
  std::atomic<uint64_t> repoll_ticks{0};
};
static PerCpu g_cpu[kCpus];
static std::atomic<uint64_t> g_rr[kReasons];
static std::atomic<uint64_t> g_fruit[kReasons];
static std::atomic<uint64_t> g_set_n{0}, g_set_ticks{0};
static std::atomic<uint64_t> g_fifo_kept{0};  // 7j fifo skip: kept parked
static uint64_t g_last_report = 0;

inline uint64_t Now() { return Clock::host_tick_count_raw(); }
inline void Add(std::atomic<uint64_t>& c, uint64_t v) {
  c.fetch_add(v, std::memory_order_relaxed);
}
}  // namespace x7j

// Why RereadyBlocked takes |t| off the blocked list (under the CPU lock).
static int X7jReason(XThread* t, bool force_all, uint64_t now_ms) {
  auto& l = t->scheduler_links();
  if (!l.wait_gated) {
    if (XObject* o = t->cooperative_wait_object()) {
      switch (o->type()) {
        case XObject::Type::Timer:
          return 0;
        case XObject::Type::Thread:
          return 1;
        default:
          return 2;
      }
    }
    switch (static_cast<XThread::CooperativeWaitKind>(l.wait_kind)) {
      case XThread::CooperativeWaitKind::kDelay:
        return 3;
      case XThread::CooperativeWaitKind::kMultiAny:
      case XThread::CooperativeWaitKind::kMultiAll:
        return 4;
      case XThread::CooperativeWaitKind::kFence:
        return 5;
      default:
        return 6;
    }
  }
  if (force_all) return 7;
  if (XObject* o = t->cooperative_wait_object()) {
    if (o->cooperative_signal_epoch() != l.wait_epoch) return 8;
  } else if (l.wait_gate_count &&
             t->cooperative_wait_set_epoch() != l.wait_epoch) {
    return 8;
  }
  if (l.wait_deadline_ms && now_ms >= l.wait_deadline_ms) return 9;
  return 10;
}

// XPS360 7j fifo skip (ps5_7j_fifo_skip, on): a gated waiter on a
// semaphore, mutant or auto-reset event whose object was signalled but which
// is not first in the object's FIFO line. Its own poll would fail at
// CooperativeMayAcquire (xobject.cc, checked before the host wait) and park it
// again with the epoch it read before that check; this does the same here
// without the fiber switch, the poll and the re-block. |epoch| is read before
// the FIFO check, so a later signal or a front waiter leaving (Remove bumps
// the epoch for semaphores and mutants) differs from it and re-readies it on
// the next pass, as for the fiber's own re-park. Manual-reset events (pulse
// epoch) and multi-waits are never kept. Returns true = keep it parked.
static inline bool X7jFifoKeep(XThread* t, XObject* obj, uint32_t* epoch) {
  if (!cvars::ps5_7j_fifo_skip || !obj) return false;
  switch (obj->type()) {
    case XObject::Type::Event:
    case XObject::Type::Semaphore:
    case XObject::Type::Mutant:
      break;
    default:
      return false;
  }
  const uint32_t e = obj->cooperative_signal_epoch();
  if (obj->Xps360CooperativeMayAcquire(t)) return false;
  *epoch = e;
  if (cvars::guest_scheduler_stats) x7j::Add(x7j::g_fifo_kept, 1);
  return true;
}

static inline void X7jNoteReready(XThread* t, bool force_all,
                                  uint64_t now_ms) {
  if (!cvars::guest_scheduler_stats) return;
  const int r = X7jReason(t, force_all, now_ms);
  x7j::Add(x7j::g_rr[r], 1);
  t->scheduler_links().x7j_reason = uint8_t(r + 1);
}

// At BlockCurrentThread entry: a fiber a re-poll readied that blocks again
// after running < 20 us found nothing (a fruitless re-poll).
static inline void X7jNoteBlock(XThread* self) {
  auto& l = self->scheduler_links();
  if (!l.x7j_reason) return;
  const int r = l.x7j_reason - 1;
  l.x7j_reason = 0;
  if (l.x6c_run_start &&
      double(x7j::Now() - l.x6c_run_start) < 20.0 * x6c::g_tpus) {
    x7j::Add(x7j::g_fruit[r], 1);
  }
}

static inline uint64_t X7jParkBegin() {
  return cvars::guest_scheduler_stats ? x7j::Now() : 0;
}
static inline void X7jParkEnd(int cpu, uint64_t t0) {
  if (!t0 || cpu < 0 || cpu >= x7j::kCpus) return;
  auto& c = x7j::g_cpu[cpu];
  const uint64_t now = x7j::Now();
  x7j::Add(c.park_ticks, now - t0);
  x7j::Add(c.parks, 1);
  const uint64_t w = c.wake_tick.exchange(0, std::memory_order_relaxed);
  if (w > t0 && w <= now) {
    x7j::Add(c.lat_ticks, now - w);
    x7j::Add(c.lat_n, 1);
  }
}
static inline void X7jSpin(int cpu, uint64_t ticks) {
  if (cpu >= 0 && cpu < x7j::kCpus) x7j::Add(x7j::g_cpu[cpu].spin_ticks, ticks);
}
static inline void X7jRepoll(int cpu, uint64_t t0) {
  if (!t0 || cpu < 0 || cpu >= x7j::kCpus) return;
  x7j::Add(x7j::g_cpu[cpu].repoll_n, 1);
  x7j::Add(x7j::g_cpu[cpu].repoll_ticks, x7j::Now() - t0);
}
// Around ready_event->Set() of a parked CPU (the waker's system call).
static inline uint64_t X7jWakeBegin(int cpu) {
  if (!cvars::guest_scheduler_stats || cpu < 0 || cpu >= x7j::kCpus) return 0;
  const uint64_t t = x7j::Now();
  uint64_t zero = 0;
  x7j::g_cpu[cpu].wake_tick.compare_exchange_strong(
      zero, t, std::memory_order_relaxed);
  return t;
}
static inline void X7jWakeEnd(uint64_t t0) {
  if (!t0) return;
  x7j::Add(x7j::g_set_n, 1);
  x7j::Add(x7j::g_set_ticks, x7j::Now() - t0);
}

static void X7jReport() {
  const uint64_t now = x7j::Now();
  const uint64_t last = x7j::g_last_report;
  x7j::g_last_report = now;
  if (!last) {
    return;
  }
  const double tpus = x6c::g_tpus > 0.0 ? x6c::g_tpus : 1.0;
  const double secs = double(now - last) / (tpus * 1e6);
  if (secs <= 0.0) return;
  auto take = [](std::atomic<uint64_t>& v) {
    return v.exchange(0, std::memory_order_relaxed);
  };
  std::string s;
  for (int i = 0; i < 6; ++i) {
    auto& c = x7j::g_cpu[i];
    const uint64_t park = take(c.park_ticks), parks = take(c.parks),
                   spin = take(c.spin_ticks), lat = take(c.lat_ticks),
                   lat_n = take(c.lat_n), rp = take(c.repoll_n),
                   rpt = take(c.repoll_ticks);
    s += fmt::format(
        " | cpu {} park {:.0f} ms/s ({:.0f} parks, wake latency {:.1f} us) "
        "spin {:.0f} ms/s repoll {:.0f}/s {:.2f} ms/s",
        i, double(park) / tpus / 1000.0 / secs, double(parks) / secs,
        lat_n ? double(lat) / tpus / double(lat_n) : 0.0,
        double(spin) / tpus / 1000.0 / secs, double(rp) / secs,
        double(rpt) / tpus / 1000.0 / secs);
  }
  const uint64_t sn = take(x7j::g_set_n), st = take(x7j::g_set_ticks);
  XELOGI("XPS360 7j sched: wake Set {:.0f}/s avg {:.1f} us{}",
         double(sn) / secs, sn ? double(st) / tpus / double(sn) : 0.0, s);
  std::string r;
  for (int k = 0; k < x7j::kReasons; ++k) {
    const uint64_t n = take(x7j::g_rr[k]), f = take(x7j::g_fruit[k]);
    if (n || f) {
      r += fmt::format(" {} {:.0f} ({:.0f})", x7j::kReasonNames[k],
                       double(n) / secs, double(f) / secs);
    }
  }
  XELOGI("XPS360 7j re-readies/s (fruitless = blocked again within 20 us):{}; "
         "fifo skip {}: {:.0f}/s kept parked (not first in line)",
         r, cvars::ps5_7j_fifo_skip ? "on" : "off",
         double(take(x7j::g_fifo_kept)) / secs);
}
