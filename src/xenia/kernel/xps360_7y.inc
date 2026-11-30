// XPS360 7y: a ready fiber held back on a busy guest CPU runs on an idle one.
// Included by guest_scheduler.cc (patch section 7y) inside namespace
// xe::kernel, after xps360_6c.inc (uses x6c:: counters for the report).
//
// Why (NG2 544307D5 Team Ninja intro, fresh first launch): three movie
// players, one strip each. The middle one plays NinjaVI.wmv (WMV3 + WMA Pro
// 5.1), the outer two NinjaVI_Left/Right.wmv (VC-1 + WMA 2). The game puts
// the middle player's first and third thread (F80002C8 / F80002D0) on HW
// thread 4, next to the XAudio2 engine thread F80000A4 (priority 17). On a
// first launch that engine runs as JIT code, slower than on the console or a
// warm launch (CPU 4: 20 % busy fresh vs 4 % warm over the intro's first
// second), so at the moment the players start it held CPU 4 for 60 of 99 ms
// and the middle player's thread sat ready 12.8 + 52.3 ms behind it (the 6y
// guard let it in after 22 ms) while CPUs 1, 3 and 5 idled (park 944-1024
// ms/s). The outer players' threads sat on CPUs 1 and 3, alone. The player
// re-anchors its presentation clock to the stream's sample time (83868130 ->
// 838682A8, every 5th sample), so a late start becomes a permanent offset:
// the middle strip stayed 1-2 frames behind for the whole intro.
//
// On the console that thread would not have waited: the engine's slice is
// short there. Canary and the reference run every guest thread as its own
// host thread, so a ready thread runs as soon as any core is free. Here a
// guest CPU that has nothing to run takes a fiber that has been ready on
// another, busy guest CPU for ps5_7y_steal_us (default 3 ms) - any priority,
// queued fibers only (never a running one: its context is not saved). It
// runs one dispatch on the idle CPU with its PCR's current processor set to
// that CPU (per-processor data stays per processor), then goes home: its
// home (KTHREAD current_cpu = the game's affinity) is never changed, every
// re-ready / requeue lands on the home CPU as before. No pinning (7o stays
// off), nothing on the busy CPU is preempted, a lock holder only gets CPU
// time sooner.
//
// The watchdog (one tick per guest quantum) wakes a parked CPU when a busy
// CPU has had ready fibers for the threshold; the woken CPU checks the
// waiting times itself under both CPUs' locks.
//
// Logs: first 16 runs "XPS360 7y: tid ... waited X ms on CPU h behind ...
// ran on idle CPU c"; every 10 s with activity "XPS360 7y idle-CPU runs:
// launch N (longest wait X ms), last 10 s M; 7y near bulk: ..." (the near
// bulk of xps360_6c.inc). Off: ps5_7y_steal = false.

namespace x7y {
static std::atomic<uint64_t> n_runs{0}, w_runs{0}, max_wait{0}, w_max_wait{0};
static std::atomic<uint32_t> n_logged{0};
// Raw tick since which the watchdog has seen this CPU busy with fibers ready
// behind its runner (0 = not now). Written by the watchdog, read by idle
// dispatch threads as a cheap filter before taking any lock.
static std::atomic<uint64_t> busy_since[8] = {};
// Watchdog-only state (one watchdog thread).
static uint64_t last_wake[8] = {};
static uint64_t last_report = 0;
static int next_idle = 0;
}  // namespace x7y

// Runs on |cpu_index|'s dispatch thread when it has nothing to run. True =
// a fiber was moved into this CPU's ready queue (marked cpu.x7y_stolen).
bool GuestScheduler::X7ySteal(int cpu_index) {
  if (!cvars::ps5_7y_steal || ticks_per_us_ <= 0.0) {
    return false;
  }
  const uint64_t need =
      uint64_t(double(cvars::ps5_7y_steal_us) * ticks_per_us_);
  const uint64_t now = Clock::host_tick_count_raw();
  for (int v = 0; v < kMaxCpus; ++v) {
    if (v == cpu_index) {
      continue;
    }
    Cpu& from = cpus_[v];
    // Lock-free hints; checked again under the locks. The watchdog's
    // busy_since keeps the locks out of the way of short ready waits.
    const uint64_t busy = x7y::busy_since[v].load(std::memory_order_relaxed);
    if (!busy || now < busy || now - busy < need ||
        from.ready_summary.load(std::memory_order_relaxed) == 0 ||
        !from.current_thread) {
      continue;
    }
    char note[384];
    note[0] = 0;
    bool taken = false;
    {
      Xps360PairGuard lock(this, cpu_index, v);  // XPS360 7y (steal)
      Cpu& me = cpus_[cpu_index];
      if (me.ready_summary != 0 || me.current_thread) {
        return false;  // work of its own arrived
      }
      XThread* runner = from.current_thread;
      if (!runner) {
        continue;  // its own dispatcher picks the next fiber now
      }
      uint32_t summary = from.ready_summary;
      while (summary && !taken) {
        const int level = 31 - xe::lzcnt(summary);
        summary &= ~(uint32_t(1) << level);
        XThread* t = from.ready_head[level];
        if (!t) {
          continue;
        }
        auto& links = t->scheduler_links();
        if (!links.queued || links.running || links.cpu != v ||
            !links.ready_since_tick ||
            links.terminate_pending.load(std::memory_order_relaxed) ||
            t->suspend_count() > 0 || CpuOf(t) != v) {
          continue;
        }
        const uint64_t waited =
            now > links.ready_since_tick ? now - links.ready_since_tick : 0;
        if (waited < need) {
          continue;
        }
        // Unlink the head of its level on the busy CPU.
        from.ready_head[level] = links.ready_next;
        if (!from.ready_head[level]) {
          from.ready_tail[level] = nullptr;
          from.ready_summary &= ~(uint32_t(1) << level);
        }
        if (from.yield_to_other == t) {
          from.yield_to_other = nullptr;
        }
        // Link it here, keeping its ready stamp (the wait goes on counting).
        const uint64_t since = links.ready_since_tick;
        links.cpu = cpu_index;
        LinkReadyLocked(me, t, true);
        links.ready_since_tick = since;
        me.x7y_stolen = t;
        taken = true;
        x6c::Max(x7y::max_wait, waited);
        x6c::Max(x7y::w_max_wait, waited);
        if (x7y::n_logged.fetch_add(1, std::memory_order_relaxed) < 16) {
          std::snprintf(
              note, sizeof(note),
              "XPS360 7y: tid %08X '%s' prio %d waited %.1f ms ready on CPU "
              "%d behind tid %08X '%s' prio %d - ran on idle CPU %d",
              t->thread_id(), t->thread_name().c_str(),
              ClampPriority(t->priority()), double(waited) / ticks_per_us_ /
                                                 1000.0,
              v, runner->thread_id(), runner->thread_name().c_str(),
              ClampPriority(runner->priority()), cpu_index);
        }
      }
    }
    if (taken) {
      x7y::n_runs.fetch_add(1, std::memory_order_relaxed);
      x7y::w_runs.fetch_add(1, std::memory_order_relaxed);
      if (note[0]) {
        XELOGI("{}", note);
      }
      return true;
    }
  }
  return false;
}

// Before / after the stolen fiber's one dispatch: its PCR says where it runs.
static void X7yEnter(XThread* t, int cpu_index) {
  auto* pcr = t->memory()->TranslateVirtual<X_KPCR*>(t->pcr_ptr());
  pcr->prcb_data.current_cpu = uint8_t(cpu_index);
}
static void X7yLeave(XThread* t) {
  auto* pcr = t->memory()->TranslateVirtual<X_KPCR*>(t->pcr_ptr());
  // Home = KTHREAD current_cpu (an affinity change during the run set both).
  pcr->prcb_data.current_cpu =
      uint8_t(t->guest_object<X_KTHREAD>()->current_cpu);
}

// Watchdog tick: wake a parked CPU for a busy CPU that has had ready fibers
// for the threshold (the woken CPU's RunLoop checks the waits exactly). At
// most one wake per busy CPU per threshold. Plus the 10 s report.
void GuestScheduler::X7yWatch() {
  const uint64_t now = Clock::host_tick_count_raw();
  if (cvars::ps5_7y_steal && ticks_per_us_ > 0.0) {
    const uint64_t need =
        uint64_t(double(cvars::ps5_7y_steal_us) * ticks_per_us_);
    for (int v = 0; v < kMaxCpus; ++v) {
      Cpu& from = cpus_[v];
      if (from.ready_summary.load(std::memory_order_relaxed) == 0 ||
          !from.current_thread) {
        x7y::busy_since[v].store(0, std::memory_order_relaxed);
        continue;
      }
      const uint64_t busy = x7y::busy_since[v].load(std::memory_order_relaxed);
      if (!busy) {
        x7y::busy_since[v].store(now, std::memory_order_relaxed);
        continue;
      }
      // At most one wake per busy CPU per threshold.
      if (now - busy < need || now - x7y::last_wake[v] < need) {
        continue;
      }
      x7y::last_wake[v] = now;
      for (int k = 0; k < kMaxCpus; ++k) {
        const int i = (x7y::next_idle + k) % kMaxCpus;
        Cpu& idle = cpus_[i];
        if (i == v || !idle.parked.load(std::memory_order_relaxed) ||
            idle.ready_summary.load(std::memory_order_relaxed) != 0) {
          continue;
        }
        x7y::next_idle = (i + 1) % kMaxCpus;
        Xps360WakeCpu(i);
        break;
      }
    }
  }
  const uint64_t ten_s = uint64_t(ticks_per_us_ * 10000000.0);
  if (!x7y::last_report) {
    x7y::last_report = now;
  } else if (ten_s && now - x7y::last_report >= ten_s) {
    x7y::last_report = now;
    const uint64_t runs = x7y::w_runs.exchange(0, std::memory_order_relaxed);
    const uint64_t wmax = x7y::w_max_wait.exchange(0, std::memory_order_relaxed);
    const uint64_t near = x6c::w_near.exchange(0, std::memory_order_relaxed);
    if (runs || near) {
      XELOGI(
          "XPS360 7y idle-CPU runs: launch {} (longest ready wait before one "
          "{:.1f} ms), last 10 s {} (longest {:.1f} ms) | 7y near bulk: launch "
          "{} functions compiled next to a guest's first-call compile, last "
          "10 s {}",
          x7y::n_runs.load(), double(x7y::max_wait.load()) / ticks_per_us_ /
                                  1000.0,
          runs, double(wmax) / ticks_per_us_ / 1000.0, x6c::n_near.load(),
          near);
    }
  }
}
