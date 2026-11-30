// XPS360 7n: compact per-CPU waiter list for WakeForSignal. Included by
// guest_scheduler.cc (patch section 7n) inside namespace xe::kernel.
//
// WakeForSignal used to walk every fiber parked on a CPU and read each
// XThread (its wait object, its multi-wait gate objects, its priority):
// pointer chasing into a different XThread per waiter, 0.4 % of GTA IV's
// CPU0 after 7j. The CPU now keeps one flat array of (object, priority) of
// everything its parked fibers wait on: filled when a fiber parks
// (BlockCurrentThread) and rebuilt by each re-poll pass (RereadyBlocked, from
// the waiters it keeps). A waiter taken off the list another way (terminate,
// detach) leaves its entries until the next pass: a superset only costs a
// spurious re-poll, and the entries never point at the XThread. Full array =
// the old walk until the next pass. Same objects as the 4d filter bits
// (snapshotted at park time, as those are).

template <class C>
static inline void X7nReset(C& cpu) {
  cpu.x7n_n = 0;
  cpu.x7n_over = false;
}

template <class C>
static inline void X7nAdd(C& cpu, XThread* t, int prio) {
  if (cpu.x7n_over) {
    return;
  }
  auto& links = t->scheduler_links();
  const XObject* objs[9];
  uint32_t n = 0;
  if (const XObject* o = t->cooperative_wait_object()) {
    objs[n++] = o;
  }
  for (uint8_t j = 0; j < links.wait_gate_count && j < 8; ++j) {
    objs[n++] = links.wait_gate_objects[j];
  }
  if (cpu.x7n_n + n > C::kX7nCap) {
    cpu.x7n_over = true;
    return;
  }
  for (uint32_t i = 0; i < n; ++i) {
    cpu.x7n_obj[cpu.x7n_n] = objs[i];
    cpu.x7n_prio[cpu.x7n_n] = int8_t(prio);
    ++cpu.x7n_n;
  }
}

// -1 = the compact list cannot answer (full): walk the blocked list.
// Otherwise 0 = no waiter of |object| here, 1 = waiter(s), *prio = highest.
template <class C>
static inline int X7nFind(const C& cpu, const XObject* object, int* prio) {
  if (cpu.x7n_over) {
    return -1;
  }
  int found = 0, best = 0;
  for (uint32_t i = 0; i < cpu.x7n_n; ++i) {
    if (cpu.x7n_obj[i] == object) {
      const int p = cpu.x7n_prio[i];
      best = found ? std::max(best, p) : p;
      found = 1;
    }
  }
  *prio = best;
  return found;
}
