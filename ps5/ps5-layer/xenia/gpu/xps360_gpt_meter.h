/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 gpt (2026-11-21): where the GPU Commands thread's WALL time goes,   *
 * per frame (ps5_gpt_meter, OFF by default).                                 *
 *                                                                            *
 * Why: the "XPS360 time" line's "GPU thread executing" is wall time from     *
 * ExecutePrimaryBuffer, the governor's "GPU thread 100%" is the same number. *
 * In Forza Horizon at 720p (120 Hz clock list) it reads 16.7-24 ms while the *
 * thread's own CPU time (5g getrusage) is only 6.9-12 ms: ~10 ms a frame are *
 * spent off the CPU inside "executing" (WAIT_REG_MEM sleeps, held guest      *
 * fences, submit-thread hand-off). Nothing showed which.                     *
 *                                                                            *
 * How: one category is "current" on the GPU thread; a Scope switches it and  *
 * puts it back (one rdtsc at each switch, exclusive time per category).     *
 * Inside IssueDraw a Lap switches the category at Edge's 2n lap points.      *
 * Off: a relaxed load + branch per scope, nothing else.                      *
 *                                                                            *
 * The line every 60 guest swaps ("XPS360 gpt:") gives ms a frame per         *
 * category, busy (= on-CPU work) vs waiting, draws a frame, us a draw, and   *
 * the WAIT_REG_MEM detail: held-fence awaits, blocked polls (sleeps, the     *
 * guest's wait value), top polled addresses.                                 *
 ******************************************************************************
 */

#ifndef XENIA_GPU_XPS360_GPT_METER_H_
#define XENIA_GPU_XPS360_GPT_METER_H_

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string>

#include "third_party/fmt/include/fmt/format.h"
#include "xenia/base/clock.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"

DECLARE_bool(ps5_gpt_meter);
DECLARE_uint32(ps5_gpt_wrm_poll_us);
DECLARE_uint32(ps5_gpt_submit_us);
DECLARE_uint32(ps5_gpt_submit_min_draws);

namespace xe {
namespace gpu {
namespace xps360_gpt {

enum Cat : uint8_t {
  kOther,       // worker loop outside the ring (pending fns, write-backs)
  kIdle,        // ring empty, waiting for the guest to write commands
  kPm4,         // PM4 parsing, register / constant writes (not inside a draw)
  kSetup,       // IssueDraw 01 setup + VIZ, 08 queries + viewport, the tail
  kShader,      // 02 shader analysis, 04a translations, 06 pipeline config
  kPrim,        // 03 primitive processing (index conversion)
  kSamplers,    // 04b samplers
  kRt,          // 05 render targets, 11 render pass + barriers
  kTextures,    // 07 textures (RequestTextures: loads, watches) + bind pipeline
  kSysConst,    // 09 dynamic state + system constants
  kVfetch,      // 10 vertex fetch: shared memory requests / watches
  kBind,        // UpdateBindings: constant uploads + descriptor writes
  kRecord,      // 12 Vulkan command recording (deferred command buffer)
  kResolve,     // IssueCopy (resolves / EDRAM copies)
  kSwap,        // IssueSwap
  kSubmit,      // BeginSubmission / EndSubmission work
  kSubmitWait,  // waiting for a free GPU Submit thread slot / swap adopt
  kGpuWait,     // completion checks and waits for GPU fences
  kFence,       // guest fences: held signals performed / awaited
  kPoll,        // WAIT_REG_MEM not matched yet (guest / vblank writes it)
  kTexTail,     // XPS360 ds3: 07 after RequestTextures (debug, pipeline bind)
  kCount
};

inline const char* const kNames[kCount] = {
    "other",         "idle",         "pm4",         "setup",
    "shader",        "prim",         "samplers",    "rt",
    "textures",      "sysconst",     "vfetch",      "bindings",
    "record",        "resolve",      "swap",        "submit",
    "submit-wait",   "gpu-wait",     "fences",      "wrm-poll",
    "tex-tail"};  // XPS360 ds3 tex-tail

struct State {
  bool active = false;  // set once on the GPU Commands thread
  uint8_t cur = kOther;
  uint64_t t = 0;
  uint64_t acc[kCount] = {};
};
inline thread_local State tl;
inline std::atomic<bool> g_on{false};

inline uint64_t Now() { return __builtin_ia32_rdtsc(); }
inline bool On() {
  return g_on.load(std::memory_order_relaxed) && tl.active;
}

// Exclusive time: the current category gets the time up to now.
inline void Charge(uint64_t now) {
  tl.acc[tl.cur] += now - tl.t;
  tl.t = now;
}

struct Scope {
  uint8_t prev = kOther;
  bool on = false;
  Scope() = default;
  explicit Scope(Cat c) { Begin(c); }
  void Begin(Cat c) {
    if (on || !On()) return;
    on = true;
    Charge(Now());
    prev = tl.cur;
    tl.cur = c;
  }
  void End() {
    if (!on) return;
    on = false;
    Charge(Now());
    tl.cur = prev;
  }
  ~Scope() { End(); }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
};

// Inside IssueDraw (whose Scope puts the caller's category back): the time
// since the last switch goes to the old category, the new one runs on.
inline void Lap(Cat c) {
  if (!On()) return;
  Charge(Now());
  tl.cur = c;
}

// ---- WAIT_REG_MEM detail (GPU thread only) ---------------------------------
struct WaitAddr {
  uint32_t addr = 0;
  uint8_t kind = 0;  // 0 register poll, 1 memory poll, 2 held-fence await
  uint32_t count = 0;
  uint64_t ticks = 0;
  uint32_t wait = 0;  // guest wait field of the last one
};
struct Waits {
  uint64_t held_n = 0, held_ticks = 0;         // awaits that blocked > 20 us
  uint64_t poll_mem_n = 0, poll_reg_n = 0;     // blocked polls
  uint64_t poll_ticks = 0, sleeps = 0, sleep_ticks = 0, spins = 0;
  uint64_t draws = 0, splits = 0;
  WaitAddr top[12];
};
inline Waits g_w;

inline void NoteAddr(uint32_t addr, uint8_t kind, uint64_t ticks,
                     uint32_t wait) {
  WaitAddr* slot = nullptr;
  for (WaitAddr& a : g_w.top) {
    if (a.count && a.addr == addr && a.kind == kind) {
      slot = &a;
      break;
    }
  }
  if (!slot) {
    // A free slot, else the lightest one is replaced (heavy hitters).
    slot = &g_w.top[0];
    for (WaitAddr& a : g_w.top) {
      if (!a.count) {
        slot = &a;
        break;
      }
      if (a.ticks < slot->ticks) slot = &a;
    }
    *slot = WaitAddr();
    slot->addr = addr;
    slot->kind = kind;
  }
  ++slot->count;
  slot->ticks += ticks;
  slot->wait = wait;
}

// AwaitHeldSignalsWriting at the start of a memory WAIT_REG_MEM.
struct HeldAwait {
  uint32_t addr;
  uint64_t t0 = 0;
  explicit HeldAwait(uint32_t a) : addr(a) {
    if (On()) t0 = Now();
  }
  ~HeldAwait() {
    if (!t0) return;
    const uint64_t dt = Now() - t0;
    // Only awaits that blocked (> 20 us).
    static const uint64_t k20us = xe::Clock::host_tick_frequency_platform() / 50000;
    if (dt > k20us) {
      ++g_w.held_n;
      g_w.held_ticks += dt;
      NoteAddr(addr & 0x1FFFFFFC, 2, dt, 0);
    }
  }
};

// A WAIT_REG_MEM whose first poll did not match.
struct PollWait {
  Scope scope;
  uint64_t t0 = 0, ts = 0;
  uint32_t addr = 0, wait = 0, sleeps = 0;
  bool mem = false;
  void Begin(uint32_t a, bool is_memory, uint32_t w) {
    if (!On()) return;
    addr = a;
    mem = is_memory;
    wait = w;
    t0 = Now();
    scope.Begin(kPoll);
  }
  void SleepStart() {
    if (!t0) return;
    ++sleeps;
    ts = Now();
  }
  void SleepEnd() {
    if (!t0 || !ts) return;
    g_w.sleep_ticks += Now() - ts;
    ts = 0;
  }
  ~PollWait() {
    if (!t0) return;
    const uint64_t dt = Now() - t0;
    (mem ? g_w.poll_mem_n : g_w.poll_reg_n) += 1;
    g_w.poll_ticks += dt;
    g_w.sleeps += sleeps;
    if (!sleeps) ++g_w.spins;
    NoteAddr(mem ? (addr & 0x1FFFFFFC) : addr, mem ? 1 : 0, dt, wait);
    // scope ends here (destructor), after the time was taken.
  }
};

inline void CountDraw() {
  if (On()) ++g_w.draws;
}

// The GPU Commands thread, once at its start.
inline void ActivateThisThread() {
  tl.active = true;
  tl.cur = kOther;
  tl.t = Now();
}

// Every guest swap (IssueSwap, GPU thread): per-frame totals, the line every
// 60 swaps.
inline void OnSwap() {
  if (!tl.active) return;
  static uint64_t last_swap = 0, frames = 0, worst = 0, sum_frames = 0;
  static uint64_t acc0[kCount] = {};
  const bool want = cvars::ps5_gpt_meter;
  const uint64_t now = Now();
  if (!want) {
    g_on.store(false, std::memory_order_relaxed);
    return;
  }
  if (!g_on.load(std::memory_order_relaxed)) {
    g_on.store(true, std::memory_order_relaxed);
    tl.t = now;
    std::fill(std::begin(tl.acc), std::end(tl.acc), 0);
    std::fill(std::begin(acc0), std::end(acc0), 0);
    g_w = Waits();
    last_swap = now;
    frames = worst = sum_frames = 0;
    XELOGI("XPS360 gpt: GPU-thread meter on (ps5_gpt_meter): line every 60 "
           "guest swaps; WAIT_REG_MEM poll {} us (ps5_gpt_wrm_poll_us, 0 = "
           "Edge's whole-ms sleep); time-based submissions {} us / {} draws "
           "(ps5_gpt_submit_us, 0 = off)",
           uint32_t(cvars::ps5_gpt_wrm_poll_us),
           uint32_t(cvars::ps5_gpt_submit_us),
           uint32_t(cvars::ps5_gpt_submit_min_draws));
    return;
  }
  Charge(now);
  const uint64_t frame = now - last_swap;
  last_swap = now;
  worst = std::max(worst, frame);
  sum_frames += frame;
  if (++frames < 60) return;
  const double tpm = double(xe::Clock::host_tick_frequency_platform()) / 1000.0;
  const double nf = double(frames);
  auto ms = [&](uint64_t ticks) { return double(ticks) / tpm / nf; };
  double total = 0, waiting = 0;
  std::string cats;
  for (int c = 0; c < kCount; ++c) {
    const uint64_t d = tl.acc[c] - acc0[c];
    total += double(d);
    if (c == kIdle || c == kPoll || c == kSubmitWait || c == kGpuWait) {
      waiting += double(d);
    }
    cats += fmt::format(" {} {:.2f}", kNames[c], ms(d));
  }
  const double busy_ms = (total - waiting) / tpm / nf;
  const double draws = double(g_w.draws) / nf;
  // Top polled / awaited addresses by time.
  WaitAddr top[12];
  std::copy(std::begin(g_w.top), std::end(g_w.top), top);
  std::sort(std::begin(top), std::end(top),
            [](const WaitAddr& a, const WaitAddr& b) { return a.ticks > b.ticks; });
  std::string addrs;
  static const char* const kKind[3] = {"reg", "mem", "held"};
  for (int i = 0; i < 4 && top[i].count; ++i) {
    addrs += fmt::format(" {:08X}:{}:{:.1f}/f:{:.2f}ms/f:wait{:X}", top[i].addr,
                         kKind[top[i].kind], double(top[i].count) / nf,
                         ms(top[i].ticks), top[i].wait);
  }
  const uint64_t blocked = g_w.poll_mem_n + g_w.poll_reg_n;
  XELOGI(
      "XPS360 gpt: per frame over {} swaps (frame {:.1f} ms avg, worst {:.1f}) "
      "| GPU thread wall {:.2f} ms = busy {:.2f} + waiting {:.2f} | ms:{} | "
      "draws {:.0f}, busy {:.2f} us a draw | WAIT_REG_MEM blocked {:.2f}/f "
      "(mem {:.2f}, reg {:.2f}) {:.2f} ms/f, sleeps {:.2f}/f avg {:.0f} us, "
      "spin-only {:.2f}/f; held-fence awaits {:.2f}/f {:.2f} ms/f | top:{} | "
      "time-based splits {:.2f}/f",
      frames, double(sum_frames) / tpm / nf, double(worst) / tpm,
      total / tpm / nf, busy_ms, waiting / tpm / nf, cats, draws,
      draws > 0 ? busy_ms * 1000.0 / draws : 0.0, double(blocked) / nf,
      double(g_w.poll_mem_n) / nf, double(g_w.poll_reg_n) / nf,
      ms(g_w.poll_ticks), double(g_w.sleeps) / nf,
      g_w.sleeps ? double(g_w.sleep_ticks) / tpm * 1000.0 / double(g_w.sleeps)
                 : 0.0,
      double(g_w.spins) / nf, double(g_w.held_n) / nf, ms(g_w.held_ticks),
      addrs.empty() ? std::string(" none") : addrs, double(g_w.splits) / nf);
  std::copy(std::begin(tl.acc), std::end(tl.acc), acc0);
  g_w = Waits();
  frames = worst = sum_frames = 0;
}

}  // namespace xps360_gpt
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_XPS360_GPT_METER_H_
