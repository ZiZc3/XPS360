/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 fsx (2026-11-22): Forza Horizon 720p 47-52 fps -> 60. ALL OFF.      *
 *                                                                            *
 * The gpt meter showed the GPU Commands thread blocked ~3.3 times a frame in *
 * a memory WAIT_REG_MEM on 1FCA4000 / 1FCA4004 (~6.6 ms a frame). Those two  *
 * words are the scratch-register write-back area (SCRATCH_ADDR): the game's  *
 * D3D InsertCallback handshake (WAIT_UNTIL idle, SCRATCH_REG4/5/0 = callback *
 * / context / CPU mask, INTERRUPT, wait for the handler) - research notes,  *
 * BSD-3, facts only. Under zero-copy the 7u hold keeps ~87 % of the guest   *
 * fences until the GPU has finished their draws, and a CP interrupt queues  *
 * behind held fences (FIFO), so the handshake's wait ends only when the GPU *
 * has finished everything before it: the GPU thread and the GPU take turns. *
 *                                                                            *
 * 1. Meter (ps5_fsx_meter): every blocked WAIT_REG_MEM - what the held queue *
 *    held at the block (fences / interrupts / zero-copy), how long until it  *
 *    emptied, and who ended the wait: our own thread performing held signals *
 *    (a fence or the interrupt handler run on the GPU thread = "inline") or  *
 *    another thread writing guest RAM while we slept ("external": the guest  *
 *    CPU). Interrupt holds (behind zero-copy fences only / own need / other) *
 *    and their hold time. Samples of the first blocked waits with values.    *
 * 2. PM4 opcode profile (ps5_fsx_pm4_meter, ~0.5 ms a frame while on): own   *
 *    time per packet type, IssueDraw / IssueCopy split out.                  *
 * 3. Fixes (each OFF):                                                       *
 *    - ps5_fsx_irq_early: a CP interrupt whose own needs are met is not      *
 *      queued behind fences that are held ONLY for zero-copy reads.          *
 *    - ps5_fsx_fence_kick_draws N: a fence held for zero-copy reads ends the *
 *      open submission at once when it has >= N draws (the GPU starts them   *
 *      now, not when the CP blocks later).                                   *
 *    - ps5_fsx_wrm_spin_us N: a blocked WAIT_REG_MEM spins (pause) for N us  *
 *      before it sleeps (the console's shortest sleep is ~200 us).           *
 *    - ps5_fsx_alu_bulk: LOAD_ALU_CONSTANT float / fetch runs from guest RAM *
 *      through the 2l bulk path (as SET_CONSTANT from the ring already is)   *
 *      instead of one WriteRegister call a dword.                            *
 *    - ps5_fsx_imload_memo: IM_LOAD of the same address / size / bytes as a  *
 *      remembered load reuses its shader (no ucode hash + map lookup).       *
 ******************************************************************************
 */

#ifndef XENIA_GPU_XPS360_FSX_H_
#define XENIA_GPU_XPS360_FSX_H_

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "third_party/fmt/include/fmt/format.h"
#include "xenia/base/clock.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"

DECLARE_bool(ps5_fsx_meter);
DECLARE_bool(ps5_fsx_pm4_meter);
DECLARE_bool(ps5_fsx_irq_early);
DECLARE_uint32(ps5_fsx_fence_kick_draws);
DECLARE_uint32(ps5_fsx_wrm_spin_us);
DECLARE_bool(ps5_fsx_alu_bulk);
DECLARE_bool(ps5_fsx_imload_memo);

namespace xe {
namespace gpu {
namespace xps360_fsx {

inline uint64_t Now() { return __builtin_ia32_rdtsc(); }
inline uint64_t TicksPerUs() {
  static const uint64_t t = std::max<uint64_t>(
      xe::Clock::host_tick_frequency_platform() / 1000000, 1);
  return t;
}

// ---- counters (GPU Commands thread only) -----------------------------------
struct WaitAddr {
  uint32_t addr = 0;
  uint32_t n = 0, inl = 0, ext = 0;
  uint64_t ticks = 0;
};
struct Counters {
  uint64_t blocked = 0, ticks = 0;
  uint64_t ended_inline = 0, ended_external = 0;
  uint64_t inline_ticks = 0, external_ticks = 0;
  uint64_t with_held = 0, with_irq_held = 0, held_part_ticks = 0;
  uint64_t irq_in_wait = 0;
  uint64_t spin_yields = 0, spin_hits = 0;
  uint64_t irq_performed = 0, irq_held = 0, irq_held_zc_only = 0,
           irq_held_own = 0, irq_held_other = 0, irq_held_done = 0,
           irq_held_ticks = 0, irq_early = 0;
  uint64_t fence_kicks = 0;
  uint64_t alu_runs = 0, alu_dwords = 0;
  uint64_t im_hits = 0, im_misses = 0;
  WaitAddr top[8];
};
inline Counters g;
inline uint64_t g_irq_total = 0;     // interrupts performed, never reset
inline uint64_t g_samples = 0;       // blocked waits seen since the meter on
inline bool g_meter_on = false;      // ps5_fsx_meter, read at each swap
inline bool g_pm4_on = false;        // ps5_fsx_pm4_meter, read at each swap

inline void NoteIrqPerformed() {
  ++g_irq_total;
  if (g_meter_on) ++g.irq_performed;
}
// reason: 0 = only zero-copy fences ahead, 1 = its own need (memexport /
// submission), 2 = other held signals ahead.
inline void NoteIrqHeld(int reason) {
  if (!g_meter_on) return;
  ++g.irq_held;
  (reason == 0 ? g.irq_held_zc_only
               : reason == 1 ? g.irq_held_own : g.irq_held_other) += 1;
}
inline void NoteIrqHeldDone(std::chrono::steady_clock::time_point since) {
  if (!g_meter_on) return;
  ++g.irq_held_done;
  g.irq_held_ticks += uint64_t(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now() - since)
          .count());  // us here, not ticks
}
inline void NoteIrqEarly() {
  if (g_meter_on) ++g.irq_early;
}
inline void NoteFenceKick() {
  if (g_meter_on) ++g.fence_kicks;
}
inline void NoteAluBulk(uint32_t dwords) {
  if (!g_meter_on) return;
  ++g.alu_runs;
  g.alu_dwords += dwords;
}

inline void NoteWaitAddr(uint32_t addr, uint64_t ticks, bool inl) {
  WaitAddr* slot = nullptr;
  for (WaitAddr& a : g.top) {
    if (a.n && a.addr == addr) {
      slot = &a;
      break;
    }
  }
  if (!slot) {
    slot = &g.top[0];
    for (WaitAddr& a : g.top) {
      if (!a.n) {
        slot = &a;
        break;
      }
      if (a.ticks < slot->ticks) slot = &a;
    }
    *slot = WaitAddr();
    slot->addr = addr;
  }
  ++slot->n;
  slot->ticks += ticks;
  (inl ? slot->inl : slot->ext) += 1;
}

// ---- one WAIT_REG_MEM (GPU thread) ------------------------------------------
struct WaitMeter {
  uint64_t t0 = 0, t_held_empty = 0, spin_t0 = 0;
  uint64_t irq_at_start = 0;
  uint32_t addr = 0, ref = 0, mask = 0, func = 0, v0 = 0, v1 = 0;
  uint32_t held0 = 0, irq0 = 0, zc0 = 0;
  bool mem = false, inline_last = false, spinning = false;

  template <class Deque>
  void Begin(uint32_t a, bool is_memory, uint32_t r, uint32_t m,
             uint32_t wait_info, uint32_t value, const Deque& held) {
    if (!g_meter_on) return;
    t0 = Now();
    addr = is_memory ? (a & 0x1FFFFFFC) : a;
    mem = is_memory;
    ref = r;
    mask = m;
    func = wait_info & 7;
    v0 = v1 = value;
    for (const auto& h : held) {
      ++held0;
      if (!h.destination) ++irq0;
      if (h.xps360_zc) ++zc0;
    }
    if (!held0) t_held_empty = t0;
    irq_at_start = g_irq_total;
  }
  void Seen(uint32_t value) {
    if (t0) v1 = value;
  }
  // After SubmitHeldSignals in the poll loop.
  void AfterHeld(size_t now_count, size_t before_count) {
    if (!t0) return;
    inline_last = now_count != before_count;
    if (!now_count && !t_held_empty) t_held_empty = Now();
  }
  void Slept() { inline_last = false; }
  // ps5_fsx_wrm_spin_us: true = yielded (look again), false = go sleep.
  bool SpinYield(uint32_t us) {
    const uint64_t now = Now();
    if (!spin_t0) spin_t0 = now;
    if (now - spin_t0 >= uint64_t(us) * TicksPerUs()) {
      spinning = false;
      return false;
    }
    spinning = true;
    inline_last = false;
    for (int i = 0; i < 16; ++i) _mm_pause();
    if (g_meter_on) ++g.spin_yields;
    return true;
  }
  ~WaitMeter() {
    if (!t0) return;
    const uint64_t t1 = Now();
    const uint64_t dt = t1 - t0;
    ++g.blocked;
    g.ticks += dt;
    if (inline_last) {
      ++g.ended_inline;
      g.inline_ticks += dt;
    } else {
      ++g.ended_external;
      g.external_ticks += dt;
    }
    if (held0) {
      ++g.with_held;
      if (irq0) ++g.with_irq_held;
      g.held_part_ticks += (t_held_empty ? t_held_empty : t1) - t0;
    }
    const bool irq_in = g_irq_total != irq_at_start;
    if (irq_in) ++g.irq_in_wait;
    if (spinning) ++g.spin_hits;
    NoteWaitAddr(addr, dt, inline_last);
    const uint64_t k = ++g_samples;
    if (k <= 24 || (k & 1023) == 0) {
      const double tpu = double(TicksPerUs());
      XELOGI(
          "XPS360 fsx wait #{}: {} {:08X} func {} ref {:08X} mask {:08X} | "
          "value {:08X} -> {:08X} | {:.0f} us | at block held {} (interrupts "
          "{}, zero-copy {}), held queue empty after {:.0f} us | ended {} | "
          "interrupt performed in it: {}",
          k, mem ? "mem" : "reg", addr, func, ref, mask, v0, v1,
          double(dt) / tpu, held0, irq0, zc0,
          double((t_held_empty ? t_held_empty : t1) - t0) / tpu,
          inline_last ? "inline (our held-signal perform)"
                      : (spinning ? "external, while spinning"
                                  : "external (another thread)"),
          irq_in ? "yes" : "no");
    }
  }
};

// ---- PM4 opcode profile (exclusive own time; GPU thread) -------------------
// 0..127 type-3 opcodes, 128 type-0, 129 IssueDraw, 130 IssueCopy.
constexpr uint32_t kOps = 131;
struct OpState {
  uint64_t t = 0;
  uint32_t cur = UINT32_MAX;
  uint64_t ticks[kOps] = {};
  uint64_t n[kOps] = {};
};
inline OpState op_s;
struct OpMeter {
  uint32_t prev = UINT32_MAX;
  bool on = false;
  explicit OpMeter(uint32_t op) {
    if (!g_pm4_on) return;
    on = true;
    const uint64_t now = Now();
    if (op_s.cur != UINT32_MAX) op_s.ticks[op_s.cur] += now - op_s.t;
    prev = op_s.cur;
    op_s.cur = op;
    op_s.t = now;
    ++op_s.n[op];
  }
  ~OpMeter() {
    if (!on) return;
    const uint64_t now = Now();
    if (op_s.cur != UINT32_MAX) op_s.ticks[op_s.cur] += now - op_s.t;
    op_s.cur = prev;
    op_s.t = now;
  }
  OpMeter(const OpMeter&) = delete;
  OpMeter& operator=(const OpMeter&) = delete;
};
inline const char* OpName(uint32_t op) {
  switch (op) {
    case 0x10: return "NOP";
    case 0x21: return "REG_RMW";
    case 0x22: return "DRAW_INDX";
    case 0x23: return "VIZ_QUERY";
    case 0x25: return "SET_STATE";
    case 0x26: return "WAIT_FOR_IDLE";
    case 0x27: return "IM_LOAD";
    case 0x2b: return "IM_LOAD_IMM";
    case 0x2d: return "SET_CONSTANT";
    case 0x2e: return "LOAD_CONST_CTX";
    case 0x2f: return "LOAD_ALU_CONSTANT";
    case 0x36: return "DRAW_INDX_2";
    case 0x37: return "IB_PFD";
    case 0x3b: return "INVALIDATE_STATE";
    case 0x3c: return "WAIT_REG_MEM";
    case 0x3d: return "MEM_WRITE";
    case 0x3e: return "REG_TO_MEM";
    case 0x3f: return "INDIRECT_BUFFER";
    case 0x44: return "COND_EXEC";
    case 0x45: return "COND_WRITE";
    case 0x46: return "EVENT_WRITE";
    case 0x48: return "ME_INIT";
    case 0x4a: return "SET_SHADER_BASES";
    case 0x50: return "SET_BIN_MASK";
    case 0x51: return "SET_BIN_SELECT";
    case 0x54: return "INTERRUPT";
    case 0x55: return "SET_CONSTANT2";
    case 0x56: return "SET_SHADER_CONSTANTS";
    case 0x58: return "EVENT_WRITE_SHD";
    case 0x59: return "EVENT_WRITE_CFL";
    case 0x5a: return "EVENT_WRITE_EXT";
    case 0x5b: return "EVENT_WRITE_ZPD";
    case 0x5e: return "CONTEXT_UPDATE";
    case 0x60: return "BIN_MASK_LO";
    case 0x61: return "BIN_MASK_HI";
    case 0x62: return "BIN_SELECT_LO";
    case 0x63: return "BIN_SELECT_HI";
    case 0x64: return "XE_SWAP";
    case 128: return "type0-regs";
    case 129: return "IssueDraw";
    case 130: return "IssueCopy";
    default: return "op";
  }
}

// ---- IM_LOAD memo (GPU thread) ---------------------------------------------
// Same host address, dword count and type, and the same bytes as when the
// shader was loaded (compared, not hashed) = the same Shader* the hash
// lookup would return (shaders live until the pipeline cache shuts down;
// Reset() there).
struct ImEntry {
  const uint32_t* host = nullptr;
  uint32_t dwords = 0;
  uint32_t type = 0;
  void* shader = nullptr;
  std::vector<uint32_t> bytes;
};
inline ImEntry im_memo[512];
inline ImEntry& ImSlot(const uint32_t* host, uint32_t dwords) {
  const uint64_t p = reinterpret_cast<uintptr_t>(host);
  return im_memo[((p >> 2) ^ (p >> 13) ^ dwords) & 511];
}
inline void* ImFind(uint32_t type, const uint32_t* host, uint32_t dwords) {
  ImEntry& e = ImSlot(host, dwords);
  if (e.shader && e.host == host && e.dwords == dwords && e.type == type &&
      !std::memcmp(host, e.bytes.data(), size_t(dwords) * 4)) {
    if (g_meter_on) ++g.im_hits;
    return e.shader;
  }
  if (g_meter_on) ++g.im_misses;
  return nullptr;
}
inline void ImStore(uint32_t type, const uint32_t* host, uint32_t dwords,
                    void* shader) {
  if (!shader || !dwords || dwords > 0x4000) return;
  ImEntry& e = ImSlot(host, dwords);
  e.host = host;
  e.dwords = dwords;
  e.type = type;
  e.shader = shader;
  e.bytes.assign(host, host + dwords);
}
inline void ImReset() {
  for (ImEntry& e : im_memo) {
    e.shader = nullptr;
    e.host = nullptr;
  }
}

// ---- the lines (GPU thread, every guest swap) -------------------------------
inline void OnSwap() {
  static uint64_t frames = 0, pm4_frames = 0;
  const bool want = cvars::ps5_fsx_meter;
  if (want != g_meter_on) {
    g_meter_on = want;
    g = Counters();
    frames = 0;
    if (want) {
      g_samples = 0;
      XELOGI(
          "XPS360 fsx: meter on (ps5_fsx_meter): 'XPS360 fsx waits' every 300 "
          "swaps, first 24 blocked WAIT_REG_MEMs as 'XPS360 fsx wait #' | fixes: "
          "interrupts early {} (ps5_fsx_irq_early), fence kick at {} draws "
          "(ps5_fsx_fence_kick_draws, 0 = off), WAIT_REG_MEM spin {} us "
          "(ps5_fsx_wrm_spin_us), LOAD_ALU bulk {} (ps5_fsx_alu_bulk), IM_LOAD "
          "memo {} (ps5_fsx_imload_memo)",
          cvars::ps5_fsx_irq_early ? "on" : "off",
          uint32_t(cvars::ps5_fsx_fence_kick_draws),
          uint32_t(cvars::ps5_fsx_wrm_spin_us),
          cvars::ps5_fsx_alu_bulk ? "on" : "off",
          cvars::ps5_fsx_imload_memo ? "on" : "off");
    }
  }
  const bool want_pm4 = cvars::ps5_fsx_pm4_meter;
  if (want_pm4 != g_pm4_on) {
    g_pm4_on = want_pm4;
    op_s = OpState();
    pm4_frames = 0;
  }
  const double tpm = double(TicksPerUs()) * 1000.0;
  if (g_meter_on && ++frames >= 300) {
    const double nf = double(frames);
    auto pf = [&](uint64_t v) { return double(v) / nf; };
    auto ms = [&](uint64_t t) { return double(t) / tpm / nf; };
    WaitAddr top[8];
    std::copy(std::begin(g.top), std::end(g.top), top);
    std::sort(std::begin(top), std::end(top),
              [](const WaitAddr& a, const WaitAddr& b) {
                return a.ticks > b.ticks;
              });
    std::string addrs;
    for (int i = 0; i < 4 && top[i].n; ++i) {
      addrs += fmt::format(" {:08X}:{:.2f}/f:{:.2f}ms/f:inline {}%",
                           top[i].addr, pf(top[i].n), ms(top[i].ticks),
                           top[i].n ? 100 * top[i].inl / top[i].n : 0);
    }
    XELOGI(
        "XPS360 fsx waits: per frame over {} swaps | blocked WAIT_REG_MEM "
        "{:.2f}/f {:.2f} ms/f | ended by our own held-signal perform (inline: "
        "a held fence / the interrupt handler run on the GPU thread) {:.2f}/f "
        "{:.2f} ms/f | ended by another thread (guest CPU) {:.2f}/f {:.2f} ms/f "
        "| at the block: held signals {:.2f}/f, with an interrupt held "
        "{:.2f}/f, {:.2f} ms/f until the held queue emptied | waits with an "
        "interrupt performed in them {:.2f}/f | interrupts: performed {:.2f}/f, "
        "held {:.2f}/f (behind zero-copy fences only {:.2f}, own need {:.2f}, "
        "other {:.2f}), held avg {:.0f} us, early {:.2f}/f | fence kicks "
        "{:.2f}/f | spin yields {:.1f}/f, waits ended while spinning {:.2f}/f "
        "| LOAD_ALU bulk {:.1f} runs/f {:.0f} dwords/f | IM_LOAD memo hits "
        "{:.0f}/f misses {:.0f}/f | top:{}",
        frames, pf(g.blocked), ms(g.ticks), pf(g.ended_inline),
        ms(g.inline_ticks), pf(g.ended_external), ms(g.external_ticks),
        pf(g.with_held), pf(g.with_irq_held), ms(g.held_part_ticks),
        pf(g.irq_in_wait), pf(g.irq_performed), pf(g.irq_held),
        pf(g.irq_held_zc_only), pf(g.irq_held_own), pf(g.irq_held_other),
        g.irq_held_done ? double(g.irq_held_ticks) / double(g.irq_held_done)
                        : 0.0,
        pf(g.irq_early), pf(g.fence_kicks), pf(g.spin_yields),
        pf(g.spin_hits), pf(g.alu_runs), pf(g.alu_dwords), pf(g.im_hits),
        pf(g.im_misses), addrs.empty() ? std::string(" none") : addrs);
    g = Counters();
    frames = 0;
  }
  if (g_pm4_on && ++pm4_frames >= 300) {
    const double nf = double(pm4_frames);
    uint32_t order[kOps];
    for (uint32_t i = 0; i < kOps; ++i) order[i] = i;
    std::sort(std::begin(order), std::end(order), [](uint32_t a, uint32_t b) {
      return op_s.ticks[a] > op_s.ticks[b];
    });
    std::string ops;
    double total = 0;
    for (uint32_t i = 0; i < kOps; ++i) {
      if (i != 129 && i != 130 && i != 0x3c) total += double(op_s.ticks[i]);
    }
    for (uint32_t k = 0; k < 14 && op_s.n[order[k]]; ++k) {
      const uint32_t op = order[k];
      ops += fmt::format(" {}({:02X}):{:.0f}/f:{:.3f}ms/f:{:.0f}ns", OpName(op),
                         op, double(op_s.n[op]) / nf,
                         double(op_s.ticks[op]) / tpm / nf,
                         double(op_s.ticks[op]) * 1000.0 / tpm /
                             double(op_s.n[op]));
    }
    XELOGI(
        "XPS360 fsx pm4: per frame over {} swaps, own time by packet "
        "(IssueDraw / IssueCopy apart, WAIT_REG_MEM incl. its waits) | packets "
        "without draw/copy/wait {:.3f} ms/f |{}",
        pm4_frames, total / tpm / nf, ops);
    const uint32_t cur = op_s.cur;
    const uint64_t t = op_s.t;
    op_s = OpState();
    op_s.cur = cur;
    op_s.t = t;
    pm4_frames = 0;
  }
}

}  // namespace xps360_fsx
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_XPS360_FSX_H_
