// XPS360 Direct translator - s_waitcnt insertion + gfx10.3 hazard pass.
//
// Hazards: ACO's handle_instruction_gfx10 for GFX10_3 only mitigates
// "4+ dword NSA MIMG right after an SALU exec write" (s_nop 0) and the FP
// atomic -> s_denorm_mode case (never emitted here). The GFX10.1 bug set is
// available behind PassOptions::gfx101_hazards, copied rule by rule.
#include <algorithm>
#include <bitset>
#include <cstring>

#include "xenia/gpu/xps360_dt/dt/builder.h"
#include "xenia/gpu/xps360_dt/dt/passes.h"

namespace dt {

static uint32_t SmemCount(Op op) {
  switch (op) {
    case Op::s_load_dword: case Op::s_buffer_load_dword: return 1;
    case Op::s_load_dwordx2: case Op::s_buffer_load_dwordx2: return 2;
    case Op::s_load_dwordx4: case Op::s_buffer_load_dwordx4: return 4;
    case Op::s_load_dwordx8: case Op::s_buffer_load_dwordx8: return 8;
    default: return 16;
  }
}
static uint32_t VmemDataCount(Op op, uint16_t aux) {
  switch (op) {
    case Op::buffer_load_dwordx2: case Op::buffer_store_dwordx2: return 2;
    case Op::buffer_load_dwordx3: case Op::buffer_store_dwordx3: return 3;
    case Op::buffer_load_dwordx4: case Op::buffer_store_dwordx4:
    case Op::tbuffer_load_format_xyzw: return 4;
    default:
      if (Info(op).fmt == Fmt::MIMG) {
        uint32_t m = aux & 0xF;
        return uint32_t(__builtin_popcount(m ? m : 1));
      }
      return 1;
  }
}

int GetRegAccess(const Inst& in, bool w64, RegAccess* o, int max) {
  int n = 0;
  auto add = [&](uint16_t r, uint32_t c, bool wr) {
    if (n < max) o[n++] = {r, uint8_t(c), wr};
  };
  auto src = [&](const Src& s, uint32_t c) {
    if (s.reg == reg::kLiteral || (s.reg >= 128 && s.reg < 256 &&
                                   s.reg != reg::kScc && s.reg != reg::kVccz &&
                                   s.reg != reg::kExecz))
      return;
    if (s.reg == reg::kVccz) { add(reg::kVccLo, w64 ? 2 : 1, false); return; }
    if (s.reg == reg::kExecz) { add(reg::kExecLo, w64 ? 2 : 1, false); return; }
    add(s.reg, c, false);
  };
  const OpInfo& oi = Info(in.op);
  uint32_t mask = w64 ? 2 : 1;
  switch (oi.fmt) {
    case Fmt::SOP1: case Fmt::SOP2: case Fmt::SOPC: {
      uint32_t sc = (oi.flags & kOpSrc64) ? 2 : 1;
      for (int k = 0; k < in.nsrc; ++k) src(in.src[k], sc);
      if (oi.flags & kOpReadsScc) add(reg::kScc, 1, false);
      if (oi.flags & kOpReadsExec) add(reg::kExecLo, mask, false);
      if (oi.fmt != Fmt::SOPC && !(oi.flags & kOpNoDst))
        add(in.dst, (oi.flags & kOpDst64) ? 2 : 1, true);
      if (oi.flags & kOpWritesExec) add(reg::kExecLo, mask, true);
      if (oi.flags & kOpWritesScc) add(reg::kScc, 1, true);
      break;
    }
    case Fmt::SOPK:
      if (!(oi.flags & kOpNoDst)) add(in.dst, 1, true);
      break;
    case Fmt::SOPP:
      if (oi.flags & kOpReadsScc) add(reg::kScc, 1, false);
      if (in.op == Op::s_cbranch_vccz || in.op == Op::s_cbranch_vccnz)
        add(reg::kVccLo, mask, false);
      if (oi.flags & kOpReadsExec) add(reg::kExecLo, mask, false);
      if (in.op == Op::s_sendmsg) add(reg::kM0, 1, false);
      break;
    case Fmt::SMEM:
      add(in.src[0].reg, (in.op >= Op::s_buffer_load_dword) ? 4 : 2, false);
      if (in.src[1].reg < 106) add(in.src[1].reg, 1, false);
      add(in.dst, SmemCount(in.op), true);
      break;
    case Fmt::VINTRP:
      add(in.src[0].reg, 1, false);
      add(reg::kM0, 1, false);
      add(reg::kExecLo, mask, false);
      add(in.dst, 1, true);
      break;
    case Fmt::DS:
      add(in.src[0].reg, 1, false);
      if (oi.flags & kOpStore || in.op == Op::ds_bpermute_b32)
        add(in.src[1].reg, 1, false);
      add(reg::kExecLo, mask, false);
      if (!(oi.flags & kOpNoDst)) add(in.dst, 1, true);
      break;
    case Fmt::MUBUF: case Fmt::MTBUF: {
      uint32_t na = ((in.aux & kBufOffen) ? 1 : 0) + ((in.aux & kBufIdxen) ? 1 : 0);
      if (na) add(in.src[0].reg, na, false);
      add(in.src[1].reg, 4, false);
      src(in.src[2], 1);
      add(reg::kExecLo, mask, false);
      add(in.dst, VmemDataCount(in.op, in.aux), (oi.flags & kOpStore) == 0);
      break;
    }
    case Fmt::MIMG:
      add(in.src[0].reg, in.imm ? in.imm : 1, false);
      add(in.src[1].reg, 8, false);
      if (oi.flags & kOpSample) add(in.src[2].reg, 4, false);
      add(reg::kExecLo, mask, false);
      add(in.dst, VmemDataCount(in.op, in.aux), true);
      break;
    case Fmt::EXP:
      for (int k = 0; k < 4; ++k)
        if (in.aux & (1 << k)) add(in.src[k].reg, 1, false);
      add(reg::kExecLo, mask, false);
      break;
    default: {  // VALU
      for (int k = 0; k < in.nsrc; ++k) {
        uint32_t c = 1;
        if (in.op == Op::v_cndmask_b32 && k == 2) c = mask;
        src(in.src[k], c);
      }
      if (in.op == Op::v_movrels_b32 || in.op == Op::v_movreld_b32)
        add(reg::kM0, 1, false);
      add(reg::kExecLo, mask, false);
      if (oi.flags & kOpNoDst) break;
      if (oi.fmt == Fmt::VOPC) add(in.dst, mask, true);
      else if (in.op == Op::v_movreld_b32) {
        // destination is dst + M0: unknown register; the emitter waits for
        // all VGPR loads before relative writes (see translator).
        add(in.dst, 1, true);
      } else add(in.dst, 1, true);
      break;
    }
  }
  return n;
}

namespace {

// Event counters.
enum Ctr { kVm = 0, kExp = 1, kLgkm = 2, kNumCtr = 3 };

struct WaitState {
  // Pending events: register (0..511), counter, 1-based issue score.
  // vm / lgkm entries are pending writes, exp entries pending export reads.
  struct Pend { uint16_t reg; uint8_t ctr; uint32_t score; };
  static constexpr int kMax = 192;
  uint32_t issued[kNumCtr] = {0, 0, 0};
  bool smem_pending = false;  // lgkm out of order
  int n = 0;
  Pend p[kMax];
  void Clear() { n = 0; smem_pending = false; }
  // [v2] copy of the live entries only (the table is 1.5 KB; a forward
  // branch copied all of it before).
  void CopyFrom(const WaitState& o) {
    for (int c = 0; c < kNumCtr; ++c) issued[c] = o.issued[c];
    smem_pending = o.smem_pending;
    n = o.n;
    std::memcpy(p, o.p, sizeof(Pend) * size_t(n));
  }
  bool Empty() const { return n == 0; }
  bool Full() const { return n >= kMax; }
  void Set(uint16_t reg, Ctr c, uint32_t s) {
    for (int i = 0; i < n; ++i)
      if (p[i].reg == reg && p[i].ctr == c) { p[i].score = s; return; }
    if (n < kMax) p[n++] = {reg, uint8_t(c), s};
  }
  void ClearReg(uint16_t reg) {  // overwritten by a non-memory instruction
    for (int i = 0; i < n;) {
      if (p[i].reg == reg && p[i].ctr != kExp) p[i] = p[--n]; else ++i;
    }
  }
  void Retire(Ctr c, uint32_t done) {
    for (int i = 0; i < n;) {
      if (p[i].ctr == c && p[i].score <= done) p[i] = p[--n]; else ++i;
    }
  }
  // Merge with a branch-target state (relative positions, conservative).
  void Merge(const WaitState& o) {
    uint32_t ni[kNumCtr];
    for (int c = 0; c < kNumCtr; ++c) ni[c] = std::max(issued[c], o.issued[c]);
    // rebase mine
    for (int i = 0; i < n; ++i)
      p[i].score = ni[p[i].ctr] - (issued[p[i].ctr] - p[i].score);
    for (int j = 0; j < o.n; ++j) {
      const Pend& q = o.p[j];
      uint32_t s = ni[q.ctr] - (o.issued[q.ctr] - q.score);
      bool found = false;
      for (int i = 0; i < n; ++i)
        if (p[i].reg == q.reg && p[i].ctr == q.ctr) {
          p[i].score = std::max(p[i].score, s);  // more recent = later score
          found = true;
          break;
        }
      if (!found && n < kMax) p[n++] = {q.reg, q.ctr, s};
    }
    for (int c = 0; c < kNumCtr; ++c) issued[c] = ni[c];
    smem_pending |= o.smem_pending;
  }
};
uint32_t RegIndex(uint16_t r) { return r >= 256 ? r - 256 + 256 : r; }

// [v2] The current state with a (counter, register) -> list position index:
// the same list operations in the same order as WaitState's (so merges of
// a full table drop the same entries and the output is identical), but the
// per-instruction searches are O(1) lookups instead of scans of up to 192
// pending entries (the pass was ~60 % of the translation time on the host).
struct IndexedState {
  static constexpr int kRegs = 576;  // VGPRs 256..511 + up to 16 past the end
  WaitState s;
  int16_t idx[kNumCtr][kRegs];
  IndexedState() { std::memset(idx, 0xFF, sizeof(idx)); }
  int16_t& At(uint16_t reg, uint8_t ctr) { return idx[ctr][reg]; }
  void RemoveAt(int i) {
    WaitState::Pend& e = s.p[i];
    At(e.reg, e.ctr) = -1;
    --s.n;
    if (i != s.n) {
      e = s.p[s.n];
      At(e.reg, e.ctr) = int16_t(i);
    }
  }
  void Clear() {
    for (int i = 0; i < s.n; ++i) At(s.p[i].reg, s.p[i].ctr) = -1;
    s.Clear();
  }
  void Assign(const WaitState& o) {
    for (int i = 0; i < s.n; ++i) At(s.p[i].reg, s.p[i].ctr) = -1;
    s.CopyFrom(o);
    for (int i = 0; i < s.n; ++i) At(s.p[i].reg, s.p[i].ctr) = int16_t(i);
  }
  void Set(uint16_t reg, Ctr c, uint32_t score) {
    int16_t& x = At(reg, uint8_t(c));
    if (x >= 0) { s.p[x].score = score; return; }
    if (s.n < WaitState::kMax) {
      x = int16_t(s.n);
      s.p[s.n++] = {reg, uint8_t(c), score};
    }
  }
  // WaitState::ClearReg: the scan removes the vm / lgkm entries of |reg| in
  // list order (swap with the last); the lower position goes first, then
  // the other wherever it is now (it moved down if it was the last).
  void ClearReg(uint16_t reg) {
    int16_t a = At(reg, kVm), b = At(reg, kLgkm);
    if (a < 0 && b < 0) return;
    if (a >= 0 && b >= 0) {
      RemoveAt(std::min(a, b));
      int16_t o = a < b ? At(reg, kLgkm) : At(reg, kVm);
      if (o >= 0) RemoveAt(o);
      return;
    }
    RemoveAt(a >= 0 ? a : b);
  }
  void Retire(Ctr c, uint32_t done) {
    for (int i = 0; i < s.n;) {
      if (s.p[i].ctr == c && s.p[i].score <= done) RemoveAt(i); else ++i;
    }
  }
  // WaitState::Merge with the lookup through the index.
  void Merge(const WaitState& o) {
    uint32_t ni[kNumCtr];
    for (int c = 0; c < kNumCtr; ++c) ni[c] = std::max(s.issued[c], o.issued[c]);
    for (int i = 0; i < s.n; ++i)
      s.p[i].score = ni[s.p[i].ctr] - (s.issued[s.p[i].ctr] - s.p[i].score);
    for (int j = 0; j < o.n; ++j) {
      const WaitState::Pend& q = o.p[j];
      uint32_t sc = ni[q.ctr] - (o.issued[q.ctr] - q.score);
      int16_t& x = At(q.reg, q.ctr);
      if (x >= 0) {
        s.p[x].score = std::max(s.p[x].score, sc);
      } else if (s.n < WaitState::kMax) {
        x = int16_t(s.n);
        s.p[s.n++] = {q.reg, q.ctr, sc};
      }
    }
    for (int c = 0; c < kNumCtr; ++c) s.issued[c] = ni[c];
    s.smem_pending |= o.smem_pending;
  }
};

// [v2] Branch-target states from a per-thread free list (no malloc / free
// per forward branch).
thread_local std::vector<WaitState*> t_free_states;
WaitState* AllocState(const WaitState& from) {
  WaitState* w;
  if (t_free_states.empty()) {
    w = new WaitState;
  } else {
    w = t_free_states.back();
    t_free_states.pop_back();
  }
  w->CopyFrom(from);
  return w;
}
void FreeState(WaitState* w) {
  if (w) t_free_states.push_back(w);
}

}  // namespace

void InsertWaitsAndHazards(Program& p, const PassOptions& o,
                           std::vector<Inst>& out) {
  out.clear();
  out.reserve(p.insts.size() + p.insts.size() / 8 + 8);
  // labels: instruction index -> list of labels at that index
  size_t nl = p.labels.size();
  std::vector<int32_t> new_label_pos(nl, -1);
  // (position, label) sorted by position
  std::vector<std::pair<int32_t, int32_t>> lab;
  lab.reserve(nl);
  for (size_t l = 0; l < nl; ++l)
    if (p.labels[l] >= 0) lab.push_back({p.labels[l], int32_t(l)});
  std::sort(lab.begin(), lab.end());
  size_t li = 0;
  // pending states for forward branch targets
  std::vector<WaitState*> label_state(nl, nullptr);
  IndexedState cs;
  WaitState& cur = cs.s;
  bool cur_reachable = true;
  RegAccess acc[24];

  // Hazard state (gfx10.3 + optional gfx10.1).
  bool salu_exec_write = false;
  std::bitset<128> sgpr_read_by_vmem, sgpr_read_by_smem;
  bool nonvalu_exec_read = false;
  bool has_vmem = false, has_ds = false, branch_after_vmem = false,
       branch_after_ds = false;

  auto emit_wait = [&](int vm, int ex, int lg) {
    Inst w;
    w.op = Op::s_waitcnt;
    w.imm = WaitcntImm(vm, ex, lg);
    out.push_back(w);
    if (vm == 0) sgpr_read_by_vmem.reset();
    if (lg == 0) sgpr_read_by_smem.reset();
  };
  auto apply_wait = [&](int vm, int ex, int lg) {
    if (vm >= 0) cs.Retire(kVm, cur.issued[kVm] - uint32_t(vm));
    if (ex >= 0) cs.Retire(kExp, cur.issued[kExp] - uint32_t(ex));
    if (lg >= 0) {
      cs.Retire(kLgkm, cur.issued[kLgkm] - uint32_t(lg));
      if (lg == 0) cur.smem_pending = false;
    }
  };
  auto wait_all = [&]() {
    bool any = !cur.Empty();
    if (any) {
      emit_wait(0, 0, 0);
      apply_wait(0, 0, 0);
    }
  };

  for (size_t i = 0; i <= p.insts.size(); ++i) {
    // Labels bound here: merge incoming branch states.
    if (li < lab.size() && size_t(lab[li].first) == i) {
      for (; li < lab.size() && size_t(lab[li].first) == i; ++li) {
        int32_t l = lab[li].second;
        new_label_pos[size_t(l)] = int32_t(out.size());
        if (label_state[size_t(l)]) {
          if (cur_reachable) cs.Merge(*label_state[size_t(l)]);
          else { cs.Assign(*label_state[size_t(l)]); cur_reachable = true; }
          FreeState(label_state[size_t(l)]);
          label_state[size_t(l)] = nullptr;
        }
      }
      if (!cur_reachable) { cs.Clear(); cur_reachable = true; }
      // Branch targets end the "VMEM then branch" window per ACO: nothing.
    }
    if (i == p.insts.size()) break;
    const Inst& in = p.insts[i];
    const OpInfo& oi = Info(in.op);
    if (!cur_reachable) cur_reachable = true;  // code after unconditional jump

    // ---- waits needed by this instruction's register accesses
    int n = GetRegAccess(in, o.wave64, acc, 24);
    int need_vm = -1, need_exp = -1, need_lg = -1;
    // [v2] per accessed register through the index (an entry hit by several
    // accesses gives the same v: min is unchanged).
    for (int a = 0; a < n && cur.n; ++a) {
      uint32_t r0 = RegIndex(acc[a].reg);
      for (uint32_t r = r0; r < r0 + acc[a].count && r < uint32_t(IndexedState::kRegs); ++r) {
        for (int c = 0; c < kNumCtr; ++c) {
          if (c == kExp && !acc[a].write) continue;
          int16_t x = cs.idx[c][r];
          if (x < 0) continue;
          const WaitState::Pend& pe = cur.p[x];
          int v = int(cur.issued[pe.ctr] - pe.score);
          if (pe.ctr == kLgkm && cur.smem_pending) v = 0;
          int& need = pe.ctr == kVm ? need_vm : (pe.ctr == kExp ? need_exp : need_lg);
          need = need < 0 ? v : std::min(need, v);
        }
      }
    }
    if (need_vm > 63) need_vm = 63;
    if (need_lg > 63) need_lg = 63;
    if (need_exp > 7) need_exp = 7;
    // Leaving the shader / jumping to an epilog / backward branch: drain.
    // [dtm hook M2] a call (s_swappc_b64, the shared memexport body) too: the
    // callee is analyzed from an empty state.
    bool drain = in.op == Op::s_setpc_b64 || in.op == Op::s_swappc_b64;
    if ((oi.flags & kOpBranch) && in.label >= 0 &&
        p.labels[size_t(in.label)] >= 0 && size_t(p.labels[size_t(in.label)]) <= i)
      drain = true;
    if (drain) {
      wait_all();
    } else if (need_vm >= 0 || need_exp >= 0 || need_lg >= 0) {
      emit_wait(need_vm, need_exp, need_lg);
      apply_wait(need_vm, need_exp, need_lg);
    }

    // ---- hazards (gfx10.3)
    bool is_salu = oi.fmt == Fmt::SOP1 || oi.fmt == Fmt::SOP2 ||
                   oi.fmt == Fmt::SOPC || oi.fmt == Fmt::SOPK ||
                   oi.fmt == Fmt::SOPP;
    bool is_valu = oi.fmt == Fmt::VOP1 || oi.fmt == Fmt::VOP2 ||
                   oi.fmt == Fmt::VOP3 || oi.fmt == Fmt::VOPC ||
                   oi.fmt == Fmt::VINTRP;
    bool is_vmem = oi.fmt == Fmt::MUBUF || oi.fmt == Fmt::MTBUF ||
                   oi.fmt == Fmt::MIMG;
    bool writes_exec = false, reads_exec = false;
    for (int a = 0; a < n; ++a) {
      if (acc[a].reg == reg::kExecLo || acc[a].reg == reg::kExecHi) {
        if (acc[a].write) writes_exec = true; else reads_exec = true;
      }
    }
    // NSA MIMG (we never emit NSA; non-NSA MIMG is unaffected) - kept for
    // completeness: ACO inserts s_nop 0 between an SALU exec write and a
    // 4+ dword NSA MIMG.
    salu_exec_write = is_salu && writes_exec;

    if (o.gfx101_hazards) {
      // VMEMtoScalarWriteHazard
      if (is_vmem || oi.fmt == Fmt::DS) {
        for (int a = 0; a < n; ++a)
          if (!acc[a].write && acc[a].reg < 128)
            for (uint32_t c = 0; c < acc[a].count; ++c)
              if (acc[a].reg + c < 128) sgpr_read_by_vmem.set(acc[a].reg + c);
      } else if (is_salu || oi.fmt == Fmt::SMEM) {
        bool hit = false;
        for (int a = 0; a < n; ++a)
          if (acc[a].write && acc[a].reg < 128 && acc[a].reg != reg::kScc)
            for (uint32_t c = 0; c < acc[a].count; ++c)
              if (acc[a].reg + c < 128 && sgpr_read_by_vmem.test(acc[a].reg + c))
                hit = true;
        if (hit) {
          sgpr_read_by_vmem.reset();
          Inst d; d.op = Op::s_waitcnt_depctr; d.imm = 0xFFE3;
          out.push_back(d);
        }
      } else if (is_valu) {
        sgpr_read_by_vmem.reset();
      }
      // VcmpxExecWARHazard
      if (!is_valu && reads_exec) {
        nonvalu_exec_read = true;
      } else if (is_valu && nonvalu_exec_read) {
        if (writes_exec) {
          nonvalu_exec_read = false;
          Inst d; d.op = Op::s_waitcnt_depctr; d.imm = 0xFFFE;
          out.push_back(d);
        } else {
          for (int a = 0; a < n; ++a)
            if (acc[a].write && acc[a].reg < 128) nonvalu_exec_read = false;
        }
      }
      // SMEMtoVectorWriteHazard
      if (oi.fmt == Fmt::SMEM) {
        for (int a = 0; a < n; ++a)
          if (!acc[a].write)
            for (uint32_t c = 0; c < acc[a].count; ++c)
              if (acc[a].reg + c < 128) sgpr_read_by_smem.set(acc[a].reg + c);
      } else if (is_valu) {
        bool hit = false;
        for (int a = 0; a < n; ++a)
          if (acc[a].write && acc[a].reg < 128)
            for (uint32_t c = 0; c < acc[a].count; ++c)
              if (sgpr_read_by_smem.test(acc[a].reg + c)) hit = true;
        if (hit) {
          sgpr_read_by_smem.reset();
          Inst d; d.op = Op::s_mov_b32; d.dst = reg::kNull; d.nsrc = 1;
          d.src[0] = Src::Code(reg::kInt0);
          out.push_back(d);
        }
      } else if (is_salu && oi.fmt != Fmt::SOPP && !(oi.flags & kOpNoDst)) {
        sgpr_read_by_smem.reset();
      }
      // LdsBranchVmemWARHazard
      if (is_vmem) {
        if (branch_after_ds) {
          Inst d; d.op = Op::s_waitcnt_vscnt; d.dst = reg::kNull; d.imm = 0;
          out.push_back(d);
        }
        branch_after_vmem = branch_after_ds = has_ds = false;
        has_vmem = true;
      } else if (oi.fmt == Fmt::DS) {
        if (branch_after_vmem) {
          Inst d; d.op = Op::s_waitcnt_vscnt; d.dst = reg::kNull; d.imm = 0;
          out.push_back(d);
        }
        branch_after_vmem = branch_after_ds = has_vmem = false;
        has_ds = true;
      } else if (oi.flags & kOpBranch) {
        branch_after_vmem |= has_vmem;
        branch_after_ds |= has_ds;
        has_vmem = has_ds = false;
      }
    }

    // ---- emit the instruction, then record what it leaves pending
    out.push_back(in);
    if (cur.Full()) {  // keep the sparse table bounded
      out.pop_back();
      wait_all();
      out.push_back(in);
    }
    if (oi.fmt == Fmt::SMEM) {
      uint32_t s = ++cur.issued[kLgkm];
      cur.smem_pending = true;
      for (uint32_t c = 0; c < SmemCount(in.op); ++c)
        cs.Set(uint16_t(RegIndex(uint16_t(in.dst + c))), kLgkm, s);
    } else if (is_vmem || (oi.fmt == Fmt::DS && !(oi.flags & kOpNoDst))) {
      if (!(oi.flags & kOpStore)) {
        Ctr ctr = oi.fmt == Fmt::DS ? kLgkm : kVm;
        uint32_t s = ++cur.issued[ctr];
        for (uint32_t c = 0; c < VmemDataCount(in.op, in.aux); ++c)
          cs.Set(uint16_t(RegIndex(uint16_t(in.dst + c))), ctr, s);
      }
    } else if (oi.fmt == Fmt::EXP) {
      uint32_t s = ++cur.issued[kExp];
      for (int k = 0; k < 4; ++k)
        if (in.aux & (1 << k)) cs.Set(uint16_t(RegIndex(in.src[k].reg)), kExp, s);
      // [dt-j3] An export reads EXEC after it issues (ACO aco_insert_waitcnt:
      // insert_wait_entry(exec, export event)): an EXEC write before the
      // export retired waits for expcnt. Without it the TES frame's
      // "exp prim" + the vertex-lane EXEC right after hung the GPU (dt-j);
      // the VS frame had a barrier in between.
      cs.Set(reg::kExecLo, kExp, s);
      cs.Set(reg::kExecHi, kExp, s);
    } else if (in.op == Op::s_sendmsg) {
      ++cur.issued[kLgkm];
    }
    // Registers this instruction overwrote (non-memory) are no longer
    // waiting for a memory result (the wait above already covered them).
    if (oi.fmt != Fmt::SMEM && !is_vmem && oi.fmt != Fmt::DS && cur.n) {
      for (int a = 0; a < n; ++a)
        if (acc[a].write)
          for (uint32_t c = 0; c < acc[a].count; ++c)
            cs.ClearReg(uint16_t(RegIndex(uint16_t(acc[a].reg + c))));
    }
    // Branch: record state for the target; unconditional ends the path.
    if ((oi.flags & kOpBranch) && in.label >= 0) {
      int32_t t = p.labels[size_t(in.label)];
      if (t > int32_t(i)) {
        WaitState*& ls = label_state[size_t(in.label)];
        if (!ls) ls = AllocState(cur);
        else ls->Merge(cur);
      }
      if (in.op == Op::s_branch) {
        cur_reachable = false;
        cs.Clear();
      }
    }
    if (in.op == Op::s_endpgm) {
      cur_reachable = false;
      cs.Clear();
    }
  }
  for (auto* s : label_state) FreeState(s);
  (void)salu_exec_write;
  p.insts.swap(out);
  for (size_t l = 0; l < nl; ++l) p.labels[l] = new_label_pos[l];
}

}  // namespace dt
