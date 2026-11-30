// XPS360 xd4 (ps5_poll_park, OFF by default): guest memory-poll self-loops
// get a call to the park helper on their loop-back path. Included by
// ppc_translator.cc. The helper (kernel/xps360_poll_park_rt.inc) lets a young
// wait spin on, and parks one that has spun ps5_poll_park_spin_us: it asks
// for a fiber switch when another fiber is ready on the guest CPU, else
// sleeps ps5_poll_park_us. Every iteration still runs and re-reads memory -
// nothing is removed, hoisted or reordered; only the time between iterations
// grows once a wait has proven long.
//
// Runs on the optimized HIR after register allocation, just before the JIT
// assembles it or way 3 (native) lowers it, so both get the same loops. The
// call is one void DELAY_EXECUTION marked with xps360_poll_park_flag_*; its
// src1 carries the loop branch's condition (not part of the opcode's
// signature, so sequence selection and every pass ignore it): the backend
// calls the helper only when that condition says the loop goes round again,
// never on the way out, so a poll that is already satisfied costs one test.
//
// A loop qualifies only if (default-deny):
//  - it is one block branching to itself conditionally (once);
//  - before that branch there are only guest loads, context loads/stores,
//    pure integer data ops, preempt checks, barriers, delay hints and
//    locals; no store to guest memory, no call, no atomic, no clock read;
//  - the branch condition comes from a loaded value (it waits on memory);
//  - every load address is the same each time round: it may not come from a
//    loaded value or from a guest register the loop itself writes. That
//    keeps walking loops (strlen, list walks, scans) out - they finish on
//    their own and must never be slowed down.
// Delay-only loops (db16cyc counters without a load) are left alone: their
// length is the point, parking would stretch it.

#include <atomic>
#include <unordered_set>
#include <vector>

#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/xps360_xd.h"
#include "xenia/cpu/backend/backend.h"
#include "xenia/cpu/function.h"
#include "xenia/cpu/hir/hir_builder.h"

DEFINE_bool(ps5_poll_park, false,
            "XPS360 xd4: guest loops that poll one memory address (load, "
            "test, branch back) spin for ps5_poll_park_spin_us, then park: a "
            "fiber switch when another guest thread is ready on that CPU, "
            "else a short host sleep (ps5_poll_park_us), so a long wait stops "
            "burning a core. JIT and way 3 (native) code compiled while it "
            "is on. Off: loops compile as before.",
            "CPU");
DEFINE_uint32(ps5_poll_park_spin_us, 20,
              "XPS360 xd4: how long a poll loop spins before it parks (us).",
              "CPU");
DEFINE_uint32(ps5_poll_park_us, 50,
              "XPS360 xd4: one parked sleep (us); a parked wait notices its "
              "memory change at most this much later.",
              "CPU");

namespace xe {
namespace cpu {
namespace xps360_park {

using namespace xe::cpu::hir;

// Pure integer data ops a poll may apply to the loaded value or its address.
bool DataOp(const OpcodeInfo* op) {
  return op == &OPCODE_ASSIGN_info || op == &OPCODE_CAST_info ||
         op == &OPCODE_ZERO_EXTEND_info || op == &OPCODE_SIGN_EXTEND_info ||
         op == &OPCODE_TRUNCATE_info || op == &OPCODE_BYTE_SWAP_info ||
         op == &OPCODE_AND_info || op == &OPCODE_AND_NOT_info ||
         op == &OPCODE_OR_info || op == &OPCODE_XOR_info ||
         op == &OPCODE_NOT_info || op == &OPCODE_SHL_info ||
         op == &OPCODE_SHR_info || op == &OPCODE_SHA_info ||
         op == &OPCODE_ROTATE_LEFT_info || op == &OPCODE_ADD_info ||
         op == &OPCODE_SUB_info || op == &OPCODE_SELECT_info ||
         op == &OPCODE_COMPARE_EQ_info || op == &OPCODE_COMPARE_NE_info ||
         op == &OPCODE_COMPARE_SLT_info || op == &OPCODE_COMPARE_SLE_info ||
         op == &OPCODE_COMPARE_SGT_info || op == &OPCODE_COMPARE_SGE_info ||
         op == &OPCODE_COMPARE_ULT_info || op == &OPCODE_COMPARE_ULE_info ||
         op == &OPCODE_COMPARE_UGT_info || op == &OPCODE_COMPARE_UGE_info;
}

bool IsIntType(TypeName t) {
  return t == INT8_TYPE || t == INT16_TYPE || t == INT32_TYPE ||
         t == INT64_TYPE;
}

// The value operands an instruction reads, by its signature.
int Sources(const Instr* i, const Value* out[3]) {
  int n = 0;
  const uint32_t sig = i->opcode->signature;
  if (GET_OPCODE_SIG_TYPE_SRC1(sig) == OPCODE_SIG_TYPE_V) out[n++] = i->src1.value;
  if (GET_OPCODE_SIG_TYPE_SRC2(sig) == OPCODE_SIG_TYPE_V) out[n++] = i->src2.value;
  if (GET_OPCODE_SIG_TYPE_SRC3(sig) == OPCODE_SIG_TYPE_V) out[n++] = i->src3.value;
  return n;
}

// Why |block| is not a poll loop, or nullptr when it got the park call.
const char* TryBlock(HIRBuilder* builder, Block* block) {
  Instr* loop_branch = nullptr;
  for (Instr* i = block->instr_head; i; i = i->next) {
    Label* target = nullptr;
    if (i->opcode == &OPCODE_BRANCH_info) {
      target = i->src1.label;
    } else if (i->opcode == &OPCODE_BRANCH_TRUE_info ||
               i->opcode == &OPCODE_BRANCH_FALSE_info) {
      target = i->src2.label;
    }
    if (!target || target->block != block) {
      continue;
    }
    if (i->opcode == &OPCODE_BRANCH_info) {
      return "unconditional self-branch";
    }
    if (loop_branch) {
      return "two self-branches";
    }
    loop_branch = i;
  }
  if (!loop_branch) {
    return nullptr;  // not a self-loop at all (not counted)
  }
  const Value* cond = loop_branch->src1.value;
  if (!cond || cond->IsConstant() || !IsIntType(cond->type)) {
    return "branch condition constant or not an integer";
  }
  // Pass 1: the guest registers (context offsets) the body writes.
  std::vector<uint32_t> written;
  for (Instr* i = block->instr_head; i != loop_branch; i = i->next) {
    if (i->opcode == &OPCODE_STORE_CONTEXT_info) {
      written.push_back(uint32_t(i->src1.offset));
    }
  }
  auto is_written = [&](uint32_t offset) {
    for (uint32_t w : written) {
      if (w == offset) return true;
    }
    return false;
  };
  // Pass 2: what each value derives from.
  std::unordered_set<const Value*> from_load, varies;
  bool saw_load = false;
  for (Instr* i = block->instr_head; i != loop_branch; i = i->next) {
    if (i->IsFake()) {
      continue;
    }
    const OpcodeInfo* op = i->opcode;
    if (op == &OPCODE_CHECK_PREEMPT_info || op == &OPCODE_MEMORY_BARRIER_info ||
        op == &OPCODE_LOAD_BARRIER_info ||
        op == &OPCODE_CONTEXT_BARRIER_info ||
        op == &OPCODE_DELAY_EXECUTION_info ||
        op == &OPCODE_STORE_CONTEXT_info || op == &OPCODE_STORE_LOCAL_info) {
      continue;
    }
    if (op == &OPCODE_LOAD_CONTEXT_info) {
      if (i->dest && is_written(uint32_t(i->src1.offset))) {
        varies.insert(i->dest);
      }
      continue;
    }
    if (op == &OPCODE_LOAD_LOCAL_info) {
      if (i->dest) varies.insert(i->dest);  // unknown origin: assume it moves
      continue;
    }
    if (op == &OPCODE_LOAD_info || op == &OPCODE_LOAD_OFFSET_info) {
      const Value* srcs[3];
      int n = Sources(i, srcs);
      for (int k = 0; k < n; ++k) {
        if (from_load.count(srcs[k]) || varies.count(srcs[k])) {
          return "load address changes each time round (a walk, not a poll)";
        }
      }
      saw_load = true;
      if (i->dest) from_load.insert(i->dest);
      continue;
    }
    if (DataOp(op)) {
      if (i->dest) {
        const Value* srcs[3];
        int n = Sources(i, srcs);
        for (int k = 0; k < n; ++k) {
          if (from_load.count(srcs[k])) from_load.insert(i->dest);
          if (varies.count(srcs[k])) varies.insert(i->dest);
        }
      }
      continue;
    }
    return GetOpcodeName(op);  // a call, store, atomic, clock read, float...
  }
  if (!saw_load) {
    return "no memory load (delay loop)";
  }
  if (!from_load.count(cond)) {
    return "branch condition not from the loaded value";
  }
  // The park call, right before the loop branch.
  Block* saved = builder->current_block();
  if (!saved) {
    return "no current block";
  }
  builder->DelayExecution();
  Instr* park = saved->instr_tail;
  if (!park || park->opcode != &OPCODE_DELAY_EXECUTION_info) {
    return "internal: park instruction not appended";
  }
  park->flags = loop_branch->opcode == &OPCODE_BRANCH_TRUE_info
                    ? xe::cpu::backend::xps360_poll_park_flag_true
                    : xe::cpu::backend::xps360_poll_park_flag_false;
  park->src1.value = loop_branch->src1.value;  // read by the backend only
  park->MoveBefore(loop_branch);
  park->ordinal = loop_branch->ordinal;
  return nullptr;
}

// Instruments every poll self-loop of |function| (native: way 3 compile).
void Instrument(GuestFunction* function, HIRBuilder* builder, bool native) {
  if (!cvars::ps5_poll_park) {
    return;
  }
  static std::atomic<uint32_t> logged{0};
  for (Block* block = builder->first_block(); block; block = block->next) {
    bool self_loop = false;
    for (Instr* i = block->instr_head; i && !self_loop; i = i->next) {
      if ((i->opcode == &OPCODE_BRANCH_info && i->src1.label &&
           i->src1.label->block == block) ||
          ((i->opcode == &OPCODE_BRANCH_TRUE_info ||
            i->opcode == &OPCODE_BRANCH_FALSE_info) &&
           i->src2.label && i->src2.label->block == block)) {
        self_loop = true;
      }
    }
    if (!self_loop) {
      continue;
    }
    uint32_t guest = 0;
    for (Instr* i = block->instr_head; i; i = i->next) {
      if (i->opcode == &OPCODE_SOURCE_OFFSET_info) {
        guest = uint32_t(i->src1.offset);
        break;
      }
    }
    const char* why = TryBlock(builder, block);
    uint32_t n = logged.load(std::memory_order_relaxed);
    if (why) {
      xps360_xd::park_rejected.fetch_add(1, std::memory_order_relaxed);
      if (n < 48 && logged.compare_exchange_strong(n, n + 1)) {
        XELOGI("XPS360 xd4 park: self-loop {:08X} in {:08X} ({}) left alone: {}",
               guest, function ? function->address() : 0,
               native ? "native" : "JIT", why);
      }
      continue;
    }
    (native ? xps360_xd::park_loops_native : xps360_xd::park_loops_jit)
        .fetch_add(1, std::memory_order_relaxed);
    if (n < 48 && logged.compare_exchange_strong(n, n + 1)) {
      XELOGI("XPS360 xd4 park: poll loop {:08X} in {:08X} ({}) gets the park "
             "call",
             guest, function ? function->address() : 0,
             native ? "native" : "JIT");
    }
  }
}

}  // namespace xps360_park
}  // namespace cpu
}  // namespace xe
