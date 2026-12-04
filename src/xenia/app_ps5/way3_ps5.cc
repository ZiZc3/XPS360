/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * Way 3 prototype and the B-vs-C battle (PLAN-NATIVE.md).                   *
 *                                                                            *
 * C = way 3: Edge's PowerPC front end makes its optimized HIR for a         *
 * function (the translator's tap hands it over instead of the x64          *
 * emitter), this file lowers the HIR to LLVM IR, and LLVM compiles it to    *
 * x86 ON THE PS5.                                                            *
 * B = the same function from the GTA IV native module (ReXGlue, PC-built).  *
 *                                                                            *
 * The battle: gta4_battle.cpp gives each test function a strong sub_X that  *
 * calls xps360_battle_dispatch, so every caller (native code, doors,        *
 * indirect calls) reaches it. Every 5 s the phase flips between B and C;    *
 * each call is timed in TSC cycles. The log prints cycles per call per      *
 * side and the winner.                                                       *
 *                                                                            *
 * Context: native code keeps vector registers with lanes reversed; C loads  *
 * them reversed into Edge's lane order and stores them back reversed, so    *
 * B, C and every native callee share one context. Calls from C go straight  *
 * to the module's native functions (same as B's direct calls).              *
 * An operation this prototype doesn't lower takes the function out of the   *
 * battle (logged), never a guess.                                           *
 ******************************************************************************
 */

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <immintrin.h>
#include <cstring>
#include <deque>
#include <mutex>
#include <condition_variable>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <pthread.h>
#include <pthread_np.h>
#include <thread>  // XPS360 fcr2 include
#include <setjmp.h>
#include <functional>
#include <unistd.h>

#include "third_party/fmt/include/fmt/format.h"
#include "xenia/base/xps360_writer.h"  // XPS360 6p include

#include "llvm/ExecutionEngine/Orc/Core.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/MDBuilder.h"  // XPS360 6u
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsX86.h"
#include "llvm/ExecutionEngine/Orc/ObjectLinkingLayer.h"
#include "llvm/ExecutionEngine/Orc/CompileUtils.h"
#include "llvm/ExecutionEngine/ObjectCache.h"
#include "llvm/ExecutionEngine/JITLink/JITLinkMemoryManager.h"
#include "llvm/ExecutionEngine/Orc/Shared/AllocationActions.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/Support/CodeGen.h"
#include <sys/stat.h>
#include <dirent.h>
#include <cstdio>
#include "xenia/base/memory.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/CommandLine.h"

#include "xenia/base/clock.h"
#include "xenia/base/cvar.h"
#include "xenia/base/exception_handler.h"
DECLARE_bool(break_on_unimplemented_instructions);
DECLARE_bool(ps5_poll_park);  // XPS360 xd4 (cpu/ppc/xps360_poll_park.inc)
// XPS360 6u: faster native code (codegen switches; both are part of the w3pack
// key, so changing one makes new packs).
DEFINE_bool(ps5_way3_direct_extern, true,
            "XPS360 6u: way-3 code calls kernel functions (import thunks) "
            "straight through their handler, not through the JIT thunk "
            "(host->guest thunk + JIT code + guest->host thunk).",
            "XPS360");
DEFINE_bool(ps5_way3_e0_branch, true,
            "XPS360 6u: the +4 KiB host offset of guest addresses >= "
            "0xE0000000 as a rarely taken branch (cmp + jae, as the JIT) "
            "instead of xor/cmp/setae/shl/add on every guest memory access.",
            "XPS360");
DEFINE_bool(ps5_way3_inline_lvx, true,
            "XPS360 6u: lvlx/lvrx (unaligned vector loads) inline as one "
            "16-byte load + pshufb instead of a helper call with a byte loop.",
            "XPS360");
DEFINE_bool(ps5_way3_cr_local, true,
            "XPS360 6u: the volatile CR fields (cr0, cr1, cr5-cr7; PPC ABI: "
            "not kept over calls) live in registers inside a way-3 function "
            "and are written to the context only where code may still read "
            "them: guest tail calls / jumps (bctr) and traps. Not at blr "
            "returns or bl calls (callers and callees never read them there).",
            "XPS360");
DEFINE_bool(ps5_way3_inline_cs, true,
            "XPS360 6u: way-3 code runs the uncontended paths of "
            "RtlEnterCriticalSection / RtlLeaveCriticalSection / "
            "RtlTryEnterCriticalSection inline (same memory layout and "
            "atomics as the kernel's); contended ones still call the kernel.",
            "XPS360");
// XPS360 7d: native code part 3 (codegen switches, in the w3pack key too).
DEFINE_bool(ps5_way3_call_cache, true,
            "XPS360 7d: every way-3 call site keeps the native code it last "
            "called in its own cell (bl: one load instead of two page-table "
            "loads; bctrl: a one-entry inline cache keyed by the target). Each "
            "function checks at entry that it is the one asked for (else the "
            "call is redone through the table), so a stale cell is harmless. "
            "Call slow paths are laid out cold.",
            "XPS360");
DEFINE_bool(ps5_way3_fp_fast, true,
            "XPS360 7d: lfs/stfs (single <-> double) keep signaling NaNs "
            "exactly as before, but the NaN fix-up is a rarely taken branch "
            "instead of ~6 instructions on every load/store.",
            "XPS360");
DEFINE_bool(ps5_way3_vperm_xor, true,
            "XPS360 7d: vperm (byte) works in the host lane order: the index "
            "is XOR 3 instead of swapping both inputs and the result "
            "(4 shuffles fewer per vperm, same bytes).",
            "XPS360");
// XPS360 eh1 >>>
DEFINE_bool(ps5_w3_catch_jit, true,
            "XPS360 eh1: way 3 leaves functions with a C++ try/catch (or an "
            "SEH __try), and the callers of RtlUnwind, on the JIT, so an "
            "exception's unwind can land in them (Torchlight). false: as "
            "before eh1.",
            "XPS360");
// XPS360 eh1 <<<
// XPS360 cpn: native share early in a FIRST launch (no caches needed). All
// OFF: with every switch off the compile threads behave as before cpn.
DEFINE_bool(ps5_cpn_meter, false,
            "XPS360 cpn: 'XPS360 cpn:' line every 5 s - queues, LLVM time per "
            "function by stage, time from first use to native (percentiles), "
            "what the JIT-sampled functions are waiting for.",
            "XPS360");
DEFINE_bool(ps5_cpn_frontier, false,
            "XPS360 cpn: a call from native code into a function still on the "
            "JIT (the native/JIT frontier) sends that function to the front of "
            "the LLVM queue after ps5_cpn_frontier_calls calls - no 5 s wait "
            "for the profiler's hot feed.",
            "XPS360");
DEFINE_int32(ps5_cpn_frontier_calls, 2,
             "XPS360 cpn: calls across the frontier before a function is sent "
             "(1..254).",
             "XPS360");
DEFINE_bool(ps5_cpn_spec_queue, false,
            "XPS360 cpn: functions the 6c read-ahead / bulk JIT-compiled "
            "ahead of their first call (they never reach way 3 by themselves) "
            "are queued for LLVM too, at the lowest priority: taken only when "
            "nothing else waits and the frame-time guard allows it.",
            "XPS360");
DEFINE_int32(ps5_cpn_spec_min_free_mib, 240,
             "XPS360 cpn: no ahead-of-use (spec) compiles under this much free "
             "flexible memory (MiB).",
             "XPS360");
DEFINE_int32(ps5_cpn_lazy_batch, 0,
             "XPS360 cpn: functions per lazy (first-call) batch, 1..8; 0 = 8 as "
             "before. Smaller batches let a hot function in sooner.",
             "XPS360");
DEFINE_int32(ps5_cpn_opt, 2,
             "XPS360 cpn: LLVM IR optimisation level of the normal compiles "
             "(1..3; 2 = O2 as before). In the pack key when not 2.",
             "XPS360");
DEFINE_bool(ps5_cpn_tier0, false,
            "XPS360 cpn: while more than ps5_cpn_tier0_backlog functions wait, "
            "first-call / hot / frontier functions are compiled fast (O1, "
            "lighter code generator, not kept in the pack) and recompiled "
            "later at the normal level; the fast copy jumps to the full one "
            "once it is in.",
            "XPS360");
DEFINE_int32(ps5_cpn_tier0_backlog, 32,
             "XPS360 cpn: waiting functions (hot + frontier + lazy) above "
             "which ps5_cpn_tier0 compiles fast.",
             "XPS360");
#include "xenia/base/logging.h"
#include "xenia/cpu/backend/backend.h"
#include "xenia/cpu/backend/x64/x64_backend.h"
#include "xenia/cpu/backend/x64/x64_code_cache.h"
#include "xenia/cpu/backend/x64/x64_function.h"
#include "xenia/cpu/function.h"
#include "xenia/cpu/hir/block.h"
#include "xenia/cpu/hir/hir_builder.h"
#include "xenia/cpu/hir/instr.h"
#include "xenia/cpu/hir/label.h"
#include "xenia/cpu/hir/opcodes.h"
#include "xenia/cpu/hir/value.h"
#include "xenia/cpu/ppc/ppc_context.h"
#include "xenia/cpu/ppc/ppc_frontend.h"
#include "xenia/cpu/processor.h"
#include "xenia/cpu/raw_module.h"
#include "xenia/cpu/thread_state.h"
#include "xenia/memory.h"
#include "xenia/cpu/xps360_native.h"
// 5b: manifest stage 2 + the persistent native-code cache (w3pack).
#include <fcntl.h>
#include <algorithm>
#include <unordered_set>
#include "llvm/Config/llvm-config.h"
#include "llvm/Object/ObjectFile.h"  // 5d: pack object self-check
#include "xenia/app_ps5/xps360_aot.h"
#include "xenia/base/xxhash.h"
#include "xenia/cpu/module.h"
#include "xenia/cpu/symbol.h"
// 5p: content hash of every source that shapes way-3 code (this file, the
// VMX helpers, Edge's PPC front end, HIR, compiler passes, the backend
// context), made by tools/patch_src_ps5.py at every build. The pack key uses
// it instead of this file's __DATE__/__TIME__, so a new eboot keeps the packs
// when none of those sources changed.
// Always generated (no fallback: a silent date/time key would bring back the
// old behaviour, and ninja only tracks a header that exists).
#include "xenia/app_ps5/xps360_w3_codegen.h"

extern thread_local bool (*xps360_hir_tap)(xe::cpu::GuestFunction*,
                                           xe::cpu::hir::HIRBuilder*);

using xe::cpu::GuestFunction;
using xe::cpu::native::NativeFunc;
// Run 55: way-3 tier functions.
// Run 75: C convention. LLVM 18's preserve_most restored the caller's
// argument registers over the new arguments of a musttail call (wrong target
// and return address on every native tail call -> the GTA IV crash/freezes).
// Run 57: the 4th argument (rcx, as in Edge's JIT) is the guest return
// address the function was called with; blr returns when LR equals it.
typedef void (*TierFn)(uint8_t* base, void* ctx, uint32_t target, uint32_t ret);
namespace hir = xe::cpu::hir;
using GuestCtx = xe::cpu::ppc::PPCContext;

//=============================================================================
// Helpers C code calls (absolute addresses baked into the IR)
//=============================================================================
extern "C" void xps360_native_jit_call(GuestCtx* ctx, uint8_t* base);

extern "C" void xps360_way3_call(GuestCtx* ctx, uint8_t* base,
                                 uint32_t target) {
  const uint32_t offset = target - xe::cpu::native::module().code_base;
  NativeFunc* fn = (xps360_native_table &&
                    offset < xe::cpu::native::module().code_size && !(offset & 3))
                       ? xps360_native_table[offset >> 2]
                       : nullptr;
  if (fn) {
    fn(ctx, base);
  } else {
    ctx->native_last_indirect_target = target;
    xps360_native_jit_call(ctx, base);
  }
}

extern "C" uint64_t xps360_way3_clock() {
  return xe::Clock::QueryGuestTickCount();
}

// Way-3 tier (W1/W2): compiled functions by guest address, a sparse table of
// 64 KiB pages of guest code (16384 slots each), filled as functions finish.
namespace way3tier {
constexpr uint32_t kBase = 0x80000000u;
constexpr uint32_t kPages = 0x10000000u >> 16;  // 0x80000000-0x8FFFFFFF
std::atomic<NativeFunc**> g_pages[kPages];
inline NativeFunc* Lookup(uint32_t address) {
  const uint32_t off = address - kBase;
  if (off >= 0x10000000u || (address & 3)) return nullptr;
  NativeFunc** page = g_pages[off >> 16].load(std::memory_order_acquire);
  return page ? page[(off & 0xFFFF) >> 2] : nullptr;
}
void Store(uint32_t address, NativeFunc* fn) {
  const uint32_t off = address - kBase;
  if (off >= 0x10000000u || (address & 3)) return;
  NativeFunc** page = g_pages[off >> 16].load(std::memory_order_acquire);
  if (!page) {
    page = static_cast<NativeFunc**>(std::calloc(16384, sizeof(NativeFunc*)));
    NativeFunc** expected = nullptr;
    if (!g_pages[off >> 16].compare_exchange_strong(expected, page)) {
      std::free(page);
      page = expected;
    }
  }
  page[(off & 0xFFFF) >> 2] = fn;
}
// XPS360 cpn frontier: calls from native code into a function still on the
// JIT, one byte per guest slot (255 = sent). Plain loads/stores: a lost
// increment between two threads only delays the send by one call.
std::atomic<uint8_t*> g_cpn_calls[kPages];
void CpnSend(uint32_t address, int source);  // below (the queues)
inline void CpnFrontierCall(uint32_t address) {
  const uint32_t off = address - kBase;
  if (off >= 0x10000000u || (address & 3)) return;
  uint8_t* page = g_cpn_calls[off >> 16].load(std::memory_order_acquire);
  if (!page) {
    page = static_cast<uint8_t*>(std::calloc(16384, 1));
    if (!page) return;
    uint8_t* expected = nullptr;
    if (!g_cpn_calls[off >> 16].compare_exchange_strong(expected, page)) {
      std::free(page);
      page = expected;
    }
  }
  uint8_t* c = page + ((off & 0xFFFF) >> 2);
  uint8_t v = __atomic_load_n(c, __ATOMIC_RELAXED);
  if (v == 255) return;
  const int want = std::clamp(int(cvars::ps5_cpn_frontier_calls), 1, 254);
  if (++v < want) {
    __atomic_store_n(c, v, __ATOMIC_RELAXED);
    return;
  }
  __atomic_store_n(c, uint8_t(255), __ATOMIC_RELAXED);
  CpnSend(address, 1);
}
}  // namespace way3tier
// Run 79 helpers (way3_vmx_ps5.cc): the JIT's sequences, through C.
typedef float w3v4f __attribute__((vector_size(16)));
typedef long long w3v2i __attribute__((vector_size(16)));
extern "C" {
w3v2i xps360_way3_unpack(w3v2i src, uint32_t mode);
w3v2i xps360_way3_pack(w3v2i src, uint32_t mode);
w3v4f xps360_way3_pow2(w3v4f src);
w3v4f xps360_way3_log2(w3v4f src);
w3v2i xps360_way3_lvl(const uint8_t* block, uint32_t off);
w3v2i xps360_way3_lvr(const uint8_t* block, uint32_t off);
void xps360_way3_stvl(uint8_t* block, uint32_t off, w3v2i v);
void xps360_way3_stvr(uint8_t* block, uint32_t off, w3v2i v);
uint32_t xps360_way3_load_mmio(void* ctx, uint32_t address);
void xps360_way3_store_mmio(void* ctx, uint32_t address, uint32_t value);
void xps360_way3_trap(void* ctx, uint32_t type);
}
namespace way3tier {
// Run 77: JIT entry per guest address for the slow path (ResolveFunction took
// a global lock on every call: 51,000 waits / 72 ms per frame in GTA IV).
std::atomic<void**> g_jit_pages[kPages];
inline void* LookupJit(uint32_t address) {
  const uint32_t off = address - kBase;
  if (off >= 0x10000000u || (address & 3)) return nullptr;
  void** page = g_jit_pages[off >> 16].load(std::memory_order_acquire);
  return page ? page[(off & 0xFFFF) >> 2] : nullptr;
}
void StoreJit(uint32_t address, void* code) {
  const uint32_t off = address - kBase;
  if (off >= 0x10000000u || (address & 3)) return;
  void** page = g_jit_pages[off >> 16].load(std::memory_order_acquire);
  if (!page) {
    page = static_cast<void**>(std::calloc(16384, sizeof(void*)));
    void** expected = nullptr;
    if (!g_jit_pages[off >> 16].compare_exchange_strong(expected, page)) {
      std::free(page);
      page = expected;
    }
  }
  page[(off & 0xFFFF) >> 2] = code;
}
// XPS360 6u: the extern handler of an import thunk per guest address (direct
// kernel calls from way-3 code); kNotExtern = a plain function (tier call).
std::atomic<void**> g_ext_pages[kPages];
void* const kNotExtern = reinterpret_cast<void*>(uintptr_t(1));
inline void* LookupExtern(uint32_t address) {
  const uint32_t off = address - kBase;
  if (off >= 0x10000000u || (address & 3)) return kNotExtern;
  void** page = g_ext_pages[off >> 16].load(std::memory_order_acquire);
  return page ? page[(off & 0xFFFF) >> 2] : nullptr;
}
void StoreExtern(uint32_t address, void* handler) {
  const uint32_t off = address - kBase;
  if (off >= 0x10000000u || (address & 3)) return;
  void** page = g_ext_pages[off >> 16].load(std::memory_order_acquire);
  if (!page) {
    page = static_cast<void**>(std::calloc(16384, sizeof(void*)));
    void** expected = nullptr;
    if (!g_ext_pages[off >> 16].compare_exchange_strong(expected, page)) {
      std::free(page);
      page = expected;
    }
  }
  page[(off & 0xFFFF) >> 2] = handler;
}
}  // namespace way3tier

// A call from way-3 code: the compiled function, else the JIT runs it
// (Edge's own lane order on both sides - no swaps in the tier).
// Slow path of a way-3 call (inline lookup missed): compiled since, or the JIT.
// Run 56 (trampoline): a way-3 tail call that would leave way 3 (to a function
// still on the JIT) doesn't call: it stores the target in ctx->way3_pending*
// and returns, and whoever called that function continues there. Every guest
// call loop then runs in constant host stack (run 55 overflowed 16 MiB fiber
// stacks in JIT <-> way-3 tail-call loops).
extern "C" uint64_t xps360_w3_native_frames[16];  // XPS360 f3 (x64_emitter.cc)
extern "C" void XPS360D5cReport(void* raw_context, const char* where,
                                uint32_t target, uint64_t frame);  // XPS360 d5c
extern "C" void xps360_way3_tier_call(uint8_t* base, GuestCtx* ctx, uint32_t target,
                                      uint32_t ret) {
  if (uintptr_t(__builtin_frame_address(0)) & 15) {  // XPS360 d5c
    XPS360D5cReport(ctx, "way3_tier_call", target, uintptr_t(__builtin_frame_address(0)));
  }
  for (;;) {
    if (NativeFunc* fn = way3tier::Lookup(target)) {
      reinterpret_cast<TierFn>(fn)(base, ctx, target, ret);
    } else {
      void* code = way3tier::LookupJit(target);
      if (!code) {
        xe::cpu::Function* function = ctx->processor->ResolveFunction(target);
        if (!function) return;
        code = static_cast<xe::cpu::backend::x64::X64Function*>(function)->machine_code();
        if (!code) return;
        way3tier::StoreJit(target, code);
      }
      if (cvars::ps5_cpn_frontier) way3tier::CpnFrontierCall(target);  // XPS360 cpn
      auto* backend =
          static_cast<xe::cpu::backend::x64::X64Backend*>(ctx->processor->backend());
      // XPS360 f3: one stackpoint for the way-3 frames under this JIT call
      // (they keep none), so a longjmp from the JIT code back into a JIT
      // setjmp caller above them is recognized and unwinds them (Fable III's
      // garbage collector: host frames piled up per step until the 16 MiB
      // stack overflowed). Off the JIT's own records the entry is inert: zero
      // memory around its host_stack_, no return address.
      auto* bctx = backend->BackendContextForGuestContext(ctx);
      const uint32_t depth = bctx ? bctx->current_stackpoint_depth : 0;
      const bool record = bctx && bctx->stackpoints && cvars::enable_host_guest_stack_synchronization &&
                          depth + 1 < uint32_t(cvars::max_stackpoints);
      if (record) {
        auto& sp = bctx->stackpoints[depth];
        sp.host_stack_ = reinterpret_cast<uint64_t>(&xps360_w3_native_frames[2]);
        sp.guest_stack_ = uint32_t(ctx->r[1]);
        sp.guest_return_address_ = 0;
        bctx->current_stackpoint_depth = depth + 1;
      }
      backend->host_to_guest_thunk()(code, ctx, reinterpret_cast<void*>(uintptr_t(ret)));
      if (record) bctx->current_stackpoint_depth = depth;
    }
    if (!ctx->way3_pending) return;
    ctx->way3_pending = 0;
    target = ctx->way3_pending_target;
    ret = ctx->way3_pending_ret;
  }
}
// Run 68: lwarx/stwcx through Edge's own reservation protocol (granule
// generations shared by every thread), so JIT and way-3 threads agree on who
// holds a lock. Way 3's private reservation let both sides "win" the same lock
// and GTA IV's loading threads waited forever. HIR values are raw (memory
// byte order); Edge's calls take/return the logical value: swap both ways.
extern "C" uint32_t xps360_way3_rload32(GuestCtx* ctx, uint32_t address) {
  return xe::byte_swap(ctx->processor->backend()->ReservedLoad32(ctx, address));
}
extern "C" uint64_t xps360_way3_rload64(GuestCtx* ctx, uint32_t address) {
  return xe::byte_swap(ctx->processor->backend()->ReservedLoad64(ctx, address));
}
extern "C" uint8_t xps360_way3_rstore32(GuestCtx* ctx, uint32_t address, uint32_t raw) {
  return ctx->processor->backend()->ReservedStore32(ctx, address, xe::byte_swap(raw)) ? 1 : 0;
}
extern "C" uint8_t xps360_way3_rstore64(GuestCtx* ctx, uint32_t address, uint64_t raw) {
  return ctx->processor->backend()->ReservedStore64(ctx, address, xe::byte_swap(raw)) ? 1 : 0;
}

// XPS360 6u: a call from way-3 code to an import thunk ("sc 2; blr"): the
// kernel handler is called here directly, as the JIT's CALL_EXTERN does it
// through its guest->host thunk (host MXCSR 0x1F80 around the handler, then
// the guest scalar mode mxcsr_fpu with the VMX-mode flag cleared). Saves the
// host->guest thunk, the thunk's JIT code and the guest->host thunk. Not an
// import thunk (user-module import, no handler): the normal tier call.
extern "C" void xps360_way3_extern(uint8_t* base, GuestCtx* ctx, uint32_t target,
                                   uint32_t ret) {
  using namespace xe::cpu::backend::x64;
  if (uintptr_t(__builtin_frame_address(0)) & 15) {  // XPS360 d5c
    XPS360D5cReport(ctx, "way3_extern", target, uintptr_t(__builtin_frame_address(0)));
  }
  void* h = way3tier::LookupExtern(target);
  if (!h) {
    h = way3tier::kNotExtern;
    xe::cpu::Function* f = ctx->processor->LookupFunction(target);
    if (f && f->behavior() == xe::cpu::Function::Behavior::kExtern) {
      if (auto eh = static_cast<xe::cpu::GuestFunction*>(f)->extern_handler()) {
        h = reinterpret_cast<void*>(eh);
      }
    }
    way3tier::StoreExtern(target, h);
  }
  if (h == way3tier::kNotExtern) {
    xps360_way3_tier_call(base, ctx, target, ret);
    return;
  }
  if (_mm_getcsr() != 0x1F80u) _mm_setcsr(0x1F80u);
  reinterpret_cast<xe::cpu::GuestFunction::ExternHandler>(h)(ctx, ctx->kernel_state);
  auto* bctx = reinterpret_cast<X64BackendContext*>(reinterpret_cast<uint8_t*>(ctx) -
                                                    sizeof(X64BackendContext));
  if (_mm_getcsr() != bctx->mxcsr_fpu) _mm_setcsr(bctx->mxcsr_fpu);
  bctx->flags &= ~(1u << kX64BackendMXCSRModeBit);
}

// XPS360 7d: a function entered with another target than its own (a call
// cell read while another thread refilled it): the call becomes a pending
// tail call, which every caller of native code already runs (the trampoline
// of run 56), so the right function runs next and no host stack is used.
std::atomic<uint64_t> g_7d_guard_miss{0};
extern "C" void xps360_way3_guard_miss(uint8_t* base, GuestCtx* ctx, uint32_t target,
                                       uint32_t ret) {
  (void)base;
  g_7d_guard_miss.fetch_add(1, std::memory_order_relaxed);
  ctx->way3_pending_target = target;
  ctx->way3_pending_ret = ret;
  ctx->way3_pending = 1;
}

extern "C" void xps360_way3_run_pending(uint8_t* base, GuestCtx* ctx) {
  ctx->way3_pending = 0;
  xps360_way3_tier_call(base, ctx, ctx->way3_pending_target, ctx->way3_pending_ret);
}
// The door's pending path: the JIT entry of the pending target (it is jumped
// to with the JIT's registers, in the place of the finished function).
extern "C" void xps360_way3_door_return() {}
extern "C" void* xps360_way3_pending_entry(GuestCtx* ctx) {
  ctx->way3_pending = 0;
  const uint32_t target = ctx->way3_pending_target;
  if (uintptr_t(__builtin_frame_address(0)) & 15) {  // XPS360 d5c
    XPS360D5cReport(ctx, "way3_pending_entry", target,
                    uintptr_t(__builtin_frame_address(0)));
  }
  // XPS360 cpn: a native function's tail call into JIT code = the frontier.
  if (cvars::ps5_cpn_frontier && !way3tier::Lookup(target)) way3tier::CpnFrontierCall(target);
  if (void* code = way3tier::LookupJit(target)) return code;
  xe::cpu::Function* function = ctx->processor->ResolveFunction(target);
  if (!function) return nullptr;
  void* code = static_cast<xe::cpu::backend::x64::X64Function*>(function)->machine_code();
  if (code) way3tier::StoreJit(target, code);
  return code;
}

// frsqrte: the 360's estimate, from Edge's own helper (xmm0 in/out; it uses
// rax rcx rdx r8 xmm1). Run 43: an exact 1/sqrt is "too correct".
void* g_frsqrte_helper = nullptr;
extern "C" __attribute__((noinline)) double xps360_way3_frsqrte(double x) {
  register double r asm("xmm0") = x;
  void* helper = g_frsqrte_helper;
  asm volatile(
      "sub $128, %%rsp; "  // keep clear of the red zone
      "call *%[h]; "
      "add $128, %%rsp"
      : "+x"(r)
      : [h] "r"(helper)
      : "rax", "rcx", "rdx", "r8", "xmm1", "cc", "memory");
  return r;
}
void* g_vrsqrte_helper = nullptr;
extern "C" __attribute__((noinline)) void xps360_way3_ldmxcsr(const uint32_t* csr) {
  _mm_setcsr(*csr);
}
extern "C" __attribute__((noinline)) uint32_t xps360_way3_stmxcsr() { return _mm_getcsr(); }
// Float -> int exactly as Edge's JIT (current MXCSR rounding unless truncating,
// x86 overflow values, its clamps). Called from strict-FP functions, where the
// conversion must stay between the rounding-mode changes around it.
extern "C" __attribute__((noinline)) int32_t xps360_way3_cvt_i32_f32(float x, int32_t trunc) {
  const __m128 v = _mm_set_ss(x);
  return trunc ? _mm_cvttss_si32(v) : _mm_cvtss_si32(v);
}
extern "C" __attribute__((noinline)) int32_t xps360_way3_cvt_i32_f64(double x, int32_t trunc) {
  const __m128d v = _mm_min_sd(_mm_set_sd(x), _mm_set_sd(double(INT32_MAX)));
  return trunc ? _mm_cvttsd_si32(v) : _mm_cvtsd_si32(v);
}
extern "C" __attribute__((noinline)) int64_t xps360_way3_cvt_i64_f64(double x, int32_t trunc) {
  const __m128d v = _mm_set_sd(x);
  int64_t r = trunc ? _mm_cvttsd_si64(v) : _mm_cvtsd_si64(v);
  uint64_t bits;
  std::memcpy(&bits, &x, 8);
  if (r == INT64_MIN && !(bits >> 63)) r = INT64_MAX;
  return r;
}
typedef float v4f_t __attribute__((vector_size(16)));
// Edge's per-lane vrsqrtefp estimate (its scalar helper: xmm0 in/out, own
// table); the vector helper reads JIT constants way-3 code can't reach.
extern "C" __attribute__((noinline)) v4f_t xps360_way3_vrsqrte(v4f_t x) {
  v4f_t out;
  for (int k = 0; k < 4; ++k) {
    register float r asm("xmm0") = x[k];
    void* helper = g_vrsqrte_helper;
    asm volatile(
        "sub $128, %%rsp; "
        "call *%[h]; "
        "add $128, %%rsp"
        : "+x"(r)
        : [h] "r"(helper)
        : "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "xmm1", "xmm2", "xmm3", "xmm4",
          "xmm5", "cc", "memory");
    out[k] = r;
  }
  return out;
}

// FPU mode (0x1F80: denormals kept, round to nearest) for scalar float code,
// set only when the caller left another mode.
extern "C" void xps360_way3_fpu_mode() {
  if (_mm_getcsr() != 0x1F80u) _mm_setcsr(0x1F80u);
}

// XPS360 f3: host stack guard. Fable III's main thread grew its 16 MiB host
// stack by a few hundred bytes per garbage-collector step (host frames left
// behind while the guest's own stack stayed shallow) until it overflowed
// ~80 s in, inside a system library: the guest thread was halted with a libc
// lock held and the whole app froze (picture, Guide). Checked at way-3 preempt
// points (loop back-edges, no lock held): past ps5_stack_report_mib the stack
// is described once (where the frames pile up), past ps5_stack_guard_mib the
// guest thread is halted here, cleanly, so the app and the Guide stay usable.
DEFINE_int32(ps5_stack_guard_mib, 15,
             "XPS360 f3: halt a guest thread cleanly once its host stack holds "
             "this many MiB (of 16), before it overflows somewhere unsafe. "
             "0 = off.",
             "CPU");
DEFINE_int32(ps5_stack_report_mib, 8,
             "XPS360 f3: describe a guest thread's host stack once when it "
             "holds this many MiB (log only). 0 = off.",
             "CPU");
extern "C" bool XPS360FiberStackOf(uintptr_t address, uintptr_t* base, size_t* total,
                                   bool try_only);
extern "C" [[noreturn]] void XPS360HaltCurrentFiber();
extern "C" int sceKernelQueryMemoryProtection(void* addr, void** start, void** end,
                                              uint32_t* prot);
extern "C" uint32_t XPS360Way3HostStart(uint64_t host, uint64_t* start);
namespace way3tier {
extern xe::cpu::Processor* g_processor;
}  // namespace way3tier
namespace f3stack {
using way3tier::g_processor;
thread_local uintptr_t t_lo = 0, t_hi = 0;
std::mutex g_lock;
std::vector<uintptr_t> g_reported;
std::atomic<uint32_t> g_halts{0};

// A code address by name: W3:<guest fn>+<host offset>, JIT:<guest pc>, emu:<link>.
std::string Name(uint64_t v) {
  if (v >= 0x400000 && v < 0x8000000) return fmt::format("emu:{:X}", v - 0x400000);
  uint64_t start = 0;
  if (uint32_t g = XPS360Way3HostStart(v, &start)) {
    return fmt::format("W3:{:08X}+{:X}", g, v - start);
  }
  if (g_processor) {
    auto* cc = g_processor->backend()->code_cache();
    if (cc && v >= cc->execute_base_address() &&
        v < cc->execute_base_address() + cc->total_size()) {
      auto* f = cc->LookupFunction(v);
      return f ? fmt::format("JIT:{:08X}", f->MapMachineCodeToGuestAddress(v))
               : std::string("JIT:?");
    }
  }
  return std::string();
}
// Readable memory (run f3a: reading a stack word that only looked like a code
// address took the process down): the kernel's mapping, cached.
thread_local uint64_t t_map_lo = 0, t_map_hi = 0;
bool Readable(uint64_t a, size_t n) {
  if (a >= t_map_lo && a + n <= t_map_hi) return true;
  void* start = nullptr;
  void* end = nullptr;
  uint32_t prot = 0;
  if (sceKernelQueryMemoryProtection(reinterpret_cast<void*>(a), &start, &end, &prot) != 0 ||
      !(prot & 1)) {
    return false;
  }
  t_map_lo = uint64_t(start);
  t_map_hi = uint64_t(end);
  return a >= t_map_lo && a + n <= t_map_hi;
}
// |v| is a return address (a call instruction ends right before it): what it
// called, else empty.
std::string CallBefore(uint64_t v) {
  if (v < 6 || !Readable(v - 6, 6)) return std::string();
  const uint8_t* p = reinterpret_cast<const uint8_t*>(v);
  if (p[-5] == 0xE8) {
    int32_t rel;
    std::memcpy(&rel, p - 4, 4);
    const uint64_t t = v + int64_t(rel);
    std::string n = Name(t);
    return "call " + (n.empty() ? fmt::format("{:X}", t) : n);
  }
  if (p[-6] == 0xFF && p[-5] == 0x15) return "call [rip]";
  if (p[-2] == 0xFF && (p[-1] & 0xF8) == 0xD0) return "call reg";
  if (p[-3] == 0xFF && (p[-2] & 0xF8) == 0x50) return "call [reg+d8]";
  if (p[-3] == 0x41 && p[-2] == 0xFF && (p[-1] & 0xF8) == 0xD0) return "call r8-15";
  return std::string();
}
}  // namespace f3stack

// The whole used part of the fiber stack holding |sp|: the oldest frames
// (where a pile-up starts), the newest, and the return addresses seen most.
extern "C" void XPS360W3StackReport(uint64_t sp, uint64_t guest_r1, uint64_t guest_lr,
                                    const char* why) {
  uintptr_t lo = 0;
  size_t total = 0;
  if (!XPS360FiberStackOf(sp, &lo, &total, true)) {
    XELOGW("XPS360 f3 stack ({}): rsp {:X} is on no fiber stack", why, sp);
    return;
  }
  const uintptr_t hi = lo + total;
  const uintptr_t floor = lo + 0x4000;  // guard page
  XELOGW("XPS360 f3 stack ({}): scanning {} KiB of host stack {:X}-{:X} (rsp {:X})", why,
         (hi - sp) / 1024, lo, hi, sp);
  uintptr_t from = sp < floor ? floor : (sp & ~uintptr_t(7));
  struct Ret {
    uintptr_t at;
    uint64_t v;
  };
  std::vector<Ret> rets;
  for (uintptr_t a = from; a + 8 <= hi; a += 8) {
    if (!f3stack::Readable(a, 8)) continue;
    const uint64_t v = *reinterpret_cast<const uint64_t*>(a);
    if (v < 0x400000 || v > 0x7FFFFFFFFFFull) continue;
    if (f3stack::Name(v).empty()) continue;
    if (f3stack::CallBefore(v).empty()) continue;
    rets.push_back({a, v});
  }
  XELOGW(
      "XPS360 f3 stack ({}): host stack {:X}-{:X}, rsp {:X} = {} KiB used of {} KiB; "
      "guest r1 {:08X} lr {:08X}; {} return addresses",
      why, lo, hi, sp, (hi - sp) / 1024, total / 1024, uint32_t(guest_r1),
      uint32_t(guest_lr), rets.size());
  auto line = [&](const char* what, size_t begin, size_t end, bool reverse) {
    std::string out;
    for (size_t k = begin; k < end; ++k) {
      const Ret& r = rets[reverse ? rets.size() - 1 - k : k];
      out += fmt::format(" | -{}: {} ({})", (hi - r.at), f3stack::Name(r.v),
                         f3stack::CallBefore(r.v));
    }
    XELOGW("XPS360 f3 stack {}:{}", what, out);
  };
  const size_t n = rets.size();
  if (n) {
    line("oldest (from the top)", 0, std::min<size_t>(n, 12), true);
    if (n > 12) line("oldest 13-24", 12, std::min<size_t>(n, 24), true);
    if (n > 24) line("oldest 25-36", 24, std::min<size_t>(n, 36), true);
    line("newest (at rsp)", 0, std::min<size_t>(n, 12), false);
    std::unordered_map<std::string, uint32_t> count;
    for (const Ret& r : rets) count[f3stack::Name(r.v) + " (" + f3stack::CallBefore(r.v) + ")"]++;
    std::vector<std::pair<uint32_t, std::string>> top;
    for (auto& [k, c] : count) top.push_back({c, k});
    std::sort(top.begin(), top.end(), [](auto& a, auto& b) { return a.first > b.first; });
    std::string out;
    for (size_t k = 0; k < top.size() && k < 16; ++k) {
      out += fmt::format(" | {}x {}", top[k].first, top[k].second);
    }
    XELOGW("XPS360 f3 stack most seen:{}", out);
  }
}

// CHECK_PREEMPT, as the JIT does it: the fiber scheduler stays usable.
extern "C" void xps360_way3_preempt(GuestCtx* ctx) {
  ctx->preempt_requested = 0;
  {  // XPS360 f3: host stack guard (see above).
    const uintptr_t sp = reinterpret_cast<uintptr_t>(__builtin_frame_address(0));
    using namespace f3stack;
    if (sp < t_lo || sp >= t_hi) {
      uintptr_t base = 0;
      size_t total = 0;
      if (XPS360FiberStackOf(sp, &base, &total, true)) {
        t_lo = base;
        t_hi = base + total;
      } else {
        t_lo = t_hi = 0;
      }
    }
    if (t_hi) {
      const uintptr_t used = t_hi - sp;
      const int32_t report = cvars::ps5_stack_report_mib;
      const int32_t guard = cvars::ps5_stack_guard_mib;
      if (report > 0 && used > (uintptr_t(report) << 20)) {
        bool first = false;
        {
          std::lock_guard<std::mutex> lock(g_lock);
          if (std::find(g_reported.begin(), g_reported.end(), t_lo) == g_reported.end()) {
            g_reported.push_back(t_lo);
            first = true;
          }
        }
        if (first) XPS360W3StackReport(sp, ctx->r[1], ctx->lr, "deep host stack");
      }
      if (guard > 0 && used > (uintptr_t(guard) << 20)) {
        g_halts.fetch_add(1, std::memory_order_relaxed);
        XPS360W3StackReport(sp, ctx->r[1], ctx->lr, "stack guard");
        XELOGE(
            "XPS360 f3 stack guard: guest thread's host stack holds {} KiB (guard "
            "{} MiB, ps5_stack_guard_mib): halting this guest thread here, at a "
            "safe point, before it overflows (the app and the Guide stay usable)",
            used / 1024, guard);
        XPS360HaltCurrentFiber();
      }
    }
  }
  if (xe::cpu::backend::preempt_yield_handler) {
    xe::cpu::backend::preempt_yield_handler(ctx);
  }
}

// XPS360 xd4 (ps5_poll_park): a poll loop's park call; the handler is set by
// the scheduler while the switch is on (kernel/xps360_poll_park_rt.inc).
extern "C" void xps360_way3_poll_park(GuestCtx* ctx) {
  if (auto* handler = xe::cpu::backend::xps360_poll_park_handler) {
    handler(ctx);
  }
}

// 5p: the emulator helpers and tables tier code reaches, BY NAME. The IR
// declares w3abi_<name> (external, not dso_local: calls are PLT32 = direct or
// a JITLink stub, tables are a GOT load); every JIT that links tier objects
// defines these names as absolute symbols of THIS process (DefineAbiSymbols),
// so an object from the pack is bound to the current eboot's addresses at each
// link. A relinked eboot no longer invalidates the pack.
namespace {
struct AbiSym {
  const char* name;
  const void* addr;
};
const std::vector<AbiSym>& AbiSymbols() {
  static const std::vector<AbiSym> syms = {
      {"w3abi_tier_call", (const void*)&xps360_way3_tier_call},
      {"w3abi_extern", (const void*)&xps360_way3_extern},  // XPS360 6u
      {"w3abi_run_pending", (const void*)&xps360_way3_run_pending},
      {"w3abi_guard_miss", (const void*)&xps360_way3_guard_miss},  // XPS360 7d
      {"w3abi_way3_call", (const void*)&xps360_way3_call},
      {"w3abi_fpu_mode", (const void*)&xps360_way3_fpu_mode},
      {"w3abi_preempt", (const void*)&xps360_way3_preempt},
      {"w3abi_poll_park", (const void*)&xps360_way3_poll_park},  // XPS360 xd4
      {"w3abi_clock", (const void*)&xps360_way3_clock},
      {"w3abi_ldmxcsr", (const void*)&xps360_way3_ldmxcsr},
      {"w3abi_stmxcsr", (const void*)&xps360_way3_stmxcsr},
      {"w3abi_cvt_i32_f32", (const void*)&xps360_way3_cvt_i32_f32},
      {"w3abi_cvt_i32_f64", (const void*)&xps360_way3_cvt_i32_f64},
      {"w3abi_cvt_i64_f64", (const void*)&xps360_way3_cvt_i64_f64},
      {"w3abi_rload32", (const void*)&xps360_way3_rload32},
      {"w3abi_rload64", (const void*)&xps360_way3_rload64},
      {"w3abi_rstore32", (const void*)&xps360_way3_rstore32},
      {"w3abi_rstore64", (const void*)&xps360_way3_rstore64},
      {"w3abi_frsqrte", (const void*)&xps360_way3_frsqrte},
      {"w3abi_vrsqrte", (const void*)&xps360_way3_vrsqrte},
      {"w3abi_pow2", (const void*)&xps360_way3_pow2},
      {"w3abi_log2", (const void*)&xps360_way3_log2},
      {"w3abi_pack", (const void*)&xps360_way3_pack},
      {"w3abi_unpack", (const void*)&xps360_way3_unpack},
      {"w3abi_lvl", (const void*)&xps360_way3_lvl},
      {"w3abi_lvr", (const void*)&xps360_way3_lvr},
      {"w3abi_stvl", (const void*)&xps360_way3_stvl},
      {"w3abi_stvr", (const void*)&xps360_way3_stvr},
      {"w3abi_load_mmio", (const void*)&xps360_way3_load_mmio},
      {"w3abi_store_mmio", (const void*)&xps360_way3_store_mmio},
      {"w3abi_trap", (const void*)&xps360_way3_trap},
      {"w3abi_mxcsr_table", (const void*)&xe::cpu::backend::x64::mxcsr_table[0]},
      {"w3abi_pages", (const void*)&way3tier::g_pages[0]},
  };
  return syms;
}
const char* AbiSymbolName(const void* host) {
  for (const AbiSym& s : AbiSymbols()) {
    if (s.addr == host) return s.name;
  }
  return nullptr;
}
bool IsAbiSymbol(llvm::StringRef name) {
  for (const AbiSym& s : AbiSymbols()) {
    if (name == s.name) return true;
  }
  return false;
}
// Defines every w3abi_* name in |jit|'s main JITDylib (its only link target).
llvm::Error DefineAbiSymbols(llvm::orc::LLJIT& jit) {
  llvm::orc::SymbolMap map;
  for (const AbiSym& s : AbiSymbols()) {
    map[jit.mangleAndIntern(s.name)] = llvm::orc::ExecutorSymbolDef(
        llvm::orc::ExecutorAddr::fromPtr(s.addr),
        llvm::JITSymbolFlags::Exported |
            (std::string(s.name) == "w3abi_pages" || std::string(s.name) == "w3abi_mxcsr_table"
                 ? llvm::JITSymbolFlags::None
                 : llvm::JITSymbolFlags::Callable));
  }
  return jit.getMainJITDylib().define(llvm::orc::absoluteSymbols(std::move(map)));
}
}  // namespace

namespace {

std::string ErrText(llvm::Error err) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << err;
  return os.str();
}

// XPS360 cpn tier0: this compile thread makes a fast copy now (BuildNative).
thread_local bool t_cpn_t0 = false;

// XPS360 f3: setjmp / longjmp (the XDK C runtime's, in every title). A
// longjmp returns into the frame of the function that called setjmp, at the
// instruction after that call, past every frame in between. The JIT finds
// that frame in its stackpoints and unwinds the host stack to it (stack
// synchronization); way-3 code keeps no such records, so a longjmp from or
// into way-3 code jumped to the return site and left every host frame in
// between on the stack. Fable III's garbage collector longjmps out of its
// marker every time its time slice is up: its main thread's 16 MiB host
// stack filled in ~80 s (picture and Guide froze). So the longjmp function
// and every function that calls setjmp stay on the JIT (Lowering: "setjmp /
// longjmp"); everything in between stays native, its frames are popped by
// the JIT's unwind. Recognized by the runtime's register save / restore:
// setjmp stores f14 at +0 and r14 at +160 of its buffer, longjmp loads them.
namespace f3sj {
std::mutex g_lock;
std::unordered_map<uint32_t, uint8_t> g_kind;  // 1 setjmp, 2 longjmp, 0 neither
uint8_t Kind(xe::Memory* memory, uint32_t address) {
  if (!memory || (address & 3) || address < 0x80000000u) return 0;
  {
    std::lock_guard<std::mutex> lock(g_lock);
    auto it = g_kind.find(address);
    if (it != g_kind.end()) return it->second;
  }
  uint8_t kind = 0;
  bool f14_store = false, r14_store = false, f14_load = false, r14_load = false;
  const uint8_t* code = memory->TranslateVirtual<const uint8_t*>(address);
  for (int k = 0; code && k < 48; ++k) {
    const uint32_t w = xe::load_and_swap<uint32_t>(code + 4 * k);
    const uint32_t m = w & 0xFFE0FFFFu;  // any base register
    if (m == 0xD9C00000u) f14_store = true;  // stfd f14,0(rA)
    if (m == 0xF9C000A0u) r14_store = true;  // std r14,160(rA)
    if (m == 0xC9C00000u) f14_load = true;   // lfd f14,0(rA)
    if (m == 0xE9C000A0u) r14_load = true;   // ld r14,160(rA)
    if (w == 0x4E800020u || w == 0x4E800420u) break;  // blr / bctr: its end
  }
  if (f14_store && r14_store) kind = 1;
  else if (f14_load && r14_load) kind = 2;
  std::lock_guard<std::mutex> lock(g_lock);
  g_kind[address] = kind;
  if (kind) {
    XELOGI("XPS360 f3: {:08X} is the runtime's {}: {} stay on the JIT", address,
           kind == 1 ? "setjmp" : "longjmp",
           kind == 1 ? "its callers" : "it");
  }
  return kind;
}
}  // namespace f3sj
// XPS360 eh1 >>>

// XPS360 eh1: C++ exceptions (GitHub issue #6, Torchlight 58410A7E stuck at
// its logo from about the second launch). A throw ends in RtlUnwind, which
// continues the guest at the catch's continuation inside the function that
// holds the try block, past every frame in between - the same landing as a
// longjmp (f3 above): the JIT finds that function's frame in its stackpoints
// and unwinds the host stack to it; way-3 code keeps no such records, and a
// native caller of RtlUnwind calls the kernel directly (6u) and goes on after
// the call instead of at the catch. Torchlight's file probes throw (its
// SAVE:\local_settings.txt is missing) and once the functions involved came
// native from the pack the main thread crashed (read at 6 in 823A2228). So,
// as for setjmp / longjmp, these stay on the JIT (everything in between stays
// native, its frames are popped by the JIT's unwind):
//   1 a function whose .pdata handler data is a C++ FuncInfo with try blocks
//     (the catch continuation is in it),
//   2 a function with another language handler (SEH __try/__except: the
//     __except block is in it),
//   3 a function that calls or branches to RtlUnwind / RtlUnwind2 (the C
//     runtime's unwind helpers).
// Functions with destructor-only cleanup (FuncInfo, no try blocks) stay
// native: the unwinder only calls their cleanup, it never lands in them.
// Every game (ps5_w3_catch_jit, default on; off: nothing here runs).
// xboxkrnl_debug.cc (tools/patch_src_ps5.py eh1): 0 none, 1, 2 as above, for
// a function starting at |address| (its .pdata length in *length).
extern "C" int XPS360GuestFunctionCatchKind(uint32_t address, uint32_t* length);
namespace eh1 {
std::mutex g_lock;
std::unordered_map<uint32_t, uint8_t> g_kind;
std::unordered_map<uint32_t, bool> g_unwind_target;  // branch target -> RtlUnwind*
uint32_t g_counts[4] = {};
std::atomic<int> g_said{-1};
// A call / branch target that is the RtlUnwind or RtlUnwind2 import.
bool IsUnwindImport(uint32_t target) {
  {
    std::lock_guard<std::mutex> lock(g_lock);
    auto it = g_unwind_target.find(target);
    if (it != g_unwind_target.end()) return it->second;
  }
  bool yes = false;
  if (way3tier::g_processor) {
    if (xe::cpu::Function* f = way3tier::g_processor->LookupFunction(target)) {
      yes = f->behavior() == xe::cpu::Function::Behavior::kExtern &&
            (f->name() == "RtlUnwind" || f->name() == "RtlUnwind2");
    }
  }
  std::lock_guard<std::mutex> lock(g_lock);
  g_unwind_target[target] = yes;
  return yes;
}
bool CallsUnwind(uint32_t address, uint32_t length) {
  if (!way3tier::g_processor || !length || length > 0x40000) return false;
  const uint8_t* code = way3tier::g_processor->memory()->TranslateVirtual<const uint8_t*>(address);
  for (uint32_t off = 0; off < length; off += 4) {
    const uint32_t w = xe::load_and_swap<uint32_t>(code + off);
    if ((w & 0xFC000002u) != 0x48000000u) continue;  // b / bl, not absolute
    int32_t li = int32_t(w & 0x03FFFFFCu);
    if (li & 0x02000000) li -= 0x04000000;
    if (IsUnwindImport(address + off + uint32_t(li))) return true;
  }
  return false;
}
bool LandsHere(uint32_t address) {
  const int on = cvars::ps5_w3_catch_jit ? 1 : 0;
  if (g_said.exchange(on, std::memory_order_relaxed) != on) {
    XELOGI("XPS360 eh1: try/catch functions on the JIT: {} (ps5_w3_catch_jit)",
           on ? "on" : "off");
  }
  if (!on || address < 0x80000000u) return false;
  {
    std::lock_guard<std::mutex> lock(g_lock);
    auto it = g_kind.find(address);
    if (it != g_kind.end()) return it->second != 0;
  }
  uint32_t length = 0;
  int kind = XPS360GuestFunctionCatchKind(address, &length);
  if (!kind && CallsUnwind(address, length)) kind = 3;
  uint32_t total = 0, n = 0;
  {
    std::lock_guard<std::mutex> lock(g_lock);
    if (!g_kind.emplace(address, uint8_t(kind)).second) return kind != 0;
    if (kind) {
      n = ++g_counts[kind];
      total = g_counts[1] + g_counts[2] + g_counts[3];
    }
  }
  if (kind && (n <= 12 || total % 50 == 0)) {
    XELOGI("XPS360 eh1: {:08X} {}: stays on the JIT ({} so far: {} try/catch, {} SEH, "
           "{} RtlUnwind callers)",
           address,
           kind == 1   ? "holds a C++ try/catch"
           : kind == 2 ? "holds an SEH __try (other language handler)"
                       : "calls RtlUnwind",
           total, g_counts[1], g_counts[2], g_counts[3]);
  }
  return kind != 0;
}
}  // namespace eh1
// XPS360 eh1 <<<

//=============================================================================
// HIR -> LLVM IR
//=============================================================================
class Lowering {
 public:
  Lowering(llvm::LLVMContext& c, llvm::Module& m, bool tier = false)
      : c_(c), m_(m), b_(c), tier_(tier) {}

  // Returns the function, or null with error() set.
  llvm::Function* Lower(GuestFunction* gf, hir::HIRBuilder* builder,
                        const std::string& name) {
    auto* ptr = b_.getPtrTy();
    self_ = gf ? gf->address() : 0;
    fn_ = llvm::Function::Create(
        tier_ ? llvm::FunctionType::get(b_.getVoidTy(),
                                        {ptr, ptr, b_.getInt32Ty(), b_.getInt32Ty()}, false)
              : llvm::FunctionType::get(b_.getVoidTy(), {ptr, ptr}, false),  // tier: (base, ctx, -)
        llvm::Function::ExternalLinkage, name, m_);
    fn_->addParamAttr(tier_ ? 1 : 0, llvm::Attribute::NoAlias);
    ctx_ = fn_->getArg(tier_ ? 1 : 0);
    base_ = fn_->getArg(tier_ ? 0 : 1);
    if (tier_) {
      ret_ = fn_->getArg(3);
    }
    auto* entry = llvm::BasicBlock::Create(c_, "entry", fn_);
    // XPS360 f3: setjmp callers and longjmp stay on the JIT (f3sj above).
    if (tier_ && gf) {
      xe::Memory* memory = way3tier::g_processor ? way3tier::g_processor->memory() : nullptr;
      bool sj = f3sj::Kind(memory, self_) == 2;
      for (hir::Block* blk = builder->first_block(); blk && !sj; blk = blk->next) {
        for (hir::Instr* i = blk->instr_head; i && !sj; i = i->next) {
          const auto op = i->opcode->num;
          const xe::cpu::Function* callee =
              op == hir::OPCODE_CALL ? i->src1.symbol
              : op == hir::OPCODE_CALL_TRUE ? i->src2.symbol
                                            : nullptr;
          if (callee && f3sj::Kind(memory, callee->address()) == 1) sj = true;
        }
      }
      if (sj) {
        error_ = "setjmp / longjmp: a longjmp needs the JIT's frame records";
        fn_->eraseFromParent();
        fn_ = nullptr;
        return nullptr;
      }
      // XPS360 eh1 >>>
      // XPS360 eh1: try/catch functions stay on the JIT (eh1 above).
      if (eh1::LandsHere(self_)) {
        error_ = "try / catch: an unwind needs the JIT's frame records";
        fn_->eraseFromParent();
        fn_ = nullptr;
        return nullptr;
      }
      // XPS360 eh1 <<<
    }
    // Run 50: a function that changes or reads the FP environment (rounding
    // mode, NJM, exception flags) is compiled as strict FP: LLVM may then not
    // merge, move or fold float math across those points (it merged two
    // identical vaddfp around an mtvscr).
    if (tier_) {
      for (hir::Block* blk = builder->first_block(); blk && !strict_; blk = blk->next) {
        for (hir::Instr* i = blk->instr_head; i; i = i->next) {
          const auto op = i->opcode->num;
          if (op == hir::OPCODE_SET_ROUNDING_MODE || op == hir::OPCODE_SET_NJM ||
              op == hir::OPCODE_LOAD_FP_EXCEPTIONS || op == hir::OPCODE_CLEAR_FP_EXCEPTIONS) {
            strict_ = true;
            break;
          }
        }
      }
    }
    if (strict_) {
      fn_->addFnAttr(llvm::Attribute::StrictFP);
      b_.setIsFPConstrained(true);
      b_.setDefaultConstrainedRounding(llvm::RoundingMode::Dynamic);
      b_.setDefaultConstrainedExcept(llvm::fp::ebStrict);
    }
    // XPS360 6u: volatile CR fields as locals, unless some context access
    // touches them with another size than one byte (then all go to memory).
    cr_local_ = tier_ && cvars::ps5_way3_cr_local;
    for (hir::Block* blk = builder->first_block(); blk && cr_local_; blk = blk->next) {
      for (hir::Instr* i = blk->instr_head; i; i = i->next) {
        const auto op = i->opcode->num;
        if (op != hir::OPCODE_LOAD_CONTEXT && op != hir::OPCODE_STORE_CONTEXT) continue;
        const hir::Value* v = op == hir::OPCODE_LOAD_CONTEXT ? i->dest : i->src2.value;
        const uint64_t off = i->src1.offset;
        const uint64_t size = hir::GetTypeSize(v->type);
        for (uint64_t k = off; k < off + size; ++k) {
          if (IsVolatileCr(k) && (size != 1)) {
            cr_local_ = false;
            break;
          }
        }
        if (!cr_local_) break;
      }
    }
    // One LLVM block per HIR block.
    for (hir::Block* blk = builder->first_block(); blk; blk = blk->next) {
      blocks_[blk] = llvm::BasicBlock::Create(c_, "", fn_);
    }
    b_.SetInsertPoint(entry);
    if (tier_ && self_ && t_cpn_t0 && self_ - way3tier::kBase < 0x10000000u &&
        builder->first_block()) {
      // XPS360 cpn tier0: a fast copy. Once the full compile is in the table
      // (another pointer in this function's own slot), every entry jumps
      // there - also from call cells that still hold this copy.
      const uint32_t off = self_ - way3tier::kBase;
      llvm::MDBuilder md(c_);
      auto* have_page = llvm::BasicBlock::Create(c_, "", fn_);
      auto* redirect = llvm::BasicBlock::Create(c_, "", fn_);
      auto* go = llvm::BasicBlock::Create(c_, "", fn_);
      llvm::Value* pages = Abi((const void*)&way3tier::g_pages[0], nullptr);
      llvm::Value* page =
          b_.CreateLoad(ptr, b_.CreateGEP(ptr, pages, b_.getInt64(off >> 16)));
      b_.CreateCondBr(b_.CreateICmpNE(page, llvm::ConstantPointerNull::get(ptr)), have_page, go,
                      md.createBranchWeights(1u << 20, 1));
      b_.SetInsertPoint(have_page);
      llvm::Value* slot =
          b_.CreateLoad(ptr, b_.CreateGEP(ptr, page, b_.getInt64((off & 0xFFFF) >> 2)));
      llvm::Value* moved =
          b_.CreateAnd(b_.CreateICmpNE(slot, llvm::ConstantPointerNull::get(ptr)),
                       b_.CreateICmpNE(slot, fn_));
      b_.CreateCondBr(moved, redirect, go, md.createBranchWeights(1, 1u << 20));
      b_.SetInsertPoint(redirect);
      auto* rty = llvm::FunctionType::get(
          b_.getVoidTy(), {ptr, ptr, b_.getInt32Ty(), b_.getInt32Ty()}, false);
      auto* rc = b_.CreateCall(rty, slot, {base_, ctx_, fn_->getArg(2), ret_});
      rc->setTailCallKind(llvm::CallInst::TCK_MustTail);
      b_.CreateRetVoid();
      b_.SetInsertPoint(go);
    }
    if (builder->first_block()) {
      llvm::BasicBlock* first = blocks_[builder->first_block()];
      if (tier_ && self_ && cvars::ps5_way3_call_cache) {
        // XPS360 7d: entered for another target (a stale call cell): redo the
        // call as a pending tail call (xps360_way3_guard_miss).
        auto* wrong = llvm::BasicBlock::Create(c_, "", fn_);
        llvm::MDBuilder md(c_);
        b_.CreateCondBr(b_.CreateICmpNE(fn_->getArg(2), b_.getInt32(self_)), wrong, first,
                        md.createBranchWeights(1, 1u << 20));
        b_.SetInsertPoint(wrong);
        auto* gty = llvm::FunctionType::get(
            b_.getVoidTy(), {ptr, ptr, b_.getInt32Ty(), b_.getInt32Ty()}, false);
        b_.CreateCall(gty, Abi((const void*)&xps360_way3_guard_miss, gty),
                      {base_, ctx_, fn_->getArg(2), ret_});
        b_.CreateRetVoid();
        b_.SetInsertPoint(entry);
      } else {
        b_.CreateBr(first);
      }
    }
    for (hir::Block* blk = builder->first_block(); blk; blk = blk->next) {
      b_.SetInsertPoint(blocks_[blk]);
      for (hir::Instr* i = blk->instr_head; i; i = i->next) {
        if (!LowerInstr(i)) {
          fn_->eraseFromParent();
          return nullptr;
        }
      }
      if (!b_.GetInsertBlock()->getTerminator()) {
        if (blk->next) {
          b_.CreateBr(blocks_[blk->next]);
        } else {
          b_.CreateRetVoid();
        }
      }
    }
    // Run 43: the JIT keeps the host MXCSR in "FPU" mode (denormals kept)
    // for scalar float code; a caller may have left "VMX" mode (flush to
    // zero). Float functions set FPU mode at entry when it differs.
    if (uses_fp_ && tier_ && false) {
      llvm::IRBuilder<> eb(&fn_->getEntryBlock(), fn_->getEntryBlock().begin());
      auto* fty = llvm::FunctionType::get(eb.getVoidTy(), {}, false);
      eb.CreateCall(fty, Abi((const void*)&xps360_way3_fpu_mode, fty), {});
    }
    if (abi_unknown_) {
      // 5p: tier code may reach the emulator only through w3abi_* names.
      error_ = "5p: helper without a w3abi name";
      fn_->eraseFromParent();
      return nullptr;
    }
    return fn_;
  }

  const std::string& error() const { return error_; }
  // XPS360 6u: the self-test compares CR after blr, so there the locals are
  // written back at returns too (everything else the same).
  bool cr_flush_on_return = false;

 private:
  llvm::Type* Ty(hir::TypeName t) {
    switch (t) {
      case hir::INT8_TYPE: return b_.getInt8Ty();
      case hir::INT16_TYPE: return b_.getInt16Ty();
      case hir::INT32_TYPE: return b_.getInt32Ty();
      case hir::INT64_TYPE: return b_.getInt64Ty();
      case hir::FLOAT32_TYPE: return b_.getFloatTy();
      case hir::FLOAT64_TYPE: return b_.getDoubleTy();
      case hir::VEC128_TYPE: return V4I32();
      default: return nullptr;
    }
  }
  llvm::FixedVectorType* V4I32() { return llvm::FixedVectorType::get(b_.getInt32Ty(), 4); }
  llvm::FixedVectorType* V4F32() { return llvm::FixedVectorType::get(b_.getFloatTy(), 4); }
  llvm::FixedVectorType* V16I8() { return llvm::FixedVectorType::get(b_.getInt8Ty(), 16); }
  llvm::FixedVectorType* V8I16() { return llvm::FixedVectorType::get(b_.getInt16Ty(), 8); }
  llvm::FixedVectorType* VPart(hir::TypeName part) {
    switch (part) {
      case hir::INT8_TYPE: return V16I8();
      case hir::INT16_TYPE: return V8I16();
      case hir::INT32_TYPE: return V4I32();
      case hir::FLOAT32_TYPE: return V4F32();
      default: return nullptr;
    }
  }

  bool Fail(const hir::Instr* i, const char* why) {
    error_ = std::string(hir::GetOpcodeName(i->opcode)) + ": " + why;
    return false;
  }

  llvm::Value* Get(const hir::Value* v) {
    if (v->IsConstant()) {
      switch (v->type) {
        case hir::INT8_TYPE: return b_.getInt8(v->constant.u8);
        case hir::INT16_TYPE: return b_.getInt16(v->constant.u16);
        case hir::INT32_TYPE: return b_.getInt32(v->constant.u32);
        case hir::INT64_TYPE: return b_.getInt64(v->constant.u64);
        case hir::FLOAT32_TYPE:
          return llvm::ConstantFP::get(b_.getFloatTy(), v->constant.f32);
        case hir::FLOAT64_TYPE:
          return llvm::ConstantFP::get(b_.getDoubleTy(), v->constant.f64);
        case hir::VEC128_TYPE: {
          std::vector<llvm::Constant*> lanes;
          for (int k = 0; k < 4; ++k) lanes.push_back(b_.getInt32(v->constant.v128.u32[k]));
          return llvm::ConstantVector::get(lanes);
        }
        default: return nullptr;
      }
    }
    auto it = vals_.find(v);
    return it == vals_.end() ? nullptr : it->second;
  }
  void Set(const hir::Value* v, llvm::Value* x) { vals_[v] = x; }

  // As the given vector part type / back to <4 x i32>.
  llvm::Value* AsV(llvm::Value* v, llvm::Type* t) { return b_.CreateBitCast(v, t); }
  llvm::Value* ToV(llvm::Value* v) { return b_.CreateBitCast(v, V4I32()); }

  llvm::Value* CtxPtr(uint64_t offset) {
    return b_.CreateConstGEP1_64(b_.getInt8Ty(), ctx_, offset);
  }
  // XPS360 6u: cr0, cr1, cr5, cr6, cr7 bytes (ABI volatile CR fields).
  static bool IsVolatileCr(uint64_t offset) {
    const uint64_t cr = offsetof(GuestCtx, cr0);
    if (offset < cr || offset >= cr + 32) return false;
    const uint64_t field = (offset - cr) / 4;
    return field == 0 || field == 1 || field >= 5;
  }
  llvm::AllocaInst* CrLocal(uint64_t offset) {
    auto it = cr_locals_.find(offset);
    if (it != cr_locals_.end()) return it->second;
    // Made in the entry block, with the incoming context value.
    llvm::BasicBlock& entry = fn_->getEntryBlock();
    llvm::IRBuilder<> eb(&entry, entry.getTerminator() ? entry.getTerminator()->getIterator()
                                                       : entry.end());
    auto* a = eb.CreateAlloca(b_.getInt8Ty());
    eb.CreateStore(eb.CreateLoad(b_.getInt8Ty(), eb.CreateConstGEP1_64(b_.getInt8Ty(), ctx_, offset)),
                   a);
    cr_locals_.emplace(offset, a);
    cr_order_.push_back(offset);
    return a;
  }
  // Writes the CR locals to the context (before code that may read them).
  void FlushCr() {
    for (uint64_t off : cr_order_) {
      b_.CreateStore(b_.CreateLoad(b_.getInt8Ty(), cr_locals_[off]), CtxPtr(off));
    }
  }
  bool IsVReg(uint64_t offset) {
    const uint64_t lo = offsetof(GuestCtx, v);
    return offset >= lo && offset < lo + 128 * 16;
  }
  llvm::Value* ReverseLanes(llvm::Value* v) {
    return b_.CreateShuffleVector(v, llvm::ArrayRef<int>{3, 2, 1, 0});
  }

  // Guest address -> host pointer (+4 KiB above 0xE0000000, as the JIT).
  llvm::Value* Addr(llvm::Value* guest) {
    llvm::Value* a32 = guest->getType()->isIntegerTy(32)
                           ? guest
                           : b_.CreateTrunc(guest, b_.getInt32Ty());
    llvm::Value* a64 = b_.CreateZExt(a32, b_.getInt64Ty());
    // XPS360 6u: as the JIT - a branch that is almost never taken (cmp + jae,
    // the add out of line) instead of a select on every access (6 extra
    // instructions per guest load/store). A constant address folds.
    if (tier_ && cvars::ps5_way3_e0_branch && fn_ && !llvm::isa<llvm::Constant>(a32)) {
      llvm::BasicBlock* from = b_.GetInsertBlock();
      auto* fix = llvm::BasicBlock::Create(c_, "", fn_);
      auto* ok = llvm::BasicBlock::Create(c_, "", fn_);
      llvm::MDBuilder md(c_);
      b_.CreateCondBr(b_.CreateICmpUGE(a32, b_.getInt32(0xE0000000u)), fix, ok,
                      md.createBranchWeights(1, 4000));
      b_.SetInsertPoint(fix);
      llvm::Value* a64f = b_.CreateAdd(a64, b_.getInt64(0x1000));
      b_.CreateBr(ok);
      b_.SetInsertPoint(ok);
      auto* phi = b_.CreatePHI(b_.getInt64Ty(), 2);
      phi->addIncoming(a64, from);
      phi->addIncoming(a64f, fix);
      // The MXCSR mode tracked for |from| still holds here.
      if (mode_block_ == from) mode_block_ = ok;
      return b_.CreateGEP(b_.getInt8Ty(), base_, phi);
    }
    llvm::Value* hi = b_.CreateICmpUGE(a32, b_.getInt32(0xE0000000u));
    a64 = b_.CreateAdd(a64, b_.CreateSelect(hi, b_.getInt64(0x1000), b_.getInt64(0)));
    return b_.CreateGEP(b_.getInt8Ty(), base_, a64);
  }

  llvm::Value* Bswap(llvm::Value* v) {
    llvm::Type* t = v->getType();
    if (t->isIntegerTy(8)) return v;
    if (t->isIntegerTy()) return b_.CreateUnaryIntrinsic(llvm::Intrinsic::bswap, v);
    if (t->isFloatTy()) {
      return b_.CreateBitCast(Bswap(b_.CreateBitCast(v, b_.getInt32Ty())), t);
    }
    if (t->isDoubleTy()) {
      return b_.CreateBitCast(Bswap(b_.CreateBitCast(v, b_.getInt64Ty())), t);
    }
    // Vector: each 32-bit lane.
    return b_.CreateUnaryIntrinsic(llvm::Intrinsic::bswap, ToV(v));
  }

  // MXCSR mode an instruction needs: 0 none, 1 FPU (scalar float), 2 VMX
  // (vector float: flush to zero). Edge's JIT switches the same way and keeps
  // which one is live in the backend context flags, so mixing is safe.
  int FpMode(const hir::Instr* i) {
    using namespace hir;
    const auto op = i->opcode->num;
    switch (op) {
      case OPCODE_LOAD: case OPCODE_LOAD_OFFSET: case OPCODE_STORE: case OPCODE_STORE_OFFSET:
      case OPCODE_LOAD_CONTEXT: case OPCODE_STORE_CONTEXT: case OPCODE_LOAD_LOCAL:
      case OPCODE_STORE_LOCAL: case OPCODE_ASSIGN: case OPCODE_CAST: case OPCODE_BYTE_SWAP:
      case OPCODE_SELECT: case OPCODE_AND: case OPCODE_OR: case OPCODE_XOR: case OPCODE_NOT:
      case OPCODE_AND_NOT: case OPCODE_NEG: case OPCODE_ABS: case OPCODE_SPLAT:
      case OPCODE_EXTRACT: case OPCODE_INSERT: case OPCODE_PERMUTE: case OPCODE_SWIZZLE:
        return 0;
      default: break;
    }
    bool vec = false, fl = false;
    auto look = [&](const Value* v) {
      if (!v) return;
      if (v->type == VEC128_TYPE) vec = true;
      if (v->type == FLOAT32_TYPE || v->type == FLOAT64_TYPE) fl = true;
    };
    look(i->dest);
    const uint32_t sig = i->opcode->signature;
    for (int k = 0; k < 3; ++k) {
      if (((sig >> (3 * (k + 1))) & 7) == OPCODE_SIG_TYPE_V) look(i->srcs[k].value);
    }
    if (vec) {
      switch (op) {
        case OPCODE_ADD: case OPCODE_SUB: case OPCODE_MUL: case OPCODE_DIV:
        case OPCODE_MUL_ADD: case OPCODE_MUL_SUB: case OPCODE_SQRT: case OPCODE_RSQRT:
        case OPCODE_RECIP: case OPCODE_MAX: case OPCODE_MIN: case OPCODE_DOT_PRODUCT_3:
        case OPCODE_DOT_PRODUCT_4: case OPCODE_ROUND: case OPCODE_VECTOR_CONVERT_I2F:
        case OPCODE_VECTOR_CONVERT_F2I: case OPCODE_POW2: case OPCODE_LOG2:
        case OPCODE_PACK: case OPCODE_UNPACK:
          return 2;
        case OPCODE_VECTOR_ADD: case OPCODE_VECTOR_SUB:
          return (i->flags & 0xFF) == FLOAT32_TYPE ? 2 : 0;
        case OPCODE_VECTOR_COMPARE_EQ: case OPCODE_VECTOR_COMPARE_SGT:
        case OPCODE_VECTOR_COMPARE_SGE: case OPCODE_VECTOR_COMPARE_UGT:
        case OPCODE_VECTOR_COMPARE_UGE:
          return i->flags == FLOAT32_TYPE ? 2 : 0;
        default:
          return 0;
      }
    }
    return fl ? 1 : 0;
  }
  void EmitMode(int want) {
    using namespace xe::cpu::backend::x64;
    const uint64_t back = uint64_t(-int64_t(sizeof(X64BackendContext)));
    llvm::Value* flags_ptr = CtxPtr(back + offsetof(X64BackendContext, flags));
    llvm::Value* f = b_.CreateLoad(b_.getInt32Ty(), flags_ptr);
    auto bit = [&](unsigned k) {
      return b_.CreateICmpNE(b_.CreateAnd(f, 1u << k), b_.getInt32(0));
    };
    llvm::Value* need;
    llvm::Value* nf;
    llvm::Value* csr_ptr;
    if (want == 1) {
      need = bit(kX64BackendMXCSRModeBit);
      nf = b_.CreateAnd(f, ~(1u << kX64BackendMXCSRModeBit));
      csr_ptr = CtxPtr(back + offsetof(X64BackendContext, mxcsr_fpu));
    } else {
      // Not vmx, or the DAZ variant live while NJM is off.
      need = b_.CreateOr(b_.CreateNot(bit(kX64BackendMXCSRModeBit)),
                         b_.CreateAnd(bit(kX64BackendMXCSRDazBit),
                                      b_.CreateNot(bit(kX64BackendNJMOn))));
      nf = b_.CreateAnd(b_.CreateOr(f, 1u << kX64BackendMXCSRModeBit),
                        ~(1u << kX64BackendMXCSRDazBit));
      csr_ptr = CtxPtr(back + offsetof(X64BackendContext, mxcsr_vmx));
    }
    auto* yes = llvm::BasicBlock::Create(c_, "", fn_);
    auto* after = llvm::BasicBlock::Create(c_, "", fn_);
    b_.CreateCondBr(need, yes, after);
    b_.SetInsertPoint(yes);
    b_.CreateStore(nf, flags_ptr);
    LoadCsr(csr_ptr);
    b_.CreateBr(after);
    b_.SetInsertPoint(after);
  }
  // ldmxcsr: a call in strict functions (a barrier LLVM respects).
  void LoadCsr(llvm::Value* csr_ptr) {
    if (strict_) {
      auto* fty = llvm::FunctionType::get(b_.getVoidTy(), {b_.getPtrTy()}, false);
      b_.CreateCall(fty, Abi((const void*)&xps360_way3_ldmxcsr, fty), {csr_ptr});
    } else {
      b_.CreateIntrinsic(llvm::Intrinsic::x86_sse_ldmxcsr, {}, {csr_ptr});
    }
  }
  // Float -> int as the JIT: cvt (MXCSR rounding) or cvtt (ROUND_TO_ZERO).
  llvm::Value* FloatToInt(const hir::Instr* i, llvm::Value* s, llvm::Type* t) {
    const bool trunc = i->flags == hir::ROUND_TO_ZERO;
    const bool f32 = s->getType()->isFloatTy();
    const bool i64 = t->isIntegerTy(64);
    if ((f32 && i64) || !(t->isIntegerTy(32) || i64)) return nullptr;
    if (strict_) {
      void* fn = f32 ? (void*)&xps360_way3_cvt_i32_f32
                 : i64 ? (void*)&xps360_way3_cvt_i64_f64
                       : (void*)&xps360_way3_cvt_i32_f64;
      return Call(llvm::FunctionType::get(t, {s->getType(), b_.getInt32Ty()}, false), fn,
                  {s, b_.getInt32(trunc)});
    }
    if (f32) {
      llvm::Value* v = b_.CreateInsertElement(llvm::PoisonValue::get(V4F32()), s, uint64_t(0));
      return b_.CreateIntrinsic(trunc ? llvm::Intrinsic::x86_sse_cvttss2si
                                      : llvm::Intrinsic::x86_sse_cvtss2si, {}, {v});
    }
    auto* v2d = llvm::FixedVectorType::get(b_.getDoubleTy(), 2);
    llvm::Value* v = b_.CreateInsertElement(llvm::PoisonValue::get(v2d), s, uint64_t(0));
    if (!i64) {
      llvm::Value* mx = b_.CreateInsertElement(
          llvm::PoisonValue::get(v2d), llvm::ConstantFP::get(b_.getDoubleTy(), double(INT32_MAX)),
          uint64_t(0));
      v = b_.CreateIntrinsic(llvm::Intrinsic::x86_sse2_min_sd, {}, {v, mx});
      return b_.CreateIntrinsic(trunc ? llvm::Intrinsic::x86_sse2_cvttsd2si
                                      : llvm::Intrinsic::x86_sse2_cvtsd2si, {}, {v});
    }
    llvm::Value* r = b_.CreateIntrinsic(trunc ? llvm::Intrinsic::x86_sse2_cvttsd2si64
                                              : llvm::Intrinsic::x86_sse2_cvtsd2si64, {}, {v});
    llvm::Value* positive = b_.CreateICmpSGE(b_.CreateBitCast(s, b_.getInt64Ty()), b_.getInt64(0));
    llvm::Value* ind = b_.CreateICmpEQ(r, b_.getInt64(INT64_MIN));
    return b_.CreateSelect(b_.CreateAnd(ind, positive), b_.getInt64(INT64_MAX), r);
  }

  // <4 x i32> (as <2 x i64> for C __m128i) helper with a mode argument.
  llvm::Value* VecHelper(void* fn, llvm::Value* v, uint32_t mode) {
    auto* v2 = llvm::FixedVectorType::get(b_.getInt64Ty(), 2);
    llvm::Value* r = Call(llvm::FunctionType::get(v2, {v2, b_.getInt32Ty()}, false), fn,
                          {b_.CreateBitCast(ToV(v), v2), b_.getInt32(mode)});
    return b_.CreateBitCast(r, V4I32());
  }
  // Guest vector address -> (host pointer of its 16-byte block, offset).
  std::pair<llvm::Value*, llvm::Value*> Block(llvm::Value* guest) {
    llvm::Value* a32 = b_.CreateZExtOrTrunc(guest, b_.getInt32Ty());
    llvm::Value* off = b_.CreateAnd(a32, 15);
    return {Addr(b_.CreateAnd(a32, ~15u)), off};
  }

  // fma/sqrt: constrained in strict functions.
  llvm::Value* FIntr(llvm::Intrinsic::ID id, std::vector<llvm::Value*> args) {
    if (strict_) {
      llvm::Intrinsic::ID cid = id == llvm::Intrinsic::fma ? llvm::Intrinsic::experimental_constrained_fma
                                                           : llvm::Intrinsic::experimental_constrained_sqrt;
      return b_.CreateConstrainedFPCall(
          llvm::Intrinsic::getDeclaration(&m_, cid, {args[0]->getType()}), args);
    }
    return b_.CreateIntrinsic(id, {args[0]->getType()}, args);
  }

  llvm::Value* Call(llvm::FunctionType* ft, void* host, std::vector<llvm::Value*> args) {
    mode_ = 0;  // the callee may switch the MXCSR mode
    return b_.CreateCall(ft, Abi(host, ft), args);
  }
  // 5p: an emulator helper (|ft| set) or table (|ft| null). Tier code: the
  // declared w3abi_* name (bound at link); an address without a name fails
  // the function. Battle code (not cached): the absolute address, as before.
  llvm::Value* Abi(const void* host, llvm::FunctionType* ft) {
    if (tier_) {
      if (const char* name = AbiSymbolName(host)) {
        if (ft) return m_.getOrInsertFunction(name, ft).getCallee();
        return m_.getOrInsertGlobal(name, llvm::ArrayType::get(b_.getInt8Ty(), 0));
      }
      abi_unknown_ = true;
    }
    return b_.CreateIntToPtr(b_.getInt64(uint64_t(host)), b_.getPtrTy());
  }
  // A fair fight: C calls only what B calls - the module's native functions.
  // Run 40c: where Edge's reader split code into a function the module keeps
  // inside a bigger one, C went through the JIT fallback on every call (slow,
  // and a recursion through door -> native -> battle -> C overflowed a stack).
  bool HasNative(uint32_t address) {
    const uint32_t offset = address - xe::cpu::native::module().code_base;
    return xps360_native_table && offset < xe::cpu::native::module().code_size &&
           !(offset & 3) && xps360_native_table[offset >> 2];
  }
  void CallGuest(uint32_t address) {
    auto* ptr = b_.getPtrTy();
    if (tier_) {
      CallGuestDynamic(b_.getInt32(address));
      return;
    }
    // Straight to the module's native function when it has one (as B does).
    const uint32_t offset = address - xe::cpu::native::module().code_base;
    NativeFunc* fn = (xps360_native_table &&
                      offset < xe::cpu::native::module().code_size && !(offset & 3))
                         ? xps360_native_table[offset >> 2]
                         : nullptr;
    if (fn) {
      Call(llvm::FunctionType::get(b_.getVoidTy(), {ptr, ptr}, false), (void*)fn,
           {ctx_, base_});
    } else {
      CallGuestDynamic(b_.getInt32(address));
    }
  }
  void CallGuestDynamic(llvm::Value* address) {
    auto* ptr = b_.getPtrTy();
    if (tier_) {
      TierCall(address);
      return;
    }
    llvm::Value* c =
        Call(llvm::FunctionType::get(b_.getVoidTy(), {ptr, ptr, b_.getInt32Ty()}, false),
             (void*)&xps360_way3_call, {ctx_, base_, address});
    // Run 54: a guest tail call (b to a function) stays a jump, as in the
    // JIT; a real call grew the host stack each hop until a wait loop built
    // from tail calls overflowed its fiber's 16 MiB.
    if (tier_ && tail_) {
      llvm::cast<llvm::CallInst>(c)->setTailCallKind(llvm::CallInst::TCK_MustTail);
    }
  }

  // XPS360 6u: guest memory word access (big-endian, volatile as all guest
  // memory in tier code) and the context's GPRs.
  llvm::Value* GLoad32(llvm::Value* guest) {
    return Bswap(b_.CreateAlignedLoad(b_.getInt32Ty(), Addr(guest), llvm::MaybeAlign(1),
                                      /*isVolatile=*/true));
  }
  void GStore32(llvm::Value* guest, llvm::Value* v) {
    b_.CreateAlignedStore(Bswap(v), Addr(guest), llvm::MaybeAlign(1), /*isVolatile=*/true);
  }
  llvm::Value* Gpr32(int n) {
    return b_.CreateTrunc(
        b_.CreateLoad(b_.getInt64Ty(), CtxPtr(offsetof(GuestCtx, r) + 8 * n)), b_.getInt32Ty());
  }
  // A guest address plus a constant (32-bit wrap, as the guest).
  llvm::Value* GAdd(llvm::Value* a, uint32_t k) { return b_.CreateAdd(a, b_.getInt32(k)); }
  // The host pointer of a 4-aligned guest word for atomics (natural alignment).
  llvm::Value* AtomicPtr(llvm::Value* guest) { return Addr(guest); }

  // XPS360 6u: a call to an import thunk. The kernel's critical-section
  // functions run their uncontended paths inline (xboxkrnl_rtl.cc layout:
  // +0x10 lock_count HOST order, +0x14 recursion_count BE, +0x18
  // owning_thread BE; the current thread = KPCR(r13)+0x100, which the kernel
  // set to the thread's guest object); everything else (and the contended
  // paths) calls the handler directly (w3abi_extern), or the tier call.
  void KernelCall(xe::cpu::Function* fsym, bool tail) {
    const uint32_t target = fsym->address();
    const std::string name = fsym->name();
    if (cvars::ps5_way3_inline_cs) {
      if (name == "RtlEnterCriticalSection") return InlineCsEnter(target, tail);
      if (name == "RtlLeaveCriticalSection") return InlineCsLeave(target, tail);
      if (name == "RtlTryEnterCriticalSection") return InlineCsTryEnter(target, tail);
    }
    ExternCall(target, tail);
    FinishKernelCall(tail);
  }
  // The call itself (not a tail call: the handler returns here; a guest tail
  // call `b thunk` returns to our caller right after, see FinishKernelCall).
  void ExternCall(uint32_t target, bool tail) {
    auto* ptr = b_.getPtrTy();
    auto* i32 = b_.getInt32Ty();
    llvm::Value* ret = tail ? ret_ : static_cast<llvm::Value*>(b_.getInt32(call_ret_));
    if (!cvars::ps5_way3_direct_extern) {
      const bool t = tail_;
      tail_ = false;
      force_ret_ = ret;
      TierCall(b_.getInt32(target));
      force_ret_ = nullptr;
      tail_ = t;
      return;
    }
    mode_ = 0;
    auto* fty = llvm::FunctionType::get(b_.getVoidTy(), {ptr, ptr, i32, i32}, false);
    b_.CreateCall(fty, Abi((const void*)&xps360_way3_extern, fty),
                  {base_, ctx_, b_.getInt32(target), ret});
  }
  void FinishKernelCall(bool tail) {
    mode_ = 0;
    if (tail) {
      b_.CreateRetVoid();
      ContinueAfterTerminator();
    }
  }
  llvm::BasicBlock* NewBlock() { return llvm::BasicBlock::Create(c_, "", fn_); }
  void InlineCsEnter(uint32_t target, bool tail) {
    auto* have = NewBlock();
    auto* own = NewBlock();
    auto* take = NewBlock();
    auto* got = NewBlock();
    auto* slow = NewBlock();
    auto* done = NewBlock();
    llvm::Value* cs = Gpr32(3);
    b_.CreateCondBr(b_.CreateICmpEQ(cs, b_.getInt32(0)), slow, have);
    b_.SetInsertPoint(have);
    llvm::Value* thread = GLoad32(GAdd(Gpr32(13), 0x100));
    llvm::Value* owner = GLoad32(GAdd(cs, 0x18));
    b_.CreateCondBr(b_.CreateICmpEQ(owner, thread), own, take);
    b_.SetInsertPoint(own);  // recursion: lock_count + 1, recursion_count + 1
    b_.CreateAtomicRMW(llvm::AtomicRMWInst::Add, AtomicPtr(GAdd(cs, 0x10)), b_.getInt32(1),
                       llvm::MaybeAlign(4), llvm::AtomicOrdering::SequentiallyConsistent);
    GStore32(GAdd(cs, 0x14), b_.CreateAdd(GLoad32(GAdd(cs, 0x14)), b_.getInt32(1)));
    b_.CreateBr(done);
    b_.SetInsertPoint(take);  // free: lock_count -1 -> 0
    auto* x = b_.CreateAtomicCmpXchg(AtomicPtr(GAdd(cs, 0x10)), b_.getInt32(0xFFFFFFFFu),
                                     b_.getInt32(0), llvm::MaybeAlign(4),
                                     llvm::AtomicOrdering::SequentiallyConsistent,
                                     llvm::AtomicOrdering::SequentiallyConsistent);
    b_.CreateCondBr(b_.CreateExtractValue(x, 1), got, slow);
    b_.SetInsertPoint(got);
    GStore32(GAdd(cs, 0x18), thread);
    GStore32(GAdd(cs, 0x14), b_.getInt32(1));
    b_.CreateBr(done);
    b_.SetInsertPoint(slow);  // contended (spin + wait) or null: the kernel
    ExternCall(target, tail);
    b_.CreateBr(done);
    b_.SetInsertPoint(done);
    FinishKernelCall(tail);
  }
  void InlineCsLeave(uint32_t target, bool tail) {
    auto* have = NewBlock();
    auto* nest = NewBlock();
    auto* last = NewBlock();
    auto* last2 = NewBlock();
    auto* undo = NewBlock();
    auto* slow = NewBlock();
    auto* done = NewBlock();
    llvm::Value* cs = Gpr32(3);
    b_.CreateCondBr(b_.CreateICmpEQ(cs, b_.getInt32(0)), slow, have);
    b_.SetInsertPoint(have);
    llvm::Value* rc = GLoad32(GAdd(cs, 0x14));
    b_.CreateCondBr(b_.CreateICmpSGT(rc, b_.getInt32(1)), nest, last);
    b_.SetInsertPoint(nest);  // still held: recursion_count - 1, lock_count - 1
    GStore32(GAdd(cs, 0x14), b_.CreateSub(rc, b_.getInt32(1)));
    b_.CreateAtomicRMW(llvm::AtomicRMWInst::Sub, AtomicPtr(GAdd(cs, 0x10)), b_.getInt32(1),
                       llvm::MaybeAlign(4), llvm::AtomicOrdering::SequentiallyConsistent);
    b_.CreateBr(done);
    b_.SetInsertPoint(last);
    b_.CreateCondBr(b_.CreateICmpEQ(rc, b_.getInt32(1)), last2, slow);
    b_.SetInsertPoint(last2);  // release: owner 0, count 0, lock_count 0 -> -1 (no waiters)
    llvm::Value* owner_ptr = Addr(GAdd(cs, 0x18));
    llvm::Value* owner_raw =
        b_.CreateAlignedLoad(b_.getInt32Ty(), owner_ptr, llvm::MaybeAlign(1), true);
    b_.CreateAlignedStore(b_.getInt32(0), owner_ptr, llvm::MaybeAlign(1), true);
    GStore32(GAdd(cs, 0x14), b_.getInt32(0));
    auto* x = b_.CreateAtomicCmpXchg(AtomicPtr(GAdd(cs, 0x10)), b_.getInt32(0),
                                     b_.getInt32(0xFFFFFFFFu), llvm::MaybeAlign(4),
                                     llvm::AtomicOrdering::SequentiallyConsistent,
                                     llvm::AtomicOrdering::SequentiallyConsistent);
    b_.CreateCondBr(b_.CreateExtractValue(x, 1), done, undo);
    b_.SetInsertPoint(undo);  // waiters: put it back, the kernel releases + wakes one
    b_.CreateAlignedStore(owner_raw, owner_ptr, llvm::MaybeAlign(1), true);
    GStore32(GAdd(cs, 0x14), b_.getInt32(1));
    b_.CreateBr(slow);
    b_.SetInsertPoint(slow);
    ExternCall(target, tail);
    b_.CreateBr(done);
    b_.SetInsertPoint(done);
    FinishKernelCall(tail);
  }
  void InlineCsTryEnter(uint32_t target, bool tail) {
    auto* have = NewBlock();
    auto* got = NewBlock();
    auto* check = NewBlock();
    auto* own = NewBlock();
    auto* no = NewBlock();
    auto* slow = NewBlock();
    auto* done = NewBlock();
    llvm::Value* r3_ptr = CtxPtr(offsetof(GuestCtx, r) + 8 * 3);
    llvm::Value* cs = Gpr32(3);
    b_.CreateCondBr(b_.CreateICmpEQ(cs, b_.getInt32(0)), slow, have);
    b_.SetInsertPoint(have);
    llvm::Value* thread = GLoad32(GAdd(Gpr32(13), 0x100));
    auto* x = b_.CreateAtomicCmpXchg(AtomicPtr(GAdd(cs, 0x10)), b_.getInt32(0xFFFFFFFFu),
                                     b_.getInt32(0), llvm::MaybeAlign(4),
                                     llvm::AtomicOrdering::SequentiallyConsistent,
                                     llvm::AtomicOrdering::SequentiallyConsistent);
    b_.CreateCondBr(b_.CreateExtractValue(x, 1), got, check);
    b_.SetInsertPoint(got);
    GStore32(GAdd(cs, 0x18), thread);
    GStore32(GAdd(cs, 0x14), b_.getInt32(1));
    b_.CreateStore(b_.getInt64(1), r3_ptr);
    b_.CreateBr(done);
    b_.SetInsertPoint(check);
    b_.CreateCondBr(b_.CreateICmpEQ(GLoad32(GAdd(cs, 0x18)), thread), own, no);
    b_.SetInsertPoint(own);
    b_.CreateAtomicRMW(llvm::AtomicRMWInst::Add, AtomicPtr(GAdd(cs, 0x10)), b_.getInt32(1),
                       llvm::MaybeAlign(4), llvm::AtomicOrdering::SequentiallyConsistent);
    GStore32(GAdd(cs, 0x14), b_.CreateAdd(GLoad32(GAdd(cs, 0x14)), b_.getInt32(1)));
    b_.CreateStore(b_.getInt64(1), r3_ptr);
    b_.CreateBr(done);
    b_.SetInsertPoint(no);
    b_.CreateStore(b_.getInt64(0), r3_ptr);
    b_.CreateBr(done);
    b_.SetInsertPoint(slow);
    ExternCall(target, tail);
    b_.CreateBr(done);
    b_.SetInsertPoint(done);
    FinishKernelCall(tail);
  }

  // Run 55: a tier call looks the target up inline (way3tier's page table)
  // and jumps/calls the compiled function directly (preserve_most, the JIT's
  // registers); a guest tail call is a musttail call = a jmp. Only a miss
  // goes through C (xps360_way3_tier_call: compiled since, or the JIT).
  void TierCall(llvm::Value* address) {
    auto* ptr = b_.getPtrTy();
    auto* i32 = b_.getInt32Ty();
    auto* fty = llvm::FunctionType::get(b_.getVoidTy(), {ptr, ptr, i32, i32}, false);
    llvm::Value* ret = force_ret_ ? force_ret_
                       : tail_ ? ret_
                               : static_cast<llvm::Value*>(b_.getInt32(call_ret_));
    mode_ = 0;
    // XPS360 7d: the call site's own cell first (filled from the table below).
    // bl (constant target): the cell is the native function. bctrl: {native,
    // target} - a one-entry inline cache. Cells are written whole words
    // (unordered atomics); a torn pair only costs a guard miss in the callee.
    const bool cache = cvars::ps5_way3_call_cache;
    llvm::MDBuilder md(c_);
    llvm::MDNode* likely = cache ? md.createBranchWeights(4000, 1) : nullptr;
    llvm::MDNode* unlikely = cache ? md.createBranchWeights(1, 4000) : nullptr;
    llvm::PHINode* callee = nullptr;
    llvm::BasicBlock* call_bb = nullptr;
    llvm::Value* cell_fn = nullptr;
    llvm::Value* cell_key = nullptr;
    if (cache) {
      const bool known = llvm::isa<llvm::ConstantInt>(address);
      llvm::Type* cty = known ? static_cast<llvm::Type*>(ptr)
                              : static_cast<llvm::Type*>(llvm::StructType::get(c_, {ptr, i32}));
      auto* cell = new llvm::GlobalVariable(m_, cty, false, llvm::GlobalValue::InternalLinkage,
                                            llvm::Constant::getNullValue(cty), "w3cell");
      cell->setAlignment(llvm::Align(16));
      cell_fn = known ? static_cast<llvm::Value*>(cell) : b_.CreateStructGEP(cty, cell, 0);
      auto* h = b_.CreateAlignedLoad(ptr, cell_fn, llvm::Align(8));
      h->setAtomic(llvm::AtomicOrdering::Unordered);
      llvm::Value* hit = b_.CreateICmpNE(h, llvm::ConstantPointerNull::get(ptr));
      if (!known) {
        cell_key = b_.CreateStructGEP(cty, cell, 1);
        auto* k = b_.CreateAlignedLoad(i32, cell_key, llvm::Align(4));
        k->setAtomic(llvm::AtomicOrdering::Unordered);
        hit = b_.CreateAnd(hit, b_.CreateICmpEQ(k, address));
      }
      llvm::BasicBlock* from = b_.GetInsertBlock();
      call_bb = llvm::BasicBlock::Create(c_, "", fn_);
      auto* lookup = llvm::BasicBlock::Create(c_, "", fn_);
      b_.CreateCondBr(hit, call_bb, lookup, likely);
      b_.SetInsertPoint(call_bb);
      callee = b_.CreatePHI(ptr, 2);
      callee->addIncoming(h, from);
      b_.SetInsertPoint(lookup);
    }
    llvm::Value* off = b_.CreateSub(address, b_.getInt32(way3tier::kBase));
    llvm::Value* in_range =
        b_.CreateAnd(b_.CreateICmpULT(off, b_.getInt32(0x10000000u)),
                     b_.CreateICmpEQ(b_.CreateAnd(address, 3), b_.getInt32(0)));
    llvm::Value* page_index =
        b_.CreateZExt(b_.CreateSelect(in_range, b_.CreateLShr(off, 16), b_.getInt32(0)),
                      b_.getInt64Ty());
    llvm::Value* pages = Abi((const void*)&way3tier::g_pages[0], nullptr);
    llvm::Value* page = b_.CreateLoad(ptr, b_.CreateGEP(ptr, pages, page_index));
    llvm::Value* have_page =
        b_.CreateAnd(in_range, b_.CreateICmpNE(page, llvm::ConstantPointerNull::get(ptr)));
    auto* look = llvm::BasicBlock::Create(c_, "", fn_);
    auto* fast = llvm::BasicBlock::Create(c_, "", fn_);
    auto* slow = llvm::BasicBlock::Create(c_, "", fn_);
    auto* join = llvm::BasicBlock::Create(c_, "", fn_);
    b_.CreateCondBr(have_page, look, slow, likely);
    b_.SetInsertPoint(look);
    llvm::Value* slot = b_.CreateZExt(b_.CreateLShr(b_.CreateAnd(off, 0xFFFF), 2), b_.getInt64Ty());
    llvm::Value* target = b_.CreateLoad(ptr, b_.CreateGEP(ptr, page, slot));
    b_.CreateCondBr(b_.CreateICmpNE(target, llvm::ConstantPointerNull::get(ptr)), fast, slow,
                    likely);
    b_.SetInsertPoint(fast);
    if (cache) {
      auto* st = b_.CreateAlignedStore(target, cell_fn, llvm::Align(8));
      st->setAtomic(llvm::AtomicOrdering::Unordered);
      if (cell_key) {
        auto* sk = b_.CreateAlignedStore(address, cell_key, llvm::Align(4));
        sk->setAtomic(llvm::AtomicOrdering::Unordered);
      }
      callee->addIncoming(target, fast);
      b_.CreateBr(call_bb);
      b_.SetInsertPoint(call_bb);
      target = callee;
    }
    auto* call = b_.CreateCall(fty, target, {base_, ctx_, address, ret});
    if (tail_) {
      call->setTailCallKind(llvm::CallInst::TCK_MustTail);
      b_.CreateRetVoid();
    } else {
      b_.CreateBr(join);
    }
    b_.SetInsertPoint(slow);
    if (tail_) {
      // Trampoline: the caller continues at |address|.
      b_.CreateStore(address, CtxPtr(offsetof(GuestCtx, way3_pending_target)));
      b_.CreateStore(ret, CtxPtr(offsetof(GuestCtx, way3_pending_ret)));
      b_.CreateStore(b_.getInt32(1), CtxPtr(offsetof(GuestCtx, way3_pending)));
      b_.CreateRetVoid();
      b_.SetInsertPoint(join);  // no way in: the tail call's own ret follows
      return;
    }
    b_.CreateCall(fty, Abi((const void*)&xps360_way3_tier_call, fty),
                  {base_, ctx_, address, ret});
    b_.CreateBr(join);
    b_.SetInsertPoint(join);
    // A callee may have left a pending tail call: run it here.
    llvm::Value* pending = b_.CreateLoad(i32, CtxPtr(offsetof(GuestCtx, way3_pending)));
    auto* run = llvm::BasicBlock::Create(c_, "", fn_);
    auto* done = llvm::BasicBlock::Create(c_, "", fn_);
    b_.CreateCondBr(b_.CreateICmpNE(pending, b_.getInt32(0)), run, done, unlikely);
    b_.SetInsertPoint(run);
    auto* run_fty = llvm::FunctionType::get(b_.getVoidTy(), {ptr, ptr}, false);
    b_.CreateCall(run_fty, Abi((const void*)&xps360_way3_run_pending, run_fty),
                  {base_, ctx_});
    b_.CreateBr(done);
    b_.SetInsertPoint(done);
  }

  // Runs |body| only when |cond| (i8) is set, then continues.
  template <typename F>
  void If(llvm::Value* cond, F body, llvm::MDNode* weights = nullptr) {
    auto* yes = llvm::BasicBlock::Create(c_, "", fn_);
    auto* after = llvm::BasicBlock::Create(c_, "", fn_);
    b_.CreateCondBr(b_.CreateICmpNE(cond, llvm::ConstantInt::get(cond->getType(), 0)),
                    yes, after, weights);
    b_.SetInsertPoint(yes);
    body();
    if (!b_.GetInsertBlock()->getTerminator()) b_.CreateBr(after);
    b_.SetInsertPoint(after);
  }
  void ContinueAfterTerminator() {
    // Instructions may follow a return/branch inside a HIR block.
    b_.SetInsertPoint(llvm::BasicBlock::Create(c_, "", fn_));
  }

  llvm::Value* Bool(llvm::Value* i1) { return b_.CreateZExt(i1, b_.getInt8Ty()); }

  // Edge's host layout keeps guest word k in lane k, guest byte j at host byte
  // j ^ 3 and guest halfword j at host halfword j ^ 1. Guest() turns a vector
  // into guest element order as <N x iBITS> (and back: the swap is its own
  // inverse).
  llvm::Value* Guest(llvm::Value* v, unsigned bits) {
    const unsigned n = 128 / bits;
    llvm::Value* x = AsV(v, llvm::FixedVectorType::get(b_.getIntNTy(bits), n));
    if (bits == 32) return x;
    const unsigned flip = bits == 8 ? 3 : 1;
    std::vector<int> mask;
    for (unsigned k = 0; k < n; ++k) mask.push_back(int(k ^ flip));
    return b_.CreateShuffleVector(x, mask);
  }
  // Guest-order bytes of a and b, picked by idx (guest order, 0-31).
  llvm::Value* PermBytes(llvm::Value* idx, llvm::Value* a, llvm::Value* b) {
    llvm::Value* low = b_.CreateAnd(idx, llvm::ConstantInt::get(V16I8(), 15));
    llvm::Value* ra = b_.CreateIntrinsic(llvm::Intrinsic::x86_ssse3_pshuf_b_128, {}, {a, low});
    llvm::Value* rb = b_.CreateIntrinsic(llvm::Intrinsic::x86_ssse3_pshuf_b_128, {}, {b, low});
    llvm::Value* hi = b_.CreateICmpNE(b_.CreateAnd(idx, llvm::ConstantInt::get(V16I8(), 16)),
                                      llvm::ConstantInt::get(V16I8(), 0));
    return b_.CreateSelect(hi, rb, ra);
  }
  // Clamp to [lo, hi] (signed or unsigned compare).
  llvm::Value* Clamp(llvm::Value* v, int64_t lo, int64_t hi, bool is_signed) {
    llvm::Type* t = v->getType();
    if (is_signed) {
      v = b_.CreateBinaryIntrinsic(llvm::Intrinsic::smax, v, llvm::ConstantInt::getSigned(t, lo));
      return b_.CreateBinaryIntrinsic(llvm::Intrinsic::smin, v, llvm::ConstantInt::getSigned(t, hi));
    }
    return b_.CreateBinaryIntrinsic(llvm::Intrinsic::umin, v, llvm::ConstantInt::get(t, hi));
  }
  // The 128-bit guest value as one big-endian integer (and back).
  llvm::Value* GuestI128(llvm::Value* v) {
    return b_.CreateBitCast(ReverseLanes(ToV(v)), b_.getInt128Ty());
  }
  llvm::Value* FromI128(llvm::Value* x) {
    return ReverseLanes(b_.CreateBitCast(x, V4I32()));
  }

  llvm::Value* ShiftAmount(llvm::Value* amount, llvm::Type* t) {
    unsigned bits = t->getScalarSizeInBits();
    llvm::Value* a = b_.CreateZExtOrTrunc(amount, t->getScalarType());
    a = b_.CreateAnd(a, llvm::ConstantInt::get(t->getScalarType(), bits - 1));
    if (t->isVectorTy()) {
      a = b_.CreateVectorSplat(llvm::cast<llvm::FixedVectorType>(t)->getNumElements(), a);
    }
    return a;
  }

  bool LowerInstr(hir::Instr* i) {
    using namespace hir;
    const auto op = i->opcode->num;
    Value* d = i->dest;
    if (d && (d->type == FLOAT32_TYPE || d->type == FLOAT64_TYPE)) uses_fp_ = true;
    if (tier_) {
      const int want = FpMode(i);
      if (want && (want != mode_ || b_.GetInsertBlock() != mode_block_)) {
        EmitMode(want);
        mode_ = want;
        mode_block_ = b_.GetInsertBlock();
      }
    }
    // Run 39: a vector function's C version broke the game (8216DBB0); vector
    // lowering stays out of the battle until it is verified on its own.
    {
      bool vector = d && d->type == VEC128_TYPE;
      const uint32_t sig = i->opcode->signature;
      for (int k = 0; k < 3 && !vector; ++k) {
        if (((sig >> (3 * (k + 1))) & 7) == OPCODE_SIG_TYPE_V &&
            i->srcs[k].value && i->srcs[k].value->type == VEC128_TYPE) {
          vector = true;
        }
      }
      // Way 3 for real (tier): vectors on, checked by the self-test.
      if (vector && !tier_) return Fail(i, "vector code held out of the battle");
    }
    auto S1 = [&] { return Get(i->src1.value); };
    auto S2 = [&] { return Get(i->src2.value); };
    auto S3 = [&] { return Get(i->src3.value); };
    auto isF = [&](llvm::Value* v) { return v->getType()->isFloatingPointTy(); };
    switch (op) {
      case OPCODE_COMMENT:
      case OPCODE_NOP:
      case OPCODE_SOURCE_OFFSET:
      case OPCODE_CONTEXT_BARRIER:
      case OPCODE_LOAD_BARRIER:
      case OPCODE_CACHE_CONTROL:
        return true;
      case OPCODE_DELAY_EXECUTION:
        // XPS360 xd4: a poll loop's park call (ps5_poll_park), made only when
        // the loop branch's condition (src1) says it goes round again.
        if (i->flags == xe::cpu::backend::xps360_poll_park_flag_true ||
            i->flags == xe::cpu::backend::xps360_poll_park_flag_false) {
          llvm::Value* cond = Get(i->src1.value);
          llvm::Value* zero = llvm::ConstantInt::get(cond->getType(), 0);
          llvm::Value* again =
              i->flags == xe::cpu::backend::xps360_poll_park_flag_true
                  ? b_.CreateICmpNE(cond, zero)
                  : b_.CreateICmpEQ(cond, zero);
          If(Bool(again), [&] {
            Call(llvm::FunctionType::get(b_.getVoidTy(), {b_.getPtrTy()}, false),
                 (void*)&xps360_way3_poll_park, {ctx_});
          });
        }
        return true;
      case OPCODE_SET_RETURN_ADDRESS:
        // The guest return address the next (non-tail) call passes on.
        call_ret_ = uint32_t(i->src1.value->constant.u64);
        return true;
      case OPCODE_CHECK_PREEMPT:
        if (tier_) {
          // Run 72: volatile - set by another thread; a hoisted load made a
          // guest spin loop never yield (GTA IV stuck loading).
          llvm::Value* flag = b_.CreateLoad(
              b_.getInt8Ty(), CtxPtr(offsetof(GuestCtx, preempt_requested)), /*isVolatile=*/true);
          // XPS360 7d: the yield is the cold path (laid out of line).
          If(flag, [&] {
            Call(llvm::FunctionType::get(b_.getVoidTy(), {b_.getPtrTy()}, false),
                 (void*)&xps360_way3_preempt, {ctx_});
          }, cvars::ps5_way3_call_cache ? llvm::MDBuilder(c_).createBranchWeights(1, 4000)
                                        : nullptr);
        }
        return true;
      case OPCODE_MEMORY_BARRIER:
        b_.CreateFence(llvm::AtomicOrdering::SequentiallyConsistent);
        return true;

      // ---- control
      case OPCODE_BRANCH:
        b_.CreateBr(blocks_[i->src1.label->block]);
        ContinueAfterTerminator();
        return true;
      case OPCODE_BRANCH_TRUE:
      case OPCODE_BRANCH_FALSE: {
        llvm::Value* cond = S1();
        llvm::Value* set = b_.CreateICmpNE(cond, llvm::ConstantInt::get(cond->getType(), 0));
        auto* next = llvm::BasicBlock::Create(c_, "", fn_);
        auto* target = blocks_[i->src2.label->block];
        if (op == OPCODE_BRANCH_TRUE) {
          b_.CreateCondBr(set, target, next);
        } else {
          b_.CreateCondBr(set, next, target);
        }
        b_.SetInsertPoint(next);
        return true;
      }
      case OPCODE_RETURN:
        if (cr_flush_on_return) FlushCr();
        b_.CreateRetVoid();
        ContinueAfterTerminator();
        return true;
      case OPCODE_RETURN_TRUE:
        If(S1(), [&] {
          if (cr_flush_on_return) FlushCr();
          b_.CreateRetVoid();
        });
        return true;
      case OPCODE_CALL:
      case OPCODE_CALL_EXTERN:
        // 5d (console runs aotfix1/aotfix2): an import thunk's code is "sc 2",
        // which Edge's front end turns into CALL_EXTERN(the function itself).
        // The lazy tier never saw one (Translatable: kExtern), but the AOT
        // path lowered a fresh copy (behavior kDefault): the extern call
        // became a tier call to its own address = a native function that
        // calls itself forever (fiber stack overflow at 82A026AC/82A02BCC,
        // then the guest thread was halted: no frame). Way 3 never lowers an
        // extern call; the JIT runs those functions.
        if (tier_ && op == OPCODE_CALL_EXTERN) {
          return Fail(i, i->src1.symbol && i->src1.symbol->address() == self_
                             ? "import thunk (extern call to itself)"
                             : "extern call (builtin or import)");
        }
        if (!tier_ && !HasNative(i->src1.symbol->address())) {
          return Fail(i, "calls code the native module keeps inside another function");
        }
        if (i->flags & CALL_TAIL) FlushCr();  // XPS360 6u: a jump, not a call
        // XPS360 6u: a call to an import thunk (kernel function).
        if (tier_ && op == OPCODE_CALL &&
            i->src1.symbol->behavior() == xe::cpu::Function::Behavior::kExtern &&
            (cvars::ps5_way3_direct_extern || cvars::ps5_way3_inline_cs)) {
          KernelCall(i->src1.symbol, (i->flags & CALL_TAIL) != 0);
          return true;
        }
        tail_ = i->flags & CALL_TAIL;
        CallGuest(i->src1.symbol->address());
        tail_ = false;
        if (i->flags & CALL_TAIL) {
          b_.CreateRetVoid();
          ContinueAfterTerminator();
        }
        return true;
      case OPCODE_CALL_TRUE:
        if (!tier_ && !HasNative(i->src2.symbol->address())) {
          return Fail(i, "calls code the native module keeps inside another function");
        }
        If(S1(), [&] {
          if (i->flags & CALL_TAIL) FlushCr();  // XPS360 6u
          tail_ = i->flags & CALL_TAIL;
          CallGuest(i->src2.symbol->address());
          tail_ = false;
          if (i->flags & CALL_TAIL) b_.CreateRetVoid();
        });
        return true;
      case OPCODE_CALL_INDIRECT:
        if (tier_ && (i->flags & CALL_POSSIBLE_RETURN)) {
          llvm::Value* t32 = b_.CreateZExtOrTrunc(S1(), b_.getInt32Ty());
          If(b_.CreateICmpEQ(t32, ret_), [&] {
            if (cr_flush_on_return) FlushCr();
            b_.CreateRetVoid();
          });
        }
        if (i->flags & CALL_TAIL) FlushCr();  // XPS360 6u: bctr = a jump
        tail_ = i->flags & CALL_TAIL;
        CallGuestDynamic(b_.CreateZExtOrTrunc(S1(), b_.getInt32Ty()));
        tail_ = false;
        if (i->flags & CALL_TAIL) {
          b_.CreateRetVoid();
          ContinueAfterTerminator();
        }
        return true;
      case OPCODE_CALL_INDIRECT_TRUE: {
        llvm::Value* target = S2();
        If(S1(), [&] {
          if (tier_ && (i->flags & CALL_POSSIBLE_RETURN)) {
            llvm::Value* t32 = b_.CreateZExtOrTrunc(target, b_.getInt32Ty());
            If(b_.CreateICmpEQ(t32, ret_), [&] {
              if (cr_flush_on_return) FlushCr();
              b_.CreateRetVoid();
            });
          }
          if (i->flags & CALL_TAIL) FlushCr();  // XPS360 6u
          tail_ = i->flags & CALL_TAIL;
          CallGuestDynamic(b_.CreateZExtOrTrunc(target, b_.getInt32Ty()));
          tail_ = false;
          if (i->flags & CALL_TAIL) b_.CreateRetVoid();
        });
        return true;
      }

      // ---- values, locals, context
      case OPCODE_ASSIGN:
        Set(d, S1());
        return true;
      case OPCODE_LOAD_LOCAL: {
        auto* slot = Local(i->src1.value);
        Set(d, b_.CreateLoad(Ty(d->type), slot));
        return true;
      }
      case OPCODE_STORE_LOCAL:
        b_.CreateStore(S2(), Local(i->src1.value));
        return true;
      case OPCODE_LOAD_CONTEXT: {
        if (cr_local_ && IsVolatileCr(i->src1.offset)) {  // XPS360 6u
          Set(d, b_.CreateLoad(b_.getInt8Ty(), CrLocal(i->src1.offset)));
          return true;
        }
        llvm::Value* v = b_.CreateLoad(Ty(d->type), CtxPtr(i->src1.offset));
        if (!tier_ && d->type == VEC128_TYPE && IsVReg(i->src1.offset)) v = ReverseLanes(v);
        Set(d, v);
        return true;
      }
      case OPCODE_STORE_CONTEXT: {
        if (cr_local_ && IsVolatileCr(i->src1.offset)) {  // XPS360 6u
          b_.CreateStore(S2(), CrLocal(i->src1.offset));
          return true;
        }
        llvm::Value* v = S2();
        if (!tier_ && i->src2.value->type == VEC128_TYPE && IsVReg(i->src1.offset)) v = ReverseLanes(v);
        b_.CreateStore(v, CtxPtr(i->src1.offset));
        return true;
      }
      case OPCODE_LOAD_CLOCK:
        Set(d, Call(llvm::FunctionType::get(b_.getInt64Ty(), {}, false),
                    (void*)&xps360_way3_clock, {}));
        return true;

      // ---- memory
      case OPCODE_LOAD:
      case OPCODE_LOAD_OFFSET: {
        llvm::Value* a = S1();
        if (op == OPCODE_LOAD_OFFSET) a = b_.CreateAdd(a, b_.CreateZExtOrTrunc(S2(), a->getType()));
        // Run 72: guest memory is shared with other guest threads and devices:
        // every access happens, in order, as in the JIT (LLVM hoisted a polled
        // flag out of a spin loop -> endless loading). Align 1: guest
        // addresses may be unaligned.
        llvm::Value* v = b_.CreateAlignedLoad(Ty(d->type), Addr(a), llvm::MaybeAlign(1),
                                              /*isVolatile=*/!!tier_);
        if (i->flags & LOAD_STORE_BYTE_SWAP) v = Bswap(v);
        Set(d, v);
        return true;
      }
      case OPCODE_STORE:
      case OPCODE_STORE_OFFSET: {
        llvm::Value* a = S1();
        llvm::Value* v = S2();
        if (op == OPCODE_STORE_OFFSET) {
          a = b_.CreateAdd(a, b_.CreateZExtOrTrunc(S2(), a->getType()));
          v = S3();
        }
        if (i->flags & LOAD_STORE_BYTE_SWAP) v = Bswap(v);
        b_.CreateAlignedStore(v, Addr(a), llvm::MaybeAlign(1), /*isVolatile=*/!!tier_);
        return true;
      }
      case OPCODE_RESERVED_LOAD: {
        if (tier_) {
          const bool w64 = d->type == INT64_TYPE;
          llvm::Type* t = w64 ? b_.getInt64Ty() : b_.getInt32Ty();
          Set(d, Call(llvm::FunctionType::get(t, {b_.getPtrTy(), b_.getInt32Ty()}, false),
                      w64 ? (void*)&xps360_way3_rload64 : (void*)&xps360_way3_rload32,
                      {ctx_, b_.CreateZExtOrTrunc(S1(), b_.getInt32Ty())}));
          return true;
        }
        // (battle prototype) value-only reservation.
        llvm::Value* a = S1();
        llvm::Value* v = b_.CreateLoad(Ty(d->type), Addr(a));
        b_.CreateStore(b_.CreateZExtOrTrunc(v, b_.getInt64Ty()),
                       CtxPtr(offsetof(GuestCtx, native_reserved)));
        Set(d, v);
        return true;
      }
      case OPCODE_RESERVED_STORE: {
        llvm::Value* v = S2();
        if (tier_) {
          const bool w64 = v->getType()->isIntegerTy(64);
          Set(d, Call(llvm::FunctionType::get(b_.getInt8Ty(),
                                              {b_.getPtrTy(), b_.getInt32Ty(), v->getType()},
                                              false),
                      w64 ? (void*)&xps360_way3_rstore64 : (void*)&xps360_way3_rstore32,
                      {ctx_, b_.CreateZExtOrTrunc(S1(), b_.getInt32Ty()), v}));
          return true;
        }
        llvm::Value* expected = b_.CreateZExtOrTrunc(
            b_.CreateLoad(b_.getInt64Ty(), CtxPtr(offsetof(GuestCtx, native_reserved))),
            v->getType());
        auto* x = b_.CreateAtomicCmpXchg(Addr(S1()), expected, v, llvm::MaybeAlign(),
                                         llvm::AtomicOrdering::SequentiallyConsistent,
                                         llvm::AtomicOrdering::SequentiallyConsistent);
        Set(d, Bool(b_.CreateExtractValue(x, 1)));
        return true;
      }
      case OPCODE_ATOMIC_COMPARE_EXCHANGE: {
        auto* x = b_.CreateAtomicCmpXchg(Addr(S1()), S2(), S3(), llvm::MaybeAlign(),
                                         llvm::AtomicOrdering::SequentiallyConsistent,
                                         llvm::AtomicOrdering::SequentiallyConsistent);
        Set(d, Bool(b_.CreateExtractValue(x, 1)));
        return true;
      }

      // ---- casts
      case OPCODE_CAST:
        Set(d, b_.CreateBitCast(S1(), Ty(d->type)));
        return true;
      case OPCODE_ZERO_EXTEND:
        Set(d, b_.CreateZExt(S1(), Ty(d->type)));
        return true;
      case OPCODE_SIGN_EXTEND:
        Set(d, b_.CreateSExt(S1(), Ty(d->type)));
        return true;
      case OPCODE_TRUNCATE:
        Set(d, b_.CreateTrunc(S1(), Ty(d->type)));
        return true;
      case OPCODE_CONVERT: {
        llvm::Value* s = S1();
        llvm::Type* t = Ty(d->type);
        if (s->getType()->isFloatingPointTy() && t->isFloatingPointTy()) {
          Set(d, s->getType()->getPrimitiveSizeInBits() < t->getPrimitiveSizeInBits()
                     ? b_.CreateFPExt(s, t)
                     : b_.CreateFPTrunc(s, t));
        } else if (s->getType()->isFloatingPointTy()) {
          llvm::Value* r = FloatToInt(i, s, t);
          if (!r) return Fail(i, "float to int type");
          Set(d, r);
        } else {
          Set(d, b_.CreateSIToFP(s, t));
        }
        return true;
      }
      // lfs: float bits -> double; a signaling NaN stays signaling (Edge).
      case OPCODE_UNPACK_SINGLE: {
        llvm::Value* bits = S1();
        if (bits->getType()->isFloatTy()) bits = b_.CreateBitCast(bits, b_.getInt32Ty());
        llvm::Value* dv = b_.CreateFPExt(b_.CreateBitCast(bits, b_.getFloatTy()), b_.getDoubleTy());
        if (tier_ && cvars::ps5_way3_fp_fast && fn_) {
          // XPS360 7d: the NaN fix-up only on a rarely taken branch (the
          // exponent test on the bits, as below; the same result bits).
          llvm::Value* nan =
              b_.CreateICmpUGT(b_.CreateAnd(bits, 0x7FFFFFFFu), b_.getInt32(0x7F800000u));
          llvm::BasicBlock* from = b_.GetInsertBlock();
          auto* fix = llvm::BasicBlock::Create(c_, "", fn_);
          auto* ok = llvm::BasicBlock::Create(c_, "", fn_);
          b_.CreateCondBr(nan, fix, ok, llvm::MDBuilder(c_).createBranchWeights(1, 4000));
          b_.SetInsertPoint(fix);
          llvm::Value* quiet = b_.CreateICmpNE(b_.CreateAnd(bits, 1u << 22), b_.getInt32(0));
          llvm::Value* di = b_.CreateBitCast(dv, b_.getInt64Ty());
          llvm::Value* fixed = b_.CreateBitCast(
              b_.CreateSelect(quiet, di, b_.CreateAnd(di, ~(uint64_t(1) << 51))), b_.getDoubleTy());
          b_.CreateBr(ok);
          b_.SetInsertPoint(ok);
          auto* phi = b_.CreatePHI(b_.getDoubleTy(), 2);
          phi->addIncoming(dv, from);
          phi->addIncoming(fixed, fix);
          if (mode_block_ == from) mode_block_ = ok;  // the MXCSR mode still holds
          Set(d, phi);
          return true;
        }
        llvm::Value* nan = b_.CreateICmpUGT(b_.CreateAnd(bits, 0x7FFFFFFFu), b_.getInt32(0x7F800000u));
        llvm::Value* snan = b_.CreateAnd(nan, b_.CreateICmpEQ(b_.CreateAnd(bits, 1u << 22), b_.getInt32(0)));
        llvm::Value* di = b_.CreateBitCast(dv, b_.getInt64Ty());
        llvm::Value* cleared = b_.CreateAnd(di, ~(uint64_t(1) << 51));
        Set(d, b_.CreateBitCast(b_.CreateSelect(snan, cleared, di), b_.getDoubleTy()));
        return true;
      }
      // stfs: double -> float bits; a NaN keeps its quiet bit (bit 51 -> 22).
      case OPCODE_PACK_SINGLE: {
        llvm::Value* dv = S1();
        llvm::Value* di = b_.CreateBitCast(dv, b_.getInt64Ty());
        llvm::Value* f = b_.CreateBitCast(b_.CreateFPTrunc(dv, b_.getFloatTy()), b_.getInt32Ty());
        llvm::Value* nan = b_.CreateICmpUGT(b_.CreateAnd(di, ~(uint64_t(1) << 63)),
                                            b_.getInt64(0x7FF0000000000000ull));
        llvm::Value* quiet = b_.CreateAnd(b_.CreateTrunc(b_.CreateLShr(di, 51 - 22), b_.getInt32Ty()),
                                          b_.getInt32(1u << 22));
        llvm::Value* fixed = b_.CreateOr(b_.CreateAnd(f, ~(1u << 22)), quiet);
        llvm::Value* r;
        if (tier_ && cvars::ps5_way3_fp_fast && fn_) {
          // XPS360 7d: the same, the fix-up on a rarely taken branch. LLVM
          // sinks |quiet| / |fixed| (used only there) into it.
          llvm::BasicBlock* from = b_.GetInsertBlock();
          auto* fix = llvm::BasicBlock::Create(c_, "", fn_);
          auto* ok = llvm::BasicBlock::Create(c_, "", fn_);
          b_.CreateCondBr(nan, fix, ok, llvm::MDBuilder(c_).createBranchWeights(1, 4000));
          b_.SetInsertPoint(fix);
          b_.CreateBr(ok);
          b_.SetInsertPoint(ok);
          auto* phi = b_.CreatePHI(b_.getInt32Ty(), 2);
          phi->addIncoming(f, from);
          phi->addIncoming(fixed, fix);
          if (mode_block_ == from) mode_block_ = ok;
          r = phi;
        } else {
          r = b_.CreateSelect(nan, fixed, f);
        }
        Set(d, d->type == hir::FLOAT32_TYPE ? b_.CreateBitCast(r, b_.getFloatTy()) : r);
        return true;
      }
      case OPCODE_TO_SINGLE:
        Set(d, b_.CreateFPExt(b_.CreateFPTrunc(S1(), b_.getFloatTy()), b_.getDoubleTy()));
        return true;
      case OPCODE_ROUND: {
        llvm::Intrinsic::ID id;
        switch (i->flags) {
          case ROUND_TO_ZERO: id = llvm::Intrinsic::trunc; break;
          case ROUND_TO_NEAREST: id = llvm::Intrinsic::roundeven; break;
          case ROUND_TO_MINUS_INFINITY: id = llvm::Intrinsic::floor; break;
          case ROUND_TO_POSITIVE_INFINITY: id = llvm::Intrinsic::ceil; break;
          default: id = llvm::Intrinsic::nearbyint; break;
        }
        llvm::Value* s = S1();
        if (d->type == VEC128_TYPE) s = AsV(s, V4F32());
        llvm::Value* r = b_.CreateUnaryIntrinsic(id, s);
        Set(d, d->type == VEC128_TYPE ? ToV(r) : r);
        return true;
      }

      // ---- compares / select
      case OPCODE_COMPARE_EQ: case OPCODE_COMPARE_NE: case OPCODE_COMPARE_SLT:
      case OPCODE_COMPARE_SLE: case OPCODE_COMPARE_SGT: case OPCODE_COMPARE_SGE:
      case OPCODE_COMPARE_ULT: case OPCODE_COMPARE_ULE: case OPCODE_COMPARE_UGT:
      case OPCODE_COMPARE_UGE: {
        llvm::Value* a = S1();
        llvm::Value* b2 = S2();
        if (a->getType()->isVectorTy()) return Fail(i, "vector scalar compare");
        llvm::Value* r;
        if (isF(a)) {
          llvm::CmpInst::Predicate p;
          switch (op) {
            case OPCODE_COMPARE_EQ: p = llvm::CmpInst::FCMP_OEQ; break;
            case OPCODE_COMPARE_NE: p = llvm::CmpInst::FCMP_UNE; break;
            case OPCODE_COMPARE_SLT: case OPCODE_COMPARE_ULT: p = llvm::CmpInst::FCMP_OLT; break;
            case OPCODE_COMPARE_SLE: case OPCODE_COMPARE_ULE: p = llvm::CmpInst::FCMP_OLE; break;
            case OPCODE_COMPARE_SGT: case OPCODE_COMPARE_UGT: p = llvm::CmpInst::FCMP_OGT; break;
            default: p = llvm::CmpInst::FCMP_OGE; break;
          }
          r = b_.CreateFCmp(p, a, b2);
        } else {
          llvm::CmpInst::Predicate p;
          switch (op) {
            case OPCODE_COMPARE_EQ: p = llvm::CmpInst::ICMP_EQ; break;
            case OPCODE_COMPARE_NE: p = llvm::CmpInst::ICMP_NE; break;
            case OPCODE_COMPARE_SLT: p = llvm::CmpInst::ICMP_SLT; break;
            case OPCODE_COMPARE_SLE: p = llvm::CmpInst::ICMP_SLE; break;
            case OPCODE_COMPARE_SGT: p = llvm::CmpInst::ICMP_SGT; break;
            case OPCODE_COMPARE_SGE: p = llvm::CmpInst::ICMP_SGE; break;
            case OPCODE_COMPARE_ULT: p = llvm::CmpInst::ICMP_ULT; break;
            case OPCODE_COMPARE_ULE: p = llvm::CmpInst::ICMP_ULE; break;
            case OPCODE_COMPARE_UGT: p = llvm::CmpInst::ICMP_UGT; break;
            default: p = llvm::CmpInst::ICMP_UGE; break;
          }
          r = b_.CreateICmp(p, a, b2);
        }
        Set(d, Bool(r));
        return true;
      }
      case OPCODE_IS_NAN:
        Set(d, Bool(b_.CreateFCmpUNO(S1(), S1())));
        return true;
      case OPCODE_SELECT: {
        llvm::Value* cond = S1();
        if (cond->getType()->isVectorTy()) {
          // Bitwise select (vsel): set mask bits pick src3, clear ones src2.
          llvm::Value* m = ToV(cond);
          Set(d, b_.CreateOr(b_.CreateAnd(m, ToV(S3())),
                             b_.CreateAnd(b_.CreateNot(m), ToV(S2()))));
        } else {
          Set(d, b_.CreateSelect(b_.CreateICmpNE(cond, llvm::ConstantInt::get(cond->getType(), 0)),
                                 S2(), S3()));
        }
        return true;
      }

      // ---- arithmetic (scalar int/float; VEC128 = 4 x float)
      case OPCODE_ADD: case OPCODE_SUB: case OPCODE_MUL: case OPCODE_DIV: {
        llvm::Value* a = S1();
        llvm::Value* b2 = S2();
        const bool vec = d->type == VEC128_TYPE;
        if (vec) { a = AsV(a, V4F32()); b2 = AsV(b2, V4F32()); }
        llvm::Value* r;
        if (vec || isF(a)) {
          switch (op) {
            case OPCODE_ADD: r = b_.CreateFAdd(a, b2); break;
            case OPCODE_SUB: r = b_.CreateFSub(a, b2); break;
            case OPCODE_MUL: r = b_.CreateFMul(a, b2); break;
            default: r = b_.CreateFDiv(a, b2); break;
          }
        } else {
          switch (op) {
            case OPCODE_ADD: r = b_.CreateAdd(a, b2); break;
            case OPCODE_SUB: r = b_.CreateSub(a, b2); break;
            case OPCODE_MUL: r = b_.CreateMul(a, b2); break;
            default: {
              // PowerPC: no trap, 0 on divide by zero and on overflow.
              llvm::Value* zero = llvm::ConstantInt::get(a->getType(), 0);
              llvm::Value* bad = b_.CreateICmpEQ(b2, zero);
              const bool u = i->flags & ARITHMETIC_UNSIGNED;
              if (!u) {
                llvm::Value* minv = llvm::ConstantInt::get(
                    a->getType(), llvm::APInt::getSignedMinValue(a->getType()->getIntegerBitWidth()));
                bad = b_.CreateOr(bad, b_.CreateAnd(b_.CreateICmpEQ(a, minv),
                                                    b_.CreateICmpEQ(b2, llvm::ConstantInt::getSigned(a->getType(), -1))));
              }
              llvm::Value* safe = b_.CreateSelect(bad, llvm::ConstantInt::get(a->getType(), 1), b2);
              llvm::Value* q = u ? b_.CreateUDiv(a, safe) : b_.CreateSDiv(a, safe);
              r = b_.CreateSelect(bad, zero, q);
              break;
            }
          }
        }
        Set(d, vec ? ToV(r) : r);
        return true;
      }
      case OPCODE_ADD_CARRY: {
        llvm::Value* a = S1();
        llvm::Value* c3 = b_.CreateZExtOrTrunc(S3(), a->getType());
        Set(d, b_.CreateAdd(b_.CreateAdd(a, S2()), c3));
        return true;
      }
      case OPCODE_MUL_HI: {
        llvm::Value* a = S1();
        llvm::Value* b2 = S2();
        unsigned bits = a->getType()->getIntegerBitWidth();
        auto* wide = b_.getIntNTy(bits * 2);
        const bool u = i->flags & ARITHMETIC_UNSIGNED;
        llvm::Value* wa = u ? b_.CreateZExt(a, wide) : b_.CreateSExt(a, wide);
        llvm::Value* wb = u ? b_.CreateZExt(b2, wide) : b_.CreateSExt(b2, wide);
        Set(d, b_.CreateTrunc(b_.CreateLShr(b_.CreateMul(wa, wb), bits), a->getType()));
        return true;
      }
      case OPCODE_MUL_ADD:
      case OPCODE_MUL_SUB: {
        llvm::Value* a = S1(); llvm::Value* b2 = S2(); llvm::Value* c3 = S3();
        const bool vec = d->type == VEC128_TYPE;
        if (vec) { a = AsV(a, V4F32()); b2 = AsV(b2, V4F32()); c3 = AsV(c3, V4F32()); }
        if (op == OPCODE_MUL_SUB) c3 = b_.CreateFNeg(c3);
        llvm::Value* r = FIntr(llvm::Intrinsic::fma, {a, b2, c3});
        if (i->flags & ARITHMETIC_NEGATE_RESULT) {
          // The sign of a NaN result stays as it is (as the hardware).
          r = b_.CreateSelect(b_.CreateFCmpUNO(r, r), r, b_.CreateFNeg(r));
        }
        Set(d, vec ? ToV(r) : r);
        return true;
      }
      case OPCODE_NEG: case OPCODE_ABS: case OPCODE_SQRT: case OPCODE_RSQRT:
      case OPCODE_RECIP: {
        llvm::Value* a = S1();
        const bool vec = d->type == VEC128_TYPE;
        if (vec) a = AsV(a, V4F32());
        llvm::Value* r;
        if (!vec && !isF(a)) {
          if (op == OPCODE_NEG) r = b_.CreateNeg(a);
          else if (op == OPCODE_ABS) r = b_.CreateBinaryIntrinsic(llvm::Intrinsic::abs, a, b_.getFalse());
          else return Fail(i, "integer sqrt/rsqrt/recip");
        } else {
          llvm::Value* one = llvm::ConstantFP::get(a->getType(), 1.0);
          switch (op) {
            case OPCODE_NEG: r = b_.CreateFNeg(a); break;
            case OPCODE_ABS: r = b_.CreateUnaryIntrinsic(llvm::Intrinsic::fabs, a); break;
            case OPCODE_SQRT: r = FIntr(llvm::Intrinsic::sqrt, {a}); break;
            case OPCODE_RSQRT: {
              if (vec) {
                r = Call(llvm::FunctionType::get(V4F32(), {V4F32()}, false),
                         (void*)&xps360_way3_vrsqrte, {a});
                break;
              }
              llvm::Value* x = a->getType()->isFloatTy() ? b_.CreateFPExt(a, b_.getDoubleTy()) : a;
              llvm::Value* est = Call(llvm::FunctionType::get(b_.getDoubleTy(), {b_.getDoubleTy()}, false),
                                      (void*)&xps360_way3_frsqrte, {x});
              r = a->getType()->isFloatTy() ? b_.CreateFPTrunc(est, b_.getFloatTy()) : est;
              break;
            }
            default: r = b_.CreateFDiv(one, a); break;
          }
        }
        Set(d, vec ? ToV(r) : r);
        return true;
      }
      case OPCODE_MAX: case OPCODE_MIN: {
        llvm::Value* a = S1(); llvm::Value* b2 = S2();
        const bool vec = d->type == VEC128_TYPE;
        if (vec) { a = AsV(a, V4F32()); b2 = AsV(b2, V4F32()); }
        llvm::Value* pick;
        if (vec || isF(a)) {  // x86 maxss/minss order
          pick = op == OPCODE_MAX ? b_.CreateFCmpOGT(a, b2) : b_.CreateFCmpOLT(a, b2);
        } else {
          pick = op == OPCODE_MAX ? b_.CreateICmpSGT(a, b2) : b_.CreateICmpSLT(a, b2);
        }
        llvm::Value* r = b_.CreateSelect(pick, a, b2);
        Set(d, vec ? ToV(r) : r);
        return true;
      }
      case OPCODE_DOT_PRODUCT_3:
      case OPCODE_DOT_PRODUCT_4: {
        llvm::Value* p = b_.CreateFMul(AsV(S1(), V4F32()), AsV(S2(), V4F32()));
        llvm::Value* s = b_.CreateExtractElement(p, uint64_t(0));
        const int n = op == OPCODE_DOT_PRODUCT_3 ? 3 : 4;
        for (int k = 1; k < n; ++k) s = b_.CreateFAdd(s, b_.CreateExtractElement(p, uint64_t(k)));
        if (d->type == VEC128_TYPE) {
          Set(d, ToV(b_.CreateVectorSplat(4, s)));
        } else {
          Set(d, s);
        }
        return true;
      }

      // ---- bits
      case OPCODE_AND: case OPCODE_OR: case OPCODE_XOR: case OPCODE_AND_NOT: {
        llvm::Value* a = S1(); llvm::Value* b2 = S2();
        llvm::Value* r;
        switch (op) {
          case OPCODE_AND: r = b_.CreateAnd(a, b2); break;
          case OPCODE_OR: r = b_.CreateOr(a, b2); break;
          case OPCODE_XOR: r = b_.CreateXor(a, b2); break;
          default: r = b_.CreateAnd(a, b_.CreateNot(b2)); break;
        }
        Set(d, r);
        return true;
      }
      case OPCODE_NOT:
        Set(d, b_.CreateNot(S1()));
        return true;
      case OPCODE_SHL: case OPCODE_SHR: case OPCODE_SHA: {
        llvm::Value* a = S1();
        if (a->getType()->isVectorTy()) {
          if (op == OPCODE_SHA) return Fail(i, "arithmetic shift of a vector");
          // The whole 128-bit guest value, by (amount & 7) bits, as Edge.
          llvm::Value* x = GuestI128(a);
          llvm::Value* n = b_.CreateZExt(b_.CreateAnd(b_.CreateZExtOrTrunc(S2(), b_.getInt8Ty()),
                                                      b_.getInt8(7)),
                                         b_.getInt128Ty());
          x = op == OPCODE_SHL ? b_.CreateShl(x, n) : b_.CreateLShr(x, n);
          Set(d, FromI128(x));
          return true;
        }
        llvm::Value* n = ShiftAmount(S2(), a->getType());
        Set(d, op == OPCODE_SHL ? b_.CreateShl(a, n)
               : op == OPCODE_SHR ? b_.CreateLShr(a, n)
                                  : b_.CreateAShr(a, n));
        return true;
      }
      case OPCODE_ROTATE_LEFT: {
        llvm::Value* a = S1();
        llvm::Value* n = ShiftAmount(S2(), a->getType());
        Set(d, b_.CreateIntrinsic(llvm::Intrinsic::fshl, {a->getType()}, {a, a, n}));
        return true;
      }
      case OPCODE_BYTE_SWAP:
        Set(d, Bswap(S1()));
        return true;
      case OPCODE_CNTLZ: {
        llvm::Value* r = b_.CreateBinaryIntrinsic(llvm::Intrinsic::ctlz, S1(), b_.getFalse());
        Set(d, b_.CreateZExtOrTrunc(r, b_.getInt8Ty()));
        return true;
      }

      // ---- vectors (Edge lane order: 32-bit lane k = guest word k;
      //      byte j of the guest vector = host byte j ^ 3, halfword j = j ^ 1)
      case OPCODE_VECTOR_ADD: case OPCODE_VECTOR_SUB: {
        // VECTOR_ADD/SUB: flags = part | arithmetic flags << 8.
        const bool sat = (i->flags >> 8) & ARITHMETIC_SATURATE;
        const bool uns = (i->flags >> 8) & ARITHMETIC_UNSIGNED;
        auto part = hir::TypeName(i->flags & 0xFF);
        auto* vt = VPart(part);
        if (!vt) return Fail(i, "part type");
        llvm::Value* a = AsV(S1(), vt);
        llvm::Value* b2 = AsV(S2(), vt);
        llvm::Value* r;
        if (sat && part != FLOAT32_TYPE) {
          const bool add = op == OPCODE_VECTOR_ADD;
          llvm::Intrinsic::ID id = add ? (uns ? llvm::Intrinsic::uadd_sat : llvm::Intrinsic::sadd_sat)
                                       : (uns ? llvm::Intrinsic::usub_sat : llvm::Intrinsic::ssub_sat);
          r = b_.CreateBinaryIntrinsic(id, a, b2);
        } else if (part == FLOAT32_TYPE) {
          r = op == OPCODE_VECTOR_ADD ? b_.CreateFAdd(a, b2) : b_.CreateFSub(a, b2);
        } else {
          r = op == OPCODE_VECTOR_ADD ? b_.CreateAdd(a, b2) : b_.CreateSub(a, b2);
        }
        Set(d, ToV(r));
        return true;
      }
      case OPCODE_VECTOR_COMPARE_EQ: case OPCODE_VECTOR_COMPARE_SGT:
      case OPCODE_VECTOR_COMPARE_SGE: case OPCODE_VECTOR_COMPARE_UGT:
      case OPCODE_VECTOR_COMPARE_UGE: {
        auto part = hir::TypeName(i->flags);  // flags = part
        auto* vt = VPart(part);
        if (!vt) return Fail(i, "part type");
        llvm::Value* a = AsV(S1(), vt);
        llvm::Value* b2 = AsV(S2(), vt);
        llvm::Value* r;
        if (part == FLOAT32_TYPE) {
          auto p = op == OPCODE_VECTOR_COMPARE_EQ ? llvm::CmpInst::FCMP_OEQ
                   : op == OPCODE_VECTOR_COMPARE_SGT || op == OPCODE_VECTOR_COMPARE_UGT
                       ? llvm::CmpInst::FCMP_OGT
                       : llvm::CmpInst::FCMP_OGE;
          r = b_.CreateFCmp(p, a, b2);
          r = b_.CreateSExt(r, V4I32());
        } else {
          auto p = op == OPCODE_VECTOR_COMPARE_EQ ? llvm::CmpInst::ICMP_EQ
                   : op == OPCODE_VECTOR_COMPARE_SGT ? llvm::CmpInst::ICMP_SGT
                   : op == OPCODE_VECTOR_COMPARE_SGE ? llvm::CmpInst::ICMP_SGE
                   : op == OPCODE_VECTOR_COMPARE_UGT ? llvm::CmpInst::ICMP_UGT
                                                     : llvm::CmpInst::ICMP_UGE;
          r = b_.CreateSExt(b_.CreateICmp(p, a, b2), vt);
        }
        Set(d, ToV(r));
        return true;
      }
      case OPCODE_VECTOR_SHL: case OPCODE_VECTOR_SHR: case OPCODE_VECTOR_SHA: {
        auto part = hir::TypeName(i->flags);  // flags = part
        auto* vt = VPart(part);
        if (!vt || part == FLOAT32_TYPE) return Fail(i, "part type");
        llvm::Value* a = AsV(S1(), vt);
        llvm::Value* n = b_.CreateAnd(AsV(S2(), vt),
                                      llvm::ConstantInt::get(vt, vt->getScalarSizeInBits() - 1));
        llvm::Value* r = op == OPCODE_VECTOR_SHL ? b_.CreateShl(a, n)
                         : op == OPCODE_VECTOR_SHR ? b_.CreateLShr(a, n)
                                                   : b_.CreateAShr(a, n);
        Set(d, ToV(r));
        return true;
      }
      case OPCODE_VECTOR_MAX: case OPCODE_VECTOR_MIN: {
        auto part = hir::TypeName(i->flags >> 8);  // flags = arithmetic | part << 8
        auto* vt = VPart(part);
        if (!vt || part == FLOAT32_TYPE) return Fail(i, "part type");
        llvm::Value* a = AsV(S1(), vt);
        llvm::Value* b2 = AsV(S2(), vt);
        const bool u = (i->flags & 0xFF) & ARITHMETIC_UNSIGNED;
        llvm::Intrinsic::ID id = op == OPCODE_VECTOR_MAX ? (u ? llvm::Intrinsic::umax : llvm::Intrinsic::smax)
                                                         : (u ? llvm::Intrinsic::umin : llvm::Intrinsic::smin);
        Set(d, ToV(b_.CreateBinaryIntrinsic(id, a, b2)));
        return true;
      }
      case OPCODE_VECTOR_CONVERT_I2F: {
        llvm::Value* a = S1();
        const bool u = i->flags & ARITHMETIC_UNSIGNED;
        Set(d, ToV(u ? b_.CreateUIToFP(a, V4F32()) : b_.CreateSIToFP(a, V4F32())));
        return true;
      }
      case OPCODE_VECTOR_CONVERT_F2I: {
        llvm::Value* a = AsV(S1(), V4F32());
        const bool u = i->flags & ARITHMETIC_UNSIGNED;
        Set(d, b_.CreateIntrinsic(u ? llvm::Intrinsic::fptoui_sat : llvm::Intrinsic::fptosi_sat,
                                  {V4I32(), V4F32()}, {a}));
        return true;
      }
      case OPCODE_SPLAT: {
        llvm::Value* s = S1();
        llvm::Type* st = s->getType();
        unsigned n = 128 / st->getPrimitiveSizeInBits();
        Set(d, ToV(b_.CreateVectorSplat(n, s)));
        return true;
      }
      case OPCODE_EXTRACT: {
        llvm::Type* t = Ty(d->type);
        llvm::Value* v = S1();
        llvm::Value* idx = b_.CreateZExtOrTrunc(S2(), b_.getInt32Ty());
        unsigned bits = t->getPrimitiveSizeInBits();
        if (bits == 8) idx = b_.CreateXor(idx, b_.getInt32(3));
        if (bits == 16) idx = b_.CreateXor(idx, b_.getInt32(1));
        auto* vt = llvm::FixedVectorType::get(t, 128 / bits);
        Set(d, b_.CreateExtractElement(AsV(v, vt), idx));
        return true;
      }
      case OPCODE_INSERT: {
        llvm::Value* v = S1();
        llvm::Value* idx = b_.CreateZExtOrTrunc(S2(), b_.getInt32Ty());
        llvm::Value* x = S3();
        unsigned bits = x->getType()->getPrimitiveSizeInBits();
        if (bits == 8) idx = b_.CreateXor(idx, b_.getInt32(3));
        if (bits == 16) idx = b_.CreateXor(idx, b_.getInt32(1));
        auto* vt = llvm::FixedVectorType::get(x->getType(), 128 / bits);
        Set(d, ToV(b_.CreateInsertElement(AsV(v, vt), x, idx)));
        return true;
      }

      case OPCODE_VECTOR_ROTATE_LEFT: {
        auto* vt = VPart(hir::TypeName(i->flags));  // flags = part
        if (!vt || i->flags == FLOAT32_TYPE) return Fail(i, "part type");
        llvm::Value* a = AsV(S1(), vt);
        llvm::Value* n = b_.CreateAnd(AsV(S2(), vt),
                                      llvm::ConstantInt::get(vt, vt->getScalarSizeInBits() - 1));
        Set(d, ToV(b_.CreateIntrinsic(llvm::Intrinsic::fshl, {vt}, {a, a, n})));
        return true;
      }
      case OPCODE_VECTOR_AVERAGE: {
        auto part = hir::TypeName(i->flags & 0xFF);  // flags = part | arithmetic << 8
        const bool uns = (i->flags >> 8) & ARITHMETIC_UNSIGNED;
        auto* vt = VPart(part);
        if (!vt || part == FLOAT32_TYPE) return Fail(i, "part type");
        const unsigned bits = vt->getScalarSizeInBits();
        auto* wt = llvm::FixedVectorType::get(b_.getIntNTy(bits * 2), vt->getNumElements());
        llvm::Value* a = AsV(S1(), vt);
        llvm::Value* b2 = AsV(S2(), vt);
        llvm::Value* wa = uns ? b_.CreateZExt(a, wt) : b_.CreateSExt(a, wt);
        llvm::Value* wb = uns ? b_.CreateZExt(b2, wt) : b_.CreateSExt(b2, wt);
        llvm::Value* sum = b_.CreateAdd(b_.CreateAdd(wa, wb), llvm::ConstantInt::get(wt, 1));
        Set(d, ToV(b_.CreateTrunc(b_.CreateAShr(sum, llvm::ConstantInt::get(wt, 1)), vt)));
        return true;
      }
      case OPCODE_SWIZZLE: {
        // vpshufd: lane k = source lane (mask >> 2k) & 3 (32-bit elements only).
        if (i->flags != INT32_TYPE && i->flags != FLOAT32_TYPE) return Fail(i, "swizzle type");
        const uint32_t mask = uint32_t(i->src2.offset);
        std::vector<int> lanes;
        for (int k = 0; k < 4; ++k) lanes.push_back(int((mask >> (2 * k)) & 3));
        Set(d, b_.CreateShuffleVector(ToV(S1()), lanes));
        return true;
      }
      case OPCODE_POW2:
      case OPCODE_LOG2: {
        if (d->type != VEC128_TYPE) return Fail(i, "scalar estimate");
        llvm::Value* r = Call(llvm::FunctionType::get(V4F32(), {V4F32()}, false),
                              op == OPCODE_POW2 ? (void*)&xps360_way3_pow2
                                                : (void*)&xps360_way3_log2,
                              {AsV(S1(), V4F32())});
        Set(d, ToV(r));
        return true;
      }
      case OPCODE_LVL:
      case OPCODE_LVR: {
        auto [block, off] = Block(S1());
        if (cvars::ps5_way3_inline_lvx) {
          // XPS360 6u: one aligned 16-byte load + pshufb (the helper's byte
          // loop, same result): host byte h takes guest byte j = h ^ 3 of
          // the shifted vector; t = j + off. lvl: block[t] while t < 16.
          // lvr: block[t - 16] while t >= 16. Else 0 (pshufb index bit 7).
          llvm::Value* mem = b_.CreateAlignedLoad(V16I8(), block, llvm::MaybeAlign(1),
                                                  /*isVolatile=*/true);
          std::vector<llvm::Constant*> js;
          for (int h = 0; h < 16; ++h) js.push_back(b_.getInt8(uint8_t(h ^ 3)));
          llvm::Value* t = b_.CreateAdd(llvm::ConstantVector::get(js),
                                        b_.CreateVectorSplat(16, b_.CreateTrunc(off, b_.getInt8Ty())));
          llvm::Value* sixteen = b_.CreateVectorSplat(16, b_.getInt8(16));
          llvm::Value* zero_idx = b_.CreateVectorSplat(16, b_.getInt8(0x80));
          llvm::Value* mask =
              op == OPCODE_LVL
                  ? b_.CreateSelect(b_.CreateICmpULT(t, sixteen), t, zero_idx)
                  : b_.CreateSelect(b_.CreateICmpUGE(t, sixteen), b_.CreateSub(t, sixteen),
                                    zero_idx);
          Set(d, ToV(b_.CreateIntrinsic(llvm::Intrinsic::x86_ssse3_pshuf_b_128, {}, {mem, mask})));
          return true;
        }
        auto* v2 = llvm::FixedVectorType::get(b_.getInt64Ty(), 2);
        llvm::Value* r = Call(llvm::FunctionType::get(v2, {b_.getPtrTy(), b_.getInt32Ty()}, false),
                              op == OPCODE_LVL ? (void*)&xps360_way3_lvl
                                               : (void*)&xps360_way3_lvr,
                              {block, off});
        Set(d, b_.CreateBitCast(r, V4I32()));
        return true;
      }
      case OPCODE_STVL:
      case OPCODE_STVR: {
        auto [block, off] = Block(S1());
        auto* v2 = llvm::FixedVectorType::get(b_.getInt64Ty(), 2);
        Call(llvm::FunctionType::get(b_.getVoidTy(), {b_.getPtrTy(), b_.getInt32Ty(), v2}, false),
             op == OPCODE_STVL ? (void*)&xps360_way3_stvl : (void*)&xps360_way3_stvr,
             {block, off, b_.CreateBitCast(ToV(S2()), v2)});
        return true;
      }
      case OPCODE_LOAD_MMIO: {
        if (d->type != INT32_TYPE) return Fail(i, "mmio type");
        // Run 84: the range is looked up at run time (a heap pointer baked
        // into cached code crashed the next launch).
        Set(d, Call(llvm::FunctionType::get(b_.getInt32Ty(), {b_.getPtrTy(), b_.getInt32Ty()},
                                            false),
                    (void*)&xps360_way3_load_mmio, {ctx_, b_.getInt32(uint32_t(i->src2.offset))}));
        return true;
      }
      case OPCODE_STORE_MMIO: {
        llvm::Value* v = S3();
        if (!v->getType()->isIntegerTy(32)) return Fail(i, "mmio type");
        Call(llvm::FunctionType::get(b_.getVoidTy(), {b_.getPtrTy(), b_.getInt32Ty(), b_.getInt32Ty()},
                                     false),
             (void*)&xps360_way3_store_mmio, {ctx_, b_.getInt32(uint32_t(i->src2.offset)), v});
        return true;
      }
      case OPCODE_TRAP:
        FlushCr();  // XPS360 6u
        Call(llvm::FunctionType::get(b_.getVoidTy(), {b_.getPtrTy(), b_.getInt32Ty()}, false),
             (void*)&xps360_way3_trap, {ctx_, b_.getInt32(i->flags)});
        return true;
      case OPCODE_TRAP_TRUE: {
        llvm::Value* cond = S1();
        if (!cond->getType()->isIntegerTy(8)) return Fail(i, "trap type");
        If(cond, [&] {
          FlushCr();  // XPS360 6u
          Call(llvm::FunctionType::get(b_.getVoidTy(), {b_.getPtrTy(), b_.getInt32Ty()}, false),
               (void*)&xps360_way3_trap, {ctx_, b_.getInt32(i->flags)});
        });
        return true;
      }
      case OPCODE_LOAD_FP_EXCEPTIONS: {
        // As the JIT: FPU mode, stmxcsr, IE + (ZE OE UE PE) shifted past DE.
        if (mode_ != 1 || b_.GetInsertBlock() != mode_block_) {
          EmitMode(1);
          mode_ = 1;
          mode_block_ = b_.GetInsertBlock();
        }
        auto* st_fty = llvm::FunctionType::get(b_.getInt32Ty(), {}, false);
        llvm::Value* csr =
            b_.CreateCall(st_fty, Abi((const void*)&xps360_way3_stmxcsr, st_fty), {});
        Set(d, b_.CreateOr(b_.CreateAnd(b_.CreateLShr(csr, 1), 0x1E),
                           b_.CreateAnd(csr, FP_EXCEPTION_INVALID)));
        return true;
      }
      case OPCODE_VECTOR_NONE_SET:
        Set(d, Bool(b_.CreateICmpEQ(b_.CreateBitCast(S1(), b_.getInt128Ty()),
                                    llvm::ConstantInt::get(b_.getInt128Ty(), 0))));
        return true;
      case OPCODE_VECTOR_ALL_SET:
        Set(d, Bool(b_.CreateICmpEQ(b_.CreateBitCast(S1(), b_.getInt128Ty()),
                                    llvm::ConstantInt::getAllOnesValue(b_.getInt128Ty()))));
        return true;
      case OPCODE_DID_SATURATE:
        // Edge's JIT doesn't track VSCR[SAT] either.
        Set(d, b_.getInt8(0));
        return true;
      case OPCODE_LOAD_VECTOR_SHL:
      case OPCODE_LOAD_VECTOR_SHR: {
        // lvsl: guest byte j = sh + j; lvsr: 16 - sh + j.
        std::vector<llvm::Constant*> base;
        const unsigned add = op == OPCODE_LOAD_VECTOR_SHR ? 16 : 0;
        for (unsigned k = 0; k < 16; ++k) base.push_back(b_.getInt8(uint8_t(add + (k ^ 3))));
        llvm::Value* sh = b_.CreateVectorSplat(16, b_.CreateAnd(b_.CreateZExtOrTrunc(S1(), b_.getInt8Ty()),
                                                                b_.getInt8(15)));
        llvm::Value* bv = llvm::ConstantVector::get(base);
        Set(d, ToV(op == OPCODE_LOAD_VECTOR_SHL ? b_.CreateAdd(bv, sh) : b_.CreateSub(bv, sh)));
        return true;
      }
      case OPCODE_PERMUTE: {
        llvm::Value* ctl = S1();
        if (i->flags == INT32_TYPE) {
          // Lane k: bits 8k..8k+1 pick the word, bit 8k+2 picks src3.
          llvm::Value* a = ToV(S2());
          llvm::Value* b2 = ToV(S3());
          llvm::Value* r = llvm::UndefValue::get(V4I32());
          for (unsigned k = 0; k < 4; ++k) {
            llvm::Value* sel = b_.CreateLShr(ctl, 8 * k);
            llvm::Value* idx = b_.CreateAnd(sel, 3);
            llvm::Value* which = b_.CreateICmpNE(b_.CreateAnd(sel, 4), b_.getInt32(0));
            llvm::Value* x = b_.CreateSelect(which, b_.CreateExtractElement(b2, idx),
                                             b_.CreateExtractElement(a, idx));
            r = b_.CreateInsertElement(r, x, uint64_t(k));
          }
          Set(d, r);
          return true;
        }
        llvm::Value* idx;
        if (i->flags == INT8_TYPE && tier_ && cvars::ps5_way3_vperm_xor) {
          // XPS360 7d (as Edge's JIT: XMMSwapWordMask): host byte p holds guest
          // byte p ^ 3 in all three vectors, so result host byte p = pair byte
          // (ctl[p] & 31) ^ 3 in host order - no swaps of the data.
          idx = b_.CreateXor(b_.CreateAnd(AsV(ctl, V16I8()), llvm::ConstantInt::get(V16I8(), 31)),
                             llvm::ConstantInt::get(V16I8(), 3));
          Set(d, ToV(PermBytes(idx, AsV(S2(), V16I8()), AsV(S3(), V16I8()))));
          return true;
        }
        if (i->flags == INT8_TYPE) {
          idx = b_.CreateAnd(Guest(ctl, 8), llvm::ConstantInt::get(V16I8(), 31));
        } else if (i->flags == INT16_TYPE) {
          // Halfword c -> bytes 2c, 2c + 1.
          llvm::Value* c = b_.CreateAnd(Guest(ctl, 16), llvm::ConstantInt::get(V8I16(), 15));
          llvm::Value* lo = b_.CreateShl(c, llvm::ConstantInt::get(V8I16(), 1));
          llvm::Value* hi = b_.CreateAdd(lo, llvm::ConstantInt::get(V8I16(), 1));
          idx = b_.CreateBitCast(b_.CreateOr(lo, b_.CreateShl(hi, llvm::ConstantInt::get(V8I16(), 8))),
                                 V16I8());
        } else {
          return Fail(i, "part type");
        }
        llvm::Value* r = PermBytes(idx, Guest(S2(), 8), Guest(S3(), 8));
        Set(d, ToV(Guest(r, 8)));
        return true;
      }
      case OPCODE_PACK: {
        const uint32_t mode = i->flags & PACK_TYPE_MODE;
        if (mode != PACK_TYPE_8_IN_16 && mode != PACK_TYPE_16_IN_32) {
          Set(d, ToV(VecHelper((void*)&xps360_way3_pack, S1(), mode)));
          return true;
        }
        const unsigned in_bits = mode == PACK_TYPE_8_IN_16 ? 16 : 32;
        const unsigned out_bits = in_bits / 2;
        const bool in_uns = IsPackInUnsigned(i->flags);
        const bool out_uns = IsPackOutUnsigned(i->flags);
        const bool sat = IsPackOutSaturate(i->flags);
        // Guest order: src1's elements, then src2's, each narrowed.
        const unsigned n = 128 / in_bits;
        std::vector<int> cat;
        for (unsigned k = 0; k < 2 * n; ++k) cat.push_back(int(k));
        llvm::Value* all = b_.CreateShuffleVector(Guest(S1(), in_bits), Guest(S2(), in_bits), cat);
        if (sat) {
          const int64_t out_max = out_uns ? (int64_t(1) << out_bits) - 1
                                          : (int64_t(1) << (out_bits - 1)) - 1;
          const int64_t out_min = out_uns ? 0 : -(int64_t(1) << (out_bits - 1));
          all = in_uns ? Clamp(all, 0, out_max, false) : Clamp(all, out_min, out_max, true);
        }
        auto* ot = llvm::FixedVectorType::get(b_.getIntNTy(out_bits), 2 * n);
        Set(d, ToV(Guest(b_.CreateTrunc(all, ot), out_bits)));
        return true;
      }
      case OPCODE_UNPACK: {
        const uint32_t mode = i->flags & PACK_TYPE_MODE;
        if (mode != PACK_TYPE_8_IN_16 && mode != PACK_TYPE_16_IN_32) {
          Set(d, ToV(VecHelper((void*)&xps360_way3_unpack, S1(), mode)));
          return true;
        }
        if (IsPackInUnsigned(i->flags) || IsPackOutUnsigned(i->flags)) {
          return Fail(i, "unsigned unpack");
        }
        const unsigned out_bits = mode == PACK_TYPE_8_IN_16 ? 16 : 32;
        const unsigned in_bits = out_bits / 2;
        const unsigned n = 128 / out_bits;
        // "To hi" takes the first half of the guest elements, "to lo" the rest.
        const unsigned first = IsPackToHi(i->flags) ? 0 : n;
        std::vector<int> half;
        for (unsigned k = 0; k < n; ++k) half.push_back(int(first + k));
        llvm::Value* g = Guest(S1(), in_bits);
        llvm::Value* part = b_.CreateShuffleVector(g, half);
        auto* ot = llvm::FixedVectorType::get(b_.getIntNTy(out_bits), n);
        Set(d, ToV(Guest(b_.CreateSExt(part, ot), out_bits)));
        return true;
      }
      case OPCODE_MEMSET: {
        b_.CreateMemSet(Addr(S1()), b_.CreateZExtOrTrunc(S2(), b_.getInt8Ty()), S3(),
                        llvm::MaybeAlign(1), /*isVolatile=*/!!tier_);
        return true;
      }
      case OPCODE_DENORMAL_QUIRK: {
        // (any operand denormal) && (all operands finite), as Edge.
        llvm::Value* any_denormal = b_.getFalse();
        llvm::Value* all_finite = b_.getTrue();
        for (llvm::Value* x : {S1(), S2(), S3()}) {
          llvm::Value* bits = b_.CreateAnd(b_.CreateBitCast(x, b_.getInt64Ty()),
                                           b_.getInt64(~(uint64_t(1) << 63)));
          any_denormal = b_.CreateOr(any_denormal,
                                     b_.CreateICmpULT(b_.CreateSub(bits, b_.getInt64(1)),
                                                      b_.getInt64(0x000FFFFFFFFFFFFFull)));
          all_finite = b_.CreateAnd(all_finite,
                                    b_.CreateICmpULT(bits, b_.getInt64(0x7FF0000000000000ull)));
        }
        Set(d, Bool(b_.CreateAnd(any_denormal, all_finite)));
        return true;
      }
      case OPCODE_CLEAR_FP_EXCEPTIONS: {
        // Reloading the stored FPU mxcsr is the clear (and FPU mode).
        using namespace xe::cpu::backend::x64;
        const uint64_t back = uint64_t(-int64_t(sizeof(X64BackendContext)));
        llvm::Value* flags_ptr = CtxPtr(back + offsetof(X64BackendContext, flags));
        b_.CreateStore(b_.CreateAnd(b_.CreateLoad(b_.getInt32Ty(), flags_ptr),
                                    ~(1u << kX64BackendMXCSRModeBit)),
                       flags_ptr);
        LoadCsr(CtxPtr(back + offsetof(X64BackendContext, mxcsr_fpu)));
        mode_ = 1;
        mode_block_ = b_.GetInsertBlock();
        return true;
      }
      case OPCODE_SET_ROUNDING_MODE: {
        using namespace xe::cpu::backend::x64;
        const uint64_t back = uint64_t(-int64_t(sizeof(X64BackendContext)));
        llvm::Value* v = b_.CreateAnd(b_.CreateZExtOrTrunc(S1(), b_.getInt32Ty()), 7);
        llvm::Value* table = Abi((const void*)&mxcsr_table[0], nullptr);
        llvm::Value* csr = b_.CreateLoad(b_.getInt32Ty(),
                                         b_.CreateGEP(b_.getInt32Ty(), table, v));
        llvm::Value* flags_ptr = CtxPtr(back + offsetof(X64BackendContext, flags));
        llvm::Value* f = b_.CreateLoad(b_.getInt32Ty(), flags_ptr);
        llvm::Value* non_ieee = b_.CreateICmpNE(b_.CreateAnd(v, 4), b_.getInt32(0));
        f = b_.CreateSelect(non_ieee, b_.CreateOr(f, 1u << kX64BackendNonIEEEMode),
                            b_.CreateAnd(f, ~(1u << kX64BackendNonIEEEMode)));
        f = b_.CreateAnd(f, ~(1u << kX64BackendMXCSRModeBit));  // FPU mode
        b_.CreateStore(f, flags_ptr);
        llvm::Value* csr_ptr = CtxPtr(back + offsetof(X64BackendContext, mxcsr_fpu));
        b_.CreateStore(csr, csr_ptr);
        LoadCsr(csr_ptr);
        mode_ = 1;
        mode_block_ = b_.GetInsertBlock();
        return true;
      }
      case OPCODE_SET_NJM: {
        using namespace xe::cpu::backend::x64;
        const uint64_t back = uint64_t(-int64_t(sizeof(X64BackendContext)));
        llvm::Value* on = b_.CreateICmpNE(b_.CreateZExtOrTrunc(S1(), b_.getInt8Ty()), b_.getInt8(0));
        llvm::Value* flags_ptr = CtxPtr(back + offsetof(X64BackendContext, flags));
        llvm::Value* f = b_.CreateLoad(b_.getInt32Ty(), flags_ptr);
        f = b_.CreateSelect(on, b_.CreateOr(f, 1u << kX64BackendNJMOn),
                            b_.CreateAnd(f, ~(1u << kX64BackendNJMOn)));
        f = b_.CreateAnd(b_.CreateOr(f, 1u << kX64BackendMXCSRModeBit),
                         ~(1u << kX64BackendMXCSRDazBit));  // VMX mode
        b_.CreateStore(f, flags_ptr);
        llvm::Value* csr_ptr = CtxPtr(back + offsetof(X64BackendContext, mxcsr_vmx));
        b_.CreateStore(b_.CreateSelect(on, b_.getInt32(DEFAULT_VMX_MXCSR), b_.getInt32(_MM_MASK_MASK)),
                       csr_ptr);
        LoadCsr(csr_ptr);
        mode_ = 2;
        mode_block_ = b_.GetInsertBlock();
        return true;
      }

      default:
        return Fail(i, "not lowered by the prototype");
    }
  }

  llvm::AllocaInst* Local(const hir::Value* slot) {
    auto it = locals_.find(slot);
    if (it != locals_.end()) return it->second;
    llvm::IRBuilder<> eb(&fn_->getEntryBlock(), fn_->getEntryBlock().begin());
    auto* a = eb.CreateAlloca(Ty(slot->type));
    locals_[slot] = a;
    return a;
  }

  llvm::LLVMContext& c_;
  llvm::Module& m_;
  llvm::IRBuilder<> b_;
  llvm::Function* fn_ = nullptr;
  llvm::Value* ctx_ = nullptr;
  llvm::Value* base_ = nullptr;
  std::unordered_map<const hir::Value*, llvm::Value*> vals_;
  std::unordered_map<const hir::Value*, llvm::AllocaInst*> locals_;
  std::unordered_map<const hir::Block*, llvm::BasicBlock*> blocks_;
  std::string error_;
  bool abi_unknown_ = false;  // 5p: a helper address without a w3abi name
  bool tier_ = false;  // W1/W2: Edge lane order, table calls, real preempt
  bool uses_fp_ = false;
  bool strict_ = false;
  bool tail_ = false;
  llvm::Value* ret_ = nullptr;  // tier: guest return address we were called with
  llvm::Value* force_ret_ = nullptr;  // XPS360 6u: TierCall's return address override
  bool cr_local_ = false;  // XPS360 6u
  std::unordered_map<uint64_t, llvm::AllocaInst*> cr_locals_;
  std::vector<uint64_t> cr_order_;
  uint32_t self_ = 0;           // 5d: the guest address being lowered
  uint32_t call_ret_ = 0;       // the last SET_RETURN_ADDRESS (cia + 4 of a bl)
  int mode_ = 0;
  llvm::BasicBlock* mode_block_ = nullptr;
};

//=============================================================================
// Capture: Edge translates the function; the tap lowers its HIR
//=============================================================================
thread_local Lowering* t_lowering = nullptr;
thread_local llvm::Function* t_lowered = nullptr;
thread_local std::string t_name;

bool Tap(GuestFunction* function, hir::HIRBuilder* builder) {
  t_lowered = t_lowering->Lower(function, builder, t_name);
  return t_lowered != nullptr;
}

//=============================================================================
// The battle
//=============================================================================
constexpr int kMaxBattle = 32;
struct Fighter {
  uint32_t address = 0;
  NativeFunc* c = nullptr;  // way 3
  std::atomic<uint64_t> b_cycles{0}, b_calls{0}, c_cycles{0}, c_calls{0};
};
Fighter g_fighters[kMaxBattle];
std::atomic<bool> g_phase_c{false};

}  // namespace

// gta4_battle.cpp: every test function's sub_X lands here.
extern "C" void xps360_battle_dispatch(int idx, GuestCtx* ctx, uint8_t* base,
                                       NativeFunc* b) {
  Fighter& f = g_fighters[idx];
  NativeFunc* c = f.c;
  const bool use_c = c && g_phase_c.load(std::memory_order_relaxed);
  const uint64_t t0 = __builtin_ia32_rdtsc();
  (use_c ? c : b)(ctx, base);
  const uint64_t dt = __builtin_ia32_rdtsc() - t0;
  if (use_c) {
    f.c_cycles.fetch_add(dt, std::memory_order_relaxed);
    f.c_calls.fetch_add(1, std::memory_order_relaxed);
  } else {
    f.b_cycles.fetch_add(dt, std::memory_order_relaxed);
    f.b_calls.fetch_add(1, std::memory_order_relaxed);
  }
}

// The test functions (gta4_battle.cpp's order).
extern "C" const uint32_t xps360_battle_addresses[];
extern "C" const int xps360_battle_count;

namespace {
void BattleMain(xe::cpu::Processor* processor);
void* BattleThread(void* arg) {
  BattleMain(static_cast<xe::cpu::Processor*>(arg));
  return nullptr;
}
}  // namespace

// LLVM's code generator recurses deeply with big frames: run 40 compiled on a
// default-stack thread and corrupted its own data (crash in the post-RA
// scheduler). Compiles get a 16 MiB stack.
void XPS360StartBattle(xe::cpu::Processor* processor) {
  pthread_attr_t attr;
  pthread_attr_init(&attr);
  pthread_attr_setstacksize(&attr, 16u << 20);
  pthread_t thread;
  if (pthread_create(&thread, &attr, &BattleThread, processor) != 0) {
    XELOGE("BATTLE: could not start the compile thread");
  } else {
    pthread_detach(thread);
  }
  pthread_attr_destroy(&attr);
}

namespace {
void BattleMain(xe::cpu::Processor* processor) {
  {
    sleep(20);  // let the game reach gameplay first
    XELOGI("BATTLE: way 3 compiling {} functions on the PS5", xps360_battle_count);
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    // Run 40/40b: LLVM crashed in the post-RA scheduler it runs for the
    // detected Zen model (garbage memoperand while compiling bigger
    // functions). The generic x86-64-v3 level is the same instruction set the
    // PS5 has (AVX2, FMA, BMI2, MOVBE) without that pass.
    auto jtmb = llvm::orc::JITTargetMachineBuilder::detectHost();
    if (!jtmb) {
      XELOGE("BATTLE: host detection failed: {}", ErrText(jtmb.takeError()));
      return;
    }
    jtmb->setCPU("x86-64-v3");
    // Round 3: the same optimizer B had (clang -O2): LLVM's standard O2 IR
    // pipeline runs on each function before code generation. Rounds 1-2 only
    // ran the code generator (LLJIT runs no IR optimization by itself).
    auto opt_tm = jtmb->createTargetMachine();
    if (!opt_tm) {
      XELOGE("BATTLE: no target machine: {}", ErrText(opt_tm.takeError()));
      return;
    }
    std::unique_ptr<llvm::TargetMachine> tm = std::move(*opt_tm);
    XELOGI("BATTLE: LLVM target {} cpu x86-64-v3", jtmb->getTargetTriple().str());
    auto jit_or =
        llvm::orc::LLJITBuilder()
            .setJITTargetMachineBuilder(std::move(*jtmb))
            .setLinkProcessSymbolsByDefault(false)
            .setProcessSymbolsJITDylibSetup(
                [](llvm::orc::LLJIT& j) -> llvm::Expected<llvm::orc::JITDylibSP> {
                  return &j.getExecutionSession().createBareJITDylib("<Process Symbols>");
                })
            .setPlatformSetUp(llvm::orc::setUpInactivePlatform)
            // Run 43: no EH-frame registration (the PS5's __register_frame
            // faulted in JITLink finalize); way-3 code is never unwound.
            .setObjectLinkingLayerCreator(
                [](llvm::orc::ExecutionSession& es, const llvm::Triple&)
                    -> llvm::Expected<std::unique_ptr<llvm::orc::ObjectLayer>> {
                  return std::make_unique<llvm::orc::ObjectLinkingLayer>(es);
                })
            .create();
    if (!jit_or) {
      XELOGE("BATTLE: LLJIT failed: {}", ErrText(jit_or.takeError()));
      return;
    }
    auto jit = std::move(*jit_or);
    auto* frontend = static_cast<xe::cpu::ppc::PPCFrontend*>(processor->frontend());
    std::vector<int> compiled;
    const auto t0 = std::chrono::steady_clock::now();
    const auto t1 = t0;
    // One function at a time, each its own module, so a failure names it.
    for (int k = 0; k < xps360_battle_count && k < kMaxBattle; ++k) {
      const uint32_t address = xps360_battle_addresses[k];
      g_fighters[k].address = address;
      xe::cpu::Function* real = processor->LookupFunction(address);
      if (!real) {
        XELOGW("BATTLE: {:08X} not found", address);
        continue;
      }
      auto context = std::make_unique<llvm::LLVMContext>();
      auto module = std::make_unique<llvm::Module>(fmt::format("way3_{:08X}", address), *context);
      Lowering lowering(*context, *module);
      // A private copy for Edge's front end; the real function keeps its door.
      xe::cpu::backend::x64::X64Function copy(real->module(), address);
      copy.set_end_address(real->end_address());
      t_lowering = &lowering;
      t_name = fmt::format("way3_{:08X}", address);
      xps360_hir_tap = &Tap;
      const bool ok = frontend->DefineFunction(&copy, 0);
      xps360_hir_tap = nullptr;
      if (!ok || !t_lowered) {
        XELOGW("BATTLE: {:08X} sits out: {}", address,
               lowering.error().empty() ? "front end failed" : lowering.error());
        continue;
      }
      std::string verify;
      llvm::raw_string_ostream vos(verify);
      if (llvm::verifyModule(*module, &vos)) {
        XELOGE("BATTLE: {:08X} bad IR: {}", address, vos.str().substr(0, 400));
        continue;
      }
      XELOGI("BATTLE: compiling {:08X} with LLVM on the PS5", address);
      xe::FlushLog();
      const auto c0 = std::chrono::steady_clock::now();
      {
        module->setDataLayout(tm->createDataLayout());
        module->setTargetTriple(tm->getTargetTriple().str());
        llvm::LoopAnalysisManager lam;
        llvm::FunctionAnalysisManager fam;
        llvm::CGSCCAnalysisManager cgam;
        llvm::ModuleAnalysisManager mam;
        llvm::PassBuilder pb(tm.get());
        pb.registerModuleAnalyses(mam);
        pb.registerCGSCCAnalyses(cgam);
        pb.registerFunctionAnalyses(fam);
        pb.registerLoopAnalyses(lam);
        pb.crossRegisterProxies(lam, fam, cgam, mam);
        llvm::ModulePassManager mpm =
            pb.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O2);
        mpm.run(*module, mam);
      }
      if (auto err = jit->addIRModule(
              llvm::orc::ThreadSafeModule(std::move(module), std::move(context)))) {
        XELOGE("BATTLE: {:08X} addIRModule failed: {}", address, ErrText(std::move(err)));
        continue;
      }
      auto sym = jit->lookup(fmt::format("way3_{:08X}", address));
      if (!sym) {
        XELOGE("BATTLE: {:08X} compile failed: {}", address, ErrText(sym.takeError()));
        continue;
      }
      g_fighters[k].c = sym->toPtr<NativeFunc*>();
      compiled.push_back(k);
      XELOGI("BATTLE: {:08X} compiled in {:.1f} ms", address,
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count());
    }
    const auto t2 = std::chrono::steady_clock::now();
    XELOGI("BATTLE: {} of {} functions in the ring (HIR->IR {:.0f} ms, LLVM "
           "compile on the PS5 {:.0f} ms). B and C swap every 5 s.",
           compiled.size(), xps360_battle_count,
           std::chrono::duration<double, std::milli>(t1 - t0).count(),
           std::chrono::duration<double, std::milli>(t2 - t1).count());
    jit.release();  // the code stays for the session
    for (uint64_t round = 1;; ++round) {
      sleep(5);
      g_phase_c.store(round & 1, std::memory_order_relaxed);
      if (round % 6) continue;  // score every 30 s
      uint64_t tb = 0, tc = 0;
      std::string line;
      for (int k : compiled) {
        Fighter& f = g_fighters[k];
        const uint64_t bc = f.b_calls.load(), cc = f.c_calls.load();
        if (!bc || !cc) continue;
        const double b = double(f.b_cycles.load()) / bc;
        const double c = double(f.c_cycles.load()) / cc;
        tb += uint64_t(b);
        tc += uint64_t(c);
        line += fmt::format(" {:08X} B {:.0f} C {:.0f} ({:+.0f}%)", f.address, b, c,
                            (c - b) * 100.0 / b);
      }
      XELOGI("BATTLE score (cycles per call, C vs B):{}", line);
      if (tb) {
        XELOGI("BATTLE total: B {} C {} -> {} by {:.1f}%", tb, tc,
               tc < tb ? "WAY 3 (C) wins" : "WAY 2-style (B) wins",
               std::abs(double(tc) - double(tb)) * 100.0 / double(tb));
      }
    }
  }
}
}  // namespace

//=============================================================================
// Way-3 tier (W1/W2): every function the JIT defines is queued; background
// workers compile it with LLVM on the PS5 (HIR -> IR -> O2 -> x86) and swap it
// in: a plain door goes into the code cache for the function (new and indirect
// callers), and the JIT version's entry is patched to jump there (callers that
// already call the JIT code directly).
// 5b (manifest stage 2 + playbook P4, app_ps5/xps360_aot.h): the same threads
// also take AOT items - the manifest's functions and the pack's - hot first,
// paced by the AOT thread (xps360_precompile.cc); compiled code is kept in a
// persistent pack per XEX + build + LLVM key, so a later launch links it
// instead of compiling. The JIT stays the instant starter and the fallback.
//=============================================================================
extern "C" int32_t sceKernelAvailableFlexibleMemorySize(size_t* available);
void XPS360StallDump(const char* why);  // 5j: profiler_ps5.cc
namespace way3tier {
std::mutex g_queue_lock;
std::condition_variable g_queue_cv;
std::deque<uint32_t> g_queue;
std::atomic<uint64_t> g_queued{0}, g_compiled{0}, g_failed{0}, g_patched{0};
std::atomic<uint64_t> g_compile_us{0};
std::mutex g_reasons_lock;
std::map<std::string, uint64_t> g_reasons;
xe::cpu::Processor* g_processor = nullptr;
std::unique_ptr<llvm::orc::LLJIT> g_jit;
// Run 42: one TargetMachine shared by 3 workers crashed in the optimizer (its
// subtarget cache isn't thread-safe). Each worker makes its own.
std::unique_ptr<llvm::orc::JITTargetMachineBuilder> g_jtmb;
thread_local std::unique_ptr<llvm::TargetMachine> t_tm;
std::mutex g_jit_lock;
// XPS360 5j: who holds g_jit_lock, since when (TSC) and doing what - for the
// stall dump (profiler_ps5.cc XPS360StallDump).
std::atomic<uintptr_t> g_jit_holder{0};
std::atomic<uint64_t> g_jit_since{0};
std::atomic<uint32_t> g_jit_phase{0};
struct JitLockGuard {
  explicit JitLockGuard(uint32_t phase) {
    g_jit_lock.lock();
    g_jit_since.store(__builtin_ia32_rdtsc(), std::memory_order_relaxed);
    g_jit_phase.store(phase, std::memory_order_relaxed);
    g_jit_holder.store(uintptr_t(pthread_self()), std::memory_order_relaxed);
  }
  ~JitLockGuard() {
    g_jit_holder.store(0, std::memory_order_relaxed);
    g_jit_lock.unlock();
  }
};

// Run 85: way 3 never takes import thunks (extern) or builtins: Edge runs
// those through the kernel; translated, a thunk called itself forever.
bool Translatable(const xe::cpu::Function* f) {
  return f && f->is_guest() && f->behavior() != xe::cpu::Function::Behavior::kExtern &&
         f->behavior() != xe::cpu::Function::Behavior::kBuiltin;
}
// Run 84: functions the sampling profiler sees running on the JIT go to the
// front, so the first launch makes what the game actually runs native first.
std::deque<uint32_t> g_hot;
std::unordered_map<uint32_t, bool> g_hot_seen;
std::atomic<uint64_t> g_hot_count{0};

// 5b: AOT items (manifest + pack) by class: hot, in the pack, to compile.
// Guarded by g_queue_lock, as the lazy queues.
std::deque<xps360_aot::Item> g_aot[xps360_aot::kClasses];
std::atomic<uint64_t> g_aot_queued[xps360_aot::kClasses], g_aot_done[xps360_aot::kClasses];
std::atomic<uint64_t> g_aot_loaded{0}, g_aot_compiled{0}, g_aot_already{0}, g_aot_failed{0};
// 5c: AOT hot items not taken yet (g_queue_lock). A function the JIT defines
// while it is in here is one the game runs right now: it goes to the FRONT of
// the lazy queue (OnDefined), not the back behind 30k others.
std::unordered_set<uint32_t> g_aot_hot_pending;
std::atomic<uint64_t> g_aot_hot_promoted{0};
// 5b: compile threads by slot. Slots below g_base_workers (ps5_way3_workers)
// always run and always take the lazy queues (as before 5b); the AOT thread's
// budget (g_allowed) says which slots may take AOT items, and starts or lets
// go the extra slots (16 MiB stacks: started only when memory allows, gone
// after 10 s idle).
constexpr int kMaxWorkers = 16;
std::atomic<bool> g_slot_alive[kMaxWorkers];
// XPS360 5j: what each compile thread is doing (stall dump).
struct WorkerState {
  std::atomic<uint32_t> phase{0}, address{0};
  std::atomic<uint64_t> since{0};
};
WorkerState g_wstate[kMaxWorkers];
thread_local int t_slot = -1;
enum : uint32_t {
  kPhIdle = 1, kPhItem, kPhBatch, kPhLookup, kPhPack, kPhFrontEnd, kPhOptimize, kPhEmit,
  kPhPackAppend, kPhLinkWait, kPhLinkAdd, kPhLinkLookup, kPhPlaceDoor, kPhPatchEntry,
  kPhReady, kPhCount
};
const char* const kPhaseNames[kPhCount] = {
    "-", "idle (queue wait)", "AOT item", "lazy batch", "symbol lookup", "pack load",
    "front end (HIR)", "LLVM optimize", "LLVM emit", "pack append", "JIT lock wait",
    "JITLink add", "JITLink lookup", "door placed (code cache)", "JIT entry patch",
    "publish (JIT lock)"};
inline void Phase(uint32_t phase, uint32_t address = 0) {
  if (t_slot < 0) return;
  WorkerState& w = g_wstate[t_slot];
  w.phase.store(phase, std::memory_order_relaxed);
  if (address) w.address.store(address, std::memory_order_relaxed);
  w.since.store(__builtin_ia32_rdtsc(), std::memory_order_relaxed);
}
std::atomic<int> g_alive{0};
int g_base_workers = 2;
std::atomic<int> g_allowed{2};
std::atomic<bool> g_pause_lazy{false};
// 5b: the cache question. 0 = the pack isn't open yet (the game's XEX is being
// hashed): workers hold the lazy queue so a function in the pack is linked,
// not compiled again. Answered by Way3CacheDecided, or 3 s after the first
// function the JIT defined (no identity came).
std::atomic<int> g_cache_state{1};
std::atomic<int64_t> g_first_define_ms{0};
int64_t SteadyMs() {
  return int64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::steady_clock::now().time_since_epoch())
                     .count());
}
bool CacheDecided() {
  if (g_cache_state.load(std::memory_order_acquire)) return true;
  const int64_t first = g_first_define_ms.load(std::memory_order_relaxed);
  if (first && SteadyMs() - first > 3000) {
    g_cache_state.store(1, std::memory_order_release);
    return true;
  }
  return false;
}

// --- XPS360 cpn: first-launch native share (all OFF by default) -------------
// Queues (g_queue_lock): frontier = called from native code while on the JIT
// (as hot as g_hot, found without the profiler); up = fast copies (tier0)
// waiting for their full compile; spec = made ahead by the 6c read-ahead /
// bulk, never called yet as far as way 3 knows (lowest).
std::deque<uint32_t> g_cpn_frontier, g_cpn_up, g_cpn_spec;
std::unordered_set<uint32_t> g_cpn_spec_seen;
// Set by the pacer (Way3CpnPace): background-only work (spec, tier-up) may
// run now; extra slots asked for by the cpn boost.
std::atomic<bool> g_cpn_bg_ok{true};
std::atomic<int> g_cpn_boost{0};
std::atomic<bool> g_cpn_spec_stopped{false};  // memory: no more spec this launch
std::atomic<uint64_t> g_cpn_frontier_sent{0}, g_cpn_spec_queued{0}, g_cpn_spec_done{0},
    g_cpn_t0_made{0}, g_cpn_up_done{0}, g_cpn_up_failed{0};
// Fast copies in the table now (address set, g_cpn_lock).
std::mutex g_cpn_lock;
std::unordered_set<uint32_t> g_cpn_t0;
bool CpnIsT0(uint32_t address) {
  std::lock_guard<std::mutex> lock(g_cpn_lock);
  return g_cpn_t0.count(address) != 0;
}
// Meter (ps5_cpn_meter): first evidence of use per function (define = its
// first call on the JIT, frontier, hot sample) -> ms until it went native.
struct CpnFirst {
  uint32_t ms;
  uint8_t source;  // 0 define, 1 frontier, 2 hot sample, 3 spec (made ahead)
};
std::unordered_map<uint32_t, CpnFirst> g_cpn_first;  // g_queue_lock
std::mutex g_cpn_meter_lock;
std::vector<uint32_t> g_cpn_ttn_all, g_cpn_ttn_win;   // ms, g_cpn_meter_lock
uint64_t g_cpn_ttn_src[4] = {}, g_cpn_ttn_src_ms[4] = {};
const int64_t g_cpn_t_start = SteadyMs();
std::atomic<uint64_t> g_cpn_front_us{0}, g_cpn_opt_us{0}, g_cpn_emit_us{0}, g_cpn_link_us{0},
    g_cpn_compiles{0};
// JIT-sampled functions the profiler reports (XPS360Way3Hot), this window.
std::atomic<uint64_t> g_cpn_s_all{0}, g_cpn_s_native{0}, g_cpn_s_waiting{0}, g_cpn_s_new{0};
inline uint32_t CpnNowMs() { return uint32_t(SteadyMs() - g_cpn_t_start); }
// g_queue_lock held.
inline void CpnNoteFirstLocked(uint32_t address, uint8_t source) {
  if (!cvars::ps5_cpn_meter) return;
  auto it = g_cpn_first.find(address);
  if (it == g_cpn_first.end()) {
    g_cpn_first.emplace(address, CpnFirst{CpnNowMs(), source});
  } else if (it->second.source == 3 && source != 3) {
    it->second = CpnFirst{CpnNowMs(), source};  // made ahead, now really used
  }
}
// A function went native (worker thread).
void CpnPublished(uint32_t address) {
  if (!cvars::ps5_cpn_meter) return;
  CpnFirst f{0, 255};
  {
    std::lock_guard<std::mutex> lock(g_queue_lock);
    auto it = g_cpn_first.find(address);
    if (it == g_cpn_first.end()) return;
    f = it->second;
    g_cpn_first.erase(it);
  }
  if (f.source == 3) return;  // never seen used: no time-to-native
  const uint32_t now = CpnNowMs();
  const uint32_t d = now > f.ms ? now - f.ms : 0;
  std::lock_guard<std::mutex> lock(g_cpn_meter_lock);
  if (g_cpn_ttn_all.size() < 400000) g_cpn_ttn_all.push_back(d);
  if (g_cpn_ttn_win.size() < 100000) g_cpn_ttn_win.push_back(d);
  ++g_cpn_ttn_src[f.source & 3];
  g_cpn_ttn_src_ms[f.source & 3] += d;
}
// Frontier send (source 1) - also used by the meter's sample path (2).
void CpnSend(uint32_t address, int source) {
  if (!g_jit) return;
  {
    std::lock_guard<std::mutex> lock(g_queue_lock);
    if (g_hot_seen[address]) return;
    g_hot_seen[address] = true;
    g_cpn_frontier.push_back(address);
    CpnNoteFirstLocked(address, uint8_t(source));
  }
  g_cpn_frontier_sent.fetch_add(1, std::memory_order_relaxed);
  g_queue_cv.notify_one();
}
// Waiting live work (hot + frontier + lazy); g_queue_lock held.
inline size_t CpnLiveLocked() { return g_hot.size() + g_cpn_frontier.size() + g_queue.size(); }

void OnDefined(xe::cpu::GuestFunction* function) {
  if (!Translatable(function)) return;
  if (!g_first_define_ms.load(std::memory_order_relaxed)) {
    int64_t expected = 0;
    g_first_define_ms.compare_exchange_strong(expected, SteadyMs());
  }
  {
    std::lock_guard<std::mutex> lock(g_queue_lock);
    CpnNoteFirstLocked(function->address(), 0);  // XPS360 cpn meter
    // 5c: a manifest-hot function the game runs now jumps the lazy queue.
    if (!g_aot_hot_pending.empty() && g_aot_hot_pending.count(function->address())) {
      g_queue.push_front(function->address());
      g_aot_hot_promoted.fetch_add(1, std::memory_order_relaxed);
    } else {
      g_queue.push_back(function->address());
    }
  }
  g_queued.fetch_add(1, std::memory_order_relaxed);
  g_queue_cv.notify_one();
}

// The JIT calls a guest function with membase in rdi and ctx in rsi, and
// expects both back. Run 55: tier functions take exactly those registers and
// are preserve_most, so the door is a plain jump (no host stack per hop; the
// old call-door grew the stack on every JIT <-> way-3 tail-call loop).
size_t g_last_door_size = 0;
bool PlaceDoor(xe::cpu::GuestFunction* function, NativeFunc* fn, void*& door_out) {
  auto* backend =
      static_cast<xe::cpu::backend::x64::X64Backend*>(g_processor->backend());
  uint8_t code[96];
  size_t n = 0;
  auto put = [&](std::initializer_list<uint8_t> bytes) {
    for (uint8_t b : bytes) code[n++] = b;
  };
  auto imm64 = [&](uint64_t v) {
    std::memcpy(code + n, &v, 8);
    n += 8;
  };
  const uint32_t pending_off = uint32_t(offsetof(GuestCtx, way3_pending));
  put({0x56, 0x57, 0x48, 0x83, 0xEC, 0x08});  // push rsi; push rdi; sub rsp,8
  put({0x48, 0xB8});                          // mov rax, fn
  imm64(uint64_t(fn));
  // XPS360 7d: edx = the target (the native function checks it at entry).
  const uint32_t self = function->address();
  put({0xBA});                                // mov edx, imm32
  std::memcpy(code + n, &self, 4);
  n += 4;
  put({0xFF, 0xD0});                          // call rax
  put({0x48, 0x83, 0xC4, 0x08, 0x5F, 0x5E});  // add rsp,8; pop rdi; pop rsi
  put({0x83, 0xBE});                          // cmp dword [rsi + pending_off], 0
  std::memcpy(code + n, &pending_off, 4);
  n += 4;
  put({0x00});
  put({0x75, 0x01});                          // jne +1
  put({0xC3});                                // ret
  // pending: rax = JIT entry of the target, then jmp there in our place.
  put({0x56, 0x57, 0x48, 0x83, 0xEC, 0x08});  // push rsi; push rdi; sub rsp,8
  put({0x48, 0x89, 0xF7});                    // mov rdi, rsi (ctx)
  put({0x48, 0xB8});                          // mov rax, xps360_way3_pending_entry
  imm64(uint64_t(&xps360_way3_pending_entry));
  put({0xFF, 0xD0});                          // call rax
  put({0x48, 0x83, 0xC4, 0x08, 0x5F, 0x5E});  // add rsp,8; pop rdi; pop rsi
  put({0x48, 0x85, 0xC0, 0x75, 0x01, 0xC3});  // test rax,rax; jne +1; ret
  const uint32_t ret_off = uint32_t(offsetof(GuestCtx, way3_pending_ret));
  put({0x8B, 0x8E});                          // mov ecx, [rsi + ret_off]
  std::memcpy(code + n, &ret_off, 4);
  n += 4;
  put({0xFF, 0xE0});                          // jmp rax
  xe::cpu::backend::EmitFunctionInfo info = {};
  info.code_size.prolog = 6;
  info.code_size.body = n - 6;
  info.code_size.total = n;
  info.prolog_stack_alloc_offset = 6;
  info.stack_size = 24;
  void* exec = nullptr;
  void* write = nullptr;
  backend->code_cache()->PlaceGuestCode(function->address(), code, info, function,
                                        exec, write);
  door_out = exec;
  g_last_door_size = n;
  return exec != nullptr;
}

// jmp rel32 to the door over the JIT entry, as one aligned 8-byte write.
bool PatchEntry(xe::cpu::backend::x64::X64Function* jit_fn, void* door) {
  uint8_t* entry = jit_fn->machine_code();
  if (!entry || (uintptr_t(entry) & 7)) return false;
  const int64_t rel = int64_t(uintptr_t(door)) - int64_t(uintptr_t(entry) + 5);
  if (rel < INT32_MIN || rel > INT32_MAX) return false;
  uint8_t bytes[8];
  std::memcpy(bytes, entry, 8);
  bytes[0] = 0xE9;
  const int32_t rel32 = int32_t(rel);
  std::memcpy(bytes + 1, &rel32, 4);
  auto* backend =
      static_cast<xe::cpu::backend::x64::X64Backend*>(g_processor->backend());
  return backend->code_cache()->PatchCode(entry, bytes, 8);
}

// 5b: a function's way-3 code goes in once: a door + the JIT entry patched
// (lazy and AOT paths), or the door as the function's code (DefineNative).
// Native code can now exist before the JIT defines the function (AOT), so the
// lazy path attaches code it finds ready instead of skipping it; and an entry
// that already is a door is never patched (a jump to itself).
std::mutex g_attach_lock;
std::unordered_set<uint32_t> g_attached;
bool MarkAttached(uint32_t address) {
  std::lock_guard<std::mutex> lock(g_attach_lock);
  return g_attached.insert(address).second;
}
bool IsAttached(uint32_t address) {
  std::lock_guard<std::mutex> lock(g_attach_lock);
  return g_attached.count(address) != 0;
}

// 5d (console runs aotfix1 + aotfix2): native code made ahead for a function
// the JIT has not defined yet is PARKED here, not published in g_pages (the
// table every way-3 caller jumps through). Before 5d, LinkObject published
// AOT code at once, so way-3 callers entered it before the processor had the
// real function - and the AOT path never asked what that function was (an
// import thunk compiled from a kDefault copy = a function that calls itself).
// Now parked code is published only by DefineNative (the first call) or the
// lazy tier (CompileBatch), both after Translatable() said yes for the real
// function; and AOT patches in only functions the JIT already defined.
std::atomic<NativeFunc**> g_parked[kPages];
std::atomic<uint64_t> g_parked_count{0}, g_published_late{0}, g_aot_extern{0};
NativeFunc* LookupParked(uint32_t address) {
  const uint32_t off = address - kBase;
  if (off >= 0x10000000u || (address & 3)) return nullptr;
  NativeFunc** page = g_parked[off >> 16].load(std::memory_order_acquire);
  return page ? page[(off & 0xFFFF) >> 2] : nullptr;
}
void StoreParked(uint32_t address, NativeFunc* fn) {
  const uint32_t off = address - kBase;
  if (off >= 0x10000000u || (address & 3)) return;
  NativeFunc** page = g_parked[off >> 16].load(std::memory_order_acquire);
  if (!page) {
    page = static_cast<NativeFunc**>(std::calloc(16384, sizeof(NativeFunc*)));
    NativeFunc** expected = nullptr;
    if (!g_parked[off >> 16].compare_exchange_strong(expected, page)) {
      std::free(page);
      page = expected;
    }
  }
  page[(off & 0xFFFF) >> 2] = fn;
}
// Native code for |address|, published or parked. |publish|: the caller knows
// the real function is translatable (DefineNative, the lazy tier, or the AOT
// pass for a function the JIT defined), so parked code goes into g_pages now.
NativeFunc* Ready(uint32_t address, bool publish) {
  // XPS360 eh1 >>>
  if (publish && eh1::LandsHere(address)) return nullptr;  // XPS360 eh1: JIT
  // XPS360 eh1 <<<
  if (NativeFunc* f = Lookup(address)) return f;
  NativeFunc* f = LookupParked(address);
  if (f && publish) {
    Phase(kPhReady, address);
    JitLockGuard lock(1);  // 5j
    if (!Lookup(address)) {
      Store(address, f);
      g_published_late.fetch_add(1, std::memory_order_relaxed);
    }
  }
  return f;
}
void Attach(xe::cpu::GuestFunction* real, NativeFunc* fn) {
  // Only a defined function with JIT code (a declared one gets its door from
  // DefineNative at its first call).
  if (real->status() != xe::cpu::Symbol::Status::kDefined ||
      !static_cast<xe::cpu::backend::x64::X64Function*>(real)->machine_code()) {
    return;
  }
  if (!MarkAttached(real->address())) return;
  void* door = nullptr;
  Phase(kPhPlaceDoor, real->address());
  if (PlaceDoor(real, fn, door) &&  // new + indirect callers
      (Phase(kPhPatchEntry), true) &&
      PatchEntry(static_cast<xe::cpu::backend::x64::X64Function*>(real), door)) {
    g_patched.fetch_add(1, std::memory_order_relaxed);
  }
}

// Run 53: one LLVM module per function used up the PS5's memory in 100 s
// (JITLink gives every module its own 16 KiB pages: ~3 per function). Up to
// kBatch functions now share one module, one optimizer run and one link.
constexpr size_t kBatch = 8;
size_t FlexFreeMiB() {
  size_t available = 0;
  sceKernelAvailableFlexibleMemorySize(&available);
  return available >> 20;
}
std::atomic<uint64_t> g_batches{0};
// Step C counters (run 80), and the code slabs' use in KiB. 5b: def_ready =
// first calls that found native code made ahead (AOT), def_cached = first
// calls that linked it from the pack right then.
std::atomic<uint64_t> g_def_cached{0}, g_def_compiled{0}, g_def_jit{0}, g_def_us{0},
    g_def_ready{0};
std::atomic<uint64_t> g_slab_used_kib{0};
// Host start -> guest address of every compiled function (crash tool).
std::mutex g_hosts_lock;
std::map<uint64_t, uint32_t> g_hosts;

void NoteFail(const std::string& why) {
  g_failed.fetch_add(1, std::memory_order_relaxed);
  std::lock_guard<std::mutex> lock(g_reasons_lock);
  ++g_reasons[why.substr(0, why.find(':'))];
}

// ---------------------------------------------------------------------------
// 5b (playbook P4): the persistent native-code cache. One append-only file
// per game XEX + emulator build + LLVM key:
//   <root>/v3/<XEX:016X>/<BUILD:016X>-<KEY:016X>.w3pack (5p: v3)
// a 64-byte header, then one record per function: a 32-byte head (magic,
// guest address, end = last instruction, object size, XXH3 of the guest code
// [address, end + 4) - the manifest's code hash -, XXH32 of the object,
// XXH32 of the head), the relocatable object LLVM made, padding to 8.
// Executable memory never comes from a file on the PS5 (code runs from the
// dual-mapped slabs only), so a cached object is read and linked by JITLink
// into a slab like a fresh one: no optimizer, no code generator. A torn tail
// (power off) fails its CRC and is cut at the next open. Records are made by
// the compile threads and written by one writer thread in batches, capped
// per launch (the console slows an app's writes after ~1 GB in a launch).
constexpr uint32_t kPackMagic = 0x4B503357;  // "W3PK"
// 5d: version 2 = ABI record first + every object self-checked at open.
// Version-1 packs (aotfix1 wrote import-thunk objects that call themselves)
// get a new key, so they are never linked again (RemoveOldCaches deletes them).
// 5p: version 3 = helpers by name (w3abi_*), key from the codegen source
// hash (no build date/time); folder v3 (RemoveOldCaches drops the v2 tree).
constexpr uint32_t kPackVersion = 3;
constexpr uint32_t kRecMagic = 0x424F3357;  // "W3OB"
constexpr size_t kPackHeader = 64, kRecHead = 32;
constexpr uint32_t kMaxObject = 16u << 20;
constexpr size_t kPendingCap = 16u << 20;  // records waiting for the writer
struct PackEntry {
  uint64_t offset = 0;  // of the object bytes
  uint32_t size = 0, end = 0, crc = 0;
  uint64_t hash = 0;
};
using PackIndex = std::unordered_map<uint32_t, PackEntry>;
std::string g_cache_root;  // "" = cache off
std::string g_pack_path;
std::atomic<const PackIndex*> g_pack_index{nullptr};  // set once, then read-only
int g_pack_rfd = -1;
std::atomic<uint64_t> g_pack_stale{0}, g_pack_bytes_at_open{0};
std::mutex g_pack_wlock;
std::condition_variable g_pack_wcv;
std::vector<uint8_t> g_pack_pending;  // whole records (g_pack_wlock)
bool g_pack_writing = false;          // the writer runs (g_pack_wlock)
bool g_pack_closed = false;           // nothing more is kept (g_pack_wlock)
uint64_t g_pack_write_cap = uint64_t(384) << 20, g_pack_max = uint64_t(1024) << 20;
std::atomic<uint64_t> g_pack_written{0}, g_pack_written_funcs{0}, g_pack_dropped{0};
int g_pack_wfd = -1;
// XPS360 6p pack: written through the write helper at explicit offsets.
::xps360::writer::File g_pack_w;
uint64_t g_pack_size = 0;  // writer thread only, after the open
// 5c: the pack's use this launch, for the 5 s "W3CACHE:" line. hits = objects
// linked from the pack; misses = looked up, not in the pack; bad = in the
// pack but the read, CRC or link failed. g_lazy_cached = hits on the lazy
// path (functions the JIT defined before the pack was open).
std::atomic<uint64_t> g_pack_hits{0}, g_pack_misses{0}, g_pack_bad{0}, g_lazy_cached{0};
std::atomic<uint64_t> g_pack_link_us{0};
std::atomic<uint64_t> g_build_raced{0};

template <typename T>
T PGet(const uint8_t* p) {
  T v;
  std::memcpy(&v, p, sizeof(T));
  return v;
}
template <typename T>
void PSet(uint8_t* p, T v) {
  std::memcpy(p, &v, sizeof(T));
}
size_t Padded(size_t size) { return (size + 7) & ~size_t(7); }

// XXH3 of the guest code [address, end + 4): the manifest's code hash (5a).
uint64_t GuestXXH3(uint32_t address, uint32_t end) {
  return XXH3_64bits(g_processor->memory()->TranslateVirtual(address),
                     size_t(end - address) + 4);
}

// 5d: everything way-3 IR bakes into an object besides the guest code.
// 5p: helpers and tables are no longer addresses: objects name them
// (w3abi_*, AbiSymbols) and JITLink binds them at every link, so only the
// struct layout is baked in. The table lists the names (value 1) and the
// layout; it is hashed into the pack key and kept in the pack as its first
// record (address 0), checked entry by entry at open.
std::vector<std::pair<const char*, uint64_t>> AbiTable() {
  using xe::cpu::backend::x64::X64BackendContext;
  std::vector<std::pair<const char*, uint64_t>> t;
  for (const AbiSym& sym : AbiSymbols()) t.push_back({sym.name, 1});
  t.insert(t.end(), {
      {"ctx_size", uint64_t(sizeof(GuestCtx))},
      {"ctx_pending", uint64_t(offsetof(GuestCtx, way3_pending))},
      {"ctx_pending_target", uint64_t(offsetof(GuestCtx, way3_pending_target))},
      {"ctx_pending_ret", uint64_t(offsetof(GuestCtx, way3_pending_ret))},
      {"ctx_preempt", uint64_t(offsetof(GuestCtx, preempt_requested))},
      {"ctx_reserve", uint64_t(offsetof(GuestCtx, way3_reserve_addr))},
      {"backend_ctx_size", uint64_t(sizeof(X64BackendContext))},
      {"backend_flags", uint64_t(offsetof(X64BackendContext, flags))},
      {"backend_mxcsr_fpu", uint64_t(offsetof(X64BackendContext, mxcsr_fpu))},
  });
  return t;
}
std::string AbiText() {
  std::string t;
  for (const auto& [name, value] : AbiTable()) t += fmt::format("{}={:x}\n", name, value);
  return t;
}
// The first entry of |stored| (an ABI record) that differs from this process.
std::string AbiMismatch(const std::string& stored) {
  std::map<std::string, std::string> have;
  for (size_t at = 0; at < stored.size();) {
    size_t nl = stored.find('\n', at);
    if (nl == std::string::npos) nl = stored.size();
    const std::string line = stored.substr(at, nl - at);
    const size_t eq = line.find('=');
    if (eq != std::string::npos) have[line.substr(0, eq)] = line.substr(eq + 1);
    at = nl + 1;
  }
  for (const auto& [name, value] : AbiTable()) {
    const std::string now = fmt::format("{:x}", value);
    auto it = have.find(name);
    if (it == have.end()) return fmt::format("{} missing in the pack (now {})", name, now);
    if (it->second != now) return fmt::format("{} was {}, now {}", name, it->second, now);
  }
  return have.size() == AbiTable().size() ? std::string() : std::string("extra entries");
}

// XPS360 6u: the codegen switches (cvars) that shape the code, in the key.
std::string W3OptsText() {
  return fmt::format("\n6u opts ext{} cs{} e0br{} lvx{} crl{}", cvars::ps5_way3_direct_extern ? 1 : 0,
                     cvars::ps5_way3_inline_cs ? 1 : 0, cvars::ps5_way3_e0_branch ? 1 : 0,
                     cvars::ps5_way3_inline_lvx ? 1 : 0, cvars::ps5_way3_cr_local ? 1 : 0) +
         fmt::format("\n7d opts cc{} fpf{} vpx{}", cvars::ps5_way3_call_cache ? 1 : 0,
                     cvars::ps5_way3_fp_fast ? 1 : 0, cvars::ps5_way3_vperm_xor ? 1 : 0) +
         // XPS360 xd4: packs made with poll-park calls are kept apart.
         std::string(cvars::ps5_poll_park ? "\nxd4 park" : "") +
         // XPS360 cpn: another IR level makes other code (2 = as before).
         (std::clamp(int(cvars::ps5_cpn_opt), 1, 3) != 2
              ? fmt::format("\ncpn opt {}", std::clamp(int(cvars::ps5_cpn_opt), 1, 3))
              : std::string());
}

// Everything way-3 code depends on besides the guest bytes: the pack format,
// LLVM and its options, (5p) the content hash of the sources that shape the
// code (XPS360_W3_CODEGEN_TEXT, made at build time; was this file's
// __DATE__/__TIME__), and (5d) the ABI table (names + struct layout).
uint64_t PackKey() {
  const std::string s = fmt::format("w3pack {} llvm {} cpu x86-64-v3 O2 tail-merge-off way3 {}\n{}{}",
                                    kPackVersion, LLVM_VERSION_STRING, XPS360_W3_CODEGEN_TEXT,
                                    AbiText(), W3OptsText());
  return XXH3_64bits(s.data(), s.size());
}

// 5d: self-check of one object (fresh or from the pack) before it is linked
// or kept. A good object defines w3_<address>, and every relocation targets
// its own sections (JITLink resolves those per link, wherever the slab is).
// 5p: the only undefined symbols allowed are the w3abi_* names (AbiSymbols);
// anything else (an import thunk calling itself, a libc call) is refused.
bool CheckObject(const char* data, size_t size, uint32_t address, std::string* why,
                 bool t0 = false) {  // XPS360 cpn: t0 = a fast copy (w3t_)
  auto obj = llvm::object::ObjectFile::createObjectFile(
      llvm::MemoryBufferRef(llvm::StringRef(data, size), "w3"));
  if (!obj) {
    *why = "not an object: " + ErrText(obj.takeError());
    return false;
  }
  const std::string want = fmt::format("{}{:08X}", t0 ? "w3t_" : "w3_", address);
  bool defines = false;
  for (const llvm::object::SymbolRef& sym : (*obj)->symbols()) {
    auto flags = sym.getFlags();
    auto name = sym.getName();
    if (!flags || !name) {
      if (!flags) llvm::consumeError(flags.takeError());
      if (!name) llvm::consumeError(name.takeError());
      *why = "unreadable symbol table";
      return false;
    }
    if (*flags & llvm::object::SymbolRef::SF_Undefined) {
      if (name->empty() || IsAbiSymbol(*name)) continue;  // 5p
      *why = "external reference " + name->str();
      return false;
    }
    if (*name == want) defines = true;
  }
  if (!defines) {
    *why = "does not define " + want;
    return false;
  }
  for (const llvm::object::SectionRef& sec : (*obj)->sections()) {
    for (const llvm::object::RelocationRef& rel : sec.relocations()) {
      auto it = rel.getSymbol();
      if (it == (*obj)->symbol_end()) continue;  // section-relative
      auto flags = it->getFlags();
      if (!flags) {
        llvm::consumeError(flags.takeError());
        *why = "unreadable relocation symbol";
        return false;
      }
      if (*flags & llvm::object::SymbolRef::SF_Undefined) {
        auto rname = it->getName();
        if (rname && IsAbiSymbol(*rname)) continue;  // 5p: bound at link
        if (!rname) llvm::consumeError(rname.takeError());
        *why = "relocation to an undefined symbol";
        return false;
      }
    }
  }
  return true;
}
std::atomic<bool> g_pack_refused{false};
std::atomic<uint64_t> g_obj_check_bad{0};
// 5r ("prepare on add", xps360_prepare.cc): the launcher process compiles a
// game's functions into its pack without running the game. Compile + pack
// only: nothing is linked (no slabs used), a record is never dropped (the
// compile thread waits for the writer instead), the pack's own functions are
// skipped. g_pack_inflight = bytes the writer took and is still writing.
std::atomic<bool> g_prepare_only{false};
std::atomic<size_t> g_pack_inflight{0};
std::atomic<uint64_t> g_prepare_in_pack{0};
void RefusePack(uint32_t address, const std::string& why) {
  if (g_pack_refused.exchange(true)) return;
  XELOGW("W3CACHE: pack refused at {:08X} ({}): nothing more is linked from it this launch; "
         "those functions compile again", address, why);
}

// One record: 32-byte head + object + padding.
void MakeRecord(uint32_t address, uint32_t end, uint64_t hash, const char* data, size_t size,
                std::vector<uint8_t>* out) {
  uint8_t head[kRecHead];
  PSet<uint32_t>(head + 0, kRecMagic);
  PSet<uint32_t>(head + 4, address);
  PSet<uint32_t>(head + 8, end);
  PSet<uint32_t>(head + 12, uint32_t(size));
  PSet<uint64_t>(head + 16, hash);
  PSet<uint32_t>(head + 24, XXH32(data, size, 0));
  PSet<uint32_t>(head + 28, XXH32(head, 28, 0));
  out->insert(out->end(), head, head + kRecHead);
  out->insert(out->end(), data, data + size);
  out->resize(out->size() + (Padded(size) - size), 0);
}

size_t CountRecords(const std::vector<uint8_t>& out) {
  size_t n = 0;
  for (size_t at = 0; at + kRecHead <= out.size(); ++n) {
    at += kRecHead + Padded(PGet<uint32_t>(out.data() + at + 12));
  }
  return n;
}

// A compiled function, kept for the pack (a compile thread, never a guest one).
void PackAppend(uint32_t address, uint32_t end, uint64_t hash, const char* data,
                size_t size) {
  if (g_cache_root.empty() || !size || size > kMaxObject) return;
  std::unique_lock<std::mutex> lock(g_pack_wlock);
  // 5r: prepare mode never drops a record: wait for the writer.
  while (g_prepare_only.load(std::memory_order_relaxed) && !g_pack_closed &&
         g_pack_writing &&
         g_pack_pending.size() + kRecHead + Padded(size) > kPendingCap) {
    g_pack_wcv.notify_one();
    lock.unlock();
    usleep(20000);
    lock.lock();
  }
  if (g_pack_closed) return;
  if (g_pack_pending.size() + kRecHead + Padded(size) > kPendingCap) {
    g_pack_dropped.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  MakeRecord(address, end, hash, data, size, &g_pack_pending);
  if (g_pack_writing) g_pack_wcv.notify_one();
}

void ClosePackWrites() {
  std::lock_guard<std::mutex> lock(g_pack_wlock);
  g_pack_closed = true;
  g_pack_pending.clear();
  g_pack_pending.shrink_to_fit();
}

void* PackWriter(void*) {
  std::vector<uint8_t> out;
  for (;;) {
    {
      std::unique_lock<std::mutex> lock(g_pack_wlock);
      g_pack_wcv.wait(lock, [] { return !g_pack_pending.empty() || g_pack_closed; });
      if (g_pack_closed) return nullptr;
    }
    usleep(250000);  // gather a batch: fewer, bigger writes
    {
      std::lock_guard<std::mutex> lock(g_pack_wlock);
      out.swap(g_pack_pending);
      g_pack_inflight.store(out.size());  // 5r: Way3FlushPack waits for it
    }
    struct InflightDone {
      ~InflightDone() { g_pack_inflight.store(0); }
    } inflight_done;
    if (out.empty()) continue;
    const size_t records = CountRecords(out);
    if (g_pack_written.load() + out.size() > g_pack_write_cap ||
        g_pack_size + out.size() > g_pack_max) {
      g_pack_dropped.fetch_add(records, std::memory_order_relaxed);
      XELOGW("W3CACHE: {} reached ({} MiB written this launch, pack {} MiB); functions "
             "compiled from now on are kept next launch",
             g_pack_size + out.size() > g_pack_max ? "the pack's size cap"
                                                   : "this launch's write cap",
             g_pack_written.load() >> 20, g_pack_size >> 20);
      ClosePackWrites();
      return nullptr;
    }
    size_t at = 0;
    while (at < out.size()) {
      const ssize_t w = ::xps360::writer::PWrite(  // XPS360 6p write
          &g_pack_w, ::xps360::writer::kCaches, g_pack_path.c_str(), g_pack_wfd,
          out.data() + at, out.size() - at, g_pack_size + at);
      if (w < 0 && errno == EINTR) continue;
      if (w <= 0) break;
      at += size_t(w);
    }
    if (at != out.size()) {
      XELOGW("W3CACHE: write failed (errno {}) after {} of {} bytes; the pack is cut "
             "back and nothing more is kept this launch",
             errno, at, out.size());
      ::xps360::writer::Truncate(&g_pack_w, g_pack_wfd, g_pack_size);  // XPS360 6p cut
      ClosePackWrites();
      return nullptr;
    }
    g_pack_size += out.size();
    g_pack_written.fetch_add(out.size(), std::memory_order_relaxed);
    g_pack_written_funcs.fetch_add(records, std::memory_order_relaxed);
    out.clear();
  }
}

// Sequential reads of the pack at open (4 MiB at a time).
struct PackReader {
  int fd = -1;
  uint64_t file_size = 0;
  std::vector<uint8_t> buf;
  uint64_t base = 0;
  size_t len = 0;
  const uint8_t* At(uint64_t off, size_t n) {
    if (off >= base && off + n <= base + len) return buf.data() + (off - base);
    if (off + n > file_size) return nullptr;
    size_t want = std::max<size_t>(n, size_t(4) << 20);
    if (off + want > file_size) want = size_t(file_size - off);
    if (buf.size() < want) buf.resize(want);
    size_t got = 0;
    while (got < want) {
      const ssize_t r = ::pread(fd, buf.data() + got, want - got, off_t(off + got));
      if (r < 0 && errno == EINTR) continue;
      if (r <= 0) break;
      got += size_t(r);
    }
    base = off;
    len = got;
    return got >= n ? buf.data() : nullptr;
  }
};

void MakeDirs(const std::string& path) {
  for (size_t at = 1; (at = path.find('/', at)) != std::string::npos; ++at) {
    mkdir(path.substr(0, at).c_str(), 0777);
  }
  mkdir(path.c_str(), 0777);
}

size_t RemoveTree(const std::string& path, int depth) {
  size_t removed = 0;
  if (DIR* dir = opendir(path.c_str())) {
    while (dirent* e = readdir(dir)) {
      const std::string n = e->d_name;
      if (n == "." || n == "..") continue;
      const std::string sub = path + "/" + n;
      if (depth > 0) {
        if (DIR* d2 = opendir(sub.c_str())) {
          closedir(d2);
          removed += RemoveTree(sub, depth - 1);
          rmdir(sub.c_str());
          continue;
        }
      }
      std::remove(sub.c_str());
      if ((++removed & 63) == 0) usleep(2000);
    }
    closedir(dir);
  }
  return removed;
}

// Two minutes in (after loading): the first cache layout (one .o per function
// under <root>/<path hash>/<build>/) and this game's packs of other builds.
// Other games' packs stay.
void* RemoveOldCaches(void* arg) {
  std::unique_ptr<std::string> mine(static_cast<std::string*>(arg));
  sleep(120);
  size_t removed = 0;
  if (DIR* dir = opendir(g_cache_root.c_str())) {
    std::vector<std::string> old;
    while (dirent* e = readdir(dir)) {
      const std::string n = e->d_name;
      if (n != "." && n != ".." && n != "v3") old.push_back(n);
    }
    closedir(dir);
    for (const std::string& n : old) {
      const std::string sub = g_cache_root + "/" + n;
      removed += RemoveTree(sub, 2);
      if (rmdir(sub.c_str()) != 0) std::remove(sub.c_str());
    }
  }
  const std::string dir_path = mine->substr(0, mine->rfind('/'));
  const std::string file = mine->substr(mine->rfind('/') + 1);
  if (DIR* dir = opendir(dir_path.c_str())) {
    std::vector<std::string> old;
    while (dirent* e = readdir(dir)) {
      const std::string n = e->d_name;
      if (n != "." && n != ".." && n != file) old.push_back(n);
    }
    closedir(dir);
    for (const std::string& n : old) {
      std::remove((dir_path + "/" + n).c_str());
      ++removed;
    }
  }
  XELOGI("W3CACHE: removed {} files of older caches (first layout, other builds)", removed);
  return nullptr;
}

// Links one object into a slab and publishes its function (way-3 callers find
// it at once). The lock only covers linking.
// 5d: |publish| false = parked (see g_parked): linked, not reachable yet.
// XPS360 cpn: t_cpn_up = this thread makes the full compile of a fast copy
// (it replaces the table entry); t_cpn_linked_t0 = the last link stored a
// fast copy (|t0| object, symbol w3t_).
thread_local bool t_cpn_up = false;
thread_local bool t_cpn_linked_t0 = false;
NativeFunc* LinkObject(uint32_t address, std::unique_ptr<llvm::MemoryBuffer> obj,
                       bool publish, bool t0 = false) {
  const std::string name = fmt::format("{}{:08X}", t0 ? "w3t_" : "w3_", address);
  t_cpn_linked_t0 = false;
  Phase(kPhLinkWait, address);
  JitLockGuard lock(2);  // 5j
  if (NativeFunc* f = Lookup(address)) {  // another thread was first
    // XPS360 cpn up: the fast copy in the table gives way to the full one.
    if (!(t_cpn_up && publish && !t0 && CpnIsT0(address))) return f;
    if (NativeFunc* p = LookupParked(address)) {  // a full copy made ahead (AOT)
      Store(address, p);
      std::lock_guard<std::mutex> l(g_cpn_lock);
      g_cpn_t0.erase(address);
      return p;
    }
  } else if (NativeFunc* pf = LookupParked(address)) {   // linked already (parked)
    if (publish) {
      Store(address, pf);
      g_published_late.fetch_add(1, std::memory_order_relaxed);
    }
    return pf;
  }
  Phase(kPhLinkAdd);
  if (auto err = g_jit->addObjectFile(std::move(obj))) {
    XELOGW("WAY3: {:08X} not added: {}", address, ErrText(std::move(err)));
    NoteFail("llvm add");
    return nullptr;
  }
  Phase(kPhLinkLookup);
  g_jit_phase.store(3, std::memory_order_relaxed);
  auto sym = g_jit->lookup(name);
  g_jit_phase.store(4, std::memory_order_relaxed);
  if (!sym) {
    XELOGW("WAY3: {:08X} not linked: {}", address, ErrText(sym.takeError()));
    NoteFail("llvm link");
    return nullptr;
  }
  NativeFunc* fn = sym->toPtr<NativeFunc*>();
  {
    std::lock_guard<std::mutex> hosts(g_hosts_lock);
    g_hosts[uint64_t(fn)] = address;
  }
  if (publish) {
    Store(address, fn);  // way-3 callers find it now
    if (t0 || t_cpn_up) {  // XPS360 cpn: which copy the table holds now
      std::lock_guard<std::mutex> l(g_cpn_lock);
      if (t0) {
        g_cpn_t0.insert(address);
      } else {
        g_cpn_t0.erase(address);
      }
      t_cpn_linked_t0 = t0;
    }
  } else {
    StoreParked(address, fn);  // published at its define (5d)
    g_parked_count.fetch_add(1, std::memory_order_relaxed);
  }
  return fn;
}

// The function's object from the pack, if its guest code is still the same.
// The caller makes sure the guest code is mapped (a defined function, or one
// inside a loaded module). 5d: |publish| as LinkObject; a record that fails
// the object self-check refuses the whole pack (fall back to compiling).
NativeFunc* LoadFromPack(uint32_t address, bool publish = true) {
  const PackIndex* index = g_pack_index.load(std::memory_order_acquire);
  if (!index || g_pack_refused.load(std::memory_order_relaxed)) return nullptr;
  auto it = index->find(address);
  if (it == index->end()) {
    g_pack_misses.fetch_add(1, std::memory_order_relaxed);
    return nullptr;
  }
  // XPS360 eh1 >>>
  // XPS360 eh1: a try/catch function from an older pack stays on the JIT.
  if (eh1::LandsHere(address)) return nullptr;
  // XPS360 eh1 <<<
  const auto l0 = std::chrono::steady_clock::now();
  const PackEntry& e = it->second;
  if (e.end < address || GuestXXH3(address, e.end) != e.hash) {
    g_pack_stale.fetch_add(1, std::memory_order_relaxed);  // patched / other code
    return nullptr;
  }
  auto buf = llvm::WritableMemoryBuffer::getNewUninitMemBuffer(
      e.size, fmt::format("w3_{:08X}.o", address));
  if (!buf) return nullptr;
  size_t got = 0;
  while (got < e.size) {
    const ssize_t r =
        ::pread(g_pack_rfd, buf->getBufferStart() + got, e.size - got, off_t(e.offset + got));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) break;
    got += size_t(r);
  }
  if (got != e.size || XXH32(buf->getBufferStart(), e.size, 0) != e.crc) {
    NoteFail("cache read");
    g_pack_bad.fetch_add(1, std::memory_order_relaxed);
    return nullptr;
  }
  {
    std::string why;
    if (!CheckObject(buf->getBufferStart(), e.size, address, &why)) {
      g_obj_check_bad.fetch_add(1, std::memory_order_relaxed);
      g_pack_bad.fetch_add(1, std::memory_order_relaxed);
      RefusePack(address, why);
      return nullptr;
    }
  }
  NativeFunc* fn = LinkObject(address, std::move(buf), publish);
  (fn ? g_pack_hits : g_pack_bad).fetch_add(1, std::memory_order_relaxed);
  g_pack_link_us.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                                        std::chrono::steady_clock::now() - l0)
                                        .count()),
                           std::memory_order_relaxed);
  return fn;
}

// 5c: one compile per function at a time. With AOT items now really taken,
// the lazy queue and the AOT list often hold the same function; without this
// two threads compiled it at once and both records went to the pack (write
// budget spent twice). The loser skips (BuildNative's |busy|).
std::mutex g_build_lock;
std::unordered_set<uint32_t> g_building;
struct BuildClaim {
  uint32_t address;
  bool owned;
  explicit BuildClaim(uint32_t a) : address(a) {
    std::lock_guard<std::mutex> lock(g_build_lock);
    owned = g_building.insert(a).second;
  }
  ~BuildClaim() {
    if (!owned) return;
    std::lock_guard<std::mutex> lock(g_build_lock);
    g_building.erase(address);
  }
};

// Run 81: every function is its own small object (the slab memory manager
// packs them), compiled in parallel outside the JIT lock; the lock only
// covers linking. Used by the background workers and by the define hook
// (strict mode). 5b: the pack first (no lowering at all on a hit); a compiled
// object goes to the pack.
// 5d: |publish| false (AOT, function not defined yet) parks the code.
// 5r: in the pack as it was opened (prepare mode skips those).
bool Way3CachePacked(uint32_t address) {
  const PackIndex* index = g_pack_index.load(std::memory_order_acquire);
  return index && index->count(address) != 0;
}
// 5r: the mark BuildNative returns for |pack_only| (compiled into the pack,
// not linked). Never called.
void PackOnlyMark(void*, uint8_t*) {}
NativeFunc* BuildNative(xe::cpu::Module* mod, uint32_t address, uint32_t known_end,
                        bool allow_compile, bool& hit, bool* busy = nullptr,
                        bool publish = true, bool pack_only = false) {
  hit = false;
  if (busy) *busy = false;
  // XPS360 eh1 >>>
  if (!pack_only && eh1::LandsHere(address)) return nullptr;  // XPS360 eh1: JIT
  // XPS360 eh1 <<<
  // XPS360 cpn: a fast copy (tier0) or the full compile replacing one (up).
  const bool t0 = t_cpn_t0 && !pack_only && !t_cpn_up;
  auto keep_ready = [&](uint32_t a) { return !(t_cpn_up && CpnIsT0(a)); };
  if (!pack_only) {  // 5r: prepare mode compiles only (no slab, no link)
    if (NativeFunc* f = Ready(address, publish)) {
      if (keep_ready(address)) return f;
    }
    Phase(kPhPack, address);
    if (NativeFunc* f = LoadFromPack(address, publish)) {
      hit = true;
      return f;
    }
  }
  if (!allow_compile) return nullptr;
  // 5c: another thread compiles it right now: skip (it attaches + packs it).
  BuildClaim claim(address);
  if (!claim.owned) {
    g_build_raced.fetch_add(1, std::memory_order_relaxed);
    if (busy) *busy = true;
    return nullptr;
  }
  if (!pack_only) {
    if (NativeFunc* f = Ready(address, publish)) {  // finished between the checks
      if (keep_ready(address)) return f;
    }
  }
  const bool cpn_meter = cvars::ps5_cpn_meter;  // XPS360 cpn meter
  const auto f0 = cpn_meter ? std::chrono::steady_clock::now()
                            : std::chrono::steady_clock::time_point();
  auto cpn_us = [](std::chrono::steady_clock::time_point a) {
    return uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - a)
                        .count());
  };
  auto context = std::make_unique<llvm::LLVMContext>();
  auto module = std::make_unique<llvm::Module>("w3", *context);
  Lowering lowering(*context, *module, true);
  xe::cpu::backend::x64::X64Function copy(mod, address);
  if (known_end) copy.set_end_address(known_end);
  t_lowering = &lowering;
  t_name = fmt::format("{}{:08X}", t0 ? "w3t_" : "w3_", address);
  const std::string name = t_name;
  xps360_hir_tap = &Tap;
  Phase(kPhFrontEnd, address);
  const bool saved_t0 = t_cpn_t0;
  t_cpn_t0 = t0;  // the Lowering reads it (tier0 entry redirect)
  const bool ok = g_processor->frontend()->DefineFunction(&copy, 0);
  t_cpn_t0 = saved_t0;
  xps360_hir_tap = nullptr;
  if (cpn_meter) g_cpn_front_us.fetch_add(cpn_us(f0), std::memory_order_relaxed);
  if (!ok || !t_lowered || !copy.has_end_address()) {
    NoteFail(lowering.error().empty() ? "front end" : lowering.error());
    return nullptr;
  }
  const uint32_t end = copy.end_address();
  const auto c0 = std::chrono::steady_clock::now();
  if (!t_tm) {
    auto tm = g_jtmb->createTargetMachine();
    if (!tm) {
      llvm::consumeError(tm.takeError());
      NoteFail("llvm target");
      return nullptr;
    }
    t_tm = std::move(*tm);
  }
  module->setDataLayout(t_tm->createDataLayout());
  module->setTargetTriple(t_tm->getTargetTriple().str());
  {
    llvm::LoopAnalysisManager lam;
    llvm::FunctionAnalysisManager fam;
    llvm::CGSCCAnalysisManager cgam;
    llvm::ModuleAnalysisManager mam;
    llvm::PassBuilder pb(t_tm.get());
    pb.registerModuleAnalyses(mam);
    pb.registerCGSCCAnalyses(cgam);
    pb.registerFunctionAnalyses(fam);
    pb.registerLoopAnalyses(lam);
    pb.crossRegisterProxies(lam, fam, cgam, mam);
    Phase(kPhOptimize);
    // XPS360 cpn: O1 for a fast copy, else ps5_cpn_opt (2 = O2 as before).
    const int level = t0 ? 1 : std::clamp(int(cvars::ps5_cpn_opt), 1, 3);
    pb.buildPerModuleDefaultPipeline(level == 1   ? llvm::OptimizationLevel::O1
                                     : level == 3 ? llvm::OptimizationLevel::O3
                                                  : llvm::OptimizationLevel::O2)
        .run(*module, mam);
  }
  const auto e0 = cpn_meter ? std::chrono::steady_clock::now()
                            : std::chrono::steady_clock::time_point();
  if (cpn_meter) {
    g_cpn_opt_us.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                                        e0 - c0)
                                        .count()),
                           std::memory_order_relaxed);
  }
  llvm::SmallVector<char, 0> bytes;
  {
    llvm::raw_svector_ostream os(bytes);
    Phase(kPhEmit);
    // XPS360 cpn tier0: the lighter code generator for the fast copy (this
    // thread's own TargetMachine; back to the default right after).
    const llvm::CodeGenOptLevel cg_saved = t_tm->getOptLevel();
    if (t0) t_tm->setOptLevel(llvm::CodeGenOptLevel::Less);
    llvm::legacy::PassManager pm;
    if (t_tm->addPassesToEmitFile(pm, os, nullptr, llvm::CodeGenFileType::ObjectFile)) {
      t_tm->setOptLevel(cg_saved);
      NoteFail("llvm emit");
      return nullptr;
    }
    pm.run(*module);
    t_tm->setOptLevel(cg_saved);
  }
  if (cpn_meter) {
    g_cpn_emit_us.fetch_add(cpn_us(e0), std::memory_order_relaxed);
    g_cpn_compiles.fetch_add(1, std::memory_order_relaxed);
  }
  {
    // 5d: a fresh object passes the same self-check before it is kept.
    std::string why;
    if (!CheckObject(bytes.data(), bytes.size(), address, &why, t0)) {
      g_obj_check_bad.fetch_add(1, std::memory_order_relaxed);
      XELOGW("WAY3: {:08X} object refused ({}); the JIT keeps it", address, why);
      NoteFail("object check");
      return nullptr;
    }
  }
  Phase(kPhPackAppend);
  // XPS360 cpn: a fast copy is never kept (the pack holds full compiles only).
  if (!t0) PackAppend(address, end, GuestXXH3(address, end), bytes.data(), bytes.size());
  if (pack_only) {  // 5r
    g_compile_us.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                                        std::chrono::steady_clock::now() - c0)
                                        .count()),
                           std::memory_order_relaxed);
    return &PackOnlyMark;
  }
  auto obj =
      llvm::MemoryBuffer::getMemBufferCopy(llvm::StringRef(bytes.data(), bytes.size()), name);
  g_compile_us.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                                      std::chrono::steady_clock::now() - c0)
                                      .count()),
                         std::memory_order_relaxed);
  const auto l0 = cpn_meter ? std::chrono::steady_clock::now()
                            : std::chrono::steady_clock::time_point();
  NativeFunc* linked = LinkObject(address, std::move(obj), publish, t0);
  if (cpn_meter) g_cpn_link_us.fetch_add(cpn_us(l0), std::memory_order_relaxed);
  return linked;
}

// Background: functions the JIT defined (first run), compiled and swapped in.
// 5b: one made ahead (AOT) is attached instead of skipped.
// XPS360 cpn: |cpn_mode| 0 = as before (lazy / hot / frontier), 1 = full
// compiles of fast copies (tier-up), 2 = made-ahead (spec) functions;
// |cpn_t0| = make fast copies (ps5_cpn_tier0 while the backlog is long).
enum : int { kCpnNormal = 0, kCpnUp = 1, kCpnSpec = 2 };
void CompileBatch(const std::vector<uint32_t>& addresses, int cpn_mode = kCpnNormal,
                  bool cpn_t0 = false) {
  for (uint32_t address : addresses) {
    Phase(kPhLookup, address);
    xe::cpu::Function* real = g_processor->LookupFunction(address);
    if (!Translatable(real)) continue;
    if (real->module()->xps360_retired()) continue;  // XPS360 fcr2 batch
    auto* guest = static_cast<xe::cpu::GuestFunction*>(real);
    if (cpn_mode == kCpnUp) {  // XPS360 cpn up: the full compile of a fast copy
      if (!CpnIsT0(address)) continue;
      bool hit = false, busy = false;
      t_cpn_up = true;
      BuildNative(real->module(), address, guest->end_address(), true, hit, &busy);
      t_cpn_up = false;
      if (!CpnIsT0(address)) {
        g_cpn_up_done.fetch_add(1, std::memory_order_relaxed);
      } else if (busy) {
        std::lock_guard<std::mutex> lock(g_queue_lock);
        g_cpn_up.push_back(address);
      } else {
        g_cpn_up_failed.fetch_add(1, std::memory_order_relaxed);  // the fast copy stays
      }
      continue;
    }
    if (NativeFunc* ready = Ready(address, true)) {  // 5d: parked AOT code goes live
      Attach(guest, ready);
      CpnPublished(address);  // XPS360 cpn meter
      continue;
    }
    bool hit = false, busy = false;
    t_cpn_t0 = cpn_t0;  // XPS360 cpn tier0
    t_cpn_linked_t0 = false;
    NativeFunc* fn =
        BuildNative(real->module(), address, guest->end_address(), true, hit, &busy);
    const bool made_t0 = cpn_t0 && fn && t_cpn_linked_t0;
    t_cpn_t0 = false;
    if (!fn) {
      if (busy) {
        // 5c: an AOT thread compiles it now; look again later and attach.
        std::lock_guard<std::mutex> lock(g_queue_lock);
        g_queue.push_back(address);
      }
      continue;
    }
    if (real->module()->xps360_retired()) continue;  // XPS360 fcr2 attach
    Attach(guest, fn);
    CpnPublished(address);  // XPS360 cpn meter
    if (made_t0) {  // XPS360 cpn tier0: the full compile comes later
      g_cpn_t0_made.fetch_add(1, std::memory_order_relaxed);
      std::lock_guard<std::mutex> lock(g_queue_lock);
      g_cpn_up.push_back(address);
    }
    if (cpn_mode == kCpnSpec) g_cpn_spec_done.fetch_add(1, std::memory_order_relaxed);
    if (hit) g_lazy_cached.fetch_add(1, std::memory_order_relaxed);
    g_compiled.fetch_add(1, std::memory_order_relaxed);
  }
  g_batches.fetch_add(1, std::memory_order_relaxed);
}

// XPS360 fcr2 unload: a module unloads (XexModule::Unload, global lock held,
// before its code memory is released): drop queued work in its range and let
// a worker that reads its code right now finish (at most 300 ms).
void OnModuleUnload(uint32_t low, uint32_t high) {
  auto in = [low, high](uint32_t a) { return a >= low && a < high; };
  size_t dropped = 0;
  {
    std::lock_guard<std::mutex> lock(g_queue_lock);
    auto purge = [&](std::deque<uint32_t>& q) {
      const size_t n = q.size();
      q.erase(std::remove_if(q.begin(), q.end(), in), q.end());
      dropped += n - q.size();
    };
    purge(g_queue);
    purge(g_hot);
    purge(g_cpn_frontier);  // XPS360 cpn queues
    purge(g_cpn_up);
    purge(g_cpn_spec);
    for (int c = 0; c < xps360_aot::kClasses; ++c) {
      auto& q = g_aot[c];
      const size_t n = q.size();
      q.erase(std::remove_if(q.begin(), q.end(),
                             [&](const xps360_aot::Item& it) {
                               if (!in(it.address)) return false;
                               g_aot_hot_pending.erase(it.address);
                               return true;
                             }),
              q.end());
      dropped += n - q.size();
    }
  }
  const auto t0 = std::chrono::steady_clock::now();
  uint32_t waits = 0;
  for (;;) {
    bool busy = false;
    for (int k = 0; k < kMaxWorkers; ++k) {
      if (k == t_slot) continue;
      const uint32_t ph = g_wstate[k].phase.load(std::memory_order_relaxed);
      if ((ph == kPhFrontEnd || ph == kPhPack || ph == kPhPackAppend) &&
          in(g_wstate[k].address.load(std::memory_order_relaxed))) {
        busy = true;
      }
    }
    if (!busy ||
        std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(300)) {
      break;
    }
    ++waits;
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  XELOGI("XPS360 fcr2: way 3 dropped {} queued items of {:08X}-{:08X}; waited "
         "{} ms for a build reading it",
         dropped, low, high,
         std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now() - t0)
             .count() * (waits ? 1 : 0));
}

// 5b: the module that holds |address| (code mapped), not dynamic code.
xe::cpu::Module* ModuleFor(uint32_t address) {
  thread_local xe::cpu::Module* last = nullptr;
  // XPS360 fcr2 last: a retired (unloaded) module is never the answer.
  if (last && !last->xps360_retired() && last->ContainsAddress(address)) return last;
  xe::cpu::Module* m = g_processor->LookupModule(address);
  if (!m || m->xps360_retired() || g_processor->IsDynamicCode(m)) return nullptr;
  last = m;
  return m;
}

// 5b: the JIT already defined it: patch its entry over to the native code.
void AttachIfDefined(xe::cpu::Module* mod, uint32_t address, NativeFunc* fn) {
  xe::cpu::Symbol* s = mod->LookupSymbol(address, false);
  if (!s || s->type() != xe::cpu::Symbol::Type::kFunction ||
      s->status() != xe::cpu::Symbol::Status::kDefined) {
    return;  // not defined yet: DefineNative finds the code at the first call
  }
  auto* f = static_cast<xe::cpu::Function*>(s);
  if (!Translatable(f) ||
      !static_cast<xe::cpu::backend::x64::X64Function*>(f)->machine_code()) {
    return;
  }
  Attach(static_cast<xe::cpu::GuestFunction*>(f), fn);
}

// 5b: one AOT item: linked from the pack or compiled now, ahead of its first
// call (or patched in, if the JIT already runs it).
void PrecompileItem(const xps360_aot::Item& item) {
  const int c = item.klass < xps360_aot::kClasses ? item.klass : xps360_aot::kCompile;
  Phase(kPhLookup, item.address);
  if (g_prepare_only.load(std::memory_order_relaxed)) {
    // 5r: compile into the pack only. Same rules as below: code of a loaded
    // module, never an import thunk / builtin (5d), never data.
    xe::cpu::Module* mod =
        item.address - kBase < 0x10000000u ? ModuleFor(item.address) : nullptr;
    xe::cpu::Symbol* s = mod ? mod->LookupSymbol(item.address, false) : nullptr;
    xe::cpu::Function* real = s && s->type() == xe::cpu::Symbol::Type::kFunction
                                  ? static_cast<xe::cpu::Function*>(s)
                                  : nullptr;
    if (!mod || (s && !real)) {
      g_aot_failed.fetch_add(1, std::memory_order_relaxed);
    } else if (real && !Translatable(real)) {
      g_aot_extern.fetch_add(1, std::memory_order_relaxed);
      g_aot_failed.fetch_add(1, std::memory_order_relaxed);
    } else if (Way3CachePacked(item.address)) {
      g_prepare_in_pack.fetch_add(1, std::memory_order_relaxed);
      g_aot_already.fetch_add(1, std::memory_order_relaxed);
    } else {
      bool hit = false, busy = false;
      if (BuildNative(mod, item.address, item.end, true, hit, &busy, false, true)) {
        g_aot_compiled.fetch_add(1, std::memory_order_relaxed);
      } else if (busy) {
        g_aot_already.fetch_add(1, std::memory_order_relaxed);
      } else {
        g_aot_failed.fetch_add(1, std::memory_order_relaxed);
      }
    }
    g_aot_done[c].fetch_add(1, std::memory_order_relaxed);
    return;
  }
  // The native table covers 0x80000000-0x8FFFFFFF (Lookup/Store).
  xe::cpu::Module* mod =
      item.address - kBase < 0x10000000u ? ModuleFor(item.address) : nullptr;
  // 5d: what the processor knows about the real function. Import thunks are
  // declared (kExtern, xex_module.cc SetupLibraryImports) when the XEX loads,
  // so they are known here; a function nobody declared yet is a plain guest
  // function (DefineNative checks it again at its first call).
  xe::cpu::Symbol* s = mod ? mod->LookupSymbol(item.address, false) : nullptr;
  xe::cpu::Function* real = s && s->type() == xe::cpu::Symbol::Type::kFunction
                                ? static_cast<xe::cpu::Function*>(s)
                                : nullptr;
  if (!mod) {
    g_aot_failed.fetch_add(1, std::memory_order_relaxed);  // not loaded / out of the table
  } else if (s && !real) {
    g_aot_failed.fetch_add(1, std::memory_order_relaxed);  // data, not code
  } else if (real && !Translatable(real)) {
    // aotfix1/aotfix2: 82A026AC and 82A02BCC were import thunks ("sc 2").
    const uint64_t n = g_aot_extern.fetch_add(1, std::memory_order_relaxed) + 1;
    g_aot_failed.fetch_add(1, std::memory_order_relaxed);
    if (n <= 8) {
      XELOGI("AOT: {:08X} skipped: {} - the JIT runs it{}", item.address,
             real->behavior() == xe::cpu::Function::Behavior::kExtern
                 ? "import thunk (kernel call)"
                 : "builtin",
             n == 8 ? " (more are counted, not logged)" : "");
    }
  } else {
    // Patch in only what the JIT already defined; everything else is parked
    // until its define (DefineNative) or the lazy tier publishes it.
    const bool defined =
        real && real->status() == xe::cpu::Symbol::Status::kDefined &&
        static_cast<xe::cpu::backend::x64::X64Function*>(real)->machine_code();
    if (NativeFunc* f = Ready(item.address, defined)) {
      g_aot_already.fetch_add(1, std::memory_order_relaxed);
      if (defined) AttachIfDefined(mod, item.address, f);
    } else {
      bool hit = false, busy = false;
      NativeFunc* fn = BuildNative(mod, item.address, item.end, true, hit, &busy, defined);
      if (fn) {
        (hit ? g_aot_loaded : g_aot_compiled).fetch_add(1, std::memory_order_relaxed);
        if (defined) AttachIfDefined(mod, item.address, fn);
      } else if (busy) {
        // 5c: the lazy tier compiles it right now (and attaches it).
        g_aot_already.fetch_add(1, std::memory_order_relaxed);
      } else {
        g_aot_failed.fetch_add(1, std::memory_order_relaxed);
      }
    }
  }
  g_aot_done[c].fetch_add(1, std::memory_order_relaxed);
}

// Slot k. 5c (console runs aot_a/b/c: "AOT: 0/36534 done" for 3 minutes):
// before, EVERY slot took lazy work first and AOT items only when the lazy
// queue was empty. The lazy queue holds every function the JIT defined (GTA
// IV: 35k, still 13k after 3 minutes), so no AOT item was ever taken - the
// extra slots (k < allowed made them "live" too) drained the lazy queue.
// Now:
//  - profiler-hot (g_hot, what the game runs right now) first, every slot;
//  - extra slots (loading/boot only): AOT items first, the lazy queue when
//    the AOT list is empty;
//  - base slots: one lazy batch, then one AOT item, in turn. In play
//    (budget <= base threads) the AOT turn takes hot and in-pack items only
//    (an in-pack item is a link, no LLVM); "to compile" items join while
//    loading, or when the lazy queue is empty (no extra cost then: the base
//    threads compile all the time anyway). Budget 0 (guest busy): lazy only.
void* Worker(void* arg) {
  const int k = int(reinterpret_cast<intptr_t>(arg));
  const bool base = k < g_base_workers;
  t_slot = k;  // 5j
  {
    char name[32];
    std::snprintf(name, sizeof(name), "WAY3 worker %d", k);
    pthread_set_name_np(pthread_self(), name);  // the profiler knows it (stall dump)
  }
  auto idle_since = std::chrono::steady_clock::now();
  bool aot_turn = false;  // base slots: the next pick is an AOT item
  for (;;) {
    std::vector<uint32_t> batch;
    xps360_aot::Item item;
    bool have_item = false;
    int cpn_mode = 0;     // XPS360 cpn: kind of |batch| (CompileBatch)
    bool cpn_t0 = false;  // XPS360 cpn: fast copies for |batch|
    {
      std::unique_lock<std::mutex> lock(g_queue_lock);
      auto take_aot = [&](int last_class) {
        for (int c = 0; c <= last_class && !have_item; ++c) {
          if (!g_aot[c].empty()) {
            item = g_aot[c].front();
            g_aot[c].pop_front();
            if (c == xps360_aot::kHot) g_aot_hot_pending.erase(item.address);
            have_item = true;
          }
        }
      };
      // XPS360 cpn: lazy batch size (ps5_cpn_lazy_batch), fast copies while
      // the backlog is long (ps5_cpn_tier0), the tier-up and spec queues.
      const int lazy_n = cvars::ps5_cpn_lazy_batch > 0
                             ? std::clamp(int(cvars::ps5_cpn_lazy_batch), 1, int(kBatch))
                             : int(kBatch);
      auto take_lazy = [&] {
        while (!g_queue.empty() && batch.size() < size_t(lazy_n)) {
          batch.push_back(g_queue.front());
          g_queue.pop_front();
        }
      };
      auto take_bg = [&]() {  // XPS360 cpn: tier-up first, then spec
        if (!g_cpn_bg_ok.load(std::memory_order_relaxed)) return;
        while (!g_cpn_up.empty() && batch.size() < kBatch) {
          batch.push_back(g_cpn_up.front());
          g_cpn_up.pop_front();
        }
        if (!batch.empty()) {
          cpn_mode = kCpnUp;
          return;
        }
        while (!g_cpn_spec.empty() && batch.size() < kBatch) {
          batch.push_back(g_cpn_spec.front());
          g_cpn_spec.pop_front();
        }
        if (!batch.empty()) cpn_mode = kCpnSpec;
      };
      for (;;) {
        const bool ready = CacheDecided();
        const int allowed = g_allowed.load(std::memory_order_relaxed);
        const bool live_ok =
            ready && (base ? !(allowed == 0 && g_pause_lazy.load(std::memory_order_relaxed))
                           : k < allowed);
        const bool aot_ok = ready && k < allowed;
        cpn_mode = kCpnNormal;
        cpn_t0 = cvars::ps5_cpn_tier0 &&
                 CpnLiveLocked() > size_t(std::max(0, int(cvars::ps5_cpn_tier0_backlog)));
        if (live_ok) {
          while (!g_hot.empty() && batch.size() < kBatch) {
            batch.push_back(g_hot.front());
            g_hot.pop_front();
          }
          // XPS360 cpn frontier: called from native code right now = hot.
          while (!g_cpn_frontier.empty() && batch.size() < kBatch) {
            batch.push_back(g_cpn_frontier.front());
            g_cpn_frontier.pop_front();
          }
          if (!batch.empty()) break;
        }
        if (!base) {
          if (aot_ok) take_aot(xps360_aot::kCompile);
          if (have_item) break;
          if (live_ok) take_lazy();
          if (!batch.empty()) break;
          if (live_ok) take_bg();  // XPS360 cpn
          if (!batch.empty()) break;
        } else {
          const bool loading = allowed > g_base_workers;
          if (aot_ok && aot_turn) {
            take_aot(loading ? int(xps360_aot::kCompile) : int(xps360_aot::kCached));
          }
          if (have_item) {
            aot_turn = false;
            break;
          }
          if (live_ok) take_lazy();
          if (!batch.empty()) {
            aot_turn = true;
            break;
          }
          if (aot_ok) take_aot(xps360_aot::kCompile);  // nothing lazy: any AOT item
          if (have_item) break;
          if (live_ok) take_bg();  // XPS360 cpn: nothing else waits
          if (!batch.empty()) break;
        }
        if (!base && std::chrono::steady_clock::now() - idle_since > std::chrono::seconds(10)) {
          g_slot_alive[k].store(false);  // under g_queue_lock (Way3SetBudget checks there)
          g_alive.fetch_sub(1);
          return nullptr;
        }
        Phase(kPhIdle);
        g_queue_cv.wait_for(lock, std::chrono::milliseconds(ready ? 1000 : 100));
      }
    }
    if (have_item) {
      Phase(kPhItem, item.address);
      PrecompileItem(item);
    } else {
      Phase(kPhBatch, batch.empty() ? 0 : batch.front());
      if (cpn_mode == kCpnSpec &&
          FlexFreeMiB() < size_t(std::max(0, int(cvars::ps5_cpn_spec_min_free_mib)))) {
        // XPS360 cpn spec: memory first - drop the made-ahead queue.
        size_t left;
        {
          std::lock_guard<std::mutex> lock(g_queue_lock);
          left = g_cpn_spec.size() + batch.size();
          g_cpn_spec.clear();
        }
        g_cpn_spec_stopped.store(true, std::memory_order_relaxed);
        XELOGW("XPS360 cpn: made-ahead (spec) compiles stopped, {} left: flexible memory "
               "{} MiB < ps5_cpn_spec_min_free_mib {}",
               left, FlexFreeMiB(), int(cvars::ps5_cpn_spec_min_free_mib));
      } else {
        CompileBatch(batch, cpn_mode, cpn_mode == kCpnNormal && cpn_t0);
      }
    }
    Phase(kPhIdle);
    idle_since = std::chrono::steady_clock::now();
  }
  return nullptr;
}

bool StartWorker(int k) {
  pthread_attr_t attr;
  pthread_attr_init(&attr);
  pthread_attr_setstacksize(&attr, 16u << 20);
  pthread_t t;
  const bool ok =
      pthread_create(&t, &attr, &Worker, reinterpret_cast<void*>(intptr_t(k))) == 0;
  if (ok) {
    sched_param sp{};
    sp.sched_priority = sched_get_priority_min(SCHED_OTHER);
    pthread_setschedparam(t, SCHED_OTHER, &sp);
    pthread_detach(t);
  }
  pthread_attr_destroy(&attr);
  return ok;
}

// XPS360 cpn meter line (ps5_cpn_meter), every 5 s on the stats thread.
void CpnMeterLine() {
  static uint64_t p_compiled = 0, p_t0 = 0, p_up = 0, p_spec = 0, p_front = 0, p_opt = 0,
                  p_emit = 0, p_link = 0, p_n = 0;
  size_t q_hot, q_front, q_lazy, q_up, q_spec, q_aot = 0, firsts;
  {
    std::lock_guard<std::mutex> lock(g_queue_lock);
    q_hot = g_hot.size();
    q_front = g_cpn_frontier.size();
    q_lazy = g_queue.size();
    q_up = g_cpn_up.size();
    q_spec = g_cpn_spec.size();
    for (int c = 0; c < xps360_aot::kClasses; ++c) q_aot += g_aot[c].size();
    firsts = g_cpn_first.size();
  }
  std::vector<uint32_t> win, all;
  uint64_t src_n[4], src_ms[4];
  {
    std::lock_guard<std::mutex> lock(g_cpn_meter_lock);
    win.swap(g_cpn_ttn_win);
    all = g_cpn_ttn_all;
    for (int i = 0; i < 4; ++i) {
      src_n[i] = g_cpn_ttn_src[i];
      src_ms[i] = g_cpn_ttn_src_ms[i];
    }
  }
  auto pct = [](std::vector<uint32_t>& v) {
    if (v.empty()) return std::string("-");
    std::sort(v.begin(), v.end());
    auto at = [&](double p) { return v[std::min(v.size() - 1, size_t(p * double(v.size())))]; };
    return fmt::format("p50 {} p90 {} p99 {} max {} ms (n {})", at(0.5), at(0.9), at(0.99),
                       v.back(), v.size());
  };
  const uint64_t compiled = g_compiled.load(), t0 = g_cpn_t0_made.load(),
                 up = g_cpn_up_done.load(), spec = g_cpn_spec_done.load();
  const uint64_t fr = g_cpn_front_us.load(), op = g_cpn_opt_us.load(), em = g_cpn_emit_us.load(),
                 li = g_cpn_link_us.load(), n = g_cpn_compiles.load();
  const uint64_t dn = n - p_n;
  auto per = [dn](uint64_t now, uint64_t prev) {
    return dn ? double(now - prev) / 1000.0 / double(dn) : 0.0;
  };
  auto avg = [&](int i) {
    return src_n[i] ? fmt::format("{} ms (n {})", src_ms[i] / src_n[i], src_n[i])
                    : std::string("-");
  };
  const int share10 = xps360_aot::CpnLastShare10();
  XELOGI("XPS360 cpn: +{:.0f} s | native share {} | waiting: hot {} frontier {} lazy {} "
         "fast-copy redo {} made-ahead {} AOT {} | 5 s: +{} native ({} fast copies, {} full "
         "redone, {} made ahead) | LLVM ms per function (5 s, {} compiles): front end {:.1f} "
         "optimize {:.1f} emit {:.1f} link {:.1f} | first use -> native, 5 s: {}; launch: {}; "
         "launch average by first use: JIT call {}, frontier {}, sampled {}; {} seen (used or "
         "made ahead), not native yet | JIT-sampled functions (5 s) {}: native already {}, already queued {}, "
         "sent now {} | frontier sent {} | made-ahead queued {} done {}{} | budget {} alive "
         "{} boost {} background {}",
         double(SteadyMs() - g_cpn_t_start) / 1000.0,
         share10 >= 0 ? fmt::format("{:.0f}%", share10 / 10.0) : std::string("-"), q_hot,
         q_front, q_lazy, q_up, q_spec, q_aot, compiled - p_compiled, t0 - p_t0, up - p_up,
         spec - p_spec, dn, per(fr, p_front), per(op, p_opt), per(em, p_emit), per(li, p_link),
         pct(win), pct(all), avg(0), avg(1), avg(2), firsts, g_cpn_s_all.exchange(0),
         g_cpn_s_native.exchange(0), g_cpn_s_waiting.exchange(0), g_cpn_s_new.exchange(0),
         g_cpn_frontier_sent.load(), g_cpn_spec_queued.load(), spec,
         g_cpn_spec_stopped.load() ? " (stopped: memory)" : "", g_allowed.load(),
         g_alive.load(), g_cpn_boost.load(), g_cpn_bg_ok.load() ? "on" : "held");
  p_compiled = compiled;
  p_t0 = t0;
  p_up = up;
  p_spec = spec;
  p_front = fr;
  p_opt = op;
  p_emit = em;
  p_link = li;
  p_n = n;
}

void* StatsThread(void*) {
  uint64_t last_progress = ~0ull;
  int still = 0;
  for (;;) {
    sleep(5);
    {
      // 5j: compile threads busy (not idle) but nothing finished for 20 s:
      // dump every host thread (profiler_ps5.cc).
      uint64_t progress = g_compiled.load() + g_failed.load() + g_batches.load();
      for (int c = 0; c < xps360_aot::kClasses; ++c) progress += g_aot_done[c].load();
      bool busy = false;
      for (int k = 0; k < kMaxWorkers; ++k) {
        if (g_slot_alive[k].load() && g_wstate[k].phase.load() > kPhIdle) busy = true;
      }
      still = (progress == last_progress && busy) ? still + 1 : 0;
      last_progress = progress;
      if (still == 4) XPS360StallDump("way-3 compile threads made no progress for 20 s");
    }
    std::string top;
    {
      std::lock_guard<std::mutex> lock(g_reasons_lock);
      std::vector<std::pair<uint64_t, std::string>> v;
      for (auto& [r, c] : g_reasons) v.push_back({c, r});
      std::sort(v.rbegin(), v.rend());
      for (size_t k = 0; k < v.size() && k < 6; ++k) {
        top += fmt::format(" {}:{}", v[k].second, v[k].first);
      }
    }
    size_t waiting;
    {
      std::lock_guard<std::mutex> lock(g_queue_lock);
      waiting = g_queue.size();
    }
    XELOGI("WAY3: {} native, {} patched in, {} waiting, {} stay on the JIT "
           "(top reasons:{}), LLVM {:.1f} s total on the PS5 in {} batches, "
           "flexible memory {} MiB free; 7d call cells {}, guard misses {}",
           g_compiled.load(), g_patched.load(), waiting, g_failed.load(), top,
           g_compile_us.load() / 1e6, g_batches.load(), FlexFreeMiB(),
           cvars::ps5_way3_call_cache ? "on" : "off", g_7d_guard_miss.load());
    XELOGI("WAY3 defines: {} native made ahead, {} native from the disk cache, {} compiled "
           "at first call, {} went to the JIT; {:.1f} s defining; code {} KiB; hot "
           "functions queued {}; pack: {} written ({} KiB), {} not kept, {} stale; 5d: {} "
           "made ahead and parked (wait for their define), {} parked went live, {} import "
           "thunks/builtins kept off way 3, {} objects failed the self-check",
           g_def_ready.load(), g_def_cached.load(), g_def_compiled.load(), g_def_jit.load(),
           g_def_us.load() / 1e6, g_slab_used_kib.load(), g_hot_count.load(),
           g_pack_written_funcs.load(), g_pack_written.load() >> 10, g_pack_dropped.load(),
           g_pack_stale.load(), g_parked_count.load(), g_published_late.load(),
           g_aot_extern.load(), g_obj_check_bad.load());
    // 5c: the pack, every 5 s (before, the writer never logged, so runs
    // looked like nothing was kept).
    if (!g_cache_root.empty()) {
      size_t pending;
      bool closed;
      {
        std::lock_guard<std::mutex> lock(g_pack_wlock);
        pending = g_pack_pending.size();
        closed = g_pack_closed;
      }
      const PackIndex* index = g_pack_index.load(std::memory_order_acquire);
      const uint64_t hits = g_pack_hits.load();
      XELOGI("W3CACHE: {}; written this launch {} records, {} KiB (cap {} MiB), {} KiB "
             "waiting{}; links from the pack {} (first call {}, AOT {}, lazy {}; {:.0f} us "
             "each), {} not in the pack, {} stale, {} bad; {} double compiles skipped, {} "
             "manifest-hot moved up",
             index ? fmt::format("pack {} functions at open ({} KiB){}", index->size(),
                                 g_pack_bytes_at_open.load() >> 10,
                                 g_pack_refused.load() ? ", REFUSED by the self-check" : "")
                   : std::string("pack not open yet"),
             g_pack_written_funcs.load(), g_pack_written.load() >> 10, g_pack_write_cap >> 20,
             pending >> 10, closed ? ", nothing more kept this launch" : "", hits,
             g_def_cached.load(), g_aot_loaded.load(), g_lazy_cached.load(),
             hits ? double(g_pack_link_us.load()) / double(hits) : 0.0,
             g_pack_misses.load(), g_pack_stale.load(), g_pack_bad.load(),
             g_build_raced.load(), g_aot_hot_promoted.load());
    }
    if (cvars::ps5_cpn_meter) CpnMeterLine();  // XPS360 cpn
  }
  return nullptr;
}
}  // namespace way3tier

// 5j: the stall dump's way-3 part (profiler_ps5.cc XPS360StallDump).
extern "C" uintptr_t XPS360Way3JitLockHolder(uint64_t* held_ms, uint32_t* phase) {
  using namespace way3tier;
  const uintptr_t holder = g_jit_holder.load(std::memory_order_relaxed);
  *phase = g_jit_phase.load(std::memory_order_relaxed);
  *held_ms = holder ? (__builtin_ia32_rdtsc() - g_jit_since.load()) / 1596000ull : 0;
  return holder;
}
extern "C" void XPS360Way3DumpState() {
  using namespace way3tier;
  const uint64_t now = __builtin_ia32_rdtsc();
  std::string line;
  for (int k = 0; k < kMaxWorkers; ++k) {
    if (!g_slot_alive[k].load()) continue;
    const uint32_t ph = g_wstate[k].phase.load();
    line += fmt::format(" [{}: {} {:08X} {} ms]", k, ph < kPhCount ? kPhaseNames[ph] : "?",
                        g_wstate[k].address.load(),
                        (now - g_wstate[k].since.load()) / 1596000ull);
  }
  auto probe = [](std::mutex& m) {
    if (!m.try_lock()) return "held";
    m.unlock();
    return "free";
  };
  XELOGW("XPS360 5j way 3: workers{}; locks: queue {}, attach {}, build {}, hosts {}, "
         "pack {}; parked {}, published late {}, patched {}",
         line, probe(g_queue_lock), probe(g_attach_lock), probe(g_build_lock),
         probe(g_hosts_lock), probe(g_pack_wlock), g_parked_count.load(),
         g_published_late.load(), g_patched.load());
}

extern "C" void XPS360Way3Hot(uint32_t address) {
  using namespace way3tier;
  // 5j: way 3 off (ps5_way3=false): no processor here, nothing to queue.
  if (!address || !g_processor || !g_jit) return;
  // XPS360 cpn meter: what a function sampled on the JIT is waiting for.
  const bool meter = cvars::ps5_cpn_meter;
  if (meter) g_cpn_s_all.fetch_add(1, std::memory_order_relaxed);
  // 5b: native code made ahead but not patched in yet goes through the queue.
  if (Lookup(address) && IsAttached(address)) {
    if (meter) g_cpn_s_native.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  if (!Translatable(g_processor->LookupFunction(address))) return;
  {
    std::lock_guard<std::mutex> lock(g_queue_lock);
    if (g_hot_seen[address]) {
      if (meter) g_cpn_s_waiting.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    g_hot_seen[address] = true;
    g_hot.push_back(address);
    CpnNoteFirstLocked(address, 2);  // XPS360 cpn meter
  }
  if (meter) g_cpn_s_new.fetch_add(1, std::memory_order_relaxed);
  g_hot_count.fetch_add(1, std::memory_order_relaxed);
  g_queue_cv.notify_one();
}

// XPS360 cpn spec (ps5_cpn_spec_queue): the 6c read-ahead / bulk JIT-compiled
// |address| ahead of its first call (kernel/xps360_6c.inc); way 3 takes it
// when nothing else waits. Cheap when off (one test).
extern "C" void XPS360Way3Spec(uint32_t address) {
  using namespace way3tier;
  if (!cvars::ps5_cpn_spec_queue || !address || !g_jit ||
      g_cpn_spec_stopped.load(std::memory_order_relaxed)) {
    return;
  }
  if (Lookup(address)) return;
  {
    std::lock_guard<std::mutex> lock(g_queue_lock);
    if (!g_cpn_spec_seen.insert(address).second) return;
    g_cpn_spec.push_back(address);
    CpnNoteFirstLocked(address, 3);
  }
  g_cpn_spec_queued.fetch_add(1, std::memory_order_relaxed);
  if (g_cpn_bg_ok.load(std::memory_order_relaxed)) g_queue_cv.notify_one();
}

// Crash tool: the guest function a way-3 host address belongs to (nearest
// compiled start below it, within 256 KiB), else 0. try_lock: called from a
// fault handler.
extern "C" uint32_t XPS360Way3GuestForHost(uint64_t host) {
  using namespace way3tier;
  if (!g_hosts_lock.try_lock()) return 0;
  uint32_t guest = 0;
  auto it = g_hosts.upper_bound(host);
  if (it != g_hosts.begin()) {
    --it;
    if (host - it->first < 0x40000) guest = it->second;
  }
  g_hosts_lock.unlock();
  return guest;
}

extern "C" uint64_t XPS360Way3NativeFor(uint32_t guest) {
  return uint64_t(way3tier::Lookup(guest));
}
extern "C" uint32_t XPS360Way3HostStart(uint64_t host, uint64_t* start) {
  using namespace way3tier;
  if (!g_hosts_lock.try_lock()) return 0;
  uint32_t guest = 0;
  auto it = g_hosts.upper_bound(host);
  if (it != g_hosts.begin()) {
    --it;
    if (host - it->first < 0x40000) {
      guest = it->second;
      *start = it->first;
    }
  }
  g_hosts_lock.unlock();
  return guest;
}

// Starts the tier: LLVM set up, workers on 16 MiB stacks, the define hook.
namespace way3tier {
// ---------------------------------------------------------------------------
// Run 80 (step C): LLVM code packed into big slabs instead of 16 KiB pages
// per allocation, so functions can be compiled one at a time (no page waste).
// Code slab = one shared-memory object mapped twice, as Edge's JIT code cache:
// LLVM writes through the RW view, the CPU runs the RX view.
class SlabMemoryManager : public llvm::jitlink::JITLinkMemoryManager {
 public:
  void allocate(const llvm::jitlink::JITLinkDylib*, llvm::jitlink::LinkGraph& G,
                OnAllocatedFunction OnAllocated) override {
    llvm::jitlink::BasicLayout BL(G);
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& [group, seg] : BL.segments()) {
      const size_t size = seg.ContentSize + size_t(seg.ZeroFillSize);
      const size_t align = std::max<size_t>(seg.Alignment.value(), 16);
      const bool writable = (static_cast<int>(group.getMemProt()) &
                             static_cast<int>(llvm::orc::MemProt::Write)) != 0;
      uint8_t* exec = nullptr;
      uint8_t* work = nullptr;
      if (!Take(writable ? data_ : code_, size, align, writable, exec, work)) {
        OnAllocated(llvm::make_error<llvm::StringError>("way3 slab: out of memory",
                                                        llvm::inconvertibleErrorCode()));
        return;
      }
      std::memset(work, 0, size);
      seg.Addr = llvm::orc::ExecutorAddr::fromPtr(exec);
      seg.WorkingMem = reinterpret_cast<char*>(work);
    }
    if (auto err = BL.apply()) {
      OnAllocated(std::move(err));
      return;
    }
    OnAllocated(std::make_unique<InFlight>(G));
  }
  void deallocate(std::vector<FinalizedAlloc> allocs,
                  OnDeallocatedFunction OnDeallocated) override {
    for (auto& a : allocs) a.release();  // slabs are never given back
    OnDeallocated(llvm::Error::success());
  }
  size_t used_kib() const { return used_ >> 10; }

 private:
  struct Slab {
    uint8_t* exec = nullptr;
    uint8_t* work = nullptr;
    size_t size = 0, used = 0;
  };
  class InFlight : public InFlightAlloc {
   public:
    explicit InFlight(llvm::jitlink::LinkGraph& G) : actions_(std::move(G.allocActions())) {
      for (auto& sec : G.sections()) {
        for (auto* b : sec.blocks()) {
          addr_ = b->getAddress();
          return;
        }
      }
    }
    void finalize(OnFinalizedFunction OnFinalized) override {
      std::atomic_thread_fence(std::memory_order_seq_cst);
      auto deallocs = llvm::orc::shared::runFinalizeActions(actions_);
      if (!deallocs) {
        OnFinalized(deallocs.takeError());
        return;
      }
      OnFinalized(FinalizedAlloc(addr_ ? addr_ : llvm::orc::ExecutorAddr(16)));
    }
    void abandon(OnAbandonedFunction OnAbandoned) override {
      OnAbandoned(llvm::Error::success());
    }

   private:
    llvm::orc::shared::AllocActions actions_;
    llvm::orc::ExecutorAddr addr_;
  };
  static constexpr size_t kSlabSize = 32u << 20;
  bool Take(Slab& slab, size_t size, size_t align, bool writable, uint8_t*& exec,
            uint8_t*& work) {
    size_t at = (slab.used + align - 1) & ~(align - 1);
    if (!slab.exec || at + size > slab.size) {
      if (!NewSlab(slab, std::max(kSlabSize, size + align), writable)) return false;
      at = 0;
    }
    exec = slab.exec + at;
    work = slab.work + at;
    slab.used = at + size;
    used_ += size;
    g_slab_used_kib.store(used_ >> 10, std::memory_order_relaxed);
    return true;
  }
  bool NewSlab(Slab& slab, size_t size, bool writable) {
    size = (size + 0xFFFF) & ~size_t(0xFFFF);
    if (writable) {
      void* m = xe::memory::AllocFixed(nullptr, size, xe::memory::AllocationType::kReserveCommit,
                                       xe::memory::PageAccess::kReadWrite);
      if (!m) return false;
      slab = {static_cast<uint8_t*>(m), static_cast<uint8_t*>(m), size, 0};
      return true;
    }
    auto handle = xe::memory::CreateFileMappingHandle(
        fmt::format("xps360_way3_{}", slabs_++), size,
        xe::memory::PageAccess::kExecuteReadWrite, true);
    if (handle == xe::memory::kFileMappingHandleInvalid) return false;
    void* exec = xe::memory::MapFileView(handle, nullptr, size,
                                         xe::memory::PageAccess::kExecuteReadOnly, 0);
    void* work = xe::memory::MapFileView(handle, nullptr, size,
                                         xe::memory::PageAccess::kReadWrite, 0);
    if (!exec || !work) return false;
    slab = {static_cast<uint8_t*>(exec), static_cast<uint8_t*>(work), size, 0};
    XELOGI("WAY3: code slab {} at {} ({} MiB)", slabs_ - 1, exec, size >> 20);
    return true;
  }
  std::mutex mutex_;
  Slab code_, data_;
  size_t used_ = 0;
  int slabs_ = 0;
};
SlabMemoryManager* g_slabs = nullptr;

// ---------------------------------------------------------------------------
// Step C: the processor asks way 3 before the JIT. 5b: native code made ahead
// (AOT) is used at once; else the pack's object is linked now (no lowering);
// strict mode compiles now; otherwise the JIT runs it this time.
bool g_no_jit = false;

bool DefineNative(xe::cpu::Processor* processor, xe::cpu::GuestFunction* function) {
  if (!Translatable(function)) return false;
  const auto t0 = std::chrono::steady_clock::now();
  const uint32_t address = function->address();
  bool ready = false, hit = false;
  // 5d: Translatable (checked above) = parked AOT code may go live now.
  NativeFunc* fn = Ready(address, true);
  if (fn) {
    ready = true;
  } else if ((fn = LoadFromPack(address))) {
    hit = true;
  }
  // Strict (ps5_way3_no_jit): compile now when the cache has nothing.
  if (!fn && g_no_jit) fn = BuildNative(function->module(), address, 0, true, hit);
  if (!fn) {
    g_def_jit.fetch_add(1, std::memory_order_relaxed);
    return false;  // the JIT runs it this time; the background compiles + caches it
  }
  // The door is this function's code: never patch it later (Attach).
  MarkAttached(address);
  void* door = nullptr;
  if (!PlaceDoor(function, fn, door)) {
    g_def_jit.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  static_cast<xe::cpu::backend::x64::X64Function*>(function)->Setup(
      static_cast<uint8_t*>(door), g_last_door_size, 0);
  (ready ? g_def_ready : hit ? g_def_cached : g_def_compiled)
      .fetch_add(1, std::memory_order_relaxed);
  g_def_us.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count()),
                     std::memory_order_relaxed);
  return true;
}
}  // namespace way3tier

// --- 5b: the AOT side's calls (app_ps5/xps360_aot.h) -------------------------
namespace xps360_aot {
bool Way3Running() { return way3tier::g_jit != nullptr; }
int Way3BaseWorkers() { return way3tier::g_base_workers; }
size_t Way3FlexFreeMiB() { return way3tier::FlexFreeMiB(); }

void Way3CacheDecided() {
  way3tier::g_cache_state.store(1, std::memory_order_release);
  way3tier::g_queue_cv.notify_all();
}

bool Way3OpenCache(uint64_t xex_hash, uint64_t build_id, uint32_t write_cap_mib,
                   uint32_t max_mib, std::string* line) {
  using namespace way3tier;
  auto fail = [&](const std::string& why) {
    *line = "W3CACHE: not used (" + why + "); compiled code is not kept this launch";
    ClosePackWrites();
    Way3CacheDecided();
    return false;
  };
  if (g_cache_root.empty()) {
    *line = "W3CACHE: off (ps5_way3_cache = false)";
    Way3CacheDecided();
    return false;
  }
  if (g_pack_index.load()) {
    *line = "W3CACHE: already open " + g_pack_path;
    return true;
  }
  const auto t0 = std::chrono::steady_clock::now();
  g_pack_write_cap = uint64_t(std::max<uint32_t>(write_cap_mib, 16)) << 20;
  g_pack_max = uint64_t(std::max<uint32_t>(max_mib, 64)) << 20;
  const uint64_t key = PackKey();
  const std::string dir = fmt::format("{}/v3/{:016X}", g_cache_root, xex_hash);
  MakeDirs(dir);
  g_pack_path = fmt::format("{}/{:016X}-{:016X}.w3pack", dir, build_id, key);
  const int fd = ::open(g_pack_path.c_str(), O_RDWR | O_CREAT, 0666);
  if (fd < 0) return fail(fmt::format("open {} errno {}", g_pack_path, errno));
  struct stat st {};
  fstat(fd, &st);
  const uint64_t size = uint64_t(st.st_size);
  auto index = std::make_unique<PackIndex>();
  uint64_t good = kPackHeader, cut = 0;
  bool fresh = false;
  std::string refused;  // 5d: why an existing pack was not used
  size_t checked = 0;
  uint8_t hdr[kPackHeader] = {};
  const bool header_ok =
      size >= kPackHeader && ::pread(fd, hdr, kPackHeader, 0) == ssize_t(kPackHeader) &&
      PGet<uint32_t>(hdr) == kPackMagic && PGet<uint32_t>(hdr + 4) == kPackVersion &&
      PGet<uint64_t>(hdr + 8) == xex_hash && PGet<uint64_t>(hdr + 16) == build_id &&
      PGet<uint64_t>(hdr + 24) == key && PGet<uint32_t>(hdr + 60) == XXH32(hdr, 60, 0);
  if (header_ok) {
    PackReader r;
    r.fd = fd;
    r.file_size = size;
    uint64_t at = kPackHeader;
    bool abi_seen = false;
    while (at + kRecHead <= size) {
      const uint8_t* h = r.At(at, kRecHead);
      if (!h || PGet<uint32_t>(h) != kRecMagic || XXH32(h, 28, 0) != PGet<uint32_t>(h + 28)) {
        break;
      }
      PackEntry e;
      const uint32_t address = PGet<uint32_t>(h + 4);
      e.end = PGet<uint32_t>(h + 8);
      e.size = PGet<uint32_t>(h + 12);
      e.hash = PGet<uint64_t>(h + 16);
      e.crc = PGet<uint32_t>(h + 24);
      e.offset = at + kRecHead;
      if (!e.size || e.size > kMaxObject || at + kRecHead + Padded(e.size) > size) break;
      const uint8_t* o = r.At(e.offset, e.size);
      if (!o || XXH32(o, e.size, 0) != e.crc) break;
      if (!abi_seen) {
        // 5d: the first record is the ABI table of the process that made it.
        if (address != 0) {
          refused = "no ABI record (old format)";
          break;
        }
        abi_seen = true;
        const std::string why =
            AbiMismatch(std::string(reinterpret_cast<const char*>(o), e.size));
        if (!why.empty()) {
          refused = "ABI: " + why;
          break;
        }
      } else {
        std::string why;
        if (address == 0 || address - kBase >= 0x10000000u) {
          refused = fmt::format("record at {:08X} outside the native table", address);
          break;
        }
        if (!CheckObject(reinterpret_cast<const char*>(o), e.size, address, &why)) {
          refused = fmt::format("object {:08X}: {}", address, why);
          break;
        }
        ++checked;
        (*index)[address] = e;  // a later record of the same address wins
      }
      at += kRecHead + Padded(e.size);
    }
    if (!abi_seen && refused.empty() && at > kPackHeader) refused = "no ABI record";
    good = at;
    cut = size - at;
    if (refused.empty() && !abi_seen) {
      // Only a header (made, never written to): add the ABI record now.
      refused = "empty pack";
    }
  }
  if (!header_ok || !refused.empty()) {
    if (header_ok && refused != "empty pack") {
      XELOGW("W3CACHE: pack {} refused ({}); it starts again empty", g_pack_path, refused);
    }
    index->clear();
    fresh = true;
    cut = size;
    std::memset(hdr, 0, sizeof(hdr));
    PSet<uint32_t>(hdr, kPackMagic);
    PSet<uint32_t>(hdr + 4, kPackVersion);
    PSet<uint64_t>(hdr + 8, xex_hash);
    PSet<uint64_t>(hdr + 16, build_id);
    PSet<uint64_t>(hdr + 24, key);
    PSet<uint64_t>(hdr + 32, uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
                                          std::chrono::system_clock::now().time_since_epoch())
                                          .count()));
    PSet<uint32_t>(hdr + 60, XXH32(hdr, 60, 0));
    if (ftruncate(fd, 0) != 0 || ::pwrite(fd, hdr, kPackHeader, 0) != ssize_t(kPackHeader)) {
      ::close(fd);
      return fail(fmt::format("header write errno {}", errno));
    }
    // 5d: the ABI record first.
    std::vector<uint8_t> abi;
    const std::string text = AbiText();
    MakeRecord(0, 0, 0, text.data(), text.size(), &abi);
    if (::pwrite(fd, abi.data(), abi.size(), off_t(kPackHeader)) != ssize_t(abi.size())) {
      ::close(fd);
      return fail(fmt::format("ABI record write errno {}", errno));
    }
    good = kPackHeader + abi.size();
  } else {
    if (cut && ftruncate(fd, off_t(good)) != 0) {
      ::close(fd);
      return fail(fmt::format("cutting a torn tail failed, errno {}", errno));
    }
  }
  ::close(fd);
  g_pack_rfd = ::open(g_pack_path.c_str(), O_RDONLY);
  // XPS360 6p: no O_APPEND - the writer gives every write its offset
  // (g_pack_size), so the write helper can take them.
  g_pack_wfd = ::open(g_pack_path.c_str(), O_WRONLY);
  if (g_pack_rfd < 0 || g_pack_wfd < 0) {
    return fail(fmt::format("reopen errno {}", errno));
  }
  g_pack_size = good;
  g_pack_bytes_at_open.store(good);
  const size_t functions = index->size();
  g_pack_index.store(index.release(), std::memory_order_release);
  {
    std::lock_guard<std::mutex> lock(g_pack_wlock);
    g_pack_writing = true;  // records made before the open are in g_pack_pending
  }
  pthread_t t;
  if (pthread_create(&t, nullptr, &PackWriter, nullptr) == 0) {
    pthread_detach(t);
    g_pack_wcv.notify_one();
  } else {
    ClosePackWrites();
  }
  if (pthread_create(&t, nullptr, &RemoveOldCaches, new std::string(g_pack_path)) == 0) {
    pthread_detach(t);
  }
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
  *line = fmt::format(
      "W3CACHE: {} {}: {} functions, {:.1f} MiB, read in {} ms{}; this launch writes up to "
      "{} MiB, the pack stops at {} MiB; key {:016X} ({}; 5p: helpers bound by name, "
      "tier_call now at {:x}, page table at {:x}); 5d self-check: ABI table {} "
      "entries {}, {} objects checked{}",
      fresh ? "new pack" : "pack", g_pack_path, functions, good / 1048576.0, ms,
      cut ? fmt::format(" ({} bytes {} cut)", cut, fresh ? "of another build/format" : "torn")
          : std::string(),
      g_pack_write_cap >> 20, g_pack_max >> 20, key, XPS360_W3_CODEGEN_TEXT,
      uint64_t(&xps360_way3_tier_call),
      uint64_t(&g_pages[0]), AbiTable().size(), fresh ? "written" : "match", checked,
      refused.empty() || refused == "empty pack" ? std::string()
                                                 : " - old pack refused: " + refused);
  Way3CacheDecided();
  return true;
}

void Way3CacheFunctions(std::vector<CacheFunc>* out) {
  out->clear();
  const auto* index = way3tier::g_pack_index.load(std::memory_order_acquire);
  if (!index) return;
  out->reserve(index->size());
  for (const auto& [address, e] : *index) out->push_back({address, e.end, e.hash});
}

bool Way3CacheHas(uint32_t address) {
  const auto* index = way3tier::g_pack_index.load(std::memory_order_acquire);
  return index && index->count(address) != 0;
}

// 5r: prepare on add (xps360_prepare.cc).
void Way3SetPrepareOnly(bool on) { way3tier::g_prepare_only.store(on); }
std::string Way3PackKeyText() { return fmt::format("{:016X}", way3tier::PackKey()); }
bool Way3FlushPack(int timeout_ms, bool* closed) {
  using namespace way3tier;
  const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  for (;;) {
    bool empty, shut;
    {
      std::lock_guard<std::mutex> lock(g_pack_wlock);
      empty = g_pack_pending.empty();
      shut = g_pack_closed;
      if (!empty) g_pack_wcv.notify_one();
    }
    if (closed) *closed = shut;
    if (shut) return empty;
    if (empty && g_pack_inflight.load() == 0) return true;
    if (std::chrono::steady_clock::now() >= until) return false;
    usleep(20000);
  }
}
uint64_t Way3PreparePackFunctions() { return way3tier::g_prepare_in_pack.load(); }

void Way3QueueAot(const std::vector<Item>& items) {
  using namespace way3tier;
  {
    std::lock_guard<std::mutex> lock(g_queue_lock);
    for (const Item& it : items) {
      const int c = it.klass < kClasses ? it.klass : kCompile;
      g_aot[c].push_back(it);
      if (c == kHot) g_aot_hot_pending.insert(it.address);
      g_aot_queued[c].fetch_add(1, std::memory_order_relaxed);
    }
  }
  g_queue_cv.notify_all();
}

void Way3SetBudget(int allowed, bool pause_lazy, uint32_t min_free_mib) {
  using namespace way3tier;
  allowed = std::clamp(allowed, 0, kMaxWorkers);
  g_allowed.store(allowed, std::memory_order_relaxed);
  g_pause_lazy.store(pause_lazy, std::memory_order_relaxed);
  // Extra threads for the slots now allowed, while there is work and memory
  // (16 MiB stack + LLVM's working set per thread).
  size_t free_mib = allowed > g_base_workers ? FlexFreeMiB() : 0;
  for (int k = g_base_workers; k < allowed; ++k) {
    {
      std::lock_guard<std::mutex> lock(g_queue_lock);
      if (g_slot_alive[k].load()) continue;
      bool work = !g_hot.empty() || !g_queue.empty();
      for (int c = 0; c < kClasses; ++c) work = work || !g_aot[c].empty();
      // XPS360 cpn: the frontier always; tier-up / spec when the pacer allows.
      work = work || !g_cpn_frontier.empty() ||
             (g_cpn_bg_ok.load() && (!g_cpn_up.empty() || !g_cpn_spec.empty()));
      if (!work || free_mib < size_t(min_free_mib) + 64) break;
      g_slot_alive[k].store(true);
      g_alive.fetch_add(1);
    }
    if (!StartWorker(k)) {
      std::lock_guard<std::mutex> lock(g_queue_lock);
      g_slot_alive[k].store(false);
      g_alive.fetch_sub(1);
      break;
    }
    free_mib -= 64;
  }
  g_queue_cv.notify_all();
}

// XPS360 cpn: from the pacer (xps360_precompile.cc), every 250 ms.
void Way3CpnPace(bool background_ok, int boost) {
  using namespace way3tier;
  const bool was = g_cpn_bg_ok.exchange(background_ok, std::memory_order_relaxed);
  g_cpn_boost.store(boost, std::memory_order_relaxed);
  if (background_ok && !was) g_queue_cv.notify_all();
}
size_t Way3CpnBacklog() {
  using namespace way3tier;
  std::lock_guard<std::mutex> lock(g_queue_lock);
  return CpnLiveLocked();
}

void Way3GetStats(Way3Stats* out) {
  using namespace way3tier;
  *out = Way3Stats();
  for (int c = 0; c < kClasses; ++c) {
    out->queued[c] = g_aot_queued[c].load();
    out->done[c] = g_aot_done[c].load();
  }
  out->loaded = g_aot_loaded.load();
  out->compiled = g_aot_compiled.load();
  out->already = g_aot_already.load();
  out->failed = g_aot_failed.load();
  {
    std::lock_guard<std::mutex> lock(g_queue_lock);
    out->live_waiting = g_queue.size() + g_hot.size() + g_cpn_frontier.size();  // + cpn
  }
  out->def_ready = g_def_ready.load();
  out->def_cached = g_def_cached.load();
  out->def_jit = g_def_jit.load();
  if (const auto* index = g_pack_index.load(std::memory_order_acquire)) {
    out->pack_functions = index->size();
  }
  out->pack_bytes = g_pack_bytes_at_open.load();
  out->pack_written_functions = g_pack_written_funcs.load();
  out->pack_written_bytes = g_pack_written.load();
  out->pack_dropped = g_pack_dropped.load();
  out->pack_stale = g_pack_stale.load();
  out->alive = g_alive.load();
  out->allowed = g_allowed.load();
  out->extern_skipped = g_aot_extern.load();
  out->parked = g_parked_count.load();
  out->published_late = g_published_late.load();
  out->pack_refused = g_pack_refused.load();
}
}  // namespace xps360_aot

void XPS360StartWay3Tier(xe::cpu::Processor* processor, int workers,
                         const std::string& cache_dir, bool no_jit) {
  using namespace way3tier;
  g_processor = processor;
  g_frsqrte_helper =
      static_cast<xe::cpu::backend::x64::X64Backend*>(processor->backend())->frsqrtefp_helper;
  g_vrsqrte_helper = static_cast<xe::cpu::backend::x64::X64Backend*>(
                         processor->backend())->vrsqrtefp_scalar_helper;
  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();
  auto jtmb = llvm::orc::JITTargetMachineBuilder::detectHost();
  if (!jtmb) {
    XELOGE("WAY3: host detection failed: {}", ErrText(jtmb.takeError()));
    return;
  }
  jtmb->setCPU("x86-64-v3");
  {
    // Run 64: LLVM's tail merging (BranchFolder::mergeCommonTails) crashed in
    // cloneMergedMemRefs on GTA IV 82901480, on the PS5 build only (the PC's
    // llc 18.1.8 compiles the same IR). Off: it only saves code size.
    // Set directly: ParseCommandLineOptions exits the app on any error.
    auto& opts = llvm::cl::getRegisteredOptions();
    auto it = opts.find("enable-tail-merge");
    if (it != opts.end()) {
      it->second->addOccurrence(0, "enable-tail-merge", "false");
      XELOGI("WAY3: LLVM tail merging off");
    } else {
      XELOGW("WAY3: LLVM option enable-tail-merge not found");
    }
  }
  g_jtmb = std::make_unique<llvm::orc::JITTargetMachineBuilder>(*jtmb);
  g_slabs = new SlabMemoryManager();
  auto jit = llvm::orc::LLJITBuilder()
                 .setCompileFunctionCreator(
                     [](llvm::orc::JITTargetMachineBuilder b)
                         -> llvm::Expected<std::unique_ptr<llvm::orc::IRCompileLayer::IRCompiler>> {
                       auto tm = b.createTargetMachine();
                       if (!tm) return tm.takeError();
                       return std::make_unique<llvm::orc::TMOwningSimpleCompiler>(
                           std::move(*tm), nullptr);
                     })
                 .setJITTargetMachineBuilder(std::move(*jtmb))
                 .setLinkProcessSymbolsByDefault(false)
                 .setProcessSymbolsJITDylibSetup(
                     [](llvm::orc::LLJIT& j) -> llvm::Expected<llvm::orc::JITDylibSP> {
                       return &j.getExecutionSession().createBareJITDylib(
                           "<Process Symbols>");
                     })
                 .setPlatformSetUp(llvm::orc::setUpInactivePlatform)
            // Run 43: no EH-frame registration (the PS5's __register_frame
            // faulted in JITLink finalize); way-3 code is never unwound.
            .setObjectLinkingLayerCreator(
                [](llvm::orc::ExecutionSession& es, const llvm::Triple&)
                    -> llvm::Expected<std::unique_ptr<llvm::orc::ObjectLayer>> {
                  return std::make_unique<llvm::orc::ObjectLinkingLayer>(
                      es, *way3tier::g_slabs);
                })
                 .create();
  if (!jit) {
    XELOGE("WAY3: LLJIT failed: {}", ErrText(jit.takeError()));
    return;
  }
  // 5b: the pack opens once the game's XEX is hashed (xps360_precompile.cc);
  // until then the threads hold the lazy queue (at most 3 s after the first
  // JIT define), so a function in the pack is linked, not compiled again.
  g_cache_root = cache_dir;
  g_no_jit = no_jit;
  if (cache_dir.empty()) {
    ClosePackWrites();
    g_cache_state.store(1);
  } else {
    g_cache_state.store(0);
  }
  g_base_workers = std::clamp(workers, 1, kMaxWorkers);
  g_allowed.store(g_base_workers);
  // 5p: the helpers' names, bound to this process for every object linked.
  if (auto err = DefineAbiSymbols(**jit)) {
    XELOGE("WAY3: w3abi symbols not defined: {}", ErrText(std::move(err)));
    return;
  }
  g_jit = std::move(*jit);
  for (int k = 0; k < g_base_workers; ++k) {
    g_slot_alive[k].store(true);
    g_alive.fetch_add(1);
    if (!StartWorker(k)) {
      g_slot_alive[k].store(false);
      g_alive.fetch_sub(1);
    }
  }
  pthread_t t;
  if (pthread_create(&t, nullptr, &StatsThread, nullptr) == 0) pthread_detach(t);
  xe::cpu::native::way3_defined_hook = &OnDefined;
  // 5b: always asked first: native code made ahead, or the pack's.
  xe::cpu::native::way3_define_hook = &DefineNative;
  xe::cpu::native::way3_unload_hook = &way3tier::OnModuleUnload;  // XPS360 fcr2 hook
  XELOGI("WAY3: {} - cache {}",
         no_jit ? "strict: no JIT (every function compiled before it first runs)"
                : "functions made ahead or in the cache are native from their first call; "
                  "new ones run on the JIT once while LLVM compiles them",
         cache_dir.empty() ? std::string("off")
                           : cache_dir + "/v3/<xex>/<build>-<llvm key>.w3pack (opens once the "
                                         "game is known)");
  XELOGI("WAY3: tier on - the JIT runs first, {} workers compile every "
         "function with LLVM on the PS5 and swap it in (more while loading: AOT budget)",
         g_base_workers);
  XELOGI("XPS360 cpn: meter {}, frontier {} (after {} calls), made-ahead queue {} (stops "
         "under {} MiB), lazy batch {}, LLVM level O{}, fast copies {} (backlog > {})",
         cvars::ps5_cpn_meter ? "on" : "off", cvars::ps5_cpn_frontier ? "ON" : "off",
         std::clamp(int(cvars::ps5_cpn_frontier_calls), 1, 254),
         cvars::ps5_cpn_spec_queue ? "ON" : "off", int(cvars::ps5_cpn_spec_min_free_mib),
         cvars::ps5_cpn_lazy_batch > 0 ? std::clamp(int(cvars::ps5_cpn_lazy_batch), 1, 8) : 8,
         std::clamp(int(cvars::ps5_cpn_opt), 1, 3), cvars::ps5_cpn_tier0 ? "ON" : "off",
         int(cvars::ps5_cpn_tier0_backlog));
}

//=============================================================================
// Way-3 self-test (run 43): Edge's PowerPC instruction tests on the console.
// tools/build-ppctests.py makes /data/xps360/ppctests (bins + tests.txt). Every
// test runs twice from the same inputs: through Edge's JIT (the reference) and
// through way 3 (LLVM on the PS5). Each register/memory result is compared
// with the expected value; the log lists every test way 3 gets wrong (with
// the JIT's answer beside it) and why the untranslated ones stay out.
//=============================================================================
namespace selftest {
struct Test {
  std::string label;
  uint32_t offset = 0;
  std::vector<std::pair<std::string, std::string>> in, out, min, mout;
};
struct File {
  std::string name;
  uint32_t size = 0;
  std::vector<Test> tests;
};

bool ParseBytes(const std::string& text, std::vector<uint8_t>& bytes) {
  std::string hex;
  for (char c : text) {
    if (std::isxdigit(uint8_t(c))) hex += c;
  }
  if (hex.size() & 1) return false;
  for (size_t i = 0; i < hex.size(); i += 2) {
    bytes.push_back(uint8_t(std::stoul(hex.substr(i, 2), nullptr, 16)));
  }
  return true;
}

void SetInputs(xe::Memory* memory, GuestCtx* ctx, const Test& t) {
  for (auto& [reg, value] : t.in) ctx->SetRegFromString(reg.c_str(), value.c_str());
  for (auto& [addr, bytes_text] : t.min) {
    std::vector<uint8_t> bytes;
    if (ParseBytes(bytes_text, bytes)) {
      std::memcpy(memory->TranslateVirtual(uint32_t(std::stoull(addr, nullptr, 16))),
                  bytes.data(), bytes.size());
    }
  }
}

// "" when all match, else the first mismatch as text.
std::string Check(xe::Memory* memory, GuestCtx* ctx, const Test& t) {
  for (auto& [reg, value] : t.out) {
    std::string actual;
    if (!ctx->CompareRegWithString(reg.c_str(), value.c_str(), actual)) {
      return fmt::format("{} = {} (want {})", reg, actual, value);
    }
  }
  for (auto& [addr, bytes_text] : t.mout) {
    std::vector<uint8_t> want;
    if (!ParseBytes(bytes_text, want)) continue;
    const uint32_t a = uint32_t(std::stoull(addr, nullptr, 16));
    const uint8_t* got = memory->TranslateVirtual(a);
    if (std::memcmp(got, want.data(), want.size()) != 0) {
      return fmt::format("memory {:08X} differs", a);
    }
  }
  return "";
}

void ResetFpu(xe::cpu::Processor* processor, GuestCtx* ctx) {
  _mm_setcsr(xe::cpu::backend::x64::DEFAULT_FPU_MXCSR);
  auto* backend = static_cast<xe::cpu::backend::x64::X64Backend*>(processor->backend());
  auto* bctx = backend->BackendContextForGuestContext(ctx);
  bctx->flags &= ~((1U << xe::cpu::backend::x64::kX64BackendMXCSRModeBit) |
                   (1U << xe::cpu::backend::x64::kX64BackendHasReserveBit));
}

// A test that faults (JIT or way 3) is recorded and the run goes on: the
// fault is diverted to a thunk that jumps back to the test loop.
std::atomic<jmp_buf*> g_recover{nullptr};
pthread_t g_thread;
uint64_t g_fault_pc = 0, g_fault_addr = 0;
void RecoverThunk() { longjmp(*g_recover.load(), 1); }
bool FaultCallback(xe::Exception* ex, void*) {
  if (!g_recover.load() || !pthread_equal(pthread_self(), g_thread)) return false;
  g_fault_pc = ex->pc();
  g_fault_addr = ex->code() == xe::Exception::Code::kAccessViolation ? ex->fault_address() : 0;
  xe::DivertToThunk(ex, &RecoverThunk);
  return true;
}
// false when the run faulted (the fault text in |why|).
bool RunGuarded(const std::function<void()>& run, std::string& why) {
  jmp_buf jb;
  if (setjmp(jb) != 0) {
    g_recover = nullptr;
    _mm_setcsr(0x1F80u);
    why = fmt::format("FAULT at host {:X}, address {:X}", g_fault_pc, g_fault_addr);
    return false;
  }
  g_recover = &jb;
  run();
  g_recover = nullptr;
  return true;
}
}  // namespace selftest

void XPS360Way3SelfTest(xe::Memory* memory, xe::cpu::Processor* processor) {
  using namespace selftest;
  const std::string dir = "/data/xps360/ppctests";
  std::ifstream manifest(dir + "/tests.txt");
  if (!manifest) {
    XELOGE("SELFTEST: {}/tests.txt missing", dir);
    return;
  }
  std::vector<File> files;
  std::string line;
  while (std::getline(manifest, line)) {
    const size_t sp = line.find(' ');
    if (sp == std::string::npos) continue;
    const std::string kind = line.substr(0, sp);
    const std::string rest = line.substr(sp + 1);
    const size_t sp2 = rest.find(' ');
    const std::string a = rest.substr(0, sp2);
    const std::string b = sp2 == std::string::npos ? "" : rest.substr(sp2 + 1);
    if (kind == "FILE") {
      files.push_back({a, uint32_t(std::stoul(b)), {}});
    } else if (kind == "TEST" && !files.empty()) {
      Test t;
      t.label = a;
      t.offset = uint32_t(std::stoul(b));
      files.back().tests.push_back(std::move(t));
    } else if (!files.empty() && !files.back().tests.empty()) {
      Test& t = files.back().tests.back();
      if (kind == "IN") t.in.push_back({a, b});
      else if (kind == "OUT") t.out.push_back({a, b});
      else if (kind == "MIN") t.min.push_back({a, b});
      else if (kind == "MOUT") t.mout.push_back({a, b});
    }
  }
  XELOGI("SELFTEST: {} files, JIT vs way 3 on the PS5", files.size());
  // A test of an instruction Edge doesn't have must fail, not trap.
  cvars::break_on_unimplemented_instructions = false;
  g_thread = pthread_self();
  xe::ExceptionHandler::Install(&FaultCallback, nullptr);
  uint64_t faults_jit = 0, faults_w3 = 0;
  g_frsqrte_helper =
      static_cast<xe::cpu::backend::x64::X64Backend*>(processor->backend())->frsqrtefp_helper;
  g_vrsqrte_helper = static_cast<xe::cpu::backend::x64::X64Backend*>(
                         processor->backend())->vrsqrtefp_scalar_helper;

  // Scratch memory the tests use, a stack and a PCR.
  auto* heap = memory->LookupHeap(0x10000000);
  heap->AllocFixed(0x10000000, 0x60000, 0,
                   xe::kMemoryAllocationReserve | xe::kMemoryAllocationCommit,
                   xe::kMemoryProtectRead | xe::kMemoryProtectWrite);
  const uint32_t pcr = 0x10030000, stack = 0x10040000;

  // LLVM for the self-test (this thread only).
  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();
  auto jtmb = llvm::orc::JITTargetMachineBuilder::detectHost();
  if (!jtmb) return;
  jtmb->setCPU("x86-64-v3");
  auto tm_or = jtmb->createTargetMachine();
  if (!tm_or) return;
  std::unique_ptr<llvm::TargetMachine> tm = std::move(*tm_or);
  auto jit_or = llvm::orc::LLJITBuilder()
                    .setJITTargetMachineBuilder(std::move(*jtmb))
                    .setLinkProcessSymbolsByDefault(false)
                    .setProcessSymbolsJITDylibSetup(
                        [](llvm::orc::LLJIT& j) -> llvm::Expected<llvm::orc::JITDylibSP> {
                          return &j.getExecutionSession().createBareJITDylib(
                              "<Process Symbols>");
                        })
                    .setPlatformSetUp(llvm::orc::setUpInactivePlatform)
            // Run 43: no EH-frame registration (the PS5's __register_frame
            // faulted in JITLink finalize); way-3 code is never unwound.
            .setObjectLinkingLayerCreator(
                [](llvm::orc::ExecutionSession& es, const llvm::Triple&)
                    -> llvm::Expected<std::unique_ptr<llvm::orc::ObjectLayer>> {
                  return std::make_unique<llvm::orc::ObjectLinkingLayer>(es);
                })
                    .create();
  if (!jit_or) {
    XELOGE("SELFTEST: LLJIT failed: {}", ErrText(jit_or.takeError()));
    return;
  }
  auto jit = std::move(*jit_or);
  if (auto err = DefineAbiSymbols(*jit)) {  // 5p: tier objects name the helpers
    XELOGE("SELFTEST: w3abi symbols not defined: {}", ErrText(std::move(err)));
    return;
  }

  const uint32_t base = 0x89000000;
  processor->backend()->CommitExecutableRange(base, base + uint32_t(files.size()) * 0x1000);
  uint64_t total = 0, jit_pass = 0, w3_pass = 0, w3_wrong = 0, w3_out = 0, w3_wrong_jit_ok = 0;
  std::map<std::string, uint64_t> out_reasons;
  std::map<std::string, uint64_t> wrong_by_file;
  for (size_t k = 0; k < files.size(); ++k) {
    File& f = files[k];
    const uint32_t addr = base + uint32_t(k) * 0x1000;
    auto module = std::make_unique<xe::cpu::RawModule>(processor);
    if (!module->LoadFile(addr, dir + "/" + f.name + ".bin")) {
      XELOGW("SELFTEST: {} not loaded", f.name);
      continue;
    }
    processor->AddModule(std::move(module));
    for (Test& t : f.tests) {
      const uint32_t fn_addr = addr + t.offset;
      ++total;
      // JIT (reference).
      std::string jit_result = "?";
      {
        auto* ts = new xe::cpu::ThreadState(processor, 0x100, stack, pcr);
        GuestCtx* ctx = ts->context();
        SetInputs(memory, ctx, t);
        ResetFpu(processor, ctx);
        if (auto* fn = processor->ResolveFunction(fn_addr)) {
          ctx->lr = 0xBCBCBCBC;
          std::string why;
          if (RunGuarded([&] { fn->Call(ts, uint32_t(ctx->lr)); }, why)) {
            jit_result = Check(memory, ctx, t);
            if (jit_result.empty()) ++jit_pass;
          } else {
            ++faults_jit;
            jit_result = why;
            XELOGW("SELFTEST JIT {} ({}): {}", t.label, f.name, why);
          }
        }
        delete ts;
      }
      // Way 3.
      xe::cpu::Function* real = processor->LookupFunction(fn_addr);
      if (!real) continue;
      auto context = std::make_unique<llvm::LLVMContext>();
      const std::string sym = fmt::format("st_{:08X}", fn_addr);
      auto llvm_module = std::make_unique<llvm::Module>(sym, *context);
      Lowering lowering(*context, *llvm_module, true);
      lowering.cr_flush_on_return = true;  // XPS360 6u: tests check CR after blr
      xe::cpu::backend::x64::X64Function copy(real->module(), fn_addr);
      copy.set_end_address(real->end_address());
      t_lowering = &lowering;
      t_name = sym;
      xps360_hir_tap = &Tap;
      const bool ok = processor->frontend()->DefineFunction(&copy, 0);
      xps360_hir_tap = nullptr;
      if (!ok || !t_lowered) {
        ++w3_out;
        std::string reason = lowering.error().empty() ? "front end" : lowering.error();
        ++out_reasons[reason];
        continue;
      }
      llvm_module->setDataLayout(tm->createDataLayout());
      llvm_module->setTargetTriple(tm->getTargetTriple().str());
      {
        llvm::LoopAnalysisManager lam;
        llvm::FunctionAnalysisManager fam;
        llvm::CGSCCAnalysisManager cgam;
        llvm::ModuleAnalysisManager mam;
        llvm::PassBuilder pb(tm.get());
        pb.registerModuleAnalyses(mam);
        pb.registerCGSCCAnalyses(cgam);
        pb.registerFunctionAnalyses(fam);
        pb.registerLoopAnalyses(lam);
        pb.crossRegisterProxies(lam, fam, cgam, mam);
        pb.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O2).run(*llvm_module, mam);
      }
      if (auto err = jit->addIRModule(
              llvm::orc::ThreadSafeModule(std::move(llvm_module), std::move(context)))) {
        llvm::consumeError(std::move(err));
        ++w3_out;
        ++out_reasons["llvm add"];
        continue;
      }
      auto sym_or = jit->lookup(sym);
      if (!sym_or) {
        llvm::consumeError(sym_or.takeError());
        ++w3_out;
        ++out_reasons["llvm compile"];
        continue;
      }
      auto* w3 = sym_or->toPtr<NativeFunc*>();
      xe::cpu::ThreadState ts(processor, 0x100, stack, pcr);
      GuestCtx* ctx = ts.context();
      SetInputs(memory, ctx, t);
      ResetFpu(processor, ctx);
      ctx->lr = 0xBCBCBCBC;
      std::string w3_result;
      if (RunGuarded(
              [&] {
                reinterpret_cast<TierFn>(w3)(memory->virtual_membase(), ctx, fn_addr, 0xBCBCBCBCu);
                if (ctx->way3_pending) xps360_way3_run_pending(memory->virtual_membase(), ctx);
              },
              w3_result)) {
        w3_result = Check(memory, ctx, t);
      } else {
        ++faults_w3;
      }
      if (w3_result.empty()) {
        ++w3_pass;
      } else {
        ++w3_wrong;
        ++wrong_by_file[f.name];
        if (jit_result.empty()) {
          ++w3_wrong_jit_ok;
          XELOGW("SELFTEST WRONG {} ({}): way 3 {}", t.label, f.name, w3_result);
        }
      }
    }
  }
  std::string reasons;
  for (auto& [r, c] : out_reasons) reasons += fmt::format(" [{}] x{}", r, c);
  std::string wrong;
  for (auto& [n, c] : wrong_by_file) wrong += fmt::format(" {}:{}", n, c);
  XELOGI("SELFTEST DONE: {} tests. JIT passes {}. Way 3: {} pass, {} WRONG "
         "({} of them right on the JIT), {} not translated.",
         total, jit_pass, w3_pass, w3_wrong, w3_wrong_jit_ok, w3_out);
  XELOGI("SELFTEST faults: JIT {}, way 3 {}", faults_jit, faults_w3);
  XELOGI("SELFTEST not translated by reason:{}", reasons);
  XELOGI("SELFTEST wrong by file:{}", wrong);
  jit.release();
  // The game runs after the self-test in the same launch: give back its
  // scratch memory.
  heap->Release(0x10000000);
}

// XPS360 fcr crash line: for the crash dump (xps360_main.cc DumpContext).
// Async-signal safe: relaxed atomic loads and byte stores only.
extern "C" int XPS360Way3CrashLine(char* out, int room) {
  using namespace way3tier;
  char* p = out;
  char* const end = out + room - 64;
  auto str = [&](const char* s) {
    while (*s && p < end) *p++ = *s++;
  };
  auto hex = [&](uint64_t v) {
    static const char digits[] = "0123456789abcdef";
    str("0x");
    bool started = false;
    for (int i = 60; i >= 0 && p < end; i -= 4) {
      const int d = int((v >> i) & 0xF);
      if (d || started || i == 0) {
        *p++ = digits[d];
        started = true;
      }
    }
  };
  str("\nX> way3: this thread slot ");
  if (t_slot < 0) {
    str("none");
  } else {
    hex(uint64_t(t_slot));
  }
  for (int k = 0; k < kMaxWorkers && p < end; ++k) {
    const uint32_t phase = g_wstate[k].phase.load(std::memory_order_relaxed);
    if (!phase) continue;
    str(" | slot ");
    hex(uint64_t(k));
    str(" ");
    str(phase < kPhCount ? kPhaseNames[phase] : "?");
    str(" ");
    hex(g_wstate[k].address.load(std::memory_order_relaxed));
  }
  return int(p - out);
}
