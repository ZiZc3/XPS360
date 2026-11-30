/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 Native, x64 side (xenia/cpu/xps360_native.h):                      *
 *                                                                            *
 * Door. JIT code calls a guest function with the context in rsi and the     *
 * memory base in rdi; a native function is void(ctx, base) in the C        *
 * convention (rdi, rsi). For each native function a 39-byte door goes into  *
 * the code cache as that guest function's code:                            *
 *   push rsi; push rdi; sub rsp, 8          (rsp 16-aligned for the call)   *
 *   mov rax, rsi; mov rsi, rdi; mov rdi, rax   (ctx, base swapped)          *
 *   mov rdx, <native fn>; mov rax, <NativeEnter>; call rax                  *
 *   add rsp, 8; pop rdi; pop rsi; ret                                       *
 *                                                                            *
 * NativeEnter / JitCall: the two sides keep vector registers in different   *
 * lane orders (the JIT one 32-bit word per lane in guest order, generated   *
 * code the whole 16 bytes reversed: lanes 0<->3, 1<->2). Each crossing     *
 * swaps the 128 registers (involution). Native code also keeps the host    *
 * MXCSR in its FPSCR; it is reread on entry.                                *
 ******************************************************************************
 */

#include <immintrin.h>

#include <cstring>

#include "xenia/base/logging.h"
#include "xenia/cpu/backend/x64/x64_backend.h"
#include "xenia/cpu/backend/x64/x64_code_cache.h"
#include "xenia/cpu/backend/x64/x64_function.h"
#include "xenia/cpu/export_resolver.h"
#include "xenia/cpu/function.h"
#include "xenia/cpu/ppc/ppc_context.h"
#include "xenia/cpu/processor.h"
#include "xenia/cpu/thread_state.h"
#include "xenia/cpu/xps360_native.h"

namespace xe {
namespace cpu {
namespace backend {
namespace x64 {

namespace {

// Lanes 0<->3 and 1<->2 of every vector register.
inline void SwapVectorLanes(ppc::PPCContext* ctx) {
  for (int i = 0; i < 128; ++i) {
    __m128i v = _mm_load_si128(reinterpret_cast<const __m128i*>(&ctx->v[i]));
    _mm_store_si128(reinterpret_cast<__m128i*>(&ctx->v[i]),
                    _mm_shuffle_epi32(v, 0x1B));
  }
}

}  // namespace

// JIT -> native (called by the door).
extern "C" void xps360_native_enter(ppc::PPCContext* ctx, uint8_t* base,
                                    native::NativeFunc* fn) {
  SwapVectorLanes(ctx);
  ctx->native_fpscr_csr = _mm_getcsr();
  fn(ctx, base);
  SwapVectorLanes(ctx);
}

// Native -> JIT: a function the module lacks (indirect target outside its
// table, or a branch the analysis didn't resolve). The target address is in
// native_last_indirect_target; the return address the native caller set is in
// lr.
extern "C" void xps360_native_jit_call(ppc::PPCContext* ctx, uint8_t* base) {
  const uint32_t target = ctx->native_last_indirect_target;
  native::jit_fallbacks.fetch_add(1, std::memory_order_relaxed);
  native::NoteFallback(target);
  Processor* processor = ctx->processor;
  Function* function = processor->ResolveFunction(target);
  if (!function) {
    XELOGE("XPS360 Native: no function at {:08X} (called from native code)",
           target);
    return;
  }
  auto* x64_function = static_cast<X64Function*>(function);
  auto* backend = static_cast<X64Backend*>(processor->backend());
  SwapVectorLanes(ctx);
  backend->host_to_guest_thunk()(
      x64_function->machine_code(), ctx,
      reinterpret_cast<void*>(uintptr_t(uint32_t(ctx->lr))));
  SwapVectorLanes(ctx);
  ctx->native_fpscr_csr = _mm_getcsr();
}

// Native -> kernel: the export trampoline takes the same context.
extern "C" void xps360_native_call_export(ppc::PPCContext* ctx,
                                          const char* name, void** slot) {
  native::export_calls.fetch_add(1, std::memory_order_relaxed);
  auto* exp = static_cast<Export*>(*slot);
  if (!exp) {
    for (Export* e : ctx->processor->export_resolver()->all_exports_by_name()) {
      if (std::strcmp(e->name, name) == 0) {
        exp = e;
        break;
      }
    }
    if (!exp || !exp->function_data.trampoline) {
      static std::atomic<int> warned{0};
      if (warned.fetch_add(1) < 64) {
        XELOGW("XPS360 Native: kernel import {} not implemented; returns 0",
               name);
      }
      ctx->r[3] = 0;
      return;
    }
    *slot = exp;
  }
  exp->function_data.trampoline(ctx);
  ctx->native_fpscr_csr = _mm_getcsr();
}

namespace {

bool DefineDoor(Processor* processor, GuestFunction* function) {
  native::NativeFunc* fn = native::Lookup(function->address());
  if (!fn) return false;
  auto* backend = static_cast<X64Backend*>(processor->backend());
  uint8_t code[48];
  size_t n = 0;
  auto put = [&](std::initializer_list<uint8_t> bytes) {
    for (uint8_t b : bytes) code[n++] = b;
  };
  auto put64 = [&](uint64_t v) {
    std::memcpy(code + n, &v, 8);
    n += 8;
  };
  put({0x56, 0x57});                    // push rsi; push rdi
  put({0x48, 0x83, 0xEC, 0x08});        // sub rsp, 8
  put({0x48, 0x89, 0xF0});              // mov rax, rsi   (ctx)
  put({0x48, 0x89, 0xFE});              // mov rsi, rdi   (base)
  put({0x48, 0x89, 0xC7});              // mov rdi, rax   (ctx)
  put({0x48, 0xBA});                    // mov rdx, imm64 (native fn)
  put64(uint64_t(fn));
  put({0x48, 0xB8});                    // mov rax, imm64 (enter)
  put64(uint64_t(&xps360_native_enter));
  put({0xFF, 0xD0});                    // call rax
  put({0x48, 0x83, 0xC4, 0x08});        // add rsp, 8
  put({0x5F, 0x5E, 0xC3});              // pop rdi; pop rsi; ret
  EmitFunctionInfo info = {};
  info.code_size.prolog = 6;
  info.code_size.body = n - 6;
  info.code_size.total = n;
  info.prolog_stack_alloc_offset = 6;
  info.stack_size = 24;
  void* exec = nullptr;
  void* write = nullptr;
  backend->code_cache()->PlaceGuestCode(function->address(), code, info,
                                        function, exec, write);
  if (!exec) return false;
  static_cast<X64Function*>(function)->Setup(static_cast<uint8_t*>(exec), n,
                                             0);
  native::doors_placed.fetch_add(1, std::memory_order_relaxed);
  return true;
}

}  // namespace

void InstallNativeDoors() { native::define_hook = &DefineDoor; }

}  // namespace x64
}  // namespace backend
}  // namespace cpu
}  // namespace xe
