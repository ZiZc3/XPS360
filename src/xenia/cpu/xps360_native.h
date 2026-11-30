/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 Native: per-game native CPU modules.                               *
 *                                                                            *
 * A module is a game's PowerPC code translated ahead of time to C++ (with   *
 * ReXGlue's code generator) and compiled for the PS5 into the eboot. Its    *
 * functions take the guest CPU state in XPS360's own PPCContext layout      *
 * (xps360_native_pch.h maps the generated names onto it), so native code,   *
 * the JIT and the kernel share one register file.                           *
 *                                                                            *
 * - Register: the module hands over its guest address -> function table.    *
 * - Processor::DemandFunction asks the backend's define hook first: for an  *
 *   address with a native function it places a small door in the code      *
 *   cache instead of compiling, so every caller (JIT calls, indirect calls, *
 *   thread starts, kernel callbacks) reaches native code unchanged.         *
 * - Native code calls back into the JIT for anything the module lacks      *
 *   (ResolveIndirectFunction -> JitCall), and into the kernel through the   *
 *   export trampolines (CallExport).                                        *
 ******************************************************************************
 */

#ifndef XENIA_CPU_XPS360_NATIVE_H_
#define XENIA_CPU_XPS360_NATIVE_H_

#include <atomic>
#include <cstdint>

namespace xe {
namespace cpu {
class Processor;
class GuestFunction;
namespace ppc {
struct PPCContext_s;
}
namespace native {

// void fn(PPCContext& ctx, uint8_t* membase) - the generated signature.
using NativeFunc = void(void* ctx, uint8_t* base);

struct Mapping {
  size_t guest;
  NativeFunc* host;
};

// Lookup table for one module: one slot per PowerPC instruction of its code.
struct Module {
  const char* name = nullptr;
  uint32_t code_base = 0;
  uint32_t code_size = 0;
  NativeFunc** table = nullptr;  // (address - code_base) / 4
  uint32_t function_count = 0;
};

// Builds the table. |mappings| ends with a {0, nullptr} entry.
bool RegisterModule(const char* name, const Mapping* mappings,
                    uint32_t code_base, uint32_t code_size);
const Module& module();
inline NativeFunc* Lookup(uint32_t address) {
  const Module& m = module();
  const uint32_t offset = address - m.code_base;
  if (!m.table || offset >= m.code_size || (offset & 3)) return nullptr;
  return m.table[offset >> 2];
}

// Set by the backend (x64_native_door.cc): place a door for |function| and
// mark it set up. Returns false to let the JIT compile it after all.
extern bool (*define_hook)(Processor* processor, GuestFunction* function);

// Way-3 tier (app_ps5/way3_ps5.cc): told about every function the JIT
// defines, to compile it with LLVM in the background.
extern void (*way3_defined_hook)(GuestFunction* function);
// Way 3, no JIT (run 80): define |function| natively before the JIT; false
// lets the JIT compile it.
extern bool (*way3_define_hook)(Processor* processor, GuestFunction* function);
// XPS360 fcr2 hook: a module's code range unloads (XexModule::Unload, global
// lock held, before its memory is released).
extern void (*way3_unload_hook)(uint32_t low, uint32_t high);

// Counters for the log: doors placed, JIT fallbacks, export calls.
extern std::atomic<uint64_t> doors_placed;
extern std::atomic<uint64_t> jit_fallbacks;
extern std::atomic<uint64_t> export_calls;
extern std::atomic<uint64_t> lock_enters;  // native mtmsrd sections
// The busiest JIT-fallback targets (run 37 diagnostics).
void NoteFallback(uint32_t address);
void ReportFallbacks();

}  // namespace native
}  // namespace cpu
}  // namespace xe

// The active module's table, for generated code's indirect calls (no call
// through module()): slot (address - code_base) / 4.
extern "C" xe::cpu::native::NativeFunc** xps360_native_table;

#endif  // XENIA_CPU_XPS360_NATIVE_H_
