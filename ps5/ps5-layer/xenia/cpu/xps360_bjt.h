// XPS360 bjt: boot JIT meter shared by the JIT back end (x64_assembler.cc)
// and the guest scheduler (kernel/xps360_6c.inc). Header-only.
// stage_on (set by the scheduler when ps5_bjt_meter is on): X64Assembler::
// Assemble times its x64 lowering + code placement and adds it to slot 0
// (compile run inline on a guest CPU: on_guest set by X6cRunDefine around the
// call) or slot 1 (any other thread). Off: one relaxed load per assemble.
#ifndef XENIA_CPU_XPS360_BJT_H_
#define XENIA_CPU_XPS360_BJT_H_

#include <atomic>
#include <cstdint>

namespace xps360_bjt {
inline std::atomic<bool> stage_on{false};
inline std::atomic<uint64_t> asm_ticks[2] = {};
inline std::atomic<uint64_t> asm_n[2] = {};
inline thread_local bool on_guest = false;
}  // namespace xps360_bjt

#endif  // XENIA_CPU_XPS360_BJT_H_
