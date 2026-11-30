/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 Native on the console, step NP1: can LLVM compile and run code ON  *
 * the PS5? (settings.toml: ps5_llvm_probe = true)                           *
 *                                                                            *
 * Builds three functions in LLVM IR on the console, compiles them to x86    *
 * with ORC LLJIT (the same path a whole game's code would take), runs them  *
 * and logs results and times:                                               *
 *  1. sum of 0..n in a loop          - control flow, optimizer, codegen     *
 *  2. a PowerPC-like function over a guest context and big-endian memory   *
 *     (load/bswap/add/store through a base pointer, like generated code)   *
 *  3. a call from JIT code back into an XPS360 function (symbol linking)   *
 ******************************************************************************
 */

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>

#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/ExecutionEngine/Orc/Core.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Host.h"

#include "xenia/base/logging.h"

namespace {

using Clock = std::chrono::steady_clock;
double Ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

std::string ErrText(llvm::Error err) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << err;
  return os.str();
}

// Called from JIT code (test 3).
extern "C" uint64_t xps360_probe_host_add(uint64_t a, uint64_t b) {
  return a + b;
}

std::unique_ptr<llvm::Module> BuildModule(llvm::LLVMContext& c) {
  auto m = std::make_unique<llvm::Module>("xps360_probe", c);
  llvm::IRBuilder<> b(c);
  auto* i64 = b.getInt64Ty();
  auto* i32 = b.getInt32Ty();
  auto* ptr = b.getPtrTy();

  // 1. uint64_t sum(uint64_t n) { s = 0; for (i = 0; i < n; ++i) s += i * 3; }
  {
    auto* f = llvm::Function::Create(llvm::FunctionType::get(i64, {i64}, false),
                                     llvm::Function::ExternalLinkage, "sum", *m);
    auto* entry = llvm::BasicBlock::Create(c, "entry", f);
    auto* loop = llvm::BasicBlock::Create(c, "loop", f);
    auto* done = llvm::BasicBlock::Create(c, "done", f);
    b.SetInsertPoint(entry);
    b.CreateBr(loop);
    b.SetInsertPoint(loop);
    auto* i = b.CreatePHI(i64, 2);
    auto* s = b.CreatePHI(i64, 2);
    i->addIncoming(b.getInt64(0), entry);
    s->addIncoming(b.getInt64(0), entry);
    auto* s2 = b.CreateAdd(s, b.CreateMul(i, b.getInt64(3)));
    auto* i2 = b.CreateAdd(i, b.getInt64(1));
    i->addIncoming(i2, loop);
    s->addIncoming(s2, loop);
    b.CreateCondBr(b.CreateICmpULT(i2, f->getArg(0)), loop, done);
    b.SetInsertPoint(done);
    b.CreateRet(s2);
  }

  // 2. void ppc(ctx*, base*): r3 = bswap(load32(base + r4)) + r5;
  //    store32(base + r4 + 4, bswap(r3)); like generated guest code.
  {
    auto* f = llvm::Function::Create(
        llvm::FunctionType::get(b.getVoidTy(), {ptr, ptr}, false),
        llvm::Function::ExternalLinkage, "ppc", *m);
    auto* entry = llvm::BasicBlock::Create(c, "entry", f);
    b.SetInsertPoint(entry);
    auto* ctx = f->getArg(0);
    auto* base = f->getArg(1);
    auto reg = [&](int n) { return b.CreateConstGEP1_64(b.getInt8Ty(), ctx, n * 8); };
    auto* bswap32 = llvm::Intrinsic::getDeclaration(m.get(), llvm::Intrinsic::bswap, {i32});
    auto* r4 = b.CreateLoad(i64, reg(4));
    auto* r5 = b.CreateLoad(i64, reg(5));
    auto* addr = b.CreateGEP(b.getInt8Ty(), base, b.CreateAnd(r4, 0xFFFFFFFF));
    auto* v = b.CreateCall(bswap32, {b.CreateLoad(i32, addr)});
    auto* r3 = b.CreateAdd(b.CreateZExt(v, i64), r5);
    b.CreateStore(r3, reg(3));
    auto* addr2 = b.CreateGEP(b.getInt8Ty(), addr, b.getInt64(4));
    b.CreateStore(b.CreateCall(bswap32, {b.CreateTrunc(r3, i32)}), addr2);
    b.CreateRetVoid();
  }

  // 3. uint64_t callhost(a, b) { return xps360_probe_host_add(a, b) * 2; }
  {
    auto* host = llvm::Function::Create(
        llvm::FunctionType::get(i64, {i64, i64}, false),
        llvm::Function::ExternalLinkage, "xps360_probe_host_add", *m);
    auto* f = llvm::Function::Create(
        llvm::FunctionType::get(i64, {i64, i64}, false),
        llvm::Function::ExternalLinkage, "callhost", *m);
    b.SetInsertPoint(llvm::BasicBlock::Create(c, "entry", f));
    auto* r = b.CreateCall(host, {f->getArg(0), f->getArg(1)});
    b.CreateRet(b.CreateMul(r, b.getInt64(2)));
  }
  return m;
}

}  // namespace

void XPS360LlvmProbe() {
  XELOGI("LLVM probe: start (host triple {}, CPU {})",
         llvm::sys::getProcessTriple(), llvm::sys::getHostCPUName().str());
  const auto t0 = Clock::now();
  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();
  // The PS5 has no dlopen: LLVM must not try to open the process as a
  // dynamic library (run 38 crashed there, in getPermanentLibrary). The
  // "process symbols" library is created empty - XPS360 defines every symbol
  // JIT code may use itself - and no OS platform support is set up.
  auto jit_or =
      llvm::orc::LLJITBuilder()
          .setLinkProcessSymbolsByDefault(false)
          .setProcessSymbolsJITDylibSetup(
              [](llvm::orc::LLJIT& j) -> llvm::Expected<llvm::orc::JITDylibSP> {
                return &j.getExecutionSession().createBareJITDylib(
                    "<Process Symbols>");
              })
          .setPlatformSetUp(llvm::orc::setUpInactivePlatform)
          .create();
  if (!jit_or) {
    XELOGE("LLVM probe: LLJIT create failed: {}", ErrText(jit_or.takeError()));
    return;
  }
  auto jit = std::move(*jit_or);
  const auto t1 = Clock::now();

  // XPS360's function, visible to JIT code by name.
  auto& jd = jit->getMainJITDylib();
  llvm::orc::SymbolMap host_symbols;
  host_symbols[jit->mangleAndIntern("xps360_probe_host_add")] = {
      llvm::orc::ExecutorAddr::fromPtr(&xps360_probe_host_add),
      llvm::JITSymbolFlags::Exported | llvm::JITSymbolFlags::Callable};
  if (auto err = jd.define(llvm::orc::absoluteSymbols(host_symbols))) {
    XELOGE("LLVM probe: define host symbol failed: {}", ErrText(std::move(err)));
    return;
  }

  auto context = std::make_unique<llvm::LLVMContext>();
  auto module = BuildModule(*context);
  std::string verify;
  llvm::raw_string_ostream vos(verify);
  if (llvm::verifyModule(*module, &vos)) {
    XELOGE("LLVM probe: bad IR: {}", vos.str());
    return;
  }
  if (auto err = jit->addIRModule(
          llvm::orc::ThreadSafeModule(std::move(module), std::move(context)))) {
    XELOGE("LLVM probe: addIRModule failed: {}", ErrText(std::move(err)));
    return;
  }
  auto sum_or = jit->lookup("sum");  // compiles here
  const auto t2 = Clock::now();
  if (!sum_or) {
    XELOGE("LLVM probe: compile/lookup failed: {}", ErrText(sum_or.takeError()));
    return;
  }
  auto ppc_or = jit->lookup("ppc");
  auto call_or = jit->lookup("callhost");
  if (!ppc_or || !call_or) {
    XELOGE("LLVM probe: lookup failed");
    return;
  }
  auto* sum = sum_or->toPtr<uint64_t (*)(uint64_t)>();
  auto* ppc = ppc_or->toPtr<void (*)(void*, uint8_t*)>();
  auto* callhost = call_or->toPtr<uint64_t (*)(uint64_t, uint64_t)>();

  const auto t3 = Clock::now();
  const uint64_t s = sum(100000000);
  const auto t4 = Clock::now();
  uint64_t regs[8] = {0, 0, 0, 0, /*r4*/ 16, /*r5*/ 7, 0, 0};
  alignas(16) uint8_t mem[64] = {};
  mem[16] = 0x00; mem[17] = 0x00; mem[18] = 0x01; mem[19] = 0x00;  // BE 256
  ppc(regs, mem);
  const uint32_t stored = (uint32_t(mem[20]) << 24) | (uint32_t(mem[21]) << 16) |
                          (uint32_t(mem[22]) << 8) | mem[23];
  const uint64_t ch = callhost(20, 1);
  const bool ok = s == 3ull * (100000000ull * 99999999ull / 2) &&
                  regs[3] == 263 && stored == 263 && ch == 42;
  XELOGI("LLVM probe: {} - init {:.1f} ms, IR->x86 compile {:.1f} ms, "
         "sum(1e8) {} in {:.1f} ms, ppc r3 {} stored {}, callhost {}",
         ok ? "PASS (LLVM compiles and runs code on the PS5)" : "WRONG RESULTS",
         Ms(t0, t1), Ms(t1, t2), s, Ms(t3, t4), regs[3], stored, ch);
}
