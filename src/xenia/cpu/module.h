/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2013 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_CPU_MODULE_H_
#define XENIA_CPU_MODULE_H_

#include <atomic>  // XPS360 fcr include
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "xenia/base/mutex.h"
#include "xenia/cpu/function.h"
#include "xenia/cpu/symbol.h"
#include "xenia/memory.h"

namespace xe {
namespace cpu {

class Processor;

class Module {
 public:
  explicit Module(Processor* processor);
  virtual ~Module();

  Memory* memory() const { return memory_; }

  virtual const std::string& name() const = 0;
  virtual bool is_executable() const = 0;

  virtual bool ContainsAddress(uint32_t address);

  // Where the translator reads the instruction at a guest code address from.
  virtual const uint8_t* TranslateCode(uint32_t address) const {
    return memory_->TranslateVirtual<const uint8_t*>(address);
  }

  // Whether a function that reaches |address| after a call ends at the call,
  // because the code there belongs to another function.
  virtual bool EndsBeforeCallReturn(uint32_t address) { return false; }

  Symbol* LookupSymbol(uint32_t address, bool wait = true);
  virtual Symbol::Status DeclareFunction(uint32_t address,
                                         Function** out_function);
  virtual Symbol::Status DeclareVariable(uint32_t address, Symbol** out_symbol);

  Symbol::Status DefineFunction(Function* symbol);
  Symbol::Status DefineVariable(Symbol* symbol);

  // Drops the symbol at |address| so the next declaration compiles the code
  // there again. The old symbol stays owned here rather than being deleted,
  // because code that is already running still points into it.
  void ForgetSymbol(uint32_t address);

  const std::vector<uint32_t> GetAddressedFunctions();
  void ForEachFunction(std::function<void(Function*)> callback);
  void ForEachSymbol(size_t start_index, size_t end_index,
                     std::function<void(Symbol*)> callback);
  size_t QuerySymbolCount();

  bool ReadMap(const char* file_name);

  virtual void Precompile() {}

 protected:
  virtual std::unique_ptr<Function> CreateFunction(uint32_t address) = 0;

  Processor* processor_ = nullptr;
  Memory* memory_ = nullptr;

 private:
  Symbol::Status DeclareSymbol(Symbol::Type type, uint32_t address,
                               Symbol** out_symbol);
  Symbol::Status DefineSymbol(Symbol* symbol);

  xe::global_critical_region global_critical_region_;
  // TODO(benvanik): replace with a better data structure.
  std::unordered_map<uint32_t, Symbol*> map_;
  std::vector<std::unique_ptr<Symbol>> list_;
#if XE_PLATFORM_PS5
 public:
  // XPS360 fcr2 retired: unloaded (XexModule::Unload / RemoveModule). Kept
  // alive so stale Module* / Function* stay valid; its map refuses lookups,
  // declares and defines from then on.
  void Xps360Retire() {
    xps360_retired_.store(true, std::memory_order_release);
  }
  bool xps360_retired() const {
    return xps360_retired_.load(std::memory_order_acquire);
  }

 private:
  std::atomic<bool> xps360_retired_{false};
#endif
#if XE_PLATFORM_PS5
  // XPS360 fcr members (ps5_fcr_check): live magic, the host thread inside
  // map_ (thread id + 1), map_'s shape as our own code last left it.
  static constexpr uint64_t kXps360FcrMagic = 0x584653434D4F4431ull;
  uint64_t xps360_fcr_magic_ = kXps360FcrMagic;
  std::atomic<uint64_t> xps360_fcr_inside_{0};
  size_t xps360_fcr_buckets_ = 0;
  size_t xps360_fcr_size_ = 0;
  // 0: broken (fail the call), 1: taken (Leave), 2: not taken.
  int Xps360FcrEnter(uint32_t address, const char* op);
  void Xps360FcrLeave(int taken) {
    if (taken == 1) xps360_fcr_inside_.store(0, std::memory_order_release);
  }
  void Xps360FcrNoteShape() {
    xps360_fcr_buckets_ = map_.bucket_count();
    xps360_fcr_size_ = map_.size();
  }
  void Xps360FcrReport(const char* what, uint32_t address, const char* op,
                       uint64_t other);
#endif
};

}  // namespace cpu
}  // namespace xe

#endif  // XENIA_CPU_MODULE_H_
