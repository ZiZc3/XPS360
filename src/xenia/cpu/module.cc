/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2013 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/cpu/module.h"

#include "xenia/base/profiling.h"
#include "xenia/base/threading.h"
#include "xenia/cpu/processor.h"

#if XE_PLATFORM_PS5
#include <immintrin.h>
#include <thread>
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
// XPS360 fcr cvar
DEFINE_bool(ps5_fcr_check, false,
            "XPS360 fcr: guard the module symbol maps (one host thread at a "
            "time, live object, shape as last left) and log each break "
            "('XPS360 fcr:') instead of crashing in the lookup.",
            "XPS360");
// XPS360 fcr2 cvar
DEFINE_bool(ps5_fcr_keep_modules, true,
            "XPS360 fcr2: an unloaded module (XexUnloadImage) is retired and "
            "kept alive instead of freed, so host threads that still hold "
            "its Module* / Function* (way 3, JIT) never read freed memory.",
            "XPS360");
#endif

namespace xe {
namespace cpu {

Module::Module(Processor* processor)
    : processor_(processor), memory_(processor->memory()) {}

#if XE_PLATFORM_PS5
Module::~Module() { xps360_fcr_magic_ = 0; }  // XPS360 fcr dtor

namespace {
std::atomic<uint32_t> xps360_fcr_reports{0};
std::atomic<bool> xps360_fcr_told{false};
uint64_t Xps360FcrSelf() {
  return uint64_t(xe::threading::current_thread_system_id()) + 1;
}
}  // namespace

void Module::Xps360FcrReport(const char* what, uint32_t address,
                             const char* op, uint64_t other) {
  if (xps360_fcr_reports.fetch_add(1, std::memory_order_relaxed) >= 24) {
    return;
  }
  const bool live = xps360_fcr_magic_ == kXps360FcrMagic;
  XELOGE(
      "XPS360 fcr: {} - module {:016X} '{}', {} {:08X}, host thread {} "
      "(other {}), buckets {} (left {}), size {} (left {}), magic {:016X}",
      what, uint64_t(reinterpret_cast<uintptr_t>(this)),
      live ? name() : std::string("?"), op, address, Xps360FcrSelf() - 1,
      other ? int64_t(other - 1) : int64_t(-1), map_.bucket_count(),
      xps360_fcr_buckets_, map_.size(), xps360_fcr_size_, xps360_fcr_magic_);
}

int Module::Xps360FcrEnter(uint32_t address, const char* op) {
  if (!cvars::ps5_fcr_check) {
    return 2;
  }
  if (!xps360_fcr_told.exchange(true, std::memory_order_relaxed)) {
    XELOGI(
        "XPS360 fcr: module symbol map check ON (ps5_fcr_check): one host "
        "thread at a time, live object, shape");
  }
  if (xps360_fcr_magic_ != kXps360FcrMagic) {
    Xps360FcrReport("module object not live (freed or overwritten)", address,
                    op, 0);
    return 0;
  }
  const uint64_t self = Xps360FcrSelf();
  uint64_t prev = 0;
  if (!xps360_fcr_inside_.compare_exchange_strong(
          prev, self, std::memory_order_acquire, std::memory_order_relaxed)) {
    if (prev == self) {
      return 2;
    }
    Xps360FcrReport(
        "two host threads in one module's symbol map at once (the global "
        "critical region let both in); this one waits",
        address, op, prev);
    for (uint32_t spins = 1;; ++spins) {
      prev = 0;
      if (xps360_fcr_inside_.compare_exchange_weak(
              prev, self, std::memory_order_acquire,
              std::memory_order_relaxed)) {
        break;
      }
      if (spins & 63) {
        _mm_pause();
      } else {
        std::this_thread::yield();
      }
    }
  }
  if (xps360_fcr_buckets_ && (map_.bucket_count() != xps360_fcr_buckets_ ||
                              map_.size() != xps360_fcr_size_)) {
    Xps360FcrReport(
        "symbol map changed outside the module's own code (memory "
        "overwritten)",
        address, op, 0);
    xps360_fcr_inside_.store(0, std::memory_order_release);
    return 0;
  }
  if (!xps360_fcr_buckets_) {
    Xps360FcrNoteShape();
  }
  return 1;
}
#else
Module::~Module() = default;
#endif

bool Module::ContainsAddress(uint32_t address) { return true; }

Symbol* Module::LookupSymbol(uint32_t address, bool wait) {
  auto global_lock = global_critical_region_.Acquire();
#if XE_PLATFORM_PS5
  if (xps360_retired()) {  // XPS360 fcr2 lookup
    return nullptr;
  }
  const int xps360_fcr_l = Xps360FcrEnter(address, "lookup");  // XPS360 fcr lookup
  if (!xps360_fcr_l) {
    return nullptr;
  }
#endif
  const auto it = map_.find(address);
  Symbol* symbol = it != map_.end() ? it->second : nullptr;
#if XE_PLATFORM_PS5
  Xps360FcrLeave(xps360_fcr_l);
#endif
  if (symbol) {
    if (symbol->status() == Symbol::Status::kDeclaring) {
      // Some other thread is declaring the symbol - wait.
      if (wait) {
        do {
          global_lock.unlock();
          // TODO(benvanik): sleep for less time?
          xe::threading::Sleep(std::chrono::microseconds(100));
          global_lock.lock();
        } while (symbol->status() == Symbol::Status::kDeclaring);
      } else {
        // Immediate request, just return.
        symbol = nullptr;
      }
    }
  }
  global_lock.unlock();
  return symbol;
}

Symbol::Status Module::DeclareSymbol(Symbol::Type type, uint32_t address,
                                     Symbol** out_symbol) {
  *out_symbol = nullptr;
  auto global_lock = global_critical_region_.Acquire();
#if XE_PLATFORM_PS5
  if (xps360_retired()) {  // XPS360 fcr2 declare
    return Symbol::Status::kFailed;
  }
  const int xps360_fcr_d = Xps360FcrEnter(address, "declare");  // XPS360 fcr declare
  if (!xps360_fcr_d) {
    return Symbol::Status::kFailed;
  }
#endif
  auto it = map_.find(address);
  Symbol* symbol = it != map_.end() ? it->second : nullptr;
#if XE_PLATFORM_PS5
  Xps360FcrLeave(xps360_fcr_d);
#endif
  Symbol::Status status;
  if (symbol) {
    // If we exist but are the wrong type, die.
    if (symbol->type() != type) {
      global_lock.unlock();
      return Symbol::Status::kFailed;
    }
    // If we aren't ready yet spin and wait.
    if (symbol->status() == Symbol::Status::kDeclaring) {
      // Still declaring, so spin.
      do {
        global_lock.unlock();
        // TODO(benvanik): sleep for less time?
        xe::threading::Sleep(std::chrono::microseconds(100));
        global_lock.lock();
      } while (symbol->status() == Symbol::Status::kDeclaring);
    }
    status = symbol->status();
  } else {
    // Create and return for initialization.
    switch (type) {
      case Symbol::Type::kFunction:
        symbol = CreateFunction(address).release();
        break;
      case Symbol::Type::kVariable:
        symbol = new Symbol(Symbol::Type::kVariable, this, address);
        break;
    }
    // Mark in-progress under the lock so concurrent lookups of the same
    // address spin until the caller finishes declaring it.
    symbol->set_status(Symbol::Status::kDeclaring);
#if XE_PLATFORM_PS5
    const int xps360_fcr_i = Xps360FcrEnter(address, "insert");  // XPS360 fcr insert
    if (!xps360_fcr_i) {
      delete symbol;
      return Symbol::Status::kFailed;
    }
#endif
    map_[address] = symbol;
#if XE_PLATFORM_PS5
    if (xps360_fcr_i == 1) {
      Xps360FcrNoteShape();
    }
    Xps360FcrLeave(xps360_fcr_i);
#endif
    list_.emplace_back(symbol);
    status = Symbol::Status::kNew;
  }
  global_lock.unlock();
  *out_symbol = symbol;

  // Get debug info from providers, if this is new.
  if (status == Symbol::Status::kNew) {
    // TODO(benvanik): lookup in map data/dwarf/etc?
  }

  return status;
}

Symbol::Status Module::DeclareFunction(uint32_t address,
                                       Function** out_function) {
  Symbol* symbol;
  Symbol::Status status =
      DeclareSymbol(Symbol::Type::kFunction, address, &symbol);
  *out_function = static_cast<Function*>(symbol);
  return status;
}

Symbol::Status Module::DeclareVariable(uint32_t address, Symbol** out_symbol) {
  Symbol::Status status =
      DeclareSymbol(Symbol::Type::kVariable, address, out_symbol);
  return status;
}

Symbol::Status Module::DefineSymbol(Symbol* symbol) {
  auto global_lock = global_critical_region_.Acquire();
#if XE_PLATFORM_PS5
  if (xps360_retired()) {  // XPS360 fcr2 define: its code memory is gone
    return Symbol::Status::kFailed;
  }
#endif
  Symbol::Status status;
  if (symbol->status() == Symbol::Status::kDeclared) {
    // Declared but undefined, so request caller define it.
    symbol->set_status(Symbol::Status::kDefining);
    status = Symbol::Status::kNew;
  } else if (symbol->status() == Symbol::Status::kDefining) {
    // Still defining, so spin.
    do {
      global_lock.unlock();
      // XPS360 6c wait: park the guest fiber instead of holding its CPU.
      if (xps360_6c_compile_wait) {
        xps360_6c_compile_wait(1);
      } else
      xe::threading::Sleep(std::chrono::microseconds(100));
      global_lock.lock();
    } while (symbol->status() == Symbol::Status::kDefining);
    status = symbol->status();
  } else {
    status = symbol->status();
  }
  global_lock.unlock();
  return status;
}

Symbol::Status Module::DefineFunction(Function* symbol) {
  return DefineSymbol(symbol);
}

Symbol::Status Module::DefineVariable(Symbol* symbol) {
  return DefineSymbol(symbol);
}

void Module::ForgetSymbol(uint32_t address) {
  auto global_lock = global_critical_region_.Acquire();
#if XE_PLATFORM_PS5
  const int xps360_fcr_f = Xps360FcrEnter(address, "forget");  // XPS360 fcr forget
  if (!xps360_fcr_f) {
    return;
  }
#endif
  map_.erase(address);
#if XE_PLATFORM_PS5
  if (xps360_fcr_f == 1) {
    Xps360FcrNoteShape();
  }
  Xps360FcrLeave(xps360_fcr_f);
#endif
}

const std::vector<uint32_t> Module::GetAddressedFunctions() {
  std::vector<uint32_t> addresses;

  for (const auto& [key, _] : map_) {
    addresses.push_back(key);
  }
  return addresses;
}

void Module::ForEachFunction(std::function<void(Function*)> callback) {
  auto global_lock = global_critical_region_.Acquire();
  for (auto& symbol : list_) {
    if (symbol->type() == Symbol::Type::kFunction) {
      Function* info = static_cast<Function*>(symbol.get());
      callback(info);
    }
  }
}

void Module::ForEachSymbol(size_t start_index, size_t end_index,
                           std::function<void(Symbol*)> callback) {
  auto global_lock = global_critical_region_.Acquire();
  start_index = std::min(start_index, list_.size());
  end_index = std::min(end_index, list_.size());
  for (size_t i = start_index; i <= end_index; ++i) {
    auto& symbol = list_[i];
    callback(symbol.get());
  }
}

size_t Module::QuerySymbolCount() {
  auto global_lock = global_critical_region_.Acquire();
  return list_.size();
}

bool Module::ReadMap(const char* file_name) {
  std::ifstream infile(file_name);

  // Skip until '  Address'. Skip the next blank line.
  std::string line;
  while (std::getline(infile, line)) {
    if (line.find("  Address") == 0) {
      // Skip the next line.
      std::getline(infile, line);
      break;
    }
  }

  std::stringstream sstream;
  std::string ignore;
  std::string name;
  std::string addr_str;
  std::string type_str;
  while (std::getline(infile, line)) {
    // Remove newline.
    while (line.size() &&
           (line[line.size() - 1] == '\r' || line[line.size() - 1] == '\n')) {
      line.erase(line.end() - 1);
    }

    // End when we hit the first whitespace.
    if (line.size() == 0) {
      break;
    }

    // Line is [ws][ignore][ws][name][ws][hex addr][ws][(f)][ws][library]
    sstream.clear();
    sstream.str(line);
    sstream >> std::ws;
    sstream >> ignore;
    sstream >> std::ws;
    sstream >> name;
    sstream >> std::ws;
    sstream >> addr_str;
    sstream >> std::ws;
    sstream >> type_str;

    uint32_t address = (uint32_t)strtoul(addr_str.c_str(), NULL, 16);
    if (!address) {
      continue;
    }

    if (type_str == "f") {
      // Function.
      auto function = processor_->LookupFunction(this, address);
      if (!function) {
        continue;
      }
      // Don't overwrite names we've set elsewhere.
      if (function->name().empty()) {
        // If it's a mangled C++ name (?name@...) just use the name.
        // TODO(benvanik): better demangling, or leave it to clients.
        /*if (name[0] == '?') {
          size_t at = name.find('@');
          name = name.substr(1, at - 1);
        }*/
        function->set_name(name.c_str());
      }
    } else {
      // Variable.
    }
  }

  return true;
}

}  // namespace cpu
}  // namespace xe
