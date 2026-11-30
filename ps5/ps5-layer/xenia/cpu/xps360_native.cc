/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 Native: the module registry (xps360_native.h).                     *
 ******************************************************************************
 */

#include "xenia/cpu/xps360_native.h"

#include <cstdlib>
#include <cstring>

#include "xenia/base/logging.h"

#include <algorithm>
#include <string>
#include <vector>

#include "third_party/fmt/include/fmt/format.h"

extern "C" xe::cpu::native::NativeFunc** xps360_native_table = nullptr;

namespace xe {
namespace cpu {
namespace native {

namespace {
Module g_module;
}  // namespace

bool (*define_hook)(Processor* processor, GuestFunction* function) = nullptr;
void (*way3_defined_hook)(GuestFunction* function) = nullptr;
bool (*way3_define_hook)(Processor* processor, GuestFunction* function) = nullptr;
std::atomic<uint64_t> doors_placed{0};
std::atomic<uint64_t> jit_fallbacks{0};
std::atomic<uint64_t> export_calls{0};
std::atomic<uint64_t> lock_enters{0};

namespace {
struct FallbackSlot {
  std::atomic<uint32_t> address{0};
  std::atomic<uint64_t> count{0};
};
FallbackSlot g_fallbacks[256];
}  // namespace

void NoteFallback(uint32_t address) {
  uint32_t h = (address * 2654435761u) >> 24;
  for (int probe = 0; probe < 16; ++probe) {
    FallbackSlot& s = g_fallbacks[(h + probe) & 255];
    uint32_t cur = s.address.load(std::memory_order_relaxed);
    if (cur == 0 && s.address.compare_exchange_strong(cur, address)) cur = address;
    if (cur != address) continue;
    s.count.fetch_add(1, std::memory_order_relaxed);
    return;
  }
}

void ReportFallbacks() {
  std::vector<std::pair<uint64_t, uint32_t>> all;
  for (auto& slot : g_fallbacks) {
    const uint64_t c = slot.count.exchange(0, std::memory_order_relaxed);
    if (c) all.push_back({c, slot.address.load(std::memory_order_relaxed)});
  }
  std::sort(all.rbegin(), all.rend());
  std::string text;
  for (size_t i = 0; i < all.size() && i < 8; ++i) {
    text += fmt::format(" {:08X}:{}", all[i].second, all[i].first);
  }
  if (!text.empty()) {
    XELOGI("native: busiest JIT fallbacks (guest addr:calls){}", text);
  }
}

const Module& module() { return g_module; }

bool RegisterModule(const char* name, const Mapping* mappings,
                    uint32_t code_base, uint32_t code_size) {
  if (g_module.table) {
    XELOGE("XPS360 Native: a module is already registered ({})",
           g_module.name);
    return false;
  }
  const size_t slots = (size_t(code_size) + 3) / 4;
  auto** table = static_cast<NativeFunc**>(
      std::calloc(slots, sizeof(NativeFunc*)));
  if (!table) {
    XELOGE("XPS360 Native: no memory for {} slots", slots);
    return false;
  }
  uint32_t count = 0, outside = 0;
  for (const Mapping* m = mappings; m->host; ++m) {
    const uint32_t offset = uint32_t(m->guest) - code_base;
    if (offset >= code_size || (offset & 3)) {
      ++outside;
      continue;
    }
    table[offset >> 2] = m->host;
    ++count;
  }
  g_module.name = name;
  g_module.code_base = code_base;
  g_module.code_size = code_size;
  g_module.function_count = count;
  g_module.table = table;
  xps360_native_table = table;
  XELOGI("XPS360 Native: module '{}' registered: {} native functions in "
         "{:08X}-{:08X} ({} outside the code range), table {} MiB",
         name, count, code_base, code_base + code_size, outside,
         (slots * sizeof(NativeFunc*)) >> 20);
  return true;
}

}  // namespace native
}  // namespace cpu
}  // namespace xe
