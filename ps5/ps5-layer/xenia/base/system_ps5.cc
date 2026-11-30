/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * PS5 versions of xenia/base/system.h (desktop: system_gnulinux/mac/win).    *
 * No desktop on the console: message boxes go to the log, process priority  *
 * is the shell's, and the machine id comes from a file we keep.             *
 ******************************************************************************
 */

#include "xenia/base/system.h"

#include <fstream>
#include <string>

#include "xenia/base/clock.h"
#include "xenia/base/logging.h"

namespace xe {

bool SetProcessPriorityClass(const uint32_t priority_class) {
  // The shell owns the title's priority on the console.
  return false;
}

std::string GetMachineId() {
  // Stable per console: made once, kept in /data/xps360.
  const char* path = "/data/xps360/machine-id";
  std::string id;
  {
    std::ifstream in(path);
    if (in && std::getline(in, id) && id.size() == 32) {
      return id;
    }
  }
  static const char hex[] = "0123456789abcdef";
  uint64_t a = Clock::QueryHostTickCount() * 0x9E3779B97F4A7C15ull;
  uint64_t b = (a ^ (a >> 29)) * 0xBF58476D1CE4E5B9ull;
  id.clear();
  for (uint64_t v : {a, b}) {
    for (int i = 0; i < 16; ++i) {
      id.push_back(hex[(v >> (60 - 4 * i)) & 0xF]);
    }
  }
  std::ofstream(path) << id << "\n";
  return id;
}

void ShowSimpleMessageBox(SimpleMessageBoxType type, std::string_view message) {
  switch (type) {
    case SimpleMessageBoxType::Error:
      XELOGE("[message box] {}", message);
      break;
    case SimpleMessageBoxType::Warning:
      XELOGW("[message box] {}", message);
      break;
    default:
      XELOGI("[message box] {}", message);
      break;
  }
  FlushLog();
}

}  // namespace xe
