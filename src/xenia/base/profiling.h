/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_BASE_PROFILING_H_
#define XENIA_BASE_PROFILING_H_

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>

#include "xenia/base/platform.h"
#include "xenia/base/string.h"
#include "xenia/ui/ui_drawer.h"
#include "xenia/ui/virtual_key.h"
#include "xenia/ui/window_listener.h"

#if XE_PLATFORM_PS5 && !XE_OPTION_PROFILING
// XPS360 2i: section timers v4.
#include <atomic>
#include "xenia/base/xps360_build_flags.h"
#ifndef XPS360_SECTION_TIMERS
#define XPS360_SECTION_TIMERS 1
#endif
namespace xe {
namespace ps5scope {
struct Site {
  const char* name;
  const char* file;
  int line;
  std::atomic<uint64_t> calls{0}, total{0}, self{0};
  Site* next = nullptr;
  Site(const char* n, const char* f, int l);
};
inline std::atomic<Site*> g_sites{nullptr};
inline Site::Site(const char* n, const char* f, int l) : name(n), file(f), line(l) {
  next = g_sites.load(std::memory_order_relaxed);
  while (!g_sites.compare_exchange_weak(next, this)) {
  }
}
// Only GPU code (xenia/gpu/): the guest's kernel calls also carry these
// markers, but they run on fibers that switch mid-scope, which would chain a
// timer to another fiber's dead stack (crashed GTA IV loading, run 2i-1).
constexpr bool InGpuCode(const char* f) {
  for (; *f; ++f) {
    if (f[0] == '/' && f[1] == 'g' && f[2] == 'p' && f[3] == 'u' && f[4] == '/') return true;
  }
  return false;
}
inline void Bump(std::atomic<uint64_t>& a, uint64_t v) {
  a.store(a.load(std::memory_order_relaxed) + v, std::memory_order_relaxed);
}
// One site per PM4 type-3 opcode, named after it (GPU thread only).
inline Site& OpcodeSite(uint32_t opcode) {
  static Site* sites[128];
  static const struct {
    uint32_t op;
    const char* name;
  } kNames[] = {
      {0x48, "PM4 ME_INIT"}, {0x10, "PM4 NOP"}, {0x3f, "PM4 INDIRECT_BUFFER"},
      {0x37, "PM4 INDIRECT_BUFFER_PFD"}, {0x26, "PM4 WAIT_FOR_IDLE"},
      {0x3c, "PM4 WAIT_REG_MEM"}, {0x5d, "PM4 WAIT_IB_PFD_COMPLETE"},
      {0x21, "PM4 REG_RMW"}, {0x3e, "PM4 REG_TO_MEM"}, {0x3d, "PM4 MEM_WRITE"},
      {0x45, "PM4 COND_WRITE"}, {0x46, "PM4 EVENT_WRITE"},
      {0x58, "PM4 EVENT_WRITE_SHD"}, {0x5a, "PM4 EVENT_WRITE_EXT"},
      {0x5b, "PM4 EVENT_WRITE_ZPD"}, {0x22, "PM4 DRAW_INDX"},
      {0x36, "PM4 DRAW_INDX_2"}, {0x23, "PM4 VIZ_QUERY"},
      {0x2d, "PM4 SET_CONSTANT"}, {0x55, "PM4 SET_CONSTANT2"},
      {0x56, "PM4 SET_SHADER_CONSTANTS"}, {0x2f, "PM4 LOAD_ALU_CONSTANT"},
      {0x27, "PM4 IM_LOAD"}, {0x2b, "PM4 IM_LOAD_IMMEDIATE"},
      {0x3b, "PM4 INVALIDATE_STATE"}, {0x5e, "PM4 CONTEXT_UPDATE"},
      {0x54, "PM4 INTERRUPT"}, {0x64, "PM4 XE_SWAP"}, {0x65, "PM4 XE_SET_SCALER"},
      {0x60, "PM4 SET_BIN_MASK_LO"}, {0x61, "PM4 SET_BIN_MASK_HI"},
      {0x62, "PM4 SET_BIN_SELECT_LO"}, {0x63, "PM4 SET_BIN_SELECT_HI"},
      {0x50, "PM4 SET_BIN_MASK"}, {0x51, "PM4 SET_BIN_SELECT"}};
  opcode &= 127;
  if (!sites[opcode]) {
    const char* name = "PM4 other opcode";
    for (const auto& n : kNames) {
      if (n.op == opcode) name = n.name;
    }
    sites[opcode] = new Site(name, "pm4_command_processor_implement.h", int(opcode));
  }
  return *sites[opcode];
}
template <bool kOn>
struct Timer {
  explicit Timer(Site&) {}
};
#if !XPS360_SECTION_TIMERS
// Timers compiled out (xps360_build_flags.h): sites stay, nothing is timed.
template <>
struct Timer<true> {
  static inline thread_local Timer* current = nullptr;
  uint64_t child = 0;
  explicit Timer(Site&) {}
};
#else
template <>
struct Timer<true> {
  Site& site;
  Timer* parent;
  uint64_t t0;
  uint64_t child = 0;
  static inline thread_local Timer* current = nullptr;
  explicit Timer(Site& s) : site(s), parent(current), t0(__builtin_ia32_rdtsc()) {
    current = this;
  }
  ~Timer() {
    const uint64_t dt = __builtin_ia32_rdtsc() - t0;
    // Nested in order only: anything else means a switch happened inside
    // the scope, so leave the chain alone rather than write a stale frame.
    if (current == this) {
      current = parent;
      if (parent) parent->child += dt;
    }
    // Plain adds, no locked instructions: nearly every hit is from the GPU
    // thread, and a rare lost count from another thread doesn't matter.
    Bump(site.calls, 1);
    Bump(site.total, dt);
    Bump(site.self, dt > child ? dt - child : 0);
  }
};
#endif  // XPS360_SECTION_TIMERS
}  // namespace ps5scope
}  // namespace xe
// XPS360 2n: lap timer. Mark(site) books the time since the last mark (minus
// timed calls made in between) to site and takes it out of the enclosing
// timer's own time.
namespace xe {
namespace ps5scope {
struct Lap {
  uint64_t t;
  uint64_t child;
  static uint64_t Children() {
    Timer<true>* c = Timer<true>::current;
    return c ? c->child : 0;
  }
#if XPS360_SECTION_TIMERS
  Lap() : t(__builtin_ia32_rdtsc()), child(Children()) {}
#else
  Lap() : t(0), child(0) {}  // XPS360 5k: no clock read (timers out)
#endif
  void Mark(Site& site) {
#if !XPS360_SECTION_TIMERS
    return;
#endif
    const uint64_t now = __builtin_ia32_rdtsc();
    const uint64_t children = Children();
    const uint64_t dt = now - t, dc = children - child;
    const uint64_t own = dt > dc ? dt - dc : 0;
    Bump(site.calls, 1);
    Bump(site.total, dt);
    Bump(site.self, own);
    if (Timer<true>* c = Timer<true>::current) {
      c->child += own;
    }
    t = now;
    child = Children();
  }
};
}  // namespace ps5scope
}  // namespace xe
#define XPS360_LAP_START() ::xe::ps5scope::Lap xps360_lap
#define XPS360_LAP(label)                                                   \
  do {                                                                      \
    static ::xe::ps5scope::Site xps360_lap_site(label, __FILE__, __LINE__); \
    xps360_lap.Mark(xps360_lap_site);                                       \
  } while (false)
#define XPS360_SCOPE_CAT2(a, b) a##b
#define XPS360_SCOPE_CAT(a, b) XPS360_SCOPE_CAT2(a, b)
#define XPS360_SCOPE(label)                                                    \
  static ::xe::ps5scope::Site XPS360_SCOPE_CAT(xps360_site_, __LINE__)(        \
      label, __FILE__, __LINE__);                                              \
  ::xe::ps5scope::Timer<::xe::ps5scope::InGpuCode(__FILE__)>                        XPS360_SCOPE_CAT(xps360_timer_, __LINE__)(                               \
      XPS360_SCOPE_CAT(xps360_site_, __LINE__))
#endif  // XPS360 2i

#ifndef XE_OPTION_PROFILING
#define XE_OPTION_PROFILING 0
#endif

#ifndef XE_OPTION_PROFILING_UI
#define XE_OPTION_PROFILING_UI 0
#endif

#if XE_OPTION_PROFILING
// Pollutes the global namespace. Yuck.
// These three change the layout of the profiler state, so profiling.cc repeats
// them verbatim before it includes microprofile for the implementation. Keep
// the two lists in sync.
#define MICROPROFILE_MAX_THREADS 256
// Do not raise. One token is taken per guest function and the guest budget in
// profiling.cc is what stops FTRACE logging every guest call: past it
// GetGuestFunctionToken hands back MICROPROFILE_INVALID_TOKEN, which
// MicroProfileEnter drops on the floor.
// With more tokens the command processor thread overruns its log ring within a
// frame and microprofile's asserts, which are live in release builds, fire.
// Per function execution counts come from the coverage counters instead.
#define MICROPROFILE_MAX_TIMERS 1024
// Nothing here uses meta counters, and they cost 5 arrays per slot sized by
// the timer count.
#define MICROPROFILE_META_MAX 1
#include <microprofile/microprofile.h>
#endif  // XE_OPTION_PROFILING

namespace xe {
namespace ui {
class ImmediateDrawer;
class MicroprofileDrawer;
class Presenter;
class Window;
}  // namespace ui
}  // namespace xe

namespace xe {

#if XE_OPTION_PROFILING

// Defines a profiling scope for CPU tasks.
// Use `SCOPE_profile_cpu(name)` to activate the scope.
#define DEFINE_profile_cpu(name, group_name, scope_name) \
  MICROPROFILE_DEFINE(name, group_name, scope_name,      \
                      xe::Profiler::GetColor(scope_name))

// Declares a previously defined profile scope. Use in a translation unit.
#define DECLARE_profile_cpu(name) MICROPROFILE_DECLARE(name)

// Defines a profiling scope for GPU tasks.
// Use `COUNT_profile_gpu(name)` to activate the scope.
#define DEFINE_profile_gpu(name, group_name, scope_name) \
  MICROPROFILE_DEFINE_GPU(name, group_name, scope_name,  \
                          xe::Profiler::GetColor(scope_name))

// Declares a previously defined profile scope. Use in a translation unit.
#define DECLARE_profile_gpu(name) MICROPROFILE_DECLARE_GPU(name)

// Enters a previously defined CPU profiling scope, active for the duration
// of the containing block.
#define SCOPE_profile_cpu(name) MICROPROFILE_SCOPE(name)

// Enters a CPU profiling scope, active for the duration of the containing
// block. No previous definition required.
#define SCOPE_profile_cpu_i(group_name, scope_name) \
  MICROPROFILE_SCOPEI(group_name, scope_name,       \
                      xe::Profiler::GetColor(scope_name))

// Enters a CPU profiling scope by function name, active for the duration of
// the containing block. No previous definition required.
#define SCOPE_profile_cpu_f(group_name)         \
  MICROPROFILE_SCOPEI(group_name, __FUNCTION__, \
                      xe::Profiler::GetColor(__FUNCTION__))

// Enters a previously defined GPU profiling scope, active for the duration
// of the containing block.
#define SCOPE_profile_gpu(name) MICROPROFILE_SCOPEGPU(name)

// Enters a GPU profiling scope, active for the duration of the containing
// block. No previous definition required.
#define SCOPE_profile_gpu_i(group_name, scope_name) \
  MICROPROFILE_SCOPEGPUI(group_name, scope_name,    \
                         xe::Profiler::GetColor(scope_name))

// Enters a GPU profiling scope by function name, active for the duration of
// the containing block. No previous definition required.
#define SCOPE_profile_gpu_f(group_name)            \
  MICROPROFILE_SCOPEGPUI(group_name, __FUNCTION__, \
                         xe::Profiler::GetColor(__FUNCTION__))

// Adds a number to a counter
#define COUNT_profile_add(name, count) MICROPROFILE_COUNTER_ADD(name, count)

// Subtracts a number to a counter
#define COUNT_profile_sub(name, count) MICROPROFILE_COUNTER_SUB(name, count)

// Sets a counter's value
#define COUNT_profile_set(name, count) MICROPROFILE_COUNTER_SET(name, count)

// Tracks a CPU value counter.
#define COUNT_profile_cpu(name, count) MICROPROFILE_META_CPU(name, count)

// Tracks a GPU value counter.
#define COUNT_profile_gpu(name, count) MICROPROFILE_META_GPU(name, count)

// Returns a cached CPU token naming a guest function by its address (group
// "guestfn", name = 8-hex address). Thread-safe. Used to profile guest code by
// address from the JIT dispatch and function tracers.
MicroProfileToken GetGuestFunctionToken(uint32_t guest_address);

#else

#define DEFINE_profile_cpu(name, group_name, scope_name)
#define DEFINE_profile_gpu(name, group_name, scope_name)
#define DECLARE_profile_cpu(name)
#define DECLARE_profile_gpu(name)
#define SCOPE_profile_cpu(name) \
  do {                          \
  } while (false)
#if XE_PLATFORM_PS5  // XPS360 2i
#define SCOPE_profile_cpu_f(name) XPS360_SCOPE(__func__)
#define SCOPE_profile_cpu_i(group_name, scope_name) XPS360_SCOPE(scope_name)
#else
#define SCOPE_profile_cpu_f(name) \
  do {                            \
  } while (false)
#define SCOPE_profile_cpu_i(group_name, scope_name) \
  do {                                              \
  } while (false)
#endif
#define SCOPE_profile_gpu(name) \
  do {                          \
  } while (false)
#define SCOPE_profile_gpu_f(name) \
  do {                            \
  } while (false)
#define SCOPE_profile_gpu_i(group_name, scope_name) \
  do {                                              \
  } while (false)
#define COUNT_profile_add(name, count) \
  do {                                 \
  } while (false)
#define COUNT_profile_sub(name, count) \
  do {                                 \
  } while (false)
#define COUNT_profile_set(name, count) \
  do {                                 \
  } while (false)
#define COUNT_profile_cpu(name, count) \
  do {                                 \
  } while (false)
#define COUNT_profile_gpu(name, count) \
  do {                                 \
  } while (false)

#ifndef MICROPROFILE_TEXT_WIDTH
#define MICROPROFILE_TEXT_WIDTH 1
#define MICROPROFILE_TEXT_HEIGHT 1
#endif  // !MICROPROFILE_TEXT_WIDTH

#endif  // XE_OPTION_PROFILING

class Profiler {
 public:
  static bool is_enabled();
  static bool is_visible();

  // Initializes the profiler. Call at startup.
  static void Initialize();
  // Dumps data to stdout.
  static void Dump();
  // Clears the aggregate and accumulates from here on rather than tumbling
  // every N frames, so the timers cover the same window as anything else
  // gathered alongside them.
  static void ResetAggregation();

  // Appends an extra section to the CSV dump. Layers that base cannot reach
  // register their own tables this way. Writers run in registration order
  // after the profiler's own sections, and must unregister before they die.
  using DumpSectionWriter = std::function<void(FILE*)>;
  static uintptr_t RegisterDumpSection(DumpSectionWriter writer);
  static void UnregisterDumpSection(uintptr_t id);

  // Cleans up profiling, releasing all memory.
  static void Shutdown();

  // Computes a color from the given string.
  static uint32_t GetColor(const char* str);

  // Activates the calling thread for profiling.
  // This must be called immediately after launching a thread.
  static void ThreadEnter(const char* name = nullptr);
  // Deactivates the calling thread for profiling.
  static void ThreadExit();

  // Opaque profiler log. All profiling state, including the scope stack, lives
  // in one of these, and the profiler keys them by host thread. A unit of
  // execution that is not a host thread, such as a fiber multiplexed onto a
  // dispatch thread, needs its own log installed while it runs or its scopes
  // interleave with every other fiber sharing that thread.
  using ThreadLogHandle = void*;

  // Creates a log bound to no thread. Null if the profiler is out of slots, in
  // which case the caller profiles into whatever log is already current.
  static ThreadLogHandle CreateThreadLog(const char* name);
  // Makes |log| the calling thread's log, returning the one it replaced.
  static ThreadLogHandle SwapThreadLog(ThreadLogHandle log);
  // Returns |log| to the pool. Never pass a log that is currently installed on
  // another thread.
  static void RetireThreadLog(ThreadLogHandle log);

  static void ToggleDisplay();
  static void TogglePause();

  // Initializes input for the given window and drawing for the given presenter
  // and immediate drawer.
  static void SetUserIO(size_t z_order, ui::Window* window,
                        ui::Presenter* presenter,
                        ui::ImmediateDrawer* immediate_drawer);
  // Gets the current drawer, if any.
  static ui::MicroprofileDrawer* drawer() {
#if XE_OPTION_PROFILING_UI
    return drawer_.get();
#else
    return nullptr;
#endif
  }
  // Presents the profiler to the bound display, if any.
  static void Present(ui::UIDrawContext& ui_draw_context);
  // Starts a new frame on the profiler
  static void Flip();

 private:
#if XE_OPTION_PROFILING
  class ProfilerWindowInputListener final : public ui::WindowInputListener {
   public:
    void OnKeyDown(ui::KeyEvent& e) override;
    void OnKeyUp(ui::KeyEvent& e) override;
#if XE_OPTION_PROFILING_UI
    void OnMouseDown(ui::MouseEvent& e) override;
    void OnMouseMove(ui::MouseEvent& e) override;
    void OnMouseUp(ui::MouseEvent& e) override;
    void OnMouseWheel(ui::MouseEvent& e) override;
#endif  // XE_OPTION_PROFILING_UI
  };
  // For now, no need for OnDpiChanged in a WindowListener because redrawing is
  // done continuously.

#if XE_OPTION_PROFILING_UI
  class ProfilerUIDrawer final : public ui::UIDrawer {
   public:
    void Draw(ui::UIDrawContext& context) override;
  };
#endif  // XE_OPTION_PROFILING_UI

#if XE_OPTION_PROFILING_UI
  static void SetMousePosition(int32_t x, int32_t y, int32_t wheel_delta);
#endif  // XE_OPTION_PROFILING_UI
  static void PostInputEvent();

  static ProfilerWindowInputListener input_listener_;
  static size_t z_order_;
  static ui::Window* window_;
#if XE_OPTION_PROFILING_UI
  static ProfilerUIDrawer ui_drawer_;
  static ui::Presenter* presenter_;
  static std::unique_ptr<ui::MicroprofileDrawer> drawer_;
  static bool dpi_scaling_;
#endif  // XE_OPTION_PROFILING_UI
#endif  // XE_OPTION_PROFILING
};

}  // namespace xe

#endif  // XENIA_BASE_PROFILING_H_
