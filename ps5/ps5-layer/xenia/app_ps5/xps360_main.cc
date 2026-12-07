/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * The PS5 title's entry (first-boot build).                                  *
 *                                                                            *
 *  - Everything lives in /data/xps360 (log, content, cache).                 *
 *  - /data/xps360/boot.txt names what to start: a .xex, a game folder's     *
 *    default.xex, or a disc image. Default: games/GTAIV/default.xex.        *
 *  - First boot runs the CPU and kernel only: null graphics, no-op audio,   *
 *    no input. A heartbeat line every 5 s shows the title is still alive    *
 *    and how far the guest got.                                              *
 ******************************************************************************
 */

#include <fcntl.h>
#include <pthread.h>
#include <ps5platform/kernel.h>

#include <algorithm>
#include <cctype>   // XPS360 6i
#include <cerrno>   // XPS360 6i
#include <cstring>
#include <ctime>    // XPS360 6i
#include <thread>
#include <signal.h>
#include <sys/stat.h>
#include <ucontext.h>
#include <unistd.h>

#include <cstdio>
#include <atomic>
#include <deque>
#include <chrono>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "third_party/tomlplusplus/toml.hpp"
#include "xenia/apu/audio_out_ps5.h"
#include "xenia/apu/nop/nop_audio_system.h"
#include "xenia/base/clock.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/xps360_stats.h"  // XPS360 8n breath
#include "xenia/base/xps360_timeline.h"  // XPS360 5y
#include "xenia/base/xps360_writer.h"  // XPS360 6p
#include "xenia/app_ps5/xps360_aot.h"  // XPS360 5y early pack
#include "xenia/base/memory.h"
#include "xenia/emulator.h"
#include "xenia/gpu/null/null_graphics_system.h"
#include "xenia/gpu/vulkan/vulkan_graphics_system.h"
#include "xenia/app_ps5/dualsense_input_ps5.h"
#include "xenia/app_ps5/xps360_launcher.h"  // XPS360 5m
#include "xenia/app_ps5/xps360_library.h"   // XPS360 lerr (DriveName, kDir)
#include "xenia/app_ps5/xui360/game_overlay.h"  // XPS360 ui4
#include "xenia/app_ps5/xui360/perf_hud.h"      // XPS360 gset
#include "xenia/app_ps5/xui360/accounts.h"      // XPS360 ui9 (players 2-4)
#include "xenia/kernel/xam/profile_manager.h"  // XPS360 ui9
#include "xenia/kernel/xam/xam_state.h"        // XPS360 ui9
#include "xenia/kernel/xam/xam_module.h"       // XPS360 mcrl (loader data)
#include "xenia/apu/audio_system.h"             // XPS360 ui5 (pause)
#include "xenia/base/clock.h"                   // XPS360 ui5 (pause)
#include "xenia/base/xps360_pause.h"            // XPS360 ui5 (pause)
#include "xenia/ui/vulkan/vulkan_provider.h"    // XPS360 ui4
#include "xenia/hid/input_driver.h"
#include "xenia/base/threading.h"
#include "xenia/cpu/xps360_native.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/xam/content_manager.h"   // XPS360 5i
#include "xenia/vfs/devices/disc_image_device.h"  // XPS360 5i
#include "xenia/vfs/devices/disc_zarchive_device.h"  // XPS360 zar
#include "xenia/vfs/zar_metadata.h"                  // XPS360 zar
#include "xenia/vfs/devices/xcontent_container_device.h"  // XPS360 ui8
#include "xenia/vfs/virtual_file_system.h"        // XPS360 5i
#include "xenia/vfs/xex_metadata.h"               // XPS360 cc-a
#include "xenia/base/xps360_gamefix.h"            // XPS360 gfx include
#include <optional>                               // XPS360 cc-a
#include <dirent.h>                               // XPS360 5i
#include "xenia/gpu/graphics_system.h"
#include "third_party/imgui/imgui.h"
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "third_party/stb/stb_image_write.h"
#include "xenia/ui/graphics_provider.h"
#include "xenia/ui/imgui_dialog.h"
#include "xenia/ui/imgui_drawer.h"
#include "xenia/ui/immediate_drawer.h"
#include "xenia/ui/presenter.h"
#include "xenia/ui/vulkan/xps360_pq.h"  // XPS360 pq (test tool)
#include "xenia/base/xps360_release.h"  // XPS360 rel1
#include "xenia/ui/window.h"
#include "xenia/ui/windowed_app_context_ps5.h"

// XPS360 ui9: app_ps5/dualsense_input_ps5.cc (players 2-4).
void XPS360ExtraPadsStart(std::function<void(int)> on_connect);
DEFINE_bool(ps5_auto_profiles, true,
            "XPS360 mp: a player 2-4 whose profile is Automatic (Settings > "
            "Profile) signs in the first free profile when their controller "
            "comes. Off: they play without one until chosen.",
            "XPS360");
DECLARE_path(log_file);
DECLARE_bool(log_to_stdout);
DECLARE_string(gpu);
DECLARE_string(apu);
DECLARE_int32(log_level);
DECLARE_int32(license_mask);  // XPS360 xbla (kernel/xam/xam_content.cc)

extern "C" int sceSystemServiceHideSplashScreen(void);
extern "C" int32_t sceKernelAvailableFlexibleMemorySize(size_t* available);
DECLARE_int32(vulkan_pipeline_creation_threads);
DECLARE_bool(async_shader_compilation);
DECLARE_string(render_target_path);
DECLARE_bool(depth_float24_convert_in_pixel_shader);
DECLARE_bool(depth_float24_round);
DECLARE_bool(guest_scheduler_stats);
DECLARE_bool(mount_cache);  // XPS360 5q (emulator.cc)
DECLARE_bool(shared_memory_zero_copy);
DECLARE_bool(ps5_zc_fence_hold);  // XPS360 7x (gpu/command_processor.cc)
DECLARE_int32(draw_resolution_scale_x);  // XPS360 8a (gpu/texture_cache.cc)
DECLARE_int32(draw_resolution_scale_y);  // XPS360 8a
// XPS360 cc-a: the driver's quick-lite path (gpu/vulkan/vulkan_pipeline_cache.cc).
DECLARE_bool(ps5_quick_lite);
DECLARE_bool(ps5_gpl);  // XPS360 GPL3 (ui/vulkan/vulkan_device.cc)
DECLARE_bool(ps5_trainer);              // XPS360 trainer (xui360/trainer.cc)
namespace xps360::trainer {
bool WantedForThisGame(uint32_t title_id);  // XPS360 trv (xui360/trainer.cc)
}
DECLARE_bool(writable_code_segments);  // XPS360 trainer (cpu/xex_module.cc)
// XPS360 120hz (app_ps5/vclock_ps5.cc): 120 Hz output for this start.
DECLARE_bool(ps5_120hz_fps_patches);
DECLARE_string(ps5_game_patches);  // XPS360 gpatch (patcher/patch_db.cc)
extern "C" int xps360_want_120hz;
namespace xe::ui::vulkan {
int32_t Xps360FrameGenMethod();  // XPS360 fg120 (ui/vulkan/xps360_fgen.inc)
}
// XPS360 cc-a: per-game settings files by title id (off: config/ not read).
DEFINE_bool(ps5_game_settings_files, false,
            "XPS360 cc-a: also read /data/xps360/config/<TITLEID>.toml (flat "
            "name = value lines) for the booted game, before games/<name>.toml "
            "and settings.toml (later files win). The title id comes from the "
            "boot target's default.xex header before anything starts. The "
            "settings the app sets itself at start-up (gpu, apu, render path, "
            "async compile, zero-copy, resolution scale, depth float24, log, "
            "creation threads) are ignored in those files. Off: config/ is not "
            "read.",
            "XPS360");
// Run 32 (tools/patch_src_ps5.py 1o): vertex/index buffers unwatched under
// zero-copy.
DEFINE_bool(ps5_unwatched_buffers, true,
            "XPS360: under zero-copy, don't write-watch vertex/index buffers "
            "(the GPU reads guest RAM in place).",
            "GPU");
// Run 33 (tools/patch_src_ps5.py 1p, 1q).
DEFINE_bool(ps5_gpu_all_views, false,
            "XPS360: map every guest memory view for the GPU (old behaviour); "
            "off = only the view Vulkan imports.",
            "GPU");
// XPS360 Native on the console, NP1 (app_ps5/llvm_probe_ps5.cc).
// XPS360 5y: debug tools off in normal use (user's Guitar Hero II session:
// L3+R3 fired the GPU frame capture, 47 resolved buffers written to disk, a
// 2.1 s freeze). Each one is a settings.toml switch for test runs.
DEFINE_bool(ps5_debug_pad_combos, false,
            "XPS360 5y: debug pad combos in game: L3+R3 = screenshot + GPU "
            "frame capture (all draws and resolved buffers to the log/disk), "
            "L1+R1+D-pad = hide draw classes. Off: the game gets these buttons "
            "and nothing else happens.",
            "XPS360");
DEFINE_int32(ps5_auto_screenshot_s, 0,
             "XPS360 5y: a full-size PNG of the game every N seconds to "
             "/data/xps360/shots (0 = off; was 30: a GPU readback through the "
             "UI thread + PNG encode + 1-3 MB disk write each time).",
             "XPS360");
DEFINE_bool(ps5_llvm_probe, false,  // XPS360 5y: was true (startup debug probe)
            "XPS360: at start, compile and run test code with LLVM on the "
            "console and log the result.",
            "CPU");
DEFINE_bool(ps5_battle, false,
            "XPS360: way-3 battle - compile the test functions with LLVM on "
            "the console and time them against the native module (B vs C).",
            "CPU");
// Way 3 for real (W1/W2): every function compiled with LLVM on the PS5 in the
// background and swapped in; the JIT runs it until then.
DEFINE_bool(ps5_way3, true,
            "XPS360: way 3 - compile every game function with LLVM on the "
            "console in the background and swap it in (the JIT runs first).",
            "CPU");
DEFINE_bool(ps5_way3_selftest, false,
            "XPS360: run Edge's PowerPC instruction tests through the JIT and "
            "way 3 at start, log the results, and don't start the game.",
            "CPU");
DEFINE_bool(ps5_pin_gpu_threads, false,
            "XPS360: GPU Commands thread on CPU 6, GPU Submit thread on CPU 8.",
            "XPS360");
DEFINE_bool(ps5_skip_noop_draws, true,
            "XPS360: skip draws that write no colour, depth or stencil (no queries, no memexport).",
            "XPS360");
DEFINE_bool(ps5_small_resolve_sync, false,
            "XPS360: hold the next guest signal until a small resolve has finished on the GPU (2w test).",
            "XPS360");
DEFINE_bool(ps5_skip_same_rt_update, true,
            "XPS360: skip the render-target Update when its inputs match the previous draw.",
            "XPS360");
DEFINE_bool(ps5_skip_same_sysconst, true,
            "XPS360: skip recomputing system constants when their inputs match the previous draw.",
            "XPS360");
DEFINE_bool(ps5_sysconst_split, true,
            "XPS360: refresh only per-draw system constants when the state part is unchanged.",
            "XPS360");
DEFINE_bool(ps5_resolve_to_texture, true,
            "XPS360: copy a resolved render target straight into a matching texture (no reload from guest RAM).",
            "XPS360");
DEFINE_bool(ps5_memory_recycler, true,
            "XPS360: keep freed device-local Vulkan memory for reuse instead of returning it to the kernel.",
            "XPS360");
DEFINE_uint32(ps5_texture_count_cap, 6000,
              "XPS360: evict least-recently-used textures above this many (0 = no cap).",
              "XPS360");
DEFINE_bool(ps5_clamp_7e3, false,
            "XPS360: host render target path - clamp 7e3 colour outputs like the Xbox 360.",
            "XPS360");
DEFINE_bool(ps5_bindless_textures, false,
            "XPS360: pixel-shader textures and samplers through one bindless descriptor set (read at start).",
            "XPS360");
DEFINE_uint32(ps5_gpu_split, 0,
              "XPS360: GPU command thread split. 0 = one thread as before, 1 = "
              "step 1: front register file + record log replayed on the same "
              "thread (no speedup, proves the record set).",
              "XPS360");
DEFINE_uint32(ps5_gpu_split_verify, 0,
              "XPS360: with ps5_gpu_split=1, compare front and back register "
              "files: 1 = every swap + every 256th draw, 2 = every draw (slow).",
              "XPS360");
DEFINE_uint32(ps5_gpu_split_predict, 3,
              "XPS360 6d: with ps5_gpu_split>=2, memory waits answered without "
              "parking B: bit 0 = scratch register write-backs carry their "
              "value (like fences), bit 1 = look past a pending INTERRUPT "
              "record (its guest callback runs later, as on the real GPU).",
              "XPS360");
DEFINE_uint32(ps5_gpu_split_predict_verify, 0,
              "XPS360 6d: 1 = every predicted memory wait still parks B and "
              "checks the prediction against guest RAM afterwards (counted, "
              "first mismatches logged).",
              "XPS360");
DEFINE_uint32(ps5_gpu_split_b_cpu, 10,
              "XPS360: with ps5_gpu_split>=2 and ps5_pin_gpu_threads, the CPU "
              "thread B (GPU Builder) is pinned to.",
              "XPS360");
DEFINE_uint32(ps5_mid_frame_submit_draws, 0,
              "XPS360: end the GPU submission every this many draws (at the next render target change, or mid-pass after 1.5x), so the GPU starts the frame before the swap; 0 = off (test value 1300).",
              "GPU");
DEFINE_bool(ps5_auto_readback, true,
            "XPS360: small resolves reach guest RAM only complete, copied after their GPU work finished (3m).",
            "XPS360");
DEFINE_uint32(ps5_auto_readback_max_kb, 512,
              "XPS360: largest resolve (KB) staged by ps5_auto_readback (0 = none).",
              "XPS360");
DEFINE_bool(ps5_async_submit, true,
            "XPS360: Vulkan replay and submit on a second core (GPU Submit thread).",
            "XPS360");
DEFINE_bool(ps5_resolve_full_barrier, false,
            "XPS360: full GPU memory barrier after every resolve copy (dot lattice test).",
            "XPS360");
DEFINE_bool(ps5_texture_blit, false,
            "XPS360: Edge's compute-blit texture upload (true) or the plain buffer copy "
            "(false, default: the blit left a dot lattice in GTA IV on the PS5).",
            "XPS360");
DEFINE_bool(ps5_way3_no_jit, false,
            "XPS360: way 3 defines every function natively before it first runs (disk "
            "cache or LLVM right then); the JIT only gets what way 3 can't translate.",
            "XPS360");
// XPS360 5b: the persistent native-code cache, ON (5d fixed it; GTA IV 2nd launch 59.9 fps, 0 stutters, runs aot5d_2/3).
DEFINE_bool(ps5_way3_cache, true,
            "XPS360: keep way-3 compiled functions on disk per game, build and "
            "LLVM key (/data/xps360/w3cache/v2/<xex>/<build>-<key>.w3pack); a "
            "later launch links them instead of compiling.",
            "XPS360");
DEFINE_int32(ps5_way3_workers, 2, "XPS360: LLVM compile threads for way 3.",
             "CPU");
// Run 37 (tools/patch_src_ps5.py 1x).
DEFINE_bool(ps5_points_in_vs, true,
            "XPS360: expand point sprites in the vertex shader instead of a "
            "geometry shader (GTA IV particles showed as single pixels).",
            "GPU");
// XPS360 Native (cpu/xps360_native.h): per-game native CPU modules.
DEFINE_bool(ps5_native, false,
            "XPS360: run a game's native CPU module when the eboot carries one "
            "for the booted executable (off = JIT only).",
            "CPU");
DECLARE_bool(guest_scheduler);
DECLARE_string(launch_module);  // XPS360 mcrl (emulator.cc)
// Run 34 (tools/patch_src_ps5.py 1t, 1u).
DEFINE_bool(ps5_skip_same_constants, true,
            "XPS360: a shader-constant write with the same bits changes nothing "
            "(no constant buffer re-upload).",
            "GPU");
DEFINE_uint32(ps5_readback_max_kb, 512,
              "XPS360: read-watch (CPU readback ordering) only resolves up to "
              "this size in KiB; 0 = every resolve (Edge's behaviour).",
              "GPU");
DEFINE_uint32(ps5_invalidation_window_kb, 16,
              "XPS360: how far a CPU write's speculative GPU-memory "
              "invalidation may reach, in KiB (0 = Edge's 64-unit block).",
              "GPU");
DEFINE_bool(ps5_smooth_alpha_to_coverage, true,
            "XPS360: one alpha-to-coverage threshold per pixel instead of the "
            "Xenos 2x2 dither (no dot grid at 1x MSAA).",
            "GPU");
namespace xe {
void XPS360FlushSyncLog();  // logging.cc (patched): crash-path drain
}
int main(int argc, char** argv);
extern "C" void __real_pthread_set_name_np(pthread_t thread, const char* name);
extern std::atomic<uint16_t> xps360_pad_buttons;
std::atomic<int> xps360_capture_request{0};  // GPU run 2 (vulkan_command_processor.cc)
// Remote pad (dualsense_input_ps5.cc).
extern std::atomic<uint32_t> xps360_remote_active;
extern std::atomic<uint16_t> xps360_remote_buttons;
extern std::atomic<int16_t> xps360_remote_sticks[4];
extern std::atomic<uint8_t> xps360_remote_triggers[2];
// GPU run 3: debug switches, bit 0 = skip alpha-to-mask draws, 1 = skip draws
// into MSAA targets, 2 = skip draws with a <=32x32 texture, 3 = skip points.
std::atomic<uint32_t> xps360_debug_skip{0};
// Load-bias anchor for the import check (tools/link-title.sh records its
// link address as "main" in /app0/imports.txt).
// A data object: the import table is data, and taking a function's address
// on the console came out 0xB0 off its symbol (run 9).
extern "C" __attribute__((used)) volatile uint64_t xps360_bias_anchor = 0x58505333360ull;

// XPS360 gset: for the Guide (xui360/game_overlay.cc): the boot target (its
// Restart game) and the game's own toml, games/<name>.toml (its "Save for
// this game").
std::string xps360_gset_boot_target;
std::string xps360_game_settings_file;

namespace {

constexpr const char* kRoot = "/data/xps360";

// XPS360 5m: the launcher's one-shot choice (/data/xps360/launch.txt, read
// and deleted at start) boots like boot.txt and wins over it.
std::string g_launch_choice;

std::string ReadBootTarget() {
  if (!g_launch_choice.empty()) {
    return g_launch_choice[0] == '/' ? g_launch_choice
                                     : std::string(kRoot) + "/" + g_launch_choice;
  }
  std::ifstream f(std::string(kRoot) + "/boot.txt");
  std::string line;
  if (f && std::getline(f, line)) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' ||
                             line.back() == ' ')) {
      line.pop_back();
    }
    if (!line.empty()) {
      return line[0] == '/' ? line : std::string(kRoot) + "/" + line;
    }
  }
  return std::string(kRoot) + "/games/GTAIV/default.xex";
}

// ------------------------------------------------- XPS360 5i: game folders
// boot.txt may name a game's own folder (games/GTAV). It starts the folder's
// default.xex, else its play disc: the first .iso in name order whose name
// does not say "install". Every other .iso in a game's own folder is an
// install disc candidate (mounted if it has a content tree); in games/ itself
// only .iso files named "...install..." are (other games live there).
bool IsDirectory(const std::string& path) {
  struct stat st {};
  return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::string LowerCase(std::string s) {
  for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string StripSlashes(std::string s) {
  while (s.size() > 1 && s.back() == '/') s.pop_back();
  return s;
}

std::vector<std::string> ListIsos(const std::string& dir) {
  std::vector<std::string> names;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) {
      const std::string name = e->d_name;
      // XPS360 zar: .zar (ZArchive) discs count as disc images too.
      if (name.size() > 4 && (LowerCase(name.substr(name.size() - 4)) == ".iso" ||
                              LowerCase(name.substr(name.size() - 4)) == ".zar")) {
        names.push_back(name);
      }
    }
    closedir(d);
  }
  std::sort(names.begin(), names.end());
  return names;
}

std::string ResolveBootFolder(const std::string& raw) {
  if (!IsDirectory(raw)) return raw;
  const std::string dir = StripSlashes(raw);
  if (access((dir + "/default.xex").c_str(), F_OK) == 0) {
    return dir + "/default.xex";
  }
  for (const std::string& iso : ListIsos(dir)) {
    if (LowerCase(iso).find("install") == std::string::npos) {
      return dir + "/" + iso;
    }
  }
  // XPS360 xbla: an Arcade / Games on Demand package in the folder
  // (<TitleID>/<ContentType>/<package>); a folder left as the target would
  // boot as an extracted indie game.
  const std::string package = xps360::launcher::GamePackageIn(dir);
  if (!package.empty()) return package;
  return raw;
}

std::vector<std::string> FindInstallDiscs(const std::string& target) {
  std::vector<std::string> result;
  const size_t slash = target.find_last_of('/');
  if (slash == std::string::npos) return result;
  const std::string dir = target.substr(0, slash);
  // XPS360 ui8: a disc chosen by itself outside the games folder (Add Games:
  // a USB folder of many games) is a loose disc too - only "...install..."
  // discs beside it count.
  const std::string games = std::string(kRoot) + "/games";
  const bool loose_outside = StripSlashes(ReadBootTarget()) == target &&
                             target.rfind(games + "/", 0) != 0 &&
                             target.rfind(std::string(kRoot) + "/", 0) != 0;
  const bool games_root = StripSlashes(dir) == games || loose_outside;
  for (const std::string& iso : ListIsos(dir)) {
    const std::string path = dir + "/" + iso;
    if (path == target) continue;
    if (games_root && LowerCase(iso).find("install") == std::string::npos) {
      continue;
    }
    result.push_back(path);
  }
  return result;
}

// ------------------------------------------------------------ crash catcher
// XPS360 fcr decl: way 3 worker states for the dump (way3_ps5.cc).
extern "C" int XPS360Way3CrashLine(char* out, int room);
extern "C" int pthread_getthreadid_np(void);
// Last stop for a fault nobody handled (Edge's handler chains here). Writes
// the fault, the stage the title was in, and every stack word that points into
// the title's code, as LINK addresses: symbolize on the PC with
//   llvm-symbolizer-18 -e ~/ps5/xps360/link/llvm-pie.elf 0x...
// Only async-signal-safe calls (open/write/_exit).
uint64_t g_bias = 0;
const char* volatile g_stage = "start";
int g_crash_fd = -1;

void PutHex(char*& p, uint64_t v) {
  static const char hex[] = "0123456789abcdef";
  *p++ = '0';
  *p++ = 'x';
  bool started = false;
  for (int i = 60; i >= 0; i -= 4) {
    const int d = (v >> i) & 0xF;
    if (d || started || i == 0) {
      *p++ = hex[d];
      started = true;
    }
  }
}
void PutStr(char*& p, const char* s) {
  while (*s) *p++ = *s++;
}

void DumpContext(const char* what, int sig, siginfo_t* info, void* ctx) {
  auto& mc = reinterpret_cast<ucontext_t*>(ctx)->uc_mcontext;
  char buf[8192];
  char* p = buf;
  PutStr(p, "\nX> ");
  PutStr(p, what);
  PutStr(p, " signal ");
  PutHex(p, uint64_t(sig));
  PutStr(p, " at stage '");
  PutStr(p, g_stage);
  PutStr(p, "'\nX> fault address ");
  PutHex(p, uint64_t(info->si_addr));
  PutStr(p, "\nX> rip ");
  PutHex(p, uint64_t(mc.mc_rip));
  PutStr(p, " (link ");
  PutHex(p, uint64_t(mc.mc_rip) - g_bias);
  PutStr(p, ")  rsp ");
  PutHex(p, uint64_t(mc.mc_rsp));
  {  // XPS360 fcr regs: the registers, the host thread, way 3's workers.
    const uint64_t regs[15] = {
        uint64_t(mc.mc_rax), uint64_t(mc.mc_rbx), uint64_t(mc.mc_rcx),
        uint64_t(mc.mc_rdx), uint64_t(mc.mc_rsi), uint64_t(mc.mc_rdi),
        uint64_t(mc.mc_rbp), uint64_t(mc.mc_r8),  uint64_t(mc.mc_r9),
        uint64_t(mc.mc_r10), uint64_t(mc.mc_r11), uint64_t(mc.mc_r12),
        uint64_t(mc.mc_r13), uint64_t(mc.mc_r14), uint64_t(mc.mc_r15)};
    static const char* const names[15] = {
        "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "r8",
        "r9",  "r10", "r11", "r12", "r13", "r14", "r15"};
    PutStr(p, "\nX> regs");
    for (int i = 0; i < 15; ++i) {
      PutStr(p, " ");
      PutStr(p, names[i]);
      PutStr(p, "=");
      PutHex(p, regs[i]);
    }
    PutStr(p, "\nX> host thread ");
    PutHex(p, uint64_t(uint32_t(pthread_getthreadid_np())));
    p += XPS360Way3CrashLine(p, 1500);
  }
  PutStr(p, "\nX> stack code addresses (link):");
  const uint64_t* sp = reinterpret_cast<const uint64_t*>(mc.mc_rsp);
  // Only as far as the stack's mapping goes (run 5: a scan past it faulted).
  void *map_start = nullptr, *map_end = nullptr;
  uint32_t map_prot = 0;
  int words = 0;
  if (sceKernelQueryMemoryProtection(reinterpret_cast<void*>(mc.mc_rsp),
                                     &map_start, &map_end, &map_prot) == 0 &&
      (map_prot & 1)) {
    words = int((reinterpret_cast<uint64_t>(map_end) - uint64_t(mc.mc_rsp)) / 8);
  }
  int found = 0;
  for (int i = 0; i < 512 && i < words && found < 40; ++i) {
    const uint64_t v = sp[i];
    if (v >= g_bias + 0x1000 && v < g_bias + 0x6000000) {
      PutStr(p, " ");
      PutHex(p, v - g_bias);
      ++found;
    }
  }
  PutStr(p, "\n");
  if (g_crash_fd >= 0) {
    write(g_crash_fd, buf, size_t(p - buf));
    fsync(g_crash_fd);
  }
}

void OnCrash(int sig, siginfo_t* info, void* ctx) {
  xe::XPS360FlushSyncLog();  // the queued log lines first, then the dump
  DumpContext("CRASH", sig, info, ctx);
  _exit(70);
}

// SIGINFO from the watchdog: where is the main thread right now?
void OnStuck(int sig, siginfo_t* info, void* ctx) {
  DumpContext("STUCK (main thread)", sig, info, ctx);
}

void InstallCrashCatcher() {
  // The one log (run 29): the dump lands after the drained lines.
  g_crash_fd = open("/data/xps360/xps360.log", O_WRONLY | O_APPEND);
  static char alt_stack[64 * 1024];
  stack_t ss{};
  ss.ss_sp = alt_stack;
  ss.ss_size = sizeof(alt_stack);
  sigaltstack(&ss, nullptr);
  struct sigaction sa {};
  sa.sa_sigaction = OnCrash;
  sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
  sigemptyset(&sa.sa_mask);
  for (int s : {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP, SIGABRT}) {
    sigaction(s, &sa, nullptr);
  }
  struct sigaction st {};
  st.sa_sigaction = OnStuck;
  st.sa_flags = SA_SIGINFO | SA_ONSTACK;
  sigemptyset(&st.sa_mask);
  sigaction(SIGINFO, &st, nullptr);
}

// Watchdog: a heartbeat whatever the main thread does (a hang keeps beating,
// a death stops), and a dump of the main thread once it sits 20 s in a stage.
pthread_t g_main_thread;
}  // namespace

namespace xe::gpu::vulkan {
extern std::atomic<uint32_t> g_xps360_guest_swaps;
extern std::atomic<uint32_t> g_xps360_last_frame_us;
}  // namespace xe::gpu::vulkan
// XPS360 6a (gpu/vulkan/xps360_bugrec.inc): the bug recorder's on-screen note.
extern std::atomic<uint64_t> xps360_bugrec_note_until_ms;
extern char xps360_bugrec_note[160];
extern char xps360_settings_note[1024];  // XPS360 7x (xps360_bugrec.inc)
extern char xps360_8a_resolution_note[256];  // XPS360 8a (xps360_bugrec.inc)

namespace {
// FPS counter, as XPSemu shows it: the game's frame rate (guest swaps, not the
// TV's refresh), the average and the last frame time, top left. A borderless
// ImGui window that takes no input (dialogs don't block the guest's pad).
class FpsOverlay final : public xe::ui::ImGuiDialog {
 public:
  explicit FpsOverlay(xe::ui::ImGuiDrawer* drawer) : ImGuiDialog(drawer) {}

 protected:
  void OnDraw(ImGuiIO& io) override {
    const auto now = std::chrono::steady_clock::now();
    const uint32_t swaps =
        xe::gpu::vulkan::g_xps360_guest_swaps.load(std::memory_order_relaxed);
    const double since =
        std::chrono::duration<double>(now - window_start_).count();
    // The worst frame of the window (the overlay draws every TV refresh).
    window_max_ms_ = std::max(
        window_max_ms_,
        xe::gpu::vulkan::g_xps360_last_frame_us.load() / 1000.0);
    if (since >= 0.5) {  // refresh twice a second, like XPSemu's
      fps_ = (swaps - window_swaps_) / since;
      avg_ms_ = swaps != window_swaps_
                    ? since * 1000.0 / (swaps - window_swaps_)
                    : 0.0;
      max_ms_ = window_max_ms_;
      window_max_ms_ = 0.0;
      window_start_ = now;
      window_swaps_ = swaps;
    }
    // Run 33: a fixed size - the text width changing every frame made the
    // box jump and flicker.
    // XPS360 gset: the performance overlay (xui360/perf_hud.cc) takes this
    // corner while it is on. Issue #2: this old box drew while the overlay
    // was Off, so "Off" never hid the counter. The overlay's FPS mode is the
    // FPS counter now; this box stays off for good.
    if (false) {
      ImGui::SetNextWindowPos(ImVec2(12, 12));
      ImGui::SetNextWindowSize(ImVec2(260, 0));
      ImGui::SetNextWindowBgAlpha(0.45f);
      if (ImGui::Begin("##xps360_fps", nullptr,
                       ImGuiWindowFlags_NoDecoration |
                           ImGuiWindowFlags_NoInputs |
                           ImGuiWindowFlags_NoSavedSettings |
                           ImGuiWindowFlags_NoFocusOnAppearing |
                           ImGuiWindowFlags_NoNav)) {
        const ImVec4 color = fps_ >= 55.0   ? ImVec4(0.45f, 1.0f, 0.45f, 1.0f)
                             : fps_ >= 28.0 ? ImVec4(1.0f, 0.85f, 0.3f, 1.0f)
                                            : ImVec4(1.0f, 0.4f, 0.4f, 1.0f);
        ImGui::TextColored(color, "%.0f FPS", fps_);
        ImGui::Text("%5.1f ms avg  %5.1f ms max", avg_ms_, max_ms_);
      }
      ImGui::End();
    }
    // XPS360 6a: the bug recorder's short note (saving / saved), bottom left.
    const uint64_t note_until =
        xps360_bugrec_note_until_ms.load(std::memory_order_acquire);
    if (note_until &&
        uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
                     now.time_since_epoch())
                     .count()) < note_until) {
      ImGui::SetNextWindowPos(ImVec2(12, io.DisplaySize.y - 12), 0,
                              ImVec2(0.0f, 1.0f));
      ImGui::SetNextWindowBgAlpha(0.45f);
      if (ImGui::Begin("##xps360_bugnote", nullptr,
                       ImGuiWindowFlags_NoDecoration |
                           ImGuiWindowFlags_NoInputs |
                           ImGuiWindowFlags_NoSavedSettings |
                           ImGuiWindowFlags_NoFocusOnAppearing |
                           ImGuiWindowFlags_NoNav |
                           ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.3f, 1.0f), "%s",
                           xps360_bugrec_note);
      }
      ImGui::End();
    }
  }

 private:
  std::chrono::steady_clock::time_point window_start_ =
      std::chrono::steady_clock::now();
  uint32_t window_swaps_ = 0;
  double fps_ = 0.0;
  double avg_ms_ = 0.0;
  double max_ms_ = 0.0;
  double window_max_ms_ = 0.0;
};

// Screenshots (run 36): the game's real output image as PNG, for checking
// rendering pixel by pixel (a phone photo of a TV blurs exactly that).
// /data/xps360/shots/shot-NNN-<auto|pad>.png, every 30 s and on L3+R3.
void StartScreenshots(xe::ui::WindowedAppContext& app_context,
                      xe::ui::Presenter* presenter) {
  mkdir("/data/xps360/shots", 0777);
  std::thread([&app_context, presenter] {
    __real_pthread_set_name_np(pthread_self(), "XPS360 Screenshots");
    int shot = 0;
    auto take = [&](const char* why) {
      xe::ui::RawImage image;
      bool ok = false;
      app_context.CallInUIThreadSynchronous(
          [&] { ok = presenter->CaptureGuestOutput(image); });
      if (!ok || !image.width) {
        XELOGW("screenshot ({}): no guest output to capture", why);
        return;
      }
      char path[96];
      std::snprintf(path, sizeof(path), "/data/xps360/shots/shot-%03d-%s.png",
                    shot++, why);
      // R8G8B8X8 -> opaque RGBA.
      for (size_t y = 0; y < image.height; ++y) {
        uint8_t* row = image.data.data() + y * image.stride;
        for (size_t x = 0; x < image.width; ++x) row[x * 4 + 3] = 0xFF;
      }
      // XPS360 8a: a 4K frame is 33 MB and the PNG encoder needs about twice
      // that again from the ~450 MiB flexible memory: full size only with
      // room to spare, else every 2nd/3rd pixel (1280-wide, still exact).
      {
        size_t available = 0;
        sceKernelAvailableFlexibleMemorySize(&available);
        const size_t bytes = size_t(image.stride) * image.height;
        if (image.width > 1280 && available < 3 * bytes + (96u << 20)) {
          const uint32_t step = uint32_t(image.width) / 1280;
          const uint32_t w = uint32_t(image.width) / step;
          const uint32_t h = uint32_t(image.height) / step;
          for (uint32_t y = 0; y < h; ++y) {
            uint8_t* dst = image.data.data() + size_t(y) * w * 4;
            const uint8_t* src = image.data.data() + size_t(y * step) * image.stride;
            for (uint32_t x = 0; x < w; ++x) {
              std::memmove(dst + size_t(x) * 4, src + size_t(x * step) * 4, 4);
            }
          }
          XELOGW("screenshot ({}): only {} MiB flexible memory free - saved at "
                 "{}x{} instead of {}x{}",
                 why, available >> 20, w, h, image.width, image.height);
          image.width = w;
          image.height = h;
          image.stride = size_t(w) * 4;
        }
      }
      const int written =
          stbi_write_png(path, int(image.width), int(image.height), 4,
                         image.data.data(), int(image.stride));
      XELOGI("screenshot ({}): {} {}x{} {}", why, path, image.width,
             image.height, written ? "saved" : "FAILED");
    };
    // Live screen for the XPS360 Remote (our own, no Remote Play): while
    // /data/xps360/live.on exists, a half-size frame goes to live.png about
    // once a second (written to live.tmp, then renamed - never half a file).
    auto live = [&] {
      xe::ui::RawImage image;
      bool ok = false;
      app_context.CallInUIThreadSynchronous(
          [&] { ok = presenter->CaptureGuestOutput(image); });
      if (!ok || image.width < 2 || image.height < 2) return;
      // XPS360 8a: the same 640-wide picture at any resolution scale.
      const uint32_t step = std::max<uint32_t>(2, uint32_t(image.width) / 640);
      const uint32_t w = image.width / step, h = image.height / step;
      std::vector<uint8_t> half(size_t(w) * h * 3);
      // XPS360 ui5: box filter (the mean of each step x step block). Every
      // 2nd pixel alone dropped 1-pixel strokes: U7-14's "Ac ievement".
      for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
          uint32_t sum[3] = {};
          for (uint32_t sy = 0; sy < step; ++sy) {
            const uint8_t* p = image.data.data() +
                               size_t(y * step + sy) * image.stride +
                               size_t(x * step) * 4;
            for (uint32_t sx = 0; sx < step; ++sx, p += 4) {
              sum[0] += p[0];
              sum[1] += p[1];
              sum[2] += p[2];
            }
          }
          uint8_t* o = &half[(size_t(y) * w + x) * 3];
          for (int c = 0; c < 3; ++c) o[c] = uint8_t(sum[c] / (step * step));
        }
      }
      if (stbi_write_png("/data/xps360/live.tmp", int(w), int(h), 3, half.data(),
                         int(w * 3))) {
        std::rename("/data/xps360/live.tmp", "/data/xps360/live.png");
      }
    };
    // XPS360 5w: burst capture, to catch a 1-2 frame flicker from the PC.
    // /data/xps360/burst.on (text: frame count, default 200) starts it: a
    // half-size JPEG every tick (~100 ms) to /data/xps360/burst/b-NNNN-<ms>.jpg
    // (<ms> = time since the burst started); the file is taken when read.
    auto burst_frame = [&](int index, long long ms) {
      xe::ui::RawImage image;
      bool ok = false;
      app_context.CallInUIThreadSynchronous(
          [&] { ok = presenter->CaptureGuestOutput(image); });
      if (!ok || image.width < 2 || image.height < 2) return;
      // XPS360 8a: the same 640-wide picture at any resolution scale.
      const uint32_t step = std::max<uint32_t>(2, uint32_t(image.width) / 640);
      const uint32_t w = image.width / step, h = image.height / step;
      std::vector<uint8_t> half(size_t(w) * h * 3);
      // XPS360 ui5: box filter (the mean of each step x step block). Every
      // 2nd pixel alone dropped 1-pixel strokes: U7-14's "Ac ievement".
      for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
          uint32_t sum[3] = {};
          for (uint32_t sy = 0; sy < step; ++sy) {
            const uint8_t* p = image.data.data() +
                               size_t(y * step + sy) * image.stride +
                               size_t(x * step) * 4;
            for (uint32_t sx = 0; sx < step; ++sx, p += 4) {
              sum[0] += p[0];
              sum[1] += p[1];
              sum[2] += p[2];
            }
          }
          uint8_t* o = &half[(size_t(y) * w + x) * 3];
          for (int c = 0; c < 3; ++c) o[c] = uint8_t(sum[c] / (step * step));
        }
      }
      char path[96];
      std::snprintf(path, sizeof(path), "/data/xps360/burst/b-%04d-%06lld.jpg",
                    index, ms);
      stbi_write_jpg(path, int(w), int(h), 3, half.data(), 92);
    };
    // Own thread (the pad loop below keeps its 100 ms steps). This thread
    // never returns, so the lambda's references stay valid.
    std::thread([&burst_frame] {
      __real_pthread_set_name_np(pthread_self(), "XPS360 Burst");
      for (;;) {
        usleep(250000);
        FILE* bf = xps360::DevHooks()  // XPS360 rel1
                       ? std::fopen("/data/xps360/burst.on", "r")
                       : nullptr;
        if (!bf) continue;
        int count = 0;
        if (std::fscanf(bf, "%d", &count) != 1 || count <= 0) count = 200;
        std::fclose(bf);
        std::remove("/data/xps360/burst.on");
        count = std::min(count, 1200);
        mkdir("/data/xps360/burst", 0777);
        XELOGI("XPS360 5w burst: {} frames", count);
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < count; ++i) {
          const auto due = start + std::chrono::milliseconds(100 * i);
          std::this_thread::sleep_until(due);
          burst_frame(i, std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - start)
                             .count());
        }
        XELOGI("XPS360 5w burst: done");
      }
    }).detach();
    auto last_live = std::chrono::steady_clock::now();
    bool combo_was = false;
    auto last_auto = std::chrono::steady_clock::now();
    // Remote pad: /data/xps360/pad.cmd, one step per line:
    //   <buttons hex> <lx> <ly> <rx> <ry> <lt> <rt> <ms>
    // (Xbox button bits, sticks -32768..32767, triggers 0..255). Steps run in
    // order, 100 ms resolution; the file is taken (deleted) when read.
    struct PadStep {
      unsigned buttons;
      int lx, ly, rx, ry, lt, rt, ms;
    };
    std::deque<PadStep> pad_steps;
    int pad_step_left = 0;
    for (;;) {
      usleep(100000);
      if (FILE* pf = xps360::DevHooks()  // XPS360 rel1
                         ? std::fopen("/data/xps360/pad.cmd", "r")
                         : nullptr) {
        char line[160];
        while (std::fgets(line, sizeof(line), pf)) {
          PadStep st{};
          if (std::sscanf(line, "%x %d %d %d %d %d %d %d", &st.buttons, &st.lx, &st.ly,
                          &st.rx, &st.ry, &st.lt, &st.rt, &st.ms) == 8) {
            pad_steps.push_back(st);
          }
        }
        std::fclose(pf);
        std::remove("/data/xps360/pad.cmd");
        XELOGI("remote pad: {} steps queued", pad_steps.size());
      }
      if (pad_step_left > 0) {
        pad_step_left -= 100;
      }
      if (pad_step_left <= 0) {
        if (!pad_steps.empty()) {
          const PadStep st = pad_steps.front();
          pad_steps.pop_front();
          ::xps360_remote_buttons.store(uint16_t(st.buttons));
          ::xps360_remote_sticks[0].store(int16_t(st.lx));
          ::xps360_remote_sticks[1].store(int16_t(st.ly));
          ::xps360_remote_sticks[2].store(int16_t(st.rx));
          ::xps360_remote_sticks[3].store(int16_t(st.ry));
          ::xps360_remote_triggers[0].store(uint8_t(st.lt));
          ::xps360_remote_triggers[1].store(uint8_t(st.rt));
          ::xps360_remote_active.store(1);
          pad_step_left = st.ms;
        } else if (::xps360_remote_active.load()) {
          // Released, but the remote pad stays connected (idle): a game
          // whose real controller is asleep would otherwise stop at
          // "Please reconnect controller" in unattended runs.
          ::xps360_remote_buttons.store(0);
          for (auto& a : ::xps360_remote_sticks) a.store(0);
          for (auto& a : ::xps360_remote_triggers) a.store(0);
        }
      }
      // XPS360 5m: Options (Start 0x10) + touchpad (Back 0x20) held 1.5 s =
      // back to the launcher (the app restarts; one atomic read here).
      {
        static int home_hold = 0;
        const uint16_t hb = ::xps360_pad_buttons.load(std::memory_order_relaxed);
        home_hold = (hb & 0x30) == 0x30 ? home_hold + 1 : 0;
        // XPS360 ui4: with the Guide on, the combo opens the Guide instead
        // (its "Quit to Dashboard" is the way home).
        if (home_hold == 15 && !xps360::xui::overlay::GuideEnabled()) {
          xps360::launcher::RestartToLauncher();
        }
        xps360::xui::overlay::PadTick(hb);  // XPS360 ui4 (no-op when off)
        xps360::launcher::IntroPadTick(hb);  // XPS360 ui2 (no-op in games)
      }
      // L3 (0x40) + R3 (0x80) together.
      const bool combo =
          (::xps360_pad_buttons.load(std::memory_order_relaxed) & 0xC0) == 0xC0;
      if (combo && !combo_was && cvars::ps5_debug_pad_combos) {  // XPS360 5y
        take("pad");
        ::xps360_capture_request.store(1);  // GPU run 2: log the next frame's draws
      }
      combo_was = combo;
      // XPS360 pq test tool (ps5_pq_test): /data/xps360/pq.cmd.
      {
        const std::string pq_shot = xps360::pq::TestTick();
        if (!pq_shot.empty()) take(pq_shot.c_str());
      }
      // GPU run 3: L1 + R1 held, a D-pad direction toggles one debug switch
      // (up: alpha-to-mask draws, right: MSAA-target draws, down: small
      // textures, left: points). The frame after is captured + screenshot.
      {
        static uint16_t dpad_was = 0;
        static int shot_in = 0;
        const uint16_t b = ::xps360_pad_buttons.load(std::memory_order_relaxed);
        const uint16_t dpad = cvars::ps5_debug_pad_combos && (b & 0x0300) == 0x0300
                                  ? (b & 0x000F)
                                  : 0;  // XPS360 5y: debug combos off by default
        const uint16_t pressed = dpad & ~dpad_was;
        dpad_was = dpad;
        static const char* names[4] = {"alpha-to-mask draws", "MSAA-target draws",
                                       "draws with small textures", "point draws"};
        static const int bit_for[4] = {0, 2, 3, 1};  // up, down, left, right
        for (int k = 0; k < 4; ++k) {
          if (pressed & (1 << k)) {
            const int bit = bit_for[k];
            const uint32_t now_mask = ::xps360_debug_skip.fetch_xor(1u << bit) ^ (1u << bit);
            XELOGI("XPS360 debug switch: {} {} (mask {:X})", names[bit],
                   (now_mask >> bit) & 1 ? "HIDDEN" : "shown", now_mask);
            shot_in = 4;  // 0.4 s later, once the change is on screen
          }
        }
        if (shot_in && !--shot_in) {
          take(fmt::format("dbg{:X}", ::xps360_debug_skip.load()).c_str());
          ::xps360_capture_request.store(1);
        }
      }
      const auto now = std::chrono::steady_clock::now();
      if (now - last_live >= std::chrono::milliseconds(1000)) {
        last_live = now;
        if (xps360::DevHooks() &&  // XPS360 rel1
            access("/data/xps360/live.on", F_OK) == 0) {
          live();
        }
      }
      if (cvars::ps5_auto_screenshot_s > 0 &&  // XPS360 5y: off by default
          now - last_auto >= std::chrono::seconds(cvars::ps5_auto_screenshot_s)) {
        last_auto = now;
        take("auto");
      }
    }
  }).detach();
}

std::unique_ptr<xe::ui::ImmediateDrawer> g_immediate_drawer;
std::unique_ptr<xe::ui::ImGuiDrawer> g_imgui_drawer;

}  // namespace
namespace xe {
extern std::atomic<uint64_t> g_xps360_sync_log_us;
extern std::atomic<uint64_t> g_xps360_sync_log_lines;
void XPS360FlushSyncLog();
}  // namespace xe
// profiler_ps5.cc (global, outside this file's unnamed namespace)
void XPS360ProfilerStart();
void XPS360ProfilerReport(double seconds);
void XPS360StallDump(const char* why);  // XPS360 f3 (profiler_ps5.cc)
namespace xe::ui {
extern std::atomic<uint32_t> xps360_f3_paints;  // XPS360 f3 (ui/presenter.cc)
}
void XPS360PlaceInit();  // XPS360 7o (profiler_ps5.cc: xps360_7o_place.inc)
void XPS360LlvmProbe();  // app_ps5/llvm_probe_ps5.cc
void XPS360StartBattle(xe::cpu::Processor* processor);  // app_ps5/way3_ps5.cc
void XPS360StartWay3Tier(xe::cpu::Processor* processor, int workers,
                         const std::string& cache_dir, bool no_jit);
void XPS360Way3SelfTest(xe::Memory* memory, xe::cpu::Processor* processor);
// XPS360 Native: the GTA IV module (native/games/gta4, tools/build-native.sh)
// and the backend's door installer (backend/x64/x64_native_door.cc).
// XPS360 6g: weak - the module (~60 MB of code) is linked only with
// XPS_NATIVE_GAMES=1 tools/link-title.sh; ps5_native is off by default.
extern "C" void xps360_native_register_gta4() __attribute__((weak));
namespace xe::cpu::backend::x64 {
void InstallNativeDoors();
}
namespace xe::cpu {
class Processor;
}
void XPS360ProfilerSetProcessor(xe::cpu::Processor* processor);
// XPS360 5a: manifest recorder (app_ps5/xps360_manifest.cc).
void XPS360ManifestStart();
void XPS360ManifestSetGame(xe::Emulator* emulator);
namespace {

// XPS360 ui5: the in-game Guide's pause (ps5_guide_pause), the way XPSemu's
// quick menu pauses (park the guest CPU at a safe point, keep the pause out
// of the guest's clocks, pause the audio). Never Emulator::Pause: its thread
// Suspend does not return on the PS5 (ui4 test). Runs on the Guide's pause
// thread; logs each step.
void GuidePause(xe::Emulator* emu, bool on) {
  using namespace std::chrono;
  namespace xp = xe::xps360_pause;
  static steady_clock::time_point paused_at;
  const auto t0 = steady_clock::now();
  auto ms = [&] {
    return (long long)duration_cast<milliseconds>(steady_clock::now() - t0).count();
  };
  if (on) {
    if (xp::paused.load()) return;
    XELOGI("XPS360 guide pause: pausing (audio, then the guest CPUs)");
    xe::FlushLog();
    // The audio worker only (AudioSystem::Pause also waits for an XMA worker
    // that does not run on the PS5), bounded.
    const bool audio_ok =
        !emu->audio_system() || emu->audio_system()->Xps360PauseWorker(true, 500);
    const long long audio_ms = ms();
    xp::paused.store(1);
    const int loops = xp::loops.load();
    while (xp::parked.load() < loops && ms() < 1500) {
      std::this_thread::sleep_for(milliseconds(1));
    }
    const int parked = xp::parked.load();
    xe::Clock::Xps360FreezeGuestClock(true);
    paused_at = steady_clock::now();
    XELOGI("XPS360 guide pause: game paused in {} ms (audio {} in {} ms, guest "
           "CPUs parked {} of {}{})",
           ms(), audio_ok ? "stopped" : "stopping", audio_ms, parked, loops,
           parked < loops ? " - the rest park at their next yield" : "");
  } else {
    if (!xp::paused.load()) return;
    xe::Clock::Xps360FreezeGuestClock(false);
    xp::paused.store(0);
    if (emu->audio_system()) emu->audio_system()->Xps360PauseWorker(false, 0);
    XELOGI("XPS360 guide pause: game resumed after {:.1f} s paused (guest "
           "clock held, no jump), {} ms",
           duration<double>(steady_clock::now() - paused_at).count(), ms());
  }
  xe::FlushLog();
}

// The app-memory pool (thread stacks, malloc, anonymous mmap) the console
// gives a title: run 16 (fiber stacks) and run 19 (compiler threads) ran out.
std::string FlexibleMemoryText() {
  // Only the "available" query: "configured" was never seen bound on the
  // console (an unbound import is a crash at rip 0).
  size_t available = 0;
  sceKernelAvailableFlexibleMemorySize(&available);
  char text[64];
  std::snprintf(text, sizeof(text), "flexible memory %zu MiB free",
                available >> 20);
  return text;
}

void StartWatchdog() {
  g_main_thread = pthread_self();
  XPS360ProfilerStart();
  std::thread([] {
    const char* last = nullptr;
    int same = 0;
    bool dumped = false;
    for (int t = 5;; t += 5) {
      sleep(5);
      const char* now = g_stage;
      same = now == last ? same + 5 : 0;
      if (now != last) dumped = false;
      last = now;
      {
        static uint64_t last_us = 0, last_lines = 0;
        const uint64_t us = xe::g_xps360_sync_log_us.load();
        const uint64_t lines = xe::g_xps360_sync_log_lines.load();
        XELOGI("watchdog: {} s, stage '{}' for {} s, {}; log: {} lines, {} ms "
               "writing in 5 s",
               t, now, same, FlexibleMemoryText(), lines - last_lines,
               (us - last_us) / 1000);
        last_us = us;
        last_lines = lines;
      }
      if (xe::cpu::native::module().table) {
        XELOGI("native: {} doors placed, {} JIT fallbacks, {} kernel calls, "
               "{} native lock sections",
               xe::cpu::native::doors_placed.load(),
               xe::cpu::native::jit_fallbacks.load(),
               xe::cpu::native::export_calls.load(),
               xe::cpu::native::lock_enters.load());
        xe::cpu::native::ReportFallbacks();
      }
      XPS360ProfilerReport(5.0);
      {  // XPS360 f3: the UI thread stopped painting while a game runs
         // (Fable III: picture and Guide frozen). Where it waits, once.
        static uint32_t last_paints = 0;
        static int still = 0;
        static bool f3_dumped = false;
        const uint32_t paints =
            xe::ui::xps360_f3_paints.load(std::memory_order_relaxed);
        const bool running = std::strcmp(now, "running (heartbeat loop)") == 0;
        still = (running && paints && paints == last_paints) ? still + 5 : 0;
        last_paints = paints;
        if (still >= 10 && !f3_dumped) {
          f3_dumped = true;
          XELOGE("XPS360 f3: the UI thread has not painted for {} s (paint #{}) "
                 "while the game runs: stall dump + UI thread dump follow",
                 still, paints);
          XPS360StallDump("UI thread stopped painting");
          pthread_kill(g_main_thread, SIGINFO);
        }
      }
      if (same >= 20 && !dumped &&
          std::strcmp(now, "running (heartbeat loop)") != 0) {
        dumped = true;
        pthread_kill(g_main_thread, SIGINFO);
      }
    }
  }).detach();
  // XPS360 8h stall: Halo 3 fresh on 8e-a died ~1 s after its last guest swap
  // with no CRASH dump (no signal reached the handler; the system ended the
  // process) and the last ~100 ms of queued log lines lost. When no guest swap
  // came for 1 s after the game started swapping, say so and write the queued
  // lines out at once (again every second while it lasts), so the next such
  // death shows what every thread was doing up to the end.
  std::thread([] {
    uint32_t last = 0;
    auto since = std::chrono::steady_clock::now();
    int said = 0;
    // XPS360 8n last breath: Midnight Club (gpl-a) and Halo 3 (gpl test) were
    // ended by the system with no crash line while frames were slow. Every
    // second in which the game swapped fewer than 6 times (and had swapped
    // before), one line with what could be running out - flexible memory,
    // the GPU's backlog (submission at the last swap vs completed) - and the
    // log written out at once.
    uint32_t window_swaps = 0;
    auto window_start = since;
    for (;;) {
      usleep(100000);
      const uint32_t swaps =
          xe::gpu::vulkan::g_xps360_guest_swaps.load(std::memory_order_relaxed);
      const auto now = std::chrono::steady_clock::now();
      if (now - window_start >= std::chrono::seconds(1)) {
        const uint32_t in_window = swaps - window_swaps;
        if (window_swaps && in_window < 6) {
          namespace st = xe::xps360_stats;
          const uint64_t sub =
              st::breath_submission.load(std::memory_order_relaxed);
          const uint64_t done =
              st::breath_completed.load(std::memory_order_relaxed);
          XELOGI("XPS360 8n breath: {} guest swaps in the last second (swap "
                 "{}), {}, GPU submission {} completed {} (behind {}), "
                 "stage '{}'",
                 in_window, swaps, FlexibleMemoryText(), sub, done,
                 sub > done ? sub - done : 0, g_stage);
          xe::XPS360FlushSyncLog();
        }
        window_swaps = swaps;
        window_start = now;
      }
      // XPS360 ui5: a game paused by the Guide is not stalled.
      if (swaps != last || !swaps || xe::xps360_pause::paused.load()) {
        if (said) {
          XELOGI("XPS360 8h stall: guest swaps again (swap {}) after {} ms",
                 swaps,
                 int64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
                             now - since)
                             .count()));
        }
        last = swaps;
        since = now;
        said = 0;
        continue;
      }
      const int64_t ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(now - since)
              .count();
      if (ms >= 1000 * (said + 1) && said < 30) {
        ++said;
        XELOGI("XPS360 8h stall: no guest swap for {} ms (last swap {}), "
               "stage '{}', {} - log written out now",
               ms, swaps, g_stage, FlexibleMemoryText());
        xe::XPS360FlushSyncLog();
      }
    }
  }).detach();
}

// Imports the console left unbound are a crash at rip 0 the first time they
// are called. /app0/imports.txt (written at link time) holds each GOT slot's
// link address and name, and the link address of main: read every slot now
// and name the empty ones in the log before anything calls them.
void CheckImports() {
  std::ifstream f("/app0/imports.txt");
  if (!f) {
    XELOGW("import check: /app0/imports.txt missing");
    return;
  }
  // XPS360 run 10: the console's converter moves the import table, so slot
  // addresses from the PC-side file point elsewhere at run time (runs 8-9
  // read wrong memory, run 10 read unmapped memory and died). No slot reads:
  // the link step lists imports never seen on the console, and the crash
  // catcher + kernel log name a missing one when it is first called.
  // The title's code loads at 0x400000 (kernel log: xotext 0x400000), so a
  // crash address minus that is the link address llvm-symbolizer takes.
  g_bias = 0x400000;
  int slots = 0;
  std::string tag, name, addr;
  while (f >> tag >> addr >> name) {
    slots += tag == "slot";
  }
  XELOGI("import table: {} imports (checked at link time)", slots);
  xe::FlushLog();
}

void RunEmulator(xe::ui::WindowedAppContext& app_context,
                 xe::ui::Window* display_window, const std::string target);

// XPS360 8a: the launcher's key of a boot target, for its per-game choices:
// /data/xps360/games/GTAIV/default.xex -> games/GTAIV, a disc image inside
// its game's folder -> the folder (games/GTAV), a loose disc -> itself.
std::string LauncherKeyFor(std::string path) {
  path = StripSlashes(path);
  const std::string root = std::string(kRoot) + "/";
  if (path.rfind(root, 0) == 0) path = path.substr(root.size());
  const std::string xex = "/default.xex";
  const std::string lower = LowerCase(path);
  if (lower.size() > xex.size() &&
      lower.compare(lower.size() - xex.size(), xex.size(), xex) == 0) {
    path.resize(path.size() - xex.size());
  } else if (lower.size() > 4 &&
             (lower.compare(lower.size() - 4, 4, ".iso") == 0 ||
              lower.compare(lower.size() - 4, 4, ".zar") == 0)) {  // XPS360 zar
    const size_t slash = path.find_last_of('/');
    // XPS360 ui8: a disc added from the Add Games browser (an absolute path
    // outside /data/xps360) is its own key, as a loose disc in games/ is.
    if (slash != std::string::npos && path.substr(0, slash) != "games" &&
        path[0] != '/') {
      path.resize(slash);
    }
  }
  return path;
}

// /data/xps360/settings.toml: any Edge option by its name, at the top level or
// under any [section] - so options change over FTP, no rebuild. Read after our
// built-in defaults, so the file wins. Every value taken is logged.
// XPS360 cc-a: what the app sets itself at start-up (main()); a per-game
// file by title id (config/<TITLEID>.toml) may not change these - only
// games/<name>.toml and settings.toml keep that power.
bool Xps360StartupOwned(std::string_view name) {
  static constexpr std::string_view kOwned[] = {
      "gpu", "apu", "async_shader_compilation", "render_target_path",
      "depth_float24_convert_in_pixel_shader", "depth_float24_round",
      "shared_memory_zero_copy", "draw_resolution_scale_x",
      "draw_resolution_scale_y", "vulkan_pipeline_creation_threads",
      "guest_scheduler_stats", "ps5_game_settings_files"};
  if (name.substr(0, 4) == "log_") return true;
  for (std::string_view owned : kOwned) {
    if (name == owned) return true;
  }
  return false;
}

// XPS360 cc-a: one bool option's value in a settings file (top level or any
// [section]; the last one wins), without applying anything.
std::optional<bool> PeekSettingsBool(const std::string& path,
                                     std::string_view name) {
  if (access(path.c_str(), F_OK) != 0) return std::nullopt;
  std::optional<bool> found;
  try {
    const toml::table table = toml::parse_file(path);
    for (auto&& [key, node] : table) {
      if (const toml::table* section = node.as_table()) {
        for (auto&& [inner_key, inner_node] : *section) {
          if (inner_key.str() == name && inner_node.is_boolean()) {
            found = inner_node.as_boolean()->get();
          }
        }
      } else if (key.str() == name && node.is_boolean()) {
        found = node.as_boolean()->get();
      }
    }
  } catch (const toml::parse_error&) {
    return std::nullopt;  // ApplySettingsFile logs the error when it reads it
  }
  return found;
}

// XPS360 cc-a: the title id of a boot target before anything starts: the
// default.xex header of a .xex file or of a disc image (the launcher's way,
// xps360_launcher.cc ReadExecutable), only the header bytes. 0 = not known.
uint32_t g_cc_early_title_id = 0;
uint32_t EarlyTitleId(const std::string& target, std::string* how) {
  // Bytes the header needs: header_size and the security info after it.
  auto need = [](const std::vector<uint8_t>& b) -> size_t {
    if (b.size() < 24) return 0;
    auto be32 = [&](size_t at) {
      return (uint32_t(b[at]) << 24) | (uint32_t(b[at + 1]) << 16) |
             (uint32_t(b[at + 2]) << 8) | b[at + 3];
    };
    if (be32(0) != 0x58455832 && be32(0) != 0x58455831) return 0;  // XEX2/1
    return std::min<size_t>(
        std::max<size_t>(be32(8), size_t(be32(16)) + 0x400), 16u << 20);
  };
  std::vector<uint8_t> head(24);
  if (FILE* f = std::fopen(target.c_str(), "rb")) {
    bool ok = std::fread(head.data(), 1, head.size(), f) == head.size();
    const size_t n = ok ? need(head) : 0;
    if (n) {
      head.resize(n);
      ok = std::fseek(f, 0, SEEK_SET) == 0;
      head.resize(ok ? std::fread(head.data(), 1, n, f) : 0);
      std::fclose(f);
      if (auto meta = xe::vfs::ExtractXexMetadata(head.data(), head.size())) {
        *how = "executable header";
        return meta->title_id;
      }
      *how = "executable header unreadable";
      return 0;
    }
    std::fclose(f);
  } else {
    *how = "boot target not readable";
    return 0;
  }
  // XPS360 ui8: a game package (Games on Demand / Arcade): its header.
  if (xe::vfs::XContentContainerDevice::IsContainerFile(target)) {
    if (auto header = xe::vfs::XContentContainerDevice::ReadContainerHeader(
            std::filesystem::path(target))) {
      *how = "game package header";
      return header->content_metadata.execution_info.title_id;
    }
    *how = "game package header unreadable";
    return 0;
  }
  // XPS360 zar: a ZArchive disc: Edge's own reader of its default.xex header.
  if (LowerCase(target).ends_with(".zar")) {
    if (auto meta = xe::vfs::ExtractZarMetadata(std::filesystem::path(target))) {
      *how = "zar disc's default.xex header";
      return meta->title_id;
    }
    *how = "zar disc's default.xex header unreadable";
    return 0;
  }
  // Not an executable: a disc image's default.xex.
  xe::vfs::DiscImageDevice device("\\Device\\XPS360TitleId",
                                  std::filesystem::path(target));
  if (!device.Initialize()) {
    *how = "not an executable or a disc image";
    return 0;
  }
  xe::vfs::Entry* entry = device.ResolvePath("default.xex");
  xe::vfs::File* file = nullptr;
  if (!entry || entry->size() < 24 ||
      entry->Open(xe::filesystem::FileAccess::kFileReadData, &file) != 0 ||
      !file) {
    *how = "disc image without default.xex";
    return 0;
  }
  size_t got = 0;
  file->ReadSync(std::span<uint8_t>(head.data(), head.size()), 0, &got);
  size_t n = got == head.size() ? need(head) : 0;
  n = std::min<size_t>(n, entry->size());
  if (n) {
    head.resize(n);
    got = 0;
    file->ReadSync(std::span<uint8_t>(head.data(), head.size()), 0, &got);
    head.resize(got);
  }
  file->Destroy();
  if (n) {
    if (auto meta = xe::vfs::ExtractXexMetadata(head.data(), head.size())) {
      *how = "disc image's default.xex header";
      return meta->title_id;
    }
  }
  *how = "disc image's default.xex header unreadable";
  return 0;
}

// title_file (XPS360 cc-a): a config/<TITLEID>.toml - the start-up settings
// (Xps360StartupOwned) are logged and left alone.
// XPS360 rel1: release mode (ps5_release_mode, base/xps360_release.h). After
// every settings file: the developer meters, profilers, self tests, test
// tools and statistics lines are forced off, whatever a settings file says
// (ps5_release_mode = false in settings.toml keeps them as set). Only switches
// that log or test - nothing a game's picture, speed or sound depends on.
void ApplyReleaseMode() {
  if (!cvars::ps5_release_mode || !cvar::ConfigVars) return;
  static constexpr const char* kOffBools[] = {
      // meters and statistics lines
      "ps5_6p_write_meter", "ps5_aot_log", "ps5_ds_stats", "ps5_queue_stats",
      "ps5_rt_owner_log", "ps5_rtt_standin_log", "ps5_s5_meter", "ps5_uber_log",
      "ps5_uber_log_pairs", "ps5_stats_lines", "ps5_log_fs", "ps5_syscall_stats",
      "ps5_libc_stats", "ps5_tb_stats", "ps5_bjt_meter", "ps5_cc_meter",
      "ps5_cpn_meter", "ps5_draw_plan_census", "ps5_draw_plan_meter",
      "ps5_ds2_meter", "ps5_ds3_meter", "ps5_fsx_meter", "ps5_fsx_pm4_meter",
      "ps5_gpn_census", "ps5_gpt_meter", "ps5_ss3_meter", "ps5_direct_wait_log",
      "ps5_perf_overlay_cpu_check",
      // profiler sampler, boot trace
      "ps5_profiler", "ps5_profile_dump", "ps5_6g_boot_trace",
      // test tools, probes and self tests
      "ps5_pq_test", "ps5_debug_pad_combos", "ps5_llvm_probe",
      "ps5_shader_object_probe", "ps5_ss_probe", "ps5_manifest_selftest",
      "ps5_pad_feel_selftest", "ps5_uber_tfetch_selftest", "ps5_way3_selftest",
      "ps5_uber_force"};
  static constexpr const char* kZeroInts[] = {
      "ps5_audio_stats", "ps5_uber_cost_log_ms", "ps5_h4_gpu_meter",
      "ps5_achievement_toast_test", "ps5_frame_gen_dump", "ps5_game_keyboard_test",
      "ps5_pad_test_player", "ps5_audio_capture", "ps5_audio_capture_every",
      "ps5_doa4_thread_dump_s", "ps5_doa4_trace_entry", "ps5_auto_screenshot_s"};
  int changed = 0, missing = 0;
  auto force = [&](const char* name, const toml::node& node) {
    auto it = cvar::ConfigVars->find(std::string(name));
    if (it == cvar::ConfigVars->end()) {
      ++missing;
      return;
    }
    const std::string before = it->second->config_value();
    it->second->LoadConfigValue(&node);
    if (it->second->config_value() != before) {
      ++changed;
      XELOGI("XPS360 release mode: {} = {} (was {})", name,
             it->second->config_value(), before);
    }
  };
  const toml::value<bool> off(false);
  const toml::value<int64_t> zero(int64_t(0));
  for (const char* n : kOffBools) force(n, off);
  for (const char* n : kZeroInts) force(n, zero);
  static bool logged = false;
  if (!logged || changed) {
    logged = true;
    XELOGI("XPS360 release mode: on - {} developer switches checked, {} turned "
           "off now{} (ps5_release_mode = false in settings.toml keeps them)",
           std::size(kOffBools) + std::size(kZeroInts), changed,
           missing ? fmt::format(", {} unknown", missing) : std::string());
  }
}

// XPS360 v1d (v1.0 defaults, 2026-11-26, the user's rule): XPS360 ships as
// the user's own build - the speed switches and the basic features (Guide,
// pause in the Guide, achievement pop-ups) are the built-in default for
// everyone. Applied once, before the first settings file, so settings.toml
// and per-game files still win. Not here: the user's own picks (performance
// overlay, 5.1 sound, ...), test tools / logs, profiles, the boot intro.
constexpr const char kXps360V1Defaults[] = R"(
ps5_8o_mf_auto = true
ps5_fast_pipelines = true
ps5_pc_wait_boost = true
ps5_pipeline_play_threads = 10
ps5_dead_raster = true
ps5_vs_standin = true
ps5_quick_lite = true
ps5_tfetch_compact = true
ps5_direct_shaders = true
ps5_direct_mixed = true
ps5_direct_inline_template = true
ps5_direct_memexport = true
ps5_direct_points = true
ps5_direct_query = true
ps5_points_vs_fix = true
ps5_direct_bg_throttle = true
ps5_direct_bg_hold_ms = 4
ps5_tex_async_watch = true
ps5_tex_watch_lean = true
ps5_rects_in_vs = true
ps5_lazy_spirv = true
ps5_direct_rects = true
ps5_game_clock_list = true
ps5_direct_tess = true
ps5_gpt_wrm_poll_us = 100
ps5_gpt_submit_us = 2000
ps5_fsx_irq_early = true
ps5_fsx_fence_kick_draws = 128
ps5_fsx_wrm_spin_us = 50
ps5_fsx_alu_bulk = true
ps5_fsx_imload_memo = true
ps5_lines_in_vs = true
ps5_direct_lines = true
ps5_tb_cache = true
ps5_draw_memo = true
ps5_ds_gen = true
ps5_pdc_memo_mask = true
ps5_pdc_vs_set_reuse = true
ps5_cpn_frontier = true
ps5_cpn_frontier_calls = 2
ps5_cpn_spec_queue = true
ps5_cpn_boost = true
ps5_cpn_boost_workers = 2
ps5_cpn_boost_backlog = 128
ps5_cpn_lazy_batch = 4
ps5_bjt_ahead = true
ps5_bjt_threads = 2
ps5_bjt_bulk_cap = 2
ps5_guide_overlay = true
ps5_guide_pause = true
ps5_achievement_toast = true
)";

void ApplyV1Defaults() {
  static bool done = false;
  if (done || !cvar::ConfigVars) return;
  done = true;
  toml::table table;
  try {
    table = toml::parse(std::string_view(kXps360V1Defaults));
  } catch (const toml::parse_error& e) {
    XELOGE("XPS360 v1d: built-in defaults line {}: {}", e.source().begin.line,
           std::string(e.description()));
    return;
  }
  int set = 0, unknown = 0;
  for (auto&& [key, node] : table) {
    auto it = cvar::ConfigVars->find(std::string(key.str()));
    if (it == cvar::ConfigVars->end()) {
      ++unknown;
      XELOGW("XPS360 v1d: no option named '{}'", key.str());
      continue;
    }
    it->second->LoadConfigValue(&node);
    ++set;
  }
  XELOGI("XPS360 v1d: {} built-in v1.0 defaults set ({} unknown); settings "
         "files come next and win",
         set, unknown);
}

void ApplySettingsFile(std::string path = std::string(kRoot) + "/settings.toml",
                       bool title_file = false) {
  ApplyV1Defaults();  // XPS360 v1d: once, before the first settings file
  struct ReleaseModeAfter {  // XPS360 rel1: on every way out
    ~ReleaseModeAfter() { ApplyReleaseMode(); }
  } release_mode_after;
  if (access(path.c_str(), F_OK) != 0) {
    XELOGI("settings: no {}, built-in defaults", path);
    return;
  }
  XELOGI("settings: reading {}", path);
  toml::table table;
  try {
    table = toml::parse_file(path);
  } catch (const toml::parse_error& e) {
    XELOGE("settings: {} line {}: {}", path, e.source().begin.line,
           std::string(e.description()));
    return;
  }
  auto apply = [title_file, &path](std::string_view name,
                                   const toml::node& node) {  // XPS360 gfx path
    if (!cvar::ConfigVars) return;
    if (title_file && Xps360StartupOwned(name)) {
      XELOGW("settings: '{}' ignored in a per-game file by title id (the app "
             "sets it at start-up; games/<name>.toml or settings.toml can)",
             name);
      return;
    }
    auto it = cvar::ConfigVars->find(std::string(name));
    if (it == cvar::ConfigVars->end()) {
      XELOGW("settings: no option named '{}'", name);
      return;
    }
    it->second->LoadConfigValue(&node);
    xe::xps360_gamefix::NoteUserSetting(name, path);  // XPS360 gfx user wins
    XELOGI("settings: {} = {}", name, it->second->config_value());
    // XPS360 7x: kept for bug clips' meta.txt (gpu/vulkan/xps360_bugrec.inc).
    const size_t used = strnlen(xps360_settings_note, sizeof(xps360_settings_note));
    if (used + 1 < sizeof(xps360_settings_note)) {
      std::snprintf(xps360_settings_note + used,
                    sizeof(xps360_settings_note) - used, "%.*s = %s; ",
                    int(name.size()), name.data(),
                    it->second->config_value().c_str());
    }
  };
  for (auto&& [key, node] : table) {
    if (const toml::table* section = node.as_table()) {
      for (auto&& [inner_key, inner_node] : *section) {
        apply(inner_key.str(), inner_node);
      }
    } else {
      apply(key.str(), node);
    }
  }
}

// XPS360 6i: per-session logs, as the reference keeps them. A game session's
// log is also /data/xps360/logs/<game>-<YYYYMMDD-HHMMSS>.log: a hard link to
// xps360.log, so it grows live and outlives the next start (which renames
// xps360.log to xps360.previous.log and starts a new file). If the volume
// refuses the link, logs/.current names the file and the next start moves
// the log there (base/logging.cc, xps360_log::ArchiveLastSession). The newest
// kSessionLogsKept are kept. Launcher sessions are not kept (xps360.log /
// xps360.previous.log only), so a launcher restart never costs a game log.
constexpr size_t kSessionLogsKept = 20;

std::string SessionLogName(const std::string& target) {
  std::string path = target;
  const std::string xex = "/default.xex";
  if (path.size() > xex.size() &&
      LowerCase(path.substr(path.size() - xex.size())) == xex) {
    path.resize(path.size() - xex.size());
  }
  const size_t slash = path.find_last_of('/');
  const std::string parent =
      slash == std::string::npos ? "" : path.substr(0, slash);
  std::string base = slash == std::string::npos ? path : path.substr(slash + 1);
  const std::string games = std::string(kRoot) + "/games";
  // XPS360 ui8: a folder of discs added from Add Games (launch.txt names the
  // folder): the folder names the game, as the launcher's play stats do.
  const std::string raw = StripSlashes(ReadBootTarget());
  const bool added_folder = !raw.empty() && raw[0] == '/' &&
                            raw.rfind(std::string(kRoot) + "/", 0) != 0 &&
                            raw != target && IsDirectory(raw) &&
                            parent == raw;
  if (added_folder) {
    base = parent.substr(parent.find_last_of('/') + 1);
  } else if (!parent.empty() && parent != games && parent != kRoot &&
      parent.starts_with(games + "/")) {
    // A disc inside a game's own folder: the folder names the game.
    base = parent.substr(parent.find_last_of('/') + 1);
  } else if (size_t dot = base.find_last_of('.');
             dot != std::string::npos && dot > 0) {
    base.resize(dot);
  }
  std::string name;
  for (char c : base) {
    const bool ok = std::isalnum(static_cast<unsigned char>(c)) || c == ' ' ||
                    c == '-' || c == '_' || c == '(' || c == ')' || c == ',' ||
                    c == '.' || c == '+' || c == '&';
    name += ok ? c : '_';
  }
  while (!name.empty() && (name.back() == ' ' || name.back() == '.')) {
    name.pop_back();
  }
  if (name.size() > 64) name.resize(64);
  return name.empty() || name[0] == '.' ? "game" : name;
}

void StartSessionLog(const std::string& target) {
  const std::string dir = std::string(kRoot) + "/logs";
  mkdir(dir.c_str(), 0777);
  char stamp[32] = "00000000-000000";
  const time_t now = time(nullptr);
  struct tm tmv {};
  if (localtime_r(&now, &tmv)) {
    std::strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", &tmv);
  }
  const std::string file = SessionLogName(target) + "-" + stamp + ".log";
  const std::string log = std::string(kRoot) + "/xps360.log";
  const std::string pending = dir + "/.current";
  std::remove(pending.c_str());
  bool linked = link(log.c_str(), (dir + "/" + file).c_str()) == 0;
  const int link_errno = linked ? 0 : errno;
  if (!linked) {
    if (FILE* f = std::fopen(pending.c_str(), "w")) {
      std::fputs(file.c_str(), f);
      std::fclose(f);
    }
  }
  // Keep the newest kSessionLogsKept (by modification time).
  std::vector<std::pair<time_t, std::string>> logs;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) {
      const std::string name = e->d_name;
      if (name.size() < 5 || name[0] == '.' ||
          name.compare(name.size() - 4, 4, ".log") != 0) {
        continue;
      }
      struct stat st {};
      if (stat((dir + "/" + name).c_str(), &st) == 0) {
        logs.emplace_back(st.st_mtime, name);
      }
    }
    closedir(d);
  }
  size_t removed = 0;
  // The one being written is not on disk under logs/ yet when not linked.
  const size_t keep = linked ? kSessionLogsKept : kSessionLogsKept - 1;
  if (logs.size() > keep) {
    std::sort(logs.begin(), logs.end());
    for (size_t i = 0; i + keep < logs.size(); ++i) {
      if (logs[i].second == file) continue;
      removed += std::remove((dir + "/" + logs[i].second).c_str()) == 0;
    }
  }
  XELOGI("XPS360 6i: session log logs/{} ({}); {} older removed, last {} kept",
         file,
         linked ? std::string("live hard link to xps360.log")
                : fmt::format("no hard link (errno {}), moved there at the "
                              "next start",
                              link_errno),
         removed, kSessionLogsKept);
}

}  // namespace

int main(int argc, char** argv) {
  const double xps360_main_ms = xps360::timeline::NowMs();  // XPS360 5y
  sceSystemServiceHideSplashScreen();
  for (const char* d : {"/data/xps360", "/data/xps360/content",
                        "/data/xps360/cache", "/data/xps360/games",
                        // Where the user puts their own Lossless.dll.
                        "/data/xps360/lossless"}) {
    mkdir(d, 0777);
  }

  cvars::log_file = std::string(kRoot) + "/xps360.log";
  cvars::log_to_stdout = false;
  cvars::gpu = "vulkan";
  // Sound through the PS5 audio ports (apu/audio_out_ps5.cc); "nop" in
  // settings.toml turns it off.
  cvars::apu = "ps5";
  // Info and up by default: run 26 crawled at 1-2 fps while the game threads
  // wrote hundreds of debug lines a second (kernel calls, XMA) to the disk.
  // The debuglog file brings the debug lines back for bug hunts.
  cvars::log_level =
      access((std::string(kRoot) + "/debuglog").c_str(), F_OK) == 0 ? 3 : 2;
  // Pipeline compilers: Edge takes 75% of the cores (9 of 13), but 6 already
  // run the guest CPUs and 9 more 4 MiB stacks ran the app memory out (run 19).
  cvars::vulkan_pipeline_creation_threads = 4;
  // Synchronous pipelines: async creation skips draws or draws stand-ins
  // until a pipeline compiles; on the console that left characters and
  // ground flickering and vanishing for long stretches (run 27). A first
  // sight costs a short stall instead; the pipeline storage makes the next
  // launch compile them up front.
  // 2026-11-15: back on. Inline compiles froze new games for seconds (Halo 3
  // first play: 53 freezes up to 9.5 s); with the ucode interpreter stand-in
  // the fresh-cache test had 2 frames over 100 ms and a correct picture.
  cvars::async_shader_compilation = true;
  // Host render targets ("performance"). Run 29's dot grid on this path was
  // the newer RADV (now pinned to 0b2d6d1), not the path. The interlock path
  // cost the PS5 GPU ~9 ms a frame in GTA IV (14.6 vs 5.4 ms). Exact float24
  // depth (converted and rounded in the pixel shader) is what makes the
  // picture match: GTA IV reads depth back for lighting and fog, and the
  // host's 32-bit depth greyed the whole scene (A/B 2026-11-15).
  // 2026-11-15: made default after a standing-still test only; driving it
  // dropped to ~28 fps with heavy stutter (user) - on a build before P1-P4,
  // 5k, 5p, 5q and 5r; back to the interlock path then.
  // XPS360 5w (2026-11-16 retest, current build): GTA IV warm drive 59.9 fps
  // (min 59.6) either path, PS5 GPU 14.4 -> 5.8 ms; GTA V 30 fps, 8.7 -> 6.1
  // ms; Halo 3 (performance since 11-15), Crysis 3 and Skyrim same picture.
  // Pictures compared frame by frame (matched screenshots): no difference.
  // Xenia's own default; the reference runs it for every game too. A game
  // that needs the interlock path gets render_target_path = "accuracy" in
  // its games/<name>.toml.
  cvars::render_target_path = "performance";
  cvars::depth_float24_convert_in_pixel_shader = true;
  cvars::depth_float24_round = true;
  // One scheduler line a second: guest switches, ready-wait, I/O queue.
  cvars::guest_scheduler_stats = true;
  // Zero-copy shared memory: the GPU reads guest RAM in place instead of
  // getting dirty pages copied to it every frame. Edge turns it on only for
  // ARM64 (its unified-memory builds); the PS5 is x86-64 but unified memory
  // too, and the guest RAM import already works there (run 29's host buffer).
  cvars::shared_memory_zero_copy = true;
  // RADV's own disk cache, as XPSemu runs it: a pipeline Edge hasn't stored
  // still compiles fast if the driver has seen its shaders before.
  mkdir("/data/xps360/cache/mesa", 0777);
  setenv("MESA_SHADER_CACHE_DIR", "/data/xps360/cache/mesa", 1);
  setenv("MESA_SHADER_CACHE_MAX_SIZE", "1G", 1);
  xe::InitializeLogging("xps360");
  // XPS360 5m: game launcher. launch.txt (the launcher's or a tool's one-shot
  // choice) or boot.txt boot that game directly, as before; with neither and
  // ps5_launcher on (settings.toml), the launcher shows and a choice
  // restarts the app into the game (fresh process, per-game settings intact).
  g_launch_choice = xps360::launcher::ConsumeLaunchChoice();
  // XPS360 5y: startup timeline (ms since static init).
  xps360::timeline::LogProcessStart();
  XELOGI("XPS360 5y timeline: +{:.0f} ms main() entered", xps360_main_ms);
  xps360::timeline::Mark("logging up, launch choice read");
  if (!g_launch_choice.empty()) {
    XELOGI("XPS360 launcher: one-shot choice {} (launch.txt)", g_launch_choice);
  } else if (xps360::launcher::HomeRequested() ||
             access((std::string(kRoot) + "/boot.txt").c_str(), F_OK) != 0) {
    ApplySettingsFile();
    if (xps360::launcher::Wanted() && xps360::launcher::IntroWanted()) {
      // XPS360 ui2: the real boot intro runs as this process's title; it
      // restarts into the launcher when it ends or Cross is pressed.
      g_launch_choice = xps360::launcher::IntroPath();
      xps360::launcher::SetIntroRunning();
      XELOGI("XPS360 intro: playing {} before the dashboard", g_launch_choice);
    } else if (xps360::launcher::Wanted()) {
      XELOGI("XPS360 launcher: no boot.txt, showing the launcher");
      CheckImports();
      InstallCrashCatcher();
      xe::ui::PS5WindowedAppContext launcher_context;
      std::unique_ptr<xe::ui::Window> launcher_window =
          xe::ui::Window::Create(launcher_context, "XPS360", 1920, 1080);
      if (launcher_window && launcher_window->Open()) {
        xps360::launcher::Run(launcher_context, launcher_window.get());
        launcher_context.RunLoop();
        return 0;
      }
      XELOGE("XPS360 launcher: could not open the window, booting GTA IV");
    }
  }
  // XPS360 6p: the 5q rule (GTA IV: mount_cache = false) is gone. Its cause,
  // the PS5's per-launch app write throttle, is handled by the write helper
  // (base/xps360_writer.h): GTA IV's cache writes (2.3 GB in a 5 min drive)
  // no longer sleep in the app (avg 2 ms, 59-60 fps, 0 holds).
  // settings.toml first, then the per-game settings (XPS360 gwin: the game's
  // own needs win, e.g. Halo Reach with the speed switches off):
  // games/Halo3.iso -> games/Halo3.toml,
  // games/GTAIV/default.xex -> games/GTAIV.toml.
  // XPS360 8a: the resolution scale first - the launcher's choice for this
  // game, else its default for all games, else the built-in default (2x =
  // 1440p). A draw_resolution_scale_x/y line in a settings file
  // still wins (test override); never above kResolutionMaxScale.
  std::string xps360_8a_source;
  const int xps360_8a_launcher_scale = xps360::launcher::ResolutionScaleFor(
      LauncherKeyFor(ReadBootTarget()), &xps360_8a_source);
  cvars::draw_resolution_scale_x = xps360_8a_launcher_scale;
  cvars::draw_resolution_scale_y = xps360_8a_launcher_scale;
  {
    // XPS360 5i: a game folder target (games/GTAV) -> games/GTAV.toml; a
    // disc inside a game folder also takes the folder's toml first.
    // XPS360 cc-a: the files are listed first, read below in this order.
    std::vector<std::string> game_files;
    std::string game = StripSlashes(ReadBootTarget());
    {
      const std::string resolved = ResolveBootFolder(game);
      const size_t slash = resolved.find_last_of('/');
      const std::string parent =
          slash == std::string::npos ? "" : resolved.substr(0, slash);
      if (resolved != game) {
        // XPS360 xbla: a package deeper in the game's folder keeps the
        // folder's toml (games/Banjo-Kazooie.toml).
        game = parent == game || resolved.rfind(game + "/", 0) == 0 ? game
                                                                    : resolved;
      } else if (!parent.empty() && parent != std::string(kRoot) + "/games" &&
                 (LowerCase(resolved).ends_with(".iso") ||
                  LowerCase(resolved).ends_with(".zar"))) {  // XPS360 zar
        game_files.push_back(parent + ".toml");
      }
    }
    const std::string xex = "/default.xex";
    if (game.size() > xex.size() &&
        game.compare(game.size() - xex.size(), xex.size(), xex) == 0) {
      game.resize(game.size() - xex.size());
    } else if (size_t dot = game.find_last_of('.');
               dot != std::string::npos && dot > game.find_last_of('/')) {
      game.resize(dot);
    }
    game_files.push_back(game + ".toml");
    xps360_game_settings_file = game + ".toml";  // XPS360 gset
    // XPS360 cc-a: per-game files by title id, config/<TITLEID>.toml, read
    // first (games/<name>.toml and settings.toml win over it). The switch
    // itself is taken from those two (a later UI sets it per game). The title
    // id is read from the boot target's default.xex header here, before any
    // option is used - so every option can take effect from this file except
    // the start-up ones (Xps360StartupOwned).
    // XPS360 xbla: Arcade games run as the full game (license_mask 1), not
    // as their trial (reference issue #32); any settings file still wins.
    {
      const std::string target =
          ResolveBootFolder(StripSlashes(ReadBootTarget()));
      if (xe::vfs::XContentContainerDevice::IsContainerFile(target)) {
        if (auto header = xe::vfs::XContentContainerDevice::ReadContainerHeader(
                std::filesystem::path(target))) {
          const uint32_t type =
              uint32_t(header->content_metadata.content_type.get());
          if (type == 0x000D0000) {
            cvars::license_mask = 1;
            XELOGI("XPS360 xbla: Arcade package {:08X}: license_mask 1 (full "
                   "game) unless a settings file says otherwise",
                   uint32_t(header->content_metadata.execution_info.title_id));
          }
        }
      }
    }
    // XPS360 gwin (2026-11-26, user's choice): settings.toml first, then the
    // game's own files, so a game's file wins for the lines it names (e.g.
    // Halo Reach with the speed switches off) and every other line still
    // comes from settings.toml.
    ApplySettingsFile();
    bool title_files = cvars::ps5_game_settings_files;
    for (const std::string& file : game_files) {
      if (auto v = PeekSettingsBool(file, "ps5_game_settings_files")) {
        title_files = *v;
      }
    }
    if (auto v = PeekSettingsBool(std::string(kRoot) + "/settings.toml",
                                  "ps5_game_settings_files")) {
      title_files = *v;
    }
    if (!title_files) {
      XELOGI("XPS360 cc-a: per-game files by title id off "
             "(ps5_game_settings_files = false), config/ not read");
    } else {
      const std::string target =
          ResolveBootFolder(StripSlashes(ReadBootTarget()));
      std::string how;
      g_cc_early_title_id = EarlyTitleId(target, &how);
      // XPS360 mcrl: a title launch boots a package on the disc: its title.
      if (const auto& tl = xps360::launcher::ConsumedTitleLaunch();
          tl.present && !tl.package.empty()) {
        if (const uint32_t pid =
                xps360::launcher::TitleIdFromPackagePath(tl.package)) {
          g_cc_early_title_id = pid;
          how = "title launch package " + tl.package;
        }
      }
      if (!g_cc_early_title_id) {
        XELOGW("XPS360 cc-a: per-game files by title id on, but the title id "
               "of {} is not known before start ({}) - no config/ file read",
               target, how);
      } else {
        const std::string file = fmt::format("{}/config/{:08X}.toml", kRoot,
                                             g_cc_early_title_id);
        XELOGI("XPS360 cc-a: title id {:08X} ({}), per-game file {} {}",
               g_cc_early_title_id, how, file,
               access(file.c_str(), F_OK) == 0 ? "found" : "not there");
        if (access(file.c_str(), F_OK) == 0) {
          ApplySettingsFile(file, true);
        }
      }
    }
    for (const std::string& file : game_files) {
      ApplySettingsFile(file);
    }
  }
  // XPS360 gwin: settings.toml was read first (above), the game's files win.
  // XPS360 cc-a: the driver's quick-lite path is read when the Vulkan device
  // is made (RADV p3h): set or clear it now, after every settings file.
  if (cvars::ps5_quick_lite) {
    setenv("RADV_XPS360_QUICK_LITE", "1", 1);
  } else {
    unsetenv("RADV_XPS360_QUICK_LITE");
  }
  // XPS360 trainer: the game's trainer (xui360/trainer.cc) rewrites game code
  // while it runs: writable code (as Edge's allow_plugins) and no way-3 tier
  // this session (its native code would keep running the old code).
  // XPS360 trv: not when the trainer is for another title update (it is
  // then not loaded).
  uint32_t trainer_title_id = g_cc_early_title_id;
  if (cvars::ps5_trainer && !trainer_title_id) {
    std::string how;
    trainer_title_id =
        EarlyTitleId(ResolveBootFolder(StripSlashes(ReadBootTarget())), &how);
  }
  if (cvars::ps5_trainer && !xps360::trainer::WantedForThisGame(trainer_title_id)) {
    XELOGI("XPS360 trainer: ps5_trainer on, but the trainer is for another title "
           "update of {:08X}: not loaded, way 3 stays",
           trainer_title_id);
  } else if (cvars::ps5_trainer) {
    cvars::writable_code_segments = true;
    if (cvars::ps5_way3) {
      cvars::ps5_way3 = false;
      XELOGI("XPS360 trainer: ps5_trainer on for this game: writable code, way 3 "
             "off this session (JIT only)");
    }
  }
  // XPS360 xna (#24): XNA games run their .NET runtime in Xbox 360 user mode
  // (KeCreateUserMode). Way-3 native code there nests guest calls on the host
  // stack until the stack guard halts the game's main thread (The Dishwasher:
  // Dead Samurai froze when its first comic is skipped; 15 MiB, 128k calls).
  // The JIT plays them: no way 3 for these games.
  {
    static constexpr uint32_t kXnaUserModeTitles[] = {
        0x58410902,  // The Dishwasher: Dead Samurai
        0x58410A21,  // The Dishwasher: Vampire Smile
    };
    uint32_t xna_title_id = trainer_title_id;
    if (!xna_title_id) {
      std::string how;
      xna_title_id =
          EarlyTitleId(ResolveBootFolder(StripSlashes(ReadBootTarget())), &how);
    }
    for (uint32_t id : kXnaUserModeTitles) {
      if (xna_title_id == id && cvars::ps5_way3) {
        cvars::ps5_way3 = false;
        XELOGI("XPS360 xna: {:08X} runs its XNA runtime in user mode: way 3 off "
               "this session (JIT only)",
               id);
      }
    }
  }
  // XPS360 GPL3: GPL library parts get no implicit primitive ID from a vertex
  // shader compiled without its pixel shader (RADV p3i; no translated pixel
  // shader reads gl_PrimitiveID), so a fast-linked VS is the monolithic one.
  if (cvars::ps5_gpl) {
    setenv("RADV_XPS360_GPL_NO_PRIM_ID", "1", 1);
  } else {
    unsetenv("RADV_XPS360_GPL_NO_PRIM_ID");
  }
  XELOGI("XPS360 cc-a: ps5_quick_lite {} (RADV p3h: unoptimised compiles - "
         "ps5_fast_pipelines, quick stage objects, quick stand-ins - skip NGG "
         "culling and pure optimisation passes)",
         cvars::ps5_quick_lite ? "ON" : "off");
  {  // XPS360 8a: the scale this launch asks for (the GPU logs what it runs).
    if (cvars::draw_resolution_scale_x != xps360_8a_launcher_scale ||
        cvars::draw_resolution_scale_y != xps360_8a_launcher_scale) {
      xps360_8a_source = "settings file (draw_resolution_scale_x/y)";
    }
    // XPS360 rcap: a game that can't keep its speed above a scale.
    if (cvars::ps5_game_fixes) {
      uint32_t rcap_tid = g_cc_early_title_id;
      std::string rcap_how = "from the per-game file step";
      if (!rcap_tid) {
        rcap_tid = EarlyTitleId(ResolveBootFolder(StripSlashes(ReadBootTarget())),
                                &rcap_how);
      }
      if (const auto* cap = xe::xps360_gamefix::FindScaleCap(rcap_tid)) {
        if (cvars::draw_resolution_scale_x > cap->max_scale ||
            cvars::draw_resolution_scale_y > cap->max_scale) {
          XELOGI("XPS360 rcap: {} ({:08X}) runs at most at {}x - {}x{} asked "
                 "(built-in game fix; ps5_game_fixes = false turns it off)",
                 cap->name, rcap_tid, cap->max_scale,
                 cvars::draw_resolution_scale_x, cvars::draw_resolution_scale_y);
          cvars::draw_resolution_scale_x =
              std::min(cvars::draw_resolution_scale_x, cap->max_scale);
          cvars::draw_resolution_scale_y =
              std::min(cvars::draw_resolution_scale_y, cap->max_scale);
          xps360_8a_source = fmt::format("built-in game fix: {} at most {}x",
                                         cap->name, cap->max_scale);
        }
      }
    }
    const int max_scale = xps360::launcher::kResolutionMaxScale;
    if (cvars::draw_resolution_scale_x > max_scale ||
        cvars::draw_resolution_scale_y > max_scale) {
      XELOGW("XPS360 8a: resolution scale {}x{} asked, {}x is the most XPS360 "
             "offers - using {}x",
             cvars::draw_resolution_scale_x, cvars::draw_resolution_scale_y,
             max_scale, max_scale);
    }
    cvars::draw_resolution_scale_x =
        std::clamp(cvars::draw_resolution_scale_x, 1, max_scale);
    cvars::draw_resolution_scale_y =
        std::clamp(cvars::draw_resolution_scale_y, 1, max_scale);
    std::snprintf(xps360_8a_resolution_note, sizeof(xps360_8a_resolution_note),
                  "%dx%d = %dx%d, %s", int(cvars::draw_resolution_scale_x),
                  int(cvars::draw_resolution_scale_y),
                  1280 * int(cvars::draw_resolution_scale_x),
                  720 * int(cvars::draw_resolution_scale_y),
                  xps360_8a_source.c_str());
    XELOGI("XPS360 8a resolution asked: {} (game key {})",
           xps360_8a_resolution_note, LauncherKeyFor(ReadBootTarget()));
  }
  // XPS360 7o: thread placement (needs the settings; before the watchdog,
  // writer and emulator threads start, so they begin in the pool).
  XPS360PlaceInit();
  // XPS360 6p: the un-throttled write helper (xps360-writer via the payload
  // loader); loads in the background, writes go through the app until then.
  xps360::writer::Start();
  xe::memory::ps5::g_gpu_all_views = cvars::ps5_gpu_all_views;
  XELOGI("XPS360 start: Vulkan graphics, render path {}, audio {}, "
         "zero-copy {}",
         cvars::render_target_path, cvars::apu, cvars::shared_memory_zero_copy);
  if (cvars::shared_memory_zero_copy && !cvars::ps5_zc_fence_hold) {
    // XPS360 7x: a correctness fix switched off by a settings file (Skyrim's
    // cart intro clips ran so: exploding / fog-coloured particle geometry).
    XELOGW("XPS360 7x WARNING: ps5_zc_fence_hold = false (settings file) - "
           "the 7u zero-copy fence hold is OFF for this launch: vertex data a "
           "game rewrites after a fence can be drawn late (exploding or "
           "fog-coloured geometry). Remove the line unless this is an A/B.");
  }
  XELOGI("start: {}", FlexibleMemoryText());
  xps360::timeline::Mark("settings read (per-game toml + settings.toml)");
  XELOGI("host page {} bytes, tsc {} Hz", xe::memory::page_size(),
         xe::Clock::host_tick_frequency_platform());
  CheckImports();
  InstallCrashCatcher();
  StartWatchdog();

  const std::string target = ResolveBootFolder(StripSlashes(ReadBootTarget()));
  XELOGI("boot target: {}", target);
  StartSessionLog(target);  // XPS360 6i
  if (cvars::ps5_llvm_probe) {
    XPS360LlvmProbe();
    xe::FlushLog();
    xps360::timeline::Mark("LLVM probe done");
  }
  // XPS360 Native: only for the exact executable the module was built from
  // (GTA IV, USA disc default.xex, 11841536 bytes) - native code for another
  // game or version would be wrong code. Native code has no JIT safepoints, so
  // guest threads run as host threads (the fiber scheduler needs them).
  {
    struct stat st {};
    bool gta4 = cvars::ps5_native &&
                stat(target.c_str(), &st) == 0 && st.st_size == 11841536;
    if (gta4 && !xps360_native_register_gta4) {  // XPS360 6g
      XELOGI("XPS360 Native: GTA IV module not in this eboot (link with "
             "XPS_NATIVE_GAMES=1), JIT only");
      gta4 = false;
    }
    if (gta4) {
      cvars::guest_scheduler = false;
      xps360_native_register_gta4();
      xe::cpu::backend::x64::InstallNativeDoors();
      XELOGI("XPS360 Native: GTA IV module ON (host threads)");
    } else {
      XELOGI("XPS360 Native: no module for this executable (JIT only{})",
             cvars::ps5_native ? "" : ", ps5_native = false");
    }
    xe::FlushLog();
  }
  xe::FlushLog();

  {
    // XPS360 120hz (v1.1): 120 Hz output for this start, decided before the
    // window opens (the driver takes the display mode once per process, when
    // it opens VideoOut; the vclock_ps5.cc wrap answers its question).
    //  - ps5_120hz_fps_patches (on): a game whose own toml turns on a game
    //    patch that raises its frame rate ("Unlock FPS", "60 FPS", "FPS
    //    Uncap", "120 FPS"...), as XPSemu's "refresh: 120" mods.
    //  - XPS360 fg120 (same setting): frame generation on for this game
    //    (Lossless Scaling / FSR 3), as XPSemu's framegen= mods: a 60 fps
    //    game has room for a generated picture only at 120 Hz (120 shown);
    //    a 30 fps game is shown at 60, each picture held 2 vblanks.
    // The TV decides last: no 120 Hz on it = 59.94 Hz as always.
    const int32_t fg_method = xe::ui::vulkan::Xps360FrameGenMethod();
    std::string fps_patches;
    {
      const std::string text = cvars::ps5_game_patches;
      size_t at = 0;
      while (at < text.size()) {
        size_t bar = text.find('|', at);
        if (bar == std::string::npos) bar = text.size();
        std::string t = text.substr(at, bar - at);
        at = bar + 1;
        while (!t.empty() && (t.front() == ' ' || t.front() == '\t')) t.erase(0, 1);
        if (t.empty() || t.front() == '-') continue;  // "-Name": off
        if (t.front() == '+') t.erase(0, 1);
        const std::string l = LowerCase(t);
        auto has = [&l](const char* w) { return l.find(w) != std::string::npos; };
        // A frame-rate patch that raises the rate ("Unlock FPS", "60 FPS",
        // "FPS Uncap", "120 FPS"), not a counter ("Show FPS", "On-screen
        // FPS counter") or a side fix ("Havok physics FPS fix").
        const bool fps = has("fps") || has("framerate") ||
                         has("frame rate") || has("frame-rate");
        const bool raises = has("unlock") || has("uncap") || has("unlimit") ||
                            has("60") || has("120") || has("90");
        const bool counter = has("show") || has("display") ||
                             has("counter") || has("graph");
        if (fps && raises && !counter) {
          fps_patches += (fps_patches.empty() ? "'" : ", '") + t + "'";
        }
      }
    }
    if (xps360::launcher::IntroRunning()) {
      XELOGI("XPS360 120hz: boot intro: 59.94 Hz output (as the dashboard)");
    } else if (cvars::ps5_120hz_fps_patches && !fps_patches.empty() &&
               cvars::ps5_trainer) {
      // GTA IV 2026-11-29: trainer + 120 Hz crashed a loading thread in 3 of
      // 5 starts (read at 2103EA4C80); 0 of 3 at 60 Hz with the trainer and 0
      // of 3 at 120 Hz without it. The trainer keeps the game at 60 Hz.
      XELOGI("XPS360 120hz: FPS patch {} on, but the trainer is on for this "
             "game: 59.94 Hz output (trainer + 120 Hz crashed GTA IV)",
             fps_patches);
    } else if (cvars::ps5_120hz_fps_patches && !fps_patches.empty()) {
      xps360_want_120hz = 2;
      XELOGI("XPS360 120hz: unlocked-FPS patch on for this game ({}): asking "
             "for 120 Hz output (the game's vblank stays at 60 Hz)",
             fps_patches);
    } else if (cvars::ps5_120hz_fps_patches && fg_method >= 0 &&
               cvars::ps5_trainer) {
      // XPS360 fg120: the trainer rule of the FPS patches (GTA IV above).
      XELOGI("XPS360 fg120: frame generation on, but the trainer is on for "
             "this game: 59.94 Hz output (trainer + 120 Hz crashed GTA IV)");
    } else if (cvars::ps5_120hz_fps_patches && fg_method >= 0) {
      // XPS360 fg120: 1, not 2 - the governor keeps its even-cadence hold
      // for the moments frame generation is idle (Guide, uneven frames).
      xps360_want_120hz = 1;
      XELOGI("XPS360 fg120: frame generation on for this game (method {}): "
             "asking for 120 Hz output (the game's vblank stays at 60 Hz)",
             fg_method);
    } else {
      XELOGI("XPS360 120hz: 59.94 Hz output for this start ({})",
             !fps_patches.empty()
                 ? "FPS patch " + fps_patches +
                       " on, but ps5_120hz_fps_patches is off"
             : fg_method >= 0
                 ? std::string("frame generation on, but "
                               "ps5_120hz_fps_patches is off")
                 : std::string("no unlocked-FPS patch or frame generation "
                               "on"));
    }
  }

  // The main thread is the UI thread (Edge's dialogs, achievements and the
  // window run through it); the emulator gets a thread of its own, as in
  // Edge's desktop app.
  xe::ui::PS5WindowedAppContext app_context;
  std::unique_ptr<xe::ui::Window> window =
      xe::ui::Window::Create(app_context, "XPS360", 1920, 1080);
  if (!window || !window->Open()) {
    XELOGE("could not open the PS5 window");
    xe::FlushLog();
  }
  XELOGI("PS5 window open: {}x{}", window ? window->GetActualPhysicalWidth() : 0,
         window ? window->GetActualPhysicalHeight() : 0);
  xps360::timeline::Mark("window open (VideoOut)");
  std::thread emulator_thread(
      [&app_context, target, display = window.get()] {
        RunEmulator(app_context, display, target);
      });
  app_context.RunLoop();
  emulator_thread.join();
  return 0;
}

namespace {
void RunEmulator(xe::ui::WindowedAppContext& app_context,
                 xe::ui::Window* display_window, const std::string target) {
  xe::threading::set_name("Emulator");
  g_main_thread = pthread_self();  // the watchdog's stuck dump follows the emulator

  g_stage = "Emulator constructor";
  auto emulator = std::make_unique<xe::Emulator>(
      "", kRoot, std::string(kRoot) + "/content", std::string(kRoot) + "/cache");

  g_stage = "Emulator::Setup";
  XELOGI("Emulator created");
  xps360::timeline::Mark("emulator thread: Emulator created");
  xe::FlushLog();
  // ImGui before setup: Xam's UI (sign-in, message boxes) draws through the
  // emulator's ImGui drawer; run 25 passed none and XamShowSigninUI crashed
  // in ImGuiDrawer::AddDialog on a null drawer. Edge's EmulatorWindow makes
  // it first and gives it the presenter later; same here.
  app_context.CallInUIThreadSynchronous([display_window] {
    g_imgui_drawer = std::make_unique<xe::ui::ImGuiDrawer>(display_window, 0);
  });
  xe::X_STATUS result = emulator->Setup(
      display_window, g_imgui_drawer.get(), true,
      [](xe::cpu::Processor* processor) {
        if (cvars::apu == "nop") {
          XELOGI("audio: off (apu = nop)");
          return xe::apu::nop::NopAudioSystem::Create(processor);
        }
        XELOGI("audio: PS5 AudioOut");
        return xe::apu::ps5::AudioOutSystem::Create(processor);
      },
      []() -> std::unique_ptr<xe::gpu::GraphicsSystem> {
        // Vulkan (RADV on the console's GPU) unless /data/xps360/nullgpu
        // exists: the null backend stays one file away for CPU-only A/B runs.
        if (xps360::DevHooks() &&  // XPS360 rel1
            access((std::string(kRoot) + "/nullgpu").c_str(), F_OK) == 0) {
          XELOGI("graphics: null (the nullgpu file is present)");
          return std::make_unique<xe::gpu::null::NullGraphicsSystem>();
        }
        XELOGI("graphics: Vulkan");
        return std::make_unique<xe::gpu::vulkan::VulkanGraphicsSystem>();
      },
      [](xe::ui::Window* window) {
        // The DualSense as controller 1 (dualsense_input_ps5.cc). Without a
        // driver GTA IV stopped at "reconnect the controller" (run 22).
        std::vector<std::unique_ptr<xe::hid::InputDriver>> drivers;
        // Setup is the factory's job (Edge's CreateInputDrivers does it):
        // run 23 skipped it and the pad was never opened.
        auto pad = std::make_unique<xe::hid::ps5::DualSenseInputDriver>(window, 0);
        if (XSUCCEEDED(pad->Setup())) {
          drivers.push_back(std::move(pad));
        }
        return drivers;
      });
  XELOGI("Emulator::Setup -> {:08X}, {}", result, FlexibleMemoryText());
  xps360::timeline::Mark("Emulator::Setup done (memory, CPU backend, HID, VFS, kernel)");
  XPS360ProfilerSetProcessor(emulator->processor());
  if (cvars::ps5_way3_selftest) {
    g_stage = "way 3 self-test";
    XPS360Way3SelfTest(emulator->memory(), emulator->processor());
    xe::FlushLog();
    XELOGI("SELFTEST: done, starting the game in the same run");
    xe::FlushLog();
  }
  if (cvars::ps5_way3 && !xe::cpu::native::module().table) {
    // XPS360 5b: the cache root; the pack inside is keyed by the XEX hash,
    // build id and LLVM key once the game is known (xps360_precompile.cc).
    const std::string cache_dir =
        cvars::ps5_way3_cache ? std::string("/data/xps360/w3cache") : std::string();
    XPS360StartWay3Tier(emulator->processor(), cvars::ps5_way3_workers, cache_dir,
                        cvars::ps5_way3_no_jit);
    // XPS360 5y early pack: this file's identity from its last launch (path,
    // size, mtime; a folder game adds its default.xex) opens the pack now,
    // while the GPU and the XEX load go on. The full XEX hash still decides.
    {
      std::string key;
      struct stat st {};
      if (stat(target.c_str(), &st) == 0) {
        key = fmt::format("{}|{}|{}", target, uint64_t(st.st_size),
                          int64_t(st.st_mtime));
        if (S_ISDIR(st.st_mode)) {
          struct stat xs {};
          if (stat((target + "/default.xex").c_str(), &xs) == 0) {
            key += fmt::format("|{}|{}", uint64_t(xs.st_size), int64_t(xs.st_mtime));
          } else {
            key.clear();
          }
        }
      }
      // XPS360 mcrl: a title launch's package has its own identity.
      if (const auto& tl = xps360::launcher::ConsumedTitleLaunch();
          !key.empty() && tl.present &&
          (!tl.package.empty() || !tl.module.empty())) {
        key += "|pkg=" + tl.package + "|mod=" + tl.module;
      }
      xps360_aot::StartEarly(key);
    }
  }
  xe::FlushLog();
  if (XFAILED(result)) {
    XELOGE("setup failed; stopping");
    xe::FlushLog();
    for (;;) sleep(60);
  }

  g_stage = "SetupSubsystems";
  result = emulator->SetupSubsystems();
  XELOGI("SetupSubsystems -> {:08X}, {}", result, FlexibleMemoryText());
  xps360::timeline::Mark("SetupSubsystems done (Vulkan device, GPU, audio)");
  // The presenter paints the TV only once the window holds it: Edge's desktop
  // EmulatorWindow does window->SetPresenter after setup; our app has no
  // EmulatorWindow, so nothing connected it (run 20: black screen, no
  // VulkanPresenter line at all). Same call, in the UI thread.
  if (display_window && emulator->graphics_system() &&
      emulator->graphics_system()->presenter()) {
    xe::ui::Presenter* presenter = emulator->graphics_system()->presenter();
    xe::ui::GraphicsProvider* provider =
        emulator->graphics_system()->provider();
    // Xam dialogs navigate with the pad through ImGui.
    g_imgui_drawer->LoadInputSystem(emulator->input_system());
    app_context.CallInUIThreadSynchronous([display_window, presenter,
                                           provider] {
      display_window->SetPresenter(presenter);
      // UI drawing on top of the game, as Edge's EmulatorWindow wires it:
      // the immediate drawer, ImGui, and our FPS counter.
      g_immediate_drawer = provider->CreateImmediateDrawer();
      if (g_immediate_drawer) {
        g_immediate_drawer->SetPresenter(presenter);
        g_imgui_drawer->SetPresenterAndImmediateDrawer(
            presenter, g_immediate_drawer.get());
        new FpsOverlay(g_imgui_drawer.get());  // owned by the drawer's list
      }
    });
    XELOGI("presenter connected to the PS5 window, UI overlay {}",
           g_imgui_drawer ? "on" : "unavailable");
    xps360::timeline::Mark("presenter connected");
    StartScreenshots(app_context, presenter);
    // XPS360 ui4: in-game Guide + achievement toast (both off by default;
    // nothing runs then but the achievement hook's unlock list).
    {
      xps360::xui::overlay::Host host;
      host.presenter = presenter;
      host.device =
          static_cast<xe::ui::vulkan::VulkanProvider*>(provider)->vulkan_device();
      xe::Emulator* emu = emulator.get();
      host.title = [emu] { return emu->title_name(); };
      host.title_id = [emu] { return emu->title_id(); };
      // XPS360 ui5: the XPSemu way, not Emulator::Pause (thread suspend
      // never returns on the PS5): audio pump stopped, guest CPUs parked
      // between fibers, guest clock frozen; resume in the reverse order.
      host.pause = [emu] { GuidePause(emu, true); };
      host.resume = [emu] { GuidePause(emu, false); };
      xps360_gset_boot_target = ReadBootTarget();  // XPS360 gset (Restart game)
      xps360::xui::overlay::Start(host);
    }
  } else {
    XELOGW("no presenter to connect (null graphics?)");
  }

  g_stage = "MountStandardDrives";
  emulator->MountStandardDrives();
  xe::FlushLog();
  xps360::timeline::Mark("standard drives mounted");

  // XPS360 ui9: players 2-4 (ps5_extra_pads, off): a second PS5 user's
  // DualSense drives controller slot 2-4 and signs in that slot's profile
  // (logged_profile_slot_N_xuid, chosen in the dashboard's Profile page).
  // XPS360 mp: a slot left Automatic (the default) takes the first profile
  // nobody has (not player 1's, not one chosen for another slot, not one
  // signed in); the PC test pad's is only named, never signed in.
  XPS360ExtraPadsStart([emu = emulator.get()](int slot) {
    namespace accounts = xps360::xui::accounts;
    auto* ks = emu->kernel_state();
    if (!ks || !ks->xam_state()) return;
    auto* pm = ks->xam_state()->profile_manager();
    if (!pm || pm->GetProfile(uint8_t(slot))) return;
    uint64_t xuid = accounts::Slot(slot);
    const char* how = "chosen in Settings > Profile";
    if (!xuid && cvars::ps5_auto_profiles && pm->GetAccounts()) {
      const uint64_t p1 = accounts::Player1();
      for (const auto& [x, info] : *pm->GetAccounts()) {
        bool taken = x == p1 || pm->GetProfile(x) != nullptr;
        for (int s = 0; s < accounts::kSlots; ++s) taken |= s != slot && accounts::Slot(s) == x;
        if (!taken) {
          xuid = x;
          how = "automatic: the first free profile";
          break;
        }
      }
    }
    if (!xuid) {
      XELOGI("XPS360 mp: player {} plays without a profile (none free; choose one in "
             "the Guide > Settings > Controller)", slot + 1);
      return;
    }
    if (xps360::pads::IsTestPad(slot)) {
      XELOGI("XPS360 mp: player {} would sign in {:016X} \"{}\" ({}) - the PC test pad: "
             "not signed in", slot + 1, xuid, accounts::Gamertag(xuid), how);
      return;
    }
    pm->Login(xuid, uint8_t(slot), true);
    XELOGI("XPS360 ui9: player {} signed in ({:016X} \"{}\", {}) as their pad came",
           slot + 1, xuid, accounts::Gamertag(xuid), how);
  });

  // XPS360 5i: install discs beside the game, mounted in place (no copy):
  // their content\<xuid>\<title>\<type>\ packages count as installed HDD
  // content (content_manager.cc 5i). Host content folders still win.
  {
    g_stage = "install discs";
    int mounted = 0;
    for (const std::string& iso : FindInstallDiscs(target)) {
      const std::string device_path =
          fmt::format("\\Device\\XPS360Install{}", mounted);
      // XPS360 zar: a .zar install disc goes through the ZArchive device.
      std::unique_ptr<xe::vfs::Device> device;
      if (LowerCase(iso).ends_with(".zar")) {
        device = std::make_unique<xe::vfs::DiscZarchiveDevice>(
            device_path, std::filesystem::path(iso));
      } else {
        device = std::make_unique<xe::vfs::DiscImageDevice>(
            device_path, std::filesystem::path(iso));
      }
      if (!device->Initialize()) {
        XELOGW("XPS360 5i: {} is no Xbox disc image, skipped", iso);
        continue;
      }
      xe::vfs::VirtualFileSystem* fs = emulator->file_system();
      fs->RegisterDevice(std::move(device));
      xe::vfs::Entry* content = fs->ResolvePath(device_path + "\\content");
      if (!content) {
        XELOGI("XPS360 5i: {} has no content folder, not an install disc", iso);
        fs->UnregisterDevice(device_path);
        continue;
      }
      // Log what it holds: content\<xuid>\<title>\<type>\<package>.
      int packages = 0;
      for (const auto& xuid : content->children()) {
        for (const auto& title : xuid->children()) {
          for (const auto& type : title->children()) {
            for (const auto& package : type->children()) {
              XELOGI("XPS360 5i: install disc package {}\\{}\\{}\\{} ({} MiB)",
                     xuid->name(), title->name(), type->name(), package->name(),
                     package->size() >> 20);
              ++packages;
            }
          }
        }
      }
      emulator->kernel_state()->content_manager()->Xps360AddInstallRoot(
          device_path);
      XELOGI("XPS360 5i: install disc {} mounted as {} ({} packages, used in "
             "place, nothing copied)",
             iso, device_path, packages);
      ++mounted;
    }
    xe::FlushLog();
  }

  // XPS360 mcrl: title-to-title launches restart the app (a fresh process)
  // and come back here with launch.txt's extra lines.
  const xps360::launcher::TitleLaunch& mcrl = xps360::launcher::ConsumedTitleLaunch();
  {
    auto* xam = emulator->kernel_state()
                    ->GetKernelModule<xe::kernel::xam::XamModule>("xam.xex")
                    .get();
    if (xam) {
      // host_path stays empty as before (the 5i disc swap reads it): the
      // callback below names the boot target itself. The package a title
      // launch booted is where a relative launch of the title starts from.
      auto& ld = xam->loader_data();
      ld.package_path = mcrl.package;
      if (mcrl.present) {
        ld.launch_flags = mcrl.flags;
        ld.launch_data.clear();
        for (size_t i = 0; i + 1 < mcrl.data_hex.size(); i += 2) {
          ld.launch_data.push_back(uint8_t(
              std::strtoul(mcrl.data_hex.substr(i, 2).c_str(), nullptr, 16)));
        }
        ld.launch_data_present = !ld.launch_data.empty();
      }
    }
    if (mcrl.present) {
      cvars::launch_module = mcrl.module;
      if (!mcrl.xbox_disc.empty()) {
        emulator->InsertXboxGame(std::filesystem::path(mcrl.xbox_disc));
      }
      XELOGI("XPS360 mcrl: started by a title launch: package '{}', module "
             "'{}', flags {:X}, {} bytes of launch data{}",
             mcrl.package, mcrl.module, mcrl.flags, mcrl.data_hex.size() / 2,
             mcrl.xbox_disc.empty() ? "" : ", original Xbox game in the drive");
    }
    const std::string boot_raw = ReadBootTarget();
    emulator->set_on_launch_new_title(
        [target, boot_raw](const std::string& host_path,
                           const std::string& module, uint32_t flags,
                           const std::string& data_hex,
                           const std::string& xbox_disc,
                           const std::string& package) {
          xps360::launcher::TitleLaunch next;
          next.present = true;
          next.package = package;
          next.module = module;
          next.flags = flags;
          next.data_hex = data_hex;
          next.xbox_disc = xbox_disc;
          // The same boot target keeps its launcher key, per-game files and
          // session log name; another host file is named as it is.
          std::string to =
              host_path.empty() || host_path == target ? boot_raw : host_path;
          // A loose default.xex game starting another executable beside it.
          if (host_path.empty() && package.empty() && !module.empty() &&
              module.find_first_of(":\\/") == std::string::npos &&
              target.size() > 4 &&
              LowerCase(target.substr(target.size() - 4)) == ".xex") {
            to = target.substr(0, target.find_last_of('/') + 1) + module;
            next.module.clear();
          }
          int rc = 0;
          // Off the guest thread (a fiber's stack); LoadExec ends the process.
          std::thread restart(
              [&] { rc = xps360::launcher::RestartIntoTitle(to, next); });
          restart.join();
          XELOGE("XPS360 mcrl: the restart into the new title was refused "
                 "({:08X}); the title ends",
                 uint32_t(rc));
          xe::FlushLog();
        });
    emulator->set_on_exit_to_dashboard([]() {
      std::thread restart([] {
        xps360::launcher::RestartToLauncherFromTitle(
            "the title asked for the dashboard");
      });
      restart.join();
      return false;  // refused: Edge ends the title (quick_exit) as before
    });
  }
  g_stage = "LaunchPath";
  XPS360ManifestStart();  // XPS360 5a: manifest start
  result = emulator->LaunchPath(target, mcrl.package);  // XPS360 mcrl
  if (XSUCCEEDED(result)) {
    XPS360ManifestSetGame(emulator.get());
  }
  if (cvars::ps5_battle && xe::cpu::native::module().table) {
    XPS360StartBattle(emulator->processor());
  }
  XELOGI("LaunchPath -> {:08X}, {}", result, FlexibleMemoryText());
  if (XFAILED(result)) {
    // XPS360 lerr (user: "a missing game = a clear message"): the game could
    // not start (its file gone since the dashboard listed it, a drive pulled
    // out, a file the emulator can't read) - before, the screen stayed black
    // here for ever. Back to the dashboard, which shows why.
    struct stat st {};
    const bool missing = stat(target.c_str(), &st) != 0;
    std::string root;
    const std::string drive = xps360::launcher::DriveName(target, &root);
    const std::string kind = !missing ? "failed" : root == "/data" ? "missing" : "drive";
    xps360::launcher::WriteSmallFile(
        std::string(xps360::launcher::kDir) + "/launch_error.txt",
        fmt::format("{}\n{}\n{}\n{:08X}\n", kind, target, drive, uint32_t(result)));
    XELOGE("XPS360 lerr: the game could not start ({}: {}, {:08X}) - back to "
           "the dashboard", kind, target, uint32_t(result));
    xe::FlushLog();
    xps360::launcher::RestartToLauncherFromTitle("the game could not start");
  }
  // XPS360 cc-a: the title id the per-game file was picked by vs the one the
  // emulator runs (only when ps5_game_settings_files read one).
  if (g_cc_early_title_id && XSUCCEEDED(result) &&
      emulator->title_id() != g_cc_early_title_id) {
    XELOGW("XPS360 cc-a: the emulator runs title id {:08X}, but config/{:08X}"
           ".toml was picked from the boot target's header - the wrong "
           "per-game file may be in effect",
           emulator->title_id(), g_cc_early_title_id);
  }
  xps360::timeline::Mark("LaunchPath returned");
  xe::FlushLog();

  g_stage = "running (heartbeat loop)";
  // Heartbeat: the title stays up; the log shows it is alive.
  const uint64_t t0 = xe::Clock::QueryHostUptimeMillis();
  for (int beat = 1;; ++beat) {
    sleep(5);
    XELOGI("heartbeat {}: {} s up", beat,
           (xe::Clock::QueryHostUptimeMillis() - t0) / 1000);
    xe::FlushLog();
  }
}
}  // namespace
