/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * 5b. Manifest stage 2 + lazy AOT with a persistent cache (master queue      *
 * items 5 + 6, playbook P4, upgrade menu S1; spec docs/manifest/, notes      *
 * K:\hydroid-work\tmp\block_manifest2_notes.md).                              *
 *                                                                            *
 * One thread, "XPS360 AOT", started when the manifest thread knows the game  *
 * (XEX hash + build id, xps360_manifest.cc):                                *
 *  (c) opens the way-3 pack for this XEX + build + LLVM key (way3_ps5.cc):   *
 *      everything compiled in earlier launches is linked, not compiled;      *
 *  (a) reads the newest manifest of this XEX (this build's folder, else the *
 *      newest older build's) and checks every function's code hash against  *
 *      the guest code now in memory;                                         *
 *  (b) queues them to the way-3 threads: hot first, then the ones in the    *
 *      pack, then the pack's own extras, then the rest to compile; and      *
 *      paces the threads every 250 ms from the guest CPUs' busy time       *
 *      (xps360_stats): all spare cores before the first frame and while the *
 *      busiest guest CPU is under ps5_aot_loading_load %, ps5_aot_play_    *
 *      workers in play, none over ps5_aot_pause_load % (the lazy tier's own  *
 *      ps5_way3_workers threads keep turning what the game runs now native, *
 *      as before 5b, unless ps5_aot_pause_lazy);                            *
 *  (d) logs "AOT:" lines: queued, linked from the pack, compiled, the time  *
 *      to "all hot native", and (from the profiler) the share of guest CPU  *
 *      time in native code.                                                  *
 * The JIT always runs first and stays the fallback; nothing here blocks a    *
 * guest or GPU thread. Each part has its own switch, all on by default.     *
 ******************************************************************************
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <fstream>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "third_party/fmt/include/fmt/format.h"
#include "xenia/app_ps5/xps360_aot.h"
#include "xenia/base/clock.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/threading.h"
#include "xenia/base/xps360_stats.h"
#include "xenia/base/xps360_timeline.h"  // XPS360 5y
#include "xenia/base/xps360_vclock.h"  // XPS360 5f governor
#include "xenia/base/xps360_bg.h"  // XPS360 6h
#include "xenia/base/xxhash.h"
#include "xenia/cpu/module.h"
#include "xenia/cpu/processor.h"
#include "xenia/memory.h"

// (a) + (b): the manifest's functions to way 3.
DEFINE_bool(ps5_manifest_precompile, true,  // on: 5d console test passed (GTA IV aot5d_1..3)
            "XPS360 5b: at boot read the newest manifest of this game (this "
            "build's, else the newest older build's; every function checked by "
            "its code hash) and compile its functions ahead with way 3: hot "
            "first, then the rest.",
            "CPU");
// (b): the compile budget.
DEFINE_bool(ps5_aot_pacer, true,
            "XPS360 5b: AOT compile budget from the guest's load: all spare "
            "cores while the game loads, ps5_aot_play_workers in play, none "
            "while the busiest guest CPU is over ps5_aot_pause_load %. Off: AOT "
            "work runs on the ps5_way3_workers threads only, never paused.",
            "CPU");
DEFINE_int32(ps5_aot_workers, 0,
             "XPS360 5b: compile threads while loading (0 = auto: logical CPUs "
             "- 4, 2..10; fewer when flexible memory is short).",
             "CPU");
DEFINE_int32(ps5_aot_force_workers, 0,
             "XPS360 5j (test only): when > 0, the AOT budget is always this many "
             "compile threads (no pacer), to reproduce the first-launch load.",
             "CPU");
DEFINE_int32(ps5_aot_play_workers, 2,
             "XPS360 5b: AOT compile threads in play (busiest guest CPU between "
             "ps5_aot_loading_load and ps5_aot_pause_load %).",
             "CPU");
DEFINE_int32(ps5_bg_play_cap, 2,  // XPS360 6h
             "XPS360 6h: background compile threads in play (not loading) at "
             "most, shared by way 3 / AOT and the JIT bulk (way 3 first); "
             "-1 = no cap (as before 6h).",
             "CPU");
DEFINE_int32(ps5_aot_pause_load, 80,
             "XPS360 5b: AOT compiling pauses while the busiest guest CPU is "
             "busier than this (percent).",
             "CPU");
DEFINE_int32(ps5_aot_loading_load, 30,
             "XPS360 5b: under this busiest-guest-CPU load (percent) the game "
             "counts as loading: all spare cores compile.",
             "CPU");
DEFINE_int32(ps5_aot_min_free_mib, 160,
             "XPS360 5b: no extra compile threads below this much free flexible "
             "memory (MiB).",
             "CPU");
// XPS360 cpn: more compile threads while a first launch's backlog is long.
DEFINE_bool(ps5_cpn_boost, false,
            "XPS360 cpn: in play, while more than ps5_cpn_boost_backlog "
            "functions wait for LLVM (hot + frontier + first-call), "
            "ps5_cpn_boost_workers more compile threads (lowest priority) - "
            "only while the GPU thread is under 50% busy, no frame-time hold "
            "and memory allows. (The background-only work of ps5_cpn_spec_queue "
            "and the ps5_cpn_tier0 redos waits on the same signals, boost or "
            "not.)",
            "CPU");
DEFINE_int32(ps5_cpn_boost_workers, 2,
             "XPS360 cpn: extra compile threads of the boost (1..8).", "CPU");
DEFINE_int32(ps5_cpn_boost_backlog, 128,
             "XPS360 cpn: waiting functions above which the boost starts (it "
             "stops under a quarter of this).",
             "CPU");
DEFINE_bool(ps5_aot_pause_lazy, false,
            "XPS360 5b: also pause the lazy tier (functions the JIT just "
            "defined) while AOT is paused for load. Off = as before 5b.",
            "CPU");
// (c): the pack's write budget (the console slows writes after ~1 GB a launch).
DEFINE_int32(ps5_way3_cache_write_mib, 384,
             "XPS360 5b: most way-3 code written to the pack in one launch (MiB).",
             "CPU");
DEFINE_int32(ps5_way3_cache_max_mib, 1024,
             "XPS360 5b: largest pack per game and build (MiB); new code is not "
             "kept past it.",
             "CPU");
// (d): the log.
DEFINE_bool(ps5_aot_log, true,
            "XPS360 5b: AOT log lines (progress every 5 s while working, time "
            "to all hot native, native share of guest CPU time every 5 s).",
            "CPU");
DECLARE_bool(ps5_way3_cache);
// XPS360 5y: the pack opens while the emulator is still being set up.
DEFINE_bool(ps5_early_pack, true,
            "XPS360 5y: open the way-3 pack while the emulator sets up (before "
            "the game's first instruction), from the identity of the last launch "
            "of the same file (path + size + mtime + build). The full XEX hash "
            "still runs and must match; on any difference the AOT pass is "
            "skipped (the lazy tier links only records whose guest code hash "
            "matches, as always) and the remembered identity is dropped.",
            "CPU");

int XPS360PlacePoolCpus();  // XPS360 7r: app_ps5/xps360_7o_place.inc

namespace {
using namespace xps360_aot;
using Clock = std::chrono::steady_clock;

std::atomic<xe::cpu::Processor*> g_processor{nullptr};
std::mutex g_lock;
std::condition_variable g_cv;
bool g_known = false;  // g_lock
uint32_t g_title = 0;
uint64_t g_xex = 0, g_build = 0;
// XPS360 5y early pack: the remembered identity (g_lock).
bool g_early = false;
bool g_pass_started = false;
uint32_t g_etitle = 0;
uint64_t g_exex = 0, g_ebuild = 0;
std::string g_id_key;  // "" = no early identity key this launch
constexpr const char* kIdentityFile = "/data/xps360/launcher/identity.txt";
std::unique_ptr<xe::threading::Thread> g_thread;
const Clock::time_point g_boot = Clock::now();
// XPS360 6c: the JIT bulk waits for the pack (so it skips what the pack has)
// and takes the manifest's order (hot first) when there is one.
std::atomic<bool> g_6c_ready{false};
std::mutex g_6c_lock;
std::vector<uint32_t> g_6c_order;  // g_6c_lock
void Mark6cReady() { g_6c_ready.store(true, std::memory_order_release); }

int64_t MsSince(Clock::time_point t) {
  return int64_t(
      std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t).count());
}

int AllWorkers(int base) {
  int n = cvars::ps5_aot_workers;
  if (n <= 0) {
    const int hw = int(std::thread::hardware_concurrency());
    n = std::clamp(hw - 4, 2, 10);
    // XPS360 7r: with 7o placement every compile thread shares the 5-CPU
    // background pool; keep one of its CPUs free (lock holders, pool work).
    if (const int pool = XPS360PlacePoolCpus(); pool > 0) {
      n = std::min(n, std::max(pool - 1, 2));
    }
  }
  return std::clamp(std::max(n, base), 1, 16);
}

enum class Phase { kBoot, kLoading, kPlay, kBusy, kUnknown };
const char* PhaseName(Phase p) {
  switch (p) {
    case Phase::kBoot: return "boot, no frame yet";
    case Phase::kLoading: return "loading";
    case Phase::kPlay: return "play";
    case Phase::kBusy: return "guest busy: paused";
    case Phase::kUnknown: return "load unknown";
  }
  return "?";
}

class Pass {
 public:
  void Main() {
    bool early = false;
    {
      std::unique_lock<std::mutex> lock(g_lock);
      g_cv.wait(lock, [] { return g_known || g_early; });
      early = g_early;
    }
    if (early) {
      // XPS360 5y: the pack from the remembered identity, now; the list
      // waits for the real one (the XEX in memory, its full hash).
      if (!Way3Running()) {
        XELOGI("AOT: way 3 is not running (ps5_way3 off or a native module); nothing to do");
        Mark6cReady();  // XPS360 6c (no pass)
        return;
      }
      t0_ = Clock::now();
      if (cvars::ps5_way3_cache) {
        std::string line;
        Way3OpenCache(g_exex, g_ebuild,
                      uint32_t(std::max(cvars::ps5_way3_cache_write_mib, 0)),
                      uint32_t(std::max(cvars::ps5_way3_cache_max_mib, 0)), &line);
        XELOGI("{} [5y: opened early, XEX {:016X} remembered for this file]", line,
               g_exex);
        xps360::timeline::Mark("native pack open + 5d self-check (early)");
      } else {
        Way3CacheDecided();
      }
      {
        std::unique_lock<std::mutex> lock(g_lock);
        g_cv.wait(lock, [] { return g_known; });
      }
      if (g_xex != g_exex || g_build != g_ebuild || g_title != g_etitle) {
        XELOGW("AOT 5y: the full XEX hash {:016X} (build {:016X}, title {:08X}) is not "
               "the remembered {:016X} ({:016X}, {:08X}): AOT pass skipped this "
               "launch (the lazy tier links only records whose guest code hash "
               "matches); the remembered identity is dropped",
               g_xex, g_build, g_title, g_exex, g_ebuild, g_etitle);
        Mark6cReady();  // XPS360 6c (no pass)
        return;
      }
      XELOGI("AOT 5y: early pack confirmed by the full XEX hash {:016X}", g_xex);
      BuildList();
      Mark6cReady();  // XPS360 6c
      Pace();
      return;
    }
    if (!g_xex) {
      Way3CacheDecided();
      XELOGW("AOT: no game identity (the manifest thread did not start); the lazy tier "
             "only");
      Mark6cReady();  // XPS360 6c (no pass)
      return;
    }
    if (!Way3Running()) {
      XELOGI("AOT: way 3 is not running (ps5_way3 off or a native module); nothing to do");
      Mark6cReady();  // XPS360 6c (no pass)
      return;
    }
    t0_ = Clock::now();
    // (c) The pack first: the list below sorts by what it holds.
    if (cvars::ps5_way3_cache) {
      std::string line;
      Way3OpenCache(g_xex, g_build, uint32_t(std::max(cvars::ps5_way3_cache_write_mib, 0)),
                    uint32_t(std::max(cvars::ps5_way3_cache_max_mib, 0)), &line);
      XELOGI("{}", line);
      xps360::timeline::Mark("native pack open + 5d self-check");  // XPS360 5y
    } else {
      Way3CacheDecided();
      XELOGI("W3CACHE: off (ps5_way3_cache = false): compiled code is not kept");
    }
    BuildList();
    Mark6cReady();  // XPS360 6c
    Pace();
  }

 private:
  // (a) + the pack: one ordered list for the way-3 threads.
  void BuildList() {
    const auto t1 = Clock::now();
    std::vector<CacheFunc> pack;
    Way3CacheFunctions(&pack);
    struct Ranked {
      Item item;
      uint32_t calls;
    };
    std::vector<Ranked> hot, cached, compile;
    std::vector<Item> extra;
    std::unordered_set<uint32_t> named;
    size_t changed = 0, not_loaded = 0, unchecked = 0, pack_changed = 0,
           pack_not_loaded = 0;
    bool have = false;
    if (cvars::ps5_manifest_precompile) {
      have = LoadNewestManifest(g_title, g_xex, g_build, &manifest_);
      if (!have) {
        XELOGI("AOT: no manifest of this XEX yet{}{}; {}", manifest_.note.empty() ? "" : " (",
               manifest_.note.empty() ? "" : manifest_.note + ")",
               pack.empty() ? "the lazy tier only (it records one for the next launch)"
                            : "the pack's functions only");
      }
    } else {
      XELOGI("AOT: manifest precompile off (ps5_manifest_precompile = false)");
    }
    if (have) {
      named.reserve(manifest_.funcs.size());
      for (const ManifestFunc& f : manifest_.funcs) {
        const int check = CheckGuestCode(f.address, f.size, f.hash);
        if (check == 0) {
          ++changed;  // the code there is not what was recorded
          continue;
        }
        if (check < 0) {
          ++not_loaded;  // its module isn't loaded now: the lazy tier, when it runs
          continue;
        }
        if (check == 2) ++unchecked;
        Ranked r;
        r.item.address = f.address;
        r.item.end = f.size >= 4 ? f.address + f.size - 4 : 0;
        r.calls = f.calls;
        named.insert(f.address);
        if (f.flags & kFuncHot) {
          r.item.klass = kHot;
          hot.push_back(r);
        } else if (Way3CacheHas(f.address)) {
          r.item.klass = kCached;
          cached.push_back(r);
        } else {
          r.item.klass = kCompile;
          compile.push_back(r);
        }
      }
    }
    // The pack's functions the manifest doesn't name (recorded with recording
    // off, or after the manifest's last write): linked too.
    for (const CacheFunc& c : pack) {
      if (named.count(c.address)) continue;
      const int check = CheckGuestCode(c.address, c.end - c.address + 4, c.hash);
      if (check == 0) {
        ++pack_changed;
      } else if (check < 0) {
        ++pack_not_loaded;
      } else {
        Item it;
        it.address = c.address;
        it.end = c.end;
        it.klass = kCached;
        extra.push_back(it);
      }
    }
    auto by_calls = [](const Ranked& a, const Ranked& b) {
      return a.calls != b.calls ? a.calls > b.calls : a.item.address < b.item.address;
    };
    std::sort(hot.begin(), hot.end(), by_calls);
    std::sort(cached.begin(), cached.end(), by_calls);
    std::sort(compile.begin(), compile.end(), by_calls);
    std::sort(extra.begin(), extra.end(),
              [](const Item& a, const Item& b) { return a.address < b.address; });
    std::vector<Item> items;
    items.reserve(hot.size() + cached.size() + extra.size() + compile.size());
    size_t hot_in_pack = 0;
    for (const Ranked& r : hot) {
      items.push_back(r.item);
      hot_in_pack += Way3CacheHas(r.item.address) ? 1 : 0;
    }
    for (const Ranked& r : cached) items.push_back(r.item);
    items.insert(items.end(), extra.begin(), extra.end());
    for (const Ranked& r : compile) items.push_back(r.item);
    {  // XPS360 6c order: hot, then the rest the manifest names (by calls)
      std::lock_guard<std::mutex> lock6(g_6c_lock);
      g_6c_order.clear();
      for (const Ranked& r : hot) g_6c_order.push_back(r.item.address);
      for (const Ranked& r : cached) g_6c_order.push_back(r.item.address);
      for (const Ranked& r : compile) g_6c_order.push_back(r.item.address);
    }
    hot_total_ = hot.size();
    total_ = items.size();
    Way3QueueAot(items);
    if (have) {
      XELOGI("AOT: manifest {} ({}, {} bytes): {} functions - {} with changed code "
             "skipped, {} in modules not loaded now, {} without a code hash{}",
             manifest_.path,
             manifest_.older_build
                 ? fmt::format("older build {:016X}: this build's folder had none",
                               manifest_.build_id)
                 : std::string("this build"),
             manifest_.file_size, manifest_.funcs.size(), changed, not_loaded, unchecked,
             manifest_.note.empty() ? "" : "; passed over: " + manifest_.note);
      if (!manifest_.older_build && WarmMarkerFound(manifest_, g_xex, g_build)) {
        XELOGI("AOT: warm marker found (an earlier launch finished this manifest): "
               "expect everything from the pack, no compiles");
      }
    }
    xps360::timeline::Mark("AOT queue built (manifest read)");  // XPS360 5y
    XELOGI("AOT: queued {} functions in {} ms: {} hot ({} in the pack), {} more in the "
           "pack, {} in the pack only, {} to compile; pack entries skipped: {} changed "
           "code, {} not loaded now",
           items.size(), MsSince(t1), hot.size(), hot_in_pack, cached.size(), extra.size(),
           compile.size(), pack_changed, pack_not_loaded);
    if (items.empty()) hot_logged_ = all_logged_ = true;
  }

  // (b) The budget, every 250 ms; (d) progress lines.
  void Pace() {
    const int base = Way3BaseWorkers();
    const int all = AllWorkers(base);
    const double tsc_ms = double(xe::Clock::host_tick_frequency_platform()) / 1000.0;
    constexpr int kCpus = xe::xps360_stats::kGuestCpus;
    uint64_t snap[3][kCpus] = {};
    Clock::time_point snap_t[3];
    for (int k = 0; k < 3; ++k) snap_t[k] = Clock::now();
    int allowed = base, up_votes = 0;
    int last_allowed = -1;
    bool last_low = false;
    auto last_status = Clock::now();
    XELOGI("AOT: pacer {} - {} compile threads while loading ({} always on), {} in play, "
           "paused over {}% busiest guest CPU{}",
           cvars::ps5_aot_pacer ? "on" : "off (AOT on the base threads, never paused)", all,
           base, cvars::ps5_aot_play_workers, cvars::ps5_aot_pause_load,
           cvars::ps5_aot_pause_lazy ? " (the lazy tier too)" : "");
    for (uint64_t tick = 0;; ++tick) {
      std::this_thread::sleep_for(std::chrono::milliseconds(250));
      // Guest load: the busiest guest CPU over the last ~500 ms (two steps).
      std::memmove(snap[0], snap[1], sizeof(snap[0]) * 2);
      snap_t[0] = snap_t[1];
      snap_t[1] = snap_t[2];
      snap_t[2] = Clock::now();
      for (int c = 0; c < kCpus; ++c) {
        snap[2][c] = xe::xps360_stats::guest_cpu_busy_ticks[c].load(std::memory_order_relaxed);
      }
      const double window_ms =
          std::chrono::duration<double, std::milli>(snap_t[2] - snap_t[0]).count();
      double load = 0;
      bool any = false;
      if (tick >= 2 && window_ms > 1 && tsc_ms > 0) {
        for (int c = 0; c < kCpus; ++c) {
          const uint64_t d = snap[2][c] - snap[0][c];
          any = any || d != 0;
          // XPS360 5b: the AVERAGE guest CPU load, not the busiest: one guest
          // thread pinned near 100% (GTA IV's main thread) left the spare host
          // cores idle and paused AOT forever (console run aot_a, 0 compiled).
          load += double(d) / tsc_ms / window_ms / kCpus;
        }
      }
      const uint32_t frames = xe::xps360_stats::frame.load(std::memory_order_relaxed);
      // XPS360 5e: GPU command thread busy share over the last step. A menu or
      // cutscene has light guest load but a busy GPU thread; all compile
      // threads then crowded it out (Halo 3 first launch: GPU thread 26.8 ms,
      // dips to 21 fps). Over 50% busy, "loading" gets the base threads only.
      static uint64_t gpu_prev_ticks = 0;
      static auto gpu_prev_t = Clock::now();
      const uint64_t gpu_ticks = xe::xps360_stats::cp_exec_ticks.load(std::memory_order_relaxed);
      const auto gpu_t = Clock::now();
      const double gpu_ms = std::chrono::duration<double, std::milli>(gpu_t - gpu_prev_t).count();
      const double gpu_busy =
          gpu_ms > 1 ? double(gpu_ticks - gpu_prev_ticks) /
                           (double(xe::Clock::host_tick_frequency_platform()) / 1000.0) / gpu_ms
                     : 0.0;
      gpu_prev_ticks = gpu_ticks;
      gpu_prev_t = gpu_t;
      Phase phase;
      if (!frames) {
        phase = Phase::kBoot;
      } else if (!any) {
        phase = Phase::kUnknown;
      } else if (load * 100.0 > cvars::ps5_aot_pause_load) {
        phase = Phase::kBusy;
      } else if (load * 100.0 < cvars::ps5_aot_loading_load) {
        phase = Phase::kLoading;
      } else {
        phase = Phase::kPlay;
      }
      int want = base;
      if (cvars::ps5_aot_pacer) {
        switch (phase) {
          case Phase::kBoot:
          case Phase::kLoading: {
            // XPS360 5e: sticky - after the GPU thread was over 50% busy, all
            // threads come back only after 20 steps (5 s) under 30%; without
            // this the budget flapped 2 <-> 10 in Halo 3's menu.
            static int gpu_calm_steps = 1000;
            if (gpu_busy > 0.5) gpu_calm_steps = 0;
            else if (gpu_busy < 0.3) ++gpu_calm_steps;
            want = gpu_calm_steps >= 20 ? all : base;
            break;
          }
          case Phase::kPlay:
          case Phase::kUnknown: want = std::max(0, cvars::ps5_aot_play_workers); break;  // run aot_c: base+2 in play = 49 fps (vs 55)
          case Phase::kBusy: want = 0; break;
        }
        // XPS360 6h cap: in play way 3 gets at most ps5_bg_play_cap threads.
        if (cvars::ps5_bg_play_cap >= 0 && phase != Phase::kBoot &&
            phase != Phase::kLoading) {
          want = std::min(want, cvars::ps5_bg_play_cap);
        }
      }
      // XPS360 5f: the frame-time governor saw the slowest 1% of frames over
      // target in the last 10 s: no extra compile threads. The base threads
      // keep going (AOT pack linking, hot and lazy functions): run gov5f_2
      // held them all (want 0) and 18k functions stayed on the JIT, -3 fps.
      const bool gov_hold =
          xe::xps360_vclock::governor::compile_hold.load(std::memory_order_relaxed) != 0;
      if (cvars::ps5_aot_pacer && gov_hold) want = std::min(want, base);
      // XPS360 bjt: phase + hold for the boot JIT window (two relaxed stores).
      xps360_bg::phase.store(int(phase), std::memory_order_relaxed);
      xps360_bg::gov_hold.store(gov_hold, std::memory_order_relaxed);
      const size_t free_mib = Way3FlexFreeMiB();
      const uint32_t min_free = uint32_t(std::max(cvars::ps5_aot_min_free_mib, 0));
      const bool low = cvars::ps5_aot_pacer && free_mib < min_free;
      if (low) want = std::min(want, base);
      {
        // XPS360 cpn boost: a long first-launch backlog in play gets more
        // (lowest-priority) compile threads while nothing says the frame
        // suffers. The same calm signal lets background-only work run.
        static bool cpn_boosting = false;
        static int cpn_logged = 0;
        int cpn_boost = 0;
        const bool cpn_calm =
            gpu_busy < 0.5 && !gov_hold && !low && phase != Phase::kBusy;
        if (cvars::ps5_cpn_boost && cvars::ps5_aot_pacer && phase != Phase::kBoot &&
            phase != Phase::kLoading) {
          const size_t backlog = Way3CpnBacklog();
          const size_t on_at = size_t(std::max(4, int(cvars::ps5_cpn_boost_backlog)));
          const bool was = cpn_boosting;
          if (backlog > on_at) {
            cpn_boosting = true;
          } else if (backlog < on_at / 4) {
            cpn_boosting = false;
          }
          if (cpn_boosting && cpn_calm) {
            cpn_boost = std::clamp(int(cvars::ps5_cpn_boost_workers), 1, 8);
            want = std::max(want, std::min(all, base + cpn_boost));
          }
          if (was != cpn_boosting && cpn_logged < 200) {
            ++cpn_logged;
            XELOGI("XPS360 cpn: boost {} - {} functions waiting, budget {} -> {} ({}, GPU "
                   "thread {:.0f}% busy{})",
                   cpn_boosting ? "on" : "off", backlog, allowed, want, PhaseName(phase),
                   gpu_busy * 100.0, gov_hold ? ", governor hold" : "");
          }
        }
        Way3CpnPace(cpn_calm, cpn_boost);
      }
      if (cvars::ps5_aot_force_workers > 0) want = std::min(cvars::ps5_aot_force_workers, all);  // 5j test
      // Down at once, up after two steps in a row (no flapping).
      if (want > allowed) {
        if (++up_votes >= 2) {
          allowed = want;
          up_votes = 0;
        }
      } else {
        allowed = want;
        up_votes = 0;
      }
      Way3SetBudget(allowed, cvars::ps5_aot_pacer && cvars::ps5_aot_pause_lazy, min_free);
      if (cvars::ps5_aot_log && !all_logged_ &&
          (allowed != last_allowed || low != last_low)) {
        XELOGI("AOT: budget {} of {} compile threads ({}{}, busiest guest CPU {:.0f}%{})",
               allowed, all, PhaseName(phase), gov_hold ? ", governor hold" : "",
               load * 100.0,
               low ? fmt::format(", flexible memory {} MiB < {}", free_mib, min_free)
                   : std::string());
      }
      last_allowed = allowed;
      last_low = low;

      Way3Stats st;
      Way3GetStats(&st);
      uint64_t queued = 0, done = 0;
      for (int c = 0; c < kClasses; ++c) {
        queued += st.queued[c];
        done += st.done[c];
      }
      {  // XPS360 6h bulk share: in play the JIT bulk gets what way 3 leaves.
        const bool play = cvars::ps5_aot_pacer && cvars::ps5_bg_play_cap >= 0 &&
                          phase != Phase::kBoot && phase != Phase::kLoading;
        const bool w3_busy = queued > done || st.live_waiting > 0;
        const int cap = std::max(0, cvars::ps5_bg_play_cap);
        xps360_bg::bulk_allowed.store(
            !play ? 64 : (w3_busy ? std::max(0, cap - allowed) : cap),
            std::memory_order_relaxed);
      }
      if (!hot_logged_ && st.done[kHot] >= st.queued[kHot]) {
        hot_logged_ = true;
        xps360::timeline::Mark("AOT: all hot functions native");  // XPS360 5y
        XELOGI("AOT: all hot native in {} ms ({} ms after start): {} hot functions; so far "
               "{} linked from the pack, {} compiled, {} already native, {} stay on the JIT",
               MsSince(t0_), MsSince(g_boot), st.queued[kHot], st.loaded, st.compiled,
               st.already, st.failed);
      }
      if (!all_logged_ && done >= queued) {
        all_logged_ = true;
        XELOGI("AOT: done in {:.1f} s: {} functions - {} linked from the pack, {} compiled, "
               "{} already native, {} stay on the JIT; first calls so far: {} native made "
               "ahead, {} from the pack, {} on the JIT; pack +{} functions ({} KiB) this "
               "launch",
               MsSince(t0_) / 1000.0, queued, st.loaded, st.compiled, st.already, st.failed,
               st.def_ready, st.def_cached, st.def_jit, st.pack_written_functions,
               st.pack_written_bytes >> 10);
        if (!manifest_.path.empty() && !manifest_.older_build &&
            WriteWarmMarker(manifest_, g_xex, g_build, uint32_t(total_))) {
          XELOGI("AOT: warm marker written: {}.warm", manifest_.path);
        }
      }
      if (cvars::ps5_aot_log && !all_logged_ &&
          Clock::now() - last_status >= std::chrono::seconds(5)) {
        last_status = Clock::now();
        XELOGI("AOT: {}/{} done (hot {}/{}): {} linked from the pack, {} compiled, {} "
               "already native, {} stay on the JIT ({} import thunks/builtins skipped); "
               "{} parked until their define, {} of them live; {} threads, budget {} ({}, "
               "busiest guest CPU {:.0f}%), lazy queue {}, flexible memory {} MiB{}",
               done, queued, st.done[kHot], st.queued[kHot], st.loaded, st.compiled,
               st.already, st.failed, st.extern_skipped, st.parked, st.published_late,
               st.alive, allowed, PhaseName(phase), load * 100.0, st.live_waiting, free_mib,
               st.pack_refused ? "; pack REFUSED by the self-check" : "");
      }
      // 5d: run aotfix2 hung at boot (frame counter 0 for 10 minutes) and no
      // line said so: the pack had linked an import thunk that called itself,
      // its guest thread overflowed and was halted. Say it once at 30 s.
      if (!frames && !boot_warned_ && MsSince(t0_) > 30000) {
        boot_warned_ = true;
        XELOGW("AOT: no guest frame {} s after the AOT pass started ({} linked from the "
               "pack, {} compiled, {} parked, {} live); look for 'Fiber stack overflow' / "
               "'Halting fiber' above: a halted guest thread = no frames. Turn "
               "ps5_manifest_precompile and ps5_way3_cache off to compare",
               MsSince(t0_) / 1000, st.loaded, st.compiled, st.parked, st.published_late);
      }
    }
  }

  Clock::time_point t0_;
  LoadedManifest manifest_;
  size_t hot_total_ = 0, total_ = 0;
  bool hot_logged_ = false, all_logged_ = false;
  bool boot_warned_ = false;  // 5d
};
Pass* g_pass = nullptr;
}  // namespace

namespace xps360_aot {
void SetProcessor(xe::cpu::Processor* processor) { g_processor.store(processor); }

// XPS360 6c: see xps360_aot.h.
bool Aot6cReady() { return g_6c_ready.load(std::memory_order_acquire); }
std::vector<uint32_t> Aot6cOrder() {
  std::lock_guard<std::mutex> lock(g_6c_lock);
  return g_6c_order;
}

bool StageTwoWanted() {
  return (cvars::ps5_manifest_precompile || cvars::ps5_way3_cache) && Way3Running();
}

// XPS360 5y: remembered identities, one line per file key:
// "<key>\t<title>\t<xex hash>\t<build>" (hex). Written after the full hash.
namespace {
bool LookupIdentity(const std::string& key, uint32_t* title, uint64_t* xex,
                    uint64_t* build) {
  std::ifstream in(kIdentityFile);
  std::string line;
  while (std::getline(in, line)) {
    const size_t tab = line.find('\t');
    if (tab != key.size() || line.compare(0, tab, key) != 0) continue;
    unsigned long long t = 0, x = 0, b = 0;
    if (std::sscanf(line.c_str() + tab + 1, "%llx\t%llx\t%llx", &t, &x, &b) == 3 &&
        x && b) {
      *title = uint32_t(t);
      *xex = x;
      *build = b;
      return true;
    }
  }
  return false;
}
void StoreIdentity(const std::string& key, uint32_t title, uint64_t xex,
                   uint64_t build) {
  if (key.empty()) return;
  std::string out;
  {
    std::ifstream in(kIdentityFile);
    std::string line;
    int kept = 0;
    while (std::getline(in, line) && kept < 200) {
      const size_t tab = line.find('\t');
      if (tab == std::string::npos) continue;
      if (tab == key.size() && line.compare(0, tab, key) == 0) continue;
      out += line + "\n";
      ++kept;
    }
  }
  if (xex) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "\t%08X\t%016llX\t%016llX\n", title,
                  (unsigned long long)xex, (unsigned long long)build);
    out += key + buf;
  }
  const std::string tmp = std::string(kIdentityFile) + ".tmp";
  if (FILE* f = std::fopen(tmp.c_str(), "wb")) {
    const bool ok = std::fwrite(out.data(), 1, out.size(), f) == out.size();
    std::fclose(f);
    if (ok) std::rename(tmp.c_str(), kIdentityFile);
  }
}
}  // namespace

bool StartEarly(const std::string& key) {
  if (!cvars::ps5_early_pack || key.empty() || !StageTwoWanted()) return false;
  uint32_t title = 0;
  uint64_t xex = 0, build = 0;
  const bool found = LookupIdentity(key, &title, &xex, &build);
  {
    std::lock_guard<std::mutex> lock(g_lock);
    g_id_key = key;
  }
  if (!found) {
    XELOGI("AOT 5y: no remembered identity for {} (first launch of this file); the "
           "pack opens after the full XEX hash",
           key);
    return false;
  }
  if (build != ManifestBuildId()) {
    XELOGI("AOT 5y: remembered identity of {} is for another build; not used", key);
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(g_lock);
    if (g_known || g_pass_started) return false;
    g_etitle = title;
    g_exex = xex;
    g_ebuild = build;
    g_early = true;
    g_pass_started = true;
  }
  g_pass = new Pass();
  xe::threading::Thread::CreationParameters params;
  params.stack_size = 1024 * 1024;
  g_thread = xe::threading::Thread::Create(params, [] { g_pass->Main(); });
  if (!g_thread) {
    {
      // Back to the normal path: GameKnown starts the pass later.
      std::lock_guard<std::mutex> lock(g_lock);
      g_early = false;
      g_pass_started = false;
    }
    XELOGW("AOT 5y: the early AOT thread could not start; the pack opens later");
    return false;
  }
  g_thread->set_name("XPS360 AOT");
  g_cv.notify_all();
  XELOGI("AOT 5y: {} remembered as title {:08X}, XEX {:016X}: the pack opens now",
         key, title, xex);
  return true;
}

void GameKnown(uint32_t title_id, uint64_t xex_hash, uint64_t build_id) {
  bool pass_running = false;
  std::string key;
  bool early = false, early_match = false;
  {
    std::lock_guard<std::mutex> lock(g_lock);
    if (g_known) return;
    g_title = title_id;
    g_xex = xex_hash;
    g_build = build_id;
    g_known = true;
    pass_running = g_pass_started;
    g_pass_started = true;
    key = g_id_key;
    early = g_early;
    early_match = early && g_exex == xex_hash && g_ebuild == build_id &&
                  g_etitle == title_id;
  }
  // XPS360 5y: remember this file's identity (or forget it on a difference).
  if (!key.empty() && !early_match) {
    StoreIdentity(key, title_id, early ? 0 : xex_hash, build_id);
  }
  if (pass_running) {
    g_cv.notify_all();  // the early pass checks the identity and goes on
    return;
  }
  if (!xex_hash || !StageTwoWanted()) {
    Way3CacheDecided();
    return;
  }
  g_pass = new Pass();
  xe::threading::Thread::CreationParameters params;
  params.stack_size = 1024 * 1024;
  g_thread = xe::threading::Thread::Create(params, [] { g_pass->Main(); });
  if (g_thread) {
    g_thread->set_name("XPS360 AOT");
    g_cv.notify_all();
  } else {
    Way3CacheDecided();
    XELOGW("AOT: the AOT thread could not start; the lazy tier only");
  }
}

std::atomic<int> g_cpn_share10{-1};  // XPS360 cpn meter
int CpnLastShare10() { return g_cpn_share10.load(std::memory_order_relaxed); }

int CheckGuestCode(uint32_t address, uint32_t size, uint64_t hash) {
  xe::cpu::Processor* p = g_processor.load();
  if (!p || (address & 3)) return -1;
  thread_local xe::cpu::Module* last = nullptr;
  if (!last || !last->ContainsAddress(address)) {
    last = p->LookupModule(address);
    if (!last || p->IsDynamicCode(last)) {
      last = nullptr;
      return -1;
    }
  }
  if (!size || !hash) return 2;
  if (!last->ContainsAddress(address + size - 4)) return -1;
  const uint8_t* code = p->memory()->TranslateVirtual<const uint8_t*>(address);
  return XXH3_64bits(code, size) == hash ? 1 : 0;
}

void NoteNativeShare(uint64_t all, uint64_t guest, uint64_t native,
                     const char* busiest_name, uint64_t busiest_all,
                     uint64_t busiest_guest, uint64_t busiest_native) {
  if (all && guest) {  // XPS360 cpn meter
    g_cpn_share10.store(int(1000.0 * double(native) / double(guest) + 0.5),
                        std::memory_order_relaxed);
  }
  if (!cvars::ps5_aot_log || !all || !Way3Running()) return;
  XELOGI("AOT: native share (guest CPUs, 5 s): {:.0f}% of guest code time runs native "
         "({:.0f}% native + {:.0f}% JIT of all samples); busiest '{}': guest code {:.0f}% "
         "of its samples, {:.0f}% of that native",
         guest ? 100.0 * native / guest : 0.0, 100.0 * native / all,
         100.0 * (guest - native) / all, busiest_name ? busiest_name : "?",
         busiest_all ? 100.0 * busiest_guest / busiest_all : 0.0,
         busiest_guest ? 100.0 * busiest_native / busiest_guest : 0.0);
}
}  // namespace xps360_aot
