/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * 5r. Prepare on add (QUEUE "User feature: prepare on add").                 *
 *                                                                            *
 * The "XPS360 Prepare" thread of the launcher process:                       *
 *  1. picks the first listed game whose pack is not ready for this build    *
 *     (/data/xps360/launcher/prepared.txt: exe, size, mtime, build key) and *
 *     whose file has not changed for 10 s (an upload in progress waits);    *
 *  2. loads its XEX the way the game's own launch does (Emulator::Setup     *
 *     without GPU/audio/input, the disc or folder mounted as GAME:, the     *
 *     module loaded, title update and patches applied) - the guest never    *
 *     runs, no thread of it is created;                                      *
 *  3. finds the functions statically (XexModule::Xps360DiscoverFunctions:  *
 *     Edge's pre-analysis + static initializers + code pointers in data),  *
 *     plus the newest manifest's functions when one exists (code-hash      *
 *     checked); import thunks and builtins are never compiled (5d);        *
 *  4. compiles them with way 3 in prepare-only mode (same key, same 5d      *
 *     self-check, same pack v3) on the free cores and writes them into the *
 *     game's pack (/data/xps360/w3cache/v3/<XEX>/<BUILD>-<KEY>.w3pack, the *
 *     XEX hash the game's manifest thread computes);                        *
 *  5. marks the game ready. One game per process (the emulator's memory is  *
 *     one game's): if another waits, the launcher restarts itself when the *
 *     pad has been idle for a while.                                        *
 * A crash while preparing counts as a try (prepare_try.txt); after two the  *
 * game shows "Not prepared" and is skipped (the game still plays and       *
 * compiles lazily). Play interrupts cleanly (Interrupt): not a try.         *
 ******************************************************************************
 */

#include "xenia/app_ps5/xps360_prepare.h"

#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "third_party/fmt/include/fmt/format.h"
#include "xenia/app_ps5/xps360_aot.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/cpu/processor.h"
#include "xenia/cpu/xex_module.h"
#include "xenia/emulator.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/user_module.h"
#include "xenia/vfs/devices/xcontent_container_device.h"  // XPS360 ui8

DEFINE_bool(ps5_prepare_on_add, true,
            "XPS360 5r: while the launcher is open, compile each game's native "
            "code (way 3) into its pack in the background, so its first launch "
            "already runs native code.",
            "CPU");
DEFINE_int32(ps5_prepare_workers, 0,
             "XPS360 5r: compile threads for the launcher's prepare pass (0 = "
             "auto: logical CPUs - 2, 2..12; fewer when memory is short).",
             "CPU");

DECLARE_bool(ps5_way3);
DECLARE_bool(ps5_way3_cache);
DECLARE_int32(ps5_way3_cache_max_mib);
DECLARE_int32(ps5_aot_min_free_mib);

void XPS360StartWay3Tier(xe::cpu::Processor* processor, int workers,
                         const std::string& cache_dir, bool no_jit);
extern "C" int32_t sceKernelAvailableFlexibleMemorySize(size_t* available);
extern "C" void __real_pthread_set_name_np(pthread_t thread, const char* name);

namespace xps360::prepare {
namespace {

constexpr const char* kRoot = "/data/xps360";
constexpr const char* kDoneFile = "/data/xps360/launcher/prepared.txt";
constexpr const char* kTryFile = "/data/xps360/launcher/prepare_try.txt";
constexpr int kMaxTries = 2;

size_t FreeMiB() {
  size_t available = 0;
  sceKernelAvailableFlexibleMemorySize(&available);
  return available >> 20;
}

// exe \t size \t mtime \t key \t value (status / try count) \t extra
struct Row {
  uint64_t size = 0;
  int64_t mtime = 0;
  std::string key, value, extra;
  std::string pack;  // prepared.txt: the pack file (ready only while it exists)
};
std::map<std::string, Row> ReadRows(const char* path) {
  std::map<std::string, Row> rows;
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    std::vector<std::string> cols;
    size_t start = 0;
    for (;;) {
      const size_t tab = line.find('\t', start);
      cols.push_back(line.substr(start, tab - start));
      if (tab == std::string::npos) break;
      start = tab + 1;
    }
    if (cols.size() < 5) continue;
    Row r;
    r.size = std::strtoull(cols[1].c_str(), nullptr, 10);
    r.mtime = std::strtoll(cols[2].c_str(), nullptr, 10);
    r.key = cols[3];
    r.value = cols[4];
    if (cols.size() > 5) r.extra = cols[5];
    if (cols.size() > 6) r.pack = cols[6];
    rows[cols[0]] = r;
  }
  return rows;
}
void WriteRows(const char* path, const std::map<std::string, Row>& rows) {
  std::string text;
  for (const auto& [exe, r] : rows) {
    text += fmt::format("{}\t{}\t{}\t{}\t{}\t{}\t{}\n", exe, r.size, r.mtime, r.key,
                        r.value, r.extra, r.pack);
  }
  const std::string tmp = std::string(path) + ".tmp";
  if (FILE* f = std::fopen(tmp.c_str(), "wb")) {
    std::fwrite(text.data(), 1, text.size(), f);
    std::fclose(f);
    std::rename(tmp.c_str(), path);
  }
}

bool StatExe(const std::string& path, uint64_t& size, int64_t& mtime) {
  struct stat st {};
  if (stat(path.c_str(), &st) != 0) return false;
  size = uint64_t(st.st_size);
  mtime = int64_t(st.st_mtime);
  return true;
}

// Everything the UI and the thread share.
std::mutex g_lock;
std::vector<Entry> g_games;                 // the launcher's list
std::map<std::string, int64_t> g_seen;      // exe|size|mtime -> first seen (ms)
std::map<std::string, Row> g_done;          // prepared.txt
std::string g_key;                          // this build's pack key text
std::string g_focus;                        // the launcher's chosen game (key)
std::string g_active;                       // exe being prepared now
int g_active_percent = 0;
std::atomic<bool> g_started{false}, g_interrupt{false}, g_want_restart{false};
std::atomic<bool> g_this_process_done{false};

int64_t NowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
std::string SeenKey(const Entry& e) {
  return fmt::format("{}|{}|{}", e.exe_path, e.size, e.mtime);
}
bool IsReady(const Entry& e) {  // g_lock held
  auto it = g_done.find(e.exe_path);
  return it != g_done.end() && it->second.size == e.size &&
         it->second.mtime == e.mtime && it->second.key == g_key &&
         it->second.value == "ready";
}
bool IsFailed(const Entry& e) {  // g_lock held
  auto it = g_done.find(e.exe_path);
  return it != g_done.end() && it->second.size == e.size &&
         it->second.mtime == e.mtime && it->second.key == g_key &&
         it->second.value == "failed";
}

void MarkDone(const Entry& e, const char* status, const std::string& extra,
              const std::string& pack = std::string()) {
  std::lock_guard<std::mutex> lock(g_lock);
  Row r;
  r.size = e.size;
  r.mtime = e.mtime;
  r.key = g_key;
  r.value = status;
  r.extra = extra;
  r.pack = pack;
  g_done[e.exe_path] = r;
  WriteRows(kDoneFile, g_done);
}
// prepare_try.txt: starts of the pass for this exe + build that did not end
// (a crash). Play / restart clear it.
// |packed|: the pack's function count when that try opened it (a try that
// ended with the pack 500+ functions further on was a close of the app, not
// a crash loop: a crash loop dies at the same place every time).
int ReadTries(const Entry& e, uint64_t* packed = nullptr) {
  auto rows = ReadRows(kTryFile);
  auto it = rows.find(e.exe_path);
  if (it == rows.end() || it->second.size != e.size || it->second.mtime != e.mtime ||
      it->second.key != g_key) {
    return 0;
  }
  if (packed) *packed = std::strtoull(it->second.extra.c_str(), nullptr, 10);
  return std::atoi(it->second.value.c_str());
}
void WriteTries(const Entry& e, int tries, uint64_t packed = 0) {
  auto rows = ReadRows(kTryFile);
  if (tries <= 0) {
    rows.erase(e.exe_path);
  } else {
    Row r;
    r.size = e.size;
    r.mtime = e.mtime;
    r.key = g_key;
    r.value = std::to_string(tries);
    r.extra = std::to_string(packed);
    rows[e.exe_path] = r;
  }
  WriteRows(kTryFile, rows);
}
Entry g_active_entry;  // the thread's (for Interrupt)

// The next game to prepare: listed, not ready / failed for this build, file
// unchanged for 10 s. |others| = how many more wait after it.
bool Pick(Entry& out, int& others) {
  std::lock_guard<std::mutex> lock(g_lock);
  // A ready game whose pack is gone (deleted, another build's cleanup) is
  // prepared again.
  for (auto it = g_done.begin(); it != g_done.end();) {
    if (it->second.value == "ready" &&
        (it->second.pack.empty() || access(it->second.pack.c_str(), F_OK) != 0)) {
      XELOGI("PREPARE: {} - its pack {} is gone; prepared again", it->first,
             it->second.pack);
      it = g_done.erase(it);
      WriteRows(kDoneFile, g_done);
    } else {
      ++it;
    }
  }
  others = 0;
  bool found = false;
  const int64_t now = NowMs();
  // The chosen game first (the one the user looks at), then list order.
  std::vector<Entry> order;
  for (const Entry& e : g_games) {
    if (e.key == g_focus) order.insert(order.begin(), e);
    else order.push_back(e);
  }
  for (const Entry& e : order) {
    if (IsReady(e) || IsFailed(e) || e.exe_path.empty()) continue;
    auto seen = g_seen.find(SeenKey(e));
    const bool stable = seen != g_seen.end() && now - seen->second >= 10000;
    if (!found && stable) {
      out = e;
      found = true;
    } else {
      ++others;
    }
  }
  return found;
}

void Publish(int percent) {
  std::lock_guard<std::mutex> lock(g_lock);
  g_active_percent = percent;
}

// One game, in this process. Returns true when it ran to the end.
bool PrepareGame(const Entry& e) {
  const auto t0 = std::chrono::steady_clock::now();
  auto secs = [&] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };
  uint64_t packed_before = 0;
  int tries = ReadTries(e, &packed_before);
  if (tries > kMaxTries) {
    // Never got as far as the pack (a crash while loading the game).
    XELOGW("PREPARE: {} - {} earlier tries ended before the pack opened (crash?); "
           "skipped, the game compiles lazily when played",
           e.key, tries);
    MarkDone(e, "failed", fmt::format("{} tries", tries));
    WriteTries(e, 0);
    return false;
  }
  WriteTries(e, tries + 1, packed_before);
  {
    std::lock_guard<std::mutex> lock(g_lock);
    g_active = e.exe_path;
    g_active_percent = 0;
    g_active_entry = e;
  }
  XELOGI("PREPARE: {} ({}) - start (try {}), flexible memory {} MiB", e.key, e.exe_path,
         tries + 1, FreeMiB());
  xe::FlushLog();

  // 2. The emulator, without GPU/audio/input (never torn down: the process
  // restarts for the next game).
  auto* emulator = new xe::Emulator("", kRoot, std::string(kRoot) + "/content",
                                    std::string(kRoot) + "/cache");
  xe::X_STATUS result = emulator->Setup(nullptr, nullptr, true, nullptr, nullptr, nullptr);
  XELOGI("PREPARE: Emulator::Setup -> {:08X}, flexible memory {} MiB", result, FreeMiB());
  if (XFAILED(result)) {
    MarkDone(e, "failed", "setup");
    WriteTries(e, 0);
    return false;
  }
  XPS360StartWay3Tier(emulator->processor(), 2, std::string(kRoot) + "/w3cache", false);
  if (!xps360_aot::Way3Running()) {
    XELOGE("PREPARE: way 3 did not start");
    MarkDone(e, "failed", "way3");
    WriteTries(e, 0);
    return false;
  }
  xps360_aot::Way3SetPrepareOnly(true);
  xps360_aot::SetProcessor(emulator->processor());
  emulator->MountStandardDrives();
  std::string lower = e.exe_path;
  for (char& c : lower) c = char(std::tolower(uint8_t(c)));
  // XPS360 zar: a .zar (ZArchive) disc mounts as Cdrom0 like an .iso (Edge's
  // MountPath picks the ZArchive device by the file's footer).
  const bool iso = lower.size() > 4 && (lower.compare(lower.size() - 4, 4, ".iso") == 0 ||
                                        lower.compare(lower.size() - 4, 4, ".zar") == 0);
  // XPS360 ui8: a game package (Games on Demand / Arcade, any drive) mounts
  // as Package_0 like Edge's own launch; its executable is default.xex.
  const bool package =
      !iso && xe::vfs::XContentContainerDevice::IsContainerFile(e.exe_path);
  result = emulator->MountPath(e.exe_path, iso ? "\\Device\\Cdrom0" : "\\Device\\Package_0");
  if (XFAILED(result)) {
    XELOGE("PREPARE: {} could not be mounted ({:08X})", e.exe_path, result);
    MarkDone(e, "failed", "mount");
    WriteTries(e, 0);
    return false;
  }
  const std::string module_path =
      iso || package ? std::string("GAME:\\default.xex")
          : "GAME:\\" + e.exe_path.substr(e.exe_path.find_last_of('/') + 1);
  auto* kernel = emulator->kernel_state();
  auto module = kernel->LoadUserModule(module_path, false);
  if (!module || !module->xex_module()) {
    XELOGE("PREPARE: {} did not load", module_path);
    MarkDone(e, "failed", "load");
    WriteTries(e, 0);
    return false;
  }
  kernel->ApplyTitleUpdate(module);
  if (XFAILED(kernel->FinishLoadingUserModule(module, false))) {
    XELOGE("PREPARE: {} did not finish loading", module_path);
    MarkDone(e, "failed", "load");
    WriteTries(e, 0);
    return false;
  }
  const double load_s = secs();

  // The pack: the same identity the game's launch computes.
  const uint32_t title = module->title_id();
  uint64_t xex_size = 0, xex = 0;
  const bool hashed = xps360_aot::XexIdentity(emulator->file_system(), module->path(), title,
                                              &xex_size, &xex);
  const uint64_t build = xps360_aot::ManifestBuildId();
  std::string line;
  const uint32_t max_mib = uint32_t(std::max(cvars::ps5_way3_cache_max_mib, 64));
  if (!xps360_aot::Way3OpenCache(xex, build, max_mib, max_mib, &line)) {
    XELOGE("PREPARE: {}", line);
    MarkDone(e, "failed", "pack");
    WriteTries(e, 0);
    return false;
  }
  XELOGI("PREPARE: {} title {:08X}, xex {} ({} bytes, hash {:016X} from the {}); {}",
         e.key, title, module->path(), xex_size, xex, hashed ? "file" : "path", line);
  {
    // Crash guard: earlier tries that did not end. A try that moved the pack
    // on (the app was closed / restarted) does not count.
    xps360_aot::Way3Stats st0;
    xps360_aot::Way3GetStats(&st0);
    if (tries && st0.pack_functions >= packed_before + 500) tries = 0;
    if (tries >= kMaxTries) {
      XELOGW("PREPARE: {} - {} earlier tries ended without progress (crash?); skipped, "
             "the game compiles lazily when played",
             e.key, tries);
      MarkDone(e, "failed", fmt::format("{} tries", tries));
      WriteTries(e, 0);
      return false;
    }
    WriteTries(e, tries + 1, st0.pack_functions);
  }

  // 3. The functions.
  std::string summary;
  const std::vector<uint32_t> found = module->xex_module()->Xps360DiscoverFunctions(&summary);
  std::vector<xps360_aot::Item> items;
  std::unordered_set<uint32_t> named;
  size_t from_manifest = 0;
  xps360_aot::LoadedManifest manifest;
  if (xps360_aot::LoadNewestManifest(title, xex, build, &manifest)) {
    for (const auto& f : manifest.funcs) {
      const int check = xps360_aot::CheckGuestCode(f.address, f.size, f.hash);
      if (check == 0 || check < 0) continue;
      xps360_aot::Item it;
      it.address = f.address;
      it.end = f.size >= 4 ? f.address + f.size - 4 : 0;
      it.klass = (f.flags & xps360_aot::kFuncHot) ? xps360_aot::kHot : xps360_aot::kCompile;
      if (named.insert(f.address).second) {
        items.push_back(it);
        ++from_manifest;
      }
    }
  }
  size_t static_only = 0;
  for (uint32_t address : found) {
    if (!named.insert(address).second) continue;
    xps360_aot::Item it;
    it.address = address;
    it.klass = xps360_aot::kCompile;
    items.push_back(it);
    ++static_only;
  }
  size_t in_pack = 0;
  for (const auto& it : items) in_pack += xps360_aot::Way3CacheHas(it.address) ? 1 : 0;
  XELOGI("PREPARE: discovery {}; manifest {} ({} functions used); queued {} ({} in the "
         "pack already), {:.1f} s to load the XEX, flexible memory {} MiB",
         summary, manifest.path.empty() ? "none" : manifest.path, from_manifest, items.size(),
         in_pack, load_s, FreeMiB());
  xe::FlushLog();

  // 4. Compile on the free cores.
  int workers = cvars::ps5_prepare_workers;
  if (workers <= 0) {
    workers = std::clamp(int(std::thread::hardware_concurrency()) - 2, 2, 12);
  }
  const uint32_t min_free = uint32_t(std::max(cvars::ps5_aot_min_free_mib, 0));
  xps360_aot::Way3QueueAot(items);
  xps360_aot::Way3SetBudget(workers, false, min_free);
  const uint64_t total = items.size();
  auto last_log = std::chrono::steady_clock::now();
  bool interrupted = false;
  for (int tick = 0;; ++tick) {
    usleep(250000);
    xps360_aot::Way3Stats st;
    xps360_aot::Way3GetStats(&st);
    uint64_t done = 0;
    for (int c = 0; c < xps360_aot::kClasses; ++c) done += st.done[c];
    Publish(total ? int(std::min<uint64_t>(99, done * 100 / total)) : 99);
    if (g_interrupt.load()) {
      interrupted = true;
      break;
    }
    if (tick % 8 == 0) xps360_aot::Way3SetBudget(workers, false, min_free);
    if (std::chrono::steady_clock::now() - last_log >= std::chrono::seconds(10)) {
      last_log = std::chrono::steady_clock::now();
      XELOGI("PREPARE: {} {}/{} ({} compiled, {} in the pack, {} stay on the JIT, {} import "
             "thunks/builtins skipped), {} threads, pack +{} functions ({} KiB), {:.0f} s, "
             "flexible memory {} MiB",
             e.key, done, total, st.compiled, xps360_aot::Way3PreparePackFunctions(),
             st.failed, st.extern_skipped, st.alive, st.pack_written_functions,
             st.pack_written_bytes >> 10, secs(), FreeMiB());
      xe::FlushLog();
    }
    if (done >= total) break;
  }
  if (interrupted) return false;  // Interrupt() flushes and clears the try
  bool closed = false;
  const bool flushed = xps360_aot::Way3FlushPack(60000, &closed);
  xps360_aot::Way3Stats st;
  xps360_aot::Way3GetStats(&st);
  uint64_t now_size = 0;
  int64_t now_mtime = 0;
  if (!StatExe(e.exe_path, now_size, now_mtime) || now_size != e.size ||
      now_mtime != e.mtime) {
    XELOGW("PREPARE: {} changed while it was prepared; it is prepared again", e.key);
    WriteTries(e, 0);
    return false;
  }
  const std::string extra = fmt::format(
      "{} functions, {} compiled, {} on the JIT, {:.0f} s", st.pack_functions +
      st.pack_written_functions, st.compiled, st.failed, secs());
  MarkDone(e, "ready", extra,
           fmt::format("{}/w3cache/v3/{:016X}/{:016X}-{}.w3pack", kRoot, xex, build,
                       xps360_aot::Way3PackKeyText()));
  WriteTries(e, 0);
  XELOGI("PREPARE: {} READY in {:.1f} s: {} queued - {} compiled, {} were in the pack, {} "
         "stay on the JIT ({} import thunks/builtins skipped); pack {} + {} functions "
         "({} KiB written){}{}; flexible memory {} MiB",
         e.key, secs(), total, st.compiled, xps360_aot::Way3PreparePackFunctions(),
         st.failed, st.extern_skipped, st.pack_functions, st.pack_written_functions,
         st.pack_written_bytes >> 10, flushed ? "" : ", NOT all flushed",
         closed ? ", pack closed (cap)" : "", FreeMiB());
  xe::FlushLog();
  return true;
}

void* Main(void*) {
  __real_pthread_set_name_np(pthread_self(), "XPS360 Prepare");
  sleep(3);  // the launcher on screen and its titles read first
  for (;;) {
    Entry e;
    int others = 0;
    if (g_interrupt.load()) return nullptr;
    if (!Pick(e, others)) {
      sleep(1);
      continue;
    }
    if (g_this_process_done.load()) {
      // One game per process: the next one after a restart.
      g_want_restart.store(true);
      sleep(1);
      continue;
    }
    g_this_process_done.store(true);
    const bool ok = PrepareGame(e);
    {
      std::lock_guard<std::mutex> lock(g_lock);
      g_active.clear();
    }
    XELOGI("PREPARE: {} {}", e.key, ok ? "done" : "ended");
    xe::FlushLog();
  }
}

}  // namespace

void SetGames(const std::vector<Entry>& games) {
  std::lock_guard<std::mutex> lock(g_lock);
  g_games = games;
  const int64_t now = NowMs();
  for (const Entry& e : games) g_seen.emplace(SeenKey(e), now);
}

void SetFocus(const std::string& key) {
  std::lock_guard<std::mutex> lock(g_lock);
  g_focus = key;
}

// XPS360 bg: Game Options > Clear cache.
void Forget(const std::string& exe_path) {
  std::lock_guard<std::mutex> lock(g_lock);
  if (g_started.load()) {
    if (g_done.erase(exe_path)) WriteRows(kDoneFile, g_done);
  } else {
    auto rows = ReadRows(kDoneFile);
    if (rows.erase(exe_path)) WriteRows(kDoneFile, rows);
  }
  auto tries = ReadRows(kTryFile);
  if (tries.erase(exe_path)) WriteRows(kTryFile, tries);
  XELOGI("PREPARE: {} - caches cleared, not prepared any more", exe_path);
}

Status Get(const std::string& exe_path) {
  Status s;
  if (!cvars::ps5_prepare_on_add || !g_started.load()) return s;
  std::lock_guard<std::mutex> lock(g_lock);
  if (exe_path == g_active) {
    s.state = State::kPreparing;
    s.percent = g_active_percent;
    return s;
  }
  for (const Entry& e : g_games) {
    if (e.exe_path != exe_path) continue;
    s.state = IsReady(e) ? State::kReady : IsFailed(e) ? State::kFailed : State::kWaiting;
    break;
  }
  return s;
}

void Start() {
  if (!cvars::ps5_prepare_on_add || !cvars::ps5_way3 || !cvars::ps5_way3_cache) {
    XELOGI("PREPARE: off (ps5_prepare_on_add {}, ps5_way3 {}, ps5_way3_cache {})",
           cvars::ps5_prepare_on_add, cvars::ps5_way3, cvars::ps5_way3_cache);
    return;
  }
  if (g_started.exchange(true)) return;
  {
    std::lock_guard<std::mutex> lock(g_lock);
    g_key = fmt::format("{:016X}-{}", xps360_aot::ManifestBuildId(),
                        xps360_aot::Way3PackKeyText());
    g_done = ReadRows(kDoneFile);
  }
  XELOGI("PREPARE: on - games are prepared while the launcher is open (build key {})",
         g_key);
  pthread_attr_t attr;
  pthread_attr_init(&attr);
  pthread_attr_setstacksize(&attr, 1u << 20);
  pthread_t t;
  if (pthread_create(&t, &attr, &Main, nullptr) == 0) pthread_detach(t);
  pthread_attr_destroy(&attr);
}

void Interrupt() {
  if (!g_started.load()) return;
  g_interrupt.store(true);
  Entry e;
  bool active = false;
  {
    std::lock_guard<std::mutex> lock(g_lock);
    active = !g_active.empty();
    e = g_active_entry;
  }
  if (!active) return;
  bool closed = false;
  const bool flushed = xps360_aot::Way3FlushPack(800, &closed);
  WriteTries(e, 0);
  XELOGI("PREPARE: {} interrupted by Play ({}); the rest compiles in the game as before",
         e.key, flushed ? "compiled records on disk" : "some records not flushed");
  xe::FlushLog();
}

bool WantsRestart() { return g_want_restart.load() && !g_interrupt.load(); }

}  // namespace xps360::prepare
