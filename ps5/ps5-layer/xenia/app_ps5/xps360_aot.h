/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * 5b. Manifest stage 2 + lazy AOT (master queue items 5 and 6, playbook P4, *
 * upgrade menu S1). The calls between the three parts:                       *
 *  - xps360_manifest.cc: the game's identity (XEX hash, build id) and the    *
 *    newest manifest for it (this build's, else the newest older build's);  *
 *  - xps360_precompile.cc: the AOT thread - opens the way-3 cache, queues   *
 *    the manifest's functions (hot first), and paces the compile threads    *
 *    by the guest's load; its log lines start with "AOT:";                  *
 *  - way3_ps5.cc: the way-3 tier - the compile threads, the queues, and the *
 *    persistent native-code cache (one .w3pack per XEX + build + LLVM key). *
 * Cold paths only: nothing here runs on a guest or GPU frame path.          *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XPS360_AOT_H_
#define XENIA_APP_PS5_XPS360_AOT_H_

#include <cstdint>
#include <string>
#include <vector>

namespace xe {
namespace cpu {
class Processor;
}  // namespace cpu
namespace vfs {
class VirtualFileSystem;  // 5r
}  // namespace vfs
}  // namespace xe

namespace xps360_aot {

// --- Manifest side (app_ps5/xps360_manifest.cc) ------------------------------
struct ManifestFunc {
  uint32_t address = 0;
  uint32_t size = 0;   // end - address + 4 (end = last instruction), 0 = unknown
  uint64_t hash = 0;   // XXH3-64 of the guest code [address, address + size)
  uint32_t calls = 0;  // hotness score (defines + profiler samples)
  uint16_t flags = 0;  // FORMAT 3.1: bit0 EXECUTED, bit1 HOT
};
constexpr uint16_t kFuncHot = 2;

struct LoadedManifest {
  std::string path;
  uint64_t build_id = 0;      // the build the file was recorded with
  bool older_build = false;   // true: this build's folder had none (or a bad one)
  uint32_t header_crc = 0;
  uint64_t file_size = 0;
  uint32_t shaders = 0, pipelines = 0, textures = 0;
  std::vector<ManifestFunc> funcs;
  std::string note;  // why a candidate was passed over (for the log)
};

// The newest valid manifest for this XEX: <dir>/<TITLE>/<build_id>/<XEX>.xman,
// else the newest (file time) <dir>/<TITLE>/<other build>/<XEX>.xman.
bool LoadNewestManifest(uint32_t title_id, uint64_t xex_hash, uint64_t build_id,
                        LoadedManifest* out);
// FORMAT 7 marker next to the manifest: written once every function of it
// was attempted; found = same manifest bytes (crc + size) and same build.
bool WarmMarkerFound(const LoadedManifest& m, uint64_t xex_hash, uint64_t build_id);
bool WriteWarmMarker(const LoadedManifest& m, uint64_t xex_hash, uint64_t build_id,
                     uint32_t functions);

// --- AOT side (app_ps5/xps360_precompile.cc) ---------------------------------
void SetProcessor(xe::cpu::Processor* processor);
// XPS360 6c: true once the AOT pass decided the pack (opened, off, or no pass)
// and built its list; the manifest's functions in its order (hot first, by
// calls), empty without a manifest. For the JIT bulk (kernel/xps360_6c.inc).
bool Aot6cReady();
std::vector<uint32_t> Aot6cOrder();
// True when stage 2 wants the game's identity (precompile or cache on).
bool StageTwoWanted();
// The manifest thread calls this once the XEX is hashed.
void GameKnown(uint32_t title_id, uint64_t xex_hash, uint64_t build_id);
// XPS360 5y: the pack opens before the full XEX hash, from the identity the
// last launch of the same file left (key = path + size + mtime); GameKnown
// still checks it. False = no remembered identity (the normal path).
bool StartEarly(const std::string& key);
// The guest code at [address, address + size) against a recorded XXH3:
// 1 = same, 0 = changed, 2 = nothing to check (size or hash 0),
// -1 = no loaded module holds it (not checkable now).
int CheckGuestCode(uint32_t address, uint32_t size, uint64_t hash);
// Profiler (every report): samples on the guest CPUs - all, in guest code
// (JIT + native), native; and the busiest guest CPU's.
void NoteNativeShare(uint64_t all, uint64_t guest, uint64_t native,
                     const char* busiest_name, uint64_t busiest_all,
                     uint64_t busiest_guest, uint64_t busiest_native);

// --- Way-3 side (app_ps5/way3_ps5.cc) ----------------------------------------
bool Way3Running();
// Opens (or makes) the pack for this XEX + build, reads its index, starts its
// writer; then lets the compile threads start (see Way3CacheDecided).
bool Way3OpenCache(uint64_t xex_hash, uint64_t build_id, uint32_t write_cap_mib,
                   uint32_t max_mib, std::string* line);
// The cache question is answered (opened, failed or off): compile threads
// that waited for it (so a cached function is loaded, not compiled) go.
void Way3CacheDecided();
// address -> end (last instruction) + XXH3 of the guest code, of every
// function in the pack.
struct CacheFunc {
  uint32_t address = 0;
  uint32_t end = 0;
  uint64_t hash = 0;
};
void Way3CacheFunctions(std::vector<CacheFunc>* out);
bool Way3CacheHas(uint32_t address);

enum ItemClass : uint8_t { kHot = 0, kCached = 1, kCompile = 2, kClasses = 3 };
struct Item {
  uint32_t address = 0;
  uint32_t end = 0;  // 0 = the front end finds it
  uint8_t klass = kCompile;
};
void Way3QueueAot(const std::vector<Item>& items);
// |allowed| compile threads (by index; the first ps5_way3_workers always
// exist) may take AOT items; extra threads start when memory allows and stop
// after 10 s idle. |pause_lazy| also stops the first threads' lazy work
// (functions the JIT just defined) while |allowed| is 0.
void Way3SetBudget(int allowed, bool pause_lazy, uint32_t min_free_mib);
// XPS360 cpn: the pacer's word on background-only way-3 work (fast-copy
// redos, made-ahead functions) and the extra threads its boost asked for;
// the waiting live work (hot + frontier + lazy).
void Way3CpnPace(bool background_ok, int boost);
size_t Way3CpnBacklog();
// XPS360 cpn: the last native share line (percent x 10), -1 = none yet.
int CpnLastShare10();
int Way3BaseWorkers();
size_t Way3FlexFreeMiB();

struct Way3Stats {
  uint64_t queued[kClasses] = {}, done[kClasses] = {};
  uint64_t loaded = 0;      // native code read from the pack and linked
  uint64_t compiled = 0;    // compiled with LLVM now
  uint64_t already = 0;     // native already when its turn came
  uint64_t failed = 0;      // stays on the JIT (way 3 can't, or not loaded)
  uint64_t live_waiting = 0;  // lazy queue (JIT-defined, not yet native)
  uint64_t def_ready = 0, def_cached = 0, def_jit = 0;  // first calls
  uint64_t pack_functions = 0, pack_bytes = 0;
  uint64_t pack_written_functions = 0, pack_written_bytes = 0, pack_dropped = 0;
  uint64_t pack_stale = 0;  // pack entries whose guest code changed
  int alive = 0, allowed = 0;
  // 5d (console runs aotfix1/aotfix2):
  uint64_t extern_skipped = 0;  // import thunks / builtins never compiled by AOT
  uint64_t parked = 0;          // made ahead, not callable until the JIT defines it
  uint64_t published_late = 0;  // parked code that went live at its define
  bool pack_refused = false;    // a pack object failed the self-check
};
void Way3GetStats(Way3Stats* out);

// --- 5r: prepare on add (app_ps5/xps360_prepare.cc) --------------------------
// Compile-into-the-pack mode for the launcher process: AOT items are
// compiled and written to the pack, never linked; items already in the pack
// are skipped (counted in Way3PreparePackFunctions and Way3Stats::already).
void Way3SetPrepareOnly(bool on);
// The pack key of this build (hex), part of the pack's file name.
std::string Way3PackKeyText();
// Waits until every compiled record is on disk (or |timeout_ms|). |closed|:
// the pack takes no more records (write cap / size cap / write error).
bool Way3FlushPack(int timeout_ms, bool* closed);
uint64_t Way3PreparePackFunctions();
// The manifest side (xps360_manifest.cc): this build's id, and the XEX hash
// the game's own launch computes (true = hashed from the file).
uint64_t ManifestBuildId();
bool XexIdentity(xe::vfs::VirtualFileSystem* fs, const std::string& xex_path,
                 uint32_t title_id, uint64_t* size, uint64_t* xex_hash);

}  // namespace xps360_aot

#endif  // XENIA_APP_PS5_XPS360_AOT_H_
