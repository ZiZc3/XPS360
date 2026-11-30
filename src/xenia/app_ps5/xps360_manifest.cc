/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * 5a. Manifest stage 1: record only (master queue item 5, upgrade menu S1). *
 * Spec: docs/manifest/ (README, FORMAT v1 - frozen as written there,        *
 * INTEGRATION, ACCEPTANCE; manifest_dump.py reads what this writes).         *
 *                                                                            *
 * The cold side of the recorder (the hot side is base/xps360_manifest.h):   *
 * one housekeeping thread, "XPS360 Manifest", that                          *
 *  - drains the event ring every 100 ms into dedup maps (functions by       *
 *    address, shaders by ucode hash, pipelines by state hash, textures by   *
 *    address + size + format);                                              *
 *  - once the game is known (after LaunchPath) works out the identity:      *
 *    title id, XXH3 of the whole XEX (read through the VFS, 1 MiB at a     *
 *    time, on this thread), build id; merges the manifest an earlier run    *
 *    left (so runs add up);                                                 *
 *  - writes <dir>/<TITLE>/<BUILD>/<XEX>.xman: first 30 s after the game is  *
 *    known, then every ps5_manifest_flush_s when something new was seen     *
 *    (only counts changed: every 10 min), 5x less often after 32 MiB       *
 *    written in a launch (the console slows an app's writes after ~1 GB).   *
 *    Temp file + fsync + rename, so a kill keeps the previous file.         *
 * 5b (stage 2): the thread also runs with recording off when the AOT pass  *
 * or the way-3 cache wants the game's identity (xps360_aot.h): it hashes    *
 * the XEX and hands the identity to xps360_precompile.cc. When this build's *
 * folder has no manifest yet, the newest older build's seeds this run's     *
 * (functions whose code hash still matches, shaders, textures; pipelines    *
 * are build-specific), so the history survives emulator updates. The reader *
 * for the AOT pass (LoadNewestManifest) and the warm marker (FORMAT 7) live *
 * here too, next to Parse.                                                   *
 * No game code and no shader ucode is stored: addresses, sizes, hashes,     *
 * counts and a META JSON only.                                               *
 ******************************************************************************
 */

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "third_party/fmt/include/fmt/format.h"
#include "xenia/app_ps5/xps360_aot.h"  // 5b
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/threading.h"
#include "xenia/base/xps360_manifest.h"
#include "xenia/base/xps360_writer.h"  // XPS360 6p include
#include "xenia/base/xps360_timeline.h"  // XPS360 5y
#include "xenia/base/xxhash.h"
#include "xenia/emulator.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/user_module.h"
#include "xenia/vfs/entry.h"
#include "xenia/vfs/file.h"
#include "xenia/vfs/virtual_file_system.h"
// 5p: the way-3 codegen source hash (generated at build time).
// Always generated (no fallback: a silent date/time key would bring back the
// old behaviour, and ninja only tracks a header that exists).
#include "xenia/app_ps5/xps360_w3_codegen.h"

DEFINE_bool(ps5_manifest_record, true,
            "XPS360 5a: record a manifest of what the game uses (functions, "
            "shaders, pipelines, textures; hashes only) to "
            "ps5_manifest_dir/<title>/<build>/<xex>.xman. Stage 1: recorded, "
            "nothing replayed yet.",
            "CPU");
DEFINE_string(ps5_manifest_dir, "/data/xps360/manifests",
              "XPS360 5a: manifest root directory.", "CPU");
DEFINE_int32(ps5_manifest_flush_s, 60,
             "XPS360 5a: seconds between manifest writes while new things are "
             "seen (the first write is 30 s after the game starts).",
             "CPU");
DEFINE_bool(ps5_manifest_prefetch, true,
            "XPS360 5h: load the textures an earlier run of this build "
            "recorded (TXKY section) ahead, in frames where the GPU thread "
            "waits for the game (loading screens), once their guest data "
            "matches the recorded hash.",
            "GPU");
DEFINE_bool(ps5_manifest_selftest, false,
            "XPS360 5a: at start, write/read synthetic manifests (round trip, "
            "damaged, cut off, other XEX) and log MANIFEST SELFTEST.",
            "CPU");

namespace {
namespace mr = xe::xps360_manifest;

// --- FORMAT v1 (docs/manifest/FORMAT.md) -----------------------------------
constexpr uint32_t kMagic = 0x4E414D58;  // "XMAN"
constexpr uint16_t kVersion = 1;
constexpr uint32_t kHeaderSize = 128;
constexpr uint32_t kSectionEntrySize = 40;
constexpr uint32_t kMaxSections = 16;
constexpr uint64_t kMaxFileSize = uint64_t(64) << 20;
constexpr uint32_t FourCC(char a, char b, char c, char d) {
  return uint32_t(uint8_t(a)) | (uint32_t(uint8_t(b)) << 8) |
         (uint32_t(uint8_t(c)) << 16) | (uint32_t(uint8_t(d)) << 24);
}
constexpr uint32_t kFUNC = FourCC('F', 'U', 'N', 'C');
constexpr uint32_t kSHDR = FourCC('S', 'H', 'D', 'R');
constexpr uint32_t kPIPE = FourCC('P', 'I', 'P', 'E');
constexpr uint32_t kTEXR = FourCC('T', 'E', 'X', 'R');
constexpr uint32_t kIORE = FourCC('I', 'O', 'R', 'E');
constexpr uint32_t kMETA = FourCC('M', 'E', 'T', 'A');
// 5h: full texture keys + the hash of the data each was loaded from (an
// extra section: v1 readers skip unknown sections).
constexpr uint32_t kTXKY = FourCC('T', 'X', 'K', 'Y');
constexpr uint32_t kFuncSize = 24, kShdrSize = 24, kPipeSize = 40,
                   kTexrSize = 24, kIoreSize = 16, kTxkySize = 32;
constexpr uint16_t kFuncExecuted = 1, kFuncHot = 2;
constexpr uint8_t kShdrUsedByPipeline = 1;
// Map caps: memory stays bounded whatever a game does (~10 MiB file at most).
constexpr size_t kMaxFuncs = 262144, kMaxShaders = 65536, kMaxPipes = 65536,
                 kMaxTextures = 131072;

enum class Status { kOk, kMissing, kMismatch, kCorrupt, kTooLarge };
const char* StatusName(Status s) {
  switch (s) {
    case Status::kOk: return "ok";
    case Status::kMissing: return "missing";
    case Status::kMismatch: return "mismatch";
    case Status::kCorrupt: return "corrupt";
    case Status::kTooLarge: return "too large";
  }
  return "?";
}

struct Func {
  uint32_t size = 0;
  uint64_t hash = 0;
  uint32_t calls = 0;
  uint16_t priority = 0;
  uint16_t flags = 0;
};
struct Shdr {
  uint32_t address = 0;
  uint32_t dwords = 0;
  uint8_t type = 0;
  uint8_t flags = 0;
  uint32_t usage = 0;
};
struct Pipe {
  uint64_t vs = 0;
  uint64_t ps = 0;
  uint64_t rp = 0;
  uint32_t usage = 0;
  uint16_t priority = 0;
  uint16_t flags = 0;
};
struct Texr {
  uint32_t address = 0;
  uint32_t size = 0;
  uint16_t width = 0;
  uint16_t height = 0;
  uint8_t format = 0;
  uint8_t mips = 0;
  uint16_t flags = 0;
  uint32_t priority = 0;
  uint32_t usage = 0;
};
struct Txky {  // 5h
  uint8_t key[16] = {};
  uint64_t content = 0;
  uint32_t size = 0;
  uint32_t usage = 0;
};
struct Data {
  std::unordered_map<uint64_t, Txky> texkeys;  // 5h: by XXH3 of the key
  std::unordered_map<uint32_t, Func> funcs;
  std::unordered_map<uint64_t, Shdr> shaders;  // by ucode hash
  std::unordered_map<uint64_t, Pipe> pipes;    // by state hash
  std::unordered_map<uint64_t, Texr> textures;  // by TexKey()
  std::string meta;  // read side only
  uint32_t io_records = 0;  // read side only (IORE: stage 4)
};
struct Identity {
  uint64_t title_id = 0;
  uint64_t xex_hash = 0;
  uint64_t build_id = 0;
};

uint32_t SatAdd(uint32_t a, uint64_t b) {
  const uint64_t s = uint64_t(a) + b;
  return s > 0xFFFFFFFFull ? 0xFFFFFFFFu : uint32_t(s);
}
uint64_t TexKey(const Texr& t) {
  uint8_t k[14];
  std::memcpy(k + 0, &t.address, 4);
  std::memcpy(k + 4, &t.size, 4);
  std::memcpy(k + 8, &t.width, 2);
  std::memcpy(k + 10, &t.height, 2);
  k[12] = t.format;
  k[13] = t.mips;
  return XXH3_64bits(k, sizeof(k));
}
uint64_t NowMs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}
uint64_t EpochMs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::system_clock::now().time_since_epoch())
                      .count());
}

// Little-endian fields, one memcpy each (never a struct cast).
template <typename T>
void Put(std::vector<uint8_t>& out, T value) {
  const size_t at = out.size();
  out.resize(at + sizeof(T));
  std::memcpy(out.data() + at, &value, sizeof(T));
}
template <typename T>
T Get(const uint8_t* p) {
  T value;
  std::memcpy(&value, p, sizeof(T));
  return value;
}
template <typename T>
void Set(std::vector<uint8_t>& out, size_t at, T value) {
  std::memcpy(out.data() + at, &value, sizeof(T));
}

std::string JsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char ch : s) {
    const uint8_t c = uint8_t(ch);
    if (c == '"' || c == '\\') {
      out += '\\';
      out += ch;
    } else if (c < 0x20) {
      out += fmt::format("\\u{:04x}", c);
    } else {
      out += ch;
    }
  }
  return out;
}

// --- Writer -----------------------------------------------------------------
std::vector<uint8_t> Serialize(Data& data, const Identity& id,
                               const std::string& meta) {
  // SHDR bit0: a pipeline of this run or an earlier one uses it.
  for (auto& [state, p] : data.pipes) {
    for (uint64_t h : {p.vs, p.ps}) {
      auto it = h ? data.shaders.find(h) : data.shaders.end();
      if (it != data.shaders.end()) it->second.flags |= kShdrUsedByPipeline;
    }
  }
  std::vector<uint32_t> func_keys;
  func_keys.reserve(data.funcs.size());
  for (auto& kv : data.funcs) func_keys.push_back(kv.first);
  std::sort(func_keys.begin(), func_keys.end());
  std::vector<uint64_t> shdr_keys, pipe_keys, texr_keys;
  shdr_keys.reserve(data.shaders.size());
  pipe_keys.reserve(data.pipes.size());
  texr_keys.reserve(data.textures.size());
  for (auto& kv : data.shaders) shdr_keys.push_back(kv.first);
  for (auto& kv : data.pipes) pipe_keys.push_back(kv.first);
  for (auto& kv : data.textures) texr_keys.push_back(kv.first);
  std::sort(shdr_keys.begin(), shdr_keys.end());
  std::sort(pipe_keys.begin(), pipe_keys.end());
  // Textures by address, then key (stable order for diffs).
  std::sort(texr_keys.begin(), texr_keys.end(), [&](uint64_t a, uint64_t b) {
    const uint32_t aa = data.textures[a].address, ba = data.textures[b].address;
    return aa != ba ? aa < ba : a < b;
  });

  // 5h: + TXKY (full texture keys), by key hash for a stable order.
  std::vector<uint64_t> txky_keys;
  txky_keys.reserve(data.texkeys.size());
  for (auto& kv : data.texkeys) txky_keys.push_back(kv.first);
  std::sort(txky_keys.begin(), txky_keys.end());
  constexpr uint32_t kSections = 6;  // FUNC SHDR PIPE TEXR TXKY META (no IORE yet)
  const size_t payload_size =
      func_keys.size() * kFuncSize + shdr_keys.size() * kShdrSize +
      pipe_keys.size() * kPipeSize + texr_keys.size() * kTexrSize +
      txky_keys.size() * kTxkySize + meta.size();
  std::vector<uint8_t> out;
  out.reserve(kHeaderSize + kSections * kSectionEntrySize + payload_size);
  out.resize(kHeaderSize + kSections * kSectionEntrySize, 0);

  struct Section {
    uint32_t type;
    size_t offset;
    size_t size;
  } sections[kSections];
  uint32_t n = 0;
  auto begin = [&](uint32_t type) { sections[n] = {type, out.size(), 0}; };
  auto end = [&]() { sections[n].size = out.size() - sections[n].offset; ++n; };

  begin(kFUNC);
  for (uint32_t a : func_keys) {
    const Func& f = data.funcs[a];
    Put<uint32_t>(out, a);
    Put<uint32_t>(out, f.size);
    Put<uint64_t>(out, f.hash);
    Put<uint32_t>(out, f.calls ? f.calls : 1);
    Put<uint16_t>(out, f.priority);
    Put<uint16_t>(out, f.flags);
  }
  end();
  begin(kSHDR);
  for (uint64_t h : shdr_keys) {
    const Shdr& s = data.shaders[h];
    Put<uint64_t>(out, h);
    Put<uint32_t>(out, s.address);
    Put<uint32_t>(out, s.dwords);
    Put<uint8_t>(out, s.type);
    Put<uint8_t>(out, s.flags);
    Put<uint16_t>(out, 0);
    Put<uint32_t>(out, s.usage);
  }
  end();
  begin(kPIPE);
  for (uint64_t h : pipe_keys) {
    const Pipe& p = data.pipes[h];
    Put<uint64_t>(out, h);
    Put<uint64_t>(out, p.vs);
    Put<uint64_t>(out, p.ps);
    Put<uint64_t>(out, p.rp);
    Put<uint32_t>(out, p.usage);
    Put<uint16_t>(out, p.priority);
    Put<uint16_t>(out, p.flags);
  }
  end();
  begin(kTEXR);
  for (uint64_t k : texr_keys) {
    const Texr& t = data.textures[k];
    Put<uint32_t>(out, t.address);
    Put<uint32_t>(out, t.size);
    Put<uint16_t>(out, t.width);
    Put<uint16_t>(out, t.height);
    Put<uint8_t>(out, t.format);
    Put<uint8_t>(out, t.mips);
    Put<uint16_t>(out, t.flags);
    Put<uint32_t>(out, t.priority);
    Put<uint32_t>(out, t.usage);
  }
  end();
  begin(kTXKY);  // 5h
  for (uint64_t k : txky_keys) {
    const Txky& t = data.texkeys[k];
    out.insert(out.end(), t.key, t.key + 16);
    Put<uint64_t>(out, t.content);
    Put<uint32_t>(out, t.size);
    Put<uint32_t>(out, t.usage);
  }
  end();
  begin(kMETA);
  out.insert(out.end(), meta.begin(), meta.end());
  end();

  // Section table.
  for (uint32_t i = 0; i < n; ++i) {
    const size_t at = kHeaderSize + i * kSectionEntrySize;
    const Section& s = sections[i];
    Set<uint32_t>(out, at + 0, s.type);
    Set<uint32_t>(out, at + 4, 0);
    Set<uint64_t>(out, at + 8, s.offset);
    Set<uint64_t>(out, at + 16, s.size);
    Set<uint64_t>(out, at + 24, s.size);
    Set<uint32_t>(out, at + 32, XXH32(out.data() + s.offset, s.size, 0));
    Set<uint32_t>(out, at + 36, 0);
  }
  // Header, CRC last.
  Set<uint32_t>(out, 0, kMagic);
  Set<uint16_t>(out, 4, kVersion);
  Set<uint16_t>(out, 6, uint16_t(kHeaderSize));
  Set<uint32_t>(out, 8, 0b11);  // META present, recorded run
  Set<uint64_t>(out, 12, id.build_id);
  Set<uint64_t>(out, 20, id.xex_hash);
  Set<uint64_t>(out, 28, id.title_id);
  Set<uint64_t>(out, 36, EpochMs());
  Set<uint32_t>(out, 44, n);
  Set<uint32_t>(out, 48, 0);
  Set<uint64_t>(out, 52, kHeaderSize);
  Set<uint64_t>(out, 60, out.size());
  Set<uint32_t>(out, 68, 0);
  Set<uint32_t>(out, 68, XXH32(out.data(), kHeaderSize, 0));
  return out;
}

// --- Reader (FORMAT 4: all twelve checks) -----------------------------------
// The size first: a file over the cap is never read into memory.
Status SizeCheck(uint64_t size) {
  return size > kMaxFileSize ? Status::kTooLarge : Status::kOk;
}

Status Parse(const std::vector<uint8_t>& raw, const Identity* expect,
             Data* out, Identity* found, std::string* why) {
  auto bad = [&](Status s, const std::string& what) {
    if (why) *why = what;
    return s;
  };
  if (SizeCheck(raw.size()) != Status::kOk) {
    return bad(Status::kTooLarge, "over 64 MiB");
  }
  if (raw.size() < kHeaderSize) return bad(Status::kCorrupt, "shorter than the header");
  const uint8_t* p = raw.data();
  if (Get<uint32_t>(p) != kMagic) return bad(Status::kCorrupt, "magic");
  if (Get<uint16_t>(p + 4) != kVersion) return bad(Status::kCorrupt, "version");
  if (Get<uint16_t>(p + 6) != kHeaderSize) return bad(Status::kCorrupt, "header_size");
  if (Get<uint64_t>(p + 60) != raw.size()) return bad(Status::kCorrupt, "file_size");
  const uint32_t section_count = Get<uint32_t>(p + 44);
  const uint64_t table = Get<uint64_t>(p + 52);
  if (section_count > kMaxSections) return bad(Status::kCorrupt, "section_count");
  if (table < kHeaderSize ||
      table + uint64_t(section_count) * kSectionEntrySize > raw.size()) {
    return bad(Status::kCorrupt, "section table out of the file");
  }
  {
    uint8_t header[kHeaderSize];
    std::memcpy(header, p, kHeaderSize);
    std::memset(header + 68, 0, 4);
    if (XXH32(header, kHeaderSize, 0) != Get<uint32_t>(p + 68)) {
      return bad(Status::kCorrupt, "header crc");
    }
  }
  Identity id;
  id.build_id = Get<uint64_t>(p + 12);
  id.xex_hash = Get<uint64_t>(p + 20);
  id.title_id = Get<uint64_t>(p + 28);
  if (found) *found = id;

  Data data;
  for (uint32_t i = 0; i < section_count; ++i) {
    const uint8_t* e = p + table + i * kSectionEntrySize;
    const uint32_t type = Get<uint32_t>(e);
    const uint64_t offset = Get<uint64_t>(e + 8);
    const uint64_t csize = Get<uint64_t>(e + 16);
    const uint64_t usize = Get<uint64_t>(e + 24);
    const std::string name(reinterpret_cast<const char*>(e), 4);
    if (offset > raw.size() || csize > raw.size() - offset) {
      return bad(Status::kCorrupt, "section " + name + " out of the file");
    }
    if (csize != usize) return bad(Status::kCorrupt, "section " + name + " compressed");
    const uint8_t* s = p + offset;
    if (XXH32(s, size_t(csize), 0) != Get<uint32_t>(e + 32)) {
      return bad(Status::kCorrupt, "section " + name + " crc");
    }
    uint32_t record = 0;
    switch (type) {
      case kFUNC: record = kFuncSize; break;
      case kSHDR: record = kShdrSize; break;
      case kPIPE: record = kPipeSize; break;
      case kTEXR: record = kTexrSize; break;
      case kTXKY: record = kTxkySize; break;  // 5h
      case kIORE: record = kIoreSize; break;
      default: break;  // META and unknown sections: any size
    }
    if (record && csize % record) {
      return bad(Status::kCorrupt, "section " + name + " size");
    }
    if (!out) continue;
    switch (type) {
      case kFUNC:
        for (uint64_t o = 0; o < csize; o += kFuncSize) {
          Func f;
          const uint32_t a = Get<uint32_t>(s + o);
          f.size = Get<uint32_t>(s + o + 4);
          f.hash = Get<uint64_t>(s + o + 8);
          f.calls = Get<uint32_t>(s + o + 16);
          f.priority = Get<uint16_t>(s + o + 20);
          f.flags = Get<uint16_t>(s + o + 22);
          data.funcs[a] = f;
        }
        break;
      case kSHDR:
        for (uint64_t o = 0; o < csize; o += kShdrSize) {
          Shdr h;
          const uint64_t k = Get<uint64_t>(s + o);
          h.address = Get<uint32_t>(s + o + 8);
          h.dwords = Get<uint32_t>(s + o + 12);
          h.type = s[o + 16];
          h.flags = s[o + 17];
          h.usage = Get<uint32_t>(s + o + 20);
          data.shaders[k] = h;
        }
        break;
      case kPIPE:
        for (uint64_t o = 0; o < csize; o += kPipeSize) {
          Pipe q;
          const uint64_t k = Get<uint64_t>(s + o);
          q.vs = Get<uint64_t>(s + o + 8);
          q.ps = Get<uint64_t>(s + o + 16);
          q.rp = Get<uint64_t>(s + o + 24);
          q.usage = Get<uint32_t>(s + o + 32);
          q.priority = Get<uint16_t>(s + o + 36);
          q.flags = Get<uint16_t>(s + o + 38);
          data.pipes[k] = q;
        }
        break;
      case kTEXR:
        for (uint64_t o = 0; o < csize; o += kTexrSize) {
          Texr t;
          t.address = Get<uint32_t>(s + o);
          t.size = Get<uint32_t>(s + o + 4);
          t.width = Get<uint16_t>(s + o + 8);
          t.height = Get<uint16_t>(s + o + 10);
          t.format = s[o + 12];
          t.mips = s[o + 13];
          t.flags = Get<uint16_t>(s + o + 14);
          t.priority = Get<uint32_t>(s + o + 16);
          t.usage = Get<uint32_t>(s + o + 20);
          data.textures[TexKey(t)] = t;
        }
        break;
      case kTXKY:  // 5h
        for (uint64_t o = 0; o < csize; o += kTxkySize) {
          Txky t;
          std::memcpy(t.key, s + o, 16);
          t.content = Get<uint64_t>(s + o + 16);
          t.size = Get<uint32_t>(s + o + 24);
          t.usage = Get<uint32_t>(s + o + 28);
          data.texkeys[XXH3_64bits(t.key, 16)] = t;
        }
        break;
      case kIORE:
        data.io_records += uint32_t(csize / kIoreSize);
        break;
      case kMETA:
        data.meta.assign(reinterpret_cast<const char*>(s), size_t(csize));
        break;
      default:
        break;
    }
  }
  if (expect && (id.xex_hash != expect->xex_hash ||
                 id.build_id != expect->build_id)) {
    return bad(Status::kMismatch,
               fmt::format("file xex {:016X} build {:016X}, running xex "
                           "{:016X} build {:016X}",
                           id.xex_hash, id.build_id, expect->xex_hash,
                           expect->build_id));
  }
  if (out) *out = std::move(data);
  return Status::kOk;
}

Status ReadFile(const std::string& path, std::vector<uint8_t>* raw) {
  struct stat st {};
  if (stat(path.c_str(), &st) != 0) return Status::kMissing;
  if (SizeCheck(uint64_t(st.st_size)) != Status::kOk) return Status::kTooLarge;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return Status::kMissing;
  raw->resize(size_t(st.st_size));
  const size_t got = raw->empty() ? 0 : std::fread(raw->data(), 1, raw->size(), f);
  std::fclose(f);
  if (got != raw->size()) return Status::kCorrupt;
  return Status::kOk;
}

// Temp file + fsync + rename (as 4c's VkPipelineCache file).
bool WriteAtomic(const std::string& path, const std::vector<uint8_t>& bytes,
                 std::string* why) {
  const std::string temp = path + ".tmp";
  // XPS360 6p write: through the write helper (temp + fsync as before).
  if (!xps360::writer::WriteWholeFile(temp.c_str(), bytes.data(), bytes.size(),
                                      true)) {
    *why = fmt::format("write {} of {} bytes (errno {})", temp, bytes.size(),
                       errno);
    std::remove(temp.c_str());
    return false;
  }
  if (std::rename(temp.c_str(), path.c_str()) != 0) {
    *why = fmt::format("rename (errno {})", errno);
    std::remove(temp.c_str());
    return false;
  }
  return true;
}

void MakeDirs(const std::string& path) {
  for (size_t at = 1; (at = path.find('/', at)) != std::string::npos; ++at) {
    mkdir(path.substr(0, at).c_str(), 0777);
  }
  mkdir(path.c_str(), 0777);
}

// 5p: changes only with what shapes way-3 code: the content hash of its
// sources (XPS360_W3_CODEGEN_TEXT, made by tools/patch_src_ps5.py at every
// build) and this manifest format. It was the eboot's size/mtime + this
// file's __DATE__/__TIME__, so every new eboot started a new manifest folder
// and a new w3pack. The manifest's own data is guest-side (functions by code
// hash, shader ucode, textures); its pipeline state hashes are only recorded.
// Stage 2 keys the w3pack path by it (plus the pack's own key).
uint64_t BuildId() {
  const std::string s = fmt::format("xps360 manifest v{} codegen {}", kVersion,
                                    XPS360_W3_CODEGEN_TEXT);
  return XXH3_64bits(s.data(), s.size());
}

// --- 5b: where the manifests of one XEX are -----------------------------------
// <dir>/<TITLE>/<BUILD>/<XEX>.xman for every build folder: this build's first,
// then the others, newest file first.
struct Candidate {
  std::string path;
  uint64_t build = 0;
  int64_t mtime = 0;
};
std::vector<Candidate> Candidates(uint32_t title_id, uint64_t xex_hash,
                                  uint64_t build_id) {
  std::vector<Candidate> out;
  const std::string tdir =
      fmt::format("{}/{:08X}", cvars::ps5_manifest_dir, title_id);
  const std::string name = fmt::format("{:016X}.xman", xex_hash);
  DIR* dir = opendir(tdir.c_str());
  if (!dir) return out;
  while (dirent* e = readdir(dir)) {
    const std::string n = e->d_name;
    if (n.size() != 16) continue;
    char* end = nullptr;
    const uint64_t build = std::strtoull(n.c_str(), &end, 16);
    if (!end || *end) continue;
    const std::string path = tdir + "/" + n + "/" + name;
    struct stat st {};
    if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
    out.push_back({path, build, int64_t(st.st_mtime)});
  }
  closedir(dir);
  std::sort(out.begin(), out.end(), [&](const Candidate& a, const Candidate& b) {
    const bool am = a.build == build_id, bm = b.build == build_id;
    if (am != bm) return am;
    return a.mtime > b.mtime;
  });
  return out;
}

// --- Self-test (ACCEPTANCE 7, the parts that need no console state) --------
bool RunSelfTest(std::string* why) {
  Identity id{0x545407F2, 0x1122334455667788ull, 0x99AABBCCDDEEFF00ull};
  Data d;
  for (uint32_t i = 0; i < 1000; ++i) {
    Func f;
    f.size = 16 + i;
    f.hash = 0xF00D0000ull + i;
    f.calls = i + 1;
    f.flags = kFuncExecuted | (i % 7 ? 0 : kFuncHot);
    d.funcs[0x82000000u + i * 64] = f;
  }
  for (uint32_t i = 0; i < 50; ++i) {
    d.shaders[0xABC0000ull + i] = Shdr{0x1000u + i * 0x100, 64, uint8_t(i & 1), 0, 3};
  }
  for (uint32_t i = 0; i < 40; ++i) {
    Pipe q;
    q.vs = 0xABC0000ull + (i & ~1u);
    q.ps = 0xABC0000ull + (i | 1u);
    q.usage = i;
    d.pipes[0x5000000000ull + i] = q;
  }
  for (uint32_t i = 0; i < 200; ++i) {
    Texr t;
    t.address = 0x40000000u + i * 0x10000;
    t.size = 0x10000;
    t.width = 256;
    t.height = 128;
    t.format = 0x12;
    t.mips = 9;
    t.usage = 1;
    d.textures[TexKey(t)] = t;
  }
  const std::string meta = "{\"game\":\"selftest \\\"quoted\\\"\"}";
  const std::vector<uint8_t> raw = Serialize(d, id, meta);
  std::string reason;
  Data back;
  Identity found;
  Status s = Parse(raw, &id, &back, &found, &reason);
  if (s != Status::kOk) {
    *why = "round trip: " + std::string(StatusName(s)) + " " + reason;
    return false;
  }
  if (back.funcs.size() != d.funcs.size() || back.shaders.size() != d.shaders.size() ||
      back.pipes.size() != d.pipes.size() || back.textures.size() != d.textures.size() ||
      back.meta != meta || found.title_id != id.title_id) {
    *why = "round trip: counts or meta differ";
    return false;
  }
  for (auto& [a, f] : d.funcs) {
    const Func& g = back.funcs[a];
    if (g.size != f.size || g.hash != f.hash || g.calls != f.calls ||
        g.flags != f.flags) {
      *why = fmt::format("round trip: function {:08X} differs", a);
      return false;
    }
  }
  for (auto& [k, q] : d.pipes) {
    const Pipe& g = back.pipes[k];
    if (g.vs != q.vs || g.ps != q.ps || g.usage != q.usage) {
      *why = "round trip: pipeline differs";
      return false;
    }
  }
  // Shaders 0..39 are in pipelines, 40..49 aren't.
  if (!(back.shaders[0xABC0000ull + 7].flags & kShdrUsedByPipeline) ||
      (back.shaders[0xABC0000ull + 45].flags & kShdrUsedByPipeline)) {
    *why = "SHDR used-by-pipeline flag wrong";
    return false;
  }
  // A flipped byte in every section and in the header: corrupt.
  const uint32_t table = kHeaderSize;
  for (uint32_t i = 0; i <= Get<uint32_t>(raw.data() + 44); ++i) {
    std::vector<uint8_t> bad = raw;
    size_t at = 0;
    if (i == Get<uint32_t>(raw.data() + 44)) {
      at = 30;  // header (title id)
    } else {
      const uint8_t* e = raw.data() + table + i * kSectionEntrySize;
      if (!Get<uint64_t>(e + 16)) continue;
      at = size_t(Get<uint64_t>(e + 8)) + 1;
    }
    bad[at] ^= 0x40;
    if ((s = Parse(bad, &id, nullptr, nullptr, &reason)) != Status::kCorrupt) {
      *why = fmt::format("flipped byte at {}: {} not corrupt", at, StatusName(s));
      return false;
    }
  }
  // Cut at every section boundary: corrupt.
  for (size_t cut : {size_t(0), size_t(64), size_t(kHeaderSize),
                     size_t(kHeaderSize + 40), raw.size() / 2, raw.size() - 1}) {
    std::vector<uint8_t> bad(raw.begin(), raw.begin() + cut);
    if ((s = Parse(bad, &id, nullptr, nullptr, &reason)) != Status::kCorrupt) {
      *why = fmt::format("cut at {}: {} not corrupt", cut, StatusName(s));
      return false;
    }
  }
  // Another XEX or build: mismatch.
  Identity other = id;
  other.xex_hash ^= 1;
  if ((s = Parse(raw, &other, nullptr, nullptr, &reason)) != Status::kMismatch) {
    *why = std::string("other xex: ") + StatusName(s);
    return false;
  }
  other = id;
  other.build_id ^= 1;
  if ((s = Parse(raw, &other, nullptr, nullptr, &reason)) != Status::kMismatch) {
    *why = std::string("other build: ") + StatusName(s);
    return false;
  }
  // Empty manifest: valid.
  Data empty;
  if ((s = Parse(Serialize(empty, id, std::string()), &id, nullptr, nullptr,
                 &reason)) != Status::kOk) {
    *why = std::string("empty: ") + StatusName(s) + " " + reason;
    return false;
  }
  // Over 64 MiB: too large (checked on the size, before any read; no
  // 64 MiB buffer for the test).
  if ((s = SizeCheck(kMaxFileSize + 1)) != Status::kTooLarge ||
      SizeCheck(kMaxFileSize) != Status::kOk) {
    *why = std::string("64 MiB + 1: ") + StatusName(s);
    return false;
  }
  // The disk: atomic write, read back.
  MakeDirs(cvars::ps5_manifest_dir);
  const std::string path = cvars::ps5_manifest_dir + "/selftest.xman";
  if (!WriteAtomic(path, raw, &reason)) {
    *why = "write: " + reason;
    return false;
  }
  std::vector<uint8_t> disk;
  if ((s = ReadFile(path, &disk)) != Status::kOk || disk != raw ||
      Parse(disk, &id, nullptr, nullptr, &reason) != Status::kOk) {
    *why = std::string("read back: ") + StatusName(s);
    return false;
  }
  *why = fmt::format("{} bytes, {} functions, {} shaders, {} pipelines, {} "
                     "textures; corrupt/cut/mismatch/empty/too-large all "
                     "caught; disk round trip {}",
                     raw.size(), d.funcs.size(), d.shaders.size(),
                     d.pipes.size(), d.textures.size(), path);
  return true;
}

// --- The housekeeping thread --------------------------------------------------
struct Game {
  uint32_t title_id = 0;
  std::string name;
  std::string version;
  std::string xex_path;
  xe::vfs::VirtualFileSystem* fs = nullptr;
};
std::mutex g_game_lock;
std::condition_variable g_game_cv;  // 5b: the identity starts at once
bool g_game_set = false;  // guarded by g_game_lock
Game g_game;              // guarded by g_game_lock
std::unique_ptr<xe::threading::Thread> g_thread;

// 5r: the XEX hash every pack and manifest is keyed by: XXH3 over the whole
// XEX read through the VFS (disc image or folder); when it can't be read, a
// hash of title id + path + size (still apart from other games). True = from
// the file. The game's manifest thread and the launcher's prepare pass
// (xps360_prepare.cc) both use this, so they find the same pack.
bool XexIdentityHash(xe::vfs::VirtualFileSystem* fs, const std::string& xex_path,
                     uint32_t title_id, uint64_t* size_out, uint64_t* hash_out) {
  bool hashed = false;
  size_t xex_size = 0;
  if (fs && !xex_path.empty()) {
    if (xe::vfs::Entry* entry = fs->ResolvePath(xex_path)) {
      xex_size = entry->size();
      xe::vfs::File* file = nullptr;
      if (XSUCCEEDED(entry->Open(xe::vfs::FileAccess::kGenericRead, &file)) && file) {
        std::vector<uint8_t> chunk(size_t(1) << 20);
        XXH3_state_t state;
        XXH3_64bits_reset(&state);
        size_t offset = 0;
        hashed = true;
        while (offset < xex_size) {
          const size_t want = std::min(chunk.size(), xex_size - offset);
          size_t got = 0;
          if (XFAILED(file->ReadSync(std::span<uint8_t>(chunk.data(), want), offset,
                                     &got)) ||
              !got) {
            hashed = false;
            break;
          }
          XXH3_64bits_update(&state, chunk.data(), got);
          offset += got;
        }
        if (hashed) *hash_out = XXH3_64bits_digest(&state);
        file->Destroy();
      }
    }
  }
  if (!hashed) {
    const std::string k = fmt::format("{:08X} {} {}", title_id, xex_path, xex_size);
    *hash_out = XXH3_64bits(k.data(), k.size());
  }
  *size_out = xex_size;
  return hashed;
}

class Writer {
 public:
  void Main() {
    if (cvars::ps5_manifest_selftest) {
      std::string why;
      const bool ok = RunSelfTest(&why);
      XELOGI("MANIFEST SELFTEST: {} {}", ok ? "PASS" : "FAIL", why);
    }
    // 5b: with recording off the thread still works out the game's identity
    // for the AOT pass / way-3 cache, then ends.
    recording_ = mr::On();
    if (!recording_ && !xps360_aot::StageTwoWanted()) return;
    if (recording_) {
      data_.funcs.reserve(16384);
      data_.textures.reserve(4096);
    }
    start_ms_ = NowMs();
    for (;;) {
      if (!have_identity_) {
        Game game;
        bool set = false;
        {
          std::unique_lock<std::mutex> lock(g_game_lock);
          g_game_cv.wait_for(lock, std::chrono::milliseconds(100),
                             [] { return g_game_set; });
          set = g_game_set;
          if (set) game = g_game;
        }
        if (recording_) Drain();
        if (!set) continue;
        MakeIdentity(game);
        // 5b: the AOT thread takes it from here (its own thread: opening the
        // pack and checking the manifest never hold up the writes).
        xps360_aot::GameKnown(uint32_t(id_.title_id), id_.xex_hash, id_.build_id);
        if (!recording_) return;
        next_flush_ms_ = NowMs() + 30000;
        continue;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      Drain();
      const uint64_t now = NowMs();
      if (now < next_flush_ms_) continue;
      const bool new_things = new_since_flush_ != 0;
      const bool counts_only =
          !new_things && usage_since_flush_ != 0 && now - last_flush_ms_ >= 600000;
      if (new_things || counts_only) {
        Flush(new_things ? "new entries" : "counts");
      }
      uint64_t every = uint64_t(std::max(cvars::ps5_manifest_flush_s, 10)) * 1000;
      if (written_bytes_ >= (uint64_t(32) << 20)) every *= 5;
      next_flush_ms_ = now + every;
    }
  }

 private:
  template <typename Map, typename Key>
  typename Map::mapped_type* Slot(Map& map, Key key, size_t cap) {
    auto it = map.find(key);
    if (it != map.end()) return &it->second;
    if (map.size() >= cap) {
      ++over_cap_;
      return nullptr;
    }
    ++new_since_flush_;
    return &map[key];
  }

  void Drain() {
    for (;;) {
      mr::Event& e = mr::ring[tail_ & (mr::kRingSize - 1)];
      if (e.seq.load(std::memory_order_acquire) != tail_ + 1) break;
      const uint8_t kind = e.kind, small = e.small;
      const uint32_t d = e.d;
      const uint64_t a = e.a, b = e.b, c = e.c;
      e.seq.store(tail_ + mr::kRingSize, std::memory_order_release);
      ++tail_;
      ++events_;
      ++usage_since_flush_;
      switch (kind) {
        case mr::kEventFunction: {
          Func* f = Slot(data_.funcs, uint32_t(a), kMaxFuncs);
          if (!f) break;
          f->flags |= kFuncExecuted;
          if (uint32_t(a >> 32)) {
            f->size = uint32_t(a >> 32);
            f->hash = b;
          }
          f->calls = SatAdd(f->calls, 1);
          break;
        }
        case mr::kEventHot: {
          Func* f = Slot(data_.funcs, uint32_t(a), kMaxFuncs);
          if (!f) break;
          if (!(f->flags & kFuncHot)) ++new_since_flush_;
          f->flags |= kFuncHot;
          f->calls = SatAdd(f->calls, b);
          break;
        }
        case mr::kEventShader: {
          Shdr* s = Slot(data_.shaders, a, kMaxShaders);
          if (!s) break;
          s->address = uint32_t(b);
          s->dwords = uint32_t(b >> 32);
          s->type = small;
          s->usage = SatAdd(s->usage, 1);
          break;
        }
        case mr::kEventPipeline: {
          Pipe* p = Slot(data_.pipes, a, kMaxPipes);
          if (!p) break;
          p->vs = b;
          p->ps = c;
          p->rp = d;
          p->usage = SatAdd(p->usage, 1);
          break;
        }
        case mr::kEventTexture: {
          Texr t;
          t.address = uint32_t(a);
          t.size = uint32_t(a >> 32);
          t.width = uint16_t(b);
          t.height = uint16_t(b >> 16);
          t.format = uint8_t(b >> 32);
          t.mips = uint8_t(b >> 40);
          Texr* s = Slot(data_.textures, TexKey(t), kMaxTextures);
          if (!s) break;
          const uint32_t usage = s->usage;
          *s = t;
          s->usage = SatAdd(usage, 1);
          break;
        }
        case mr::kEventTextureKey: {  // 5h
          uint8_t key[16];
          std::memcpy(key, &a, 8);
          std::memcpy(key + 8, &b, 8);
          Txky* t = Slot(data_.texkeys, XXH3_64bits(key, 16), kMaxTextures);
          if (!t) break;
          std::memcpy(t->key, key, 16);
          if (t->content != c || t->size != d) {
            // The data it loads from changed since the last record (another
            // save, a patched file): the newest wins.
            if (t->usage) ++new_since_flush_;
            t->content = c;
            t->size = d;
          }
          t->usage = SatAdd(t->usage, 1);
          break;
        }
        default:
          break;
      }
    }
  }

  void MakeIdentity(const Game& game) {
    const uint64_t t0 = NowMs();
    id_.title_id = game.title_id;
    id_.build_id = BuildId();
    xex_path_ = game.xex_path;
    name_ = game.name;
    version_ = game.version;
    // XXH3 over the whole XEX, read through the VFS (disc image or folder).
    // 5r: shared with the launcher's prepare pass (XexIdentityHash).
    uint64_t size = 0;
    const bool hashed =
        XexIdentityHash(game.fs, game.xex_path, game.title_id, &size, &id_.xex_hash);
    xex_size_ = size;
    xex_hash_source_ = hashed ? "file" : "path";
    path_ = fmt::format("{}/{:08X}/{:016X}/{:016X}.xman",
                        cvars::ps5_manifest_dir, uint32_t(id_.title_id),
                        id_.build_id, id_.xex_hash);
    have_identity_ = true;
    xps360::timeline::Mark("XEX hash done (game identity)");  // XPS360 5y
    if (!recording_) {
      XELOGI("MANIFEST: game known ('{}' {}, xex {} {} bytes, hash {:016X} from "
             "the {} in {} ms, build {:016X}); recording off, identity for the "
             "AOT pass",
             name_, version_, xex_path_, xex_size_, id_.xex_hash,
             xex_hash_source_, NowMs() - t0, id_.build_id);
      return;
    }
    MakeDirs(path_.substr(0, path_.rfind('/')));
    XELOGI("MANIFEST: recording -> {} ('{}' {}, xex {} {} bytes, hash {:016X} "
           "from the {} in {} ms, build {:016X})",
           path_, name_, version_, xex_path_, xex_size_, id_.xex_hash,
           xex_hash_source_, NowMs() - t0, id_.build_id);

    // An earlier run's manifest for this game and build: add to it.
    std::vector<uint8_t> raw;
    Status s = ReadFile(path_, &raw);
    Data old;
    std::string why;
    if (s == Status::kOk) s = Parse(raw, &id_, &old, nullptr, &why);
    if (s != Status::kOk) {
      if (s == Status::kMissing) {
        XELOGI("MANIFEST: no earlier manifest of this build");
      } else {
        XELOGW("MANIFEST: earlier manifest not used ({}{}{}); it is replaced at "
               "the first write",
               StatusName(s), why.empty() ? "" : ": ", why);
      }
      SeedFromOlderBuild();  // 5b
      return;
    }
    for (auto& [k, f] : old.funcs) {
      Func& m = data_.funcs[k];
      if (!m.size && f.size) {
        m.size = f.size;
        m.hash = f.hash;
      }
      m.calls = SatAdd(m.calls, f.calls);
      m.flags |= f.flags;
    }
    for (auto& [k, v] : old.shaders) {
      auto [it, added] = data_.shaders.try_emplace(k, v);
      if (!added) it->second.usage = SatAdd(it->second.usage, v.usage);
    }
    for (auto& [k, v] : old.pipes) {
      auto [it, added] = data_.pipes.try_emplace(k, v);
      if (!added) it->second.usage = SatAdd(it->second.usage, v.usage);
    }
    for (auto& [k, v] : old.textures) {
      auto [it, added] = data_.textures.try_emplace(k, v);
      if (!added) it->second.usage = SatAdd(it->second.usage, v.usage);
    }
    for (auto& [k, v] : old.texkeys) {  // 5h
      auto [it, added] = data_.texkeys.try_emplace(k, v);
      if (!added) it->second.usage = SatAdd(it->second.usage, v.usage);
    }
    PublishPrefetch(old);  // 5h
    prev_seconds_ = MetaNumber(old.meta, "recorded_seconds");
    prev_sessions_ = MetaNumber(old.meta, "sessions");
    XELOGI("MANIFEST: read {} (v1, {} bytes): {} functions, {} shaders, {} "
           "pipelines, {} textures, {} s recorded before in {} runs; this run "
           "adds to it",
           path_, raw.size(), old.funcs.size(), old.shaders.size(),
           old.pipes.size(), old.textures.size(), prev_seconds_,
           prev_sessions_);
  }

  // 5b: this build has no (usable) manifest: the newest older build's seeds
  // it. Functions whose guest code changed are dropped (code hash); ones in a
  // module that isn't loaded now are kept unchecked (the AOT pass checks
  // again before it uses them). Pipelines are build-specific: not taken.
  void SeedFromOlderBuild() {
    for (const Candidate& c : Candidates(uint32_t(id_.title_id), id_.xex_hash,
                                         id_.build_id)) {
      if (c.build == id_.build_id) continue;
      std::vector<uint8_t> raw;
      Data old;
      Identity found;
      std::string why;
      Status s = ReadFile(c.path, &raw);
      if (s == Status::kOk) s = Parse(raw, nullptr, &old, &found, &why);
      if (s == Status::kOk && found.xex_hash != id_.xex_hash) {
        s = Status::kMismatch;
      }
      if (s != Status::kOk) {
        XELOGW("MANIFEST: older manifest {} not used ({}{}{})", c.path,
               StatusName(s), why.empty() ? "" : ": ", why);
        continue;
      }
      size_t taken = 0, changed = 0, unchecked = 0;
      for (auto& [k, f] : old.funcs) {
        const int check = xps360_aot::CheckGuestCode(k, f.size, f.hash);
        if (check == 0) {
          ++changed;
          continue;
        }
        if (check < 0) ++unchecked;
        Func& m = data_.funcs[k];
        if (!m.size && f.size) {
          m.size = f.size;
          m.hash = f.hash;
        }
        m.calls = SatAdd(m.calls, f.calls);
        m.flags |= f.flags;
        ++taken;
      }
      for (auto& [k, v] : old.shaders) data_.shaders.try_emplace(k, v);
      for (auto& [k, v] : old.textures) data_.textures.try_emplace(k, v);
      for (auto& [k, v] : old.texkeys) data_.texkeys.try_emplace(k, v);  // 5h
      PublishPrefetch(old);  // 5h (the texture keys don't depend on the build)
      new_since_flush_ += taken + 1;  // the first write makes this build's file
      XELOGI("MANIFEST: seeded from the older build's {} (build {:016X}): {} "
             "functions ({} with changed code dropped, {} not checkable now), {} "
             "shaders, {} textures; pipelines not taken (build-specific)",
             c.path, found.build_id, taken, changed, unchecked,
             old.shaders.size(), old.textures.size());
      return;
    }
    XELOGI("MANIFEST: no older build's manifest either, a new one starts");
  }

  // 5h: the recorded textures go to the GPU thread to load ahead (most used
  // first). Hashes and keys only; it checks the guest data before loading.
  static void PublishPrefetch(const Data& old) {
    if (!cvars::ps5_manifest_prefetch || old.texkeys.empty()) return;
    auto* list = new std::vector<mr::PrefetchTexture>();
    list->reserve(old.texkeys.size());
    for (auto& [k, t] : old.texkeys) {
      mr::PrefetchTexture p;
      std::memcpy(p.key, t.key, 16);
      p.content = t.content;
      p.size = t.size;
      p.usage = t.usage;
      list->push_back(p);
    }
    std::sort(list->begin(), list->end(),
              [](const mr::PrefetchTexture& a, const mr::PrefetchTexture& b) {
                return a.usage > b.usage;
              });
    XELOGI("MANIFEST: 5h {} recorded textures handed to the GPU thread to "
           "load ahead",
           list->size());
    delete mr::prefetch_list.exchange(list, std::memory_order_acq_rel);
  }

  static uint64_t MetaNumber(const std::string& meta, const char* key) {
    const std::string k = fmt::format("\"{}\":", key);
    const size_t at = meta.find(k);
    return at == std::string::npos
               ? 0
               : std::strtoull(meta.c_str() + at + k.size(), nullptr, 10);
  }

  std::string Meta() const {
    return fmt::format(
        "{{\"game\":\"{}\",\"title_id\":\"{:08X}\",\"title_version\":\"{}\","
        "\"xex\":\"{}\",\"xex_size\":{},\"xex_hash_source\":\"{}\","
        "\"emulator\":\"xps360\",\"emulator_build\":\"{} {}\","
        "\"build_id\":\"{:016X}\",\"recorded_seconds\":{},\"sessions\":{},"
        "\"events\":{},\"dropped\":{},\"over_cap\":{},\"stage\":2}}",
        JsonEscape(name_), uint32_t(id_.title_id), JsonEscape(version_),
        JsonEscape(xex_path_), xex_size_, xex_hash_source_, __DATE__, __TIME__,
        id_.build_id, prev_seconds_ + (NowMs() - start_ms_) / 1000,
        prev_sessions_ + 1, events_,
        mr::dropped.load(std::memory_order_relaxed), over_cap_);
  }

  void Flush(const char* why) {
    const uint64_t t0 = NowMs();
    const std::vector<uint8_t> bytes = Serialize(data_, id_, Meta());
    std::string error;
    if (!WriteAtomic(path_, bytes, &error)) {
      // new_since_flush_ stays: the next turn tries again.
      XELOGW("MANIFEST: write failed ({}): {}; the previous file stays", why,
             error);
      return;
    }
    written_bytes_ += bytes.size();
    last_flush_ms_ = NowMs();
    XELOGI("MANIFEST: flushed {} ({}: funcs={} shaders={} pipes={} tex={}) {} "
           "bytes in {} ms; {} new since the last write; {} KiB written this "
           "launch; {} events, {} dropped (ring full), {} over the caps",
           path_, why, data_.funcs.size(), data_.shaders.size(),
           data_.pipes.size(), data_.textures.size(), bytes.size(),
           last_flush_ms_ - t0, new_since_flush_, written_bytes_ >> 10,
           events_, mr::dropped.load(std::memory_order_relaxed), over_cap_);
    new_since_flush_ = 0;
    usage_since_flush_ = 0;
  }

  Data data_;
  Identity id_;
  bool recording_ = false;
  bool have_identity_ = false;
  std::string path_, xex_path_, name_, version_;
  const char* xex_hash_source_ = "path";
  size_t xex_size_ = 0;
  uint32_t tail_ = 0;
  uint64_t events_ = 0, over_cap_ = 0;
  uint64_t new_since_flush_ = 0, usage_since_flush_ = 0;
  uint64_t start_ms_ = 0, next_flush_ms_ = 0, last_flush_ms_ = 0;
  uint64_t written_bytes_ = 0;
  uint64_t prev_seconds_ = 0, prev_sessions_ = 0;
};
Writer* g_writer = nullptr;
}  // namespace

// Before LaunchPath (xps360_main.cc): the ring, the recorder on, the thread.
// The boot code the game runs before LaunchPath returns is recorded too.
void XPS360ManifestStart() {
  if (!cvars::ps5_manifest_record) {
    XELOGI("MANIFEST: recording off (ps5_manifest_record = false)");
  }
  // 5b: the thread also hashes the XEX for the AOT pass / way-3 cache.
  if (!cvars::ps5_manifest_record && !cvars::ps5_manifest_selftest &&
      !xps360_aot::StageTwoWanted()) {
    return;
  }
  if (g_thread) return;
  if (cvars::ps5_manifest_record) {
    mr::Event* ring = new mr::Event[mr::kRingSize];
    for (uint32_t i = 0; i < mr::kRingSize; ++i) {
      ring[i].seq.store(i, std::memory_order_relaxed);
    }
    auto* filter = new std::atomic<uint64_t>[mr::kFilterSize];
    for (uint32_t i = 0; i < mr::kFilterSize; ++i) {
      filter[i].store(0, std::memory_order_relaxed);
    }
    mr::ring = ring;
    mr::filter = filter;
    mr::head.store(0, std::memory_order_relaxed);
    mr::on.store(true, std::memory_order_release);
  }
  g_writer = new Writer();
  xe::threading::Thread::CreationParameters params;
  params.stack_size = 256 * 1024;
  g_thread = xe::threading::Thread::Create(params, [] { g_writer->Main(); });
  if (g_thread) {
    g_thread->set_name("XPS360 Manifest");
  } else {
    // Nothing would drain the ring: stop recording (hooks see off again).
    mr::on.store(false, std::memory_order_release);
    XELOGW("MANIFEST: the housekeeping thread could not start; not recording");
    xps360_aot::GameKnown(0, 0, 0);  // 5b: the AOT side stops waiting
    return;
  }
  XELOGI("MANIFEST: recording {} (ring {} events, {} KiB; written by the "
         "XPS360 Manifest thread){}",
         mr::On() ? "on" : "off", mr::kRingSize,
         (mr::kRingSize * sizeof(mr::Event)) >> 10,
         cvars::ps5_manifest_selftest ? ", self-test first" : "");
}

// After LaunchPath: the game is known (title, XEX path); the thread does the
// rest (hashing the XEX is its job, not the emulator thread's).
void XPS360ManifestSetGame(xe::Emulator* emulator) {
  if (!g_thread || !emulator) return;
  xps360_aot::SetProcessor(emulator->processor());  // 5b: code hash checks
  Game game;
  game.title_id = emulator->title_id();
  game.name = emulator->title_name();
  game.version = emulator->title_version();
  game.fs = emulator->file_system();
  if (emulator->kernel_state()) {
    auto module = emulator->kernel_state()->GetExecutableModule();
    if (module) game.xex_path = module->path();
  }
  {
    std::lock_guard<std::mutex> lock(g_game_lock);
    g_game = std::move(game);
    g_game_set = true;
  }
  g_game_cv.notify_all();
}

// --- 5b: the AOT pass's reader and the warm marker (xps360_aot.h) -------------
namespace xps360_aot {
// 5r: for the launcher's prepare pass.
uint64_t ManifestBuildId() { return BuildId(); }
bool XexIdentity(xe::vfs::VirtualFileSystem* fs, const std::string& xex_path,
                 uint32_t title_id, uint64_t* size, uint64_t* xex_hash) {
  return XexIdentityHash(fs, xex_path, title_id, size, xex_hash);
}
bool LoadNewestManifest(uint32_t title_id, uint64_t xex_hash, uint64_t build_id,
                        LoadedManifest* out) {
  *out = LoadedManifest();
  for (const Candidate& c : Candidates(title_id, xex_hash, build_id)) {
    std::vector<uint8_t> raw;
    Data d;
    Identity found;
    std::string why;
    Status s = ReadFile(c.path, &raw);
    if (s == Status::kOk) s = Parse(raw, nullptr, &d, &found, &why);
    if (s == Status::kOk && found.xex_hash != xex_hash) {
      s = Status::kMismatch;
      why = "another XEX";
    }
    if (s != Status::kOk) {
      out->note += fmt::format("{}{} {}{}{}", out->note.empty() ? "" : "; ",
                               c.path, StatusName(s), why.empty() ? "" : ": ",
                               why);
      continue;
    }
    out->path = c.path;
    out->build_id = found.build_id;
    out->older_build = found.build_id != build_id;
    out->header_crc = Get<uint32_t>(raw.data() + 68);
    out->file_size = raw.size();
    out->shaders = uint32_t(d.shaders.size());
    out->pipelines = uint32_t(d.pipes.size());
    out->textures = uint32_t(d.textures.size());
    out->funcs.reserve(d.funcs.size());
    for (const auto& [a, f] : d.funcs) {
      ManifestFunc m;
      m.address = a;
      m.size = f.size;
      m.hash = f.hash;
      m.calls = f.calls;
      m.flags = f.flags;
      out->funcs.push_back(m);
    }
    return true;
  }
  return false;
}

// FORMAT 7: 64 bytes, "XWAR".
constexpr uint32_t kWarmMagic = 0x52415758;
bool WarmMarkerFound(const LoadedManifest& m, uint64_t xex_hash,
                     uint64_t build_id) {
  std::vector<uint8_t> raw;
  if (m.path.empty() || ReadFile(m.path + ".warm", &raw) != Status::kOk ||
      raw.size() != 64) {
    return false;
  }
  const uint8_t* p = raw.data();
  return Get<uint32_t>(p) == kWarmMagic && Get<uint16_t>(p + 4) == 1 &&
         Get<uint64_t>(p + 8) == m.header_crc &&
         Get<uint64_t>(p + 16) == xex_hash && Get<uint64_t>(p + 24) == build_id &&
         Get<uint64_t>(p + 32) == m.file_size;
}

bool WriteWarmMarker(const LoadedManifest& m, uint64_t xex_hash,
                     uint64_t build_id, uint32_t functions) {
  if (m.path.empty()) return false;
  std::vector<uint8_t> out(64, 0);
  Set<uint32_t>(out, 0, kWarmMagic);
  Set<uint16_t>(out, 4, 1);
  Set<uint64_t>(out, 8, m.header_crc);
  Set<uint64_t>(out, 16, xex_hash);
  Set<uint64_t>(out, 24, build_id);
  Set<uint64_t>(out, 32, m.file_size);
  Set<uint64_t>(out, 40, EpochMs());
  Set<uint32_t>(out, 48, functions);
  // Shaders, pipelines, textures: stage 2 attempts none (stages 3-4).
  std::string why;
  return WriteAtomic(m.path + ".warm", out, &why);
}
}  // namespace xps360_aot
