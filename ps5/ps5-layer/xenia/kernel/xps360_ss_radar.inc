// XPS360 ss (SpeedShader v1) radar, kernel side: finds pixel-shader microcode
// in the game's files BEFORE the game binds it, so the GPU side can translate
// and compile its stage object ahead of the first draw. Included by
// kernel/xfile.cc at file scope (patch section "ss"); XFile::ReadInternal
// calls NoteRead after every successful host read.
//
// What the measurement said (SPEEDSHADER-CHECK1.md): 90-96 % of the pixel
// shaders a session draws with sit in the game files with the exact hash the
// GPU side uses (XXH3-64 of the big-endian microcode), but in three forms:
//  - container:  "10 2A 11 00" header + code (Skyrim);
//  - headerless: bare microcode followed by the compiler's 12-byte trailer
//    "4E 4A 00 00 ...", its container kept apart with the code blanked
//    (Halo 3 .map);
//  - deflate:    containers inside raw-deflate streams that start on 0x800
//    boundaries of an RPF archive (GTA IV, Midnight Club).
// Vertex shaders are NOT taken: the disc copy has empty vertex-fetch
// instructions the game fills in at run time, so its hash never matches.
//
// How: the hook only marks which 64 KiB blocks of which file the game read
// (a bitmap per file, read-only devices with concurrent reads only). One
// scan thread, below the game's threads, reads those blocks again through
// its own file handle (64 KiB overlap, so a shader over a block edge is
// whole) and runs the readers. Each block is scanned once a launch. Nothing
// is copied on the game's threads. Off (xps360_ss::radar_readers == 0): the
// hook is one atomic load.

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <pthread.h>

#include "third_party/zlib-ng/zlib-ng.h"
#include "xenia/base/logging.h"
#include "xenia/base/threading.h"
#include "xenia/base/xps360_ss.h"
#include "xenia/base/xxhash.h"
#include "xenia/vfs/device.h"
#include "xenia/vfs/entry.h"
#include "xenia/vfs/file.h"

extern "C" int scePthreadSetprio(pthread_t thread, int priority);

namespace xe {
namespace kernel {
namespace xps360_ss_radar {

constexpr uint32_t kBlockShift = 16;
constexpr uint64_t kBlock = uint64_t(1) << kBlockShift;
constexpr uint32_t kSpanBlocks = 16;  // 1 MiB a read
constexpr uint32_t kOverlap = 64 * 1024;
constexpr uint32_t kMaxUcodeBytes = 2048 * 12 + 12;
constexpr uint32_t kDeflateStep = 0x800;
constexpr size_t kDeflateWindow = 4u << 20;
constexpr size_t kDeflateOutCap = 8u << 20;

inline uint32_t Be32(const uint8_t* p) {
  return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) |
         (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

// The control-flow block of Xenos microcode describes the whole program: its
// exec instructions name every instruction range. Returns the program's
// length in bytes (control flow + instructions, without the compiler's
// trailer) when |p| can be the start of one, else 0. |has_vfetch|: one of its
// fetch instructions is a vertex fetch (= a vertex shader).
uint32_t UcodeLen(const uint8_t* p, size_t avail, bool* has_vfetch) {
  uint32_t min_addr = UINT32_MAX, max_end = 0, bound = 8;
  bool saw_end = false;
  uint16_t fetches[256];
  uint32_t fetch_count = 0;
  for (uint32_t i = 0; i < bound; ++i) {
    if (size_t(i + 1) * 12 > avail) {
      return 0;
    }
    const uint32_t d0 = Be32(p + i * 12), d1 = Be32(p + i * 12 + 4),
                   d2 = Be32(p + i * 12 + 8);
    const uint32_t lo[2] = {d0, (d1 >> 16) | (d2 << 16)};
    const uint32_t hi[2] = {d1 & 0xFFFF, d2 >> 16};
    for (uint32_t k = 0; k < 2; ++k) {
      const uint32_t op = hi[k] >> 12;
      if (i == 0 && k == 0 && op == 0) {
        return 0;  // the first control-flow instruction is never a nop
      }
      if ((op >= 1 && op <= 6) || op == 13 || op == 14) {
        const uint32_t addr = lo[k] & 0xFFF, count = (lo[k] >> 12) & 7;
        const uint32_t sequence = (lo[k] >> 16) & 0xFFF;
        if (count > 6) {
          return 0;
        }
        if (count) {
          if (addr == 0) {
            return 0;
          }
          // Exec blocks follow each other without gaps.
          if (max_end && addr != max_end) {
            return 0;
          }
          min_addr = std::min(min_addr, addr);
          max_end = std::max(max_end, addr + count);
          if (max_end > 2048) {
            return 0;
          }
          for (uint32_t j = 0; j < count; ++j) {
            if (((sequence >> (j * 2)) & 1) && fetch_count < 256) {
              fetches[fetch_count++] = uint16_t(addr + j);
            }
          }
        }
        if (op == 2 || op == 4 || op == 6 || op == 14) {
          saw_end = true;
        }
      }
    }
    if (min_addr != UINT32_MAX) {
      if (min_addr <= i) {
        return 0;  // instructions would overlap the control flow
      }
      bound = min_addr;
    }
  }
  if (min_addr == UINT32_MAX || !saw_end || max_end <= min_addr) {
    return 0;
  }
  const uint32_t length = max_end * 12;
  if (length > avail) {
    return 0;
  }
  bool vfetch = false;
  for (uint32_t j = 0; j < fetch_count; ++j) {
    const uint32_t at = uint32_t(fetches[j]) * 12;
    if (at + 12 <= length && (p[at + 3] & 0x1F) == 0) {
      vfetch = true;
      break;
    }
  }
  *has_vfetch = vfetch;
  return length;
}

// Round 2, "detached" containers (Halo 3 maps): the container keeps its
// header (with the register values the shader is bound with) but its code
// part is blanked; the code parts of all containers lie elsewhere in the
// file, packed in the containers' order, each starting on a 32-byte
// boundary (measured: 1664 containers in a row of one map). A container and
// its bare microcode are paired by that layout: the neighbours of the
// container must predict the neighbours of the microcode.
constexpr uint64_t kDetachedAlign = 0x20;
constexpr uint32_t kPairEverySpans = 8;

struct Blank {
  uint32_t code_size;     // the whole code part
  uint32_t ucode_offset;  // of the microcode inside the code part
  uint32_t ucode_size;
  uint32_t program_cntl, context_misc, interpolator_cntl;
  uint8_t vs;
  bool paired;
};
struct Held {
  uint32_t size;
  uint8_t vs;
  bool paired;
  bool emitted;         // handed over (with or without a header)
  bool emitted_header;  // handed over with its header
  uint8_t tries;        // pairing attempts (given up after a few)
  uint32_t program_cntl, context_misc, interpolator_cntl;
  uint64_t hash;
  std::vector<uint8_t> bytes;  // until handed over
};

struct FileState {
  // Scan thread only (round 2).
  uint64_t file_id = 0;
  std::map<uint64_t, Blank> blanks;  // by the container's file offset
  std::map<uint64_t, Held> blobs;    // by the microcode's file offset
  std::unordered_multimap<uint32_t, uint64_t> blank_by_size;
  std::vector<uint64_t> unpaired;  // pixel microcode without a container yet
  std::vector<uint64_t> to_emit;   // pixel microcode not handed over yet
  uint32_t spans_since_pair = 0;
  bool swept = false;  // every block was asked for once (small shader file)

  vfs::Entry* entry = nullptr;
  uint64_t size = 0;
  uint64_t block_count = 0;
  std::vector<uint64_t> wanted;  // read by the game, not scanned yet
  std::vector<uint64_t> done;    // scanned (or taken by the scan thread)
  uint64_t wanted_count = 0;
  uint64_t hint = 0;  // no wanted block below this one
  bool skip = false;
  bool queued = false;
  // Scan thread only.
  bool archive_checked = false;
  bool archive = false;
  uint64_t deflate_next = 0;  // file offset the last inflated stream ended at
};

struct State {
  std::mutex mutex;
  std::condition_variable cond;
  std::unordered_map<vfs::Entry*, std::unique_ptr<FileState>> files;
  std::vector<FileState*> dirty;  // newest last
  // Scan thread only.
  std::unordered_map<uint64_t, uint8_t> seen;  // hash -> 1 with header, 0 not
  uint64_t next_file_id = 1;
  std::vector<uint8_t> buffer, window, inflated;
  zng_stream inflater = {};
  bool inflater_ready = false;
  vfs::File* open_file = nullptr;
  FileState* open_state = nullptr;
  bool told_archive = false;
};

inline State& TheState() {
  static State* state = new State();  // never destroyed (detached thread)
  return *state;
}

// Audio, video, textures, fonts: no shaders, skipped by name.
bool SkipByName(const std::string& name, const std::string& path) {
  static const char* const kSkip[] = {
      ".wmv", ".bik", ".bk2", ".xma", ".wav", ".xwb", ".fsb", ".mp3", ".wma",
      ".avi", ".usm", ".adx", ".aix", ".sfd", ".ogg", ".xwm", ".dds", ".tga",
      ".png", ".jpg", ".bmp", ".ttf", ".xex", ".xbe", ".m2v", ".pss"};
  std::string lower(name);
  for (char& c : lower) {
    c = char(std::tolower(static_cast<unsigned char>(c)));
  }
  const size_t dot = lower.rfind('.');
  if (dot != std::string::npos) {
    for (const char* ext : kSkip) {
      if (!lower.compare(dot, std::string::npos, ext)) {
        return true;
      }
    }
  }
  std::string lower_path(path);
  for (char& c : lower_path) {
    c = char(std::tolower(static_cast<unsigned char>(c)));
  }
  return lower_path.find("audio") != std::string::npos ||
         lower_path.find("sound") != std::string::npos ||
         lower_path.find("movie") != std::string::npos;
}

// A pixel shader goes to the GPU side once; a second time only to bring the
// header it came without (|ucode| may be null then).
void EmitHashed(State& s, const uint8_t* ucode, uint32_t size, uint64_t hash,
                uint32_t reader, const xps360_ss::BlobInfo& info) {
  auto it = s.seen.find(hash);
  bool update = false;
  if (it != s.seen.end()) {
    if (it->second || !info.has_header) {
      return;
    }
    it->second = 1;
    update = true;
  } else {
    if (!ucode) {
      return;
    }
    if (s.seen.size() < 400000) {
      s.seen.emplace(hash, uint8_t(info.has_header ? 1 : 0));
    }
  }
  if (update) {
    xps360_ss::header_updates.fetch_add(1, std::memory_order_relaxed);
  } else {
    xps360_ss::blobs_ps.fetch_add(1, std::memory_order_relaxed);
  }
  if (const xps360_ss::BlobSink sink =
          xps360_ss::blob_sink.load(std::memory_order_acquire)) {
    sink(update ? nullptr : ucode, update ? 0 : size, hash, reader, &info);
  }
}

void Emit(State& s, const uint8_t* ucode, uint32_t size, uint32_t reader,
          const xps360_ss::BlobInfo& info) {
  EmitHashed(s, ucode, size, XXH3_64bits(ucode, size), reader, info);
}

// v1.1: vertex microcode - and bare microcode whose kind is not known - goes
// to the stand-in side as it is found (that side keeps one per body).
inline void EmitVs(const uint8_t* ucode, uint32_t size, uint64_t order) {
  if (const xps360_ss::VsSink sink =
          xps360_ss::vs_sink.load(std::memory_order_acquire)) {
    sink(ucode, size, order);
  }
}

inline uint64_t OrderKey(const FileState* fs, uint64_t offset) {
  return ((fs ? fs->file_id : 0) << 40) | (offset & ((uint64_t(1) << 40) - 1));
}

// Shader containers that START before |limit| and lie whole inside |length|.
// |fs| + |base|: the file and the file offset of |buffer| (the order key;
// blanked containers are kept for the pairing when |fs_pair|).
void ScanContainers(State& s, const uint8_t* buffer, size_t length,
                    size_t limit, uint32_t reader, FileState* fs,
                    uint64_t base, uint32_t order_shift, bool fs_pair) {
  const uint8_t* p = buffer;
  const uint8_t* const end = buffer + std::min(limit, length);
  while (p < end) {
    const uint8_t* q =
        static_cast<const uint8_t*>(std::memchr(p, 0x10, size_t(end - p)));
    if (!q) {
      break;
    }
    p = q + 1;
    const size_t c = size_t(q - buffer);
    if (c + 36 > length) {
      continue;
    }
    if (q[1] != 0x2A || q[2] != 0x11 || q[3] > 1) {
      continue;
    }
    const uint32_t header_size = Be32(q + 4), code_size = Be32(q + 8),
                   record = Be32(q + 0x18);
    if (!header_size || header_size >= (4u << 20) || !code_size ||
        code_size >= (4u << 20) || (code_size & 3) || !record ||
        uint64_t(record) + 8 > header_size) {
      continue;
    }
    if (c + uint64_t(header_size) + code_size > length) {
      xps360_ss::containers_cut.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    const uint32_t offset = Be32(q + record), size = Be32(q + record + 4);
    if (!size || (size & 3) || size > kMaxUcodeBytes ||
        uint64_t(offset) + size > code_size) {
      continue;
    }
    const uint8_t* ucode = q + header_size + offset;
    // The code must be a program of exactly that size (with or without the
    // compiler's trailer): a container whose code part is blanked (Halo 3)
    // or random bytes after the magic stop here.
    // The record also holds the register values the shader is bound with.
    xps360_ss::BlobInfo info = {};
    if (uint64_t(record) + 0x1C <= header_size) {
      info.has_header = 1;
      info.program_cntl = Be32(q + record + 8);
      info.context_misc = Be32(q + record + 12);
      info.interpolator_cntl = Be32(q + record + 24);
    }
    info.order = OrderKey(fs, base + (uint64_t(c) >> order_shift));
    bool vfetch = false;
    const uint32_t program = UcodeLen(ucode, size, &vfetch);
    if (!program || (program != size && program + 12 != size)) {
      xps360_ss::containers_blank.fetch_add(1, std::memory_order_relaxed);
      if (fs_pair && fs && info.has_header && fs->blanks.size() < 200000 &&
          !fs->blanks.count(base + c)) {
        Blank blank = {};
        blank.code_size = code_size;
        blank.ucode_offset = offset;
        blank.ucode_size = size;
        blank.program_cntl = info.program_cntl;
        blank.context_misc = info.context_misc;
        blank.interpolator_cntl = info.interpolator_cntl;
        blank.vs = q[3];
        fs->blanks.emplace(base + c, blank);
        fs->blank_by_size.emplace(size, base + c);
        xps360_ss::detached_containers.fetch_add(1,
                                                 std::memory_order_relaxed);
      }
      continue;
    }
    if (q[3] == 1 || vfetch) {
      xps360_ss::containers_vs.fetch_add(1, std::memory_order_relaxed);
      // v1.1: with or without a vertex fetch (without: the disc copy is the
      // run-time shader).
      EmitVs(ucode, size, info.order);
      continue;
    }
    xps360_ss::containers_ps.fetch_add(1, std::memory_order_relaxed);
    Emit(s, ucode, size, reader, info);
  }
}

// Bare microcode: the compiler's trailer "4E 4A 00 00" is found first (a
// plain byte search), then the start is looked for 12 * k bytes before it -
// the one place where the control flow describes a program that ends exactly
// at the trailer. Only programs that START before |limit|.
void ScanHeaderless(State& s, const uint8_t* buffer, size_t length,
                    size_t limit, FileState* fs, uint64_t base,
                    bool fs_pair) {
  if (length < 36) {
    return;
  }
  const uint8_t* p = buffer + 24;
  const uint8_t* const end = buffer + length - 12;
  while (p < end) {
    const uint8_t* q =
        static_cast<const uint8_t*>(std::memchr(p, 0x4E, size_t(end - p)));
    if (!q) {
      break;
    }
    p = q + 1;
    if (q[1] != 0x4A || q[2] != 0 || q[3] != 0) {
      continue;
    }
    const size_t t = size_t(q - buffer);
    for (uint32_t k = 2; k <= 2048; ++k) {
      const size_t bytes = size_t(k) * 12;
      if (bytes > t) {
        break;
      }
      const size_t start = t - bytes;
      if (start >= limit) {
        continue;
      }
      const uint8_t* u = buffer + start;
      if ((u[6] >> 4) == 0) {
        continue;
      }
      bool vfetch = false;
      if (UcodeLen(u, bytes, &vfetch) != bytes) {
        continue;
      }
      if (vfetch) {
        xps360_ss::headerless_vs.fetch_add(1, std::memory_order_relaxed);
        EmitVs(u, uint32_t(bytes + 12), OrderKey(fs, base + start));
      } else {
        xps360_ss::headerless_ps.fetch_add(1, std::memory_order_relaxed);
        // v1.1: bare microcode without a vertex fetch may be a vertex
        // shader too (the sink keeps only what exports to memory).
        EmitVs(u, uint32_t(bytes + 12), OrderKey(fs, base + start));
      }
      const uint32_t size = uint32_t(bytes + 12);
      if (fs_pair && fs) {
        // Kept until its container is found (Settle); vertex microcode only
        // as a landmark for the pairing.
        const uint64_t at = base + start;
        if (fs->blobs.size() < 400000 && !fs->blobs.count(at)) {
          Held held = {};
          held.size = size;
          held.vs = vfetch ? 1 : 0;
          if (!vfetch) {
            held.hash = XXH3_64bits(u, size);
            auto seen = s.seen.find(held.hash);
            if (seen != s.seen.end() && seen->second) {
              held.emitted = held.emitted_header = true;
            } else {
              if (seen == s.seen.end()) {
                held.bytes.assign(u, u + size);
              } else {
                held.emitted = true;  // only its header is still wanted
              }
              fs->unpaired.push_back(at);
              fs->to_emit.push_back(at);
            }
          }
          fs->blobs.emplace(at, std::move(held));
        } else if (!vfetch && !fs->blobs.count(at)) {
          xps360_ss::BlobInfo info = {};
          info.order = OrderKey(fs, at);
          Emit(s, u, size, xps360_ss::kReaderHeaderless, info);
        }
      } else if (!vfetch) {
        xps360_ss::BlobInfo info = {};
        info.order = OrderKey(fs, base + start);
        Emit(s, u, size, xps360_ss::kReaderHeaderless, info);
      }
    }
  }
}

// Raw inflate of one stream. > 0: bytes of input the whole stream took
// (|produced| bytes of output in s.inflated); 0: not a stream or too big;
// -1: the input ran out before the stream ended.
int64_t TryInflate(State& s, const uint8_t* input, size_t input_size,
                   size_t* produced_out) {
  *produced_out = 0;
  if (!s.inflater_ready) {
    std::memset(&s.inflater, 0, sizeof(s.inflater));
    if (zng_inflateInit2(&s.inflater, -15) != Z_OK) {
      return 0;
    }
    s.inflater_ready = true;
  } else if (zng_inflateReset2(&s.inflater, -15) != Z_OK) {
    return 0;
  }
  zng_stream& z = s.inflater;
  z.next_in = input;
  z.avail_in = uint32_t(std::min<size_t>(input_size, 0x7FFFFFFFu));
  if (s.inflated.size() < (256u << 10)) {
    s.inflated.resize(256u << 10);
  }
  size_t capacity = s.inflated.size();
  size_t produced = 0;
  for (;;) {
    z.next_out = s.inflated.data() + produced;
    z.avail_out = uint32_t(capacity - produced);
    const int r = zng_inflate(&z, Z_NO_FLUSH);
    produced = capacity - z.avail_out;
    if (r == Z_STREAM_END) {
      *produced_out = produced;
      return int64_t(input_size - z.avail_in);
    }
    if (r != Z_OK && r != Z_BUF_ERROR) {
      return 0;
    }
    if (z.avail_out == 0) {
      if (capacity >= kDeflateOutCap) {
        return 0;
      }
      capacity = std::min(kDeflateOutCap, capacity * 2);
      s.inflated.resize(capacity);
      continue;
    }
    if (z.avail_in == 0) {
      return -1;
    }
    return 0;
  }
}

// Archive files (RPF): every 0x800 boundary of the span that starts with a
// dynamic-Huffman block is tried as a raw-deflate stream; shader containers
// are looked for in what it unpacks.
void ScanDeflate(State& s, FileState& fs, vfs::File* file,
                 const uint8_t* buffer, size_t length, uint64_t base,
                 size_t limit) {
  const uint64_t cap =
      xps360_ss::radar_deflate_cap_bytes.load(std::memory_order_relaxed);
  size_t o = size_t((kDeflateStep - (base & (kDeflateStep - 1))) &
                    (kDeflateStep - 1));
  for (; o < limit && o < length; o += kDeflateStep) {
    const uint64_t at = base + o;
    if (!at || at < fs.deflate_next) {
      continue;
    }
    if ((buffer[o] & 6) != 4) {
      continue;
    }
    if (cap && xps360_ss::deflate_out_bytes.load(std::memory_order_relaxed) >=
                   cap) {
      return;
    }
    if (xps360_ss::radar_stop.load(std::memory_order_relaxed)) {
      return;
    }
    xps360_ss::deflate_tries.fetch_add(1, std::memory_order_relaxed);
    size_t produced = 0;
    int64_t taken = TryInflate(s, buffer + o, length - o, &produced);
    if (taken < 0) {
      // The stream runs past the span: one bigger read from its start.
      taken = 0;
      if (s.window.size() < kDeflateWindow) {
        s.window.resize(kDeflateWindow);
      }
      size_t got = 0;
      const size_t want =
          size_t(std::min<uint64_t>(kDeflateWindow, fs.size - at));
      if (want > length - o &&
          XSUCCEEDED(file->ReadSync(std::span<uint8_t>(s.window.data(), want),
                                    size_t(at), &got)) &&
          got > length - o) {
        taken = TryInflate(s, s.window.data(), got, &produced);
        if (taken < 0) {
          xps360_ss::deflate_long.fetch_add(1, std::memory_order_relaxed);
          taken = 0;
        }
      }
    }
    if (taken <= 0 || produced < 64) {
      continue;
    }
    xps360_ss::deflate_streams.fetch_add(1, std::memory_order_relaxed);
    xps360_ss::deflate_in_bytes.fetch_add(uint64_t(taken),
                                          std::memory_order_relaxed);
    xps360_ss::deflate_out_bytes.fetch_add(produced,
                                           std::memory_order_relaxed);
    fs.deflate_next = at + uint64_t(taken);
    // Order key: the stream's place in the archive, then the place inside
    // the unpacked stream (scaled down so streams keep their order).
    ScanContainers(s, s.inflated.data(), produced, produced,
                   xps360_ss::kReaderDeflate, &fs, at, 4, false);
  }
}

inline uint64_t DetachedAlignUp(uint64_t v) {
  return (v + kDetachedAlign - 1) & ~(kDetachedAlign - 1);
}

// How many neighbours (3 containers after, 3 before) of container |j| have
// their microcode exactly where the packed layout puts it when the code part
// of |j| starts at |x|.
uint32_t PairScore(const FileState& fs,
                   std::map<uint64_t, Blank>::const_iterator j, uint64_t x) {
  uint32_t score = 0;
  auto match = [&fs](const Blank& blank, uint64_t code_at) {
    auto b = fs.blobs.find(code_at + blank.ucode_offset);
    return b != fs.blobs.end() && b->second.size == blank.ucode_size &&
           b->second.vs == blank.vs;
  };
  auto it = j;
  uint64_t at = x;
  for (uint32_t k = 0; k < 3; ++k) {
    at = DetachedAlignUp(at + it->second.code_size);
    if (++it == fs.blanks.end()) {
      break;
    }
    score += match(it->second, at) ? 1 : 0;
  }
  it = j;
  at = x;
  for (uint32_t k = 0; k < 3 && it != fs.blanks.begin(); ++k) {
    --it;
    const uint64_t step = DetachedAlignUp(it->second.code_size);
    if (step > at) {
      break;
    }
    at -= step;
    score += match(it->second, at) ? 1 : 0;
  }
  return score;
}

// Container |j| has its code part at |x|: pairs it and, walking the packed
// layout both ways, every neighbour whose microcode is where it must be.
void PairChain(FileState& fs, std::map<uint64_t, Blank>::iterator j,
               uint64_t x) {
  auto pair = [&fs](Blank& blank, uint64_t code_at) {
    auto b = fs.blobs.find(code_at + blank.ucode_offset);
    if (b == fs.blobs.end() || b->second.size != blank.ucode_size ||
        b->second.vs != blank.vs) {
      return false;
    }
    if (!b->second.paired && !blank.paired) {
      b->second.paired = blank.paired = true;
      b->second.program_cntl = blank.program_cntl;
      b->second.context_misc = blank.context_misc;
      b->second.interpolator_cntl = blank.interpolator_cntl;
      if (!blank.vs) {
        xps360_ss::headerless_paired.fetch_add(1, std::memory_order_relaxed);
      }
    }
    return true;
  };
  pair(j->second, x);
  auto it = j;
  uint64_t at = x;
  for (uint32_t misses = 0; misses < 8;) {
    at = DetachedAlignUp(at + it->second.code_size);
    if (++it == fs.blanks.end()) {
      break;
    }
    misses = pair(it->second, at) ? 0 : misses + 1;
  }
  it = j;
  at = x;
  for (uint32_t misses = 0; misses < 8 && it != fs.blanks.begin();) {
    --it;
    const uint64_t step = DetachedAlignUp(it->second.code_size);
    if (step > at) {
      break;
    }
    at -= step;
    misses = pair(it->second, at) ? 0 : misses + 1;
  }
}

// Pairs what can be paired and hands the pixel microcode over: paired ones
// with their header; the others without one only when |final| (the file has
// no blocks waiting - a container found later still sends its header after).
void Settle(State& s, FileState& fs, bool final) {
  if (!fs.blanks.empty() && !fs.unpaired.empty()) {
    std::vector<uint64_t> still;
    for (const uint64_t at : fs.unpaired) {
      auto b = fs.blobs.find(at);
      if (b == fs.blobs.end() || b->second.paired) {
        continue;
      }
      auto best = fs.blanks.end();
      uint32_t best_score = 0;
      bool tie = false;
      const auto range = fs.blank_by_size.equal_range(b->second.size);
      for (auto c = range.first; c != range.second; ++c) {
        auto j = fs.blanks.find(c->second);
        if (j == fs.blanks.end() || j->second.vs || j->second.paired ||
            j->second.ucode_offset > at) {
          continue;
        }
        const uint32_t score =
            PairScore(fs, j, at - j->second.ucode_offset);
        if (score > best_score) {
          best = j;
          best_score = score;
          tie = false;
        } else if (score && score == best_score &&
                   (j->second.program_cntl != best->second.program_cntl ||
                    j->second.context_misc != best->second.context_misc ||
                    j->second.interpolator_cntl !=
                        best->second.interpolator_cntl)) {
          tie = true;
        }
      }
      if (best_score >= 2 && !tie) {
        PairChain(fs, best, at - best->second.ucode_offset);
      }
      if (!b->second.paired && ++b->second.tries < 6) {
        still.push_back(at);
      }
    }
    fs.unpaired.swap(still);
  }
  std::vector<uint64_t> later;
  for (const uint64_t at : fs.to_emit) {
    auto b = fs.blobs.find(at);
    if (b == fs.blobs.end()) {
      continue;
    }
    Held& held = b->second;
    if (held.emitted_header || (!held.paired && held.emitted)) {
      if (!held.emitted_header) {
        later.push_back(at);  // may still get its header
      }
      continue;
    }
    if (!held.paired && !final) {
      later.push_back(at);
      continue;
    }
    xps360_ss::BlobInfo info = {};
    info.order = OrderKey(&fs, at);
    if (held.paired) {
      info.has_header = 1;
      info.program_cntl = held.program_cntl;
      info.context_misc = held.context_misc;
      info.interpolator_cntl = held.interpolator_cntl;
    } else {
      xps360_ss::headerless_unpaired.fetch_add(1, std::memory_order_relaxed);
      later.push_back(at);
    }
    EmitHashed(s, held.bytes.empty() ? nullptr : held.bytes.data(),
               uint32_t(held.bytes.size()), held.hash,
               xps360_ss::kReaderHeaderless, info);
    held.emitted = true;
    held.emitted_header = held.paired;
    std::vector<uint8_t>().swap(held.bytes);
  }
  fs.to_emit.swap(later);
  fs.spans_since_pair = 0;
}

void CloseFile(State& s) {
  if (s.open_file) {
    s.open_file->Destroy();
    s.open_file = nullptr;
  }
  s.open_state = nullptr;
}

// One run of blocks of one file: read (with the overlap) and scanned.
void ScanSpan(State& s, FileState& fs, uint64_t first_block,
              uint32_t block_count, bool drained) {
  const uint32_t readers =
      xps360_ss::radar_readers.load(std::memory_order_relaxed);
  if (!readers) {
    return;
  }
  if (s.open_state != &fs) {
    CloseFile(s);
    vfs::File* file = nullptr;
    if (XFAILED(fs.entry->Open(xe::filesystem::FileAccess::kFileReadData,
                               &file)) ||
        !file) {
      xps360_ss::read_errors.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    s.open_file = file;
    s.open_state = &fs;
    xps360_ss::scan_files.fetch_add(1, std::memory_order_relaxed);
  }
  const uint64_t base = first_block << kBlockShift;
  if (base >= fs.size) {
    return;
  }
  const size_t limit =
      size_t(std::min<uint64_t>(uint64_t(block_count) << kBlockShift,
                                fs.size - base));
  const size_t want =
      size_t(std::min<uint64_t>(limit + kOverlap, fs.size - base));
  if (s.buffer.size() < (size_t(kSpanBlocks) << kBlockShift) + kOverlap) {
    s.buffer.resize((size_t(kSpanBlocks) << kBlockShift) + kOverlap);
  }
  const auto t0 = std::chrono::steady_clock::now();
  size_t got = 0;
  if (XFAILED(s.open_file->ReadSync(std::span<uint8_t>(s.buffer.data(), want),
                                    size_t(base), &got)) ||
      !got) {
    xps360_ss::read_errors.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  const uint8_t* buffer = s.buffer.data();
  if (!fs.archive_checked) {
    // "RPF" + version digit at the start of the file = an archive whose
    // members are raw-deflate streams.
    fs.archive_checked = true;
    uint8_t magic[4] = {};
    size_t magic_got = 0;
    if (first_block == 0) {
      std::memcpy(magic, buffer, std::min<size_t>(got, 4));
      magic_got = got;
    } else if (XFAILED(s.open_file->ReadSync(std::span<uint8_t>(magic, 4), 0,
                                             &magic_got))) {
      magic_got = 0;
    }
    fs.archive = magic_got >= 4 && magic[0] == 'R' && magic[1] == 'P' &&
                 magic[2] == 'F' && magic[3] >= '0' && magic[3] <= '9';
    if (fs.archive && !s.told_archive) {
      s.told_archive = true;
      XELOGI("XPS360 ss radar: archive with packed members found ({}, {} "
             "MiB) - the deflate reader {}",
             fs.entry->path(), fs.size >> 20,
             (readers & xps360_ss::kReaderDeflate) ? "takes it" : "is off");
    }
  }
  const size_t scan_limit = std::min(limit, got);
  const uint64_t found_before =
      xps360_ss::containers_ps.load(std::memory_order_relaxed) +
      xps360_ss::containers_vs.load(std::memory_order_relaxed);
  const bool pairing =
      xps360_ss::radar_pair.load(std::memory_order_relaxed) &&
      (readers & xps360_ss::kReaderContainer) &&
      (readers & xps360_ss::kReaderHeaderless);
  if (readers & xps360_ss::kReaderContainer) {
    ScanContainers(s, buffer, got, scan_limit, xps360_ss::kReaderContainer,
                   &fs, base, 0, pairing);
  }
  if (readers & xps360_ss::kReaderHeaderless) {
    ScanHeaderless(s, buffer, got, scan_limit, &fs, base, pairing);
  }
  if ((readers & xps360_ss::kReaderDeflate) && fs.archive) {
    ScanDeflate(s, fs, s.open_file, buffer, got, base, scan_limit);
  }
  // Round 2, sweep: a small file with shader containers in it (a shader
  // archive the game reads piece by piece, each shader right before its
  // first use - Skyrim) is scanned whole, once.
  const uint64_t sweep_cap =
      xps360_ss::radar_sweep_cap_bytes.load(std::memory_order_relaxed);
  if (!fs.swept && sweep_cap && fs.size <= sweep_cap &&
      (!fs.archive ||
       xps360_ss::radar_sweep_archives.load(std::memory_order_relaxed)) &&
      xps360_ss::containers_ps.load(std::memory_order_relaxed) +
              xps360_ss::containers_vs.load(std::memory_order_relaxed) !=
          found_before) {
    fs.swept = true;
    std::lock_guard<std::mutex> lock(s.mutex);
    uint64_t added = 0;
    for (uint64_t b = 0; b < fs.block_count; ++b) {
      const uint64_t bit = uint64_t(1) << (b & 63);
      if (!((fs.wanted[b >> 6] | fs.done[b >> 6]) & bit)) {
        fs.wanted[b >> 6] |= bit;
        ++added;
      }
    }
    if (added) {
      fs.wanted_count += added;
      fs.hint = 0;
      xps360_ss::scan_blocks_waiting.fetch_add(added,
                                               std::memory_order_relaxed);
      xps360_ss::sweeps.fetch_add(1, std::memory_order_relaxed);
      if (!fs.queued) {
        fs.queued = true;
        s.dirty.push_back(&fs);
      }
      drained = false;
    }
  }
  if (pairing && (drained || ++fs.spans_since_pair >= kPairEverySpans)) {
    Settle(s, fs, drained);
  }
  xps360_ss::scan_bytes.fetch_add(scan_limit, std::memory_order_relaxed);
  xps360_ss::scan_ns.fetch_add(
      uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now() - t0)
                   .count()),
      std::memory_order_relaxed);
}

void ThreadMain() {
  State& s = TheState();
  xe::threading::set_name("XPS360 SS radar scan");
  // Below the guest CPUs and every compile thread: it only uses idle time.
  scePthreadSetprio(
      pthread_self(),
      std::clamp(xps360_ss::radar_priority.load(std::memory_order_relaxed),
                 256, 767));
  for (;;) {
    FileState* fs = nullptr;
    uint64_t first = 0;
    uint32_t count = 0;
    bool drained = false;  // no block of this file is waiting after this span
    {
      std::unique_lock<std::mutex> lock(s.mutex);
      while (!xps360_ss::radar_stop.load(std::memory_order_relaxed) &&
             s.dirty.empty()) {
        s.cond.wait_for(lock, std::chrono::milliseconds(500));
      }
      if (xps360_ss::radar_stop.load(std::memory_order_relaxed)) {
        break;
      }
      fs = s.dirty.back();  // the file read last = what loads now
      // The first wanted block and the wanted blocks right after it.
      uint64_t b = fs->hint;
      while (b < fs->block_count &&
             !(fs->wanted[b >> 6] & (uint64_t(1) << (b & 63)))) {
        // Whole empty words at once.
        if (!(b & 63) && !fs->wanted[b >> 6]) {
          b += 64;
        } else {
          ++b;
        }
      }
      if (b >= fs->block_count) {
        fs->wanted_count = 0;
        fs->hint = 0;
        fs->queued = false;
        s.dirty.pop_back();
        continue;
      }
      first = b;
      while (count < kSpanBlocks && b < fs->block_count &&
             (fs->wanted[b >> 6] & (uint64_t(1) << (b & 63)))) {
        fs->wanted[b >> 6] &= ~(uint64_t(1) << (b & 63));
        fs->done[b >> 6] |= uint64_t(1) << (b & 63);
        ++b;
        ++count;
      }
      fs->hint = b;
      fs->wanted_count -= std::min<uint64_t>(fs->wanted_count, count);
      xps360_ss::scan_blocks_waiting.fetch_sub(count,
                                               std::memory_order_relaxed);
      if (!fs->wanted_count) {
        fs->hint = 0;
        fs->queued = false;
        s.dirty.erase(std::find(s.dirty.begin(), s.dirty.end(), fs));
        drained = true;
      }
      if (!fs->file_id) {
        fs->file_id = s.next_file_id++;
      }
    }
    ScanSpan(s, *fs, first, count, drained);
  }
  CloseFile(s);
  if (s.inflater_ready) {
    zng_inflateEnd(&s.inflater);
    s.inflater_ready = false;
  }
  xps360_ss::radar_thread_alive.store(false, std::memory_order_release);
}

// XFile::ReadInternal: |length| bytes at |offset| of |entry| were just read.
inline void NoteRead(vfs::Entry* entry, uint64_t offset, size_t length) {
  if (!xps360_ss::radar_readers.load(std::memory_order_relaxed)) {
    return;
  }
  if (!entry || !length) {
    return;
  }
  const uint64_t cap =
      xps360_ss::radar_scan_cap_bytes.load(std::memory_order_relaxed);
  if (cap && xps360_ss::scan_bytes.load(std::memory_order_relaxed) >= cap) {
    xps360_ss::reads_over_cap.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  State& s = TheState();
  std::lock_guard<std::mutex> lock(s.mutex);
  FileState* fs;
  auto it = s.files.find(entry);
  if (it != s.files.end()) {
    fs = it->second.get();
  } else {
    auto made = std::make_unique<FileState>();
    fs = made.get();
    fs->entry = entry;
    fs->size = entry->size();
    // Game data only: a read-only device whose files can be read from
    // another thread at the same time (disc image, host folder).
    const vfs::Device* device = entry->device();
    fs->skip = !device || !device->is_read_only() ||
               !device->supports_concurrent_io() || fs->size < 64 ||
               SkipByName(entry->name(), entry->path());
    if (!fs->skip) {
      fs->block_count = (fs->size + kBlock - 1) >> kBlockShift;
      fs->wanted.assign(size_t((fs->block_count + 63) >> 6), 0);
      fs->done.assign(size_t((fs->block_count + 63) >> 6), 0);
    }
    s.files.emplace(entry, std::move(made));
  }
  if (fs->skip) {
    xps360_ss::reads_refused.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  if (offset >= fs->size) {
    return;
  }
  const uint64_t first = offset >> kBlockShift;
  const uint64_t last = std::min<uint64_t>(
      (offset + length - 1) >> kBlockShift, fs->block_count - 1);
  uint64_t added = 0;
  for (uint64_t b = first; b <= last; ++b) {
    const uint64_t bit = uint64_t(1) << (b & 63);
    if ((fs->wanted[b >> 6] | fs->done[b >> 6]) & bit) {
      continue;
    }
    fs->wanted[b >> 6] |= bit;
    ++added;
  }
  if (!added) {
    return;
  }
  fs->wanted_count += added;
  fs->hint = std::min(fs->hint, first);
  xps360_ss::scan_blocks_waiting.fetch_add(added, std::memory_order_relaxed);
  if (!fs->queued) {
    fs->queued = true;
    s.dirty.push_back(fs);
  }
  if (!xps360_ss::radar_thread_alive.exchange(true,
                                              std::memory_order_acq_rel)) {
    xps360_ss::radar_stop.store(false, std::memory_order_relaxed);
    std::thread(ThreadMain).detach();
  }
  s.cond.notify_one();
}

}  // namespace xps360_ss_radar
}  // namespace kernel
}  // namespace xe