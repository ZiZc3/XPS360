// XPS360 A5: static-frame replay. Included by vulkan_command_processor.cc at
// global scope, after xps360_bugrec.inc (patch section A5).
//
// A menu, pause screen or still picture sends the same guest command stream
// every frame. When it is proven the same, the frame's draws and resolves are
// not translated and recorded again: the front buffer from the last real frame
// is presented as it is (IssueSwap runs as always), and the frame's fences and
// interrupts reach the guest as usual.
//
// Detector (no per-game settings):
//  1. Every frame, a cheap signature (render registers at the frame start, each
//     draw's type/count/index buffer/shaders, the swap address). The same as
//     1, 2 or 3 frames before (front buffers alternate) -> record.
//  2. Record frames run normally and keep, per draw/resolve, a hash of: the
//     render registers that changed since the previous draw (0x2000-0x5002,
//     every write path is covered because the register file itself is
//     compared), the draw parameters and shaders, and the CONTENT of all guest
//     memory it reads (index buffer, vertex buffers, every texture the vertex
//     and pixel shaders fetch). Memory the GPU wrote in the last 4 frames
//     (resolve targets) is not read (its content is the GPU's own output); a
//     CPU write to such a page while armed is caught by a global watch.
//  3. Armed only when every phase's record matched its previous one, the
//     frames were clean (no uber stand-ins, no skipped/held draws, no pipeline
//     compiles, no texture loads) and the PRESENTED pictures of the recorded
//     frames are byte-identical (the 6a recorder's 640x360 BC1 ring).
//  4. Armed frames hold each draw/resolve (not issued) while its hash equals the
//     record's. Fences and interrupts are held too (in order), so the guest can
//     not reuse what a held draw reads. At the swap: every hash matched and the
//     count is the same -> replay (nothing issued). Anything else - a different
//     hash, another sync packet (memory writes, waits, queries, scratch
//     write-backs), a pending CallInThread, the CP idle for ps5_a5_idle_us with
//     something held - catches up in the same frame: the held draws are issued
//     in order with the register state each one had (registers rewound to the
//     frame start and re-applied through WriteRegister, so every dirty flag is
//     set), then the held signals go out, then the frame continues normally.
//     The memory a held draw read is hashed again at the catch-up; a change
//     (the guest broke the fence rule) turns A5 off for the launch.
//  5. Every ps5_a5_check_every replays one frame is done for real and its
//     picture is compared with the replayed one; a difference returns to
//     recording, two turn A5 off for the launch.
// Default OFF since 2026-11-19 (new process: new features land off and are
// turned on one at a time after the check set). On: ps5_a5_replay = true.

#include <deque>
#include <unordered_map>

#include "xenia/base/xxhash.h"

DEFINE_bool(ps5_a5_replay, false,  // XPS360 A5 cvars
            "XPS360 A5: static-frame replay - frames proven identical to a "
            "recorded one (command stream, registers, memory read, picture) "
            "are not re-translated; the last picture is presented again. "
            "Default off (not through the check set yet): every frame is "
            "rendered.",
            "XPS360");
DEFINE_uint32(ps5_a5_check_every, 60,
              "XPS360 A5: after this many replayed frames one frame is "
              "rendered for real and its picture compared with the replayed "
              "one.",
              "XPS360");
DEFINE_uint32(ps5_a5_idle_us, 4000,
              "XPS360 A5: the command processor idle this long with held "
              "draws/fences = the guest may be waiting: catch up.",
              "XPS360");
DEFINE_uint32(ps5_a5_hash_mb, 64,
              "XPS360 A5: most guest memory (MiB) hashed for one frame; a "
              "frame reading more is never replayed.",
              "XPS360");

namespace xe {
namespace gpu {
namespace vulkan {
namespace xps360_a5 {

constexpr uint32_t kRegFirst = 0x2000;
constexpr uint32_t kRegEnd = uint32_t(RegisterFile::kRegisterCount);  // 0x5003
constexpr uint32_t kRegCount = kRegEnd - kRegFirst;
constexpr uint32_t kBlocks = (kRegCount + 7) / 8;
constexpr uint32_t kPadded = kBlocks * 8;
constexpr uint32_t kPages = 0x20000;  // 4 KiB pages of 512 MiB

enum Mode : uint32_t { kIdle, kRecord, kArmed, kOff };
const char* const kModeNames[] = {"idle", "recording", "armed", "off"};

enum Reason : uint32_t {
  kRegs,
  kMemory,
  kDraw,
  kMoreEvents,
  kFewerEvents,
  kSwapPtr,
  kStartRegs,
  kPacket,
  kScratch,
  kPendingFn,
  kIdleWait,
  kViz,
  kMemexport,
  kBudget,
  kUnsafeMemory,
  kCpuTouched,
  kNoShader,
  kTooMany,
  kUnclean,
  kNoEvents,
  kRecordMismatch,
  kPictureChanged,
  kCheck,
  kReasonCount
};
const char* const kReasonNames[kReasonCount] = {
    "registers differ",
    "memory read differs",
    "draw/shader differs",
    "more draws",
    "fewer draws",
    "other front buffer",
    "frame-start registers differ",
    "sync packet",
    "scratch write-back",
    "CallInThread",
    "CP idle with held work",
    "VIZ query draw",
    "memexport",
    "memory over budget",
    "memory not committed/readable",
    "CPU wrote a GPU-made page",
    "no vertex shader",
    "too many draws",
    "frame not clean (uber/skips/compiles/loads)",
    "no draws",
    "record differs from the last one",
    "pictures differ",
    "forced real frame (picture check)"};

struct Delta {
  uint32_t block;
  uint32_t v[8];
};
static_assert(sizeof(Delta) == 36, "Delta is hashed as raw bytes");

struct EvSig {
  uint64_t full, draw, regs, mem;
};

struct Event {
  uint32_t delta_first, delta_count;
  uint32_t range_first, range_count;
  xenos::PrimitiveType prim;
  uint32_t index_count;
  bool indexed, major_explicit;
  xenos::IndexFormat ib_format;
  xenos::Endian ib_endian;
  uint32_t ib_count, ib_base;
  size_t ib_length;
  Shader* vs;
  Shader* ps;
  uint32_t vs_address;
};

struct Range {
  uint32_t address, length;
  uint64_t hash;
};

struct Signal {
  uint8_t* destination;
  uint32_t physical_address;
  uint32_t value;
};

struct Record {
  bool valid = false;
  uint64_t r0 = 0;
  uint32_t swap_ptr = 0;
  std::vector<EvSig> ev;
};

struct Img {
  uint32_t frame;  // A5 frame
  int32_t slot;    // 6a ring slot, -1 none
  uint32_t meta_frame;
};

struct Check {
  Img real, replayed;
  uint32_t asked;
};

struct State {
  bool started = false;
  Mode mode = kIdle;
  uint32_t frame = 0;  // A5's swap count
  // Frame start.
  alignas(32) uint32_t r0[kPadded] = {};
  alignas(32) uint32_t shadow[kPadded] = {};
  alignas(32) uint32_t live[kPadded] = {};
  uint64_t r0_hash = 0;
  bool r0_valid = false;
  // Cheap signature.
  uint64_t cheap_draw = 0;
  uint32_t cheap_draws = 0;
  uint32_t swap_ptr = 0;
  uint64_t cheap_ring[4] = {};
  bool cheap_ok[4] = {};
  // This frame.
  bool recording = false, deferring = false, replayed = false;
  bool frame_valid = true, force_check = false, check_frame = false;
  Reason invalid_reason = kUnclean;
  Record cur;
  std::vector<Event> events;
  std::vector<Delta> deltas;
  std::vector<Range> ranges;
  std::vector<Signal> signals;
  std::unordered_map<uint64_t, uint64_t> memo;
  uint64_t hashed_bytes = 0;
  uint64_t idle_since = 0;
  uint64_t written_before = 0;
  // Records, one per phase.
  uint32_t lag = 1;
  Record rec[3];
  uint32_t streak = 0, mismatch_run = 0;
  std::deque<Img> imgs;
  Img last_img = {0, -1, 0};
  // Checks.
  std::vector<Check> checks;
  uint32_t since_check = 0, check_fails = 0;
  // Backoff after an idle catch-up.
  uint32_t backoff_until = 0, backoff_frames = 120;
  // Pages the GPU made that records read; a CPU write to one = changed.
  std::atomic<uint64_t> gpu_pages[kPages / 64];
  std::atomic<bool> gpu_pages_any{false};
  std::atomic<bool> cpu_touched{false};
  bool watch_registered = false;
  // Timing.
  uint64_t last_end = 0, last_wait = 0;
  double real_ms = 0.0, replay_ms = 0.0;
  uint32_t real_n = 0, replay_n = 0;
  // Counters (window = since the last log line).
  uint64_t replayed_total = 0, replayed_w = 0, frames_w = 0, arms = 0,
           arms_w = 0, checks_ok = 0, checks_bad = 0, catchups_w = 0,
           catchup_ticks_w = 0, hash_bytes_w = 0, hash_ticks_w = 0,
           held_events_w = 0;
  uint64_t reasons_w[kReasonCount] = {};
  uint64_t reasons[kReasonCount] = {};
  uint64_t opcodes_w[128] = {};
  double saved_ms_w = 0.0;
  std::chrono::steady_clock::time_point last_log =
      std::chrono::steady_clock::now();
  uint32_t armed_lines = 0;
};
State g;

inline uint64_t Mix(uint64_t h, uint64_t v) {
  h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
  return h * 0xBF58476D1CE4E5B9ull;
}

double TicksPerMs() {
  return double(xe::Clock::host_tick_frequency_platform()) / 1000.0;
}

// Render registers of the live file (with the 0x5003 tail) into a padded copy.
void CopyRender(const uint32_t* values, uint32_t* out) {
  std::memcpy(out, values + kRegFirst, kRegCount * sizeof(uint32_t));
  std::memset(out + kRegCount, 0, (kPadded - kRegCount) * sizeof(uint32_t));
}

// The render-register blocks that differ from |shadow| go to |out| and into
// the shadow.
__attribute__((target("avx2"))) void Diff(const uint32_t* values,
                                          uint32_t* shadow,
                                          std::vector<Delta>& out) {
  const uint32_t* src = values + kRegFirst;
  for (uint32_t b = 0; b + 1 < kBlocks; ++b) {
    const __m256i a =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + b * 8));
    const __m256i s =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(shadow + b * 8));
    if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(a, s)) != -1) {
      Delta& d = out.emplace_back();
      d.block = b;
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(d.v), a);
      _mm256_store_si256(reinterpret_cast<__m256i*>(shadow + b * 8), a);
    }
  }
  // The last block: kRegCount % 8 live dwords, the rest zero.
  const uint32_t b = kBlocks - 1;
  uint32_t tail[8] = {};
  std::memcpy(tail, src + b * 8, (kRegCount - b * 8) * sizeof(uint32_t));
  if (std::memcmp(tail, shadow + b * 8, sizeof(tail))) {
    Delta& d = out.emplace_back();
    d.block = b;
    std::memcpy(d.v, tail, sizeof(tail));
    std::memcpy(shadow + b * 8, tail, sizeof(tail));
  }
}

void MarkGpuPages(uint32_t address, uint32_t length) {
  const uint32_t first = address >> 12;
  const uint32_t last = std::min<uint32_t>((address + length - 1) >> 12,
                                           kPages - 1);
  for (uint32_t p = first; p <= last; ++p) {
    g.gpu_pages[p >> 6].fetch_or(uint64_t(1) << (p & 63),
                                 std::memory_order_relaxed);
  }
  g.gpu_pages_any.store(true, std::memory_order_relaxed);
}

void ClearGpuPages() {
  if (!g.gpu_pages_any.load(std::memory_order_relaxed)) {
    return;
  }
  for (auto& w : g.gpu_pages) {
    w.store(0, std::memory_order_relaxed);
  }
  g.gpu_pages_any.store(false, std::memory_order_relaxed);
}

// Any thread, under the global lock: a watched range was invalidated.
void GlobalWatch(const xe::global_unique_lock_type& global_lock, void* context,
                 uint32_t address_first, uint32_t address_last,
                 bool invalidated_by_gpu) {
  if (invalidated_by_gpu || !g.gpu_pages_any.load(std::memory_order_relaxed)) {
    return;
  }
  uint32_t first = (address_first & 0x1FFFFFFF) >> 12;
  uint32_t last = std::min<uint32_t>((address_last & 0x1FFFFFFF) >> 12,
                                     kPages - 1);
  for (uint32_t p = first; p <= last; ++p) {
    if ((g.gpu_pages[p >> 6].load(std::memory_order_relaxed) >> (p & 63)) &
        1) {
      g.cpu_touched.store(true, std::memory_order_relaxed);
      return;
    }
  }
}

// Picture compare of two 6a ring slots: 1 same, 0 not finished yet, -1 not
// usable (no slot / overwritten / frozen), -2 different.
int ComparePictures(const Img& a, const Img& b, uint64_t completed) {
  namespace r = xps360_6a;
  if (!r::g.ok || a.slot < 0 || b.slot < 0 ||
      r::g.frozen.load(std::memory_order_acquire)) {
    return -1;
  }
  const r::Meta& ma = r::g.meta[a.slot];
  const r::Meta& mb = r::g.meta[b.slot];
  if (ma.frame != a.meta_frame || mb.frame != b.meta_frame) {
    return -1;
  }
  if (ma.submission > completed || mb.submission > completed) {
    return 0;
  }
  if (ma.w != mb.w || ma.h != mb.h || !ma.w || !ma.h) {
    return -2;
  }
  r::Invalidate(uint32_t(a.slot));
  r::Invalidate(uint32_t(b.slot));
  const size_t bytes = size_t(ma.w / 4) * (ma.h / 4) * 8;
  return std::memcmp(r::g.mapped + size_t(a.slot) * r::kSlotBytes,
                     r::g.mapped + size_t(b.slot) * r::kSlotBytes, bytes)
             ? -2
             : 1;
}

bool CleanSlot(const Img& img) {
  namespace r = xps360_6a;
  if (!r::g.ok || img.slot < 0) {
    return false;
  }
  const r::Meta& m = r::g.meta[img.slot];
  return m.frame == img.meta_frame && !m.uber && !m.incomplete && !m.held &&
         !m.pipes && !m.textures;
}

bool SameRecord(const Record& a, const Record& b) {
  if (!a.valid || !b.valid || a.r0 != b.r0 || a.swap_ptr != b.swap_ptr ||
      a.ev.size() != b.ev.size()) {
    return false;
  }
  for (size_t i = 0; i < a.ev.size(); ++i) {
    if (a.ev[i].full != b.ev[i].full) {
      return false;
    }
  }
  return true;
}

}  // namespace xps360_a5

// -------------------------------------------------------------------------
// GPU thread hooks.

void VulkanCommandProcessor::Xps360A5Fail(uint32_t reason) {
  namespace a5 = xps360_a5;
  if (a5::g.deferring) {
    Xps360A5Sync(reason);
    return;
  }
  if (a5::g.recording && a5::g.frame_valid) {
    a5::g.frame_valid = false;
    a5::g.invalid_reason = a5::Reason(reason);
  }
  xps360_a5_watch_ = false;
}

uint64_t VulkanCommandProcessor::Xps360A5HashRange(uint32_t address,
                                                   uint32_t length,
                                                   uint32_t* fail) {
  namespace a5 = xps360_a5;
  auto& g = a5::g;
  if (!length || *fail) {
    return 0;
  }
  address &= 0x1FFFFFFF;
  if (uint64_t(address) + length > 0x20000000) {
    length = 0x20000000 - address;
  }
  const uint64_t key = (uint64_t(address) << 32) | length;
  auto it = g.memo.find(key);
  if (it != g.memo.end()) {
    return it->second;
  }
  uint64_t hash;
  if (Xps360GpuWroteRecently(address, length, 4)) {
    // GPU output (a resolve target): not read here - an unsubmitted resolve
    // would make the read watch wait for this thread. Its content is the
    // frame's own work; a CPU write to it is caught by the global watch.
    a5::MarkGpuPages(address, length);
    hash = a5::Mix(0x6770A5ull, key);
  } else {
    if (WritableGuestRangeLength(address, length) != length) {
      *fail = a5::kUnsafeMemory;
      return 0;
    }
    if (g.hashed_bytes + length >
        uint64_t(cvars::ps5_a5_hash_mb) * 1024 * 1024) {
      *fail = a5::kBudget;
      return 0;
    }
    const uint64_t t0 = xps360_stats::Ticks();
    hash = XXH3_64bits(memory_->TranslatePhysical(address), length);
    g.hash_ticks_w += xps360_stats::Ticks() - t0;
    g.hashed_bytes += length;
    g.hash_bytes_w += length;
    if (g.deferring) {
      g.ranges.push_back({address, length, hash});
    }
  }
  g.memo.emplace(key, hash);
  return hash;
}

bool VulkanCommandProcessor::Xps360A5DeferDraw(
    uint32_t viz_query_condition, xenos::PrimitiveType prim_type,
    uint32_t index_count, IndexBufferInfo* index_buffer_info,
    bool major_mode_explicit) {
  namespace a5 = xps360_a5;
  auto& g = a5::g;
  Shader* vs = active_vertex_shader_;
  Shader* ps = active_pixel_shader_;
  // Cheap signature (every frame).
  {
    uint64_t h = g.cheap_draw;
    h = a5::Mix(h, uint64_t(prim_type) | (uint64_t(index_count) << 8) |
                       (uint64_t(viz_query_condition) << 40));
    if (index_buffer_info) {
      h = a5::Mix(h, (uint64_t(index_buffer_info->guest_base) << 32) |
                         uint32_t(index_buffer_info->length));
    }
    h = a5::Mix(h, reinterpret_cast<uintptr_t>(vs));
    h = a5::Mix(h, reinterpret_cast<uintptr_t>(ps));
    g.cheap_draw = h;
    ++g.cheap_draws;
  }
  if (!xps360_a5_watch_) {
    return false;
  }
  g.idle_since = 0;
  const RegisterFile& regs = *register_file_;
  if ((viz_query_condition & 0x100) || draw_util::IsVIZSurveyDraw(regs)) {
    Xps360A5Fail(a5::kViz);
    return false;
  }
  if (!vs) {
    Xps360A5Fail(a5::kNoShader);
    return false;
  }
  if (g.cpu_touched.load(std::memory_order_relaxed)) {
    Xps360A5Fail(a5::kCpuTouched);
    return false;
  }
  if (g.cur.ev.size() >= 30000) {
    Xps360A5Fail(a5::kTooMany);
    return false;
  }
  pipeline_cache_->AnalyzeShaderUcode(*vs);
  if (ps) {
    pipeline_cache_->AnalyzeShaderUcode(*ps);
  }
  if (vs->memexport_eM_written() || (ps && ps->memexport_eM_written())) {
    Xps360A5Fail(a5::kMemexport);
    return false;
  }
  // Registers: what changed since the previous draw.
  const uint32_t delta_first = uint32_t(g.deltas.size());
  a5::Diff(regs.values, g.shadow, g.deltas);
  const uint32_t delta_count = uint32_t(g.deltas.size()) - delta_first;
  const uint64_t regs_hash =
      delta_count ? XXH3_64bits(&g.deltas[delta_first],
                                delta_count * sizeof(a5::Delta))
                  : 0xA5A5A5A5ull;
  // Draw parameters and shaders.
  uint64_t draw_hash = a5::Mix(0xD4A3, uint64_t(prim_type) |
                                            (uint64_t(index_count) << 8) |
                                            (uint64_t(major_mode_explicit) << 40));
  if (index_buffer_info) {
    draw_hash = a5::Mix(draw_hash, (uint64_t(index_buffer_info->guest_base) << 32) |
                                       uint32_t(index_buffer_info->length));
    draw_hash = a5::Mix(draw_hash,
                        uint64_t(index_buffer_info->format) |
                            (uint64_t(index_buffer_info->endianness) << 8) |
                            (uint64_t(index_buffer_info->count) << 16));
  }
  draw_hash = a5::Mix(draw_hash, reinterpret_cast<uintptr_t>(vs));
  draw_hash = a5::Mix(draw_hash, reinterpret_cast<uintptr_t>(ps));
  draw_hash = a5::Mix(draw_hash, active_vertex_shader_ucode_address_);
  // Memory it reads, by content.
  const uint32_t range_first = uint32_t(g.ranges.size());
  uint32_t fail = 0;
  uint64_t mem = 0x3E3;
  if (index_buffer_info) {
    mem = a5::Mix(mem, Xps360A5HashRange(index_buffer_info->guest_base,
                                         uint32_t(index_buffer_info->length),
                                         &fail));
  }
  for (const Shader::VertexBinding& binding : vs->vertex_bindings()) {
    const xenos::xe_gpu_vertex_fetch_t fetch =
        regs.GetVertexFetch(binding.fetch_constant);
    if (fetch.type != xenos::FetchConstantType::kVertex) {
      mem = a5::Mix(mem, fetch.dword_0 ^ (uint64_t(fetch.dword_1) << 32));
      continue;
    }
    mem = a5::Mix(mem, Xps360A5HashRange(fetch.address << 2, fetch.size << 2,
                                         &fail));
  }
  for (Shader* shader : {vs, ps}) {
    if (!shader) {
      continue;
    }
    for (const Shader::TextureBinding& binding : shader->texture_bindings()) {
      const xenos::xe_gpu_texture_fetch_t fetch =
          regs.GetTextureFetch(binding.fetch_constant);
      if (fetch.type != xenos::FetchConstantType::kTexture) {
        mem = a5::Mix(mem, fetch.dword_0);
        continue;
      }
      uint32_t base_address, base_size, mips_address, mips_size;
      TextureCache::Xps360FetchRanges(fetch, &base_address, &base_size,
                                      &mips_address, &mips_size);
      mem = a5::Mix(mem, Xps360A5HashRange(base_address, base_size, &fail));
      mem = a5::Mix(mem, Xps360A5HashRange(mips_address, mips_size, &fail));
    }
  }
  if (fail) {
    Xps360A5Fail(fail);
    return false;
  }
  a5::EvSig sig;
  sig.draw = draw_hash;
  sig.regs = regs_hash;
  sig.mem = mem;
  sig.full = a5::Mix(a5::Mix(draw_hash, regs_hash), mem);
  const size_t index = g.cur.ev.size();
  g.cur.ev.push_back(sig);
  if (!g.deferring) {
    return false;  // recording: drawn normally
  }
  const a5::Record& ref = g.rec[g.frame % g.lag];
  if (index >= ref.ev.size()) {
    Xps360A5Sync(a5::kMoreEvents);
    return false;
  }
  const a5::EvSig& r = ref.ev[index];
  if (r.full != sig.full) {
    Xps360A5Sync(r.draw != sig.draw   ? a5::kDraw
                 : r.regs != sig.regs ? a5::kRegs
                                      : a5::kMemory);
    return false;
  }
  a5::Event& e = g.events.emplace_back();
  e.delta_first = delta_first;
  e.delta_count = delta_count;
  e.range_first = range_first;
  e.range_count = uint32_t(g.ranges.size()) - range_first;
  e.prim = prim_type;
  e.index_count = index_count;
  e.indexed = index_buffer_info != nullptr;
  e.major_explicit = major_mode_explicit;
  if (index_buffer_info) {
    e.ib_format = index_buffer_info->format;
    e.ib_endian = index_buffer_info->endianness;
    e.ib_count = index_buffer_info->count;
    e.ib_base = index_buffer_info->guest_base;
    e.ib_length = index_buffer_info->length;
  }
  e.vs = vs;
  e.ps = ps;
  e.vs_address = active_vertex_shader_ucode_address_;
  return true;
}

void VulkanCommandProcessor::Xps360A5Packet(uint32_t opcode) {
  namespace a5 = xps360_a5;
  switch (opcode) {
    case xenos::PM4_NOP:
    case xenos::PM4_INDIRECT_BUFFER:
    case xenos::PM4_DRAW_INDX:
    case xenos::PM4_DRAW_INDX_2:
    case xenos::PM4_SET_CONSTANT:
    case xenos::PM4_SET_CONSTANT2:
    case xenos::PM4_SET_SHADER_CONSTANTS:
    case xenos::PM4_LOAD_ALU_CONSTANT:
    case xenos::PM4_IM_LOAD:
    case xenos::PM4_IM_LOAD_IMMEDIATE:
    case xenos::PM4_INVALIDATE_STATE:
    case xenos::PM4_SET_BIN_MASK_LO:
    case xenos::PM4_SET_BIN_MASK_HI:
    case xenos::PM4_SET_BIN_SELECT_LO:
    case xenos::PM4_SET_BIN_SELECT_HI:
    case xenos::PM4_SET_BIN_MASK:
    case xenos::PM4_SET_BIN_SELECT:
    case xenos::PM4_CONTEXT_UPDATE:
    case xenos::PM4_WAIT_IB_PFD_COMPLETE:
    case xenos::PM4_REG_RMW:
    case xenos::PM4_EVENT_WRITE:
    case xenos::PM4_EVENT_WRITE_SHD:  // held while deferring
    case xenos::PM4_INTERRUPT:        // held while deferring
    case xenos::PM4_XE_SWAP:          // the decision (Xps360A5SwapBegin)
      a5::g.idle_since = 0;
      return;
    default:
      ++a5::g.opcodes_w[opcode & 127];
      Xps360A5Fail(a5::kPacket);
      return;
  }
}

void VulkanCommandProcessor::Xps360A5SyncPoint(uint32_t why) {
  Xps360A5Fail(why == 1 ? xps360_a5::kScratch : xps360_a5::kPendingFn);
}

bool VulkanCommandProcessor::Xps360A5HoldSignal(const HeldGuestSignal& signal) {
  namespace a5 = xps360_a5;
  if (!a5::g.deferring) {
    return false;
  }
  a5::g.signals.push_back(
      {signal.destination, signal.physical_address, signal.value});
  return true;
}

void VulkanCommandProcessor::Xps360A5Idle() {
  namespace a5 = xps360_a5;
  auto& g = a5::g;
  if (!g.deferring || (g.events.empty() && g.signals.empty())) {
    return;
  }
  const uint64_t now = xps360_stats::Ticks();
  if (!g.idle_since) {
    g.idle_since = now;
    return;
  }
  if (double(now - g.idle_since) >=
      double(cvars::ps5_a5_idle_us) * a5::TicksPerMs() / 1000.0) {
    Xps360A5Sync(a5::kIdleWait);
    // Something in this scene waits on its fences mid-frame: back off.
    g.backoff_until = g.frame + g.backoff_frames;
    g.backoff_frames = std::min<uint32_t>(g.backoff_frames * 2, 1800);
  }
}

void VulkanCommandProcessor::Xps360A5ReleaseSignals(bool after_catch_up) {
  namespace a5 = xps360_a5;
  auto& g = a5::g;
  for (const a5::Signal& s : g.signals) {
    if (after_catch_up) {
      // As the packets would have: resolves before the fence go out first.
      if (s.destination) {
        Xps360SubmitResolvesForGuestFence();
      } else {
        SubmitResolvesForGuestSync();
      }
    }
    HeldGuestSignal held;
    held.destination = s.destination;
    held.physical_address = s.physical_address;
    held.value = s.value;
    HoldOrPerformGuestSignal(held);
  }
  g.signals.clear();
}

void VulkanCommandProcessor::Xps360A5SetRenderRegisters(const uint32_t* src) {
  uint32_t* values = register_file_->values;
  for (uint32_t i = 0; i < xps360_a5::kRegCount; ++i) {
    if (values[xps360_a5::kRegFirst + i] != src[i]) {
      VulkanCommandProcessor::WriteRegister(xps360_a5::kRegFirst + i, src[i]);
    }
  }
}

void VulkanCommandProcessor::Xps360A5CatchUp() {
  namespace a5 = xps360_a5;
  auto& g = a5::g;
  if (g.events.empty()) {
    return;
  }
  const uint64_t t0 = xps360_stats::Ticks();
  // The memory the held draws read must still be what they hashed.
  {
    uint64_t bad = 0;
    for (const a5::Range& r : g.ranges) {
      if (XXH3_64bits(memory_->TranslatePhysical(r.address), r.length) !=
          r.hash) {
        ++bad;
      }
    }
    if (bad) {
      XELOGW("XPS360 A5: {} memory range(s) a held draw read changed before "
             "the catch-up (the guest did not wait for the fence) - A5 off "
             "for this launch",
             bad);
      g.mode = a5::kOff;
    }
  }
  uint32_t* values = register_file_->values;
  a5::CopyRender(values, g.live);
  Shader* live_vs = active_vertex_shader_;
  Shader* live_ps = active_pixel_shader_;
  const uint32_t live_vs_address = active_vertex_shader_ucode_address_;
  Xps360A5SetRenderRegisters(g.r0);
  for (const a5::Event& e : g.events) {
    for (uint32_t k = 0; k < e.delta_count; ++k) {
      const a5::Delta& d = g.deltas[e.delta_first + k];
      for (uint32_t j = 0; j < 8; ++j) {
        const uint32_t index = a5::kRegFirst + d.block * 8 + j;
        if (index >= a5::kRegEnd) {
          break;
        }
        if (values[index] != d.v[j]) {
          VulkanCommandProcessor::WriteRegister(index, d.v[j]);
        }
      }
    }
    active_vertex_shader_ = e.vs;
    active_pixel_shader_ = e.ps;
    active_vertex_shader_ucode_address_ = e.vs_address;
    IndexBufferInfo ibi;
    if (e.indexed) {
      ibi.format = e.ib_format;
      ibi.endianness = e.ib_endian;
      ibi.count = e.ib_count;
      ibi.guest_base = e.ib_base;
      ibi.length = e.ib_length;
    }
    if (PrepareVIZDraw(0)) {
      IssueDraw(e.prim, e.index_count, e.indexed ? &ibi : nullptr,
                e.major_explicit);
      viz_draw_predicate_ = {};
    }
  }
  Xps360A5SetRenderRegisters(g.live);
  active_vertex_shader_ = live_vs;
  active_pixel_shader_ = live_ps;
  active_vertex_shader_ucode_address_ = live_vs_address;
  g.held_events_w += g.events.size();
  g.events.clear();
  ++g.catchups_w;
  g.catchup_ticks_w += xps360_stats::Ticks() - t0;
}

void VulkanCommandProcessor::Xps360A5Sync(uint32_t reason) {
  namespace a5 = xps360_a5;
  auto& g = a5::g;
  if (!g.deferring) {
    return;
  }
  g.deferring = false;
  xps360_a5_deferring_ = false;
  xps360_a5_watch_ = false;
  ++g.reasons_w[reason];
  ++g.reasons[reason];
  Xps360A5CatchUp();
  Xps360A5ReleaseSignals(true);
  if (reason == a5::kCheck) {
    g.check_frame = true;
  } else if (g.mode == a5::kArmed) {
    g.mode = a5::kIdle;
  }
}

void VulkanCommandProcessor::Xps360A5SwapBegin(uint32_t frontbuffer_ptr) {
  namespace a5 = xps360_a5;
  auto& g = a5::g;
  g.swap_ptr = frontbuffer_ptr;
  g.cur.swap_ptr = frontbuffer_ptr;
  g.written_before = xps360_6a::g.ok
                         ? xps360_6a::g.written.load(std::memory_order_acquire)
                         : 0;
  if (!g.deferring) {
    return;
  }
  const a5::Record& ref = g.rec[g.frame % g.lag];
  uint32_t reason = a5::kReasonCount;
  if (g.cur.ev.size() < ref.ev.size()) {
    reason = a5::kFewerEvents;
  } else if (frontbuffer_ptr != ref.swap_ptr) {
    reason = a5::kSwapPtr;
  } else if (g.cpu_touched.load(std::memory_order_relaxed)) {
    reason = a5::kCpuTouched;
  } else if (g.force_check) {
    reason = a5::kCheck;
  }
  if (reason != a5::kReasonCount) {
    Xps360A5Sync(reason);
    return;
  }
  // Replay: nothing of this frame is issued; the last picture stays.
  g.replayed = true;
  g.deferring = false;
  xps360_a5_deferring_ = false;
  xps360_a5_watch_ = false;
  g.events.clear();
  Xps360A5ReleaseSignals(false);
}

void VulkanCommandProcessor::Xps360A5SwapEnd() {
  namespace a5 = xps360_a5;
  namespace r6 = xps360_6a;
  auto& g = a5::g;
  const double tpm = a5::TicksPerMs();
  xps360_s5::Report();  // XPS360 S5 meter (xps360_s5_meter.inc)
  if (!g.started) {
    g.started = true;
    const bool split = cvars::ps5_gpu_split != 0;
    if (!cvars::ps5_a5_replay || split || !cvars::ps5_bugrec) {
      g.mode = a5::kOff;
      XELOGI("XPS360 A5 static-frame replay OFF ({})",
             !cvars::ps5_a5_replay ? "ps5_a5_replay = false"
             : split               ? "ps5_gpu_split is on"
                                   : "needs the 6a picture ring, ps5_bugrec = false");
    } else {
      if (shared_memory_ && !g.watch_registered) {
        shared_memory_->RegisterGlobalWatch(&a5::GlobalWatch, nullptr);
        g.watch_registered = true;
      }
      XELOGI("XPS360 A5 static-frame replay ON: identical frames (stream, "
             "registers, memory read, picture) are not re-rendered; real "
             "frame every {} replays, idle catch-up {} us, hash budget {} MiB "
             "(off: ps5_a5_replay = false)",
             cvars::ps5_a5_check_every, cvars::ps5_a5_idle_us,
             cvars::ps5_a5_hash_mb);
    }
  }
  if (g.mode == a5::kOff) {
    g.deferring = g.recording = false;
    xps360_a5_hook_ = xps360_a5_watch_ = xps360_a5_deferring_ = false;
    return;
  }
  // GPU-thread busy time of the frame that just ended.
  const uint64_t now = xps360_stats::Ticks();
  const uint64_t wait = xps360_stats::cp_wait_ticks.load(std::memory_order_relaxed);
  double busy_ms = 0.0;
  if (g.last_end) {
    const uint64_t span = now - g.last_end, waited = wait - g.last_wait;
    busy_ms = span > waited ? double(span - waited) / tpm : 0.0;
  }
  g.last_end = now;
  g.last_wait = wait;
  // The 6a ring slot of this frame's presented picture.
  a5::Img img = {g.frame, -1, 0};
  if (r6::g.ok) {
    const uint64_t w = r6::g.written.load(std::memory_order_acquire);
    if (w == g.written_before + 1) {
      img.slot = int32_t((w - 1) % r6::g.slots);
      img.meta_frame = r6::g.meta[img.slot].frame;
    }
  }
  const bool clean = a5::CleanSlot(img);
  const uint32_t f = g.frame;
  ++g.frames_w;
  if (g.replayed) {
    ++g.replayed_total;
    ++g.replayed_w;
    ++g.since_check;
    g.replay_ms = g.replay_n ? g.replay_ms * 0.95 + busy_ms * 0.05 : busy_ms;
    ++g.replay_n;
    if (g.real_n) {
      g.saved_ms_w += std::max(0.0, g.real_ms - busy_ms);
    }
  } else if (g.recording || g.check_frame) {
    g.real_ms = g.real_n ? g.real_ms * 0.9 + busy_ms * 0.1 : busy_ms;
    ++g.real_n;
  }
  // Picture checks waiting for their GPU work.
  if (!g.checks.empty()) {
    const uint64_t completed = GetCompletedSubmission();
    for (size_t i = 0; i < g.checks.size();) {
      a5::Check& c = g.checks[i];
      const int res = a5::ComparePictures(c.real, c.replayed, completed);
      if (res == 0 && f - c.asked < 60) {
        ++i;
        continue;
      }
      if (res == 1) {
        ++g.checks_ok;
      } else if (res == -2) {
        ++g.checks_bad;
        ++g.check_fails;
        ++g.reasons_w[a5::kPictureChanged];
        ++g.reasons[a5::kPictureChanged];
        XELOGW("XPS360 A5: the real frame {} looks different from the "
               "replayed frame {} - back to recording ({} of 2)",
               c.real.frame, c.replayed.frame, g.check_fails);
        if (g.mode != a5::kOff) {
          g.mode = g.check_fails >= 2 ? a5::kOff : a5::kIdle;
          if (g.mode == a5::kOff) {
            XELOGW("XPS360 A5 off for this launch: two picture checks failed");
          }
        }
      }
      g.checks.erase(g.checks.begin() + i);
    }
  }
  // This frame's outcome.
  if (g.mode == a5::kRecord && g.recording) {
    a5::Record& cur = g.cur;
    cur.valid = g.frame_valid && !cur.ev.empty() && clean &&
                !g.cpu_touched.load(std::memory_order_relaxed);
    if (!cur.valid) {
      const a5::Reason why = !g.frame_valid ? g.invalid_reason
                             : cur.ev.empty() ? a5::kNoEvents
                             : !clean         ? a5::kUnclean
                                              : a5::kCpuTouched;
      ++g.reasons_w[why];
      ++g.reasons[why];
      g.mode = a5::kIdle;
      // A scene that can't be replayed (sync packets, memexport, ...) is not
      // recorded again at once; a passing reason (compiles, loads) retries
      // soon.
      if (why == a5::kUnclean || why == a5::kNoEvents) {
        g.backoff_until = f + 30;
      } else {
        g.backoff_until = f + g.backoff_frames;
        g.backoff_frames = std::min<uint32_t>(g.backoff_frames * 2, 1800);
      }
    } else {
      a5::Record& prev = g.rec[f % g.lag];
      if (prev.valid) {
        if (a5::SameRecord(prev, cur)) {
          ++g.streak;
          g.mismatch_run = 0;
        } else {
          g.streak = 0;
          ++g.reasons_w[a5::kRecordMismatch];
          ++g.reasons[a5::kRecordMismatch];
          if (++g.mismatch_run >= 3) {
            g.mode = a5::kIdle;
            g.backoff_until = f + 30;
          }
        }
      }
      prev = std::move(cur);
      g.imgs.push_back(img);
      while (g.imgs.size() > 8) {
        g.imgs.pop_front();
      }
      // Armed: each phase matched its previous record, and the pictures of
      // the last lag+1 recorded frames (consecutive) are identical.
      if (g.mode == a5::kRecord && g.streak >= g.lag &&
          g.imgs.size() >= g.lag + 1) {
        const uint64_t completed = GetCompletedSubmission();
        const size_t n = g.lag + 1, base = g.imgs.size() - n;
        int verdict = 1;
        for (size_t k = base + 1; k < g.imgs.size() && verdict == 1; ++k) {
          const a5::Img& a = g.imgs[k - 1];
          const a5::Img& b = g.imgs[k];
          if (b.frame != a.frame + 1) {
            verdict = -1;
            break;
          }
          verdict = a5::ComparePictures(a, b, completed);
        }
        if (verdict == -2) {
          ++g.reasons_w[a5::kPictureChanged];
          ++g.reasons[a5::kPictureChanged];
          g.mode = a5::kIdle;
        } else if (verdict == 1) {
          g.mode = a5::kArmed;
          g.since_check = 0;
          g.backoff_frames = 120;
          ++g.arms;
          ++g.arms_w;
          if (++g.armed_lines <= 16) {
            XELOGI("XPS360 A5 armed: frame {}, front buffers {}, {} draws + "
                   "resolves a frame, {} recorded frames identical (stream, "
                   "registers, memory, picture)",
                   f, g.lag, g.rec[f % g.lag].ev.size(), g.streak + g.lag);
          }
        }
        // 0 / -1: pictures not ready or not usable yet - keep recording.
      }
    }
  } else if (g.mode == a5::kArmed && g.check_frame) {
    // A forced real frame that matched its record: compare its picture with
    // the last replayed one.
    if (clean && g.last_img.slot >= 0) {
      g.checks.push_back({img, g.last_img, f});
      g.since_check = 0;
    } else {
      g.since_check = cvars::ps5_a5_check_every;  // try again next frame
    }
    g.cur.valid = true;
    g.rec[f % g.lag] = std::move(g.cur);
  }
  g.last_img = img;
  // Cheap signature of this frame.
  g.cheap_ring[f & 3] = a5::Mix(a5::Mix(g.r0_hash, g.cheap_draw),
                                (uint64_t(g.cheap_draws) << 32) | g.swap_ptr);
  g.cheap_ok[f & 3] = g.r0_valid && clean && g.cheap_draws;
  // Next frame.
  g.frame = f + 1;
  const uint32_t* values = register_file_->values;
  g.r0_hash = XXH3_64bits(values + a5::kRegFirst,
                          a5::kRegCount * sizeof(uint32_t));
  g.r0_valid = true;
  g.cheap_draw = 0;
  g.cheap_draws = 0;
  g.frame_valid = true;
  g.invalid_reason = a5::kUnclean;
  g.cur = a5::Record();
  g.events.clear();
  g.deltas.clear();
  g.ranges.clear();
  g.memo.clear();
  g.hashed_bytes = 0;
  g.idle_since = 0;
  g.replayed = false;
  g.check_frame = false;
  g.force_check = false;
  if (g.mode == a5::kIdle && g.frame >= g.backoff_until &&
      g.cheap_ok[f & 3]) {
    for (uint32_t lag = 1; lag <= 3; ++lag) {
      const uint32_t o = (f - lag) & 3;
      if (f >= lag && g.cheap_ok[o] && g.cheap_ring[o] == g.cheap_ring[f & 3]) {
        g.mode = a5::kRecord;
        g.lag = lag;
        for (a5::Record& rec : g.rec) {
          rec = a5::Record();
        }
        g.streak = 0;
        g.mismatch_run = 0;
        g.imgs.clear();
        a5::ClearGpuPages();
        g.cpu_touched.store(false, std::memory_order_relaxed);
        break;
      }
    }
  }
  bool defer = false;
  if (g.mode == a5::kArmed) {
    const a5::Record& ref = g.rec[g.frame % g.lag];
    if (ref.valid && ref.r0 == g.r0_hash) {
      defer = true;
      g.force_check = g.since_check >= cvars::ps5_a5_check_every;
    } else {
      ++g.reasons_w[a5::kStartRegs];
      ++g.reasons[a5::kStartRegs];
      g.mode = a5::kIdle;
    }
  }
  const bool record = g.mode == a5::kRecord;
  if (trace_writer_.is_open()) {
    defer = false;
  }
  if (record || defer) {
    a5::CopyRender(values, g.r0);
    std::memcpy(g.shadow, g.r0, sizeof(g.shadow));
    g.cur.r0 = g.r0_hash;
  }
  g.recording = record && !trace_writer_.is_open();
  g.deferring = defer;
  xps360_a5_hook_ = g.mode != a5::kOff;
  xps360_a5_watch_ = g.recording || defer;
  xps360_a5_deferring_ = defer;
  // Every 10 s with something to say.
  const auto t = std::chrono::steady_clock::now();
  if (t - g.last_log >= std::chrono::seconds(10)) {
    g.last_log = t;
    uint64_t any = g.replayed_w + g.arms_w + g.catchups_w;
    for (uint64_t n : g.reasons_w) any += n;
    if (any) {
      std::string reasons, ops;
      for (uint32_t k = 0; k < a5::kReasonCount; ++k) {
        if (g.reasons_w[k]) {
          reasons += fmt::format(" {} x{};", a5::kReasonNames[k], g.reasons_w[k]);
        }
      }
      for (uint32_t k = 0; k < 128; ++k) {
        if (g.opcodes_w[k]) {
          ops += fmt::format(" 0x{:02X} x{};", k, g.opcodes_w[k]);
        }
      }
      XELOGI(
          "XPS360 A5 replay: last 10 s {} of {} frames replayed (launch {}), "
          "armed {}x, picture checks {} ok / {} different (launch); GPU thread "
          "a frame: real {:.2f} ms, replayed {:.2f} ms -> saved ~{:.0f} ms of "
          "GPU-thread time; hashed {:.1f} MiB in {:.1f} ms; catch-ups {} ({} "
          "held draws, {:.1f} ms); now {} (front buffers {})",
          g.replayed_w, g.frames_w, g.replayed_total, g.arms_w, g.checks_ok,
          g.checks_bad, g.real_ms, g.replay_ms, g.saved_ms_w,
          double(g.hash_bytes_w) / (1024.0 * 1024.0),
          double(g.hash_ticks_w) / tpm, g.catchups_w, g.held_events_w,
          double(g.catchup_ticks_w) / tpm, a5::kModeNames[g.mode], g.lag);
      if (!reasons.empty() || !ops.empty()) {
        XELOGI("XPS360 A5 not replayed / fell back:{}{}{}", reasons,
               ops.empty() ? "" : " | sync packets (opcode):", ops);
      }
    }
    g.replayed_w = g.frames_w = g.arms_w = g.catchups_w = g.catchup_ticks_w =
        g.hash_bytes_w = g.hash_ticks_w = g.held_events_w = 0;
    g.saved_ms_w = 0.0;
    std::memset(g.reasons_w, 0, sizeof(g.reasons_w));
    std::memset(g.opcodes_w, 0, sizeof(g.opcodes_w));
  }
}

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe
