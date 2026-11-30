/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 ds2 (2026-11-22): IssueDraw in two stages on two threads            *
 * (ps5_ds2_split, OFF by default).                                           *
 *                                                                            *
 * Stage 1 = the GPU Commands thread, as before: PM4, registers, draw        *
 * classification, shaders / pipelines, render targets, textures (the        *
 * texture cache, memory watches and shared memory stay single-owner here),   *
 * system constant VALUES, and UpdateBindings steps 1-4 (constant-buffer      *
 * dirty bits, texture-set validity, the image views + samplers of the sets   *
 * to write). Instead of steps 5-6 it writes one compact record into a        *
 * lock-free single-producer / single-consumer ring and one placeholder       *
 * command (kXps360Ds2) into the deferred command buffer, where the binds    *
 * used to be recorded.                                                       *
 *                                                                            *
 * Stage 2 = a worker thread (mode 2) or the same thread right away (mode 1):  *
 * per record, in order: (with ps5_ds2_constants) the constant-buffer         *
 * uploads from the record's payloads (uniform buffer pool), the constants    *
 * set, the texture-set reuse lookups (5k / pdc), the transient set           *
 * allocations, vkUpdateDescriptorSets, and the vkCmdBindDescriptorSets       *
 * arguments, written to the record's Out (a stable per-submission arena).    *
 * The deferred command buffer replays the Out at the placeholder: the same   *
 * calls at the same place in the stream as before.                           *
 *                                                                            *
 * Ownership while the split is on (who may touch what):                      *
 *   stage 1 only: register file, texture cache + memory watches, shared      *
 *     memory, render targets, pipelines, deferred command buffer, queries,   *
 *     memexport, fences / interrupts, the dirty / validity / bound bits,     *
 *     current_graphics_descriptor_sets_ for set 0 (shared memory) and the    *
 *     bindless pixel set.                                                    *
 *   stage 2 only: the transient descriptor allocators (constants + texture   *
 *     sets), their free / used lists, the 5k / pdc set reuse table, the      *
 *     handles of the sets it produces (S2State::latest), and with            *
 *     ps5_ds2_constants the uniform buffer pool, the constant buffer infos   *
 *     and dynamic offsets.                                                   *
 *   Changed only while the ring is drained: frame_current_ / frame_open_,    *
 *     pool reclaims (BeginSubmission), pool resets / flushes                 *
 *     (EndSubmission), view / sampler destruction (5k generation).           *
 * Sync points (Xps360Ds2Sync = wait until stage 2 finished every committed   *
 * record, then copy the produced handles back to stage 1): EndSubmission    *
 * (before anything: the Outs must be complete before the replay, the pools   *
 * are flushed / reset after it), BeginSubmission (reclaims), image view /    *
 * sampler destruction (Xps360BindlessForget*), shutdown. Resolves, copies,   *
 * EDRAM, swaps, WAIT_REG_MEM, interrupts / fences (fsx irq_early, 7u held    *
 * fences), memexport and queries need no sync of their own: stage 2 changes  *
 * no guest-visible memory and nothing the CPU reads; every one of them that  *
 * needs the GPU's work goes through EndSubmission (= sync) first; every      *
 * command they record lands in the stream in order with the placeholders.   *
 *                                                                            *
 * This header is Vulkan-free (handles as uint64_t) so the host test          *
 * (K:\hydroid-work\tmp\ds2\test) compiles the same ring, record layout,      *
 * stage-1 bit logic and stage-2 core as the eboot.                           *
 ******************************************************************************
 */

#ifndef XENIA_GPU_VULKAN_XPS360_DS2_H_
#define XENIA_GPU_VULKAN_XPS360_DS2_H_

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

namespace xe {
namespace gpu {
namespace xps360_ds2 {

constexpr uint32_t kSetCount = 4;   // SpirvShaderTranslator::kDescriptorSetCount
constexpr uint32_t kCbCount = 6;    // SpirvShaderTranslator::kConstantBufferCount
constexpr uint32_t kSetConstants = 1;
constexpr uint32_t kSetTexturesVertex = 2;
constexpr uint32_t kSetTexturesPixel = 3;

// Layout-equal to VkDescriptorImageInfo / VkDescriptorBufferInfo on 64-bit.
struct ImageInfo {
  uint64_t sampler;
  uint64_t view;
  uint32_t layout;
  uint32_t pad;
};
struct BufferInfo {
  uint64_t buffer;
  uint64_t offset;
  uint64_t range;
};
static_assert(sizeof(ImageInfo) == 24, "ImageInfo");
static_assert(sizeof(BufferInfo) == 24, "BufferInfo");

// One vkCmdBindDescriptorSets. Four sets give at most two ranges.
struct Bind {
  uint64_t layout;
  uint32_t first, count;
  uint32_t dyn_count, pad;
  uint64_t sets[kSetCount];
  uint32_t dyn[kCbCount];
};
struct Out {
  uint32_t bind_count;
  uint32_t fail;
  Bind binds[2];
};
// Outs live here (stage 1 allocates, stage 2 fills, the deferred command
// buffer's replay reads) until their submission completed on the GPU.
struct OutChunk {
  static constexpr uint32_t kItems = 2048;
  uint64_t submission = 0;
  uint32_t used = 0;
  Out items[kItems];
};

enum : uint32_t { kKindDraw = 1, kKindSkip = 2 };
enum : uint32_t {
  kFlagWriteConstants = 1u << 0,  // stage 1 decided (ps5_ds2_constants off)
  kFlagWriteVertex = 1u << 1,
  kFlagWritePixel = 1u << 2,
  kFlagReuseVertex = 1u << 3,  // try the pdc vertex set reuse first
  kFlagReusePixel = 1u << 4,   // try the 5k pixel set reuse first
  kFlagOwnConstants = 1u << 5,  // ps5_ds2_constants: payloads, stage 2 owns cbs
  kFlagCbInfos = 1u << 6,       // BufferInfo[kCbCount] follow the payloads
};
constexpr uint16_t kTagNone = 0xFFFF;
constexpr uint16_t kTagReuse = 0x8000;  // | slot: fetch reuse, no data

// A constant-buffer upload (ps5_ds2_constants). data follows, padded to 16.
struct Payload {
  uint16_t index;  // constant buffer
  uint16_t tag;    // kTagNone, fetch upload slot (0-3), or kTagReuse | slot
  uint32_t request_size;
  uint32_t data_size;
  uint32_t pad;
};
static_assert(sizeof(Payload) == 16, "Payload");

struct Record {
  uint32_t size;  // bytes, multiple of kAlign
  uint32_t kind;
  uint32_t flags;
  uint32_t bind_mask;      // sets to bind (needed & ~bound)
  uint32_t produced_mask;  // of those, the ones stage 2's latest handles hold
  uint32_t payload_count;
  uint32_t payload_bytes;
  uint16_t tex_v, samp_v, tex_p, samp_p;
  uint32_t pad0;
  uint64_t frame;
  uint64_t pipeline_layout;
  uint64_t layout_v, layout_p;
  uint64_t sets[kSetCount];  // stage 1's handles
  uint32_t dyn[kCbCount];    // stage 1's dynamic offsets (constants off)
  Out* out;
  uint64_t pad1;
  // Followed by: payloads (payload_bytes), BufferInfo[kCbCount] if
  // kFlagCbInfos, ImageInfo[] (vertex textures, vertex samplers if
  // kFlagWriteVertex, pixel textures, pixel samplers if kFlagWritePixel).
};
static_assert(sizeof(Record) % 16 == 0, "Record");

constexpr uint32_t kAlign = 64;
inline uint32_t Align16(uint32_t v) { return (v + 15u) & ~15u; }
inline uint32_t AlignRec(uint32_t v) { return (v + (kAlign - 1)) & ~(kAlign - 1); }

inline const uint8_t* PayloadEnd(const Record& r) {
  return reinterpret_cast<const uint8_t*>(&r) + sizeof(Record) +
         r.payload_bytes;
}
inline uint32_t InfoCount(const Record& r) {
  uint32_t n = 0;
  if (r.flags & kFlagWriteVertex) n += uint32_t(r.tex_v) + r.samp_v;
  if (r.flags & kFlagWritePixel) n += uint32_t(r.tex_p) + r.samp_p;
  return n;
}

// ---------------------------------------------------------------------------
// Lock-free SPSC byte ring. Positions only grow (index = pos & mask). The
// producer reserves a contiguous block (a skip record fills the end when the
// block would wrap), fills it, commits the used part. The consumer advances
// its tail after each record, so tail == head means every committed record
// is DONE (the drain test).
// ---------------------------------------------------------------------------
class Ring {
 public:
  ~Ring() { std::free(raw_); }
  bool Init(size_t capacity) {
    capacity_ = capacity;
    mask_ = capacity - 1;
    // malloc + manual alignment (no aligned_alloc import on the console).
    raw_ = std::malloc(capacity + kAlign);
    if (!raw_) return false;
    mem_ = reinterpret_cast<uint8_t*>(
        (reinterpret_cast<uintptr_t>(raw_) + (kAlign - 1)) &
        ~uintptr_t(kAlign - 1));
    return (capacity & mask_) == 0;
  }
  size_t capacity() const { return capacity_; }

  // Producer. Returns the block start; waits while the consumer still holds
  // the space (counts the waits).
  uint8_t* Reserve(uint32_t max_bytes, uint64_t& full_waits,
                   uint64_t& full_wait_ticks) {
    uint64_t pos = head_local_;
    uint32_t skip = 0;
    const uint32_t contig = uint32_t(capacity_ - (pos & mask_));
    if (contig < max_bytes) skip = contig;
    const uint64_t need_end = pos + skip + max_bytes;
    if (need_end - tail_.load(std::memory_order_acquire) > capacity_) {
      ++full_waits;
      const uint64_t t0 = Now();
      uint32_t spins = 0;
      while (need_end - tail_.load(std::memory_order_acquire) > capacity_) {
        Pause(spins);
      }
      full_wait_ticks += Now() - t0;
    }
    if (skip) {
      Record* r = reinterpret_cast<Record*>(mem_ + (pos & mask_));
      r->size = skip;
      r->kind = kKindSkip;
    }
    pending_skip_ = skip;
    return mem_ + ((pos + skip) & mask_);
  }
  void Commit(uint32_t bytes) {
    head_local_ += pending_skip_ + bytes;
    pending_skip_ = 0;
    ++committed_;
    head_.store(head_local_, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (sleeping_.load(std::memory_order_relaxed)) {
      std::lock_guard<std::mutex> lock(mutex_);
      cv_.notify_one();
    }
  }
  bool Idle() const {
    return tail_.load(std::memory_order_acquire) == head_local_;
  }
  uint64_t committed() const { return committed_; }
  uint64_t done() const { return done_.load(std::memory_order_relaxed); }
  // Producer: wait until every committed record is done.
  void Drain() {
    uint32_t spins = 0;
    while (tail_.load(std::memory_order_acquire) != head_local_) {
      Pause(spins);
    }
  }

  // Consumer: runs every record available now, in order. f(const Record&).
  template <class F>
  uint32_t ConsumeAvailable(F&& f) {
    const uint64_t head = head_.load(std::memory_order_acquire);
    uint32_t n = 0;
    while (tail_local_ != head) {
      const Record* r =
          reinterpret_cast<const Record*>(mem_ + (tail_local_ & mask_));
      const uint32_t size = r->size;
      if (r->kind == kKindDraw) {
        f(*r);
        ++n;
        done_.store(done_.load(std::memory_order_relaxed) + 1,
                    std::memory_order_relaxed);
      }
      tail_local_ += size;
      tail_.store(tail_local_, std::memory_order_release);
    }
    return n;
  }
  // Consumer: wait for work (spin for spin_ticks first, then sleep).
  // False = stop.
  bool WaitForWork(uint64_t spin_ticks) {
    const uint64_t t0 = Now();
    for (;;) {
      if (head_.load(std::memory_order_acquire) != tail_local_) return true;
      if (stop_.load(std::memory_order_relaxed)) return false;
      if (Now() - t0 >= spin_ticks) break;
      for (uint32_t i = 0; i < 16; ++i) __builtin_ia32_pause();
    }
    std::unique_lock<std::mutex> lock(mutex_);
    sleeping_.store(true, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    cv_.wait(lock, [this] {
      return head_.load(std::memory_order_acquire) != tail_local_ ||
             stop_.load(std::memory_order_relaxed);
    });
    sleeping_.store(false, std::memory_order_relaxed);
    sleeps_.store(sleeps_.load(std::memory_order_relaxed) + 1,
                  std::memory_order_relaxed);
    return head_.load(std::memory_order_acquire) != tail_local_ ||
           !stop_.load(std::memory_order_relaxed);
  }
  void Stop() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_.store(true, std::memory_order_relaxed);
    }
    cv_.notify_all();
  }
  bool stopping() const { return stop_.load(std::memory_order_relaxed); }
  uint64_t sleeps() const { return sleeps_.load(std::memory_order_relaxed); }

  static uint64_t Now() { return __builtin_ia32_rdtsc(); }
  static void Pause(uint32_t& spins) {
    if (++spins < 4096) {
      __builtin_ia32_pause();
    } else {
      std::this_thread::yield();
    }
  }

 private:
  void* raw_ = nullptr;
  uint8_t* mem_ = nullptr;
  size_t capacity_ = 0, mask_ = 0;
  // Producer side.
  alignas(64) uint64_t head_local_ = 0;
  uint32_t pending_skip_ = 0;
  uint64_t committed_ = 0;
  alignas(64) std::atomic<uint64_t> head_{0};
  // Consumer side.
  alignas(64) std::atomic<uint64_t> tail_{0};
  uint64_t tail_local_ = 0;
  std::atomic<uint64_t> done_{0};
  std::atomic<uint64_t> sleeps_{0};
  alignas(64) std::atomic<bool> sleeping_{false};
  std::atomic<bool> stop_{false};
  std::mutex mutex_;
  std::condition_variable cv_;
};

// ---------------------------------------------------------------------------
// Stage 1: the bit logic of UpdateBindings steps 5-6 without the work.
// Identical transitions of the validity / bound bits as Edge's own steps 5-6
// when every allocation succeeds (a stage-2 failure resets them: OnFail).
// ---------------------------------------------------------------------------
struct S1Bits {
  uint32_t values;    // current_graphics_descriptor_set_values_up_to_date_
  uint32_t bound;     // current_graphics_descriptor_sets_bound_up_to_date_
  uint32_t produced;  // set indices whose handle only stage 2 knows
};
struct S1In {
  bool write_vertex, write_pixel;
  bool own_constants;
  bool offsets_changed;  // constant_buffer_offsets_changed
  bool reuse_vertex, reuse_pixel;  // cvars
  uint32_t needed;  // descriptor_sets_needed
};
inline void Stage1Decide(S1Bits& st, const S1In& in, uint32_t& flags_out,
                         uint32_t& bind_mask_out, uint32_t& produced_out) {
  uint32_t flags = 0;
  if (in.own_constants) {
    // Stage 2 writes the constants set whenever a buffer / range changed or
    // the frame is new; each of those has an upload in the same draw, which
    // clears the constants' bound bit below (offsets_changed) - so the
    // constants set always gets bound after stage 2 rewrites it.
    flags |= kFlagOwnConstants;
    st.values |= 1u << kSetConstants;
    st.produced |= 1u << kSetConstants;
  } else if (!(st.values & (1u << kSetConstants))) {
    flags |= kFlagWriteConstants | kFlagCbInfos;
    st.values |= 1u << kSetConstants;
    st.produced |= 1u << kSetConstants;
  }
  if (in.write_vertex) {
    flags |= kFlagWriteVertex | (in.reuse_vertex ? uint32_t(kFlagReuseVertex) : 0u);
    st.values |= 1u << kSetTexturesVertex;
    st.produced |= 1u << kSetTexturesVertex;
  }
  if (in.write_pixel) {
    flags |= kFlagWritePixel | (in.reuse_pixel ? uint32_t(kFlagReusePixel) : 0u);
    st.values |= 1u << kSetTexturesPixel;
    st.produced |= 1u << kSetTexturesPixel;
  }
  if (in.offsets_changed) {
    st.bound &= ~(1u << kSetConstants);
  }
  const uint32_t remaining = in.needed & ~st.bound;
  st.bound |= in.needed;
  flags_out = flags;
  bind_mask_out = remaining;
  produced_out = st.produced & remaining;
}

// ---------------------------------------------------------------------------
// Stage 2 state and core.
// ---------------------------------------------------------------------------
struct S2State {
  uint64_t latest[kSetCount] = {};
  // ps5_ds2_constants: the constant buffers (Edge's
  // current_constant_buffer_infos_ / _dynamic_offsets_ while on).
  BufferInfo cb[kCbCount] = {};
  uint32_t dyn[kCbCount] = {};
  bool constants_valid = false;
  uint64_t constants_frame = UINT64_MAX;
  struct {
    uint64_t buffer;
    uint32_t offset;
  } fetch[4] = {};
};

// Backend B (the command processor in the eboot, a mock in the host test):
//   using Write = <VkWriteDescriptorSet or mock>;
//   uint8_t* Request(uint64_t frame, uint32_t size, uint64_t& buffer,
//                    uint64_t& offset);            // nullptr = failed
//   uint64_t AllocConstantsSet(uint64_t frame);    // 0 = failed
//   uint32_t WriteConstantsSet(uint64_t set, const BufferInfo* cb, Write* w);
//   uint32_t WriteTexSet(bool vertex, uint32_t tc, uint32_t sc,
//                        uint64_t layout, const ImageInfo* t,
//                        const ImageInfo* s, Write* w, uint64_t& set);
//   uint64_t ReuseFind(uint32_t tc, uint32_t sc, const ImageInfo* t,
//                      const ImageInfo* s, uint64_t& hash, bool vertex);
//   void ReuseStore(uint32_t tc, uint32_t sc, const ImageInfo* t,
//                   const ImageInfo* s, uint64_t hash, uint64_t set,
//                   bool vertex);
//   void Update(const Write* w, uint32_t n, uint32_t set_bits);
//   void OnBind();
//   void OnFail();
template <class B>
void Run(B& b, S2State& s, const Record& r) {
  Out& out = *r.out;
  out.bind_count = 0;
  out.fail = 0;
  const uint8_t* p = reinterpret_cast<const uint8_t*>(&r) + sizeof(Record);
  const uint8_t* const pend = p + r.payload_bytes;
  bool fail = false;
  bool write_constants;
  const BufferInfo* cb;
  const uint32_t* dyn;
  const uint8_t* after = pend;
  if (r.flags & kFlagOwnConstants) {
    if (s.constants_frame != r.frame) {
      // Edge clears the constants set's validity when a frame opens.
      s.constants_valid = false;
      s.constants_frame = r.frame;
    }
    while (p < pend) {
      const Payload& pl = *reinterpret_cast<const Payload*>(p);
      const uint8_t* data = p + sizeof(Payload);
      p = data + Align16(pl.data_size);
      uint64_t buffer, offset;
      if (pl.tag != kTagNone && (pl.tag & kTagReuse)) {
        buffer = s.fetch[pl.tag & 3].buffer;
        offset = s.fetch[pl.tag & 3].offset;
      } else {
        uint8_t* m = b.Request(r.frame, pl.request_size, buffer, offset);
        if (!m) {
          fail = true;
          break;
        }
        if (pl.data_size) std::memcpy(m, data, pl.data_size);
        if (pl.tag != kTagNone) {
          s.fetch[pl.tag & 3].buffer = buffer;
          s.fetch[pl.tag & 3].offset = uint32_t(offset);
        }
      }
      BufferInfo& bi = s.cb[pl.index];
      if (bi.buffer != buffer || bi.range != uint64_t(pl.request_size)) {
        bi.buffer = buffer;
        bi.range = pl.request_size;
        s.constants_valid = false;
      }
      s.dyn[pl.index] = uint32_t(offset);
    }
    write_constants = !s.constants_valid;
    cb = s.cb;
    dyn = s.dyn;
  } else {
    write_constants = (r.flags & kFlagWriteConstants) != 0;
    cb = (r.flags & kFlagCbInfos) ? reinterpret_cast<const BufferInfo*>(pend)
                                  : nullptr;
    if (r.flags & kFlagCbInfos) after += sizeof(BufferInfo) * kCbCount;
    dyn = r.dyn;
  }
  const ImageInfo* infos = reinterpret_cast<const ImageInfo*>(after);
  typename B::Write writes[kCbCount + 4];
  uint32_t n = 0, bits = 0;
  if (!fail && write_constants) {
    const uint64_t set = b.AllocConstantsSet(r.frame);
    if (!set) {
      fail = true;
    } else {
      n += b.WriteConstantsSet(set, cb, writes + n);
      bits |= 1u << kSetConstants;
      s.latest[kSetConstants] = set;
    }
  }
  if (!fail && (r.flags & kFlagWriteVertex)) {
    const ImageInfo* t = infos;
    const ImageInfo* sm = infos + r.tex_v;
    infos += uint32_t(r.tex_v) + r.samp_v;
    uint64_t hash = 0, found = 0;
    if (r.flags & kFlagReuseVertex) {
      found = b.ReuseFind(r.tex_v, r.samp_v, t, sm, hash, true);
    }
    if (found) {
      s.latest[kSetTexturesVertex] = found;
    } else {
      uint64_t set = 0;
      const uint32_t k =
          b.WriteTexSet(true, r.tex_v, r.samp_v, r.layout_v, t, sm, writes + n,
                        set);
      if (!k) {
        fail = true;
      } else {
        n += k;
        bits |= 1u << kSetTexturesVertex;
        s.latest[kSetTexturesVertex] = set;
        if (hash) b.ReuseStore(r.tex_v, r.samp_v, t, sm, hash, set, true);
      }
    }
  }
  if (!fail && (r.flags & kFlagWritePixel)) {
    const ImageInfo* t = infos;
    const ImageInfo* sm = infos + r.tex_p;
    uint64_t hash = 0, found = 0;
    if (r.flags & kFlagReusePixel) {
      found = b.ReuseFind(r.tex_p, r.samp_p, t, sm, hash, false);
    }
    if (found) {
      s.latest[kSetTexturesPixel] = found;
    } else {
      uint64_t set = 0;
      const uint32_t k =
          b.WriteTexSet(false, r.tex_p, r.samp_p, r.layout_p, t, sm,
                        writes + n, set);
      if (!k) {
        fail = true;
      } else {
        n += k;
        bits |= 1u << kSetTexturesPixel;
        s.latest[kSetTexturesPixel] = set;
        if (hash) b.ReuseStore(r.tex_p, r.samp_p, t, sm, hash, set, false);
      }
    }
  }
  if (fail) {
    out.fail = 1;
    s.constants_valid = false;
    b.OnFail();
    return;
  }
  if (n) b.Update(writes, n, bits);
  if (r.flags & kFlagOwnConstants) s.constants_valid = true;
  // Edge's bind loop (UpdateBindings step 6), same ranges.
  uint32_t remaining = r.bind_mask;
  while (remaining) {
    const uint32_t idx = uint32_t(__builtin_ctz(remaining));
    const uint32_t tz =
        uint32_t(__builtin_ctz(~(remaining | ((1u << idx) - 1))));
    const bool binds_constants = idx <= kSetConstants && kSetConstants < tz;
    Bind& bd = out.binds[out.bind_count++];
    bd.layout = r.pipeline_layout;
    bd.first = idx;
    bd.count = tz - idx;
    bd.pad = 0;
    for (uint32_t j = idx; j < tz; ++j) {
      bd.sets[j - idx] =
          ((r.produced_mask >> j) & 1) ? s.latest[j] : r.sets[j];
    }
    bd.dyn_count = binds_constants ? kCbCount : 0;
    if (binds_constants) std::memcpy(bd.dyn, dyn, sizeof(bd.dyn));
    b.OnBind();
    if (tz >= 32) break;
    remaining &= ~((1u << tz) - 1);
  }
}

// ---------------------------------------------------------------------------
// Meter (ps5_ds2_meter): per frame over N swaps.
// ---------------------------------------------------------------------------
enum Reason : uint32_t {
  kReasonSubmit,   // EndSubmission
  kReasonBegin,    // BeginSubmission
  kReasonForget,   // image view / sampler destroyed
  kReasonFail,     // stage 2 failed an allocation: reset
  kReasonShutdown,
  kReasonCount
};
inline const char* const kReasonNames[kReasonCount] = {
    "submit", "begin", "forget", "fail", "shutdown"};

struct Meter {
  // Stage 1 (GPU thread).
  uint64_t s1_ticks = 0;     // UpdateBindings in split mode
  uint64_t records = 0, bytes = 0, empty = 0, payloads = 0;
  uint64_t depth_sum = 0, depth_max = 0;
  uint64_t drains[kReasonCount] = {}, drains_pending[kReasonCount] = {};
  uint64_t drain_ticks[kReasonCount] = {};
  uint64_t full_waits = 0, full_wait_ticks = 0;
  uint64_t fails_seen = 0;
  uint32_t swaps = 0;
  // Stage 2 (worker; read by stage 1 for the line, relaxed).
  std::atomic<uint64_t> s2_ticks{0}, s2_records{0}, s2_writes{0}, s2_reuse{0};
};

}  // namespace xps360_ds2
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_VULKAN_XPS360_DS2_H_
