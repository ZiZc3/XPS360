/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * GPU command thread split (patch sections 3i: steps 0-1, 3j: steps 2-3,    *
 * 3j v2 after the first console run: targeted wake-ups, memory waits v2).   *
 *                                                                            *
 * A = PM4 parsing ("GPU Commands"). With ps5_gpu_split >= 1 it writes        *
 *     registers into its own "front" register file and appends records to a *
 *     single-producer / single-consumer byte ring (Log).                     *
 * B = everything else (IssueDraw/IssueCopy/IssueSwap, fences, interrupts,    *
 *     queries, read pointer), on the existing register_file_. B applies the  *
 *     records in order with today's code.                                    *
 * ps5_gpu_split = 1: B runs on the same thread, right after each event.      *
 *               = 2: B is its own thread ("GPU Builder"), lockstep: A waits   *
 *                    after every event record until B has done it.          *
 *               = 3: run-ahead: A waits only at sync points, when the ring   *
 *                    is full and when it would get two swaps ahead of B.     *
 * The counters (step 0) work in every mode and are reported with the         *
 * 60-swap frame lines.                                                       *
 ******************************************************************************
 */

#ifndef XENIA_GPU_XPS360_SPLIT_H_
#define XENIA_GPU_XPS360_SPLIT_H_

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>

#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/gpu/register_file.h"

DECLARE_uint32(ps5_gpu_split);          // XPS360 3i (app_ps5)
DECLARE_uint32(ps5_gpu_split_verify);   // XPS360 3i (app_ps5)
DECLARE_uint32(ps5_gpu_split_b_cpu);    // XPS360 3j (app_ps5)
DECLARE_uint32(ps5_gpu_split_predict);         // XPS360 6d (app_ps5)
DECLARE_uint32(ps5_gpu_split_predict_verify);  // XPS360 6d (app_ps5)
DECLARE_bool(ps5_skip_same_constants);  // XPS360 1t (app_ps5)

// XPS360 3j: the PM4 handlers B replays read their packet through this
// reader. It is a local that hides the member reader_ (A's parse position):
// the replay reader while a record is replayed, else reader_ itself.
#define XPS360_SPLIT_READER()                  \
  [[maybe_unused]] ::xe::RingBuffer& reader_ = \
      this->Xps360HandlerReader()

namespace xe {
namespace gpu {
namespace xps360_split {

// ---------------------------------------------------------------------------
// Step 0: counters. Each one has one writer at a time (A, or whoever owns the
// back end), so a plain relaxed load + store, no locked add. Read by the
// report (IssueSwap, B).
enum Counter : uint32_t {
  kDrawPackets,
  kResolves,
  kSwaps,
  kWaitMem,
  kWaitMemBlocked,
  kWaitReg,
  kWaitRegBlocked,
  kCoherWaits,
  kCondWriteMem,
  kCondWriteReg,
  kWaitForIdle,
  kMemWrite,
  kRegToMem,
  kScratchWriteBacks,
  kInterrupts,
  kEventWrite,
  kEventShd,
  kEventExt,
  kEventZpd,
  kVizQuery,
  kImLoad,
  kLoadAluDwords,
  kCallInThread,
  kRegWrites,
  kRegChanged,
  kRegRuns,
  kEventBytesEst,  // mode 0: what the non-register records would take
  kLogBytes,       // mode >= 1: bytes actually appended
  kLogRecords,
  kLogFull,
  kReplays,
  kSyncs,
  kVerifyChecks,
  kVerifyMismatches,
  // 3j (modes 2-3), rdtsc ticks unless noted.
  kAWaits,        // count: A waited for B
  kAWaitLockstep,
  kAWaitFull,
  kAWaitSwap,
  kAWaitPark,
  kAWaitVerify,
  kParks,         // count: A parked B (sync points, pending fns, ...)
  kBBusy,
  kBIdle,
  kBSleeps,       // count
  kCoherInOrder,  // count: COHER became a B record, A went on
  kCoherDrains,   // count: COHER with awaited memexport output: B parked
  kMemWaitFree,   // count: memory WAIT_REG_MEM / COND_WRITE without parking B
  kMemWaitPark,   // count: ... that parked B (a pending write may hit it)
  kWakeA,         // count: B woke a sleeping A
  kWakeB,         // count: A woke a sleeping B
  kMemWaitPredicted,  // count: v3: answered from the stream (a fence's value)
  kPredVerifyChecks,    // count: 6d verify: predicted waits checked
  kPredVerifyMismatch,  // count: 6d verify: outcome differed from RAM
  kMemWaitPastIrq,      // count: 6d: answered looking past an INTERRUPT
  kCount
};
inline std::atomic<uint64_t> counters[kCount];
inline void Bump(Counter c, uint64_t v = 1) {
  counters[c].store(counters[c].load(std::memory_order_relaxed) + v,
                    std::memory_order_relaxed);
}

// Sync kinds: B catches up (step 1: on this thread; steps 2-3: B drains the
// log and parks, A runs the rest), then A runs the B code.
enum SyncKind : uint32_t {
  kSyncAwaitHeldWriting,       // a = physical address (WAIT_REG_MEM/COND_WRITE memory)
  kSyncCoherency,              // a = base, b = size (COHER_STATUS_HOST pending)
  kSyncSubmitHeld,             // returns true if a held signal was performed
  kSyncPrepareForWait,
  kSyncReturnFromWait,
  kSyncAwaitHeldAndMemexport,  // WAIT_FOR_IDLE
};

// What A waits for (CommandProcessor::Xps360SplitWaitB).
enum WaitWhat : uint32_t {
  kWaitConsumed,  // B consumed the log up to a byte position
  kWaitParked,    // B acknowledged park request number `target`
  kWaitSwaps,     // B finished `target` swaps
};

// ---------------------------------------------------------------------------
// Records. Header 16 bytes, payload padded to 8.
enum Op : uint16_t {
  kOpWrap = 1,     // rest of the ring up to its end is unused
  kOpRegs,         // a = base, b = n, payload n dwords (host order): changed run
  kOpRegsRaw,      // same, stored without side effects (MakeCoherent's clear)
  kOpRegSpecial,   // a = index, b = value: scratch / COHER / DC_LUT write
  kOpShader,       // a = shader type, b = ucode address, payload Shader*
  kOpPacket,       // a = type-3 header, b = count, payload the packet dwords
                   //   (guest order): draw/resolve, swap, scaler, fence,
                   //   interrupt, MEM_WRITE, EVENT_WRITE*, VIZ_QUERY
  kOpRegToMem,     // a = memory address (endian in bits 0:1), b = value
  kOpMemWrite1,    // COND_WRITE to memory: a = address + endian, b = data
  kOpReadPtr,      // a = read offset in dwords: publish it
  kOpPrimaryEnd,   // OnPrimaryBufferEnd; with kFlagBEnd a = end read index
  kOpCoher,        // 3j: a = base, b = size: AwaitMemexportForCoherency in order
};
// Rec::flags
enum : uint16_t {
  kFlagBEnd = 1,  // kOpPrimaryEnd: also WorkerThreadMain's burst-end work
};
struct Rec {
  uint16_t op;
  uint16_t flags;
  uint32_t size;  // whole record, 8-aligned
  uint32_t a;
  uint32_t b;
};
static_assert(sizeof(Rec) == 16, "split record header");
// v3: constant classes runs may be merged within (1 float, 2 fetch, 0 other).
inline uint32_t ConstClassOf(uint32_t index) {
  if (index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
      index <= XE_GPU_REG_SHADER_CONSTANT_511_W) {
    return 1;
  }
  if (index >= XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 &&
      index <= XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5) {
    return 2;
  }
  return 0;
}
// Register runs and shaders only change state; everything else is an event
// (A wakes B / waits for it there, B tells a waiting A when it is done).
inline bool IsEvent(uint16_t op) {
  return op != kOpRegs && op != kOpRegsRaw && op != kOpShader;
}

// 3j v2: guest memory a record not yet done by B writes (A side), for the
// memory waits.
struct PendingWrite {
  uint64_t seq;   // log position after the record: done once consumed >= seq
  uint32_t lo;    // physical (& 0x1FFFFFFF), inclusive
  uint32_t hi;    // exclusive
  uint32_t kind;  // kPendStore, kPendFence (may be held after B did it), kPendAny
  uint32_t known;  // v3: raw is the dword it leaves (fences)
  uint32_t raw;    // as stored in guest RAM (native load of the dword)
  uint32_t src;    // 6d: PendSrc of the record (park reasons)
};
enum : uint32_t { kPendStore, kPendFence, kPendAny, kPendKnown };
// 6d: kPendKnown = a plain store whose value A knows (scratch write-back):
// never held back, predicted like a fence.
// 6d: MemPredict looked past a pending INTERRUPT (A side only).
inline bool predict_crossed_irq = false;
// 6d: which record a pending write comes from (passed as kind | src << 8).
enum PendSrc : uint32_t {
  kSrcNone,
  kSrcReadPtr,
  kSrcPrimEnd,
  kSrcScratch,
  kSrcCoher,
  kSrcMemWrite,
  kSrcEventExt,
  kSrcZpd,
  kSrcCondWrite,
  kSrcRegToMem,
  kSrcShd,
  kSrcInterrupt,
  kSrcCount
};
// 6d: why a memory wait parked B (A side only, reported per frame).
enum ParkWhy : uint32_t {
  kWhyNone,         // predicted value didn't match / not from MemPredict
  kWhyLost,         // pending table overflowed
  kWhyAny,          // an INTERRUPT (guest code) B hasn't done
  kWhyFenceUnknown, // a pending fence: vblank value, inexact range, memexport
  kWhyHeldUnknown,  // a held fence with unknown value / memexport
  kWhyHeldNoNote,   // held, no fence note for the address
  kWhyMismatch,     // predicted fence value doesn't satisfy the wait
  kWhyStoreBase,    // + PendSrc: a pending store overlaps the dword
  kWhyCount = kWhyStoreBase + kSrcCount
};
inline uint32_t park_why_last = kWhyNone;
inline uint64_t park_why[kWhyCount] = {};
inline void BumpWhy(uint32_t why) {
  if (why < kWhyCount) {
    ++park_why[why];
  }
}
// A few samples of the first park causes (polled dword vs the pending range).
inline uint32_t park_samples = 0;
inline void NoteParkSample(uint32_t addr, uint32_t lo, uint32_t hi,
                           uint32_t src, uint32_t age) {
  if (park_samples < 12) {
    ++park_samples;
    XELOGI("XPS360 6d park sample: poll {:08X} hit pending [{:08X}, {:08X}) "
           "from record {} ({} newer pending)",
           addr, lo, hi, src, age);
  }
}
static constexpr uint32_t kPendCap = 1024;
// v3: the last fences, also after B did them (B may hold them back).
struct FenceNote {
  uint32_t addr;
  uint32_t known;
  uint32_t raw;
};
static constexpr uint32_t kFenceCap = 64;
// Xps360SplitMemPredict results.
enum : uint32_t { kMemFinal, kMemPredicted, kMemPark };
// B -> A: physical addresses of held-back fences (seqlock).
static constexpr uint32_t kHeldMax = 8;
static constexpr uint32_t kHeldOverflow = 0xFFFFFFFFu;

class Log {
 public:
  static constexpr uint64_t kCapacity = uint64_t(8) << 20;

  bool Init() {
    if (!buf_) {
      buf_.reset(new (std::nothrow) uint8_t[kCapacity]);
    }
    return buf_ != nullptr;
  }
  static uint32_t Size(uint32_t payload_bytes) {
    return uint32_t(sizeof(Rec)) + ((payload_bytes + 7) & ~uint32_t(7));
  }

  // Producer (A). Space for one record of `size` bytes, or nullptr when the
  // ring is full (the caller lets B drain it and asks again).
  uint8_t* Reserve(uint32_t size) {
    const uint64_t off = write_ % kCapacity;
    const uint64_t tail = kCapacity - off;
    const uint64_t need = size + (tail < size ? tail : 0);
    // 6d: B's consumed position re-read only when the cached one says full
    // (one shared cache line less per record).
    if (write_ + need - consumed_cache_ > kCapacity) {
      consumed_cache_ = consumed_.load(std::memory_order_acquire);
      if (write_ + need - consumed_cache_ > kCapacity) {
        return nullptr;
      }
    }
    if (tail < size) {
      // tail is a multiple of 8: op and size fit.
      Rec* wrap = reinterpret_cast<Rec*>(buf_.get() + off);
      wrap->op = kOpWrap;
      wrap->size = uint32_t(tail);
      write_ += tail;
      return buf_.get();
    }
    return buf_.get() + off;
  }
  // 3j: the consumed position at which Reserve(size) succeeds.
  uint64_t RoomTarget(uint32_t size) const {
    const uint64_t off = write_ % kCapacity;
    const uint64_t tail = kCapacity - off;
    const uint64_t need = size + (tail < size ? tail : 0);
    return write_ + need > kCapacity ? write_ + need - kCapacity : 0;
  }
  void Commit(uint32_t size) {
    write_ += size;
    published_.store(write_, std::memory_order_release);
  }
  // 3j: the same position again, ordered before A's next load (B's sleep
  // flag). With B's store-then-load on its side no wake-up is lost.
  void Publish() { published_.store(write_, std::memory_order_seq_cst); }
  uint64_t Written() const { return write_; }
  uint64_t Consumed() const {
    return consumed_.load(std::memory_order_seq_cst);
  }

  // Consumer (B, or A while B is parked).
  // 6d: A's published position is re-read only when B has caught up with
  // the cached one; plain records publish the consumed position every
  // kLazyBytes, events (PopSync) and a drained log at once.
  static constexpr uint64_t kLazyBytes = 64 * 1024;
  const Rec* Front() {
    for (;;) {
      if (read_ == published_cache_) {
        published_cache_ = published_.load(std::memory_order_acquire);
        if (read_ == published_cache_) {
          if (consumed_stored_ != read_) {
            consumed_stored_ = read_;
            consumed_.store(read_, std::memory_order_seq_cst);
          }
          return nullptr;
        }
      }
      const uint64_t off = read_ % kCapacity;
      const Rec* rec = reinterpret_cast<const Rec*>(buf_.get() + off);
      if (rec->op != kOpWrap) {
        return rec;
      }
      read_ += kCapacity - off;
      consumed_stored_ = read_;
      consumed_.store(read_, std::memory_order_release);
    }
  }
  void Pop(uint32_t size) {
    read_ += size;
    if (read_ - consumed_stored_ >= kLazyBytes) {
      consumed_stored_ = read_;
      consumed_.store(read_, std::memory_order_release);
    }
  }
  // 3j: after an event, ordered before B's next load (A's wait flag).
  void PopSync(uint32_t size) {
    read_ += size;
    consumed_stored_ = read_;
    consumed_.store(read_, std::memory_order_seq_cst);
  }
  bool Empty() const {
    return read_ == published_.load(std::memory_order_acquire);
  }
  bool EmptySync() const {
    return read_ == published_.load(std::memory_order_seq_cst);
  }
  // 3j: only with no consumer running (B stopped).
  void Reset() {
    write_ = 0;
    read_ = 0;
    consumed_cache_ = 0;
    published_cache_ = 0;
    consumed_stored_ = 0;
    published_.store(0, std::memory_order_relaxed);
    consumed_.store(0, std::memory_order_relaxed);
  }

 private:
  // Padded to separate cache lines by hand (no alignas: that would need the
  // aligned operator new for CommandProcessor).
  std::unique_ptr<uint8_t[]> buf_;
  uint8_t pad0_[56];
  std::atomic<uint64_t> published_{0};  // A: bytes made visible
  uint8_t pad1_[56];
  std::atomic<uint64_t> consumed_{0};  // B: bytes done
  uint8_t pad2_[56];
  uint64_t write_ = 0;  // A private
  uint64_t consumed_cache_ = 0;  // 6d: A private
  uint8_t pad3_[48];
  uint64_t read_ = 0;  // consumer private (B, or A while B is parked)
  uint64_t published_cache_ = 0;  // 6d: consumer private
  uint64_t consumed_stored_ = 0;  // 6d: consumer private
};

// ---------------------------------------------------------------------------
// The report: lines with the 60-swap frame lines (IssueSwap).
inline void Report(double frames) {
  static uint64_t prev[kCount] = {};
  uint64_t cur[kCount];
  for (uint32_t i = 0; i < kCount; ++i) {
    cur[i] = counters[i].load(std::memory_order_relaxed);
  }
  auto d = [&](uint32_t i) { return double(cur[i] - prev[i]) / frames; };
  const uint32_t mode = cvars::ps5_gpu_split;
  const double log_kb =
      mode ? d(kLogBytes) / 1024.0
           : (d(kEventBytesEst) + d(kRegChanged) * 4.0 + d(kRegRuns) * 16.0) /
                 1024.0;
  XELOGI(
      "XPS360 split sync: mode {}, per frame: draws {:.0f} (resolves {:.1f}), "
      "swaps {:.2f}; WAIT_REG_MEM memory {:.1f} (blocked {:.1f}), register "
      "{:.1f} (blocked {:.1f}, COHER pending {:.1f}); COND_WRITE memory {:.1f} "
      "register {:.1f}; WAIT_FOR_IDLE {:.1f}; MEM_WRITE {:.1f}; REG_TO_MEM "
      "{:.1f}; scratch write-backs {:.1f}; INTERRUPT {:.1f}; EVENT_WRITE {:.1f} "
      "SHD {:.1f} EXT {:.1f} ZPD {:.1f}; VIZ_QUERY {:.1f}; IM_LOAD {:.1f}; "
      "CallInThread {:.2f}",
      mode, d(kDrawPackets), d(kResolves), d(kSwaps), d(kWaitMem),
      d(kWaitMemBlocked), d(kWaitReg), d(kWaitRegBlocked), d(kCoherWaits),
      d(kCondWriteMem), d(kCondWriteReg), d(kWaitForIdle), d(kMemWrite),
      d(kRegToMem), d(kScratchWriteBacks), d(kInterrupts), d(kEventWrite),
      d(kEventShd), d(kEventExt), d(kEventZpd), d(kVizQuery), d(kImLoad),
      d(kCallInThread));
  XELOGI(
      "XPS360 split log: per frame: register writes {:.0f}, changed {:.0f} "
      "dwords in {:.0f} runs, LOAD_ALU {:.0f} dwords; log {:.0f} KB ({}), "
      "{:.0f} records, ring full {:.1f}, replays {:.0f}, syncs {:.1f}; verify "
      "checks {:.1f}, mismatching {:.1f} (total {})",
      d(kRegWrites), d(kRegChanged), d(kRegRuns), d(kLoadAluDwords), log_kb,
      mode ? "actual" : "estimated", d(kLogRecords), d(kLogFull), d(kReplays),
      d(kSyncs), d(kVerifyChecks), d(kVerifyMismatches),
      cur[kVerifyMismatches]);
  std::memcpy(prev, cur, sizeof(cur));
}

// 3j: the A/B thread line (modes 2-3), right after Report. tpm = rdtsc ticks
// per millisecond.
inline void ReportThreads(double frames, double tpm) {
  static uint64_t prev[kCount] = {};
  uint64_t cur[kCount];
  for (uint32_t i = 0; i < kCount; ++i) {
    cur[i] = counters[i].load(std::memory_order_relaxed);
  }
  auto d = [&](uint32_t i) { return double(cur[i] - prev[i]) / frames; };
  const uint32_t mode = cvars::ps5_gpu_split;
  if (mode >= 2 && tpm > 0.0) {
    auto ms = [&](uint32_t i) { return d(i) / tpm; };
    XELOGI(
        "XPS360 split threads: mode {}, per frame: A waited for B {:.2f} ms "
        "({:.1f} waits: lockstep {:.2f}, ring full {:.2f}, swap bound {:.2f}, "
        "parking B {:.2f} ({:.1f} parks), verify {:.2f}); B busy {:.2f} ms, "
        "idle {:.2f} ms ({:.1f} sleeps); COHER in order {:.1f}, drained {:.1f}; "
        "memory waits free {:.1f}, from the stream {:.1f}, parked {:.1f}; "
        "wakes A {:.1f}, B {:.1f}",
        mode,
        ms(kAWaitLockstep) + ms(kAWaitFull) + ms(kAWaitSwap) + ms(kAWaitPark) +
            ms(kAWaitVerify),
        d(kAWaits), ms(kAWaitLockstep), ms(kAWaitFull), ms(kAWaitSwap),
        ms(kAWaitPark), d(kParks), ms(kAWaitVerify), ms(kBBusy), ms(kBIdle),
        d(kBSleeps), d(kCoherInOrder), d(kCoherDrains), d(kMemWaitFree),
        d(kMemWaitPredicted), d(kMemWaitPark), d(kWakeA), d(kWakeB));
    XELOGI(
        "XPS360 6d predict: per frame past an INTERRUPT {:.1f}; verify checks "
        "{:.1f}, mismatching {:.1f} (total {})",
        d(kMemWaitPastIrq), d(kPredVerifyChecks), d(kPredVerifyMismatch),
        cur[kPredVerifyMismatch]);
    // 6d: why the memory waits parked B.
    static uint64_t why_prev[kWhyCount] = {};
    auto w = [&](uint32_t i) { return double(park_why[i] - why_prev[i]) / frames; };
    XELOGI(
        "XPS360 6d park reasons per frame: value/none {:.1f}, lost {:.1f}, "
        "interrupt {:.1f}, fence unknown {:.1f}, held unknown {:.1f}, held "
        "no note {:.1f}, mismatch {:.1f}; stores: read ptr {:.1f}, burst end "
        "{:.1f}, scratch {:.1f}, COHER {:.1f}, MEM_WRITE {:.1f}, EVENT_EXT "
        "{:.1f}, ZPD {:.1f}, COND_WRITE {:.1f}, REG_TO_MEM {:.1f}",
        w(kWhyNone), w(kWhyLost), w(kWhyAny), w(kWhyFenceUnknown),
        w(kWhyHeldUnknown), w(kWhyHeldNoNote), w(kWhyMismatch),
        w(kWhyStoreBase + kSrcReadPtr), w(kWhyStoreBase + kSrcPrimEnd),
        w(kWhyStoreBase + kSrcScratch), w(kWhyStoreBase + kSrcCoher),
        w(kWhyStoreBase + kSrcMemWrite), w(kWhyStoreBase + kSrcEventExt),
        w(kWhyStoreBase + kSrcZpd), w(kWhyStoreBase + kSrcCondWrite),
        w(kWhyStoreBase + kSrcRegToMem));
    std::memcpy(why_prev, park_why, sizeof(why_prev));
  }
  std::memcpy(prev, cur, sizeof(cur));
}

// 3j: called at every swap (IssueSwap, next to the 2t stutter line); in modes
// 2-3 a long frame also says how A and B spent it.
inline void StutterNote(bool print, double tpm, double frame_ms) {
  static uint64_t prev[kCount] = {};
  uint64_t cur[kCount];
  for (uint32_t i = 0; i < kCount; ++i) {
    cur[i] = counters[i].load(std::memory_order_relaxed);
  }
  if (print && cvars::ps5_gpu_split >= 2 && tpm > 0.0) {
    auto ms = [&](uint32_t i) { return double(cur[i] - prev[i]) / tpm; };
    XELOGI(
        "XPS360 stutter split: frame {:.1f} ms: B (GPU Builder) busy {:.1f} "
        "ms, idle {:.1f} ms; A waited for B: lockstep {:.1f}, ring full "
        "{:.1f}, swap bound {:.1f}, parking B {:.1f} ms ({} parks)",
        frame_ms, ms(kBBusy), ms(kBIdle), ms(kAWaitLockstep), ms(kAWaitFull),
        ms(kAWaitSwap), ms(kAWaitPark), cur[kParks] - prev[kParks]);
  }
  std::memcpy(prev, cur, sizeof(cur));
}

}  // namespace xps360_split
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_XPS360_SPLIT_H_
