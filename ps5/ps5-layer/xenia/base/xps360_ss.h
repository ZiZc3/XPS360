// XPS360 ss (SpeedShader v1): what the kernel-side radar (file-read hook +
// scan thread, kernel/xps360_ss_radar.inc) and the GPU-side stage-object
// store (gpu/vulkan/xps360_ss_stages.inc) share. Everything here is inert
// until the GPU side switches the radar on (ps5_speedshader + ps5_ss_radar).

#ifndef XENIA_BASE_XPS360_SS_H_
#define XENIA_BASE_XPS360_SS_H_

#include <atomic>
#include <cstdint>

namespace xe {
namespace xps360_ss {

// Which readers run over the bytes the game reads (radar_readers).
enum : uint32_t {
  kReaderContainer = 1,   // shader containers (magic 10 2A 11 00)
  kReaderHeaderless = 2,  // bare microcode + compiler trailer (no container)
  kReaderDeflate = 4,     // raw-deflate streams on 0x800 boundaries (archives)
};

// A pixel shader's microcode found in a game file: the bytes as on the disc
// (big-endian), their XXH3-64 = the hash the GPU side gives the same shader
// when the game loads it. Called on the scan thread; the bytes are only valid
// during the call.
// |info|: what the file says about the shader besides its code (round 2).
// With |ucode_be| null the call only brings the header of a shader that was
// handed over without one before.
struct BlobInfo {
  // The container's own register values (what the game's D3D writes when it
  // binds the shader): SQ_PROGRAM_CNTL (param gen, register count),
  // SQ_CONTEXT_MISC (param gen position, sample control) and
  // SQ_INTERPOLATOR_CNTL (sampling pattern). Valid when has_header.
  uint32_t has_header;
  uint32_t program_cntl;
  uint32_t context_misc;
  uint32_t interpolator_cntl;
  // Where it sits: file number << 40 | offset in the file. Shaders close in
  // this order are close in the game's data.
  uint64_t order;
};
using BlobSink = void (*)(const uint8_t* ucode_be, uint32_t size_bytes,
                          uint64_t hash, uint32_t reader,
                          const BlobInfo* info);

// 0 = radar off (the read hook returns at once).
inline std::atomic<uint32_t> radar_readers{0};
inline std::atomic<BlobSink> blob_sink{nullptr};
// The scan thread ends when set (GPU shutdown); cleared by the next start.
inline std::atomic<bool> radar_stop{false};
// True while the scan thread exists.
inline std::atomic<bool> radar_thread_alive{false};
// Knobs (set by the GPU side from its cvars before radar_readers).
inline std::atomic<int32_t> radar_priority{740};
inline std::atomic<uint64_t> radar_scan_cap_bytes{0};     // 0 = no cap
inline std::atomic<uint64_t> radar_deflate_cap_bytes{0};  // inflated output
// Round 2: bare microcode waits for the header of its container kept apart
// (blanked container + packed code, Halo 3) before it is handed over.
inline std::atomic<bool> radar_pair{false};
// Round 2: a file up to this size with shader containers in it is scanned
// whole, not only the blocks the game read (0 = off).
inline std::atomic<uint64_t> radar_sweep_cap_bytes{0};

// Counters (the "XPS360 ss" line).
inline std::atomic<uint64_t> scan_bytes{0}, scan_ns{0}, scan_files{0},
    scan_blocks_waiting{0}, reads_refused{0}, reads_over_cap{0},
    containers_ps{0}, containers_vs{0}, containers_blank{0},
    containers_cut{0}, headerless_ps{0}, headerless_vs{0}, deflate_tries{0},
    deflate_streams{0}, deflate_in_bytes{0}, deflate_out_bytes{0},
    deflate_long{0}, blobs_ps{0}, read_errors{0}, detached_containers{0},
    headerless_paired{0}, headerless_unpaired{0}, header_updates{0},
    sweeps{0};

// Round 3 (ps5_ss_bindings): bindings handed from a stage thread's private
// translation to the game's shader. Every later translation of such a shader
// compares its own bindings with them when |bindings_check| is set:
// |bindings_mismatch| must stay 0.
inline std::atomic<bool> bindings_check{false};
// Round 3 (ps5_ss_yield): queued first builds of the game's real pipelines
// in flight (CreateQueuedPipeline; not the optimized rebuilds).
inline std::atomic<int32_t> pipelines_busy{0};
// Round 3 (ps5_ss_radar_sweep_archives): the whole-file sweep also takes a
// small archive with packed members once one of them held shaders.
inline std::atomic<bool> radar_sweep_archives{false};
inline std::atomic<uint64_t> bindings_checked{0}, bindings_mismatch{0};

// v1.1 (ps5_vs_standin, gpu/vulkan/xps360_vss.inc): vertex-shader microcode
// found in a game file (vertex-fetch instructions blank on the disc), as on
// the disc (big-endian); also bare microcode without a vertex fetch, which
// may be a vertex or a pixel shader. Called on the scan thread for every one found, also
// the same one again from another file; the bytes are only valid during the
// call. Null = vertex microcode is only counted (v1).
using VsSink = void (*)(const uint8_t* ucode_be, uint32_t size_bytes,
                        uint64_t order);
inline std::atomic<VsSink> vs_sink{nullptr};

}  // namespace xps360_ss
}  // namespace xe

#endif  // XENIA_BASE_XPS360_SS_H_
