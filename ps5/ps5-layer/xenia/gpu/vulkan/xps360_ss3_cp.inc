// XPS360 ss-c (SpeedShader round 3), command-processor side. Included at file
// scope in vulkan_command_processor.cc (patch section "ss3"). All off.
//  - ps5_ss3_meter: where the GPU thread's time goes in a long frame (the
//    stutter line's "GPU thread busy" is added only when a command buffer
//    ends, so it lands in the next frame's line; these counters are reset at
//    every swap).
//  - the counters of ps5_dead_raster (the switch itself lives with the
//    pipeline cache's cvars).

#include <chrono>
#include <cstdint>

DEFINE_bool(ps5_ss3_meter, false,
            "XPS360 ss-c: one 'XPS360 ss3 frame' line for every frame of 100 "
            "ms or more: GPU-thread ms in draws, in shader translation, in "
            "pipeline look-up / creation requests, in the stage-object "
            "decision, and the end-of-submission waits. Log only.",
            "XPS360");
DECLARE_bool(ps5_dead_raster);

namespace {
struct Xps360Ss3Meter {
  bool on = false;
  uint64_t draw_ns = 0, translate_ns = 0, configure_ns = 0, prepare_ns = 0,
           late_wait_ns = 0, stage_wait_ns = 0;
  uint32_t draws = 0, translated = 0, handed = 0;
  uint64_t dead_raster = 0, dead_raster_frame = 0, dead_raster_lines = 0;
  uint64_t lines = 0;
};
Xps360Ss3Meter xps360_ss3;
inline uint64_t Xps360Ss3Ns() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}
// One IssueDraw call (GPU thread).
struct Xps360Ss3DrawScope {
  uint64_t t0;
  Xps360Ss3DrawScope() : t0(xps360_ss3.on ? Xps360Ss3Ns() : 0) {}
  ~Xps360Ss3DrawScope() {
    if (t0) {
      xps360_ss3.draw_ns += Xps360Ss3Ns() - t0;
      ++xps360_ss3.draws;
    }
  }
};
// The stage-object decision of one late-bound draw (GPU thread).
struct Xps360Ss3PrepareScope {
  uint64_t t0;
  Xps360Ss3PrepareScope() : t0(xps360_ss3.on ? Xps360Ss3Ns() : 0) {}
  ~Xps360Ss3PrepareScope() {
    if (t0) {
      xps360_ss3.prepare_ns += Xps360Ss3Ns() - t0;
    }
  }
};
// At the swap: the line for a long frame, then a new frame.
inline void Xps360Ss3Swap(uint32_t frame_us, uint64_t frame) {
  Xps360Ss3Meter& m = xps360_ss3;
  if (m.on && frame_us >= 100000 && m.lines < 400) {
    ++m.lines;
    XELOGI("XPS360 ss3 frame: {:.1f} ms (frame {}) | GPU thread in draws "
           "{:.1f} ms ({} draws): shader translation {:.1f} ms ({} shaders; "
           "{} more left to the creation threads, bindings handed over), "
           "pipeline look-up + creation requests {:.1f} ms, stage-object "
           "decision {:.1f} ms | waits at submission ends: pipelines {:.1f} "
           "ms, stage objects {:.1f} ms | dead-raster draws {}",
           frame_us / 1000.0, frame, double(m.draw_ns) / 1e6, m.draws,
           double(m.translate_ns) / 1e6, m.translated, m.handed,
           double(m.configure_ns) / 1e6, double(m.prepare_ns) / 1e6,
           double(m.late_wait_ns) / 1e6, double(m.stage_wait_ns) / 1e6,
           m.dead_raster_frame);
  }
  m.on = cvars::ps5_ss3_meter;
  m.draw_ns = m.translate_ns = m.configure_ns = m.prepare_ns = 0;
  m.late_wait_ns = m.stage_wait_ns = 0;
  m.draws = m.translated = m.handed = 0;
  m.dead_raster_frame = 0;
}
// A draw that got the rasterizer-discard pipeline (ps5_dead_raster).
inline void Xps360Ss3DeadRaster(uint64_t vertex_shader_hash,
                                uint32_t vertex_count,
                                uint32_t render_pass_key, uint64_t frame) {
  Xps360Ss3Meter& m = xps360_ss3;
  ++m.dead_raster;
  ++m.dead_raster_frame;
  if (m.dead_raster_lines < 24 || !(m.dead_raster & 8191)) {
    ++m.dead_raster_lines;
    XELOGI("XPS360 ss3 dead raster: memory-export point draw, VS {:016X}, {} "
           "vertices, render pass key {:08X}, frame {} - rasterizer-discard "
           "pipeline (no geometry shader, no fragment stage); {} so far",
           vertex_shader_hash, vertex_count, render_pass_key, frame,
           m.dead_raster);
  }
}
}  // namespace
