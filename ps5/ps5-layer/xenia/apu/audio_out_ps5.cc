/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * PS5 sound through sceAudioOut (audio_out_ps5.h).                          *
 *  - ports belong to the system user (255): a game-user port can be refused *
 *    before anyone signs in;                                                *
 *  - 48 kHz signed 16-bit stereo, 256 samples per output call - exactly one *
 *    guest frame (256 samples a channel), so no resampling or re-blocking;  *
 *  - the guest's 5.1 (big-endian, one channel after the other) is downmixed *
 *    with Edge's XAudio2-style matrix;                                      *
 *  - XPS360 a51 (ps5_audio_output, off by default): 1 = 5.1 surround, an    *
 *    8-channel S16 port (L R C LFE Ls Rs Lb Rb) with the game's 5.1 passed  *
 *    straight through (backs silent; the console downmixes for its output). *
 *    No 3D Audio: the console's libSceAudio3d.sprx loads in an app (from    *
 *    /<sandbox word>/common/lib) but exports none of the sceAudio3d calls   *
 *    to it (dlsym ESRCH for all, console 2026-11-26), and the PS5's own 3D  *
 *    API (sceAudioOut2 contexts) has no public layout;                      *
 *  - nothing queued: silence goes out, so the port keeps its clock;         *
 *  - XPS360 au1 (GitHub issue #21, crackling in Renegade Ops, Ninja Gaiden *
 *    II, Metal Gear Rising): a jitter buffer - at the start and after the   *
 *    queue ran empty, silence until it holds ps5_audio_refill frames again  *
 *    (at most 12 grains), so a hiccup in the game's sound is one short gap,  *
 *    not crackling;                                                          *
 *  - a port that can't open: the driver releases slots at once, like the    *
 *    no-op driver, so the game never stalls waiting on sound.               *
 ******************************************************************************
 */

#include "xenia/apu/audio_out_ps5.h"

#include <pthread.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>

#include "xenia/apu/apu_flags.h"
#include "xenia/apu/conversion.h"
#include "xenia/apu/pacing_audio_driver.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"

#include <sys/stat.h>
#include <cmath>
#include <cstdio>

// XPS360 5l: sound measurement. The stats line says whether the game's sound
// arrived in time (gaps = silence the driver had to play), whether the port
// was fed late, and how loud / clipped the downmix is. The capture tees what
// goes to the speakers (and the guest's own 5.1 frames) into WAV files.
DEFINE_uint32(ps5_audio_stats, 10,
              "XPS360: seconds between 'XPS360 audio:' lines (gaps, late "
              "output, queue, peak, clipping). 0: off.",
              "XPS360");
// XPS360 au1: Edge's worker pumps the game's sound on its own 5.33 ms timer
// and the port plays on the console's clock, so the frames waiting between
// them (with 8 slots: up to 6) stayed wherever the start left them - Renegade
// Ops on one console: 6 one run, 1 the next. At 1 a 32 ms pause of the game's
// sound (seen in the stereo capture) emptied the port: holes of silence, heard
// as crackling. Now a run starts (and restarts after an empty queue) only with
// this many frames waiting; 0 = the old behaviour.
DEFINE_uint32(ps5_audio_refill, 6,
              "XPS360 au1: frames of game sound the output waits for before "
              "it starts, and again after it ran empty (a jitter buffer; "
              "6 = 32 ms). 0: start at once (old).",
              "XPS360");
DEFINE_uint32(ps5_audio_capture, 0,
              "XPS360: seconds of sound captured to /data/xps360/capture "
              "(out.wav = what the port played, guest6.wav = the guest's 5.1 "
              "float frames, grains.bin = per-256-sample timing). 0: off.",
              "XPS360");
DEFINE_uint32(ps5_audio_capture_delay, 30,
              "XPS360: seconds after the first sound frame before the "
              "capture starts.",
              "XPS360");
DEFINE_uint32(ps5_audio_capture_every, 0,
              "XPS360: start another capture this many seconds after the "
              "previous one started (files get _1, _2, ... ; at most 8). 0: "
              "one capture.",
              "XPS360");

// XPS360 a51: how game sound leaves the console. Off by default (stereo).
DEFINE_uint32(ps5_audio_output, 0,
              "XPS360: game sound output. 0: stereo (default). 1: 5.1 "
              "surround (an 8-channel port, the game's 5.1 straight through). "
              "Used when a game starts.",
              "XPS360");

extern "C" {
int32_t sceAudioOutInit(void);
int32_t sceAudioOutOpen(int32_t user_id, int32_t type, int32_t index,
                        uint32_t length, uint32_t frequency, uint32_t format);
int32_t sceAudioOutOutput(int32_t handle, const void* data);
int32_t sceAudioOutClose(int32_t handle);
void pthread_set_name_np(pthread_t thread, const char* name);
}

namespace xe {
namespace apu {
namespace ps5 {

namespace {
constexpr int32_t kSystemUser = 255;
constexpr int32_t kPortMain = 0;
constexpr uint32_t kFormatS16Stereo = 1;
constexpr uint32_t kFormatS16_8ch = 2;  // XPS360 a51: L R C LFE Ls Rs Lb Rb
std::once_flag g_init_once;

std::atomic<int> g_ports_open{0};

uint64_t NowUs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}

// XPS360 5l capture: one per launch (the first port that gets there).
std::atomic<bool> g_capture_taken{false};  // the first port owns them
#pragma pack(push, 1)
struct GrainRecord {
  uint8_t flag;         // 0 game frame, 1 gap (silence while playing), 2 idle
  uint8_t depth;        // frames still queued after this one was taken
  uint16_t interval;    // 10 us units: previous output return -> this one
  uint16_t block;       // 10 us units: time inside sceAudioOutOutput
  uint16_t submit_gap;  // 10 us units: longest gap between game submits
};
#pragma pack(pop)

void WriteWav(const char* path, const void* data, uint32_t bytes,
              uint16_t channels, uint16_t bits, bool is_float) {
  FILE* f = std::fopen(path, "wb");
  if (!f) {
    XELOGW("XPS360 audio capture: can't write {}", path);
    return;
  }
  const uint32_t rate = 48000;
  const uint16_t align = uint16_t(channels * bits / 8);
  uint8_t h[44];
  auto u32 = [&](int o, uint32_t v) { std::memcpy(h + o, &v, 4); };
  auto u16 = [&](int o, uint16_t v) { std::memcpy(h + o, &v, 2); };
  std::memcpy(h, "RIFF", 4);
  u32(4, 36 + bytes);
  std::memcpy(h + 8, "WAVEfmt ", 8);
  u32(16, 16);
  u16(20, is_float ? 3 : 1);
  u16(22, channels);
  u32(24, rate);
  u32(28, rate * align);
  u16(32, align);
  u16(34, bits);
  std::memcpy(h + 36, "data", 4);
  u32(40, bytes);
  std::fwrite(h, 1, 44, f);
  std::fwrite(data, 1, bytes, f);
  std::fclose(f);
}
}  // namespace

AudioOutDriver::AudioOutDriver(xe::threading::Semaphore* semaphore)
    : semaphore_(semaphore) {}

AudioOutDriver::~AudioOutDriver() { Shutdown(); }

bool AudioOutDriver::Initialize() {
  std::call_once(g_init_once, [] {
    const int32_t rc = sceAudioOutInit();
    XELOGI("AudioOut: init {:08X}", uint32_t(rc));
  });
  // XPS360 a51: the output the user chose (Settings > Sound > Audio output).
  mode_ = std::min<uint32_t>(cvars::ps5_audio_output, 1);
  channels_ = mode_ ? 8 : 2;
  port_ = sceAudioOutOpen(kSystemUser, kPortMain, 0, kGrain, 48000,
                          mode_ ? kFormatS16_8ch : kFormatS16Stereo);
  if (port_ < 0 && mode_) {
    XELOGW("XPS360 a51: 8-channel port refused {:08X}; stereo instead",
           uint32_t(port_));
    mode_ = 0;
    channels_ = 2;
    port_ = sceAudioOutOpen(kSystemUser, kPortMain, 0, kGrain, 48000,
                            kFormatS16Stereo);
  }
  if (port_ < 0) {
    XELOGW("AudioOut: port open failed {:08X} ({} open); this voice is silent",
           uint32_t(port_), g_ports_open.load());
    port_ = -1;
    return true;  // silent but paced: SubmitFrame releases at once
  }
  XELOGI("AudioOut: port {} open ({} open)", port_, ++g_ports_open);
  XELOGI("XPS360 a51: audio output {}, {} channels, 48 kHz S16, {} samples a "
         "grain",
         mode_ ? "5.1 surround" : "stereo", channels_, kGrain);
  running_ = true;
  thread_ = std::thread([this] { OutputLoop(); });
  return true;
}

void AudioOutDriver::Shutdown() {
  if (running_.exchange(false)) {
    cond_.notify_all();
    if (thread_.joinable()) thread_.join();
  }
  if (port_ >= 0) {
    sceAudioOutClose(port_);
    port_ = -1;
    --g_ports_open;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  queued_.clear();
  spare_.clear();
}

void AudioOutDriver::SubmitFrame(float* samples) {
  if (port_ < 0) {
    if (semaphore_) semaphore_->Release(1, nullptr);
    return;
  }
  bool dropped = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<float> frame;
    if (!spare_.empty()) {
      frame = std::move(spare_.back());
      spare_.pop_back();
    }
    frame.assign(samples, samples + kFrameSamplesMax);
    queued_.push_back(std::move(frame));
    // XPS360 5l: how evenly the game's frames arrive.
    const uint64_t now = NowUs();
    if (last_submit_us_) {
      submit_gap_max_us_ = std::max<uint32_t>(
          submit_gap_max_us_,
          uint32_t(std::min<uint64_t>(now - last_submit_us_, 0xFFFFFFFFu)));
    }
    last_submit_us_ = now;
    ++submits_;
    // Never let latency pile up: past the cap the oldest frame goes.
    if (queued_.size() > kMaxQueued) {
      spare_.push_back(std::move(queued_.front()));
      queued_.pop_front();
      dropped = true;
    }
  }
  cond_.notify_one();
  if (dropped && semaphore_) semaphore_->Release(1, nullptr);
}

void AudioOutDriver::Pause() { paused_ = true; }
void AudioOutDriver::Resume() { paused_ = false; }

void AudioOutDriver::OutputLoop() {
  pthread_set_name_np(pthread_self(), "XPS360 AudioOut");
  std::vector<float> frame;
  // XPS360 a51: up to 8 interleaved channels (stereo: 2).
  const uint32_t nch = channels_;
  float stereo[kGrain * 8];
  int16_t pcm[kGrain * 8];

  // XPS360 5l: one stats window.
  struct Window {
    uint64_t start_us = 0;
    uint32_t game = 0, gap_frames = 0, gap_events = 0, gap_run = 0,
             gap_run_max = 0, idle = 0;
    uint32_t interval_max_us = 0, late8 = 0, late11 = 0, block_max_us = 0;
    uint32_t depth_min = 0xFFFFFFFF, depth_max = 0;
    uint64_t depth_sum = 0;
    float peak = 0.0f;
    uint64_t clipped = 0;
    uint32_t submit_gap_max_us = 0, submits = 0;
    // Noise: energy of the second difference vs the signal (crunch / clicks
    // raise it), and samples that aren't finite numbers.
    double energy = 0.0, hf_energy = 0.0;
    uint32_t nonfinite = 0;
  } w;
  float prev1[8] = {}, prev2[8] = {};
  uint32_t capture_index = 0;
  uint64_t next_capture_us = 0;
  bool capture_owner = false;
  bool started = false;
  uint64_t first_frame_us = 0;
  // XPS360 au1: refilling the jitter buffer (silence out, no frame taken).
  bool refill = cvars::ps5_audio_refill > 0;
  uint32_t refill_grains = 0, refills = 0;
  uint64_t last_return_us = NowUs();
  w.start_us = last_return_us;

  // XPS360 5l capture buffers (filled only while capturing).
  bool capturing = false;
  size_t capture_grains = 0;
  std::vector<int16_t> cap_out;
  std::vector<float> cap_guest;
  std::vector<GrainRecord> cap_grains;

  while (running_) {
    bool have = false;
    uint32_t depth = 0;
    uint32_t submit_gap_us = 0;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      // Wait a little for a frame; past that, play silence to hold the clock.
      if (queued_.empty()) {
        cond_.wait_for(lock, std::chrono::milliseconds(4));
      }
      // XPS360 au1: the jitter buffer.
      const size_t target = std::min<size_t>(cvars::ps5_audio_refill, kMaxQueued - 1);
      if (refill && !paused_) {
        if (!target || queued_.size() >= target ||
            (!queued_.empty() && refill_grains >= 12)) {
          refill = false;
          if (started && refills <= 20) {
            XELOGI("XPS360 au1: sound refilled to {} frames after {} grains "
                   "of silence (refill #{})",
                   queued_.size(), refill_grains, refills);
          }
        } else if (!queued_.empty()) {
          ++refill_grains;
        }
      }
      if (!refill && !queued_.empty() && !paused_) {
        frame = std::move(queued_.front());
        queued_.pop_front();
        have = true;
      } else if (!refill && queued_.empty() && !paused_ && started && target) {
        // Ran empty: wait for the buffer to fill again.
        refill = true;
        refill_grains = 0;
        ++refills;
      }
      depth = uint32_t(queued_.size());
      submit_gap_us = submit_gap_max_us_;
      w.submit_gap_max_us = std::max(w.submit_gap_max_us, submit_gap_max_us_);
      w.submits += submits_;
      submits_ = 0;
      submit_gap_max_us_ = 0;
    }
    uint8_t flag = 0;
    if (have) {
      if (!started) {
        started = true;
        first_frame_us = NowUs();
      }
      ++w.game;
      w.gap_run = 0;
      if (nch == 2) {
        conversion::sequential_6_BE_to_interleaved_2_LE(stereo, frame.data(),
                                                        kGrain);
      } else {
        // XPS360 a51: the guest's FL FR C LFE BL BR straight into the port's
        // L R C LFE Ls Rs; Lb Rb silent.
        const uint32_t* be = reinterpret_cast<const uint32_t*>(frame.data());
        for (uint32_t i = 0; i < kGrain; ++i) {
          float* o = stereo + i * 8;
          for (uint32_t ch = 0; ch < 6; ++ch) {
            const uint32_t v = __builtin_bswap32(be[ch * kGrain + i]);
            std::memcpy(&o[ch], &v, 4);
          }
          o[6] = 0.0f;
          o[7] = 0.0f;
        }
      }
      const uint32_t master = std::min<uint32_t>(cvars::volume, 100);
      const float gain = volume_.load(std::memory_order_relaxed) *
                         (master / 100.0f) * 32767.0f;
      float peak = w.peak;
      uint32_t clipped = 0;
      for (uint32_t i = 0; i < kGrain * nch; ++i) {
        const float raw = stereo[i] * gain;
        const float a = std::fabs(raw);
        peak = std::max(peak, a);
        clipped += a > 32767.0f;
        const float v = std::clamp(raw, -32768.0f, 32767.0f);
        pcm[i] = int16_t(v);
      }
      w.peak = peak;
      w.clipped += clipped;
      double e = 0.0, hf = 0.0;
      uint32_t bad = 0;
      for (uint32_t i = 0; i < kGrain; ++i) {
        for (uint32_t c = 0; c < nch; ++c) {
          const float x = stereo[i * nch + c];
          if (!std::isfinite(x)) {
            ++bad;
            continue;
          }
          const float d2 = x - 2.0f * prev1[c] + prev2[c];
          e += double(x) * x;
          hf += double(d2) * d2;
          prev2[c] = prev1[c];
          prev1[c] = x;
        }
      }
      w.energy += e;
      w.hf_energy += hf;
      w.nonfinite += bad;
      if (capturing) {
        // The guest's own 5.1 frame as little-endian floats, interleaved
        // (FL FR C LFE BL BR).
        const uint32_t* be = reinterpret_cast<const uint32_t*>(frame.data());
        const size_t base = cap_guest.size();
        cap_guest.resize(base + kGrain * 6);
        for (uint32_t ch = 0; ch < 6; ++ch) {
          for (uint32_t i = 0; i < kGrain; ++i) {
            const uint32_t v = __builtin_bswap32(be[ch * kGrain + i]);
            std::memcpy(&cap_guest[base + i * 6 + ch], &v, 4);
          }
        }
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        spare_.push_back(std::move(frame));
      }
      w.depth_min = std::min(w.depth_min, depth);
      w.depth_max = std::max(w.depth_max, depth);
      w.depth_sum += depth;
    } else {
      std::memset(pcm, 0, sizeof(pcm));
      if (started && !paused_) {
        flag = 1;
        ++w.gap_frames;
        if (w.gap_run++ == 0) ++w.gap_events;
        w.gap_run_max = std::max(w.gap_run_max, w.gap_run);
      } else {
        flag = 2;
        ++w.idle;
      }
    }
    const uint64_t t0 = NowUs();
    sceAudioOutOutput(port_, pcm);  // blocks until the port takes it
    const uint64_t t1 = NowUs();
    if (have && semaphore_) semaphore_->Release(1, nullptr);
    const uint32_t interval =
        uint32_t(std::min<uint64_t>(t1 - last_return_us, 0xFFFFFFFFu));
    const uint32_t block = uint32_t(std::min<uint64_t>(t1 - t0, 0xFFFFFFFFu));
    last_return_us = t1;
    if (started) {
      w.interval_max_us = std::max(w.interval_max_us, interval);
      w.late8 += interval > 8000;
      w.late11 += interval > 10667;  // two grains: the port ran dry
      w.block_max_us = std::max(w.block_max_us, block);
    }

    // XPS360 5l capture.
    if (capturing) {
      cap_out.insert(cap_out.end(), pcm, pcm + kGrain * nch);
      GrainRecord r;
      r.flag = flag;
      r.depth = uint8_t(std::min<uint32_t>(depth, 255));
      r.interval = uint16_t(std::min<uint32_t>(interval / 10, 0xFFFF));
      r.block = uint16_t(std::min<uint32_t>(block / 10, 0xFFFF));
      r.submit_gap = uint16_t(std::min<uint32_t>(submit_gap_us / 10, 0xFFFF));
      cap_grains.push_back(r);
      if (cap_grains.size() >= capture_grains) {
        capturing = false;
        auto out = std::make_shared<std::vector<int16_t>>(std::move(cap_out));
        auto guest = std::make_shared<std::vector<float>>(std::move(cap_guest));
        auto grains =
            std::make_shared<std::vector<GrainRecord>>(std::move(cap_grains));
        const uint32_t idx = capture_index++;
        std::thread([out, guest, grains, idx, nch] {
          mkdir("/data/xps360/capture", 0777);
          char path[96];
          std::snprintf(path, sizeof(path), "/data/xps360/capture/out_%u.wav",
                        idx);
          WriteWav(path, out->data(), uint32_t(out->size() * 2), uint16_t(nch),
                   16, false);
          std::snprintf(path, sizeof(path),
                        "/data/xps360/capture/guest6_%u.wav", idx);
          WriteWav(path, guest->data(), uint32_t(guest->size() * 4), 6, 32,
                   true);
          std::snprintf(path, sizeof(path),
                        "/data/xps360/capture/grains_%u.bin", idx);
          if (FILE* f = std::fopen(path, "wb")) {
            std::fwrite(grains->data(), sizeof(GrainRecord), grains->size(),
                        f);
            std::fclose(f);
          }
          std::snprintf(path, sizeof(path), "/data/xps360/capture/done_%u.txt",
                        idx);
          if (FILE* f = std::fopen(path, "wb")) {
            std::fprintf(f, "grains %zu out %zu guest %zu\n", grains->size(),
                         out->size(), guest->size());
            std::fclose(f);
          }
          XELOGI("XPS360 audio capture {}: written ({} grains, {} game frames)",
                 idx, grains->size(), guest->size() / (kGrain * 6));
        }).detach();
      }
    } else if (started && cvars::ps5_audio_capture && capture_index < 8 &&
               t1 >= (next_capture_us
                          ? next_capture_us
                          : first_frame_us +
                                uint64_t(cvars::ps5_audio_capture_delay) *
                                    1000000u) &&
               (capture_owner ||
                (capture_owner = !g_capture_taken.exchange(true))) &&
               (capture_index == 0 || cvars::ps5_audio_capture_every)) {
      capturing = true;
      next_capture_us =
          t1 + uint64_t(std::max<uint32_t>(cvars::ps5_audio_capture_every,
                                           cvars::ps5_audio_capture)) *
                   1000000u;
      cap_out.clear();
      cap_guest.clear();
      cap_grains.clear();
      capture_grains =
          size_t(std::min<uint32_t>(cvars::ps5_audio_capture, 120)) * 48000 /
          kGrain;
      cap_out.reserve(capture_grains * kGrain * nch);
      cap_guest.reserve(capture_grains * kGrain * 6);
      cap_grains.reserve(capture_grains);
      XELOGI("XPS360 audio capture {}: started, {} grains", capture_index,
             capture_grains);
    }

    // XPS360 5l stats line.
    if (cvars::ps5_audio_stats &&
        t1 - w.start_us >= uint64_t(cvars::ps5_audio_stats) * 1000000u) {
      if (started) {
        const double secs = double(t1 - w.start_us) / 1e6;
        const double peak_db =
            w.peak > 0.0f ? 20.0 * std::log10(double(w.peak) / 32767.0)
                          : -120.0;
        XELOGI(
            "XPS360 audio: port {} {}ch {:.1f} s | game {} gap {} ({} events, "
            "longest {} grains) idle {} | submits {} gap max {:.1f} ms | "
            "out interval max {:.1f} ms, >8 ms {}, >10.7 ms {}, block max "
            "{:.1f} ms | queue min {} avg {:.1f} max {} | peak {:.1f} dBFS, "
            "clipped {} | hf {:.4f} nonfinite {}",
            port_, nch, secs, w.game, w.gap_frames, w.gap_events, w.gap_run_max,
            w.idle, w.submits, w.submit_gap_max_us / 1000.0,
            w.interval_max_us / 1000.0, w.late8, w.late11,
            w.block_max_us / 1000.0,
            w.depth_min == 0xFFFFFFFF ? 0u : w.depth_min,
            w.game ? double(w.depth_sum) / w.game : 0.0, w.depth_max, peak_db,
            w.clipped, w.energy > 0.0 ? w.hf_energy / w.energy : 0.0,
            w.nonfinite);
      }
      const uint32_t keep_run = w.gap_run;
      w = Window();
      w.gap_run = keep_run;
      w.start_us = t1;
    }
  }
}

std::unique_ptr<AudioSystem> AudioOutSystem::Create(cpu::Processor* processor) {
  return std::make_unique<AudioOutSystem>(processor);
}

AudioOutSystem::AudioOutSystem(cpu::Processor* processor)
    : AudioSystem(processor) {}

AudioOutSystem::~AudioOutSystem() = default;

void AudioOutSystem::Initialize() { AudioSystem::Initialize(); }

X_RESULT AudioOutSystem::CreateDriver(size_t index,
                                      xe::threading::Semaphore* semaphore,
                                      AudioDriver** out_driver) {
  auto driver = std::make_unique<AudioOutDriver>(semaphore);
  driver->Initialize();
  *out_driver = driver.release();
  return X_STATUS_SUCCESS;
}

// Media-player / XMP voices: paced and discarded, as on the no-op system.
AudioDriver* AudioOutSystem::CreateDriver(xe::threading::Semaphore* semaphore,
                                          uint32_t frequency, uint32_t channels,
                                          bool need_format_conversion) {
  if (!channels || channels > AudioDriver::kFrameSamplesMax) {
    return nullptr;
  }
  return new PacingAudioDriver(semaphore, frequency,
                               AudioDriver::kFrameSamplesMax / channels);
}

}  // namespace ps5
}  // namespace apu
}  // namespace xe
