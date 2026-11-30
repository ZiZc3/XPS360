/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 sound (ui2). See sound.h.                                            *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/sound.h"

#include <pthread.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "xenia/app_ps5/xps360_library.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"

// XPS360 ui6: Settings > Sound.
DEFINE_bool(ps5_ui_sounds, true,
            "XPS360 ui6: dashboard and Guide sounds on (launcher v2).", "XPS360");
DEFINE_int32(ps5_ui_volume, 100,
             "XPS360 ui6: dashboard and Guide sound volume, 0-100 %.", "XPS360");

extern "C" {
int32_t sceAudioOutInit(void);
int32_t sceAudioOutOpen(int32_t user_id, int32_t type, int32_t index,
                        uint32_t length, uint32_t frequency, uint32_t format);
int32_t sceAudioOutOutput(int32_t handle, const void* data);
void __real_pthread_set_name_np(pthread_t thread, const char* name);
}

namespace xps360::xui::sound {

namespace {

constexpr uint32_t kRate = 48000;
constexpr uint32_t kGrain = 256;
constexpr int kVoices = 8;
constexpr const char* kCueNames[] = {"move",        "select",      "back",
                                     "pivot",       "start",       "guide_open",
                                     "guide_close", "guide_focus", "guide_back",
                                     "toast"};
static_assert(sizeof(kCueNames) / sizeof(kCueNames[0]) == size_t(Cue::kCount));
// ui4: the game process' mixer sleeps while nothing plays (no wake-ups in a
// game unless a Guide / toast sound is on).
bool g_game_mode = false;
std::condition_variable g_wake;

struct Clip {
  std::vector<int16_t> pcm;  // stereo interleaved, 48 kHz
};

struct Voice {
  std::shared_ptr<const Clip> clip;
  size_t pos = 0;  // frames
};

std::array<std::shared_ptr<const Clip>, size_t(Cue::kCount)> g_clips;
std::mutex g_mutex;
Voice g_voices[kVoices];
std::atomic<bool> g_started{false};
int32_t g_port = -1;

uint32_t U32(const uint8_t* p) { return p[0] | p[1] << 8 | p[2] << 16 | uint32_t(p[3]) << 24; }
uint16_t U16(const uint8_t* p) { return uint16_t(p[0] | p[1] << 8); }

// RIFF WAVE -> 48 kHz stereo int16. Null if the format is not one we read.
std::shared_ptr<Clip> LoadWav(const std::string& path) {
  const std::string file = launcher::ReadSmallFile(path);
  if (file.size() < 44) return nullptr;
  const auto* d = reinterpret_cast<const uint8_t*>(file.data());
  if (std::memcmp(d, "RIFF", 4) || std::memcmp(d + 8, "WAVE", 4)) return nullptr;
  uint16_t format = 0, channels = 0, bits = 0;
  uint32_t rate = 0;
  const uint8_t* data = nullptr;
  uint32_t data_size = 0;
  for (size_t at = 12; at + 8 <= file.size();) {
    const uint32_t size = U32(d + at + 4);
    if (!std::memcmp(d + at, "fmt ", 4) && size >= 16 && at + 8 + 16 <= file.size()) {
      format = U16(d + at + 8);
      channels = U16(d + at + 10);
      rate = U32(d + at + 12);
      bits = U16(d + at + 22);
      if (format == 0xFFFE && size >= 40) format = U16(d + at + 8 + 24);
    } else if (!std::memcmp(d + at, "data", 4)) {
      data = d + at + 8;
      data_size = uint32_t(std::min<size_t>(size, file.size() - at - 8));
    }
    at += 8 + size + (size & 1);
  }
  if (!data || !rate || channels < 1 || channels > 8) return nullptr;
  const bool pcm16 = format == 1 && bits == 16, pcm24 = format == 1 && bits == 24;
  const bool f32 = format == 3 && bits == 32;
  if (!pcm16 && !pcm24 && !f32) return nullptr;
  const uint32_t bytes = bits / 8;
  const size_t frames = data_size / (bytes * channels);
  auto sample = [&](size_t frame, int ch) -> float {
    const uint8_t* s = data + (frame * channels + std::min<int>(ch, channels - 1)) * bytes;
    if (pcm16) return int16_t(U16(s)) / 32768.0f;
    if (pcm24) return float(int32_t(uint32_t(s[0]) << 8 | uint32_t(s[1]) << 16 | uint32_t(s[2]) << 24) >> 8) / 8388608.0f;
    float f;
    std::memcpy(&f, s, 4);
    return f;
  };
  auto clip = std::make_shared<Clip>();
  const size_t out_frames = size_t(double(frames) * kRate / rate);
  clip->pcm.resize(out_frames * 2);
  for (size_t i = 0; i < out_frames; ++i) {
    const double src = double(i) * rate / kRate;
    const size_t a = std::min(size_t(src), frames - 1), b = std::min(a + 1, frames - 1);
    const float t = float(src - double(a));
    for (int c = 0; c < 2; ++c) {
      const float v = sample(a, c) * (1 - t) + sample(b, c) * t;
      clip->pcm[i * 2 + c] = int16_t(std::clamp(v, -1.0f, 1.0f) * 32767.0f);
    }
  }
  return clip;
}

void MixLoop() {
  __real_pthread_set_name_np(pthread_self(), "XPS360 UI sound");
  std::vector<int32_t> acc(kGrain * 2);
  std::vector<int16_t> out(kGrain * 2);
  int silent = 0;
  for (;;) {
    std::fill(acc.begin(), acc.end(), 0);
    {
      std::unique_lock<std::mutex> lock(g_mutex);
      if (g_game_mode) {
        bool any = false;
        for (const Voice& v : g_voices) any |= bool(v.clip);
        silent = any ? 0 : silent + 1;
        if (silent > 8) {  // a few silent grains out, then sleep
          g_wake.wait(lock, [] {
            for (const Voice& v : g_voices) {
              if (v.clip) return true;
            }
            return false;
          });
          silent = 0;
        }
      }
      for (Voice& v : g_voices) {
        if (!v.clip) continue;
        const size_t frames = v.clip->pcm.size() / 2;
        for (uint32_t i = 0; i < kGrain && v.pos < frames; ++i, ++v.pos) {
          acc[i * 2] += v.clip->pcm[v.pos * 2];
          acc[i * 2 + 1] += v.clip->pcm[v.pos * 2 + 1];
        }
        if (v.pos >= frames) v.clip.reset();
      }
    }
    // ui6: Settings > Sound volume (read every grain: changes apply live).
    const int32_t vol = std::clamp<int32_t>(cvars::ps5_ui_volume, 0, 100);
    for (size_t i = 0; i < acc.size(); ++i) {
      out[i] = int16_t(std::clamp(acc[i] * vol / 100, -32768, 32767));
    }
    sceAudioOutOutput(g_port, out.data());  // blocks one grain (5.3 ms)
  }
}

}  // namespace

void Start(bool game_overlay) {
  if (g_started.exchange(true)) return;
  g_game_mode = game_overlay;
  int found = 0;
  std::string names;
  for (size_t i = 0; i < size_t(Cue::kCount); ++i) {
    // The launcher: its five cues; the game: select + the Guide / toast.
    const bool overlay_cue = i >= size_t(Cue::kGuideOpen);
    if (game_overlay ? !(overlay_cue || i == size_t(Cue::kSelect)) : overlay_cue) {
      continue;
    }
    for (const char* dir : {"/data/xps360/launcher/sounds",
                            "/data/xps360/launcher/dash/sounds"}) {
      const std::string path = std::string(dir) + "/" + kCueNames[i] + ".wav";
      if (auto clip = LoadWav(path)) {
        g_clips[i] = clip;
        names += std::string(" ") + kCueNames[i] + "=" + path;
        ++found;
        break;
      }
    }
  }
  if (!found) {
    XELOGI("XPS360 ui sound: no cue files (sounds/ or dash/sounds/) - silent, "
           "no audio port");
    return;
  }
  sceAudioOutInit();
  g_port = sceAudioOutOpen(255, 0, 0, kGrain, kRate, 1 /* S16 stereo */);
  if (g_port < 0) {
    XELOGW("XPS360 ui sound: port open failed {:08X}", uint32_t(g_port));
    return;
  }
  XELOGI("XPS360 ui sound: {} cues, port {}:{}", found, g_port, names);
  std::thread(MixLoop).detach();
}

void Play(Cue cue) {
  if (g_port < 0 || !cvars::ps5_ui_sounds) return;  // ui6: sounds off
  auto clip = g_clips[size_t(cue)];
  if (!clip) return;
  std::lock_guard<std::mutex> lock(g_mutex);
  Voice* pick = &g_voices[0];
  for (Voice& v : g_voices) {
    if (!v.clip) {
      pick = &v;
      break;
    }
    if (v.pos > pick->pos) pick = &v;  // else steal the oldest
  }
  pick->clip = clip;
  pick->pos = 0;
  g_wake.notify_one();
}

}  // namespace xps360::xui::sound
