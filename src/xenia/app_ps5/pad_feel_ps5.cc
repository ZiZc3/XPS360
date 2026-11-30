/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 hapt: HD haptics for game rumble + adaptive triggers. See           *
 * pad_feel_ps5.h.                                                            *
 * SPDX-License-Identifier: GPL-3.0-or-later (the vibration-port approach and *
 * the rumble synthesis: XPSemu haptics_ps5.c, adapted from ProsperoEden /    *
 * BlackBearReloaded headless/pad_haptics.cpp; credited in Credits). The      *
 * trigger presets are XPSemu's (patches 266-267).                            *
 ******************************************************************************
 */

#include "xenia/app_ps5/pad_feel_ps5.h"

#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/xps360_pause.h"
#include "xenia/emulator.h"
#include "xenia/kernel/kernel_state.h"

DEFINE_bool(ps5_hd_haptics, true,
            "XPS360 hapt: games' rumble on the DualSense's HD haptics (the "
            "pad's two voice-coil actuators: the 360's heavy left motor low "
            "and on the left, its light right motor higher and on the right). "
            "Off or when the pad refuses it: the plain motors, as before.",
            "XPS360");
DEFINE_int32(ps5_hd_haptics_intensity, 100,
             "XPS360 hapt: how strong games' rumble is, 0-100 % (HD haptics "
             "and the plain motors).",
             "XPS360");
DEFINE_int32(ps5_adaptive_triggers, 1,
             "XPS360 hapt: DualSense adaptive triggers in games: 0 off, 1 by "
             "game (racing = pedals, shooters = gun trigger, others off), 2 "
             "light, 3 strong, 4 pedals, 5 gun trigger (every game). Off in "
             "the Guide, while paused and when leaving.",
             "XPS360");
DEFINE_int32(ps5_adaptive_triggers_game, -1,
             "XPS360 hapt: one game's own trigger mode (put it in the game's "
             "toml: games/<name>.toml or config/<TITLEID>.toml): -1 = as all "
             "games (ps5_adaptive_triggers), else 0-5 as that option.",
             "XPS360");
DEFINE_bool(ps5_pad_feel_selftest, false,
            "XPS360 hapt: test tool - a game process plays the Settings test "
            "pattern (rumble levels + triggers) once, 8 s after the title "
            "starts, and logs every step. Off for players.",
            "XPS360");
DEFINE_int32(ps5_pad_feel_guide_delay_ms, 350,
             "XPS360 gkb: when the Guide / keyboard opens or the game pauses, "
             "the pad requests (plain motors still, triggers off) wait this "
             "long, so they never meet the overlay's open animation (HD "
             "haptics go silent at once: no pad request). 0 = at once.",
             "XPS360");
DEFINE_bool(ps5_pad_light_player, true,
            "XPS360 nt: in a game each DualSense's light bar shows its player, "
            "as the 360's Ring of Light: 1 green, 2 blue, 3 red, 4 yellow. Back "
            "to the console's own colour when leaving the game. Off: the "
            "console's colours.",
            "XPS360");

extern "C" {
int scePadSetLightBar(int32_t handle, const void* colour);  // XPS360 nt
int scePadResetLightBar(int32_t handle);
int sceAudioOutOpen(int32_t user_id, int32_t type, int32_t index, uint32_t len,
                    uint32_t freq, uint32_t param);
int sceAudioOutOutput(int32_t handle, const void* buf);
int sceAudioOutClose(int32_t handle);
int scePadSetVibrationMode(int32_t handle, int32_t mode);
int scePadSetVibration(int32_t handle, const void* param);
int scePadSetTriggerEffect(int32_t handle, const void* param);
void __real_pthread_set_name_np(pthread_t thread, const char* name);
}
int32_t XPS360PadHandle();  // dualsense_input_ps5.cc
int32_t XPS360PadUser();
extern std::atomic<uint32_t> xps360_guide_input;  // 2 = the Guide is open

namespace xps360::padfeel {

namespace {

constexpr int kPortType = 10;  // the pad's vibration audio port
constexpr uint32_t kGrain = 256, kRate = 48000;  // 5.3 ms blocks
constexpr uint32_t kFormatS16Stereo = 1, kFormatF32Stereo = 4;
constexpr int kModeAdvanced = 1, kModeCompatible = 2;
constexpr int kFailuresToFallback = 40;
// The port of a process that just ended (the dashboard's, a killed game's)
// can stay taken for a while (console: 8026000F for 5-25 s), so tries go
// on: every 5 s for the first 6, then every 15 s.
constexpr int kFastTries = 6;
constexpr int kRetryMs = 5000;
// XPSemu's figures (from ProsperoEden): envelope rate per sample, noise low
// pass, the signal's headroom in S16.
constexpr float kEnvelopeRate = 0.02f;
constexpr float kNoiseLowPass = 0.08f;
constexpr float kHeadroom = 26000.0f;
// How much of each motor the other actuator gets (the 360's heavy motor sits
// in the left grip, the light one in the right; 0.45 keeps both felt).
constexpr float kCross = 0.45f;

enum State : int { kNone = 0, kOpening = 1, kHd = 2, kClassic = 3 };

struct Player {
  std::atomic<int32_t> user{-1}, handle{-1};
  // The stream (worker thread).
  std::mutex mutex;
  std::condition_variable cv;
  std::thread thread;
  std::atomic<int> state{kNone};
  std::atomic<bool> stop{false};
  int port = -1;
  bool f32 = false;
  // The game's motor levels (0-65535) and their perceptual levels.
  std::atomic<uint32_t> motors{0};  // large << 16 | small
  std::atomic<float> level_large{0}, level_small{0};
  // The dashboard's tick (under mutex).
  bool tick_pending = false;
  float tick_hz = 0, tick_amp = 0, tick_tau = 0, tick_len = 0;
  // The plain motors (under mutex): last sent.
  uint8_t classic[2] = {0, 0};
  bool classic_any = false;
  // Log.
  std::atomic<uint32_t> changes{0};
  // XPS360 nt: the light bar - set again (the pad came back), set by us.
  std::atomic<bool> light_again{false}, lit{false};
};
Player g_players[4];

// XPS360 nt: the players' light bar colours (ScePadLightBarParam r, g, b):
// the 360's Ring of Light order. Player 1's green = the dashboard's Xbox
// green (xui360/haptics.cc), so the pad stays green from dashboard to game.
constexpr uint8_t kPlayerLight[4][4] = {
    {0x10, 0xC8, 0x10, 0},  // 1 green
    {0x00, 0x50, 0xFF, 0},  // 2 blue
    {0xFF, 0x10, 0x10, 0},  // 3 red
    {0xFF, 0xC0, 0x00, 0},  // 4 yellow
};
const char* const kPlayerLightName[4] = {"green", "blue", "red", "yellow"};

std::atomic<bool> g_closed{false};   // Leave / CloseAll: nothing starts again
std::atomic<bool> g_muted{false};    // Guide open / paused / leaving
std::atomic<bool> g_test_running{false};
std::atomic<bool> g_watch_started{false};
std::atomic<bool> g_left{false};
std::mutex g_trigger_mutex;

int64_t NowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

float Gain() {
  return std::clamp(int(cvars::ps5_hd_haptics_intensity), 0, 100) / 100.0f;
}

// ------------------------------------------------------------ the stream
float Noise(uint32_t* rng) {
  *rng = *rng * 1664525u + 1013904223u;
  return float((*rng >> 9) & 0xFFFFu) / 32768.0f - 1.0f;
}

int16_t ToS16(float s) {
  const float v = s * kHeadroom;
  return v >= 32767.0f ? 32767 : v <= -32768.0f ? -32768 : int16_t(v);
}

bool OpenPort(Player& p, int index, bool log) {
  const int32_t user = p.user.load(), handle = p.handle.load();
  if (user < 0 || handle < 0) return false;
  int port = sceAudioOutOpen(user, kPortType, 0, kGrain, kRate, kFormatS16Stereo);
  bool f32 = false;
  if (port < 0) {
    const int first = port;
    port = sceAudioOutOpen(user, kPortType, 0, kGrain, kRate, kFormatF32Stereo);
    f32 = port >= 0;
    if (log) XELOGI("XPS360 hapt: player {} S16 vibration port refused ({:08X}), F32: {:08X}",
           index + 1, uint32_t(first), uint32_t(port));
  }
  if (port < 0) {
    if (log) XELOGW("XPS360 hapt: player {}: no vibration audio port ({:08X}) - plain motors",
           index + 1, uint32_t(port));
    return false;
  }
  // The plain motors still, then the actuators ours.
  const uint8_t still[2] = {0, 0};
  scePadSetVibration(handle, still);
  const int mode = scePadSetVibrationMode(handle, kModeAdvanced);
  if (mode != 0) {
    sceAudioOutClose(port);
    XELOGW("XPS360 hapt: player {}: advanced vibration refused ({:08X}) - plain motors",
           index + 1, uint32_t(mode));
    return false;
  }
  p.port = port;
  p.f32 = f32;
  XELOGI("XPS360 hapt: player {} on HD haptics (user {:08X}, pad {:08X}, port {}, {}, "
         "intensity {} %)",
         index + 1, uint32_t(user), uint32_t(handle), port, f32 ? "f32" : "s16",
         int(cvars::ps5_hd_haptics_intensity));
  return true;
}

void ClosePort(Player& p) {
  if (p.port >= 0) {
    sceAudioOutClose(p.port);
    p.port = -1;
  }
  const int32_t handle = p.handle.load();
  if (handle >= 0) scePadSetVibrationMode(handle, kModeCompatible);
}

// Plays until stop (true) or the port fails (false).
bool Stream(Player& p, int index) {
  static thread_local int16_t s16[kGrain * 2];
  static thread_local float f32[kGrain * 2];
  uint32_t rng = 0x9E3779B9u * uint32_t(index + 1);
  double ph_large = 0, ph_small = 0, ph_tick = 0;
  float env_large = 0, env_small = 0, noise_l = 0, noise_r = 0;
  // The tick (dashboard): frames left, its shape.
  bool tick_on = false;
  uint32_t tick_t = 0, tick_frames = 0;
  float tick_hz = 0, tick_amp = 0, tick_tau = 1;
  int failures = 0, silent_blocks = 0;
  // Log window.
  int64_t log_at = NowMs() + 2000;
  int peak_l = 0, peak_r = 0;
  uint32_t blocks = 0;
  bool window_sound = false;
  for (;;) {
    if (p.stop.load()) return true;
    const float gain = g_muted.load(std::memory_order_relaxed) ? 0.0f : Gain();
    const float ll = p.level_large.load(std::memory_order_relaxed);
    const float ls = p.level_small.load(std::memory_order_relaxed);
    const float al = ll * gain, as = ls * gain;
    {
      std::unique_lock<std::mutex> lock(p.mutex);
      if (p.tick_pending) {  // a newer tick replaces this one at once
        p.tick_pending = false;
        tick_on = true;
        tick_t = 0;
        tick_frames = uint32_t(p.tick_len * kRate);
        tick_hz = p.tick_hz;
        tick_amp = p.tick_amp;
        tick_tau = std::max(p.tick_tau, 0.001f);
        ph_tick = 0;
      }
      const bool idle = al <= 0.0f && as <= 0.0f && env_large < 1e-4f &&
                        env_small < 1e-4f && !tick_on;
      if (idle && silent_blocks >= 8) {
        // Nothing to play: wait (no port writes) until rumble or a tick.
        p.cv.wait_for(lock, std::chrono::milliseconds(50));
        continue;
      }
      silent_blocks = idle ? silent_blocks + 1 : 0;
    }
    const float hz_large = 45.0f + 30.0f * ll, hz_small = 160.0f + 80.0f * ls;
    int16_t* out = s16;
    for (uint32_t i = 0; i < kGrain; ++i) {
      env_large += (al - env_large) * kEnvelopeRate;
      env_small += (as - env_small) * kEnvelopeRate;
      noise_l += kNoiseLowPass * (Noise(&rng) - noise_l);
      noise_r += kNoiseLowPass * (Noise(&rng) - noise_r);
      ph_large += hz_large / kRate;
      ph_small += hz_small / kRate;
      if (ph_large >= 1.0) ph_large -= 1.0;
      if (ph_small >= 1.0) ph_small -= 1.0;
      const float sl = std::sin(float(6.283185307179586 * ph_large));
      const float ss = std::sin(float(6.283185307179586 * ph_small));
      // Heavy motor: left actuator (the right one gets kCross of it); light
      // motor: right actuator (the left gets kCross). XPSemu's band mix.
      float left = env_large * (0.70f * sl + 0.50f * noise_l) +
                   kCross * env_small * (0.55f * ss + 0.45f * noise_r);
      float right = kCross * env_large * (0.70f * sl + 0.50f * noise_r) +
                    env_small * (0.55f * ss + 0.45f * noise_l);
      if (tick_on) {
        if (tick_t < tick_frames) {
          const float sec = float(tick_t) / kRate;
          const float attack = std::min(1.0f, sec / 0.002f);
          const float v = tick_amp * attack * std::exp(-sec / tick_tau) *
                          std::sin(float(6.283185307179586 * ph_tick));
          ph_tick += tick_hz / kRate;
          if (ph_tick >= 1.0) ph_tick -= 1.0;
          left += v;
          right += v;
          ++tick_t;
        } else {
          tick_on = false;
        }
      }
      out[2 * i] = ToS16(left);
      out[2 * i + 1] = ToS16(right);
      peak_l = std::max(peak_l, std::abs(int(out[2 * i])));
      peak_r = std::max(peak_r, std::abs(int(out[2 * i + 1])));
      if (p.f32) {
        f32[2 * i] = out[2 * i] / 32768.0f;
        f32[2 * i + 1] = out[2 * i + 1] / 32768.0f;
      }
    }
    ++blocks;
    window_sound |= peak_l > 0 || peak_r > 0;
    if (sceAudioOutOutput(p.port, p.f32 ? static_cast<const void*>(f32)
                                         : static_cast<const void*>(s16)) < 0) {
      if (++failures >= kFailuresToFallback) {
        XELOGW("XPS360 hapt: player {}'s stream failed {} times - plain motors",
               index + 1, failures);
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    } else {
      failures = 0;
    }
    if (const int64_t now = NowMs(); now >= log_at) {
      if (window_sound) {
        const uint32_t m = p.motors.load();
        XELOGI("XPS360 hapt: player {} HD out: motors L {:04X} R {:04X} -> level L "
               "{:.2f} R {:.2f} ({:.0f} / {:.0f} Hz, {} %{}), peak out L {} R {} of "
               "32767, {} blocks",
               index + 1, m >> 16, m & 0xFFFF, ll, ls, hz_large, hz_small,
               int(gain * 100.0f + 0.5f), g_muted.load() ? ", muted" : "", peak_l,
               peak_r, blocks);
      }
      log_at = now + 2000;
      peak_l = peak_r = 0;
      blocks = 0;
      window_sound = false;
    }
  }
}

void Worker(int index) {
  Player& p = g_players[index];
  {
    char name[32];
    std::snprintf(name, sizeof(name), "XPS360 haptics %d", index + 1);
    __real_pthread_set_name_np(pthread_self(), name);
  }
  int tries = 0;
  while (!p.stop.load()) {
    ++tries;
    if (OpenPort(p, index, tries <= kFastTries)) {
      p.state.store(kHd);
      const bool stopped = Stream(p, index);
      std::lock_guard<std::mutex> lock(p.mutex);
      ClosePort(p);
      if (stopped) break;
    }
    // Plain motors meanwhile; another try in a while (XPSemu: 5 tries, 5 s).
    p.state.store(kClassic);
    if (tries == kFastTries) {
      XELOGW("XPS360 hapt: player {}: {} tries - plain motors meanwhile, trying "
             "every 15 s",
             index + 1, tries);
    }
    std::unique_lock<std::mutex> lock(p.mutex);
    p.cv.wait_for(lock,
                  std::chrono::milliseconds(tries < kFastTries ? kRetryMs : 3 * kRetryMs),
                  [&] { return p.stop.load(); });
  }
}

// Starts a player's stream (once). False: the plain motors carry it.
bool EnsureStream(int index) {
  Player& p = g_players[index];
  const int s = p.state.load(std::memory_order_acquire);
  if (s == kHd) return true;
  if (s != kNone || g_closed.load()) return false;
  std::lock_guard<std::mutex> lock(p.mutex);
  if (p.state.load() != kNone) return p.state.load() == kHd;
  p.state.store(kOpening);
  p.stop.store(false);
  p.thread = std::thread(Worker, index);
  return false;
}

void StopStream(Player& p) {
  p.stop.store(true);
  p.cv.notify_all();
  if (p.thread.joinable()) p.thread.join();
  p.state.store(kNone);
  p.level_large.store(0);
  p.level_small.store(0);
  p.motors.store(0);
}

void SendClassic(Player& p, int32_t handle, uint8_t large, uint8_t small) {
  // Only on a change: GTA IV sets "off" every frame (run 24), and each call
  // is a request to the pad.
  std::lock_guard<std::mutex> lock(p.mutex);
  if (p.classic_any && p.classic[0] == large && p.classic[1] == small) return;
  p.classic[0] = large;
  p.classic[1] = small;
  p.classic_any = true;
  const uint8_t param[2] = {large, small};
  scePadSetVibration(handle, param);
}

void RumbleImpl(int player, int32_t user, int32_t handle, uint16_t large,
                uint16_t small) {
  if (player < 0 || player > 3 || handle < 0) return;
  Player& p = g_players[player];
  if (p.handle.load(std::memory_order_relaxed) != handle) {
    p.handle.store(handle);
    p.user.store(user);
  }
  const uint32_t motors = uint32_t(large) << 16 | small;
  const uint32_t before = p.motors.exchange(motors, std::memory_order_relaxed);
  if (before != motors) {
    const uint32_t n = p.changes.fetch_add(1, std::memory_order_relaxed);
    if (n < 24) {
      XELOGI("XPS360 hapt: player {} rumble {:04X} / {:04X} ({}{})", player + 1,
             large, small,
             p.state.load() == kHd ? "HD haptics" : "plain motors",
             g_test_running.load() ? ", test" : "");
    }
  }
  // Perceptual curve (weak rumble still felt): XPSemu pow(level, 0.6).
  const float ll = std::pow(large / 65535.0f, 0.6f);
  const float ls = std::pow(small / 65535.0f, 0.6f);
  const bool hd_wanted = !g_closed.load(std::memory_order_relaxed) &&
                         (cvars::ps5_hd_haptics || p.state.load() == kHd);
  if (hd_wanted && user >= 0) {
    const bool was_zero = p.level_large.load(std::memory_order_relaxed) <= 0.0f &&
                          p.level_small.load(std::memory_order_relaxed) <= 0.0f;
    p.level_large.store(ll, std::memory_order_relaxed);
    p.level_small.store(ls, std::memory_order_relaxed);
    if (EnsureStream(player)) {
      if (was_zero && (ll > 0 || ls > 0)) p.cv.notify_one();
      return;
    }
    if (p.state.load() == kOpening) return;  // a moment: the port is opening
  }
  // The plain motors (HD off, refused or failing).
  const float gain = g_muted.load(std::memory_order_relaxed) ? 0.0f : Gain();
  SendClassic(p, handle, uint8_t(std::lround((large >> 8) * gain)),
              uint8_t(std::lround((small >> 8) * gain)));
}

// ------------------------------------------------------------ triggers
struct TriggerCommand {
  uint32_t mode;  // 0 off, 1 feedback, 2 weapon, 3 vibration
  uint8_t reserved[4];
  uint8_t data[48];
};
struct TriggerParam {
  uint8_t mask;  // 1 L2, 2 R2
  uint8_t reserved[7];
  TriggerCommand command[2];  // [0] L2, [1] R2
};
static_assert(sizeof(TriggerParam) == 120, "ScePadTriggerEffectParam is 120 bytes");

void Feedback(TriggerCommand& c, uint8_t position, uint8_t strength) {
  c.mode = 1;
  c.data[0] = position;  // 0-9: where the resistance starts
  c.data[1] = strength;  // 1-8
}

// The presets (XPSemu patches 266-267 for pedals / gun; light / strong ours).
int SetTriggers(int32_t handle, int mode) {
  if (handle < 0) return -1;
  TriggerParam t;
  std::memset(&t, 0, sizeof(t));
  t.mask = 3;
  switch (mode) {
    case kTriggersLight:
      Feedback(t.command[0], 2, 2);
      Feedback(t.command[1], 2, 2);
      break;
    case kTriggersStrong:
      Feedback(t.command[0], 1, 6);
      Feedback(t.command[1], 1, 6);
      break;
    case kTriggersPedals:
      Feedback(t.command[0], 1, 6);  // brake: firm from near its start
      Feedback(t.command[1], 2, 3);  // gas: lighter
      break;
    case kTriggersGun:
      t.command[1].mode = 2;  // weapon: a section that gives way
      t.command[1].data[0] = 4;  // start position
      t.command[1].data[1] = 6;  // end position
      t.command[1].data[2] = 6;  // strength
      break;
    default:
      break;  // off: both mode 0
  }
  std::lock_guard<std::mutex> lock(g_trigger_mutex);
  return scePadSetTriggerEffect(handle, &t);
}

bool HasWord(const std::string& text, const char* word) {
  const size_t n = std::strlen(word);
  for (size_t at = text.find(word); at != std::string::npos;
       at = text.find(word, at + 1)) {
    const bool left = at == 0 || !std::isalnum(uint8_t(text[at - 1]));
    const bool right =
        at + n >= text.size() || !std::isalnum(uint8_t(text[at + n]));
    if (left && right) return true;
  }
  return false;
}

// The game's kind for "by game" (XPSemu's TriggersBuiltIn idea, 360 titles).
int AutoKind(uint32_t title_id, const std::string& title_name) {
  static constexpr struct {
    uint32_t id;
    int kind;
  } kIds[] = {
      {0x4D5309C9, kTriggersPedals},  // Forza Horizon
      {0x4D5307F9, kTriggersPedals},  // Project Gotham Racing 4
      {0x545407F8, kTriggersPedals},  // Midnight Club: Los Angeles
      {0x545407F2, kTriggersPedals},  // Grand Theft Auto IV
      {0x545408B8, kTriggersPedals},  // Grand Theft Auto: San Andreas
      {0x4D5307E6, kTriggersGun},     // Halo 3
      {0x4D5307D5, kTriggersGun},     // Gears of War
      {0x4541098E, kTriggersGun},     // Crysis 3
  };
  for (const auto& e : kIds) {
    if (e.id == title_id) return e.kind;
  }
  std::string n = title_name;
  std::transform(n.begin(), n.end(), n.begin(),
                 [](unsigned char c) { return char(std::tolower(c)); });
  static const char* const kDriving[] = {
      "forza", "project gotham", "need for speed", "burnout", "midnight club",
      "grand theft auto", "dirt", "grid", "ridge racer", "test drive",
      "split/second", "sega rally", "outrun", "out run", "nascar", "f1",
      "formula 1", "colin mcrae", "juiced", "full auto", "hydro thunder",
      "wrc", "rallisport", "blur", "driver", "the crew", "motogp"};
  static const char* const kShooter[] = {
      "halo", "gears of war", "call of duty", "battlefield", "crysis",
      "bioshock", "borderlands", "far cry", "rainbow six", "ghost recon",
      "left 4 dead", "orange box", "half-life", "perfect dark",
      "timesplitters", "medal of honor", "f.e.a.r", "fear", "doom",
      "wolfenstein", "rage", "homefront", "bulletstorm", "lost planet",
      "red faction", "quake", "prey", "unreal tournament", "titanfall",
      "destiny", "metro 2033", "spec ops", "army of two", "dead space",
      "max payne", "killzone", "resistance"};
  for (const char* w : kDriving) {
    if (HasWord(n, w)) return kTriggersPedals;
  }
  for (const char* w : kShooter) {
    if (HasWord(n, w)) return kTriggersGun;
  }
  return kTriggersOff;
}

// ------------------------------------------------------------ watcher
void TestPattern(bool from_selftest);

void Watch() {
  __real_pthread_set_name_np(pthread_self(), "XPS360 pad feel");
  int32_t applied_handle[4] = {-1, -1, -1, -1};
  int applied_mode[4] = {-1, -1, -1, -1};
  int32_t light_handle[4] = {-1, -1, -1, -1};  // XPS360 nt
  bool light_on[4] = {false, false, false, false};
  uint32_t title = 0;
  std::string title_name;
  int game_kind = kTriggersOff;
  int64_t title_at = 0;
  bool selftest_done = false;
  bool muted_was = false;
  bool silent_was = false;  // XPS360 gkb: the HD stream's silence (at once)
  int64_t muted_at = 0;
  for (;;) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    if (g_closed.load()) return;
    // In a game? (the dashboard has no kernel)
    if (!title) {
      auto* ks = xe::kernel::KernelState::shared();
      auto* emu = ks ? ks->emulator() : nullptr;
      const uint32_t id = emu ? emu->title_id() : 0;
      if (id) {
        if (!title_at) title_at = NowMs();
        if (NowMs() - title_at >= 1000) {  // the title name is set by then
          title = id;
          title_name = emu->title_name();
          game_kind = AutoKind(title, title_name);
          XELOGI("XPS360 hapt: title {:08X} \"{}\": triggers setting {} ({}), "
                 "game's own {}, by game {} -> {}; HD haptics {} ({} %)",
                 title, title_name, int(cvars::ps5_adaptive_triggers),
                 TriggerModeName(cvars::ps5_adaptive_triggers),
                 int(cvars::ps5_adaptive_triggers_game), TriggerModeName(game_kind),
                 TriggerModeName([&] {
                   int m = cvars::ps5_adaptive_triggers_game >= 0
                               ? int(cvars::ps5_adaptive_triggers_game)
                               : int(cvars::ps5_adaptive_triggers);
                   return m == kTriggersAuto ? game_kind : m;
                 }()),
                 cvars::ps5_hd_haptics ? "on" : "off",
                 int(cvars::ps5_hd_haptics_intensity));
        }
      }
    }
    const bool muted_now = xps360_guide_input.load(std::memory_order_relaxed) >= 2 ||
                           xe::xps360_pause::paused.load(std::memory_order_relaxed) != 0;
    // XPS360 gkb: the HD stream goes silent at once (no pad request); the
    // pad requests below wait ps5_pad_feel_guide_delay_ms after an open.
    if (muted_now != silent_was) {
      silent_was = muted_now;
      g_muted.store(muted_now);
      if (muted_now) muted_at = NowMs();
    }
    const bool muted =
        muted_now && NowMs() - muted_at >= int64_t(cvars::ps5_pad_feel_guide_delay_ms);
    if (muted_now && !muted) continue;  // the overlay's open animation first
    if (muted != muted_was) {
      muted_was = muted;
      XELOGI("XPS360 hapt: {} - rumble {}, triggers {}",
             muted ? "Guide open / paused" : "back in the game",
             muted ? "silent" : "on", muted ? "off" : "as set");
      // The plain motors: still now / the game's last level back.
      for (int i = 0; i < 4; ++i) {
        Player& p = g_players[i];
        const int32_t h = p.handle.load();
        if (h < 0 || p.state.load() == kHd) {
          p.cv.notify_one();
          continue;
        }
        const uint32_t m = p.motors.load();
        const float gain = muted ? 0.0f : Gain();
        SendClassic(p, h, uint8_t(std::lround(((m >> 24) & 0xFF) * gain)),
                    uint8_t(std::lround(((m >> 8) & 0xFF) * gain)));
      }
    }
    // XPS360 nt: in a game, each pad's light bar = its player (a new pad, a
    // pad back on, the option changed). The dashboard keeps haptics.cc's.
    for (int i = 0; i < 4 && title; ++i) {
      Player& p = g_players[i];
      const int32_t h = p.handle.load();
      if (h < 0) {
        light_handle[i] = -1;
        light_on[i] = false;
        continue;
      }
      const bool want = cvars::ps5_pad_light_player;
      const bool again = p.light_again.exchange(false);
      if (h == light_handle[i] && want == light_on[i] && !(again && want)) continue;
      const bool was_lit = light_on[i] && light_handle[i] == h;
      light_handle[i] = h;
      light_on[i] = want;
      if (!want && !was_lit) continue;  // off and never set: the console's own
      const int rc = want ? scePadSetLightBar(h, kPlayerLight[i]) : scePadResetLightBar(h);
      p.lit.store(want);
      XELOGI("XPS360 nt: light bar player {} {} (handle {:08X}{}): {:08X}", i + 1,
             want ? kPlayerLightName[i] : "back to the console's colour", uint32_t(h),
             again ? ", pad back on" : "", uint32_t(rc));
    }
    if (g_test_running.load()) continue;
    // The triggers each pad should have now.
    int want = kTriggersOff;
    if (title && !muted) {
      want = cvars::ps5_adaptive_triggers_game >= 0
                 ? int(cvars::ps5_adaptive_triggers_game)
                 : int(cvars::ps5_adaptive_triggers);
      if (want == kTriggersAuto) want = game_kind;
      if (want < 0 || want >= kTriggersCount) want = kTriggersOff;
    }
    for (int i = 0; i < 4; ++i) {
      const int32_t h = g_players[i].handle.load();
      if (h < 0) {
        applied_handle[i] = -1;
        continue;
      }
      // A new pad gets the mode too (off clears what a game left on it).
      if (h == applied_handle[i] && want == applied_mode[i]) continue;
      const int rc = SetTriggers(h, want);
      XELOGI("XPS360 hapt: triggers player {} {} ({}): {:08X}", i + 1,
             TriggerModeName(want),
             !title ? "dashboard, clearing" : muted ? "Guide / pause" : "game",
             uint32_t(rc));
      applied_handle[i] = h;
      applied_mode[i] = want;  // a refusal isn't sent again every turn
    }
    if (title && cvars::ps5_pad_feel_selftest && !selftest_done &&
        NowMs() - title_at >= 8000) {
      selftest_done = true;
      std::thread([] { TestPattern(true); }).detach();
    }
  }
}

void TestPattern(bool from_selftest) {
  if (g_test_running.exchange(true)) return;
  const int32_t handle = g_players[0].handle.load() >= 0 ? g_players[0].handle.load()
                                                         : XPS360PadHandle();
  const int32_t user = g_players[0].user.load() >= 0 ? g_players[0].user.load()
                                                     : XPS360PadUser();
  int mode = int(cvars::ps5_adaptive_triggers);
  XELOGI("XPS360 hapt: test pattern{} (pad {:08X}, HD haptics {}, intensity {} %, "
         "triggers {})",
         from_selftest ? " (self-test)" : "", uint32_t(handle),
         cvars::ps5_hd_haptics ? "on" : "off", int(cvars::ps5_hd_haptics_intensity),
         TriggerModeName(mode));
  if (handle < 0) {
    g_test_running.store(false);
    return;
  }
  auto trig = [&](int m, const char* when) {
    const int rc = SetTriggers(handle, m);
    XELOGI("XPS360 hapt: test triggers {} ({}): {:08X}", TriggerModeName(m), when,
           uint32_t(rc));
  };
  // Auto shows both of its presets; Off leaves the triggers alone.
  if (mode != kTriggersOff) trig(mode == kTriggersAuto ? kTriggersPedals : mode, "0 s");
  const int64_t t0 = NowMs();
  bool second = false;
  for (;;) {
    const int64_t t = NowMs() - t0;
    if (t >= 3600) break;
    if (!second && t >= 2000 && mode == kTriggersAuto) {
      second = true;
      trig(kTriggersGun, "2 s");
    }
    uint16_t large = 0, small = 0;
    if (t < 1200) {  // heavy motor rising (left)
      large = uint16_t(std::min<int64_t>(65535, 65535 * t / 1000));
    } else if (t < 2400) {  // light motor rising (right)
      small = uint16_t(std::min<int64_t>(65535, 65535 * (t - 1200) / 1000));
    } else if (t < 3400) {  // both, pulsing 4 times a second
      large = small = ((t - 2400) % 250) < 125 ? 65535 : 0;
    }
    RumbleImpl(0, user, handle, large, small);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  RumbleImpl(0, user, handle, 0, 0);
  if (mode != kTriggersOff) trig(kTriggersOff, "end");
  XELOGI("XPS360 hapt: test pattern done (player 1 {})",
         g_players[0].state.load() == kHd ? "HD haptics" : "plain motors");
  g_test_running.store(false);
}

}  // namespace

const char* TriggerModeName(int mode) {
  static const char* const kNames[kTriggersCount] = {
      "off", "by game", "light", "strong", "pedals", "gun trigger"};
  return mode >= 0 && mode < kTriggersCount ? kNames[mode] : "Default";
}

void Start() {
  if (g_watch_started.exchange(true)) return;
  XELOGI("XPS360 hapt: pad feel on (HD haptics {} at {} %, adaptive triggers {}, "
         "game's own {})",
         cvars::ps5_hd_haptics ? "on" : "off", int(cvars::ps5_hd_haptics_intensity),
         TriggerModeName(cvars::ps5_adaptive_triggers),
         int(cvars::ps5_adaptive_triggers_game));
  std::thread(Watch).detach();
}

void NotePad(int player, int32_t user, int32_t handle) {
  if (player < 0 || player > 3) return;
  Player& p = g_players[player];
  if (handle < 0 || p.handle.load() != handle) {
    if (p.state.load() != kNone && player > 0) StopStream(p);  // its pad is gone
    p.handle.store(handle);
    p.user.store(user);
    std::lock_guard<std::mutex> lock(p.mutex);
    p.classic_any = false;
  }
}

void Rumble(int player, int32_t user, int32_t handle, uint16_t large,
            uint16_t small) {
  if (g_test_running.load(std::memory_order_relaxed) && player == 0) return;
  RumbleImpl(player, user, handle, large, small);
}

void Tick(float hz, float amp, float tau, float len) {
  Player& p = g_players[0];
  if (p.handle.load() < 0) {
    p.handle.store(XPS360PadHandle());
    p.user.store(XPS360PadUser());
  }
  if (p.handle.load() < 0 || p.user.load() < 0) return;
  EnsureStream(0);
  {
    std::lock_guard<std::mutex> lock(p.mutex);
    p.tick_hz = hz;
    p.tick_amp = amp;
    p.tick_tau = tau;
    p.tick_len = len;
    p.tick_pending = true;
  }
  p.cv.notify_one();
}

void CloseAll() {
  g_closed.store(true);
  for (Player& p : g_players) {
    if (p.state.load() != kNone || p.thread.joinable()) StopStream(p);
  }
}

void Leave() {
  if (g_left.exchange(true)) return;
  g_muted.store(true);
  CloseAll();
  // The watcher past its turn (it stops at g_closed), then the pads clean.
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  for (int i = 0; i < 4; ++i) {
    Player& p = g_players[i];
    const int32_t h = p.handle.load();
    if (h < 0) continue;
    const uint8_t still[2] = {0, 0};
    scePadSetVibration(h, still);
    const int rc = SetTriggers(h, kTriggersOff);
    XELOGI("XPS360 hapt: leaving - player {} rumble still, triggers off: {:08X}",
           i + 1, uint32_t(rc));
    if (p.lit.exchange(false)) {  // XPS360 nt: the console's colour again
      const int lr = scePadResetLightBar(h);
      XELOGI("XPS360 nt: leaving - player {} light bar back to the console's colour: "
             "{:08X}", i + 1, uint32_t(lr));
    }
  }
}

void LightAgain(int player) {
  if (player >= 0 && player < 4) g_players[player].light_again.store(true);
}

void Test() {
  std::thread([] { TestPattern(false); }).detach();
}

bool* HdHapticsCvar() { return &cvars::ps5_hd_haptics; }
int32_t* IntensityCvar() { return &cvars::ps5_hd_haptics_intensity; }
int32_t* TriggersCvar() { return &cvars::ps5_adaptive_triggers; }
bool* LightBarCvar() { return &cvars::ps5_pad_light_player; }  // XPS360 nt

}  // namespace xps360::padfeel
