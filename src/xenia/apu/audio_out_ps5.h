/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * PS5 sound: an AudioSystem whose drivers play through sceAudioOut.         *
 ******************************************************************************
 */

#ifndef XENIA_APU_AUDIO_OUT_PS5_H_
#define XENIA_APU_AUDIO_OUT_PS5_H_

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "xenia/apu/audio_driver.h"
#include "xenia/apu/audio_system.h"
#include "xenia/base/threading.h"

namespace xe {
namespace apu {
namespace ps5 {

// One guest voice client = one system audio port. The port's blocking output
// call is the clock: a frame leaves the queue when the port took it, and only
// then is the guest's slot released (the semaphore), so the guest is paced by
// the real speaker, never by a timer that drifts.
class AudioOutDriver final : public AudioDriver {
 public:
  explicit AudioOutDriver(xe::threading::Semaphore* semaphore);
  ~AudioOutDriver() override;

  bool Initialize() override;
  void Shutdown() override;
  void SubmitFrame(float* samples) override;
  void Pause() override;
  void Resume() override;
  void SetVolume(float volume) override { volume_ = volume; }

 private:
  static constexpr uint32_t kGrain = kChannelSamplesDefault;  // 256 samples
  static constexpr size_t kMaxQueued = 16;

  void OutputLoop();

  xe::threading::Semaphore* semaphore_;
  int32_t port_ = -1;
  uint32_t mode_ = 0;      // XPS360 a51: 0 stereo, 1 5.1 surround
  uint32_t channels_ = 2;  // interleaved channels in each grain (2 or 8)
  std::atomic<float> volume_{1.0f};
  std::atomic<bool> running_{false};
  std::atomic<bool> paused_{false};
  std::mutex mutex_;
  std::condition_variable cond_;
  std::deque<std::vector<float>> queued_;
  std::vector<std::vector<float>> spare_;
  std::thread thread_;
  // XPS360 5l: measurement (stats line + capture), written under mutex_ by
  // SubmitFrame, read by OutputLoop.
  uint64_t last_submit_us_ = 0;
  uint32_t submit_gap_max_us_ = 0;
  uint32_t submits_ = 0;
};

class AudioOutSystem final : public AudioSystem {
 public:
  explicit AudioOutSystem(cpu::Processor* processor);
  ~AudioOutSystem() override;

  static std::unique_ptr<AudioSystem> Create(cpu::Processor* processor);

  std::string name() const override { return "PS5 AudioOut"; }

  X_RESULT CreateDriver(size_t index, xe::threading::Semaphore* semaphore,
                        AudioDriver** out_driver) override;
  AudioDriver* CreateDriver(xe::threading::Semaphore* semaphore,
                            uint32_t frequency, uint32_t channels,
                            bool need_format_conversion) override;

 protected:
  void Initialize() override;
};

}  // namespace ps5
}  // namespace apu
}  // namespace xe

#endif  // XENIA_APU_AUDIO_OUT_PS5_H_
