/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * The PS5 UI thread: the title's main thread runs this loop, which executes  *
 * what other threads hand it through CallInUIThread*, until a quit.          *
 ******************************************************************************
 */
#ifndef XENIA_UI_WINDOWED_APP_CONTEXT_PS5_H_
#define XENIA_UI_WINDOWED_APP_CONTEXT_PS5_H_

#include <chrono>
#include <condition_variable>
#include <mutex>

#include "xenia/ui/windowed_app_context.h"

namespace xe {
namespace ui {

class PS5WindowedAppContext final : public WindowedAppContext {
 public:
  PS5WindowedAppContext() = default;
  ~PS5WindowedAppContext() override = default;

  // Runs on the thread that constructed the context, until a quit.
  void RunLoop() {
    while (!HasQuitFromUIThread()) {
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cond_.wait_for(lock, std::chrono::milliseconds(100),
                       [this] { return pending_ || quit_; });
        pending_ = false;
      }
      ExecutePendingFunctionsFromUIThread();
    }
  }

 protected:
  void NotifyUILoopOfPendingFunctions() override {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      pending_ = true;
    }
    cond_.notify_one();
  }
  void PlatformQuitFromUIThread() override {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      quit_ = true;
    }
    cond_.notify_one();
  }

 private:
  std::mutex mutex_;
  std::condition_variable cond_;
  bool pending_ = false;
  bool quit_ = false;
};

}  // namespace ui
}  // namespace xe

#endif  // XENIA_UI_WINDOWED_APP_CONTEXT_PS5_H_
