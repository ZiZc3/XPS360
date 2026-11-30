/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * The PS5 window: one full-screen "window" (the TV), 1920x1080.             *
 * Its surface is the TV through VK_KHR_display (RADV over VideoOut).         *
 ******************************************************************************
 */

#include "xenia/ui/window.h"

#include <atomic>
#include <memory>

#include "xenia/ui/surface.h"
#include "xenia/ui/surface_ps5.h"
#include "xenia/ui/windowed_app_context.h"

namespace xe {
namespace ui {

class PS5Window final : public Window {
 public:
  PS5Window(WindowedAppContext& app_context, const std::string_view title,
            uint32_t desired_logical_width, uint32_t desired_logical_height)
      : Window(app_context, title, desired_logical_width,
               desired_logical_height) {}
  ~PS5Window() override { EnterDestructor(); }

 protected:
  bool OpenImpl() override {
    // The TV is the window: report its size as the window's.
    WindowDestructionReceiver destruction_receiver(this);
    OnActualSizeUpdate(kWidth, kHeight, destruction_receiver);
    return !destruction_receiver.IsWindowDestroyedOrClosed();
  }

  void RequestCloseImpl() override {
    WindowDestructionReceiver destruction_receiver(this);
    OnBeforeClose(destruction_receiver);
    if (destruction_receiver.IsWindowDestroyed()) {
      return;
    }
    OnAfterClose();
  }

  std::unique_ptr<Surface> CreateSurfaceImpl(
      Surface::TypeFlags allowed_types) override {
    // The TV through VK_KHR_display. The driver's display is 3840x2160
    // (its smoke test), and the swapchain matches the display surface.
    if (allowed_types & Surface::kTypeFlag_PS5Display) {
      return std::make_unique<PS5DisplaySurface>(kDisplayWidth,
                                                 kDisplayHeight);
    }
    return nullptr;
  }

  // The presenter asks for a paint; a platform window answers with OnPaint in
  // the UI thread (Android posts an invalidate). An empty one dropped every
  // request (run 21: swapchain made, never presented, black screen). Requests
  // made before the queued paint runs fold into it.
  void RequestPaintImpl() override {
    if (paint_pending_.exchange(true)) {
      return;
    }
    app_context().CallInUIThreadDeferred([this] {
      paint_pending_ = false;
      OnPaint();
    });
  }

 private:
  std::atomic<bool> paint_pending_{false};
  static constexpr uint32_t kWidth = 1920;
  static constexpr uint32_t kHeight = 1080;
  static constexpr uint32_t kDisplayWidth = 3840;
  static constexpr uint32_t kDisplayHeight = 2160;
};

std::unique_ptr<Window> Window::Create(WindowedAppContext& app_context,
                                       const std::string_view title,
                                       uint32_t desired_logical_width,
                                       uint32_t desired_logical_height) {
  return std::make_unique<PS5Window>(app_context, title, desired_logical_width,
                                     desired_logical_height);
}

}  // namespace ui
}  // namespace xe
