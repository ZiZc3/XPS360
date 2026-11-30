/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * The PS5 surface: the TV itself, presented to through VK_KHR_display       *
 * (the console's VideoOut behind the RADV driver). No window system: the    *
 * size is the display's, 3840x2160 on the console (driver smoke test).      *
 ******************************************************************************
 */

#ifndef XENIA_UI_SURFACE_PS5_H_
#define XENIA_UI_SURFACE_PS5_H_

#include <cstdint>

#include "xenia/ui/surface.h"

namespace xe {
namespace ui {

class PS5DisplaySurface final : public Surface {
 public:
  PS5DisplaySurface(uint32_t width, uint32_t height)
      : width_(width), height_(height) {}
  TypeIndex GetType() const override { return kTypeIndex_PS5Display; }

 protected:
  bool GetSizeImpl(uint32_t& width_out, uint32_t& height_out) const override {
    width_out = width_;
    height_out = height_;
    return true;
  }

 private:
  uint32_t width_;
  uint32_t height_;
};

}  // namespace ui
}  // namespace xe

#endif  // XENIA_UI_SURFACE_PS5_H_
