/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 Metro home (ui1, UI-PLAN.md U1): the first screen of the new        *
 * launcher, after the final 360 dashboard (2.0.17559 home: 3x2 green tiles,  *
 * pivots "home games settings", grey studio gradient). Static layout, the    *
 * D-pad moves focus (instant; animation is U2). Its own frame thread draws   *
 * with the xui360 renderer into the presenter's guest output, paced by the   *
 * TV's vblank, and logs the frame cost every 10 s ("XPS360 ui:").            *
 * Theme data (colours, sizes) is kept in one struct (MetroTheme) so the NXE  *
 * and Blades eras can become themes of the same renderer later.              *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_METRO_HOME_H_
#define XENIA_APP_PS5_XUI360_METRO_HOME_H_

#include <cstdint>

#include "xenia/app_ps5/xps360_launcher_view.h"

namespace xe::ui {
class Presenter;
class Window;
namespace vulkan {
class VulkanDevice;
}  // namespace vulkan
}  // namespace xe::ui

namespace xps360::xui {

// From the UI thread (the pad driver is set up there). Starts the frame
// thread. Null on failure. Lives as long as the process.
launcher::View* CreateMetroHome(xe::ui::Window* window,
                                xe::ui::Presenter* presenter,
                                xe::ui::vulkan::VulkanDevice* device,
                                uint32_t render_height);

}  // namespace xps360::xui

#endif  // XENIA_APP_PS5_XUI360_METRO_HOME_H_
