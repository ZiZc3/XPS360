/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 performance overlay (gset). ps5_perf_overlay: 0 off, 1 FPS only (a  *
 * small 360-style pill in the top-left corner), 2 full stats (game fps and  *
 * frame time + a graph of the last frames, shown fps / frame generation,    *
 * GPU ms, GPU thread busy, guest CPUs, app CPU, native code share, compile  *
 * activity, pipelines being made, draws, free memory, resolution, and the   *
 * temperature when ps5_perf_overlay_temp is on). One game's own choice:     *
 * ps5_perf_overlay_game (-1 = Default).                                      *
 *                                                                            *
 * It reads the counters the logs already keep (xps360_stats, vclock, the    *
 * way-3 tier, the AOT meter) 4 times a second and draws on the presenter's  *
 * paint thread INSIDE the swapchain pass, after the picture: at the TV's    *
 * resolution (crisp at 4K) and never part of a generated frame (frame        *
 * generation keeps running: it is not a guest-output overlay).               *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_PERF_HUD_H_
#define XENIA_APP_PS5_XUI360_PERF_HUD_H_

namespace xe::ui::vulkan {
class VulkanDevice;
}  // namespace xe::ui::vulkan

namespace xps360::xui::perfhud {

// A game process: makes the overlay (its renderer is made on its own thread
// the first time a mode is on). Once.
void Start(xe::ui::vulkan::VulkanDevice* device);
// The mode now (0 off, 1 FPS, 2 full): ps5_perf_overlay_game if >= 0, else
// ps5_perf_overlay.
int Mode();
// The Guide: this session's mode (ps5_perf_overlay_game), live.
void SetMode(int mode);

}  // namespace xps360::xui::perfhud

#endif  // XENIA_APP_PS5_XUI360_PERF_HUD_H_
