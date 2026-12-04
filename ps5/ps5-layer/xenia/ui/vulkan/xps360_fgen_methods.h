/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 lsfg (2026-11-30): frame generation's other methods, behind the     *
 * same pacing, copy and present as MihawkGen (xps360_fgen.inc):              *
 *   1 = Lossless Scaling frame generation (LSFG): lsfg/, the Eden emulator's *
 *       port of lsfg-vk, adapted from PS5SX2 by Swordpdf (GPL-3.0-or-later). *
 *       The shaders are read from the player's own Lossless.dll in           *
 *       /data/xps360/lossless; nothing of Lossless Scaling ships with XPS360.*
 *   2 = AMD FSR 3 frame interpolation (FidelityFX SDK 2.3.0's optical flow   *
 *       path, MIT shaders): fsr3fg/, Swordpdf's RPCS3-PS5 / PS5SX2           *
 *       interpolator, adapted from PS5SX2 (GPL-3.0-or-later).                *
 * The libraries call Vulkan through xps360_fgen_vk.h's pointers; this header *
 * keeps them out of the presenter (plain Vulkan types only). Implemented in  *
 * xps360_fgen_lib_methods.cc.                                                *
 ******************************************************************************
 */

#ifndef XENIA_UI_VULKAN_XPS360_FGEN_METHODS_H_
#define XENIA_UI_VULKAN_XPS360_FGEN_METHODS_H_

#include <cstdint>
#include <memory>
#include <string>

#include "xenia/ui/vulkan/vulkan_api.h"

namespace xe {
namespace ui {
namespace vulkan {

class VulkanDevice;

namespace fgm {

enum Method : int32_t {
  kMethodMihawkGen = 0,  // parked (ps5_frame_gen_allowed)
  kMethodLossless = 1,
  kMethodFsr3 = 2,
};
const char* MethodName(int32_t method);

// The folder the player copies Lossless.dll into.
constexpr const char* kLosslessFolder = "/data/xps360/lossless";

// Lossless.dll, read once per process (the first call).
struct LosslessProbe {
  bool ok = false;             // the shaders were read
  bool installed = false;      // a Lossless.dll is there
  std::string path;            // the file (any case of its name)
  std::string status;          // "ok", "Lossless.dll not installed", ...
  std::string capabilities;    // what the shaders declare, for the log
  uint64_t bytes = 0;
  uint32_t shaders = 0;
  uint32_t spirv_version = 0;  // 0x00010000 = SPIR-V 1.0
  double ms = 0.0;
  // What the shaders declare (SPIR-V capabilities).
  bool needs_float16 = false, needs_int16 = false, needs_int8 = false;
  bool needs_memory_model = false, needs_extended_formats = false;
  bool needs_storage_read_without_format = false;
  bool needs_storage_write_without_format = false;
};
const LosslessProbe& ProbeLossless();
// Only whether a Lossless.dll is in the folder (the dashboard's rows; no
// read).
bool LosslessInstalled();

// What the Vulkan device was made with for LSFG (vulkan_device.cc fills it
// when LSFG was the chosen method and Lossless.dll was read; else asked =
// false and the device is the default one).
struct LosslessDevice {
  bool asked = false;
  bool memory_model = false, float16 = false, int8 = false, int16 = false;
  bool extended_formats = false, storage_read_without_format = false,
       storage_write_without_format = false;
  std::string text;  // for the log
};
LosslessDevice& LosslessDeviceState();
// Whether the device has what the shaders declare; `why` when not.
bool LosslessDeviceOk(std::string& why);

// One generator (either method). Per new real frame of the game:
//   VkImage in = Begin(cb, reset);  // the image this frame goes into
//   ... copy the frame into `in` (frame_format), then leave it in GENERAL
//       (transfer write -> compute shader read) ...
//   bool made = Record(cb, reset);  // true: OutputImage() holds the frame
//                                   // halfway between the last two
// XPS360 fgfix: `reset` goes to Begin too - LSFG's reset picks the frame
// image (it starts over at image 0), so it must come before the copy.
// OutputImage() is R8G8B8A8_UNORM, GENERAL, ready for transfer reads after
// Record (barriers included); Begin orders the last frame's reads of it
// before the next writes.
class Generator {
 public:
  virtual ~Generator() = default;
  virtual int32_t method() const = 0;
  virtual uint32_t width() const = 0;
  virtual uint32_t height() const = 0;
  // Frames fed (since a reset) before the first generated one: the chain
  // makes the frame between the last two from this many on.
  virtual uint32_t frames_before_output() const = 0;
  virtual VkImage Begin(VkCommandBuffer cb, bool reset) = 0;
  virtual bool Record(VkCommandBuffer cb, bool reset) = 0;
  virtual VkImage OutputImage() const = 0;
  // XPS360 fgfix: after Record, the frame before the newest (GENERAL; the
  // dump test tool reads it).
  virtual VkImage OlderFrameImage() const = 0;
  // LSFG: the optical flow's scale (1 = the frame's size); FSR 3: 1 or 0.5.
  virtual float flow_scale() const = 0;
  // XPS360 lsfgq: LSFG with its quality shader set (FSR 3: false).
  virtual bool quality() const { return false; }
  virtual const std::string& notes() const = 0;
  // FSR 3: GPU time of its passes since the last call (false: none).
  virtual bool TakeGpuTime(double& mean_ms, double& max_ms, uint32_t& n) {
    return false;
  }
};

// Loads the libraries' Vulkan pointers from Xenia's device (once).
bool LoadVulkan(const VulkanDevice* device);

// `frame_format`: the game's frames (the guest output's format; sampled).
std::unique_ptr<Generator> CreateLossless(const VulkanDevice* device,
                                          uint32_t width, uint32_t height,
                                          VkFormat frame_format,
                                          float flow_scale, bool quality,
                                          std::string& error);
// `half_flow`: the optical flow's finest search skipped (PS5SX2 186: above
// 2560x1440).
std::unique_ptr<Generator> CreateFsr3(const VulkanDevice* device,
                                      uint32_t width, uint32_t height,
                                      VkFormat frame_format, bool half_flow,
                                      std::string& error);

}  // namespace fgm
}  // namespace vulkan
}  // namespace ui
}  // namespace xe

#endif  // XENIA_UI_VULKAN_XPS360_FGEN_METHODS_H_
