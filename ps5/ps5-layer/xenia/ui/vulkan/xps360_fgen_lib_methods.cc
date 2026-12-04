/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 lsfg (2026-11-30): xps360_fgen_methods.h - Lossless Scaling frame   *
 * generation (lsfg/) and AMD FSR 3 frame interpolation (fsr3fg/), both       *
 * adapted from PS5SX2 by Swordpdf (GPL-3.0-or-later), behind one interface.  *
 * What PS5SX2's GSDeviceVK.cpp does around them (the Lossless.dll probe, the *
 * device's features, the optical flow's size) is redone here for Xenia's    *
 * device. Compiled with the libraries' Vulkan pointers (xps360_fgen_vk.h).   *
 ******************************************************************************
 */

// Xenia's VMA (its allocator and functions) before the pointer macros.
#include "xenia/ui/vulkan/vulkan_mem_alloc.h"

#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <map>
#include <mutex>
#include <type_traits>

#include "xenia/ui/vulkan/vulkan_device.h"
#include "xenia/ui/vulkan/vulkan_instance.h"
#include "xenia/ui/vulkan/xps360_fgen_methods.h"

// The pointers' declarations and loader (no macros yet).
bool Xps360FgenLoadVulkan(PFN_vkGetInstanceProcAddr get_instance_proc_addr,
                          VkInstance instance,
                          PFN_vkGetDeviceProcAddr get_device_proc_addr,
                          VkDevice device);

namespace {
// Xenia's own loader entry points, read before the pointer macros below
// (they would rename the Functions members).
bool Xps360FgmLoad(const xe::ui::vulkan::VulkanDevice* device) {
  const xe::ui::vulkan::VulkanInstance* instance = device->vulkan_instance();
  const xe::ui::vulkan::VulkanInstance::Functions& ifn = instance->functions();
  return Xps360FgenLoadVulkan(ifn.vkGetInstanceProcAddr, instance->instance(),
                              ifn.vkGetDeviceProcAddr, device->device());
}
}  // namespace

#define XPS360_FGEN_LIBRARY_SOURCE 1
#include "xenia/ui/vulkan/xps360_fgen_vk.h"

#include "xenia/ui/vulkan/fsr3fg/ps5_framegen.h"
#include "xenia/ui/vulkan/lsfg/lossless_dll.h"
#include "xenia/ui/vulkan/lsfg/lsfg_backend.h"
#include "xenia/ui/vulkan/lsfg/lsfg_translate.h"
// XPS360 lsfgq: LSFG 3.1's quality shader set (lsfgq/, namespace lsfgq).
#include "xenia/ui/vulkan/lsfgq/lossless_dll.h"
#include "xenia/ui/vulkan/lsfgq/lsfg_backend.h"

namespace xe {
namespace ui {
namespace vulkan {
namespace fgm {

const char* MethodName(int32_t method) {
  switch (method) {
    case kMethodMihawkGen:
      return "MihawkGen";
    case kMethodLossless:
      return "Lossless Scaling";
    case kMethodFsr3:
      return "AMD FSR 3";
  }
  return "unknown";
}

// Lossless.dll's shaders, read by ProbeLossless (kept for every generator).
lsfg::ShaderModules& LosslessModules() {
  static lsfg::ShaderModules modules;
  return modules;
}

// XPS360 lsfgq: the quality set's shaders, read from the same Lossless.dll
// the first time a quality generator is made (empty: could not be read).
const lsfgq::ShaderModules& LosslessQualityModules() {
  static lsfgq::ShaderModules modules;
  static std::once_flag once;
  std::call_once(once, [] {
    if (!ProbeLossless().ok) return;
    uint64_t bytes = 0;
    lsfgq::ShaderModules m;
    if (lsfgq::LoadShaderModules(ProbeLossless().path, m, &bytes) ==
        lsfgq::LosslessStatus::Ok) {
      modules = std::move(m);
    }
  });
  return modules;
}

namespace {
void ExecutionBarrier(VkCommandBuffer cb, VkPipelineStageFlags src_stage,
                      VkAccessFlags src_access, VkPipelineStageFlags dst_stage,
                      VkAccessFlags dst_access) {
  VkMemoryBarrier b = {};
  b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  b.srcAccessMask = src_access;
  b.dstAccessMask = dst_access;
  vkCmdPipelineBarrier(cb, src_stage, dst_stage, 0, 1, &b, 0, nullptr, 0,
                       nullptr);
}
}  // namespace

// ---------------------------------------------------------------- Lossless.dll

bool LosslessInstalled() {
  struct stat st;
  const std::string path = lsfg::FindLosslessDll(kLosslessFolder);
  return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

const LosslessProbe& ProbeLossless() {
  static LosslessProbe probe;
  static std::once_flag once;
  std::call_once(once, [] {
    LosslessProbe& p = probe;
    p.path = lsfg::FindLosslessDll(kLosslessFolder);
    lsfg::ShaderModules modules;
    const auto t0 = std::chrono::steady_clock::now();
    const lsfg::LosslessStatus status =
        lsfg::LoadShaderModules(p.path, modules, &p.bytes);
    p.ms = std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
               .count();
    p.installed = status != lsfg::LosslessStatus::NotInstalled;
    p.status = lsfg::LosslessStatusText(status);
    if (status != lsfg::LosslessStatus::Ok) return;
    std::map<uint32_t, int> caps;
    for (const auto& [id, words] : modules) {
      const lsfg::SpirvInfo info = lsfg::DescribeSpirv(words);
      p.spirv_version = std::max(p.spirv_version, info.version);
      for (const uint32_t c : info.capabilities) caps[c]++;
    }
    for (const auto& [c, n] : caps) {
      p.capabilities += (p.capabilities.empty() ? "" : ", ") +
                        lsfg::SpirvCapabilityName(c);
      p.needs_float16 |= c == 9;
      p.needs_int16 |= c == 22;
      p.needs_int8 |= c == 39;
      p.needs_extended_formats |= c == 49;
      p.needs_storage_read_without_format |= c == 55;
      p.needs_storage_write_without_format |= c == 56;
      p.needs_memory_model |= c == 5345;
    }
    p.shaders = uint32_t(modules.size());
    p.ok = true;
    // The modules themselves: kept for the generator (below).
    LosslessModules() = std::move(modules);
  });
  return probe;
}

LosslessDevice& LosslessDeviceState() {
  static LosslessDevice state;
  return state;
}

bool LosslessDeviceOk(std::string& why) {
  const LosslessProbe& p = ProbeLossless();
  const LosslessDevice& d = LosslessDeviceState();
  if (!p.ok) {
    why = p.path + ": " + p.status;
    return false;
  }
  if (!d.asked) {
    why = "the game started without Lossless Scaling chosen, so the device "
          "was made without the features its shaders need: start the game "
          "again";
    return false;
  }
  std::string lacks;
  auto need = [&](bool needed, bool have, const char* name) {
    if (needed && !have) lacks += (lacks.empty() ? "" : ", ") + std::string(name);
  };
  need(p.needs_float16, d.float16, "shaderFloat16");
  need(p.needs_int16, d.int16, "shaderInt16");
  need(p.needs_int8, d.int8, "shaderInt8");
  need(p.needs_memory_model, d.memory_model, "vulkanMemoryModel");
  need(p.needs_extended_formats, d.extended_formats,
       "shaderStorageImageExtendedFormats");
  need(p.needs_storage_read_without_format, d.storage_read_without_format,
       "shaderStorageImageReadWithoutFormat");
  need(p.needs_storage_write_without_format, d.storage_write_without_format,
       "shaderStorageImageWriteWithoutFormat");
  if (!lacks.empty()) {
    why = "the device lacks what its shaders need (" + lacks + "; " + d.text +
          ")";
    return false;
  }
  return true;
}

// ---------------------------------------------------------------- Vulkan

bool LoadVulkan(const VulkanDevice* device) {
  static bool loaded = false;
  if (loaded) return true;
  loaded = Xps360FgmLoad(device);
  return loaded;
}

// ---------------------------------------------------------------- LSFG

namespace {
// XPS360 lsfgq: one generator for both shader sets (lsfg::Backend = the
// performance set, lsfgq::Backend = the quality set).
template <typename BackendT, typename ModulesT>
class LosslessGenerator final : public Generator {
 public:
  ~LosslessGenerator() override {
    backend_.Destroy();
    if (queries_) vkDestroyQueryPool(device_, queries_, nullptr);
    if (allocator_) vmaDestroyAllocator(allocator_);
  }
  bool Create(const VulkanDevice* device, const ModulesT& modules,
              uint32_t width, uint32_t height, VkFormat frame_format,
              float flow_scale, std::string& error) {
    allocator_ = CreateVmaAllocator(device, false);
    if (!allocator_) {
      error = "no memory allocator";
      return false;
    }
    // PS5SX2's driver notes, carried over (lsfg_backend.cpp): the flow images
    // in R32_SFLOAT with the shaders' r8 storage declarations retyped when
    // the driver takes no R8_UNORM storage image (wide_flow -1 = decided by
    // the driver's format features), and the border-colour samplers tried
    // first so a refusal says so.
    if (!backend_.Create(device->physical_device(), device->device(),
                         allocator_, modules, width, height, frame_format,
                         flow_scale, error, -1)) {
      return false;
    }
    // XPS360 lsfgperf: the chain's GPU time, as FSR 3 times its passes
    // (two timestamps a frame, read kSlots frames later, never waited for).
    device_ = device->device();
    VkPhysicalDeviceProperties props = {};
    vkGetPhysicalDeviceProperties(device->physical_device(), &props);
    if (props.limits.timestampComputeAndGraphics &&
        props.limits.timestampPeriod > 0.0f) {
      VkQueryPoolCreateInfo qi = {};
      qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
      qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
      qi.queryCount = 2 * kSlots;
      if (vkCreateQueryPool(device_, &qi, nullptr, &queries_) != VK_SUCCESS) {
        queries_ = VK_NULL_HANDLE;
      }
      ns_ = props.limits.timestampPeriod;
    }
    return true;
  }
  int32_t method() const override { return kMethodLossless; }
  uint32_t width() const override { return backend_.Width(); }
  uint32_t height() const override { return backend_.Height(); }
  // lsfg_backend.cpp: GENERATE_FROM = 2 (the alpha passes of the last two).
  uint32_t frames_before_output() const override { return 2; }
  VkImage Begin(VkCommandBuffer cb, bool reset) override {
    // XPS360 fgfix: the reset before the frame image is picked (PS5SX2:
    // fg.Reset() before fg.FrameImage()). Reset makes the chain start over
    // at image 0: done in Record, the new frame went into the image the
    // count had reached and the chain read the other one (a stale frame).
    if (reset) backend_.Reset();
    // The last generated frame's copy (transfer read) before this frame's
    // writes of the output.
    ExecutionBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0);
    return backend_.FrameImage();
  }
  bool Record(VkCommandBuffer cb, bool reset) override {
    // XPS360 lsfgperf: the first timestamp once the work before (the copy)
    // is done, as FSR 3's.
    const uint32_t slot = uint32_t(frame_++ % kSlots);
    if (queries_) {
      ReadGpuTime(slot);
      vkCmdResetQueryPool(cb, queries_, slot * 2, 2);
      vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries_,
                          slot * 2);
    }
    const bool made = backend_.Record(cb);
    if (queries_) {
      vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries_,
                          slot * 2 + 1);
      if (made) timed_ |= 1u << slot;  // only frames that generated
    }
    // PS5SX2's ps5vk needed its driver's cache barrier after every compute
    // pass (GSDeviceVK.cpp, 318); RADV orders the chain's own barriers. The
    // output (and everything the passes wrote) for the caller's copy:
    ExecutionBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_ACCESS_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT |
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
    return made;
  }
  VkImage OutputImage() const override { return backend_.OutputImage(); }
  // Two frame images: after Record the next one holds the older frame.
  VkImage OlderFrameImage() const override { return backend_.FrameImage(); }
  float flow_scale() const override { return backend_.FlowScale(); }
  bool quality() const override {
    return std::is_same_v<BackendT, lsfgq::Backend>;
  }
  const std::string& notes() const override {
    return fallback_note_.empty() ? backend_.Notes() : fallback_note_;
  }
  void set_fallback_note(const std::string& n) {
    fallback_note_ = backend_.Notes() + "; " + n;
  }
  bool TakeGpuTime(double& mean_ms, double& max_ms, uint32_t& n) override {
    if (!gpu_n_) return false;
    mean_ms = gpu_sum_ / gpu_n_;
    max_ms = gpu_max_;
    n = gpu_n_;
    gpu_sum_ = gpu_max_ = 0.0;
    gpu_n_ = 0;
    return true;
  }

 private:
  static constexpr uint32_t kSlots = 8;
  void ReadGpuTime(uint32_t slot) {
    if (!(timed_ & (1u << slot))) return;
    timed_ &= ~(1u << slot);
    uint64_t ts[4] = {};  // two timestamps, each with its availability
    if (vkGetQueryPoolResults(device_, queries_, slot * 2, 2, sizeof(ts), ts,
                              2 * sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT |
                                  VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) !=
            VK_SUCCESS ||
        !ts[1] || !ts[3] || ts[2] < ts[0]) {
      return;
    }
    const double ms = double(ts[2] - ts[0]) * ns_ / 1e6;
    if (ms < 1000.0) {
      gpu_sum_ += ms;
      gpu_max_ = std::max(gpu_max_, ms);
      ++gpu_n_;
    }
  }
  VmaAllocator allocator_ = VK_NULL_HANDLE;
  BackendT backend_;
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueryPool queries_ = VK_NULL_HANDLE;
  double ns_ = 0.0;
  uint64_t frame_ = 0;
  uint32_t timed_ = 0;
  double gpu_sum_ = 0.0, gpu_max_ = 0.0;
  uint32_t gpu_n_ = 0;
  std::string fallback_note_;
};
}  // namespace

std::unique_ptr<Generator> CreateLossless(const VulkanDevice* device,
                                          uint32_t width, uint32_t height,
                                          VkFormat frame_format,
                                          float flow_scale, bool quality,
                                          std::string& error) {
  if (!LoadVulkan(device)) {
    error = "a Vulkan function the generator needs is missing";
    return nullptr;
  }
  if (!ProbeLossless().ok) {
    error = ProbeLossless().path + ": " + ProbeLossless().status;
    return nullptr;
  }
  if (quality) {
    // XPS360 lsfgq: the quality set; the performance set when its shaders
    // are missing or a pass cannot be made with them.
    std::string why;
    const lsfgq::ShaderModules& qm = LosslessQualityModules();
    if (qm.empty()) {
      why = "its shaders could not be read from Lossless.dll";
    } else {
      auto q = std::make_unique<
          LosslessGenerator<lsfgq::Backend, lsfgq::ShaderModules>>();
      if (q->Create(device, qm, width, height, frame_format, flow_scale,
                    why)) {
        return q;
      }
    }
    error = "quality set: " + why + "; ";
  }
  auto g =
      std::make_unique<LosslessGenerator<lsfg::Backend, lsfg::ShaderModules>>();
  std::string why;
  if (!g->Create(device, LosslessModules(), width, height, frame_format,
                 flow_scale, why)) {
    error += why;
    return nullptr;
  }
  if (quality) {
    g->set_fallback_note(error + "the performance set instead");
  }
  error.clear();
  return g;
}

// ---------------------------------------------------------------- FSR 3

namespace {
class Fsr3Generator final : public Generator {
 public:
  ~Fsr3Generator() override { fg_.destroy(); }
  bool Create(const VulkanDevice* device, uint32_t width, uint32_t height,
              VkFormat frame_format, bool half_flow, std::string& error) {
    if (!fg_.create(device->physical_device(), device->device(), width,
                    height, error, frame_format)) {
      return false;
    }
    // XPS360: one generated frame between two of the game's (2x only); the
    // still history (a pixel unchanged for 8 frames does not move: HUD,
    // text) is part of the interpolation pass and always on.
    fg_.set_generated(1);
    fg_.set_half_res_flow(half_flow);
    // PS5SX2 187: the luma pyramids are not cleared at a reset (nothing
    // reads what those clears leave).
    fg_.set_reset_clears_luma(false);
    notes_ = half_flow ? "the optical flow at half resolution (above 2560x1440)"
                       : "the optical flow at full resolution";
    return true;
  }
  int32_t method() const override { return kMethodFsr3; }
  uint32_t width() const override { return fg_.width(); }
  uint32_t height() const override { return fg_.height(); }
  uint32_t frames_before_output() const override { return 1; }
  VkImage Begin(VkCommandBuffer cb, bool reset) override {
    fg_.prepare(cb);  // the frames to GENERAL, the first time
    return fg_.frame_image();
  }
  bool Record(VkCommandBuffer cb, bool reset) override {
    const bool made = fg_.record(cb, reset);  // barriers for transfer reads
    fg_.advance();
    return made;
  }
  VkImage OutputImage() const override { return fg_.output_image(); }
  // After advance(): frame_image() is the older one.
  VkImage OlderFrameImage() const override { return fg_.frame_image(); }
  float flow_scale() const override {
    return fg_.half_res_flow() ? 0.5f : 1.0f;
  }
  const std::string& notes() const override { return notes_; }
  bool TakeGpuTime(double& mean_ms, double& max_ms, uint32_t& n) override {
    std::uint32_t count = 0;
    const bool any = fg_.take_gpu_time(mean_ms, max_ms, count);
    n = count;
    return any;
  }

 private:
  ps5::framegen::interpolator fg_;
  std::string notes_;
};
}  // namespace

std::unique_ptr<Generator> CreateFsr3(const VulkanDevice* device,
                                      uint32_t width, uint32_t height,
                                      VkFormat frame_format, bool half_flow,
                                      std::string& error) {
  if (!LoadVulkan(device)) {
    error = "a Vulkan function the generator needs is missing";
    return nullptr;
  }
  auto g = std::make_unique<Fsr3Generator>();
  if (!g->Create(device, width, height, frame_format, half_flow, error)) {
    return nullptr;
  }
  return g;
}

}  // namespace fgm
}  // namespace vulkan
}  // namespace ui
}  // namespace xe
