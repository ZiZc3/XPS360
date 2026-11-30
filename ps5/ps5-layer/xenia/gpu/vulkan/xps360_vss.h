// XPS360 vss (SpeedShader v1.1): vertex stand-ins. What a draw served by a
// stand-in records: the stand-in's pipeline (vertex stage only, rasterizer
// discard) and the descriptor set with the fetch layout of the draw's real
// vertex shader (set 4 of the stand-in's pipeline layout; sets 0-3 are
// Edge's, bound by Edge as for the real pipeline).
// Store and rules: xps360_vss.inc; fetch mode: gpu/xps360_vss_fetch.inc.

#ifndef XENIA_GPU_VULKAN_XPS360_VSS_H_
#define XENIA_GPU_VULKAN_XPS360_VSS_H_

#include "xenia/ui/vulkan/vulkan_api.h"

namespace xe {
namespace gpu {
namespace vulkan {

struct Xps360VssBind {
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkDescriptorSet set = VK_NULL_HANDLE;
};

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_VULKAN_XPS360_VSS_H_
