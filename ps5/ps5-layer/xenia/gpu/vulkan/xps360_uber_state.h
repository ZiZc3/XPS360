// XPS360 5u (ubershader plan P4): the fixed-function state of one uber draw,
// all of it set dynamically (VK_EXT_shader_object + extended dynamic state
// 3), recorded into the deferred command buffer as one command
// (DeferredCommandBuffer::CmdXps360Uber) and replayed by Xps360UberExecute
// on whatever thread submits. Filled from the draw's PipelineDescription by
// VulkanPipelineCache::Xps360UberFillState (the same mapping as
// CreateVulkanPipeline), so an uber draw looks like its pipeline would.

#ifndef XENIA_GPU_VULKAN_XPS360_UBER_STATE_H_
#define XENIA_GPU_VULKAN_XPS360_UBER_STATE_H_

#include <atomic>
#include <cstdint>
#include <thread>
#include <unordered_map>

#include "xenia/ui/vulkan/vulkan_api.h"

namespace xe {
namespace gpu {
namespace vulkan {

struct Xps360UberState {
  VkShaderEXT vertex_shader;
  VkShaderEXT geometry_shader;  // built-in primitive expansion, or null
  VkShaderEXT fragment_shader;
  // Which built-in geometry shader the draw needs: 0 none, 1 point sprites,
  // 2 rectangles, 3 quads (Xps360UberFillState decides).
  uint32_t geometry_type;
  // XPS360 5z: a draw without a guest pixel shader that Edge gives its float24
  // substitute fragment shader (depth_float24_convert_in_pixel_shader): the
  // DepthStencilMode to convert with (2 truncating, 3 rounding), else 0.
  uint32_t float24_substitute;
  VkViewport viewport;
  VkRect2D scissor;
  VkPrimitiveTopology topology;
  VkBool32 primitive_restart;
  VkPolygonMode polygon_mode;
  VkCullModeFlags cull_mode;
  VkFrontFace front_face;
  VkBool32 depth_clamp;
  VkBool32 depth_bias;
  VkBool32 depth_test;
  VkBool32 depth_write;
  VkCompareOp depth_compare;
  VkBool32 stencil_test;
  VkStencilOp stencil_ops[2][3];  // [front, back][fail, pass, depth fail]
  VkCompareOp stencil_compare[2];
  VkSampleCountFlagBits samples;
  VkSampleMask sample_mask;
  VkBool32 sample_locations;  // custom Xenos locations
  VkSampleCountFlagBits sample_locations_per_pixel;
  VkExtent2D sample_location_grid;
  uint32_t sample_location_count;
  VkSampleLocationEXT sample_location_values[4];
  uint32_t color_attachment_count;
  VkBool32 blend_enable[4];
  VkColorBlendEquationEXT blend_equation[4];
  VkColorComponentFlags write_mask[4];
  // XPS360 7b: a bottom-of-pipe timestamp written first (1 + query index;
  // 0 = none); stamp_only = only the timestamp (the end of an uber draw).
  VkQueryPool xps360_7b_pool;
  uint32_t xps360_7b_stamp;
  uint32_t xps360_7b_stamp_only;
  // XPS360 dt-j (ps5_direct_tess): a tessellated draw through stage objects.
  // tess_allowed: Xps360UberFillState maps a patch-list pipeline (set by the
  // caller; 0 = refused as before). patch_control_points != 0: the draw binds
  // tess_vertex_shader (Edge's fixed host VS) as the vertex stage,
  // tess_control_shader (Edge's fixed hull shader) and |vertex_shader| (the
  // domain shader) as the tessellation evaluation stage, and sets the patch
  // control points / domain origin dynamically.
  uint32_t tess_allowed = 0;
  uint32_t patch_control_points = 0;
  VkShaderEXT tess_vertex_shader = VK_NULL_HANDLE;
  VkShaderEXT tess_control_shader = VK_NULL_HANDLE;
};

// Device function pointers of the extensions, loaded once
// (xps360_uber_draw.inc), plus which optional states the device wants set.
struct Xps360UberFunctions {
  PFN_vkCmdBindShadersEXT vkCmdBindShadersEXT;
  PFN_vkCmdSetViewportWithCount vkCmdSetViewportWithCount;
  PFN_vkCmdSetScissorWithCount vkCmdSetScissorWithCount;
  PFN_vkCmdSetRasterizerDiscardEnable vkCmdSetRasterizerDiscardEnable;
  PFN_vkCmdSetCullMode vkCmdSetCullMode;
  PFN_vkCmdSetFrontFace vkCmdSetFrontFace;
  PFN_vkCmdSetDepthTestEnable vkCmdSetDepthTestEnable;
  PFN_vkCmdSetDepthWriteEnable vkCmdSetDepthWriteEnable;
  PFN_vkCmdSetDepthCompareOp vkCmdSetDepthCompareOp;
  PFN_vkCmdSetDepthBoundsTestEnable vkCmdSetDepthBoundsTestEnable;
  PFN_vkCmdSetDepthBiasEnable vkCmdSetDepthBiasEnable;
  PFN_vkCmdSetStencilTestEnable vkCmdSetStencilTestEnable;
  PFN_vkCmdSetStencilOp vkCmdSetStencilOp;
  PFN_vkCmdSetPrimitiveTopology vkCmdSetPrimitiveTopology;
  PFN_vkCmdSetPrimitiveRestartEnable vkCmdSetPrimitiveRestartEnable;
  PFN_vkCmdSetVertexInputEXT vkCmdSetVertexInputEXT;
  PFN_vkCmdSetPolygonModeEXT vkCmdSetPolygonModeEXT;
  PFN_vkCmdSetRasterizationSamplesEXT vkCmdSetRasterizationSamplesEXT;
  PFN_vkCmdSetSampleMaskEXT vkCmdSetSampleMaskEXT;
  PFN_vkCmdSetAlphaToCoverageEnableEXT vkCmdSetAlphaToCoverageEnableEXT;
  PFN_vkCmdSetAlphaToOneEnableEXT vkCmdSetAlphaToOneEnableEXT;
  PFN_vkCmdSetLogicOpEnableEXT vkCmdSetLogicOpEnableEXT;
  PFN_vkCmdSetDepthClampEnableEXT vkCmdSetDepthClampEnableEXT;
  PFN_vkCmdSetSampleLocationsEnableEXT vkCmdSetSampleLocationsEnableEXT;
  PFN_vkCmdSetSampleLocationsEXT vkCmdSetSampleLocationsEXT;
  PFN_vkCmdSetColorBlendEnableEXT vkCmdSetColorBlendEnableEXT;
  PFN_vkCmdSetColorBlendEquationEXT vkCmdSetColorBlendEquationEXT;
  PFN_vkCmdSetColorWriteMaskEXT vkCmdSetColorWriteMaskEXT;
  PFN_vkCmdSetLineWidth vkCmdSetLineWidth;
  PFN_vkCmdWriteTimestamp vkCmdWriteTimestamp;  // XPS360 7b
  // XPS360 dt-j: tessellated stage-object draws (null: none of them).
  PFN_vkCmdSetPatchControlPointsEXT vkCmdSetPatchControlPointsEXT;
  PFN_vkCmdSetTessellationDomainOriginEXT vkCmdSetTessellationDomainOriginEXT;
  bool depth_clamp_feature;
  bool alpha_to_one_feature;
  bool logic_op_feature;
  bool sample_locations_ext;
};
extern Xps360UberFunctions g_xps360_uber_fn;

// Replays one recorded Xps360UberState (DeferredCommandBuffer::Execute).
void Xps360UberExecute(VkCommandBuffer command_buffer,
                       const Xps360UberState& state);

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_VULKAN_XPS360_UBER_STATE_H_
