// XPS360 5s (ubershader plan P1): VK_EXT_shader_object + extended dynamic
// state 3 probe on the PS5. Included by vulkan_command_processor.cc (patch
// section 5s) at global scope; runs once at SetupContext when
// ps5_shader_object_probe is on (device made with ps5_shader_objects).
// Draws red (blend off) then green with additive blend switched on
// dynamically into a 64x64 target with shader objects only (no VkPipeline),
// reads it back and expects yellow. Logs XPS360 5s probe lines.
#include <chrono>
#include <string>
namespace xps360_5s {
// P2: the uber vertex shader (generated from xps360_uber.vs.slang).
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/xps360_uber_vs.h"
static const uint32_t xps360_probe_vs[] = {
	0x07230203,0x00010600,0x0008000b,0x0000002e,0x00000000,0x00020011,0x00000001,0x0006000b,
	0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
	0x0008000f,0x00000000,0x00000004,0x6e69616d,0x00000000,0x0000000c,0x0000001d,0x0000002d,
	0x00030003,0x00000002,0x000001c2,0x00040005,0x00000004,0x6e69616d,0x00000000,0x00030005,
	0x00000009,0x00000070,0x00060005,0x0000000c,0x565f6c67,0x65747265,0x646e4978,0x00007865,
	0x00060005,0x0000001b,0x505f6c67,0x65567265,0x78657472,0x00000000,0x00060006,0x0000001b,
	0x00000000,0x505f6c67,0x7469736f,0x006e6f69,0x00070006,0x0000001b,0x00000001,0x505f6c67,
	0x746e696f,0x657a6953,0x00000000,0x00070006,0x0000001b,0x00000002,0x435f6c67,0x4470696c,
	0x61747369,0x0065636e,0x00070006,0x0000001b,0x00000003,0x435f6c67,0x446c6c75,0x61747369,
	0x0065636e,0x00030005,0x0000001d,0x00000000,0x00030005,0x0000002b,0x00004350,0x00050006,
	0x0000002b,0x00000000,0x6f6c6f63,0x00000072,0x00030005,0x0000002d,0x00006370,0x00040047,
	0x0000000c,0x0000000b,0x0000002a,0x00030047,0x0000001b,0x00000002,0x00050048,0x0000001b,
	0x00000000,0x0000000b,0x00000000,0x00050048,0x0000001b,0x00000001,0x0000000b,0x00000001,
	0x00050048,0x0000001b,0x00000002,0x0000000b,0x00000003,0x00050048,0x0000001b,0x00000003,
	0x0000000b,0x00000004,0x00030047,0x0000002b,0x00000002,0x00050048,0x0000002b,0x00000000,
	0x00000023,0x00000000,0x00020013,0x00000002,0x00030021,0x00000003,0x00000002,0x00030016,
	0x00000006,0x00000020,0x00040017,0x00000007,0x00000006,0x00000002,0x00040020,0x00000008,
	0x00000007,0x00000007,0x00040015,0x0000000a,0x00000020,0x00000001,0x00040020,0x0000000b,
	0x00000001,0x0000000a,0x0004003b,0x0000000b,0x0000000c,0x00000001,0x0004002b,0x0000000a,
	0x0000000e,0x00000001,0x0004002b,0x0000000a,0x00000010,0x00000002,0x00040017,0x00000017,
	0x00000006,0x00000004,0x00040015,0x00000018,0x00000020,0x00000000,0x0004002b,0x00000018,
	0x00000019,0x00000001,0x0004001c,0x0000001a,0x00000006,0x00000019,0x0006001e,0x0000001b,
	0x00000017,0x00000006,0x0000001a,0x0000001a,0x00040020,0x0000001c,0x00000003,0x0000001b,
	0x0004003b,0x0000001c,0x0000001d,0x00000003,0x0004002b,0x0000000a,0x0000001e,0x00000000,
	0x0004002b,0x00000006,0x00000020,0x40000000,0x0004002b,0x00000006,0x00000022,0x3f800000,
	0x0004002b,0x00000006,0x00000025,0x00000000,0x00040020,0x00000029,0x00000003,0x00000017,
	0x0003001e,0x0000002b,0x00000017,0x00040020,0x0000002c,0x00000009,0x0000002b,0x0004003b,
	0x0000002c,0x0000002d,0x00000009,0x00050036,0x00000002,0x00000004,0x00000000,0x00000003,
	0x000200f8,0x00000005,0x0004003b,0x00000008,0x00000009,0x00000007,0x0004003d,0x0000000a,
	0x0000000d,0x0000000c,0x000500c4,0x0000000a,0x0000000f,0x0000000d,0x0000000e,0x000500c7,
	0x0000000a,0x00000011,0x0000000f,0x00000010,0x0004006f,0x00000006,0x00000012,0x00000011,
	0x0004003d,0x0000000a,0x00000013,0x0000000c,0x000500c7,0x0000000a,0x00000014,0x00000013,
	0x00000010,0x0004006f,0x00000006,0x00000015,0x00000014,0x00050050,0x00000007,0x00000016,
	0x00000012,0x00000015,0x0003003e,0x00000009,0x00000016,0x0004003d,0x00000007,0x0000001f,
	0x00000009,0x0005008e,0x00000007,0x00000021,0x0000001f,0x00000020,0x00050050,0x00000007,
	0x00000023,0x00000022,0x00000022,0x00050083,0x00000007,0x00000024,0x00000021,0x00000023,
	0x00050051,0x00000006,0x00000026,0x00000024,0x00000000,0x00050051,0x00000006,0x00000027,
	0x00000024,0x00000001,0x00070050,0x00000017,0x00000028,0x00000026,0x00000027,0x00000025,
	0x00000022,0x00050041,0x00000029,0x0000002a,0x0000001d,0x0000001e,0x0003003e,0x0000002a,
	0x00000028,0x000100fd,0x00010038
};

static const uint32_t xps360_probe_fs[] = {
	0x07230203,0x00010600,0x0008000b,0x00000012,0x00000000,0x00020011,0x00000001,0x0006000b,
	0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
	0x0007000f,0x00000004,0x00000004,0x6e69616d,0x00000000,0x00000009,0x0000000c,0x00030010,
	0x00000004,0x00000007,0x00030003,0x00000002,0x000001c2,0x00040005,0x00000004,0x6e69616d,
	0x00000000,0x00030005,0x00000009,0x0000006f,0x00030005,0x0000000a,0x00004350,0x00050006,
	0x0000000a,0x00000000,0x6f6c6f63,0x00000072,0x00030005,0x0000000c,0x00006370,0x00040047,
	0x00000009,0x0000001e,0x00000000,0x00030047,0x0000000a,0x00000002,0x00050048,0x0000000a,
	0x00000000,0x00000023,0x00000000,0x00020013,0x00000002,0x00030021,0x00000003,0x00000002,
	0x00030016,0x00000006,0x00000020,0x00040017,0x00000007,0x00000006,0x00000004,0x00040020,
	0x00000008,0x00000003,0x00000007,0x0004003b,0x00000008,0x00000009,0x00000003,0x0003001e,
	0x0000000a,0x00000007,0x00040020,0x0000000b,0x00000009,0x0000000a,0x0004003b,0x0000000b,
	0x0000000c,0x00000009,0x00040015,0x0000000d,0x00000020,0x00000001,0x0004002b,0x0000000d,
	0x0000000e,0x00000000,0x00040020,0x0000000f,0x00000009,0x00000007,0x00050036,0x00000002,
	0x00000004,0x00000000,0x00000003,0x000200f8,0x00000005,0x00050041,0x0000000f,0x00000010,
	0x0000000c,0x0000000e,0x0004003d,0x00000007,0x00000011,0x00000010,0x0003003e,0x00000009,
	0x00000011,0x000100fd,0x00010038
};

}  // namespace xps360_5s

static void Xps360ShaderObjectProbe(
    const xe::ui::vulkan::VulkanDevice* vd) {
  using namespace xe::ui::vulkan;
  using clk = std::chrono::steady_clock;
  auto ms = [](clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  if (!vd->xps360_shader_object_) {
    XELOGW("XPS360 5s probe: FAIL - shader objects not enabled on the device "
           "(ps5_shader_objects off or VK_EXT_shader_object unsupported)");
    return;
  }
  const VulkanDevice::Functions& dfn = vd->functions();
  const VkDevice dev = vd->device();
  const auto gpa = vd->vulkan_instance()->functions().vkGetDeviceProcAddr;
  std::string missing;
#define XPS360_5S_FN(n)            \
  auto n = PFN_##n(gpa(dev, #n)); \
  if (!n) missing += " " #n;
  XPS360_5S_FN(vkCreateShadersEXT)
  XPS360_5S_FN(vkDestroyShaderEXT)
  XPS360_5S_FN(vkCmdBindShadersEXT)
  XPS360_5S_FN(vkCmdSetViewportWithCountEXT)
  XPS360_5S_FN(vkCmdSetScissorWithCountEXT)
  XPS360_5S_FN(vkCmdSetRasterizerDiscardEnableEXT)
  XPS360_5S_FN(vkCmdSetCullModeEXT)
  XPS360_5S_FN(vkCmdSetFrontFaceEXT)
  XPS360_5S_FN(vkCmdSetDepthTestEnableEXT)
  XPS360_5S_FN(vkCmdSetDepthWriteEnableEXT)
  XPS360_5S_FN(vkCmdSetDepthCompareOpEXT)
  XPS360_5S_FN(vkCmdSetDepthBoundsTestEnableEXT)
  XPS360_5S_FN(vkCmdSetDepthBiasEnableEXT)
  XPS360_5S_FN(vkCmdSetStencilTestEnableEXT)
  XPS360_5S_FN(vkCmdSetPolygonModeEXT)
  XPS360_5S_FN(vkCmdSetRasterizationSamplesEXT)
  XPS360_5S_FN(vkCmdSetSampleMaskEXT)
  XPS360_5S_FN(vkCmdSetAlphaToCoverageEnableEXT)
  XPS360_5S_FN(vkCmdSetColorBlendEnableEXT)
  XPS360_5S_FN(vkCmdSetColorBlendEquationEXT)
  XPS360_5S_FN(vkCmdSetColorWriteMaskEXT)
  XPS360_5S_FN(vkCmdSetPrimitiveTopologyEXT)
  XPS360_5S_FN(vkCmdSetPrimitiveRestartEnableEXT)
  XPS360_5S_FN(vkCmdSetVertexInputEXT)
  XPS360_5S_FN(vkCmdBeginRendering)
  XPS360_5S_FN(vkCmdEndRendering)
#undef XPS360_5S_FN
  // Only needed when the matching feature is on.
  auto vkCmdSetDepthClampEnableEXT = PFN_vkCmdSetDepthClampEnableEXT(
      gpa(dev, "vkCmdSetDepthClampEnableEXT"));
  // alphaToOne / logicOp are not enabled by Edge: their states are not set.
  auto vkCmdSetSampleLocationsEnableEXT = PFN_vkCmdSetSampleLocationsEnableEXT(
      gpa(dev, "vkCmdSetSampleLocationsEnableEXT"));
  if (!missing.empty()) {
    XELOGW("XPS360 5s probe: FAIL - missing entry points:{}", missing);
    return;
  }
  const auto& eds3 = vd->xps360_eds3_;
  XELOGI(
      "XPS360 5s probe: extended dynamic state 3: polygonMode {} "
      "rasterizationSamples {} sampleMask {} alphaToCoverage {} "
      "colorBlendEnable {} colorBlendEquation {} colorWriteMask {} "
      "depthClampEnable {} logicOpEnable {} sampleLocationsEnable {} "
      "alphaToOne {}",
      eds3.extendedDynamicState3PolygonMode,
      eds3.extendedDynamicState3RasterizationSamples,
      eds3.extendedDynamicState3SampleMask,
      eds3.extendedDynamicState3AlphaToCoverageEnable,
      eds3.extendedDynamicState3ColorBlendEnable,
      eds3.extendedDynamicState3ColorBlendEquation,
      eds3.extendedDynamicState3ColorWriteMask,
      eds3.extendedDynamicState3DepthClampEnable,
      eds3.extendedDynamicState3LogicOpEnable,
      eds3.extendedDynamicState3SampleLocationsEnable,
      eds3.extendedDynamicState3AlphaToOneEnable);

  // Shader objects (unlinked: separate stages, the uber VS/PS case).
  VkPushConstantRange pcr = {
      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
  VkShaderCreateInfoEXT ci[2] = {};
  for (int i = 0; i < 2; ++i) {
    ci[i].sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
    ci[i].codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
    ci[i].pName = "main";
    ci[i].pushConstantRangeCount = 1;
    ci[i].pPushConstantRanges = &pcr;
  }
  ci[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
  ci[0].nextStage = VK_SHADER_STAGE_FRAGMENT_BIT;
  ci[0].codeSize = sizeof(xps360_5s::xps360_probe_vs);
  ci[0].pCode = xps360_5s::xps360_probe_vs;
  ci[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
  ci[1].codeSize = sizeof(xps360_5s::xps360_probe_fs);
  ci[1].pCode = xps360_5s::xps360_probe_fs;
  VkShaderEXT sh[2] = {};
  const auto t0 = clk::now();
  VkResult r = vkCreateShadersEXT(dev, 2, ci, nullptr, sh);
  const auto t1 = clk::now();
  if (r != VK_SUCCESS) {
    XELOGW("XPS360 5s probe: FAIL - vkCreateShadersEXT {}", int(r));
    return;
  }
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipelineLayoutCreateInfo lci = {
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  lci.pushConstantRangeCount = 1;
  lci.pPushConstantRanges = &pcr;
  dfn.vkCreatePipelineLayout(dev, &lci, nullptr, &layout);

  // Target + readback.
  const uint32_t W = 64, H = 64;
  VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ic.imageType = VK_IMAGE_TYPE_2D;
  ic.format = VK_FORMAT_R8G8B8A8_UNORM;
  ic.extent = {W, H, 1};
  ic.mipLevels = 1;
  ic.arrayLayers = 1;
  ic.samples = VK_SAMPLE_COUNT_1_BIT;
  ic.tiling = VK_IMAGE_TILING_OPTIMAL;
  ic.usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  ic.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImage img = VK_NULL_HANDLE;
  VkDeviceMemory imem = VK_NULL_HANDLE, bmem = VK_NULL_HANDLE;
  VkBuffer buf = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkCommandPool pool = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  std::string result = "FAIL - setup";
  double t_draw = 0.0;
  do {
    if (!util::CreateDedicatedAllocationImage(
            vd, ic, util::MemoryPurpose::kDeviceLocal, img, imem)) {
      break;
    }
    VkImageViewCreateInfo vci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = img;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = ic.format;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (dfn.vkCreateImageView(dev, &vci, nullptr, &view) != VK_SUCCESS) {
      break;
    }
    if (!util::CreateDedicatedAllocationBuffer(
            vd, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            util::MemoryPurpose::kReadback, buf, bmem)) {
      break;
    }
    VkCommandPoolCreateInfo pci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.queueFamilyIndex = vd->queue_family_graphics_compute();
    if (dfn.vkCreateCommandPool(dev, &pci, nullptr, &pool) != VK_SUCCESS) {
      break;
    }
    VkCommandBufferAllocateInfo cai = {
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cb;
    if (dfn.vkAllocateCommandBuffers(dev, &cai, &cb) != VK_SUCCESS) {
      break;
    }
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    dfn.vkBeginCommandBuffer(cb, &bi);
    VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = vci.subresourceRange;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    b.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                             0, nullptr, 0, nullptr, 1, &b);
    VkRenderingAttachmentInfo att = {
        VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    att.imageView = view;
    att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {W, H}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &att;
    vkCmdBeginRendering(cb, &ri);
    // Every state a shader-object draw needs, all dynamic.
    VkViewport vp = {0.f, 0.f, float(W), float(H), 0.f, 1.f};
    VkRect2D sc = {{0, 0}, {W, H}};
    vkCmdSetViewportWithCountEXT(cb, 1, &vp);
    vkCmdSetScissorWithCountEXT(cb, 1, &sc);
    vkCmdSetRasterizerDiscardEnableEXT(cb, VK_FALSE);
    vkCmdSetCullModeEXT(cb, VK_CULL_MODE_NONE);
    vkCmdSetFrontFaceEXT(cb, VK_FRONT_FACE_COUNTER_CLOCKWISE);
    vkCmdSetDepthTestEnableEXT(cb, VK_FALSE);
    vkCmdSetDepthWriteEnableEXT(cb, VK_FALSE);
    vkCmdSetDepthCompareOpEXT(cb, VK_COMPARE_OP_ALWAYS);
    vkCmdSetDepthBoundsTestEnableEXT(cb, VK_FALSE);
    vkCmdSetDepthBiasEnableEXT(cb, VK_FALSE);
    vkCmdSetStencilTestEnableEXT(cb, VK_FALSE);
    vkCmdSetPolygonModeEXT(cb, VK_POLYGON_MODE_FILL);
    vkCmdSetRasterizationSamplesEXT(cb, VK_SAMPLE_COUNT_1_BIT);
    VkSampleMask smask = ~0u;
    vkCmdSetSampleMaskEXT(cb, VK_SAMPLE_COUNT_1_BIT, &smask);
    vkCmdSetAlphaToCoverageEnableEXT(cb, VK_FALSE);
    if (vd->properties().depthClamp && vkCmdSetDepthClampEnableEXT) {
      vkCmdSetDepthClampEnableEXT(cb, VK_FALSE);
    }
    if (vd->extensions().ext_EXT_sample_locations &&
        vkCmdSetSampleLocationsEnableEXT) {
      vkCmdSetSampleLocationsEnableEXT(cb, VK_FALSE);
    }
    VkColorComponentFlags wm = 0xF;
    vkCmdSetColorWriteMaskEXT(cb, 0, 1, &wm);
    VkColorBlendEquationEXT eq = {VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE,
                                  VK_BLEND_OP_ADD,     VK_BLEND_FACTOR_ONE,
                                  VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD};
    vkCmdSetColorBlendEquationEXT(cb, 0, 1, &eq);
    vkCmdSetPrimitiveTopologyEXT(cb, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    vkCmdSetPrimitiveRestartEnableEXT(cb, VK_FALSE);
    vkCmdSetVertexInputEXT(cb, 0, nullptr, 0, nullptr);
    // Every graphics stage the device has gets a binding (null = unused).
    VkShaderStageFlagBits stages[5] = {
        VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
        VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
        VK_SHADER_STAGE_GEOMETRY_BIT, VK_SHADER_STAGE_FRAGMENT_BIT};
    VkShaderEXT bound[5] = {sh[0], VK_NULL_HANDLE, VK_NULL_HANDLE,
                            VK_NULL_HANDLE, sh[1]};
    vkCmdBindShadersEXT(cb, 5, stages, bound);
    const float red[4] = {1.f, 0.f, 0.f, 1.f};
    const float green[4] = {0.f, 1.f, 0.f, 1.f};
    VkBool32 off = VK_FALSE, on = VK_TRUE;
    vkCmdSetColorBlendEnableEXT(cb, 0, 1, &off);
    dfn.vkCmdPushConstants(cb, layout, pcr.stageFlags, 0, 16, red);
    dfn.vkCmdDraw(cb, 3, 1, 0, 0);
    // Same shaders, blend switched on between draws: red + green = yellow.
    vkCmdSetColorBlendEnableEXT(cb, 0, 1, &on);
    dfn.vkCmdPushConstants(cb, layout, pcr.stageFlags, 0, 16, green);
    dfn.vkCmdDraw(cb, 3, 1, 0, 0);
    vkCmdEndRendering(cb);
    b.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &b);
    VkBufferImageCopy cp = {};
    cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    cp.imageExtent = {W, H, 1};
    dfn.vkCmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               buf, 1, &cp);
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr,
                             0, nullptr);
    dfn.vkEndCommandBuffer(cb);
    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    dfn.vkCreateFence(dev, &fci, nullptr, &fence);
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    const auto t2 = clk::now();
    {
      VulkanDevice::Queue::Acquisition qa =
          vd->AcquireQueue(vd->queue_family_graphics_compute(), 0);
      r = dfn.vkQueueSubmit(qa.queue(), 1, &si, fence);
    }
    if (r != VK_SUCCESS) {
      result = fmt::format("FAIL - submit {}", int(r));
      break;
    }
    r = dfn.vkWaitForFences(dev, 1, &fence, VK_TRUE, 2000000000ull);
    t_draw = ms(t2, clk::now());
    if (r != VK_SUCCESS) {
      result = fmt::format("FAIL - fence {}", int(r));
      break;
    }
    void* mapped = nullptr;
    dfn.vkMapMemory(dev, bmem, 0, VK_WHOLE_SIZE, 0, &mapped);
    VkMappedMemoryRange mr = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    mr.memory = bmem;
    mr.size = VK_WHOLE_SIZE;
    dfn.vkInvalidateMappedMemoryRanges(dev, 1, &mr);
    const uint32_t* px = static_cast<const uint32_t*>(mapped);
    uint32_t good = 0, first_bad = 0;
    for (uint32_t i = 0; i < W * H; ++i) {
      if (px[i] == 0xFF00FFFFu) {
        ++good;
      } else if (!first_bad) {
        first_bad = px[i] | 1u;
      }
    }
    dfn.vkUnmapMemory(dev, bmem);
    result = good == W * H
                 ? std::string("PASS")
                 : fmt::format(
                       "FAIL - {} of {} pixels yellow (first other {:08X})",
                       good, W * H, first_bad);
  } while (false);
  XELOGI(
      "XPS360 5s probe: shader objects {}: VS+FS shader objects created in "
      "{:.2f} ms (no pipeline), 2 draws with blend switched dynamically, "
      "submit + wait {:.2f} ms",
      result, ms(t0, t1), t_draw);
  // P2: one-time driver compile of the uber VS as a shader object, with the
  // translated VS's descriptor sets (set 0: shared memory storage buffer;
  // set 1: system / float / bool-loop / fetch constant buffers) and its
  // per-draw push constants.
  {
    VkDescriptorSetLayoutBinding b0 = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                       VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    VkDescriptorSetLayoutBinding b1[4] = {};
    const uint32_t cb_bindings[4] = {0, 1, 3, 4};
    for (int i = 0; i < 4; ++i) {
      b1[i] = {cb_bindings[i], VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
               VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo dl = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    VkDescriptorSetLayout sets[2] = {};
    dl.bindingCount = 1;
    dl.pBindings = &b0;
    dfn.vkCreateDescriptorSetLayout(dev, &dl, nullptr, &sets[0]);
    dl.bindingCount = 4;
    dl.pBindings = b1;
    dfn.vkCreateDescriptorSetLayout(dev, &dl, nullptr, &sets[1]);
    VkPushConstantRange upc = {VK_SHADER_STAGE_VERTEX_BIT, 0, 112};
    VkShaderCreateInfoEXT uci = {VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT};
    uci.stage = VK_SHADER_STAGE_VERTEX_BIT;
    uci.nextStage = VK_SHADER_STAGE_FRAGMENT_BIT;
    uci.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
    uci.codeSize = sizeof(xps360_5s::xps360_uber_vs);
    uci.pCode = xps360_5s::xps360_uber_vs;
    uci.pName = "main";
    uci.setLayoutCount = 2;
    uci.pSetLayouts = sets;
    uci.pushConstantRangeCount = 1;
    uci.pPushConstantRanges = &upc;
    VkShaderEXT uber = VK_NULL_HANDLE;
    const auto u0 = clk::now();
    VkResult ur = vkCreateShadersEXT(dev, 1, &uci, nullptr, &uber);
    const auto u1 = clk::now();
    XELOGI("XPS360 5s probe: uber VS shader object ({} KB SPIR-V): {} in "
           "{:.1f} ms (one-time driver compile)",
           sizeof(xps360_5s::xps360_uber_vs) / 1024,
           ur == VK_SUCCESS ? "created" : "FAILED", ms(u0, u1));
    if (uber) vkDestroyShaderEXT(dev, uber, nullptr);
    dfn.vkDestroyDescriptorSetLayout(dev, sets[0], nullptr);
    dfn.vkDestroyDescriptorSetLayout(dev, sets[1], nullptr);
  }
  if (fence) dfn.vkDestroyFence(dev, fence, nullptr);
  if (pool) dfn.vkDestroyCommandPool(dev, pool, nullptr);
  if (buf) dfn.vkDestroyBuffer(dev, buf, nullptr);
  if (bmem) dfn.vkFreeMemory(dev, bmem, nullptr);
  if (view) dfn.vkDestroyImageView(dev, view, nullptr);
  if (img) dfn.vkDestroyImage(dev, img, nullptr);
  if (imem) dfn.vkFreeMemory(dev, imem, nullptr);
  if (layout) dfn.vkDestroyPipelineLayout(dev, layout, nullptr);
  vkDestroyShaderEXT(dev, sh[0], nullptr);
  vkDestroyShaderEXT(dev, sh[1], nullptr);
}
