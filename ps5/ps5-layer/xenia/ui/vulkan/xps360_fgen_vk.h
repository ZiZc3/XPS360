/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 fgen: the Vulkan calls of MihawkGen (mihawkgen/, PS5_MihawkGen by   *
 * Mihawk, GPL-3.0-or-later). The library calls Vulkan by its global names   *
 * (volk in its own titles); Xenia has no globals (VK_NO_PROTOTYPES, its     *
 * own function tables). Every library source is compiled with this header   *
 * first: each vkName it calls becomes a pointer xps360_fgvk_Name, loaded    *
 * once from Xenia's device (xps360_fgen_vk.cc, Xps360FgenLoadVulkan).       *
 ******************************************************************************
 */

#ifndef XENIA_UI_VULKAN_XPS360_FGEN_VK_H_
#define XENIA_UI_VULKAN_XPS360_FGEN_VK_H_

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

// Instance-level, then device-level functions the library uses.
// XPS360 lsfg: + what the Lossless Scaling and FSR 3 ports call.
#define XPS360_FGVK_INSTANCE(X)        \
  X(GetPhysicalDeviceMemoryProperties) \
  X(GetPhysicalDeviceFormatProperties) \
  X(GetPhysicalDeviceProperties)       \
  X(GetDeviceProcAddr)
#define XPS360_FGVK_DEVICE(X) \
  X(AllocateDescriptorSets)   \
  X(AllocateMemory)           \
  X(BindBufferMemory)         \
  X(BindImageMemory)          \
  X(CmdBindDescriptorSets)    \
  X(CmdBindPipeline)          \
  X(CmdClearColorImage)       \
  X(CmdDispatch)              \
  X(CmdFillBuffer)            \
  X(CmdPipelineBarrier)       \
  X(CmdResetQueryPool)        \
  X(CmdPushConstants)         \
  X(CmdWriteTimestamp)        \
  X(CreateBuffer)             \
  X(CreateComputePipelines)   \
  X(CreateDescriptorPool)     \
  X(CreateDescriptorSetLayout)\
  X(CreateImage)              \
  X(CreateImageView)          \
  X(CreatePipelineLayout)     \
  X(CreateQueryPool)          \
  X(CreateSampler)            \
  X(CreateShaderModule)       \
  X(DestroyBuffer)            \
  X(DestroyDescriptorPool)    \
  X(DestroyDescriptorSetLayout) \
  X(DestroyImage)             \
  X(DestroyImageView)         \
  X(DestroyPipeline)          \
  X(DestroyPipelineLayout)    \
  X(DestroyQueryPool)         \
  X(DestroySampler)           \
  X(DestroyShaderModule)      \
  X(FreeMemory)               \
  X(GetBufferMemoryRequirements) \
  X(GetImageMemoryRequirements) \
  X(GetQueryPoolResults)      \
  X(MapMemory)                \
  X(UnmapMemory)              \
  X(UpdateDescriptorSets)

#define XPS360_FGVK_DECLARE(name) extern PFN_vk##name xps360_fgvk_##name;
XPS360_FGVK_INSTANCE(XPS360_FGVK_DECLARE)
XPS360_FGVK_DEVICE(XPS360_FGVK_DECLARE)
#undef XPS360_FGVK_DECLARE

// Loads the pointers (true when every one was found). Safe to call again.
bool Xps360FgenLoadVulkan(PFN_vkGetInstanceProcAddr get_instance_proc_addr,
                          VkInstance instance,
                          PFN_vkGetDeviceProcAddr get_device_proc_addr,
                          VkDevice device);

#ifdef XPS360_FGEN_LIBRARY_SOURCE
// Only in the library's own sources (xps360_fgen_lib_*.cc).
#define vkGetPhysicalDeviceMemoryProperties xps360_fgvk_GetPhysicalDeviceMemoryProperties
#define vkGetPhysicalDeviceFormatProperties xps360_fgvk_GetPhysicalDeviceFormatProperties
#define vkGetPhysicalDeviceProperties xps360_fgvk_GetPhysicalDeviceProperties
#define vkGetDeviceProcAddr xps360_fgvk_GetDeviceProcAddr
#define vkCmdFillBuffer xps360_fgvk_CmdFillBuffer
#define vkCmdResetQueryPool xps360_fgvk_CmdResetQueryPool
#define vkCreateQueryPool xps360_fgvk_CreateQueryPool
#define vkDestroyQueryPool xps360_fgvk_DestroyQueryPool
#define vkGetQueryPoolResults xps360_fgvk_GetQueryPoolResults
#define vkAllocateDescriptorSets xps360_fgvk_AllocateDescriptorSets
#define vkAllocateMemory xps360_fgvk_AllocateMemory
#define vkBindBufferMemory xps360_fgvk_BindBufferMemory
#define vkBindImageMemory xps360_fgvk_BindImageMemory
#define vkCmdBindDescriptorSets xps360_fgvk_CmdBindDescriptorSets
#define vkCmdBindPipeline xps360_fgvk_CmdBindPipeline
#define vkCmdClearColorImage xps360_fgvk_CmdClearColorImage
#define vkCmdDispatch xps360_fgvk_CmdDispatch
#define vkCmdPipelineBarrier xps360_fgvk_CmdPipelineBarrier
#define vkCmdPushConstants xps360_fgvk_CmdPushConstants
#define vkCmdWriteTimestamp xps360_fgvk_CmdWriteTimestamp
#define vkCreateBuffer xps360_fgvk_CreateBuffer
#define vkCreateComputePipelines xps360_fgvk_CreateComputePipelines
#define vkCreateDescriptorPool xps360_fgvk_CreateDescriptorPool
#define vkCreateDescriptorSetLayout xps360_fgvk_CreateDescriptorSetLayout
#define vkCreateImage xps360_fgvk_CreateImage
#define vkCreateImageView xps360_fgvk_CreateImageView
#define vkCreatePipelineLayout xps360_fgvk_CreatePipelineLayout
#define vkCreateSampler xps360_fgvk_CreateSampler
#define vkCreateShaderModule xps360_fgvk_CreateShaderModule
#define vkDestroyBuffer xps360_fgvk_DestroyBuffer
#define vkDestroyDescriptorPool xps360_fgvk_DestroyDescriptorPool
#define vkDestroyDescriptorSetLayout xps360_fgvk_DestroyDescriptorSetLayout
#define vkDestroyImage xps360_fgvk_DestroyImage
#define vkDestroyImageView xps360_fgvk_DestroyImageView
#define vkDestroyPipeline xps360_fgvk_DestroyPipeline
#define vkDestroyPipelineLayout xps360_fgvk_DestroyPipelineLayout
#define vkDestroySampler xps360_fgvk_DestroySampler
#define vkDestroyShaderModule xps360_fgvk_DestroyShaderModule
#define vkFreeMemory xps360_fgvk_FreeMemory
#define vkGetBufferMemoryRequirements xps360_fgvk_GetBufferMemoryRequirements
#define vkGetImageMemoryRequirements xps360_fgvk_GetImageMemoryRequirements
#define vkMapMemory xps360_fgvk_MapMemory
#define vkUnmapMemory xps360_fgvk_UnmapMemory
#define vkUpdateDescriptorSets xps360_fgvk_UpdateDescriptorSets
#pragma clang diagnostic ignored "-Weverything"
#endif

#endif  // XENIA_UI_VULKAN_XPS360_FGEN_VK_H_
