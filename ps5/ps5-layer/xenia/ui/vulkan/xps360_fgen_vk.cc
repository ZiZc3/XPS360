/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 fgen: MihawkGen's Vulkan function pointers (xps360_fgen_vk.h).      *
 ******************************************************************************
 */

#include "xenia/ui/vulkan/xps360_fgen_vk.h"

#define XPS360_FGVK_DEFINE(name) PFN_vk##name xps360_fgvk_##name = nullptr;
XPS360_FGVK_INSTANCE(XPS360_FGVK_DEFINE)
XPS360_FGVK_DEVICE(XPS360_FGVK_DEFINE)
#undef XPS360_FGVK_DEFINE

bool Xps360FgenLoadVulkan(PFN_vkGetInstanceProcAddr get_instance_proc_addr,
                          VkInstance instance,
                          PFN_vkGetDeviceProcAddr get_device_proc_addr,
                          VkDevice device) {
  bool ok = get_instance_proc_addr && get_device_proc_addr;
  if (!ok) return false;
#define XPS360_FGVK_LOAD_I(name)                                    \
  xps360_fgvk_##name = reinterpret_cast<PFN_vk##name>(               \
      get_instance_proc_addr(instance, "vk" #name));                 \
  ok &= xps360_fgvk_##name != nullptr;
#define XPS360_FGVK_LOAD_D(name)                                    \
  xps360_fgvk_##name = reinterpret_cast<PFN_vk##name>(               \
      get_device_proc_addr(device, "vk" #name));                     \
  ok &= xps360_fgvk_##name != nullptr;
  XPS360_FGVK_INSTANCE(XPS360_FGVK_LOAD_I)
  XPS360_FGVK_DEVICE(XPS360_FGVK_LOAD_D)
#undef XPS360_FGVK_LOAD_I
#undef XPS360_FGVK_LOAD_D
  return ok;
}
