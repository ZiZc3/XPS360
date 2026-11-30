/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * 6l: uber shader-object binary cache. Every launch, warm or fresh, the 15    *
 * uber modules were compiled from SPIR-V by the driver (PS ~2-2.5 s each, VS  *
 * 9-11 s, ~40 s of CPU on 4 "Vulkan Pipeline Uber" threads in the first      *
 * ~15 s of EVERY game: background load right while the game's logos play).   *
 * Now the driver's own binary (vkGetShaderBinaryDataEXT) is kept in          *
 * /data/xps360/cache/uber and created from VK_SHADER_CODE_TYPE_BINARY_EXT    *
 * next launch (milliseconds).                                                *
 * Key: the module's SPIR-V bytes + stage/next stage + module index + push     *
 * size + the driver's shaderBinaryUUID/shaderBinaryVersion +                 *
 * pipelineCacheUUID + driver version + kVersion. Any shader change (6k) or   *
 * driver change = a new key = a SPIR-V compile, then a new file. The file    *
 * carries its own checksum; a bad file or a driver refusal                   *
 * (VK_INCOMPATIBLE_SHADER_BINARY_EXT or any error) = the file is removed and *
 * the module is compiled from SPIR-V as before.                              *
 * Included by xps360_uber_draw.inc (file scope).                             *
 ******************************************************************************
 */

#include <sys/stat.h>

#include <cstdlib>
#include <cstring>
#include <vector>

#include "xenia/base/xps360_writer.h"  // XPS360 6p include

DEFINE_bool(ps5_uber_binary_cache, true,  // XPS360 6l
            "XPS360 6l: keep the uber shader objects' driver binaries in "
            "/data/xps360/cache/uber and load them next launch instead of "
            "compiling the SPIR-V again (~40 s of background CPU at every "
            "game start). Off: always compile from SPIR-V.",
            "XPS360");

namespace xps360_6l {

constexpr uint64_t kVersion = 1;
constexpr uint32_t kMagic = 0x55364C58;  // "X6LU"
constexpr const char* kDir = "/data/xps360/cache/uber";

inline uint64_t Fnv(const void* data, size_t size,
                    uint64_t h = 0xCBF29CE484222325ull) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < size; ++i) {
    h ^= p[i];
    h *= 0x100000001B3ull;
  }
  return h;
}

struct BinCache {
  bool on = false;
  uint64_t salt = 0;
  PFN_vkGetShaderBinaryDataEXT get = nullptr;
};

// The driver's identity (once, on the compile thread).
inline BinCache Init(const xe::ui::vulkan::VulkanDevice* vd) {
  BinCache c;
  if (!cvars::ps5_uber_binary_cache) return c;
  const auto& ifn = vd->vulkan_instance()->functions();
  c.get = reinterpret_cast<PFN_vkGetShaderBinaryDataEXT>(
      ifn.vkGetDeviceProcAddr(vd->device(), "vkGetShaderBinaryDataEXT"));
  if (!c.get || !ifn.vkGetPhysicalDeviceProperties2) {
    XELOGW("XPS360 6l: uber binary cache off (no vkGetShaderBinaryDataEXT)");
    return c;
  }
  VkPhysicalDeviceShaderObjectPropertiesEXT sop = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_PROPERTIES_EXT};
  VkPhysicalDeviceProperties2 p2 = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  p2.pNext = &sop;
  ifn.vkGetPhysicalDeviceProperties2(vd->physical_device(), &p2);
  uint64_t h = Fnv(sop.shaderBinaryUUID, VK_UUID_SIZE);
  h = Fnv(&sop.shaderBinaryVersion, sizeof(sop.shaderBinaryVersion), h);
  h = Fnv(p2.properties.pipelineCacheUUID, VK_UUID_SIZE, h);
  h = Fnv(&p2.properties.driverVersion, sizeof(p2.properties.driverVersion),
          h);
  h = Fnv(&kVersion, sizeof(kVersion), h);
  c.salt = h;
  mkdir("/data/xps360/cache", 0777);
  mkdir(kDir, 0777);
  c.on = true;
  return c;
}

inline uint64_t Key(const BinCache& c, const VkShaderCreateInfoEXT& ci,
                    uint32_t module, uint32_t push_size) {
  uint64_t h = Fnv(ci.pCode, ci.codeSize, c.salt);
  const uint64_t extra[4] = {uint64_t(ci.stage), uint64_t(ci.nextStage),
                             uint64_t(module), uint64_t(push_size)};
  return Fnv(extra, sizeof(extra), h);
}

inline void Path(char (&path)[128], uint64_t key) {
  snprintf(path, sizeof(path), "%s/%016llX.bin", kDir,
           static_cast<unsigned long long>(key));
}

struct Header {
  uint32_t magic;
  uint32_t version;
  uint64_t key;
  uint64_t size;
  uint64_t checksum;
};

// The cached binary for `key` (16-byte aligned, free() it), or null.
inline void* Load(uint64_t key, size_t& size) {
  char path[128];
  Path(path, key);
  FILE* f = fopen(path, "rb");
  if (!f) return nullptr;
  Header hd = {};
  void* blob = nullptr;
  bool ok = fread(&hd, sizeof(hd), 1, f) == 1 && hd.magic == kMagic &&
            hd.version == kVersion && hd.key == key && hd.size &&
            hd.size < (64u << 20);
  if (ok) {
    blob = std::aligned_alloc(16, (hd.size + 15) & ~size_t(15));
    ok = blob && fread(blob, 1, hd.size, f) == hd.size &&
         Fnv(blob, hd.size) == hd.checksum;
  }
  fclose(f);
  if (!ok) {
    std::free(blob);
    remove(path);
    XELOGW("XPS360 6l: uber binary {:016X} unreadable - removed", key);
    return nullptr;
  }
  size = hd.size;
  return blob;
}

inline void Drop(uint64_t key) {
  char path[128];
  Path(path, key);
  remove(path);
}

inline void Store(const BinCache& c, VkDevice dev, VkShaderEXT sh,
                  uint64_t key) {
  size_t size = 0;
  if (c.get(dev, sh, &size, nullptr) != VK_SUCCESS || !size) return;
  std::vector<uint8_t> blob(size);
  if (c.get(dev, sh, &size, blob.data()) != VK_SUCCESS) return;
  Header hd = {kMagic, uint32_t(kVersion), key, uint64_t(size),
               Fnv(blob.data(), size)};
  char path[128], tmp[136];
  Path(path, key);
  snprintf(tmp, sizeof(tmp), "%s.tmp", path);
  // XPS360 6p write: one buffer through the write helper.
  std::vector<uint8_t> file(sizeof(hd) + size);
  std::memcpy(file.data(), &hd, sizeof(hd));
  std::memcpy(file.data() + sizeof(hd), blob.data(), size);
  const bool ok =
      xps360::writer::WriteWholeFile(tmp, file.data(), file.size(), false);
  if (!ok || rename(tmp, path) != 0) {
    remove(tmp);
    return;
  }
  XELOGI("XPS360 6l: uber binary {:016X} saved ({} KB)", key, size / 1024);
}

}  // namespace xps360_6l
