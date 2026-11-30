// XPS360 6a: bug button + rolling frame recorder. Included by
// vulkan_command_processor.cc at global scope, after 5u's xps360_uber_draw.inc
// (patch section 6a).
//
// Always on (ps5_bugrec): every PRESENTED frame (the guest output image after
// gamma / FXAA, refreshed in IssueSwap; frames 5n holds are not presented and
// not recorded) is downscaled on the GPU to fit 640x360 and stored as BC1
// (4 bits per pixel, 112.5 KiB) in a ring of ps5_bugrec_frames slots in one
// host-visible buffer (288 slots = 33.75 MiB = 4.8 s at 60 fps, 9.6 s at 30).
// The same dispatch counts saturated magenta / green, near-white, near-black
// pixels and the luma sum per workgroup. Per slot the GPU thread keeps the
// frame's metadata (guest frame, time, draws, uber draws, incomplete draws,
// held frames, resolves, pipelines compiled, textures loaded).
// GPU-thread cost: ~10 deferred commands per frame, no waits, no syscalls.
//
// The "XPS360 Bug Saver" thread (lowest priority, 767) polls every 50 ms:
//  - the bug button: TWO FINGERS ON THE TOUCHPAD for 0.5 s (no click). Touch
//    is never passed to Xbox games, so no game can react to it. Remote: pad
//    bit 0x0400 ("BUG" in tools/ps5ctl.py pad), or the file
//    /data/xps360/bug.now;
//  - auto triggers (ps5_bugrec_auto): the 3c/5i flash detector and the colour
//    anomaly check here (a frame's share of saturated magenta+green pixels
//    jumps far over the recent average), in gameplay frames only, 1.5 s
//    after the event, at most ps5_bugrec_auto_max a launch, 60 s apart.
// A trigger freezes the ring (the GPU thread stops writing it), the frames
// are decoded on this thread and written to /data/xps360/bugs/<time>-<why>/
// (f<NNN>-<guest frame>.jpg + meta.txt + log.txt = the log's last ~10 s),
// then recording resumes. The game keeps running; nothing waits for the save.
// On screen: a small line at the bottom left (FpsOverlay, xps360_main.cc).

#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

#include <ctime>
#include <thread>

#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "third_party/stb/stb_image_write.h"

DEFINE_bool(ps5_bugrec, true,  // XPS360 6a cvars
            "XPS360: rolling recorder of the last presented frames (GPU, "
            "640x360 BC1); two fingers on the touchpad for 0.5 s saves them to "
            "/data/xps360/bugs.",
            "XPS360");
DEFINE_uint32(ps5_bugrec_frames, 288,
              "XPS360: frames in the bug recorder's ring (120 KiB each).",
              "XPS360");
DEFINE_bool(ps5_bugrec_auto, false,  // XPS360 6h off (the bug button stays)
            "XPS360: the bug recorder also saves by itself when the flash "
            "detector or the colour anomaly check fires (rate-limited).",
            "XPS360");
DEFINE_uint32(ps5_bugrec_auto_max, 3,
              "XPS360: automatic bug saves per launch at most.", "XPS360");
DEFINE_uint32(ps5_bugrec_auto_min_draws, 1000,
              "XPS360: automatic bug saves only for frames with at least this "
              "many draws (gameplay, not loading screens).",
              "XPS360");
DEFINE_bool(ps5_bugrec_auto_colour, true,  // XPS360 6j colour bursts
            "XPS360 6j: automatic saves for short magenta/green bursts only "
            "(a frame whose saturated magenta+green share jumps over the "
            "recent level and falls back within "
            "ps5_bugrec_burst_frames), in any frame (loading too). No flash "
            "detector fades. Same limits as ps5_bugrec_auto (3 a launch, "
            "60 s apart).",
            "XPS360");
DEFINE_uint32(ps5_bugrec_burst_frames, 6,
              "XPS360 6j: longest colour burst (frames) that counts as a "
              "glitch; a longer one is a scene change.",
              "XPS360");

extern "C" int32_t sceKernelAvailableFlexibleMemorySize(size_t* available);
extern "C" int scePthreadSetprio(pthread_t thread, int priority);
extern "C" void pthread_set_name_np(pthread_t thread, const char* name);
// app_ps5/dualsense_input_ps5.cc: fingers on the touchpad (remote 0x0400 = 2).
extern std::atomic<uint8_t> xps360_pad_touches;
extern std::atomic<uint8_t> xps360_pad_touch_click;  // XPS360 6b
extern std::atomic<uint16_t> xps360_pad_buttons;     // XPS360 6b
// Read by FpsOverlay (app_ps5/xps360_main.cc): a short note at the bottom left
// until xps360_bugrec_note_until_ms (steady clock, ms).
std::atomic<uint64_t> xps360_bugrec_note_until_ms{0};
char xps360_bugrec_note[160];
// XPS360 7x: every value the settings files set this launch ("name = value; "
// - per-game toml, then settings.toml), written by ApplySettingsFile
// (app_ps5/xps360_main.cc) before the emulator starts; printed in meta.txt so
// a clip shows when a test switch was left on (Skyrim cart clips 2026-11-19 ran
// with ps5_zc_fence_hold = false left over from a DOA4 A/B).
char xps360_settings_note[1024];
// XPS360 8a: the resolution scale this launch asked for and where it came from
// (launcher choice / default / settings file), written by xps360_main.cc
// before the emulator starts; the Vulkan backend appends what it really runs.
char xps360_8a_resolution_note[256];
DECLARE_bool(ps5_zc_fence_hold);  // XPS360 7x (gpu/command_processor.cc)
DECLARE_bool(shared_memory_zero_copy);  // XPS360 7x

namespace xe {
namespace gpu {
namespace vulkan {
namespace xps360_6a {
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/xps360_bugrec_cs.h"

constexpr uint32_t kMaxW = 640, kMaxH = 360;
constexpr uint32_t kBc1Bytes = (kMaxW / 4) * (kMaxH / 4) * 8;  // 115,200
constexpr uint32_t kGroupsX = (kMaxW / 4 + 7) / 8, kGroupsY = (kMaxH / 4 + 7) / 8;
constexpr uint32_t kStatsBytes = kGroupsX * kGroupsY * 8 * 4;  // 7,680
constexpr uint32_t kSlotBytes = kBc1Bytes + kStatsBytes;       // 122,880
constexpr uint32_t kSets = 6;

struct Meta {
  uint64_t t_us = 0, submission = 0;
  uint32_t frame = 0, w = 0, h = 0, src_w = 0, src_h = 0, frame_us = 0;
  uint32_t draws = 0, uber = 0, incomplete = 0, held = 0, resolves = 0,
           pipes = 0, textures = 0;
};
struct Stats {
  uint32_t magenta = 0, green = 0, luma = 0, white = 0, black = 0, count = 0;
};
struct Set {
  VkDescriptorSet set = VK_NULL_HANDLE;
  uint64_t version = ~uint64_t(0);
  uint64_t last_submission = 0;
};
struct Push {
  uint32_t src_w, src_h, dst_w, dst_h, slot_dword, stats_dword, groups_x, pad;
};

struct State {
  bool ok = false;
  uint32_t slots = 0;
  const ui::vulkan::VulkanDevice* device = nullptr;
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  uint32_t memory_type = 0;
  VkDeviceSize memory_size = 0;
  uint8_t* mapped = nullptr;
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  Set sets[kSets];
  std::unique_ptr<Meta[]> meta;
  std::unique_ptr<Stats[]> stats;  // saver thread only
  std::atomic<uint64_t> written{0};
  std::atomic<uint64_t> completed{0};
  std::atomic<bool> frozen{false};
  std::atomic<uint64_t> record_ticks{0}, recorded{0}, skipped_frozen{0};
  bool fsi = false;
  // GPU thread: counters at the last recorded frame.
  uint64_t p_draws = 0, p_pipes = 0, p_tex = 0, p_incomplete = 0, p_held = 0,
           p_res = 0, p_t_us = 0;
  uint32_t p_uber = 0;
};
State g;
bool g_init_tried = false;
std::atomic<uint32_t> g_auto_request{0};
std::atomic<const char*> g_auto_reason{nullptr};
std::atomic<uint32_t> g_auto_frame{0};

uint64_t NowUs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}
size_t FlexibleMiB() {
  size_t available = 0;
  sceKernelAvailableFlexibleMemorySize(&available);
  return available >> 20;
}

void SaverThread();

bool Init(const ui::vulkan::VulkanDevice* device) {
  const ui::vulkan::VulkanDevice::Functions& dfn = device->functions();
  const VkDevice dev = device->device();
  const uint64_t t0 = NowUs();
  const size_t flex0 = FlexibleMiB();
  g.device = device;
  g.slots = std::clamp(uint32_t(cvars::ps5_bugrec_frames), 16u, 1024u);
  const VkDeviceSize size = VkDeviceSize(g.slots) * kSlotBytes;
  if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
          device, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
          ui::vulkan::util::MemoryPurpose::kReadback, g.buffer, g.memory,
          &g.memory_type, &g.memory_size)) {
    XELOGE("XPS360 6a recorder: no {} MiB ring buffer - off", size >> 20);
    return false;
  }
  void* mapping = nullptr;
  if (dfn.vkMapMemory(dev, g.memory, 0, VK_WHOLE_SIZE, 0, &mapping) !=
      VK_SUCCESS) {
    XELOGE("XPS360 6a recorder: ring not mappable - off");
    return false;
  }
  g.mapped = static_cast<uint8_t*>(mapping);
  VkDescriptorSetLayoutBinding bindings[2] = {};
  bindings[0].binding = 0;
  bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
  bindings[0].descriptorCount = 1;
  bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  bindings[1].binding = 1;
  bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  bindings[1].descriptorCount = 1;
  bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  VkDescriptorSetLayoutCreateInfo dsl_info = {
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dsl_info.bindingCount = 2;
  dsl_info.pBindings = bindings;
  if (dfn.vkCreateDescriptorSetLayout(dev, &dsl_info, nullptr,
                                      &g.set_layout) != VK_SUCCESS) {
    return false;
  }
  VkDescriptorPoolSize pool_sizes[2] = {
      {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kSets},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kSets}};
  VkDescriptorPoolCreateInfo pool_info = {
      VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pool_info.maxSets = kSets;
  pool_info.poolSizeCount = 2;
  pool_info.pPoolSizes = pool_sizes;
  if (dfn.vkCreateDescriptorPool(dev, &pool_info, nullptr, &g.pool) !=
      VK_SUCCESS) {
    return false;
  }
  VkDescriptorSetLayout set_layouts[kSets];
  for (uint32_t i = 0; i < kSets; ++i) set_layouts[i] = g.set_layout;
  VkDescriptorSetAllocateInfo alloc_info = {
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  alloc_info.descriptorPool = g.pool;
  alloc_info.descriptorSetCount = kSets;
  alloc_info.pSetLayouts = set_layouts;
  VkDescriptorSet sets[kSets];
  if (dfn.vkAllocateDescriptorSets(dev, &alloc_info, sets) != VK_SUCCESS) {
    return false;
  }
  for (uint32_t i = 0; i < kSets; ++i) g.sets[i].set = sets[i];
  VkPushConstantRange push_range = {VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                    sizeof(Push)};
  VkPipelineLayoutCreateInfo layout_info = {
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  layout_info.setLayoutCount = 1;
  layout_info.pSetLayouts = &g.set_layout;
  layout_info.pushConstantRangeCount = 1;
  layout_info.pPushConstantRanges = &push_range;
  if (dfn.vkCreatePipelineLayout(dev, &layout_info, nullptr, &g.layout) !=
      VK_SUCCESS) {
    return false;
  }
  g.pipeline = ui::vulkan::util::CreateComputePipeline(
      device, g.layout, xps360_bugrec_cs, sizeof(xps360_bugrec_cs));
  if (g.pipeline == VK_NULL_HANDLE) {
    XELOGE("XPS360 6a recorder: compute pipeline failed - off");
    return false;
  }
  g.meta.reset(new Meta[g.slots]);
  g.stats.reset(new Stats[g.slots]);
  const size_t flex1 = FlexibleMiB();
  const auto& mt = device->memory_types();
  XELOGI(
      "XPS360 6a recorder: ring {} frames x {} KiB = {:.2f} MiB (memory type "
      "{}{}{}{}), set up in {} ms; flexible memory {} -> {} MiB free",
      g.slots, kSlotBytes / 1024, double(g.memory_size) / (1024.0 * 1024.0),
      g.memory_type, (mt.host_cached >> g.memory_type) & 1 ? " cached" : "",
      (mt.host_coherent >> g.memory_type) & 1 ? " coherent" : "",
      (mt.device_local >> g.memory_type) & 1 ? " device-local" : "",
      (NowUs() - t0) / 1000, flex0, flex1);
  std::thread(SaverThread).detach();
  return true;
}

// GPU thread, in the swap's guest output refresher after gamma / FXAA (the
// image is in GENERAL, written by compute), before Edge's release barrier.
void Record(const ui::vulkan::VulkanDevice* device, DeferredCommandBuffer& dcb,
            VkImageView view, uint64_t version, uint32_t src_w, uint32_t src_h,
            uint64_t current_submission, uint64_t completed_submission,
            uint64_t resolves, uint32_t uber_counter, bool fsi) {
  if (!cvars::ps5_bugrec || !src_w || !src_h) {
    return;
  }
  if (!g_init_tried) {
    g_init_tried = true;
    g.ok = Init(device);
  }
  if (!g.ok) {
    return;
  }
  const uint64_t tick0 = xe::Clock::QueryHostTickCount();
  g.completed.store(completed_submission, std::memory_order_release);
  if (g.frozen.load(std::memory_order_acquire)) {
    g.skipped_frozen.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  g.fsi = fsi;
  const ui::vulkan::VulkanDevice::Functions& dfn = device->functions();
  // Descriptor set for this guest output image (one per mailbox image).
  Set* set = nullptr;
  for (Set& s : g.sets) {
    if (s.version == version) {
      set = &s;
      break;
    }
  }
  if (!set) {
    for (Set& s : g.sets) {
      if (s.last_submission <= completed_submission &&
          (!set || s.last_submission < set->last_submission)) {
        set = &s;
      }
    }
    if (!set) {
      return;  // all sets in flight (never with 3 mailbox images)
    }
    VkDescriptorImageInfo image_info = {VK_NULL_HANDLE, view,
                                        VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo buffer_info = {g.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet writes[2] = {};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = set->set;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    writes[0].pImageInfo = &image_info;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = set->set;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[1].pBufferInfo = &buffer_info;
    dfn.vkUpdateDescriptorSets(device->device(), 2, writes, 0, nullptr);
    set->version = version;
  }
  set->last_submission = current_submission;

  // Downscaled size: fits 640x360, aspect kept, multiples of 4.
  uint32_t w, h;
  if (uint64_t(src_w) * kMaxH >= uint64_t(src_h) * kMaxW) {
    w = kMaxW;
    h = uint32_t(uint64_t(kMaxW) * src_h / src_w);
  } else {
    h = kMaxH;
    w = uint32_t(uint64_t(kMaxH) * src_w / src_h);
  }
  w = std::clamp(w & ~3u, 4u, kMaxW);
  h = std::clamp(h & ~3u, 4u, kMaxH);
  const uint64_t n = g.written.load(std::memory_order_relaxed);
  const uint32_t slot = uint32_t(n % g.slots);
  Push push;
  push.src_w = src_w;
  push.src_h = src_h;
  push.dst_w = w;
  push.dst_h = h;
  push.slot_dword = slot * (kSlotBytes / 4);
  push.stats_dword = push.slot_dword + kBc1Bytes / 4;
  push.groups_x = (w / 4 + 7) / 8;
  push.pad = 0;
  const uint32_t groups_y = (h / 4 + 7) / 8;

  VkMemoryBarrier before = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_SHADER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT};
  dcb.CmdVkPipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &before,
                           0, nullptr, 0, nullptr);
  dcb.CmdVkBindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, g.pipeline);
  dcb.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, g.layout, 0, 1,
                              &set->set, 0, nullptr);
  dcb.CmdVkPushConstants(g.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                         sizeof(push), &push);
  dcb.CmdVkDispatch(push.groups_x, groups_y, 1);
  VkBufferMemoryBarrier to_host = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  to_host.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  to_host.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  to_host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  to_host.buffer = g.buffer;
  to_host.offset = VkDeviceSize(slot) * kSlotBytes;
  to_host.size = kSlotBytes;
  dcb.CmdVkPipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1,
                           &to_host, 0, nullptr);

  // Metadata (counters since the last recorded frame).
  namespace st = xe::xps360_stats;
  const uint64_t draws = st::draws.load(std::memory_order_relaxed);
  const uint64_t pipes = st::pipeline_count.load(std::memory_order_relaxed);
  const uint64_t tex = st::texture_loads.load(std::memory_order_relaxed);
  const uint64_t incomplete = ::xps360_5n_incomplete;
  const uint64_t held = ::xps360_hold.held_total;
  const uint64_t t_us = NowUs();
  Meta& m = g.meta[slot];
  m.t_us = t_us;
  m.submission = current_submission;
  m.frame = st::frame.load(std::memory_order_relaxed);
  m.w = w;
  m.h = h;
  m.src_w = src_w;
  m.src_h = src_h;
  m.frame_us = g.p_t_us ? uint32_t(std::min<uint64_t>(t_us - g.p_t_us,
                                                       0xFFFFFFFFu))
                        : 0;
  m.draws = uint32_t(draws - g.p_draws);
  // 5u resets its counter once a second (Xps360UberLog).
  m.uber = uber_counter >= g.p_uber ? uber_counter - g.p_uber : uber_counter;
  g.p_uber = uber_counter;
  m.incomplete = uint32_t(incomplete - g.p_incomplete);
  m.held = uint32_t(held - g.p_held);
  m.resolves = uint32_t(resolves - g.p_res);
  m.pipes = uint32_t(pipes - g.p_pipes);
  m.textures = uint32_t(tex - g.p_tex);
  g.p_draws = draws;
  g.p_pipes = pipes;
  g.p_tex = tex;
  g.p_incomplete = incomplete;
  g.p_held = held;
  g.p_res = resolves;
  g.p_t_us = t_us;
  g.written.store(n + 1, std::memory_order_release);
  g.recorded.fetch_add(1, std::memory_order_relaxed);
  g.record_ticks.fetch_add(xe::Clock::QueryHostTickCount() - tick0,
                           std::memory_order_relaxed);
}

// GPU thread (flash detector): a request for an automatic save.
void Auto(const char* why) {
  if (!cvars::ps5_bugrec || !cvars::ps5_bugrec_auto || !g.ok) {
    return;
  }
  g_auto_reason.store(why, std::memory_order_relaxed);
  g_auto_frame.store(xe::xps360_stats::frame.load(std::memory_order_relaxed),
                     std::memory_order_relaxed);
  g_auto_request.store(1, std::memory_order_release);
}

void Note(const std::string& text, uint32_t ms) {
  std::snprintf(xps360_bugrec_note, sizeof(xps360_bugrec_note), "%s",
                text.c_str());
  xps360_bugrec_note_until_ms.store(NowUs() / 1000 + ms,
                                    std::memory_order_release);
}

void Invalidate(uint32_t slot) {
  const auto& mt = g.device->memory_types();
  if ((mt.host_coherent >> g.memory_type) & 1) {
    return;
  }
  ui::vulkan::util::InvalidateMappedMemoryRange(
      g.device, g.memory, g.memory_type, VkDeviceSize(slot) * kSlotBytes,
      g.memory_size, kSlotBytes);
}

// Sums a slot's per-workgroup statistics.
Stats SumStats(uint32_t slot, const Meta& m) {
  Stats s;
  const uint32_t* p = reinterpret_cast<const uint32_t*>(
      g.mapped + size_t(slot) * kSlotBytes + kBc1Bytes);
  const uint32_t gx = (m.w / 4 + 7) / 8, gy = (m.h / 4 + 7) / 8;
  for (uint32_t k = 0; k < gx * gy && k < kGroupsX * kGroupsY; ++k) {
    s.magenta += p[k * 8 + 0];
    s.green += p[k * 8 + 1];
    s.luma += p[k * 8 + 2];
    s.white += p[k * 8 + 3];
    s.black += p[k * 8 + 4];
    s.count += p[k * 8 + 5];
  }
  return s;
}

void DecodeBc1(uint32_t slot, const Meta& m, uint8_t* rgb) {
  const uint32_t* p =
      reinterpret_cast<const uint32_t*>(g.mapped + size_t(slot) * kSlotBytes);
  const uint32_t bx = m.w / 4, by = m.h / 4;
  for (uint32_t y = 0; y < by; ++y) {
    for (uint32_t x = 0; x < bx; ++x) {
      const uint32_t e = p[(y * bx + x) * 2], idx = p[(y * bx + x) * 2 + 1];
      const uint32_t c0 = e & 0xFFFF, c1 = e >> 16;
      int col[4][3];
      auto expand = [](uint32_t c, int* o) {
        const uint32_t r = (c >> 11) & 31, gg = (c >> 5) & 63, b = c & 31;
        o[0] = int((r << 3) | (r >> 2));
        o[1] = int((gg << 2) | (gg >> 4));
        o[2] = int((b << 3) | (b >> 2));
      };
      expand(c0, col[0]);
      expand(c1, col[1]);
      for (int k = 0; k < 3; ++k) {
        if (c0 > c1) {
          col[2][k] = (2 * col[0][k] + col[1][k]) / 3;
          col[3][k] = (col[0][k] + 2 * col[1][k]) / 3;
        } else {
          col[2][k] = (col[0][k] + col[1][k]) / 2;
          col[3][k] = 0;
        }
      }
      for (uint32_t i = 0; i < 16; ++i) {
        const int* c = col[(idx >> (2 * i)) & 3];
        uint8_t* o = rgb + (size_t(y * 4 + (i >> 2)) * m.w + x * 4 + (i & 3)) * 3;
        o[0] = uint8_t(c[0]);
        o[1] = uint8_t(c[1]);
        o[2] = uint8_t(c[2]);
      }
    }
  }
}

// The log's lines from guest frame |from_frame| on (at most the last 4 MiB).
void CopyLogTail(const std::string& path, uint32_t from_frame) {
  xe::FlushLog();
  int fd = open("/data/xps360/xps360.log", O_RDONLY);
  if (fd < 0) return;
  struct stat sb;
  if (fstat(fd, &sb) != 0) {
    close(fd);
    return;
  }
  const off_t size = sb.st_size;
  const off_t want = std::min<off_t>(size, 4 << 20);
  std::string text(size_t(want), '\0');
  const ssize_t got = pread(fd, text.data(), size_t(want), size - want);
  close(fd);
  if (got <= 0) return;
  text.resize(size_t(got));
  // First line whose "f:NNNNNNN" is at or after from_frame.
  size_t start = 0, pos = 0;
  while (pos < text.size()) {
    const size_t f = text.compare(pos + 1, 4, "> f:") == 0 ? pos + 5 : 0;
    if (f && f + 7 <= text.size()) {
      const uint32_t frame = uint32_t(std::strtoul(text.c_str() + f, nullptr, 10));
      if (frame >= from_frame) {
        start = pos;
        break;
      }
    }
    const size_t nl = text.find('\n', pos);
    if (nl == std::string::npos) break;
    pos = nl + 1;
  }
  if (FILE* out = std::fopen(path.c_str(), "wb")) {
    std::fwrite(text.data() + start, 1, text.size() - start, out);
    std::fclose(out);
  }
}

uint32_t CountBugFolders() {
  uint32_t n = 0;
  if (DIR* d = opendir("/data/xps360/bugs")) {
    while (dirent* e = readdir(d)) {
      if (e->d_name[0] != '.') ++n;
    }
    closedir(d);
  }
  return n;
}

// Saver thread: freezes the ring, writes it out, resumes.
void Save(const char* reason, const std::string& detail) {
  const uint64_t t0 = NowUs();
  Note("Saving bug clip...", 10000);
  g.frozen.store(true, std::memory_order_release);
  usleep(30000);  // a Record already past the check finishes its slot
  const uint64_t written = g.written.load(std::memory_order_acquire);
  if (!written) {
    g.frozen.store(false, std::memory_order_release);
    return;
  }
  const uint64_t first = written > g.slots ? written - g.slots : 0;
  const Meta& last = g.meta[(written - 1) % g.slots];
  for (int i = 0; i < 100 && g.completed.load(std::memory_order_acquire) <
                                 last.submission; ++i) {
    usleep(20000);
  }
  const uint64_t completed = g.completed.load(std::memory_order_acquire);
  char stamp[32] = "unknown-time";
  const time_t now = time(nullptr);
  struct tm tmv;
  if (localtime_r(&now, &tmv)) {
    std::strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", &tmv);
  }
  mkdir("/data/xps360/bugs", 0777);
  const std::string dir =
      fmt::format("/data/xps360/bugs/{}-{}", stamp, reason);
  mkdir(dir.c_str(), 0777);
  std::vector<uint8_t> rgb(size_t(kMaxW) * kMaxH * 3);
  std::string lines;
  uint32_t saved = 0, first_frame = 0, last_frame = 0;
  uint64_t t_first = 0, t_last = 0;
  for (uint64_t n = first; n < written; ++n) {
    const uint32_t slot = uint32_t(n % g.slots);
    const Meta m = g.meta[slot];
    if (m.submission > completed) break;
    Invalidate(slot);
    const Stats s = SumStats(slot, m);
    DecodeBc1(slot, m, rgb.data());
    const std::string name = fmt::format("f{:03}-{:07}.jpg", saved, m.frame);
    stbi_write_jpg((dir + "/" + name).c_str(), int(m.w), int(m.h), 3,
                   rgb.data(), 88);
    if (!saved) {
      first_frame = m.frame;
      t_first = m.t_us;
    }
    last_frame = m.frame;
    t_last = m.t_us;
    const double px = s.count ? 100.0 / double(s.count) : 0.0;
    lines += fmt::format(
        "{:03} {:07} {:8.1f} {:6.1f} {:5} {:4} {:4} {:3} {:3} {:3} {:4} "
        "{:6.2f} {:6.2f} {:5.1f} {:6.2f} {:6.2f}\n",
        saved, m.frame, double(m.t_us - (saved ? t_first : m.t_us)) / 1000.0,
        m.frame_us / 1000.0, m.draws, m.uber, m.incomplete, m.held,
        m.resolves, m.pipes, m.textures, s.magenta * px, s.green * px,
        s.count ? double(s.luma) / double(s.count) : 0.0, s.white * px,
        s.black * px);
    ++saved;
  }
  g.frozen.store(false, std::memory_order_release);
  const double span_s = double(t_last - t_first) / 1e6;
  if (FILE* mf = std::fopen((dir + "/meta.txt").c_str(), "wb")) {
    std::fprintf(
        mf,
        "XPS360 bug clip\nreason: %s\ndetail: %s\nsaved: %s (local time)\n"
        "frames: %u presented frames, oldest first, %.2f s, guest frames %u.."
        "%u\nsize: %ux%u (BC1 on the GPU -> JPEG), source %ux%u\n"
        "render path: %s\nring: %u slots\n"
        "resolution: %s\n"  // XPS360 8a
        "settings from files: %s\n%s"  // XPS360 7x
        "columns: idx guest_frame t_ms dt_ms draws uber_draws incomplete_draws "
        "held_frames_before resolves pipelines_compiled textures_loaded "
        "magenta%% green%% luma(0-255) white%% black%%\n",
        reason, detail.c_str(), stamp, saved, span_s, first_frame, last_frame,
        last.w, last.h, last.src_w, last.src_h,
        g.fsi ? "accuracy (FSI)" : "performance (host render targets)",
        g.slots,
        xps360_8a_resolution_note[0] ? xps360_8a_resolution_note
                                     : "1x (not set)",  // XPS360 8a
        xps360_settings_note[0] ? xps360_settings_note : "none (defaults)",
        cvars::shared_memory_zero_copy && !cvars::ps5_zc_fence_hold
            ? "WARNING: ps5_zc_fence_hold = false - the 7u zero-copy fence "
              "hold is OFF: vertex data the game rewrites after a fence can "
              "be drawn late (exploding / fog-coloured geometry)\n"
            : "");
    std::fputs(lines.c_str(), mf);
    std::fclose(mf);
  }
  // The log: ~10 s back from the newest frame.
  const double fps = span_s > 0.1 ? double(saved - 1) / span_s : 60.0;
  const uint32_t back = uint32_t(fps * 10.0 + 0.5);
  CopyLogTail(dir + "/log.txt", last_frame > back ? last_frame - back : 0);
  const uint64_t ms = (NowUs() - t0) / 1000;
  XELOGI("XPS360 6a bug clip: {} frames ({:.1f} s, guest frames {}..{}) saved "
         "to {} in {} ms ({}{}{})",
         saved, span_s, first_frame, last_frame, dir, ms, reason,
         detail.empty() ? "" : ": ", detail);
  Note(fmt::format("Bug clip saved: {}-{} ({} frames)", stamp, reason, saved),
       4000);
}

void SaverThread() {
  pthread_set_name_np(pthread_self(), "XPS360 Bug Saver");
  const int prio_rc = scePthreadSetprio(pthread_self(), 767);
  XELOGI("XPS360 6a bug saver: started (priority 767 rc {:x}); bug button = "
         "two fingers on the touchpad for 0.5 s",
         uint32_t(prio_rc));
  uint64_t checked = 0;
  double avg_share = -1.0;
  uint32_t gameplay_frames = 0;
  // XPS360 6j burst state: the recent level, the open burst.
  double burst_ref = -1.0, burst_peak = 0.0;
  uint32_t burst_frames = 0, colour_frames = 0;
  std::string burst_detail;
  int touch_polls = 0, file_polls = 0;
  bool touch_latched = false;
  const char* pending = nullptr;
  std::string pending_detail;
  uint64_t pending_due_us = 0, last_auto_us = 0, last_report_us = NowUs();
  uint32_t autos = 0, suppressed = 0;
  auto request_auto = [&](const char* why, const std::string& detail,
                          uint32_t draws) {
    const uint64_t now = NowUs();
    const char* skip = nullptr;
    if (pending) {
      skip = "a save is pending";
    } else if (draws < cvars::ps5_bugrec_auto_min_draws) {
      skip = "not gameplay";
    } else if (autos >= cvars::ps5_bugrec_auto_max) {
      skip = "launch limit";
    } else if (last_auto_us && now - last_auto_us < 60000000) {
      skip = "less than 60 s since the last";
    } else if (CountBugFolders() >= 30) {
      skip = "30 clips on the console";
    }
    if (skip) {
      if (++suppressed <= 20) {
        XELOGI("XPS360 6a bug clip: automatic save not made ({}): {} {}", skip,
               why, detail);
      }
      return;
    }
    ++autos;
    last_auto_us = now;
    pending = why;
    pending_detail = detail;
    pending_due_us = now + 1500000;  // 1.5 s after the event, then freeze
    XELOGI("XPS360 6a bug clip: automatic save in 1.5 s: {} {}", why, detail);
  };
  for (;;) {
    usleep(50000);
    if (!cvars::ps5_bugrec) continue;
    const uint64_t now = NowUs();
    // 1. The bug button: two fingers on the touchpad for 0.5 s.
    const uint8_t touches = xps360_pad_touches.load(std::memory_order_relaxed);
    static uint8_t touches_told = 0;
    if (touches && touches > touches_told) {  // once per finger count
      touches_told = touches;
      XELOGI("XPS360 6a bug saver: touchpad reports {} finger(s)", touches);
    }
    // XPS360 6b: or the touchpad CLICK held for 2 s (tpb: a quick click is the
    // game's Back button, a 0.5 s hold opens the Guide).
    // Not with Options held: Options + touchpad is "back home".
    const bool click =
        xps360_pad_touch_click.load(std::memory_order_relaxed) != 0 &&
        !(xps360_pad_buttons.load(std::memory_order_relaxed) & 0x0010);
    if (touches >= 2 || click) {
      if (++touch_polls >= (click ? 40 : 10) && !touch_latched) {
        touch_latched = true;
        pending = "button";
        pending_detail = click ? "touchpad click held 2 s"
                               : "two fingers on the touchpad";
        pending_due_us = now;
      }
    } else {
      touch_polls = 0;
      touch_latched = false;
    }
    // 2. The PC: /data/xps360/bug.now.
    if (++file_polls >= 10) {
      file_polls = 0;
      if (access("/data/xps360/bug.now", F_OK) == 0) {
        std::remove("/data/xps360/bug.now");
        pending = "file";
        pending_detail = "/data/xps360/bug.now";
        pending_due_us = now;
      }
    }
    // 3. New complete frames: statistics + the colour anomaly check.
    const uint64_t written = g.written.load(std::memory_order_acquire);
    const uint64_t completed = g.completed.load(std::memory_order_acquire);
    if (written > checked + g.slots) checked = written - g.slots;
    uint32_t newest_draws = 0;
    while (!g.frozen.load(std::memory_order_relaxed) && checked < written) {
      const uint32_t slot = uint32_t(checked % g.slots);
      const Meta m = g.meta[slot];
      if (m.submission > completed) break;
      Invalidate(slot);
      const Stats s = SumStats(slot, m);
      g.stats[slot] = s;
      newest_draws = m.draws;
      if (s.count && m.draws >= cvars::ps5_bugrec_auto_min_draws) {
        const double share = double(s.magenta + s.green) / double(s.count);
        if (avg_share >= 0.0 && gameplay_frames >= 120 &&
            cvars::ps5_bugrec_auto && share >= 0.02 &&
            share > avg_share * 4.0 + 0.01) {
          request_auto("colour",
                       fmt::format("frame {}: magenta {:.1f}% green {:.1f}% "
                                   "(recent {:.2f}%)",
                                   m.frame, 100.0 * s.magenta / s.count,
                                   100.0 * s.green / s.count,
                                   100.0 * avg_share),
                       m.draws);
        }
        avg_share = avg_share < 0.0 ? share : avg_share + (share - avg_share) / 32.0;
        ++gameplay_frames;
      }
      // XPS360 6j burst: a short magenta/green burst over the recent level
      // (any frame, loading too), saved once it is over.
      if (s.count && cvars::ps5_bugrec_auto_colour) {
        const double share = double(s.magenta + s.green) / double(s.count);
        if (burst_ref < 0.0) {
          burst_ref = share;
        }
        if (burst_frames) {
          ++burst_frames;
          if (share < burst_peak * 0.5 && share < burst_ref * 2.0 + 0.01) {
            request_auto("colour burst",
                         burst_detail + fmt::format(", {} frames",
                                                    burst_frames - 1),
                         std::max(m.draws, cvars::ps5_bugrec_auto_min_draws));
            burst_frames = 0;
          } else if (burst_frames > cvars::ps5_bugrec_burst_frames + 1) {
            burst_frames = 0;  // lasting: a new scene, not a glitch
            burst_ref = share;
          } else {
            burst_peak = std::max(burst_peak, share);
          }
        } else if (colour_frames >= 60 && share >= 0.03 &&
                   share > burst_ref * 4.0 + 0.02) {
          burst_frames = 1;
          burst_peak = share;
          burst_detail = fmt::format(
              "frame {}: magenta {:.1f}% green {:.1f}% (recent {:.2f}%), "
              "draws {}, skipped {}, uber {}",
              m.frame, 100.0 * s.magenta / s.count,
              100.0 * s.green / s.count, 100.0 * burst_ref, m.draws,
              m.incomplete, m.uber);
        }
        if (!burst_frames) {
          burst_ref += (share - burst_ref) / 16.0;
        }
        ++colour_frames;
      }
      ++checked;
    }
    // 4. The flash detector (GPU thread).
    if (g_auto_request.exchange(0, std::memory_order_acquire)) {
      const char* why = g_auto_reason.load(std::memory_order_relaxed);
      if (!newest_draws && written) {
        newest_draws = g.meta[(written - 1) % g.slots].draws;
      }
      request_auto(why ? why : "flash",
                   fmt::format("frame {}", g_auto_frame.load()), newest_draws);
    }
    if (pending && now >= pending_due_us) {
      const char* reason = pending;
      pending = nullptr;
      Save(reason, pending_detail);
    }
    if (now - last_report_us >= 60000000) {
      const double tpm =
          double(xe::Clock::QueryHostTickFrequency()) / 1000000.0;
      const uint64_t rec = g.recorded.exchange(0);
      const uint64_t ticks = g.record_ticks.exchange(0);
      XELOGI("XPS360 6a recorder: {} frames in 60 s, GPU-thread CPU {:.1f} us "
             "a frame, {} skipped while saving, recent magenta+green {:.2f}%",
             rec, rec ? double(ticks) / tpm / double(rec) : 0.0,
             g.skipped_frozen.exchange(0), 100.0 * std::max(avg_share, 0.0));
      last_report_us = now;
    }
  }
}

}  // namespace xps360_6a
}  // namespace vulkan
}  // namespace gpu
}  // namespace xe
