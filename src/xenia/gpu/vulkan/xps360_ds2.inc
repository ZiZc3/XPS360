/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 ds2 (2026-11-22): IssueDraw stage 2 (see xps360_ds2.h). Included    *
 * by vulkan_command_processor.cc. Everything OFF unless ps5_ds2_split.       *
 ******************************************************************************
 */

DEFINE_uint32(ps5_ds2_split, 0,  // XPS360 ds2 cvars
              "XPS360 ds2: UpdateBindings' descriptor work in a second stage "
              "fed through a lock-free ring. 0 = off (as before), 1 = through "
              "the ring but run at once on the GPU thread (check mode), 2 = "
              "on its own worker thread.",
              "XPS360");
DEFINE_bool(ps5_ds2_constants, false,
            "XPS360 ds2: stage 2 also does the constant-buffer uploads "
            "(system / float / bool+loop / fetch constants copied into the "
            "record, uploaded and tracked by stage 2). Needs ps5_ds2_split.",
            "XPS360");
DEFINE_bool(ps5_ds2_flatten, false,
            "XPS360 ds2: mode 1 only - stage 2's binds are written as normal "
            "bind commands (byte-identical command stream to the old path) "
            "instead of the replayed placeholder.",
            "XPS360");
DEFINE_bool(ps5_ds2_meter, false,
            "XPS360 ds2: 'XPS360 ds2:' line every 120 swaps (stage 1 / stage "
            "2 ms a frame, ring depth, drains and their reasons).",
            "XPS360");
DEFINE_uint32(ps5_ds2_spin_us, 200,
              "XPS360 ds2: the worker spins this long for new records before "
              "it sleeps.",
              "XPS360");
DEFINE_int32(ps5_ds2_cpu, -1,
             "XPS360 ds2: pin the worker to this CPU (-1 = not pinned).",
             "XPS360");
DECLARE_uint32(ps5_gpu_split);  // XPS360 3j (app_ps5)

namespace xe {
namespace gpu {
namespace vulkan {

#if XE_PLATFORM_PS5
namespace {
template <class T>
inline T Xps360Ds2H(uint64_t v) {
  return (T)(uintptr_t)v;
}
template <class T>
inline uint64_t Xps360Ds2U(T h) {
  return uint64_t((uintptr_t)h);
}
constexpr uint32_t kXps360Ds2MaxRecord = 32768;
constexpr size_t kXps360Ds2RingBytes = size_t(8) << 20;
}  // namespace

static_assert(xps360_ds2::kSetCount ==
                  uint32_t(SpirvShaderTranslator::kDescriptorSetCount),
              "ds2 set count");
static_assert(xps360_ds2::kCbCount ==
                  uint32_t(SpirvShaderTranslator::kConstantBufferCount),
              "ds2 constant buffer count");
static_assert(xps360_ds2::kSetConstants ==
                  uint32_t(SpirvShaderTranslator::kDescriptorSetConstants),
              "ds2 constants set");
static_assert(xps360_ds2::kSetTexturesVertex ==
                  uint32_t(SpirvShaderTranslator::kDescriptorSetTexturesVertex),
              "ds2 vertex set");
static_assert(xps360_ds2::kSetTexturesPixel ==
                  uint32_t(SpirvShaderTranslator::kDescriptorSetTexturesPixel),
              "ds2 pixel set");
static_assert(sizeof(VkDescriptorImageInfo) == sizeof(xps360_ds2::ImageInfo),
              "ds2 image info");
static_assert(offsetof(VkDescriptorImageInfo, imageView) ==
                  offsetof(xps360_ds2::ImageInfo, view),
              "ds2 image info view");
static_assert(sizeof(VkDescriptorBufferInfo) == sizeof(xps360_ds2::BufferInfo),
              "ds2 buffer info");
static_assert(sizeof(VkDescriptorSet) == sizeof(uint64_t), "ds2 handles");

// Stage 2's view of the command processor (xps360_ds2::Run's backend).
struct VulkanCommandProcessor::Xps360Ds2Backend {
  using Write = VkWriteDescriptorSet;
  VulkanCommandProcessor& cp;

  uint8_t* Request(uint64_t frame, uint32_t size, uint64_t& buffer,
                   uint64_t& offset) {
    VkBuffer b = VK_NULL_HANDLE;
    VkDeviceSize o = 0;
    uint8_t* m = cp.uniform_buffer_pool_->Request(frame, size,
                                                  cp.xps360_ds2_ub_align_, b, o);
    buffer = Xps360Ds2U(b);
    offset = uint64_t(o);
    return m;
  }
  // Edge's UpdateBindings step 5, constants set (same free list, allocator,
  // used list).
  uint64_t AllocConstantsSet(uint64_t frame) {
    VkDescriptorSet set;
    if (!cp.constants_transient_descriptors_free_.empty()) {
      set = cp.constants_transient_descriptors_free_.back();
      cp.constants_transient_descriptors_free_.pop_back();
    } else {
      VkDescriptorPoolSize count;
      count.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
      count.descriptorCount = SpirvShaderTranslator::kConstantBufferCount;
      set = cp.transient_descriptor_allocator_uniform_buffer_.Allocate(
          cp.descriptor_set_layout_constants_, &count, 1);
      if (set == VK_NULL_HANDLE) {
        return 0;
      }
    }
    cp.constants_transient_descriptors_used_.emplace_back(frame, set);
    return Xps360Ds2U(set);
  }
  uint32_t WriteConstantsSet(uint64_t set, const xps360_ds2::BufferInfo* cb,
                             Write* w) {
    for (uint32_t i = 0; i < SpirvShaderTranslator::kConstantBufferCount;
         ++i) {
      Write& write = w[i];
      write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      write.pNext = nullptr;
      write.dstSet = Xps360Ds2H<VkDescriptorSet>(set);
      write.dstBinding = i;
      write.dstArrayElement = 0;
      write.descriptorCount = 1;
      write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
      write.pImageInfo = nullptr;
      write.pBufferInfo = reinterpret_cast<const VkDescriptorBufferInfo*>(cb + i);
      write.pTexelBufferView = nullptr;
    }
    return SpirvShaderTranslator::kConstantBufferCount;
  }
  uint32_t WriteTexSet(bool vertex, uint32_t tc, uint32_t sc, uint64_t layout,
                       const xps360_ds2::ImageInfo* t,
                       const xps360_ds2::ImageInfo* s, Write* w,
                       uint64_t& set) {
    const uint32_t n = cp.WriteTransientTextureBindings(
        vertex, tc, sc, Xps360Ds2H<VkDescriptorSetLayout>(layout),
        reinterpret_cast<const VkDescriptorImageInfo*>(t),
        reinterpret_cast<const VkDescriptorImageInfo*>(s), w);
    set = n ? Xps360Ds2U(w[0].dstSet) : 0;
    return n;
  }
  uint64_t ReuseFind(uint32_t tc, uint32_t sc, const xps360_ds2::ImageInfo* t,
                     const xps360_ds2::ImageInfo* s, uint64_t& hash,
                     bool vertex) {
    const uint64_t found = Xps360Ds2U(cp.Xps360SetReuseFind(
        tc, sc, reinterpret_cast<const VkDescriptorImageInfo*>(t),
        reinterpret_cast<const VkDescriptorImageInfo*>(s), hash, vertex));
    if (found && cp.xps360_ds2_meter_on_) {
      cp.xps360_ds2_meter_.s2_reuse.fetch_add(1, std::memory_order_relaxed);
    }
    return found;
  }
  void ReuseStore(uint32_t tc, uint32_t sc, const xps360_ds2::ImageInfo* t,
                  const xps360_ds2::ImageInfo* s, uint64_t hash, uint64_t set,
                  bool vertex) {
    cp.Xps360SetReuseStore(tc, sc,
                           reinterpret_cast<const VkDescriptorImageInfo*>(t),
                           reinterpret_cast<const VkDescriptorImageInfo*>(s),
                           hash, Xps360Ds2H<VkDescriptorSet>(set), vertex);
  }
  void Update(const Write* w, uint32_t n, uint32_t bits) {
    const ui::vulkan::VulkanDevice* const vulkan_device = cp.GetVulkanDevice();
    vulkan_device->functions().vkUpdateDescriptorSets(vulkan_device->device(),
                                                      n, w, 0, nullptr);
    // Edge's counters (only this stage adds to them while the split is on).
    if (bits & (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetConstants)) {
      xps360_stats::Add(xps360_stats::desc_const_writes, 1);
    }
    if (bits &
        (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesVertex)) {
      xps360_stats::Add(xps360_stats::desc_tex_vertex_writes, 1);
    }
    if (bits &
        (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel)) {
      xps360_stats::Add(xps360_stats::desc_tex_pixel_writes, 1);
    }
    if (cp.xps360_ds2_meter_on_) {
      cp.xps360_ds2_meter_.s2_writes.fetch_add(__builtin_popcount(bits),
                                               std::memory_order_relaxed);
    }
  }
  void OnBind() { xps360_stats::Add(xps360_stats::desc_binds, 1); }
  void OnFail() { cp.xps360_ds2_failed_.store(true, std::memory_order_release); }
};

void VulkanCommandProcessor::Xps360Ds2Init() {
  xps360_ds2_mode_ = std::min(cvars::ps5_ds2_split, UINT32_C(2));
  if (xps360_ds2_mode_ && cvars::ps5_gpu_split) {
    XELOGW("XPS360 ds2: off - ps5_gpu_split {} replays draws on its own thread",
           cvars::ps5_gpu_split);
    xps360_ds2_mode_ = 0;
  }
  xps360_ds2_own_constants_ = xps360_ds2_mode_ && cvars::ps5_ds2_constants;
  xps360_ds2_flatten_ = xps360_ds2_mode_ == 1 && cvars::ps5_ds2_flatten;
  xps360_ds2_meter_on_ = xps360_ds2_mode_ && cvars::ps5_ds2_meter;
  xps360_ds2_spin_ticks_ = xe::Clock::host_tick_frequency_platform() / 1000000 *
                           cvars::ps5_ds2_spin_us;
  xps360_ds2_ub_align_ = size_t(
      GetVulkanDevice()->properties().minUniformBufferOffsetAlignment);
  xps360_ds2_s2_ = xps360_ds2::S2State{};
  xps360_ds2_produced_ = 0;
  xps360_ds2_failed_.store(false, std::memory_order_relaxed);
  xps360_ds2_chunks_.clear();
  xps360_ds2_free_chunks_.clear();
  xps360_ds2_ring_.reset();
  if (xps360_ds2_mode_) {
    xps360_ds2_ring_ = std::make_unique<xps360_ds2::Ring>();
    if (!xps360_ds2_ring_->Init(kXps360Ds2RingBytes)) {
      XELOGE("XPS360 ds2: ring allocation failed - off");
      xps360_ds2_ring_.reset();
      xps360_ds2_mode_ = 0;
      xps360_ds2_own_constants_ = xps360_ds2_flatten_ = false;
      xps360_ds2_meter_on_ = false;
    }
  }
  XELOGI(
      "XPS360 ds2: two-stage draws {} (ps5_ds2_split {}: {}), constant uploads "
      "in stage 2 {} (ps5_ds2_constants), flatten {}, meter {}",
      xps360_ds2_mode_ ? "ON" : "off", xps360_ds2_mode_,
      xps360_ds2_mode_ == 2   ? "worker thread"
      : xps360_ds2_mode_ == 1 ? "through the ring, run at once"
                              : "old path",
      xps360_ds2_own_constants_ ? "on" : "off",
      xps360_ds2_flatten_ ? "on" : "off", xps360_ds2_meter_on_ ? "on" : "off");
}

void VulkanCommandProcessor::Xps360Ds2Recover() {
  // Stage 2 could not allocate (descriptor / uniform memory): everything it
  // was meant to hold is rewritten from scratch by this draw.
  Xps360Ds2Sync(xps360_ds2::kReasonFail);
  xps360_ds2_failed_.store(false, std::memory_order_relaxed);
  current_constant_buffers_up_to_date_ = 0;
  current_graphics_descriptor_set_values_up_to_date_ &=
      UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram;
  current_graphics_descriptor_sets_bound_up_to_date_ = 0;
  xps360_ds2_s2_.constants_valid = false;  // stage 2 idle after the sync
  ++xps360_ds2_meter_.fails_seen;
}

void VulkanCommandProcessor::Xps360Ds2Begin() {
  if (xps360_ds2_failed_.load(std::memory_order_acquire)) {
    Xps360Ds2Recover();
  }
  if (xps360_ds2_mode_ == 2 && !xps360_ds2_thread_.joinable()) {
    xps360_ds2_thread_ = std::thread([this] { Xps360Ds2ThreadMain(); });
  }
  xps360_ds2_t0_ = xps360_ds2_meter_on_ ? xps360_ds2::Ring::Now() : 0;
  xps360_ds2_base_ = xps360_ds2_ring_->Reserve(
      kXps360Ds2MaxRecord, xps360_ds2_meter_.full_waits,
      xps360_ds2_meter_.full_wait_ticks);
  std::memset(xps360_ds2_base_, 0, sizeof(xps360_ds2::Record));
  xps360_ds2_used_ = uint32_t(sizeof(xps360_ds2::Record));
  xps360_ds2_last_payload_ = nullptr;
}

uint8_t* VulkanCommandProcessor::Xps360Ds2Payload(uint32_t index,
                                                 uint32_t request_size,
                                                 uint32_t data_size) {
  auto* p = reinterpret_cast<xps360_ds2::Payload*>(xps360_ds2_base_ +
                                                   xps360_ds2_used_);
  p->index = uint16_t(index);
  p->tag = xps360_ds2::kTagNone;
  p->request_size = request_size;
  p->data_size = data_size;
  p->pad = 0;
  xps360_ds2_used_ += uint32_t(sizeof(xps360_ds2::Payload)) +
                      xps360_ds2::Align16(data_size);
  ++reinterpret_cast<xps360_ds2::Record*>(xps360_ds2_base_)->payload_count;
  xps360_ds2_last_payload_ = p;
  return reinterpret_cast<uint8_t*>(p + 1);
}

uint32_t VulkanCommandProcessor::Xps360Ds2DataSize(uint32_t index,
                                                  uint32_t size,
                                                  bool interpreter) const {
  // The bytes UpdateBindings copies (the used float constants, packed).
  const uint64_t* maps = nullptr;
  if (index == SpirvShaderTranslator::kConstantBufferFloatVertex) {
    if (interpreter) return size;
    maps = current_float_constant_map_vertex_;
  } else if (index == SpirvShaderTranslator::kConstantBufferFloatPixel) {
    maps = current_float_constant_map_pixel_;
  } else {
    return size;
  }
  uint32_t n = 0;
  for (uint32_t i = 0; i < 4; ++i) n += uint32_t(__builtin_popcountll(maps[i]));
  return std::min(size, n * 16u);
}

xps360_ds2::Out* VulkanCommandProcessor::Xps360Ds2AllocOut() {
  const uint64_t submission = GetCurrentSubmission();
  if (xps360_ds2_chunks_.empty() ||
      xps360_ds2_chunks_.back()->submission != submission ||
      xps360_ds2_chunks_.back()->used >= xps360_ds2::OutChunk::kItems) {
    std::unique_ptr<xps360_ds2::OutChunk> chunk;
    if (!xps360_ds2_free_chunks_.empty()) {
      chunk = std::move(xps360_ds2_free_chunks_.back());
      xps360_ds2_free_chunks_.pop_back();
    } else {
      chunk = std::make_unique<xps360_ds2::OutChunk>();
    }
    chunk->submission = submission;
    chunk->used = 0;
    xps360_ds2_chunks_.push_back(std::move(chunk));
  }
  xps360_ds2::OutChunk& c = *xps360_ds2_chunks_.back();
  return &c.items[c.used++];
}

void VulkanCommandProcessor::Xps360Ds2Reclaim() {
  // Outs of completed submissions were replayed long ago.
  const uint64_t completed = GetCompletedSubmission();
  while (!xps360_ds2_chunks_.empty() &&
         xps360_ds2_chunks_.front()->submission <= completed) {
    xps360_ds2_free_chunks_.push_back(std::move(xps360_ds2_chunks_.front()));
    xps360_ds2_chunks_.pop_front();
  }
}

bool VulkanCommandProcessor::Xps360Ds2Finish(
    const VulkanShader* vertex_shader, const VulkanShader* pixel_shader,
    bool write_vertex, bool write_pixel, uint32_t tc_v, uint32_t sc_v,
    uint32_t tc_p, uint32_t sc_p, bool offsets_changed) {
  auto& r = *reinterpret_cast<xps360_ds2::Record*>(xps360_ds2_base_);
  xps360_ds2::Meter& m = xps360_ds2_meter_;
  r.payload_bytes = xps360_ds2_used_ - uint32_t(sizeof(xps360_ds2::Record));
  uint32_t needed =
      (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetCount) - 1;
  if (!tc_v && !sc_v) {
    needed &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesVertex);
  }
  if (!tc_p && !sc_p) {
    needed &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel);
  }
  xps360_ds2::S1Bits st{current_graphics_descriptor_set_values_up_to_date_,
                        current_graphics_descriptor_sets_bound_up_to_date_,
                        xps360_ds2_produced_};
  xps360_ds2::S1In in;
  in.write_vertex = write_vertex;
  in.write_pixel = write_pixel;
  in.own_constants = xps360_ds2_own_constants_;
  in.offsets_changed = offsets_changed;
  in.reuse_vertex =
      cvars::ps5_pdc_vs_set_reuse && cvars::ps5_texture_set_reuse;
  in.reuse_pixel = cvars::ps5_texture_set_reuse;
  in.needed = needed;
  uint32_t flags, bind_mask, produced_mask;
  xps360_ds2::Stage1Decide(st, in, flags, bind_mask, produced_mask);
  current_graphics_descriptor_set_values_up_to_date_ = st.values;
  current_graphics_descriptor_sets_bound_up_to_date_ = st.bound;
  xps360_ds2_produced_ = st.produced;
  if (write_vertex) {
    // Remember what the set is written for (Edge's step 5, reuse or write).
    current_textures_vertex_shader_ = vertex_shader;
    current_written_samplers_vertex_ = current_samplers_vertex_;
  }
  if (write_pixel) {
    current_textures_pixel_shader_ = pixel_shader;
    current_written_samplers_pixel_ = current_samplers_pixel_;
  }
  constexpr uint32_t kWrites = xps360_ds2::kFlagWriteConstants |
                               xps360_ds2::kFlagWriteVertex |
                               xps360_ds2::kFlagWritePixel;
  if (!bind_mask && !(flags & kWrites) && !r.payload_count) {
    // Nothing to write or bind (Edge's steps 5-6 would record nothing).
    if (xps360_ds2_meter_on_) {
      ++m.empty;
      m.s1_ticks += xps360_ds2::Ring::Now() - xps360_ds2_t0_;
    }
    return true;
  }
  r.kind = xps360_ds2::kKindDraw;
  r.flags = flags;
  r.bind_mask = bind_mask;
  r.produced_mask = produced_mask;
  r.tex_v = uint16_t(tc_v);
  r.samp_v = uint16_t(sc_v);
  r.tex_p = uint16_t(tc_p);
  r.samp_p = uint16_t(sc_p);
  r.frame = frame_current_;
  if (current_guest_graphics_pipeline_layout_) {
    r.pipeline_layout = Xps360Ds2U(
        current_guest_graphics_pipeline_layout_->GetPipelineLayout());
    r.layout_v = Xps360Ds2U(current_guest_graphics_pipeline_layout_
                                ->descriptor_set_layout_textures_vertex_ref());
    r.layout_p = Xps360Ds2U(current_guest_graphics_pipeline_layout_
                                ->descriptor_set_layout_textures_pixel_ref());
  }
  for (uint32_t i = 0; i < xps360_ds2::kSetCount; ++i) {
    r.sets[i] = Xps360Ds2U(current_graphics_descriptor_sets_[i]);
  }
  if (!xps360_ds2_own_constants_) {
    std::memcpy(r.dyn, current_constant_buffer_dynamic_offsets_,
                sizeof(r.dyn));
  }
  const uint32_t info_count = xps360_ds2::InfoCount(r);
  const uint32_t extra =
      ((flags & xps360_ds2::kFlagCbInfos)
           ? uint32_t(sizeof(xps360_ds2::BufferInfo)) * xps360_ds2::kCbCount
           : 0) +
      info_count * uint32_t(sizeof(xps360_ds2::ImageInfo));
  if (info_count != descriptor_write_image_info_.size() ||
      xps360_ds2_used_ + extra > kXps360Ds2MaxRecord) {
    if (!xps360_ds2_logged_overflow_) {
      xps360_ds2_logged_overflow_ = true;
      XELOGE("XPS360 ds2: record does not fit ({} + {} bytes, {} image infos "
             "of {}) - draw skipped, state reset",
             xps360_ds2_used_, extra, info_count,
             descriptor_write_image_info_.size());
    }
    xps360_ds2_failed_.store(true, std::memory_order_release);
    return false;
  }
  uint8_t* w = xps360_ds2_base_ + xps360_ds2_used_;
  if (flags & xps360_ds2::kFlagCbInfos) {
    std::memcpy(w, current_constant_buffer_infos_,
                sizeof(xps360_ds2::BufferInfo) * xps360_ds2::kCbCount);
    w += sizeof(xps360_ds2::BufferInfo) * xps360_ds2::kCbCount;
  }
  if (info_count) {
    std::memcpy(w, descriptor_write_image_info_.data(),
                sizeof(xps360_ds2::ImageInfo) * info_count);
    w += sizeof(xps360_ds2::ImageInfo) * info_count;
  }
  const uint32_t size =
      xps360_ds2::AlignRec(uint32_t(w - xps360_ds2_base_));
  r.size = size;
  r.out = xps360_ds2_flatten_ ? &xps360_ds2_flat_out_ : Xps360Ds2AllocOut();
  xps360_ds2::Out* const out = r.out;
  if (!xps360_ds2_flatten_) {
    deferred_command_buffer_.CmdXps360Ds2(out);  // replayed at this place
  }
  xps360_ds2_ring_->Commit(size);
  if (xps360_ds2_meter_on_) {
    ++m.records;
    m.bytes += size;
    m.payloads += r.payload_count;
    const uint64_t depth =
        xps360_ds2_ring_->committed() - xps360_ds2_ring_->done();
    m.depth_sum += depth;
    m.depth_max = std::max(m.depth_max, depth);
  }
  bool ok = true;
  if (xps360_ds2_mode_ == 1) {
    // Check mode: the record is read back from the ring and run at once.
    xps360_ds2_ring_->ConsumeAvailable(
        [this](const xps360_ds2::Record& rec) { Xps360Ds2RunRecord(rec); });
    if (xps360_ds2_flatten_) {
      if (out->fail) {
        ok = false;  // as Edge: the draw is dropped
      } else {
        for (uint32_t i = 0; i < out->bind_count; ++i) {
          const xps360_ds2::Bind& b = out->binds[i];
          deferred_command_buffer_.CmdVkBindDescriptorSets(
              VK_PIPELINE_BIND_POINT_GRAPHICS,
              Xps360Ds2H<VkPipelineLayout>(b.layout), b.first, b.count,
              reinterpret_cast<const VkDescriptorSet*>(b.sets), b.dyn_count,
              b.dyn_count ? b.dyn : nullptr);
        }
      }
    }
  }
  if (xps360_ds2_meter_on_) {
    m.s1_ticks += xps360_ds2::Ring::Now() - xps360_ds2_t0_;
  }
  return ok;
}

void VulkanCommandProcessor::Xps360Ds2RunRecord(const xps360_ds2::Record& r) {
  const uint64_t t0 = xps360_ds2_meter_on_ ? xps360_ds2::Ring::Now() : 0;
  Xps360Ds2Backend backend{*this};
  xps360_ds2::Run(backend, xps360_ds2_s2_, r);
  if (t0) {
    xps360_ds2_meter_.s2_ticks.fetch_add(xps360_ds2::Ring::Now() - t0,
                                         std::memory_order_relaxed);
    xps360_ds2_meter_.s2_records.fetch_add(1, std::memory_order_relaxed);
  }
}

void VulkanCommandProcessor::Xps360Ds2ThreadMain() {
  xe::threading::set_name("GPU Bindings");
  if (cvars::ps5_ds2_cpu >= 0 && cvars::ps5_ds2_cpu < 16) {
    scePthreadSetaffinity(pthread_self(), uint64_t(1) << cvars::ps5_ds2_cpu);
  }
  xps360_ds2::Ring& ring = *xps360_ds2_ring_;
  while (ring.WaitForWork(xps360_ds2_spin_ticks_)) {
    ring.ConsumeAvailable(
        [this](const xps360_ds2::Record& rec) { Xps360Ds2RunRecord(rec); });
  }
}

void VulkanCommandProcessor::Xps360Ds2Sync(uint32_t reason) {
  if (!xps360_ds2_mode_) {
    return;
  }
  xps360_ds2::Meter& m = xps360_ds2_meter_;
  ++m.drains[reason];
  if (!xps360_ds2_ring_->Idle()) {
    ++m.drains_pending[reason];
    const uint64_t t0 = xps360_ds2::Ring::Now();
    xps360_ds2_ring_->Drain();
    m.drain_ticks[reason] += xps360_ds2::Ring::Now() - t0;
  }
  // Stage 2 is idle: its handles become stage 1's again.
  uint32_t produced = xps360_ds2_produced_;
  while (produced) {
    const uint32_t i = uint32_t(__builtin_ctz(produced));
    produced &= produced - 1;
    current_graphics_descriptor_sets_[i] =
        Xps360Ds2H<VkDescriptorSet>(xps360_ds2_s2_.latest[i]);
  }
  xps360_ds2_produced_ = 0;
}

void VulkanCommandProcessor::Xps360Ds2Stop() {
  if (!xps360_ds2_mode_ || !xps360_ds2_ring_) {
    return;
  }
  Xps360Ds2Sync(xps360_ds2::kReasonShutdown);
  if (xps360_ds2_thread_.joinable()) {
    xps360_ds2_ring_->Stop();
    xps360_ds2_thread_.join();
  }
  // Later syncs (texture destruction during shutdown) have nothing to do.
  xps360_ds2_mode_ = 0;
}

void VulkanCommandProcessor::Xps360Ds2OnSwap() {
  if (!xps360_ds2_meter_on_) {
    return;
  }
  xps360_ds2::Meter& m = xps360_ds2_meter_;
  if (++m.swaps < 120) {
    return;
  }
  const double f = double(m.swaps);
  const double tpm = double(xe::Clock::host_tick_frequency_platform()) / 1000.0;
  const uint64_t s2_ticks = m.s2_ticks.exchange(0, std::memory_order_relaxed);
  const uint64_t s2_records =
      m.s2_records.exchange(0, std::memory_order_relaxed);
  const uint64_t s2_writes = m.s2_writes.exchange(0, std::memory_order_relaxed);
  const uint64_t s2_reuse = m.s2_reuse.exchange(0, std::memory_order_relaxed);
  std::string drains;
  for (uint32_t i = 0; i < xps360_ds2::kReasonCount; ++i) {
    if (!m.drains[i]) continue;
    drains += fmt::format(" {} {:.2f}/f ({:.2f} waited, {:.3f} ms/f)",
                          xps360_ds2::kReasonNames[i], m.drains[i] / f,
                          m.drains_pending[i] / f, m.drain_ticks[i] / tpm / f);
  }
  XELOGI(
      "XPS360 ds2: per frame over {} swaps | mode {} ({}), constants in stage "
      "2 {} | stage 1 UpdateBindings {:.2f} ms ({:.0f} records, {:.0f} "
      "empty, {:.0f} payloads, {:.0f} KB) | stage 2 busy {:.2f} ms ({:.0f} "
      "records, {:.0f} set writes, {:.0f} reuse hits) | ring depth avg "
      "{:.1f} max {}, full waits {:.2f}/f {:.3f} ms/f, worker sleeps {} | "
      "drains:{} | stage 2 failures {}",
      m.swaps, xps360_ds2_mode_,
      xps360_ds2_mode_ == 2 ? "worker" : (xps360_ds2_flatten_ ? "inline flat"
                                                               : "inline"),
      xps360_ds2_own_constants_ ? "on" : "off", m.s1_ticks / tpm / f,
      m.records / f, m.empty / f, m.payloads / f, m.bytes / 1024.0 / f,
      s2_ticks / tpm / f, s2_records / f, s2_writes / f, s2_reuse / f,
      m.records ? double(m.depth_sum) / double(m.records) : 0.0, m.depth_max,
      m.full_waits / f, m.full_wait_ticks / tpm / f,
      xps360_ds2_ring_->sleeps(), drains.empty() ? " none" : drains,
      m.fails_seen);
  const uint64_t fails = m.fails_seen;
  m.s1_ticks = m.records = m.bytes = m.empty = m.payloads = 0;
  m.depth_sum = m.depth_max = 0;
  for (uint32_t i = 0; i < xps360_ds2::kReasonCount; ++i) {
    m.drains[i] = m.drains_pending[i] = m.drain_ticks[i] = 0;
  }
  m.full_waits = m.full_wait_ticks = 0;
  m.fails_seen = fails;
  m.swaps = 0;
}
#endif  // XE_PLATFORM_PS5

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe
