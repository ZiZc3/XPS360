/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_VULKAN_VULKAN_COMMAND_PROCESSOR_H_
#define XENIA_GPU_VULKAN_VULKAN_COMMAND_PROCESSOR_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "xenia/base/assert.h"
#include "xenia/base/hash.h"
#include "xenia/base/logging.h"
#include "xenia/base/memory.h"
#include "xenia/gpu/command_processor.h"
#include "xenia/gpu/draw_util.h"
#include "xenia/gpu/gpu_flags.h"
#include "xenia/gpu/registers.h"
#include "xenia/gpu/spirv_shader_translator.h"
#include "xenia/gpu/vulkan/deferred_command_buffer.h"
#include <atomic>  // XPS360 2j
#include <condition_variable>
#include <mutex>
#include <thread>
#include <chrono>  // XPS360 6h include
#include "xenia/gpu/vulkan/vulkan_graphics_system.h"
#include "xenia/gpu/vulkan/vulkan_pipeline_cache.h"
#include "xenia/gpu/vulkan/vulkan_primitive_processor.h"
#include "xenia/gpu/vulkan/vulkan_query_pool.h"
#include "xenia/gpu/vulkan/vulkan_render_target_cache.h"
#include "xenia/gpu/vulkan/vulkan_shader.h"
#include "xenia/gpu/vulkan/vulkan_shared_memory.h"
#include "xenia/gpu/vulkan/vulkan_texture_cache.h"
#include "xenia/gpu/vulkan/xps360_uber_tfetch_table.h"  // XPS360 5t include
#include "xenia/gpu/vulkan/xps360_ds2.h"  // XPS360 ds2 include
#include "xenia/gpu/xps360_ds3.h"  // XPS360 ds3 include
#include "xenia/gpu/xenos.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/ui/vulkan/linked_type_descriptor_set_allocator.h"
#include "xenia/ui/vulkan/vulkan_descriptor_pool_chain.h"
#include "xenia/ui/vulkan/vulkan_gpu_completion_timeline.h"
#include "xenia/ui/vulkan/vulkan_presenter.h"
#include "xenia/ui/vulkan/vulkan_provider.h"
#include "xenia/ui/vulkan/vulkan_upload_buffer_pool.h"
#include "xenia/ui/vulkan/vulkan_util.h"

namespace xe {
namespace gpu {
namespace vulkan {

class VulkanCommandProcessor final : public CommandProcessor {
 protected:
#define OVERRIDING_BASE_CMDPROCESSOR
#include "../pm4_command_processor_declare.h"
#undef OVERRIDING_BASE_CMDPROCESSOR
 public:
  // Single-descriptor layouts for use within a single frame.
  enum class SingleTransientDescriptorLayout {
    kStorageBuffer,
    // Scratch buffer plus the destination image of a texture load, for the
    // compute blit that replaces vkCmdCopyBufferToImage.
    kStorageBufferAndStorageImage,
    kCount,
  };

  class ScratchBufferAcquisition {
   public:
    explicit ScratchBufferAcquisition() = default;
    explicit ScratchBufferAcquisition(VulkanCommandProcessor& command_processor,
                                      VkBuffer buffer,
                                      VkPipelineStageFlags stage_mask,
                                      VkAccessFlags access_mask)
        : command_processor_(&command_processor),
          buffer_(buffer),
          stage_mask_(stage_mask),
          access_mask_(access_mask) {}

    ScratchBufferAcquisition(const ScratchBufferAcquisition& acquisition) =
        delete;
    ScratchBufferAcquisition& operator=(
        const ScratchBufferAcquisition& acquisition) = delete;

    ScratchBufferAcquisition(ScratchBufferAcquisition&& acquisition) {
      command_processor_ = acquisition.command_processor_;
      buffer_ = acquisition.buffer_;
      stage_mask_ = acquisition.stage_mask_;
      access_mask_ = acquisition.access_mask_;
      acquisition.command_processor_ = nullptr;
      acquisition.buffer_ = VK_NULL_HANDLE;
      acquisition.stage_mask_ = 0;
      acquisition.access_mask_ = 0;
    }
    ScratchBufferAcquisition& operator=(
        ScratchBufferAcquisition&& acquisition) {
      if (this == &acquisition) {
        return *this;
      }
      command_processor_ = acquisition.command_processor_;
      buffer_ = acquisition.buffer_;
      stage_mask_ = acquisition.stage_mask_;
      access_mask_ = acquisition.access_mask_;
      acquisition.command_processor_ = nullptr;
      acquisition.buffer_ = VK_NULL_HANDLE;
      acquisition.stage_mask_ = 0;
      acquisition.access_mask_ = 0;
      return *this;
    }

    ~ScratchBufferAcquisition() {
      if (buffer_ != VK_NULL_HANDLE) {
        assert_true(command_processor_->scratch_buffer_used_);
        assert_true(command_processor_->scratch_buffer_ == buffer_);
        command_processor_->scratch_buffer_last_stage_mask_ = stage_mask_;
        command_processor_->scratch_buffer_last_access_mask_ = access_mask_;
        command_processor_->scratch_buffer_last_usage_submission_ =
            command_processor_->GetCurrentSubmission();
        command_processor_->scratch_buffer_used_ = false;
      }
    }

    // VK_NULL_HANDLE if failed to acquire or if moved.
    VkBuffer buffer() const { return buffer_; }

    VkPipelineStageFlags GetStageMask() const { return stage_mask_; }
    VkPipelineStageFlags SetStageMask(VkPipelineStageFlags new_stage_mask) {
      VkPipelineStageFlags old_stage_mask = stage_mask_;
      stage_mask_ = new_stage_mask;
      return old_stage_mask;
    }
    VkAccessFlags GetAccessMask() const { return access_mask_; }
    VkAccessFlags SetAccessMask(VkAccessFlags new_access_mask) {
      VkAccessFlags old_access_mask = access_mask_;
      access_mask_ = new_access_mask;
      return old_access_mask;
    }

   private:
    VulkanCommandProcessor* command_processor_ = nullptr;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkPipelineStageFlags stage_mask_ = 0;
    VkAccessFlags access_mask_ = 0;
  };

  VulkanCommandProcessor(VulkanGraphicsSystem* graphics_system,
                         kernel::KernelState* kernel_state);
  ~VulkanCommandProcessor();

  void ClearCaches() override;
  void InvalidateGpuMemory() override;
  void ClearReadbackBuffers() override;

  void TracePlaybackWroteMemory(uint32_t base_ptr, uint32_t length) override;

  void InitializeShaderStorage(
      const std::filesystem::path& cache_root, uint32_t title_id, bool blocking,
      std::function<void()> completion_callback = nullptr) override;

  void RestoreEdramSnapshot(const void* snapshot) override;

  void PollCompletedSubmission() override;

  ui::vulkan::VulkanDevice* GetVulkanDevice() const {
    return static_cast<const ui::vulkan::VulkanProvider*>(
               graphics_system_->provider())
        ->vulkan_device();
  }

#if XE_PLATFORM_PS5
  // XPS360 3m: small resolves staged, then copied into guest RAM complete.
  // Wants: whether a resolve of this length should be staged (keeps it off the
  // direct resolve path). Stage: reserve ring space for the copy shader's
  // destination (false = write guest RAM as usual). Commit: after the
  // dispatch and 3d; textures_current = 3d copied it into its texture(s).
  bool Xps360ArWants(uint32_t extent_length) const;
  // XPS360 7g: rect_bytes = bytes the copy shader writes (UINT32_MAX =
  // unknown, treated as covering the extent).
  bool Xps360ArStage(uint32_t dest_base, uint32_t extent_start,
                     uint32_t extent_length, VkBuffer& buffer_out,
                     uint32_t& offset_out, uint32_t& range_out,
                     uint32_t rect_bytes = UINT32_MAX);
  uint64_t xps360_7g_prefills_ = 0, xps360_7g_prefill_bytes_ = 0;
  uint64_t xps360_7g_line_ticks_ = 0;
  uint64_t xps360_7g_uber_seen_ = 0, xps360_7g_skips_seen_ = 0;
  uint64_t xps360_7g_standin_logged_ = 0, xps360_7g_once_logged_ = 0;
  // XPS360 7p: resolve destination page -> draw target resolved
  // (direct-mapped), learned render-to-texture targets (open addressing).
  struct Xps360RttDest {
    uint32_t page = 0;
    uint32_t target = 0;
    uint64_t frame = 0;
  } xps360_7p_dest_[1024];
  uint32_t xps360_7p_targets_[128] = {};
  uint32_t xps360_7p_target_count_ = 0;
  uint64_t xps360_7p_draws_ = 0, xps360_7p_waits_ = 0, xps360_7p_logged_ = 0;
  uint64_t xps360_7p_line_frame_ = 0;
  void Xps360RttNoteResolve(uint32_t address, uint32_t length);
  void Xps360RttNoteTextures(uint32_t used_texture_mask);
  bool Xps360RttIsTarget(uint32_t target) const;
  bool Xps360RttDrawTarget(uint32_t normalized_color_mask, bool depth_used);
  // XPS360 7g once: last frame each destination was resolved (direct-mapped).
  struct Xps360OnceSlot {
    uint32_t address = 0;
    uint64_t frame = 0;
  } xps360_7g_once_[512];
  void Xps360ArCommit(bool dispatched, bool textures_current);
  // XPS360 6t load: a texture load of these ranges, recorded now (3m copies
  // still pending over them fire the texture watches once they land).
  void Xps360ArNoteLoad(uint32_t base, uint32_t base_size, uint32_t mips,
                        uint32_t mips_size);
#endif

  // Returns the deferred drawing command list for the currently open
  // submission.
  DeferredCommandBuffer& deferred_command_buffer() {
    assert_true(submission_open_);
    return deferred_command_buffer_;
  }

  bool submission_open() const { return submission_open_; }
  uint64_t GetCurrentSubmission() const {
    return completion_timeline_.GetUpcomingSubmission();
  }
  uint64_t GetCompletedSubmission() const override {
    return completion_timeline_.GetCompletedSubmissionFromLastUpdate();
  }

  // Sparse binds are:
  // - In a single submission, all submitted in one vkQueueBindSparse.
  // - Sent to the queue without waiting for a semaphore.
  // Thus, multiple sparse binds between the completed and the current
  // submission, and within one submission, must not touch any overlapping
  // memory regions.
  void SparseBindBuffer(VkBuffer buffer, uint32_t bind_count,
                        const VkSparseMemoryBind* binds,
                        VkPipelineStageFlags wait_stage_mask);

  uint64_t GetCurrentFrame() const { return frame_current_; }
  uint64_t GetCompletedFrame() const { return frame_completed_; }

  // Submission must be open to insert barriers. If no pipeline stages access
  // the resource in a synchronization scope, the stage masks should be 0 (top /
  // bottom of pipe should be specified only if explicitly needed). Returning
  // true if the barrier has actually been inserted and not dropped.
  bool PushBufferMemoryBarrier(
      VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size,
      VkPipelineStageFlags src_stage_mask, VkPipelineStageFlags dst_stage_mask,
      VkAccessFlags src_access_mask, VkAccessFlags dst_access_mask,
      uint32_t src_queue_family_index = VK_QUEUE_FAMILY_IGNORED,
      uint32_t dst_queue_family_index = VK_QUEUE_FAMILY_IGNORED,
      bool skip_if_equal = true);
  // sample_locations has to stay valid until barriers are submitted.
  bool PushImageMemoryBarrier(
      VkImage image, const VkImageSubresourceRange& subresource_range,
      VkPipelineStageFlags src_stage_mask, VkPipelineStageFlags dst_stage_mask,
      VkAccessFlags src_access_mask, VkAccessFlags dst_access_mask,
      VkImageLayout old_layout, VkImageLayout new_layout,
      uint32_t src_queue_family_index = VK_QUEUE_FAMILY_IGNORED,
      uint32_t dst_queue_family_index = VK_QUEUE_FAMILY_IGNORED,
      bool skip_if_equal = true,
      const VkSampleLocationsInfoEXT* sample_locations = nullptr);
  // Returns whether any barriers have been submitted - if true is returned, the
  // render pass will also be closed.
  bool SubmitBarriers(bool force_end_render_pass);

  // If [base_bytes, base_bytes + size_bytes) holds memexport output (which
  // under two-buffer routing lives in the host-imported buffer aliasing guest
  // RAM), copies the pages holding it into the device-local buffer so a
  // following device-buffer read - a texture load - sees it, or all of the
  // range with whole_range. No-op for non-memexport ranges (already in the
  // device buffer) and when the host buffer is unavailable. Called by the
  // texture cache before loading a texture. Ends the render pass.
  // Returns whether it copied, so an upload of the same range can be skipped.
  bool EnsureMemexportRangeInDeviceBuffer(uint32_t base_bytes,
                                          uint32_t size_bytes,
                                          bool whole_range = false);

  // If not started yet, begins a render pass from the render target cache.
  // Submission must be open.
  void SubmitBarriersAndEnterRenderTargetCacheRenderPass(
      VkRenderPass render_pass,
      const VulkanRenderTargetCache::Framebuffer* framebuffer);
  // Overload for transfer operations with dynamic rendering.
  // transfer_dest_view is the destination render target view for the transfer.
  void SubmitBarriersAndEnterRenderTargetCacheRenderPass(
      VkRenderPass render_pass,
      const VulkanRenderTargetCache::Framebuffer* framebuffer,
      VkImageView transfer_dest_view, bool transfer_dest_is_depth);
  // Must be called before doing anything outside the render pass scope,
  // including adding pipeline barriers that are not a part of the render pass
  // scope. Submission must be open.
  void EndRenderPass();

  VkDescriptorSetLayout GetSingleTransientDescriptorLayout(
      SingleTransientDescriptorLayout transient_descriptor_layout) const {
    return descriptor_set_layouts_single_transient_[size_t(
        transient_descriptor_layout)];
  }
  // Queues an image, its view and its memory for destruction once the
  // submission using them now has completed. Any of them may be null.
  void DestroyScratchImageWhenIdle(VkImage image, VkImageView image_view,
                                   VkDeviceMemory memory);
  // Queues a framebuffer for destruction once the submission using it now has
  // completed.
  void DestroyFramebufferWhenIdle(VkFramebuffer framebuffer);

  // A frame must be open.
  VkDescriptorSet AllocateSingleTransientDescriptor(
      SingleTransientDescriptorLayout transient_descriptor_layout);

  // The returned reference is valid until a cache clear.
  VkDescriptorSetLayout GetTextureDescriptorSetLayout(bool is_vertex,
                                                      size_t texture_count,
                                                      size_t sampler_count);
  // The returned reference is valid until a cache clear.
  const VulkanPipelineCache::PipelineLayoutProvider* GetPipelineLayout(
      size_t texture_count_pixel, size_t sampler_count_pixel,
      size_t texture_count_vertex, size_t sampler_count_vertex);
  // XPS360 ss c-layouts: the four set layouts of one shader's stage object
  // (xps360_ss_draw.inc). Any thread.
  bool Xps360SsStageSetLayouts(bool vertex, size_t texture_count,
                               size_t sampler_count,
                               VkDescriptorSetLayout* layouts_out);

  // XPS360 3g: the texture cache is destroying a view / sampler after its last
  // GPU use - free its bindless slot. GPU command thread only.
  void Xps360BindlessForgetView(VkImageView view);
  void Xps360BindlessForgetSampler(VkSampler sampler);
  // XPS360 5t members: the ubershader's per-draw texture slot table
  // (xps360_uber_tfetch_table.h); false = no bindless or sampler overflow.
  bool Xps360UberTfetchFillTable(const Xps360UberTfetchRequest& request,
                                 uint32_t* table);
  // Fetch constants an uber draw can sample, OR'd into RequestTextures.
  uint32_t xps360_uber_texture_mask_ = 0;
  // XPS360 5u members: the uber draw path (xps360_uber_draw.inc).
  struct Xps360UberResources;
  std::unique_ptr<Xps360UberResources> xps360_uber_;
  void Xps360UberInit();
  void Xps360UberShutdown();
  bool Xps360UberCandidate(const VulkanShader* vs, const VulkanShader* ps,
                           SpirvShaderTranslator::Modification vsm,
                           SpirvShaderTranslator::Modification psm,
                           const PrimitiveProcessor::ProcessingResult& ppr) const;
  bool Xps360UberPrepare(const VulkanShader* vs, const VulkanShader* ps,
                         SpirvShaderTranslator::Modification vsm,
                         SpirvShaderTranslator::Modification psm,
                         uint32_t interpolator_mask);
  bool Xps360UberFillTable();
  void Xps360UberBind();
  void Xps360UberAfterDraw();
  void Xps360UberLog();
  // 3g's bindless set exists for the uber draws only (translated pixel
  // shaders keep descriptor sets).
  bool xps360_bindless_uber_only_ = false;

  // Returns a single temporary GPU-side buffer within a submission for tasks
  // like texture untiling and resolving. May push a buffer memory barrier into
  // the initial usage. Submission must be open.
  ScratchBufferAcquisition AcquireScratchGpuBuffer(
      VkDeviceSize size, VkPipelineStageFlags initial_stage_mask,
      VkAccessFlags initial_access_mask);

  // Binds a graphics pipeline for host-specific purposes, invalidating the
  // affected state. keep_dynamic_* must be false (to invalidate the dynamic
  // state after binding the pipeline with the same state being static, or if
  // the caller changes the dynamic state bypassing the VulkanCommandProcessor)
  // unless the caller has these state variables as dynamic and uses the
  // tracking in VulkanCommandProcessor to modify them.
  void BindExternalGraphicsPipeline(VkPipeline pipeline,
                                    bool keep_dynamic_depth_bias = false,
                                    bool keep_dynamic_blend_constants = false,
                                    bool keep_dynamic_stencil_mask_ref = false);
  void BindExternalComputePipeline(VkPipeline pipeline);
  void SetViewport(const VkViewport& viewport);
  void SetScissor(const VkRect2D& scissor);

  // Debug marker methods - public so subsystems can annotate their operations.
  void PushDebugMarker(const char* format, ...);
  void PopDebugMarker();
  void InsertDebugMarker(const char* format, ...);
  bool debug_markers_enabled() const { return debug_markers_enabled_; }

 protected:
  bool SetupContext() override;
  void ShutdownContext() override;
  std::string MakeTitleStateSuffix() const override;
  XE_FORCEINLINE
  void WriteRegister(uint32_t index, uint32_t value) override;
#if XE_PLATFORM_PS5
  void WriteRegisterRangeFromRing(xe::RingBuffer* ring, uint32_t base,
                                  uint32_t num_registers) override;  // XPS360 2l
  // XPS360 3i: the 2l bulk body, shared by the ring path (guest order) and
  // the split's replay (host order).
  void Xps360ApplyRegisterRun(uint32_t base, const uint32_t* host_values,
                              uint32_t n) override;
  template <bool kGuestOrder>
  void Xps360ApplyConstantRun(uint32_t base, const uint32_t* data, uint32_t n,
                              bool floats);
  // XPS360 3j: awaited memexport output outstanding (for COHER waits).
  bool Xps360MemexportAwaitPending() const override {
    return memexport_await_pending_;
  }
  // XPS360 3j v3: ucode analysis on the parsing thread (A).
  void Xps360AnalyzeShader(Shader* shader) override {
    pipeline_cache_->AnalyzeShaderUcode(*shader);
  }
#endif
  XE_FORCEINLINE
  virtual void WriteRegistersFromMem(uint32_t start_index, uint32_t* base,
                                     uint32_t num_registers) override;

  void OnGammaRamp256EntryTableValueWritten() override;
  void OnGammaRampPWLValueWritten() override;

  // For command_processor_resolve_readwatch.inc.
  bool EndResolveSubmission() {
#if XE_PLATFORM_PS5
    // XPS360 2j: really submitted, not just handed to the submit thread.
    if (submission_open_) {  // XPS360 4h (reason: guest sync)
      xps360_end_reason_ =
          ui::vulkan::VulkanDevice::Queue::kXps360SrcGuestSync;
    }
    const bool result = !submission_open_ || EndSubmission(false);
    Xps360SubmitDrain();
    return result;
#else
    return !submission_open_ || EndSubmission(false);
#endif
  }
  uint64_t GetResolveSubmittedThrough() const {
    return resolve_submitted_through_.load(std::memory_order_acquire);
  }
  // Copies resolve output into guest RAM from a fault, on its own command
  // buffer and fence, as the faulting thread can't use the GPU thread's. With
  // zero-copy, only waits for the resolve to have written it.
  bool FaultCopyResolveToGuestRam(
      const std::vector<std::pair<uint32_t, uint32_t>>& ranges);
  void DestroyResolveFaultCopy();
  bool EnsureResolveFaultReadback(uint32_t size);
  // The last submission handed to the GPU, for other threads.
  std::atomic<uint64_t> resolve_submitted_through_{0};
  VkCommandPool resolve_fault_command_pool_ = VK_NULL_HANDLE;
  VkCommandBuffer resolve_fault_command_buffer_ = VK_NULL_HANDLE;
  VkFence resolve_fault_fence_ = VK_NULL_HANDLE;
  std::vector<VkBufferCopy> resolve_fault_copy_regions_;

  // Staging storage for command_processor_readback_staging.inc, which owns the
  // pool itself. Used only without the guest RAM host buffer.
  struct ReadbackStagingBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    uint32_t memory_type = 0;
    VkDeviceSize memory_size = 0;
  };
  bool CreateReadbackStagingBuffer(ReadbackStagingBuffer& buffer,
                                   uint32_t size);
  void DestroyReadbackStagingBuffer(ReadbackStagingBuffer& buffer);
  // Where a fault copy lands without the guest RAM host buffer. Idle between
  // fault copies, each of which is awaited.
  ReadbackStagingBuffer resolve_fault_readback_;
  uint32_t resolve_fault_readback_size_ = 0;
  void PrepareReadbackStagingEviction();
  void InvalidateReadbackStaging(const ReadbackStagingBuffer& buffer);
  // The staging pool, shared with the D3D12 backend. Included here rather than
  // with the other fragments because the declarations below name its
  // ReadbackStagingSlot.
#include "../command_processor_readback_staging.inc"
  void OrderReadbackStagingWrite(VkBuffer staging_buffer);
  void StageMemexportReadback();
  void FlushMemexportStagingReadback();
  void AwaitMemexportSubmission(uint64_t submission) {
    // XPS360 6h mx waits: a wait that really blocks (not yet completed).
    const bool xps360_waits = submission > GetCompletedSubmission();
    const auto xps360_t0 = std::chrono::steady_clock::now();
    CheckSubmissionCompletionAndDeviceLoss(submission);
    if (xps360_waits) {
      ++xps360_6h_mx_waits_;
      xps360_6h_mx_us_ += uint64_t(
          std::chrono::duration_cast<std::chrono::microseconds>(
              std::chrono::steady_clock::now() - xps360_t0)
              .count());
    }
  }
  uint64_t xps360_6h_mx_waits_ = 0, xps360_6h_mx_us_ = 0;
  // Without the host buffer or zero-copy, export output reaches guest RAM only
  // through the staging copy, which a wait makes.
  bool CanHoldSignalsForMemexport() const {
    return shared_memory_->host_buffer() != VK_NULL_HANDLE ||
           shared_memory_->is_zero_copy();
  }
  void EndSubmissionForMemexport() { EndResolveSubmission(); }
  // Export ranges staged but not yet copied out, in record order - a later
  // copy of an overlapping range has to win.
  struct MemexportStagedRange {
    uint64_t key;
    uint32_t address;
    uint32_t length;
    // Where address lies in the slot's buffer.
    uint32_t offset;
  };
  std::vector<MemexportStagedRange> memexport_staged_;
  // For EnsureMemexportRangeInDeviceBuffer.
  std::vector<VkBufferCopy> memexport_copy_regions_;

  void IssueSwap(uint32_t frontbuffer_ptr, uint32_t frontbuffer_width,
                 uint32_t frontbuffer_height) override;

  void OnPrimaryBufferEnd() override;

  Shader* LoadShader(xenos::ShaderType shader_type,
                     const uint32_t* host_address,
                     uint32_t dword_count) override;

  bool IssueDraw(xenos::PrimitiveType prim_type, uint32_t index_count,
                 IndexBufferInfo* index_buffer_info,
                 bool major_mode_explicit) override;
  bool IssueCopy() override;

  void InitializeTrace() override;
  bool DumpEdramSnapshotToFile(const std::filesystem::path& path) override;

 private:
  struct CommandBuffer {
    VkCommandPool pool;
    VkCommandBuffer buffer;
  };

  struct SparseBufferBind {
    VkBuffer buffer;
    size_t bind_offset;
    uint32_t bind_count;
  };

  union TextureDescriptorSetLayoutKey {
    uint32_t key;
    struct {
      // If texture and sampler counts are both 0, use
      // descriptor_set_layout_empty_ instead as these are owning references.
      uint32_t texture_count : 16;
      uint32_t sampler_count : 15;
      uint32_t is_vertex : 1;
    };

    TextureDescriptorSetLayoutKey() : key(0) {
      static_assert_size(*this, sizeof(key));
    }

    struct Hasher {
      size_t operator()(const TextureDescriptorSetLayoutKey& key) const {
        return std::hash<decltype(key.key)>{}(key.key);
      }
    };
    bool operator==(const TextureDescriptorSetLayoutKey& other_key) const {
      return key == other_key.key;
    }
    bool operator!=(const TextureDescriptorSetLayoutKey& other_key) const {
      return !(*this == other_key);
    }
  };

  union PipelineLayoutKey {
    uint64_t key;
    struct {
      // Pixel textures in the low bits since those are varied much more
      // commonly.
      uint16_t texture_count_pixel;
      uint16_t sampler_count_pixel;
      uint16_t texture_count_vertex;
      uint16_t sampler_count_vertex;
    };

    PipelineLayoutKey() : key(0) { static_assert_size(*this, sizeof(key)); }

    struct Hasher {
      size_t operator()(const PipelineLayoutKey& key) const {
        return std::hash<decltype(key.key)>{}(key.key);
      }
    };
    bool operator==(const PipelineLayoutKey& other_key) const {
      return key == other_key.key;
    }
    bool operator!=(const PipelineLayoutKey& other_key) const {
      return !(*this == other_key);
    }
  };

  class PipelineLayout : public VulkanPipelineCache::PipelineLayoutProvider {
   public:
    explicit PipelineLayout(
        VkPipelineLayout pipeline_layout,
        VkDescriptorSetLayout descriptor_set_layout_textures_vertex_ref,
        VkDescriptorSetLayout descriptor_set_layout_textures_pixel_ref)
        : pipeline_layout_(pipeline_layout),
          descriptor_set_layout_textures_vertex_ref_(
              descriptor_set_layout_textures_vertex_ref),
          descriptor_set_layout_textures_pixel_ref_(
              descriptor_set_layout_textures_pixel_ref) {}
    VkPipelineLayout GetPipelineLayout() const override {
      return pipeline_layout_;
    }
    VkDescriptorSetLayout descriptor_set_layout_textures_vertex_ref() const {
      return descriptor_set_layout_textures_vertex_ref_;
    }
    VkDescriptorSetLayout descriptor_set_layout_textures_pixel_ref() const {
      return descriptor_set_layout_textures_pixel_ref_;
    }

   private:
    VkPipelineLayout pipeline_layout_;
    VkDescriptorSetLayout descriptor_set_layout_textures_vertex_ref_;
    VkDescriptorSetLayout descriptor_set_layout_textures_pixel_ref_;
  };

  struct UsedSingleTransientDescriptor {
    uint64_t frame;
    SingleTransientDescriptorLayout layout;
    VkDescriptorSet set;
  };

  struct UsedTextureTransientDescriptorSet {
    uint64_t frame;
    TextureDescriptorSetLayoutKey layout;
    VkDescriptorSet set;
  };

  enum SwapApplyGammaDescriptorSet : uint32_t {
    kSwapApplyGammaDescriptorSetRamp,
    kSwapApplyGammaDescriptorSetSource,
    kSwapApplyGammaDescriptorSetDest,

    kSwapApplyGammaDescriptorSetCount,
  };

  // BeginSubmission and EndSubmission may be called at any time. If there's an
  // open non-frame submission, BeginSubmission(true) will promote it to a
  // frame. EndSubmission(true) will close the frame no matter whether the
  // submission has already been closed.
  // Unlike on Direct3D 12, submission boundaries do not imply any memory
  // barriers aside from an incoming host write (but not outgoing host read)
  // dependency.

  // Rechecks submission number and reclaims per-submission resources. Pass 0 as
  // the submission to await to simply check status, or pass
  // GetCurrentSubmission() to wait for all queue operations to be completed.
  void CheckSubmissionCompletionAndDeviceLoss(uint64_t await_submission);
  // If is_guest_command is true, a new full frame - with full cleanup of
  // resources and, if needed, starting capturing - is opened if pending (as
  // opposed to simply resuming after mid-frame synchronization). Returns
  // whether a submission is open currently and the device is not lost.
  bool BeginSubmission(bool is_guest_command);
  // If is_swap is true, a full frame is closed - with, if needed, cache
  // clearing and stopping capturing. Returns whether the submission was done
  // successfully, if it has failed, leaves it open.
  bool EndSubmission(bool is_swap);
  bool AwaitAllQueueOperationsCompletion() {
    CheckSubmissionCompletionAndDeviceLoss(GetCurrentSubmission());
    return !submission_open_ &&
           GetCompletedSubmission() + 1u >= GetCurrentSubmission();
  }

  void ClearTransientDescriptorPools();

  void SplitPendingBarrier();

  void DestroyScratchBuffer();

  // Query segments backend for both ZPD occlusion query reports and
  // VIZ visibility surveys & conditional rendering.
  //
  // vkCmdBeginQuery is only valid inside a render pass, so segments split at
  // pass end and resume at the next pass begin. If a report or survey starts
  // outside a pass, the segment waits for the next. FSI queries clear a
  // dedicated counter with vkCmdFillBuffer, so they may need to open before a
  // pass begins or split an active pass around the clear.
  void EnsureQueryResources() override;
  void ShutdownQueryResources() override {
    query_resolves_in_flight_.clear();
    active_query_index_ = UINT32_MAX;
    active_query_generation_ = 0;
    active_query_is_fsi_ = false;
    zpd_fsi_path_ = false;
    zpd_counter_index_force_update_ = true;
    if (host_query_pool_) {
      host_query_pool_->Shutdown();
    }
  }

  bool IsQueryPoolReady() const override;
  bool CanOpenQuery() const override;

  QueryOpenResult OpenQuery(bool can_close_submission) override;
  bool CloseQuery(ReportHandle report_handle, const VIZQueryHandle& viz,
                  uint64_t& out_submission) override;
  void PumpQueryResolves() override;
  bool AwaitQueryResolve(ReportHandle report_handle,
                         uint64_t wait_for_submission) override;

  bool EnsureVIZPredicateBuffer();
  // Drains the queued predicate copies.
  void RecordVIZPredicateCopies();
  // Drains the queued copies if the draw's predicate is among them.
  VkBuffer BindVIZPredicate(VkDeviceSize& offset_out);
  void AwaitVIZQueryResolve(uint64_t wait_for_submission) override;
  void ShutdownVIZQueryResources() {
    viz_pending_copies_.clear();
    const ui::vulkan::VulkanDevice* vulkan_device = GetVulkanDevice();
    const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
    const VkDevice device = vulkan_device->device();
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device,
                                           viz_predicate_buffer_);
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                           viz_predicate_buffer_memory_);
    viz_predicate_buffer_failed_ = false;
  }

  void UpdateDynamicState(const draw_util::ViewportInfo& viewport_info,
                          bool primitive_polygonal,
                          reg::RB_DEPTHCONTROL normalized_depth_control,
                          uint32_t draw_resolution_scale_x,
                          uint32_t draw_resolution_scale_y,
                          bool depth_bias_in_pixel_shader,
                          bool window_offset_in_edram);
  void UpdateSystemConstantValues(
      bool primitive_polygonal,
      const PrimitiveProcessor::ProcessingResult& primitive_processing_result,
      bool shader_32bit_index_dma, const draw_util::ViewportInfo& viewport_info,
      uint32_t used_texture_mask, reg::RB_DEPTHCONTROL normalized_depth_control,
      uint32_t normalized_color_mask,
      const draw_util::HostDepthPolygonOffset* host_depth_polygon_offset,
      int32_t window_offset_tiles);
  bool UpdateBindings(const VulkanShader* vertex_shader,
                      const VulkanShader* pixel_shader,
                      bool interpreter_placeholder,
                      bool placeholder_pixel_shader);
  // Allocates a descriptor set and fills one or two VkWriteDescriptorSet
  // structure instances (for images and samplers).
  // The descriptor set layout must be the one for the given is_vertex,
  // texture_count, sampler_count (from GetTextureDescriptorSetLayout - may be
  // already available at the moment of the call, no need to locate it again).
  // Returns how many VkWriteDescriptorSet structure instances have been
  // written, or 0 if there was a failure to allocate the descriptor set or no
  // bindings were requested.
  uint32_t WriteTransientTextureBindings(
      bool is_vertex, uint32_t texture_count, uint32_t sampler_count,
      VkDescriptorSetLayout descriptor_set_layout,
      const VkDescriptorImageInfo* texture_image_info,
      const VkDescriptorImageInfo* sampler_image_info,
      VkWriteDescriptorSet* descriptor_set_writes_out);

  bool device_lost_ = false;

  // Rolling per-submission summary for diagnosing VK_ERROR_DEVICE_LOST.
  // Accumulated into submission_in_progress_ during a submission, snapshotted
  // into submission_history_ on successful submit, dumped on device-loss.
  struct SubmissionSummary {
    uint64_t submission_index = 0;
    uint64_t frame_index = 0;
    uint32_t draw_count = 0;
    uint32_t dispatch_count = 0;
    uint32_t resolve_count = 0;
    uint64_t last_vs_hash = 0;
    uint64_t last_ps_hash = 0;
    uint64_t last_render_pass_key = 0;
  };
  static constexpr size_t kSubmissionHistorySize = 16;
  std::array<SubmissionSummary, kSubmissionHistorySize> submission_history_{};
  size_t submission_history_next_ = 0;
  SubmissionSummary submission_in_progress_{};

  void LogRecentSubmissions(const char* context);

  bool cache_clear_requested_ = false;

  // Host shader types that guest shaders can be translated into - they can
  // access the shared memory (via vertex fetch, memory export, or manual index
  // buffer reading) and textures.
  VkPipelineStageFlags guest_shader_pipeline_stages_ = 0;
  VkShaderStageFlags guest_shader_vertex_stages_ = 0;

  std::vector<VkSemaphore> semaphores_free_;

  struct PendingQueryResolve {
    uint64_t submission = 0;
    uint32_t query_index = UINT32_MAX;
    uint32_t query_generation = 0;
    uint32_t scale_area = 1;
    bool fsi = false;
    bool hybrid = false;
    ReportHandle report_handle = kInvalidReportHandle;
    VIZQueryHandle viz;
  };
  uint32_t active_query_index_ = UINT32_MAX;
  uint32_t active_query_generation_ = 0;
  bool active_query_is_fsi_ = false;
  bool zpd_fsi_path_ = false;
  bool zpd_hybrid_supported_ = false;
  bool zpd_counter_index_force_update_ = true;
  std::deque<PendingQueryResolve> query_resolves_in_flight_;
  // Fallback buffer for ZPD counter descriptor binding 1.
  VkBuffer zpd_counter_sink_buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory zpd_counter_sink_buffer_memory_ = VK_NULL_HANDLE;
  // Currently installed binding 1 buffer.
  VkBuffer zpd_counter_descriptor_buffer_ = VK_NULL_HANDLE;
  VkDeviceSize zpd_counter_descriptor_range_ = 0;

  ui::vulkan::VulkanGPUCompletionTimeline completion_timeline_;
  bool submission_open_ = false;
  // In case vkQueueSubmit fails after something like a successful
  // vkQueueBindSparse, to wait correctly on the next attempt.
  std::vector<VkSemaphore> current_submission_wait_semaphores_;
  std::vector<VkPipelineStageFlags> current_submission_wait_stage_masks_;
  std::deque<std::pair<uint64_t, VkSemaphore>>
      submissions_in_flight_semaphores_;

  static constexpr uint32_t kMaxFramesInFlight = 3;
  bool frame_open_ = false;
  // Comparable against the Metal backend's render encoder count: on a TBDR GPU
  // each one is a tile store plus an attachment reload.
  uint64_t render_passes_total_ = 0;
  uint64_t render_passes_window_start_ = 0;
  uint32_t render_pass_window_frames_ = 0;

  // A timestamp pair per in-flight submission, so the summed GPU busy time is
  // comparable against the Metal backend's completion-handler figure.
  static constexpr uint32_t kGpuTimeQuerySubmissions = 8;
  VkQueryPool gpu_time_query_pool_ = VK_NULL_HANDLE;
  uint64_t gpu_time_query_submissions_[kGpuTimeQuerySubmissions] = {};
  uint32_t gpu_time_query_slot_ = 0;
  uint64_t gpu_time_total_ns_ = 0;
  // Submissions that found every query slot busy, so their GPU time is missing
  // from the total.
  uint64_t gpu_time_untimed_submissions_ = 0;
  // Window start for the submission count published beside the busy time,
  // which sums per-submission intervals and misleads without it.
  uint64_t gpu_time_submissions_window_start_ = 0;
  uint64_t gpu_time_window_start_ns_ = 0;
  void CreateGpuTimeQueryPool();
  void DestroyGpuTimeQueryPool();
  void CollectCompletedGpuTimeQueries();
  // Guest frame index, since some transient resources can be reused across
  // submissions. Values updated in the beginning of a frame.
  uint64_t frame_current_ = 1;
  uint64_t frame_completed_ = 0;
  // Submission indices of frames that have already been submitted.
  uint64_t closed_frame_submissions_[kMaxFramesInFlight] = {};

  // <Submission where last used, resource>, sorted by the submission number.
  std::deque<std::pair<uint64_t, VkDeviceMemory>> destroy_memory_;
  std::deque<std::pair<uint64_t, VkBuffer>> destroy_buffers_;
  std::deque<std::pair<uint64_t, VkImage>> destroy_images_;
  std::deque<std::pair<uint64_t, VkImageView>> destroy_image_views_;
  std::deque<std::pair<uint64_t, VkFramebuffer>> destroy_framebuffers_;

  std::vector<CommandBuffer> command_buffers_writable_;
  std::deque<std::pair<uint64_t, CommandBuffer>> command_buffers_submitted_;
  DeferredCommandBuffer deferred_command_buffer_;
#if XE_PLATFORM_PS5
  // XPS360 2j: replay + submit (ring) on the "GPU Submit" thread.
  struct Xps360SubmitJob {
    CommandBuffer command_buffer;
    VkFence fence = VK_NULL_HANDLE;
    uint64_t submission_index = 0;
    bool gpu_time = false;
    uint32_t gpu_time_slot = 0;
    std::vector<VkSemaphore> wait_semaphores;
    std::vector<VkPipelineStageFlags> wait_stage_masks;
    // XPS360 2m: query copies to record after the replay.
    std::vector<uint32_t> query_resolve_indices;
    std::vector<uint32_t> query_counter_indices;
    // XPS360 4h (job): why it was ended, whether it may be held, and
    // whether its replay succeeded.
    uint32_t xps360_reason = 0;
    bool xps360_holdable = false;
    bool xps360_recorded = false;
    // XPS360 dt-f T1 job: texture watch spans to apply before the replay.
    void* xps360_t1_spans = nullptr;
    // XPS360 5k (swap async): run by the worker right after the job's
    // submission (the presenter's refresher fence).
    std::function<void()> xps360_after_submit;
  };
  // XPS360 5k (swap async): the presenter's fence, set by the swap's
  // refresher for its EndSubmission; taken when that goes to the worker.
  std::function<void()> xps360_swap_fence_fn_;
  bool xps360_swap_fence_taken_ = false;
  void Xps360RunAfterSubmit(Xps360SubmitJob& job) {
    if (job.xps360_after_submit) {
      std::function<void()> fn = std::move(job.xps360_after_submit);
      job.xps360_after_submit = nullptr;
      fn();
    }
  }
  // A ring of up to kXps360SubmitJobs jobs, run in order by the worker.
  static constexpr uint32_t kXps360SubmitJobs = 4;
  std::unique_ptr<DeferredCommandBuffer> xps360_submit_dcbs_[kXps360SubmitJobs];
  Xps360SubmitJob xps360_submit_jobs_[kXps360SubmitJobs];
  uint32_t xps360_submit_head_ = 0;  // next to run (worker)
  uint32_t xps360_submit_tail_ = 0;  // next free (GPU thread)
  uint32_t xps360_submit_queued_ = 0;  // under xps360_submit_mutex_
  std::thread xps360_submit_thread_;
  std::mutex xps360_submit_mutex_;
  std::condition_variable xps360_submit_cv_;
  bool xps360_submit_quit_ = false;
  std::atomic<bool> xps360_submit_failed_{false};
  bool xps360_resolve_end_pending_ = false;
  uint64_t xps360_async_submits_ = 0, xps360_sync_submits_ = 0;
  uint64_t xps360_submit_wait_ticks_ = 0;
  // XPS360 4h (batching). Under xps360_submit_mutex_: the replayed but not
  // yet submitted jobs (oldest first; counted in xps360_submit_queued_ too),
  // a drain that wants none held, a wait that wants the held ones now.
  uint32_t xps360_submit_batch_[kXps360SubmitJobs] = {};
  uint32_t xps360_submit_held_ = 0;
  bool xps360_submit_release_ = false;
  bool xps360_submit_flush_held_ = false;
  // The oldest held job's submission (0: none) and the newest submission a
  // thread waits for: a job at or below it is never held.
  std::atomic<uint64_t> xps360_held_first_index_{0};
  std::atomic<uint64_t> xps360_await_target_{0};
  uint32_t xps360_adopted_[kXps360SubmitJobs] = {};
  // Why the next EndSubmission is made (VulkanDevice::Queue::Xps360Source);
  // taken and reset by it.
  uint32_t xps360_end_reason_ = 0;
  bool Xps360SubmitRecord(uint32_t slot);
  void Xps360SubmitBatch(const uint32_t* slots, uint32_t count,
                         uint32_t cause);
  void Xps360SubmitThreadMainBatched();
  uint32_t Xps360SubmitAdopt(uint32_t* slots);
  void Xps360SubmitReleaseFor(uint64_t submission);
  void Xps360SubmitThreadMain();
  void Xps360SubmitRun(uint32_t slot);
  void Xps360SubmitWait();
  void Xps360SubmitDrain();
  void Xps360SubmitStop();
  void Xps360SubmitLog();
  bool Xps360ResolveHandoffPending() const { return xps360_resolve_end_pending_; }
  // XPS360 2k
  uint64_t xps360_signal_need_submitted_ = 0;
  void Xps360SubmitResolvesForGuestFence() override;
  uint64_t Xps360TakeSignalSubmittedNeed() override {
    const uint64_t need = xps360_signal_need_submitted_;
    xps360_signal_need_submitted_ = 0;
    return need;
  }
  uint64_t Xps360SubmittedThrough() const override {
    return resolve_submitted_through_.load(std::memory_order_acquire);
  }
  void Xps360AwaitSubmitted() override { Xps360SubmitDrain(); }
  // XPS360 2w
  uint64_t xps360_small_resolve_submission_ = 0;
  // XPS360 3m: the staging ring and its staged resolves, oldest first. The
  // producer (Stage/Commit/AfterResolve) is the thread recording resolves;
  // Retire may run on the submit thread, hence the mutex.
  static constexpr uint32_t kXps360ArRingSize = 8u << 20;
  struct Xps360ArEntry {
    uint64_t submission;
    uint32_t address, length;      // guest physical range of the resolve
    uint32_t data_offset;          // its bytes in the ring
    uint32_t slot_offset, slot_size;
    int64_t staged_ns;
    bool gpu_copy;                 // 3d missed: copied on the GPU, no memcpy
    bool cancelled;                // a later direct GPU write overlaps it
    bool xps360_fire;              // XPS360 6t entry: a texture load touched it
    bool snapped;                  // guest RAM saved at commit (6t)
  };
  // XPS360 6t: guest RAM of each staged range at commit, at its data_offset.
  std::unique_ptr<uint8_t[]> xps360_ar_snap_;
  std::vector<std::pair<uint32_t, uint32_t>> xps360_ar_fire_;
  // XPS360 6t auto read watch (IssueCopy, GPU thread).
  void Xps360AutoReadWatch(uint32_t address, uint32_t length);
  struct Xps360RwProbe {
    uint32_t last_arm_frame = 0;
    uint32_t first_frame = 0;
    uint32_t arms = 0;
    bool learned_logged = false;
  };
  std::unordered_map<uint64_t, Xps360RwProbe> xps360_rw_probes_;
  struct Xps360RwStats {
    uint64_t resolves = 0, armed_read = 0, armed_probe = 0, passive = 0,
             not_resident = 0, learned_new = 0;
    int64_t window_start_ns = 0;
  } xps360_rw_stats_;
  std::atomic<uint64_t> xps360_ar_kept_{0}, xps360_ar_fired_{0};
  ReadbackStagingBuffer xps360_ar_ring_;
  bool xps360_ar_ring_failed_ = false;
  std::mutex xps360_ar_mutex_;
  std::deque<Xps360ArEntry> xps360_ar_entries_;
  uint32_t xps360_ar_head_ = 0;
  bool xps360_ar_open_ = false;
  Xps360ArEntry xps360_ar_open_entry_ = {};
  bool xps360_ar_last_staged_ = false;
  struct Xps360ArStats {
    uint64_t copies = 0, bytes = 0, gpu_fallbacks = 0, full = 0,
             cancelled = 0, max_behind = 0;
    int64_t max_delay_ns = 0, window_start_ns = 0;
  } xps360_ar_stats_;
  void Xps360ArAfterResolve(uint32_t address, uint32_t length);
  void Xps360ArRetire(bool all);
  void Xps360ArShutdown();
  bool xps360_state_written_ = true;  // XPS360 2y
  bool xps360_draw_clean_ = false;
#if XE_PLATFORM_PS5
  // XPS360 DS draw memo (xps360_ds_draw_memo.inc). Keys without padding.
  struct Xps360DsModKey {
    uint64_t gen, rt_epoch;
    const void* vs;
    const void* ps;
    uint32_t initiator, host_vs_type, interpolator_mask, param_gen_pos;
    uint32_t depth_control, color_mask, apply_offset, pad;
  };
  struct Xps360DsPipeKey {
    uint64_t gen;
    const void* vs_translation;
    const void* ps_translation;
    uint32_t initiator, host_primitive_type, host_vs_type, reset;
    uint32_t depth_control, color_mask, render_pass, flags;
    uint32_t scale_x, scale_y;
  };
  struct Xps360DsVpKey {
    uint64_t gen, rt_epoch;
    const void* ps;
    uint32_t scale_x, scale_y, depth_control, render_pass, window_nonzero,
        pad;
  };
  struct Xps360DsTr {
    const void* shader;
    uint64_t modification;
    VulkanShader::VulkanTranslation* translation;
  };
  struct Xps360DsSamp {
    const void* shader;
    uint64_t fetch_gen, submission;
    uint32_t aniso;
    bool valid;
  };
  static constexpr uint32_t kXps360DsTrSlots = 64;
  Xps360DsModKey xps360_ds_mod_key_ = {};
  uint64_t xps360_ds_mod_vs_ = 0, xps360_ds_mod_ps_ = 0;
  bool xps360_ds_mod_valid_ = false;
  Xps360DsPipeKey xps360_ds_pipe_key_ = {};
  VulkanPipelineCache::Pipeline* xps360_ds_pipe_ = nullptr;
  Xps360DsVpKey xps360_ds_vp_key_ = {};
  bool xps360_ds_vp_valid_ = false;
  Xps360DsTr xps360_ds_tr_[kXps360DsTrSlots] = {};
  Xps360DsSamp xps360_ds_samp_[2] = {};
  uint64_t xps360_ds_rt_gen_ = 0, xps360_ds_sc_gen_ = 0;
  uint64_t xps360_ds_rt_epoch_ = 0, xps360_ds_last_gen_ = 0;
  const void* xps360_ds_sc_vs_ = nullptr;
  const void* xps360_ds_sc_ps_ = nullptr;
  uint32_t xps360_ds_depth_ = 0;
  uint64_t xps360_ds_ticks_ = 0, xps360_ds_report_tick_ = 0;
  uint64_t xps360_ds_report_frame_ = 0;
  uint64_t xps360_ds_n_[16] = {};
  uint64_t Xps360DsEnter();
  void Xps360DsExit(uint64_t t0);
  void Xps360DsReport();
  void Xps360DsReset();
  bool Xps360DsRtClean() const;
  void Xps360DsRtStore();
  bool Xps360DsScClean();
  void Xps360DsScStore();
  Xps360DsModKey Xps360DsModKeyOf(
      const VulkanShader* vertex_shader, const VulkanShader* pixel_shader,
      const PrimitiveProcessor::ProcessingResult& primitive_processing_result,
      uint32_t interpolator_mask, uint32_t ps_param_gen_pos,
      reg::RB_DEPTHCONTROL normalized_depth_control,
      uint32_t normalized_color_mask, bool apply_host_depth_polygon_offset);
  bool Xps360DsModsFind(const Xps360DsModKey& key,
                        SpirvShaderTranslator::Modification& vertex_out,
                        SpirvShaderTranslator::Modification& pixel_out);
  void Xps360DsModsStore(const Xps360DsModKey& key,
                         const SpirvShaderTranslator::Modification& vertex,
                         const SpirvShaderTranslator::Modification& pixel);
  VulkanShader::VulkanTranslation* Xps360DsTranslation(
      VulkanShader* shader, uint64_t modification);
  bool Xps360DsConfigurePipeline(
      VulkanShader::VulkanTranslation* vertex_shader,
      VulkanShader::VulkanTranslation* pixel_shader,
      const PrimitiveProcessor::ProcessingResult& primitive_processing_result,
      reg::RB_DEPTHCONTROL normalized_depth_control,
      uint32_t normalized_color_mask,
      VulkanRenderTargetCache::RenderPassKey render_pass_key, bool zpd_total,
      bool viz_survey, const AsyncPipelinePlan& async_plan,
      VulkanPipelineCache::Pipeline** pipeline_out);
  Xps360DsVpKey Xps360DsVpKeyOf(
      uint32_t draw_resolution_scale_x, uint32_t draw_resolution_scale_y,
      reg::RB_DEPTHCONTROL normalized_depth_control,
      const VulkanShader* pixel_shader,
      VulkanRenderTargetCache::RenderPassKey render_pass_key,
      int32_t window_offset_tiles);
  bool Xps360DsVpFind(const Xps360DsVpKey& key);
  void Xps360DsVpStore(const Xps360DsVpKey& key);
  bool Xps360DsSamplersSame(uint32_t j, const VulkanShader* shader);
  void Xps360DsSamplersStore(const VulkanShader* vertex_shader,
                             const VulkanShader* pixel_shader,
                             const bool* samplers_gathered);
  void Xps360DsSamplersReset();
#endif
  // XPS360 3n: mid-frame submission every ps5_mid_frame_submit_draws draws.
  void Xps360MidFrameBeforeDraw();
  void Xps360MidFrameAfterDraw();
  uint64_t xps360_mf_submission_ = UINT64_MAX;  // the submission counted
  uint32_t xps360_mf_draws_ = 0;                // its draws so far
  uint64_t xps360_mf_rt_key_ = 0;               // previous draw's RT registers
  uint64_t xps360_mf_at_change_ = 0;            // totals, for the frame log
  uint64_t xps360_mf_forced_ = 0;
  // XPS360 8o members (xps360_8o_mf_auto.inc): 3n only while frames are late.
  uint32_t Xps360MfDraws() const;
  void Xps360MfAutoSwap();
  bool xps360_8o_engaged_ = false;
  uint64_t xps360_8o_frame_draws_ = 0, xps360_8o_last_swap_ = 0;
  uint64_t xps360_8o_swaps_ = 0, xps360_8o_until_ = 0;
  uint64_t xps360_8o_swaps_engaged_ = 0, xps360_8o_late_ = 0;
  uint64_t xps360_8o_engages_ = 0, xps360_8o_log_swaps_ = 0;
  uint64_t xps360_8o_log_change_ = 0, xps360_8o_log_forced_ = 0;
  // XPS360 2z: the previous render-target Update's inputs.
  bool xps360_rt_valid_ = false;
  uint64_t xps360_resolve_counter_ = 0, xps360_rt_resolves_ = 0;
  uint64_t xps360_rt_frame_ = 0, xps360_rt_submission_ = 0;
  bool xps360_rt_raster_ = false;
  uint32_t xps360_rt_depth_ = 0, xps360_rt_color_ = 0;
  int32_t xps360_rt_window_ = 0;
  const void* xps360_rt_vs_ = nullptr;
  // XPS360 3e: the state-derived inputs of the last full system-constant update.
  struct Xps360ScStateKey {
    uint32_t primitive_polygonal, shader_32bit_index_dma;
    uint32_t host_vertex_shader_type, index_buffer_type;
    uint32_t used_texture_mask, depth_control, color_mask;
    int32_t window_offset_tiles;
    uint32_t has_depth_offset;
    uint8_t depth_offset[16];
    uint8_t viewport[64];
  };
  Xps360ScStateKey xps360_sc_key_ = {};
  bool xps360_sc_valid_ = false;
  bool xps360_fetch_written_ = true;
  uint64_t xps360_sc_resolves_ = 0;
  // XPS360 4g (members).
  struct Xps360FetchUpload {
    uint64_t frame = UINT64_MAX;
    VkBuffer buffer = VK_NULL_HANDLE;
    uint32_t offset = 0;
    // Fetch slots (6 dwords each) written with a new value since the upload.
    uint32_t diverged = 0;
    uint32_t values[6 * 32];
  };
  Xps360FetchUpload xps360_fetch_uploads_[4];
  uint32_t xps360_fetch_upload_next_ = 0;
  uint32_t xps360_fetch_changed_slots_ = 0;
  // The vertex index count in system_constants_ is newer than the uploaded
  // one (ps5_sysconst_count_lazy).
  bool xps360_sc_count_stale_ = false;
  uint32_t xps360_g4_calls_ = 0;
  uint64_t xps360_g4_sc_uploads_ = 0, xps360_g4_fetch_uploads_ = 0,
           xps360_g4_fetch_reuses_ = 0, xps360_g4_count_lazy_ = 0,
           xps360_g4_vgt_skips_ = 0, xps360_g4_reg_fast_ = 0;
  const void* xps360_last_vs_ = nullptr;
  const void* xps360_last_ps_ = nullptr;
  uint64_t Xps360TakeSignalCompletedNeed() override {
    const uint64_t need = xps360_small_resolve_submission_;
    xps360_small_resolve_submission_ = 0;
    return need;
  }
  // XPS360 7u: the submission of the last draw (zero-copy fence holds).
  uint64_t xps360_zc_work_submission_ = 0;
  uint64_t xps360_7w_unopened_ = 0;  // XPS360 7w count
  uint64_t Xps360TakeSignalZeroCopyNeed() override;
  bool Xps360FsxFenceKick(uint64_t zc_submission) override;  // XPS360 fsx kick decl
#endif
#if XE_PLATFORM_PS5
  // XPS360 A5 static-frame replay (xps360_a5_replay.inc).
  bool Xps360A5DeferDraw(uint32_t viz_query_condition,
                         xenos::PrimitiveType prim_type,
                         uint32_t index_count,
                         IndexBufferInfo* index_buffer_info,
                         bool major_mode_explicit) override;
  void Xps360A5Packet(uint32_t opcode) override;
  void Xps360A5SyncPoint(uint32_t why) override;
  bool Xps360A5HoldSignal(const HeldGuestSignal& signal) override;
  void Xps360A5SwapBegin(uint32_t frontbuffer_ptr) override;
  void Xps360A5SwapEnd() override;
  void Xps360A5Idle() override;
  void Xps360A5Fail(uint32_t reason);
  void Xps360A5Sync(uint32_t reason);
  void Xps360A5CatchUp();
  void Xps360A5ReleaseSignals(bool after_catch_up);
  void Xps360A5SetRenderRegisters(const uint32_t* src);
  uint64_t Xps360A5HashRange(uint32_t address, uint32_t length,
                             uint32_t* fail);
#endif

  std::vector<VkSparseMemoryBind> sparse_memory_binds_;
  std::vector<SparseBufferBind> sparse_buffer_binds_;
  // SparseBufferBind converted to VkSparseBufferMemoryBindInfo to this buffer
  // on submission (because pBinds should point to a place in std::vector, but
  // it may be reallocated).
  std::vector<VkSparseBufferMemoryBindInfo> sparse_buffer_bind_infos_temp_;
  VkPipelineStageFlags sparse_bind_wait_stage_mask_ = 0;

  // Temporary storage with reusable memory for creating descriptor set layouts.
  std::vector<VkDescriptorSetLayoutBinding> descriptor_set_layout_bindings_;
  // Temporary storage with reusable memory for writing image and sampler
  // descriptors.
  std::vector<VkDescriptorImageInfo> descriptor_write_image_info_;

  std::unique_ptr<ui::vulkan::VulkanUploadBufferPool> uniform_buffer_pool_;

  // Descriptor set layouts used by different shaders.
  VkDescriptorSetLayout descriptor_set_layout_empty_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout descriptor_set_layout_constants_ = VK_NULL_HANDLE;
  std::array<VkDescriptorSetLayout,
             size_t(SingleTransientDescriptorLayout::kCount)>
      descriptor_set_layouts_single_transient_{};
  VkDescriptorSetLayout descriptor_set_layout_shared_memory_and_edram_ =
      VK_NULL_HANDLE;

  // Guards the layout maps below - GetPipelineLayout is called both from the
  // draw thread and from pipeline creation threads (for deferred translation).
  std::mutex pipeline_layouts_mutex_;
  // Descriptor set layouts are referenced by pipeline_layouts_.
  std::unordered_map<TextureDescriptorSetLayoutKey, VkDescriptorSetLayout,
                     TextureDescriptorSetLayoutKey::Hasher>
      descriptor_set_layouts_textures_;
  // Pipeline layouts are referenced by VulkanPipelineCache.
  std::unordered_map<PipelineLayoutKey, PipelineLayout,
                     PipelineLayoutKey::Hasher>
      pipeline_layouts_;

  // No specific reason for 32768, just the "too much" descriptor count from
  // Direct3D 12 PIX warnings.
  static constexpr uint32_t kLinkedTypeDescriptorPoolSetCount = 32768;
  static const VkDescriptorPoolSize kDescriptorPoolSizeUniformBufferDynamic;
  static const VkDescriptorPoolSize kDescriptorPoolSizeStorageBuffer;
  static const VkDescriptorPoolSize kDescriptorPoolSizeStorageBufferAndImage[2];
  static const VkDescriptorPoolSize kDescriptorPoolSizeTextures[2];
  ui::vulkan::LinkedTypeDescriptorSetAllocator
      transient_descriptor_allocator_uniform_buffer_;
  ui::vulkan::LinkedTypeDescriptorSetAllocator
      transient_descriptor_allocator_storage_buffer_;
  ui::vulkan::LinkedTypeDescriptorSetAllocator
      transient_descriptor_allocator_storage_buffer_and_image_;
  std::deque<UsedSingleTransientDescriptor> single_transient_descriptors_used_;
  std::array<std::vector<VkDescriptorSet>,
             size_t(SingleTransientDescriptorLayout::kCount)>
      single_transient_descriptors_free_;
  // <Usage frame, set>.
  std::deque<std::pair<uint64_t, VkDescriptorSet>>
      constants_transient_descriptors_used_;
  std::vector<VkDescriptorSet> constants_transient_descriptors_free_;

  ui::vulkan::LinkedTypeDescriptorSetAllocator
      transient_descriptor_allocator_textures_;
  std::deque<UsedTextureTransientDescriptorSet>
      texture_transient_descriptor_sets_used_;
  std::unordered_map<TextureDescriptorSetLayoutKey,
                     std::vector<VkDescriptorSet>,
                     TextureDescriptorSetLayoutKey::Hasher>
      texture_transient_descriptor_sets_free_;
#if XE_PLATFORM_PS5
  // XPS360 5k: texture descriptor sets written this frame, by content
  // (layout counts + image views + samplers). Entries live for one frame
  // (the sets are freed per frame) and one generation (bumped when an image
  // view or sampler is destroyed: a recycled handle must never match).
  // 16-byte entries, 32 KB: a 128 KB table missed the cache on every look
  // (run g5k1: ~65 ns a lookup ate the whole gain). The key mixes the
  // generation in; the handles (read only on a hit) sit apart.
  struct Xps360SetReuseEntry {
    uint64_t key;
    VkDescriptorSet set;
  };
  static constexpr uint32_t kXps360SetReuseSlots = 2048;
  std::unique_ptr<Xps360SetReuseEntry[]> xps360_set_reuse_;
  std::unique_ptr<uint32_t[]> xps360_set_reuse_offsets_;
  std::vector<uint64_t> xps360_set_reuse_handles_;
  uint64_t xps360_set_reuse_frame_ = 0;
  std::atomic<uint32_t> xps360_set_reuse_generation_{1};
  uint64_t xps360_set_reuse_hits_ = 0, xps360_set_reuse_misses_ = 0,
           xps360_set_reuse_drops_ = 0;
  // XPS360 pdc vs decl: vertex texture sets (ps5_pdc_vs_set_reuse).
  uint64_t xps360_pdc_vs_hits_ = 0, xps360_pdc_vs_misses_ = 0;
  // XPS360 ds2 decl: IssueDraw in two stages (xps360_ds2.h / .inc).
  struct Xps360Ds2Backend;
  uint32_t xps360_ds2_mode_ = 0;  // 0 off, 1 inline through the ring, 2 worker
  bool xps360_ds2_own_constants_ = false;
  bool xps360_ds2_flatten_ = false;
  bool xps360_ds2_meter_on_ = false;
  bool xps360_ds2_logged_overflow_ = false;
  uint64_t xps360_ds2_spin_ticks_ = 0;
  size_t xps360_ds2_ub_align_ = 256;
  std::unique_ptr<xps360_ds2::Ring> xps360_ds2_ring_;
  xps360_ds2::S2State xps360_ds2_s2_;
  uint8_t* xps360_ds2_base_ = nullptr;
  uint32_t xps360_ds2_used_ = 0;
  xps360_ds2::Payload* xps360_ds2_last_payload_ = nullptr;
  uint32_t xps360_ds2_produced_ = 0;
  uint64_t xps360_ds2_t0_ = 0;
  std::atomic<bool> xps360_ds2_failed_{false};
  std::thread xps360_ds2_thread_;
  std::deque<std::unique_ptr<xps360_ds2::OutChunk>> xps360_ds2_chunks_;
  std::vector<std::unique_ptr<xps360_ds2::OutChunk>> xps360_ds2_free_chunks_;
  xps360_ds2::Out xps360_ds2_flat_out_ = {};
  xps360_ds2::Meter xps360_ds2_meter_;
  void Xps360Ds2Init();
  void Xps360Ds2Begin();
  uint8_t* Xps360Ds2Payload(uint32_t index, uint32_t request_size,
                            uint32_t data_size);
  void Xps360Ds2TagLast(uint16_t tag) {
    if (xps360_ds2_last_payload_) xps360_ds2_last_payload_->tag = tag;
  }
  uint32_t Xps360Ds2DataSize(uint32_t index, uint32_t size,
                             bool interpreter) const;
  bool Xps360Ds2Finish(const VulkanShader* vertex_shader,
                       const VulkanShader* pixel_shader, bool write_vertex,
                       bool write_pixel, uint32_t tc_v, uint32_t sc_v,
                       uint32_t tc_p, uint32_t sc_p, bool offsets_changed);
  void Xps360Ds2Sync(uint32_t reason);
  void Xps360Ds2Stop();
  void Xps360Ds2ThreadMain();
  void Xps360Ds2RunRecord(const xps360_ds2::Record& r);
  xps360_ds2::Out* Xps360Ds2AllocOut();
  void Xps360Ds2Reclaim();
  void Xps360Ds2Recover();
  void Xps360Ds2OnSwap();
  // XPS360 ds3 decl: draw-speed step 3 (xps360_ds3.h / vulkan/xps360_ds3.inc).
  uint8_t xps360_ds3_cls_[xps360_ds3::kRegs] = {};
  bool xps360_ds3_cls_ready_ = false;
  uint32_t xps360_ds3_a1_n_ = 0, xps360_ds3_a3_n_ = 0, xps360_ds3_c1_n_ = 0;
  bool xps360_ds3_pipe_hit_ = false;  // B2: the DS pipeline memo hit
  // XPS360 dp members (xps360_dp.inc, xps360_ds_draw_memo.inc).
  struct Xps360DpFront {
    uint64_t ver = 0, gen_at = 0;
    const void* vs = nullptr;
    const void* ps_active = nullptr;
    uint32_t initiator = 0;
    uint32_t sq[3] = {};  // SQ_PROGRAM_CNTL, SQ_CONTEXT_MISC, SQ_INTERP_CNTL
    bool valid = false;
    bool viz_survey = false, primitive_polygonal = false;
    bool is_rasterization_done = false, apply_offset = false;
    VulkanShader* pixel_shader = nullptr;
    uint32_t interpolator_mask = 0, ps_param_gen_pos = UINT32_MAX;
    uint32_t depth_control = 0, color_mask = 0;
    draw_util::HostDepthPolygonOffset offset;
  };
  struct Xps360DpDynKey {
    uint64_t ver;
    uint8_t viewport[64];
    uint32_t depth_control, scale_x, scale_y, flags;
  };
  static constexpr uint32_t kXps360DpFrontSlots = 16;
  Xps360DpFront xps360_dp_front_[kXps360DpFrontSlots];
  Xps360DpDynKey xps360_dp_dyn_key_ = {};
  bool xps360_dp_dyn_valid_ = false;
  uint64_t xps360_dp_dyn_gen_ = 0, xps360_dp_rt_gen_ = 0;
  uint64_t xps360_dp_sc_gen_at_ = 0, xps360_dp_pipe_gen_at_ = 0;
  uint64_t xps360_dp_vp_gen_at_ = 0;
  bool xps360_dp_sc_plan_hit_ = false;
  bool xps360_dp_rt_check_ = false;
  uint32_t xps360_dp_rt_pass_ = 0, xps360_dp_rt_scale_ = 0;
  const void* xps360_dp_rt_fb_ = nullptr;
  bool xps360_dp_mods_check_ = false;
  uint64_t xps360_dp_mods_vs_ = 0, xps360_dp_mods_ps_ = 0;
  bool xps360_dp_pipe_check_ = false;
  VulkanPipelineCache::Pipeline* xps360_dp_pipe_saved_ = nullptr;
  bool xps360_dp_vp_check_ = false;
  draw_util::ViewportInfo xps360_dp_vp_saved_{};
  uint64_t Xps360DpKey(uint32_t i) const;
  void Xps360DpNote(uint32_t i, bool hit, uint64_t gen_at);
  void Xps360DpBad(uint32_t i, const char* what);
  void Xps360DpVerified(uint32_t i);
  void Xps360DpDrawBegin();
  bool Xps360DpFrontCompute(Xps360DpFront& o);
  const Xps360DpFront* Xps360DpFrontGet();
  bool Xps360DpDynamicSkip(const draw_util::ViewportInfo& viewport_info,
                           bool primitive_polygonal,
                           reg::RB_DEPTHCONTROL normalized_depth_control,
                           uint32_t draw_resolution_scale_x,
                           uint32_t draw_resolution_scale_y,
                           bool depth_bias_in_pixel_shader,
                           bool window_offset_in_edram);
  bool Xps360DpRtGate(bool same);
  void Xps360DpRtAfterUpdate();
  void Xps360DpSystemConstants(
      bool primitive_polygonal,
      const PrimitiveProcessor::ProcessingResult& primitive_processing_result,
      bool shader_32bit_index_dma,
      const draw_util::ViewportInfo& viewport_info, uint32_t used_texture_mask,
      reg::RB_DEPTHCONTROL normalized_depth_control,
      uint32_t normalized_color_mask,
      const draw_util::HostDepthPolygonOffset* host_depth_polygon_offset,
      int32_t window_offset_tiles);
  void Xps360DpReset();
  void Xps360DpOnSwap();
  bool Xps360DpModsCheckArm();
  bool Xps360DpPipeVerifyArm();
  // XPS360 rp2 decl: R2 v2 band replay (vulkan/xps360_rp2.h / .inc).
  bool xps360_rp2_hit_ = false, xps360_rp2_pend_ = false;
  void* xps360_rp2_rec_ = nullptr;  // xps360_rp2::Rec of the current slot
  Xps360DsModKey xps360_rp2_key_ = {};
  bool Xps360Rp2Find(uint32_t i, const Xps360DsModKey& key,
                     const VulkanShader* vertex_shader,
                     const VulkanShader* pixel_shader,
                     const PrimitiveProcessor::ProcessingResult& pr,
                     bool memexport_used, bool viz_survey);
  bool Xps360Rp2Mods(SpirvShaderTranslator::Modification& vertex_out,
                     SpirvShaderTranslator::Modification& pixel_out);
  bool Xps360Rp2Samplers(uint32_t j, const VulkanShader* shader);
  bool Xps360Rp2Pipeline(uint32_t render_pass_key,
                         VulkanPipelineCache::Pipeline** pipeline_out);
  bool Xps360Rp2StageSame(uint32_t j, const VulkanShader* shader,
                          const void* rec);
  void Xps360Rp2Inject(const VulkanShader* vertex_shader,
                       const VulkanShader* pixel_shader,
                       const VulkanPipelineCache::Pipeline* pipeline,
                       bool flags_ok);
  void Xps360Rp2End(uint64_t vs_mod, uint64_t ps_mod,
                    const VulkanPipelineCache::Pipeline* pipeline,
                    VkPipeline bound_pipeline,
                    const VulkanShader* vertex_shader,
                    const VulkanShader* pixel_shader,
                    const PrimitiveProcessor::ProcessingResult& pr,
                    uint32_t render_pass_key, bool plain, size_t p0,
                    VkPipeline ctx);
  xps360_ds3::C1Slot xps360_ds3_c1_[32] = {};
  void Xps360Ds3BuildClasses();
  void Xps360Ds3Flush(xps360_ds3::A1State& s);
  void Xps360Ds3Type0Piece(const uint32_t* src, uint32_t base, uint32_t n);
  void Xps360Ds3Type0Ring(xe::RingBuffer* ring, uint32_t base, uint32_t n);
  Shader* Xps360Ds3LoadBase(xenos::ShaderType shader_type,
                            const uint32_t* host_address,
                            uint32_t dword_count);
  Shader* Xps360Ds3LoadShader(xenos::ShaderType shader_type,
                              const uint32_t* host_address,
                              uint32_t dword_count);
  VkSampler Xps360Ds3SamplerFromSlot(
      const VulkanShader::SamplerBinding& binding,
      VulkanTextureCache::SamplerParameters& parameters_out);
  VkDescriptorSet Xps360SetReuseFind(uint32_t texture_count,
                                     uint32_t sampler_count,
                                     const VkDescriptorImageInfo* textures,
                                     const VkDescriptorImageInfo* samplers,
                                     uint64_t& hash_out,
                                     bool xps360_vertex = false);
  void Xps360SetReuseStore(uint32_t texture_count, uint32_t sampler_count,
                           const VkDescriptorImageInfo* textures,
                           const VkDescriptorImageInfo* samplers,
                           uint64_t hash, VkDescriptorSet set,
                           bool xps360_vertex = false);
  void Xps360SetReuseDrop() {
    xps360_set_reuse_generation_.fetch_add(1, std::memory_order_relaxed);
    ++xps360_set_reuse_drops_;
  }
  // XPS360 5g: free sets by layout, direct table in front of the map.
  std::vector<VkDescriptorSet>* xps360_free_sets_table_[2 * 64 * 64] = {};
  std::vector<VkDescriptorSet>& Xps360FreeSets(
      TextureDescriptorSetLayoutKey key) {
    if (key.texture_count < 64 && key.sampler_count < 64) {
      std::vector<VkDescriptorSet>*& slot =
          xps360_free_sets_table_[(uint32_t(key.is_vertex) << 12) |
                                  (uint32_t(key.texture_count) << 6) |
                                  uint32_t(key.sampler_count)];
      if (!slot) slot = &texture_transient_descriptor_sets_free_[key];
      return *slot;
    }
    return texture_transient_descriptor_sets_free_[key];
  }
#endif

  std::unique_ptr<VulkanSharedMemory> shared_memory_;

  std::unique_ptr<VulkanPrimitiveProcessor> primitive_processor_;

  std::unique_ptr<VulkanRenderTargetCache> render_target_cache_;

  std::unique_ptr<VulkanQueryPool> host_query_pool_;

  VkBuffer viz_predicate_buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory viz_predicate_buffer_memory_ = VK_NULL_HANDLE;
  bool viz_predicate_buffer_failed_ = false;
  struct PendingVIZCopy {
    uint32_t id;
    uint32_t query_index;
    bool fsi;
  };
  std::vector<PendingVIZCopy> viz_pending_copies_;

  std::unique_ptr<VulkanPipelineCache> pipeline_cache_;

  std::unique_ptr<VulkanTextureCache> texture_cache_;

  VkDescriptorPool shared_memory_and_edram_descriptor_pool_ = VK_NULL_HANDLE;
  VkDescriptorSet shared_memory_and_edram_descriptor_set_;
  // Second set identical to the one above except binding 0 points at the
  // host-imported shared-memory buffer (aliasing guest RAM). Bound instead of
  // the device set for memexport-touching draws so their GPU-written geometry
  // stays coherent with the CPU. VK_NULL_HANDLE when the host buffer is
  // unavailable - routing is then disabled and every draw uses the device set.
  VkDescriptorSet shared_memory_host_and_edram_descriptor_set_ = VK_NULL_HANDLE;
  // Two-buffer memexport page tracking (data + methods), shared with the D3D12
  // backend as a class-body fragment so each backend gets its own non-virtual,
  // inlinable copy. Requires <array> and SharedMemory, both included above.
#include "../command_processor_memexport.inc"

  // Bytes 0x0...0x3FF - 256-entry gamma ramp table with B10G10R10X2 data (read
  // as R10G10B10X2 with swizzle).
  // Bytes 0x400...0x9FF - 128-entry PWL R16G16 gamma ramp (R - base, G - delta,
  // low 6 bits of each are zero, 3 elements per entry).
  // kMaxFramesInFlight pairs of gamma ramps if in host-visible memory and
  // uploaded directly, one otherwise.
  VkDeviceMemory gamma_ramp_buffer_memory_ = VK_NULL_HANDLE;
  VkBuffer gamma_ramp_buffer_ = VK_NULL_HANDLE;
  // kMaxFramesInFlight pairs, only when the gamma ramp buffer is not
  // host-visible.
  VkDeviceMemory gamma_ramp_upload_buffer_memory_ = VK_NULL_HANDLE;
  VkBuffer gamma_ramp_upload_buffer_ = VK_NULL_HANDLE;
  VkDeviceSize gamma_ramp_upload_memory_size_;
  uint32_t gamma_ramp_upload_memory_type_;
  // Mapping of either gamma_ramp_buffer_memory_ (if it's host-visible) or
  // gamma_ramp_upload_buffer_memory_ (otherwise).
  void* gamma_ramp_upload_mapping_;
  std::array<VkBufferView, 2 * kMaxFramesInFlight> gamma_ramp_buffer_views_{};
  // UINT32_MAX if outdated.
  uint32_t gamma_ramp_256_entry_table_current_frame_ = UINT32_MAX;
  uint32_t gamma_ramp_pwl_current_frame_ = UINT32_MAX;

  VkDescriptorSetLayout swap_descriptor_set_layout_sampled_image_ =
      VK_NULL_HANDLE;
  VkDescriptorSetLayout swap_descriptor_set_layout_uniform_texel_buffer_ =
      VK_NULL_HANDLE;
  // Storage image descriptor set layout for compute shader destination.
  VkDescriptorSetLayout swap_descriptor_set_layout_storage_image_ =
      VK_NULL_HANDLE;

  // Descriptor pool for allocating descriptors needed for presentation, such as
  // the destination images and the gamma ramps.
  VkDescriptorPool swap_descriptor_pool_ = VK_NULL_HANDLE;
  // Interleaved 256-entry table and PWL texel buffer descriptors.
  // kMaxFramesInFlight pairs of gamma ramps if in host-visible memory and
  // uploaded directly, one otherwise.
  std::array<VkDescriptorSet, 2 * kMaxFramesInFlight>
      swap_descriptors_gamma_ramp_;
  // Sampled images for source.
  std::array<VkDescriptorSet, kMaxFramesInFlight> swap_descriptors_source_;
  // Storage images for destination.
  std::array<VkDescriptorSet, kMaxFramesInFlight> swap_descriptors_dest_;

  // Gamma ramp application compute pipeline constants.
  struct ApplyGammaConstants {
    uint32_t size[2];
    uint32_t color_space;
  };
  VkPipelineLayout swap_apply_gamma_pipeline_layout_ = VK_NULL_HANDLE;
  VkPipeline swap_apply_gamma_256_entry_table_pipeline_ = VK_NULL_HANDLE;
  VkPipeline swap_apply_gamma_pwl_pipeline_ = VK_NULL_HANDLE;
  // Gamma pipelines that also compute FXAA luma in the alpha channel.
  VkPipeline swap_apply_gamma_256_entry_table_fxaa_luma_pipeline_ =
      VK_NULL_HANDLE;
  VkPipeline swap_apply_gamma_pwl_fxaa_luma_pipeline_ = VK_NULL_HANDLE;

  // FXAA post-processing.
  struct FxaaConstants {
    uint32_t size[2];
    float size_inv[2];
  };
  // Descriptor set layout for FXAA source (combined image sampler).
  VkDescriptorSetLayout fxaa_source_descriptor_set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout fxaa_pipeline_layout_ = VK_NULL_HANDLE;
  VkPipeline fxaa_pipeline_ = VK_NULL_HANDLE;
  VkPipeline fxaa_extreme_pipeline_ = VK_NULL_HANDLE;
  VkSampler fxaa_sampler_ = VK_NULL_HANDLE;

  // Resolve downscale compute shader for scaled resolution readback.
  // Downscales scaled resolve buffer data back to 1x resolution on the GPU,
  // avoiding expensive CPU-side downscaling and reducing transfer bandwidth.
  VkDescriptorSetLayout resolve_downscale_descriptor_set_layout_ =
      VK_NULL_HANDLE;
  VkPipelineLayout resolve_downscale_pipeline_layout_ = VK_NULL_HANDLE;
  VkPipeline resolve_downscale_pipeline_ = VK_NULL_HANDLE;
  // Descriptor pool chain for resolve downscale shader (2 storage buffers per
  // set). Uses pool chain to avoid mid-frame GPU stalls on pool exhaustion.
  std::unique_ptr<ui::vulkan::VulkanDescriptorPoolChain>
      resolve_downscale_descriptor_pool_chain_;
  // Intermediate buffer for downscaled output (device local, for compute).
  VkBuffer resolve_downscale_buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory resolve_downscale_buffer_memory_ = VK_NULL_HANDLE;
  uint32_t resolve_downscale_buffer_size_ = 0;

  // FXAA source texture - R16G16B16A16_SFLOAT for luma in alpha.
  static constexpr VkFormat kFxaaSourceFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
  VkDeviceMemory fxaa_source_memory_ = VK_NULL_HANDLE;
  VkImage fxaa_source_image_ = VK_NULL_HANDLE;
  VkImageView fxaa_source_image_view_ = VK_NULL_HANDLE;
  uint32_t fxaa_source_width_ = 0;
  uint32_t fxaa_source_height_ = 0;
  uint64_t fxaa_source_last_submission_ = 0;
  // Descriptor sets for FXAA - source as combined image sampler (for FXAA
  // read).
  std::array<VkDescriptorSet, kMaxFramesInFlight> fxaa_source_descriptors_;
  // Descriptor sets for FXAA - source as storage image (for gamma+luma write).
  std::array<VkDescriptorSet, kMaxFramesInFlight>
      fxaa_source_storage_descriptors_;

  // Pending pipeline barriers.
  std::vector<VkBufferMemoryBarrier> pending_barriers_buffer_memory_barriers_;
  std::vector<VkImageMemoryBarrier> pending_barriers_image_memory_barriers_;
  struct PendingBarrier {
    VkPipelineStageFlags src_stage_mask = 0;
    VkPipelineStageFlags dst_stage_mask = 0;
    size_t buffer_memory_barriers_offset = 0;
    size_t image_memory_barriers_offset = 0;
  };
  std::vector<PendingBarrier> pending_barriers_;
  PendingBarrier current_pending_barrier_;

  // GPU-local scratch buffer.
  static constexpr VkDeviceSize kScratchBufferSizeIncrement = 16 * 1024 * 1024;
  VkDeviceMemory scratch_buffer_memory_ = VK_NULL_HANDLE;
  VkBuffer scratch_buffer_ = VK_NULL_HANDLE;
  VkDeviceSize scratch_buffer_size_ = 0;
  VkPipelineStageFlags scratch_buffer_last_stage_mask_ = 0;
  VkAccessFlags scratch_buffer_last_access_mask_ = 0;
  uint64_t scratch_buffer_last_usage_submission_ = 0;
  bool scratch_buffer_used_ = false;

  // The current dynamic state of the graphics pipeline bind point. Note that
  // binding any pipeline to the bind point with static state (even if it's
  // unused, like depth bias being disabled, but the values themselves still not
  // declared as dynamic in the pipeline) invalidates such dynamic state.
  VkViewport dynamic_viewport_;
  VkRect2D dynamic_scissor_;
  // Dynamic fixed-function depth bias, blend constants, stencil state are
  // applicable only to the render target implementations where they are
  // actually involved.
  float dynamic_depth_bias_constant_factor_;
  float dynamic_depth_bias_slope_factor_;
  float dynamic_blend_constants_[4];
  // The stencil values are pre-initialized (to D3D11_DEFAULT_STENCIL_*, and the
  // initial values for front and back are the same for portability subset
  // safety) because they're updated conditionally to avoid changing the back
  // face values when stencil is disabled and the primitive type is changed
  // between polygonal and non-polygonal.
  uint32_t dynamic_stencil_compare_mask_front_ = UINT8_MAX;
  uint32_t dynamic_stencil_compare_mask_back_ = UINT8_MAX;
  uint32_t dynamic_stencil_write_mask_front_ = UINT8_MAX;
  uint32_t dynamic_stencil_write_mask_back_ = UINT8_MAX;
  uint32_t dynamic_stencil_reference_front_ = 0;
  uint32_t dynamic_stencil_reference_back_ = 0;
  bool dynamic_viewport_update_needed_;
  bool dynamic_scissor_update_needed_;
  bool dynamic_depth_bias_update_needed_;
  bool dynamic_blend_constants_update_needed_;
  bool dynamic_stencil_compare_mask_front_update_needed_;
  bool dynamic_stencil_compare_mask_back_update_needed_;
  bool dynamic_stencil_write_mask_front_update_needed_;
  bool dynamic_stencil_write_mask_back_update_needed_;
  bool dynamic_stencil_reference_front_update_needed_;
  bool dynamic_stencil_reference_back_update_needed_;

  // Currently used samplers.
  std::vector<std::pair<VulkanTextureCache::SamplerParameters, VkSampler>>
      current_samplers_vertex_;
  std::vector<std::pair<VulkanTextureCache::SamplerParameters, VkSampler>>
      current_samplers_pixel_;

  // Cache render pass currently started in the command buffer with the
  // framebuffer. For dynamic rendering, current_render_pass_ is VK_NULL_HANDLE
  // but in_render_pass_ is true.
  VkRenderPass current_render_pass_;
  const VulkanRenderTargetCache::Framebuffer* current_framebuffer_;
  // True when inside a render pass or dynamic rendering block.
  bool in_render_pass_ = false;

  // Currently bound graphics pipeline, either from the pipeline cache (with
  // potentially deferred creation - current_external_graphics_pipeline_ is
  // VK_NULL_HANDLE in this case) or a non-Xenos one
  // (current_guest_graphics_pipeline_ is VK_NULL_HANDLE in this case).
  // TODO(Triang3l): Change to a deferred compilation handle.
  VkPipeline current_guest_graphics_pipeline_;
  VkPipeline current_external_graphics_pipeline_;
  VkPipeline current_external_compute_pipeline_;

  // Pipeline layout of the current guest graphics pipeline.
  const PipelineLayout* current_guest_graphics_pipeline_layout_;
  // The bindings are VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, so the infos
  // describe only the pool page and the size - the offset within the page is
  // passed when binding and the info offset stays 0.
  VkDescriptorBufferInfo current_constant_buffer_infos_
      [SpirvShaderTranslator::kConstantBufferCount]{};
  uint32_t current_constant_buffer_dynamic_offsets_
      [SpirvShaderTranslator::kConstantBufferCount]{};
  // Whether up-to-date data has been written to constant (uniform) buffers, and
  // the buffer infos in current_constant_buffer_infos_ point to them.
  uint32_t current_constant_buffers_up_to_date_;
  VkDescriptorSet current_graphics_descriptor_sets_
      [SpirvShaderTranslator::kDescriptorSetCount];
  // Whether descriptor sets in current_graphics_descriptor_sets_ point to
  // up-to-date data.
  uint32_t current_graphics_descriptor_set_values_up_to_date_;
  // Whether the descriptor sets currently bound to the command buffer - only
  // low bits for the descriptor set layouts that remained the same are kept
  // when changing the pipeline layout. May be out of sync with
  // current_graphics_descriptor_set_values_up_to_date_, but should be ensured
  // to be a subset of it at some point when it becomes important; bits for
  // non-existent descriptor set layouts may also be set, but need to be ignored
  // when they start to matter.
  uint32_t current_graphics_descriptor_sets_bound_up_to_date_;
  static_assert(
      SpirvShaderTranslator::kDescriptorSetCount <=
          sizeof(current_graphics_descriptor_set_values_up_to_date_) * CHAR_BIT,
      "Bit fields storing descriptor set validity must be large enough");
  static_assert(
      SpirvShaderTranslator::kDescriptorSetCount <=
          sizeof(current_graphics_descriptor_sets_bound_up_to_date_) * CHAR_BIT,
      "Bit fields storing descriptor set validity must be large enough");
  // For reusing the texture/sampler descriptor sets across draws while their
  // contents stay valid - the shaders and the samplers the currently valid
  // texture descriptor sets were written for (texture image view changes are
  // tracked separately via VulkanTextureCache::texture_bindings_changed).
  const VulkanShader* current_textures_vertex_shader_ = nullptr;
  const VulkanShader* current_textures_pixel_shader_ = nullptr;

  // XPS360 3g: bindless pixel-shader textures and samplers.
  bool Xps360BindlessCreate();
  void Xps360BindlessDestroy();
  uint32_t Xps360BindlessViewSlot(VkImageView view,
                                  xenos::FetchOpDimension dimension);
  uint32_t Xps360BindlessSamplerSlot(VkSampler sampler);
  void Xps360BindlessFlushWrites();
  bool xps360_bindless_ = false;
  VkDescriptorSetLayout xps360_bindless_layout_ = VK_NULL_HANDLE;
  VkDescriptorPool xps360_bindless_pool_ = VK_NULL_HANDLE;
  VkDescriptorSet xps360_bindless_set_ = VK_NULL_HANDLE;
  std::unordered_map<VkImageView, uint32_t> xps360_bl_view_slots_;
  std::unordered_map<VkSampler, uint32_t> xps360_bl_sampler_slots_;
  std::vector<uint32_t> xps360_bl_free_views_;
  std::vector<uint32_t> xps360_bl_free_samplers_;
  uint32_t xps360_bl_next_view_ = 0;
  uint32_t xps360_bl_next_sampler_ = 0;
  // Slots of the texture cache's null views (2D array, cube, 3D), UINT32_MAX
  // until first needed; the overflow fallback.
  uint32_t xps360_bl_null_slots_[3] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
  bool xps360_bl_overflow_logged_ = false;
  struct Xps360BindlessWrite {
    uint32_t binding;
    uint32_t slot;
    VkImageView view;
    VkSampler sampler;
  };
  std::vector<Xps360BindlessWrite> xps360_bl_pending_;
  std::vector<VkDescriptorImageInfo> xps360_bl_write_infos_;
  std::vector<VkWriteDescriptorSet> xps360_bl_writes_;
  // Direct-mapped view -> slot cache in front of the map; cleared whenever a
  // view is forgotten (handle values get reused).
  struct Xps360BindlessCacheEntry {
    uint64_t handle;
    uint32_t slot;
  };
  Xps360BindlessCacheEntry xps360_bl_view_cache_[64] = {};
  // XPS360 6n: sampler handle -> bindless slot cache (cleared on forget) and
  // the sampler memo (fetch constant words + binding filters -> parameters,
  // the VkSampler and the submission it was last used in).
  Xps360BindlessCacheEntry xps360_bl_sampler_cache_[64] = {};
  struct Xps360SamplerMemo {
    uint32_t fetch[6];
    uint32_t binding_bits;  // 0 = empty
    uint32_t parameters;
    VkSampler sampler;
    uint64_t submission;
  };
  static constexpr uint32_t kXps360SamplerMemoSlots = 128;
  Xps360SamplerMemo xps360_sampler_memo_[kXps360SamplerMemoSlots] = {};
  VkSampler Xps360SamplerFromMemo(
      const VulkanShader::SamplerBinding& binding,
      VulkanTextureCache::SamplerParameters& parameters_out);
  std::vector<std::pair<VulkanTextureCache::SamplerParameters, VkSampler>>
      current_written_samplers_vertex_;
  std::vector<std::pair<VulkanTextureCache::SamplerParameters, VkSampler>>
      current_written_samplers_pixel_;

  // Float constant usage masks of the last draw call.
  uint64_t current_float_constant_map_vertex_[4];
  uint64_t current_float_constant_map_pixel_[4];
  // True if the vertex float constant buffer holds the full unpacked 256 float
  // constants for the ucode interpreter rather than a shader's packed subset.
  // Used to invalidate the binding when switching interpreter <-> normal.
  bool float_constants_vertex_are_full_ = false;

  // System shader constants, including user clip planes and tessellation
  // constants.
  SpirvShaderTranslator::SystemConstants system_constants_;

  // Host viewport of the previous draw, reused while the inputs it was derived
  // from stay the same.
  draw_util::GetViewportInfoArgs previous_viewport_info_args_{};
  draw_util::ViewportInfo previous_viewport_info_{};

  // Temporary storage for memexport stream constants used in the draw.
  std::vector<draw_util::MemExportRange> memexport_ranges_;

  // Backend-agnostic resolve-to-guest-RAM copy decisions and read-watch
  // consumption tracking, shared with the D3D12 backend.
#include "../command_processor_resolve_readwatch.inc"
  // Per-backend trampoline from the memory read callback into the shared
  // MarkResolvePagesRead, PrepareResolvePagesForWrite or DiscardResolvePages.
  static void ResolveReadCallbackThunk(void* context, uint32_t physical_address,
                                       uint32_t length,
                                       Memory::PhysicalAccess access);
  // Downscaling a scaled resolve's output into resolve_downscale_buffer_ for a
  // copy out of it, and writing it into the shared memory buffer where a native
  // resolve would have, for a fault to copy it from there. Declared after the
  // .inc for ScaledResolveReadbackInfo.
  bool DownscaleScaledResolve(uint32_t written_address,
                              const ScaledResolveReadbackInfo& scaled_info);
  bool MirrorScaledResolveToSharedMemory(uint32_t written_address,
                                         uint32_t written_length,
                                         reg::RB_COPY_DEST_INFO copy_dest_info,
                                         uint32_t& mirrored_length_out);

  // Debug marker support for RenderDoc/debug tools.
  bool debug_markers_enabled_ = false;
  void UpdateDebugMarkersEnabled();
};

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_VULKAN_VULKAN_COMMAND_PROCESSOR_H_
