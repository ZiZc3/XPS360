/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/gpu/vulkan/deferred_command_buffer.h"

#include <cstring>

#include "xenia/base/assert.h"
#include "xenia/base/math.h"
#include "xenia/base/profiling.h"
#include "xenia/gpu/gpu_flags.h"
#include "xenia/gpu/vulkan/vulkan_command_processor.h"
#include "xenia/ui/vulkan/vulkan_instance.h"
#include "xenia/base/cvar.h"  // XPS360 4e (dcb cvars)
#include <atomic>  // XPS360 7s include
#include "xenia/gpu/vulkan/xps360_ds2.h"  // XPS360 ds2 replay include
#include "xenia/gpu/vulkan/xps360_h4.h"  // XPS360 h4 include

DEFINE_bool(ps5_dcb_noinit, true,
            "XPS360: the deferred command buffer grows without zero-filling "
            "(no memset call per recorded command). Off: as before.",
            "XPS360");
#include "xenia/base/xps360_xd.h"  // XPS360 xd1 c-cvar
DEFINE_bool(ps5_dcb_cursor, false,
            "XPS360 xd1: the deferred command buffer keeps its length in a "
            "cursor over storage that only grows: no vector resize per "
            "recorded command and no clear per submission. Off: as before.",
            "XPS360");
DEFINE_bool(ps5_dcb_inline_copy, true,
            "XPS360: small arrays of recorded commands (descriptor sets, "
            "offsets, viewports...) are copied inline, not by memcpy calls. "
            "Off: as before.",
            "XPS360");

namespace xe {
namespace gpu {
namespace vulkan {

DeferredCommandBuffer::DeferredCommandBuffer(
    const VulkanCommandProcessor& command_processor, size_t initial_size)
    : command_processor_(command_processor) {
  // XPS360 4e (dcb flags): read once per buffer (all made on the GPU thread
  // before recording, never changed while one records).
  xps360_dcb_noinit = cvars::ps5_dcb_noinit;
  xps360_dcb_inline_copy = cvars::ps5_dcb_inline_copy;
  command_stream_.reserve(initial_size / sizeof(uintmax_t));
  xps360_cursor_ = cvars::ps5_dcb_cursor;  // XPS360 xd1 c-ctor
  if (xps360_cursor_ && !xps360_xd::dcb_on.exchange(true)) {
    XELOGI("XPS360 xd1 dcb cursor: on (ps5_dcb_cursor) - command buffers "
           "keep a length cursor; the \"XPS360 xd\" line every 256 swaps "
           "counts commands and grows");
  }
}

void DeferredCommandBuffer::Reset() {
  if (xps360_cursor_) {  // XPS360 xd1 c-reset
    if (xps360_xd_commands_) {
      xps360_xd::dcb_commands.fetch_add(xps360_xd_commands_,
                                        std::memory_order_relaxed);
      xps360_xd::dcb_words.fetch_add(xps360_xd_words_,
                                     std::memory_order_relaxed);
      xps360_xd::dcb_grows.fetch_add(xps360_xd_grows_,
                                     std::memory_order_relaxed);
      xps360_xd_commands_ = xps360_xd_words_ = xps360_xd_grows_ = 0;
    }
    xps360_used_ = 0;
  } else {
    command_stream_.clear();
  }
  if (xps360_head_) {
    xps360_head_->Reset();
  }
}

void DeferredCommandBuffer::Execute(VkCommandBuffer command_buffer) {
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  const ui::vulkan::VulkanDevice::Functions& dfn =
      command_processor_.GetVulkanDevice()->functions();
  // XPS360 h4 begin: a top-level replay of a stream that holds h4 labels
  // gets its timestamps (the head's uploads included).
  bool xps360_h4_top = false;
  if (xps360_h4::on.load(std::memory_order_relaxed) &&
      !xps360_h4::S().depth) {
    const uintmax_t* hs = command_stream_.data();
    size_t hr = Xps360Length();
    bool found = false;
    while (hr >= kCommandHeaderSizeElements) {
      const CommandHeader& hh = *reinterpret_cast<const CommandHeader*>(hs);
      if (hh.command == Command::kXps360H4) {
        found = true;
        break;
      }
      const size_t step = kCommandHeaderSizeElements + hh.arguments_size_elements;
      if (step > hr) break;
      hs += step;
      hr -= step;
    }
    if (found) {
      xps360_h4::Begin(command_processor_.GetVulkanDevice(), dfn,
                       command_buffer);
      xps360_h4_top = xps360_h4::S().cur != nullptr;
    }
  }
  ++xps360_h4::S().depth;
  // XPS360 xd2 c-head: hoisted shared-memory uploads run first; one barrier
  // then orders their writes before everything the main stream does.
  if (xps360_head_ && xps360_head_->Xps360Length()) {
    xps360_head_->Execute(command_buffer);
    VkMemoryBarrier xps360_head_barrier;
    xps360_head_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    xps360_head_barrier.pNext = nullptr;
    xps360_head_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    xps360_head_barrier.dstAccessMask =
        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    dfn.vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1,
                             &xps360_head_barrier, 0, nullptr, 0, nullptr);
  }
  const uintmax_t* stream = command_stream_.data();
  size_t stream_remaining = Xps360Length();  // XPS360 xd1 length
  // XPS360 7s drop: a late-bound pipeline that failed - its draws are dropped
  // until the next pipeline / uber bind.
  bool xps360_7s_drop = false;
  // XPS360 ds2 drop: stage 2 failed a draw's sets - its draw is dropped
  // (as Edge drops a draw whose UpdateBindings fails), up to the next record.
  bool xps360_ds2_drop = false;
  while (stream_remaining) {
    const CommandHeader& header =
        *reinterpret_cast<const CommandHeader*>(stream);
    stream += kCommandHeaderSizeElements;
    stream_remaining -= kCommandHeaderSizeElements;

    switch (header.command) {
      case Command::kVkBeginRenderPass: {
        auto& args = *reinterpret_cast<const ArgsVkBeginRenderPass*>(stream);
        size_t offset_bytes = sizeof(ArgsVkBeginRenderPass);
        VkRenderPassBeginInfo render_pass_begin_info;
        render_pass_begin_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        render_pass_begin_info.pNext = nullptr;
        render_pass_begin_info.renderPass = args.render_pass;
        render_pass_begin_info.framebuffer = args.framebuffer;
        render_pass_begin_info.renderArea = args.render_area;
        render_pass_begin_info.clearValueCount = args.clear_value_count;
        if (render_pass_begin_info.clearValueCount) {
          offset_bytes = xe::align(offset_bytes, alignof(VkClearValue));
          render_pass_begin_info.pClearValues =
              reinterpret_cast<const VkClearValue*>(
                  reinterpret_cast<const uint8_t*>(stream) + offset_bytes);
          offset_bytes +=
              sizeof(VkClearValue) * render_pass_begin_info.clearValueCount;
        } else {
          render_pass_begin_info.pClearValues = nullptr;
        }
        VkAttachmentSampleLocationsEXT initial_sample_locations;
        VkSubpassSampleLocationsEXT post_sample_locations;
        VkRenderPassSampleLocationsBeginInfoEXT sample_locations_begin;
        if (args.sample_locations_count) {
          offset_bytes = xe::align(offset_bytes, alignof(VkSampleLocationEXT));
          initial_sample_locations.attachmentIndex = 0;
          auto& info = initial_sample_locations.sampleLocationsInfo;
          info.sType = VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT;
          info.pNext = nullptr;
          info.sampleLocationsPerPixel = args.sample_locations_per_pixel;
          info.sampleLocationGridSize = args.sample_location_grid_size;
          info.sampleLocationsCount = args.sample_locations_count;
          info.pSampleLocations = reinterpret_cast<const VkSampleLocationEXT*>(
              reinterpret_cast<const uint8_t*>(stream) + offset_bytes);
          post_sample_locations.subpassIndex = 0;
          post_sample_locations.sampleLocationsInfo = info;
          sample_locations_begin.sType =
              VK_STRUCTURE_TYPE_RENDER_PASS_SAMPLE_LOCATIONS_BEGIN_INFO_EXT;
          sample_locations_begin.pNext = nullptr;
          sample_locations_begin.attachmentInitialSampleLocationsCount =
              args.has_depth_attachment ? 1 : 0;
          sample_locations_begin.pAttachmentInitialSampleLocations =
              &initial_sample_locations;
          sample_locations_begin.postSubpassSampleLocationsCount = 1;
          sample_locations_begin.pPostSubpassSampleLocations =
              &post_sample_locations;
          render_pass_begin_info.pNext = &sample_locations_begin;
        }
        dfn.vkCmdBeginRenderPass(command_buffer, &render_pass_begin_info,
                                 args.contents);
      } break;

      case Command::kVkBindDescriptorSets: {
        auto& args = *reinterpret_cast<const ArgsVkBindDescriptorSets*>(stream);
        size_t offset_bytes = xe::align(sizeof(ArgsVkBindDescriptorSets),
                                        alignof(VkDescriptorSet));
        const VkDescriptorSet* descriptor_sets =
            reinterpret_cast<const VkDescriptorSet*>(
                reinterpret_cast<const uint8_t*>(stream) + offset_bytes);
        offset_bytes += sizeof(VkDescriptorSet) * args.descriptor_set_count;
        const uint32_t* dynamic_offsets = nullptr;
        if (args.dynamic_offset_count) {
          offset_bytes = xe::align(offset_bytes, alignof(uint32_t));
          dynamic_offsets = reinterpret_cast<const uint32_t*>(
              reinterpret_cast<const uint8_t*>(stream) + offset_bytes);
          offset_bytes += sizeof(uint32_t) * args.dynamic_offset_count;
        }
        dfn.vkCmdBindDescriptorSets(command_buffer, args.pipeline_bind_point,
                                    args.layout, args.first_set,
                                    args.descriptor_set_count, descriptor_sets,
                                    args.dynamic_offset_count, dynamic_offsets);
      } break;

      case Command::kVkBindIndexBuffer: {
        auto& args = *reinterpret_cast<const ArgsVkBindIndexBuffer*>(stream);
        dfn.vkCmdBindIndexBuffer(command_buffer, args.buffer, args.offset,
                                 args.index_type);
      } break;

      case Command::kVkBindPipeline: {
        auto& args = *reinterpret_cast<const ArgsVkBindPipeline*>(stream);
        dfn.vkCmdBindPipeline(command_buffer, args.pipeline_bind_point,
                              args.pipeline);
        if (args.pipeline_bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
          xps360_7s_drop = false;  // XPS360 7s rebind
        }
      } break;

      case Command::kXps360BindPipelineLate: {  // XPS360 7s replay
        auto& args =
            *reinterpret_cast<const ArgsXps360BindPipelineLate*>(stream);
        const VkPipeline late =
            static_cast<const std::atomic<VkPipeline>*>(args.pipeline_atomic)
                ->load(std::memory_order_acquire);
        xps360_7s_drop = late == VK_NULL_HANDLE;
        if (!xps360_7s_drop) {
          dfn.vkCmdBindPipeline(command_buffer,
                                VK_PIPELINE_BIND_POINT_GRAPHICS, late);
        }
      } break;

      case Command::kXps360Ds2: {  // XPS360 ds2 case replay
        static_assert(sizeof(VkDescriptorSet) == sizeof(uint64_t),
                      "ds2 handles");
        const auto& out = *static_cast<const xps360_ds2::Out*>(
            reinterpret_cast<const ArgsXps360Ds2*>(stream)->out);
        xps360_ds2_drop = out.fail != 0;
        if (!xps360_ds2_drop) {
          for (uint32_t i = 0; i < out.bind_count; ++i) {
            const xps360_ds2::Bind& b = out.binds[i];
            dfn.vkCmdBindDescriptorSets(
                command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                (VkPipelineLayout)(uintptr_t)b.layout, b.first, b.count,
                reinterpret_cast<const VkDescriptorSet*>(b.sets), b.dyn_count,
                b.dyn_count ? b.dyn : nullptr);
          }
        }
      } break;

      case Command::kVkBindVertexBuffers: {
        auto& args = *reinterpret_cast<const ArgsVkBindVertexBuffers*>(stream);
        size_t offset_bytes =
            xe::align(sizeof(ArgsVkBindVertexBuffers), alignof(VkBuffer));
        const VkBuffer* buffers = reinterpret_cast<const VkBuffer*>(
            reinterpret_cast<const uint8_t*>(stream) + offset_bytes);
        offset_bytes =
            xe::align(offset_bytes + sizeof(VkBuffer) * args.binding_count,
                      alignof(VkDeviceSize));
        const VkDeviceSize* offsets = reinterpret_cast<const VkDeviceSize*>(
            reinterpret_cast<const uint8_t*>(stream) + offset_bytes);
        dfn.vkCmdBindVertexBuffers(command_buffer, args.first_binding,
                                   args.binding_count, buffers, offsets);
      } break;
      case Command::kVkBeginQuery: {
        auto& args = *reinterpret_cast<const ArgsVkBeginQuery*>(stream);
        dfn.vkCmdBeginQuery(command_buffer, args.query_pool, args.query,
                            args.flags);
      } break;
      case Command::kVkEndQuery: {
        auto& args = *reinterpret_cast<const ArgsVkEndQuery*>(stream);
        dfn.vkCmdEndQuery(command_buffer, args.query_pool, args.query);
      } break;
      case Command::kVkCopyQueryPoolResults: {
        auto& args =
            *reinterpret_cast<const ArgsVkCopyQueryPoolResults*>(stream);
        dfn.vkCmdCopyQueryPoolResults(
            command_buffer, args.query_pool, args.first_query, args.query_count,
            args.dst_buffer, args.dst_offset, args.stride, args.flags);
      } break;
      case Command::kVkResetQueryPool: {
        auto& args = *reinterpret_cast<const ArgsVkResetQueryPool*>(stream);
        dfn.vkCmdResetQueryPool(command_buffer, args.query_pool,
                                args.first_query, args.query_count);
      } break;
      case Command::kVkBeginConditionalRenderingEXT: {
        auto& args =
            *reinterpret_cast<const ArgsVkBeginConditionalRenderingEXT*>(
                stream);
        VkConditionalRenderingBeginInfoEXT begin_info;
        begin_info.sType =
            VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
        begin_info.pNext = nullptr;
        begin_info.buffer = args.buffer;
        begin_info.offset = args.offset;
        begin_info.flags = args.flags;
        dfn.vkCmdBeginConditionalRenderingEXT(command_buffer, &begin_info);
      } break;
      case Command::kVkEndConditionalRenderingEXT: {
        dfn.vkCmdEndConditionalRenderingEXT(command_buffer);
      } break;

      case Command::kVkClearAttachments: {
        auto& args = *reinterpret_cast<const ArgsVkClearAttachments*>(stream);
        size_t offset_bytes = xe::align(sizeof(ArgsVkClearAttachments),
                                        alignof(VkClearAttachment));
        const VkClearAttachment* attachments =
            reinterpret_cast<const VkClearAttachment*>(
                reinterpret_cast<const uint8_t*>(stream) + offset_bytes);
        offset_bytes = xe::align(
            offset_bytes + sizeof(VkClearAttachment) * args.attachment_count,
            alignof(VkClearRect));
        const VkClearRect* rects = reinterpret_cast<const VkClearRect*>(
            reinterpret_cast<const uint8_t*>(stream) + offset_bytes);
        dfn.vkCmdClearAttachments(command_buffer, args.attachment_count,
                                  attachments, args.rect_count, rects);
      } break;

      case Command::kVkClearColorImage: {
        auto& args = *reinterpret_cast<const ArgsVkClearColorImage*>(stream);
        dfn.vkCmdClearColorImage(
            command_buffer, args.image, args.image_layout, &args.color,
            args.range_count,
            reinterpret_cast<const VkImageSubresourceRange*>(
                reinterpret_cast<const uint8_t*>(stream) +
                xe::align(sizeof(ArgsVkClearColorImage),
                          alignof(VkImageSubresourceRange))));
      } break;

      case Command::kVkCopyBuffer: {
        auto& args = *reinterpret_cast<const ArgsVkCopyBuffer*>(stream);
        dfn.vkCmdCopyBuffer(
            command_buffer, args.src_buffer, args.dst_buffer, args.region_count,
            reinterpret_cast<const VkBufferCopy*>(
                reinterpret_cast<const uint8_t*>(stream) +
                xe::align(sizeof(ArgsVkCopyBuffer), alignof(VkBufferCopy))));
      } break;

      case Command::kVkFillBuffer: {
        auto& args = *reinterpret_cast<const ArgsVkFillBuffer*>(stream);
        dfn.vkCmdFillBuffer(command_buffer, args.dst_buffer, args.dst_offset,
                            args.size, args.data);
      } break;

      case Command::kVkCopyBufferToImage: {
        auto& args = *reinterpret_cast<const ArgsVkCopyBufferToImage*>(stream);
        dfn.vkCmdCopyBufferToImage(
            command_buffer, args.src_buffer, args.dst_image,
            args.dst_image_layout, args.region_count,
            reinterpret_cast<const VkBufferImageCopy*>(
                reinterpret_cast<const uint8_t*>(stream) +
                xe::align(sizeof(ArgsVkCopyBufferToImage),
                          alignof(VkBufferImageCopy))));
      } break;

      case Command::kVkBlitImage: {
        auto& args = *reinterpret_cast<const ArgsVkBlitImage*>(stream);
        dfn.vkCmdBlitImage(
            command_buffer, args.src_image, args.src_image_layout,
            args.dst_image, args.dst_image_layout, args.region_count,
            reinterpret_cast<const VkImageBlit*>(
                reinterpret_cast<const uint8_t*>(stream) +
                xe::align(sizeof(ArgsVkBlitImage), alignof(VkImageBlit))),
            args.filter);
      } break;

      case Command::kVkCopyImage: {
        auto& args = *reinterpret_cast<const ArgsVkCopyImage*>(stream);
        dfn.vkCmdCopyImage(
            command_buffer, args.src_image, args.src_image_layout,
            args.dst_image, args.dst_image_layout, args.region_count,
            reinterpret_cast<const VkImageCopy*>(
                reinterpret_cast<const uint8_t*>(stream) +
                xe::align(sizeof(ArgsVkCopyImage), alignof(VkImageCopy))));
      } break;

      case Command::kVkDispatch: {
        auto& args = *reinterpret_cast<const ArgsVkDispatch*>(stream);
        dfn.vkCmdDispatch(command_buffer, args.group_count_x,
                          args.group_count_y, args.group_count_z);
      } break;

      case Command::kVkDraw: {
        auto& args = *reinterpret_cast<const ArgsVkDraw*>(stream);
        if (!xps360_7s_drop && !xps360_ds2_drop) {  // XPS360 7s draw + XPS360 ds2 draw
          dfn.vkCmdDraw(command_buffer, args.vertex_count, args.instance_count,
                        args.first_vertex, args.first_instance);
        }
      } break;

      case Command::kVkDrawIndexed: {
        auto& args = *reinterpret_cast<const ArgsVkDrawIndexed*>(stream);
        if (!xps360_7s_drop && !xps360_ds2_drop) {  // XPS360 7s draw indexed + XPS360 ds2 indexed
          dfn.vkCmdDrawIndexed(command_buffer, args.index_count,
                               args.instance_count, args.first_index,
                               args.vertex_offset, args.first_instance);
        }
      } break;

      case Command::kVkEndRenderPass:
        dfn.vkCmdEndRenderPass(command_buffer);
        break;

      case Command::kVkBeginRendering: {
        auto& args = *reinterpret_cast<const ArgsVkBeginRendering*>(stream);
        size_t offset_bytes = xe::align(sizeof(ArgsVkBeginRendering),
                                        alignof(VkRenderingAttachmentInfo));
        const VkRenderingAttachmentInfo* color_attachments =
            args.color_attachment_count
                ? reinterpret_cast<const VkRenderingAttachmentInfo*>(
                      reinterpret_cast<const uint8_t*>(stream) + offset_bytes)
                : nullptr;
        offset_bytes +=
            sizeof(VkRenderingAttachmentInfo) * args.color_attachment_count;
        const VkRenderingAttachmentInfo* depth_attachment =
            args.has_depth_attachment
                ? reinterpret_cast<const VkRenderingAttachmentInfo*>(
                      reinterpret_cast<const uint8_t*>(stream) + offset_bytes)
                : nullptr;
        if (args.has_depth_attachment) {
          offset_bytes += sizeof(VkRenderingAttachmentInfo);
        }
        const VkRenderingAttachmentInfo* stencil_attachment =
            args.has_stencil_attachment
                ? reinterpret_cast<const VkRenderingAttachmentInfo*>(
                      reinterpret_cast<const uint8_t*>(stream) + offset_bytes)
                : nullptr;
        VkRenderingInfo rendering_info = {};
        rendering_info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        rendering_info.flags = args.flags;
        rendering_info.renderArea = args.render_area;
        rendering_info.layerCount = args.layer_count;
        rendering_info.viewMask = args.view_mask;
        rendering_info.colorAttachmentCount = args.color_attachment_count;
        rendering_info.pColorAttachments = color_attachments;
        rendering_info.pDepthAttachment = depth_attachment;
        rendering_info.pStencilAttachment = stencil_attachment;
        dfn.vkCmdBeginRendering(command_buffer, &rendering_info);
      } break;

      case Command::kVkEndRendering:
        dfn.vkCmdEndRendering(command_buffer);
        break;

      case Command::kVkPipelineBarrier: {
        auto& args = *reinterpret_cast<const ArgsVkPipelineBarrier*>(stream);
        size_t barrier_offset_bytes = sizeof(ArgsVkPipelineBarrier);
        const VkMemoryBarrier* memory_barriers = nullptr;
        if (args.memory_barrier_count) {
          barrier_offset_bytes =
              xe::align(barrier_offset_bytes, alignof(VkMemoryBarrier));
          memory_barriers = reinterpret_cast<const VkMemoryBarrier*>(
              reinterpret_cast<const uint8_t*>(stream) + barrier_offset_bytes);
          barrier_offset_bytes +=
              sizeof(VkMemoryBarrier) * args.memory_barrier_count;
        }
        const VkBufferMemoryBarrier* buffer_memory_barriers = nullptr;
        if (args.buffer_memory_barrier_count) {
          barrier_offset_bytes =
              xe::align(barrier_offset_bytes, alignof(VkBufferMemoryBarrier));
          buffer_memory_barriers =
              reinterpret_cast<const VkBufferMemoryBarrier*>(
                  reinterpret_cast<const uint8_t*>(stream) +
                  barrier_offset_bytes);
          barrier_offset_bytes +=
              sizeof(VkBufferMemoryBarrier) * args.buffer_memory_barrier_count;
        }
        const VkImageMemoryBarrier* image_memory_barriers = nullptr;
        if (args.image_memory_barrier_count) {
          barrier_offset_bytes =
              xe::align(barrier_offset_bytes, alignof(VkImageMemoryBarrier));
          image_memory_barriers = reinterpret_cast<const VkImageMemoryBarrier*>(
              reinterpret_cast<const uint8_t*>(stream) + barrier_offset_bytes);
          barrier_offset_bytes +=
              sizeof(VkImageMemoryBarrier) * args.image_memory_barrier_count;
        }
        if (args.sample_locations_info_count) {
          image_barriers_with_sample_locations_.assign(
              image_memory_barriers,
              image_memory_barriers + args.image_memory_barrier_count);
          barrier_sample_locations_.resize(args.sample_locations_info_count);
          for (uint32_t i = 0; i < args.sample_locations_info_count; ++i) {
            barrier_offset_bytes = xe::align(barrier_offset_bytes,
                                             alignof(ArgsSampleLocationsInfo));
            const auto& locations_args =
                *reinterpret_cast<const ArgsSampleLocationsInfo*>(
                    reinterpret_cast<const uint8_t*>(stream) +
                    barrier_offset_bytes);
            barrier_offset_bytes += sizeof(ArgsSampleLocationsInfo);
            barrier_offset_bytes =
                xe::align(barrier_offset_bytes, alignof(VkSampleLocationEXT));
            auto& info = barrier_sample_locations_[i];
            info.sType = VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT;
            info.pNext = nullptr;
            info.sampleLocationsPerPixel = locations_args.samples_per_pixel;
            info.sampleLocationGridSize = locations_args.grid_size;
            info.sampleLocationsCount = locations_args.count;
            info.pSampleLocations =
                reinterpret_cast<const VkSampleLocationEXT*>(
                    reinterpret_cast<const uint8_t*>(stream) +
                    barrier_offset_bytes);
            barrier_offset_bytes +=
                sizeof(VkSampleLocationEXT) * locations_args.count;
            image_barriers_with_sample_locations_
                [locations_args.image_memory_barrier_index]
                    .pNext = &info;
          }
          image_memory_barriers = image_barriers_with_sample_locations_.data();
        }
        dfn.vkCmdPipelineBarrier(
            command_buffer, args.src_stage_mask, args.dst_stage_mask,
            args.dependency_flags, args.memory_barrier_count, memory_barriers,
            args.buffer_memory_barrier_count, buffer_memory_barriers,
            args.image_memory_barrier_count, image_memory_barriers);
      } break;

      case Command::kVkPushConstants: {
        auto& args = *reinterpret_cast<const ArgsVkPushConstants*>(stream);
        dfn.vkCmdPushConstants(command_buffer, args.layout, args.stage_flags,
                               args.offset, args.size,
                               reinterpret_cast<const uint8_t*>(stream) +
                                   sizeof(ArgsVkPushConstants));
      } break;

      case Command::kVkSetBlendConstants: {
        auto& args = *reinterpret_cast<const ArgsVkSetBlendConstants*>(stream);
        dfn.vkCmdSetBlendConstants(command_buffer, args.blend_constants);
      } break;

      case Command::kVkSetDepthBias: {
        auto& args = *reinterpret_cast<const ArgsVkSetDepthBias*>(stream);
        dfn.vkCmdSetDepthBias(command_buffer, args.depth_bias_constant_factor,
                              args.depth_bias_clamp,
                              args.depth_bias_slope_factor);
      } break;

      case Command::kVkSetDepthBias2EXT: {
        auto& args = *reinterpret_cast<const ArgsVkSetDepthBias2EXT*>(stream);
        VkDepthBiasRepresentationInfoEXT representation_info = {};
        representation_info.sType =
            VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT;
        representation_info.depthBiasRepresentation =
            args.depth_bias_representation;
        representation_info.depthBiasExact = args.depth_bias_exact;
        VkDepthBiasInfoEXT depth_bias_info = {};
        depth_bias_info.sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_INFO_EXT;
        depth_bias_info.pNext = &representation_info;
        depth_bias_info.depthBiasConstantFactor =
            args.depth_bias_constant_factor;
        depth_bias_info.depthBiasClamp = args.depth_bias_clamp;
        depth_bias_info.depthBiasSlopeFactor = args.depth_bias_slope_factor;
        dfn.vkCmdSetDepthBias2EXT(command_buffer, &depth_bias_info);
      } break;

      case Command::kVkSetScissor: {
        auto& args = *reinterpret_cast<const ArgsVkSetScissor*>(stream);
        dfn.vkCmdSetScissor(
            command_buffer, args.first_scissor, args.scissor_count,
            reinterpret_cast<const VkRect2D*>(
                reinterpret_cast<const uint8_t*>(stream) +
                xe::align(sizeof(ArgsVkSetScissor), alignof(VkRect2D))));
      } break;

      case Command::kVkSetStencilCompareMask: {
        auto& args =
            *reinterpret_cast<const ArgsSetStencilMaskReference*>(stream);
        dfn.vkCmdSetStencilCompareMask(command_buffer, args.face_mask,
                                       args.mask_reference);
      } break;

      case Command::kVkSetStencilReference: {
        auto& args =
            *reinterpret_cast<const ArgsSetStencilMaskReference*>(stream);
        dfn.vkCmdSetStencilReference(command_buffer, args.face_mask,
                                     args.mask_reference);
      } break;

      case Command::kVkSetStencilWriteMask: {
        auto& args =
            *reinterpret_cast<const ArgsSetStencilMaskReference*>(stream);
        dfn.vkCmdSetStencilWriteMask(command_buffer, args.face_mask,
                                     args.mask_reference);
      } break;

      case Command::kVkSetViewport: {
        auto& args = *reinterpret_cast<const ArgsVkSetViewport*>(stream);
        dfn.vkCmdSetViewport(
            command_buffer, args.first_viewport, args.viewport_count,
            reinterpret_cast<const VkViewport*>(
                reinterpret_cast<const uint8_t*>(stream) +
                xe::align(sizeof(ArgsVkSetViewport), alignof(VkViewport))));
      } break;

      case Command::kVkBeginDebugUtilsLabelEXT: {
        const ui::vulkan::VulkanInstance::Functions& ifn =
            command_processor_.GetVulkanDevice()
                ->vulkan_instance()
                ->functions();
        if (ifn.vkCmdBeginDebugUtilsLabelEXT) {
          auto& args = *reinterpret_cast<const ArgsVkDebugUtilsLabel*>(stream);
          const char* label_name = reinterpret_cast<const char*>(
              reinterpret_cast<const uint8_t*>(stream) +
              sizeof(ArgsVkDebugUtilsLabel));
          VkDebugUtilsLabelEXT label_info = {};
          label_info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
          label_info.pLabelName = label_name;
          ifn.vkCmdBeginDebugUtilsLabelEXT(command_buffer, &label_info);
        }
      } break;

      case Command::kVkEndDebugUtilsLabelEXT: {
        const ui::vulkan::VulkanInstance::Functions& ifn =
            command_processor_.GetVulkanDevice()
                ->vulkan_instance()
                ->functions();
        if (ifn.vkCmdEndDebugUtilsLabelEXT) {
          ifn.vkCmdEndDebugUtilsLabelEXT(command_buffer);
        }
      } break;

      case Command::kVkInsertDebugUtilsLabelEXT: {
        const ui::vulkan::VulkanInstance::Functions& ifn =
            command_processor_.GetVulkanDevice()
                ->vulkan_instance()
                ->functions();
        if (ifn.vkCmdInsertDebugUtilsLabelEXT) {
          auto& args = *reinterpret_cast<const ArgsVkDebugUtilsLabel*>(stream);
          const char* label_name = reinterpret_cast<const char*>(
              reinterpret_cast<const uint8_t*>(stream) +
              sizeof(ArgsVkDebugUtilsLabel));
          VkDebugUtilsLabelEXT label_info = {};
          label_info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
          label_info.pLabelName = label_name;
          ifn.vkCmdInsertDebugUtilsLabelEXT(command_buffer, &label_info);
        }
      } break;

      case Command::kXps360DispatchIndirect: {  // XPS360 cmaa2 case
        const auto& x =
            *reinterpret_cast<const ArgsXps360DispatchIndirect*>(stream);
        dfn.vkCmdDispatchIndirect(command_buffer, x.buffer, x.offset);
      } break;

      case Command::kXps360H4:  // XPS360 h4 case (taken below)
        break;

      case Command::kXps360Ss: {  // XPS360 ss d-replay
        xps360_7s_drop = !Xps360SsExecute(
            command_buffer, dfn.vkCmdBindPipeline,
            *reinterpret_cast<const Xps360SsBind*>(stream));
      } break;

      case Command::kXps360Uber: {  // XPS360 5u replay
        xps360_7s_drop = false;  // XPS360 7s uber
        Xps360UberExecute(
            command_buffer, *reinterpret_cast<const Xps360UberState*>(stream));
      } break;

      default:
        assert_unhandled_case(header.command);
        break;
    }

    if (xps360_h4::S().cur) {  // XPS360 h4 stamp
      namespace h4 = xps360_h4;
      h4::State& hs = h4::S();
      const uint64_t ctx =
          hs.label_kind == 2 ? (uint64_t(1) << 32) | hs.label_a
                             : uint64_t(hs.label_kind);
      switch (header.command) {
        case Command::kXps360H4: {
          const auto& x = *reinterpret_cast<const ArgsXps360H4*>(stream);
          hs.label_kind = x.kind;
          hs.label_a = x.a;
          hs.label_b = x.b;
          hs.label_count = x.count;
        } break;
        case Command::kVkBindPipeline: {
          const auto& x = *reinterpret_cast<const ArgsVkBindPipeline*>(stream);
          (x.pipeline_bind_point == VK_PIPELINE_BIND_POINT_COMPUTE
               ? hs.cs_pipe
               : hs.gfx_pipe) = uint64_t(uintptr_t(x.pipeline));
        } break;
        case Command::kVkDraw:
        case Command::kVkDrawIndexed: {
          const uint32_t cnt =
              header.command == Command::kVkDraw
                  ? reinterpret_cast<const ArgsVkDraw*>(stream)->vertex_count
                  : reinterpret_cast<const ArgsVkDrawIndexed*>(stream)
                        ->index_count;
          if (hs.label_kind == 1) {
            h4::Stamp(dfn, command_buffer, h4::kKDraw, hs.label_a, hs.label_b,
                      cnt);
            hs.label_kind = 0;
          } else {
            h4::Stamp(dfn, command_buffer, h4::kKEdgeDraw, hs.gfx_pipe, ctx,
                      cnt);
          }
        } break;
        case Command::kVkDispatch: {
          const auto& x = *reinterpret_cast<const ArgsVkDispatch*>(stream);
          h4::Stamp(dfn, command_buffer, h4::kKDispatch, hs.cs_pipe, ctx,
                    x.group_count_x * x.group_count_y * x.group_count_z);
        } break;
        case Command::kXps360DispatchIndirect:  // XPS360 cmaa2 h4 stamp
          h4::Stamp(dfn, command_buffer, h4::kKDispatch, hs.cs_pipe, ctx, 0);
          break;
        case Command::kVkCopyBuffer:
        case Command::kVkCopyBufferToImage:
        case Command::kVkCopyImage:
        case Command::kVkBlitImage:
        case Command::kVkFillBuffer:
          h4::Stamp(dfn, command_buffer, h4::kKCopy, uint64_t(header.command),
                    ctx, 1);
          break;
        case Command::kVkClearAttachments:
        case Command::kVkClearColorImage:
          h4::Stamp(dfn, command_buffer, h4::kKClear, uint64_t(header.command),
                    ctx, 1);
          break;
        case Command::kVkBeginRenderPass:
        case Command::kVkBeginRendering:
          h4::Stamp(dfn, command_buffer, h4::kKPassBegin,
                    uint64_t(header.command), 0, 1);
          break;
        case Command::kVkEndRenderPass:
        case Command::kVkEndRendering:
          h4::Stamp(dfn, command_buffer, h4::kKPassEnd,
                    uint64_t(header.command), 0, 1);
          break;
        case Command::kVkPipelineBarrier:
          h4::Stamp(dfn, command_buffer, h4::kKBarrier, 0, ctx, 1);
          break;
        default:
          break;
      }
    }

    stream += header.arguments_size_elements;
    stream_remaining -= header.arguments_size_elements;
  }
  --xps360_h4::S().depth;  // XPS360 h4 end
  if (xps360_h4_top) {
    xps360_h4::End();
  }
}

void DeferredCommandBuffer::CmdVkPipelineBarrier(
    VkPipelineStageFlags src_stage_mask, VkPipelineStageFlags dst_stage_mask,
    VkDependencyFlags dependency_flags, uint32_t memory_barrier_count,
    const VkMemoryBarrier* memory_barriers,
    uint32_t buffer_memory_barrier_count,
    const VkBufferMemoryBarrier* buffer_memory_barriers,
    uint32_t image_memory_barrier_count,
    const VkImageMemoryBarrier* image_memory_barriers) {
  size_t arguments_size = sizeof(ArgsVkPipelineBarrier);
  size_t memory_barriers_offset = 0;
  if (memory_barrier_count) {
    arguments_size = xe::align(arguments_size, alignof(VkMemoryBarrier));
    memory_barriers_offset = arguments_size;
    arguments_size += sizeof(VkMemoryBarrier) * memory_barrier_count;
  }
  size_t buffer_memory_barriers_offset = 0;
  if (buffer_memory_barrier_count) {
    arguments_size = xe::align(arguments_size, alignof(VkBufferMemoryBarrier));
    buffer_memory_barriers_offset = arguments_size;
    arguments_size +=
        sizeof(VkBufferMemoryBarrier) * buffer_memory_barrier_count;
  }
  size_t image_memory_barriers_offset = 0;
  if (image_memory_barrier_count) {
    arguments_size = xe::align(arguments_size, alignof(VkImageMemoryBarrier));
    image_memory_barriers_offset = arguments_size;
    arguments_size += sizeof(VkImageMemoryBarrier) * image_memory_barrier_count;
  }
  size_t sample_locations_offset = arguments_size;
  uint32_t sample_locations_info_count = 0;
  for (uint32_t i = 0; i < image_memory_barrier_count; ++i) {
    const auto* info = static_cast<const VkSampleLocationsInfoEXT*>(
        image_memory_barriers[i].pNext);
    if (!info) {
      continue;
    }
    assert_true(info->sType == VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT);
    assert_null(info->pNext);
    ++sample_locations_info_count;
    arguments_size =
        xe::align(arguments_size, alignof(ArgsSampleLocationsInfo));
    arguments_size += sizeof(ArgsSampleLocationsInfo);
    arguments_size = xe::align(arguments_size, alignof(VkSampleLocationEXT));
    arguments_size += sizeof(VkSampleLocationEXT) * info->sampleLocationsCount;
  }
  uint8_t* args_ptr = reinterpret_cast<uint8_t*>(
      WriteCommand(Command::kVkPipelineBarrier, arguments_size));
  auto& args = *reinterpret_cast<ArgsVkPipelineBarrier*>(args_ptr);
  args.src_stage_mask = src_stage_mask;
  args.dst_stage_mask = dst_stage_mask;
  args.dependency_flags = dependency_flags;
  args.memory_barrier_count = memory_barrier_count;
  args.buffer_memory_barrier_count = buffer_memory_barrier_count;
  args.image_memory_barrier_count = image_memory_barrier_count;
  args.sample_locations_info_count = sample_locations_info_count;
  if (memory_barrier_count) {
    std::memcpy(args_ptr + memory_barriers_offset, memory_barriers,
                sizeof(VkMemoryBarrier) * memory_barrier_count);
  }
  if (buffer_memory_barrier_count) {
    std::memcpy(args_ptr + buffer_memory_barriers_offset,
                buffer_memory_barriers,
                sizeof(VkBufferMemoryBarrier) * buffer_memory_barrier_count);
  }
  if (image_memory_barrier_count) {
    std::memcpy(args_ptr + image_memory_barriers_offset, image_memory_barriers,
                sizeof(VkImageMemoryBarrier) * image_memory_barrier_count);
  }
  for (uint32_t i = 0; i < image_memory_barrier_count; ++i) {
    const auto* info = static_cast<const VkSampleLocationsInfoEXT*>(
        image_memory_barriers[i].pNext);
    if (!info) {
      continue;
    }
    reinterpret_cast<VkImageMemoryBarrier*>(args_ptr +
                                            image_memory_barriers_offset)[i]
        .pNext = nullptr;
    sample_locations_offset =
        xe::align(sample_locations_offset, alignof(ArgsSampleLocationsInfo));
    auto& locations_args = *reinterpret_cast<ArgsSampleLocationsInfo*>(
        args_ptr + sample_locations_offset);
    locations_args.image_memory_barrier_index = i;
    locations_args.samples_per_pixel = info->sampleLocationsPerPixel;
    locations_args.grid_size = info->sampleLocationGridSize;
    locations_args.count = info->sampleLocationsCount;
    sample_locations_offset += sizeof(ArgsSampleLocationsInfo);
    sample_locations_offset =
        xe::align(sample_locations_offset, alignof(VkSampleLocationEXT));
    std::memcpy(args_ptr + sample_locations_offset, info->pSampleLocations,
                sizeof(VkSampleLocationEXT) * info->sampleLocationsCount);
    sample_locations_offset +=
        sizeof(VkSampleLocationEXT) * info->sampleLocationsCount;
  }
}

void DeferredCommandBuffer::CmdVkBeginRendering(
    const VkRenderingInfo* rendering_info) {
  assert_null(rendering_info->pNext);

  size_t arguments_size = xe::align(sizeof(ArgsVkBeginRendering),
                                    alignof(VkRenderingAttachmentInfo));
  size_t color_attachments_offset = arguments_size;
  arguments_size +=
      sizeof(VkRenderingAttachmentInfo) * rendering_info->colorAttachmentCount;
  size_t depth_attachment_offset = arguments_size;
  if (rendering_info->pDepthAttachment) {
    arguments_size += sizeof(VkRenderingAttachmentInfo);
  }
  size_t stencil_attachment_offset = arguments_size;
  if (rendering_info->pStencilAttachment) {
    arguments_size += sizeof(VkRenderingAttachmentInfo);
  }

  uint8_t* args_ptr = reinterpret_cast<uint8_t*>(
      WriteCommand(Command::kVkBeginRendering, arguments_size));
  auto& args = *reinterpret_cast<ArgsVkBeginRendering*>(args_ptr);
  args.flags = rendering_info->flags;
  args.render_area = rendering_info->renderArea;
  args.layer_count = rendering_info->layerCount;
  args.view_mask = rendering_info->viewMask;
  args.color_attachment_count = rendering_info->colorAttachmentCount;
  args.has_depth_attachment = rendering_info->pDepthAttachment != nullptr;
  args.has_stencil_attachment = rendering_info->pStencilAttachment != nullptr;

  if (rendering_info->colorAttachmentCount) {
    std::memcpy(args_ptr + color_attachments_offset,
                rendering_info->pColorAttachments,
                sizeof(VkRenderingAttachmentInfo) *
                    rendering_info->colorAttachmentCount);
  }
  if (rendering_info->pDepthAttachment) {
    std::memcpy(args_ptr + depth_attachment_offset,
                rendering_info->pDepthAttachment,
                sizeof(VkRenderingAttachmentInfo));
  }
  if (rendering_info->pStencilAttachment) {
    std::memcpy(args_ptr + stencil_attachment_offset,
                rendering_info->pStencilAttachment,
                sizeof(VkRenderingAttachmentInfo));
  }
}

void* DeferredCommandBuffer::WriteCommand(Command command,
                                          size_t arguments_size_bytes) {
  size_t arguments_size_elements =
      (arguments_size_bytes + sizeof(uintmax_t) - 1) / sizeof(uintmax_t);
  size_t offset;
  if (xps360_cursor_) {  // XPS360 xd1 c-write
    offset = xps360_used_;
    const size_t end =
        offset + kCommandHeaderSizeElements + arguments_size_elements;
    if (end > command_stream_.size()) {
      // Doubling, and the reserved capacity right away.
      command_stream_.resize(std::max(
          end, std::max(command_stream_.size() * 2, command_stream_.capacity())));
      ++xps360_xd_grows_;
    }
    xps360_used_ = end;
    ++xps360_xd_commands_;
    xps360_xd_words_ += end - offset;
  } else {
    offset = command_stream_.size();
    command_stream_.resize(offset + kCommandHeaderSizeElements +
                           arguments_size_elements);
  }
  CommandHeader& header =
      *reinterpret_cast<CommandHeader*>(command_stream_.data() + offset);
  header.command = command;
  header.arguments_size_elements = uint32_t(arguments_size_elements);
  return command_stream_.data() + (offset + kCommandHeaderSizeElements);
}

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe
