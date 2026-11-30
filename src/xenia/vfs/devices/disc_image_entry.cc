/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/vfs/devices/disc_image_entry.h"

#include "xenia/base/math.h"
#include "xenia/vfs/devices/disc_image_file.h"
#include "xenia/vfs/devices/disc_image_device.h"  // XPS360 3k

namespace xe {
namespace vfs {

DiscImageEntry::DiscImageEntry(Device* device, Entry* parent,
                               const std::string_view path, MappedMemory* mmap)
    : Entry(device, parent, path),
      mmap_(mmap),
      data_offset_(0),
      data_size_(0) {}

DiscImageEntry::~DiscImageEntry() = default;

std::unique_ptr<DiscImageEntry> DiscImageEntry::Create(
    Device* device, Entry* parent, const std::string_view name,
    MappedMemory* mmap) {
  auto path = xe::utf8::join_guest_paths(parent->path(), name);
  auto entry = std::make_unique<DiscImageEntry>(device, parent, path, mmap);
  return std::move(entry);
}

X_STATUS DiscImageEntry::Open(uint32_t desired_access, File** out_file) {
  *out_file = new DiscImageFile(desired_access, this);
  return X_STATUS_SUCCESS;
}

std::unique_ptr<MappedMemory> DiscImageEntry::OpenMapped(
    MappedMemory::Mode mode, size_t offset, size_t length) {
  if (mode != MappedMemory::Mode::kRead) {
    // Only allow reads.
    return nullptr;
  }

#if XE_PLATFORM_PS5
  // XPS360 3k: a heap copy read with pread instead of a slice of the image.
  if (offset > data_size_) {
    return nullptr;
  }
  size_t real_length = data_size_ - offset;
  if (length) {
    real_length = std::min(length, real_length);
  }
  auto heap = std::make_unique<GdfxHeapMappedMemory>(real_length);
  if (!heap->ok() ||
      !static_cast<DiscImageDevice*>(device())->ReadAt(
          data_offset_ + offset, heap->data(), real_length)) {
    return nullptr;
  }
  return heap;
#else
  size_t real_offset = data_offset_ + offset;
  size_t real_length = length ? std::min(length, data_size_) : data_size_;
  return mmap_->Slice(real_offset, real_length);
#endif
}

bool DiscImageEntry::DeleteEntryInternal(Entry* entry) { return false; }
}  // namespace vfs
}  // namespace xe
