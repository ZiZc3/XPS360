/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2013 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/vfs/devices/disc_image_file.h"

#include "xenia/base/logging.h"
#include "xenia/vfs/devices/disc_image_entry.h"
#include "xenia/vfs/devices/disc_image_device.h"  // XPS360 3k
namespace xe {
namespace vfs {

DiscImageFile::DiscImageFile(uint32_t file_access, DiscImageEntry* entry)
    : File(file_access, entry), entry_(entry) {}

DiscImageFile::~DiscImageFile() = default;

void DiscImageFile::Destroy() { delete this; }

X_STATUS DiscImageFile::ReadSync(std::span<uint8_t> buffer, size_t byte_offset,
                                 size_t* out_bytes_read) {
  if (byte_offset >= entry_->size()) {
    return X_STATUS_END_OF_FILE;
  }

#if XE_PLATFORM_PS5
  // XPS360 3k: pread from the device's fd (no shared position, so the
  // XFile I/O threads can read at once).
  auto device = static_cast<DiscImageDevice*>(entry_->device());
  const uint64_t image_size = device->image_size();
  if (entry_->data_offset() >= image_size) {
    xe::FatalError("This ISO image is corrupted and cannot be played.");
    return X_STATUS_END_OF_FILE;
  }

  size_t real_offset = entry_->data_offset() + byte_offset;
  size_t real_length =
      std::min(buffer.size(), entry_->data_size() - byte_offset);
  if (real_offset >= image_size) {
    *out_bytes_read = 0;
    return X_STATUS_END_OF_FILE;
  }
  // A cut-short image: give what is there.
  real_length = size_t(std::min<uint64_t>(real_length, image_size - real_offset));
  if (!device->ReadAt(real_offset, buffer.data(), real_length)) {
    XELOGE("XPS360 3k: disc read failed at {:X} ({} bytes)", real_offset,
           real_length);
    *out_bytes_read = 0;
    return X_STATUS_UNSUCCESSFUL;
  }
  *out_bytes_read = real_length;
  return X_STATUS_SUCCESS;
#else
  if (entry_->data_offset() >= entry_->mmap()->size()) {
    xe::FatalError("This ISO image is corrupted and cannot be played.");
    return X_STATUS_END_OF_FILE;
  }

  size_t real_offset = entry_->data_offset() + byte_offset;
  size_t real_length =
      std::min(buffer.size(), entry_->data_size() - byte_offset);
  std::memcpy(buffer.data(), entry_->mmap()->data() + real_offset, real_length);
  *out_bytes_read = real_length;
  return X_STATUS_SUCCESS;
#endif
}

}  // namespace vfs
}  // namespace xe
