/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/vfs/devices/disc_image_device.h"

#include "xenia/base/literals.h"
#include "xenia/base/logging.h"
#include "xenia/base/math.h"
#include "xenia/vfs/devices/disc_image_entry.h"
#include "xenia/vfs/gdfx_util.h"

namespace xe {
namespace vfs {

using namespace xe::literals;

DiscImageDevice::DiscImageDevice(const std::string_view mount_path,
                                 const std::filesystem::path& host_path)
    : Device(mount_path), name_("GDFX"), host_path_(host_path) {}

DiscImageDevice::~DiscImageDevice() = default;

bool DiscImageDevice::Initialize() {
#if XE_PLATFORM_PS5
  // XPS360 3k: mapping a 7-9 GB image freezes the PS5. Keep an fd and pread
  // the header, the directories and (later) the file data.
  image_ = GdfxImageFd::Open(host_path_);
  if (!image_) {
    XELOGE("Disc image could not be opened");
    return false;
  }
  XELOGFS("DiscImageDevice::Initialize (pread)");

  ParseState state = {0};
  state.ptr = nullptr;
  state.size = size_t(image_->size());
  auto result = Verify(&state);
  if (result != Error::kSuccess) {
    XELOGE("Failed to verify disc image header: {}",
           static_cast<int32_t>(result));
    image_.reset();
    return false;
  }

  std::vector<uint8_t> root;
  if (!image_->ReadVector(state.root_offset, state.root_size, &root)) {
    XELOGE("Failed to read the GDFX root directory");
    image_.reset();
    return false;
  }
  state.dir_size = root.size();
  result = ReadAllEntries(&state, root.data());
  if (result != Error::kSuccess) {
    XELOGE("Failed to read all GDFX entries: {}", static_cast<int32_t>(result));
    image_.reset();
    return false;
  }
  XELOGI("XPS360 3k: disc image {} MiB, game partition at {:X}, read with pread",
         state.size >> 20, state.game_offset);
  return true;
#else
  mmap_ = MappedMemory::Open(host_path_, MappedMemory::Mode::kRead);
  if (!mmap_) {
    XELOGE("Disc image could not be mapped");
    return false;
  } else {
    XELOGFS("DiscImageDevice::Initialize");
  }

  ParseState state = {0};
  state.ptr = mmap_->data();
  state.size = mmap_->size();
  auto result = Verify(&state);
  if (result != Error::kSuccess) {
    XELOGE("Failed to verify disc image header: {}",
           static_cast<int32_t>(result));
    return false;
  }

  result = ReadAllEntries(&state, state.ptr + state.root_offset);
  if (result != Error::kSuccess) {
    XELOGE("Failed to read all GDFX entries: {}", static_cast<int32_t>(result));
    return false;
  }

  return true;
#endif  // XPS360 3k
}

void DiscImageDevice::Dump(StringBuffer* string_buffer) {
  auto global_lock = global_critical_region_.Acquire();
  root_entry_->Dump(string_buffer, 0);
}

Entry* DiscImageDevice::ResolvePath(const std::string_view path) {
  // The filesystem will have stripped our prefix off already, so the path will
  // be in the form:
  // some\PATH.foo
  XELOGFS("DiscImageDevice::ResolvePath({})", path);
  return root_entry_->ResolvePath(path);
}

DiscImageDevice::Error DiscImageDevice::Verify(ParseState* state) {
  // Use shared GDFX utility to find the game partition.
#if XE_PLATFORM_PS5
  auto partition = image_->FindPartition();  // XPS360 3k
#else
  auto partition = GdfxFindPartition(state->ptr, state->size);
#endif
  if (!partition) {
    return Error::kErrorFileMismatch;
  }

  state->game_offset = partition->game_offset;
  state->root_sector = partition->root_sector;
  state->root_size = partition->root_size;
  state->root_offset =
      state->game_offset + (state->root_sector * kGdfxSectorSize);

  return Error::kSuccess;
}

bool DiscImageDevice::VerifyMagic(ParseState* state, size_t offset) {
#if XE_PLATFORM_PS5
  // XPS360 3k: no image pointer on the PS5.
  uint8_t magic[kGdfxMagicSize];
  return image_ && image_->ReadAt(offset, magic, sizeof(magic)) &&
         std::memcmp(magic, kGdfxMagic, kGdfxMagicSize) == 0;
#else
  return GdfxVerifyMagic(state->ptr, state->size, offset);
#endif
}

DiscImageDevice::Error DiscImageDevice::ReadAllEntries(
    ParseState* state, const uint8_t* root_buffer) {
  auto root_entry = new DiscImageEntry(this, nullptr, "", mmap_.get());
  root_entry->attributes_ = kFileAttributeDirectory;
  root_entry_ = std::unique_ptr<Entry>(root_entry);

  if (!ReadEntry(state, root_buffer, 0, root_entry)) {
    return Error::kErrorOutOfMemory;
  }

  return Error::kSuccess;
}

bool DiscImageDevice::ReadEntry(ParseState* state, const uint8_t* buffer,
                                uint32_t entry_ordinal,
                                DiscImageEntry* parent) {
#if XE_PLATFORM_PS5
  // XPS360 3k: each directory is a buffer of its own size; an entry outside
  // it means a damaged image (with the mapping it read the next sectors).
  {
    const size_t at = size_t(entry_ordinal) * 4;
    if (at + 2 > state->dir_size ||
        (xe::load<uint16_t>(buffer + at) != kGdfxPaddingOffset &&
         (at + 14 > state->dir_size ||
          at + 14 + buffer[at + 13] > state->dir_size))) {
      XELOGE("GDFX entry {} outside its directory ({} bytes)", entry_ordinal,
             state->dir_size);
      return false;
    }
  }
#endif
  const uint8_t* p = buffer + (entry_ordinal * 4);

  uint16_t node_l = xe::load<uint16_t>(p + 0);
  uint16_t node_r = xe::load<uint16_t>(p + 2);
  size_t sector = xe::load<uint32_t>(p + 4);
  size_t length = xe::load<uint32_t>(p + 8);
  uint8_t attributes = xe::load<uint8_t>(p + 12);
  uint8_t name_length = xe::load<uint8_t>(p + 13);
  auto name_buffer = reinterpret_cast<const char*>(p + 14);

  if (node_l == kGdfxPaddingOffset) {
    const uint32_t padded_ordinal = GdfxPaddedEntryOrdinal(entry_ordinal);
    return !padded_ordinal || ReadEntry(state, buffer, padded_ordinal, parent);
  }

  if (node_l && !ReadEntry(state, buffer, node_l, parent)) {
    return false;
  }

  // Filename is stored as Windows-1252, convert it to UTF-8.
  auto ansi_name = std::string(name_buffer, name_length);
  auto name = xe::win1252_to_utf8(ansi_name);

  auto entry = DiscImageEntry::Create(this, parent, name, mmap_.get());
  entry->attributes_ = attributes | kFileAttributeReadOnly;
  entry->size_ = length;
  entry->allocation_size_ = xe::round_up(length, bytes_per_sector());

  // Set to January 1, 1970 (UTC) in 100-nanosecond intervals
  entry->create_timestamp_ = 10000 * 11644473600000LL;
  entry->access_timestamp_ = 10000 * 11644473600000LL;
  entry->write_timestamp_ = 10000 * 11644473600000LL;

  if (attributes & kFileAttributeDirectory) {
    // Folder.
    entry->data_offset_ = 0;
    entry->data_size_ = 0;
    if (length) {
      // Not a leaf - read in children.
      if (state->size < state->game_offset + (sector * kGdfxSectorSize)) {
        // Out of bounds read.
        return false;
      }
#if XE_PLATFORM_PS5
      // XPS360 3k: read the child list into its own buffer (whole sectors
      // when the image has them), parse it, drop it.
      if (length > 32 * 1024 * 1024) {
        return false;
      }
      const uint64_t folder_offset =
          uint64_t(state->game_offset) + uint64_t(sector) * kGdfxSectorSize;
      size_t folder_size = xe::round_up(length, kGdfxSectorSize);
      if (folder_offset + folder_size > state->size) {
        folder_size = length;
      }
      std::vector<uint8_t> folder;
      if (!image_->ReadVector(folder_offset, folder_size, &folder)) {
        return false;
      }
      const size_t parent_dir_size = state->dir_size;
      state->dir_size = folder.size();
      const bool children_ok = ReadEntry(state, folder.data(), 0, entry.get());
      state->dir_size = parent_dir_size;
      if (!children_ok) {
        return false;
      }
#else
      // Read child list.
      uint8_t* folder_ptr =
          state->ptr + state->game_offset + (sector * kGdfxSectorSize);
      if (!ReadEntry(state, folder_ptr, 0, entry.get())) {
        return false;
      }
#endif
    }
  } else {
    // File.
    entry->data_offset_ = state->game_offset + (sector * kGdfxSectorSize);
    entry->data_size_ = length;
  }

  // Add to parent.
  parent->children_.emplace_back(std::move(entry));

  // Read next file in the list.
  if (node_r && !ReadEntry(state, buffer, node_r, parent)) {
    return false;
  }

  return true;
}

}  // namespace vfs
}  // namespace xe
