/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * GDFX (Xbox 360 .iso) images read with pread on the PS5.                     *
 *                                                                            *
 * Edge maps the whole image (MappedMemory::Open) and walks it by pointer.    *
 * A 7-9 GB file mapping freezes the console, so on the PS5 nothing maps the  *
 * image: the partition header, each directory and each file read go through  *
 * pread on one fd (no shared file position, so any thread may read).          *
 * Header-only, PS5 only (patch 3k in tools/patch_src_ps5.py).                *
 ******************************************************************************
 */

#ifndef XENIA_VFS_GDFX_PREAD_PS5_H_
#define XENIA_VFS_GDFX_PREAD_PS5_H_

#include "xenia/base/platform.h"

#if XE_PLATFORM_PS5

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

#include "xenia/base/mapped_memory.h"
#include "xenia/base/memory.h"
#include "xenia/vfs/gdfx_util.h"

namespace xe {
namespace vfs {

// One open image file. Reads are pread, safe from many threads at once.
class GdfxImageFd {
 public:
  static std::unique_ptr<GdfxImageFd> Open(const std::filesystem::path& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
      return nullptr;
    }
    struct stat st;
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
      ::close(fd);
      return nullptr;
    }
    return std::unique_ptr<GdfxImageFd>(
        new GdfxImageFd(fd, uint64_t(st.st_size)));
  }

  ~GdfxImageFd() {
    if (fd_ >= 0) {
      ::close(fd_);
    }
  }
  GdfxImageFd(const GdfxImageFd&) = delete;
  GdfxImageFd& operator=(const GdfxImageFd&) = delete;

  uint64_t size() const { return size_; }

  // Reads exactly |length| bytes at |offset|; false past the end or on error.
  bool ReadAt(uint64_t offset, void* dst, size_t length) const {
    if (offset > size_ || size_ - offset < length) {
      return false;
    }
    auto out = static_cast<uint8_t*>(dst);
    while (length) {
      ssize_t n = ::pread(fd_, out, length, off_t(offset));
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        return false;
      }
      if (n == 0) {
        return false;
      }
      out += n;
      offset += uint64_t(n);
      length -= size_t(n);
    }
    return true;
  }

  bool ReadVector(uint64_t offset, size_t length,
                  std::vector<uint8_t>* out) const {
    out->resize(length);
    return !length || ReadAt(offset, out->data(), length);
  }

  // GdfxFindPartition with reads of only the sector-32 header.
  std::optional<GdfxPartitionInfo> FindPartition() const {
    for (size_t offset : kGdfxLikelyOffsets) {
      const uint64_t sector32_offset = offset + (32 * kGdfxSectorSize);
      uint8_t header[28];
      if (!ReadAt(sector32_offset, header, sizeof(header))) {
        continue;
      }
      if (std::memcmp(header, kGdfxMagic, kGdfxMagicSize) != 0) {
        continue;
      }
      uint32_t root_sector = xe::load<uint32_t>(header + 20);
      uint32_t root_size = xe::load<uint32_t>(header + 24);
      if (root_size < 13 || root_size > 32 * 1024 * 1024) {
        continue;
      }
      return GdfxPartitionInfo{offset, root_sector, root_size};
    }
    return std::nullopt;
  }

  // GdfxFindFile: the root directory is read into a buffer and searched.
  std::optional<GdfxFileLocation> FindRootFile(
      const GdfxPartitionInfo& partition, const char* filename) const {
    const uint64_t root_offset =
        partition.game_offset +
        uint64_t(partition.root_sector) * kGdfxSectorSize;
    std::vector<uint8_t> root;
    if (!ReadVector(root_offset, partition.root_size, &root)) {
      return std::nullopt;
    }
    // The search only passes the image pointer through, it never reads it.
    return detail::GdfxFindFileInDirectory(
        nullptr, 0, partition.game_offset, root.data(), root.size(), 0,
        filename, std::strlen(filename), 0);
  }

  // The file's bytes, or nothing if it lies outside the image.
  bool ReadLocation(const GdfxFileLocation& location,
                    std::vector<uint8_t>* out) const {
    return ReadVector(location.offset, location.length, out);
  }

 private:
  GdfxImageFd(int fd, uint64_t size) : fd_(fd), size_(size) {}

  int fd_ = -1;
  uint64_t size_ = 0;
};

// FindXboxOriginalXbe without a mapping: an original Xbox disc has
// default.xbe and no default.xex in its root.
inline std::optional<GdfxFileLocation> GdfxPreadFindXboxOriginalXbe(
    const GdfxImageFd& image) {
  auto partition = image.FindPartition();
  if (!partition || image.FindRootFile(*partition, "default.xex")) {
    return std::nullopt;
  }
  auto location = image.FindRootFile(*partition, "default.xbe");
  if (!location || location->offset > image.size() ||
      image.size() - location->offset < location->length) {
    return std::nullopt;
  }
  return location;
}

// MappedMemory over a heap buffer, for OpenMapped on disc entries.
class GdfxHeapMappedMemory : public MappedMemory {
 public:
  explicit GdfxHeapMappedMemory(size_t size)
      : buffer_(new (std::nothrow) uint8_t[size ? size : 1]) {
    data_ = buffer_.get();
    size_ = buffer_ ? size : 0;
  }
  bool ok() const { return buffer_ != nullptr; }
  void Close(uint64_t truncate_size = 0) override {
    buffer_.reset();
    data_ = nullptr;
    size_ = 0;
  }

 private:
  std::unique_ptr<uint8_t[]> buffer_;
};

}  // namespace vfs
}  // namespace xe

#endif  // XE_PLATFORM_PS5

#endif  // XENIA_VFS_GDFX_PREAD_PS5_H_
