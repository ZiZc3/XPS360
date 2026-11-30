// XPS360 6p: file writes through the un-throttled write helper (xps360-writer).
//
// The PS5 slows an app's file writes after ~1 GB a launch (each write then
// sleeps 0.1-0.9 s in the kernel: Halo 3's cache partitions, GTA IV's
// streaming cache, the w3pack, VkPipelineCache saves). The helper is a payload
// (tools/writer/xps360_writer.c) streamed to the payload loader (elfldr, port
// 9021) at start-up; it runs outside the sandbox and is not slowed. Writes are
// synchronous request/reply on a loopback socket: when a call returns, the
// bytes are in the kernel's page cache of the same file, so every later read
// through the app's own descriptor sees them (no overlay, no barrier), and the
// order of writes is the order of the calls. Every failure falls back to the
// app's own descriptor (same bytes, same order); with no loader the helper is
// never used. Implementation: xps360_writer_ps5.inc (built into
// filesystem_posix.cc).
#ifndef XENIA_BASE_XPS360_WRITER_H_
#define XENIA_BASE_XPS360_WRITER_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <sys/types.h>

namespace xps360::writer {

// Two helper processes: guest file writes never queue behind a big cache save.
enum Lane : int { kGuest = 0, kCaches = 1 };

// Loads the helpers (background thread). Once per process; ps5_6p_writer off
// = never. Before it finishes, writes go through the app.
void Start();

// One file written through the helper. Keep one per open app descriptor.
// Several guest threads may write one file: the fields are atomic.
struct File {
  std::atomic<int> token{0};  // helper handle ((lane + 1) << 16 | handle)
  std::atomic<bool> refused{false};  // never try the helper for it again
  std::atomic<bool> app_dirty{false};  // a byte went through the app's fd
  // XPS360 6z: write coalescing (detector window + the engaged gather).
  std::atomic<void*> x6z{nullptr};
  uint64_t x6z_win_ns = 0;
  uint32_t x6z_n = 0;
  uint64_t x6z_bytes = 0;
  // XPS360 7a: write-behind (detector window + engaged flag).
  std::atomic<bool> x7a_on{false};
  uint64_t x7a_win_ns = 0;
  uint32_t x7a_n = 0;
  uint64_t x7a_ns = 0;
};

// pwrite(fd, p, n, off) for a file at `path` (absolute). Uses the helper when
// it is up and the path is under /data/xps360/, else the app's pwrite.
// Returns the pwrite result (bytes, or -1 with errno). Metered.
ssize_t PWrite(File* f, int lane, const char* path, int fd, const void* p,
               size_t n, uint64_t off);
// ftruncate / fsync with the same routing (fsync: helper and/or app,
// whichever wrote). Return 0 or -1.
int Truncate(File* f, int fd, uint64_t size);
int Fsync(File* f, int fd);
// Before the app descriptor closes: drops the helper's handle.
void Close(File* f);
// XPS360 6z: before a read / a size or directory query: bytes gathered by
// write coalescing for that file land in it first.
// FlushPending(path): that file (a directory or nullptr: all files).
// pread with coalesced / queued (7a) bytes of that range included.
ssize_t PRead(File* f, int fd, void* buf, size_t n, uint64_t off);
void FlushPending(const char* path);

// Whole file: open/create + truncate (app), write (helper or app), optional
// fsync, close. False with errno on failure.
bool WriteWholeFile(const char* path, const void* p, size_t n, bool sync,
                    int lane = kCaches);

}  // namespace xps360::writer

#endif  // XENIA_BASE_XPS360_WRITER_H_
