// XPS360 7e: Edge's storage-timing model, measured, plus the drive guard (see
// base/xps360_7e.h). Included by vfs/device.cc inside namespace xe::vfs, after
// the model's constants. DriveTiming::Reserve calls Book() with the model's
// own numbers, under its device lock.
//
// Meter, every 10 s with any request ("XPS360 7e drive model"): requests,
// seeks, MB, MB read again (64 KiB chunks seen before this launch), the
// model's own cost vs the time requests spent booked behind others, the
// longest wait, synchronous parks (xps360_7e.h SyncPark), host read time
// (kernel/xps360_6m.inc), guard state; launch totals.
// Requests that would complete >= ps5_7e_drive_queue_ms from now are named
// (first 24, "XPS360 7e drive wait").

namespace x7e_drive {

struct Totals {
  uint64_t reqs = 0, seeks = 0, bytes = 0, reread = 0;
  double own_ms = 0.0, queue_ms = 0.0, max_wait_ms = 0.0, max_own_ms = 0.0,
         max_queue_ms = 0.0;
  uint32_t max_bytes = 0;
  void Add(uint64_t length, bool seek, uint64_t again, double own,
           double queue) {
    ++reqs;
    seeks += seek;
    bytes += length;
    reread += again;
    own_ms += own;
    queue_ms += queue;
    if (own + queue > max_wait_ms) {
      max_wait_ms = own + queue;
      max_own_ms = own;
      max_queue_ms = queue;
      max_bytes = uint32_t(std::min<uint64_t>(length, UINT32_MAX));
    }
  }
};

static std::mutex s_lock;
static Totals s_win, s_launch;
static double s_last_log_ms = 0.0;
static uint32_t s_wait_lines = 0;
// 2 Mi bits: (entry, 64 KiB chunk) hashed; a set bit = read before.
static uint64_t s_seen[(1u << 21) / 64];

static uint64_t CountReread(const Entry* entry, uint64_t offset,
                            size_t length) {
  if (!length) {
    return 0;
  }
  uint64_t again = 0;
  const uint64_t first = offset >> 16, last = (offset + length - 1) >> 16;
  const uint64_t salt = uint64_t(reinterpret_cast<uintptr_t>(entry)) *
                        0x9E3779B97F4A7C15ull;
  for (uint64_t c = first; c <= last && c < first + 1024; ++c) {
    uint64_t h = (c * 0xC2B2AE3D27D4EB4Full) ^ salt;
    h ^= h >> 29;
    const uint32_t bit = uint32_t(h) & ((1u << 21) - 1);
    uint64_t& word = s_seen[bit >> 6];
    const uint64_t mask = 1ull << (bit & 63);
    if (word & mask) {
      const uint64_t lo = std::max(offset, c << 16);
      const uint64_t hi = std::min(offset + length, (c + 1) << 16);
      again += hi - lo;
    } else {
      word |= mask;
    }
  }
  return again;
}

// Returns the completion millisecond Reserve hands back.
static uint64_t Book(const Entry* entry, uint64_t offset, size_t length,
                     bool seek, double now, double start, double own,
                     double model_end) {
  const double queue = std::max(0.0, start - now);
  const bool guard = cvars::ps5_7e_drive_guard &&
                     xe::x7e::guard_engaged.load(std::memory_order_relaxed);
  const double end = guard ? now + own : model_end;
  xe::x7e::DriveReq& req = xe::x7e::tl_last;
  req.own_ms = own;
  req.queue_ms = guard ? 0.0 : queue;
  req.bytes = uint32_t(std::min<size_t>(length, UINT32_MAX));
  req.valid = true;

  std::lock_guard<std::mutex> lock(s_lock);
  const uint64_t again = CountReread(entry, offset, length);
  s_win.Add(length, seek, again, own, queue);
  s_launch.Add(length, seek, again, own, queue);
  const double limit = double(cvars::ps5_7e_drive_queue_ms);
  if (end - now >= limit && s_wait_lines < 24) {
    ++s_wait_lines;
    XELOGI(
        "XPS360 7e drive wait: {} KB of '{}' at {:X}: completes in {:.1f} ms "
        "(own cost {:.1f} ms{}, booked {:.1f} ms behind other requests){}",
        length >> 10, entry ? entry->name() : std::string("?"), offset,
        end - now, own, seek ? " incl. a seek" : "", queue,
        guard ? "; guard engaged: not queued" : "");
  }
  if (!s_last_log_ms) {
    s_last_log_ms = now;
  } else if (now - s_last_log_ms >= 10000.0) {
    namespace x = xe::x7e;
    const double secs = (now - s_last_log_ms) / 1000.0;
    s_last_log_ms = now;
    const uint64_t parks = x::park_count.exchange(0, std::memory_order_relaxed);
    const uint64_t park_us = x::park_us.exchange(0, std::memory_order_relaxed);
    const uint64_t park_max = x::park_max_us.exchange(0, std::memory_order_relaxed);
    const uint64_t park_q = x::park_queue_us.exchange(0, std::memory_order_relaxed);
    const uint64_t hreads = x::host_reads.exchange(0, std::memory_order_relaxed);
    const uint64_t hbytes = x::host_read_bytes.exchange(0, std::memory_order_relaxed);
    const uint64_t hus = x::host_read_us.exchange(0, std::memory_order_relaxed);
    const uint64_t hmax = x::host_read_max_us.exchange(0, std::memory_order_relaxed);
    XELOGI(
        "XPS360 7e drive model ({:.0f} s): {} requests ({} seeks), {:.1f} MB "
        "(read before {:.1f} MB), own cost {:.0f} ms, booked behind other "
        "requests {:.0f} ms, longest {:.1f} ms ({} KB: own {:.1f} + queue "
        "{:.1f}); synchronous parks {} ({:.0f} ms, {:.0f} ms of it queue, "
        "longest {:.1f} ms); host reads {} ({:.1f} MB, {:.0f} ms, longest "
        "{:.1f} ms); guard {}; launch: {} requests, {:.0f} MB, read before "
        "{:.0f} MB, own {:.1f} s, queue {:.1f} s",
        secs, s_win.reqs, s_win.seeks, s_win.bytes / 1048576.0,
        s_win.reread / 1048576.0, s_win.own_ms, s_win.queue_ms,
        s_win.max_wait_ms, s_win.max_bytes >> 10, s_win.max_own_ms,
        s_win.max_queue_ms, parks, park_us / 1000.0, park_q / 1000.0,
        park_max / 1000.0, hreads, hbytes / 1048576.0, hus / 1000.0,
        hmax / 1000.0,
        !cvars::ps5_7e_drive_guard
            ? "off"
            : (guard ? "engaged" : "armed (not engaged)"),
        s_launch.reqs, s_launch.bytes / 1048576.0, s_launch.reread / 1048576.0,
        s_launch.own_ms / 1000.0, s_launch.queue_ms / 1000.0);
    s_win = Totals{};
  }
  return uint64_t(end);
}

}  // namespace x7e_drive
