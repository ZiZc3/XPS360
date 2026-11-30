// XPS360 6p: the app side of the write helper (see xps360_writer.h).
// Included at the end of filesystem_posix.cc (xenia-base), global scope.
//
// From XPSemu's wbwriter client (ps5/src/wbwriter_client.c, patches 307/308/
// 308b, same author): the elfldr socket plumbing, TCP_NODELAY (Nagle +
// delayed ACK stalled the 24-byte replies 40-200 ms), fail-soft fallback, and
// fsync of the app descriptor only when a byte went through it (308b). The
// keep-the-socket-and-speak-a-protocol design is adapted from ProsperoEden
// (BlackBearReloaded), GPL-3.0-or-later.

#include <fcntl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <mutex>
#include <string>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <thread>
#include <vector>

#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/xps360_writer.h"
#include "xenia/base/xps360_writer_proto.h"

DEFINE_bool(ps5_6p_writer, true,
            "XPS360 6p: file writes (guest HDD/cache/saves, w3pack, pipeline "
            "caches, manifests) go through the un-throttled write helper "
            "(xps360-writer.elf via the payload loader on port 9021).",
            "XPS360");
DEFINE_bool(ps5_6p_write_meter, true,
            "XPS360 6p: log the file writes once a second while there are "
            "any (MB through the helper / the app, write-wait avg and max).",
            "XPS360");
// XPS360 6z: write coalescing. Every PS5 file write costs ~0.7 ms plus
// ~60 us per KiB, through the app or the helper alike. A game that writes a
// file in tiny pieces (Asura's Wrath at New Game: ~1,350 writes of ~37 bytes
// in a row) froze its guest 1.2-1.5 s. Detector: when one open file gets
// ps5_6z_coalesce_writes small writes (<= ps5_6z_coalesce_bytes) within a
// second, that file's small writes are gathered in memory and written as
// one call (on a gap, 256 KiB, any read/size query/flush/truncate/close or
// any other write in the process, and at most ps5_6z_coalesce_age_ms later).
// Files with normal writes never engage it.
DEFINE_bool(ps5_6z_coalesce, true,
            "XPS360 6z: gather a file's tiny writes into one write once the "
            "file is seen getting many of them (detector, per open file).",
            "XPS360");
DEFINE_uint32(ps5_6z_coalesce_writes, 1,  // 6z2 (user 2026-11-19): general, every file from its first small write
              "XPS360 6z: small writes to one open file within 1 s that "
              "engage coalescing for it.",
              "XPS360");
DEFINE_uint32(ps5_6z_coalesce_bytes, 4096,
              "XPS360 6z: largest write that counts as small / is gathered.",
              "XPS360");
DEFINE_uint32(ps5_6z_coalesce_age_ms, 20,
              "XPS360 6z: gathered bytes are written at most this long after "
              "the first of them.",
              "XPS360");

// XPS360 7a: write-behind. A big write costs ~0.7 ms + ~52 us per KiB on the
// PS5 (Halo 3's 64 KiB cache writes: 4 ms each, its loading thread busy
// writing ~1 s of every second at level loads). Detector: a guest file whose
// big writes (>= ps5_7a_min_bytes) took >= ps5_7a_engage_ms of the writer's
// time within one second. Engaged: such writes are copied to a queue (at most
// ps5_7a_queue_mb) and written by one background thread in order; the guest
// continues. A read of a range still queued, a flush, truncate, close or a
// write overlapping a queued one waits for it first. Files growing get their
// new size at once, so size queries stay right.
DEFINE_bool(ps5_7a_write_behind, false,  // XPS360 7a: off, no clear win (PROGRESS 7a)
            "XPS360 7a: big writes to a guest file that the game is seen "
            "waiting on are written in the background (detector, per open "
            "file).",
            "XPS360");
DEFINE_uint32(ps5_7a_min_bytes, 16384,
              "XPS360 7a: smallest write that counts / is queued.",
              "XPS360");
DEFINE_uint32(ps5_7a_engage_ms, 150,
              "XPS360 7a: ms spent in such writes to one file within 1 s "
              "that engage write-behind for it.",
              "XPS360");
DEFINE_uint32(ps5_7a_queue_mb, 32,
              "XPS360 7a: most MiB waiting to be written (the guest waits "
              "above it).",
              "XPS360");

extern "C" {
int sceNetSocket(const char* name, int domain, int type, int protocol);
int sceNetSocketClose(int s);
int sceNetConnect(int s, const void* addr, unsigned addrlen);
int sceNetSend(int s, const void* buf, size_t len, int flags);
int sceNetRecv(int s, void* buf, size_t len, int flags);
int sceNetSetsockopt(int s, int level, int opt, const void* val, unsigned len);
}

namespace xps360::writer {
namespace {

constexpr int kLanes = 2;
constexpr int kDead = -1000;  // transact(): the link is gone
const char* const kLaneName[kLanes] = {"guest", "caches"};

struct LaneState {
  std::mutex mu;
  int sock = -1;
  uint32_t seq = 0;
  std::atomic<bool> active{false};
};
LaneState g_lane[kLanes];
std::atomic<bool> g_started{false};
std::mutex g_open_mu;

uint64_t NowNs() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}

// ---- meter ----
struct Meter {
  std::mutex mu;
  uint64_t window_ns = 0;
  uint64_t bytes[kLanes][2] = {};  // [lane][0 = app, 1 = helper]
  uint32_t calls = 0;
  uint64_t wait_sum_ns = 0, wait_max_ns = 0;
  uint64_t total[2] = {};  // launch: app, helper
};
Meter g_meter;

void Note(int lane, bool helper, size_t n, uint64_t wait_ns) {
  if (!cvars::ps5_6p_write_meter) return;
  const uint64_t now = NowNs();
  std::lock_guard<std::mutex> lock(g_meter.mu);
  Meter& m = g_meter;
  if (!m.window_ns) m.window_ns = now;
  if (now - m.window_ns >= 1000000000ull && m.calls) {
    XELOGI(
        "XPS360 6p writes ({} ms): guest {:.2f} MB helper / {:.2f} MB app, "
        "caches {:.2f} / {:.2f} MB, {} calls, write-wait avg {:.2f} max "
        "{:.1f} ms; launch: helper {} MiB, app {} MiB",
        (now - m.window_ns) / 1000000, m.bytes[0][1] / 1e6,
        m.bytes[0][0] / 1e6, m.bytes[1][1] / 1e6, m.bytes[1][0] / 1e6,
        m.calls, m.wait_sum_ns / 1e6 / m.calls, m.wait_max_ns / 1e6,
        m.total[1] >> 20, m.total[0] >> 20);
    std::memset(m.bytes, 0, sizeof(m.bytes));
    m.calls = 0;
    m.wait_sum_ns = m.wait_max_ns = 0;
    m.window_ns = now;
  } else if (now - m.window_ns >= 1000000000ull) {
    m.window_ns = now;
  }
  m.bytes[lane][helper ? 1 : 0] += n;
  m.total[helper ? 1 : 0] += n;
  ++m.calls;
  m.wait_sum_ns += wait_ns;
  if (wait_ns > m.wait_max_ns) m.wait_max_ns = wait_ns;
}

// ---- the link ----
struct NetSockaddrIn {
  uint8_t len;
  uint8_t family;
  uint16_t port;  // network order
  uint32_t addr;  // network order
  uint16_t vport;
  uint8_t zero[6];
};

// mu held.
void MarkDead(int lane, const char* why) {
  LaneState& l = g_lane[lane];
  if (l.active.load()) {
    XELOGW("XPS360 6p writer: {} helper lost ({}); its writes go through the "
           "app from now on",
           kLaneName[lane], why);
  }
  l.active.store(false);
  if (l.sock >= 0) {
    sceNetSocketClose(l.sock);
    l.sock = -1;
  }
}

bool SendAll(int s, const void* data, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  while (n) {
    const int put = sceNetSend(s, p, n, 0);
    if (put <= 0 || size_t(put) > n) return false;
    p += put;
    n -= size_t(put);
  }
  return true;
}

bool RecvAll(int s, void* data, size_t n) {
  uint8_t* p = static_cast<uint8_t*>(data);
  while (n) {
    const int got = sceNetRecv(s, p, n, 0);
    if (got <= 0 || size_t(got) > n) return false;
    p += got;
    n -= size_t(got);
  }
  return true;
}

// One request/reply, mu held. Returns the reply status (0, -errno) or kDead.
int Transact(int lane, uint16_t op, uint32_t handle, uint64_t off,
             const void* p, uint32_t n, XpwRep* rep_out) {
  LaneState& l = g_lane[lane];
  if (!l.active.load() || l.sock < 0) return kDead;
  XpwReq req;
  req.magic = XPW_MAGIC;
  req.op = op;
  req.flags = 0;
  req.seq = ++l.seq;
  req.handle = handle;
  req.off = off;
  req.dlen = n;
  req.pad = 0;
  if (!SendAll(l.sock, &req, sizeof(req)) || (n && !SendAll(l.sock, p, n))) {
    MarkDead(lane, "send failed");
    return kDead;
  }
  XpwRep rep;
  if (!RecvAll(l.sock, &rep, sizeof(rep)) || rep.magic != XPW_MAGIC ||
      rep.seq != req.seq || rep.op != op) {
    MarkDead(lane, "reply lost or out of order");
    return kDead;
  }
  if (rep_out) *rep_out = rep;
  return rep.status;
}

// Stream the helper to the loader and keep the socket. Returns false when
// there is no loader (the next lane need not try).
bool LoadLane(int lane) {
  static const char* const kPaths[] = {
      "/app0/xps360-writer.elf",
      "/data/homebrew/PPSA93442/xps360-writer.elf",
      "/data/homebrew/PPSA36001/xps360-writer.elf"};  // XPS360 tid: old id
  int fd = -1;
  for (const char* path : kPaths) {
    fd = open(path, O_RDONLY);
    if (fd >= 0) break;
  }
  if (fd < 0) {
    XELOGW("XPS360 6p writer: xps360-writer.elf not found (errno {}); writes "
           "stay in the app",
           errno);
    return false;
  }
  LaneState& l = g_lane[lane];
  std::lock_guard<std::mutex> lock(l.mu);
  const uint64_t t0 = NowNs();
  const int s = sceNetSocket(lane ? "xps360w1" : "xps360w0", 2 /*AF_INET*/,
                             1 /*SOCK_STREAM*/, 6 /*TCP*/);
  if (s < 0) {
    close(fd);
    XELOGW("XPS360 6p writer: socket failed ({:08X}); writes stay in the app",
           uint32_t(s));
    return false;
  }
  const int io_tmo = 30000000;   // 30 s: one write's pwrite + reply
  const int conn_tmo = 2000000;  // 2 s connect
  sceNetSetsockopt(s, 0xffff, 0x1105, &io_tmo, sizeof(io_tmo));  // recv
  sceNetSetsockopt(s, 0xffff, 0x1106, &io_tmo, sizeof(io_tmo));  // send
  sceNetSetsockopt(s, 0xffff, 0x1109, &conn_tmo, sizeof(conn_tmo));
  const uint16_t port = XPW_LOADER_PORT;
  const NetSockaddrIn addr = {sizeof(NetSockaddrIn), 2,
                              uint16_t((port << 8) | (port >> 8)), 0x0100007f,
                              0, {0}};
  if (sceNetConnect(s, &addr, sizeof(addr)) < 0) {
    close(fd);
    sceNetSocketClose(s);
    XELOGW("XPS360 6p writer: no payload loader on 127.0.0.1:9021; writes "
           "stay in the app");
    return false;
  }
  const int one = 1;
  sceNetSetsockopt(s, 6 /*IPPROTO_TCP*/, 1 /*TCP_NODELAY*/, &one, sizeof(one));
  l.sock = s;
  uint8_t buf[16384];
  ssize_t n;
  size_t sent = 0;
  bool ok = true;
  while (ok && (n = read(fd, buf, sizeof(buf))) > 0) {
    ok = SendAll(s, buf, size_t(n));
    sent += size_t(n);
  }
  close(fd);
  if (!ok || n < 0) {
    l.active.store(false);
    sceNetSocketClose(s);
    l.sock = -1;
    XELOGW("XPS360 6p writer: streaming the helper broke off");
    return true;
  }
  l.active.store(true);  // for the handshake
  XpwRep rep;
  if (Transact(lane, XPW_HELLO, 0, 0, nullptr, 0, &rep) != 0) {
    l.active.store(false);
    XELOGW("XPS360 6p writer: {} helper sent no handshake", kLaneName[lane]);
    return true;
  }
  XELOGI("XPS360 6p writer: {} helper up ({} bytes streamed, protocol v{}, "
         "{:.1f} ms); its writes skip the app's write throttle",
         kLaneName[lane], sent, rep.result, (NowNs() - t0) / 1e6);
  return true;
}

int TokenLane(int token) { return (token >> 16) - 1; }
uint32_t TokenHandle(int token) { return uint32_t(token & 0xffff); }

bool PathOk(const char* path) {
  return path && std::strncmp(path, "/data/xps360/", 13) == 0 &&
         std::strlen(path) <= XPW_MAX_PATH;
}

// The helper's handle for this file, opened once. g_open_mu taken.
void TryOpen(File* f, int lane, const char* path, int fd) {
  if (!cvars::ps5_6p_writer || !g_lane[lane].active.load()) return;
  std::lock_guard<std::mutex> open_lock(g_open_mu);
  if (f->token.load() || f->refused.load()) return;
  const int fl = fcntl(fd, F_GETFL);
  struct stat st {};
  if (!PathOk(path) || fl < 0 || (fl & O_ACCMODE) == O_RDONLY ||
      (fl & O_APPEND) || fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    f->refused.store(true);
    return;
  }
  LaneState& l = g_lane[lane];
  XpwRep rep{};
  int status;
  {
    std::lock_guard<std::mutex> lock(l.mu);
    status = Transact(lane, XPW_OPEN, 0, 0, path,
                      uint32_t(std::strlen(path)), &rep);
    if (status == 0 && rep.aux != uint64_t(st.st_ino)) {
      // Not the file the app has open (replaced under the same name).
      Transact(lane, XPW_CLOSE, rep.result, 0, nullptr, 0, nullptr);
      status = -ESTALE;
    }
  }
  if (status != 0 || rep.result == 0 || rep.result > 0xffff) {
    static std::atomic<int> logged{0};
    if (status != kDead && logged.fetch_add(1) < 8) {
      XELOGW("XPS360 6p writer: helper can't open {} (status {}); this file "
             "stays in the app",
             path, status);
    }
    f->refused.store(true);
    return;
  }
  f->token.store(((lane + 1) << 16) | int(rep.result));
}

// Whole range through the helper, in chunks. True when all of it landed.
bool HelperWrite(int token, uint64_t off, const void* data, size_t n) {
  const int lane = TokenLane(token);
  LaneState& l = g_lane[lane];
  const uint8_t* p = static_cast<const uint8_t*>(data);
  std::lock_guard<std::mutex> lock(l.mu);
  size_t done = 0;
  while (done < n) {
    const uint32_t chunk = uint32_t(n - done > XPW_CHUNK ? XPW_CHUNK : n - done);
    XpwRep rep{};
    if (Transact(lane, XPW_WRITE, TokenHandle(token), off + done, p + done,
                 chunk, &rep) != 0 ||
        rep.result != chunk) {
      return false;
    }
    done += chunk;
  }
  return true;
}

int HelperSimple(int token, uint16_t op, uint64_t off) {
  const int lane = TokenLane(token);
  std::lock_guard<std::mutex> lock(g_lane[lane].mu);
  return Transact(lane, op, TokenHandle(token), off, nullptr, 0, nullptr);
}

// Stop using the helper for this file (it failed once): the app writes the
// rest. Order holds: every helper write before this already completed.
void Refuse(File* f, const char* path, const char* what) {
  const int token = f->token.exchange(0);
  f->refused.store(true);
  if (token) HelperSimple(token, XPW_CLOSE, 0);
  static std::atomic<int> logged{0};
  if (logged.fetch_add(1) < 8) {
    XELOGW("XPS360 6p writer: helper {} failed for {}; the app writes this "
           "file from now on",
           what, path ? path : "?");
  }
}

}  // namespace

void Start() {
  if (!cvars::ps5_6p_writer) {
    XELOGI("XPS360 6p writer: off (ps5_6p_writer = false); writes stay in the "
           "app");
    return;
  }
  if (g_started.exchange(true)) return;
  std::thread([] {
    if (LoadLane(kGuest)) LoadLane(kCaches);
  }).detach();
}

ssize_t PWriteDirect(File* f, int lane, const char* path, int fd,
                     const void* p, size_t n, uint64_t off) {
  const uint64_t t0 = NowNs();
  if (!f->token.load() && !f->refused.load()) TryOpen(f, lane, path, fd);
  const int token = f->token.load();
  if (token && n) {
    if (HelperWrite(token, off, p, n)) {
      Note(lane, true, n, NowNs() - t0);
      return ssize_t(n);
    }
    Refuse(f, path, "write");
  }
  const ssize_t r = ::pwrite(fd, p, n, off_t(off));
  if (r > 0) f->app_dirty.store(true);
  Note(lane, false, r > 0 ? size_t(r) : 0, NowNs() - t0);
  return r;
}

// ---- XPS360 7a: write-behind ----
namespace {
struct WbJob {
  File* f;
  int lane;
  int fd;
  std::string path;
  uint64_t ino, dev, off;
  std::vector<uint8_t> data;
};
std::mutex g_wb_mu;
std::condition_variable g_wb_cv;     // queue changed / a job finished
std::deque<WbJob*> g_wb_queue;       // waiting, in order
WbJob* g_wb_running = nullptr;       // being written
uint64_t g_wb_bytes = 0;             // queued + running
std::atomic<int> g_wb_jobs{0};       // queued + running (lock-free check)
std::atomic<bool> g_wb_thread{false};
// Summary counters.
std::atomic<uint64_t> g_wb_files{0}, g_wb_count{0}, g_wb_total{0},
    g_wb_write_ns{0}, g_wb_wait_n{0}, g_wb_wait_ns{0}, g_wb_full_n{0},
    g_wb_full_ns{0}, g_wb_failed{0}, g_wb_read_hits{0};
uint64_t g_wb_peak = 0;

bool WbOverlaps(const WbJob* j, uint64_t ino, uint64_t dev, uint64_t off,
                uint64_t len) {
  return j->ino == ino && j->dev == dev &&
         (len == ~0ull || (off < j->off + j->data.size() &&
                           j->off < off + len));
}

// g_wb_mu held via lk: wait while a job matching (f) or (ino range) waits.
void WbWaitLocked(std::unique_lock<std::mutex>& lk, File* f, uint64_t ino,
                  uint64_t dev, uint64_t off, uint64_t len) {
  auto busy = [&] {
    auto hit = [&](const WbJob* j) {
      return j && ((f && j->f == f) || (!f && WbOverlaps(j, ino, dev, off,
                                                          len)));
    };
    if (hit(g_wb_running)) return true;
    for (const WbJob* j : g_wb_queue) {
      if (hit(j)) return true;
    }
    return false;
  };
  if (!busy()) return;
  const uint64_t t0 = NowNs();
  g_wb_cv.wait(lk, [&] { return !busy(); });
  g_wb_wait_n.fetch_add(1, std::memory_order_relaxed);
  g_wb_wait_ns.fetch_add(NowNs() - t0, std::memory_order_relaxed);
}

void WbLoop() {
  uint64_t last_log = NowNs(), logged = 0;
  for (;;) {
    WbJob* j;
    {
      std::unique_lock<std::mutex> lk(g_wb_mu);
      g_wb_cv.wait_for(lk, std::chrono::seconds(1),
                       [] { return !g_wb_queue.empty(); });
      j = g_wb_queue.empty() ? nullptr : g_wb_queue.front();
      if (j) {
        g_wb_queue.pop_front();
        g_wb_running = j;
      }
    }
    if (j) {
      const uint64_t t0 = NowNs();
      size_t done = 0;
      while (done < j->data.size()) {
        const ssize_t w =
            PWriteDirect(j->f, j->lane, j->path.c_str(), j->fd,
                         j->data.data() + done, j->data.size() - done,
                         j->off + done);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) {
          if (g_wb_failed.fetch_add(1) < 4) {
            XELOGW("XPS360 7a: background write of {} bytes to {} failed "
                   "(errno {})",
                   j->data.size() - done, j->path, errno);
          }
          break;
        }
        done += size_t(w);
      }
      g_wb_write_ns.fetch_add(NowNs() - t0, std::memory_order_relaxed);
      {
        std::lock_guard<std::mutex> lk(g_wb_mu);
        g_wb_bytes -= j->data.size();
        g_wb_running = nullptr;
        g_wb_jobs.fetch_sub(1);
      }
      g_wb_cv.notify_all();
      delete j;
    }
    const uint64_t c = g_wb_count.load(std::memory_order_relaxed);
    if (c != logged && NowNs() - last_log > 10000000000ull) {
      uint64_t peak;
      {
        std::lock_guard<std::mutex> lk(g_wb_mu);
        peak = g_wb_peak;
      }
      const uint64_t wn = g_wb_wait_n.load(), fn = g_wb_full_n.load();
      XELOGI("XPS360 7a write-behind: {} files engaged, {} writes / {} MiB "
             "in the background this launch ({:.1f} ms each), queue peak {} "
             "MiB; reads served from the queue {}; guest waited for queued "
             "data {} times ({:.0f} ms), for a full queue {} times ({:.0f} "
             "ms)",
             g_wb_files.load(), c, g_wb_total.load() >> 20,
             g_wb_write_ns.load() / 1e6 / double(c ? c : 1), peak >> 20,
             g_wb_read_hits.load(), wn,
             g_wb_wait_ns.load() / 1e6, fn, g_wb_full_ns.load() / 1e6);
      logged = c;
      last_log = NowNs();
    }
  }
}

// Detector: true when this big write makes the file engage.
bool WbDetect(File* f, int lane, size_t n, uint64_t wait_ns) {
  if (!cvars::ps5_7a_write_behind || lane != kGuest ||
      n < cvars::ps5_7a_min_bytes) {
    return false;
  }
  const uint64_t now = NowNs();
  if (now - f->x7a_win_ns > 1000000000ull) {
    f->x7a_win_ns = now;
    f->x7a_n = 0;
    f->x7a_ns = 0;
  }
  ++f->x7a_n;
  f->x7a_ns += wait_ns;
  return f->x7a_ns >= uint64_t(cvars::ps5_7a_engage_ms) * 1000000ull;
}

void WbEngage(File* f, const char* path, size_t n) {
  f->x7a_on.store(true);
  const uint64_t files = g_wb_files.fetch_add(1) + 1;
  if (!g_wb_thread.exchange(true)) std::thread(WbLoop).detach();
  if (files <= 16) {
    XELOGI("XPS360 7a write-behind engaged: reason {} writes (last {} KiB) "
           "took {} ms within {} ms - {} (files engaged this launch: {})",
           f->x7a_n, n >> 10, f->x7a_ns / 1000000,
           (NowNs() - f->x7a_win_ns) / 1000000, path ? path : "?", files);
  }
}

// Queue one big write of an engaged file. False = write it directly.
bool WbQueue(File* f, int lane, const char* path, int fd, const void* p,
             size_t n, uint64_t off) {
  struct stat st {};
  if (fstat(fd, &st) != 0) return false;
  // A growing file gets its size now (size queries need no wait).
  if (off + n > uint64_t(st.st_size) &&
      ::ftruncate(fd, off_t(off + n)) != 0) {
    return false;
  }
  WbJob* j = new WbJob{f, lane, fd, path ? path : "?",
                       uint64_t(st.st_ino), uint64_t(st.st_dev), off, {}};
  j->data.assign(static_cast<const uint8_t*>(p),
                 static_cast<const uint8_t*>(p) + n);
  const uint64_t cap = uint64_t(cvars::ps5_7a_queue_mb) << 20;
  {
    std::unique_lock<std::mutex> lk(g_wb_mu);
    WbWaitLocked(lk, nullptr, j->ino, j->dev, off, n);  // overlap: in order
    if (g_wb_bytes + n > cap) {
      const uint64_t t0 = NowNs();
      g_wb_cv.wait(lk, [&] { return g_wb_bytes + n <= cap; });
      g_wb_full_n.fetch_add(1, std::memory_order_relaxed);
      g_wb_full_ns.fetch_add(NowNs() - t0, std::memory_order_relaxed);
    }
    g_wb_queue.push_back(j);
    g_wb_bytes += n;
    if (g_wb_bytes > g_wb_peak) g_wb_peak = g_wb_bytes;
    g_wb_jobs.fetch_add(1);
  }
  g_wb_count.fetch_add(1, std::memory_order_relaxed);
  g_wb_total.fetch_add(n, std::memory_order_relaxed);
  g_wb_cv.notify_all();
  return true;
}
}  // namespace

// Wait for queued writes of this file (f) or of a range of the file behind
// fd/ino. len ~0 = the whole file.
void WbWaitFile(File* f) {
  if (g_wb_jobs.load(std::memory_order_acquire) <= 0) return;
  std::unique_lock<std::mutex> lk(g_wb_mu);
  WbWaitLocked(lk, f, 0, 0, 0, 0);
}
void WbWaitFd(int fd, uint64_t off, uint64_t len) {
  if (g_wb_jobs.load(std::memory_order_acquire) <= 0) return;
  struct stat st {};
  std::unique_lock<std::mutex> lk(g_wb_mu);
  if (fstat(fd, &st) != 0) {
    g_wb_cv.wait(lk, [] { return g_wb_queue.empty() && !g_wb_running; });
    return;
  }
  WbWaitLocked(lk, nullptr, uint64_t(st.st_ino), uint64_t(st.st_dev), off,
               len);
}
void WbWaitAll() {
  if (g_wb_jobs.load(std::memory_order_acquire) <= 0) return;
  std::unique_lock<std::mutex> lk(g_wb_mu);
  g_wb_cv.wait(lk, [] { return g_wb_queue.empty() && !g_wb_running; });
}

// ---- XPS360 6z: write coalescing ----
namespace {
struct Gather {
  std::mutex mu;
  File* f = nullptr;
  int lane = 0;
  int fd = -1;
  std::string path;
  uint64_t off = 0;          // file offset of buf[0]
  std::vector<uint8_t> buf;  // one contiguous run
  uint64_t first_ns = 0;     // when buf got its first byte
  uint64_t ino = 0;          // the file (flushes by file, not by handle)
  uint64_t dev = 0;
};
std::mutex g_gather_mu;                // the list below
std::vector<Gather*> g_gathers;        // engaged open files
std::atomic<int> g_gather_pending{0};  // gathers with bytes waiting
std::atomic<uint64_t> g_gather_files{0}, g_gather_calls{0},
    g_gather_writes{0};
std::atomic<bool> g_gather_thread{false};
// Why gathered bytes were written (for the summary line).
enum Why { kGap, kFull, kAge, kRead, kInfo, kList, kWrite, kSync, kClose,
           kTrunc, kWhys };
const char* const kWhyName[kWhys] = {"gap", "full", "age", "read",
                                     "size query", "dir list", "other write",
                                     "flush", "close", "truncate"};
std::atomic<uint64_t> g_why[kWhys];
constexpr size_t kGatherMax = 256 * 1024;

// g->mu held.
void GatherFlushLocked(Gather* g, Why why) {
  if (g->buf.empty()) return;
  WbWaitFd(g->fd, g->off, g->buf.size());  // XPS360 7a: order
  g_why[why].fetch_add(1, std::memory_order_relaxed);
  const uint8_t* p = g->buf.data();
  const size_t n = g->buf.size();
  size_t done = 0;
  while (done < n) {
    const ssize_t w = PWriteDirect(g->f, g->lane, g->path.c_str(), g->fd,
                                   p + done, n - done, g->off + done);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) {
      static std::atomic<int> logged{0};
      if (logged.fetch_add(1) < 4) {
        XELOGW("XPS360 6z: gathered write of {} bytes to {} failed (errno "
               "{})",
               n - done, g->path, errno);
      }
      break;
    }
    done += size_t(w);
  }
  g_gather_writes.fetch_add(1, std::memory_order_relaxed);
  g->buf.clear();
  g_gather_pending.fetch_sub(1);
}

// only_old: by age; ino/dev != 0: only that file's gathers.
void GatherFlushAll(Why why, bool only_old, uint64_t ino = 0,
                    uint64_t dev = 0) {
  std::lock_guard<std::mutex> list(g_gather_mu);
  const uint64_t now = NowNs();
  const uint64_t age = uint64_t(cvars::ps5_6z_coalesce_age_ms) * 1000000ull;
  for (Gather* g : g_gathers) {
    if (ino && (g->ino != ino || g->dev != dev)) continue;
    std::lock_guard<std::mutex> lock(g->mu);
    if (!g->buf.empty() && (!only_old || now - g->first_ns >= age)) {
      GatherFlushLocked(g, why);
    }
  }
}

// Gathered bytes of the file behind fd (any handle of it) land first.
void GatherFlushFd(int fd, Why why) {
  if (g_gather_pending.load(std::memory_order_acquire) <= 0) return;
  struct stat st {};
  if (fstat(fd, &st) != 0) {
    GatherFlushAll(why, false);
    return;
  }
  GatherFlushAll(why, false, uint64_t(st.st_ino), uint64_t(st.st_dev));
}

void GatherAgeLoop() {
  uint64_t logged_calls = 0;
  uint64_t last_log = NowNs();
  for (;;) {
    usleep(5000);
    if (g_gather_pending.load(std::memory_order_relaxed) > 0) {
      GatherFlushAll(kAge, true);
    }
    // One summary line per 10 s while it is gathering.
    const uint64_t calls = g_gather_calls.load(std::memory_order_relaxed);
    if (calls != logged_calls && NowNs() - last_log > 10000000000ull) {
      std::string why;
      for (int i = 0; i < kWhys; ++i) {
        const uint64_t c = g_why[i].load(std::memory_order_relaxed);
        if (c) why += fmt::format(" {} {}", kWhyName[i], c);
      }
      XELOGI("XPS360 6z write coalescing: {} files engaged, {} small writes "
             "gathered into {} writes this launch (written on:{})",
             g_gather_files.load(), calls, g_gather_writes.load(), why);
      logged_calls = calls;
      last_log = NowNs();
    }
  }
}

void GatherFlushFile(File* f, Why why) {
  Gather* g = static_cast<Gather*>(f->x6z.load());
  if (!g) return;
  std::lock_guard<std::mutex> lock(g->mu);
  GatherFlushLocked(g, why);
}

// Detector: true when this small write makes the file engage.
bool GatherDetect(File* f, size_t n) {
  if (!cvars::ps5_6z_coalesce || n == 0 ||
      n > cvars::ps5_6z_coalesce_bytes) {
    return false;
  }
  const uint64_t now = NowNs();
  if (now - f->x6z_win_ns > 1000000000ull) {
    f->x6z_win_ns = now;
    f->x6z_n = 0;
    f->x6z_bytes = 0;
  }
  ++f->x6z_n;
  f->x6z_bytes += n;
  return f->x6z_n >= cvars::ps5_6z_coalesce_writes;
}

void GatherEngage(File* f, int lane, const char* path, int fd) {
  Gather* g = new Gather();
  g->f = f;
  g->lane = lane;
  g->fd = fd;
  g->path = path ? path : "?";
  struct stat st {};
  if (fstat(fd, &st) == 0) {
    g->ino = uint64_t(st.st_ino);
    g->dev = uint64_t(st.st_dev);
  }
  {
    std::lock_guard<std::mutex> list(g_gather_mu);
    g_gathers.push_back(g);
  }
  f->x6z.store(g);
  const uint64_t files = g_gather_files.fetch_add(1) + 1;
  if (!g_gather_thread.exchange(true)) std::thread(GatherAgeLoop).detach();
  if (files <= 16) {
    XELOGI("XPS360 6z write coalescing engaged: reason {} small writes "
           "(avg {} bytes) to one file within {} ms - {} (files engaged this "
           "launch: {})",
           f->x6z_n, f->x6z_bytes / (f->x6z_n ? f->x6z_n : 1),
           (NowNs() - f->x6z_win_ns) / 1000000, g->path, files);
  }
}

void GatherRelease(File* f) {
  Gather* g = static_cast<Gather*>(f->x6z.exchange(nullptr));
  if (!g) return;
  {
    std::lock_guard<std::mutex> list(g_gather_mu);
    std::lock_guard<std::mutex> lock(g->mu);
    GatherFlushLocked(g, kClose);
    for (size_t i = 0; i < g_gathers.size(); ++i) {
      if (g_gathers[i] == g) {
        g_gathers.erase(g_gathers.begin() + i);
        break;
      }
    }
  }
  delete g;
}
}  // namespace

void FlushPending(const char* path) {
  if (g_gather_pending.load(std::memory_order_acquire) <= 0) return;
  struct stat st {};
  if (path && stat(path, &st) == 0 && !S_ISDIR(st.st_mode)) {
    GatherFlushAll(kInfo, false, uint64_t(st.st_ino), uint64_t(st.st_dev));
  } else {
    GatherFlushAll(path ? kInfo : kList, false);  // directory / unknown
  }
}

ssize_t PWrite(File* f, int lane, const char* path, int fd, const void* p,
               size_t n, uint64_t off) {
  Gather* g = static_cast<Gather*>(f->x6z.load());
  if (g && n && n <= cvars::ps5_6z_coalesce_bytes) {
    std::unique_lock<std::mutex> lock(g->mu);
    // The gather is one range [off, off + size) of the file: writes inside
    // or near it (any order, gaps allowed) widen it; gap bytes are read from
    // the file (its current content; zeros past the end, as a sparse write
    // would leave). Further away than the cap: written out first.
    if (!g->buf.empty()) {
      const uint64_t lo = std::min<uint64_t>(g->off, off);
      const uint64_t hi = std::max<uint64_t>(g->off + g->buf.size(), off + n);
      if (hi - lo > kGatherMax) {
        GatherFlushLocked(g, off < g->off || off > g->off + g->buf.size()
                                 ? kGap
                                 : kFull);
      }
    }
    if (g->buf.empty()) {
      g->off = off;
      g->buf.assign(n, 0);
      g->first_ns = NowNs();
      g_gather_pending.fetch_add(1);
    } else {
      const uint64_t lo = std::min<uint64_t>(g->off, off);
      const uint64_t hi = std::max<uint64_t>(g->off + g->buf.size(), off + n);
      auto fill = [&](uint8_t* dst, uint64_t at, size_t len) {
        std::memset(dst, 0, len);
        WbWaitFd(g->fd, at, len);  // XPS360 7a: queued writes there first
        size_t got = 0;
        while (got < len) {
          const ssize_t r = ::pread(g->fd, dst + got, len - got,
                                    off_t(at + got));
          if (r < 0 && errno == EINTR) continue;
          if (r <= 0) break;
          got += size_t(r);
        }
      };
      if (lo < g->off) {
        std::vector<uint8_t> head(size_t(g->off - lo));
        fill(head.data(), lo, head.size());
        g->buf.insert(g->buf.begin(), head.begin(), head.end());
        g->off = lo;
      }
      const uint64_t end = g->off + g->buf.size();
      if (hi > end) {
        const size_t old = g->buf.size();
        g->buf.resize(size_t(hi - g->off));
        fill(g->buf.data() + old, end, size_t(hi - end));
      }
    }
    std::memcpy(g->buf.data() + (off - g->off), p, n);
    g_gather_calls.fetch_add(1, std::memory_order_relaxed);
    return ssize_t(n);
  }
  // A bigger write: this file's gathered bytes (any handle) land first.
  GatherFlushFd(fd, kWrite);
  // XPS360 7a: an engaged file's big writes go to the background queue.
  if (f->x7a_on.load() && n >= cvars::ps5_7a_min_bytes && n <= XPW_CHUNK &&
      WbQueue(f, lane, path, fd, p, n, off)) {
    return ssize_t(n);
  }
  WbWaitFd(fd, off, n);  // a direct write after queued ones of that range
  const uint64_t t0 = NowNs();
  const ssize_t r = PWriteDirect(f, lane, path, fd, p, n, off);
  if (!g && r > 0 && GatherDetect(f, n)) GatherEngage(f, lane, path, fd);
  if (r > 0 && !f->x7a_on.load() && WbDetect(f, lane, n, NowNs() - t0)) {
    WbEngage(f, path, n);
  }
  return r;
}

ssize_t PRead(File* f, int fd, void* buf, size_t n, uint64_t off) {
  (void)f;
  GatherFlushFd(fd, kRead);  // any handle of this file may have gathered
  ssize_t r = ::pread(fd, buf, n, off_t(off));
  // XPS360 7a: bytes still queued for this range are newer than the file:
  // laid over what was read, in queue order (no wait for the writer).
  if (r < 0 || g_wb_jobs.load(std::memory_order_acquire) <= 0) return r;
  struct stat st {};
  if (fstat(fd, &st) != 0) {
    WbWaitAll();
    return ::pread(fd, buf, n, off_t(off));
  }
  const uint64_t ino = uint64_t(st.st_ino), dev = uint64_t(st.st_dev);
  std::lock_guard<std::mutex> lk(g_wb_mu);
  uint64_t got = uint64_t(r), hits = 0;
  auto lay = [&](const WbJob* j) {
    if (!j || !WbOverlaps(j, ino, dev, off, n)) return;
    const uint64_t lo = std::max<uint64_t>(off, j->off);
    const uint64_t hi = std::min<uint64_t>(off + n, j->off + j->data.size());
    std::memcpy(static_cast<uint8_t*>(buf) + (lo - off),
                j->data.data() + (lo - j->off), size_t(hi - lo));
    if (hi - off > got) got = hi - off;
    ++hits;
  };
  lay(g_wb_running);
  for (const WbJob* j : g_wb_queue) lay(j);
  if (hits) g_wb_read_hits.fetch_add(hits, std::memory_order_relaxed);
  return ssize_t(got);
}

int Truncate(File* f, int fd, uint64_t size) {
  GatherFlushFd(fd, kTrunc);  // XPS360 6z
  WbWaitFd(fd, 0, ~0ull);     // XPS360 7a
  const int token = f->token.load();
  if (token) {
    if (HelperSimple(token, XPW_TRUNCATE, size) == 0) return 0;
    Refuse(f, nullptr, "truncate");
  }
  return ftruncate(fd, off_t(size));
}

int Fsync(File* f, int fd) {
  GatherFlushFile(f, kSync);  // XPS360 6z
  WbWaitFile(f);              // XPS360 7a
  int rc = 0;
  const int token = f->token.load();
  if (token && HelperSimple(token, XPW_FSYNC, 0) != 0) {
    Refuse(f, nullptr, "fsync");
    f->app_dirty.store(true);  // make the app's own fsync below count
  }
  // 308b: a file written wholly by the helper is synced by the helper alone.
  if (!f->token.load() || f->app_dirty.load()) rc = fsync(fd);
  return rc;
}

void Close(File* f) {
  GatherRelease(f);  // XPS360 6z
  WbWaitFile(f);     // XPS360 7a: its queued writes use this descriptor
  const int token = f->token.exchange(0);
  if (token) HelperSimple(token, XPW_CLOSE, 0);
}

bool WriteWholeFile(const char* path, const void* p, size_t n, bool sync,
                    int lane) {
  const int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0666);
  if (fd < 0) return false;
  File f;
  const uint8_t* at = static_cast<const uint8_t*>(p);
  size_t done = 0;
  bool ok = true;
  while (done < n) {
    const ssize_t w = PWrite(&f, lane, path, fd, at + done, n - done, done);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) {
      ok = false;
      break;
    }
    done += size_t(w);
  }
  if (ok && sync && Fsync(&f, fd) != 0) ok = false;
  const int saved = errno;
  Close(&f);
  if (close(fd) != 0) ok = false;
  errno = saved;
  return ok;
}

}  // namespace xps360::writer
