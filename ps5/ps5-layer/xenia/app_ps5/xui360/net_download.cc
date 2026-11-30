/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 net core (sysupd): parallel ranged download. See net_download.h.    *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/net_download.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <csignal>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>

#include "mbedtls/sha256.h"
#include "xenia/app_ps5/xui360/net_http.h"
#include "xenia/base/logging.h"
#include "xenia/base/xps360_release.h"  // XPS360 rel1

extern "C" void __real_pthread_set_name_np(pthread_t thread, const char* name);

namespace xps360::net {

namespace {

using Clock = std::chrono::steady_clock;

// XPS360 netfix: connections hung on the console (0.0 MB/s for minutes, a
// trickle, then 0 again). Now: a watchdog aborts a connection with no bytes
// for kStallMs and its worker asks again from the byte it stopped at (Range);
// a worker that runs out of work takes half of the biggest range left, so
// all connections stay busy to the end; failures retry with a backoff.
constexpr size_t kChunk = 256 << 10;        // a reader hands the writer 256 KB
constexpr size_t kQueueLimit = 48u << 20;   // bytes waiting for the writer
constexpr int kMaxConns = 16;
constexpr int kMaxSegs = 512;               // ranges incl. the split ones
constexpr int kTries = 6;                   // failures in a row per range
constexpr int64_t kStallMs = 5000;          // no bytes this long: reconnect
constexpr int64_t kMinSteal = 128 << 10;    // split only ranges with more left
constexpr int64_t kSlowBytes = 64 << 10;    // less than this in kStallMs: a crawl
constexpr int64_t kAlign = 16 << 10;

int64_t NowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             Clock::now().time_since_epoch())
      .count();
}

struct Seg {
  int64_t start = 0;
  std::atomic<int64_t> end{0};      // [start, end); shrinks when split
  int64_t pos = 0;                  // next byte to fetch (under Shared::m)
  std::atomic<int64_t> written{0};  // bytes from start on disk
  bool taken = false;               // a worker has it (under Shared::m)
  bool failed = false;
  std::string error;
};

struct Worker {
  Connection conn;
  std::atomic<int64_t> last_rx_ms{0};
  std::atomic<bool> busy{false};
  std::atomic<int> stalls{0};
  std::atomic<int64_t> rx{0};      // bytes read, all requests
  std::atomic<bool> fresh{false};  // a new request: the watchdog restarts its window
  int64_t win_ms = 0, win_rx = 0;  // the watchdog's window (its thread only)
};

struct Chunk {
  int seg;
  int64_t offset;
  std::vector<uint8_t> data;
};

struct Shared {
  std::mutex m;
  std::condition_variable cv_put, cv_take;
  std::deque<Chunk> queue;
  size_t queued = 0;
  bool readers_done = false;
  std::atomic<bool> stop{false};
  std::atomic<int> write_errno{0};
  std::unique_ptr<Seg> segs[kMaxSegs];
  std::atomic<int> nsegs{0};
  std::atomic<int> splits{0}, reconnects{0}, stalls{0};
  std::atomic<bool> stall_test{false};
};

int64_t FileSize(const std::string& path) {
  struct stat st;
  return stat(path.c_str(), &st) == 0 ? int64_t(st.st_size) : -1;
}

std::string ReadText(const std::string& path) {
  std::string s;
  if (FILE* f = std::fopen(path.c_str(), "rb")) {
    char b[512];
    size_t n;
    while ((n = std::fread(b, 1, sizeof(b), f)) > 0) s.append(b, n);
    std::fclose(f);
  }
  return s;
}

void WriteText(const std::string& path, const std::string& text) {
  const std::string tmp = path + ".tmp";
  if (FILE* f = std::fopen(tmp.c_str(), "wb")) {
    std::fwrite(text.data(), 1, text.size(), f);
    std::fclose(f);
    std::rename(tmp.c_str(), path.c_str());
  }
}

void SleepWhile(const std::atomic<bool>& stop, int ms) {
  for (int t = 0; t < ms && !stop.load(); t += 50) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
}

void Push(Shared& sh, Chunk&& c) {
  std::unique_lock<std::mutex> lock(sh.m);
  sh.cv_put.wait(lock, [&] { return sh.queued < kQueueLimit || sh.stop.load(); });
  sh.queued += c.data.size();
  sh.queue.push_back(std::move(c));
  sh.cv_take.notify_one();
}

void WriterLoop(Shared& sh, int fd, DownloadProgress* progress) {
  __real_pthread_set_name_np(pthread_self(), "XPS360 net writer");
  for (;;) {
    Chunk c;
    {
      std::unique_lock<std::mutex> lock(sh.m);
      sh.cv_take.wait(lock, [&] { return !sh.queue.empty() || sh.readers_done; });
      if (sh.queue.empty()) return;
      c = std::move(sh.queue.front());
      sh.queue.pop_front();
      sh.queued -= c.data.size();
      sh.cv_put.notify_all();
    }
    if (sh.write_errno.load()) continue;  // drain after a failure
    size_t at = 0;
    while (at < c.data.size()) {
      const ssize_t w = pwrite(fd, c.data.data() + at, c.data.size() - at,
                               off_t(c.offset + int64_t(at)));
      if (w <= 0) {
        sh.write_errno.store(w < 0 ? (errno ? errno : EIO) : ENOSPC);
        sh.stop.store(true);
        sh.cv_put.notify_all();
        break;
      }
      at += size_t(w);
    }
    if (at == c.data.size()) {
      sh.segs[c.seg]->written.fetch_add(int64_t(at));
      progress->done.fetch_add(int64_t(at));
    }
  }
}

// Under sh.m: an unfinished range nobody has, else half of the biggest one
// left (work stealing). -1 = nothing left worth taking.
int TakeLocked(Shared& sh, bool ranges) {
  const int n = sh.nsegs.load();
  for (int i = 0; i < n; ++i) {
    Seg& s = *sh.segs[i];
    if (!s.taken && !s.failed && s.pos < s.end.load()) {
      s.taken = true;
      return i;
    }
  }
  if (!ranges || n >= kMaxSegs) return -1;
  int best = -1;
  int64_t best_left = 0;
  for (int i = 0; i < n; ++i) {
    Seg& s = *sh.segs[i];
    const int64_t left = s.end.load() - s.pos;
    if (s.taken && !s.failed && left > best_left) {
      best = i;
      best_left = left;
    }
  }
  if (best < 0 || best_left < kMinSteal) return -1;
  Seg& old = *sh.segs[best];
  const int64_t end = old.end.load();
  int64_t mid = old.pos + best_left / 2;
  mid = (mid + kAlign - 1) / kAlign * kAlign;
  if (mid <= old.pos || mid >= end) return -1;
  auto s = std::make_unique<Seg>();
  s->start = mid;
  s->end.store(end);
  s->pos = mid;
  s->taken = true;
  old.end.store(mid);
  sh.segs[n] = std::move(s);
  sh.nsegs.store(n + 1);
  sh.splits.fetch_add(1);
  XELOGI("XPS360 net: split range {} at {:.1f} MB ({:.1f} MB left there) -> range {}",
         best, mid / 1048576.0, best_left / 1048576.0, n);
  return n;
}

void WorkerLoop(Shared& sh, Worker& w, int index, const Url& url, bool ranges,
                int rcvbuf) {
  char name[32];
  std::snprintf(name, sizeof(name), "XPS360 net part %d", index);
  __real_pthread_set_name_np(pthread_self(), name);
  std::vector<uint8_t> buf;
  while (!sh.stop.load()) {
    int si;
    {
      std::lock_guard<std::mutex> lock(sh.m);
      si = TakeLocked(sh, ranges);
    }
    if (si < 0) break;
    Seg& s = *sh.segs[si];
    int fails = 0;
    while (!sh.stop.load()) {
      int64_t pos, end;
      {
        std::lock_guard<std::mutex> lock(sh.m);
        pos = s.pos;
        end = s.end.load();
      }
      if (pos >= end) break;
      bool progressed = false;
      std::string err;
      w.last_rx_ms.store(NowMs());
      w.fresh.store(true);
      w.busy.store(true);
      if (!w.conn.is_open() && !w.conn.Open(url, rcvbuf, 8)) {
        err = w.conn.error().empty() ? "connect failed" : w.conn.error();
      } else {
        Response r;
        if (!w.conn.Get(url, ranges ? pos : -1, ranges ? end - 1 : -1, &r)) {
          err = w.conn.error().empty() ? "request failed" : w.conn.error();
        } else if (ranges ? r.status != 206 : r.status != 200) {
          err = "HTTP " + std::to_string(r.status);
        } else {
          const int64_t asked_end = end;
          int64_t at = pos;
          bool cut = false;
          while (!sh.stop.load()) {
            const int64_t cur_end = s.end.load();
            if (at >= cur_end) {
              cut = at < asked_end;  // the rest went to another worker
              break;
            }
            const size_t want = size_t(std::min<int64_t>(kChunk, cur_end - at));
            buf.resize(want);
            size_t fill = 0;
            while (fill < want) {
              const int n = w.conn.Read(buf.data() + fill,
                                        std::min<size_t>(want - fill, 64 << 10));
              if (n <= 0) break;
              fill += size_t(n);
              w.rx.fetch_add(n);
              w.last_rx_ms.store(NowMs());
              // Test hook (file /data/xps360/net_stall_test): connection 0
              // stops reading once for 12 s, as a hung server would.
              if (index == 0 && w.rx.load() > (2 << 20) && sh.stall_test.exchange(false)) {
                XELOGW("XPS360 net: stall test - connection 0 stops reading for 12 s");
                std::this_thread::sleep_for(std::chrono::seconds(12));
              }
            }
            if (fill) {
              int64_t keep;
              {
                std::lock_guard<std::mutex> lock(sh.m);
                keep = std::clamp<int64_t>(s.end.load() - at, 0, int64_t(fill));
                s.pos = at + keep;
              }
              if (keep > 0) {
                progressed = true;
                Push(sh, Chunk{si, at, std::vector<uint8_t>(buf.begin(), buf.begin() + keep)});
                at += keep;
              }
              if (keep < int64_t(fill)) {
                cut = true;
                break;
              }
            }
            if (fill < want) {
              err = w.conn.error().empty() ? "connection closed" : w.conn.error();
              break;
            }
          }
          if (cut) w.conn.Close();  // body not read to its end
        }
      }
      w.busy.store(false);
      if (sh.stop.load()) break;
      if (err.empty()) continue;
      w.conn.Close();
      const bool stalled = w.stalls.exchange(0) > 0;
      if (!ranges) {
        std::lock_guard<std::mutex> lock(sh.m);
        s.failed = true;
        s.error = err;
        break;
      }
      fails = progressed ? 1 : fails + 1;
      if (fails > kTries) {
        XELOGE("XPS360 net: range {} at {:.1f} MB failed {} times: {}", si,
               pos / 1048576.0, fails, err);
        std::lock_guard<std::mutex> lock(sh.m);
        s.failed = true;
        s.error = err;
        break;
      }
      const int backoff = std::min(4000, 250 << std::min(fails, 5));
      int64_t now_pos;
      {
        std::lock_guard<std::mutex> lock(sh.m);
        now_pos = s.pos;
      }
      sh.reconnects.fetch_add(1);
      XELOGW("XPS360 net: connection {} range {} at {:.1f} MB: {}{} - reconnect "
             "{} of {} in {} ms", index, si, now_pos / 1048576.0,
             stalled ? "stalled, " : "", err, fails, kTries, backoff);
      SleepWhile(sh.stop, backoff);
    }
    {
      std::lock_guard<std::mutex> lock(sh.m);
      s.taken = false;
    }
  }
  w.conn.Close();
}

}  // namespace

const char* DownloadResultName(DownloadResult r) {
  switch (r) {
    case DownloadResult::kOk: return "ok";
    case DownloadResult::kCancelled: return "cancelled";
    case DownloadResult::kOffline: return "offline";
    case DownloadResult::kFailed: return "failed";
    case DownloadResult::kNoSpace: return "no space";
    case DownloadResult::kBadHash: return "damaged (SHA-256)";
  }
  return "?";
}

std::string FileSha256(const std::string& path, std::atomic<int64_t>* done,
                       const std::atomic<bool>* cancel) {
  const int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) return "";
  mbedtls_sha256_context ctx;
  mbedtls_sha256_init(&ctx);
  mbedtls_sha256_starts(&ctx, 0);
  std::vector<uint8_t> buf(4 << 20);
  ssize_t n;
  bool ok = true;
  while ((n = read(fd, buf.data(), buf.size())) > 0) {
    mbedtls_sha256_update(&ctx, buf.data(), size_t(n));
    if (done) done->fetch_add(n);
    if (cancel && cancel->load()) {
      ok = false;
      break;
    }
  }
  close(fd);
  if (n < 0) ok = false;
  uint8_t digest[32];
  mbedtls_sha256_finish(&ctx, digest);
  mbedtls_sha256_free(&ctx);
  if (!ok) return "";
  std::string hex;
  char t[3];
  for (uint8_t b : digest) {
    std::snprintf(t, sizeof(t), "%02x", b);
    hex += t;
  }
  return hex;
}

DownloadResult DownloadFile(const DownloadPlan& plan, DownloadProgress* progress,
                            const std::atomic<bool>* cancel, std::string* why) {
  const std::string partial = plan.path + ".partial";
  const std::string state_path = plan.path + ".state";
  progress->stage.store(0);
  // XPS360 netfix: a write on a shut connection gives EPIPE, not SIGPIPE
  // (that signal ended the app silently in a test, 2026-11-25).
  std::signal(SIGPIPE, SIG_IGN);

  // Done before (a stop between the check and the install)?
  if (plan.expected_size > 0 && FileSize(plan.path) == plan.expected_size) {
    progress->stage.store(2);
    progress->total.store(plan.expected_size);
    progress->done.store(0);
    const std::string sha = FileSha256(plan.path, &progress->done, cancel);
    if (!plan.sha256_hex.empty() && sha == plan.sha256_hex) {
      XELOGI("XPS360 net: {} already here and whole", plan.path);
      return DownloadResult::kOk;
    }
    std::remove(plan.path.c_str());
  }

  // 1. Find the file: the first URL that answers, redirects followed. A one
  // byte range asks whether the server cuts ranges and gives the size.
  Url url;
  Response head;
  bool found = false, reached = false;
  std::string last_error;
  for (const std::string& text : plan.urls) {
    Url u;
    if (!ParseUrl(text, &u)) continue;
    for (int hop = 0; hop < 8 && !found; ++hop) {
      if (cancel && cancel->load()) return DownloadResult::kCancelled;
      Connection c;
      if (!c.Open(u, plan.rcvbuf_bytes, 8)) {
        last_error = c.error();
        break;
      }
      reached = true;
      Response r;
      if (!c.Get(u, 0, 0, &r)) {
        last_error = c.error();
        break;
      }
      XELOGI("XPS360 net: {} -> HTTP {}{}{}", u.Text(), r.status,
             r.location.empty() ? "" : " -> ", r.location);
      if ((r.status == 301 || r.status == 302 || r.status == 303 ||
           r.status == 307 || r.status == 308) &&
          !r.location.empty()) {
        Url next;
        if (!ResolveLocation(u, r.location, &next)) break;
        u = next;
        continue;
      }
      if ((r.status == 200 || r.status == 206) && r.total_size > 0) {
        url = u;
        head = r;
        found = true;
        XELOGI("XPS360 net: {} bytes, ranges {}, receive window {} KB "
               "(asked {} KB)", r.total_size, r.accept_ranges ? "yes" : "no",
               c.rcvbuf() >> 10, plan.rcvbuf_bytes >> 10);
      } else {
        last_error = "HTTP " + std::to_string(r.status);
      }
      break;
    }
    if (found) break;
  }
  if (!found) {
    *why = last_error.empty() ? "no download address" : last_error;
    return reached ? DownloadResult::kFailed : DownloadResult::kOffline;
  }
  const int64_t total = head.total_size;
  if (plan.expected_size > 0 && total != plan.expected_size) {
    *why = "the server's file is " + std::to_string(total) + " bytes, not " +
           std::to_string(plan.expected_size);
    return DownloadResult::kFailed;
  }
  const bool ranges = head.status == 206 && head.accept_ranges;
  const int nconn = ranges ? std::clamp(plan.connections, 1, kMaxConns) : 1;

  // 2. Resume. v2 state: "v2 <total> <ranges> (<start> <end> <written>)...";
  // the old "<total> <parts> <done per part>" (equal parts) still reads.
  Shared sh;
  bool resume = false;
  if (ranges && FileSize(partial) >= 0) {
    const std::string st = ReadText(state_path);
    long long t = 0;
    int n = 0, used = 0;
    std::vector<std::unique_ptr<Seg>> got;
    if (std::sscanf(st.c_str(), "v2 %lld %d%n", &t, &n, &used) == 2 && t == total &&
        n > 0 && n <= kMaxSegs) {
      const char* p = st.c_str() + used;
      resume = true;
      for (int i = 0; i < n && resume; ++i) {
        long long a = 0, e = 0, w = 0;
        int u = 0;
        resume = std::sscanf(p, " %lld %lld %lld%n", &a, &e, &w, &u) == 3 && a >= 0 &&
                 e <= total && a <= e;
        p += u;
        auto s = std::make_unique<Seg>();
        s->start = a;
        s->end.store(e);
        got.push_back(std::move(s));
        got.back()->written.store(std::clamp<long long>(w, 0, e - a));
      }
    } else if (std::sscanf(st.c_str(), "%lld %d%n", &t, &n, &used) == 2 && t == total &&
               n > 0 && n <= kMaxConns) {
      const char* p = st.c_str() + used;
      const int64_t part = (total + n - 1) / n;
      resume = true;
      for (int i = 0; i < n && resume; ++i) {
        char* e;
        const long long w = std::strtoll(p, &e, 10);
        resume = e != p;
        p = e;
        auto s = std::make_unique<Seg>();
        s->start = std::min(total, int64_t(i) * part);
        s->end.store(std::min(total, s->start + part));
        s->written.store(std::clamp<int64_t>(w, 0, s->end.load() - s->start));
        got.push_back(std::move(s));
      }
    }
    if (resume) {
      for (size_t i = 0; i < got.size(); ++i) sh.segs[i] = std::move(got[i]);
      sh.nsegs.store(int(got.size()));
    }
  }
  if (!resume) {
    const int64_t part = (total + nconn - 1) / nconn;
    for (int i = 0; i < nconn; ++i) {
      auto s = std::make_unique<Seg>();
      s->start = std::min(total, int64_t(i) * part);
      s->end.store(std::min(total, s->start + part));
      sh.segs[i] = std::move(s);
    }
    sh.nsegs.store(nconn);
  }
  int64_t base = 0;
  for (int i = 0; i < sh.nsegs.load(); ++i) {
    Seg& s = *sh.segs[i];
    s.pos = s.start + s.written.load();
    base += s.written.load();
  }
  const int fd = open(partial.c_str(), O_RDWR | O_CREAT | (resume ? 0 : O_TRUNC), 0644);
  if (fd < 0) {
    *why = "cannot write " + partial + " (errno " + std::to_string(errno) + ")";
    return errno == ENOSPC ? DownloadResult::kNoSpace : DownloadResult::kFailed;
  }
  progress->total.store(total);
  progress->done.store(base);
  progress->resumed_from.store(base);
  progress->connections.store(nconn);
  progress->stage.store(1);
  if (resume) {
    XELOGI("XPS360 net: going on from {:.1f} MB of {:.1f} MB ({} ranges)",
           base / 1048576.0, total / 1048576.0, sh.nsegs.load());
  }

  // 3. Workers, each on its own connection, taking ranges; one writer.
  auto save_state = [&] {
    std::lock_guard<std::mutex> lock(sh.m);
    const int n = sh.nsegs.load();
    std::string st = "v2 " + std::to_string(total) + " " + std::to_string(n);
    for (int i = 0; i < n; ++i) {
      const Seg& s = *sh.segs[i];
      st += " " + std::to_string(s.start) + " " + std::to_string(s.end.load()) + " " +
            std::to_string(s.written.load());
    }
    WriteText(state_path, st + "\n");
  };
  if (xps360::DevHooks() &&  // XPS360 rel1
      access("/data/xps360/net_stall_test", F_OK) == 0) {
    sh.stall_test.store(true);
    XELOGW("XPS360 net: stall test armed (/data/xps360/net_stall_test)");
  }
  std::thread writer([&] { WriterLoop(sh, fd, progress); });
  std::unique_ptr<Worker> workers[kMaxConns];
  std::vector<std::thread> threads;
  std::atomic<int> running{nconn};
  const auto t0 = Clock::now();
  for (int i = 0; i < nconn; ++i) workers[i] = std::make_unique<Worker>();
  for (int i = 0; i < nconn; ++i) {
    threads.emplace_back([&, i] {
      WorkerLoop(sh, *workers[i], i, url, ranges, plan.rcvbuf_bytes);
      running.fetch_sub(1);
    });
  }
  // This thread: cancel, the stall watchdog, the resume state every second,
  // the speed every 5 s.
  auto last_save = t0, last_log = t0;
  int64_t log_bytes = base;
  bool cancelled = false;
  while (running.load() > 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (cancel && cancel->load() && !cancelled) {
      cancelled = true;
      sh.stop.store(true);
      sh.cv_put.notify_all();
      for (int i = 0; i < nconn; ++i) workers[i]->conn.Abort();
    }
    const int64_t now_ms = NowMs();
    for (int i = 0; i < nconn && !cancelled; ++i) {
      Worker& w = *workers[i];
      const int64_t quiet = now_ms - w.last_rx_ms.load();
      // The crawl window starts with each request (connect + TLS included).
      if (w.fresh.exchange(false) || !w.busy.load()) {
        w.win_ms = now_ms;
        w.win_rx = w.rx.load();
        continue;
      }
      if (quiet > kStallMs) {
        w.last_rx_ms.store(now_ms);  // once per stall
        w.win_ms = now_ms;
        w.win_rx = w.rx.load();
        w.stalls.fetch_add(1);
        sh.stalls.fetch_add(1);
        XELOGW("XPS360 net: connection {} stalled ({:.1f} s without data) - "
               "closing it to reconnect", i, quiet / 1000.0);
        w.conn.Abort();
      } else if (now_ms - w.win_ms >= kStallMs) {
        // A trickle is a stall too: under kSlowBytes in the window.
        const int64_t got = w.rx.load() - w.win_rx;
        w.win_ms = now_ms;
        w.win_rx = w.rx.load();
        if (got < kSlowBytes) {
          w.stalls.fetch_add(1);
          sh.stalls.fetch_add(1);
          XELOGW("XPS360 net: connection {} crawling ({} KB in {:.0f} s) - "
                 "closing it to reconnect", i, got >> 10, kStallMs / 1000.0);
          w.conn.Abort();
        }
      }
    }
    const auto now = Clock::now();
    if (now - last_save >= std::chrono::seconds(1)) {
      last_save = now;
      save_state();
    }
    if (now - last_log >= std::chrono::seconds(5)) {
      const double secs = std::chrono::duration<double>(now - last_log).count();
      const int64_t d = progress->done.load();
      int busy = 0;
      for (int i = 0; i < nconn; ++i) busy += workers[i]->busy.load() ? 1 : 0;
      XELOGI("XPS360 net: {:.1f} of {:.1f} MB, {:.1f} MB/s, {} connections ({} busy, "
             "{} ranges, {} stalls, {} reconnects)",
             d / 1048576.0, total / 1048576.0, (d - log_bytes) / 1048576.0 / secs,
             nconn, busy, sh.nsegs.load(), sh.stalls.load(), sh.reconnects.load());
      last_log = now;
      log_bytes = d;
    }
  }
  for (auto& th : threads) th.join();
  {
    std::lock_guard<std::mutex> lock(sh.m);
    sh.readers_done = true;
    sh.cv_take.notify_all();
  }
  writer.join();
  fsync(fd);
  close(fd);
  save_state();
  const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
  const int64_t moved = progress->done.load() - base;
  XELOGI("XPS360 net: {:.1f} MB in {:.1f} s = {:.1f} MB/s ({} connections, {} ranges, "
         "{} stalls, {} reconnects){}",
         moved / 1048576.0, secs, secs > 0 ? moved / 1048576.0 / secs : 0.0, nconn,
         sh.nsegs.load(), sh.stalls.load(), sh.reconnects.load(),
         cancelled ? ", stopped" : "");
  if (const int e = sh.write_errno.load()) {
    *why = "writing the file failed (errno " + std::to_string(e) + ")";
    return e == ENOSPC ? DownloadResult::kNoSpace : DownloadResult::kFailed;
  }
  if (cancelled) return DownloadResult::kCancelled;
  for (int i = 0; i < sh.nsegs.load(); ++i) {
    const Seg& s = *sh.segs[i];
    if (s.failed || s.written.load() < s.end.load() - s.start) {
      *why = s.error.empty() ? "a part did not finish" : s.error;
      if (!ranges) std::remove(partial.c_str());
      return DownloadResult::kFailed;
    }
  }

  // 4. The whole file's SHA-256.
  progress->stage.store(2);
  progress->done.store(0);
  const std::string sha = FileSha256(partial, &progress->done, cancel);
  if (cancel && cancel->load()) return DownloadResult::kCancelled;
  if (!plan.sha256_hex.empty() && sha != plan.sha256_hex) {
    XELOGE("XPS360 net: SHA-256 {} != {} - deleted", sha, plan.sha256_hex);
    std::remove(partial.c_str());
    std::remove(state_path.c_str());
    *why = "the download was damaged";
    return DownloadResult::kBadHash;
  }
  std::remove(state_path.c_str());
  if (std::rename(partial.c_str(), plan.path.c_str()) != 0) {
    *why = "rename failed";
    return DownloadResult::kFailed;
  }
  XELOGI("XPS360 net: {} SHA-256 ok", plan.path);
  return DownloadResult::kOk;
}

}  // namespace xps360::net
