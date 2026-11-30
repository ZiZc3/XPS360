/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 net core (sysupd): one big file at full speed. The idea of Hydroid's *
 * store_dl.c and Orbit Store's transfer (our own code): the file in N byte   *
 * ranges (Range: bytes=a-b), each on its own connection (one connection is  *
 * held back by the internet's round trip; eight add up), SO_RCVBUF asked at *
 * 1 MB. Servers without ranges get one connection. One writer thread puts   *
 * the parts in place (pwrite); each part's progress is saved (<file>.state), *
 * so a stopped download goes on from where each part was. At the end the     *
 * whole file's SHA-256 is checked. Speed is logged ("XPS360 net:").          *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_NET_DOWNLOAD_H_
#define XENIA_APP_PS5_XUI360_NET_DOWNLOAD_H_

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace xps360::net {

struct DownloadPlan {
  std::vector<std::string> urls;  // tried in order (redirects followed)
  std::string path;               // the finished file
  int64_t expected_size = -1;     // -1 = any
  std::string sha256_hex;         // lower case; empty = no check
  int connections = 8;
  int rcvbuf_bytes = 1 << 20;
};

struct DownloadProgress {
  std::atomic<int64_t> done{0};
  std::atomic<int64_t> total{0};
  std::atomic<int> connections{0};
  std::atomic<int> stage{0};  // 0 connecting, 1 downloading, 2 checking
  std::atomic<int64_t> resumed_from{0};
};

enum class DownloadResult { kOk, kCancelled, kOffline, kFailed, kNoSpace, kBadHash };
const char* DownloadResultName(DownloadResult r);

// Blocking. |cancel| stops it (the parts so far stay for the next time).
DownloadResult DownloadFile(const DownloadPlan& plan, DownloadProgress* progress,
                            const std::atomic<bool>* cancel, std::string* why);

// SHA-256 of a file, lower-case hex ("" if unreadable). |cancel| may be null.
std::string FileSha256(const std::string& path, std::atomic<int64_t>* done,
                       const std::atomic<bool>* cancel);

}  // namespace xps360::net

#endif  // XENIA_APP_PS5_XUI360_NET_DOWNLOAD_H_
