/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 net core (sysupd): a small HTTP/1.1 + HTTPS client for the console. *
 * TLS = mbedTLS 3.6 from third_party/mbedtls (the PS5 build compiles all of  *
 * it, patch_src_ps5.py "sysupd"), with Mozilla's CA list (net_cacert.h, as   *
 * XPSemu's cover downloads). Names: the PS5's resolver, then a public name   *
 * server over UDP (1.1.1.1, 8.8.8.8), as XPSemu (its resolver failed with    *
 * 0x8041013d in that app). Sockets: SO_RCVBUF asked big before connect (the  *
 * console caps it at 512 KB; its 64 KB default holds a download to ~2 MB/s). *
 * One Connection = one socket, used by one thread.                           *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_NET_HTTP_H_
#define XENIA_APP_PS5_XUI360_NET_HTTP_H_

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace xps360::net {

struct Url {
  bool tls = true;
  std::string host;
  uint16_t port = 443;
  std::string path = "/";
  std::string Text() const;
};
bool ParseUrl(const std::string& text, Url* out);
// |location| (absolute or relative) against |base|.
bool ResolveLocation(const Url& base, const std::string& location, Url* out);

// IPv4 addresses (network order) of |host|; empty if none.
std::vector<uint32_t> Resolve(const std::string& host);

struct Response {
  int status = 0;
  int64_t content_length = -1;  // -1 = not given
  int64_t total_size = -1;      // Content-Range ".../total", else length (200)
  bool accept_ranges = false;   // "Accept-Ranges: bytes" or a 206 answer
  bool chunked = false;
  std::string location;
  std::string etag;
};

class Connection {
 public:
  Connection();
  ~Connection();
  Connection(const Connection&) = delete;
  Connection& operator=(const Connection&) = delete;

  // Connects to |url|'s host (TLS when https). rcvbuf: SO_RCVBUF to ask for.
  bool Open(const Url& url, int rcvbuf_bytes, int timeout_s);
  void Close();
  bool is_open() const;
  // GET |url| (Range: bytes=from-to when from >= 0; to < 0 = open end) and
  // read the response head. Keep-alive: the body must be read before the
  // next request.
  bool Get(const Url& url, int64_t from, int64_t to, Response* r);
  // Body bytes: > 0 read, 0 = the peer closed, < 0 error.
  int Read(void* buf, size_t n);
  // From another thread: unblocks a Read (cancel).
  void Abort();
  const std::string& error() const;
  int rcvbuf() const;  // what the console gave

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xps360::net

#endif  // XENIA_APP_PS5_XUI360_NET_HTTP_H_
