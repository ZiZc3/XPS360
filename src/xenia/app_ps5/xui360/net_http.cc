/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 net core (sysupd). See net_http.h.                                   *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/net_http.h"

#include <errno.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <mutex>

#include "mbedtls/ctr_drbg.h"
#include "mbedtls/entropy.h"
#include "mbedtls/error.h"
#include "mbedtls/ssl.h"
#include "mbedtls/x509_crt.h"
#include "xenia/app_ps5/xui360/net_cacert.h"
#include "xenia/base/logging.h"

extern "C" {
// The PS5's resolver (libSceNet; no SDK header), as XPSemu declares it.
int sceNetInit(void);
int sceNetPoolCreate(const char* name, int size, int flags);
int sceNetResolverCreate(const char* name, int memid, int flags);
int sceNetResolverStartNtoa(int rid, const char* host, uint32_t* addr,
                            int timeout, int retry, int flags);
int sceNetResolverDestroy(int rid);

// mbedTLS entropy (MBEDTLS_ENTROPY_HARDWARE_ALT in xenia_mbedtls_config.h):
// the kernel's random words (sysctl kern.arandom; sysctl is a known console
// import, getrandom / arc4random_buf are not), the TSC mixed in as well.
int mbedtls_hardware_poll(void* data, unsigned char* out, size_t len,
                          size_t* olen) {
  (void)data;
#ifndef KERN_ARND
#define KERN_ARND 37
#endif
  int mib[2] = {CTL_KERN, KERN_ARND};
  size_t done = 0;
  while (done < len) {
    size_t n = std::min<size_t>(len - done, 256);
    if (sysctl(mib, 2, out + done, &n, nullptr, 0) != 0 || !n) break;
    done += n;
  }
  for (size_t i = 0; i < len; ++i) {
    const uint64_t t = __builtin_ia32_rdtsc();
    out[i] ^= uint8_t(t ^ (t >> 8) ^ (t >> 17));
  }
  *olen = len;  // short of kernel words: the TSC alone still feeds the DRBG
  return 0;
}
}

namespace xps360::net {

namespace {

constexpr int kSoNbio = 0x1200;  // the PS5's non-blocking switch (probe v3)
constexpr int kSoNoSigPipe = 0x0800;  // FreeBSD SO_NOSIGPIPE

std::string Lower(std::string s) {
  for (char& c : s) c = char(std::tolower(uint8_t(c)));
  return s;
}

std::string Trim(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
  return s.substr(a, b - a);
}

std::string IpText(uint32_t addr) {
  const auto* b = reinterpret_cast<const uint8_t*>(&addr);
  char t[20];
  std::snprintf(t, sizeof(t), "%u.%u.%u.%u", b[0], b[1], b[2], b[3]);
  return t;
}

// A public name server over UDP: IPv4 answers (XPSemu patch 166).
std::vector<uint32_t> DnsAsk(uint32_t server, const std::string& host) {
  std::vector<uint32_t> ips;
  uint8_t q[300];
  size_t n = 12;
  const uint16_t id = uint16_t(time(nullptr) ^ 0x5a17 ^ __builtin_ia32_rdtsc());
  const uint8_t head[12] = {uint8_t(id >> 8), uint8_t(id), 1, 0, 0, 1,
                            0, 0, 0, 0, 0, 0};
  std::memcpy(q, head, 12);
  for (size_t p = 0; p < host.size();) {
    size_t dot = host.find('.', p);
    if (dot == std::string::npos) dot = host.size();
    const size_t len = dot - p;
    if (!len || len > 63 || n + len + 6 > sizeof(q)) return ips;
    q[n++] = uint8_t(len);
    std::memcpy(q + n, host.data() + p, len);
    n += len;
    p = dot + 1;
  }
  const uint8_t tail[5] = {0, 0, 1, 0, 1};  // end, type A, class IN
  std::memcpy(q + n, tail, 5);
  n += 5;
  const int fd = socket(AF_INET, SOCK_DGRAM, 0);
  if (fd < 0) return ips;
  timeval tv = {3, 0};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  sockaddr_in sa = {};
  sa.sin_family = AF_INET;
  sa.sin_port = htons(53);
  sa.sin_addr.s_addr = server;
  uint8_t r[1500];
  ssize_t got = -1;
  if (sendto(fd, q, n, 0, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) ==
      ssize_t(n)) {
    got = recv(fd, r, sizeof(r), 0);
  }
  close(fd);
  if (got < 12 || r[0] != head[0] || r[1] != head[1] || (r[3] & 0x0f)) {
    return ips;
  }
  size_t at = n;
  const int answers = (r[6] << 8) | r[7];
  for (int i = 0; i < answers && at < size_t(got); ++i) {
    if ((r[at] & 0xc0) == 0xc0) {
      at += 2;
    } else {
      while (at < size_t(got) && r[at]) at += r[at] + 1;
      ++at;
    }
    if (at + 10 > size_t(got)) break;
    const int type = (r[at] << 8) | r[at + 1];
    const int len = (r[at + 8] << 8) | r[at + 9];
    at += 10;
    if (at + len > size_t(got)) break;
    if (type == 1 && len == 4) {
      uint32_t a;
      std::memcpy(&a, r + at, 4);
      ips.push_back(a);
    }
    at += len;
  }
  return ips;
}

// Mozilla's roots, parsed once.
mbedtls_x509_crt* CaChain() {
  static std::mutex m;
  static mbedtls_x509_crt* chain = nullptr;
  static bool tried = false;
  std::lock_guard<std::mutex> lock(m);
  if (!tried) {
    tried = true;
    auto* c = new mbedtls_x509_crt;
    mbedtls_x509_crt_init(c);
    const int rc = mbedtls_x509_crt_parse(c, kNetCaCerts, sizeof(kNetCaCerts));
    if (rc < 0) {
      XELOGE("XPS360 net: CA list did not parse ({:X})", uint32_t(-rc));
      mbedtls_x509_crt_free(c);
      delete c;
    } else {
      chain = c;
    }
  }
  return chain;
}

int BioSend(void* ctx, const unsigned char* b, size_t n) {
  const ssize_t r = send(*static_cast<int*>(ctx), b, n, 0);
  return r < 0 ? -1 : int(r);
}
int BioRecv(void* ctx, unsigned char* b, size_t n) {
  const ssize_t r = recv(*static_cast<int*>(ctx), b, n, 0);
  return r < 0 ? -1 : int(r);
}

}  // namespace

std::string Url::Text() const {
  std::string s = (tls ? "https://" : "http://") + host;
  if (port != (tls ? 443 : 80)) s += ":" + std::to_string(port);
  return s + path;
}

bool ParseUrl(const std::string& text, Url* out) {
  Url u;
  size_t at;
  if (text.compare(0, 8, "https://") == 0) {
    u.tls = true;
    u.port = 443;
    at = 8;
  } else if (text.compare(0, 7, "http://") == 0) {
    u.tls = false;
    u.port = 80;
    at = 7;
  } else {
    return false;
  }
  size_t slash = text.find('/', at);
  if (slash == std::string::npos) slash = text.size();
  std::string hostport = text.substr(at, slash - at);
  u.path = slash < text.size() ? text.substr(slash) : "/";
  const size_t colon = hostport.find(':');
  if (colon != std::string::npos) {
    u.port = uint16_t(std::atoi(hostport.c_str() + colon + 1));
    hostport.resize(colon);
  }
  if (hostport.empty() || !u.port) return false;
  u.host = hostport;
  *out = u;
  return true;
}

bool ResolveLocation(const Url& base, const std::string& location, Url* out) {
  if (location.compare(0, 7, "http://") == 0 ||
      location.compare(0, 8, "https://") == 0) {
    return ParseUrl(location, out);
  }
  if (location.compare(0, 2, "//") == 0) {
    return ParseUrl((base.tls ? "https:" : "http:") + location, out);
  }
  Url u = base;
  if (!location.empty() && location[0] == '/') {
    u.path = location;
  } else {
    const size_t slash = base.path.rfind('/');
    u.path = base.path.substr(0, slash + 1) + location;
  }
  *out = u;
  return true;
}

std::vector<uint32_t> Resolve(const std::string& host) {
  // A dotted address needs no lookup.
  unsigned a, b, c, d;
  char tail;
  if (std::sscanf(host.c_str(), "%u.%u.%u.%u%c", &a, &b, &c, &d, &tail) == 4 &&
      a < 256 && b < 256 && c < 256 && d < 256) {
    return {uint32_t(a | b << 8 | c << 16 | d << 24)};
  }
  static std::mutex m;
  static int pool = -1;
  std::vector<uint32_t> ips;
  {
    std::lock_guard<std::mutex> lock(m);
    if (pool < 0) {
      sceNetInit();  // fine if the app already has
      pool = sceNetPoolCreate("xps360_dns", 16 * 1024, 0);
    }
  }
  if (pool >= 0) {
    const int rid = sceNetResolverCreate("xps360_net", pool, 0);
    if (rid >= 0) {
      uint32_t addr = 0;
      const int rc =
          sceNetResolverStartNtoa(rid, host.c_str(), &addr, 4 * 1000 * 1000, 2, 0);
      sceNetResolverDestroy(rid);
      if (rc >= 0 && addr) ips.push_back(addr);
      else XELOGI("XPS360 net: PS5 resolver: {} failed ({:08X})", host, uint32_t(rc));
    }
  }
  if (ips.empty()) {
    for (uint32_t server : {uint32_t(1 | 1 << 8 | 1 << 16 | 1u << 24),
                            uint32_t(8 | 8 << 8 | 8 << 16 | 8u << 24)}) {
      ips = DnsAsk(server, host);
      if (!ips.empty()) break;
    }
  }
  std::string list;
  for (uint32_t ip : ips) list += (list.empty() ? "" : ",") + IpText(ip);
  XELOGI("XPS360 net: {} at {}", host, list.empty() ? "(not found)" : list);
  return ips;
}

// ------------------------------------------------------------ Connection
struct Connection::Impl {
  std::atomic<int> fd{-1};
  std::atomic<bool> aborted{false};
  int fd_plain = -1;  // the BIO's copy
  bool tls = false;
  bool tls_up = false;
  bool seeded = false;
  mbedtls_ssl_context ssl;
  mbedtls_ssl_config conf;
  mbedtls_entropy_context entropy;
  mbedtls_ctr_drbg_context drbg;
  std::string pending;  // body bytes read with the head
  std::string error;
  std::string host;
  int rcvbuf = 0;

  Impl() {
    mbedtls_ssl_init(&ssl);
    mbedtls_ssl_config_init(&conf);
    mbedtls_entropy_init(&entropy);
    mbedtls_ctr_drbg_init(&drbg);
  }
  ~Impl() {
    CloseSocket();
    mbedtls_ssl_free(&ssl);
    mbedtls_ssl_config_free(&conf);
    mbedtls_ctr_drbg_free(&drbg);
    mbedtls_entropy_free(&entropy);
  }
  void CloseSocket() {
    const int f = fd.exchange(-1);
    if (f >= 0) close(f);
    fd_plain = -1;
  }
  int RawWrite(const void* p, size_t n) {
    if (tls) {
      int r;
      do {
        r = mbedtls_ssl_write(&ssl, static_cast<const unsigned char*>(p), n);
      } while (r == MBEDTLS_ERR_SSL_WANT_READ || r == MBEDTLS_ERR_SSL_WANT_WRITE);
      return r;
    }
    const ssize_t r = send(fd_plain, p, n, 0);
    return r < 0 ? -1 : int(r);
  }
  int RawRead(void* p, size_t n) {
    if (tls) {
      for (;;) {
        const int r = mbedtls_ssl_read(&ssl, static_cast<unsigned char*>(p), n);
        if (r == MBEDTLS_ERR_SSL_WANT_READ || r == MBEDTLS_ERR_SSL_WANT_WRITE) continue;
        // TLS 1.3 tickets are not errors (TLS 1.3 is off; kept for safety).
        if (r == MBEDTLS_ERR_SSL_RECEIVED_NEW_SESSION_TICKET) continue;
        if (r == MBEDTLS_ERR_SSL_PEER_CLOSE_NOTIFY) return 0;
        if (r < 0) {
          char e[100];
          mbedtls_strerror(r, e, sizeof(e));
          error = std::string("TLS read: ") + e;
        }
        return r;
      }
    }
    const ssize_t r = recv(fd_plain, p, n, 0);
    if (r < 0) error = "read: errno " + std::to_string(errno);
    return r < 0 ? -1 : int(r);
  }
};

Connection::Connection() : impl_(std::make_unique<Impl>()) {}
Connection::~Connection() = default;

const std::string& Connection::error() const { return impl_->error; }
int Connection::rcvbuf() const { return impl_->rcvbuf; }
bool Connection::is_open() const { return impl_->fd.load() >= 0; }

void Connection::Close() {
  Impl& m = *impl_;
  // XPS360 netfix: no goodbye on a socket the watchdog shut (Abort).
  if (m.tls_up && !m.aborted.exchange(false)) mbedtls_ssl_close_notify(&m.ssl);
  m.aborted.store(false);
  m.CloseSocket();
  mbedtls_ssl_free(&m.ssl);
  mbedtls_ssl_config_free(&m.conf);
  mbedtls_ssl_init(&m.ssl);
  mbedtls_ssl_config_init(&m.conf);
  m.tls_up = false;
  m.pending.clear();
}

void Connection::Abort() {
  impl_->aborted.store(true);
  const int f = impl_->fd.load();
  if (f >= 0) shutdown(f, SHUT_RDWR);
}

bool Connection::Open(const Url& url, int rcvbuf_bytes, int timeout_s) {
  Close();
  Impl& m = *impl_;
  m.error.clear();
  m.host = url.host;
  m.tls = url.tls;
  const std::vector<uint32_t> ips = Resolve(url.host);
  if (ips.empty()) {
    m.error = "no address for " + url.host;
    return false;
  }
  for (uint32_t ip : ips) {
    const int f = socket(AF_INET, SOCK_STREAM, 0);
    if (f < 0) {
      m.error = "socket: errno " + std::to_string(errno);
      return false;
    }
    // XPS360 netfix: a write to a socket the watchdog shut (Abort) must give
    // EPIPE, never SIGPIPE: that signal ended the whole app with no crash log.
    {
      int one = 1;
      setsockopt(f, SOL_SOCKET, kSoNoSigPipe, &one, sizeof(one));
    }
    timeval tv = {timeout_s, 0};
    setsockopt(f, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(f, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    // The window is agreed at connect: ask before it.
    if (rcvbuf_bytes > 0) {
      setsockopt(f, SOL_SOCKET, SO_RCVBUF, &rcvbuf_bytes, sizeof(rcvbuf_bytes));
    }
    int got = 0;
    socklen_t gl = sizeof(got);
    getsockopt(f, SOL_SOCKET, SO_RCVBUF, &got, &gl);
    m.rcvbuf = got;
    sockaddr_in sa = {};
    sa.sin_family = AF_INET;
    sa.sin_port = htons(url.port);
    sa.sin_addr.s_addr = ip;
    // Connect with a time limit: non-blocking (SO_NBIO), poll, back to
    // blocking. If the switch is refused, a plain blocking connect.
    int on = 1;
    const bool nb = setsockopt(f, SOL_SOCKET, kSoNbio, &on, sizeof(on)) == 0;
    int rc = connect(f, reinterpret_cast<sockaddr*>(&sa), sizeof(sa));
    if (rc != 0 && nb &&
        (errno == EINPROGRESS || errno == EWOULDBLOCK || errno == EALREADY)) {
      pollfd p = {f, POLLOUT, 0};
      if (poll(&p, 1, timeout_s * 1000) == 1) {
        int err = 0;
        socklen_t el = sizeof(err);
        getsockopt(f, SOL_SOCKET, SO_ERROR, &err, &el);
        rc = err ? -1 : 0;
        errno = err;
      } else {
        errno = ETIMEDOUT;
      }
    }
    if (nb) {
      on = 0;
      setsockopt(f, SOL_SOCKET, kSoNbio, &on, sizeof(on));
    }
    if (rc != 0) {
      m.error = "connect " + IpText(ip) + ": errno " + std::to_string(errno);
      close(f);
      continue;
    }
    m.fd_plain = f;
    m.fd.store(f);
    break;
  }
  if (m.fd.load() < 0) return false;
  if (!m.tls) return true;

  mbedtls_x509_crt* cas = CaChain();
  if (!cas) {
    m.error = "no CA list";
    Close();
    return false;
  }
  int rc = 0;
  if (!m.seeded) {  // once per Connection; a second Open reuses it
    static std::atomic<uint32_t> seeds{0};
    const std::string pers = "xps360-net-" + std::to_string(seeds++);
    rc = mbedtls_ctr_drbg_seed(&m.drbg, mbedtls_entropy_func, &m.entropy,
                               reinterpret_cast<const unsigned char*>(pers.data()),
                               pers.size());
    if (rc) {
      m.error = "random seed failed";
      Close();
      return false;
    }
    m.seeded = true;
  }
  rc = mbedtls_ssl_config_defaults(&m.conf, MBEDTLS_SSL_IS_CLIENT,
                                   MBEDTLS_SSL_TRANSPORT_STREAM,
                                   MBEDTLS_SSL_PRESET_DEFAULT);
  if (!rc) {
    mbedtls_ssl_conf_authmode(&m.conf, MBEDTLS_SSL_VERIFY_REQUIRED);
    mbedtls_ssl_conf_ca_chain(&m.conf, cas, nullptr);
    mbedtls_ssl_conf_rng(&m.conf, mbedtls_ctr_drbg_random, &m.drbg);
    rc = mbedtls_ssl_setup(&m.ssl, &m.conf);
  }
  if (!rc) rc = mbedtls_ssl_set_hostname(&m.ssl, url.host.c_str());
  if (!rc) {
    mbedtls_ssl_set_bio(&m.ssl, &m.fd_plain, BioSend, BioRecv, nullptr);
    while ((rc = mbedtls_ssl_handshake(&m.ssl)) == MBEDTLS_ERR_SSL_WANT_READ ||
           rc == MBEDTLS_ERR_SSL_WANT_WRITE) {
    }
  }
  if (rc) {
    char e[120];
    mbedtls_strerror(rc, e, sizeof(e));
    m.error = url.host + ": TLS failed (" + e + ")";
    const uint32_t flags = mbedtls_ssl_get_verify_result(&m.ssl);
    if (flags && flags != uint32_t(-1)) {
      m.error += " verify flags " + std::to_string(flags);
    }
    Close();
    return false;
  }
  m.tls_up = true;
  return true;
}

bool Connection::Get(const Url& url, int64_t from, int64_t to, Response* r) {
  Impl& m = *impl_;
  *r = Response();
  std::string req = "GET " + url.path + " HTTP/1.1\r\nHost: " + url.host +
                    "\r\nUser-Agent: XPS360\r\nAccept: */*\r\n"
                    "Accept-Encoding: identity\r\nConnection: keep-alive\r\n";
  if (from >= 0) {
    req += "Range: bytes=" + std::to_string(from) + "-" +
           (to >= 0 ? std::to_string(to) : std::string()) + "\r\n";
  }
  req += "\r\n";
  for (size_t sent = 0; sent < req.size();) {
    const int w = m.RawWrite(req.data() + sent, req.size() - sent);
    if (w <= 0) {
      m.error = "send failed";
      return false;
    }
    sent += size_t(w);
  }
  // The head, up to the blank line.
  std::string head;
  char buf[4096];
  size_t end = std::string::npos;
  while ((end = head.find("\r\n\r\n")) == std::string::npos) {
    if (head.size() > 64 * 1024) {
      m.error = "response head too long";
      return false;
    }
    const int n = m.RawRead(buf, sizeof(buf));
    if (n <= 0) {
      if (m.error.empty()) m.error = "closed before the response";
      return false;
    }
    head.append(buf, size_t(n));
  }
  m.pending = head.substr(end + 4);
  head.resize(end);
  // Status line.
  const size_t sp = head.find(' ');
  if (head.compare(0, 5, "HTTP/") != 0 || sp == std::string::npos) {
    m.error = "not HTTP";
    return false;
  }
  r->status = std::atoi(head.c_str() + sp + 1);
  size_t at = head.find("\r\n");
  while (at != std::string::npos && at < head.size()) {
    at += 2;
    size_t eol = head.find("\r\n", at);
    if (eol == std::string::npos) eol = head.size();
    const std::string line = head.substr(at, eol - at);
    at = eol;
    const size_t colon = line.find(':');
    if (colon == std::string::npos) continue;
    const std::string name = Lower(Trim(line.substr(0, colon)));
    const std::string value = Trim(line.substr(colon + 1));
    if (name == "content-length") {
      r->content_length = std::atoll(value.c_str());
    } else if (name == "content-range") {
      const size_t slash = value.find('/');
      if (slash != std::string::npos && value[slash + 1] != '*') {
        r->total_size = std::atoll(value.c_str() + slash + 1);
      }
    } else if (name == "accept-ranges") {
      r->accept_ranges = Lower(value).find("bytes") != std::string::npos;
    } else if (name == "transfer-encoding") {
      r->chunked = Lower(value).find("chunked") != std::string::npos;
    } else if (name == "location") {
      r->location = value;
    } else if (name == "etag") {
      r->etag = value;
    }
  }
  if (r->status == 206) r->accept_ranges = true;
  if (r->status == 200 && r->total_size < 0) r->total_size = r->content_length;
  return true;
}

int Connection::Read(void* buf, size_t n) {
  Impl& m = *impl_;
  if (!m.pending.empty()) {
    const size_t k = std::min(n, m.pending.size());
    std::memcpy(buf, m.pending.data(), k);
    m.pending.erase(0, k);
    return int(k);
  }
  return m.RawRead(buf, n);
}

}  // namespace xps360::net
