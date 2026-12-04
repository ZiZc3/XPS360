/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 free space (uifix1). See freespace.h.                                *
 *                                                                            *
 * Inside the app every way gives the wrong number or none: the libc statvfs  *
 * answers a fixed 16 GB free of 64 GB for /data and a USB drive alike;       *
 * libkernel's statfs and the system service's user-partition size are not   *
 * exported to apps (sceKernelDlsym finds neither), and libkernel's code is   *
 * execute-only (no syscall gadget to borrow). Outside the sandbox they are   *
 * right, so a tiny payload (tools/freespace/xps360_freespace.c, embedded)    *
 * is streamed to the payload loader (127.0.0.1:9021, as the avatar copy and  *
 * the 6p write helper) and answers on the socket:                            *
 *   user <free> <total>   the user partition (PS5 Settings > Storage's own)  *
 *   fs <path> <free> <total> <type>   /data and each mounted USB / extended  *
 * Kept 3 s, so a page that asks for several drives runs it once.             *
 * Measured 2026-11-23 (payload): user 24,412,946,432 free of 667,176,337,408; *
 * the app's statvfs said 17,179,869,184 of 68,719,476,736.                   *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/freespace.h"
#include "xenia/app_ps5/xui360/i18n.h"  // XPS360 lang

#include <dirent.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <sstream>

#include "xenia/app_ps5/xui360/assets/freespace_payload.h"
#include "xenia/base/logging.h"

extern "C" {
int sceNetSocket(const char* name, int domain, int type, int protocol);
int sceNetSocketClose(int s);
int sceNetConnect(int s, const void* addr, unsigned addrlen);
int sceNetSend(int s, const void* buf, size_t len, int flags);
int sceNetRecv(int s, void* buf, size_t len, int flags);
int sceNetSetsockopt(int s, int level, int opt, const void* val, unsigned len);
}

namespace xps360::xui::freespace {

using i18n::TF;  // XPS360 lang

namespace {

struct Space {
  int64_t free = -1, total = -1;
};
struct Snapshot {
  bool ok = false;
  Space user;
  std::map<std::string, Space> fs;  // "/data", "/mnt/usb0", ...
};

// The payload's answer, or "" (no loader / no answer). 4 s at most.
std::string RunPayload(std::string* why) {
  struct NetSockaddrIn {
    uint8_t len, family;
    uint16_t port;
    uint32_t addr;
    uint16_t vport;
    uint8_t zero[6];
  };
  const int s = sceNetSocket("xps360freespace", 2, 1, 6);
  if (s < 0) {
    *why = "socket failed";
    return {};
  }
  const int io_tmo = 4000000, conn_tmo = 2000000;
  sceNetSetsockopt(s, 0xffff, 0x1105, &io_tmo, sizeof(io_tmo));
  sceNetSetsockopt(s, 0xffff, 0x1106, &io_tmo, sizeof(io_tmo));
  sceNetSetsockopt(s, 0xffff, 0x1109, &conn_tmo, sizeof(conn_tmo));
  const uint16_t port = 9021;
  const NetSockaddrIn addr = {sizeof(NetSockaddrIn), 2,
                              uint16_t((port << 8) | (port >> 8)), 0x0100007f, 0, {0}};
  if (sceNetConnect(s, &addr, sizeof(addr)) < 0) {
    sceNetSocketClose(s);
    *why = "no payload loader";
    return {};
  }
  const unsigned char* p = kFreeSpacePayload;
  size_t n = kFreeSpacePayloadSize;
  while (n) {
    const int put = sceNetSend(s, p, n, 0);
    if (put <= 0) {
      sceNetSocketClose(s);
      *why = "send failed";
      return {};
    }
    p += put;
    n -= size_t(put);
  }
  std::string reply;
  char buf[512];
  while (reply.size() < 8192 && reply.find("done\n") == std::string::npos) {
    const int r = sceNetRecv(s, buf, sizeof(buf), 0);
    if (r <= 0) break;
    reply.append(buf, size_t(r));
  }
  sceNetSocketClose(s);
  if (reply.find("done\n") == std::string::npos) *why = "no answer";
  return reply;
}

Snapshot Query() {
  static std::mutex m;
  static Snapshot last;
  static std::chrono::steady_clock::time_point at{};
  std::lock_guard<std::mutex> lock(m);
  const auto now = std::chrono::steady_clock::now();
  if (at.time_since_epoch().count() && now - at < std::chrono::seconds(3)) return last;
  std::string why;
  const auto t0 = now;
  const std::string reply = RunPayload(&why);
  Snapshot s;
  std::istringstream in(reply);
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream l(line);
    std::string tag;
    l >> tag;
    if (tag == "user") {
      l >> s.user.free >> s.user.total;
    } else if (tag == "fs") {
      std::string path;
      Space sp;
      l >> path >> sp.free >> sp.total;
      if (!path.empty()) s.fs[path] = sp;
    } else if (tag == "done") {
      s.ok = true;
    }
  }
  const int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
  std::string drives;
  for (const auto& [p, sp] : s.fs) drives += " " + p + "=" + std::to_string(sp.free);
  XELOGI("XPS360 uifix1 free space: payload {} in {} ms: user partition {} free of {};{}",
         s.ok ? std::string("answered") : "failed (" + why + ")", ms, s.user.free, s.user.total,
         drives);
  last = s;
  at = std::chrono::steady_clock::now();
  return s;
}

bool IsInternal(const std::string& path) {
  return path == "/data" || path.rfind("/data/", 0) == 0 || path == "/user" ||
         path.rfind("/user/", 0) == 0;
}

// "/mnt/usb0/games/x" -> "/mnt/usb0"; "" when not a drive mount.
std::string MountOf(const std::string& path) {
  if (path.rfind("/mnt/usb", 0) != 0 && path.rfind("/mnt/ext", 0) != 0) return {};
  const size_t slash = path.find('/', 5);
  return slash == std::string::npos ? path : path.substr(0, slash);
}

}  // namespace

int64_t FreeBytes(const std::string& path, int64_t* total) {
  if (total) *total = -1;
  const Snapshot s = Query();
  Space sp;
  if (IsInternal(path)) {
    sp = s.user.total > 0 ? s.user : (s.fs.count("/data") ? s.fs.at("/data") : Space());
  } else if (const std::string m = MountOf(path); !m.empty() && s.fs.count(m)) {
    sp = s.fs.at(m);
  }
  if (sp.free < 0 && !s.ok) {
    // No payload loader: statvfs, unless it is the sandbox's fixed answer
    // (16 GB free of 64 GB), which says nothing about the drive.
    struct statvfs v {};
    if (statvfs(path.c_str(), &v) == 0 && v.f_frsize) {
      const int64_t f = int64_t(uint64_t(v.f_bavail) * uint64_t(v.f_frsize));
      const int64_t t = int64_t(uint64_t(v.f_blocks) * uint64_t(v.f_frsize));
      if (!(f == (int64_t(16) << 30) && t == (int64_t(64) << 30))) {
        sp.free = f;
        sp.total = t;
      }
    }
  }
  if (total) *total = sp.total;
  return sp.free;
}

std::string Text(int64_t bytes) {
  char buf[32];
  const double b = double(std::max<int64_t>(0, bytes));
  if (b >= 1e12) {
    std::snprintf(buf, sizeof(buf), "%.2f TB", b / 1e12);
  } else if (b >= 1e9) {
    std::snprintf(buf, sizeof(buf), "%.1f GB", b / 1e9);
  } else {
    std::snprintf(buf, sizeof(buf), "%.0f MB", b / 1e6);
  }
  return buf;
}

std::vector<Drive> Drives() {
  std::vector<Drive> out;
  auto add = [&](const std::string& name, const std::string& path) {
    Drive d;
    d.name = name;
    d.path = path;
    d.free = FreeBytes(path, &d.total);
    if (d.free >= 0) out.push_back(d);
  };
  add("Console storage", "/data");
  const Snapshot s = Query();
  for (int i = 0; i < 8; ++i) {
    const std::string p = "/mnt/usb" + std::to_string(i);
    if (s.fs.count(p)) add(TF("USB drive {}", i + 1), p);
  }
  for (int i = 0; i < 4; ++i) {
    const std::string p = "/mnt/ext" + std::to_string(i);
    if (s.fs.count(p)) add(TF("Extended storage {}", i + 1), p);
  }
  return out;
}

}  // namespace xps360::xui::freespace
