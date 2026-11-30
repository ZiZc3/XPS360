/*
 * XPS360 6p: what the app and its write helper (xps360-writer) say to each
 * other. Shared by the app side (xenia/base/xps360_writer_ps5.inc) and the
 * helper payload (tools/writer/xps360_writer.c).
 *
 * The PS5 slows file writes from an APP process after ~1 GB a launch (every
 * write then sleeps 0.1-0.9 s in the kernel). A payload process started by the
 * payload loader (elfldr, loopback port 9021) runs outside the app sandbox and
 * is not slowed. The app streams the helper ELF to the loader once, keeps the
 * same socket (the loader hands the rest of the stream to the helper as its
 * stdin/stdout) and sends its file writes over it.
 *
 * Design taken from XPSemu's wbwriter (patches 307/308/308b, same author).
 * The "stream the ELF, keep the socket, helper runs outside the sandbox"
 * mechanism is adapted from ProsperoEden (BlackBearReloaded)'s self-update kit,
 * GPL-3.0-or-later (headless/self_update_helper and
 * headless/update_check/self_update_protocol.h).
 *
 * Little-endian (both sides are the same console). The app sends a request
 * (32 bytes + payload); the helper always answers with one reply (24 bytes).
 * Requests and replies are 1:1 and in order on one connection.
 */
#ifndef XPS360_WRITER_PROTO_H_
#define XPS360_WRITER_PROTO_H_

#include <stdint.h>

#define XPW_MAGIC 0x31575058u /* bytes 'X' 'P' 'W' '1' */
#define XPW_PROTO_VERSION 1u
#define XPW_CHUNK (1u << 20) /* largest data payload in one WRITE */
#define XPW_MAX_PATH 1000u
#define XPW_LOADER_PORT 9021

enum {
  XPW_HELLO = 1,    /* result = version */
  XPW_OPEN = 2,     /* payload = path; result = handle (>= 1), aux = st_ino */
  XPW_WRITE = 3,    /* handle, off, payload = data; result = bytes written */
  XPW_FSYNC = 4,    /* handle */
  XPW_TRUNCATE = 5, /* handle, off = new size */
  XPW_CLOSE = 6,    /* handle */
  XPW_QUIT = 9      /* helper replies, then exits */
};

#pragma pack(push, 1)
typedef struct {
  uint32_t magic;  /* XPW_MAGIC */
  uint16_t op;     /* XPW_* */
  uint16_t flags;  /* 0 */
  uint32_t seq;    /* echoed */
  uint32_t handle; /* handle ops, else 0 */
  uint64_t off;    /* WRITE offset / TRUNCATE size */
  uint32_t dlen;   /* payload bytes */
  uint32_t pad;    /* 0 */
} XpwReq;          /* 32 bytes */

typedef struct {
  uint32_t magic;  /* XPW_MAGIC */
  uint16_t op;     /* echoed */
  int16_t status;  /* 0 ok, else -errno */
  uint32_t seq;    /* echoed */
  uint32_t result; /* see the ops */
  uint64_t aux;    /* OPEN: st_ino of the opened file */
} XpwRep;          /* 24 bytes */
#pragma pack(pop)

#endif  // XPS360_WRITER_PROTO_H_
