/*
 * XPS360: libc functions the PS5 doesn't bind (or that RADV/Xenia reach for),
 * bound with --defsym / --wrap in tools/link-title.sh and kept local.
 * The same stand-ins proven in the console probe (probe/probe.c, v2-v5).
 */
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>

uint64_t sceKernelReadTsc(void);

uid_t __wrap_geteuid(void) { return 0; }
gid_t __wrap_getegid(void) { return 0; }
/* Mesa keeps its disk cache only when real and effective ids match (P2 notes). */
uid_t __wrap_getuid(void) { return 0; }
gid_t __wrap_getgid(void) { return 0; }

int xp_mkstemp(char *tmpl) {
  size_t n = strlen(tmpl);
  if (n < 6) {
    errno = EINVAL;
    return -1;
  }
  for (int tries = 0; tries < 100; tries++) {
    uint64_t r = sceKernelReadTsc() + (uint64_t)tries * 7919u;
    for (int i = 0; i < 6; i++) {
      tmpl[n - 6 + i] = "abcdefghijklmnopqrstuvwxyz0123456789"[r % 36];
      r /= 36;
    }
    int fd = open(tmpl, O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd >= 0 || errno != EEXIST) return fd;
  }
  return -1;
}

ssize_t xp_readlink(const char *path, char *buf, size_t len) {
  (void)path;
  (void)buf;
  (void)len;
  errno = EINVAL;
  return -1;
}

/* timegm: struct tm in UTC -> seconds since 1970 (days-from-civil). */
#include <time.h>
time_t timegm(struct tm *tm) {
  long long y = tm->tm_year + 1900LL, m = tm->tm_mon + 1;
  y -= m <= 2;
  const long long era = (y >= 0 ? y : y - 399) / 400;
  const long long yoe = y - era * 400;
  const long long doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + tm->tm_mday - 1;
  const long long doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  const long long days = era * 146097 + doe - 719468;
  return (time_t)(days * 86400 + tm->tm_hour * 3600LL + tm->tm_min * 60LL + tm->tm_sec);
}

/* Interface index lookups: the console names no interfaces to an app. */
unsigned int if_nametoindex(const char *name) {
  (void)name;
  errno = ENXIO;
  return 0;
}
char *if_indextoname(unsigned int index, char *name) {
  (void)index;
  (void)name;
  errno = ENXIO;
  return 0;
}

/* Unbound on the console (run 1 import check, 2026-11-14). */
int xp_isatty(int fd) {
  (void)fd;
  errno = ENOTTY;
  return 0;
}
int xp_symlink(const char *target, const char *linkpath) {
  (void)target;
  (void)linkpath;
  errno = ENOTSUP;
  return -1;
}
int xp_link(const char *oldpath, const char *newpath) {
  (void)oldpath;
  (void)newpath;
  errno = ENOTSUP;
  return -1;
}
long xp_pathconf(const char *path, int name) {
  (void)path;
  switch (name) {
    case 4: /* _PC_NAME_MAX */
      return 255;
    case 5: /* _PC_PATH_MAX */
      return 1024;
    case 1: /* _PC_LINK_MAX */
      return 32767;
    default:
      errno = EINVAL;
      return -1;
  }
}

/*
 * C++ thread_local destructors (libc++abi's __cxa_thread_atexit_impl).
 * The SDK's version keeps each thread's list in a pthread key; on the
 * console a new thread can find another thread's stale value there, and
 * its run_destructors walked into garbage (runs 5-7: free() of 0x40260001a0,
 * a jump to 0x7eeffc003). Ours keeps the list in plain thread-local storage,
 * which starts empty on every thread, and Xenia's threads run it just before
 * they end (threading_ps5.cc ThreadStartRoutine). Bound with --defsym in
 * tools/link-title.sh in place of the SDK's.
 */
#include <stdlib.h>
struct xp_thread_dtor {
  void (*fn)(void *);
  void *obj;
  struct xp_thread_dtor *next;
};
static __thread struct xp_thread_dtor *xp_thread_dtors;

int xp___cxa_thread_atexit_impl(void (*fn)(void *), void *obj, void *dso) {
  (void)dso;
  struct xp_thread_dtor *d = (struct xp_thread_dtor *)malloc(sizeof(*d));
  if (!d) return -1;
  d->fn = fn;
  d->obj = obj;
  d->next = xp_thread_dtors;
  xp_thread_dtors = d;
  return 0;
}

/* Last registered first; a destructor may register more, which run too. */
void xp_run_thread_dtors(void) {
  while (xp_thread_dtors) {
    struct xp_thread_dtor *d = xp_thread_dtors;
    xp_thread_dtors = d->next;
    d->fn(d->obj);
    free(d);
  }
}

// nextafterf: new with Vulkan graphics (run 19); never seen bound on the
// console, so ours (IEEE-754 single, the usual bit-step).
float xp_nextafterf(float x, float y) {
  union { float f; uint32_t u; } a = {x};
  if (x != x || y != y) return x + y;
  if (x == y) return y;
  if (x == 0.0f) {
    a.u = 1;
    return y > 0.0f ? a.f : -a.f;
  }
  if ((x < y) == (x > 0.0f)) a.u++; else a.u--;
  return a.f;
}

// LLVM on the console (NP1) uses four more the console doesn't bind.
// Each answers "not available", which LLVM handles.
#include <pwd.h>
char *xp_strsignal(int sig) {
  (void)sig;
  return (char *)"signal";
}
int xp_posix_madvise(void *addr, size_t len, int advice) {
  (void)addr;
  (void)len;
  (void)advice;
  return 0;  // only a hint
}
int xp_mallctl(const char *name, void *oldp, size_t *oldlenp, void *newp,
               size_t newlen) {
  (void)name;
  (void)oldp;
  (void)oldlenp;
  (void)newp;
  (void)newlen;
  return ENOENT;  // jemalloc statistics: none here
}
int xp_getpwnam_r(const char *name, struct passwd *pwd, char *buf,
                  size_t buflen, struct passwd **result) {
  (void)name;
  (void)pwd;
  (void)buf;
  (void)buflen;
  *result = NULL;  // no such user (LLVM only expands "~" with it)
  return 0;
}

// Never seen bound on the console (link check, NP1): safe answers so a call
// can't jump to an empty import. LLVM counts cores with cpuset_getaffinity
// (an error makes it fall back), statfs/wait/wait4 aren't used by our paths.
#include <sys/types.h>
struct statfs;
int xp_cpuset_getaffinity(int level, int which, long long id, size_t setsize,
                          void *mask) {
  (void)level;
  (void)which;
  (void)id;
  (void)setsize;
  (void)mask;
  errno = EINVAL;
  return -1;
}
int xp_statfs(const char *path, struct statfs *buf) {
  (void)path;
  (void)buf;
  errno = ENOSYS;
  return -1;
}
pid_t xp_wait(int *status) {
  (void)status;
  errno = ECHILD;
  return -1;
}
pid_t xp_wait4(pid_t pid, int *status, int options, void *rusage) {
  (void)pid;
  (void)status;
  (void)options;
  (void)rusage;
  errno = ECHILD;
  return -1;
}
