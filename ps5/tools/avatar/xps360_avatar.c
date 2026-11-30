/*
 * XPS360 ui5: copies the console's cached PSN avatars to where the launcher
 * can read them. The app (xui360/profile.cc) streams this payload to the
 * payload loader (elfldr, 127.0.0.1:9021); it runs outside the app sandbox,
 * so it can read /system_data/priv/cache/profile/0x<USER>/avatar.png (the
 * app cannot), copies each one to /data/xps360/launcher/profile/
 * avatar_0x<USER>.png (mode 0666), writes "done <n>\n" to its stdout (the
 * app's socket) and exits. Reads only; touches nothing else.
 * Same loader mechanism as tools/writer (6p).
 */
#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int copy_file(const char *src, const char *dst) {
  int in = open(src, O_RDONLY);
  if (in < 0) return -1;
  char tmp[600];
  snprintf(tmp, sizeof(tmp), "%s.tmp", dst);
  int out = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0666);
  if (out < 0) {
    close(in);
    return -1;
  }
  static char buf[65536];
  long total = 0;
  for (;;) {
    ssize_t n = read(in, buf, sizeof(buf));
    if (n <= 0) break;
    if (write(out, buf, (size_t)n) != n) {
      total = -1;
      break;
    }
    total += n;
  }
  close(in);
  close(out);
  if (total <= 0) {
    unlink(tmp);
    return -1;
  }
  chmod(tmp, 0666);
  if (rename(tmp, dst) != 0) {
    unlink(tmp);
    return -1;
  }
  return 0;
}

/* XPS360 trophy: the console's own trophy tier pictures for the dashboard's
 * trophy lists. The system keeps them in its trophy video material,
 * /system_ex/priv_ex/share/trophy/material/for_video/compressed/trophy.zip:
 * Trophy/1920x1080/0N_<Tier>/ holds each tier's unlock animation as
 * transparent PNG frames, the last one the upright trophy. The app cannot
 * read /system_ex, so this copies each last frame's zip stream (deflate, as
 * stored) to /data/xps360/launcher/trophy/<Tier>.zdef - 4 bytes method, 4
 * bytes size, the stream - and the app inflates it (xui360/notify.cc). Once:
 * a file already there is kept. Returns the tiers present. */
static unsigned rd16(const unsigned char *p) { return p[0] | p[1] << 8; }
static unsigned rd32(const unsigned char *p) {
  return p[0] | p[1] << 8 | p[2] << 16 | (unsigned)p[3] << 24;
}
static int copy_trophy_tiers(void) {
  const char *zip_path =
      "/system_ex/priv_ex/share/trophy/material/for_video/compressed/trophy.zip";
  const char *tiers[4] = {"Bronze", "Silver", "Gold", "Platinum"};
  const char *dirs[4] = {"Trophy/1920x1080/03_Bronze/", "Trophy/1920x1080/02_Silver/",
                         "Trophy/1920x1080/01_Gold/", "Trophy/1920x1080/00_Platinum/"};
  mkdir("/data/xps360/launcher/trophy", 0777);
  chmod("/data/xps360/launcher/trophy", 0777);
  int have = 0, need = 0;
  for (int t = 0; t < 4; t++) {
    char dst[200];
    struct stat st;
    snprintf(dst, sizeof(dst), "/data/xps360/launcher/trophy/%s.zdef", tiers[t]);
    if (stat(dst, &st) == 0 && st.st_size > 8) have++;
    else need++;
  }
  if (!need) return have;
  int fd = open(zip_path, O_RDONLY);
  if (fd < 0) return have;
  struct stat zs;
  if (fstat(fd, &zs) != 0 || zs.st_size < 22) {
    close(fd);
    return have;
  }
  /* End of central directory: in the last 64 KB + 22 bytes. */
  static unsigned char tail[65536 + 22];
  off_t tail_at = zs.st_size > (off_t)sizeof(tail) ? zs.st_size - (off_t)sizeof(tail) : 0;
  ssize_t tn = pread(fd, tail, (size_t)(zs.st_size - tail_at), tail_at);
  long eocd = -1;
  for (long i = (long)tn - 22; i >= 0; i--) {
    if (rd32(tail + i) == 0x06054b50) {
      eocd = i;
      break;
    }
  }
  if (eocd < 0) {
    close(fd);
    return have;
  }
  unsigned cd_size = rd32(tail + eocd + 12), cd_off = rd32(tail + eocd + 16);
  static unsigned char cd[4 << 20];
  if (cd_size > sizeof(cd) || pread(fd, cd, cd_size, cd_off) != (ssize_t)cd_size) {
    close(fd);
    return have;
  }
  /* Each tier: the entry with the greatest name in its folder (the last frame). */
  char best[4][256] = {{0}};
  unsigned best_off[4] = {0}, best_csize[4] = {0}, best_usize[4] = {0}, best_method[4] = {0};
  for (unsigned at = 0; at + 46 <= cd_size;) {
    if (rd32(cd + at) != 0x02014b50) break;
    unsigned method = rd16(cd + at + 10), csize = rd32(cd + at + 20),
             usize = rd32(cd + at + 24), nlen = rd16(cd + at + 28),
             xlen = rd16(cd + at + 30), clen = rd16(cd + at + 32),
             loff = rd32(cd + at + 42);
    const char *name = (const char *)cd + at + 46;
    if (nlen < 255 && at + 46 + nlen <= cd_size) {
      char n[256];
      memcpy(n, name, nlen);
      n[nlen] = 0;
      size_t ln = strlen(n);
      for (int t = 0; t < 4; t++) {
        size_t dl = strlen(dirs[t]);
        if (strncmp(n, dirs[t], dl) == 0 && ln > 4 && strcmp(n + ln - 4, ".png") == 0 &&
            !strchr(n + dl, '/') && strcmp(n, best[t]) > 0) {
          strcpy(best[t], n);
          best_off[t] = loff;
          best_csize[t] = csize;
          best_usize[t] = usize;
          best_method[t] = method;
        }
      }
    }
    at += 46 + nlen + xlen + clen;
  }
  have = 0;
  static unsigned char data[4 << 20];
  for (int t = 0; t < 4; t++) {
    char dst[200], tmp[210];
    struct stat st;
    snprintf(dst, sizeof(dst), "/data/xps360/launcher/trophy/%s.zdef", tiers[t]);
    if (stat(dst, &st) == 0 && st.st_size > 8) {
      have++;
      continue;
    }
    if (!best[t][0] || best_csize[t] > sizeof(data) - 8 ||
        (best_method[t] != 0 && best_method[t] != 8)) {
      continue;
    }
    unsigned char lh[30];
    if (pread(fd, lh, 30, best_off[t]) != 30 || rd32(lh) != 0x04034b50) continue;
    off_t start = (off_t)best_off[t] + 30 + rd16(lh + 26) + rd16(lh + 28);
    unsigned char *p = data;
    p[0] = (unsigned char)best_method[t];
    p[1] = p[2] = p[3] = 0;
    p[4] = (unsigned char)best_usize[t];
    p[5] = (unsigned char)(best_usize[t] >> 8);
    p[6] = (unsigned char)(best_usize[t] >> 16);
    p[7] = (unsigned char)(best_usize[t] >> 24);
    if (pread(fd, data + 8, best_csize[t], start) != (ssize_t)best_csize[t]) continue;
    snprintf(tmp, sizeof(tmp), "%s.tmp", dst);
    int out = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0666);
    if (out < 0) continue;
    ssize_t w = write(out, data, best_csize[t] + 8);
    close(out);
    chmod(tmp, 0666);
    if (w == (ssize_t)(best_csize[t] + 8) && rename(tmp, dst) == 0) have++;
    else unlink(tmp);
  }
  close(fd);
  return have;
}

int main(void) {
  const char *root = "/system_data/priv/cache/profile";
  const char *dest = "/data/xps360/launcher/profile";
  mkdir("/data/xps360/launcher", 0777);
  mkdir(dest, 0777);
  chmod(dest, 0777);
  int copied = 0;
  DIR *d = opendir(root);
  if (d) {
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
      if (strncmp(e->d_name, "0x", 2) != 0 || strlen(e->d_name) > 32) continue;
      char src[300], dst[300];
      snprintf(src, sizeof(src), "%s/%s/avatar.png", root, e->d_name);
      snprintf(dst, sizeof(dst), "%s/avatar_%s.png", dest, e->d_name);
      if (copy_file(src, dst) == 0) copied++;
    }
    closedir(d);
  }
  int trophies = copy_trophy_tiers();
  char msg[64];
  int n = snprintf(msg, sizeof(msg), "done %d trophies %d\n", copied, trophies);
  (void)!write(1, msg, (size_t)n);
  return 0;
}
