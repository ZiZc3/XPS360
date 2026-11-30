/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 System Update extraction (sysupd). See sysupd_extract.h.             *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/sysupd_extract.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "mbedtls/aes.h"
#include "mbedtls/sha1.h"
#include "third_party/zlib-ng/zlib-ng.h"
#include "xenia/base/filesystem.h"
#include "xenia/base/logging.h"
#include "xenia/cpu/lzx.h"

extern "C" {
#include "third_party/FFmpeg/libavcodec/avcodec.h"
#include "third_party/FFmpeg/libavutil/channel_layout.h"
#include "third_party/FFmpeg/libavutil/mem.h"
}

namespace xps360::sysupd {

namespace {

using Bytes = std::vector<uint8_t>;

uint32_t Be32(const uint8_t* p) {
  return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3];
}
uint16_t Be16(const uint8_t* p) { return uint16_t(p[0] << 8 | p[1]); }
uint32_t Le32(const uint8_t* p) {
  return p[0] | p[1] << 8 | p[2] << 16 | uint32_t(p[3]) << 24;
}
uint16_t Le16(const uint8_t* p) { return uint16_t(p[0] | p[1] << 8); }
uint32_t Le24(const uint8_t* p) { return p[0] | p[1] << 8 | p[2] << 16; }
uint32_t Be24(const uint8_t* p) { return p[0] << 16 | p[1] << 8 | p[2]; }

// ------------------------------------------------------------ files
bool MakeDirs(const std::string& path) {
  for (size_t at = 1; at <= path.size(); ++at) {
    if (at == path.size() || path[at] == '/') {
      const std::string part = path.substr(0, at);
      if (mkdir(part.c_str(), 0755) != 0 && errno != EEXIST) return false;
    }
  }
  return true;
}

bool WriteFile(const std::string& path, const void* data, size_t size) {
  const size_t slash = path.rfind('/');
  if (slash != std::string::npos && !MakeDirs(path.substr(0, slash))) return false;
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return false;
  const bool ok = std::fwrite(data, 1, size, f) == size;
  return std::fclose(f) == 0 && ok;
}

// XPS360 sufix: the old version asked lstat() (fails on the console) and so
// removed nothing: dash.old from the first install stayed for good and every
// later swap failed at 99 % ("cannot move dash.new into place"). Now stat(),
// rmdir() for folders, and every failure is logged.
std::vector<std::string> Names(const std::string& dir) {
  std::vector<std::string> out;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) {
      const std::string n = e->d_name;
      if (n != "." && n != "..") out.push_back(n);
    }
    closedir(d);
  }
  return out;
}

bool RemoveTree(const std::string& path) {
  // stat(), not lstat(): lstat() fails on the console, so the old version
  // thought every folder was gone and removed nothing.
  struct stat st;
  if (stat(path.c_str(), &st) != 0) return true;
  if (S_ISDIR(st.st_mode)) {
    bool ok = true;
    for (const std::string& n : Names(path)) ok &= RemoveTree(path + "/" + n);
    if (rmdir(path.c_str()) == 0) return ok;
  } else if (unlink(path.c_str()) == 0) {
    return true;
  }
  XELOGW("XPS360 sysupd: cannot remove {} (errno {})", path, errno);
  return false;
}

bool Exists(const std::string& path) { return access(path.c_str(), F_OK) == 0; }

bool IsDir(const std::string& path) {
  struct stat st;
  return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

// Moves every file of |from| into |to| (over files already there), folders
// made as needed. Returns the files that could not be moved.
int MoveInto(const std::string& from, const std::string& to) {
  int bad = 0;
  if (!MakeDirs(to)) return 1;
  for (const std::string& n : Names(from)) {
    const std::string src = from + "/" + n, dst = to + "/" + n;
    if (IsDir(src)) {
      bad += MoveInto(src, dst);
      rmdir(src.c_str());
    } else if (std::rename(src.c_str(), dst.c_str()) != 0) {
      XELOGW("XPS360 sysupd: cannot move {} -> {} (errno {})", src, dst, errno);
      ++bad;
    }
  }
  return bad;
}

// ------------------------------------------------------------ zip
struct ZipEntry {
  uint16_t method = 0;
  uint32_t csize = 0, usize = 0, local = 0;
};

class Zip {
 public:
  ~Zip() {
    if (fd_ >= 0) close(fd_);
  }
  bool Open(const std::string& path, std::string* why) {
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
      *why = "cannot open the zip";
      return false;
    }
    struct stat st;
    fstat(fd_, &st);
    const int64_t size = st.st_size;
    const int64_t tail_len = std::min<int64_t>(size, 66000);
    Bytes tail(static_cast<size_t>(tail_len));
    if (pread(fd_, tail.data(), tail.size(), off_t(size - tail_len)) != tail_len) {
      *why = "zip read failed";
      return false;
    }
    int64_t eocd = -1;
    for (int64_t i = tail_len - 22; i >= 0; --i) {
      if (!std::memcmp(&tail[size_t(i)], "PK\x05\x06", 4)) {
        eocd = i;
        break;
      }
    }
    if (eocd < 0) {
      *why = "not a zip";
      return false;
    }
    const uint32_t cd_size = Le32(&tail[size_t(eocd) + 12]);
    const uint32_t cd_off = Le32(&tail[size_t(eocd) + 16]);
    Bytes cd(cd_size);
    if (pread(fd_, cd.data(), cd.size(), off_t(cd_off)) != ssize_t(cd_size)) {
      *why = "zip directory read failed";
      return false;
    }
    for (size_t at = 0; at + 46 <= cd.size() && !std::memcmp(&cd[at], "PK\x01\x02", 4);) {
      ZipEntry e;
      e.method = Le16(&cd[at + 10]);
      e.csize = Le32(&cd[at + 20]);
      e.usize = Le32(&cd[at + 24]);
      const uint16_t nl = Le16(&cd[at + 28]), xl = Le16(&cd[at + 30]),
                     cl = Le16(&cd[at + 32]);
      e.local = Le32(&cd[at + 42]);
      entries_[std::string(reinterpret_cast<const char*>(&cd[at + 46]), nl)] = e;
      at += 46 + nl + xl + cl;
    }
    return true;
  }
  bool Read(const std::string& name, Bytes* out, std::string* why) {
    auto it = entries_.find(name);
    if (it == entries_.end()) {
      *why = "the zip has no " + name;
      return false;
    }
    const ZipEntry& e = it->second;
    uint8_t lh[30];
    if (pread(fd_, lh, 30, off_t(e.local)) != 30 || std::memcmp(lh, "PK\x03\x04", 4)) {
      *why = name + ": bad local header";
      return false;
    }
    const off_t data = off_t(e.local) + 30 + Le16(lh + 26) + Le16(lh + 28);
    Bytes comp(e.csize);
    if (pread(fd_, comp.data(), comp.size(), data) != ssize_t(e.csize)) {
      *why = name + ": read failed";
      return false;
    }
    if (e.method == 0) {
      *out = std::move(comp);
      return true;
    }
    if (e.method != 8) {
      *why = name + ": zip method " + std::to_string(e.method);
      return false;
    }
    out->assign(e.usize, 0);
    zng_stream s = {};
    if (zng_inflateInit2(&s, -15) != Z_OK) {
      *why = "inflate init failed";
      return false;
    }
    s.next_in = comp.data();
    s.avail_in = uint32_t(comp.size());
    s.next_out = out->data();
    s.avail_out = uint32_t(out->size());
    const int rc = zng_inflate(&s, Z_FINISH);
    zng_inflateEnd(&s);
    if (rc != Z_STREAM_END || s.total_out != e.usize) {
      *why = name + ": inflate failed (" + std::to_string(rc) + ")";
      return false;
    }
    return true;
  }

 private:
  int fd_ = -1;
  std::map<std::string, ZipEntry> entries_;
};

// ------------------------------------------------------------ STFS
// Read-only CON/LIVE/PIRS (data blocks are plain); block math as xenia's
// StfsContainerDevice (stfs.py).
class Stfs {
 public:
  struct Entry {
    std::string name, path;
    bool dir = false, contiguous = false;
    uint32_t blocks = 0, start = 0, size = 0;
    int16_t parent = -1;
  };

  bool Open(const Bytes* d, std::string* why) {
    d_ = d;
    if (d->size() < 0xA000 || (std::memcmp(d->data(), "PIRS", 4) &&
                               std::memcmp(d->data(), "LIVE", 4) &&
                               std::memcmp(d->data(), "CON ", 4))) {
      *why = "not an STFS package";
      return false;
    }
    const uint8_t* h = d->data();
    const uint32_t header_size = Be32(h + 0x340);
    const uint8_t* vd = h + 0x379;
    const bool readonly = vd[2] & 1;
    bpht_ = readonly ? 1 : 2;
    base_ = (header_size + 0xFFF) & ~0xFFFu;
    const uint16_t ft_blocks = uint16_t(vd[3] | vd[4] << 8);
    const uint32_t ft_block = Le24(vd + 5);
    Bytes table;
    uint32_t blk = ft_block;
    for (uint16_t i = 0; i < ft_blocks; ++i) {
      const uint8_t* b = Block(blk);
      if (!b) {
        *why = "STFS file table out of range";
        return false;
      }
      table.insert(table.end(), b, b + 0x1000);
      blk = Next(blk);
    }
    std::vector<int> index_of(table.size() / 0x40, -1);
    for (size_t i = 0; i < table.size() / 0x40; ++i) {
      const uint8_t* e = &table[i * 0x40];
      const int nl = e[0x28] & 0x3F;
      if (!nl) continue;
      Entry en;
      en.name.assign(reinterpret_cast<const char*>(e), size_t(nl));
      en.dir = e[0x28] & 0x80;
      en.contiguous = e[0x28] & 0x40;
      en.blocks = Le24(e + 0x29);
      en.start = Le24(e + 0x2F);
      en.parent = int16_t(Be16(e + 0x32));
      en.size = Be32(e + 0x34);
      index_of[i] = int(entries_.size());
      entries_.push_back(en);
    }
    for (Entry& en : entries_) {
      std::string path = en.name;
      int p = en.parent;
      for (int guard = 0; p >= 0 && p < int(index_of.size()) && index_of[p] >= 0 &&
                          guard < 64; ++guard) {
        const Entry& up = entries_[size_t(index_of[p])];
        path = up.name + "/" + path;
        p = up.parent;
      }
      en.path = path;
    }
    return true;
  }
  const std::vector<Entry>& entries() const { return entries_; }
  const Entry* Find(const std::string& path) const {
    for (const Entry& e : entries_) {
      if (e.path == path) return &e;
    }
    return nullptr;
  }
  bool ReadFile(const Entry& e, Bytes* out) const {
    out->clear();
    out->reserve(size_t(e.blocks) * 0x1000);
    uint32_t blk = e.start;
    for (uint32_t i = 0; i < e.blocks; ++i) {
      const uint8_t* b = Block(blk);
      if (!b) return false;
      out->insert(out->end(), b, b + 0x1000);
      blk = e.contiguous ? blk + 1 : Next(blk);
    }
    if (out->size() < e.size) return false;
    out->resize(e.size);
    return true;
  }

 private:
  static constexpr uint32_t kPer[3] = {0xAA, 0xAA * 0xAA, 0xAA * 0xAA * 0xAA};
  const uint8_t* At(uint64_t off, size_t len) const {
    return off + len <= d_->size() ? d_->data() + off : nullptr;
  }
  const uint8_t* Block(uint32_t idx) const {
    uint64_t blk = idx;
    for (int lvl = 0; lvl < 3; ++lvl) {
      blk += uint64_t((idx + kPer[lvl]) / kPer[lvl]) * bpht_;
      if (idx < kPer[lvl]) break;
    }
    return At(base_ + (blk << 12), 0x1000);
  }
  uint32_t Next(uint32_t idx) const {
    uint64_t blk;
    if (idx < kPer[0]) {
      blk = 0;
    } else {
      blk = uint64_t(idx / kPer[0]) * (kPer[0] + bpht_);
      blk += uint64_t(idx / kPer[1] + 1) * bpht_;
      if (idx >= kPer[1]) blk += bpht_;
    }
    const uint8_t* rec = At(base_ + (blk << 12) + (idx % kPer[0]) * 0x18, 0x18);
    return rec ? Be24(rec + 0x15) : 0xFFFFFF;
  }

  const Bytes* d_ = nullptr;
  uint32_t bpht_ = 1;
  uint64_t base_ = 0;
  std::vector<Entry> entries_;
};

// ------------------------------------------------------------ XEX2
// Image (decrypted with the public retail key if needed, unpacked) and its
// resources (xex.py).
constexpr uint8_t kRetailKey[16] = {0x20, 0xB1, 0x85, 0xA5, 0x9D, 0x28, 0xFD, 0xC3,
                                    0x40, 0x58, 0x3F, 0xBB, 0x08, 0x96, 0xBF, 0x91};

void AesCbcDecrypt(const uint8_t key[16], const uint8_t* in, uint8_t* out, size_t len) {
  mbedtls_aes_context aes;
  mbedtls_aes_init(&aes);
  mbedtls_aes_setkey_dec(&aes, key, 128);
  uint8_t iv[16] = {};
  mbedtls_aes_crypt_cbc(&aes, MBEDTLS_AES_DECRYPT, len & ~size_t(15), iv, in, out);
  mbedtls_aes_free(&aes);
}

class Xex {
 public:
  bool Open(Bytes data, std::string* why) {
    d_ = std::move(data);
    if (d_.size() < 0x200 || std::memcmp(d_.data(), "XEX2", 4)) {
      *why = "not XEX2";
      return false;
    }
    pe_off_ = Be32(&d_[8]);
    sec_off_ = Be32(&d_[16]);
    const uint32_t n = Be32(&d_[20]);
    for (uint32_t i = 0; i < n && 0x18 + i * 8 + 8 <= d_.size(); ++i) {
      opt_[Be32(&d_[0x18 + i * 8])] = Be32(&d_[0x1C + i * 8]);
    }
    if (sec_off_ + 0x184 > d_.size()) {
      *why = "XEX security info out of range";
      return false;
    }
    image_size_ = Be32(&d_[sec_off_ + 4]);
    load_address_ = Be32(&d_[sec_off_ + 0x110]);
    return true;
  }
  // Optional header data (key & 0xFF: 0/1 = the value itself, 0xFF = sized
  // block, else n words).
  bool Opt(uint32_t key, const uint8_t** p, size_t* len) const {
    auto it = opt_.find(key);
    if (it == opt_.end()) return false;
    const uint32_t v = it->second;
    if ((key & 0xFF) == 0xFF) {
      if (v + 4 > d_.size()) return false;
      *len = Be32(&d_[v]);
    } else {
      *len = (key & 0xFF) * 4;
    }
    if (v + *len > d_.size()) return false;
    *p = &d_[v];
    return true;
  }
  bool Image(Bytes* out, std::string* why) const {
    const uint8_t* ff;
    size_t ff_len;
    if (!Opt(0x3FF, &ff, &ff_len) || ff_len < 8) {
      *why = "no file format info";
      return false;
    }
    const uint32_t info_size = Be32(ff);
    const uint16_t enc = Be16(ff + 4), comp = Be16(ff + 6);
    if (pe_off_ > d_.size()) {
      *why = "XEX data out of range";
      return false;
    }
    Bytes payload(d_.begin() + pe_off_, d_.end());
    if (enc == 1) {
      uint8_t session[16];
      AesCbcDecrypt(kRetailKey, &d_[sec_off_ + 0x150], session, 16);
      AesCbcDecrypt(session, payload.data(), payload.data(), payload.size());
    } else if (enc != 0) {
      *why = "XEX encryption " + std::to_string(enc);
      return false;
    }
    if (comp == 0) {
      *out = std::move(payload);
      return true;
    }
    if (comp == 1) {  // data / zero runs
      out->clear();
      size_t p = 0;
      for (uint32_t o = 8; o + 8 <= info_size && o + 8 <= ff_len; o += 8) {
        const uint32_t ds = Be32(ff + o), zs = Be32(ff + o + 4);
        if (p + ds > payload.size()) {
          *why = "XEX basic block out of range";
          return false;
        }
        out->insert(out->end(), payload.begin() + p, payload.begin() + p + ds);
        out->insert(out->end(), zs, 0);
        p += ds;
      }
      return true;
    }
    if (comp != 2 || ff_len < 36) {
      *why = "XEX compression " + std::to_string(comp);
      return false;
    }
    // SHA-1 chained blocks of length-prefixed LZX chunks.
    const uint32_t window = Be32(ff + 8);
    uint32_t bsize = Be32(ff + 12);
    uint8_t bhash[20];
    std::memcpy(bhash, ff + 16, 20);
    Bytes lzx;
    size_t p = 0;
    while (bsize) {
      if (p + bsize > payload.size() || bsize < 24) {
        *why = "XEX block out of range";
        return false;
      }
      const uint8_t* blk = &payload[p];
      uint8_t digest[20];
      mbedtls_sha1(blk, bsize, digest);
      if (std::memcmp(digest, bhash, 20)) {
        *why = "XEX block hash mismatch";
        return false;
      }
      const uint32_t next_size = Be32(blk);
      std::memcpy(bhash, blk + 4, 20);
      size_t q = 24;
      while (q + 2 <= bsize) {
        const uint32_t cs = Be16(blk + q);
        q += 2;
        if (!cs) break;
        if (q + cs > bsize) {
          *why = "XEX chunk out of range";
          return false;
        }
        lzx.insert(lzx.end(), blk + q, blk + q + cs);
        q += cs;
      }
      p += bsize;
      bsize = next_size;
    }
    out->assign(image_size_, 0);
    const int rc = lzx_decompress(lzx.data(), lzx.size(), out->data(), out->size(),
                                  window, nullptr, 0);
    if (rc != 0) {
      *why = "LZX failed (" + std::to_string(rc) + ")";
      return false;
    }
    return true;
  }
  // name -> bytes, cut from |image|.
  std::map<std::string, Bytes> Resources(const Bytes& image) const {
    std::map<std::string, Bytes> res;
    const uint8_t* b;
    size_t len;
    if (!Opt(0x2FF, &b, &len)) return res;
    for (size_t o = 4; o + 16 <= len; o += 16) {
      std::string name(reinterpret_cast<const char*>(b + o), 8);
      name = name.substr(0, name.find('\0'));
      const uint32_t addr = Be32(b + o + 8), size = Be32(b + o + 12);
      const uint64_t off = uint64_t(addr) - load_address_;
      if (addr < load_address_ || off + size > image.size()) continue;
      res[name] = Bytes(image.begin() + off, image.begin() + off + size);
    }
    return res;
  }

 private:
  Bytes d_;
  uint32_t pe_off_ = 0, sec_off_ = 0, image_size_ = 0, load_address_ = 0;
  std::map<uint32_t, uint32_t> opt_;
};

// ------------------------------------------------------------ XUIZ
std::map<std::string, Bytes> Xuiz(const Bytes& d) {
  std::map<std::string, Bytes> out;
  if (d.size() < 0x16 || std::memcmp(d.data(), "XUIZ", 4)) return out;
  const uint16_t count = Be16(&d[0x14]);
  size_t o = 0x16;
  struct E { std::string name; uint32_t off, size; };
  std::vector<E> ents;
  for (uint16_t i = 0; i < count && o + 9 <= d.size(); ++i) {
    const uint32_t size = Be32(&d[o]), off = Be32(&d[o + 4]);
    const uint8_t nl = d[o + 8];
    if (o + 9 + nl > d.size()) break;
    ents.push_back({std::string(reinterpret_cast<const char*>(&d[o + 9]), nl), off, size});
    o += 9 + nl;
  }
  for (const E& e : ents) {
    if (o + uint64_t(e.off) + e.size > d.size()) continue;
    out[e.name] = Bytes(d.begin() + o + e.off, d.begin() + o + e.off + e.size);
  }
  return out;
}

// ------------------------------------------------------------ XMA1 -> WAV
// RIFF XMA1 (tag 0x165): fmt = tag + 2 bytes, then XMAWAVEFORMAT as FFmpeg's
// extradata (riffdec.c); data in 2048-byte packets.
bool XmaToWav(const Bytes& riff, Bytes* wav, std::string* why) {
  if (riff.size() < 12 || std::memcmp(riff.data(), "RIFF", 4) ||
      std::memcmp(&riff[8], "WAVE", 4)) {
    *why = "not RIFF";
    return false;
  }
  const uint8_t* fmt = nullptr;
  uint32_t fmt_size = 0;
  const uint8_t* data = nullptr;
  uint32_t data_size = 0;
  for (size_t at = 12; at + 8 <= riff.size();) {
    const uint32_t size = Le32(&riff[at + 4]);
    const size_t avail = std::min<size_t>(size, riff.size() - at - 8);
    if (!std::memcmp(&riff[at], "fmt ", 4)) {
      fmt = &riff[at + 8];
      fmt_size = uint32_t(avail);
    } else if (!std::memcmp(&riff[at], "data", 4)) {
      data = &riff[at + 8];
      data_size = uint32_t(avail);
    }
    at += 8 + size + (size & 1);
  }
  if (!fmt || fmt_size < 32 || Le16(fmt) != 0x165 || !data) {
    *why = "not XMA1";
    return false;
  }
  const uint8_t* extra = fmt + 4;
  const int extra_size = int(fmt_size - 4);
  const int streams = extra[4];
  const int rate = int(Le32(extra + 12));
  int channels = 0;
  for (int i = 0; i < streams && 8 + i * 20 + 17 < extra_size; ++i) {
    channels += extra[8 + i * 20 + 17];
  }
  if (!rate || channels < 1 || channels > 2) {
    *why = "XMA1 " + std::to_string(channels) + " channels";
    return false;
  }
  const AVCodec* codec = avcodec_find_decoder(AV_CODEC_ID_XMA1);
  if (!codec) {
    *why = "no xma1 decoder";
    return false;
  }
  AVCodecContext* ctx = avcodec_alloc_context3(codec);
  ctx->sample_rate = rate;
  av_channel_layout_default(&ctx->ch_layout, channels);
  ctx->extradata = static_cast<uint8_t*>(
      av_mallocz(size_t(extra_size) + AV_INPUT_BUFFER_PADDING_SIZE));
  std::memcpy(ctx->extradata, extra, size_t(extra_size));
  ctx->extradata_size = extra_size;
  if (avcodec_open2(ctx, codec, nullptr) < 0) {
    avcodec_free_context(&ctx);
    *why = "xma1 open failed";
    return false;
  }
  std::vector<int16_t> pcm;
  AVFrame* frame = av_frame_alloc();
  AVPacket* pkt = av_packet_alloc();
  auto drain = [&] {
    while (avcodec_receive_frame(ctx, frame) == 0) {
      const int ch = std::min(frame->ch_layout.nb_channels, 2);
      for (int i = 0; i < frame->nb_samples; ++i) {
        for (int c = 0; c < channels; ++c) {
          float v = 0;
          const int src = std::min(c, ch - 1);
          if (frame->format == AV_SAMPLE_FMT_FLTP) {
            v = reinterpret_cast<const float*>(frame->extended_data[src])[i];
          } else if (frame->format == AV_SAMPLE_FMT_FLT) {
            v = reinterpret_cast<const float*>(frame->extended_data[0])[i * ch + src];
          } else if (frame->format == AV_SAMPLE_FMT_S16P) {
            v = reinterpret_cast<const int16_t*>(frame->extended_data[src])[i] / 32768.0f;
          }
          pcm.push_back(int16_t(std::clamp(v, -1.0f, 1.0f) * 32767.0f));
        }
      }
      av_frame_unref(frame);
    }
  };
  for (uint32_t at = 0; at < data_size; at += 2048) {
    const uint32_t n = std::min<uint32_t>(2048, data_size - at);
    if (av_new_packet(pkt, int(n)) < 0) break;
    std::memcpy(pkt->data, data + at, n);
    int rc;
    while ((rc = avcodec_send_packet(ctx, pkt)) == AVERROR(EAGAIN)) drain();
    av_packet_unref(pkt);
    drain();
    if (rc < 0 && rc != AVERROR(EAGAIN)) break;
  }
  avcodec_send_packet(ctx, nullptr);
  drain();
  av_packet_free(&pkt);
  av_frame_free(&frame);
  avcodec_free_context(&ctx);
  if (pcm.empty()) {
    *why = "xma1 gave no samples";
    return false;
  }
  // 16-bit PCM WAV.
  const uint32_t bytes = uint32_t(pcm.size() * 2);
  wav->resize(44 + bytes);
  uint8_t* w = wav->data();
  auto put32 = [](uint8_t* p, uint32_t v) {
    p[0] = uint8_t(v); p[1] = uint8_t(v >> 8); p[2] = uint8_t(v >> 16); p[3] = uint8_t(v >> 24);
  };
  auto put16 = [](uint8_t* p, uint16_t v) { p[0] = uint8_t(v); p[1] = uint8_t(v >> 8); };
  std::memcpy(w, "RIFF", 4);
  put32(w + 4, 36 + bytes);
  std::memcpy(w + 8, "WAVEfmt ", 8);
  put32(w + 16, 16);
  put16(w + 20, 1);
  put16(w + 22, uint16_t(channels));
  put32(w + 24, uint32_t(rate));
  put32(w + 28, uint32_t(rate * channels * 2));
  put16(w + 32, uint16_t(channels * 2));
  put16(w + 34, 16);
  std::memcpy(w + 36, "data", 4);
  put32(w + 40, bytes);
  std::memcpy(w + 44, pcm.data(), bytes);
  return true;
}

// ------------------------------------------------------------ asset map
// (container, xex, resource, XUIZ entry or "" = the raw resource)
struct Src {
  const char* container;  // "su" = su20076000_00000000, "root" = zip member
  const char* xex;
  const char* res;
  const char* entry;
};
struct Asset {
  std::string out;  // under dash/
  Src src;
};

std::vector<Asset> Sounds() {
  // The launcher's cue names (xui360/sound.cc) first: move / select / back /
  // pivot / start, then toast and the Guide, then the rest by their own role.
  std::vector<Asset> a = {
      {"sounds/move", {"su", "$flash_xam.xex", "shrdres", "btn_Focus.xma"}},
      {"sounds/select", {"su", "$flash_xam.xex", "shrdres", "btn_Select.xma"}},
      {"sounds/back", {"su", "$flash_xam.xex", "shrdres", "btn_Back.xma"}},
      {"sounds/pivot", {"su", "$flash_xam.xex", "shrdres", "tab_Switch.xma"}},
      {"sounds/start", {"su", "$flash_xam.xex", "shrdres", "btn_Select.xma"}},
      {"sounds/toast", {"su", "$flash_xam.xex", "skin", "NotifyPopup.xma"}},
      {"sounds/guide_open", {"su", "$flash_xam.xex", "xam", "HUD_open.xma"}},
      {"sounds/guide_close", {"su", "$flash_xam.xex", "xam", "HUD_close.xma"}},
      {"sounds/inactive_focus", {"su", "$flash_xam.xex", "shrdres", "btn_InactiveFocus.xma"}},
      {"sounds/inactive_select", {"su", "$flash_xam.xex", "shrdres", "btn_InactiveSelect.xma"}},
      {"sounds/guide_focus", {"su", "$flash_xam.xex", "skin", "btn_selectG.xma"}},
      {"sounds/guide_back", {"su", "$flash_xam.xex", "skin", "btn_backG.xma"}},
      {"sounds/keyboard_focus", {"su", "$flash_xam.xex", "skin", "vk_Focus.xma"}},
      {"sounds/keyboard_select", {"su", "$flash_xam.xex", "skin", "vk_Select.xma"}},
      {"sounds/channel_change", {"su", "$flash_xam.xex", "chnlchng", ""}},
      {"sounds/blade_open", {"su", "$flash_hud.xex", "hud", "BladeOpen.xma"}},
      {"sounds/blade_switch_1", {"su", "$flash_hud.xex", "hud", "BladeSwitch_1.xma"}},
      {"sounds/blade_switch_2", {"su", "$flash_hud.xex", "hud", "BladeSwitch_2.xma"}},
      {"sounds/blade_switch_3", {"su", "$flash_hud.xex", "hud", "BladeSwitch_3.xma"}},
      {"sounds/blade_switch_4", {"su", "$flash_hud.xex", "hud", "BladeSwitch_4.xma"}},
  };
  // The dashboard's channel / panel sounds.
  static const char* const kControlp[] = {
      "snd_channelup",  "snd_channeldown",    "snd_panelleft", "snd_panelright",
      "snd_buttonselect", "snd_buttonback",  "snd_transitionfrom",
      "snd_panelfold",  "snd_panelunfold",    "progress_meter"};
  static const char* const kHandles[] = {"snd_pageleft", "snd_pageright", "engage",
                                         "disengage", "wave_success", "handle_grab_1"};
  static std::vector<std::string> names;  // keeps the entry strings alive
  if (names.empty()) {
    for (const char* n : kControlp) names.push_back(std::string(n) + ".xma");
    for (const char* n : kHandles) names.push_back(std::string("..\\handles\\") + n + ".xma");
  }
  size_t k = 0;
  for (const char* n : kControlp) {
    a.push_back({std::string("sounds/dash_") + n, {"root", "dash.xex", "controlp", names[k++].c_str()}});
  }
  for (const char* n : kHandles) {
    a.push_back({std::string("sounds/dash_") + n, {"root", "dash.xex", "controlp", names[k++].c_str()}});
  }
  return a;
}

const std::vector<Asset>& Images() {
  static const std::vector<Asset> a = {
      {"images/xenonLogo.png", {"su", "$flash_xam.xex", "xam", "xenonLogo.png"}},
      {"images/Achievement.png", {"su", "$flash_xam.xex", "xam", "Achievement.png"}},
      {"images/AvatarAward.png", {"su", "$flash_xam.xex", "xam", "AvatarAward.png"}},
      {"images/xboxLogo.png", {"root", "dash.xex", "dashcomm", "xboxLogo.png"}},
      {"images/XboxLogoHoriz.png", {"root", "dash.xex", "dashcomm", "XboxLogoHoriz.png"}},
      {"images/LiveLogo.png", {"root", "dash.xex", "dashcomm", "LiveLogo.png"}},
      {"images/oobe_bg.jpg", {"root", "dash.xex", "dashcomm", "oobe_bg.jpg"}},
      {"images/aura_background.jpg", {"root", "dash.xex", "controlp", "aura_background.jpg"}},
      {"images/SphereHighlight.png", {"root", "dash.xex", "controlp", "SphereHighlight.png"}},
      {"images/DefaultBoxArt.jpg", {"root", "dash.xex", "SharedUI", "DefaultBoxArt.jpg"}},
  };
  return a;
}

std::string JsonEscape(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '\\' || c == '"') o += '\\';
    o += c;
  }
  return o;
}

}  // namespace

bool ExtractSystemUpdate(const std::string& zip_path, const std::string& dash_dir,
                         const std::string& bootanim_path,
                         const std::string& sha256_hex, ExtractProgress* progress,
                         std::string* why) {
  const auto t0 = std::chrono::steady_clock::now();
  constexpr const char* kUpd = "$SystemUpdate/";
  const std::vector<Asset> sounds = Sounds();
  const std::vector<Asset>& images = Images();
  // Steps: 3 zip members, 4 XEX images, sounds, images, themes, swap.
  progress->total.store(3 + 4 + int(sounds.size()) + int(images.size()) + 2);
  progress->done.store(0);
  auto step = [&] { progress->done.fetch_add(1); };

  Zip zip;
  if (!zip.Open(zip_path, why)) return false;
  Bytes su_bytes, dashpack_bytes, dash_xex;
  if (!zip.Read(std::string(kUpd) + "su20076000_00000000", &su_bytes, why)) return false;
  step();
  if (!zip.Read(std::string(kUpd) + "FFFE07DF00000006", &dashpack_bytes, why)) return false;
  step();
  if (!zip.Read(std::string(kUpd) + "dash.xex", &dash_xex, why)) return false;
  step();
  Stfs su;
  if (!su.Open(&su_bytes, why)) {
    *why = "su20076000_00000000: " + *why;
    return false;
  }

  // XEX images -> resources, once per XEX.
  std::map<std::string, std::map<std::string, Bytes>> res_of;
  auto load_xex = [&](const std::string& key, Bytes data) -> bool {
    Xex x;
    Bytes image;
    if (!x.Open(std::move(data), why) || !x.Image(&image, why)) {
      *why = key + ": " + *why;
      return false;
    }
    res_of[key] = x.Resources(image);
    step();
    return true;
  };
  for (const char* name : {"$flash_xam.xex", "$flash_hud.xex"}) {
    const Stfs::Entry* e = su.Find(name);
    Bytes data;
    if (!e || !su.ReadFile(*e, &data)) {
      *why = std::string("no ") + name + " in the flash package";
      return false;
    }
    if (!load_xex(std::string("su:") + name, std::move(data))) return false;
  }
  if (!load_xex("root:dash.xex", std::move(dash_xex))) return false;
  dash_xex.clear();
  Bytes bootanim;
  {
    const Stfs::Entry* e = su.Find("$flash_bootanim.xex");
    if (!e || !su.ReadFile(*e, &bootanim) || bootanim.size() < 4 ||
        std::memcmp(bootanim.data(), "XEX2", 4)) {
      *why = "no $flash_bootanim.xex in the flash package";
      return false;
    }
    step();
  }
  std::map<std::string, std::map<std::string, Bytes>> xuiz_cache;
  auto get = [&](const Src& s, Bytes* out) -> bool {
    const std::string key = std::string(s.container) + ":" + s.xex;
    auto x = res_of.find(key);
    if (x == res_of.end()) return false;
    auto r = x->second.find(s.res);
    if (r == x->second.end()) return false;
    if (!*s.entry) {
      *out = r->second;
      return true;
    }
    const std::string ck = key + ":" + s.res;
    auto c = xuiz_cache.find(ck);
    if (c == xuiz_cache.end()) c = xuiz_cache.emplace(ck, Xuiz(r->second)).first;
    auto f = c->second.find(s.entry);
    if (f == c->second.end()) return false;
    *out = f->second;
    return true;
  };

  // Stage everything in <dash>.new.
  const std::string stage = dash_dir + ".new";
  RemoveTree(stage);
  if (!MakeDirs(stage)) {
    *why = "cannot make " + stage;
    return false;
  }
  std::string index = "{\n \"update\": \"2.0.17559.0\",\n \"sha256\": \"" + sha256_hex +
                      "\",\n \"files\": {\n";
  int files = 0;
  bool first = true;
  auto note = [&](const std::string& rel, const std::string& from) {
    index += std::string(first ? "" : ",\n") + "  \"" + JsonEscape(rel) + "\": \"" +
             JsonEscape(from) + "\"";
    first = false;
    progress->files.store(++files);
  };
  auto put = [&](const std::string& rel, const Bytes& data) -> bool {
    if (!WriteFile(stage + "/" + rel, data.data(), data.size())) {
      *why = "cannot write " + rel + " (space?)";
      return false;
    }
    return true;
  };
  auto src_text = [](const Src& s) {
    return std::string(s.container) + ":" + s.xex + ":" + s.res +
           (*s.entry ? std::string(":") + s.entry : std::string());
  };
  int sounds_ok = 0;
  for (const Asset& a : sounds) {
    Bytes riff, wav;
    std::string err;
    if (!get(a.src, &riff)) {
      XELOGW("XPS360 sysupd: {} not found ({})", a.out, src_text(a.src));
    } else if (!XmaToWav(riff, &wav, &err)) {
      XELOGW("XPS360 sysupd: {}: {}", a.out, err);
    } else {
      if (!put(a.out + ".wav", wav)) return false;
      note(a.out + ".wav", src_text(a.src));
      progress->sounds.store(++sounds_ok);
    }
    step();
  }
  if (sounds_ok < 5) {
    *why = "only " + std::to_string(sounds_ok) + " sounds decoded";
    return false;
  }
  for (const Asset& a : images) {
    Bytes data;
    if (!get(a.src, &data)) {
      XELOGW("XPS360 sysupd: {} not found ({})", a.out, src_text(a.src));
    } else {
      if (!put(a.out, data)) return false;
      note(a.out, src_text(a.src));
    }
    step();
  }
  // Wallpapers and the Metro theme layers (DashPack).
  {
    Stfs dp;
    if (!dp.Open(&dashpack_bytes, why)) {
      *why = "FFFE07DF00000006: " + *why;
      return false;
    }
    for (const Stfs::Entry& e : dp.entries()) {
      if (e.dir || e.path.compare(0, 5, "Theme") != 0) continue;
      Bytes data;
      if (!dp.ReadFile(e, &data)) continue;
      const std::string rel =
          "themes/" + e.path + (e.path.find("/Wallpaper") != std::string::npos ? ".jpg" : "");
      if (!put(rel, data)) return false;
      note(rel, "FFFE07DF00000006:" + e.path);
    }
    step();
  }
  index += ",\n  \"../../system/flash/bootanim.xex\": \"su20076000_00000000:$flash_bootanim.xex\"";
  index += "\n }\n}\n";
  if (!WriteFile(stage + "/index.json", index.data(), index.size())) {
    *why = "cannot write index.json";
    return false;
  }
  ++files;

  // Swap in: the boot intro, then the dash folder.
  const std::string boot_tmp = bootanim_path + ".new";
  if (!WriteFile(boot_tmp, bootanim.data(), bootanim.size()) ||
      std::rename(boot_tmp.c_str(), bootanim_path.c_str()) != 0) {
    std::remove(boot_tmp.c_str());
    RemoveTree(stage);
    *why = "cannot write " + bootanim_path;
    return false;
  }
  ++files;
  const std::string old = dash_dir + ".old";
  if (!RemoveTree(old)) XELOGW("XPS360 sysupd: could not remove all of {}", old);
  const bool had_dash = IsDir(dash_dir);
  const bool moved_aside = had_dash && std::rename(dash_dir.c_str(), old.c_str()) == 0;
  if (had_dash && !moved_aside) {
    XELOGW("XPS360 sysupd: cannot move {} aside (errno {}) - files go in over it",
           dash_dir, errno);
  }
  if ((had_dash && !moved_aside) || std::rename(stage.c_str(), dash_dir.c_str()) != 0) {
    // XPS360 sufix: no folder swap possible - move the new files in one by
    // one over the old ones. Only a missing index.json is a real failure.
    const int bad = MoveInto(stage, dash_dir);
    RemoveTree(stage);
    if (!Exists(dash_dir + "/index.json") || bad > 0) {
      XELOGW("XPS360 sysupd: {} files not moved into {}", bad, dash_dir);
    }
    if (!Exists(dash_dir + "/index.json")) {
      if (moved_aside) std::rename(old.c_str(), dash_dir.c_str());
      *why = "cannot move " + stage + " into place";
      return false;
    }
  }
  if (!RemoveTree(old)) XELOGW("XPS360 sysupd: could not remove all of {}", old);
  step();
  progress->files.store(files);
  progress->done.store(progress->total.load());
  XELOGI("XPS360 sysupd: extracted {} files ({} sounds) in {} ms", files, sounds_ok,
         std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now() - t0)
             .count());
  return true;
}

}  // namespace xps360::sysupd
