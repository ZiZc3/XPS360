/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 trainer (cheats). See trainer.h.                                    *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/trainer.h"

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>

#include "mbedtls/aes.h"
#include "mbedtls/sha1.h"  // XPS360 tpack: git blob ids
#include "xenia/app_ps5/xui360/net_download.h"
#include "xenia/app_ps5/xui360/net_http.h"
#include "xenia/app_ps5/xui360/notify.h"  // XPS360 nt
#include "xenia/app_ps5/xui360/i18n.h"    // XPS360 lang
#include "xenia/base/byte_order.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/threading.h"
#include "xenia/cpu/backend/x64/x64_backend.h"
#include "xenia/cpu/backend/x64/x64_code_cache.h"
#include "xenia/cpu/backend/x64/x64_function.h"
#include "xenia/cpu/lzx.h"
#include "xenia/cpu/processor.h"
#include "xenia/cpu/xex_module.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/user_module.h"
#include "xenia/kernel/util/xex2_info.h"
#include "xenia/kernel/xthread.h"
#include "xenia/memory.h"
#include "xenia/patcher/plugin_loader.h"

DEFINE_bool(ps5_trainer, false,
            "XPS360 trainer: load this game's Aurora trainer "
            "(/data/xps360/trainers/<TITLEID>/*.xex) with it, so its cheats can "
            "be used (Game Options > Patches & DLCs, Guide > Settings > Game). "
            "Set in the game's own toml. The session runs without the native "
            "CPU tier (way 3).",
            "XPS360");
DEFINE_string(ps5_trainer_cheats, "",
              "XPS360 trainer: the cheats on when the game starts, "
              "\"+Name|-Name\" (names of the trainer's manifest). All off "
              "unless named here.",
              "XPS360");
DEFINE_string(ps5_trainer_file, "",
              "XPS360 trainer: which .xex of the title's trainer folder (empty: "
              "the first by name).",
              "XPS360");
DEFINE_string(ps5_trainer_peek, "",
              "XPS360 trainer (debugging): guest addresses (hex, comma "
              "separated) whose words are logged with the trainer's state.",
              "XPS360");
DEFINE_int32(ps5_trainer_tu, -1,
             "XPS360 trainer: the title update number trainers are told (-1: "
             "0 without an installed title update, else the highest one "
             "the trainer lists).",
             "XPS360");
DEFINE_bool(ps5_trainer_code_watch, true,
            "XPS360 trainer: find the game code the trainer rewrites and let "
            "the JIT compile it again (off: its code patches never show).",
            "XPS360");

// Emulator::CompleteLaunch calls it after the plugins (patch_src_ps5.py
// "trainer"; core code cannot name the app).
extern void (*xps360_trainer_launch_hook)(xe::kernel::KernelState*,
                                          xe::patcher::PluginLoader*, uint32_t);

namespace xps360::trainer {
using xps360::xui::i18n::TF;  // XPS360 lang
namespace i18n = xps360::xui::i18n;
namespace {

// ------------------------------------------------------------ small helpers
uint32_t Be32(const uint8_t* p) {
  return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) |
         uint32_t(p[3]);
}
uint16_t Be16(const uint8_t* p) { return uint16_t((p[0] << 8) | p[1]); }

std::vector<uint8_t> ReadAll(const std::string& path, size_t max) {
  std::vector<uint8_t> out;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return out;
  uint8_t buf[65536];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
    out.insert(out.end(), buf, buf + n);
    if (out.size() > max) {
      out.clear();
      break;
    }
  }
  std::fclose(f);
  return out;
}

std::string ReadText(const std::string& path) {
  const std::vector<uint8_t> d = ReadAll(path, 4 << 20);
  return std::string(d.begin(), d.end());
}

bool WriteText(const std::string& path, const std::string& text) {
  const std::string tmp = path + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) return false;
  const bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size();
  std::fclose(f);
  return ok && std::rename(tmp.c_str(), path.c_str()) == 0;
}

void MakeDirs(const std::string& path) {
  for (size_t at = 1; at <= path.size(); ++at) {
    if (at == path.size() || path[at] == '/') {
      mkdir(path.substr(0, at).c_str(), 0777);
    }
  }
}

std::string Lower(std::string s) {
  for (char& c : s) c = char(std::tolower(uint8_t(c)));
  return s;
}

std::string Hex8(uint32_t v) {
  char b[16];
  std::snprintf(b, sizeof(b), "%08X", v);
  return b;
}

void AppendUtf8(std::string& out, uint32_t c) {
  if (c < 0x80) {
    out += char(c);
  } else if (c < 0x800) {
    out += char(0xC0 | (c >> 6));
    out += char(0x80 | (c & 0x3F));
  } else if (c < 0x10000) {
    out += char(0xE0 | (c >> 12));
    out += char(0x80 | ((c >> 6) & 0x3F));
    out += char(0x80 | (c & 0x3F));
  } else {
    out += char(0xF0 | (c >> 18));
    out += char(0x80 | ((c >> 12) & 0x3F));
    out += char(0x80 | ((c >> 6) & 0x3F));
    out += char(0x80 | (c & 0x3F));
  }
}

// ------------------------------------------------------------ a tiny JSON
struct JValue {
  enum Type { kNull, kBool, kNumber, kString, kArray, kObject } type = kNull;
  bool b = false;
  double n = 0;
  std::string s;
  std::vector<JValue> a;
  std::vector<std::pair<std::string, JValue>> o;
  const JValue* Get(const char* key) const {
    for (const auto& [k, v] : o) {
      if (k == key) return &v;
    }
    return nullptr;
  }
  std::string Str(const char* key) const {
    const JValue* v = Get(key);
    return v && v->type == kString ? v->s : std::string();
  }
};

class JParser {
 public:
  explicit JParser(const std::string& t) : t_(t) {}
  bool Parse(JValue* out) {
    if (!Value(out, 0)) return false;
    Ws();
    return true;
  }

 private:
  void Ws() {
    while (i_ < t_.size() && (t_[i_] == ' ' || t_[i_] == '\t' || t_[i_] == '\r' ||
                              t_[i_] == '\n')) {
      ++i_;
    }
  }
  bool Lit(const char* w) {
    const size_t n = std::strlen(w);
    if (t_.compare(i_, n, w) != 0) return false;
    i_ += n;
    return true;
  }
  bool Hex4(uint32_t* v) {
    if (i_ + 4 > t_.size()) return false;
    *v = 0;
    for (int k = 0; k < 4; ++k) {
      const char c = t_[i_++];
      *v <<= 4;
      if (c >= '0' && c <= '9') *v |= uint32_t(c - '0');
      else if (c >= 'a' && c <= 'f') *v |= uint32_t(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') *v |= uint32_t(c - 'A' + 10);
      else return false;
    }
    return true;
  }
  bool String(std::string* out) {
    if (i_ >= t_.size() || t_[i_] != '"') return false;
    ++i_;
    while (i_ < t_.size()) {
      const char c = t_[i_++];
      if (c == '"') return true;
      if (c != '\\') {
        *out += c;
        continue;
      }
      if (i_ >= t_.size()) return false;
      const char e = t_[i_++];
      switch (e) {
        case 'n': *out += '\n'; break;
        case 't': *out += '\t'; break;
        case 'r': *out += '\r'; break;
        case 'b': *out += '\b'; break;
        case 'f': *out += '\f'; break;
        case 'u': {
          uint32_t v;
          if (!Hex4(&v)) return false;
          if (v >= 0xD800 && v < 0xDC00 && t_.compare(i_, 2, "\\u") == 0) {
            i_ += 2;
            uint32_t lo;
            if (!Hex4(&lo)) return false;
            v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
          }
          AppendUtf8(*out, v);
          break;
        }
        default: *out += e; break;
      }
    }
    return false;
  }
  bool Value(JValue* v, int depth) {
    if (depth > 32) return false;
    Ws();
    if (i_ >= t_.size()) return false;
    const char c = t_[i_];
    if (c == '{') {
      v->type = JValue::kObject;
      ++i_;
      Ws();
      if (i_ < t_.size() && t_[i_] == '}') {
        ++i_;
        return true;
      }
      while (true) {
        Ws();
        std::string key;
        if (!String(&key)) return false;
        Ws();
        if (i_ >= t_.size() || t_[i_] != ':') return false;
        ++i_;
        JValue item;
        if (!Value(&item, depth + 1)) return false;
        v->o.emplace_back(std::move(key), std::move(item));
        Ws();
        if (i_ < t_.size() && t_[i_] == ',') {
          ++i_;
          continue;
        }
        if (i_ < t_.size() && t_[i_] == '}') {
          ++i_;
          return true;
        }
        return false;
      }
    }
    if (c == '[') {
      v->type = JValue::kArray;
      ++i_;
      Ws();
      if (i_ < t_.size() && t_[i_] == ']') {
        ++i_;
        return true;
      }
      while (true) {
        JValue item;
        if (!Value(&item, depth + 1)) return false;
        v->a.push_back(std::move(item));
        Ws();
        if (i_ < t_.size() && t_[i_] == ',') {
          ++i_;
          continue;
        }
        if (i_ < t_.size() && t_[i_] == ']') {
          ++i_;
          return true;
        }
        return false;
      }
    }
    if (c == '"') {
      v->type = JValue::kString;
      return String(&v->s);
    }
    if (Lit("true")) {
      v->type = JValue::kBool;
      v->b = true;
      return true;
    }
    if (Lit("false")) {
      v->type = JValue::kBool;
      return true;
    }
    if (Lit("null")) return true;
    const char* start = t_.c_str() + i_;
    char* end = nullptr;
    v->n = std::strtod(start, &end);
    if (end == start) return false;
    v->type = JValue::kNumber;
    i_ += size_t(end - start);
    return true;
  }
  const std::string& t_;
  size_t i_ = 0;
};

// ------------------------------------------------------------ XEX
const uint8_t kRetailKey[16] = {0x20, 0xB1, 0x85, 0xA5, 0x9D, 0x28, 0xFD, 0xC3,
                                0x40, 0x58, 0x3F, 0xBB, 0x08, 0x96, 0xBF, 0x91};
const uint8_t kDevkitKey[16] = {};

void AesSessionKey(const uint8_t master[16], const uint8_t* wrapped, uint8_t out[16]) {
  mbedtls_aes_context ctx;
  mbedtls_aes_init(&ctx);
  mbedtls_aes_setkey_dec(&ctx, master, 128);
  mbedtls_aes_crypt_ecb(&ctx, MBEDTLS_AES_DECRYPT, wrapped, out);
  mbedtls_aes_free(&ctx);
}

std::vector<uint8_t> AesCbc(const uint8_t key[16], const uint8_t* in, size_t n) {
  std::vector<uint8_t> out(in, in + n);
  const size_t whole = n & ~size_t(15);
  if (!whole) return out;
  mbedtls_aes_context ctx;
  mbedtls_aes_init(&ctx);
  mbedtls_aes_setkey_dec(&ctx, key, 128);
  uint8_t iv[16] = {};
  mbedtls_aes_crypt_cbc(&ctx, MBEDTLS_AES_DECRYPT, whole, iv, in, out.data());
  mbedtls_aes_free(&ctx);
  return out;
}

// The XEX's memory image (encryption + basic / LZX compression undone).
bool BuildImage(const std::vector<uint8_t>& file, uint32_t pe_off, uint32_t ff,
                const uint8_t* key, uint32_t image_size, std::vector<uint8_t>* image,
                std::string* why) {
  if (ff + 8 > file.size() || pe_off > file.size()) {
    *why = "bad file format header";
    return false;
  }
  const uint32_t info_size = Be32(&file[ff]);
  const uint16_t enc = Be16(&file[ff + 4]);
  const uint16_t comp = Be16(&file[ff + 6]);
  std::vector<uint8_t> data =
      enc ? AesCbc(key, file.data() + pe_off, file.size() - pe_off)
          : std::vector<uint8_t>(file.begin() + pe_off, file.end());
  image->assign(image_size, 0);
  if (comp == 0) {
    std::memcpy(image->data(), data.data(), std::min<size_t>(image_size, data.size()));
  } else if (comp == 1) {
    size_t src = 0, dst = 0;
    for (uint32_t at = ff + 8; at + 8 <= ff + info_size && at + 8 <= file.size(); at += 8) {
      const uint32_t data_size = Be32(&file[at]);
      const uint32_t zero_size = Be32(&file[at + 4]);
      if (src + data_size > data.size() || dst + data_size + zero_size > image_size) {
        *why = "basic compression out of range";
        return false;
      }
      std::memcpy(image->data() + dst, data.data() + src, data_size);
      src += data_size;
      dst += data_size + zero_size;
    }
  } else if (comp == 2) {
    if (ff + 16 > file.size()) {
      *why = "bad LZX header";
      return false;
    }
    const uint32_t window = Be32(&file[ff + 8]);
    uint32_t block_size = Be32(&file[ff + 12]);
    std::vector<uint8_t> stream;
    size_t p = 0;
    while (block_size) {
      if (p + block_size > data.size() || block_size < 24) {
        *why = "LZX block out of range";
        return false;
      }
      const uint8_t* blk = data.data() + p;
      const uint32_t next = Be32(blk);
      size_t q = 24;
      while (q + 2 <= block_size) {
        const uint16_t chunk = Be16(blk + q);
        q += 2;
        if (!chunk) break;
        if (q + chunk > block_size) {
          *why = "LZX chunk out of range";
          return false;
        }
        stream.insert(stream.end(), blk + q, blk + q + chunk);
        q += chunk;
      }
      p += block_size;
      block_size = next;
    }
    if (lzx_decompress(stream.data(), stream.size(), image->data(), image_size, window,
                       nullptr, 0) != 0) {
      *why = "LZX decompression failed";
      return false;
    }
  } else {
    *why = "compression type " + std::to_string(comp) + " not supported";
    return false;
  }
  if (image_size < 2 || (*image)[0] != 'M' || (*image)[1] != 'Z') {
    *why = "no PE image (wrong key?)";
    return false;
  }
  return true;
}

// The cheat names a manifest and a running trainer share: case, spaces,
// punctuation and a plural "s" do not count ("Easy Kills" = "Easy Kill").
std::string Norm(const std::string& s) {
  std::string n;
  for (char c : s) {
    if (std::isalnum(uint8_t(c))) n += char(std::tolower(uint8_t(c)));
  }
  if (n.size() > 3 && n.back() == 's') n.pop_back();
  return n;
}

}  // namespace

std::string Dir(uint32_t title_id) { return std::string(kRoot) + "/" + Hex8(title_id); }

Info ReadTrainer(const std::string& path) {
  Info info;
  info.path = path;
  const size_t slash = path.find_last_of('/');
  info.file = slash == std::string::npos ? path : path.substr(slash + 1);
  const std::vector<uint8_t> f = ReadAll(path, 16 << 20);
  if (f.size() < 24 || std::memcmp(f.data(), "XEX2", 4) != 0) {
    info.error = f.empty() ? "cannot read the file" : "not an XEX2 file";
    return info;
  }
  const uint32_t pe_off = Be32(&f[8]);
  const uint32_t sec = Be32(&f[16]);
  const uint32_t count = Be32(&f[20]);
  uint32_t ff = 0, res = 0;
  for (uint32_t i = 0; i < count && 24 + i * 8 + 8 <= f.size(); ++i) {
    const uint32_t key = Be32(&f[24 + i * 8]);
    const uint32_t value = Be32(&f[24 + i * 8 + 4]);
    if (key == 0x000003FF) ff = value;
    if (key == 0x000002FF) res = value;
  }
  if (!ff || sec + 0x170 > f.size()) {
    info.error = "XEX headers missing";
    return info;
  }
  const uint32_t image_size = Be32(&f[sec + 4]);
  const uint32_t load = Be32(&f[sec + 0x110]);
  if (image_size == 0 || image_size > (64u << 20)) {
    info.error = "bad image size";
    return info;
  }
  std::vector<uint8_t> image;
  std::string why;
  bool built = false;
  for (const uint8_t* master : {kRetailKey, kDevkitKey}) {
    uint8_t key[16];
    AesSessionKey(master, &f[sec + 0x150], key);
    if (BuildImage(f, pe_off, ff, key, image_size, &image, &why)) {
      built = true;
      break;
    }
  }
  if (!built) {
    info.error = why;
    return info;
  }
  info.ok = true;
  if (!res || res + 4 > f.size()) return info;
  const uint32_t res_size = Be32(&f[res]);
  for (uint32_t at = res + 4; at + 16 <= res + res_size && at + 16 <= f.size(); at += 16) {
    char name[9] = {};
    std::memcpy(name, &f[at], 8);
    if (std::string(name) != "aurora") continue;
    const uint32_t address = Be32(&f[at + 8]);
    const uint32_t size = Be32(&f[at + 12]);
    if (address < load || address - load + uint64_t(size) > image.size()) break;
    const std::string json(reinterpret_cast<const char*>(image.data() + (address - load)),
                           size);
    JValue root;
    if (!JParser(json).Parse(&root) || root.type != JValue::kObject) {
      info.error = "its manifest is not readable";
      break;
    }
    info.has_manifest = true;
    if (const JValue* h = root.Get("header")) info.engine = h->Str("engine");
    if (const JValue* e = root.Get("execinfo")) {
      if (const JValue* t = e->Get("titleid"); t && t->type == JValue::kNumber) {
        info.title_id = uint32_t(int64_t(t->n));
      }
      if (const JValue* tu = e->Get("tuver"); tu && tu->type == JValue::kArray) {
        for (const JValue& v : tu->a) {
          if (v.type == JValue::kNumber && v.n >= 0) info.tus.push_back(int(v.n));
        }
      }
    }
    if (const JValue* m = root.Get("metadata")) {
      info.name = m->Str("displayname");
      info.author = m->Str("author");
      info.version = m->Str("version");
      info.description = m->Str("description");
      if (const JValue* c = m->Get("cheats"); c && c->type == JValue::kArray) {
        for (const JValue& v : c->a) {
          Cheat ch;
          ch.name = v.Str("text");
          if (const JValue* d = v.Get("default"); d && d->type == JValue::kBool) {
            ch.def = d->b;
          }
          if (!ch.name.empty()) info.cheats.push_back(std::move(ch));
        }
      }
    }
    break;
  }
  return info;
}

std::vector<std::string> LocalFiles(uint32_t title_id) {
  std::vector<std::string> out;
  const std::string dir = Dir(title_id);
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) {
      const std::string n = e->d_name;
      if (n.empty() || n[0] == '.') continue;
      if (n.size() < 5 || Lower(n.substr(n.size() - 4)) != ".xex") continue;
      out.push_back(dir + "/" + n);
    }
    closedir(d);
  }
  std::sort(out.begin(), out.end());
  return out;
}

bool TuInstalled(uint32_t title_id) {
  bool installed = false;
  const std::string dir =
      "/data/xps360/content/0000000000000000/" + Hex8(title_id) + "/000B0000";
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) {
      if (e->d_name[0] != '.') installed = true;
    }
    closedir(d);
  }
  return installed;
}

namespace {
std::string TuList(const std::vector<int>& tus, const char* joint) {
  std::vector<int> v;
  for (int t : tus) {
    if (t > 0 && std::find(v.begin(), v.end(), t) == v.end()) v.push_back(t);
  }
  std::sort(v.begin(), v.end());
  std::string out;
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) out += i + 1 == v.size() ? joint : ", ";
    out += std::to_string(v[i]);
  }
  return out;
}
}  // namespace

Fit CheckFit(uint32_t title_id, const Info& info, int forced_tu) {
  Fit f;
  f.need = info.tus;
  f.tu_installed = TuInstalled(title_id);
  f.game_tu = forced_tu >= 0 ? forced_tu : (f.tu_installed ? -1 : 0);
  if (f.need.empty()) return f;
  const bool has0 = std::find(f.need.begin(), f.need.end(), 0) != f.need.end();
  const bool has_update =
      std::any_of(f.need.begin(), f.need.end(), [](int t) { return t > 0; });
  if (f.game_tu >= 0) {
    f.ok = std::find(f.need.begin(), f.need.end(), f.game_tu) != f.need.end();
  } else {
    f.ok = has_update;
  }
  if (f.ok) return f;
  std::string name = info.name;
  while (!name.empty() && name.back() == ' ') name.pop_back();
  // XPS360 lang: whole sentences as patterns.
  const std::string who = name.empty() ? i18n::T(std::string("This trainer"))
                                       : TF("The trainer '{}'", name);
  const std::string where =
      i18n::T(std::string("Downloadable Content & Updates (Game Options > Patches & DLCs)"));
  const std::string n = TuList(f.need, i18n::T(" or "));
  if (forced_tu < 0 && f.game_tu == 0 && has_update) {
    f.label = TF("Cheats need Title Update {}", n);
    f.help = TF("{} was made for title update {} of this game; this game has no title "
                "update. Install title update {} with {} and the cheats show here.",
                who, n, n, where);
  } else if (forced_tu < 0 && has0) {
    f.label = "Trainer is for another version of this game";
    f.help = TF("{} was made for the game without a title update, and a title update is "
                "installed. Switch the update off in {} to use these cheats.",
                who, where);
  } else {
    f.label = "Trainer is for another version of this game";
    f.help = n.empty() ? TF("{} was made for the game without a title update; this game "
                            "is title update {} (ps5_trainer_tu).",
                            who, f.game_tu)
                       : TF("{} was made for title update {}; this game is title update "
                            "{} (ps5_trainer_tu).",
                            who, n, f.game_tu);
  }
  return f;
}

std::string PickFile(uint32_t title_id, const std::string& chosen, int forced_tu) {
  const std::vector<std::string> files = LocalFiles(title_id);
  if (files.empty()) return {};
  if (!chosen.empty()) {
    for (const std::string& p : files) {
      if (p.substr(p.find_last_of('/') + 1) == chosen) return p;
    }
  }
  if (files.size() > 1) {  // XPS360 trv: the one made for this game's update
    for (const std::string& p : files) {
      const Info info = ReadTrainer(p);
      if (info.ok && CheckFit(title_id, info, forced_tu).ok) return p;
    }
  }
  return files.front();
}

// ------------------------------------------------------------ repository
namespace {
constexpr const char* kApi =
    "https://api.github.com/repos/StonedModder/"
    "Aurora-JTAG-RGH-Trainer-Pack-Repository/contents/Aurora/user/Trainers/";

// A response's body (chunked joined). XPS360 tpack: shared with the pack's
// keep-alive workers. False: too big (the connection is then unusable).
bool ReadBody(xps360::net::Connection& c, const xps360::net::Response& r, size_t max,
              std::string* body, std::string* error) {
  std::string raw;
  char buf[16384];
  while (r.content_length < 0 || int64_t(raw.size()) < r.content_length) {
    const size_t want = r.content_length < 0
                            ? sizeof(buf)
                            : std::min(sizeof(buf), size_t(r.content_length - int64_t(raw.size())));
    const int n = c.Read(buf, want);
    if (n <= 0) break;
    raw.append(buf, size_t(n));
    if (raw.size() > max) {
      *error = "answer too big";
      return false;
    }
    if (r.chunked && raw.size() >= 5 &&
        raw.compare(raw.size() - 5, 5, "0\r\n\r\n") == 0) {
      break;
    }
  }
  if (!r.chunked) {
    *body = std::move(raw);
    return true;
  }
  body->clear();
  size_t at = 0;
  while (at < raw.size()) {
    const size_t eol = raw.find("\r\n", at);
    if (eol == std::string::npos) break;
    const size_t len = std::strtoul(raw.c_str() + at, nullptr, 16);
    if (!len) break;
    body->append(raw, eol + 2, len);
    at = eol + 2 + len + 2;
  }
  return true;
}

// GET |url| into |body| (redirects followed, chunked bodies joined).
bool HttpGetText(const std::string& url, int* status, std::string* body,
                 std::string* error, size_t max = 2 << 20) {
  namespace net = xps360::net;
  net::Url u;
  if (!net::ParseUrl(url, &u)) {
    *error = "bad URL";
    return false;
  }
  for (int hop = 0; hop < 4; ++hop) {
    net::Connection c;
    if (!c.Open(u, 256 * 1024, 10)) {
      *error = c.error();
      return false;
    }
    net::Response r;
    if (!c.Get(u, -1, -1, &r)) {
      *error = c.error();
      return false;
    }
    *status = r.status;
    if ((r.status == 301 || r.status == 302 || r.status == 307 || r.status == 308) &&
        !r.location.empty()) {
      net::Url next;
      if (!net::ResolveLocation(u, r.location, &next)) {
        *error = "bad redirect";
        return false;
      }
      u = next;
      continue;
    }
    return ReadBody(c, r, max, body, error);
  }
  *error = "too many redirects";
  return false;
}

std::mutex g_repo_mutex;
std::map<uint32_t, RepoAnswer> g_repo_memo;

// ------------------------------------------------------------ XPS360 tpack
// trainers/pack.txt: what the pack (or a game's "Download trainer") wrote.
//   time <unix of the last full run>
//   games <games in the pack's last list>
//   <TID>\t<file name>\t<git blob sha-1>\t<size>
struct Booked {
  std::string sha;
  int64_t size = -1;
};
struct PackBook {
  long time = 0;
  int games_in_pack = 0;
  std::map<std::string, Booked> files;  // "TID/name"
};
std::mutex g_book_mutex;

std::string BookPath() { return std::string(kRoot) + "/pack.txt"; }

PackBook LoadBook() {
  PackBook b;
  const std::string text = ReadText(BookPath());
  size_t at = 0;
  while (at < text.size()) {
    size_t eol = text.find('\n', at);
    if (eol == std::string::npos) eol = text.size();
    const std::string line = text.substr(at, eol - at);
    at = eol + 1;
    if (line.compare(0, 5, "time ") == 0) {
      b.time = std::atol(line.c_str() + 5);
      continue;
    }
    if (line.compare(0, 6, "games ") == 0) {
      b.games_in_pack = std::atoi(line.c_str() + 6);
      continue;
    }
    const size_t t1 = line.find('\t');
    const size_t t2 = t1 == std::string::npos ? t1 : line.find('\t', t1 + 1);
    const size_t t3 = t2 == std::string::npos ? t2 : line.find('\t', t2 + 1);
    if (t3 == std::string::npos) continue;
    Booked e;
    e.sha = line.substr(t2 + 1, t3 - t2 - 1);
    e.size = std::atoll(line.c_str() + t3 + 1);
    b.files[line.substr(0, t1) + "/" + line.substr(t1 + 1, t2 - t1 - 1)] = e;
  }
  return b;
}

bool SaveBook(const PackBook& b) {
  std::string text = "time " + std::to_string(b.time) + "\ngames " +
                     std::to_string(b.games_in_pack) + "\n";
  for (const auto& [key, e] : b.files) {
    const size_t slash = key.find('/');
    text += key.substr(0, slash) + "\t" + key.substr(slash + 1) + "\t" + e.sha + "\t" +
            std::to_string(e.size) + "\n";
  }
  MakeDirs(kRoot);
  return WriteText(BookPath(), text);
}

// Git's blob id: SHA-1 of "blob <size>\0" + the bytes (the tree API's "sha").
std::string GitSha(const void* data, size_t n) {
  mbedtls_sha1_context c;
  mbedtls_sha1_init(&c);
  mbedtls_sha1_starts(&c);
  const std::string head = "blob " + std::to_string(n);
  mbedtls_sha1_update(&c, reinterpret_cast<const unsigned char*>(head.c_str()),
                      head.size() + 1);  // with its '\0'
  mbedtls_sha1_update(&c, static_cast<const unsigned char*>(data), n);
  unsigned char d[20];
  mbedtls_sha1_finish(&c, d);
  mbedtls_sha1_free(&c);
  static const char kHex[] = "0123456789abcdef";
  std::string out;
  for (unsigned char x : d) {
    out += kHex[x >> 4];
    out += kHex[x & 15];
  }
  return out;
}

std::string FileGitSha(const std::string& path) {
  const std::vector<uint8_t> d = ReadAll(path, 32 << 20);
  return d.empty() ? std::string() : GitSha(d.data(), d.size());
}

// The book entry of a file the pack (or a game's download) just wrote.
void BookFile(uint32_t title_id, const std::string& name, const std::string& sha,
              int64_t size) {
  std::lock_guard<std::mutex> lock(g_book_mutex);
  PackBook b = LoadBook();
  b.files[Hex8(title_id) + "/" + name] = {sha, size};
  SaveBook(b);
}
}  // namespace

RepoAnswer CheckRepo(uint32_t title_id, bool network) {
  {
    std::lock_guard<std::mutex> lock(g_repo_mutex);
    auto it = g_repo_memo.find(title_id);
    if (it != g_repo_memo.end()) return it->second;
  }
  const std::string cache = std::string(kRoot) + "/repo/" + Hex8(title_id) + ".txt";
  RepoAnswer a;
  {
    const std::string text = ReadText(cache);
    long when = 0;
    if (std::sscanf(text.c_str(), "time %ld", &when) == 1 &&
        std::time(nullptr) - when < 24 * 3600) {
      a.answered = true;
      size_t at = text.find('\n');
      while (at != std::string::npos && at + 1 < text.size()) {
        const size_t eol = text.find('\n', at + 1);
        const std::string line =
            text.substr(at + 1, (eol == std::string::npos ? text.size() : eol) - at - 1);
        at = eol;
        const size_t t1 = line.find('\t');
        const size_t t2 = t1 == std::string::npos ? t1 : line.find('\t', t1 + 1);
        if (t2 == std::string::npos) continue;
        RepoFile rf;
        rf.name = line.substr(0, t1);
        rf.size = std::atoll(line.c_str() + t1 + 1);
        rf.url = line.substr(t2 + 1);
        a.files.push_back(std::move(rf));
      }
      std::lock_guard<std::mutex> lock(g_repo_mutex);
      g_repo_memo[title_id] = a;
      return a;
    }
  }
  if (!network) return a;
  int status = 0;
  std::string body, error;
  const auto t0 = std::chrono::steady_clock::now();
  const bool got = HttpGetText(kApi + Hex8(title_id), &status, &body, &error);
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
  if (!got) {
    a.error = error;
    XELOGW("XPS360 trainer: repository check for {:08X} failed in {:.0f} ms: {}",
           title_id, ms, error);
    return a;
  }
  if (status == 404) {
    a.answered = true;
  } else if (status == 200) {
    JValue root;
    if (JParser(body).Parse(&root) && root.type == JValue::kArray) {
      a.answered = true;
      for (const JValue& v : root.a) {
        RepoFile rf;
        rf.name = v.Str("name");
        rf.url = v.Str("download_url");
        if (const JValue* s = v.Get("size"); s && s->type == JValue::kNumber) {
          rf.size = int64_t(s->n);
        }
        if (v.Str("type") != "file" || rf.url.empty() || rf.name.size() < 5 ||
            Lower(rf.name.substr(rf.name.size() - 4)) != ".xex" ||
            rf.name.find('/') != std::string::npos) {
          continue;
        }
        a.files.push_back(std::move(rf));
      }
    } else {
      a.error = "unreadable answer";
    }
  } else {
    a.error = "HTTP " + std::to_string(status);
  }
  XELOGI("XPS360 trainer: repository has {} trainer(s) for {:08X} (HTTP {}, {:.0f} ms){}",
         a.files.size(), title_id, status, ms, a.error.empty() ? "" : ": " + a.error);
  if (a.answered) {
    std::string text = "time " + std::to_string(long(std::time(nullptr))) + "\n";
    for (const RepoFile& rf : a.files) {
      text += rf.name + "\t" + std::to_string(rf.size) + "\t" + rf.url + "\n";
    }
    MakeDirs(std::string(kRoot) + "/repo");
    WriteText(cache, text);
    std::lock_guard<std::mutex> lock(g_repo_mutex);
    g_repo_memo[title_id] = a;
  }
  return a;
}

bool Download(uint32_t title_id, const RepoFile& f, std::string* error) {
  if (f.name.empty() || f.name.find('/') != std::string::npos || f.name[0] == '.') {
    *error = "bad file name";
    return false;
  }
  const std::string dir = Dir(title_id);
  MakeDirs(dir);
  xps360::net::DownloadPlan plan;
  plan.urls = {f.url};
  plan.path = dir + "/" + f.name;
  plan.expected_size = f.size > 0 ? f.size : -1;
  plan.connections = 1;
  plan.rcvbuf_bytes = 256 * 1024;
  xps360::net::DownloadProgress progress;
  std::atomic<bool> cancel{false};
  std::string why;
  const auto t0 = std::chrono::steady_clock::now();
  const auto r = xps360::net::DownloadFile(plan, &progress, &cancel, &why);
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
  if (r != xps360::net::DownloadResult::kOk) {
    *error = std::string(xps360::net::DownloadResultName(r)) + (why.empty() ? "" : ": " + why);
    XELOGE("XPS360 trainer: download of {} for {:08X} failed: {}", f.name, title_id, *error);
    return false;
  }
  const Info info = ReadTrainer(plan.path);
  if (!info.ok) {
    *error = TF("the file is not a trainer ({})", info.error);
    std::remove(plan.path.c_str());
    return false;
  }
  XELOGI("XPS360 trainer: downloaded {} for {:08X} ({} bytes, {:.0f} ms): '{}' by {}, {} "
         "cheats",
         f.name, title_id, progress.done.load(), ms, info.name, info.author,
         info.cheats.size());
  // XPS360 tpack: the pack's file - "Download Trainers Pack" may update it later.
  {
    const std::vector<uint8_t> d = ReadAll(plan.path, 32 << 20);
    if (!d.empty()) BookFile(title_id, f.name, GitSha(d.data(), d.size()), int64_t(d.size()));
  }
  return true;
}

// ------------------------------------------------------------ the whole pack
namespace {
constexpr const char* kRepoApi =
    "https://api.github.com/repos/StonedModder/Aurora-JTAG-RGH-Trainer-Pack-Repository/";
constexpr const char* kRaw =
    "https://raw.githubusercontent.com/StonedModder/"
    "Aurora-JTAG-RGH-Trainer-Pack-Repository/";
constexpr const char* kTreeDir = "Aurora/user/Trainers/";
constexpr int kPackConnections = 4;

PackProgress g_pack;
std::atomic<bool> g_pack_running{false};
std::mutex g_pack_result_mutex;
PackResult g_pack_result;

struct PackEntry {
  uint32_t tid = 0;
  std::string name, path, sha;
  int64_t size = -1;
  bool update = false;  // replaces the pack's older file
};

std::string UrlPath(const std::string& p) {
  static const char kHex[] = "0123456789ABCDEF";
  std::string out;
  for (unsigned char c : p) {
    if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~' || c == '/') {
      out += char(c);
    } else {
      out += '%';
      out += kHex[c >> 4];
      out += kHex[c & 15];
    }
  }
  return out;
}

bool IsHex8(const std::string& s) {
  if (s.size() != 8) return false;
  for (char c : s) {
    if (!std::isxdigit(uint8_t(c))) return false;
  }
  return true;
}

// The pack's trainers in the tree: <TID>/<name>.xex, and <TID>/<TID>/<name>
// (some games' are one folder deeper; written flat, a top one of the same
// name wins). "Trainer.xex(Moe325)" -> "Trainer(Moe325).xex".
std::vector<PackEntry> PackEntries(const JValue& tree) {
  std::vector<PackEntry> top, nested;
  const JValue* list = tree.Get("tree");
  if (!list || list->type != JValue::kArray) return {};
  const std::string prefix = kTreeDir;
  for (const JValue& v : list->a) {
    if (v.Str("type") != "blob") continue;
    const std::string path = v.Str("path");
    if (path.compare(0, prefix.size(), prefix) != 0) continue;
    std::vector<std::string> parts;
    for (size_t at = prefix.size(); at <= path.size();) {
      size_t slash = path.find('/', at);
      if (slash == std::string::npos) slash = path.size();
      parts.push_back(path.substr(at, slash - at));
      at = slash + 1;
    }
    if (parts.empty() || !IsHex8(parts[0])) continue;
    std::string name;
    bool deeper = false;
    if (parts.size() == 2) {
      name = parts[1];
    } else if (parts.size() == 3 && Lower(parts[1]) == Lower(parts[0])) {
      name = parts[2];
      deeper = true;
    } else {
      continue;
    }
    const std::string low = Lower(name);
    if (low.size() > 4 && low.compare(low.size() - 4, 4, ".xex") == 0) {
      // as it is
    } else if (const size_t x = low.rfind(".xex("); x != std::string::npos &&
                                                   low.back() == ')') {
      name = name.substr(0, x) + name.substr(x + 4) + ".xex";
    } else {
      continue;
    }
    if (name.empty() || name[0] == '.' || name.find('/') != std::string::npos ||
        name.find('\\') != std::string::npos) {
      continue;
    }
    PackEntry e;
    e.tid = uint32_t(std::strtoul(parts[0].c_str(), nullptr, 16));
    e.name = name;
    e.path = path;
    e.sha = Lower(v.Str("sha"));
    if (const JValue* s = v.Get("size"); s && s->type == JValue::kNumber) {
      e.size = int64_t(s->n);
    }
    if (e.sha.size() != 40) continue;
    (deeper ? nested : top).push_back(std::move(e));
  }
  std::vector<PackEntry> out;
  std::set<std::string> seen;
  for (auto* group : {&top, &nested}) {
    for (PackEntry& e : *group) {
      if (seen.insert(Hex8(e.tid) + "/" + Lower(e.name)).second) out.push_back(std::move(e));
    }
  }
  return out;
}

// One worker's keep-alive GET of a raw file (a redirect: once, by itself).
bool FetchRaw(xps360::net::Connection& c, bool& open, const std::string& url_text,
              std::string* body, std::string* error) {
  namespace net = xps360::net;
  net::Url u;
  if (!net::ParseUrl(url_text, &u)) {
    *error = "bad URL";
    return false;
  }
  if (!open) {
    if (!c.Open(u, 256 * 1024, 15)) {
      *error = c.error();
      return false;
    }
    open = true;
  }
  net::Response r;
  if (!c.Get(u, -1, -1, &r)) {
    *error = c.error();
    c.Close();
    open = false;
    return false;
  }
  if ((r.status == 301 || r.status == 302 || r.status == 307 || r.status == 308) &&
      !r.location.empty()) {
    c.Close();
    open = false;
    net::Url next;
    if (!net::ResolveLocation(u, r.location, &next)) {
      *error = "bad redirect";
      return false;
    }
    int status = 0;
    if (!HttpGetText(next.Text(), &status, body, error, 32 << 20)) return false;
    if (status != 200) {
      *error = "HTTP " + std::to_string(status);
      return false;
    }
    return true;
  }
  if (!ReadBody(c, r, 32 << 20, body, error)) {
    c.Close();
    open = false;
    return false;
  }
  if (r.content_length < 0 && !r.chunked) {  // ended by the server's close
    c.Close();
    open = false;
  }
  if (r.status != 200) {
    *error = "HTTP " + std::to_string(r.status);
    return false;
  }
  if (r.content_length >= 0 && int64_t(body->size()) != r.content_length) {
    *error = "cut short";
    c.Close();
    open = false;
    return false;
  }
  return true;
}

void PackThread() {
  namespace net = xps360::net;
  PackProgress& pk = g_pack;
  PackResult res;
  const auto t0 = std::chrono::steady_clock::now();
  auto finish = [&](PackStage st) {
    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    res.ok = st == PackStage::kDone;
    {
      std::lock_guard<std::mutex> lock(g_pack_result_mutex);
      g_pack_result = res;
    }
    XELOGI("XPS360 tpack: {} in {:.1f} s: pack {} games / {} files; new {}, updated {}, "
           "unchanged {}, kept yours {}, failed {}; games with a pack trainer now {}{}",
           st == PackStage::kDone ? "done" : st == PackStage::kCancelled ? "cancelled" : "FAILED",
           res.seconds, res.games_in_pack, res.files_in_pack, res.fetched, res.updated,
           res.unchanged, res.kept_yours, res.failed, res.games_on_console,
           res.error.empty() ? "" : " (" + res.error + ")");
    if (st == PackStage::kDone) {  // XPS360 nt
      xps360::xui::notify::Event(
          TF("Trainers Pack downloaded: {} games", res.games_on_console));
    }
    pk.stage = int(st);
    g_pack_running = false;
  };

  // 1. The list: the branch's commit, then its whole tree (one answer).
  pk.stage = int(PackStage::kListing);
  std::string commit = "HEAD";
  {
    int status = 0;
    std::string body, error;
    if (HttpGetText(std::string(kRepoApi) + "git/ref/heads/main", &status, &body, &error) &&
        status == 200) {
      JValue root;
      if (JParser(body).Parse(&root) && root.type == JValue::kObject) {
        if (const JValue* o = root.Get("object")) {
          const std::string sha = o->Str("sha");
          if (sha.size() == 40) commit = sha;
        }
      }
    } else {
      XELOGW("XPS360 tpack: branch main not read (HTTP {}{}); using HEAD", status,
             error.empty() ? "" : ", " + error);
    }
  }
  std::vector<PackEntry> entries;
  {
    int status = 0;
    std::string body, error;
    const auto l0 = std::chrono::steady_clock::now();
    if (!HttpGetText(std::string(kRepoApi) + "git/trees/" + commit + "?recursive=1", &status,
                     &body, &error, 16 << 20)) {
      res.error = TF("GitHub did not answer ({})", error);
      finish(PackStage::kFailed);
      return;
    }
    if (status != 200) {
      res.error = status == 403 || status == 429
                      ? TF("GitHub's limit for this hour was reached (HTTP {}); try again "
                           "later",
                           status)
                      : TF("GitHub answered HTTP {}", status);
      finish(PackStage::kFailed);
      return;
    }
    JValue root;
    if (!JParser(body).Parse(&root) || root.type != JValue::kObject) {
      res.error = "GitHub's list was not readable";
      finish(PackStage::kFailed);
      return;
    }
    if (const JValue* t = root.Get("truncated"); t && t->type == JValue::kBool && t->b) {
      XELOGW("XPS360 tpack: GitHub's tree list was cut short (truncated)");
    }
    entries = PackEntries(root);
    XELOGI("XPS360 tpack: commit {}: {} trainer files listed ({} KB list, {:.0f} ms)", commit,
           entries.size(), body.size() / 1024,
           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - l0)
               .count());
  }
  if (entries.empty()) {
    res.error = "the pack's list had no trainers";
    finish(PackStage::kFailed);
    return;
  }
  {
    std::set<uint32_t> games;
    for (const PackEntry& e : entries) games.insert(e.tid);
    res.games_in_pack = int(games.size());
    res.files_in_pack = int(entries.size());
  }

  // 2. What is there: booked + same SHA-1 = unchanged; else hashed.
  pk.stage = int(PackStage::kChecking);
  pk.files_total = int(entries.size());
  pk.files_done = 0;
  PackBook book;
  {
    std::lock_guard<std::mutex> lock(g_book_mutex);
    book = LoadBook();
  }
  std::vector<PackEntry> todo;
  std::map<std::string, Booked> adopt;  // already there, same bytes
  for (PackEntry& e : entries) {
    if (pk.cancel) {
      finish(PackStage::kCancelled);
      return;
    }
    const std::string key = Hex8(e.tid) + "/" + e.name;
    const std::string local = Dir(e.tid) + "/" + e.name;
    struct stat st;
    const auto bk = book.files.find(key);
    if (stat(local.c_str(), &st) != 0) {
      todo.push_back(std::move(e));
    } else if (bk != book.files.end() && bk->second.sha == e.sha &&
               int64_t(st.st_size) == bk->second.size) {
      ++res.unchanged;
    } else if (FileGitSha(local) == e.sha) {
      ++res.unchanged;
      adopt[key] = {e.sha, int64_t(st.st_size)};
    } else if (bk != book.files.end()) {
      e.update = true;  // the pack's own older file
      todo.push_back(std::move(e));
    } else {
      ++res.kept_yours;  // the user's own file of that name: never touched
      XELOGI("XPS360 tpack: {} is not the pack's (your own?): kept, not overwritten", local);
    }
    ++pk.files_done;
  }

  // 3. Download what is new or changed: kPackConnections keep-alive workers.
  pk.stage = int(PackStage::kDownloading);
  pk.files_total = int(todo.size());
  pk.files_done = 0;
  pk.bytes_done = 0;
  {
    int64_t total = 0;
    for (const PackEntry& e : todo) total += std::max<int64_t>(e.size, 0);
    pk.bytes_total = total;
  }
  std::atomic<size_t> next{0};
  std::mutex done_mutex;
  std::map<std::string, Booked> written;
  std::atomic<int> fetched{0}, updated{0}, failed{0};
  auto worker = [&] {
    net::Connection c;
    bool open = false;
    while (!pk.cancel) {
      const size_t i = next++;
      if (i >= todo.size()) break;
      const PackEntry& e = todo[i];
      const std::string url = std::string(kRaw) + commit + "/" + UrlPath(e.path);
      std::string body, error;
      bool ok = false;
      for (int attempt = 0; attempt < 3 && !ok && !pk.cancel; ++attempt) {
        body.clear();
        error.clear();
        if (!FetchRaw(c, open, url, &body, &error)) continue;
        if (GitSha(body.data(), body.size()) != e.sha) {
          error = "SHA-1 differs";
          continue;
        }
        ok = true;
      }
      if (ok) {
        const std::string dir = Dir(e.tid);
        MakeDirs(dir);
        ok = WriteText(dir + "/" + e.name, body);
        if (!ok) error = "cannot write the file";
      }
      if (ok) {
        (e.update ? updated : fetched)++;
        std::lock_guard<std::mutex> lock(done_mutex);
        written[Hex8(e.tid) + "/" + e.name] = {e.sha, int64_t(body.size())};
      } else if (!pk.cancel) {
        ++failed;
        XELOGW("XPS360 tpack: {} not downloaded: {}", e.path, error);
      }
      pk.bytes_done += std::max<int64_t>(e.size, 0);
      ++pk.files_done;
    }
  };
  std::vector<std::thread> workers;
  for (int i = 0; i < kPackConnections; ++i) workers.emplace_back(worker);
  for (std::thread& t : workers) t.join();
  res.fetched = fetched;
  res.updated = updated;
  res.failed = failed;

  // 4. The book (merged with what a game's own download wrote meanwhile).
  {
    std::lock_guard<std::mutex> lock(g_book_mutex);
    PackBook b = LoadBook();
    for (const auto& [k, v] : adopt) b.files[k] = v;
    for (const auto& [k, v] : written) b.files[k] = v;
    b.games_in_pack = res.games_in_pack;
    if (!pk.cancel) b.time = long(std::time(nullptr));
    SaveBook(b);
    std::set<std::string> games;
    for (const auto& [k, v] : b.files) games.insert(k.substr(0, k.find('/')));
    res.games_on_console = int(games.size());
  }
  // The per-game "is there one" cache: the pack has what it has now.
  {
    std::lock_guard<std::mutex> lock(g_repo_mutex);
    g_repo_memo.clear();
  }
  if (pk.cancel) {
    finish(PackStage::kCancelled);
    return;
  }
  if (res.failed && !res.fetched && !res.updated && !todo.empty()) {
    res.error = TF("{} trainers not downloaded", res.failed);
    finish(PackStage::kFailed);
    return;
  }
  finish(PackStage::kDone);
}
}  // namespace

PackProgress& Pack() { return g_pack; }

bool StartPackDownload() {
  bool expected = false;
  if (!g_pack_running.compare_exchange_strong(expected, true)) return false;
  g_pack.cancel = false;
  g_pack.files_done = 0;
  g_pack.files_total = 0;
  g_pack.bytes_done = 0;
  g_pack.bytes_total = 0;
  g_pack.stage = int(PackStage::kListing);
  XELOGI("XPS360 tpack: Download Trainers Pack started");
  std::thread(PackThread).detach();
  return true;
}

PackResult LastPackResult() {
  std::lock_guard<std::mutex> lock(g_pack_result_mutex);
  return g_pack_result;
}

PackStatus GetPackStatus() {
  PackBook b;
  {
    std::lock_guard<std::mutex> lock(g_book_mutex);
    b = LoadBook();
  }
  PackStatus s;
  s.games_in_pack = b.games_in_pack;
  s.time = b.time;
  std::set<std::string> games;
  for (const auto& [k, v] : b.files) games.insert(k.substr(0, k.find('/')));
  s.games = int(games.size());
  return s;
}

// ------------------------------------------------------------ choices
std::vector<std::pair<std::string, bool>> ParseChoices(const std::string& text) {
  std::vector<std::pair<std::string, bool>> out;
  size_t at = 0;
  while (at < text.size()) {
    size_t bar = text.find('|', at);
    if (bar == std::string::npos) bar = text.size();
    std::string t = text.substr(at, bar - at);
    at = bar + 1;
    while (!t.empty() && (t.front() == ' ' || t.front() == '\t')) t.erase(0, 1);
    while (!t.empty() && (t.back() == ' ' || t.back() == '\t' || t.back() == '\r')) {
      t.pop_back();
    }
    if (t.empty()) continue;
    const bool on = t.front() != '-';
    if (t.front() == '+' || t.front() == '-') t.erase(0, 1);
    if (t.empty()) continue;
    auto it = std::find_if(out.begin(), out.end(),
                           [&t](const auto& o) { return o.first == t; });
    if (it != out.end()) {
      it->second = on;
    } else {
      out.emplace_back(t, on);
    }
  }
  return out;
}

std::string FormatChoices(const std::vector<std::pair<std::string, bool>>& list) {
  std::string out;
  for (const auto& [name, on] : list) {
    if (name.empty()) continue;
    if (!out.empty()) out += '|';
    out += on ? '+' : '-';
    out += name;
  }
  return out;
}

std::string TomlQuote(const std::string& s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  return out + "\"";
}

// ------------------------------------------------------------ game process
namespace {
using xe::kernel::KernelState;

struct LiveEntry {
  std::string name;      // the running trainer's own name
  std::string manifest;  // the matching manifest name (choices use it)
  uint32_t toggle = 0;   // guest function: flips it, returns the new state
  bool on = false;
};
struct Runtime {
  std::mutex m;
  State state = State::kNone;
  std::string status, trainer_name;
  KernelState* ks = nullptr;
  uint32_t title_id = 0;
  bool has_local = false;
  bool wrong_version = false;  // XPS360 trv
  std::string wrong_label, wrong_help;
  uint32_t running_fn = 0;
  std::vector<LiveEntry> cheats;
  std::atomic<int> busy{0};
};
Runtime& R() {
  static Runtime r;
  return r;
}

void SetState(State s, const std::string& status) {
  std::lock_guard<std::mutex> lock(R().m);
  R().state = s;
  R().status = status;
}

// Runs |fn| on a guest-capable host thread (Edge's XHostThread, as the plugin
// loader) and waits for it.
bool OnGuestThread(KernelState* ks, const char* name, std::function<void()> fn) {
  auto thread = xe::kernel::object_ref<xe::kernel::XHostThread>(
      new xe::kernel::XHostThread(ks, 256 * 1024, 0, [fn]() {
        fn();
        return 0;
      }));
  thread->set_name(name);
  if (XFAILED(thread->Create())) return false;
  xe::threading::Wait(thread->thread(), false);
  return true;
}

uint64_t Call(KernelState* ks, uint32_t fn, std::initializer_list<uint64_t> args) {
  std::vector<uint64_t> a(args);
  return ks->processor()->Execute(xe::kernel::XThread::GetCurrentThread()->thread_state(),
                                  fn, a.data(), a.size());
}

std::string GuestWide(xe::Memory* mem, uint32_t ptr) {
  std::string out;
  if (!ptr) return out;
  for (uint32_t i = 0; i < 128; ++i) {
    const uint16_t c = xe::load_and_swap<uint16_t>(mem->TranslateVirtual(ptr + i * 2));
    if (!c) break;
    AppendUtf8(out, c);
  }
  return out;
}

// ------------------------------------------------------------ code watch
// The game's code sections, a copy of them, and what to do when the trainer
// rewrote some of it: drop the compiled functions holding it (Edge's
// InvalidateCodeRange, as KeSweepIcacheRange does) and send the old machine
// code's entry to the resolver, so callers that call it directly get a
// fresh compile of the new code.
struct CodeRange {
  uint32_t start = 0;
  std::vector<uint8_t> copy;
};
std::vector<CodeRange> g_ranges;
std::set<uint8_t*> g_redirected;
uint64_t g_rewrites = 0, g_dropped = 0;

void TakeCodeRanges(KernelState* ks) {
  g_ranges.clear();
  auto exe = ks->GetExecutableModule();
  if (!exe || !exe->xex_module()) return;
  xe::cpu::XexModule* xm = exe->xex_module();
  const uint32_t base = xm->base_address();
  auto* heap = ks->memory()->LookupHeap(base);
  if (!heap) return;
  const uint32_t page = heap->page_size();
  uint32_t at = base;
  for (uint32_t i = 0; i < xm->xex_security_info()->page_descriptor_count; ++i) {
    xe::xex2_page_descriptor desc;
    desc.value = xe::byte_swap(xm->xex_security_info()->page_descriptors[i].value);
    const uint32_t size = desc.page_count * page;
    if (desc.info == xe::XEX_SECTION_CODE && size) {
      if (!g_ranges.empty() &&
          g_ranges.back().start + g_ranges.back().copy.size() == at) {
        const uint8_t* p = ks->memory()->TranslateVirtual<uint8_t*>(at);
        g_ranges.back().copy.insert(g_ranges.back().copy.end(), p, p + size);
      } else {
        CodeRange r;
        r.start = at;
        const uint8_t* p = ks->memory()->TranslateVirtual<uint8_t*>(at);
        r.copy.assign(p, p + size);
        g_ranges.push_back(std::move(r));
      }
    }
    at += size;
  }
  size_t total = 0;
  for (const CodeRange& r : g_ranges) total += r.copy.size();
  XELOGI("XPS360 trainer: watching {} code range(s) of the game, {} KB", g_ranges.size(),
         total / 1024);
}

bool Redirect(KernelState* ks, xe::cpu::backend::x64::X64Function* f) {
  uint8_t* entry = f->machine_code();
  if (!entry || f->machine_code_length() < 8 || g_redirected.count(entry)) return false;
  auto* backend = static_cast<xe::cpu::backend::x64::X64Backend*>(ks->processor()->backend());
  auto* cache = backend->code_cache();
  // mov edx, <guest address>; mov rax, <resolve thunk>; jmp rax - as a call
  // through an indirection slot nobody filled yet.
  uint8_t stub[17];
  const uint32_t guest = f->address();
  const uint64_t thunk = reinterpret_cast<uint64_t>(backend->resolve_function_thunk());
  stub[0] = 0xBA;
  std::memcpy(stub + 1, &guest, 4);
  stub[5] = 0x48;
  stub[6] = 0xB8;
  std::memcpy(stub + 7, &thunk, 8);
  stub[15] = 0xFF;
  stub[16] = 0xE0;
  xe::cpu::backend::EmitFunctionInfo info = {};
  info.code_size.body = sizeof(stub);
  info.code_size.total = sizeof(stub);
  void* exec = nullptr;
  void* write = nullptr;
  cache->PlaceHostCode(0, stub, info, exec, write);
  if (!exec) return false;
  const int64_t rel = int64_t(uintptr_t(exec)) - int64_t(uintptr_t(entry) + 5);
  if (rel < INT32_MIN || rel > INT32_MAX) return false;
  const int32_t rel32 = int32_t(rel);
  // One aligned 8-byte write when the jump fits in it (as way 3's entry
  // patch), so a thread entering it sees the old or the new bytes.
  uint8_t* aligned = reinterpret_cast<uint8_t*>(uintptr_t(entry) & ~uintptr_t(7));
  bool ok;
  if (entry + 5 <= aligned + 8) {
    uint8_t q[8];
    std::memcpy(q, aligned, 8);
    const size_t o = size_t(entry - aligned);
    q[o] = 0xE9;
    std::memcpy(q + o + 1, &rel32, 4);
    ok = cache->PatchCode(aligned, q, 8);
  } else {
    uint8_t j[5] = {0xE9};
    std::memcpy(j + 1, &rel32, 4);
    ok = cache->PatchCode(entry, j, 5);
  }
  if (ok) g_redirected.insert(entry);
  return ok;
}

void Rewritten(KernelState* ks, uint32_t address, uint32_t length) {
  auto* proc = ks->processor();
  std::vector<xe::cpu::backend::x64::X64Function*> old;
  for (uint32_t a = address & ~3u; a < address + length; a += 4) {
    for (xe::cpu::Function* f : proc->FindFunctionsWithAddress(a)) {
      auto* x = static_cast<xe::cpu::backend::x64::X64Function*>(f);
      if (x && x->machine_code() && std::find(old.begin(), old.end(), x) == old.end()) {
        old.push_back(x);
      }
    }
  }
  proc->InvalidateCodeRange(address, length);
  int redirected = 0;
  for (auto* f : old) redirected += Redirect(ks, f) ? 1 : 0;
  ++g_rewrites;
  g_dropped += old.size();
  if (g_rewrites <= 40) {
    XELOGI("XPS360 trainer: game code {:08X}+{} rewritten -> {} compiled function(s) "
           "dropped, {} entry redirect(s)",
           address, length, old.size(), redirected);
  }
}

void WatchCode(KernelState* ks) {
  auto* mem = ks->memory();
  for (uint64_t scans = 1;; ++scans) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (scans == 50 || scans % 3000 == 0) {
      XELOGI("XPS360 trainer: code watch: {} scans, {} rewrites, {} functions dropped",
             scans, g_rewrites, g_dropped);
    }
    for (CodeRange& r : g_ranges) {
      const uint8_t* now = mem->TranslateVirtual<uint8_t*>(r.start);
      const size_t n = r.copy.size();
      for (size_t page = 0; page < n; page += 4096) {
        const size_t len = std::min<size_t>(4096, n - page);
        if (std::memcmp(now + page, r.copy.data() + page, len) == 0) continue;
        size_t w = page;
        while (w < page + len) {
          if (std::memcmp(now + w, r.copy.data() + w, 4) == 0) {
            w += 4;
            continue;
          }
          // One span: differing words with gaps under 32 bytes.
          size_t end = w + 4, gap = 0;
          for (size_t k = w + 4; k < page + len && gap < 32; k += 4) {
            if (std::memcmp(now + k, r.copy.data() + k, 4) != 0) {
              end = k + 4;
              gap = 0;
            } else {
              gap += 4;
            }
          }
          std::memcpy(r.copy.data() + w, now + w, end - w);
          Rewritten(ks, r.start + uint32_t(w), uint32_t(end - w));
          w = end;
        }
      }
    }
  }
}

// XYZEngine's object: export 8 is "lis rX, hi; lwz rY, lo(rX)" of the global
// that points at it. 0 when the export looks different (another engine).
uint32_t EngineGlobal(xe::Memory* mem, uint32_t fn) {
  const uint32_t i0 = xe::load_and_swap<uint32_t>(mem->TranslateVirtual(fn));
  const uint32_t i1 = xe::load_and_swap<uint32_t>(mem->TranslateVirtual(fn + 4));
  if ((i0 >> 26) != 15 || ((i0 >> 16) & 31) != 0 || (i1 >> 26) != 32 ||
      ((i0 >> 21) & 31) != ((i1 >> 16) & 31)) {
    return 0;
  }
  return (i0 << 16) + uint32_t(int32_t(int16_t(i1 & 0xFFFF)));
}

// Every few seconds: is the trainer still running? Its own title / title
// update check asks it to stop (+0x2c) or lets it work (+0x34 title, +0x38
// title update); +0x30 = started.
void WatchRunning(KernelState* ks, uint32_t running_fn, const std::vector<int>& tus) {
  xe::Memory* mem = ks->memory();
  const uint32_t global = EngineGlobal(mem, running_fn);
  XELOGI("XPS360 trainer: engine object at *{:08X}", global);
  std::string last;
  for (int i = 0;; ++i) {
    std::this_thread::sleep_for(std::chrono::seconds(i < 12 ? 5 : 30));
    uint64_t running = 1;
    OnGuestThread(ks, "XPS360 Trainer check", [&] { running = Call(ks, running_fn, {}); });
    uint32_t f[8] = {};
    const uint32_t obj = global ? xe::load_and_swap<uint32_t>(mem->TranslateVirtual(global)) : 0;
    if (obj) {
      for (int k = 0; k < 8; ++k) {
        f[k] = xe::load_and_swap<uint32_t>(mem->TranslateVirtual(obj + 0x28 + k * 4));
      }
    }
    std::string now =
        fmt::format("running {} | +28 {} stop {} started {} title {} tu {} +3c {} +40 {} +44 {}",
                    running, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
    if (obj && !std::string(cvars::ps5_trainer_peek).empty()) {
      now += " | obj " + fmt::format("{:08X}:", obj);
      for (uint32_t off = 0; off < 0x28; off += 4) {
        now += fmt::format(" {:08X}", xe::load_and_swap<uint32_t>(mem->TranslateVirtual(obj + off)));
      }
    }
    {
      const std::string peek = cvars::ps5_trainer_peek;
      size_t at = 0;
      while (at < peek.size()) {
        size_t comma = peek.find(',', at);
        if (comma == std::string::npos) comma = peek.size();
        const uint32_t a = uint32_t(std::strtoul(peek.substr(at, comma - at).c_str(), nullptr, 16));
        at = comma + 1;
        if (a) {
          now += fmt::format(" [{:08X}]={:08X}", a,
                             xe::load_and_swap<uint32_t>(mem->TranslateVirtual(a & ~3u)));
        }
      }
    }
    if (now != last) {
      XELOGI("XPS360 trainer: engine {}", now);
      last = now;
    }
    const bool stopped = !running || f[1] != 0;
    if (!stopped) {
      if (obj && i == 3 && !f[4]) {
        SetState(State::kRunning, "Running; waiting for the game to pass the trainer's "
                                  "title update check.");
      } else if (obj && f[4]) {
        SetState(State::kRunning, "Running");
      }
      continue;
    }
    std::string tu;
    for (int t : tus) tu += (tu.empty() ? "" : ", ") + std::to_string(t);
    const std::string why =
        tu.empty() ? TF("The trainer stopped itself: it was made for another version of "
                        "this game.")
                   : TF("The trainer stopped itself: it was made for another version of "
                        "this game (title update {}).",
                        tu);
    XELOGW("XPS360 trainer: {}", why);
    SetState(State::kStopped, why);
    return;
  }
}

// The game's title update number as a trainer sees it: ps5_trainer_tu, else
// 0 without an installed title update (content/0000000000000000/<TID>/
// 000B0000; the executable's own version stays the base one after Edge
// applies it), else the highest one the trainer lists (trainers are made
// for the last update). Banjo-Kazooie: its TU installed, trainer for TU 3.
int GameTu(uint32_t title_id, const Info& info) {
  if (cvars::ps5_trainer_tu >= 0) return cvars::ps5_trainer_tu;
  if (!TuInstalled(title_id)) return 0;
  int best = 0;
  for (int t : info.tus) best = std::max(best, t);
  return best;
}

// XYZEngine reads the title update number with a 2-byte load from a fixed
// address of the console's kernel (0x781E095D; 0x781E0FDD with xbdm). In
// the emulator that is game heap: 0 early (its title update check passes),
// the game's own data later - and its cheat writer then takes another title
// update's branch and writes nothing. The read ("lis rX, 0x781E; ori r4, rX,
// 0x095D/0x0FDD" + a call) becomes "li r3, <TU>".
int FixTuRead(KernelState* ks, xe::kernel::UserModule* module, int tu) {
  if (!module || !module->xex_module()) return 0;
  xe::cpu::XexModule* xm = module->xex_module();
  xe::Memory* mem = ks->memory();
  const uint32_t base = xm->base_address();
  const uint32_t size = xm->image_size();
  int fixed = 0;
  for (uint32_t a = base; a + 24 <= base + size; a += 4) {
    const uint32_t w0 = xe::load_and_swap<uint32_t>(mem->TranslateVirtual(a));
    if ((w0 >> 26) != 15 || ((w0 >> 16) & 31) != 0 || (w0 & 0xFFFF) != 0x781E) continue;
    const uint32_t rx = (w0 >> 21) & 31;
    const uint32_t w1 = xe::load_and_swap<uint32_t>(mem->TranslateVirtual(a + 4));
    const uint32_t imm = w1 & 0xFFFF;
    if ((w1 >> 26) != 24 || ((w1 >> 21) & 31) != rx || (imm != 0x095D && imm != 0x0FDD)) {
      continue;
    }
    for (uint32_t b = a + 8; b < a + 24; b += 4) {
      const uint32_t w = xe::load_and_swap<uint32_t>(mem->TranslateVirtual(b));
      if ((w >> 26) == 18 && (w & 3) == 1) {  // bl
        xe::store_and_swap<uint32_t>(mem->TranslateVirtual(b), 0x38600000u | (uint32_t(tu) & 0xFFFF));
        ks->processor()->InvalidateCodeRange(b, 4);
        ++fixed;
        break;
      }
    }
  }
  return fixed;
}

void Launch(KernelState* ks, xe::patcher::PluginLoader* loader, uint32_t title_id) {
  const bool has_local = !LocalFiles(title_id).empty();
  {
    std::lock_guard<std::mutex> lock(R().m);
    R().ks = ks;
    R().title_id = title_id;
    R().has_local = has_local;
  }
  // XPS360 trv: the trainer's title updates against the game's, before
  // anything is loaded (the Guide shows why instead of cheats).
  const std::string path =
      has_local ? PickFile(title_id, std::string(cvars::ps5_trainer_file),
                           cvars::ps5_trainer_tu)
                : std::string();
  Info info;
  if (!path.empty()) {
    info = ReadTrainer(path);
    if (info.ok) {
      const Fit fit = CheckFit(title_id, info, cvars::ps5_trainer_tu);
      if (!fit.ok) {
        {
          std::lock_guard<std::mutex> lock(R().m);
          R().wrong_version = true;
          R().wrong_label = fit.label;
          R().wrong_help = fit.help;
          R().trainer_name = info.name.empty() ? info.file : info.name;
        }
        XELOGW("XPS360 trainer: {:08X} {} not loaded: {}. {}", title_id, info.file,
               fit.label, fit.help);
        return;
      }
    }
  }
  if (!cvars::ps5_trainer) {
    if (has_local) {
      XELOGI("XPS360 trainer: {:08X} has a trainer, not loaded (ps5_trainer off)", title_id);
    }
    return;
  }
  if (path.empty()) {
    XELOGW("XPS360 trainer: ps5_trainer is on but {} has no .xex", Dir(title_id));
    SetState(State::kFailed, TF("No trainer file in {}.", Dir(title_id)));
    return;
  }
  const auto t0 = std::chrono::steady_clock::now();
  const std::string file = path.substr(path.find_last_of('/') + 1);
  {
    std::lock_guard<std::mutex> lock(R().m);
    R().trainer_name = info.name.empty() ? file : info.name;
    R().state = State::kStarting;
  }
  XELOGI("XPS360 trainer: {:08X} loads {}: '{}' by {} ({} {}), {} cheats in its manifest{}",
         title_id, file, info.name, info.author, info.engine, info.version,
         info.cheats.size(), info.ok ? "" : " (not readable: " + info.error + ")");
  TakeCodeRanges(ks);
  auto module = loader->Xps360LoadModule("\\Device\\XPS360Trainer", "trainer:",
                                         Dir(title_id), file);
  if (!module) {
    XELOGE("XPS360 trainer: {} did not load", file);
    SetState(State::kFailed, "The trainer did not load.");
    return;
  }
  const uint32_t start_fn = module->GetProcAddressByOrdinal(2);
  const uint32_t table_fn = module->GetProcAddressByOrdinal(6);
  const uint32_t running_fn = module->GetProcAddressByOrdinal(8);
  if (!start_fn || !table_fn) {
    XELOGE("XPS360 trainer: {} is not an Aurora trainer (no export 2 / 6)", file);
    SetState(State::kFailed, "Not an Aurora trainer (framework 1.0).");
    return;
  }
  {
    const int tu = GameTu(title_id, info);
    const int fixed = FixTuRead(ks, module.get(), tu);
    XELOGI("XPS360 trainer: the game is title update {} for the trainer; {} kernel "
           "title-update read(s) answered with it",
           tu, fixed);
  }
  // The choices name the manifest's cheats; the running trainer has its own
  // list (its order and spelling can differ).
  std::set<std::string> want;
  for (const auto& [name, on] : ParseChoices(std::string(cvars::ps5_trainer_cheats))) {
    if (on) want.insert(Norm(name));
  }
  std::vector<LiveEntry> cheats;
  uint64_t started = 0;
  OnGuestThread(ks, "XPS360 Trainer start", [&] {
    started = Call(ks, start_fn, {0x41554F41u, 0, 0});  // 'AUOA', all off
    const uint32_t table = uint32_t(Call(ks, table_fn, {}));
    xe::Memory* mem = ks->memory();
    if (!table) return;
    const uint32_t count =
        std::min<uint32_t>(xe::load_and_swap<uint32_t>(mem->TranslateVirtual(table + 0xE4)), 32);
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t e = table + 0xE8 + i * 16;
      LiveEntry le;
      le.on = xe::load_and_swap<uint32_t>(mem->TranslateVirtual(e + 4)) != 0;
      le.name = GuestWide(mem, xe::load_and_swap<uint32_t>(mem->TranslateVirtual(e + 8)));
      le.toggle = xe::load_and_swap<uint32_t>(mem->TranslateVirtual(e + 12));
      cheats.push_back(std::move(le));
    }
    // Manifest names: the same name (loosely), else the same place.
    std::vector<bool> used(info.cheats.size());
    for (LiveEntry& le : cheats) {
      for (size_t k = 0; k < info.cheats.size(); ++k) {
        if (!used[k] && Norm(info.cheats[k].name) == Norm(le.name)) {
          le.manifest = info.cheats[k].name;
          used[k] = true;
          break;
        }
      }
    }
    for (size_t i = 0; i < cheats.size(); ++i) {
      if (cheats[i].manifest.empty() && i < info.cheats.size() && !used[i]) {
        cheats[i].manifest = info.cheats[i].name;
        used[i] = true;
      }
      if (cheats[i].manifest.empty()) cheats[i].manifest = cheats[i].name;
    }
    for (LiveEntry& le : cheats) {
      const bool on = want.count(Norm(le.manifest)) || want.count(Norm(le.name));
      if (on != le.on && le.toggle) le.on = Call(ks, le.toggle, {}) != 0;
    }
  });
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
  if (!started || cheats.empty()) {
    XELOGE("XPS360 trainer: Start answered {} with {} cheats", started, cheats.size());
    SetState(State::kFailed, "The trainer did not start.");
    return;
  }
  std::string list;
  for (const LiveEntry& le : cheats) {
    list += fmt::format("{}'{}'{}{}", list.empty() ? "" : ", ", le.name,
                        le.manifest != le.name ? " (= '" + le.manifest + "')" : "",
                        le.on ? " ON" : "");
  }
  XELOGI("XPS360 trainer: started in {:.0f} ms, {} cheats: {}", ms, cheats.size(), list);
  {
    std::lock_guard<std::mutex> lock(R().m);
    R().cheats = std::move(cheats);
    R().running_fn = running_fn;
    R().state = State::kRunning;
    R().status = "Running";
  }
  if (cvars::ps5_trainer_code_watch) std::thread([ks] { WatchCode(ks); }).detach();
  if (running_fn) {
    std::thread([ks, running_fn, tus = info.tus] { WatchRunning(ks, running_fn, tus); })
        .detach();
  }
}

struct HookSetter {
  HookSetter() { xps360_trainer_launch_hook = &Launch; }
} g_hook_setter;
}  // namespace

bool WantedForThisGame(uint32_t title_id) {
  if (!cvars::ps5_trainer) return false;
  if (!title_id) return true;
  const std::string path = PickFile(title_id, std::string(cvars::ps5_trainer_file),
                                    cvars::ps5_trainer_tu);
  if (path.empty()) return true;
  const Info info = ReadTrainer(path);
  return !info.ok || CheckFit(title_id, info, cvars::ps5_trainer_tu).ok;
}

bool LiveWrongVersion(std::string* label, std::string* help) {
  std::lock_guard<std::mutex> lock(R().m);
  if (!R().wrong_version) return false;
  if (label) *label = R().wrong_label;
  if (help) *help = R().wrong_help;
  return true;
}

State LiveState() {
  std::lock_guard<std::mutex> lock(R().m);
  return R().state;
}
bool HasLocalTrainer() {
  std::lock_guard<std::mutex> lock(R().m);
  return R().has_local;
}
std::string LiveStatus() {
  std::lock_guard<std::mutex> lock(R().m);
  return R().status;
}
std::string LiveTrainerName() {
  std::lock_guard<std::mutex> lock(R().m);
  return R().trainer_name;
}
std::vector<LiveCheat> LiveCheats() {
  std::lock_guard<std::mutex> lock(R().m);
  std::vector<LiveCheat> out;
  for (const LiveEntry& le : R().cheats) out.push_back({le.name, le.on});
  return out;
}
std::string LiveChoices() {
  std::lock_guard<std::mutex> lock(R().m);
  std::vector<std::pair<std::string, bool>> list;
  for (const LiveEntry& le : R().cheats) {
    if (le.on) list.emplace_back(le.manifest, true);
  }
  return FormatChoices(list);
}

void SetLive(int index, bool on) {
  KernelState* ks;
  uint32_t toggle;
  std::string name;
  {
    std::lock_guard<std::mutex> lock(R().m);
    if (R().state != State::kRunning || index < 0 || index >= int(R().cheats.size())) return;
    LiveEntry& le = R().cheats[size_t(index)];
    if (le.on == on || !le.toggle) return;
    le.on = on;  // shown at once; the guest's answer below wins
    ks = R().ks;
    toggle = le.toggle;
    name = le.name;
  }
  std::thread([ks, toggle, index, on, name] {
    uint64_t now = on;
    OnGuestThread(ks, "XPS360 Trainer toggle", [&] { now = Call(ks, toggle, {}); });
    std::lock_guard<std::mutex> lock(R().m);
    if (index < int(R().cheats.size())) R().cheats[size_t(index)].on = now != 0;
    XELOGI("XPS360 trainer: '{}' -> {} (asked {})", name, now ? "ON" : "off",
           on ? "on" : "off");
  }).detach();
}

}  // namespace xps360::trainer
