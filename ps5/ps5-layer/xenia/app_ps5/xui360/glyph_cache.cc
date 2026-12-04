/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 glyph cache (lang). See glyph_cache.h.                               *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/glyph_cache.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#define STB_TRUETYPE_IMPLEMENTATION
#define STBTT_STATIC
#include "third_party/imgui/imstb_truetype.h"

#include "xenia/app_ps5/xui360/assets/cairo_font.h"

#ifdef XPS360_PC_CHECKER
#define GLYPH_LOG(...) (std::fprintf(stderr, __VA_ARGS__), std::fputc(10, stderr))
#else
#include "xenia/base/logging.h"
#define GLYPH_LOG(...) XELOGI("{}", Printf(__VA_ARGS__))
#endif

namespace xps360::xui::glyphs {

namespace {

#ifndef XPS360_PC_CHECKER
template <typename... A>
std::string Printf(const char* f, A... a) {
  char buf[512];
  std::snprintf(buf, sizeof(buf), f, a...);
  return buf;
}
#endif

// The distance field: an em is kEmPx atlas pixels, the field spans
// kRangePx pixels (+-3 around the edge, as the MSDF atlas), kPad pixels of
// room around each glyph, kSuper x supersampling for the distance transform.
constexpr float kEmPx = 40.0f;
constexpr float kRangePx = 6.0f;
constexpr int kPad = 4;
constexpr int kSuper = 4;

// Language numbers (i18n::Lang).
enum : int {
  kLangEn = 0, kLangZhHans = 1, kLangZhHant = 2, kLangJa = 3, kLangKo = 4,
  kLangTh = 14, kLangVi = 15, kLangAr = 16
};

struct FamilyDef {
  const char* name;
  const char* files[3];  // Light, Semilight, Semibold (nullptr = embedded)
  float scale;           // size against XPS360 UI Sans
};
constexpr FamilyDef kFamilies[kFamilyCount] = {
    {"SST", {"SST-Light.otf", "SST-Roman.otf", "SST-Medium.otf"}, 1.0f},
    {"SST Vietnamese",
     {"SSTVietnamese-Light.otf", "SSTVietnamese-Roman.otf", "SSTVietnamese-Medium.otf"},
     1.0f},
    {"RodinCattleya",
     {"SIE-RDC-Pr5N-M-JPN.otf", "SIE-RDC-Pr5N-M-JPN.otf", "SIE-RDC-Pr5N-B-JPN.otf"},
     0.92f},
    {"DF Hei", {"DFHEI5-SONY.ttf", "DFHEI5-SONY.ttf", "DFHEI5-SONY.ttf"}, 0.92f},
    {"Yoon gd",
     {"SCEPS4Yoongd-Light.otf", "SCEPS4Yoongd-Medium.otf", "SCEPS4Yoongd-Bold.otf"},
     0.92f},
    {"SST Thai", {"SSTThai-Light.otf", "SSTThai-Roman.otf", "SSTThai-Medium.otf"}, 1.0f},
    {"Cairo", {nullptr, nullptr, nullptr}, 0.95f},
    {"SST Arabic",
     {"SSTArabic-Light.otf", "SSTArabic-Roman.otf", "SSTArabic-Medium.otf"},
     1.0f},
};

// The families a language looks in, in order.
const std::vector<int>& Order(int lang) {
  static const std::vector<int> kDefault = {kSst,  kJapanese, kChinese,   kKorean,
                                            kThai, kArabic,   kSstArabic, kSstViet};
  static const std::vector<int> kZh = {kChinese, kJapanese, kSst,      kKorean,
                                       kThai,    kArabic,   kSstArabic, kSstViet};
  static const std::vector<int> kJa = {kJapanese, kChinese, kSst,      kKorean,
                                       kThai,     kArabic,  kSstArabic, kSstViet};
  static const std::vector<int> kKo = {kKorean, kJapanese, kChinese,   kSst,
                                       kThai,   kArabic,   kSstArabic, kSstViet};
  static const std::vector<int> kTh = {kThai,  kSst,    kJapanese,  kChinese,
                                       kKorean, kArabic, kSstArabic, kSstViet};
  static const std::vector<int> kVi = {kSstViet, kSst,   kJapanese,  kChinese,
                                       kKorean,  kThai,  kArabic,    kSstArabic};
  static const std::vector<int> kAr = {kArabic,  kSstArabic, kSst,  kJapanese,
                                       kChinese, kKorean,    kThai, kSstViet};
  switch (lang) {
    case kLangZhHans: case kLangZhHant: return kZh;
    case kLangJa: return kJa;
    case kLangKo: return kKo;
    case kLangTh: return kTh;
    case kLangVi: return kVi;
    case kLangAr: return kAr;
    default: return kDefault;
  }
}

struct Face {
  bool tried = false, ok = false;
  std::vector<uint8_t> file;  // a read file (embedded ones point elsewhere)
  stbtt_fontinfo info{};
  float scale = 0;  // font units -> atlas px
};

struct Shelf {
  int y, h, x;
};

struct State {
  std::mutex mutex;
  std::string dir = "/preinst/common/font/";
  // [family][weight]; files shared by weights share the Face.
  std::unique_ptr<Face> faces[kFamilyCount][3];
  std::unordered_map<std::string, Face*> by_file;
  // (family, weight, glyph) -> quad; (lang, weight, cp) -> quad or none.
  std::unordered_map<uint64_t, Quad> glyph_quads;
  std::unordered_map<uint64_t, int32_t> cp_family;  // -1 = none
  std::unordered_set<uint32_t> told;
  std::vector<uint8_t> atlas;
  std::vector<uint64_t> row_version;
  std::vector<Shelf> shelves;
  int top = 0;  // first free row
  uint64_t version = 0;
  std::atomic<uint32_t> epoch{0};
  int glyphs = 0;
};

State& S() {
  static State* s = new State();
  return *s;
}

Face* GetFace(State& s, int family, int weight) {
  weight = std::clamp(weight, 0, 2);
  std::unique_ptr<Face>& slot = s.faces[family][weight];
  if (slot) return slot->ok ? slot.get() : nullptr;
  slot = std::make_unique<Face>();
  Face& f = *slot;
  f.tried = true;
  const uint8_t* data = nullptr;
  if (family == kArabic) {
    data = cairo::kFaces[weight].data;
  } else {
    const std::string file = kFamilies[family].files[weight];
    auto it = s.by_file.find(file);
    if (it != s.by_file.end()) {
      // Same file as another weight: share its bytes.
      if (it->second->ok) {
        f.info = it->second->info;
        f.scale = it->second->scale;
        f.ok = true;
      }
      return f.ok ? &f : nullptr;
    }
    s.by_file[file] = &f;
    const std::string path = s.dir + file;
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
      GLYPH_LOG("XPS360 lang: font %s not readable", path.c_str());
      return nullptr;
    }
    std::fseek(fp, 0, SEEK_END);
    const long size = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    if (size > 0) {
      f.file.resize(size_t(size));
      if (std::fread(f.file.data(), 1, f.file.size(), fp) != f.file.size()) {
        f.file.clear();
      }
    }
    std::fclose(fp);
    if (f.file.empty()) {
      GLYPH_LOG("XPS360 lang: font %s could not be read", path.c_str());
      return nullptr;
    }
    data = f.file.data();
  }
  if (!stbtt_InitFont(&f.info, data, stbtt_GetFontOffsetForIndex(data, 0))) {
    GLYPH_LOG("XPS360 lang: font %s %d did not open", kFamilies[family].name, weight);
    return nullptr;
  }
  f.scale = stbtt_ScaleForMappingEmToPixels(&f.info, kEmPx);
  f.ok = true;
  GLYPH_LOG("XPS360 lang: font %s (weight %d) open, %d bytes", kFamilies[family].name,
            weight, family == kArabic ? int(cairo::kFaces[weight].size) : int(f.file.size()));
  return &f;
}

// 1-D squared Euclidean distance transform (Felzenszwalb & Huttenlocher).
void Edt1d(const float* f, float* d, int n, int* v, float* z) {
  // z[0] = -inf is never reached: the f values are 0 or 1e20, so every
  // intersection is above -1e20.
  auto meet = [&](int q, int p) {
    return ((f[q] + float(q) * q) - (f[p] + float(p) * p)) / float(2 * (q - p));
  };
  int k = 0;
  v[0] = 0;
  z[0] = -1e30f;
  z[1] = 1e30f;
  for (int q = 1; q < n; ++q) {
    float s = meet(q, v[k]);
    while (s <= z[k]) {
      --k;
      s = meet(q, v[k]);
    }
    ++k;
    v[k] = q;
    z[k] = s;
    z[k + 1] = 1e30f;
  }
  k = 0;
  for (int q = 0; q < n; ++q) {
    while (z[k + 1] < float(q)) ++k;
    const float dq = float(q - v[k]);
    d[q] = dq * dq + f[v[k]];
  }
}

// Squared distance from each pixel to the nearest pixel where |target|.
void Edt2d(const std::vector<uint8_t>& in, bool target, int w, int h, std::vector<float>& out) {
  constexpr float kInf = 1e20f;
  out.assign(size_t(w) * h, 0);
  for (size_t i = 0; i < out.size(); ++i) out[i] = (in[i] != 0) == target ? 0 : kInf;
  const int n = std::max(w, h);
  std::vector<float> f(n), d(n), z(n + 1);
  std::vector<int> v(n);
  for (int x = 0; x < w; ++x) {
    for (int y = 0; y < h; ++y) f[y] = out[size_t(y) * w + x];
    Edt1d(f.data(), d.data(), h, v.data(), z.data());
    for (int y = 0; y < h; ++y) out[size_t(y) * w + x] = d[y];
  }
  for (int y = 0; y < h; ++y) {
    float* row = &out[size_t(y) * w];
    std::memcpy(f.data(), row, sizeof(float) * w);
    Edt1d(f.data(), d.data(), w, v.data(), z.data());
    std::memcpy(row, d.data(), sizeof(float) * w);
  }
}

// A place in the atlas for a w x h cell; false = full.
bool Allocate(State& s, int w, int h, int* ox, int* oy) {
  const int bucket = (h + 7) & ~7;
  for (Shelf& sh : s.shelves) {
    if (sh.h == bucket && sh.x + w <= kAtlasWidth) {
      *ox = sh.x;
      *oy = sh.y;
      sh.x += w + 1;
      return true;
    }
  }
  if (s.top + bucket > kAtlasHeight) return false;
  s.shelves.push_back({s.top, bucket, w + 1});
  *ox = 0;
  *oy = s.top;
  s.top += bucket + 1;
  return true;
}

void Reset(State& s) {
  GLYPH_LOG("XPS360 lang: glyph atlas full (%d glyphs) - starting it again", s.glyphs);
  std::fill(s.atlas.begin(), s.atlas.end(), 0);
  s.shelves.clear();
  s.top = 0;
  s.glyph_quads.clear();
  s.glyphs = 0;
  s.epoch.fetch_add(1);
  ++s.version;
  std::fill(s.row_version.begin(), s.row_version.end(), s.version);
}

// Rasterises |glyph| of |family|/|weight| into the atlas.
bool Rasterise(State& s, int family, int weight, Face& f, int glyph, Quad* q) {
  const float fam = kFamilies[family].scale;
  int adv = 0, lsb = 0;
  stbtt_GetGlyphHMetrics(&f.info, glyph, &adv, &lsb);
  *q = Quad();
  q->adv = float(adv) * f.scale / kEmPx * fam;
  q->range_em = kRangePx / kEmPx * fam;
  q->tex = kAtlasTexture;
  const float hs = f.scale * kSuper;
  int x0, y0, x1, y1;
  stbtt_GetGlyphBitmapBox(&f.info, glyph, hs, hs, &x0, &y0, &x1, &y1);
  if (x1 <= x0 || y1 <= y0) return true;  // nothing to draw (a space)
  // The cell in atlas pixels (whole pixels, kPad around).
  const int lx0 = int(std::floor(float(x0) / kSuper)) - kPad;
  const int ly0 = int(std::floor(float(y0) / kSuper)) - kPad;
  const int lx1 = int(std::ceil(float(x1) / kSuper)) + kPad;
  const int ly1 = int(std::ceil(float(y1) / kSuper)) + kPad;
  const int lw = lx1 - lx0, lh = ly1 - ly0;
  const int hw = lw * kSuper, hh = lh * kSuper;
  if (s.atlas.empty()) {
    s.atlas.assign(size_t(kAtlasWidth) * kAtlasHeight, 0);
    s.row_version.assign(kAtlasHeight, 0);
  }
  int ax, ay;
  if (!Allocate(s, lw, lh, &ax, &ay)) {
    Reset(s);
    if (!Allocate(s, lw, lh, &ax, &ay)) return false;
  }
  std::vector<uint8_t> cov(size_t(hw) * hh, 0);
  const int ox = x0 - lx0 * kSuper, oy = y0 - ly0 * kSuper;
  stbtt_MakeGlyphBitmap(&f.info, &cov[size_t(oy) * hw + ox], x1 - x0, y1 - y0, hw, hs, hs,
                        glyph);
  for (uint8_t& c : cov) c = c >= 128 ? 1 : 0;
  std::vector<float> d_out, d_in;
  Edt2d(cov, true, hw, hh, d_out);   // to the nearest inside pixel
  Edt2d(cov, false, hw, hh, d_in);   // to the nearest outside pixel
  for (int y = 0; y < lh; ++y) {
    uint8_t* dst = &s.atlas[size_t(ay + y) * kAtlasWidth + ax];
    for (int x = 0; x < lw; ++x) {
      float sum = 0;
      for (int sy = 0; sy < kSuper; ++sy) {
        const size_t row = size_t(y * kSuper + sy) * hw + size_t(x) * kSuper;
        for (int sx = 0; sx < kSuper; ++sx) {
          const size_t i = row + sx;
          sum += cov[i] ? (std::sqrt(d_in[i]) - 0.5f) : -(std::sqrt(d_out[i]) - 0.5f);
        }
      }
      const float dist = sum / float(kSuper * kSuper) / float(kSuper);  // atlas px
      const float v = std::clamp(0.5f + dist / kRangePx, 0.0f, 1.0f);
      dst[x] = uint8_t(v * 255.0f + 0.5f);
    }
  }
  ++s.version;
  for (int y = ay; y < ay + lh; ++y) s.row_version[y] = s.version;
  ++s.glyphs;
  q->box = true;
  q->pl = float(lx0) / kEmPx * fam;
  q->pt = float(ly0) / kEmPx * fam;
  q->pr = float(lx1) / kEmPx * fam;
  q->pb = float(ly1) / kEmPx * fam;
  q->u0 = float(ax) / kAtlasWidth;
  q->v0 = float(ay) / kAtlasHeight;
  q->u1 = float(ax + lw) / kAtlasWidth;
  q->v1 = float(ay + lh) / kAtlasHeight;
  return true;
}

// The first weight drawn from the same file (one face, one set of glyphs).
int Canon(int family, int weight) {
  weight = std::clamp(weight, 0, 2);
  const auto& files = kFamilies[family].files;
  if (!files[weight]) return weight;
  for (int w = 0; w < weight; ++w) {
    if (files[w] && std::strcmp(files[w], files[weight]) == 0) return w;
  }
  return weight;
}

bool GlyphOf(State& s, int family, int weight, uint32_t cp, Quad* out) {
  weight = Canon(family, weight);
  Face* f = GetFace(s, family, weight);
  if (!f) return false;
  const int glyph = stbtt_FindGlyphIndex(&f->info, int(cp));
  if (glyph <= 0) return false;
  const uint64_t key = (uint64_t(family) << 40) | (uint64_t(weight) << 32) | uint32_t(glyph);
  auto it = s.glyph_quads.find(key);
  if (it != s.glyph_quads.end()) {
    *out = it->second;
    return true;
  }
  Quad q;
  if (!Rasterise(s, family, weight, *f, glyph, &q)) return false;
  s.glyph_quads[key] = q;
  *out = q;
  return true;
}

bool Has(State& s, int family, int weight, uint32_t cp) {
  Face* f = GetFace(s, family, Canon(family, weight));
  return f && stbtt_FindGlyphIndex(&f->info, int(cp)) > 0;
}

int Pick(State& s, int lang, int weight, uint32_t cp) {
  const uint64_t key = (uint64_t(lang) << 40) | (uint64_t(weight) << 32) | cp;
  auto it = s.cp_family.find(key);
  if (it != s.cp_family.end()) return it->second;
  int found = -1;
  for (int fam : Order(lang)) {
    if (Has(s, fam, weight, cp)) {
      found = fam;
      break;
    }
  }
  s.cp_family[key] = found;
  return found;
}

}  // namespace

const char* FamilyName(int family) {
  return family >= 0 && family < kFamilyCount ? kFamilies[family].name : "?";
}

bool Find(int lang, int weight, uint32_t cp, Quad* out) {
  State& s = S();
  std::lock_guard<std::mutex> lock(s.mutex);
  const int fam = Pick(s, lang, weight, cp);
  if (fam >= 0 && GlyphOf(s, fam, weight, cp, out)) return true;
  if (s.told.size() < 512 && s.told.insert(cp).second) {
    GLYPH_LOG("XPS360 ui: missing glyph U+%04X (no font has it)", unsigned(cp));
  }
  return false;
}

bool FindIn(int family, int weight, uint32_t cp, Quad* out) {
  State& s = S();
  std::lock_guard<std::mutex> lock(s.mutex);
  return GlyphOf(s, family, weight, cp, out);
}

bool FamilyAvailable(int family) {
  State& s = S();
  std::lock_guard<std::mutex> lock(s.mutex);
  return GetFace(s, family, 1) != nullptr;
}

int FamilyFor(int lang, int weight, uint32_t cp) {
  State& s = S();
  std::lock_guard<std::mutex> lock(s.mutex);
  return Pick(s, lang, weight, cp);
}

bool FontData(int family, int weight, const uint8_t** data, size_t* size) {
  if (family < 0 || family >= kFamilyCount) return false;
  State& s = S();
  std::lock_guard<std::mutex> lock(s.mutex);
  weight = Canon(family, weight);
  if (!GetFace(s, family, weight)) return false;
  if (family == kArabic) {
    *data = cairo::kFaces[weight].data;
    *size = cairo::kFaces[weight].size;
    return true;
  }
  auto it = s.by_file.find(kFamilies[family].files[weight]);
  if (it == s.by_file.end() || it->second->file.empty()) return false;
  *data = it->second->file.data();
  *size = it->second->file.size();
  return true;
}

bool Changes(uint64_t since, int* y0, int* y1, uint64_t* now) {
  State& s = S();
  std::lock_guard<std::mutex> lock(s.mutex);
  *now = s.version;
  if (s.version == since || s.row_version.empty()) return false;
  int lo = kAtlasHeight, hi = 0;
  for (int y = 0; y < kAtlasHeight; ++y) {
    if (s.row_version[y] > since) {
      lo = std::min(lo, y);
      hi = y + 1;
    }
  }
  if (hi <= lo) return false;
  *y0 = lo;
  *y1 = hi;
  return true;
}

void CopyRows(int y0, int y1, uint8_t* dst) {
  State& s = S();
  std::lock_guard<std::mutex> lock(s.mutex);
  if (s.atlas.empty()) return;
  std::memcpy(dst, &s.atlas[size_t(y0) * kAtlasWidth], size_t(y1 - y0) * kAtlasWidth);
}

uint64_t Version() {
  State& s = S();
  std::lock_guard<std::mutex> lock(s.mutex);
  return s.version;
}

uint32_t Epoch() { return S().epoch.load(std::memory_order_relaxed); }

int GlyphCount() {
  State& s = S();
  std::lock_guard<std::mutex> lock(s.mutex);
  return s.glyphs;
}

void SetFontDir(const std::string& dir) {
  State& s = S();
  std::lock_guard<std::mutex> lock(s.mutex);
  s.dir = dir;
  if (!s.dir.empty() && s.dir.back() != '/') s.dir += '/';
}

}  // namespace xps360::xui::glyphs
