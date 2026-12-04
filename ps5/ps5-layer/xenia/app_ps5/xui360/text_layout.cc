/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 text layout (lang). See text_layout.h.                               *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/text_layout.h"

#include <string>
#include <unordered_map>

#include "xenia/app_ps5/xui360/assets/ui_sans_msdf.h"
#include "xenia/app_ps5/xui360/text_shape.h"

namespace xps360::xui::layout {

namespace {

// XPS360 UI Sans lookup: Latin-1 direct, the rest by map.
struct FontTable {
  const ui_sans::Glyph* low[256] = {};
  std::unordered_map<uint32_t, const ui_sans::Glyph*> high;
};

const FontTable* Tables() {
  static FontTable* tables = [] {
    auto* t = new FontTable[ui_sans::kFontCount];
    for (size_t i = 0; i < ui_sans::kGlyphCount; ++i) {
      const ui_sans::Glyph& g = ui_sans::kGlyphs[i];
      if (g.font >= ui_sans::kFontCount) continue;
      if (g.cp < 256) {
        t[g.font].low[g.cp] = &g;
      } else {
        t[g.font].high[g.cp] = &g;
      }
    }
    return t;
  }();
  return tables;
}

const ui_sans::Glyph* UiSans(int weight, uint32_t cp) {
  const FontTable& t = Tables()[weight % ui_sans::kFontCount];
  if (cp < 256) return t.low[cp];
  auto it = t.high.find(cp);
  return it == t.high.end() ? nullptr : it->second;
}

glyphs::Quad FromUiSans(const ui_sans::Glyph& g) {
  glyphs::Quad q;
  q.adv = g.adv;
  q.pl = g.pl;
  q.pt = g.pt;
  q.pr = g.pr;
  q.pb = g.pb;
  q.u0 = g.al / float(ui_sans::kAtlasWidth);
  q.v0 = g.at / float(ui_sans::kAtlasHeight);
  q.u1 = g.ar / float(ui_sans::kAtlasWidth);
  q.v1 = g.ab / float(ui_sans::kAtlasHeight);
  q.range_em = ui_sans::kDistanceRange / ui_sans::kAtlasEmSize;
  q.tex = 0;
  q.box = g.ar > g.al;
  return q;
}

// Drawn as nothing: joiners, marks of direction, the word joiner (i18n's
// "already translated" marker), variation selectors, soft hyphen.
bool ZeroWidth(uint32_t c) {
  return (c >= 0x200B && c <= 0x200F) || (c >= 0x2060 && c <= 0x2064) ||
         (c >= 0x202A && c <= 0x202E) || (c >= 0x2066 && c <= 0x2069) || c == 0xFEFF ||
         c == 0x00AD || c == 0x034F || c == 0x061C || (c >= 0xFE00 && c <= 0xFE0F);
}

bool SpaceLike(uint32_t c) {
  return c == 0xA0 || (c >= 0x2000 && c <= 0x200A) || c == 0x202F || c == 0x205F;
}

// Letters, digits and signs of Latin text (what SST Vietnamese draws when a
// string goes all-SST).
bool Latinish(uint32_t c) {
  return (c >= 0x20 && c < 0x7F) || (c >= 0xA0 && c <= 0x24F) || (c >= 0x300 && c <= 0x36F) ||
         (c >= 0x1E00 && c <= 0x1EFF) || (c >= 0x2010 && c <= 0x2027) || c == 0x20AB;
}

// ASCII pair kerning of XPS360 UI Sans (Selawik has none of its own; own
// values, em, every weight) - unchanged from the canvas.
struct KernPair {
  char a, b;
  float em;
};
constexpr KernPair kKern[] = {
    {'A', 'V', -0.06f},  {'A', 'W', -0.045f}, {'A', 'Y', -0.07f},
    {'A', 'T', -0.06f},  {'A', 'v', -0.03f},  {'A', 'w', -0.025f},
    {'A', 'y', -0.03f},  {'V', 'A', -0.06f},  {'W', 'A', -0.045f},
    {'Y', 'A', -0.07f},  {'T', 'A', -0.06f},  {'L', 'T', -0.08f},
    {'L', 'V', -0.07f},  {'L', 'W', -0.05f},  {'L', 'Y', -0.09f},
    {'L', 'y', -0.04f},  {'T', 'a', -0.07f},  {'T', 'e', -0.07f},
    {'T', 'o', -0.07f},  {'T', 'c', -0.07f},  {'T', 's', -0.06f},
    {'T', 'r', -0.05f},  {'T', 'u', -0.05f},  {'T', 'w', -0.05f},
    {'T', 'y', -0.05f},  {'T', '.', -0.08f},  {'T', ',', -0.08f},
    {'V', 'a', -0.05f},  {'V', 'e', -0.05f},  {'V', 'o', -0.05f},
    {'V', '.', -0.08f},  {'V', ',', -0.08f},  {'W', 'a', -0.035f},
    {'W', 'e', -0.035f}, {'W', 'o', -0.035f}, {'W', '.', -0.06f},
    {'W', ',', -0.06f},  {'Y', 'a', -0.07f},  {'Y', 'e', -0.07f},
    {'Y', 'o', -0.07f},  {'Y', 'u', -0.05f},  {'Y', '.', -0.09f},
    {'Y', ',', -0.09f},  {'P', 'a', -0.03f},  {'P', 'e', -0.03f},
    {'P', 'o', -0.03f},  {'P', '.', -0.11f},  {'P', ',', -0.11f},
    {'F', '.', -0.09f},  {'F', ',', -0.09f},  {'F', 'a', -0.03f},
    {'r', '.', -0.06f},  {'r', ',', -0.06f},  {'y', '.', -0.05f},
    {'y', ',', -0.05f},  {'v', '.', -0.05f},  {'v', ',', -0.05f},
    {'w', '.', -0.04f},  {'w', ',', -0.04f},  {'f', '.', -0.03f},
    {'R', 'T', -0.02f},  {'R', 'V', -0.02f},  {'R', 'Y', -0.03f},
    {'K', 'o', -0.02f},  {'k', 'o', -0.015f}, {'D', 'A', -0.02f},
    {'O', 'A', -0.02f},  {'A', 'O', -0.02f},  {'A', 'C', -0.02f},
};

float Kern(uint32_t a, uint32_t b) {
  if (a > 0x7F || b > 0x7F) return 0;
  for (const KernPair& k : kKern) {
    if (uint32_t(uint8_t(k.a)) == a && uint32_t(uint8_t(k.b)) == b) return k.em;
  }
  return 0;
}

constexpr int kLangVi = 15;
constexpr int kLangCjkFirst = 1;  // zh-Hans, zh-Hant, ja, ko
constexpr int kLangCjkLast = 4;
constexpr int kLangAr = 16;

bool IsCjk(uint32_t c) {
  return (c >= 0x2E80 && c <= 0x2FFF) || (c >= 0x3001 && c <= 0x30FF) ||
         (c >= 0x3100 && c <= 0x31FF) || (c >= 0x3400 && c <= 0x4DBF) ||
         (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0xF900 && c <= 0xFAFF) ||
         (c >= 0xFF01 && c <= 0xFF60) || (c >= 0x20000 && c <= 0x2FFFF);
}

// Not at the start of a line (closing punctuation, small kana, prolonged
// sound mark) / not at the end (opening brackets).
bool NoStart(uint32_t c) {
  switch (c) {
    case ',': case '.': case ':': case ';': case '!': case '?': case ')': case ']':
    case '}': case '%': case 0x3001: case 0x3002: case 0xFF0C: case 0xFF0E:
    case 0xFF1A: case 0xFF1B: case 0xFF01: case 0xFF1F: case 0xFF09: case 0x300D:
    case 0x300F: case 0x3011: case 0x3015: case 0x3009: case 0x300B: case 0x30FC:
    case 0x30FB: case 0x2026: case 0xFF05: case 0x3005: case 0x309D: case 0x309E:
    case 0x30FD: case 0x30FE: case 0x3041: case 0x3043: case 0x3045: case 0x3047:
    case 0x3049: case 0x3063: case 0x3083: case 0x3085: case 0x3087: case 0x30A1:
    case 0x30A3: case 0x30A5: case 0x30A7: case 0x30A9: case 0x30C3: case 0x30E3:
    case 0x30E5: case 0x30E7: case 0x201D: case 0x2019: case 0xBB:
      return true;
    default:
      return false;
  }
}
bool NoEnd(uint32_t c) {
  switch (c) {
    case '(': case '[': case '{': case 0xFF08: case 0x300C: case 0x300E: case 0x3010:
    case 0x3014: case 0x3008: case 0x300A: case 0x201C: case 0x2018: case 0xAB:
      return true;
    default:
      return false;
  }
}

}  // namespace

namespace {
// A language's own name in the language pickers comes after U+2062 (drawn as
// nothing; metro_lang.inc kOwnName), up to " - " or the end. Its language,
// from its script: it is laid out as that language's own screens lay it out,
// whatever the app language (the same font, the same glyphs).
int OwnNameLang(const std::vector<uint32_t>& cps, size_t from, size_t to) {
  bool han = false, viet = false;
  for (size_t i = from; i < to; ++i) {
    const uint32_t c = cps[i];
    if (shape::IsRtl(c)) return kLangAr;
    if (shape::IsThai(c)) return 14;                       // th
    if ((c >= 0xAC00 && c <= 0xD7AF) || (c >= 0x1100 && c <= 0x11FF)) return 4;  // ko
    if (c >= 0x3040 && c <= 0x30FF) return 3;              // ja (kana)
    if (c == 0x65E5 || c == 0x8A9E) return 3;              // 日本語
    if (c == 0x7E41 || c == 0x9AD4) return 2;              // 繁體: zh-Hant
    if (c >= 0x4E00 && c <= 0x9FFF) han = true;
    if (c >= 0x1EA0 && c <= 0x1EFF) viet = true;
  }
  if (han) return 1;  // zh-Hans
  if (viet) return kLangVi;
  return 0;  // Latin / Cyrillic: as any of those languages (English's rules)
}

void LayNow(int weight, int lang, std::string_view utf8, Line* out) {
  out->glyphs.clear();
  out->width = 0;
  if (utf8.empty()) return;
  thread_local std::vector<uint32_t> cps;
  shape::Decode(std::string(utf8), cps);
  // XPS360 lang: the own-name run (left to right lines only; an Arabic name
  // is right to left and gets its font from its script below).
  thread_local std::vector<uint8_t> own;
  own.assign(cps.size(), 0);
  int own_lang = -1;
  for (size_t m = 0; m < cps.size(); ++m) {
    if (cps[m] != 0x2062) continue;
    size_t e = m + 1;
    while (e < cps.size() && !(e + 2 < cps.size() && cps[e] == ' ' && cps[e + 1] == '-' &&
                               cps[e + 2] == ' ')) {
      ++e;
    }
    own_lang = OwnNameLang(cps, m + 1, e);
    for (size_t k = m + 1; k < e; ++k) own[k] = 1;
    break;
  }
  if (shape::HasRtl(cps)) {
    own.assign(cps.size(), 0);  // reordered: positions no longer match
    // Right to left as a paragraph only in Arabic; a left-to-right language
    // keeps its own direction for a line with an Arabic name in it.
    shape::Visual(cps, lang == kLangAr);
    own.assign(cps.size(), 0);  // (shaping may change the length)
  } else if (lang == kLangAr) {
    const size_t before = cps.size();
    shape::JoinPercent(cps);  // a bare value ("50 %") as in Arabic text
    if (cps.size() != before) own.assign(cps.size(), 0);
  }
  // All-SST Latin: Vietnamese, or letters UI Sans lacks.
  bool sst_latin = lang == kLangVi;
  bool thai = false;
  // The own-name run: SST Latin only as its own language would have it.
  bool own_sst = own_lang == kLangVi;
  for (size_t i = 0; i < cps.size(); ++i) {
    const uint32_t c = cps[i];
    if (c >= 0xC0 && Latinish(c) && !SpaceLike(c) && !UiSans(weight, c)) {
      if (own[i]) {
        own_sst = true;
      } else {
        sst_latin = true;
      }
    }
    if (shape::IsThai(c)) thai = true;
  }
  float pen = 0;
  uint32_t prev = 0;
  for (size_t i = 0; i < cps.size(); ++i) {
    uint32_t c = cps[i];
    if (ZeroWidth(c) || c == '\n' || c == '\r') continue;
    glyphs::Quad q;
    bool ok = false, sans = false;
    // The language this glyph is looked up for: an own-name run's own one.
    const int gl = own[i] ? own_lang : lang;
    if ((own[i] ? own_sst : sst_latin) && Latinish(c)) {
      ok = glyphs::FindIn(glyphs::kSstViet, weight, SpaceLike(c) ? ' ' : c, &q);
    }
    // Arabic-script letters always from the Arabic fonts (Cairo, then SST
    // Arabic), whatever the app language: the other fonts have the plain
    // letters (an isolated alef) but not the joined forms, and a word drawn
    // from two fonts falls apart.
    if (!ok && shape::IsArabicScript(c)) {
      ok = glyphs::FindIn(glyphs::kArabic, weight, c, &q) ||
           glyphs::FindIn(glyphs::kSstArabic, weight, c, &q);
    }
    // Chinese, Japanese and Korean screens: their ideographs, kana and
    // Hangul all come from the language's own font. UI Sans carries a few
    // of them (for the language names) in another weight.
    if (!ok && gl >= kLangCjkFirst && gl <= kLangCjkLast && c >= 0x2E80) {
      ok = glyphs::Find(gl, weight, c, &q);
    }
    if (!ok) {
      if (SpaceLike(c)) c = ' ';
      if (const ui_sans::Glyph* g = UiSans(weight, c)) {
        q = FromUiSans(*g);
        ok = sans = true;
      }
    }
    if (!ok) ok = glyphs::Find(gl, weight, c, &q);
    if (!ok) {
      prev = 0;
      continue;
    }
    if (sans) pen += Kern(prev, c);
    prev = sans ? c : 0;
    Placed p;
    p.q = q;
    p.x = pen;
    if (thai && shape::IsThaiMark(c)) {
      float dx, dy;
      shape::ThaiMarkOffset(cps, i, &dx, &dy);
      p.dx = dx;
      p.dy = -dy;
    }
    out->glyphs.push_back(p);
    pen += q.adv;
  }
  out->width = pen;
}

struct Cache {
  uint32_t epoch = 0;
  int lang = -1;
  std::unordered_map<std::string, Line> lines[3];
  size_t count = 0;
};
}  // namespace

const Line& Lay(int weight, int lang, std::string_view utf8) {
  weight = weight < 0 ? 0 : weight > 2 ? 2 : weight;
  thread_local Cache cache;
  const uint32_t epoch = glyphs::Epoch();
  if (cache.epoch != epoch || cache.lang != lang || cache.count > 3000) {
    for (auto& m : cache.lines) m.clear();
    cache.count = 0;
    cache.epoch = epoch;
    cache.lang = lang;
  }
  auto& m = cache.lines[weight];
  auto it = m.find(std::string(utf8));
  if (it != m.end()) return it->second;
  Line& line = m[std::string(utf8)];
  ++cache.count;
  LayNow(weight, lang, utf8, &line);
  return line;
}

float Width(int weight, int lang, std::string_view utf8) {
  return Lay(weight, lang, utf8).width;
}

std::string Fit(int weight, int lang, float size, std::string_view utf8, float max_w) {
  if (max_w <= 0 || Width(weight, lang, utf8) * size <= max_w) return std::string(utf8);
  static const std::string kEllipsis = "\xE2\x80\xA6";
  // Whole characters off the end (never half of one: the canvas' old cut
  // could leave a lead byte), and no Thai mark without its letter.
  std::vector<uint32_t> cps;
  shape::Decode(std::string(utf8), cps);
  std::string t;
  while (!cps.empty()) {
    // The last cluster: its marks, then the letter they sit on.
    uint32_t last;
    do {
      last = cps.back();
      cps.pop_back();
    } while (!cps.empty() && shape::IsThaiMark(last));
    while (!cps.empty() && cps.back() == ' ') cps.pop_back();
    t = shape::Encode(cps);
    if (Width(weight, lang, t + kEllipsis) * size <= max_w) break;
  }
  return t + kEllipsis;
}

// Wrapping breaks where the language does (spaces; between Chinese /
// Japanese characters; U+200B, which the Thai lines carry between words),
// honours line breaks, and cuts a word longer than the line by characters.
namespace {
// Can a line start at cps[k]? Not on a mark or combining sign, not on a Thai
// following vowel (SARA A, SARA AA, SARA AM, LAKKHANGYAO), not right after a
// Thai leading vowel (SARA E .. SARA AI MAIMALAI, which goes with the letter
// after it).
bool ClusterStart(const std::vector<uint32_t>& cps, size_t k) {
  if (k == 0 || k >= cps.size()) return true;
  const uint32_t c = cps[k], p = cps[k - 1];
  if (shape::IsThaiMark(c) || (c >= 0x0300 && c <= 0x036F)) return false;
  if (c == 0x0E30 || c == 0x0E32 || c == 0x0E33 || c == 0x0E45) return false;
  if (p >= 0x0E40 && p <= 0x0E44) return false;
  return true;
}
}  // namespace

std::vector<std::string> Wrap(int weight, int lang, float size, std::string_view text,
                              float max_w, int max_lines) {
  std::vector<std::string> out;
  std::vector<uint32_t> cps;
  shape::Decode(std::string(text), cps);
  const size_t n = cps.size();
  auto piece = [&](size_t a, size_t b) {
    while (b > a && (cps[b - 1] == ' ' || cps[b - 1] == 0x200B)) --b;
    return shape::Encode(std::vector<uint32_t>(cps.begin() + a, cps.begin() + b));
  };
  auto fits = [&](size_t a, size_t b) {
    return Width(weight, lang, piece(a, b)) * size <= max_w;
  };
  size_t i = 0;
  while (i < n && int(out.size()) < max_lines) {
    while (i < n && (cps[i] == ' ' || cps[i] == 0x200B)) ++i;
    if (i >= n) break;
    size_t best = 0;
    for (size_t j = i + 1; j <= n; ++j) {
      const bool hard = j < n && cps[j] == 0x0A;
      if (j < n && !hard && !BreakBefore(cps, j)) continue;
      if (fits(i, j)) {
        best = j;
      } else {
        break;
      }
      if (hard) break;
    }
    if (!best) {
      // One word wider than the line: as many characters as fit.
      best = i + 1;
      while (best < n && cps[best] != 0x0A && fits(i, best + 1)) ++best;
      // Thai lines with no word marks (or a word longer than the line): cut
      // between grapheme clusters, never inside one.
      while (best < n && best > i + 1 && !ClusterStart(cps, best)) --best;
    }
    std::string s = piece(i, best);
    size_t next = best;
    if (next < n && cps[next] == 0x0A) ++next;
    bool more = false;
    for (size_t k = next; k < n; ++k) {
      if (cps[k] != ' ' && cps[k] != 0x0A && cps[k] != 0x200B) {
        more = true;
        break;
      }
    }
    if (int(out.size()) == max_lines - 1 && more) {
      std::vector<uint32_t> rest(cps.begin() + i, cps.end());
      for (uint32_t& r : rest) {
        if (r == 0x0A) r = ' ';
      }
      s = Fit(weight, lang, size, shape::Encode(rest), max_w);
    }
    out.push_back(std::move(s));
    i = next;
  }
  return out;
}

bool BreakBefore(const std::vector<uint32_t>& cps, size_t i) {
  if (i == 0 || i >= cps.size()) return false;
  const uint32_t a = cps[i - 1], b = cps[i];
  if (b == ' ' || b == 0x200B || b == 0x3000) return false;  // break after them
  if (a == ' ' || a == 0x200B || a == 0x3000) return true;
  if (shape::IsThaiMark(b) || (b >= 0x0300 && b <= 0x036F)) return false;
  if (IsCjk(a) || IsCjk(b)) return !NoStart(b) && !NoEnd(a);
  return false;
}

}  // namespace xps360::xui::layout
