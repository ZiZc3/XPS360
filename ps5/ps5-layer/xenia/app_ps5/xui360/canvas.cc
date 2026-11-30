/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 canvas (ui1). See canvas.h.                                          *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/canvas.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

#include "xenia/app_ps5/xui360/assets/icons_atlas.h"
#include "xenia/app_ps5/xui360/assets/ui_sans_msdf.h"
#include "xenia/base/logging.h"

namespace xps360::xui {

namespace {

// Glyph lookup: Latin-1 direct, the rest by map.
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

const ui_sans::Glyph* Find(Font font, uint32_t cp) {
  const FontTable& t = Tables()[int(font) % ui_sans::kFontCount];
  // ui7: U+00A0 (no-break space, e.g. Crysis 3 catalog title after the (R))
  // has a glyph slot in the atlas that drew as an odd mark: a plain space.
  if (cp == 0xA0) cp = ' ';
  if (cp < 256) {
    if (t.low[cp]) return t.low[cp];
  } else {
    auto it = t.high.find(cp);
    if (it != t.high.end()) return it->second;
  }
  // ui6: no glyph. Space-like characters take a space; everything else
  // (CJK, emoji, joiners, variation selectors, U+FFFD) is skipped cleanly
  // instead of drawing "?". Each one is logged once.
  if (cp == 0xA0 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x202F || cp == 0x205F ||
      cp == 0x3000) {
    return t.low[' '];
  }
  {
    static std::mutex m;
    static std::unordered_set<uint32_t> told;
    std::lock_guard<std::mutex> lock(m);
    if (told.size() < 512 && told.insert(cp).second) {
      XELOGW("XPS360 ui: missing glyph U+{:04X} (skipped)", cp);
    }
  }
  return nullptr;
}

// UTF-8 -> code point; advances |i|. Bad bytes become U+FFFD ('?' later).
uint32_t NextCodepoint(const std::string& s, size_t& i) {
  const uint8_t c = uint8_t(s[i++]);
  if (c < 0x80) return c;
  int extra = c >= 0xF8 ? -1 : c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
  if (extra <= 0) return 0xFFFD;  // a stray continuation / invalid lead byte
  uint32_t cp = c & (0x3F >> extra);
  int got = 0;
  while (got < extra && i < s.size() && (uint8_t(s[i]) & 0xC0) == 0x80) {
    cp = (cp << 6) | (uint8_t(s[i++]) & 0x3F);
    ++got;
  }
  // ui6: a cut sequence is not a character. Latin-1 bytes that are not
  // UTF-8 (a lone 0xC0-0xFF lead) show as themselves.
  if (got < extra) return got == 0 ? uint32_t(c) : 0xFFFD;
  return cp;
}

// ui2 kerning: Selawik 1.01 has no pair kerning (its GPOS only places
// marks), so classic pairs get our own values (em), the same for every
// weight. Own table, not from any other font.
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
}  // namespace

Color Color::WithAlpha(float alpha) const {
  Color c = *this;
  c.a = uint8_t(std::clamp(alpha, 0.0f, 1.0f) * a + 0.5f);
  return c;
}

uint32_t Color::Packed(float opacity) const {
  const uint32_t alpha = uint32_t(std::clamp(opacity, 0.0f, 1.0f) * a + 0.5f);
  return uint32_t(r) | (uint32_t(g) << 8) | (uint32_t(b) << 16) | (alpha << 24);
}

Canvas::Canvas(DrawList& list, float target_height)
    : list_(list), unit_(target_height / 720.0f) {}

void Canvas::Quad(TextureId tex, Kind kind, float x0, float y0, float x1,
                  float y1, float cx, float cy, const uint32_t colors[4],
                  const float p[4], float u0, float v0, float u1, float v1) {
  Vertex* v = list_.AddQuad(tex);
  auto set = [&](Vertex& o, float x, float y, float u, float vv, uint32_t c) {
    o.x = x;
    o.y = y;
    o.u = u;
    o.v = vv;
    o.lx = x - cx;
    o.ly = y - cy;
    o.rgba = c;
    o.kind = kind;
    o.p[0] = p[0];
    o.p[1] = p[1];
    o.p[2] = p[2];
    o.p[3] = p[3];
  };
  // TL TR BL, TR BR BL.
  set(v[0], x0, y0, u0, v0, colors[0]);
  set(v[1], x1, y0, u1, v0, colors[1]);
  set(v[2], x0, y1, u0, v1, colors[3]);
  set(v[3], x1, y0, u1, v0, colors[1]);
  set(v[4], x1, y1, u1, v1, colors[2]);
  set(v[5], x0, y1, u0, v1, colors[3]);
}

// ui4: a quad with its own uv per corner (TL, TR, BR, BL), one colour.
void Canvas::QuadUV4(TextureId tex, Kind kind, float x0, float y0, float x1,
                     float y1, const float uv[8], uint32_t color,
                     const float p[4]) {
  Vertex* v = list_.AddQuad(tex);
  const float cx = (x0 + x1) * 0.5f, cy = (y0 + y1) * 0.5f;
  auto set = [&](Vertex& o, float x, float y, int corner) {
    o.x = x;
    o.y = y;
    o.u = uv[corner * 2];
    o.v = uv[corner * 2 + 1];
    o.lx = x - cx;
    o.ly = y - cy;
    o.rgba = color;
    o.kind = kind;
    for (int i = 0; i < 4; ++i) o.p[i] = p[i];
  };
  set(v[0], x0, y0, 0);
  set(v[1], x1, y0, 1);
  set(v[2], x0, y1, 3);
  set(v[3], x1, y0, 1);
  set(v[4], x1, y1, 2);
  set(v[5], x0, y1, 3);
}

void Canvas::Blurred(TextureId tex, float x, float y, float w, float h,
                     int tex_w, int tex_h, Color tint) {
  if (w <= 0 || h <= 0 || tex_w <= 0 || tex_h <= 0) return;
  const float uv[8] = {0, 0, 1, 0, 1, 1, 0, 1};
  const float p[4] = {1.0f / float(tex_w), 1.0f / float(tex_h), 0, 0};
  QuadUV4(tex, kBlur, X(x), Y(y), X(x + w), Y(y + h), uv, tint.Packed(opacity_ * fade_),
          p);
}

void Canvas::TextUp(Font font, float size, float x, float y, Color col,
                    const std::string& utf8) {
  const float pxx = size * xf_.sx * unit_, pxy = size * xf_.sy * unit_;
  const float px = std::min(pxx, pxy);
  const float bx = X(x), by = Y(y);
  const uint32_t c = col.Packed(opacity_ * fade_);
  const float range = ui_sans::kDistanceRange * px / ui_sans::kAtlasEmSize;
  const float p[4] = {range, 1.0f, 0, 0};
  const float iw = 1.0f / ui_sans::kAtlasWidth, ih = 1.0f / ui_sans::kAtlasHeight;
  float pen = 0;
  uint32_t prev = 0;
  for (size_t i = 0; i < utf8.size();) {
    const uint32_t cp = NextCodepoint(utf8, i);
    const ui_sans::Glyph* g = Find(font, cp);
    if (!g) continue;
    pen += Kern(prev, cp) * px;
    prev = cp;
    if (g->ar > g->al) {
      // Along the baseline (dx) goes up the screen, "down" (dy) goes right.
      const float x0 = bx + g->pt * px, x1 = bx + g->pb * px;
      const float y0 = by - (pen + g->pr * px), y1 = by - (pen + g->pl * px);
      const float uv[8] = {g->ar * iw, g->at * ih, g->ar * iw, g->ab * ih,
                           g->al * iw, g->ab * ih, g->al * iw, g->at * ih};
      QuadUV4(0, kMsdf, x0, y0, x1, y1, uv, c, p);
    }
    pen += g->adv * px;
  }
}

void Canvas::TextDown(Font font, float size, float x, float y, Color col,
                      const std::string& utf8) {
  const float pxx = size * xf_.sx * unit_, pxy = size * xf_.sy * unit_;
  const float px = std::min(pxx, pxy);
  const float bx = X(x), by = Y(y);
  const uint32_t c = col.Packed(opacity_ * fade_);
  const float range = ui_sans::kDistanceRange * px / ui_sans::kAtlasEmSize;
  const float p[4] = {range, 1.0f, 0, 0};
  const float iw = 1.0f / ui_sans::kAtlasWidth, ih = 1.0f / ui_sans::kAtlasHeight;
  float pen = 0;
  uint32_t prev = 0;
  for (size_t i = 0; i < utf8.size();) {
    const uint32_t cp = NextCodepoint(utf8, i);
    const ui_sans::Glyph* g = Find(font, cp);
    if (!g) continue;
    pen += Kern(prev, cp) * px;
    prev = cp;
    if (g->ar > g->al) {
      // Along the baseline (dx) goes down the screen, "up" (-dy) goes right.
      const float x0 = bx - g->pb * px, x1 = bx - g->pt * px;
      const float y0 = by + (pen + g->pl * px), y1 = by + (pen + g->pr * px);
      const float uv[8] = {g->al * iw, g->ab * ih, g->al * iw, g->at * ih,
                           g->ar * iw, g->at * ih, g->ar * iw, g->ab * ih};
      QuadUV4(0, kMsdf, x0, y0, x1, y1, uv, c, p);
    }
    pen += g->adv * px;
  }
}

Canvas::Xform Canvas::MapRect(float x, float y, float w, float h, float nx,
                              float ny, float nw, float nh) {
  Xform t;
  t.sx = w > 0 ? nw / w : 1;
  t.sy = h > 0 ? nh / h : 1;
  t.tx = nx - x * t.sx;
  t.ty = ny - y * t.sy;
  return t;
}

void Canvas::Rect(float x, float y, float w, float h, Color c, float radius) {
  const Color corners[4] = {c, c, c, c};
  Rect(x, y, w, h, corners, radius);
}

void Canvas::Rect(float x, float y, float w, float h, const Color corners[4],
                  float radius) {
  if (w <= 0 || h <= 0) return;
  const float x0 = X(x), y0 = Y(y), x1 = X(x + w), y1 = Y(y + h);
  const float m = 1.0f;  // room for the anti-aliased edge
  uint32_t c[4];
  for (int i = 0; i < 4; ++i) c[i] = corners[i].Packed(opacity_ * fade_);
  const float p[4] = {(x1 - x0) * 0.5f, (y1 - y0) * 0.5f, L(radius), 0};
  Quad(kAnyTexture, kFill, x0 - m, y0 - m, x1 + m, y1 + m, (x0 + x1) * 0.5f,
       (y0 + y1) * 0.5f, c, p);
}

void Canvas::VerticalGradient(float x, float y, float w, float h,
                              const float* stop_y, const Color* stop_c, int n) {
  // Bands between stops, clipped to [y, y+h]; flat ends outside the stops.
  auto at = [&](float yy) {
    if (yy <= stop_y[0]) return stop_c[0];
    for (int i = 1; i < n; ++i) {
      if (yy <= stop_y[i]) {
        const float t = (yy - stop_y[i - 1]) / std::max(1e-3f, stop_y[i] - stop_y[i - 1]);
        Color c;
        c.r = uint8_t(stop_c[i - 1].r + (stop_c[i].r - stop_c[i - 1].r) * t + 0.5f);
        c.g = uint8_t(stop_c[i - 1].g + (stop_c[i].g - stop_c[i - 1].g) * t + 0.5f);
        c.b = uint8_t(stop_c[i - 1].b + (stop_c[i].b - stop_c[i - 1].b) * t + 0.5f);
        c.a = uint8_t(stop_c[i - 1].a + (stop_c[i].a - stop_c[i - 1].a) * t + 0.5f);
        return c;
      }
    }
    return stop_c[n - 1];
  };
  std::vector<float> ys = {y};
  for (int i = 0; i < n; ++i) {
    if (stop_y[i] > y && stop_y[i] < y + h) ys.push_back(stop_y[i]);
  }
  ys.push_back(y + h);
  for (size_t i = 0; i + 1 < ys.size(); ++i) {
    const Color top = at(ys[i]), bottom = at(ys[i + 1]);
    const uint32_t c[4] = {top.Packed(opacity_ * fade_), top.Packed(opacity_ * fade_),
                           bottom.Packed(opacity_ * fade_), bottom.Packed(opacity_ * fade_)};
    const float x0 = X(x), x1 = X(x + w), y0 = Y(ys[i]), y1 = Y(ys[i + 1]);
    // Huge half size: plain fill, no edge (bands meet exactly).
    const float p[4] = {1e6f, 1e6f, 0, 0};
    Quad(kAnyTexture, kFill, x0, y0, x1, y1, (x0 + x1) * 0.5f, (y0 + y1) * 0.5f,
         c, p);
  }
}

void Canvas::Shadow(float x, float y, float w, float h, float radius,
                    float sigma, Color col) {
  const float s = std::max(0.5f, L(sigma));
  const float x0 = X(x), y0 = Y(y), x1 = X(x + w), y1 = Y(y + h);
  const float m = 3.0f * s + 1.0f;
  const uint32_t c = col.Packed(opacity_ * fade_);
  const uint32_t cs[4] = {c, c, c, c};
  const float p[4] = {(x1 - x0) * 0.5f, (y1 - y0) * 0.5f, L(radius), s};
  Quad(kAnyTexture, kShadow, x0 - m, y0 - m, x1 + m, y1 + m, (x0 + x1) * 0.5f,
       (y0 + y1) * 0.5f, cs, p);
}

void Canvas::Image(TextureId tex, float x, float y, float w, float h,
                   float radius, Color tint) {
  if (tex == kAnyTexture) return;
  const float x0 = X(x), y0 = Y(y), x1 = X(x + w), y1 = Y(y + h);
  const uint32_t c = tint.Packed(opacity_ * fade_);
  const uint32_t cs[4] = {c, c, c, c};
  const float p[4] = {(x1 - x0) * 0.5f, (y1 - y0) * 0.5f, L(radius), 0};
  Quad(tex, kImage, x0, y0, x1, y1, (x0 + x1) * 0.5f, (y0 + y1) * 0.5f, cs, p,
       0, 0, 1, 1);
}

void Canvas::ImageUV(TextureId tex, float x, float y, float w, float h,
                     float u0, float v0, float u1, float v1,
                     const Color corners[4]) {
  if (tex == kAnyTexture) return;
  const float x0 = X(x), y0 = Y(y), x1 = X(x + w), y1 = Y(y + h);
  uint32_t c[4];
  for (int i = 0; i < 4; ++i) c[i] = corners[i].Packed(opacity_ * fade_);
  const float p[4] = {(x1 - x0) * 0.5f, (y1 - y0) * 0.5f, 0, 0};
  Quad(tex, kImage, x0, y0, x1, y1, (x0 + x1) * 0.5f, (y0 + y1) * 0.5f, c, p,
       u0, v0, u1, v1);
}

void Canvas::Poly4(const float xy[8], const Color corners[4]) {
  Vertex* v = list_.AddQuad(kAnyTexture);
  float px[4], py[4];
  uint32_t c[4];
  for (int i = 0; i < 4; ++i) {
    px[i] = X(xy[i * 2]);
    py[i] = Y(xy[i * 2 + 1]);
    c[i] = corners[i].Packed(opacity_ * fade_);
  }
  const int order[6] = {0, 1, 3, 1, 2, 3};
  for (int k = 0; k < 6; ++k) {
    const int i = order[k];
    Vertex& o = v[k];
    o.x = px[i];
    o.y = py[i];
    o.u = o.v = 0;
    o.lx = o.ly = 0;
    o.rgba = c[i];
    o.kind = kFill;
    o.p[0] = o.p[1] = 1e6f;  // plain fill, no edge
    o.p[2] = o.p[3] = 0;
  }
}

void Canvas::ImageQuad(TextureId tex, const float xy[8], const float uv[8],
                       const Color corners[4]) {
  if (tex == kAnyTexture) return;
  Vertex* v = list_.AddQuad(tex);
  const int order[6] = {0, 1, 3, 1, 2, 3};
  for (int k = 0; k < 6; ++k) {
    const int i = order[k];
    Vertex& o = v[k];
    o.x = X(xy[i * 2]);
    o.y = Y(xy[i * 2 + 1]);
    o.u = uv[i * 2];
    o.v = uv[i * 2 + 1];
    o.lx = o.ly = 0;
    o.rgba = corners[i].Packed(opacity_ * fade_);
    o.kind = kImage;
    o.p[0] = o.p[1] = 1e6f;  // no rounded mask
    o.p[2] = o.p[3] = 0;
  }
}

void Canvas::Ring(float cx, float cy, float r, float thickness, Color col) {
  const float R = L(r + thickness * 0.5f) + 1.5f;
  const float px = X(cx), py = Y(cy);
  const uint32_t c = col.Packed(opacity_ * fade_);
  const uint32_t cs[4] = {c, c, c, c};
  const float p[4] = {L(r), L(thickness * 0.5f), 0, 0};
  Quad(kAnyTexture, kRing, px - R, py - R, px + R, py + R, px, py, cs, p);
}

void Canvas::Disc(float cx, float cy, float r, Color c) {
  Rect(cx - r, cy - r, 2 * r, 2 * r, c, r);
}

void Canvas::Line(float x0, float y0, float x1, float y1, float thickness,
                  Color col) {
  const float ht = L(thickness * 0.5f);
  const float m = ht + 1.5f;
  const float ax = X(x0), ay = Y(y0), bx = X(x1), by = Y(y1);
  const float qx0 = std::min(ax, bx) - m, qy0 = std::min(ay, by) - m;
  const float qx1 = std::max(ax, bx) + m, qy1 = std::max(ay, by) + m;
  const float cx = (qx0 + qx1) * 0.5f, cy = (qy0 + qy1) * 0.5f;
  const uint32_t c = col.Packed(opacity_ * fade_);
  const uint32_t cs[4] = {c, c, c, c};
  const float p[4] = {ax - cx, ay - cy, bx - cx, by - cy};
  Quad(kAnyTexture, kLine, qx0, qy0, qx1, qy1, cx, cy, cs, p, ht, 0, ht, 0);
}

void Canvas::Stroke(float x, float y, float w, float h, float radius,
                    float thickness, Color col) {
  const float ht = L(thickness * 0.5f);
  const float x0 = X(x), y0 = Y(y), x1 = X(x + w), y1 = Y(y + h);
  const float m = ht + 1.5f;
  const uint32_t c = col.Packed(opacity_ * fade_);
  const uint32_t cs[4] = {c, c, c, c};
  const float p[4] = {(x1 - x0) * 0.5f, (y1 - y0) * 0.5f, L(radius), ht};
  Quad(kAnyTexture, kStroke, x0 - m, y0 - m, x1 + m, y1 + m, (x0 + x1) * 0.5f,
       (y0 + y1) * 0.5f, cs, p);
}

// Face-button prompts (ui3): the PlayStation symbol in white on a glossy
// button coloured like the 360 button at the same place (Cross = A green,
// Circle = B red, Square = X blue, Triangle = Y yellow): darker rim, the
// body, a soft top gloss. Symbol strokes after XPSemu's glyphs (k = 0.45 r).
// |c| is unused for the colour (kept for the call sites' API).
void Canvas::DrawGlyph(Glyph g, float cx, float cy, float r, Color c) {
  (void)c;
  Color body, rim;
  switch (g) {
    case Glyph::kCross:
      body = Color::Hex(0x5DC21E);
      rim = Color::Hex(0x2F7A0C);
      break;
    case Glyph::kCircle:
      body = Color::Hex(0xE23C2E);
      rim = Color::Hex(0x8E1A12);
      break;
    case Glyph::kSquare:
      body = Color::Hex(0x2B86DE);
      rim = Color::Hex(0x124E8C);
      break;
    default:
      body = Color::Hex(0xF2C80F);
      rim = Color::Hex(0x9A7A04);
      break;
  }
  Disc(cx, cy + r * 0.06f, r * 1.04f, Color::Hex(0x000000, 0.35f));  // drop
  Disc(cx, cy, r, rim);
  Disc(cx, cy, r * 0.86f, body);
  // Gloss: a light cap over the upper half, fading down.
  const Color gloss[4] = {Color::Hex(0xFFFFFF, 0.55f), Color::Hex(0xFFFFFF, 0.55f),
                          Color::Hex(0xFFFFFF, 0.0f), Color::Hex(0xFFFFFF, 0.0f)};
  Rect(cx - r * 0.62f, cy - r * 0.8f, r * 1.24f, r * 0.72f, gloss, r * 0.36f);
  // Kenney's PlayStation symbol (CC0), white, from the icon atlas.
  int icon = icons::kButtonCross;
  if (g == Glyph::kCircle) icon = icons::kButtonCircle;
  if (g == Glyph::kSquare) icon = icons::kButtonSquare;
  if (g == Glyph::kTriangle) icon = icons::kButtonTriangle;
  Icon(icon, cx, cy, r * 2.3f, Color::Hex(0xFFFFFF));
}

void Canvas::Icon(int icon, float cx, float cy, float size, Color c) {
  if (icon < 0 || icon >= icons::kCount) return;
  const float u0 = float(icon % icons::kCols) / icons::kCols;
  const float v0 = float(icon / icons::kCols) / icons::kRows;
  const Color cs[4] = {c, c, c, c};
  ImageUV(kIconAtlas, cx - size / 2, cy - size / 2, size, size, u0, v0,
          u0 + 1.0f / icons::kCols, v0 + 1.0f / icons::kRows, cs);
}

int Canvas::TextWrapped(Font font, float size, float x, float y, float line,
                        float max_w, int max_lines, Color c,
                        const std::string& utf8) {
  std::vector<std::string> words;
  for (size_t i = 0; i < utf8.size();) {
    const size_t sp = utf8.find(' ', i);
    const size_t e = sp == std::string::npos ? utf8.size() : sp;
    if (e > i) words.push_back(utf8.substr(i, e - i));
    i = e + 1;
  }
  int lines = 0;
  size_t w = 0;
  while (w < words.size() && lines < max_lines) {
    std::string cur = words[w++];
    while (w < words.size() &&
           Measure(font, size, cur + " " + words[w]) <= max_w) {
      cur += " " + words[w++];
    }
    if (lines == max_lines - 1 && w < words.size()) {
      cur = Fit(font, size, cur + " " + words[w], max_w);
    }
    Text(font, size, x, y + lines * line, c, cur, 0, max_w);
    ++lines;
  }
  return lines;
}

float Canvas::Measure(Font font, float size, const std::string& utf8) {
  float w = 0;
  uint32_t prev = 0;
  for (size_t i = 0; i < utf8.size();) {
    const uint32_t cp = NextCodepoint(utf8, i);
    const ui_sans::Glyph* g = Find(font, cp);
    if (g) w += (g->adv + Kern(prev, cp)) * size;
    prev = cp;
  }
  return w;
}

std::string Canvas::Fit(Font font, float size, const std::string& utf8,
                        float max_w) {
  if (max_w <= 0 || Measure(font, size, utf8) <= max_w) return utf8;
  static const std::string kEllipsis = "\xE2\x80\xA6";
  std::string t = utf8;
  while (!t.empty()) {
    t.pop_back();
    while (!t.empty() && (uint8_t(t.back()) & 0xC0) == 0x80) t.pop_back();
    while (!t.empty() && t.back() == ' ') t.pop_back();
    if (Measure(font, size, t + kEllipsis) <= max_w) break;
  }
  return t + kEllipsis;
}

float Canvas::Text(Font font, float size, float x, float y, Color col,
                   const std::string& utf8, float align, float max_w,
                   float softness) {
  const std::string text = Fit(font, size, utf8, max_w);
  const float width = Measure(font, size, text);
  // Glyph boxes in the transformed space: horizontal and vertical scale.
  const float pxx = size * xf_.sx * unit_, pxy = size * xf_.sy * unit_;
  float pen = X(x - width * align);
  const float base = Y(y);
  const uint32_t c = col.Packed(opacity_ * fade_);
  const uint32_t cs[4] = {c, c, c, c};
  const float range =
      ui_sans::kDistanceRange * std::min(pxx, pxy) / ui_sans::kAtlasEmSize;
  const float p[4] = {range, softness, 0, 0};
  const float iw = 1.0f / ui_sans::kAtlasWidth, ih = 1.0f / ui_sans::kAtlasHeight;
  uint32_t prev = 0;
  for (size_t i = 0; i < text.size();) {
    const uint32_t cp = NextCodepoint(text, i);
    const ui_sans::Glyph* g = Find(font, cp);
    if (!g) continue;
    pen += Kern(prev, cp) * pxx;
    prev = cp;
    if (g->ar > g->al) {
      const float x0 = pen + g->pl * pxx, x1 = pen + g->pr * pxx;
      const float y0 = base + g->pt * pxy, y1 = base + g->pb * pxy;
      Quad(0, kMsdf, x0, y0, x1, y1, (x0 + x1) * 0.5f, (y0 + y1) * 0.5f, cs, p,
           g->al * iw, g->at * ih, g->ar * iw, g->ab * ih);
    }
    pen += g->adv * pxx;
  }
  return width;
}

}  // namespace xps360::xui