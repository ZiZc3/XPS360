/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 canvas (ui1). See canvas.h.                                          *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/canvas.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "xenia/app_ps5/xui360/assets/icons_atlas.h"
#include "xenia/app_ps5/xui360/i18n.h"         // XPS360 lang
#include "xenia/app_ps5/xui360/text_layout.h"  // XPS360 lang
#include "xenia/app_ps5/xui360/text_shape.h"   // XPS360 lang
#include "xenia/base/logging.h"

namespace xps360::xui {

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
    : list_(list), unit_(target_height / 720.0f), mirror_(i18n::Rtl()) {
  static std::once_flag once;  // XPS360 lang
  std::call_once(once, [] { Prewarm(); });
}

void Canvas::Prewarm() {
  const int lang = i18n::Current();
  if (lang == i18n::kEnglish) return;
  std::thread([lang] {
    const auto t0 = std::chrono::steady_clock::now();
    static std::mutex one;  // one warm-up at a time
    std::lock_guard<std::mutex> lock(one);
    if (i18n::Current() != lang) return;
    i18n::ForEachCurrentLine(
        [](const char* line, void* l) { layout::Width(1, *static_cast<int*>(l), line); },
        const_cast<int*>(&lang));
    XELOGI("XPS360 lang: {} glyphs ready for {} in {} ms", glyphs::GlyphCount(),
           i18n::Info(lang).code,
           std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - t0)
               .count());
  }).detach();
}

// XPS360 lang: a mirrored shape's left and right corners trade places.
void Canvas::Corners(const Color in[4], uint32_t out[4]) const {
  const float o = opacity_ * fade_;
  if (mirror_) {
    out[0] = in[1].Packed(o);
    out[1] = in[0].Packed(o);
    out[2] = in[3].Packed(o);
    out[3] = in[2].Packed(o);
  } else {
    for (int i = 0; i < 4; ++i) out[i] = in[i].Packed(o);
  }
}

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
  float x0 = X(x), x1 = X(x + w);
  if (x0 > x1) std::swap(x0, x1);  // XPS360 lang: mirrored
  QuadUV4(tex, kBlur, x0, Y(y), x1, Y(y + h), uv, tint.Packed(opacity_ * fade_), p);
}

// XPS360 lang: the rotated texts go through the same layout as Text (the
// app language's line, fonts, shaping). Mirrored, the baseline moves so the
// letters land where the mirrored layout has room for them.
void Canvas::TextUp(Font font, float size, float x, float y, Color col,
                    const std::string& utf8) {
  const float pxx = size * xf_.sx * unit_, pxy = size * xf_.sy * unit_;
  const float px = std::min(pxx, pxy);
  const float bx = X(x) + (mirror_ ? 0.55f * px : 0.0f), by = Y(y);
  const uint32_t c = col.Packed(opacity_ * fade_);
  const layout::Line& line = layout::Lay(int(font), i18n::Current(), i18n::Draw(utf8));
  for (const layout::Placed& g : line.glyphs) {
    if (!g.q.box) continue;
    const float p[4] = {g.q.range_em * px, 1.0f, 0, 0};
    const float pen = (g.x + g.dx) * px;
    // Along the baseline (dx) goes up the screen, "down" (dy) goes right.
    const float x0 = bx + (g.q.pt + g.dy) * px, x1 = bx + (g.q.pb + g.dy) * px;
    const float y0 = by - (pen + g.q.pr * px), y1 = by - (pen + g.q.pl * px);
    const float uv[8] = {g.q.u1, g.q.v0, g.q.u1, g.q.v1, g.q.u0, g.q.v1, g.q.u0, g.q.v0};
    QuadUV4(g.q.tex, kMsdf, x0, y0, x1, y1, uv, c, p);
  }
}

void Canvas::TextDown(Font font, float size, float x, float y, Color col,
                      const std::string& utf8) {
  const float pxx = size * xf_.sx * unit_, pxy = size * xf_.sy * unit_;
  const float px = std::min(pxx, pxy);
  const float bx = X(x) - (mirror_ ? 0.55f * px : 0.0f), by = Y(y);
  const uint32_t c = col.Packed(opacity_ * fade_);
  const layout::Line& line = layout::Lay(int(font), i18n::Current(), i18n::Draw(utf8));
  for (const layout::Placed& g : line.glyphs) {
    if (!g.q.box) continue;
    const float p[4] = {g.q.range_em * px, 1.0f, 0, 0};
    const float pen = (g.x + g.dx) * px;
    // Along the baseline (dx) goes down the screen, "up" (-dy) goes right.
    const float x0 = bx - (g.q.pb + g.dy) * px, x1 = bx - (g.q.pt + g.dy) * px;
    const float y0 = by + (pen + g.q.pl * px), y1 = by + (pen + g.q.pr * px);
    const float uv[8] = {g.q.u0, g.q.v1, g.q.u0, g.q.v0, g.q.u1, g.q.v0, g.q.u1, g.q.v1};
    QuadUV4(g.q.tex, kMsdf, x0, y0, x1, y1, uv, c, p);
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
  float x0 = X(x), x1 = X(x + w);
  if (x0 > x1) std::swap(x0, x1);  // XPS360 lang: mirrored
  const float y0 = Y(y), y1 = Y(y + h);
  const float m = 1.0f;  // room for the anti-aliased edge
  uint32_t c[4];
  Corners(corners, c);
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
    float x0 = X(x), x1 = X(x + w);
    if (x0 > x1) std::swap(x0, x1);  // XPS360 lang: mirrored
    const float y0 = Y(ys[i]), y1 = Y(ys[i + 1]);
    // Huge half size: plain fill, no edge (bands meet exactly).
    const float p[4] = {1e6f, 1e6f, 0, 0};
    Quad(kAnyTexture, kFill, x0, y0, x1, y1, (x0 + x1) * 0.5f, (y0 + y1) * 0.5f,
         c, p);
  }
}

void Canvas::Shadow(float x, float y, float w, float h, float radius,
                    float sigma, Color col) {
  const float s = std::max(0.5f, L(sigma));
  float x0 = X(x), x1 = X(x + w);
  if (x0 > x1) std::swap(x0, x1);  // XPS360 lang: mirrored
  const float y0 = Y(y), y1 = Y(y + h);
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
  float x0 = X(x), x1 = X(x + w);
  if (x0 > x1) std::swap(x0, x1);  // XPS360 lang: mirrored place, same picture
  const float y0 = Y(y), y1 = Y(y + h);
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
  float x0 = X(x), x1 = X(x + w);
  if (x0 > x1) std::swap(x0, x1);  // XPS360 lang: mirrored place, same picture
  const float y0 = Y(y), y1 = Y(y + h);
  uint32_t c[4];
  Corners(corners, c);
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
  // XPS360 lang: mirrored, the picture keeps its direction. The callers draw
  // a whole texture in strips (u 0..1 across the picture), so u turns round
  // across the texture, not inside each strip.
  for (int k = 0; k < 6; ++k) {
    const int i = order[k];
    Vertex& o = v[k];
    o.x = X(xy[i * 2]);
    o.y = Y(xy[i * 2 + 1]);
    o.u = mirror_ ? 1.0f - uv[i * 2] : uv[i * 2];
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
  float x0 = X(x), x1 = X(x + w);
  if (x0 > x1) std::swap(x0, x1);  // XPS360 lang: mirrored
  const float y0 = Y(y), y1 = Y(y + h);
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

// XPS360 lang: wrapping breaks where the language does (spaces; between
// Chinese / Japanese characters; U+200B, which the Thai lines carry between
// words), honours line breaks, and cuts a word longer than the line by
// characters. The lines of a text are kept (it is drawn every frame).
int Canvas::TextWrapped(Font font, float size, float x, float y, float line,
                        float max_w, int max_lines, Color c,
                        const std::string& utf8) {
  struct Key {
    std::string text;
    int font;
    float size, max_w;
    int max_lines;
    bool operator==(const Key& o) const {
      return font == o.font && size == o.size && max_w == o.max_w &&
             max_lines == o.max_lines && text == o.text;
    }
  };
  struct KeyHash {
    size_t operator()(const Key& k) const {
      return std::hash<std::string>()(k.text) ^ (size_t(k.font) << 1) ^
             std::hash<float>()(k.size * 31.0f + k.max_w) ^ size_t(k.max_lines);
    }
  };
  struct Cache {
    uint32_t generation = 0, epoch = 0;
    std::unordered_map<Key, std::vector<std::string>, KeyHash> map;
  };
  thread_local Cache cache;
  if (cache.generation != i18n::Generation() || cache.epoch != glyphs::Epoch() ||
      cache.map.size() > 400) {
    cache.map.clear();
    cache.generation = i18n::Generation();
    cache.epoch = glyphs::Epoch();
  }
  Key key{utf8, int(font), size, max_w, max_lines};
  auto it = cache.map.find(key);
  if (it == cache.map.end()) {
    it = cache.map.emplace(std::move(key), WrapLines(font, size, i18n::Draw(utf8), max_w,
                                                     max_lines))
             .first;
  }
  int lines = 0;
  for (const std::string& piece : it->second) {
    TextRaw(font, size, x, y + lines * line, c, piece, 0, max_w);
    ++lines;
  }
  return lines;
}

std::vector<std::string> Canvas::WrapLines(Font font, float size, std::string_view text,
                                           float max_w, int max_lines) {
  std::vector<std::string> lines =
      layout::Wrap(int(font), i18n::Current(), size, text, max_w, max_lines);
  // The already-translated marker on every line (Text must not look them up).
  if (i18n::Current() != i18n::kEnglish) {
    for (std::string& l : lines) {
      if (l.compare(0, 3, i18n::kDone) != 0) l = std::string(i18n::kDone) + l;
    }
  }
  return lines;
}

float Canvas::Measure(Font font, float size, const std::string& utf8) {
  return MeasureRaw(font, size, i18n::Draw(utf8));
}

float Canvas::MeasureRaw(Font font, float size, std::string_view utf8) {
  return layout::Width(int(font), i18n::Current(), utf8) * size;
}

std::string Canvas::Fit(Font font, float size, const std::string& utf8,
                        float max_w) {
  return FitRaw(font, size, i18n::Draw(utf8), max_w);
}

std::string Canvas::FitRaw(Font font, float size, std::string_view utf8, float max_w) {
  if (max_w <= 0 || MeasureRaw(font, size, utf8) <= max_w) return std::string(utf8);
  std::string t = layout::Fit(int(font), i18n::Current(), size, utf8, max_w);
  // The already-translated marker stays (Text must not look this up).
  if (i18n::Current() != i18n::kEnglish && t.compare(0, 3, i18n::kDone) != 0) {
    t = std::string(i18n::kDone) + t;
  }
  return t;
}

float Canvas::Text(Font font, float size, float x, float y, Color col,
                   const std::string& utf8, float align, float max_w,
                   float softness) {
  return TextRaw(font, size, x, y, col, i18n::Draw(utf8), align, max_w, softness);
}

float Canvas::TextRaw(Font font, float size, float x, float y, Color col,
                      std::string_view utf8, float align, float max_w, float softness) {
  std::string fitted;
  if (max_w > 0 && MeasureRaw(font, size, utf8) > max_w) {
    fitted = FitRaw(font, size, utf8, max_w);
    utf8 = fitted;
  }
  // XPS360 lang: mirrored, the left / right arrows (a choice's "<  >")
  // point the other way, as the layout does.
  std::string flipped;
  if (mirror_ && utf8.find("\xE2") != std::string_view::npos) {
    static constexpr const char* kPairs[][2] = {{"\xE2\x97\x80", "\xE2\x96\xB6"},
                                                {"\xE2\x86\x90", "\xE2\x86\x92"},
                                                {"\xE2\x97\x82", "\xE2\x96\xB8"}};
    flipped = std::string(utf8);
    bool any = false;
    for (size_t i = 0; i + 3 <= flipped.size(); ++i) {
      for (const auto& p : kPairs) {
        for (int k = 0; k < 2; ++k) {
          if (flipped.compare(i, 3, p[k]) == 0) {
            flipped.replace(i, 3, p[1 - k]);
            i += 2;
            any = true;
            k = 2;
            break;
          }
        }
      }
    }
    if (any) utf8 = flipped;
  }
  const layout::Line& line = layout::Lay(int(font), i18n::Current(), utf8);
  const float width = line.width * size;
  // Glyph boxes in the transformed space: horizontal and vertical scale.
  const float pxx = size * xf_.sx * unit_, pxy = size * xf_.sy * unit_;
  // XPS360 lang: mirrored, the text hangs from the other side of x.
  const float a = mirror_ ? 1.0f - align : align;
  const float pen = X(x) - width * xf_.sx * unit_ * a;
  const float base = Y(y);
  const uint32_t c = col.Packed(opacity_ * fade_);
  const uint32_t cs[4] = {c, c, c, c};
  const float pmin = std::min(pxx, pxy);
  for (const layout::Placed& g : line.glyphs) {
    if (!g.q.box) continue;
    const float p[4] = {g.q.range_em * pmin, softness, 0, 0};
    const float gx = pen + (g.x + g.dx) * pxx;
    const float x0 = gx + g.q.pl * pxx, x1 = gx + g.q.pr * pxx;
    const float y0 = base + (g.q.pt + g.dy) * pxy, y1 = base + (g.q.pb + g.dy) * pxy;
    Quad(g.q.tex, kMsdf, x0, y0, x1, y1, (x0 + x1) * 0.5f, (y0 + y1) * 0.5f, cs, p,
         g.q.u0, g.q.v0, g.q.u1, g.q.v1);
  }
  return width;
}

}  // namespace xps360::xui