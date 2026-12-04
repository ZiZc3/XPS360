/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 canvas (ui1): the draw API screens use. Coordinates are in a        *
 * 1280x720 reference space (the unit the dashboard was measured in,          *
 * UI-REFERENCE.md), scaled to the render target. Immediate mode: a screen    *
 * rebuilds its DrawList every frame. Text = "XPS360 UI Sans" (MSDF, based on *
 * Selawik, OFL) in three weights.                                             *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_CANVAS_H_
#define XENIA_APP_PS5_XUI360_CANVAS_H_

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "xenia/app_ps5/xui360/renderer.h"

namespace xps360::xui {

struct Color {
  uint8_t r = 0, g = 0, b = 0, a = 255;
  static constexpr Color Hex(uint32_t rgb, float alpha = 1.0f) {
    return Color{uint8_t(rgb >> 16), uint8_t(rgb >> 8), uint8_t(rgb),
                 uint8_t(alpha <= 0 ? 0 : alpha >= 1 ? 255 : alpha * 255.0f + 0.5f)};
  }
  Color WithAlpha(float alpha) const;
  uint32_t Packed(float opacity) const;
};

enum class Font : uint8_t { kLight = 0, kSemilight = 1, kSemibold = 2 };

// The face-button glyphs (drawn like XPSemu's dashboard: a thin ring with
// the PlayStation symbol inside).
enum class Glyph : uint8_t { kCross, kCircle, kTriangle, kSquare };

class Canvas {
 public:
  Canvas(DrawList& list, float target_height);
  float unit() const { return unit_; }  // render pixels per reference unit
  // XPS360 lang: right-to-left layout (Arabic): every x is mirrored around
  // the middle of the 1280-unit reference width and text aligns from the
  // other side; pictures, icons and glyphs keep their own direction. On by
  // default in Arabic (i18n::Rtl()); the performance overlay and the
  // on-screen keyboard turn it off.
  void SetMirror(bool m) { mirror_ = m; }
  // The reference width mirrored around (1280 at 16:9; the Guide's own).
  void SetMirrorWidth(float w) { ref_w_ = w; }
  // XPS360 lang: rasterises the app language's glyphs on a thread of its
  // own (the first canvas of a process does it; a language change again).
  static void Prewarm();
  bool mirror() const { return mirror_; }
  void SetOpacity(float o) { opacity_ = o; }
  float opacity() const { return opacity_; }
  // XPS360 bg: a factor on everything drawn (opacity() stays the page's own
  // value): a page under a newer one with the same backdrop fades out by it.
  void SetFade(float f) { fade_ = f; }
  float fade() const { return fade_; }
  // ui2: an axis-aligned transform of the reference space (x' = x * sx +
  // tx), used for focus growth, slides and the turnstile swing of a tile.
  struct Xform {
    float sx = 1, sy = 1, tx = 0, ty = 0;
  };
  void SetTransform(const Xform& x) { xf_ = x; }
  void ResetTransform() { xf_ = Xform(); }
  // A transform that maps the rect (x, y, w, h) onto (nx, ny, nw, nh).
  static Xform MapRect(float x, float y, float w, float h, float nx, float ny,
                       float nw, float nh);

  // Filled round rect; |corners| = top-left, top-right, bottom-right,
  // bottom-left (a gradient), or one colour.
  void Rect(float x, float y, float w, float h, Color c, float radius = 0);
  void Rect(float x, float y, float w, float h, const Color corners[4],
            float radius = 0);
  // Vertical gradient through |n| stops (y in reference units, ascending).
  void VerticalGradient(float x, float y, float w, float h, const float* stop_y,
                        const Color* stop_c, int n);
  // A soft drop shadow of a round rect (sigma in reference units).
  void Shadow(float x, float y, float w, float h, float radius, float sigma,
              Color c);
  void Image(TextureId tex, float x, float y, float w, float h,
             float radius = 0, Color tint = Color::Hex(0xFFFFFF));
  // ui3: an image with its own uv rectangle and a colour per corner
  // (TL, TR, BR, BL; e.g. a reflection: v flipped, alpha fading out).
  void ImageUV(TextureId tex, float x, float y, float w, float h, float u0,
               float v0, float u1, float v1, const Color corners[4]);
  // ui3: any four points (TL, TR, BR, BL order), filled, colour per corner
  // (no anti-aliased edge: for big background shapes).
  void Poly4(const float xy[8], const Color corners[4]);
  // ui7: a texture on any four points (TL, TR, BR, BL), uv per corner (two
  // affine triangles: callers slice big perspective shapes into strips).
  void ImageQuad(TextureId tex, const float xy[8], const float uv[8],
                 const Color corners[4]);
  void Ring(float cx, float cy, float r, float thickness, Color c);
  void Disc(float cx, float cy, float r, Color c);
  void Line(float x0, float y0, float x1, float y1, float thickness, Color c);
  void Stroke(float x, float y, float w, float h, float radius,
              float thickness, Color c);
  void DrawGlyph(Glyph g, float cx, float cy, float r, Color c);
  // ui3: one icon of the atlas (icons_atlas.h), centred, |size| square.
  void Icon(int icon, float cx, float cy, float size, Color c);
  // ui4: a texture blurred (3x3 tent of texels, kBlur) - the frosted
  // backdrop. |tex_w|, |tex_h| = the texture's size in texels.
  void Blurred(TextureId tex, float x, float y, float w, float h, int tex_w,
               int tex_h, Color tint = Color::Hex(0xFFFFFF));
  // ui4: text turned 90 degrees counter-clockwise (reads bottom to top, the
  // Guide's side tabs). (x, y) = the start of the baseline.
  void TextUp(Font font, float size, float x, float y, Color c,
              const std::string& utf8);
  // ui7: text turned 90 degrees clockwise (reads top to bottom, the Blades
  // tabs). (x, y) = the start of the baseline; the letters' tops face right.
  void TextDown(Font font, float size, float x, float y, Color c,
                const std::string& utf8);

  // Text at |x| (align 0 left, 0.5 centre, 1 right), baseline |y|, size in
  // reference px (em). max_w > 0 cuts with an ellipsis. softness > 1 blurs
  // (soft text shadows). Returns the width drawn.
  float Text(Font font, float size, float x, float y, Color c,
             const std::string& utf8, float align = 0, float max_w = 0,
             float softness = 1.0f);
  static float Measure(Font font, float size, const std::string& utf8);
  // ui3: word-wrapped text from baseline |y|, |line| apart, at most
  // |max_lines| (the last one cut with an ellipsis). Returns lines drawn.
  int TextWrapped(Font font, float size, float x, float y, float line,
                  float max_w, int max_lines, Color c, const std::string& utf8);
  static std::string Fit(Font font, float size, const std::string& utf8,
                         float max_w);
  // XPS360 lang: Text / TextWrapped / Measure / Fit look the whole string up
  // in the app language's table (i18n::Draw); these draw it as given.
  float TextRaw(Font font, float size, float x, float y, Color c,
                std::string_view utf8, float align = 0, float max_w = 0,
                float softness = 1.0f);
  static float MeasureRaw(Font font, float size, std::string_view utf8);
  static std::string FitRaw(Font font, float size, std::string_view utf8, float max_w);
  // The lines TextWrapped draws |text| (already in the app language) as.
  static std::vector<std::string> WrapLines(Font font, float size, std::string_view text,
                                            float max_w, int max_lines);

 private:
  void Quad(TextureId tex, Kind kind, float x0, float y0, float x1, float y1,
            float cx, float cy, const uint32_t colors[4], const float p[4],
            float u0 = 0, float v0 = 0, float u1 = 0, float v1 = 0);

  void QuadUV4(TextureId tex, Kind kind, float x0, float y0, float x1,
               float y1, const float uv[8], uint32_t color, const float p[4]);
  float X(float x) const {
    const float r = x * xf_.sx + xf_.tx;
    return (mirror_ ? ref_w_ - r : r) * unit_;
  }
  // XPS360 lang: corners (TL, TR, BR, BL) of a mirrored shape.
  void Corners(const Color in[4], uint32_t out[4]) const;
  void GlyphRun(Font font, float px_x, float px_y, float base_x, float base_y,
                uint32_t color, float softness, std::string_view utf8);
  float Y(float y) const { return (y * xf_.sy + xf_.ty) * unit_; }
  float L(float l) const { return l * std::min(xf_.sx, xf_.sy) * unit_; }

  DrawList& list_;
  float unit_;
  float opacity_ = 1.0f;
  float fade_ = 1.0f;  // XPS360 bg
  Xform xf_;
  bool mirror_ = false;  // XPS360 lang
  float ref_w_ = 1280.0f;
};

}  // namespace xps360::xui

#endif  // XENIA_APP_PS5_XUI360_CANVAS_H_
