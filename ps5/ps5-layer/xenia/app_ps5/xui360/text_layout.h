/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 text layout (lang): one line of UTF-8 -> positioned glyphs, in em. *
 * XPS360 UI Sans (the MSDF atlas) first, as always; what it lacks comes from *
 * the glyph cache (system fonts / Cairo) in the language's font order.       *
 * Right-to-left text is shaped and put in visual order (text_shape.h); Thai *
 * marks get their lift. Vietnamese (the language, or a string with letters  *
 * UI Sans lacks such as U+01A1) draws its Latin letters all in SST           *
 * Vietnamese, so a word never mixes two fonts. The canvas and the PC        *
 * checker both use this.                                                      *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_TEXT_LAYOUT_H_
#define XENIA_APP_PS5_XUI360_TEXT_LAYOUT_H_

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "xenia/app_ps5/xui360/glyph_cache.h"

namespace xps360::xui::layout {

struct Placed {
  glyphs::Quad q;
  float x = 0;   // pen position (em) from the start of the line
  float dx = 0;  // extra offset (em; Thai marks)
  float dy = 0;  // (em, y down)
};

struct Line {
  std::vector<Placed> glyphs;
  float width = 0;  // advance of the whole line (em)
};

// |weight| 0-2 (Font), |lang| = i18n::Lang. Cached per thread (the same
// strings are drawn every frame): the reference stays valid until this
// thread's next Lay / Width.
const Line& Lay(int weight, int lang, std::string_view utf8);
// Just the width (em).
float Width(int weight, int lang, std::string_view utf8);

// The text cut with an ellipsis to |max_w| (reference units at |size|);
// unchanged when it fits.
std::string Fit(int weight, int lang, float size, std::string_view utf8, float max_w);
// Word wrap (Canvas::TextWrapped): at most |max_lines| lines of |max_w|,
// the last one cut with an ellipsis when text is left.
std::vector<std::string> Wrap(int weight, int lang, float size, std::string_view text,
                              float max_w, int max_lines);

// Line breaking: whether a line may break before code point |i| of |cps|
// (after a space, between CJK characters, at U+200B) - TextWrapped.
bool BreakBefore(const std::vector<uint32_t>& cps, size_t i);

}  // namespace xps360::xui::layout

#endif  // XENIA_APP_PS5_XUI360_TEXT_LAYOUT_H_
