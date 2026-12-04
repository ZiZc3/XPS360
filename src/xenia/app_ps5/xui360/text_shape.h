/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 text shaping (lang): the steps between a UTF-8 string and the       *
 * glyphs the canvas draws, for the scripts that need more than one glyph a   *
 * character, left to right:                                                   *
 *  - Arabic: contextual letter forms (isolated / initial / medial / final,   *
 *    Unicode Arabic Presentation Forms-B) and the lam-alef ligatures.        *
 *  - Bidi: the Unicode Bidirectional Algorithm (UAX #9) for one paragraph   *
 *    without explicit embeddings (W1-W7, N0-N2, I1-I2, L1, L2, L4):          *
 *    logical order -> visual order, brackets mirrored in right-to-left runs.*
 *  - Thai: marks above / below stay zero-width on the previous letter; a    *
 *    tone mark over an upper vowel (or before SARA AM) is raised.           *
 * No other dependency, so the PC checker (tools/ui/lang) builds and tests    *
 * exactly this code.                                                          *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_TEXT_SHAPE_H_
#define XENIA_APP_PS5_XUI360_TEXT_SHAPE_H_

#include <cstdint>
#include <string>
#include <vector>

namespace xps360::xui::shape {

// UTF-8 -> code points (bad bytes -> U+FFFD; a lone Latin-1 lead byte shows
// as itself, as the canvas always did).
void Decode(const std::string& utf8, std::vector<uint32_t>& out);
std::string Encode(const std::vector<uint32_t>& cps);

// Right-to-left letters (Hebrew, Arabic and their presentation forms).
bool IsRtl(uint32_t cp);
// Arabic script (0600-06FF, 0750-077F, 08A0-08FF, FB50-FDFF, FE70-FEFF): drawn
// with the Arabic fonts whatever the app language.
bool IsArabicScript(uint32_t cp);
bool HasRtl(const std::vector<uint32_t>& cps);
bool IsThai(uint32_t cp);
// A Thai mark drawn on the letter before it (zero advance).
bool IsThaiMark(uint32_t cp);

// Arabic contextual forms + lam-alef, in place (logical order kept). An
// isolated form stays the base letter (U+06xx): fonts map it there.
void ShapeArabic(std::vector<uint32_t>& cps);

// The bidi algorithm: |cps| (logical) -> visual order, in place. |rtl_base|
// = the paragraph is right-to-left. |levels| (optional) gets each visual
// character's embedding level.
void BidiReorder(std::vector<uint32_t>& cps, bool rtl_base,
                 std::vector<uint8_t>* levels = nullptr, bool mirror = true);

// Everything for one line of UI text: shaping, then bidi with a
// right-to-left paragraph when the text has any right-to-left letter.
// Text without right-to-left letters comes back unchanged.
// "100 %" -> "100%" (Arabic UIs; Visual does it for right-to-left text).
void JoinPercent(std::vector<uint32_t>& cps);
void Visual(std::vector<uint32_t>& cps);
// The same with the paragraph direction given (false: left to right, the
// direction of a left-to-right app language; the Arabic runs still read right
// to left inside it).
void Visual(std::vector<uint32_t>& cps, bool rtl_base);

// Thai: where the mark at |i| (logical order) moves from the font's own
// place, in em (dx right, dy up); 0, 0 for anything else. A tone mark over
// an upper vowel or before SARA AM goes up; marks over the tall letters
// (PO PLA, FO FA, FO FAN) go left of the ascender.
void ThaiMarkOffset(const std::vector<uint32_t>& cps, size_t i, float* dx,
                    float* dy);

}  // namespace xps360::xui::shape

#endif  // XENIA_APP_PS5_XUI360_TEXT_SHAPE_H_
