/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 glyph cache (lang): the characters XPS360 UI Sans (the baked MSDF  *
 * atlas, texture 0) does not have - Chinese, Japanese, Korean, Thai,         *
 * Arabic, Vietnamese, ... - drawn from fonts at run time:                     *
 *  - the PS5's own system fonts, read from /preinst/common/font/ when first  *
 *    needed (nothing of them ships with the app);                             *
 *  - Arabic: Cairo (SIL OFL 1.1), compiled in (assets/cairo_font.h).          *
 * Each glyph is rasterised once (stb_truetype, 4x supersampled, exact        *
 * Euclidean distance transform) into a single-channel signed distance field  *
 * in one 4096x2048 atlas, drawn by the same shader path as the MSDF text     *
 * (renderer.cc samples it with an RRRR swizzle). Renderers copy the rows     *
 * that changed since they last looked (Changes / CopyRows).                   *
 * Thread safe (one lock); no Vulkan, no xenia - the PC checker builds it.    *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_GLYPH_CACHE_H_
#define XENIA_APP_PS5_XUI360_GLYPH_CACHE_H_

#include <cstdint>
#include <string>

namespace xps360::xui::glyphs {

// One drawable glyph: metrics in em (y down, from the pen on the baseline),
// uv in its texture, the distance range in em (the shader's px range =
// range_em * pixels per em).
struct Quad {
  float adv = 0, pl = 0, pt = 0, pr = 0, pb = 0;
  float u0 = 0, v0 = 0, u1 = 0, v1 = 0;
  float range_em = 0;
  uint32_t tex = 0;
  bool box = false;  // has something to draw
};

// The renderer's texture id for this atlas (renderer.cc reserves it).
inline constexpr uint32_t kAtlasTexture = 2;
inline constexpr int kAtlasWidth = 4096;
inline constexpr int kAtlasHeight = 2048;

// The font families (the system font files, Cairo).
enum Family : int {
  kSst = 0,      // SST: Latin, Greek, Cyrillic (PS5 UI font)
  kSstViet,      // SST Vietnamese
  kJapanese,     // SIE RodinCattleya Pr5N (PS5 Japanese UI font)
  kChinese,      // DF Hei W5 (simplified + traditional)
  kKorean,       // SCE-PS4 Yoon gd
  kThai,         // SST Thai
  kArabic,       // Cairo (compiled in)
  kSstArabic,    // SST Arabic (Arabic-script letters Cairo lacks)
  kFamilyCount
};
const char* FamilyName(int family);

// The glyph of |cp| for weight 0-2 (Light / Semilight / Semibold) from the
// first family of |lang|'s order (i18n::Lang) that has it, rasterised on
// first use. False = no font has it (logged once).
bool Find(int lang, int weight, uint32_t cp, Quad* out);
// The same from one family only (Vietnamese Latin, the checker).
bool FindIn(int family, int weight, uint32_t cp, Quad* out);
// Whether a family's font file could be read (it is opened if needed).
bool FamilyAvailable(int family);
// Which family |lang| would draw |cp| with (-1 none); no rasterising.
int FamilyFor(int lang, int weight, uint32_t cp);

// The font file of a family / weight (opened if needed; kept for the
// process): for the old ImGui launcher's merged fonts.
bool FontData(int family, int weight, const uint8_t** data, size_t* size);

// Atlas sync for renderers: whether anything changed after |since|; then
// the band of rows [*y0, *y1) to copy and the version to remember.
bool Changes(uint64_t since, int* y0, int* y1, uint64_t* now);
// Copies rows [y0, y1) of the atlas (kAtlasWidth bytes a row) to |dst|.
void CopyRows(int y0, int y1, uint8_t* dst);
uint64_t Version();
// Bumped when the atlas starts again (full): quads from before are stale.
uint32_t Epoch();
int GlyphCount();

// Where the system fonts are read from (PC checker; default
// /preinst/common/font/).
void SetFontDir(const std::string& dir);

}  // namespace xps360::xui::glyphs

#endif  // XENIA_APP_PS5_XUI360_GLYPH_CACHE_H_
