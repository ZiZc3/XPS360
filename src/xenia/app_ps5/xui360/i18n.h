/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 app languages (lang): the language the app's own screens are in     *
 * (ps5_ui_language; 0 = Auto = the PS5's language). Not the games' language  *
 * (ps5_language, metro_lang.inc).                                             *
 *  - Tables: one file per language in xui360/lang/<code>.json (English text  *
 *    -> translation), compiled in as assets/lang_tables.h (tools/ui/         *
 *    embed_lang.py). A line a language lacks shows in English.               *
 *  - Plain text is translated where it is drawn (Canvas::Text / Measure /    *
 *    TextWrapped look the whole string up), so the screens' own data and     *
 *    comparisons stay English. Text built at run time goes through TF():      *
 *    the English pattern is translated, then formatted (translations use     *
 *    positional {0} {1} ... so the order can change).                         *
 *  - Arabic is right to left: Rtl() mirrors the dashboard / Guide layout     *
 *    (canvas.h) and swaps Left / Right on the pad.                            *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_I18N_H_
#define XENIA_APP_PS5_XUI360_I18N_H_

#include <cstdint>
#include <string>
#include <string_view>

#include "third_party/fmt/include/fmt/format.h"

namespace xps360::xui::i18n {

// The languages, in the order of the setting (ps5_ui_language: 0 = Auto,
// then these + 1).
enum Lang : int {
  kEnglish = 0,
  kChineseSimplified,
  kChineseTraditional,
  kJapanese,
  kKorean,
  kFrench,
  kGerman,
  kSpanish,
  kItalian,
  kPortugueseBrazil,
  kRussian,
  kPolish,
  kDutch,
  kTurkish,
  kThai,
  kVietnamese,
  kArabic,
  kLangCount
};

struct LangInfo {
  const char* code;     // "zh-Hans", the table's file name
  const char* own;      // its own name ("简体中文")
  const char* english;  // "Chinese (Simplified)"
};
const LangInfo& Info(int lang);

// The language in use (ps5_ui_language, Auto resolved). Cheap.
int Current();
// The PS5's own language as one of ours (English when we have none).
int SystemLang();
// Right to left (Arabic).
bool Rtl();
// Bumped whenever the language changes (caches key on it).
uint32_t Generation();
// Applies ps5_ui_language now (the setting row calls it after a change).
void Refresh();

// The translation of English |en| (static storage), else |en|.
const char* T(const char* en);
std::string T(const std::string& en);
// Draw time: the translation of a whole drawn string, else the string
// itself (|scratch| holds a copy when needed). Logs strings that have no
// line in the current language once (a console run finds leftovers).
std::string_view Draw(std::string_view s);

// Text made from an English pattern: the pattern is translated, then
// formatted. A broken translation falls back to the English pattern.
std::string FormatPattern(const char* en, fmt::format_args args);
template <typename... Args>
std::string TF(const char* en, const Args&... args) {
  return FormatPattern(en, fmt::make_format_args(args...));
}

// Text for outside the canvas (PS5 notifications, the ImGui launcher): the
// line in the app language (as Draw), without the invisible markers.
std::string Plain(std::string_view s);

// Every line of the current language (the glyph cache warms up with it).
void ForEachCurrentLine(void (*fn)(const char* utf8, void* user), void* user);
// Number of lines translated in |lang| / in all (for logs / About).
int LinesTranslated(int lang);
int LineCount();

// The marker TF output starts with (U+2060 WORD JOINER, drawn as nothing):
// tells Draw() the text is already in the current language.
inline constexpr char kDone[] = "\xE2\x81\xA0";

}  // namespace xps360::xui::i18n

#endif  // XENIA_APP_PS5_XUI360_I18N_H_
