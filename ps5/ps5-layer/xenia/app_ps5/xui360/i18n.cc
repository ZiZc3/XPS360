/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 app languages (lang). See i18n.h.                                    *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/i18n.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "xenia/app_ps5/xui360/assets/lang_tables.h"
#include "xenia/app_ps5/xui360/text_shape.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"

DEFINE_int32(ps5_ui_language, 0,
             "XPS360 lang: the language of the app's own screens (dashboard, "
             "Guide, launcher). 0 Auto (the PS5's language), 1 English, 2 "
             "Chinese (Simplified), 3 Chinese (Traditional), 4 Japanese, 5 "
             "Korean, 6 French, 7 German, 8 Spanish, 9 Italian, 10 Portuguese "
             "(Brazil), 11 Russian, 12 Polish, 13 Dutch, 14 Turkish, 15 Thai, "
             "16 Vietnamese, 17 Arabic. Games keep their own (ps5_language).",
             "XPS360");

extern "C" int sceSystemServiceParamGetInt(int param_id, int* value);

namespace xps360::xui::i18n {

namespace {

constexpr LangInfo kLangs[kLangCount] = {
    {"en", "English", "English"},
    {"zh-Hans", "\xE7\xAE\x80\xE4\xBD\x93\xE4\xB8\xAD\xE6\x96\x87", "Chinese (Simplified)"},
    {"zh-Hant", "\xE7\xB9\x81\xE9\xAB\x94\xE4\xB8\xAD\xE6\x96\x87", "Chinese (Traditional)"},
    {"ja", "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E", "Japanese"},
    {"ko", "\xED\x95\x9C\xEA\xB5\xAD\xEC\x96\xB4", "Korean"},
    {"fr", "Fran\xC3\xA7" "ais", "French"},
    {"de", "Deutsch", "German"},
    {"es", "Espa\xC3\xB1ol", "Spanish"},
    {"it", "Italiano", "Italian"},
    {"pt-BR", "Portugu\xC3\xAAs (Brasil)", "Portuguese (Brazil)"},
    {"ru", "\xD0\xA0\xD1\x83\xD1\x81\xD1\x81\xD0\xBA\xD0\xB8\xD0\xB9", "Russian"},
    {"pl", "Polski", "Polish"},
    {"nl", "Nederlands", "Dutch"},
    {"tr", "T\xC3\xBCrk\xC3\xA7" "e", "Turkish"},
    {"th", "\xE0\xB9\x84\xE0\xB8\x97\xE0\xB8\xA2", "Thai"},
    {"vi", "Ti\xE1\xBA\xBFng Vi\xE1\xBB\x87t", "Vietnamese"},
    {"ar", "\xD8\xA7\xD9\x84\xD8\xB9\xD8\xB1\xD8\xA8\xD9\x8A\xD8\xA9", "Arabic"},
};
static_assert(data::kLangCount == kLangCount, "lang_tables.h out of date");

std::atomic<int> g_current{-1};
std::atomic<uint32_t> g_generation{1};

int Resolve() {
  const int v = cvars::ps5_ui_language;
  if (v >= 1 && v <= kLangCount) return v - 1;
  return SystemLang();
}

// English text -> line index (the English column of the tables).
const std::unordered_map<std::string_view, uint32_t>& Index() {
  static const auto* index = [] {
    auto* m = new std::unordered_map<std::string_view, uint32_t>();
    m->reserve(data::kLineCount * 2);
    for (uint32_t i = 0; i < uint32_t(data::kLineCount); ++i) {
      m->emplace(std::string_view(data::kTables[0][i]), i);
    }
    return m;
  }();
  return *index;
}

const char* Lookup(int lang, std::string_view en) {
  if (lang <= kEnglish || lang >= kLangCount) return nullptr;
  const auto& index = Index();
  const auto it = index.find(en);
  if (it == index.end()) return nullptr;
  const char* t = data::kTables[lang][it->second];
  return (t && *t) ? t : nullptr;
}

// Worth telling about: has letters, is not only digits / symbols.
bool LooksLikeText(std::string_view s) {
  int letters = 0;
  for (unsigned char c : s) {
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
      if (++letters >= 2) return true;
    }
  }
  return false;
}

void TellUntranslated(std::string_view s) {
  static std::mutex m;
  static std::unordered_set<std::string> told;
  std::lock_guard<std::mutex> lock(m);
  if (told.size() >= 1500) return;
  if (told.insert(std::string(s)).second) {
    XELOGI("XPS360 lang: no {} line for \"{}\"", kLangs[Current()].code, s);
  }
}

// Right to left: each value filled into a pattern that has no right-to-left
// letter (a path, a name, a number) is kept together left to right between
// two LRMs (U+200E), so "/data/..." or "(Halo 3)" do not come apart around
// the Arabic words. The fields are marked (\x01 {..} \x02) and formatted as
// usual, then each marked value is looked at.
std::string IsolateValues(const char* pattern, fmt::format_args args) {
  std::string p;
  for (const char* c = pattern; *c; ++c) {
    if ((c[0] == '{' && c[1] == '{') || (c[0] == '}' && c[1] == '}')) {
      p.append(c, 2);
      ++c;
      continue;
    }
    if (*c == '{') {
      const char* e = std::strchr(c, '}');
      if (!e) {
        p += c;
        break;
      }
      p += '\x01';
      p.append(c, size_t(e - c) + 1);
      p += '\x02';
      c = e;
      continue;
    }
    p += *c;
  }
  const std::string s = fmt::vformat(p, args);
  std::string out;
  out.reserve(s.size() + 16);
  std::vector<uint32_t> cps;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '\x02') continue;
    if (s[i] != '\x01') {
      out += s[i];
      continue;
    }
    const size_t e = s.find('\x02', i + 1);
    const std::string v = s.substr(i + 1, e == std::string::npos ? e : e - i - 1);
    shape::Decode(v, cps);
    if (v.empty() || shape::HasRtl(cps)) {
      out += v;
    } else {
      out += "\xE2\x80\x8E";
      out += v;
      out += "\xE2\x80\x8E";
    }
    if (e == std::string::npos) break;
    i = e;
  }
  return out;
}

}  // namespace

const LangInfo& Info(int lang) { return kLangs[std::clamp(lang, 0, kLangCount - 1)]; }

int SystemLang() {
  int v = -1;
  if (sceSystemServiceParamGetInt(1, &v) != 0) return kEnglish;
  switch (v) {
    case 0: return kJapanese;
    case 2: case 22: return kFrench;
    case 3: case 20: return kSpanish;
    case 4: return kGerman;
    case 5: return kItalian;
    case 6: return kDutch;
    case 7: case 17: return kPortugueseBrazil;
    case 8: return kRussian;
    case 9: return kKorean;
    case 10: return kChineseTraditional;
    case 11: return kChineseSimplified;
    case 16: return kPolish;
    case 19: return kTurkish;
    case 21: return kArabic;
    case 27: return kThai;
    case 28: return kVietnamese;
    default: return kEnglish;  // 1 / 18 English, and the ones we lack
  }
}

int Current() {
  int c = g_current.load(std::memory_order_relaxed);
  if (c < 0) {
    c = Resolve();
    g_current.store(c, std::memory_order_relaxed);
    XELOGI("XPS360 lang: app language {} ({}), ps5_ui_language {}, {} of {} lines",
           kLangs[c].code, kLangs[c].english, int(cvars::ps5_ui_language),
           LinesTranslated(c), LineCount());
  }
  return c;
}

bool Rtl() { return Current() == kArabic; }

uint32_t Generation() {
  Current();
  return g_generation.load(std::memory_order_relaxed);
}

void Refresh() {
  const int c = Resolve();
  if (g_current.exchange(c) != c) {
    g_generation.fetch_add(1);
    XELOGI("XPS360 lang: app language now {} ({}), {} of {} lines", kLangs[c].code,
           kLangs[c].english, LinesTranslated(c), LineCount());
  }
}

const char* T(const char* en) {
  if (!en) return en;
  const char* t = Lookup(Current(), en);
  return t ? t : en;
}

std::string T(const std::string& en) {
  const char* t = Lookup(Current(), en);
  return t ? std::string(t) : en;
}

std::string_view Draw(std::string_view s) {
  const int lang = Current();
  if (lang == kEnglish || s.empty()) return s;
  // Made by TF (U+2060) or another pattern (U+2061 / U+2062 in front).
  if (s.size() >= 3 && uint8_t(s[0]) == 0xE2 && uint8_t(s[1]) == 0x81 &&
      uint8_t(s[2]) >= 0xA0 && uint8_t(s[2]) <= 0xA2) {
    return s;
  }
  if (const char* t = Lookup(lang, s)) return t;
  // A chosen item's "• " in front of a line (pop-up menus, pickers).
  static constexpr std::string_view kBullet = "\xE2\x80\xA2 ";
  if (s.size() > kBullet.size() && s.compare(0, kBullet.size(), kBullet) == 0) {
    if (const char* t = Lookup(lang, s.substr(kBullet.size()))) {
      thread_local std::unordered_map<std::string, std::string> made;
      if (made.size() > 256) made.clear();
      std::string& m = made[std::string(s)];
      if (m.empty()) m = std::string(kBullet) + t;
      return m;
    }
  }
  if (LooksLikeText(s)) TellUntranslated(s);
  return s;
}

std::string FormatPattern(const char* en, fmt::format_args args) {
  const int lang = Current();
  const char* t = lang == kEnglish ? nullptr : Lookup(lang, en);
  if (t) {
    try {
      if (lang == kArabic) return std::string(kDone) + IsolateValues(t, args);
      return std::string(kDone) + fmt::vformat(t, args);
    } catch (const std::exception& e) {
      static std::atomic<int> told{0};
      if (told.fetch_add(1) < 50) {
        XELOGW("XPS360 lang: bad {} pattern for \"{}\" ({})", kLangs[lang].code, en,
               e.what());
      }
    }
  }
  try {
    return fmt::vformat(en, args);
  } catch (const std::exception&) {
    return en;
  }
}

std::string Plain(std::string_view s) {
  const std::string_view d = Draw(s);
  std::string out;
  out.reserve(d.size());
  for (size_t i = 0; i < d.size(); ++i) {
    if (i + 2 < d.size() && uint8_t(d[i]) == 0xE2 && uint8_t(d[i + 1]) == 0x81 &&
        uint8_t(d[i + 2]) >= 0xA0 && uint8_t(d[i + 2]) <= 0xA2) {
      i += 2;
      continue;
    }
    out += d[i];
  }
  return out;
}

void ForEachCurrentLine(void (*fn)(const char* utf8, void* user), void* user) {
  const int lang = Current();
  for (int i = 0; i < data::kLineCount; ++i) {
    const char* t = lang == kEnglish ? nullptr : data::kTables[lang][i];
    fn(t && *t ? t : data::kTables[0][i], user);
  }
}

int LinesTranslated(int lang) {
  if (lang <= kEnglish || lang >= kLangCount) return data::kLineCount;
  int n = 0;
  for (int i = 0; i < data::kLineCount; ++i) {
    const char* t = data::kTables[lang][i];
    if (t && *t) ++n;
  }
  return n;
}

int LineCount() { return data::kLineCount; }

}  // namespace xps360::xui::i18n
