/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 text shaping (lang). See text_shape.h. Own code; the character     *
 * data (joining types, presentation forms, bidi classes, brackets) is from  *
 * the Unicode Character Database.                                            *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/text_shape.h"

#include <algorithm>

namespace xps360::xui::shape {

namespace {

// ------------------------------------------------------------ Arabic
// Presentation Forms-B of the letters U+0621..U+064A: isolated, final,
// initial, medial (0 = none). Dual-joining letters have all four.
struct ArabicForms {
  uint16_t iso, fin, ini, med;
};
constexpr ArabicForms kForms[] = {
    {0xFE80, 0, 0, 0},                     // 0621 HAMZA
    {0xFE81, 0xFE82, 0, 0},                // 0622 ALEF WITH MADDA ABOVE
    {0xFE83, 0xFE84, 0, 0},                // 0623 ALEF WITH HAMZA ABOVE
    {0xFE85, 0xFE86, 0, 0},                // 0624 WAW WITH HAMZA ABOVE
    {0xFE87, 0xFE88, 0, 0},                // 0625 ALEF WITH HAMZA BELOW
    {0xFE89, 0xFE8A, 0xFE8B, 0xFE8C},      // 0626 YEH WITH HAMZA ABOVE
    {0xFE8D, 0xFE8E, 0, 0},                // 0627 ALEF
    {0xFE8F, 0xFE90, 0xFE91, 0xFE92},      // 0628 BEH
    {0xFE93, 0xFE94, 0, 0},                // 0629 TEH MARBUTA
    {0xFE95, 0xFE96, 0xFE97, 0xFE98},      // 062A TEH
    {0xFE99, 0xFE9A, 0xFE9B, 0xFE9C},      // 062B THEH
    {0xFE9D, 0xFE9E, 0xFE9F, 0xFEA0},      // 062C JEEM
    {0xFEA1, 0xFEA2, 0xFEA3, 0xFEA4},      // 062D HAH
    {0xFEA5, 0xFEA6, 0xFEA7, 0xFEA8},      // 062E KHAH
    {0xFEA9, 0xFEAA, 0, 0},                // 062F DAL
    {0xFEAB, 0xFEAC, 0, 0},                // 0630 THAL
    {0xFEAD, 0xFEAE, 0, 0},                // 0631 REH
    {0xFEAF, 0xFEB0, 0, 0},                // 0632 ZAIN
    {0xFEB1, 0xFEB2, 0xFEB3, 0xFEB4},      // 0633 SEEN
    {0xFEB5, 0xFEB6, 0xFEB7, 0xFEB8},      // 0634 SHEEN
    {0xFEB9, 0xFEBA, 0xFEBB, 0xFEBC},      // 0635 SAD
    {0xFEBD, 0xFEBE, 0xFEBF, 0xFEC0},      // 0636 DAD
    {0xFEC1, 0xFEC2, 0xFEC3, 0xFEC4},      // 0637 TAH
    {0xFEC5, 0xFEC6, 0xFEC7, 0xFEC8},      // 0638 ZAH
    {0xFEC9, 0xFECA, 0xFECB, 0xFECC},      // 0639 AIN
    {0xFECD, 0xFECE, 0xFECF, 0xFED0},      // 063A GHAIN
    {0, 0, 0, 0},                          // 063B
    {0, 0, 0, 0},                          // 063C
    {0, 0, 0, 0},                          // 063D
    {0, 0, 0, 0},                          // 063E
    {0, 0, 0, 0},                          // 063F
    {0, 0, 0, 0},                          // 0640 TATWEEL (join causing)
    {0xFED1, 0xFED2, 0xFED3, 0xFED4},      // 0641 FEH
    {0xFED5, 0xFED6, 0xFED7, 0xFED8},      // 0642 QAF
    {0xFED9, 0xFEDA, 0xFEDB, 0xFEDC},      // 0643 KAF
    {0xFEDD, 0xFEDE, 0xFEDF, 0xFEE0},      // 0644 LAM
    {0xFEE1, 0xFEE2, 0xFEE3, 0xFEE4},      // 0645 MEEM
    {0xFEE5, 0xFEE6, 0xFEE7, 0xFEE8},      // 0646 NOON
    {0xFEE9, 0xFEEA, 0xFEEB, 0xFEEC},      // 0647 HEH
    {0xFEED, 0xFEEE, 0, 0},                // 0648 WAW
    {0xFEEF, 0xFEF0, 0xFBE8, 0xFBE9},      // 0649 ALEF MAKSURA (dual)
    {0xFEF1, 0xFEF2, 0xFEF3, 0xFEF4},      // 064A YEH
};

// Joining type: U non-joining, R right, D dual, C join causing, T
// transparent (marks: skipped when looking for the neighbours).
enum Join : uint8_t { kU, kR, kD, kC, kT };

bool IsArabicMark(uint32_t c) {
  return (c >= 0x0610 && c <= 0x061A) || (c >= 0x064B && c <= 0x065F) ||
         c == 0x0670 || (c >= 0x06D6 && c <= 0x06DC) ||
         (c >= 0x06DF && c <= 0x06E4) || c == 0x06E7 || c == 0x06E8 ||
         (c >= 0x06EA && c <= 0x06ED);
}

Join JoinType(uint32_t c) {
  if (IsArabicMark(c)) return kT;
  if (c == 0x0640 || c == 0x200D) return kC;  // tatweel, ZWJ
  if (c >= 0x0621 && c <= 0x064A) {
    const ArabicForms& f = kForms[c - 0x0621];
    if (!f.iso) return kU;
    if (c == 0x0621) return kU;
    return f.ini ? kD : kR;
  }
  return kU;
}

bool IsAlefForLam(uint32_t c) {
  return c == 0x0622 || c == 0x0623 || c == 0x0625 || c == 0x0627;
}

uint32_t LamAlef(uint32_t alef, bool final_form) {
  uint32_t base = 0xFEFB;  // LAM WITH ALEF
  if (alef == 0x0622) base = 0xFEF5;
  if (alef == 0x0623) base = 0xFEF7;
  if (alef == 0x0625) base = 0xFEF9;
  return base + (final_form ? 1 : 0);
}

// ------------------------------------------------------------ bidi
enum BC : uint8_t { L, R, AL, EN, ES, ET, AN, CS, NSM, BN, B, S, WS, ON };

BC BidiClass(uint32_t c) {
  if (c < 0x80) {
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return L;
    if (c >= '0' && c <= '9') return EN;
    switch (c) {
      case '+': case '-': return ES;
      case '#': case '$': case '%': return ET;
      case ',': case '.': case '/': case ':': return CS;
      case ' ': case 0x0C: return WS;
      case 0x09: case 0x0B: case 0x1F: return S;
      case 0x0A: case 0x0D: case 0x1C: case 0x1D: case 0x1E: return B;
      default: break;
    }
    if (c < 0x20 || c == 0x7F) return BN;
    return ON;
  }
  if (c < 0x100) {
    if (c == 0x85) return B;
    if (c < 0xA0) return BN;
    if (c == 0xA0) return CS;
    if ((c >= 0xA2 && c <= 0xA5) || c == 0xB0 || c == 0xB1) return ET;
    if (c == 0xB2 || c == 0xB3 || c == 0xB9) return EN;
    if (c == 0xAD) return BN;
    if (c == 0xAA || c == 0xB5 || c == 0xBA) return L;
    if (c >= 0xC0 && c != 0xD7 && c != 0xF7) return L;
    return ON;
  }
  if (c < 0x0300) return L;
  if (c < 0x0370) return NSM;
  if (c < 0x0590) {
    if (c >= 0x0483 && c <= 0x0489) return NSM;
    if (c == 0x037E || c == 0x0384 || c == 0x0385 || c == 0x0387 || c == 0x0374 ||
        c == 0x0375) {
      return ON;
    }
    return L;
  }
  if (c < 0x0600) {
    if ((c >= 0x0591 && c <= 0x05BD) || c == 0x05BF || c == 0x05C1 || c == 0x05C2 ||
        c == 0x05C4 || c == 0x05C5 || c == 0x05C7) {
      return NSM;
    }
    return R;
  }
  if (c < 0x0700) {
    if (c <= 0x0605) return AN;
    if (c == 0x0606 || c == 0x0607 || c == 0x060E || c == 0x060F) return ON;
    if (c == 0x0609 || c == 0x060A || c == 0x066A) return ET;
    if (c == 0x060C) return CS;
    if (IsArabicMark(c)) return NSM;
    if ((c >= 0x0660 && c <= 0x0669) || c == 0x066B || c == 0x066C || c == 0x06DD) {
      return AN;
    }
    if (c == 0x06DE || c == 0x06E9) return ON;
    if (c >= 0x06F0 && c <= 0x06F9) return EN;
    return AL;
  }
  if (c < 0x0900) return AL;  // Syriac, Thaana, Arabic supplements (approx.)
  if (c >= 0x0E00 && c <= 0x0E7F) {
    if (c == 0x0E31 || (c >= 0x0E34 && c <= 0x0E3A) || (c >= 0x0E47 && c <= 0x0E4E)) {
      return NSM;
    }
    if (c == 0x0E3F) return ET;
    return L;
  }
  if (c >= 0x2000 && c <= 0x206F) {
    if (c <= 0x200A) return WS;
    if (c <= 0x200D) return BN;
    if (c == 0x200E) return L;
    if (c == 0x200F) return R;
    if (c <= 0x2027) return ON;
    if (c == 0x2028) return WS;
    if (c == 0x2029) return B;
    if (c <= 0x202E) return BN;
    if (c == 0x202F) return CS;
    if (c <= 0x2034) return ET;
    if (c == 0x2044) return CS;
    if (c == 0x205F) return WS;
    if (c >= 0x2060) return BN;
    return ON;
  }
  if (c >= 0x2070 && c <= 0x209F) {
    if (c == 0x2070 || (c >= 0x2074 && c <= 0x2079) || (c >= 0x2080 && c <= 0x2089)) {
      return EN;
    }
    if (c == 0x207A || c == 0x207B || c == 0x208A || c == 0x208B) return ES;
    return c >= 0x2090 ? L : ON;
  }
  if (c >= 0x20A0 && c <= 0x20CF) return ET;
  if (c >= 0x20D0 && c <= 0x20FF) return NSM;
  if (c >= 0x2100 && c <= 0x214F) {
    // Letterlike symbols: the letters are L, the rest ON.
    if (c == 0x2102 || c == 0x2107 || (c >= 0x210A && c <= 0x2113) || c == 0x2115 ||
        (c >= 0x2119 && c <= 0x211D) || c == 0x2124 || c == 0x2126 || c == 0x2128 ||
        (c >= 0x212A && c <= 0x212D) || (c >= 0x212F && c <= 0x2139) ||
        (c >= 0x213C && c <= 0x213F) || (c >= 0x2145 && c <= 0x2149) ||
        c == 0x214E) {
      return L;
    }
    return c == 0x212E ? ET : ON;
  }
  if (c >= 0x2150 && c <= 0x218F) return (c >= 0x2160 && c <= 0x2188) ? L : ON;
  if (c >= 0x2190 && c <= 0x2BFF) {
    if (c == 0x2212) return ES;
    if (c == 0x2213) return ET;
    return ON;
  }
  if (c >= 0x2E00 && c <= 0x2E7F) return ON;
  if (c == 0x3000) return WS;
  if (c >= 0x3001 && c <= 0x3004) return ON;
  if (c >= 0x3008 && c <= 0x3020) return ON;
  if (c == 0x3030 || (c >= 0x303D && c <= 0x303F)) return ON;
  if (c >= 0xFB1D && c <= 0xFB4F) return c == 0xFB1E ? NSM : R;
  if (c >= 0xFB50 && c <= 0xFDFF) return (c == 0xFD3E || c == 0xFD3F) ? ON : AL;
  if (c >= 0xFE00 && c <= 0xFE0F) return NSM;
  if (c >= 0xFE20 && c <= 0xFE2F) return NSM;
  if (c >= 0xFE50 && c <= 0xFE6F) {
    if (c == 0xFE50 || c == 0xFE52 || c == 0xFE55) return CS;
    if (c == 0xFE5F || c == 0xFE69 || c == 0xFE6A) return ET;
    if (c == 0xFE62 || c == 0xFE63) return ES;
    return ON;
  }
  if (c >= 0xFE70 && c <= 0xFEFE) return AL;
  if (c == 0xFEFF) return BN;
  if (c >= 0xFF01 && c <= 0xFF20) {
    if (c >= 0xFF10 && c <= 0xFF19) return EN;
    if (c >= 0xFF03 && c <= 0xFF05) return ET;
    if (c == 0xFF0B || c == 0xFF0D) return ES;
    if (c == 0xFF0C || c == 0xFF0E || c == 0xFF0F || c == 0xFF1A) return CS;
    return ON;
  }
  if ((c >= 0xFF3B && c <= 0xFF40) || (c >= 0xFF5B && c <= 0xFF65)) return ON;
  if (c >= 0xFFE0 && c <= 0xFFEF) {
    if (c == 0xFFE0 || c == 0xFFE1 || c == 0xFFE5 || c == 0xFFE6) return ET;
    return ON;
  }
  if (c >= 0xFFF9 && c <= 0xFFFD) return ON;
  if (c >= 0x1F000 && c <= 0x1FAFF) return ON;  // emoji, symbols
  if (c >= 0x10800 && c <= 0x10FFF) return R;
  if (c >= 0x1E800 && c <= 0x1EFFF) return R;
  return L;
}

// Paired brackets (BidiBrackets.txt, the ones UI text can have).
struct Bracket {
  uint32_t open, close;
};
constexpr Bracket kBrackets[] = {
    {'(', ')'},         {'[', ']'},         {'{', '}'},
    {0x2045, 0x2046},   {0x207D, 0x207E},   {0x208D, 0x208E},
    {0x2329, 0x232A},   {0x3008, 0x3009},   {0x300A, 0x300B},
    {0x300C, 0x300D},   {0x300E, 0x300F},   {0x3010, 0x3011},
    {0x3014, 0x3015},   {0x3016, 0x3017},   {0x3018, 0x3019},
    {0x301A, 0x301B},   {0xFF08, 0xFF09},   {0xFF3B, 0xFF3D},
    {0xFF5B, 0xFF5D},   {0xFF5F, 0xFF60},   {0xFF62, 0xFF63},
};

// Bidi_Mirrored pairs drawn swapped in right-to-left runs (L4).
constexpr Bracket kMirrors[] = {
    {'(', ')'},         {'[', ']'},         {'{', '}'},
    {'<', '>'},         {0xAB, 0xBB},       {0x2039, 0x203A},
    {0x2045, 0x2046},   {0x207D, 0x207E},   {0x208D, 0x208E},
    {0x2264, 0x2265},   {0x2329, 0x232A},   {0x3008, 0x3009},
    {0x300A, 0x300B},   {0x300C, 0x300D},   {0x300E, 0x300F},
    {0x3010, 0x3011},   {0x3014, 0x3015},   {0x3016, 0x3017},
    {0x3018, 0x3019},   {0x301A, 0x301B},   {0xFF08, 0xFF09},
    {0xFF1C, 0xFF1E},   {0xFF3B, 0xFF3D},   {0xFF5B, 0xFF5D},
    {0xFF5F, 0xFF60},   {0xFF62, 0xFF63},
};

uint32_t Mirror(uint32_t c) {
  for (const Bracket& m : kMirrors) {
    if (m.open == c) return m.close;
    if (m.close == c) return m.open;
  }
  return c;
}

// Strong direction for N0 / N1: 0 = L, 1 = R (EN and AN count as R), -1 =
// not strong.
int Strong(BC t) {
  if (t == L) return 0;
  if (t == R || t == AL || t == EN || t == AN) return 1;
  return -1;
}

bool IsNI(BC t) { return t == B || t == S || t == WS || t == ON || t == BN; }

}  // namespace

void Decode(const std::string& s, std::vector<uint32_t>& out) {
  out.clear();
  out.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    const uint8_t c = uint8_t(s[i++]);
    if (c < 0x80) {
      out.push_back(c);
      continue;
    }
    const int extra = c >= 0xF8 ? -1 : c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
    if (extra <= 0) {
      out.push_back(0xFFFD);
      continue;
    }
    uint32_t cp = c & (0x3F >> extra);
    int got = 0;
    while (got < extra && i < s.size() && (uint8_t(s[i]) & 0xC0) == 0x80) {
      cp = (cp << 6) | (uint8_t(s[i++]) & 0x3F);
      ++got;
    }
    if (got < extra) cp = got == 0 ? uint32_t(c) : 0xFFFD;
    out.push_back(cp);
  }
}

std::string Encode(const std::vector<uint32_t>& cps) {
  std::string s;
  s.reserve(cps.size());
  for (uint32_t c : cps) {
    if (c < 0x80) {
      s += char(c);
    } else if (c < 0x800) {
      s += char(0xC0 | (c >> 6));
      s += char(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
      s += char(0xE0 | (c >> 12));
      s += char(0x80 | ((c >> 6) & 0x3F));
      s += char(0x80 | (c & 0x3F));
    } else {
      s += char(0xF0 | (c >> 18));
      s += char(0x80 | ((c >> 12) & 0x3F));
      s += char(0x80 | ((c >> 6) & 0x3F));
      s += char(0x80 | (c & 0x3F));
    }
  }
  return s;
}

bool IsArabicScript(uint32_t c) {
  return (c >= 0x0600 && c <= 0x06FF) || (c >= 0x0750 && c <= 0x077F) ||
         (c >= 0x08A0 && c <= 0x08FF) || (c >= 0xFB50 && c <= 0xFDFF) ||
         (c >= 0xFE70 && c <= 0xFEFF && c != 0xFEFF);
}

bool IsRtl(uint32_t c) {
  const BC t = BidiClass(c);
  return t == R || t == AL;
}

bool HasRtl(const std::vector<uint32_t>& cps) {
  for (uint32_t c : cps) {
    if (c >= 0x0590 && IsRtl(c)) return true;
  }
  return false;
}

bool IsThai(uint32_t c) { return c >= 0x0E00 && c <= 0x0E7F; }

bool IsThaiMark(uint32_t c) {
  return c == 0x0E31 || (c >= 0x0E34 && c <= 0x0E3A) || (c >= 0x0E47 && c <= 0x0E4E);
}

void ShapeArabic(std::vector<uint32_t>& cps) {
  const size_t n = cps.size();
  bool any = false;
  for (uint32_t c : cps) {
    if (c >= 0x0621 && c <= 0x064A) {
      any = true;
      break;
    }
  }
  if (!any) return;
  std::vector<Join> type(n);
  for (size_t i = 0; i < n; ++i) type[i] = JoinType(cps[i]);
  auto prev_of = [&](size_t i) -> long {
    for (long j = long(i) - 1; j >= 0; --j) {
      if (type[size_t(j)] != kT) return j;
    }
    return -1;
  };
  auto next_of = [&](size_t i) -> long {
    for (size_t j = i + 1; j < n; ++j) {
      if (type[j] != kT) return long(j);
    }
    return -1;
  };
  std::vector<uint32_t> out;
  out.reserve(n);
  std::vector<bool> drop(n, false);
  for (size_t i = 0; i < n; ++i) {
    if (drop[i]) continue;
    const uint32_t c = cps[i];
    const Join t = type[i];
    if (t != kR && t != kD) {
      out.push_back(c);
      continue;
    }
    const long p = prev_of(i), nx = next_of(i);
    const bool prev_joins = p >= 0 && (type[size_t(p)] == kD || type[size_t(p)] == kC);
    const bool next_joins =
        nx >= 0 && (type[size_t(nx)] == kR || type[size_t(nx)] == kD || type[size_t(nx)] == kC);
    // Lam + alef: one ligature (right-joining), the alef dropped (marks
    // between them stay, after the ligature).
    if (c == 0x0644 && nx >= 0 && IsAlefForLam(cps[size_t(nx)])) {
      out.push_back(LamAlef(cps[size_t(nx)], prev_joins));
      drop[size_t(nx)] = true;
      continue;
    }
    const ArabicForms& f = kForms[c - 0x0621];
    uint32_t form = 0;
    if (t == kD) {
      if (prev_joins && next_joins) form = f.med;
      else if (prev_joins) form = f.fin;
      else if (next_joins) form = f.ini;
    } else if (prev_joins) {
      form = f.fin;
    }
    out.push_back(form ? form : c);  // isolated = the letter itself
  }
  cps.swap(out);
}

void BidiReorder(std::vector<uint32_t>& cps, bool rtl_base, std::vector<uint8_t>* levels_out,
                 bool mirror) {
  const size_t n = cps.size();
  if (!n) {
    if (levels_out) levels_out->clear();
    return;
  }
  const uint8_t para = rtl_base ? 1 : 0;
  const BC sos = rtl_base ? R : L;
  std::vector<BC> orig(n), t(n);
  for (size_t i = 0; i < n; ++i) orig[i] = t[i] = BidiClass(cps[i]);
  // X9 (approx.): BN takes the class of what is before it, like NSM.
  // W1: NSM -> the class before it (sos at the start).
  for (size_t i = 0; i < n; ++i) {
    if (t[i] == NSM || t[i] == BN) t[i] = i ? t[i - 1] : sos;
  }
  // W2: EN after AL (the last strong) -> AN.
  {
    BC last = sos;
    for (size_t i = 0; i < n; ++i) {
      if (t[i] == L || t[i] == R || t[i] == AL) last = t[i];
      else if (t[i] == EN && last == AL) t[i] = AN;
    }
  }
  // W3: AL -> R.
  for (size_t i = 0; i < n; ++i) {
    if (t[i] == AL) t[i] = R;
  }
  // W4: one ES between EN, one CS between EN or between AN.
  for (size_t i = 1; i + 1 < n; ++i) {
    if (t[i] == ES && t[i - 1] == EN && t[i + 1] == EN) t[i] = EN;
    else if (t[i] == CS && t[i - 1] == EN && t[i + 1] == EN) t[i] = EN;
    else if (t[i] == CS && t[i - 1] == AN && t[i + 1] == AN) t[i] = AN;
  }
  // W5: ET next to EN -> EN.
  for (size_t i = 0; i < n; ++i) {
    if (t[i] != ET) continue;
    size_t e = i;
    while (e < n && t[e] == ET) ++e;
    const bool en = (i > 0 && t[i - 1] == EN) || (e < n && t[e] == EN);
    if (en) {
      for (size_t k = i; k < e; ++k) t[k] = EN;
    }
    i = e - 1;
  }
  // W6: the remaining separators / terminators -> ON.
  for (size_t i = 0; i < n; ++i) {
    if (t[i] == ES || t[i] == ET || t[i] == CS) t[i] = ON;
  }
  // W7: EN after L (the last strong) -> L.
  {
    BC last = sos;
    for (size_t i = 0; i < n; ++i) {
      if (t[i] == L || t[i] == R) last = t[i];
      else if (t[i] == EN && last == L) t[i] = L;
    }
  }
  // N0: bracket pairs.
  {
    struct Pair {
      size_t open, close;
    };
    std::vector<Pair> pairs;
    struct Open {
      uint32_t close;
      size_t pos;
    };
    std::vector<Open> stack;
    for (size_t i = 0; i < n; ++i) {
      if (t[i] != ON) continue;
      const uint32_t c = cps[i];
      bool done = false;
      for (const Bracket& b : kBrackets) {
        if (c == b.open) {
          if (stack.size() >= 63) {
            done = true;
            break;
          }
          stack.push_back({b.close, i});
          done = true;
          break;
        }
        if (c == b.close) {
          for (size_t k = stack.size(); k-- > 0;) {
            if (stack[k].close == c) {
              pairs.push_back({stack[k].pos, i});
              stack.resize(k);
              break;
            }
          }
          done = true;
          break;
        }
      }
      if (done && stack.size() >= 63) break;
    }
    std::sort(pairs.begin(), pairs.end(),
              [](const Pair& a, const Pair& b) { return a.open < b.open; });
    const int e = para & 1;
    for (const Pair& pr : pairs) {
      bool found_e = false, found_o = false;
      for (size_t k = pr.open + 1; k < pr.close; ++k) {
        const int s = Strong(t[k]);
        if (s == e) found_e = true;
        else if (s >= 0) found_o = true;
      }
      int dir = -1;
      if (found_e) {
        dir = e;
      } else if (found_o) {
        int ctx = e;  // sos
        for (size_t k = pr.open; k-- > 0;) {
          const int s = Strong(t[k]);
          if (s >= 0) {
            ctx = s;
            break;
          }
        }
        dir = ctx != e ? ctx : e;
      }
      if (dir < 0) continue;
      const BC nb = dir ? R : L;
      t[pr.open] = t[pr.close] = nb;
      for (size_t k = pr.open + 1; k < n && orig[k] == NSM; ++k) t[k] = nb;
      for (size_t k = pr.close + 1; k < n && orig[k] == NSM; ++k) t[k] = nb;
    }
  }
  // N1 / N2: neutrals between the same direction take it, else the
  // embedding's.
  for (size_t i = 0; i < n; ++i) {
    if (!IsNI(t[i])) continue;
    size_t e = i;
    while (e < n && IsNI(t[e])) ++e;
    const int before = i == 0 ? int(para & 1) : Strong(t[i - 1]);
    const int after = e == n ? int(para & 1) : Strong(t[e]);
    const BC fill = (before == after && before >= 0) ? (before ? R : L) : (para ? R : L);
    for (size_t k = i; k < e; ++k) t[k] = fill;
    i = e - 1;
  }
  // I1 / I2.
  std::vector<uint8_t> lv(n);
  for (size_t i = 0; i < n; ++i) {
    uint8_t l = para;
    if (!(para & 1)) {
      if (t[i] == R) l = para + 1;
      else if (t[i] == AN || t[i] == EN) l = para + 2;
    } else if (t[i] == L || t[i] == EN || t[i] == AN) {
      l = para + 1;
    }
    lv[i] = l;
  }
  // L1: segment / paragraph separators, and white space before them or at
  // the end, go back to the paragraph level.
  {
    bool trailing = true;
    for (size_t k = n; k-- > 0;) {
      const BC o = orig[k];
      if (o == S || o == B) {
        lv[k] = para;
        trailing = true;
      } else if (trailing && (o == WS || o == BN)) {
        lv[k] = para;
      } else {
        trailing = false;
      }
    }
  }
  // L2: reverse every run at each level from the highest down to the lowest
  // odd one.
  std::vector<size_t> order(n);
  for (size_t i = 0; i < n; ++i) order[i] = i;
  uint8_t hi = 0, lo_odd = 255;
  for (uint8_t l : lv) {
    hi = std::max(hi, l);
    if (l & 1) lo_odd = std::min(lo_odd, l);
  }
  if (lo_odd != 255) {
    std::vector<uint8_t> cur = lv;
    for (int level = hi; level >= lo_odd; --level) {
      for (size_t i = 0; i < n;) {
        if (cur[i] < level) {
          ++i;
          continue;
        }
        size_t e = i;
        while (e < n && cur[e] >= level) ++e;
        std::reverse(order.begin() + i, order.begin() + e);
        std::reverse(cur.begin() + i, cur.begin() + e);
        i = e;
      }
    }
  }
  std::vector<uint32_t> vis(n);
  std::vector<uint8_t> vlv(n);
  for (size_t i = 0; i < n; ++i) {
    const size_t s = order[i];
    vlv[i] = lv[s];
    // L4: mirrored glyphs in right-to-left runs.
    vis[i] = (mirror && (lv[s] & 1)) ? Mirror(cps[s]) : cps[s];
  }
  cps.swap(vis);
  if (levels_out) levels_out->swap(vlv);
}

// Right to left, "100 %" would come out as "% 100" (the space breaks the
// number's hold on its percent sign). Arabic UIs write "100%": the gap goes,
// and a direction mark that was in it (a value isolated by TF) moves after
// the sign, so the whole "100%" stays one left-to-right run.
void JoinPercent(std::vector<uint32_t>& cps) {
  for (size_t i = 1; i < cps.size(); ++i) {
    if (cps[i] != '%') continue;
    size_t j = i;
    bool mark = false;
    while (j > 0 && (cps[j - 1] == ' ' || cps[j - 1] == 0x00A0 || cps[j - 1] == 0x202F ||
                     cps[j - 1] == 0x200E)) {
      mark |= cps[j - 1] == 0x200E;
      --j;
    }
    if (j == i || j == 0 || cps[j - 1] < '0' || cps[j - 1] > '9') continue;
    cps.erase(cps.begin() + j, cps.begin() + i);
    i = j;  // the '%'
    if (mark) cps.insert(cps.begin() + i + 1, 0x200E);
  }
}

void Visual(std::vector<uint32_t>& cps) { Visual(cps, true); }

void Visual(std::vector<uint32_t>& cps, bool rtl_base) {
  if (!HasRtl(cps)) return;
  JoinPercent(cps);
  ShapeArabic(cps);
  // One paragraph per line (a line break ends a bidi paragraph).
  std::vector<uint32_t> out, part;
  out.reserve(cps.size());
  for (size_t i = 0; i <= cps.size(); ++i) {
    if (i == cps.size() || cps[i] == '\n') {
      BidiReorder(part, rtl_base);
      out.insert(out.end(), part.begin(), part.end());
      part.clear();
      if (i < cps.size()) out.push_back('\n');
    } else {
      part.push_back(cps[i]);
    }
  }
  cps.swap(out);
}

void ThaiMarkOffset(const std::vector<uint32_t>& cps, size_t i, float* dx, float* dy) {
  *dx = 0;
  *dy = 0;
  if (i >= cps.size()) return;
  const uint32_t c = cps[i];
  const bool upper = c == 0x0E31 || (c >= 0x0E34 && c <= 0x0E37) || (c >= 0x0E47 && c <= 0x0E4E);
  if (!upper) return;
  // The base letter: back over the marks.
  size_t b = i;
  while (b > 0 && IsThaiMark(cps[b - 1])) --b;
  const uint32_t base = b > 0 ? cps[b - 1] : 0;
  if (base == 0x0E1B || base == 0x0E1D || base == 0x0E1F) *dx = -0.12f;
  // Tone marks (and THANTHAKHAT): up over an upper vowel, or before SARA AM
  // (its NIKHAHIT sits where the mark would be).
  const bool tone = (c >= 0x0E48 && c <= 0x0E4C);
  if (!tone) return;
  bool over_vowel = false;
  for (size_t k = b; k < i; ++k) {
    const uint32_t m = cps[k];
    if (m == 0x0E31 || (m >= 0x0E34 && m <= 0x0E37) || m == 0x0E47) over_vowel = true;
  }
  const bool before_am = i + 1 < cps.size() && cps[i + 1] == 0x0E33;
  if (over_vowel || before_am) *dy = 0.29f;
}

}  // namespace xps360::xui::shape
