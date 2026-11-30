/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 lang (2026-11-23): game language + console region, the tables.      *
 *  - The 360's languages (Edge's user_language / XLanguage ids), each name   *
 *    written in its own language for the settings pages.                     *
 *  - The PS5's system language (sceSystemServiceParamGetInt id 1) -> the     *
 *    360's language for "Auto".                                              *
 *  - The 360's countries (Edge's user_country ids) and the game region each  *
 *    one gives (a copy of xam_locale.cc xeXGetGameRegion's table).           *
 *  - The console regions (NTSC-U/C, PAL, NTSC-J), the region a game's        *
 *    executable allows (its security info's region flags) and the country    *
 *    a region takes when no country is chosen.                               *
 * Used by kernel/xconfig.cc (the game process, at title start) and the       *
 * dashboard (app_ps5/xui360/metro_pages.inc). No state here.                 *
 ******************************************************************************
 */

#ifndef XENIA_BASE_XPS360_LANG_H_
#define XENIA_BASE_XPS360_LANG_H_

#include <cstdint>

namespace xe {
namespace xps360_lang {

// ------------------------------------------------------------ languages
struct Language {
  int id;               // the 360's (XLanguage)
  const char* own;      // its name in itself
  const char* english;  // its name in English (logs, help)
};
// In the 360's own order (its id).
inline constexpr Language kLanguages[] = {
    {1, "English", "English"},
    {2, "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E", "Japanese"},  // 日本語
    {3, "Deutsch", "German"},
    {4, "Fran\xC3\xA7" "ais", "French"},                      // Français
    {5, "Espa\xC3\xB1ol", "Spanish"},                         // Español
    {6, "Italiano", "Italian"},
    {7, "\xED\x95\x9C\xEA\xB5\xAD\xEC\x96\xB4", "Korean"},    // 한국어
    {8, "\xE7\xB9\x81\xE9\xAB\x94\xE4\xB8\xAD\xE6\x96\x87",
     "Traditional Chinese"},                                   // 繁體中文
    {9, "Portugu\xC3\xAAs", "Portuguese"},                     // Português
    {11, "Polski", "Polish"},
    {12, "\xD0\xA0\xD1\x83\xD1\x81\xD1\x81\xD0\xBA\xD0\xB8\xD0\xB9",
     "Russian"},                                               // Русский
    {13, "Svenska", "Swedish"},
    {14, "T\xC3\xBCrk\xC3\xA7" "e", "Turkish"},               // Türkçe
    {15, "Norsk", "Norwegian"},
    {16, "Nederlands", "Dutch"},
    {17, "\xE7\xAE\x80\xE4\xBD\x93\xE4\xB8\xAD\xE6\x96\x87",
     "Simplified Chinese"},                                    // 简体中文
};
inline constexpr int kLanguageCount = int(sizeof(kLanguages) / sizeof(kLanguages[0]));

inline const Language* FindLanguage(int id) {
  for (const Language& l : kLanguages) {
    if (l.id == id) return &l;
  }
  return nullptr;
}

// The PS5's system language id (SCE_SYSTEM_SERVICE_PARAM_ID_LANG) -> the
// 360's. A language the 360 does not have -> English (1).
inline int FromPs5Language(int ps5) {
  switch (ps5) {
    case 0: return 2;             // Japanese
    case 1: case 18: return 1;    // English (US / UK)
    case 2: case 22: return 4;    // French (France / Canada)
    case 3: case 20: return 5;    // Spanish (Spain / Latin America)
    case 4: return 3;             // German
    case 5: return 6;             // Italian
    case 6: return 16;            // Dutch
    case 7: case 17: return 9;    // Portuguese (Portugal / Brazil)
    case 8: return 12;            // Russian
    case 9: return 7;             // Korean
    case 10: return 8;            // Chinese (traditional)
    case 11: return 17;           // Chinese (simplified)
    case 13: return 13;           // Swedish
    case 15: return 15;           // Norwegian
    case 16: return 11;           // Polish
    case 19: return 14;           // Turkish
    default: return 1;            // Finnish, Danish, Arabic, Czech, ...
  }
}

// ------------------------------------------------------------ regions
// 0 = Auto (the game's own), 1 = NTSC-U/C, 2 = PAL, 3 = NTSC-J.
enum Region : int { kAuto = 0, kNtscU = 1, kPal = 2, kNtscJ = 3 };
inline const char* RegionName(int r) {
  switch (r) {
    case kNtscU: return "NTSC-U/C";
    case kPal: return "PAL";
    case kNtscJ: return "NTSC-J";
    default: return "Auto";
  }
}
// Edge's video_standard for a region (1 = NTSC, 2 = NTSC-J, 3 = PAL).
inline int VideoStandard(int r) { return r == kPal ? 3 : r == kNtscJ ? 2 : 1; }

// The region a game's executable allows (its security info's region flags:
// 0x000000FF NTSC-U, 0x0000FF00 NTSC-J, 0x00FF0000 PAL), NTSC-U first (what
// XPS360 always was), then PAL, then NTSC-J. Nothing known -> NTSC-U.
inline int RegionOfGame(uint32_t flags) {
  if (flags & 0x000000FFu) return kNtscU;
  if (flags & 0x00FF0000u) return kPal;
  if (flags & 0x0000FF00u) return kNtscJ;
  return kNtscU;
}

// ------------------------------------------------------------ countries
struct Country {
  int id;  // the 360's (Edge's user_country)
  const char* code;
  const char* name;
};
// The 360's countries (17 and 94 are not used by it). In id order.
inline constexpr Country kCountries[] = {
    {1, "AE", "United Arab Emirates"}, {2, "AL", "Albania"},
    {3, "AM", "Armenia"}, {4, "AR", "Argentina"}, {5, "AT", "Austria"},
    {6, "AU", "Australia"}, {7, "AZ", "Azerbaijan"}, {8, "BE", "Belgium"},
    {9, "BG", "Bulgaria"}, {10, "BH", "Bahrain"}, {11, "BN", "Brunei"},
    {12, "BO", "Bolivia"}, {13, "BR", "Brazil"}, {14, "BY", "Belarus"},
    {15, "BZ", "Belize"}, {16, "CA", "Canada"}, {18, "CH", "Switzerland"},
    {19, "CL", "Chile"}, {20, "CN", "China"}, {21, "CO", "Colombia"},
    {22, "CR", "Costa Rica"}, {23, "CZ", "Czech Republic"},
    {24, "DE", "Germany"}, {25, "DK", "Denmark"},
    {26, "DO", "Dominican Republic"}, {27, "DZ", "Algeria"},
    {28, "EC", "Ecuador"}, {29, "EE", "Estonia"}, {30, "EG", "Egypt"},
    {31, "ES", "Spain"}, {32, "FI", "Finland"}, {33, "FO", "Faroe Islands"},
    {34, "FR", "France"}, {35, "GB", "United Kingdom"}, {36, "GE", "Georgia"},
    {37, "GR", "Greece"}, {38, "GT", "Guatemala"}, {39, "HK", "Hong Kong"},
    {40, "HN", "Honduras"}, {41, "HR", "Croatia"}, {42, "HU", "Hungary"},
    {43, "ID", "Indonesia"}, {44, "IE", "Ireland"}, {45, "IL", "Israel"},
    {46, "IN", "India"}, {47, "IQ", "Iraq"}, {48, "IR", "Iran"},
    {49, "IS", "Iceland"}, {50, "IT", "Italy"}, {51, "JM", "Jamaica"},
    {52, "JO", "Jordan"}, {53, "JP", "Japan"}, {54, "KE", "Kenya"},
    {55, "KG", "Kyrgyzstan"}, {56, "KR", "Korea"}, {57, "KW", "Kuwait"},
    {58, "KZ", "Kazakhstan"}, {59, "LB", "Lebanon"},
    {60, "LI", "Liechtenstein"}, {61, "LT", "Lithuania"},
    {62, "LU", "Luxembourg"}, {63, "LV", "Latvia"}, {64, "LY", "Libya"},
    {65, "MA", "Morocco"}, {66, "MC", "Monaco"}, {67, "MK", "North Macedonia"},
    {68, "MN", "Mongolia"}, {69, "MO", "Macao"}, {70, "MV", "Maldives"},
    {71, "MX", "Mexico"}, {72, "MY", "Malaysia"}, {73, "NI", "Nicaragua"},
    {74, "NL", "Netherlands"}, {75, "NO", "Norway"}, {76, "NZ", "New Zealand"},
    {77, "OM", "Oman"}, {78, "PA", "Panama"}, {79, "PE", "Peru"},
    {80, "PH", "Philippines"}, {81, "PK", "Pakistan"}, {82, "PL", "Poland"},
    {83, "PR", "Puerto Rico"}, {84, "PT", "Portugal"}, {85, "PY", "Paraguay"},
    {86, "QA", "Qatar"}, {87, "RO", "Romania"}, {88, "RU", "Russia"},
    {89, "SA", "Saudi Arabia"}, {90, "SE", "Sweden"}, {91, "SG", "Singapore"},
    {92, "SI", "Slovenia"}, {93, "SK", "Slovakia"}, {95, "SV", "El Salvador"},
    {96, "SY", "Syria"}, {97, "TH", "Thailand"}, {98, "TN", "Tunisia"},
    {99, "TR", "Turkey"}, {100, "TT", "Trinidad and Tobago"},
    {101, "TW", "Taiwan"}, {102, "UA", "Ukraine"}, {103, "US", "United States"},
    {104, "UY", "Uruguay"}, {105, "UZ", "Uzbekistan"}, {106, "VE", "Venezuela"},
    {107, "VN", "Vietnam"}, {108, "YE", "Yemen"}, {109, "ZA", "South Africa"},
};
inline constexpr int kCountryCount = int(sizeof(kCountries) / sizeof(kCountries[0]));

inline const Country* FindCountry(int id) {
  for (const Country& c : kCountries) {
    if (c.id == id) return &c;
  }
  return nullptr;
}

// The game region a country gives (XGetGameRegion), as Edge's
// xam_locale.cc table: 0x00FF NTSC-U, 0x01xx NTSC-J (0x0101 Japan, 0x0102
// China), 0x02FE PAL, 0x0201 PAL Australia / New Zealand, 0x03FF other.
inline uint32_t GameRegionOfCountry(int id) {
  static constexpr uint16_t table[] = {
      0xFFFF, 0x03FF, 0x02FE, 0x02FE, 0x03FF, 0x02FE, 0x0201, 0x03FF, 0x02FE,
      0x02FE, 0x03FF, 0x03FF, 0x03FF, 0x03FF, 0x02FE, 0x03FF, 0x00FF, 0xFFFF,
      0x02FE, 0x03FF, 0x0102, 0x03FF, 0x03FF, 0x02FE, 0x02FE, 0x02FE, 0x03FF,
      0x03FF, 0x03FF, 0x02FE, 0x03FF, 0x02FE, 0x02FE, 0x02FE, 0x02FE, 0x02FE,
      0x02FE, 0x02FE, 0x03FF, 0x03FF, 0x03FF, 0x02FE, 0x02FE, 0x03FF, 0x02FE,
      0x02FE, 0x03FF, 0x03FF, 0x03FF, 0x02FE, 0x02FE, 0x03FF, 0x03FF, 0x0101,
      0x03FF, 0x03FF, 0x03FF, 0x03FF, 0x03FF, 0x03FF, 0x02FE, 0x02FE, 0x02FE,
      0x02FE, 0x03FF, 0x03FF, 0x02FE, 0x02FE, 0x03FF, 0x0102, 0x03FF, 0x00FF,
      0x03FF, 0x03FF, 0x02FE, 0x02FE, 0x0201, 0x03FF, 0x03FF, 0x03FF, 0x03FF,
      0x03FF, 0x02FE, 0x03FF, 0x02FE, 0x03FF, 0x03FF, 0x02FE, 0x02FE, 0x03FF,
      0x02FE, 0x03FF, 0x02FE, 0x02FE, 0xFFFF, 0x03FF, 0x03FF, 0x03FF, 0x03FF,
      0x02FE, 0x03FF, 0x03FF, 0x02FE, 0x00FF, 0x03FF, 0x03FF, 0x03FF, 0x03FF,
      0x03FF, 0x03FF, 0x03FF};
  return id >= 0 && id < int(sizeof(table) / sizeof(table[0])) ? table[id]
                                                              : 0xFFFFu;
}
// The console region a country's game region is (0 = other / not known).
inline int RegionOfCountry(int id) {
  switch (GameRegionOfCountry(id) & 0xFF00u) {
    case 0x0000: return kNtscU;
    case 0x0100: return kNtscJ;
    case 0x0200: return kPal;
    default: return 0;
  }
}
inline const char* GameRegionName(int country) {
  switch (GameRegionOfCountry(country)) {
    case 0x00FF: return "NTSC-U/C";
    case 0x0101: return "NTSC-J (Japan)";
    case 0x0102: return "NTSC-J (China)";
    case 0x02FE: return "PAL";
    case 0x0201: return "PAL (Australia, New Zealand)";
    case 0x03FF: return "Other";
    default: return "Not known";
  }
}

// The country a region takes when none is chosen: the region's country of
// the game's language where that country is in the region, else its main
// one (US, United Kingdom, Japan). |game_flags| picks Australia for a PAL
// disc made only for Australia / New Zealand and China for an NTSC-J disc
// made only for China.
inline int CountryForRegion(int region, int language, uint32_t game_flags) {
  switch (region) {
    case kPal:
      if ((game_flags & 0x00FF0000u) == 0x00010000u) return 6;  // AU
      switch (language) {
        case 3: return 24;   // Germany
        case 4: return 34;   // France
        case 5: return 31;   // Spain
        case 6: return 50;   // Italy
        case 9: return 84;   // Portugal
        case 11: return 82;  // Poland
        case 12: return 88;  // Russia
        case 13: return 90;  // Sweden
        case 14: return 99;  // Turkey
        case 15: return 75;  // Norway
        case 16: return 74;  // Netherlands
        default: return 35;  // United Kingdom
      }
    case kNtscJ:
      if ((game_flags & 0x0000FF00u) == 0x00000200u) return 20;  // China
      return language == 17 ? 20 : 53;  // China / Japan
    default:  // NTSC-U/C
      switch (language) {
        case 4: return 16;   // Canada (French)
        case 5: return 71;   // Mexico
        default: return 103; // United States
      }
  }
}

}  // namespace xps360_lang
}  // namespace xe

#endif  // XENIA_BASE_XPS360_LANG_H_
