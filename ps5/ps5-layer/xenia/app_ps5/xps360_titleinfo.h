/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * Launcher part 2 (ui1 split of 5m): title info. The executable's XDBF       *
 * resource holds the title name and icon; default.xex is decrypted / LZX-    *
 * decoded on the CPU (also out of a disc image). Cached through TitleCache   *
 * (launcher/titles.txt + icons/<TID>.png).                                    *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XPS360_TITLEINFO_H_
#define XENIA_APP_PS5_XPS360_TITLEINFO_H_

#include <cstdint>
#include <string>
#include <vector>

#include "xenia/app_ps5/xps360_library.h"

namespace xps360::launcher {

struct TitleInfo {
  uint32_t title_id = 0;
  std::string name;
  std::vector<uint8_t> icon_png;
  // ui5: the SPA's achievement list (default language) and its images.
  struct Achievement {
    uint32_t id = 0, gamerscore = 0;
    std::string name, description;
    std::vector<uint8_t> icon_png;
    // ui7: the SPA flags (0x8 = shown before unlocked; without it the
    // achievement is secret) and the text shown while locked.
    uint32_t flags = 0;
    std::string locked_description;
  };
  std::vector<Achievement> achievements;
  bool spa_read = false;
};

// ui5: launcher/ach/<TID>.txt ("id TAB G TAB name TAB description" per line,
// first line "# <count>") and ach/<TID>/<id>.png, written by the title pass.
std::string AchievementListPath(uint32_t title_id);

// The title id, name and icon out of a default.xex image (whole file).
bool ExtractTitleInfo(const std::vector<uint8_t>& xex, TitleInfo& out);
// default.xex of a game: the file, or read out of its play disc image.
bool ReadExecutable(const Game& g, std::vector<uint8_t>& out);

// One game's title info: the cache first, else the executable (then cached).
// The icon decoded to RGBA in |icon|. False when the executable could not be
// read (nothing to show; logged).
bool LoadTitleInfo(const Game& g, TitleCache* cache, TitleInfo& info,
                   Image& icon);

}  // namespace xps360::launcher

#endif  // XENIA_APP_PS5_XPS360_TITLEINFO_H_
