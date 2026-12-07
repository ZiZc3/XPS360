/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 art + metadata (ui3, UI-PLAN.md 7): box art, the 1280x720 background*
 * and the catalog details of each game, by title id. Order per game:         *
 *  1. the user's own covers: /data/xps360/launcher/covers/<TID>.jpg|png and  *
 *     <TID>-background.jpg|png (always win, never touched);                  *
 *  2. the cache /data/xps360/launcher/art/<tid>/ (boxart.jpg, background.jpg,*
 *     banner.png, tile.png, icon.png, meta.json, state.txt);                 *
 *  3. the network (ps5_ui_art_download): catalog.xboxlive.com (details + the *
 *     exact image list), then download.xbox.com / image.xboxlive.com over    *
 *     plain HTTP (title id lower-case; locales 1033, 2057);                  *
 *  4. nothing: the screens fall back to the XDBF icon / a drawn tile.        *
 * One fetch thread (focused game first, then the list), one decode thread   *
 * (what the screen asks for, newest first). Never blocks the UI: results    *
 * come back through TakeDecoded(). A 404 is remembered for 14 days; network *
 * errors retry after 2 minutes (3 tries per run). Nothing Microsoft-made is *
 * shipped: everything is fetched on the user's console into their cache.    *
 * Plain HTTP client of our own (no TLS needed for these hosts).              *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_ART_H_
#define XENIA_APP_PS5_XUI360_ART_H_

#include <cstdint>
#include <string>
#include <vector>

#include "xenia/app_ps5/xps360_library.h"

namespace xps360::xui::art {

enum class Kind : uint8_t { kBoxart, kBackground, kBanner, kIcon, kCount };

struct Meta {
  std::string title, developer, publisher, release, description;
  bool known = false;
};

// The games to look after, in priority order after the focused one.
void Start();
void SetTitles(const std::vector<uint32_t>& title_ids);
void SetFocus(uint32_t title_id);
// Called each frame by the screen for what it shows: queues a decode when
// the file is there. True when a file exists for it (decoded or not).
bool Want(uint32_t title_id, Kind kind);
struct Decoded {
  uint32_t title_id;
  Kind kind;
  launcher::Image image;
};
// Up to |max| decoded pictures for the GPU (frame thread).
std::vector<Decoded> TakeDecoded(size_t max);
// Details from the catalog (or the cache), if known.
Meta GetMeta(uint32_t title_id);
// "Art: 12 of 17 games, 3 not found, offline" for logs / settings.
std::string Summary();

// XPS360 cov (GitHub issue #19): the user's own cover / background, set
// from Game Options > Cover art (no internet needed). Only kBoxart and
// kBackground. Where a title's picture comes from now:
enum class Source : uint8_t { kNone, kDownloaded, kOwn };
Source SourceOf(uint32_t title_id, Kind kind);
// Copies |picture| (JPG or PNG, at most 4096 x 4096) into the covers folder
// as this title's own picture (the old one replaced), then reloads it.
// |error|: a short English reason (translated by the caller).
bool SetOwn(uint32_t title_id, Kind kind, const std::string& picture, std::string* error);
// Removes the title's own cover and background (the downloaded ones come
// back). True when something was removed.
bool ClearOwn(uint32_t title_id);

}  // namespace xps360::xui::art

#endif  // XENIA_APP_PS5_XUI360_ART_H_
