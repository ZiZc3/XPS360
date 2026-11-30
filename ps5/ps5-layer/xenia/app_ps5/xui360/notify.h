/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 notify (trophy, 2026-11-26): the PS5's own system notification for  *
 * Achievement style = PS5 trophies - the console draws the toast and plays   *
 * its own trophy sound (rawData.soundEffect psfx_trophy_toast / psfx_        *
 * platinum_trophy_toast, channel "Trophies"); no Sony file is in the app.    *
 * The way is PS5SX2's (Swordpdf, GPL-3.0: ProsperoNotify.cpp + notify-relay):*
 * the app cannot load libSceNotification itself, so a tiny payload (tools/   *
 * notify/xps360_notify.c, embedded) with the toast's JSON written over its   *
 * marker goes to the payload loader (elfldr, 127.0.0.1:9021), which runs it  *
 * as a system process that calls sceNotificationSend. Sends run on a worker  *
 * thread, spaced 6.5 s apart and held for the game's first seconds (PS5SX2:  *
 * the first toasts of a game showed no picture).                             *
 * XPS360 nt: the same relay for the app's own events (Event), on a normal   *
 * channel with the normal sound; Settings > Launcher > PS5 notifications.   *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_NOTIFY_H_
#define XENIA_APP_PS5_XUI360_NOTIFY_H_

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace xps360::xui::notify {

// Queues a trophy notification: |message| = the first line, |sub| = the
// second, |icon| = a PNG path the system UI can open (empty = none),
// |platinum| = the platinum sound. |failed| runs on the worker thread when
// the toast could not be sent (no payload loader): the caller's fallback.
void Trophy(const std::string& message, const std::string& sub,
            const std::string& icon, bool platinum,
            std::function<void()> failed = nullptr);
// Toasts queued from now wait at least |seconds| (the game's start).
void Hold(int seconds);
// XPS360 nt (2026-11-26): an XPS360 event (System Update installed, a game
// added, an XPS360 update out...) as a normal PS5 notification: channel
// "ServiceFeedback" (PS5SX2: always shown, also in a game) and the system's
// own notification sound - not the trophy ones. Nothing with
// ps5_notifications off. |icon| as for Trophy ("" = AppIcon()). |now|: sent
// from the calling thread at once, not queued (a restart follows; ~1 s).
void Event(const std::string& message, const std::string& sub = std::string(),
           const std::string& icon = std::string(), bool now = false);
// The XPS360 app's icon (/data/homebrew/<title id>/sce_sys/icon0.png), ""
// when not there. GameIcon: a game's title icon from the dashboard's cache
// (launcher/icons/<TID>.png), else AppIcon().
std::string AppIcon();
std::string GameIcon(uint32_t title_id);
bool Enabled();  // ps5_notifications
// The console's own tier trophies (0 bronze .. 3 platinum): the last,
// upright frame of each tier's unlock animation in the system's trophy video
// material (/system_ex/priv_ex/share/trophy/.../trophy.zip, transparent
// PNG), copied out by the avatar payload (the app cannot read /system_ex) as
// launcher/trophy/<Tier>.zdef and inflated here once to <Tier>.png. Read on
// the console only, never shipped. TierPng = that file ("" = not there).
std::string TierPng(int tier);
// The picture for a system notification: TierPng, else the system's own
// /system_ex/vsh_asset/TrophyUAM_<Tier>.png card.
std::string TierIcon(int tier);
// The tier trophy, whole, centred in a |size| square with a transparent
// background (aspect kept), straight-alpha RGBA. False: no console picture
// (the caller draws trophy.h's own shape instead).
bool TierPicture(int tier, int size, std::vector<uint8_t>* rgba);
// XPS360 tnl (trophy look, 2026-11-26): the toast's picture as a real PS5
// trophy toast: |png| (the achievement's own SPA picture; empty = the tier
// picture) inside the PS5's dotted frame in the tier's colour, written to
// launcher/trophy/toast/<key>.png. Returns that path, else TierIcon(tier).
std::string TrophyIcon(const std::string& key, const uint8_t* png, size_t size, int tier);
// The title line: the trophy glyph (UTF-8) before the trophy's name; the
// second line as the PS5 writes it.
inline constexpr const char* kTrophyGlyph = "\xF0\x9F\x8F\x86";  // U+1F3C6
inline constexpr const char* kTrophyEarned = "Trophy earned!";

}  // namespace xps360::xui::notify

#endif  // XENIA_APP_PS5_XUI360_NOTIFY_H_
