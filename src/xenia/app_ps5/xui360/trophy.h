/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 trophy (2026-11-26): Settings > System > Achievement style.         *
 *   0 = Xbox 360 achievements (the old look, default)                        *
 *   1 = PS5-style trophies: the same unlocks shown as trophies.              *
 * Tiers from an achievement's gamerscore (TierFor):                          *
 *   < 20 G = bronze, 20-49 G = silver, >= 50 G = gold;                       *
 *   every achievement of a game unlocked = that game's platinum.             *
 * (A 1000 G retail game's 5-15 G achievements are bronze, its 20-45 G ones   *
 * silver, its 50-100+ G big ones gold: about the mix of a PS game's list.)   *
 * The tier pictures are the console's own (notify.h TierPicture, read on    *
 * the console); Draw here is only the fallback when they cannot be read.   *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_TROPHY_H_
#define XENIA_APP_PS5_XUI360_TROPHY_H_

#include <cstdint>

#include "xenia/app_ps5/xui360/canvas.h"

namespace xps360::xui::trophy {

enum Tier { kBronze = 0, kSilver = 1, kGold = 2, kPlatinum = 3 };

inline int TierFor(uint32_t gamerscore) {
  return gamerscore >= 50 ? kGold : gamerscore >= 20 ? kSilver : kBronze;
}
inline const char* TierName(int t) {
  static const char* const n[4] = {"Bronze", "Silver", "Gold", "Platinum"};
  return n[t & 3];
}
// light, dark, rim (the fallback shape's colours).
inline uint32_t TierLight(int t) {
  static const uint32_t c[4] = {0xE0A070, 0xEEF1F4, 0xFBE08A, 0xE8F3FC};
  return c[t & 3];
}
inline uint32_t TierDark(int t) {
  static const uint32_t c[4] = {0x8A4E2B, 0x8C949C, 0xB27F22, 0x7E9BB8};
  return c[t & 3];
}
inline uint32_t TierRim(int t) {
  static const uint32_t c[4] = {0xF6CFAE, 0xFFFFFF, 0xFFF4C8, 0xFFFFFF};
  return c[t & 3];
}

// Counts for a list or a profile.
struct Counts {
  int n[4] = {0, 0, 0, 0};  // bronze, silver, gold, platinum
  int Total() const { return n[0] + n[1] + n[2] + n[3]; }
};

// The trophy centred at (cx, cy), |size| tall (the 100-unit box of
// make_trophies.py). |alpha| multiplies the colours' alpha.
inline void Draw(Canvas& cv, float cx, float cy, float size, int tier,
                 float alpha = 1.0f) {
  const float k = size / 100.0f;
  auto X = [&](float x) { return cx + (x - 50.0f) * k; };
  auto Y = [&](float y) { return cy + (y - 50.0f) * k; };
  const Color L = Color::Hex(TierLight(tier), alpha);
  const Color D = Color::Hex(TierDark(tier), alpha);
  const Color R = Color::Hex(TierRim(tier), alpha);
  auto mixc = [&](float t) {
    return Color{uint8_t(L.r + (D.r - L.r) * t), uint8_t(L.g + (D.g - L.g) * t),
                 uint8_t(L.b + (D.b - L.b) * t), L.a};
  };
  const Color mid = mixc(0.45f), low = mixc(0.85f);
  // Handles (rings), drawn first: the cup covers their inner halves.
  cv.Ring(X(24.5f), Y(28), 8.75f * k, 4.5f * k, mid);
  cv.Ring(X(75.5f), Y(28), 8.75f * k, 4.5f * k, mid);
  // Cup: trapezoid + round bottom.
  {
    const float xy[8] = {X(25), Y(13), X(75), Y(13), X(64), Y(44), X(36), Y(44)};
    const Color c[4] = {L, mixc(0.25f), mixc(0.6f), mixc(0.5f)};
    cv.Poly4(xy, c);
  }
  cv.Disc(X(50), Y(44), 14.0f * k, mixc(0.62f));
  // Stem, knot, base, plinth.
  {
    const Color g[4] = {mid, mid, low, low};
    cv.Rect(X(46), Y(56), 8 * k, 16 * k, g);
  }
  cv.Rect(X(41), Y(61), 18 * k, 5 * k, mixc(0.55f), 2 * k);
  {
    const Color g[4] = {mixc(0.4f), mixc(0.4f), low, low};
    cv.Rect(X(33), Y(71), 34 * k, 8 * k, g, 2 * k);
  }
  {
    const Color g[4] = {mixc(0.5f), mixc(0.5f), D, D};
    cv.Rect(X(27), Y(79), 46 * k, 10 * k, g, 2.5f * k);
  }
  cv.Rect(X(28), Y(79), 44 * k, 1.5f * k, R.WithAlpha(0.6f * alpha));
  // Rim.
  cv.Rect(X(23), Y(10), 54 * k, 6 * k, R, 2.5f * k);
  cv.Rect(X(25), Y(12.5f), 50 * k, 3.5f * k, mixc(0.35f), 1.5f * k);
  // Shine stripe on the cup's left.
  {
    const float xy[8] = {X(32), Y(18), X(38), Y(18), X(43), Y(48), X(39), Y(50)};
    const Color w = Color::Hex(0xFFFFFF, 0.45f * alpha);
    const Color c[4] = {w, w, w.WithAlpha(0.1f * alpha), w.WithAlpha(0.1f * alpha)};
    cv.Poly4(xy, c);
  }
}

}  // namespace xps360::xui::trophy

#endif  // XENIA_APP_PS5_XUI360_TROPHY_H_
