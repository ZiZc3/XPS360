/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 animation (ui2, UI-PLAN.md section 4): a UI clock that advances by  *
 * whole vblank periods (a late frame advances 2, so motion never slows       *
 * down), easing curves, timed tweens and critically damped springs. Every   *
 * animation is a pure function of the UI clock, so captures are repeatable. *
 * Metro curves (UI-REFERENCE.md 4.11): Windows Phone ExponentialEase with    *
 * exponent 6 (EaseOut for things arriving, EaseIn for things leaving).       *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_ANIM_H_
#define XENIA_APP_PS5_XUI360_ANIM_H_

#include <algorithm>
#include <cmath>

namespace xps360::xui::anim {

inline constexpr double kVblank = 1.0 / 59.94;

// The UI time: n whole vblank periods per frame, scaled by the slow-motion
// factor (ps5_ui_slowmo).
class Clock {
 public:
  // |interval_s| = real time since the last frame.
  void Step(double interval_s, double slowmo) {
    const double n = std::max(1.0, std::round(interval_s / kVblank));
    now_ += std::min(n, 6.0) * kVblank * std::clamp(slowmo, 0.05, 1.0);
  }
  double now() const { return now_; }

 private:
  double now_ = 0;
};

enum class Ease { kLinear, kExpoOut, kExpoIn, kSmootherstep, kQuadOut };

// WPF / Windows Phone ExponentialEase, exponent 6.
inline float ExpoIn(float t, float k = 6.0f) {
  return float((std::exp(k * t) - 1.0) / (std::exp(double(k)) - 1.0));
}
inline float ExpoOut(float t, float k = 6.0f) { return 1.0f - ExpoIn(1.0f - t, k); }

inline float Apply(Ease e, float t) {
  t = std::clamp(t, 0.0f, 1.0f);
  switch (e) {
    case Ease::kExpoOut:
      return ExpoOut(t);
    case Ease::kExpoIn:
      return ExpoIn(t);
    case Ease::kSmootherstep:
      return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
    case Ease::kQuadOut:
      return 1.0f - (1.0f - t) * (1.0f - t);
    default:
      return t;
  }
}

// Progress 0..1 of something that started at |t0| (after |delay|) and lasts
// |dur| seconds.
inline float Progress(double now, double t0, double delay, double dur) {
  if (dur <= 0) return now >= t0 + delay ? 1.0f : 0.0f;
  return float(std::clamp((now - t0 - delay) / dur, 0.0, 1.0));
}

// A timed tween; retargeting mid-flight starts from the current value.
struct Tween {
  float from = 0, to = 0;
  double t0 = -100, dur = 0;
  Ease ease = Ease::kExpoOut;
  float Value(double now) const {
    return from + (to - from) * Apply(ease, Progress(now, t0, 0, dur));
  }
  bool Done(double now) const { return now >= t0 + dur; }
  void Set(float v) {
    from = to = v;
    dur = 0;
  }
  void Retarget(float target, double now, double duration, Ease e) {
    if (target == to) return;
    from = Value(now);
    to = target;
    t0 = now;
    dur = duration;
    ease = e;
  }
};

// Spring (scrolling): frequency in Hz, damping ratio 1 = critically damped
// (no bounce). Semi-implicit Euler at 240 Hz; keeps velocity on retarget.
struct Spring {
  float x = 0, v = 0, target = 0;
  float hz = 3.0f, damping = 1.0f;
  void Step(double dt) {
    const double w = 2.0 * 3.14159265358979 * hz;
    const int steps = std::max(1, int(std::ceil(dt * 240.0)));
    const double h = dt / steps;
    for (int i = 0; i < steps; ++i) {
      const double a = -w * w * (x - target) - 2.0 * damping * w * v;
      v += float(a * h);
      x += float(v * h);
    }
    if (std::fabs(x - target) < 0.0005f && std::fabs(v) < 0.001f) {
      x = target;
      v = 0;
    }
  }
};

}  // namespace xps360::xui::anim

#endif  // XENIA_APP_PS5_XUI360_ANIM_H_
