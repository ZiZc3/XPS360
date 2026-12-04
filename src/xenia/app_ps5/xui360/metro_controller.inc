// XPS360 ctrl: Settings > Controller - your button mapping, drawn as a 360
// controller in the middle with a callout from every input to the PS5 button
// it is on (after XPSemu's controller page; the drawing is our own vector
// work, no Microsoft art). Game Options > Controller opens the same page for
// one game. The rumble / trigger rows (once in Settings > Sound) are its
// "Rumble and triggers" page. Also the search tab on home. Part of
// metro_home.cc (MetroHome members; included at its end, inside its
// anonymous namespace). The map itself: dualsense_input_ps5.h (padmap).

namespace {
namespace pm = xps360::padmap;

// The controller drawing's centre and the callouts (reference 1280x720).
constexpr float kPadCx = 640, kPadCy = 400;
constexpr float kCallW = 212, kCallH = 34, kCallTop = 262, kCallPitch = 43;
constexpr float kCallLeftX = 153, kCallRightX = 1280 - 153 - kCallW;
constexpr float kTopW = 136, kTopY = 204;
constexpr float kBottomY = 590, kBottomH = 36;
constexpr int kBottomBase = 100;  // focus ids of the bottom row
enum BottomButton { kBtnMode, kBtnSticks, kBtnInvert, kBtnFeel, kBtnReset };

// Where each Xbox input sits on the drawing (offset from the centre).
struct PadAnchor {
  float dx, dy;
};
constexpr PadAnchor kAnchor[pm::kXbCount] = {
    {112, -21},  {136, -45},  {88, -45},  {112, -69},   // A B X Y
    {-150, -104}, {150, -104},                           // LB RB
    {-140, -128}, {140, -128},                           // LT RT
    {-108, -45},  {62, 40},                              // LS RS
    {-62, 22},    {-62, 58},  {-80, 40},  {-44, 40},     // D-pad
    {-40, -40},   {40, -40},  {0, -62}};                 // Back Start Guide

// The callouts: left column, right column, the top row.
constexpr int kLeftCol[7] = {pm::kLT, pm::kLB, pm::kLS, pm::kDUp,
                             pm::kDLeft, pm::kDRight, pm::kDDown};
constexpr int kRightCol[7] = {pm::kRT, pm::kRB, pm::kY, pm::kB,
                              pm::kX, pm::kA, pm::kRS};
constexpr int kTopRow[3] = {pm::kBack, pm::kGuide, pm::kStart};

struct CtrlSpot {
  int id;  // an Xb, or kBottomBase + BottomButton
  float x, y, w, h;
  int side;  // 0 left, 1 right, 2 top, 3 bottom
};

std::vector<CtrlSpot> CtrlSpots(bool game_page) {
  std::vector<CtrlSpot> s;
  for (int i = 0; i < 7; ++i) {
    s.push_back({kLeftCol[i], kCallLeftX, kCallTop + i * kCallPitch, kCallW, kCallH, 0});
    s.push_back({kRightCol[i], kCallRightX, kCallTop + i * kCallPitch, kCallW, kCallH, 1});
  }
  for (int i = 0; i < 3; ++i) {
    s.push_back({kTopRow[i], 640 - kTopW * 1.5f - 6 + i * (kTopW + 6), kTopY, kTopW, kCallH, 2});
  }
  std::vector<int> bottom;
  if (game_page) bottom.push_back(kBtnMode);
  for (int b : {int(kBtnSticks), int(kBtnInvert), int(kBtnFeel), int(kBtnReset)}) {
    bottom.push_back(b);
  }
  const float bw = game_page ? 196 : 210, gap = game_page ? 8 : 10;
  const float total = bottom.size() * bw + (bottom.size() - 1) * gap;
  for (size_t i = 0; i < bottom.size(); ++i) {
    s.push_back({kBottomBase + bottom[i], 640 - total / 2 + i * (bw + gap), kBottomY, bw,
                 kBottomH, 3});
  }
  return s;
}

const char* InvertName(int flags) {
  const int f = flags & (pm::kInvertLY | pm::kInvertRY);
  return f == 0 ? "Off" : f == pm::kInvertRY ? "Right stick" : f == pm::kInvertLY ? "Left stick"
                                                                                 : "Both";
}
}  // namespace

// ------------------------------------------------------------ data
void MetroHome::CtrlLoad(int game) {
  const bool same = ctrl_.game == game && !pages_.empty();
  CtrlPage c;
  c.game = game;
  pm::Parse(cvars::ps5_padmap, &c.all);
  c.map = c.all;
  if (game >= 0 && game < int(games_.size())) {
    c.file = options::GameSettingsFile(games_[game]);
    c.title = Title(game);
    const std::string own = TomlString(c.file, "ps5_padmap_game");
    c.own = !own.empty() && pm::Parse(own, &c.map);
    if (!c.own) c.map = c.all;
  }
  if (same) {
    c.focus = ctrl_.focus;
  } else {
    c.focus = pm::kA;
  }
  c.focus_t0 = now_;
  ctrl_ = c;
  XELOGI("XPS360 ctrl: controller page for {} ({}): {}",
         game >= 0 ? c.title : std::string("every game"),
         game < 0 ? "Settings" : c.own ? "its own map" : "Default",
         pm::Describe(c.map));
}

void MetroHome::CtrlSave() {
  CtrlPage& c = ctrl_;
  if (c.game < 0) {
    c.all = c.map;
    const std::string text = pm::IsDefault(c.map) ? std::string() : pm::Format(c.map);
    cvars::ps5_padmap = text;
    std::thread([text] { options::SetSetting("ps5_padmap", "\"" + text + "\""); }).detach();
    XELOGI("XPS360 ctrl: map for every game = '{}': {}", text, pm::Describe(c.map));
    return;
  }
  const std::string text = c.own ? pm::Format(c.map) : std::string();
  std::thread([file = c.file, text] {
    options::SetSettingIn(file, "ps5_padmap_game", "\"" + text + "\"");
  }).detach();
  XELOGI("XPS360 ctrl: map for {} = '{}' ({})", c.title, text,
         c.own ? pm::Describe(c.map) : std::string("Default"));
}

// ------------------------------------------------------------ input
void MetroHome::CtrlInput(uint16_t buttons, uint16_t pressed, int lx, int ly, float dt,
                          bool go_pressed) {
  using namespace xe::hid;
  (void)go_pressed;
  Page& p = *pages_.back();
  CtrlPage& c = ctrl_;
  // The pad as it is: what lights on the drawing, and "Press a button...".
  alignas(16) uint8_t raw[128] = {};
  {
    const int32_t h = XPS360PadHandle();
    if (h < 0 || scePadReadState(h, raw) < 0 || !raw[76]) std::memset(raw, 0, sizeof(raw));
  }
  c.live = pm::LiveInputs(c.map, raw);
  if (p.closing) return;
  if (c.capture) {
    const int src = pm::PressedSource(raw);
    if (!c.released) {
      c.released = src < 0;
    } else if (src == pm::kCircle) {
      c.capture = false;
      Feedback(sound::Cue::kBack);
      XELOGI("XPS360 ctrl: change of {} cancelled", pm::XbName(c.focus));
    } else if (src >= 0) {
      if (c.game >= 0 && !c.own) c.own = true;  // a change = this game's own map
      pm::Set(&c.map, c.focus, src);
      c.capture = false;
      c.done_t0 = now_;
      c.done_xb = c.focus;
      Feedback(sound::Cue::kSelect);
      XELOGI("XPS360 ctrl: {} -> {}", pm::XbName(c.focus), pm::SrcName(src));
      CtrlSave();
    }
    if (c.capture && now_ - c.capture_t0 > 6.0) {
      c.capture = false;
      Feedback(sound::Cue::kBack);
    }
    return;
  }
  if (pressed & X_INPUT_GAMEPAD_B) {
    ClosePage();
    return;
  }
  // Move: the nearest spot in that direction (repeat 380 ms, then 110 ms).
  const bool left = (buttons & X_INPUT_GAMEPAD_DPAD_LEFT) || lx < -20000;
  const bool right = (buttons & X_INPUT_GAMEPAD_DPAD_RIGHT) || lx > 20000;
  const bool up = (buttons & X_INPUT_GAMEPAD_DPAD_UP) || ly > 20000;
  const bool down = (buttons & X_INPUT_GAMEPAD_DPAD_DOWN) || ly < -20000;
  const int hdir = left == right ? 0 : (left ? -1 : 1);
  const int vdir = up == down ? 0 : (up ? -1 : 1);
  auto move = [&](int dx, int dy) {
    const std::vector<CtrlSpot> spots = CtrlSpots(c.game >= 0);
    const CtrlSpot* cur = nullptr;
    for (const CtrlSpot& s : spots) {
      if (s.id == c.focus) cur = &s;
    }
    if (!cur) return;
    const float cx = cur->x + cur->w / 2, cy = cur->y + cur->h / 2;
    int best = -1;
    float best_score = 1e9f;
    for (const CtrlSpot& s : spots) {
      if (s.id == c.focus) continue;
      const float sx = s.x + s.w / 2, sy = s.y + s.h / 2;
      const float along = dx ? (sx - cx) * dx : (sy - cy) * dy;
      if (along < 4.0f) continue;
      const float across = dx ? std::fabs(sy - cy) : std::fabs(sx - cx);
      // Columns first: up / down stays in a column, left / right in a row.
      const float score = along + (dx ? 2.5f : 1.2f) * across;
      if (score < best_score) {
        best_score = score;
        best = s.id;
      }
    }
    if (best >= 0) {
      c.focus = best;
      c.focus_t0 = now_;
      Feedback(sound::Cue::kMove);
    }
  };
  const int combined = hdir * 4 + vdir;
  if (combined != c.held) {
    c.held = combined;
    c.repeat = 0.38f;
    if (combined) move(hdir, hdir ? 0 : vdir);
  } else if (combined) {
    c.repeat -= dt;
    if (c.repeat <= 0) {
      c.repeat = 0.11f;
      move(hdir, hdir ? 0 : vdir);
    }
  }
  const bool cross = (pressed & X_INPUT_GAMEPAD_A) != 0;
  if (c.focus < kBottomBase) {
    if (cross) {
      c.capture = true;
      c.released = false;
      c.capture_t0 = now_;
      Feedback(sound::Cue::kSelect);
      XELOGI("XPS360 ctrl: press a button for {}", pm::XbName(c.focus));
    } else if (pressed & X_INPUT_GAMEPAD_Y) {
      // Triangle: this input back on its standard button.
      const int def = pm::Default().src[c.focus];
      if (c.map.src[c.focus] != def) {
        if (c.game >= 0 && !c.own) c.own = true;
        pm::Set(&c.map, c.focus, def);
        c.done_t0 = now_;
        c.done_xb = c.focus;
        Feedback(sound::Cue::kSelect);
        CtrlSave();
      }
    }
    return;
  }
  if (!cross) return;
  Feedback(sound::Cue::kSelect);
  switch (c.focus - kBottomBase) {
    case kBtnMode:
      c.own = !c.own;
      if (!c.own) c.map = c.all;
      CtrlSave();
      break;
    case kBtnSticks:
      if (c.game >= 0 && !c.own) c.own = true;
      c.map.flags ^= pm::kSwapSticks;
      CtrlSave();
      break;
    case kBtnInvert: {
      if (c.game >= 0 && !c.own) c.own = true;
      // Off -> right stick -> left stick -> both -> off.
      static constexpr int kNext[4][2] = {{0, pm::kInvertRY},
                                          {pm::kInvertRY, pm::kInvertLY},
                                          {pm::kInvertLY, pm::kInvertLY | pm::kInvertRY},
                                          {pm::kInvertLY | pm::kInvertRY, 0}};
      const int f = c.map.flags & (pm::kInvertLY | pm::kInvertRY);
      int next = 0;
      for (const auto& k : kNext) {
        if (k[0] == f) next = k[1];
      }
      c.map.flags = (c.map.flags & ~(pm::kInvertLY | pm::kInvertRY)) | next;
      CtrlSave();
      break;
    }
    case kBtnFeel:
      OpenPage(PageKind::kPadFeel, -1);
      return;
    case kBtnReset:
      if (c.game >= 0 && !c.own) c.own = true;
      c.map = pm::Default();
      c.done_t0 = now_;
      c.done_xb = -2;  // every input
      CtrlSave();
      break;
    default:
      break;
  }
}

// ------------------------------------------------------------ drawing
// A PS5 input as its symbol: the face buttons as our glossy coloured
// buttons (Kenney's symbols), the others as Kenney's shapes in white.
void MetroHome::DrawPsSource(Canvas& cv, int src, float cx, float cy, float size,
                             float alpha) {
  switch (src) {
    case pm::kCross:
      cv.DrawGlyph(Glyph::kCross, cx, cy, size * 0.42f, Color::Hex(0xFFFFFF));
      return;
    case pm::kCircle:
      cv.DrawGlyph(Glyph::kCircle, cx, cy, size * 0.42f, Color::Hex(0xFFFFFF));
      return;
    case pm::kSquare:
      cv.DrawGlyph(Glyph::kSquare, cx, cy, size * 0.42f, Color::Hex(0xFFFFFF));
      return;
    case pm::kTriangle:
      cv.DrawGlyph(Glyph::kTriangle, cx, cy, size * 0.42f, Color::Hex(0xFFFFFF));
      return;
    default:
      break;
  }
  static constexpr int kIcon[pm::kSrcCount] = {
      -1, -1, -1, -1, icons::kPsL1, icons::kPsR1, icons::kPsL2, icons::kPsR2,
      icons::kPsL3, icons::kPsR3, icons::kPsOptions, icons::kPsCreate,
      icons::kPsTouchpad, icons::kPsDpadUp, icons::kPsDpadDown, icons::kPsDpadLeft,
      icons::kPsDpadRight};
  if (src >= 0 && src < pm::kSrcCount && kIcon[src] >= 0) {
    cv.Icon(kIcon[src], cx, cy, size * 1.3f, Color::Hex(0xFFFFFF, alpha));
    return;
  }
  cv.Text(Font::kSemilight, 15, cx, cy + 5, Color::Hex(0xFFFFFF, 0.55f * alpha), "None", 0.5f);
}

// The controller: our own outline drawing of a 360 pad - light grey lines on a
// dark body (the union of a few capsules, outlined by drawing them fatter in
// the line colour first). |lit| = Xbox inputs pressed now, |focus| = the
// callout in focus (it glows green on the pad too).
void MetroHome::DrawPadOutline(Canvas& cv, float cx, float cy, uint32_t lit, int focus,
                               float pulse) {
  const Color line = Color::Hex(0xDCDEE2), body = Color::Hex(0x26292D);
  const Color dark = Color::Hex(0x3A3E44), green = Color::Hex(0x5DC21E);
  const float ow = 2.2f;
  auto on = [&](int xb) { return (lit >> xb) & 1u; };
  // Triggers (behind) and bumpers.
  for (int side = -1; side <= 1; side += 2) {
    const int trig = side < 0 ? pm::kLT : pm::kRT;
    const int bump = side < 0 ? pm::kLB : pm::kRB;
    const float tx = cx + side * 140 - 32, ty = cy - 146;
    cv.Rect(tx - ow, ty - ow, 64 + 2 * ow, 46 + 2 * ow, line, 16 + ow);
    cv.Rect(tx, ty, 64, 46, on(trig) ? green : dark, 16);
    const float bx0 = cx + side * 176, by0 = cy - 97, bx1 = cx + side * 102, by1 = cy - 114;
    cv.Line(bx0, by0, bx1, by1, 18 + 2 * ow, line);
    cv.Line(bx0, by0, bx1, by1, 18, on(bump) ? green : dark);
  }
  // The body.
  struct Cap {
    float x0, y0, x1, y1, t;
  };
  const Cap caps[] = {{-118, -40, 118, -40, 130}, {-132, -10, -158, 100, 104},
                      {132, -10, 158, 100, 104},  {-70, 22, 70, 22, 100}};
  for (const Cap& k : caps) {
    cv.Line(cx + k.x0, cy + k.y0, cx + k.x1, cy + k.y1, k.t + 2 * ow, line);
  }
  for (const Cap& k : caps) {
    cv.Line(cx + k.x0, cy + k.y0, cx + k.x1, cy + k.y1, k.t, body);
  }
  // A soft sheen along the top.
  cv.Line(cx - 104, cy - 70, cx + 104, cy - 70, 30, Color::Hex(0xFFFFFF, 0.05f));
  // The focused input glows under its part.
  if (focus >= 0 && focus < pm::kXbCount) {
    const float ax = cx + kAnchor[focus].dx, ay = cy + kAnchor[focus].dy;
    const float r = focus == pm::kLS || focus == pm::kRS ? 34 : 22;
    cv.Shadow(ax - r, ay - r, 2 * r, 2 * r, r, 9, green.WithAlpha(0.55f + 0.25f * pulse));
  }
  // Sticks.
  for (int xb : {int(pm::kLS), int(pm::kRS)}) {
    const float sx = cx + kAnchor[xb].dx, sy = cy + kAnchor[xb].dy;
    cv.Ring(sx, sy, 30, 2.0f, line.WithAlpha(0.85f));
    cv.Disc(sx, sy, 22, on(xb) ? green : dark);
    cv.Ring(sx, sy, 22, 1.6f, line);
    cv.Ring(sx, sy, 12, 1.2f, line.WithAlpha(0.35f));
  }
  // D-pad: a plus (outlined union), each arm lit on its own.
  {
    const float dx = cx - 62, dy = cy + 40, a = 25, w = 17;
    cv.Rect(dx - a - ow, dy - w / 2 - ow, 2 * a + 2 * ow, w + 2 * ow, line, 4 + ow);
    cv.Rect(dx - w / 2 - ow, dy - a - ow, w + 2 * ow, 2 * a + 2 * ow, line, 4 + ow);
    cv.Rect(dx - a, dy - w / 2, 2 * a, w, dark, 4);
    cv.Rect(dx - w / 2, dy - a, w, 2 * a, dark, 4);
    const struct {
      int xb;
      float x, y, w, h;
    } arms[] = {{pm::kDUp, dx - w / 2, dy - a, w, a - w / 2},
                {pm::kDDown, dx - w / 2, dy + w / 2, w, a - w / 2},
                {pm::kDLeft, dx - a, dy - w / 2, a - w / 2, w},
                {pm::kDRight, dx + w / 2, dy - w / 2, a - w / 2, w}};
    for (const auto& arm : arms) {
      if (on(arm.xb)) cv.Rect(arm.x, arm.y, arm.w, arm.h, green, 3);
    }
    cv.Disc(dx, dy, 3.5f, line.WithAlpha(0.4f));
  }
  // Face buttons in the 360's colours, our own letters.
  {
    const struct {
      int xb;
      uint32_t c;
      const char* l;
    } face[] = {{pm::kA, 0x5DC21E, "A"}, {pm::kB, 0xE23C2E, "B"},
                {pm::kX, 0x2B86DE, "X"}, {pm::kY, 0xF2C80F, "Y"}};
    for (const auto& f : face) {
      const float fx = cx + kAnchor[f.xb].dx, fy = cy + kAnchor[f.xb].dy;
      if (on(f.xb)) cv.Disc(fx, fy, 17, Color::Hex(0xFFFFFF, 0.45f));
      cv.Disc(fx, fy, 12.5f, Color::Hex(f.c, 0.92f));
      cv.Ring(fx, fy, 12.5f, 1.3f, line.WithAlpha(0.6f));
      cv.Text(Font::kSemibold, 14, fx, fy + 5, Color::Hex(f.xb == pm::kY ? 0x3A3000 : 0xFFFFFF),
              f.l, 0.5f);
    }
  }
  // Back / Start: small round buttons with arrows; the Guide: a ring of light.
  for (int xb : {int(pm::kBack), int(pm::kStart)}) {
    const float bx = cx + kAnchor[xb].dx, by = cy + kAnchor[xb].dy;
    cv.Disc(bx, by, 9, on(xb) ? green : dark);
    cv.Ring(bx, by, 9, 1.4f, line);
    const float s = xb == pm::kBack ? -1.0f : 1.0f;
    cv.Line(bx - 2.5f * s, by - 3.5f, bx + 3 * s, by, 1.4f, line);
    cv.Line(bx + 3 * s, by, bx - 2.5f * s, by + 3.5f, 1.4f, line);
  }
  {
    const float gx = cx + kAnchor[pm::kGuide].dx, gy = cy + kAnchor[pm::kGuide].dy;
    cv.Disc(gx, gy, 20, on(pm::kGuide) ? green : dark);
    cv.Ring(gx, gy, 20, 1.8f, line);
    cv.Ring(gx, gy, 14.5f, 3.2f, green.WithAlpha(0.9f));
    cv.Disc(gx, gy, 10, Color::Hex(0xC9CCD1));
  }
}

void MetroHome::DrawController(Canvas& cv, Page& p, float e) {
  CtrlPage& c = ctrl_;
  // Background (the game's art or the theme, dimmed) and the profile corner:
  // XPS360 bg, the backdrop system (DrawOverlays).
  cv.SetOpacity(e);
  const float dy = 30.0f * (1.0f - e);
  cv.Text(Font::kLight, 36, 153, 152 + dy, Color::Hex(0xFFFFFF), "Controller", 0, 600);
  // XPS360 gocat: "Default" = the mapping of Settings > Controller. The
  // game's name is cut (with an ellipsis), never its mapping word.
  if (c.game < 0) {
    cv.Text(Font::kSemilight, 18, 155, 180 + dy, Color::Hex(0xD0D0D0),
            "Button mapping for every game (a game can have its own)", 0, 760);
  } else {
    // XPS360 lang: the mapping word in the app language (right to left its
    // dot and spaces then sit next to the name).
    const std::string tail =
        TF("  \xC2\xB7  {}", i18n::T(c.own ? "its own mapping" : "Default mapping"));
    const float tw = Canvas::Measure(Font::kSemilight, 18, tail);
    const float nw = cv.Text(Font::kSemilight, 18, 155, 180 + dy, Color::Hex(0xD0D0D0),
                             c.title, 0, 760 - tw);
    cv.Text(Font::kSemilight, 18, 155 + nw, 180 + dy, Color::Hex(0xD0D0D0), tail);
  }
  const float pulse = 0.5f + 0.5f * float(std::sin(now_ * 5.0));
  const pm::Map def = pm::Default();
  const std::vector<CtrlSpot> spots = CtrlSpots(c.game >= 0);
  // XPS360 lang: the pad is drawn as it is in the hand, right to left too
  // (its callouts point at real buttons; Left / Right move as on the pad).
  const bool mirrored = cv.mirror();
  cv.SetMirror(false);
  // Lines first (under the pad's parts? no: over the body, under the pills).
  cv.SetTransform(Canvas::Xform{1, 1, 0, dy});
  DrawPadOutline(cv, kPadCx, kPadCy, c.live, c.focus < kBottomBase ? c.focus : -1, pulse);
  auto changed = [&](int xb) { return c.map.src[xb] != def.src[xb]; };
  for (const CtrlSpot& s : spots) {
    if (s.side == 3) continue;
    const int xb = s.id;
    const bool f = xb == c.focus;
    const float ax = kPadCx + kAnchor[xb].dx, ay = kPadCy + kAnchor[xb].dy;
    float px, py, ex, ey;  // pill edge, elbow
    if (s.side == 0) {
      px = s.x + s.w;
      py = s.y + s.h / 2;
      ex = px + 26;
      ey = py;
    } else if (s.side == 1) {
      px = s.x;
      py = s.y + s.h / 2;
      ex = px - 26;
      ey = py;
    } else {
      px = s.x + s.w / 2;
      py = s.y + s.h;
      ex = px;
      ey = py + 16;
    }
    const Color lc = f ? Color::Hex(0x8BE35E)
                     : changed(xb) ? Color::Hex(0xF5D76E, 0.85f)
                                   : Color::Hex(0xFFFFFF, 0.42f);
    const float lw = f ? 2.2f : 1.3f;
    if (f) {
      cv.Line(px, py, ex, ey, 6, Color::Hex(0x5DC21E, 0.25f));
      cv.Line(ex, ey, ax, ay, 6, Color::Hex(0x5DC21E, 0.25f));
    }
    cv.Line(px, py, ex, ey, lw, lc);
    cv.Line(ex, ey, ax, ay, lw, lc);
    cv.Disc(ax, ay, f ? 3.6f : 2.6f, lc);
  }
  // The callouts.
  for (const CtrlSpot& s : spots) {
    if (s.side == 3) continue;
    const int xb = s.id;
    const bool f = xb == c.focus;
    const bool waiting = f && c.capture;
    const bool just = now_ - c.done_t0 < 0.7 && (c.done_xb == xb || c.done_xb == -2);
    const bool chg = changed(xb);
    if (f) {
      cv.Shadow(s.x, s.y, s.w, s.h, 4, 10, Color::Hex(0x5DC21E, 0.55f + 0.3f * pulse));
      cv.Rect(s.x, s.y, s.w, s.h, theme_.tile, 4);
      cv.Stroke(s.x, s.y, s.w, s.h, 4, 1.6f, Color::Hex(0x8BE35E));
    } else {
      cv.Rect(s.x, s.y, s.w, s.h, Color::Hex(0x1A1C1F, 0.84f), 4);
      cv.Stroke(s.x, s.y, s.w, s.h, 4, 1.0f,
                chg ? Color::Hex(0xF5D76E, 0.9f) : Color::Hex(0xFFFFFF, 0.16f));
    }
    if (just) {
      const float k = 1.0f - float((now_ - c.done_t0) / 0.7);
      cv.Rect(s.x, s.y, s.w, s.h, Color::Hex(0xFFFFFF, 0.35f * k), 4);
    }
    // A changed one: a gold bar on the controller's side.
    if (chg && !f) {
      const float bx = s.side == 0 ? s.x + s.w - 4 : s.side == 1 ? s.x : s.x;
      if (s.side == 2) {
        cv.Rect(s.x + 4, s.y + s.h - 3, s.w - 8, 3, Color::Hex(0xF5D76E), 1.5f);
      } else {
        cv.Rect(bx, s.y + 4, 4, s.h - 8, Color::Hex(0xF5D76E), 2);
      }
    }
    const Color ink = Color::Hex(chg && !f ? 0xF8E7A6 : 0xFFFFFF);
    const float ty = s.y + s.h / 2 + 6;
    if (waiting) {
      const float a = 0.55f + 0.45f * float(std::sin(now_ * 8.0));
      const int left = std::max(1, int(std::ceil(6.0 - (now_ - c.capture_t0))));
      cv.Text(Font::kSemibold, 15, s.x + s.w / 2, ty, Color::Hex(0xFFFFFF, a),
              TF("Press a button\xE2\x80\xA6 {}", left), 0.5f, s.w - 16);
      continue;
    }
    // The Xbox input (face buttons as their coloured letter) and the PS5
    // button it is on (at the controller's side of the callout).
    const bool face = xb <= pm::kY;
    std::string name = pm::XbName(xb);
    float glyph_x, name_x, align;
    if (s.side == 0) {
      glyph_x = s.x + s.w - 24;
      name_x = s.x + 12;
      align = 0;
    } else if (s.side == 1) {
      glyph_x = s.x + 24;
      name_x = s.x + s.w - 12;
      align = 1;
    } else {
      glyph_x = s.x + s.w - 22;
      name_x = s.x + 12;
      align = 0;
    }
    if (face) {
      // "(A) button": the 360's coloured letter, then the word.
      static constexpr uint32_t kFace[4] = {0x5DC21E, 0xE23C2E, 0x2B86DE, 0xF2C80F};
      const float ww = Canvas::Measure(Font::kSemilight, 16, "button");
      const float fx = s.side == 1 ? name_x - ww - 17 : name_x + 11;
      cv.Disc(fx, s.y + s.h / 2, 11, Color::Hex(kFace[xb]));
      cv.Text(Font::kSemibold, 13, fx, s.y + s.h / 2 + 4.5f,
              Color::Hex(xb == pm::kY ? 0x3A3000 : 0xFFFFFF), name, 0.5f);
      name = "button";
      if (s.side != 1) name_x += 28;
    }
    cv.Text(Font::kSemilight, 16, name_x, ty, ink, name, align, s.w - 70);
    DrawPsSource(cv, c.map.src[xb], glyph_x, s.y + s.h / 2, 24, 1.0f);
  }
  // The bottom row.
  for (const CtrlSpot& s : spots) {
    if (s.side != 3) continue;
    const bool f = s.id == c.focus;
    if (f) {
      cv.Shadow(s.x + 2, s.y + 4, s.w, s.h, 3, 6, Color::Hex(0x000000, 0.45f));
      cv.Rect(s.x, s.y, s.w, s.h, theme_.tile, 3);
    } else {
      cv.Rect(s.x, s.y, s.w, s.h, Color::Hex(0x505052, 0.82f), 3);
    }
    const float ty = s.y + s.h / 2 + 6.5f;
    const Color ink = Color::Hex(0xFFFFFF);
    switch (s.id - kBottomBase) {
      case kBtnMode: {
        // Two halves: Default | This game, the one in use lit.
        const float hw = s.w / 2;
        for (int k = 0; k < 2; ++k) {
          const bool used = (k == 1) == c.own;
          if (used) {
            cv.Rect(s.x + k * hw + 3, s.y + 3, hw - 6, s.h - 6,
                    f ? Color::Hex(0xFFFFFF, 0.92f) : Color::Hex(0x108710), 2);
          }
          cv.Text(Font::kSemilight, 15, s.x + k * hw + hw / 2, ty - 0.5f,
                  used && f ? Color::Hex(0x0C5A0C) : Color::Hex(0xFFFFFF, used ? 1.0f : 0.6f),
                  k ? "This game" : "Default", 0.5f, hw - 8);
        }
        break;
      }
      case kBtnSticks:
        cv.Text(Font::kSemilight, 17, s.x + s.w / 2, ty, ink,
                c.map.flags & pm::kSwapSticks ? "Sticks: swapped" : "Sticks: normal", 0.5f,
                s.w - 16);
        break;
      case kBtnInvert:
        cv.Text(Font::kSemilight, 17, s.x + s.w / 2, ty, ink,
                TF("Invert Y: {}", i18n::T(InvertName(c.map.flags))), 0.5f, s.w - 16);
        break;
      case kBtnFeel:
        cv.Text(Font::kSemilight, 17, s.x + s.w / 2, ty, ink, "Rumble and triggers", 0.5f,
                s.w - 16);
        break;
      case kBtnReset: {
        const bool is_def = pm::IsDefault(c.map);
        cv.Text(Font::kSemilight, 17, s.x + s.w / 2, ty, ink.WithAlpha(is_def ? 0.6f : 1.0f),
                "Reset to default", 0.5f, s.w - 16);
        break;
      }
      default:
        break;
    }
  }
  cv.ResetTransform();
  cv.SetMirror(mirrored);  // XPS360 lang
  cv.SetOpacity(1.0f);
}

// ------------------------------------------------------------ search tab
// XPS360 ctrl: the search tab at home's left edge is a real button: left
// from the leftmost tiles focuses it, Cross (or Options anywhere on home)
// goes to the games and opens the search keyboard.
void MetroHome::SearchFromHome() {
  if (games_.empty()) {
    ShowMessage("Search", "No games to search yet.");
    return;
  }
  if (search_focus_) {
    search_focus_ = false;
    search_t0_ = now_;
  }
  if (lib_mode_ != 0 && lib_mode_ != 3) SetLibMode(0);
  XELOGI("XPS360 ctrl: search from home");
  GoPivot(kGames, 1, false);
  // The keyboard comes once the games are in (never over home's tiles).
  search_pending_ = true;
}
