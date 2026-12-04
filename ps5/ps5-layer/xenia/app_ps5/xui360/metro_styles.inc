// XPS360 ui7: the search keyboard (games view), the NXE (2008, U9) and
// Blades (2005, U10) dashboard styles and the theme parallax layers. Part of
// metro_home.cc (MetroHome members; included at its end, inside its
// anonymous namespace). All drawing is our own: no Microsoft art except the
// console's own system-update wallpapers / theme layers read at run time.

// ------------------------------------------------------------ search keyboard
// 360-style on-screen keyboard: digits, three letter rows, then Space /
// Delete / Clear / Done. Cross types, Circle deletes (with nothing typed it
// closes), Triangle = space, R2 or Options = Done. Every change filters the
// library live (lib_mode_ 3, RebuildOrder).
namespace {
constexpr const char* kKbRows[4] = {"1234567890", "qwertyuiop", "asdfghjkl'",
                                    "zxcvbnm-:."};
constexpr const char* kKbSpecial[4] = {"Space", "Delete", "Clear", "Done"};
constexpr int kKbCols = 10, kKbMaxLen = 32;
int KbKey(int col) { return std::clamp(col * 4 / kKbCols, 0, 3); }
int KbColOfKey(int key) { return std::clamp(key * kKbCols / 4 + 1, 0, kKbCols - 1); }
}  // namespace

void MetroHome::OpenKeyboard() {
  if (pivot_ != kGames || kb_open_) return;
  kb_mode_ = 0;  // XPS360 ui9: search (text mode: OpenTextKeyboard)
  kb_open_ = true;
  kb_closing_ = false;
  kb_t0_ = now_;
  kb_row_ = 1;
  kb_col_ = 0;
  kb_rt_ = true;  // a held R2 does not close it at once
  kb_held_ = -1;
  search_from_ = lib_mode_ == 3 ? search_from_ : FocusGame();
  if (lib_mode_ != 3) search_.clear();
  Feedback(sound::Cue::kSelect);
  XELOGI("XPS360 ui7: search keyboard open ('{}')", search_);
}

void MetroHome::CloseKeyboard(bool keep) {
  if (!kb_open_ || kb_closing_) return;
  kb_closing_ = true;
  kb_t0_ = now_;
  if (!keep || search_.empty()) {
    search_.clear();
    lib_mode_ = 0;
    RebuildOrder(search_from_);
    Feedback(sound::Cue::kBack);
  } else {
    Feedback(sound::Cue::kSelect);
  }
  XELOGI("XPS360 ui7: search '{}' {} ({} games shown)", search_,
         keep && !search_.empty() ? "kept" : "closed", order_.size());
}

void MetroHome::SearchChanged() {
  lib_mode_ = 3;
  RebuildOrder(-1);  // the best match first
  covers_.x = covers_.target = 0;
  covers_.v = 0;
}

void MetroHome::KeyboardInput(uint16_t buttons, uint16_t pressed, int lx, int ly,
                              float dt, bool go_pressed) {
  using namespace xe::hid;
  if (kb_closing_) return;
  const bool left = (buttons & X_INPUT_GAMEPAD_DPAD_LEFT) || lx < -20000;
  const bool right = (buttons & X_INPUT_GAMEPAD_DPAD_RIGHT) || lx > 20000;
  const bool up = (buttons & X_INPUT_GAMEPAD_DPAD_UP) || ly > 20000;
  const bool down = (buttons & X_INPUT_GAMEPAD_DPAD_DOWN) || ly < -20000;
  const int hdir = left == right ? 0 : (left ? -1 : 1);
  const int vdir = up == down ? 0 : (up ? -1 : 1);
  auto step = [&] {
    if (vdir) {
      kb_row_ = (kb_row_ + vdir + 5) % 5;
    } else if (hdir) {
      if (kb_row_ < 4) {
        kb_col_ = (kb_col_ + hdir + kKbCols) % kKbCols;
      } else {
        kb_col_ = KbColOfKey((KbKey(kb_col_) + hdir + 4) % 4);
      }
    }
    Feedback(sound::Cue::kMove);
  };
  const int combined = hdir * 4 + vdir;
  if (combined != kb_held_) {
    kb_held_ = combined;
    kb_repeat_ = 0.38f;
    if (combined) step();
  } else if (combined) {
    kb_repeat_ -= dt;
    if (kb_repeat_ <= 0) {
      kb_repeat_ = 0.09f;
      step();
    }
  }
  // XPS360 ui9: text mode types into kb_text_ (capitals with Square).
  const bool text_mode = kb_mode_ == 1;
  std::string& field = text_mode ? kb_text_ : search_;
  const int max_len = text_mode ? kb_max_ : kKbMaxLen;
  auto pop = [&] {  // a whole UTF-8 character
    while (!field.empty() && (uint8_t(field.back()) & 0xC0) == 0x80) field.pop_back();
    if (!field.empty()) field.pop_back();
  };
  auto add = [&](char c) {
    if (int(field.size()) >= max_len) return false;
    if (c == ' ' && (field.empty() || field.back() == ' ')) return false;
    if (text_mode && kb_caps_ && c >= 'a' && c <= 'z') {
      c = char(c - 'a' + 'A');
      if (field.empty()) kb_caps_ = false;  // the first letter: a capital, then small
    }
    field += c;
    return true;
  };
  bool changed = false;
  const bool r2 = trig_r_ && !kb_rt_;
  kb_rt_ = trig_r_;
  if (text_mode && (pressed & X_INPUT_GAMEPAD_X)) {
    kb_caps_ = !kb_caps_;
    Feedback(sound::Cue::kMove);
  }
  if ((pressed & X_INPUT_GAMEPAD_START) || r2) {
    if (text_mode) CloseTextKeyboard(true);
    else CloseKeyboard(true);
    return;
  }
  if (pressed & X_INPUT_GAMEPAD_B) {
    if (field.empty()) {
      if (text_mode) CloseTextKeyboard(false);
      else CloseKeyboard(false);
      return;
    }
    pop();
    changed = true;
    Feedback(sound::Cue::kBack);
  }
  if (pressed & X_INPUT_GAMEPAD_Y) {
    changed |= add(' ');
    Feedback(sound::Cue::kMove);
  }
  if (go_pressed && (pressed & X_INPUT_GAMEPAD_A)) {
    if (kb_row_ < 4) {
      changed |= add(kKbRows[kb_row_][std::clamp(kb_col_, 0, kKbCols - 1)]);
      Feedback(sound::Cue::kMove);
    } else {
      switch (KbKey(kb_col_)) {
        case 0:
          changed |= add(' ');
          Feedback(sound::Cue::kMove);
          break;
        case 1:
          if (!search_.empty()) {
            pop();
            changed = true;
          }
          Feedback(sound::Cue::kBack);
          break;
        case 2:
          changed = !field.empty();
          field.clear();
          Feedback(sound::Cue::kBack);
          break;
        default:
          if (text_mode) CloseTextKeyboard(true);  // XPS360 ui9
          else CloseKeyboard(true);
          return;
      }
    }
  }
  if (changed && !text_mode) SearchChanged();
}

// The library shrinks up out of the keyboard's way (k = how open).
Canvas::Xform MetroHome::KeyboardXform() const {
  Canvas::Xform x;
  const float k = kb_e_;
  if (k <= 0.0f || kb_mode_ != 0) return x;  // ui9: text mode: no library
  // XPS360 dx: a little higher and smaller - the keyboard moved up too.
  const float s = 1.0f - 0.44f * k;
  x.sx = x.sy = s;
  x.tx = lib_.x0 - lib_.x0 * s;
  x.ty = (lib_.centre_y - 205.0f * k) - lib_.centre_y * s;
  return x;
}

void MetroHome::DrawKeyboard(Canvas& cv, float e) {
  if (e <= 0.003f) return;
  // XPS360 lang: the keyboard keeps its own layout in a right-to-left
  // language (its keys are Latin; the pad's Left / Right are not swapped).
  struct MirrorBack {
    Canvas& c;
    bool was;
    ~MirrorBack() { c.SetMirror(was); }
  } mirror_back{cv, cv.mirror()};
  cv.SetMirror(false);
  const float dy = 40.0f * (1.0f - e);
  cv.SetOpacity(e);
  // XPS360 dx: 40 px higher (was 364): clear space above the button hints
  // (y 649-671; the panel's shadow reached them).
  const float px = 240, py = 324 + dy, pw = 800, ph = 280;
  cv.Shadow(px + 4, py + 8, pw, ph, 6, 14, Color::Hex(0x000000, 0.5f));
  const Color panel[4] = {Color::Hex(0x2A2A2C, 0.95f), Color::Hex(0x2A2A2C, 0.95f),
                          Color::Hex(0x111112, 0.96f), Color::Hex(0x111112, 0.96f)};
  cv.Rect(px, py, pw, ph, panel, 6);
  const bool text_mode = kb_mode_ == 1;  // XPS360 ui9
  const std::string& field = text_mode ? kb_text_ : search_;
  cv.Text(Font::kSemilight, 20, px + 24, py + 28, Color::Hex(0xFFFFFF),
          text_mode ? kb_title_ : std::string("Search games"));
  if (text_mode) {
    cv.Text(Font::kSemilight, 17, px + pw - 24, py + 28, Color::Hex(0xBEBEBE),
            kb_caps_ ? TF("{} / {}   ·   CAPITALS", kb_text_.size(), kb_max_)
                     : TF("{} / {}", kb_text_.size(), kb_max_),
            1.0f);
  } else {
    const std::string n = search_.empty()     ? TF("{} games", games_.size())
                          : order_.size() == 1 ? std::string("1 game")
                                               : TF("{} games", order_.size());
    cv.Text(Font::kSemilight, 17, px + pw - 24, py + 28,
            order_.empty() ? Color::Hex(0xFF9C8A) : Color::Hex(0xBEBEBE), n, 1.0f);
  }
  // The text field: white, dark text, a blinking green cursor.
  const float fx = px + 24, fy = py + 38, fw = pw - 48, fh = 36;
  cv.Rect(fx, fy, fw, fh, Color::Hex(0xFFFFFF), 2);
  std::string shown = field;  // ui9
  while (!shown.empty() && Canvas::Measure(Font::kSemilight, 22, shown) > fw - 30) {
    shown.erase(0, 1);  // the end shows when it is long
  }
  float tw = 0;
  if (shown.empty()) {
    cv.Text(Font::kSemilight, 20, fx + 12, fy + 25, Color::Hex(0x8A8A8A),
            text_mode ? "Type a gamertag" : "Type a game's name");
  } else {
    tw = cv.Text(Font::kSemilight, 22, fx + 12, fy + 26, Color::Hex(0x1A1A1A), shown);
  }
  if (std::fmod(now_, 1.0) < 0.6) {
    cv.Rect(fx + 13 + tw, fy + 7, 2, fh - 14, theme_.tile);
  }
  // Keys.
  const float kx = fx, ky = py + 82, pitch = fw / kKbCols, kh = 34, rowp = 38;
  auto key = [&](float x, float y, float w, const std::string& label, bool f, float size) {
    if (f) {
      const float g = 3;
      cv.Shadow(x - g + 2, y - g + 4, w + 2 * g, kh + 2 * g, 0, 5, Color::Hex(0x000000, 0.55f));
      cv.Rect(x - g, y - g, w + 2 * g, kh + 2 * g, theme_.tile);
      const Color sheen[4] = {Color::Hex(0xFFFFFF, 0.22f), Color::Hex(0xFFFFFF, 0.05f),
                              Color::Hex(0xFFFFFF, 0.0f), Color::Hex(0xFFFFFF, 0.05f)};
      cv.Rect(x - g, y - g, w + 2 * g, kh + 2 * g, sheen);
    } else {
      cv.Rect(x, y, w, kh, Color::Hex(0x434345));
    }
    cv.Text(Font::kSemilight, size, x + w / 2, y + kh / 2 + size * 0.36f,
            Color::Hex(0xFFFFFF, f ? 1.0f : 0.92f), label, 0.5f);
  };
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < kKbCols; ++c) {
      const bool f = kb_row_ == r && kb_col_ == c;
      if (f) continue;  // drawn last (over its neighbours)
      key(kx + c * pitch + 2, ky + r * rowp, pitch - 4,
          std::string(1, text_mode && kb_caps_ ? char(std::toupper(uint8_t(kKbRows[r][c])))
                                               : kKbRows[r][c]),
          false, 22);  // ui9: capitals
    }
  }
  const float sw = fw / 4;
  for (int k = 0; k < 4; ++k) {
    if (kb_row_ == 4 && KbKey(kb_col_) == k) continue;
    key(kx + k * sw + 2, ky + 4 * rowp, sw - 4, kKbSpecial[k], false, 18);
  }
  if (kb_row_ < 4) {
    key(kx + kb_col_ * pitch + 2, ky + kb_row_ * rowp, pitch - 4,
        std::string(1, text_mode && kb_caps_
                           ? char(std::toupper(uint8_t(kKbRows[kb_row_][kb_col_])))
                           : kKbRows[kb_row_][kb_col_]),
        true, 24);  // ui9
  } else {
    const int k = KbKey(kb_col_);
    key(kx + k * sw + 2, ky + 4 * rowp, sw - 4, kKbSpecial[k], true, 19);
  }
  cv.SetOpacity(1.0f);
}

// ------------------------------------------------------------ styles
void MetroHome::LoadStyle() {
  std::string s = cvars::ps5_ui_style;
  if (s.empty()) {
    s = launcher::Trim(launcher::ReadSmallFile("/data/xps360/launcher/style.txt"));
  }
  SetStyle(s == "nxe" ? kStyleNxe : s == "blades" ? kStyleBlades : kStyleMetro, false);
}

void MetroHome::SetStyle(int style, bool save) {
  style = std::clamp(style, 0, 2);
  if (save && style == style_) return;
  style_ = style;
  style_t0_ = save ? now_ : -100;
  // The focus must be on something the new style shows.
  for (int p : {int(kHome), int(kSettings)}) {
    const std::vector<int> tiles = RowTiles(p);
    if (style_ != kStyleMetro &&
        std::find(tiles.begin(), tiles.end(), focus_[p]) == tiles.end() && !tiles.empty()) {
      focus_[p] = p == kHome ? kHero : tiles.front();
    }
    row_[p].x = row_[p].target = float(RowIndex(p));
    row_[p].v = 0;
  }
  if (style_ == kStyleMetro && grow_[kHome].size() == kHomeTiles) {
    for (auto& g : grow_[kHome]) g.Set(0.0f);
    grow_[kHome][std::clamp(focus_[kHome], 0, int(kHomeTiles) - 1)].Set(1.0f);
  }
  chan_.x = chan_.target = float(pivot_);
  chan_.v = 0;
  blade_.Set(float(pivot_));
  tr_ = Transition();
  static const char* const kNames[3] = {"metro", "nxe", "blades"};
  if (save) {
    std::thread([text = std::string(kNames[style_]) + "\n"] {
      launcher::WriteSmallFile("/data/xps360/launcher/style.txt", text);
    }).detach();
  }
  XELOGI("XPS360 ui7: dashboard style {}", kNames[style_]);
}

// NXE cards / Blades rows of a pivot: home tile ids, or the 8 settings.
std::vector<int> MetroHome::RowTiles(int pivot) const {
  std::vector<int> t;
  if (pivot == kSettings) {
    for (int i = 0; i < 8; ++i) t.push_back(i);
  } else if (pivot == kHome) {
    const bool blades = style_ == kStyleBlades;
    if (!blades) t.push_back(kHero);
    if (HomeGame(kWideA) >= 0) t.push_back(kWideA);
    if (HomeGame(kWideB) >= 0) t.push_back(kWideB);
    for (int k : {int(kPins), int(kRecent), int(kMyGames)}) t.push_back(k);
    if (!blades) t.push_back(kSettingsTile);
    t.push_back(kAddGames);
    if (blades) t.push_back(kHero);  // the "Play" pill at the bottom
  }
  return t;
}

int MetroHome::RowIndex(int pivot) const {
  const std::vector<int> t = RowTiles(pivot);
  for (size_t i = 0; i < t.size(); ++i) {
    if (t[i] == focus_[pivot]) return int(i);
  }
  return 0;
}

void MetroHome::StyleMove(int dx, int dy) {
  const bool nxe = style_ == kStyleNxe;
  // NXE: up / down = the channel above / below; Blades: left / right = the
  // next blade.
  const int pivot_step = nxe ? -dy : dx;
  const int along = nxe ? dx : dy;
  if (pivot_step) {
    const int to = pivot_ + pivot_step;
    if (to >= 0 && to < kPivots) GoPivot(to, pivot_step, false);
    return;
  }
  if (!along) return;
  if (pivot_ == kGames) {
    const int next = focus_[kGames] + along;
    if (next >= 0 && next < int(order_.size())) SetGameFocus(next, true);
    return;
  }
  const std::vector<int> tiles = RowTiles(pivot_);
  const int next = RowIndex(pivot_) + along;
  if (next < 0 || next >= int(tiles.size())) return;
  focus_[pivot_] = tiles[next];
  row_[pivot_].target = float(next);
  Feedback(sound::Cue::kMove);
}

std::string MetroHome::TileLabel(int pivot, int tile) const {
  if (pivot == kSettings) return kSettingNames[tile & 7];
  const int game = tile == kHero ? HeroFor() : HomeGame(tile);
  switch (tile) {
    case kHero:
      if (game < 0) return "No games";
      return game == play_index_ ? TF("Continue {}", Title(game)) : TF("Play {}", Title(game));
    case kWideA:
    case kWideB:
      return Title(game);
    case kPins:
      return "My Pins";
    case kRecent:
      return "Recent";
    case kMyGames:
      return "My Games";
    case kSettingsTile:
      return "Settings";
    case kAddGames:
      return "Add Games";
    default:
      return "";
  }
}

int MetroHome::TileIcon(int pivot, int tile) const {
  if (pivot == kSettings) return 10 + (tile & 7);
  switch (tile) {
    case kPins: return 1;
    case kRecent: return 2;
    case kMyGames: return 3;
    case kSettingsTile: return 4;
    case kAddGames: return 5;
    default: return 100;
  }
}

// ------------------------------------------------------------ NXE (U9)
// UI-REFERENCE.md section 3 (NXE 2008 at 1280x720): channel labels at x 96
// (current ~40 px, the ones above smaller and fading), the focused card 420 x
// 320 at (96, 248), the next ones receding to the right on a rising line, a
// floor reflection, "2 of 8" at (96, 587). The library already is NXE's
// cover flow; the background = the NXE sky + floor + orb (the library's).
namespace {
struct NxeSlot {
  float x, top, w, h;
};
constexpr NxeSlot kNxeSlots[] = {{96, 248, 420, 320},  {516, 283, 311, 236},
                                 {827, 302, 183, 188}, {1010, 316, 122, 154},
                                 {1132, 326, 86, 132}, {1218, 333, 62, 117},
                                 {1280, 338, 44, 108}};
constexpr int kNxeSlotCount = int(sizeof(kNxeSlots) / sizeof(kNxeSlots[0]));
const char* const kChannelNames[3] = {"Home", "Game Library", "System Settings"};
}  // namespace

void MetroHome::DrawNxeChannels(Canvas& cv, float opacity) {
  // Top to bottom: System Settings, Game Library, Home - the current one
  // big and white, the ones above it smaller and fading, as NXE's list.
  // ui8 (user): on the Game Library the covers stand higher than the home /
  // settings cards: the names move up there (clean space above the covers,
  // as the coverflow target), and the neighbours are small, faded labels in
  // their real order - never a second title.
  const float games_k = std::max(0.0f, 1.0f - std::fabs(chan_.x - float(kGames)));
  const float base = 205.0f - 57.0f * games_k;
  for (int p = 0; p < kPivots; ++p) {
    const float s = float(p) - chan_.x;  // 0 = current, 1 = the one above
    if (s < -0.6f || s > 2.6f) continue;
    float y, size, a;
    if (s >= 0) {
      const float k = std::min(s, 2.0f);
      y = s <= 1 ? base - 44 * k : base - 44 - 26 * (k - 1);
      size = s <= 1 ? 40 - 19 * k : 21 - 3 * (k - 1);
      a = s <= 1 ? 1.0f - 0.58f * k : 0.42f - 0.22f * (k - 1);
      if (s > 2) a *= std::max(0.0f, 1.0f - (s - 2) * 1.7f);
      // ui8 (user): no channel name above the Game Library's title at all.
      if (s > 0.05f) a *= 1.0f - games_k;
    } else {
      y = base - 60 * s;
      size = 40;
      a = std::max(0.0f, 1.0f + s * 1.7f);
    }
    std::string name = kChannelNames[p];
    if (p == kGames) {
      name = lib_mode_ == 1 ? "My Pins" : lib_mode_ == 2 ? "Recent"
             : lib_mode_ == 3 ? "Search" : "Game Library";
    }
    cv.SetOpacity(opacity * a);
    cv.Text(Font::kSemilight, size, 97, y + 1.5f, Color::Hex(0x000000, 0.35f), name, 0, 0, 3.0f);
    const float w = cv.Text(Font::kSemilight, size, 96, y, Color::Hex(0xFFFFFF), name);
    if (p == kGames && std::fabs(s) < 0.5f) {
      std::string by = lib_mode_ == 3 ? "\"" + search_ + "\""
                       : lib_mode_ == 2 || sort_ == 1 ? "by last played" : "by name";
      cv.Text(Font::kSemilight, 18, 96 + w + 14, y, Color::Hex(0xFFFFFF, 0.85f), by);
    }
  }
  cv.SetOpacity(1.0f);
}

void MetroHome::DrawNxeCard(Canvas& cv, int pivot, int tile, float x, float y,
                            float w, float h, float a) {
  if (a <= 0.003f || w < 1 || h < 1) return;
  const float base = cv.opacity();
  const int game = pivot == kHome ? (tile == kHero ? HeroFor() : HomeGame(tile)) : -1;
  // Reflection on the floor (under the card, outside its transform).
  cv.SetOpacity(base * a);
  {
    const Color rc[4] = {Color::Hex(0xB5D82A, 0.22f), Color::Hex(0xB5D82A, 0.22f),
                         Color::Hex(0xB5D82A, 0.0f), Color::Hex(0xB5D82A, 0.0f)};
    cv.Rect(x, y + h + 2, w, h * 0.28f, rc);
  }
  cv.Shadow(x + 2, y + 6, w, h, 2, 8, Color::Hex(0x203018, 0.30f));
  cv.SetTransform(Canvas::MapRect(0, 0, 420, 320, x, y, w, h));
  // XPS360 go3: art that just arrived cross-fades (0.2 s) over the lime card
  // instead of snapping a black card in.
  float pf = 0.0f;  // the picture's share
  const ArtTex* pic_at = nullptr;
  TextureId pic_tex = kAnyTexture;
  if (game >= 0) {
    pic_tex = Art(game, art::Kind::kBackground, &pic_at);
    if (pic_tex == kAnyTexture) pic_tex = Art(game, art::Kind::kBoxart, &pic_at);
    if (pic_tex != kAnyTexture) {
      pf = pic_at ? anim::Progress(now_, pic_at->arrived, 0, 0.2) : 1.0f;
    }
  }
  const bool picture = pf > 0.0f;
  if (pf < 1.0f) {
    // The 2008 lime card: a bright top fading to deep green, bokeh rings.
    const Color face[4] = {Color::Hex(0xE2F25A), Color::Hex(0xC4E43A), Color::Hex(0x5E8E0C),
                           Color::Hex(0x79A812)};
    cv.Rect(0, 0, 420, 320, face, 3);
    struct Bokeh {
      float x, y, r;
    };
    static constexpr Bokeh kBokeh[] = {{70, 250, 34}, {70, 250, 22}, {360, 70, 46},
                                       {360, 70, 30}, {250, 290, 18}, {150, 60, 12},
                                       {300, 200, 26}, {40, 120, 10}};
    for (const Bokeh& k : kBokeh) cv.Ring(k.x, k.y, k.r, 3, Color::Hex(0xFFFFFF, 0.10f));
    cv.Disc(330, 250, 8, Color::Hex(0xFFFFFF, 0.10f));
    cv.Disc(120, 190, 5, Color::Hex(0xFFFFFF, 0.12f));
    if (game >= 0 && game < int(icons_.size()) && icons_[game] != kAnyTexture) {
      cv.Image(icons_[game], 210 - 48, 140 - 48, 96, 96, 6);
    } else {
      DrawSystemIcon(cv, TileIcon(pivot, tile), 210, 138, 116);
    }
  }
  if (picture) {
    const float op = cv.opacity();
    cv.SetOpacity(op * pf);
    cv.Rect(0, 0, 420, 320, Color::Hex(0x000000));
    DrawPicture(cv, pic_tex, pic_at, 0, 0, 420, 320, 1.0f);
    cv.SetOpacity(op);
  }
  // The gloss along the top and a darker foot (the NXE card's bevel).
  const Color gloss[4] = {Color::Hex(0xFFFFFF, 0.30f), Color::Hex(0xFFFFFF, 0.18f),
                          Color::Hex(0xFFFFFF, 0.0f), Color::Hex(0xFFFFFF, 0.0f)};
  cv.Rect(0, 0, 420, 120, gloss, 3);
  const Color foot[4] = {Color::Hex(0x000000, 0.0f), Color::Hex(0x000000, 0.0f),
                         Color::Hex(0x000000, 0.28f + 0.34f * pf),
                         Color::Hex(0x000000, 0.28f + 0.34f * pf)};
  cv.Rect(0, 220, 420, 100, foot);
  const std::string label = TileLabel(pivot, tile);
  cv.Text(Font::kSemilight, 30, 23, 297, Color::Hex(0x000000, 0.35f), label, 0, 380, 3.0f);
  cv.Text(Font::kSemilight, 30, 22, 295, Color::Hex(0xFFFFFF), label, 0, 380);
  cv.Stroke(0, 0, 420, 320, 3, 1.0f, Color::Hex(0xFFFFFF, 0.35f));
  cv.ResetTransform();
  cv.SetOpacity(base);
}

void MetroHome::DrawNxeRow(Canvas& cv, int pivot, float opacity) {
  if (opacity <= 0.003f) return;
  const std::vector<int> tiles = RowTiles(pivot);
  const float pos = row_[pivot].x;
  struct Pose {
    int tile;
    float d, x, y, w, h, a;
  };
  std::vector<Pose> poses;
  for (int i = 0; i < int(tiles.size()); ++i) {
    const float d = float(i) - pos;
    if (d < -1.0f || d > kNxeSlotCount - 1.0f) continue;
    NxeSlot s;
    float a = 1.0f;
    if (d < 0) {
      const float f = -d;
      s = kNxeSlots[0];
      s.x -= 540.0f * f;
      a = std::max(0.0f, 1.0f - f * 3.0f);
    } else {
      const int k = int(d);
      const float f = d - float(k);
      const NxeSlot& p0 = kNxeSlots[k];
      const NxeSlot& p1 = kNxeSlots[std::min(k + 1, kNxeSlotCount - 1)];
      s = {p0.x + (p1.x - p0.x) * f, p0.top + (p1.top - p0.top) * f,
           p0.w + (p1.w - p0.w) * f, p0.h + (p1.h - p0.h) * f};
      // The far cards dim a little (NXE: they recede into the haze).
      a = 1.0f - 0.08f * std::min(d, 5.0f);
    }
    poses.push_back({tiles[i], d, s.x, s.top, s.w, s.h, a});
  }
  std::sort(poses.begin(), poses.end(),
            [](const Pose& a, const Pose& b) { return std::fabs(a.d) > std::fabs(b.d); });
  cv.SetOpacity(opacity);
  for (const Pose& p : poses) {
    // The focused card presses in while its game starts.
    float x = p.x, y = p.y, w = p.w, h = p.h;
    if (!start_key_.empty() && std::fabs(p.d) < 0.5f && pivot == start_pivot_) {
      const double t = now_ - start_t0_;
      const float k = t < 0.08 ? 1.0f - 0.03f * float(t / 0.08)
                                : 0.97f + 0.03f * anim::Progress(now_, start_t0_, 0.08, 0.16);
      x += w * 0.5f * (1 - k);
      y += h * 0.5f * (1 - k);
      w *= k;
      h *= k;
    }
    DrawNxeCard(cv, pivot, p.tile, x, y, w, h, p.a);
  }
  cv.SetOpacity(opacity);
  const std::string count = TF("{} of {}", RowIndex(pivot) + 1, tiles.size());
  cv.Text(Font::kSemilight, 19, 96, 592, Color::Hex(0x4A565B), count);
  cv.SetOpacity(1.0f);
}

void MetroHome::DrawNxe(Canvas& cv) {
  const bool leaving = tr_.from >= 0 && now_ < tr_.in_at;
  const int page = leaving ? tr_.from : pivot_;
  shown_page_ = page;
  DrawLibraryBackground(cv, 1.0f);
  DrawProfile(cv);
  if (DetailsCovers()) return;  // XPS360 bg: drawn while Game Info fades in
  // Channel change: the cards dip out in 70 ms, the new ones are back by
  // ~170 ms (UI-REFERENCE.md NXE animation).
  float a = 1.0f;
  if (tr_.from >= 0) {
    a = leaving ? 1.0f - anim::Progress(now_, tr_.t0, 0, 0.07)
                : 0.12f + 0.88f * anim::Apply(Ease::kQuadOut,
                                              anim::Progress(now_, tr_.in_at, 0, 0.10));
  }
  DrawNxeChannels(cv, 1.0f);
  if (page == kGames) {
    cv.SetTransform(KeyboardXform());
    DrawLibrary(cv, a, 0, 1.0f);
    cv.ResetTransform();
    if (games_.empty()) {
      cv.Text(Font::kSemilight, 20, 96, 330, Color::Hex(0x2E3A3D),
              scan_error_.empty() ? "No games yet. Copy them to /data/xps360/games."
                                  : scan_error_,
              0, 1000);
    }
  } else {
    DrawNxeRow(cv, page, a);
  }
}

// ------------------------------------------------------------ Blades (U10)
// UI-REFERENCE.md section 2: the current blade fills the middle, the earlier
// ones stack as silver tabs on the left, the later ones on the right,
// lowercase names turned 90 degrees; a gamer card, an icon list with thin
// lines, a description panel, a pill button at the bottom. Turning to the
// next blade: the blade folds into its tab while the next one swings open
// (0.38 s). Everything drawn here (no Microsoft art).
namespace {
struct BladeLook {
  const char* tab;
  const char* title;
  uint32_t top, mid, bottom;
};
constexpr BladeLook kBlades[3] = {
    {"home", "Home", 0xF6A436, 0xE07E14, 0x9A4A06},
    {"games", "Games", 0x7AD35E, 0x45B034, 0x1F6E18},
    {"system", "System", 0xA391DE, 0x7660C2, 0x3E2D7E},
};
constexpr float kTabW = 48, kTabStep = 52, kBladeL = 24, kBladeR = 1256;
struct BRect {
  float x, y, w, h;
};
// Blade |i|'s rectangle when blade |c| is open.
BRect BladeRect(int i, int c) {
  const int n = 3;
  if (i < c) return {kBladeL + i * kTabStep, 64, kTabW, 592};
  if (i > c) return {kBladeR - (n - i) * kTabStep + (kTabStep - kTabW), 64, kTabW, 592};
  const float l = kBladeL + c * kTabStep, r = kBladeR - (n - 1 - c) * kTabStep;
  return {l, 30, r - l, 660};
}
}  // namespace

void MetroHome::DrawBladeTab(Canvas& cv, int i, float x, float y, float w, float h) {
  cv.Shadow(x + 3, y + 5, w, h, 22, 6, Color::Hex(0x000000, 0.25f));
  const Color silver[4] = {Color::Hex(0xFAFAFA), Color::Hex(0xB4B4B4), Color::Hex(0x8E8E8E),
                           Color::Hex(0xE2E2E2)};
  cv.Rect(x, y, w, h, silver, std::min(22.0f, w * 0.45f));
  const BladeLook& L = kBlades[i];
  // A strip of the blade's own colour on its inner edge.
  const bool left = x + w * 0.5f < 640;
  cv.Rect(left ? x + w - 7 : x + 1, y + 26, 6, h - 52, Color::Hex(L.mid, 0.85f), 3);
  cv.Stroke(x, y, w, h, std::min(22.0f, w * 0.45f), 1.0f, Color::Hex(0x6A6A6A, 0.6f));
  if (w > 26) {
    // ui7 (user): read top to bottom, as the real 2005 tabs.
    cv.TextDown(Font::kSemilight, 26, x + w * 0.5f - 9, y + 36, Color::Hex(0x5A5A5A), L.tab);
  }
}

void MetroHome::DrawBladeFace(Canvas& cv, int i, float x, float y, float w, float h) {
  const BladeLook& L = kBlades[i];
  cv.Shadow(x + 4, y + 8, w, h, 40, 14, Color::Hex(0x000000, 0.35f));
  const Color face[4] = {Color::Hex(L.top), Color::Hex(L.top), Color::Hex(L.bottom),
                         Color::Hex(L.bottom)};
  cv.Rect(x, y, w, h, face, 40);
  // Soft out-of-focus glows in the blade's colour.
  cv.Shadow(x + w * 0.10f, y + h * 0.25f, w * 0.45f, h * 0.35f, 0, 60, Color::Hex(L.mid, 0.55f));
  cv.Shadow(x + w * 0.55f, y + h * 0.45f, w * 0.40f, h * 0.30f, 0, 70, Color::Hex(0xFFFFFF, 0.14f));
  // Title band (lighter) and foot band (darker), as the 2005 chrome.
  const Color top[4] = {Color::Hex(0xFFFFFF, 0.34f), Color::Hex(0xFFFFFF, 0.34f),
                        Color::Hex(0xFFFFFF, 0.06f), Color::Hex(0xFFFFFF, 0.06f)};
  cv.Rect(x, y, w, 76, top, 40);
  cv.Line(x + 40, y + 76, x + w - 40, y + 76, 1.2f, Color::Hex(0xFFFFFF, 0.35f));
  const Color foot[4] = {Color::Hex(0x000000, 0.05f), Color::Hex(0x000000, 0.05f),
                         Color::Hex(0x000000, 0.25f), Color::Hex(0x000000, 0.25f)};
  cv.Rect(x, y + h - 100, w, 100, foot, 40);
  cv.Line(x + 40, y + h - 100, x + w - 40, y + h - 100, 1.2f, Color::Hex(0xFFFFFF, 0.25f));
  cv.Stroke(x, y, w, h, 40, 1.5f, Color::Hex(0xFFFFFF, 0.45f));
}

// The inside of blade |i| at its open rectangle (x, y, w, h).
void MetroHome::DrawBladeContent(Canvas& cv, int i, float x, float y, float w, float h) {
  const Color white = Color::Hex(0xFFFFFF), shadow = Color::Hex(0x000000, 0.35f);
  const float bx = x + 52, right = x + w - 52;
  // ui7 (user QA): one column for the card, every row highlight, every
  // separator and the pill (same left / right edges), with clean gaps:
  // card 108-220, 12 gap, rows 232 + 44 n (40 tall), 16 gap, pill 510-554,
  // the foot band from 590.
  constexpr float kCol = 410;            // card + list width
  const float kCardY = y + 78, kCardH = 112;
  const float kListY = kCardY + kCardH + 12, kRowP = 44, kRowH = 40;
  const float kPillY = kListY + 6 * kRowP + 12, kPillH = 44;
  cv.Text(Font::kSemilight, 32, bx + 1, y + 56, shadow, kBlades[i].title, 0, 0, 3.0f);
  cv.Text(Font::kSemilight, 32, bx, y + 54.5f, white, kBlades[i].title);
  DrawStatus(cv, right);
  // The card at the top left (gamer card / library / settings).
  const float cx = bx, cy = kCardY, cw = kCol, ch = kCardH;
  const Color card[4] = {Color::Hex(0xFFFFFF, 0.42f), Color::Hex(0xFFFFFF, 0.30f),
                         Color::Hex(0xFFFFFF, 0.16f), Color::Hex(0xFFFFFF, 0.22f)};
  cv.Rect(cx, cy, cw, ch, card, 8);
  cv.Stroke(cx, cy, cw, ch, 8, 1.2f, Color::Hex(0xFFFFFF, 0.7f));
  const float px = cx + 12, py = cy + 36, ps = 64;
  if (i == kHome) {
    const std::string tag = std::string(cvars::ps5_ui_gamertag) != "Player" &&
                                    !std::string(cvars::ps5_ui_gamertag).empty()
                                ? std::string(cvars::ps5_ui_gamertag)
                                : gamertag_;
    cv.Text(Font::kSemilight, 20, cx + 12, cy + 25, white, "Signed In");
    if (avatar_tex_ != kAnyTexture) {
      const Color wc = Color::Hex(0xFFFFFF);
      const Color wcs[4] = {wc, wc, wc, wc};
      const float k = avatar_round_ ? 0.15f : 0.0f;
      cv.ImageUV(avatar_tex_, px, py, ps, ps, k, k, 1 - k, 1 - k, wcs);
    } else {
      cv.Rect(px, py, ps, ps, Color::Hex(0x2F8FBF), 2);
      cv.Disc(px + ps * 0.5f, py + ps * 0.36f, ps * 0.17f, Color::Hex(0xF2F6F8));
      cv.Rect(px + ps * 0.22f, py + ps * 0.6f, ps * 0.56f, ps * 0.4f, Color::Hex(0xF2F6F8), ps * 0.2f);
    }
    cv.Stroke(px, py, ps, ps, 0, 1.0f, Color::Hex(0x000000, 0.45f));
    cv.Text(Font::kSemilight, 26, px + ps + 16, py + 30, white, tag, 0, cw - ps - 50);
    cv.Text(Font::kSemilight, 19, px + ps + 16, py + 58, Color::Hex(0xFFFFFF, 0.9f),
            TF("Gamerscore  {}", gamerscore_));
  } else if (i == kGames) {
    const char* view = lib_mode_ == 1 ? "My Pins" : lib_mode_ == 2 ? "Recent"
                       : lib_mode_ == 3 ? "Search" : "Game Library";
    cv.Text(Font::kSemilight, 20, cx + 12, cy + 25, white, view);
    cv.Icon(icons::kXboxController, px + ps / 2, py + ps / 2, 56, white);
    cv.Text(Font::kSemilight, 26, px + ps + 16, py + 30, white,
            order_.empty() ? std::string("No games")
                           : TF("{} of {}", std::clamp(focus_[kGames], 0, int(order_.size()) - 1) + 1,
                                order_.size()),
            0, cw - ps - 50);
    cv.Text(Font::kSemilight, 19, px + ps + 16, py + 58, Color::Hex(0xFFFFFF, 0.9f),
            lib_mode_ == 3 ? "\"" + search_ + "\""
            : lib_mode_ == 2 || sort_ == 1 ? std::string("by last played") : std::string("by name"),
            0, cw - ps - 50);
  } else {
    cv.Text(Font::kSemilight, 20, cx + 12, cy + 25, white, "Settings");
    cv.Icon(icons::kSettings, px + ps / 2, py + ps / 2, 56, white);
    cv.Text(Font::kSemilight, 26, px + ps + 16, py + 30, white, "XPS360");
    cv.Text(Font::kSemilight, 19, px + ps + 16, py + 58, Color::Hex(0xFFFFFF, 0.9f),
            "Display, sound, storage, about", 0, cw - ps - 50);
  }
  // The list: icon + text rows with thin lines, in the card's column.
  const float lw = kCol;
  int focus_row = 0, first = 0, rows = 0;
  std::vector<int> items;  // home: tiles; games: positions in order_; system: 0-7
  if (i == kGames) {
    rows = int(order_.size());
    focus_row = std::clamp(focus_[kGames], 0, std::max(0, rows - 1));
  } else {
    items = RowTiles(i);
    if (i == kHome && !items.empty() && items.back() == kHero) items.pop_back();  // the pill
    rows = int(items.size());
    focus_row = -1;
    for (int k = 0; k < rows; ++k) {
      if (items[k] == focus_[i]) focus_row = k;
    }
  }
  constexpr int kVisible = 6;
  if (rows > kVisible && focus_row >= 0) first = std::clamp(focus_row - 2, 0, rows - kVisible);
  for (int k = first; k < rows && k < first + kVisible; ++k) {
    const float top = kListY + (k - first) * kRowP;
    const float ry = top + 28;  // baseline
    const bool f = k == focus_row;
    if (f) {
      const Color hl[4] = {Color::Hex(0xFFFFFF, 0.55f), Color::Hex(0xFFFFFF, 0.40f),
                           Color::Hex(0xFFFFFF, 0.28f), Color::Hex(0xFFFFFF, 0.40f)};
      cv.Rect(bx, top, lw, kRowH, hl, 6);
      cv.Stroke(bx, top, lw, kRowH, 6, 1.2f, Color::Hex(0xFFFFFF, 0.8f));
    }
    std::string label;
    int game = -1, icon = -1;
    if (i == kGames) {
      game = order_[k];
      label = Title(game);
    } else if (i == kHome) {
      label = TileLabel(kHome, items[k]);
      game = HomeGame(items[k]);
      icon = TileIcon(kHome, items[k]);
    } else {
      label = kSettingNames[k & 7];
      icon = TileIcon(kSettings, k);
    }
    const float icy = top + kRowH * 0.5f;
    if (game >= 0 && game < int(icons_.size()) && icons_[game] != kAnyTexture) {
      cv.Image(icons_[game], bx + 10, icy - 14, 28, 28, 3);
    } else if (icon >= 0 && icon != 100) {
      DrawSystemIcon(cv, icon, bx + 24, icy, 26);
    } else {
      cv.Disc(bx + 24, icy, 11, Color::Hex(0xFFFFFF, 0.9f));
      cv.Disc(bx + 24, icy, 3.5f, Color::Hex(kBlades[i].mid));
    }
    cv.Text(Font::kSemilight, 24, bx + 53, ry + 1.5f, shadow, label, 0, lw - 66, 2.5f);
    cv.Text(Font::kSemilight, 24, bx + 52, ry, white, label, 0, lw - 66);
    // The thin line between rows (in the 4 px gap, never under a highlight).
    if (k + 1 < rows && k + 1 < first + kVisible) {
      cv.Line(bx + 6, top + kRowH + 2, bx + lw - 6, top + kRowH + 2, 1.0f,
              Color::Hex(0xFFFFFF, 0.35f));
    }
  }
  if (rows == 0) {
    cv.Text(Font::kSemilight, 21, bx + 12, kListY + 28, Color::Hex(0xFFFFFF, 0.9f),
            i == kGames ? (lib_mode_ == 3 ? "No games match." : "No games here yet.")
                        : "Nothing here.");
  }
  // The description panel at the right: the focused game's art + facts, or
  // a big icon and a line about the focused entry.
  const float dx = bx + lw + 40, dw = right - dx, dy = kCardY;
  const float desc_base = cv.opacity();
  if (i == kGames && kb_e_ > 0.0f) cv.SetOpacity(desc_base * (1.0f - kb_e_));
  int dgame = -1, dicon = -1;
  std::string dtitle, dtext;
  if (i == kGames && !order_.empty()) {
    dgame = FocusGame();
  } else if (i == kHome) {
    const int tile = focus_[kHome];
    dgame = tile == kHero ? HeroFor() : HomeGame(tile);
    if (dgame < 0) {
      dicon = TileIcon(kHome, tile);
      dtitle = TileLabel(kHome, tile);
      dtext = tile == kPins     ? "The games you pinned, in the game library."
              : tile == kRecent ? "Your games, the last played first."
              : tile == kMyGames ? "Every game on this console."
              : tile == kAddGames ? "Find games on this console, a USB drive or "
                                    "extended storage: discs, game folders and Games "
                                    "on Demand. They run from where they are."
                                  : "";
    }
  } else if (i == kSettings) {
    static const char* const kHelp[8] = {
        "How the picture fits the TV.", "How sharp games draw.", "Sounds and volume.",
        "Your name, picture and gamerscore.", "Space used by games and caches.",
        "The dashboard: style, theme, boot intro, game art.",
        "The Guide, pause and pop-ups while you play.", "Credits and licences."};
    const int k = std::clamp(focus_[kSettings], 0, 7);
    dicon = TileIcon(kSettings, k);
    dtitle = kSettingNames[k];
    dtext = kHelp[k];
  }
  if (dgame >= 0 && dgame < int(games_.size())) {
    const float aw = std::min(dw, 360.0f), ah = aw * 9.0f / 16.0f;
    const ArtTex* at = nullptr;
    TextureId tex = Art(dgame, art::Kind::kBackground, &at);
    if (tex != kAnyTexture) {
      // XPS360 go3: art that just arrived cross-fades (0.2 s) from the cover
      // instead of snapping its frame in.
      const float base = cv.opacity();
      const float f = at ? anim::Progress(now_, at->arrived, 0, 0.2) : 1.0f;
      if (f < 1.0f) {
        DrawCover(cv, dgame, dx + aw / 2 - ah * 0.73f / 2, dy, ah * 0.73f, ah,
                  base * (1.0f - f));
      }
      cv.SetOpacity(base * f);
      cv.Shadow(dx + 3, dy + 6, aw, ah, 4, 8, Color::Hex(0x000000, 0.35f));
      cv.Rect(dx, dy, aw, ah, Color::Hex(0x000000), 4);
      DrawPicture(cv, tex, at, dx, dy, aw, ah, 1.0f);
      cv.Stroke(dx, dy, aw, ah, 4, 1.2f, Color::Hex(0xFFFFFF, 0.6f));
      cv.SetOpacity(base);
    } else {
      DrawCover(cv, dgame, dx + aw / 2 - ah * 0.73f / 2, dy, ah * 0.73f, ah, cv.opacity());
    }
    float ty = dy + ah + 36;
    cv.Text(Font::kSemilight, 24, dx + 1, ty + 1.5f, shadow, Title(dgame), 0, dw, 2.5f);
    cv.Text(Font::kSemilight, 24, dx, ty, white, Title(dgame), 0, dw);
    ty += 30;
    const stats::Play play = stats::For(games_[dgame].key);
    std::string when = "Never played";
    if (play.last) {
      const int64_t days = std::max<int64_t>(0, int64_t(std::time(nullptr)) - play.last) / 86400;
      const int64_t m = play.seconds / 60;
      when = TF("{}  ·  {}",
                days == 0   ? i18n::T(std::string("Played today"))
                : days == 1 ? i18n::T(std::string("Played yesterday"))
                            : TF("Played {} days ago", days),
                m >= 60 ? TF("{} h {} min", m / 60, m % 60) : TF("{} min", m));
    }
    cv.Text(Font::kSemilight, 19, dx, ty, Color::Hex(0xFFFFFF, 0.9f), when, 0, dw);
    const art::Meta meta = art::GetMeta(games_[dgame].title_id);
    if (!meta.publisher.empty()) {
      cv.Text(Font::kSemilight, 19, dx, ty + 26, Color::Hex(0xFFFFFF, 0.8f), meta.publisher, 0, dw);
    }
  } else if (!dtitle.empty()) {
    cv.Shadow(dx + 3, dy + 6, 130, 130, 10, 8, Color::Hex(0x000000, 0.25f));
    cv.Rect(dx, dy, 130, 130, Color::Hex(0xFFFFFF, 0.20f), 10);
    cv.Stroke(dx, dy, 130, 130, 10, 1.2f, Color::Hex(0xFFFFFF, 0.6f));
    DrawSystemIcon(cv, dicon, dx + 65, dy + 65, 76);
    cv.Text(Font::kSemilight, 26, dx, dy + 172, white, dtitle, 0, dw);
    cv.TextWrapped(Font::kSemilight, 21, dx, dy + 206, 29, dw, 6, Color::Hex(0xFFFFFF, 0.92f), dtext);
  }
  cv.SetOpacity(desc_base);
  // The pill at the bottom: Play <game> (home: focusable; games: the focused
  // game, Cross). Its own row under the list, the same left / right edges.
  (void)h;
  const float pw = right - bx, ph = kPillH, pyy = kPillY;
  int pill_game = -1;
  bool pill_focus = false;
  if (i == kHome) {
    pill_game = HeroFor();
    pill_focus = focus_[kHome] == kHero;
  } else if (i == kGames) {
    pill_game = FocusGame();
    pill_focus = true;
  }
  if (i != kSettings) {
    const Color pf = Color::Hex(0xFFFFFF, pill_focus ? 0.42f : 0.16f);
    cv.Rect(bx, pyy, pw, ph, pf, ph / 2);
    cv.Stroke(bx, pyy, pw, ph, ph / 2, 1.3f, Color::Hex(0xFFFFFF, pill_focus ? 0.95f : 0.55f));
    const float dcx = bx + ph / 2, dcy = pyy + ph / 2;
    cv.Disc(dcx, dcy, ph / 2 - 5, Color::Hex(0xFFFFFF, 0.25f));
    cv.Ring(dcx, dcy, ph / 2 - 5, 1.5f, Color::Hex(0xFFFFFF, 0.7f));
    cv.Disc(dcx, dcy, 8, Color::Hex(0xFFFFFF, 0.92f));
    cv.Disc(dcx, dcy, 3, Color::Hex(kBlades[i].mid));
    const std::string pl = pill_game >= 0 ? TF("Play  {}", Title(pill_game)) : std::string("No games");
    cv.Text(Font::kSemilight, 24, bx + ph + 13, pyy + ph / 2 + 9.5f, shadow, pl, 0, pw - ph - 40, 2.5f);
    cv.Text(Font::kSemilight, 24, bx + ph + 12, pyy + ph / 2 + 8, white, pl, 0, pw - ph - 40);
  }
}

void MetroHome::DrawBlades(Canvas& cv) {
  shown_page_ = pivot_;
  // The silver room behind the blades.
  {
    const float sy[4] = {0, 240, 520, 720};
    const Color sc[4] = {Color::Hex(0xEDEDED), Color::Hex(0xD2D2D2), Color::Hex(0xB2B2B2),
                         Color::Hex(0x8C8C8C)};
    cv.VerticalGradient(0, 0, 1280, 720, sy, sc, 4);
    cv.Shadow(380, 120, 520, 360, 0, 160, Color::Hex(0xFFFFFF, 0.55f));
  }
  if (DetailsCovers()) return;  // XPS360 bg: drawn while Game Info fades in
  const float c = blade_.Value(now_);
  const int c0 = std::clamp(int(std::floor(c)), 0, 2), c1 = std::min(c0 + 1, 2);
  const float f = c - float(c0);
  struct Drawn {
    int i;
    BRect r;
  };
  std::vector<Drawn> blades;
  for (int i = 0; i < 3; ++i) {
    const BRect a = BladeRect(i, c0), b = BladeRect(i, c1);
    blades.push_back({i, {a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f, a.w + (b.w - a.w) * f,
                          a.h + (b.h - a.h) * f}});
  }
  // Tabs first, the widest (open) blade last.
  std::sort(blades.begin(), blades.end(), [](const Drawn& a, const Drawn& b) { return a.r.w < b.r.w; });
  for (const Drawn& d : blades) {
    const float open = std::clamp((d.r.w - 120.0f) / 500.0f, 0.0f, 1.0f);
    if (open < 0.5f) {
      // The tab only once its blade has mostly folded (no tab name over a
      // fading face).
      cv.SetOpacity(1.0f - 2.0f * open);
      DrawBladeTab(cv, d.i, d.r.x, d.r.y, std::max(d.r.w, kTabW), d.r.h);
    }
    if (open > 0.0f) {
      cv.SetOpacity(open);
      DrawBladeFace(cv, d.i, d.r.x, d.r.y, d.r.w, d.r.h);
      // The content folds with its blade: drawn at the blade's open
      // rectangle, mapped onto the current one.
      const BRect full = BladeRect(d.i, d.i);
      cv.SetOpacity(open * open);
      cv.SetTransform(Canvas::MapRect(full.x, full.y, full.w, full.h, d.r.x, d.r.y, d.r.w, d.r.h));
      DrawBladeContent(cv, d.i, full.x, full.y, full.w, full.h);
      cv.ResetTransform();
    }
  }
  cv.SetOpacity(1.0f);
  footer_x_ = BladeRect(pivot_, pivot_).x + 64;
}

// ------------------------------------------------------------ parallax layers
// The console's Theme1 (Aura) / Theme2 (City) folders hold layered panels
// (Background / Midground / ForegroundLayer<n>.png, 700 px wide each, side by
// side): drawn over the wallpaper, each depth moving at its own speed as the
// dashboard moves (pivots, focus). Loaded only for the chosen theme.
// Switched off for good: the floating objects don't fit the look.
constexpr bool kThemeLayersOff = true;
void MetroHome::RequestLayers(int theme) {
  for (Layer& l : layers_) renderer_->DestroyTexture(l.pic.id);
  layers_.clear();
  layers_theme_ = theme;
  const uint32_t serial = ++layers_serial_;
  {
    std::lock_guard<std::mutex> lock(theme_mutex_);
    layers_decoded_.clear();
  }
  // The layered 3D objects don't fit the look: never load or draw them; only
  // the flat wallpaper stays (and no parallax movement).
  if (kThemeLayersOff) return;
  if (theme <= 0 || theme >= int(themes_.size()) || !themes_[theme].file) return;
  std::string folder = themes_[theme].file;
  folder = folder.substr(0, folder.find('/'));
  if (folder != "Theme1" && folder != "Theme2") return;
  std::thread([this, folder, serial] {
    __real_pthread_set_name_np(pthread_self(), "XPS360 UI layers");
    int found = 0;
    for (int depth = 0; depth < 3; ++depth) {
      static const char* const kKind[3] = {"Background", "Midground", "Foreground"};
      for (int n = 1; n <= 12; ++n) {
        if (layers_serial_.load() != serial) return;
        const std::string data = launcher::ReadSmallFile(fmt::format(
            "/data/xps360/launcher/dash/themes/{}/{}Layer{}.png", folder, kKind[depth], n));
        if (data.empty()) continue;
        int w = 0, h = 0, ch = 0;
        uint8_t* px = stbi_load_from_memory(reinterpret_cast<const uint8_t*>(data.data()),
                                            int(data.size()), &w, &h, &ch, 4);
        if (!px) continue;
        Image img;
        img.w = w;
        img.h = h;
        img.rgba.assign(px, px + size_t(w) * h * 4);
        stbi_image_free(px);
        ++found;
        std::lock_guard<std::mutex> lock(theme_mutex_);
        layers_decoded_.push_back({serial, depth, n, std::move(img)});
      }
    }
    XELOGI("XPS360 ui7: theme {} parallax layers: {}", folder, found);
  }).detach();
}

void MetroHome::DrawLayers(Canvas& cv, int theme, float opacity, float bottom_y) {
  if (kThemeLayersOff) return;
  if (theme != layers_theme_ || layers_.empty() || opacity <= 0.003f) return;
  int panels = 1;
  for (const Layer& l : layers_) panels = std::max(panels, l.panel);
  const float strip = 700.0f * float(panels);
  const float cam = parallax_.x * 640.0f;
  static constexpr float kSpeed[3] = {0.35f, 0.65f, 1.0f};
  const float base = cv.opacity();
  cv.SetOpacity(base * opacity);
  const Color w[4] = {Color::Hex(0xFFFFFF), Color::Hex(0xFFFFFF), Color::Hex(0xFFFFFF),
                      Color::Hex(0xFFFFFF)};
  for (int depth = 0; depth < 3; ++depth) {
    for (const Layer& l : layers_) {
      if (l.depth != depth || l.pic.id == kAnyTexture) continue;
      float x = 700.0f * float(l.panel - 1) - cam * kSpeed[depth];
      x = std::fmod(x, strip);
      if (x < -700.0f) x += strip;
      for (float xx = x; xx < 1280.0f; xx += strip) {
        if (xx + l.pic.w < 0) continue;
        cv.ImageUV(l.pic.id, xx, bottom_y - float(l.pic.h), float(l.pic.w), float(l.pic.h), 0, 0,
                   1, 1, w);
      }
    }
  }
  cv.SetOpacity(base);
}
