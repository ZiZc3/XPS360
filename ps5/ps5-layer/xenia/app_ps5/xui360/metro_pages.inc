// XPS360 ui6 (U4 + U6): the dashboard's list pages, pop-ups, pins, recent,
// sort and the per-game Game Options / Achievements pages. Part of
// metro_home.cc (MetroHome members; included at its end, inside its
// anonymous namespace). Data: xui360/options.h.

// ------------------------------------------------------------ library order
int MetroHome::FocusGame() const {
  const int pos = focus_[kGames];
  return pos >= 0 && pos < int(order_.size()) ? order_[pos] : -1;
}

bool MetroHome::IsPinned(int game) const {
  return game >= 0 && game < int(games_.size()) &&
         std::find(pins_.begin(), pins_.end(), games_[game].key) != pins_.end();
}

// The games the library shows (all / pins / recent), in the chosen order.
void MetroHome::RebuildOrder(int keep_game) {
  order_.clear();
  std::vector<std::string> names(games_.size());
  std::vector<int64_t> last(games_.size());
  for (size_t i = 0; i < games_.size(); ++i) {
    names[i] = launcher::Lower(Title(int(i)));
    last[i] = stats::For(games_[i].key).last;
  }
  // ui7: search (mode 3) - every word of what was typed must start a word
  // of the name or be inside it; a name that starts with it comes first.
  std::vector<int> rank(games_.size(), 0);
  const std::string want = SearchKey(search_);
  for (size_t i = 0; i < games_.size(); ++i) {
    if (lib_mode_ == 1 && !IsPinned(int(i))) continue;
    if (lib_mode_ == 2 && !last[i]) continue;
    if (lib_mode_ == 3 && !want.empty()) {
      rank[i] = SearchRank(SearchKey(Title(int(i))), want);
      if (rank[i] < 0) rank[i] = SearchRank(SearchKey(games_[i].Name()), want);
      if (rank[i] < 0) continue;
    }
    order_.push_back(int(i));
  }
  const bool by_time = lib_mode_ == 2 || sort_ == 1;
  std::stable_sort(order_.begin(), order_.end(), [&](int a, int b) {
    if (rank[a] != rank[b]) return rank[a] < rank[b];
    if (by_time && last[a] != last[b]) return last[a] > last[b];
    return names[a] < names[b];
  });
  int pos = 0;
  for (size_t p = 0; p < order_.size(); ++p) {
    if (order_[p] == keep_game) pos = int(p);
  }
  focus_[kGames] = pos;
  covers_.x = covers_.target = float(pos);
  covers_.v = 0;
}

void MetroHome::SetLibMode(int mode) {
  const int keep = FocusGame();
  lib_mode_ = mode;
  RebuildOrder(mode == 0 ? keep : -1);
  XELOGI("XPS360 ui6: library {} ({} games, sorted by {})",
         mode == 1 ? "My Pins" : mode == 2 ? "Recent" : mode == 3 ? "search" : "all games",
         order_.size(),
         mode == 2 || sort_ == 1 ? "last played" : "name");
}

// ------------------------------------------------------------ pop-ups
void MetroHome::ShowPopup(Popup p) {
  p.t0 = now_;
  p.closing = false;
  // Focus the first item that can be chosen.
  for (size_t i = 0; i < p.items.size(); ++i) {
    if (p.items[i].enabled) {
      p.focus = int(i);
      break;
    }
  }
  popup_ = std::make_unique<Popup>(std::move(p));
  Feedback(sound::Cue::kSelect);
}

void MetroHome::ShowMessage(const std::string& title, const std::string& text) {
  Popup p;
  p.title = title;
  p.text = text;
  p.items.push_back({"OK", true, nullptr});
  ShowPopup(std::move(p));
}

void MetroHome::PinMenu(int game) {
  if (game < 0 || game >= int(games_.size())) return;
  const bool pinned = IsPinned(game);
  Popup p;
  p.title = Title(game);
  const std::string key = games_[game].key;
  auto save = [this] {
    std::thread([pins = pins_] { options::SavePins(pins); }).detach();
  };
  p.items.push_back({"Pin to Home", !pinned, [this, key, save] {
                       pins_.push_back(key);
                       save();
                       XELOGI("XPS360 ui6: pinned {}", key);
                       if (lib_mode_ == 1) RebuildOrder(FocusGame());
                     }});
  p.items.push_back({"Unpin", pinned, [this, key, save] {
                       pins_.erase(std::remove(pins_.begin(), pins_.end(), key),
                                   pins_.end());
                       save();
                       XELOGI("XPS360 ui6: unpinned {}", key);
                       if (lib_mode_ == 1) {
                         const int pos = focus_[kGames];
                         RebuildOrder(-1);
                         focus_[kGames] =
                             std::clamp(pos, 0, std::max(0, int(order_.size()) - 1));
                         covers_.x = covers_.target = float(focus_[kGames]);
                       }
                     }});
  ShowPopup(std::move(p));
}

void MetroHome::SortMenu() {
  if (lib_mode_ == 2) {
    ShowMessage("Recent", "Recent games are always in the order you last played them.");
    return;
  }
  Popup p;
  p.title = "Sort";
  auto pick = [this](int s) {
    return [this, s] {
      sort_ = s;
      RebuildOrder(FocusGame());
      XELOGI("XPS360 ui6: library sorted by {}", s ? "last played" : "name");
      std::thread([s] {
        launcher::WriteSmallFile("/data/xps360/launcher/sort.txt", s ? "last\n" : "name\n");
      }).detach();
    };
  };
  p.items.push_back({std::string(sort_ == 0 ? "• " : "") + "By name", true, pick(0)});
  p.items.push_back(
      {std::string(sort_ == 1 ? "• " : "") + "By last played", true, pick(1)});
  ShowPopup(std::move(p));
  popup_->focus = sort_;
}

void MetroHome::PopupInput(uint16_t pressed, int lx, int ly, bool go_pressed) {
  using namespace xe::hid;
  Popup& p = *popup_;
  if (p.closing) return;
  const int vdir = ly > 20000 ? -1 : ly < -20000 ? 1 : 0;
  const bool up = (pressed & X_INPUT_GAMEPAD_DPAD_UP) || (vdir == -1 && popup_vdir_ != -1);
  const bool down = (pressed & X_INPUT_GAMEPAD_DPAD_DOWN) || (vdir == 1 && popup_vdir_ != 1);
  popup_vdir_ = vdir;
  const int n = int(p.items.size());
  if (up || down) {
    for (int k = 1; k <= n; ++k) {
      const int i = ((p.focus + (down ? k : -k)) % n + n) % n;
      if (p.items[i].enabled) {
        if (i != p.focus) {
          p.focus = i;
          Feedback(sound::Cue::kMove);
        }
        break;
      }
    }
  }
  if (go_pressed && p.focus >= 0 && p.focus < n && p.items[p.focus].enabled) {
    Feedback(sound::Cue::kSelect);
    auto act = p.items[p.focus].act;
    p.closing = true;
    p.t0 = now_;
    if (act) act();  // may open the next pop-up (replaces this one)
    return;
  }
  if (pressed & X_INPUT_GAMEPAD_B) {
    Feedback(sound::Cue::kBack);
    p.closing = true;
    p.t0 = now_;
  }
}

void MetroHome::DrawPopup(Canvas& cv, float e) {
  Popup& p = *popup_;
  cv.SetOpacity(e);
  cv.Rect(0, 0, 1280, 720, Color::Hex(0x000000, 0.5f));
  const float w = p.width;  // XPS360 upd: was 520 for all
  const int lines =
      p.text.empty() ? 0
                     : std::min(4, 1 + int(Canvas::Measure(Font::kSemilight, 18, p.text) /
                                           (w - 60)));
  const float text_h = p.text.empty() ? 0.0f : 27.0f * lines + 14;
  const float bar_h = p.progress >= 0 ? 34.0f : 0.0f;  // XPS360 tpack
  // XPS360 upd: release notes, a bullet each (up to 3 lines per note).
  std::vector<int> note_lines;
  float notes_h = 0;
  for (const std::string& n : p.notes) {
    note_lines.push_back(
        std::min(3, 1 + int(Canvas::Measure(Font::kSemilight, 17, n) / (w - 80))));
    notes_h += 24.0f * note_lines.back();
  }
  if (!p.notes.empty()) notes_h += 16;
  const float h = 70 + text_h + notes_h + bar_h + 46.0f * p.items.size() + 18;
  const float x = 640 - w / 2, y = 360 - h / 2 + 20.0f * (1.0f - e);
  cv.Shadow(x + 4, y + 8, w, h, 0, 14, Color::Hex(0x000000, 0.6f));
  cv.Rect(x, y, w, h, Color::Hex(0x2B2B2D));
  cv.Rect(x, y, w, 4, theme_.tile);
  cv.Text(Font::kLight, 28, x + 24, y + 50, Color::Hex(0xFFFFFF), p.title, 0, w - 48);
  float ry = y + 70;
  if (!p.text.empty()) {
    cv.TextWrapped(Font::kSemilight, 18, x + 24, ry + 18, 27, w - 48, 4,
                   Color::Hex(0xD8D8D8), p.text);
    ry += text_h;
  }
  if (!p.notes.empty()) {  // XPS360 upd
    ry += 4;
    for (size_t i = 0; i < p.notes.size(); ++i) {
      cv.Text(Font::kSemilight, 17, x + 28, ry + 17, Color::Hex(0x5DC21E), "\xE2\x80\xA2");
      cv.TextWrapped(Font::kSemilight, 17, x + 46, ry + 17, 24, w - 72, note_lines[i],
                     Color::Hex(0xC8C8CC), p.notes[i]);
      ry += 24.0f * note_lines[i];
    }
    ry += 12;
  }
  if (p.progress >= 0) {
    // XPS360 tpack: the System Update screen's bar (grey track, green fill
    // with a glow), eased towards the real fraction.
    p.bar += (std::min(p.progress, 1.0f) - p.bar) * 0.18f;
    const float bx = x + 24, by = ry + 6, bw = w - 48, bh = 10;
    cv.Rect(bx, by, bw, bh, Color::Hex(0x3A3A3E), 5);
    if (p.bar > 0.002f) {
      const float fw = std::max(bh, bw * std::min(p.bar, 1.0f));
      const Color fill[4] = {Color::Hex(0x9BE15D), Color::Hex(0x5DC21E),
                             Color::Hex(0x3E9A14), Color::Hex(0x6BBF2A)};
      cv.Shadow(bx, by, fw, bh, 5, 8, Color::Hex(0x5DC21E, 0.35f));
      cv.Rect(bx, by, fw, bh, fill, 5);
    }
    ry += bar_h;
  }
  for (size_t i = 0; i < p.items.size(); ++i) {
    const bool f = int(i) == p.focus;
    const bool en = p.items[i].enabled;
    cv.Rect(x + 16, ry, w - 32, 40, f ? theme_.tile : Color::Hex(0x3C3C3E));
    cv.Text(Font::kSemilight, 20, x + 30, ry + 27,
            Color::Hex(0xFFFFFF, en ? 1.0f : 0.38f), p.items[i].label, 0, w - 70);
    ry += 46;
  }
  cv.SetOpacity(1.0f);
}

// ------------------------------------------------------------ list pages
namespace {
// XPS360 gocat: one Game Options category's page (a page kind outside the
// PageKind list, as ui9's 100 / 101 and lang's 102; the category's number is
// the page's arg).
constexpr int kGoCatPage = 103;
enum GoCat { kGoPicture, kGoPerformance, kGoController, kGoLanguage, kGoPatches,
             kGoStorage, kGoCount };
struct GoCatInfo {
  const char* name;
  int icon;
  const char* help;  // the right column's help
};
const GoCatInfo kGoCats[kGoCount] = {
    {"Picture", icons::kDesktop,
     "How this game looks: its resolution and the picture options. Default "
     "follows Settings > Display."},
    {"Performance", icons::kHistory,
     "The numbers over the game. Default follows the setting for every "
     "game."},
    {"Controller", icons::kXboxController,
     "Which PS5 button is which Xbox 360 button in this game."},
    {"Language and region", icons::kGlobe,
     "The language this game shows, and the region and country it sees. "
     "Default follows Settings > System."},
    {"Patches & DLCs", icons::kBox,
     "Title updates and downloadable content, community patches for this "
     "disc (off until you turn them on), XPS360's built-in fixes and cheats."},
    {"Storage and caches", icons::kHardDrive,
     "This game's saved games, its shader and CPU caches, and where it is."},
};
// XPS360 gocat: a "Default" choice's help line - what it follows and that
// setting's value now ("follows Settings > Display (SMAA)").
// XPS360 lang: U+2061 (drawn as nothing): a translated "follows" line.
constexpr char kFollows[] = "\xE2\x81\xA1";
bool IsFollowsHelp(const std::string& s) {
  return s.compare(0, 8, "follows ") == 0 || s.compare(0, 3, kFollows) == 0;
}
std::string FollowsHelp(const std::string& where, const std::string& value) {
  // XPS360 lang: patterns, the parts in the app language; kFollows in front
  // (drawn as nothing) tells the help panel it is a "follows" line.
  const char* tag = i18n::Current() == i18n::kEnglish ? "" : kFollows;
  if (value.empty()) return tag + TF("follows {}", i18n::T(where));
  if (value.find('(') != std::string::npos) {
    return tag + TF("follows {}: {}", i18n::T(where), i18n::T(value));
  }
  return tag + TF("follows {} ({})", i18n::T(where), i18n::T(value));
}
const char* PageName(int kind) {
  if (kind == kGoCatPage) return "Game Options category";  // XPS360 gocat
  if (kind == 107) return "Cover art";                      // XPS360 cov picker
  if (kind >= 104 && kind <= 106) return "Saved games";     // XPS360 sm
  // XPS360 ctrl: Controller took Resolution's place; + Rumble and triggers.
  static const char* const names[] = {"Game Options", "Achievements", "Display",
                                      "Controller",   "Sound",        "Profile",
                                      "Storage",      "Launcher",     "System",
                                      "About",        "Add Games",
                                      "Rumble and triggers"};
  return names[std::clamp(kind, 0, 11)];
}
// ui6 (user): the scale's names everywhere in the new UI. XPS360 gocat: 1x
// is "Standard" ("Default" now means "follows the setting for every game").
std::string ScaleName(int scale) {
  switch (scale) {
    case 1:
      return "Standard";
    case 2:
      return "1440p";
    default:
      return "4K";
  }
}
// XPS360 ctrl: a string key's value in a toml file (the last line naming
// it; quotes off) - a game's ps5_padmap_game.
std::string TomlString(const std::string& path, const std::string& key) {
  const std::string text = launcher::ReadSmallFile(path);
  std::string value;
  size_t at = 0;
  while (at < text.size()) {
    size_t nl = text.find('\n', at);
    if (nl == std::string::npos) nl = text.size();
    std::string line = text.substr(at, nl - at);
    at = nl + 1;
    const size_t a = line.find_first_not_of(" \t");
    if (a == std::string::npos || line.compare(a, key.size(), key) != 0) continue;
    const size_t eq = line.find_first_not_of(" \t", a + key.size());
    if (eq == std::string::npos || line[eq] != '=') continue;
    const size_t q0 = line.find('"', eq);
    const size_t q1 = q0 == std::string::npos ? q0 : line.find('"', q0 + 1);
    value = q1 == std::string::npos ? std::string() : line.substr(q0 + 1, q1 - q0 - 1);
  }
  return value;
}
// XPS360 at: a bool key's value in a toml file (the last line naming it).
bool TomlBool(const std::string& path, const std::string& key, bool fallback) {
  const std::string text = launcher::ReadSmallFile(path);
  bool value = fallback;
  size_t at = 0;
  while (at < text.size()) {
    size_t nl = text.find('\n', at);
    if (nl == std::string::npos) nl = text.size();
    std::string line = text.substr(at, nl - at);
    at = nl + 1;
    const size_t a = line.find_first_not_of(" \t");
    if (a == std::string::npos || line.compare(a, key.size(), key) != 0) continue;
    const size_t eq = line.find_first_not_of(" \t", a + key.size());
    if (eq == std::string::npos || line[eq] != '=') continue;
    const size_t v = line.find_first_not_of(" \t", eq + 1);
    if (v == std::string::npos) continue;
    if (line.compare(v, 4, "true") == 0) value = true;
    else if (line.compare(v, 5, "false") == 0) value = false;
  }
  return value;
}
}  // namespace

void MetroHome::OpenPage(PageKind kind, int game) {
  auto page = std::make_unique<Page>();
  page->id = ++page_serial_;
  page->kind = kind;
  page->game = game;
  page->t0 = now_;
  page->title = kind == PageKind::kGameOptions || kind == PageKind::kAchievements
                    ? Title(game)
                    : PageName(int(kind));
  page->loading = true;
  const uint32_t id = page->id;
  pages_.push_back(std::move(page));
  Feedback(sound::Cue::kSelect);
  XELOGI("XPS360 ui6: page {}{}", PageName(int(kind)),
         game >= 0 && game < int(games_.size()) ? " of " + games_[game].key : "");
  BuildPage(id, kind, game);
}

void MetroHome::RebuildTop() {
  if (pages_.empty()) return;
  Page& p = *pages_.back();
  BuildPage(p.id, p.kind, p.game);
}

// The rows are made from a copy of what they need (off the frame thread for
// the slow pages: patches, cache sizes, achievement pictures); every row's
// action runs on the frame thread later.
void MetroHome::BuildPage(uint32_t id, PageKind kind, int game) {
  if (Ui9BuildPage(id, kind, game)) return;  // XPS360 ui9 (metro_content.inc)
  if (LangBuildPage(id, kind, game)) return;  // XPS360 lang (metro_lang.inc)
  if (SavesBuildPage(id, kind, game)) return;  // XPS360 sm (metro_saves.inc)
  if (CoverBuildPage(id, kind, game)) return;  // XPS360 cov (metro_cover.inc)
  struct Snap {
    std::vector<Game> games;
    std::vector<std::string> titles;
    int game = -1;
    std::string theme_name, gamertag;
    uint32_t gamerscore = 0;
    bool avatar = false;
  };
  auto snap = std::make_shared<Snap>();
  snap->games = games_;
  for (size_t i = 0; i < games_.size(); ++i) snap->titles.push_back(Title(int(i)));
  snap->game = game;
  snap->theme_name = wall_ >= 0 && wall_ < int(themes_.size()) ? themes_[wall_].name : "";
  snap->gamertag = std::string(cvars::ps5_ui_gamertag) != "Player" &&
                           !std::string(cvars::ps5_ui_gamertag).empty()
                       ? std::string(cvars::ps5_ui_gamertag)
                       : gamertag_;
  snap->gamerscore = gamerscore_;
  snap->avatar = avatar_tex_ != kAnyTexture;
  auto toggle = [](const char* label, bool* cvar, const char* name,
                       const char* help) {
    Row r;
    r.kind = Row::kToggle;
    r.label = label;
    r.on = *cvar;
    r.help = help;
    std::string n = name;
    r.act = [cvar, n](Row& row) {
      *cvar = row.on;
      std::thread([n, on = row.on] { options::SetSetting(n, on ? "true" : "false"); })
          .detach();
    };
    return r;
  };
  auto header = [](const std::string& text) {
    Row r;
    r.kind = Row::kHeader;
    r.label = text;
    return r;
  };
  auto info = [](const std::string& label, const std::string& value,
                 const std::string& help = std::string()) {
    Row r;
    r.kind = Row::kInfo;
    r.label = label;
    r.value = value;
    r.help = help;
    return r;
  };
  auto post = [this, id](std::vector<Row> rows, std::string subtitle) {
    std::lock_guard<std::mutex> lock(page_mutex_);
    page_rows_.push_back({id, std::move(rows), std::move(subtitle)});
  };

  switch (kind) {
    case PageKind::kGameOptions:
    case PageKind(kGoCatPage): {
      // XPS360 gocat: Game Options is a category list (an icon and a line of
      // help each, as the Guide's Settings); Cross opens a category's page
      // (kind kGoCatPage, the category in its arg) with the rows it had.
      int cat = -1;
      if (int(kind) == kGoCatPage) {
        std::lock_guard<std::mutex> lock(page_mutex_);
        auto it = ui9_page_arg_.find(id);
        if (it == ui9_page_arg_.end()) {
          ui9_page_arg_[id] = ui9_next_arg_;
          it = ui9_page_arg_.find(id);
        }
        cat = std::clamp(std::atoi(it->second.c_str()), 0, kGoCount - 1);
      }
      std::thread([this, snap, post, header, info, cat] {
        const Game& g = snap->games[snap->game];
        const std::string file = options::GameSettingsFile(g);
        const int gi = snap->game;
        const std::string title = snap->titles[snap->game];
        const bool own_map = !TomlString(file, "ps5_padmap_game").empty();
        std::vector<Row> rows;
        if (cat < 0) {
          // The categories. Patches: their count in the help line only.
          const auto patches = options::ListPatches(g);
          const size_t fixes = options::BuiltinFixes(g.title_id, g.key).size();
          // XPS360 go2: only this disc's patches are listed (no other versions).
          int on = 0;
          for (const auto& pr : patches) {
            if (pr.on) ++on;
          }
          const bool known = !patches.empty() && patches.front().seen_hash != 0;
          // XPS360 lang: whole sentences as patterns.
          std::string patch_help;
          if (patches.empty()) {
            patch_help = TF("Cheats, Updates, DLC and no patches for this disc");
          } else if (!known) {
            patch_help = patches.size() == 1
                             ? TF("Cheats, Updates, DLC and 1 patch (its version shows "
                                  "after the first start)")
                             : TF("Cheats, Updates, DLC and {} patches (its version "
                                  "shows after the first start)",
                                  patches.size());
          } else {
            patch_help = patches.size() == 1
                             ? TF("Cheats, Updates, DLC and 1 patch for this disc, {} on", on)
                             : TF("Cheats, Updates, DLC and {} patches for this disc, {} on",
                                  patches.size(), on);
          }
          if (fixes) {
            patch_help = fixes == 1 ? TF("{}, 1 built-in fix", patch_help)
                                    : TF("{}, {} built-in fixes", patch_help, fixes);
          }
          const options::CacheSize cs = options::GameCacheSize(g);
          // XPS360 sm: the game's saves first.
          uint64_t save_bytes = 0;
          if (g.title_id) {
            for (const auto& gs : saves::List(g.title_id)) save_bytes += gs.bytes;
          }
          const std::string sub[kGoCount] = {
              "Resolution, anti-aliasing, sharpening, brightness, upscaling",
              "The performance overlay",
              own_map ? TF("Button mapping: this game's own") : TF("Button mapping: Default"),
              "Language, region and country",
              patch_help,
              save_bytes ? TF("Saves {}, shader cache {}, CPU code {}",
                              saves::SizeText(save_bytes), options::SizeText(cs.shader_bytes),
                              options::SizeText(cs.cpu_bytes))
                         : TF("Shader cache {}, CPU code {}",
                              options::SizeText(cs.shader_bytes),
                              options::SizeText(cs.cpu_bytes))};
          for (int c = 0; c < kGoCount; ++c) {
            Row r;
            r.kind = Row::kAction;
            r.tall = true;
            r.icon = kGoCats[c].icon;
            r.label = kGoCats[c].name;
            r.sub = sub[c];
            r.help = kGoCats[c].help;
            r.act = [this, gi, title, c](Row&) {
              // XPS360 go3: Controller opens the button mapping page itself.
              if (c == kGoController) {
                OpenPage(PageKind::kController, gi);
              } else {
                Ui9OpenPage(kGoCatPage, gi, title, std::to_string(c));
              }
              XELOGI("XPS360 gocat: Game Options > {}", kGoCats[c].name);
            };
            rows.push_back(std::move(r));
          }
          // XPS360 go2: no Achievements row (Game Info has its button).
          post(std::move(rows), "Game Options");
          return;
        }
        if (cat == kGoController) {
          // XPS360 ctrl: this game's button mapping (the Controller page).
          Row r;
          r.kind = Row::kAction;
          r.label = "Button mapping";
          r.value = own_map ? "Its own mapping" : "Default";
          r.help = "Which PS5 button is which Xbox 360 button in this game: its "
                   "own mapping, or Default (follows Settings > Controller). "
                   "Used the next time the game starts.";
          r.act = [this, gi](Row&) { OpenPage(PageKind::kController, gi); };
          rows.push_back(std::move(r));
        }
        if (cat == kGoPicture) {
          const launcher::ResolutionChoices rc = launcher::LoadResolutionChoices();
          const int def = rc.def ? rc.def : launcher::kResolutionBuiltIn;
          Row r;
          r.kind = Row::kChoice;
          r.label = "Resolution scale";
          r.choices = {"Default", ScaleName(1), ScaleName(2), ScaleName(3)};
          auto it = rc.games.find(g.key);
          r.choice = it != rc.games.end() ? it->second : 0;
          r.help = "How sharp this game draws. Used the next time the game starts.";
          r.choice_help = {FollowsHelp("Settings > Display", ScaleName(def)),
                           "Most stable", "Sharper, heavier on the GPU", "Very heavy"};
          const std::string key = g.key;
          r.act = [key](Row& row) {
            std::thread([key, v = row.choice] {
              launcher::ResolutionChoices c = launcher::LoadResolutionChoices();
              if (v) c.games[key] = v; else c.games.erase(key);
              launcher::SaveResolutionChoices(c);
              XELOGI("XPS360 ui6: resolution for {} = {}", key,
                     v ? ScaleName(v) : std::string("Default"));
            }).detach();
          };
          rows.push_back(std::move(r));
          // XPS360 pq: this game's picture (its own toml).
          PictureRows(rows, file);
        }
        if (cat == kGoPerformance) {
          {
            // XPS360 lsfg (was fgen, parked): ps5_frame_gen_game in the
            // game's own toml: -1 Default, 0 Off, 3 AMD FSR 3, 2 Lossless
            // Scaling (1, MihawkGen's "on", shows as Default).
            const int v = options::SettingIntIn(file, "ps5_frame_gen_game", -1);
            const bool dll = options::LosslessDllInstalled();
            Row r;
            r.kind = Row::kChoice;
            r.label = "Frame generation";
            r.choices = {"Default", "Off", "AMD FSR 3", "Lossless Scaling"};
            r.choice = v == 0 ? 1 : v == 3 ? 2 : v == 2 ? 3 : 0;
            r.help = "Doubles the pictures on screen: a frame made between "
                     "each two. A 30 fps game shows 60; on a 120 Hz TV a 60 "
                     "fps game shows 120. It costs GPU time. Used the next "
                     "time the game starts.";
            r.choice_help = {
                FollowsHelp("Settings > Display",
                            options::FrameGenChoiceName(
                                options::FrameGenChoiceForAllGames())),
                "Never for this game",
                "AMD FSR 3 frame interpolation; works with no extra files",
                dll ? "Uses your own Lossless.dll from the Lossless Scaling "
                      "Steam app (found in /data/xps360/lossless)"
                    : "Lossless.dll not found: copy your own from the Lossless "
                      "Scaling Steam app to /data/xps360/lossless/ - until "
                      "then frame generation stays off"};
            r.act = [file](Row& row) {
              std::thread([file, c = row.choice] {
                const int value = c == 0   ? -1
                                  : c == 1 ? 0
                                  : options::FrameGenGameValue(
                                        c == 2 ? options::kFrameGenFsr3
                                               : options::kFrameGenLossless);
                options::SetSettingIn(file, "ps5_frame_gen_game",
                                      std::to_string(value));
              }).detach();
            };
            rows.push_back(std::move(r));
          }
          {
            // XPS360 gset: ps5_perf_overlay_game in the game's own toml.
            const int v = options::SettingIntIn(file, "ps5_perf_overlay_game", -1);
            static const char* const kModes[3] = {"Off", "FPS", "Full"};
            Row r;
            r.kind = Row::kChoice;
            r.label = "Performance overlay";
            r.choices = {"Default", "Off", "FPS", "Full"};
            r.choice = std::clamp(v + 1, 0, 3);
            r.help = "Numbers over this game: FPS, or full stats (frame times, "
                     "GPU, CPUs, compiles, memory). The Guide can change it while "
                     "you play.";
            r.choice_help = {
                FollowsHelp("Settings > Display",
                            kModes[std::clamp(int(cvars::ps5_perf_overlay), 0, 2)]),
                "Nothing over the game", "A small FPS counter", "Every number we measure"};
            r.act = [file](Row& row) {
              std::thread([file, c = row.choice] {
                options::SetSettingIn(file, "ps5_perf_overlay_game",
                                      std::to_string(c - 1));
              }).detach();
            };
            rows.push_back(std::move(r));
          }
          {
            // XPS360 dbnd: this game's debanding (its own toml).
            const int v = options::SettingIntIn(file, "ps5_deband_game", -1);
            Row r;
            r.kind = Row::kChoice;
            r.label = "Debanding";
            r.choices = {"Default", "Off", "On"};
            r.choice = std::clamp(v + 1, 0, 2);
            r.help = "Some games show colour fades as stripes (banding) in dark skies, fog and "
                     "glow. Debanding smooths them into an even fade; edges and texture detail "
                     "are kept.";
            r.choice_help = {
                FollowsHelp("Settings > Display", cvars::ps5_deband ? "On" : "Off"),
                "The game's own picture",
                "Smooth colour fades: no stripes in skies, fog and glow"};
            r.act = [file](Row& row) {
              std::thread([file, c = row.choice] {
                options::SetSettingIn(file, "ps5_deband_game", std::to_string(c - 1));
              }).detach();
            };
            rows.push_back(std::move(r));
          }
          {
            // XPS360 at: ps5_async_textures in the game's own toml (off).
            Row r;
            r.kind = Row::kToggle;
            r.label = "Async texture streaming";
            r.on = TomlBool(file, "ps5_async_textures", false);
            r.help = "Spreads big new textures over a few frames: fewer hitches "
                     "while a game streams, but a surface can show black for a "
                     "moment. Used the next time the game starts.";
            r.act = [file](Row& row) {
              std::thread([file, on = row.on] {
                options::SetSettingIn(file, "ps5_async_textures",
                                      on ? "true" : "false");
              }).detach();
            };
            rows.push_back(std::move(r));
          }
        }
        if (cat == kGoLanguage) {
          // XPS360 lang: this game's language / region (its own toml).
          LangRows(rows, file);
        }
        if (cat == kGoPatches) {
          // XPS360 go2: the game's DLC + title updates on top (was in Storage).
          rows.push_back(header("Content"));
          {
            Row r;
            r.kind = Row::kAction;
            r.label = "Downloadable Content & Updates";
            r.help = "Title updates and downloadable content you own for this "
                     "game: which update it uses, DLC on / off, install from "
                     "a USB drive or /data, or automatically on Play.";
            r.act = [this, gi, title](Row&) { Ui9OpenPage(100, gi, title, ""); };
            rows.push_back(std::move(r));
          }
          rows.push_back(header("Built-in fixes"));
          const auto fixes = options::BuiltinFixes(g.title_id, g.key);
          if (fixes.empty()) {
            rows.push_back(info("None for this game", "",
                                "XPS360's built-in fixes are switched on by "
                                "themselves for the discs they were tested with."));
          }
          for (const auto& f : fixes) {
            std::string what;
            for (const auto& w : f.what) what += (what.empty() ? "" : ", ") + w;
            const bool on = cvars::ps5_game_fixes && f.disc >= 0;
            rows.push_back(info(
                f.name,
                !cvars::ps5_game_fixes ? "Off (Settings > System)"
                : f.disc > 0           ? "On"
                : f.disc == 0          ? "On for that disc"
                                       : "Not this disc",
                TF("{}. {}{}", what,
                   f.disc > 0    ? i18n::T("Seen on this disc in its last session.")
                   : f.disc == 0 ? i18n::T("Turns on by itself if this is that disc "
                                           "(the game has not been played yet).")
                                 : TF("This disc's code ({:016X}) is another version.",
                                      f.seen_hash),
                   on ? i18n::T(" A patch you set below wins over it.") : "")));
          }
          // XPS360 gpatch: the community patches (xenia-canary/game-patches)
          // for this disc's version, off until turned on; the choice goes
          // into the game's own toml. XPS360 go2: only this disc's version.
          const auto patches = options::ListPatches(g);
          const bool gp_known = !patches.empty() && patches.front().seen_hash != 0;
          rows.push_back(header("Community patches"));
          if (patches.empty()) {
            rows.push_back(info("No patches for this version", "",
                                "XPS360 ships the community patches of "
                                "xenia-canary/game-patches; none is for this version "
                                "of the game's code. Your own .patch.toml files in "
                                "/data/xps360/patches show here too."));
          } else if (!gp_known) {
            rows.push_back(info("Version not known yet", "",
                                "Each patch is made for one exact version of the "
                                "game's code. This list shows every patch for the "
                                "title; after the game's first start only the ones "
                                "for this disc are listed."));
          }
          for (const auto& pr : patches) {
            std::string help = pr.description.empty() ? i18n::T(std::string("No description."))
                                                      : pr.description;
            if (!help.empty() && help.back() != '.' && help.back() != '!' &&
                help.back() != '?' && help.back() != ')') {
              help += '.';
            }
            if (!pr.author.empty()) help += TF("  By {}.", pr.author);
            if (pr.other) continue;  // XPS360 go2: never listed
            // XPS360 res / tpack: resolution / extended-EDRAM patches are
            // never applied and never listed (ListPatches leaves them out).
            if (pr.unsupported) continue;
            Row r;
            r.kind = Row::kToggle;
            r.label = pr.name;
            r.on = pr.on;
            r.help = TF("{}{}{}", help,
                        i18n::T(pr.builtin && !pr.user ? "  Built-in fix: on by default."
                                : pr.user              ? "  Set in your patch file."
                                                       : "  Off unless you turn it on."),
                        i18n::T("  Used the next time the game starts."));
            const Game gc = g;
            r.act = [this, gc, pr](Row& row) {
              std::thread([this, gc, pr, on = row.on] {
                std::string error;
                if (!options::SetPatch(gc, pr, on, &error)) {
                  XELOGE("XPS360 gpatch: patch '{}' not saved: {}", pr.name, error);
                  std::lock_guard<std::mutex> lock(page_mutex_);
                  page_messages_.push_back({"Patch not saved", error});
                }
              }).detach();
            };
            rows.push_back(std::move(r));
          }
          // XPS360 trainer: the game's Aurora trainer (its own file, or the
          // pack's one downloaded on the console) and its cheats, all off
          // until turned on; the choices go into the game's own toml.
          rows.push_back(header("Cheats"));
          TrainerRows(rows, g, file);
        }
        if (cat == kGoStorage) {
          // XPS360 sm: this game's saves (the save manager's game page).
          rows.push_back(header("Saved games"));
          if (!g.title_id) {
            rows.push_back(info("Saved games", "Not known yet",
                                "This game's title id is not known yet: open it once "
                                "from the library, then come back."));
          } else {
            size_t n = 0;
            uint64_t bytes = 0;
            for (const auto& gs : saves::List(g.title_id)) {
              n += gs.saves.size();
              bytes += gs.bytes;
            }
            Row r;
            r.kind = Row::kAction;
            r.label = "Saved games";
            r.icon = icons::kFolder;
            // XPS360 lang: the count in the app language ("1 save" / "{} saves").
            r.value = n ? TF("{}, {}", n == 1 ? i18n::T(std::string("1 save")) : TF("{} saves", n),
                             saves::SizeText(bytes))
                        : std::string("None yet");
            r.help = "This game's saves on the console, as on the Xbox 360's Memory "
                     "screen: copy one to a USB drive, back it up, restore a backup or "
                     "delete it (always asked first).";
            const uint32_t tid = g.title_id;
            r.act = [this, tid, gi, title](Row&) { SavesOpen(tid, gi, title); };
            rows.push_back(std::move(r));
          }
          rows.push_back(header("Caches"));
          const options::CacheSize cs = options::GameCacheSize(g);
          rows.push_back(info("Shader cache", options::SizeText(cs.shader_bytes),
                              "Saved graphics for this game."));
          rows.push_back(info("CPU code", options::SizeText(cs.cpu_bytes),
                              "Saved game code for faster starts."));
          {
            Row r;
            r.kind = Row::kAction;
            r.label = "Clear cache";
            // XPS360 bg (user): everything cached, so the next start is fully fresh.
            r.help = "Starts this game fresh. Your saves stay.";
            const Game gc = g;
            r.act = [this, gc, title](Row&) {
              Popup p;
              p.title = "Clear cache?";
              p.text = "Your saves stay.";
              p.items.push_back({"Clear cache", true, [this, gc] {
                                   std::thread([this, gc] {
                                     std::string report;
                                     const bool ok = options::ClearGameCache(gc, &report);
                                     std::lock_guard<std::mutex> lock(page_mutex_);
                                     page_messages_.push_back(
                                         {ok ? "Cache cleared" : "Cache", report, true});
                                   }).detach();
                                 }});
              p.items.push_back({"Cancel", true, nullptr});
              ShowPopup(std::move(p));
              popup_->focus = 1;
            };
            rows.push_back(std::move(r));
          }
          // XPS360 go2: DLC & updates moved to Patches & DLCs.
          // XPS360 ui8: where the game is + Remove from library (files stay).
          rows.push_back(header("Library"));
          {
            std::string root;
            const std::string drive =
                launcher::DriveName(g.external ? g.key : std::string(launcher::kGames), &root);
            rows.push_back(info("Location", g.missing ? "Drive not connected" : drive,
                                TF("{}{}", g.external ? g.key : "/data/xps360/" + g.key,
                                   g.container
                                       ? i18n::T("  (game package; its .data folder beside it)")
                                       : "")));
            Row r;
            r.kind = Row::kAction;
            r.label = "Remove from library";
            r.help = "Takes the game out of your games. Its files are not deleted; "
                     "Add Games brings it back.";
            r.act = [this, gi](Row&) { RemoveFromLibraryMenu(gi); };
            rows.push_back(std::move(r));
          }
          // XPS360 cov (GitHub issue #19): own cover + background (metro_cover.inc).
          CoverRows(rows, g, gi);
        }
        post(std::move(rows), TF("Game Options  \xC2\xB7  {}", i18n::T(kGoCats[cat].name)));
      }).detach();
      return;
    }
    case PageKind::kAchievements: {
      std::thread([this, snap, post, id] {
        const Game& g = snap->games[snap->game];
        const profile::GameAchievements ga = profile::ForTitle(g.title_id);
        std::vector<Row> rows;
        std::vector<PendingIcon> icons;
        // XPS360 trophy: PS5-style trophies - progress, the tier counts and
        // the game's platinum on top; each achievement its tier.
        const bool trophies = cvars::ps5_achievement_style == 1;
        trophy::Counts tc;
        if (trophies) {
          for (const auto& a : ga.list) {
            if (a.unlocked) ++tc.n[trophy::TierFor(a.gamerscore)];
          }
          const bool plat = ga.known && ga.total > 0 && ga.unlocked == ga.total;
          if (plat) tc.n[trophy::kPlatinum] = 1;
          if (ga.total > 0) {
            const int pct = ga.unlocked * 100 / ga.total;
            Row p;
            p.kind = Row::kInfo;
            p.label = "Progress";
            p.value = fmt::format("{} %", pct);
            p.bar = float(pct) / 100.0f;
            p.help = "Trophies earned in this game.";
            rows.push_back(std::move(p));
            Row c;
            c.kind = Row::kInfo;
            c.label = "Trophies earned";
            c.counts = true;
            c.tcounts = tc;
            c.help = "< 20 G = bronze, 20-49 G = silver, 50 G or more = gold; "
                     "every achievement = the platinum.";
            rows.push_back(std::move(c));
          }
          if (ga.known && ga.total > 0) {
            Row r;
            r.kind = Row::kInfo;
            r.tall = true;
            r.label = g.Name();
            r.sub = plat ? "Platinum trophy  \xC2\xB7  every trophy earned"
                         : TF("Platinum trophy  \xC2\xB7  earn all {} trophies", ga.total);
            r.value = "Platinum";
            r.trophy = trophy::kPlatinum;
            r.tier_pic = true;
            r.dim = !plat;
            rows.push_back(std::move(r));
          }
        }
        for (const auto& a : ga.list) {
          Row r;
          r.kind = Row::kInfo;
          r.tall = true;
          // ui7: the SPA's own flag (not shown before it is unlocked).
          const bool secret = !a.unlocked && (a.secret || a.name.empty());
          r.label = secret ? "Secret achievement" : a.name;
          r.sub = secret ? "Keep playing to unlock it."
                  : !a.unlocked && !a.locked_description.empty() ? a.locked_description
                                                                  : a.description;
          if (a.unlocked && a.when) {
            char buf[48];
            std::time_t tt = std::time_t(a.when);
            std::tm tmv{};
            localtime_r(&tt, &tmv);
            // XPS360 lang: English as before; other languages a numeric date.
            if (i18n::Current() == i18n::kEnglish) {
              std::strftime(buf, sizeof(buf), "Unlocked %d %b %Y", &tmv);
            } else {
              char day[24];
              std::strftime(day, sizeof(day), "%Y-%m-%d", &tmv);
              std::snprintf(buf, sizeof(buf), "%s", TF("Unlocked {}", day).c_str());
            }
            r.sub = r.sub.empty() ? std::string(buf) : TF("{}   ·   {}", r.sub, buf);
          }
          r.value = fmt::format("{}G", a.gamerscore);
          if (trophies) {  // XPS360 trophy
            r.trophy = trophy::TierFor(a.gamerscore);
            r.value = trophy::TierName(r.trophy);
          }
          r.icon = a.unlocked ? icons::kTrophy : icons::kLockClosed;
          r.dim = !a.unlocked;
          r.tag = a.id;
          if (a.unlocked) {
            const std::string data = launcher::ReadSmallFile(
                fmt::format("/data/xps360/launcher/ach/{:08X}/{}.png", g.title_id, a.id));
            int w = 0, h = 0, n = 0;
            if (!data.empty()) {
              if (uint8_t* px = stbi_load_from_memory(
                      reinterpret_cast<const uint8_t*>(data.data()), int(data.size()),
                      &w, &h, &n, 4)) {
                PendingIcon pi;
                pi.page = id;
                pi.tag = a.id;
                pi.img.w = w;
                pi.img.h = h;
                pi.img.rgba.assign(px, px + size_t(w) * h * 4);
                stbi_image_free(px);
                icons.push_back(std::move(pi));
              }
            }
          }
          rows.push_back(std::move(r));
        }
        if (rows.empty()) {
          Row r;
          r.kind = Row::kInfo;
          r.label = "No achievements known yet";
          r.help = "The list comes from the game's own files; it shows once the "
                   "dashboard has read this game.";
          rows.push_back(std::move(r));
        }
        post(std::move(rows),
             trophies && (ga.known || ga.unlocked)  // XPS360 trophy
                 ? TF("Trophies  \xC2\xB7  {} of {} earned  \xC2\xB7  {} %",
                      ga.unlocked, ga.total, ga.total ? ga.unlocked * 100 / ga.total : 0)
             : ga.known || ga.unlocked
                 ? TF("{} of {} unlocked,  G {} of {}", ga.unlocked, ga.total,
                      ga.score_unlocked, ga.score_total)
                 : std::string("Achievements"));
        std::lock_guard<std::mutex> lock(page_mutex_);
        for (auto& pi : icons) page_icons_.push_back(std::move(pi));
      }).detach();
      return;
    }
    case PageKind::kStorage: {
      std::thread([this, snap, post, header, info] {
        std::vector<Row> rows;
        const options::CacheSize all = options::AllCacheSize();
        // XPS360 uifix1: free space of the console and each connected drive.
        rows.push_back(header("Free space"));
        for (const freespace::Drive& d : freespace::Drives()) {
          rows.push_back(info(d.name, TF("{} free", freespace::Text(d.free)),
                              d.total > 0 ? TF("{} free of {} ({}).", freespace::Text(d.free),
                                               freespace::Text(d.total), d.path)
                                          : d.path));
        }
        // XPS360 sm: the save manager (every game's saves).
        rows.push_back(header("Game saves"));
        {
          size_t games = 0, n = 0;
          uint64_t bytes = 0;
          for (const auto& gs : saves::List()) {
            ++games;
            n += gs.saves.size();
            bytes += gs.bytes;
          }
          Row r;
          r.kind = Row::kAction;
          r.label = "Saved games";
          r.icon = icons::kFolder;
          r.value = games == 1 ? TF("1 game, {}", saves::SizeText(bytes))
                    : games    ? TF("{} games, {}", games, saves::SizeText(bytes))
                               : std::string("None yet");
          r.help = TF(
              "Every game's saves ({} in all), as on the Xbox 360's Memory screen: "
              "copy them to a USB drive, back them up, restore a backup or delete "
              "them (always asked first).",
              n);
          r.act = [this](Row&) { SavesOpen(0, -1, ""); };
          rows.push_back(std::move(r));
        }
        rows.push_back(header("Every game"));  // XPS360 gocat: was "All games"
        {
          Row r;
          r.kind = Row::kAction;
          r.label = "Clear all caches";
          r.value = options::SizeText(all.total());
          r.help = "Deletes every game's shader and CPU caches and the driver's "
                   "cache. Every game starts fresh (slower at first). Game saves "
                   "and settings stay.";
          r.act = [this](Row&) {
            Popup p;
            p.title = "Clear all caches?";
            p.text = "Every game's shader and CPU caches are deleted. Game saves "
                     "and settings stay.";
            p.items.push_back({"Clear all caches", true, [this] {
                                 std::thread([this] {
                                   std::string report;
                                   const bool ok = options::ClearAllCaches(&report);
                                   std::lock_guard<std::mutex> lock(page_mutex_);
                                   page_messages_.push_back(
                                       {ok ? "Caches cleared" : "Caches", report, true});
                                 }).detach();
                               }});
            p.items.push_back({"Cancel", true, nullptr});
            ShowPopup(std::move(p));
            popup_->focus = 1;
          };
          rows.push_back(std::move(r));
        }
        rows.push_back(info("Shader caches", options::SizeText(all.shader_bytes),
                            "Graphics caches of every game and the driver."));
        rows.push_back(info("CPU code", options::SizeText(all.cpu_bytes),
                            "Native code packs of every game."));
        rows.push_back(header("By game"));
        std::vector<std::pair<uint64_t, Row>> by_size;
        for (size_t i = 0; i < snap->games.size(); ++i) {
          const Game& g = snap->games[i];
          const options::CacheSize s = options::GameCacheSize(g);
          Row r;
          r.kind = Row::kAction;
          r.label = snap->titles[i];
          r.value = options::SizeText(s.total());
          r.help = "Clear this game's cache. Your saves stay.";
          const std::string title = snap->titles[i];
          r.act = [this, g, title](Row&) {
            Popup p;
            p.title = "Clear cache?";
            p.text = "Your saves stay.";
            p.items.push_back({"Clear cache", true, [this, g] {
                                 std::thread([this, g] {
                                   std::string report;
                                   const bool ok = options::ClearGameCache(g, &report);
                                   std::lock_guard<std::mutex> lock(page_mutex_);
                                   page_messages_.push_back(
                                       {ok ? "Cache cleared" : "Cache", report, true});
                                 }).detach();
                               }});
            p.items.push_back({"Cancel", true, nullptr});
            ShowPopup(std::move(p));
            popup_->focus = 1;
          };
          by_size.push_back({s.total(), std::move(r)});
        }
        std::stable_sort(by_size.begin(), by_size.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        for (auto& [s, r] : by_size) rows.push_back(std::move(r));
        rows.push_back(header("Pictures"));
        {
          uint64_t art = 0;
          int files = 0;
          std::function<void(const std::string&)> walk = [&](const std::string& p) {
            struct stat st {};
            if (stat(p.c_str(), &st) != 0) return;
            if (!S_ISDIR(st.st_mode)) {
              art += uint64_t(st.st_size);
              ++files;
              return;
            }
            if (DIR* d = opendir(p.c_str())) {
              while (dirent* e = readdir(d)) {
                const std::string n = e->d_name;
                if (n != "." && n != "..") walk(p + "/" + n);
              }
              closedir(d);
            }
          };
          walk("/data/xps360/launcher/art");
          rows.push_back(info("Game art", options::SizeText(art),
                              "Box art, backgrounds and game details the "
                              "dashboard downloaded. Kept."));
        }
        post(std::move(rows), "Saves and caches on this console.");
      }).detach();
      return;
    }
    default:
      break;
  }

  // The quick pages, built right here.
  std::vector<Row> rows;
  std::string subtitle;
  switch (kind) {
    case PageKind::kDisplay: {
      subtitle = "How games are shown on your TV.";
      // XPS360 ctrl: the Resolution page's rows (its tile is Controller now).
      rows.push_back(header("Resolution"));
      {
        const launcher::ResolutionChoices rc = launcher::LoadResolutionChoices();
        Row s;
        s.kind = Row::kChoice;
        s.label = "Resolution scale";  // XPS360 gocat: was "... for all games"
        s.choices = {ScaleName(1), ScaleName(2), ScaleName(3)};
        s.choice = (rc.def ? rc.def : launcher::kResolutionBuiltIn) - 1;
        s.help = "How sharp every game draws. A game's own choice (Game Options) "
                 "wins. Used the next time a game starts.";
        s.choice_help = {"Most stable, the default", "Sharper, heavier on the GPU",
                         "Very heavy"};
        s.act = [](Row& row) {
          std::thread([v = row.choice + 1] {
            launcher::ResolutionChoices c = launcher::LoadResolutionChoices();
            c.def = v;
            launcher::SaveResolutionChoices(c);
            XELOGI("XPS360 ui6: resolution for all games = {}", ScaleName(v));
          }).detach();
        };
        rows.push_back(std::move(s));
        // XPS360 go3 (user): no list of the games with their own resolution.
      }
      rows.push_back(header("Screen"));
      Row r;
      r.kind = Row::kChoice;
      r.label = "Picture shape";
      r.choices = {"Keep the game's shape", "Stretch to the screen"};
      r.choice = cvars::present_letterbox ? 0 : 1;
      r.help = "Keep: the game keeps its own shape, with bars when it is not "
               "16:9. Stretch: fills the whole screen (4:3 games look wide). "
               "Used the next time a game starts.";
      r.act = [](Row& row) {
        cvars::present_letterbox = row.choice == 0;
        std::thread([v = row.choice == 0] {
          options::SetSetting("present_letterbox", v ? "true" : "false");
        }).detach();
      };
      rows.push_back(std::move(r));
      {
        // XPS360 gset: the performance overlay for all games.
        Row o;
        o.kind = Row::kChoice;
        o.label = "Performance overlay";
        o.choices = {"Off", "FPS", "Full"};
        o.choice = std::clamp(int(cvars::ps5_perf_overlay), 0, 2);
        o.help = "In games: FPS shows a small counter in the corner; Full adds "
                 "frame times, GPU, CPUs, compiles and memory. A game's own "
                 "choice (Game Options, or the Guide) wins.";
        o.choice_help = {"Nothing over the game", "A small FPS counter",
                         "Every number we measure"};
        o.act = [](Row& row) {
          cvars::ps5_perf_overlay = row.choice;
          std::thread([v = row.choice] {
            options::SetSetting("ps5_perf_overlay", std::to_string(v));
          }).detach();
        };
        rows.push_back(std::move(o));
      }
      {
        // XPS360 dbnd (user: in Performance): debanding for all games.
        Row d;
        d.kind = Row::kChoice;
        d.label = "Debanding";
        d.choices = {"Off", "On"};
        d.choice = std::clamp(int(cvars::ps5_deband), 0, 1);
        d.help = "Some games show colour fades as stripes (banding) in dark skies, fog and "
                 "glow. Debanding smooths them into an even fade; edges and texture detail "
                 "are kept.";
        d.choice_help = {"The game's own picture",
                         "Smooth colour fades: no stripes in skies, fog and glow"};
        d.act = [](Row& row) {
          cvars::ps5_deband = row.choice;
          std::thread([v = row.choice] {
            options::SetSetting("ps5_deband", std::to_string(v));
          }).detach();
        };
        rows.push_back(std::move(d));
      }
      {
        // XPS360 lsfg: frame generation for all games (ps5_frame_gen +
        // ps5_frame_gen_method). Off by default.
        const bool dll = options::LosslessDllInstalled();
        Row g;
        g.kind = Row::kChoice;
        g.label = "Frame generation";
        g.choices = {"Off", "AMD FSR 3", "Lossless Scaling"};
        g.choice = options::FrameGenChoiceForAllGames();
        g.help = "Doubles the pictures on screen: a frame made between each "
                 "two. A 30 fps game shows 60; on a 120 Hz TV a 60 fps game "
                 "shows 120. It costs GPU time. A game's own choice (Game "
                 "Options, or the Guide) wins. Used the next time a game "
                 "starts.";
        g.choice_help = {
            "No generated frames",
            "AMD FSR 3 frame interpolation; works with no extra files",
            dll ? "Uses your own Lossless.dll from the Lossless Scaling Steam "
                  "app (found in /data/xps360/lossless)"
                : "Lossless.dll not found: copy your own from the Lossless "
                  "Scaling Steam app to /data/xps360/lossless/ - until then "
                  "frame generation stays off"};
        g.act = [](Row& row) { options::SetFrameGenForAllGames(row.choice); };
        rows.push_back(std::move(g));
      }
      {
        // XPS360 120hz (v1.1): 120 Hz output (app_ps5/vclock_ps5.cc). The
        // dashboard itself stays at 60 Hz; the game's start asks the TV.
        // XPS360 fg120: also for frame generation (same cvar).
        const char* tv = xps360_tv_120hz_answer > 0
                             ? " Your TV reports 120 Hz."
                             : xps360_tv_120hz_answer == -2
                                   ? ""
                                   : " Your TV does not report 120 Hz: games "
                                     "stay at 60 Hz.";
        rows.push_back(toggle(
            "120 Hz for FPS patches and frame generation",
            &cvars::ps5_120hz_fps_patches, "ps5_120hz_fps_patches",
            TF("{}{}", i18n::T("A game with an unlocked-FPS patch on (Game "
                               "Options > Patches) or with frame generation on "
                               "switches the TV to 120 Hz when the TV takes it."),
               i18n::T(tv))
                .c_str()));
      }
      Row q;
      q.kind = Row::kChoice;
      q.label = "Dashboard sharpness";
      q.choices = {"4K", "1440p", "1080p"};
      q.choice = cvars::ps5_launcher_v2_height >= 2160 ? 0
                 : cvars::ps5_launcher_v2_height >= 1440 ? 1 : 2;
      q.help = "The size the dashboard draws at before the TV picture. 4K is "
               "the sharpest. Used the next time the dashboard opens.";
      q.act = [](Row& row) {
        static const int kH[3] = {2160, 1440, 1080};
        const int h = kH[std::clamp(row.choice, 0, 2)];
        std::thread([h] {
          options::SetSetting("ps5_launcher_v2_height", std::to_string(h));
        }).detach();
      };
      rows.push_back(std::move(q));
      // XPS360 pq: anisotropic filtering, AA, CAS, brightness, upscaling.
      rows.push_back(header("Picture"));
      PictureRows(rows, std::string());
      break;
    }
    case PageKind::kController: {
      // XPS360 ctrl: the button map page (metro_controller.inc draws it).
      CtrlLoad(game);
      subtitle = "Button mapping";
      break;
    }
    case PageKind::kSound: {
      subtitle = "Dashboard sounds and games' audio output.";
      rows.push_back(toggle("Dashboard sounds", &cvars::ps5_ui_sounds, "ps5_ui_sounds",
                            "The dashboard's and the Guide's sounds (from your "
                            "console's system update, or your own sound pack)."));
      Row v;
      v.kind = Row::kChoice;
      v.label = "Volume";
      for (int i = 0; i <= 10; ++i) v.choices.push_back(std::to_string(i * 10) + " %");
      v.choice = std::clamp((cvars::ps5_ui_volume + 5) / 10, 0, 10);
      v.help = "How loud the dashboard's sounds are. Games are not changed.";
      v.act = [this](Row& row) {
        cvars::ps5_ui_volume = row.choice * 10;
        Feedback(sound::Cue::kMove);
        std::thread([n = row.choice * 10] {
          options::SetSetting("ps5_ui_volume", std::to_string(n));
        }).detach();
      };
      rows.push_back(std::move(v));
      // XPS360 a51: how games' sound leaves the console (apu/audio_out_ps5.cc).
      rows.push_back(header("Games"));
      {
        Row r;
        r.kind = Row::kChoice;
        r.label = "Audio output";
        r.choices = {"Stereo", "5.1 surround"};
        r.choice = std::clamp(int(cvars::ps5_audio_output), 0, 1);
        r.help = "How games' sound goes out. Used the next time a game starts.";
        r.choice_help = {"For TV speakers and most setups. The game's 5.1 mixed to two.",
                         "For home theater systems: the game's 5.1 sound, each "
                         "channel to its own speaker."};
        r.act = [](Row& row) {
          cvars::ps5_audio_output = uint32_t(row.choice);
          std::thread([n = row.choice] {
            options::SetSetting("ps5_audio_output", std::to_string(n));
          }).detach();
        };
        rows.push_back(std::move(r));
      }
      break;
    }
    case PageKind::kPadFeel: {
      // XPS360 ctrl: the controller's feel (was in Settings > Sound).
      subtitle = "The controller's feel in games and in the dashboard.";
      // XPS360 hapt: games' rumble on the HD haptics + adaptive triggers
      // (app_ps5/pad_feel_ps5.cc).
      rows.push_back(header("In games"));
      rows.push_back(toggle("HD haptics", xps360::padfeel::HdHapticsCvar(),
                            "ps5_hd_haptics",
                            "Games' rumble on the DualSense's HD haptics: the "
                            "heavy motor deep in the left grip, the light one "
                            "sharper in the right. Off: the plain vibration."));
      {
        Row r;
        r.kind = Row::kChoice;
        r.label = "Rumble strength";
        for (int i = 0; i <= 10; ++i) r.choices.push_back(std::to_string(i * 10) + " %");
        r.choice = std::clamp((*xps360::padfeel::IntensityCvar() + 5) / 10, 0, 10);
        r.help = "How strong games' rumble is (HD haptics and the plain vibration). "
                 "0 % = no rumble.";
        r.act = [](Row& row) {
          *xps360::padfeel::IntensityCvar() = row.choice * 10;
          std::thread([n = row.choice * 10] {
            options::SetSetting("ps5_hd_haptics_intensity", std::to_string(n));
          }).detach();
        };
        rows.push_back(std::move(r));
      }
      {
        Row r;
        r.kind = Row::kChoice;
        r.label = "Adaptive triggers";
        r.choices = {"Off", "By game", "Light", "Strong", "Pedals", "Gun trigger"};
        r.choice = std::clamp(*xps360::padfeel::TriggersCvar(), 0, 5);
        r.help = "L2 / R2 resistance in games. By game: racing games get pedals, "
                 "shooters a gun trigger, others none. A game's toml can set its "
                 "own (ps5_adaptive_triggers_game). Off in the Guide.";
        r.choice_help = {"No resistance", "Pedals or gun trigger by game",
                         "Light on both", "Firm on both",
                         "R2 gas, L2 firm brake", "R2 gives way like a trigger"};
        r.act = [](Row& row) {
          *xps360::padfeel::TriggersCvar() = row.choice;
          std::thread([n = row.choice] {
            options::SetSetting("ps5_adaptive_triggers", std::to_string(n));
          }).detach();
        };
        rows.push_back(std::move(r));
      }
      // XPS360 nt: the light bar as the 360's Ring of Light.
      rows.push_back(toggle("Light bar shows player", xps360::padfeel::LightBarCvar(),
                            "ps5_pad_light_player",
                            "In games each controller's light shows its player, as "
                            "the 360's Ring of Light: player 1 green, 2 blue, 3 red, "
                            "4 yellow. Off: the PS5's own colours."));
      {
        Row r;
        r.kind = Row::kAction;
        r.label = "Test the controller";
        r.help = "4 seconds: heavy rumble (left), light rumble (right), both "
                 "pulsing, and the trigger setting on L2 / R2.";
        r.act = [](Row&) { xps360::padfeel::Test(); };
        rows.push_back(std::move(r));
      }
      rows.push_back(header("In the dashboard"));
      Row h = toggle("Controller haptics", &cvars::ps5_ui_haptics, "ps5_ui_haptics",
                     "Short DualSense ticks when you move, choose and go back, and "
                     "the Xbox green light bar.");
      auto base = h.act;
      h.act = [base](Row& row) {
        base(row);
        if (row.on) haptics::Start();
      };
      rows.push_back(std::move(h));
      break;
    }
    case PageKind::kProfile: {
      subtitle = "You on this console.";
      Row a = info("Gamertag", snap->gamertag,
                   std::string(cvars::ps5_ui_gamertag) != "Player"
                       ? "Your own name from settings.toml (ps5_ui_gamertag)."
                       : "Your PSN online name. Another name: ps5_ui_gamertag "
                         "in settings.toml.");
      a.tex = avatar_tex_;
      rows.push_back(std::move(a));
      if (cvars::ps5_achievement_style == 1) {
        // XPS360 trophy: the trophies instead of the gamerscore.
        Row t = info("Trophies", "", "Every achievement you unlocked on this console, "
                                     "as PS5-style trophies.");
        t.counts = true;
        t.tcounts = profile_trophies_;
        rows.push_back(std::move(t));
      } else {
        rows.push_back(info("Gamerscore", std::to_string(snap->gamerscore) + " G",
                            "Every achievement you unlocked on this console."));
      }
      rows.push_back(info("Gamer picture", snap->avatar ? "PSN avatar" : "XPS360 picture",
                          "Your PSN avatar from the console, when it can be read."));
      if (std::string(cvars::ps5_ui_gamertag) != "Player") {
        Row r;
        r.kind = Row::kAction;
        r.label = "Use my PSN online name";
        r.help = "Drops the name set in settings.toml.";
        r.act = [this](Row&) {
          cvars::ps5_ui_gamertag = "Player";
          std::thread([] { options::SetSetting("ps5_ui_gamertag", "\"Player\""); }).detach();
          RebuildTop();
        };
        rows.push_back(std::move(r));
      }
      break;
    }
    case PageKind::kLauncher: {
      subtitle = "The dashboard itself.";
      Row t;
      t.kind = Row::kAction;
      t.label = "Theme";
      t.value = snap->theme_name;
      t.help = "The dashboard's wallpaper.";
      t.act = [this](Row&) {
        theme_page_ = true;
        theme_closing_ = false;
        theme_t0_ = now_;
        theme_focus_ = wall_;
        Feedback(sound::Cue::kSelect);
        XELOGI("XPS360 ui: Settings > Launcher > Theme");
      };
      rows.push_back(std::move(t));
      {
        // XPS360 ui7: U9 / U10 - the same dashboard in the 2008 NXE look or
        // the 2005 Blades look (launcher/style.txt).
        Row s;
        s.kind = Row::kChoice;
        s.label = "Dashboard style";
        s.choices = {"Metro (2012)", "NXE (2008)", "Blades (2005)"};
        s.choice = std::clamp(style_, 0, 2);
        s.help = "The look of home, games and settings. Your games, pins and "
                 "settings stay the same.";
        s.choice_help = {"Tiles and pivots", "Channels and cards", "Blades and tabs"};
        s.act = [this](Row& row) { SetStyle(row.choice, true); };
        rows.push_back(std::move(s));
      }
      {
        // XPS360 trophy: how unlocks show - the 360's achievements or the
        // PS5's own trophy notifications and trophy lists.
        Row s;
        s.kind = Row::kChoice;
        s.label = "Achievement style";
        s.choices = {"Xbox 360 achievements", "PS5 trophies"};
        s.choice = std::clamp(int(cvars::ps5_achievement_style), 0, 1);
        s.help = "How unlocks show in games and in your lists.";
        s.choice_help = {"The 360 pop-up and gamerscore",
                         "The PS5's own trophy notification and sound; bronze, "
                         "silver, gold and platinum lists"};
        s.act = [this](Row& row) {
          cvars::ps5_achievement_style = row.choice;
          std::thread([v = row.choice] {
            options::SetSetting("ps5_achievement_style", std::to_string(v));
          }).detach();
          profile_checked_ = -100;  // the profile corner again
          XELOGI("XPS360 trophy: achievement style {}",
                 row.choice ? "PS5 trophies" : "Xbox 360 achievements");
        };
        rows.push_back(std::move(s));
      }
      // XPS360 nt: XPS360's own events as PS5 system notifications.
      rows.push_back(toggle("PS5 notifications", &cvars::ps5_notifications,
                            "ps5_notifications",
                            "A PS5 notification when the system update is installed, "
                            "a game is added, the Trainers Pack is downloaded, an "
                            "update is installed for a game or a new XPS360 is out."));
      {
        // XPS360 go3: plays once by itself; On here = every start, and stays.
        Row r = toggle("Boot intro", &cvars::ps5_boot_intro, "ps5_boot_intro",
                       "The Xbox 360 boot animation when the app opens (from "
                       "your console's system update). It plays once after the "
                       "update; turn it on to see it at every start. Cross skips it.");
        r.act = [](Row& row) {
          cvars::ps5_boot_intro = row.on;
          std::thread([on = row.on] {
            options::SetSetting("ps5_boot_intro_seen", "true");  // the user's choice
            options::SetSetting("ps5_boot_intro", on ? "true" : "false");
          }).detach();
        };
        rows.push_back(std::move(r));
      }
      rows.push_back(toggle("Download game art", &cvars::ps5_ui_art_download,
                            "ps5_ui_art_download",
                            "Box art, backgrounds and game details from Microsoft's "
                            "public servers, kept on the console."));
      break;
    }
    case PageKind::kSystem: {
      subtitle = "While you play.";
      rows.push_back(toggle("In-game Guide", &cvars::ps5_guide_overlay, "ps5_guide_overlay",
                            "Hold the touchpad click in a game to open the 360-style "
                            "Guide: Resume, Quit to Dashboard, Game Details, Settings. "
                            "A quick touchpad click is the Xbox Back button."));
      rows.push_back(toggle("Pause the game in the Guide", &cvars::ps5_guide_pause,
                            "ps5_guide_pause",
                            "The game stands still while the Guide is open (needs "
                            "the In-game Guide)."));
      rows.push_back(toggle("Achievement pop-ups", &cvars::ps5_achievement_toast,
                            "ps5_achievement_toast",
                            "The 360-style \"Achievement unlocked\" pop-up in games."));
      rows.push_back(toggle("Built-in game fixes", &cvars::ps5_game_fixes, "ps5_game_fixes",
                            "XPS360's known fixes for tested discs (for example "
                            "60 FPS in GTA San Andreas, Gears of War shading). "
                            "A game's own patch settings still win."));
      // XPS360 tpack: the whole Aurora trainer pack (metro_trainer.inc).
      rows.push_back(header("Cheats"));
      TrainerPackRow(rows);
      // XPS360 lang: the games' language and the console's region.
      rows.push_back(header("Language and region"));
      LangRows(rows, std::string());
      // XPS360 upd: the in-app updater (metro_update.inc).
      rows.push_back(header("Updates"));
      UpdateRows(rows);
      break;
    }
    case PageKind::kAbout: {
      subtitle = "XPS360, an Xbox 360 emulator for PS5.";
      {
        // XPS360 ui7 (user): the developer first, prominent.
        Row dev = info("Developer: AZiZ", "", "XPS360 is made by AZiZ.");
        dev.tall = true;
        dev.sub = "XPS360, an Xbox 360 emulator for PS5";
        dev.icon = icons::kPerson;
        rows.push_back(std::move(dev));
      }
      rows.push_back(info("XPS360", options::BuildText(), "Built on Xenia Edge."));
      rows.push_back(header("Credits and licences"));
      for (const auto& c : options::Credits()) {
        rows.push_back(info(c.name, c.licence, c.what));
      }
      rows.push_back(header("Notes"));
      rows.push_back(info("Licence texts", "in the app",
                          "The OFL text of the font and the icon licences ship "
                          "inside the app."));
      rows.push_back(info("No Microsoft files", "",
                          "The dashboard art, sounds and the boot intro come from "
                          "your own console's system update; game art from "
                          "Microsoft's public servers. None of it ships in the app."));
      break;
    }
    default:
      break;
  }
  post(std::move(rows), subtitle);
}

// XPS360 trophy: the console's own tier trophies (notify::TierPicture: the
// system's trophy.zip frames, whole and transparent), loaded once on a
// worker when the trophy style is on; until then / without them trophy.h's
// drawn shape. DrawTier is the one place every tier icon is drawn.
void MetroHome::TrophyTick() {
  // Tried again every 3 s (10 times): at the first start the avatar payload
  // copies the pictures out a moment after the dashboard is up.
  if (tier_state_ == 0 && cvars::ps5_achievement_style == 1 && tier_tries_ < 10 &&
      now_ >= tier_retry_at_) {
    tier_state_ = 1;
    ++tier_tries_;
    std::thread([this] {
      __real_pthread_set_name_np(pthread_self(), "XPS360 UI trophies");
      std::vector<uint8_t> px[4];
      for (int t = 0; t < 4; ++t) {
        if (tier_tex_[t] == kAnyTexture) notify::TierPicture(t, 128, &px[t]);
      }
      std::lock_guard<std::mutex> lock(page_mutex_);
      for (int t = 0; t < 4; ++t) tier_px_[t] = std::move(px[t]);
      tier_px_ready_ = true;
    }).detach();
  }
  if (tier_state_ == 1) {
    std::lock_guard<std::mutex> lock(page_mutex_);
    if (!tier_px_ready_) return;
    for (int t = 0; t < 4; ++t) {
      if (tier_px_[t].size() == size_t(128) * 128 * 4) {
        tier_tex_[t] = renderer_->CreateTexture(128, 128, tier_px_[t].data());
      }
      std::vector<uint8_t>().swap(tier_px_[t]);
    }
    tier_px_ready_ = false;
    bool all = true;
    for (int t = 0; t < 4; ++t) all &= tier_tex_[t] != kAnyTexture;
    tier_state_ = all ? 2 : 0;
    tier_retry_at_ = now_ + 3.0;
  }
}

void MetroHome::DrawTier(Canvas& cv, float cx, float cy, float size, int tier) {
  if (tier_tex_[tier & 3] != kAnyTexture) {
    cv.Image(tier_tex_[tier & 3], cx - size / 2, cy - size / 2, size, size);
  } else {
    trophy::Draw(cv, cx, cy, size, tier);
  }
}

// Rows / pictures / messages the workers made.
void MetroHome::ApplyPageUpdates() {
  TrophyTick();  // XPS360 trophy
  Ui9Tick();  // XPS360 ui9
  TrainerPackTick();  // XPS360 tpack
  UpdateTick();       // XPS360 upd
  std::vector<PageRows> rows;
  std::vector<PendingIcon> icons;
  std::vector<PageMessage> messages;
  {
    std::lock_guard<std::mutex> lock(page_mutex_);
    rows.swap(page_rows_);
    messages.swap(page_messages_);
    // At most 4 pictures a frame.
    const size_t n = std::min<size_t>(4, page_icons_.size());
    icons.assign(std::make_move_iterator(page_icons_.begin()),
                 std::make_move_iterator(page_icons_.begin() + n));
    page_icons_.erase(page_icons_.begin(), page_icons_.begin() + n);
  }
  for (PageRows& pr : rows) {
    for (auto& p : pages_) {
      if (p->id != pr.id) continue;
      // A rebuild keeps the focus on the same row.
      const std::string was =
          p->focus >= 0 && p->focus < int(p->rows.size()) ? p->rows[p->focus].label : "";
      // Textures the old rows had stay with the page (freed on close).
      p->rows = std::move(pr.rows);
      if (!pr.subtitle.empty()) p->subtitle = pr.subtitle;
      p->loading = false;
      int f = -1;
      for (size_t i = 0; i < p->rows.size(); ++i) {
        if (p->rows[i].kind == Row::kHeader) continue;
        if (f < 0) f = int(i);
        if (!was.empty() && p->rows[i].label == was) {
          f = int(i);
          break;
        }
      }
      p->focus = std::max(0, f);
    }
  }
  for (PendingIcon& pi : icons) {
    for (auto& p : pages_) {
      if (p->id != pi.page) continue;
      const TextureId tex = renderer_->CreateTexture(pi.img.w, pi.img.h, pi.img.rgba.data());
      p->textures.push_back(tex);
      for (Row& r : p->rows) {
        if (r.tag == pi.tag && (r.icon == icons::kTrophy || r.pic)) r.tex = tex;
      }
    }
  }
  for (PageMessage& m : messages) {
    if (m.refresh) {
      // A clear changed sizes: the pages under it show the new ones.
      for (auto& p : pages_) {
        if (p->kind == PageKind::kStorage || p->kind == PageKind::kGameOptions ||
            int(p->kind) == kGoCatPage) {  // XPS360 gocat
          BuildPage(p->id, p->kind, p->game);
        }
      }
    }
    ShowMessage(m.title, m.text);
  }
}

void MetroHome::ClosePage() {
  Page& p = *pages_.back();
  p.closing = true;
  p.t0 = now_;
  Feedback(sound::Cue::kBack);
}

void MetroHome::PageInput(uint16_t buttons, uint16_t pressed, int lx, int ly,
                          float dt, bool go_pressed) {
  using namespace xe::hid;
  Page& p = *pages_.back();
  if (p.closing) return;
  if (pressed & X_INPUT_GAMEPAD_B) {
    ClosePage();
    return;
  }
  if (p.loading || p.rows.empty()) return;
  auto step = [&](int dir) {
    const int n = int(p.rows.size());
    for (int i = p.focus + dir; i >= 0 && i < n; i += dir) {
      if (p.rows[i].kind != Row::kHeader) {
        p.focus = i;
        Feedback(sound::Cue::kMove);
        return;
      }
    }
  };
  // Up / down with repeat (380 ms, then every 90 ms).
  const bool up = (buttons & X_INPUT_GAMEPAD_DPAD_UP) || ly > 20000;
  const bool down = (buttons & X_INPUT_GAMEPAD_DPAD_DOWN) || ly < -20000;
  const int vdir = up == down ? 0 : (up ? -1 : 1);
  if (vdir != page_vdir_) {
    page_vdir_ = vdir;
    page_repeat_ = 0.38f;
    if (vdir) step(vdir);
  } else if (vdir) {
    page_repeat_ -= dt;
    if (page_repeat_ <= 0) {
      page_repeat_ = 0.09f;
      step(vdir);
    }
  }
  const int hdir = lx < -20000 ? -1 : lx > 20000 ? 1 : 0;
  const bool left = (pressed & X_INPUT_GAMEPAD_DPAD_LEFT) || (hdir == -1 && page_hdir_ != -1);
  const bool right = (pressed & X_INPUT_GAMEPAD_DPAD_RIGHT) || (hdir == 1 && page_hdir_ != 1);
  page_hdir_ = hdir;
  // L2 / R2: a page up / down.
  if ((trig_l_ && !page_lt_) || (trig_r_ && !page_rt_)) {
    for (int k = 0; k < 8; ++k) step(trig_l_ && !page_lt_ ? -1 : 1);
  }
  page_lt_ = trig_l_;
  page_rt_ = trig_r_;
  Row& r = p.rows[std::clamp(p.focus, 0, int(p.rows.size()) - 1)];
  if (r.kind == Row::kChoice && !r.choices.empty() && (left || right || go_pressed)) {
    const int n = int(r.choices.size());
    const int next = go_pressed ? (r.choice + 1) % n
                                : std::clamp(r.choice + (left ? -1 : 1), 0, n - 1);
    if (next != r.choice) {
      r.choice = next;
      Feedback(sound::Cue::kMove);
      if (r.act) r.act(r);
    }
  } else if (r.kind == Row::kToggle && (go_pressed || left || right)) {
    const bool want = go_pressed ? !r.on : right;
    if (want != r.on) {
      r.on = want;
      Feedback(sound::Cue::kSelect);
      if (r.act) r.act(r);
    }
  } else if (r.kind == Row::kAction && go_pressed && r.act) {
    Feedback(sound::Cue::kSelect);
    auto act = r.act;  // may push a page (moves rows)
    act(r);
  }
}

// XPS360 bg: the one backdrop system. Every page over the pivots (Game Info,
// the list pages, Controller, Add Games, the theme page) has a backdrop: the
// game's art dimmed (a game's pages) or the wallpaper dimmed. Before, each
// page drew its own (grey + art + dim, or wallpaper + dim) at its opacity:
// over the same backdrop that pulsed on every page opened or closed (+12 %
// on the settings pages; go2 fixed only the game pages), Game Info and the
// game pages faded the profile corner out and in, and the art arriving
// stepped the grey down. Now a backdrop is drawn only where it changes
// (DrawBackdrop: exactly old * (1 - e) + new * e, one cross-fade); a page
// over the same backdrop fades the content under it out (Canvas::SetFade)
// and the background never moves. The page under stays drawn until the new
// one is opaque. The profile corner is drawn once, over all of them.
MetroHome::Backdrop MetroHome::PageBackdrop(const Page& p) const {
  Backdrop b;
  if (p.game >= 0 && p.game < int(games_.size())) {
    b.type = kBdGame;
    b.arg = p.game;
    b.dim = 0.0f;
  } else {
    b.type = kBdWall;
    b.arg = wall_;
    b.dim = 0.5f;  // the settings pages, Add Games, Controller (was 0.55)
  }
  return b;
}

bool MetroHome::DetailsCovers() const {
  return details_ >= 0 && !details_closing_ && now_ - details_t0_ >= theme_.page_open_s;
}

// Draws |b| over what is there at |e|: exactly under * (1 - e) + b * e, the
// art, its fade-in on arrival and the dim included (each layer's own opacity
// worked out so the sum is that; the layers each at e pulsed).
void MetroHome::DrawBackdrop(Canvas& cv, const Backdrop& b, float e) {
  e = std::clamp(e, 0.0f, 1.0f);
  if (e <= 0.002f) return;
  const float fade = cv.fade();
  cv.SetFade(1.0f);
  cv.SetOpacity(1.0f);
  if (b.type == kBdGame) {
    // The target: grey G until the art A arrives, then G * (1 - f) + k * A
    // (k = the art's brightness under the dim; f = its 250 ms fade-in).
    constexpr float kDim = 0.68f, k = 1.0f - kDim;
    const Color grey = Color::Hex(0x1C1C1C);
    const ArtTex* at = nullptr;
    const TextureId bg = Art(b.arg, art::Kind::kBackground, &at);
    const bool art = bg != kAnyTexture && at && at->w > 0 && at->h > 0;
    const float f = art ? anim::Progress(now_, at->arrived, 0, 0.25) : 0.0f;
    if (f <= 0.0f) {
      cv.Rect(0, 0, 1280, 720, grey.WithAlpha(e));
    } else {
      // Art at a, black at d, grey at g over X:
      //   X (1-a)(1-d)(1-g) + A a (1-d)(1-g) + G g = X (1-e) + e (k f A + (1-f) G).
      const float g = e * (1.0f - f);
      const float keep = 1.0f - e + e * f * k;  // (1 - d)(1 - g)
      const float a = e * f * k / keep;
      const float d = 1.0f - keep / (1.0f - g);
      float u0 = 0, v0 = 0, u1 = 1, v1 = 1;  // DrawPicture's crop, no fade
      const float want = 1280.0f / 720.0f, have = float(at->w) / float(at->h);
      if (have > want) {
        u0 = 0.5f - want / have * 0.5f;
        u1 = 0.5f + want / have * 0.5f;
      } else if (have < want) {
        v1 = have / want;  // keep the top (titles sit there)
      }
      const Color c = Color::Hex(0xFFFFFF, a);
      const Color cs[4] = {c, c, c, c};
      cv.ImageUV(bg, 0, 0, 1280, 720, u0, v0, u1, v1, cs);
      if (d > 0.0f) cv.Rect(0, 0, 1280, 720, Color::Hex(0x000000, d));
      if (g > 0.0f) cv.Rect(0, 0, 1280, 720, grey.WithAlpha(g));
    }
  } else {
    // The wallpaper (DrawBackground: its picture + parallax layers, or the
    // grey studio) at a, then black at d: X (1 - e) + e (1 - dim) W.
    const float k = 1.0f - b.dim;
    const float keep = 1.0f - e + e * k;
    DrawBackground(cv, b.arg, e * k / keep);
    cv.SetOpacity(1.0f);
    if (keep < 1.0f) cv.Rect(0, 0, 1280, 720, Color::Hex(0x000000, 1.0f - keep));
  }
  cv.SetOpacity(1.0f);
  cv.SetFade(fade);
}

void MetroHome::DrawOverlays(Canvas& cv) {
  const MetroTheme& t = theme_;
  auto open_e = [&](bool closing, double t0) {
    return closing ? 1.0f - anim::ExpoIn(anim::Progress(now_, t0, 0, t.page_close_s))
                   : anim::ExpoOut(anim::Progress(now_, t0, 0, t.page_open_s));
  };
  // Closed ones go first (as before: their textures, the browser, the page
  // under rebuilt).
  if (details_ >= 0 && details_closing_ && open_e(true, details_t0_) <= 0.0f) {
    details_ = -1;
  }
  for (size_t i = 0; i < pages_.size();) {
    Page& pg = *pages_[i];
    if (!(pg.closing && open_e(true, pg.t0) <= 0.0f)) {
      ++i;
      continue;
    }
    for (TextureId tex : pg.textures) renderer_->DestroyTexture(tex);
    if (pg.kind == PageKind::kBrowser) br_open_.store(false);  // ui8
    const bool was_ctrl = pg.kind == PageKind::kController;  // XPS360 ctrl
    const bool was_cat = int(pg.kind) == 103;  // XPS360 gocat: kGoCatPage
    pages_.erase(pages_.begin() + i);
    // XPS360 ctrl: Game Options under it shows the game's new choice.
    // XPS360 gocat: a Game Options category (its page under the Controller
    // page; the category list under a category: its help lines).
    if (!pages_.empty()) {
      const PageKind below = pages_.back()->kind;
      if ((was_ctrl && (below == PageKind::kGameOptions || int(below) == 103)) ||
          (was_cat && below == PageKind::kGameOptions)) {
        RebuildTop();
      }
    }
  }
  if (theme_page_ && theme_closing_ && open_e(true, theme_t0_) <= 0.0f) {
    theme_page_ = false;
    RebuildTop();  // ui6: Settings > Launcher shows the new theme's name
  }

  struct Layer {
    int kind;  // 0 Game Info, 1 a list page, 2 the theme page
    Page* page;
    float e;
    Backdrop bd;
  };
  std::vector<Layer> layers;
  if (details_ >= 0) {
    Backdrop b;
    b.type = kBdGame;
    b.arg = details_;
    b.dim = 0.0f;
    layers.push_back({0, nullptr, open_e(details_closing_, details_t0_), b});
  }
  for (auto& pg : pages_) {
    layers.push_back({1, pg.get(), open_e(pg->closing, pg->t0), PageBackdrop(*pg)});
  }
  if (theme_page_) {
    Backdrop b;
    b.type = kBdWall;
    b.arg = theme_focus_;
    b.dim = 0.45f;
    layers.push_back({2, nullptr, open_e(theme_closing_, theme_t0_), b});
  }
  if (layers.empty()) return;
  const size_t n = layers.size();
  // A layer's backdrop is drawn where it differs from the one under it.
  std::vector<bool> own(n);
  for (size_t i = 0; i < n; ++i) own[i] = i == 0 || !(layers[i].bd == layers[i - 1].bd);
  // The highest opaque backdrop: nothing under it shows.
  size_t s = 0;
  for (size_t i = 0; i < n; ++i) {
    if (own[i] && layers[i].e >= 0.999f) s = i;
  }
  // A page's content fades out under newer pages on the same backdrop (a
  // new backdrop covers it by itself).
  std::vector<float> keep(n, 1.0f);
  for (size_t i = n - 1; i-- > 0;) {
    keep[i] = keep[i + 1] * (own[i + 1] ? 1.0f : 1.0f - layers[i + 1].e);
  }
  float under = 1.0f;  // how much of the pivots still shows
  for (size_t i = 0; i < n; ++i) {
    if (own[i]) under *= 1.0f - layers[i].e;
  }
  for (size_t i = s; i < n; ++i) {
    const Layer& l = layers[i];
    if (own[i]) DrawBackdrop(cv, l.bd, l.e);
    if (keep[i] * l.e <= 0.003f) continue;
    cv.SetFade(keep[i]);
    cv.SetOpacity(l.e);
    if (l.kind == 0) {
      DrawDetails(cv, l.e);
    } else if (l.kind == 2) {
      DrawThemePage(cv, l.e);
    } else if (l.page->kind == PageKind::kBrowser) {
      DrawBrowser(cv, *l.page, l.e);  // ui8
    } else if (l.page->kind == PageKind::kController) {
      DrawController(cv, *l.page, l.e);  // XPS360 ctrl
    } else {
      DrawPage(cv, *l.page, l.e);
    }
    cv.SetFade(1.0f);
    cv.SetOpacity(1.0f);
    cv.ResetTransform();
  }
  // The profile corner once, over every page: Metro and NXE keep it drawn
  // under them (it never moves); Blades has none, so it comes with the page.
  cv.SetOpacity(style_ == kStyleBlades ? 1.0f - under : 1.0f);
  DrawProfile(cv);
  cv.SetOpacity(1.0f);
}

void MetroHome::DrawPage(Canvas& cv, Page& p, float e) {  // NOLINT
  // Background (the game's art or the theme, dimmed) and the profile corner:
  // XPS360 bg, the backdrop system (DrawOverlays).
  cv.SetOpacity(e);
  const float dy = 30.0f * (1.0f - e);
  // XPS360 gocat: a page over one with the same title and game (a Game
  // Options category over its list) keeps the title still: the two titles
  // never show as a double, moving image while one fades over the other.
  float title_dy = dy;
  for (size_t i = 1; i < pages_.size(); ++i) {
    if (pages_[i].get() == &p && pages_[i - 1]->title == p.title &&
        pages_[i - 1]->game == p.game) {
      title_dy = 0.0f;
    }
  }
  cv.Text(Font::kLight, 36, 153, 152 + title_dy, Color::Hex(0xFFFFFF), p.title, 0, 900);
  if (!p.subtitle.empty()) {
    cv.Text(Font::kSemilight, 18, 155, 180 + title_dy, Color::Hex(0xD0D0D0), p.subtitle, 0,
            900);
  }
  constexpr float kX = 153, kW = 700, kTop = 206, kBottom = 628;
  if (p.loading) {
    const float a = 0.5f + 0.5f * float(std::sin(now_ * 6.0));
    cv.Text(Font::kSemilight, 20, kX, kTop + 30 + dy, Color::Hex(0xFFFFFF, 0.5f + 0.4f * a),
            "Reading...");
    cv.SetOpacity(1.0f);
    return;
  }
  // Row layout + scroll that keeps the focused row in view.
  std::vector<float> ys(p.rows.size()), hs(p.rows.size());
  float y = 0;
  for (size_t i = 0; i < p.rows.size(); ++i) {
    const Row& r = p.rows[i];
    hs[i] = r.kind == Row::kHeader ? 38.0f : r.tall ? 64.0f : 44.0f;
    if (r.kind == Row::kHeader && i == 0) hs[i] = 30.0f;
    ys[i] = y;
    y += hs[i] + (r.kind == Row::kHeader ? 0.0f : 4.0f);
  }
  const float view = kBottom - kTop;
  if (p.focus >= 0 && p.focus < int(ys.size())) {
    float want = p.scroll_to;
    // Show the header above the first row too.
    const float top = p.focus > 0 && p.rows[p.focus - 1].kind == Row::kHeader
                          ? ys[p.focus - 1]
                          : ys[p.focus];
    if (top < want) want = top;
    if (ys[p.focus] + hs[p.focus] > want + view) want = ys[p.focus] + hs[p.focus] - view;
    p.scroll_to = std::max(0.0f, want);
  }
  {
    const float k = 1.0f - std::exp(-float(std::max(0.0, now_ - p.last_draw)) * 16.0f);
    p.scroll += (p.scroll_to - p.scroll) * (p.last_draw > 0 ? k : 1.0f);
    if (std::fabs(p.scroll - p.scroll_to) < 0.3f) p.scroll = p.scroll_to;
    p.last_draw = now_;
  }
  for (size_t i = 0; i < p.rows.size(); ++i) {
    const Row& r = p.rows[i];
    const float ry = kTop + ys[i] - p.scroll + dy;
    const float rh = hs[i];
    // Only whole rows (no clipping): a row past the list's edges fades out
    // over its last 8 px, then is gone.
    const float over = std::max(kTop - ry, ry + rh - kBottom);
    if (over >= 8.0f) continue;
    const float vis = over > 0.0f ? 1.0f - over / 8.0f : 1.0f;
    cv.SetOpacity(e * vis);
    if (r.kind == Row::kHeader) {
      cv.Text(Font::kSemibold, 15, kX + 2, ry + rh - 10, Color::Hex(0xBFE6BF), r.label);
      continue;
    }
    const bool f = int(i) == p.focus;
    if (f) {
      cv.Shadow(kX + 3, ry + 5, kW, rh, 0, 6, Color::Hex(0x000000, 0.45f));
      cv.Rect(kX, ry, kW, rh, theme_.tile);
    } else {
      cv.Rect(kX, ry, kW, rh, Color::Hex(0x505052, 0.78f));
    }
    float tx = kX + 16;
    const Color ink = Color::Hex(0xFFFFFF, r.dim && !f ? 0.62f : 1.0f);
    if (r.tier_pic && r.trophy >= 0) {  // XPS360 trophy: the platinum row
      const float s = r.tall ? 48.0f : 32.0f;
      const float ix = kX + 8, iy = ry + (rh - s) / 2;
      cv.SetOpacity(e * vis * (r.dim && !f ? 0.55f : 1.0f));
      DrawTier(cv, ix + s / 2, iy + s / 2, s, r.trophy);
      cv.SetOpacity(e * vis);
      tx = ix + s + 12;
    } else if (r.tex != kAnyTexture || r.icon >= 0) {
      const float s = r.tall ? 48.0f : 32.0f;
      const float ix = kX + 8, iy = ry + (rh - s) / 2;
      if (r.tex != kAnyTexture) {
        cv.Image(r.tex, ix, iy, s, s, 2);
      } else {
        cv.Rect(ix, iy, s, s, Color::Hex(0x2A2A2C), 2);
        cv.Icon(r.icon, ix + s / 2, iy + s / 2, s * 0.6f,
                Color::Hex(r.dim ? 0x9A9A9A : 0xFFFFFF));
      }
      tx = ix + s + 12;
    }
    // Value / switch at the right.
    float right = kX + kW - 16;
    if (r.kind == Row::kToggle) {
      const float pw = 40, ph = 20, px = right - pw, py = ry + rh / 2 - ph / 2;
      const Color track = r.on ? (f ? Color::Hex(0xFFFFFF) : theme_.tile)
                               : Color::Hex(0x000000, 0.0f);
      cv.Rect(px, py, pw, ph, track, ph / 2);
      cv.Stroke(px, py, pw, ph, ph / 2, 1.6f, Color::Hex(0xFFFFFF, 0.9f));
      const float kx = r.on ? px + pw - ph / 2 : px + ph / 2;
      cv.Disc(kx, py + ph / 2, ph / 2 - 4,
              r.on ? (f ? theme_.tile : Color::Hex(0xFFFFFF)) : Color::Hex(0xFFFFFF));
      const std::string v = r.on ? "On" : "Off";
      right = px - 10 - cv.Text(Font::kSemilight, 18, px - 10, ry + rh / 2 + 6, ink, v, 1.0f);
    } else if (r.kind == Row::kChoice && !r.choices.empty()) {
      const std::string v = r.choices[std::clamp(r.choice, 0, int(r.choices.size()) - 1)];
      // Focused: small chevrons each side (drawn: the font has no arrows).
      const float vw = cv.Text(Font::kSemilight, 18, right - (f ? 16 : 0), ry + rh / 2 + 6,
                               ink, v, 1.0f);
      if (f) {
        const float cy = ry + rh / 2, ax = right - 4, bx = right - 16 - vw - 12;
        cv.Line(ax - 5, cy - 5, ax, cy, 1.6f, ink);
        cv.Line(ax, cy, ax - 5, cy + 5, 1.6f, ink);
        cv.Line(bx + 5, cy - 5, bx, cy, 1.6f, ink);
        cv.Line(bx, cy, bx + 5, cy + 5, 1.6f, ink);
      }
      right -= vw + (f ? 32 : 0) + 14;
    } else if (r.bar >= 0.0f) {
      // XPS360 sm: the size over a bar (the 360 Memory screen's), both at
      // the right; the name and its line stay left of the bar.
      constexpr float kBarW = 128;
      const float bx = right - kBarW, by = ry + rh / 2 + 6;
      cv.Text(Font::kSemilight, 18, right, ry + rh / 2 - 1,
              Color::Hex(0xFFFFFF, f ? 1.0f : 0.8f), r.value, 1.0f, kBarW);
      cv.Rect(bx, by, kBarW, 5, Color::Hex(0xFFFFFF, 0.2f), 2.5f);
      cv.Rect(bx, by, std::max(5.0f, kBarW * std::min(r.bar, 1.0f)), 5,
              f ? Color::Hex(0xFFFFFF) : theme_.tile, 2.5f);
      right = bx - 16;
    } else if (r.counts) {
      // XPS360 trophy: platinum, gold, silver, bronze - picture + count.
      for (int t = trophy::kBronze; t <= trophy::kPlatinum; ++t) {
        const float w = cv.Text(Font::kSemilight, 18, right, ry + rh / 2 + 6,
                                Color::Hex(0xFFFFFF, f ? 1.0f : 0.85f),
                                std::to_string(r.tcounts.n[t]), 1.0f);
        DrawTier(cv, right - w - 16, ry + rh / 2, 26, t);
        right -= w + 32 + 16;
      }
    } else if (!r.value.empty()) {
      right -= cv.Text(Font::kSemilight, 18, right, ry + rh / 2 + 6,
                       Color::Hex(0xFFFFFF, f ? 1.0f : 0.8f), r.value, 1.0f, 260) + 14;
      if (r.trophy >= 0) {  // XPS360 trophy: the tier beside its name
        DrawTier(cv, right - 12, ry + rh / 2, 30, r.trophy);
        right -= 34;
      }
    }
    if (r.tall) {
      cv.Text(Font::kSemilight, 19, tx, ry + 27, ink, r.label, 0, right - tx);
      cv.Text(Font::kSemilight, 15, tx, ry + 50, Color::Hex(0xFFFFFF, f ? 0.9f : 0.62f),
              r.sub, 0, right - tx);
    } else {
      cv.Text(Font::kSemilight, 19, tx, ry + rh / 2 + 7, ink, r.label, 0, right - tx);
    }
  }
  // Scroll marks: more above / below.
  cv.SetOpacity(e);
  {
    const Color ac = Color::Hex(0xFFFFFF, 0.7f);
    const float ax = kX + kW + 16;
    if (p.scroll > 1) {
      cv.Line(ax - 6, kTop + 10, ax, kTop + 4, 1.6f, ac);
      cv.Line(ax, kTop + 4, ax + 6, kTop + 10, 1.6f, ac);
    }
    // XPS360 gocat: the last row's 4 px gap is not "more below".
    if (y - 4.0f - p.scroll > view + 1) {
      cv.Line(ax - 6, kBottom - 10, ax, kBottom - 4, 1.6f, ac);
      cv.Line(ax, kBottom - 4, ax + 6, kBottom - 10, 1.6f, ac);
    }
  }
  // The focused row's help at the right.
  if (p.focus >= 0 && p.focus < int(p.rows.size())) {
    const Row& r = p.rows[p.focus];
    float hy = kTop + 20 + dy;
    // A choice's own line first (ui6: "Default - Most stable", "4K - Very heavy").
    if (r.kind == Row::kChoice && r.choice >= 0 && r.choice < int(r.choice_help.size()) &&
        r.choice < int(r.choices.size()) && !r.choice_help[r.choice].empty()) {
      const std::string& ch = r.choice_help[r.choice];
      if (IsFollowsHelp(ch)) {
        // XPS360 gocat: "Default follows Settings > Display (SMAA)" - the
        // value it follows small and dim, never in the row's value.
        const int n = cv.TextWrapped(Font::kSemilight, 15, 893, hy, 21, 300, 3,
                                     Color::Hex(0xFFFFFF, 0.6f),
                                     TF("{} {}", i18n::T(r.choices[r.choice]), ch));
        hy += 21.0f * n + 12;
      } else {
        const int n = cv.TextWrapped(Font::kSemibold, 17, 893, hy, 25, 300, 3,
                                     Color::Hex(0xFFFFFF),
                                     TF("{} - {}", i18n::T(r.choices[r.choice]), i18n::T(ch)));
        hy += 25.0f * n + 12;
      }
    }
    if (!r.help.empty()) {
      cv.TextWrapped(Font::kSemilight, 17, 893, hy, 25, 300, 13,
                     Color::Hex(0xE8E8E8, 0.92f), r.help);
    }
  }
  cv.SetOpacity(1.0f);
}

// ------------------------------------------------------------ details buttons
void MetroHome::DetailsActivate() {
  switch (details_btn_) {
    case 1:
      OpenPage(PageKind::kGameOptions, details_);
      return;
    case 2:
      OpenPage(PageKind::kAchievements, details_);
      return;
    default:
      StartGame(details_);
      return;
  }
}
