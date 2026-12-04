// XPS360 lang (2026-11-23): game language + console region rows (Settings >
// System and a game's Game Options) and the country picker page. Part of
// metro_home.cc (MetroHome members; included at its end, inside its
// anonymous namespace). Tables: base/xps360_lang.h; the game process applies
// the choice at title start (kernel/xconfig.cc Xps360ApplyLanguageRegion).
//   Settings (settings.toml): ps5_language (0 Auto = the PS5's), ps5_region
//   (0 Auto = the game's own), ps5_country (0 = the region's).
//   A game (its own toml): ps5_language_game / ps5_region_game /
//   ps5_country_game, -1 = Default (follows Settings > System).

namespace {
// A page kind outside the PageKind list (as ui9's 100 / 101).
constexpr int kLangCountryPage = 102;

int Ps5SystemLanguage() {
  int v = -1;
  return sceSystemServiceParamGetInt(1, &v) == 0 ? v : -1;
}

// "Auto (Français)": the language Auto gives on this PS5.
// XPS360 lang: U+2062 (drawn as nothing) in front of a language's own name:
// never translated ("English" stays English in every app language).
constexpr char kOwnName[] = "\xE2\x81\xA2";

std::string LangAutoName() {
  const int ps5 = Ps5SystemLanguage();
  const auto* l = xe::xps360_lang::FindLanguage(
      ps5 >= 0 ? xe::xps360_lang::FromPs5Language(ps5) : 1);
  return TF("Auto ({})", l ? l->own : "English");
}

std::string LangName(int v) {
  if (v < 0) return "As set (user_language)";
  if (v == 0) return LangAutoName();
  const auto* l = xe::xps360_lang::FindLanguage(v);
  return std::string(kOwnName) + (l ? l->own : "English");
}

const char* const kRegionChoices[] = {"Auto (the game's own)", "NTSC-U/C", "PAL",
                                      "NTSC-J"};
const char* const kRegionHelp[] = {
    "Each game gets the region its disc was made for: NTSC-U/C when the disc "
    "allows it, else PAL, else NTSC-J",
    "The Americas", "Europe, Australia, New Zealand, ...", "Japan and Asia"};

std::string RegionName(int v) {
  if (v < 0) return "As set (user_country)";
  return kRegionChoices[std::clamp(v, 0, 3)];
}

std::string CountryName(int v) {
  if (v <= 0) return "By region";
  const auto* c = xe::xps360_lang::FindCountry(v);
  return c ? c->name : "By region";
}
}  // namespace

// The rows. |file| empty = Settings > System (settings.toml, the cvars);
// else a game's own toml (Game Options). Any thread.
void MetroHome::LangRows(std::vector<Row>& rows, const std::string& file) {
  namespace xl = xe::xps360_lang;
  const bool game = !file.empty();
  // XPS360 lang: the app's own language (Settings > System only).
  if (!game) {
    Row r;
    r.kind = Row::kChoice;
    r.label = "App language";
    r.choices.push_back(TF("Auto ({})", i18n::Info(i18n::SystemLang()).own));
    r.choice_help.push_back("Your PS5's language");
    for (int l = 0; l < i18n::kLangCount; ++l) {
      r.choices.push_back(std::string(kOwnName) + i18n::Info(l).own);
      r.choice_help.push_back(i18n::Info(l).english);
    }
    r.choice = std::clamp(int(cvars::ps5_ui_language), 0, int(i18n::kLangCount));
    r.help = "The language of XPS360's own screens: the dashboard, the Guide and the "
             "launcher. Auto follows your PS5. Games keep their own language (Game "
             "language below).";
    // The language changes once the picker rests (ApplyPendingUiLanguage):
    // stepping through the list only shows the names.
    r.act = [this](Row& row) {
      pending_ui_lang_ = std::clamp(row.choice, 0, int(i18n::kLangCount));
      pending_ui_lang_t_ = now_;
      XELOGI("XPS360 lang: App language picker -> {} (applies after 1 s still)",
             pending_ui_lang_);
    };
    rows.push_back(std::move(r));
  }
  // Game language.
  {
    Row r;
    r.kind = Row::kChoice;
    r.label = game ? "Language" : "Game language";
    std::vector<int> values;
    if (game) {
      r.choices.push_back("Default");
      r.choice_help.push_back(FollowsHelp("Settings > System", LangName(cvars::ps5_language)));
      values.push_back(-1);
    }
    r.choices.push_back(LangAutoName());
    r.choice_help.push_back("Your PS5's language, English when the 360 has no such language");
    values.push_back(0);
    for (const auto& l : xl::kLanguages) {
      r.choices.push_back(std::string(kOwnName) + l.own);  // XPS360 lang
      r.choice_help.push_back(l.english);
      values.push_back(l.id);
    }
    const int now = game ? options::SettingIntIn(file, "ps5_language_game", -1)
                         : int(cvars::ps5_language);
    r.choice = 0;
    for (size_t i = 0; i < values.size(); ++i) {
      if (values[i] == now) r.choice = int(i);
    }
    r.help = game ? "The language this game shows its menus, text and speech in, "
                    "when the disc has it (else the game picks its own, mostly "
                    "English). Used the next time the game starts."
                  : "The language games show their menus, text and speech in, "
                    "when the disc has it (else the game picks its own, mostly "
                    "English), like the 360's own language setting. For "
                    "Brazilian Portuguese choose Portugu\xC3\xAAs and the "
                    "country Brazil. A game's Game Options can choose its own. "
                    "Used the next time a game starts.";
    r.act = [file, values](Row& row) {
      const int v = values[std::clamp(row.choice, 0, int(values.size()) - 1)];
      if (file.empty()) cvars::ps5_language = v;
      std::thread([file, v] {
        if (file.empty()) {
          options::SetSetting("ps5_language", std::to_string(v));
        } else {
          options::SetSettingIn(file, "ps5_language_game", std::to_string(v));
        }
      }).detach();
    };
    rows.push_back(std::move(r));
  }
  // Console region.
  {
    Row r;
    r.kind = Row::kChoice;
    r.label = game ? "Region" : "Console region";
    std::vector<int> values;
    if (game) {
      r.choices.push_back("Default");
      r.choice_help.push_back(FollowsHelp("Settings > System", RegionName(cvars::ps5_region)));
      values.push_back(-1);
    }
    for (int i = 0; i < 4; ++i) {
      r.choices.push_back(kRegionChoices[i]);
      r.choice_help.push_back(kRegionHelp[i]);
      values.push_back(i);
    }
    const int now = game ? options::SettingIntIn(file, "ps5_region_game", -1)
                         : int(cvars::ps5_region);
    r.choice = 0;
    for (size_t i = 0; i < values.size(); ++i) {
      if (values[i] == now) r.choice = int(i);
    }
    r.help = game ? "The console's region, as a 360 bought there: a game made only for "
                    "one region (region-locked) needs that region. Also the video "
                    "standard games see (PAL at 60 Hz). Used the next time the game "
                    "starts."
                  : "The console's region, as a 360 bought there: a game made only for "
                    "one region (region-locked) needs that region. Also the video "
                    "standard games see (PAL at 60 Hz). Used the next time a game "
                    "starts.";
    r.act = [file, values](Row& row) {
      const int v = values[std::clamp(row.choice, 0, int(values.size()) - 1)];
      if (file.empty()) cvars::ps5_region = v;
      std::thread([file, v] {
        if (file.empty()) {
          options::SetSetting("ps5_region", std::to_string(v));
        } else {
          options::SetSettingIn(file, "ps5_region_game", std::to_string(v));
        }
      }).detach();
    };
    rows.push_back(std::move(r));
  }
  // Country (a page: the 360 has over a hundred).
  {
    Row r;
    r.kind = Row::kAction;
    r.label = "Country";
    const int now = game ? options::SettingIntIn(file, "ps5_country_game", -1)
                         : int(cvars::ps5_country);
    r.value = game && now < 0 ? "Default" : CountryName(now);
    r.help = "The console's country: games use it for dates, money, voices "
             "of a country (Brazilian Portuguese, Canadian French, ...) and "
             "the region. By region: the region's country of the language "
             "(France for Fran\xC3\xA7" "ais on PAL, the United States on "
             "NTSC-U/C). A chosen country also sets the region when the "
             "region is Auto.";
    r.act = [this, file](Row&) {
      Ui9OpenPage(kLangCountryPage, -1, "Country", file.empty() ? "-" : file);
    };
    rows.push_back(std::move(r));
  }
}

// The country picker (page kind 102; its arg = the toml, "-" = settings).
bool MetroHome::LangBuildPage(uint32_t id, PageKind kind, int /*game*/) {
  if (int(kind) != kLangCountryPage) return false;
  namespace xl = xe::xps360_lang;
  std::string file;
  {
    std::lock_guard<std::mutex> lock(page_mutex_);
    auto it = ui9_page_arg_.find(id);
    if (it == ui9_page_arg_.end()) {
      ui9_page_arg_[id] = ui9_next_arg_;
      it = ui9_page_arg_.find(id);
    }
    file = it->second == "-" ? std::string() : it->second;
  }
  const bool game = !file.empty();
  const int now = game ? options::SettingIntIn(file, "ps5_country_game", -1)
                       : int(cvars::ps5_country);
  std::vector<Row> rows;
  auto pick = [this, file, game](int v) {
    return [this, file, game, v](Row&) {
      if (!game) cvars::ps5_country = v;
      std::thread([file, game, v] {
        if (game) {
          options::SetSettingIn(file, "ps5_country_game", std::to_string(v));
        } else {
          options::SetSetting("ps5_country", std::to_string(v));
        }
      }).detach();
      XELOGI("XPS360 lang: country {} = {} ({})", game ? file : "settings", v,
             v < 0 ? "Default" : CountryName(v));
      // The page below shows the new one.
      const std::string shown = game && v < 0 ? "Default" : CountryName(v);
      for (size_t i = 0; i + 1 < pages_.size(); ++i) {
        for (Row& r : pages_[i]->rows) {
          if (r.kind == Row::kAction && r.label == "Country") r.value = shown;
        }
      }
      ClosePage();
    };
  };
  auto add = [&](const std::string& label, const std::string& value,
                 const std::string& help, int v) {
    Row r;
    r.kind = Row::kAction;
    r.label = (v == now ? "\xE2\x80\xA2 " : "") + label;  // "• " = chosen
    r.value = value;
    r.help = help;
    r.act = pick(v);
    rows.push_back(std::move(r));
  };
  if (game) {
    add("Default", "",
        TF("Default {}.", FollowsHelp("Settings > System", CountryName(cvars::ps5_country))),
        -1);
  }
  add("By region", "", "The region's country of the game's language (France for "
      "Fran\xC3\xA7" "ais on PAL, the United Kingdom for English on PAL, the "
      "United States on NTSC-U/C, Japan on NTSC-J).", 0);
  std::vector<const xl::Country*> sorted;
  for (const auto& c : xl::kCountries) sorted.push_back(&c);
  // XPS360 lang: in the order of the names as shown.
  std::sort(sorted.begin(), sorted.end(), [](const xl::Country* a, const xl::Country* b) {
    return std::strcmp(i18n::T(a->name), i18n::T(b->name)) < 0;
  });
  for (const xl::Country* c : sorted) {
    add(c->name, c->code,
        TF("Game region: {}. With the region on Auto, games see this region.",
           xl::GameRegionName(c->id)),
        c->id);
  }
  std::lock_guard<std::mutex> lock(page_mutex_);
  page_rows_.push_back({id, std::move(rows), game ? "For this game." : "For every game."});
  return true;
}
