// XPS360 pq (2026-11-23): the Picture rows (Settings > Display and a game's
// Game Options). Part of metro_home.cc (MetroHome members; included at its
// end, inside its anonymous namespace). The values: ui/vulkan/xps360_pq.h.
//   Settings (settings.toml): ps5_aniso, ps5_aa, ps5_cas, ps5_cas_strength,
//   ps5_gamma, ps5_upscale.
//   A game (its own toml): the same + "_game" (-1 = Default, follows the
//   setting for every game; ps5_gamma_game 0 = Default).
// The in-game Guide changes them live (xps360::pq::Set*).

// The cvars are declared in xps360_pq.h (included by metro_home.cc).


namespace {
// A double key's value in a toml file (the last line naming it), or |fallback|.
double PictureDoubleIn(const std::string& path, const std::string& name,
                       double fallback) {
  const std::string text = launcher::ReadSmallFile(path);
  double value = fallback;
  for (size_t at = 0; at < text.size();) {
    size_t nl = text.find('\n', at);
    if (nl == std::string::npos) nl = text.size();
    const std::string line = text.substr(at, nl - at);
    at = nl + 1;
    size_t a = line.find_first_not_of(" \t");
    if (a == std::string::npos || line.compare(a, name.size(), name) != 0) continue;
    size_t b = line.find_first_not_of(" \t", a + name.size());
    if (b == std::string::npos || line[b] != '=') continue;
    value = std::atof(line.c_str() + b + 1);
  }
  return value;
}

std::string GammaName(double g) {
  // XPS360 lang: the words in the app language.
  const char* word = std::fabs(g - 1.0) < 0.001 ? "as the game draws it"
                     : g < 1.0                  ? "darker"
                                                : "brighter";
  return TF("{:.2f} ({})", g, i18n::T(word));
}
}  // namespace

void MetroHome::PictureRows(std::vector<Row>& rows, const std::string& file) {
  const bool game = !file.empty();
  // One choice row. |values| = the toml values of the choices (after the
  // game's "Default"); |all| = the value for every game now.
  auto choice_row = [&](const char* label, const char* key,
                        std::vector<std::string> names,
                        std::vector<std::string> helps, std::vector<int> values,
                        int all, std::string help,
                        std::function<void(int)> set_cvar) {
    Row r;
    r.kind = Row::kChoice;
    r.label = label;
    std::vector<int> vals;
    if (game) {
      std::string all_name;  // XPS360 gocat: unknown = no value shown
      for (size_t i = 0; i < values.size(); ++i) {
        if (values[i] == all) all_name = names[i];
      }
      r.choices.push_back("Default");
      r.choice_help.push_back(FollowsHelp("Settings > Display", all_name));
      vals.push_back(-1);
    }
    for (size_t i = 0; i < names.size(); ++i) {
      r.choices.push_back(names[i]);
      r.choice_help.push_back(i < helps.size() ? helps[i] : std::string());
      vals.push_back(values[i]);
    }
    const std::string game_key = std::string(key) + "_game";
    const int now = game ? options::SettingIntIn(file, game_key, -1) : all;
    r.choice = 0;
    for (size_t i = 0; i < vals.size(); ++i) {
      if (vals[i] == now) r.choice = int(i);
    }
    r.help = TF("{}{}", i18n::T(help),
                i18n::T(game ? " Used the next time the game starts (the Guide's "
                               "Settings change it right away)."
                             : " A game's Game Options can choose its own. Used the "
                               "next time a game starts."));
    const std::string all_key = key;
    r.act = [file, vals, all_key, game_key, set_cvar](Row& row) {
      const int v = vals[std::clamp(row.choice, 0, int(vals.size()) - 1)];
      if (file.empty()) set_cvar(v);
      std::thread([file, v, all_key, game_key] {
        if (file.empty()) {
          options::SetSetting(all_key, all_key == "ps5_cas"
                                           ? std::string(v ? "true" : "false")
                                           : std::to_string(v));
        } else {
          options::SetSettingIn(file, game_key, std::to_string(v));
        }
        XELOGI("XPS360 pq: {} = {}{}", file.empty() ? all_key : game_key, v,
               file.empty() ? "" : " in " + file);
      }).detach();
    };
    rows.push_back(std::move(r));
  };

  choice_row(
      "Texture filtering", "ps5_aniso", {"The game's own", "16x anisotropic"},
      {"As the game asks", "Sharp floors and roads at a slant"}, {0, 16},
      cvars::ps5_aniso > 0 ? 16 : 0,
      "16x anisotropic filtering keeps textures seen at a slant (floors, "
      "roads, walls) sharp into the distance. Only for textures the game "
      "filters smoothly; pixel-art and point-sampled textures are never "
      "touched. Almost free on the PS5.",
      [](int v) { cvars::ps5_aniso = v; });
  choice_row(
      // XPS360 cmaa2 (user): Intel CMAA 2 in FXAA's place (the same value 1).
      "Anti-aliasing", "ps5_aa", {"Off", "CMAA2", "SMAA", "SMAA Ultra"},
      {"The game's own edges", "Intel CMAA 2: clean edges, keeps texture detail",
       "Cleaner edges, keeps texture detail",
       "SMAA at its highest quality: long and diagonal edges too, a little heavier"},
      {0, 1, 2, 3}, std::clamp(int(cvars::ps5_aa), 0, 3),  // XPS360 smu
      "Smooths jagged edges on the game's picture at its own size, before it "
      "is scaled to the TV. The Guide, toasts and the keyboard are never "
      "touched.",
      [](int v) { cvars::ps5_aa = v; });
  choice_row(
      "Sharpening (AMD CAS)", "ps5_cas", {"Off", "On"},
      {"No sharpening", "AMD FidelityFX Contrast Adaptive Sharpening"},
      {0, 1}, cvars::ps5_cas ? 1 : 0,
      "Brings back texture detail that games lose when they are scaled to "
      "a 4K TV, without halos on edges. The only sharpener: Off means no "
      "sharpening at all, with FSR 1 and NVIDIA NIS too.",
      [](int v) { cvars::ps5_cas = v != 0; });
  {
    std::vector<std::string> names;
    std::vector<int> values;
    for (int i = 0; i <= 100; i += 10) {
      names.push_back(std::to_string(i) + " %");
      values.push_back(i);
    }
    choice_row("Sharpening strength", "ps5_cas_strength", names, {}, values,
               std::clamp(int(cvars::ps5_cas_strength) / 10 * 10, 0, 100),
               "How strong CAS sharpens (when Sharpening is on). 50 % is "
               "AMD's middle; above 70 % fine noise can show. With NVIDIA NIS "
               "upscaling it sets NIS's own sharpness instead (CAS does not "
               "run on top).",
               [](int v) { cvars::ps5_cas_strength = v; });
  }
  {
    // Brightness: the gamma in hundredths (80..140) as the choice values; the
    // toml keeps a double (ps5_gamma / ps5_gamma_game).
    Row r;
    r.kind = Row::kChoice;
    r.label = "Brightness";
    std::vector<int> vals;
    const double all = std::clamp(double(cvars::ps5_gamma), 0.8, 1.4);
    if (game) {
      char now_text[16];
      std::snprintf(now_text, sizeof(now_text), "%.2f", all);
      r.choices.push_back("Default");
      r.choice_help.push_back(FollowsHelp("Settings > Display", now_text));
      vals.push_back(0);
    }
    for (int i = 80; i <= 140; i += 5) {
      r.choices.push_back(GammaName(i / 100.0));
      r.choice_help.push_back(i == 100 ? "The game's own brightness"
                              : i < 100 ? "Darker mid-tones"
                                        : "Brighter mid-tones (dark games)");
      vals.push_back(i);
    }
    const double now = game ? PictureDoubleIn(file, "ps5_gamma_game", 0.0) : all;
    const int now_i = now > 0.0 ? int(std::lround(now * 20.0)) * 5 : 0;
    r.choice = 0;
    for (size_t i = 0; i < vals.size(); ++i) {
      if (vals[i] == now_i) r.choice = int(i);
    }
    r.help = TF("{}{}",
                i18n::T("A gamma on top of the game's own: above 1.00 lifts dark "
                        "mid-tones (black stays black, white stays white). The Guide "
                        "is never changed."),
                i18n::T(game ? " Used the next time the game starts (the Guide's "
                               "Settings change it right away)."
                             : " A game's Game Options can choose its own. Used the next "
                               "time a game starts."));
    r.act = [file, vals](Row& row) {
      const int v = vals[std::clamp(row.choice, 0, int(vals.size()) - 1)];
      char text[16];
      std::snprintf(text, sizeof(text), "%.2f", v / 100.0);
      if (file.empty()) cvars::ps5_gamma = v / 100.0;
      std::thread([file, s = std::string(text)] {
        if (file.empty()) {
          options::SetSetting("ps5_gamma", s);
        } else {
          options::SetSettingIn(file, "ps5_gamma_game", s);
        }
        XELOGI("XPS360 pq: {} = {}{}", file.empty() ? "ps5_gamma" : "ps5_gamma_game",
               s, file.empty() ? "" : " in " + file);
      }).detach();
    };
    rows.push_back(std::move(r));
  }
  // XPS360 crt (v1.5, off by default). Debanding: the Performance rows.
  choice_row(
      "CRT filter", "ps5_crt", {"Off", "Light", "Strong"},
      {"A clean picture", "Soft scanlines and corners", "Strong scanlines and corners, like an old TV"},
      {0, 1, 2}, std::clamp(int(cvars::ps5_crt), 0, 2),
      "Scanlines on the game's lines and darker corners, like an old TV. Nice "
      "with Arcade games. The Guide is never filtered.",
      [](int v) { cvars::ps5_crt = v; });
  choice_row(
      "Upscaling", "ps5_upscale",
      {"Standard", "AMD FSR 1", "NVIDIA NIS", "Snapdragon GSR"},  // XPS360 sgsr
      {"Smooth (bilinear)", "AMD FidelityFX Super Resolution 1: sharper edges",
       "NVIDIA Image Scaling: sharp edges, sharpens as it scales",
       "Snapdragon Game Super Resolution: clean edges, no sharpened pixels"},
      {0, 1, 2, 3}, std::clamp(int(cvars::ps5_upscale), 0, 3),
      "How the game's picture is scaled up to your TV. FSR 1 rebuilds edges "
      "as it scales (sharpening is the Sharpening row's). NVIDIA NIS scales "
      "and sharpens in one step, at the Sharpening strength (Sharpening Off = "
      "no sharpening). Newer FSR versions need motion data 360 games don't "
      "have, or newer AMD hardware than the PS5's.",
      [](int v) { cvars::ps5_upscale = v; });
}
