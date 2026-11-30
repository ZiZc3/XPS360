// XPS360 trainer: Game Options > Patches & DLCs > Cheats (xui360/trainer.h).
// Built on the page's worker thread: the repository check may go online
// (cached for a day). Every choice goes into the game's own toml and is used
// the next time the game starts; the Guide switches cheats while it runs.

namespace {
// A toml key's raw value: the last line naming it, a string's quotes off.
std::string TrainerTomlRaw(const std::string& path, const std::string& key) {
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
    size_t eq = line.find_first_not_of(" \t", a + key.size());
    if (eq == std::string::npos || line[eq] != '=') continue;
    eq = line.find_first_not_of(" \t", eq + 1);
    if (eq == std::string::npos) {
      value.clear();
      continue;
    }
    if (line[eq] == '"') {
      value.clear();
      for (size_t i = eq + 1; i < line.size() && line[i] != '"'; ++i) {
        if (line[i] == '\\' && i + 1 < line.size()) ++i;
        value += line[i];
      }
    } else {
      size_t e = line.find_first_of(" \t\r#", eq);
      value = line.substr(eq, e == std::string::npos ? std::string::npos : e - eq);
    }
  }
  return value;
}
// One game's cheat choices change one at a time (two quick toggles).
std::mutex g_trainer_toml_mutex;

std::string TrainerTuText(const std::vector<int>& tus) {
  std::string out;
  for (int t : tus) {
    out += out.empty() ? "" : ", ";
    out += t == 0 ? std::string("the disc without a title update")
                  : "title update " + std::to_string(t);
  }
  return out;
}
}  // namespace

void MetroHome::TrainerRows(std::vector<Row>& rows, const Game& g,
                            const std::string& file) {
  namespace tr = xps360::trainer;
  auto info = [](const std::string& label, const std::string& value,
                 const std::string& help) {
    Row r;
    r.kind = Row::kInfo;
    r.label = label;
    r.value = value;
    r.help = help;
    return r;
  };
  if (!g.title_id) {
    rows.push_back(info("Title not known yet", "",
                        "Cheats come from an Aurora trainer made for the game's "
                        "title id, known once the game was read or played."));
    return;
  }
  const uint32_t tid = g.title_id;
  const std::string folder = tr::Dir(tid);
  const std::vector<std::string> files = tr::LocalFiles(tid);
  if (files.empty()) {
    const tr::RepoAnswer repo = tr::CheckRepo(tid, true);
    if (!repo.files.empty()) {
      const tr::RepoFile rf = repo.files.front();
      Row r;
      r.kind = Row::kAction;
      // XPS360 bg (user): a plain label, no file name.
      r.label = "Download Trainers for this game";
      r.help = "Downloads this game's cheats from the Aurora trainer pack. "
               "They are made for one version of the game.";
      r.act = [this, tid, rf](Row&) {
        {
          std::lock_guard<std::mutex> lock(page_mutex_);
          page_messages_.push_back({"Downloading trainer", rf.name});
        }
        std::thread([this, tid, rf] {
          std::string error;
          const bool ok = tr::Download(tid, rf, &error);
          std::lock_guard<std::mutex> lock(page_mutex_);
          page_messages_.push_back(
              {ok ? "Trainer downloaded" : "Trainer not downloaded",
               ok ? "Its cheats are listed under Cheats. Turn on Use trainer and "
                    "the cheats you want; the Guide switches them while you play."
                  : error,
               true});
        }).detach();
      };
      rows.push_back(std::move(r));
    } else if (repo.answered) {
      rows.push_back(info("No trainer for this game", "",
                          fmt::format("The Aurora trainer pack on GitHub has none for "
                                      "title {:08X}. Your own Aurora trainer "
                                      "goes into {}.",
                                      tid, folder)));
    } else {
      rows.push_back(info("Trainer pack not reachable", "",
                          fmt::format("GitHub did not answer ({}). This page asks "
                                      "again the next time it opens. Your own Aurora "
                                      "trainer goes into {}.",
                                      repo.error.empty() ? "offline" : repo.error,
                                      folder)));
    }
    return;
  }
  const std::string chosen_file = TrainerTomlRaw(file, "ps5_trainer_file");
  // XPS360 trv: ps5_trainer_tu of the game's toml (-1: the installed update).
  int forced_tu = -1;
  {
    const std::string raw = TrainerTomlRaw(file, "ps5_trainer_tu");
    if (!raw.empty()) forced_tu = std::atoi(raw.c_str());
  }
  const std::string path = tr::PickFile(tid, chosen_file, forced_tu);
  const tr::Info ti = tr::ReadTrainer(path);
  if (!ti.ok) {
    rows.push_back(info("Trainer not readable", ti.file,
                        "This file is not a trainer XEX XPS360 can read (" + ti.error +
                            "). Folder: " + folder + "."));
    return;
  }
  // XPS360 trv: a trainer for another title update stops itself in the game:
  // no toggles then, one greyed row saying which update it needs.
  const tr::Fit fit = tr::CheckFit(tid, ti, forced_tu);
  if (!fit.ok) {
    Row r;
    r.kind = Row::kInfo;
    r.label = fit.label;
    r.help = fit.help;
    r.dim = true;  // greyed
    rows.push_back(std::move(r));
    XELOGI("XPS360 trv: {:08X} {}: {}", tid, ti.file, fit.label);
  }
  const bool use = TrainerTomlRaw(file, "ps5_trainer") == "true";
  std::string about = ti.name.empty() ? ti.file : ti.name;
  if (!ti.author.empty()) about += " by " + ti.author;
  if (!ti.version.empty()) about += ", version " + ti.version;
  const std::string tus = TrainerTuText(ti.tus);
  if (fit.ok) {
    Row r;
    r.kind = Row::kToggle;
    r.label = "Use trainer";
    r.on = use;
    r.help = about + " (" + ti.file + "). Loads with the game so its cheats work; "
             "the Guide (Settings > Game) switches them while you play." +
             (tus.empty() ? std::string() : " Made for " + tus + ".") +
             " While it is on, the game runs without the native CPU tier (it can "
             "be slower). Used the next time the game starts.";
    r.act = [file](Row& row) {
      std::thread([file, on = row.on] {
        std::lock_guard<std::mutex> lock(g_trainer_toml_mutex);
        options::SetSettingIn(file, "ps5_trainer", on ? "true" : "false");
        XELOGI("XPS360 trainer: ps5_trainer = {} in {}", on, file);
      }).detach();
    };
    rows.push_back(std::move(r));
  }
  if (files.size() > 1) {
    Row r;
    r.kind = Row::kChoice;
    r.label = "Trainer file";
    for (size_t i = 0; i < files.size(); ++i) {
      r.choices.push_back(files[i].substr(files[i].find_last_of('/') + 1));
      if (files[i] == path) r.choice = int(i);
    }
    r.help = "Which of the trainers in " + folder + " the game loads (each is "
             "made for one title update of the game).";
    const std::vector<std::string> names = r.choices;
    r.act = [this, file, names](Row& row) {
      const std::string pick = names[size_t(std::clamp(row.choice, 0, int(names.size()) - 1))];
      std::thread([this, file, pick] {
        {
          std::lock_guard<std::mutex> lock(g_trainer_toml_mutex);
          options::SetSettingIn(file, "ps5_trainer_file", tr::TomlQuote(pick));
        }
        std::lock_guard<std::mutex> lock(page_mutex_);
        page_messages_.push_back({"Trainer", pick + " is used from the next start.", true});
      }).detach();
    };
    rows.push_back(std::move(r));
  }
  if (!fit.ok) return;
  if (ti.cheats.empty()) {
    rows.push_back(info("Cheats show in the Guide", "",
                        "This trainer has no cheat list XPS360 can read before the "
                        "game starts. Turn on Use trainer: the Guide (Settings > "
                        "Game) lists its cheats while the game runs."));
    return;
  }
  const auto choices = tr::ParseChoices(TrainerTomlRaw(file, "ps5_trainer_cheats"));
  for (const tr::Cheat& c : ti.cheats) {
    Row r;
    r.kind = Row::kToggle;
    r.label = c.name;
    for (const auto& [name, on] : choices) {
      if (name == c.name) r.on = on;
    }
    r.help = "A cheat of " + about + ". Off unless you turn it on; on from the "
             "next start (Use trainer turns on with it). The Guide switches it "
             "while you play.";
    const std::string name = c.name;
    r.act = [this, file, name](Row& row) {
      std::thread([this, file, name, on = row.on] {
        bool turned_on = false;
        {
          std::lock_guard<std::mutex> lock(g_trainer_toml_mutex);
          auto list = tr::ParseChoices(TrainerTomlRaw(file, "ps5_trainer_cheats"));
          list.erase(std::remove_if(list.begin(), list.end(),
                                    [&name](const auto& o) { return o.first == name; }),
                     list.end());
          if (on) list.emplace_back(name, true);  // off = not named
          options::SetSettingIn(file, "ps5_trainer_cheats",
                                tr::TomlQuote(tr::FormatChoices(list)));
          if (on && TrainerTomlRaw(file, "ps5_trainer") != "true") {
            options::SetSettingIn(file, "ps5_trainer", "true");
            turned_on = true;
          }
          XELOGI("XPS360 trainer: cheat '{}' {} -> ps5_trainer_cheats = \"{}\" in {}{}",
                 name, on ? "ON" : "off", tr::FormatChoices(list), file,
                 turned_on ? " (Use trainer turned on)" : "");
        }
        if (turned_on) {
          std::lock_guard<std::mutex> lock(page_mutex_);
          page_messages_.push_back(
              {"Use trainer is on", "The trainer loads with the game from its next start.",
               true});
        }
      }).detach();
    };
    rows.push_back(std::move(r));
  }
}

// ------------------------------------------------------------ XPS360 tpack
// Settings > System > Cheats > "Download Trainers Pack": the whole pack in one go (trainer.h "the whole
// pack"). A pop-up with the System Update screen's progress bar; Hide keeps
// it going (the result pops up when it ends), Cancel stops after the files
// on the way.
namespace {
constexpr const char* kPackPopup = "Trainer pack";
constexpr int kPackGamesKnown = 550;  // the pack's list on 2026-11-25 (595 files)
}  // namespace

void MetroHome::TrainerPackRow(std::vector<Row>& rows) {
  namespace tr = xps360::trainer;
  const tr::PackStatus ps = tr::GetPackStatus();
  const int in_pack = ps.games_in_pack > 0 ? ps.games_in_pack : kPackGamesKnown;
  const int st = tr::Pack().stage.load();
  const bool running = st == int(tr::PackStage::kListing) ||
                       st == int(tr::PackStage::kChecking) ||
                       st == int(tr::PackStage::kDownloading);
  Row r;
  r.kind = Row::kAction;
  r.label = "Download Trainers Pack";
  r.value = running      ? std::string("Downloading\xE2\x80\xA6")
            : ps.games > 0 ? fmt::format("Downloaded: {} games", ps.games)
                           : std::string();
  r.help = fmt::format(
      "StonedModder's Aurora trainer pack on GitHub has cheats for {} games "
      "(about 40 MB). Downloads all of them into {}/<title id>; every game with "
      "one then shows its cheats in Game Options > Patches & DLCs > Cheats. Run it "
      "again to update: unchanged trainers are skipped. Your own trainers in those "
      "folders are never overwritten.",
      in_pack, tr::kRoot);
  if (ps.games > 0) r.help += fmt::format("  Downloaded: {} games.", ps.games);
  r.act = [this](Row&) { TrainerPackStart(); };
  rows.push_back(std::move(r));
}

void MetroHome::TrainerPackStart() {
  namespace tr = xps360::trainer;
  if (tr::StartPackDownload()) {
    XELOGI("XPS360 tpack: started from Settings > System");
  }
  tpack_watch_ = true;
  Popup p;
  p.title = kPackPopup;
  p.text = "Asking GitHub for the list of trainers\xE2\x80\xA6";
  p.progress = 0;
  p.items.push_back({"Hide", true, nullptr});
  p.items.push_back({"Cancel download", true, [] { xps360::trainer::Pack().cancel = true; }});
  ShowPopup(std::move(p));
}

// Frame thread (ApplyPageUpdates): the pop-up's line and bar, the result.
void MetroHome::TrainerPackTick() {
  namespace tr = xps360::trainer;
  if (!tpack_watch_) return;
  tr::PackProgress& pk = tr::Pack();
  const int st = pk.stage.load();
  const bool ours = popup_ && popup_->title == kPackPopup && !popup_->closing;
  if (st == int(tr::PackStage::kDone) || st == int(tr::PackStage::kFailed) ||
      st == int(tr::PackStage::kCancelled)) {
    tpack_watch_ = false;
    const tr::PackResult res = tr::LastPackResult();
    std::string text;
    if (st == int(tr::PackStage::kDone)) {
      text = fmt::format("Downloaded: {} games.", res.games_on_console);
      std::string parts;
      auto add = [&parts](int n, const char* what) {
        if (!n) return;
        parts += (parts.empty() ? "" : ", ") + std::to_string(n) + " " + what;
      };
      add(res.fetched, "new");
      add(res.updated, "updated");
      add(res.unchanged, "unchanged");
      add(res.kept_yours, "of your own kept");
      add(res.failed, "failed");
      if (!parts.empty()) text += " Trainers: " + parts + ".";
    } else if (st == int(tr::PackStage::kCancelled)) {
      text = fmt::format("Stopped. {} trainers came in; Download Trainers Pack goes on from there.",
                         res.fetched + res.updated);
    } else {
      text = "Not downloaded: " + res.error + ".";
    }
    if (ours) {
      popup_->closing = true;
      popup_->t0 = now_;
    }
    ShowMessage(st == int(tr::PackStage::kDone) ? "Trainers downloaded" : kPackPopup, text);
    for (auto& p : pages_) {
      if (p->kind == PageKind::kSystem) BuildPage(p->id, p->kind, p->game);
    }
    return;
  }
  if (!ours) return;
  const int fd = pk.files_done.load(), ft = std::max(1, pk.files_total.load());
  const int64_t bd = pk.bytes_done.load(), bt = std::max<int64_t>(1, pk.bytes_total.load());
  float prog = 0;
  std::string text;
  if (st == int(tr::PackStage::kListing)) {
    text = "Asking GitHub for the list of trainers\xE2\x80\xA6";
  } else if (st == int(tr::PackStage::kChecking)) {
    prog = 0.05f * float(fd) / float(ft);
    text = fmt::format("Checking the trainers on the console: {} of {}", fd, ft);
  } else {
    prog = 0.05f + 0.95f * float(double(bd) / double(bt));
    text = pk.files_total.load() == 0
               ? std::string("Everything is up to date.")
               : fmt::format("Downloading trainers: {} of {}   \xC2\xB7   {} %", fd,
                             pk.files_total.load(), int(prog * 100));
  }
  popup_->text = text;
  popup_->progress = prog;
}
