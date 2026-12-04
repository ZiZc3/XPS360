// XPS360 ui9: a game's Downloadable Content & Updates page, the "Install
// from..." file picker, Settings > Profile (four players: create, rename,
// delete local profiles, which one is signed into each controller slot) and
// the on-screen keyboard's text mode for gamertags. Part of metro_home.cc
// (MetroHome members; included at its end, inside its anonymous namespace).
// Data: xui360/content.h (packages), xui360/accounts.h (profiles).

namespace {
// Page kinds of ui9 (outside the PageKind list, so other pages' code is not
// touched): the game's content page and one picker page per folder.
constexpr int kUi9ContentPage = 100, kUi9PickerPage = 101;
// While the game's drop-folder packages go in at Play.
std::atomic<bool> g_drop_busy{false};
// Choices that write (player slots, the TU in use) run one at a time, and a
// quick second change makes the first one's write pointless: the newest wins.
std::mutex g_write_mutex;
std::atomic<uint32_t> g_write_serial{0};
template <typename F>
void LatestWrite(F work) {
  const uint32_t mine = ++g_write_serial;
  std::thread([mine, work] {
    std::lock_guard<std::mutex> lock(g_write_mutex);
    if (mine != g_write_serial.load()) return;  // a newer choice follows
    work();
  }).detach();
}
}  // namespace

// Pages ui9 builds itself (true = done).
bool MetroHome::Ui9BuildPage(uint32_t id, PageKind kind, int game) {
  if (int(kind) == kUi9ContentPage) {
    BuildContentPage(id, game);
    return true;
  }
  if (int(kind) == kUi9PickerPage) {
    BuildPickerPage(id, game);
    return true;
  }
  if (kind == PageKind::kProfile) {
    BuildProfilePage(id);
    return true;
  }
  return false;
}

void MetroHome::Ui9OpenPage(int kind, int game, const std::string& title,
                            const std::string& arg) {
  {
    std::lock_guard<std::mutex> lock(page_mutex_);
    ui9_next_arg_ = arg;
  }
  OpenPage(PageKind(kind), game);
  pages_.back()->title = title;
}

// Frame thread, every frame (ApplyPageUpdates): work the threads queued, the
// install progress line.
void MetroHome::Ui9Tick() {
  std::vector<std::function<void()>> tasks;
  {
    std::lock_guard<std::mutex> lock(page_mutex_);
    tasks.swap(ui9_tasks_);
  }
  for (auto& t : tasks) t();
  const int pm = ui9_install_permille_.load();
  if (pm >= 0 && popup_ && popup_->title == "Installing" && !popup_->closing) {
    const uint64_t done = ui9_install_done_.load(), total = ui9_install_total_.load();
    popup_->text = TF("{}   ·   {} %   ({} of {})", ui9_install_name_, pm / 10,
                      content::SizeText(done), content::SizeText(total));
  }
}

void MetroHome::Ui9Post(std::function<void()> task) {
  std::lock_guard<std::mutex> lock(page_mutex_);
  ui9_tasks_.push_back(std::move(task));
}

// Rebuilds every open page of |kind| (after a change from a thread).
void MetroHome::Ui9Refresh(int kind) {
  for (auto& p : pages_) {
    if (int(p->kind) == kind) BuildPage(p->id, p->kind, p->game);
  }
}

// ------------------------------------------------------------ content page
void MetroHome::BuildContentPage(uint32_t id, int game) {
  if (game < 0 || game >= int(games_.size())) return;
  const Game g = games_[game];
  std::thread([this, id, g, game] {
    std::vector<Row> rows;
    auto header = [&](const std::string& t) {
      Row r;
      r.kind = Row::kHeader;
      r.label = t;
      rows.push_back(std::move(r));
    };
    auto info = [&](const std::string& label, const std::string& value,
                    const std::string& help) {
      Row r;
      r.kind = Row::kInfo;
      r.label = label;
      r.value = value;
      r.help = help;
      rows.push_back(std::move(r));
    };
    const uint32_t tid = g.title_id;
    if (!tid) {
      info("This game is not read yet", "",
           "Its title id is not known yet: open the game once from the library, "
           "then come back.");
      std::lock_guard<std::mutex> lock(page_mutex_);
      page_rows_.push_back({id, std::move(rows), "Downloadable Content & Updates"});
      return;
    }
    const auto items = content::List(tid);
    // The disc's own version (the executable's header).
    std::string disc_version;
    {
      std::vector<uint8_t> xex;
      content::PackageInfo base;
      if (launcher::ReadExecutable(g, xex) &&
          content::ParsePackage(xex.data(), xex.size(), &base)) {
        disc_version = content::VersionText(base.version);
      }
    }
    const content::LastRun last = content::ReadLastRun(tid, stats::LogName(g.key));

    // Title updates + the picker.
    header("Title updates");
    std::vector<const content::Installed*> tus;
    for (const auto& it : items) {
      if (it.info.content_type == content::kTypeUpdate) tus.push_back(&it);
    }
    // By version (then name): the picker's order stays put when one is chosen.
    std::stable_sort(tus.begin(), tus.end(), [](const auto* a, const auto* b) {
      if (a->info.version != b->info.version) return a->info.version < b->info.version;
      return a->file < b->file;
    });
    {
      Row r;
      r.kind = Row::kChoice;
      r.label = "Title update in use";
      r.choices.push_back("None (the disc as it is)");
      r.choice_help.push_back("The game runs without an update.");
      std::vector<std::string> files = {""};
      for (const auto* it : tus) {
        r.choices.push_back(it->info.ok && it->info.version
                                ? TF("Version {}", content::VersionText(it->info.version))
                                : it->file);
        r.choice_help.push_back(it->info.display_name + " (" + it->file + ")");
        files.push_back(it->file);
        if (it->enabled) r.choice = int(r.choices.size()) - 1;
      }
      r.help = "Only one update is used at a time. Built-in fixes and patches "
               "are made for one exact version of a game's code: with another "
               "update some may stop applying. Used the next time the game starts.";
      if (!disc_version.empty()) r.help = TF("{} Your disc: version {}.", i18n::T(r.help), disc_version);
      r.act = [this, tid, files](Row& row) {
        const std::string file = files[std::clamp(row.choice, 0, int(files.size()) - 1)];
        LatestWrite([this, tid, file] {
          std::string rep;
          content::UseUpdate(tid, file, &rep);
          XELOGI("XPS360 ui9: {:08X} title update in use: {}", tid,
                 file.empty() ? std::string("none") : file);
          Ui9Post([this] { Ui9Refresh(kUi9ContentPage); });
        });
      };
      if (tus.empty()) {
        r.kind = Row::kInfo;  // nothing to choose: no arrows
        r.value = "None installed";
        r.choices.clear();
        r.choice_help.clear();
        r.act = nullptr;
        r.help = "No title update for this game yet. Install one from a USB "
                 "drive or /data (Install from...), or copy it into "
                 "/data/xps360/content-drop/ and press Play.";
      }
      rows.push_back(std::move(r));
    }
    if (!disc_version.empty()) {
      info("Disc version", disc_version,
           "The version of the game's code on your disc. An update names the "
           "version it is made for.");
    }
    for (const auto* it : tus) {
      Row r;
      r.kind = Row::kAction;
      r.tall = true;
      r.label = it->info.display_name;
      r.sub = TF("{}{}   ·   {}",
                 it->info.version ? TF("Version {}", content::VersionText(it->info.version))
                                  : it->file,
                 it->info.base_version
                     ? TF("   ·   for disc version {}", content::VersionText(it->info.base_version))
                     : std::string(),
                 content::SizeText(it->bytes));
      r.value = it->enabled ? "In use" : "Off";
      r.dim = !it->enabled;
      r.icon = icons::kArrowDownload;
      r.help = TF("File: {}. Cross: use it, or delete it.", it->file);
      if (it->enabled && !last.update.empty()) {
        r.help = TF("{} Last time the game started, this update was {}.", r.help, last.update);
      }
      if (it->enabled && !last.module_hash.empty()) {
        r.help = TF("{} Game code then: {}.", r.help, last.module_hash);
      }
      const content::Installed copy = *it;
      r.act = [this, tid, copy](Row&) { ContentItemMenu(tid, copy); };
      rows.push_back(std::move(r));
    }

    // Downloadable content: on / off each.
    header("Downloadable content");
    int dlc = 0;
    for (const auto& it : items) {
      if (it.info.content_type != content::kTypeDlc) continue;
      ++dlc;
      Row r;
      r.kind = Row::kToggle;
      r.label = it.info.display_name;
      r.on = it.enabled;
      r.help = TF("{}, {}. File: {}. Off = kept on the console where the game does not see "
                  "it. Used the next time the game starts.",
                  it.info.ok ? TF("{} package", it.info.magic) : i18n::T(std::string("Extracted package")),
                  content::SizeText(it.bytes), it.file);
      if (!it.info.description.empty()) r.help = TF("{}  {}", it.info.description, r.help);
      const content::Installed copy = it;
      r.act = [this, copy](Row& row) {
        std::thread([this, copy, on = row.on] {
          std::string rep;
          if (!content::SetEnabled(copy, on, &rep)) {
            Ui9Post([this, rep] {
              ShowMessage("Not changed", rep);
              Ui9Refresh(kUi9ContentPage);
            });
            return;
          }
          Ui9Post([this] { Ui9Refresh(kUi9ContentPage); });
        }).detach();
      };
      rows.push_back(std::move(r));
    }
    for (const std::string& d : last.disc_packages) {
      ++dlc;
      info(d, "Install disc",
           "Content on the game's other disc (an install disc beside it in its "
           "folder). Used in place when the game starts - nothing to install.");
    }
    if (!dlc) {
      info("None installed", "",
           "Map packs, add-ons and other marketplace content you own. Install "
           "it from a USB drive or /data (Install from...), or copy it into "
           "/data/xps360/content-drop/ and press Play.");
    }

    // Installing.
    header("Install");
    {
      Row r;
      r.kind = Row::kAction;
      r.label = "Install from...";
      r.icon = icons::kStorage;
      r.help = "Pick an update or a downloadable content package on a USB drive "
               "or in /data. It is checked first: it has to be for this game. "
               "Nothing is replaced without asking.";
      r.act = [this, game](Row&) {
        Ui9OpenPage(kUi9PickerPage, game, "Install from...", "");
      };
      rows.push_back(std::move(r));
    }
    {
      Row r;
      r.kind = Row::kToggle;
      r.label = "Install automatically on Play";
      r.on = cvars::ps5_content_drop_install;
      r.help = "Copy updates and downloadable content over FTP into "
               "/data/xps360/content-drop/ (or a sub-folder named after the "
               "title id) and press Play: this game's packages move into place "
               "first. A name that is already installed is left in the drop "
               "folder. For every game.";
      r.act = [](Row& row) {
        cvars::ps5_content_drop_install = row.on;
        std::thread([on = row.on] {
          options::SetSetting("ps5_content_drop_install", on ? "true" : "false");
        }).detach();
      };
      rows.push_back(std::move(r));
    }
    const auto drop = content::DropFiles(tid);
    if (!drop.empty()) {
      std::string names;
      for (const auto& p : drop) names += (names.empty() ? "" : ", ") + p.substr(p.find_last_of('/') + 1);
      info("Waiting in the drop folder", std::to_string(drop.size()),
           TF("For this game in /data/xps360/content-drop: {}. They go in when you press "
              "Play (with the switch above on).",
              names));
    }
    std::string subtitle = TF("Downloadable Content & Updates   ·   {}", content::Hex8(tid));
    std::lock_guard<std::mutex> lock(page_mutex_);
    page_rows_.push_back({id, std::move(rows), subtitle});
  }).detach();
}

void MetroHome::ContentItemMenu(uint32_t tid, const content::Installed& it) {
  Popup p;
  p.title = it.info.display_name;
  p.text = it.file + "   ·   " + content::SizeText(it.bytes);
  const bool tu = it.info.content_type == content::kTypeUpdate;
  if (tu) {
    p.items.push_back({"Use this update", !it.enabled, [this, tid, file = it.file] {
                         std::thread([this, tid, file] {
                           std::string rep;
                           content::UseUpdate(tid, file, &rep);
                           Ui9Post([this] { Ui9Refresh(kUi9ContentPage); });
                         }).detach();
                       }});
    p.items.push_back({"Don't use it", it.enabled, [this, tid] {
                         std::thread([this, tid] {
                           std::string rep;
                           content::UseUpdate(tid, "", &rep);
                           Ui9Post([this] { Ui9Refresh(kUi9ContentPage); });
                         }).detach();
                       }});
  }
  p.items.push_back({"Delete...", true, [this, it] {
                       Popup q;
                       q.title = "Delete it?";
                       q.text = TF("{} ({}) is deleted from the console.",
                                   it.info.display_name, content::SizeText(it.bytes));
                       q.items.push_back({"Delete", true, [this, it] {
                                            std::thread([this, it] {
                                              const bool ok = Ui9Delete(it);
                                              Ui9Post([this, ok] {
                                                if (!ok) ShowMessage("Not deleted", "The package could not be removed.");
                                                Ui9Refresh(kUi9ContentPage);
                                              });
                                            }).detach();
                                          }});
                       q.items.push_back({"Cancel", true, nullptr});
                       ShowPopup(std::move(q));
                       popup_->focus = 1;
                     }});
  p.items.push_back({"Cancel", true, nullptr});
  ShowPopup(std::move(p));
}

// Only after the user's yes (ContentItemMenu > Delete > Delete).
bool MetroHome::Ui9Delete(const content::Installed& it) {
  std::function<bool(const std::string&)> rm = [&](const std::string& path) {
    struct stat st {};
    if (stat(path.c_str(), &st) != 0) return true;
    if (S_ISDIR(st.st_mode)) {
      bool ok = true;
      if (DIR* d = opendir(path.c_str())) {
        while (dirent* e = readdir(d)) {
          const std::string n = e->d_name;
          if (n != "." && n != "..") ok &= rm(path + "/" + n);
        }
        closedir(d);
      }
      return rmdir(path.c_str()) == 0 && ok;
    }
    return std::remove(path.c_str()) == 0;
  };
  const bool ok = rm(it.path);
  XELOGI("XPS360 ui9: content {} deleted by the user ({})", it.path, ok ? "ok" : "FAILED");
  return ok;
}

// ------------------------------------------------------------ the picker
void MetroHome::BuildPickerPage(uint32_t id, int game) {
  std::string dir;
  {
    std::lock_guard<std::mutex> lock(page_mutex_);
    auto it = ui9_page_arg_.find(id);
    if (it == ui9_page_arg_.end()) {
      ui9_page_arg_[id] = ui9_next_arg_;
      it = ui9_page_arg_.find(id);
    }
    dir = it->second;
  }
  const uint32_t tid = game >= 0 && game < int(games_.size()) ? games_[game].title_id : 0;
  std::thread([this, id, game, dir, tid] {
    std::vector<Row> rows;
    const auto entries = dir.empty() ? content::PickerRoots() : content::Browse(dir);
    int read = 0;
    for (const auto& e : entries) {
      Row r;
      r.kind = Row::kAction;
      r.label = e.name;
      if (e.dir) {
        r.icon = dir.empty() && e.path != "/data" ? icons::kHardDrive : icons::kStorage;
        r.help = e.path;
        const std::string path = e.path, name = e.name;
        r.act = [this, game, path, name](Row&) {
          Ui9OpenPage(kUi9PickerPage, game, name, path);
        };
      } else {
        r.value = content::SizeText(e.bytes);
        r.icon = icons::kInfo;
        r.help = e.path;
        // What it is (the first 300 files: a header read each).
        if (read < 300 && e.bytes >= 4) {
          ++read;
          content::PackageInfo pi;
          if (content::ReadPackage(e.path, &pi) && pi.kind() != content::Kind::kOther) {
            const bool mine = pi.title_id == tid;
            r.tall = true;
            const std::string what =
                pi.kind() == content::Kind::kUpdate && pi.version
                    ? TF("{} {}", i18n::T(content::KindName(pi.kind())),
                         content::VersionText(pi.version))
                    : i18n::T(std::string(content::KindName(pi.kind())));
            r.sub = mine ? TF("{}   ·   for this game", what)
                         : TF("{}   ·   for {}", what, content::Hex8(pi.title_id));
            r.dim = !mine;
            r.icon = mine ? icons::kArrowDownload : icons::kInfo;
            if (!pi.display_name.empty()) r.label = pi.display_name + "   (" + e.name + ")";
          }
        }
        const std::string path = e.path;
        r.act = [this, game, path](Row&) { InstallPicked(game, path, false); };
      }
      rows.push_back(std::move(r));
    }
    if (rows.empty()) {
      Row r;
      r.kind = Row::kInfo;
      r.label = dir.empty() ? "No storage found" : "This folder is empty";
      r.help = dir.empty() ? "Plug in a USB drive (exFAT / FAT32) and open this page again."
                           : dir;
      rows.push_back(std::move(r));
    }
    std::lock_guard<std::mutex> lock(page_mutex_);
    page_rows_.push_back({id, std::move(rows),
                          dir.empty() ? std::string("Pick a drive") : dir});
  }).detach();
}

// Checks the picked file (a thread), then asks / installs with progress.
void MetroHome::InstallPicked(int game, const std::string& path, bool replace) {
  if (game < 0 || game >= int(games_.size())) return;
  const uint32_t tid = games_[game].title_id;
  std::thread([this, game, path, tid, replace] {
    const content::Check c = content::CheckInstall(path, tid);
    Ui9Post([this, game, path, tid, replace, c] {
      if (c.verdict == content::Verdict::kSame) {
        ShowMessage("Already installed", c.text);
        return;
      }
      if (c.verdict == content::Verdict::kExists && !replace) {
        Popup p;
        p.title = "Replace it?";
        p.text = c.text;
        p.items.push_back({"Replace", true, [this, game, path] { InstallPicked(game, path, true); }});
        p.items.push_back({"Cancel", true, nullptr});
        ShowPopup(std::move(p));
        popup_->focus = 1;
        return;
      }
      if (c.verdict != content::Verdict::kOk && c.verdict != content::Verdict::kExists) {
        ShowMessage(c.verdict == content::Verdict::kWrongTitle ? "For another game"
                    : c.verdict == content::Verdict::kWrongType ? "Not an update or DLC"
                                                                 : "Not a package",
                    c.text);
        return;
      }
      // Install (a copy: the picked file stays where it is).
      ui9_install_name_ = c.info.display_name;
      ui9_install_done_ = 0;
      ui9_install_total_ = 0;
      ui9_install_permille_ = 0;
      Popup p;
      p.title = "Installing";
      p.text = c.info.display_name;
      ShowPopup(std::move(p));
      std::thread([this, path, tid, replace] {
        std::string rep;
        const bool ok = content::Install(
            path, tid, replace, false, &rep, [this](uint64_t done, uint64_t total) {
              ui9_install_done_ = done;
              ui9_install_total_ = total;
              ui9_install_permille_ = total ? int(done * 1000 / total) : 0;
            });
        Ui9Post([this, ok, rep] {
          ui9_install_permille_ = -1;
          if (popup_ && popup_->title == "Installing") {
            popup_->closing = true;
            popup_->t0 = now_;
          }
          ShowMessage(ok ? "Installed" : "Not installed", rep);
          Ui9Refresh(kUi9ContentPage);
        });
      }).detach();
    });
  }).detach();
}

// Play: the game's drop-folder packages go in first (with the switch on).
// Returns at once; the launch waits for g_drop_busy (a rename each, fast).
void MetroHome::Ui9BeforeStart(int index) {
  if (!cvars::ps5_content_drop_install || index < 0 || index >= int(games_.size())) return;
  const uint32_t tid = games_[index].title_id;
  if (!tid) return;
  g_drop_busy = true;
  std::thread([tid, name = games_[index].Name()] {
    std::string rep;
    const int n = content::InstallFromDrop(tid, &rep);
    if (n || !rep.empty()) {
      XELOGI("XPS360 ui9: Play {:08X}: {} package(s) from the drop folder. {}", tid, n, rep);
    }
    // XPS360 nt: sent now - the game's start waits for g_drop_busy.
    if (n > 0) {
      notify::Event(TF("Update installed for {}", name),
                    n == 1 ? i18n::T(std::string("1 package")) : TF("{} packages", n),
                    notify::GameIcon(tid), true);
    }
    g_drop_busy = false;
  }).detach();
}

bool MetroHome::Ui9StartReady() const { return !g_drop_busy.load(); }

// ------------------------------------------------------------ profiles
void MetroHome::BuildProfilePage(uint32_t id) {
  const TextureId avatar = avatar_tex_;
  const uint32_t score = gamerscore_;
  const trophy::Counts trophies = profile_trophies_;  // XPS360 trophy
  const std::string psn = gamertag_;
  std::thread([this, id, avatar, score, trophies, psn] {
    std::vector<Row> rows;
    const auto list = accounts::List();
    uint64_t slot[accounts::kSlots];
    for (int s = 0; s < accounts::kSlots; ++s) slot[s] = accounts::Slot(s);
    const uint64_t p1 = accounts::Player1();
    auto tag_of = [&](uint64_t x) {
      for (const auto& a : list) {
        if (a.xuid == x) return a.gamertag.empty() ? accounts::XuidText(x) : a.gamertag;
      }
      return accounts::XuidText(x);
    };
    {
      Row r;
      r.kind = Row::kHeader;
      r.label = "Players";
      rows.push_back(std::move(r));
    }
    for (int s = 0; s < accounts::kSlots; ++s) {
      Row r;
      r.kind = Row::kChoice;
      r.label = TF("Player {}", s + 1);
      r.icon = icons::kXboxController;
      std::vector<uint64_t> xuids = {0};
      // XPS360 mp: players 2-4's Automatic = the first free profile when
      // their controller comes (ps5_auto_profiles).
      r.choices.push_back(s == 0 ? (p1 ? TF("Automatic ({})", tag_of(p1)) : std::string("Automatic"))
                                 : std::string("Automatic"));
      for (const auto& a : list) {
        bool elsewhere = false;  // a profile plays in one slot only
        for (int o = 0; o < accounts::kSlots; ++o) elsewhere |= o != s && slot[o] == a.xuid;
        if (elsewhere) continue;
        r.choices.push_back(a.gamertag.empty() ? accounts::XuidText(a.xuid) : a.gamertag);
        xuids.push_back(a.xuid);
        if (slot[s] == a.xuid) r.choice = int(xuids.size()) - 1;
      }
      r.help = s == 0
                   ? "The profile your controller plays as. Automatic: when a game "
                     "asks, it signs in the first profile (as before). A chosen one "
                     "is signed in when the game starts. Used the next time a game "
                     "starts."
                   : TF("The profile of player {}. With Extra controllers on, it signs in "
                        "when another PS5 user's controller comes (in the order they come). "
                        "Automatic: the first profile nobody plays as. The Guide can change "
                        "it during a game.",
                        s + 1);
      r.act = [this, s, xuids](Row& row) {
        const uint64_t x = xuids[std::clamp(row.choice, 0, int(xuids.size()) - 1)];
        LatestWrite([this, s, x] {
          accounts::SetSlot(s, x);
          profile::PlayerChanged();
          Ui9Post([this] { Ui9Refresh(int(PageKind::kProfile)); });
        });
      };
      rows.push_back(std::move(r));
    }
    {
      Row r;
      r.kind = Row::kToggle;
      r.label = "Extra controllers (players 2-4)";
      r.on = cvars::ps5_extra_pads;
      r.help = "Each other PS5 user signed in on the console with their own "
               "DualSense plays as player 2, 3 or 4, and that player's profile "
               "signs in as the pad comes. Off: only your controller (player 1). "
               "Used the next time a game starts.";
      r.act = [](Row& row) {
        cvars::ps5_extra_pads = row.on;
        std::thread([on = row.on] {
          options::SetSetting("ps5_extra_pads", on ? "true" : "false");
        }).detach();
      };
      rows.push_back(std::move(r));
    }
    {
      Row r;
      r.kind = Row::kHeader;
      r.label = "Profiles on this console";
      rows.push_back(std::move(r));
    }
    for (const auto& a : list) {
      Row r;
      r.kind = Row::kAction;
      r.tall = true;
      r.label = a.gamertag.empty() ? "(unreadable profile)" : a.gamertag;
      int in = -1;
      for (int s = 0; s < accounts::kSlots; ++s) {
        if (slot[s] == a.xuid) in = s;
      }
      if (in < 0 && a.xuid == p1) in = 0;
      r.value = in >= 0 ? TF("Player {}", in + 1) : "";
      r.sub = a.xuid == p1 ? TF("Achievements shown on the dashboard   ·   {}",
                                accounts::XuidText(a.xuid))
                           : accounts::XuidText(a.xuid);
      if (a.xuid == p1 && avatar != kAnyTexture) r.tex = avatar;
      else r.icon = icons::kPerson;
      r.help = "Cross: rename it, choose its player, or delete it. Its game saves "
               "and achievements stay with it.";
      const uint64_t x = a.xuid;
      const std::string tag = a.gamertag;
      r.act = [this, x, tag](Row&) { ProfileMenu(x, tag); };
      rows.push_back(std::move(r));
    }
    {
      Row r;
      r.kind = Row::kAction;
      r.label = "Create profile";
      r.icon = icons::kAddCircle;
      r.help = "A new local profile with its own gamertag, saves and achievements. "
               "Type the gamertag on the keyboard (Square = capitals).";
      const std::string suggest = list.empty() ? accounts::GamertagFrom(psn) : std::string();
      r.act = [this, suggest](Row&) {
        OpenTextKeyboard("New profile", suggest, 15, [this](const std::string& text) {
          std::thread([this, text] {
            uint64_t x = 0;
            std::string why;
            const bool ok = accounts::Create(text, &x, &why);
            profile::PlayerChanged();
            Ui9Post([this, ok, why, text] {
              if (!ok) ShowMessage("Not created", why);
              else ShowMessage("Profile created", TF("{} is ready. Choose its player above.", text));
              Ui9Refresh(int(PageKind::kProfile));
            });
          }).detach();
        });
      };
      rows.push_back(std::move(r));
    }
    {
      Row r;
      r.kind = Row::kHeader;
      r.label = "Player 1";
      rows.push_back(std::move(r));
    }
    {
      Row r;
      r.kind = Row::kInfo;
      r.label = "Gamerscore";
      r.value = std::to_string(score) + " G";
      r.help = "Every achievement player 1's profile unlocked on this console.";
      if (cvars::ps5_achievement_style == 1) {  // XPS360 trophy
        r.label = "Trophies";
        r.value.clear();
        r.counts = true;
        r.tcounts = trophies;
        r.help = "Every achievement player 1's profile unlocked on this console, as "
                 "PS5-style trophies (platinum = a game with every achievement).";
      }
      rows.push_back(std::move(r));
      Row pic;
      pic.kind = Row::kInfo;
      pic.label = "Gamer picture";
      pic.value = avatar != kAnyTexture ? "PSN avatar" : "XPS360 picture";
      pic.help = "Player 1 shows your PSN avatar from the console, when it can be read.";
      rows.push_back(std::move(pic));
    }
    if (std::string(cvars::ps5_ui_gamertag) != "Player") {
      Row r;
      r.kind = Row::kAction;
      r.label = "Use the profile's gamertag";
      r.value = cvars::ps5_ui_gamertag;
      r.help = "The dashboard shows the name set in settings.toml "
               "(ps5_ui_gamertag). This drops it.";
      r.act = [this](Row&) {
        cvars::ps5_ui_gamertag = "Player";
        std::thread([] { options::SetSetting("ps5_ui_gamertag", "\"Player\""); }).detach();
        RebuildTop();
      };
      rows.push_back(std::move(r));
    }
    std::lock_guard<std::mutex> lock(page_mutex_);
    page_rows_.push_back({id, std::move(rows),
                          list.size() == 1
                              ? TF("1 profile on this console. Up to 4 players.")
                              : TF("{} profiles on this console. Up to 4 players.",
                                   list.size())});
  }).detach();
}

void MetroHome::ProfileMenu(uint64_t xuid, const std::string& tag) {
  Popup p;
  p.title = tag.empty() ? accounts::XuidText(xuid) : tag;
  p.items.push_back({"Rename", true, [this, xuid, tag] {
                       OpenTextKeyboard("Rename profile", tag, 15,
                                        [this, xuid](const std::string& text) {
                                          std::thread([this, xuid, text] {
                                            std::string why;
                                            const bool ok = accounts::Rename(xuid, text, &why);
                                            profile::PlayerChanged();
                                            Ui9Post([this, ok, why] {
                                              if (!ok) ShowMessage("Not renamed", why);
                                              Ui9Refresh(int(PageKind::kProfile));
                                            });
                                          }).detach();
                                        });
                     }});
  p.items.push_back({"Make player 1", accounts::Slot(0) != xuid, [this, xuid] {
                       std::thread([this, xuid] {
                         accounts::SetSlot(0, xuid);
                         profile::PlayerChanged();
                         Ui9Post([this] { Ui9Refresh(int(PageKind::kProfile)); });
                       }).detach();
                     }});
  p.items.push_back({"Delete...", true, [this, xuid, tag] {
                       Popup q;
                       q.title = TF("Delete {}?", tag.empty() ? accounts::XuidText(xuid) : tag);
                       q.text = "The profile and its game saves move to "
                                "/data/xps360/profiles-deleted (kept on the console, "
                                "not erased). Games will not see it any more.";
                       q.items.push_back({"Delete", true, [this, xuid] {
                                            std::thread([this, xuid] {
                                              std::string why;
                                              const bool ok = accounts::Remove(xuid, &why);
                                              profile::PlayerChanged();
                                              Ui9Post([this, ok, why] {
                                                if (!ok) ShowMessage("Not deleted", why);
                                                Ui9Refresh(int(PageKind::kProfile));
                                              });
                                            }).detach();
                                          }});
                       q.items.push_back({"Cancel", true, nullptr});
                       ShowPopup(std::move(q));
                       popup_->focus = 1;
                     }});
  p.items.push_back({"Cancel", true, nullptr});
  ShowPopup(std::move(p));
}

// ------------------------------------------------------------ text keyboard
// The search keyboard (metro_styles.inc) in text mode: a title, the text,
// Square = capitals; Done / R2 / Options = |done|(text), Circle on an empty
// field = cancel.
void MetroHome::OpenTextKeyboard(const std::string& title, const std::string& text,
                                 int max_len,
                                 std::function<void(const std::string&)> done) {
  if (kb_open_) return;
  kb_mode_ = 1;
  kb_title_ = title;
  kb_text_ = text;
  kb_max_ = max_len;
  kb_caps_ = text.empty();
  kb_done_ = std::move(done);
  kb_open_ = true;
  kb_closing_ = false;
  kb_t0_ = now_;
  kb_row_ = 1;
  kb_col_ = 0;
  kb_rt_ = true;
  kb_held_ = -1;
  Feedback(sound::Cue::kSelect);
  XELOGI("XPS360 ui9: text keyboard '{}'", title);
}

void MetroHome::CloseTextKeyboard(bool ok) {
  if (!kb_open_ || kb_closing_) return;
  const std::string text = launcher::Trim(kb_text_);
  if (ok && kb_max_ == 15) {
    // A gamertag: Edge's rule, said before the keyboard closes.
    const std::string bad = accounts::CheckGamertag(text);
    if (!bad.empty()) {
      ShowMessage("Not a gamertag", bad);
      return;
    }
  }
  kb_closing_ = true;
  kb_t0_ = now_;
  page_lt_ = page_rt_ = true;  // the held R2 (Done) is no page-down after
  Feedback(ok ? sound::Cue::kSelect : sound::Cue::kBack);
  auto done = std::move(kb_done_);
  kb_done_ = nullptr;
  XELOGI("XPS360 ui9: text keyboard {} ('{}')", ok ? "done" : "cancelled", text);
  if (ok && done) done(text);
}
