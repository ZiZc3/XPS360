// XPS360 sm: the save manager - the Xbox 360 "Memory" screen. Settings >
// Storage > Saved games (every game) and Game Options > Storage and caches >
// Saved games (this game): the games with saves (icon, name, size, a size
// bar), a game's saves (picture, name, size, date) and its backups, and per
// save Copy to USB drive / Back up / Restore / Delete (always asked first).
// Part of metro_home.cc (MetroHome members; included at its end, inside its
// anonymous namespace). Data: xui360/saves.h.

namespace {
// Page kinds (outside the PageKind list, as ui9's 100 / 101, gocat's 103).
constexpr int kSavesPage = 104,      // every game with saves
    kSaveGamePage = 105,             // one game's saves (arg: its title id)
    kSaveBackupsPage = 106;          // backups (arg: "TID" or "TID:XUID:name")
std::atomic<bool> g_save_busy{false};

std::string SmHex8(uint32_t v) { return fmt::format("{:08X}", v); }
}  // namespace

// The page's argument (kept per page id, so a rebuild finds it again).
std::string MetroHome::SavesArg(uint32_t id) {
  std::lock_guard<std::mutex> lock(page_mutex_);
  auto it = ui9_page_arg_.find(id);
  if (it == ui9_page_arg_.end()) {
    ui9_page_arg_[id] = ui9_next_arg_;
    it = ui9_page_arg_.find(id);
  }
  return it->second;
}

void MetroHome::SavesOpen(uint32_t title_id, int game, const std::string& title) {
  if (!title_id) {
    Ui9OpenPage(kSavesPage, -1, "Saved games", "");
  } else {
    Ui9OpenPage(kSaveGamePage, game, title, SmHex8(title_id));
  }
  XELOGI("XPS360 sm: Saved games {}", title_id ? SmHex8(title_id) : std::string("(all)"));
}

void MetroHome::SavesRefresh() {
  for (int k : {kSavesPage, kSaveGamePage, kSaveBackupsPage, int(PageKind::kStorage), 103}) {
    Ui9Refresh(k);
  }
}

bool MetroHome::SavesBuildPage(uint32_t id, PageKind kind, int game) {
  const int k = int(kind);
  if (k != kSavesPage && k != kSaveGamePage && k != kSaveBackupsPage) return false;
  const std::string arg = SavesArg(id);
  // The library's names (the catalog title the dashboard shows) by title id.
  auto lib = std::make_shared<std::map<uint32_t, std::pair<int, std::string>>>();
  for (size_t i = 0; i < games_.size(); ++i) {
    if (games_[i].title_id && !lib->count(games_[i].title_id)) {
      (*lib)[games_[i].title_id] = {int(i), Title(int(i))};
    }
  }
  std::thread([this, id, k, arg, lib, game] {
    std::vector<Row> rows;
    std::vector<PendingIcon> pics;
    std::string subtitle;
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
    std::map<uint64_t, std::string> tags;
    for (const auto& a : accounts::List()) {
      tags[a.xuid] = a.gamertag.empty() ? accounts::XuidText(a.xuid) : a.gamertag;
    }
    auto tag_of = [&](uint64_t x) {
      auto it = tags.find(x);
      return it != tags.end() ? it->second : saves::XuidText(x);
    };
    auto name_of = [&](uint32_t tid, const std::string& fallback) {
      auto it = lib->find(tid);
      if (it != lib->end() && !it->second.second.empty()) return it->second.second;
      return fallback.empty() ? TF("Game {}", SmHex8(tid)) : fallback;
    };
    // A row's picture (PNG / JPEG bytes), handed to the frame thread.
    auto picture = [&](Row& r, const std::string& data) {
      r.tag = uint32_t(rows.size()) + 1;
      if (data.size() < 8) return;
      int w = 0, h = 0, n = 0;
      uint8_t* px = stbi_load_from_memory(reinterpret_cast<const uint8_t*>(data.data()),
                                          int(data.size()), &w, &h, &n, 4);
      if (!px) return;
      if (w > 0 && h > 0 && w <= 1024 && h <= 1024) {
        PendingIcon pi;
        pi.page = id;
        pi.tag = r.tag;
        pi.img.w = w;
        pi.img.h = h;
        pi.img.rgba.assign(px, px + size_t(w) * h * 4);
        pics.push_back(std::move(pi));
        r.pic = true;
      }
      stbi_image_free(px);
    };
    auto n_saves = [](size_t n) { return n == 1 ? TF("1 save") : TF("{} saves", n); };

    if (k == kSavesPage) {
      // ------------------------------------------------ every game
      const auto list = saves::List();
      std::vector<uint64_t> xuids;
      uint64_t total = 0, most = 1;
      size_t count = 0;
      for (const auto& g : list) {
        total += g.bytes;
        most = std::max(most, g.bytes);
        count += g.saves.size();
        for (uint64_t x : g.xuids) {
          if (std::find(xuids.begin(), xuids.end(), x) == xuids.end()) xuids.push_back(x);
        }
      }
      header("Games with saves");
      for (const auto& g : list) {
        Row r;
        r.kind = Row::kAction;
        r.tall = true;
        r.icon = icons::kFolder;
        const std::string name = name_of(g.title_id, g.name);
        r.label = name;
        r.sub = TF("{}   \xC2\xB7   last saved {}", n_saves(g.saves.size()),
                   saves::DateText(g.newest));
        if (xuids.size() > 1) {
          std::string who;
          for (uint64_t x : g.xuids) who += (who.empty() ? "" : ", ") + tag_of(x);
          r.sub += "   \xC2\xB7   " + who;
        }
        r.value = saves::SizeText(g.bytes);
        r.bar = float(double(g.bytes) / double(most));
        r.help = TF("{} ({}): {}, {}. Cross: its saves - copy them to a USB drive, back them "
                    "up, restore a backup or delete them.",
                    name, SmHex8(g.title_id), n_saves(g.saves.size()), saves::SizeText(g.bytes));
        std::string pic = saves::GameIcon(g.title_id);
        if (pic.empty() && !g.saves.empty()) pic = saves::Thumbnail(g.saves.front());
        picture(r, pic);
        auto it = lib->find(g.title_id);
        const int gi = it != lib->end() ? it->second.first : -1;
        const uint32_t tid = g.title_id;
        r.act = [this, tid, gi, name](Row&) { SavesOpen(tid, gi, name); };
        rows.push_back(std::move(r));
      }
      if (list.empty()) {
        info("No saved games yet", "",
             "Games keep their saves in /data/xps360/content/<profile>/<title id>/00000001. "
             "They show here once a game has saved.");
      }
      header("Backups");
      {
        const auto all = saves::Backups(0);
        Row r;
        r.kind = all.empty() ? Row::kInfo : Row::kAction;
        r.icon = icons::kHistory;
        r.label = all.empty() ? "No backups yet" : "Backups";
        r.value = all.empty() ? "" : std::to_string(all.size());
        r.help = "Back up copies a save into /data/xps360/save-backups/<date>/ (the same "
                 "folders as the saves). Restore puts one back. Copy to USB drive writes "
                 "the same folders to <drive>/XPS360/save-backups/.";
        if (!all.empty()) {
          r.act = [this](Row&) { Ui9OpenPage(kSaveBackupsPage, -1, "Save backups", "0"); };
        }
        rows.push_back(std::move(r));
      }
      subtitle = list.empty() ? std::string("Game saves on this console")
                              : count == 1
                                    ? TF("1 save, {} on this console", saves::SizeText(total))
                                    : TF("{} saves, {} on this console", count,
                                         saves::SizeText(total));
    } else if (k == kSaveGamePage) {
      // ------------------------------------------------ one game
      const uint32_t tid = uint32_t(std::strtoul(arg.c_str(), nullptr, 16));
      const auto list = saves::List(tid);
      const auto drives = saves::Drives();
      const auto backups = saves::Backups(tid);
      const std::string game_name = name_of(tid, list.empty() ? saves::TitleName(tid)
                                                              : list.front().name);
      const bool several = !list.empty() && list.front().xuids.size() > 1;
      uint64_t last_x = ~0ull;
      size_t n = 0;
      if (list.empty()) {
        header("Saves");
        info("No saves for this game", "",
             TF("This game has not saved on this console yet (profiles' saves are in "
                "/data/xps360/content/<profile>/{}/00000001).",
                SmHex8(tid)));
      }
      for (const auto& s : list.empty() ? std::vector<saves::Save>() : list.front().saves) {
        if (s.xuid != last_x) {
          header(several ? TF("{}'s saves", tag_of(s.xuid)) : std::string("Saves"));
          last_x = s.xuid;
        }
        ++n;
        Row r;
        r.kind = Row::kAction;
        r.tall = true;
        r.icon = icons::kFolder;
        r.label = s.Shown();
        r.sub = saves::DateText(s.mtime);
        if (!s.display.empty() && s.display != s.name) r.sub += "   \xC2\xB7   " + s.name;
        r.value = saves::SizeText(s.bytes);
        size_t nb = 0;
        for (const auto& b : backups) nb += b.xuid == s.xuid && b.name == s.name;
        r.help = TF("Profile {}. File: {}, {}, saved {}. {} Cross: copy it to a USB drive, "
                    "back it up, restore a backup or delete it.",
                    tag_of(s.xuid), s.name, saves::SizeText(s.bytes), saves::DateText(s.mtime),
                    nb == 1 ? TF("1 backup.") : nb ? TF("{} backups.", nb)
                                                   : TF("No backup yet."));
        picture(r, saves::Thumbnail(s));
        const saves::Save copy = s;
        const std::string tag = tag_of(s.xuid);
        r.act = [this, copy, drives, nb, game_name, tag](Row&) {
          SaveMenu(copy, drives, nb, game_name, tag);
        };
        rows.push_back(std::move(r));
      }
      header("Backups");
      {
        Row r;
        r.kind = backups.empty() ? Row::kInfo : Row::kAction;
        r.icon = icons::kHistory;
        r.label = backups.empty() ? "No backups yet" : "Restore from a backup";
        r.value = backups.empty() ? "" : std::to_string(backups.size());
        r.help = backups.empty()
                     ? "Choose a save above and Back up: a copy goes into "
                       "/data/xps360/save-backups/<date>/. Restore puts it back later."
                     : "This game's backups in /data/xps360/save-backups (also of saves "
                       "deleted since). Cross: restore one, or delete a backup.";
        if (!backups.empty()) {
          const std::string a = SmHex8(tid);
          const int g = game;
          r.act = [this, a, g, game_name](Row&) {
            Ui9OpenPage(kSaveBackupsPage, g, game_name, a);
          };
        }
        rows.push_back(std::move(r));
      }
      {
        Row r;
        r.kind = Row::kInfo;
        r.icon = icons::kUsbStick;
        r.label = "USB drive";
        r.value = drives.empty() ? "Not connected" : drives.front().name;
        r.dim = drives.empty();
        r.help = drives.empty()
                     ? "Plug in a USB drive (exFAT / FAT32) to copy saves to it, then "
                       "open this page again."
                     : TF("Copy to USB drive writes a save to {}/XPS360/save-backups/<date>/.",
                          drives.front().path);
        rows.push_back(std::move(r));
      }
      subtitle = list.empty() ? TF("Saved games   \xC2\xB7   {}", SmHex8(tid))
                 : n == 1     ? TF("Saved games   \xC2\xB7   1 save, {}",
                                   saves::SizeText(list.front().bytes))
                              : TF("Saved games   \xC2\xB7   {} saves, {}", n,
                                   saves::SizeText(list.front().bytes));
    } else {
      // ------------------------------------------------ backups
      uint32_t tid = 0;
      uint64_t xuid = 0;
      std::string only;
      {
        const size_t a = arg.find(':');
        tid = uint32_t(std::strtoul(arg.substr(0, a).c_str(), nullptr, 16));
        if (a != std::string::npos) {
          const size_t b = arg.find(':', a + 1);
          xuid = std::strtoull(arg.substr(a + 1, b - a - 1).c_str(), nullptr, 16);
          if (b != std::string::npos) only = arg.substr(b + 1);
        }
      }
      const auto list = saves::Backups(tid, xuid, only);
      const auto live = saves::List(tid);
      std::map<uint32_t, std::string> gpd_names;
      std::string last_stamp;
      for (const auto& b : list) {
        if (b.stamp != last_stamp) {
          header(TF("Backed up {}", saves::StampText(b.stamp)));
          last_stamp = b.stamp;
        }
        bool on_console = false;
        for (const auto& g : live) {
          for (const auto& s : g.saves) on_console |= s.xuid == b.xuid && s.name == b.name &&
                                                      s.title_id == b.title_id;
        }
        if (!tid && !gpd_names.count(b.title_id)) {
          gpd_names[b.title_id] = name_of(b.title_id, saves::TitleName(b.title_id));
        }
        Row r;
        r.kind = Row::kAction;
        r.tall = true;
        r.icon = icons::kHistory;
        r.label = b.Shown();
        r.sub = TF("{}{}{}", tid ? std::string() : gpd_names[b.title_id] + "   \xC2\xB7   ",
                   tag_of(b.xuid),
                   on_console ? "" : i18n::T("   \xC2\xB7   not on the console now"));
        r.value = saves::SizeText(b.bytes);
        r.help = TF("Backed up {} ({}). File: {}. {} Cross: restore it or delete this backup.",
                    saves::StampText(b.stamp), b.stamp, b.name,
                    i18n::T(on_console
                                ? "Restore replaces the save now on the console with this one."
                                : "The save is not on the console: Restore puts it back."));
        picture(r, saves::Thumbnail(b));
        const saves::Save copy = b;
        r.act = [this, copy, on_console](Row&) { BackupMenu(copy, on_console); };
        rows.push_back(std::move(r));
      }
      if (list.empty()) {
        header("Backups");
        info("No backups", "", "Backups are in /data/xps360/save-backups/<date>/.");
      }
      subtitle = TF("Save backups   \xC2\xB7   {}", list.size());
    }
    std::lock_guard<std::mutex> lock(page_mutex_);
    page_rows_.push_back({id, std::move(rows), subtitle});
    for (auto& pi : pics) page_icons_.push_back(std::move(pi));
  }).detach();
  return true;
}

// Runs |work| on a thread under a "please wait" pop-up, then says how it went.
void MetroHome::SaveWork(const std::string& title, const std::string& done_title,
                         std::function<bool(std::string*)> work) {
  if (g_save_busy.exchange(true)) {
    ShowMessage("Busy", "Another save is being copied. Try again in a moment.");
    return;
  }
  Popup p;
  p.title = title;
  p.text = "Please wait...";
  ShowPopup(std::move(p));
  std::thread([this, title, done_title, work] {
    std::string report;
    const bool ok = work(&report);
    g_save_busy = false;
    Ui9Post([this, title, done_title, ok, report] {
      if (popup_ && popup_->title == title && popup_->items.empty()) {
        popup_->closing = true;
        popup_->t0 = now_;
      }
      ShowMessage(ok ? done_title : "Not done", report);
      SavesRefresh();
    });
  }).detach();
}

void MetroHome::SaveMenu(const saves::Save& s, const std::vector<saves::Drive>& drives,
                         size_t backups, const std::string& game, const std::string& tag) {
  Popup p;
  p.title = s.Shown();
  p.text = TF("{}   \xC2\xB7   {}   \xC2\xB7   {}   \xC2\xB7   saved {}", game, tag,
              saves::SizeText(s.bytes), saves::DateText(s.mtime));
  // Copy to USB drive (greyed without one; a choice with several).
  p.items.push_back(
      {drives.empty() ? std::string("Copy to USB drive (none connected)")
                      : TF("Copy to {}", i18n::T(drives.front().name)),
       !drives.empty(), [this, s, drives] {
         if (drives.size() > 1) {
           Popup q;
           q.title = "Copy to which drive?";
           q.text = s.Shown();
           for (const auto& d : drives) {
             const std::string path = d.path;
             q.items.push_back({d.name + "  (" + d.path + ")", true, [this, s, path] {
                                  SaveWork("Copying", "Copied", [s, path](std::string* rep) {
                                    return saves::CopyTo(s, path, rep);
                                  });
                                }});
           }
           q.items.push_back({"Cancel", true, nullptr});
           ShowPopup(std::move(q));
           return;
         }
         const std::string path = drives.front().path;
         SaveWork("Copying", "Copied",
                  [s, path](std::string* rep) { return saves::CopyTo(s, path, rep); });
       }});
  p.items.push_back({"Back up", true, [this, s] {
                       SaveWork("Backing up", "Backed up",
                                [s](std::string* rep) { return saves::Backup(s, rep); });
                     }});
  p.items.push_back(
      {backups ? "Restore from a backup..." : std::string("Restore (no backup yet)"),
       backups > 0, [this, s, game] {
         Ui9OpenPage(kSaveBackupsPage, pages_.empty() ? -1 : pages_.back()->game, game,
                     SmHex8(s.title_id) + ":" + saves::XuidText(s.xuid) + ":" + s.name);
       }});
  p.items.push_back({"Delete...", true, [this, s] {
                       Popup q;
                       q.title = "Delete this save?";
                       q.text = TF("{} ({}) is deleted from the console. To keep a copy, "
                                   "choose Back up first.",
                                   s.Shown(), saves::SizeText(s.bytes));
                       q.items.push_back({"Delete", true, [this, s] {
                                            SaveWork("Deleting", "Deleted", [s](std::string* rep) {
                                              return saves::Delete(s, rep);
                                            });
                                          }});
                       q.items.push_back({"Cancel", true, nullptr});
                       ShowPopup(std::move(q));
                       popup_->focus = 1;
                     }});
  p.items.push_back({"Cancel", true, nullptr});
  ShowPopup(std::move(p));
}

void MetroHome::BackupMenu(const saves::Save& b, bool on_console) {
  Popup p;
  p.title = b.Shown();
  p.text = TF("Backed up {}   \xC2\xB7   {}", saves::StampText(b.stamp),
              saves::SizeText(b.bytes));
  p.items.push_back({"Restore...", true, [this, b, on_console] {
                       Popup q;
                       q.title = on_console ? "Replace the save?" : "Restore this save?";
                       q.text = on_console
                                    ? TF("The save {} now on the console is replaced by "
                                         "this backup of {}.",
                                         b.Shown(), saves::StampText(b.stamp))
                                    : TF("{} from {} goes back on the console.", b.Shown(),
                                         saves::StampText(b.stamp));
                       q.items.push_back({"Restore", true, [this, b] {
                                            SaveWork("Restoring", "Restored",
                                                     [b](std::string* rep) {
                                                       return saves::Restore(b, rep);
                                                     });
                                          }});
                       q.items.push_back({"Cancel", true, nullptr});
                       ShowPopup(std::move(q));
                       popup_->focus = 1;
                     }});
  p.items.push_back({"Delete backup...", true, [this, b] {
                       Popup q;
                       q.title = "Delete this backup?";
                       q.text = TF("The backup of {} from {} is deleted. The save on the "
                                   "console stays.",
                                   b.Shown(), saves::StampText(b.stamp));
                       q.items.push_back({"Delete backup", true, [this, b] {
                                            SaveWork("Deleting", "Deleted",
                                                     [b](std::string* rep) {
                                                       return saves::DeleteBackup(b, rep);
                                                     });
                                          }});
                       q.items.push_back({"Cancel", true, nullptr});
                       ShowPopup(std::move(q));
                       popup_->focus = 1;
                     }});
  p.items.push_back({"Cancel", true, nullptr});
  ShowPopup(std::move(p));
}
