// XPS360 ui8: Add Games - a file browser over the console's storage (/data,
// USB drives /mnt/usbN, extended storage /mnt/extN; the way XPSemu's Browser
// finds them). Pick a disc image, a game folder (default.xex), a folder of
// one game's discs or a game package (Games on Demand / Arcade: the package
// file + its .data folder): it is kept in launcher/library.txt and runs from
// where it is (nothing copied). Triangle scans a whole folder / drive. Part
// of metro_home.cc (MetroHome members; included at its end, inside its
// anonymous namespace). Data: xps360_library.cc (ui8).
//
// Look: the dashboard's list pages (grey rows, green focus, help column at
// the right) with a path breadcrumb; entering a folder slides the rows in
// from the right, going up from the left (240 ms, 18 ms row stagger).

namespace {
constexpr float kBrX = 153, kBrW = 700, kBrTop = 206, kBrBottom = 628;
constexpr float kBrRowH = 44, kBrPitch = 48;

bool BrDriveRoot(const std::string& dir) {
  std::string root;
  launcher::DriveName(dir, &root);
  return dir == root;
}

std::string BrFreeText(const std::string& path) {
  // XPS360 uifix1: the drive's real free space (statvfs said 16 GB for all).
  const int64_t free = freespace::FreeBytes(path);
  if (free < 0) return {};
  return TF("{} free", freespace::Text(free));
}

bool BrHasEntries(const std::string& dir) {
  bool any = false;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) {
      if (std::strcmp(e->d_name, ".") && std::strcmp(e->d_name, "..")) {
        any = true;
        break;
      }
    }
    closedir(d);
  }
  return any;
}

int BrIcon(int kind, launcher::PathKind pk) {
  switch (kind) {
    case 0: return icons::kHardDrive;  // internal
    case 1: return icons::kUsbStick;
    case 2: return icons::kStorage;    // extended storage
    case 3: return icons::kFolder;
    default:
      return pk == launcher::PathKind::kXexFolder   ? icons::kXboxController
             : pk == launcher::PathKind::kContainer ? icons::kBox
                                                     : icons::kRecord;
  }
}

std::string BrKindText(const launcher::PathInfo& i) {
  switch (i.kind) {
    case launcher::PathKind::kXexFolder: return "Game folder";
    case launcher::PathKind::kDiscFolder:
      return i.discs > 1 ? TF("{} discs", i.discs) : std::string("Disc folder");
    case launcher::PathKind::kIso:  // XPS360 zar
      return launcher::IsZar(i.exe) ? "Disc image (compressed)" : "Disc image";
    case launcher::PathKind::kContainer: return launcher::PackageKindText(i.content_type);
    default: return "";
  }
}
}  // namespace

void MetroHome::OpenBrowser() {
  auto page = std::make_unique<Page>();
  page->id = ++page_serial_;
  page->kind = PageKind::kBrowser;
  page->game = -1;
  page->t0 = now_;
  page->title = "Add Games";
  page->loading = false;
  pages_.push_back(std::move(page));
  br_open_.store(true);
  br_rows_.clear();
  br_error_.clear();
  br_dir_.clear();
  br_focus_ = 0;
  br_scroll_ = br_scroll_to_ = 0;
  Feedback(sound::Cue::kSelect);
  XELOGI("XPS360 ui8: Add Games (last folder '{}')", br_last_dir_);
  // Back where it was last time (the worker falls back to the drives when
  // that folder is gone).
  BrowserGo(br_last_dir_, br_last_select_, 0);
}

void MetroHome::BrowserGo(const std::string& dir, const std::string& select, int nav_dir) {
  const uint32_t serial = ++br_serial_;
  br_waiting_ = true;
  br_req_t0_ = now_;
  br_nav_dir_ = nav_dir;
  std::vector<std::string> keys;
  for (const Game& g : games_) keys.push_back(g.key);
  {
    std::lock_guard<std::mutex> lock(br_mutex_);
    for (const std::string& a : br_added_) keys.push_back(launcher::KeyForPath(a));
  }
  std::thread([this, serial, dir, select, keys, last = br_last_dir_] {
    __real_pthread_set_name_np(pthread_self(), "XPS360 Browse");
    const auto t0 = Clock::now();
    BrowserList L;
    L.serial = serial;
    L.dir = dir;
    L.select = select;
    if (!dir.empty() && !launcher::IsDir(dir)) {
      if (dir == last) {
        L.dir.clear();  // reopened: that folder is gone, show the drives
      } else {
        L.error = BrDriveRoot(dir) ? "This drive is not connected."
                                   : "This folder is not there any more.";
      }
    }
    auto in_lib = [&](const std::string& p) {
      const std::string k = launcher::KeyForPath(p);
      return std::find(keys.begin(), keys.end(), k) != keys.end();
    };
    if (L.dir.empty() && L.error.empty()) {
      BrowserRow r;
      r.kind = BrowserRow::kDrive;
      r.path = "/data";
      r.label = "Internal storage";
      r.value = BrFreeText("/data");
      L.rows.push_back(r);
      for (int i = 0; i < 8; ++i) {
        const std::string p = "/mnt/usb" + std::to_string(i);
        if (!BrHasEntries(p)) continue;
        BrowserRow u;
        u.kind = BrowserRow::kUsb;
        u.path = p;
        u.label = TF("USB drive {}", i + 1);
        u.value = BrFreeText(p);
        L.rows.push_back(u);
      }
      for (int i = 0; i < 2; ++i) {
        const std::string p = "/mnt/ext" + std::to_string(i);
        if (!BrHasEntries(p)) continue;
        BrowserRow x;
        x.kind = BrowserRow::kExt;
        x.path = p;
        x.label = TF("Extended storage {}", i + 1);
        x.value = BrFreeText(p);
        L.rows.push_back(x);
      }
    } else if (L.error.empty()) {
      DIR* d = opendir(L.dir.c_str());
      if (!d) {
        L.error = TF("This folder can't be read ({}).", std::strerror(errno));
      } else {
        std::vector<std::string> names;
        while (dirent* e = readdir(d)) {
          const std::string n = e->d_name;
          if (n == "." || n == ".." || n.empty() || n[0] == '.' || n[0] == '$' ||
              n == "System Volume Information") {
            continue;
          }
          names.push_back(n);
          if (names.size() >= 4000) break;
        }
        closedir(d);
        std::vector<BrowserRow> dirs, games;
        int packages = 0;
        for (const std::string& n : names) {
          const std::string full = L.dir + "/" + n;
          const bool is_dir = launcher::IsDir(full);
          if (is_dir && launcher::HasSuffixI(n, ".data") &&
              access(full.substr(0, full.size() - 5).c_str(), F_OK) == 0) {
            continue;  // a package's data, picked with its package
          }
          BrowserRow r;
          r.path = full;
          r.label = n;
          if (is_dir) {
            r.info = launcher::Classify(full);
            if (r.info.Game()) {
              r.kind = BrowserRow::kGame;
              if (r.info.kind == launcher::PathKind::kContainer && !r.info.name.empty()) {
                r.label = r.info.name;
              }
            } else {
              r.kind = BrowserRow::kFolder;
            }
          } else if (launcher::IsDiscImage(n)) {  // XPS360 zar: .iso or .zar
            r.info = launcher::Classify(full);
            if (!r.info.Game()) continue;  // an install disc goes with its game
            r.kind = BrowserRow::kGame;
          } else if (n.find('.') == std::string::npos && packages < 300) {
            ++packages;
            if (!launcher::ReadPackage(full, r.info)) continue;
            r.kind = BrowserRow::kGame;
            if (!r.info.name.empty()) r.label = r.info.name;
          } else {
            continue;
          }
          if (r.kind == BrowserRow::kGame) {
            r.in_library = in_lib(r.info.LibraryPath(full));
            r.value = r.in_library ? "In your games" : BrKindText(r.info);
            games.push_back(std::move(r));
          } else {
            dirs.push_back(std::move(r));
          }
        }
        auto by_name = [](const BrowserRow& a, const BrowserRow& b) {
          return strcasecmp(a.label.c_str(), b.label.c_str()) < 0;
        };
        std::sort(dirs.begin(), dirs.end(), by_name);
        std::sort(games.begin(), games.end(), by_name);
        L.rows = std::move(dirs);
        for (auto& g : games) L.rows.push_back(std::move(g));
      }
    }
    XELOGI("XPS360 ui8: browse '{}': {} rows{} ({} ms)", L.dir.empty() ? "(drives)" : L.dir,
           L.rows.size(), L.error.empty() ? "" : " - " + L.error,
           std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count());
    std::lock_guard<std::mutex> lock(br_mutex_);
    br_incoming_.push_back(std::move(L));
  }).detach();
}

void MetroHome::BrowserUp() {
  if (br_dir_.empty()) return;
  Feedback(sound::Cue::kBack);
  if (BrDriveRoot(br_dir_)) {
    BrowserGo("", br_dir_, -1);
    return;
  }
  const size_t slash = br_dir_.find_last_of('/');
  BrowserGo(slash == std::string::npos || slash == 0 ? std::string() : br_dir_.substr(0, slash),
            br_dir_, -1);
}

// Frame thread: a listing that arrived; games just added get their mark.
void MetroHome::BrowserTick() {
  std::vector<BrowserList> in;
  std::vector<std::string> added;
  {
    std::lock_guard<std::mutex> lock(br_mutex_);
    in.swap(br_incoming_);
    if (br_added_.size() != br_added_seen_) {
      added = br_added_;
      br_added_seen_ = br_added_.size();
    }
  }
  for (BrowserList& L : in) {
    if (L.serial != br_serial_) continue;  // an older request
    br_waiting_ = false;
    br_dir_ = L.dir;
    br_rows_ = std::move(L.rows);
    br_error_ = L.error;
    br_focus_ = 0;
    for (size_t i = 0; i < br_rows_.size(); ++i) {
      if (!L.select.empty() && br_rows_[i].path == L.select) br_focus_ = int(i);
    }
    br_nav_t0_ = now_;
    // Placed, not scrolled to: the focus a third of the way down.
    const float view = kBrBottom - kBrTop;
    const float most = std::max(0.0f, br_rows_.size() * kBrPitch - 4 - view);
    br_scroll_to_ = std::clamp(br_focus_ * kBrPitch - view / 3, 0.0f, most);
    br_scroll_ = br_scroll_to_;
    if (L.error.empty()) {
      br_last_dir_ = br_dir_;
      br_last_select_ = L.select;
    }
    if (added.empty()) {
      std::lock_guard<std::mutex> lock(br_mutex_);
      added = br_added_;
    }
  }
  for (BrowserRow& r : br_rows_) {
    if (r.kind != BrowserRow::kGame || r.in_library) continue;
    const std::string lib = r.info.LibraryPath(r.path);
    if (std::find(added.begin(), added.end(), lib) != added.end()) {
      r.in_library = true;
      r.value = "In your games";
    }
  }
}

void MetroHome::BrowserPick(const BrowserRow& row) {
  if (row.in_library) {
    ShowMessage("Already in your games",
                TF("{} is in your games already. Find it in the game library.", row.label));
    return;
  }
  Feedback(sound::Cue::kSelect);
  if (br_focus_ >= 0 && br_focus_ < int(br_rows_.size())) {
    br_rows_[br_focus_].in_library = true;
    br_rows_[br_focus_].value = "In your games";
  }
  std::thread([this, row] {
    bool already = false;
    std::string why;
    const bool ok = launcher::AddToLibrary(row.path, row.info, &already, &why);
    if (ok) {
      std::lock_guard<std::mutex> lock(br_mutex_);
      br_added_.push_back(row.info.LibraryPath(row.path));
    }
    std::string drive_root;
    const std::string drive = launcher::DriveName(row.path, &drive_root);
    std::lock_guard<std::mutex> lock(page_mutex_);
    if (!ok) {
      page_messages_.push_back({"Not added", why});
    } else if (already) {
      page_messages_.push_back(
          {"Already in your games", TF("{} is in your games already.", row.label)});
    } else {
      page_messages_.push_back(
          {"Added to your games",
           drive_root == "/data"
               ? TF("{} is in your game library now. It runs from {} - nothing was copied.",
                    row.label, i18n::T(drive))
               : TF("{} is in your game library now. It runs from {} - nothing was copied. "
                    "Keep that drive connected to play it.",
                    row.label, i18n::T(drive))});
    }
  }).detach();
}

void MetroHome::BrowserScan(const std::string& dir) {
  if (dir == launcher::kRoot || dir.rfind(std::string(launcher::kRoot) + "/", 0) == 0) {
    ShowMessage("Already in your games",
                "Games in /data/xps360/games are always in your library.");
    return;
  }
  const bool drive = BrDriveRoot(dir);
  std::string root;
  const std::string where =
      drive ? launcher::DriveName(dir, &root) : dir.substr(dir.find_last_of('/') + 1);
  Popup p;
  p.title = drive ? "Scan this drive?" : "Scan this folder?";
  p.text = TF("Every game in {} and the folders inside it is added to your games. Nothing "
              "is copied or moved.",
              i18n::T(where));
  p.items.push_back({"Scan", true, [this, dir] {
                       br_stop_.store(false);
                       br_found_.store(0);
                       br_scan_dir_ = dir;
                       br_scanning_.store(true);
                       XELOGI("XPS360 ui8: scan {}", dir);
                       std::thread([this, dir] {
                         __real_pthread_set_name_np(pthread_self(), "XPS360 Scan");
                         const auto t0 = Clock::now();
                         const auto found = launcher::FindGames(dir, &br_found_, &br_stop_);
                         int added = 0, had = 0, failed = 0;
                         std::vector<std::string> names, paths;
                         for (const auto& f : found) {
                           bool already = false;
                           std::string why;
                           if (!launcher::AddToLibrary(f.path, f.info, &already, &why)) {
                             ++failed;
                             continue;
                           }
                           paths.push_back(f.info.LibraryPath(f.path));
                           if (already) {
                             ++had;
                           } else {
                             ++added;
                             names.push_back(f.info.name.empty() ? f.path : f.info.name);
                           }
                         }
                         const bool stopped = br_stop_.load();
                         XELOGI("XPS360 ui8: scan {}: {} found, {} added, {} already, {} "
                                "failed{} ({} ms)",
                                dir, found.size(), added, had, failed,
                                stopped ? ", stopped" : "",
                                std::chrono::duration_cast<std::chrono::milliseconds>(
                                    Clock::now() - t0)
                                    .count());
                         std::string text;
                         if (found.empty()) {
                           text = "No games found here: disc images (.iso, .zar), folders with "
                                  "default.xex or Games on Demand packages.";
                         } else {
                           // XPS360 lang: whole sentences as patterns.
                           text = added == 1 ? TF("1 game added") : TF("{} games added", added);
                           if (had) text = TF("{}, {} already in your games", text, had);
                           text += ".";
                           for (size_t i = 0; i < names.size() && i < 4; ++i) {
                             text += (i ? ", " : " ") + names[i];
                           }
                           if (names.size() > 4) {
                             text += TF(" and {} more.", names.size() - 4);
                           } else if (!names.empty()) {
                             text += ".";
                           }
                         }
                         {
                           std::lock_guard<std::mutex> lock(br_mutex_);
                           for (auto& p : paths) br_added_.push_back(p);
                         }
                         {
                           std::lock_guard<std::mutex> lock(page_mutex_);
                           page_messages_.push_back(
                               {stopped ? "Scan stopped" : "Scan finished", text});
                         }
                         br_scanning_.store(false);
                       }).detach();
                     }});
  p.items.push_back({"Cancel", true, nullptr});
  ShowPopup(std::move(p));
}

void MetroHome::BrowserInput(uint16_t buttons, uint16_t pressed, int lx, int ly,
                             float dt, bool go_pressed) {
  using namespace xe::hid;
  Page& p = *pages_.back();
  if (p.closing) return;
  if (br_scanning_.load()) {
    if ((pressed & X_INPUT_GAMEPAD_B) && !br_stop_.load()) {
      br_stop_.store(true);
      Feedback(sound::Cue::kBack);
    }
    return;
  }
  if (pressed & X_INPUT_GAMEPAD_B) {
    if (br_dir_.empty() && br_error_.empty()) {
      ClosePage();
    } else if (br_dir_.empty()) {
      BrowserGo("", "", -1);
    } else {
      BrowserUp();
    }
    return;
  }
  const int n = int(br_rows_.size());
  auto step = [&](int dir) {
    const int next = std::clamp(br_focus_ + dir, 0, std::max(0, n - 1));
    if (next != br_focus_) {
      br_focus_ = next;
      Feedback(sound::Cue::kMove);
    }
  };
  // Up / down with repeat (380 ms, then every 90 ms), as the list pages.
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
  // L2 / R2: a page (8 rows) up / down.
  if (trig_l_ && !page_lt_) step(-8);
  if (trig_r_ && !page_rt_) step(8);
  page_lt_ = trig_l_;
  page_rt_ = trig_r_;
  if (br_waiting_ || n == 0) return;
  const BrowserRow& r = br_rows_[std::clamp(br_focus_, 0, n - 1)];
  if (go_pressed) {
    if (r.kind == BrowserRow::kGame) {
      BrowserPick(r);
    } else {
      Feedback(sound::Cue::kSelect);
      BrowserGo(r.path, "", 1);
    }
    return;
  }
  if (pressed & X_INPUT_GAMEPAD_Y) {
    if (!br_dir_.empty()) {
      BrowserScan(br_dir_);
    } else if (r.kind == BrowserRow::kUsb || r.kind == BrowserRow::kExt) {
      BrowserScan(r.path);
    } else {
      ShowMessage("Scan a folder",
                  "Open a folder in Internal storage and press Triangle there to add "
                  "every game inside it.");
    }
  }
}

void MetroHome::DrawBrowser(Canvas& cv, Page& p, float e) {  // NOLINT
  BrowserTick();
  // XPS360 bg: the wallpaper dimmed + the profile corner = the backdrop
  // system (DrawOverlays).
  cv.SetOpacity(e);
  const float dy = 30.0f * (1.0f - e);
  const float ne = anim::ExpoOut(anim::Progress(now_, br_nav_t0_, 0, 0.24));
  cv.Text(Font::kLight, 36, 153, 152 + dy, Color::Hex(0xFFFFFF), p.title, 0, 700);

  // The path breadcrumb: drive > folder > folder, the current one white.
  {
    std::vector<std::string> segs;
    if (br_dir_.empty()) {
      segs.push_back("Your drives");
    } else {
      std::string root;
      segs.push_back(launcher::DriveName(br_dir_, &root));
      std::string rest = br_dir_.size() > root.size() ? br_dir_.substr(root.size()) : "";
      size_t at = 0;
      while (at < rest.size()) {
        size_t s = rest.find('/', at);
        if (s == std::string::npos) s = rest.size();
        if (s > at) segs.push_back(rest.substr(at, s - at));
        at = s + 1;
      }
    }
    constexpr float kSize = 18, kGap = 26, kMax = 900;
    std::vector<float> w(segs.size());
    for (size_t i = 0; i < segs.size(); ++i) {
      w[i] = std::min(Canvas::Measure(Font::kSemilight, kSize, segs[i]), 320.0f);
    }
    // Keep the drive and as many of the last folders as fit; "..." between.
    size_t first = 1;
    float total = 0;
    for (size_t i = 0; i < segs.size(); ++i) total += w[i] + (i ? kGap : 0);
    const float dots = Canvas::Measure(Font::kSemilight, kSize, "...") + kGap;
    while (total > kMax && first + 1 < segs.size()) {
      total -= w[first] + kGap;
      if (first == 1) total += dots;
      ++first;
    }
    float x = 155;
    const float y = 182 + dy;
    const Color dim = Color::Hex(0xD0D0D0, 0.72f), cur = Color::Hex(0xFFFFFF);
    auto chevron = [&](float cx) {
      cv.Line(cx - 3, y - 11, cx + 2, y - 6, 1.5f, dim);
      cv.Line(cx + 2, y - 6, cx - 3, y - 1, 1.5f, dim);
    };
    for (size_t i = 0; i < segs.size(); ++i) {
      if (i >= 1 && i < first) {
        if (i == 1) {
          chevron(x + kGap / 2 - 2);
          x += kGap;
          x += cv.Text(Font::kSemilight, kSize, x, y, dim, "...");
        }
        continue;
      }
      if (i) {
        chevron(x + kGap / 2 - 2);
        x += kGap;
      }
      const bool last = i + 1 == segs.size();
      x += cv.Text(Font::kSemilight, kSize, x, y, last ? cur : dim, segs[i], 0, 320);
    }
    if (br_waiting_ && now_ - br_req_t0_ > 0.25) {
      const float a = 0.5f + 0.5f * float(std::sin(now_ * 6.0));
      cv.Text(Font::kSemilight, 16, x + 18, y, Color::Hex(0xFFFFFF, 0.45f + 0.4f * a),
              "Reading...");
    }
  }

  const float view = kBrBottom - kBrTop;
  const int n = int(br_rows_.size());
  if (n == 0) {
    if (!br_waiting_ || now_ - br_req_t0_ > 0.25) {
      cv.SetOpacity(e * ne);
      cv.Text(Font::kSemilight, 20, kBrX, kBrTop + 30 + dy, Color::Hex(0xFFFFFF, 0.8f),
              !br_error_.empty() ? br_error_
              : br_dir_.empty()  ? "No drives found."
                                 : "No folders or games here.",
              0, kBrW);
      if (!br_error_.empty()) {
        cv.Text(Font::kSemilight, 17, kBrX, kBrTop + 60 + dy, Color::Hex(0xFFFFFF, 0.6f),
                "Circle goes back.", 0, kBrW);
      }
    }
    cv.SetOpacity(1.0f);
    return;
  }
  br_focus_ = std::clamp(br_focus_, 0, n - 1);
  // Scroll that keeps the focused row in view (as the list pages).
  {
    float want = br_scroll_to_;
    const float fy = br_focus_ * kBrPitch;
    if (fy < want) want = fy;
    if (fy + kBrRowH > want + view) want = fy + kBrRowH - view;
    br_scroll_to_ = std::max(0.0f, want);
    const float k = 1.0f - std::exp(-float(std::max(0.0, now_ - br_last_draw_)) * 16.0f);
    br_scroll_ += (br_scroll_to_ - br_scroll_) * (br_last_draw_ > 0 ? k : 1.0f);
    if (std::fabs(br_scroll_ - br_scroll_to_) < 0.3f) br_scroll_ = br_scroll_to_;
    br_last_draw_ = now_;
  }
  const bool scanning = br_scanning_.load();
  const int first = std::max(0, int(br_scroll_ / kBrPitch) - 1);
  for (int i = first; i < n; ++i) {
    const BrowserRow& r = br_rows_[i];
    const float ry = kBrTop + i * kBrPitch - br_scroll_ + dy;
    if (ry > kBrBottom) break;
    const float over = std::max(kBrTop - ry, ry + kBrRowH - kBrBottom);
    if (over >= 8.0f) continue;
    const float vis = over > 0.0f ? 1.0f - over / 8.0f : 1.0f;
    // Folder change: the rows slide in, one after another.
    const int shown = i - first;
    const float ri = anim::ExpoOut(
        anim::Progress(now_, br_nav_t0_ + 0.018 * std::min(shown, 10), 0, 0.24));
    const float rx = kBrX + float(br_nav_dir_) * 56.0f * (1.0f - ri);
    cv.SetOpacity(e * vis * (br_nav_dir_ ? ri : ne) * (scanning ? 0.45f : 1.0f));
    const bool f = i == br_focus_;
    if (f) {
      cv.Shadow(rx + 3, ry + 5, kBrW, kBrRowH, 0, 6, Color::Hex(0x000000, 0.45f));
      cv.Rect(rx, ry, kBrW, kBrRowH, theme_.tile);
    } else {
      cv.Rect(rx, ry, kBrW, kBrRowH, Color::Hex(0x505052, 0.78f));
    }
    const bool dim = r.in_library && !f;
    const Color ink = Color::Hex(0xFFFFFF, dim ? 0.6f : 1.0f);
    const float s = 32, ix = rx + 8, iy = ry + (kBrRowH - s) / 2;
    cv.Rect(ix, iy, s, s, Color::Hex(0x2A2A2C), 2);
    cv.Icon(BrIcon(int(r.kind), r.info.kind), ix + s / 2, iy + s / 2, s * 0.62f,
            r.kind == BrowserRow::kGame && !f ? Color::Hex(r.in_library ? 0x8FBF8F : 0xB8F07A)
                                              : Color::Hex(0xFFFFFF));
    float right = rx + kBrW - 16;
    if (r.kind == BrowserRow::kFolder) {
      const float cy = ry + kBrRowH / 2, cx = right - 4;
      cv.Line(cx - 6, cy - 6, cx, cy, 1.8f, ink);
      cv.Line(cx, cy, cx - 6, cy + 6, 1.8f, ink);
      right -= 24;
    } else if (!r.value.empty()) {
      right -= cv.Text(Font::kSemilight, 17, right, ry + kBrRowH / 2 + 6,
                       Color::Hex(0xFFFFFF, f ? 1.0f : (dim ? 0.55f : 0.8f)), r.value, 1.0f,
                       240) +
               14;
    }
    const float tx = ix + s + 12;
    cv.Text(Font::kSemilight, 19, tx, ry + kBrRowH / 2 + 7, ink, r.label, 0, right - tx);
  }
  // Scroll marks: more above / below.
  cv.SetOpacity(e);
  {
    const Color ac = Color::Hex(0xFFFFFF, 0.7f);
    const float ax = kBrX + kBrW + 16;
    if (br_scroll_ > 1) {
      cv.Line(ax - 6, kBrTop + 10, ax, kBrTop + 4, 1.6f, ac);
      cv.Line(ax, kBrTop + 4, ax + 6, kBrTop + 10, 1.6f, ac);
    }
    if (n * kBrPitch - 4 - br_scroll_ > view + 1) {
      cv.Line(ax - 6, kBrBottom - 10, ax, kBrBottom - 4, 1.6f, ac);
      cv.Line(ax, kBrBottom - 4, ax + 6, kBrBottom - 10, 1.6f, ac);
    }
  }
  // The help column at the right: what the focused row is, where, and what
  // Cross / Triangle do there; a scan's progress while it runs.
  constexpr float hx = 893, hw = 300;
  float hy = kBrTop + 4 + dy;
  if (scanning) {
    const float a = 0.5f + 0.5f * float(std::sin(now_ * 5.0));
    cv.Icon(icons::kSearch, hx + 24, hy + 24, 44, Color::Hex(0xFFFFFF, 0.6f + 0.4f * a));
    cv.Text(Font::kSemibold, 20, hx + 60, hy + 32, Color::Hex(0xFFFFFF), "Scanning", 0, hw - 60);
    hy += 70;
    hy += 25.0f * cv.TextWrapped(Font::kSemilight, 16, hx, hy, 23, hw, 4,
                                 Color::Hex(0xE8E8E8, 0.85f), br_scan_dir_);
    hy += 14;
    const int found = br_found_.load();
    cv.Text(Font::kSemilight, 19, hx, hy, Color::Hex(0xFFFFFF),
            found == 1 ? TF("1 game found") : TF("{} games found", found));
    // A busy bar (no total is known ahead).
    hy += 18;
    cv.Rect(hx, hy, hw, 4, Color::Hex(0xFFFFFF, 0.18f), 2);
    const float t = float(std::fmod(now_ * 0.7, 1.0));
    const float bx = hx + (hw - 80) * (0.5f - 0.5f * std::cos(t * 6.2831853f));
    cv.Rect(bx, hy, 80, 4, theme_.tile, 2);
    cv.SetOpacity(1.0f);
    return;
  }
  const BrowserRow& r = br_rows_[br_focus_];
  cv.SetOpacity(e * ne);
  {
    cv.Rect(hx, hy, 56, 56, Color::Hex(0x2A2A2C, 0.9f), 3);
    cv.Icon(BrIcon(int(r.kind), r.info.kind), hx + 28, hy + 28, 36,
            r.kind == BrowserRow::kGame ? Color::Hex(0xB8F07A) : Color::Hex(0xFFFFFF));
    const std::string kind = r.kind == BrowserRow::kDrive    ? "Console storage"
                             : r.kind == BrowserRow::kUsb    ? "USB drive"
                             : r.kind == BrowserRow::kExt    ? "Extended storage"
                             : r.kind == BrowserRow::kFolder ? "Folder"
                                                             : BrKindText(r.info);
    cv.Text(Font::kSemibold, 15, hx + 70, hy + 22, Color::Hex(0xBFE6BF), kind, 0, hw - 70);
    if (r.info.title_id) {
      cv.Text(Font::kSemilight, 15, hx + 70, hy + 44, Color::Hex(0xFFFFFF, 0.7f),
              TF("Title ID {:08X}", r.info.title_id), 0, hw - 70);
    } else if (!r.value.empty() && r.kind != BrowserRow::kGame) {
      cv.Text(Font::kSemilight, 15, hx + 70, hy + 44, Color::Hex(0xFFFFFF, 0.7f), r.value, 0,
              hw - 70);
    }
    hy += 84;
    hy += 26.0f * cv.TextWrapped(Font::kSemibold, 19, hx, hy, 26, hw, 3, Color::Hex(0xFFFFFF),
                                 r.label);
    hy += 4;
    hy += 22.0f * cv.TextWrapped(Font::kSemilight, 14, hx, hy, 22, hw, 4,
                                 Color::Hex(0xFFFFFF, 0.55f), r.path);
    hy += 16;
    std::string what;
    if (r.kind == BrowserRow::kGame) {
      // XPS360 lang: each case one whole line (looked up when drawn).
      const bool pkg = r.info.kind == launcher::PathKind::kContainer;
      what = r.in_library ? (pkg ? "Already in your games. Its .data folder stays beside it."
                                 : "Already in your games.")
             : pkg ? "Cross adds it to your games. It runs from here - nothing is copied. "
                     "Its .data folder stays beside it."
                   : "Cross adds it to your games. It runs from here - nothing is copied.";
    } else if (r.kind == BrowserRow::kFolder) {
      what = "Cross opens this folder. Triangle adds every game in the folder you are in.";
    } else {
      what = r.kind != BrowserRow::kDrive
                 ? "Cross opens it. Triangle adds every game on this drive."
                 : "Cross opens it.";
    }
    cv.TextWrapped(Font::kSemilight, 17, hx, hy, 25, hw, 6, Color::Hex(0xE8E8E8, 0.92f), what);
  }
  cv.SetOpacity(1.0f);
}

// Game Options > Remove from library: the game leaves the list, its files
// stay (added games: their library.txt line; games/ ones: hidden.txt).
void MetroHome::RemoveFromLibraryMenu(int game) {
  if (game < 0 || game >= int(games_.size())) return;
  const Game g = games_[game];
  const std::string title = Title(game);
  Popup p;
  p.title = "Remove from library?";
  p.text = g.external
               ? TF("{} leaves your games. Its files stay where they are ({}); Add Games "
                    "brings it back.",
                    title, g.key)
               : TF("{} leaves your games. Its files stay where they are; Add Games brings "
                    "it back.",
                    title);
  p.items.push_back({"Remove", true, [this, g, title] {
                       // The game's pages and details close; the list follows
                       // at the next scan (3 s).
                       for (auto& pg : pages_) {
                         if (pg->game >= 0 && !pg->closing) {
                           pg->closing = true;
                           pg->t0 = now_;
                         }
                       }
                       if (details_ >= 0) {
                         details_closing_ = true;
                         details_t0_ = now_;
                       }
                       pins_.erase(std::remove(pins_.begin(), pins_.end(), g.key), pins_.end());
                       std::thread([this, g, title, pins = pins_] {
                         options::SavePins(pins);
                         std::string why;
                         const bool ok = launcher::RemoveFromLibrary(g.key, &why);
                         std::lock_guard<std::mutex> lock(page_mutex_);
                         page_messages_.push_back(
                             ok ? PageMessage{"Removed",
                                              TF("{} is no longer in your games. Its files "
                                                 "were not touched.",
                                                 title)}
                                : PageMessage{"Not removed", why});
                       }).detach();
                     }});
  p.items.push_back({"Cancel", true, nullptr});
  ShowPopup(std::move(p));
  popup_->focus = 1;
}
