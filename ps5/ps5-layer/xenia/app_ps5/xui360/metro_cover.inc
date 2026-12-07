// XPS360 cov (GitHub issue #19): Game Options > Storage and caches > Cover
// art (the page's last part) - the user's own
// cover and background for a game, picked from a USB drive or
// /data/xps360/covers (any file name, JPG or PNG; no internet needed), and
// Reset (back to the downloaded ones). The picture is copied to
// /data/xps360/launcher/covers/<TID>.jpg|png (<TID>-background for the
// background), the folder art.cc always reads first. Part of metro_home.cc
// (MetroHome members; included at its end, inside its anonymous namespace).
// Data: xui360/art.h (SetOwn / ClearOwn / SourceOf).

namespace {
// The picker page (outside the PageKind list, as ui9's 100 / 101, lang's
// 102, gocat's 103, sm's 104-106); its arg: "0" cover, "1" background.
constexpr int kCoverPickPage = 107;
constexpr const char* kCoverDropDir = "/data/xps360/covers";

bool CovIsPicture(const std::string& name) {
  if (name.empty() || name[0] == '.') return false;  // "._x.jpg" (macOS) too
  const size_t dot = name.find_last_of('.');
  if (dot == std::string::npos) return false;
  std::string ext = name.substr(dot + 1);
  for (char& c : ext) c = char(std::tolower(uint8_t(c)));
  return ext == "jpg" || ext == "jpeg" || ext == "png";
}

struct CovFile {
  std::string path, name;
  uint64_t bytes = 0;
};

// The pictures in the drop folder, each USB drive / extended storage's top
// folder and its covers (or xps360/covers) folder.
std::vector<CovFile> CovFindPictures() {
  std::vector<std::string> dirs = {kCoverDropDir};
  for (int i = 0; i < 8; ++i) {
    for (const char* kind : {"/mnt/usb", "/mnt/ext"}) {
      const std::string root = kind + std::to_string(i);
      dirs.push_back(root);
      dirs.push_back(root + "/covers");
      dirs.push_back(root + "/xps360/covers");
    }
  }
  std::vector<CovFile> out;
  for (const std::string& dir : dirs) {
    DIR* d = opendir(dir.c_str());
    if (!d) continue;
    std::vector<CovFile> here;
    while (dirent* e = readdir(d)) {
      const std::string name = e->d_name;
      if (!CovIsPicture(name)) continue;
      const std::string path = dir + "/" + name;
      struct stat st {};
      if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) continue;
      here.push_back({path, name, uint64_t(st.st_size)});
    }
    closedir(d);
    std::sort(here.begin(), here.end(), [](const CovFile& a, const CovFile& b) {
      return a.name < b.name;
    });
    for (auto& f : here) {
      if (out.size() < 300) out.push_back(std::move(f));
    }
  }
  return out;
}

// A square thumbnail (the middle of the picture, 96 x 96) for a row.
bool CovThumb(const std::string& data, Image* img, int* w_out, int* h_out) {
  int w = 0, h = 0, n = 0;
  uint8_t* px = stbi_load_from_memory(reinterpret_cast<const uint8_t*>(data.data()),
                                      int(data.size()), &w, &h, &n, 4);
  if (!px) return false;
  *w_out = w;
  *h_out = h;
  constexpr int kT = 96;
  const int side = std::min(w, h);
  const int x0 = (w - side) / 2, y0 = (h - side) / 2;
  img->w = kT;
  img->h = kT;
  img->rgba.resize(size_t(kT) * kT * 4);
  for (int y = 0; y < kT; ++y) {
    for (int x = 0; x < kT; ++x) {
      // A box filter over the source pixels this one covers.
      const int sx0 = x0 + x * side / kT, sx1 = std::max(sx0 + 1, x0 + (x + 1) * side / kT);
      const int sy0 = y0 + y * side / kT, sy1 = std::max(sy0 + 1, y0 + (y + 1) * side / kT);
      const int step = std::max(1, (sx1 - sx0) / 4);  // at most ~4x4 samples
      uint32_t acc[4] = {}, cnt = 0;
      for (int sy = sy0; sy < sy1; sy += step) {
        for (int sx = sx0; sx < sx1; sx += step) {
          const uint8_t* s = px + (size_t(sy) * w + sx) * 4;
          for (int c = 0; c < 4; ++c) acc[c] += s[c];
          ++cnt;
        }
      }
      uint8_t* d = img->rgba.data() + (size_t(y) * kT + x) * 4;
      for (int c = 0; c < 4; ++c) d[c] = uint8_t(acc[c] / std::max(1u, cnt));
    }
  }
  stbi_image_free(px);
  return true;
}

std::string CovSourceText(art::Source s) {
  return s == art::Source::kOwn          ? "Your own"
         : s == art::Source::kDownloaded ? "Downloaded"
                                         : "None";
}
}  // namespace

// Game Options > Storage and caches > Cover art (a worker thread builds it).
void MetroHome::CoverRows(std::vector<Row>& rows, const Game& g, int gi) {
  auto header = [&](const std::string& text) {
    Row r;
    r.kind = Row::kHeader;
    r.label = text;
    rows.push_back(std::move(r));
  };
  header("Cover art");
  if (!g.title_id) {
    Row r;
    r.kind = Row::kInfo;
    r.label = "Cover art";
    r.value = "Not known yet";
    r.help = "This game's title id is not known yet: open it once from the "
             "library, then come back.";
    rows.push_back(std::move(r));
    return;
  }
  const uint32_t tid = g.title_id;
  const art::Source box = art::SourceOf(tid, art::Kind::kBoxart);
  const art::Source bg = art::SourceOf(tid, art::Kind::kBackground);
  for (int k = 0; k < 2; ++k) {
    Row r;
    r.kind = Row::kAction;
    r.label = k == 0 ? "Cover" : "Background";
    r.icon = icons::kGrid;
    r.value = CovSourceText(k == 0 ? box : bg);
    r.help = k == 0
                 ? "Pick a picture for this game's cover: a JPG or PNG on a USB "
                   "drive (its top folder or a covers folder) or in "
                   "/data/xps360/covers on the console. Any file name. No "
                   "internet needed."
                 : "Pick a picture for the background behind this game (best "
                   "1280 x 720 or bigger): a JPG or PNG on a USB drive (its top "
                   "folder or a covers folder) or in /data/xps360/covers on the "
                   "console. Any file name.";
    const std::string title = k == 0 ? "Pick a cover" : "Pick a background";
    r.act = [this, gi, title, k](Row&) {
      Ui9OpenPage(kCoverPickPage, gi, i18n::T(title), std::to_string(k));
    };
    rows.push_back(std::move(r));
  }
  {
    Row r;
    r.kind = Row::kAction;
    r.label = "Reset";
    r.icon = icons::kArrowSync;
    const bool own = box == art::Source::kOwn || bg == art::Source::kOwn;
    r.dim = !own;
    r.help = "Removes your own cover and background for this game. The "
             "downloaded ones come back (with internet).";
    r.act = [this, tid, own](Row&) {
      if (!own) {
        ShowMessage("Nothing to reset", "This game has no pictures of its own.");
        return;
      }
      Popup p;
      p.title = "Reset cover art?";
      p.text = "Your own cover and background for this game are removed. The "
               "picture files you picked them from stay.";
      p.items.push_back({"Reset", true, [this, tid] {
                           std::thread([this, tid] {
                             art::ClearOwn(tid);
                             Ui9Post([this, tid] { CoverChanged(tid); });
                           }).detach();
                         }});
      p.items.push_back({"Cancel", true, nullptr});
      ShowPopup(std::move(p));
      popup_->focus = 1;
    };
    rows.push_back(std::move(r));
  }
  {
    Row r;
    r.kind = Row::kInfo;
    r.label = "Title ID";
    r.value = fmt::format("{:08X}", tid);
    r.help = TF("Or copy the pictures yourself: /data/xps360/launcher/covers/{0}.jpg "
                "for the cover and {0}-background.jpg for the background (PNG works "
                "too).",
                fmt::format("{:08X}", tid));
    rows.push_back(std::move(r));
  }
}

bool MetroHome::CoverBuildPage(uint32_t id, PageKind kind, int game) {
  if (int(kind) != kCoverPickPage) return false;
  std::string arg;
  {
    std::lock_guard<std::mutex> lock(page_mutex_);
    auto it = ui9_page_arg_.find(id);
    if (it == ui9_page_arg_.end()) {
      ui9_page_arg_[id] = ui9_next_arg_;
      it = ui9_page_arg_.find(id);
    }
    arg = it->second;
  }
  const art::Kind which = arg == "1" ? art::Kind::kBackground : art::Kind::kBoxart;
  const uint32_t tid = game >= 0 && game < int(games_.size()) ? games_[game].title_id : 0;
  std::thread([this, id, which, tid] {
    mkdir("/data/xps360", 0777);
    mkdir(kCoverDropDir, 0777);  // so it shows over FTP
    std::vector<Row> rows;
    std::vector<PendingIcon> pics;
    const auto files = CovFindPictures();
    std::string last_dir;
    for (const CovFile& f : files) {
      const std::string dir = f.path.substr(0, f.path.find_last_of('/'));
      if (dir != last_dir) {
        last_dir = dir;
        std::string root;
        const std::string drive = launcher::DriveName(dir, &root);
        Row h;
        h.kind = Row::kHeader;
        h.label = dir == root ? drive : TF("{}  \xC2\xB7  {}", drive, dir.substr(root.size()));
        rows.push_back(std::move(h));
      }
      Row r;
      r.kind = Row::kAction;
      r.label = f.name;
      r.tall = true;
      r.icon = icons::kGrid;
      r.help = f.path;
      r.tag = uint32_t(rows.size()) + 1;
      bool fits = true;
      if (f.bytes <= (64u << 20)) {
        const std::string data = launcher::ReadSmallFile(f.path);
        PendingIcon pi;
        int w = 0, h = 0;
        if (CovThumb(data, &pi.img, &w, &h)) {
          fits = w <= 4096 && h <= 4096;
          r.sub = fits ? fmt::format("{} x {}", w, h)
                       : TF("{} x {}: too big (4096 x 4096 at most)", w, h);
          pi.page = id;
          pi.tag = r.tag;
          pics.push_back(std::move(pi));
          r.pic = true;
        } else {
          fits = false;
          r.sub = "Not a picture this app can read";
        }
      } else {
        fits = false;
        r.sub = "The picture is too big (4096 x 4096 at most).";
      }
      r.dim = !fits;
      r.value = options::SizeText(f.bytes);
      const std::string path = f.path;
      r.act = [this, tid, which, path, fits](Row&) {
        if (!fits) {
          ShowMessage("Can't use this picture",
                      "Use a JPG or PNG picture of 4096 x 4096 or smaller.");
          return;
        }
        std::thread([this, tid, which, path] {
          std::string error;
          const bool ok = art::SetOwn(tid, which, path, &error);
          Ui9Post([this, tid, ok, error] {
            if (!ok) {
              ShowMessage("Not set", error);
              return;
            }
            // Back to Storage and caches, which shows "Your own" now.
            if (!pages_.empty() && int(pages_.back()->kind) == kCoverPickPage) ClosePage();
            CoverChanged(tid);
          });
        }).detach();
      };
      rows.push_back(std::move(r));
    }
    if (rows.empty()) {
      Row r;
      r.kind = Row::kInfo;
      r.label = "No pictures found";
      r.help = "Copy a JPG or PNG picture to a USB drive (its top folder or a "
               "covers folder), or to /data/xps360/covers on the console over "
               "FTP, then open this again.";
      rows.push_back(std::move(r));
    }
    std::lock_guard<std::mutex> lock(page_mutex_);
    page_rows_.push_back({id, std::move(rows),
                          files.empty() ? std::string()
                                        : (files.size() == 1
                                               ? i18n::T(std::string("1 picture"))
                                               : TF("{} pictures", files.size()))});
    for (auto& pi : pics) page_icons_.push_back(std::move(pi));
  }).detach();
  return true;
}

// Frame thread: a game's own pictures changed - its textures go (the new
// ones are decoded when the screens ask), Game Options pages show it.
void MetroHome::CoverChanged(uint32_t tid) {
  for (auto it = art_tex_.begin(); it != art_tex_.end();) {
    if (it->first.first == tid) {
      renderer_->DestroyTexture(it->second.id);
      art_bytes_ -= it->second.bytes;
      it = art_tex_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto& p : pages_) {
    if (p->closing) continue;
    if (p->kind == PageKind::kGameOptions || int(p->kind) == kGoCatPage) {
      BuildPage(p->id, p->kind, p->game);
    }
  }
}
