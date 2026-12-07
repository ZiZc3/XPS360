// XPS360 upd: Settings > System > Updates (xui360/updater.h): the "Check for
// updates" row, the update dialog (release notes, Download & install, the
// System Update screen's green bar), Roll back, and the start-up check's
// toast. The work runs on the updater's threads; this file only shows it
// (frame thread: UpdateTick from ApplyPageUpdates).

namespace {
constexpr const char* kUpdPopup = "XPS360 Update";

std::string UpdMb(int64_t bytes) {
  char t[32];
  std::snprintf(t, sizeof(t), bytes >= (100ll << 20) ? "%.0f MB" : "%.1f MB",
                bytes / 1048576.0);
  return t;
}
}  // namespace

void MetroHome::UpdateRows(std::vector<Row>& rows) {
  namespace up = updater;
  const up::State s = up::Get();
  const std::string me = up::BuildLabel();
  Row r;
  r.kind = Row::kAction;
  r.label = "Check for updates";
  switch (s.stage) {
    case up::Stage::kNoUrl:
      r.value = TF("{} \xC2\xB7 Not set up", me);
      r.help = "No update address is set (ps5_update_url in settings.toml), so "
               "XPS360 never looks for updates.";
      break;
    case up::Stage::kChecking:
      r.value = s.quiet ? me : std::string("Checking\xE2\x80\xA6");
      r.help = "Asking the update server for the newest build.";
      break;
    case up::Stage::kUpToDate:
      r.value = TF("{} \xC2\xB7 Up to date", me);
      r.help = "This is the newest build. Cross looks again.";
      break;
    case up::Stage::kAvailable:
    case up::Stage::kCancelled:
    case up::Stage::kFailed:
      r.value = TF("{} available", updater::ReleaseLabel(s.release.version));
      r.help = TF("You have {}. Cross shows what is new and installs it ({}); XPS360 then "
                  "restarts.",
                  me, UpdMb(s.release.total));
      if (s.stage == up::Stage::kFailed) r.help = TF("{} The last try failed: {}", r.help, s.why);
      break;
    case up::Stage::kOffline:
      r.value = TF("{} \xC2\xB7 Can't check now", me);
      r.help = TF("The update server did not answer ({}). Cross tries again.", s.why);
      break;
    case up::Stage::kBadManifest:
      r.value = TF("{} \xC2\xB7 Can't check now", me);
      r.help = TF("The update information could not be used ({}).", s.why);
      break;
    case up::Stage::kDownloading:
    case up::Stage::kVerifying:
    case up::Stage::kInstalling:
      r.value = "Updating\xE2\x80\xA6";
      r.help = "An update is being downloaded or installed.";
      break;
    case up::Stage::kRestart:
      r.value = "Restarting\xE2\x80\xA6";
      break;
    default:
      r.value = me;
      r.help = "Looks for a newer XPS360 build and installs it.";
      break;
  }
  r.act = [this](Row&) {
    const up::State st = up::Get();
    switch (st.stage) {
      case up::Stage::kNoUrl:
        ShowMessage("Updates not set up",
                    "There is no update address. Set ps5_update_url in "
                    "/data/xps360/settings.toml to the release manifest's "
                    "address.");
        return;
      case up::Stage::kAvailable:
      case up::Stage::kCancelled:
      case up::Stage::kFailed:
        UpdateDialog();
        return;
      case up::Stage::kDownloading:
      case up::Stage::kVerifying:
      case up::Stage::kInstalling:
        UpdateProgressPopup();
        return;
      case up::Stage::kRestart:
        return;
      default:
        upd_user_check_ = true;
        up::StartCheck(false);
        XELOGI("XPS360 upd: Check for updates pressed");
        RebuildSystemPages();
        return;
    }
  };
  rows.push_back(std::move(r));
  rows.push_back(Row());
  {
    Row& a = rows.back();
    a.kind = Row::kToggle;
    a.label = "Look for updates at start";
    a.on = cvars::ps5_update_auto_check;
    a.help = "Every time the dashboard starts: a small notice when a newer "
             "build is out. It never installs by itself.";
    a.act = [](Row& row) {
      cvars::ps5_update_auto_check = row.on;
      std::thread([on = row.on] {
        options::SetSetting("ps5_update_auto_check", on ? "true" : "false");
      }).detach();
    };
  }
  const std::string prev = up::PreviousBuild();
  if (!prev.empty()) {
    Row b;
    b.kind = Row::kAction;
    b.label = TF("Go back to {}", prev);
    b.help = "The build before the last update was kept. This puts it back and "
             "restarts XPS360.";
    b.act = [this, prev](Row&) {
      Popup p;
      p.title = TF("Go back to {}?", prev);
      p.text = "XPS360 puts the build before the last update back and restarts. "
               "Your games, saves and settings stay.";
      p.items.push_back({"Go back", true, [this] {
                           XELOGI("XPS360 upd: Go back pressed");
                           upd_watch_ = true;
                           updater::StartRollback();
                           UpdateProgressPopup();
                         }});
      p.items.push_back({"Cancel", true, nullptr});
      ShowPopup(std::move(p));
    };
    rows.push_back(std::move(b));
  }
}

void MetroHome::RebuildSystemPages() {
  for (auto& p : pages_) {
    if (p->kind == PageKind::kSystem && !p->closing) BuildPage(p->id, p->kind, p->game);
  }
}

// The release's notes and Download & install.
void MetroHome::UpdateDialog() {
  const updater::State s = updater::Get();
  Popup p;
  p.title = kUpdPopup;
  p.width = 640;
  p.text = TF("{}{} is available. You have {}. Download: {}.",
              updater::ReleaseLabel(s.release.version),
              s.release.date.empty() ? std::string() : " (" + s.release.date + ")",
              updater::BuildLabel(), UpdMb(s.release.total));
  if (s.stage == updater::Stage::kFailed && !s.why.empty()) {
    p.text = TF("{} Last try: {}", p.text, s.why);
  }
  p.notes = s.release.notes;
  if (p.notes.size() > 10) {
    p.notes.resize(9);
    p.notes.push_back("\xE2\x80\xA6");
  }
  p.items.push_back({"Download & install", true, [this] {
                       XELOGI("XPS360 upd: Download & install pressed");
                       upd_watch_ = true;
                       upd_rate_t_ = now_;
                       upd_rate_bytes_ = 0;
                       upd_rate_ = 0;
                       updater::StartInstall();
                       UpdateProgressPopup();
                     }});
  p.items.push_back({"Later", true, nullptr});
  ShowPopup(std::move(p));
}

void MetroHome::UpdateProgressPopup() {
  upd_watch_ = true;
  Popup p;
  p.title = kUpdPopup;
  p.width = 640;
  p.text = "Starting\xE2\x80\xA6";
  p.progress = 0;
  p.items.push_back({"Cancel", true, [] { updater::Cancel(); }});
  ShowPopup(std::move(p));
  UpdateTick();
}

void MetroHome::UpdateTick() {
  namespace up = updater;
  const up::State s = up::Get();
  const int stage = int(s.stage);
  if (stage != upd_last_stage_) {
    const int was = upd_last_stage_;
    upd_last_stage_ = stage;
    XELOGI("XPS360 upd: stage {} -> {}", was, stage);
    RebuildSystemPages();
    const bool from_check = was == int(up::Stage::kChecking);
    if (from_check && s.stage == up::Stage::kAvailable) {
      if (upd_user_check_ && !s.quiet) {
        UpdateDialog();
      } else if (s.notified) {
        // XPS360 upd1 (user): the PS5 notification just told it - no
        // second pop-up. Later starts show the toast as a reminder.
        XELOGI("XPS360 upd: {} told by the PS5 notification, no toast",
               updater::ReleaseLabel(s.release.version));
      } else {
        upd_toast_t0_ = now_;
        upd_toast_text_ = TF("{} \xC2\xB7 Settings > System", updater::ReleaseLabel(s.release.version));
        Feedback(sound::Cue::kSelect);
      }
    } else if (from_check && upd_user_check_ && !s.quiet &&
               (s.stage == up::Stage::kOffline || s.stage == up::Stage::kBadManifest)) {
      ShowMessage("Can't check for updates", s.why.empty() ? std::string("No answer.") : s.why);
    }
    if (from_check) upd_user_check_ = false;
    if (upd_watch_ && s.stage == up::Stage::kFailed) {
      upd_watch_ = false;
      if (popup_ && popup_->title == kUpdPopup) {
        popup_->closing = true;
        popup_->t0 = now_;
      }
      ShowMessage("Update failed", s.why);
    }
    if (upd_watch_ && s.stage == up::Stage::kCancelled) {
      upd_watch_ = false;
      XELOGI("XPS360 upd: download cancelled");
    }
    if (s.stage == up::Stage::kRestart && upd_restart_at_ < 0) {
      upd_restart_at_ = now_ + 1.6;
      if (popup_ && popup_->title == kUpdPopup && !popup_->closing) {
        popup_->items.clear();
      } else {
        Popup p;
        p.title = kUpdPopup;
        p.width = 640;
        p.progress = 1;
        ShowPopup(std::move(p));
      }
      popup_->text = TF("Restarting into {}\xE2\x80\xA6", s.restart_to);
      popup_->progress = 1;
    }
  }
  if (upd_restart_at_ >= 0 && now_ >= upd_restart_at_) {
    upd_restart_at_ = 1e30;
    XELOGI("XPS360 upd: restarting the app into {}", s.restart_to);
    xe::FlushLog();
    launcher::LoadExecSelf();
    XELOGE("XPS360 upd: restart refused - open XPS360 again for the new build");
    ShowMessage(kUpdPopup, TF("Installed. Close XPS360 and open it again to use {}.",
                              s.restart_to));
    return;
  }
  if (!upd_watch_ || !popup_ || popup_->title != kUpdPopup || popup_->closing) return;
  Popup& p = *popup_;
  // MB/s over the last ~second.
  if (s.stage == up::Stage::kDownloading && now_ - upd_rate_t_ >= 1.0) {
    if (upd_rate_bytes_ > 0 && s.done >= upd_rate_bytes_) {
      const double r = (s.done - upd_rate_bytes_) / 1048576.0 / (now_ - upd_rate_t_);
      upd_rate_ = upd_rate_ > 0 ? upd_rate_ * 0.5 + r * 0.5 : r;
    }
    upd_rate_bytes_ = s.done;
    upd_rate_t_ = now_;
  }
  const float frac = s.total > 0 ? float(double(s.done) / double(s.total)) : 0.0f;
  switch (s.stage) {
    case up::Stage::kDownloading: {
      p.progress = 0.85f * frac;
      char t[160];
      std::snprintf(t, sizeof(t), "Downloading %s\xE2\x80\xA6 %d %%   \xC2\xB7   %s of %s",
                    updater::ReleaseLabel(s.release.version).c_str(), int(frac * 100), UpdMb(s.done).c_str(),
                    UpdMb(s.total).c_str());
      p.text = t;
      if (upd_rate_ > 0.05) {
        std::snprintf(t, sizeof(t), "   \xC2\xB7   %.1f MB/s", upd_rate_);
        p.text += t;
      }
      break;
    }
    case up::Stage::kVerifying:
      p.progress = 0.85f + 0.05f * frac;
      p.text = "Checking the download\xE2\x80\xA6";
      break;
    case up::Stage::kInstalling:
      p.progress = 0.90f + 0.10f * std::min(frac, 1.0f);
      p.text = "Installing\xE2\x80\xA6 Please don't turn off your console.";
      if (p.items.size() == 1 && p.items[0].label == "Cancel") p.items.clear();
      break;
    default:
      break;
  }
}

// The start-up check's notice: a small card bottom right, 6 s.
void MetroHome::DrawUpdateToast(Canvas& cv) {
  const double t = now_ - upd_toast_t0_;
  if (t < 0 || t > 6.0) return;
  const float in = anim::ExpoOut(float(std::clamp(t / 0.35, 0.0, 1.0)));
  const float out = float(std::clamp((6.0 - t) / 0.4, 0.0, 1.0));
  const float e = std::min(in, out);
  const float w = 430, h = 70;
  const float x = 1280 - 64 - w + 30.0f * (1.0f - e), y = 720 - 110 - h;
  cv.SetOpacity(e);
  cv.Shadow(x + 3, y + 6, w, h, 0, 12, Color::Hex(0x000000, 0.55f));
  cv.Rect(x, y, w, h, Color::Hex(0x2B2B2D));
  cv.Rect(x, y, 6, h, Color::Hex(0x5DC21E));
  cv.Text(Font::kSemilight, 21, x + 24, y + 30, Color::Hex(0xFFFFFF),
          "XPS360 update available", 0, w - 40);
  cv.Text(Font::kSemilight, 17, x + 24, y + 56, Color::Hex(0xB4B4B8), upd_toast_text_, 0,
          w - 40);
  cv.SetOpacity(1.0f);
}
