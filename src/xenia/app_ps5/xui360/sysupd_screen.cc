/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 System Update screen (sysupd). See sysupd_screen.h.                  *
 ******************************************************************************
 */

#include "xenia/app_ps5/xui360/sysupd_screen.h"
#include "xenia/app_ps5/xui360/i18n.h"  // XPS360 lang

#include <pthread.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "xenia/app_ps5/xps360_library.h"
#include "xenia/app_ps5/xps360_start.h"
#include "xenia/app_ps5/xui360/canvas.h"
#include "xenia/app_ps5/xui360/freespace.h"  // XPS360 uifix1
#include "xenia/app_ps5/xui360/net_download.h"
#include "xenia/app_ps5/xui360/notify.h"  // XPS360 nt
#include "xenia/app_ps5/xui360/renderer.h"
#include "xenia/app_ps5/xui360/sysupd_extract.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/xps360_vclock.h"
#include "xenia/hid/input.h"
#include "xenia/hid/input_driver.h"
#include "xenia/ui/presenter.h"
#include "xenia/ui/vulkan/vulkan_presenter.h"

DEFINE_bool(ps5_system_update, true,
            "XPS360 sysupd: with the new launcher (ps5_launcher_v2), get the "
            "Xbox 360 system files once from Microsoft (SystemUpdate_17559_USB."
            "zip, 116 MB): the 360's sounds, wallpapers and the boot intro, "
            "unpacked on the console. Offline it waits for the next start.",
            "XPS360");
DEFINE_int32(ps5_system_update_need_mb, 300,
             "XPS360 sysupd: free space /data must have before the download "
             "(zip 116 MB + files 15 MB + margin).",
             "XPS360");
DEFINE_bool(ps5_system_update_force, false,
            "XPS360 sysupd: run even when already installed (tests only).",
            "XPS360");
DEFINE_int32(ps5_system_update_connections, 8,
             "XPS360 sysupd: parallel connections for the download (1-16).",
             "XPS360");

extern "C" void __real_pthread_set_name_np(pthread_t thread, const char* name);

namespace xps360::xui::sysupd {

using i18n::TF;  // XPS360 lang

namespace {

using Clock = std::chrono::steady_clock;

constexpr const char* kSha256 =
    "38885a3ab6b9854fb4fa31d5ddf21a4fddfd4cfb25e219060cfb0c2fb31f208f";
constexpr int64_t kZipSize = 115992188;
constexpr const char* kDirectUrl =
    "https://download.microsoft.com/download/8/f/4/"
    "8f456817-e264-4207-9b95-6efc990fee98/SystemUpdate_17559_USB.zip";
constexpr const char* kXboxUrl = "https://www.xbox.com/system-update-usb";
constexpr const char* kDownloadDir = "/data/xps360/system/download";
constexpr const char* kZipPath =
    "/data/xps360/system/download/SystemUpdate_17559_USB.zip";
constexpr const char* kDashDir = "/data/xps360/launcher/dash";
constexpr const char* kDoneFile = "/data/xps360/launcher/dash/sysupd.done";
constexpr const char* kSkipFile = "/data/xps360/launcher/sysupd.skip";
constexpr const char* kBootanim = "/data/xps360/system/flash/bootanim.xex";
constexpr double kSkipHours = 6.0;
constexpr double kProbeLimitS = 15.0;  // no answer by then: as offline

enum class Phase { kProbe, kDownload, kVerify, kInstall, kRestart, kFailed, kQuiet, kSkipped, kNoSpace };

struct Job {
  std::atomic<Phase> phase{Phase::kProbe};
  std::atomic<bool> cancel{false};
  std::atomic<bool> finished{false};
  net::DownloadProgress dl;
  ::xps360::sysupd::ExtractProgress ex;
  std::mutex m;
  std::string why;
  void Fail(Phase p, const std::string& w) {
    {
      std::lock_guard<std::mutex> lock(m);
      why = w;
    }
    phase.store(p);
  }
  std::string Why() {
    std::lock_guard<std::mutex> lock(m);
    return why;
  }
};

bool Exists(const char* path) { return access(path, F_OK) == 0; }

int64_t BootTime() {
  timeval tv = {};
  size_t len = sizeof(tv);
  int mib[2] = {CTL_KERN, KERN_BOOTTIME};
  return sysctl(mib, 2, &tv, &len, nullptr, 0) == 0 ? int64_t(tv.tv_sec) : 0;
}

bool SkippedThisSession() {
  const std::string s = launcher::ReadSmallFile(kSkipFile);
  long long when = 0, boot = 0;
  if (std::sscanf(s.c_str(), "%lld %lld", &when, &boot) != 2) return false;
  const int64_t now = int64_t(time(nullptr));
  return boot == BootTime() && now >= when && now - when < int64_t(kSkipHours * 3600);
}

bool Done() {
  const std::string s = launcher::ReadSmallFile(kDoneFile);
  return s.find(kSha256) != std::string::npos && Exists(kBootanim);
}

void MakeDirs(const std::string& path) {
  for (size_t at = 1; at <= path.size(); ++at) {
    if (at == path.size() || path[at] == '/') mkdir(path.substr(0, at).c_str(), 0755);
  }
}

// Free space on /data in MB, -1 if unknown. XPS360 uifix1: the console's
// statvfs answered a fixed 16 GB for every path; freespace.cc asks the drive.
int64_t FreeMiB(const char* path) {
  const int64_t free = freespace::FreeBytes(path);
  return free < 0 ? -1 : free >> 20;
}

int64_t FileMiB(const std::string& path) {
  struct stat st;
  return stat(path.c_str(), &st) == 0 ? int64_t(st.st_size) >> 20 : 0;
}

void Work(Job* job) {
  __real_pthread_set_name_np(pthread_self(), "XPS360 sysupd");
  MakeDirs(kDownloadDir);
  // Room for the zip, the files and a margin; what is already downloaded
  // counts as had.
  {
    const int64_t free_mb = FreeMiB("/data");
    const int64_t have = FileMiB(kZipPath) + FileMiB(std::string(kZipPath) + ".partial");
    const int64_t need = std::max<int64_t>(0, cvars::ps5_system_update_need_mb - have);
    XELOGI("XPS360 sysupd: /data free {} MB, needs {} MB ({} MB already here)",
           free_mb, need, have);
    if (free_mb >= 0 && free_mb < need) {
      job->Fail(Phase::kNoSpace, std::to_string(need - free_mb));
      job->finished.store(true);
      return;
    }
  }
  MakeDirs("/data/xps360/system/flash");
  // Download (or find the finished zip from a stopped install).
  net::DownloadPlan plan;
  plan.urls = {kDirectUrl, kXboxUrl};
  plan.path = kZipPath;
  plan.expected_size = kZipSize;
  plan.sha256_hex = kSha256;
  plan.connections = std::clamp(cvars::ps5_system_update_connections, 1, 16);
  plan.rcvbuf_bytes = 1 << 20;
  std::string why;
  std::thread phase_watch;  // stage 1/2 of the download -> the screen
  std::atomic<bool> watch_stop{false};
  phase_watch = std::thread([&] {
    while (!watch_stop.load()) {
      const int st = job->dl.stage.load();
      if (st == 1 && job->phase.load() == Phase::kProbe) job->phase.store(Phase::kDownload);
      if (st == 2 && (job->phase.load() == Phase::kDownload ||
                      job->phase.load() == Phase::kProbe)) {
        job->phase.store(Phase::kVerify);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
  });
  const auto t0 = Clock::now();
  const net::DownloadResult r = net::DownloadFile(plan, &job->dl, &job->cancel, &why);
  watch_stop.store(true);
  phase_watch.join();
  XELOGI("XPS360 sysupd: download {} after {:.1f} s{}{}", net::DownloadResultName(r),
         std::chrono::duration<double>(Clock::now() - t0).count(),
         why.empty() ? "" : ": ", why);
  switch (r) {
    case net::DownloadResult::kOk:
      break;
    case net::DownloadResult::kCancelled:
      job->phase.store(job->phase.load() == Phase::kProbe ? Phase::kQuiet : Phase::kSkipped);
      job->finished.store(true);
      return;
    case net::DownloadResult::kOffline:
      job->Fail(Phase::kQuiet, why);
      job->finished.store(true);
      return;
    case net::DownloadResult::kNoSpace:
      job->Fail(Phase::kFailed, "Not enough storage space (about 150 MB needed).");
      job->finished.store(true);
      return;
    case net::DownloadResult::kBadHash:
      job->Fail(Phase::kFailed, "The download was damaged. It will be fetched again.");
      job->finished.store(true);
      return;
    default:
      job->Fail(job->phase.load() == Phase::kProbe ? Phase::kQuiet : Phase::kFailed,
                why);
      job->finished.store(true);
      return;
  }
  // Install.
  job->phase.store(Phase::kInstall);
  const auto t1 = Clock::now();
  if (!::xps360::sysupd::ExtractSystemUpdate(kZipPath, kDashDir, kBootanim, kSha256, &job->ex, &why)) {
    XELOGE("XPS360 sysupd: install failed: {}", why);
    job->Fail(Phase::kFailed, TF("Installing failed: {}", why));
    job->finished.store(true);
    return;
  }
  const double install_s = std::chrono::duration<double>(Clock::now() - t1).count();
  // The marker first (never a loop), then the zip goes.
  const std::string marker = std::string(kSha256) + "\nSystemUpdate_17559_USB.zip 2.0.17559.0\n" +
                             std::to_string(job->ex.files.load()) + " files, " +
                             std::to_string(job->ex.sounds.load()) + " sounds\n";
  bool marked = launcher::WriteSmallFile(kDoneFile, marker);
  if (!marked) {  // XPS360 sufix: an old marker in the way - once more without it
    XELOGW("XPS360 sysupd: done marker write failed (errno {}) - retrying", errno);
    unlink(kDoneFile);
    unlink((std::string(kDoneFile) + ".tmp").c_str());
    marked = launcher::WriteSmallFile(kDoneFile, marker);
  }
  if (!marked) {
    XELOGE("XPS360 sysupd: cannot write {}", kDoneFile);
    job->Fail(Phase::kFailed, "Could not write the done marker.");
    job->finished.store(true);
    return;
  }
  std::remove(kZipPath);
  std::remove((std::string(kZipPath) + ".partial").c_str());
  std::remove((std::string(kZipPath) + ".state").c_str());
  rmdir(kDownloadDir);
  XELOGI("XPS360 sysupd: installed in {:.2f} s ({} files, {} sounds); zip deleted",
         install_s, job->ex.files.load(), job->ex.sounds.load());
  // XPS360 nt: a PS5 notification, sent now (the app restarts next).
  notify::Event("Xbox 360 system update installed", "", "", true);
  job->phase.store(Phase::kRestart);
  job->finished.store(true);
}

// ------------------------------------------------------------ drawing
struct View {
  double t = 0;            // seconds on screen
  double shown_at = -1;    // first visible frame
  float bar = 0;           // shown fraction (eased)
  double mbps = 0;
  int64_t last_bytes = 0;
  double last_t = 0;
};

std::string Mb(int64_t b) {
  char t[32];
  std::snprintf(t, sizeof(t), "%.0f", b / 1048576.0);
  return t;
}

void Draw(DrawList& list, uint32_t height, Job& job, View& v, Phase phase,
          float fade) {
  Canvas cv(list, float(height));
  const float bg_y[3] = {0, 380, 720};
  const Color bg_c[3] = {Color::Hex(0x2B2B2E), Color::Hex(0x1E1E20),
                         Color::Hex(0x121213)};
  cv.VerticalGradient(0, 0, 1280, 720, bg_y, bg_c, 3);
  // A soft green glow behind the title, like the 360's update screen light.
  cv.Shadow(120, 110, 520, 120, 60, 90, Color::Hex(0x107C10, 0.18f));

  const Color white = Color::Hex(0xFFFFFF);
  const Color grey = Color::Hex(0xB4B4B8);
  const Color dim = Color::Hex(0x7C7C82);
  cv.Text(Font::kLight, 52, 153, 186, white, "System Update");
  cv.Text(Font::kSemilight, 21, 155, 228, grey, "Updating Xbox 360");

  // No loading spinner (user 2026-11-25): the title and the bar only.

  // Status, bar, details.
  // One overall percentage (download 0-85, check 85-90, install 90-100):
  // the screen names nothing that is fetched (speed and sizes: the log).
  std::string status, detail;
  float target = 0;
  const int64_t total = std::max<int64_t>(job.dl.total.load(), 1);
  const float dl = float(double(job.dl.done.load()) / double(total));
  const float ex = float(job.ex.done.load()) / float(std::max(job.ex.total.load(), 1));
  switch (phase) {
    case Phase::kDownload: target = 0.85f * dl; break;
    case Phase::kVerify: target = 0.85f + 0.05f * dl; break;
    case Phase::kInstall: target = 0.90f + 0.10f * ex; break;
    case Phase::kRestart: target = 1; break;
    default: target = v.bar; break;
  }
  if (phase == Phase::kRestart) {
    status = "Restarting\xE2\x80\xA6";
  } else if (phase == Phase::kNoSpace) {
    status = "Not enough storage space.";
    detail = TF("Free up {} MB and restart XPS360.", job.Why());
  } else if (phase == Phase::kFailed) {
    status = "System Update failed. Try again later.";
  } else {
    status = std::to_string(int(std::min(target, 1.0f) * 100)) + "%";
  }
  v.bar += (target - v.bar) * 0.18f;
  cv.Text(Font::kSemilight, 28, 153, 362, white, status);
  const bool bar = phase != Phase::kNoSpace && phase != Phase::kFailed;
  const float bx = 153, by = 382, bw = 974, bh = 10;
  if (bar) cv.Rect(bx, by, bw, bh, Color::Hex(0x3A3A3E), 5);
  if (bar && v.bar > 0.002f) {
    const float w = std::max(bh, bw * std::min(v.bar, 1.0f));
    const Color fill[4] = {Color::Hex(0x9BE15D), Color::Hex(0x5DC21E),
                           Color::Hex(0x3E9A14), Color::Hex(0x6BBF2A)};
    cv.Shadow(bx, by, w, bh, 5, 8, Color::Hex(0x5DC21E, 0.35f));
    cv.Rect(bx, by, w, bh, fill, 5);
  }
  if (!detail.empty()) cv.Text(Font::kSemilight, 20, 153, 400, grey, detail, 0, 974);

  // Footer.
  if (phase == Phase::kInstall || phase == Phase::kRestart) {
    cv.Text(Font::kSemilight, 18, 153, 652, dim,
            "Please don't turn off your console.");
  } else if (phase == Phase::kNoSpace) {
    cv.DrawGlyph(Glyph::kCircle, 164, 646, 11, white);
    cv.Text(Font::kSemilight, 18, 184, 652, white, "Continue");
  } else if (phase == Phase::kFailed) {
    cv.DrawGlyph(Glyph::kCross, 164, 646, 11, white);
    cv.Text(Font::kSemilight, 18, 184, 652, white, "Continue");
  }
  // No "Skip for now" (user 2026-11-25): online the update always runs;
  // offline it is skipped by itself and tried again at the next start.
  if (fade > 0.001f) cv.Rect(0, 0, 1280, 720, Color::Hex(0x000000, fade));
}

}  // namespace

void RunIfNeeded(xe::ui::Presenter* presenter, Renderer* renderer,
                 xe::hid::InputDriver* pad, uint32_t width, uint32_t height,
                 const std::function<void()>& keep_awake) {
  if (!cvars::ps5_system_update) return;
  if (Done() && !cvars::ps5_system_update_force) return;
  if (SkippedThisSession()) {
    XELOGI("XPS360 sysupd: skipped with Circle earlier in this session");
    return;
  }
  XELOGI("XPS360 sysupd: no system files yet - looking for Microsoft's update");
  xe::FlushLog();
  auto job = std::make_shared<Job>();
  std::thread([job] { Work(job.get()); }).detach();

  DrawList list;
  list.vertices.reserve(4096);
  View v;
  const auto start = Clock::now();
  auto prev = start;
  uint16_t buttons_was = 0xFFFF;  // the press that opened the app
  double end_at = -1;             // restart / leave: fade-out start
  bool leave = false, restart = false, logged_visible = false;
  constexpr double kPeriodMs = 1000.0 / 59.94;
  for (;;) {
    const auto t0 = Clock::now();
    v.t = std::chrono::duration<double>(t0 - start).count();
    prev = t0;
    if (keep_awake) keep_awake();
    Phase phase = job->phase.load();

    // Input: Circle skips (download only); Cross continues after a failure.
    xe::hid::X_INPUT_STATE st{};
    uint16_t buttons = 0;
    if (pad && pad->GetState(0, &st) == 0) buttons = st.gamepad.buttons;
    const uint16_t pressed = buttons & ~buttons_was;
    buttons_was = buttons;
    if (end_at < 0) {
      if (false && (phase == Phase::kDownload || phase == Phase::kProbe) &&
          v.shown_at >= 0 && (pressed & xe::hid::X_INPUT_GAMEPAD_B)) {
        // XPS360: Circle no longer skips the update (user 2026-11-25).
        XELOGI("XPS360 sysupd: Circle - skipped for this session ({} of {} MB)",
               Mb(job->dl.done.load()), Mb(job->dl.total.load()));
        launcher::WriteSmallFile(kSkipFile, std::to_string(int64_t(time(nullptr))) +
                                                " " + std::to_string(BootTime()) + "\n");
        job->cancel.store(true);
        end_at = v.t;
        leave = true;
      } else if (phase == Phase::kFailed &&
                 (pressed & (xe::hid::X_INPUT_GAMEPAD_A | xe::hid::X_INPUT_GAMEPAD_B))) {
        end_at = v.t;
        leave = true;
      } else if (phase == Phase::kNoSpace && (pressed & xe::hid::X_INPUT_GAMEPAD_B)) {
        XELOGI("XPS360 sysupd: not enough space - Circle, on to the dashboard");
        end_at = v.t;
        leave = true;
      } else if (phase == Phase::kFailed && v.t > 30) {
        end_at = v.t;  // nobody there: on to the dashboard
        leave = true;
      } else if (phase == Phase::kQuiet || phase == Phase::kSkipped) {
        if (v.shown_at < 0) {
          XELOGI("XPS360 sysupd: offline or not reachable ({}) - next start",
                 job->Why());
          return;  // never shown: silent
        }
        end_at = v.t;
        leave = true;
      } else if (phase == Phase::kProbe && v.shown_at < 0 && v.t > kProbeLimitS) {
        XELOGI("XPS360 sysupd: no answer in {:.0f} s - next start", kProbeLimitS);
        job->cancel.store(true);
        return;
      } else if (phase == Phase::kRestart && job->finished.load()) {
        end_at = v.t + 1.6;  // "Restarting..." stays a moment
        restart = true;
      }
    }

    // Visible once the download really runs (or a finished zip is checked).
    const bool visible = phase != Phase::kProbe && phase != Phase::kQuiet;
    if (visible && v.shown_at < 0) {
      v.shown_at = v.t;
      if (!logged_visible) {
        logged_visible = true;
        XELOGI("XPS360 sysupd: System Update screen up ({} connections)",
               job->dl.connections.load());
      }
    }
    // MB/s over the last ~1 s.
    if (v.t - v.last_t >= 1.0) {
      const int64_t d = job->dl.done.load();
      if (v.last_t > 0 && phase == Phase::kDownload) {
        const double now_mbps = (d - v.last_bytes) / 1048576.0 / (v.t - v.last_t);
        v.mbps = v.mbps > 0 ? v.mbps * 0.5 + now_mbps * 0.5 : now_mbps;
      }
      v.last_bytes = d;
      v.last_t = v.t;
    }

    float fade = 1.0f;
    if (v.shown_at >= 0) fade = float(std::clamp(1.0 - (v.t - v.shown_at) / 0.4, 0.0, 1.0));
    if (end_at >= 0 && v.t >= end_at) {
      fade = std::max(fade, float(std::clamp((v.t - end_at) / 0.45, 0.0, 1.0)));
    }
    list.Clear();
    if (v.shown_at >= 0) {
      Draw(list, height, *job, v, phase, fade);
    } else {
      Canvas cv(list, float(height));
      cv.Rect(0, 0, 1280, 720, Color::Hex(0x000000));
    }
    presenter->RefreshGuestOutput(
        width, height, 16, 9,
        [&](xe::ui::Presenter::GuestOutputRefreshContext& context) {
          auto& vc = static_cast<
              xe::ui::vulkan::VulkanPresenter::VulkanGuestOutputRefreshContext&>(
              context);
          return renderer->Render(vc.image(), vc.image_view(), vc.image_version(),
                                  width, height, list);
        });

    if (end_at >= 0 && v.t >= end_at + 0.5) {
      if (restart) {
        XELOGI("XPS360 sysupd: restarting the app (boot intro, then the dashboard)");
        xe::FlushLog();
        launcher::LoadExecSelf();
        XELOGE("XPS360 sysupd: restart refused - on to the dashboard");
      }
      (void)leave;
      return;
    }
    const int32_t vo = xe::xps360_vclock::videoout_handle.load(std::memory_order_acquire);
    if (vo < 0 || sceVideoOutWaitVblank(vo) != 0) {
      std::this_thread::sleep_until(
          t0 + std::chrono::microseconds(int64_t(kPeriodMs * 1000.0)));
    }
  }
}

}  // namespace xps360::xui::sysupd
