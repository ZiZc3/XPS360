/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 in-app updater (upd), after XPSemu's updater. A small JSON manifest  *
 * at ps5_update_url (empty = updates not set up; nothing is asked then)      *
 * names the newest build: version, build number, notes and its files (the    *
 * eboot plus any sce_sys art), each with its size and SHA-256. Newer than    *
 * this app: Settings > System shows it, the update dialog downloads every    *
 * file with the System Update's net core (8 ranged connections, SHA-256      *
 * checked), then installs in the app's own folder: each file written as      *
 * <file>.upd, the old one kept as <file>.prev (hard link), then renamed over *
 * (atomic). A failure puts every replaced file back. Then the app restarts   *
 * (LoadExec of our own eboot). "Roll back" puts the .prev files back.        *
 * Optional quiet check at the dashboard's start, at most once a day (a small *
 * toast when there is one; never installs by itself).                       *
 *                                                                            *
 * Manifest (tools/update-server/README.md):                                  *
 *   {"app": "PPSA93442", "version": "0.1.1", "build": 2, "date": "...",      *
 *    "notes": ["line", ...] or "text",                                       *
 *    "files": [{"path": "eboot.bin", "url": "eboot.bin", "size": N,          *
 *               "sha256": "hex"}, ...]}                                      *
 * A file's url may be relative to the manifest's URL.                        *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_UPDATER_H_
#define XENIA_APP_PS5_XUI360_UPDATER_H_

#include <cstdint>
#include <string>
#include <vector>

// This app's version: About and Settings > System show it, updates compare it
// (the version first, then the build number). Bump both for a release.
// Dev builds: "0.1.0" (shown "Build 0.1.0"). Public releases: the GitHub tag,
// "v1.0", "v1.1", ... (shown as it is); any public release is newer than any
// dev build.
#define XPS360_VERSION_TEXT "v1.5"  // v1.5: Sonic the Hedgehog loading fix (threads start at PASSIVE level)
#define XPS360_BUILD_NUMBER 7

namespace xps360::xui::updater {

// ------------------------------------------------------------ versions
// (inline: tools/update-server/version_test.cc tests them on the PC)
// "v2.1.3" / "0.1.0" -> {2, 1, 3} / {0, 1, 0}: numbers, never strings.
inline std::vector<int> VersionParts(const std::string& v) {
  std::vector<int> out;
  size_t i = v.find_first_of("0123456789");
  while (i < v.size() && v[i] >= '0' && v[i] <= '9') {
    int n = 0;
    while (i < v.size() && v[i] >= '0' && v[i] <= '9') {
      n = n < 100000000 ? n * 10 + (v[i] - '0') : n;
      ++i;
    }
    out.push_back(n);
    if (i + 1 < v.size() && v[i] == '.' && v[i + 1] >= '0' && v[i + 1] <= '9') {
      ++i;
    } else {
      break;
    }
  }
  return out;
}

// A public release: tagged "v..." or major version 1 and up. Else a dev
// build ("0.1.0").
inline bool IsPublicVersion(const std::string& v) {
  const size_t a = v.find_first_not_of(" \t");
  if (a != std::string::npos && (v[a] == 'v' || v[a] == 'V')) return true;
  const std::vector<int> p = VersionParts(v);
  return !p.empty() && p[0] >= 1;
}

// <0: a is older than b, 0 the same, >0 a is newer. Public beats dev; then
// each number in turn (missing parts are 0: v2.1 == v2.1.0); then the build
// number.
inline int CompareVersions(const std::string& a, int a_build, const std::string& b,
                           int b_build) {
  const bool pa = IsPublicVersion(a), pb = IsPublicVersion(b);
  if (pa != pb) return pa ? 1 : -1;
  const std::vector<int> x = VersionParts(a), y = VersionParts(b);
  const size_t n = x.size() > y.size() ? x.size() : y.size();
  for (size_t i = 0; i < n; ++i) {
    const int p = i < x.size() ? x[i] : 0, q = i < y.size() ? y[i] : 0;
    if (p != q) return p < q ? -1 : 1;
  }
  return a_build == b_build ? 0 : a_build < b_build ? -1 : 1;
}

// What the UI shows: "v1.0" for a public release, "Build 0.1.0" for a dev one.
inline std::string ReleaseLabel(const std::string& v) {
  const size_t a = v.find_first_not_of(" \t");
  const std::string t = a == std::string::npos ? std::string() : v.substr(a);
  if (!IsPublicVersion(t)) return "Build " + t;
  if (!t.empty() && (t[0] == 'v' || t[0] == 'V')) return "v" + t.substr(1);
  return "v" + t;
}

struct File {
  std::string path;    // in the app's folder: "eboot.bin", "sce_sys/icon0.png"
  std::string url;     // absolute (resolved against the manifest's URL)
  int64_t size = 0;
  std::string sha256;  // lower-case hex
};

struct Release {
  std::string version;  // "0.1.1"
  int build = 0;
  std::string date;
  std::vector<std::string> notes;  // a line each
  std::vector<File> files;
  int64_t total = 0;  // bytes of all files
  // XPS360 upd2 (the XPSemu way): a GitHub release: files[0] is the app zip
  // <TITLE_ID>.zip; the install unpacks its app folder over the app.
  bool zip = false;
};

enum class Stage {
  kIdle,         // nothing asked yet
  kNoUrl,        // ps5_update_url empty
  kChecking,
  kUpToDate,
  kAvailable,    // release() newer
  kOffline,      // the manifest could not be fetched
  kBadManifest,  // fetched, not usable
  kDownloading,
  kVerifying,
  kInstalling,
  kRestart,      // installed (or rolled back): the app should restart
  kFailed,       // install failed (nothing changed)
  kCancelled,
};

struct State {
  Stage stage = Stage::kIdle;
  bool quiet = false;      // the check was the start-up one
  // XPS360 upd1: this check told the PS5 (a system notification), so the
  // dashboard's own toast stays quiet (one pop-up, not two).
  bool notified = false;
  std::string why;         // kOffline / kBadManifest / kFailed: the reason
  Release release;         // kAvailable and after
  int64_t done = 0, total = 0;  // download / install progress (bytes)
  int connections = 0;
  double mbps = 0;         // the last download's average speed
  std::string restart_to;  // kRestart: "Build 0.1.1"
};

const char* VersionText();  // "0.1.0"
int BuildNumber();
std::string BuildLabel();  // "Build 0.1.0"

State Get();
// Starts a check on a thread of its own (nothing while one runs or while
// installing). quiet: the start-up check (no state shown when offline).
void StartCheck(bool quiet);
// The dashboard's start: what a stopped install left (.upd files) removed;
// then the quiet check when it is on, set up and a day has passed.
void Startup();
// Downloads and installs Get().release (kAvailable only).
void StartInstall();
void Cancel();  // stops a download (the parts stay for the next time)
// The build kept by the last update ("" = none to go back to).
std::string PreviousBuild();
// Puts the kept build back (kRestart when done).
void StartRollback();

}  // namespace xps360::xui::updater

#endif  // XENIA_APP_PS5_XUI360_UPDATER_H_
