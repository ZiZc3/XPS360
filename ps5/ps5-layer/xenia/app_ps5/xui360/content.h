/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 content (ui9): the user's own downloadable content (DLC) and title  *
 * updates (TU) - nothing is downloaded. No drawing here.                     *
 *                                                                            *
 * Where Edge looks (kernel/xam/content_manager.cc, kernel_state.cc):         *
 *   DLC  /data/xps360/content/0000000000000000/<TID>/00000002/<package>      *
 *   TU   /data/xps360/content/0000000000000000/<TID>/000B0000/<package>      *
 * A package is the STFS file itself (CON / LIVE / PIRS; Edge mounts the     *
 * container in place) or an extracted folder. The TU Edge applies is the    *
 * FIRST one it lists (FindTitleUpdate -> front()), so only one TU is kept   *
 * enabled. A raw default.xexp becomes a folder package                        *
 * (000B0000/XPS360-TU-<version>/default.xexp; Edge loads <exe>p from the     *
 * update's mount).                                                           *
 * Off = moved (same file system, a rename) to                                 *
 *   /data/xps360/content-off/0000000000000000/<TID>/<type>/<package>          *
 * where Edge never looks. Nothing is ever deleted here without the caller    *
 * saying so (Replace after the user's yes).                                  *
 * Drop folder: /data/xps360/content-drop/ (FTP a TU / DLC there and press    *
 * Play: InstallFromDrop moves the game's packages in; it never overwrites).  *
 * The module builds on the PC too (XPS360_CONTENT_HOST_TEST) for tests.      *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_CONTENT_H_
#define XENIA_APP_PS5_XUI360_CONTENT_H_

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace xps360::xui::content {

constexpr uint32_t kTypeDlc = 0x00000002;     // XContentType::kMarketplaceContent
constexpr uint32_t kTypeUpdate = 0x000B0000;  // XContentType::kInstaller

// The folders (tests point them at a temp dir).
struct Roots {
  std::string content = "/data/xps360/content";
  std::string off = "/data/xps360/content-off";
  std::string drop = "/data/xps360/content-drop";
  std::string logs = "/data/xps360/logs";
};
const Roots& GetRoots();
void SetRoots(const Roots& r);

enum class Kind { kOther, kDlc, kUpdate };

// What a package file says about itself.
struct PackageInfo {
  bool ok = false;
  std::string error;     // why it is no package (ok = false)
  std::string magic;     // "CON", "LIVE", "PIRS" or "XEX2" (a raw .xexp)
  uint32_t content_type = 0;
  uint32_t title_id = 0;
  uint32_t version = 0, base_version = 0;  // xex2 version words
  uint8_t disc_number = 0, disc_count = 0;
  uint64_t content_size = 0;               // from the header
  uint64_t profile_id = 0;
  std::string display_name, description, title_name, publisher;
  bool xexp_patch = false;  // a raw XEX2 with the patch flags
  Kind kind() const {
    if (magic == "XEX2") return xexp_patch ? Kind::kUpdate : Kind::kOther;
    if (content_type == kTypeUpdate) return Kind::kUpdate;
    if (content_type == kTypeDlc) return Kind::kDlc;
    return Kind::kOther;
  }
};
bool ReadPackage(const std::string& path, PackageInfo* out);
// The same from bytes already read (tests; the first 0x1800 bytes do).
bool ParsePackage(const uint8_t* data, size_t size, PackageInfo* out);
// "1.0.12.0" from an xex2 version word.
std::string VersionText(uint32_t v);
const char* KindName(Kind k);  // "Downloadable content", "Title update", ..

// One installed package of a title (on or off).
struct Installed {
  std::string path;  // the file (or folder) where it is now
  std::string file;  // its name in the type folder
  PackageInfo info;
  uint64_t bytes = 0;
  bool enabled = true;
  bool folder = false;  // an extracted folder package
};
// Every DLC and TU of |title_id| (enabled ones first, then by name).
std::vector<Installed> List(uint32_t title_id);

// Can |src| go to |title_id|? kind/destination filled when it can.
enum class Verdict {
  kOk,          // install it
  kSame,        // the same package (name + size) is there already
  kExists,      // another file of that name is there: Replace asks first
  kNotPackage,  // no STFS / XEX2 header
  kWrongTitle,  // for another game
  kWrongType,   // a package, but no DLC / TU (a save, a profile, a game)
  kError,
};
struct Check {
  Verdict verdict = Verdict::kError;
  std::string text;  // for the user
  PackageInfo info;
  std::string dest;   // where it goes (file, or the folder for a .xexp)
  std::string where;  // the existing one (kSame / kExists)
  bool existing_off = false;
};
Check CheckInstall(const std::string& src, uint32_t title_id);

// Copies (or moves: rename, same file system only) |src| into place. With
// |replace| an existing package of the same name goes first (only after the
// user said yes). A new TU is the one used: the other TUs are switched off
// (moved, kept). |progress|(done, total) from the copy loop.
bool Install(const std::string& src, uint32_t title_id, bool replace, bool move,
             std::string* report,
             const std::function<void(uint64_t, uint64_t)>& progress = nullptr);

// Moves a package between content/ and content-off/ (its Headers/ file too).
bool SetEnabled(const Installed& item, bool on, std::string* report);
// The TU picker: |file| on, every other TU of the title off ("" = none).
bool UseUpdate(uint32_t title_id, const std::string& file, std::string* report);

// The drop folder's packages for |title_id| (also in a <TID> sub-folder).
std::vector<std::string> DropFiles(uint32_t title_id);
// "Install automatically on Play": moves them in (never overwrites: a name
// that is taken stays in the drop folder, said in |report|). Returns how
// many went in.
int InstallFromDrop(uint32_t title_id, std::string* report);

// What the game's newest session log says about content: TU loaded / skipped
// and the install disc's packages (5i). Empty strings when not seen.
struct LastRun {
  std::string update;         // "loaded" / "skipped: not for this disc" / ""
  std::vector<std::string> disc_packages;  // "<name> (N MiB)"
  std::string module_hash;    // gamefix line of that session ("" = none)
  std::string log;            // which log
};
LastRun ReadLastRun(uint32_t title_id, const std::string& log_prefix);

// The minimal file picker.
struct Entry {
  std::string name, path;
  bool dir = false;
  uint64_t bytes = 0;
};
// /data, /mnt/usb0-7, /mnt/ext0-3 that can be read.
std::vector<Entry> PickerRoots();
// Folders first, then files, by name; hidden ("." first) skipped.
std::vector<Entry> Browse(const std::string& dir);

std::string SizeText(uint64_t bytes);
std::string Hex8(uint32_t v);

}  // namespace xps360::xui::content

#endif  // XENIA_APP_PS5_XUI360_CONTENT_H_
