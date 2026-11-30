/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 System Update (sysupd): the C++ port of the PC tools                *
 * (K:\hydroid-work\tmp\su\tools: stfs.py, xex.py, xuiz.py,                   *
 * extract_assets.py; UI\SYSTEM-UPDATE.md sections 3-4). From Microsoft's     *
 * SystemUpdate_17559_USB.zip, on the console:                                *
 *   zip (zlib-ng inflate) -> $SystemUpdate/su20076000_00000000 (STFS flash  *
 *   files), FFFE07DF00000006 (STFS DashPack), dash.xex -> XEX2 image (AES    *
 *   with the public retail key if encrypted; LZX via xenia's               *
 *   lzx_decompress) -> resources -> XUIZ archives -> files.                 *
 * Writes /data/xps360/system/flash/bootanim.xex (the boot intro) and         *
 * /data/xps360/launcher/dash/: sounds/<cue>.wav (XMA1 decoded once with     *
 * FFmpeg's xma1 decoder; names = the launcher's cues, xui360/sound.cc),     *
 * themes/ (wallpapers), images/ (orb, logos), index.json.                    *
 * Nothing of it is in the app: it is the user's own download.                *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_SYSUPD_EXTRACT_H_
#define XENIA_APP_PS5_XUI360_SYSUPD_EXTRACT_H_

#include <atomic>
#include <string>

namespace xps360::sysupd {

struct ExtractProgress {
  std::atomic<int> done{0};
  std::atomic<int> total{1};
  std::atomic<int> files{0};
  std::atomic<int> sounds{0};
};

// The zip -> |dash_dir| (staged in <dash_dir>.new, swapped in at the end) and
// |bootanim_path|. False + |why| on any failure (nothing half-written stays).
bool ExtractSystemUpdate(const std::string& zip_path, const std::string& dash_dir,
                         const std::string& bootanim_path,
                         const std::string& sha256_hex, ExtractProgress* progress,
                         std::string* why);

}  // namespace xps360::sysupd

#endif  // XENIA_APP_PS5_XUI360_SYSUPD_EXTRACT_H_
