/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 free space (uifix1): the real free space of the console's storage   *
 * and of USB / extended-storage drives. The console's libc statvfs answers a *
 * fixed 16 GB for every path inside the app, so a small payload outside the  *
 * sandbox asks (tools/freespace, via the payload loader).                    *
 * Used by Add Games (drive list), Settings > Storage, the System Update      *
 * space check and the DLC / title-update installer.                          *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_FREESPACE_H_
#define XENIA_APP_PS5_XUI360_FREESPACE_H_

#include <cstdint>
#include <string>
#include <vector>

namespace xps360::xui::freespace {

// Free bytes on the drive that holds |path|, -1 if unknown. |total| (when
// given) = the drive's size, -1 if unknown. Runs the payload (~0.1-0.5 s,
// kept 3 s): call it off the frame thread.
int64_t FreeBytes(const std::string& path, int64_t* total = nullptr);

// "25.6 GB" in the console's own units (1 GB = 1,000,000,000 bytes, as PS5
// Settings > Storage counts), so the two numbers match.
std::string Text(int64_t bytes);

struct Drive {
  std::string name;  // "Console storage", "USB drive 1", "Extended storage 1"
  std::string path;  // "/data", "/mnt/usb0", "/mnt/ext0"
  int64_t free = 0, total = -1;
};
// The console storage and every connected USB / extended-storage drive.
std::vector<Drive> Drives();

}  // namespace xps360::xui::freespace

#endif  // XENIA_APP_PS5_XUI360_FREESPACE_H_
