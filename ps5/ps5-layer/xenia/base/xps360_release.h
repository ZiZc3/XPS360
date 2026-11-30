// XPS360 rel1: release mode (ps5_release_mode, defined in base/logging.cc).
//
// A release build (XPS360_RELEASE=1 tools/xps360-build.sh) turns it on by
// default; a dev build leaves it off. On, the developer / test hooks are off:
// the test files under /data/xps360 (pad.cmd, live.on, burst.on, live.burst,
// toast.test, hudshot.on, net_stall_test, uber.force, nullgpu) are not looked
// at, and app_ps5/xps360_main.cc (ApplyReleaseMode) forces the meters,
// profilers, self tests and statistics switches off after every settings
// file. ps5_release_mode = false in settings.toml brings every hook back.
// Bug clips (touchpad BUG, bug.now) and crash dumps stay on either way.
#ifndef XENIA_BASE_XPS360_RELEASE_H_
#define XENIA_BASE_XPS360_RELEASE_H_

#include "xenia/base/cvar.h"

DECLARE_bool(ps5_release_mode);

namespace xps360 {
// True when the developer / test hooks may run (not release mode).
inline bool DevHooks() { return !cvars::ps5_release_mode; }
}  // namespace xps360

#endif  // XENIA_BASE_XPS360_RELEASE_H_
