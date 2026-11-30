/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * DualSense input: the PS5 pad as the Xbox 360 controller in slot 1.        *
 * Reads scePadReadState (ScePadData) per guest poll; rumble through        *
 * scePadSetVibration (large = Xbox left/low motor, small = right/high).     *
 * XPS360 hapt: rumble goes through pad_feel_ps5.cc (HD haptics when on,     *
 * the plain motors otherwise), which also runs the adaptive triggers.       *
 * XPS360 ctrl: your button mapping (ps5_padmap / ps5_padmap_game) in the    *
 * game's driver; the dashboard's driver reads the pad as it is.             *
 * XPS360 mp: players 2-4 = the pads of the console's other signed-in users  *
 * (XPSemu's players_scan), each with the map, Guide and rumble of its own.  *
 ******************************************************************************
 */

#include "xenia/app_ps5/dualsense_input_ps5.h"
#include "xenia/app_ps5/pad_feel_ps5.h"  // XPS360 hapt

#include <algorithm>
#include <array>
#include <chrono>
#include <atomic>
#include <cstdlib>  // XPS360 ctrl
#include <cstring>
#include <map>  // XPS360 mp
#include <mutex>
#include <string>
#include <vector>  // XPS360 mp

#include <pthread.h>  // XPS360 mp (thread name)

#include <functional>
#include <thread>

#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/ui/virtual_key.h"

extern "C" {
int sceUserServiceInitialize(const void* params);
int sceUserServiceGetInitialUser(int32_t* user_id);
int scePadInit(void);
int scePadOpen(int32_t user_id, int32_t type, int32_t index, const void* param);
int scePadReadState(int32_t handle, void* data);
int scePadSetVibration(int32_t handle, const void* param);
// XPS360 ui9: players 2-4 (ps5_extra_pads).
int sceUserServiceGetLoginUserIdList(int32_t* list4);
int scePadClose(int32_t handle);
// XPS360 mp: XPSemu's second try for a user's pad; names; pad information.
int scePadGetHandle(int32_t user_id, int32_t type, int32_t index);
int sceUserServiceGetUserName(int32_t user_id, char* name, size_t size);
int scePadGetControllerInformation(int32_t handle, void* info);
// XPS360 mp: the DualShock 4 probe (PoorDS4's reader uses these in
// SceRemotePlay). Never bound for this app before: called only through
// BoundImport (as weak imports the console left them unbound).
int scePadIsDS4Connected(int32_t handle);
int scePadSetProcessPrivilege(int32_t on);
void __real_pthread_set_name_np(pthread_t thread, const char* name);
}
DECLARE_bool(ps5_extra_pads);  // kernel/xam/profile_manager.cc (patch ui9)
DEFINE_int32(ps5_pad_test_player, 0,
             "XPS360 mp: test aid. 2-4 = the PC's remote pad (pad.cmd) is that "
             "player (a second controller without one) and not player 1; its "
             "profile is never signed in. 0 = off.",
             "XPS360");
DEFINE_bool(ps5_ds4_probe, true,
            "XPS360 mp: a signed-in PS5 user whose controller never reads as "
            "connected (a DualShock 4: the PS5 hides it from PS5 apps) is "
            "looked at once: logged, other pad indexes tried, then (with "
            "ps5_ds4_privilege) the pad library's privilege.",
            "XPS360");
DEFINE_bool(ps5_ds4_privilege, true,
            "XPS360 mp: the DualShock 4 probe may ask the pad library for its "
            "privilege (as PoorDS4's reader does); undone if player 1's pad "
            "stops reading.",
            "XPS360");

std::atomic<uint16_t> xps360_pad_buttons{0};
// XPS360 6a: fingers on the touchpad (ScePadData touchData.touchNum @52). Touch
// is never given to the guest, so two fingers are the bug button no game can
// see (gpu/vulkan/xps360_bugrec.inc). The remote pad's bit 0x0400 (no Xbox
// button) stands for two fingers.
std::atomic<uint8_t> xps360_pad_touches{0};
// XPS360 6b: touchpad CLICK held (it is also the Xbox Back button; a long
// hold saves a bug clip, a short press stays Back for the game).
std::atomic<uint8_t> xps360_pad_touch_click{0};
// XPS360 remote pad (xps360_main.cc feeds it from /data/xps360/pad.cmd): the
// PC presses buttons / holds sticks, so tests run without anyone at the pad.
std::atomic<uint32_t> xps360_remote_active{0};
std::atomic<uint16_t> xps360_remote_buttons{0};
std::atomic<int16_t> xps360_remote_sticks[4];  // lx ly rx ry, Xbox units
std::atomic<uint8_t> xps360_remote_triggers[2];
// XPS360 ui4 (in-game Guide, xui360/game_overlay.cc): 0 = off (as before);
// 1 = the Guide is on: Options + touchpad held together (its open combo) is
// not given to the game; 2 = the Guide is open: the game gets a neutral pad.
std::atomic<uint32_t> xps360_guide_input{0};
// ui5: the Guide's "Press Back in Game": Back held until this steady ms.
std::atomic<int64_t> xps360_guide_back_until_ms{0};
static std::atomic<int32_t> xps360_pad_handle{-1};
static std::atomic<int32_t> xps360_pad_user{-1};  // ui5 (haptics)

// ui5: the pad's handle and user (the launcher's haptics / light bar).
int32_t XPS360PadHandle() { return xps360_pad_handle.load(std::memory_order_relaxed); }
int32_t XPS360PadUser() { return xps360_pad_user.load(std::memory_order_relaxed); }

// XPS360 mp: the players' pads. Slot 0 = the driver's own (the user who
// started the app); slots 1-3 = players 2-4, set by the watcher
// (ExtraPadsLoop) in the game process only.
namespace {
struct ExtraPad {
  std::atomic<int32_t> handle{-1};
  std::atomic<int32_t> user{-1};
  std::atomic<int> kind{0};  // xps360::pads::Kind
  uint32_t packet = 0;       // mutex: the game's packet number and last state
  xe::hid::X_INPUT_GAMEPAD last = {};
  std::string name;          // mutex: the PS5 user's name
  std::mutex mutex;
};
ExtraPad g_extra[4];  // [0]: kind / name / alt handle of player 1 only
// Player 1's pad as the DualShock 4 probe found it (-1: the driver's own).
std::atomic<int32_t> g_slot0_alt{-1};
// The slot whose pad drives the Guide, and until when it keeps it (ms).
std::atomic<int> g_ui_slot{0};
std::atomic<int64_t> g_ui_keep_ms{0};

int64_t SteadyMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
// XPS360 tpb2: Press Back in Game (a quick touchpad click, the Guide's row).
// Back stays held for the Guide's player until the GAME has read it on at
// least kBackMinReads of its polls AND for at least the asked time, then is
// let go on a later poll (a press and a release on separate packets). Was
// (tpb): held 150 ms by the clock only, whatever the game read. At most
// kBackMaxMs (xps360_guide_back_until_ms), so it never sticks.
constexpr int kBackMinReads = 3;
constexpr int64_t kBackMaxMs = 2000;
constexpr int kBackLogPresses = 8;  // the log: the first presses of a run
std::mutex g_back_mutex;            // the pulse below (rare: only while held)
int64_t g_back_start_ms = 0;        // when it was asked
int64_t g_back_min_until_ms = 0;    // held at least until then
int g_back_reads = 0;               // the game's reads that got Back
int g_back_press = 0;               // presses so far (the log)
int64_t g_back_last_read_ms = 0, g_back_max_gap_ms = 0;
const char* g_back_why = "";
// The import that is reading the pad (GetKeystroke reads through GetState).
thread_local const char* t_pad_read_via = "XamInputGetState";
// ps5_pad_test_player's slot (the PC's remote pad), else 0 (player 1).
int RemoteSlot() {
  const int p = cvars::ps5_pad_test_player;
  return p >= 2 && p <= 4 ? p - 1 : 0;
}
int SlotCount() { return cvars::ps5_extra_pads ? 4 : 1; }
int32_t SlotHandle(int slot) {
  if (slot == 0) {
    const int32_t alt = g_slot0_alt.load(std::memory_order_relaxed);
    return alt >= 0 ? alt : xps360_pad_handle.load(std::memory_order_relaxed);
  }
  return slot < SlotCount() ? g_extra[slot].handle.load(std::memory_order_relaxed) : -1;
}
bool ReadSlotRaw(int slot, uint8_t* data) {
  std::memset(data, 0, 128);
  const int32_t h = SlotHandle(slot);
  return h >= 0 && scePadReadState(h, data) >= 0 && data[76];
}
// XPS360 mp: an import the console may leave unbound. Every import is a GOT
// slot here (no PLT) and an unbound one stays 0 (a crash at rip 0 if
// called): its address read through a volatile, so the check is kept.
template <typename F>
F BoundImport(F f) {
  F volatile v = f;
  return v;
}
std::string UserName(int32_t user) {
  char name[40] = {};
  if (user < 0 || sceUserServiceGetUserName(user, name, sizeof(name) - 1) != 0) return {};
  return name;
}
// ScePadControllerInformation (PoorDS4's notes, fw 11.60): +0x0a connection
// type, +0x0b connected count, +0x0c connected, +0x10 device class.
std::string PadInfoText(int32_t handle) {
  alignas(16) uint8_t info[256] = {};
  const int r = scePadGetControllerInformation(handle, info);
  int32_t connected = 0, device_class = 0;
  std::memcpy(&connected, info + 0x0c, 4);
  std::memcpy(&device_class, info + 0x10, 4);
  std::string s = fmt::format("pad info {:08X}: connection type {}, count {}, connected {}, "
                              "class {}",
                              uint32_t(r), info[0x0a], info[0x0b], connected, device_class);
  if (auto is_ds4 = BoundImport(&scePadIsDS4Connected)) {
    s += fmt::format(", scePadIsDS4Connected {:08X}", uint32_t(is_ds4(handle)));
  } else {
    s += ", scePadIsDS4Connected not bound";
  }
  return s;
}
// A DualShock 4 when the console says so (fw 11.60 answers a positive
// handle-derived value, PoorDS4), else a DualSense.
int KindOf(int32_t handle) {
  auto is_ds4 = BoundImport(&scePadIsDS4Connected);
  if (handle >= 0 && is_ds4 && is_ds4(handle) > 0) {
    return xps360::pads::kDualShock4;
  }
  return xps360::pads::kDualSense;
}
const char* KindName(int kind) {
  switch (kind) {
    case xps360::pads::kDualShock4: return "DualShock 4";
    case xps360::pads::kTestPad: return "PC test pad";
    default: return "DualSense";
  }
}
}  // namespace

// XPS360 tpb2: hold the Xbox Back button for the Guide's player (see
// kBackMinReads): |min_ms| at least, |why| for the log.
void XPS360PressBackInGame(int min_ms, const char* why) {
  const int64_t now = SteadyMs();
  std::lock_guard<std::mutex> lock(g_back_mutex);
  if (xps360_guide_back_until_ms.load(std::memory_order_relaxed) && g_back_reads == 0 &&
      g_back_press <= kBackLogPresses) {
    XELOGW("XPS360 tpb2: the previous Back ({}) was not read by the game in {} ms",
           g_back_why, now - g_back_start_ms);
  }
  ++g_back_press;
  g_back_start_ms = now;
  g_back_min_until_ms = now + min_ms;
  g_back_reads = 0;
  g_back_last_read_ms = 0;
  g_back_max_gap_ms = 0;
  g_back_why = why;
  xps360_guide_back_until_ms.store(now + kBackMaxMs, std::memory_order_relaxed);
}

// ui5: the touchpad for the Guide's open gesture (XPSemu's quick menu): the
// click, fingers, the first finger's x (0-1919) and its id. ScePadData:
// touchData.touchNum @52, touch[0] {u16 x @60, u16 y @62, u8 id @64}. The
// remote pad's BACK (0x20) stands for a click.
// XPS360 mp: every player's touchpad; the Guide follows the pad that clicked
// (it keeps it while open and 1.5 s after a click - the Guide opens on the
// release), then player 1's again.
bool XPS360ReadTouchForUI(bool* click, int* touches, int* x, int* id) {
  const int n = SlotCount(), rslot = RemoteSlot();
  const bool remote_back = xps360_remote_active.load(std::memory_order_relaxed) &&
                           (xps360_remote_buttons.load(std::memory_order_relaxed) & 0x0020);
  alignas(16) uint8_t data[4][128];
  bool ok[4] = {}, clk[4] = {};
  for (int s = 0; s < n; ++s) {
    ok[s] = ReadSlotRaw(s, data[s]);
    uint32_t pad = 0;
    if (ok[s]) std::memcpy(&pad, data[s], 4);
    clk[s] = (pad & 0x00100000u) != 0 || (s == rslot && remote_back);
  }
  const int64_t now = SteadyMs();
  const int was = g_ui_slot.load(std::memory_order_relaxed);
  int slot = was < n ? was : 0;
  if (xps360_guide_input.load(std::memory_order_relaxed) >= 2 || clk[slot]) {
    g_ui_keep_ms.store(now + 1500, std::memory_order_relaxed);
  } else {
    int want = -1;
    for (int s = 0; s < n && want < 0; ++s) {
      if (clk[s]) want = s;
    }
    if (want >= 0) {
      slot = want;
      g_ui_keep_ms.store(now + 1500, std::memory_order_relaxed);
    } else if (now > g_ui_keep_ms.load(std::memory_order_relaxed)) {
      slot = 0;
    }
  }
  if (slot != was) {
    g_ui_slot.store(slot, std::memory_order_relaxed);
    XELOGI("XPS360 mp: the Guide follows player {}'s pad", slot + 1);
  }
  const uint8_t* d = data[slot];
  *click = clk[slot];
  *touches = ok[slot] ? d[52] : 0;
  *x = ok[slot] ? int(d[60] | (d[61] << 8)) : 0;
  *id = ok[slot] ? d[64] : 0;
  // Once: the tail of ScePadData (battery / device bytes, status corner).
  static std::atomic<bool> dumped{false};
  if (ok[0] && !dumped.exchange(true)) {
    std::string hex;
    for (int i = 64; i < 128; ++i) hex += fmt::format("{:02x}{}", data[0][i], (i & 7) == 7 ? " " : "");
    XELOGI("XPS360 ui5 pad data 64..127: {}", hex);
  }
  return ok[slot];
}

// XPS360 gkb: R2 (0-255) of the last XPS360ReadPadForUI (the game keyboard's
// Done). ScePadData analogButtons.r2 @9; the remote pad's RT too.
std::atomic<uint8_t> xps360_ui_right_trigger{0};

// ui4: the pad for the Guide itself (Xbox button bits + left stick, the
// remote pad included), read without the game.
// XPS360 mp: the pad of the player who opened the Guide (player 1's in the
// dashboard and when no other pad opened it).
bool XPS360ReadPadForUI(uint16_t* buttons, int16_t* lx, int16_t* ly) {
  const int slot = std::min(g_ui_slot.load(std::memory_order_relaxed), SlotCount() - 1);
  alignas(16) uint8_t data[128];
  bool ok = ReadSlotRaw(slot, data);
  uint16_t b = 0;
  if (ok) {
    uint32_t pad = 0;
    std::memcpy(&pad, data, 4);
    static constexpr struct {
      uint32_t pad;
      uint16_t xbox;
    } kMap[] = {{0x10, 0x0001}, {0x40, 0x0002}, {0x80, 0x0004}, {0x20, 0x0008},
                {0x08, 0x0010}, {0x00100000, 0x0020}, {0x02, 0x0040},
                {0x04, 0x0080}, {0x0400, 0x0100}, {0x0800, 0x0200},
                {0x4000, 0x1000}, {0x2000, 0x2000}, {0x8000, 0x4000},
                {0x1000, 0x8000}};
    for (const auto& m : kMap) {
      if (pad & m.pad) b |= m.xbox;
    }
    *lx = int16_t((int(data[4]) - 128) * 256);
    *ly = int16_t(-(int(data[5]) - 128) * 256);
  } else {
    *lx = *ly = 0;
  }
  uint8_t rt = ok ? data[9] : 0;  // XPS360 gkb
  if (xps360_remote_active.load(std::memory_order_relaxed) && slot == RemoteSlot()) {
    b |= xps360_remote_buttons.load(std::memory_order_relaxed) & ~uint16_t(0x0C00);
    if (int16_t v = xps360_remote_sticks[0].load()) *lx = v;
    if (int16_t v = xps360_remote_sticks[1].load()) *ly = v;
    rt = std::max(rt, xps360_remote_triggers[1].load());  // XPS360 gkb
    ok = true;
  }
  xps360_ui_right_trigger.store(rt, std::memory_order_relaxed);  // XPS360 gkb
  *buttons = b;
  return ok;
}

// ------------------------------------------------------------ XPS360 ctrl
// Your button mapping (dualsense_input_ps5.h): Settings > Controller in the
// dashboard writes these; the game's pad driver applies them.
DEFINE_string(ps5_padmap, "",
              "XPS360 ctrl: button mapping for all games (Settings > Controller): "
              "17 letters, one per Xbox input (A B X Y LB RB LT RT LS RS up down "
              "left right Back Start Guide), 'a' + the PS5 input (Cross Circle "
              "Square Triangle L1 R1 L2 R2 L3 R3 Options Create Touchpad up down "
              "left right), '-' none; then ':' flags (1 swap sticks, 2 invert "
              "right stick Y, 4 invert left stick Y). Empty = the standard layout.",
              "XPS360");
DEFINE_string(ps5_padmap_game, "",
              "XPS360 ctrl: this game's own button mapping (its toml; same text as "
              "ps5_padmap). Empty = Default (ps5_padmap).",
              "XPS360");

namespace xps360::padmap {
namespace {
// ScePadData button bits of each source (L2 / R2: their analog bytes).
constexpr uint32_t kSrcBit[kSrcCount] = {
    0x4000, 0x2000, 0x8000, 0x1000, 0x0400, 0x0800, 0x0100, 0x0200, 0x0002,
    0x0004, 0x0008, 0x0001, 0x00100000, 0x0010, 0x0040, 0x0080, 0x0020};
constexpr const char* kSrcName[kSrcCount + 1] = {
    "Cross", "Circle", "Square", "Triangle", "L1", "R1", "L2", "R2", "L3", "R3",
    "Options", "Create", "Touchpad", "D-pad up", "D-pad down", "D-pad left",
    "D-pad right", "None"};
constexpr const char* kSrcKey[kSrcCount + 1] = {
    "cross", "circle", "square", "triangle", "l1", "r1", "l2", "r2", "l3", "r3",
    "options", "create", "touchpad", "up", "down", "left", "right", "none"};
constexpr const char* kXbName[kXbCount] = {
    "A", "B", "X", "Y", "Left bumper", "Right bumper", "Left trigger",
    "Right trigger", "Left stick click", "Right stick click", "D-pad up",
    "D-pad down", "D-pad left", "D-pad right", "Back", "Start", "Guide"};
constexpr const char* kXbKey[kXbCount] = {
    "a", "b", "x", "y", "lb", "rb", "lt", "rt", "ls", "rs", "up", "down", "left",
    "right", "back", "start", "guide"};
constexpr int8_t kDefault[kXbCount] = {
    kCross, kCircle, kSquare, kTriangle, kL1, kR1, kL2, kR2, kL3, kR3,
    kUp, kDown, kLeft, kRight, kTouchpad, kOptions, kNone};
// The remote pad's Xbox bits (standard layout) as PS5 buttons.
constexpr struct {
  uint16_t xbox;
  uint32_t pad;
} kRemote[] = {{0x0001, 0x0010}, {0x0002, 0x0040}, {0x0004, 0x0080}, {0x0008, 0x0020},
               {0x0010, 0x0008}, {0x0020, 0x00100000}, {0x0040, 0x0002},
               {0x0080, 0x0004}, {0x0100, 0x0400}, {0x0200, 0x0800},
               {0x1000, 0x4000}, {0x2000, 0x2000}, {0x4000, 0x8000}, {0x8000, 0x1000}};
}  // namespace

Map Default() {
  Map m;
  for (int x = 0; x < kXbCount; ++x) m.src[x] = kDefault[x];
  m.flags = 0;
  return m;
}

bool Parse(const std::string& text, Map* m) {
  *m = Default();
  if (text.empty()) return true;
  if (text.size() < size_t(kXbCount)) return false;
  Map t = Default();
  for (int x = 0; x < kXbCount; ++x) {
    const char c = text[x];
    if (c == '-') {
      t.src[x] = kNone;
    } else if (c >= 'a' && c < 'a' + kSrcCount) {
      t.src[x] = int8_t(c - 'a');
    } else {
      return false;
    }
  }
  size_t at = kXbCount;
  if (at < text.size() && text[at] == ':') {
    t.flags = std::atoi(text.c_str() + at + 1) & (kSwapSticks | kInvertRY | kInvertLY);
  }
  *m = t;
  return true;
}

std::string Format(const Map& m) {
  std::string s;
  for (int x = 0; x < kXbCount; ++x) {
    s += m.src[x] >= 0 && m.src[x] < kSrcCount ? char('a' + m.src[x]) : '-';
  }
  return s + ":" + std::to_string(m.flags);
}

bool Same(const Map& a, const Map& b) {
  return a.flags == b.flags && std::memcmp(a.src, b.src, sizeof(a.src)) == 0;
}

bool IsDefault(const Map& m) { return Same(m, Default()); }

void Set(Map* m, int xb, int src) {
  if (xb < 0 || xb >= kXbCount || src < 0 || src > kNone) return;
  if (src != kNone) {
    for (int x = 0; x < kXbCount; ++x) {
      if (x != xb && m->src[x] == src) m->src[x] = m->src[xb];
    }
  }
  m->src[xb] = int8_t(src);
}

const char* SrcName(int src) { return src >= 0 && src <= kNone ? kSrcName[src] : "None"; }
const char* XbName(int xb) { return xb >= 0 && xb < kXbCount ? kXbName[xb] : ""; }

std::string Describe(const Map& m) {
  std::string s;
  for (int x = 0; x < kXbCount; ++x) {
    s += std::string(kXbKey[x]) + "=" + kSrcKey[std::clamp(int(m.src[x]), 0, int(kNone))] + " ";
  }
  s += std::string("| swap sticks ") + (m.flags & kSwapSticks ? "on" : "off") +
       ", invert right stick " + (m.flags & kInvertRY ? "on" : "off") +
       ", invert left stick " + (m.flags & kInvertLY ? "on" : "off");
  return s;
}

namespace {
// Raw buttons + triggers of a ScePadData, with the remote pad's.
void RawWithRemote(const uint8_t* d, uint32_t* pad, uint8_t* l2, uint8_t* r2) {
  std::memcpy(pad, d, 4);
  *l2 = d[8];
  *r2 = d[9];
  if (xps360_remote_active.load(std::memory_order_relaxed)) {
    const uint16_t rb = xps360_remote_buttons.load(std::memory_order_relaxed);
    for (const auto& r : kRemote) {
      if (rb & r.xbox) *pad |= r.pad;
    }
    *l2 = std::max(*l2, xps360_remote_triggers[0].load(std::memory_order_relaxed));
    *r2 = std::max(*r2, xps360_remote_triggers[1].load(std::memory_order_relaxed));
  }
}
// How far a source is pressed, 0..255.
int Level(int src, uint32_t pad, uint8_t l2, uint8_t r2) {
  if (src == kL2) return l2;
  if (src == kR2) return r2;
  return src >= 0 && src < kSrcCount && (pad & kSrcBit[src]) ? 255 : 0;
}
}  // namespace

int PressedSource(const uint8_t* d) {
  uint32_t pad;
  uint8_t l2, r2;
  RawWithRemote(d, &pad, &l2, &r2);
  for (int s = 0; s < kSrcCount; ++s) {
    if (Level(s, pad, l2, r2) > 153) return s;
  }
  return -1;
}

uint32_t LiveInputs(const Map& m, const uint8_t* d) {
  uint32_t pad;
  uint8_t l2, r2;
  RawWithRemote(d, &pad, &l2, &r2);
  uint32_t out = 0;
  for (int x = 0; x < kXbCount; ++x) {
    if (Level(m.src[x], pad, l2, r2) > 64) out |= 1u << x;
  }
  return out;
}
}  // namespace xps360::padmap

namespace xe {
namespace hid {
namespace ps5 {

namespace {
// ScePadData: buttons u32 @0, sticks u8 @4..7 (LX LY RX RY), L2/R2 u8 @8/9,
// connected bool @76.
constexpr size_t kPadDataSize = 128;
constexpr size_t kConnectedOffset = 76;
constexpr size_t kTouchNumOffset = 52;  // XPS360 6a: touchData.touchNum

struct ButtonMap {
  uint32_t pad;
  uint16_t xbox;
};
// PS5 pad button bits -> X_INPUT_GAMEPAD_* (Cross = A, Circle = B,
// Square = X, Triangle = Y, Create = Back, Options = Start).
constexpr ButtonMap kButtons[] = {
    {0x00000010, X_INPUT_GAMEPAD_DPAD_UP},
    {0x00000040, X_INPUT_GAMEPAD_DPAD_DOWN},
    {0x00000080, X_INPUT_GAMEPAD_DPAD_LEFT},
    {0x00000020, X_INPUT_GAMEPAD_DPAD_RIGHT},
    {0x00000008, X_INPUT_GAMEPAD_START},
    {0x00100000, X_INPUT_GAMEPAD_BACK},  // touchpad click (Create is the system's)
    {0x00000002, X_INPUT_GAMEPAD_LEFT_THUMB},
    {0x00000004, X_INPUT_GAMEPAD_RIGHT_THUMB},
    {0x00000400, X_INPUT_GAMEPAD_LEFT_SHOULDER},
    {0x00000800, X_INPUT_GAMEPAD_RIGHT_SHOULDER},
    {0x00004000, X_INPUT_GAMEPAD_A},
    {0x00002000, X_INPUT_GAMEPAD_B},
    {0x00008000, X_INPUT_GAMEPAD_X},
    {0x00001000, X_INPUT_GAMEPAD_Y},
};

// 0..255 (128 = centre) -> -32768..32767; |invert| for Y (PS down = Xbox -).
int16_t Axis(uint8_t value, bool invert) {
  int v = (int(value) - 128) * 256 + (value > 128 ? int(value) - 128 : 0);
  if (invert) v = -v - 1;
  return int16_t(std::clamp(v, -32768, 32767));
}

// XPS360 ctrl: the Xbox buttons, triggers and sticks through a button map
// (|pad| / |l2| / |r2| = the PS5 inputs; the sticks in |g| are swapped /
// inverted as the map says).
constexpr uint16_t kXbBit[xps360::padmap::kXbCount] = {
    X_INPUT_GAMEPAD_A,          X_INPUT_GAMEPAD_B,
    X_INPUT_GAMEPAD_X,          X_INPUT_GAMEPAD_Y,
    X_INPUT_GAMEPAD_LEFT_SHOULDER, X_INPUT_GAMEPAD_RIGHT_SHOULDER,
    0,                          0,  // LT / RT: analog
    X_INPUT_GAMEPAD_LEFT_THUMB, X_INPUT_GAMEPAD_RIGHT_THUMB,
    X_INPUT_GAMEPAD_DPAD_UP,    X_INPUT_GAMEPAD_DPAD_DOWN,
    X_INPUT_GAMEPAD_DPAD_LEFT,  X_INPUT_GAMEPAD_DPAD_RIGHT,
    X_INPUT_GAMEPAD_BACK,       X_INPUT_GAMEPAD_START,
    X_INPUT_GAMEPAD_GUIDE};
constexpr uint32_t kMapSrcBit[xps360::padmap::kSrcCount] = {
    0x4000, 0x2000, 0x8000, 0x1000, 0x0400, 0x0800, 0x0100, 0x0200, 0x0002,
    0x0004, 0x0008, 0x0001, 0x00100000, 0x0010, 0x0040, 0x0080, 0x0020};
void ApplyMap(const xps360::padmap::Map& m, uint32_t pad, uint8_t l2, uint8_t r2,
              X_INPUT_GAMEPAD* g) {
  using namespace xps360::padmap;
  uint16_t buttons = 0;
  for (int x = 0; x < kXbCount; ++x) {
    const int s = m.src[x];
    const int level = s == kL2   ? l2
                      : s == kR2 ? r2
                      : s >= 0 && s < kSrcCount && (pad & kMapSrcBit[s]) ? 255
                                                                         : 0;
    if (x == kLT) {
      g->left_trigger = uint8_t(level);
    } else if (x == kRT) {
      g->right_trigger = uint8_t(level);
    } else if (level > 64) {
      buttons |= kXbBit[x];
    }
  }
  g->buttons = buttons;
  if (m.flags & kSwapSticks) {
    std::swap(g->thumb_lx, g->thumb_rx);
    std::swap(g->thumb_ly, g->thumb_ry);
  }
  auto inv = [](int16_t v) { return int16_t(-int(v) - 1); };
  if (m.flags & kInvertLY) g->thumb_ly = inv(int16_t(g->thumb_ly));
  if (m.flags & kInvertRY) g->thumb_ry = inv(int16_t(g->thumb_ry));
}

}  // namespace

// XPS360 mp: players 2-4 - the pads of the other PS5 users signed in on the
// console (one controller per user; XPSemu's players_scan). A user's pad
// gets a player slot (1-3) when it first reads connected: the slot that user
// had before if it is free, else the next free one. A user keeps the slot
// while signed in; the pad going off / on is the 360's unplug / plug (its
// connected byte; Edge tells the game). Off (ps5_extra_pads false): slots 1-3
// are not connected, as before.
namespace {
bool HandleConnected(int32_t h, uint8_t* data) {
  std::memset(data, 0, kPadDataSize);
  return h >= 0 && scePadReadState(h, data) >= 0 && data[kConnectedOffset];
}

// What the game got for player 2-4 (logged the first time and on a change:
// XInputGetState(1-3) reaches this driver). 0 never asked, 1 no pad, 2 pad.
std::atomic<uint8_t> g_read_seen[4];
void NoteRead(int slot, bool connected) {
  const uint8_t v = connected ? 2 : 1;
  if (g_read_seen[slot].exchange(v, std::memory_order_relaxed) != v) {
    XELOGI("XPS360 mp: the game reads player {}: {}", slot + 1,
           connected ? "pad connected" : "no pad (not connected)");
  }
}

// The DualShock 4 probe: a signed-in user whose pad never read connected.
// What the console says about it, then other ways to it (PoorDS4's reader:
// scePadGetHandle / scePadOpen over the pad indexes, the library's
// privilege). Returns a handle that reads connected, or -1; handles opened
// here and not used are closed.
int32_t Ds4Probe(int32_t user, int32_t handle) {
  alignas(16) uint8_t data[kPadDataSize];
  XELOGI("XPS360 mp: DS4 probe: PS5 user {:08X} ({}) is signed in, its pad (handle "
         "{:08X}) never read connected; {}",
         uint32_t(user), UserName(user), uint32_t(handle),
         handle >= 0 ? PadInfoText(handle) : std::string("no handle"));
  struct Cand {
    int32_t h;
    bool opened;
    const char* how;
    int index;
  };
  std::vector<Cand> cands;
  auto known = [&](int32_t h) {
    for (const Cand& c : cands) {
      if (c.h == h) return true;
    }
    return false;
  };
  if (handle >= 0) cands.push_back({handle, false, "scePadOpen", 0});
  for (int i = 0; i < 4; ++i) {
    const int32_t h = scePadGetHandle(user, 0, i);
    XELOGI("XPS360 mp: DS4 probe: scePadGetHandle(user, 0, {}) = {:08X}", i, uint32_t(h));
    if (h >= 0 && !known(h)) cands.push_back({h, false, "scePadGetHandle", i});
  }
  for (int i = 1; i < 4; ++i) {
    const int32_t h = scePadOpen(user, 0, i, nullptr);
    XELOGI("XPS360 mp: DS4 probe: scePadOpen(user, 0, {}) = {:08X}", i, uint32_t(h));
    if (h >= 0 && !known(h)) {
      cands.push_back({h, true, "scePadOpen", i});
    } else if (h >= 0 && h != handle) {
      scePadClose(h);
    }
  }
  auto try_all = [&](const char* when) -> int32_t {
    for (const Cand& c : cands) {
      std::memset(data, 0, sizeof(data));
      const int r = scePadReadState(c.h, data);
      uint32_t b = 0;
      std::memcpy(&b, data, 4);
      XELOGI("XPS360 mp: DS4 probe ({}): {} index {} handle {:08X}: read {:08X}, "
             "connected {}, buttons {:08X}, sticks {} {} {} {}; {}",
             when, c.how, c.index, uint32_t(c.h), uint32_t(r), data[kConnectedOffset], b,
             data[4], data[5], data[6], data[7], PadInfoText(c.h));
      if (r >= 0 && data[kConnectedOffset]) return c.h;
    }
    return -1;
  };
  int32_t found = try_all("as opened");
  if (found < 0 && cvars::ps5_ds4_privilege) {
    auto set_privilege = BoundImport(&scePadSetProcessPrivilege);
    if (!set_privilege) {
      XELOGI("XPS360 mp: DS4 probe: scePadSetProcessPrivilege is not bound for this "
             "app - nothing more to try");
    } else {
      const bool p1_before = ReadSlotRaw(0, data);
      const int r = set_privilege(1);
      XELOGI("XPS360 mp: DS4 probe: scePadSetProcessPrivilege(1) = {:08X}", uint32_t(r));
      std::this_thread::sleep_for(std::chrono::milliseconds(300));
      found = try_all("with privilege");
      const bool p1_after = ReadSlotRaw(0, data);
      if (found < 0 || (p1_before && !p1_after)) {
        const int r0 = set_privilege(0);
        XELOGI("XPS360 mp: DS4 probe: privilege given back ({}): {:08X}",
               found < 0 ? "no pad found" : "player 1's pad stopped reading",
               uint32_t(r0));
        if (p1_before && !p1_after) found = -1;
      }
    }
  }
  for (const Cand& c : cands) {
    if (c.opened && c.h != found) scePadClose(c.h);
  }
  if (found >= 0) {
    XELOGI("XPS360 mp: DS4 probe: PS5 user {:08X}'s pad reads through handle {:08X} - "
           "it plays", uint32_t(user), uint32_t(found));
  } else {
    XELOGI("XPS360 mp: DS4 probe: PS5 user {:08X}'s pad gives a PS5 app no data (a "
           "DualShock 4 needs PoorDS4 loaded first; or the pad is off)", uint32_t(user));
  }
  return found;
}

struct UserPad {
  int32_t handle = -1;
  int slot = -1;  // 1-3 once its pad came
  int kind = xps360::pads::kNoPad;
  int64_t since = 0;
  bool ever = false, was = false, probed = false, open_logged = false;
};

void AssignSlot(int s, int32_t user, int32_t h, int kind, const std::string& name) {
  {
    std::lock_guard<std::mutex> lock(g_extra[s].mutex);
    g_extra[s].name = name;
  }
  g_extra[s].kind.store(kind);
  g_extra[s].user.store(user);
  g_extra[s].handle.store(h);
  xps360::padfeel::NotePad(s, user, h);  // XPS360 hapt
}

void ReleaseSlot(int s) {
  const int32_t h = g_extra[s].handle.exchange(-1);
  g_extra[s].user.store(-1);
  g_extra[s].kind.store(xps360::pads::kNoPad);
  {
    std::lock_guard<std::mutex> lock(g_extra[s].mutex);
    g_extra[s].name.clear();
  }
  xps360::padfeel::NotePad(s, -1, -1);  // XPS360 hapt
  if (h >= 0) scePadClose(h);
}

bool SlotFree(int s) {
  return g_extra[s].handle.load() < 0 && g_extra[s].kind.load() == xps360::pads::kNoPad;
}
}  // namespace

// Every second: the console's signed-in users -> players; |on_connect|(slot)
// when a pad takes a slot (its profile signs in).
void ExtraPadsLoop(std::function<void(int)> on_connect) {
  int32_t initial = -1;
  sceUserServiceGetInitialUser(&initial);
  std::map<int32_t, UserPad> users;
  std::map<int32_t, int> had_slot;  // a user who comes back gets their slot
  const int vslot = RemoteSlot();
  if (vslot > 0) {
    AssignSlot(vslot, -2, -1, xps360::pads::kTestPad, "PC test pad");
    XELOGI("XPS360 mp: player {} = the PC's remote pad (ps5_pad_test_player)", vslot + 1);
    if (on_connect) on_connect(vslot);
  }
  {
    std::lock_guard<std::mutex> lock(g_extra[0].mutex);
    g_extra[0].name = UserName(initial);
  }
  UserPad p1;
  p1.since = SteadyMs();
  std::string last_summary;
  alignas(16) uint8_t data[kPadDataSize];
  for (;;) {
    const int64_t now = SteadyMs();
    // Player 1 (the driver's own pad): its kind; the probe if it never reads.
    {
      const bool c = ReadSlotRaw(0, data);
      if (c && !p1.ever) {
        p1.ever = true;
        const int k = KindOf(SlotHandle(0));
        g_extra[0].kind.store(k);
        XELOGI("XPS360 mp: player 1 = PS5 user {:08X} ({}), {} (handle {:08X}); {}",
               uint32_t(initial), UserName(initial), KindName(k), uint32_t(SlotHandle(0)),
               PadInfoText(SlotHandle(0)));
      } else if (p1.ever && c != p1.was) {
        XELOGI("XPS360 mp: player 1's controller {}", c ? "is back" : "went off");
        if (c) xps360::padfeel::LightAgain(0);  // XPS360 nt: its colour again
      }
      p1.was = c;
      if (!c && !p1.ever && !p1.probed && now - p1.since >= 3000 &&
          cvars::ps5_ds4_probe && xps360_pad_handle.load() >= 0) {
        p1.probed = true;
        const int32_t alt = Ds4Probe(initial, xps360_pad_handle.load());
        if (alt >= 0 && alt != xps360_pad_handle.load()) {
          g_slot0_alt.store(alt);
          xps360::padfeel::NotePad(0, initial, alt);
        }
      }
    }
    int32_t list[4] = {-1, -1, -1, -1};
    if (sceUserServiceGetLoginUserIdList(list) == 0) {
      // Signed out: the slot is free again.
      for (auto it = users.begin(); it != users.end();) {
        bool still = false;
        for (int32_t v : list) still |= v == it->first;
        if (still) {
          ++it;
          continue;
        }
        if (it->second.slot > 0) {
          had_slot[it->first] = it->second.slot;
          ReleaseSlot(it->second.slot);
          XELOGI("XPS360 mp: player {} gone (PS5 user {:08X} signed out)",
                 it->second.slot + 1, uint32_t(it->first));
        } else {
          if (it->second.handle >= 0) scePadClose(it->second.handle);
          XELOGI("XPS360 mp: PS5 user {:08X} signed out", uint32_t(it->first));
        }
        it = users.erase(it);
      }
      for (int32_t u : list) {
        if (u < 0 || u == initial) continue;
        auto [it, fresh] = users.try_emplace(u);
        UserPad& up = it->second;
        if (fresh) {
          up.since = now;
          XELOGI("XPS360 mp: PS5 user {:08X} ({}) is signed in", uint32_t(u), UserName(u));
        }
        if (up.handle < 0) {
          const int32_t opened = scePadOpen(u, 0, 0, nullptr);
          up.handle = opened >= 0 ? opened : scePadGetHandle(u, 0, 0);
          if (!up.open_logged || up.handle >= 0) {
            up.open_logged = true;
            XELOGI("XPS360 mp: PS5 user {:08X}: scePadOpen {:08X}, pad handle {:08X}",
                   uint32_t(u), uint32_t(opened), uint32_t(up.handle));
          }
          if (up.handle < 0) continue;  // tried again next second
        }
        const bool c = HandleConnected(up.handle, data);
        if (c && up.slot < 0) {
          int s = -1;
          auto hs = had_slot.find(u);
          if (hs != had_slot.end() && SlotFree(hs->second)) s = hs->second;
          for (int k = 1; k < 4 && s < 0; ++k) {
            if (SlotFree(k)) s = k;
          }
          if (s > 0) {
            if (up.kind == xps360::pads::kNoPad) up.kind = KindOf(up.handle);
            AssignSlot(s, u, up.handle, up.kind, UserName(u));
            up.slot = s;
            XELOGI("XPS360 mp: player {} = PS5 user {:08X} ({}), {} (handle {:08X}); {}",
                   s + 1, uint32_t(u), UserName(u), KindName(up.kind),
                   uint32_t(up.handle), PadInfoText(up.handle));
            if (on_connect) on_connect(s);
          } else if (!up.ever) {
            XELOGI("XPS360 mp: PS5 user {:08X}'s pad is on, but players 2-4 are taken",
                   uint32_t(u));
          }
        }
        if (up.slot > 0 && up.ever && c != up.was) {
          XELOGI("XPS360 mp: player {}'s controller {}", up.slot + 1,
                 c ? "is back" : "went off (the game sees it unplugged)");
          if (c) xps360::padfeel::LightAgain(up.slot);  // XPS360 nt
        }
        up.ever |= c;
        up.was = c;
        if (!c && !up.ever && !up.probed && now - up.since >= 3000 &&
            cvars::ps5_ds4_probe) {
          up.probed = true;
          const int32_t alt = Ds4Probe(u, up.handle);
          if (alt >= 0) {
            up.handle = alt;  // read connected next second: it takes a slot
            up.kind = xps360::pads::kDualShock4;
          }
        }
      }
    }
    // A line whenever who is who changes.
    std::string summary;
    for (int s = 0; s < SlotCount(); ++s) {
      const std::string d = xps360::pads::Describe(s);
      summary += fmt::format("{}P{} {}", s ? " | " : "", s + 1, d.empty() ? "-" : d);
    }
    if (summary != last_summary) {
      last_summary = summary;
      XELOGI("XPS360 mp: players: {}", summary);
    }
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }
}

DualSenseInputDriver::DualSenseInputDriver(xe::ui::Window* window,
                                           size_t window_z_order)
    : InputDriver(window, window_z_order) {}

DualSenseInputDriver::~DualSenseInputDriver() = default;

X_STATUS DualSenseInputDriver::Setup() {
  sceUserServiceInitialize(nullptr);
  int32_t user = -1;
  sceUserServiceGetInitialUser(&user);
  scePadInit();
  handle_ = scePadOpen(user, 0, 0, nullptr);
  if (handle_ >= 0) xps360_pad_handle.store(handle_);  // ui4 (Guide)
  xps360_pad_user.store(user);  // ui5
  XELOGI("DualSense: user {:08X}, pad handle {:08X}", uint32_t(user),
         uint32_t(handle_));
  // XPS360 hapt: HD haptics + adaptive triggers (the watcher also clears a
  // game's triggers in the dashboard).
  if (handle_ >= 0) xps360::padfeel::NotePad(0, user, handle_);
  xps360::padfeel::Start();
  return X_STATUS_SUCCESS;
}

// XPS360 ctrl: the game's map - its own (ps5_padmap_game) over the one for
// all games (ps5_padmap), read once (the game's settings are loaded by the
// first poll).
void DualSenseInputDriver::LoadButtonMap() {
  const std::string game = cvars::ps5_padmap_game, all = cvars::ps5_padmap;
  const bool own = !game.empty();
  xps360::padmap::Map m;
  if (!xps360::padmap::Parse(own ? game : all, &m)) {
    XELOGW("XPS360 ctrl: button map '{}' not understood - the standard layout",
           own ? game : all);
  }
  map_ = m;
  map_on_ = !xps360::padmap::IsDefault(m);
  create_mapped_ = false;
  for (int x = 0; x < xps360::padmap::kXbCount; ++x) {
    create_mapped_ |= m.src[x] == xps360::padmap::kCreate;
  }
  XELOGI("XPS360 ctrl: button map {} ({}): {}", map_on_ ? "ON" : "standard",
         own ? "this game's own" : "all games", xps360::padmap::Describe(m));
}

bool DualSenseInputDriver::Read(uint8_t* data) {
  // XPS360 mp: player 1's pad as the DualShock 4 probe found it, if it did.
  const int32_t alt = g_slot0_alt.load(std::memory_order_relaxed);
  const int32_t h = alt >= 0 ? alt : handle_;
  if (h < 0) return false;
  std::memset(data, 0, kPadDataSize);
  if (scePadReadState(h, data) < 0) return false;
  return data[kConnectedOffset] != 0;
}

X_RESULT DualSenseInputDriver::GetCapabilities(uint32_t user_index,
                                               uint32_t flags,
                                               X_INPUT_CAPABILITIES* out_caps) {
  // XPS360 mp: players 2-4 while their pad is on (the test pad while the PC
  // drives it).
  if (user_index > 3) return X_ERROR_DEVICE_NOT_CONNECTED;
  const int slot = int(user_index);
  if (slot == 0) {
    if (handle_ < 0 && g_slot0_alt.load(std::memory_order_relaxed) < 0) {
      return X_ERROR_DEVICE_NOT_CONNECTED;
    }
  } else {
    if (slot >= SlotCount()) return X_ERROR_DEVICE_NOT_CONNECTED;
    const bool test = slot == RemoteSlot() && xps360_remote_active.load(std::memory_order_relaxed);
    alignas(16) uint8_t data[kPadDataSize];
    if (!test && !ReadSlotRaw(slot, data)) return X_ERROR_DEVICE_NOT_CONNECTED;
  }
  std::memset(out_caps, 0, sizeof(*out_caps));
  out_caps->type = 0x01;      // XINPUT_DEVTYPE_GAMEPAD
  out_caps->sub_type = 0x01;  // XINPUT_DEVSUBTYPE_GAMEPAD
  out_caps->gamepad.buttons = 0xF3FF;
  out_caps->gamepad.left_trigger = 0xFF;
  out_caps->gamepad.right_trigger = 0xFF;
  out_caps->gamepad.thumb_lx = int16_t(-64);
  out_caps->gamepad.thumb_ly = int16_t(-64);
  out_caps->gamepad.thumb_rx = int16_t(-64);
  out_caps->gamepad.thumb_ry = int16_t(-64);
  out_caps->vibration.left_motor_speed = 0xFFFF;
  out_caps->vibration.right_motor_speed = 0xFFFF;
  return X_ERROR_SUCCESS;
}

X_RESULT DualSenseInputDriver::GetState(uint32_t user_index,
                                        X_INPUT_STATE* out_state) {
  // XPS360 mp: players 2-4 go the same way as player 1 - the button map, the
  // Guide's buttons, Press Back in Game for the Guide's player (off: one
  // relaxed load, as before).
  if (user_index > 3 || (user_index != 0 && !cvars::ps5_extra_pads)) {
    return X_ERROR_DEVICE_NOT_CONNECTED;
  }
  const int slot = int(user_index);
  alignas(16) uint8_t data[kPadDataSize];
  const bool remote =
      xps360_remote_active.load(std::memory_order_relaxed) != 0 && slot == RemoteSlot();
  if (!(slot == 0 ? Read(data) : ReadSlotRaw(slot, data))) {
    if (slot != 0) NoteRead(slot, remote);
    if (!remote) return X_ERROR_DEVICE_NOT_CONNECTED;
    std::memset(data, 0, sizeof(data));
    data[4] = data[5] = data[6] = data[7] = 0x80;  // sticks centered
  } else if (slot != 0) {
    NoteRead(slot, true);
  }
  uint32_t pad_buttons;
  std::memcpy(&pad_buttons, data, 4);
  uint16_t buttons = 0;
  for (const auto& b : kButtons) {
    if (pad_buttons & b.pad) buttons |= b.xbox;
  }
  uint8_t touches = data[kTouchNumOffset];  // XPS360 6a
  if (remote) {
    const uint16_t remote_buttons =
        xps360_remote_buttons.load(std::memory_order_relaxed);
    buttons |= remote_buttons & ~uint16_t(0x0C00);
    if (remote_buttons & 0x0400) touches = 2;
  }
  if (slot == 0) {  // XPS360 mp: the app's own touch / shortcuts: player 1's
    xps360_pad_touches.store(touches, std::memory_order_relaxed);
    xps360_pad_touch_click.store((pad_buttons & 0x00100000u) ? 1 : 0,
                                 std::memory_order_relaxed);  // XPS360 6b
  }
  X_INPUT_GAMEPAD gamepad = {};
  gamepad.buttons = buttons;
  // XPS360: the app's own pad shortcuts (L3+R3 = screenshot) read this.
  if (slot == 0) xps360_pad_buttons.store(buttons, std::memory_order_relaxed);
  gamepad.left_trigger = data[8];
  gamepad.right_trigger = data[9];
  gamepad.thumb_lx = Axis(data[4], false);
  gamepad.thumb_ly = Axis(data[5], true);
  gamepad.thumb_rx = Axis(data[6], false);
  gamepad.thumb_ry = Axis(data[7], true);
  if (remote) {
    if (int16_t v = xps360_remote_sticks[0].load()) gamepad.thumb_lx = v;
    if (int16_t v = xps360_remote_sticks[1].load()) gamepad.thumb_ly = v;
    if (int16_t v = xps360_remote_sticks[2].load()) gamepad.thumb_rx = v;
    if (int16_t v = xps360_remote_sticks[3].load()) gamepad.thumb_ry = v;
    if (uint8_t v = xps360_remote_triggers[0].load()) gamepad.left_trigger = v;
    if (uint8_t v = xps360_remote_triggers[1].load()) gamepad.right_trigger = v;
  }
  // XPS360 ctrl: your button mapping (the game's driver; the standard layout
  // = nothing here). The remote pad's buttons count as the PS5 buttons at
  // their standard places.
  bool mapped = false;
  if (use_map_) {
    std::call_once(map_once_, [this] { LoadButtonMap(); });
    mapped = map_on_;
  }
  if (mapped) {
    uint32_t raw = pad_buttons;
    uint8_t l2 = data[8], r2 = data[9];
    const uint16_t rb = remote ? xps360_remote_buttons.load(std::memory_order_relaxed) : 0;
    if (remote) {
      const xps360::padmap::Map std_map = xps360::padmap::Default();
      for (int x = 0; x < xps360::padmap::kXbCount; ++x) {
        // Xbox bit at its standard place -> that place's PS5 button.
        const int s = std_map.src[x];
        if (kXbBit[x] && (rb & kXbBit[x] & ~0x0C00) && s >= 0 &&
            s < xps360::padmap::kSrcCount) {
          raw |= kMapSrcBit[s];
        }
      }
      l2 = std::max(l2, xps360_remote_triggers[0].load(std::memory_order_relaxed));
      r2 = std::max(r2, xps360_remote_triggers[1].load(std::memory_order_relaxed));
    }
    const bool guide_on = xps360_guide_input.load(std::memory_order_relaxed) == 1;
    // ui5: with the Guide on, the touchpad click opens it (not the game's).
    if (guide_on && (pad_buttons & 0x00100000u) && !(rb & 0x20)) raw &= ~0x00100000u;
    const uint16_t standard = buttons;  // the standard layout, for the log
    ApplyMap(map_, raw, l2, r2, &gamepad);
    if (guide_on && (pad_buttons & 0x00000001u) && !create_mapped_) {
      gamepad.buttons = uint16_t(uint16_t(gamepad.buttons) | X_INPUT_GAMEPAD_BACK);
    }
    // The first presses, as the game gets them (proof the map is used).
    if (slot == 0 && map_log_ < 16 && standard != map_last_standard_) {
      map_last_standard_ = standard;
      if (standard) {
        ++map_log_;
        XELOGI("XPS360 ctrl: pressed {:04X} (standard layout) -> game gets {:04X}",
               standard, uint16_t(gamepad.buttons));
      }
    }
  }
  // XPS360 ui4: the Guide (off = 0: one relaxed load per poll, nothing else).
  if (const uint32_t guide = xps360_guide_input.load(std::memory_order_relaxed)) {
    if (guide >= 2) {
      gamepad = X_INPUT_GAMEPAD{};  // open: the game sees an idle pad
    } else if (!mapped) {  // XPS360 ctrl: mapped = done above
      // ui5: the touchpad click opens the Guide (XPSemu's quick menu), so it
      // is not the game's Back; Create is (when the system passes it on).
      uint16_t b = uint16_t(gamepad.buttons);
      if ((pad_buttons & 0x00100000u) &&
          !(remote && (xps360_remote_buttons.load(std::memory_order_relaxed) & 0x20))) {
        b = uint16_t(b & ~X_INPUT_GAMEPAD_BACK);
      }
      if (pad_buttons & 0x00000001u) {
        b |= X_INPUT_GAMEPAD_BACK;
        static bool told = false;
        if (!told) {
          told = true;
          XELOGI("XPS360 ui5: Create button seen - it is the game's Back");
        }
      }
      gamepad.buttons = b;
    }
  }
  // XPS360 mp: Press Back in Game - the pad of the player who opened the Guide.
  // XPS360 tpb2: held until the game has read it (kBackMinReads) and the
  // asked time is over; the first read of a press is logged below.
  int back_press = 0;  // > 0: this read is the press's first (the log)
  int64_t back_after_ms = 0;
  const char* back_why = "";
  if (xps360_guide_back_until_ms.load(std::memory_order_relaxed) &&
      slot == std::min(g_ui_slot.load(std::memory_order_relaxed), SlotCount() - 1)) {
    const int64_t now_ms = SteadyMs();
    std::lock_guard<std::mutex> lock(g_back_mutex);
    const int64_t until = xps360_guide_back_until_ms.load(std::memory_order_relaxed);
    if (until && now_ms < until &&
        (g_back_reads < kBackMinReads || now_ms < g_back_min_until_ms)) {
      gamepad.buttons = uint16_t(uint16_t(gamepad.buttons) | X_INPUT_GAMEPAD_BACK);
      if (g_back_reads) {
        g_back_max_gap_ms = std::max(g_back_max_gap_ms, now_ms - g_back_last_read_ms);
      } else if (g_back_press <= kBackLogPresses) {
        back_press = g_back_press;
        back_after_ms = now_ms - g_back_start_ms;
        back_why = g_back_why;
      }
      ++g_back_reads;
      g_back_last_read_ms = now_ms;
    } else if (until) {
      if (g_back_press <= kBackLogPresses) {
        XELOGI("XPS360 tpb2: Back #{} let go for player {}: the game read it {} times "
               "in {} ms (longest gap between its reads {} ms){}",
               g_back_press, slot + 1, g_back_reads, now_ms - g_back_start_ms,
               g_back_max_gap_ms,
               g_back_reads < kBackMinReads ? " - FEWER reads than wanted (2 s limit)" : "");
      }
      xps360_guide_back_until_ms.store(0, std::memory_order_relaxed);
    }
  }
  // The packet number changes only when the input does, as on the 360.
  uint32_t packet = 0;
  if (slot != 0) {  // XPS360 mp: players 2-4's own
    ExtraPad& p = g_extra[slot];
    std::lock_guard<std::mutex> lock(p.mutex);
    if (std::memcmp(&gamepad, &p.last, sizeof(gamepad)) != 0) {
      p.last = gamepad;
      ++p.packet;
    }
    packet = p.packet;
  } else {
    if (std::memcmp(&gamepad, &last_, sizeof(gamepad)) != 0) {
      last_ = gamepad;
      ++packet_;
    }
    packet = packet_;
  }
  out_state->packet_number = packet;
  out_state->gamepad = gamepad;
  if (back_press) {  // XPS360 tpb2: proof the game got Back
    XELOGI("XPS360 tpb2: Back #{} ({}) returned to the game: player {} (slot {}), "
           "packet {}, buttons {:04X}, via {}, first read {} ms after the ask",
           back_press, back_why, slot + 1, slot, packet, uint16_t(gamepad.buttons),
           t_pad_read_via, back_after_ms);
  }
  return X_ERROR_SUCCESS;
}

X_RESULT DualSenseInputDriver::SetState(uint32_t user_index,
                                        X_INPUT_VIBRATION* vibration) {
  if (user_index >= 1 && user_index <= 3 && cvars::ps5_extra_pads) {
    // XPS360 ui9: players 2-4's rumble, on their own pad (XPS360 mp: the PC
    // test pad has no motors).
    if (xps360::pads::IsTestPad(int(user_index))) return X_ERROR_SUCCESS;
    ExtraPad& p = g_extra[user_index];
    const int32_t h = p.handle.load(std::memory_order_relaxed);
    if (h < 0) return X_ERROR_DEVICE_NOT_CONNECTED;
    // XPS360 hapt: HD haptics or the plain motors (pad_feel_ps5.cc).
    xps360::padfeel::Rumble(int(user_index), p.user.load(std::memory_order_relaxed), h,
                            uint16_t(vibration->left_motor_speed),
                            uint16_t(vibration->right_motor_speed));
    return X_ERROR_SUCCESS;
  }
  // XPS360 mp: player 1's pad as the DualShock 4 probe found it, if it did.
  const int32_t alt = g_slot0_alt.load(std::memory_order_relaxed);
  const int32_t h0 = alt >= 0 ? alt : handle_;
  if (user_index != 0 || h0 < 0) return X_ERROR_DEVICE_NOT_CONNECTED;
  // XPS360 hapt: HD haptics or the plain motors (pad_feel_ps5.cc; the plain
  // motors only get a call on a change - GTA IV sets "off" every frame).
  xps360::padfeel::Rumble(0, xps360_pad_user.load(std::memory_order_relaxed), h0,
                          uint16_t(vibration->left_motor_speed),
                          uint16_t(vibration->right_motor_speed));
  return X_ERROR_SUCCESS;
}

// Keystrokes (XamInputGetKeystroke*): menus read these, not the pad state
// (run 23: GTA IV polled XamInputGetKeystrokeEx at "reconnect the controller"
// and got nothing). One event per call: the first input whose state changed
// since the last event, then repeats while one stays held.
namespace {
// Bit order: X_INPUT_GAMEPAD buttons (0..15), then LT RT (16, 17), left stick
// up/down/right/left (18..21), right stick up/down/right/left (22..25).
constexpr std::array<xe::ui::VirtualKey, 26> kKeys = {
    xe::ui::VirtualKey::kXInputPadDpadUp,
    xe::ui::VirtualKey::kXInputPadDpadDown,
    xe::ui::VirtualKey::kXInputPadDpadLeft,
    xe::ui::VirtualKey::kXInputPadDpadRight,
    xe::ui::VirtualKey::kXInputPadStart,
    xe::ui::VirtualKey::kXInputPadBack,
    xe::ui::VirtualKey::kXInputPadLThumbPress,
    xe::ui::VirtualKey::kXInputPadRThumbPress,
    xe::ui::VirtualKey::kXInputPadLShoulder,
    xe::ui::VirtualKey::kXInputPadRShoulder,
    xe::ui::VirtualKey::kNone,
    xe::ui::VirtualKey::kNone,
    xe::ui::VirtualKey::kXInputPadA,
    xe::ui::VirtualKey::kXInputPadB,
    xe::ui::VirtualKey::kXInputPadX,
    xe::ui::VirtualKey::kXInputPadY,
    xe::ui::VirtualKey::kXInputPadLTrigger,
    xe::ui::VirtualKey::kXInputPadRTrigger,
    xe::ui::VirtualKey::kXInputPadLThumbUp,
    xe::ui::VirtualKey::kXInputPadLThumbDown,
    xe::ui::VirtualKey::kXInputPadLThumbRight,
    xe::ui::VirtualKey::kXInputPadLThumbLeft,
    xe::ui::VirtualKey::kXInputPadRThumbUp,
    xe::ui::VirtualKey::kXInputPadRThumbDown,
    xe::ui::VirtualKey::kXInputPadRThumbRight,
    xe::ui::VirtualKey::kXInputPadRThumbLeft,
};
constexpr int kStickThreshold = 16384;  // half way, as a press
constexpr uint8_t kTriggerThreshold = 30;
constexpr uint16_t kKeyDown = 0x0001, kKeyUp = 0x0002, kRepeat = 0x0004;
constexpr int kRepeatDelayMs = 400, kRepeatRateMs = 100;

uint32_t KeyBits(const X_INPUT_GAMEPAD& g) {
  uint32_t bits = uint16_t(g.buttons);
  if (g.left_trigger > kTriggerThreshold) bits |= 1u << 16;
  if (g.right_trigger > kTriggerThreshold) bits |= 1u << 17;
  const int lx = int16_t(g.thumb_lx), ly = int16_t(g.thumb_ly);
  const int rx = int16_t(g.thumb_rx), ry = int16_t(g.thumb_ry);
  if (ly > kStickThreshold) bits |= 1u << 18;
  if (ly < -kStickThreshold) bits |= 1u << 19;
  if (lx > kStickThreshold) bits |= 1u << 20;
  if (lx < -kStickThreshold) bits |= 1u << 21;
  if (ry > kStickThreshold) bits |= 1u << 22;
  if (ry < -kStickThreshold) bits |= 1u << 23;
  if (rx > kStickThreshold) bits |= 1u << 24;
  if (rx < -kStickThreshold) bits |= 1u << 25;
  return bits;
}

int64_t NowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
}  // namespace

X_RESULT DualSenseInputDriver::GetKeystroke(uint32_t user_index, uint32_t flags,
                                            X_INPUT_KEYSTROKE* out_keystroke) {
  // XPS360 mp: each player's own keys (0xFF = player 1, as before).
  const uint32_t slot = user_index == 0xFF ? 0 : user_index;
  if (slot > 3 || !out_keystroke) {
    return X_ERROR_DEVICE_NOT_CONNECTED;
  }
  X_INPUT_STATE state;
  t_pad_read_via = "XamInputGetKeystroke";  // XPS360 tpb2 (the log)
  const X_RESULT read = GetState(slot, &state);
  t_pad_read_via = "XamInputGetState";
  if (read != X_ERROR_SUCCESS) {
    return X_ERROR_DEVICE_NOT_CONNECTED;
  }
  std::lock_guard<std::mutex> lock(keystroke_mutex_);
  uint32_t& key_bits = key_bits_[slot];
  int& repeat_bit = repeat_bit_[slot];
  int64_t& repeat_at = repeat_at_[slot];
  const uint32_t now_bits = KeyBits(state.gamepad);
  const int64_t now = NowMs();
  auto emit = [&](int bit, uint16_t key_flags) {
    out_keystroke->virtual_key = uint16_t(kKeys[bit]);
    out_keystroke->unicode = 0;
    out_keystroke->flags = key_flags;
    out_keystroke->user_index = uint8_t(slot);
    out_keystroke->hid_code = 0;
    return X_ERROR_SUCCESS;
  };
  const uint32_t changed = now_bits ^ key_bits;
  for (int bit = 0; bit < int(kKeys.size()); ++bit) {
    if (!(changed & (1u << bit)) || kKeys[bit] == xe::ui::VirtualKey::kNone) {
      continue;
    }
    key_bits ^= 1u << bit;
    if (now_bits & (1u << bit)) {
      repeat_bit = bit;
      repeat_at = now + kRepeatDelayMs;
      return emit(bit, kKeyDown);
    }
    if (repeat_bit == bit) repeat_bit = -1;
    return emit(bit, kKeyUp);
  }
  if (repeat_bit >= 0 && (now_bits & (1u << repeat_bit)) &&
      now >= repeat_at) {
    repeat_at = now + kRepeatRateMs;
    return emit(repeat_bit, kKeyDown | kRepeat);
  }
  return X_ERROR_EMPTY;
}

std::vector<InputDeviceInfo> DualSenseInputDriver::EnumerateDevices() {
  std::vector<InputDeviceInfo> out;
  if (handle_ >= 0) {
    InputDeviceInfo info{};
    info.driver_slot = 0;
    info.stable_id = "ps5-dualsense-0";
    info.display_name = "DualSense";
    info.preferred_slot = 0;
    out.push_back(std::move(info));
  }
  // XPS360 mp: Edge binds a guest slot only to a device listed here, so
  // players 2-4 are always listed (their pads come and go inside the
  // driver: not connected until then) - else XInputGetState(1-3) never
  // reached GetState (ui9's players 2-4 did not play).
  if (cvars::ps5_extra_pads) {
    for (uint8_t s = 1; s < 4; ++s) {
      InputDeviceInfo info{};
      info.driver_slot = s;
      info.stable_id = fmt::format("ps5-pad-{}", s);
      info.display_name = fmt::format("Player {}", s + 1);
      info.preferred_slot = int8_t(s);
      out.push_back(std::move(info));
    }
  }
  static std::atomic<bool> told{false};
  if (!told.exchange(true)) {
    XELOGI("XPS360 mp: {} controller slot(s) listed for the game (players 2-4 {})",
           out.size(), cvars::ps5_extra_pads ? "on" : "off");
  }
  return out;
}

}  // namespace ps5
}  // namespace hid
}  // namespace xe

// XPS360 ui9: the game process starts the players 2-4 watcher (with
// ps5_extra_pads); |on_connect|(slot) signs that slot's profile in.
void XPS360ExtraPadsStart(std::function<void(int)> on_connect) {
  if (!cvars::ps5_extra_pads) {
    XELOGI("XPS360 mp: players 2-4 off (ps5_extra_pads false) - only player 1's pad");
    return;
  }
  XELOGI("XPS360 ui9: extra controllers on - players 2-4 follow the PS5's signed-in users");
  std::thread([cb = std::move(on_connect)]() mutable {
    __real_pthread_set_name_np(pthread_self(), "XPS360 pads");
    xe::hid::ps5::ExtraPadsLoop(std::move(cb));
  }).detach();
}

// XPS360 mp: which pad is which player (dualsense_input_ps5.h).
namespace xps360::pads {
std::string Describe(int slot) {
  if (slot < 0 || slot >= SlotCount()) return {};
  ExtraPad& p = g_extra[slot];
  const int kind = p.kind.load(std::memory_order_relaxed);
  if (slot > 0 && kind == kTestPad) return KindName(kind);
  if (SlotHandle(slot) < 0) return {};
  std::string name;
  {
    std::lock_guard<std::mutex> lock(p.mutex);
    name = p.name;
  }
  alignas(16) uint8_t data[128];
  const bool on = ReadSlotRaw(slot, data);
  std::string s = KindName(kind);
  if (!name.empty()) s += " (" + name + ")";
  if (!on) s += ", off";
  return s;
}
bool IsTestPad(int slot) {
  return slot > 0 && slot < SlotCount() && slot == RemoteSlot();
}
int GuidePlayer() {
  return std::min(g_ui_slot.load(std::memory_order_relaxed), SlotCount() - 1);
}
}  // namespace xps360::pads
