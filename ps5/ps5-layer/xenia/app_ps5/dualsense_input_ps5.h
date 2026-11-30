/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * DualSense input driver (dualsense_input_ps5.cc).                          *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_DUALSENSE_INPUT_PS5_H_
#define XENIA_APP_PS5_DUALSENSE_INPUT_PS5_H_

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "xenia/hid/input_driver.h"

// XPS360 ctrl: your button mapping (after XPSemu's padmap): every Xbox 360
// input on any PS5 input. Kept as text in settings.toml (ps5_padmap, all
// games) and in a game's toml (ps5_padmap_game, that game; empty = as all
// games): 17 letters, one per Xbox input in Xb order ('a' + Src, '-' none),
// then ':' and the flags. Empty text = the standard layout.
namespace xps360::padmap {
enum Src {
  kCross, kCircle, kSquare, kTriangle, kL1, kR1, kL2, kR2, kL3, kR3,
  kOptions, kCreate, kTouchpad, kUp, kDown, kLeft, kRight, kSrcCount,
  kNone = kSrcCount
};
enum Xb {
  kA, kB, kX, kY, kLB, kRB, kLT, kRT, kLS, kRS, kDUp, kDDown, kDLeft,
  kDRight, kBack, kStart, kGuide, kXbCount
};
enum Flags { kSwapSticks = 1, kInvertRY = 2, kInvertLY = 4 };
struct Map {
  int8_t src[kXbCount];
  int flags = 0;
};
Map Default();
// "" = the standard layout (true); false = not a map (then |m| = default).
bool Parse(const std::string& text, Map* m);
std::string Format(const Map& m);  // always the full text
bool Same(const Map& a, const Map& b);
bool IsDefault(const Map& m);
// Gives |xb| the source |src|; another input that had it gets |xb|'s old
// one (a swap), so no PS5 button does two things by accident.
void Set(Map* m, int xb, int src);
const char* SrcName(int src);   // "Cross", "L2", "D-pad up", "None"
const char* XbName(int xb);     // "A", "Left bumper", "Back"
std::string Describe(const Map& m);  // "a=Circle b=Cross ... | swap sticks off"
// The first PS5 input pressed in a raw ScePadData (L2 / R2 past 60 %), or
// -1. With the remote pad's Xbox buttons (standard layout) too.
int PressedSource(const uint8_t* pad_data);
// Xbox inputs pressed now (bit per Xb) for |m| from a raw ScePadData.
uint32_t LiveInputs(const Map& m, const uint8_t* pad_data);
}  // namespace xps360::padmap

// XPS360 mp: which pad is which player (the game process; players 2-4 come
// from ps5_extra_pads' watcher).
namespace xps360::pads {
enum Kind { kNoPad, kDualSense, kDualShock4, kTestPad };
// "DualSense (name)", "DualShock 4 (name)", "PC test pad"; "" = no pad.
std::string Describe(int slot);
bool IsTestPad(int slot);  // ps5_pad_test_player's slot
int GuidePlayer();         // the slot (0-3) whose pad drives the Guide now
}  // namespace xps360::pads

namespace xe {
namespace hid {
namespace ps5 {

class DualSenseInputDriver final : public InputDriver {
 public:
  DualSenseInputDriver(xe::ui::Window* window, size_t window_z_order);
  ~DualSenseInputDriver() override;

  X_STATUS Setup() override;
  X_RESULT GetCapabilities(uint32_t user_index, uint32_t flags,
                           X_INPUT_CAPABILITIES* out_caps) override;
  X_RESULT GetState(uint32_t user_index, X_INPUT_STATE* out_state) override;
  X_RESULT SetState(uint32_t user_index, X_INPUT_VIBRATION* vibration) override;
  X_RESULT GetKeystroke(uint32_t user_index, uint32_t flags,
                        X_INPUT_KEYSTROKE* out_keystroke) override;
  InputType GetInputType() const override { return InputType::Controller; }
  std::vector<InputDeviceInfo> EnumerateDevices() override;
  // XPS360 ctrl: the dashboard reads the pad as it is (its menus are always
  // Cross / Circle); the game's driver applies the button mapping.
  void UseButtonMap(bool on) { use_map_ = on; }

 private:
  bool Read(uint8_t* data);
  void LoadButtonMap();  // XPS360 ctrl: once, on the first poll

  int32_t handle_ = -1;
  uint32_t packet_ = 0;
  X_INPUT_GAMEPAD last_ = {};
  std::mutex keystroke_mutex_;
  // XPS360 mp: per player (slot 0-3).
  uint32_t key_bits_[4] = {0, 0, 0, 0};
  int repeat_bit_[4] = {-1, -1, -1, -1};
  int64_t repeat_at_[4] = {0, 0, 0, 0};
  uint8_t vibration_[2] = {0, 0};
  bool use_map_ = true;   // XPS360 ctrl
  bool map_on_ = false;   // a non-standard map is in use
  bool create_mapped_ = false;  // Create is in the map (else it is Back)
  int map_log_ = 0;             // the first presses are logged
  uint16_t map_last_standard_ = 0;
  std::once_flag map_once_;
  xps360::padmap::Map map_ = xps360::padmap::Default();
};

}  // namespace ps5
}  // namespace hid
}  // namespace xe

#endif  // XENIA_APP_PS5_DUALSENSE_INPUT_PS5_H_
