/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/kernel/xam/xam_ui.h"

#include <algorithm>
#include <charconv>
#include <chrono>  // XPS360 6i
#include <cstring>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_set>
#include <vector>

#include "third_party/utfcpp/source/utf8.h"
#include "xenia/app/emulator_window.h"
#include "xenia/base/png_utils.h"
#include "xenia/base/string.h"
#include "xenia/base/system.h"
#include "xenia/base/utf8.h"
#include "xenia/hid/input_system.h"
#include "xenia/kernel/guest_scheduler.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/util/shim_utils.h"
#include "xenia/kernel/xam/xam_content_device.h"
#include "xenia/kernel/xam/xam_private.h"
#include "xenia/kernel/xam/xam_state.h"
#include "xenia/kernel/xmodule.h"
#include "xenia/kernel/xthread.h"
#include "xenia/ui/file_picker.h"
#include "xenia/ui/imgui_dialog.h"
#include "xenia/ui/imgui_drawer.h"
#include "xenia/ui/imgui_guest_notification.h"

#include "xenia/kernel/xam/ui/create_profile_ui.h"
#include "xenia/kernel/xam/ui/game_achievements_ui.h"
#include "xenia/kernel/xam/ui/gamercard_ui.h"
#include "xenia/kernel/xam/ui/passcode_ui.h"
#include "xenia/kernel/xam/ui/signin_ui.h"
#include "xenia/kernel/xam/ui/title_info_ui.h"

DEFINE_bool(storage_selection_dialog, false,
            "Show storage device selection dialog when the game requests it.",
            "UI");
// XPS360 5o: xenia's own UI is never drawn on the PS5.
DEFINE_bool(ps5_hide_xenia_ui, true,
            "XPS360: xenia's ImGui UI (message boxes, keyboard, sign-in, "
            "profile, marketplace, toasts, crash boxes) is never drawn; "
            "dialogs a game waits on are answered at once (headless rules) "
            "and logged. Off: Edge's UI.",
            "XPS360");

// XPS360 8d cvar
DEFINE_bool(ps5_8d_signin_now, true,
            "XPS360 8d: the hidden sign-in UI (ps5_hide_xenia_ui) signs the "
            "profile in before XamShowSigninUI returns (a game that checks at "
            "once - NG3 Razor's Edge at 60 fps - sees it). Off: 25 ms later "
            "from a thread (5o).",
            "XPS360");

// XPS360 gkb: the system keyboard as our own overlay (xui360/game_overlay.cc).
DEFINE_bool(ps5_game_keyboard, true,
            "XPS360 gkb: a game's system keyboard (XamShowKeyboardUI: names, "
            "searches) shows our own 360-style keyboard over the game. Off = "
            "the old answer: the default text at once, nothing shown.",
            "XPS360");
DEFINE_int32(ps5_game_keyboard_test, 0,
             "XPS360 gkb test tool: this many seconds after the game first "
             "reads its pad, open the keyboard once through XamShowKeyboardUI "
             "with our own buffers (the game does not see the answer; the log "
             "does). 0 = off.",
             "XPS360");
// XPS360 gkb: shows the keyboard; |answer| (1 = Done + the text, 0 =
// cancelled) is called once, from the overlay's thread. False = no keyboard.
bool (*xps360_game_keyboard_hook)(
    const std::string& title, const std::string& description,
    const std::string& default_text, uint32_t max_chars, uint32_t flags,
    std::function<void(int, const std::string&)> answer) = nullptr;

DECLARE_int32(license_mask);

constexpr std::chrono::milliseconds kUIDelayMillis(200);

namespace xe {
namespace kernel {
namespace xam {
// TODO(gibbed): This is all one giant WIP that seems to work better than the
// previous immediate synchronous completion of dialogs.
//
// The deferred execution of dialog handling is done in such a way that there is
// a pre-, peri- (completion), and post- callback steps.
//
// pre();
// result = completion();
// CompleteOverlapped(result);
// post();
//
// There are games that are batshit insane enough to wait for the X_OVERLAPPED
// to be completed (ie not X_ERROR_PENDING) before creating a listener to
// receive a notification, which is why we have distinct pre- and post- steps.
//
// We deliberately delay the XN_SYS_UI = false notification to give games time
// to create a listener (if they're insane enough do this).
template <typename T>
X_RESULT xeXamDispatchDialog(T* dialog,
                             std::function<X_RESULT(T*)> close_callback,
                             uint32_t overlapped) {
  auto pre = []() {
    kernel_state()->BroadcastNotification(kXNotificationSystemUI, true);
  };
  auto run = [dialog, close_callback]() -> X_RESULT {
    X_RESULT result;
    dialog->set_close_callback([&dialog, &result, &close_callback]() {
      result = close_callback(dialog);
    });
    xe::threading::Fence fence;
    xe::ui::WindowedAppContext& app_context =
        kernel_state()->emulator()->display_window()->app_context();
    if (app_context.CallInUIThreadSynchronous(
            [&dialog, &fence]() { dialog->Then(&fence); })) {
      GuestScheduler::WaitOnFence(fence);
      kernel_state()->xam_state()->is_xam_dialog_present_.store(false);
    } else {
      delete dialog;
    }
    // dialog should be deleted at this point!
    return result;
  };
  auto post = []() {
    std::jthread t([] {
      xe::threading::Sleep(kUIDelayMillis);
      kernel_state()->BroadcastNotification(kXNotificationSystemUI, false);
    });
    t.detach();
  };
  if (!overlapped) {
    pre();
    auto result = run();
    post();
    return result;
  } else {
    kernel_state()->CompleteOverlappedDeferred(run, overlapped, pre, post);
    return X_ERROR_IO_PENDING;
  }
}

template <typename T>
X_RESULT xeXamDispatchDialogEx(
    T* dialog, std::function<X_RESULT(T*, uint32_t&, uint32_t&)> close_callback,
    uint32_t overlapped) {
  auto pre = []() {
    kernel_state()->BroadcastNotification(kXNotificationSystemUI, true);
  };
  auto run = [dialog, close_callback](uint32_t& extended_error,
                                      uint32_t& length) -> X_RESULT {
    auto display_window = kernel_state()->emulator()->display_window();
    X_RESULT result;
    dialog->set_close_callback(
        [&dialog, &result, &extended_error, &length, &close_callback]() {
          result = close_callback(dialog, extended_error, length);
        });
    xe::threading::Fence fence;
    if (display_window->app_context().CallInUIThreadSynchronous(
            [&dialog, &fence]() { dialog->Then(&fence); })) {
      GuestScheduler::WaitOnFence(fence);
      kernel_state()->xam_state()->is_xam_dialog_present_.store(false);
    } else {
      delete dialog;
    }
    // dialog should be deleted at this point!
    return result;
  };
  auto post = []() {
    xe::threading::Sleep(kUIDelayMillis);
    kernel_state()->BroadcastNotification(kXNotificationSystemUI, false);
  };
  if (!overlapped) {
    pre();
    uint32_t extended_error, length;
    auto result = run(extended_error, length);
    post();
    // TODO(gibbed): do something with extended_error/length?
    return result;
  } else {
    kernel_state()->CompleteOverlappedDeferredEx(run, overlapped, pre, post);
    return X_ERROR_IO_PENDING;
  }
}

X_RESULT xeXamDispatchWithoutDialog(std::function<X_RESULT()> run_callback,
                                    uint32_t overlapped) {
  auto pre = []() {
    kernel_state()->BroadcastNotification(kXNotificationSystemUI, true);
    xe::threading::Sleep(std::chrono::milliseconds(25));
  };
  auto post = []() {
    std::jthread t([]() {
      xe::threading::Sleep(kUIDelayMillis);
      kernel_state()->BroadcastNotification(kXNotificationSystemUI, false);
    });

    t.detach();
  };
  if (!overlapped) {
    pre();
    auto result = run_callback();
    post();
    return result;
  } else {
    kernel_state()->CompleteOverlappedDeferred(run_callback, overlapped, pre,
                                               post);
    return X_ERROR_IO_PENDING;
  }
}

// XPS360 5o helpers: answers for the dialogs that are no longer drawn. The
// guest sees what a dialog gives it (XN_SYS_UI true, the answer, the
// overlapped completion, XN_SYS_UI false 200 ms later), only at once.
static std::string Xps360UiClip(std::string_view s) {
  std::string out(s.substr(0, 240));
  for (char& c : out) {
    if (c == '\n' || c == '\r') c = ' ';
  }
  if (s.size() > 240) out += "...";
  return out;
}
// XPS360 7q selector time: when the hidden device selector last answered.
static std::atomic<int64_t> g_xps360_7q_selector_ms{-1};
static int64_t Xps360SteadyMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
static void Xps360UiAnswered(std::string_view what, std::string_view title,
                             std::string_view text, std::string_view answer) {
  if (what == "device selector") {
    g_xps360_7q_selector_ms.store(Xps360SteadyMs());
  }
  XELOGI("XPS360 5o: {} answered without UI: title \"{}\", text \"{}\" -> {}",
         what, Xps360UiClip(title), Xps360UiClip(text), answer);
}
// XPS360 6i: which button of a hidden message box makes progress.
// Higher = better. Unknown words (other languages) = 0.
static int Xps360ButtonScore(const std::string& name) {
  std::string s;
  for (char c : name) {
    s += char(std::tolower(static_cast<unsigned char>(c)));
  }
  while (!s.empty() && s.back() == ' ') s.pop_back();
  while (!s.empty() && s.front() == ' ') s.erase(s.begin());
  auto has = [&s](const char* w) { return s.find(w) != std::string::npos; };
  if ((has("select") || has("choose") || has("change") || has("pick")) &&
      (has("storage") || has("device") || has("memory unit") ||
       has("hard drive"))) {
    return -3;  // the selector answers the same device every time
  }
  if (has("quit") || has("exit") || has("dashboard") || has("delete") ||
      has("sign out")) {
    return -2;
  }
  if (has("cancel") || has("back") || has("return")) return -1;
  if (has("create")) return 4;
  if (has("without sav") || has("don't save") || has("do not save") ||
      has("no save")) {
    return 1;
  }
  if (s == "ok" || s.starts_with("ok ") || s == "yes" ||
      s.starts_with("yes ") || has("continue") || has("accept") ||
      has("confirm") || has("start") || has("play") || has("retry") ||
      has("try again") || has("save") || has("overwrite") || has("load")) {
    return 3;
  }
  return 2;  // neutral (incl. "No" and words we don't know)
}

struct Xps360BoxMemory {
  std::string key;
  std::chrono::steady_clock::time_point answered;
  std::vector<bool> tried;
  uint32_t repeats = 0;
};

// Picks the button; `why` gets a note for the log when it is not the focused one.
static uint32_t Xps360PickButton(const std::string& title,
                                 const std::string& text,
                                 const std::vector<std::string>& names,
                                 uint32_t focused, std::string& why) {
  static std::mutex mutex;
  // XPS360 7q boxes: the last 8 boxes (an A -> B -> A cycle repeats A).
  static Xps360BoxMemory boxes[8];
  static uint32_t box_next = 0;
  const uint32_t count = uint32_t(names.size());
  if (count == 0) return 0;
  if (focused >= count) focused = 0;
  std::vector<int> score(count);
  for (uint32_t i = 0; i < count; ++i) score[i] = Xps360ButtonScore(names[i]);
  // Best first; ties keep the focused button, then the game's order.
  auto order = [&](std::vector<uint32_t>& out) {
    out.clear();
    for (uint32_t i = 0; i < count; ++i) out.push_back(i);
    std::stable_sort(out.begin(), out.end(), [&](uint32_t a, uint32_t b) {
      if (score[a] != score[b]) return score[a] > score[b];
      return (a == focused) > (b == focused);
    });
  };
  uint32_t pick = focused;
  const int64_t selector_ms = g_xps360_7q_selector_ms.load();
  if (score[focused] <= -3 &&
      (selector_ms < 0 || Xps360SteadyMs() - selector_ms > 60000)) {
    // XPS360 7q device: the selector has not answered lately - the device
    // button opens it (DOA5 asks before it ever called the selector).
    why = " (7q: no device selector answer in the last 60 s: the device "
          "button opens it)";
  } else if (score[focused] <= -3) {
    std::vector<uint32_t> best;
    order(best);
    if (score[best[0]] > score[focused]) {
      pick = best[0];
      why = " (6i: focused \"" + names[focused] +
            "\" re-selects the storage device = the same answer again)";
    }
  }
  std::string key = title + "\n" + text;
  for (const auto& n : names) key += "\n" + n;
  const auto now = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lock(mutex);
  Xps360BoxMemory* slot = nullptr;  // XPS360 7q slot
  for (auto& b : boxes) {
    if (b.key == key) {
      slot = &b;
      break;
    }
  }
  if (!slot) {
    slot = &boxes[box_next++ % 8];
    slot->key.clear();
  }
  Xps360BoxMemory& last = *slot;
  if (last.key == key && last.tried.size() == count &&
      now - last.answered < std::chrono::seconds(5)) {
    // The last answer led straight back: try the next button.
    ++last.repeats;
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        now - last.answered)
                        .count();
    std::vector<uint32_t> best;
    order(best);
    uint32_t next = count;
    for (uint32_t i : best) {
      if (!last.tried[i]) {
        next = i;
        break;
      }
    }
    if (next == count) {  // all tried: start over from the best
      std::fill(last.tried.begin(), last.tried.end(), false);
      next = best[0];
    }
    pick = next;
    why = fmt::format(" (6i: same box again {} ms after the last answer, "
                      "repeat {}: next button)",
                      ms, last.repeats);
  } else {
    last.key = std::move(key);
    last.tried.assign(count, false);
    last.repeats = 0;
  }
  last.tried[pick] = true;
  last.answered = now;
  return pick;
}

static X_RESULT Xps360DispatchHidden(std::function<X_RESULT()> run,
                                     uint32_t overlapped) {
  return xeXamDispatchWithoutDialog(
      [run]() -> X_RESULT {
        const X_RESULT result = run();
        kernel_state()->xam_state()->is_xam_dialog_present_.store(false);
        return result;
      },
      overlapped);
}
static X_RESULT Xps360DispatchHiddenEx(
    std::function<X_RESULT(uint32_t&, uint32_t&)> run, uint32_t overlapped) {
  auto pre = []() {
    kernel_state()->BroadcastNotification(kXNotificationSystemUI, true);
  };
  auto wrapped = [run](uint32_t& extended_error,
                       uint32_t& length) -> X_RESULT {
    const X_RESULT result = run(extended_error, length);
    kernel_state()->xam_state()->is_xam_dialog_present_.store(false);
    return result;
  };
  auto post = []() {
    xe::threading::Sleep(kUIDelayMillis);
    kernel_state()->BroadcastNotification(kXNotificationSystemUI, false);
  };
  if (!overlapped) {
    pre();
    uint32_t extended_error = 0, length = 0;
    const X_RESULT result = wrapped(extended_error, length);
    post();
    return result;
  }
  kernel_state()->CompleteOverlappedDeferredEx(wrapped, overlapped, pre, post);
  return X_ERROR_IO_PENDING;
}
// As xeXamDispatchDialogAsync: returns at once, the answer follows.
static X_RESULT Xps360DispatchHiddenAsync(std::function<void()> run) {
  kernel_state()->BroadcastNotification(kXNotificationSystemUI, true);
  std::thread([run]() {
    xe::threading::Sleep(std::chrono::milliseconds(25));
    run();
    kernel_state()->xam_state()->is_xam_dialog_present_.store(false);
    xe::threading::Sleep(kUIDelayMillis);
    kernel_state()->BroadcastNotification(kXNotificationSystemUI, false);
  }).detach();
  return X_ERROR_SUCCESS;
}

template <typename T>
X_RESULT xeXamDispatchDialogAsync(T* dialog,
                                  std::function<void(T*)> close_callback) {
  kernel_state()->BroadcastNotification(kXNotificationSystemUI, true);
  // Important to pass captured vars by value here since we return from this
  // without waiting for the dialog to close so the original local vars will be
  // destroyed.
  dialog->set_close_callback([dialog, close_callback]() {
    close_callback(dialog);

    kernel_state()->xam_state()->is_xam_dialog_present_.store(false);

    auto run = []() -> void {
      xe::threading::Sleep(kUIDelayMillis);
      kernel_state()->BroadcastNotification(kXNotificationSystemUI, false);
    };

    std::thread thread(run);
    thread.detach();
  });

  return X_ERROR_SUCCESS;
}

void MessageBoxDialog::OnDraw(ImGuiIO& io) {
  if (!has_opened_) {
    ImGui::OpenPopup(title_.c_str());
    has_opened_ = true;
  }

  // Center every frame, a title can open one while the window is still being
  // resized at launch.
  ImVec2 center = ImVec2(io.DisplaySize.x * 0.5f, io.DisplaySize.y * 0.5f);
  ImGui::SetNextWindowPos(center, ImGuiCond_Always, ImVec2(0.5f, 0.5f));
  ImGui::SetNextWindowSize(ImVec2(ImGui::GetFontSize() * 30.0f, 0.0f),
                           ImGuiCond_Always);

  if (ImGui::BeginPopupModal(title_.c_str(), nullptr,
                             ImGuiWindowFlags_AlwaysAutoResize)) {
    // Handle keyboard escape or gamepad B/Back to cancel
    if (ImGui::IsKeyPressed(ImGuiKey_Escape) || ShouldCloseFromGamepad()) {
      chosen_button_ = default_button_;
      ImGui::CloseCurrentPopup();
      Close();
    }

    if (description_.size()) {
      ImGui::TextWrapped("%s", description_.c_str());
    }

    // Buttons - ImGui handles navigation, A button activates via ImGui
    for (size_t i = 0; i < buttons_.size(); ++i) {
      if (ImGui::Button(buttons_[i].c_str())) {
        chosen_button_ = static_cast<uint32_t>(i);
        ImGui::CloseCurrentPopup();
        Close();
      }
      // Set default focus on the default button
      if (i == default_button_) {
        ImGui::SetItemDefaultFocus();
      }
      ImGui::SameLine();
    }
    ImGui::Spacing();
    ImGui::Spacing();
    ImGui::EndPopup();
  } else {
    Close();
  }
}

void KeyboardInputDialog::CopyText(std::string_view text) {
  if (text_buffer_.empty()) {
    return;
  }
  size_t length = std::min(text.size(), text_buffer_.size() - 1);
  while (length && length < text.size() &&
         (uint8_t(text[length]) & 0xC0) == 0x80) {
    --length;
  }
  std::memcpy(text_buffer_.data(), text.data(), length);
  text_buffer_[length] = '\0';
}

void KeyboardInputDialog::OnDraw(ImGuiIO& io) {
  if (!has_opened_) {
    ImGui::OpenPopup(title_.c_str());
    has_opened_ = true;
  }

  // Center the window on screen
  ImVec2 center = ImVec2(io.DisplaySize.x * 0.5f, io.DisplaySize.y * 0.5f);
  ImGui::SetNextWindowPos(center, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
  // Size constraints leave an auto-resize popup a pixel short of its contents
  ImGui::SetNextWindowSize(ImVec2(ImGui::GetFontSize() * 30.0f, 0.0f),
                           ImGuiCond_Always);

  // Style like Xbox - white background, black text, Xbox green highlights
  const ImVec4 xbox_green(0.063f, 0.486f, 0.063f, 1.0f);
  ImGui::PushStyleColor(ImGuiCol_PopupBg, ImVec4(1.0f, 1.0f, 1.0f, 1.0f));
  ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.7f, 0.7f, 0.7f, 1.0f));
  ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.0f, 0.0f, 0.0f, 1.0f));
  ImGui::PushStyleColor(ImGuiCol_TitleBg, xbox_green);
  ImGui::PushStyleColor(ImGuiCol_TitleBgActive, xbox_green);
  ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.9f, 0.9f, 0.9f, 1.0f));
  ImGui::PushStyleColor(ImGuiCol_ButtonHovered, xbox_green);
  ImGui::PushStyleColor(ImGuiCol_ButtonActive, xbox_green);
  ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0.95f, 0.95f, 0.95f, 1.0f));
  ImGui::PushStyleColor(ImGuiCol_FrameBgHovered,
                        ImVec4(0.9f, 0.9f, 0.9f, 1.0f));
  ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(16, 16));

  if (ImGui::BeginPopupModal(title_.c_str(), nullptr,
                             ImGuiWindowFlags_AlwaysAutoResize)) {
    // Handle keyboard escape or gamepad B/Back to cancel
    if (ImGui::IsKeyPressed(ImGuiKey_Escape) || ShouldCloseFromGamepad()) {
      text_ = "";
      cancelled_ = true;
      ImGui::CloseCurrentPopup();
      Close();
    }

    if (description_.size()) {
      ImGui::TextWrapped("%s", description_.c_str());
    }

    ImGui::PushID("input_text");
    // Set focus to InputText on first frame
    if (!focus_set_) {
      ImGui::SetKeyboardFocusHere();
      focus_set_ = true;
    }
    bool input_submitted =
        ImGui::InputText("##body", text_buffer_.data(), text_buffer_.size(),
                         ImGuiInputTextFlags_EnterReturnsTrue);
    // Context menu for paste functionality
    if (ImGui::BeginPopupContextItem("input_context_menu")) {
      if (ImGui::MenuItem("Paste")) {
        if (const char* clipboard = ImGui::GetClipboardText()) {
          CopyText(clipboard);
        }
      }
      ImGui::EndPopup();
    }
    ImGui::PopID();

    if (input_submitted) {
      text_ = text_buffer_.data();
      cancelled_ = false;
      ImGui::CloseCurrentPopup();
      Close();
    }

    // OK button
    if (ImGui::Button("OK")) {
      text_ = text_buffer_.data();
      cancelled_ = false;
      ImGui::CloseCurrentPopup();
      Close();
    }
    ImGui::SetItemDefaultFocus();

    ImGui::SameLine();

    // Cancel button
    if (ImGui::Button("Cancel")) {
      text_ = "";
      cancelled_ = true;
      ImGui::CloseCurrentPopup();
      Close();
    }
    ImGui::Spacing();
    ImGui::EndPopup();
  } else {
    Close();
  }

  ImGui::PopStyleVar(2);
  ImGui::PopStyleColor(10);
}

static dword_result_t XamShowMessageBoxUi(
    dword_t user_index, lpu16string_t title_ptr, lpu16string_t text_ptr,
    dword_t button_count, lpdword_t button_ptrs, dword_t active_button,
    dword_t flags, pointer_t<MESSAGEBOX_RESULT> result_ptr,
    pointer_t<XAM_OVERLAPPED> overlapped) {
  std::string title = title_ptr ? xe::to_utf8(title_ptr.value()) : "";
  std::string text = text_ptr ? xe::to_utf8(text_ptr.value()) : "";

  std::vector<std::string> buttons;
  for (uint32_t i = 0; i < button_count; ++i) {
    uint32_t button_ptr = button_ptrs[i];
    auto button = xe::load_and_swap<std::u16string>(
        kernel_state()->memory()->TranslateVirtual(button_ptr));

    if (!button.empty()) {
      buttons.push_back(xe::to_utf8(button));
    }
  }

  if (buttons.empty()) {
    buttons.push_back("OK");
  }

  X_RESULT result;
  switch (flags & 0xF) {
    case XMBox_NOICON: {
    } break;
    case XMBox_ERRORICON: {
    } break;
    case XMBox_WARNINGICON: {
    } break;
    case XMBox_ALERTICON: {
    } break;
  }

  if (kernel_state()->xam_state()->IsUIActive()) {
    return X_ERROR_ACCESS_DENIED;
  }

  kernel_state()->xam_state()->is_xam_dialog_present_.store(true);

  if (cvars::ps5_hide_xenia_ui) {
    // XPS360 5o message box: the game's focused button (headless rule).
    if (flags & XMBox_PASSCODEMODE || flags & XMBox_VERIFYPASSCODEMODE) {
      Xps360UiAnswered("passcode box", title, text, "cancelled");
      return Xps360DispatchHidden(
          []() -> X_RESULT { return X_ERROR_FUNCTION_FAILED; }, overlapped);
    }
    // XPS360 6i: a button that makes progress (Xps360PickButton). Names by
    // the game's own index (the list above drops empty ones).
    std::vector<std::string> names;
    for (uint32_t i = 0; i < uint32_t(button_count); ++i) {
      const uint32_t ptr = button_ptrs[i];
      names.push_back(ptr ? xe::to_utf8(xe::load_and_swap<std::u16string>(
                                kernel_state()->memory()->TranslateVirtual(ptr)))
                          : std::string());
    }
    std::string why;
    const uint32_t button =
        Xps360PickButton(title, text, names, uint32_t(active_button), why);
    std::string all;
    for (uint32_t i = 0; i < names.size(); ++i) {
      all += fmt::format("{}{} \"{}\"{}", i ? ", " : "", i, names[i],
                         i == uint32_t(active_button) ? " (focused)" : "");
    }
    Xps360UiAnswered(
        "message box", title, text,
        fmt::format("button {} \"{}\" (of {}: {}){}", button,
                    button < names.size() ? names[button] : "OK",
                    names.size(), all, why));
    return Xps360DispatchHidden(
        [result_ptr, button]() -> X_RESULT {
          result_ptr->ButtonPressed = button;
          return X_ERROR_SUCCESS;
        },
        overlapped);
  }

  const Emulator* emulator = kernel_state()->emulator();
  xe::ui::ImGuiDrawer* imgui_drawer = emulator->imgui_drawer();
  xe::hid::InputSystem* input_system = emulator->input_system();

  if (flags & XMBox_PASSCODEMODE || flags & XMBox_VERIFYPASSCODEMODE) {
    auto close = [result_ptr,
                  active_button](ui::ProfilePasscodeUI* dialog) -> X_RESULT {
      if (dialog->SelectedSignedIn()) {
        // Logged in
        return X_ERROR_SUCCESS;
      } else {
        return X_ERROR_FUNCTION_FAILED;
      }
    };

    result = xeXamDispatchDialog<ui::ProfilePasscodeUI>(
        new ui::ProfilePasscodeUI(imgui_drawer, title, text, result_ptr), close,
        overlapped);
  } else {
    auto close = [result_ptr](MessageBoxDialog* dialog) -> X_RESULT {
      result_ptr->ButtonPressed = dialog->chosen_button();
      kernel_state()->xam_state()->is_xam_dialog_present_.store(false);
      return X_ERROR_SUCCESS;
    };

    result = xeXamDispatchDialog<MessageBoxDialog>(
        new MessageBoxDialog(imgui_drawer, input_system, title, text, buttons,
                             static_cast<uint32_t>(active_button)),
        close, overlapped);
  }

  return result;
}

dword_result_t XamIsUIActive_entry() {
  return kernel_state()->xam_state()->IsUIActive();
}
DECLARE_XAM_EXPORT2(XamIsUIActive, kUI, kImplemented, kHighFrequency);

// https://www.se7ensins.com/forums/threads/working-xshowmessageboxui.844116/
dword_result_t XamShowMessageBoxUI_entry(
    dword_t user_index, lpu16string_t title_ptr, lpu16string_t text_ptr,
    dword_t button_count, lpdword_t button_ptrs, dword_t active_button,
    dword_t flags, pointer_t<MESSAGEBOX_RESULT> result_ptr,
    pointer_t<XAM_OVERLAPPED> overlapped) {
  return XamShowMessageBoxUi(user_index, title_ptr, text_ptr, button_count,
                             button_ptrs, active_button, flags, result_ptr,
                             overlapped);
}
DECLARE_XAM_EXPORT1(XamShowMessageBoxUI, kUI, kImplemented);

dword_result_t XamShowMessageBoxUIEx_entry(
    dword_t user_index, lpu16string_t title_ptr, lpu16string_t text_ptr,
    dword_t button_count, lpdword_t button_ptrs, dword_t active_button,
    dword_t flags, dword_t unknown_unused,
    pointer_t<MESSAGEBOX_RESULT> result_ptr,
    pointer_t<XAM_OVERLAPPED> overlapped) {
  return XamShowMessageBoxUi(user_index, title_ptr, text_ptr, button_count,
                             button_ptrs, active_button, flags, result_ptr,
                             overlapped);
}
DECLARE_XAM_EXPORT1(XamShowMessageBoxUIEx, kUI, kImplemented);

// XamShowMessageBoxUI with the tracking ID of a Kinect skeleton first.
// TODO(knuckleslee): Selecting the buttons with Kinect is not supported.
dword_result_t XamShowNuiMessageBoxUI_entry(
    dword_t tracking_id, dword_t user_index, lpu16string_t title_ptr,
    lpu16string_t text_ptr, dword_t button_count, lpdword_t button_ptrs,
    dword_t active_button, dword_t flags,
    pointer_t<MESSAGEBOX_RESULT> result_ptr,
    pointer_t<XAM_OVERLAPPED> overlapped) {
  auto result = kernel_state()->nui()->NuiHudCheck(tracking_id);
  if (result) {
    return result;
  }
  return XamShowMessageBoxUi(user_index, title_ptr, text_ptr, button_count,
                             button_ptrs, active_button, flags | 0x2000,
                             result_ptr, overlapped);
}
DECLARE_XAM_EXPORT1(XamShowNuiMessageBoxUI, kUI, kSketchy);

dword_result_t XNotifyQueueUI_entry(dword_t exnq, dword_t dwUserIndex,
                                    qword_t qwAreas,
                                    lpu16string_t displayText_ptr,
                                    lpvoid_t contextData) {
  std::string displayText = "";
  const uint8_t position_id = static_cast<uint8_t>(qwAreas);

  if (displayText_ptr) {
    displayText = xe::to_utf8(displayText_ptr.value());
  }

  XELOGI("XNotifyQueueUI: {}", displayText);

  if (cvars::ps5_hide_xenia_ui) {
    XELOGI("XPS360 5o: XNotify toast not drawn");
  } else {
    const Emulator* emulator = kernel_state()->emulator();
    xe::ui::ImGuiDrawer* imgui_drawer = emulator->imgui_drawer();

    new xe::ui::XNotifyWindow(imgui_drawer, "", displayText, dwUserIndex,
                              position_id);
  }

  // XNotifyQueueUI -> XNotifyQueueUIEx -> XMsgProcessRequest ->
  // XMsgStartIORequestEx & XMsgInProcessCall
  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT1(XNotifyQueueUI, kUI, kSketchy);

// https://www.se7ensins.com/forums/threads/release-how-to-use-xshowkeyboardui-release.906568/
dword_result_t XamShowKeyboardUI_entry(
    dword_t user_index, dword_t flags, lpu16string_t default_text,
    lpu16string_t title, lpu16string_t description, lpu16string_t buffer,
    dword_t buffer_length, pointer_t<XAM_OVERLAPPED> overlapped) {
  if (!buffer) {
    return X_ERROR_INVALID_PARAMETER;
  }

  assert_not_null(overlapped);

  auto close = [buffer, buffer_length](KeyboardInputDialog* dialog,
                                       uint32_t& extended_error,
                                       uint32_t& length) -> X_RESULT {
    if (dialog->cancelled()) {
      extended_error = X_ERROR_CANCELLED;
      length = 0;
      return X_ERROR_SUCCESS;
    } else {
      // Zero the output buffer.
      auto text = xe::to_utf16(dialog->text());
      string_util::copy_and_swap_truncating(buffer, text, buffer_length);
      extended_error = X_ERROR_SUCCESS;
      length = 0;
      return X_ERROR_SUCCESS;
    }
  };

  if (kernel_state()->xam_state()->IsUIActive()) {
    return X_ERROR_ACCESS_DENIED;
  }

  kernel_state()->xam_state()->is_xam_dialog_present_.store(true);

  const Emulator* emulator = kernel_state()->emulator();
  xe::ui::ImGuiDrawer* imgui_drawer = emulator->imgui_drawer();
  xe::hid::InputSystem* input_system = emulator->input_system();

  std::string title_str = title ? xe::to_utf8_lossy(title.value()) : "";
  std::string desc_str =
      description ? xe::to_utf8_lossy(description.value()) : "";
  std::string def_text_str =
      default_text ? xe::to_utf8_lossy(default_text.value()) : "";

  // If no default text provided, use the user's gamertag
  if (def_text_str.empty()) {
    auto profile_manager = kernel_state()->xam_state()->profile_manager();
    if (profile_manager) {
      // Try the specified user_index first, fall back to slot 0
      auto profile =
          profile_manager->GetProfile(static_cast<uint8_t>(user_index));
      if (!profile) {
        profile = profile_manager->GetProfile(static_cast<uint8_t>(0));
      }
      if (profile) {
        def_text_str = profile->name();
      }
    }
  }

  if (cvars::ps5_hide_xenia_ui && cvars::ps5_game_keyboard &&
      xps360_game_keyboard_hook) {
    // XPS360 gkb: our keyboard over the game, with the game's own default
    // text (not the gamertag Edge's dialog falls back to).
    const std::string shown_default =
        default_text ? xe::to_utf8_lossy(default_text.value()) : "";
    const uint32_t max_chars =
        uint32_t(buffer_length) ? uint32_t(buffer_length) - 1 : 0;
    XELOGI("XPS360 gkb: XamShowKeyboardUI: title \"{}\", text \"{}\", default "
           "\"{}\", {} chars, flags {:08X}, {}",
           Xps360UiClip(title_str), Xps360UiClip(desc_str), shown_default,
           max_chars, uint32_t(flags),
           overlapped ? "overlapped" : "waits on the caller's thread");
    return Xps360DispatchHiddenEx(
        [buffer, buffer_length, title_str, desc_str, shown_default,
         def_text_str, max_chars, flags = uint32_t(flags)](
            uint32_t& extended_error, uint32_t& length) -> X_RESULT {
          xe::threading::Fence fence;
          int answer = -1;
          std::string text;
          if (xps360_game_keyboard_hook(
                  title_str, desc_str, shown_default, max_chars, flags,
                  [&fence, &answer, &text](int a, const std::string& t) {
                    answer = a;
                    text = t;
                    fence.Signal();
                  })) {
            GuestScheduler::WaitOnFence(fence);
          }
          length = 0;
          if (answer == 0) {
            XELOGI("XPS360 gkb: keyboard cancelled -> X_ERROR_CANCELLED");
            extended_error = X_ERROR_CANCELLED;
            return X_ERROR_SUCCESS;
          }
          if (answer < 0) {
            text = def_text_str;  // no keyboard could show: the old answer
            XELOGW("XPS360 gkb: no keyboard - default text \"{}\"", text);
          }
          auto text16 = xe::to_utf16(text);
          string_util::copy_and_swap_truncating(buffer, text16, buffer_length);
          extended_error = X_ERROR_SUCCESS;
          XELOGI("XPS360 gkb: keyboard answered \"{}\"", text);
          return X_ERROR_SUCCESS;
        },
        overlapped);
  }
  if (cvars::ps5_hide_xenia_ui) {
    // XPS360 5o keyboard: the default text, as headless xenia.
    Xps360UiAnswered("keyboard", title_str, desc_str,
                     fmt::format("default text \"{}\"", def_text_str));
    return Xps360DispatchHiddenEx(
        [buffer, buffer_length, def_text_str](uint32_t& extended_error,
                                              uint32_t& length) -> X_RESULT {
          auto text = xe::to_utf16(def_text_str);
          string_util::copy_and_swap_truncating(buffer, text, buffer_length);
          extended_error = X_ERROR_SUCCESS;
          length = 0;
          return X_ERROR_SUCCESS;
        },
        overlapped);
  }

  return xeXamDispatchDialogEx<KeyboardInputDialog>(
      new KeyboardInputDialog(imgui_drawer, input_system, title_str, desc_str,
                              def_text_str, buffer_length),
      close, overlapped);
}
DECLARE_XAM_EXPORT1(XamShowKeyboardUI, kUI, kImplemented);

// XPS360 gkb test tool (ps5_game_keyboard_test).
namespace {
struct Xps360U16Arg : shim::StringPointerParam<char16_t, std::u16string> {
  explicit Xps360U16Arg(uint32_t guest)
      : StringPointerParam(
            guest ? kernel_state()->memory()->TranslateVirtual<char16_t*>(guest)
                  : nullptr) {
    value_ = guest;
  }
};
struct Xps360OverlappedArg : shim::TypedPointerParam<XAM_OVERLAPPED> {
  explicit Xps360OverlappedArg(uint32_t guest)
      : TypedPointerParam(
            kernel_state()->memory()->TranslateVirtual<XAM_OVERLAPPED*>(guest)) {
    value_ = guest;
  }
};
}  // namespace
void Xps360KeyboardTestPoll() {
  if (cvars::ps5_game_keyboard_test <= 0) return;
  static std::atomic<int64_t> first_ms{0};
  static std::atomic<bool> fired{false};
  if (fired.load(std::memory_order_relaxed)) return;
  const int64_t now = Xps360SteadyMs();
  int64_t first = first_ms.load();
  if (!first) {
    first_ms.compare_exchange_strong(first, now);
    return;
  }
  if (now - first < int64_t(cvars::ps5_game_keyboard_test) * 1000) return;
  if (kernel_state()->xam_state()->IsUIActive()) return;  // the game's own first
  if (fired.exchange(true)) return;
  auto* memory = kernel_state()->memory();
  auto put = [memory](std::u16string_view s) -> uint32_t {
    const uint32_t a = memory->SystemHeapAlloc(uint32_t((s.size() + 1) * 2));
    string_util::copy_and_swap_truncating(
        memory->TranslateVirtual<char16_t*>(a), s, s.size() + 1);
    return a;
  };
  const uint32_t title = put(u"XPS360 keyboard test");
  const uint32_t desc = put(
      u"Type a name, then press R2. This goes through the game's own "
      u"XamShowKeyboardUI path.");
  const uint32_t def = put(u"Player");
  constexpr uint32_t kChars = 16;
  const uint32_t buf = memory->SystemHeapAlloc(kChars * 2);
  std::memset(memory->TranslateVirtual(buf), 0, kChars * 2);
  const uint32_t ov = memory->SystemHeapAlloc(sizeof(XAM_OVERLAPPED));
  std::memset(memory->TranslateVirtual(ov), 0, sizeof(XAM_OVERLAPPED));
  XELOGI("XPS360 gkb test: calling XamShowKeyboardUI (buffer {:08X}, {} chars, "
         "overlapped {:08X})",
         buf, kChars, ov);
  const uint32_t r = XamShowKeyboardUI_entry(
      shim::ParamBase<uint32_t>(0), shim::ParamBase<uint32_t>(0),
      Xps360U16Arg(def), Xps360U16Arg(title), Xps360U16Arg(desc),
      Xps360U16Arg(buf), shim::ParamBase<uint32_t>(kChars),
      Xps360OverlappedArg(ov));
  XELOGI("XPS360 gkb test: XamShowKeyboardUI returned {:08X}", r);
  std::thread([memory, buf, ov, chars = kChars] {
    for (int i = 0; i < 6000; ++i) {
      xe::threading::Sleep(std::chrono::milliseconds(100));
      auto* o = memory->TranslateVirtual<XAM_OVERLAPPED*>(ov);
      if (uint32_t(o->result) == X_ERROR_IO_PENDING) continue;
      const std::u16string text = xe::load_and_swap<std::u16string>(
          memory->TranslateVirtual<char16_t*>(buf));
      XELOGI("XPS360 gkb test: overlapped done: result {:08X}, extended error "
             "{:08X}, length {}, buffer \"{}\" ({} UTF-16 chars, buffer {})",
             uint32_t(o->result), uint32_t(o->extended_error),
             uint32_t(o->length), xe::to_utf8(text), text.size(), chars);
      return;
    }
    XELOGW("XPS360 gkb test: no answer in 10 min");
  }).detach();
}

dword_result_t XamShowDeviceSelectorUI_entry(
    dword_t user_index, dword_t content_type, dword_t content_flags,
    qword_t total_requested, lpdword_t device_id_ptr,
    pointer_t<XAM_OVERLAPPED> overlapped) {
  if (!overlapped) {
    return X_ERROR_INVALID_PARAMETER;
  }

  if ((user_index >= XUserMaxUserCount && user_index != XUserIndexAny) ||
      (content_flags & 0x83F00008) != 0 || !device_id_ptr) {
    XOverlappedSetExtendedError(overlapped, X_ERROR_INVALID_PARAMETER);
    return X_ERROR_INVALID_PARAMETER;
  }

  std::vector<const DummyDeviceInfo*> devices = ListStorageDevices();

  if (!cvars::storage_selection_dialog || cvars::ps5_hide_xenia_ui) {
    // XPS360 5o device selector: the first device, Edge's default path.
    Xps360UiAnswered("device selector", "Select storage device", "",
                     devices.empty() ? std::string("cancelled (no device)")
                                     : xe::to_utf8(devices.front()->name));
    // Default to the first storage device (HDD).
    return xeXamDispatchWithoutDialog(
        [device_id_ptr, devices]() -> X_RESULT {
          if (devices.empty()) {
            return X_ERROR_CANCELLED;
          }

          const DummyDeviceInfo* device_info = devices.front();
          *device_id_ptr = static_cast<uint32_t>(device_info->device_id);
          return X_ERROR_SUCCESS;
        },
        overlapped);
  }

  auto close = [device_id_ptr, devices](MessageBoxDialog* dialog) -> X_RESULT {
    uint32_t button = dialog->chosen_button();
    if (button >= devices.size()) {
      return X_ERROR_CANCELLED;
    }

    const DummyDeviceInfo* device_info = devices.at(button);
    *device_id_ptr = static_cast<uint32_t>(device_info->device_id);
    return X_ERROR_SUCCESS;
  };

  if (kernel_state()->xam_state()->IsUIActive()) {
    return X_ERROR_ACCESS_DENIED;
  }

  kernel_state()->xam_state()->is_xam_dialog_present_.store(true);

  std::string title = "Select storage device";
  std::string desc = "";

  cxxopts::OptionNames buttons;
  for (auto& device_info : devices) {
    buttons.push_back(to_utf8(device_info->name));
  }
  buttons.push_back("Cancel");

  const Emulator* emulator = kernel_state()->emulator();
  xe::ui::ImGuiDrawer* imgui_drawer = emulator->imgui_drawer();
  xe::hid::InputSystem* input_system = emulator->input_system();
  return xeXamDispatchDialog<MessageBoxDialog>(
      new MessageBoxDialog(imgui_drawer, input_system, title, desc, buttons, 0),
      close, overlapped);
}
DECLARE_XAM_EXPORT1(XamShowDeviceSelectorUI, kUI, kImplemented);

// XamShowDeviceSelectorUI with the tracking ID of a Kinect skeleton first.
dword_result_t XamShowNuiDeviceSelectorUI_entry(
    dword_t tracking_id, dword_t user_index, dword_t content_type,
    dword_t content_flags, qword_t total_requested, lpdword_t device_id_ptr,
    pointer_t<XAM_OVERLAPPED> overlapped) {
  auto result = kernel_state()->nui()->NuiHudCheck(tracking_id);
  if (result) {
    return result;
  }
  return XamShowDeviceSelectorUI_entry(user_index, content_type, content_flags,
                                       total_requested, device_id_ptr,
                                       overlapped);
}
DECLARE_XAM_EXPORT1(XamShowNuiDeviceSelectorUI, kUI, kSketchy);

const char kDiscReadErrorTitle[] = "Disc Read Error";
const char kDiscReadErrorDescription[] =
    "There's been an issue reading content from the game disc.\nThis is "
    "likely caused by bad or unimplemented file IO calls.";

void XamShowDirtyDiscErrorUI_entry(dword_t user_index,
                                   const ppc_context_t& context) {
  XELOGE("XamShowDirtyDiscErrorUI: title reported a disc read error, lr {:08X}",
         uint32_t(context->lr));
  if (cvars::ps5_hide_xenia_ui) {
    // XPS360 5o dirty disc: what Edge does after OK.
    Xps360UiAnswered("disc read error box", kDiscReadErrorTitle,
                     kDiscReadErrorDescription, "OK, exit to dashboard");
    kernel_state()->ExitToDashboard();
    return;
  }

  const Emulator* emulator = kernel_state()->emulator();
  xe::ui::ImGuiDrawer* imgui_drawer = emulator->imgui_drawer();
  xe::hid::InputSystem* input_system = emulator->input_system();
  xeXamDispatchDialog<MessageBoxDialog>(
      new MessageBoxDialog(imgui_drawer, input_system, kDiscReadErrorTitle,
                           kDiscReadErrorDescription, {"OK"}, 0),
      [](MessageBoxDialog*) -> X_RESULT { return X_ERROR_SUCCESS; }, 0);
  // Does not return.
  kernel_state()->ExitToDashboard();
}
DECLARE_XAM_EXPORT1(XamShowDirtyDiscErrorUI, kUI, kImplemented);

dword_result_t XamShowNuiDirtyDiscErrorUI_entry(dword_t tracking_id) {
  auto result = kernel_state()->nui()->NuiHudCheck(tracking_id);
  if (result) {
    return result;
  }
  // XamShowAndWaitForMessageBoxEx, same as XamShowDirtyDiscErrorUI except flag
  // = 0x2001, user index always set to XUserIndexAny
  if (cvars::ps5_hide_xenia_ui) {  // XPS360 5o NUI dirty disc
    Xps360UiAnswered("NUI disc read error box", kDiscReadErrorTitle,
                     kDiscReadErrorDescription, "OK");
    return X_ERROR_SUCCESS;
  }
  const Emulator* emulator = kernel_state()->emulator();
  xe::ui::ImGuiDrawer* imgui_drawer = emulator->imgui_drawer();
  xe::hid::InputSystem* input_system = emulator->input_system();
  xeXamDispatchDialog<MessageBoxDialog>(
      new MessageBoxDialog(imgui_drawer, input_system, kDiscReadErrorTitle,
                           kDiscReadErrorDescription, {"OK"}, 0),
      [](MessageBoxDialog*) -> X_RESULT { return X_ERROR_SUCCESS; }, 0);
  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamShowNuiDirtyDiscErrorUI, kUI, kStub);

dword_result_t XamShowPartyUI_entry(dword_t user_index) {
  return X_ERROR_FUNCTION_FAILED;
}
DECLARE_XAM_EXPORT1(XamShowPartyUI, kUI, kStub);

dword_result_t XamShowCommunitySessionsUI_entry(dword_t user_index,
                                                dword_t social_sessions_flags) {
  return X_ERROR_FUNCTION_FAILED;
}
DECLARE_XAM_EXPORT1(XamShowCommunitySessionsUI, kUI, kStub);

// https://gitlab.com/GlitchyScripts/xlivelessness/-/blob/master/xlivelessness/xlive/xdefs.hpp?ref_type=heads#L1235
dword_result_t XamShowMarketplaceUIEx_entry(dword_t user_index, dword_t ui_type,
                                            qword_t offer_id,
                                            dword_t offer_type,
                                            dword_t content_category,
                                            unknown_t unk6, unknown_t unk7,
                                            dword_t title_id) {
  // ui_type:
  // 0 - view all content for the current title
  // 1 - view content specified by offer id
  // offer_types:
  // filter for content list, usually just -1
  // content_category:
  // filter on item types for games (e.g. cars, maps, weapons, etc)
  if (user_index >= XUserMaxUserCount || ui_type >= MaxEntrypoint) {
    return X_ERROR_INVALID_PARAMETER;
  }

  if (!kernel_state()->xam_state()->IsUserSignedIn(user_index)) {
    return X_ERROR_NO_SUCH_USER;
  }

  if (kernel_state()->xam_state()->IsUIActive()) {
    return X_ERROR_ACCESS_DENIED;
  }

  kernel_state()->xam_state()->is_xam_dialog_present_.store(true);

  bool is_xbla_unlock_offer =
      (offer_id == ((uint64_t(kernel_state()->title_id()) << 32) | 1ull));

  auto close = [ui_type,
                is_xbla_unlock_offer](MessageBoxDialog* dialog) -> void {
    if (ui_type == 1 && is_xbla_unlock_offer) {
      uint32_t button = dialog->chosen_button();
      if (button == 0) {
        cvars::license_mask = 1;

        kernel_state()->BroadcastNotification(
            kXNotificationLiveContentInstalled, 0);
      }
    }
  };

  std::string title = "Xbox Marketplace";
  std::string desc = "";
  cxxopts::OptionNames buttons;

  switch (ui_type) {
    case X_MARKETPLACE_ENTRYPOINT::ContentList:
      desc =
          "Game requested to open marketplace page with all content for the "
          "current title ID.";
      break;
    case X_MARKETPLACE_ENTRYPOINT::ContentItem:
      desc = fmt::format(
          "Game requested to open marketplace page for offer ID 0x{:016X}.",
          static_cast<uint64_t>(offer_id));
      break;
    case X_MARKETPLACE_ENTRYPOINT::MembershipList:
      desc =
          "Game requested to open marketplace page with all Xbox Live "
          "memberships.";
      break;
    case X_MARKETPLACE_ENTRYPOINT::MembershipItem:
      desc = fmt::format(
          "Game requested to open marketplace page for an Xbox Live "
          "membership offer 0x{:016X}.",
          static_cast<uint64_t>(offer_id));
      break;
    case X_MARKETPLACE_ENTRYPOINT::ContentList_Background:
      // Used when accessing microsoft points
      desc = fmt::format(
          "Xbox Marketplace requested access to Microsoft Points offer page "
          "0x{:016X}.",
          static_cast<uint64_t>(offer_id));
      break;
    case X_MARKETPLACE_ENTRYPOINT::ContentItem_Background:
      // Used when accessing credit card information and calls
      // XamShowCreditCardUI
      desc = fmt::format(
          "Xbox Marketplace requested access to credit card information page "
          "0x{:016X}.",
          static_cast<uint64_t>(offer_id));
      break;
    case X_MARKETPLACE_ENTRYPOINT::ForcedNameChangeV1:
      // Used by XamShowForcedNameChangeUI v1888
      desc = fmt::format("Changing gamertag currently not implemented.");
      break;
    case X_MARKETPLACE_ENTRYPOINT::ForcedNameChangeV2:
      // Used by XamShowForcedNameChangeUI NXE and up
      desc = fmt::format("Changing gamertag currently not implemented.");
      break;
    case X_MARKETPLACE_ENTRYPOINT::GamerTagPurchase:
      // Used by dashboard when selecting change gamertag in profile menu
      desc = fmt::format("Changing gamertag currently not implemented.");
      break;
    case X_MARKETPLACE_ENTRYPOINT::ActiveDownloads:
      // Used in profile tabs when clicking active downloads
      desc = fmt::format(
          "There are no current plans to download files from Xbox "
          "Marketplace.");
      break;
    default:
      desc = fmt::format("Unknown marketplace op {:d}",
                         static_cast<uint32_t>(ui_type));
      break;
  }

  desc +=
      "\nNote that since Xenia cannot access Xbox Marketplace, any DLC must be "
      "installed manually using File -> Install Content.";

  switch (ui_type) {
    case X_MARKETPLACE_ENTRYPOINT::ContentList:
    default:
      buttons.push_back("OK");
      break;
    case X_MARKETPLACE_ENTRYPOINT::ContentItem:
      if (is_xbla_unlock_offer) {
        desc +=
            "\n\nTo start trial games in full mode, set license_mask to 1 in "
            "Xenia config file.\n\nDo you wish to change license_mask to 1 for "
            "*this session*?";
        buttons.push_back("Yes");
        buttons.push_back("No");
      } else {
        buttons.push_back("OK");
      }
      break;
  }

  const Emulator* emulator = kernel_state()->emulator();
  xe::ui::ImGuiDrawer* imgui_drawer = emulator->imgui_drawer();
  xe::hid::InputSystem* input_system = emulator->input_system();
  if (cvars::ps5_hide_xenia_ui) {
    // XPS360 xbla2 (issue #11): the game's own "Unlock Full Game" asks for
    // its full-game offer (title id << 32 | 1). The box is hidden here, so
    // it used to close with no answer and the game stayed a trial. The
    // player chose to unlock: answered "Yes" - the full-game license (bit 0)
    // for this session and the "content installed" notice the game waits
    // for to look again, as the box's Yes does.
    if (ui_type == X_MARKETPLACE_ENTRYPOINT::ContentItem &&
        is_xbla_unlock_offer) {
      Xps360UiAnswered("marketplace box", title, desc,
                       "Yes (full game unlocked)");
      return Xps360DispatchHiddenAsync([]() {
        cvars::license_mask = int32_t(uint32_t(cvars::license_mask) | 1u);
        XELOGI("XPS360 xbla: the game's Unlock Full Game: license_mask {:X} "
               "(full game) for this session",
               uint32_t(cvars::license_mask));
        kernel_state()->BroadcastNotification(
            kXNotificationLiveContentInstalled, 0);
      });
    }
    // XPS360 5o marketplace: closed, as headless xenia (no license change).
    Xps360UiAnswered("marketplace box", title, desc, "closed");
    return Xps360DispatchHiddenAsync([]() {});
  }
  return xeXamDispatchDialogAsync<MessageBoxDialog>(
      new MessageBoxDialog(imgui_drawer, input_system, title, desc, buttons, 0),
      close);
}
DECLARE_XAM_EXPORT1(XamShowMarketplaceUIEx, kUI, kSketchy);

dword_result_t XamShowMarketplaceUI_entry(dword_t user_index, dword_t ui_type,
                                          qword_t offer_id, dword_t offer_type,
                                          dword_t content_category,
                                          dword_t title_id) {
  return XamShowMarketplaceUIEx_entry(user_index, ui_type, offer_id, offer_type,
                                      content_category, 0, 0, title_id);
}
DECLARE_XAM_EXPORT1(XamShowMarketplaceUI, kUI, kSketchy);

dword_result_t XamShowMarketplaceDownloadItemsUI_entry(
    dword_t user_index, dword_t ui_type, lpqword_t offers, dword_t num_offers,
    lpdword_t hresult_ptr, pointer_t<XAM_OVERLAPPED> overlapped) {
  if (user_index >= XUserMaxUserCount || !offers || num_offers > 6) {
    return X_ERROR_INVALID_PARAMETER;
  }

  if (!kernel_state()->xam_state()->IsUserSignedIn(user_index)) {
    if (overlapped) {
      kernel_state()->CompleteOverlappedImmediate(overlapped,
                                                  X_ERROR_NO_SUCH_USER);
      return X_ERROR_IO_PENDING;
    }
    return X_ERROR_NO_SUCH_USER;
  }

  if (kernel_state()->xam_state()->IsUIActive()) {
    return X_ERROR_ACCESS_DENIED;
  }

  kernel_state()->xam_state()->is_xam_dialog_present_.store(true);

  auto close = [hresult_ptr](MessageBoxDialog* dialog) -> X_RESULT {
    if (hresult_ptr) {
      // TODO
      *hresult_ptr = X_E_SUCCESS;
    }
    return X_ERROR_SUCCESS;
  };

  std::string title = "Xbox Marketplace";
  std::string desc = "";
  cxxopts::OptionNames buttons = {"OK"};

  switch (ui_type) {
    case X_MARKETPLACE_DOWNLOAD_ITEMS_ENTRYPOINTS::FREEITEMS:
      desc =
          "Game requested to open download page for the following free offer "
          "IDs:";
      break;
    case X_MARKETPLACE_DOWNLOAD_ITEMS_ENTRYPOINTS::PAIDITEMS:
      desc =
          "Game requested to open download page for the following offer IDs:";
      break;
    default:
      return X_ERROR_INVALID_PARAMETER;
  }

  for (uint32_t i = 0; i < num_offers; i++) {
    desc += fmt::format("\n0x{:16X}", offers[i].get());
  }

  desc +=
      "\n\nNote that since Xenia cannot access Xbox Marketplace, any DLC "
      "must "
      "be installed manually using File -> Install Content.";

  if (cvars::ps5_hide_xenia_ui) {
    // XPS360 5o marketplace downloads: success, as Edge's OK.
    Xps360UiAnswered("marketplace download box", title, desc, "OK");
    return Xps360DispatchHidden(
        [hresult_ptr]() -> X_RESULT {
          if (hresult_ptr) {
            *hresult_ptr = X_E_SUCCESS;
          }
          return X_ERROR_SUCCESS;
        },
        overlapped);
  }

  const Emulator* emulator = kernel_state()->emulator();
  xe::ui::ImGuiDrawer* imgui_drawer = emulator->imgui_drawer();
  xe::hid::InputSystem* input_system = emulator->input_system();
  return xeXamDispatchDialog<MessageBoxDialog>(
      new MessageBoxDialog(imgui_drawer, input_system, title, desc, buttons, 0),
      close, overlapped);
}
DECLARE_XAM_EXPORT1(XamShowMarketplaceDownloadItemsUI, kUI, kSketchy);

// Largest order the purchase UI accepts and the receipt buffer size it asks
// for when queried.
constexpr uint32_t kMarketplaceOrderMaxSize = 0x13880;

// Without a receipt buffer it only reports the size it needs. A purchase needs
// a signed in user and no other system UI, then goes to the marketplace guide,
// the Kinect one for a nonzero tracking_id. There is no marketplace here, so
// the order is taken as cancelled. What the guide reports without LIVE isn't
// known. Returns an HRESULT.
dword_result_t XamShowMarketplacePurchaseOrderUIEx_entry(
    dword_t user_index, dword_t tracking_id, dword_t order_size, lpvoid_t order,
    lpdword_t receipt_size_ptr, lpvoid_t receipt, dword_t unknown,
    pointer_t<XAM_OVERLAPPED> overlapped) {
  if (!receipt && receipt_size_ptr) {
    *receipt_size_ptr = kMarketplaceOrderMaxSize;
    return X_E_SUCCESS;
  }
  if (user_index >= XUserMaxUserCount || !order || !receipt ||
      !receipt_size_ptr || order_size > kMarketplaceOrderMaxSize ||
      receipt_size_ptr.value() < kMarketplaceOrderMaxSize) {
    return X_E_INVALIDARG;
  }
  if (!kernel_state()->xam_state()->GetUserProfile(user_index)) {
    return X_E_NO_SUCH_USER;
  }
  if (kernel_state()->xam_state()->IsUIActive()) {
    return X_E_ACCESS_DENIED;
  }
  XELOGI(
      "XamShowMarketplacePurchaseOrderUIEx: no Xbox LIVE Marketplace, "
      "cancelling the order");
  const X_RESULT result = xeXamDispatchWithoutDialog(
      []() { return X_ERROR_CANCELLED; }, overlapped.guest_address());
  return X_HRESULT_FROM_WIN32(result);
}
DECLARE_XAM_EXPORT1(XamShowMarketplacePurchaseOrderUIEx, kUI, kSketchy);

// Tells the user an optional media update is needed, with a message box that
// offers the marketplace to a LIVE profile. user_index may be XUserIndexAny. A
// bad one fails the request rather than the call. With no message box here
// the request succeeds as if it were dismissed. The call returns 0, queued or
// not.
dword_result_t XamShowOptionalMediaUpdateRequiredUI_entry(
    dword_t user_index, pointer_t<XAM_OVERLAPPED> overlapped) {
  if (user_index >= XUserMaxUserCount && user_index != XUserIndexAny) {
    if (overlapped) {
      kernel_state()->CompleteOverlappedImmediateEx(overlapped.guest_address(),
                                                    X_ERROR_FUNCTION_FAILED,
                                                    X_E_INVALIDARG, 0);
    } else {
      XThread::SetLastError(X_E_INVALIDARG);
    }
    return X_ERROR_SUCCESS;
  }
  XELOGI("XamShowOptionalMediaUpdateRequiredUI: no message box to show");
  xeXamDispatchWithoutDialog([]() { return X_ERROR_SUCCESS; },
                             overlapped.guest_address());
  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamShowOptionalMediaUpdateRequiredUI, kUI, kSketchy);

dword_result_t XamShowGoldUpgradeUI_entry(dword_t user_index, dword_t unk,
                                          dword_t title_id) {
  return X_ERROR_FUNCTION_FAILED;
}
DECLARE_XAM_EXPORT1(XamShowGoldUpgradeUI, kUI, kStub);

dword_result_t XamShowMultiplayerUpgradeUI_entry(dword_t user_index) {
  return XamShowGoldUpgradeUI_entry(user_index, 6,
                                    kernel_state()->emulator()->title_id());
}
DECLARE_XAM_EXPORT1(XamShowMultiplayerUpgradeUI, kUI, kImplemented);

dword_result_t XamShowForcedNameChangeUI_entry(dword_t user_index) {
  return XamShowMarketplaceUIEx_entry(
      user_index, X_MARKETPLACE_ENTRYPOINT::ForcedNameChangeV2, 0, 0xffffffff,
      0, 0, 0, 0);
}
DECLARE_XAM_EXPORT1(XamShowForcedNameChangeUI, kUI, kImplemented);

bool xeDrawProfileContent(xe::ui::ImGuiDrawer* imgui_drawer,
                          const uint64_t xuid, const uint8_t user_index,
                          const X_XAMACCOUNTINFO* account,
                          const xe::ui::ImmediateTexture* profile_icon,
                          std::function<bool()> context_menu,
                          std::function<void()> on_profile_change,
                          uint64_t* selected_xuid) {
  const ImVec2 start_position = ImGui::GetCursorPos();

  // Calculate the size for the selectable based on icon + text
  const float text_height = ImGui::GetTextLineHeight() * 3;  // 3 lines of text
  const ImVec2 content_size =
      ImVec2(ImGui::GetContentRegionAvail().x,
             std::max(xe::ui::default_image_icon_size.y, text_height));

  // Draw selectable first as background
  bool clicked = false;
  if (xuid && selected_xuid) {
    if (ImGui::Selectable("##Selectable", *selected_xuid == xuid,
                          ImGuiSelectableFlags_SpanAllColumns |
                              ImGuiSelectableFlags_AllowOverlap,
                          content_size)) {
      *selected_xuid = xuid;
      clicked = true;
    }
    // Update selection when focus moves to this item
    if (ImGui::IsItemFocused()) {
      *selected_xuid = xuid;
    }
    // Reset cursor to draw content on top
    ImGui::SetCursorPos(start_position);
  }

  // Draw content on top of selectable
  ImGui::BeginGroup();
  {
    if (profile_icon) {
      ImGui::Image(reinterpret_cast<ImTextureID>(profile_icon),
                   xe::ui::default_image_icon_size);
    } else {
      if (user_index < XUserMaxUserCount) {
        const auto icon = imgui_drawer->GetNotificationIcon(user_index);
        ImGui::Image(reinterpret_cast<ImTextureID>(icon),
                     xe::ui::default_image_icon_size);
      } else {
        ImGui::Dummy(xe::ui::default_image_icon_size);
      }
    }

    ImGui::SameLine();

    ImGui::BeginGroup();
    {
      ImGui::TextUnformatted(
          fmt::format("User: {}\n", account->GetGamertagString()).c_str());
      ImGui::TextUnformatted(fmt::format("XUID: {:016X}  \n", xuid).c_str());
      if (user_index != XUserIndexAny) {
        ImGui::TextUnformatted(
            fmt::format("Assigned to slot: {}\n", user_index + 1).c_str());
      } else {
        ImGui::TextUnformatted(fmt::format("Profile is not signed in").c_str());
      }
    }
    ImGui::EndGroup();
  }
  ImGui::EndGroup();

  if (clicked) {
    ImGui::OpenPopup("Profile Menu");
  }

  if (context_menu) {
    return context_menu();
  }

  return true;
}

X_RESULT xeXamShowSigninUI(uint32_t user_index, uint32_t users_needed,
                           uint32_t flags) {
  // Mask values vary. Probably matching user types? Local/remote?
  // Games seem to sit and loop until we trigger sign in notification.
  if (users_needed != 1 && users_needed != 2 && users_needed != 4) {
    return X_ERROR_INVALID_PARAMETER;
  }

  if (kernel_state()->xam_state()->IsUIActive()) {
    return X_ERROR_ACCESS_DENIED;
  }

  // The dashboard signs in the profile chosen on its own sign-in screen with
  // XamUserLogonEx, then asks for the sign-in to be completed for that slot.
  // There's no profile to pick then, so complete it without the picker, and
  // announce the sign-in again as the console's sign-in UI does when it ends.
  if ((flags & static_cast<uint32_t>(SigninUiFlags::CompleteSignIn)) &&
      user_index < XUserMaxUserCount &&
      kernel_state()->xam_state()->IsUserSignedIn(user_index)) {
    // The dashboard waits for the UI to show and then close.
    kernel_state()->xam_state()->is_xam_dialog_present_.store(true);
    kernel_state()->BroadcastNotification(kXNotificationSystemUI, true);
    std::thread([]() {
      xe::threading::Sleep(kUIDelayMillis);
      // Like every sign-in notification, with the mask of all signed in slots.
      uint32_t signed_in_mask = 0;
      for (uint32_t i = 0; i < XUserMaxUserCount; i++) {
        if (kernel_state()->xam_state()->IsUserSignedIn(i)) {
          signed_in_mask |= 1u << i;
        }
      }
      kernel_state()->BroadcastNotification(kXNotificationSystemSignInChanged,
                                            signed_in_mask);
      kernel_state()->xam_state()->is_xam_dialog_present_.store(false);
      kernel_state()->BroadcastNotification(kXNotificationSystemUI, false);
    }).detach();
    return X_ERROR_SUCCESS;
  }

  kernel_state()->xam_state()->is_xam_dialog_present_.store(true);

  if (cvars::ps5_hide_xenia_ui) {
    // XPS360 5o sign-in: OK on what the picker preselects (Edge's SigninUI:
    // one user = the last used pad's slot, else slots 0..n-1; a slot keeps
    // its signed-in profile), plus the first profile not signed in for an
    // empty slot. No profile on disk = OK with nobody (sign-in changed sent).
    uint32_t last_slot =
        kernel_state()->emulator()->input_system()->GetLastUsedSlot();
    if (last_slot >= XUserMaxUserCount) {
      last_slot = 0;
    }
    // XPS360 8d sign-in now: the same pick, run on the calling thread
    // below (or from the 5o thread with ps5_8d_signin_now off).
    auto xps360_signin = [users_needed, last_slot]() {
      auto* profile_manager = kernel_state()->xam_state()->profile_manager();
      if (profile_manager->GetAccounts()->empty()) {
        // XPS360 5o default profile: what the user did in Edge's window.
        const bool made = profile_manager->CreateProfile("Player", false);
        XELOGI("XPS360 5o: no profile on disk, default profile \"Player\" {}",
               made ? "created" : "NOT created");
      }
      std::map<uint8_t, uint64_t> profile_map;
      std::vector<uint64_t> used;
      std::string chosen;
      for (uint32_t i = 0; i < users_needed; i++) {
        const uint8_t slot = uint8_t(users_needed == 1 ? last_slot : i);
        uint64_t xuid = 0;
        for (const auto& [account_xuid, account] :
             *profile_manager->GetAccounts()) {
          if (profile_manager->GetUserIndexAssignedToProfile(account_xuid) ==
              slot) {
            xuid = account_xuid;
            break;
          }
        }
        if (!xuid) {
          for (const auto& [account_xuid, account] :
               *profile_manager->GetAccounts()) {
            if (profile_manager->GetUserIndexAssignedToProfile(
                    account_xuid) >= XUserMaxUserCount &&
                std::find(used.begin(), used.end(), account_xuid) ==
                    used.end()) {
              xuid = account_xuid;
              break;
            }
          }
        }
        if (xuid) {
          used.push_back(xuid);
          profile_map[slot] = xuid;
          chosen += fmt::format(" slot {} = {:016X}", slot, xuid);
        }
      }
      Xps360UiAnswered(
          "sign-in", fmt::format("{} user(s) needed", users_needed),
          fmt::format("{} profile(s) on disk",
                      profile_manager->GetAccounts()->size()),
          chosen.empty() ? std::string("OK, nobody signed in") : "OK," + chosen);
      profile_manager->LoginMultiple(profile_map);
    };
    if (!cvars::ps5_8d_signin_now) {  // XPS360 8d sign-in sync
      return Xps360DispatchHiddenAsync(xps360_signin);
    }
    kernel_state()->BroadcastNotification(kXNotificationSystemUI, true);
    xps360_signin();
    uint32_t signed_in = 0;
    for (uint32_t i = 0; i < XUserMaxUserCount; i++) {
      if (kernel_state()->xam_state()->IsUserSignedIn(i)) {
        ++signed_in;
      }
    }
    XELOGI("XPS360 8d: sign-in done before XamShowSigninUI returned ({} "
           "user(s) signed in); XN_SYS_UI false in {} ms",
           signed_in, kUIDelayMillis.count());
    kernel_state()->xam_state()->is_xam_dialog_present_.store(false);
    std::thread([]() {
      xe::threading::Sleep(kUIDelayMillis);
      kernel_state()->BroadcastNotification(kXNotificationSystemUI, false);
    }).detach();
    return X_ERROR_SUCCESS;
  }

  auto close = [](ui::SigninUI* dialog) -> void {};

  const Emulator* emulator = kernel_state()->emulator();
  xe::ui::ImGuiDrawer* imgui_drawer = emulator->imgui_drawer();
  return xeXamDispatchDialogAsync<ui::SigninUI>(
      new ui::SigninUI(
          imgui_drawer, kernel_state()->xam_state()->profile_manager(),
          emulator->input_system()->GetLastUsedSlot(), users_needed),
      close);
}

X_RESULT xeXamShowCreateProfileUIEx(uint32_t user_index, dword_t flag,
                                    char* unkn2_ptr) {
  Emulator* emulator = kernel_state()->emulator();
  xe::ui::ImGuiDrawer* imgui_drawer = emulator->imgui_drawer();

  if (kernel_state()->xam_state()->IsUIActive()) {
    return X_ERROR_ACCESS_DENIED;
  }

  kernel_state()->xam_state()->is_xam_dialog_present_.store(true);

  if (cvars::ps5_hide_xenia_ui) {  // XPS360 5o create profile
    Xps360UiAnswered("create profile", "", "", "closed (no profile made)");
    return Xps360DispatchHiddenAsync([]() {});
  }

  auto close = [](ui::CreateProfileUI* dialog) -> void {};

  return xeXamDispatchDialogAsync<ui::CreateProfileUI>(
      new ui::CreateProfileUI(imgui_drawer, emulator), close);
}

dword_result_t XamShowSigninUI_entry(dword_t users_needed, dword_t flags) {
  return xeXamShowSigninUI(XUserIndexAny, users_needed, flags);
}
DECLARE_XAM_EXPORT1(XamShowSigninUI, kUserProfiles, kImplemented);

dword_result_t XamShowSigninUIEx_entry(
    dword_t users_needed, dword_t flags,
    pointer_t<XAM_OVERLAPPED> overlapped_ptr) {
  X_RESULT result = xeXamShowSigninUI(XUserIndexAny, users_needed, flags);
  if (overlapped_ptr) {
    kernel_state()->CompleteOverlappedImmediate(overlapped_ptr, result);
    return X_ERROR_IO_PENDING;
  } else {
    return result;
  }
}
DECLARE_XAM_EXPORT1(XamShowSigninUIEx, kUserProfiles, kSketchy);

dword_result_t XamShowNuiSigninUI_entry(dword_t tracking_id, dword_t user_index,
                                        dword_t flags) {
  auto result = kernel_state()->nui()->NuiHudCheck(tracking_id);
  if (result) {
    return result;
  }
  uint32_t users_needed = 1;
  uint32_t sent_flags = flags | static_cast<uint32_t>(SigninUiFlags::NUI);
  // xeXamNuiHudCheck(tracking_id) = success then continue else return
  return xeXamShowSigninUI(user_index, users_needed, sent_flags);
}
DECLARE_XAM_EXPORT1(XamShowNuiSigninUI, kUserProfiles, kSketchy);

dword_result_t XamShowSigninUIp_entry(dword_t user_index, dword_t users_needed,
                                      dword_t flags) {
  return xeXamShowSigninUI(user_index, users_needed, flags);
}
DECLARE_XAM_EXPORT1(XamShowSigninUIp, kUserProfiles, kImplemented);

dword_result_t XamShowCreateProfileUIEx_entry(dword_t user_index, dword_t flag,
                                              lpstring_t unkn2_ptr) {
  return xeXamShowCreateProfileUIEx(user_index, flag, unkn2_ptr);
}
DECLARE_XAM_EXPORT1(XamShowCreateProfileUIEx, kUserProfiles, kImplemented);

dword_result_t XamShowCreateProfileUI_entry(dword_t user_index, dword_t flag) {
  return xeXamShowCreateProfileUIEx(user_index, flag, 0);
}
DECLARE_XAM_EXPORT1(XamShowCreateProfileUI, kUserProfiles, kImplemented);

dword_result_t XamShowAchievementsUI_entry(dword_t user_index,
                                           dword_t title_id) {
  auto user = kernel_state()->xam_state()->GetUserProfile(user_index);
  if (!user) {
    return X_ERROR_NO_SUCH_USER;
  }

  uint32_t proper_title_id =
      title_id ? title_id.value()
               : kernel_state()->xam_state()->spa_info()->title_id();

  const auto info =
      kernel_state()->xam_state()->user_tracker()->GetUserTitleInfo(
          user->xuid(), proper_title_id);

  if (!info) {
    return X_ERROR_NO_SUCH_USER;
  }

  xe::ui::ImGuiDrawer* imgui_drawer =
      kernel_state()->emulator()->imgui_drawer();
  xe::hid::InputSystem* input_system =
      kernel_state()->emulator()->input_system();

  if (cvars::ps5_hide_xenia_ui) {  // XPS360 5o achievements list
    Xps360UiAnswered("achievements list", "", "", "closed");
    return Xps360DispatchHiddenAsync([]() {});
  }
  auto close = [](ui::GameAchievementsUI* dialog) -> void {};
  return xeXamDispatchDialogAsync<ui::GameAchievementsUI>(
      new ui::GameAchievementsUI(imgui_drawer, input_system, &info.value(),
                                 user),
      close);
}
DECLARE_XAM_EXPORT1(XamShowAchievementsUI, kUserProfiles, kImplemented);

dword_result_t XamShowGamerCardUI_entry(dword_t user_index) {
  auto user = kernel_state()->xam_state()->GetUserProfile(user_index);
  if (!user) {
    return X_ERROR_ACCESS_DENIED;
  }
  if (cvars::ps5_hide_xenia_ui) {  // XPS360 5o gamer card
    Xps360UiAnswered("gamer card", "", "", "closed");
    return Xps360DispatchHiddenAsync([]() {});
  }

  xe::ui::ImGuiDrawer* imgui_drawer =
      kernel_state()->emulator()->imgui_drawer();

  auto close = [](ui::GamercardUI* dialog) -> void {};
  return xeXamDispatchDialogAsync<ui::GamercardUI>(
      new ui::GamercardUI(kernel_state()->emulator()->display_window(),
                          imgui_drawer, kernel_state(), user->xuid()),
      close);
}
DECLARE_XAM_EXPORT1(XamShowGamerCardUI, kUserProfiles, kImplemented);

dword_result_t XamShowEditProfileUI_entry(dword_t user_index) {
  auto user = kernel_state()->xam_state()->GetUserProfile(user_index);
  if (!user) {
    return X_ERROR_ACCESS_DENIED;
  }
  if (cvars::ps5_hide_xenia_ui) {  // XPS360 5o edit profile
    Xps360UiAnswered("edit profile", "", "", "closed");
    return Xps360DispatchHiddenAsync([]() {});
  }

  xe::ui::ImGuiDrawer* imgui_drawer =
      kernel_state()->emulator()->imgui_drawer();

  auto close = [](ui::GamercardUI* dialog) -> void {};
  return xeXamDispatchDialogAsync<ui::GamercardUI>(
      new ui::GamercardUI(kernel_state()->emulator()->display_window(),
                          imgui_drawer, kernel_state(), user->xuid()),
      close);
}
DECLARE_XAM_EXPORT1(XamShowEditProfileUI, kUserProfiles, kImplemented);

// UI
dword_result_t XamShowNuiTroubleshooterUI_entry(dword_t user_index,
                                                dword_t tracking_id,
                                                dword_t flags) {
  /* Notes:
     - calls XamPackageManagerGetExperienceMode(&var) with var = 1
     - If returns less than zero or (var & 1) == 0 then get error message:
       - if XamPackageManagerGetExperienceMode = 0 then call XamShowMessageBoxUI
         - if XamShowMessageBoxUI returns 0x3e5 then XamShowNuiTroubleshooterUI
     returns 0
       - else XamShowNuiTroubleshooterUI returns 0x65b and call another func
     - else:
       - call XamNuiHudSetEngagedTrackingID(tracking_id) and doesn't care aboot
     return and set var2 = 2
       - checks if (flag & 0x800000) == 0
         - if true call XamNuiGetDeviceStatus.
           - if XamNuiGetDeviceStatus != 0 set var2 = 3
       - else var2 = 4
       - XamAppRequestLoadEx(var2);
       - if return = 0 then XamShowNuiTroubleshooterUI returns 5
       - else set buffer[8] and call
     XMsgSystemProcessCall(0xfe,0x21028,buffer,0xc);
     - XamNuiNatalCameraUpdateComplete calls
     XamShowNuiTroubleshooterUI(0xff,0,0) if param = -0x7ff8fffe
  */

  const Emulator* emulator = kernel_state()->emulator();
  xe::ui::Window* display_window = emulator->display_window();
  xe::ui::ImGuiDrawer* imgui_drawer = emulator->imgui_drawer();
  if (cvars::ps5_hide_xenia_ui) {  // XPS360 5o NUI troubleshooter
    Xps360UiAnswered("NUI troubleshooter box", "NUI Troubleshooter",
                     "The game has indicated there is a problem with NUI "
                     "(Kinect).",
                     "OK");
    return X_ERROR_SUCCESS;
  }
  if (display_window && imgui_drawer) {
    xe::threading::Fence fence;
    if (display_window->app_context().CallInUIThreadSynchronous([&]() {
          xe::ui::ImGuiDialog::ShowMessageBox(
              imgui_drawer, "NUI Troubleshooter",
              "The game has indicated there is a problem with NUI (Kinect).")
              ->Then(&fence);
        })) {
      kernel_state()->xam_state()->is_xam_dialog_present_.store(true);
      GuestScheduler::WaitOnFence(fence);
      kernel_state()->xam_state()->is_xam_dialog_present_.store(false);
    }
  }

  return X_ERROR_SUCCESS;
}
DECLARE_XAM_EXPORT1(XamShowNuiTroubleshooterUI, kNone, kStub);

dword_result_t XamShowNuiHardwareRequiredUI_entry(unknown_t unk1) {
  if (unk1 != 0) {
    return X_ERROR_INVALID_PARAMETER;
  }

  return XamShowNuiTroubleshooterUI_entry(0xff, 0, 0x400000);
}
DECLARE_XAM_EXPORT1(XamShowNuiHardwareRequiredUI, kNone, kImplemented);

dword_result_t XamShowNuiGuideUI_entry(unknown_t tracking_id, unknown_t unk2) {
  auto result = kernel_state()->nui()->NuiHudCheck(tracking_id);
  if (result) {
    return result;
  }
  /* Notes:
   - calls xeXamNuiHudCheck, if success call XamAppRequestLoadEx(4) and if
   succeed call XMsgSystemProcessCall and some sub function that ensures correct
   h_result is returned
   - if XamAppRequestLoadEx(4) fails return X_ERROR_ACCESS_DENIED
  */

  return X_ERROR_ACCESS_DENIED;
}
DECLARE_XAM_EXPORT1(XamShowNuiGuideUI, kNone, kStub);

XLanguage xeGetLanguage(bool extended_languages_support);

// Only XUI's string tables, which titles that don't link XUI can load through
// xam.
static std::mutex xui_lock;
static bool xui_initialized = false;
static std::unordered_set<uint32_t> xui_string_tables;

dword_result_t XuiInit_entry(lpdword_t params) {
  // The parameters start with their size.
  if (params && *params > 0xC) {
    return 0x8000FFFF;
  }
  std::lock_guard<std::mutex> lock(xui_lock);
  if (xui_initialized) {
    return 1;
  }
  xui_initialized = true;
  return X_E_SUCCESS;
}
DECLARE_XAM_EXPORT1(XuiInit, kUI, kSketchy);

dword_result_t XuiUninit_entry() {
  std::lock_guard<std::mutex> lock(xui_lock);
  xui_initialized = false;
  return X_E_SUCCESS;
}
DECLARE_XAM_EXPORT1(XuiUninit, kUI, kSketchy);

static std::optional<std::u16string> ReadXuiString(
    std::span<const uint8_t> data, size_t* offset, size_t length) {
  if (*offset + length * 2 > data.size()) {
    return std::nullopt;
  }
  std::u16string string(length, u'\0');
  for (size_t i = 0; i < length; ++i) {
    string[i] =
        char16_t(xe::load_and_swap<uint16_t>(data.data() + *offset + i * 2));
  }
  *offset += length * 2;
  return string;
}

// A file in an XUIZ package, the archive XUI resources keep their files in.
// Version 1 names the files in UTF-16 and version 3 in UTF-8, with the same
// entries otherwise.
static std::optional<std::span<const uint8_t>> FindXuiPackageFile(
    std::span<const uint8_t> package, const std::string_view name) {
  constexpr uint32_t kXuiPackageMagic = 0x5855495A;  // XUIZ
  if (package.size() < 0x16 ||
      xe::load_and_swap<uint32_t>(package.data()) != kXuiPackageMagic) {
    return std::nullopt;
  }
  const uint32_t version = xe::load_and_swap<uint32_t>(package.data() + 4);
  if (version != 1 && version != 3) {
    return std::nullopt;
  }
  const size_t data_start =
      0x16 + size_t(xe::load_and_swap<uint32_t>(package.data() + 0x10));
  const uint16_t file_count =
      xe::load_and_swap<uint16_t>(package.data() + 0x14);
  size_t offset = 0x16;
  for (uint16_t i = 0; i < file_count; ++i) {
    if (offset + 9 > package.size()) {
      return std::nullopt;
    }
    const uint32_t size = xe::load_and_swap<uint32_t>(package.data() + offset);
    const uint32_t file_offset =
        xe::load_and_swap<uint32_t>(package.data() + offset + 4);
    const size_t name_length = package[offset + 8];
    offset += 9;
    std::string file_name;
    if (version == 3) {
      if (offset + name_length > package.size()) {
        return std::nullopt;
      }
      file_name.assign(reinterpret_cast<const char*>(package.data() + offset),
                       name_length);
      if (!::utf8::is_valid(file_name)) {
        return std::nullopt;
      }
      offset += name_length;
    } else {
      auto wide_name = ReadXuiString(package, &offset, name_length);
      if (!wide_name) {
        return std::nullopt;
      }
      file_name = xe::to_utf8(*wide_name);
    }
    if (xe::utf8::equal_case(file_name, name)) {
      if (data_start + file_offset + size > package.size()) {
        return std::nullopt;
      }
      return package.subspan(data_start + file_offset, size);
    }
  }
  return std::nullopt;
}

// An XUIS string table, empty strings stand for missing ones. Version 1 has
// UTF-16 strings after their length and version 2 NUL-terminated UTF-8 ones.
static std::optional<std::vector<std::u16string>> ParseXuiStringTable(
    std::span<const uint8_t> data, uint8_t* out_flags) {
  constexpr uint32_t kXuiStringTableMagic = 0x58554953;  // XUIS
  if (data.size() < 0xC ||
      xe::load_and_swap<uint32_t>(data.data()) != kXuiStringTableMagic ||
      (data[4] != 1 && data[4] != 2)) {
    return std::nullopt;
  }
  const uint8_t version = data[4];
  const uint8_t flags = data[5];
  std::vector<std::u16string> strings(
      xe::load_and_swap<uint16_t>(data.data() + 0xA));
  size_t offset = 0xC;
  auto read_string = [&]() -> std::optional<std::u16string> {
    if (version == 2) {
      if (offset >= data.size()) {
        return std::nullopt;
      }
      const auto start = data.begin() + offset;
      const auto end = std::find(start, data.end(), uint8_t(0));
      if (end == data.end()) {
        return std::nullopt;
      }
      const size_t length = size_t(end - start);
      const std::string_view text(
          reinterpret_cast<const char*>(data.data() + offset), length);
      if (!::utf8::is_valid(text)) {
        return std::nullopt;
      }
      offset += length + 1;
      return xe::to_utf16(text);
    }
    if (offset + 2 > data.size()) {
      return std::nullopt;
    }
    const uint16_t length = xe::load_and_swap<uint16_t>(data.data() + offset);
    offset += 2;
    return ReadXuiString(data, &offset, length);
  };
  for (auto& string : strings) {
    auto value = read_string();
    if (!value) {
      return std::nullopt;
    }
    string = std::move(*value);
    // Indexed tables have nothing after the string, the others an id or a key.
    if (flags & 2) {
      continue;
    }
    if (flags & 1) {
      offset += 4;
    } else if (!read_string()) {
      return std::nullopt;
    }
  }
  if (offset > data.size()) {
    return std::nullopt;
  }
  *out_flags = flags;
  return strings;
}

X_HRESULT LoadXuiStringTable(XModule& module, std::string_view section,
                             std::string_view file_name, uint32_t* table_ptr) {
  auto memory = kernel_state()->memory();
  uint32_t section_data = 0;
  uint32_t section_size = 0;
  if (XFAILED(module.GetSection(section, &section_data, &section_size))) {
    return X_E_FAIL;
  }
  const std::span<const uint8_t> resource(
      memory->TranslateVirtual<const uint8_t*>(section_data), section_size);

  // XUI's locale follows the console language, a translation is in a folder
  // named after it.
  std::optional<std::span<const uint8_t>> localized;
  std::optional<std::span<const uint8_t>> unlocalized = resource;
  if (!file_name.empty()) {
    const uint32_t locale_ptr =
        kernel_state()->xam_state()->GetLanguageFallbackAddress(
            static_cast<uint32_t>(xeGetLanguage(false)));
    if (locale_ptr) {
      const std::string locale = xe::to_utf8(xe::load_and_swap<std::u16string>(
          memory->TranslateVirtual(locale_ptr)));
      if (!locale.empty()) {
        localized = FindXuiPackageFile(resource,
                                       locale + "\\" + std::string(file_name));
      }
    }
    unlocalized = FindXuiPackageFile(resource, file_name);
  }
  const auto& table_file = localized ? localized : unlocalized;
  if (!table_file) {
    return X_E_FAIL;
  }

  *table_ptr = 0;
  uint8_t flags = 0;
  auto strings = ParseXuiStringTable(*table_file, &flags);
  if (!strings) {
    return X_E_INVALIDARG;
  }
  // Strings a translation leaves empty come from the untranslated table.
  if (localized && unlocalized && (flags & 2)) {
    uint8_t unlocalized_flags = 0;
    auto fallback = ParseXuiStringTable(*unlocalized, &unlocalized_flags);
    if (fallback) {
      for (size_t i = 0; i < std::min(strings->size(), fallback->size()); ++i) {
        if ((*strings)[i].empty()) {
          (*strings)[i] = (*fallback)[i];
        }
      }
    }
  }

  // The string count, a pointer to each string or 0, then the strings.
  uint32_t table_size = 4 + 4 * uint32_t(strings->size());
  for (const auto& string : *strings) {
    if (!string.empty()) {
      table_size += uint32_t(string.size() + 1) * 2;
    }
  }
  const uint32_t table = memory->SystemHeapAlloc(table_size);
  if (!table) {
    return X_E_FAIL;
  }
  auto table_data = memory->TranslateVirtual<uint8_t*>(table);
  xe::store_and_swap<uint32_t>(table_data, uint32_t(strings->size()));
  uint32_t string_address = table + 4 + 4 * uint32_t(strings->size());
  for (size_t i = 0; i < strings->size(); ++i) {
    const auto& string = (*strings)[i];
    if (string.empty()) {
      xe::store_and_swap<uint32_t>(table_data + 4 + i * 4, 0);
      continue;
    }
    xe::store_and_swap<uint32_t>(table_data + 4 + i * 4, string_address);
    auto chars = memory->TranslateVirtual<char16_t*>(string_address);
    xe::copy_and_swap(chars, string.data(), string.size());
    chars[string.size()] = u'\0';
    string_address += uint32_t(string.size() + 1) * 2;
  }
  {
    std::lock_guard<std::mutex> lock(xui_lock);
    xui_string_tables.insert(table);
  }
  *table_ptr = table;
  return X_E_SUCCESS;
}

uint32_t LookupXuiStringTable(uint32_t table, uint32_t index) {
  {
    std::lock_guard<std::mutex> lock(xui_lock);
    if (!xui_string_tables.contains(table)) {
      return 0;
    }
  }
  auto table_data = kernel_state()->memory()->TranslateVirtual<uint8_t*>(table);
  if (index >= xe::load_and_swap<uint32_t>(table_data)) {
    return 0;
  }
  return xe::load_and_swap<uint32_t>(table_data + 4 + index * 4);
}

dword_result_t XuiLoadStringTableFromFile_entry(lpu16string_t path,
                                                lpdword_t table_ptr) {
  if (!path || !table_ptr) {
    return X_E_INVALIDARG;
  }
  // section://<module handle>,<section>#<file in its package>
  const std::string url = xe::to_utf8(path.value());
  constexpr std::string_view kSectionScheme = "section://";
  if (!xe::utf8::starts_with_case(url, kSectionScheme)) {
    XELOGW("XuiLoadStringTableFromFile: unsupported path {}", url);
    return X_E_FAIL;
  }
  std::string_view location =
      std::string_view(url).substr(kSectionScheme.size());
  const size_t comma = location.find(',');
  uint32_t hmodule = 0;
  if (comma == std::string_view::npos ||
      std::from_chars(location.data(), location.data() + comma, hmodule, 16)
              .ptr != location.data() + comma ||
      !hmodule) {
    return X_E_FAIL;
  }
  location.remove_prefix(comma + 1);
  const size_t hash = location.find('#');
  const std::string section(location.substr(0, hash));
  const std::string_view file_name = hash == std::string_view::npos
                                         ? std::string_view()
                                         : location.substr(hash + 1);

  auto module = XModule::GetFromHModule(
      kernel_state(), kernel_state()->memory()->TranslateVirtual(hmodule));
  if (!module) {
    return X_E_FAIL;
  }
  uint32_t table = *table_ptr;
  const X_HRESULT result =
      LoadXuiStringTable(*module, section, file_name, &table);
  *table_ptr = table;
  return result;
}
DECLARE_XAM_EXPORT1(XuiLoadStringTableFromFile, kUI, kSketchy);

pointer_result_t XuiLookupStringTableByIndex_entry(dword_t table,
                                                   dword_t index) {
  return LookupXuiStringTable(table, index);
}
DECLARE_XAM_EXPORT1(XuiLookupStringTableByIndex, kUI, kImplemented);

dword_result_t XuiFreeStringTable_entry(dword_t table) {
  {
    std::lock_guard<std::mutex> lock(xui_lock);
    if (!xui_string_tables.erase(table)) {
      return X_E_INVALIDARG;
    }
  }
  kernel_state()->memory()->SystemHeapFree(table);
  return X_E_SUCCESS;
}
DECLARE_XAM_EXPORT1(XuiFreeStringTable, kUI, kImplemented);

}  // namespace xam
}  // namespace kernel
}  // namespace xe

DECLARE_XAM_EMPTY_REGISTER_EXPORTS(UI);
