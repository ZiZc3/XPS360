/**
 * XPS360: no desktop file dialog on the PS5; the XPS360 home screen picks games.
 */
#include "xenia/ui/file_picker.h"

namespace xe {
namespace ui {

std::unique_ptr<FilePicker> FilePicker::Create() { return nullptr; }

}  // namespace ui
}  // namespace xe
