/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#include "xenia/patcher/patch_db.h"

#include <algorithm>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "xenia/base/cvar.h"
#include "xenia/base/embedded_bundle.h"
#include "xenia/base/filesystem.h"
#include "xenia/base/logging.h"
#include "xenia/config.h"
#include "xenia/memory.h"
#if XE_PLATFORM_PS5
#include "xenia/base/xps360_gamefix.h"  // XPS360 gfx include
#include <chrono>  // XPS360 gpatch include
#include <cstdio>
#include <set>
#endif

#include "embedded_bundle_edge_patches.h"
#include "embedded_bundle_patches.h"

DEFINE_bool(apply_patches, true, "Enables custom patching functionality",
            "General");
#if XE_PLATFORM_PS5  // XPS360 gfx cvar
DEFINE_bool(ps5_game_fixes, true,
            "XPS360 gfx: built-in per-game default fixes (by title id + "
            "module hash): listed games get their known patches and options "
            "turned on (e.g. Gears of War: Black Shading Fix + "
            "xenos_sample_positions). A local patch file or a settings file "
            "that sets the same patch / option wins. false = the whole list "
            "off.",
            "General");
#endif

#if XE_PLATFORM_PS5  // XPS360 gpatch cvar
DEFINE_string(ps5_game_patches, "",
              "XPS360 gpatch: this game's choices for the bundled community "
              "patches (xenia-canary/game-patches), written by Game Options > "
              "Patches into the game's own toml: \"+Name|-Name\" (+ on, - "
              "off). A patch it does not name is OFF; a built-in fix or your "
              "own patch file in /data/xps360/patches keeps its own setting.",
              "General");
#endif

namespace xe {
namespace patcher {

#if XE_PLATFORM_PS5  // XPS360 gpatch decl
void Xps360GamePatchesOff(const std::filesystem::path& patches_dir,
                          uint32_t title_id, uint64_t hash,
                          std::vector<PatchFileEntry>& title_patches);
void Xps360GamePatchesChoices(uint32_t title_id, uint64_t hash,
                              std::vector<PatchFileEntry>& title_patches,
                              double read_ms);
#endif

#if XE_PLATFORM_PS5  // XPS360 gfx decl
void Xps360GamefixPatches(const std::filesystem::path& patches_dir,
                          uint32_t title_id, uint64_t hash,
                          std::vector<PatchFileEntry>& title_patches);
#endif

namespace {

const std::regex kPatchFilenameRegex("^[A-Fa-f0-9]{8}.*\\.patch\\.toml$");

// Hands every readable .patch.toml in dir to visit as (filename, contents).
template <typename Fn>
void ForEachPatchFileInDir(const std::filesystem::path& dir, Fn&& visit) {
  if (!std::filesystem::exists(dir) || !std::filesystem::is_directory(dir)) {
    return;
  }
  for (const auto& fi : xe::filesystem::ListFiles(dir)) {
    std::string filename = xe::path_to_utf8(fi.name);
    if (!std::regex_match(filename, kPatchFilenameRegex)) {
      continue;
    }
    std::string contents = xe::filesystem::ReadAllText(fi.path / fi.name);
    if (contents.empty()) {
      continue;
    }
    visit(std::move(filename), std::move(contents));
  }
}

}  // namespace

PatchDB::PatchDB(std::filesystem::path patches_dir)
    : patches_dir_(std::move(patches_dir)) {}

PatchDB::~PatchDB() {}

PatchFileEntry PatchDB::ReadPatchFromString(
    const std::string& filename, std::string_view toml_content) const {
  PatchFileEntry patch_file;
  toml::parse_result patch_toml_fields;

  try {
    patch_toml_fields = toml::parse(toml_content);
  } catch (...) {
    XELOGE("PatchDB: Cannot parse patch file: {}", filename);
    patch_file.title_id = -1;
    return patch_file;
  };

  auto title_name = patch_toml_fields.get_as<std::string>("title_name");
  auto title_id = patch_toml_fields.get_as<std::string>("title_id");
  auto hashes_node = patch_toml_fields.get("hash");

  if (!title_name || !title_id || !hashes_node) {
    XELOGE("PatchDB: Cannot load patch file: {}", filename);
    patch_file.title_id = -1;
    return patch_file;
  }

  patch_file.title_id = strtoul(title_id->get().c_str(), NULL, 16);
  patch_file.title_name = title_name->get();
  ReadHashes(patch_file, hashes_node);

  auto patch_array = patch_toml_fields.get("patch");
  if (!patch_array || !patch_array->is_array()) {
    return patch_file;
  }

  for (const auto& patch_entry : *patch_array->as_array()) {
    if (!patch_entry.is_table()) {
      continue;
    }

    PatchInfoEntry patch = PatchInfoEntry();
    ReadPatchHeader(patch, patch_entry.as_table());
    patch_file.patch_info.push_back(patch);
  }
  return patch_file;
}

bool PatchDB::ReadPatchData(std::vector<PatchDataEntry>& patch_data,
                            const std::pair<std::string, PatchData> data_type,
                            const toml::table* patch_fields) const {
  auto patch_data_fields = patch_fields->get_as<toml::array>(data_type.first);
  if (!patch_data_fields) {
    return true;
  }

  for (const auto& patch_data_table : *patch_data_fields) {
    if (!patch_data_table.is_table()) {
      continue;
    }

    auto table = patch_data_table.as_table();
    auto address =
        static_cast<uint32_t>(table->get_as<int64_t>("address")->get());
    size_t alloc_size = (size_t)data_type.second.size;

    switch (data_type.second.type) {
      case PatchDataType::kBE8: {
        uint16_t value =
            static_cast<uint16_t>(table->get_as<int64_t>("value")->get());
        patch_data.push_back({address, PatchDataValue(alloc_size, value)});
        break;
      }
      case PatchDataType::kBE16: {
        uint16_t value =
            static_cast<uint16_t>(table->get_as<int64_t>("value")->get());
        patch_data.push_back(
            {address, PatchDataValue(alloc_size, xe::byte_swap(value))});
        break;
      }
      case PatchDataType::kBE32: {
        uint32_t value =
            static_cast<uint32_t>(table->get_as<int64_t>("value")->get());
        patch_data.push_back(
            {address, PatchDataValue(alloc_size, xe::byte_swap(value))});
        break;
      }
      case PatchDataType::kBE64: {
        uint64_t value = table->get_as<int64_t>("value")->get();
        patch_data.push_back(
            {address, PatchDataValue(alloc_size, xe::byte_swap(value))});
        break;
      }
      case PatchDataType::kF64: {
        const auto value_field = table->get("value");
        double value = 0.0;
        if (value_field->is_floating_point()) {
          value = value_field->as_floating_point()->get();
        }
        if (value_field->is_integer()) {
          value = static_cast<double>(value_field->as_integer()->get());
        }

        patch_data.push_back(
            {address, PatchDataValue(alloc_size, xe::byte_swap(value))});
        break;
      }
      case PatchDataType::kF32: {
        const auto value_field = table->get("value");
        float value = 0.0f;
        if (value_field->is_floating_point()) {
          value = static_cast<float>(value_field->as_floating_point()->get());
        }
        if (value_field->is_integer()) {
          value = static_cast<float>(value_field->as_integer()->get());
        }

        patch_data.push_back(
            {address, PatchDataValue(alloc_size, xe::byte_swap(value))});
        break;
      }
      case PatchDataType::kString: {
        std::string value = table->get_as<std::string>("value")->get();
        patch_data.push_back({address, PatchDataValue(value)});
        break;
      }
      case PatchDataType::kU16String: {
        std::u16string value =
            xe::to_utf16(table->get_as<std::string>("value")->get());
        patch_data.push_back({address, PatchDataValue(value)});
        break;
      }
      case PatchDataType::kByteArray: {
        std::vector<uint8_t> data;
        const std::string value = table->get_as<std::string>("value")->get();

        bool success = string_util::hex_string_to_array(data, value);
        if (!success) {
          XELOGW("PatchDB: Cannot convert hex string to byte array! Skipping",
                 address);
          return false;
        }
        patch_data.push_back({address, PatchDataValue(data)});
        break;
      }
      default: {
        XELOGW("PatchDB: Unknown patch data type for address {:08X}! Skipping",
               address);
        return false;
      }
    }
  }
  return true;
}

std::vector<PatchFileEntry> PatchDB::GetTitlePatches(
    const uint32_t title_id, const std::optional<uint64_t> hash) {
  std::vector<PatchFileEntry> title_patches;
  if (!cvars::apply_patches) {
    return title_patches;
  }
#if XE_PLATFORM_PS5  // XPS360 gpatch clock
  const auto xps360_t0 = std::chrono::steady_clock::now();
#endif

  for (auto& file : EnumeratePatchesForTitle(patches_dir_, title_id)) {
    if (std::ranges::find(file.entry.hashes, hash) ==
        file.entry.hashes.cend()) {
      continue;
    }
    file.entry.filename = std::move(file.filename);
    title_patches.push_back(std::move(file.entry));
  }

#if XE_PLATFORM_PS5  // XPS360 gpatch off: bundled patches start OFF
  if (hash) {
    Xps360GamePatchesOff(patches_dir_, title_id, *hash, title_patches);
  }
#endif
#if XE_PLATFORM_PS5  // XPS360 gfx call: built-in default patches
  if (hash) {
    Xps360GamefixPatches(patches_dir_, title_id, *hash, title_patches);
  }
#endif
#if XE_PLATFORM_PS5  // XPS360 gpatch choices: the game's own toml decides
  if (hash) {
    Xps360GamePatchesChoices(
        title_id, *hash, title_patches,
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - xps360_t0)
            .count());
  }
#endif
  return title_patches;
}

void PatchDB::ReadHashes(PatchFileEntry& patch_entry,
                         const toml::node* hashes_node) const {
  auto add_hash = [&patch_entry](const toml::node* hash_node) {
    if (!hash_node->is_string()) {
      return;
    }

    const auto string_hash = hash_node->as_string()->get();
    if (string_hash.empty()) {
      return;
    }

    patch_entry.hashes.push_back(
        xe::string_util::from_string<uint64_t>(string_hash, true));
  };

  if (hashes_node->is_value()) {
    add_hash(hashes_node);
  }

  if (hashes_node->is_array()) {
    for (const auto& hash_entry : *hashes_node->as_array()) {
      add_hash(&hash_entry);
    }
  }
}

void PatchDB::ReadPatchHeader(PatchInfoEntry& patch_info,
                              const toml::table* patch_fields) const {
  std::string patch_name = {};
  std::string patch_desc = {};
  std::string patch_author = {};
  bool is_enabled = false;

  if (patch_fields->contains("name")) {
    patch_name = patch_fields->get_as<std::string>("name")->get();
  }
  if (patch_fields->contains("desc")) {
    patch_desc = patch_fields->get_as<std::string>("desc")->get();
  }
  if (patch_fields->contains("author")) {
    patch_author = patch_fields->get_as<std::string>("author")->get();
  }
  if (patch_fields->contains("is_enabled")) {
    is_enabled = patch_fields->get_as<bool>("is_enabled")->get();
  }

  patch_info.id = 0;  // Todo(Gliniak): Implement id for future GUI stuff
  patch_info.patch_name = patch_name;
  patch_info.patch_desc = patch_desc;
  patch_info.patch_author = patch_author;
  patch_info.is_enabled = is_enabled;

  // Iterate through all available data sizes
  for (const auto& patch_data_type : patch_data_types_size_) {
    bool success =
        ReadPatchData(patch_info.patch_data, patch_data_type, patch_fields);

    if (!success) {
      XELOGE("PatchDB: Cannot read patch {}", patch_name);
      break;
    }
  }
}

namespace {

const std::regex kPatchHeaderRegex(R"(^\s*\[\[\s*patch\s*\]\]\s*(#[^\n]*)?$)");
const std::regex kTableHeaderRegex(R"(^\s*\[)");
const std::regex kEnabledRegex(
    R"((^\s*is_enabled\s*=\s*)(true|false)([^\n]*)$)");

// A patch file's lines before its first [[patch]], then each patch's lines.
struct PatchFileText {
  std::vector<std::string> header;
  std::vector<std::vector<std::string>> patches;
};

PatchFileText SplitPatchFile(std::string_view text) {
  PatchFileText file;
  std::stringstream stream{std::string(text)};
  std::string line;
  while (std::getline(stream, line)) {
    if (std::regex_match(line, kPatchHeaderRegex)) {
      file.patches.emplace_back();
    }
    (file.patches.empty() ? file.header : file.patches.back())
        .push_back(std::move(line));
  }
  return file;
}

// Sets is_enabled in the patch's own table, adding it when the patch has none.
void SetPatchEnabled(std::vector<std::string>& patch, bool enabled) {
  const std::string value = enabled ? "true" : "false";
  for (size_t i = 1; i < patch.size(); ++i) {
    if (std::regex_search(patch[i], kTableHeaderRegex)) {
      break;
    }
    std::smatch match;
    if (std::regex_match(patch[i], match, kEnabledRegex)) {
      patch[i] = match[1].str() + value + match[3].str();
      return;
    }
  }
  const bool crlf = patch[0].ends_with('\r');
  patch.insert(patch.begin() + 1,
               "    is_enabled = " + value + (crlf ? "\r" : ""));
}

// Decompresses + parses the embedded bundles once and indexes by title_id.
// The bundles are compiled in and immutable so the cache lives forever.
struct BundledIndex {
  std::vector<PatchSourceFile> all;
  std::unordered_map<uint32_t, std::vector<size_t>> by_title;
};

const BundledIndex& GetBundledIndex() {
  static const BundledIndex index = []() {
    BundledIndex idx;
    PatchDB scratch{std::filesystem::path()};
    // game-patches goes first so an edge file of the same name merges into it
    // with edge's patches winning.
    using Bundle = std::pair<const unsigned char*, size_t>;
    for (const auto& [bundle_data, bundle_size] :
         {Bundle{xe::embedded_bundle_patches::kBundleData,
                 xe::embedded_bundle_patches::kBundleSize},
          Bundle{xe::embedded_bundle_edge_patches::kBundleData,
                 xe::embedded_bundle_edge_patches::kBundleSize}}) {
      EmbeddedBundle bundle(bundle_data, bundle_size);
      if (!bundle.ok()) {
        XELOGE("BundledIndex: bundle decompress failed");
        continue;
      }
      bundle.ForEach([&](std::string_view name, std::string_view data) {
        std::string filename(name);
        if (!filename.ends_with(".patch.toml")) {
          return;
        }
        PatchFileEntry entry = scratch.ReadPatchFromString(filename, data);
        if (entry.title_id == static_cast<uint32_t>(-1)) {
          return;
        }
        auto same =
            std::ranges::find(idx.all, filename, &PatchSourceFile::filename);
        if (same != idx.all.end() && same->entry.title_id == entry.title_id) {
          if (auto merged = MergePatchFiles(data, same->toml_content, false)) {
            same->toml_content = std::move(*merged);
          } else {
            XELOGW("PatchDB: Bundled {} doesn't merge, using edge's", filename);
            same->toml_content = std::string(data);
          }
          same->entry =
              scratch.ReadPatchFromString(filename, same->toml_content);
          return;
        }
        PatchSourceFile file;
        file.filename = std::move(filename);
        file.toml_content = std::string(data);
        file.entry = std::move(entry);
        idx.all.push_back(std::move(file));
      });
    }
    std::sort(idx.all.begin(), idx.all.end(),
              [](const PatchSourceFile& a, const PatchSourceFile& b) {
                return a.filename < b.filename;
              });
    for (size_t i = 0; i < idx.all.size(); ++i) {
      idx.by_title[idx.all[i].entry.title_id].push_back(i);
    }
    return idx;
  }();
  return index;
}

std::vector<PatchSourceFile> EnumerateBundledPatchesForTitle(
    uint32_t title_id) {
  std::vector<PatchSourceFile> out;
  const auto& idx = GetBundledIndex();
  auto it = idx.by_title.find(title_id);
  if (it == idx.by_title.end()) {
    return out;
  }
  out.reserve(it->second.size());
  for (size_t i : it->second) {
    out.push_back(idx.all[i]);
  }
  return out;
}

std::vector<PatchSourceFile> EnumerateLocalPatchesForTitle(
    const std::filesystem::path& patches_dir, uint32_t title_id) {
  std::vector<PatchSourceFile> out;
  // The title id inside the file decides ownership, not the filename prefix.
  PatchDB scratch{std::filesystem::path()};
  ForEachPatchFileInDir(
      patches_dir, [&](std::string filename, std::string contents) {
        PatchFileEntry entry = scratch.ReadPatchFromString(filename, contents);
        if (entry.title_id != title_id) {
          return;
        }
        PatchSourceFile file;
        file.filename = std::move(filename);
        file.toml_content = std::move(contents);
        file.entry = std::move(entry);
        out.push_back(std::move(file));
      });
  std::sort(out.begin(), out.end(),
            [](const PatchSourceFile& a, const PatchSourceFile& b) {
              return a.filename < b.filename;
            });
  return out;
}

}  // namespace

#if XE_PLATFORM_PS5  // XPS360 gpatch funcs
std::vector<Xps360PatchChoice> Xps360ParsePatchChoices(std::string_view text) {
  std::vector<Xps360PatchChoice> out;
  size_t at = 0;
  while (at < text.size()) {
    size_t bar = text.find('|', at);
    if (bar == std::string_view::npos) bar = text.size();
    std::string_view t = text.substr(at, bar - at);
    at = bar + 1;
    while (!t.empty() && (t.front() == ' ' || t.front() == '\t')) {
      t.remove_prefix(1);
    }
    while (!t.empty() &&
           (t.back() == ' ' || t.back() == '\t' || t.back() == '\r')) {
      t.remove_suffix(1);
    }
    if (t.empty()) continue;
    Xps360PatchChoice c;
    c.on = t.front() != '-';
    if (t.front() == '+' || t.front() == '-') t.remove_prefix(1);
    if (t.empty()) continue;
    c.name = std::string(t);
    auto it = std::find_if(out.begin(), out.end(), [&c](const auto& o) {
      return o.name == c.name;
    });
    if (it != out.end()) {
      *it = std::move(c);  // the last choice of a name wins
    } else {
      out.push_back(std::move(c));
    }
  }
  return out;
}

std::string Xps360FormatPatchChoices(
    const std::vector<Xps360PatchChoice>& list) {
  std::string out;
  for (const Xps360PatchChoice& c : list) {
    if (c.name.empty()) continue;
    if (!out.empty()) out += '|';
    out += c.on ? '+' : '-';
    out += c.name;
  }
  return out;
}

bool Xps360EdgeDefaultOn(const std::string& filename, const std::string& name) {
  static const std::set<std::string> on = [] {
    std::set<std::string> s;
    EmbeddedBundle bundle(xe::embedded_bundle_edge_patches::kBundleData,
                          xe::embedded_bundle_edge_patches::kBundleSize);
    if (!bundle.ok()) return s;
    PatchDB scratch{std::filesystem::path()};
    bundle.ForEach([&](std::string_view fname, std::string_view data) {
      std::string f(fname);
      if (!f.ends_with(".patch.toml")) return;
      const PatchFileEntry e = scratch.ReadPatchFromString(f, data);
      for (const PatchInfoEntry& p : e.patch_info) {
        if (p.is_enabled) s.insert(f + '\n' + p.patch_name);
      }
    });
    return s;
  }();
  return on.count(filename + '\n' + name) != 0;
}

bool Xps360PatchNeedsBigEdram(std::string_view desc) {  // XPS360 fable
  static constexpr std::string_view kKey = "edram_tile_count";
  if (desc.size() < kKey.size()) return false;
  for (size_t i = 0; i + kKey.size() <= desc.size(); ++i) {
    size_t j = 0;
    for (; j < kKey.size(); ++j) {
      char c = desc[i + j];
      if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
      if (c != kKey[j]) break;
    }
    if (j == kKey.size()) return true;
  }
  return false;
}

bool Xps360PatchChangesResolution(std::string_view name,
                                  std::string_view desc) {  // XPS360 res
  if (Xps360PatchNeedsBigEdram(desc)) return true;
  auto lower = [](std::string_view s) {
    std::string o(s);
    for (char& c : o) {
      if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    }
    return o;
  };
  const std::string n = lower(name), d = lower(desc);
  // XPS360 tpack: bug fixes that only shrink a buffer to fix a picture fault
  // (de Blob 2 "Horizontal Line Fix") are not resolution features.
  if (n.find("line fix") != std::string::npos) return false;
  auto digit = [](char c) { return c >= '0' && c <= '9'; };
  auto alnum = [&digit](char c) { return digit(c) || (c >= 'a' && c <= 'z'); };
  // "1280x720": 3-4 digits, 'x', 3-4 digits.
  auto has_size = [&digit](const std::string& s) {
    for (size_t i = 0; i < s.size(); ++i) {
      if (s[i] != 'x' || i < 3) continue;
      size_t a = 0, b = 0;
      while (a < i && a < 5 && digit(s[i - 1 - a])) ++a;
      while (i + 1 + b < s.size() && b < 5 && digit(s[i + 1 + b])) ++b;
      if (a >= 3 && a <= 4 && b >= 3 && b <= 4) return true;
    }
    return false;
  };
  // "720p" / "1080p" / "4k" as their own word.
  auto has_lines = [&digit, &alnum](const std::string& s) {
    for (size_t i = 0; i < s.size(); ++i) {
      if (s[i] != 'p' && s[i] != 'k') continue;
      size_t a = 0;
      while (a < i && digit(s[i - 1 - a])) ++a;
      const bool ok_len = s[i] == 'p' ? (a == 3 || a == 4)
                                      : (a == 1 && s[i - 1] == '4');
      if (!ok_len) continue;
      if (i - a > 0 && alnum(s[i - a - 1])) continue;
      if (i + 1 < s.size() && s[i + 1] >= 'a' && s[i + 1] <= 'z') continue;
      return true;
    }
    return false;
  };
  static constexpr std::string_view kKeep[] = {
      "scaling", "upscal",         "post", "low-res",
      "shadow",  "depth of field", "blur", "occlusion"};
  bool keep = false;
  for (std::string_view k : kKeep) keep |= n.find(k) != std::string::npos;
  if (!keep && (n.find("resolution") != std::string::npos || has_size(n) ||
                has_lines(n))) {
    return true;
  }
  for (std::string_view k : {std::string_view("resolution to "),
                             std::string_view("resolution from ")}) {
    const size_t at = d.find(k);
    if (at != std::string::npos && at + k.size() < d.size() &&
        digit(d[at + k.size()])) {
      return true;
    }
  }
  return false;
}

// Bundled community patches are OFF until the game's toml turns one on: a
// patch that is on as shipped stays on only when it is Edge's own or the
// user's own patch file names it.
void Xps360GamePatchesOff(const std::filesystem::path& patches_dir,
                          uint32_t title_id, uint64_t hash,
                          std::vector<PatchFileEntry>& title_patches) {
  std::set<std::string> user;
  bool user_read = false;
  for (PatchFileEntry& f : title_patches) {
    for (PatchInfoEntry& p : f.patch_info) {
      if (!p.is_enabled || Xps360EdgeDefaultOn(f.filename, p.patch_name)) {
        continue;
      }
      if (!user_read) {
        for (const PatchSourceFile& lf :
             EnumerateLocalPatchesForTitle(patches_dir, title_id)) {
          for (const PatchInfoEntry& lp : lf.entry.patch_info) {
            user.insert(lf.filename + '\n' + lp.patch_name);
          }
        }
        user_read = true;
      }
      if (user.count(f.filename + '\n' + p.patch_name)) continue;
      p.is_enabled = false;
      XELOGI(
          "XPS360 gpatch: title {:08X} module {:016X} -> '{}' is on in the "
          "bundled file {}, kept OFF (not chosen in Game Options)",
          title_id, hash, p.patch_name, f.filename);
    }
  }
}

// The game's own choices (ps5_game_patches) win over the defaults above and
// the built-in fix list.
void Xps360GamePatchesChoices(uint32_t title_id, uint64_t hash,
                              std::vector<PatchFileEntry>& title_patches,
                              double read_ms) {
  static bool first_module = true;
  const bool first = first_module;
  first_module = false;
  const std::vector<Xps360PatchChoice> choices =
      Xps360ParsePatchChoices(std::string(cvars::ps5_game_patches));
  std::vector<bool> used(choices.size());
  size_t total = 0;
  std::string on_names;
  for (PatchFileEntry& f : title_patches) {
    for (PatchInfoEntry& p : f.patch_info) {
      ++total;
      for (size_t i = 0; i < choices.size(); ++i) {
        if (choices[i].name != p.patch_name) continue;
        used[i] = true;
        XELOGI(
            "XPS360 gpatch: title {:08X} module {:016X} -> '{}' {} (your "
            "choice in Game Options; {} as shipped; {})",
            title_id, hash, p.patch_name, choices[i].on ? "ON" : "off",
            p.is_enabled ? "on" : "off", f.filename);
        p.is_enabled = choices[i].on;
      }
      if (p.is_enabled &&
          Xps360PatchChangesResolution(p.patch_name, p.patch_desc)) {
        // XPS360 res: resolution patches (and extended-EDRAM ones: 2048
        // EDRAM tiles only, the surfaces would wrap) are never applied;
        // XPS360's own resolution scale replaces them.
        p.is_enabled = false;
        XELOGW(
            "XPS360 res: title {:08X} module {:016X} -> '{}' changes the "
            "resolution{} (its file: \"{}\"), not supported here: kept OFF",
            title_id, hash, p.patch_name,
            Xps360PatchNeedsBigEdram(p.patch_desc)
                ? " and needs extended EDRAM"
                : "",
            p.patch_desc);
      }
#if XE_PLATFORM_PS5  // XPS360 f2perf: Fable II dynamic 60
      if (p.is_enabled && title_id == 0x4D5307F1 &&
          hash == 0x4145F96D2DEE2AB5ull && p.patch_name == "60 FPS" &&
          cvars::ps5_fable2_dyn60) {
        p.is_enabled = false;
        xe::xps360_gamefix::dyn60_armed.store(1, std::memory_order_relaxed);
        XELOGI(
            "XPS360 f2perf: title {:08X} module {:016X} -> '60 FPS' runs as "
            "dynamic 60: 60 fps while the game holds it, an even 30 (the Xbox "
            "360's own rate) where it can't (ps5_fable2_dyn60 = false: the "
            "fixed patch)",
            title_id, hash);
      }
#endif
      if (p.is_enabled) {
        on_names += (on_names.empty() ? "'" : ", '") + p.patch_name + "'";
      }
    }
  }
  if (first) {
    for (size_t i = 0; i < choices.size(); ++i) {
      if (used[i]) continue;
      XELOGW(
          "XPS360 gpatch: title {:08X} module {:016X} -> '{}' ({}) is not a "
          "patch of this module (another version of the game?), not applied",
          title_id, hash, choices[i].name, choices[i].on ? "on" : "off");
    }
  }
  if (first || total) {
    XELOGI(
        "XPS360 gpatch: title {:08X} module {:016X}: {} patches for this "
        "module in {} files, {} -> {}; patch list read in {:.1f} ms",
        title_id, hash, total, title_patches.size(),
        on_names.empty() ? std::string("none on") : "on: " + on_names,
        on_names.empty() ? "nothing applied" : "applied below",
        read_ms);
  }
  if (first) {
    // The launcher shows the patches of this disc's version (options.cc).
    const char* path = "/data/xps360/launcher/module_hashes.txt";
    const std::string line = fmt::format("{:08X} {:016X}", title_id, hash);
    const std::string have = xe::filesystem::ReadAllText(path);
    if (have.find(line) == std::string::npos) {
      if (FILE* out = std::fopen(path, "ab")) {
        std::fputs((line + "\n").c_str(), out);
        std::fclose(out);
      }
    }
  }
}
#endif

#if XE_PLATFORM_PS5  // XPS360 gfx patches
// The list's patches for this module, in its bundled file: on, unless a local
// patch file for this module names the patch (the user's is_enabled stays) or
// the list is off.
void Xps360GamefixPatches(const std::filesystem::path& patches_dir,
                          uint32_t title_id, uint64_t hash,
                          std::vector<PatchFileEntry>& title_patches) {
  const xps360_gamefix::Entry* e = xps360_gamefix::Find(title_id, hash);
  if (!e || !e->patches[0]) {
    return;
  }
  PatchFileEntry* file = nullptr;
  for (PatchFileEntry& f : title_patches) {
    if (f.filename == e->patch_file) {
      file = &f;
      break;
    }
  }
  std::vector<PatchSourceFile> local;
  bool local_read = false;
  for (const char* name : e->patches) {
    if (!name) {
      break;
    }
    PatchInfoEntry* patch = nullptr;
    if (file) {
      for (PatchInfoEntry& p : file->patch_info) {
        if (p.patch_name == name) {
          patch = &p;
          break;
        }
      }
    }
    if (!patch) {
      XELOGW(
          "XPS360 gamefix: title {:08X} module {:016X} -> patch '{}' not found "
          "({} {}), not applied",
          title_id, hash, name, e->patch_file,
          file ? "has no patch of that name" : "is not in the patch list");
      continue;
    }
    if (!cvars::ps5_game_fixes) {
      XELOGI(
          "XPS360 gamefix: title {:08X} module {:016X} -> patch '{}' skipped "
          "(list off: ps5_game_fixes = false; is_enabled = {})",
          title_id, hash, name, patch->is_enabled);
      continue;
    }
    if (!local_read) {
      local = EnumerateLocalPatchesForTitle(patches_dir, title_id);
      local_read = true;
    }
    const PatchSourceFile* user = nullptr;
    bool user_on = false;
    for (const PatchSourceFile& lf : local) {
      if (lf.filename != e->patch_file &&
          std::ranges::find(lf.entry.hashes, hash) == lf.entry.hashes.cend()) {
        continue;
      }
      for (const PatchInfoEntry& lp : lf.entry.patch_info) {
        if (lp.patch_name == name) {
          user = &lf;
          user_on = lp.is_enabled;
        }
      }
    }
    if (user) {
      XELOGI(
          "XPS360 gamefix: title {:08X} module {:016X} -> patch '{}' skipped "
          "(user override: is_enabled = {} in local patch file '{}')",
          title_id, hash, name, user_on, user->filename);
      continue;
    }
    patch->is_enabled = true;
    XELOGI(
        "XPS360 gamefix: title {:08X} module {:016X} -> patch '{}' ON "
        "(built-in default, {})",
        title_id, hash, name, e->name);
  }
}
#endif

std::vector<PatchSourceFile> EnumeratePatchesForTitle(
    const std::filesystem::path& patches_dir, uint32_t title_id) {
  std::vector<PatchSourceFile> files =
      EnumerateBundledPatchesForTitle(title_id);
  const size_t bundled_count = files.size();
  PatchDB scratch{std::filesystem::path()};
  for (auto& local : EnumerateLocalPatchesForTitle(patches_dir, title_id)) {
    const auto bundled_end = files.begin() + bundled_count;
    auto bundled = std::find_if(files.begin(), bundled_end,
                                [&local](const PatchSourceFile& file) {
                                  return file.filename == local.filename;
                                });
    if (bundled == bundled_end) {
      files.push_back(std::move(local));
      continue;
    }
    auto merged =
        MergePatchFiles(bundled->toml_content, local.toml_content, true);
    if (!merged) {
      XELOGW("PatchDB: {} doesn't merge with its bundled file, using it as is",
             local.filename);
      *bundled = std::move(local);
      continue;
    }
    bundled->toml_content = std::move(*merged);
    bundled->entry =
        scratch.ReadPatchFromString(bundled->filename, bundled->toml_content);
  }
  return files;
}

std::optional<std::string> MergePatchFiles(std::string_view base,
                                           std::string_view extra,
                                           bool keep_extra_enabled) {
  PatchDB scratch{std::filesystem::path()};
  const PatchFileEntry base_entry =
      scratch.ReadPatchFromString(std::string(), base);
  const PatchFileEntry extra_entry =
      scratch.ReadPatchFromString(std::string(), extra);
  PatchFileText base_text = SplitPatchFile(base);
  const PatchFileText extra_text = SplitPatchFile(extra);
  // Pairing goes by the parsed patches so each has to be one [[patch]] block.
  auto lines_up = [](const PatchFileEntry& entry, const PatchFileText& text) {
    return entry.title_id != static_cast<uint32_t>(-1) &&
           entry.patch_info.size() == text.patches.size();
  };
  if (!lines_up(base_entry, base_text) || !lines_up(extra_entry, extra_text)) {
    return std::nullopt;
  }

  // The nth patch of a name pairs with the nth patch of that name in extra.
  std::map<std::string, std::vector<size_t>> extra_by_name;
  for (size_t i = 0; i < extra_entry.patch_info.size(); ++i) {
    extra_by_name[extra_entry.patch_info[i].patch_name].push_back(i);
  }
  std::vector<bool> paired(extra_entry.patch_info.size());
  std::map<std::string, size_t> seen;
  std::vector<std::string> lines = std::move(base_text.header);
  for (size_t i = 0; i < base_text.patches.size(); ++i) {
    const PatchInfoEntry& patch = base_entry.patch_info[i];
    auto& patch_lines = base_text.patches[i];
    const size_t nth = seen[patch.patch_name]++;
    if (auto it = extra_by_name.find(patch.patch_name);
        it != extra_by_name.end() && nth < it->second.size()) {
      const size_t j = it->second[nth];
      paired[j] = true;
      if (keep_extra_enabled) {
        SetPatchEnabled(patch_lines, extra_entry.patch_info[j].is_enabled);
      }
    }
    lines.insert(lines.end(), patch_lines.begin(), patch_lines.end());
  }
  for (size_t j = 0; j < extra_text.patches.size(); ++j) {
    if (!paired[j]) {
      lines.insert(lines.end(), extra_text.patches[j].begin(),
                   extra_text.patches[j].end());
    }
  }

  std::string merged;
  for (const auto& line : lines) {
    merged += line;
    merged += '\n';
  }
  return merged;
}

std::string PatchDisplayName(const PatchSourceFile& file) {
  std::string display = file.filename;
  if (auto dash = display.find(" - "); dash != std::string::npos) {
    display = display.substr(dash + 3);
  }
  if (auto suffix = display.rfind(".patch.toml"); suffix != std::string::npos) {
    display = display.substr(0, suffix);
  }
  return display;
}

}  // namespace patcher
}  // namespace xe
