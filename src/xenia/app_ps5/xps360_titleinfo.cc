/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * Launcher part 2: title info (see xps360_titleinfo.h). Moved out of         *
 * xps360_launcher.cc unchanged (ui1, U0 split).                               *
 ******************************************************************************
 */

#include "xenia/app_ps5/xps360_titleinfo.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>  // XPS360 zar
#include <span>
#include <sys/stat.h>

#include "third_party/mbedtls/include/mbedtls/aes.h"
#include "third_party/mbedtls/include/mbedtls/sha1.h"
#include "third_party/stb/stb_image.h"
#include "third_party/zarchive/include/zarchive/zarchivereader.h"  // XPS360 zar
#include "xenia/base/filesystem.h"
#include "xenia/base/logging.h"
#include "xenia/cpu/lzx.h"
#include "xenia/kernel/util/xex2_info.h"
#include "xenia/kernel/util/xex2_util.h"
#include "xenia/kernel/xam/xdbf/spa_info.h"
#include "xenia/vfs/devices/disc_image_device.h"
#include "xenia/vfs/devices/xcontent_container_device.h"  // XPS360 ui8
#include "xenia/vfs/entry.h"
#include "xenia/vfs/file.h"
#include "xenia/vfs/xex_metadata.h"

namespace xps360::launcher {
namespace {
constexpr uint8_t kXex2RetailKey[16] = {0x20, 0xB1, 0x85, 0xA5, 0x9D, 0x28,
                                        0xFD, 0xC3, 0x40, 0x58, 0x3F, 0xBB,
                                        0x08, 0x96, 0xBF, 0x91};
constexpr uint8_t kXex2DevkitKey[16] = {};

void AesCbcDecrypt(const uint8_t* key, const uint8_t* in, size_t size,
                   uint8_t* out) {
  mbedtls_aes_context ctx;
  mbedtls_aes_init(&ctx);
  mbedtls_aes_setkey_dec(&ctx, key, 128);
  uint8_t iv[16] = {};
  mbedtls_aes_crypt_cbc(&ctx, MBEDTLS_AES_DECRYPT, size & ~size_t(15), iv, in,
                        out);
  mbedtls_aes_free(&ctx);
}

bool DecodeImage(const std::vector<uint8_t>& xex, const uint8_t* key,
                 std::vector<uint8_t>& image) {
  using namespace xe;
  const size_t len = xex.size();
  const auto* header = reinterpret_cast<const xex2_header*>(xex.data());
  const uint32_t header_size = header->header_size;
  const uint32_t security_offset = header->security_offset;
  if (header_size >= len || security_offset + 0x184 > len ||
      0x18 + size_t(uint32_t(header->header_count)) * 8 > header_size) {
    return false;
  }
  const auto* security =
      reinterpret_cast<const xex2_security_info*>(xex.data() + security_offset);
  xex2_opt_file_format_info* format = nullptr;
  if (!GetXexOptHeader(header, XEX_HEADER_FILE_FORMAT_INFO, &format)) {
    return false;
  }
  uint8_t session[16];
  AesCbcDecrypt(key, reinterpret_cast<const uint8_t*>(security->aes_key), 16,
                session);
  const uint8_t* src = xex.data() + header_size;
  const size_t src_len = len - header_size;
  const uint32_t image_size = security->image_size;
  if (!image_size || image_size > (512u << 20)) return false;
  image.assign(image_size, 0);
  const bool encrypted =
      uint16_t(format->encryption_type) == XEX_ENCRYPTION_NORMAL;
  switch (uint16_t(format->compression_type)) {
    case XEX_COMPRESSION_NONE: {
      const size_t n = std::min<size_t>(src_len, image_size);
      if (encrypted) {
        AesCbcDecrypt(session, src, n, image.data());
      } else {
        std::memcpy(image.data(), src, n);
      }
      return true;
    }
    case XEX_COMPRESSION_BASIC: {
      const uint32_t blocks = (uint32_t(format->info_size) - 8) / 8;
      mbedtls_aes_context ctx;
      mbedtls_aes_init(&ctx);
      mbedtls_aes_setkey_dec(&ctx, session, 128);
      uint8_t iv[16] = {};
      size_t s = 0, d = 0;
      bool ok = true;
      for (uint32_t n = 0; n < blocks; ++n) {
        const uint32_t data_size =
            format->compression_info.basic.blocks[n].data_size;
        const uint32_t zero_size =
            format->compression_info.basic.blocks[n].zero_size;
        if (data_size > src_len - s || d > image_size ||
            data_size > image_size - d) {
          ok = false;
          break;
        }
        if (encrypted) {
          mbedtls_aes_crypt_cbc(&ctx, MBEDTLS_AES_DECRYPT, data_size & ~15u, iv,
                                src + s, image.data() + d);
        } else {
          std::memcpy(image.data() + d, src + s, data_size);
        }
        s += data_size;
        d += size_t(data_size) + zero_size;
      }
      mbedtls_aes_free(&ctx);
      return ok;
    }
    case XEX_COMPRESSION_NORMAL: {
      std::vector<uint8_t> input;
      const uint8_t* p = src;
      if (encrypted) {
        input.resize(src_len);
        AesCbcDecrypt(session, src, src_len, input.data());
        p = input.data();
      }
      const uint8_t* const end = p + src_len;
      std::vector<uint8_t> packed(src_len);
      uint8_t* d = packed.data();
      const xex2_compressed_block_info* block =
          &format->compression_info.normal.first_block;
      uint32_t block_size = block->block_size;
      uint8_t expect[20];
      std::memcpy(expect, block->block_hash, 20);
      while (block_size) {
        if (block_size > size_t(end - p) || block_size < 24) return false;
        uint8_t digest[20];
        mbedtls_sha1(p, block_size, digest);
        if (std::memcmp(digest, expect, 20) != 0) return false;  // wrong key
        const uint8_t* next = p + block_size;
        const auto* next_info =
            reinterpret_cast<const xex2_compressed_block_info*>(p);
        const uint32_t next_size = next_info->block_size;
        std::memcpy(expect, next_info->block_hash, 20);
        p += 24;
        for (;;) {
          if (p + 2 > next) return false;
          const size_t chunk = (size_t(p[0]) << 8) | p[1];
          p += 2;
          if (!chunk) break;
          if (chunk > size_t(next - p)) return false;
          std::memcpy(d, p, chunk);
          p += chunk;
          d += chunk;
        }
        p = next;
        block_size = next_size;
      }
      return lzx_decompress(packed.data(), size_t(d - packed.data()),
                            image.data(), image_size,
                            format->compression_info.normal.window_size,
                            nullptr, 0) == 0;
    }
    default:
      return false;
  }
}

}  // namespace

bool ExtractTitleInfo(const std::vector<uint8_t>& xex, TitleInfo& out) {
  using namespace xe;
  if (xex.size() < 0x200) return false;
  const uint32_t magic = (uint32_t(xex[0]) << 24) | (uint32_t(xex[1]) << 16) |
                         (uint32_t(xex[2]) << 8) | xex[3];
  if (magic != 0x58455832) return false;  // 'XEX2' only
  if (auto meta = vfs::ExtractXexMetadata(xex.data(), xex.size())) {
    out.title_id = meta->title_id;
  }
  const auto* header = reinterpret_cast<const xex2_header*>(xex.data());
  // A broken header must not send the opt-header walk past the file.
  if (uint32_t(header->header_size) > xex.size() ||
      0x18 + size_t(uint32_t(header->header_count)) * 8 >
          uint32_t(header->header_size) ||
      uint32_t(header->security_offset) + 0x184 > xex.size()) {
    return out.title_id != 0;
  }
  for (uint32_t i = 0; i < uint32_t(header->header_count); ++i) {
    const uint32_t key = uint32_t(header->headers[i].key);
    if ((key & 0xFF) > 0x01 &&
        uint32_t(header->headers[i].offset) >= uint32_t(header->header_size)) {
      return out.title_id != 0;
    }
  }
  xex2_opt_resource_info* resources = nullptr;
  if (!GetXexOptHeader(header, XEX_HEADER_RESOURCE_INFO, &resources)) {
    return out.title_id != 0;
  }
  const auto* security = reinterpret_cast<const xex2_security_info*>(
      xex.data() + uint32_t(header->security_offset));
  uint32_t base = security->load_address;
  xe::be<uint32_t>* base_opt = nullptr;
  if (GetXexOptHeader(header, XEX_HEADER_IMAGE_BASE_ADDRESS, &base_opt)) {
    base = *base_opt;
  }
  const uint32_t res_bytes = resources->size;
  const size_t res_at =
      size_t(reinterpret_cast<const uint8_t*>(resources) - xex.data());
  if (res_bytes < 4 || res_at + res_bytes > xex.size()) {
    return out.title_id != 0;
  }
  const uint32_t count = (res_bytes - 4) / 16;
  const std::string want = fmt::format("{:08X}", out.title_id);
  std::vector<uint8_t> image;
  for (const uint8_t* key : {kXex2RetailKey, kXex2DevkitKey}) {
    if (!DecodeImage(xex, key, image)) continue;
    for (uint32_t i = 0; i < count; ++i) {
      const auto& res = resources->resources[i];
      const uint32_t address = res.address, size = res.size;
      if (address < base || size_t(address - base) + size > image.size() ||
          size < 0x18) {
        continue;
      }
      uint8_t* data = image.data() + (address - base);
      const bool xdbf = data[0] == 'X' && data[1] == 'D' && data[2] == 'B' &&
                        data[3] == 'F';
      if (!xdbf) continue;
      if (out.title_id && std::string(res.name, strnlen(res.name, 8)) != want) {
        continue;
      }
      kernel::xam::SpaInfo spa(std::span<uint8_t>(data, size));
      spa.Load();
      out.name = Trim(spa.title_name());
      const auto icon = spa.title_icon();
      out.icon_png.assign(icon.begin(), icon.end());
      // ui5: the achievements (names in the title's default language).
      out.spa_read = true;
      const auto lang = spa.default_language();
      for (const auto* a : spa.GetAchievements()) {
        if (!a) continue;
        TitleInfo::Achievement x;
        x.id = uint16_t(a->id);
        x.gamerscore = uint16_t(a->gamerscore);
        x.name = Trim(spa.GetStringTableEntry(lang, uint16_t(a->label_id)));
        x.description =
            Trim(spa.GetStringTableEntry(lang, uint16_t(a->description_id)));
        // ui7: secret flag + the locked text.
        x.flags = uint32_t(a->flags);
        x.locked_description =
            Trim(spa.GetStringTableEntry(lang, uint16_t(a->unachieved_id)));
        const auto png = spa.GetIcon(uint32_t(a->image_id));
        x.icon_png.assign(png.begin(), png.end());
        out.achievements.push_back(std::move(x));
      }
      return true;
    }
  }
  return out.title_id != 0;
}

std::string AchievementListPath(uint32_t title_id) {
  return fmt::format("{}/ach/{:08X}.txt", kDir, title_id);
}

namespace {
// ui5: the list + images for the launcher (U5 achievements, gamerscore).
void WriteAchievementList(const TitleInfo& info) {
  if (!info.title_id) return;
  mkdir((std::string(kDir) + "/ach").c_str(), 0777);
  const std::string dir = fmt::format("{}/ach/{:08X}", kDir, info.title_id);
  // ui7: "v2" lines carry the SPA flags and the locked text too.
  std::string text = fmt::format("# {} v2\n", info.achievements.size());
  auto clean = [](std::string s) {
    for (char& c : s) {
      if (c == '\t' || c == '\n' || c == '\r') c = ' ';
    }
    return s;
  };
  for (const auto& a : info.achievements) {
    text += fmt::format("{}\t{}\t{}\t{}\t{}\t{}\n", a.id, a.gamerscore,
                        clean(a.name), clean(a.description), a.flags,
                        clean(a.locked_description));
    if (!a.icon_png.empty()) {
      mkdir(dir.c_str(), 0777);
      WriteSmallFile(fmt::format("{}/{}.png", dir, a.id),
                     std::string(a.icon_png.begin(), a.icon_png.end()));
    }
  }
  WriteSmallFile(AchievementListPath(info.title_id), text);
  XELOGI("XPS360 launcher: {:08X} achievements: {} in its SPA", info.title_id,
         info.achievements.size());
}
}  // namespace

bool ReadExecutable(const Game& g, std::vector<uint8_t>& out) {
  constexpr size_t kMax = 256u << 20;
  if (g.container) {
    // XPS360 ui8: a game package (STFS / SVOD + its .data folder).
    auto device = xe::vfs::XContentContainerDevice::CreateContentDevice(
        "\\Device\\XPS360LauncherPkg", std::filesystem::path(g.exe_path));
    if (!device || !device->Initialize()) return false;
    xe::vfs::Device* base = device.get();  // ResolvePath is public there
    xe::vfs::Entry* entry = base->ResolvePath("default.xex");
    if (!entry || !entry->size() || entry->size() > kMax) return false;
    xe::vfs::File* file = nullptr;
    if (entry->Open(xe::filesystem::FileAccess::kFileReadData, &file) != 0 || !file) {
      return false;
    }
    out.resize(entry->size());
    size_t got = 0;
    file->ReadSync(std::span<uint8_t>(out.data(), out.size()), 0, &got);
    file->Destroy();
    return got == out.size();
  }
  if (!g.exe_in_iso) {
    if (g.size > kMax) return false;
    FILE* f = std::fopen(g.exe_path.c_str(), "rb");
    if (!f) return false;
    out.resize(size_t(g.size));
    const bool ok = std::fread(out.data(), 1, out.size(), f) == out.size();
    std::fclose(f);
    return ok;
  }
  if (IsZar(g.exe_path)) {
    // XPS360 zar: a ZArchive disc: default.xex straight from the archive
    // (no device, no entry tree), as the ISO path reads it from the image.
    std::unique_ptr<ZArchiveReader> zar(
        ZArchiveReader::OpenFromFile(std::filesystem::path(g.exe_path)));
    if (!zar) return false;
    const ZArchiveNodeHandle h = zar->LookUp("default.xex", true, false);
    if (h == ZARCHIVE_INVALID_NODE) return false;
    const uint64_t size = zar->GetFileSize(h);
    if (!size || size > kMax) return false;
    out.resize(size_t(size));
    return zar->ReadFromFile(h, 0, size, out.data()) == size;
  }
  xe::vfs::DiscImageDevice device("\\Device\\XPS360Launcher",
                                  std::filesystem::path(g.exe_path));
  if (!device.Initialize()) return false;
  xe::vfs::Entry* entry = device.ResolvePath("default.xex");
  if (!entry || !entry->size() || entry->size() > kMax) return false;
  xe::vfs::File* file = nullptr;
  if (entry->Open(xe::filesystem::FileAccess::kFileReadData, &file) != 0 ||
      !file) {
    return false;
  }
  out.resize(entry->size());
  size_t got = 0;
  file->ReadSync(std::span<uint8_t>(out.data(), out.size()), 0, &got);
  file->Destroy();
  return got == out.size();
}

bool LoadTitleInfo(const Game& g, TitleCache* cache, TitleInfo& info,
                   Image& icon) {
  TitleCache::Row row;
  const auto t0 = std::chrono::steady_clock::now();
  // XPS360 ui8: a game whose drive is not connected: what is known of it.
  const bool cached = g.missing ? cache->FindPath(g.exe_path, row) : cache->Find(g, row);
  if (!cached && g.missing) return false;
  if (cached) {
    info.title_id = row.title_id;
    info.name = row.name;
    if (row.title_id) {
      const std::string png = ReadSmallFile(
          fmt::format("{}/icons/{:08X}.png", kDir, row.title_id));
      info.icon_png.assign(png.begin(), png.end());
      // ui5: titles cached before the achievement list: read it once now.
      // ui7: and lists written before the "v2" format (no secret flags).
      const std::string head =
          ReadSmallFile(AchievementListPath(row.title_id)).substr(0, 32);
      if (head.substr(0, head.find('\n')).find(" v2") == std::string::npos) {
        std::vector<uint8_t> xex;
        TitleInfo spa;
        if (ReadExecutable(g, xex) && ExtractTitleInfo(xex, spa) &&
            spa.title_id == row.title_id) {
          WriteAchievementList(spa);
        }
      }
    }
  } else {
    std::vector<uint8_t> xex;
    const bool read = ReadExecutable(g, xex);
    if (!read && !g.container) {
      XELOGW("XPS360 launcher: {}: could not read default.xex from {}", g.key,
             g.exe_path);
      return false;
    }
    if (!read) {
      XELOGW("XPS360 xbla: {}: could not read default.xex in the package {} - "
             "its header's name and icon", g.key, g.exe_path);
    } else if (!ExtractTitleInfo(xex, info)) {
      XELOGW("XPS360 launcher: {}: no title info in its default.xex", g.key);
    }
    // XPS360 xbla: a package's header has the title's name and icon too.
    if (g.container && (info.name.empty() || info.icon_png.empty() || !info.title_id)) {
      uint32_t tid = 0;
      std::string name;
      std::vector<uint8_t> png;
      if (ReadPackageArt(g.exe_path, &tid, &name, &png)) {
        if (!info.title_id) info.title_id = tid;
        if (info.name.empty()) info.name = name;
        if (info.icon_png.empty()) info.icon_png = std::move(png);
      } else if (!read) {
        return false;
      }
    }
    if (info.title_id && !info.icon_png.empty()) {
      WriteSmallFile(fmt::format("{}/icons/{:08X}.png", kDir, info.title_id),
                     std::string(info.icon_png.begin(), info.icon_png.end()));
    }
    cache->Put(g, info.title_id, info.name);
    WriteAchievementList(info);  // ui5
  }
  if (!info.icon_png.empty()) {
    int w = 0, h = 0, n = 0;
    if (uint8_t* px = stbi_load_from_memory(info.icon_png.data(),
                                            int(info.icon_png.size()), &w, &h,
                                            &n, 4)) {
      icon.w = w;
      icon.h = h;
      icon.rgba.assign(px, px + size_t(w) * h * 4);
      stbi_image_free(px);
    }
  }
  XELOGI("XPS360 launcher: {} = '{}' title {:08X}, icon {}x{} ({}, {} ms)",
         g.key, info.name, info.title_id, icon.w, icon.h,
         cached ? "cache" : "read from the executable",
         std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now() - t0)
             .count());
  return true;
}

}  // namespace xps360::launcher