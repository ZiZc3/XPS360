/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Xenia Canary. All rights reserved.                          *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/kernel/xconfig.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <span>

#include "xenia/base/logging.h"
#include "xenia/base/memory.h"
#include "xenia/base/system.h"
#include "xenia/base/xxhash.h"
#include "xenia/config.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/util/shim_utils.h"
#include "xenia/kernel/xam/profile_manager.h"
#include "xenia/kernel/xam/xam_state.h"
#include "xenia/net/xnet_secure.h"
#if XE_PLATFORM_PS5
#include "xenia/base/xps360_lang.h"  // XPS360 lang
extern "C" int sceSystemServiceParamGetInt(int param_id, int* value);
#endif

// XConfig settings are kept as cvars so they flow through Xenia's existing
// (per-game) config system. This class is only a guest-facing facade: reads
// translate cvars/constants into the guest XConfig byte format, and guest
// writes are persisted as per-game overrides.
DEFINE_int32(user_language, 1,
             "User language ID.\n"
             "  1=en  2=ja  3=de  4=fr  5=es  6=it  7=ko  8=zh\n"
             "  9=pt 11=pl 12=ru 13=sv 14=tr 15=nb 16=nl 17=zh",
             "Console");

DEFINE_int32(user_country, 103,
             "User country ID.\n"
             "   1=AE   2=AL   3=AM   4=AR   5=AT   6=AU   7=AZ   8=BE   9=BG\n"
             "  10=BH  11=BN  12=BO  13=BR  14=BY  15=BZ  16=CA  18=CH  19=CL\n"
             "  20=CN  21=CO  22=CR  23=CZ  24=DE  25=DK  26=DO  27=DZ  28=EC\n"
             "  29=EE  30=EG  31=ES  32=FI  33=FO  34=FR  35=GB  36=GE  37=GR\n"
             "  38=GT  39=HK  40=HN  41=HR  42=HU  43=ID  44=IE  45=IL  46=IN\n"
             "  47=IQ  48=IR  49=IS  50=IT  51=JM  52=JO  53=JP  54=KE  55=KG\n"
             "  56=KR  57=KW  58=KZ  59=LB  60=LI  61=LT  62=LU  63=LV  64=LY\n"
             "  65=MA  66=MC  67=MK  68=MN  69=MO  70=MV  71=MX  72=MY  73=NI\n"
             "  74=NL  75=NO  76=NZ  77=OM  78=PA  79=PE  80=PH  81=PK  82=PL\n"
             "  83=PR  84=PT  85=PY  86=QA  87=RO  88=RU  89=SA  90=SE  91=SG\n"
             "  92=SI  93=SK  95=SV  96=SY  97=TH  98=TN  99=TR 100=TT 101=TW\n"
             " 102=UA 103=US 104=UY 105=UZ 106=VE 107=VN 108=YE 109=ZA\n",
             "Console");

// XPS360 lang: game language + console region (base/xps360_lang.h).
DEFINE_int32(ps5_language, 0,
             "XPS360 lang: the games' language. 0 = Auto: the PS5's system "
             "language (English when the 360 does not have it); 1..17 = the "
             "360's (as user_language); -1 = user_language as set.",
             "XPS360");
DEFINE_int32(ps5_language_game, -1,
             "XPS360 lang: ps5_language for one game (its own toml); -1 = as "
             "all games.",
             "XPS360");
DEFINE_int32(ps5_region, 0,
             "XPS360 lang: the console's region. 0 = Auto: the game's own "
             "(NTSC-U/C when the disc allows it, else PAL, else NTSC-J); 1 = "
             "NTSC-U/C, 2 = PAL, 3 = NTSC-J; -1 = user_country and "
             "video_standard as set.",
             "XPS360");
DEFINE_int32(ps5_region_game, -1,
             "XPS360 lang: ps5_region for one game (its own toml); -1 = as "
             "all games.",
             "XPS360");
DEFINE_int32(ps5_country, 0,
             "XPS360 lang: the console's country (user_country ids). 0 = the "
             "region's (by the language: France for French on PAL, ...).",
             "XPS360");
DEFINE_int32(ps5_country_game, -1,
             "XPS360 lang: ps5_country for one game (its own toml); -1 = as "
             "all games.",
             "XPS360");

DEFINE_uint32(
    audio_flag, 0x00010001,
    "Audio Mode Analog.\n"
    " 0x00000001 = Dolby Pro Logic\n"
    " 0x00000002 = Analog Mono\n"
    "Audio Mode Digital.\n"
    " 0x00000000 = Digital Stereo (choose one of the above by itself)\n"
    " 0x00010000 = Dolby Digital\n"
    " 0x00030000 = Dolby Digital with WMA PRO\n"
    "Special Flags.\n"
    " 0x00000003 = Stereo Bypass\n"
    " 0x80000000 = Low Latency\n"
    " This Config requires you to pair an analog and digitial flag together\n"
    " while digital stereo only requires an analog flag. Bonus flags are\n"
    " optional. Ex) 0x00010001\n",
    "Console");

DEFINE_bool(allow_nui_initialization, false,
            "Enable NUI initialization\n"
            " Only set true when testing kinect games. Certain games may\n"
            " require avatar implementation.",
            "Console");

DECLARE_bool(widescreen);
DECLARE_int32(video_standard);
DECLARE_bool(use_50Hz_mode);
DECLARE_uint32(internal_display_resolution);

namespace xe {
namespace kernel {

namespace {

constexpr uint16_t kMaxSettingSize = 0x40;

// A Microsoft block from while the 360 was made. XLink Kai only forwards
// frames from console vendors.
constexpr uint8_t kMacPrefix[] = {0x00, 0x1D, 0xD8};

// Fills |out| (>= kMaxSettingSize bytes) with the guest-formatted bytes of the
// requested setting and returns its size, or 0 if the setting is unhandled.
uint16_t BuildSetting(X_CONFIG_CATEGORY category, uint16_t setting,
                      XConfig& config, uint8_t* out) {
  switch (category) {
    case XCONFIG_SECURED_CATEGORY:
      switch (setting) {
        case XCONFIG_SECURED_MAC_ADDRESS: {
          const auto& mac_address = config.mac_address();
          std::copy(mac_address.begin(), mac_address.end(), out);
          return uint16_t(mac_address.size());
        }
        case XCONFIG_SECURED_AV_REGION: {
          uint32_t region = 0;
          switch (cvars::video_standard) {
            case 1:  // NTSCM
              region = X_AV_REGION::NTSCM;
              break;
            case 2:  // NTSCJ
              region = X_AV_REGION::NTSCJ;
              break;
            case 3:  // PAL
              region =
                  cvars::use_50Hz_mode ? X_AV_REGION::PAL_50 : X_AV_REGION::PAL;
              break;
            default:
              break;
          }
          xe::store_and_swap<uint32_t>(out, region);
          return 4;
        }
      }
      break;
    case XCONFIG_USER_CATEGORY:
      switch (setting) {
        case XCONFIG_USER_TIME_ZONE_BIAS:
        case XCONFIG_USER_TIME_ZONE_STD_NAME:
        case XCONFIG_USER_TIME_ZONE_DLT_NAME:
        case XCONFIG_USER_TIME_ZONE_STD_DATE:
        case XCONFIG_USER_TIME_ZONE_DLT_DATE:
        case XCONFIG_USER_TIME_ZONE_STD_BIAS:
        case XCONFIG_USER_TIME_ZONE_DLT_BIAS:
          xe::store_and_swap<uint32_t>(out, 0);
          return 4;
        case XCONFIG_USER_LANGUAGE:
          xe::store_and_swap<uint32_t>(out, cvars::user_language);
          return 4;
        case XCONFIG_USER_VIDEO_FLAGS:
          xe::store_and_swap<uint32_t>(out, cvars::widescreen
                                                ? X_VIDEO_FLAGS::Widescreen
                                                : X_VIDEO_FLAGS::RatioNormal);
          return 4;
        case XCONFIG_USER_AUDIO_FLAGS:
          xe::store_and_swap<uint32_t>(out, cvars::audio_flag);
          return 4;
        case XCONFIG_USER_RETAIL_FLAGS:
          xe::store_and_swap<uint32_t>(
              out, X_RETAIL_FLAGS::DashboardInitialized |
                       (cvars::allow_nui_initialization
                            ? X_RETAIL_FLAGS::KinectInitialized
                            : 0));
          return 4;
        case XCONFIG_USER_COUNTRY:
          out[0] = static_cast<uint8_t>(cvars::user_country);
          return 1;
        case XCONFIG_USER_PC_FLAGS:
          // All related flags must be set for PC to function.
          out[0] =
              X_PC_FLAGS::XBLAllowed | X_PC_FLAGS::XBLMembershipCreationAllowed;
          return 1;
        case XCONFIG_USER_AV_COMPONENT_SCREENSZ: {
          const auto it =
              XHDTVResolution.find(cvars::internal_display_resolution);
          xe::store_and_swap<int32_t>(
              out, it != XHDTVResolution.cend() ? it->second : 0);
          return 4;
        }
        case XCONFIG_USER_AV_VGA_SCREENSZ: {
          const auto it =
              XVGAResolution.find(cvars::internal_display_resolution);
          xe::store_and_swap<int32_t>(
              out, it != XVGAResolution.cend() ? it->second : 0);
          return 4;
        }
        case XCONFIG_USER_PC_GAME:
          xe::store_and_swap<uint32_t>(out,
                                       X_PC_GAMES_FLAGS::NoGameRestrictions);
          return 4;
        case XCONFIG_USER_PC_PASSWORD:
          std::memset(out, 0, 4);
          return 4;
        case XCONFIG_USER_PC_MOVIE:
          xe::store_and_swap<uint32_t>(out,
                                       X_PC_MOVIE_FLAGS::NoMovieRestrictions);
          return 4;
        case XCONFIG_USER_PC_GAME_RATING:
          xe::store_and_swap<uint32_t>(out,
                                       X_PC_GAME_RATING_FLAGS::DefaultGame);
          return 4;
        case XCONFIG_USER_PC_MOVIE_RATING:
          xe::store_and_swap<uint32_t>(out,
                                       X_PC_MOVIE_RATING_FLAGS::DefaultMovie);
          return 4;
        case XCONFIG_USER_PC_HINT:
          std::memset(out, 0, 0x40);
          return 0x40;
        case XCONFIG_USER_PC_HINT_ANSWER:
          std::memset(out, 0, 0x20);
          return 0x20;
        case XCONFIG_USER_ARCADE_FLAGS:
          xe::store_and_swap<uint32_t>(out, X_ARCADE_FLAGS::AutoDownloadOff);
          return 4;
        case XCONFIG_USER_PC_VERSION:
          xe::store_and_swap<uint32_t>(out, X_PC_VERSION::VersionOne);
          return 4;
        case XCONFIG_USER_PC_TV:
          xe::store_and_swap<uint32_t>(out, X_PC_TV::NoTVRestrictions);
          return 4;
        case XCONFIG_USER_PC_TV_RATING:
          xe::store_and_swap<uint32_t>(out, X_PC_TV_RATING::DefaultTV);
          return 4;
        case XCONFIG_USER_PC_EXPLICIT_VIDEO:
          xe::store_and_swap<uint32_t>(
              out, X_PC_EXPLICIT_VIDEO::ExplicitVideoAllowed);
          return 4;
        case XCONFIG_USER_PC_EXPLICIT_VIDEO_RATING:
          xe::store_and_swap<uint32_t>(
              out, X_PC_EXPLICIT_VIDEO_RATING::ExplicitAllowed);
          return 4;
        case XCONFIG_USER_PC_UNRATED_VIDEO:
          xe::store_and_swap<uint32_t>(out, X_PC_EXPLICIT_UNRATED::UnratedALL);
          return 4;
        case XCONFIG_USER_PC_UNRATED_VIDEO_RATING:
          xe::store_and_swap<uint32_t>(
              out, X_PC_EXPLICIT_UNRATED_RATING::DefaultExplicitUnrated);
          return 4;
        case XCONFIG_USER_VIDEO_OUTPUT_BLACK_LEVELS:
          xe::store_and_swap<uint32_t>(out, X_BLACK_LEVEL::LevelNormal);
          return 4;
        // XMP's saved playback mode and volume, with flags saying neither was
        // saved.
        case XCONFIG_USER_MUSIC_PLAYBACK_MODE:
        case XCONFIG_USER_MUSIC_VOLUME:
        case XCONFIG_USER_MUSIC_FLAGS:
          xe::store_and_swap<uint32_t>(out, 0);
          return 4;
      }
      break;
    case XCONFIG_CONSOLE_CATEGORY:
      switch (setting) {
        case XCONFIG_CONSOLE_SCREEN_SAVER:
          xe::store_and_swap<int16_t>(out, X_SCREENSAVER::ScreensaverOff);
          return 2;
        case XCONFIG_CONSOLE_AUTO_SHUT_OFF:
          xe::store_and_swap<int16_t>(out, X_AUTO_SHUTDOWN::AutoShutdownOff);
          return 2;
        case XCONFIG_CONSOLE_CAMERA_SETTINGS:
          xe::store_and_swap<uint32_t>(out, X_CAMERA_FLAGS::AutoAll);
          return 4;
        case XCONFIG_CONSOLE_KEYBOARD_LAYOUT:
          xe::store_and_swap<int16_t>(out, X_KEYBOARD_LAYOUT::KeyboardDefault);
          return 2;
        case XCONFIG_CONSOLE_CLOSED_CAPTIONING:
          // Captions off.
          out[0] = 0;
          return 1;
        case XCONFIG_CONSOLE_CLOSED_CAPTIONING_SETTINGS:
          xe::store_and_swap<uint32_t>(out, 0);
          return 4;
      }
      break;
    default:
      break;
  }
  return 0;
}

// Updates a cvar's live value and persists it to the running title's per-game
// override.
template <typename T>
void StoreConsoleSetting(T& live, const char* name, T value) {
  live = value;
  config::SaveGameConfigSetting(kernel_state()->emulator(), "Console", name,
                                value);
}

}  // namespace

std::array<uint8_t, 6> ConsoleMacAddress(std::string_view identity) {
  const uint64_t hash = XXH3_64bits(identity.data(), identity.size());
  std::array<uint8_t, 6> mac;
  std::copy(std::begin(kMacPrefix), std::end(kMacPrefix), mac.begin());
  for (size_t i = std::size(kMacPrefix); i < mac.size(); ++i) {
    mac[i] = uint8_t(hash >> (i * 8));
  }
  return mac;
}

// Not before a title asks: the profiles signed in at boot sign in while the
// kernel is still being built.
void XConfig::ResolveOwner() {
  std::call_once(owner_once_, [this]() {
    auto xam_state = kernel_state()->xam_state();
    auto profile_manager = xam_state ? xam_state->profile_manager() : nullptr;
    if (auto profile = profile_manager
                           ? profile_manager->GetProfile(XUserIndexAny)
                           : nullptr) {
      owner_xuid_ = profile->xuid();
    }
    // Fixed like a console's, as some titles encrypt saves with it. Instances
    // on one machine need different profiles signed in to System Link.
    const std::string identity =
        owner_xuid_ ? fmt::format("{:016X}", owner_xuid_) : xe::GetMachineId();
    if (!identity.empty()) {
      mac_address_ = ConsoleMacAddress(identity);
      return;
    }
    XELOGW(
        "XConfig: No machine id, so the console MAC address is new each run");
    std::copy(std::begin(kMacPrefix), std::end(kMacPrefix),
              mac_address_.begin());
    net::Random(std::span(mac_address_).subspan(std::size(kMacPrefix)));
  });
}

uint64_t XConfig::owner_xuid() {
  ResolveOwner();
  return owner_xuid_;
}

const std::array<uint8_t, 6>& XConfig::mac_address() {
  ResolveOwner();
  return mac_address_;
}

void XConfig::ReadSetting(const X_CONFIG_CATEGORY category,
                          const uint16_t setting_id, void* buffer) {
  uint8_t scratch[kMaxSettingSize] = {};
  const uint16_t size = BuildSetting(category, setting_id, *this, scratch);
  if (size) {
    std::memcpy(buffer, scratch, size);
  }
}

uint16_t XConfig::GetSettingSize(const X_CONFIG_CATEGORY category,
                                 const uint16_t setting_id) {
  uint8_t scratch[kMaxSettingSize];
  return BuildSetting(category, setting_id, *this, scratch);
}

void XConfig::WriteSetting(const X_CONFIG_CATEGORY category,
                           const uint16_t setting_id, const void* buffer) {
  switch (category) {
    case XCONFIG_SECURED_CATEGORY:
      switch (setting_id) {
        case XCONFIG_SECURED_AV_REGION: {
          const uint32_t region = xe::load_and_swap<uint32_t>(buffer);
          int32_t standard = cvars::video_standard;
          bool pal_50 = cvars::use_50Hz_mode;
          switch (region) {
            case X_AV_REGION::NTSCM:
              standard = 1;
              pal_50 = false;
              break;
            case X_AV_REGION::NTSCJ:
              standard = 2;
              pal_50 = false;
              break;
            case X_AV_REGION::PAL:
              standard = 3;
              pal_50 = false;
              break;
            case X_AV_REGION::PAL_50:
              standard = 3;
              pal_50 = true;
              break;
            default:
              return;
          }
          StoreConsoleSetting<int32_t>(cvars::video_standard, "video_standard",
                                       standard);
          StoreConsoleSetting<bool>(cvars::use_50Hz_mode, "use_50Hz_mode",
                                    pal_50);
          return;
        }
      }
      break;
    case XCONFIG_USER_CATEGORY:
      switch (setting_id) {
        case XCONFIG_USER_LANGUAGE:
          StoreConsoleSetting<int32_t>(
              cvars::user_language, "user_language",
              static_cast<int32_t>(xe::load_and_swap<uint32_t>(buffer)));
          return;
        case XCONFIG_USER_VIDEO_FLAGS:
          StoreConsoleSetting<bool>(cvars::widescreen, "widescreen",
                                    (xe::load_and_swap<uint32_t>(buffer) &
                                     X_VIDEO_FLAGS::Widescreen) != 0);
          return;
        case XCONFIG_USER_AUDIO_FLAGS:
          StoreConsoleSetting<uint32_t>(cvars::audio_flag, "audio_flag",
                                        xe::load_and_swap<uint32_t>(buffer));
          return;
        case XCONFIG_USER_COUNTRY:
          StoreConsoleSetting<int32_t>(
              cvars::user_country, "user_country",
              static_cast<int32_t>(*reinterpret_cast<const uint8_t*>(buffer)));
          return;
        case XCONFIG_USER_RETAIL_FLAGS:
          StoreConsoleSetting<bool>(cvars::allow_nui_initialization,
                                    "allow_nui_initialization",
                                    (xe::load_and_swap<uint32_t>(buffer) &
                                     X_RETAIL_FLAGS::KinectInitialized) != 0);
          return;
      }
      break;
    default:
      break;
  }
}

#if XE_PLATFORM_PS5
// XPS360 lang: at title start (Emulator, after the main XEX loaded, before
// it runs): the language, country and video standard the game will read.
// |game_region| = the executable's allowed regions (security info).
void Xps360ApplyLanguageRegion(uint32_t title_id, uint32_t game_region) {
  namespace xl = xe::xps360_lang;
  // Language.
  const bool lang_game = cvars::ps5_language_game >= 0;
  const int lang_want = lang_game ? cvars::ps5_language_game : cvars::ps5_language;
  std::string lang_why;
  if (lang_want < 0) {
    lang_why = "user_language as set";
  } else if (lang_want == 0) {
    int ps5 = -1;
    const int r = sceSystemServiceParamGetInt(1, &ps5);  // ..._PARAM_ID_LANG
    cvars::user_language = r == 0 ? xl::FromPs5Language(ps5) : 1;
    lang_why = r == 0 ? fmt::format("Auto: PS5 system language {}", ps5)
                      : fmt::format("Auto: PS5 language not read ({:08X}), "
                                    "English", uint32_t(r));
  } else if (xl::FindLanguage(lang_want)) {
    cvars::user_language = lang_want;
    lang_why = "chosen";
  } else {
    cvars::user_language = 1;
    lang_why = fmt::format("{} is not a 360 language, English", lang_want);
  }
  const xl::Language* lang = xl::FindLanguage(cvars::user_language);
  XELOGI("XPS360 lang: title {:08X} language {} ({}) - {}{}", title_id,
         int(cvars::user_language), lang ? lang->english : "?", lang_why,
         lang_game ? " (game's own setting)" : "");
  // Region + country.
  const bool region_game = cvars::ps5_region_game >= 0;
  const int region_want = region_game ? cvars::ps5_region_game : cvars::ps5_region;
  const bool country_game = cvars::ps5_country_game >= 0;
  const int country_want =
      country_game ? cvars::ps5_country_game : cvars::ps5_country;
  const bool country_set = country_want > 0 && xl::FindCountry(country_want);
  if (region_want < 0 && !country_set) {
    XELOGI("XPS360 lang: title {:08X} region flags {:08X}: user_country {}, "
           "video_standard {} as set",
           title_id, game_region, int(cvars::user_country),
           int(cvars::video_standard));
    return;
  }
  int region = region_want > 0 && region_want <= 3 ? region_want : 0;
  std::string region_why = region ? "chosen" : "";
  if (!region && country_set) {
    region = xl::RegionOfCountry(country_want);
    if (region) region_why = "the country's";
  }
  if (!region) {
    region = xl::RegionOfGame(game_region);
    region_why = "Auto: the game's own";
  }
  const int country = country_set
                          ? country_want
                          : xl::CountryForRegion(region,
                                                 int(cvars::user_language),
                                                 game_region);
  if (region_want >= 0) {
    cvars::video_standard = xl::VideoStandard(region);
  }
  cvars::user_country = country;
  const xl::Country* c = xl::FindCountry(country);
  XELOGI("XPS360 lang: title {:08X} region flags {:08X} -> region {} ({}{}), "
         "country {} {} ({}{}; game region {:04X}), video_standard {}",
         title_id, game_region, xl::RegionName(region), region_why,
         region_game ? ", game's own setting" : "", country,
         c ? c->code : "?", country_set ? "chosen" : "the region's",
         country_game ? ", game's own setting" : "",
         xl::GameRegionOfCountry(country), int(cvars::video_standard));
}
#endif

}  // namespace kernel
}  // namespace xe
