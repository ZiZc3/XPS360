/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 pq: the picture-quality pack - what the game's picture gets.        *
 * Implemented in ui/vulkan/xps360_pq.inc (cvars, live values, presenter      *
 * side: FSR 1 / standard upscaling) and gpu/vulkan/xps360_pq_swap.inc (the   *
 * passes on the game's frame: FXAA, SMAA, CAS, brightness).                  *
 *                                                                            *
 * Order on the game's frame, at its own size, before the in-game overlay     *
 * (Guide, keyboard, toast) is drawn on it: the game's gamma ramp -> FXAA or  *
 * SMAA -> CAS -> brightness. Then the presenter scales the frame + overlay   *
 * to the TV: bilinear, FSR 1 EASU, or NVIDIA NIS (XPS360 nis: NVScaler, its  *
 * sharpness = the CAS strength, 0 with CAS off or an overlay up; no CAS /   *
 * RCAS on top). FSR 1 has no RCAS (CAS is the one sharpener, so            *
 * Sharpening Off means no sharpening at all; ps5_fsr_rcas = the old RCAS    *
 * while CAS is off and no overlay is up). Anisotropic filtering: Edge's     *
 * anisotropic_override (linear mipmapped samplers only, never point-sampled *
 * ones).                                                                     *
 *                                                                            *
 * Values: a live value set here (the in-game Guide) wins over the game's    *
 * own toml (*_game cvars, -1 / 0.0 = as all games), which wins over the      *
 * settings.toml cvar. Live values are not saved; the caller saves them      *
 * (options::SetSetting / SetSettingIn) if it wants them kept.               *
 * All functions: any thread; a change shows on the next game frame. While   *
 * the Guide pauses the game (no new frames), AA / CAS / brightness still    *
 * show at once: the overlay's repaints run the passes again on the paused   *
 * frame (RecordHeld). Upscaling is the presenter's: always at once.         *
 * Texture filtering needs the game to draw: it shows when the game runs.    *
 ******************************************************************************
 */
#ifndef XENIA_UI_VULKAN_XPS360_PQ_H_
#define XENIA_UI_VULKAN_XPS360_PQ_H_

#include <cstdint>
#include <string>

#include "xenia/base/cvar.h"

// Defined in xps360_pq.inc (all games; the *_game twins for a game's toml).
DECLARE_int32(ps5_aniso);
DECLARE_int32(ps5_aniso_game);
DECLARE_int32(ps5_aa);
DECLARE_int32(ps5_aa_game);
DECLARE_bool(ps5_cas);
DECLARE_int32(ps5_cas_game);
DECLARE_int32(ps5_cas_strength);
DECLARE_int32(ps5_cas_strength_game);
DECLARE_double(ps5_gamma);
DECLARE_double(ps5_gamma_game);
DECLARE_int32(ps5_upscale);
DECLARE_int32(ps5_upscale_game);
DECLARE_bool(ps5_pq_test);
DECLARE_int32(ps5_deband);       // XPS360 dbnd
DECLARE_int32(ps5_deband_game);
DECLARE_int32(ps5_crt);          // XPS360 crt
DECLARE_int32(ps5_crt_game);
DECLARE_bool(ps5_fsr_rcas);

namespace xps360::pq {

// --- what the game gets now (live value, else game toml, else settings) ---
int Aniso();        // 0 (the game's own filtering) or 16
int Aa();           // 0 off, 1 Intel CMAA 2 (FXAA before v1.5), 2 SMAA, 3 SMAA Ultra
bool Cas();         // AMD CAS sharpening on
int CasStrength();  // 0..100 (%)
double Gamma();     // 0.80..1.40, 1.00 = neutral (> 1 brighter)
int Upscale();      // 0 standard (bilinear), 1 FSR 1, 2 NVIDIA NIS, 3 Snapdragon GSR

// --- live setters for the in-game Guide (clamped; not saved) ---
void SetAniso(int value);         // 0 or 16 (anything > 0 = 16)
void SetAa(int value);            // 0..2
void SetCas(bool on);
void SetCasStrength(int percent);  // 0..100
void SetGamma(double gamma);      // 0.80..1.40
void SetUpscale(int value);       // 0..3
// XPS360 dbnd / crt: debanding (0 off, 1 on) at the game's size; the CRT
// filter (0 off, 1 light, 2 strong) at the TV's size (the overlay's paint).
int Deband();
int Crt();
void SetDeband(int value);
void SetCrt(int value);
// Drops every live value: back to the settings files' values.
void ResetLive();

// One line for logs / overlays: "AF 16x, AA SMAA, CAS 50 %, gamma 1.00, FSR 1".
std::string Describe();

// XPS360 pqlive: the Guide's repaints while the game is paused. The overlay
// renderer calls RecordHeld when it repaints with the game's last frame
// under the Guide: if the AA / CAS / brightness values differ from what that
// frame got, the passes run again on the kept raw frame (as the game drew
// it) and the result is copied into |frame_image| (A2B10G10R10, |w| x |h|,
// SHADER_READ_ONLY_OPTIMAL before and after, read by fragment shaders).
// |command_buffer| is a VkCommandBuffer, |frame_image| a VkImage. Returns
// true when it recorded something. The swap passes (gpu/vulkan) set the
// recorder; nothing happens before that or while the game draws.
using HeldRecorder = bool (*)(void* command_buffer, void* frame_image,
                              uint32_t w, uint32_t h);
void SetHeldRecorder(HeldRecorder recorder);
bool RecordHeld(void* command_buffer, void* frame_image, uint32_t w, uint32_t h);

// Settings-file names (for options::SetSetting / SetSettingIn):
//   all games: ps5_aniso, ps5_aa, ps5_cas, ps5_cas_strength, ps5_gamma,
//              ps5_upscale
//   one game:  the same + "_game" (-1 = as all games; ps5_gamma_game 0.0).

// Test tool (ps5_pq_test, off by default): /data/xps360/pq.cmd lines, read by
// the screenshot loop (app_ps5/xps360_main.cc) every 100 ms:
//   set <aniso|aa|cas|cas_strength|gamma|upscale> <value>   live setter
//   set rcas <0|1>       ps5_fsr_rcas (FSR's RCAS while CAS is off)
//   reset                                  ResetLive()
//   shot <name>          the guest output (game + overlay, native size):
//                        /data/xps360/shots/shot-NNN-<name>.png
//   crop <name> <x> <y> <w> <h>   the TV picture (after upscaling, 4K):
//                        /data/xps360/pq/<name>.png (up to 1280x720)
// Returns the shot name to take, or "" (the caller takes it).
std::string TestTick();

}  // namespace xps360::pq

#endif  // XENIA_UI_VULKAN_XPS360_PQ_H_
