# XPS360: the PS5 title's own code. Linked into eboot.bin by tools/link-title.sh
# (prospero-lld + the RADV recipe), not by CMake.
add_library(xps360-app STATIC xps360_main.cc dualsense_input_ps5.cc profiler_ps5.cc
            pad_feel_ps5.cc  # hapt: HD haptics + adaptive triggers
            syscall_stats_ps5.cc vclock_ps5.cc xps360_manifest.cc
            xps360_precompile.cc xps360_launcher.cc xps360_prepare.cc
            # ui1: launcher split (U0) + the new 360-style UI (xui360/, U1)
            xps360_library.cc xps360_titleinfo.cc xps360_start.cc
            xui360/renderer.cc xui360/canvas.cc xui360/metro_home.cc
            xui360/sound.cc xui360/art.cc xui360/stats.cc
            # sysupd: System Update screen + net core (HTTPS, 8 connections)
            xui360/net_http.cc xui360/net_download.cc xui360/sysupd_extract.cc
            xui360/sysupd_screen.cc
            # ui4: in-game Guide + achievement toast
            xui360/game_overlay.cc
            xui360/notify.cc  # trophy: PS5 system trophy notification
            xui360/perf_hud.cc  # gset: performance overlay
            xui360/profile.cc xui360/haptics.cc  # ui5
            xui360/options.cc
            xui360/freespace.cc  # uifix1: real free space
            xui360/trainer.cc  # trainer: Aurora trainers (cheats)
            xui360/content.cc xui360/accounts.cc  # ui9: DLC + TU, profiles  # ui6: list pages' data (settings, pins, patches, caches)
            xui360/saves.cc  # sm: save manager
            xui360/updater.cc  # upd: in-app updater
            # lang: app languages (tables, run-time glyphs, Arabic / bidi / Thai)
            xui360/i18n.cc xui360/glyph_cache.cc xui360/text_layout.cc
            xui360/text_shape.cc)
target_link_libraries(xps360-app PRIVATE
  xenia-core xenia-cpu xenia-cpu-backend-x64 xenia-kernel xenia-vfs xenia-apu xenia-apu-nop
  xenia-gpu xenia-gpu-null xenia-gpu-vulkan xenia-hid xenia-hid-nop xenia-ui xenia-ui-vulkan imgui xenia-base
  mbedtls zlib-ng libavcodec libavutil mspack)  # sysupd: mbedtls .. mspack
# sysupd: FFmpeg's headers (XMA1 -> WAV in xui360/sysupd_extract.cc).
target_include_directories(xps360-app PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/FFmpeg ${PROJECT_SOURCE_DIR}/third_party/ffmpeg-xenia)
xe_target_defaults(xps360-app)
# 5m: the launcher makes its own Vulkan provider (xps360_launcher.cc).
target_include_directories(xps360-app PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/Vulkan-Headers/include)

# XPS360 Native on the console (NP1): LLVM built for the PS5 in
# ~/ps5/xps360/llvm-ps5 (headers from the 18.1.8 source + the generated ones).
set(XPS360_LLVM_SRC "$ENV{HOME}/ps5/xps360/llvm-project/llvm")
set(XPS360_LLVM_BUILD "$ENV{HOME}/ps5/xps360/llvm-ps5")
add_library(xps360-llvm STATIC llvm_probe_ps5.cc way3_ps5.cc way3_vmx_ps5.cc)
target_include_directories(xps360-llvm PRIVATE
  "${XPS360_LLVM_SRC}/include" "${XPS360_LLVM_BUILD}/include"
  "${PROJECT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}/third_party/fmt/include")
target_compile_options(xps360-llvm PRIVATE -Wno-everything -std=gnu++20)
target_link_libraries(xps360-llvm PRIVATE xenia-base)
