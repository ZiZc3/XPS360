#!/usr/bin/env python3
"""XPS360: teach Edge's CMake about the PS5 (toolchain sets PS5=TRUE).

- third_party: no SDL3 / discord-rpc on the PS5 or with XPS360_NO_SDL (host tool build);
  the PS5 build imports a host-built xenia-shader-cc (XPS360_HOST_SHADER_CC).
- src/xenia: no desktop-only subprojects on the PS5.
Idempotent: every edit checks for its marker first.
"""
import re
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
MARK = "# XPS360:"


def edit(path, fn):
    p = root / path
    s = p.read_text()
    t = fn(s)
    if t != s:
        p.write_text(t)
        print("patched", path)
    else:
        print("unchanged", path)


def third_party(s):
    if MARK + " SDL3" in s:
        return s
    # SDL3: the whole section, up to the next section banner
    body_start = s.index("\n", s.index("# ====", s.index("# SDL3\n"))) + 1
    end = s.index("\n# ====", body_start) + 1
    s = (s[:body_start] + f"{MARK} SDL3 is desktop-only (the PS5 has its own pad, audio and display)\n"
         "if(NOT PS5 AND NOT XPS360_NO_SDL)\n" + s[body_start:end] + "endif()  # NOT PS5\n\n" + s[end:])
    # discord-rpc
    a = s.index("add_library(discord-rpc STATIC")
    a = s.rindex("\n", 0, a) + 1
    b = s.index("\n# ====", a) + 1
    s = s[:a] + f"{MARK} discord-rpc\nif(NOT PS5 AND NOT XPS360_NO_SDL)\n" + s[a:b] + "endif()\n" + s[b:]
    # wxWidgets: desktop windows only
    w = s.index("# wxWidgets\n")
    old_if = 'if(NOT CMAKE_SYSTEM_NAME STREQUAL "Android")'
    i = s.index(old_if, w)
    s = s[:i] + f'{MARK} wxWidgets is desktop-only\nif(NOT CMAKE_SYSTEM_NAME STREQUAL "Android" AND NOT PS5 AND NOT XPS360_NO_SDL)' + s[i + len(old_if):]
    # host shader tool for the PS5 cross build
    old = "set(_xe_use_host_shader_cc FALSE)\n"
    s = s.replace(old, old + f"{MARK} the PS5 build runs a host-built xenia-shader-cc\n"
                  "if(PS5)\n  set(_xe_use_host_shader_cc TRUE)\nendif()\n", 1)
    old2 = "# Native x64 build lives at <repo>/build/"
    s = s.replace(old2, f"""if(PS5)
  if(NOT XPS360_HOST_SHADER_CC OR NOT EXISTS "${{XPS360_HOST_SHADER_CC}}")
    message(FATAL_ERROR "PS5 build: set XPS360_HOST_SHADER_CC to a host-built xenia-shader-cc")
  endif()
  add_executable(xenia-shader-cc IMPORTED GLOBAL)
  set_target_properties(xenia-shader-cc PROPERTIES IMPORTED_LOCATION "${{XPS360_HOST_SHADER_CC}}")
else()
{old2}""", 1)
    # close the if(PS5) after the original imported block
    marker = 'IMPORTED_LOCATION_DEBUG "${_xe_host_shader_cc_dir}/Debug/xenia-shader-cc.exe")\n'
    s = s.replace(marker, marker + "endif()  # PS5\n", 1)
    return s


def xenia_dirs(s):
    if "app_ps5" not in s:
        s += f"\nif(PS5)  {MARK} the PS5 title's own code\n  add_subdirectory(app_ps5)\nendif()\n"
    if MARK + " desktop-only" in s:
        return s
    desktop = ["apu/sdl", "helper/sdl", "hid/sdl", "hid/portal", "debug/ui", "app/discord", "app"]
    for d in desktop:
        s = re.sub(rf"^add_subdirectory\({re.escape(d)}\)$",
                   f"if(NOT PS5)  {MARK} desktop-only\n  add_subdirectory({d})\nendif()", s, count=1, flags=re.M)
    return s


def helpers(s):
    if MARK in s:
        return s
    s = s.replace("  _win _linux _posix _gnulinux _x11 _gtk _android _mac _amd64 _x64 _arm64\n",
                  "  _win _linux _posix _gnulinux _x11 _gtk _android _mac _amd64 _x64 _arm64 _ps5\n", 1)
    old = '  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")\n    file(${glob_mode} _plat_sources\n'
    new = f'''  elseif(PS5)
    {MARK} the PS5 takes the POSIX files, and a *_ps5 file replaces the *_posix file of the same stem
    file(${{glob_mode}} _plat_sources
      "${{base_path}}/*_posix.h"
      "${{base_path}}/*_posix.cc"
    )
    file(${{glob_mode}} _ps5_sources "${{base_path}}/*_ps5.h" "${{base_path}}/*_ps5.cc")
    foreach(_ps5 ${{_ps5_sources}})
      string(REGEX REPLACE "_ps5\\\\.(h|cc)$" "_posix.\\\\1" _posix_twin "${{_ps5}}")
      list(REMOVE_ITEM _plat_sources "${{_posix_twin}}")
    endforeach()
    list(APPEND _plat_sources ${{_ps5_sources}})
    list(FILTER _sources EXCLUDE REGEX "(_wx|/wx_locale|/icon_decode)\\\\.(h|cc)$")  {MARK} wxWidgets UI is desktop-only
{old}'''
    assert old in s
    return s.replace(old, new, 1)


def top(s):
    if MARK in s:
        return s
    old = "# Third-party headers as SYSTEM to suppress warnings under -Werror\n"
    new = f"""{MARK} PS5 build flags
if(PS5)
  # libc++ 18: std::jthread/stop_token are behind the experimental switch;
  # ps5_compat.h supplies std::atomic_ref (libc++ 19+).
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:-fexperimental-library>"
    "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include ${{PROJECT_SOURCE_DIR}}/src/xenia/base/ps5_compat.h>")
  add_compile_definitions(__BSD_VISIBLE=1)
endif()
{old}"""
    assert old in s
    return s.replace(old, new, 1)


def ffmpeg_macros(s):
    old = """    target_compile_definitions(${target} PRIVATE
      _GNU_SOURCE
      _POSIX_C_SOURCE=200809L
      _XOPEN_SOURCE=700
    )"""
    if old not in s or MARK + " FreeBSD" in s:
        return s
    return s.replace(old, f"""    if(NOT PS5)  {MARK} FreeBSD headers hide C11 (max_align_t) under these
{old}
    endif()""", 1)


def isa(s):
    # The console's CPU is Zen 2: x86-64-v3 (AVX2/BMI2/FMA), already proven by
    # way-3's native code. Edge built with plain -mavx left that on the table.
    # No FMA contraction, so GPU math gives the same bits as before.
    if MARK + " ISA" in s:
        return s
    old = """  if(XE_TARGET_X86_64)
    add_compile_options(-mavx)
  endif()"""
    if old not in s:
        raise SystemExit("CMakeLists.txt: -mavx anchor not found")
    return s.replace(old, f"""  if(XE_TARGET_X86_64 AND PS5)  {MARK} ISA
    add_compile_options(-march=x86-64-v3 -mtune=znver2 -ffp-contract=off)
  elseif(XE_TARGET_X86_64)
    add_compile_options(-mavx)
  endif()""", 1)


edit("CMakeLists.txt", top)
edit("CMakeLists.txt", isa)
edit("cmake/XeniaHelpers.cmake", helpers)
edit("third_party/CMakeLists.txt", third_party)
edit("third_party/CMakeLists.txt", ffmpeg_macros)
edit("src/xenia/CMakeLists.txt", xenia_dirs)
