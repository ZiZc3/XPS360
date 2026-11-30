#!/usr/bin/env bash
# XPS360: link the PS5 title (run in WSL after tools/xps360-build.sh xps360-app).
#   tools/link-title.sh            -> ~/ps5/xps360/dist/<TITLE_ID of tools/ps5ctl.py> (app "XPS360")
# Same recipe as the console probe: app CRT, RADV link rules, every static
# library of the build in one group, our libc stand-ins, sign, import check.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
vk=$HOME/ps5/xps360/stack/PS5_Vulkan
sdk=$vk/.deps/native/ps5-payload-sdk
# Pinned driver: RADV at the reference's Mesa 0b2d6d1 (newer 1ba9874 broke rendering: dot grid, pixel rain).
archive=$HOME/ps5/xps360/radv-pinned-0b2d6d1-p3i/lib/libvulkan_radeon.ps5.a
native=$vk/tooling/native
tool=$HOME/ps5/xog/tool/ps5-native-tool
build=${XPS_BUILD:-$HOME/ps5/xps360/build-ps5}  # XPS360 tid: XPS_BUILD/XPS_SRC = another tree (worktree builds)
out=$HOME/ps5/xps360/link
# XPS360 tid: the title id comes from tools/ps5ctl.py (TITLE_ID, PPSA93442; was PPSA36001).
ID=${ID:-$(sed -n 's/^TITLE_ID = "\([A-Z0-9]*\)".*/\1/p' "$here/ps5ctl.py")}
[[ $ID =~ ^[A-Z]{4}[0-9]{5}$ ]] || { echo "no title id in $here/ps5ctl.py" >&2; exit 1; }
# Not $NAME: WSL sets NAME to the machine name (the title showed the machine name).
NAME=${XPS_NAME:-XPS360}
app=$HOME/ps5/xps360/dist/$ID
mkdir -p "$out/obj" "$out/stubs"
cc() { PS5_PAYLOAD_SDK="$sdk" sh "$vk/tooling/prospero-clang18" "$@"; }

cc -std=c++20 -O2 -fno-exceptions -fno-rtti -c "$native/app_crt.cpp" -o "$out/obj/app_crt.o"
cc -std=c++20 -O2 -fno-exceptions -fno-rtti -c "$native/app_cpp_runtime.cpp" -o "$out/obj/app_cpp_runtime.o"
cc -std=gnu11 -O2 -D__BSD_VISIBLE=1 -c "${XPS_SRC:-$HOME/ps5/xps360/src}/src/xenia/app_ps5/libc_gaps_ps5.c" -o "$out/obj/libc_gaps_ps5.o"
stub() {
  cc -std=c11 -O2 -fPIC -c "$vk/$2" -o "$out/obj/$1_stub.o"
  "$sdk/bin/prospero-lld" --shared -soname "$1.prx" -o "$out/stubs/$1.so" "$out/obj/$1_stub.o"
}
stub libSceAgc vendor/ps5/sdk/stubs/agc_canary_link_stub.c
stub libSceAgcDriver vendor/ps5/sdk/stubs/agc_driver_canary_link_stub.c

source "$vk/tools/radv-link.sh"
radv_link_recipe "$vk" "$sdk" "$archive"
# XPS360 cc-b: the platform heap's six allocation wraps renamed in a copy of its
# archive (__wrap_malloc -> xps360_plat_malloc, ...), so the title's own wraps
# (app_ps5/xps360_cc_heap.inc, ps5_cc_heap) come first and hand every call on
# to them. free and the rest stay the platform's.
plat_lib=$sdk/target/lib/libps5platform.a
plat_ccb=$out/libps5platform-ccb.a
redef=()
for w in malloc calloc realloc posix_memalign aligned_alloc memalign; do
  redef+=(--redefine-sym "__wrap_$w=xps360_plat_$w")
done
"$sdk/bin/llvm-objcopy" "${redef[@]}" "$plat_lib" "$plat_ccb"
plat_found=0
for i in "${!radv_link_inputs[@]}"; do
  if [[ ${radv_link_inputs[$i]} == "$plat_lib" ]]; then radv_link_inputs[$i]=$plat_ccb; plat_found=1; fi
done
[[ $plat_found == 1 ]] || { echo "cc-b: the platform archive is not in the link inputs" >&2; exit 1; }
# libc functions the console doesn't bind: our xp_* stand-ins (libc_gaps_ps5.c), kept local.
# isatty/symlink/link/pathconf: found unbound by the title's import check, run 1 (2026-11-14).
gaps="mkstemp readlink isatty symlink link pathconf nextafterf strsignal posix_madvise mallctl getpwnam_r cpuset_getaffinity statfs wait wait4"
{ printf '{\n    local:\n'; for g in $gaps; do printf '        %s;\n' "$g"; done; printf '};\n'; } > "$out/libc-local.map"
for g in $gaps; do radv_link_flags+=("--defsym=$g=xp_$g"); done
radv_link_flags+=(--version-script "$out/libc-local.map")
radv_link_flags+=(--wrap=geteuid --wrap=getegid --wrap=getuid --wrap=getgid)
# Thread profiler (app_ps5/profiler_ps5.cc): every thread name registers the thread.
radv_link_flags+=(--wrap=pthread_set_name_np)
# P0 master clock (app_ps5/vclock_ps5.cc): the driver's VideoOut handle and flips.
radv_link_flags+=(--wrap=sceVideoOutOpen --wrap=sceVideoOutSubmitFlip)
# XPS360 120hz (app_ps5/vclock_ps5.cc): the driver's 120 Hz question; "no" unless this start wants 120.
radv_link_flags+=(--wrap=sceVideoOutIsOutputSupported)
# Kernel-call counters (app_ps5/syscall_stats_ps5.cc).
for w in mprotect sceKernelMprotect clock_gettime gettimeofday ioctl mmap munmap sceKernelMunmap sched_yield nanosleep usleep _umtx_op pthread_cond_wait pthread_cond_timedwait pthread_mutex_lock sem_wait poll kevent memcpy memmove memset memcmp strlen; do
  radv_link_flags+=(--wrap=$w)
done
# C++ thread_local destructors: ours (libc_gaps_ps5.c), not the SDK's pthread-key list,
# which walked into another thread's stale value on the console (runs 5-7).
for i in "${!radv_link_flags[@]}"; do
  if [[ ${radv_link_flags[$i]} == --defsym=__cxa_thread_atexit_impl=* ]]; then
    radv_link_flags[$i]=--defsym=__cxa_thread_atexit_impl=xp___cxa_thread_atexit_impl
  fi
done

# The title code first, then every static library of the build.
mapfile -t libs < <(find "$build" -name "*.a" | sort)
# XPS360 6g: the per-game native modules (build-ps5/native/*.a, GTA IV ~60 MB of
# code) only with XPS_NATIVE_GAMES=1 (old behaviour); ps5_native is off by default.
native_objs=()
if [[ ${XPS_NATIVE_GAMES:-0} != 1 ]]; then
  mapfile -t libs < <(printf '%s\n' "${libs[@]}" | grep -v "^$build/native/")
  # Way 3's battle test (off) reads gta4_battle.cpp's list: an empty one.
  printf 'const unsigned xps360_battle_addresses[1] = {0};\nconst int xps360_battle_count = 0;\n' \
    > "$out/obj/no_native_games.c"
  cc -std=c11 -O2 -c "$out/obj/no_native_games.c" -o "$out/obj/no_native_games.o"
  native_objs=("$out/obj/no_native_games.o")
else
  # xps360_main.cc refers to the module weakly: make the linker pull it in.
  native_objs=(-u xps360_native_register_gta4)
fi
# XPS360 Native on the console: LLVM for the PS5 (only what is referenced is kept).
if [[ -d $HOME/ps5/xps360/llvm-ps5/lib ]]; then
  mapfile -t llvm_libs < <(find "$HOME/ps5/xps360/llvm-ps5/lib" -name "libLLVM*.a" | sort)
  libs+=("${llvm_libs[@]}")
fi
app_lib=$(find "$build" -name "libxps360-app.a")
[[ -n $app_lib ]] || { echo "no libxps360-app.a: build the xps360-app target first" >&2; exit 2; }
echo "linking ${#libs[@]} static libraries"

rm -f "$out/llvm-pie.elf"
"$sdk/bin/prospero-lld" "${radv_linker_script[@]}" --gc-sections --eh-frame-hdr --no-dynamic-linker \
  -z nodynamic-undefined-weak --error-limit=0 "${radv_link_flags[@]}" \
  --version-script "$native/app-symbols.map" --exclude-libs=ALL -e _start -o "$out/llvm-pie.elf" \
  "$out/obj/app_crt.o" "$out/obj/app_cpp_runtime.o" "$out/obj/libc_gaps_ps5.o" "${native_objs[@]}" \
  --whole-archive "$app_lib" --no-whole-archive \
  --start-group "${libs[@]}" --end-group \
  "$out/stubs/libSceAgc.so" "$out/stubs/libSceAgcDriver.so" "${radv_link_inputs[@]}" \
  "$sdk/target/lib/libc++experimental.a" \
  --as-needed "$sdk"/target/lib/*.so > "$out/link.txt" 2>&1 || true
if [[ ! -f $out/llvm-pie.elf ]]; then
  echo "LINK FAILED: $(grep -c 'undefined symbol' "$out/link.txt") undefined"
  grep -E "undefined symbol|duplicate symbol|error:" "$out/link.txt" | sed -E 's/^ld.lld: error: //' \
    | sort | uniq -c | sort -rn | cut -c1-150 | head -${XPS_ERRS:-80}
  exit 1
fi

"$tool" link --in "$out/llvm-pie.elf" --out "$out/eboot.elf" --stub-dir "$sdk/target/lib" \
  --stub "$out/stubs/libSceAgc.so" --stub "$out/stubs/libSceAgcDriver.so" \
  --module-sdk 0x02000009 --companion-sdk 0x08050001 --file-name eboot.elf
rm -rf "$app"
mkdir -p "$app/sce_sys" "$app/sce_module"
"$tool" self --sign --in "$out/eboot.elf" --out "$app/eboot.bin" --magic 0x1D3D154F
python3 - "$here/sce_sys/param.json" "$app/sce_sys/param.json" "$ID" "$NAME" <<'P'
import json, sys
p = json.load(open(sys.argv[1]))
i, name = sys.argv[3], sys.argv[4]
p["titleId"] = i
p["conceptId"] = i[4:]
p["contentId"] = "UP9000-" + i + "_00-XPS360TEST000001"
# App memory (thread stacks, malloc, anonymous mmap): the default ~448 MiB ran
# out (run 20: 8 MiB left once GTA IV's 33,806 functions were compiled). The
# kernel takes the title's param.json size (2 MiB..1 GiB), as KytyPS5 used.
p.setdefault("kernel", {})["flexibleMemorySize"] = 1 << 30
for loc in p.get("localizedParameters", {}).values():
    if isinstance(loc, dict) and "titleName" in loc:
        loc["titleName"] = name
json.dump(p, open(sys.argv[2], "w"), indent=2)
P
cp "$here/sce_sys/icon0.png" "$here/sce_sys/pic0.dds" "$here/sce_sys/pic1.dds" "$app/sce_sys/"
cp "$HOME/ps5/PS5_Vulkan/runtime/libc.prx" "$app/sce_module/libc.prx"
"$tool" self --inspect --file "$app/eboot.bin" > /dev/null

# Imports the console has never bound for us: each is a crash at rip 0 if missing.
llvm-readelf-18 -r --wide "$out/llvm-pie.elf" | awk '$3 == "R_X86_64_GLOB_DAT" || $3 == "R_X86_64_JUMP_SLOT" { print $5 }' \
  | sort -u > "$out/import-names.txt"
# For the title's start-up check (xps360_main.cc CheckImports): "slot <addr> <name>"
# per GOT slot, and "main <addr>" to find the load bias.
{
  llvm-readelf-18 -r --wide "$out/llvm-pie.elf" | awk '$3 == "R_X86_64_GLOB_DAT" || $3 == "R_X86_64_JUMP_SLOT" { print "slot", $1, $5 }'
  llvm-nm-18 "$out/llvm-pie.elf" | awk '$3 == "xps360_bias_anchor" { print "main", $1, "main" }'
} > "$app/imports.txt"
cp "$out/import-names.txt" "$app/import-names.txt"
known=$(awk '{print $NF}' "$app/imports.txt" 2>/dev/null | sort -u)
unknown=$(comm -23 "$out/import-names.txt" <(echo "$known"))
echo "imports: $(wc -l < "$out/import-names.txt"), never seen on the console: $(echo -n "$unknown" | grep -c . || true)"
echo "$unknown" | tr '\n' ' '; echo
ls -la "$app/eboot.bin"
# XPS360 6p: the write helper payload next to the eboot (upload it with the eboot once).
bash $here/writer/build-writer.sh "$app/xps360-writer.elf" || echo "xps360-writer FAILED to build (writes stay in the app)"
# XPS360 tid: old scripts copy from dist/PPSA36001: point it at the new folder.
if [[ $ID != PPSA36001 ]]; then rm -rf "$HOME/ps5/xps360/dist/PPSA36001"; ln -sfn "$ID" "$HOME/ps5/xps360/dist/PPSA36001"; fi
echo LINK_OK
