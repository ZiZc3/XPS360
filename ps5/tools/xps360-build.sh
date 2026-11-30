#!/usr/bin/env bash
# XPS360 PS5 build driver (run in WSL).
#   tools/xps360-build.sh [--reconfigure] [targets...]
# Applies tools/patch_cmake_ps5.py + tools/patch_src_ps5.py to ~/ps5/xps360/src,
# configures ~/ps5/xps360/build-ps5 for the PS5 and builds with an error summary.
set -uo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
src=$HOME/ps5/xps360/src
build=$HOME/ps5/xps360/build-ps5
sdk=$HOME/ps5/xps360/stack/PS5_Vulkan/.deps/native/ps5-payload-sdk
export PS5_PAYLOAD_SDK=$sdk

reconf=0
if [[ ${1:-} == --reconfigure ]]; then reconf=1; shift; fi
targets=${*:-"xenia-base xenia-cpu xenia-cpu-backend-x64 xenia-kernel xenia-vfs xenia-core xenia-apu xenia-apu-nop xenia-gpu xenia-gpu-null xenia-gpu-vulkan xenia-hid xenia-hid-nop xenia-ui xenia-ui-vulkan xenia-net xenia-patcher"}

cd "$src" || exit 1
python3 "$here/patch_cmake_ps5.py" . | grep -v unchanged; true
python3 "$here/patch_src_ps5.py" . | grep -v unchanged; [[ ${PIPESTATUS[0]} == 0 ]] || exit 1
python3 - <<'P'
import importlib.util, os
spec = importlib.util.spec_from_file_location("xb", "xenia-build.py")
xb = importlib.util.module_from_spec(spec); spec.loader.exec_module(xb)
xb.generate_version_h(os.path.expanduser("~/ps5/xps360/build-ps5"))
P
# XPS360 rel1: release mode default (ps5_release_mode) - XPS360_RELEASE=1 makes
# a release build. Written only when it changes (one file rebuilds then).
mkdir -p "$build"
rel_want="#define XPS360_RELEASE_BUILD ${XPS360_RELEASE:-0}"
if [[ "$(cat "$build/xps360_release_build.h" 2>/dev/null)" != "$rel_want" ]]; then
  echo "$rel_want" > "$build/xps360_release_build.h"
fi
echo "release build: ${XPS360_RELEASE:-0}"

if [[ $reconf == 1 || ! -f $build/build.ninja ]]; then
  cmake -S . -B "$build" -G Ninja -DCMAKE_TOOLCHAIN_FILE="$sdk/toolchain/prospero.cmake" -DCMAKE_BUILD_TYPE=Release \
    -DXENIA_ENABLE_LTO=OFF -DXENIA_BUILD_TESTS=OFF \
    -DXPS360_HOST_SHADER_CC="$HOME/ps5/xps360/build-host/host_tools/xenia-shader-cc" \
    -DSLANGC_PATH="$src/.slang/2026.8/bin/slangc" > "$HOME/ps5/xps360/cfg.log" 2>&1 \
    || { grep -A8 "CMake Error" "$HOME/ps5/xps360/cfg.log" | head -40; exit 1; }
  echo "configured"
fi

log=$HOME/ps5/xps360/build.log
start=$(date +%s)
ninja -C "$build" -k 0 -j${XPS360_JOBS:-8} $targets > "$log" 2>&1
rc=$?
echo "build rc=$rc in $(( $(date +%s) - start ))s, failed files: $(grep -c 'FAILED:' "$log")"
grep "FAILED:" "$log" | grep -oE "[^ /]+\.(cc|cpp|c)\.o" | sort -u | tr '\n' ' '; echo
grep -E "error:" "$log" | sed -E "s#^$src/##; s#^$sdk/target/include/#SDK:#; s#:[0-9]+:[0-9]+:#:#" \
  | sort | uniq -c | sort -rn | head -${XPS_ERRS:-60}
exit $rc
