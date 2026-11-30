#!/usr/bin/env bash
# XPS360 6p: builds the write helper payload (tools/writer/xps360_writer.c)
# with the PS5 payload SDK (same recipe as XPSemu's tools/build-wbwriter.sh).
#   tools/writer/build-writer.sh <output.elf>
# The app streams it to elfldr (port 9021) at start-up; it must end exactly at
# its section-header table (elfldr gives the bytes after it to the helper as
# its stdin, so trailing bytes would corrupt the first frames). Checked here.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
TID=$(sed -n 's/^TITLE_ID = "\([A-Z0-9]*\)".*/\1/p' $here/../ps5ctl.py)  # XPS360 tid
out=${1:-$HOME/ps5/xps360/dist/$TID/xps360-writer.elf}
sdk=$HOME/ps5/PS5_Vulkan/.deps/native/ps5-payload-sdk
cc=$sdk/bin/prospero-clang
src=$here/xps360_writer.c
inc=$here/../../ps5-layer/xenia/base

[ -x "$cc" ] || { echo "xps360-writer: payload SDK clang not found at $cc" >&2; exit 2; }
mkdir -p "$(dirname "$out")"
"$cc" -std=gnu11 -O2 -Wall -Wextra -Werror -I "$inc" -Wl,--build-id=none -o "$out" "$src"

python3 - "$out" <<'PY'
import struct, sys
d = open(sys.argv[1], 'rb').read()
if len(d) < 64 or d[:6] != b"\x7fELF\x02\x01":
    raise SystemExit("xps360-writer: not a little-endian ELF64")
shoff = struct.unpack_from('<Q', d, 40)[0]
entsize, count = struct.unpack_from('<HH', d, 58)
if entsize != 64 or count == 0 or shoff < 64:
    raise SystemExit("xps360-writer: no ordinary ELF64 section headers")
if shoff + count * entsize != len(d):
    raise SystemExit("xps360-writer: trailing bytes after the section table")
print("xps360-writer: %s (%d bytes, framing ok)" % (sys.argv[1], len(d)))
PY
