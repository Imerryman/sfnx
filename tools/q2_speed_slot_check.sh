#!/usr/bin/env bash
set -euo pipefail
work=$(mktemp -d)
export OUT="$work/out" BENCH="$work/bench" PREFIX="$PWD" MODELS="$work/models"
export SERVED=1 FNX_BDECODE_CHECK=1 FNX_STAGES=0-3:0-20,4-7:20-40 FNX_DSPARK_DEVICE=4
mkdir -p "$OUT" "$BENCH/recorded"
cp serve/ds41/{lib,env}.sh "$OUT/"
python3 - "$BENCH/recorded" <<'PY'
from pathlib import Path
import struct
import sys
path = Path(sys.argv[1])
prompt = [123, 234]
words = [42] * 16
(path / "lane0.bin").write_bytes(struct.pack("<i6siq18f", 6, b"tokens", 1, 18, *(prompt + words)))
(path / "plan.txt").write_text("lane lane0.bin\nround any 8 2\n")
key = 0xcbf29ce484222325
for byte in struct.pack("<2I", *prompt):
    key = (key ^ byte) * 0x100000001b3 & 0xffffffffffffffff
(path / "replies.txt").write_text(f"{key:016x} 16 length " + ",".join(map(str, words)) + "\n")
PY
bash serve/ds41/row_price_slot.sh || { cat "$OUT/arms.err"; exit 1; }
sed -i 's/42/43/g' "$BENCH/recorded/replies.txt"
if bash serve/ds41/row_price_slot.sh; then
    echo "the lab accepted mismatched recorded tokens" >&2
    exit 1
fi
grep -F 'mismatched recorded reply' "$OUT/arms.err"
