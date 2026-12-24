#!/bin/bash
# Coordinator only: inside the six-card window's container, with all six GPUs and Flash-Next mounted.
# Usage: bash tools/kv_window.sh MODEL.gguf
# Build tools/kv_acceptance.sh first; GPU jobs are deliberately not queued by this script's author.
set -euo pipefail
G=${1:?MODEL.gguf}
mkdir -p out/kv-window
export FNX_MAX_CTX=262144 FNX_PAR_LAUNCH=1 FNX_DRAFT_GRAPHS=1 FNX_PF_PASS=2 FNX_MTP_EXPERTS=q2_0 FNX_NGRAM=disk
export FNX_PIPE_SHM=/dev/shm/sfnx-kv-window
prlimit --as=4294967296 timeout 300 python3 - <<'PY'
from pathlib import Path
import struct
p = Path('ref/long64.bin').read_bytes()
# ref_tokens reads a named f32 tokens record, not a raw array. Repeat its payload and write a fresh shape.
assert len(p) >= 22 and p[:10] == struct.pack('<I', 6) + b'tokens'
rank, count = struct.unpack_from('<Iq', p, 10)
assert rank == 1 and count > 0 and len(p) == 22 + 4 * count
payload = p[22:]
for n in (65536, 24576):
    tokens = (payload * ((n + count - 1) // count))[:n * 4]
    Path(f'out/kv-window/prompt-{n}.bin').write_bytes(p[:10] + struct.pack('<Iq', 1, n) + tokens)
PY
for spec in 2:65536 6:24576; do
    lanes=${spec%:*} rows=${spec#*:}
    export FNX_LANES=$((2 * lanes))
    ref=out/kv-window/prompt-$rows.bin
    label=${lanes}x${rows}
    CUDA_VISIBLE_DEVICES=0,1,2,3 FNX_FF_BLOCKS=auto FNX_LANES_OUT=out/kv-window/$label-solo.tokens \
        timeout 3600 bin/fnx_run_f4 "$G" lanes_greedy "$ref" "$lanes" 64 > out/kv-window/$label-solo.log 2>&1
    export FNX_PIPE_ID=$RANDOM$RANDOM
    CUDA_VISIBLE_DEVICES=4,5 FNX_LAYERS=34,48 FNX_FF_BLOCKS=10,10 FNX_EXPERT_RAM_GIB=1 FNX_GRAPH_SLOTS=2 \
        timeout 3700 bin/sfnx_stage_f2 "$G" none > out/kv-window/$label-last.log 2>&1 &
    last=$!
    trap 'kill "$last" 2>/dev/null || true' EXIT
    CUDA_VISIBLE_DEVICES=0,1,2,3 FNX_LAYERS=0,34 FNX_FF_BLOCKS=6,6,4,4 FNX_EXPERT_RAM_GIB=0 FNX_GRAPH_SLOTS=3 \
        FNX_LANES_OUT=out/kv-window/$label-pair.tokens \
        timeout 3600 bin/fnx_run_f4 "$G" lanes_greedy "$ref" "$lanes" 64 > out/kv-window/$label-first.log 2>&1
    wait "$last"
    trap - EXIT
    cmp out/kv-window/$label-solo.tokens out/kv-window/$label-pair.tokens
    echo "PASS $label (alone=together within each run; 4 cards=4+2 tokens)"
done
