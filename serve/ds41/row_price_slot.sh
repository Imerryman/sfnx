#!/usr/bin/env bash
set -euo pipefail
source "${OUT:-/out}/env.sh"
source "${OUT:-/out}/lib.sh"
served
unset FNX_DS41_BATCH_VERIFY_MS
export FNX_DS41_ADAPT=0 FNX_MAX_CTX=262144 FNX_LANES=6 FNX_BDECODE_TEMP=0 FNX_BLOCK_CONF=0.7
export FNX_REPLIES_CONFIRM=1 FNX_REPLIES_IN="${BENCH}/recorded/replies.txt"
prices='29:31.03:33.06:35.09:37.12:39.15:41.18:43.21:45.24:47.27:49.30:51.33:53.36:55.39:57.42:59.45'
consistent='11:12.6:14.2:15.8:17.4:19:20.6:22.2:23.8:25.4:27:28.6:30.2:31.8:33.4:35'
plan="${BENCH}/recorded/plan.txt"
arms="arms=$plan,-,FNX_DS41_BATCH_VERIFY_MS=$prices,FNX_DS41_BATCH_VERIFY_MS=$consistent,FNX_BLOCK_CONF=0.6"
timeout -k 10s 1980s stdbuf -oL bin/fnx_run "$MODEL" lanes_decode block 256 "$arms" > "$OUT/arms.log" 2> "$OUT/arms.err"
if [[ ${FNX_BDECODE_CHECK:-0} == 1 ]]; then
    grep -Fx 'lanes_decode: every run could start' "$OUT/arms.log"
    exit
fi
python3 serve/ds41/row_price_slot.py "$OUT/arms.log" | tee "$OUT/result.txt" "$OUT/summary.txt"
