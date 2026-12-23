#!/bin/bash
# ds41 WP9d: coordinator's allocated SIX-card window, after building FNX_NCARD=6.
# Populate out/wp2/ds41_{intervals,ttl-cache}_final.lgr from WP2 and
# out/four/ds41_{intervals,ttl-cache}.lgr from tonight's four-card run first.
set -euo pipefail
export FNX_STAGES=0-3:0-27,4-5:27-40 FNX_STAGE_SLOTS=2 FNX_PIPE_GROUPS=2
export FNX_DS41_COLD=copy FNX_DS41_BACKING=ring FNX_BATCH_DRAFTS=lookup
export FNX_DS41_SLAB_MIB=4096 FNX_DS41_PAGECACHE_MIB=16384
export FNX_MAX_CTX=4096 FNX_LANES=6 FNX_BDECODE_EOS=0
for task in intervals ttl-cache; do
    test -s "out/wp2/ds41_${task}_final.lgr"
    test -s "out/four/ds41_${task}.lgr"
    bash tools/ds41_engine_check.sh logits "ref/ds41_${task}.bin" "out/wp2/ds41_${task}_final.lgr" 5 "out/wp9d-six-${task}.lgr" > "out/wp9d-six-${task}.log" 2>&1
    bash tools/ds41_engine_check.sh compare "out/wp2/ds41_${task}_final.lgr" "out/wp9d-six-${task}.lgr"
    bash tools/ds41_engine_check.sh compare "out/four/ds41_${task}.lgr" "out/wp9d-six-${task}.lgr"
done
bash tools/ds41_engine_check.sh lanes_greedy ref/ds41_intervals.bin 6 64 > out/wp9d-six-greedy.log 2>&1
# The parent window must expose exactly the six test cards; record their UUIDs,
# power and utilization throughout each speed run.
nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,power.draw --format=csv -l 1 > out/wp9d-six-power.csv &
monitor_pid=$!
trap 'kill "$monitor_pid"; wait "$monitor_pid" || true' EXIT
for run in \
    ref/ds41_intervals.bin,ref/ds41_ttl-cache.bin \
    ref/ds41_intervals.bin,ref/ds41_ttl-cache.bin,ref/ds41_intervals.bin,ref/ds41_ttl-cache.bin \
    ref/ds41_intervals.bin,ref/ds41_ttl-cache.bin,ref/ds41_intervals.bin,ref/ds41_ttl-cache.bin,ref/ds41_intervals.bin,ref/ds41_ttl-cache.bin; do
    bash tools/ds41_engine_check.sh lanes_decode lookup 64 "$run"
done > out/wp9d-six-decode.log 2>&1
