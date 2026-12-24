#!/bin/bash
# ds41 WP11b: coordinator's exclusive four-card window, never the pair3 runner.
set -euo pipefail
phase=${1:?usage: ds41_block_window.sh sample|greedy|speed}
root=${DS41_MODELS:-/mnt/qwen-test/maya-models-2026-12-15}
model="$root/DeepSeek-1214-UD-Q4_K_XL/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf"
draft="$root/DeepSeek-1214-DSpark/dspark/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf"
export FNX_DS41_COLD=copy
export FNX_DS41_ENGRAM="$root/Engram-Q6_K-1214/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00004-of-00005.gguf,$root/Engram-Q6_K-1214/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00005-of-00005.gguf"
export FNX_LANES=6 FNX_MAX_CTX=32768 FNX_BDECODE_K=5 FNX_BDECODE_EOS=0
mkdir -p out
case "$phase" in
sample)
    for lanes in 2 3 4 5 6; do
        FNX_DSPARK="$draft" FNX_BATCH_DRAFTS=block SAMPLE_TEST_LANES=$lanes \
            bin/sample_test "$model" none none ref/ds41_intervals.bin 600 24 \
            > "out/wp11b-sample-$lanes.log" 2>&1
        tail -4 "out/wp11b-sample-$lanes.log"
    done
    ;;
greedy)
    FNX_DSPARK="$draft" FNX_BATCH_DRAFTS=block FNX_BLOCK_CONF=0 FNX_BATCH_FIXED=5 \
        FNX_BDECODE_TEMP=0 FNX_BDECODE_LK=0 FNX_BATCH_TRACE=1 bin/fnx_run "$model" lanes_decode none 256 \
        ds41_intervals ds41_toposort ds41_rate-limiter ds41_edits ds41_ttl-cache \
        > out/wp11b-greedy.log 2>&1
    # batch acceptance lines give offered / accepted / emitted tokens per round.
    tail -12 out/wp11b-greedy.log
    ;;
speed)
    for source in lookup block; do
        if [ "$source" = block ]; then export FNX_DSPARK="$draft"; else unset FNX_DSPARK; fi
        nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,power.draw --format=csv -l 1 \
            > "out/wp11b-speed-$source-gpus.csv" &
        monitor_pid=$!
        trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
        FNX_BATCH_DRAFTS=$source bin/fnx_run "$model" lanes_decode none 128 \
            ds41_intervals ds41_intervals,ds41_edits \
            ds41_intervals,ds41_edits,ds41_toposort,ds41_ttl-cache \
            ds41_intervals,ds41_edits,ds41_toposort,ds41_ttl-cache,ds41_rate-limiter,ds41_intervals \
            > "out/wp11b-speed-$source.log" 2>&1
        kill "$monitor_pid"
        wait "$monitor_pid" || true
        trap - EXIT
        tail -8 "out/wp11b-speed-$source.log"
    done
    ;;
*) echo 'usage: ds41_block_window.sh sample|greedy|speed' >&2; exit 2 ;;
esac
