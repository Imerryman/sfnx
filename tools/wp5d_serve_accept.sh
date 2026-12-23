#!/bin/bash
# WP5d-serve's requested CI subset, run only by remote.sh (build kind).
set -euo pipefail
mkdir -p out/wp5d-serve
for cfg in fnx:4 fnx:2 fnx:6 nano:2 35b:2 ds41:6; do
    model=${cfg%:*} cards=${cfg#*:}
    # Each final acceptance configuration starts clean, within this test tree only.
    rm -rf bin build
    case $model in
        nano) targets='bin/sfnx bin/fnx_run bin/nano_probe bin/nano_contract_test bin/nano_top_test bin/sfnx_input_test bin/rope_test bin/pipe_sched_test bin/pf_ring_plan_test bin/pipe_gpu_test' ;;
        ds41) targets='bin/ds41_probe bin/ds41_contract_test bin/gguf_test bin/sfnx_input_test bin/rope_test bin/pipe_sched_test' ;;
        *) targets='lab bin/sfnx test-bin' ;;
    esac
    log=out/wp5d-serve/$model-$cards.log
    {
        make -j18 FNX_MODEL="$model" FNX_NCARD="$cards" $targets
        bin/sfnx_input_test
        if [ "$model" != nano ] && [ "$model" != ds41 ]; then
            bin/batch_plan_test
            bin/pipe_chan_test
            bin/card_check_test
            bin/ff_split_test
        fi
        if [ "$model" != ds41 ]; then bin/pf_ring_plan_test; fi
        bin/pipe_sched_test
        bin/rope_test
        if [ "$model" = nano ]; then bin/nano_contract_test; fi
        if [ "$model" = ds41 ]; then bin/ds41_contract_test; bin/gguf_test; fi
        tools/build_guards_check.sh
        echo "PASS $cfg"
    } > "$log" 2>&1
    tail -12 "$log"
done
# Leave the model-free pair3 test ready for a single short gpu call.
make -j18 FNX_MODEL=fnx FNX_NCARD=4 bin/pipe2_gpu_test > out/wp5d-serve/gpu-build.log 2>&1
