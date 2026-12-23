#!/bin/bash
# WP5d-kv's requested CI subset; run only through remote.sh (CPU build kind).
set -euo pipefail
mkdir -p out
rm -rf bin build
for entry in fnx:4 fnx:2 fnx:6 35b:2 nano:2 ds41:6; do
    model=${entry%:*} cards=${entry#*:}
    targets='lab bin/sfnx test-bin bin/sfnx_stage bin/kv_page_test'
    case "$model" in
        nano) targets='bin/sfnx bin/fnx_run bin/nano_probe bin/nano_contract_test bin/nano_top_test bin/sfnx_input_test bin/rope_test bin/pipe_sched_test bin/pf_ring_plan_test bin/pipe_gpu_test' ;;
        ds41) targets='bin/ds41_probe bin/ds41_contract_test bin/gguf_test bin/sfnx_input_test bin/rope_test bin/pipe_sched_test' ;;
    esac
    echo "BUILD $entry"
    make FNX_MODEL="$model" FNX_NCARD="$cards" $targets bin/kv_layout_test > "out/build-$model-$cards.log" 2>&1
    {
        bin/kv_layout_test
        bin/sfnx_input_test
        bin/pipe_sched_test
        bin/rope_test
        if [ "$model" != ds41 ]; then bin/pf_ring_plan_test; fi
        case "$model" in
            fnx|35b)
                bin/batch_plan_test
                bin/pipe_chan_test
                bin/card_check_test
                bin/ff_split_test
                cp bin/qsa_split_test "bin/qsa_split_test_${model}${cards}"
                cp bin/kv_page_test "bin/kv_page_test_${model}${cards}"
                ;;
            nano) bin/nano_contract_test ;;
            ds41) bin/ds41_contract_test; bin/gguf_test ;;
        esac
        tools/build_guards_check.sh
    } > "out/test-$model-$cards.log" 2>&1
    if [ "$model" = fnx ]; then
        make FNX_MODEL=fnx FNX_NCARD="$cards" bin/kv_capacity >> "out/build-$model-$cards.log" 2>&1
        if [ "$cards" != 6 ]; then
            bin/kv_capacity 1424 12993 > "out/capacity-$cards.txt"
            bin/kv_capacity --legacy > "out/capacity-legacy-$cards.txt"
        fi
        cp bin/fnx_run "bin/fnx_run_f$cards"
        cp bin/sfnx_stage "bin/sfnx_stage_f$cards"
    fi
    echo "PASS $entry"
done
