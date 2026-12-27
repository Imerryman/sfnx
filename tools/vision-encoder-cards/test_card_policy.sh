#!/usr/bin/env bash
set -euo pipefail
[[ ${GITHUB_ACTIONS:-} == true ]]
fixture="$RUNNER_TEMP/encoder-policy"
install -d "$fixture/bin" "$fixture/out"
cat > "$fixture/bin/python3" <<'PY'
#!/usr/bin/env bash
[[ ! ${FNX_STAGE_SLOTS+x} && ! ${FNX_GRAPH_SLOTS+x} ]] || exit 8
if [[ $1 == */overlap_cards.py ]]; then
    [[ $SCENARIO != incomplete ]] || exit 1
    printf '%s\n' 'VERDICT OVERLAP-COMPARISON FAIL' 'SERVE vision.overlap_encode off' 'RUN OVERLAP FINISHED'
elif [[ "$2" == oracle ]]; then
    for arm in exact fused; do
        for check in ROWS PAIR MEMORY; do
            printf 'VERDICT %s-%s PASS\n' "$check" "$arm"
        done
    done
    printf '%s\n' 'VERDICT ROWS PASS'
    if [[ $SCENARIO == slow ]]; then
        printf '%s\n' 'VERDICT SPEED-fused FAIL screenshot_median_ms=1250'
    else
        printf '%s\n' 'VERDICT SPEED-fused PASS screenshot_median_ms=900'
    fi
else
    printf 'VERDICT SERVED-%s PASS\nVERDICT CROPS-%s PASS\n' "$3" "$3"
    if [[ $SCENARIO != untested ]]; then
        printf 'VERDICT OVERLAP-%s PASS\n' "$3"
    fi
    if [[ $3 == fused ]]; then
        [[ $SCENARIO != incomplete ]] || exit 1
        if [[ $SCENARIO == fallback ]]; then
            printf '%s\n' 'VERDICT FUSED-served FAIL'
        else
            printf '%s\n' 'VERDICT FUSED-served PASS'
        fi
    fi
fi >> "$VISION_CARD_OUT/summary.txt"
PY
chmod +x "$fixture/bin/python3"
export PREFIX="$PWD" VISION_CARD_OUT="$fixture/out"
expect() {
    local scenario=$1 expected=$2 launcher=$3 rc=0 line
    shift 3
    : > "$VISION_CARD_OUT/summary.txt"
    SCENARIO="$scenario" FNX_STAGE_SLOTS=2 FNX_GRAPH_SLOTS=4 PATH="$fixture/bin:$PATH" \
        "tools/vision-encoder-cards/$launcher" || rc=$?
    [[ $rc == "$expected" ]]
    for line in "$@"; do grep -Fx "$line" "$VISION_CARD_OUT/summary.txt"; done
}
expect slow 0 encoder-cards.sh 'VERDICT ROWS PASS' 'VERDICT MEMORY PASS' 'VERDICT SPEED FAIL' 'VERDICT SERVING PASS' \
    'SERVE vision.fused_attention off' 'SERVE vision.batch_crops on' 'SERVE vision.overlap_encode off' 'RUN ENCODER FINISHED'
expect untested 0 encoder-cards.sh 'VERDICT OVERLAP-exact NOT TESTED' 'VERDICT OVERLAP-fused NOT TESTED' \
    'SERVE vision.fused_attention on' 'SERVE vision.overlap_encode off'
expect fallback 0 encoder-cards.sh 'VERDICT SERVING FAIL' 'SERVE vision.fused_attention off' 'RUN ENCODER FINISHED'
expect incomplete 1 encoder-cards.sh 'RUN ENCODER INCOMPLETE'
expect slow 0 overlap-cards.sh 'SERVE vision.overlap_encode off' 'RUN OVERLAP FINISHED'
expect incomplete 1 overlap-cards.sh 'SERVE vision.overlap_encode off' 'RUN OVERLAP INCOMPLETE'
python3 tools/vision-encoder-cards/test_card_panel.py
