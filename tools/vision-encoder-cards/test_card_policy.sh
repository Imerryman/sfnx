#!/usr/bin/env bash
set -euo pipefail
[[ ${GITHUB_ACTIONS:-} == true ]]
fixture="$RUNNER_TEMP/encoder-policy"
install -d "$fixture/bin" "$fixture/out"
cat > "$fixture/bin/python3" <<'PY'
#!/usr/bin/env bash
[[ ! ${FNX_STAGE_SLOTS+x} && ! ${FNX_GRAPH_SLOTS+x} ]] || exit 8
if [[ "$2" == oracle ]]; then
    if [[ $SCENARIO == sigill ]]; then
        printf '%s\n' 'FAIL worker did not start: SIGILL'
        exit 70
    fi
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
    if [[ $SCENARIO == served-sigill && $3 == exact ]]; then
        printf '%s\n' 'FAIL worker did not start: SIGILL'
        exit 70
    fi
    printf 'VERDICT SERVED-%s PASS\nVERDICT CROPS-%s PASS\n' "$3" "$3"
    if [[ $SCENARIO != untested ]]; then
        printf 'VERDICT OVERLAP-%s PASS\n' "$3"
    fi
    if [[ $3 == fused ]]; then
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
    local scenario=$1 line
    shift
    if SCENARIO="$scenario" FNX_STAGE_SLOTS=2 FNX_GRAPH_SLOTS=4 PATH="$fixture/bin:$PATH" tools/vision-encoder-cards/encoder-cards.sh; then
        echo "$scenario unexpectedly passed every switch"
        exit 1
    fi
    for line in "$@"; do grep -Fx "$line" "$VISION_CARD_OUT/summary.txt"; done
}
expect slow 'VERDICT ROWS PASS' 'VERDICT MEMORY PASS' 'VERDICT SPEED FAIL' 'VERDICT SERVING PASS' \
    'SERVE vision.fused_attention off' 'SERVE vision.batch_crops on' 'SERVE vision.overlap_encode on'
expect untested 'VERDICT OVERLAP-exact NOT TESTED' 'VERDICT OVERLAP-fused NOT TESTED' \
    'SERVE vision.fused_attention on' 'SERVE vision.overlap_encode off'
expect fallback 'VERDICT SERVING FAIL' 'SERVE vision.fused_attention off'
for scenario in sigill served-sigill; do
    rc=0
    SCENARIO="$scenario" PATH="$fixture/bin:$PATH" tools/vision-encoder-cards/encoder-cards.sh || rc=$?
    [[ $rc == 70 ]]
    grep -Fx 'FAIL worker did not start: SIGILL' "$VISION_CARD_OUT/summary.txt"
    grep -Fx 'RUN ENCODER INCOMPLETE' "$VISION_CARD_OUT/summary.txt"
    if grep -q '^VERDICT SERVED-fused' "$VISION_CARD_OUT/summary.txt"; then
        echo 'the fused service was started after an encoder startup failure'
        exit 1
    fi
done
python3 tools/vision-encoder-cards/test_card_panel.py
