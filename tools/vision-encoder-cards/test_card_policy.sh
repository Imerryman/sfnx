#!/usr/bin/env bash
set -euo pipefail
[[ ${GITHUB_ACTIONS:-} == true ]]
fixture="$RUNNER_TEMP/encoder-policy"
install -d "$fixture/bin" "$fixture/out"
cat > "$fixture/bin/python3" <<'PY'
#!/usr/bin/env bash
if [[ "$2" == oracle ]]; then
    for arm in exact fused; do
        for check in ROWS PAIR MEMORY; do
            printf 'VERDICT %s-%s PASS\n' "$check" "$arm"
        done
    done
    printf '%s\n' 'VERDICT ROWS PASS' 'VERDICT SPEED-fused FAIL screenshot_median_ms=1250'
else
    printf 'VERDICT SERVED-%s PASS\nVERDICT CROPS-%s PASS\n' "$3" "$3"
fi >> "$VISION_CARD_OUT/summary.txt"
PY
chmod +x "$fixture/bin/python3"
export PREFIX="$PWD" VISION_CARD_OUT="$fixture/out"
if PATH="$fixture/bin:$PATH" tools/vision-encoder-cards/encoder-cards.sh; then
    echo 'slow fused attention unexpectedly passed'
    exit 1
fi
for line in 'VERDICT ROWS PASS' 'VERDICT MEMORY PASS' 'VERDICT SPEED FAIL' 'VERDICT SERVING PASS' \
    'SERVE vision.fused_attention off' 'SERVE vision.batch_crops on' 'SERVE vision.overlap_encode on'; do
    grep -Fx "$line" "$VISION_CARD_OUT/summary.txt"
done
