#!/usr/bin/env bash
# One 780-second bench hold. Keep the service decisions even after a timeout.
set -eu
cd "${PREFIX:?run inside the bench hold}"
summary="${VISION_CARD_OUT:-/out}/summary.txt"
: > "$summary"
export PYTHONPATH="$PREFIX/python:/bench/site:$PREFIX" PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$PREFIX/lib/sm70:/usr/local/cuda/lib64"
unset FNX_STAGE_SLOTS FNX_GRAPH_SLOTS
if sha256sum --check --status <<'PAYLOAD'
80c1fef2b62500d572391766f27b138c7ba920bcf8b29c9abd15c9b59b2f1615  tools/vision-encoder-cards/panel.py
PAYLOAD
then
    timeout --kill-after=5s 755s bash -uc '
    panel=tools/vision-encoder-cards/panel.py
    python3 "$panel" oracle
    for arm in exact fused; do
        python3 "$panel" served "$arm"
    done
    ' || true
fi

passes() {
    local check
    for check in "$@"; do
        grep -qE "^VERDICT $check PASS( |$)" "$summary" || return 1
    done
}
verdict() {
    printf '%s\n' "$*" | tee -a "$summary"
}
for check in ROWS MEMORY-exact MEMORY-fused PAIR-exact PAIR-fused SPEED-fused SERVED-exact SERVED-fused CROPS-exact CROPS-fused FUSED-served; do
    if ! grep -q "^VERDICT $check " "$summary"; then
        verdict "VERDICT $check FAIL incomplete"
    fi
done
for arm in exact fused; do
    if ! grep -q "^VERDICT OVERLAP-$arm " "$summary"; then
        verdict "VERDICT OVERLAP-$arm NOT TESTED"
    fi
done
for check in MEMORY SPEED SERVING; do
    outcome=FAIL
    case "$check" in
        MEMORY) if passes MEMORY-exact MEMORY-fused; then outcome=PASS; fi ;;
        SPEED) if passes SPEED-fused; then outcome=PASS; fi ;;
        SERVING) if passes SERVED-exact SERVED-fused CROPS-exact CROPS-fused FUSED-served; then outcome=PASS; fi ;;
    esac
    verdict "VERDICT $check $outcome"
done

fused=off
batch=off
overlap=off
if passes ROWS MEMORY SPEED SERVING PAIR-fused; then fused=on; fi
if passes ROWS-exact MEMORY-exact PAIR-exact CROPS-exact SERVED-exact; then batch=on; fi
overlap_arm=exact
if [[ $fused == on ]]; then overlap_arm=fused; fi
if passes ROWS-exact MEMORY-exact SERVED-exact "OVERLAP-$overlap_arm"; then overlap=on; fi
verdict "SERVE vision.fused_attention $fused"
verdict "SERVE vision.batch_crops $batch"
verdict "SERVE vision.overlap_encode $overlap"
[[ $fused == on && $batch == on && $overlap == on ]]
