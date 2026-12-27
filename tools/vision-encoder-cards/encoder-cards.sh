#!/usr/bin/env bash
# One 780-second bench hold. Keep the service decisions even after a timeout.
set -eu
cd "${PREFIX:?run inside the bench hold}"
summary="${VISION_CARD_OUT:-/out}/summary.txt"
: > "$summary"
export PYTHONPATH="$PREFIX/python:/bench/site:$PREFIX" PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$PREFIX/lib/sm70:/usr/local/cuda/lib64"
if sha256sum --check --status <<'PAYLOAD'
9c3ef5144a7df3d23afd8ac0eeaf6cfb226f307167c68c5ad217c48e259fb406  tools/vision-encoder-cards/panel.py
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
for check in ROWS MEMORY-exact MEMORY-fused PAIR-exact PAIR-fused SPEED-fused SERVED-exact SERVED-fused CROPS-exact CROPS-fused; do
    if ! grep -q "^VERDICT $check " "$summary"; then
        verdict "VERDICT $check FAIL incomplete"
    fi
done
for check in MEMORY SPEED SERVING; do
    outcome=FAIL
    case "$check" in
        MEMORY) if passes MEMORY-exact MEMORY-fused; then outcome=PASS; fi ;;
        SPEED) if passes SPEED-fused; then outcome=PASS; fi ;;
        SERVING) if passes SERVED-exact SERVED-fused CROPS-exact CROPS-fused; then outcome=PASS; fi ;;
    esac
    verdict "VERDICT $check $outcome"
done

fused=off
batch=off
overlap=off
if passes ROWS MEMORY SPEED SERVING PAIR-fused; then fused=on; fi
if passes ROWS-exact MEMORY-exact PAIR-exact CROPS-exact SERVED-exact; then batch=on; fi
if passes ROWS-exact MEMORY-exact SERVED-exact; then overlap=on; fi
verdict "SERVE vision.fused_attention $fused"
verdict "SERVE vision.batch_crops $batch"
verdict "SERVE vision.overlap_encode $overlap"
[[ $fused == on && $batch == on && $overlap == on ]]
