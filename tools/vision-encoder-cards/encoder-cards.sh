#!/usr/bin/env bash
# One 780-second bench hold. Keep the service decisions even after a timeout.
set -eu
cd "${PREFIX:?run inside the bench hold}"
summary="${VISION_CARD_OUT:-/out}/summary.txt"
: > "$summary"
export PYTHONPATH="$PREFIX/python:/bench/site:$PREFIX" PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$PREFIX/lib/sm70:/usr/local/cuda/lib64"
unset FNX_STAGE_SLOTS FNX_GRAPH_SLOTS
finished=no
if sha256sum --check --status <<'PAYLOAD'
1fbc02a895826248ed89e9cdebe7cdbc595206f93f8d34723e5f1d76ae68c1a7  tools/vision-encoder-cards/panel.py
PAYLOAD
then
    if timeout --kill-after=5s 755s bash -uc '
    panel=tools/vision-encoder-cards/panel.py
    status=0
    python3 "$panel" oracle || status=1
    for arm in exact fused; do
        python3 "$panel" served "$arm" || status=1
    done
    exit "$status"
    '; then finished=yes; fi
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
for check in ROWS ROWS-exact ROWS-fused MEMORY-exact MEMORY-fused PAIR-exact PAIR-fused SPEED-fused SERVED-exact SERVED-fused CROPS-exact CROPS-fused FUSED-served; do
    if ! grep -q "^VERDICT $check " "$summary"; then
        finished=no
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
if passes ROWS MEMORY SPEED SERVING PAIR-fused; then fused=on; fi
if passes ROWS-exact MEMORY-exact PAIR-exact CROPS-exact SERVED-exact; then batch=on; fi
verdict "SERVE vision.fused_attention $fused"
verdict "SERVE vision.batch_crops $batch"
verdict 'SERVE vision.overlap_encode off'
if [[ $finished == yes ]]; then
    verdict 'RUN ENCODER FINISHED'
else
    verdict 'RUN ENCODER INCOMPLETE'
    exit 1
fi
