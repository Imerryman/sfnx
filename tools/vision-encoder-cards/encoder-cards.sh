#!/usr/bin/env bash
# One 780-second bench hold. Keep the service decisions even after a timeout.
set -eu
cd "${PREFIX:?run inside the bench hold}"
summary="${VISION_CARD_OUT:-/out}/summary.txt"
: > "$summary"
export PYTHONPATH="$PREFIX/python:/bench/site:$PREFIX" PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$PREFIX/lib/sm70:/usr/local/cuda/lib64"
unset FNX_STAGE_SLOTS FNX_GRAPH_SLOTS
ulimit -c 0
rc=0
if sha256sum --check --status <<'PAYLOAD'
f20efe9738bc734903133918769e52a91e83f77cd308b124e4c13baa46a33bcc  tools/vision-encoder-cards/panel.py
PAYLOAD
then
    timeout --kill-after=5s 755s bash -uc '
    panel=tools/vision-encoder-cards/panel.py
    python3 "$panel" oracle || exit "$?"
    for arm in exact fused; do
        status=0
        python3 "$panel" served "$arm" || status=$?
        if [[ $status == 70 ]]; then exit "$status"; fi
    done
    ' || rc=$?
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
if [[ $rc == 70 ]]; then
    verdict 'RUN ENCODER INCOMPLETE'
    verdict 'SERVE vision.fused_attention off'
    verdict 'SERVE vision.batch_crops off'
    verdict 'SERVE vision.overlap_encode off'
    exit "$rc"
fi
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
