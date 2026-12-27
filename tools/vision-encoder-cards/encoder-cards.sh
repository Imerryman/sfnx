#!/usr/bin/env bash
# Run within a single 600-second bench hold.
set -eu
cd "${PREFIX:?run inside the bench hold}"
: > /out/summary.txt
export PYTHONPATH="$PREFIX/python:/bench/site:$PREFIX" PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$PREFIX/lib/sm70:/usr/local/cuda/lib64"
status=0
timeout --kill-after=5s 580s bash -euc '
    panel=tools/vision-encoder-cards/panel.py
    python3 "$panel" oracle
    export SERVE_LIMIT=160
    for arm in exact fused; do
        python3 "$panel" config "$arm"
        CONFIG="/out/$arm.json" python3 /bench/served_steps.py "$arm" "130:python3 $panel served $arm"
        grep -qx "VERDICT SERVED-$arm PASS" /out/summary.txt
    done
' || status=$?
if (( status )); then
    printf '%s\n' 'VERDICT ENCODER FAIL' | tee -a /out/summary.txt
else
    printf '%s\n' 'VERDICT ENCODER PASS' | tee -a /out/summary.txt
fi
exit "$status"
