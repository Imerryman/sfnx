#!/usr/bin/env bash
# slot.sh: the whole test in one hold of the shared lock, one load: llama.cpp's arm, or Maya's if the model does not fit llama.cpp, which it says within
# minutes, before it reads anything. BASE: the folder with bench/, serve/ (hold.sh), flash.sh and a folder with bin/ for each engine.
# LLAMA_CARDS: hold.sh's CARDS for llama.cpp, a 32 GB card last: that one gets the draft block, the head and all layers whose experts stay in RAM.
set -uo pipefail
: "${BASE:=$HOME/sfnx-test/flash}" "${LOCK:=$HOME/sfnx-test/gpu-test.lock}" "${LIMIT:=2700}" "${EARLY:=600}"
cd "$BASE" || exit 1
export BASE LOCK PREFIX=/opt/flash MEM=${MEM:-190g} NEED_GIB=${NEED_GIB:-190} ANY_SETTING=1
if [[ ${1:-} != held ]]; then exec flock -w "${WAIT:-60}" "$LOCK" bash "$(realpath "$0")" held; fi
t0=$SECONDS
env ${LLAMA_CARDS:+CARDS="$LLAMA_CARDS"} serve/hold.sh llama "$BASE/llama" "$LIMIT" "$BASE/flash.sh" ARM=llama; rc=$?
run=$(ls -d runs/*-llama 2> /dev/null | tail -1)
echo "$(date -u +%T) llama: hold.sh ended with $rc after $((SECONDS - t0)) s, $run"
if (( rc && rc != 4 && SECONDS - t0 < EARLY )) && grep -qiE "failed to fit|out of memory|(failed|unable) to allocate" "$run/server.log"; then
    serve/hold.sh maya "$BASE/maya" "$LIMIT" "$BASE/flash.sh" ARM=maya; rc=$?
    echo "$(date -u +%T) maya: hold.sh ended with $rc"
fi
exit $rc
