#!/usr/bin/env bash
# slot.sh: the whole test in one hold of the shared lock, one load: llama.cpp's arm, or Maya's if the model does not fit llama.cpp, which it says within
# minutes, before it reads anything. BASE: the folder with bench/, serve/ (hold.sh), flash.sh and a folder with bin/ for each engine.
# LLAMA_CARDS: hold.sh's CARDS for llama.cpp, a 32 GB card last: that one gets the draft block, the head and all layers whose experts stay in RAM.
# To stop it: TERM to this script or to hold.sh. Either ends the container, frees the cards and the lock, and starts nothing else.
set -uo pipefail
: "${BASE:=$HOME/sfnx-test/flash}" "${LOCK:=$HOME/sfnx-test/gpu-test.lock}" "${LIMIT:=2700}" "${EARLY:=600}"
cd "$BASE" || exit 1
export BASE LOCK PREFIX=/opt/flash MEM=${MEM:-190g} NEED_GIB=${NEED_GIB:-190} ANY_SETTING=1
say() { echo "$(date -u +%T) $*"; }
stopped='' pid=''
trap 'stopped=1; [[ -n $pid ]] && kill -TERM $pid 2> /dev/null' TERM INT HUP
exec 200>> "$LOCK"; flock -w "${WAIT:-60}" 200 || { say "the lock is not free"; exit 1; }   # hold.sh inherits it
arm() {   # NAME CARDS
    env ${2:+CARDS="$2"} serve/hold.sh "$1" "$BASE/$1" "$LIMIT" "$BASE/flash.sh" "ARM=$1" & pid=$!
    [[ -n $stopped ]] && kill -TERM $pid
    wait $pid; rc=$?
    while kill -0 $pid 2> /dev/null; do wait $pid; rc=$?; done   # a signal ends the first wait; hold.sh needs some seconds more to clean up
    pid=''
    say "$1: hold.sh ended with $rc after $((SECONDS - t0)) s"
}
t0=$SECONDS
[[ -n $stopped ]] || arm llama "${LLAMA_CARDS:-}"
run=$(ls -d runs/*-llama 2> /dev/null | tail -1)
if [[ -z $stopped && -n $run ]] && (( rc && rc != 4 && SECONDS - t0 < EARLY )) && ! grep -q "stopping:" "$run/hold.log" &&
   grep -qiE "failed to fit|out of memory|(failed|unable) to allocate" "$run/server.log"; then
    arm maya ""
fi
exit ${rc:-1}
