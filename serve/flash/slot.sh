#!/usr/bin/env bash
# slot.sh: the whole test in one hold of the shared lock, LIMIT seconds with everything: llama.cpp's arm; Maya's instead if the model does not fit llama.cpp,
# which it says within minutes, before it reads anything, or if llama.cpp crawls (speed.py; that case alone gets MORE seconds). Either only if SECOND seconds
# are left, what Maya needs to load and to measure.
# BASE: the folder with bench/, serve/ (hold.sh), flash.sh and a folder with bin/ for each engine.
# LLAMA_CARDS: hold.sh's CARDS for llama.cpp, a 32 GB card last: that one gets the draft block, the head and all layers whose experts stay in RAM.
# To stop it: TERM to this script or to hold.sh. Either ends the container, frees the cards and the lock, and starts nothing else.
set -uo pipefail
: "${BASE:=$HOME/sfnx-test/flash}" "${LOCK:=$HOME/sfnx-test/gpu-test.lock}" "${LIMIT:=2640}" "${MORE:=1800}" "${SECOND:=1700}"
cd "$BASE" || exit 1
export BASE LOCK PREFIX=/opt/flash MEM=${MEM:-190g} NEED_GIB=${NEED_GIB:-190} ANY_SETTING=1
say() { echo "$(date -u +%T) $*"; }
stopped='' pid=''
trap 'stopped=1; [[ -n $pid ]] && kill -TERM $pid 2> /dev/null' TERM INT HUP
exec 200>> "$LOCK"; flock -w "${WAIT:-60}" 200 || { say "the lock is not free"; exit 1; }   # hold.sh inherits it
left() { echo $((LIMIT - SECONDS + t0)); }
arm() {   # NAME CARDS [VAR=value ...]; it ends its own work a minute before the limit
    local n=$1 cards=$2 most; most=$(left); shift 2
    env ${cards:+CARDS="$cards"} serve/hold.sh "$n" "$BASE/$n" "$most" "$BASE/flash.sh" "ARM=$n" "UNTIL=$(($(date +%s) + most - 60))" "$@" & pid=$!
    [[ -n $stopped ]] && kill -TERM $pid
    wait $pid; rc=$?
    while kill -0 $pid 2> /dev/null; do wait $pid; rc=$?; done   # a signal ends the first wait; hold.sh needs some seconds more to clean up
    pid=''
    say "$n: hold.sh ended with $rc, $(left) s left"
}
t0=$SECONDS
[[ -n $stopped ]] || arm llama "${LLAMA_CARDS:-}" "SECOND=$SECOND" "MORE=$MORE"
run=$(ls -d runs/*-llama 2> /dev/null | tail -1) other=''
if [[ -z $stopped && -n $run ]] && (( rc && rc != 4 )) && ! grep -q "stopping:" "$run/hold.log"; then
    if grep -q "llama rc=7" "$run/summary.txt"; then other="it crawls" LIMIT=$((LIMIT + MORE))
    elif grep -qiE "failed to fit|out of memory|(failed|unable) to allocate" "$run/server.log"; then other="it does not fit"; fi
fi
if [[ -n $other ]]; then
    say "llama.cpp: $other; $(left) s are left for Maya, which needs $SECOND"
    (( $(left) >= SECOND )) && arm maya ""
fi
exit ${rc:-1}
