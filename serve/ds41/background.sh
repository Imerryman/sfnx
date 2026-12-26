#!/usr/bin/env bash
# background.sh QUEUE: the bench's runs, one after another, each only when nobody else wants the cards. QUEUE: a line a run, taken from the top as it is then:
#
#   NAME LIMIT_S WORK.sh [VAR=value ...]        (in the shell's quotes where a value has spaces; a leading # skips it; "stop" ends; an empty queue is looked at again every half minute)
#
# It never waits for the lock itself, it tries it: whoever does wait gets it first. WAIT=SECONDS on a line: that run stands in the line like the others. A run that finds somebody waiting stops between two cases (YIELD).
# WHEN='command': the line is dropped if that fails when its turn comes (nothing left to do). BUILD: the engine's tree; BASE: another folder of clients (bench/, runs/). SIDE=, YIELD=, MOUNT= and their like among the variables are for hold.sh; paths in full. What ran, and how it ended: QUEUE.done.
set -uo pipefail
: "${BASE:=$HOME/sfnx-test/ds41-bench}" "${LOCK:=$HOME/sfnx-test/gpu-test.lock}" "${BUILD:=$HOME/sfnx-test/ds41-opus/builds/b59}"
here=$(dirname "$(realpath "$0")") queue=$(realpath "$1"); export BASE LOCK
say() { echo "$(date -u +%F\ %T) $*" | tee -a "$queue.done"; }
while :; do
    line=$(grep -vE '^\s*(#|$)' "$queue" | head -1)
    [[ $line == stop ]] && { say stop; exit 0; }
    [[ -n $line ]] || { sleep 30; continue; }
    fields=(); eval "fields=($line)"; name=${fields[0]} limit=${fields[1]} work=${fields[2]}
    mine=(YIELD=1) theirs=() how=(-n) build=$BUILD when=true base=$BASE
    for v in "${fields[@]:3}"; do case $v in WAIT=*) how=(-w "${v#WAIT=}");; GO=*|SIDE=*|YIELD=*|MAX_TEMP=*|CARDS=*|MINUTES=*|WORKERS=*|POLY_*|PREFIX=*|MODELS=*|MOUNT=*|SHM=*|ANY_SETTING=*|MEM=*|NEED_GIB=*|RESTARTS=*) mine+=("$v");; WHEN=*) when=${v#WHEN=};; BASE=*) base=${v#BASE=}; mine+=("$v");; BUILD=*) build=${v#BUILD=};; *) theirs+=("$v");; esac; done
    free_gb=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
    (( free_gb >= 40 )) || { say "only $free_gb GB of disk: nothing runs"; sleep 300; continue; }
    drop() { local n; n=$(grep -nxF -- "$line" "$queue" | head -1 | cut -d: -f1); [[ -n $n ]] && sed -i "${n}d" "$queue"; }
    bash -c "$when" > /dev/null 2>&1 || { say "$name: nothing left to do"; drop; continue; }
    env "${mine[@]}" flock "${how[@]}" -E 75 "$LOCK" "$here/hold.sh" "$name" "$build" "$limit" "$here/$work" "${theirs[@]}" > "$queue.last" 2>&1; rc=$?
    if [[ $rc == 75 ]]; then sleep 4; continue; fi
    out=$(ls -td "$base/runs/"*"-$name" 2> /dev/null | head -1)
    say "$line -> rc=$rc $(basename "${out:-none}")$([[ -e $out/yield ]] && echo ' (gave way)')"
    drop   # done or not: it is not tried again by itself
done
