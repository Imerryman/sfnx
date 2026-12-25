#!/usr/bin/env bash
# fixed_final.sh STEP... (on the host, cd ~/sfnx-test/ds41-bench): the loads of round two's final. What each of them has to be, whether it was that, and what follows from it: fixed_final.py, whose steps (freeze, lines, again, result, plan, score, more, order, entry, status) can be called through this as well. Each load's attempt is in the journal before
# anything can end it, and its end behind it, whatever it was. The scored loads and the recordings go through fixed_run.sh as it was sealed.
#   answers common | NAME    check 1: the common load (60 minutes), or that of a contestant with a setting that only the load of the model reads (12); then what the check says so far
#   mixed NAME               check 2 (12 minutes), and what it says
#   record one | two         the parent writes a set's replies (27 minutes)
#   play SET WHO N           a scored load (25 minutes)
cd ~/sfnx-test/ds41-bench || exit; unset MEM POOL LIMIT MOUNT ADD CLIENT SET CFG FROM PHASES AS BASE SIDE YIELD SHM DATA_GIB ANY_SETTING CARDS CLIENT_CPUS   # (nothing of the caller's gets into a load)
py() { python3 -B b19/fixed_final.py "$@"; }; step=${1:-}
hold() { local n=$1 b; b=$(py build) || exit 1; source b16/cards8.env; export CARDS BASE=$PWD/b19 MEM=244g; flock -w 7200 "${LOCK:-$HOME/sfnx-test/gpu-test.lock}" serve/hold.sh "$n" "$b" "${@:2}"; }
run() {   # run WHAT COMMAND...
    local what=$1 rc log w=; shift; log=$(mktemp); CLIENT_CPUS=$(py cpus) || exit 1; export CLIENT_CPUS; py begin "$what" || exit 1
    [[ $what == load:* || $what == record:* ]] && { client > "$log.cpus" & w=$!; }
    "$@" 2>&1 | tee "$log"; rc=${PIPESTATUS[0]}; [[ -n $w ]] && { kill "$w"; wait "$w"; } 2> /dev/null
    py end "$what" "$rc" "$log" "$(cat "$log.cpus" 2> /dev/null)" || exit 1; rm -f "$log" "$log.cpus"; return "$rc"
}
client() { local c; until c=$(docker ps --format '{{.Names}}' | grep -E '^ds41-hold-[0-9]+-client$') && [[ -n $c ]]; do sleep 1; done; docker inspect -f '{{.HostConfig.CpusetCpus}}' "$c"; }   # which CPUs the referee's client really has, by docker's own word
case $step in
    answers) n=$(py name "answers:$2") || exit 1; run "answers:$2" hold "$n" "$([[ $2 == common ]] && echo 4700 || echo 1500)" b19/answers.sh "WHAT=$2"; py result answers;;
    mixed) n=$(py name "mixed:$2") || exit 1; run "mixed:$2" hold "$n" 1300 b19/answers_mixed.sh "NAME=$2"; py result "mixed:$2";;
    record) how=$(py recording "$2") || exit 1; run "record:$2" bash serve/fixed_run.sh record "$2" ${how};;   # (two words: its folder, its lengths)
    play) id=$(py number "$2" "$3" "$4") || exit 1; m=$(ls -d round2/final/freeze-* | sort -V | tail -1)/manifest.json; run "load:$id" bash serve/fixed_run.sh play "$m" "$2" "$3" "$4";;
    freeze | lines | again | result | plan | number | score | more | order | entry | status) py "$@";;
    *) sed -n 2,8p "$0"; exit 2;;
esac
