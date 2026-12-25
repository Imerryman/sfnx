#!/usr/bin/env bash
# fixed_final.sh STEP... (on the host, cd ~/sfnx-test/ds41-bench): the loads of round two's final. What each of them has to be, whether it was that, and what follows from it: fixed_final.py, whose steps (freeze, lines, again, result, plan, score, more, status) can be called through this as well. Each load's attempt is in the journal before
# anything can end it, and its end behind it, whatever it was. The scored loads and the recordings go through fixed_run.sh as it was sealed.
#   answers common | NAME    check 1: the common load (60 minutes), or that of a contestant with a setting that only the load of the model reads (12); then what the check says so far
#   mixed NAME               check 2 (12 minutes), and what it says
#   record one | two         the parent writes a set's replies (27 minutes)
#   play SET WHO N           a scored load (25 minutes)
cd ~/sfnx-test/ds41-bench || exit; py() { python3 -B b19/fixed_final.py "$@"; }; step=${1:-}
hold() { local n=$1 b; b=$(py build) || exit 1; source b16/cards8.env; export CARDS BASE=$PWD/b19 MEM=${MEM:-244g}; flock -w 7200 "${LOCK:-$HOME/sfnx-test/gpu-test.lock}" serve/hold.sh "$n" "$b" "${@:2}"; }
run() {   # run WHAT COMMAND...
    local what=$1 rc; shift; py begin "$what" || exit 1; "$@"; rc=$?; py end "$what" "$rc" || exit 1; return "$rc"
}
case $step in
    answers) n=$(py name "answers:$2") || exit 1; run "answers:$2" hold "$n" "$([[ $2 == common ]] && echo 4700 || echo 1500)" b19/answers.sh "WHAT=$2"; py result answers;;
    mixed) n=$(py name "mixed:$2") || exit 1; run "mixed:$2" hold "$n" 1300 b19/answers_mixed.sh "NAME=$2"; py result "mixed:$2";;
    record) case $2 in one) set=final-one lengths=${LENGTHS:-short};; two) set=final-two lengths=${LENGTHS:-real};; *) exit 2;; esac; run "record:$2" bash serve/fixed_run.sh record "$2" "$set" "$lengths";;
    play) id=$(py number "$2" "$3" "$4") || exit 1; m=$(ls -d round2/final/freeze-* | sort -V | tail -1)/manifest.json; run "load:$id" bash serve/fixed_run.sh play "$m" "$2" "$3" "$4";;
    freeze | lines | again | result | plan | number | score | more | status) py "$@";;
    *) sed -n 2,8p "$0"; exit 2;;
esac
