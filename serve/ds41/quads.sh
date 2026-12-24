#!/usr/bin/env bash
# Settings whose answers are not today's to the last bit, judged by the scores of five texts: FNX_DS41_ANSWER_SUM (the CPU's answer in one part: the same numbers added in another order) and the
# rounded sums (FNX_DS41_SUM_QUADS, FNX_DS41_ANSWER_QUADS), by the rule in quality.py; then whether the rounded ones' distance grows with the layers, and what they save. One load, 18 minutes, eight cards; all of the window's settings on (and WITH).
#   Scores: the last 680 tokens of each text in /bench/quality (code, thinking, prose, an agent's conversation) and of a long one (LONG), in windows of 1, 2 .. 16 rows by turns, score-TEXT-ARM.lgr:
#     today (the experts where the load put them) | order (ANSWER_SUM) | moved1, moved2: as today, with the experts where one and two bouts of writing have moved them | rounded | all (rounded, ANSWER_SUM, that
#     answer rounded, too). moved1 and moved2 are the rule's controls. (An Engine that only scores does not say how many experts have moved: quality.py takes it from those that write.)
#   Hidden streams behind layers 10, 20, 30 and 40 of three texts, 240 tokens in windows of 6 rows: states-TEXT-ARM.bin.
#   Times, as many as there is time for: Rust, two writers in one group and in two, three writers: as today, the sums rounded, with the answer in one part, that rounded too; twice by turns; window.log.
# What ANSWER_SUM is judged by runs first, the rounded sums behind it, the hidden streams between two turns of the times. SCORES=0: only the times.
# Exit code: 0 ANSWER_SUM passed and all of the rest ran | 1 it did not pass, or today's scores had other bits the second time (after experts moved and went back) | 2 it cannot be judged | 9 it passed, and
# something behind it ended with an error or is not there.
source /out/lib.sh
fast_engine; fast_load; pre=FNX; pre+=_DS41_   # (hold.sh looks up every whole name that it finds in here)
export FNX_DS41_ADAPT=1 FNX_DS41_ADAPT_RESET=1 FNX_BDECODE_IDS=1 FNX_BDECODE_TIMES=1 FNX_DS41_PHASE_TIMING=1 FNX_DS41_CPU_TRACE_CALLS=4096 FNX_DS41_BUSY=1 FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=${POSITIONS:-262144} FNX_DS41_WINDOW_FAST=2 FNX_DS41_RING=3
for k in ROUTER16 SMALL_CODE MERGE ENGRAM_SHARE SHARE SCORE_SHARE SUM_HALVES WITNESS_APART SHARED_PLANES LOADS_FIRST WEIGHTS_ONCE SHARE_ONE LEAN_ATTENTION; do export "$pre$k=1"; done
for x in ${WITH//,/ }; do export "${x?}"; done
texts="code think prose agent"; [[ -z ${TEXTS:-} ]] || texts=${TEXTS//,/ }
bad=0 rest=0; miss() { say "NOT AS IT SHOULD BE: $1"; bad=${2:-1}; }; lack() { say "NOT THERE: $*"; rest=9; }
scores() { local t; for t in $texts; do echo "logits=/bench/quality/$t.bin,last:680,0,/out/score-$t-$1.lgr"; done; [[ ${LONG:=/bench/long/l_64k.bin} == - ]] || echo "logits=$LONG,last:680,0,/out/score-long-$1.lgr"; }
states() { local t; for t in code think prose; do [[ " $texts " == *" $t "* ]] && echo "states=/bench/quality/$t.bin,last:240,6,/out/states-$t-$1.bin"; done; }
P="$H/h_lru.bin,$H/h_rust.bin" X="$H/h_rust.bin $H/h_lru.bin,$H/h_rust.bin @FNX_PIPE_GROUPS=2 $H/h_lru.bin,$H/h_rust.bin @FNX_PIPE_GROUPS=1 $P,$H/h_rust.bin"
runs="@FNX_DS41_ADAPT=0 $H/h_rust.bin $P"   # (their Engram rows come from the disk the first time)
if [[ ${SCORES:-1} == 1 ]]; then
    runs+=" $(scores today) @FNX_DS41_ANSWER_SUM=1 $(scores order) @FNX_DS41_ANSWER_SUM="
    runs+=" @FNX_DS41_ADAPT_RESET=0 @FNX_DS41_ADAPT=1 $P,$H/h_rust.bin $H/h_story.bin $P @FNX_DS41_ADAPT=0 $(scores moved1)"   # (ADAPT_RESET=0: the next Engine finds the experts where the one before left them)
    runs+=" @FNX_DS41_ADAPT=1 $H/h_long_py.bin $H/h_review.bin,$H/h_js.bin $P,$H/h_story.bin @FNX_DS41_ADAPT=0 $(scores moved2) @FNX_DS41_ADAPT_RESET=1"
    runs+=" logits=/bench/quality/code.bin,last:680,0,/out/score-code-again.lgr"
    runs+=" @FNX_DS41_SUM_QUADS=1 $(scores rounded) @FNX_DS41_ANSWER_SUM=1 @FNX_DS41_ANSWER_QUADS=1 $(scores all) @FNX_DS41_SUM_QUADS= @FNX_DS41_ANSWER_SUM= @FNX_DS41_ANSWER_QUADS="
fi
times() { runs+=" $X @FNX_DS41_SUM_QUADS=1 $X @FNX_DS41_ANSWER_SUM=1 $X @FNX_DS41_ANSWER_QUADS=1 $X @FNX_DS41_SUM_QUADS= @FNX_DS41_ANSWER_SUM= @FNX_DS41_ANSWER_QUADS="; }
times
if [[ ${SCORES:-1} == 1 ]]; then
    runs+=" $(states today) @FNX_DS41_SUM_QUADS=1 $(states rounded) @FNX_DS41_ANSWER_SUM=1 @FNX_DS41_ANSWER_QUADS=1 $(states all) @FNX_DS41_SUM_QUADS= @FNX_DS41_ANSWER_QUADS= $(states order) @FNX_DS41_ANSWER_SUM="
fi
times
LAB_LIMIT=$((${HOLD:-1000} - SECONDS - 60)) lab window 192 $runs; rc=$?   # (a minute for the judges)
[[ $rc == 0 || $rc == 124 ]] || lack "the lab ended with an error, exit code $rc: $(tail -1 /out/window.err | cut -c1-220)"   # (124: out of time; what no longer fitted in is said below)
if [[ ${SCORES:-1} == 1 ]]; then
    cmp -s /out/score-code-today.lgr /out/score-code-again.lgr || miss "today's scores differ from themselves"
    python3 serve/ds41/quality.py /out > /out/quality.txt 2>&1; rc=$?; cut -c1-260 /out/quality.txt >> /out/summary.txt
    [[ $rc == 0 ]] || miss "ANSWER_SUM $([[ $rc == 1 ]] && echo "has not passed" || echo "cannot be judged") (quality.txt)" $rc
    for t in $texts long; do
        [[ $t == long && $LONG == - ]] && continue
        python3 serve/ds41/judge.py - /out/score-$t-{today,order,rounded,all}.lgr > /out/judge-$t.txt 2>&1 || lack "judge.py on $t"
        grep " vs " /out/judge-$t.txt | sed -e 's#/out/score-##g' -e 's#\.lgr##g' | cut -c1-200 >> /out/summary.txt
    done
fi
for f in $(tr ' ' '\n' <<< "$runs" | grep -E "^(states|logits)=" | sed 's/.*,//'); do [[ -s $f ]] || lack "${f##*/}"; done
say "$(grep -c " overall " /out/window.log) of $(tr ' ' '\n' <<< "$runs" | grep -cE "^/.*\.bin$") runs that write are through"
grep -E "^lanes_decode .* a window|^lanes_decode states" /out/window.log | cut -c1-210 >> /out/summary.txt
if [[ $bad != 0 ]]; then say "quads: NOT AS IT SHOULD BE"; elif [[ $rest != 0 ]]; then say "quads: ANSWER_SUM passed, NOT ALL OF THE REST RAN"; else say "quads: all as it should be"; fi
exit $((bad ? bad : rest))
