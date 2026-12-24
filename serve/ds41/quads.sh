#!/usr/bin/env bash
# FNX_DS41_SUM_QUADS, four rounded values a word in the sums between the cards: how far its answers are from today's, whether that grows with the layers, and what it saves. One load, 15 minutes, eight cards; all of
# the window's settings on (and WITH), experts stay where they are.
#   Scores: the last 680 tokens of each text in /bench/quality (code, thinking, prose, an agent's conversation) and of a long one (LONG), in windows of 1, 2 .. 16 rows by turns. As today; rounded; and, for a measure,
#   the CPU's answer in one part (FNX_DS41_ANSWER_SUM), which only adds the same numbers in another order; last all together, that answer rounded as well (FNX_DS41_ANSWER_QUADS). score-TEXT-ARM.lgr, compared by
#   judge.py. The limit: a KL of 0.003 nats a place.
#   Hidden streams behind layers 10, 20, 30 and 40 of three texts, 240 tokens in windows of 6 rows: states-TEXT-ARM.bin.
#   Times: Rust, two writers in one group and in two, three writers: as today, the sums rounded, with the answer in one part, that rounded too; twice by turns; window.log.
# SCORES=0: only the times. It ends with 0 if all of it ran and today's scores have the same bits the second time.
source /out/lib.sh
fast_engine; fast_load; pre=FNX; pre+=_DS41_   # (hold.sh looks up every whole name that it finds in here)
export FNX_DS41_ADAPT=0 FNX_DS41_ADAPT_RESET=1 FNX_BDECODE_IDS=1 FNX_BDECODE_TIMES=1 FNX_DS41_PHASE_TIMING=1 FNX_DS41_BUSY=1 FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=${POSITIONS:-262144} FNX_DS41_WINDOW_FAST=2 FNX_DS41_RING=3
for k in ROUTER16 SMALL_CODE MERGE ENGRAM_SHARE SHARE SCORE_SHARE SUM_HALVES WITNESS_APART SHARED_PLANES LOADS_FIRST WEIGHTS_ONCE SHARE_ONE LEAN_ATTENTION; do export "$pre$k=1"; done
for x in ${WITH//,/ }; do export "${x?}"; done
texts="code think prose agent"; [[ -z ${TEXTS:-} ]] || texts=${TEXTS//,/ }
bad=0; miss() { say "NOT AS IT SHOULD BE: $*"; bad=1; }
scores() { local t; for t in $texts; do echo "logits=/bench/quality/$t.bin,last:680,0,/out/score-$t-$1.lgr"; done; [[ ${LONG:=/bench/long/l_64k.bin} == - ]] || echo "logits=$LONG,last:680,0,/out/score-long-$1.lgr"; }
states() { local t; for t in code think prose; do [[ " $texts " == *" $t "* ]] && echo "states=/bench/quality/$t.bin,last:240,6,/out/states-$t-$1.bin"; done; }
P="$H/h_lru.bin,$H/h_rust.bin" X="$H/h_rust.bin $H/h_lru.bin,$H/h_rust.bin @FNX_PIPE_GROUPS=2 $H/h_lru.bin,$H/h_rust.bin @FNX_PIPE_GROUPS=1 $P,$H/h_rust.bin"
runs="$H/h_rust.bin $P"   # (their Engram rows come from the disk the first time)
if [[ ${SCORES:-1} == 1 ]]; then
    runs+=" $(scores today) $(states today) @FNX_DS41_SUM_QUADS=1 $(scores rounded) $(states rounded) @FNX_DS41_SUM_QUADS= @FNX_DS41_ANSWER_SUM=1 $(scores order) $(states order)"
    runs+=" @FNX_DS41_SUM_QUADS=1 @FNX_DS41_ANSWER_QUADS=1 $(scores all) $(states all) @FNX_DS41_SUM_QUADS= @FNX_DS41_ANSWER_QUADS= @FNX_DS41_ANSWER_SUM="
    runs+=" logits=/bench/quality/code.bin,last:680,0,/out/score-code-again.lgr"
fi
for turn in 1 2; do runs+=" $X @FNX_DS41_SUM_QUADS=1 $X @FNX_DS41_ANSWER_SUM=1 $X @FNX_DS41_ANSWER_QUADS=1 $X @FNX_DS41_SUM_QUADS= @FNX_DS41_ANSWER_SUM= @FNX_DS41_ANSWER_QUADS="; done
LAB_LIMIT=$((${HOLD:-1000} - SECONDS - 30)) lab window 192 $runs || miss "the lab ended with an error, or out of time"
if [[ ${SCORES:-1} == 1 ]]; then
    cmp -s /out/score-code-today.lgr /out/score-code-again.lgr || miss "today's scores differ from themselves"
    for t in $texts long; do
        [[ $t == long && $LONG == - ]] && continue
        python3 serve/ds41/judge.py - /out/score-$t-{today,rounded,order,all}.lgr > /out/judge-$t.txt 2>&1 || miss "judge.py on $t"
        grep " vs " /out/judge-$t.txt | sed -e 's#/out/score-##g' -e 's#\.lgr##g' | cut -c1-200 >> /out/summary.txt
    done
fi
grep -E "^lanes_decode .* a window|^lanes_decode states" /out/window.log | cut -c1-210 >> /out/summary.txt
say "quads: $([[ $bad == 0 ]] && echo "all as it should be" || echo "NOT AS IT SHOULD BE")"
exit $bad
