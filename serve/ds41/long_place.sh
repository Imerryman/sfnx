#!/usr/bin/env bash
# Is it the length? 680 real words that cost much behind 74,320 words of an agent's conversation, behind less of it (long_place.py makes the texts and has the rule, which was written before there was a figure). One load of eight
# cards, eight minutes (limit 720 s). As the arm `start` of long_reads.sh: the starting placement, cold experts by cost, bulk reads as they are served; the last two are read in windows of 32 rows, with no bulk read.
source /out/lib.sh
bad=0; miss() { say "NOT AS IT SHOULD BE: $*"; bad=1; }
fast_engine; fast_load
export FNX_DS41_FETCH=1 FNX_DS41_NEXT_FIRST=1 FNX_DS41_DRAFT_FAST=2 FNX_DS41_DRAFT_AHEAD=1 FNX_DS41_DRAFT_CARDS=1 FNX_DS41_ADAPT_LEAD=5 FNX_PIPE_GROUPS=2
export FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1 FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1
export FNX_DS41_ASK_NARROW=1 FNX_DS41_ONE_FENCE=1 FNX_DS41_H_INSIDE=1 FNX_DS41_GRID_CARRY=1 FNX_DS41_QUERY_ONCE=1 FNX_DS41_SHORT_JOBS=1 FNX_DS41_TILE_BY_KEY=2048 FNX_DS41_BULK_UNPACK=1 FNX_DS41_BULK_SHARED=2048
export FNX_DS41_BULK_CPU_US=141,65,22.5,1024 FNX_DS41_BULK_QUICK=7 FNX_DS41_BULK_TIMING=1
export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=1179648
score() { local t=$1 as=${2:-$1}; echo "logits=/bench/longs/$t.bin,last:680,16,/out/${as#/}.lgr"; }
runs="@FNX_DS41_ADAPT=0 @FNX_DS41_ADAPT_RESET=1 @FNX_DS41_ANSWER_SUM=0 @FNX_DS41_BULK_COPY=1 @FNX_DS41_BULK_SUM32=0"
for t in agent-a-msg agent-e-msg sources64-t6 sources75-t6 agent-a-t16 agent-e-t16 agent-a-t32 agent-e-t32; do runs+=" $(score place-$t)"; done
runs+=" @FNX_DS41_BULK_ROWS=0 $(score place-agent-a-t16 place-agent-a-t16-windows) $(score agent-a place-agent-a-whole-windows)"
LAB_LIMIT=$((${HOLD:-700} - SECONDS - 15)) lab place ${N:-600} $runs; rc=$?
[[ $rc == 0 ]] || miss "the lab ended with $rc (124: out of time; what came is judged all the same)"
python3 serve/ds41/long_place.py judge /out > /out/table.txt; j=$?
[[ $j == 3 && -n ${REHEARSAL:-} ]] && j=0   # (the stand-in's figures mean nothing)
cat /out/table.txt >> /out/summary.txt
[[ $j == 0 ]] || bad=$((j > bad ? j : bad))
say "long_place: $(case $bad in 0) echo "all as it should be: the text or the model, no fault of long reads";; 3) echo "THE LENGTH OR THE BULK READ HARMS, by the rule";; *) echo "NOT AS IT SHOULD BE";; esac)"
exit $bad
