#!/usr/bin/env bash
# Does what a long read leaves hang on where the experts are? Four texts of 64,000 to 75,000 tokens, each read from its first token in the same chunks, then what the 680 real words behind it cost, in eight arms. One load of eight
# cards, 25 minutes (limit 1560 s). long_reads.py has the table and the rule, which was written before there was a figure.
#   start: as it is served; again: the same once more, for two of the texts; one: the CPU's two parts added up before they come (FNX_DS41_ANSWER_SUM), other last bits and nothing else; cpu: every cold expert's rows on the CPU, rounded to 8 bits (FNX_DS41_BULK_COPY=0); cards: every cold expert copied to the cards, no row rounded (=2); sums32: the sums between the cards as
#   fp32; moved: other experts in VRAM, after a bout of writing; movedcards: the same experts, and every cold one copied: against `cards` the same way with other experts in VRAM.
# TEXTS: names in the folder /bench/longs there, without their .bin
source /out/lib.sh
bad=0; miss() { say "NOT AS IT SHOULD BE: $*"; bad=1; }
fast_engine; fast_load
export FNX_DS41_FETCH=1 FNX_DS41_NEXT_FIRST=1 FNX_DS41_DRAFT_FAST=2 FNX_DS41_DRAFT_AHEAD=1 FNX_DS41_DRAFT_CARDS=1 FNX_DS41_ADAPT_LEAD=5 FNX_PIPE_GROUPS=2
export FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1 FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1
export FNX_DS41_ASK_NARROW=1 FNX_DS41_ONE_FENCE=1 FNX_DS41_H_INSIDE=1 FNX_DS41_GRID_CARRY=1 FNX_DS41_QUERY_ONCE=1 FNX_DS41_SHORT_JOBS=1 FNX_DS41_TILE_BY_KEY=2048 FNX_DS41_BULK_UNPACK=1 FNX_DS41_BULK_SHARED=2048
export FNX_DS41_BULK_CPU_US=141,65,22.5,1024 FNX_DS41_BULK_QUICK=7 FNX_DS41_BULK_TIMING=1
export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=1179648
: "${TEXTS:=sources64 sources75 agent-a agent-e}"
four=$H/h_lru.bin,$H/h_review.bin,$H/h_rust.bin,$H/h_plan.bin
score() { local t; for t in $TEXTS; do echo "logits=/bench/longs/$t.bin,last:680,16,/out/long-$t-$1.lgr"; done; }
by_cost="@FNX_DS41_BULK_COPY=1 @FNX_DS41_BULK_SUM32=0"
runs="@FNX_DS41_ADAPT=0 @FNX_DS41_ADAPT_RESET=1 @FNX_DS41_ANSWER_SUM=0 $by_cost $(score start) @FNX_DS41_BULK_COPY=2 $(score cards)"
runs+=" @FNX_DS41_ADAPT=1 $four @FNX_DS41_ADAPT=0 @FNX_DS41_ADAPT_RESET=0 $(score movedcards) @FNX_DS41_BULK_COPY=1 $(score moved)"   # (what matters most first, should the time run out)
runs+=" @FNX_DS41_ADAPT_RESET=1 $by_cost @FNX_DS41_ANSWER_SUM=1 $(score one) @FNX_DS41_ANSWER_SUM=0 @FNX_DS41_BULK_SUM32=1 $(score sums32) @FNX_DS41_BULK_SUM32=0"
runs+=" $(score again | grep -E "${AGAIN:-sources64|agent-a}") @FNX_DS41_BULK_COPY=0 $(score cpu)"
LAB_LIMIT=$((${HOLD:-1540} - SECONDS - 15)) lab longs ${N:-600} $runs; rc=$?
[[ $rc == 0 ]] || miss "the lab ended with $rc (124: out of time; what came is judged all the same)"
python3 serve/ds41/long_reads.py /out $TEXTS > /out/table.txt; j=$?
cat /out/table.txt >> /out/summary.txt
[[ $j == 0 ]] || bad=$((j > bad ? j : bad))
say "long_reads: $(case $bad in 0) echo "all as it should be: rounding alone, or the price of rows rounded to 8 bits; the table says which";; 3) echo "A FAULT by the rule";; *) echo "NOT AS IT SHOULD BE";; esac)"
exit $bad
