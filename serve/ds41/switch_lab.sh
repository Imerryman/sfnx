#!/usr/bin/env bash
# What the second stage gets behind a window, and three pieces of a window, one switch at a time against the engine as it is served, on one load of eight cards. 22 minutes (limit 1700 s). Two groups of streams, times from
# window to window (arm_times.py); every arm stands between two runs with all of these switches off, and what those are apart says what a difference is worth.
#   still: experts held where a warm-up has put them, temperature 0, as many drafts as are on offer: the same windows and the same tokens in every arm, or the lab ends with 1. Four streams and six
#          FNX_DS41_NEXT_BEHIND, _ANSWER_SHARE, _DOWN_REGS (SMALL names them), and all of them together;
#   drawn: the same at a temperature of 1 with fixed seeds, for FNX_DS41_TOP_BEHIND: the same tokens too;
#   moving: as served, experts that move and the planner, a temperature of 1, words given beforehand by the first run (FNX_BDECODE_GIVEN): FNX_DS41_TOP_BEHIND, and with _NEXT_BEHIND;
#   everything: last, as `moving` with all of these switches and FNX_DS41_CARD_DRAFT=2: whether they live together, and what they bring together;
#   counted: one run each with FNX_DS41_WARM_COUNT=1: how long the CPU pool has nothing to read ahead though the other stage's guess was given up unfinished.
# WARM_BOTH among SMALL and in `moving` (FNX_DS41_WARM_BOTH): beside its times stand the cards' waits for the CPU and the bytes that the pool has read ahead (pool, for arm_times.py).
# First, without a model, ds41_answer_ring_test on both stages: the times of the CPU's answer in the ring's sum.
source /out/lib.sh
bad=0; miss() { say "NOT AS IT SHOULD BE: $*"; bad=1; }
: "${SMALL:=NEXT_BEHIND ANSWER_SHARE DOWN_REGS WARM_BOTH}" "${N:=384}"
IFS=, read -ra C <<< "$CUDA_VISIBLE_DEVICES"
for s in 0 4; do CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${C[*]:$s:4}") timeout 100 bin/ds41_answer_ring_test > /out/answer$s.log 2>&1 & done; wait
for s in 0 4; do grep -q "ds41_answer_ring_test: PASS" /out/answer$s.log || miss "the answer in the ring, cards from $s on: $(tail -1 /out/answer$s.log | cut -c1-150)"; grep -hE "  T=|us, median" /out/answer$s.log | sed "s/^/cards from $s on /" | cut -c1-160 >> /out/summary.txt; done
fast_engine; fast_load
export FNX_DS41_FETCH=1 FNX_DS41_NEXT_FIRST=1 FNX_DS41_DRAFT_FAST=2 FNX_DS41_DRAFT_AHEAD=1 FNX_DS41_DRAFT_CARDS=1 FNX_DS41_BUSY=1 FNX_PIPE_GROUPS=2 FNX_DS41_ADAPT_LEAD=5
export FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1 FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1
export FNX_DS41_ASK_NARROW=1 FNX_DS41_ONE_FENCE=1 FNX_DS41_H_INSIDE=1 FNX_DS41_GRID_CARRY=1 FNX_DS41_QUERY_ONCE=1 FNX_DS41_SHORT_JOBS=1 FNX_DS41_TILE_BY_KEY=2048 FNX_DS41_BULK_UNPACK=1 FNX_DS41_BULK_SHARED=2048
export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=1179648 FNX_BDECODE_IDS=1 FNX_BDECODE_TIMES=2 FNX_BDECODE_PRESENT=0
four=$H/h_lru.bin,$H/h_review.bin,$H/h_rust.bin,$H/h_plan.bin six=$four,$H/h_sql.bin,$H/h_maths.bin
pre=@FNX; pre+=_DS41_   # (hold.sh looks up every whole name it finds in here)
all="NEXT_BEHIND TOP_BEHIND ANSWER_SHARE DOWN_REGS WARM_BOTH CARD_DRAFT"
arm() { local k v; for k in $all; do v=0; [[ " $* " == *" $k "* ]] && v=1; [[ $v == 1 && $k == CARD_DRAFT ]] && v=2; echo "$pre$k=$v"; done; }
turn() { local set=$1 k; shift; echo "$(arm) $set"; for k; do echo "$(arm ${k//+/ }) $set $set $(arm) $set"; done; }   # off, then each arm twice with an off run behind it
together=${SMALL// /+}
runs="$(arm) @FNX_DS41_ADAPT=1 @FNX_DS41_ADAPT_RESET=1 $four @FNX_DS41_ADAPT_RESET=0 $six"
runs+=" @FNX_DS41_ADAPT=0 @FNX_BATCH_FIXED=5 $(turn $four $SMALL $together) $(turn $six ${SMALL#NEXT_BEHIND } $together)"
runs+=" @FNX_BDECODE_TEMP=1 $(turn $four TOP_BEHIND) @FNX_BATCH_FIXED="
moving="@FNX_DS41_ADAPT=1 @FNX_DS41_ADAPT_RESET=1"
runs+=" $moving $(arm) $four $six @FNX_BDECODE_GIVEN=1 $(turn $four TOP_BEHIND NEXT_BEHIND+TOP_BEHIND WARM_BOTH) $(turn $six TOP_BEHIND+NEXT_BEHIND WARM_BOTH)"
runs+=" $(arm) @FNX_DS41_WARM_COUNT=1 $four $six @FNX_DS41_WARM_COUNT="
: "${EVERY:=${all// /+}}"; [[ $EVERY == none ]] || runs+=" $(turn $four $EVERY) $(turn $six $EVERY)"
LAB_LIMIT=$((${HOLD:-1680} - SECONDS - 15)) lab switches $N $runs; rc=$?
[[ $rc == 0 ]] || miss "the lab ended with $rc (124: out of time)"
python3 serve/ds41/arm_times.py /out/switches.log $(for k in $all; do printf 'FNX_DS41_%s,' $k; done | sed 's/,$//') pool > /out/table.txt || miss "the arms: what of them stands in the table"
cat /out/table.txt >> /out/summary.txt
grep -h "ds41_warm_count_v1" /out/switches.log /out/switches.err >> /out/summary.txt || [[ -n ${REHEARSAL:-} ]] || miss "no count of the pool's guesses"
grep -h "^lanes_decode busy" /out/switches.log > /out/busy.txt
say "switches: $([[ $bad == 0 ]] && echo "all as it should be" || echo "NOT AS IT SHOULD BE")"
exit $bad
