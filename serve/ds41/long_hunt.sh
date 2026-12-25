#!/usr/bin/env bash
# What makes a tool's result dear behind a long conversation (long_place.sh found that it is)? Real tool results out of a real session, behind their message alone and behind all of it; the made-up conversations without their length,
# without their system prompt, without the markers of their turns; and one of them read in windows. long_hunt.py has the rules, written before there was a figure. One load of eight cards, nine minutes (limit 800 s).
source /out/lib.sh
bad=0; miss() { say "NOT AS IT SHOULD BE: $*"; bad=1; }
fast_engine; fast_load
export FNX_DS41_FETCH=1 FNX_DS41_NEXT_FIRST=1 FNX_DS41_DRAFT_FAST=2 FNX_DS41_DRAFT_AHEAD=1 FNX_DS41_DRAFT_CARDS=1 FNX_DS41_ADAPT_LEAD=5 FNX_PIPE_GROUPS=2
export FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1 FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1
export FNX_DS41_ASK_NARROW=1 FNX_DS41_ONE_FENCE=1 FNX_DS41_H_INSIDE=1 FNX_DS41_GRID_CARRY=1 FNX_DS41_QUERY_ONCE=1 FNX_DS41_SHORT_JOBS=1 FNX_DS41_TILE_BY_KEY=2048 FNX_DS41_BULK_UNPACK=1 FNX_DS41_BULK_SHARED=2048
export FNX_DS41_BULK_CPU_US=141,65,22.5,1024 FNX_DS41_BULK_QUICK=7 FNX_DS41_BULK_TIMING=1
export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=1179648
score() { echo "logits=/bench/longs/$1.bin,last:680,16,/out/${2:-$1}.lgr"; }
runs="@FNX_DS41_ADAPT=0 @FNX_DS41_ADAPT_RESET=1 @FNX_DS41_ANSWER_SUM=0 @FNX_DS41_BULK_COPY=1 @FNX_DS41_BULK_SUM32=0"
for k in 0 1 2; do runs+=" $(score hunt-real$k-msg) $(score hunt-real$k-whole)"; done
for w in sys-msg nosys plain; do for t in a e; do runs+=" $(score hunt-agent-$t-$w)"; done; done
# in windows: whatever belongs to a bulk read goes with it, and the three settings that go with those together or not at all; the short run behind it is there so that these settings are asked before the model is loaded
runs+=" @FNX_DS41_H_INSIDE=0 @FNX_DS41_GRID_CARRY=0 @FNX_DS41_QUERY_ONCE=0 @FNX_DS41_SHORT_JOBS=0 @FNX_DS41_TILE_BY_KEY=0 @FNX_DS41_BULK_UNPACK=0 @FNX_DS41_BULK_SHARED=0 @FNX_DS41_BULK_ROWS=0 $H/h_rust.bin"
runs+=" $(score place-agent-a-t16 hunt-agent-a-t16-windows) $(score agent-a hunt-agent-a-whole-windows)"
LAB_LIMIT=$((${HOLD:-780} - SECONDS - 15)) lab hunt ${N:-32} $runs; rc=$?
[[ $rc == 0 ]] || miss "the lab ended with $rc (124: out of time; what came is told all the same)"
python3 serve/ds41/long_hunt.py /out > /out/table.txt || miss "some reads are missing"
cat /out/table.txt >> /out/summary.txt
say "long_hunt: $([[ $bad == 0 ]] && echo "all as it should be: every read is there" || echo "NOT AS IT SHOULD BE")"
exit $bad
