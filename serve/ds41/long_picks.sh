#!/usr/bin/env bash
# Is it the indexer's choice that makes a long conversation dear? The same words when a query sees the 512 compressed rows that the indexer picks, and when it sees the last 512 (FNX_DS41_PICKS_RECENT). long_picks.py has the rule, written before
# there was a figure, and tells where the indexer picks. And the same question for what an agent writes itself (own0 .. own3). One load of eight cards, thirteen minutes (limit 1000 s).
source /out/lib.sh
bad=0; miss() { say "NOT AS IT SHOULD BE: $*"; bad=1; }
fast_engine; fast_load
export FNX_DS41_FETCH=1 FNX_DS41_NEXT_FIRST=1 FNX_DS41_DRAFT_FAST=2 FNX_DS41_DRAFT_AHEAD=1 FNX_DS41_DRAFT_CARDS=1 FNX_DS41_ADAPT_LEAD=5 FNX_PIPE_GROUPS=2
export FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1 FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1
export FNX_DS41_ASK_NARROW=1 FNX_DS41_ONE_FENCE=1 FNX_DS41_H_INSIDE=1 FNX_DS41_GRID_CARRY=1 FNX_DS41_QUERY_ONCE=1 FNX_DS41_SHORT_JOBS=1 FNX_DS41_TILE_BY_KEY=2048 FNX_DS41_BULK_UNPACK=1 FNX_DS41_BULK_SHARED=2048
export FNX_DS41_BULK_CPU_US=141,65,22.5,1024 FNX_DS41_BULK_QUICK=7 FNX_DS41_BULK_TIMING=1
export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=1179648
export FNX_LOGITS_PICKS=1
score() { echo "logits=/bench/longs/$1.bin,last:680,16,/out/picks-${3:-$1}-$2.lgr"; }
runs="@FNX_DS41_ADAPT=0 @FNX_DS41_ADAPT_RESET=1 @FNX_DS41_ANSWER_SUM=0 @FNX_DS41_BULK_COPY=1 @FNX_DS41_BULK_SUM32=0"
texts="place-agent-a-msg:agent-a-msg agent-a:agent-a agent-e:agent-e place-agent-a-t32:agent-a-t32 sources75:sources75"
# what an agent writes itself, behind the last 6,000 words and behind the whole session; then the texts of the hunt; then both once more with the last 512 (the wholes)
runs+=" @FNX_DS41_PICKS_RECENT=0"; for k in 0 1 2 3; do runs+=" $(score hunt-own$k-t6 indexer own$k-t6) $(score hunt-own$k-whole indexer own$k-whole)"; done
for t in $texts; do runs+=" $(score ${t%%:*} indexer ${t##*:})"; done
runs+=" @FNX_DS41_PICKS_RECENT=1"; for t in $texts; do runs+=" $(score ${t%%:*} recent ${t##*:})"; done
for k in 0 1 2 3; do runs+=" $(score hunt-own$k-whole recent own$k-whole)"; done
# last, agent-a read in windows and not in bulk: whatever belongs to a bulk read goes with it, and the three settings that go with those together or not at all; the short run in front has the real program ask these settings beforehand
runs+=" @FNX_DS41_PICKS_RECENT=0 @FNX_PIPE_GROUPS=1 @FNX_DS41_H_INSIDE=0 @FNX_DS41_GRID_CARRY=0 @FNX_DS41_QUERY_ONCE=0 @FNX_DS41_SHORT_JOBS=0 @FNX_DS41_TILE_BY_KEY=0 @FNX_DS41_BULK_UNPACK=0 @FNX_DS41_BULK_SHARED=0 @FNX_DS41_BULK_ROWS=0"
runs+=" $H/h_rust.bin $(score place-agent-a-t16 windows agent-a-t16) $(score agent-a windows agent-a)"
LAB_LIMIT=$((${HOLD:-980} - SECONDS - 15)) lab picks ${N:-32} $runs; rc=$?
[[ $rc == 0 ]] || miss "the lab ended with $rc (124: out of time; what came is told all the same)"
python3 serve/ds41/long_picks.py /out > /out/table.txt || miss "some reads are missing"
cat /out/table.txt >> /out/summary.txt
say "long_picks: $([[ $bad == 0 ]] && echo "all as it should be: every read is there" || echo "NOT AS IT SHOULD BE")"
exit $bad
