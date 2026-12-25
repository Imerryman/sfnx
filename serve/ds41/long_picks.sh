#!/usr/bin/env bash
# Is it the indexer's choice that makes a long conversation dear? The same words when a query sees the 512 compressed rows that the indexer picks, and when it sees the last 512 (FNX_DS41_PICKS_RECENT). long_picks.py has the rule, written before
# there was a figure, and tells where the indexer picks. One load of eight cards, seven minutes (limit 700 s).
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
for w in recent indexer; do
    runs+=" @FNX_DS41_PICKS_RECENT=$([[ $w == recent ]] && echo 1 || echo 0)"
    for t in place-agent-a-msg:agent-a-msg agent-a:agent-a agent-e:agent-e place-agent-a-t32:agent-a-t32 sources75:sources75; do runs+=" $(score ${t%%:*} $w ${t##*:})"; done
done
LAB_LIMIT=$((${HOLD:-680} - SECONDS - 15)) lab picks ${N:-32} $runs; rc=$?
[[ $rc == 0 ]] || miss "the lab ended with $rc (124: out of time; what came is told all the same)"
python3 serve/ds41/long_picks.py /out > /out/table.txt || miss "some reads are missing"
cat /out/table.txt >> /out/summary.txt
say "long_picks: $([[ $bad == 0 ]] && echo "all as it should be: every read is there" || echo "NOT AS IT SHOULD BE")"
exit $bad
