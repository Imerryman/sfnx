# line_lab.sh once more, for the last time, with writers on fixed texts, as R15's card asks for them: reads beside three streams that write, for round two's cards R15, R05, R10 and R17.
# In its first run (1225-031131) the writers went on as they liked and fell into loops, so the same number of words was not the same work: phases of one setting lay up to 24.6% apart, and none of the four was told by it.
#
# The rule, written on 25 December 2026 before this run and before prices_lab.sh, which reads with R10's prices as well:
#   - The parts, sizes, prompts, their pace, the order and the settings are line_lab.sh's. Only the writers' words are given beforehand (given_lab.py).
#   - line_arms.py judges, unchanged: r15 ("on": with prompts of 1,100 to 2,000 tokens the same work at least 3% sooner, with the shorter ones not later than two phases of one setting lie apart, no writer silent for more than
#     0.6 s; "all" the same), r05 ("loads": the median one of 30 prompts at least 2% shorter, no new silence over 1.0 s), mixed ("mid" R10 and "list" R17: all of it at most 1% longer, no silence over 1.0 s).
#   - The figures of this run alone decide, whatever they are apart from their limits, and not together with the first run's. There is no third one.
#   - Nothing is judged (3) if the writers were unlike agents: more than 4.5 words a window, or more than 95% of their drafts right (lane_time.py --writers; agents 3.1 and 85%).
# ORDER= without "list" if R17 has gone out by then. One load, about 50 minutes. Exit code 0: R15 passed ("on") and R05 did, and neither R17 nor R10 does harm; 1: one of these did not; 3 or more: nothing to judge.
source /out/lib.sh || exit 9
fast_engine; fast_load
export FNX_DS41_DRAFT_FAST=2 FNX_DS41_FETCH=1 FNX_DS41_NEXT_FIRST=1 FNX_DS41_BULK_BESIDE=8 FNX_DS41_BULK_BESIDE_FROM=256 FNX_DS41_BULK_SHARED=2048 FNX_DS41_BULK_QUICK=7 FNX_DS41_POOL_POSITIONS=786432 FNX_DS41_BUSY=1
: "${SET:=FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1 FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1 FNX_DS41_DRAFT_AHEAD=1 \
FNX_DS41_ADAPT_LEAD=5 FNX_DS41_READ_LINE=2 FNX_DS41_BULK_UNPACK=1 FNX_DS41_DRAFT_CARDS=1 FNX_DS41_ASK_NARROW=1 FNX_DS41_ONE_FENCE=1 FNX_DS41_GRID_CARRY=1 FNX_DS41_QUERY_ONCE=1 FNX_DONE_EARLY=1 FNX_JOIN_AT_ONCE=500 \
FNX_DS41_H_INSIDE=1 FNX_DS41_TILE_BY_KEY=2048 FNX_DS41_SHORT_JOBS=1 FNX_DS41_BULK_CPU_US=141,65,22.5,1024}"
for x in $SET; do export "${x?}"; done
: "${ORDER:=off:wide,loads:wide,loads:wide,off:wide,off,on,all,list,mid,mid,list,all,on,off}"
say "with $(wc -w <<< "$SET") settings: $(tr "\n" " " <<< "$SET")"
[[ -z ${REHEARSAL:-} ]] || export EVERY=${QUICK:-0.2} TIMES=${TIMES:-2} CONTEXT=${CONTEXT:-0.02}
( cd /bench/turns/six && sha256sum -c --quiet SUMS && echo "a713da4c1e3b84c8f2bbc3fd863eb936d1263d66af2baf35c39707227c4d0d2b  SUMS" | sha256sum -c --quiet ) || { say "NOTHING TO JUDGE: /bench/turns/six is not what was rehearsed"; exit 3; }
export PYTHONPATH=/bench/site PYTHONDONTWRITEBYTECODE=1
timeout "${LIMIT:-3500}" python3 serve/ds41/given_lab.py serve/sfnx-ds41-8card.json "$ORDER" "on=FNX_DS41_READ_LINE_BESIDE_TO=1024+FNX_DS41_READ_LINE_STAND_MS=300" "all=FNX_DS41_READ_LINE_BESIDE_TO=256+FNX_DS41_READ_LINE_STAND_MS=300" \
    "list=FNX_DS41_BULK_ROW_LIST=1" "mid=FNX_DS41_BULK_CPU_US_MID=0:80:10:4096" "loads=FNX_DS41_BULK_SPLIT_LOADS=1" > /out/given_lab.log 2>&1; rc=$?
cat /out/given_lab.log >> /out/summary.txt
(( rc == 0 )) || { say "NOTHING TO JUDGE: given_lab.py rc=$rc: $(grep -i "error\|fail\|void" /out/engine.log | tail -2 | cut -c1-300)"; exit 3; }
python3 serve/ds41/lane_time.py --table /out/phases.jsonl off >> /out/summary.txt
python3 serve/ds41/lane_time.py --writers /out/engine.log >> /out/summary.txt || { say "NOTHING TO JUDGE: the writers were unlike agents"; exit 3; }
worst=0
python3 serve/ds41/line_arms.py /out/phases.jsonl all >> /out/summary.txt
for k in "loads r05" "list mixed" "mid mixed" "on r15"; do
    set -- $k
    [[ ,$ORDER, == *,$1,* || ,$ORDER, == *,$1:* ]] || continue
    python3 serve/ds41/line_arms.py /out/phases.jsonl "$1" "$2" > "/out/$1.out"; rc=$?
    cat "/out/$1.out" >> /out/summary.txt; (( rc > worst )) && worst=$rc
done
[[ -z ${REHEARSAL:-} ]] || (( worst > 1 )) || worst=0   # (the simulated engine's times say nothing: that there is a verdict is enough)
exit $worst
