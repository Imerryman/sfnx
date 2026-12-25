# Round two's cards about reads beside streams that write: three write and a prompt is read every three seconds, the same words and the same prompts in every phase, the settings changed between the phases of one load
# (line_lab.py). line_arms.py has the limits, written down before the first run.
#   off    the round's parent
#   on     R15: in line, reads from 1,024 tokens on take turns with whoever writes (FNX_DS41_READ_LINE_BESIDE_TO=1024, _STAND_MS=300)          all   the same from 256 on: no read in line shares the cards
#   list   R17: what the CPU computed goes into a read's rows by a list (FNX_DS41_BULK_ROW_LIST=1), which must do no harm here                    mid   R10: a read's own prices above 1,024 rows, the same
#   loads  R05: how many cold experts are copied is weighed for a pool that others use as well (FNX_DS41_BULK_SPLIT_LOADS=1), with prompts of its card's six sizes; against phases of the parent with the same
# One load, about 50 minutes. Exit code 0: R15 passed ("on") and R05 did, and neither R17 nor R10 does harm; 1: one of these did not; 3 or more: nothing to judge. What "all" comes to is said as well.
source /out/lib.sh || exit 9
fast_engine; fast_load
export FNX_DS41_DRAFT_FAST=2 FNX_DS41_FETCH=1 FNX_DS41_NEXT_FIRST=1 FNX_DS41_BULK_BESIDE=8 FNX_DS41_BULK_BESIDE_FROM=256 FNX_DS41_BULK_SHARED=2048 FNX_DS41_BULK_QUICK=7 FNX_DS41_POOL_POSITIONS=786432
: "${SET:=FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1 FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1 FNX_DS41_DRAFT_AHEAD=1 \
FNX_DS41_ADAPT_LEAD=5 FNX_DS41_READ_LINE=2 FNX_DS41_BULK_UNPACK=1 FNX_DS41_DRAFT_CARDS=1 FNX_DS41_ASK_NARROW=1 FNX_DS41_ONE_FENCE=1 FNX_DS41_GRID_CARRY=1 FNX_DS41_QUERY_ONCE=1 FNX_DONE_EARLY=1 FNX_JOIN_AT_ONCE=500 \
FNX_DS41_H_INSIDE=1 FNX_DS41_TILE_BY_KEY=2048 FNX_DS41_SHORT_JOBS=1 FNX_DS41_BULK_CPU_US=141,65,22.5,1024}"
for x in $SET; do export "${x?}"; done
say "with $(wc -w <<< "$SET") settings: $(tr "\n" " " <<< "$SET")"
[[ -z ${REHEARSAL:-} ]] || export EVERY=${EVERY:-0.3} TIMES=${TIMES:-1} CONTEXT=${CONTEXT:-0.02} ORDER=off,on,list,mid,all,all,mid,list,on,off,off:wide,loads:wide,loads:wide,off:wide
export PYTHONPATH=/bench/site PYTHONDONTWRITEBYTECODE=1
timeout "${LIMIT:-3400}" python3 serve/ds41/line_lab.py serve/sfnx-ds41-8card.json "${ORDER:-off:wide,loads:wide,loads:wide,off:wide,off,on,all,list,mid,mid,list,all,on,off}" "on=FNX_DS41_READ_LINE_BESIDE_TO=1024+FNX_DS41_READ_LINE_STAND_MS=300" \
    "all=FNX_DS41_READ_LINE_BESIDE_TO=256+FNX_DS41_READ_LINE_STAND_MS=300" "list=FNX_DS41_BULK_ROW_LIST=1" "mid=FNX_DS41_BULK_CPU_US_MID=0:80:10:4096" "loads=FNX_DS41_BULK_SPLIT_LOADS=1" > /out/line_lab.log 2>&1; rc=$?
cat /out/line_lab.log >> /out/summary.txt
(( rc == 0 )) || { say "NOTHING TO JUDGE: line_lab.py rc=$rc: $(grep -i "error\|fail" /out/engine.log | tail -2 | cut -c1-300)"; exit 3; }
worst=0
python3 serve/ds41/line_arms.py /out/phases.jsonl all >> /out/summary.txt
for k in "loads r05" "list mixed" "mid mixed" "on r15"; do
    set -- $k
    python3 serve/ds41/line_arms.py /out/phases.jsonl "$1" "$2" > "/out/$1.out"; rc=$?
    cat "/out/$1.out" >> /out/summary.txt; (( rc > worst )) && worst=$rc
done
[[ -z ${REHEARSAL:-} ]] || (( worst > 1 )) || worst=0   # (the stand-in's times say nothing: that there is a verdict is enough)
exit $worst
