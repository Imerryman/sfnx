# Which prices for a prompt's cold experts belong into daily use (FNX_DS41_BULK_CPU_US), beside three streams that write? 0,80,10,8192, as the second served profile has them (#109), or 141,65,22.5,1024, as round two's parent has
# them? Alone a prompt of 1,100 to 4,000 new tokens is read 8.6% sooner with the first (run 1225-021334); beside three writers line_lab.py saw it 0.9 to 5.3% later (1225-031131), but its writers had fallen into loops.
# given_lab.py: the writers have an agent's words, the same in every phase. Thirty prompts a phase, five each of 300, 600, 900, 1,100, 1,500 and 2,000 new tokens, one every 2.5 s, behind the same 118,000. Eight phases in turn, four of each.
# lane_time.py has the rule, written down before the run. The settings are the served profile's in everything else.
# One load, about 18 minutes. Exit code 0: 0,80,10,8192 stays; 1: 141,65,22.5,1024 goes in; 3 or more: nothing to judge.
source /out/lib.sh || exit 9
fast_engine; fast_load
export FNX_DS41_DRAFT_FAST=2 FNX_DS41_FETCH=1 FNX_DS41_NEXT_FIRST=1 FNX_DS41_BULK_BESIDE=8 FNX_DS41_BULK_BESIDE_FROM=256 FNX_DS41_BULK_SHARED=2048 FNX_DS41_BULK_QUICK=7 FNX_DS41_POOL_POSITIONS=1179648 FNX_DS41_BUSY=1
: "${SET:=FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1 FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1 FNX_DS41_DRAFT_AHEAD=1 \
FNX_DS41_ADAPT_LEAD=5 FNX_DS41_READ_LINE=2 FNX_DS41_BULK_UNPACK=1 FNX_DS41_DRAFT_CARDS=1 FNX_DS41_ASK_NARROW=1 FNX_DS41_ONE_FENCE=1 FNX_DS41_GRID_CARRY=1 FNX_DS41_QUERY_ONCE=1 FNX_DONE_EARLY=1 FNX_JOIN_AT_ONCE=500 \
FNX_DS41_H_INSIDE=1 FNX_DS41_TILE_BY_KEY=2048 FNX_DS41_SHORT_JOBS=1 FNX_DS41_BULK_CPU_US=0,80,10,8192}"
for x in $SET; do export "${x?}"; done
say "with $(wc -w <<< "$SET") settings: $(tr "\n" " " <<< "$SET")"
export EVERY=${EVERY:-2.5}
[[ -z ${REHEARSAL:-} ]] || export EVERY=${QUICK:-0.3} TIMES=${TIMES:-2} CONTEXT=${CONTEXT:-0.02}
( cd /bench/turns/six && sha256sum -c --quiet SUMS && echo "a713da4c1e3b84c8f2bbc3fd863eb936d1263d66af2baf35c39707227c4d0d2b  SUMS" | sha256sum -c --quiet ) || { say "NOTHING TO JUDGE: /bench/turns/six is not what was rehearsed"; exit 3; }
export PYTHONPATH=/bench/site PYTHONDONTWRITEBYTECODE=1
timeout "${LIMIT:-1400}" python3 serve/ds41/given_lab.py serve/sfnx-ds41-8card.json "old:daily,new:daily,new:daily,old:daily,new:daily,old:daily,old:daily,new:daily" "old=FNX_DS41_BULK_CPU_US=141:65:22.5:1024" "new=FNX_DS41_BULK_CPU_US=0:80:10:8192" \
    > /out/given_lab.log 2>&1; rc=$?
cat /out/given_lab.log >> /out/summary.txt
(( rc == 0 )) || { say "NOTHING TO JUDGE: given_lab.py rc=$rc: $(grep -i "error\|fail\|void" /out/engine.log | tail -2 | cut -c1-300)"; exit 3; }
python3 serve/ds41/lane_time.py /out/phases.jsonl /out/engine.log old new > /out/verdict.out; rc=$?
cat /out/verdict.out >> /out/summary.txt
[[ -z ${REHEARSAL:-} ]] || (( rc > 1 )) || rc=0   # (the simulated engine's times say nothing: that there is a verdict is enough)
exit $rc
