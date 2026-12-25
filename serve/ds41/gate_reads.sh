# Round two's cards R10 and R05 before they go into any set: do they leave the answers as near to today's as experts that have moved do, where both come together as in service? both_gate.py has the rule, which is that
# of 24 December (run 1224-224633-gate-both), word for word; only the border between its two parts lies at 1,024 rows here and not at 512, for R10 changes nothing below it. Written down before the run.
# Arms: the parent as it is set, the same after some experts have moved (the control), and with the same experts moved R10 (FNX_DS41_BULK_CPU_US_MID=0,80,10,4096), R05 (FNX_DS41_BULK_SPLIT_LOADS=1) and both.
# 130 reads of the three conversations of that run, five from every place, of 400 to 4,090 rows (gate_cuts.py: 52 of up to 1,024, 78 longer); each ends where a reply of the model's own begins, and 32 of its tokens follow.
# ARMS=: fewer of them, `-` and `moved` first. Exit code 0: every arm passes; 1: one does not, the summary says which; 3: void. One load, about 30 minutes.
source /out/lib.sh || exit 9
fast_engine; fast_load
export FNX_DS41_DRAFT_FAST=2 FNX_DS41_FETCH=1 FNX_DS41_NEXT_FIRST=1 FNX_DS41_BULK_BESIDE=8 FNX_DS41_BULK_BESIDE_FROM=256 FNX_DS41_BULK_SHARED=2048 FNX_DS41_BULK_QUICK=7
export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=262144 FNX_DS41_ADAPT_RESET=1 FNX_TURNS_FORCED=32
# (the round's parent, but for FNX_DS41_ADAPT_LEAD=5: an expert has to be five times as hot then before it moves in, and the few windows of other text here might move none, so there would be no control)
: "${SET:=FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1 FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1 FNX_DS41_DRAFT_AHEAD=1 \
FNX_DS41_BULK_UNPACK=1 FNX_DS41_DRAFT_CARDS=1 FNX_DS41_ASK_NARROW=1 FNX_DS41_ONE_FENCE=1 FNX_DS41_GRID_CARRY=1 FNX_DS41_QUERY_ONCE=1 FNX_DS41_H_INSIDE=1 FNX_DS41_TILE_BY_KEY=2048 \
FNX_DS41_SHORT_JOBS=1 FNX_DS41_BULK_CPU_US=141,65,22.5,1024}"
for x in $SET; do export "${x?}"; done
say "with $(wc -w <<< "$SET") settings: $(tr "\n" " " <<< "$SET")"
R10=FNX_DS41_BULK_CPU_US_MID=0:80:10:4096 R05=FNX_DS41_BULK_SPLIT_LOADS=1
: "${ARMS:=-,moved,moved+$R10,moved+$R05,moved+$R10+$R05}"
T=/bench/turns/six runs=() n=0
( cd $T && sha256sum -c --quiet SUMS && echo "a713da4c1e3b84c8f2bbc3fd863eb936d1263d66af2baf35c39707227c4d0d2b  SUMS" | sha256sum -c --quiet ) || { say "THE GATE IS VOID: $T is not what was rehearsed: rc=3"; exit 3; }
for f in c e a; do
    python3 serve/ds41/gate_cuts.py $T/$f.bin $T/$f.cuts 99 > /out/$f.cuts || { say "THE GATE IS VOID: no reads of $f: rc=3"; exit 3; }
    runs+=("turns=$T/$f.bin,/out/$f.cuts,1,$ARMS"); n=$((n + $(wc -l < /out/$f.cuts) - 1))
done
say "$n reads"; (( n == 130 )) || { say "THE GATE IS VOID: not the 130 reads it was made for: rc=3"; exit 3; }
LAB_LIMIT=${LIMIT:-2300} lab gate 96 @FNX_TURNS_TABLE=/out/gate.txt "${runs[@]}"; ran=$?
grep "^turns arm\|FAILED" /out/gate.log | cut -c1-900 >> /out/summary.txt
python3 serve/ds41/both_gate.py /out/gate.txt --arms="$ARMS" --runs 3 --split 1024 --log /out/gate.log > /out/gate.out 2>&1; rc=$?
cat /out/gate.out >> /out/summary.txt
(( ran == 0 )) || { say "THE GATE IS VOID: the lab's rc=$ran"; rc=3; }
say "== the gate: rc=$rc"
exit $rc
