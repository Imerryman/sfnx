# Round two's card R17, its second limit decided (rule of 25 December 2026, fixed before the run; read_arms.py, "list"): does the list of rows (FNX_DS41_BULK_ROW_LIST=1) bring 0.40% over one launch for all of the CPU's
# pieces (FNX_DS41_BULK_ROWS_ONCE=1)? The first run said -0.21% with whole milliseconds. Here nothing but the list differs, no expert moves at all, times are to a hundredth of a ms, the two in turn AB BA, BA AB, reads of
# 48, 96, 190, 240, 512 and 960 tokens behind the same 118,000, 152 of each kind and size: some twelve minutes of reads. A short run of the same comes first and warms the load; it is not judged.
# One load, about 20 minutes. Exit code 0: passed; 1: out; 3 or more: nothing to judge.
source /out/lib.sh || exit 9
fast_engine; fast_load
export FNX_DS41_DRAFT_FAST=2 FNX_DS41_FETCH=1 FNX_DS41_NEXT_FIRST=1 FNX_DS41_BULK_BESIDE=8 FNX_DS41_BULK_BESIDE_FROM=256 FNX_DS41_BULK_SHARED=2048 FNX_DS41_BULK_QUICK=7 FNX_DS41_HEADROOM_MIB=1024
export FNX_MAX_CTX=139264 FNX_DS41_POOL_POSITIONS=262144 FNX_DS41_ADAPT=0 FNX_TURNS_FINE=1
: "${SET:=FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1 FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1 FNX_DS41_DRAFT_AHEAD=1 \
FNX_DS41_BULK_UNPACK=1 FNX_DS41_DRAFT_CARDS=1 FNX_DS41_ASK_NARROW=1 FNX_DS41_ONE_FENCE=1 FNX_DS41_GRID_CARRY=1 FNX_DS41_QUERY_ONCE=1 FNX_DS41_H_INSIDE=1 FNX_DS41_TILE_BY_KEY=2048 \
FNX_DS41_SHORT_JOBS=1 FNX_DS41_BULK_CPU_US=141,65,22.5,1024}"
for x in $SET; do export "${x?}"; done
say "with $(wc -w <<< "$SET") settings: $(tr "\n" " " <<< "$SET")"
AT=118000 T=/bench/turns/a.bin ARMS=FNX_DS41_BULK_ROWS_ONCE=1,FNX_DS41_BULK_ROWS_ONCE=1+FNX_DS41_BULK_ROW_LIST=1
{ echo "0 $((AT - 40))"; for n in 48 96 190 240 512 960; do echo "$AT $((AT + n))"; done; } > /out/r17.cuts
LAB_LIMIT=${LIMIT:-1500} lab list 96 "turns=$T,/out/r17.cuts,4,$ARMS" "turns=$T,/out/r17.cuts,${REPS:-152},$ARMS"; rc=$?
grep "^turns arm\|FAILED" /out/list.log | cut -c1-500 >> /out/summary.txt
(( rc == 0 )) || { say "NOTHING TO JUDGE: the lab's rc=$rc"; exit 3; }
awk '/^turns .*tokens read in/ {n++} {print > "/out/part" n ".log"}' /out/list.log
python3 serve/ds41/read_arms.py list /out/part2.log > /out/list.out; rc=$?
cat /out/list.out >> /out/summary.txt
[[ -z ${REHEARSAL:-} ]] || (( rc > 1 )) || rc=0   # (the stand-in's times say nothing: that there is a verdict is enough)
exit $rc
