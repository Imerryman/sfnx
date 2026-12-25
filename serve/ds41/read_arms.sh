# Round two's cards about reads, each prompt read alone: is it shorter, and by as much as its card asks for? Every size after the same 118,000 tokens of an agent's session, every read from the same state, the
# arms in turn, experts where the load left them. read_arms.py has the rules, which were written before the first run.
#   R10  reads of 1,100, 1,500, 2,000, 3,000 and 4,000 tokens: the parent's prices, then its own above 1,024 rows (FNX_DS41_BULK_CPU_US_MID=0,80,10,4096)
#   R17  reads of 48, 96, 190, 240, 512 and 960 tokens: what the CPU computed goes into the rows as in the parent, by one launch (FNX_DS41_BULK_ROWS_ONCE=1), by a list of the rows (FNX_DS41_BULK_ROW_LIST=1)
#   R05  reads of 512, 768, 1,024, 1,536, 2,048 and 3,072 tokens: the parent's split, then one weighed for several loads of the CPU's pool (FNX_DS41_BULK_SPLIT_LOADS=1); alone it may cost 2%
#   R11  before the load, without a model: is a cold expert copied sooner when it lies in one run? (ds41_copy_bench)
# First of all the kernels' own test on the first card. Last, with all three on, prompts read in line against the same ones read one after another: the same bits, whoever else is there.
# One load, about 17 minutes. Exit code 0: R10, R17 and R05 passed; 1: one of them did not; 3 or more: nothing to judge, or other bits.
source /out/lib.sh || exit 9
fast_engine; fast_load
export FNX_DS41_DRAFT_FAST=2 FNX_DS41_FETCH=1 FNX_DS41_NEXT_FIRST=1 FNX_DS41_BULK_BESIDE=8 FNX_DS41_BULK_BESIDE_FROM=256 FNX_DS41_BULK_SHARED=2048 FNX_DS41_BULK_QUICK=7 FNX_DS41_HEADROOM_MIB=1024
export FNX_MAX_CTX=139264 FNX_DS41_POOL_POSITIONS=262144
: "${SET:=FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1 FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1 FNX_DS41_DRAFT_AHEAD=1 \
FNX_DS41_ADAPT_LEAD=5 FNX_DS41_BULK_UNPACK=1 FNX_DS41_DRAFT_CARDS=1 FNX_DS41_ASK_NARROW=1 FNX_DS41_ONE_FENCE=1 FNX_DS41_GRID_CARRY=1 FNX_DS41_QUERY_ONCE=1 FNX_DS41_H_INSIDE=1 FNX_DS41_TILE_BY_KEY=2048 \
FNX_DS41_SHORT_JOBS=1 FNX_DS41_BULK_CPU_US=141,65,22.5,1024}"
for x in $SET; do export "${x?}"; done
say "with $(wc -w <<< "$SET") settings: $(tr "\n" " " <<< "$SET")"
timeout 60 bin/ds41_bulk_test > /out/kernels.log 2>&1; rc=$?; say "ds41_bulk_test rc=$rc: $(tail -1 /out/kernels.log | cut -c1-200)"; (( rc == 0 )) || [[ -n ${REHEARSAL:-} ]] || exit 4
timeout 120 bin/ds41_copy_bench > /out/copies.log 2>&1; say "ds41_copy_bench rc=$?"; cat /out/copies.log >> /out/summary.txt
AT=118000   # (the last 40 of them go through windows, as an agent's reply does: a turn doesn't begin in the token where the read before it ends)
{ echo "0 $((AT - 40))"; for n in 1100 1500 2000 3000 4000; do echo "$AT $((AT + n))"; done; } > /out/r10.cuts
{ echo "0 $((AT - 40))"; for n in 48 96 190 240 512 960; do echo "$AT $((AT + n))"; done; } > /out/r17.cuts
{ echo "0 $((AT - 40))"; for n in 512 768 1024 1536 2048 3072; do echo "$AT $((AT + n))"; done; } > /out/r05.cuts
L=/bench/long
T=/bench/turns/a.bin
LAB_LIMIT=${LIMIT:-1400} lab reads 96 "turns=$T,/out/r10.cuts,${REPS10:-8},-,FNX_DS41_BULK_CPU_US_MID=0:80:10:4096" "turns=$T,/out/r17.cuts,${REPS17:-16},-,FNX_DS41_BULK_ROWS_ONCE=1,FNX_DS41_BULK_ROW_LIST=1" \
    "turns=$T,/out/r05.cuts,${REPS05:-6},-,FNX_DS41_BULK_SPLIT_LOADS=1" \
    @FNX_DS41_READ_LINE=2 @FNX_DS41_BULK_CPU_US_MID=0,80,10,4096 @FNX_DS41_BULK_ROW_LIST=1 @FNX_DS41_BULK_SPLIT_LOADS=1 line=$L/l_13584.bin,$L/l_8k.bin,$H/h_long_doc.bin,$H/h_long_py.bin; rc=$?
grep "^turns arm\|FAILED\|lanes_decode .*line=.*in line" /out/reads.log | cut -c1-500 >> /out/summary.txt
(( rc == 0 )) || { say "NOTHING TO JUDGE: the lab's rc=$rc"; exit 3; }
awk '/^turns .*tokens read in/ {n++} {print > "/out/part" n ".log"}' /out/reads.log
worst=0
for k in "r10 1" "r17 2" "r05 3"; do
    set -- $k
    python3 serve/ds41/read_arms.py "$1" "/out/part$2.log" > "/out/$1.out"; rc=$?
    cat "/out/$1.out" >> /out/summary.txt; (( rc > worst )) && worst=$rc
done
exit $worst
