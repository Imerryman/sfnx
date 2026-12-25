#!/usr/bin/env bash
# FNX_DS41_CARD_DRAFT (src/ds41_card_count.hpp) on eight cards: the last stage counts a window's kept words itself, and their draft begins behind the window. The other group's window waits behind that draft from its launch on (=1)
# or from the moment that the host sees this window's end (=2). One load, 25 minutes (limit 1700 s).
#   without a model: the counting kernel against the host's walk, and drafts that begin from it (ds41_card_count_test, ds41_dspark_test --cards), on the second stage's cards;
#   still: experts held where a warm-up has put them, as many drafts as are on offer, a temperature of 1 with fixed seeds: off, 1, 2 with every 20th count made wrong on purpose, 2, off. One stream, two, four, six: the same
#          tokens in every arm and the same windows row for row, or the lab ends with 1. And for four and two streams once more with every 10th count wrong, where what those drafts wrote is left in the rings: that one has to
#          have other windows, or the comparison would see nothing. Two writers at temperature 0 beside a prompt that is read. And with words given beforehand (FNX_BDECODE_GIVEN): as many windows and kept drafts with it as without;
#   moving: as served, experts that move and the planner, a temperature of 1, words given beforehand: off, 1, 1, off, 2, 2, off, from window to window (arm_times.py), for four streams, six and two.
# What the cards counted otherwise than the host stands behind every run (ds41_card_draft_v1): none may be but where that is made on purpose, and there it has to have been seen.
source /out/lib.sh
bad=0; miss() { say "NOT AS IT SHOULD BE: $*"; bad=1; }
: "${N:=448}"
IFS=, read -ra C <<< "$CUDA_VISIBLE_DEVICES"; last=$(IFS=,; echo "${C[*]:4:4}"); [[ -n $last ]] || last=$CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$last timeout 100 bin/ds41_card_count_test > /out/count.log 2>&1; a=$?
CUDA_VISIBLE_DEVICES=$last timeout 200 bin/ds41_dspark_test --cards 0,1,2,3 > /out/drafts.log 2>&1; b=$?
say "count rc=$a: $(tail -1 /out/count.log | cut -c1-120); drafts rc=$b: $(tail -1 /out/drafts.log | cut -c1-120)"
grep -hE "^  |FAIL|windows, " /out/count.log | head -20 | cut -c1-200 >> /out/summary.txt; grep -hE "FAIL" /out/drafts.log | head -10 | cut -c1-200 >> /out/summary.txt
[[ $a == 0 ]] || miss "the counting kernel alone"   # (the lab holds every count to the host's anyway)
[[ $b == 0 ]] || { miss "drafts behind a window: no lab with them"; exit 1; }
fast_engine; fast_load
export FNX_DS41_FETCH=1 FNX_DS41_NEXT_FIRST=1 FNX_DS41_DRAFT_FAST=2 FNX_DS41_DRAFT_AHEAD=1 FNX_DS41_DRAFT_CARDS=1 FNX_DS41_BUSY=1 FNX_DS41_ADAPT_LEAD=5
export FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1 FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1
export FNX_DS41_ASK_NARROW=1 FNX_DS41_ONE_FENCE=1 FNX_DS41_H_INSIDE=1 FNX_DS41_GRID_CARRY=1 FNX_DS41_QUERY_ONCE=1 FNX_DS41_SHORT_JOBS=1 FNX_DS41_TILE_BY_KEY=2048 FNX_DS41_BULK_UNPACK=1 FNX_DS41_BULK_SHARED=2048
export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=1179648 FNX_BDECODE_IDS=1 FNX_BDECODE_TIMES=2 FNX_BDECODE_REPORT=1 FNX_BDECODE_PRESENT=0 FNX_BDECODE_TEMP=1
one=$H/h_rust.bin two=$H/h_lru.bin,$H/h_review.bin four=$H/h_lru.bin,$H/h_review.bin,$H/h_rust.bin,$H/h_plan.bin; six=$four,$H/h_sql.bin,$H/h_maths.bin
pair="@FNX_PIPE_GROUPS=2" lone="@FNX_PIPE_GROUPS=1"
off="@FNX_DS41_CARD_DRAFT=0 @FNX_DS41_CARD_DRAFT_WRONG=0" on1="@FNX_DS41_CARD_DRAFT=1 @FNX_DS41_CARD_DRAFT_WRONG=0" on="@FNX_DS41_CARD_DRAFT=2 @FNX_DS41_CARD_DRAFT_WRONG=0" wrong="@FNX_DS41_CARD_DRAFT=2 @FNX_DS41_CARD_DRAFT_WRONG=20" spoilt="@FNX_DS41_CARD_DRAFT=2 @FNX_DS41_CARD_DRAFT_WRONG=-10"
runs="$off $pair @FNX_DS41_ADAPT=1 @FNX_DS41_ADAPT_RESET=1 $four @FNX_DS41_ADAPT_RESET=0 $six @FNX_DS41_ADAPT=0 @FNX_BATCH_FIXED=5"
for s in "$pair $four" "$pair $six" "$pair $two" "$lone $one"; do runs+=" $off $s $on1 $s $wrong $s $on $s $off $s"; [[ $s == *$six || $s == *$one ]] || runs+=" $spoilt $s"; done
runs+=" $pair @FNX_BDECODE_GIVEN=1 $off $four $on $four $off $six $on $six @FNX_BDECODE_GIVEN="
runs+=" @FNX_BDECODE_TEMP=0 @FNX_DS41_BULK_BESIDE=8 $off $two>/bench/long/l_13584.bin $on $two>/bench/long/l_13584.bin @FNX_DS41_BULK_BESIDE= @FNX_BDECODE_TEMP=1"
runs+=" @FNX_BATCH_FIXED= @FNX_DS41_ADAPT=1 @FNX_DS41_ADAPT_RESET=1 $off $four $six $two @FNX_BDECODE_GIVEN=1"
for s in $four $six; do runs+=" $off $s $on1 $s $s $off $s $on $s $s $off $s"; done
runs+=" $off $two $on $two $two $off $two"
# behind all of it, as the model is loaded: the three switches of switch_lab.sh whose gain there was no larger than the runs without them are apart, each four times more and as there: ANSWER_SHARE and DOWN_REGS with experts held still,
# temperature 0 and as many drafts as are on offer, WARM_BOTH as served. And one run each for what becomes of the CPU pool's guesses, whose words the runs with WARM_BOTH then get
small() { echo "@FNX_DS41_ANSWER_SHARE=$1 @FNX_DS41_DOWN_REGS=$2 $four"; }
runs+=" $off @FNX_BDECODE_GIVEN= @FNX_BDECODE_TEMP=0 $four @FNX_DS41_ADAPT_RESET=0 $six @FNX_DS41_ADAPT=0 @FNX_BATCH_FIXED=5 $(small 0 0)"
for _ in 1 2; do runs+=" $(small 1 0) $(small 0 1) $(small 0 0) $(small 0 1) $(small 1 0) $(small 0 0)"; done
runs+=" @FNX_BATCH_FIXED= @FNX_BDECODE_TEMP=1 @FNX_DS41_ADAPT=1 @FNX_DS41_ADAPT_RESET=1 @FNX_DS41_WARM_COUNT=1 $four $six @FNX_DS41_WARM_COUNT=0 @FNX_BDECODE_GIVEN=1 @FNX_DS41_WARM_BOTH=0 $four"
for _ in 1 2; do runs+=" @FNX_DS41_WARM_BOTH=1 $four $four @FNX_DS41_WARM_BOTH=0 $four"; done
LAB_LIMIT=$((${HOLD:-1680} - SECONDS - 15)) lab counted $N $runs; rc=$?
[[ $rc == 0 ]] || miss "the lab ended with $rc (124: out of time)"
python3 serve/ds41/arm_times.py /out/counted.log FNX_DS41_CARD_DRAFT,FNX_DS41_CARD_DRAFT_WRONG counts > /out/table.txt || miss "the arms: what of them stands in the table"
cat /out/table.txt >> /out/summary.txt; grep -h "^lanes_decode busy" /out/counted.log > /out/busy.txt
python3 serve/ds41/arm_times.py /out/counted.log FNX_DS41_ANSWER_SHARE,FNX_DS41_DOWN_REGS,FNX_DS41_WARM_BOTH pool > /out/small.txt || miss "the three small switches"
cat /out/small.txt >> /out/summary.txt
grep -h "ds41_warm_count_v1" /out/counted.err >> /out/summary.txt || miss "no count of the pool's guesses"
say "card_draft: $([[ $bad == 0 ]] && echo "all as it should be" || echo "NOT AS IT SHOULD BE")"
exit $bad
