#!/usr/bin/env bash
# Round two's four switches at once (FNX_DS41_CARD_DRAFT=2, _TOP_BEHIND, _NEXT_BEHIND, _ANSWER_SHARE) against none of them, on one load of eight cards, beside the drafter that SIDE names. 10 to 13 minutes (limit 1000 s).
#   SIDE=mine  the parent's drafter;
#   SIDE=off   FNX_DS41_DRAFT_FAST=3 and FNX_DS41_DRAFT_HEADS=2 (R14, R22). Before it, without a model, on the second stage's cards: the counting kernel and the rings put back on four cards (ds41_card_count_test), and drafts that
#              begin behind a window, in every way that the drafter has, against the same drafts asked for by the host (ds41_dspark_test --cards, and --replay - with its weights and made-up rings). No lab if one of them fails;
#   SIDE=on    FNX_DS41_DRAFT_EXPERTS=1, the drafter's blocks over the four cards, which is settled at the load: alone (R21), and with FNX_DS41_DRAFT_HEADS=4 and _DRAFT_FAST=3 (R20, R14).
# The drafter's settings are the same in both arms. What is asked of them:
#   still: experts held where a warm-up has put them, as many drafts as are on offer: the same tokens and the same windows row for row, or the lab ends with 1. At a temperature of 1 with fixed seeds four streams, six, two and
#          one, and four with every 20th count made wrong on purpose; four at temperature 0; four with a presence penalty, whose windows the cards cannot count: the way without the count, beside the other three switches;
#          and two writers beside a prompt that is read, where only the tokens have to be the same: the clock says which windows there are;
#   moving: as served, experts that move and the planner, words given beforehand: what the four bring together, from window to window. Not judged.
source /out/lib.sh
bad=0; miss() { say "NOT AS IT SHOULD BE: $*"; bad=1; }
: "${N:=384}" "${SIDE:=mine}"
if [[ $SIDE == off ]]; then
    IFS=, read -ra C <<< "$CUDA_VISIBLE_DEVICES"; last=$(IFS=,; echo "${C[*]:4:4}"); [[ -n $last ]] || last=$CUDA_VISIBLE_DEVICES
    t() { local n=$1 most=$2; shift 2; CUDA_VISIBLE_DEVICES=$last timeout "$most" stdbuf -oL "$@" > /out/$n.log 2>&1; local rc=$?; say "$n rc=$rc: $(tail -1 /out/$n.log | cut -c1-150)"; grep -hE "FAIL|behind a window|put back behind" /out/$n.log | cut -c1-330 >> /out/summary.txt; [[ $rc == 0 ]] || miss "$n"; }
    t count 100 bin/ds41_card_count_test
    t drafts 200 bin/ds41_dspark_test --cards 0,1,2,3
    t ways 300 bin/ds41_dspark_test --cards 0,1,2,3 --models "$MODELS" --replay -
    [[ $bad == 0 ]] || { say "together $SIDE: NOT AS IT SHOULD BE, and no lab"; exit 1; }
fi
fast_engine; fast_load
export FNX_DS41_FETCH=1 FNX_DS41_NEXT_FIRST=1 FNX_DS41_DRAFT_FAST=2 FNX_DS41_DRAFT_AHEAD=1 FNX_DS41_DRAFT_CARDS=1 FNX_DS41_BUSY=1 FNX_DS41_ADAPT_LEAD=5
export FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1 FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1
export FNX_DS41_ASK_NARROW=1 FNX_DS41_ONE_FENCE=1 FNX_DS41_H_INSIDE=1 FNX_DS41_GRID_CARRY=1 FNX_DS41_QUERY_ONCE=1 FNX_DS41_SHORT_JOBS=1 FNX_DS41_TILE_BY_KEY=2048 FNX_DS41_BULK_UNPACK=1 FNX_DS41_BULK_SHARED=2048
export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=1179648 FNX_BDECODE_IDS=1 FNX_BDECODE_TIMES=2 FNX_BDECODE_REPORT=1 FNX_BDECODE_PRESENT=0 FNX_BDECODE_TEMP=1
one=$H/h_rust.bin two=$H/h_lru.bin,$H/h_review.bin four=$H/h_lru.bin,$H/h_review.bin,$H/h_rust.bin,$H/h_plan.bin; six=$four,$H/h_sql.bin,$H/h_maths.bin
pair="@FNX_PIPE_GROUPS=2" lone="@FNX_PIPE_GROUPS=1" rest="@FNX_DS41_TOP_BEHIND=1 @FNX_DS41_NEXT_BEHIND=1 @FNX_DS41_ANSWER_SHARE=1"
off="@FNX_DS41_CARD_DRAFT=0 @FNX_DS41_CARD_DRAFT_WRONG=0 @FNX_DS41_TOP_BEHIND=0 @FNX_DS41_NEXT_BEHIND=0 @FNX_DS41_ANSWER_SHARE=0"
all="@FNX_DS41_CARD_DRAFT=2 @FNX_DS41_CARD_DRAFT_WRONG=0 $rest" wrong="@FNX_DS41_CARD_DRAFT=2 @FNX_DS41_CARD_DRAFT_WRONG=20 $rest"
drafter() { echo "@FNX_DS41_DRAFT_FAST=$1 @FNX_DS41_DRAFT_HEADS=$2"; }
still() { local s; for s; do echo "$off $s $all $s"; done; }   # (the pairs of streams that it is given, off and on)
case $SIDE in
    mine) before="" with="" ;;
    off) before="" with=$(drafter 3 2) ;;
    on) export FNX_DS41_DRAFT_EXPERTS=1 FNX_DS41_DRAFT_HEADS=4; before="$(drafter 2 0) $(still "$pair $four" "$pair $six")" with=$(drafter 3 4) ;;
    *) say "SIDE=mine, off or on"; exit 2 ;;
esac
runs="$off $pair @FNX_DS41_ADAPT=1 @FNX_DS41_ADAPT_RESET=1 $four @FNX_DS41_ADAPT_RESET=0 $six @FNX_DS41_ADAPT=0 @FNX_BATCH_FIXED=5 $before $with $(still "$pair $six" "$pair $two" "$lone $one" "$pair $four")"
runs+=" $wrong $four @FNX_BDECODE_PRESENT=1 $(still $four) @FNX_BDECODE_PRESENT=0 @FNX_BDECODE_TEMP=0"
[[ $SIDE == on ]] || runs+=" $(still $four)"
runs+=" @FNX_DS41_BULK_BESIDE=8 $(still "$two>/bench/long/l_13584.bin") @FNX_DS41_BULK_BESIDE= @FNX_BDECODE_TEMP=1"
runs+=" @FNX_BATCH_FIXED= @FNX_DS41_ADAPT=1 @FNX_DS41_ADAPT_RESET=1 $off $four $six @FNX_BDECODE_GIVEN=1"
for s in $four $six; do runs+=" $off $s $all $s $s $off $s"; done
LAB_LIMIT=$((${HOLD:-980} - SECONDS - 15)) lab together $N $runs; rc=$?
[[ $rc == 0 ]] || miss "the lab ended with $rc (124: out of time)"
python3 serve/ds41/arm_times.py /out/together.log FNX_DS41_CARD_DRAFT,FNX_DS41_CARD_DRAFT_WRONG,FNX_DS41_TOP_BEHIND,FNX_DS41_NEXT_BEHIND,FNX_DS41_ANSWER_SHARE counts pool > /out/table.txt || miss "the arms: what of them stands in the table"
cat /out/table.txt >> /out/summary.txt; grep -h "^lanes_decode busy" /out/together.log > /out/busy.txt
grep -hE "columns of its experts|of its heads on CUDA" /out/together.err | sort | uniq -c | cut -c1-200 >> /out/summary.txt
say "together $SIDE: $([[ $bad == 0 ]] && echo "all as it should be" || echo "NOT AS IT SHOULD BE")"
exit $bad
