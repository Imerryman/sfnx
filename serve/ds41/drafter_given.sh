# R21's kept drafts over given words, and R20's rings behind windows that turned drafts down: two loads of eight cards, 9 and 10 minutes (hold.sh ... SIDE=off|on HOLD=900 FNX_STAGES=0-3:0-20,4-7:20-40 FNX_DSPARK_DEVICE=4).
#   SIDE=off   as the parent;   SIDE=on   FNX_DS41_DRAFT_EXPERTS=1 (R21) with room for FNX_DS41_DRAFT_HEADS=4: the same runs with R21 alone; then some of them once more with R20, the rings compared behind each such window.
# Both have the same words, one, two and three streams, greedy, experts that stay; proposals and the rows' plan are as ever. drafter_given.py has the texts and THE RULE, written before any run:
#   the drafts kept with R21 are at least 99.0% of those kept without it, all workloads together (drafter_given.py judge OFF ON, afterwards). A load says only whether its own runs are whole: 0, or 1.
source /out/lib.sh
bad=0; miss() { say "NOT AS IT SHOULD BE: $*"; bad=1; }
fast_engine; fast_load; unset FNX_CPU_POOL_MIX   # as it is served
export FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1 FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1
export FNX_DS41_ASK_NARROW=1 FNX_DS41_ONE_FENCE=1 FNX_DS41_DRAFT_AHEAD=1 FNX_DS41_DRAFT_FAST=2 FNX_DS41_DRAFT_CARDS=1 FNX_DS41_NEXT_FIRST=1 FNX_DS41_FETCH=1
export FNX_DS41_H_INSIDE=1 FNX_DS41_GRID_CARRY=1 FNX_DS41_QUERY_ONCE=1 FNX_DS41_SHORT_JOBS=1 FNX_DS41_BULK_UNPACK=1 FNX_DS41_TILE_BY_KEY=2048
export FNX_DS41_BULK_SHARED=2048 FNX_DS41_BULK_BESIDE=8 FNX_DS41_BULK_BESIDE_FROM=256 FNX_DS41_BULK_QUICK=7 FNX_DS41_BULK_CPU_US=141,65,22.5,1024 FNX_DS41_BULK_AT_ONCE=1
export FNX_DS41_POOL_POSITIONS=24576 FNX_DS41_ADAPT=0 FNX_BDECODE_IDS=1 FNX_BDECODE_TEMP=0 FNX_BDECODE_GIVEN=1 FNX_DS41_DRAFT_HEADS=0
runs=$(python3 serve/ds41/drafter_given.py make /out/given /bench) || { miss "the texts"; exit 1; }
[[ $(wc -l <<< "$runs") == 15 ]] || { miss "$(wc -l <<< "$runs") runs and not 15"; exit 1; }
case ${SIDE:-} in
    off) all=$runs ;;
    # (the first of the lab's with one, two and three streams, and the first of the agents')
    on) export FNX_DS41_DRAFT_EXPERTS=1 FNX_DS41_DRAFT_HEADS=4
        all="@FNX_DS41_DRAFT_HEADS=0 $runs @FNX_DS41_DRAFT_HEADS=4 @FNX_BDECODE_RINGS=1 $(sed -n '1p;3p;5p;6p;11p;14p' <<< "$runs")" ;;
    *) say "SIDE=off or SIDE=on"; exit 2 ;;
esac
LAB_LIMIT=$((${HOLD:-900} - SECONDS - 20)) lab given 1536 $all; rc=$?
[[ $rc == 0 ]] || miss "the lab ended with $rc (124: out of time)"
python3 serve/ds41/drafter_given.py check /out/given.log >> /out/summary.txt || miss "words, windows or rings: see above"
want=$([[ $SIDE == on ]] && echo 21 || echo 15); have=$(grep -c "^lanes_decode kept .* lane=0:" /out/given.log); [[ $have == "$want" ]] || miss "$have of $want runs"
grep -hE "budget: card [4-7]|columns of its experts" /out/given.err | sort | uniq -c | cut -c1-330 >> /out/summary.txt
say "given ${SIDE}: $([[ $bad == 0 ]] && echo "all as it should be" || echo "NOT AS IT SHOULD BE")"
exit $bad
