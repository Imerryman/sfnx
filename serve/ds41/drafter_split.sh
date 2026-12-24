# R21 and R20, the drafter's blocks over the last stage's cards: where its experts lie is settled at the load, so two loads of eight cards, 7 minutes each (hold.sh ... FNX_STAGES=0-3:0-20,4-7:20-40 FNX_DSPARK_DEVICE=4; limit 600 s):
#   SIDE=off   the parent's placement;
#   SIDE=on    FNX_DS41_DRAFT_EXPERTS=1 with room for FNX_DS41_DRAFT_HEADS=4, and by turns R21 alone / with R20 / with R20 / R21 alone. With R20 a lane is parked and brought back, too, and a prompt read in bulk held to windows: both
#              look whether the drafter's rings are the same bytes on every card.
# One to three streams, four and six in two groups, greedy, experts that stay. In each load every stream has to write what its prompt was answered with first: the drafter proposes, the model decides. Between the two loads a text may
# differ by rounding, since the trunk's columns lie elsewhere. drafter_split_times.py OFF ON, with both runs' folders, holds it to the cards' limits.
# It ends with 0 if everything ran, each stream wrote the same and the checks held.
source /out/lib.sh
bad=0; miss() { say "NOT AS IT SHOULD BE: $*"; bad=1; }
fast_engine; fast_load; unset FNX_CPU_POOL_MIX   # as it is served
export FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1 FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1
export FNX_DS41_ASK_NARROW=1 FNX_DS41_ONE_FENCE=1 FNX_DS41_DRAFT_AHEAD=1 FNX_DS41_DRAFT_FAST=2 FNX_DS41_DRAFT_CARDS=1 FNX_DS41_NEXT_FIRST=1 FNX_DS41_FETCH=1
export FNX_DS41_H_INSIDE=1 FNX_DS41_GRID_CARRY=1 FNX_DS41_QUERY_ONCE=1 FNX_DS41_SHORT_JOBS=1 FNX_DS41_BULK_UNPACK=1 FNX_DS41_TILE_BY_KEY=2048
export FNX_DS41_BULK_SHARED=2048 FNX_DS41_BULK_BESIDE=8 FNX_DS41_BULK_BESIDE_FROM=256 FNX_DS41_BULK_QUICK=7 FNX_DS41_BULK_CPU_US=141,65,22.5,1024 FNX_DS41_BULK_AT_ONCE=1
export FNX_DS41_ADAPT=0 FNX_BDECODE_IDS=1 FNX_BDECODE_TIMES=1 FNX_BDECODE_TEMP=0
h() { local r="" x; for x; do r+=",$H/h_$x.bin"; done; echo "${r#,}"; }
writes="@FNX_PIPE_GROUPS=1 $(h story) $(h rust) $(h review) $(h lru rust) $(h review plan) $(h story rust) $(h lru rust review) $(h story review plan)"
writes+=" @FNX_PIPE_GROUPS=2 $(h lru rust review plan) $(h story lru plan rust) $(h lru rust review plan story maths) @FNX_PIPE_GROUPS=1"
case ${SIDE:-} in
    off) runs="$writes $writes" ;;
    on) export FNX_DS41_DRAFT_EXPERTS=1 FNX_DS41_DRAFT_HEADS=4
        runs="@FNX_DS41_DRAFT_HEADS=0 $writes @FNX_DS41_DRAFT_HEADS=4 $writes parked=/bench/long/l_13584.bin bulk=/bench/long/l_13584.bin $writes @FNX_DS41_DRAFT_HEADS=0 $writes" ;;
    *) say "SIDE=off or SIDE=on"; exit 2 ;;
esac
LAB_LIMIT=$((${HOLD:-600} - SECONDS - 20)) lab split 192 $runs; rc=$?
[[ $rc == 0 ]] || miss "the lab ended with $rc (124: out of time)"
base=(); for x in RING WINDOW_FAST WITNESS_APART SHARED_PLANES LOADS_FIRST WEIGHTS_ONCE SHARE_ONE LEAN_ATTENTION ASK_NARROW ONE_FENCE H_INSIDE DRAFT_CARDS; do base+=(-u "FNX""_DS41_$x"); done
env "${base[@]}" python3 serve/ds41/same_tokens.py /out/split.log 192 $runs >> /out/summary.txt || miss "tokens, the parked lane or the bulk read: see above"
grep -hE "budget: card [4-7]|columns of its experts" /out/split.err | sort | uniq -c | cut -c1-330 >> /out/summary.txt
grep -hE "parked and brought back|^ds41 bulk" /out/split.log | cut -c1-200 >> /out/summary.txt
say "split ${SIDE}: $([[ $bad == 0 ]] && echo "all as it should be" || echo "NOT AS IT SHOULD BE")"
exit $bad
