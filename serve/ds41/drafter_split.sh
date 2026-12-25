# R21 and R20, the drafter's blocks over the last stage's cards: where its experts lie is settled at the load, so two loads of eight cards, 12 minutes each (hold.sh ... FNX_STAGES=0-3:0-20,4-7:20-40 FNX_DSPARK_DEVICE=4; limit 1000 s;
# 200 s of a load go by before the first run, and an Engine is made for each of them, 11 s with it):
#   SIDE=off   the parent's placement, by turns off / R14 and R22 / R14 and R22 / off. Before it, on cards 4 to 7 alone, ds41_dspark_test --replay with agents' own drafts (/bench has draft/drafts.rec), every way there is;
#   SIDE=on    FNX_DS41_DRAFT_EXPERTS=1 with room for FNX_DS41_DRAFT_HEADS=4, and by turns R21 / with R20 / with R20 and R14 / and back. Then, with R20, a lane is parked and brought back, and a prompt read in bulk held to windows: both
#              look whether the drafter's rings are the same bytes on every card.
# One to three streams, four and six in two groups (short lists: 7 runs an arm), greedy, experts that stay. In each load every stream has to write what its prompt was answered with first: the drafter proposes, the model decides. Between the two loads a text may
# differ by rounding, since the trunk's columns lie elsewhere. drafter_split_times.py OFF ON, with both runs' folders, holds it to the cards' limits.
# It ends with 0 if everything ran, each stream wrote the same and the checks held.
source /out/lib.sh
bad=0; miss() { say "NOT AS IT SHOULD BE: $*"; bad=1; }
fast_engine; fast_load; unset FNX_CPU_POOL_MIX   # as it is served
export FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1 FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1
export FNX_DS41_ASK_NARROW=1 FNX_DS41_ONE_FENCE=1 FNX_DS41_DRAFT_AHEAD=1 FNX_DS41_DRAFT_FAST=2 FNX_DS41_DRAFT_CARDS=1 FNX_DS41_NEXT_FIRST=1 FNX_DS41_FETCH=1
export FNX_DS41_H_INSIDE=1 FNX_DS41_GRID_CARRY=1 FNX_DS41_QUERY_ONCE=1 FNX_DS41_SHORT_JOBS=1 FNX_DS41_BULK_UNPACK=1 FNX_DS41_TILE_BY_KEY=2048
export FNX_DS41_BULK_SHARED=2048 FNX_DS41_BULK_BESIDE=8 FNX_DS41_BULK_BESIDE_FROM=256 FNX_DS41_BULK_QUICK=7 FNX_DS41_BULK_CPU_US=141,65,22.5,1024 FNX_DS41_BULK_AT_ONCE=1
# The load has room for the long prompt (l_13584) in the pool of positions that six lanes of 4,096 have; the Engines of the runs are made for 4,096, or for the prompt
export FNX_MAX_CTX=16384 FNX_DS41_POOL_POSITIONS=24576 FNX_DS41_DRAFT_TIMES=1
export FNX_DS41_ADAPT=0 FNX_BDECODE_IDS=1 FNX_BDECODE_TIMES=1 FNX_BDECODE_TEMP=0
h() { local r="" x; for x; do r+=",$H/h_$x.bin"; done; echo "${r#,}"; }
writes="@FNX_PIPE_GROUPS=1 $(h rust) $(h review) $(h lru rust) $(h review plan) $(h lru rust review) @FNX_PIPE_GROUPS=2 $(h lru rust review plan) $(h lru rust review plan story maths) @FNX_PIPE_GROUPS=1"
set_() { echo "@FNX_DS41_DRAFT_FAST=$1 @FNX_DS41_DRAFT_HEADS=$2 $writes"; }
case ${SIDE:-} in
    off) runs="@FNX_MAX_CTX=4096 $(set_ 2 0) $(set_ 3 2) $(set_ 3 2) $(set_ 2 0)"
        IFS=, read -ra C <<< "$CUDA_VISIBLE_DEVICES"; last=$(IFS=,; echo "${C[*]:4:4}"); [[ -n $last ]] || last=$CUDA_VISIBLE_DEVICES
        CUDA_VISIBLE_DEVICES=$last timeout 330 stdbuf -oL bin/ds41_dspark_test --cards 0,1,2,3 --models "$MODELS" --replay /bench/draft/drafts.rec --words /out/replay.words > /out/replay.log 2> /out/replay.err; rc=$?
        say "replay rc=$rc: $(tail -1 /out/replay.log | cut -c1-160)"; [[ $rc == 0 ]] || miss "the replay (124: out of time)"
        grep -hE "^  |FAIL" /out/replay.log | cut -c1-230 >> /out/summary.txt ;;
    on) export FNX_DS41_DRAFT_EXPERTS=1 FNX_DS41_DRAFT_HEADS=4
        runs="@FNX_MAX_CTX=4096 $(set_ 2 0) $(set_ 2 4) $(set_ 3 4) $(set_ 3 4) $(set_ 2 4) $(set_ 2 0) @FNX_DS41_DRAFT_HEADS=4 parked=/bench/long/l_13584.bin bulk=/bench/long/l_13584.bin" ;;
    *) say "SIDE=off or SIDE=on"; exit 2 ;;
esac
LAB_LIMIT=$((${HOLD:-1000} - SECONDS - 20)) lab split 192 $runs; rc=$?
[[ $rc == 0 ]] || miss "the lab ended with $rc (124: out of time)"
base=(); for x in RING WINDOW_FAST WITNESS_APART SHARED_PLANES LOADS_FIRST WEIGHTS_ONCE SHARE_ONE LEAN_ATTENTION ASK_NARROW ONE_FENCE H_INSIDE DRAFT_CARDS; do base+=(-u "FNX""_DS41_$x"); done
env "${base[@]}" python3 serve/ds41/same_tokens.py /out/split.log 192 $runs >> /out/summary.txt || miss "tokens, the parked lane or the bulk read: see above"
grep -hE "budget: card [4-7]|columns of its experts|all of one launched" /out/split.err | sort | uniq -c | cut -c1-330 >> /out/summary.txt
grep -hE "parked and brought back|^ds41 bulk" /out/split.log | cut -c1-200 >> /out/summary.txt
say "split ${SIDE}: $([[ $bad == 0 ]] && echo "all as it should be" || echo "NOT AS IT SHOULD BE")"
exit $bad
