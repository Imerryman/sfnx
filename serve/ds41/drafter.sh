# Round two's cards about the drafter, one load of eight cards and a replay behind it, 13 minutes (hold.sh ... FNX_STAGES=0-3:0-20,4-7:20-40 FNX_DSPARK_DEVICE=4; limit 900 s).
#   1. the lab records real drafts with the rings that they read (src/ds41_draft_record.hpp), one to three lanes, as they are served: /out/drafts.bin, some 250 MB;
#   2. on the same load, by turns, off / R14 / R07 / R22 / R22 / R07 / R14 / off: two pairs, a triple, twice four writers in two groups, greedy, experts that stay: the time of a draft and of a window, the same tokens;
#   3. the engine gone, bin/ds41_dspark_test --replay drafts the recorded ones again over cards 4 to 7, parent / way / way / parent, for every way there is, R21's and R20's too: bits, words, times.
#      Where /bench has draft/drafts.rec, agents' drafts of another run, it is those.
# It ends with 0 if everything ran, no token and no bit was other than promised, and 99 of 100 lanes had the parent's words where the parts are added over the cards. A LIMIT that a card misses is a line in summary.txt
# ("limit R14 ...: NO"), not an exit code: it is the answer, not a fault. 1: something was wrong or is missing. 124 of the lab: out of time.
source /out/lib.sh
bad=0; miss() { say "NOT AS IT SHOULD BE: $*"; bad=1; }
IFS=, read -ra C <<< "$CUDA_VISIBLE_DEVICES"; last=$(IFS=,; echo "${C[*]:4:4}"); [[ -n $last ]] || last=$CUDA_VISIBLE_DEVICES
fast_engine; fast_load; unset FNX_CPU_POOL_MIX   # as it is served
export FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1 FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1
export FNX_DS41_ASK_NARROW=1 FNX_DS41_ONE_FENCE=1 FNX_DS41_DRAFT_AHEAD=1 FNX_DS41_DRAFT_FAST=2 FNX_DS41_DRAFT_CARDS=1 FNX_DS41_NEXT_FIRST=1 FNX_DS41_FETCH=1
export FNX_DS41_H_INSIDE=1 FNX_DS41_GRID_CARRY=1 FNX_DS41_QUERY_ONCE=1 FNX_DS41_SHORT_JOBS=1 FNX_DS41_BULK_UNPACK=1 FNX_DS41_TILE_BY_KEY=2048
export FNX_DS41_BULK_SHARED=2048 FNX_DS41_BULK_BESIDE=8 FNX_DS41_BULK_BESIDE_FROM=256 FNX_DS41_BULK_QUICK=7 FNX_DS41_BULK_CPU_US=141,65,22.5,1024 FNX_DS41_BULK_AT_ONCE=1
export FNX_DS41_ADAPT=0 FNX_BDECODE_IDS=1 FNX_BDECODE_TIMES=1 FNX_BDECODE_TEMP=0
h() { local r="" x; for x; do r+=",$H/h_$x.bin"; done; echo "${r#,}"; }
arm() { echo "@FNX_DS41_DRAFT_FAST=$([[ $1 == R14 ]] && echo 3 || echo 2) @FNX_DS41_DRAFT_PLANES=$([[ $1 == R07 ]] && echo 3 || echo 0) @FNX_DS41_DRAFT_HEADS=$([[ $1 == R22 ]] && echo 2 || echo 0)"; }
solo="$(h story) $(h rust) $(h review)"
writes="@FNX_PIPE_GROUPS=1 $(h lru rust) $(h review plan) $(h lru rust review) @FNX_PIPE_GROUPS=2 $(h lru rust review plan) $(h story lru plan rust) @FNX_PIPE_GROUPS=1"
runs="@FNX_DS41_DRAFT_RECORD=/out/drafts.bin $(arm record) $solo $writes $(h story review plan) $(h rust plan lru) $(h review story rust) @FNX_DS41_DRAFT_RECORD="
for x in off R14 R07 R22 R22 R07 R14 off; do runs+=" $(arm $x) $writes"; done
[[ -z ${REHEARSAL:-} ]] || : > /out/drafts.bin   # (the stand-in drafts nothing)
LAB_LIMIT=$((${HOLD:-900} - SECONDS - ${REPLAY_S:-330})) lab drafter 192 $runs; rc=$?
[[ $rc == 0 ]] || miss "the lab ended with $rc (124: out of time)"
base=(); for x in RING WINDOW_FAST WITNESS_APART SHARED_PLANES LOADS_FIRST WEIGHTS_ONCE SHARE_ONE LEAN_ATTENTION ASK_NARROW ONE_FENCE H_INSIDE DRAFT_CARDS; do base+=(-u "FNX""_DS41_$x"); done
env "${base[@]}" python3 serve/ds41/same_tokens.py /out/drafter.log 192 $runs >> /out/summary.txt || miss "tokens: see above"
python3 serve/ds41/drafter_times.py /out/drafter.log >> /out/summary.txt || miss "a run of an arm is missing"
grep -hE "half of its heads|DSpark CUDA .*observed free" /out/drafter.err | sort | uniq -c | cut -c1-200 >> /out/summary.txt
agents="$BENCH"/draft/drafts.rec; from=/out/drafts.bin; [[ -s $agents ]] && from=$agents   # (agents' own drafts at 132,000 tokens and more, of another run, where the bench has them: rather than these short texts')
say "replayed: $from, $(($(stat -c %s $from) >> 20)) MiB"
CUDA_VISIBLE_DEVICES=$last timeout $((${HOLD:-900} - SECONDS - 10)) stdbuf -oL bin/ds41_dspark_test --cards 0,1,2,3 --models "$MODELS" --replay $from > /out/replay.log 2> /out/replay.err; rc=$?
say "replay rc=$rc: $(tail -1 /out/replay.log | cut -c1-160)"; [[ $rc == 0 ]] || miss "the replay (124: out of time)"
grep -hE "^  |FAIL" /out/replay.log | cut -c1-230 >> /out/summary.txt; grep -hE "columns of its experts|half of its heads" /out/replay.err | sort -u | cut -c1-200 >> /out/summary.txt
say "drafter: $([[ $bad == 0 ]] && echo "all as it should be" || echo "NOT AS IT SHOULD BE")"
exit $bad
