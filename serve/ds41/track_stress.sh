# Does a read on a track of its own (FNX_DS41_BULK_TRACK) ever stand still, or compute with another expert's weights? First without a model: two tracks on each stage's cards, thousands
# of launches in every order; and with all streams of a card in one hardware queue they have to stand still, or this provokes nothing (4 minutes). Then on one load, with experts that move: a prompt of 191 tokens
# read READS times beside two writers in two groups, each time held to the same read alone right behind it, bit for bit; the read's launches on the cards as they come, and up to
# 0.3 and 3 ms apart by chance. READS=40: about 13 minutes in all, 5 of them the load.
# PARTS: two (without a model), reads, or both.
source "${OUT:-/out}/lib.sh"
: "${READS:=40}" "${TRACK:=1}" "${STAGES:=0,1,2,3 4,5}" "${PARTS:=two reads}"
export CUDA_DEVICE_MAX_CONNECTIONS=32
bad=0
two() {   # two CARDS SECONDS [HOW]
    local log="$OUT/two-${1//,/}-${3:-as-it-is}.log" rc
    timeout 200 bin/ds41_track_test "$@" > "$log" 2>&1; rc=$?
    say "two tracks on cards $1 ${3:-as it is}: rc=$rc $(tail -1 "$log")"; grep "one after the other" "$log" >> "$OUT/summary.txt"
    return $rc
}
if [[ $PARTS == *two* ]]; then
    for cards in $STAGES; do two "$cards" 15 || bad=1; for how in cut first both; do two "$cards" 8 $how || bad=1; done; done
    two "${STAGES%% *}" 30 shared || bad=1                                                      # (the circle it is about: it has to stand still)
    for how in crowded whole-first whole; do two "${STAGES%% *}" 12 $how || true; done         # what these cards do then, for the record
    if (( bad )); then say "track_stress: NOT AS IT SHOULD BE, and no model is loaded for it"; exit 1; fi
fi
if [[ $PARTS != *reads* ]]; then say "track_stress: two tracks never stood still, and did with all streams in one hardware queue"; exit 0; fi
fast_engine; fast_load
export FNX_DS41_DRAFT_FAST=2 FNX_DS41_FETCH=1 FNX_DS41_BUSY=1 FNX_DS41_BULK_ROWS=1024 FNX_DS41_BULK_CPU_US=141,65,22.5 FNX_DS41_BULK_QUICK=7 FNX_DS41_BULK_BESIDE=4 FNX_DS41_BULK_TRACK=$TRACK
export FNX_PIPE_GROUPS=2 FNX_BDECODE_TEMP=0 FNX_BDECODE_EOS=0 FNX_BDECODE_SEED=42 FNX_BDECODE_READS=$READS FNX_MAX_CTX=65536 FNX_DS41_POOL_POSITIONS=131072
run="$H/h_lru.bin,$H/h_rust.bin>$BENCH/long/l_190.bin"
LAB_LIMIT=${LAB_LIMIT:-1500} lab stress $(( READS * 250 )) "$run" @FNX_DS41_BULK_TRACK_NAP=300 "$run" @FNX_DS41_BULK_TRACK_NAP=3000 "$run" || bad=1
grep "reads beside others\|beside it\|lanes_decode moves\|busy" "$OUT/stress.log" | cut -c1-330 >> "$OUT/summary.txt"
[[ $(grep -c "reads beside others.* 0 left other bits$" "$OUT/stress.log") == 3 ]] || bad=1
grep -q "lanes_decode moves" "$OUT/stress.log" || { say "no expert moved: nothing was held up"; bad=1; }
grep -h "timed out\|a track of its own" "$OUT/stress.err" | sort | uniq -c | cut -c1-260 >> "$OUT/summary.txt"
(( bad )) && say "track_stress: NOT AS IT SHOULD BE" || say "track_stress: nothing stood still, and every read left the bits it leaves alone"
exit $bad
