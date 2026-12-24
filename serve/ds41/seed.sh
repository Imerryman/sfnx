# The card time of FNX_DS41_SEED_BEHIND (docs/ds41-speed.md): a window's results before the drafter's seed. Eight cards, one load, 9 minutes (limit 600 s).
#   ds41_dspark_test --placement: who comes after a seed that is held back, on two cards, without a model;
#   off / on / on / off: a story, a thinking stream with a temperature, two writers of code, three streams of all kinds. The same tokens in every arm, and what a window, its check and its
#   draft take. Experts stay where the load put them.
# It ends with 0 only if the test passed, every run came and every stream wrote the same. What is won is for seed_times.py's table to say, not for the end.
# h_*.bin: serve/ds41/held_prompts.py.
source /out/lib.sh
bad=0; miss() { say "NOT AS IT SHOULD BE: $*"; bad=1; }
IFS=, read -ra C <<< "$CUDA_VISIBLE_DEVICES"
CUDA_VISIBLE_DEVICES=${C[4]:-0},${C[0]} timeout 150 bin/ds41_dspark_test --placement 0 1 > /out/placement.log 2>&1; rc=$?
say "placement rc=$rc: $(tail -1 /out/placement.log | cut -c1-160)"
[[ $rc == 0 ]] || { grep FAIL /out/placement.log | head -12 | cut -c1-200 >> /out/summary.txt; miss "the test of who waits for the seed: no lab with a seed that nobody may wait for"; exit 1; }
fast_engine; fast_load
export FNX_DS41_ADAPT=0 FNX_DS41_ADAPT_RESET=1 FNX_BDECODE_IDS=1 FNX_BDECODE_TIMES=1 FNX_DS41_FETCH=1 FNX_DS41_DRAFT_FAST=2 FNX_DS41_DRAFT_AHEAD=1
export FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1
export FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1
S=$H/h_story.bin T=$H/h_think.bin P=$H/h_lru.bin,$H/h_rust.bin
Q="$S @FNX_BDECODE_TEMP=0.6 $T @FNX_BDECODE_TEMP=0 $P $T,$S,$H/h_rust.bin"
off=@FNX_DS41_SEED_BEHIND=0 on=@FNX_DS41_SEED_BEHIND=1
runs="$off $Q $on $Q $Q $off $Q"
LAB_LIMIT=$((${HOLD:-590} - SECONDS - 15)) lab seed 192 $runs; rc=$?
[[ $rc == 0 ]] || miss "the lab ended with $rc (124: out of time)"
python3 serve/ds41/seed_times.py /out/seed.log >> /out/summary.txt || miss "the table of times"
python3 serve/ds41/same_tokens.py /out/seed.log 192 $runs >> /out/summary.txt || miss "the lab's runs: what of them stands above"
say "seed: $([[ $bad == 0 ]] && echo "all as it should be" || echo "NOT AS IT SHOULD BE")"
exit $bad
