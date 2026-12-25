# The card time of FNX_DS41_DRAFT_CARDS (src/ds41_draft_cards.hpp, docs/ds41-speed.md): the drafter's head and chain over the last stage's four cards. Eight cards, one load, 10 minutes (limit 660 s).
#   ds41_dspark_test --cards over cards 4 to 7: one card's drafts against the four's, bit for bit: with a made-up head, words that are level on both sides of the cards' borders, cards that are busy with something else or
#   never come; and with the model's own head, on rows that the drafter's blocks left in real windows (INPUTS, a recording of prose, thinking, code and an agent). What the five comparisons take is measured there;
#   off / on / on / off: a story, a thinking stream with a temperature, two writers of code, three streams of all kinds. The same tokens in every arm. Experts stay where the load put them.
# LIMIT_MS: how much shorter a draft for two streams has to be (0.7). It ends with 0 only if every test passed, every stream wrote the same and the draft is that much shorter.
source /out/lib.sh
bad=0; miss() { say "NOT AS IT SHOULD BE: $*"; bad=1; }
IFS=, read -ra C <<< "$CUDA_VISIBLE_DEVICES"; last=$(IFS=,; echo "${C[*]:4:4}"); [[ -n $last ]] || last=$CUDA_VISIBLE_DEVICES
INPUTS=/bench/draft/inputs.bin
[[ -z ${REHEARSAL:-} ]] || LIMIT_MS=0   # (the stand-in's drafts all take the same)
CUDA_VISIBLE_DEVICES=$last timeout 120 bin/ds41_dspark_test --cards 0,1,2,3 > /out/made-up.log 2>&1; a=$?
CUDA_VISIBLE_DEVICES=$last timeout 200 bin/ds41_dspark_test --cards 0,1,2,3 --models "$MODELS" --inputs $INPUTS > /out/own.log 2>&1; b=$?
say "cards rc=$((a + b)): $(tail -1 /out/made-up.log | cut -c1-120); $(tail -1 /out/own.log | cut -c1-120)"
grep -hE "^  |FAIL" /out/made-up.log /out/own.log | head -60 | cut -c1-230 >> /out/summary.txt
[[ $((a + b)) == 0 ]] || { miss "the drafts over four cards against one card's: no lab with them"; exit 1; }
fast_engine; fast_load
export FNX_DS41_ADAPT=0 FNX_DS41_ADAPT_RESET=1 FNX_BDECODE_IDS=1 FNX_BDECODE_TIMES=1 FNX_DS41_FETCH=1 FNX_DS41_DRAFT_FAST=2 FNX_DS41_DRAFT_AHEAD=1
export FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1 FNX_DS41_DRAFT_CARDS=1
export FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1
S=$H/h_story.bin T=$H/h_think.bin P=$H/h_lru.bin,$H/h_rust.bin
Q="$S @FNX_BDECODE_TEMP=0.6 $T @FNX_BDECODE_TEMP=0 $P $T,$S,$H/h_rust.bin"
off=@FNX_DS41_DRAFT_CARDS=0 on=@FNX_DS41_DRAFT_CARDS=1
runs="$off $Q $on $Q $Q $off $Q"
LAB_LIMIT=$((${HOLD:-650} - SECONDS - 15)) lab draft 192 $runs; rc=$?
[[ $rc == 0 ]] || miss "the lab ended with $rc (124: out of time)"
python3 serve/ds41/draft_times.py /out/draft.log FNX_DS41_DRAFT_CARDS 2:-${LIMIT_MS:-0.7} >> /out/summary.txt || miss "the table of times, or a draft for two streams that is not ${LIMIT_MS:-0.7} ms shorter"
python3 serve/ds41/same_tokens.py /out/draft.log 192 $runs >> /out/summary.txt || miss "the lab's runs: what of them stands above"
say "draft_cards: $([[ $bad == 0 ]] && echo "all as it should be" || echo "NOT AS IT SHOULD BE")"
exit $bad
