#!/usr/bin/env bash
# Three pieces of a window without a model, five minutes on eight cards (limit 420 s):
#   ds41_answer_ring_test on each stage's four cards: the CPU's answer in the ring's sum (FNX_DS41_ANSWER_SHARE), every byte as without it, an answer that is refused, one that never comes;
#   ds41_mxs_test on the first and the last card of the first stage: the routed experts, among them only the sums that are there (FNX_DS41_LIVE_SUMS) and a lone row's h in registers (FNX_DS41_DOWN_REGS);
#   ds41_dspark_test --cards on the second stage's four: drafts in one piece and in two halves with more queued behind them (FNX_DS41_NEXT_BEHIND) against one card's.
# It ends with 0 only if all of them passed. The figures stand in summary.txt; what they have to be is not judged here.
source /out/lib.sh
bad=0; IFS=, read -ra C <<< "$CUDA_VISIBLE_DEVICES"
[[ ${#C[@]} == 8 ]] || { say "eight cards, not ${#C[@]}"; exit 2; }
one=$(IFS=,; echo "${C[*]:0:4}") two=$(IFS=,; echo "${C[*]:4:4}")
t() { local n=$1 v=$2 most=$3; shift 3; CUDA_VISIBLE_DEVICES=$v timeout $most "$@" > /out/$n.log 2>&1; echo $? > /out/$n.rc; say "$n rc=$(< /out/$n.rc): $(tail -1 /out/$n.log | cut -c1-150)"; }
{ t answer0 "$one" 120 bin/ds41_answer_ring_test
  t mxs0 "${C[0]}" 280 bin/ds41_mxs_test & t mxs3 "${C[3]}" 280 bin/ds41_mxs_test & wait; } &
{ t answer1 "$two" 120 bin/ds41_answer_ring_test
  t drafts "$two" 200 bin/ds41_dspark_test --cards 0,1,2,3; } &
wait
for n in answer0 answer1 mxs0 mxs3 drafts; do
    [[ -e /out/$n.rc && $(< /out/$n.rc) == 0 ]] || { bad=1; say "NOT AS IT SHOULD BE: $n"; }
    grep -hE "FAIL|error" /out/$n.log | sort | uniq -c | head -12 | cut -c1-230 >> /out/summary.txt
done
grep -q "ds41_answer_ring_test: PASS" /out/answer0.log && grep -q "ds41_answer_ring_test: PASS" /out/answer1.log || { bad=1; say "NOT AS IT SHOULD BE: the answer in the ring has no verdict"; }
for n in answer0 answer1; do grep -hE "  T=|us, median|an answer|bytes" /out/$n.log | sed "s/^/$n /" | cut -c1-200 >> /out/summary.txt; done
for n in mxs0 mxs3; do grep -h "only the sums that are there" /out/$n.log | sed "s/^/$n /" | cut -c1-260 >> /out/summary.txt; done
say "pieces: $([[ $bad == 0 ]] && echo "all as it should be" || echo "NOT AS IT SHOULD BE")"
exit $bad
