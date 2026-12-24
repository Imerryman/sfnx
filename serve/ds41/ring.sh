#!/usr/bin/env bash
# The sums between the cards alone, in a minute: today's words against the rounded ones (ds41_ring_test N quads, FNX_DS41_SUM_QUADS), each stage's cards by themselves. Its bits against the host's, how far off a sum is, and us a sum
# at 1 to 32 rows. A table at the end: mode 4 is served (pairs, the witness apart), mode 6 the rounded one. LATE=1: the whole test, with cards that come late or never, both stages side by side, in three minutes.
source /out/lib.sh
bad=0; IFS=, read -ra C <<< "$CUDA_VISIBLE_DEVICES"
stage() {
    local v=("${C[@]:$1 * 4:4}")
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${v[*]}") timeout 250 bin/ds41_ring_test ${#v[@]} $([[ ${LATE:-0} == 1 ]] || echo quads) > /out/ring$1.log 2>&1; echo $? > /out/ring$1.rc
}
for ((s = 0; s * 4 < ${#C[@]}; ++s)); do if [[ ${LATE:-0} == 1 ]]; then stage $s & else stage $s; fi; done; wait
for ((s = 0; s * 4 < ${#C[@]}; ++s)); do
    grep -vE "four sums, buffer reuse" /out/ring$s.log | cut -c1-240 >> /out/summary.txt
    say "stage $s: rc=$(< /out/ring$s.rc)"; [[ $(< /out/ring$s.rc) == 0 ]] && grep -q "ds41_ring_test: PASS" /out/ring$s.log || bad=1
done
say "ring: $([[ $bad == 0 ]] && echo "all as it should be" || echo "NOT AS IT SHOULD BE")"
exit $bad
