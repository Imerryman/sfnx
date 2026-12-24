# The sums between the cards alone, in a minute: today's words against the rounded ones (ds41_ring_test N quads, FNX_DS41_SUM_QUADS), each stage's cards by themselves. Its bits against the host's, how far off a sum is, and us a sum
# at 1 to 32 rows. A table at the end: mode 4 is served (pairs, the witness apart), mode 6 the rounded one.
source /out/lib.sh
bad=0; IFS=, read -ra C <<< "$CUDA_VISIBLE_DEVICES"
for ((s = 0; s * 4 < ${#C[@]}; ++s)); do
    v=("${C[@]:s * 4:4}")
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${v[*]}") timeout 150 bin/ds41_ring_test ${#v[@]} quads > /out/ring$s.log 2>&1; rc=$?
    grep -vE "four sums, buffer reuse" /out/ring$s.log | cut -c1-200 >> /out/summary.txt
    say "stage $s: rc=$rc"; [[ $rc == 0 ]] && grep -q "ds41_ring_test: PASS" /out/ring$s.log || bad=1
done
say "ring: $([[ $bad == 0 ]] && echo "all as it should be" || echo "NOT AS IT SHOULD BE")"
exit $bad
