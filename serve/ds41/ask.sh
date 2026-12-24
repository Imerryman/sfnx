#!/usr/bin/env bash
# The requests to the CPU pool behind one release (FNX_DS41_ONE_FENCE), without a model, two minutes: a host thread takes each the moment its number shows, and every byte has to be there. The router alone on two
# cards (ds41_kern_test order: three forms, 20,400 requests at each of four row counts, with the time from a launch to the number), and the layer shared by a stage's cards (ds41_share_test N fence).
source /out/lib.sh
bad=0; IFS=, read -ra C <<< "$CUDA_VISIBLE_DEVICES"
for s in 0 1; do
    v=("${C[@]:s * 4:4}"); [[ ${#v[@]} -gt 1 ]] || continue
    CUDA_VISIBLE_DEVICES=${v[0]} timeout 170 bin/ds41_kern_test order > /out/order$s.log 2>&1; a=$?
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${v[*]}") timeout 170 bin/ds41_share_test ${#v[@]} fence > /out/fence$s.log 2>&1; b=$?
    grep -E "requests|checks" /out/order$s.log /out/fence$s.log | sed 's#^/out/##' | cut -c1-200 >> /out/summary.txt
    say "stage $s: router alone rc=$a, shared layer rc=$b"
    [[ $a == 0 && $b == 0 ]] && grep -qE "[1-9][0-9]* checks, 0 failed" /out/order$s.log && grep -q "ds41_share_test: PASS" /out/fence$s.log || bad=1
done
say "ask: $([[ $bad == 0 ]] && echo "all as it should be" || echo "NOT AS IT SHOULD BE")"
exit $bad
