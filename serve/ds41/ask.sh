#!/usr/bin/env bash
# The way to the CPU pool and back, without a model, three minutes. The requests behind one release (FNX_DS41_ONE_FENCE): a host thread takes each the moment its number shows, and every byte has to be there.
# 1. ds41_kern_test first: the first requests of thousands of new mailboxes, on every card at once, FIRST seconds (2) for each of 16 cases: as served and behind one fence, with copies beside them, and launched
#    right behind the upload of the router's weights or after it. "In parts" is the request's fault; "other than the second" is the upload's, and only allowed where nobody waited for it.
# 2. both stages side by side: the router alone (ds41_kern_test order: three forms, 20,400 requests at each of four row counts, with the time from a launch to the number), and the layer shared by a stage's cards
#    (ds41_share_test N fence), with its first card asking and with its last (FNX_DS41_ASK_NARROW); then the pool's answer in two parts and in one (ds41_answer_test, FNX_DS41_ANSWER_SUM).
source /out/lib.sh
bad=0; IFS=, read -ra C <<< "$CUDA_VISIBLE_DEVICES"
if [[ ${FIRST:-2} != 0 ]]; then
    for i in "${!C[@]}"; do { CUDA_VISIBLE_DEVICES=${C[i]} timeout 100 bin/ds41_kern_test first ${FIRST:-2} > /out/first$i.log 2>&1; echo $? > /out/first$i.rc; } & done; wait
    for i in "${!C[@]}"; do [[ $(< /out/first$i.rc) == 0 ]] && grep -q "ds41_kern_test: .* 0 failed" /out/first$i.log || { bad=1; say "first requests, card ${C[i]}: rc=$(< /out/first$i.rc)"; }; done
    grep -h "FAIL\|terminate\|what()" /out/first*.log | sort | uniq -c | cut -c1-240 >> /out/summary.txt
    cat /out/first*.log | awk '/  first requests: /{split($0, a, "  +"); n = split($0, b, " of new mailboxes; in parts "); m = split(b[1], c, " "); split(b[2], d, ", other than the second "); k = substr($0, 19, 76); if (!(k in s)) o[++w] = k; s[k] += c[m]; p[k] += d[1]; e[k] += d[2]}
        END {for (i = 1; i <= w; ++i) printf "first requests: %s %7d; in parts %d, other than the second %d\n", o[i], s[o[i]], p[o[i]], e[o[i]]}' >> /out/summary.txt
fi
stage() {
    local v=("${C[@]:$1 * 4:4}") a b d; [[ ${#v[@]} -gt 1 ]] || return 0
    CUDA_VISIBLE_DEVICES=${v[0]} timeout 170 bin/ds41_kern_test order > /out/order$1.log 2>&1; a=$?
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${v[*]}") timeout 170 bin/ds41_share_test ${#v[@]} fence > /out/fence$1.log 2>&1; b=$?
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${v[*]}") timeout 100 bin/ds41_answer_test > /out/answer$1.log 2>&1; d=$?
    echo "$a $b $d" > /out/stage$1.rc
    [[ $a == 0 && $b == 0 && $d == 0 ]] && grep -q "ds41_answer_test: PASS" /out/answer$1.log && grep -qE "[1-9][0-9]* checks, 0 failed" /out/order$1.log && grep -q "ds41_share_test: PASS" /out/fence$1.log
}
stage 0 & x=$!; stage 1 & y=$!
for s in 0 1; do
    p=x; [[ $s == 1 ]] && p=y; wait ${!p} || bad=1
    [[ -e /out/stage$s.rc ]] || continue
    grep -E "requests|checks|asking the CPU|rows|T=" /out/order$s.log /out/fence$s.log /out/answer$s.log | sed 's#^/out/##' | cut -c1-200 >> /out/summary.txt
    say "stage $s: router alone, shared layer, answer: rc=$(< /out/stage$s.rc)"
done
say "ask: $([[ $bad == 0 ]] && echo "all as it should be" || echo "NOT AS IT SHOULD BE")"
exit $bad
