#!/usr/bin/env bash
# (BUSY=1: while the RAM is read as fast as it goes) How fast the CPU pool's answer reaches a stage's cards, and whether it arrives whole: bin/ds41_answer_test, a minute, no model. Each stage's cards by themselves, those behind one switch side by side
source /out/lib.sh
bad=0
IFS=, read -ra C <<< "$CUDA_VISIBLE_DEVICES"
by_bus() {   # the cards in the order of the bus
    local x; command -v nvidia-smi > /dev/null || { (IFS=,; echo "$*"); return; }
    for x; do echo "$(nvidia-smi -i "$x" --query-gpu=pci.bus_id --format=csv,noheader) $x"; done | sort | awk '{print $2}' | paste -sd,
}
for s in 0 1; do
    cards=$(by_bus "${C[@]:$((4 * s)):4}")
    CUDA_VISIBLE_DEVICES=$cards timeout 150 bin/ds41_answer_test ${BUSY:+busy} > /out/answer$s.log 2>&1; rc=$?
    cat /out/answer$s.log >> /out/summary.txt
    say "stage $s: rc=$rc"
    [[ $rc == 0 ]] && grep -qE "_test: PASS \([1-9][0-9]* checks\)" /out/answer$s.log || bad=1
done
say "answer: $([[ $bad == 0 ]] && echo "all as it should be" || echo "NOT AS IT SHOULD BE")"
exit $bad
