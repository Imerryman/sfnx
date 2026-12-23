# What short reads behind a long conversation are worth, and the gate for a change of them; read_gate.py has the rules, and its verdict is the exit code. Every place is read
# in every arm from the same state, and 32 tokens of the conversation follow each read. The arms: every cold expert on the cards; the engine as it is set; the same with some
# experts elsewhere; the same on the lane as it got there, no state put back; in decode windows; a sum rounded otherwise; and CHANGE, as an arm of `turns=` has it
# (NAME=VALUE+NAME=VALUE, a value's commas as colons), or several with commas between. The places: 17 in the middle of code behind 124,000 tokens, 4 behind 48,000, then 30
# turn starts behind 133,000. Where the first two arms are farthest apart all the lane holds is read anew as well. One load, some 27 minutes; what comes first matters most.
source /out/lib.sh
fast_engine; fast_load
: "${CHANGE:=FNX_DS41_BULK_CPU_US=141:65:22.5:8192+FNX_DS41_BULK_QUICK=7}"
export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=262144 FNX_DS41_ADAPT_RESET=1 FNX_DS41_BULK_TIMING=2 FNX_DS41_BULK_PICKS=/out/picks.bin
export FNX_TURNS_FORCED=32 FNX_TURNS_TABLE=/out/gate.txt
T=/bench/turns ARMS=FNX_DS41_BULK_COPY=2,-,moved,direct,FNX_DS41_BULK_LEAST=4096,FNX_DS41_BULK_SUM32=1,$CHANGE
{ echo "0 123960"; at=124002; for n in 190 540 1500 190 540 540 1500 190 540 540 1500 190 540 540 1500 190 540; do echo "$at $((at + n))"; at=$((at + n + 42)); done; } > /out/code.cuts
printf '%s\n' "0 47960" "48002 50302" "50304 52604" "52606 54906" "54908 57208" > /out/mid.cuts
LAB_LIMIT=${LAB_LIMIT:-1650} lab gate 96 @FNX_TURNS_FRESH=1 "turns=$T/a.bin,/out/code.cuts,1,$ARMS" @FNX_TURNS_FRESH=2 "turns=$T/a.bin,/out/mid.cuts,1,$ARMS" \
    @FNX_TURNS_FRESH=0 "turns=$T/a.bin,$T/a.cuts,1,$ARMS" "turns=$T/b.bin,$T/b.cuts,1,$ARMS"
grep "^turns fresh\|changed places\|^turns arm\|FAILED" /out/gate.log | cut -c1-900 >> /out/summary.txt
python3 serve/ds41/read_gate.py /out/gate.txt > /out/gate.out 2>&1; rc=$?
cat /out/gate.out >> /out/summary.txt
exit $rc
