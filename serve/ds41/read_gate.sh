# The gate for a change of how prompts are read. CHANGE: its settings, as an arm of `turns=` has them (NAME=VALUE+NAME=VALUE, a value's commas as colons), or
# several with commas between. 30 turn starts of two agents' conversations at 133,000 tokens and 22 longer reads at 48,000 (2,300, 1,500 and 540 rows), each once with
# every cold expert on the cards, once as the engine is set, once so with some experts elsewhere, and once in every change; then 32 tokens of the conversation.
# read_gate.py has the rules and the verdict, which is the exit code. One load, some 15 minutes.
source /out/lib.sh
fast_engine; fast_load
: "${CHANGE:=FNX_DS41_BULK_CPU_US=141:65:22.5+FNX_DS41_BULK_QUICK=7}"
export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=262144 FNX_DS41_ADAPT_RESET=1 FNX_TURNS_FORCED=32 FNX_TURNS_TABLE=/out/gate.txt
T=/bench/turns ARMS=FNX_DS41_BULK_COPY=2,-,moved,$CHANGE
{ echo "0 48000"; at=48002; for n in 2300 1500 540 2300 1500 540 540 2300 2300 1500 540 540 2300 2300 1500 540 2300 1500 540 2300 1500 540; do echo "$at $((at + n))"; at=$((at + n + 42)); done; } > /out/long.cuts
LAB_LIMIT=${LAB_LIMIT:-1500} lab gate 96 "turns=$T/a.bin,$T/a.cuts,1,$ARMS" "turns=$T/b.bin,$T/b.cuts,1,$ARMS" "turns=$T/a.bin,/out/long.cuts,1,$ARMS"
grep "^turns arm\|changed places\|FAILED" /out/gate.log | cut -c1-260 >> /out/summary.txt
python3 serve/ds41/read_gate.py /out/gate.txt > /out/gate.out 2>&1; rc=$?
cat /out/gate.out >> /out/summary.txt
exit $rc
