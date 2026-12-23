# The gate for a change of how DeepSeek's prompts are read; read_gate.py has the rules, and the worst of its verdicts is the exit code. Every place is read in every arm from the
# same state, and 32 tokens of the conversation follow each read: the model's own reply. The arms: every cold expert on the cards; the engine as it is set; the same with some experts
# elsewhere; the same on the lane as it got there, no state put back; in decode windows; a sum rounded otherwise; and CHANGE, as an arm of `turns=` has it (NAME=VALUE+NAME=VALUE, a
# value's commas as colons), or several with commas between. The places: 28 turns of an agent behind 133,000 tokens, some 190 rows each; then, without the two arms that take longest,
# nine reads of 450 rows there and thirteen of 1,000 to 9,000 behind 58,000 and 98,000. Last and only for the record six in the middle of a file. One load, 24 minutes.
source /out/lib.sh
fast_engine; fast_load
: "${CHANGE:=FNX_DS41_BULK_CPU_US=141:65:22.5+FNX_DS41_BULK_QUICK=7}"   # what is served: these prices end at 512 rows a chunk. 141:65:22.5:8192 asks whether they may go on
export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=262144 FNX_DS41_ADAPT_RESET=1 FNX_DS41_BULK_TIMING=2 FNX_DS41_BULK_PICKS=/out/picks.bin FNX_TURNS_FORCED=32
T=/bench/turns
ARMS=FNX_DS41_BULK_COPY=2,-,moved,direct,FNX_DS41_BULK_LEAST=4096,FNX_DS41_BULK_SUM32=1,$CHANGE
LONG=FNX_DS41_BULK_COPY=2,-,moved,FNX_DS41_BULK_SUM32=1,$CHANGE
cuts() { python3 serve/ds41/reply_cuts.py "$T/$2.bin" "${@:3}" > "/out/$1.cuts" || say "no cuts $1: rc=2"; }   # NAME FILE FIRST [LAST [TOGETHER]]
cuts turns_a a 24; cuts turns_b b 25; cuts pairs a 24 43 2; cuts long_a a 7 12; cuts long_b b 17 25
{ echo "0 123960"; at=124002; for n in 190 540 1500 190 540 540; do echo "$at $((at + n))"; at=$((at + n + 42)); done; } > /out/code.cuts
LAB_LIMIT=${LAB_LIMIT:-1650} lab gate 96 @FNX_TURNS_TABLE=/out/turns.txt "turns=$T/a.bin,/out/turns_a.cuts,1,$ARMS" "turns=$T/b.bin,/out/turns_b.cuts,1,$ARMS" \
    @FNX_TURNS_TABLE=/out/long.txt "turns=$T/a.bin,/out/pairs.cuts,1,$LONG" "turns=$T/a.bin,/out/long_a.cuts,1,$LONG" "turns=$T/b.bin,/out/long_b.cuts,1,$LONG" \
    @FNX_TURNS_TABLE=/out/rest.txt "turns=$T/a.bin,/out/code.cuts,1,$ARMS"; ran=$?
grep "^turns arm\|FAILED" /out/gate.log | cut -c1-900 >> /out/summary.txt
worst=0
(( ran == 0 )) || { say "THE GATE IS VOID: the lab's rc=$ran"; worst=3; }
for t in turns long; do
    [[ $t == turns ]] && runs=2 arms=$ARMS || runs=3 arms=$LONG
    also=(); [[ $t == turns && -s /out/rest.txt ]] && also=(--also /out/rest.txt)
    python3 serve/ds41/read_gate.py "/out/$t.txt" --arms="$arms" --runs $runs "${also[@]}" > "/out/$t.out" 2>&1; rc=$?
    (( rc > worst )) && worst=$rc
    cat "/out/$t.out" >> /out/summary.txt
done
exit $worst
