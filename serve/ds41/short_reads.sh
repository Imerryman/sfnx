# An agent's short reads under other settings of the bulk read, on one load: reads of 48 to 1,100 tokens behind 118,000 of a conversation, each in every arm from the same state with the same experts, REPS times
# (hold.sh ... FNX_STAGES=0-3:0-20,4-7:20-40 FNX_DSPARK_DEVICE=4). Nobody writes beside them. ARMS: NAME=VALUE+NAME=VALUE, a value's commas as colons; the first is what the others are held against. Its times are the
# lines "turns N: ROWS rows at HELD, ms: a a | b b | c c; KL: ..", an arm between two bars. 9 minutes with the load.
# The arms here are Astra's B2 and B3 of 2026-12-24 (settings alone): the short reads' prices up to 1,024 rows a chunk instead of 512, and the CPU's part in pieces of 32 experts instead of 8.
source /out/lib.sh
fast_engine; fast_load
unset FNX_CPU_POOL_MIX   # as it is served
P=FNX_DS41_BULK_CPU_US=141:65:22.5 B=FNX_DS41_BULK_BESIDE
: "${ARMS:=$P:512+$B=8,$P:1024+$B=8,$P:512+$B=32}" "${REPS:=4}"
export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=262144 FNX_DS41_ADAPT_RESET=1 FNX_DS41_BULK_AT_ONCE=1 FNX_DS41_BULK_COPY=1 FNX_DS41_BULK_QUICK=7 FNX_DS41_BULK_BESIDE=8 FNX_DS41_BULK_BESIDE_FROM=256 FNX_DS41_BULK_TIMING=0 FNX_TURNS_FORCED=8
{ echo "0 118000"; at=118032; for n in 48 96 128 190 240 512 540 640 768 960 1024 1100; do echo "$at $((at + n))"; at=$((at + n + 32)); done; } > /out/short.cuts
# Behind them the first arm twice more with every layer's times written down (its lines "ds41 bulk chunk" and "ds41 bulk layer" in short.err): that costs time itself, so these reads are compared with nothing.
LAB_LIMIT=780 lab short 96 @FNX_TURNS_TABLE=/out/short.txt "turns=/bench/turns/a.bin,/out/short.cuts,$REPS,$ARMS" @FNX_TURNS_TABLE=/out/layers.txt @FNX_DS41_BULK_TIMING=2 "turns=/bench/turns/a.bin,/out/short.cuts,2,${ARMS%%,*}"
grep "^turns" /out/short.log | cut -c1-600 >> /out/summary.txt
