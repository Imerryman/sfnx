# An agent's short reads at 133,000 tokens: its conversation (bench/turns, from turn_ids.py) replayed as it was served, each turn's read once in every one of
# ARMS, from the same place with the same experts; four reads of 2,300 rows at 48,000 tokens the same way; a long read a chunk at a time and two at once. The
# first arm reads in decode windows: the logits behind the others' reads are held against its. One load, and what that is to take (FNX_STAGES,
# FNX_DS41_ADAPT_BACKED, the draft's cards) goes to hold.sh. The picks are written down first. 20 minutes.
source /out/lib.sh
fast_engine; fast_load
: "${ARMS:=FNX_DS41_BULK_LEAST=4096,-,FNX_DS41_BULK_QUICK=7,FNX_DS41_BULK_CPU_US=141:65:22.5,FNX_DS41_BULK_CPU_US=141:65:22.5+FNX_DS41_BULK_QUICK=7}"   # (a value's commas as colons)
export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=262144 FNX_DS41_BULK_AT_ONCE=2 FNX_DS41_ADAPT_RESET=1 FNX_BDECODE_IDS=1
T=/bench/turns L=/bench/long
LAB_LIMIT=${LAB_LIMIT:-1500} lab turns 96 @FNX_DS41_BULK_AT_ONCE=1 @FNX_DS41_BULK_TIMING=1 \
    @FNX_DS41_BULK_PICKS=/out/picks.bin @FNX_DS41_ROUTE_LOG=/out/routes.txt turns=$T/a.bin,$T/a.cuts,1,- @FNX_DS41_BULK_PICKS= @FNX_DS41_ROUTE_LOG= \
    @FNX_DS41_BULK_TIMING=2 "turns=$T/a.bin,$T/a.cuts,1,$ARMS" "turns=$T/a.bin,$T/mid.cuts,1,$ARMS" \
    @FNX_DS41_BULK_TIMING=1 $L/l_64k.bin @FNX_DS41_BULK_AT_ONCE=2 $L/l_64k.bin; rc=$?
grep "^turns\|FAILED" /out/turns.log | cut -c1-300 >> /out/summary.txt
grep "ds41 bulk:" /out/turns.err | grep -v "prompts of" | cut -c1-200 | tail -4 >> /out/summary.txt
exit $rc
