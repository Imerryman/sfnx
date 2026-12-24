#!/bin/bash
# ds41 WP6b: inside remote.sh --kind gpu (12 GiB). One real layer on pair3.
set -euo pipefail
mkdir -p out
bin/ds41_pool_bounds_test
bin/tier_test cut ref/ds41_intervals.bin 33 1 out/wp6b-prompt.bin out/wp6b-cont.lgr
export FNX_DS41_RESIDENT_MAX=64 FNX_DS41_DROP_LOADED=1
# Copy is the numerical baseline. The arena fills from the same read-only mappings.
FNX_DS41_COLD=copy FNX_DS41_BACKING=sync bash tools/ds41_engine_check.sh range out/wp6b-prompt.bin out/wp6b-copy 1 > out/wp6b-copy.log 2>&1
FNX_CPU_POOL=1 FNX_DS41_COLD=pool FNX_CPU_POOL_NODES=1,1 FNX_CPU_POOL_THREADS=4 FNX_TIER_ADMIT=0 bash tools/ds41_engine_check.sh range out/wp6b-prompt.bin out/wp6b-pool 1 > out/wp6b-pool.log 2>&1
# Margin one and no additive barrier force admission between the three windows. This checks arena extraction,
# VRAM writeback, slot changes, and subsequent GPU + CPU use of those changed tables.
FNX_CPU_POOL=1 FNX_DS41_COLD=pool FNX_CPU_POOL_NODES=1,1 FNX_CPU_POOL_THREADS=4 FNX_TIER_MARGIN=1 FNX_TIER_PLUS=0 bash tools/ds41_engine_check.sh range out/wp6b-prompt.bin out/wp6b-swap 1 > out/wp6b-swap.log 2>&1
grep 'VRAM writeback' out/wp6b-swap.log
grep 'L0 hit=' out/wp6b-pool.log
if grep -q 'L0 hit=100.000%' out/wp6b-pool.log; then echo 'FAIL: fixed-pool run made no cold call'; exit 1; fi
# WP7's MXFP4/int8 end-to-end relative-L2 bar is 0.03 (tools/ds41_kern_test.cu).
python3 tools/ds41_dump_compare.py out/wp6b-copy out/wp6b-pool --hi 1 --positions 0,1,15,16,31,32 --rtol 0.03
python3 tools/ds41_dump_compare.py out/wp6b-copy out/wp6b-swap --hi 1 --positions 0,1,15,16,31,32 --rtol 0.03
cat out/wp6b-pool.log out/wp6b-swap.log | tail -25
