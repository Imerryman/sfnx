#!/bin/bash
# ds41 WP9d: inside remote.sh --kind gpu on pair3; build bin/fnx_run first.
set -euo pipefail
export FNX_DS41_COLD=copy FNX_DS41_BACKING=sync
unset FNX_DS41_RANGE_CUT FNX_DS41_RANGE_ONE
# Both fixtures use all attention groups and FF blocks on one card per layer:
# splitting changes no projection or reduction order. Check every residual byte.
FNX_DS41_RANGE_ONE=1 bash tools/ds41_engine_check.sh range ref/ds41_intervals.bin out/wp9d-one 29 > out/wp9d-one.log 2>&1
tail -5 out/wp9d-one.log
FNX_DS41_RANGE_CUT=27 bash tools/ds41_engine_check.sh range ref/ds41_intervals.bin out/wp9d-split 29 > out/wp9d-split.log 2>&1
tail -5 out/wp9d-split.log
count=0
for reference in out/wp9d-one-l*-p*.bin; do
    cmp "$reference" "${reference/wp9d-one/wp9d-split}"
    count=$((count+1))
done
[ "$count" -eq 3016 ] # 104 tokens x 29 layers
python3 tools/ds41_dump_compare.py out/wp9d-one out/wp9d-split --hi 29 --positions "$(seq -s, 0 103)" --rtol 0
printf 'ds41_stage_check: %d residual records byte-identical (one card vs 1+1, cut 27, layers [0,29))\n' "$count"
