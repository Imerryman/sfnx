# The first thing asked of a cut on eight cards: one writer and two, with the phase counters (hold.sh ... FNX_STAGES=0-3:0-23,4-7:23-40 FNX_DSPARK_DEVICE=4).
# Two streams that only write should fill both stages, and FNX_DS41_NEXT_FIRST, turn about, should show where the second one is the full one. The model of
# 2026-12-23 for two that write code: cut 23, 141 tok/s without and 157 with it. Stage 0's pass with two groups may be 3 ms longer than alone. 9 minutes.
# FNX_BDECODE_TIMES: every window's rows and time, from which row_prices.py makes the planner's FNX_DS41_BATCH_VERIFY_MS for this cut.
source /out/lib.sh
fast_engine; fast_load
unset FNX_CPU_POOL_MIX   # not proven yet
export FNX_BDECODE_IDS=1 FNX_BDECODE_TIMES=1 FNX_MAX_CTX=65536 FNX_DS41_POOL_POSITIONS=65536 FNX_DS41_ADAPT_RESET=1 FNX_DS41_PHASE_TIMING=1 FNX_DS41_CPU_TRACE_CALLS=4096 FNX_DS41_GRAPH_BY_ROWS=${GRAPHS:-1}
h() { local r=""; for x in "$@"; do r="$r,$H/h_$x.bin"; done; echo "${r#,}"; }
ONE="$(h lru) $(h rust) $(h review) $(h plan)" TWO="$(h lru rust) $(h review plan)" OFF=@FNX_DS41_NEXT_FIRST=0 ON=@FNX_DS41_NEXT_FIRST=1
LAB_LIMIT=800 lab writers 160 $ONE $TWO @FNX_PIPE_GROUPS=2 $OFF $TWO $ON $TWO $TWO $OFF $TWO @FNX_PIPE_GROUPS=1 $ONE
grep -h "overall\|every lane in, a window" /out/writers.log | cut -c1-260 >> /out/summary.txt
grep -hE "ds41_verify_(host|device)_v1|ds41_phase_(cpu|gpu)_v1" /out/writers.err | cut -c1-330 > /out/writers.phases
grep -hE "budget: card|peer stores|loaded in" /out/writers.err | cut -c1-260 >> /out/summary.txt
