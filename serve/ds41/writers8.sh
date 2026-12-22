# The first thing asked of a cut on eight cards: one writer and two, with the phase counters (hold.sh ... FNX_STAGES=0-3:0-23,4-7:23-40 FNX_DSPARK_DEVICE=4).
# Two streams that only write should fill both stages; stage 0's pass with two groups should be less than 1.5 ms longer than alone. 9 minutes with the load.
source /out/lib.sh
fast_engine; fast_load
unset FNX_CPU_POOL_MIX   # not proven yet
export FNX_BDECODE_IDS=1 FNX_MAX_CTX=65536 FNX_DS41_POOL_POSITIONS=65536 FNX_DS41_ADAPT_RESET=1 FNX_DS41_PHASE_TIMING=1 FNX_DS41_CPU_TRACE_CALLS=4096 FNX_DS41_GRAPH_BY_ROWS=${GRAPHS:-1}
h() { local r=""; for x in "$@"; do r="$r,$H/h_$x.bin"; done; echo "${r#,}"; }
ONE="$(h lru) $(h rust) $(h review) $(h plan)" TWO="$(h lru rust) $(h review plan)"
LAB_LIMIT=800 lab writers 160 $ONE $TWO @FNX_PIPE_GROUPS=2 $TWO @FNX_PIPE_GROUPS=1 $ONE $TWO @FNX_PIPE_GROUPS=2 $TWO
grep -h "overall\|every lane in, a window" /out/writers.log | cut -c1-260 >> /out/summary.txt
grep -hE "ds41_verify_(host|device)_v1|ds41_phase_(cpu|gpu)_v1" /out/writers.err | cut -c1-330 > /out/writers.phases
grep -hE "budget: card|peer stores|loaded in" /out/writers.err | cut -c1-260 >> /out/summary.txt
