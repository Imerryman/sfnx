# Two, three and six streams on one load: one window for all of them and two groups with a window each, a graph for every split of the rows
# and one a row count. The phase counters say what the cards and the CPU did meanwhile. 15 minutes.
source /out/lib.sh
fast_engine; fast_load
export FNX_BDECODE_IDS=1 FNX_MAX_CTX=65536 FNX_DS41_POOL_POSITIONS=65536 FNX_DS41_ADAPT_RESET=1 FNX_DS41_PHASE_TIMING=1 FNX_DS41_CPU_TRACE_CALLS=4096
h() { local r=""; for x in "$@"; do r="$r,$H/h_$x.bin"; done; echo "${r#,}"; }
G="$(h lru rust) $(h review plan) $(h lru rust review) $(h lru rust review csv js plan)"
LAB_LIMIT=800 lab streams 160 $G @FNX_PIPE_GROUPS=2 $G @FNX_DS41_GRAPH_BY_ROWS=1 $G @FNX_PIPE_GROUPS=1 $G @FNX_DS41_GRAPH_BY_ROWS=0 $G
grep "overall\|graphs captured" /out/streams.log | cut -c1-260 >> /out/summary.txt
