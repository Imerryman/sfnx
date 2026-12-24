# Shared by the work scripts (sourced from /out/lib.sh, in the container).
: "${OUT:=/out}" "${BENCH:=/bench}"
P3="ds41_intervals ds41_toposort ds41_edits"
H=$BENCH/held
say() { echo "$*" | tee -a "$OUT/summary.txt"; }
# The new settings together (docs/ds41-speed.md), for a load; `fast_engine` alone is what an Engine reads when it is made.
fast_engine() {
    export FNX_PAR_LAUNCH=1 FNX_DS41_RING=1 FNX_DS41_ATTN_FAST=1 FNX_DS41_ATTN_MMA=1 FNX_DS41_TOP_FAST=1 FNX_DS41_DENSE_FAST=1 FNX_DS41_DRAFT_FAST=1 FNX_DS41_SUM_FIRST=1
    export FNX_DS41_WARM=${WARM:-3} FNX_DS41_HINT=1 FNX_DS41_BULK_ROWS=4096 FNX_DS41_BULK_LEAST=32 FNX_DS41_ADAPT=1
}
fast_load() { export FNX_DS41_LOAD_THREADS=24 FNX_DS41_MX_SPLIT=1 FNX_DS41_COMPACT=1 FNX_DS41_ENGRAM_AHEAD=1 FNX_DS41_ARENA_BIND=1 FNX_DS41_PIN=1 FNX_CPU_POOL_MIX=2; }
# The settings behind the table at the top of docs/ds41-speed.md: experts stay where the load put them, prompts are read in windows.
table_serve() {
    export FNX_PAR_LAUNCH=1 FNX_DS41_RING=1 FNX_DS41_ATTN_FAST=1 FNX_DS41_DENSE_FAST=1 FNX_DS41_DRAFT_FAST=1 FNX_DS41_SUM_FIRST=1 FNX_DS41_WARM=3
    export FNX_DS41_LOAD_THREADS=24 FNX_DS41_MX_SPLIT=1 FNX_DS41_COMPACT=1 FNX_DS41_HEADROOM_MIB=1024 FNX_DS41_ENGRAM_AHEAD=1 FNX_DS41_ARENA_BIND=1
}
# A server for agents with long conversations: 262,144 tokens of context, K/V room for one and a half of them, prompts read beside other
# streams in chunks of 1,024 rows, two groups of streams at once, 6 GiB of RAM for conversations that wait.
fast_serve() {
    fast_engine; fast_load
    export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=393216 CONV_CACHE_MIB=6144
    export FNX_DS41_SERVER_PROMPT_PAIRS=1 FNX_DS41_ADMIT_STRIDE=1 FNX_DS41_ADMIT_OVERLAP=0 FNX_DS41_BULK_SHARED=1024 FNX_DS41_SERVER_PIPE=1
    local x; for x in ${SET:-}; do export "${x?}"; done   # a run's own in place of these: hold.sh ... SET="NAME=VALUE NAME=VALUE"
}
# lab NAME N RUN...: fnx_run lanes_decode block N RUN... on one load, to OUT/NAME.log and .err. Its exit code is the lab's: 3 when a comparison failed, 124
# when LAB_LIMIT ran out. It counts: a lab that ends with fewer runs than it was given fails with 3, whatever it says itself.
lab() {
    local name=$1 n=$2 t0=$SECONDS rc x planned=0 done; shift 2
    for x; do [[ $x == @* ]] || planned=$((planned + 1)); done
    timeout "${LAB_LIMIT:-900}" stdbuf -oL bin/fnx_run "$MODEL" lanes_decode block "$n" "$@" > "$OUT/$name.log" 2> "$OUT/$name.err"; rc=$?
    done=$(grep -cE '^lanes_decode .* \([0-9]+ lanes[^)]*\): prompts read in |^lanes_decode logits |^ds41 bulk.* rows|^lanes_decode ds41 parked |^turns .* tokens read in ' "$OUT/$name.log")
    [[ $rc == 0 && $done -lt $planned ]] && rc=3
    say "$name rc=$rc $((SECONDS - t0)) s, $done of $planned runs"
    grep -i "error\|exceed\|refus\|throw\|fail" "$OUT/$name.err" | head -5 >> "$OUT/summary.txt"
    return $rc
}
