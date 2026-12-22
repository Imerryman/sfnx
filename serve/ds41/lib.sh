# Shared by the work scripts (sourced from /out/lib.sh, in the container).
P3="ds41_intervals ds41_toposort ds41_edits"
H=/bench/held
say() { echo "$*" | tee -a /out/summary.txt; }
# The new settings together (docs/ds41-speed.md), for a load; `fast_engine` alone is what an Engine reads when it is made.
fast_engine() { export FNX_PAR_LAUNCH=1 FNX_DS41_RING=1 FNX_DS41_ATTN_FAST=1 FNX_DS41_DENSE_FAST=1 FNX_DS41_DRAFT_FAST=1 FNX_DS41_SUM_FIRST=1 FNX_DS41_WARM=${WARM:-3}; }
fast_load() { export FNX_DS41_LOAD_THREADS=24 FNX_DS41_MX_SPLIT=1 FNX_DS41_COMPACT=1 FNX_DS41_ENGRAM_AHEAD=1 FNX_DS41_ARENA_BIND=1; }
lab() {   # lab NAME N RUN...: fnx_run lanes_decode block N RUN... on one load, to /out/NAME.log and .err
    local name=$1 n=$2 t0=$SECONDS; shift 2
    timeout "${LAB_LIMIT:-900}" stdbuf -oL bin/fnx_run "$MODEL" lanes_decode block "$n" "$@" > "/out/$name.log" 2> "/out/$name.err"
    say "$name rc=$? $((SECONDS - t0)) s"
    grep -i "error\|exceed\|refus\|throw\|fail" "/out/$name.err" | head -5 >> /out/summary.txt
}
