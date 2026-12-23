# The ceiling (src/ds41_ceiling.hpp): one and two streams with today's experts on the cards, with as many as another file's sizes would leave there, and with
# all of them, on one load. The engine's own text in every arm. First as it is served, with experts that move; the others have experts that stay. "none" is
# what the ways to measure cost by themselves. 10 minutes, half of them the load.
source /out/lib.sh
fast_engine; fast_load
export FNX_BDECODE_IDS=1 FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=393216 FNX_DS41_ADAPT_RESET=1 FNX_DS41_CPU_TRACE_CALLS=4096 FNX_DS41_BUSY=1 FNX_DS41_CEILING=off
h() { local r=""; for x in "$@"; do r="$r,$H/h_$x.bin"; done; echo "${r#,}"; }
R="$(h lru) $(h rust) $(h story) $(h letter) $(h review) $(h lru rust) $(h story letter)"
O=/bench/ceiling/q2-order.txt
LAB_LIMIT=${LAB_LIMIT:-720} lab ceiling 160 @FNX_DS41_ADAPT=1 $R @FNX_DS41_ADAPT=0 $R @FNX_DS41_CEILING=record $R @FNX_DS41_CEILING=$O $R \
    @FNX_DS41_CEILING=all $R @FNX_DS41_CEILING=none $R @FNX_DS41_CEILING=off $R; rc=$?
python3 "$PREFIX/serve/ds41/ceiling_table.py" /out/ceiling.log /out/ceiling.err > /out/table.txt 2>&1 || echo "table rc=$?" >> /out/summary.txt
cat /out/table.txt >> /out/summary.txt
exit $rc
