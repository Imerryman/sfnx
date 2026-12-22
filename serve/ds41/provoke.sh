# The narrow places the review of the bulk reads named (provoke.py), on a page store of one context: a read stopped half way and gone on with from
# elsewhere, parked, or arriving when the pages run out. 15 minutes; five more for each engine it brings down. CASES: some of them.
source /out/lib.sh
fast_serve
unset FNX_CPU_POOL_MIX   # not proven yet
export FNX_MAX_CTX=65536 FNX_DS41_POOL_POSITIONS=65536 FNX_DS41_SERVER_PIPE=${PIPE:-1} SERVE_LIMIT=1000
python3 /bench/served_steps.py provoke "3000:python3 /bench/provoke.py ${CASES:-}"
say "provoke rc=$?"
