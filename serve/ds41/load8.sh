# One load on eight cards, before anything else is asked of it: where the experts went, what every card has left, one short and one long prompt.
source /out/lib.sh
fast_serve
unset FNX_CPU_POOL_MIX   # not proven yet
export SERVE_LIMIT=1000
python3 /bench/served_steps.py load8 "600:python3 /bench/serve_probe.py"; rc=$?
grep -hE "loaded in|budget: card|peer stores|sampled arena|on its node" /out/load8.engine.log | cut -c1-260 | tee -a /out/summary.txt
say "load8 rc=$rc"
