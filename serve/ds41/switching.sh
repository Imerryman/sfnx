# The agent benchmark on one load while switches of a bench build change, each in its own rhythm: every arm has the same load, placement, agents and neighbours, so a load that happens to be 4% off is no matter
# (hold.sh ... AB="join+first:40 done:80 wake:160" PHASES="open-a .. six" ARGS="--turns 1 --secs 720 --even"). For a build that takes a switch only while FNX_AB_DIR has a file of its name (A's b112, 2026-12-24); what the switches need in
# the server's settings comes from the command line. /out/switch.log says when they were on; switching.py and window_rate.py (RUN@six%done, RUN@six%-done) read it.
source /out/lib.sh
fast_serve
unset FNX_CPU_POOL_MIX   # as it is served
export FNX_DS41_POOL_POSITIONS=${POOL:-983040} CONV_CACHE_MIB=${CACHE:-6144} FNX_DS41_SERVER_PIPE=${PIPE:-1} SERVE_LIMIT=1000
L=${LABEL:-switching} D=${FNX_AB_DIR:-/out/ab}
[[ -n ${REHEARSAL:-} ]] && PHASES="open-a open-b open-c open-d open-e open-f six" ARGS="--turns 1 --secs 12 --even" AB="join+first:2 done:4"
python3 /bench/switching.py run "$D" /out/switch.log ${AB:?which switches: NAME[+NAME]:EVERY ...} & flips=$!
python3 /bench/served_steps.py "$L" "1700:python3 /bench/agent_bench.py --label $L ${ARGS:-} ${PHASES:-}"; rc=$?
kill $flips
say "$L rc=$rc $(tail -1 /bench/agent/set.txt)"
python3 /bench/switching.py report /out >> /out/summary.txt || say "report rc=3"
