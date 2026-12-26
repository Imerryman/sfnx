# The standard agent benchmark (agent_bench.py) on one load: the figures one build, setting or model is compared by. 20 minutes with the load.
# /bench/agent is its set (agent_set.py). ARGS: more for the client, PHASES: some of its phases. K/V room for three long conversations and sub-agents (POOL).
# A second run wants a second load: experts that followed these conversations flatter them.
source /out/lib.sh
fast_serve
unset FNX_CPU_POOL_MIX   # not proven yet
export FNX_DS41_POOL_POSITIONS=${POOL:-524288} CONV_CACHE_MIB=${CACHE:-6144} FNX_DS41_SERVER_PIPE=${PIPE:-1} SERVE_LIMIT=1000
L=${LABEL:-std}
[[ -n ${REHEARSAL:-} ]] && PHASES="open-a one-a open-b one-b returns1 two beside one-c returns2 three fan3 fan5 open-d four open-e five open-f six" ARGS="--turns 2 --returns 2 --every 1 --secs 2 --timed --even --large"   # every phase there is
python3 /bench/served_steps.py "$L" "1700:python3 /bench/agent_bench.py --label $L ${ARGS:-} ${PHASES:-}"
say "$L rc=$? $(tail -1 /bench/agent/set.txt)"
