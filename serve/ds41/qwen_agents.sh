# The standard agent benchmark on Qwen Flash-Next as it is served, for the same figures beside DeepSeek's: hold.sh with its tree for a build,
#   PREFIX=/tree MODELS=/mnt/qwen-test/strata-models MOUNT=$HOME/sfnx-test/qfn6-opus/mtp-q4 SHM=6g MEM=120g NEED_GIB=140 ANY_SETTING=1
# QCONFIG: the service's config as the container sees it. /bench/qwen6.json (six cards, bin/sfnx and bin/sfnx_stage_f2) by default; eight cards: /tree/serve/qwen8-24.json or qwen8-26.json, with CARDS in its order.
# PHASES, ARGS: agent_bench.py's (ARGS="--think medium --even ..."). 15 minutes with the load.
source /out/lib.sh
for v in $(compgen -e | grep "^FNX_"); do unset "$v"; done   # env.sh's are DeepSeek's
export CONFIG=${QCONFIG:-/bench/qwen6.json} SERVE_LIMIT=900
L=${LABEL:-qwen}
[[ -n ${REHEARSAL:-} ]] && PHASES="open-a open-b two open-c three open-d open-e open-f six" ARGS="--turns 2 --secs 2 --timed --even --most 4000 --think medium"
python3 /bench/served_steps.py "$L" "1700:python3 /bench/agent_bench.py --label $L ${ARGS:-} ${PHASES:-}"
say "$L rc=$? $(tail -1 /bench/agent/set.txt)"
