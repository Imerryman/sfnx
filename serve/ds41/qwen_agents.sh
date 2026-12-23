# The standard agent benchmark on Qwen Flash-Next as it is served on six cards, for the same figures beside DeepSeek's: hold.sh with its tree for a build,
#   PREFIX=/tree MODELS=/mnt/qwen-test/strata-models MOUNT=$HOME/sfnx-test/qfn6-opus/mtp-q4 SHM=6g MEM=120g NEED_GIB=140 ANY_SETTING=1
# /bench/qwen6.json: that service's config with this box's paths (bin/sfnx and bin/sfnx_stage_f2). 15 minutes with the load.
source /out/lib.sh
for v in $(compgen -e | grep "^FNX_"); do unset "$v"; done   # env.sh's are DeepSeek's
export CONFIG=/bench/qwen6.json SERVE_LIMIT=600
L=${LABEL:-qwen}
python3 /bench/served_steps.py "$L" "1700:python3 /bench/agent_bench.py --label $L ${REHEARSAL:+--turns 2} ${ARGS:-} ${PHASES:-}"
say "$L rc=$? $(tail -1 /bench/agent/set.txt)"
