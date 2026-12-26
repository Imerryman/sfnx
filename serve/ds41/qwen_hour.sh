# The hour of four agents (hour.sh) on Qwen Flash-Next as it is served: hold.sh with its tree for a build, as for qwen_agents.sh, and SIDE=hour_side.sh. The same sets and quarters as DeepSeek's hour (agent-own, agent-real, twice), hour_client.py, asked as Qwen's standard benchmark is (ARGS).
#   PREFIX=/tree MODELS=/mnt/qwen-test/strata-models MOUNT=$HOME/sfnx-test/qfn6-opus/mtp-q4 SHM=6g MEM=120g NEED_GIB=140 ANY_SETTING=1; QCONFIG: the service's config as the container sees it
source /out/lib.sh
for v in $(compgen -e | grep "^FNX_"); do unset "$v"; done   # env.sh's are DeepSeek's
export CONFIG=${QCONFIG:?the service\'s config} SERVE_LIMIT=900 STRATA_BATCH_TRACE=1
L=${LABEL:-hour}; [[ -n ${REHEARSAL:-} ]] && SECS=3
python3 /bench/served_steps.py "$L" "4500:for s in ${BLOCKS:-agent-own agent-real agent-own agent-real}; do python3 /bench/hour_client.py --label $L --set /bench/\$s --even --turns 1 --secs ${SECS:-720} ${ARGS:-} open-a open-b open-c open-d four || exit 1; done"
say "$L rc=$? limits: container ${MEM:-?}"
