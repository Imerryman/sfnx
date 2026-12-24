# The standard agent benchmark on a service's own config, exactly as the tree has it: none of this bench's settings get in, only the two that make the engine say what it did (FNX_BATCH_TRACE, FNX_DS41_BUSY), and the log's place.
# PROFILE=serve/sfnx-ds41-8card.json (the default); PHASES and ARGS as for std_agents.sh. 15 minutes with the load.
source /out/lib.sh
L=${LABEL:-profile}
if [[ -n ${REHEARSAL:-} ]]; then   # (no cards there: eight that nvidia-smi would name, as in the engine's mixed.sh)
    mkdir -p /tmp/fake; printf '#!/bin/sh\n[ "${1#*memory}" = "$1" ] && M= || M=", 32768, 100, 0"\n' > /tmp/fake/nvidia-smi
    for i in 0 1 2 3 4 5 6 7; do echo "echo \"$i, GPU-0000000$i-0000-4000-8000-000000000000\$M\"" >> /tmp/fake/nvidia-smi; done
    chmod +x /tmp/fake/nvidia-smi; export PATH=/tmp/fake:$PATH PHASES="open-a open-b two open-c open-d four open-e open-f six" ARGS="--turns 2 --secs 2 --even"
fi
env -i PATH="$PATH" HOME="$HOME" LANG="${LANG:-C.UTF-8}" ${REHEARSAL:+REHEARSAL="$REHEARSAL"} CONFIG="$PWD/${PROFILE:-serve/sfnx-ds41-8card.json}" FNX_BATCH_TRACE=1 FNX_DS41_BUSY=1 SERVE_LIMIT=900 \
    python3 /bench/served_steps.py "$L" "1700:python3 /bench/agent_bench.py --label $L ${ARGS:-} ${PHASES:-}"
say "$L rc=$? $(tail -1 /bench/agent/set.txt)"
