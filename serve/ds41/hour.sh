# An hour of four agents on a service's own config, before anybody relies on it: does it hold its pace once the box's memory is full, and where does a writer stand still? The settings are the tree's (PROFILE), as profile_agents.sh runs them; a new set of conversations every quarter (BLOCKS), so long
# prompts keep coming. Both sets read as much a turn as real agents do (their own lengths.json), and a conversation that comes near the context's end begins again (hour_client.py). hold.sh beside it: hour_side.sh writes the memory down every second, MEM and DATA_GIB are the limits the service would have. STRATA_BATCH_TRACE has the front end write down every stop it sends. hour_report.py RUN: the memory by ten minutes, each pause of over 1.0 s with its cause, and every stop and word of the server's clocks. 70 minutes with the load.
source /out/lib.sh
L=${LABEL:-hour}
if [[ -n ${REHEARSAL:-} ]]; then   # (no cards there: eight that nvidia-smi would name)
    mkdir -p /tmp/fake; printf '#!/bin/sh\n[ "${1#*memory}" = "$1" ] && M= || M=", 32768, 100, 0"\n' > /tmp/fake/nvidia-smi
    for i in 0 1 2 3 4 5 6 7; do echo "echo \"$i, GPU-0000000$i-0000-4000-8000-000000000000\$M\"" >> /tmp/fake/nvidia-smi; done
    chmod +x /tmp/fake/nvidia-smi; export PATH=/tmp/fake:$PATH SECS=3
fi
env -i PATH="$PATH" HOME="$HOME" LANG="${LANG:-C.UTF-8}" ${REHEARSAL:+REHEARSAL="$REHEARSAL"} ${SUM32:+FNX_DS41_BULK_SUM32="$SUM32"} CONFIG="$PWD/${PROFILE:-serve/sfnx-ds41-8card.json}" FNX_BATCH_TRACE=1 FNX_DS41_BUSY=1 STRATA_BATCH_TRACE=1 SERVE_LIMIT=900 \
    python3 /bench/served_steps.py "$L" "60:touch /out/$L.engine-env.txt; for p in /proc/[0-9]*; do case \$(readlink \$p/exe 2>/dev/null) in */bin/sfnx*) tr '\\0' '\\n' < \$p/environ | grep -E '^(FNX_|CUDA_|CONV)' | sort > /out/$L.engine-env.txt; grep -E 'data size' \$p/limits;; esac; done; wc -l < /out/$L.engine-env.txt" \
        "4500:for s in ${BLOCKS:-agent-own agent-real agent-own agent-real}; do python3 /bench/hour_client.py --label $L --set /bench/\$s --even --turns 1 --secs ${SECS:-720} open-a open-b open-c open-d four || exit 1; done"
say "$L rc=$? limits: container ${MEM:-?}, a process ${DATA_GIB:-?} GiB"
