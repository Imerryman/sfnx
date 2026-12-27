# profile_agents.sh with up to ten agents at once (more_agents.py in the client's place): six, eight and ten on one load, 19 minutes; the profile has to serve as many streams.
# The standard agent benchmark on a service's own config, exactly as the tree has it: none of this bench's settings get in, only the two that make the engine say what it did (FNX_BATCH_TRACE, FNX_DS41_BUSY), and the log's place.
# PROFILE=serve/sfnx-ds41-8card-q2-vision.json (supply a ten-lane profile); PHASES and ARGS as for std_agents.sh. 15 minutes with the load. LABEL.engine-env.txt: the settings the running engine really has, from its own process.
source /out/lib.sh
L=${LABEL:-profile}
if [[ -n ${REHEARSAL:-} ]]; then   # (no cards there: eight that nvidia-smi would name, as in the engine's mixed.sh)
    mkdir -p /tmp/fake; printf '#!/bin/sh\n[ "${1#*memory}" = "$1" ] && M= || M=", 32768, 100, 0"\n' > /tmp/fake/nvidia-smi
    for i in 0 1 2 3 4 5 6 7; do echo "echo \"$i, GPU-0000000$i-0000-4000-8000-000000000000\$M\"" >> /tmp/fake/nvidia-smi; done
    chmod +x /tmp/fake/nvidia-smi; export PATH=/tmp/fake:$PATH PHASES="open-a open-b open-c open-d open-e open-f six open-g open-h eight open-i open-j ten" ARGS="--turns 2 --secs 2 --even"
fi
env -i PATH="$PATH" HOME="$HOME" LANG="${LANG:-C.UTF-8}" ${REHEARSAL:+REHEARSAL="$REHEARSAL"} CONFIG="${PROFILE:?set PROFILE to a ten-lane profile}" FNX_BATCH_TRACE=1 FNX_DS41_BUSY=1 SERVE_LIMIT=900 \
    python3 /bench/served_steps.py "$L" "60:touch /out/$L.engine-env.txt; for p in /proc/[0-9]*; do case \$(readlink \$p/exe 2>/dev/null) in */bin/sfnx*) tr '\\0' '\\n' < \$p/environ | grep -E '^(FNX_|CUDA_|CONV)' | sort > /out/$L.engine-env.txt;; esac; done; wc -l < /out/$L.engine-env.txt" \
        "1700:python3 /bench/more_agents.py --label $L ${ARGS:-} ${PHASES:-open-a open-b open-c open-d open-e open-f six open-g open-h eight open-i open-j ten}"; rc=$?
say "$L rc=$rc"
exit "$rc"
