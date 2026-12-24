# Do streams that share the engine get each other's words, scores or drafts? What is asked and the rule it is judged by: mixed.py. One load of serve/sfnx-ds41-8card.json with experts at rest,
# on all eight cards; 12 minutes.
source "${OUT:-/out}/lib.sh"
if [[ -n ${REHEARSAL:-} ]]; then   # (no cards there: eight that nvidia-smi would name)
    mkdir -p /tmp/fake; printf '#!/bin/sh\n[ "${1#*memory}" = "$1" ] && M= || M=", 32768, 100, 0"\n' > /tmp/fake/nvidia-smi
    for i in 0 1 2 3 4 5 6 7; do echo "echo \"$i, GPU-0000000$i-0000-4000-8000-000000000000\$M\"" >> /tmp/fake/nvidia-smi; done
    chmod +x /tmp/fake/nvidia-smi; export PATH=/tmp/fake:$PATH
fi
python3 serve/ds41/mixed.py mixed > "$OUT/mixed.out" 2>&1; rc=$?
(( rc )) && tail -n 5 "$OUT/mixed.out" | cut -c1-300 >> "$OUT/summary.txt"
say "mixed rc=$rc $SECONDS s"
(( rc == 0 ))
