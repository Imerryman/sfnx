# Do short turns beside long reads get their first word sooner with reads_in_order, and do two long reads at once? What is asked and the rule it is judged by: order.py. serve/sfnx-ds41-8card.json as it
# is served, one load without the setting and one with it, on all eight cards; 27 minutes.
source "${OUT:-/out}/lib.sh"
if [[ -n ${REHEARSAL:-} ]]; then   # (no cards there: eight that nvidia-smi would name)
    mkdir -p /tmp/fake; printf '#!/bin/sh\n[ "${1#*memory}" = "$1" ] && M= || M=", 32768, 100, 0"\n' > /tmp/fake/nvidia-smi
    for i in 0 1 2 3 4 5 6 7; do echo "echo \"$i, GPU-0000000$i-0000-4000-8000-000000000000\$M\"" >> /tmp/fake/nvidia-smi; done
    chmod +x /tmp/fake/nvidia-smi; export PATH=/tmp/fake:$PATH
fi
python3 serve/ds41/order.py order > "$OUT/order.out" 2>&1; rc=$?
(( rc )) && tail -n 5 "$OUT/order.out" | cut -c1-300 >> "$OUT/summary.txt"
say "order rc=$rc $SECONDS s"
(( rc == 0 ))
