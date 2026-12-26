#!/usr/bin/env bash
# One locked hold of at most 720 seconds, two model loads total.
set -euo pipefail
cd "${PREFIX:?run under the bench hold}"
sha256sum --check --status <<'PAYLOAD'
c5eb3d76f7ba3b2dd80e339bda53512404b29d58cabcc2d4c2521417d60fd252  tools/vision-draft-cards/join8c.py
eb678add382b484d32074207bfd45cdbe93a33bab94b0302a0b78f072c507bca  tools/vision-draft-cards/run.py
badec66f3d700d10ea838cc783622864225496633a2f7a50a3480b09ed46af09  tools/ids_prompt.py
eb0f02ff6761cc5defc0c063bd993a59f6ea06776c08e6a3634df5838f89ed47  tools/vision-draft-cards/engine.py
PAYLOAD
export PYTHONPATH="$PREFIX/python:/bench/site:$PREFIX"
export PYTHONDONTWRITEBYTECODE=1
into=${VD_OUT:-/out}
rm -f "$into/join8c-A-passed"
rc=0
timeout --kill-after=5s 705s python3 -u "$PREFIX/tools/vision-draft-cards/join8c.py" || rc=$?
if ! grep -q '^SERVE ' "$into/summary.txt" 2>/dev/null; then
    if [[ -f $into/join8c-A-passed ]]; then
        printf '%s\n' 'VERDICT B FAIL no completed verdict' 'SERVE join8c-vision FNX_DS41_VISION_DRAFTS=0'
    else
        printf '%s\n' 'VERDICT A FAIL no completed verdict' 'VERDICT B SKIP' 'SERVE join8b-lanes10-vision'
    fi | tee -a "$into/summary.txt"
    exit 1
fi
exit "$rc"
