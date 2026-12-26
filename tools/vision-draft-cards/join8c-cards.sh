#!/usr/bin/env bash
# One locked hold of at most 720 seconds, two model loads total.
set -euo pipefail
into=${VD_OUT:-/out}
: > "$into/summary.txt"
rm -f "$into/join8c-A-passed" "$into/join8c-off-passed"
cd "${PREFIX:?run under the bench hold}"
if ! grep -Eq '^[[:xdigit:]]{64}  bin/sfnx$' VISION-DRAFT-PROOF.sha256 ||
   ! grep -Eq '^[[:xdigit:]]{64}  bin/sfnx-vision-draft-proof$' VISION-DRAFT-PROOF.sha256 ||
   ! sha256sum --check --status VISION-DRAFT-PROOF.sha256; then
    printf '%s\n' 'VERDICT A FAIL candidate bundle checksum' 'VERDICT B SKIP' 'SERVE join8b-lanes10-vision' |
        tee -a "$into/summary.txt"
    exit 1
fi
sha256sum --check --status <<'PAYLOAD'
7cc9c0de45f60cac1099fb941e6bf6f134b3bb5fc74be8fd7e1a79ca73724fff  tools/vision-draft-cards/join8c.py
4985db7523eeaf33a88147cd4f342dca70547c346c1f56eaa6cf75487d509262  tools/vision-draft-cards/run.py
badec66f3d700d10ea838cc783622864225496633a2f7a50a3480b09ed46af09  tools/ids_prompt.py
eb0f02ff6761cc5defc0c063bd993a59f6ea06776c08e6a3634df5838f89ed47  tools/vision-draft-cards/engine.py
PAYLOAD
export PYTHONPATH="$PREFIX/python:/bench/site:$PREFIX"
export PYTHONDONTWRITEBYTECODE=1
rc=0
timeout --kill-after=5s 705s python3 -u "$PREFIX/tools/vision-draft-cards/join8c.py" || rc=$?
if ! grep -q '^SERVE ' "$into/summary.txt" 2>/dev/null; then
    if [[ -f $into/join8c-A-passed && -f $into/join8c-off-passed ]]; then
        printf '%s\n' 'VERDICT B FAIL no completed verdict' 'SERVE join8c-vision-gate3 FNX_DS41_VISION_DRAFTS=0'
    elif [[ -f $into/join8c-A-passed ]]; then
        printf '%s\n' 'VERDICT B OFF FAIL no completed verdict' 'VERDICT B ON SKIP' 'SERVE join8b-lanes10-vision'
    else
        printf '%s\n' 'VERDICT A FAIL no completed verdict' 'VERDICT B SKIP' 'SERVE join8b-lanes10-vision'
    fi | tee -a "$into/summary.txt"
    exit 1
fi
exit "$rc"
