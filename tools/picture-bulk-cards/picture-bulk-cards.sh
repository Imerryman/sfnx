#!/usr/bin/env bash
# One Q2 load under the bench lock, hard limit 900 seconds.
set -euo pipefail
cd "${PREFIX:?run under the bench hold}"
into=${VD_OUT:-/out}
: > "$into/summary.txt"
if ! sha256sum --check --status PICTURE-BULK-PROOF.sha256; then
    printf '%s\n' 'VERDICT FAIL picture bulk proof checksum' | tee "$into/summary.txt"
    exit 1
fi
sha256sum --check --status <<'PAYLOAD'
51370012d94aeece5157317847a491d214e3e1ccf1ea5df375d0a7e2b4942fa1  tools/picture-bulk-cards/run.py
828830e2a798e3b41c681cb218990b9501bf70757a5aa4fe7711cf5619480b64  tools/picture-bulk-cards/quality.py
4985db7523eeaf33a88147cd4f342dca70547c346c1f56eaa6cf75487d509262  tools/vision-draft-cards/run.py
badec66f3d700d10ea838cc783622864225496633a2f7a50a3480b09ed46af09  tools/ids_prompt.py
PAYLOAD
export PYTHONPATH="$PREFIX/python:/bench/site:$PREFIX"
export PYTHONDONTWRITEBYTECODE=1
status=0
timeout --kill-after=5s 885s python3 -u tools/picture-bulk-cards/run.py || status=$?
if ! grep -q '^VERDICT ' "$into/summary.txt"; then
    printf '%s\n' 'VERDICT FAIL picture bulk proof stopped before verdict' | tee -a "$into/summary.txt"
    exit 1
fi
exit "$status"
