#!/usr/bin/env bash
# One matched Q2 reference load, then both picture checks on one join8d load.
set -euo pipefail
cd "${PREFIX:?run under the bench hold}"
into=${VD_OUT:-/out}
: > "$into/summary.txt"
if ! sha256sum --check --status PICTURE-BULK-PROOF.sha256 ||
   { [[ ${PICTURE_BULK_CHECK:-} != resume ]] &&
     ! sha256sum --check --status JOIN8C-PROOF.sha256; }; then
    printf '%s\n' 'VERDICT SLOT FAIL proof checksum' 'SERVE join8c-vision-gate4 --vision-drafts' | tee "$into/summary.txt"
    exit 1
fi
sha256sum --check --status <<'PAYLOAD'
33fc9dabf8f6438f7dcbdb5ca56c6bbcb2039980c0a524d729caffd2cf24337c  tools/picture-bulk-cards/run.py
e1e596d94f57625abd6c40291fe57845caa14b261154080a881a0528996f9fb9  tools/picture-bulk-cards/quality.py
4985db7523eeaf33a88147cd4f342dca70547c346c1f56eaa6cf75487d509262  tools/vision-draft-cards/run.py
badec66f3d700d10ea838cc783622864225496633a2f7a50a3480b09ed46af09  tools/ids_prompt.py
PAYLOAD
export PYTHONPATH="$PREFIX/python:/bench/site:$PREFIX"
export PYTHONDONTWRITEBYTECODE=1
status=0
timeout --kill-after=5s 1190s python3 -u tools/picture-bulk-cards/run.py || status=$?
for check in TEXT RESUME PICTURE_BULK; do
    if ! grep -q "^VERDICT $check " "$into/summary.txt"; then
        printf 'VERDICT %s SKIP stopped before verdict\n' "$check" | tee -a "$into/summary.txt"
    fi
done
if [[ ${PICTURE_BULK_CHECK:-} == resume ]]; then
    exit "$status"
fi
if ! grep -qx 'VERDICT TEXT PASS' "$into/summary.txt"; then
    serve='join8c-vision-gate4 --vision-drafts'
elif [[ $status == 0 ]] && grep -qx 'VERDICT RESUME PASS' "$into/summary.txt" &&
     grep -qx 'VERDICT PICTURE_BULK PASS' "$into/summary.txt"; then
    serve='join8d --vision-drafts --vision-bulk'
else
    serve='join8d --vision-drafts'
fi
printf 'SERVE %s\n' "$serve" | tee -a "$into/summary.txt"
exit "$status"
