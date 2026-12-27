#!/usr/bin/env bash
# One join8d load in a 600-second hold.
set -euo pipefail
SECONDS=0
cd "${PREFIX:?run under the bench hold}"
into=${VD_OUT:-/out}
: > "$into/summary.txt"
if ! sha256sum --check --status PICTURE-BULK-PROOF.sha256 || ! sha256sum --check --status <<'PAYLOAD'
f6649e7b4c0e2213634fc3fcc8720c684f6892a1bdd8049c942ae29a3f64ed16  tools/picture-bulk-cards/run.py
e98df0221eefbe66b8abe89db45647bc32755f7c3bb7606ab082c53e0299930e  tools/picture-bulk-cards/quality.py
44913f33ea9d457b2e627ca83f65caeb66728e6a9e3f1a043b82cadc90e2cb12  tools/picture-bulk-cards/passages.py
4985db7523eeaf33a88147cd4f342dca70547c346c1f56eaa6cf75487d509262  tools/vision-draft-cards/run.py
badec66f3d700d10ea838cc783622864225496633a2f7a50a3480b09ed46af09  tools/ids_prompt.py
PAYLOAD
then
    printf '%s\n' 'VERDICT SLOT FAIL proof checksum' 'SERVE join8d --vision-drafts' | tee "$into/summary.txt"
    exit 1
fi
export PYTHONPATH="$PREFIX/python:/bench/site:$PREFIX"
export PYTHONDONTWRITEBYTECODE=1
status=124
remaining=$((575 - SECONDS))
if (( remaining > 0 )); then
    status=0
    timeout --kill-after=5s "${remaining}s" python3 -u tools/picture-bulk-cards/run.py || status=$?
fi
for check in RESUME ACCURACY; do
    if ! grep -q "^VERDICT $check " "$into/summary.txt"; then
        printf 'VERDICT %s FAIL stopped before verdict\n' "$check" | tee -a "$into/summary.txt"
    fi
done
serve='join8d --vision-drafts'
if [[ $status == 0 ]] && grep -qx 'VERDICT RESUME PASS' "$into/summary.txt" &&
   grep -qx 'VERDICT ACCURACY PASS' "$into/summary.txt"; then
    serve+=' --vision-bulk'
fi
printf 'SERVE %s\n' "$serve" | tee -a "$into/summary.txt"
exit "$status"
