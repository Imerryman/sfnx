#!/usr/bin/env bash
# One Q2 load, installed as vision-draft-cards.sh at the root of the card bundle.
set -euo pipefail
cd "${PREFIX:?run under the bench hold}"
sha256sum --check --status <<'PAYLOAD'
1582115b3d8fd742b729133b929111c64a47c5ddb62f0e09c3d5e4ee9b2a7290  tools/vision-draft-cards/run.py
badec66f3d700d10ea838cc783622864225496633a2f7a50a3480b09ed46af09  tools/ids_prompt.py
PAYLOAD
export PYTHONPATH="/bench/site:$PREFIX"
export PYTHONDONTWRITEBYTECODE=1
exec timeout --kill-after=5s 585s python3 -u "$PREFIX/tools/vision-draft-cards/run.py"
