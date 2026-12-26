#!/usr/bin/env bash
# One Q2 load, installed as vision-draft-cards.sh at the root of the card bundle.
set -euo pipefail
cd "${PREFIX:?run under the bench hold}"
sha256sum --check --status <<'PAYLOAD'
eb678add382b484d32074207bfd45cdbe93a33bab94b0302a0b78f072c507bca  tools/vision-draft-cards/run.py
badec66f3d700d10ea838cc783622864225496633a2f7a50a3480b09ed46af09  tools/ids_prompt.py
PAYLOAD
export PYTHONPATH="/bench/site:$PREFIX"
export PYTHONDONTWRITEBYTECODE=1
exec timeout --kill-after=5s 585s python3 -u "$PREFIX/tools/vision-draft-cards/run.py"
