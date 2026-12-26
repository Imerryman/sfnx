#!/usr/bin/env bash
# Ten-lane Q2 work payload. One bench hold, limit 890 seconds.
set -euo pipefail
cd "${PREFIX:?run under the bench hold}"
sha256sum --check --status <<'PAYLOAD'
0d744ac34dc73cdb8e4d8b5878135d7eb8c22cc448ac34b75b89835f6c85ed04  proof/run.py
eb0f02ff6761cc5defc0c063bd993a59f6ea06776c08e6a3634df5838f89ed47  proof/engine.py
PAYLOAD
export PYTHONPATH="$PREFIX/python:/bench/site:$PREFIX:$PREFIX/proof"
export PYTHONDONTWRITEBYTECODE=1
exec python3 "$PREFIX/proof/run.py"
