#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
    deep-trace)
        cd -- "$(dirname -- "$0")/.."
        git apply --check --unidiff-zero tools/deep-trace/lab.patch
        python3 tools/deep-trace/rehearse.py
        ;;
    *) echo "Usage: $0 deep-trace" >&2; exit 2 ;;
esac
