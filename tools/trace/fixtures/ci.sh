#!/usr/bin/env bash
# Invoke only on the CI VM through the narrow trace target.
set -euo pipefail
trace_dir=$(cd "$(dirname "$0")/.." && pwd)
python3 "$trace_dir/fixtures/check.py"
if [[ -n ${TRACE_CUDA_INCLUDE:-} ]]; then
    stage=$(mktemp -d)
    "${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Werror -pthread \
        -I"$TRACE_CUDA_INCLUDE" "$trace_dir/fixtures/mock_capture.cpp" -o "$stage/mock-capture"
    "$stage/mock-capture" "$stage"
fi
