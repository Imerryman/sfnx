#!/usr/bin/env bash
# Invoke only on the CI VM through the narrow trace target.
set -euo pipefail
trace_dir=$(cd "$(dirname "$0")/.." && pwd)
python3 "$trace_dir/fixtures/check.py" -v
if [[ -n ${TRACE_CUDA_INCLUDE:-} ]]; then
    stage=$(mktemp -d)
    "${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Werror -pthread \
        -I"$TRACE_CUDA_INCLUDE" "$trace_dir/fixtures/mock_capture.cpp" -o "$stage/mock-capture"
    for case in cap backpressure writer_stall flush_stall enable_deadline late valid_stop bad_stop \
        wrong_pid wrong_ticks oversized unknown premature_stop stale setup_failed bad_mode symlink wrong_exe \
        slow_anchor slow_writer_ack late_ack_write late_stop slow_close close_error close_timeout; do
        mkdir -m 700 "$stage/$case"
        exe="$stage/mock-capture"
        path="$stage/$case"
        if [[ "$case" == symlink ]]; then
            ln -s "$path" "$stage/symlink-output"
            path="$stage/symlink-output"
        elif [[ "$case" == wrong_exe ]]; then
            cp "$exe" "$stage/front-helper"
            exe="$stage/front-helper"
        fi
        timeout 4 "$exe" "$path" "$case"
        printf 'mock CUPTI %s passed\n' "$case"
    done
fi
