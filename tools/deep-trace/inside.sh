#!/usr/bin/env bash
set -euo pipefail
cd /trace
export TMPDIR=/trace NSYS_NVTX_PROFILER_REGISTER_ONLY=0
kit=$(cd -- "$(dirname -- "$0")" && pwd)
# shellcheck source=tool-pin.sh
source "$kit/tool-pin.sh"
nsys=/nsight/$NSYS_PREFIX/target-linux-x64/nsys
"$nsys" --version | tee version.txt
nsys_version_ok version.txt
for mode in graph node; do
    if [[ $mode == graph ]]; then ranges=4; else ranges=1; fi
    printf '%s %s\n' "$mode" "$(date -u +%FT%TZ)" >> stages.txt
    "$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
        --cuda-graph-trace="$mode" --capture-range=nvtx --nvtx-capture=deep_trace_capture \
        --capture-range-end="repeat:$ranges" --kill=none --stats=false -o "/trace/$mode" \
        python3 /kit/load.py "$mode" > "$mode.nsys.log" 2>&1
    [[ -s $mode.jsonl ]]
done
date -u +%FT%TZ > collected.txt
shopt -s nullglob
graphs=(graph*.nsys-rep)
nodes=(node*.nsys-rep)
if (( ${#graphs[@]} != 4 || ${#nodes[@]} != 1 )); then
    printf 'Incomplete capture: expected four graph and one node report, got %s and %s.\n' \
        "${#graphs[@]}" "${#nodes[@]}" >&2
    exit 1
fi
