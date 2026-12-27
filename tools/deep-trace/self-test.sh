#!/usr/bin/env bash
set -euo pipefail
kit=$(cd -- "$(dirname -- "$0")" && pwd)
# shellcheck source=tool-pin.sh
source "$kit/tool-pin.sh"
cd /trace
export TMPDIR=/trace NSYS_NVTX_PROFILER_REGISTER_ONLY=0
nsys=/nsight/$NSYS_PREFIX/target-linux-x64/nsys
"$nsys" --version | tee version.txt
nsys_version_ok version.txt

# The only CUDA application in this path is the known-answer binary.
rc=0
for mode in graph node; do
    timeout -k 2s 10s "$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
        --cuda-graph-trace="$mode" --capture-range=nvtx --nvtx-capture=deep_trace_capture \
        --capture-range-end=stop --duration=1 --kill=none -o "/trace/smoke-$mode" \
        "$kit/bin/smoke" > "smoke-$mode.nsys.log" 2>&1 || rc=1
    if [[ -f smoke-$mode.nsys-rep ]]; then
        timeout -k 1s 6s "$nsys" export --type=sqlite --output="smoke-$mode.sqlite" \
            "smoke-$mode.nsys-rep" > "smoke-$mode.export.log" 2>&1 || rc=1
    fi
done
if ((rc)); then exit "$rc"; fi
python3 "$kit/qualification.py" verify-captures . "$NSYS_CUPTI"
