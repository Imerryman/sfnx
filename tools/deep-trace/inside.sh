#!/usr/bin/env bash
set -euo pipefail
cd /trace
export TMPDIR=/trace NSYS_NVTX_PROFILER_REGISTER_ONLY=0
nsys=/nsight/opt/nvidia/nsight-systems/2025.3.2/target-linux-x64/nsys
if [[ ! -x "$nsys" ]]; then
    mapfile -t bins < <(find -L /nsight/opt/nvidia -type f -path '*/target-linux-x64/nsys')
    [[ ${#bins[@]} == 1 ]]
    nsys=${bins[0]}
fi
"$nsys" --version | tee version.txt
grep -Eq '2025\.3\.2\.474([ -]|$)' version.txt
# Wait for the known-answer application's NVTX range so CUDA startup
# cannot consume the collection window before the graph launches.
"$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=graph \
    --capture-range=nvtx --nvtx-capture=deep_trace_capture --capture-range-end=stop \
    --duration=1 --kill=none -o /trace/smoke /kit/bin/smoke > smoke.nsys.log 2>&1 || {
        cat smoke.nsys.log >&2
        exit 1
    }
"$nsys" export --type=sqlite --output=/trace/smoke.sqlite /trace/smoke.nsys-rep
python3 /kit/evaluate.py --smoke /trace/smoke.sqlite | tee smoke.json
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
