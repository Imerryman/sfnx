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
"$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=graph \
    --duration=1 --kill=none -o /trace/smoke /kit/bin/smoke > smoke.nsys.log 2>&1
"$nsys" export --type=sqlite --output=/trace/smoke.sqlite /trace/smoke.nsys-rep
python3 - <<'PYSMOKE'
import sqlite3
with sqlite3.connect("file:/trace/smoke.sqlite?mode=ro", uri=True) as db:
    graph = db.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE").fetchone()[0]
    copies = db.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE bytes=4").fetchone()[0]
    if graph != 1 or copies != 1:
        raise SystemExit(f"known-answer trace failed: {graph} graph calls, {copies} four-byte copies")
PYSMOKE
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
