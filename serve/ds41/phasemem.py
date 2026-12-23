#!/usr/bin/env python3
"""phasemem.py RUN_DIR...: how quiet the box's memory was in each phase of agent_bench.py's runs, the load left out (memsum.py takes a run whole, and every load is noisy). From memwatch.py's record."""
import json, os, sys
from pathlib import Path

R = [json.loads(l) for l in open(os.environ.get("RECORD", Path.home() / "sfnx-test/ds41-bench/memwatch.jsonl"))]
for d in sys.argv[1:] or sys.exit(__doc__):
    for f in sorted(Path(d).glob("*.phases.jsonl")):
        out = []
        for p in map(json.loads, open(f)):
            t = [r["tlb"] for r in R if p["at"] <= r["t"] < p["at"] + p["secs"]]
            if t: out.append(f"{p['phase']} {100 * sum(x > 50000 for x in t) / len(t):.0f}% (most {max(t)})")
        print(f"{Path(d).name}: storm by phase: " + ", ".join(out))
