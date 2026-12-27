#!/usr/bin/env python3
"""Does a served run stand still? python3 hang.py OUT [SECONDS]: exit code 0, and a line that says so, if for so long (180) a request has been open, none of its tokens moved, the engine's log
got no new line and every card showed 0%. From what poly_record.py (rec/live.jsonl) and hold.sh (gpu.csv) write; 1 if it moves, or if there is too little to tell. An engine process stuck
inside a CUDA call looks like this, and nobody else would end it (johnfink8/sfnx issue 37)."""
import json, sys, time
from pathlib import Path

out, secs = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 180


def tail(f, n):
    try:
        with open(f, "rb") as h: h.seek(max(0, f.stat().st_size - n)); return h.read().decode(errors="replace").splitlines()[1:]
    except OSError: return []


now, seen = time.time(), []
for l in tail(out / "rec/live.jsonl", 4096 * secs):
    try: x = json.loads(l)
    except ValueError: continue
    if "slots" in x and x["t"] >= now - secs: seen.append(x)
logs = list(out.glob("*.engine.log"))
use = [l.split(",") for l in tail(out / "gpu.csv", 64 * 8 * secs)]
use = [(int(f[0]), int(f[4])) for f in use if len(f) == 7 and f[0].isdigit() and f[4].isdigit()]
use = [u for t, u in use if t >= use[-1][0] - secs] if use else []
moved = len(seen) < secs * .6 or seen[-1]["t"] < now - 15 or not seen[0]["slots"] or any(x["slots"] != seen[0]["slots"] for x in seen)
if moved or not logs or any(now - f.stat().st_mtime < secs for f in logs) or len(use) < 6 or any(use): sys.exit(1)
print(f"{time.strftime('%T', time.gmtime())} stands still: {len(seen[0]['slots'])} requests open, no token in {secs} s, the engine's log silent, every card at 0%")
