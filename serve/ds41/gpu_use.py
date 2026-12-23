#!/usr/bin/env python3
"""gpu_use.py RUN_DIR...: each card's use (nvidia-smi: the share of the time in which any kernel runs) and power, a row a phase of agent_bench.py, from hold.sh's gpu.csv. It says that a card has something to do, not how
much: stage_share.py asks the engine. A long read alone leaves the second stage idle by the model's design: above layer 20 only a prompt's last rows are needed."""
import calendar, csv, json, sys, time
from pathlib import Path


def use(d):   # -> [(phase, seconds, {card: (use, watts)})]
    d = Path(d); P = [json.loads(l) for f in sorted(d.glob("*.phases.jsonl")) for l in open(f)]
    if not P or not (d / "gpu.csv").exists(): return []
    began = calendar.timegm(time.strptime(time.strftime("%Y-%m-%d ", time.gmtime(P[0]["at"])) + open(d / "hold.log").readline()[:8], "%Y-%m-%d %H:%M:%S"))
    if began > P[0]["at"]: began -= 86400   # (it began before midnight)
    R = [(began + float(r["t"]), int(r["idx"]), float(r["util"]), float(r["power"])) for r in csv.DictReader(open(d / "gpu.csv")) if (r["util"] or "").replace(".", "").isdigit()]
    out = []
    for p in P:
        got = {}
        for t, k, u, w in R:
            if p["at"] + 2 <= t <= p["at"] + p["secs"] - 2: got.setdefault(k, []).append((u, w))
        if got: out.append((p["phase"], p["secs"], {k: tuple(sum(x[i] for x in v) / len(v) for i in (0, 1)) for k, v in sorted(got.items())}))
    return out


if __name__ == "__main__":
    for d in sys.argv[1:] or sys.exit(__doc__):
        print(f"{Path(d).name}: % of the time in use, a card each | mean | watts")
        for p, secs, g in use(d):
            print(f"  {p:9s}{secs:5.0f} s  " + " ".join(f"{u:3.0f}" for u, _ in g.values()) + f" | {sum(u for u, _ in g.values()) / len(g):3.0f} | " + " ".join(f"{w:3.0f}" for _, w in g.values()))
