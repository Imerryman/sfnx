#!/usr/bin/env python3
"""window_rate.py RUN_DIR...: how many windows a second the engine makes in each phase of agent_bench.py, how many streams share one and how many rows it carries, from its own log (FNX_BATCH_TRACE=1, FNX_DS41_BUSY=1).
Neither the replies' lengths nor how well a text can be guessed move the first figure, so it is the steadiest one to hold two settings against each other by; rows say whether the windows were alike. Only stretches of the
busy report (five seconds) that lie wholly inside a phase count. A stream alone on the engine's solo path writes no line a window: phases with one agent are left out."""
import json, re, sys
from pathlib import Path

LANE = re.compile(r"batch acceptance: lane \d+ source \w+ offered (\d+) accepted (\d+) tokens (\d+)")
BUSY = re.compile(r"sfnx busy ([\d.]+) to ([\d.]+) s:")


def rates(run):   # -> {phase: dict(secs, windows, passes, offered, kept, tokens)}; a window: one stream's part of a pass
    out = {}
    for t in Path(run).glob("*.turns.jsonl"):
        log, span = t.with_name(t.name[:-len(".turns.jsonl")] + ".engine.log"), {}
        for r in map(json.loads, open(t)):
            if "error" not in r: a, b = span.get(r["phase"], (1e18, 0.0)); span[r["phase"]] = (min(a, r["sent"]), max(b, r["last"]))
        if not log.exists(): continue
        got, fresh = [0] * 5, True   # windows, passes, offered, kept, tokens since the last busy line
        for l in open(log, errors="replace"):
            if m := LANE.match(l): got = [got[0] + 1, got[1] + fresh, *(x + int(y) for x, y in zip(got[2:], m.groups()))]; fresh = False
            elif l.startswith("batch plan"): fresh = True
            elif m := BUSY.match(l):
                a, b = float(m[1]), float(m[2])
                for p, (lo, hi) in span.items():
                    if lo <= a and b <= hi:
                        d = out.setdefault(p, dict(secs=0.0, windows=0, passes=0, offered=0, kept=0, tokens=0)); d["secs"] += b - a
                        for k, v in zip(("windows", "passes", "offered", "kept", "tokens"), got): d[k] += v
                got = [0] * 5
    return out


if __name__ == "__main__":
    print("| Run | Phase | Windows a second | Streams a pass | Rows a window | Drafts kept | Tokens a window | Tokens a second |\n|---|---|---|---|---|---|---|---|")
    for d in sys.argv[1:] or sys.exit(__doc__):
        for p, x in rates(d).items():
            if x["windows"] and not p.startswith(("open", "one")):
                w = x["windows"]
                print(f"| {Path(d).name} | {p} | {w / x['secs']:.1f} | {w / x['passes']:.2f} | {1 + x['offered'] / w:.2f} | {x['kept'] / w:.2f} of {x['offered'] / w:.2f} | {x['tokens'] / w:.2f} | {x['tokens'] / x['secs']:.0f} |")
