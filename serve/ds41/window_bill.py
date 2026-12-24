#!/usr/bin/env python3
"""window_bill.py RUN[@PHASE,...]...: what a window's time is made of when one, two, four or six agents write, from the engine's own accounts (FNX_DS41_BUSY=1, FNX_BATCH_TRACE=1) and the clients' records of the same run.

Each line `sfnx busy A to B s` covers about five seconds: what each stage did (compute, waiting for the CPU's experts, drafting, waiting for the other stage, idle), how many windows went through and how long one was in
each stage. Two groups of streams are on their way at once, so a window comes round every 2 x T / windows; a lone stream's every T / windows. What a window takes on its own way (both stages and the draft) comes from the
line itself; reads are not in it. How that splits into the cards and the CPU is counted from the lines in which hardly anybody was read, and by least squares over all of them (rows of windows, lanes, rows read)."""
import json, re, statistics as st, sys
from pathlib import Path

LINE = re.compile(r"sfnx busy ([\d.]+) to ([\d.]+) s: stage 0 compute (\d+)% wait-cpu (\d+)% draft (\d+)% wait-other-stage (\d+)% idle (\d+)%; stage 1 compute (\d+)% wait-cpu (\d+)% draft (\d+)% wait-other-stage (\d+)% idle (\d+)%; cpu pool busy (\d+)% of (\d+) ms; windows (\d+), a pass ([\d.]+) and ([\d.]+) ms(?:; (\d+) drains)?")


def solve(A, y):   # least squares by the normal equations
    n = len(A[0]); M = [[sum(r[i] * r[j] for r in A) + (1e-9 if i == j else 0) for j in range(n)] + [sum(r[i] * t for r, t in zip(A, y))] for i in range(n)]
    for i in range(n):
        k = max(range(i, n), key=lambda q: abs(M[q][i])); M[i], M[k] = M[k], M[i]
        for j in range(n):
            if j != i: f = M[j][i] / M[i][i]; M[j] = [x - f * z for x, z in zip(M[j], M[i])]
    return [M[i][n] / M[i][i] for i in range(n)]


def intervals(run, phases):
    T = [t for f in sorted(Path(run).glob("*.turns.jsonl")) for t in map(json.loads, open(f)) if "error" not in t]
    P = {p: (min(t["sent"] for t in T if t["phase"] == p), max(t["last"] for t in T if t["phase"] == p)) for p in phases if any(t["phase"] == p for t in T)}
    W = [(t["sent"] + t["first"], t["last"]) for t in T]; R = [(t["sent"] + t["first"] - min(t["first"], (t.get("prompt_ms") or 0) / 1e3), t["sent"] + t["first"]) for t in T]
    lanes = rows = tokens = bulk = reads = plans = 0; out = []
    for l in open(sorted(Path(run).glob("*.engine.log"))[0], errors="replace"):
        if m := re.match(r"batch acceptance: lane \d+ source \w+ offered (\d+) accepted (\d+) tokens (\d+)", l): lanes += 1; rows += 1 + int(m[1]); tokens += int(m[3])
        elif l.startswith("batch plan:"): plans += 1
        elif m := re.match(r"ds41 bulk: (\d+) rows .*?, (\d+) ms,", l): bulk += int(m[1]); reads += int(m[2])
        elif m := LINE.search(l):
            v = m.groups(); a, b, ms = float(v[0]), float(v[1]), float(v[13]); s = [float(x) / 100 * ms for x in v[2:12]]; n = int(v[14])
            for p, (lo, hi) in P.items():
                if a >= lo - .5 and b <= hi + .5 and n > 5:
                    over = lambda V: sum(max(0.0, min(y, b) - max(x, a)) for x, y in V) / (b - a)
                    out.append(dict(phase=p, T=ms, W=n, lanes=lanes, rows=rows, tokens=tokens, bulk=bulk, reads=reads, compute=(s[0], s[5]), cpu=(s[1], s[6]), draft=s[2] + s[7], other=(s[3], s[8]), idle=(s[4], s[9]),
                                    pool=float(v[12]), path=(float(v[15]), float(v[16])), drains=int(v[17] or 0), writers=over(W), reading=over(R)))
            lanes = rows = tokens = bulk = reads = plans = 0
    return out


if __name__ == "__main__":
    X = []
    for a in sys.argv[1:]:
        run, _, ph = a.partition("@"); X += intervals(run, (ph or "one-a,one-b,two,four,six").split(","))
    name = lambda p: "one" if p.startswith("one") else p
    print("| Agents | Lines | Writing at once | Lanes a window | Rows a window | A window comes round, ms | Its own way: stage 0 + stage 1 + draft | Cards wait for the CPU, % of the time (both) | CPU pool busy | Somebody is read, % of the time |\n|---|---|---|---|---|---|---|---|---|---|")
    for p in ("one", "two", "four", "six"):
        v = [x for x in X if name(x["phase"]) == p]
        if not v: continue
        S = lambda f: sum(f(x) for x in v); W, T = S(lambda x: x["W"]), S(lambda x: x["T"]); g = 1 if p == "one" else 2
        print(f"| {p} | {len(v)} | {S(lambda x: x['writers'] * x['T']) / T:.2f} | {S(lambda x: x['lanes']) / W:.2f} | {S(lambda x: x['rows']) / W:.2f} | {g * T / W:.1f} | {S(lambda x: x['path'][0] * x['W']) / W:.1f} + {S(lambda x: x['path'][1] * x['W']) / W:.1f} + {S(lambda x: x['draft']) / W:.1f} "
              f"| {100 * S(lambda x: x['cpu'][0]) / T:.0f}, {100 * S(lambda x: x['cpu'][1]) / T:.0f} | {S(lambda x: x['pool'] * x['T']) / T:.0f}% | {100 * S(lambda x: min(1, x['reading']) * x['T']) / T:.0f}% |")
    print()
    cols = ("windows", "lanes more", "rows", "rows read (100)", "reads (1 s)")
    A = [[x["W"], x["lanes"] - x["W"], x["rows"] - x["lanes"], x["bulk"] / 100, x["reads"] / 1e3] for x in X]
    print("least squares over", len(X), "lines, ms for each:", "; ".join(cols))
    for k, f in (("compute, both stages", lambda x: sum(x["compute"])), ("waiting for the CPU, both", lambda x: sum(x["cpu"])), ("draft", lambda x: x["draft"]), ("waiting for the other stage, both", lambda x: sum(x["other"])), ("idle, both", lambda x: sum(x["idle"])),
                 ("own way (both stages' pass)", lambda x: sum(x["path"]) * x["W"])):
        b = solve(A, [f(x) for x in X]); print(f"  {k:36s} " + "  ".join(f"{c:8.2f}" for c in b))
