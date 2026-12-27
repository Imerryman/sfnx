#!/usr/bin/env python3
"""read_lines.py LABEL=RUN[,RUN] LABEL=RUN[,RUN] ... [LO-HI ...]: what a read takes in each arm, by the engine's own line for every bulk read (`ds41 bulk: N rows at P in C chunks, X ms`), the first arm against the others.

For a change of the reads that is too small for a load's turns: forty turns an agent phase, freely written, put a load's mean turn 9 to 17% off, but the same load holds some sixty short reads, and one load an arm says it within some 40 ms. LO-HI: groups of rows
(32-128 129-511 512-4096). In a group: milliseconds = a + b * rows + the arm's difference (least squares, all loads of an arm together), reads drawn anew 2,000 times for the interval: it knows nothing of what differs from load to load,
so take two loads an arm. Rows that the change shouldn't touch are the control: there the difference has to be none.
What such a line does not show is what the read costs the others meanwhile; window_rate.py --arms does."""
import random, re, statistics as st, sys
from pathlib import Path

LINE = re.compile(r"ds41 bulk: (\d+) rows at (\d+) in (\d+) chunks, (\d+) ms")


def reads(run):   # [(rows, ms)] of a run's folder, all its engine logs
    return [(int(m[1]), int(m[4])) for f in sorted(Path(run).glob("*.engine.log")) for l in open(f, errors="replace") if (m := LINE.match(l))]


def difference(X):   # X: [(on, rows, ms)] -> (ms at no rows, ms a row, what `on` adds), or None where one of them can't be told from the others
    A, y = [(1.0, r / 100, float(on)) for on, r, _ in X], [t for *_, t in X]
    M = [[sum(p[i] * p[j] for p in A) for j in range(3)] + [sum(p[i] * t for p, t in zip(A, y))] for i in range(3)]
    for i in range(3):
        k = max(range(i, 3), key=lambda q: abs(M[q][i])); M[i], M[k] = M[k], M[i]
        if abs(M[i][i]) < 1e-9: return None
        for q in range(3):
            if q != i: f = M[q][i] / M[i][i]; M[q] = [u - f * v for u, v in zip(M[q], M[i])]
    a, b, d = (M[i][3] / M[i][i] for i in range(3)); return a, b / 100, d


def main(args):
    arms, groups = [a.split("=", 1) for a in args if "=" in a], [tuple(map(int, a.split("-"))) for a in args if "=" not in a] or [(32, 128), (129, 511), (512, 4096)]
    if len(arms) < 2: raise SystemExit(__doc__)
    R = {k: [x for run in v.split(",") for x in reads(run)] for k, v in arms}; base = arms[0][0]
    print("| Rows | Arm | Reads | In the middle: rows, ms | At the group's middle, ms | Against the first (95%) |\n|---|---|---|---|---|---|")
    for lo, hi in groups:
        G = {k: [x for x in v if lo <= x[0] <= hi] for k, v in R.items()}; every = [r for v in G.values() for r, _ in v]
        if not every: continue
        mid = st.median(every)
        for k, v in G.items():
            what = f"| {lo} to {hi} | {k} | {len(v)} | " + (f"{st.median(r for r, _ in v):.0f}, {st.median(t for _, t in v):.0f} | " if v else "- | ")
            X = [(False, *x) for x in G[base]] + [(True, *x) for x in v]
            if k == base or min(len(v), len(G[base])) < 8 or not (d := difference(X)): print(what + ("- | - |" if k == base else "- | too few reads |")); continue
            rnd, on, off = random.Random(1), [x for x in X if x[0]], [x for x in X if not x[0]]
            D = sorted(e[2] for _ in range(2000) if (e := difference([rnd.choice(on) for _ in on] + [rnd.choice(off) for _ in off]))); at = d[0] + d[1] * mid
            print(what + f"{at + d[2]:.0f} instead of {at:.0f} | {d[2]:+.0f} ms ({D[int(.025 * len(D))]:+.0f} to {D[int(.975 * len(D))]:+.0f}), {100 * d[2] / at:+.0f}% |")


if __name__ == "__main__": main(sys.argv[1:])
