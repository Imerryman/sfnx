#!/usr/bin/env python3
"""Does one side make agents wait longer for a first word than the other? Reads the loads of first_words.py, each side's in the order of their moments: python3 first_judge.py --parent RUN... --other RUN... [--frozen frozen.json --name X].

THE RULE (written on 25 December 2026, 22:58 UTC, before the first load; polly had it at 23:03). Over the turns that count, the other side against the parent:
  1. the mean first word, each turn held against the same turn of the other side; its scatter from the differences of the pairs of rounds, that is, from different starting moments,
  2. 19 in 20 first words, over all counted turns of a side together; its scatter by drawing the pairs of rounds anew 10,000 times.
HARM: in at least one of the two the other side is more than 5% later, and the one-sided 95% bound lies above 0.
NO HARM: in both at most 5% later, and the bound rules out more than 10% for the mean and more than 15% for 19 in 20.
NOT TOLD: everything else; then two more loads with eight new moments, once.
Exit code 0 no harm, 1 harm, 2 not told, 3 a load is not what it has to be: then nothing is calculated.

Judging nobody: the kinds of turns (short: under 1,024 tokens to read; long reads that no other long one met for half a second; those that met one), turns an hour with every turn weighted alike, a writer's longest pause."""
import argparse, json, random, statistics as st, sys
from pathlib import Path

LATE, MEAN_MOST, Q_MOST, LONG, MEET, DRAWS, FEWEST = 5.0, 10.0, 15.0, 1024, 0.5, 10_000, 8   # (fewer pairs of rounds than eight tell nothing about their scatter)
T95 = {3: 2.353, 5: 2.015, 7: 1.895, 9: 1.833, 11: 1.796, 15: 1.753, 19: 1.729, 23: 1.714, 31: 1.696}   # one-sided 95%, Student's t, by degrees of freedom
q95 = lambda v: sorted(v)[min(len(v) - 1, int(.95 * len(v)))]   # (as script_score.py takes it)
fnx = lambda f: {k: v for l in Path(f).read_text(errors="replace").splitlines() if l.startswith("FNX_") and "_REPLIES_" not in l for k, v in (l.split("=", 1),)}


class Bad(Exception): pass


def load(run):   # -> its head, {moment: round}; raises if it doesn't count
    f = sorted(Path(run).glob("*.k.jsonl")); X = [json.loads(l) for l in f[0].read_text().splitlines()] if f else []; name = Path(run).name
    if not X or "moments" not in X[0]: raise Bad(f"{name}: no record of first_words.py")
    if not X[-1].get("end") or X[-1]["faults"]: raise Bad(f"{name}: it didn't come to its end, or has faults: {X[-1].get('faults')}")
    if wrong := [x for x in X if "kind" in x and not x["same"]]: raise Bad(f"{name}: {len(wrong)} replies aren't the recorded ones")
    rounds = {x["moment"]: dict(x, rows=[]) for x in X if "barrier" in x}
    if sorted(rounds) != sorted(X[0]["moments"]): raise Bad(f"{name}: rounds {sorted(rounds)} for moments {X[0]['moments']}")
    for x in X:
        if x.get("kind") in ("counted", "behind"): rounds[x["moment"]]["rows"].append(x)
    if thin := [m for m, r in rounds.items() if {x["who"] for x in r["rows"] if x["kind"] == "counted"} != set(r["late"])]: raise Bad(f"{name}: not everybody has a counted turn in moments {thin}")
    return X[0], rounds


def pairs(parent, other):   # -> [(moment, the parent's round, the other's)], if both sides played the same
    P, O = ([load(r) for r in side] for side in (parent, other)); heads = [h for h, _ in P + O]
    for k in ("script", "phase", "half", "secs", "apart", "seed", "client", "own"):
        if len({h[k] for h in heads}) != 1: raise Bad(f"the loads differ in {k}: {[h[k] for h in heads]}")
    p, o = ({}, {})
    for side, L in ((p, P), (o, O)):
        for _, R in L:
            if set(side) & set(R): raise Bad(f"a moment twice on one side: {sorted(set(side) & set(R))}")
            side.update(R)
    if set(p) != set(o): raise Bad(f"other moments: {sorted(p)} and {sorted(o)}")
    for m in p:
        if (p[m]["late"], p[m]["lo"]) != (o[m]["late"], o[m]["lo"]): raise Bad(f"moment {m} isn't the same on both sides")
    return [(m, p[m], o[m]) for m in sorted(p)]


counted = lambda r: [x for x in r["rows"] if x["kind"] == "counted"]
def usual(values): return {t: st.fmean(st.fmean(v) for v in sides.values()) for t, sides in values.items()}   # {turn: {side: [values]}} -> a turn's mean, either side weighing the same


def judge(R):   # -> dict(verdict, mean, q): each (percent later, lower bound, upper bound)
    by = {}
    for _, p, o in R:
        for side, r in ((0, p), (1, o)):
            for x in counted(r): by.setdefault((x["who"], x["k"]), {}).setdefault(side, []).append(x["first"])
    mu = usual(by); off = lambda r: st.fmean(x["first"] - mu[x["who"], x["k"]] for x in counted(r)); D = [off(o) - off(p) for _, p, o in R]; base = st.fmean(x["first"] for _, p, _ in R for x in counted(p)); d, e = st.fmean(D), st.stdev(D) / len(D) ** .5
    t = T95.get(len(D) - 1) or T95[max([k for k in T95 if k <= len(D) - 1], default=3)]; mean = tuple(100 * v / base for v in (d, d - t * e, d + t * e))
    F = [([x["first"] for x in counted(p)], [x["first"] for x in counted(o)]) for _, p, o in R]; later = lambda S: 100 * (q95([v for _, o in S for v in o]) / q95([v for p, _ in S for v in p]) - 1); r = random.Random(1); B = sorted(later(r.choices(F, k=len(F))) for _ in range(DRAWS)); q = later(F), B[int(.05 * DRAWS)], B[int(.95 * DRAWS)]
    enough = len(R) >= FEWEST; harm = enough and any(v > LATE and lo > 0 for v, lo, _ in (mean, q)); fine = enough and all(v <= LATE for v, _, _ in (mean, q)) and mean[2] <= MEAN_MOST and q[2] <= Q_MOST
    return dict(verdict="HARM" if harm else "NO HARM" if fine else "NOT TOLD", mean=mean, q=q, base=base, q_parent=q95([v for p, _ in F for v in p]), n=[sum(len(p) for p, _ in F), sum(len(o) for _, o in F)])


def kinds(rounds):   # [(kind, row)] of a side's counted turns
    out = []
    for r in rounds:
        big = [x for x in r["rows"] if x["usual"] >= LONG]
        for x in counted(r):
            a, b = x["sent"], x["sent"] + x["first"]; met = any(y is not x and min(b, y["sent"] + y["first"]) - max(a, y["sent"]) > MEET for y in big); out.append(("short" if x["usual"] < LONG else "long, met another" if met else "long, alone", x))
    return out


def rate(R):   # turns an hour of all agents, every turn weighted alike -> parent's, other's
    by = {}
    for _, p, o in R:
        for side, r in ((0, p), (1, o)):
            for x in counted(r): by.setdefault((x["who"], x["k"]), {}).setdefault(side, []).append(x["done"] - x["sent"])
    both = [v for v in by.values() if len(v) == 2]; who = len({w for w, _ in by}); return [3600 * who / st.fmean(st.fmean(v[s]) for v in both) for s in (0, 1)]


def settings(runs, want):   # did the running engines have what was frozen?
    for r in runs:
        had = fnx(Path(r) / "ran.env"); w = {k: v for k, v in want.items() if k.startswith("FNX_") and "_REPLIES_" not in k}
        if x := sorted(k for k in had.keys() | w.keys() if had.get(k) != w.get(k)): raise Bad(f"{Path(r).name}: other settings than the frozen ones: {', '.join(x)}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--parent", nargs="+", required=True); ap.add_argument("--other", nargs="+", required=True); ap.add_argument("--frozen"); ap.add_argument("--name", default="X"); a = ap.parse_args()
    try:
        R = pairs(a.parent, a.other)
        if a.frozen: C = json.loads(Path(a.frozen).read_text())["configs"]; settings(a.parent, C["parent"]["env"]); settings(a.other, C[a.name]["env"])
    except (Bad, OSError, KeyError, ValueError) as e: print(f"NOTHING IS CALCULATED: {e}"); return 3
    J = judge(R); one = lambda v: f"{v[0]:+.1f}% ({v[1]:+.1f} to {v[2]:+.1f})"; n = a.name
    print(f"{len(R)} starting moments, counted turns: parent {J['n'][0]}, {n} {J['n'][1]}\n\n| First words, {n} against the parent | Parent | {n} | Later by (one-sided 95% bounds) | Harm from | Must rule out |\n|---|---:|---:|---:|---:|---:|")
    print(f"| mean | {J['base']:.2f} s | {J['base'] * (1 + J['mean'][0] / 100):.2f} s | {one(J['mean'])} | over {LATE:.0f}% | over {MEAN_MOST:.0f}% |\n| 19 in 20 | {J['q_parent']:.2f} s | {J['q_parent'] * (1 + J['q'][0] / 100):.2f} s | {one(J['q'])} | over {LATE:.0f}% | over {Q_MOST:.0f}% |\n\n**{J['verdict']}**\n")
    K = [kinds([r[1] for r in R]), kinds([r[2] for r in R])]; print("| Kind of turn | | Turns | First word, s | Its own reading | Waiting |\n|---|---|---:|---:|---:|---:|")
    for k in ("short", "long, alone", "long, met another"):
        for who, L in zip(("parent", n), K):
            V = [x for y, x in L if y == k]; own = st.fmean(x["prompt_ms"] / 1000 for x in V) if V else 0; f = st.fmean(x["first"] for x in V) if V else 0; print(f"| {k} | {who} | {len(V)} ({100 * len(V) / len(L):.0f}%) | {f:.2f} | {own:.2f} | {f - own:.2f} |")
    r = rate(R); print(f"\nturns an hour, every turn weighted alike: parent {r[0]:.0f}, {n} {r[1]:.0f} ({100 * (r[1] / r[0] - 1):+.1f}%); a writer stood still at most {max(x['pause'] or 0 for _, x in K[0]):.2f} s with the parent, {max(x['pause'] or 0 for _, x in K[1]):.2f} s with {n}")
    print("read again on the way back (tokens beyond a turn's own): " + ", ".join(f"{w} {sum(max(0, x['new'] - x['usual']) for _, x in L)}" for w, L in zip(("parent", n), K)))
    print("a pair of rounds each, mean first word, s: " + "; ".join(f"{m}: {st.fmean(x['first'] for x in counted(p)):.2f} {st.fmean(x['first'] for x in counted(o)):.2f}" for m, p, o in R))
    return {"NO HARM": 0, "HARM": 1, "NOT TOLD": 2}[J["verdict"]]


if __name__ == "__main__": sys.exit(main())
