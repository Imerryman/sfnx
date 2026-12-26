#!/usr/bin/env python3
"""round_score.py [--weights four=2,six=1] [--veto two,one-a] [--drafts NAME=0.97,...] SET:base=RUN,RUN SET:NAME=RUN,RUN ...: what several contestants' served loads bring against the parent, over one or more sets of tasks.

Every load is fitted by itself (window_rate.py: turns an hour at equal work by the engine's windows; what a row costs from all loads of a set and phase together; one common turn), and held against the mean of its set's base loads. A load's score
is the weighted mean of its phases, a contestant's the mean of its loads. How far one load is off comes from loads of one contestant on one set, all together; two contestants closer than --near (2%) are to get more loads. Beside it the count by the
agents' turns (turns_equal.py, each set at its own mean turn), which has to point the same way within its own scatter, how long a writer stood still, the tokens a second a stream gets with its waits in it, and what one more agent adds. If two sets name
different ones, the last named set decides. --drafts: draft_factor.py's figure for sets that change the drafts."""
import json, math, re, statistics as st, subprocess, sys
from pathlib import Path
import window_rate as W

a = sys.argv[1:]; opt = lambda n, d: a.pop(a.index(n) + 1) if n in a else d
weights = {k: float(v) for k, v in (x.split("=") for x in opt("--weights", "four=2,six=1").split(","))}; veto = opt("--veto", "two,one-a").split(","); near = float(opt("--near", "2")); F = {k: float(v) for k, v in (x.split("=") for x in opt("--drafts", "").split(",") if x)}
A = {}
for x in a:
    if x.startswith("--"): continue
    (s, name), runs = x.split("=", 1)[0].split(":"), x.split("=", 1)[1].split(","); A[s, name] = runs
sets, names = list(dict.fromkeys(s for s, _ in A)), [n for n in dict.fromkeys(n for _, n in A) if n != "base"]; T95 = {1: 12.7, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 12: 2.18, 15: 2.13, 20: 2.09}
t95 = lambda df: next((T95[k] for k in sorted(T95, reverse=True) if k <= df), 12.7) if df < 30 else 1.96


def windows(s, p):   # {(name, i): log of turns an hour}
    X = {(n, i): W.stretches(r, p) for (z, n), v in A.items() if z == s for i, r in enumerate(v)}; X = {k: v for k, v in X.items() if len(v[0]) >= 8}
    if not X: return {}
    turns = [t for v in X.values() for t in v[1]]; w, r = (st.fmean(t[i] for t in turns) for i in (0, 1)); rows = st.fmean(y[2] for v in X.values() for y in v[0]); q = W.row_cost([v[0] for v in X.values()]); out = {}
    for (n, i), v in X.items(): w0, c = W.line(v[0], q, rows); out[n, i] = math.log(3600 * w0 / (w * F.get(n, 1.0) + c * r))
    return out


def turns_of(r, p): return [t for f in Path(r).glob("*.turns.jsonl") for t in map(json.loads, open(f)) if t["phase"] == p and "error" not in t]


def by_turns(s, p):
    arms = [f"{n}#{i}={r}" for (z, n), v in A.items() if z == s for i, r in enumerate(v) if any(json.loads(l)["phase"] == p for f in Path(r).glob("*.turns.jsonl") for l in open(f))]
    if not arms or p.startswith("one"): return {}
    T = [t for (z, _), v in A.items() if z == s for r in v for t in turns_of(r, p)]; written, read = st.fmean(t["n"] for t in T), st.fmean(t["new"] for t in T)   # each set at its own mean turn
    text = subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("turns_equal.py")), *arms, f"{written:.0f}", f"{read:.0f}", p], capture_output=True, text=True).stdout
    return {(m[1], int(m[2])): math.log(float(m[3])) for m in re.finditer(r"^\| \S+ \| ([^|#]+)#(\d+) \| (\d+) \(", text, re.M)}


def stream(r, p):   # tokens a second a stream, waits and pauses in it, and all of them together
    T = [t for f in Path(r).glob("*.turns.jsonl") for t in map(json.loads, open(f)) if t["phase"] == p and "error" not in t]
    if not T: return None
    who = {t["who"] for t in T}; end = min(max(t["last"] for t in T if t["who"] == w) for w in who); lo = min(t["sent"] for t in T); one = sum(t["n"] for t in T if t["last"] <= end) / (end - lo) / len(who); return one


print("| Against the parent | " + " | ".join(f"{p}, windows / turns" for p in [*weights, *veto]) + " | **Score by windows** | by turns |\n|---" * 1 + "|---" * (len(weights) + len(veto) + 2) + "|")
G = {}   # [count][name][(set, i)][phase]
for c, f in (("windows", windows), ("turns", by_turns)):
    for s in sets:
        for p in [*weights, *veto]:
            h = f(s, p); b = [v for (n, _), v in h.items() if n == "base"]
            if not b: continue
            for (n, i), v in h.items(): G.setdefault(c, {}).setdefault(n, {}).setdefault((s, i), {})[p] = 100 * (v - st.fmean(b))
score = lambda d: sum(weights[p] * d[p] for p in weights) / sum(weights.values()) if all(p in d for p in weights) else None
S = {c: {n: {k: score(d) for k, d in v.items() if score(d) is not None} for n, v in g.items()} for c, g in G.items()}; pct = lambda x: 100 * (math.exp(x / 100) - 1)
mean = lambda c, n, p: (lambda v: f"{pct(st.fmean(v)):+.1f}" if v else "-")([d[p] for d in G.get(c, {}).get(n, {}).values() if p in d])
for n in names: print(f"| {n} ({len(S['windows'].get(n, {}))} loads) | " + " | ".join(f"{mean('windows', n, p)} / {mean('turns', n, p)}" for p in [*weights, *veto]) + " | " + " | ".join(f"{pct(st.fmean(S[c][n].values())):+.1f}%" if S.get(c, {}).get(n) else "-" for c in ("windows", "turns")) + " |")
print()
for c in ("windows", "turns"):
    R = [(v - st.fmean(w)) for n, d in S.get(c, {}).items() for s in sets if len(w := [x for (z, _), x in d.items() if z == s]) > 1 for v in w]; groups = sum(len([1 for (z, _) in d if z == s]) > 1 for d in S.get(c, {}).values() for s in sets); df = len(R) - groups
    if df < 1: print(f"by {c}: one load each, nothing to say about chance"); continue
    sd = math.sqrt(sum(x * x for x in R) / df); print(f"by {c}: one load's score is off by {sd:.1f}% ({df} degrees of freedom)")
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            if S[c].get(x) and S[c].get(y):
                d = st.fmean(S[c][x].values()) - st.fmean(S[c][y].values()); e = t95(df) * sd * math.sqrt(1 / len(S[c][x]) + 1 / len(S[c][y])); print(f"  {x} against {y}: {d:+.1f}% ({d - e:+.1f} to {d + e:+.1f})" + (": closer than " + f"{near:g}%: more loads" if c == "windows" and abs(d) < near else ""))
bad = [f"{n} {p} {pct(m):+.1f}%" for n in names for p in veto if (v := [d[p] for d in G["windows"].get(n, {}).values() if p in d]) and (m := st.fmean(v)) < -2]; print("veto (more than 2% slower by windows): " + (", ".join(bad) or "none"))
order = {s: sorted(names, key=lambda n: -st.fmean([v for (z, _), v in S["windows"].get(n, {}).items() if z == s] or [-1e9])) for s in sets}
if len(sets) > 1 and names: print("ahead by windows, set by set: " + "; ".join(f"{s}: {', '.join(order[s])}" for s in sets) + ("" if len({v[0] for v in order.values()}) == 1 else f". THE SETS NAME DIFFERENT ONES: {sets[-1]} (the last named) decides, both are reported"))
print("\n| Set | | Longest a writer stood still, s: two, four, six agents | 19 in 20 replies under | Over half a second, a hundred turns |\n|---|---|---|---|---|")
for s in sets:
    for n in ["base", *names]:
        V = {p: [t.get("pause") or 0 for r in A.get((s, n), []) for t in turns_of(r, p)] for p in ("two", "four", "six")}; V = {p: sorted(v) for p, v in V.items() if v}
        if V: print(f"| {s} | {n} | " + " | ".join(", ".join(f(V[p]) if p in V else "-" for p in ("two", "four", "six")) for f in (lambda v: f"{v[-1]:.2f}", lambda v: f"{v[int(.95 * (len(v) - 1))]:.2f}", lambda v: f"{100 * sum(x > .5 for x in v) / len(v):.0f}")) + " |")
print()
for s in sets:
    for n in ["base", *names]:
        v = {p: [x for r in A.get((s, n), []) if (x := stream(r, p))] for p in ("one-a", "two", "four", "six")}; k = dict(zip(v, (1, 2, 4, 6))); got = {p: st.fmean(x) for p, x in v.items() if x}
        if got: print(f"{s}, {n}: tokens a second a stream, waits in it: " + ", ".join(f"{p} {x:.0f} ({x * k[p]:.0f} in all)" for p, x in got.items()))
