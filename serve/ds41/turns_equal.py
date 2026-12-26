"""turns_equal.py LABEL=RUN[,RUN] LABEL=RUN[,RUN] [WRITTEN READ [PHASE...]]: turns an hour if every turn wrote and read as much, whichever model: from the clients' records, turn by turn.
A turn: first words after F = a[phase] + b * its new tokens; then its reply at v0[phase] tokens a second, and c seconds longer for each token OTHERS read meanwhile (their request to their first word, shared out evenly);
then the pause to the agent's next request. Least squares, b and c one a model, a and v0 one a phase. For equal turns the others read (N - 1) * READ tokens a cycle, the part of it that falls into the writing counts:
solved by going round. Intervals: whole turns drawn anew, 1,000 times. The last lines check it: the same sum at each arm's own mean turn, against the turns that were counted.

For two models, or arms whose turns differ much in length. window_rate.py --arms holds arms of one model against each other more sharply (windows from the engine's log), but it takes the time between two turns for a cost
of the tokens read: with turns of 72 tokens against 279 it put one model 11% ahead where the turns themselves say 59%."""
import json, random, statistics as st, sys
from pathlib import Path
arms = [a.split("=", 1) for a in sys.argv[1:] if "=" in a]; rest = [a for a in sys.argv[1:] if "=" not in a]; nums = [float(x) for x in rest if x.replace(".", "").isdigit()]; W, R = nums or (150, 350)
phases = [x for x in rest if not x.replace(".", "").isdigit()] or ["two", "three", "six"]; N = dict(two=2, three=3, four=4, five=5, six=6, eight=8, ten=10)
there = [{json.loads(l)["phase"] for f in Path(r).glob("*.turns.jsonl") for l in open(f)} for _, rs in arms for r in rs.split(",")]; phases = [p for p in phases if all(p in t for t in there)]
if not phases: sys.exit("no phase that every arm has")
def solve(A, y):   # least squares by the normal equations
    n = len(A[0]); M = [[sum(r[i] * r[j] for r in A) + (1e-9 if i == j else 0) for j in range(n)] + [sum(r[i] * t for r, t in zip(A, y))] for i in range(n)]
    for i in range(n):
        k = max(range(i, n), key=lambda q: abs(M[q][i])); M[i], M[k] = M[k], M[i]
        for j in range(n):
            if j != i: f = M[j][i] / M[i][i]; M[j] = [x - f * z for x, z in zip(M[j], M[i])]
    return [M[i][n] / M[i][i] for i in range(n)]
def load(runs): return [one_load(r) for r in runs.split(",")]   # RUN or RUN,RUN: several loads of one arm, each fitted by itself; the arm's figure is the mean of theirs
def one_load(run):
    T = [t for f in sorted(Path(run).glob("*.turns.jsonl")) for t in map(json.loads, open(f)) if t["phase"] in phases and "error" not in t]; out = {p: [] for p in phases}
    for p in phases:
        X = [t for t in T if t["phase"] == p]; end = min(max(t["last"] for t in X if t["who"] == w) for w in {t["who"] for t in X})   # while everybody is at it
        for t in X:
            a, b = t["sent"] + t["first"], t["last"]
            o = sum(u["new"] * max(0.0, min(b, u["sent"] + u["first"]) - max(a, u["sent"])) / u["first"] for u in X if u["who"] != t["who"] and u["first"] > 0)
            nxt = min((u["sent"] for u in X if u["who"] == t["who"] and u["sent"] >= t["last"]), default=None)
            if t["sent"] <= end: out[p].append(dict(first=t["first"], new=t["new"], n=t["n"] - 1, write=b - a, others=o, gap=None if nxt is None else nxt - t["last"]))
    return out
def fit(D):
    k = len(phases); one = lambda p: [1.0 if q == p else 0.0 for q in phases]
    X = [(p, t) for p in phases for t in D[p]]
    f = solve([one(p) + [t["new"]] for p, t in X], [t["first"] for p, t in X])
    g = solve([[x * t["n"] for x in one(p)] + [t["others"]] for p, t in X], [t["write"] for p, t in X])
    return {p: (f[i], f[k], g[i], g[k], st.mean(t["gap"] for t in D[p] if t["gap"] is not None)) for i, p in enumerate(phases)}
def turns(m, n, w, r):
    a, b, s, c, gap = m; T = a + b * r + gap + w * s
    for _ in range(200):
        write = w * s + c * (n - 1) * r * min(1.0, write / T if _ else 1.0); T = a + b * r + gap + write
    return 3600 * n / T, T - gap, a + b * r, w / write
random.seed(2); D = {k: load(r) for k, r in arms}; M = {k: [fit(d) for d in v] for k, v in D.items()}
B = {k: [[fit({p: [random.choice(x) for _ in x] for p, x in d.items()}) for d in v] for _ in range(1000)] for k, v in D.items()}
mean = lambda ms, p, i=0: st.mean(turns(m[p], N[p], W, R)[i] for m in ms)
print(f"every turn {W:.0f} tokens written, {R:.0f} read\n| Agents | Arm | Turns an hour (95%) | Against the first | A turn, s | First word, s | Writing, tok/s | Turns there |\n|---|---|---|---|---|---|---|---|")
for p in phases:
    base = arms[0][0]
    for k, _ in arms:
        v = [mean(M[k], p, i) for i in range(4)]; b = sorted(mean(ms, p) for ms in B[k]); d = sorted(mean(x, p) / mean(y, p) - 1 for x, y in zip(B[k], B[base]))
        print(f"| {p} | {k} | {v[0]:.0f} ({b[25]:.0f} to {b[-26]:.0f}) | " + ("-" if k == base else f"{100 * (v[0] / mean(M[base], p) - 1):+.0f}% ({100 * d[25]:+.0f} to {100 * d[-26]:+.0f})") + f" | {v[1]:.1f} | {v[2]:.2f} | {v[3]:.0f} | {sum(len(d[p]) for d in D[k])} |")
for k, _ in arms:   # does it give back what was seen?
    for n, (m, d) in enumerate(zip(M[k], D[k])):
        print(f"{k}{'' if len(M[k]) == 1 else f', load {n + 1}'}: a read of 350 holds each of the others up for %.0f ms, its own first word %.0f ms;" % (350e3 * m[phases[0]][3], 350e3 * m[phases[0]][1]), "check, turns an hour at the arm's own mean turn against the count:",
              ", ".join(f"{p} {turns(m[p], N[p], st.mean(t['n'] for t in d[p]), st.mean(t['new'] for t in d[p]))[0]:.0f} against {3600 * N[p] / (st.mean(t['first'] + t['write'] for t in d[p]) + m[p][4]):.0f}" for p in phases))
