#!/usr/bin/env python3
"""stream_bill.py SOLO_RUN RUN[,RUN...] [PHASE...]: where a stream's time goes when several agents share the engine, against a stream that has it alone. SOLO_RUN: agent_bench.py with one-a, one-b (the same settings and set).

A turn's time, all from the clients' records: the client's own pause before it; what stands between its request and its first word (the engine's own time for its read is prompt_ms; what one alone needs besides its read is "first word"; the
rest is waiting); then its writing, b windows long (bursts of tokens). A window of a stream alone takes t0 seconds. Beside others it takes longer for two reasons, told apart by least squares over all turns with one, two, four
and six agents: t1 more for each other stream that writes at the same time (they share a window's rows, or their windows take turns on the stages), and s seconds for each second in which OTHERS are being read. And a stream may
get fewer words from a window than alone: the plan divides the rows. "The rest" is what the fit leaves over. Each line says what the stream's rate, waits included, would be if that one thing were gone."""
import json, statistics as st, sys
from pathlib import Path


def solve(A, y):   # least squares by the normal equations
    n = len(A[0]); M = [[sum(r[i] * r[j] for r in A) + (1e-9 if i == j else 0) for j in range(n)] + [sum(r[i] * t for r, t in zip(A, y))] for i in range(n)]
    for i in range(n):
        k = max(range(i, n), key=lambda q: abs(M[q][i])); M[i], M[k] = M[k], M[i]
        for j in range(n):
            if j != i: f = M[j][i] / M[i][i]; M[j] = [x - f * z for x, z in zip(M[j], M[i])]
    return [M[i][n] / M[i][i] for i in range(n)]


def turns(run, phases):
    T = [t for f in sorted(Path(run).glob("*.turns.jsonl")) for t in map(json.loads, open(f)) if "error" not in t]; out = {}
    for p in phases:
        X = sorted((t for t in T if t["phase"] == p), key=lambda t: t["sent"])
        if not X: continue
        end = min(max(t["last"] for t in X if t["who"] == w) for w in {t["who"] for t in X}); prev = {}
        for t in X:
            t["read"] = min(t["first"], (t.get("prompt_ms") or 0) / 1e3); t["gap"] = t["sent"] - prev[t["who"]] if t["who"] in prev else None; prev[t["who"]] = t["last"]
            t["a"], t["b"], t["w"] = t["sent"] + t["first"], t["last"], max(1, t["bursts"] - 1)
        for t in X:
            d = max(1e-6, t["b"] - t["a"]); O = [u for u in X if u["who"] != t["who"]]; over = lambda lo, hi: max(0.0, min(t["b"], hi) - max(t["a"], lo))
            t["beside"] = sum(over(u["a"], u["b"]) for u in O) / d; t["others"] = sum(over(u["a"] - 0.05 - u["read"], u["a"] - 0.05) for u in O)
        out[p] = [t for t in X if t["last"] <= end + 1e-6 and t["n"] > 8]
    return out


def main():
    solo = turns(sys.argv[1], ["one-a", "one-b", "one-c"]); alone = [t for v in solo.values() for t in v]; runs = sys.argv[2].split(","); phases = sys.argv[3:] or ["two", "four", "six"]
    P = {p: [] for p in phases}
    for r in runs:
        for p, v in turns(r, phases).items(): P[p] += v
    k0 = st.median(t["first"] - t["read"] for t in alone); perw = sum(t["n"] - 1 for t in alone) / sum(t["w"] for t in alone)
    X = alone + [t for v in P.values() for t in v]
    t0, t1, s = solve([[t["w"], t["w"] * t["beside"], t["others"]] for t in X], [t["b"] - t["a"] for t in X])
    solo_rate = sum(t["n"] for t in alone) / sum((t["gap"] or 0) + t["first"] + t["b"] - t["a"] for t in alone)
    print(f"alone: {len(alone)} turns; first word {1e3 * k0:.0f} ms beside its read; a window {1e3 * t0:.1f} ms, {perw:.2f} tokens; {(sum(t['n'] - 1 for t in alone) / sum(t['b'] - t['a'] for t in alone)):.0f} tokens/s while it writes, {solo_rate:.0f} with reads and pauses included")
    print(f"beside others: a window {1e3 * t1:.1f} ms longer for each other stream that writes; {s:.2f} s of standing still a second in which others are read")
    print("\n| | " + " | ".join(f"{p} agents: seconds a turn | % | the rate without it, tokens/s" for p in phases if P[p]) + " |\n|---" + "|---|---|---" * sum(bool(P[p]) for p in phases) + "|"); rows, rate = {}, {}
    for p in phases:
        v = P[p]
        if not v: continue
        m = lambda f: st.fmean(f(t) for t in v); g = st.fmean(t["gap"] for t in v if t["gap"] is not None); n, w = m(lambda t: t["n"]), m(lambda t: t["w"]); need = m(lambda t: (t["n"] - 1) / perw)
        parts = {"waits before its read": m(lambda t: max(0.0, t["first"] - t["read"] - k0)), "its own read": m(lambda t: t["read"]), "its first word (as alone)": m(lambda t: min(k0, t["first"] - t["read"])),
                 "writes, as if alone": need * t0, "stands still while others are read": s * m(lambda t: t["others"]), "windows take longer, shared with others": t1 * m(lambda t: t["w"] * t["beside"]),
                 "more windows for the same words": (w - need) * t0, "the client's own pause": g}
        total = g + m(lambda t: t["first"] + t["b"] - t["a"]); parts["the rest"] = total - sum(parts.values()); rate[p] = n / total
        for k, x in parts.items(): rows.setdefault(k, []).append(f"{x:.2f} | {100 * x / total:.0f}% | " + ("" if k in ("writes, as if alone", "its own read", "its first word (as alone)") else f"{n / (total - x):.0f}"))
        rows.setdefault("**all**", []).append(f"**{total:.2f}** | {len(v)} turns | **{rate[p]:.0f}**")
    for k, v in rows.items(): print(f"| {k} | " + " | ".join(v) + " |")
    print("a stream's rate with everything included: " + ", ".join(f"{p} {x:.0f}" for p, x in rate.items()) + f" tokens/s; alone {solo_rate:.0f}")


if __name__ == "__main__": main()
