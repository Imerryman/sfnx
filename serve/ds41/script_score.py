#!/usr/bin/env python3
"""script_score.py SPEC.json: who of several contestants gets the same script done fastest (script_bench.py play: the same prompts and the same replies for everybody). Only the clock counts: an agent's own time for its piece, added up as turns an hour.

SPEC: {"sets": {"usual": {"parent": [RUN, RUN], "NAME": [RUN, RUN], ...}, "real": {...}}, "decides": "real", "loads": 2, "close": 1.1, "checked": {"NAME": {"answers": "passed", "memory": "passed"}}}
      close: two contestants nearer to each other than this, in percent, get more loads: written down from the scatter of equal loads before the first contestant's load. checked: what other runs have shown; anything not named is "not measured".

A load counts only if every request ended, every reply was the recorded one and nobody ran out of script. A set's score: the gain over the parent's mean with four agents (twice) and with six (once), plain percent; both sets weigh the same. An order is
printed only when every cell has its loads and every contestant has passed every rule; if the sets name different winners, both are told and `decides` decides. "Not measured" is not "passed"."""
import json, math, random, statistics as st, sys
from itertools import combinations
from pathlib import Path

WEIGHT = dict(four=2, six=1); RULES = ("two agents not over 2% slower", "one agent not over 2% slower", "no more than 4% fewer turns anywhere", "first words, 19 in 20, not later beyond chance", "longest first word not over twice as long", "no writer still for over 1.0 s", "answers", "free memory")
T = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 12: 2.18, 16: 2.12, 20: 2.09, 30: 2.04}


def load(run):   # -> {phase: dict(valid, turns_h, why)}, {phase: {(agent, turn): row}}
    d = Path(run); P, K = {}, {}
    for f in d.glob("*.script.jsonl"):
        for x in map(json.loads, open(f)): P[x["phase"]] = dict(valid=x["valid"], turns_h=x["turns_h"], why=f"{x['errors']} failed, {x['other']} other replies, out of script: {x['ran_out'] or 'nobody'}")
    for f in d.glob("*.k.jsonl"):
        for x in map(json.loads, open(f)):
            if x.get("counted"): K.setdefault(x["phase"], {})[x["who"], x["k"]] = x
    return P, K


def main():
    S = json.loads(Path(sys.argv[1]).read_text()); sets, close, need = S["sets"], S.get("close"), S.get("loads", 2); names = list(dict.fromkeys(n for s in sets.values() for n in s if n != "parent")); D = {(s, n): [load(r) for r in rs] for s, a in sets.items() for n, rs in a.items()}
    if S.get("decides") not in sets: sys.exit("decides: which set decides if they differ?")
    if close is None: print("NO THRESHOLD: `close` has to be written down from the scatter of equal loads first\n")
    missing = []; print("| Set | | Load | " + " | ".join(("four", "six", "two", "one")) + " |\n|---|---|---|---|---|---|---|")
    for (s, n), loads in D.items():
        for i, (P, _) in enumerate(loads): print(f"| {s} | {n} | {i + 1} | " + " | ".join((f"{P[p]['turns_h']:.0f}" if P[p]["valid"] else f"DOES NOT COUNT ({P[p]['why']})") if p in P else "-" for p in ("four", "six", "two", "one")) + " |")
    good = lambda s, n, p: [P[p]["turns_h"] for P, _ in D.get((s, n), []) if p in P and P[p]["valid"]]
    for s in sets:
        for n in ["parent", *names]:
            for p in WEIGHT:
                if len(good(s, n, p)) < need: missing.append(f"{s}/{n}/{p}: {len(good(s, n, p))} of {need} loads")
    gain = lambda s, n, p: 100 * (st.fmean(good(s, n, p)) / st.fmean(good(s, "parent", p)) - 1) if good(s, n, p) and good(s, "parent", p) else None
    score = lambda s, n: sum(w * gain(s, n, p) for p, w in WEIGHT.items()) / sum(WEIGHT.values()) if all(gain(s, n, p) is not None for p in WEIGHT) else None
    allsets = lambda n: st.fmean(score(s, n) for s in sets) if all(score(s, n) is not None for s in sets) else None; show = lambda x: "-" if x is None else f"{x:+.1f}%"
    print("\n| Against the parent | " + " | ".join(f"{s}: four, six | **{s}: score**" for s in sets) + " | **both sets** |\n|---" + "|---|---" * len(sets) + "|---|")
    for n in names: print(f"| {n} | " + " | ".join(f"{show(gain(s, n, 'four'))}, {show(gain(s, n, 'six'))} | {show(score(s, n))}" for s in sets) + f" | {show(allsets(n))} |")
    # how far equal loads lie apart: every load's own score against its cell's mean, all cells together
    R, groups = [], 0
    for (s, n), loads in D.items():
        one = [sum(w * P[p]["turns_h"] / st.fmean(good(s, "parent", p)) for p, w in WEIGHT.items()) / sum(WEIGHT.values()) * 100 for P, _ in loads if all(p in P and P[p]["valid"] and good(s, "parent", p) for p in WEIGHT)]
        if len(one) > 1: groups += 1; R += [x - st.fmean(one) for x in one]
    df = len(R) - groups; sd = math.sqrt(sum(x * x for x in R) / df) if df > 0 else None; t = T[max(k for k in T if k <= df)] if df > 0 else None
    print(f"\none load's score is off by {sd:.2f}% ({df} degrees of freedom); by chance two contestants differ by up to {t * sd * math.sqrt(2 / need):.1f}% on one set, {t * sd * math.sqrt(1 / need):.1f}% over both (95%)" if sd is not None else "\nno cell has two loads: nothing can be said about chance")

    def rule(n, i):
        c = S.get("checked", {}).get(n, {}); worst = lambda ps: [g for s in sets for p in ps if (g := gain(s, n, p)) is not None]; have = lambda ps: all(good(s, n, p) and good(s, "parent", p) for s in sets for p in ps)
        if i in (0, 1): p = ("two", "one")[i]; return ("not measured", "") if not have([p]) else ("passed" if min(worst([p])) >= -2 else "FAILED", ", ".join(f"{s} {show(gain(s, n, p))}" for s in sets))
        if i == 2: return ("not measured", "") if not have(["four", "six", "two"]) else ("passed" if min(worst(["four", "six", "two", "one"])) >= -4 else "FAILED", f"worst {min(worst(['four', 'six', 'two', 'one'])):+.1f}%")
        if i in (3, 4, 5):
            told, state = [], "passed"
            for s in sets:
                for p in ("four", "six", "two"):
                    A, B = [K[p] for P, K in D.get((s, n), []) if p in K and P[p]["valid"]], [K[p] for P, K in D.get((s, "parent"), []) if p in K and P[p]["valid"]]
                    if not A or not B: return "not measured", f"{s} {p}"
                    keys = sorted(set.intersection(*(set(x) for x in A + B))); f = lambda X, k, v: st.fmean(x[k][v] for x in X); q = lambda v: sorted(v)[min(len(v) - 1, int(.95 * len(v)))]
                    if i == 5: m = max(x[k]["pause"] or 0 for x in A for k in x); state = "FAILED" if m > 1.0 else state; told.append((m, f"{s} {p} {m:.2f} s")); continue
                    if i == 4: a, b = max(x[k]["first"] for x in A for k in x), max(x[k]["first"] for x in B for k in x); state = "FAILED" if a > 2 * b else state; told.append((a / b, f"{s} {p} {b:.1f} to {a:.1f} s")); continue
                    a, b, rnd = [f(A, k, "first") for k in keys], [f(B, k, "first") for k in keys], random.Random(1); d = sorted((lambda j: q([a[x] for x in j]) / q([b[x] for x in j]) - 1)([rnd.randrange(len(keys)) for _ in keys]) for _ in range(2000)); state = "FAILED" if d[50] > 0 else state   # the same turns in both, drawn together
                    told.append((q(a) / q(b), f"{s} {p} {q(b):.2f} to {q(a):.2f} s ({100 * d[50]:+.0f} to {100 * d[1949]:+.0f}%)"))
            return state, max(told)[1]
        return c.get(("answers", "memory")[i - 6], "not measured"), ""
    print("\n| Rule | " + " | ".join(names) + " |\n|---" * 1 + "|---" * len(names) + "|"); clear, unknown = {n: True for n in names}, []
    for i, r in enumerate(RULES):
        v = {n: rule(n, i) for n in names}; print(f"| {r} | " + " | ".join(a + (f": {b}" if b else "") for a, b in v.values()) + " |")
        for n in names: clear[n] &= v[n][0] == "passed"; unknown += [f"{n}: {r}"] if v[n][0] == "not measured" else []
    print()
    if missing: print("NO ORDER, there are loads missing: " + "; ".join(missing)); return 3
    if close is None: print("NO ORDER without the threshold"); return 3
    if unknown: print("NO ORDER, not measured yet: " + "; ".join(unknown)); return 3
    if not all(clear.values()): print("OUT, a rule has failed: " + ", ".join(n for n in names if not clear[n]))
    left = [n for n in names if clear[n]]
    if not left: print("NO ORDER: nobody has passed every rule"); return 3
    by = {s: sorted(left, key=lambda n: -score(s, n)) for s in sets}; differ = len({v[0] for v in by.values()}) > 1; dec = S["decides"]; what = (lambda n: score(dec, n)) if differ else allsets; order = sorted(left, key=lambda n: -what(n))
    if differ: print("THE SETS NAME DIFFERENT WINNERS: " + "; ".join(f"{s}: {v[0]} ({score(s, v[0]):+.1f}%)" for s, v in by.items()) + f". {dec} decides.")
    near = [n for n in order[1:] if what(order[0]) - what(n) < close]
    if near: print(f"NOT DECIDED: {', '.join([order[0], *near])} lie closer than {close}% ({dec if differ else 'both sets'}): two more loads each on each set"); return 7
    print(f"ORDER ({dec if differ else 'both sets'}): " + ", ".join(f"{i + 1}. {n} {what(n):+.1f}%" for i, n in enumerate(order)) + ("" if what(order[0]) > 0 else "; nobody is faster than the parent")); return 0


if __name__ == "__main__": sys.exit(main())
