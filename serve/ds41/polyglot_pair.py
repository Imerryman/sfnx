#!/usr/bin/env python3
"""polyglot_pair.py A.done.jsonl B.done.jsonl [NAME_A NAME_B]: two runs of the same exercises held against each other, exercise by exercise (B is what A is held against), over those that both have finished, as Markdown:
solved at the first try and within two, by language; tokens and seconds an exercise; which exercises flip each way. The interval is for paired answers (95%), p by the sign test. Standard library only."""
import json, math, statistics as st, sys
from collections import defaultdict
from pathlib import Path

if len(sys.argv) < 3: sys.exit(__doc__)
A, B = ({r["ex"]: r for r in map(json.loads, open(f)) if r.get("outcomes")} for f in sys.argv[1:3])
a, b = (sys.argv[3:5] + [Path(f).name.split(".")[0] for f in sys.argv[1:3]][len(sys.argv[3:5]):])
both = [e for e in B if e in A]
tries = (("first try", lambda r: r["outcomes"][0]), ("within two", lambda r: any(r["outcomes"][:2])))
print(f"{len(both)} exercises that both have finished\n\n| | {a} | {b} | Difference in points (95%) | Only {a} : only {b} | p |\n|---|---|---|---|---|---|")
for n, f in tries:
    x, y = [e for e in both if f(A[e]) and not f(B[e])], [e for e in both if f(B[e]) and not f(A[e])]; m, k = len(x) + len(y), len(both)
    d, h = (len(x) - len(y)) / k, 1.96 * math.sqrt(max(m - (len(x) - len(y)) ** 2 / k, 1)) / k
    p = min(1, 2 * sum(math.comb(m, i) for i in range(min(len(x), len(y)) + 1)) / 2 ** m) if m else 1
    print(f"| {n} | {sum(bool(f(A[e])) for e in both)} | {sum(bool(f(B[e])) for e in both)} | {100 * d:+.1f} ({100 * (d - h):+.0f} to {100 * (d + h):+.0f}) | {len(x)} : {len(y)} | {p:.2f} |")
mean = lambda R, k: st.fmean(R[e].get(k) or 0 for e in both)
print(f"| tokens written an exercise, mean (median) | {mean(A, 'completion_tokens'):,.0f} ({st.median(A[e].get('completion_tokens') or 0 for e in both):,.0f}) | {mean(B, 'completion_tokens'):,.0f} ({st.median(B[e].get('completion_tokens') or 0 for e in both):,.0f}) | {100 * (mean(A, 'completion_tokens') / mean(B, 'completion_tokens') - 1):+.0f}% | | |")
print(f"| seconds an exercise, model and tests, mean | {mean(A, 'duration'):,.0f} | {mean(B, 'duration'):,.0f} | {100 * (mean(A, 'duration') / mean(B, 'duration') - 1):+.0f}% | | |")
lang = defaultdict(list)
for e in both: lang[e.split("/")[0]].append(e)
print(f"\n| Language | Exercises | {a}: first try, within two | {b}: first try, within two | Tokens an exercise, {a} | {b} |\n|---|---|---|---|---|---|")
for l, g in sorted(lang.items()):
    s = lambda R: ", ".join(str(sum(bool(f(R[e])) for e in g)) for _, f in tries)
    print(f"| {l} | {len(g)} | {s(A)} | {s(B)} | {st.fmean(A[e].get('completion_tokens') or 0 for e in g):,.0f} | {st.fmean(B[e].get('completion_tokens') or 0 for e in g):,.0f} |")
f = tries[1][1]
print(f"\nWithin two, only {a}: {', '.join(e for e in both if f(A[e]) and not f(B[e])) or 'none'}\n\nWithin two, only {b}: {', '.join(e for e in both if f(B[e]) and not f(A[e])) or 'none'}")
