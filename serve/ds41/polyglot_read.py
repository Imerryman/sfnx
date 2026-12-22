"""How a Polyglot run stands against recorded ones, on the exercises it has done so far: python3 polyglot_read.py RUN_DIR NAME=DIR...

RUN_DIR and every DIR hold LANG/exercises/practice/NAME/.aider.results.json (polyglot_worker.py's, benchmark.py's). Right on the first try, right within
two, on the same exercises; the exercises on which the two differ, with the chance of a split like that (or a more uneven one) if the models were
equal (McNemar, exact); the difference with its 95% interval. Then by language, and what an exercise took."""
import json, math, statistics as st, sys
from pathlib import Path


def load(d):
    out = {}
    for f in Path(d).glob("*/exercises/practice/*/.aider.results.json"):
        try: r = json.loads(f.read_text())
        except ValueError: continue
        if r.get("tests_outcomes"): out[f"{f.parts[-5]}/{f.parts[-2]}"] = r
    return out


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    m, w = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return m - w, m + w


mine, done = load(sys.argv[1]), Path(sys.argv[1]).with_suffix(".done.jsonl")
first, two = lambda r: bool(r["tests_outcomes"][0]), lambda r: any(r["tests_outcomes"])
print(f"{len(mine)} exercises done")
for a in sys.argv[2:]:
    name, d = a.split("=", 1)
    ref = load(d)
    both = sorted(mine.keys() & ref.keys())
    n = len(both)
    if not n: continue
    print(f"\nagainst {name}, the same {n}:")
    for what, f in (("first try", first), ("within two", two)):
        a1, b1 = sum(f(mine[e]) for e in both), sum(f(ref[e]) for e in both)
        only, theirs = [e for e in both if f(mine[e]) and not f(ref[e])], [e for e in both if f(ref[e]) and not f(mine[e])]
        k, m = min(len(only), len(theirs)), len(only) + len(theirs)
        p = min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2**m) if m else 1.0
        diff, se = (a1 - b1) / n, math.sqrt(max(m - (len(only) - len(theirs))**2 / n, 0)) / n
        lo, hi = wilson(a1, n)
        print(f"  {what}: {a1} ({100 * a1 / n:.1f}%, {100 * lo:.0f} to {100 * hi:.0f}) and {b1} ({100 * b1 / n:.1f}%); difference {100 * diff:+.1f} points ({100 * (diff - 1.96 * se):+.0f} to {100 * (diff + 1.96 * se):+.0f}), p = {p:.2g}")
        if f is two: print(f"    right here only: {', '.join(only) or '-'}\n    right there only: {', '.join(theirs) or '-'}")
    for lang in sorted({e.split("/")[0] for e in both}):
        mineL = [e for e in both if e.startswith(lang + "/")]
        print(f"    {lang}: {sum(two(mine[e]) for e in mineL)} and {sum(two(ref[e]) for e in mineL)} of {len(mineL)}")
    print(f"  tokens written an exercise, median and mean: {st.median(mine[e]['completion_tokens'] for e in both):.0f}, {st.mean(mine[e]['completion_tokens'] for e in both):.0f} and "
          f"{st.median(ref[e]['completion_tokens'] for e in both):.0f}, {st.mean(ref[e]['completion_tokens'] for e in both):.0f}; edits it could not read {sum(mine[e].get('num_malformed_responses', 0) for e in both)} "
          f"and {sum(ref[e].get('num_malformed_responses', 0) for e in both)}; tests timed out {sum(mine[e].get('test_timeouts', 0) for e in both)} and {sum(ref[e].get('test_timeouts', 0) for e in both)}")
if done.exists():
    rows = [json.loads(l) for l in open(done)]
    secs = [r["secs"] for r in rows if r.get("outcomes")]
    if secs: print(f"\nan exercise: {st.median(secs):.0f} s median, {st.mean(secs):.0f} mean, {max(secs):.0f} at most; model time {st.mean(r['duration'] for r in rows if r.get('duration')):.0f} s of it")
