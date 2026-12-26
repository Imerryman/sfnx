"""no_loss.py BASE=RUN[,RUN] NAME=RUN[,RUN]... [PHASE...]: a side's served loads against the one with nothing on, by the four points written down on 24 Dec 08:42 UTC: (b) first words with ranges, (c) the longest wait, (d) calls and
requests that failed (replies cut at the cap are shown and don't count); (a), turns an hour, comes from window_rate.py --arms and turns_equal.py. Several loads of an arm are put together; turns are drawn anew load by load."""
import json, random, statistics as st, sys
from pathlib import Path
arms = [a.split("=", 1) for a in sys.argv[1:] if "=" in a]; phases = [a for a in sys.argv[1:] if "=" not in a] or ["two", "six"]
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
def load(runs): return [[t for f in Path(r).glob("*.turns.jsonl") for t in map(json.loads, open(f))] for r in runs.split(",")]
D = {k: load(r) for k, r in arms}; base = arms[0][0]; rnd = random.Random(1)
for p in phases:
    A = {k: [[t for t in x if t["phase"] == p] for x in v] for k, v in D.items()}; A = {k: [x for x in v if x] for k, v in A.items()}
    if not A[base]: continue
    print(f"\n{p}\n| Arm | Turns | First word, s: mean | 19 in 20 (against {base}) | Longest | Longest pause in a reply, s: median, 19 in 20, longest | Calls right | Errors, cut at the cap | Verdict on (b), (c), (d) |\n|---|---|---|---|---|---|---|---|---|")
    ok = {k: [[t["first"] for t in x if "error" not in t] for x in v] for k, v in A.items()}; flat = {k: [y for x in v for y in x] for k, v in ok.items()}
    wrong = {k: sum(not all(t["call"]) for x in v for t in x if t.get("call") and t.get("finish") != "length") for k, v in A.items()}; broken = {k: sum("error" in t for x in v for t in x) for k, v in A.items()}; cut = {k: sum(t.get("finish") == "length" for x in v for t in x) for k, v in A.items()}
    for k, _ in arms:
        if not flat[k]: print(f"| {k} | not there |"); continue
        d = sorted(q([y for x in ok[k] for y in rnd.choices(x, k=len(x))], .95) / q([y for x in ok[base] for y in rnd.choices(x, k=len(x))], .95) - 1 for _ in range(4000)); lo, hi = 100 * d[100], 100 * d[3899]
        b, c, e = lo > 0, max(flat[k]) > 2 * max(flat[base]), wrong[k] > wrong[base] or broken[k] > broken[base]
        said = "-" if k == base else "no loss" if not (b or c or e) else "LOSS: " + ", ".join(w for w, x in (("first words", b), ("longest wait", c), ("answers", e)) if x)
        print(f"| {k} | {len(flat[k])} | {st.mean(flat[k]):.2f} | {q(flat[k], .95):.2f}" + ("" if k == base else f" ({100 * (q(flat[k], .95) / q(flat[base], .95) - 1):+.0f}%, {lo:+.0f} to {hi:+.0f})") + f" | {max(flat[k]):.1f} | " + (lambda v: f"{st.median(v):.2f}, {q(v, .95):.2f}, {max(v):.2f}")([t["pause"] for x in A[k] for t in x if t.get("pause") is not None] or [0.0]) + " | "
              f"{sum(bool(t.get('call')) and t.get('finish') != 'length' for x in A[k] for t in x) - wrong[k]} of {sum(bool(t.get('call')) and t.get('finish') != 'length' for x in A[k] for t in x)} | {broken[k]}, {cut[k]} | {said} |")
