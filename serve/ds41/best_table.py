#!/usr/bin/env python3
"""best_table.py LABEL=RUN[,RUN] LABEL=RUN[,RUN]: the owner's figures for two models (or arms) with one, two, four and six agents: tokens a second a stream gets with its reads, waits and pauses in it, as it ran and with equal turns (150 tokens
written, 350 read: turns_equal.py), all streams together, what an agent writes at while it writes, how fast a new conversation and an ordinary turn are read, first words and turns. Several runs of an arm: their mean, or all their turns. A call in a reply cut at the cap isn't counted."""
import json, re, statistics as st, subprocess, sys
from pathlib import Path

arms = [a.split("=", 1) for a in sys.argv[1:]]; N = {"one-a": 1, "one-b": 1, "two": 2, "four": 4, "six": 6, "eight": 8, "ten": 10}; q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]


def turns(run, p): return [t for f in Path(run).glob("*.turns.jsonl") for t in map(json.loads, open(f)) if t["phase"] == p and "error" not in t]


def stream(T):   # tokens a second a stream while everybody is at it
    who = {t["who"] for t in T}; end, lo = min(max(t["last"] for t in T if t["who"] == w) for w in who), min(t["sent"] for t in T); return sum(t["n"] for t in T if t["last"] <= end) / (end - lo) / len(who)


equal = {}
for p in ("two", "four", "six", "eight", "ten"):
    use = [f"{k}={r}" for k, r in arms if all(turns(x, p) for x in r.split(","))]
    if use:
        for m in re.finditer(r"^\| \S+ \| (\S+) \| (\d+) \((\d+) to (\d+)\) \| ([^|]*)\|", subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("turns_equal.py")), *use, "150", "350", p], capture_output=True, text=True).stdout, re.M): equal[p, m[1]] = (int(m[2]), int(m[3]), int(m[4]), m[5].strip())
print("| Agents | | Tokens/s a stream, waits in it | all together | the same with equal turns | Turns/h with equal turns (95%) | against the first | Writing, tok/s: median | First word, s: median, 19 in 20, longest | A turn, s: median, 19 in 20 | Read, written a turn | Turns | Calls right |\n" + "|---" * 13 + "|")
for name, ps in (("one", ("one-a", "one-b")), ("two", ("two",)), *((p, (p,)) for p in ("four", "six", "eight", "ten"))):
    for k, rs in arms:
        parts = [T for r in rs.split(",") for p in ps if (T := turns(r, p))]
        if not parts: continue
        T, n = [t for x in parts for t in x], N[ps[0]]; s = st.fmean(stream(x) for x in parts); e = equal.get((name, k)); f = [t["first"] for t in T]; full = [t["turn"] for t in T]; calls = [c for t in T if t.get("finish") != "length" for c in (t.get("call") or [])]; speed = [t["speed"] for t in T if t.get("speed")]
        print(f"| {name} | {k} | **{s:.0f}** | {s * n:.0f} | " + (f"{e[0] * 150 / 3600 / n:.0f} | {e[0]} ({e[1]} to {e[2]}) | {e[3]}" if e else "- | - | -") + f" | {st.median(speed):.0f} | {st.median(f):.2f}, {q(f, .95):.1f}, {max(f):.1f} | {st.median(full):.1f}, {q(full, .95):.1f} | {st.fmean(t['new'] for t in T):.0f}, {st.fmean(t['n'] for t in T):.0f} | {len(T)} | {sum(map(bool, calls))} of {len(calls)} |")
print("\n| | New conversation: tokens | s | tokens/s | A turn's read of 100 to 511 tokens, s | 512 to 4,095, s |\n|---|---|---|---|---|---|")
for k, rs in arms:
    L = [t for r in rs.split(",") for f in Path(r).glob("*.turns.jsonl") for t in map(json.loads, open(f)) if t["phase"].startswith("open") and t["new"] > 60000 and "error" not in t]; S = [t for r in rs.split(",") for p in N for t in turns(r, p) if t.get("prompt_ms")]
    r = lambda a, b: (lambda v: f"{st.median(v):.2f} ({len(v)})" if v else "-")([t["prompt_ms"] / 1e3 for t in S if a <= t["new"] < b])
    if L: print(f"| {k} | {st.median(t['new'] for t in L):.0f} | {st.median(t['prompt_ms'] for t in L) / 1e3:.1f} | {st.median(1e3 * t['new'] / t['prompt_ms'] for t in L):.0f} | {r(100, 512)} | {r(512, 4096)} |")
