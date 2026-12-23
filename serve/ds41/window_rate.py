#!/usr/bin/env python3
"""window_rate.py RUN_DIR...: how many windows a second the engine makes in each phase of agent_bench.py, how many streams share one and how many rows it carries, from its own log (FNX_BATCH_TRACE=1, FNX_DS41_BUSY=1).
Neither the replies' lengths nor how well a text can be guessed move the first figure, so it is the steadiest one to hold two settings against each other by; rows say whether the windows were alike. Only stretches of the
busy report (five seconds) that lie wholly inside a phase count. A stream alone on the engine's solo path writes no line a window: phases with one agent are left out.

    window_rate.py --arms [--phases two,three] LABEL=RUN_DIR[,RUN_DIR...] ...      turns an hour AT EQUAL WORK by all the engine did, the first LABEL is what the others are held against

agent_arms.py puts each turn's own first word at the common number of new tokens, but a read also holds up everybody else, and agents that happen to read less look faster by that: 91 to 129 tokens a second in the first
arms on eight cards. So here: over the stretches in which all agents were at it, windows a second = W0 - s * tokens read a second (least squares, an arm at a time), and a turn of w windows and r new tokens, the common
means, then comes 3600 * W0 / (w + s * r) times an hour, whoever does it. The intervals (95%) draw blocks of four stretches (20 s) anew, 2,000 times; what differs from load to load is not in them."""
import json, random, re, statistics as st, sys
from pathlib import Path

from agent_bench import both

LANE = re.compile(r"batch acceptance: lane \d+ source \w+ offered (\d+) accepted (\d+) tokens (\d+)")
BUSY = re.compile(r"sfnx busy ([\d.]+) to ([\d.]+) s:")


def rates(run):   # -> {phase: dict(secs, windows, passes, offered, kept, tokens)}; a window: one stream's part of a pass
    out = {}
    for t in Path(run).glob("*.turns.jsonl"):
        log, span = t.with_name(t.name[:-len(".turns.jsonl")] + ".engine.log"), {}
        for r in map(json.loads, open(t)):
            if "error" not in r: a, b = span.get(r["phase"], (1e18, 0.0)); span[r["phase"]] = (min(a, r["sent"]), max(b, r["last"]))
        if not log.exists(): continue
        got, fresh = [0] * 5, True   # windows, passes, offered, kept, tokens since the last busy line
        for l in open(log, errors="replace"):
            if m := LANE.match(l): got = [got[0] + 1, got[1] + fresh, *(x + int(y) for x, y in zip(got[2:], m.groups()))]; fresh = False
            elif l.startswith("batch plan"): fresh = True
            elif m := BUSY.match(l):
                a, b = float(m[1]), float(m[2])
                for p, (lo, hi) in span.items():
                    if lo <= a and b <= hi:
                        d = out.setdefault(p, dict(secs=0.0, windows=0, passes=0, offered=0, kept=0, tokens=0)); d["secs"] += b - a
                        for k, v in zip(("windows", "passes", "offered", "kept", "tokens"), got): d[k] += v
                got = [0] * 5
    return out


def really_new(T):   # a read that gave way to a shorter one comes back as "1 new token" and the rest cached: its real size is the prompt less what the agent's turn before had left in the lane; it was read somewhere between
    last = {}        # the request and the first word
    for r in sorted(T, key=lambda r: r["sent"]):
        w, before = r["who"], last.get(r["who"])
        last[w] = r
        if r["new"] <= 2 and before and (real := r["prompt"] - before["prompt"] - before["n"]) > 20: r["new"], r["prompt_ms"] = real, 1e3 * r["first"]
    return T


def stretches(run, phase):   # -> ([(windows a second, tokens read a second)], [(windows, new tokens) a turn], [seconds to a first word])
    for t in Path(run).glob("*.turns.jsonl"):
        log, T = t.with_name(t.name[:-len(".turns.jsonl")] + ".engine.log"), [r for r in really_new([r for r in map(json.loads, open(t)) if "error" not in r]) if r["phase"] == phase and r["new"] < 4000]
        who = sorted({r["who"] for r in T})
        if not log.exists() or not who or not (x := both(T, who)): continue
        reads, out, n = [(r["sent"] + r["first"] - max(1.0, r.get("prompt_ms") or 0) / 1e3, r["sent"] + r["first"], r["new"]) for r in T], [], 0
        for l in open(log, errors="replace"):
            if l.startswith("batch acceptance: lane"): n += 1
            elif m := BUSY.match(l):
                a, b = float(m[1]), float(m[2])
                if x[0] <= a and b <= x[1]: out.append((n / (b - a), sum(new * max(0.0, min(b, hi) - max(a, lo)) / (hi - lo) for lo, hi, new in reads) / (b - a)))
                n = 0
        return out, [(r["bursts"], r["new"]) for r in T if r.get("bursts") and r["sent"] >= x[0] and r["last"] <= x[1]], [r["first"] for r in T]
    return [], [], []


def line(x):   # windows a second = W0 - s * tokens read a second
    w, r = st.fmean(a for a, _ in x), st.fmean(b for _, b in x)
    d = sum((b - r) ** 2 for _, b in x)
    s = max(0.0, -sum((a - w) * (b - r) for a, b in x) / d) if d else 0.0
    return w + s * r, s


def arms(args):
    phases = args.pop(args.index("--phases") + 1).split(",") if "--phases" in args else ["two", "three"]
    A, rnd = {k: v.split(",") for k, v in (a.split("=", 1) for a in args if not a.startswith("--"))}, random.Random(1)
    at = lambda d, p: d.split("@") if "@" in d else (d, p)
    for p in phases:
        got = {k: [stretches(*at(d, p)) for d in ds] for k, ds in A.items()}
        X, turns = {k: [y for x, _, _ in v for y in x] for k, v in got.items()}, [t for v in got.values() for _, x, _ in v for t in x]
        X = {k: x for k, x in X.items() if len(x) >= 8}
        if not X: continue
        w, r = (st.fmean(t[i] for t in turns) for i in (0, 1))
        hour = lambda x: (lambda W0, s: 3600 * W0 / (w + s * r))(*line(x))
        print(f"\n{p}: a turn of {w:.0f} windows and {r:.0f} new tokens\n\n| | Stretches of 5 s | Windows a second | Tokens read a second | Turns an hour at equal work (95%) | Against the first | First word: 19 in 20 within, the longest |\n|---|---|---|---|---|---|---|")
        base = None
        for k, x in X.items():
            blocks = [x[i:i + 4] for i in range(0, len(x), 4)]
            drawn = [hour([y for _ in blocks for y in blocks[rnd.randrange(len(blocks))]]) for _ in range(2000)]
            q = lambda v: (lambda s: (s[50], s[1949]))(sorted(v))
            if base is None: base, told = (hour(x), drawn), "-"
            else: lo, hi = q([100 * (a / b - 1) for a, b in zip(drawn, base[1])]); told = f"{100 * (hour(x) / base[0] - 1):+.0f}% ({lo:+.0f} to {hi:+.0f})"
            lo, hi = q(drawn); f = sorted(y for _, _, z in got[k] for y in z)
            print(f"| {k} | {len(x)} | {st.fmean(a for a, _ in x):.1f} | {st.fmean(b for _, b in x):.0f} | {hour(x):.0f} ({lo:.0f} to {hi:.0f}) | {told} | {f[int(.95 * (len(f) - 1))]:.1f}, {f[-1]:.1f} s |")
        edges, every = (0, 40, 110, 200, 330, 1e9), [r for x in X.values() for _, r in x]   # the same without a straight line: stretches with about as much read, held against each other
        spans = list(zip(edges, edges[1:])); part = [sum(a <= r < b for r in every) / len(every) for a, b in spans]
        print("\nWindows a second in stretches with about as much read, and at the mix all arms have together\n\n| | " + " | ".join(f"{a} to {b:.0f} tokens a second" if b < 1e9 else f"{a} and more" for a, b in spans) + " | at the common mix |\n|---|" + "---|" * (len(spans) + 1))
        for k, x in X.items():
            m = [[w_ for w_, r_ in x if a <= r_ < b] for a, b in spans]; got_ = [(q_, st.fmean(y)) for q_, y in zip(part, m) if y]
            print(f"| {k} | " + " | ".join(f"{st.fmean(y):.1f} ({len(y)})" if y else "-" for y in m) + f" | {sum(a * b for a, b in got_) / sum(a for a, _ in got_):.1f} |")


if __name__ == "__main__":
    if "--arms" in sys.argv: arms(sys.argv[1:]); sys.exit()
    print("| Run | Phase | Windows a second | Streams a pass | Rows a window | Drafts kept | Tokens a window | Tokens a second |\n|---|---|---|---|---|---|---|---|")
    for d in sys.argv[1:] or sys.exit(__doc__):
        for p, x in rates(d).items():
            if x["windows"] and not p.startswith(("open", "one")):
                w = x["windows"]
                print(f"| {Path(d).name} | {p} | {w / x['secs']:.1f} | {w / x['passes']:.2f} | {1 + x['offered'] / w:.2f} | {x['kept'] / w:.2f} of {x['offered'] / w:.2f} | {x['tokens'] / w:.2f} | {x['tokens'] / x['secs']:.0f} |")
