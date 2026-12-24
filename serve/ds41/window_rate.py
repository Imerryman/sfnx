#!/usr/bin/env python3
"""window_rate.py RUN_DIR...: how many windows a second the engine makes in each phase of agent_bench.py, how many streams share one and how many rows it carries, from its own log (FNX_BATCH_TRACE=1, FNX_DS41_BUSY=1).
Neither the replies' lengths nor how well a text can be guessed move the first figure, so it is the steadiest one to hold two settings against each other by; rows say whether the windows were alike. Only stretches of the
busy report (five seconds) that lie wholly inside a phase count. A stream alone on the engine's solo path writes no line a window: phases with one agent are left out.

    window_rate.py --arms [--phases two,three] LABEL=RUN_DIR[,RUN_DIR...] ...      turns an hour AT EQUAL WORK by all the engine did, the first LABEL is what the others are held against

agent_arms.py puts each turn's own first word at the common number of new tokens, but a read also holds up everybody else, and agents that happen to read less look faster by that: 91 to 129 tokens a second in the first
arms on eight cards. And a text that is easier to guess gives its windows more rows, which take longer. So here: over the stretches in which all agents were at it, windows a second = W0 - s * tokens read a second
- q * (rows a window - the common mean), q from all arms together, W0 and s an arm at a time (least squares), and a turn of w windows and r new tokens, the common means, then comes 3600 * W0 / (w + s * r) times an
hour, whoever does it. --tokens: the same by tokens written instead of windows, from the clients' records alone, for another
model or an engine without those reports: then "windows" in the tables are tokens, and nothing is said about rows. (Turns of very unlike length: turns_equal.py.) --drafts LABEL=0.97,...: settings that change the drafts make a turn's windows fewer, or longer, which this count does not see:
the time the same tokens take with them on fixed texts, 0.97 of it without, then stands for w. The intervals (95%) draw blocks of four stretches (20 s) anew, 2,000 times; what differs from load to load is not in them."""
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


def switched(run, phase):   # "six%done", "six%-done" -> "six" and whether a to b lies where that switch is on, or off (switching.py's log; the first five seconds behind a change belong to neither); else everything
    if "%" not in phase: return phase, lambda a, b: True
    import switching
    phase, x = phase.split("%"); want = not x.startswith("-"); S = in_turn(run) if x.lstrip("-") == "line" else switching.states(run, x.lstrip("-"))
    return phase, lambda a, b: switching.when(S, a, b, 5.0) is want


def in_turn(run):   # [(from, to, on)]: FNX_DS41_READ_LINE_IN_TURN's own changes, as the engine wrote them down ("six%line")
    W = [(float(m[1]), m[2] == "in line") for f in Path(run).glob("*.engine.log") for l in open(f, errors="replace") if (m := re.match(r"sfnx: ([\d.]+) s: prompts go (in line|one at a time) from here on", l))]
    return [(a, b, on) for (a, on), (b, _) in zip(W, W[1:] + [(1e18, None)])]


def stretches(run, phase):   # -> ([(windows a second, tokens read a second, rows a window)], [(windows, new tokens) a turn], [seconds to a first word])
    phase, there = switched(run, phase)
    for t in Path(run).glob("*.turns.jsonl"):
        log, T = t.with_name(t.name[:-len(".turns.jsonl")] + ".engine.log"), [r for r in really_new([r for r in map(json.loads, open(t)) if "error" not in r]) if r["phase"] == phase]
        who = sorted({r["who"] for r in T})
        if not log.exists() or not who or not (x := both(T, who)): continue
        reads, out, n = [(r["sent"] + r["first"] - max(1.0, r.get("prompt_ms") or 0) / 1e3, r["sent"] + r["first"], r["new"]) for r in T], [], 0
        rows = 0
        for l in open(log, errors="replace"):
            if m := LANE.match(l): n += 1; rows += 1 + int(m[1])
            elif m := BUSY.match(l):
                a, b = float(m[1]), float(m[2])
                if x[0] <= a and b <= x[1] and n and there(a, b): out.append((n / (b - a), sum(new * max(0.0, min(b, hi) - max(a, lo)) / (hi - lo) for lo, hi, new in reads) / (b - a), rows / n))
                n = rows = 0
        return out, [(r["bursts"], r["new"]) for r in T if r.get("bursts") and r["sent"] >= x[0] and r["last"] <= x[1]], [r["first"] for r in T if there(r["sent"], r["sent"] + r["first"])]
    return [], [], []


def by_tokens(run, phase):   # the same three from the clients' records: tokens written and read a second in stretches of 5 s, no rows
    phase, there = switched(run, phase)
    for t in Path(run).glob("*.turns.jsonl"):
        T = [r for r in really_new([r for r in map(json.loads, open(t)) if "error" not in r]) if r["phase"] == phase]
        who = sorted({r["who"] for r in T})
        if not who or not (x := both(T, who)): continue
        part, out, a = lambda lo, hi, u, v: max(0.0, min(v, hi) - max(u, lo)) / max(1e-3, hi - lo), [], x[0]
        while a + 5 <= x[1]:
            if there(a, a + 5): out.append((sum(r["n"] * part(r["sent"] + r["first"], r["last"], a, a + 5) for r in T) / 5,
                        sum(r["new"] * part(r["sent"] + r["first"] - max(1.0, r.get("prompt_ms") or 1e3 * r["first"]) / 1e3, r["sent"] + r["first"], a, a + 5) for r in T) / 5, 1.0))
            a += 5
        return out, [(r["n"], r["new"]) for r in T if r["sent"] >= x[0] and r["last"] <= x[1]], [r["first"] for r in T if there(r["sent"], r["sent"] + r["first"])]
    return [], [], []


def row_cost(X):   # windows a second that one more row a window costs, the reads held still: from the ups and downs inside every arm, all arms together
    a = b = c = d = e = 0.0
    for x in X:
        m = [st.fmean(y[i] for y in x) for i in range(3)]
        for w, r, k in x: w, r, k = w - m[0], r - m[1], k - m[2]; a += r * r; b += r * k; c += k * k; d += r * w; e += k * w
    det = a * c - b * b
    return max(0.0, -(a * e - b * d) / det) if det > 1e-9 else 0.0


def line(x, q, rows):   # windows a second = W0 - s * tokens read a second, at `rows` rows a window
    v = [(w + q * (k - rows), r) for w, r, k in x]; w, r = st.fmean(a for a, _ in v), st.fmean(b for _, b in v)
    d = sum((b - r) ** 2 for _, b in v)
    s = max(0.0, -sum((a - w) * (b - r) for a, b in v) / d) if d else 0.0
    return w + s * r, s


def arms(args):
    phases = args.pop(args.index("--phases") + 1).split(",") if "--phases" in args else ["two", "three"]
    F = {k: float(v) for k, v in (x.split("=") for x in args.pop(args.index("--drafts") + 1).split(","))} if "--drafts" in args else {}
    A, rnd = {k: v.split(",") for k, v in (a.split("=", 1) for a in args if not a.startswith("--"))}, random.Random(1)
    at = lambda d, p: d.split("@") if "@" in d else (d, p)
    for p in phases:
        got = {k: [(by_tokens if "--tokens" in args else stretches)(*at(d, p)) for d in ds] for k, ds in A.items()}
        X, turns = {k: [y for x, _, _ in v for y in x] for k, v in got.items()}, [t for v in got.values() for _, x, _ in v for t in x]
        X = {k: x for k, x in X.items() if len(x) >= 8}
        if not X: continue
        w, r = (st.fmean(t[i] for t in turns) for i in (0, 1))
        rows = st.fmean(y[2] for x in X.values() for y in x)
        hour = lambda x, q, k: (lambda W0, s: 3600 * W0 / (w * F.get(k, 1.0) + s * r))(*line(x, q, rows))
        q0, blocks, drawn = row_cost(X.values()), {k: [x[i:i + 4] for i in range(0, len(x), 4)] for k, x in X.items()}, {k: [] for k in X}
        for _ in range(2000):
            Y = {k: [y for _ in b for y in b[rnd.randrange(len(b))]] for k, b in blocks.items()}; q = row_cost(Y.values())
            for k, y in Y.items(): drawn[k].append(hour(y, q, k))
        print(f"\n{p}: a turn of {w:.0f} windows and {r:.0f} new tokens, {rows:.2f} rows a window; one row more costs {q0:.1f} windows a second\n\n| | Stretches of 5 s | Windows a second | Tokens read a second | Rows a window "
              "| Turns an hour at equal work (95%) | Against the first | First word: 19 in 20 within, the longest |\n|---|---|---|---|---|---|---|---|")
        ends, base = lambda v: (lambda v: (v[50], v[1949]))(sorted(v)), next(iter(X))
        for k, x in X.items():
            f, h = sorted(y for _, _, z in got[k] for y in z), hour(x, q0, k); lo, hi = ends(drawn[k])
            if k == base: told = "-"
            else: a, b = ends([100 * (i / j - 1) for i, j in zip(drawn[k], drawn[base])]); told = f"{100 * (h / hour(X[base], q0, base) - 1):+.0f}% ({a:+.0f} to {b:+.0f})"
            print(f"| {k} | {len(x)} | {st.fmean(y[0] for y in x):.1f} | {st.fmean(y[1] for y in x):.0f} | {st.fmean(y[2] for y in x):.2f} | {h:.0f} ({lo:.0f} to {hi:.0f}) | {told} | {f[int(.95 * (len(f) - 1))]:.1f}, {f[-1]:.1f} s |")
        edges, every = (0, 40, 110, 200, 330, 1e9), [r for x in X.values() for _, r, _ in x]   # the same without a straight line: stretches with about as much read, held against each other
        spans = list(zip(edges, edges[1:])); part = [sum(a <= r < b for r in every) / len(every) for a, b in spans]
        print("\nWindows a second in stretches with about as much read (at the common rows a window), and at the mix all arms have together\n\n| | " + " | ".join(f"{a} to {b:.0f} tokens a second" if b < 1e9 else f"{a} and more" for a, b in spans) + " | at the common mix |\n|---|" + "---|" * (len(spans) + 1))
        for k, x in X.items():
            m = [[w_ + q0 * (k_ - rows) for w_, r_, k_ in x if a <= r_ < b] for a, b in spans]; got_ = [(q_, st.fmean(y)) for q_, y in zip(part, m) if y]
            print(f"| {k} | " + " | ".join(f"{st.fmean(y):.1f} ({len(y)})" if y else "-" for y in m) + f" | {sum(a * b for a, b in got_) / sum(a for a, _ in got_):.1f} |")


if __name__ == "__main__":
    if "--arms" in sys.argv: arms(sys.argv[1:]); sys.exit()
    print("| Run | Phase | Windows a second | Streams a pass | Rows a window | Drafts kept | Tokens a window | Tokens a second |\n|---|---|---|---|---|---|---|---|")
    for d in sys.argv[1:] or sys.exit(__doc__):
        for p, x in rates(d).items():
            if x["windows"] and not p.startswith(("open", "one")):
                w = x["windows"]
                print(f"| {Path(d).name} | {p} | {w / x['secs']:.1f} | {w / x['passes']:.2f} | {1 + x['offered'] / w:.2f} | {x['kept'] / w:.2f} of {x['offered'] / w:.2f} | {x['tokens'] / w:.2f} | {x['tokens'] / x['secs']:.0f} |")
