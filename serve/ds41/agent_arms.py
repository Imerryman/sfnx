#!/usr/bin/env python3
"""Which of several settings gets more agent turns done: agent_arms.py [--phases two,three] LABEL=RUN_DIR[,RUN_DIR...] ...      the first LABEL is what the others are held against

Turns counted by the clock mostly say how long the replies happened to be: three loads of one engine, equally fast alone, made 1,207, 1,192 and 2,028 an hour with two agents. So: turns an
hour AT EQUAL WORK, for every run the mean reply and the mean tool answer of all of them together,

    3600 * agents / (mean first word, moved to the common number of new tokens + windows of the common reply * the run's seconds a window + the client's own pause)

A window is what the engine writes for a stream in one step (the bursts agent_bench.py counts); how many tokens fit in one hangs on how well a text can be guessed, and texts differ from run
to run, so that too is taken as the common mean ("tokens a window" shows what it was: a setting that changes the drafts shows there). Runs without bursts are compared by tokens a second.
over the turns that lie wholly in the time in which all agents were at it. The intervals (95%) come from drawing the turns anew, 2,000 times; what differs from load to load is not in them.
--md: Markdown tables. RUN_DIR@PHASE: that phase of the run, whatever is being compared. So "does more load fill the cards?" is

    agent_arms.py --phases load two=RUN@two three=RUN@three four=OTHER@four six=OTHER@six

TWO FAULTS (found 2026-12-23 on the arms on eight cards, by the bottleneck study and here): the time a stream stands still while somebody else's prompt is read stays in "ms a window", and bursts are not quite the engine's
windows (88% of them in one arm, 94 to 96% in the others). An arm whose agents drew more to read came out at -6% where it is +6 to +9. With FNX_BATCH_TRACE=1 take window_rate.py --arms, and agent_bench.py --even.

It ends with 7 when for the best of the others some phase's interval still has 0 in it, or the difference is under 5%: not decided. Standard library only."""
import json, random, statistics as st, sys
from pathlib import Path

from agent_bench import both
from stage_share import KINDS, phases as stage_phases, share
from window_rate import really_new

args = sys.argv[1:]
md = "--md" in args and not args.remove("--md")   # Markdown tables instead of columns
phases = args.pop(args.index("--phases") + 1).split(",") if "--phases" in args else ["two", "three"]
arms = {k: v.split(",") for k, v in (a.split("=", 1) for a in args if a != "--phases")}
if not arms: sys.exit(__doc__)


def at(d, p): return d.split("@") if "@" in d else (d, p)


def turns(d, p):   # -> one tuple a turn: first word, new tokens, written, seconds of writing, the client's pause before it, bursts; and how many agents
    (d, p), out, n = at(d, p), [], 0
    for f in Path(d).glob("*.turns.jsonl"):
        rows = [r for r in really_new([r for r in map(json.loads, open(f)) if "error" not in r]) if r["phase"] == p and r["new"] < 4000]
        who = sorted({r["who"] for r in rows})
        if not (x := both(rows, who)): continue
        n = len(who)
        for w in who:
            mine = sorted((r for r in rows if r["who"] == w), key=lambda r: r["sent"])
            out += [(r["first"], r["new"], r["n"], max(1e-3, r["last"] - r["sent"] - r["first"]), max(0.0, r["sent"] - before["last"]) if before else None, r.get("bursts"))
                    for before, r in zip([None, *mine], mine) if r["sent"] >= x[0] and r["last"] <= x[1]]
    return out, n


def slope(groups):   # seconds a new token costs the first word: least squares inside each arm
    a = b = 0.0
    for g in groups:
        mf, mn = st.mean(r[0] for r in g), st.mean(r[1] for r in g)
        a, b = a + sum((r[0] - mf) * (r[1] - mn) for r in g), b + sum((r[1] - mn) ** 2 for r in g)
    return max(0.0, a / b) if b else 0.0


def an_hour(g, n, new, written, k):
    gap, unit = [r[4] for r in g if r[4] is not None], 5 if windows else 2   # (written: tokens, or windows)
    return 3600 * n / (st.fmean(r[0] for r in g) + k * (new - st.fmean(r[1] for r in g)) + written * sum(r[3] for r in g) / sum(r[unit] for r in g) + (st.fmean(gap) if gap else 0.0))


def stages(ds, p):   # what each stage of cards did in this phase, over an arm's runs: "computes 41, 19" ... (stage 0, stage 1), or nothing without the engine's report
    x = [share(found, *spans[q]) for d, q in (at(d, p) for d in ds) for _, found, spans in stage_phases(d) if q in spans]
    x = [y for y in x if y]
    if not x: return ""
    mean = lambda s, k: sum(y.get((s, k), 0) * y["secs"] for y in x) / sum(y["secs"] for y in x)
    return "; ".join(f"{k} {mean(0, k):.0f}, {mean(1, k):.0f}" for k in KINDS) + f"; CPU pool {sum(y['pool'] * y['secs'] for y in x) / sum(y['secs'] for y in x):.0f}"


def between(v): v = sorted(v); return v[round(.025 * (len(v) - 1))], v[round(.975 * (len(v) - 1))]


rnd, verdict = random.Random(1), {}
for p in phases:
    data = {k: [turns(d, p) for d in ds] for k, ds in arms.items()}
    G, N = {k: [r for t, _ in v for r in t] for k, v in data.items()}, {k: max((m for _, m in v), default=0) for k, v in data.items()}
    for k in [k for k, g in G.items() if len(g) < 5]: print(f"\n{p}: {k} has {len(G.pop(k))} turns: too few to say anything")
    if not G: continue
    every = [r for g in G.values() for r in g]
    windows = all(r[5] for r in every)
    new, written, k_new = st.fmean(r[1] for r in every), st.fmean(r[5 if windows else 2] for r in every), slope(G.values())
    print(f"\n{p}: {', '.join(str(n) for n in dict.fromkeys(N[k] for k in G))} agents, a turn of {new:.0f} new tokens and {st.fmean(r[2] for r in every):.0f} written" + (f" in {written:.0f} windows" if windows else "") + "\n" * md)
    if md: print("| | Turns measured | An hour at equal work (95%) | Against the first | A turn, s | First word, s | " + ("ms a window | Tokens a window | " if windows else "Tokens a second each | ") + "\n|---|---|---|---|---|---|---|" + "---|" * windows)
    else: print(f"  {'':12s}{'turns':>7}{'an hour at equal work':>28}{'against the first':>28}   a turn, s   first word, s   tok/s each   ms a window   tokens a window   each run")
    base, first = None, next(iter(arms))   # (the control may be missing: then nobody is held against anything)
    for name, g in G.items():
        n = N[name]; x = an_hour(g, n, new, written, k_new)
        drawn = [an_hour([g[rnd.randrange(len(g))] for _ in g], n, new, written, k_new) for _ in range(2000)]
        lo, hi = between(drawn)
        if name == first: base, line = (x, drawn), ""
        elif base is None: line = "-"
        else:
            a, b = between([100 * (i / j - 1) for i, j in zip(drawn, base[1])]); d = 100 * (x / base[0] - 1)
            line = f"{d:+.0f}% ({a:+.0f} to {b:+.0f})"; verdict.setdefault(name, []).append((d, a, b))
        each = ", ".join(f"{an_hour(t, m, new, written, k_new):.0f}" for t, m in data[name] if len(t) > 4)
        first_word, each_s = st.fmean(r[0] for r in g) + k_new * (new - st.fmean(r[1] for r in g)), sum(r[2] for r in g) / sum(r[3] for r in g)
        w = (1e3 * sum(r[3] for r in g) / sum(r[5] for r in g), sum(r[2] for r in g) / sum(r[5] for r in g)) if windows else ()
        if md: print(f"| {name} | {len(g)} | {x:.0f} ({lo:.0f} to {hi:.0f}) | {line or '-'} | {3600 * n / x:.1f} | {first_word:.2f} | " + (f"{w[0]:.0f} | {w[1]:.2f} |" if w else f"{each_s:.0f} |"))
        else: print(f"  {name:12s}{len(g):7d}{f'{x:.0f} ({lo:.0f} to {hi:.0f})':>28}{line:>28}{3600 * n / x:12.2f}{first_word:16.2f}{each_s:13.1f}" + (f"{w[0]:14.1f}{w[1]:18.2f}" if w else f"{'-':>14}{'-':>18}") + f"   {each}")
report = [(p, name, w) for p in phases for name, ds in arms.items() if (w := stages(ds, p))]
if report:
    print("\nwhat the cards did, % of the time (first stage, second stage), by the engine's own report; waits inside a sum across the cards count as computing")
    if md: print("\n| | " + " | ".join(k.capitalize() for k in KINDS) + " | CPU pool |\n|---|" + "---|" * (len(KINDS) + 1))
    for p, name, w in report:
        if md: print(f"| {p}, {name} | " + " | ".join(x.split(" ", 1)[1] if not x.startswith("CPU") else x.split()[-1] for x in w.split("; ")) + " |")
        else: print(f"  {p:6s} {name:10s} {w}")
if len(arms) > 1 and (not verdict or any(len(v) < len(phases) for v in verdict.values())): print("\nnot decided: a part is missing"); sys.exit(7)
if verdict:
    best = max(verdict, key=lambda k: st.fmean(v[0] for v in verdict[k]))
    open_ = any(a <= 0 <= b or abs(d) < 5 for d, a, b in verdict[best])
    print(f"\nbest against {next(iter(arms))}: {best}, " + ", ".join(f"{p} {d:+.0f}%" for p, (d, *_) in zip([p for p in phases], verdict[best])) + ("; not decided" if open_ else ""))
    sys.exit(7 if open_ else 0)
