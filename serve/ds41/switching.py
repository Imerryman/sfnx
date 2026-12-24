#!/usr/bin/env python3
"""One load, two arms: switches of a bench build that change every so many seconds while agents work (switching.sh), and what the turns say.

    switching.py run DIR LOG EVERY NAME...      until it is stopped: files of these names in DIR for EVERY seconds, then none for as long. LOG gets a line a change: seconds (the clients' and the engine's clock), on or off.
    switching.py report RUN [PHASE...]          only turns that lie wholly in one state: the first word by the size of the read, the longest pause in a reply; off, on, and the difference with a range (95%, turns drawn anew);
                                                and what the engine itself says of every answer (A's bench build: "ab word", from a read's end to its first word, "ab end", from the last token to the answer's end)

For builds that take a switch only while $FNX_AB_DIR has a file of its name. Turns an hour at equal work: window_rate.py --arms off=RUN@six%off on=RUN@six%on (stretches of five seconds, by the same log)."""
import json, random, re, statistics as st, sys, time
from pathlib import Path


def states(run):   # [(from, to, on)]
    L = [l.split() for l in (Path(run) / "switch.log").read_text().splitlines() if l.strip()]
    return [(float(a[0]), float(b[0]), a[1] == "on") for a, b in zip(L, L[1:])]


def when(S, a, b, settle=0.0):   # the state in which all of a to b lies, or None
    return next((on for lo, hi, on in S if lo + settle <= a and b <= hi), None)


def run(d, log, every, names):
    d = Path(d); d.mkdir(parents=True, exist_ok=True); on = False
    with open(log, "a", buffering=1) as f:
        while True:
            for n in names: (d / n).touch() if on else (d / n).unlink(missing_ok=True)
            f.write(f"{time.monotonic():.3f} {'on' if on else 'off'}\n"); time.sleep(every); on = not on


def report(run_, phases):
    S, rnd = states(run_), random.Random(1); q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
    T = [t for f in sorted(Path(run_).glob("*.turns.jsonl")) for t in map(json.loads, open(f)) if "error" not in t]
    size = lambda t: "gave way" if t["new"] <= 2 and t["first"] > 1 else "to 255" if t["new"] < 256 else "256 to 1,023" if t["new"] < 1024 else "1,024 and more"
    for p in phases or sorted({t["phase"] for t in T if not t["phase"].startswith(("open", "one"))}):
        P = [dict(t, on=w, kind=size(t)) for t in T if t["phase"] == p and (w := when(S, t["sent"], t["sent"] + t["turn"])) is not None]
        if not P: print(f"{p}: no turn lies in one state"); continue
        print(f"\n{p}: {sum(not t['on'] for t in P)} turns off, {sum(t['on'] for t in P)} on ({sum(t['phase'] == p for t in T) - len(P)} across a change left out)\n\n| | Turns off, on | Off: median, 19 in 20, longest | On | On less off, medians (95%) |\n|---|---|---|---|---|")
        for name, value, unit in (("first word, s", lambda t: t["first"], 2), ("longest pause in a reply, s", lambda t: t.get("pause"), 2)):
            for kind in ("all", *sorted({t["kind"] for t in P})) if name.startswith("first") else ("all",):
                V = [[value(t) for t in P if t["on"] == on and kind in ("all", t["kind"]) and value(t) is not None] for on in (False, True)]
                if min(map(len, V)) < 4: print(f"| {name}, {kind} | {len(V[0])}, {len(V[1])} | too few | | |"); continue
                D = sorted(st.median(rnd.choices(V[1], k=len(V[1]))) - st.median(rnd.choices(V[0], k=len(V[0]))) for _ in range(2000)); f = lambda v: f"{st.median(v):.{unit}f}, {q(v, .95):.{unit}f}, {max(v):.{unit}f}"
                print(f"| {name}{'' if kind == 'all' else ', reads ' + kind} | {len(V[0])}, {len(V[1])} | {f(V[0])} | {f(V[1])} | {st.median(V[1]) - st.median(V[0]):+.{unit}f} ({D[50]:+.{unit}f} to {D[1949]:+.{unit}f}) |")

    said = max((f.read_text(errors="replace") for f in Path(run_).glob("*.log")), key=lambda t: t.count("sfnx: ab "), default="")
    words, ends = {}, {}
    for j, f, ms in re.findall(r"sfnx: ab word \d+ join (\d) first (\d) ms ([\d.]+)", said): words.setdefault((j, f), []).append(float(ms))
    for d, ms in re.findall(r"sfnx: ab end \d+ done (\d) ms ([\d.]+)", said): ends.setdefault(d, []).append(float(ms))
    for k, v in sorted(words.items()): print(f"the engine, every phase: a read's end to its first word, join {k[0]} first {k[1]}: {len(v)} answers, median {st.median(v):.0f} ms, 19 in 20 {q(v, .95):.0f}")
    for k, v in sorted(ends.items()): print(f"the engine, every phase: last token to the answer's end, done {k}: {len(v)} answers, median {st.median(v):.1f} ms, 19 in 20 {q(v, .95):.1f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 5 and a[0] == "run": run(a[1], a[2], float(a[3]), a[4:])
    elif len(a) >= 2 and a[0] == "report": report(a[1], a[2:])
    else: sys.exit(__doc__)
