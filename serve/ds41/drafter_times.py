#!/usr/bin/env python3
"""drafter_times.py LOG: drafter.sh's arms, told by what each has set, against `off`: ms of a draft and of a window for each set of streams, the drafts kept, and each card's own limits, which stood on it before anything ran:
R14 a draft for two streams 0.12 ms shorter; R07 a draft for two 0.12, a pair's cycle among four writers in two groups 0.12, three streams no more than 1% longer; R22 a draft for two 0.18, for three 0.12, a pair's cycle among four 0.12.
Exit 1: an arm has not every run twice."""
import re
import sys

from draft_times import read

LIMITS = {"R14": (("draft", 2, -0.12),), "R07": (("draft", 2, -0.12), ("cycle", 4, -0.12), ("longer", 3, 0.01)), "R22": (("draft", 2, -0.18), ("draft", 3, -0.12), ("cycle", 4, -0.12))}


def told(lines):
    """the log with a line that names the arm behind each setting"""
    env = {}
    for line in lines:
        yield line
        if m := re.match(r"lanes_decode set FNX_DS41_DRAFT_(\w+)=(\S*)", line):
            env[m[1]] = m[2]
            arm = [a for a, k, v in (("record", "RECORD", None), ("R14", "FAST", "3"), ("R07", "PLANES", "3"), ("R22", "HEADS", "2")) if (env.get(k) == v if v else env.get(k))]
            yield f"lanes_decode set ARM={arm[0] if arm else 'off'}\n"


def grouped(lines):
    """the runs in several groups: ms is a group's own cycle, from one of its windows to its next"""
    runs, on = [], "off"
    for line in lines:
        if m := re.match(r"lanes_decode set ARM=(\S*)", line):
            on = m[1]
        elif m := re.match(r"lanes_decode (\S+) \((\d+) lanes, (\d+) groups interleaved\): .*overall \d+ tokens in ([\d.]+) ms, ([\d.]+) tok/s, (\d+) windows, .*?([\d.]+) ms a window drafting/planning, .*drafts (\d+) of (\d+)", line):
            runs.append(dict(name=re.sub(r"[^,]*/h?_?|\.bin", "", m[1]), lanes=int(m[2]), on=on, tps=float(m[5]), windows=int(m[6]), ms=float(m[4]) * int(m[3]) / max(int(m[6]), 1), draft=float(m[7]), kept=int(m[8]), offered=int(m[9])))
    return runs


def main(log):
    with open(log, errors="replace") as f:
        lines = list(told(f))
    runs = [r for r in read(lines, "ARM") + grouped(lines) if r["on"] != "record"]
    names, arms = list(dict.fromkeys(r["name"] for r in runs)), ["off", *LIMITS]
    got = {(a, n): [r for r in runs if r["on"] == a and r["name"] == n] for a in arms for n in names}
    lost = not names or any(len(v) != 2 or not all(r["draft"] for r in v) for v in got.values())
    mean = lambda rs, k: sum(r[k] or 0 for r in rs) / max(len(rs), 1)
    print(f"  {'streams':24s} {'arm':4s} {'draft ms':>14s} {'less off':>8s} {'cycle ms':>14s} {'less off':>8s} {'windows':>9s} {'kept':>12s}")
    less = {}
    for n in names:
        for a in arms:
            v, off = got[a, n], got["off", n]
            less[a, n] = mean(v, "draft") - mean(off, "draft"), mean(v, "ms") - mean(off, "ms")
            both = lambda k: "/".join(f"{r[k] or 0:.2f}" for r in v)
            print(f"  {n:24s} {a:4s} {both('draft'):>14s} {less[a, n][0]:+8.3f} {both('ms'):>14s} {less[a, n][1]:+8.3f} {'/'.join(str(r['windows']) for r in v):>9s} {'/'.join(str(r['kept']) for r in v):>6s} of {'/'.join(str(r['offered']) for r in v)}")
    lanes = {r["name"]: r["lanes"] for r in runs}
    for card, limits in LIMITS.items():
        for what, count, most in limits:
            of = [n for n in names if lanes[n] == count]
            if not of:
                lost = True
                continue
            x = sum(less[card, n][what == "cycle"] for n in of) / len(of)
            if what == "longer": x = max(mean(got[card, n], "draft") / max(mean(got["off", n], "draft"), 1e-9) - 1 for n in of)
            text = {"draft": f"a draft for {count} streams {x:+.3f} ms, limit {most:+.2f}", "cycle": f"a pair's cycle among {count} writers {x:+.3f} ms, limit {most:+.2f}", "longer": f"a draft for {count} streams {100 * x:+.1f}%, limit +1%"}[what]
            print(f"  limit {card}: {text}: {'yes' if x <= most else 'NO'}")
    return int(lost)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
