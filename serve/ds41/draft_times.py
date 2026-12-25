#!/usr/bin/env python3
"""draft_times.py LOG [SETTING [LANES:MS]]: a lab's runs with a setting off and on (FNX_DS41_DRAFT_CARDS), run by run in the order they came: ms a window, of it the check and the draft, windows and drafts kept.
Then what each kind of run takes less with it on, and how far two runs of the same arm lie apart: a difference no larger than that says nothing. Exit 1: a run has no
partner, or with it on a draft for LANES streams does not take MS less (2:-0.7)."""
import re
import sys


def read(lines, setting):
    runs, on = [], "0"
    for line in lines:
        if m := re.match(rf"lanes_decode set {setting}=(\S*)", line): on = m[1] or "0"
        elif m := re.match(r"lanes_decode (\S+) \((\d+) lanes\): prompts read .*overall (\d+) tokens, ([\d.]+) tok/s, (\d+) windows, ([\d.]+) ms a window \(verify ([\d.]+)\).*drafts (\d+) of (\d+)", line):
            runs.append(dict(name=re.sub(r"[^,]*/h?_?|\.bin", "", m[1]), lanes=int(m[2]), on=on, tps=float(m[4]), windows=int(m[5]), ms=float(m[6]), check=float(m[7]), kept=int(m[8]), offered=int(m[9]), draft=None))
        elif (m := re.match(r"lanes_decode \S+ \(\d+ lanes\): every lane in, a window: verify [\d.]+ ms, drafting ([\d.]+) ms", line)) and runs: runs[-1]["draft"] = float(m[1])
    return runs


def main(log, setting="FNX_DS41_DRAFT_CARDS", limit=""):
    lanes, least = (int(limit.split(":")[0]), float(limit.split(":")[1])) if limit else (0, 0.0)
    asked = not limit
    runs = read(open(log, errors="replace"), setting)
    print(f"  {setting.replace('FNX_DS41_', '')}  {'streams':22s} {'tok/s':>6s} {'ms a window':>11s} {'check':>6s} {'draft':>6s} {'windows':>7s} {'drafts kept':>12s}")
    for r in runs: print(f"  {r['on']:>{len(setting) - 9}s}  {r['name']:22s} {r['tps']:6.1f} {r['ms']:11.2f} {r['check']:6.2f} {r['draft'] or 0:6.2f} {r['windows']:7d} {r['kept']:5d} of {r['offered']:4d}")
    lost = not runs
    mean = lambda rs, k: sum(r[k] or 0 for r in rs) / len(rs)
    for name in dict.fromkeys(r["name"] for r in runs):
        off, on = ([r for r in runs if r["name"] == name and (r["on"] == "1") == want] for want in (False, True))
        if not off or not on: lost = True; print(f"  {name}: no partner"); continue
        apart = max(max(r["ms"] for r in rs) - min(r["ms"] for r in rs) for rs in (off, on))
        rows = "" if len({r["windows"] for r in off + on}) == 1 else " (not the same number of windows in every run)"
        print(f"  {name}: with it a window {mean(on, 'ms') - mean(off, 'ms'):+.2f} ms (check {mean(on, 'check') - mean(off, 'check'):+.2f}, draft {mean(on, 'draft') - mean(off, 'draft'):+.2f}); two runs of an arm lie up to {apart:.2f} apart{rows}")
        if on[0]["lanes"] == lanes:
            less = mean(on, "draft") - mean(off, "draft")
            asked, ok = True, all(r["draft"] for r in off + on) and less <= least
            lost |= not ok
            print(f"  {name}: a draft for {lanes} streams has to take {-least:.2f} ms less and takes {-less:.2f}: {'yes' if ok else 'NO'}")
    if not asked: print(f"  no run with {lanes} streams to judge by")
    return int(lost or not asked)


if __name__ == "__main__": sys.exit(main(*sys.argv[1:]))
