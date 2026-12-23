#!/usr/bin/env python3
"""track_verdict.py LOG [READ]: how much work a read and the streams beside it get done together, for each arm of a lab log (track.sh).

   (ms the read takes alone + ms the writers would need alone for the tokens they wrote beside it) / ms it all took

1.00: no more than one after the other. Reads and writers alone are taken from the same log. READ: only runs with that read (part of its name) count for the word, the others are shown.
Then one word, by the rule set before the test: GO where the read on streams of its
own (FNX_DS41_BULK_TRACK=1) is 0.15 or more above the best arm between whole windows, STOP under 0.07, NEITHER in between: then a run with two agents, switch on and off, decides.
The other forms of it (3: the windows' boundaries cut, 5: the windows' streams first, 7: both) are judged alike, each on a line of its own: they are other things to build, and the best of
several is better than it is by chance. Exit 1: the log does not have what it takes."""
import collections
import re
import sys

env, solo, alone, rows = {}, collections.defaultdict(list), collections.defaultdict(list), []
for line in open(sys.argv[1], errors="replace"):
    if m := re.match(r"lanes_decode set (\w+)=(\S*)", line): env[m[1]] = m[2]
    elif m := re.match(r"lanes_decode (\S+) \(\d+ lanes.*?overall \d+ tokens(?: in \d+ ms)?, ([\d.]+) tok/s", line):
        if ">" not in m[1]: solo[m[1]].append(float(m[2]))
    elif m := re.match(r"lanes_decode (\S+): lane \d+'s \d+ tokens read in (\d+) ms; beside it (\d+) windows, \d+ tokens, ([\d.]+) a second", line):
        writers, read = m[1].split(">", 1)
        beside, track, copy = (int(env.get("FNX_DS41_BULK_" + k) or 0) for k in ("BESIDE", "TRACK", "COPY"))
        if not beside: alone[read].append(float(m[2]))
        else: rows.append(((track, beside, copy), writers, read, float(m[2]), float(m[4])))
mean = lambda v: sum(v) / len(v)
short = lambda p: ",".join(re.sub(r"^h_|\.bin$", "", x.split("/")[-1]) for x in p.split(","))
runs, arms = collections.defaultdict(list), collections.defaultdict(list)
for arm, writers, read, ms, rate in rows:
    if read not in alone or writers not in solo: sys.exit(f"track_verdict: nothing alone in the log for {short(writers)} or {short(read)}")
    runs[arm, writers, read].append((ms, rate, (mean(alone[read]) + ms * rate / mean(solo[writers])) / ms))
NAMES = {0: "between whole windows", 1: "streams of its own", 3: "1, windows' cut", 5: "1, windows first", 7: "1, both"}
for (arm, writers, read), v in sorted(runs.items()):
    ms, rate, work = (mean(x) for x in zip(*v))
    if len(sys.argv) < 3 or sys.argv[2] in read: arms[arm].append(work)
    print(f"{NAMES[arm[0]]:22} pieces of {arm[1]}, copies {arm[2]}, {short(read)} beside {short(writers):9} read {ms:5.0f} ms, writers {rate:5.1f} tok/s, together {work:.2f} ({len(v)} run{'s' * (len(v) > 1)})")
best = {t: max(((mean(v), a) for a, v in arms.items() if a[0] == t), default=None) for t in NAMES}
if not best[0]: sys.exit("track_verdict: no read between whole windows in this log")
for t in (1, 3, 5, 7):
    if not best[t]: continue
    step = best[t][0] - best[0][0]
    print(f"{NAMES[t]}: {best[t][0]:.2f} against {best[0][0]:.2f}, a step of {step:+.2f} (a replay, made before: +0.15 to +0.29 on six cards, +0.28 to +0.39 on eight): {'GO' if step >= 0.15 else 'STOP' if step < 0.07 else 'NEITHER'}")
if not best[1]: sys.exit("track_verdict: no read on streams of its own in this log")
