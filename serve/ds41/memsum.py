#!/usr/bin/env python3
"""How quiet the box's memory was during a run, from memwatch.py's record: memsum.py RUN_DIR... or NAME=HH:MM[:SS]-HH:MM[:SS] ... (UTC, today). RUN_DIR: hold.sh's folder; its hold.log says from when to when.

tlb: TLB shootdowns a second, a few hundred on a quiet box. A storm is over 50,000: the kernel's background compaction moves at pages the cards' driver has pinned, and stops every thread of the
engine for each try. A speed that was measured while more than a few percent of the time was storm is not the engine's. free: the least memory really free on each socket, MiB. RECORD: another file."""
import calendar, json, os, re, sys, time
from pathlib import Path

R = [json.loads(l) for l in open(os.environ.get("RECORD", Path.home() / "sfnx-test/ds41-bench/memwatch.jsonl"))]
q = lambda v, x: sorted(v)[int(x * (len(v) - 1))]


def stamp(day, clock): h, m, s = (list(map(int, clock.split(":"))) + [0])[:3]; return calendar.timegm((*day, h, m, s))


def span(a):
    if not Path(a).is_dir():
        n, _, s = a.partition("="); b, e = s.split("-"); d = time.gmtime()[:3]; return n, stamp(d, b), stamp(d, e)
    d = Path(a); m = re.match(r"(\d\d)(\d\d)-", d.name); t = re.findall(r"^(\d\d:\d\d:\d\d) ", (d / "hold.log").read_text(errors="replace"), re.M)
    day = (time.gmtime(d.stat().st_mtime).tm_year, int(m[1]), int(m[2])); b, e = stamp(day, t[0]), stamp(day, t[-1])
    return d.name, b, e if e >= b else e + 86400


for a in sys.argv[1:] or sys.exit(__doc__):
    if not Path(a).is_dir() and "=" not in a: print(f"{a}: no such run"); continue
    name, b, e = span(a); r = [x for x in R if b <= x["t"] < e]
    if not r: print(f"{name}: no record for that time"); continue
    t = [x["tlb"] for x in r]; storm = sum(x > 50000 for x in t) / len(t)
    print(f"{name}: tlb a second median {q(t, .5)}, 9 in 10 under {q(t, .9)}, most {max(t)}; storm {100 * storm:.0f}% of {10 * len(r)} s; least free {min(x['free'][0] for x in r)} and {min(x['free'][1] for x in r)} MiB" + ("   <- DISTURBED" if storm > .05 else ""))
