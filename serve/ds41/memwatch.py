#!/usr/bin/env python3
"""memwatch.py OUT.jsonl [HOURS]: every ten seconds, how much memory is really free on each socket and how hard the kernel works at making room (page scans for compaction, failed moves, direct
reclaim, TLB shootdowns a second). On 2026-12-23 a file cache left over from two other jobs brought an engine from 400 to 20 tokens a second that way: 2.7 million TLB shootdowns a second, the cards
idle. Numbers only, no root. It ends after HOURS (14) or when OUT.stop is there."""
import json, os, sys, time
from pathlib import Path
out, hours = Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 14
KEYS = ("compact_migrate_scanned", "pgmigrate_fail", "compact_stall", "allocstall_normal", "pgscan_direct", "pgfault", "pgmajfault", "numa_miss")
def vm():
    d = dict(l.split() for l in open("/proc/vmstat")); return {k: int(d.get(k, 0)) for k in KEYS}
def tlb(): return next(sum(int(x) for x in l.split()[1:] if x.isdigit()) for l in open("/proc/interrupts") if l.lstrip().startswith("TLB:"))
def free(n): return int(next(l.split()[3] for l in open(f"/sys/devices/system/node/node{n}/meminfo") if "MemFree" in l)) // 1024
a, t0, begun = dict(vm(), tlb=tlb()), time.time(), time.time()
while time.time() - begun < 3600 * hours and not out.with_suffix(out.suffix + ".stop").exists():
    time.sleep(10); b, t = dict(vm(), tlb=tlb()), time.time()
    avail = int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemAvailable"))) // 1024
    with open(out, "a") as f: f.write(json.dumps(dict(t=round(t, 1), free=[free(0), free(1)], avail=avail, **{k: round((b[k] - a[k]) / (t - t0)) for k in b})) + "\n")
    a, t0 = b, t
