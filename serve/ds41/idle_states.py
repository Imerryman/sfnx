#!/usr/bin/env python3
"""How deep the box's cores sleep while a server works: python3 idle_states.py [SECONDS [TIMES]] on the box itself, no rights needed.

Linux counts for every CPU how often and how long it was in each idle state (/sys/.../cpuidle/stateN/usage, time). Read before and after, that says whether the
CPU pool's workers (0-16 and 18-34, a core each) stay awake between two jobs or fall asleep: out of C6 a core comes only after 133 us, and a cold expert's job lasts
150 to 1,000. A line a group of CPUs: the share of the time awake and in each state, entries a second and CPU, and how long a stay lasts."""
import sys, time
from pathlib import Path
C = Path("/sys/devices/system/cpu")
secs, times = float(sys.argv[1]) if len(sys.argv) > 1 else 10, int(sys.argv[2]) if len(sys.argv) > 2 else 1
names = [(s / "name").read_text().strip() + ("" if (s / "disable").read_text().strip() == "0" else " (off)") for s in sorted((C / "cpu0/cpuidle").glob("state*"))]
span = lambda t: [c for p in t.split(",") for c in range(int(p.split("-")[0]), int(p.split("-")[-1]) + 1)]
groups = {"pool, node 0 (0-16)": span("0-16"), "pool, node 1 (18-34)": span("18-34"), "their second threads (36-52, 54-70)": span("36-52,54-70"), "the others (17, 35, 53, 71)": [17, 35, 53, 71]}


def read():
    t, out = time.monotonic(), {}
    for c in range(72):
        out[c] = [(int((C / f"cpu{c}/cpuidle/state{i}/usage").read_text()), int((C / f"cpu{c}/cpuidle/state{i}/time").read_text())) for i in range(len(names))]
    return (t + time.monotonic()) / 2, out


for _ in range(times):
    t0, a = read(); at = time.strftime("%H:%M:%S", time.gmtime()); time.sleep(secs); t1, b = read(); dt = t1 - t0
    print(f"{at} UTC, {dt:.1f} s")
    for g, cpus in groups.items():
        n = len(cpus); use = [sum(b[c][i][0] - a[c][i][0] for c in cpus) for i in range(len(names))]; us = [sum(b[c][i][1] - a[c][i][1] for c in cpus) for i in range(len(names))]
        idle = sum(us) / n / dt / 1e4
        print(f"  {g}: awake {max(0, 100 - idle):.0f}%" + "".join(f", {m} {us[i] / n / dt / 1e4:.1f}% ({use[i] / n / dt:.0f} a second, {us[i] / use[i] if use[i] else 0:.0f} us each)" for i, m in enumerate(names) if use[i]))
