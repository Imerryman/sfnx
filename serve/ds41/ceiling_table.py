#!/usr/bin/env python3
"""ceiling_table.py LOG [ERR]: ceiling.sh's arms side by side: tokens a second and ms a window for every run, and whether each stream of an arm with experts that
stay wrote what it wrote in the first of them. ERR has the CPU's side: what counted as on the cards, what the CPU was asked and what it computed."""
import collections
import re
import sys

ONE = re.compile(r"lanes_decode (\S+) \((\d+) lanes?\): prompts read in [\d.]+ s; every lane in: [\d.]+ tok/s, ([\d.]+) rows and [\d.]+ ms a window \(\d+ windows\); overall (\d+) tokens, ([\d.]+) tok/s, (\d+) windows, ([\d.]+) ms a window")
TWO = re.compile(r"lanes_decode (\S+) \((\d+) lanes, \d+ groups interleaved\):.*?every lane in: ([\d.]+) tok/s.*?overall (\d+) tokens in (\d+) ms, ([\d.]+) tok/s, (\d+) windows, ([\d.]+) rows a window")
arm, move, arms, names, run, ids = "off", "1", collections.OrderedDict(), [], None, {}
seen = collections.Counter()
for line in open(sys.argv[1], errors="replace"):
    if m := re.match(r"lanes_decode set (\w+)=(.*)", line):
        if m[1] == "FNX_DS41_ADAPT": move = m[2]
        if m[1] == "FNX_DS41_CEILING": arm = m[2].split("/")[-1]
        run = None
        continue
    if m := ONE.match(line): run, row = m[1], (float(m[5]), float(m[7]), float(m[3]), int(m[4]))
    elif m := TWO.match(line): run, row = m[1], (float(m[6]), int(m[5]) / max(1, int(m[7])), float(m[8]), int(m[4]))
    elif (m := re.match(r"lanes_decode ids lane=(\d+):(.*)", line)) and run:
        ids.setdefault((key, run), {})[int(m[1])] = m[2].split()
        continue
    else: continue
    name = "moving" if move == "1" else arm
    key = next((k for k in arms if k[0] == name and run not in arms[k]), None) or (name, seen[name])
    if key not in arms: seen[name] += 1
    arms.setdefault(key, {})[run] = row
    if run not in names: names.append(run)
if not arms: sys.exit("ceiling_table.py: no runs in the log")
short = lambda r: "+".join(re.sub(r".*/h_|\.bin", "", x) for x in r.split(","))
label = lambda k: k[0] + (f" ({k[1] + 1})" if k[1] else "")
print("tokens a second".ljust(18), *(short(r).rjust(13) for r in names))
for k, v in arms.items(): print(label(k).ljust(18), *((f"{v[r][0]:.1f}" if r in v else "-").rjust(13) for r in names))
print("ms a window".ljust(18), *(short(r).rjust(13) for r in names))
for k, v in arms.items(): print(label(k).ljust(18), *((f"{v[r][1]:.2f}" if r in v else "-").rjust(13) for r in names))
still = [k for k in arms if k[0] != "moving"]
wrong, compared = [], 0
for k in still[1:]:
    for r in names:
        a, b = ids.get((still[0], r)), ids.get((k, r))
        if a is None or b is None or a != b or not all(a.values()): wrong.append(f"{label(k)}: {short(r)}")
        else: compared += len(a)
print(f"the same tokens in {compared} streams of arms with experts that stay" + ("; NOT THE SAME: " + "; ".join(wrong) if wrong else ""))
if len(sys.argv) > 2:
    for line in open(sys.argv[2], errors="replace"):
        if line.startswith(("ds41 ceiling:", "ds41_ceiling_v1")): print(line.rstrip()[:240])
sys.exit(1 if wrong or len(still) < 2 else 0)
