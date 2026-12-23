#!/usr/bin/env python3
"""same_tokens.py LOG [N RUN...]: does each stream of a lab log write what its prompt was answered with first? FNX_BDECODE_IDS=1, greedy, FNX_DS41_ADAPT=0.

A shorter answer is another one. Runs with experts that move, or at a temperature, are compared among their own kind; experts that move have a stream's
tokens depend on what ran before. What the script exported counts as set, so this is to run where the lab ran.

N RUN...: the lab's own arguments. Then each of those runs has to be in the log, in their order, with N tokens from every lane; each comparison has to be
there and to have held; and what a setting is there to provoke has to have happened: the ring's tags begun again (FNX_DS41_RING_TAGS), a graph refused on a
card behind the first and others dropped for it or its window run without (FNX_DS41_GRAPH_LIMIT), nothing taken of full cards (FNX_BDECODE_LEAVE_MIB).

Exit 1 when one differs in an arm where none may, or something is not there."""
import os
import re
import sys

log, asked = sys.argv[1], sys.argv[2:]
KIND = ("FNX_DS41_ADAPT", "FNX_BDECODE_TEMP")
COMPARED = {"1": "rows shed against none", "2": "whole chunks against", "3": "stopped, parked and read on", "0": "against windows", "": "against windows"}
missing, runs = [], []   # runs: what the log has, in order
env = {k: os.environ.get(k, "") for k in KIND}
for line in open(log, errors="replace"):
    line = line.rstrip("\n")
    if "FAILED" in line: missing.append("a comparison failed: " + line[:200])
    if m := re.match(r"lanes_decode set (\w+)=(.*)", line): env[m[1]] = m[2]
    elif re.match(r"ds41 bulk.*? rows:", line): runs.append(dict(name="bulk=", said=line))
    elif line.startswith("lanes_decode ds41 parked and brought back"): runs.append(dict(name="parked=", said=line))
    elif line.startswith("lanes_decode logits "): runs.append(dict(name="logits=", said=line))
    elif m := re.match(r"lanes_decode (\S+) \((\d+) lanes", line):
        if not runs or runs[-1]["name"] != m[1] or runs[-1]["ids"]: runs.append(dict(name=m[1], lanes=int(m[2]), env=dict(env), ids={}, did=None, took=None))
    elif runs and "ids" in runs[-1]:
        if m := re.match(r"lanes_decode ids lane=(\d+):(.*)", line): runs[-1]["ids"][int(m[1])] = m[2].split()
        elif m := re.match(r"lanes_decode \S+: (\d+) graphs refused .*?, (\d+) dropped .*?, (\d+) windows without one, ring tags begun again (\d+) times", line):
            runs[-1]["did"] = dict(zip(("refused", "dropped", "plain", "tags"), map(int, m.groups())))
        elif m := re.match(r"lanes_decode \S+: (\d+) allocations on the full cards and (\d+) graphs", line): runs[-1]["took"] = int(m[1]) + int(m[2])

first, same, other = {}, 0, 0
for r in runs:
    names = re.split("[,>]", r["name"])
    for lane, ids in sorted(r.get("ids", {}).items()):
        kind = [r["env"].get(k, "") for k in KIND]
        want = first.setdefault((names[lane], *kind), ids)
        at = next((i for i, (a, b) in enumerate(zip(want, ids)) if a != b), None if len(want) == len(ids) else min(len(want), len(ids)))
        same, other = same + (at is None), other + (at is not None)
        if at is not None:
            print(f"  {r['name']} lane {lane}: other tokens from {at} of {len(want)}; " + " ".join(k.replace("FNX_", "") + "=" + v for k, v in r["env"].items() if v))
            if kind[0] == "0" and kind[1] in ("", "0"): missing.append(f"{r['name']} lane {lane} writes something else")

if asked:
    n, env, want = int(asked[0]), {}, []
    for a in asked[1:]:
        if a[0] == "@": env[a[1:].split("=", 1)[0]] = a.split("=", 1)[1]
        else: want.append((a, dict(env)))
    for i, (a, env) in enumerate(want):
        r = runs[i] if i < len(runs) else None
        where = f"run {i + 1} of {len(want)}, {a[:80]}" + "".join(f" {k}={v}" for k, v in env.items() if v)
        if r is None or r["name"] != (a if "=" not in a else a.split("=")[0] + "="):
            missing.append(f"{where}: not in the log" + (f", which has {r['name']}" if r else ""))
            break   # (what comes behind it is in another place)
        if a.startswith("bulk=") and COMPARED[env.get("FNX_DS41_BULK_AGAINST", "")] not in r["said"]: missing.append(f"{where}: compared {r['said'][:80]}")
        if a.startswith("parked=") and not r["said"].endswith("the same bits"): missing.append(f"{where}: {r['said'][:200]}")
        if "ids" not in r: continue
        lanes, did = len(re.split("[,>]", a)), r["did"] or {}
        if sorted(r["ids"]) != list(range(lanes)): missing.append(f"{where}: tokens of lanes {sorted(r['ids'])}, not of {lanes}")
        missing += [f"{where}: lane {lane} wrote {len(ids)} tokens, not {n}" for lane, ids in r["ids"].items() if len(ids) != n]
        if env.get("FNX_DS41_RING_TAGS") and not did.get("tags"): missing.append(f"{where}: the ring's tags never began again")
        if limit := env.get("FNX_DS41_GRAPH_LIMIT"):
            if not did.get("refused"): missing.append(f"{where}: no graph was refused on a card behind the first")
            if not did.get("dropped" if int(limit) else "plain"): missing.append(f"{where}: " + ("no graph was dropped for another" if int(limit) else "no window ran without a graph"))
        if env.get("FNX_BDECODE_LEAVE_MIB") and r["took"] != 0: missing.append(f"{where}: took {r['took']} pieces of the full cards" if r["took"] else f"{where}: does not say what it took of the full cards")
    if len(runs) > len(want): missing.append(f"{len(runs)} runs in the log, {len(want)} asked for")
    if not want: missing.append("no run was asked for")
for m in missing: print("NOT AS IT SHOULD BE:", m)
print(f"{same} streams write what their prompt was answered with first, {other} do not")
sys.exit(bool(missing))
