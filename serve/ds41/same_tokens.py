#!/usr/bin/env python3
"""same_tokens.py LOG: does each stream of a lab log write what its prompt was answered with first? FNX_BDECODE_IDS=1, greedy, FNX_DS41_ADAPT=0.

Runs with experts that move, or at a temperature, are compared among their own kind; experts that move have a stream's tokens depend on what ran
before. Exit 1 when one differs in an arm where none may."""
import re
import sys

first, same, other, bad, names, run, env = {}, 0, 0, 0, [], "", {}
for line in open(sys.argv[1], errors="replace"):
    if line.startswith("lanes_decode set "):
        name, value = line.split()[2].split("=", 1)
        env[name] = value
    elif m := re.match(r"lanes_decode (\S+) \((\d+) lanes", line):
        run, names = m[1], re.split("[,>]", m[1])
    elif m := re.match(r"lanes_decode ids lane=(\d+):(.*)", line):
        kind, ids = (env.get("FNX_DS41_ADAPT", ""), env.get("FNX_BDECODE_TEMP", "")), m[2].split()
        want = first.setdefault((names[int(m[1])], *kind), ids)
        at = next((i for i, (a, b) in enumerate(zip(want, ids)) if a != b), None)
        same, other = same + (at is None), other + (at is not None)
        if at is not None:
            bad += kind[0] == "0" and kind[1] in ("", "0")
            print(f"  {run} lane {m[1]}: other tokens from {at} of {len(ids)}; " + " ".join(k.replace("FNX_", "") + "=" + v for k, v in env.items() if v))
print(f"{same} streams write what their prompt was answered with first, {other} do not")
sys.exit(bool(bad))
