#!/usr/bin/env python3
"""before_after.py BEFORE.log AFTER.log: did a second build do what the first one did? The runs of AFTER, each against the run of the same prompts in BEFORE,
with experts that move or stay as there: every stream's tokens (FNX_BDECODE_IDS=1) and the last bit of what its reads left (FNX_BDECODE_BITS=1).

A run that BEFORE does not have is named and not compared. Exit 1 when something differs, when a stream has no token, or when nothing was compared."""
import collections
import re
import sys


def runs(path):
    """{(prompts, moving, how many of them came before): [tokens by lane, bits by lane]}, without the arms of a lab's stand-ins (FNX_DS41_CEILING)"""
    out, seen, bits, env, now = collections.OrderedDict(), collections.Counter(), {}, {}, None
    for line in open(path, errors="replace"):
        if m := re.match(r"lanes_decode set (\w+)=(.*)", line): env[m[1]], now = m[2].strip(), None
        elif m := re.match(r"lanes_decode bits lane=(\d+): (\w+)", line): bits[int(m[1])] = m[2]
        elif m := re.match(r"lanes_decode (\S+) \(\d+ lanes?\b", line):
            if now and now[0] == m[1] and not now[1][0]: continue   # (a run's second line)
            now, bits = (m[1], [{}, bits]), {}
            if env.get("FNX_DS41_CEILING", "off") not in ("", "off"): continue
            key = (m[1], env.get("FNX_DS41_ADAPT", "1") != "0")
            out[(*key, seen[key])] = now[1]
            seen[key] += 1
        elif (m := re.match(r"lanes_decode ids lane=(\d+):(.*)", line)) and now: now[1][0][int(m[1])] = m[2].split()
    return out


def compare(before, after):
    """what to say, line by line, and whether all is well"""
    said, tokens, reads, bad = [], 0, 0, 0
    for (name, moving, n), (ids, bits) in after.items():
        label = "+".join(re.sub(r".*/|\.bin", "", x) for x in name.split(",")) + (", moving" if moving else ", staying") + (f" ({n + 1})" if n else "")
        if not ids or not all(ids.values()): said.append(f"{label}: a stream without a token"); bad += 1
        elif (was := before.get((name, moving, n))) is None: said.append(f"{label}: not in the first log")
        elif ids.keys() != was[0].keys(): said.append(f"{label}: streams {sorted(was[0])} before, {sorted(ids)} after"); bad += 1
        else:
            for lane, now in sorted(ids.items()):
                old = was[0][lane]
                at = next((i for i, (a, b) in enumerate(zip(old, now)) if a != b), None if len(old) == len(now) else min(len(old), len(now)))
                if at is None: tokens += len(now)
                else: said.append(f"{label}, stream {lane}: other tokens from {at} of {len(old)}"); bad += 1
            for lane in sorted(bits.keys() & was[1].keys()):
                if bits[lane] == was[1][lane]: reads += 1
                else: said.append(f"{label}, stream {lane}: its read left other bits"); bad += 1
    said.append(f"the same: {tokens} tokens, {reads} reads to the last bit; {bad} differ")
    return said, tokens > 0 and not bad


if __name__ == "__main__":
    lines, well = compare(runs(sys.argv[1]), runs(sys.argv[2]))
    print("\n".join(lines))
    sys.exit(0 if well else 1)
