#!/usr/bin/env python3
"""whole_compare.py WITH WITHOUT OTHER: does a setting of the prompt path cost the answers anything over a whole long context? Each of the three is
a run's table, or several with commas in the same order (fnx_run whole, one a text): with the setting; without it; and without it but with a change
that nobody would call a fault, other chunks say, and so other last bits. The tables must have the same coverage. Older
runs omit the first reply token of each turn and cannot be compared with runs that include it.

THE RULE, written down before the first run. The setting is cleared if
  1. the texts' own tokens cost at most two standard errors and 0.005 nat more with it than without, and
  2. its likeliest token is another than without it no more often than the other change makes it, and 3 in 1,000.
The standard error goes by reads: the tokens behind one stand or fall together. Exit code 0: cleared, 1: not, 3: void, as the rows are not the same
ones or the setting changed nothing at all."""
import math
import statistics
import sys

COST, OFTEN = 0.005, 0.003


def table(paths):
    out = {}
    for text, path in enumerate(paths.split(",")):
        for line in open(path):
            if line[0] != "#":
                read, length, at, token, cost, top = line.split()
                out[text, int(read), int(at)] = int(length), int(token), float(cost), int(top)
    return out


def dearer(a, b, keys):
    """how much more a token costs in a than in b, and the standard error of that from read to read"""
    reads = {}
    for k in keys:
        reads.setdefault(k[:2], []).append(a[k][2] - b[k][2])
    n, mean = len(keys), sum(map(sum, reads.values())) / len(keys)
    r = len(reads)
    return mean, math.sqrt(r / (r - 1) * sum((sum(v) - mean * len(v)) ** 2 for v in reads.values())) / n if r > 1 else math.inf


def other(a, b, keys):
    return sum(a[k][3] != b[k][3] for k in keys) / len(keys)


def main(argv):
    if len(argv) != 4:
        print(__doc__)
        return 3
    on, off, moved = map(table, argv[1:])
    if not on or any({k: v[:2] for k, v in t.items()} != {k: v[:2] for k, v in off.items()} for t in (on, moved)):
        print(f"void: not the same rows: {len(on)}, {len(off)} and {len(moved)}")
        return 3
    if all(on[k][2:] == off[k][2:] for k in off):
        print("void: the setting changed nothing at all")
        return 3
    keys = list(off)
    d, se = dearer(on, off, keys)
    moved_d, moved_se = dearer(moved, off, keys)
    o, m = other(on, off, keys), other(moved, off, keys)
    end = {t: max(k[2] for k in keys if k[0] == t) for t in {k[0] for k in keys}}
    print(f"{len(keys)} tokens behind {len({k[:2] for k in keys})} reads of {len({k[0] for k in keys})} texts, up to position {max(k[2] for k in keys)}: "
          f"{statistics.fmean(v[2] for v in off.values()):.4f} nat a token without the setting")
    print(f"with it {d:+.5f} +- {se:.5f} nat; the other change {moved_d:+.5f} +- {moved_se:.5f}")
    print(f"another likeliest token: {1000 * o:.1f} in 1,000 with it, {1000 * m:.1f} with the other change")
    for name, part in (("reads of up to 256", lambda k: off[k][0] <= 256), ("257 to 600", lambda k: 256 < off[k][0] <= 600), ("601 to 2,399", lambda k: 600 < off[k][0] < 2400),
                       ("2,400 and more", lambda k: off[k][0] >= 2400), ("the first half of a text", lambda k: 2 * k[2] < end[k[0]]), ("the second half", lambda k: 2 * k[2] >= end[k[0]])):
        some = [k for k in keys if part(k)]
        if len({k[:2] for k in some}) > 1:
            x, e = dearer(on, off, some)
            print(f"  behind {name}: {x:+.5f} +- {e:.5f} nat, another likeliest token {1000 * other(on, off, some):.1f} and {1000 * other(moved, off, some):.1f} in 1,000 ({len(some)} tokens)")
    cheap, seldom = d <= 2 * se and d <= COST, o <= m + OFTEN
    print("cleared" if cheap and seldom else "NOT cleared: " + " and ".join((["it costs more"] if not cheap else []) + (["another first choice too often"] if not seldom else [])))
    return 0 if cheap and seldom else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
