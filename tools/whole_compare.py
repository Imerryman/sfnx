#!/usr/bin/env python3
"""whole_compare.py [--rule 1] WITH WITHOUT OTHER [OTHER...]: does a setting of the prompt path cost the answers anything over a whole long context? Each of them is
a run's table (fnx_run whole, or fnx_run logits: an .lgr file), or several with commas in the same order, one a text: with the setting; without it; and without it but with
changes that nobody would call a fault, other chunks say, and so other last bits. The tables must have the same coverage. Older runs omit the first
reply token of each turn and cannot be compared with runs that include it.

THE RULE, version 2, 26 December 2026. A run is held against the version that stood when it was started (--rule 1).
  Before the run: WITH and WITHOUT cut the first tokens of a text alike. How they are computed sets a state that the model carries through all the
  rest, so two cuts differ over a whole text by more than most settings do, on the very same code.
  1. The harmless changes say what a text can decide, two of them at least. If one of them is off by more than 0.005 nat, the text cannot
     decide that limit: it says at most that the setting costs more than they do, or that it does not.
  2. Else the setting is cleared if the texts' own tokens cost at most two standard errors and 0.005 nat more with it than without.
  3. In both cases its likeliest token is another than without it no more often than the harmless changes make it, and 3 in 1,000.
The standard error goes by blocks of nine reads (nine windows of an .lgr file): the tokens behind one read stand or fall together, and neighbouring reads are alike.
What a model wrote itself decides finely, what it was given (a user's text, a tool's output) does not: docs/verification.md has the figures.
Version 1, 25 December 2026: one harmless change, which only point 3 looked at, points 2 and 3, and the standard error by single reads.
Exit code 0: cleared, 1: not, 2: this text cannot decide it, 3: void, as the rows are not the same ones or the setting changed nothing at all."""
import math
import statistics
import struct
import sys

COST, OFTEN, BLOCK, WINDOW = 0.005, 0.003, 9, 16


def scores(path):
    """an .lgr file's rows as a table's: a read is a window of 16; a token outside the 64 best costs at least as much as the last of them"""
    b = open(path, "rb").read()
    best, prompt = struct.unpack_from("<Ii", b, 4)
    at = 12 + 4 * prompt
    rows, = struct.unpack_from("<i", b, at)
    at += 4
    for i in range(rows):
        token, whole = struct.unpack_from("<if", b, at)
        top = [struct.unpack_from("<if", b, at + 8 + 8 * k) for k in range(best)]
        at += 8 + 8 * best
        yield i // WINDOW, prompt, prompt + i, token, whole - dict(top).get(token, top[-1][1]), top[0][0]


def lines(path):
    for line in open(path):
        if line[0] != "#":
            read, length, at, token, cost, top = line.split()
            yield int(read), int(length), int(at), int(token), float(cost), int(top)


def table(paths):
    return {(text, read, at): (length, token, cost, top) for text, path in enumerate(paths.split(","))
            for read, length, at, token, cost, top in (scores if path.endswith(".lgr") else lines)(path)}


def dearer(a, b, keys, block=1):
    """how much more a token costs in a than in b, and the standard error of that from block to block of so many reads"""
    reads = {}
    for k in keys:
        reads.setdefault((k[0], k[1] // block), []).append(a[k][2] - b[k][2])
    n, mean = len(keys), sum(map(sum, reads.values())) / len(keys)
    r = len(reads)
    return mean, math.sqrt(r / (r - 1) * sum((sum(v) - mean * len(v)) ** 2 for v in reads.values())) / n if r > 1 else math.inf


def other(a, b, keys):
    return sum(a[k][3] != b[k][3] for k in keys) / len(keys)


def main(argv):
    rule = 2
    if argv[1:2] == ["--rule"] and argv[2:3] in (["1"], ["2"]):
        rule, argv = int(argv[2]), argv[:1] + argv[3:]
    if len(argv) < 4 or (rule == 1 and len(argv) > 4) or argv[1].startswith("-"):
        print(__doc__)
        return 3
    on, off, *moved = map(table, argv[1:])
    if not on or any({k: v[:2] for k, v in t.items()} != {k: v[:2] for k, v in off.items()} for t in (on, *moved)):
        print(f"void: not the same rows: {', '.join(str(len(t)) for t in (on, off, *moved))}")
        return 3
    if all(on[k][2:] == off[k][2:] for k in off):
        print("void: the setting changed nothing at all")
        return 3
    keys, block = list(off), 1 if rule == 1 else BLOCK
    d, se = dearer(on, off, keys, block)
    harmless = [dearer(t, off, keys, block) for t in moved]
    o, m = other(on, off, keys), max(other(t, off, keys) for t in moved)
    end = {t: max(k[2] for k in keys if k[0] == t) for t in {k[0] for k in keys}}
    print(f"{len(keys)} tokens behind {len({k[:2] for k in keys})} reads of {len({k[0] for k in keys})} texts, up to position {max(k[2] for k in keys)}: "
          f"{statistics.fmean(v[2] for v in off.values()):.4f} nat a token without the setting (rule {rule})")
    print(f"with it {d:+.5f} +- {se:.5f} nat; the harmless changes " + ", ".join(f"{x:+.5f} +- {e:.5f}" for x, e in harmless))
    print(f"another likeliest token: {1000 * o:.1f} in 1,000 with it, {1000 * m:.1f} with a harmless change")
    first = [k for k in keys if k[1] == 0]
    print(f"behind the first read {sum(on[k][2] == off[k][2] for k in first)} of {len(first)} tokens cost the very same with it and without")
    for name, part in (("reads of up to 256", lambda k: off[k][0] <= 256), ("257 to 600", lambda k: 256 < off[k][0] <= 600), ("601 to 2,399", lambda k: 600 < off[k][0] < 2400),
                       ("2,400 and more", lambda k: off[k][0] >= 2400), ("the first half of a text", lambda k: 2 * k[2] < end[k[0]]), ("the second half", lambda k: 2 * k[2] >= end[k[0]])):
        some = [k for k in keys if part(k)]
        if len({k[:2] for k in some}) > 1:
            x, e = dearer(on, off, some)
            print(f"  behind {name}: {x:+.5f} +- {e:.5f} nat, another likeliest token {1000 * other(on, off, some):.1f} and {1000 * max(other(t, off, some) for t in moved):.1f} in 1,000 ({len(some)} tokens)")
    apart = max(abs(x) for x, _ in harmless)
    cheap, seldom, fine = d <= 2 * se and d <= COST, o <= m + OFTEN, rule == 1 or (len(moved) > 1 and apart <= COST)
    if not fine and seldom and d <= max(2 * se, apart):
        print("cannot decide it: " + (f"harmless changes are up to {apart:.3f} nat off here, and {COST} is the limit; the setting costs no more than they do" if apart > COST else
                                      "one harmless change does not say how far two of them are apart"))
        return 2
    dear = not cheap if fine else d > max(2 * se, apart)
    print("cleared" if not dear and seldom else "NOT cleared: " + " and ".join((["it costs more"] if dear else []) + (["another first choice too often"] if not seldom else [])))
    return 0 if not dear and seldom else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
