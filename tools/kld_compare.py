#!/usr/bin/env python3
"""kld_compare.py A.tsv B.tsv: two runs of `fnx_run kld` over the same base, row by row: how much farther from the unquantized
model B is than A, with the error of that difference from piece to piece (a piece's rows hang together, so rows alone would
make it look smaller than it is)."""
import statistics
import sys


def rows(path):
    out = {}
    for line in open(path):
        if line[0] != "#":
            piece, row, kld, nll, _, same = line.split()
            out[int(piece), int(row)] = float(kld), float(nll), int(same)
    return out


a, b = map(rows, sys.argv[1:3])
if a.keys() != b.keys():
    sys.exit(f"not the same rows: {len(a)} and {len(b)}, {len(a.keys() & b.keys())} in both")
pieces = {}
for k in a:
    pieces.setdefault(k[0], []).append(b[k][0] - a[k][0])
means = [statistics.fmean(v) for v in pieces.values()]
err = statistics.stdev(means) / len(means) ** 0.5 if len(means) > 1 else float("nan")
print(f"KL to the base: {statistics.fmean(v[0] for v in a.values()):.5f} and {statistics.fmean(v[0] for v in b.values()):.5f}, "
      f"difference {statistics.fmean(means):+.5f} +- {err:.5f} over {len(means)} pieces")
print(f"the same likeliest token: {100 * statistics.fmean(v[2] for v in a.values()):.2f}% and {100 * statistics.fmean(v[2] for v in b.values()):.2f}%; "
      f"farther in B: {100 * statistics.fmean(b[k][0] > a[k][0] for k in a):.1f}% of the rows")
