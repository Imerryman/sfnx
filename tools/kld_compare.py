#!/usr/bin/env python3
"""kld_compare.py A.tsv B.tsv: two runs of `fnx_run kld` over the same base, row by row: how much farther from the unquantized
model B is than A, with the error of that difference from piece to piece (a piece's rows hang together, so rows alone would
make it look smaller than it is). The TSVs must include the base fingerprint and shape from a completed run."""
import re
import statistics
import sys


def rows(path):
    identity, out = None, {}
    with open(path) as table:
        for number, line in enumerate(table, 1):
            try:
                if line.startswith("# kld-v1"):
                    if identity is not None:
                        raise ValueError("more than one base identity")
                    _, _, ctx, vocab, pieces, count, fingerprint = line.split()
                    ctx, vocab, pieces, count = map(int, (ctx, vocab, pieces, count))
                    if ctx < 4 or vocab < 2 or pieces < 1 or count != ctx - 1 - ctx // 2:
                        raise ValueError("invalid base shape")
                    if not re.fullmatch("[0-9a-f]{16}", fingerprint):
                        raise ValueError("invalid base fingerprint")
                    identity = (ctx, vocab, pieces, count, fingerprint)
                elif line.strip() and not line.startswith("#"):
                    piece, row, kld, nll, _, same = line.split()
                    key = int(piece), int(row)
                    if key in out:
                        raise ValueError("duplicate scored row")
                    out[key] = float(kld), float(nll), int(same)
            except ValueError as e:
                raise ValueError(f"{path}:{number}: {e}") from e
    if identity is None:
        raise ValueError(f"{path}: missing kld-v1 base identity. Rerun fnx_run kld to compare.")
    _, _, pieces, count, _ = identity
    if len(out) != pieces * count or any(not (0 <= p < pieces and 0 <= r < count) for p, r in out):
        raise ValueError(f"{path}: scored rows do not match the declared base shape")
    return identity, out


def main(argv):
    if len(argv) != 3:
        print("usage: kld_compare.py A.tsv B.tsv", file=sys.stderr)
        return 2
    try:
        (shape_a, a), (shape_b, b) = map(rows, argv[1:])
        if shape_a[:-1] != shape_b[:-1]:
            raise ValueError("different base shapes")
        if shape_a[-1] != shape_b[-1]:
            raise ValueError("different text or base fingerprints")
    except (OSError, ValueError) as e:
        print(f"kld_compare: {e}", file=sys.stderr)
        return 2
    pieces = {}
    for k in a:
        pieces.setdefault(k[0], []).append(b[k][0] - a[k][0])
    means = [statistics.fmean(v) for v in pieces.values()]
    err = statistics.stdev(means) / len(means) ** 0.5 if len(means) > 1 else float("nan")
    print(f"KL to the base: {statistics.fmean(v[0] for v in a.values()):.5f} and {statistics.fmean(v[0] for v in b.values()):.5f}, "
          f"difference {statistics.fmean(means):+.5f} +- {err:.5f} over {len(means)} pieces")
    print(f"the same likeliest token: {100 * statistics.fmean(v[2] for v in a.values()):.2f}% and {100 * statistics.fmean(v[2] for v in b.values()):.2f}%; "
          f"farther in B: {100 * statistics.fmean(b[k][0] > a[k][0] for k in a):.1f}% of the rows")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
