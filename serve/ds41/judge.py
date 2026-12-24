"""One forced text scored by several settings (the lab's logits= runs), against each other and against the CPU reference.

    python3 judge.py [--limit KL,FIRST] REF.lgr|- A.lgr B.lgr [C.lgr ...]

A, B, ...: .lgr files of the same text; the first is what the others are compared with. REF: bin/ds41_ref's logits for it, or - for none.
--limit: exit 1 if one of them is further from A than KL nats a place in the mean, or has less than this share of its first choices, or if more than KL of the whole
in the mean is out of sight: the share of the tokens outside the 64 best differs by that much, or that much stands among the 64 best of one alone.
KL over the tokens that both have among their 64 best, and one bin for all the others; every position where a file's first choice is not A's, with each side's two best and the reference's."""
import json
import math
import struct
import sys
from pathlib import Path

vocab = Path(__file__).resolve().parents[2] / "data/tokenizer-ds41/vocab.json"
names = {v: k for k, v in json.loads(vocab.read_text()).items()} if vocab.exists() else {}


def word(t):
    return repr(names.get(t, str(t)).replace("Ġ", " ").replace("Ċ", "\n"))


def load(path):
    with open(path, "rb") as f:
        if f.read(4) != b"LGR1":
            raise SystemExit(f"{path}: not an .lgr file")
        k, n = struct.unpack("<Ii", f.read(8))
        prompt = struct.unpack(f"<{n}i", f.read(4 * n))
        steps = []
        for _ in range(struct.unpack("<i", f.read(4))[0]):
            tok, lse = struct.unpack("<if", f.read(8))
            d = struct.unpack("<" + "if" * k, f.read(8 * k))
            steps.append((tok, lse, d[0::2], d[1::2]))
    return prompt, steps


def kl(a, b):
    """KL from a to b over the tokens that both have among their 64 and one bin for all the others, how much more or less b has in that bin, and the share of the tokens that only one of the two has among its 64
    (the larger of the two shares: what the other has for them is not known, but that it is less than its 64th). (A place's logits come with the logsumexp over the whole
    vocabulary, so these are true probabilities. One bin for many tokens can only make the KL smaller: what the others do among themselves is not in it, no more than their share of the whole.)"""
    am, bm = dict(zip(a[2], a[3])), dict(zip(b[2], b[3]))
    p, q = zip(*((math.exp(am[t] - a[1]), math.exp(bm[t] - b[1])) for t in am if t in bm)) if set(am) & set(bm) else ((), ())
    p, q = [*p, max(1 - sum(p), 1e-9)], [*q, max(1 - sum(q), 1e-9)]   # (fp32 leaves up to 1e-6 of the whole uncertain)
    lone = max(sum(math.exp(l - s[1]) for t, l in zip(s[2], s[3]) if t not in other) for s, other in ((a, bm), (b, am)))
    return sum(x * math.log(x / y) for x, y in zip(p, q) if x), abs(p[-1] - q[-1]), lone


def distance(a, b):
    k, bins, lone = zip(*(kl(x, y) for x, y in zip(a, b)))
    return sum(k) / len(k), max(k), sum(x[2][0] == y[2][0] for x, y in zip(a, b)), len(k), sum(bins) / len(bins), sum(lone) / len(lone)


def against(a, b):
    mean, most, first, n, other, lone = distance(a, b)
    return f"KL mean {mean:.1e} max {most:.1e}, first choice agrees {first} of {n}, the other tokens' share differs by {other:.1e}, {lone:.1e} stand among one's 64 best alone"


def within(a, b, limit):
    mean, _, first, n, other, lone = distance(a, b)
    return mean <= limit[0] and first >= limit[1] * n and other <= limit[0] and lone <= limit[0]


def main():
    args = sys.argv[1:]
    limit = [float(x) for x in args[1].split(",")] if args[0] == "--limit" else None
    if limit: args = args[2:]
    files = args[1:]
    runs = [load(f) for f in files]
    ref = None if args[0] == "-" else load(args[0])
    for f, r in zip(files[1:] + ([args[0]] if ref else []), runs[1:] + ([ref] if ref else [])):
        if limit and len(r[1]) != len(runs[0][1]): raise SystemExit(f"{f}: {len(r[1])} places, not {len(runs[0][1])}")
        n = min(len(r[1]), len(runs[0][1]))
        if r[0] != runs[0][0] or [s[0] for s in r[1][:n]] != [s[0] for s in runs[0][1][:n]]:
            raise SystemExit(f"{f}: another text")
    if ref:
        for f, r in zip(files, runs):
            print(f"reference vs {f}: {against(ref[1], r[1])}")
    for f, r in zip(files[1:], runs[1:]):
        print(f"{files[0]} vs {f}: {against(runs[0][1], r[1])}")
        for i, (a, b) in enumerate(zip(runs[0][1], r[1])):
            if a[2][0] != b[2][0]:
                best = lambda s: f"{word(s[2][0])} {s[3][0]:.3f}, {word(s[2][1])} {s[3][1]:.3f}"
                print(f"   at {i}: {best(a)} | {best(b)}" + (f" | reference {best(ref[1][i])}" if ref and i < len(ref[1]) else ""))
    far = [f for f, r in zip(files[1:], runs[1:]) if limit and not within(runs[0][1], r[1], limit)]
    for f in far: print(f"{f}: further from {files[0]} than {limit[0]} nats a place, that much out of sight, or {limit[1]:.1%} of its first choices")
    sys.exit(bool(far))


if __name__ == "__main__": main()
