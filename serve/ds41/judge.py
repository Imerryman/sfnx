"""One forced text scored by several settings (the lab's logits= runs), against each other and against the CPU reference.

    python3 judge.py REF.lgr|- A.lgr B.lgr [C.lgr ...]

A, B, ...: .lgr files of the same text; the first is what the others are compared with. REF: bin/ds41_ref's logits for it, or - for none.
KL over both sides' top 64; every position where a file's first choice is not A's, with each side's two best and the reference's."""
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


def kl(a, b):   # a token outside a side's 64 has that side's 64th logit: an upper bound
    am, bm = dict(zip(a[2], a[3])), dict(zip(b[2], b[3]))
    return sum(math.exp(p) * (p - q) for t in set(am) | set(bm) for p, q in ((am.get(t, a[3][-1]) - a[1], bm.get(t, b[3][-1]) - b[1]),))


def against(a, b):
    k = [kl(x, y) for x, y in zip(a, b)]
    return f"KL mean {sum(k) / len(k):.1e} max {max(k):.1e}, first choice agrees {sum(x[2][0] == y[2][0] for x, y in zip(a, b))} of {len(k)}"


files = sys.argv[2:]
runs = [load(f) for f in files]
ref = None if sys.argv[1] == "-" else load(sys.argv[1])
for f, r in zip(files[1:] + ([sys.argv[1]] if ref else []), runs[1:] + ([ref] if ref else [])):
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
