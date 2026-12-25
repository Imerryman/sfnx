#!/usr/bin/env python3
"""long_reads.py FOLDER TEXT...: what the real words behind a long read cost in each of long_reads.sh's arms (long-TEXT-ARM.lgr), and whether that hangs on where the experts are.

The rule, written on 24 December 2026 at 23:43 UTC, and at 23:58 with the scatter between reads, before there was a figure. For an arm against another: the mean difference in nats a word over all texts, with the larger of two
standard errors: over blocks of 20 words, and between reads, for a read is one draw. That one comes from `start`, `one` and `sums32`, which differ in last bits alone: their scatter on each text, taken together.
  A fault (exit code 3): `cards` and `movedcards`, the same way to compute with other experts in VRAM, differ by more than three standard errors and in the same direction on at least three texts of four; or `start` and `again`,
     the same work twice, are as far apart as `start` and `moved` are, where those are more than three standard errors apart: then a read's result hangs on time.
  The price of rows rounded to 8 bits: `cpu` costs more than `cards` by more than two standard errors, `start` lies between, and no fault.
  Rounding alone: none of these.
Exit code 0: one of the last two; 1: files are missing for the rule; 3: a fault."""
import statistics as st, struct, sys
from pathlib import Path

folder, texts = Path(sys.argv[1]), sys.argv[2:]
ARMS = ("start", "again", "one", "sums32", "cpu", "cards", "moved", "movedcards")


def load(path):   # an .lgr file's places: the word that comes there, the logsumexp over the vocabulary, the 64 best words and their logits
    b = path.read_bytes()
    if b[:4] != b"LGR1": raise SystemExit(f"{path}: not an .lgr file")
    k, n = struct.unpack_from("<Ii", b, 4)
    at = 12 + 4 * n
    if len(b) < at + 4: return None, None   # (cut off in the middle of its writing, where a lab ran out of time; as below)
    count, = struct.unpack_from("<i", b, at)
    row = struct.Struct("<if" + "if" * k)
    if len(b) != at + 4 + count * row.size: return None, None
    rows = [row.unpack_from(b, at + 4 + i * row.size) for i in range(count)]
    return None, [(r[0], r[1], r[2::2], r[3::2]) for r in rows]


def cost(p):   # of the word that comes there
    at = {t: i for i, t in enumerate(p[2])}
    return p[1] - p[3][at[p[0]]] if p[0] in at else p[1] - p[3][-1] + 1.0   # (outside the 64 best: a little below the last of them)


c = {}
for t in texts:
    for a in ARMS:
        f = folder / f"long-{t}-{a}.lgr"
        rows = load(f)[1] if f.exists() and f.stat().st_size > 12 else None
        if rows: c[t, a] = [cost(p) for p in rows]
have = [t for t in texts if (t, "start") in c]
blocks = lambda d: [sum(d[i:i + 20]) / 20 for i in range(0, len(d) - 19, 20)]


# what two reads of a text that differ in last bits alone are apart: one read's standard deviation, over the texts that have two such arms or three
draws = [[st.mean(c[t, a]) for a in ("start", "one", "sums32") if (t, a) in c] for t in have]
draws = [d for d in draws if len(d) > 1]
read = (sum(st.variance(d) * (len(d) - 1) for d in draws) / sum(len(d) - 1 for d in draws)) ** .5 if draws else None


def against(a, b, of=None):   # b - a, over these texts
    n = len([t for t in (of or have) if (t, a) in c and (t, b) in c])
    d = [y - x for t in (of or have) if (t, a) in c and (t, b) in c and len(c[t, a]) == len(c[t, b]) for x, y in zip(c[t, a], c[t, b])]
    if not d: return None
    k = blocks(d)
    s = sorted(d)
    return dict(mean=st.mean(d), error=max(st.stdev(k) / len(k) ** .5, read * (2 / n) ** .5 if read else 0), calm=st.mean(s[10:-10]), worse=sum(x > .01 for x in d), better=sum(x < -.01 for x in d))


print("What the 680 words behind each text cost, nats a word")
print(f"{'':12s}" + "".join(f"{a:>12s}" for a in ARMS))
for t in have: print(f"{t:12s}" + "".join(f"{st.mean(c[t, a]):12.4f}" if (t, a) in c else f"{'-':>12s}" for a in ARMS))
if read: print(f"\nReads that differ in last bits alone (start, one, sums32) scatter by {read:.4f} nats a word (one read's standard deviation)")
print("\nAgainst `start` (+: worse): mean +- error; without the ten largest swings either way; words that are worse / better by 0.01 and more")
for a in ARMS[1:]:
    for of in [[t] for t in have] + [have]:
        if r := against("start", a, of): print(f"  {a:11s} {of[0] if len(of) == 1 else 'all texts':10s} {r['mean']:+.4f} +- {r['error']:.4f}; {r['calm']:+.4f}; {r['worse']} / {r['better']}")
same, once = against("cards", "movedcards"), against("start", "again")
other, price = against("start", "moved"), against("cards", "cpu")
missing = [n for n, r in (("cards and movedcards", same), ("start and again", once), ("start and moved", other), ("cards and cpu", price)) if not r]
print("\nThe rule:")
if not read: missing.append("start with one or sums32")
if missing: print("  CANNOT BE JUDGED: nothing to compare for " + ", ".join(missing)); sys.exit(1)
signs = [against("cards", "movedcards", [t]) for t in have]
signs = [r["mean"] for r in signs if r]
one_way = max(sum(x > 0 for x in signs), sum(x < 0 for x in signs))
f1 = abs(same["mean"]) > 3 * same["error"] and one_way >= min(3, len(signs))
f2 = abs(other["mean"]) > 3 * other["error"] and abs(once["mean"]) >= abs(other["mean"])
print(f"  the same way with other experts in VRAM (cards, movedcards): {same['mean']:+.4f} +- {same['error']:.4f}, one way on {one_way} of {len(signs)} texts: {'A FAULT' if f1 else 'no fault'}")
print(f"  the same work twice: {once['mean']:+.4f} +- {once['error']:.4f}; other experts in VRAM as it is served: {other['mean']:+.4f} +- {other['error']:.4f}: {'A FAULT: a read hangs on time' if f2 else 'no fault'}")
start = against("cards", "start")
paid = price["mean"] > 2 * price["error"] and -price["error"] <= start["mean"] <= price["mean"] + price["error"]
print(f"  every cold row rounded to 8 bits against none (cpu, cards): {price['mean']:+.4f} +- {price['error']:.4f}, as it is served {start['mean']:+.4f}: " + ("THE PRICE OF THE CPU'S 8 BITS" if paid else "no price to be seen"))
if not f1 and not f2 and not paid: print("  what is left is rounding")
sys.exit(3 if f1 or f2 else 0)
