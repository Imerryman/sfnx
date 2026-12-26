"""Does it matter to the answers that a bulk read rounds its sums to fp16 on their way round the cards, over a whole context? From the tables of whole_context.sh.

    python3 whole_judge.py OUT CONVERSATION...      (in a tree's root, for serve/ds41/read_gate.py)

Every conversation was read from its first token on in three ways: fp16 (as it is served), fp32 (the sums as fp32), chunks (as it is served, in chunks of 2,048 rows and not 4,096: another rounding, and no fault).

THE RULE, written down on 24 December 2026 at 18:50 UTC, before the run. fp16 is cleared if
  1. the replies' own tokens cost with fp16 at most two standard errors and 0.005 nat more than with fp32, and
  2. its first choice is another than fp32's no more often than another than that of the 2,048 chunks, and 3 in 1,000.
All tokens of both conversations count together, each once; the standard error goes by reads, as the tokens behind one read stand or fall together. Tokens behind a reply's end do not count: the model did not write them.
The three ways are three runs, so there is no KL between their answers, only what the text's tokens cost and which token came first.

Void when a table is missing, not whole, or not of these reads, or when fp32 gave fp16's very answers everywhere (then the setting did nothing). Exit code: 0 cleared, 1 not, 3 void.
Not judged, but said: the same for the first word of a reply, by conversation, and what fp32 costs in time."""
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, "serve/ds41")
from read_gate import read

WAYS, COST, OFTEN = ("fp16", "fp32", "chunks"), 0.005, 3e-3


def answers(out, name, void):
    """{(conversation, read, token): {way: (cost, first choice)}} of the replies' own tokens"""
    own, at = [int(x) for x in (out / f"{name}.own").read_text().split()], defaultdict(dict)
    for way in WAYS:
        path = out / f"{name}_{way}.txt"
        if not path.is_file():
            void.append(f"{name}: no table for {way}")
            continue
        names, titles, rows, missing = read([path])
        void += [f"{name}, {way}: {x}" for x in missing]
        if list(names.values()) != ["-"] or len(titles) != 1 or len({turn for (_, turn), _ in rows}) != len(own):
            void.append(f"{name}, {way}: {len(titles)} runs with arms {list(names.values())} and {len({turn for (_, turn), _ in rows})} reads, not one with {len(own)}")
        for ((_, turn), j), v in rows.items():
            if turn <= len(own) and j < own[turn - 1] and 0 in v:
                at[name, turn, j][way] = (v[0].cost, v[0].top)
    return at


def cost(at, a, b):   # how much more the tokens cost in way a than in b, a token, and its standard error by reads
    reads = defaultdict(list)
    for (name, turn, _), v in at.items():
        reads[name, turn].append(v[a][0] - v[b][0])
    n = sum(map(len, reads.values()))
    d = sum(map(sum, reads.values())) / n
    k = len(reads)
    return d, math.sqrt(k / max(1, k - 1) * sum((sum(x) - d * len(x)) ** 2 for x in reads.values())) / n


def other(at, a, b): return sum(v[a][1] != v[b][1] for v in at.values())


def said(at, title):
    n = len(at)
    line = lambda a, b: "{:+.4f} +- {:.4f} nat, another first choice at {} ({:.1f} in 1,000)".format(*cost(at, a, b), other(at, a, b), 1e3 * other(at, a, b) / n)
    print(f"{title}: {n} tokens behind {len({k[:2] for k in at})} reads, {sum(v['fp16'][0] for v in at.values()) / n:.4f} nat each as it is served\n  fp16 against fp32:         {line('fp16', 'fp32')}\n  fp16 against 2,048 chunks: {line('fp16', 'chunks')}")


def times(log):
    """{(conversation, way): [tokens of the first read, its seconds, [(rows, ms) of every other]]}"""
    out, now = {}, None
    for line in log.splitlines():
        if m := re.match(r"lanes_decode set FNX_TURNS_TABLE=\S*/(\w+)_(\w+)\.txt", line):
            now = out.setdefault((m[1], m[2]), [0, 0.0, []])
        elif now and (m := re.match(r"turns \S+: (\d+) tokens read in ([\d.]+) s", line)):
            now[:2] = int(m[1]), float(m[2])
        elif now and (m := re.match(r"turns \d+: (\d+) rows at \d+, ms: ([\d.]+)", line)):
            now[2].append((int(m[1]), float(m[2])))
    return out


def prices(t, names):
    print("What fp32 costs in reading time:")
    for name in names:
        a, b = t.get((name, "fp16")), t.get((name, "fp32"))
        if a and b and a[1]:
            print(f"  a prompt of {a[0]:,} tokens at once: {a[1]:.1f} s as fp16, {b[1]:.1f} s as fp32 ({100 * (b[1] / a[1] - 1):+.1f}%)")
    pairs = [(x[0], x[1], y[1]) for name in names if (name, "fp16") in t and (name, "fp32") in t for x, y in zip(t[name, "fp16"][2], t[name, "fp32"][2]) if x[0] == y[0]]
    for low, high in (32, 99), (100, 1000), (1001, 1 << 30):
        some = [(x, y) for rows, x, y in pairs if low <= rows <= high]
        if some:
            whole = sum(x for x, _ in some)
            more = sum(y for _, y in some) / whole - 1
            print(f"  turns of {low:,} {f'to {high:,}' if high < 1 << 30 else 'and more'} tokens ({len(some)}): {whole / len(some):.0f} ms as fp16, {100 * more:+.1f}% as fp32 (+- {100 * math.sqrt(sum((y - x * (1 + more)) ** 2 for x, y in some)) / whole:.1f})")


def main(out, names):
    void, at = [], {}
    for name in names:
        at |= answers(out, name, void)
    lacking = sum(len(v) != len(WAYS) for v in at.values())
    if lacking or not at:
        void.append(f"{lacking} of {len(at)} tokens without an answer in all three ways")
    if void:
        print("VOID:", *void, sep="\n  ")
        return 3
    if all(v["fp16"] == v["fp32"] for v in at.values()):
        print("VOID: fp32 sums gave the very same answers at every token: the setting did nothing")
        return 3
    said(at, "Both conversations" if len(names) == 2 else "All conversations")
    for name in names:
        said({k: v for k, v in at.items() if k[0] == name}, f"Conversation {name}")
    said({k: v for k, v in at.items() if k[2] == 0}, "The first word of a reply")
    log = out / "whole.log"
    if log.is_file():
        prices(times(log.read_text(errors="replace")), names)
    (more, error), n = cost(at, "fp16", "fp32"), len(at)
    wrong = []
    if more > min(2 * error, COST) + 1e-6:
        wrong.append(f"the replies' own tokens cost {more:+.4f} nat more than with fp32, {more / error if error else math.inf:.1f} standard errors")
    if other(at, "fp16", "fp32") / n > other(at, "fp16", "chunks") / n + OFTEN:
        wrong.append(f"another first choice than fp32 at {1e3 * other(at, 'fp16', 'fp32') / n:.1f} in 1,000, than the 2,048 chunks at {1e3 * other(at, 'fp16', 'chunks') / n:.1f}")
    print("fp16 is NOT CLEARED: " + "; ".join(wrong) if wrong else "fp16 is CLEARED: rounding the sums on their way costs the answers nothing, over a whole context as well")
    return bool(wrong)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    raise SystemExit(main(Path(sys.argv[1]), sys.argv[2:]))
