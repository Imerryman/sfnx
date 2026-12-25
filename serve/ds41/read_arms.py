"""read_arms.py RULE LOG...: what a `turns=` lab's arms take for reads of several sizes, against a card's limit. The medians of each size and arm; exit code 0 passed, 1 not, 3 there is nothing to judge.

  r10   arm 1 (prices of their own above 1,024 rows) against arm 0: the five sizes at least 3% shorter on the mean, and none more than 1% longer.
  r05   arm 1 (the split weighed for several loads of the pool) against arm 0: read alone, its six sizes added up take at most 2% longer. (What it is for is a read beside others: line_arms.py.)
  list  the deciding repeat of R17's second limit (Codex and the coordinator, 25 December 2026, fixed before the run): arm 1 (one launch and the list) against arm 0 (one launch, no list), 40 reads an arm and size at least, to a
        hundredth of a ms. The sum of the six sizes' medians decides alone, and by itself, not together with the first run: -0.40% or less passes, anything else is out, and it is not measured a third time. Other bits: out.
  r17   arm 2 (the CPU's rows by a list) against arm 0 and arm 1 (by one launch): the sizes' times added up at least 2.0% less than arm 0's and 0.4% less than arm 1's, and the same answers to the last bit."""
import random
import re
import statistics as st
import sys

LINE = re.compile(r"^turns (\d+): (\d+) rows at (\d+), ms:(.*?); KL:(.*)$")


def reads(paths):
    """{rows: [[ms of arm 0], [ms of arm 1], ...]}, {rows: the largest KL to arm 0's first read, by arm}"""
    ms, kl = {}, {}
    for path in paths:
        for line in open(path, encoding="utf-8", errors="replace"):
            if m := LINE.match(line.strip()):
                rows, arms = int(m[2]), [[float(x) for x in a.split()] for a in m[4].split("|")]
                at, far = ms.setdefault(rows, [[] for _ in arms]), kl.setdefault(rows, [0.0] * len(arms))
                if len(at) != len(arms):
                    raise SystemExit(f"{path}: {rows} rows with {len(arms)} arms and with {len(at)}")
                for i, (a, k) in enumerate(zip(arms, m[5].split())):
                    at[i] += a
                    far[i] = max(far[i], float(k))
    return ms, kl


def change(ms, arm, against, total):
    """In %, below 0: shorter. total: of the sizes' medians added up; else the mean over the sizes of each one's own change"""
    a, b = [st.median(v[arm]) for v in ms.values()], [st.median(v[against]) for v in ms.values()]
    return 100 * (sum(a) / sum(b) - 1) if total else st.mean(100 * (x / y - 1) for x, y in zip(a, b))


def spread(ms, arm, against, total, n=1000):
    """Its standard error, by drawing the reads anew"""
    r = random.Random(1)
    return st.pstdev(change({k: [r.choices(x, k=len(x)) for x in v] for k, v in ms.items()}, arm, against, total) for _ in range(n))


def judge(rule, ms, kl):
    """-> (lines, passed)"""
    out = [f"{rows:5d} rows: " + " | ".join(f"{st.median(a):7.1f} ms" + (f" {100 * (st.median(a) / st.median(v[0]) - 1):+5.1f}%" if i else "") for i, a in enumerate(v)) + f"  ({len(v[0])} each; KL " +
           " ".join(f"{k:.0e}" for k in kl[rows]) + ")" for rows, v in sorted(ms.items())]
    asked = []
    if rule == "r10":
        mean, worst = change(ms, 1, 0, False), max(100 * (st.median(v[1]) / st.median(v[0]) - 1) for v in ms.values())
        asked = [(f"the sizes on the mean {mean:+.2f}% (+- {spread(ms, 1, 0, False):.2f}), asked for -3%", mean <= -3), (f"the worst of them {worst:+.2f}%, +1% allowed", worst <= 1)]
    elif rule == "r05":
        alone = change(ms, 1, 0, True)
        asked = [(f"alone all sizes together {alone:+.2f}% (+- {spread(ms, 1, 0, True):.2f}), +2% allowed", alone <= 2)]
    elif rule == "list":
        total, far = change(ms, 1, 0, True), max(max(v) for v in kl.values())
        asked = [(f"the sum of the medians {total:+.3f}% (+- {spread(ms, 1, 0, True):.3f}, {sum(st.median(v[1]) for v in ms.values()):.2f} against {sum(st.median(v[0]) for v in ms.values()):.2f} ms), asked for -0.40% or less", total <= -.40), (f"the answers' largest KL {far:.0e}, none allowed", far == 0)]
    else:
        parent, once, far = change(ms, 2, 0, True), change(ms, 2, 1, True), max(max(v) for v in kl.values())
        asked = [(f"all sizes together {parent:+.2f}% against the parent (+- {spread(ms, 2, 0, True):.2f}), asked for -2.0%", parent <= -2),
                 (f"and {once:+.2f}% against one launch (+- {spread(ms, 2, 1, True):.2f}), asked for -0.4%", once <= -.4), (f"the answers' largest KL {far:.0e}, none allowed", far == 0)]
    return out + [f"{'ok  ' if ok else 'NOT '} {what}" for what, ok in asked], all(ok for _, ok in asked)


def main():
    rule, paths = sys.argv[1], sys.argv[2:]
    want, least = {"r05": (6, 2), "r10": (5, 2), "r17": (6, 3), "list": (6, 2)}[rule], 40 if rule == "list" else 4
    ms, kl = reads(paths)
    if len(ms) != want[0] or any(len(v) != want[1] or min(map(len, v)) < least for v in ms.values()):
        print(f"{rule}: {want[0]} sizes with {want[1]} arms, {least} reads each at least, and there are {[(k, [len(a) for a in v]) for k, v in sorted(ms.items())]}")
        return 3
    lines, passed = judge(rule, ms, kl)
    print("\n".join(lines + [f"{rule}: {'PASSED' if passed else 'NOT PASSED'}"]))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
