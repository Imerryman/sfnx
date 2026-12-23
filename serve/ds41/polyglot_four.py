#!/usr/bin/env python3
"""What a third and fourth try bring (polyglot_worker.py with GO_ON), as Markdown: polyglot_four.py NAME=POLYDIR:RUN:MORE[:KEPT] ...

RUN: the two tries. MORE: what it got wrong, gone on with. KEPT: the same again with the thinking of the earlier replies sent along. Reported beside the score and never in it: "right within
four" is right within two, plus these. Standard library only."""
import json, math, sys
from collections import Counter
from pathlib import Path

from polyglot_tests import tries

NOBODY = {"javascript/affine-cipher", "javascript/resistor-color-trio"}
pct = lambda a, b: f"{a} of {b} ({100 * a / b:.1f}%)" if b else "-"


def done(P, run):
    out = {}
    for l in open(P / f"{run}.done.jsonl"):
        r = json.loads(l)
        if r.get("outcomes"): out[r["ex"]] = r
    return out


def said(P, run, ex, n):   # what the tests said after try n
    t = tries(ex.split("/")[0], (P / run / ex.split("/")[0] / "exercises/practice" / ex.split("/")[1] / ".aider.chat.history.md").read_text(errors="replace"))
    if len(t) < n: return "?"
    t = t[n - 1]
    return "wording" if t["end"] == "tests" and t["wording"] == t["failed"] else "few" if t["end"] == "tests" and t["of"] and t["failed"] <= t["of"] / 4 else t["end"]


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows: print("| " + " | ".join(map(str, r)) + " |")
    print()


first, by, kept = [], {}, []
for a in sys.argv[1:]:
    name, _, spec = a.partition("="); P, run, more, *k = spec.split(":"); P = Path(P)
    two, on = done(P, run), done(P, more)
    wrong = [ex for ex, r in two.items() if not any(r["outcomes"]) and ex not in NOBODY]
    late = [ex for ex in wrong if ex not in on]
    third, fourth = sum(len(on[ex]["outcomes"]) == 3 for ex in wrong if ex in on), sum(len(on[ex]["outcomes"]) == 4 and on[ex]["outcomes"][-1] for ex in wrong if ex in on)
    right = sum(any(r["outcomes"]) for r in two.values())
    first.append([name, pct(right, len(two)), len(wrong), third, fourth, len(wrong) - len(late) - third - fourth, len(late), pct(right + third + fourth, len(two))])
    c, w = Counter(), Counter()
    for ex in wrong:
        if ex in on: s = said(P, run, ex, 2); c[s] += 1; w[s] += on[ex]["outcomes"][-1]
    by[name] = c, w
    if k:
        with_ = done(P, k[0]); both = [ex for ex in wrong if ex in on and ex in with_]
        r = lambda d, ex: d[ex]["outcomes"][-1]
        x, y = sum(r(with_, e) and not r(on, e) for e in both), sum(r(on, e) and not r(with_, e) for e in both); n, m = len(both), x + y
        p = min(1.0, 2 * sum(math.comb(m, i) for i in range(min(x, y) + 1)) / 2 ** m) if m else 1.0
        d, h = (x - y) / max(1, n), 1.96 * math.sqrt(max(m - (x - y) ** 2 / max(1, n), 1)) / max(1, n)
        tok = lambda d: sum(d[e].get("completion_tokens") or 0 for e in both) / max(1, n)
        kept.append([name, n, sum(r(on, e) for e in both), sum(r(with_, e) for e in both), x, y, f"{100 * d:+.0f} points ({100 * (d - h):+.0f} to {100 * (d + h):+.0f})", f"{p:.2g}", f"{tok(on):.0f}, {tok(with_):.0f}"])
print("## A third and a fourth try\n\nWhat was wrong after two tries went on from where it stood: the same conversation, the same files, the last test output. The two exercises nobody can pass are left out of it, not out of the totals.\n")
table(["", "right within two", "went on", "right on the third", "on the fourth", "still wrong", "not done", "right within four"], first)
kinds = {"compile": "did not compile", "wording": "only the exact wording of an exception", "few": "a quarter of the tests or fewer", "tests": "more of them, or not known how many", "timeout": "ran out of time", "?": "not understood"}
table(["what the tests had said after the second try", *(f"{n}: right within four" for n in by)], [[t, *(f"{w[k]} of {c[k]}" for c, w in by.values())] for k, t in kinds.items() if any(c[k] for c, _ in by.values())])
if kept: table(["thinking of earlier replies", "exercises", "right, left out", "right, sent along", "only sent along", "only left out", "difference", "p", "tokens written an exercise"], kept)
