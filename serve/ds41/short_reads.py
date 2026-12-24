#!/usr/bin/env python3
"""short_reads.py LAB_LOG [NAME...]: short_reads.sh's arms against the first one, size by size: the mean ms of an arm's repeats, how far they lie apart, and the difference; then sums over ranges of sizes. NAME: what to call the arms.
KL is the engine's own word on the tokens behind a read: 0 is the same bits as the first arm's."""
import re, statistics as st, sys
rows = {}
for l in open(sys.argv[1], errors="replace"):
    if m := re.match(r"turns (\d+): (\d+) rows at \d+, ms:([^;]*)(?:; KL:(.*))?", l):
        n = int(m[2]); arms = [[float(x) for x in a.split()] for a in m[3].split("|")]
        if len(arms) > 1 and n not in rows: rows[n] = (arms, (m[4] or "").split())
if not rows: sys.exit("no lines 'turns N: ROWS rows at HELD, ms: a a | b b'")
k = len(next(iter(rows.values()))[0]); names = (sys.argv[2:] + [f"arm {i}" for i in range(len(sys.argv) - 2, k)])[:k]
print("| Rows | " + " | ".join(f"{n}, ms (apart)" for n in names) + " | " + " | ".join(f"{n} against {names[0]}" for n in names[1:]) + " | KL |\n|" + "---|" * (2 * k + 1))
for n, (a, kl) in sorted(rows.items()):
    m = [st.mean(x) for x in a]
    print(f"| {n} | " + " | ".join(f"{y:.0f} ({max(x) - min(x):.0f})" for x, y in zip(a, m)) + " | " + " | ".join(f"{y - m[0]:+.0f} ms, {100 * (y / m[0] - 1):+.1f}%" for y in m[1:]) + f" | {' '.join(kl)} |")
for name, lo, hi in (("48 to 240", 48, 240), ("128 to 240", 128, 240), ("96 to 540", 96, 540), ("540 to 1,024", 540, 1024), ("all", 0, 10**9)):
    S = [a for n, (a, _) in rows.items() if lo <= n <= hi]
    if not S: continue
    m = [sum(st.mean(a[i]) for a in S) for i in range(k)]; won = [sum(st.mean(a[i]) < st.mean(a[0]) for a in S) for i in range(1, k)]
    print(f"{name} rows, {len(S)} sizes: " + "; ".join(f"{names[i]} {100 * (m[i] / m[0] - 1):+.1f}%, {(m[i] - m[0]) / len(S):+.1f} ms a read, shorter in {won[i - 1]} of {len(S)}" for i in range(1, k)))
