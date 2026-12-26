#!/usr/bin/env python3
"""gave_way.py RUN_DIR...: agent_bench.py's reads that gave way to shorter ones (giveway_new_tokens): how many there were, how long they really were and how long they waited, a row a phase. The server reports such a read as one
new token and everything else as cached; its real size is the prompt less what the same agent's turn before had left in the lane. Markdown, standard library only."""
import json, statistics as st, sys
from pathlib import Path

print("| Run | Agents at work | Turns | Reads that had given way | Their tokens, median | First word of those: mean, longest | Of the others | Among the slowest one in twenty |\n|---|---|---|---|---|---|---|---|")
for d in map(Path, sys.argv[1:] or sys.exit(__doc__)):
    T, last, rows = sorted((t for f in d.glob("*.turns.jsonl") for t in map(json.loads, open(f)) if "error" not in t), key=lambda t: t["sent"]), {}, {}
    for t in T:
        w = t["who"]; real = t["prompt"] - (last[w]["prompt"] + last[w]["n"]) if w in last else t["prompt"]; last[w] = t
        rows.setdefault(t["phase"], []).append((t["first"], t["new"] <= 2 and real > 20, real))
    for p, r in rows.items():
        if p not in ("two", "three", "four", "five", "six"): continue
        g, o = [x for x in r if x[1]], [x for x in r if not x[1]]; tail = sorted(r, reverse=True)[:max(1, len(r) // 20)]
        say = lambda v: f"{st.fmean(x[0] for x in v):.1f}, {max(x[0] for x in v):.1f} s" if v else "-"
        print(f"| {d.name} | {p} | {len(r)} | {len(g)} | {st.median(x[2] for x in g) if g else 0:,.0f} | {say(g)} | {say(o)} | {sum(x[1] for x in tail)} of {len(tail)} |")
