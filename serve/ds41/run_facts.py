#!/usr/bin/env python3
"""run_facts.py RUN_DIR...: what else a setting changes, a row a run of agent_bench.py: long reads alone and beside agents at work, those agents' first word meanwhile, the experts that stay on the cards, the least
free card memory, the cards' use (gpu_use.py) with two and three agents. Markdown. The read beside others is timed by its first word and counted as the prompt less what open-b found cached: the server calls everything
a request had read before it gave way "cached" (132,606 of 132,607 in run 1223-211137-arm8-256), so its own figure says nothing."""
import json, re, sys
from pathlib import Path

from gpu_use import use

print("| Run | Long read alone, tokens a second | Beside two agents: first word, tokens a second | Turns those two finish in that time, their first word at the median and at its longest | Experts on the cards | Least free, MiB, card by card | Cards in use, two and three agents |\n|---|---|---|---|---|---|---|")
for d in map(Path, sys.argv[1:] or sys.exit(__doc__)):
    P = {p["phase"]: p for f in d.glob("*.phases.jsonl") for p in map(json.loads, open(f))}
    log = "".join(f.read_text(errors="replace") for f in d.glob("*.engine.log"))
    rate = lambda p: ", ".join(f"{x['rate']:.0f}" for x in p.get("long") or [])
    T = [t for f in d.glob("*.turns.jsonl") for t in map(json.loads, open(f)) if "error" not in t]
    c, others, stages = [t for t in T if t["phase"] == "beside" and t["who"] == "c"], sorted(t["first"] for t in T if t["phase"] == "beside" and t["who"] != "c"), {}
    done = sum(c[0]["sent"] <= t["last"] <= c[0]["sent"] + c[0]["first"] for t in T if t["phase"] == "beside" and t["who"] != "c") if c else 0   # while it was being read
    known = next((t["cached"] for t in T if t["phase"] == "open-b"), 0)
    for x in {*re.findall(r"ds41 budget: card \d+ VRAM \(device \d+, node (\d)\): weights \d+ \+ (\d+) resident experts", log)}: stages[x[0]] = max(stages.get(x[0], 0), int(x[1]))
    low = re.findall(r"VRAM free at its lowest ([0-9 /]+) MiB", log) or re.findall(r"VRAM free ([0-9 /]+) MiB", log)
    cards = {p: sum(u for u, _ in g.values()) / len(g) for p, _, g in use(d)}
    print(f"| {d.name} | {', '.join(rate(P[p]) for p in sorted(P) if p.startswith('open') and rate(P[p]))} | " + (f"{c[0]['first']:.0f} s, {(c[0]['prompt'] - known) / c[0]['first']:.0f}" if c else "-") + " | "
          + (f"{done}, {others[len(others) // 2]:.1f} s, the longest {others[-1]:.0f}" if others else "-") + f" | {' + '.join(str(stages[k]) for k in sorted(stages)) or '-'} | {low[-1].strip() if low else '-'} | "
          + (', '.join(f'{cards[p]:.0f}%' for p in ('two', 'three') if p in cards) or '-') + " |")
