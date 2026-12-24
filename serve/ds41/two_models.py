#!/usr/bin/env python3
"""Two models (or any arms) in the same agent benchmark, as the clients saw them: two_models.py LABEL=RUN LABEL=RUN [PHASE...]      RUN: hold.sh's folder with agent_bench.py's NAME.turns.jsonl

A row a phase and arm: a turn's time, the time to the first token and to the first one that is shown, 19 in 20 and the longest, tokens read and written a turn, the characters a token of its own text has (two tokenizers cut
the same text differently), how much of what it wrote was thinking, the speed of writing, replies cut at the cap, calls that were right. It says nothing about turns an hour: arms read and write unequally much, and
window_rate.py --arms --tokens has the measure that allows for it."""
import json, statistics as st, sys
from pathlib import Path

arms = [a.split("=", 1) for a in sys.argv[1:] if "=" in a]; phases = [a for a in sys.argv[1:] if "=" not in a] or ["two", "three", "six"]
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
print("| Agents | Arm | Turns | A turn, s: median, 19 in 20 | First token, s: median, 19 in 20, longest | First shown, s: median, 19 in 20 | Tokens read, written a turn | Characters a token | Thinking | Writing, tok/s | Cut | Calls right |\n" + "|---" * 12 + "|")
for p in phases:
    for label, run in arms:
        T = [t for f in sorted(Path(run).glob("*.turns.jsonl")) for t in map(json.loads, open(f)) if t["phase"] == p and "error" not in t]
        if not T: print(f"| {p} | {label} | not there |"); continue
        said = {(s["who"], s["seed"]): s for f in Path(run).glob("*.said.jsonl") for s in map(json.loads, open(f)) if s["phase"] == p}
        shown = sum(len(s.get("said") or "") + sum(len(c["function"]["name"]) + len(c["function"]["arguments"]) for c in s.get("calls") or []) for t in T if (s := said.get((t["who"], t["seed"]))))
        thought, tokens = sum(t.get("thought") or 0 for t in T), sum(t["n"] for t in T); first, seen = [t["first"] for t in T], [t["seen"] for t in T if t.get("seen") is not None]; turn = [t["turn"] for t in T]
        print(f"| {p} | {label} | {len(T)} | {st.median(turn):.1f}, {q(turn, .95):.1f} | {st.median(first):.1f}, {q(first, .95):.1f}, {max(first):.1f} | " + (f"{st.median(seen):.1f}, {q(seen, .95):.1f}" if seen else "-")
              + f" | {st.mean(t['new'] for t in T):.0f}, {tokens / len(T):.0f} | {(thought + shown) / tokens:.2f} | {100 * thought / max(1, thought + shown):.0f}% | {st.median(t['speed'] for t in T if t.get('speed')):.0f} | "
              f"{sum(t['finish'] == 'length' for t in T)} | {sum(all(t['call']) for t in T if t.get('call'))} of {sum(bool(t.get('call')) for t in T)} |")
