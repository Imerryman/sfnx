"""phase_card.py PHASE NAME=RUN...: one phase of agent_bench.py in the figures somebody asks for: tokens a second written, all agents together and one while it writes; how fast a new long conversation and a turn's new tokens are read; first word, turn time"""
import json, statistics as st, sys
from pathlib import Path
phase = sys.argv[1]; q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
rows = []
for a in sys.argv[2:]:
    name, run = a.split("=", 1); T = [t for f in Path(run).glob("*.turns.jsonl") for t in map(json.loads, open(f)) if "error" not in t]; X = [t for t in T if t["phase"] == phase]
    if not X: print(name, "has no phase", phase); continue
    ends = [max(t["last"] for t in X if t["who"] == w) for w in {t["who"] for t in X}]; a0, b0 = min(t["sent"] for t in X), min(ends)   # while everybody is at it
    inside = [t for t in X if t["last"] <= b0 + 1e-6]; total = sum(t["n"] for t in inside) / (max(t["last"] for t in inside) - a0)
    w = [(t["n"] - 1, t["last"] - t["sent"] - t["first"]) for t in X if t["n"] > 20]; mean = sum(x for x, _ in w) / sum(y for _, y in w)
    opens = [t for t in T if t["phase"].startswith("open") and t["new"] > 50000]; big = [t for t in opens if t.get("cached")] or opens
    read = lambda lo, hi: (lambda v: (sum(t["new"] for t in v) / sum(t["prompt_ms"] / 1e3 for t in v), st.median(t["prompt_ms"] / 1e3 for t in v), len(v)) if v else (float("nan"), float("nan"), 0))([t for t in X if lo <= t["new"] < hi and t.get("prompt_ms")])
    r1, r2 = read(100, 512), read(512, 4096)
    rows.append([name, len({t["who"] for t in X}), len(X), f"{total:.0f}", f"{st.median(t['speed'] for t in X if t.get('speed')):.0f} / {mean:.0f}", f"{sum(t['new'] for t in big) / sum(t['first'] for t in big):.0f} ({st.mean(t['first'] for t in big):.1f} s)",
                 f"{r1[0]:.0f} ({r1[1]:.2f} s, {r1[2]})", f"{r2[0]:.0f} ({r2[1]:.2f} s, {r2[2]})", f"{st.median(t['first'] for t in X):.2f}, {q([t['first'] for t in X], .95):.1f}, {max(t['first'] for t in X):.1f}", f"{st.median(t['turn'] for t in X):.1f}, {q([t['turn'] for t in X], .95):.1f}",
                 f"{st.mean(t['new'] for t in X):.0f}, {st.mean(t['n'] for t in X):.0f}", f"{sum(all(t['call']) for t in X if t.get('call') and t['finish'] != 'length')} of {sum(bool(t.get('call')) and t['finish'] != 'length' for t in X)}"])
print("| | Agents | Turns | Written, tokens/s, all together | One agent while it writes: median / mean | New conversation read, tokens/s (seconds) | Reads of 100 to 511 tokens, tokens/s (median, how many) | 512 to 4,095 | First word, s: median, 19 in 20, longest | A turn, s: median, 19 in 20 | Read, written a turn | Calls right |\n" + "|---" * 12 + "|")
for r in rows: print("| " + " | ".join(map(str, r)) + " |")
