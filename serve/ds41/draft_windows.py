#!/usr/bin/env python3
"""Every window of a run with FNX_BATCH_TRACE=1, thinking and answers apart: how many drafts were offered, how many kept, and with what chances the engine offered them.

    draft_windows.py ENGINE_LOG REQUESTS.jsonl OUT.jsonl.gz      REQUESTS: a line a request with prompt, tokens (or n) and thinking (tokens): polyglot_metrics.py's table, or agent_bench.py's
                                                                 turns once thinking_tokens.py has counted them

OUT: a line a request, {"id", "thinking": [[kept, chance, chance, ...], ...], "answer": [...]}: a list a window, as many chances as drafts were offered (null where the plan was not found).
Printed as Markdown: drafts by position, the chances against what came of them, and what offering less or more would mean. A stream alone on the engine's solo path has no line a window: left
out, and said how much that is. Standard library only."""
import gzip, json, re, sys
from collections import Counter, defaultdict

log, table, dest = sys.argv[1:4]
found, open_, lane_of, pending, group, odd = [], {}, {}, {}, [], Counter()
fresh = True   # the acceptance lines since the last plan are one window's lanes; the next plan is for the same ones
for l in open(log, errors="replace"):
    if l.startswith("batch acceptance: "):
        m = re.match(r"batch acceptance: lane (\d+) source (\w+) offered (\d+) accepted (\d+) tokens (\d+)", l)
        if not m: continue
        lane, d, a, t = int(m[1]), int(m[3]), int(m[4]), int(m[5])
        if fresh: group, fresh = [], False
        group.append(lane)
        plan = pending.pop(lane, None)
        ok = plan is not None and plan[0] == d
        odd["windows"] += 1; odd["plan found"] += ok
        if lane in lane_of: open_[lane_of[lane]]["w"].append((t, a, d, plan[1] if ok else None))
    elif l.startswith("batch plan: "):
        parts = [(int(p[1]), [float(x) for x in p[2].split()][:int(p[1])]) for p in re.finditer(r"\| \w+ d=(\d+)((?: [\d.]+)*)", l)]
        fresh = True
        if len(parts) == len(group): pending.update(zip(group, parts))
    elif m := re.match(r"sfnx: slot (\d+) \(lane (\d+)\) admitted: prompt (\d+) = (\d+) reused \+ (\d+) read", l):
        open_[m[1]] = dict(p=int(m[3]), read=int(m[5]), lane=int(m[2]), w=[]); lane_of[int(m[2])] = m[1]; pending.pop(int(m[2]), None)
    elif m := re.match(r"sfnx: slot (\d+) done: (\d+) tokens", l):
        if x := open_.pop(m[1], None): lane_of.pop(x["lane"], None); found.append(dict(x, n=int(m[2])))
    elif m := re.match(r"sfnx: slot \d+: prompt (\d+) tokens = \d+ reused \+ (\d+) read in \d+ ms, (\d+) generated", l): found.append(dict(p=int(m[1]), read=int(m[2]), n=int(m[3]), w=None))

chains = []   # a request's stretches, in and out of the solo path (as in polyglot_metrics.py)
for x in found:
    more = lambda c: x["p"] - c[-1]["p"] - c[-1]["n"]
    c = next((c for c in reversed(chains) if -2 <= more(c) <= 120 and x["read"] <= max(0, more(c)) + 3), None)
    c.append(x) if c else chains.append([x])

R = [r for r in map(json.loads, open(table)) if (r.get("tokens") or r.get("n")) and r.get("thinking") is not None]
by = defaultdict(list)
for c in chains: by[c[0]["p"]].append(c)
W, alone, seen, missed = dict(thinking=[], answer=[]), Counter(), 0, 0
with gzip.open(dest, "wt") as out:
    for r in R:
        n, T = r.get("tokens") or r["n"], r["thinking"]
        c = next((c for c in by.get(r["prompt"], []) if abs(sum(x["n"] for x in c) - n) <= 2 * len(c) + (120 if n > 24000 else 0)), None)
        if not c: missed += 1; continue
        by[r["prompt"]].remove(c); seen += 1; at, mine = 0, dict(thinking=[], answer=[])
        for x in c:
            if x["w"] is None:
                alone["thinking"] += max(0, min(T, at + x["n"]) - at); alone["answer"] += max(0, at + x["n"] - max(T, at)); at += x["n"]; continue
            for t, a, d, ch in x["w"]:
                k = "thinking" if at + t <= T else "answer" if at >= T else None   # (the window with the end of the thinking in it is neither)
                at += t
                if k: mine[k].append([a, *(ch if ch is not None else [None] * d)]); W[k].append((a, d, ch, t))
        out.write(json.dumps(dict(id=r.get("id") or f"{r.get('phase')}/{r.get('who')}/{r.get('seed')}", **mine), separators=(",", ":")) + "\n")


def table_(head, rows): print("| " + " | ".join(head) + " |\n|" + "---|" * len(head)); [print("| " + " | ".join(map(str, r)) + " |") for r in rows]; print()


pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "-"
print(f"{seen} of {seen + missed} requests found in the engine's log, {odd['windows']} windows in it, the plan found for {pct(odd['plan found'], odd['windows'])}\n")
table_(["", "thinking", "answers"], [
    ["windows", *(len(W[k]) for k in W)], ["tokens a window", *(f"{sum(w[3] for w in W[k]) / max(1, len(W[k])):.2f}" for k in W)],
    ["drafts offered a window", *(f"{sum(w[1] for w in W[k]) / max(1, len(W[k])):.2f}" for k in W)], ["kept", *(f"{sum(w[0] for w in W[k]) / max(1, len(W[k])):.2f}" for k in W)],
    ["of those offered", *(pct(sum(w[0] for w in W[k]), sum(w[1] for w in W[k])) for k in W)], ["windows with none offered", *(pct(sum(w[1] == 0 for w in W[k]), len(W[k])) for k in W)],
    ["windows in which all offered were kept (more might have been)", *(pct(sum(w[1] > 0 and w[0] == w[1] for w in W[k]), len(W[k])) for k in W)],
    ["tokens written alone, without a line a window", alone["thinking"], alone["answer"]]])


def place(k, p):   # position p of the drafts: how often offered, kept, and kept where the one before it was
    there = [w for w in W[k] if w[1] >= p]; kept = sum(w[0] >= p for w in there)
    return (pct(len(there), len(W[k])), pct(kept, len(there)), pct(kept, sum(w[0] >= p - 1 for w in there))) if there else ("-",) * 3


bins = {k: defaultdict(lambda: [0, 0, 0.0]) for k in W}   # tenth of a chance: positions, kept, the chances' sum
for k in W:
    for a, d, ch, t in W[k]:
        for p, c in enumerate(ch or [], 1): b = bins[k][min(9, int(10 * c))]; b[0] += 1; b[1] += a >= p; b[2] += c


def tenth(k, b): return (bins[k][b][0], pct(bins[k][b][2], bins[k][b][0]), pct(bins[k][b][1], bins[k][b][0])) if b in bins[k] else ("-",) * 3


print("**By position:** how often a window offers that many or more, how many of those kept it, and how many where the one before was kept\n")
table_(["position", *(f"{k}: {x}" for k in W for x in ("offered", "kept", "after a kept one"))], [[p, *place("thinking", p), *place("answer", p)] for p in range(1, max((w[1] for k in W for w in W[k]), default=0) + 1)])
print("**The engine's chances against what came of them** (every offered position)\n")
table_(["chance", *(f"{k}: {x}" for k in W for x in ("positions", "said", "kept"))], [[f"{b / 10:.1f} to {b / 10 + .1:.1f}", *tenth("thinking", b), *tenth("answer", b)] for b in range(10) if b in bins["thinking"] or b in bins["answer"]])
