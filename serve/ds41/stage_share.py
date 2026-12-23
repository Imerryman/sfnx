#!/usr/bin/env python3
"""How much of the time each stage of cards really computes, from the engine's own report (FNX_DS41_BUSY=1: the log's lines "sfnx busy FROM to TO s: stage 0 compute 64% ..."):

    stage_share.py ENGINE_LOG [NAME=FROM-TO ...]       the whole log, or stretches of it (seconds of the engine's clock, which is the box's time.monotonic())
    stage_share.py RUN_DIR...                          agent_bench.py's runs: a row a phase (LABEL.engine.log and LABEL.turns.jsonl)
    stage_share.py LAB_LOG...                          fnx_run's lines "lanes_decode busy NAME: stage 0 compute ...", a row each, as they stand

compute: a window's work is on the stage's cards. wait-cpu: its cards wait for experts the CPU computes. draft: the drafter's pass. wait-other-stage: the other stage has the window. idle: there is
none. The limit of it: a card that waits for the others inside a sum across the cards counts as computing, so the true share is lower. nvidia-smi's "utilization" is something else: it is 100% as
soon as any kernel ran. Standard library only."""
import json, re, sys
from pathlib import Path

LAB = re.compile(r"^lanes_decode busy (.+?): (stage 0 compute .*)", re.M)
LINE = re.compile(r"^sfnx busy ([\d.]+) to ([\d.]+) s: (.*)", re.M)
KINDS = ("compute", "wait-cpu", "draft", "wait-other-stage", "idle")


def report(text):   # one report's text -> ({stage: {kind: percent}}, CPU pool's percent)
    parts = text.split("; ")
    pool = next((int(x[1]) for p in parts if (x := re.match(r"cpu pool busy (\d+)%", p))), None)
    return {int(p[6]): {k: int(v) for k, v in re.findall(r"([a-z-]+) (\d+)%", p)} for p in parts if re.match(r"stage \d", p)}, pool


def stretches(log): return [(float(m[1]), float(m[2]), *report(m[3])) for m in LINE.finditer(Path(log).read_text(errors="replace"))]   # (from, to, stages, pool)


def share(found, begin=0.0, end=float("inf")):   # weighted by time; a stretch that lies partly inside counts by that part. {} where there is no report
    total, sums, pool = 0.0, {}, 0.0
    for a, b, stages, p in found:
        t = min(b, end) - max(a, begin)
        if t <= 0: continue
        total += t; pool += t * (p or 0)
        for s, kinds in stages.items():
            for k, v in kinds.items(): sums[s, k] = sums.get((s, k), 0.0) + t * v
    return dict({k: v / total for k, v in sums.items()}, pool=pool / total, secs=total) if total else {}


def words(x): return " | ".join(f"stage {s}: " + ", ".join(f"{k} {x.get((s, k), 0):.0f}%" for k in KINDS) for s in sorted({k[0] for k in x if isinstance(k, tuple)})) + f" | CPU pool {x['pool']:.0f}%" if x else "no report (FNX_DS41_BUSY=1)"


def phases(run):   # agent_bench.py's: from a phase's first request to its last piece
    for t in sorted(Path(run).glob("*.turns.jsonl")):
        label = t.name[:-len(".turns.jsonl")]
        log, spans = t.with_name(label + ".engine.log"), {}
        for r in map(json.loads, open(t)):
            if "error" not in r: a, b = spans.get(r["phase"], (float("inf"), 0.0)); spans[r["phase"]] = (min(a, r["sent"]), max(b, r["last"]))
        yield label, stretches(log) if log.exists() else [], spans


if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    if Path(sys.argv[1]).is_dir():
        for d in sys.argv[1:]:
            for label, found, spans in phases(d):
                print(f"{Path(d).name}/{label}")
                for p, (a, b) in spans.items(): print(f"  {p:9s} {b - a:5.0f} s  {words(share(found, a, b))}")
    elif labs := [(f, LAB.findall(Path(f).read_text(errors="replace"))) for f in sys.argv[1:] if Path(f).is_file() and LAB.search(Path(f).read_text(errors="replace"))]:
        for f, rows in labs:
            print(f)
            for name, text in rows: print(f"  {name:32s} {words(share([(0.0, 1.0, *report(text))]))}")
    else:
        found, parts = stretches(sys.argv[1]), [a.partition("=") for a in sys.argv[2:]] or [("all", "", "")]
        for name, _, span in parts:
            a, b = map(float, span.split("-")) if span else (0.0, float("inf")); x = share(found, a, b)
            print(f"{name:9s} {x.get('secs', 0):5.0f} s  {words(x)}")
