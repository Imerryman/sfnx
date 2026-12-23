"""Runs of the standard agent benchmark beside each other: python3 agent_table.py RUN_DIR[:LABEL]...   (a run's folder; LABEL where it has several)

A table a phase, a column a run: what agent_bench.py measured, then what the cards did meanwhile, from hold.sh's gpu.csv: the share of the time a card
of each stage ran a kernel (nvidia-smi's utilization) and its power; from the engine's log the time a stage's cards waited for the CPU's experts, as a
share of the time somebody's reply was being written, and the share of the phase that went into reading prompts and into recording graphs. Where the
engine counted its own time (FNX_DS41_BUSY=1), that too: what each stage and the CPU pool did from the phase's first request to its last piece."""
import calendar, json, re, statistics as st, sys, time
from pathlib import Path

from agent_bench import both, together, turn100


def runs():
    for a in sys.argv[1:]:
        d, _, label = a.partition(":")
        for f in sorted(Path(d).glob("*.phases.jsonl")):
            if label and f.name != f"{label}.phases.jsonl": continue
            yield Path(d), f.name.split(".")[0], again(Path(d), f.name.split(".")[0], {(p := json.loads(l))["phase"]: p for l in open(f)})


def again(d, label, phases):   # what several did together, reckoned anew from the turns (the client of 2026-12-22 23:19 counted those of whoever was left alone too)
    turns = [r for r in map(json.loads, open(d / f"{label}.turns.jsonl")) if "error" not in r and r["new"] < 4000]
    alone = {}
    for p, m in phases.items():
        rows = [r for r in turns if r["phase"] == p and (r["who"] == "a" or not p.startswith("returns"))]   # (returns: a's; the writers beside it have figures of their own)
        for k in ("first", "turn"):
            if rows: m[f"{k}_p95"] = sorted(r[k] for r in rows)[min(len(rows) - 1, int(0.95 * len(rows)))]
        if x := both(rows, sorted({r["who"] for r in rows})): m["turns_h"] = 3600 * sum(x[0] < r["last"] <= x[1] for r in rows) / (x[1] - x[0])
        if rows: m["hundred"] = 100 * sum(r["turn"] for r in rows) / sum(r["n"] for r in rows)
        if x := [r["first"] - r["prompt_ms"] / 1e3 for r in rows if r.get("prompt_ms") is not None]: m["late"] = st.median(x)
        who = sorted({r["who"] for r in rows})
        if p.startswith("one") and rows: alone[p[-1]] = together(rows, who)[p[-1]], turn100(rows)
        if p.startswith("one") and rows: m["split"] = tuple(st.mean(v) for v in zip(*((r["first"] - (r.get("prompt_ms") or 0) / 1e3, (r.get("prompt_ms") or 0) / 1e3, r["last"] - r["sent"] - r["first"], 0.0) for r in rows)))
        if p in ("two", "beside", "three", "four", "five", "six") and (x := both(rows, who)):
            inside = [r for r in rows if min(x[1], r["last"]) - max(x[0], r["sent"]) > (r["last"] - r["sent"]) / 2]
            each, t100 = together(rows, who), {w: turn100([r for r in inside if r["who"] == w]) if any(r["who"] == w for r in inside) else None for w in who}
            med = lambda k, rows=inside: st.median(v) if (v := [r[k] for r in rows if r.get(k) is not None]) else None
            m.update(together=sum(each.values()), turn100=turn100(inside), first=med("first"), speed=med("speed"), turn=med("turn"), n=med("n"), seen=med("seen"),
                     both_s=x[1] - x[0], turns_both=len(inside), each={w: round(v, 1) for w, v in each.items()})
            begin = lambda r: r["sent"] + r["first"]   # of a reply's writing; how much of that another's read lies over
            over = sum(min(r["last"] - begin(r), sum(max(0.0, min(r["last"], begin(o)) - max(begin(r), o["sent"])) for o in rows if o["who"] != r["who"])) for r in inside)
            m["beside_read"] = 100 * over / max(1e-9, sum(r["last"] - begin(r) for r in inside))
            of = lambda f: sum(map(f, inside)) / len(inside)
            m["split"] = of(lambda r: r["first"] - (r.get("prompt_ms") or 0) / 1e3), of(lambda r: (r.get("prompt_ms") or 0) / 1e3), of(lambda r: r["last"] - begin(r)) - over / len(inside), over / len(inside)
            if all(w in alone and t100[w] for w in who): m.update(work=sum(each[w] / alone[w][0] for w in who), work100=sum(alone[w][1] / t100[w] for w in who))
    return phases


def writing(d, label, phase):   # seconds in which at least one reply was on its way, from its first piece to its last
    spans = sorted((r["sent"] + r["first"], r["last"]) for r in map(json.loads, open(d / f"{label}.turns.jsonl")) if r["phase"] == phase and "error" not in r)
    total, end = 0.0, 0.0
    for a, b in spans:
        total += max(0.0, b - max(a, end))
        end = max(end, b)
    return total


def busy(d, label, phase):   # the engine's lines "sfnx busy FROM to TO s: stage 0 compute 48% wait-cpu 21% ...; ...; cpu pool busy 63% of 5100 ms", its clock the client's
    rows = [r for r in map(json.loads, open(d / f"{label}.turns.jsonl")) if r["phase"] == phase and "error" not in r]
    log, sums, whole = d / f"{label}.engine.log", {}, 0.0
    if not rows or not log.exists(): return {}
    begin, end = min(r["sent"] for r in rows), max(r["last"] for r in rows)
    for m in re.finditer(r"^sfnx busy ([\d.]+) to ([\d.]+) s: (.*)", log.read_text(errors="replace"), re.M):
        t = min(end, float(m[2])) - max(begin, float(m[1]))
        if t <= 0: continue
        whole += t
        for part in m[3].split("; "):
            who = "CPU pool" if part.startswith("cpu pool") else part[:7]
            for what, pct in re.findall(r"([a-z-]+) (\d+)%", part): sums[f"{who}: {what}"] = sums.get(f"{who}: {what}", 0) + t * int(pct)
    return {k: v / whole for k, v in sums.items()}


def cards(d, phase):   # -> per stage: utilization, watts
    log = (d / "hold.log").read_text().splitlines()
    began = next(l for l in log if " run " in l)[:8]
    day = f"2026-{d.name[:2]}-{d.name[2:4]}"
    t0 = calendar.timegm(time.strptime(f"{day} {began}", "%Y-%m-%d %H:%M:%S"))
    env = dict(l.split("=", 1) for f in d.glob("*.env") if f.name != "env.sh" for l in open(f) if "=" in l)
    stages = [tuple(map(int, x.split(":")[0].split("-"))) for x in env.get("FNX_STAGES", "0-3:0-27,4-5:27-40").strip().split(",")]
    ids, rows = [], []
    for l in open(d / "gpu.csv"):
        x = l.strip().split(",")
        if x[0] == "t": continue
        if x[1] not in ids: ids.append(x[1])
        if phase["at"] <= t0 + int(x[0]) <= phase["at"] + phase["secs"]: rows.append((ids.index(x[1]), float(x[3]), float(x[4])))
    out = []
    for lo, hi in stages:
        mine = [r for r in rows if lo <= r[0] <= hi]
        out.append((st.mean(r[2] for r in mine), st.mean(r[1] for r in mine)) if mine else None)
    return out


num = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"
all_ = list(runs())
if not all_: sys.exit(__doc__)
order = [p for p in ("open-a", "one-a", "open-b", "one-b", "two", "beside", "one-c", "three", "fan3", "fan5", "returns1", "returns2", "open-d", "four", "open-e", "five", "open-f", "six") if any(p in r[2] for r in all_)]
for p in order:
    cols = [(d, l, r[p]) for d, l, r in all_ if p in r]
    lines = {"": [f"{d.name[12:]}/{l}"[:26] for d, l, _ in cols]}
    get = lambda k, d=2: [num(m.get(k), d) for _, _, m in cols]
    if any(m.get("long") for *_, m in cols): lines["read, tokens a second"] = [", ".join(num(x["rate"], 0) for x in m["long"]) or "-" for *_, m in cols]
    if any(m.get("first") for *_, m in cols):
        lines |= {"new tokens": get("new", 0), "first word, s": get("first"), "  9 in 10 within": get("first_p90"), "  19 in 20 within": get("first_p95"), "  of it not the read": get("late"), "first text or call, s": get("seen"), "written": get("n", 0), "tok/s a stream": get("speed", 1),
                  "turn, s": get("turn"), "  19 in 20 turns within": get("turn_p95"), "  100 tokens, all turns": get("hundred"), "  turns an hour": get("turns_h", 0), "  mean: waits+reads+writes": ["+".join(f"{v:.2f}" for v in m["split"][:3]) if m.get("split") else "-" for *_, m in cols], "  +beside another's read": [num(m["split"][3]) if m.get("split") else "-" for *_, m in cols], "turn of 100 tokens, s": get("turn100"), "all, tok/s with reads": get("together", 1)}
    if any("both_s" in m for *_, m in cols): lines |= {"  while all wrote, s": get("both_s", 0), "  turns in it": get("turns_both", 0), "  of it another's read, %": get("beside_read", 0), "  each, tok/s": [", ".join(f"{w} {v}" for w, v in m.get("each", {}).items()) for *_, m in cols]}
    if any("work" in m for *_, m in cols): lines |= {"work, by tokens": get("work"), "work, by turns": get("work100")}
    if any("w_speed" in m for *_, m in cols): lines |= {"writers, tok/s each": get("w_speed", 1), "  their longest gap, s": get("w_pause"), "  gaps over half a second": get("w_pauses", 0), "  tokens they wrote": get("w_tokens", 0)}
    if any("fan_s" in m for *_, m in cols): lines |= {"sub-agents done, s": get("fan_s", 1), "  all, tok/s with reads": get("fan_rate", 1), "then the first word, s": get("back_first")}
    lines["longest pause, s"], lines["drafts kept"], lines["calls right"] = get("pause"), get("kept"), [f"{m['calls_right']}/{m['calls']}" for *_, m in cols]
    lines["errors"] = get("errors", 0)
    seen = [cards(d, m) for d, _, m in cols]
    for s in range(max(map(len, seen))):
        lines[f"stage {s}: busy %, W a card"] = [f"{b[s][0]:.0f}, {b[s][1]:.0f}" if len(b) > s and b[s] else "-" for b in seen]
        lines[f"stage {s}: waits for the CPU"] = [f"{t['wait_ms'][s] / 10 / w:.0f}%" if (t := m.get("tier")) and len(t["wait_ms"]) > s and (w := writing(d, l, p)) else "-" for d, l, m in cols]
    for what, k in (("reading prompts", "bulk_ms"), ("recording graphs", "capture_ms")):
        lines[f"{what}, of the time"] = [f"{t[k] / 10 / m['secs']:.0f}%" if (t := m.get("tier")) else "-" for *_, m in cols]
    own = [busy(d, l, p) for d, l, _ in cols]
    for k in dict.fromkeys(k for b in own for k in b): lines[k + ", counted"] = [f"{b[k]:.0f}%" if k in b else "-" for b in own]
    print(f"\n{p}")
    for k, v in lines.items(): print(f"  {k:<26}" + "".join(f"{x:>27}" for x in v))
