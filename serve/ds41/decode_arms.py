#!/usr/bin/env python3
"""decode_arms.py LAB_LOG ARM ARM...: decode_arms.sh's arms against the first one, text by text: ms a window (the differences window by window, each arm's two runs averaged, a tenth trimmed at either end, 95% of windows drawn anew), the
time a window that the stages wait for the CPU, and a row, tokens a second, and whether every stream wrote the same tokens. An arm whose rows differ is held against the first at equal rows a window."""
import random, re, statistics as st, sys
log, names = open(sys.argv[1], errors="replace").read(), sys.argv[2:]
trim = lambda v: st.mean(sorted(v)[int(.1 * len(v)):len(v) - int(.1 * len(v))]); rnd = random.Random(3)
order = [None, *range(len(names)), *reversed(range(len(names)))]   # the passes: one that doesn't count, forwards, backwards
groups, R, last, first, k = 1, {}, None, None, -1   # R[text][arm] = [run]; run: rows, ms, wait, toks, ids
for l in log.splitlines():
    if m := re.match(r"lanes_decode set FNX_PIPE_GROUPS=(\d)", l): groups = int(m[1])
    elif m := re.match(r"lanes_decode (\S+) \((\d+) lanes[^)]*\): .*overall (\d+) tokens(?: in ([\d.]+) ms)?, ([\d.]+) tok/s, (\d+) windows", l):
        text = re.sub(r"(?:[^,>]*/)?h_([^,>/]*)\.bin", r"\1", m[1]).replace(",", " + ").replace(">", ", joined by ") + f", {groups} group" + "s" * (groups > 1)
        first = first or text; k += text == first   # (a new pass)
        if k >= len(order): sys.exit("more passes than asked for")
        last = dict(toks=float(m[5]), windows=int(m[6]), rows=[], ms=[], wait=[0.0, 0.0], ids={}); R.setdefault(text, {}).setdefault(order[k], []).append(last)
    elif last is None: continue
    elif l.startswith("lanes_decode times "):
        for a, b in re.findall(r" (\d+):([\d.]+)", l): last["rows"].append(int(a)); last["ms"].append(float(b))
    elif m := re.match(r"lanes_decode busy .*?stage 0 compute \d+% wait-cpu (\d+)%.*?stage 1 compute \d+% wait-cpu (\d+)%.*?of (\d+) ms; windows (\d+)", l): last["wait"] = [float(m[k]) / 100 * float(m[3]) / max(1, int(m[4])) for k in (1, 2)]
    elif m := re.match(r"lanes_decode ids lane=(\d+):(.*)", l): last["ids"][int(m[1])] = m[2].split()
if not R or any(len(v.get(k, [])) != 2 for v in R.values() for k in range(len(names))): sys.exit(f"not the runs asked for: {({t: {k: len(x) for k, x in v.items()} for t, v in R.items()})}")
other, total = 0, {k: [] for k in range(1, len(names))}
print("| Text | Arm | ms a window (its two runs) | Against the first | Waits for the CPU, ms a window, stages 1 + 2 | a row | Tokens a second | Tokens |\n|---|---|---|---|---|---|---|---|")
for text, v in R.items():
    base = v[0]; per_row = {}
    for r in base:
        for a, b in zip(r["rows"], r["ms"]): per_row.setdefault(a, []).append(b)
    for k, name in enumerate(names):
        x = v[k]; same = all(r["ids"] == base[0]["ids"] and r["ids"] for r in x); rows = all(r["rows"] == base[0]["rows"] for r in x + base); n = min(len(r["ms"]) for r in x + base)
        if rows: d = [st.mean(r["ms"][i] for r in x) - st.mean(r["ms"][i] for r in base) for i in range(n)]
        else: d = [b - trim(per_row[a]) for r in x for a, b in zip(r["rows"], r["ms"]) if len(per_row.get(a, [])) >= 4] or [0.0]
        b = sorted(trim(rnd.choices(d, k=len(d))) for _ in range(1000)); wait = [st.mean(r["wait"][s] for r in x) for s in (0, 1)]; row = sum(wait) / st.mean(st.mean(r["rows"]) for r in x); other += k > 0 and not same
        if k: total[k].append((trim(d), sum(wait), sum(st.mean(r["wait"][s] for r in base) for s in (0, 1)), row, sum(st.mean(r["wait"][s] for r in base) for s in (0, 1)) / st.mean(st.mean(r["rows"]) for r in base), st.mean(r["toks"] for r in x) / st.mean(r["toks"] for r in base) - 1))
        print(f"| {text} | {name} | {', '.join('%.2f' % st.mean(r['ms']) for r in x)} | " + ("-" if not k else f"{trim(d):+.2f} ({b[25]:+.2f} to {b[-26]:+.2f})" + ("" if rows else ", at equal rows")) + f" | {wait[0]:.2f} + {wait[1]:.2f} | {row:.3f} | {st.mean(r['toks'] for r in x):.1f} | {'the same' if same else 'OTHERS'} |")
for k, t in total.items(): print(f"{names[k]} against {names[0]}, mean of {len(t)} texts: {st.mean(x[0] for x in t):+.2f} ms a window; waits a window {100 * (sum(x[1] for x in t) / max(1e-9, sum(x[2] for x in t)) - 1):+.0f}%, a row {100 * (sum(x[3] for x in t) / max(1e-9, sum(x[4] for x in t)) - 1):+.0f}%; tokens a second {100 * st.mean(x[5] for x in t):+.1f}%")
if other: print(f"{other} arms wrote other tokens than the first")
