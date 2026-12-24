#!/usr/bin/env python3
"""vary_reads.py LAB_LOG [--read SETTING] [--write SETTING]: what vary_reads.sh's runs say. The runs of reading (SETTING=0, 1, 1, 0 on one load; SETTING may be several, A,B: none, A, B, B, A, none): the long read's seconds and every short read's ms, off and on, how far two runs of one
kind lie apart, and the difference. The four of writing (the first of the settings that change together): a window's ms off and on, text by text, and whether every stream wrote the same tokens in all four (exit 3 if not)."""
import re, statistics as st, sys
log, ask = open(sys.argv[1], errors="replace").read(), dict(zip(sys.argv[2::2], sys.argv[3::2])); name, first = ask.get("--read"), ask.get("--write")
means = dict(x.split("=", 1) for x in ask.get("--on", "").split(",") if "=" in x)   # the value that means on, a setting
is_on = lambda n, v: int(v == means[n] if n in means else v not in ("", "0"))


def reading(arms):   # arms: "A", "B", "B+C"
    names = list(dict.fromkeys(n for a in arms for n in a.split("+"))); now, runs = {n: 0 for n in names}, []
    for l in log.splitlines():
        if (m := re.match(r"lanes_decode set (\w+)=(\S*)", l)) and m[1] in now: now[m[1]] = is_on(m[1], m[2])
        elif m := re.match(r"turns \S+: (\d+) tokens read in ([\d.]+) s", l): runs.append(dict(on={n for n in names if now[n]}, tokens=int(m[1]), long=float(m[2]), short={}))
        elif runs and (m := re.match(r"turns (\d+): (\d+) rows at \d+, ms:((?: [\d.]+)+)", l)): runs[-1]["short"][int(m[2])] = [float(x) for x in m[3].split()]
    sets = [set(a.split("+")) for a in arms]
    if len(runs) == 2 * len(sets) + 3 and not runs[0]["on"]: runs.pop(0)   # the one ahead, behind the load
    if [r["on"] for r in runs] != [set(), *sets, *reversed(sets), set()] or not all(r["short"] for r in runs): sys.exit(f"not the runs asked for: {[(sorted(r['on']), len(r['short'])) for r in runs]}")
    at = lambda x: [r for r in runs if r["on"] == x]; secs = lambda q: ", ".join("%.2f" % r["long"] for r in q); apart = lambda q: 100 * abs(q[0]["long"] - q[1]["long"]) / st.mean(r["long"] for r in q)
    for arm, base in [(a, None) for a in arms] + [(a, b) for a in arms for b in arms if set(b.split("+")) < set(a.split("+"))]:
        off, on = at(set(base.split("+")) if base else set()), at(set(arm.split("+"))); a, b = (st.mean(r["long"] for r in x) for x in (off, on))
        print(f"{arm} against {base or 'none'}: {runs[0]['tokens']} tokens in chunks of 4,096: {secs(off)} s, with it {secs(on)} s: {100 * (b / a - 1):+.2f}% (two of one kind apart {apart(off):.2f}%, {apart(on):.2f}%)")
        print("| Rows | Without, ms | With, ms | |\n|---|---|---|---|"); S, some = [0.0, 0.0], []
        for rows in sorted(runs[0]["short"]):
            v = [st.mean(x for r in q for x in r["short"][rows]) for q in (off, on)]; S = [s + x for s, x in zip(S, v)]; some += [v[1] / v[0] - 1] if rows in (96, 190, 512) else []
            print(f"| {rows} | {v[0]:.0f} | {v[1]:.0f} | {100 * (v[1] / v[0] - 1):+.1f}% |")
        print(f"| all | {S[0]:.0f} | {S[1]:.0f} | {100 * (S[1] / S[0] - 1):+.2f}% |" + (f"\n96, 190 and 512 rows on the mean: {100 * st.mean(some):+.2f}%" if some else ""))


def writing():
    arm, groups, k, got, last = None, 1, -1, {}, None
    for l in log.splitlines():
        if m := re.match(rf"lanes_decode set {first}=(\S*)", l): arm, k = is_on(first, m[1]), k + 1
        elif m := re.match(r"lanes_decode set FNX_PIPE_GROUPS=(\d)", l): groups = int(m[1])
        elif arm is None: continue
        elif m := re.match(r"lanes_decode (\S+) \((\d+) lanes[^)]*\): .*overall (\d+) tokens(?: in ([\d.]+) ms)?, ([\d.]+) tok/s, (\d+) windows", l):
            last = (" + ".join(re.sub(r"^h_|\.bin$", "", x.split("/")[-1]) for x in m[1].split(",")), int(m[2]), groups); ms = float(m[4]) if m[4] else 1e3 * int(m[3]) / float(m[5])
            got.setdefault(last, {})[k] = dict(on=arm, ms=ms / int(m[6]), windows=int(m[6]), ids={})
        elif last and (m := re.match(r"lanes_decode ids lane=(\d+):(.*)", l)): got[last][k]["ids"][int(m[1])] = m[2].split()
    if not got: print("no run of writing"); return 3
    print("| Text | Streams, groups | Windows | A window off, ms | On, ms | On less off | The same tokens in all four |\n|---|---|---|---|---|---|---|"); bad = 0
    for (text, lanes, g), R in got.items():
        v = [[r["ms"] for r in R.values() if r["on"] == o] for o in (0, 1)]; ids = [r["ids"] for r in R.values()]; same = all(i and i == ids[0] for i in ids) and len(ids) == 4; bad += not same
        told = "yes" if same else "NO: " + "; ".join(f"run {n + 1}, stream {s}: other from token {next((k for k, (x, y) in enumerate(zip(a, ids[0].get(s, []))) if x != y), 'the end')}" for n, i in enumerate(ids) for s, a in i.items() if a != ids[0].get(s))[:200]
        print(f"| {text} | {lanes}, {g} | {next(iter(R.values()))['windows']} | {', '.join(f'{x:.2f}' for x in v[0])} | {', '.join(f'{x:.2f}' for x in v[1])} | {st.mean(v[1]) - st.mean(v[0]):+.2f} ms ({100 * (st.mean(v[1]) / st.mean(v[0]) - 1):+.1f}%) | {told} |" if all(v) else f"| {text} | {lanes}, {g} | an arm is missing |")
    return 3 if bad else 0


if name: reading(name.split(","))
sys.exit(writing() if first else 0)
