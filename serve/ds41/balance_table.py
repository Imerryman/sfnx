#!/usr/bin/env python3
"""balance_table.py LABEL OUT: what balance_play.py's four passes say of FNX_DS41_BALANCE, by the rules that were written down beforehand (docs: R06's slice). Exit 0: the load counts, whatever it says. 1: it is void."""
import json, re, sys
from pathlib import Path
label, out = sys.argv[1], Path(sys.argv[2]); passes = [json.loads(l) for l in open(out / f"{label}.passes.jsonl")] if (out / f"{label}.passes.jsonl").exists() else []
rows = [json.loads(l) for l in open(out / f"{label}.turns.jsonl")]; log = (out / f"{label}.engine.log").read_bytes() if (out / f"{label}.engine.log").exists() else b""
BEGIN, WENT = re.compile(r"sfnx: two windows begin:((?: \d+:\d+)+), new (-?\d+), halves (\d+)\+(\d+), shared out (\d+)\+(\d+)( as ever)?, (\d+) change sides; (on|off)"), re.compile(r"sfnx: two windows went on:((?: \d+@[\d.]+)+)")
def starts(p):
    n = dict(all=0, change=0, gap=[], gap2=[], over=0, first=[], later=[], three=[], cut=0); have = 0
    for l in log[p["log"][0]:p["log"][1]].decode(errors="replace").splitlines():
        if m := BEGIN.search(l):
            if m[9] != ("on" if p["on"] else "off"): n["wrong"] = n.get("wrong", 0) + 1
            a, b, c, d = (int(m[k]) for k in (3, 4, 5, 6)); n["all"] += 1; n["change"] += not m[7]; n["gap"].append(abs(a - b)); n["gap2"].append(abs(c - d)); n["over"] += max(0, a - 16) + max(0, b - 16) > 0; have = a + b
        elif m := WENT.search(l):
            w = [x.split("@") for x in m[1].split()]; t = [int(x) for x, _ in w]
            if len(t) >= 2: n["first"].append(abs(t[0] - t[1])); n["cut"] += max(0, have - t[0] - t[1])
            n["later"] += [abs(x - y) for x, y in zip(t[2::2], t[3::2])]
            if len(t) == 8: n["three"].append(float(w[6][1]) - float(w[0][1]))
    return n
mean = lambda v: sum(v) / len(v) if v else float("nan")
pct = lambda v, q: sorted(v)[min(len(v) - 1, int(q * len(v)))] if v else float("nan")
void = []
if [p["on"] for p in passes] != [False, True, True, False]: void.append(f"{len(passes)} passes, not off, on, on, off")
if any("error" in r for r in rows): void.append("a request failed")
A = {}
print("| Pass | turns an hour | seconds to each agent's last counted turn | first word, mean and 95th of 100 | starts with three or four writers | of them the rule changes | rows apart: today's halves, the rule's | first windows, later ones | rows cut | ms for three turns |\n|---|---|---|---|---|---|---|---|---|---|")
for p in passes:
    name = f"{p['k']} {'on' if p['on'] else 'off'}"; f = [r["first"] for r in rows if r["phase"] == name and "error" not in r]; s = starts(p); h = sum(3600 * p["counted"] / x for x in p["took"].values()); a = A.setdefault(p["on"], dict(h=[], took=[], first=[], all=0, change=0, three=[], first_gap=[]))
    a["h"].append(h); a["took"].append(p["took"]); a["first"] += f; a["all"] += s["all"]; a["change"] += s["change"]; a["three"] += s["three"]; a["first_gap"] += s["first"]
    if s.get("wrong"): void.append(f"pass {name}: {s['wrong']} starts the other way")
    print(f"| {name} | {h:.1f} | {', '.join(f'{n} {x:.1f}' for n, x in sorted(p['took'].items()))} | {mean(f):.3f}, {pct(f, .95):.3f} s | {s['all']} | {s['change']} | {mean(s['gap']):.2f}, {mean(s['gap2']):.2f} | {mean(s['first']):.2f}, {mean(s['later']):.2f} | {s['cut']} | {mean(s['three']):.1f} |")
if not void:
    off, on = A[False], A[True]
    for n, a in (("off", off), ("on", on)):
        if a["all"] < 300: void.append(f"{a['all']} starts {n}, not 300")
        if 3 * a["change"] < a["all"]: void.append(f"the rule changes {a['change']} of {a['all']} starts {n}, not a third")
    gain = mean(on["h"]) / mean(off["h"]) - 1; slow = {n: mean([t[n] for t in on["took"]]) / mean([t[n] for t in off["took"]]) - 1 for n in off["took"][0]}; f1, f2 = mean(on["first"]) / mean(off["first"]) - 1, pct(on["first"], .95) / pct(off["first"], .95) - 1
    print(f"\nTurns an hour: {100 * gain:+.2f}% (limit +1.5%); the two passes off {100 * (off['h'][1] / off['h'][0] - 1):+.2f}% apart, on {100 * (on['h'][1] / on['h'][0] - 1):+.2f}%\nEach agent's time: {', '.join(f'{n} {100 * x:+.1f}%' for n, x in sorted(slow.items()))} (limit +5%)\n"
          f"First words: mean {100 * f1:+.1f}% (limit +5%), 95th of 100 {100 * f2:+.1f}% (limit +10%)\nStarts: off {off['all']}, on {on['all']}; the rule changes {off['change']} and {on['change']}")
    if not void: print("**R06 " + ("PASSED on its slice: six agents next**" if gain >= .015 and max(slow.values()) <= .05 and f1 <= .05 and f2 <= .10 else "FAILED on its slice: it ends there**"))
if void: print("\n**VOID: " + "; ".join(void) + "**")
sys.exit(bool(void))
