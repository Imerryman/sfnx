#!/usr/bin/env python3
"""arm_times.py LOG SWITCH[,SWITCH...] [cut=5]: what each arm of a lab takes from window to window (FNX_BDECODE_TIMES=2, two groups of streams), against the arm in which all of those switches are off. And whether they wrote
the same tokens (FNX_BDECODE_IDS=1): where experts stay (FNX_DS41_ADAPT=0 in the log) every arm has to, or it ends with 1.

An arm is what the switches are set to; runs are compared where everything else that was set is the same. Where two runs have the same windows, row for row, they are compared window by window: the mean difference without the
largest and the smallest tenth, and its standard error. Otherwise by what a window of so many rows takes with the switches off (a line through all of those runs' windows). The runs with the switches off stand beside each other the
same way: a gain that is no larger than they are apart is none. A cycle is two windows, one of each group.

counts: the lab has FNX_DS41_CARD_DRAFT among its switches. LOG's .err has a line behind every run with it on: what the cards counted otherwise than the host. One stream in a thousand at the most, or it ends with 1; where that
is made on purpose (FNX_DS41_CARD_DRAFT_WRONG) it has to be there. And where experts stay and the words are given beforehand, a run with it has as many windows and kept drafts as one without."""
import re, statistics as st, sys

log, names = sys.argv[1], sys.argv[2].split(",")
cut = next((int(a[4:]) for a in sys.argv[3:] if a.startswith("cut=")), 5)   # the first windows of a run
now, runs, sums = {}, [], None
for line in open(log, errors="replace"):
    if m := re.match(r"lanes_decode set (\w+)=(.*)", line): now[m[1]] = m[2].strip()
    elif m := re.match(r"lanes_decode \S+ \(.*overall .*?(\d+) windows.*drafts (\d+) of (\d+)", line): sums = tuple(map(int, m.groups()))
    elif m := re.match(r"lanes_decode times (\S+):(.*)", line):
        w = [(int(a), float(b.rstrip("c")), b.endswith("c")) for a, b in (x.split(":") for x in m[2].split())]
        arm = tuple(n for n in names if now.get(n) not in (None, "", "0"))
        other = tuple(sorted((k, v) for k, v in now.items() if k not in names and v))
        runs.append(dict(arm=arm, key=(m[1], other), w=w, at=len(runs), ids={}, still=now.get("FNX_DS41_ADAPT") == "0", given=now.get("FNX_BDECODE_GIVEN") == "1", sums=sums))
    elif runs and (m := re.match(r"lanes_decode ids lane=(\d+):(.*)", line)): runs[-1]["ids"][int(m[1])] = m[2].split()


def trimmed(d):
    d = sorted(d)
    k = len(d) // 10
    m = d[k:len(d) - k] or d
    return st.mean(m), st.stdev(m) / len(m) ** .5 if len(m) > 1 else float("nan")


def paired(a, b):   # b - a, window by window; None: other windows
    if [x[0] for x in a["w"]] != [x[0] for x in b["w"]]: return None
    return trimmed([y[1] - x[1] for x, y in list(zip(a["w"], b["w"]))[cut:] if not (x[2] or y[2])])


def line_of(offs):   # ms = c + d * rows
    x, y = zip(*[(w[0], w[1]) for r in offs for w in r["w"][cut:] if not w[2]])
    mx, my = st.mean(x), st.mean(y)
    d = sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sum((a - mx) ** 2 for a in x) or 1)
    return my - d * mx, d


short = lambda arm: " + ".join(n.removeprefix("FNX_DS41_") for n in arm) or "off"
bad = 0
for key in dict.fromkeys(r["key"] for r in runs):
    of = [r for r in runs if r["key"] == key]
    offs, ons = [r for r in of if not r["arm"]], [r for r in of if r["arm"]]
    if not offs or not ons: continue
    print(f"{key[0].count(',') + 1} streams, {' '.join(f'{k}={v}' for k, v in key[1])}: {sum(len(r['w']) for r in of)} windows")
    print("  " + "; ".join(f"{short(r['arm'])} {len(r['w'])} windows of {st.mean(w[0] for w in r['w']):.2f} rows, {st.mean(w[1] for w in r['w'][cut:]):.3f} ms" for r in of))
    first = offs[0]["ids"]
    differ = [f"{short(r['arm'])} lane {l} from token {next((i for i, (x, y) in enumerate(zip(first.get(l, []), ids)) if x != y), min(len(first.get(l, [])), len(ids)))}" for r in of for l, ids in sorted(r["ids"].items()) if ids != first.get(l)]
    print(f"  tokens: {sum(map(len, first.values()))} a run, " + ("NONE TO COMPARE" if not first else "the same in every arm" if not differ else "OTHER ONES: " + "; ".join(differ[:8])) + ("" if of[0]["still"] else " (experts move)"))
    bad += of[0]["still"] and (bool(differ) or not first)
    c, d = line_of(offs)
    rest = lambda r: trimmed([w[1] - c - d * w[0] for w in r["w"][cut:] if not w[2]])

    def against(r):   # its mean distance from the runs with the switches off beside it: the last one before it and the first one after it
        near = [x for x in ([o for o in offs if o["at"] < r["at"]][-1:] + [o for o in offs if o["at"] > r["at"]][:1])]
        d = [paired(o, r) for o in near]
        if all(d): return st.mean(x[0] for x in d), max(x[1] for x in d), "window by window"
        a, b = rest(r), [rest(o) for o in near]
        return a[0] - st.mean(x[0] for x in b), (a[1] ** 2 + max(x[1] for x in b) ** 2) ** .5, "by rows"

    apart = []
    for a, b in zip(offs, offs[1:]):
        p = paired(a, b)
        apart.append(p[0] if p else rest(b)[0] - rest(a)[0])
    if apart: print("  off against the off before it, ms a window: " + ", ".join(f"{x:+.3f}" for x in apart) + f"; the largest {max(map(abs, apart)):.3f}")
    for arm in dict.fromkeys(r["arm"] for r in ons):
        g = [against(r) for r in ons if r["arm"] == arm]
        m = st.mean(x[0] for x in g)
        print(f"  {short(arm)}: {m:+.3f} ms a window, {2 * m:+.3f} a cycle ({', '.join(f'{x[0]:+.3f} +- {x[1]:.3f} {x[2]}' for x in g)})" + ("" if not apart or abs(m) > max(map(abs, apart)) else "; no more than the off runs are apart"))
if "counts" in sys.argv[3:]:
    said = [dict((k, int(v)) for k, v in re.findall(r"(\w+)=(\d+)", line)) for line in open(re.sub(r"log$", "err", log), errors="replace") if "ds41_card_draft_v1" in line]
    ons = [r for r in runs if "FNX_DS41_CARD_DRAFT" in r["arm"]]
    if not said or len(said) != len(ons): bad += 1; print(f"the cards' own counts: {len(said)} lines for {len(ons)} runs")
    for wrong in (False, True):
        of = [s for s, r in zip(said, ons) if ("FNX_DS41_CARD_DRAFT_WRONG" in r["arm"]) == wrong]
        n = {k: sum(s[k] for s in of) for k in ("windows", "lanes", "taken", "otherwise", "ended")}
        ok = all(s["otherwise"] > 0 for s in of) if wrong else n["otherwise"] * 1000 < n["lanes"]
        bad += not ok or not of
        print(f"the cards' own counts{', wrong on purpose' if wrong else ''}: {len(of)} runs, {n['windows']} windows, {n['lanes']} streams' drafts: {n['taken']} taken, {n['otherwise']} counted otherwise than by the host and "
              f"drafted again, {n['ended']} of streams that had ended" + ("" if ok and of else ": NOT AS IT SHOULD BE"))
    for key in dict.fromkeys(r["key"] for r in runs if r["still"] and r["given"]):
        sums = {r["sums"] for r in runs if r["key"] == key}
        bad += len(sums) != 1
        print(f"{key[0].count(',') + 1} streams with words given beforehand: windows, drafts kept, drafts offered " + (f"{sums.pop()} in every arm" if len(sums) == 1 else f"OTHER ONES IN OTHER ARMS: {sorted(sums)}"))
if not any(not r["arm"] for r in runs) or not any(r["arm"] for r in runs): bad = 1; print("no arm to compare")
sys.exit(1 if bad else 0)
