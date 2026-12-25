#!/usr/bin/env python3
"""arm_times.py LOG SWITCH[,SWITCH...] [cut=5]: what each arm of a lab takes from window to window (FNX_BDECODE_TIMES=2, two groups of streams), against the arm in which all of those switches are off. And whether they wrote
the same tokens (FNX_BDECODE_IDS=1): where experts stay (FNX_DS41_ADAPT=0 in the log) every arm has to, or it ends with 1.

An arm is what the switches are set to; runs are compared where everything else that was set is the same. Where two runs have the same windows, row for row, they are compared window by window: the mean difference without the
largest and the smallest tenth, and its standard error. Otherwise by what a window of so many rows takes with the switches off (a line through all of those runs' windows). The runs with the switches off stand beside each other the
same way: a gain that is no larger than they are apart is none. A cycle is two windows, one of each group.

counts: the lab has FNX_DS41_CARD_DRAFT among its switches. LOG's .err has a line behind every run with it on: what the cards counted otherwise than the host. One stream in a thousand at the most, or it ends with 1; where that
is made on purpose (FNX_DS41_CARD_DRAFT_WRONG=N) it has to be there. And where experts stay, every arm has the same windows, row for row, and as many drafts offered and kept as the first run without the switch: a count that was
wrong and was seen leaves no trace (but beside a prompt that is read, where the clock says which windows there are). With =-N what the wrong drafts wrote is left in the rings: at least one of those runs has to have other windows, or this comparison would see nothing.

pool: and from LOG's .err how long the cards waited for the CPU pool in each arm, and how much that has read ahead, a window."""
import re, statistics as st, sys

log, names = sys.argv[1], sys.argv[2].split(",")
cut = next((int(a[4:]) for a in sys.argv[3:] if a.startswith("cut=")), 5)   # the first windows of a run
now, runs, sums = {}, [], None
for line in open(log, errors="replace"):
    if m := re.match(r"lanes_decode set (\w+)=(.*)", line): now[m[1]] = m[2].strip()
    elif m := re.match(r"lanes_decode \S+ \(.*overall .*?(\d+) windows.*drafts (\d+) of (\d+)", line): sums = tuple(map(int, m.groups()))
    elif m := re.match(r"lanes_decode times (\S+):(.*)", line):
        w = [(int(a), float(b.rstrip("c")), b.endswith("c")) for a, b in (x.split(":") for x in m[2].split())]
        arm = tuple(n if now[n] == "1" else f"{n}={now[n]}" for n in names if now.get(n) not in (None, "", "0"))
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


spoilt = lambda r: any(re.fullmatch(r"FNX_DS41_CARD_DRAFT_WRONG=-\d+", a) for a in r["arm"])   # (such a run may write something else: it draws by its windows)
short = lambda arm: " + ".join(n.removeprefix("FNX_DS41_") for n in arm) or "off"
bad = 0
if "pool" in sys.argv[3:]:   # a report behind every run: the cards' waits since its Engine began, and all that the pool has read ahead since the load
    waits, read = [], []
    for line in open(re.sub(r"log$", "err", log), errors="replace"):
        if line.startswith("ds41 cpu tier"): waits.append(sum(map(float, re.findall(r"cpu_exposed_ms=([\d.]+)", line))))
        elif m := re.search(r"ds41_warm_v1 .*read_mib=(\d+)", line): read.append(int(m[1]))
    if len(waits) != len(runs) or len(read) != len(runs): bad += 1; print(f"the pool's reports: {len(waits)} and {len(read)} for {len(runs)} runs")
    else:
        for i, r in enumerate(runs): r["wait"], r["ahead"] = waits[i] / len(r["w"]), (read[i] - (read[i - 1] if i else 0)) / len(r["w"])
for key in dict.fromkeys(r["key"] for r in runs):
    of = [r for r in runs if r["key"] == key]
    offs, ons = [r for r in of if not r["arm"]], [r for r in of if r["arm"]]
    if not offs or not ons: continue
    print(f"{key[0].count(',') + 1} streams, {' '.join(f'{k}={v}' for k, v in key[1])}: {sum(len(r['w']) for r in of)} windows")
    print("  " + "; ".join(f"{short(r['arm'])} {len(r['w'])} windows of {st.mean(w[0] for w in r['w']):.2f} rows, {st.mean(w[1] for w in r['w'][cut:]):.3f} ms" for r in of))
    first = offs[0]["ids"]
    differ = [f"{short(r['arm'])} lane {l} from token {next((i for i, (x, y) in enumerate(zip(first.get(l, []), ids)) if x != y), min(len(first.get(l, [])), len(ids)))}" for r in of if not spoilt(r) for l, ids in sorted(r["ids"].items()) if ids != first.get(l)]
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
        if "wait" in offs[0]:
            w0, w1, a0, a1 = (st.mean(r[k] for r in x) for k, x in (("wait", offs), ("wait", [r for r in ons if r["arm"] == arm]), ("ahead", offs[1:] or offs), ("ahead", [r for r in ons if r["arm"] == arm])))
            print(f"  {short(arm)}: the cards wait {w1:.3f} ms a window for the CPU, off {w0:.3f} ({100 * (w1 / w0 - 1) if w0 else 0:+.1f}%); read ahead {a1:.0f} MiB a window, off {a0:.0f} ({100 * (a1 / a0 - 1) if a0 else 0:+.1f}%)")
        print(f"  {short(arm)}: {m:+.3f} ms a window, {2 * m:+.3f} a cycle ({', '.join(f'{x[0]:+.3f} +- {x[1]:.3f} {x[2]}' for x in g)})" + ("" if not apart or abs(m) > max(map(abs, apart)) else "; no more than the off runs are apart"))
if "counts" in sys.argv[3:]:
    said = [dict((k, int(v)) for k, v in re.findall(r"(\w+)=(\d+)", line)) for line in open(re.sub(r"log$", "err", log), errors="replace") if "ds41_card_draft_v1" in line]
    has = lambda r, name: any(a.split("=")[0] == name for a in r["arm"])
    ons = [r for r in runs if has(r, "FNX_DS41_CARD_DRAFT")]
    if not said or len(said) != len(ons): bad += 1; print(f"the cards' own counts: {len(said)} lines for {len(ons)} runs")
    for wrong in (False, True):
        of = [s for s, r in zip(said, ons) if has(r, "FNX_DS41_CARD_DRAFT_WRONG") == wrong and not spoilt(r)]
        n = {k: sum(s[k] for s in of) for k in ("windows", "lanes", "taken", "otherwise", "ended")}
        ok = all(s["otherwise"] > 0 for s in of) if wrong else n["otherwise"] * 1000 < n["lanes"]
        bad += not ok or not of
        print(f"the cards' own counts{', wrong on purpose' if wrong else ''}: {len(of)} runs, {n['windows']} windows, {n['lanes']} streams' drafts: {n['taken']} taken, {n['otherwise']} counted otherwise than by the host and "
              f"drafted again, {n['ended']} of streams that had ended" + ("" if ok and of else ": NOT AS IT SHOULD BE"))
    seen = lone = 0
    for key in dict.fromkeys(r["key"] for r in runs if r["still"]):
        of = [r for r in runs if r["key"] == key]
        base = next((r for r in of if not r["arm"]), None)
        if not base or not any(r["arm"] for r in of): continue
        shape = lambda r: ([w[0] for w in r["w"]], r["sums"])
        other = [r for r in of if shape(r) != shape(base)]
        lone += sum(map(spoilt, of)); seen += sum(map(spoilt, other)); other = [r for r in other if not spoilt(r)]
        bad += bool(other) and ">" not in key[0]   # (beside a read the clock says which windows there are)
        print(f"{key[0].count(',') + 1} streams{', words given beforehand' if base['given'] else ''}{', beside a read' if '>' in key[0] else ''}: windows, drafts kept, drafts offered {base['sums']}, "
              + (f"the same windows row for row in all {len(of)} runs" + (" but those with spoilt rings" if any(map(spoilt, of)) else "") if not other else "OTHER WINDOWS in " + "; ".join(f"{short(r['arm'])} {r['sums']}" for r in other)))
    if lone:
        bad += not seen
        print(f"rings left spoilt on purpose: seen in {seen} of {lone} runs by their windows" + ("" if seen else ": THIS COMPARISON WOULD SEE NOTHING"))
if not any(not r["arm"] for r in runs) or not any(r["arm"] for r in runs): bad = 1; print("no arm to compare")
sys.exit(1 if bad else 0)
