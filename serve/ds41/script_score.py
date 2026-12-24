#!/usr/bin/env python3
"""script_score.py SPEC.json: who of several contestants gets the same script done fastest (script_bench.py play). script_score.py calibrate OUT.json RUN RUN [RUN...]: how far equal loads of the parent lie apart, for `calibration`.

SPEC: {"sets": {"usual": {"parent": [RUN, RUN], "NAME": [RUN, RUN], ...}, "real": {...}}, "decides": "real", "loads": 2, "calibration": "calibration.json", "checked": {"NAME": {"answers": {"state": "passed", "file": "what shows it"}}}}

Everything is worked out again from the rows (LABEL.k.jsonl) and the engine's own count of replies from the file; what the client summed up isn't read. A load counts whole or not at all: all four phases, the same script as every other load of its set, every request ended as recorded, every one found in the
file, nobody out of script, no fault. An agent's time runs from the barrier to the end of its last counted request; a phase is worth all counted turns over the mean of the agents' times. A set's score: the gain over the parent's mean with four agents (twice) and with six (once), plain percent; both sets weigh the same.

Nine rules, each held against the parent; what isn't measured hasn't passed, and then no order is printed. If the sets name different winners, both are told and `decides` decides. Nearer to each other than the calibration's `apart`: one more load on each set for those, once; then what there is stands, "not told apart" too."""
import json, math, re, statistics as st, sys
from pathlib import Path

PHASES = "four", "six", "two", "one"; WEIGHT = dict(four=2, six=1); FREE_MIB, LATE = 128, 5   # LATE: with fixed replies equal loads agree so well that 1% later would already be beyond chance
RULES = ("two agents not over 2% slower", "one agent not over 2% slower", "nowhere over 4% fewer turns", "the slowest agent not over 5% slower than the parent's slowest", f"first words, 19 in 20, not over {LATE}% later and beyond the loads' scatter", "longest first word not over twice the parent's",
         "no writer still for over 1.0 s where the parent's isn't", "answers, on runs that write freely", f"{FREE_MIB} MiB free on every card")
T = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 12: 2.18, 16: 2.12, 20: 2.09, 30: 2.04}; t95 = lambda df: T[max(k for k in T if k <= df)]
q95 = lambda v: sorted(v)[min(len(v) - 1, int(.95 * len(v)))]


def load(run):   # -> dict(id, faults, script, phases {p: dict(rate, last, times)}, rows {p: {(agent, turn): row}}, free)
    d, bad, P, K = Path(run).resolve(), [], {}, {}; out = dict(id=str(d), faults=bad, script=None, phases=P, rows=K, free=None); files = sorted(d.glob("*.k.jsonl"))
    if len(files) != 1: bad.append(f"{len(files)} records of requests"); return out
    X = [json.loads(l) for l in open(files[0])]; head = [x for x in X if "script" in x]; end = [x for x in X if x.get("end")]; B = {x["phase"]: x for x in X if "barrier" in x}; R = [x for x in X if "kind" in x]
    if len(head) != 1 or len(end) != 1: bad.append("the client didn't come to its end, or ran twice"); return out
    out["script"], piece = head[0]["script"], head[0]["piece"]; bad += [f"{len(end[0]['faults'])} faults: {end[0]['faults'][0]}"] if end[0]["faults"] else []; other = [x for x in R if not x.get("same") or x.get("why") or None in (x.get("sent"), x.get("done"), x.get("first"), x.get("pause"), x.get("n"))]
    if other: bad.append(f"{len(other)} requests not as recorded, or without a figure: {other[0]['phase']} {other[0]['who']} turn {other[0]['k']}")
    if x := [x for x in X if x.get("ran_out") or x.get("died")]: bad.append(f"{x[0]['who']} {'out of script' if x[0].get('ran_out') else 'died'} in {x[0]['phase']}")
    if (d / "rc").exists() and (d / "rc").read_text().strip() != "0": bad.append(f"the run ended with {(d / 'rc').read_text().strip()}")
    logs = sorted(d.glob("*.engine.log")); text = logs[0].read_text(errors="replace") if len(logs) == 1 else ""; m = re.findall(r"replies from the file: (\d+) of (\d+) requests.*?not in it: (\d+)", text)
    if len(m) != 1: bad.append("the engine doesn't say how many replies came from the file")
    elif not (int(m[0][0]) == int(m[0][1]) >= len(R) and m[0][2] == "0"): bad.append(f"the engine took {m[0][0]} of {m[0][1]} replies from the file, the client asked {len(R)}, {m[0][2]} were not in it")   # (more than the client asked: the front end stops a reply at its thinking budget and goes on with a second prompt, which is in the file too)
    if v := re.findall(r"VRAM free at its lowest ([\d /]+) MiB", text): out["free"] = min(int(x) for x in v[-1].split("/"))
    for p in PHASES:
        b = B.get(p)
        if not b: bad.append(f"no phase {p}"); continue
        C = {(x["who"], x["k"]): x for x in R if x["phase"] == p and x["kind"] == "counted"}; K[p] = C; want = {(w, b["first"][w] + i) for w in b["agents"] for i in range(piece)}
        if set(C) != want: bad.append(f"{p}: {len(set(C) & want)} of {len(want)} counted turns"); continue
        if any(x["sent"] < b["barrier"] for x in C.values()): bad.append(f"{p}: a counted turn before the barrier"); continue
        t = {w: max(C[w, b["first"][w] + i]["done"] for i in range(piece)) - b["barrier"] for w in b["agents"]}
        for w in b["agents"]:   # nobody idle while another still counts: each agent's requests go on until the slowest is through
            mine = max(x["done"] for x in R if x["phase"] == p and x["who"] == w)
            if mine - b["barrier"] < max(t.values()) - 1.0: bad.append(f"{p}: {w} stopped {max(t.values()) + b['barrier'] - mine:.1f} s before the slowest was through")
        P[p] = dict(rate=3600 * len(want) / st.fmean(t.values()), last=3600 * len(want) / max(t.values()), times=t, slowest=max(t.values()))
    return out


def scatter(cells, of):   # one load's distance from its cell's mean in percent, all cells together -> (standard deviation, degrees of freedom)
    R, df = [], 0
    for c in cells:
        v = [of(x) for x in c]
        if len(v) > 1: m = st.fmean(v); R += [100 * (x / m - 1) for x in v]; df += len(v) - 1
    return (math.sqrt(sum(x * x for x in R) / df), df) if df else (None, 0)


def calibrate(dest, runs):
    L = [load(r) for r in runs]; bad = [f"{Path(x['id']).name}: {'; '.join(x['faults'])}" for x in L if x["faults"]]
    if bad or len({x["id"] for x in L}) < 2 or len({x["id"] for x in L}) != len(L) or len({x["script"] for x in L}) != 1: sys.exit("not two or more whole loads of one script, each once: " + (" | ".join(bad) or str([x["id"] for x in L])))
    one = [scatter([L], lambda x, p=p: x["phases"][p]["rate"])[0] for p in PHASES]; s = math.sqrt(st.fmean(x * x for x in one)); sd, df = scatter([L], lambda x: sum(w * x["phases"][p]["rate"] / st.fmean(y["phases"][p]["rate"] for y in L) for p, w in WEIGHT.items()))
    use = max(sd, s * math.sqrt(5) / 3); apart = 1.96 * use * math.sqrt(2 / 4)   # two contestants with two loads on each of two sets (on one set alone: times the root of 2); one load: the larger of the score's own scatter and what the four phases together say of it (4 and 1 parts of 9)
    d = dict(apart=round(apart, 3), one_load=round(use, 3), by_phase=dict(zip(PHASES, (round(x, 3) for x in one))), score=round(sd, 3), degrees=df, runs=[x["id"] for x in L], script=L[0]["script"]); Path(dest).write_text(json.dumps(d, indent=1)); print(json.dumps(d, indent=1))


def main():
    if len(sys.argv) > 3 and sys.argv[1] == "calibrate": calibrate(sys.argv[2], sys.argv[3:]); return 0
    at = Path(sys.argv[1]); S = json.loads(at.read_text()); sets, need, here = S["sets"], S.get("loads", 2), lambda f: (at.parent / f) if not Path(f).is_absolute() else Path(f); names = list(dict.fromkeys(n for s in sets.values() for n in s if n != "parent")); show = lambda x: "-" if x is None else f"{x:+.1f}%"
    if S.get("decides") not in sets: sys.exit("decides: which set decides if they name different winners?")
    try: cal = json.loads(here(S["calibration"]).read_text()); apart = float(cal["apart"]); assert math.isfinite(apart) and apart > 0 and len(set(cal["runs"])) >= 2
    except (KeyError, OSError, ValueError, AssertionError): cal, apart = None, None
    D, seen = {}, {}; print("| Set | | Load | " + " | ".join(PHASES) + " | the last to finish: four, six | |\n|---" * 1 + "|---" * 8 + "|")
    for s, a in sets.items():
        script = None
        for n, runs in a.items():
            D[s, n] = []
            for i, r in enumerate(runs):
                x = load(here(r))
                if x["id"] in seen: x["faults"].append(f"the same load as {seen[x['id']]}")
                seen.setdefault(x["id"], f"{s} {n} {i + 1}"); script = script or x["script"]
                if x["script"] != script: x["faults"].append("another script than the set's other loads")
                print(f"| {s} | {n} | {i + 1} | " + " | ".join(f"{x['phases'][p]['rate']:.0f}" if p in x["phases"] else "-" for p in PHASES) + " | " + ", ".join(f"{x['phases'][p]['last']:.0f}" if p in x["phases"] else "-" for p in WEIGHT) + " | " + ("counts" if not x["faults"] else "DOES NOT COUNT: " + "; ".join(x["faults"][:3])) + " |")
                if not x["faults"]: D[s, n].append(x)
    missing = [f"{s}/{n}: {len(D.get((s, n), []))} of {need} loads" for s in sets for n in ["parent", *names] if len(D.get((s, n), [])) < need]
    mean = lambda s, n, p, k="rate": st.fmean(x["phases"][p][k] for x in D[s, n]) if D.get((s, n)) else None; ratio = lambda s, n, p, k="rate": 100 * (mean(s, n, p, k) / mean(s, "parent", p, k) - 1) if D.get((s, n)) and D.get((s, "parent")) else None
    score = lambda s, n: sum(w * ratio(s, n, p) for p, w in WEIGHT.items()) / sum(WEIGHT.values()) if ratio(s, n, "four") is not None else None; both = lambda n: st.fmean(score(s, n) for s in sets) if all(score(s, n) is not None for s in sets) else None
    print("\n| Against the parent | " + " | ".join(f"{s}: four, six | **{s}: score**" for s in sets) + " | **both sets** |\n|---" + "|---|---" * len(sets) + "|---|")
    for n in names: print(f"| {n} | " + " | ".join(f"{show(ratio(s, n, 'four'))}, {show(ratio(s, n, 'six'))} | {show(score(s, n))}" for s in sets) + f" | {show(both(n))} |")
    sd, df = scatter(D.values(), lambda x: sum(w * x["phases"][p]["rate"] for p, w in WEIGHT.items()))
    print(f"\nin these loads one load is off by {sd:.2f}% ({df} degrees of freedom)" if df else "\nno cell has two loads", end="; "); print(f"the calibration says {cal['one_load']}%, and two contestants count as told apart from {apart}% on over both sets, {apart * math.sqrt(2):.2f}% on one ({len(cal['runs'])} loads of the parent)" if cal else "THERE IS NO USABLE CALIBRATION")

    def rule(n, i):   # -> (passed, FAILED or not measured; what was seen)
        cells = [(s, p) for s in sets for p in PHASES]
        if any(not D.get((s, m)) for s in sets for m in (n, "parent")): return "not measured", ""
        if i in (0, 1): v = [(ratio(s, n, ("two", "one")[i]), s) for s in sets]; return "passed" if min(v)[0] >= -2 else "FAILED", ", ".join(f"{s} {show(x)}" for x, s in v)
        if i == 2: x, s, p = min((ratio(s, n, p), s, p) for s, p in cells); return "passed" if x >= -4 else "FAILED", f"worst {s} {p} {show(x)}"
        if i == 3: x, s, p = max((ratio(s, n, p, "slowest"), s, p) for s, p in cells); return "passed" if x <= 5 else "FAILED", f"{s} {p}: {show(x)} time"
        if i == 4:   # each load's own 19-in-20 first word; how far a load's lies from its cell's mean comes from all cells
            f, told = (lambda x, p: q95([r["first"] for r in x["rows"][p].values()])), []
            for s, p in cells:
                e, k = scatter([D[c] for c in D if c[0] == s and D[c]], lambda x: f(x, p)); a, b = st.fmean(f(x, p) for x in D[s, n]), st.fmean(f(x, p) for x in D[s, "parent"])
                if not k: return "not measured", f"{s} {p}: one load each"
                m = t95(k) * e * math.sqrt(1 / len(D[s, n]) + 1 / len(D[s, "parent"])); told.append((min(100 * (a / b - 1) - m, 100 * (a / b - 1) - LATE), 100 * (a / b - 1), f"{s} {p} {b:.2f} to {a:.2f} s, {100 * (a / b - 1):+.0f}% +-{m:.0f}"))
            return ("FAILED", max(told)[2]) if max(told)[0] > 0 else ("passed", "worst " + max(told, key=lambda x: x[1])[2])
        if i == 5: f = lambda m, s, p: max(r["first"] for x in D[s, m] for r in x["rows"][p].values()); x, a, b, s, p = max((f(n, s, p) / f("parent", s, p), f(n, s, p), f("parent", s, p), s, p) for s, p in cells); return "passed" if x <= 2 else "FAILED", f"{s} {p} {b:.1f} to {a:.1f} s"
        if i == 6:   # the same turn of the same agent in the parent's loads
            worst, bad = (0.0, ""), []
            for s, p in cells:
                for k in D[s, n][0]["rows"][p]:
                    a, b = max(x["rows"][p][k]["pause"] for x in D[s, n]), max(x["rows"][p][k]["pause"] for x in D[s, "parent"]); worst = max(worst, (a, f"{s} {p} {a:.2f} s"))
                    if a > 1.0 and a > b: bad.append((a, f"{s} {p} {k[0]} turn {k[1]}: {a:.2f} s, the parent {b:.2f}"))
            return ("FAILED", max(bad)[1]) if bad else ("passed", f"longest {worst[1]}")
        if i == 7: c = S.get("checked", {}).get(n, {}).get("answers"); ok = isinstance(c, dict) and c.get("state") in ("passed", "FAILED") and c.get("file") and here(c["file"]).exists(); return (c["state"], Path(c["file"]).name) if ok else ("not measured", "")
        v = [x["free"] for s in sets for x in D[s, n]]; return ("not measured", "") if None in v else ("passed" if min(v) >= FREE_MIB else "FAILED", f"least {min(v)} MiB")
    print("\n| Rule | " + " | ".join(names) + " |\n|---" + "|---" * len(names) + "|"); state = {n: [] for n in names}
    for i, r in enumerate(RULES):
        v = {n: rule(n, i) for n in names}; print(f"| {r} | " + " | ".join(a + (f": {b}" if b else "") for a, b in v.values()) + " |")
        for n in names: state[n].append(v[n][0])
    print(); unknown = [f"{n}: {r}" for n in names for r, x in zip(RULES, state[n]) if x not in ("passed", "FAILED")]
    if missing: print("NO ORDER, loads are missing: " + "; ".join(missing)); return 3
    if not cal: print("NO ORDER without a calibration"); return 3
    if unknown: print("NO ORDER, not measured yet: " + "; ".join(unknown)); return 3
    out, left = [n for n in names if "FAILED" in state[n]], [n for n in names if "FAILED" not in state[n]]
    if out: print("OUT, a rule has failed: " + "; ".join(f"{n} ({', '.join(r for r, x in zip(RULES, state[n]) if x == 'FAILED')})" for n in out))
    if not left: print("NO ORDER: nobody has passed every rule"); return 3
    by = {s: sorted(left, key=lambda n: -score(s, n)) for s in sets}; differ = len({v[0] for v in by.values()}) > 1; dec = S["decides"]; what = (lambda n: score(dec, n)) if differ else both; order = sorted(left, key=lambda n: -what(n)); on = dec if differ else "both sets"; limit = apart * math.sqrt(2) if differ else apart   # (one set has half the loads)
    if differ: print("THE SETS NAME DIFFERENT WINNERS: " + "; ".join(f"{s}: {v[0]} ({score(s, v[0]):+.1f}%)" for s, v in by.items()) + f". {dec} decides.")
    near = [n for n in order[1:] if what(order[0]) - what(n) < limit]; line = f"({on}) " + ", ".join(f"{i + 1}. {n} {what(n):+.1f}%" for i, n in enumerate(order))
    if near:
        group = [order[0], *near]; again = [n for n in group if any(len(D[s, n]) <= need for s in sets)]
        if again: print(f"NOT TOLD APART YET {line}: {', '.join(group)} lie closer than {limit:.2f}%. One more load on each set for {', '.join(again)}, once"); return 7
        print(f"NOT TOLD APART, and that stands {line}: {', '.join(group)} lie closer than {limit:.2f}% after the additional load"); return 0
    print(f"ORDER {line}" + ("" if what(order[0]) > 0 else "; nobody is faster than the parent")); return 0


if __name__ == "__main__": sys.exit(main())
