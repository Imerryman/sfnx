#!/usr/bin/env python3
"""Who of several contestants gets the same script done fastest (script_bench.py play), by the referee's manifest and the raw rows alone.

    script_score.py plan PLAN.json MANIFEST.json        before the first load: everything a load has to be is written down and sealed, and every planned load gets its number (LOAD= for script_agents.sh)
    script_score.py calibrate MANIFEST.json OUT.json RUN RUN...       how far equal loads of the parent lie apart
    script_score.py score MANIFEST.json RUN...          the order, or why there is none

PLAN: {"kind": "score", "sets": {"usual": {"script": FILE, "replies": FILE}, "real": {...}}, "decides": "real", "cards": "GPU-...,GPU-..." (eight), "builds": {"parent": {"path": BUILD, "set": "NAME=VALUE ..."}, "A": {...}}, "loads": 2, "more": 1, "calibration": FILE, "answers": {"A": FILE}}
      answers: {"sfnx": the build's checksum, "state": "passed" or "FAILED", ...}, what the free-running check of that build came to. kind "calibration": the parent alone, no calibration, no answers.

First every load is held against the manifest: number, set, script, replies file, build, settings, cards, phases, agents, first turns, one row for each expected request and none else, the server's last line, the engine's own hit for each request, the exit code, times that follow each other. Anything missing, double,
extra or different voids it; nothing is calculated from a void load, and a load that isn't planned ends it all. Then: an agent's time runs from the barrier to the end of its last counted request; a phase is worth all counted turns over the mean of the agents' times; a set's score is the gain over the parent's mean with
four agents (twice) and with six (once), plain percent; both sets weigh the same. Nine rules, each held against the parent; what isn't measured hasn't passed, and then no order is printed. If the sets name different winners, both are told and `decides` decides, with 1.4 times the threshold, since it has half the loads.
Nearer than the threshold: one more load on each set for those the first look names (first-look.json beside the manifest), once; then what there is stands, "not told apart" too."""
import hashlib, json, math, re, secrets, statistics as st, sys, time
from pathlib import Path

PHASES = "four", "six", "two", "one"; WEIGHT = dict(four=2, six=1); FREE_MIB, LATE, GAP = 128, 5, 0.5   # LATE: with fixed replies equal loads agree so well that 1% later would already be beyond chance; GAP: seconds an agent may take between two requests
RULES = ("two agents not over 2% slower", "one agent not over 2% slower", "nowhere over 4% fewer turns", "the slowest agent not over 5% slower than the parent's slowest", f"first words, 19 in 20, not over {LATE}% later and beyond the loads' scatter", "longest first word not over twice the parent's",
         "no writer still for over 1.0 s where the parent's isn't", "answers, on runs that write freely", f"{FREE_MIB} MiB free on every card")
T = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 12: 2.18, 16: 2.12, 20: 2.09, 30: 2.04}; t95 = lambda df: T[max(k for k in T if k <= df)]
q95 = lambda v: sorted(v)[min(len(v) - 1, int(.95 * len(v)))]; sha = lambda b: hashlib.sha256(b).hexdigest()[:16]; show = lambda x: "-" if x is None else f"{x:+.1f}%"
# what the engine says of its fixed replies (the lab build's own lines)
FILE_LINE, HIT_LINE, SUM_LINE = r"fixed replies: .*?checksum ([0-9a-f]{16})", r"reply from the file: (\d+) tokens", r"replies from the file: (\d+) of (\d+) requests.*?not in it: (\d+)"
pairs = lambda s: dict(x.split("=", 1) for x in s.split())
seal = lambda M: sha(json.dumps({k: v for k, v in M.items() if k != "seal"}, sort_keys=True).encode())


def plan(src, dest):
    at = Path(src).parent; P = json.loads(Path(src).read_text()); here = lambda f: Path(f) if Path(f).is_absolute() else at / f; first, more, cal = P.get("loads", 2), P.get("more", 1), P["kind"] == "calibration"
    from script_bench import AGENTS, layout
    cards = P["cards"].split(","); names = list(P["builds"])
    if len(set(cards)) != 8: sys.exit("eight different cards")
    if names[0] != "parent" or (cal and len(names) > 1): sys.exit("the parent is the first build" + (", and a calibration has no other" if cal else ""))
    if P.get("decides") not in P["sets"]: sys.exit("decides: which set?")
    M = dict(kind=P["kind"], made=time.strftime("%F %T", time.gmtime()), decides=P["decides"], first=first, cards=cards, sets={}, builds={}, loads={}, answers={}, calibration=None)
    for s, x in P["sets"].items():
        raw = here(x["script"]).read_bytes(); d = json.loads(raw); piece, behind = d["sizes"]; f, need = layout(piece, behind)
        if any(len(d["agents"][w]["turns"]) < need[w] for w in need): sys.exit(f"{s}: the script is too short")
        text = here(x["replies"]).read_bytes()
        M["sets"][s] = dict(script=sha(raw), replies=sha(text), piece=piece, behind=behind, phases={p: {w: f[p][w] for w in AGENTS[p]} for p in PHASES})
    if len({x["script"] for x in M["sets"].values()}) != len(M["sets"]): sys.exit("two sets have the same script")
    for n, b in P["builds"].items(): M["builds"][n] = dict(sfnx=sha((here(b["path"]) / "bin/sfnx").read_bytes()), set=pairs(b.get("set", "")))
    if not cal:
        c = here(P["calibration"]).read_bytes(); C = json.loads(c)
        if not (isinstance(C.get("apart"), float) and math.isfinite(C["apart"]) and C["apart"] > 0 and len(set(C.get("loads", []))) >= 2): sys.exit("the calibration has no positive threshold from two loads or more")
        M["calibration"] = dict(sha=sha(c), apart=C["apart"], one_load=C["one_load"], loads=C["loads"])
        for n in names[1:]:
            a = here(P["answers"][n]).read_bytes(); A = json.loads(a)
            if A.get("sfnx") != M["builds"][n]["sfnx"] or A.get("state") not in ("passed", "FAILED"): sys.exit(f"{n}: the answers' file isn't of this build, or has no state")
            M["answers"][n] = dict(sha=sha(a), state=A["state"], file=str(P["answers"][n]))
    for s in P["sets"]:
        for n in names:
            for i in range(1, first + (0 if cal or n == "parent" else more) + 1): M["loads"][secrets.token_hex(4)] = dict(set=s, who=n, n=i)
    M["seal"] = seal(M); Path(dest).write_text(json.dumps(M, indent=1)); print(f"manifest {M['seal']}: {len(M['loads'])} loads"); [print(f"{k} {v['set']} {v['who']} {v['n']}" + ("  (only if the first look names it)" if v["n"] > first else "")) for k, v in M["loads"].items()]


def check(run, M):   # -> dict(id, set, who, n, faults, phases, rows, free, env, span): what is wrong with a load, before anything is calculated
    d, bad = Path(run).resolve(), []; out = dict(run=d.name, id=None, set=None, who=None, n=None, faults=bad, phases={}, rows={}, free=None, env=None, span=None)
    try: X = [json.loads(l) for f in d.glob("*.k.jsonl") for l in open(f)]
    except ValueError: X = []
    head = [x for x in X if "script" in x]
    if len(list(d.glob("*.k.jsonl"))) != 1 or len(head) != 1: bad.append("not one record of one run"); return out
    head = head[0]; L = M["loads"].get(head.get("load"))
    if not L: bad.append(f"load {head.get('load')} is not planned"); return out
    out.update(id=head["load"], **L); S, b = M["sets"][L["set"]], M["builds"][L["who"]]
    text = lambda pattern: (lambda f: f[0].read_text(errors="replace") if len(f) == 1 else "")(sorted(d.glob(pattern)))
    if text("rc").strip() != "0": bad.append(f"exit code {text('rc').strip() or 'missing'}")
    if (head["script"], head["piece"], head["behind"], list(head["phases"])) != (S["script"], S["piece"], S["behind"], list(PHASES)): bad.append("another script, or other phases, than planned")
    if [c.strip() for c in text("cards.txt").strip().split(",")] != M["cards"]: bad.append("other cards than planned")
    if (m := re.findall(r"^([0-9a-f]{64})\s+\*?bin/sfnx$", text("bin.sha256"), re.M)) != 1 * m or len(m) != 1 or m[0][:16] != b["sfnx"]: bad.append("another build than planned")
    env = dict(l.split("=", 1) for l in text("*.env").splitlines() if "=" in l); every = {k for x in M["builds"].values() for k in x["set"]}; want = {**M["builds"]["parent"]["set"], **b["set"]}
    if not env or any(env.get(k) != want.get(k) for k in every): bad.append("other settings than planned: " + ", ".join(sorted(k for k in every if env.get(k) != want.get(k)))[:200])
    out["env"] = {k: v for k, v in env.items() if k not in every and k != "FNX_REPLIES_IN"}
    end = [x for x in X if x.get("end")]; B = [x for x in X if "barrier" in x]; R = [x for x in X if "kind" in x]
    if len(end) != 1 or X[-1] is not end[0] or end[0]["faults"]: bad.append("the client found faults: " + end[0]["faults"][0][:150] if end and end[0]["faults"] else "the client didn't come to its end"); return out
    if len(X) != 2 + len(B) + len(R): bad.append("records of something else in it")
    if [x["phase"] for x in B] != list(PHASES) or any(x["first"] != S["phases"][x["phase"]] or sorted(x["agents"]) != sorted(S["phases"][x["phase"]]) or x["piece"] != S["piece"] for x in B): bad.append("other agents or turns than planned"); return out
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    wrong = [x for x in R if x.get("same") is not True or x.get("ended") is not True or x.get("why") or not all(num(x.get(k)) for k in ("sent", "first", "last", "done", "pause", "n", "new")) or not x["sent"] < x["sent"] + x["first"] <= x["last"] + 1e-6 <= x["done"] + 2e-6]
    if wrong: x = wrong[0]; bad.append(f"{len(wrong)} requests not as recorded, not ended, or without a figure: {x.get('phase')} {x.get('who')} turn {x.get('k')}"); return out
    barrier = {x["phase"]: x["barrier"] for x in B}; key = lambda x: (x["phase"], x["who"], x["k"], x["kind"]); got = [key(x) for x in R]; plan_ = {("open-" + w, w, 0, "open") for p in PHASES for w in S["phases"][p]}
    for p, f in S["phases"].items():
        plan_ |= {(p, w, k - 1, "before") for w, k in f.items()} | {(p, w, k + i, "counted") for w, k in f.items() for i in range(S["piece"])}
        if len(f) > 1: plan_ |= {(p, w, k + S["piece"] + i, "behind") for w, k in f.items() for i in range(sum(g[0] == p and g[1] == w and g[3] == "behind" for g in got)) if i < S["behind"]}
    if len(set(got)) != len(got) or set(got) != plan_: bad.append(f"requests missing, double or not planned: {sorted(plan_ ^ set(got))[:2] or 'double'}"); return out
    for p, f in S["phases"].items():
        t0, times, runs = barrier[p], {}, {}
        for w, k in f.items():
            v = sorted((x for x in R if x["phase"] == p and x["who"] == w), key=lambda x: x["k"]); runs[w] = v; times[w] = v[S["piece"]]["done"] - t0   # (v[0] is the one before)
            if v[0]["done"] > t0 or any(y["sent"] < x["done"] for x, y in zip(v, v[1:])): bad.append(f"{p}: {w}'s requests don't follow each other")
        slow = max(times.values())
        for w, v in runs.items():
            gaps = [v[1]["sent"] - t0] + [y["sent"] - x["done"] for x, y in zip(v[1:], v[2:]) if x["done"] - t0 < slow] + [slow - (v[-1]["done"] - t0)]
            if max(gaps) > GAP: bad.append(f"{p}: {w} had nothing to do for {max(gaps):.1f} s while others still counted")
        n = len(f) * S["piece"]; out["phases"][p] = dict(rate=3600 * n / st.fmean(times.values()), last=3600 * n / slow, times=times, slowest=slow); out["rows"][p] = {(x["who"], x["k"]): x for x in R if x["phase"] == p and x["kind"] == "counted"}
    log = text("*.engine.log"); f, h, s = re.findall(FILE_LINE, log), [int(x) for x in re.findall(HIT_LINE, log)], re.findall(SUM_LINE, log)
    if f != [S["replies"]]: bad.append("the engine read another file of replies, or doesn't say which")
    if len(s) != 1 or not (int(s[0][0]) == int(s[0][1]) == len(R)) or s[0][2] != "0": bad.append(f"the engine's count of replies from the file isn't the client's {len(R)}: {s}")
    if sorted(h) != sorted(x["n"] for x in R): bad.append("not every request has its own hit in the engine's log")
    v = re.findall(r"VRAM free at its lowest ([\d /]+) MiB", log); free = [int(x) for x in v[-1].split("/")] if v else []
    if len(free) != 8: bad.append(f"free memory of {len(free)} cards, not eight")
    else: out["free"] = min(free)
    if num(head.get("at")) and num(end[0].get("at")) and head["at"] < end[0]["at"]: out["span"] = (head["at"], end[0]["at"])
    else: bad.append("no time of day")
    return out


def across(L):   # what only shows when loads stand beside each other: one twice, two at the same time, other settings that no manifest names
    ok = [x for x in L if not x["faults"]]
    for i, x in enumerate(ok):
        for y in ok[:i]:
            if x["id"] == y["id"]: x["faults"].append(f"the same load as {y['run']}")
            elif x["span"][0] < y["span"][1] and y["span"][0] < x["span"][1]: x["faults"].append(f"at the same time as {y['run']}")
    base = next((x["env"] for x in ok if x["who"] == "parent"), None)
    for x in ok:
        if base is not None and x["env"] != base: x["faults"].append("settings that the manifest doesn't name: " + ", ".join(sorted(k for k in {*x["env"], *base} if x["env"].get(k) != base.get(k)))[:200])


def manifest(f):
    M = json.loads(Path(f).read_text())
    if M.get("seal") != seal(M): sys.exit("THE MANIFEST'S SEAL IS BROKEN: it was changed after it was written")
    return M


def scatter(cells, of):   # one load's distance from its cell's mean in percent, all cells together -> (standard deviation, degrees of freedom)
    R, df = [], 0
    for c in cells:
        v = [of(x) for x in c]
        if len(v) > 1: m = st.fmean(v); R += [100 * (x / m - 1) for x in v]; df += len(v) - 1
    return (math.sqrt(sum(x * x for x in R) / df), df) if df else (None, 0)


def calibrate(f, dest, runs):
    M = manifest(f); L = [check(r, M) for r in runs]; across(L); bad = [f"{x['run']}: {'; '.join(x['faults'])}" for x in L if x["faults"]]; sets = {x["set"] for x in L}
    if M["kind"] != "calibration" or bad or {x["id"] for x in L} != set(M["loads"]): sys.exit("a calibration needs every load of its own manifest, whole and once: " + (" | ".join(bad) or f"{len(L)} of {len(M['loads'])}"))
    cells = [[x for x in L if x["set"] == s] for s in sets]; one = {p: scatter(cells, lambda x, p=p: x["phases"][p]["rate"])[0] for p in PHASES}; s = math.sqrt(st.fmean(v * v for v in one.values())); base = {(x["set"], p): st.fmean(y["phases"][p]["rate"] for y in L if y["set"] == x["set"]) for x in L for p in WEIGHT}
    sd, df = scatter(cells, lambda x: sum(w * x["phases"][p]["rate"] / base[x["set"], p] for p, w in WEIGHT.items())); use = max(sd, s * math.sqrt(5) / 3); apart = 1.96 * use * math.sqrt(2 / 4)   # two contestants with two loads on each of two sets; one load: the larger of the score's own scatter and what the four phases together say of it (4 and 1 parts of 9)
    if not use > 0: sys.exit("no scatter at all: these are not two loads")
    d = dict(apart=round(apart, 3), one_load=round(use, 3), by_phase={p: round(v, 3) for p, v in one.items()}, score=round(sd, 3), degrees=df, loads=sorted(x["id"] for x in L), manifest=M["seal"]); Path(dest).write_text(json.dumps(d, indent=1)); print(json.dumps(d, indent=1)); return 0


def score_(f, runs):
    M = manifest(f); sets, need, cal, apart = list(M["sets"]), M["first"], M["calibration"], M["calibration"]["apart"] if M["calibration"] else None; names = [n for n in M["builds"] if n != "parent"]; L = [check(r, M) for r in runs]; look = Path(f).with_name("first-look.json"); named = []
    if M["kind"] != "score" or not cal: sys.exit("this manifest is not for a score")
    if x := [x for x in L if x["id"] is None]: sys.exit("NO ORDER: " + "; ".join(f"{y['run']}: {y['faults'][0]}" for y in x))
    across(L)
    if look.exists(): l = json.loads(look.read_text()); named = l["named"] if l.get("manifest") == M["seal"] else sys.exit("first-look.json belongs to another manifest")
    for x in L:
        if x["n"] > need and x["who"] not in named: x["faults"].append("an additional load that no first look has asked for")
    print(f"manifest {M['seal']}, {M['made']}\n\n| Set | | Load | " + " | ".join(PHASES) + " | the last to finish: four, six | |\n|---" + "|---" * 8 + "|"); D = {(s, n): [] for s in sets for n in ["parent", *names]}
    for x in sorted(L, key=lambda x: (sets.index(x["set"]), list(M["builds"]).index(x["who"]), x["n"])):
        print(f"| {x['set']} | {x['who']} | {x['n']} ({x['id']}) | " + (" | ".join(f"{x['phases'][p]['rate']:.0f}" for p in PHASES) + " | " + ", ".join(f"{x['phases'][p]['last']:.0f}" for p in WEIGHT) + " | counts |" if not x["faults"] else "- | - | - | - | - | VOID: " + "; ".join(x["faults"][:3]) + " |"))
        if not x["faults"]: D[x["set"], x["who"]].append(x)
    missing = [f"{s}/{n}: {len(D[s, n])} of {k} loads" for s in sets for n in ["parent", *names] if len(D[s, n]) < (k := need + (n in named))]
    if missing: print("\nNO ORDER, loads are missing or void: " + "; ".join(missing)); return 3
    mean = lambda s, n, p, k="rate": st.fmean(x["phases"][p][k] for x in D[s, n]); ratio = lambda s, n, p, k="rate": 100 * (mean(s, n, p, k) / mean(s, "parent", p, k) - 1); score = lambda s, n: sum(w * ratio(s, n, p) for p, w in WEIGHT.items()) / sum(WEIGHT.values()); both = lambda n: st.fmean(score(s, n) for s in sets)
    print("\n| Against the parent | " + " | ".join(f"{s}: four, six | **{s}: score**" for s in sets) + " | **both sets** |\n|---" + "|---|---" * len(sets) + "|---|")
    for n in names: print(f"| {n} | " + " | ".join(f"{show(ratio(s, n, 'four'))}, {show(ratio(s, n, 'six'))} | {show(score(s, n))}" for s in sets) + f" | {show(both(n))} |")
    sd, df = scatter(D.values(), lambda x: sum(w * x["phases"][p]["rate"] for p, w in WEIGHT.items())); print(f"\nin these loads one load is off by {sd:.2f}% ({df} degrees of freedom); the calibration says {cal['one_load']}%, and two contestants count as told apart from {apart}% on over both sets, {1.4 * apart:.2f}% on one")

    def rule(n, i):   # -> (passed or FAILED, what was seen)
        cells = [(s, p) for s in sets for p in PHASES]
        if i in (0, 1): v = [(ratio(s, n, ("two", "one")[i]), s) for s in sets]; return "passed" if min(v)[0] >= -2 else "FAILED", ", ".join(f"{s} {show(x)}" for x, s in v)
        if i == 2: x, s, p = min((ratio(s, n, p), s, p) for s, p in cells); return "passed" if x >= -4 else "FAILED", f"worst {s} {p} {show(x)}"
        if i == 3: x, s, p = max((ratio(s, n, p, "slowest"), s, p) for s, p in cells); return "passed" if x <= 5 else "FAILED", f"{s} {p}: {show(x)} time"
        if i == 4:   # each load's own 19-in-20 first word; how far a load's lies from its cell's mean comes from all cells
            f, told = (lambda x, p: q95([r["first"] for r in x["rows"][p].values()])), []
            for s, p in cells:
                e, k = scatter([D[c] for c in D if c[0] == s], lambda x: f(x, p)); a, b = st.fmean(f(x, p) for x in D[s, n]), st.fmean(f(x, p) for x in D[s, "parent"]); m = t95(k) * e * math.sqrt(1 / len(D[s, n]) + 1 / len(D[s, "parent"])); g = 100 * (a / b - 1); told.append((min(g - m, g - LATE), g, f"{s} {p} {b:.2f} to {a:.2f} s, {g:+.0f}% +-{m:.0f}"))
            return ("FAILED", max(told)[2]) if max(told)[0] > 0 else ("passed", "worst " + max(told, key=lambda x: x[1])[2])
        if i == 5: f = lambda m, s, p: max(r["first"] for x in D[s, m] for r in x["rows"][p].values()); x, a, b, s, p = max((f(n, s, p) / f("parent", s, p), f(n, s, p), f("parent", s, p), s, p) for s, p in cells); return "passed" if x <= 2 else "FAILED", f"{s} {p} {b:.1f} to {a:.1f} s"
        if i == 6:   # the same turn of the same agent in the parent's loads
            worst, bad = (0.0, ""), []
            for s, p in cells:
                for k in D[s, n][0]["rows"][p]:
                    a, b = max(x["rows"][p][k]["pause"] for x in D[s, n]), max(x["rows"][p][k]["pause"] for x in D[s, "parent"]); worst = max(worst, (a, f"{s} {p} {a:.2f} s"))
                    if a > 1.0 and a > b: bad.append((a, f"{s} {p} {k[0]} turn {k[1]}: {a:.2f} s, the parent {b:.2f}"))
            return ("FAILED", max(bad)[1]) if bad else ("passed", f"longest {worst[1]}")
        if i == 7: a = M["answers"][n]; g = Path(a["file"]); g = g if g.is_absolute() else Path(f_).parent / g; return (a["state"], g.name) if g.is_file() and sha(g.read_bytes()) == a["sha"] else ("not measured", "the file of the manifest isn't there, or was changed")
        v = min(x["free"] for s in sets for x in D[s, n]); return "passed" if v >= FREE_MIB else "FAILED", f"least {v} MiB"
    f_ = f; print("\n| Rule | " + " | ".join(names) + " |\n|---" + "|---" * len(names) + "|"); state = {n: [] for n in names}
    for i, r in enumerate(RULES):
        v = {n: rule(n, i) for n in names}; print(f"| {r} | " + " | ".join(a + (f": {b}" if b else "") for a, b in v.values()) + " |"); [state[n].append(v[n][0]) for n in names]
    print(); unknown = [f"{n}: {r}" for n in names for r, x in zip(RULES, state[n]) if x not in ("passed", "FAILED")]
    if unknown: print("NO ORDER, not measured: " + "; ".join(unknown)); return 3
    out, left = [n for n in names if "FAILED" in state[n]], [n for n in names if "FAILED" not in state[n]]
    if out: print("OUT, a rule has failed: " + "; ".join(f"{n} ({', '.join(r for r, x in zip(RULES, state[n]) if x == 'FAILED')})" for n in out))
    if not left: print("NO ORDER: nobody has passed every rule"); return 3
    by = {s: sorted(left, key=lambda n: -score(s, n)) for s in sets}; differ = len({v[0] for v in by.values()}) > 1; dec = M["decides"]; what = (lambda n: score(dec, n)) if differ else both; order = sorted(left, key=lambda n: -what(n)); on, limit = (dec, 1.4 * apart) if differ else ("both sets", apart)
    if differ: print("THE SETS NAME DIFFERENT WINNERS: " + "; ".join(f"{s}: {v[0]} ({score(s, v[0]):+.1f}%)" for s, v in by.items()) + f". {dec} decides.")
    near = [n for n in order[1:] if what(order[0]) - what(n) < limit]; line = f"({on}) " + ", ".join(f"{i + 1}. {n} {what(n):+.1f}%" for i, n in enumerate(order)); group = [order[0], *near]
    if near and not named:
        look.write_text(json.dumps(dict(manifest=M["seal"], named=group, limit=limit, seen=line))); ids = [k for k, v in M["loads"].items() if v["n"] > need and v["who"] in group]; print(f"NOT TOLD APART YET {line}: {', '.join(group)} lie closer than {limit:.2f}%. One more load on each set for them, once: {', '.join(ids)}"); return 7
    if near: print(f"NOT TOLD APART, and that stands {line}: {', '.join(group)} lie closer than {limit:.2f}% after the additional loads"); return 0
    print(f"ORDER {line}" + ("" if what(order[0]) > 0 else "; nobody is faster than the parent")); return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["plan"] and len(a) == 3: sys.exit(plan(a[1], a[2]))
    if a[:1] == ["calibrate"] and len(a) > 4: sys.exit(calibrate(a[1], a[2], a[3:]))
    if a[:1] == ["score"] and len(a) > 2: sys.exit(score_(a[1], a[2:]))
    sys.exit(__doc__)
