#!/usr/bin/env python3
"""Who of several contestants gets the same script done fastest (script_bench.py play), by the referee's manifest and the raw rows alone.

    script_score.py plan PLAN.json MANIFEST.json                  before the first load: everything a load has to be is written down and sealed, and every planned load gets its number (--load in the client's command)
    script_score.py calibrate MANIFEST.json OUT.json RUN RUN...   how far equal loads of the parent lie apart
    script_score.py check MANIFEST.json RUN...                    right behind a load: does it count, or why not
    script_score.py score MANIFEST.json RUN...                    the order, or why there is none
    script_score.py replace MANIFEST.json RUN WHY                 before a load is run again: that the next one with its number takes the place of RUN, and why. Only for one that doesn't count

PLAN: {"kind": "score", "sets": {"usual": {"run": RECORDING, "script": FILE, "replies": FILE}, "real": {...}}, "decides": "real", "client": FOLDER of the referee's client, "cards": "GPU-...,GPU-..." (eight),
       "builds": {"parent": {"path": BUILD, "set": "NAME=VALUE ..."}, "A": {...}}, "loads": 2, "more": 1, "calibration": FILE, "answers": {"A": FILE}}
      RECORDING: the parent's run that the set was recorded in. What is the same for all loads is taken from there and stands in the manifest: the engine's whole environment and arguments, the front end's config, the model's files, what its container saw; and which key each turn's prompt has.
      builds: "config": {...} for keys of the front end's config that a contestant has of its own. answers: {"sfnx": the build's checksum, "state": "passed" or "FAILED", ...}, what the free-running check of that build came to. kind "calibration": the parent alone, no calibration, no answers.

First every load is held against the manifest: the program that really ran, its environment and arguments, config, model, cards, mounts, the client and how it asks, set, script, replies file, phases, agents, first turns, one row for each expected request and none else, the server's last line, for each request the engine's own hit with that
prompt's key, the exit code, times that follow each other. Anything missing, double, extra or different voids it; nothing is calculated from a void load, and a load that isn't planned ends it all. Every folder beside the given ones that carries a planned number counts as an attempt at that load, given or not: two attempts are both void,
unless `replace` wrote down before the later one began which it replaces. A load has to begin after the sealing, and no two may overlap, from the launcher's start to its end. Then: an agent's time runs from the barrier to the end of its last counted request; a phase is worth all counted turns over the mean of the agents' times; a set's
score is the gain over the parent's mean with four agents (twice) and with six (once), plain percent; both sets weigh the same. Nine rules, each held against the parent; what isn't measured hasn't passed, and then no order is printed. If the sets name different winners, both are told and `decides` decides, with 1.4 times the threshold,
since it has half the loads. Nearer than the threshold: one more load on each set for those the first look names, once; the look is written down with its time and numbers (first-look.json beside the manifest), and only loads that begin after it count; then what there is stands, "not told apart" too."""
import hashlib, json, math, re, secrets, statistics as st, sys, time
from collections import Counter, defaultdict
from pathlib import Path

PHASES = "four", "six", "two", "one"; WEIGHT = dict(four=2, six=1); FREE_MIB, LATE, GAP = 128, 5, 0.5   # LATE: with fixed replies equal loads agree so well that 1% later would already be beyond chance; GAP: seconds an agent may take between two requests
RULES = ("two agents not over 2% slower", "one agent not over 2% slower", "nowhere over 4% fewer turns", "the slowest agent not over 5% slower than the parent's slowest", f"first words, 19 in 20, not over {LATE}% later and beyond the loads' scatter", "longest first word not over twice the parent's",
         "no writer still for over 1.0 s where the parent's isn't", "answers, on runs that write freely", f"{FREE_MIB} MiB free on every card")
T8 = {1: 50.92, 2: 8.86, 3: 5.39, 4: 4.31, 5: 3.81, 6: 3.52, 8: 3.21, 10: 3.04, 12: 2.93, 16: 2.81, 20: 2.74, 30: 2.66}; t8 = lambda df: T8[max(k for k in T8 if k <= df)]   # Student's t, one side, for eight places looked at together (four phases, two sets) to go wrong by chance in 1 of 20: at 95% each it was 1 of 5
q95 = lambda v: sorted(v)[min(len(v) - 1, int(.95 * len(v)))]; sha = lambda b: hashlib.sha256(b).hexdigest()[:16]; show = lambda x: "-" if x is None else f"{x:+.1f}%"
# what the engine says of its fixed replies (the lab build's own lines)
FILE_LINE, SUM_LINE = r"fixed replies: .*?checksum ([0-9a-f]{16})", r"replies from the file: (\d+) of (\d+) requests.*?not in it: (\d+)"
HIT_LINE, WRITTEN_LINE = (rf"slot \d+ {x}: (\d+) tokens, prompt (\d+) tokens, key ([0-9a-f]{{16}})" for x in ("reply from the file", "reply written"))
LOCAL = {"HOSTNAME", "PWD", "OLDPWD", "SHLVL", "_", "SET", "CFG", "FNX_REPLIES_IN", "FNX_REPLIES_OUT"}   # what may differ in the engine's environment from run to run. CFG: its keys are held against the config; SET: the names in it stand there one by one as well; the replies' file is told by its checksum, and that the engine sees no other by the mounts
pairs = lambda s: dict(x.split("=", 1) for x in s.split())


def really(d):   # what ran in a run's folder, as fixed_serve.sh and fixed_side.sh wrote it down: (the program's checksum, {what has to be the same}); raises when something of it is missing
    text = lambda n: (d / n).read_text(errors="replace"); exe = text("ran.txt").split()
    if len(exe) != 2 or not re.fullmatch("[0-9a-f]{64}", exe[0]): raise ValueError(f"{len(exe) // 2} engines ran, not one")
    env = dict(l.split("=", 1) for l in text("ran.env").splitlines() if "=" in l); config = json.loads(text("script.config.json")); config.pop("log"); model, args = text("model.txt").split("\n"), text("ran.args").strip(); mounts = sorted(l.split() for l in text("mounts.txt").splitlines() if l.strip())
    if not (env and args and model[0] and mounts): raise ValueError("the engine's environment, arguments, model or mounts are missing")
    return exe[0][:16], dict(env={k: v for k, v in env.items() if k not in LOCAL}, args=args, config=config, model=sorted(x for x in model if x), mounts=mounts)


def attempts(folder):   # {a load's number: [the folders that carry it]}, whether anybody names them or not
    out = defaultdict(list)
    for f in Path(folder).glob("*/client.txt"):
        if m := re.search(r"--load[ =](\S+)", f.read_text()): out[m[1]].append(f.parent.resolve())
    return out


def span(d):   # from the launcher's first line to its last, with the cards given back
    try: v = dict(l.split() for l in (Path(d) / "launcher.txt").read_text().splitlines()); a, b = float(v["start"]), float(v["end"]); return (a, b) if a < b else None
    except (OSError, ValueError, KeyError): return None
seal = lambda M: sha(json.dumps({k: v for k, v in M.items() if k != "seal"}, sort_keys=True).encode())


def keys(log, turns, replies, s):   # {agent: [[prompt tokens, reply's tokens, key] a turn]}: by the recording's own log. Two turns with the same two numbers: which key is whose isn't told there, so both stand with both
    said, file = defaultdict(list), {}
    for l in replies.splitlines(): f = l.split(None, 3); file[f[0]] = (int(f[1]), f[2])
    for n, p, k in re.findall(WRITTEN_LINE, log): said[int(p), int(n)].append(k)
    group = defaultdict(list); [group[t["prompt"], t["n"]].append(t) for w in turns for t in turns[w]]
    if {k: len(v) for k, v in said.items()} != {k: len(v) for k, v in group.items()}: sys.exit(f"{s}: the recording's log doesn't have one written reply for each turn of the script")
    for (p, n), v in said.items():
        if any(file.get(k, (0, ""))[0] != n for k in v) or sorted(file[k][1] == "length" for k in v) != sorted(t["finish"] == "length" for t in group[p, n]): sys.exit(f"{s}: a reply of {n} tokens to a prompt of {p} isn't in the file of replies as it was written")
    return {w: [[t["prompt"], t["n"], sorted(set(said[t["prompt"], t["n"]]))] for t in turns[w]] for w in turns}


def plan(src, dest):
    at = Path(src).parent; P = json.loads(Path(src).read_text()); here = lambda f: Path(f) if Path(f).is_absolute() else at / f; first, more, cal = P.get("loads", 2), P.get("more", 1), P["kind"] == "calibration"
    from script_bench import AGENTS, layout
    cards = P["cards"].split(","); names = list(P["builds"])
    if len(set(cards)) != 8: sys.exit("eight different cards")
    if names[0] != "parent" or (cal and len(names) > 1): sys.exit("the parent is the first build" + (", and a calibration has no other" if cal else ""))
    if P.get("decides") not in P["sets"]: sys.exit("decides: which set?")
    M = dict(kind=P["kind"], made=time.strftime("%F %T", time.gmtime()), made_at=time.time(), decides=P["decides"], first=first, cards=cards, client=sha(b"".join((here(P["client"]) / f).read_bytes() for f in ("agent_bench.py", "script_bench.py"))), common=None, sets={}, builds={}, loads={}, answers={}, calibration=None)
    for n, b in P["builds"].items(): M["builds"][n] = dict(sfnx=sha((here(b["path"]) / "bin/sfnx").read_bytes()), path=str(here(b["path"]).resolve()), set=pairs(b.get("set", "")), config=b.get("config", {}))
    own = {k for b in M["builds"].values() for k in b["set"]}
    for s, x in P["sets"].items():
        raw = here(x["script"]).read_bytes(); d = json.loads(raw); piece, behind = d["sizes"]; f, need = layout(piece, behind); run = here(x["run"]).resolve()
        if any(len(d["agents"][w]["turns"]) < need[w] for w in need): sys.exit(f"{s}: the script is too short")
        text = here(x["replies"]).read_bytes()
        try: exe, common = really(run)
        except (OSError, ValueError, KeyError) as e: sys.exit(f"{s}: its recording {run.name} doesn't say what ran: {e}")
        if exe != M["builds"]["parent"]["sfnx"]: sys.exit(f"{s}: recorded by another build than the parent")
        if any(common["env"].get(k) != v for k, v in M["builds"]["parent"]["set"].items()) or any(common["config"].get(k) != v for k, v in M["builds"]["parent"]["config"].items()): sys.exit(f"{s}: recorded with other settings than the parent's")
        common["env"] = {k: v for k, v in common["env"].items() if k not in own}; common["mounts"] = [m for m in common["mounts"] if m[1] != "/out" and m[0] != M["builds"]["parent"]["path"]]
        if M["common"] not in (None, common): sys.exit("the sets were recorded under different conditions: " + ", ".join(k for k in common if common[k] != M["common"][k]))
        M["common"] = common
        M["sets"][s] = dict(script=sha(raw), replies=sha(text), at=str(here(x["replies"]).resolve().parent), asks=d["asks"], piece=piece, behind=behind, phases={p: {w: f[p][w] for w in AGENTS[p]} for p in PHASES}, keys=keys((run / "script.engine.log").read_text(errors="replace"), {w: d["agents"][w]["turns"] for w in d["agents"]}, text.decode(), s))
    if len({x["script"] for x in M["sets"].values()}) != len(M["sets"]) or len({x["at"] for x in M["sets"].values()}) != len(M["sets"]): sys.exit("two sets have the same script, or their replies in one folder")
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
    d, bad = Path(run).resolve(), []; out = dict(run=d.name, dir=d, id=None, set=None, who=None, n=None, faults=bad, phases={}, rows={}, free=None, short=0, limit=None, span=span(d), replaced=None)
    try: X = [json.loads(l) for f in d.glob("*.k.jsonl") for l in open(f)]
    except ValueError: X = []
    head = [x for x in X if "script" in x]; asked = re.findall(r"--load[ =](\S+)", (d / "client.txt").read_text()) if (d / "client.txt").is_file() else []
    if len(set(asked)) != 1 or (head and head[0].get("load") != asked[0]): bad.append("no one load's number"); return out
    if not (L := M["loads"].get(asked[0])): bad.append(f"load {asked[0]} is not planned"); return out
    out.update(id=asked[0], **L); S, b = M["sets"][L["set"]], M["builds"][L["who"]]
    if not out["span"]: bad.append("the launcher doesn't say from when to when it had the cards")
    elif out["span"][0] <= M["made_at"]: bad.append("it began before the manifest was sealed")
    if len(list(d.glob("*.k.jsonl"))) != 1 or len(head) != 1: bad.append("not one record of one run"); return out
    head = head[0]
    text = lambda pattern: (lambda f: f[0].read_text(errors="replace") if len(f) == 1 else "")(sorted(d.glob(pattern)))
    if text("rc").strip() != "0": bad.append(f"exit code {text('rc').strip() or 'missing'}")
    if (head["script"], head["piece"], head["behind"], list(head["phases"])) != (S["script"], S["piece"], S["behind"], list(PHASES)): bad.append("another script, or other phases, than planned")
    if [c.strip() for c in text("cards.txt").strip().split(",")] != M["cards"]: bad.append("other cards than planned")
    if (m := re.findall(r"^([0-9a-f]{64})\s+\*?bin/sfnx$", text("bin.sha256"), re.M)) != 1 * m or len(m) != 1 or m[0][:16] != b["sfnx"]: bad.append("another build than planned")
    if (head.get("client"), head.get("asks")) != (M["client"], S["asks"]): bad.append("another client than planned, or it asks otherwise")
    try: exe, was = really(d)
    except (OSError, ValueError, KeyError) as e: bad.append(f"what ran isn't written down: {e}"); return out
    want = dict(M["common"], env={**M["common"]["env"], **M["builds"]["parent"]["set"], **b["set"]}, config={**M["common"]["config"], **b["config"]});   # (the parent's own keys stand in what is common: its recording had them)
    names = lambda x, y: ", ".join(sorted(k for k in {*x, *y} if x.get(k) != y.get(k)))[:200]
    if exe != b["sfnx"]: bad.append("the engine that ran is another build than planned")
    if was["env"] != want["env"]: bad.append("other settings than planned: " + names(was["env"], want["env"]))
    if was["config"] != want["config"]: bad.append("the front end's config is another: " + names(was["config"], want["config"]))
    bad += [f"{what} than planned" for k, what in dict(args="other arguments of the engine", model="other model files").items() if was[k] != want[k]]
    if sorted(m if m[1] != "/out" else [Path(m[0]).name, *m[1:]] for m in was["mounts"]) != sorted([*want["mounts"], [b["path"], want["env"].get("PREFIX", "?"), "false"], [d.name, "/out", "true"], [S["at"], S["at"], "false"]]): bad.append("the engine's container saw other folders than its build, the model, its bench, its output and this set's replies")
    end = [x for x in X if x.get("end")]; B = [x for x in X if "barrier" in x]; R = [x for x in X if "kind" in x]
    if len(end) != 1 or X[-1] is not end[0] or end[0]["faults"]: bad.append("the client found faults: " + end[0]["faults"][0][:150] if end and end[0]["faults"] else "the client didn't come to its end"); return out
    if len(X) != 2 + len(B) + len(R): bad.append("records of something else in it")
    if [x["phase"] for x in B] != list(PHASES) or any(x["first"] != S["phases"][x["phase"]] or sorted(x["agents"]) != sorted(S["phases"][x["phase"]]) or x["piece"] != S["piece"] for x in B): bad.append("other agents or turns than planned"); return out
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    wrong = [x for x in R if x.get("same") is not True or x.get("ended") is not True or x.get("why") or not all(num(x.get(k)) for k in ("sent", "first", "last", "done", "pause", "n", "new")) or not x["sent"] < x["sent"] + x["first"] <= x["last"] + 1e-6 <= x["done"] + 2e-6]
    if wrong: x = wrong[0]; bad.append(f"{len(wrong)} requests not as recorded, not ended, or without a figure: {x.get('phase')} {x.get('who')} turn {x.get('k')}"); return out
    barrier = {x["phase"]: x["barrier"] for x in B}; key = lambda x: (x["phase"], x["who"], x["k"], x["kind"], x.get("lap")); got = [key(x) for x in R]; plan_ = {("open-" + w, w, 0, "open", 0) for p in PHASES for w in S["phases"][p]}
    for p, f in S["phases"].items():
        plan_ |= {(p, w, k - 1, "before", 0) for w, k in f.items()} | {(p, w, k + i, "counted", 0) for w, k in f.items() for i in range(S["piece"])}
        if len(f) > 1: plan_ |= {(p, w, k + S["piece"] + i % S["behind"], "behind", i // S["behind"]) for w, k in f.items() for i in range(sum(g[0] == p and g[1] == w and g[3] == "behind" for g in got))}   # (the turns behind a piece, over and over from their first, as many as there was time for)
    if len(set(got)) != len(got) or set(got) != plan_: bad.append(f"requests missing, double or not planned: {sorted(plan_ ^ set(got))[:2] or 'double'}"); return out
    for p, f in S["phases"].items():
        t0, times, runs = barrier[p], {}, {}
        for w, k in f.items():
            v = sorted((x for x in R if x["phase"] == p and x["who"] == w), key=lambda x: (x["lap"], x["k"])); runs[w] = v; times[w] = v[S["piece"]]["done"] - t0   # (v[0] is the one before)
            if v[0]["done"] > t0 or any(y["sent"] < x["done"] for x, y in zip(v, v[1:])): bad.append(f"{p}: {w}'s requests don't follow each other")
        slow = max(times.values())
        for w, v in runs.items():
            gaps = [v[1]["sent"] - t0] + [y["sent"] - x["done"] for x, y in zip(v[1:], v[2:]) if x["done"] - t0 < slow] + [slow - (v[-1]["done"] - t0)]
            if max(gaps) > GAP: bad.append(f"{p}: {w} had nothing to do for {max(gaps):.1f} s while others still counted")
        n = len(f) * S["piece"]; out["phases"][p] = dict(rate=3600 * n / st.fmean(times.values()), last=3600 * n / slow, times=times, slowest=slow); out["rows"][p] = {(x["who"], x["k"]): x for x in R if x["phase"] == p and x["kind"] == "counted"}
    log = text("*.engine.log"); f, s = re.findall(FILE_LINE, log), re.findall(SUM_LINE, log); hits, asked = defaultdict(Counter), defaultdict(Counter)
    for n, p, k in re.findall(HIT_LINE, log): hits[int(p), int(n)][k] += 1
    for x in R: asked[x["prompt"], x["n"]][x["who"], x["k"]] += 1
    if f != [S["replies"]]: bad.append("the engine read another file of replies, or doesn't say which")
    if len(s) != 1 or not (int(s[0][0]) == int(s[0][1]) == len(R)) or s[0][2] != "0": bad.append(f"the engine's count of replies from the file isn't the client's {len(R)}: {s}")
    lost = [g for g in {*hits, *asked} if any(list(g) != S["keys"][w][k][:2] or not set(hits[g]) <= set(S["keys"][w][k][2]) for w, k in asked[g]) or not asked[g] or sorted(hits[g].values()) != sorted(asked[g].values())]
    if lost: bad.append(f"{len(lost)} requests without the engine's own hit for that very prompt: {lost[0][1]} tokens to a prompt of {lost[0][0]}")
    out["limit"] = (m := re.search(r"reached [1-9]\d* times while serving, everybody waited [\d.]+ s", text("limit.txt"))) and m[0]
    out["short"] = len(re.findall(r"K/V pool (?:short|full)", log))   # (no fault, all have the same work; but conversations are parked then, and the figures scatter)
    v = re.findall(r"VRAM free at its lowest ([\d /]+) MiB", log); free = [int(x) for x in v[-1].split("/")] if v else []
    if len(free) != 8: bad.append(f"free memory of {len(free)} cards, not eight")
    else: out["free"] = min(free)
    if out["span"] and not (num(head.get("at")) and num(end[0].get("at")) and out["span"][0] < head["at"] < end[0]["at"] < out["span"][1]): bad.append("the client's times lie outside the launcher's")
    return out


def held(runs, M, f):   # every attempt at every planned load, those that nobody names too -> [check()'s], with what only shows when they stand beside each other
    given = {Path(r).resolve() for r in runs}; beside = {r.parent for r in given}; found = {r for d in beside for k, v in attempts(d).items() if k in M["loads"] for r in v}; L = [check(r, M) for r in sorted(given | found)]
    r = Path(f).with_name("replacements.json"); said = json.loads(r.read_text()) if r.exists() else dict(manifest=M["seal"], list=[])
    if said["manifest"] != M["seal"]: sys.exit("replacements.json belongs to another manifest")
    others = [(d.parent.name, v) for x in beside for d in x.glob("*/launcher.txt") if d.parent.resolve() not in {y["dir"] for y in L} and (v := span(d.parent))]; clash = defaultdict(list)
    for x in L:
        clash[x["run"]] += [n for n, v in [*((y["run"], y["span"]) for y in L if y is not x), *others] if x["span"] and v and x["span"][0] < v[1] and v[0] < x["span"][1]]
    for k in {x["id"] for x in L if x["id"]}:
        v = sorted((x for x in L if x["id"] == k), key=lambda x: x["span"] or (math.inf, math.inf)); word = lambda x, y: next((e for e in said["list"] if e["run"] == x["run"] and e["load"] == k and x["span"] and y["span"] and x["span"][1] < e["at"] < y["span"][0]), None)
        if len(v) > 1 and all(word(x, y) for x, y in zip(v, v[1:])):
            for x, y in zip(v, v[1:]): x["replaced"] = word(x, y)["why"]
        elif len(v) > 1:
            for x in v: x["faults"].append(f"{len(v)} attempts at this load, and nobody wrote down before the later one began which of them counts")
    for x in L:
        if clash[x["run"]]: x["faults"].append("at the same time as " + ", ".join(clash[x["run"]])[:120])
    return L


def replace(f, run, why):
    M = manifest(f); x = check(run, M); r = Path(f).with_name("replacements.json"); said = json.loads(r.read_text()) if r.exists() else dict(manifest=M["seal"], list=[]); now = time.time()
    if not x["id"]: sys.exit(f"{x['run']} is no planned load")
    others = [y for y in attempts(x["dir"].parent)[x["id"]] if y != x["dir"] and not any(e["run"] == y.name for e in said["list"])]
    if not x["faults"]: sys.exit(f"{x['run']} counts: nothing takes its place")
    if others or not x["span"] or x["span"][1] >= now or not why.strip() or any(e["run"] == x["run"] for e in said["list"]): sys.exit("too late, or too early: " + (f"{others[0].name} has the number too" if others else "it hasn't ended, there is no reason, or it is written down already"))
    said["list"].append(dict(load=x["id"], run=x["run"], why=f"{why.strip()} ({x['faults'][0]})", at=now)); r.write_text(json.dumps(said, indent=1)); print(f"the next load {x['id']} ({x['set']} {x['who']} {x['n']}) takes the place of {x['run']}: {why.strip()}")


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


first95 = lambda x, p: q95([r["first"] for r in x["rows"][p].values()])


def by_chance(L):   # what the rules would see between equal loads of one set: a line a set and phase
    for s in sorted({x["set"] for x in L}):
        for p in PHASES:
            v = [x for x in L if x["set"] == s]; more = lambda f: 100 * (max(map(f, v)) / min(map(f, v)) - 1); still = {k: [x["rows"][p][k]["pause"] for x in v] for k in v[0]["rows"][p]}; tips = [(k, y) for k, y in still.items() if min(y) <= 1.0 < max(y)]
            yield (f"{s} {p}: turns an hour {more(lambda x: x['phases'][p]['rate']):.1f}% apart, the slowest agent {more(lambda x: x['phases'][p]['slowest']):.1f}%, first words, 19 in 20, {more(lambda x: first95(x, p)):.1f}%, the longest {more(lambda x: max(r['first'] for r in x['rows'][p].values())):.0f}%; "
                   f"writers still for over 1.0 s: {' and '.join(str(sum(y[i] > 1.0 for y in still.values())) for i in range(len(v)))}, only in one of the loads {len(tips)}" + (f" ({', '.join(f'{w} turn {k} ' + ' / '.join(f'{z:.2f}' for z in y) for (w, k), y in tips[:4])})" if tips else ""))


def calibrate(f, dest, runs):
    M = manifest(f); L = [x for x in held(runs, M, f) if not x["replaced"]]; bad = [f"{x['run']}: {'; '.join(x['faults'])}" for x in L if x["faults"]]; sets = {x["set"] for x in L}
    if M["kind"] != "calibration" or bad or {x["id"] for x in L} != set(M["loads"]): sys.exit("a calibration needs every load of its own manifest, whole and once: " + (" | ".join(bad) or f"{len(L)} of {len(M['loads'])}"))
    cells = [[x for x in L if x["set"] == s] for s in sets]; one = {p: scatter(cells, lambda x, p=p: x["phases"][p]["rate"])[0] for p in PHASES}; s = math.sqrt(st.fmean(v * v for v in one.values())); base = {(x["set"], p): st.fmean(y["phases"][p]["rate"] for y in L if y["set"] == x["set"]) for x in L for p in WEIGHT}
    sd, df = scatter(cells, lambda x: sum(w * x["phases"][p]["rate"] / base[x["set"], p] for p, w in WEIGHT.items())); use = max(sd, s * math.sqrt(5) / 3); apart = 1.96 * use * math.sqrt(2 / 4)   # two contestants with two loads on each of two sets; one load: the larger of the score's own scatter and what the four phases together say of it (4 and 1 parts of 9)
    if not use > 0: sys.exit("no scatter at all: these are not two loads")
    d = dict(apart=round(apart, 3), one_load=round(use, 3), by_phase={p: round(v, 3) for p, v in one.items()}, score=round(sd, 3), degrees=df, loads=sorted(x["id"] for x in L), manifest=M["seal"], equal_loads=list(by_chance(L))); Path(dest).write_text(json.dumps(d, indent=1)); print(json.dumps(d, indent=1)); return 0


def score_(f, runs):
    M = manifest(f); sets, need, cal, apart = list(M["sets"]), M["first"], M["calibration"], M["calibration"]["apart"] if M["calibration"] else None; names = [n for n in M["builds"] if n != "parent"]; L = held(runs, M, f); look = Path(f).with_name("first-look.json"); named, since = [], None
    if M["kind"] != "score" or not cal: sys.exit("this manifest is not for a score")
    if x := [x for x in L if x["id"] is None]: sys.exit("NO ORDER: " + "; ".join(f"{y['run']}: {y['faults'][0]}" for y in x))
    if look.exists():
        l = json.loads(look.read_text()); named, since = l["named"], l["at"]
        if l.get("manifest") != M["seal"]: sys.exit("first-look.json belongs to another manifest")
    for x in L:
        if x["n"] > need and x["who"] not in named: x["faults"].append("an additional load that no first look has asked for")
        elif x["n"] > need and not (x["span"] and x["span"][0] > since): x["faults"].append("it began before the first look asked for it")
    print(f"manifest {M['seal']}, {M['made']}\n\n| Set | | Load | " + " | ".join(PHASES) + " | the last to finish: four, six | |\n|---" + "|---" * 8 + "|"); D = {(s, n): [] for s in sets for n in ["parent", *names]}
    for x in sorted(L, key=lambda x: (sets.index(x["set"]), list(M["builds"]).index(x["who"]), x["n"])):
        print(f"| {x['set']} | {x['who']} | {x['n']} ({x['id']}) | " + (" | ".join(f"{x['phases'][p]['rate']:.0f}" for p in PHASES) + " | " + ", ".join(f"{x['phases'][p]['last']:.0f}" for p in WEIGHT) + " | counts |" if not x["faults"] else "- | - | - | - | - | " + (f"replaced: {x['replaced']}" if x["replaced"] else "VOID: " + "; ".join(x["faults"][:3])) + " |"))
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
        if i == 4:   # each load's own 19-in-20 first word; how far a load's lies from its cell's mean comes from all cells of the phase, on both sets
            told = []
            for s, p in cells:
                f = lambda x, p=p: first95(x, p); e, k = scatter(D.values(), f); a, b = st.fmean(map(f, D[s, n])), st.fmean(map(f, D[s, "parent"])); m = t8(k) * e * math.sqrt(1 / len(D[s, n]) + 1 / len(D[s, "parent"])); g = 100 * (a / b - 1); told.append((min(g - m, g - LATE), g, f"{s} {p} {b:.2f} to {a:.2f} s, {g:+.0f}% +-{m:.0f}"))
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
        ids = [k for k, v in M["loads"].items() if v["n"] > need and v["who"] in group]; look.write_text(json.dumps(dict(manifest=M["seal"], at=time.time(), time=time.strftime("%F %T", time.gmtime()), named=group, loads=ids, limit=limit, seen=line, of=sorted(x["run"] for x in L if not x["faults"])), indent=1)); print(f"NOT TOLD APART YET {line}: {', '.join(group)} lie closer than {limit:.2f}%. One more load on each set for them, once: {', '.join(ids)}"); return 7
    if near: print(f"NOT TOLD APART, and that stands {line}: {', '.join(group)} lie closer than {limit:.2f}% after the additional loads"); return 0
    print(f"ORDER {line}" + ("" if what(order[0]) > 0 else "; nobody is faster than the parent")); return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["plan"] and len(a) == 3: sys.exit(plan(a[1], a[2]))
    if a[:1] == ["calibrate"] and len(a) > 3: sys.exit(calibrate(a[1], a[2], a[3:]))
    if a[:1] == ["score"] and len(a) > 2: sys.exit(score_(a[1], a[2:]))
    if a[:1] == ["check"] and len(a) > 2:
        M = manifest(a[1]); L = [check(r, M) for r in a[2:]]; [print(f"{x['run']}: " + (f"{x['set']} {x['who']} {x['n']} " if x["id"] else "") + ("counts" if not x["faults"] else "VOID: " + "; ".join(x["faults"])) + (f"; THE K/V POOL RAN SHORT {x['short']} times" if x["short"] else "") + (f"; THE MEMORY LIMIT WAS {x['limit']}" if x["limit"] else "")) for x in L]; sys.exit(3 if any(x["faults"] for x in L) else 0)
    if a[:1] == ["replace"] and len(a) > 3: sys.exit(replace(a[1], a[2], " ".join(a[3:])))
    sys.exit(__doc__)
