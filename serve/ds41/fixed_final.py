#!/usr/bin/env python3
"""Round two's final: everything in it that needs no cards. fixed_final.sh calls it and starts the loads. In ~/sfnx-test/ds41-bench:

    fixed_final.py freeze [WHY]      the referee's round2/final (below) is checked, and what every load of the final has to be is written down and sealed: round2/final/freeze-N/frozen.json, and b19/bench/final, which the containers see. WHY: only for a second freeze, before any scored load
    fixed_final.py lines             the queue's lines, in their order
    fixed_final.py begin WHAT        before a load, before anything can end it: its attempt goes into the journal. Refused when something of the frozen plan is no longer as it was, or when there is an attempt already that nobody has given up in writing
    fixed_final.py end WHAT RC LOG [CPUS]   ... behind it, with what the launcher returned, the folder that it names itself, and the CPUs that the referee's client had
    fixed_final.py again WHAT WHY    gives the last attempt up, so that there may be another one. Not for one that says something
    fixed_final.py result WHAT       answers | mixed:NAME: what a check says: passed, failed, or not measured (exit code 0, 1, 3; 4: the moved experts are odd, polly first)
    fixed_final.py plan              behind both checks and both recordings: the manifest of the scored loads (script_score.py plan), and their lines, next in the queue, in the order that its seal draws
    fixed_final.py number SET WHO N  a planned load's number; begin and end take load:NUMBER
    fixed_final.py score             who is ahead (script_score.py score), once every attempt in the journal is accounted for, and the turns that agents repeat behind their piece have cost everybody the same (exit code 6: they have not, polly first)
    fixed_final.py order             the scored loads' lines once more, if they got lost
    fixed_final.py entry WHAT WHY [ended RC RUN | past RUN | holds]   what somebody found or decided by hand, for the journal, the plan and the score to show: how an attempt ended whose end nobody wrote down; that a check's run which went past the journal doesn't count; or, by polly's decision, that the moved experts, though odd, are the measure (WHAT: answers),
                                     or that the loads count though their laps differ (WHAT: laps)
    fixed_final.py more              if score asks for one more load each for those who lie too close: the queue's lines for them
    fixed_final.py status            the journal, attempt by attempt

round2/final, by the referee: build (one line: the joint build), names (one line), NAME.set (one line of NAME=VALUE: its settings over the parent's), NAME.cfg (one line of KEY=JSON, if it has keys of the front end's config), load-only (one line: the settings that only the load of the model reads, from the engine agent; it has to be there, if empty),
parent-run (a run with the parent's settings that a scored load would have; without it the last recording `real`). And the two secret sets in round2/bench/final-one and final-two.

A check that is missing, crashed, stale or made with other settings than the frozen ones is `not measured`: it stops the planning, and neither passes nor throws out a contestant. Nothing here says who is ahead. Where this program can't go on by itself, behind a crash for example, it says so and stops: then somebody goes on by hand, and writes down with `entry` what, why, and which attempt counts by the sealed rule."""
import hashlib, json, os, random, re, shutil, subprocess, sys, time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import answers_judge as J

digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
# sealed on 24 December 2026, 22:10:12 UTC, before anybody opened a contestant's list (fixed-before-the-lists.md). Two of them are newer, both changed before any contestant's set had been measured, as the first small loads on the cards showed that no load, or hardly any, would have counted (round2-rules.md, 25 December):
# script_bench.py reads its command line with the Python of the engine's image too, and lets an agent that has played the turns behind its piece play them again until the slowest has its own; script_score.py expects just that. What counts, the clock, the calculation, the rules and their limits are as they were
SEALED = {"script_score.py": "75492e2466b976feb924d93832ce3c68999c20c41d54a3b2dd16b67df9d77258", "script_bench.py": "9bc27e43a64ebf4ea5ff9118a709d9e8a72fa0d151ba3af2cc3bba431f38a5a8", "agent_bench.py": "9a80d6cbed8a8e261ff97050371294e2f6f0c30230f01be9f3b7a83d1d74f63c",
          "fixed_run.sh": "30860b0520cb367626897116c54791be963ab45c5838bf9fe2dbbe3543a06afa", "fixed_serve.sh": "cf850bf33afa09ffb03df229bf76e46fa10d22d5412e4eee53b262494d1f77b4", "fixed_side.sh": "bcd2439232db5199db1ea6c55f334cd2a353efd4baaa953cea0ed64a628039a9",
          "hold.sh": "7e3457b75a66e3d8761bd180a7a489710a4667f8d3df2eb28b45c3da07aabaf3", "first_hour8.sh": "54d919879736bb8cfa0dee9915d08a440f2f5bf35c7404f92e296b598dc8c286", "served_steps.py": "0c46775c27dfe7d0db40fecada2cd8f633cd361b65bfbffb8d940d0a33d7dac3", "lib.sh": "60cc7e454db08b3c0c5bf696c5ebd184e94bac0d4c0a4c3b1a48926c56d88ef9",
          "env.sh": "44c9080c401b1582ed3ca6ddca2b2db13446f37ef84be3538c727976e095d938", "entry.sh": "c300312fcd3cf324e3ec9b9a36532ceef045f9e91428343ec42e75867a86dc6c"}
TASKS = {"one": ("final-one", "short", "86a628bae0357eee0f98ae68ef80655ebabb3f669f5f7502b02df62a4e695aec"), "two": ("final-two", "real", "20d2bbfa3da8d28fa3716ca0723d7a56460b1e6f0972afe1a77449c3ccdcee4e")}   # folder, its lengths, digest
# the texts and places of check 1, as they were read on 24 December, 21:06 UTC (1224-210610-whole-context), and mixed.py as it passed twice that evening
PINNED = {"turns/whole/c.bin": "2a07ac173c7525ca24d3971ddf6177630065b7cfce9a4d63e04b3ef8fee8f05c", "turns/whole/e.bin": "fafcd994c18960b29c3ed85abe547bf3a7a4063364e2005a38cf57c6475b19cb", "mixed.py": "649d65e259d27e88d1be0ed711dec0ce5158c28ee671aae257b441e833923a78", "places/c.cuts": "e46f1c152b326f646bfde6d6b5b5fa9a592c70f1066b44c7350f3a28a6158de6", "places/c.own": "d409feaf5b4bb7795849ac0a3bfca3128c76134ecf83b21582ff854bd73b3571", "places/e.cuts": "1860e45bd00ef6f103a53b0fbda67f90b5186374ce10f558e0f49e80641f7c42", "places/e.own": "e8c4ce966ccdb9b689e92b1c0f33251273fd6ae68c79c36aeb05ee25bc7c8777"}
OWN = dict(FNX_MAX_CTX="262144", FNX_DS41_POOL_POSITIONS="262144", FNX_DS41_ADAPT="1", FNX_DS41_ADAPT_RESET="1", FNX_TURNS_FORCED="128", FNX_DS41_CPU_TRACE_CALLS="1")   # what check 1 sets itself, over everybody's; ADAPT is 1 only for the load, which makes room for experts to move, and is switched by the runs. With the last one the lab says behind every text how many experts have moved (fnx_run.cpp, report_pool), which the judge asks for
MIXED = dict(FNX_DS41_ADAPT="0", FNX_BATCH_TRACE="1")   # what mixed.py sets itself
TAKEN = {*OWN, *MIXED, "FNX_TURNS_TABLE", "FNX_REPLIES_IN", "FNX_REPLIES_OUT", "FNX_REPLIES_CONFIRM"}   # a contestant's set may not touch these: a check would overrule it
CPUS = "17,53,35,71"   # the referee's client has these, which the engine's pool leaves free (fixed_side.sh's own, unless somebody's environment says otherwise)
MORE, FEW = 1.1, 16   # laps differ from here on: 10 per cent more tokens read again than the first time, or than in the parent's loads, and more than a handful
MINE = "answers.sh", "answers_mixed.sh", "answers_judge.py", "fixed_final.py", "fixed_final.sh"
WRONG = "words of others", "answers without their own word", "answers are not the ones they have alone", "answers in six lanes", "points apart"   # what mixed.py says of answers that are wrong. All else it can say (errors, something not asked, too few drafts) means that it could not look
R, BENCH, SERVE, LAB = Path("round2/final"), Path("b19/bench"), Path("serve"), Path("b19")
words = lambda f: Path(f).read_text().split()
pairs = lambda f: dict(x.split("=", 1) for x in words(f))
fnx = lambda env: {k: v for k, v in env.items() if k.startswith("FNX_") and "_REPLIES_" not in k}
lines_env = lambda f: dict(l.split("=", 1) for l in Path(f).read_text(errors="replace").splitlines() if "=" in l)
keys = lambda f: {k: json.loads(v) for k, v in pairs(f).items()} if Path(f).is_file() else {}
def options(text): a = text.split(); return a[next((i for i, x in enumerate(a) if x.startswith("--")), len(a)):]   # a program's arguments, from the first option on (a rehearsal's stand-in has its own name among them)
differ = lambda a, b: ", ".join(sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k)))


class Stop(SystemExit): pass
HAND = "Somebody has to look, go on by hand and write it down: fixed_final.sh entry WHAT WHY [ended RC RUN | past RUN]"


def evidence(f, *a):   # what a run left is missing, cut off or no text of the kind it should be: then it says nothing
    try: return f(*a)
    except (OSError, ValueError, KeyError, IndexError, TypeError, ArithmeticError, AttributeError) as e: raise J.NotMeasured(f"what it left is missing or broken: {type(e).__name__}: {str(e)[:160]}")


def folder(p):   # a folder's digest: its files' names and contents, in order
    h = hashlib.sha256()
    for f in sorted(x for x in Path(p).rglob("*") if x.is_file()): h.update(f.relative_to(p).as_posix().encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def seal(M): return hashlib.sha256(json.dumps({k: v for k, v in M.items() if k != "seal"}, sort_keys=True).encode()).hexdigest()
def here():   # the last freeze's folder
    f = sorted(R.glob("freeze-*/frozen.json"), key=lambda f: int(f.parent.name[7:]))
    if not f: raise Stop("nothing is frozen yet")
    return f[-1].parent


def changed(M):   # what is no longer as it was frozen
    now = lambda p, d: Path(p).is_file() and digest(p) == d
    return [p for p, d in M["files"].items() if not now(p, d)] + [f"round2/bench/{TASKS[s][0]}" for s, d in M["tasks"].items() if folder(Path("round2/bench") / TASKS[s][0]) != d]


def frozen(look=True):   # look: is everything still as it was? Whatever says or starts something asks; an attempt's end is written down in any case
    M = json.loads((here() / "frozen.json").read_text())
    if M["seal"] != seal(M): raise Stop("THE FROZEN PLAN'S SEAL IS BROKEN")
    if look and (x := changed(M)): raise Stop("no longer as it was frozen: " + ", ".join(x))
    return M


def freeze(why=""):
    old = sorted(R.glob("freeze-*"), key=lambda f: int(f.name[7:]))
    if not (CAL := Path("round2/cal-real/calibration.json")).is_file(): raise Stop(f"no calibration yet: {CAL}")
    if x := [f for f in ("build", "names", "load-only") if not (R / f).is_file()] + [f"{n}.set" for n in (words(R / "names") if (R / "names").is_file() else []) if not (R / f"{n}.set").is_file()]: raise Stop(f"missing in {R}: {', '.join(x)}")
    if old and not why.strip(): raise Stop(f"{old[-1].name} is there: a second freeze needs a reason")
    if old and any(e["what"].startswith("load:") for e in journal(old[-1])): raise Stop("a scored load has begun: nothing can be frozen anew")
    client, cards = [Path("round2/bench") / f for f in ("agent_bench.py", "script_bench.py")], [Path(b) / "cards8.env" for b in ("b16", "b18")]   # (the client that really plays; the eight cards in their order, as the checks and as the loads take them)
    bad = [f"{f} is not the sealed one" for f, d in SEALED.items() if digest(SERVE / f) != d] + [f"{f} is not the sealed one" for f in client if digest(f) != SEALED[f.name]] + ["the checks and the loads have other cards" for _ in (1,) if cards[0].read_text() != cards[1].read_text()] + [f"{BENCH / f} is another one" for f, d in PINNED.items() if digest(BENCH / f) != d] + [f"task set {s} is another one" for s, (f, _, d) in TASKS.items() if folder(Path("round2/bench") / f) != d]
    build, names, only = Path(words(R / "build")[0]).resolve(), words(R / "names"), words(R / "load-only"); run = Path(words(R / "parent-run")[0]) if (R / "parent-run").is_file() else max(Path("runs").glob("*-rec-real"), default=None)
    if run is None: raise Stop("no run with the parent's settings")
    ran = lines_env(run / "ran.env"); parent = fnx(ran); model = (run / "model.txt").read_text(); pset, pcfg = pairs("round2/parent.set"), keys("round2/parent.cfg"); config = json.loads((run / "script.config.json").read_text()); args = options((run / "ran.args").read_text())   # (config: what the front end was given there; args: what the engine got from it)
    if x := differ(pset, {k: parent.get(k) for k in pset}): bad.append(f"the parent's run had other settings than round2/parent.set: {x}")
    if x := differ(pcfg, {k: config.get(k) for k in pcfg}): bad.append(f"the parent's run had other config keys than round2/parent.cfg: {x}")
    if "--conversation-cache-mib" not in args or "--conversation-cache-mib" not in config.get("args", []): bad.append("the parent's run doesn't say its engine's arguments")
    if not model.strip(): bad.append("the parent's run doesn't say which model files it had")
    if not names or len(set(names)) != len(names) or {"parent", "common", "again", "moved", "chunks"} & set(names) or not all(re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", n) for n in names): bad.append(f"names: {' '.join(names)}")
    blob = {p: (build / "bin" / p).read_bytes() for p in ("sfnx", "fnx_run")}; front = b"".join(f.read_bytes() for f in sorted((build / "front").glob("*.py"))); has = lambda word, b: re.search(rb"(?<![A-Za-z0-9_])" + word.encode() + rb"(?![A-Za-z0-9_])", b); sets, cfg, notes = {}, {}, []
    for n in names:
        raw = words(R / f"{n}.set"); s = sets[n] = dict(x.split("=", 1) if "=" in x else (x, "") for x in raw); cfg[n] = keys(R / f"{n}.cfg")
        if len(s) != len(raw) or not s: bad.append(f"{n}: no setting, or one twice")
        for k, v in s.items():
            if not re.fullmatch(r"FNX_[A-Z0-9_]+", k) or not v: bad.append(f"{n}: {k}={v}?")
            elif not any(has(k, b) for b in (*blob.values(), front)): bad.append(f"{n}: the build knows no {k}")
            elif not has(k, blob["fnx_run"]): notes.append(f"{n}: {k} is the server's alone: check 1 can't see it, check 2 has it")
            if k in TAKEN: bad.append(f"{n}: {k} is one that a check sets itself: ask polly")
            if parent.get(k) == v: bad.append(f"{n}: {k}={v} is the parent's own value")
        bad += [f"{n}: the front end knows no {k}" for k in cfg[n] if not has(k, front)] + [f"{n}: {k} is the parent's own" for k, v in cfg[n].items() if config.get(k) == v]
    bad += [f"{a} and {b} have the same set" for i, a in enumerate(names) for b in names[i + 1:] if (sets[a], cfg[a]) == (sets[b], cfg[b])] + [f"load-only: {k}?" for k in only if not re.fullmatch(r"FNX_[A-Z0-9_]+", k)]
    if bad: raise Stop("NOT FROZEN:\n  " + "\n  ".join(bad))
    alone = [n for n in names if set(sets[n]) & set(only)]; at = BENCH / "final"; shutil.rmtree(at, ignore_errors=True); at.mkdir(parents=True); shared = {n: sets[n] for n in names if n not in alone}; envs = {"common": parent | OWN} | {n: parent | sets[n] | OWN for n in alone}
    places = {c: dict(first=J.cuts(BENCH / f"places/{c}.cuts")[0], reads=[list(x) for x in J.cuts(BENCH / f"places/{c}.cuts")[1]], own=[min(int(x), int(OWN["FNX_TURNS_FORCED"])) for x in words(BENCH / f"places/{c}.own")]) for c in J.TALKS}; loads = {w: dict(runs=J.runs(shared, envs[w]) if w == "common" else J.own_runs(w), env=envs[w], first={c: places[c]["first"] for c in places}, reads={c: places[c]["reads"] for c in places}, own={c: places[c]["own"] for c in places}) for w in envs}
    for c in J.TALKS: shutil.copy(BENCH / f"places/{c}.cuts", at)
    for w, x in loads.items(): (at / f"{w}.env").write_text("".join(f"{k}={v}\n" for k, v in sorted(x["env"].items()))); (at / f"{w}.runs").write_text("".join(f"{r}\n" for r in x["runs"]))
    base = json.loads((build / "serve/sfnx-ds41-8card.json").read_text()); configs = {}
    for n in ("parent", *names):
        configs[n] = base | pcfg | cfg.get(n, {}) | dict(args=config["args"], env={k: v for k, v in base["env"].items() if not k.startswith("FNX_")} | parent | sets.get(n, {})); (at / f"{n}.config.json").write_text(json.dumps(configs[n], indent=1))
    to = R / f"freeze-{int(old[-1].name[7:]) + 1 if old else 1}"; to.mkdir(parents=True); Path("fixed.build").write_text(f"{build}\n")
    files = [*(SERVE / f for f in SEALED), *(LAB / f for f in MINE), *(BENCH / f for f in PINNED), *sorted(x for x in at.iterdir()), build / "bin/sfnx", build / "bin/fnx_run", *sorted((build / "front").rglob("*.py")), build / "serve/sfnx-ds41-8card.json", Path("round2/parent.set"), Path("round2/parent.cfg"), Path("fixed.build"), CAL, *client, *cards]
    M = dict(freeze=int(to.name[7:]), why=why, made=time.strftime("%F %T", time.gmtime()), made_at=time.time(), build=str(build), sfnx=digest(build / "bin/sfnx"), fnx_run=digest(build / "bin/fnx_run"), names=names, sets=sets, cfg=cfg, load_only=only, alone=alone, cpus=CPUS, parent=dict(run=run.name, env=parent, args=args, model=model, keys=pcfg), loads=loads, configs=configs,
             files={str(f): digest(f) for f in files}, tasks={s: folder(Path("round2/bench") / f) for s, (f, _, _) in TASKS.items()}); M["seal"] = seal(M); (to / "frozen.json").write_text(json.dumps(M, indent=1))
    print(f"{to.name}: {M['seal'][:16]}, build sfnx {M['sfnx'][:16]}, fnx_run {M['fnx_run'][:16]}, {len(M['files'])} files"); [print(f"  {n}: " + " ".join(f"{k}={v}" + (f" (parent {parent[k]})" if k in parent else "") for k, v in sets[n].items()) + "".join(f"; {k}={json.dumps(v)}" for k, v in cfg[n].items()) + ("; a load of its own in check 1" if n in alone else "")) for n in names]; [print("  note:", x) for x in notes]


# ---- the journal: every attempt at a load, written down before anything can end it


def journal(at): return [json.loads(l) for l in (at / "journal.jsonl").read_text().splitlines()] if (at / "journal.jsonl").is_file() else []
def note(**k):
    with open(here() / "journal.jsonl", "a") as f: f.write(json.dumps(dict(at=time.time(), time=time.strftime("%F %T", time.gmtime()), **k)) + "\n"); f.flush(); os.fsync(f.fileno())


def attempts(what):   # -> [{at, ended, rc, run, given_up}], in their order
    out = []
    for e in journal(here()):
        if e["what"] != what: continue
        if e["event"] == "begins": out.append(dict(at=e["at"], ended=None, rc=None, run=None, cpus="", given_up=None))
        elif e["event"] == "ends": out[-1].update(ended=e["at"], rc=e["rc"], run=e["run"], cpus=e.get("cpus", ""))
        elif e["event"] == "given up": out[-1]["given_up"] = e["why"]
    return out


def name(what, M):   # how its run's folder ends
    kind, _, x = what.partition(":")
    if kind == "answers" and x in M["loads"]: return f"-final{M['freeze']}-answers-{x}"
    if kind == "mixed" and x in M["configs"]: return f"-final{M['freeze']}-mixed-{x}"
    if kind == "record" and x in TASKS: return f"-rec-{x}"
    if kind == "load": v = manifest()["loads"].get(x) or stop(f"no load {x} is planned"); return f"-{v['who']}-{v['set']}-{v['n']}"
    raise Stop(f"{what}? answers:common or :NAME, mixed:NAME, record:one or :two, load:NUMBER")


def stop(why): raise Stop(why)
def started(d):   # when its launcher began, by the launcher's own word
    try: return float((Path(d) / "launcher.txt").read_text().split()[1])
    except (OSError, IndexError, ValueError): return 0.0


def begin(what):
    M = frozen(); end = name(what, M); A = attempts(what)
    if A and not A[-1]["given_up"]: raise Stop(f"{what}: there is an attempt already ({A[-1]['run'] or 'not ended, or without a folder'}). If it says nothing: again {what} WHY")
    note(event="begins", what=what, name=end)


def end(what, rc, log, cpus=""):
    M = frozen(look=False); A = attempts(what) or stop(f"{what} hasn't begun")
    if A[-1]["ended"]: raise Stop(f"{what} has ended already")
    mine = [d for d in Path("runs").glob("*" + name(what, M)) if started(d) >= A[-1]["at"]]; said = [Path(x).name for x in re.findall(r"run \S+ in ds41-hold-\d+, out (\S+), limit", Path(log).read_text(errors="replace"))]   # (the launcher names its folder once it takes the cards; one that refuses may leave one all the same, or none)
    if len(mine) > 1 or len(said) > 1 or said and [d.name for d in mine] != said: raise Stop(f"{what}: which folder is this attempt's? The launcher says {' '.join(said) or 'nothing'}, there are {' '.join(sorted(d.name for d in mine)) or 'none'}. {HAND}")
    note(event="ends", what=what, rc=int(rc), run=mine[0].name if mine else None, cpus=cpus.strip())


def again(what, why):
    A = attempts(what) or stop(f"{what} hasn't begun")
    if A[-1]["given_up"] or not why.strip(): raise Stop("it is given up already, or there is no reason")
    if not what.startswith("load:") and (x := unknown(what, frozen())): raise Stop(two_runs(what, x))   # (which of them says something is not for this program to decide)
    if what.startswith("load:") and A[-1]["run"] and (Path("runs") / A[-1]["run"] / "client.txt").is_file():   # the sealed scoring knows this attempt: it has its own way, and refuses a load that counts
        if x := subprocess.run([sys.executable, "-B", str(SERVE / "script_score.py"), "replace", str(here() / "manifest.json"), f"runs/{A[-1]['run']}", why]).returncode: raise Stop(f"script_score.py replace: {x}")
    elif not what.startswith("load:"):
        try: x = evidence(verdict, what, frozen())
        except J.NotMeasured: x = None
        if x: raise Stop(f"{what} says something ({x}): nothing takes its place")
    note(event="given up", what=what, why=why)


# ---- what the checks say


def unknown(what, M):   # runs of this name that went past this program, and that nobody has written off
    return sorted({d.name for d in Path("runs").glob("*" + name(what, M)) if started(d) >= M["made_at"]} - {a["run"] for a in attempts(what)} - {e["run"] for e in journal(here()) if e["event"] == "past" and e["what"] == what})


def two_runs(what, runs):
    ended = lambda r: (Path("runs") / r / "rc").read_text().strip() if (Path("runs") / r / "rc").is_file() else "nothing"
    return f"{what}: more runs than the journal knows. In the journal: " + ("; ".join(f"attempt {i}, {a['run'] or 'no folder'}, ended with {a['rc']}" for i, a in enumerate(attempts(what), 1)) or "none") + ". Not in it: " + "; ".join(f"{r}, ended with {ended(r)}" for r in runs) + f". {HAND}"


def known(what, M):
    if x := unknown(what, M): raise J.NotMeasured(two_runs(what, x))


def ran_whole(what, M, had_to_have):   # the last attempt's folder, if it ended as it should and had what was frozen. had_to_have: the inputs it has to name, these and no others
    A = attempts(what)
    if not A: raise J.NotMeasured(f"{what} has not run")
    known(what, M)
    a = A[-1]; d = Path("runs") / (a["run"] or "?"); text = lambda f: (d / f).read_text(errors="replace") if (d / f).is_file() else stop_look(f"{what}: {d.name} has no {f}")
    if a["given_up"]: raise J.NotMeasured(f"{what}: the last attempt was given up ({a['given_up']}), and there is no other")
    if not a["ended"]: raise J.NotMeasured(f"{what}: the last attempt has not ended, or nobody knows how")
    if not a["run"]: raise J.NotMeasured(f"{what}: the launcher refused (exit code {a['rc']}), there is no run")
    if (x := text("rc").strip()) != str(a["rc"]): raise J.NotMeasured(f"{what}: {d.name} ended with {x}, the journal says {a['rc']}")
    had = {Path(l.split()[-1].lstrip("*")).name: l.split()[0] for l in text("bin.sha256").splitlines() if l.strip()}
    if (had.get("sfnx"), had.get("fnx_run")) != (M["sfnx"], M["fnx_run"]): raise J.NotMeasured(f"{what}: {d.name} was another build")
    want = {f"/bench/{Path(f).relative_to(BENCH)}": h for f, h in M["files"].items() if f.startswith(str(BENCH))}; inputs = [l.split(None, 1) for l in text("inputs.sha256").splitlines()]
    if sorted(f.lstrip("*") for _, f in inputs) != sorted(had_to_have) or any(want.get(f.lstrip("*")) != h for h, f in inputs): raise J.NotMeasured(f"{what}: {d.name} had other files than the frozen ones, or doesn't name them all")
    if text("model.txt") != M["parent"]["model"]: raise J.NotMeasured(f"{what}: {d.name} had other model files than the parent's run")
    return d, a["rc"], text


def stop_look(why): raise J.NotMeasured(why)


def one_load(w, M):   # check 1, one load -> ways, moves
    d, rc, text = ran_whole(f"answers:{w}", M, [f"/bench/final/{w}.env", f"/bench/final/{w}.runs", *(x for c in J.TALKS for x in (f"/bench/final/{c}.cuts", f"/bench/turns/whole/{c}.bin"))])
    if rc: raise J.NotMeasured(f"answers:{w}: the lab's load ended with {rc}")
    if x := differ(lines_env(d / "answers.env"), M["loads"][w]["env"]): raise J.NotMeasured(f"answers:{w}: other settings than the frozen ones: {x}")
    return J.load(d, dict(M["loads"][w], reads={c: [tuple(r) for r in v] for c, v in M["loads"][w]["reads"].items()}), w == "common")


def words_check(M, say=print):   # check 1 -> its result for all contestants together
    ways, moves = one_load("common", M)
    for n in M["alone"]:
        more, _ = one_load(n, M); ways.update(more)
    holds = next((e["why"] for e in reversed(journal(here())) if e["event"] == "holds" and e["run"] == attempts("answers:common")[-1]["run"]), "")   # (decided for this very load)
    return J.judge(ways, moves, M["names"], say, holds)


def mixed_check(n, M):   # check 2 -> passed or failed, and why
    d, rc, text = ran_whole(f"mixed:{n}", M, ["/bench/mixed.py", f"/bench/final/{n}.config.json"]); c = M["configs"][n]
    ran = text("ran.txt").split(); env, args = fnx(lines_env(d / "ran.env")), options(text("ran.args")); want = M["parent"]["args"][:]; want[want.index("--conversation-cache-mib") + 1] = "0"   # (mixed.py keeps no conversations)
    if len(ran) != 2 or ran[0] != M["sfnx"]: raise J.NotMeasured(f"mixed:{n}: another engine ran than the frozen one, or nobody saw which")
    if x := differ(env, fnx(c["env"]) | MIXED): raise J.NotMeasured(f"mixed:{n}: the engine had other settings than the frozen ones: {x}")
    if args != want: raise J.NotMeasured(f"mixed:{n}: the engine had other arguments than the frozen ones")
    was = json.loads(text("mixed.config.json"))
    if x := differ({k: v for k, v in was.items() if k not in ("log", "env", "args")}, {k: v for k, v in c.items() if k not in ("log", "env", "args")}): raise J.NotMeasured(f"mixed:{n}: another config than the frozen one: {x}")
    last = [l[7:] for l in text("summary.txt").splitlines() if l.startswith(("mixed: ALL AS THE RULE", "mixed: NOT AS THE RULE"))]
    if rc == 0 and last == ["ALL AS THE RULE WANTS IT"]: return "passed", "all as its rule wants it"
    if rc == 1 and len(last) == 1 and last[0].startswith("NOT AS THE RULE WANTS IT: ") and "the server ended with" not in text("summary.txt"):
        why = last[0].split(": ", 1)[1].split("; ")
        if all(any(w in x for w in WRONG) for x in why): return "failed", "; ".join(why)
        raise J.NotMeasured(f"mixed:{n}: it could not look at everything: {'; '.join(why)}")
    raise J.NotMeasured(f"mixed:{n}: no verdict of its own (exit code {rc})")


def verdict(what, M):
    kind, _, x = what.partition(":")
    if kind == "answers": return words_check(M, lambda *_: None) and "it is whole" if x == "common" and not M["alone"] else one_load(x, M) and "it is whole"
    if kind == "mixed": return mixed_check(x, M)[0]
    if kind == "record": return recorded(x, M) and "it is whole"
    raise Stop(what)


def result(what):   # prints it, writes it beside the journal -> exit code
    M, to = frozen(), here()
    try:
        if what == "answers":
            r = evidence(words_check, M); (to / "answers.json").write_text(json.dumps(r, indent=1)); return 4 if r["odd"] else int(any(x["state"] == "failed" for x in r["sets"].values()))
        n = what.partition(":")[2]; state, why = evidence(mixed_check, n, M); (to / f"mixed-{n}.json").write_text(json.dumps(dict(state=state, why=why, run=attempts(what)[-1]["run"]), indent=1)); print(f"{what}: {state} ({why})"); return int(state == "failed")
    except J.NotMeasured as e: print(f"NOT MEASURED: {e}"); return 3


# ---- the scored loads


def recorded(s, M):   # a recording that can be played -> its folder
    A = attempts(f"record:{s}"); a = A[-1] if A else stop_look(f"record:{s} has not run")
    known(f"record:{s}", M)
    if a["given_up"] or not a["ended"] or not a["run"] or a["rc"]: raise J.NotMeasured(f"record:{s}: the last attempt was given up, has not ended, or ended with {a['rc']}")
    d = Path("runs") / a["run"]
    if a["cpus"] != M["cpus"]: raise J.NotMeasured(f"record:{s}: the client had other CPUs than the frozen ones: {a['cpus'] or 'nobody saw which'}")
    if (d / "client.txt").read_text().strip() != (want := "record --set /bench/{} --lengths {}".format(*TASKS[s][:2])): raise J.NotMeasured(f"record:{s}: {d.name} wasn't recorded as planned ({want})")
    if (d / "rc").read_text().strip() != "0" or not re.search(r"fixed replies written: .*cancelled: 0", (d / "script.engine.log").read_text(errors="replace")): raise J.NotMeasured(f"record:{s}: {d.name} is of no use as a script")
    if x := differ(fnx(lines_env(d / "ran.env")), M["parent"]["env"]): raise J.NotMeasured(f"record:{s}: its engine had other settings than the checks' parent: {x}")
    if (d / "ran.txt").read_text().split()[0] != M["sfnx"] or (d / "model.txt").read_text() != M["parent"]["model"]: raise J.NotMeasured(f"record:{s}: another build or other model files than the frozen ones")
    return d


def manifest():
    f = here() / "manifest.json"
    return json.loads(f.read_text()) if f.is_file() else stop("no loads are planned yet")


def order(M):   # the loads in the order that the seal draws. Each set begins and ends with the parent, and everybody's two loads on a set lie as far before the middle as behind it
    who = [n for n in M["builds"] if n != "parent"]; random.Random(M["seal"]).shuffle(who); half = ["parent", *who]; a, b = M["sets"]
    return [(a, w, 1) for w in half] + [(b, w, 1) for w in half] + [(b, w, 2) for w in reversed(half)] + [(a, w, 2) for w in reversed(half)]


def plan():
    M, to = frozen(), here(); by_hand(); sys.stdout.flush()
    if (to / "manifest.json").exists(): raise Stop(f"{to}/manifest.json is there already. If its loads aren't in the queue: fixed_final.sh order. {HAND}")
    try:
        said = evidence(words_check, M)
        if said["odd"]: print("NO PLAN: the moved experts come out odd: polly first (and then: fixed_final.sh entry answers WHY holds)"); return 4
        two = {n: evidence(mixed_check, n, M) for n in M["names"]}; runs = {s: evidence(recorded, s, M) for s in TASKS}
    except J.NotMeasured as e: print(f"NO PLAN, something is not measured: {e}"); return 3
    script, reply = {s: Path(f"round2/scripts/{s}/script.json") for s in runs}, {s: Path(f"round2/replies/{s}/replies.txt") for s in runs}   # (where fixed_run.sh looks for them. A second freeze writes over the first one's: no scored load had begun)
    for s, d in runs.items():
        for f, src in ((script[s], Path("round2/clients") / d.name / "script.json"), (reply[s], d / "replies.txt")): f.parent.mkdir(parents=True, exist_ok=True); shutil.copy(src, f)
    touched = {k for s in M["sets"].values() for k in s}; at = Path.cwd()
    # (the scoring holds each setting that some set names against the plan, in every load: so the parent's own value of it has to stand there too, where its engine has one)
    builds = dict(parent=dict(path=M["build"], set=" ".join(f"{k}={v}" for k, v in ({k: M["parent"]["env"][k] for k in sorted(touched) if k in M["parent"]["env"]} | pairs("round2/parent.set") | dict(FNX_REPLIES_CONFIRM="1")).items()), config=M["parent"]["keys"])); answers = {}
    for n in M["names"]:
        one, (state, why) = said["sets"][n], two[n]; good = one["state"] == state == "passed"; builds[n] = dict(path=M["build"], set=" ".join(f"{k}={v}" for k, v in M["sets"][n].items()), config=M["cfg"][n]); answers[n] = f"answers-{n}.json"
        (to / answers[n]).write_text(json.dumps(dict(sfnx=M["sfnx"][:16], state="passed" if good else "FAILED", frozen=M["seal"], words=dict(one, runs=[attempts(f"answers:{w}")[-1]["run"] for w in M["loads"]]), mixed=dict(state=state, why=why, run=attempts(f"mixed:{n}")[-1]["run"])), indent=1)); print(f"{n}: answers {'passed' if good else 'FAILED'} (the model's own words: {one['state']}; mixed streams: {state})")
    (to / "plan.json").write_text(json.dumps(dict(kind="score", sets={s: dict(run=str(d.resolve()), script=str(at / script[s]), replies=str(at / reply[s])) for s, d in runs.items()}, decides="two", client=str(at / "round2/bench"),
                                          cards=(Path("runs") / runs["one"].name / "cards.txt").read_text().strip(), builds=builds, loads=2, more=1, calibration=str(at / "round2/cal-real/calibration.json"), answers=answers), indent=1))
    if x := subprocess.run([sys.executable, "-B", str(SERVE / "script_score.py"), "plan", str(to / "plan.json"), str(to / "manifest.json")]).returncode: raise Stop(f"script_score.py plan: {x}")
    new = order_lines(); q = Path("chain-after.txt"); L = q.read_text().split("\n"); i = next((i for i, l in enumerate(L) if " | " in l and not l.startswith("#")), len(L)); L[i:i] = new
    (to / "order.txt").write_text("\n".join(new) + "\n"); q.with_suffix(".new").write_text("\n".join(L)); os.replace(q.with_suffix(".new"), q); print("\n".join(new)); return 0


def order_lines(): return [f"fin-{i:02d} | bash {LAB}/fixed_final.sh play {s} {w} {n}" for i, (s, w, n) in enumerate(order(manifest()), 1)]


def number(s, who, n): return next((k for k, v in manifest()["loads"].items() if (v["set"], v["who"], str(v["n"])) == (s, who, str(n))), None) or stop(f"no such load: {s} {who} {n}")


def laps(M, say=print):   # behind its piece an agent plays the same turns over and over until the slowest is through. A build that cut its lanes back more cheaply, or dearer, would give the slow ones another load beside them: did everybody read the same again? -> what differs
    rows, bad = {}, []
    for k, v in M["loads"].items():
        A = [a for a in attempts(f"load:{k}") if not a["given_up"]]
        if A: rows[v["set"], v["who"], v["n"]] = {(x["phase"], x["who"], x["k"], x["lap"]): x["new"] for x in map(json.loads, sorted((Path("runs") / A[-1]["run"]).glob("*.k.jsonl"))[0].read_text().splitlines()) if x.get("kind") == "behind"}
    more = lambda a, b: a > MORE * b and a - b > FEW
    for (s, w, n), R in rows.items():
        for p in ("four", "six", "two"):
            again_ = {x: t for x, t in R.items() if x[0] == p and x[3]}; first = sum(R[x[0], x[1], x[2], 0] for x in again_); where = f"{s}, {p} agents, {w} {n}"
            if again_: say(f"laps, {where}: {len(again_)} turns repeated, the most by one agent {max(x[3] for x in again_)} times round; {sum(again_.values())} tokens read again, {first} the first time")
            for x, t in again_.items():
                if more(t, R[x[0], x[1], x[2], 0]): bad.append(f"{where}: {x[1]}'s turn {x[2]} read {t} tokens in lap {x[3]}, {R[x[0], x[1], x[2], 0]} the first time")
            for (s2, w2, n2), P in rows.items():   # against each of the parent's loads, over the repeated turns that both have
                if (s2, w2) == (s, "parent") and w != "parent" and (both := [x for x in again_ if x in P]) and (more(a := sum(R[x] for x in both), b := sum(P[x] for x in both)) or more(b, a)): bad.append(f"{where}: {a} tokens read again in {len(both)} repeated turns, the parent {n2} read {b}")
    return bad


def score():
    F = frozen(); by_hand(); f = here() / "manifest.json"; M = manifest(); found = {k: [] for k in M["loads"]}; bad = []
    for d in Path("runs").glob("*/client.txt"):
        for k in set(re.findall(r"--load[ =](\S+)", d.read_text())) & set(found): found[k].append(d.parent.name)
    for k, v in M["loads"].items():
        A = attempts(f"load:{k}"); what = f"load {k} ({v['set']} {v['who']} {v['n']})"; known = Counter(found[k])
        for i, a in enumerate(A, 1):
            seen = a["run"] in known; known[a["run"]] -= seen
            if a["given_up"]:
                if not seen: print(f"{what}, attempt {i}: the engine was never asked ({a['run'] or 'no folder'}, exit code {a['rc']}): {a['given_up']}")   # the sealed scoring has never heard of it, so it is said here
            elif not a["ended"]: bad.append(f"{what}, attempt {i}: it has not ended, or nobody knows how")
            elif not seen: bad.append(f"{what}, attempt {i}: it ended before its number reached the run, and nobody has given it up in writing")
            elif a["cpus"] != F["cpus"]: bad.append(f"{what}, attempt {i}: its client had other CPUs than the frozen ones: {a['cpus'] or 'nobody saw which'}")
            elif a["rc"]: bad.append(f"{what}, attempt {i}: it ended with {a['rc']}, whatever its folder says, and nobody has given it up in writing")
        bad += [f"{what}: {r} has its number, but the journal doesn't know it" for r, n in known.items() if r and n > 0]
    if bad: print("NO ORDER, attempts that nobody has accounted for:", *bad, HAND, sep="\n  "); return 3
    differ_ = evidence(laps, M); holds = next((e for e in journal(here()) if e["event"] == "holds" and e["what"] == "laps" and e["run"] == M["seal"]), None)
    if differ_: print("LAPS DIFFER:", *differ_, sep="\n  ")
    if differ_ and not holds: print("NO ORDER YET: polly decides first whether these loads count (and then: fixed_final.sh entry laps WHY holds)"); return 6
    sys.stdout.flush(); return subprocess.run([sys.executable, "-B", str(SERVE / "script_score.py"), "score", str(f), *sorted(f"runs/{r}" for v in found.values() for r in v)]).returncode


def lines(M):
    out = ["fin-answers | bash {0}/fixed_final.sh answers common", *(f"fin-answers-{n} | bash {{0}}/fixed_final.sh answers {n}" for n in M["alone"]), *(f"fin-mixed-{n} | bash {{0}}/fixed_final.sh mixed {n}" for n in M["names"]), "fin-record-one | bash {0}/fixed_final.sh record one", "fin-record-two | bash {0}/fixed_final.sh record two", "fin-plan | bash {0}/fixed_final.sh plan"]
    return "\n".join(x.format(LAB) for x in out)


def more():   # the third loads that the first look asks for (script_score.py writes it down): one set forwards, the other back
    f = here() / "first-look.json"; L = json.loads(f.read_text()) if f.is_file() else stop("no first look asks for more loads"); M = manifest()
    if L["manifest"] != M["seal"]: raise Stop("first-look.json belongs to another manifest")
    who = [n for n in M["builds"] if n in L["named"]]; a, b = M["sets"]; return "\n".join(f"fin-more-{i} | bash {LAB}/fixed_final.sh play {s} {w} 3" for i, (s, w) in enumerate([(a, w) for w in who] + [(b, w) for w in reversed(who)], 1))


def entry(what, why, how="", rc="", run=""):
    if not why.strip(): raise Stop("an entry needs a reason")
    if how == "ended":
        M = frozen(look=False); A = attempts(what) or stop(f"{what} hasn't begun")
        if A[-1]["ended"] or A[-1]["given_up"]: raise Stop(f"the last attempt at {what} has an end already")
        if run != "-" and (not run.endswith(name(what, M)) or not (Path("runs") / run).is_dir() or started(Path("runs") / run) < A[-1]["at"]): raise Stop(f"{run} is no run of this attempt (none at all: -)")
        note(event="ends", what=what, rc=int(rc), run=None if run == "-" else run, by_hand=why)
    elif how == "past":
        if rc not in unknown(what, frozen(look=False)): raise Stop(f"{rc or 'which run?'}: the journal knows it, or it is no run of {what}")
        note(event="past", what=what, run=rc, by_hand=why)
    elif how == "holds" and what == "laps": note(event="holds", what=what, run=manifest()["seal"], by_hand=why, why=why)
    elif how == "holds":
        if what != "answers" or not (A := attempts("answers:common")) or not A[-1]["run"]: raise Stop("holds: of the last common load of check 1 (WHAT: answers)")
        note(event="holds", what=what, run=A[-1]["run"], by_hand=why, why=why)
    elif how: raise Stop(f"{how}? ended RC RUN, past RUN, or holds")
    else: note(event="note", what=what, by_hand=why)
    by_hand()


def by_hand():   # what is in the journal because somebody put it there: said wherever something is decided
    for e in journal(here()):
        if "by_hand" in e: print(f"BY HAND, {e['time']}, {e['what']}: {e['by_hand']}" + (f" [ended with {e['rc']}, {e['run'] or 'no folder'}]" if e["event"] == "ends" else f" [holds for {e['run']}]" if e["event"] == "holds" else f" [{e['run']} doesn't count]" if e["event"] == "past" else ""))


def status():
    by_hand()
    for w in dict.fromkeys(e["what"] for e in journal(here())):
        for i, a in enumerate(attempts(w), 1): print(f"{w} {i}: " + (f"given up: {a['given_up']}; " if a["given_up"] else "") + (f"ended with {a['rc']}, {a['run'] or 'no folder'}" if a["ended"] else "begun, not ended"))


def main(a):
    step, rest = a[0] if a else "", a[1:]
    if step == "freeze": return freeze(" ".join(rest))
    if step == "lines": return print(lines(frozen()))
    if step == "begin": return begin(*rest)
    if step == "end": return end(*rest)
    if step == "again": return again(rest[0], " ".join(rest[1:]))
    if step == "name": return print(name(rest[0], frozen()).lstrip("-"))
    if step == "build": return print(frozen()["build"])
    if step == "result": return result(*rest)
    if step == "plan": return plan()
    if step == "number": return print(number(*rest))
    if step == "score": return score() if not rest else stop("score takes no folders: it knows its loads from the journal")
    if step == "cpus": return print(frozen()["cpus"])
    if step == "more": return print(more())
    if step == "order": return print("\n".join(order_lines()))
    if step == "recording": return print(*TASKS[rest[0]][:2])
    if step == "entry": return entry(*rest)
    if step == "status": return status()
    raise Stop(__doc__)


if __name__ == "__main__":
    try: sys.exit(main(sys.argv[1:]))
    except J.NotMeasured as e: print(f"NOT MEASURED: {e}"); sys.exit(3)
    except Exception as e: print(f"STOPPED, nothing was decided: {type(e).__name__}: {e}. {HAND}"); sys.exit(5)
