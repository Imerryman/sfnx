"""The card check of FNX_DS41_WIN_GLUE: eight cards, one load, the switch off and on by turns. See README.md for what it asks and the rules, which were written before any run.

card.py check|fault|preflight ENGINE PROFILE WORDS OUT   (WORDS: make_words.py's file. BUILD: the folder the engine starts in)
preflight: all of it but the engine's start, with no card: the files, the words, the container and the program's libraries.
What this prints is a candidate: the host's script makes a PASS of it once the engine has ended cleanly and its container is gone."""
import hashlib
import json
import math
import os
import queue
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

FIXED, SERVED = "5", "-1"   # FNX_BATCH_FIXED: every draft there is, or the planner's choice as it is served
CASES = {"2": (2, 300, FIXED), "4": (4, 300, FIXED), "6": (6, 300, FIXED), "4-read": (4, 450, FIXED), "4-served": (4, 300, SERVED)}   # writers, the words of each that are given, the plan
READS, READ_WORDS = (300, 1100), 3      # new tokens of the two prompts beside the four, and the words of their replies
PAIRS, LEAST_PAIRS = 5, 4
FREE_WORDS = 160
AHEAD_ROWS, PENALTY_ROWS = 200, 100     # rows whose best words have to be compared to the bit, and how many of them with penalties
PENALTIES = " penalty_repeat=1.1 penalty_freq=0.3 penalty_present=0.2"
LOAD_S, LAST_ROUND_S, QUIT_S = 230, 405, 40   # for the load; no new round later than so long after the start; for the engine's own end
SWITCH = "FNX_DS41_WIN_GLUE"
STALL_S = (20, 45)               # from the last word to the end of an engine whose launch stands still: the draft's 30 s
T95 = {3: 3.182, 4: 2.776}       # two-sided 95%, by degrees of freedom
GAIN, NO_LOSS, SERVED_LOSS, READ_LOSS, SCATTER = -1.0, 0.5, 1.0, 5.0, 1.5   # per cent; README.md


def key(ids):
    h = 0xcbf29ce484222325
    for t in ids:
        for b in int(t).to_bytes(4, "little"):
            h = ((h ^ b) * 0x100000001b3) & 0xffffffffffffffff
    return f"{h:016x}"


class Engine:
    def __init__(self, command, env, cwd, log):
        self.log = open(log, "w", buffering=1)
        self.p = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd, env=env, text=True)
        self.lines, self.windows, self.number = queue.Queue(), [], 0

        def out():
            for line in self.p.stdout:
                self.lines.put((time.monotonic(), line.rstrip()))
            self.lines.put((time.monotonic(), None))

        def err():
            for line in self.p.stderr:
                if line.startswith("LABW "):
                    self.windows.append([float(x) for x in line.split()[1:]])
                self.log.write(line)
        for t in (out, err):
            threading.Thread(target=t, daemon=True).start()

    def say(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def take(self, until):
        try:
            at, line = self.lines.get(timeout=max(0.0, until - time.monotonic()))
        except queue.Empty:
            raise RuntimeError("the engine said nothing in time") from None
        if line is None or line.startswith("ERR"):
            raise RuntimeError(f"the engine: {line}")
        return at, line

    def lab(self, line, limit=10):
        self.say(line)
        until = time.monotonic() + limit
        while True:
            fields = self.take(until)[1].split()
            if fields and fields[0] == line.split()[0]:
                return list(map(int, fields[1:]))

    def ask(self, slot, words, ids, seed, more=""):
        self.number += 1
        self.say(f"BGEN {slot} {words} temperature=1.0 top_p=1.0{more} seed={seed} ckpt=0 number={self.number} " + ",".join(map(str, ids)))
        return self.number

    def close(self):
        """Its own end after QUIT, and nothing else, is a clean one: -> its exit code, None if it had to be killed"""
        try:
            self.say("QUIT")
            return self.p.wait(QUIT_S)
        except (OSError, subprocess.TimeoutExpired):
            self.p.kill()
            self.p.wait()
            return None


def together(engine, prompts, words, reads=(), more=None, limit=30):
    """All prompts at once, a slot each, and beside them, once all write, the reads one behind the other in the next slot. -> all of it as it came"""
    slot_of, got, ends, begun, took = {}, {}, {}, None, []
    del engine.windows[:]
    for slot, ids in enumerate(prompts):
        slot_of[engine.ask(slot, words, ids, 700 + slot, (more or {}).get(slot, ""))] = slot
        got[slot] = []
    left, reading, until = list(reads), None, time.monotonic() + limit
    while len(ends) < len(prompts) or reading or (begun and left):
        at, line = engine.take(until)
        number = re.search(r" #(\d+)$", line)
        kind, fields = line.split()[0] if line else "", line.split()
        if kind not in ("T", "BT", "BDONE") or not number:
            continue
        number = int(number[1])
        if reading and number == reading["number"]:
            if kind == "BDONE":
                took.append(dict(asked=reading["asked"], words=reading["words"], at=reading["at"], ended=at, end=fields[3]))
                reading = None
            else:
                reading["words"].append(int(fields[1 if kind == "T" else 2]))
                reading["at"].append(at)
        elif number in slot_of:
            slot = slot_of[number]
            if kind == "BDONE":
                ends[slot] = dict(at=at, end=fields[3], count=int(fields[2]), accepted=int(fields[5]), offered=int(fields[6]), rounds=int(fields[7]))
            else:
                got[slot].append((at, int(fields[1 if kind == "T" else 2])))
        if begun is None and all(len(g) >= 8 for g in got.values()):
            begun = at
        if begun and left and not reading and not ends:
            reading = dict(number=engine.ask(len(prompts), READ_WORDS, left.pop(0), 7), asked=time.monotonic(), words=[], at=[])
        elif left and ends:
            break   # (sound() says what is missing)
    while len(ends) < len(prompts):   # (nothing is left on its way for the next one)
        at, line = engine.take(until)
        number = re.search(r" #(\d+)$", line)
        if line.startswith("BDONE") and number and int(number[1]) in slot_of:
            ends[slot_of[int(number[1])]] = dict(at=at, end=line.split()[3], count=int(line.split()[2]), accepted=0, offered=0, rounds=0)
    gaps = [b[5] - a[6] for a, b in zip(engine.windows, engine.windows[1:]) if b[0] == a[0] + 1 and 0 < b[5] - a[6] < 15]
    return dict(got=got, ends=ends, reads=took, begun=begun, gaps=gaps, windows=len(engine.windows))


def measured(raw, given, read_words):
    """A timed pass as it may be counted: -> what goes into the record, and all that is wrong with it. Nothing missing is made up for"""
    got, ends, wrong = raw["got"], raw["ends"], []
    for slot, words in enumerate(given):
        have = [t for _, t in got.get(slot, [])]
        if have != words:
            at = next((i for i, (a, b) in enumerate(zip(have, words)) if a != b), min(len(have), len(words)))
            wrong.append(f"writer {slot}: {len(have)} words of {len(words)}, another one at {at}")
        end = ends.get(slot)
        if not end or end["end"] != "length" or end["count"] != len(words):
            wrong.append(f"writer {slot}: ended as {end and (end['end'], end['count'])}")
    start = end = 0.0
    if not wrong:
        start, end = max(g[7][0] for g in got.values()), min(g[-1][0] for g in got.values())
    wrote = sum(start < at <= end for g in got.values() for at, _ in g)
    ms = 1e3 * (end - start) / wrote if wrote else math.nan
    if not (math.isfinite(ms) and ms > 0 and end - start > 0.02):
        wrong.append("no time in which all of them write")
    if len(raw["reads"]) != len(read_words):
        wrong.append(f"{len(raw['reads'])} reads of {len(read_words)}")
    took = []
    for i, (r, words) in enumerate(zip(raw["reads"], read_words)):
        if r["words"] != words or r["end"] != "length" or len(r["at"]) != len(words):
            wrong.append(f"read {i}: {len(r['words'])} words, not its {len(words)}, ended as {r['end']}")
            continue
        took.append(1e3 * (r["at"][0] - r["asked"]))
        if not (math.isfinite(took[-1]) and took[-1] > 0):
            wrong.append(f"read {i}: {took[-1]} ms")
        if not raw["begun"] or r["asked"] < raw["begun"] or r["ended"] > end:
            wrong.append(f"read {i} is not beside all of the writers")
    gap = statistics.median(raw["gaps"]) if raw["gaps"] else None
    if gap is None:
        wrong.append("no window's times")
    return dict(ms_a_word=ms, wrote=wrote, span_s=end - start, reads_ms=took, gap_ms=gap, windows=raw["windows"], drafts=[[e["accepted"], e["offered"], e["rounds"]] for _, e in sorted(ends.items())], wrong=wrong)


def change(rows, field):
    """On against off, pair by pair, in per cent: the mean and half of its 95% interval"""
    d = [100 * math.log(p["on"][field] / p["off"][field]) for p in rows]
    return statistics.mean(d), T95[len(d) - 1] * statistics.stdev(d) / math.sqrt(len(d))


def verdict(same, repeat_same, top, pairs):
    """-> PASS, FAIL or INCONCLUSIVE, and the lines behind it. top: rows whose best words came with their window, those compared to the bit, those of them with penalties, and in the arm with the switch on rows sent for the old way"""
    said, bad, unsure = [], [], []
    if not repeat_same:
        unsure.append("off alone did not write the same words twice")
    elif not same:
        bad.append("other words with the switch on, at a fixed plan")
    said.append(f"free words at fixed seeds and a fixed plan: off again {'the same' if repeat_same else 'OTHERS'}, on {'the same' if same else 'OTHERS'}")
    ahead, compared, penalised, legacy = top
    said.append(f"best words that came with their window: {ahead} rows; {compared} compared with the old way over the untouched logits, the same bits, {penalised} of them with penalties; {legacy} rows sent for the old way")
    if compared < AHEAD_ROWS or penalised < PENALTY_ROWS or compared != ahead:
        unsure.append(f"{compared} of {ahead} rows compared ({AHEAD_ROWS} asked), {penalised} with penalties ({PENALTY_ROWS} asked)")
    if legacy:
        bad.append(f"{legacy} rows were sent for the old way with the switch on")
    for case in CASES:
        rows = pairs.get(case, [])[:PAIRS]
        faults = [f"{case}: {w}" for p in rows for a in ("off", "on") for w in ((p.get(a) or {}).get("wrong", ["a pass is missing"]))]
        if faults:
            unsure += faults[:3]
            continue
        if len(rows) < LEAST_PAIRS:
            unsure.append(f"{case}: {len(rows)} pairs of {LEAST_PAIRS}")
            continue
        mean, half = change(rows, "ms_a_word")
        off = [p["off"]["ms_a_word"] for p in rows]
        scatter = 100 * statistics.stdev(off) / statistics.mean(off)
        gaps = [statistics.median(p[a]["gap_ms"] for p in rows) for a in ("off", "on")]
        said.append(f"{case} writers: {statistics.mean(off):.3f} ms a word off, {statistics.mean(p['on']['ms_a_word'] for p in rows):.3f} on: {mean:+.2f}% +- {half:.2f} ({len(rows)} pairs, off scatters {scatter:.2f}%); "
                    f"last stage's gap {gaps[0]:.2f} -> {gaps[1]:.2f} ms")
        if scatter > SCATTER * (2 if case == "4-served" else 1):
            unsure.append(f"{case}: off scatters by {scatter:.2f}%")
        if case in ("4", "6"):
            if mean + half >= 0 and mean <= GAIN:
                unsure.append(f"{case}: the gain is within the scatter")
            elif mean > GAIN:
                bad.append(f"{case}: {mean:+.2f}%, {GAIN}% was asked")
        elif mean > (SERVED_LOSS if case == "4-served" else NO_LOSS):
            bad.append(f"{case}: {mean:+.2f}% longer")
        if case == "4-read":
            if any(len(p[a]["reads_ms"]) != len(READS) for p in rows for a in ("off", "on")):
                unsure.append("4-read: a read is missing")
                continue
            reads = [{a: {"r": sum(p[a]["reads_ms"])} for a in ("off", "on")} for p in rows]
            rmean, rhalf = change(reads, "r")
            said.append(f"the two reads beside four writers: {statistics.mean(r['off']['r'] for r in reads):.0f} ms off, {statistics.mean(r['on']['r'] for r in reads):.0f} on: {rmean:+.2f}% +- {rhalf:.2f}")
            if rmean > READ_LOSS:
                bad.append(f"the reads take {rmean:+.2f}% longer")
    word = "FAIL" if bad else "INCONCLUSIVE" if unsure else "PASS"
    return word, said + [f"{'FAIL' if x in bad else 'INCONCLUSIVE'}: {x}" for x in bad + unsure]


def load(engine):
    began = time.monotonic()
    while engine.take(began + LOAD_S)[1].split()[:1] != ["INFO"]:
        pass
    print(f"loaded in {time.monotonic() - began:.0f} s", flush=True)
    return began


def run(engine, words, out):
    began = load(engine)
    engine.lab("LABHOLD")
    record = open(out / "passes.jsonl", "w", buffering=1)

    def arm(on, plan=FIXED):
        engine.lab(f"LABSET FNX_BATCH_FIXED {plan}")
        engine.lab(f"LABSET {SWITCH} {int(on)}")

    def free(n, more=None):
        raw = together(engine, words["short"][:n], FREE_WORDS, more=more)
        if any(raw["ends"][s]["end"] not in ("length", "stop") or raw["ends"][s]["count"] != len(raw["got"][s]) or not raw["got"][s] for s in range(n)):
            raise RuntimeError("a free reply is not whole")
        return [[t for _, t in raw["got"][s]] for s in range(n)]

    # 1. The same words? Short prompts go through windows, so that nothing of them hangs on what else is on the cards. Some of them with penalties
    more, texts = {1: PENALTIES, 3: PENALTIES}, {}
    for n in (4, 6):
        for name, on in (("off", 0), ("on", 1), ("again", 0)):
            arm(on)
            texts[n, name] = free(n, more)
    same = all(texts[n, "off"] == texts[n, "on"] for n in (4, 6))
    repeat_same = all(texts[n, "off"] == texts[n, "again"] for n in (4, 6))
    # 2. The same bits? Every row's best words once more, the old way, over a copy of the logits made before the penalties
    engine.lab("LABSET FNX_LAB_TOP_TWICE 1")
    arm(1)
    before = engine.lab("LABTOP")
    free(4, more)
    top = [b - a for a, b in zip(before, engine.lab("LABTOP"))]
    engine.lab("LABSET FNX_LAB_TOP_TWICE 0")
    print(f"free words: {'same' if same else 'OTHER'}, off again {'same' if repeat_same else 'OTHER'}; rows ahead, compared, with penalties, the old way: {top}", flush=True)
    # 3. The time, with the words given
    given = {}
    for case, (n, count, _) in CASES.items():
        for w in words["writers"][:n]:
            given[key([*w["prompt"], 1000 + count])] = w["words"][:count]
    prompts = {case: [[*w["prompt"], 1000 + count] for w in words["writers"][:n]] for case, (n, count, _) in CASES.items()}   # (a prompt has one reply)

    def reads(k):   # a token of its own in front: none of it is there already
        return [[0, 2000 + 10 * k + i, *words["read"][: n - 2]] for i, n in enumerate(READS)]

    def reply(k, i):   # and words of its own, so that no other read's pass for them
        return [3000 + 10 * k + i, 1000, 1001][:READ_WORDS]
    for k in range(2 * PAIRS + 1):
        for i, r in enumerate(reads(k)):
            given[key(r)] = reply(k, i)
    path = out / "replies.txt"
    path.write_text("".join(f"{k} {len(v)} length {','.join(map(str, v))}\n" for k, v in given.items()))
    engine.lab(f"LABGIVE {path}")
    pairs, count = {c: [] for c in CASES}, 0
    for k in range(PAIRS + 1):   # (the first round is not counted: the graphs, and what the cards' caches hold)
        if k and time.monotonic() - began > LAST_ROUND_S:
            print(f"no time for round {k}", flush=True)
            break
        for case, (n, many, plan) in CASES.items():
            pair = {}
            for on in ((1,) if not k else (0, 1) if k % 2 else (1, 0)):
                arm(on, plan)
                at = 0 if not k else 2 * k - 1 + on
                beside = case == "4-read"
                got = measured(together(engine, prompts[case], many, reads(at) if beside else ()), [w["words"][:many] for w in words["writers"][:n]], [reply(at, i) for i in range(len(READS))] if beside else [])
                pair["on" if on else "off"] = got
                record.write(json.dumps(dict(round=k, case=case, on=on, **got)) + "\n")
                if got["wrong"]:
                    print(f"round {k}, {case}, {'on' if on else 'off'}: {'; '.join(got['wrong'])}", flush=True)
            if k:
                pairs[case].append(pair)
        count = k
    path.unlink()   # (somebody's words)
    word, said = verdict(same, repeat_same, top, pairs)
    print("\n".join([*said, f"{count} rounds, {time.monotonic() - began:.0f} s with the load"]), flush=True)
    return word


def fault(engine, words, kind):
    """Four writers, a prompt that is read beside them, and the launch of a window behind a draft that fails half way (throw) or never comes back (stall). -> PASS once the engine has said so, given nothing out behind it and ended by
    itself, in time: at once, or by the draft's own 30 s"""
    load(engine)
    engine.lab("LABHOLD")
    engine.lab("LABSET FNX_BATCH_FIXED 5")
    engine.lab(f"LABSET {SWITCH} 1")
    engine.lab(f"LABFAULT {kind} 20")
    for slot in range(4):
        engine.ask(slot, 2000, words["short"][slot], 700 + slot)
    heard, reads, last, failed, until, wrong = {}, 0, None, False, time.monotonic() + 60, []
    while True:
        try:
            at, line = engine.lines.get(timeout=max(0.0, until - time.monotonic()))
        except queue.Empty:
            wrong.append("the engine goes on, or stands still, and nobody ends it")
            break
        if line is None:
            break
        failed = failed or line.startswith("ERR")
        if line.startswith("BT "):
            if failed:
                wrong.append("a word behind the failure")
            slot = int(line.split()[1])
            heard[slot] = heard.get(slot, 0) + 1
            last = at
            if slot < 4 and all(heard.get(s, 0) >= 8 for s in range(4)) and not reads:
                reads = 1
                engine.ask(4, 200, [0, 2000, *words["read"][:1100]], 7)
        elif line.startswith("ERR") and kind == "stall":
            wrong.append(f"another end: {line}")
    closed = time.monotonic()
    try:
        code = engine.p.wait(5)
    except subprocess.TimeoutExpired:
        code = None
    engine.log.flush()
    log = Path(engine.log.name).read_text(errors="replace")
    began = re.search(r"^LABFAULT now: (\w+), window (\d+) on card \d+, a prompt is read: (\d)", log, re.M)
    if not began or began[1] != kind or began[3] != "1":
        wrong.append("the fault did not happen beside a prompt that is read")
    want = "could not be queued behind the draft: LABFAULT: graph launch refused" if kind == "throw" else "could not be queued behind the draft in time"
    if want not in log:
        wrong.append(f"the engine did not say why: {want!r}")
    if code != 1:
        wrong.append(f"exit code {code}, not 1")
    took = closed - (last or closed)
    if not last or not (took < 15 if kind == "throw" else STALL_S[0] < took < STALL_S[1]):
        wrong.append(f"{took:.1f} s from the last word to the end")
    print(f"{kind}: the engine ended {took:.1f} s after its last word, exit code {code}" + "".join(f"\n{kind} WRONG: {w}" for w in wrong), flush=True)
    return "FAIL" if wrong else "PASS"


def model_files(build, args, env, listed):
    """The files that the engine is going to read, held to the list of the served ones (q2-files.json): -> their paths. A split file's name counts seven parts, and the served model is six of them: the seventh is an Engram table,
    which comes from another file. The engine takes every part that is there, so one that is not on the list counts as wrong as well"""
    first, wrong = Path(build, args[args.index("--native") + 1]), []
    split = re.fullmatch(r"(.*-)\d{5}(-of-(\d{5})\.gguf)", first.name)
    there = {n for i in range(1, int(split[3]) + 1) if (first.parent / (n := f"{split[1]}{i:05d}{split[2]}")).exists()} if split else {first.name}
    if first.name != min(listed["shards"]):
        wrong.append(f"--native is {first.name}, the list begins with {min(listed['shards'])}")
    wrong += [f"{n} is there and not on the list" for n in sorted(there - set(listed["shards"]))]
    paths = [(first.parent / n, size) for n, size in sorted(listed["shards"].items())]
    beside = [Path(build, n) for n in [*env.get("FNX_DS41_ENGRAM", "").split(","), env.get("FNX_DSPARK", "")] if n]
    if sorted(p.name for p in beside) != sorted(listed["beside"]):
        wrong.append(f"the settings name {sorted(p.name for p in beside)} beside the model, the list {sorted(listed['beside'])}")
    paths += [(p, listed["beside"].get(p.name)) for p in beside]
    for p, size in paths:
        if not p.is_file():
            wrong.append(f"{p} is missing")
        elif p.stat().st_size != size:
            wrong.append(f"{p}: {p.stat().st_size} bytes, not {size}")
        else:
            with open(p, "rb") as f:
                if f.read(4) != b"GGUF":
                    wrong.append(f"{p} is no GGUF")
    if wrong:
        raise SystemExit("the model's files are not the served ones:\n  " + "\n  ".join(wrong))
    return [p for p, _ in paths]


def identity(profile, args, env, words, exe, listed):
    """What ran: the settings as the engine had them, the words, and each model file by its size and the first and last 4 MiB of it"""
    def ends(path):
        h, size = hashlib.sha256(), os.path.getsize(path)
        with open(path, "rb") as f:
            h.update(f.read(4 << 20))
            f.seek(max(0, size - (4 << 20)))
            h.update(f.read(4 << 20))
        return dict(path=str(path), bytes=size, ends_sha256=h.hexdigest())

    def whole(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while block := f.read(1 << 20):
                h.update(block)
        return h.hexdigest()
    build, routes = Path(os.environ.get("BUILD", ".")), env.get("FNX_EXPERT_ROUTES")
    return dict(args=args, env={k: v for k, v in sorted(env.items()) if k.startswith(("FNX_", "CUDA", "SFNX"))}, profile_sha256=whole(profile), words_sha256=whole(words), engine_sha256=whole(exe),
                models=[ends(p) for p in model_files(build, args, env, listed)], routes_sha256=whole(build / routes) if routes else None)


def words_fit(words):
    """The fixture has all that the parts ask of it"""
    most = max(n for n, *_ in CASES.values())
    need = max(count for _, count, _ in CASES.values())
    if len(words["short"]) < most or any(not 2 <= len(p) < 32 for p in words["short"]) or len(words["writers"]) < most or len(words["read"]) < max(READS) - 2:
        raise SystemExit("words: too few prompts, or a short one that would be read in bulk")
    if any(len(w["words"]) < need or not w["prompt"] or {0, 1} & set(w["words"]) for w in words["writers"]):
        raise SystemExit("words: a writer without all of its words, or with one that ends a reply")


def preflight(env, exe, out):
    """In the run's own container, but for the cards: -> what is wrong"""
    import resource
    wrong = []

    def hold(good, what):
        print(("ok   " if good else "BAD  ") + what, flush=True)
        if not good:
            wrong.append(what)
    cards = [str(p) for p in Path("/dev").glob("nvidia*")]
    hold(not cards, f"no card is in here {cards or ''}")
    hold(resource.getrlimit(resource.RLIMIT_MEMLOCK)[0] == resource.RLIM_INFINITY, "memory may be page-locked without a limit")
    for folder in ("/tmp", str(out)):
        probe = Path(folder, "probe")
        try:
            probe.write_text("x")
            probe.unlink()
            hold(True, f"{folder} can be written")
        except OSError as e:
            hold(False, f"{folder}: {e}")
    for folder in (os.environ.get("BUILD", "."), str(Path(exe).parent)):
        hold(not os.access(folder, os.W_OK), f"{folder} is read-only")
    libs = env["LD_LIBRARY_PATH"].split(":")
    hold(all(Path(p).is_dir() for p in libs), f"the profile's library folders are there: {libs}")
    said = subprocess.run(["ldd", exe], env=env, capture_output=True, text=True).stdout
    missing = [x.split()[0] for x in said.splitlines() if "not found" in x]
    hold(said and missing in ([], ["libcuda.so.1"]), f"{len(said.splitlines())} libraries, not found: {missing} (libcuda.so.1 comes with the cards)")
    stub = Path("/usr/local/cuda/lib64/stubs/libcuda.so")   # (the toolkit's stand-in for the driver: it reaches no card)
    if missing and stub.exists():
        Path("/tmp/stub").mkdir(exist_ok=True)
        Path("/tmp/stub/libcuda.so.1").symlink_to(stub)
        env = {**env, "LD_LIBRARY_PATH": env["LD_LIBRARY_PATH"] + ":/tmp/stub"}
    got = subprocess.run([exe, "--no-such-option"], env=env, capture_output=True, text=True, timeout=30)
    hold(got.returncode == 2 and "unknown argument" in got.stderr, f"the engine starts and refuses an unknown option: exit {got.returncode}, {got.stderr.strip()[-60:]}")
    return wrong


def main():
    mode, exe, profile, fixture, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
    settings, words = json.loads(profile.read_text()), json.loads(fixture.read_text())
    env = {**os.environ, **settings["env"], "FNX_BLOCK_CONF": "0.6", "FNX_DS41_VISION_DRAFTS": "1", "FNX_DS41_VISION_BULK": "1", "FNX_DS41_VISION_RESUME_BULK": "1", "FNX_DS41_VISION_RESERVE_MIB": "2560",
           "FNX_DS41_BUSY": "1", SWITCH: "0", "LD_LIBRARY_PATH": ":".join(settings["lib_dirs"])}   # (as it is served)
    args = [*(a for a in settings["args"] if a != "--vision"), "--vision"]
    listed = json.loads(Path(os.environ.get("CARD_FILES", Path(__file__).with_name("q2-files.json"))).read_text())
    words_fit(words)
    began = time.monotonic()
    what = identity(profile, args, env, fixture, exe, listed)
    (out / "identity.json").write_text(json.dumps(what, indent=1))
    print(f"{len(what['models'])} model files are the served ones, by name and size; their ends read in {time.monotonic() - began:.1f} s", flush=True)
    if mode == "preflight":
        for f in what["models"]:
            print(f"     {f['bytes']:>12} {f['ends_sha256'][:16]} {f['path']}")
        word = "FAIL" if preflight(env, exe, out) else "PASS"
        (out / "candidate.txt").write_text(word + "\n")
        return int(word != "PASS")
    lines, words_of = [], {}
    for kind in ("throw", "stall") if mode == "fault" else (mode,):
        engine = Engine([exe, "--serve", *args], env, os.environ.get("BUILD", "."), out / f"engine-{kind}.log")
        try:
            word = fault(engine, words, kind) if mode == "fault" else run(engine, words, out)
        except Exception:
            engine.p.kill()
            raise
        if mode == "check":
            code = engine.close()
            lines.append(f"the engine's own end: exit code {code}")
            if code != 0:
                word = "INCONCLUSIVE" if word == "PASS" else word
        elif engine.p.poll() is None:
            engine.p.kill()
            word = "FAIL"
        words_of[kind] = word
    word = next((w for w in ("FAIL", "INCONCLUSIVE") if w in words_of.values()), "PASS")
    lines.append(f"CANDIDATE {mode} {word}")
    print("\n".join(lines), flush=True)
    (out / "candidate.txt").write_text(word + "\n")
    return {"PASS": 0, "FAIL": 1}.get(word, 3)


if __name__ == "__main__":
    sys.exit(main())
