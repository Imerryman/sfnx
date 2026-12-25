"""Do streams that share the engine get each other's words, scores or drafts? python3 serve/ds41/mixed.py LABEL (mixed.sh, on the cards; about 12 minutes with the load)

One server with serve/sfnx-ds41-8card.json, but experts stay where they are and no conversation is kept in RAM: then a short prompt is read in the same pieces and computed by the same
experts whoever else is there, and at temperature 0 it has one answer.

  solo    every request of `mix` and `place` by itself.
  lanes   one prompt in all six lanes at once, sixteen times with eight prompts. Then one of them as often again as it takes for every lane to go on alone once: after the first words five of the
          clients leave.
  place   six long streams have all the slots, and a request for one token has to wait for a place. Then one of the six clients leaves, and that place is the waiting one's. Twice.
  mix     eight clients on six slots, 110 requests, every one with a code word of its own: two clients write long answers, and between them come and go short ones, answers of one token, long
          prompts, answers that begin with thinking, tool calls, and clients that leave while their prompt is read or in the middle of the answer. Whoever comes next has the slot at once.

The rule, written down before the first run (24 December 2026):
  - No word of another request in anything that comes out: answers, thinking, tool calls.
  - Every answer equals the one the request has by itself, and what came before a client left is the beginning of it. (Not asked of prompts of 256 tokens and more: beside streams that write
    those are read in other pieces, which adds a row's experts up in another order. Nor of answers with thinking: at its budget a request goes on with a second prompt, which is read from the
    beginning when somebody else has taken its lane.)
  - The request that waited had nothing before the place was free, and then the word it has by itself.
  - The six lanes have the same words, where they read the prompt in the same pieces (a lane that is copied from another one reads the rest by itself), and the shares of their drafts that are accepted lie within 3 points of each other: of each lane by itself, and for all six at once of the first draft
    of each window, with 500 windows a lane at least. (There the 16 rows of a window don't go round: a lane that may offer only its surest drafts has a higher share. And of the 64 windows of one
    answer 2 have their first draft refused: with so few, chance alone takes six lanes more than 3 points apart in 95 of 100 runs.)

Exit 1 when one of them is broken or something was not asked. What was said by whom: /out/LABEL.rows.json."""
import http.client, json, os, random, re, shutil, signal, subprocess, sys, threading, time
from pathlib import Path

out, PROFILE, LANES, CLIENTS, BESIDE, POINTS, ROUNDS, WINDOWS = Path(os.environ.get("OUT", "/out")), "serve/sfnx-ds41-8card.json", 6, 8, 256, 3.0, 16, 500   # BESIDE: the profile's FNX_DS41_BULK_BESIDE_FROM
BIRDS = ("AVOCET BITTERN BUZZARD CURLEW DUNLIN EIDER FIELDFARE GADWALL GANNET GARGANEY GOSHAWK GREBE GUILLEMOT HARRIER HERON HOBBY HOOPOE JACKDAW KESTREL KITTIWAKE KNOT LAPWING LINNET MERLIN "
         "NIGHTJAR NUTHATCH ORIOLE OSPREY OUZEL PETREL PINTAIL PIPIT PLOVER POCHARD PTARMIGAN PUFFIN RAVEN REDSTART REDWING SANDERLING SERIN SHEARWATER SHOVELER SISKIN SKYLARK SNIPE STARLING "
         "STONECHAT SWALLOW SWIFT TEAL TURNSTONE TWITE WAGTAIL WHEATEAR WHIMBREL WIGEON WOODCOCK WRYNECK YELLOWHAMMER").split()


NOTE = [dict(type="function", function=dict(name="write_note", description="Writes a note.", parameters=dict(type="object", required=["title", "text", "number"], properties=dict(
    title=dict(type="string"), text=dict(type="string"), number=dict(type="integer")))))]


def plan(seed=1224):
    """What is asked: dict(id, part, client, kind, word, text, most, leave) and, where it has some, tools and effort."""
    r, asks = random.Random(seed), []
    def add(part, client, name, kind, most, leave=None, **more):
        word = f"{BIRDS[len(asks) % len(BIRDS)]}-{r.randrange(1000, 10000)}"
        text = (f"Your code word is {word}. Write forty numbered lines. In each line write the code word {word}, a colon, and one short fact about the number of that line. Use no other code word, "
                "and write nothing before the first line.")
        if kind == "long prompt":
            text = f"The notes of {word}.\n" + "\n".join(f"{i}. On day {r.randrange(1, 366)} the keeper of {word} counted {r.randrange(10, 9999)} rings and wrote it down." for i in range(r.randrange(90, 260))) + "\n" + text
        if kind == "thinks":
            text = f"Your code word is {word}. Which is the largest prime below {r.randrange(200, 900)}? Name the code word {word} in every step while you think, and in the answer."
        if kind == "tool":
            text = f"Your code word is {word}. Call the tool write_note once, with the title {word}, a text of two sentences that both contain {word}, and the number {r.randrange(10, 9999)}. Say nothing else."
        asks.append(dict(id=name, part=part, client=client, kind=kind, word=word, text=text, most=most, leave=leave, **more))
    for c in range(CLIENTS):
        for n in range(6 if c < 2 else 14):
            # two clients write long answers most of the time; between them the others come and go
            kind = r.choice(("whole", "stream", "stream")) if c < 2 else r.choice(("whole", "whole", "one", "one", "one", "cut", "leaves", "leaves", "leaves at once", "long prompt"))
            most = {"whole": 120, "stream": 400, "one": 1, "long prompt": 60}.get(kind) or r.randrange(8, 110)
            add("mix", c, f"{c}.{n}", kind, most, 0 if kind == "leaves at once" else r.randrange(4, 3 * most) if kind == "leaves" else None)
    for n in range(14):
        c = 2 + n % (CLIENTS - 2)
        add("mix", c, f"{c}.{14 + n // (CLIENTS - 2)}", *(("tool", 200) if n % 2 else ("thinks", 260)), **(dict(tools=NOTE) if n % 2 else dict(effort="low")))
    for k in range(2):
        for i in range(LANES): add("place", None, f"place {k}.{i}", "stream", 300)
        add("place", None, f"place {k} waits", "one", 1)
    return asks


def ask(port, a, stop=None, begun=None):
    """-> the row: all that came (thinking, answer and tool calls, in their order), whether that is all, how many tokens the engine held already. `leave`: hangs up once so many characters are
    there, 0: as soon as it is sent. `stop`: an event that has it hang up. `begun`: called with the first word."""
    row = dict({k: a[k] for k in ("id", "kind", "word", "most")}, said="", whole=False, cached=None, n=None, prompt=None, first=None, error=None)
    now = [None]   # what the last piece belonged to
    def came(what, text):
        if not text: return
        if what != now[0]: row["said"] += f"[{what}] " if what != "answer" or now[0] else ""
        now[0] = what
        if row["first"] is None:
            row["first"] = time.monotonic()
            if begun: begun()
        row["said"] += text
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        c.request("POST", "/v1/chat/completions", json.dumps(dict(messages=[dict(role="user", content=a["text"])], max_tokens=a["most"], temperature=0, seed=1, reasoning_effort=a.get("effort", "none"), stream=True,
                                                                  stream_options=dict(include_usage=True), **(dict(tools=a["tools"]) if a.get("tools") else {}))), {"Content-Type": "application/json"})
        if a.get("leave") == 0:
            time.sleep(random.Random(a["id"]).random())
            return row
        r = c.getresponse()
        if r.status != 200: raise RuntimeError(f"HTTP {r.status}: {r.read(300)!r}")
        while line := r.readline():
            if line.startswith(b"data: [DONE]"):
                row["whole"] = True
                return row
            if not line.startswith(b"data:"): continue
            f = json.loads(line[5:])
            if "error" in f: raise RuntimeError(str(f["error"])[:300])
            if u := f.get("usage"): row.update(n=u["completion_tokens"], cached=u["prompt_tokens_details"]["cached_tokens"], prompt=u["prompt_tokens"])
            d = f["choices"][0]["delta"] if f["choices"] else {}
            came("thinking", d.get("reasoning_content") or d.get("reasoning"))
            came("answer", d.get("content"))
            for call in d.get("tool_calls") or []:
                came(f"call {call['index']}", (call.get("function", {}).get("name") or "") + " " * bool(call.get("function", {}).get("name")) + (call.get("function", {}).get("arguments") or ""))
            if a.get("leave") is not None and len(row["said"]) >= a["leave"] or stop and stop.is_set(): return row
        raise RuntimeError("the stream ended before its [DONE]")
    except Exception as e:
        row["error"] = repr(e)
        return row
    finally:
        c.close()


def together(*what):
    rows = [None] * len(what)
    def run(i, f): rows[i] = f()
    ts = [threading.Thread(target=run, args=x) for x in enumerate(what)]
    for t in ts: t.start()
    for t in ts: t.join()
    return rows


ACCEPTED = re.compile(r"^batch acceptance: lane (\d+) source (\w+) offered (\d+) accepted (\d+)", re.M)


ADMITTED = re.compile(r"^sfnx: slot \d+ \(lane (\d+)\) admitted", re.M)


def drafts(log):
    """{lane: [offered, accepted, windows with a draft of the block drafter, those whose first one was accepted]}: the drafter's own, not what was looked up."""
    lanes = {}
    for lane, source, offered, accepted in ACCEPTED.findall(log):
        if source == "block" and int(offered):
            d = lanes.setdefault(int(lane), [0, 0, 0, 0])
            for i, x in enumerate((int(offered), int(accepted), 1, int(accepted) > 0)): d[i] += x
    return lanes


def judge(solo, mix, lanes, waits, asks, quick=False):
    """-> (lines, whether all is as the rule wants it). mix: the rows of `place` as well. `lanes`: dict(all=[rows], all_drafts={lane: ...}, alone=[(row, {lane: ...})]). `waits`: for each request that
    waited for a place dict(id, left: the stream that made room, waited: whether it had nothing until then). `quick`: a rehearsal, whose engine says the same to everybody."""
    lines, wrong = [], []
    by_id, words = {r["id"]: r for r in solo}, {a["word"] for a in asks}
    def parts(a, b):   # where two answers part
        i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        return f"after {i} characters {a[max(0, i - 20):i + 40]!r} and not {b[max(0, i - 20):i + 40]!r}"
    if sorted(by_id) != sorted(a["id"] for a in asks) or sorted(r["id"] for r in mix) != sorted(by_id): wrong.append("not everything was asked")
    if bad := [r for r in solo + mix + lanes["all"] + [r for r, _ in lanes["alone"]] if r["error"]]: wrong.append(f"{len(bad)} errors, the first: {bad[0]['id']} {bad[0]['error']}")
    every = solo + mix + lanes["all"] + [r for r, _ in lanes["alone"]]
    foreign = [(r["id"], w) for r in every for w in sorted(words) if w != r["word"] and w in r["said"]]   # (wherever it stands, also in the middle of another word)
    if foreign: wrong.append(f"{len(foreign)} words of others, the first: {foreign[0][1]} in {foreign[0][0]}")
    mute = [r["id"] for r in solo + mix if r["whole"] and r["most"] >= 60 and r["kind"] != "thinks" and r["word"] not in r["said"]]
    if mute and not quick: wrong.append(f"{len(mute)} answers without their own word: {', '.join(mute[:5])}")
    loose = {i for i, r in by_id.items() if r["kind"] == "thinks" or r["prompt"] is None or r["prompt"] >= BESIDE}   # (not held against the answer alone)
    kinds, other, differ = {}, [], []
    for r in mix:
        s = by_id.get(r["id"])
        if not s or r["error"] or s["error"]: continue
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        same = r["said"] == s["said"] if r["whole"] else s["said"].startswith(r["said"])
        if r["whole"] and r["n"] != s["n"]: same = False
        if not same: (other if r["id"] in loose or r["whole"] and r["cached"] != s["cached"] else differ).append(r["id"])
    judged = [r for r in mix if r["id"] not in loose and not r["error"]]
    if len(judged) < len(mix) * 2 // 3: wrong.append(f"only {len(judged)} of {len(mix)} answers could be held against the ones alone")
    lines.append(f"mix: {len(mix)} requests ({', '.join(f'{n} {k}' for k, n in sorted(kinds.items()))}), {sum(len(r['said']) for r in mix)} characters; {len(foreign)} words of others in {sum(len(r['said']) for r in every)} characters of answers, "
                 f"thinking ({sum('[thinking]' in r['said'] for r in every)} requests) and tool calls ({sum('[call ' in r['said'] for r in every)}); "
                 f"{len(judged) - len(differ) - sum(i not in loose for i in other)} of {len(judged)} the same as alone; of the {len(loose)} that are not held against it "
                 f"{len(loose) - sum(i in loose for i in other)} are" + (f"; not the same, read in other pieces: {', '.join(other)}" if other else ""))
    if differ: wrong.append(f"{len(differ)} answers are not the ones they have alone: {', '.join(differ[:8])}")
    here = {r["id"]: r for r in mix}
    lines += [f"  {i} ({by_id[i]['kind']}, {here[i]['n']} tokens and alone {by_id[i]['n']}): {parts(here[i]['said'], by_id[i]['said'])}" for i in (differ + other)[:6]]
    lines.append("place: " + "; ".join(f"{w['id']}: {'nothing' if w['waited'] else 'AN ANSWER'} before {w['left']} left, then its own word: {here[w['id']]['said'] == by_id[w['id']]['said'] if w['id'] in here and w['id'] in by_id else False}" for w in waits))
    if len(waits) != 2 or not all(w["waited"] and w["id"] in here and here[w["id"]]["whole"] for w in waits): wrong.append("no request waited for a place that a leaving client made")
    if any(here[w["left"]]["whole"] for w in waits if w["left"] in here): wrong.append("a stream that was to be left ended by itself")
    said = {}   # the prompt and how many tokens of it the engine held: the answers
    for r in lanes["all"]: said.setdefault((r["kind"], r["cached"]), set()).add(r["said"])
    for r, _ in lanes["alone"]:   # (it writes on for longer)
        the = said.setdefault((r["kind"], r["cached"]), {r["said"]})
        the.add(r["said"][:len(max(the, key=len))])
    most = max(map(len, said.values()), default=0)
    if len(lanes["all"]) < LANES or len(lanes["alone"]) < LANES: wrong.append("not every lane was asked")
    elif most != 1:
        wrong.append(f"one prompt read in the same pieces has {most} answers in six lanes")
        two = sorted(next(v for v in said.values() if len(v) == most))[:2]
        if len(two) == 2: lines.append(f"  lanes: {parts(*two)}")
    lines.append(f"lanes: {len({k for k, _ in said})} prompts, {len(lanes['all'])} times side by side and {len(lanes['alone'])} times alone: {max(len(v) for v in said.values()) if said else 0} answer to each")
    alone = {}
    for _, d in lanes["alone"]:
        if len(d) == 1: alone.update(d)
    pct = lambda a, b: 100 * a / b if b else 0.0
    if (len(alone) != LANES or len(lanes["all_drafts"]) != LANES) and not quick: wrong.append(f"drafts of {len(alone)} lanes alone and {len(lanes['all_drafts'])} together, not {LANES}")
    if (few := min((x[2] for x in lanes["all_drafts"].values()), default=0)) < WINDOWS and not quick: wrong.append(f"a lane has {few} windows with drafts, not {WINDOWS}")
    for what, d, share, of in (("by itself, accepted of its drafts", alone, lambda x: pct(x[1], x[0]), 0), ("all six at once, first drafts accepted", lanes["all_drafts"], lambda x: pct(x[3], x[2]), 2)):
        if not d: continue
        shares = {lane: share(x) for lane, x in sorted(d.items())}
        apart = max(shares.values()) - min(shares.values())
        lines.append(f"lanes, {what}: " + ", ".join(f"{lane}: {v:.1f}%" for lane, v in shares.items()) + f"; {apart:.1f} points apart (of {min(x[of] for x in d.values())} and more)")
        if apart > POINTS: wrong.append(f"the lanes' shares lie {apart:.1f} points apart ({what})")
    if d := lanes["all_drafts"]: lines.append("lanes, all six at once, accepted of all drafts: " + ", ".join(f"{lane}: {pct(x[1], x[0]):.1f}% of {x[0]}" for lane, x in sorted(d.items())) + " (not judged)")
    lines.append("ALL AS THE RULE WANTS IT" if not wrong else "NOT AS THE RULE WANTS IT: " + "; ".join(wrong))
    return lines, not wrong


class Server:
    """serve/sfnx-ds41-8card.json with experts at rest, no conversations in RAM and a line for each lane's drafts, in a tree that can be written to."""
    def __init__(self, label):
        here, tree = Path.cwd(), Path("/tmp/tree-" + label)
        (tree / "serve").mkdir(parents=True)
        shutil.copytree(here / "front", tree / "front")     # (the front end's own place says which tree is its)
        for p in here.iterdir():
            if p.name not in ("serve", "front"): (tree / p.name).symlink_to(p)
        cfg = json.loads((here / PROFILE).read_text())
        cfg["env"].update(FNX_DS41_ADAPT="0", FNX_BATCH_TRACE="1")
        cfg["args"][cfg["args"].index("--conversation-cache-mib") + 1] = "0"
        self.log, self.port = out / f"{label}.engine.log", cfg["port"]
        cfg["log"] = str(self.log)
        (tree / PROFILE).write_text(json.dumps(cfg, indent=1))
        (out / f"{label}.config.json").write_text(json.dumps(cfg, indent=1))
        env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "REHEARSAL") if k in os.environ} | dict(PYTHONPATH="/bench/site", PYTHONDONTWRITEBYTECODE="1")
        self.proc = subprocess.Popen([sys.executable, "front/server.py", "--engine", "sfnx", "--config", PROFILE, "--no-api-key", "--host", "127.0.0.1"], cwd=tree, env=env,
                                     stdout=open(out / f"{label}.server.log", "w"), stderr=subprocess.STDOUT)
        t0 = time.monotonic()
        while True:
            if self.proc.poll() is not None: raise SystemExit(f"the server ended with {self.proc.returncode} before it was ready")
            if time.monotonic() - t0 > 480: raise SystemExit("the server was not ready in time")
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3); c.request("GET", "/health"); h = json.loads(c.getresponse().read()); c.close()
                if h.get("loaded"): break
            except (OSError, ValueError, http.client.HTTPException): pass
            time.sleep(1)
        self.ready = time.monotonic() - t0

    def said(self):
        return self.log.read_text(errors="replace") if self.log.exists() else ""

    def done(self):
        return len(re.findall(r"^sfnx: slot \d+ done", self.said(), re.M))

    def end(self):
        if self.proc.poll() is None: self.proc.send_signal(signal.SIGTERM)
        try: self.proc.wait(90)
        except subprocess.TimeoutExpired: self.proc.kill(); self.proc.wait()
        return self.proc.returncode


CODE = (("RingLog", "append(line), last(n) and search(word)", "the last thousand lines in a list of fixed size"), ("WordCount", "add(text), most(n) and total()", "how often each word came in a dict"),
        ("Stack", "push(item), pop() and peek()", "its items in a list"), ("Matrix", "row(i), times(other) and transpose()", "its numbers in a list of lists"),
        ("Inventory", "add(name, count), remove(name, count) and report()", "the stock of each article in a dict"), ("Timer", "start(), stop() and elapsed()", "the time of each run in a list"),
        ("TextFile", "read(path), line(i) and find(word)", "the lines of a file in a list"), ("Bank", "deposit(name, amount), withdraw(name, amount) and balance(name)", "the balance of each account in a dict"))


def six_lanes(s, quick):
    def asked(k, i, most):
        name, methods, what = CODE[k % len(CODE)]
        return dict(id=i, kind=f"lanes, {name}", word="", most=40 if quick else most, text=f"Write a Python class {name} with methods {methods}, which keeps {what}, with a docstring and type "
                    "hints for each method. Then explain each method in two sentences.")
    def flush(k):   # all six lanes hold something else, so that the prompt is read anew
        together(*(lambda i=i: ask(s.port, dict(id=f"flush {k}.{i}", kind="flush", word="", text=f"Remark {k}{i}: say yes.", most=2)) for i in range(LANES)))
    lanes, alone = dict(all=[], all_drafts={}, alone=[]), set()
    for k in range(2 if quick else ROUNDS):
        flush(k)
        at = len(s.said())
        lanes["all"] += together(*(lambda i=i: (time.sleep(.15 * i), ask(s.port, asked(k, f"lane {k}.{i}", 260)))[1] for i in range(LANES)))
        for lane, d in drafts(s.said()[at:]).items(): lanes["all_drafts"][lane] = [a + b for a, b in zip(lanes["all_drafts"].get(lane, [0] * 4), d)]
    for k in range(LANES if quick else 2 * LANES):
        if len(alone) == LANES: break
        flush(100 + k)
        at, stops, begun, here = len(s.said()), [threading.Event() for _ in range(LANES)], [threading.Event() for _ in range(LANES)], threading.Barrier(LANES + 1, timeout=60)
        def one(i):   # each is sent once the one before has its first word: so they come into their lanes in this order, and the log says which these are
            if i: begun[i - 1].wait(60)
            return ask(s.port, asked(0, f"alone {k}.{i}", 500), stops[i], lambda: (begun[i].set(), here.wait()))
        before, got = s.done(), {}
        ts = [threading.Thread(target=lambda i=i: got.update({i: one(i)})) for i in range(LANES)]
        for t in ts: t.start()
        here.wait()          # all six write
        its = [int(x) for x in ADMITTED.findall(s.said()[at:])]
        stays = next((i for i, lane in enumerate(its[:LANES]) if lane not in alone), k % LANES)
        for i, e in enumerate(stops):
            if i != stays: e.set()
        end = time.monotonic() + 30
        while s.done() < before + LANES - 1 and time.monotonic() < end and not quick: time.sleep(.1)
        at = len(s.said())
        for t in ts: t.join()
        d = drafts(s.said()[at:])
        if len(d) == 1: alone.update(d)
        lanes["alone"].append((got[stays], d))
    return lanes


def places(s, asks, quick):
    """Six streams have all the slots, one request waits, one of the six leaves. -> (rows, waits)"""
    rows, waits = [], []
    for k in range(2):
        mine = {a["id"]: a for a in asks if a["id"].startswith(f"place {k}")}
        one, leaves = mine.pop(f"place {k} waits"), f"place {k}.{(1, 4)[k]}"
        here, stop, got = threading.Barrier(LANES + 1, timeout=60), threading.Event(), {}
        ts = [threading.Thread(target=lambda a=a: got.update({a["id"]: ask(s.port, a, stop if a["id"] == leaves else None, here.wait)})) for a in mine.values()]
        for t in ts: t.start()
        here.wait()          # all six write: no slot is free
        waiting = threading.Thread(target=lambda: got.update({one["id"]: ask(s.port, one)}))
        waiting.start()
        time.sleep(.2 if quick else 1)
        left = time.monotonic()
        stop.set()
        for t in (*ts, waiting): t.join()
        waits.append(dict(id=one["id"], left=leaves, waited=(got[one["id"]]["first"] or 0) > left))
        rows += got.values()
    return rows, waits


def main(label):
    quick, asks, t0 = bool(os.environ.get("REHEARSAL")), plan(), time.monotonic()
    def say(line):
        print(line, flush=True)
        with open(out / "summary.txt", "a") as f: f.write(f"{label}: {line}\n")
    s = Server(label)
    got = {}
    try:
        say(f"ready after {s.ready:.0f} s")
        ask(s.port, dict(asks[0], text="Say yes.", most=8))
        got["solo"] = [ask(s.port, dict(a, leave=None)) for a in asks]
        say(f"solo: {len(asks)} requests, {time.monotonic() - t0:.0f} s since the start")
        got["lanes"] = six_lanes(s, quick)
        say(f"lanes: {time.monotonic() - t0:.0f} s")
        got["place"], got["waits"] = places(s, asks, quick)
        say(f"place: {time.monotonic() - t0:.0f} s")
        rows = together(*(lambda c=c: [ask(s.port, a) for a in asks if a["client"] == c] for c in range(CLIENTS)))
        got["mix"] = [r for part in rows for r in part or []]
        say(f"mix: {time.monotonic() - t0:.0f} s")
    finally:
        rc = s.end()
        (out / f"{label}.rows.json").write_text(json.dumps(got, indent=1))
    lines, ok = judge(got["solo"], got["mix"] + got["place"], got["lanes"], got["waits"], asks, quick)
    for x in lines: say(x)
    if rc: say(f"the server ended with {rc}")
    return 0 if ok and not rc else 1


if __name__ == "__main__":
    if len(sys.argv) != 2: sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
