"""Do streams that share the engine get each other's words, scores or drafts? python3 serve/ds41/mixed.py LABEL (mixed.sh, on the cards; about 12 minutes with the load)

One server with serve/sfnx-ds41-8card.json, but experts stay where they are and no conversation is kept in RAM: then a short prompt is read in the same pieces and computed by the same
experts whoever else is there, and at temperature 0 it has one answer.

  solo    every request of `mix` by itself.
  lanes   one prompt in all six lanes at once. Then six times the same, and after the first words five of the clients leave: a different lane goes on alone each time.
  mix     eight clients on six slots, 96 requests, every one with a code word of its own: two clients write long answers, and between them come and go short ones, answers of one token, long
          prompts, and clients that leave while their prompt is read or in the middle of the answer. Whoever comes next has the slot at once.

The rule, written down before the first run (24 December 2026):
  - No word of another request in any answer.
  - Every answer equals the one the request has by itself, and what came before a client left is the beginning of it. (Not asked of prompts of 256 tokens and more: beside streams that write
    those are read in other pieces, which adds a row's experts up in another order.)
  - The six lanes have the same words, where they read the prompt in the same pieces (a lane that is copied from another one reads the rest by itself), and the shares of their drafts that are accepted lie within 3 points of each other: of each lane by itself, and for all six at once of the first draft
    of each window. (There the 16 rows of a window don't go round: a lane that may offer only its surest drafts has a higher share.)

Exit 1 when one of them is broken or something was not asked. What was said by whom: /out/LABEL.rows.json."""
import http.client, json, os, random, re, shutil, signal, subprocess, sys, threading, time
from pathlib import Path

out, PROFILE, LANES, CLIENTS, POINTS = Path(os.environ.get("OUT", "/out")), "serve/sfnx-ds41-8card.json", 6, 8, 3.0
BIRDS = ("AVOCET BITTERN BUZZARD CURLEW DUNLIN EIDER FIELDFARE GADWALL GANNET GARGANEY GOSHAWK GREBE GUILLEMOT HARRIER HERON HOBBY HOOPOE JACKDAW KESTREL KITTIWAKE KNOT LAPWING LINNET MERLIN "
         "NIGHTJAR NUTHATCH ORIOLE OSPREY OUZEL PETREL PINTAIL PIPIT PLOVER POCHARD PTARMIGAN PUFFIN RAVEN REDSTART REDWING SANDERLING SERIN SHEARWATER SHOVELER SISKIN SKYLARK SNIPE STARLING "
         "STONECHAT SWALLOW SWIFT TEAL TURNSTONE TWITE WAGTAIL WHEATEAR WHIMBREL WIGEON WOODCOCK WRYNECK YELLOWHAMMER").split()


def plan(seed=1224):
    """What each client asks, one after another: dict(id, kind, word, text, most, leave)."""
    r, asks = random.Random(seed), []
    for c in range(CLIENTS):
        for n in range(6 if c < 2 else 14):
            word = f"{BIRDS[len(asks) % len(BIRDS)]}-{r.randrange(1000, 10000)}"
            # two clients write long answers most of the time; between them the others come and go
            kind = r.choice(("whole", "stream", "stream")) if c < 2 else r.choice(("whole", "whole", "one", "one", "one", "cut", "leaves", "leaves", "leaves at once", "long prompt"))
            most = {"whole": 120, "stream": 400, "one": 1, "long prompt": 60}.get(kind) or r.randrange(8, 110)
            text = (f"Your code word is {word}. Write forty numbered lines. In each line write the code word {word}, a colon, and one short fact about the number of that line. Use no other code word, "
                    "and write nothing before the first line.")
            if kind == "long prompt":
                text = f"The notes of {word}.\n" + "\n".join(f"{i}. On day {r.randrange(1, 366)} the keeper of {word} counted {r.randrange(10, 9999)} rings and wrote it down." for i in range(r.randrange(90, 260))) + "\n" + text
            asks.append(dict(id=f"{c}.{n}", client=c, kind=kind, word=word, text=text, most=most, leave=0 if kind == "leaves at once" else r.randrange(4, 3 * most) if kind == "leaves" else None))
    return asks


def ask(port, a, stop=None, begun=None):
    """-> the row: what came, whether that is all, how many tokens the engine held already. `leave`: hangs up once so many characters are there, 0: as soon as it is sent. `stop`: an event that has
    it hang up. `begun`: called with the first word."""
    row = dict({k: a[k] for k in ("id", "kind", "word", "most")}, said="", whole=False, cached=None, n=None, error=None)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        c.request("POST", "/v1/chat/completions", json.dumps(dict(messages=[dict(role="user", content=a["text"])], max_tokens=a["most"], temperature=0, seed=1, reasoning_effort="none", stream=True,
                                                                  stream_options=dict(include_usage=True))), {"Content-Type": "application/json"})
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
            if f["choices"] and (t := f["choices"][0]["delta"].get("content")):
                if begun and not row["said"]: begun()
                row["said"] += t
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


def drafts(log):
    """{lane: [offered, accepted, windows with a draft of the block drafter, those whose first one was accepted]}: the drafter's own, not what was looked up."""
    lanes = {}
    for lane, source, offered, accepted in ACCEPTED.findall(log):
        if source == "block" and int(offered):
            d = lanes.setdefault(int(lane), [0, 0, 0, 0])
            for i, x in enumerate((int(offered), int(accepted), 1, int(accepted) > 0)): d[i] += x
    return lanes


def judge(solo, mix, lanes, asks, quick=False):
    """-> (lines, whether all is as the rule wants it). `lanes`: dict(all=[rows], all_drafts={lane: ...}, alone=[(row, {lane: ...})]). `quick`: a rehearsal, whose engine says the same to everybody."""
    lines, wrong = [], []
    by_id, words = {r["id"]: r for r in solo}, {a["word"] for a in asks}
    def parts(a, b):   # where two answers part
        i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        return f"after {i} characters {a[max(0, i - 20):i + 40]!r} and not {b[max(0, i - 20):i + 40]!r}"
    if sorted(by_id) != sorted(a["id"] for a in asks) or sorted(r["id"] for r in mix) != sorted(by_id): wrong.append("not everything was asked")
    if bad := [r for r in solo + mix + lanes["all"] + [r for r, _ in lanes["alone"]] if r["error"]]: wrong.append(f"{len(bad)} errors, the first: {bad[0]['id']} {bad[0]['error']}")
    foreign = [(r["id"], w) for r in solo + mix for w in re.findall(r"[A-Z]+-\d{4}", r["said"]) if w != r["word"] and w in words]
    if foreign: wrong.append(f"{len(foreign)} words of others, the first: {foreign[0][1]} in {foreign[0][0]}")
    mute = [r["id"] for r in solo + mix if r["whole"] and r["most"] >= 60 and r["word"] not in r["said"]]
    if mute and not quick: wrong.append(f"{len(mute)} answers without their own word: {', '.join(mute[:5])}")
    kinds, other, differ = {}, [], []
    for r in mix:
        s = by_id.get(r["id"])
        if not s or r["error"] or s["error"]: continue
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        same = r["said"] == s["said"] if r["whole"] else s["said"].startswith(r["said"])
        if r["whole"] and r["n"] != s["n"]: same = False
        if not same: (other if r["kind"] == "long prompt" or r["whole"] and r["cached"] != s["cached"] else differ).append(r["id"])
    judged = [r for r in mix if r["kind"] != "long prompt" and not r["error"]]
    lines.append(f"mix: {len(mix)} requests ({', '.join(f'{n} {k}' for k, n in sorted(kinds.items()))}), {sum(len(r['said']) for r in mix)} characters; {len(foreign)} words of others; "
                 f"{len(judged) - len(differ) - sum(1 for i in other if by_id[i]['kind'] != 'long prompt')} of {len(judged)} the same as alone" +
                 (f"; {len(other)} read in other pieces and not the same: {', '.join(other)}" if other else ""))
    if differ: wrong.append(f"{len(differ)} answers are not the ones they have alone: {', '.join(differ[:8])}")
    here = {r["id"]: r for r in mix}
    lines += [f"  {i} ({by_id[i]['kind']}, {here[i]['n']} tokens and alone {by_id[i]['n']}): {parts(here[i]['said'], by_id[i]['said'])}" for i in (differ + other)[:6]]
    said = {}   # tokens the engine held: the answers
    for r in lanes["all"] + [r for r, _ in lanes["alone"]]: said.setdefault(r["cached"], set()).add(r["said"])
    most = max(map(len, said.values()), default=0)
    if len(lanes["all"]) != LANES or len(lanes["alone"]) != LANES: wrong.append("not every lane was asked")
    elif most != 1:
        wrong.append(f"one prompt read in the same pieces has {most} answers in six lanes")
        two = sorted(next(v for v in said.values() if len(v) == most))[:2]
        if len(two) == 2: lines.append(f"  lanes: {parts(*two)}")
    lines.append(f"lanes: one prompt, twelve times: {len(set().union(*said.values()))} answers ({', '.join(f'{len(v)} with {k} tokens held' for k, v in said.items())})")
    alone = {}
    for _, d in lanes["alone"]:
        if len(d) == 1: alone.update(d)
    pct = lambda a, b: 100 * a / b if b else 0.0
    if (len(alone) != LANES or len(lanes["all_drafts"]) != LANES) and not quick: wrong.append(f"drafts of {len(alone)} lanes alone and {len(lanes['all_drafts'])} together, not {LANES}")
    for what, d, share in (("by itself, accepted of its drafts", alone, lambda x: pct(x[1], x[0])), ("all six at once, first drafts accepted", lanes["all_drafts"], lambda x: pct(x[3], x[2]))):
        if not d: continue
        shares = {lane: share(x) for lane, x in sorted(d.items())}
        apart = max(shares.values()) - min(shares.values())
        lines.append(f"lanes, {what}: " + ", ".join(f"{lane}: {v:.1f}%" for lane, v in shares.items()) + f"; {apart:.1f} points apart (of {min(x[0] for x in d.values())} drafts and more)")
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


def six_lanes(s, quick):
    text = ("Write a Python class RingLog with methods append(line), last(n) and search(word), which keeps the last thousand lines in a list of fixed size, with a docstring and type hints for each method. "
            "Then explain each method in two sentences.")
    a = dict(id="lanes", kind="lanes", word="", text=text, most=40 if quick else 260)
    def flush(k):   # all six lanes hold something else, so that the prompt is read anew
        together(*(lambda i=i: ask(s.port, dict(a, id=f"flush {k}.{i}", text=f"Remark {k}{i}: say yes.", most=2)) for i in range(LANES)))
    flush(0)
    at = len(s.said())
    all_ = together(*(lambda i=i: (time.sleep(.15 * i), ask(s.port, dict(a, id=f"lane {i}")))[1] for i in range(LANES)))
    lanes = dict(all=all_, all_drafts=drafts(s.said()[at:]), alone=[])
    for k in range(LANES):
        flush(k + 1)
        stop, here, before = threading.Event(), threading.Barrier(LANES + 1, timeout=60), s.done()
        got = []
        ts = [threading.Thread(target=lambda i=i: (time.sleep(.15 * i), got.append((i, ask(s.port, dict(a, id=f"alone {k}"), None if i == k else stop, here.wait)))))
              for i in range(LANES)]
        for t in ts: t.start()
        here.wait()          # all six write
        stop.set()
        end = time.monotonic() + 30
        while s.done() < before + LANES - 1 and time.monotonic() < end and not quick: time.sleep(.1)
        at = len(s.said())
        for t in ts: t.join()
        lanes["alone"].append((next(r for i, r in got if i == k), drafts(s.said()[at:])))
    return lanes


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
        rows = together(*(lambda c=c: [ask(s.port, a) for a in asks if a["client"] == c] for c in range(CLIENTS)))
        got["mix"] = [r for part in rows for r in part or []]
        say(f"mix: {time.monotonic() - t0:.0f} s")
    finally:
        rc = s.end()
        (out / f"{label}.rows.json").write_text(json.dumps(got, indent=1))
    lines, ok = judge(got["solo"], got["mix"], got["lanes"], asks, quick)
    for x in lines: say(x)
    if rc: say(f"the server ended with {rc}")
    return 0 if ok and not rc else 1


if __name__ == "__main__":
    if len(sys.argv) != 2: sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
