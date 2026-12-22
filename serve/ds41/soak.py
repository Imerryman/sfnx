"""Hours of mixed agent traffic at a running server, and whether it stays the same server: python3 /bench/soak.py --hours 3 [--label soak] [--seed 1]

Two users work in long conversations (20 to 180 thousand tokens, agent_set.py's), pause, leave one for another and come back to it later, when it was
parked in host memory. A visitor starts sub-agents, hangs up in the middle of long reads and of replies, and asks small things. Each conversation
is told a code at its start and asked for it at every return and at its end: a K/V that was saved, moved or read wrong does not know it. Every
five minutes, and alone at the start and at the end, the same small request: its speed over the hours. A line every ten minutes; it ends early when
/out/yield appears. LABEL.soak.jsonl: an event a line; the box's memory with it (VRAM and temperature: hold.sh's gpu.csv)."""
import argparse, http.client, json, os, random, statistics as st, sys, threading, time
from pathlib import Path

import agent_bench as ab

ap = argparse.ArgumentParser()
ap.add_argument("--hours", type=float, default=3)
ap.add_argument("--label", default="soak")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--url", default=os.environ.get("SERVER_URL", "http://127.0.0.1:8097"))
ap.add_argument("--set", default="/bench/agent")
ap.add_argument("--out", default="/out")
a = ap.parse_args()
out, folder, t0, end = Path(a.out), Path(a.set), time.monotonic(), time.monotonic() + 3600 * a.hours
conf = argparse.Namespace(url=a.url, out=a.out, label=a.label, model=None, most=700, temp=0.6, top_p=0.95, think="high", limit=900)
c, repo, subs = ab.Client(conf), ab.Repo(json.loads((folder / "repo.json").read_text())), json.loads((folder / "subs.json").read_text())
quick = ab.Client(argparse.Namespace(**{**vars(conf), "think": "none", "most": 200}))
fast = bool(os.environ.get("REHEARSAL"))   # against the stand-in: everything soon, so that all of it runs
sets = {n: json.loads((folder / f"{n}.json").read_text()) for n in "abc"}
lock, events, count = threading.Lock(), open(out / f"{a.label}.soak.jsonl", "a"), dict(turns=0, errors=0, recalled=0, forgot=0, returns=0, hung_up=0, fans=0, opened=0)
turns, probes, over = [], [], threading.Event()


def mem():
    m = dict(l.split(":") for l in open("/proc/meminfo"))
    rss = 0
    for d in Path("/proc").iterdir():
        try:
            if d.name.isdigit() and (d / "comm").read_text().strip() == "sfnx": rss = max(rss, next(int(l.split()[1]) for l in open(d / "status") if l.startswith("RssAnon")))
        except (OSError, StopIteration): pass
    return dict(avail_gib=round(int(m["MemAvailable"].split()[0]) / 2**20, 1), engine_anon_gib=round(rss / 2**20, 2))


def note(kind, **k):
    with lock: events.write(json.dumps(dict(t=round(time.monotonic() - t0, 1), at=time.time(), kind=kind, **k)) + "\n"), events.flush()


def busy(): return not over.is_set() and time.monotonic() < end and not (out / "yield").exists()


def rest(rng, lo, hi):
    stop = time.monotonic() + rng.uniform(lo, hi)
    while busy() and time.monotonic() < stop: time.sleep(0.2)


class Talk:   # a conversation that knows a code
    def __init__(self, who, rng, k):
        base, depth = sets[rng.choice("abc")], rng.choice((20_000, 60_000, 100_000, 133_000, 133_000, 180_000))
        self.code, msgs, chars = f"{rng.choice(('ELM', 'FIR', 'OAK', 'YEW'))}-{rng.randrange(1000, 9999)}-{rng.choice('KMQX')}", [], 0
        for m in base["messages"][1:] * 2:   # past 133,000: the same files a second time
            msgs.append(m)
            chars += len(json.dumps(m))
            if chars > depth * 3.4 and m["role"] == "tool": break
        head = dict(base["messages"][0], content=base["messages"][0]["content"][:2000 if rng.random() < 0.5 else None])
        first = dict(msgs[0], content=f"This conversation's release code is {self.code}. Remember it.\n\n" + msgs[0]["content"])
        self.s = ab.Session(rng.choice((c, c, quick)), f"{who}{k}", dict(messages=[head, first] + msgs[1:], tools=base["tools"]), repo, 10_000 * (ord(who) - 64) + k)
        self.new = True

    def turn(self):
        r = self.s.turn("open" if self.new else "turn")
        with lock:
            count["turns"] += 1
            count["opened"] += self.new
            count["errors"] += "error" in r
            if "error" not in r: turns.append((time.monotonic(), r["first"], r["speed"], r["pause"], r["new"]))
        if "error" in r: note("error", who=self.s.name, error=r["error"], turn=self.s.at)
        self.new = False
        return "error" not in r

    def recall(self, why):
        last = self.s.messages[-1]
        ask = "\n\nBefore you go on: what is this conversation's release code? Answer with the code alone, without a tool."
        self.s.messages[-1] = dict(last, content=(last.get("content") or "") + ask)
        row, reply, _ = self.s.c.ask(self.s.name, self.s.messages, self.s.tools, 7, f"recall-{why}")
        self.s.messages.append(reply)
        self.s.messages.append(dict(role="user", content="Right. Go on with the task, one short step at a time."))
        ok = "error" not in row and self.code in (reply.get("content") or "")
        with lock: count["recalled" if ok else "forgot"] += 1
        note("recall", who=self.s.name, why=why, ok=ok, depth=row.get("prompt"), cached=row.get("cached"), first=row.get("first"), finish=row.get("finish"), error=row.get("error"),
             **({} if ok else dict(said=(reply.get("content") or "")[:200], wanted=self.code)))


def user(who):
    rng, kept, k = random.Random(a.seed * 100 + ord(who)), [], 0
    while busy():
        back = kept and (len(kept) >= 3 or rng.random() < 0.5)
        if back:
            t = kept.pop(rng.randrange(len(kept)))
            count["returns"] += 1
            t.recall("return")
        else:
            k += 1
            t = Talk(who, rng, k)
        for _ in range(rng.randrange(4, 16)):
            if not busy() or not t.turn(): break
            rest(rng, *((0.2, 1.5) if fast or rng.random() < 0.9 else (20, 90)))
        else:
            if t.s.at < 40 and rng.random() < 0.7:
                kept.append(t)   # left for later
                continue
        if busy(): t.recall("end")


def hang_up(rng):   # a client that leaves: in the middle of a long read, or of a reply
    read = rng.random() < 0.5
    msgs = [dict(role="user", content="".join(m.get("content") or "" for m in sets[rng.choice("abc")]["messages"][2:40])[rng.randrange(2000):][:rng.choice((60_000, 200_000, 400_000))] if read
                 else "Count from 1 to 2000 in words, separated by commas."), ]
    after = rng.uniform(0.5, 1 if fast else 20 if read else 6)
    conn = http.client.HTTPConnection(c.host, c.port, timeout=900)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(dict(model=c.model, messages=msgs, max_tokens=1500, stream=True, temperature=0.6, reasoning_effort="none")), c.headers())
        if read: time.sleep(after)
        else:
            r, stop = conn.getresponse(), time.monotonic() + after
            while time.monotonic() < stop and r.readline(): pass
    except OSError as e: note("error", who="hang up", error=repr(e))
    finally: conn.close()
    count["hung_up"] += 1
    note("hung up", during="read" if read else "reply", after=round(after, 1))


def visitor():
    rng = random.Random(a.seed * 100 + 7)
    while busy():
        rest(rng, *((0.5, 2) if fast else (20, 150)))
        if not busy(): return
        what = rng.random()
        if what < 0.45: hang_up(rng)
        elif what < 0.7:
            count["fans"] += 1
            ts = [threading.Thread(target=lambda i=i: [x.turn("sub") for x in [ab.Session(c, f"v{i}", dict(messages=[sets["a"]["messages"][0], dict(role="user", content=subs[i])],
                  tools=sets["a"]["tools"]), repo, rng.randrange(1 << 20))] for _ in range(3)]) for i in range(rng.randrange(2, 5))]
            for t in ts: t.start()
            for t in ts: t.join()
        else: quick.ask("small", [dict(role="user", content=f"Give this conversation a title of at most six words: {rng.choice(subs)}")], [], rng.randrange(1 << 20), "small", 40)


def probe(alone=False):
    r = quick.ask("probe", [dict(role="user", content="Write a Python function that merges two sorted lists, with a docstring. Code only.")], [], 42, "probe-alone" if alone else "probe")[0]
    m = mem()
    probes.append((time.monotonic() - t0, r.get("first"), r.get("speed"), alone))
    note("probe", alone=alone, first=r.get("first"), speed=r.get("speed"), n=r.get("n"), error=r.get("error"), **m)
    return r, m


def say(line):
    print(line, flush=True)
    with open(out / "summary.txt", "a") as f: f.write(line + "\n")


for _ in range(2): r0, m0 = probe(True)
people = [threading.Thread(target=user, args=("A",)), threading.Thread(target=user, args=("B",)), threading.Thread(target=visitor)]
for p in people: p.start()
last, mark = time.monotonic(), 0
while any(p.is_alive() for p in people):
    time.sleep(1)
    if busy() and time.monotonic() - last > (8 if fast else 300):
        last = time.monotonic()
        r, m = probe()
        if (mark := mark + 1) % 2 == 0:
            with lock: late = [x for x in turns if x[0] > last - 600]
            short = [x for x in late if x[4] < 4000]
            say(f"{a.label} {(last - t0) / 60:.0f} min: {len(late)} turns in ten minutes" + (f", first word {st.median(x[1] for x in short):.2f} s, {st.median([x[2] for x in short if x[2]] or [0]):.1f} tok/s, longest pause "
                f"{max(x[3] for x in late):.1f} s" if short else "") + f"; {m['avail_gib']} GiB available, engine {m['engine_anon_gib']}; so far " + ", ".join(f"{k} {v}" for k, v in count.items()))
over.set()
for _ in range(2): r1, m1 = probe(True)
say(f"{a.label}: {(time.monotonic() - t0) / 3600:.2f} hours; " + ", ".join(f"{k} {v}" for k, v in count.items()) + f"; alone before and after: first word {r0.get('first', 0):.2f} and {r1.get('first', 0):.2f} s, "
    f"{r0.get('speed') or 0:.1f} and {r1.get('speed') or 0:.1f} tok/s; memory available {m0['avail_gib']} and {m1['avail_gib']} GiB, the engine's own {m0['engine_anon_gib']} and {m1['engine_anon_gib']}")
sys.exit(3 if count["errors"] or count["forgot"] and not fast else 0)
