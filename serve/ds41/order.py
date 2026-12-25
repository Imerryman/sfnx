"""Do short turns beside long reads get their first word sooner with reads_in_order, and do two long reads at once? python3 serve/ds41/order.py LABEL (order.sh, on the cards; two loads, about 27 minutes)

serve/sfnx-ds41-8card.json as it is served, first without the setting, then with it. The same is asked of both servers, at the same moments: two clients write long texts, three conversations each
come with a short turn at uneven times (about 100 new tokens, one word for an answer). Beside them eight prompts of about 24,000 tokens are read one after another, then six pairs of them, the
second one of each 6 s after the first. Every long prompt is a text of its own.

The rule, written down before the first run (for one long read 24 December 2026, for two 25 December 2026). With the setting
  beside one long read   19 in 20 of the short turns' first words come at least 10% sooner, and the read takes at most 15% more time a token;
  beside two             19 in 20 of the short turns' first words come at least 10% sooner; the first read's own first word comes at least 15% sooner, the second one's at most 15% later.
What a model of the line expects beside two: 64% sooner for the short turns, 36% sooner for the first read, 8% later for the second.
Two loads differ by up to 4% by themselves. The ranges come from drawing whole rounds, each with the short turns beside it, 2,000 times.

Exit 1 when the rule is broken, or a request failed. Every request: /out/LABEL.rows.jsonl."""
import http.client, json, os, random, shutil, signal, statistics as st, subprocess, sys, threading, time
from pathlib import Path

out, PROFILE, quick = Path(os.environ.get("OUT", "/out")), "serve/sfnx-ds41-8card.json", bool(os.environ.get("REHEARSAL"))
LONGS, PAIRS, LONG, BEHIND, WRITERS, TALKS = (2 if quick else 8), (2 if quick else 6), 24_000, 6.0, 2, 3
WRITE = ("Write a novel's first five chapters, at least 6,000 words, with long dialogues. Do not stop before the fifth chapter has ended.",
         "Write a complete handbook on repairing bicycles for beginners, at least 6,000 words, every step explained, no summary.")


def in_20(v):
    """What 19 in 20 of these stay under"""
    v = sorted(v); return v[min(len(v) - 1, int(len(v) * .95))]


first = lambda r: r.get("first")
which = lambda k: lambda r: r["whole"] if r.get("which") == k else None
# the kind of round, what is looked at in it, what of a row counts (None: nothing), how these are summed up, their unit, by how many % that may change at most (below 0: it has to get better by so much)
RULES = (("long", "beside one: first word, 19 in 20 within", first, in_20, " s", -10),
         ("long", "beside one: first word, mean", first, st.mean, " s", None),
         ("long", "beside one: the long read, ms a token", lambda r: r["whole"] / r["read"] * 1e3 if "whole" in r else None, st.mean, "", 15),
         ("pair", "beside two: first word, 19 in 20 within", first, in_20, " s", -10),
         ("pair", "beside two: first word, mean", first, st.mean, " s", None),
         ("pair", "beside two: the first long read's first word", which(0), st.mean, " s", -15),
         ("pair", "beside two: the second one's", which(1), st.mean, " s", 15))


def judge(rows, draws=2000):
    """rows: dict(arm 0 or 1, long or pair: the round's number, first: s to a short turn's first word) or dict(arm, long or pair, whole: s to a long read's, read: its tokens, in a pair which: 0 or 1)
    -> the lines to print, and what breaks the rule"""
    lines, wrong = [], [f"{r['what']}: {r['error']}" for r in rows if r.get("error")]
    for kind in ("long", "pair"):
        rules = [x for x in RULES if x[0] == kind]
        sides = [[{}, {}] for _ in rules]
        for r in rows:
            for side, (_, _, of, *_) in zip(sides, rules):
                if kind in r and not r.get("error") and (v := of(r)) is not None: side[r["arm"]].setdefault(r[kind], []).append(v)
        both = sorted(set.intersection(*(set(arm) for side in sides for arm in side)))
        if len(both) < 2:
            wrong.append(f"only {len(both)} rounds of the kind '{kind}' with everything in them on both sides"); continue
        rng = random.Random(1); drawn = [[rng.choice(both) for _ in both] for _ in range(draws)]
        for (_, what, _, f, unit, most), side in zip(rules, sides):
            of = lambda arm, rounds: [x for k in rounds for x in side[arm][k]]
            change = lambda rounds: 100 * (f(of(1, rounds)) / f(of(0, rounds)) - 1)
            a, b, now, d = of(0, both), of(1, both), change(both), sorted(change(w) for w in drawn)
            lines.append(f"{what}: {f(a):.2f}{unit} -> {f(b):.2f}{unit}, {now:+.0f}% (95 in 100: {d[int(draws * .025)]:+.0f} to {d[int(draws * .975)]:+.0f}{'' if most is None else f'; at most {most:+d}'}); {len(a)} and {len(b)} of them")
            if most is not None and now > most: wrong.append(f"{what}: {now:+.0f}%, and at most {most:+d}% is allowed")
    return lines, wrong


class Server:
    """The profile with or without the setting, in a tree that can be written to"""
    def __init__(self, label, in_order):
        here, tree = Path.cwd(), Path("/tmp/tree-" + label)
        (tree / "serve").mkdir(parents=True); shutil.copytree(here / "front", tree / "front")     # (the front end's own place says which tree is its)
        for p in here.iterdir():
            if p.name not in ("serve", "front"): (tree / p.name).symlink_to(p)
        cfg = json.loads((here / PROFILE).read_text()); cfg.update(reads_in_order=in_order, log=str(out / f"{label}.engine.log"))
        (tree / PROFILE).write_text(json.dumps(cfg, indent=1)); (out / f"{label}.config.json").write_text(json.dumps(cfg, indent=1)); self.port = cfg["port"]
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

    def ask(self, messages, most, stop=None, wrote=None):
        """-> what it said, how many tokens the prompt had, seconds to the first word"""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=300); t0, first, said, read = time.monotonic(), None, "", 0
        try:
            c.request("POST", "/v1/chat/completions", json.dumps(dict(messages=messages, max_tokens=most, temperature=0, stream=True, reasoning_effort="none", stream_options=dict(include_usage=True))),
                      {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200: raise RuntimeError(f"HTTP {r.status}: {r.read(200)!r}")
            while line := r.readline():
                if stop and stop.is_set() or line.startswith(b"data: [DONE]"): return said, read, first
                if not line.startswith(b"data:"): continue
                f = json.loads(line[5:])
                if "error" in f: raise RuntimeError(str(f["error"])[:200])
                read = (f.get("usage") or {}).get("prompt_tokens") or read
                for ch in f.get("choices", []):
                    if t := ch["delta"].get("content"):
                        said += t; first = first or time.monotonic() - t0
                        if wrote: wrote.set()
            raise RuntimeError("the stream ended before its [DONE]")
        finally:
            c.close()

    def end(self):
        if self.proc.poll() is None: self.proc.send_signal(signal.SIGTERM)
        try: self.proc.wait(90)
        except subprocess.TimeoutExpired: self.proc.kill(); self.proc.wait()


class Code:
    """Code without an end: this tree's own, each piece from where the last one ended"""
    def __init__(self):
        files = sorted(p for d, e in (("front", "*.py"), ("tools", "*.cpp"), ("src", "*.*")) for p in Path(d).glob(e))
        self.code, self.at = "\n".join(p.read_text(errors="replace") for p in files), 0

    def piece(self, tokens):
        n = int(tokens * 3.3)
        if self.at + n > len(self.code): self.at = 0
        self.at += n
        return self.code[self.at - n:self.at]


def run(s, arm, rows):
    code, lock, stop, talks = Code(), threading.Lock(), threading.Event(), []
    def writes(k, wrote):
        n = 0
        while not stop.is_set():
            n += 1
            try: s.ask([dict(role="user", content=f"(Copy {n}.) {WRITE[k]}")], 6000, stop, wrote)
            except Exception as e:
                rows.append(dict(what=f"writer {k}", arm=arm, error=repr(e))); return wrote.set()
    for k in range(TALKS):
        talks.append([dict(role="user", content=f"You are helper {k}. Answer every message with one word.\n" + code.piece(1500))])
        s.ask(talks[k], 1); talks[k].append(dict(role="assistant", content="Yes"))
    begun = [threading.Event() for _ in range(WRITERS)]
    writers = [threading.Thread(target=writes, args=x) for x in enumerate(begun)]
    for w in writers: w.start()
    for b in begun: b.wait(120)
    fast = 100 if quick else 1
    for number, (kind, k) in enumerate([("long", k) for k in range(LONGS)] + [("pair", k) for k in range(PAIRS)]):
        rng, left, over, busy, shorts = random.Random(number), [1 if kind == "long" else 2], threading.Event(), [None] * TALKS, []
        prompts = [f"This is project number {number}, part {w}.\n" + code.piece(LONG) + "\nSay yes." for w in range(left[0])]
        def long(w):
            time.sleep(w * BEHIND / fast)
            try:
                _, read, first = s.ask([dict(role="user", content=prompts[w])], 1)
                rows.append({"arm": arm, kind: k, "which": w, "whole": first, "read": read})
            except Exception as e: rows.append(dict(what=f"long read {number}, {w}", arm=arm, error=repr(e)))
            with lock:
                left[0] -= 1
                if not left[0]: over.set()
        def short(t, more):
            talks[t].append(dict(role="user", content="And this?\n" + more))
            try:
                _, _, first = s.ask(talks[t], 1)
                with lock: rows.append({"arm": arm, kind: k, "first": first})
            except Exception as e: rows.append(dict(what=f"a short turn of {t}", arm=arm, error=repr(e)))
            talks[t].append(dict(role="assistant", content="Yes"))
        L = [threading.Thread(target=long, args=(w,)) for w in range(len(prompts))]; due = time.monotonic() + .7 / fast; n = 0
        for x in L: x.start()
        while not over.wait(max(0, due - time.monotonic())):
            t = n % TALKS
            if busy[t] is None or not busy[t].is_alive():      # (a conversation's next turn comes behind its last)
                busy[t] = threading.Thread(target=short, args=(t, code.piece(100))); busy[t].start(); shorts.append(busy[t])
            n += 1; due += rng.uniform(.9, 2.1) / fast
        for x in [*L, *shorts]: x.join(120)
    stop.set()
    for w in writers: w.join(60)


def main(label):
    rows, t0 = [], time.monotonic()
    def say(line):
        print(line, flush=True)
        with open(out / "summary.txt", "a") as f: f.write(line + "\n")
    for arm in (0, 1):
        s = Server(f"{label}{arm}", bool(arm))
        try: run(s, arm, rows)
        finally: s.end()
        say(f"{'in order' if arm else 'without'}: ready after {s.ready:.0f} s, {sum('first' in r for r in rows if r['arm'] == arm)} short turns beside {sum('whole' in r for r in rows if r['arm'] == arm)} long reads, {2 * PAIRS} of them two at once")
        (out / f"{label}.rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    lines, wrong = judge(rows)
    for l in lines: say(l)
    if quick: wrong = [w for w in wrong if "is allowed" not in w]      # (a stand-in's times say nothing)
    for w in wrong[:20]: say("BROKEN: " + w)
    say(f"{'the rule is broken' if wrong else 'as the rule wants it'}, {time.monotonic() - t0:.0f} s")
    return bool(wrong)


if __name__ == "__main__": sys.exit(main(sys.argv[1]))
