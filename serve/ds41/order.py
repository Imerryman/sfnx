"""Do short turns beside a long read get their first word sooner with reads_in_order? python3 serve/ds41/order.py LABEL (order.sh, on the cards; two loads, about 18 minutes)

serve/sfnx-ds41-8card.json as it is served, first without the setting, then with it. The same is asked of both servers, at the same moments: two clients write long texts, three conversations each
come with a short turn at uneven times (about 100 new tokens, one word for an answer), and eight prompts of about 24,000 tokens are read one after another, each a text of its own.

The rule, written down before the first run (24 December 2026): with the setting 19 in 20 of the short turns' first words come at least 10% sooner, and a long read takes at most 15% more time a token.
Two loads differ by up to 4% by themselves. The ranges come from drawing whole long reads, each with the short turns beside it, 2,000 times.

Exit 1 when the rule is broken, or a request failed. Every request: /out/LABEL.rows.jsonl."""
import http.client, json, os, random, shutil, signal, statistics as st, subprocess, sys, threading, time
from pathlib import Path

out, PROFILE, quick = Path(os.environ.get("OUT", "/out")), "serve/sfnx-ds41-8card.json", bool(os.environ.get("REHEARSAL"))
LONGS, LONG, WRITERS, TALKS, SOONER, DEARER = (2 if quick else 8), 24_000, 2, 3, 10.0, 15.0
WRITE = ("Write a novel's first five chapters, at least 6,000 words, with long dialogues. Do not stop before the fifth chapter has ended.",
         "Write a complete handbook on repairing bicycles for beginners, at least 6,000 words, every step explained, no summary.")


def in_20(v):
    """What 19 in 20 of these stay under"""
    v = sorted(v); return v[min(len(v) - 1, int(len(v) * .95))]


def judge(rows, draws=2000):
    """rows: dict(arm 0 or 1, long, first s) of a short turn, dict(arm, long, whole s, read tokens) of a long read -> the lines to print, and what breaks the rule"""
    lines, wrong = [], [f"{r['what']}: {r['error']}" for r in rows if r.get("error")]
    turns = [{}, {}]; reads = [{}, {}]
    for r in rows:
        if r.get("error"): continue
        if "whole" in r: reads[r["arm"]][r["long"]] = r["whole"] / r["read"] * 1e3
        else: turns[r["arm"]].setdefault(r["long"], []).append(r["first"])
    both = sorted(set(reads[0]) & set(reads[1]) & set(turns[0]) & set(turns[1]))
    if len(both) < 2: return lines, wrong + [f"only {len(both)} long reads with short turns on both sides"]
    rng, change = random.Random(1), lambda f, a, b: 100 * (f(b) / f(a) - 1)
    flat = lambda arm, which: [x for k in which for x in turns[arm][k]]
    drawn = [[rng.choice(both) for _ in both] for _ in range(draws)]
    for what, f, side in (("first word, 19 in 20 within", in_20, flat), ("first word, mean", st.mean, flat), ("a long read, ms a token", st.mean, lambda arm, which: [reads[arm][k] for k in which])):
        a, b = side(0, both), side(1, both)
        d = sorted(change(f, side(0, w), side(1, w)) for w in drawn)
        now, unit = change(f, a, b), "" if "token" in what else " s"
        lines.append(f"{what}: {f(a):.2f}{unit} -> {f(b):.2f}{unit}, {now:+.0f}% (95 in 100: {d[int(draws * .025)]:+.0f} to {d[int(draws * .975)]:+.0f}); {len(a)} and {len(b)} of them")
        if "19 in 20" in what and now > -SOONER: wrong.append(f"19 in 20 first words only {-now:.0f}% sooner")
        if "token" in what and now > DEARER: wrong.append(f"a long read takes {now:.0f}% more time a token")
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
    for number in range(LONGS):
        over, rng, prompt, shorts, busy = threading.Event(), random.Random(number), f"This is project number {number}.\n" + code.piece(LONG) + "\nSay yes.", [], [None] * TALKS
        def long():
            try:
                _, read, first = s.ask([dict(role="user", content=prompt)], 1)
                rows.append(dict(arm=arm, long=number, whole=first, read=read))
            except Exception as e: rows.append(dict(what=f"long read {number}", arm=arm, error=repr(e)))
            over.set()
        def short(k, more):
            talks[k].append(dict(role="user", content="And this?\n" + more))
            try:
                _, _, first = s.ask(talks[k], 1)
                with lock: rows.append(dict(arm=arm, long=number, first=first))
            except Exception as e: rows.append(dict(what=f"a short turn of {k}", arm=arm, error=repr(e)))
            talks[k].append(dict(role="assistant", content="Yes"))
        L = threading.Thread(target=long); due = time.monotonic() + .7 / (100 if quick else 1); L.start(); n = 0
        while not over.wait(max(0, due - time.monotonic())):
            k = n % TALKS
            if busy[k] is None or not busy[k].is_alive():      # (a conversation's next turn comes behind its last)
                busy[k] = threading.Thread(target=short, args=(k, code.piece(100))); busy[k].start(); shorts.append(busy[k])
            n += 1; due += rng.uniform(.9, 2.1) / (100 if quick else 1)
        for t in [L, *shorts]: t.join(120)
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
        say(f"{'in order' if arm else 'without'}: ready after {s.ready:.0f} s, {sum('first' in r for r in rows if r['arm'] == arm)} short turns beside {sum('whole' in r for r in rows if r['arm'] == arm)} long reads")
        (out / f"{label}.rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    lines, wrong = judge(rows)
    for l in lines: say(l)
    if quick: wrong = [w for w in wrong if "sooner" not in w and "more time" not in w]      # (a stand-in's times say nothing)
    for w in wrong[:20]: say("BROKEN: " + w)
    say(f"{'the rule is broken' if wrong else 'as the rule wants it'}, {time.monotonic() - t0:.0f} s")
    return bool(wrong)


if __name__ == "__main__": sys.exit(main(sys.argv[1]))
