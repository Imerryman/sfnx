"""Several streams at once, and none of them has a word of another's: the real StrataEngine and Service over HTTP, the stand-in engine of front/test_parallel.py behind them.

Each request asks for a word of its own (TAG=<letter>: "a00 a01 ... a39 ").  Clients leave when they like, and whoever comes next has their slot at once.  The same on the cards,
with DeepSeek's own answers held against those it gives alone: serve/ds41/mixed.sh.

    python -m pytest -q front/test_mixed_streams.py
"""
import http.client
import json
import random
import threading
import time
import unittest

from front import test_parallel as tp

LETTERS = "abcdefghijklmnopqrstuvwxyz"


def words(c):
    return "".join(f"{c}{i:02d} " for i in range(40))


def until(true, what, seconds=20.0):
    end = time.monotonic() + seconds
    while not true():
        if time.monotonic() > end:
            raise AssertionError(f"never: {what}")
        time.sleep(0.005)


class Mixed(tp.FakeEngineCase):
    def ask(self, text, most=400, leave=None):
        """-> (what came, whether that is all of it).  `leave`: hangs up once so many characters are there, or at once for 0."""
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=60)
        got = ""
        try:
            c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": text}], "max_tokens": most, "stream": True,
                                                                  "reasoning_effort": "none"}), {"Content-Type": "application/json"})
            if leave == 0:
                return got, False
            r = c.getresponse()
            self.assertEqual(r.status, 200)
            while line := r.readline():
                if line.startswith(b"data: [DONE]"):
                    return got, True
                if line.startswith(b"data:"):
                    said = json.loads(line[5:])
                    if "error" in said:
                        raise AssertionError(said["error"])
                    got += said["choices"][0]["delta"].get("content") or ""
                    if leave is not None and len(got) >= leave:
                        return got, False
            raise AssertionError("the stream ended before its [DONE]")
        finally:
            c.close()

    def in_threads(self, *what):
        """Each on a thread of its own; the first thing that goes wrong in one of them is the test's."""
        wrong = []

        def run(f):
            try:
                f()
            except Exception as e:                      # noqa: BLE001 - the test looks at it
                wrong.append(e)
        threads = [threading.Thread(target=run, args=(f,)) for f in what]
        for t in threads:
            t.start()
        return lambda: ([t.join(120) for t in threads], [self.fail(repr(e)) for e in wrong[:1]], self.assertFalse(any(t.is_alive() for t in threads), "it hangs"))

    def at_rest(self):
        """Nobody holds a slot or the lines, nobody waits, and the engine is the one it was."""
        e = self.engine
        until(lambda: not (any(e.slot_busy) or e.waiting or e.slot_releasing or e.ctl.locked()), "that all is given back")
        self.assertEqual((e.wait_lens, e.slot_claims, e.slot_releasing, e.ctl.locked(), e.proc.pid), ([], set(), set(), False, self.pid))

    def up(self, slots, **k):
        self.start(slots, **k)
        self.pid = self.engine.proc.pid

    def test_one_of_those_that_wait_goes_away(self):
        """A long prompt is read beside a stream that writes, and three requests wait behind it.  One of their clients leaves: it is gone within a second or so, the engine hears nothing of it,
        and neither the read, the stream nor the other two notice."""
        self.up(3, more=["--pace", "0.1"])
        e, out = self.engine, {}

        def read():                                     # tokens of the long prompt so far
            c = e.run.work.command
            return c["read"] if c and c["prompt"] > 2000 else 0

        def ask(k, *a, **kw):
            return lambda: out.update({k: self.ask(*a, **kw)})
        # (as long as each other, so that none of them has the read give way)
        done = [self.in_threads(ask("writes", "TAG=a"))]
        until(lambda: any(e.slot_busy) or e.ctl.locked(), "the stream")
        done.append(self.in_threads(ask("reads", "TAG=b " + "x" * 2000)))
        until(read, "the long read")
        done.append(self.in_threads(ask("waits 1", "TAG=c " + "y" * 1500)))
        until(lambda: e.waiting == 1, "the first that waits")
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=60)
        c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "TAG=z " + "z" * 1500}], "max_tokens": 400, "stream": True,
                                                              "reasoning_effort": "none"}), {"Content-Type": "application/json"})
        until(lambda: e.waiting == 2, "the one that will leave")
        done.append(self.in_threads(ask("waits 2", "TAG=d " + "w" * 1500)))
        until(lambda: e.waiting == 3, "the last that waits")
        order, sofar = [x[1] for x in e.wait_lens], read()
        c.close()
        t0 = time.monotonic()
        until(lambda: e.waiting == 2, "that it is gone")
        self.assertLess(time.monotonic() - t0, 3)
        self.assertEqual([x[1] for x in e.wait_lens], [order[0], order[2]])
        until(lambda: read() > sofar > 0, "that the read goes on")
        for d in done:
            d()
        self.assertEqual(out, {"writes": (words("a"), True), "reads": (words("b"), True), "waits 1": (words("c"), True), "waits 2": (words("d"), True)})
        self.assertNotIn("YIELD ", self.log.read_text())
        self.at_rest()

    def test_streams_at_random(self):
        """Eight clients on four slots, and on six: whole answers, cut ones, answers of one token, long prompts that give way, and clients that leave at any point.  All that anybody gets is the
        beginning of its own.  Also with an engine that takes a while to say that a stopped request is over: nobody else has its slot or its turn before."""
        for slots, seed, late in ((4, 1, False), (6, 2, False), (4, 3, True)):
            with self.subTest(slots=slots, late=late):
                self.up(slots, reuse=True, slot_cache=seed == 2, more=["--pace", "0.004", *["--late"] * late])
                kinds, lock = {}, threading.Lock()

                def client(k):
                    r = random.Random(100 * seed + k)

                    def run():
                        for n in range(14):
                            c = LETTERS[(k * 14 + n) % 26]
                            kind = r.choice(("whole", "cut", "one", "long", "leaves", "leaves", "leaves at once"))
                            most = {"whole": 400, "one": 1, "long": 40}.get(kind, r.randrange(2, 60))
                            leave = 0 if kind == "leaves at once" else r.randrange(1, most) if kind == "leaves" else None
                            got, whole = self.ask(f"TAG={c} " + "x" * (r.randrange(300, 1200) if kind == "long" else r.randrange(5)), most, leave)
                            self.assertEqual(got, words(c)[:len(got)], (k, n, kind))
                            if leave is None:
                                self.assertEqual((whole, len(got)), (True, min(most, 160)), (k, n, kind))
                            with lock:
                                kinds[kind] = kinds.get(kind, 0) + 1
                    return run
                self.in_threads(*(client(k) for k in range(8)))()
                self.assertEqual((sum(kinds.values()), len(kinds)), (8 * 14, 6), kinds)
                self.at_rest()
                self.assertNotIn("REFUSED", self.log.read_text())       # (a request for a slot that is not free yet)
                self.assertEqual(self.ask("TAG=q"), (words("q"), True))
                self.tearDown()

    def test_one_token_answers_between_long_ones(self):
        """Two long streams, and beside them one request after another that wants a single token: each has its own first one, and the long ones are what they are alone."""
        self.up(4)
        out, over = {}, threading.Event()

        def long(c):
            return lambda: out.update({c: self.ask(f"TAG={c}")})

        def short(first):
            def run():
                n = 0
                while not over.is_set():
                    c = LETTERS[2 + (first + 2 * n) % 24]
                    self.assertEqual(self.ask(f"TAG={c}", 1), (c, True))
                    n += 1
                out[first] = n
            return run
        both, shorts = self.in_threads(long("a"), long("b")), self.in_threads(short(0), short(1))
        both()
        over.set()
        shorts()
        self.assertEqual((out["a"], out["b"]), ((words("a"), True), (words("b"), True)))
        self.assertGreater(min(out[0], out[1]), 5)
        self.at_rest()


if __name__ == "__main__":
    unittest.main()
