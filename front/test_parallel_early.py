"""A request that is answered as its read begins (FNX_DS41_READ_LINE): the next one comes while it is still being read, and all that
follows goes by the slot. The real StrataEngine and Service over HTTP; the fake engine is front/test_parallel.py's, with --early."""
import http.client
import json
import threading
import time
import unittest
from unittest import mock

from front.server import StrataEngine
from front.test_parallel import FakeEngineCase


class AnsweredEarly(FakeEngineCase):
    TEXT = "a question of some length, so that reading it takes a while and the next one is there before it has been read, "

    def go(self, texts, apart=0.03):
        out, errors = {}, []

        def one(t):
            try:
                out[t] = self.chat(t)["choices"][0]["message"]["content"]
            except Exception as e:   # noqa: BLE001 - reported below
                errors.append(e)
        threads = [threading.Thread(target=one, args=(t,)) for t in texts]
        for th in threads:
            th.start()
            time.sleep(apart)
        for th in threads:
            th.join(30)
        self.assertEqual(errors, [])
        return out

    def on_their_way(self):   # how many reads were on their way as each request came in
        return [int(x.split()[2]) for x in self.log.read_text().splitlines() if x.startswith("EARLY")]

    def test_the_next_request_comes_while_one_is_being_read(self):
        self.start(4, more=("--nosolo", "--early", "--pace", "0.06"))
        texts = [f"{self.TEXT}{k}" for k in ("one", "two", "three", "four")]
        out = self.go(texts)
        self.assertEqual(out, dict.fromkeys(texts, "ok, done."))
        self.assertEqual(max(self.on_their_way()), 1)      # (two at most, the one that comes in with them)
        # its answer is no first token: that comes once its read is through
        with self.svc.status_lock:
            self.assertEqual(self.svc.live_reqs, {})
            self.assertTrue(all(r["first_engine_token_s"] > 0.2 for r in self.svc.history), self.svc.history)
            new = sum(r["prompt_tokens"] - (r.get("reused") or 0) for r in self.svc.history)
        work = self.svc.engine.run.work                    # what was new in each counts as read, once, and nothing is left to be read
        self.assertEqual((work.in_line, work.look().to_read, work.read), (True, 0, new))

    def test_the_reads_time_comes_with_the_end(self):
        """The DONE said 0 ms. A reply that is cut, and one that ends by its stop token (which the consumer leaves at, #1869)."""
        self.start(4, more=("--nosolo", "--early", "--pace", "0.01"))
        self.assertEqual(self.chat("LONGREPLY " + self.TEXT, max_tokens=8)["timings"]["prompt_ms"], 480.5)
        with mock.patch.object(StrataEngine, "eos_ids", new_callable=mock.PropertyMock, return_value={257}):
            self.assertEqual(self.chat(self.TEXT)["timings"]["prompt_ms"], 480.5)

    def test_a_client_that_leaves_before_its_first_token(self):
        self.start(2, more=("--nosolo", "--early", "--pace", "0.06"))
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=10)
        c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": self.TEXT + "gone"}], "max_tokens": 64,
                                                              "stream": True, "reasoning_effort": "none"}), {"Content-Type": "application/json"})
        deadline = time.time() + 10
        while not self.on_their_way() and time.time() < deadline:
            time.sleep(0.01)
        c.close()
        texts = [f"{self.TEXT}{k}" for k in ("one", "two")]      # (they need both slots, so the one it had is theirs again)
        out = self.go(texts)
        self.assertEqual(out, dict.fromkeys(texts, "ok, done."))
        deadline = time.time() + 15
        while self.svc.live_reqs and time.time() < deadline:
            time.sleep(0.05)
        self.assertEqual(self.svc.live_reqs, {})


class AnsweredEarlyByNumber(AnsweredEarly):
    """The same with every line about a request ending with its number (INFO numbers=1). Two requests are on their way at once, and the front end takes
    a line only for the one whose number it has: an answer, a word or an end with the other's would end the engine."""
    def start(self, slots, more=(), **how):
        return super().start(slots, more=(*more, "--numbers"), **how)

    def test_the_engine_was_spoken_to_with_numbers(self):
        self.start(4, more=("--nosolo", "--early", "--pace", "0.03"))
        engine = self.svc.engine
        self.assertTrue(engine.run.numbers)
        self.go([f"{self.TEXT}{k}" for k in ("one", "two", "three")])
        self.assertIsNone(engine.run.why)      # (nothing ended it)


if __name__ == "__main__":
    unittest.main()
