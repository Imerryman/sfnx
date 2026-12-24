"""#465 (part 2): the parallel slots when a long prompt gives way, a window fails, a slot leaks or a conversation returns.

The same fake engine and helpers as front/test_parallel.py (FakeEngineCase); split out because the whole file took
about two minutes in one piece."""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock
from front import test_parallel as tp
from front.server import EngineDied, StrataEngine, main, rest_of


class ParallelServiceYield(tp.FakeEngineCase):
    """Requests that give way to each other, and what happens to a slot when the engine misbehaves."""

    def test_a_long_prompt_gives_way_to_a_short_one(self):
        """#656: a long solo prompt read gives way at a chunk boundary; the short request is answered first, then the
        long one goes on (in the slot its part waited in) and is answered too."""
        self.start(2)
        long_q, short_q = "long " * 600, "short"
        res = self.race(long_q, short_q)
        self.assertEqual(res[long_q][0], "ok, done.")
        self.assertEqual(res[short_q][0], "ok, done.")
        # the long read takes ~1 s (3,000 tokens, 32 a chunk, 10 ms a chunk): the short one did not wait for it
        self.assertLess(res[short_q][1], res[long_q][1] - 0.5, res)
        log = self.log.read_text().splitlines()
        self.assertTrue(any(x.startswith("YIELD ") for x in log), log)
        with self.svc.status_lock:
            self.assertEqual(len(self.svc.history), 2)
        self.assertFalse(any(self.engine.slot_busy))

    def test_the_way_is_asked_between_far_apart_progress_lines(self):
        """#656 when the PP lines come far apart (the pipelined groups' read in pieces of one chunk: one PP per piece,
        at its end): the BYIELD goes out while the engine is quiet, so the read gives way at the first boundary after
        the short request came.  Asked only at a PP line, it reached the engine after that boundary's check and the
        read gave way one piece later."""
        self.start(2, more=["--pp-every", "80"])   # a boundary every 80 chunks (~0.8 s): one in this read
        long_q, short_q = "long " * 600, "short"
        res = self.race(long_q, short_q)
        self.assertEqual(res[long_q][0], "ok, done.")
        self.assertEqual(res[short_q][0], "ok, done.")
        yields = [x for x in self.log.read_text().splitlines() if x.startswith("YIELD ")]
        self.assertEqual([int(x.split()[2]) for x in yields], [80 * 32], yields)

    def test_three_requests_long_long_short_do_not_deadlock(self):
        """ENGINE_REVIEW finding 1 (0.1.41 check): two long prompts fill both slots, a short one arrives a moment later
        and wants one of them (the yield path).  The reviewer's repro: long, long, short at 0.25 s steps.  Every
        request must be answered; none may wait on the control lock that the yielding read holds."""
        self.start(2)
        texts = ["long " * 600, "lung " * 600, "short"]
        res, errors = {}, []

        def go(t):
            t0 = time.time()
            try:
                r = self.chat(t, max_tokens=64)
                res[t] = (r["choices"][0]["message"]["content"], time.time() - t0)
            except Exception as e:      # noqa: BLE001 - a timeout is the failure this test looks for
                errors.append((t[:6], repr(e)))
        threads = []
        for t in texts:
            th = threading.Thread(target=go, args=(t,))
            th.start()
            threads.append(th)
            time.sleep(0.25)
        for th in threads:
            th.join(45)
        self.assertFalse(any(th.is_alive() for th in threads), "a request never finished (deadlock)")
        self.assertEqual(errors, [])
        self.assertEqual(sorted(r[0] for r in res.values()), ["ok, done."] * 3)
        self.assertFalse(any(self.engine.slot_busy))
        with self.svc.status_lock:
            self.assertEqual(len(self.svc.history), 3)

    def test_an_admission_gives_way_too(self):
        """The same while another request decodes in a slot: the long one is being admitted, a short one waits."""
        self.start(3)
        bg = threading.Thread(target=lambda: self.chat("background", max_tokens=60))
        bg.start()
        time.sleep(0.05)
        long_q, short_q = "long " * 600, "short"
        res = self.race(long_q, short_q)
        bg.join(30)
        self.assertEqual(res[long_q][0], "ok, done.")
        self.assertLess(res[short_q][1], res[long_q][1] - 0.5, res)
        log = self.log.read_text().splitlines()
        self.assertTrue(any(x.startswith("YIELD ") for x in log), log)
        self.assertFalse(any(self.engine.slot_busy))

    def test_an_admission_is_asked_between_far_apart_progress_lines(self):
        """As above for a read admitted beside a decoding slot (BGEN, `ask()`): with one PP line per 80 chunks the
        short request's BYIELD still reaches the first boundary."""
        self.start(3, more=["--pp-every", "80"])
        bg = threading.Thread(target=lambda: self.chat("LONGREPLY background", max_tokens=60))
        bg.start()
        time.sleep(0.05)
        long_q, short_q = "long " * 600, "short"
        res = self.race(long_q, short_q)
        bg.join(30)
        self.assertEqual(res[long_q][0], "ok, done.")
        self.assertEqual(res[short_q][0], "ok, done.")
        log = self.log.read_text().splitlines()
        admitted = [x.split() for x in log if x.startswith("BGEN ") and int(x.split()[2]) > 2600]
        self.assertTrue(admitted, log)                                 # the long read was an admission
        yields = [x.split()[1:] for x in log if x.startswith("YIELD ")]
        self.assertEqual(yields[:1], [[admitted[0][1], str(80 * 32)]], log)
        self.assertFalse(any(self.engine.slot_busy))

    def test_who_comes_is_seen_at_once(self):
        """giveway_wake: pieces of 0.4 s, so the reading request never has its half a second of silence, and a short one comes in the first of them. The read gives way
        at that piece's end. Asked at the progress line there, it was a moment too late and read the next piece as well."""
        self.start(2, more=["--pp-every", "5", "--pace", "0.08"])
        self.engine.giveway_wake = True
        long_q, short_q = "long " * 200, "short"
        res = self.race(long_q, short_q)
        self.assertEqual([res[long_q][0], res[short_q][0]], ["ok, done."] * 2)
        yields = [x for x in self.log.read_text().splitlines() if x.startswith("YIELD ")]
        self.assertEqual([int(x.split()[2]) for x in yields], [5 * 32], yields)

    def test_nobody_is_woken_for_whom_nothing_changes(self):
        """giveway_wake with the engine free, with one that is as long, and beside a request that writes alone: the words are the same and no read gives way."""
        self.start(2)
        self.engine.giveway_wake = True
        for first, second in (("LONGREPLY one", "short"), ("long " * 200, "lung " * 200)):
            with self.subTest(second=second[:9]):
                self.assertTrue(all(r[0] for r in self.race(first, second).values()))
        self.assertEqual(self.chat("alone")["choices"][0]["message"]["content"], "ok, done.")
        self.assertFalse(any(x.startswith("YIELD ") for x in self.log.read_text().splitlines()))
        self.assertFalse(any(self.engine.slot_busy))

    def test_the_wakes_setting(self):
        for cfg, env, on in (({}, "", False), ({"giveway_wake": True}, "", True), ({"giveway_wake": 1}, "", False), ({}, "1", True), ({"giveway_wake": False}, "1", False)):
            with self.subTest(cfg=cfg, env=env), mock.patch.object(StrataEngine, "giveway_wake", None), tempfile.TemporaryDirectory() as d, \
                    mock.patch.dict(os.environ, {"FNX_GIVEWAY_WAKE": env}), \
                    mock.patch("front.server.serve", side_effect=InterruptedError), mock.patch("front.server.lifeline.install_stop_handlers"):
                path = Path(d) / "run.json"
                path.write_text(json.dumps(cfg))
                with self.assertRaises(InterruptedError):
                    main(["--engine", "mock", "--config", str(path), "--port", "0"])
                self.assertIs(StrataEngine.giveway_wake, on)

    def shorts_beside_a_long_read(self, times):
        """Four short requests, one after another, while a prompt of about a second is read: how often that gave way."""
        self.start(2)
        self.engine.YIELDS_MAX = times
        long = threading.Thread(target=lambda: self.chat("long " * 750, max_tokens=64))
        long.start()
        for k in range(4):
            time.sleep(0.15)
            self.assertEqual(self.chat(f"short {k}", max_tokens=64)["choices"][0]["message"]["content"], "ok, done.")
        long.join(30)
        self.assertFalse(long.is_alive())
        self.assertFalse(any(self.engine.slot_busy))
        return sum(x.startswith("YIELD ") for x in self.log.read_text().splitlines())

    def test_a_read_gives_way_twice(self):
        self.assertEqual(self.shorts_beside_a_long_read(2), 2)

    def test_a_read_gives_way_as_often_as_it_is_told(self):
        """giveway_times: agents' short turns go before a read of a minute, not two of them."""
        self.assertGreater(self.shorts_beside_a_long_read(10), 2)

    # giveway_new_tokens and a chat that is answered alone: it runs on the solo path, so no slot holds it, but the engine does.
    # The chat is longer than half of the other prompt: by lengths its next turn waits for all of that one's read
    CHAT = [{"role": "user", "content": "word " * 440}]

    def _alone(self, **more):
        self.start(2, engine_log=True, more=["--convcache"], **more)
        self.engine.giveway_new = True
        self.engine.TURN_ID = 256                       # the test tokenizer's <|im_start|>
        reply = self.chat(self.CHAT)["choices"][0]["message"]["content"]
        self.assertFalse(any(self.engine.slot_held))    # solo
        return self.CHAT + [{"role": "assistant", "content": reply}, {"role": "user", "content": "and then?"}]

    def _behind_a_long_read(self, messages):
        """`messages` sent while a cold prompt is read: whether that read gave way, and by how much they ended before it."""
        ended = {}
        cold = threading.Thread(target=lambda: (self.chat("long " * 600), ended.setdefault("cold", time.time())))
        cold.start()
        time.sleep(0.15)
        self.chat(messages)
        ended["turn"] = time.time()
        cold.join(30)
        return any(x.startswith("YIELD ") for x in self.log.read_text().splitlines()), ended["cold"] - ended["turn"]

    def test_a_long_read_gives_way_to_the_next_turn_of_a_chat_answered_alone(self):
        gave_way, before = self._behind_a_long_read(self._alone())
        self.assertTrue(gave_way)
        self.assertGreater(before, 0.3)

    def test_but_not_to_another_conversation_as_long(self):
        turn = self._alone()
        other = [{"role": "user", "content": "work " * 440}, *turn[1:]]
        gave_way, before = self._behind_a_long_read(other)
        self.assertFalse(gave_way)
        self.assertLess(before, 0)

    def test_nor_once_the_engine_has_evicted_the_chat(self):
        turn = self._alone()
        self.chat("EVICT=%05d" % len(self.engine.answered[0]))
        gave_way, before = self._behind_a_long_read(turn)
        self.assertFalse(gave_way)
        self.assertLess(before, 0)

    def test_nor_after_the_engine_was_started_again(self):
        turn = self._alone()
        with self.fake():
            self.engine.restart()
        self.engine.giveway_new = True
        gave_way, before = self._behind_a_long_read(turn)
        self.assertFalse(gave_way)
        self.assertLess(before, 0)

    def test_an_answer_from_a_slot_counts_too(self):
        """... once another request has taken that slot: the engine keeps the conversation in its cache."""
        self.start(2, engine_log=True, more=["--convcache"])
        self.engine.giveway_new = True
        self.engine.TURN_ID = 256
        beside = threading.Thread(target=lambda: self.chat("LONGREPLY " * 30, max_tokens=60))
        beside.start()
        time.sleep(0.15)
        reply = self.chat(self.CHAT)["choices"][0]["message"]["content"]
        beside.join(30)
        self.assertTrue(any(x.startswith("BGEN ") and int(x.split()[2]) > 2000 for x in self.log.read_text().splitlines()))
        for b in range(2):
            self.engine.slot_held[b] = []
        self.log.write_text("")
        gave_way, before = self._behind_a_long_read(self.CHAT + [{"role": "assistant", "content": reply}, {"role": "user", "content": "and then?"}])
        self.assertTrue(gave_way)
        self.assertGreater(before, 0.3)

    def test_a_one_off_request_that_ends_without_a_word_leaves_nothing_to_count_on(self):
        """It may have taken the lane of a conversation that the engine then does not keep, and does not say which."""
        self._alone()
        self.assertEqual(len(self.engine.answered), 1)
        for one_off in (False, True):                   # (any other request: the engine parks what the lane held)
            cancel = threading.Event()
            threading.Timer(0.2, cancel.set).start()
            said = [t for t in self.engine.generate([1] * 3000, 8, {"strata_checkpoint": not one_off}, cancel) if t is not None]
            self.assertEqual(said, [])
            self.assertEqual(len(self.engine.answered), 0 if one_off else 1)

    def test_nothing_is_kept_with_the_setting_off(self):
        self.start(2, engine_log=True, more=["--convcache"])
        with mock.patch.object(StrataEngine, "_note_answered") as note:
            self.chat(self.CHAT)
        note.assert_not_called()

    def test_a_read_gives_way_twice_at_most_whatever_becomes_of_the_others(self):
        """Short requests that the engine refuses cost the read nothing but the way it gave: the third still waits it out."""
        self.start(2)
        read = threading.Thread(target=self.chat, args=("long " * 600,))
        read.start()
        took = {}

        def ask(k):
            t0 = time.time()
            with self.assertRaises(urllib.error.HTTPError):
                self.chat(f"REFUSEME {k}")
            took[k] = time.time() - t0
        short = []
        for k in range(4):
            time.sleep(0.12)
            short.append(threading.Thread(target=ask, args=(k,)))
            short[-1].start()
        for t in (read, *short):
            t.join(30)
        self.assertEqual(sum(x.startswith("YIELD ") for x in self.log.read_text().splitlines()), 2)
        self.assertGreater(min(took[2], took[3]), max(took[0], took[1]) + 0.3, took)

    def test_no_way_given_to_a_long_one(self):
        """Two prompts of about the same length: no BYIELD (it only goes to a much shorter one)."""
        self.start(2)
        res = self.race("long " * 600, "lung " * 600)
        self.assertEqual(sorted(r[0] for r in res.values()), ["ok, done."] * 2)
        self.assertFalse(any(x.startswith("YIELD ") for x in self.log.read_text().splitlines()))

    def test_no_way_given_to_a_long_one_between_far_apart_progress_lines(self):
        """The ask between PP lines keeps the rule: a waiting request about as long gets no BYIELD there either."""
        self.start(2, more=["--pp-every", "80"])
        res = self.race("long " * 600, "lung " * 600)
        self.assertEqual(sorted(r[0] for r in res.values()), ["ok, done."] * 2)
        self.assertFalse(any(x.startswith("YIELD ") for x in self.log.read_text().splitlines()))

    def test_left_alone_it_goes_back_to_the_solo_path(self):
        """A request decoding in a slot whose neighbour finished goes back to the solo path (MTP drafts), continued
        from its slot - only with an engine that keeps the slots' conversations (INFO slot_cache=1)."""
        self.start(2, slot_cache=True)
        res = {}
        long = threading.Thread(target=lambda: res.setdefault("long", self.chat("LONGREPLY please", max_tokens=200)))
        long.start()
        time.sleep(0.05)
        short = self.chat("short", max_tokens=200)
        long.join(30)
        self.assertEqual(short["choices"][0]["message"]["content"], "ok, done.")
        self.assertEqual(res["long"]["choices"][0]["message"]["content"], "ok, " + "la " * 15 + "done.")
        kinds = [x.split()[0] for x in self.log.read_text().splitlines()]
        # solo, then both in slots, then the long one alone again: a GEN after the BGENs
        self.assertIn("BGEN", kinds)
        self.assertEqual(kinds[-1], "GEN", kinds)
        self.assertFalse(any(self.engine.slot_busy))
        with self.svc.status_lock:
            self.assertEqual(len(self.svc.history), 2)

    def test_without_a_solo_path_every_request_stays_in_its_slot(self):
        """INFO solo=0: a request alone starts in a slot, and one whose neighbour finished goes on in it."""
        self.start(2, slot_cache=True, more=["--nosolo"])
        res = {}
        long = threading.Thread(target=lambda: res.setdefault("long", self.chat("LONGREPLY please", max_tokens=200)))
        long.start()
        time.sleep(0.05)
        short = self.chat("short", max_tokens=200)
        long.join(30)
        self.assertEqual(short["choices"][0]["message"]["content"], "ok, done.")
        self.assertEqual(res["long"]["choices"][0]["message"]["content"], "ok, " + "la " * 15 + "done.")
        self.assertEqual([x.split()[0] for x in self.log.read_text().splitlines()], ["BGEN", "BGEN"])
        self.assertFalse(any(self.engine.slot_busy))

    def test_a_slot_given_back_early_keeps_the_claim_of_the_request_that_took_it_next(self):
        """A request whose consumer left mid-reply hands its slot to the background BDONE wait.  When that BDONE is
        already there, the wait frees the slot at once and a waiting request takes it; the request leaving must not
        then drop the new owner's claim.  On prod it did: the slot looked ownerless, the orphan check freed it while it
        decoded, and the requests sent to it after drained its queue and got refused, until a reader was left behind
        on the slot that split every later reply in it with the next."""
        import front.server as server
        self.start(2)
        e = self.engine
        with e.slot_cv:                                 # slot 1 is someone else's: this request goes to slot 0 (BGEN)
            e.slot_busy[1] = True
            e.slot_claims.add(1)
        g = e.generate(list(b"LONGREPLY please"), 60, {}, threading.Event())
        got = []
        for t in g:
            if t is not None:
                got.append(t)
            if len(got) == 3:
                break
        self.assertEqual(e.slot_live[0]["state"], "decoding")

        class Inline:                                   # the BDONE wait, run at once ...
            def __init__(self, target, daemon=None):
                self.target = target

            def start(self):
                self.target()
                with e.slot_cv:                         # ... and the request that took the freed slot, as pick_slot does
                    self.taken = not e.slot_busy[0]
                    e.slot_busy[0] = True
                    e.slot_claims.add(0)
                Inline.ran = self
        with mock.patch.object(server.threading, "Thread", Inline):
            g.close()                                   # the consumer leaves: BSTOP, freed at its BDONE
        self.assertTrue(Inline.ran.taken, "the BDONE wait did not free the slot")
        self.assertIn(0, e.slot_claims, "the request leaving slot 0 dropped the claim of the one that took it next")

    def _decoding_in_slot_0(self, start):
        """`start()` sends a request; it decodes in slot 0 (slot 1 is held for someone else).  -> its slot's queue."""
        e = self.engine
        with e.slot_cv:
            e.slot_busy[1] = True
            e.slot_claims.add(1)
        th = threading.Thread(target=start, daemon=True)
        th.start()
        deadline = time.time() + 10
        while not (e.slot_live[0] and e.slot_live[0]["state"] == "decoding") and time.time() < deadline:
            time.sleep(0.005)
        self.assertEqual(e.slot_live[0]["state"], "decoding")
        return th

    def test_a_request_whose_slot_went_to_another_ends_with_an_error(self):
        """The reply must not look whole: a 500 that says why (not a dropped connection, nor a short 200)."""
        import front.server as server
        self.start(2)
        out = {}

        def go():
            try:
                out["r"] = self.chat("LONGREPLY please", max_tokens=200)
            except urllib.error.HTTPError as err:
                out["r"] = (err.code, json.loads(err.read().decode()))
        th = self._decoding_in_slot_0(go)
        self.engine.slot_q[0].put(server.SLOT_GONE)
        th.join(20)
        self.assertEqual(out["r"][0], 500, out)
        self.assertIn("given to another request", out["r"][1]["error"]["message"])

    def test_a_streamed_request_whose_slot_went_to_another_ends_with_an_error_event(self):
        import front.server as server
        self.start(2)
        body = {"messages": [{"role": "user", "content": "LONGREPLY please"}], "max_tokens": 200,
                "reasoning_effort": "none", "stream": True}
        lines = []

        def go():
            req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=20) as r:
                lines.extend(x.decode().strip() for x in r if x.strip())
        th = self._decoding_in_slot_0(go)
        self.engine.slot_q[0].put(server.SLOT_GONE)
        th.join(20)
        errors = [json.loads(x[6:]) for x in lines if x.startswith("data: {") and '"error"' in x]
        self.assertEqual(len(errors), 1, lines)
        self.assertIn("given to another request", errors[0]["error"]["message"])
        self.assertEqual(json.loads(lines[-1][6:]), errors[0])          # the last word: no [DONE], as after a whole reply

    def test_a_request_from_an_engine_since_restarted_leaves_the_new_ones_slots_alone(self):
        """A request whose consumer leaves only after the engine was restarted: its slot is the new engine's now, held
        by another request, whose claim and busy flag it must not touch."""
        self.start(2)
        e = self.engine
        with e.slot_cv:
            e.slot_busy[1] = True
            e.slot_claims.add(1)
        g = e.generate(list(b"LONGREPLY please"), 60, {}, threading.Event())
        got = 0
        for t in g:
            got += t is not None
            if got == 3:
                break
        self.assertEqual(e.slot_live[0]["state"], "decoding")
        e.gen += 1                                     # as a restart marks it; the new engine's slot 0 is taken
        with e.slot_cv:
            e.slot_claims.add(0)
        g.close()
        self.assertIn(0, e.slot_claims)
        self.assertTrue(e.slot_busy[0])
        self.assertNotIn(0, e.slot_releasing)

    def test_a_reader_left_on_a_slot_takes_none_of_the_next_requests_tokens(self):
        """A reader still on a slot's queue (a request that never saw its BDONE) must not see the lines of the requests
        the slot goes to after it: on prod it took half of each one's tokens, and its BDONE, which left the next reader."""
        self.start(2)
        stolen = []

        def left_behind(q):
            while True:
                line = q.get()
                if not isinstance(line, str):           # the engine ended, or the slot went to another request
                    return
                stolen.append(line)
        for q in list(self.engine.slot_q):
            threading.Thread(target=left_behind, args=(q,), daemon=True).start()
        res = {}

        def go(k):
            res[k] = self.chat(f"TAG={k} please", max_tokens=200)["choices"][0]["message"]["content"].strip()
        a = threading.Thread(target=go, args=("a",))
        a.start()
        time.sleep(0.15)
        go("b")
        a.join(30)
        self.assertEqual(res, {k: " ".join(f"{k}{i:02d}" for i in range(40)) for k in "ab"})
        self.assertEqual(stolen, [])

    def test_next_turn_goes_back_to_its_slot(self):
        self.start(2)
        a = "conversation A, first turn"
        r1 = {}
        th = threading.Thread(target=lambda: r1.setdefault("x", self.chat("blocker LONGREPLY", max_tokens=200)))
        th.start()
        time.sleep(0.05)
        first = self.chat(a)
        th.join(30)
        deadline = time.time() + 10                     # a slot left at its stop token is freed at its BDONE
        while not [h for h in self.engine.slot_held if h] and time.time() < deadline:
            time.sleep(0.02)
        held = [h for h in self.engine.slot_held if h]
        self.assertTrue(held, "a finished slot request keeps what its slot holds")
        # the held tokens are the prompt and every token fed: all of the reply but its last token
        reply = list(b"ok, done.") + [257]
        mine = [h for h in held if h[-len(reply) + 1:] == reply[:-1] and bytes(x for x in h if x < 256).find(b"conversation A") >= 0]
        self.assertEqual(len(mine), 1, held)
        slot = self.engine.slot_held.index(mine[0])
        self.assertEqual(self.engine.pick_slot(mine[0] + [10, 11]), slot)
        self.assertEqual(first["choices"][0]["message"]["content"], "ok, done.")

    def test_a_failed_window_names_its_error(self):
        # #997 #890: a batch window fails while every request reads its own slot's lines, so no request reads the
        # engine's ERR line before it exits; the server's note on the death gives it instead of a guess
        self.start(2, fail=True)
        errors = []

        def go(t):
            try:
                self.chat(t)
            except urllib.error.HTTPError as e:
                errors.append(e.code)

        threads = [threading.Thread(target=go, args=(t,)) for t in ("first question LONGREPLY", "second question")]
        for th in threads:
            th.start()
            time.sleep(0.05)
        for th in threads:
            th.join(30)
        self.assertEqual(len(errors), 2, errors)
        note = self.engine.death_note()
        self.assertIn("exited (code 1)", note)
        self.assertIn("verify batch: layer 34 never rang (graph finished)", note)

    def test_a_continued_request_reports_its_own_prompt_reuse(self):
        """A request STOPped on the solo path and continued in a slot (or back on the solo path) is sent again as its
        prompt + what it generated, and the engine holds all of that: the usage must still split the request's OWN
        prompt (input_tokens + cache_read_input_tokens = the prompt, input_tokens >= 1).  input_tokens 0 makes Claude
        Code count the prompt twice (message_start's input_tokens + cache_read_input_tokens): "Prompt is too long"
        at half the context."""
        self.start(2, slot_cache=True, reuse=True)
        res = {}
        long = threading.Thread(target=lambda: res.setdefault("long", self.message("LONGREPLY please", 200)))
        long.start()
        time.sleep(0.05)
        self.message("short", 200)
        long.join(30)
        kinds = [x.split()[0] for x in self.log.read_text().splitlines()]
        self.assertIn("BGEN", kinds)                    # it was continued: the case under test
        u = res["long"]["usage"]
        prompt = self.svc.history[[h["output_tokens"] for h in self.svc.history].index(
            max(h["output_tokens"] for h in self.svc.history))]["prompt_total"]
        self.assertGreaterEqual(u["input_tokens"], 1, u)
        self.assertEqual(u["input_tokens"] + u["cache_creation_input_tokens"] + u["cache_read_input_tokens"], prompt, u)
        self.assertEqual(u["cache_read_input_tokens"], 3, u)    # the first read's reuse, not the continuation's

    def test_a_slot_request_ended_by_its_stop_token_reports_the_slot_leg(self):
        """#1869: the consumer leaves at the stop token, before the BDONE: the request kept the admission's one token and
        its few ms.  Its figures are the slot leg's now (finish=stop was the broken case, finish=length read the BDONE)."""
        import front.server as server
        self.start(2, slot_cache=True, reuse=True)
        res = {}
        with mock.patch.object(server, "EOS_IDS", {257}):          # the fake engine's stop token
            a = threading.Thread(target=lambda: res.setdefault("a", self.chat("List three primes please", 200)))
            b = threading.Thread(target=lambda: res.setdefault("b", self.chat("Name two rivers in Germany", 200)))
            a.start(); b.start(); a.join(30); b.join(30)
        self.assertEqual(len(self.svc.history), 2)
        for h in self.svc.history:
            self.assertEqual(h["engine_generated"], h["output_tokens"], h)
            self.assertGreaterEqual(h["decode_ms"], 1.0, h)
        for r in res.values():
            t = r["timings"]
            self.assertEqual(t["prompt_n"] + t["cache_n"], r["usage"]["prompt_tokens"], t)
            self.assertEqual(t["predicted_n"], 10, t)
        self.assertFalse(any(self.engine.slot_busy))                 # the slots are free (no BDONE left for a wait)

    def test_a_request_moved_between_solo_and_slot_keeps_its_totals(self):
        """#1869/#1870: a request that read its prompt and decoded on the solo path, was STOPped when another arrived and
        went on in a slot (its admission copies the held prefix, one token) reports the prompt it read and
        the decode time and tokens of ALL its legs, not the last one's."""
        self.start(2, slot_cache=True, reuse=True)
        res = {}
        long = threading.Thread(target=lambda: res.setdefault("long", self.chat("LONGREPLY please", max_tokens=200)))
        long.start()
        time.sleep(0.25)                                   # a few solo tokens first
        self.chat("short", max_tokens=200)
        long.join(30)
        kinds = [x.split()[0] for x in self.log.read_text().splitlines()]
        self.assertEqual(kinds[:2], ["GEN", "BGEN"], kinds)           # solo, then continued in a slot: the case under test
        n = res["long"]["usage"]["completion_tokens"]
        row = max(self.svc.history, key=lambda h: h["output_tokens"])
        self.assertEqual(row["engine_generated"], n, row)
        self.assertGreater(row["decode_ms"], 20.0 * 3, row)          # the solo leg's STEP-long tokens are in it
        t = res["long"]["timings"]
        self.assertEqual(t["prompt_n"] + t["cache_n"], res["long"]["usage"]["prompt_tokens"], t)
        self.assertEqual(t["cache_n"], 3, t)                          # the first read's reuse only
        self.assertGreater(t["predicted_ms"], 60.0, t)

    def test_a_leaked_busy_slot_does_not_hang_the_next_request(self):
        """#1603: a slot whose busy flag has no owner (no request holds it, no BDONE wait is running) kept every later
        request waiting for a slot nothing would free: running 0, queued 0, and the frozen-engine check never looked.
        The waiting request is now counted (admitting), the slot is given back after ORPHAN_SLOT_S, and it is
        answered."""
        self.start(2)
        e = self.engine
        e.ORPHAN_SLOT_S = 0.4
        with e.slot_cv:
            e.slot_busy[0] = e.slot_busy[1] = True       # the leak: busy, claimed by nobody, nothing ending them
        # the solo path needs a quiet engine; a busy flag sends the request to the slot path, which waits
        res, errs = {}, []
        def go():
            try:
                res["r"] = self.chat("after the leak", max_tokens=16)
            except Exception as ex:                       # noqa: BLE001
                errs.append(ex)
        t = threading.Thread(target=go)
        t0 = time.time()
        t.start()
        seen = []
        while t.is_alive() and time.time() - t0 < 20:
            live = self.get("/metrics")["live"]
            seen.append((live.get("running"), live.get("queued"), live.get("admitting")))
            time.sleep(0.05)
        t.join(5)
        self.assertEqual(errs, [])
        self.assertFalse(t.is_alive(), "the request hung on a slot nobody owns")
        self.assertEqual(res["r"]["choices"][0]["message"]["content"], "ok, done.")
        # while it waited it was visible: running as a request, and counted as waiting for a slot - never 0 / 0 / 0
        self.assertTrue(any(r == 1 and a == 1 for r, q, a in seen), seen)
        first = next(i for i, x in enumerate(seen) if sum(v or 0 for v in x))
        self.assertTrue(all(sum(v or 0 for v in x) for x in seen[first:-1]), seen)   # never invisible once it arrived
        self.assertEqual(e.admitting, 0)
        self.assertEqual(e.slot_claims, set())

    def test_an_owned_busy_slot_is_never_taken(self):
        """The leak check frees only slots with no owner: a slot a request holds stays busy however long it waits."""
        self.start(2)
        e = self.engine
        e.ORPHAN_SLOT_S = 0.0
        with e.slot_cv:
            e.slot_busy[0] = True
            e.slot_claims.add(0)
            e.slot_busy[1] = True
            e.slot_releasing.add(1)
            self.assertEqual(e._reap_orphan_slots(), [])
            self.assertEqual(e.slot_busy, [True, True])
            e.slot_claims.discard(0)
            self.assertEqual(e._reap_orphan_slots(), [0])
            self.assertEqual(e.slot_busy, [False, True])

    def test_a_parallel_request_does_not_wait_for_the_fifo_on_a_loaded_engine(self):
        """#1603: parallel requests used to take the FIFO (held by an image encode, /v1/vram, load) just to find the
        engine loaded; between 'queued' and 'running' they were neither.  Loaded: no fifo.  Unloaded: they wait for it
        and are counted as queued the whole time."""
        self.start(2)
        self.assertEqual(self.chat("warm")["choices"][0]["message"]["content"], "ok, done.")
        self.svc.fifo.acquire()
        try:
            r = self.chat("with the fifo held")             # would block here before
            self.assertEqual(r["choices"][0]["message"]["content"], "ok, done.")
        finally:
            self.svc.fifo.release()
        import front.server as server
        script, real = Path(self.tmp.name) / "fake_strata.py", server.subprocess.Popen
        patch = mock.patch.object(server.subprocess, "Popen",      # the reload starts the fake again
                                  lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw))
        patch.start()
        self.addCleanup(patch.stop)
        self.engine.close()
        self.svc.fifo.acquire()
        res = {}
        t = threading.Thread(target=lambda: res.setdefault("r", self.chat("reloads", max_tokens=16)))
        t.start()
        try:
            deadline = time.time() + 10
            live = {}
            while time.time() < deadline:
                live = self.get("/metrics")["live"]
                if live.get("queued"):
                    break
                time.sleep(0.05)
            self.assertEqual(live.get("queued"), 1, live)    # waiting for the fifo: queued, not nothing
            self.assertEqual(live.get("running"), 0, live)
        finally:
            self.svc.fifo.release()
        t.join(60)
        self.assertEqual(res["r"]["choices"][0]["message"]["content"], "ok, done.")
        self.assertEqual(self.get("/metrics")["live"]["queued"], 0)


class OwedLanes(tp.FakeEngineCase):
    """A lane with the part read of a request that gave way is nobody else's in the engine until that request is back, or BGONE says that it is not coming.
    A request that forgets to say so leaves a lane that no prompt gets."""

    def shorter_one_waits(self):
        """It comes while the read is under way, looks all the time and never takes the lines."""
        with self.engine.slot_cv:
            self.engine.wait_lens.append([[0] * 100, object(), (), self.engine.ctl_epoch, time.monotonic() + 3600, None])
            self.engine.waiting += 1

    def gives_way(self, text=b"x" * 4000):
        """A long read that has a shorter one waiting (the test itself): -> its thread, its cancel event. Nobody has the control lines."""
        self.start(2, more=["--nosolo", "--pace", "0.02", "--log-done"])
        gone, self.died = threading.Event(), None

        def go():
            try:
                for _ in self.engine.generate(list(text), 60, {}, gone):
                    pass
            except EngineDied as e:
                self.died = e
        read = threading.Thread(target=go)
        read.start()
        self.until(lambda: self.engine.ctl_epoch)
        self.shorter_one_waits()
        return read, gone

    def until(self, what):
        end = time.time() + 20
        while not what():
            self.assertLess(time.time(), end, self.logged())
            time.sleep(0.01)

    def logged(self):
        return [x.split() for x in self.log.read_text().splitlines()] if self.log.exists() else []

    def test_one_that_goes_while_its_lane_waits(self):
        read, gone = self.gives_way()
        self.until(lambda: self.engine.slot_owed)
        slot = next(iter(self.engine.slot_owed))
        self.assertTrue(self.engine.slot_busy[slot])
        gone.set()
        read.join(20)
        self.until(lambda: self.logged()[-1][0] == "GONE")
        self.assertEqual(self.logged()[-1], ["GONE", str(slot), "1"])   # (under the number it gave way with)
        self.assertEqual((self.engine.slot_owed, any(self.engine.slot_busy)), ({}, False))

    def test_one_that_goes_in_the_moment_it_gives_way(self):
        """The engine has kept the lane, the request does not come to know of it. Nor does the next one take that for its own."""
        send, take, turns, box = StrataEngine._send, StrataEngine._take_control, [], []

        def leaves(e, text, *run):
            send(e, text, *run)
            if text.startswith("BYIELD "):
                self.until(lambda: box)
                box[0].set()

        def turn(e, *a, **k):
            turns.append(k["who"])
            return (yield from take(e, *a, **k))
        with mock.patch.object(StrataEngine, "_send", leaves), mock.patch.object(StrataEngine, "_take_control", turn):
            read, gone = self.gives_way()
            box.append(gone)
            read.join(20)
            self.until(lambda: self.logged()[-1][0] == "GONE")
            self.assertEqual([x[0] for x in self.logged()], ["BGEN", "YIELD", "GONE"])
            self.assertEqual(self.logged()[-1][1:], ["0", "1"])
            self.assertEqual((self.engine.slot_owed, any(self.engine.slot_busy)), ({}, False))
            with self.engine.slot_cv:
                self.engine.wait_lens.clear()
                self.engine.waiting = 0
            self.assertTrue([t for t in self.engine.generate(list(b"another"), 60, {}, threading.Event()) if t is not None])
        self.assertEqual(len(turns), 2, "the next request waited for a second turn")

    def test_one_whose_reader_leaves_before_it_gives_way(self):
        """The stream is closed when the way has been asked for: what the engine still says of it, YIELDED too, is read without anybody."""
        self.start(2, more=["--nosolo", "--pace", "0.02", "--log-done"])
        send, sent = StrataEngine._send, []

        def note(e, text, *run):
            sent.append(text.split()[0])
            send(e, text, *run)
        with mock.patch.object(StrataEngine, "_send", note):
            stream = self.engine.generate(list(b"x" * 4000), 60, {}, threading.Event())
            next(stream)
            self.shorter_one_waits()
            while "BYIELD" not in sent:
                next(stream)
            stream.close()
        self.until(lambda: self.logged()[-1][0] == "GONE")
        self.assertEqual(self.logged()[-1], ["GONE", "0", "1"])
        self.assertEqual((self.engine.slot_owed, any(self.engine.slot_busy)), ({}, False))

    def comes_back(self):
        """The shorter one is through."""
        with self.engine.slot_cv:
            self.engine.wait_lens.pop(0)
            self.engine.waiting -= 1
            self.engine.slot_cv.notify_all()

    def test_one_whose_slot_has_a_stream_when_it_comes_back(self):
        """The front end's view and the engine's differ, and the engine refuses its second BGEN (#1994). It goes on in another slot, and the stream is left alone."""
        read, _ = self.gives_way(b"SQUAT" + b"x" * 4000)
        self.until(lambda: self.engine.slot_owed)
        self.comes_back()
        read.join(20)
        self.until(lambda: any(x[:2] == ["BDONE", "0"] for x in self.logged()))
        log = self.logged()
        self.assertEqual([x[:2] for x in log if x[0] in ("BGEN", "REFUSED")], [["BGEN", "0"], ["REFUSED", "0"], ["BGEN", "1"]])
        self.assertIn(["BDONE", "0", "61"], log, "the other's stream was cut short")
        self.assertEqual(self.engine.slot_owed, {})

    def test_one_whose_engine_was_started_again_ends_with_it(self):
        """What it had read went with the old engine. In the new one its slot is somebody else's, and nothing is sent there for it."""
        read, _ = self.gives_way()
        e, sent = self.engine, []
        self.until(lambda: e.slot_owed)
        with mock.patch.object(StrataEngine, "_send", lambda e, text, *run: sent.append(text)):
            with e.slot_cv:
                e.gen += 1                              # as a start marks it
            self.comes_back()
            read.join(20)
        self.assertIsNotNone(self.died)
        self.assertEqual((sent, [x[0] for x in self.logged()]), ([], ["BGEN", "YIELD"]))

    def test_nobody_waits_for_ever(self):
        """The control lines are whoever's comes first. One that has seen TURNS_MAX others go since it began to wait is the next, however many there are."""
        self.start(2, more=["--nosolo"])
        e, order = self.engine, []

        def wait(name):
            for _ in e._take_control(threading.Event(), [0] * 10, who=name):
                pass
            order.append(name)
            e.ctl.release()
        for _ in range(3):
            order.clear()
            e.ctl.acquire()
            threads = [threading.Thread(target=wait, args=(name,)) for name in [*range(20), "long"]]
            for k, t in enumerate(threads):
                t.start()
                self.until(lambda: len(e.wait_lens) == k + 1)
            with e.slot_cv:
                e.wait_lens[-1][3] -= e.TURNS_MAX       # so many have gone before it
            time.sleep(0.7)                             # (they look every half a second)
            e.ctl.release()
            for t in threads:
                t.join(20)
            self.assertEqual((order[0], len(order)), ("long", 21))

    def test_two_that_gave_way_do_not_wait_for_each_other(self):
        """A read gives way to a shorter one, and that to a third, and neither gets on until the third has the control lines. Counted only then, the turn that both
        let go first is the third's own, and when it is through they wait for one that nobody is there to take."""
        self.start(3, more=["--nosolo", "--pace", "0.02"])
        e, late, until = self.engine, set(), self.until

        class Lines:                                    # the control lines' lock, and who gives them back for the first time stands still
            real = e.ctl

            def acquire(self, **k):
                return self.real.acquire(**k)

            def release(self):
                me = threading.current_thread().name
                if me == "third":                       # both are waiting then, and neither stands at the lock since it was the only one
                    until(lambda: e.waiting == 2)
                    time.sleep(0.7)
                self.real.release()
                if me in ("first", "second") and me not in late:
                    late.add(me)
                    while e.ctl_epoch < 3:
                        time.sleep(0.005)
        e.ctl = e.run.ctl = Lines()
        self.assertEqual(e.ctl_epoch, 0)
        said = {}

        def ask(name, n):
            said[name] = [t for t in e.generate(list(b"x" * n), 60, {}, threading.Event()) if t is not None]
        threads = []
        for k, (name, n) in enumerate((("first", 3000), ("second", 1200), ("third", 300))):
            self.until(lambda: e.ctl_epoch == k)        # (each comes while the one before it reads)
            threads.append(threading.Thread(target=ask, args=(name, n), name=name, daemon=True))
            threads[-1].start()
        for t in threads:
            t.join(20)
        self.assertEqual((late, sorted(said)), ({"first", "second"}, ["first", "second", "third"]), "they wait for each other")
        self.assertFalse(any(e.slot_busy))

    def test_a_read_does_not_wait_for_one_that_stands_still(self):
        """It gave way to a shorter one whose reader hangs in the write of a heartbeat: that one never takes the lines. The read goes on after a few seconds, and does
        not give way to it again. When its reader comes back it waits its turn like anybody."""
        self.start(2, more=["--nosolo", "--pace", "0.02"])
        e, said = self.engine, []
        e.BEAT_S, e.YIELDS_MAX = 0.1, 0                 # (it gives no way before the other stands still)
        read = threading.Thread(target=lambda: said.extend(t for t in e.generate(list(b"x" * 3000), 60, {}, threading.Event()) if t is not None), daemon=True)
        read.start()
        self.until(lambda: e.ctl_epoch)
        still = e._take_control(threading.Event(), [0] * 100, who="still")
        self.assertIsNone(next(still))                  # it waits, and here its reader stops
        e.YIELDS_MAX = 100
        read.join(20)
        self.assertTrue(said, "it waits for one that does not come")
        self.assertEqual([x[0] for x in self.logged()], ["BGEN", "YIELD", "BGEN"])
        self.assertEqual((e.waiting, len(e.wait_lens)), (1, 1))
        while (got := next(still, "gone")) is None:
            pass
        self.assertEqual((got, e.waiting, e.wait_lens), ("gone", 0, []))
        e.ctl.release()                                 # (it had them)

    def test_nor_overtakes_one_that_looks(self):
        """Not even when the whole server has stood still, and everybody's last look is old."""
        read, _ = self.gives_way()
        self.until(lambda: self.engine.slot_owed)
        entry = self.engine.wait_lens[0]
        time.sleep(3.5)
        self.assertEqual([x[0] for x in self.logged()], ["BGEN", "YIELD"])
        entry[4] = time.monotonic() - 3
        time.sleep(0.7)                                 # (the read has looked meanwhile)
        entry[4] = time.monotonic() + 3600
        time.sleep(1.0)
        self.assertEqual([x[0] for x in self.logged()], ["BGEN", "YIELD"])
        self.comes_back()
        read.join(20)
        self.assertEqual([x[0] for x in self.logged()][:3], ["BGEN", "YIELD", "BGEN"])

    def test_one_that_does_not_look_holds_nobody_up(self):
        """A request whose client takes nothing more stands still in the middle of its wait: its turn is not waited for."""
        self.start(2, more=["--nosolo"])
        e = self.engine
        with e.slot_cv:
            e.wait_lens.append([[0] * 100, object(), (), e.ctl_epoch - e.TURNS_MAX, time.monotonic() - 2.5, None])
            e.waiting += 1
        t0 = time.time()
        self.assertTrue([t for t in e.generate(list(b"another"), 60, {}, threading.Event()) if t is not None])
        self.assertLess(time.time() - t0, 2.0)


class GiveWayByNewTokens(tp.FakeEngineCase):
    """giveway_new_tokens, for agents behind one system prompt: a read is as long as what it has to read, from its first moment on."""

    def together(self, *new, least=None):
        """Prompts of so many tokens each behind 2,000 that every slot holds, all at once; -> how often one gave way. A piece takes 0.6 s: the front end asks for
        a way after half a second of silence, before the first progress line."""
        self.start(4, more=["--nosolo", "--held", "2000", "--pace", "0.12", "--pp-every", "5"])
        self.engine.giveway_new, self.engine.YIELDS_MAX = True, 100
        if least is not None:
            self.engine.GIVEWAY_LEAST = least
        begin, said = list(b"x" * 2000), [None] * len(new)
        self.engine.slot_held[:] = [list(begin) for _ in self.engine.slot_held]   # (the list is the running engine's too)
        self.assertEqual(self.engine._wait_len(begin + [97] * 5), 5)               # (else nothing is tested)

        def go(k):
            stream = self.engine.generate(begin + [97 + k] * new[k], 60, {}, threading.Event())
            said[k] = bytes(t for t in stream if t is not None and t < 256)
        threads = [threading.Thread(target=go, args=(k,)) for k in range(len(new))]
        for t in threads:
            t.start()
            time.sleep(0.05)
        for t in threads:
            t.join(60)
        self.assertEqual(said, [b"ok, done."] * len(new))
        self.assertFalse(any(self.engine.slot_busy))
        return sum(x.startswith("YIELD ") for x in self.log.read_text().splitlines())

    def test_two_short_ones_do_not_send_each_other_back(self):
        """602 and 554 tokens behind 18,609 held ones took 170 s: each looked 19,000 long until its first progress line, and gave way to the other."""
        self.assertEqual(self.together(602, 554), 0)

    def test_nor_by_the_count_alone(self):
        self.assertEqual(self.together(602, 554, least=0), 0)

    def test_a_long_one_gives_way_once_and_is_not_let_in_again(self):
        self.assertEqual(self.together(1500, 100), 1)


class Patience(tp.FakeEngineCase):
    """giveway_patience_s: how long a read of middling length stands in line in all, while two others ask for a few tokens each, one turn after another."""

    def beside_short_ones(self, tokens, patience, long=None):
        """-> the seconds that a read of so many tokens had stood in line each time it gave way, and in the end. The clock goes on by 1.5 s with every short
        read that has the control lines; the fake engine gives way every 512 tokens. (All ask for one token: with somebody always at the lines it writes no more.)"""
        self.start(4, more=["--nosolo", "--held", "2000", "--pace", "0.004", "--pp-every", "16"])
        e, real, moved, given = self.engine, time.monotonic, [0.0], []
        e.giveway_new, e.YIELDS_MAX, e.giveway_patience, e.LOOKS_S = True, 100, patience, float("inf")   # (nobody stands still here)
        if long is not None:
            e.GIVEWAY_LONG = long
        begin, over, cancel, turns = list(b"x" * 2000), threading.Event(), threading.Event(), []
        e.slot_held[:] = [list(begin) for _ in e.slot_held]
        self.assertEqual(e._wait_len(begin + [97] * 40), 40)     # (else nothing is tested)
        send, note = e._send, e._note_yield

        def sent(line, *a):
            if line.startswith("BGEN ") and line.count(",") < 5000:
                moved[0] += 1.5
            return send(line, *a)

        def noted(*a):
            given.append(cancel._stood)                      # (as it was when it was asked: nobody stands in line while it reads)
            return note(*a)

        def short(k):
            said = begin + [97 + k] * 40                     # (a conversation: its next turn begins with all of the last)
            while not over.is_set() and len(turns) < 2000:
                turns.append(bytes(t for t in e.generate(said, 1, {}, threading.Event()) if t is not None))
                said = said + [97 + k]
        with mock.patch("front.server.time.monotonic", lambda: real() + moved[0]), mock.patch.object(e, "_send", sent), mock.patch.object(e, "_note_yield", noted):
            threads = [threading.Thread(target=short, args=(k,)) for k in range(2)]
            for t in threads:
                t.start()
            time.sleep(0.1)
            try:
                said = bytes(t for t in e.generate(begin + [120] * tokens, 1, {}, cancel) if t is not None)
            finally:
                over.set()
                for t in threads:
                    t.join(30)
        self.assertEqual((said, set(turns)), (b"o", {b"o"}))
        self.assertLess(len(turns), 2000)
        self.assertFalse(any(e.slot_busy) or any(t.is_alive() for t in threads))
        self.assertEqual(given, sorted(given))
        return given, cancel._stood

    def test_a_middling_read_stands_so_long_and_no_longer(self):
        given, stood = self.beside_short_ones(8000, 5)
        self.assertTrue(given and max(given) < 5, given)
        self.assertGreaterEqual(stood, 5)                                      # (the short ones never end: only this ends its waiting)
        self.assertLess(stood, 5 + 1.5 * (self.engine.TURNS_MAX + 2) + 5)      # one more time in line at most, and what the box took

    def test_with_the_setting_off_it_goes_on_giving_way(self):
        given, _ = self.beside_short_ones(8000, 0)
        self.assertGreater(max(given), 5, given)

    def test_a_long_one_gives_way_to_its_end(self):
        """What it has left is as little as the other's: it is what it had at first that counts, for the others' sake."""
        given, _ = self.beside_short_ones(8000, 5, long=7000)
        self.assertGreater(max(given), 5, given)

    def test_nor_does_one_that_began_alone(self):
        """On the solo path, asked by the first who comes meanwhile."""
        self.start(3, more=["--held", "2000", "--pace", "0.004", "--pp-every", "16"])
        e, begin, given = self.engine, list(b"x" * 2000), []
        e.giveway_new, e.YIELDS_MAX, e.giveway_patience = True, 100, 5
        e.slot_held[:] = [list(begin) for _ in e.slot_held]
        for stood in (0.0, 9.0):
            cancel, said = threading.Event(), []
            cancel._stood = stood
            read = threading.Thread(target=lambda: said.append(bytes(t for t in e.generate(begin + [120] * 8000, 60, {}, cancel) if t is not None and t < 256)))
            read.start()
            time.sleep(0.2)
            self.assertTrue([t for t in e.generate(begin + [97] * 40, 1, {}, threading.Event()) if t is not None])
            read.join(30)
            self.assertEqual(said, [b"ok, done."])
            given.append(sum(x.startswith("YIELD ") for x in self.log.read_text().splitlines()))
        self.assertEqual(given, [1, 1])                                        # (the log goes on: none in the second round)


class EnoughThinking(tp.FakeEngineCase):
    """A request that reaches its thinking budget in a slot goes on with a prompt of its own. The engine is past the budget by then: the prompt has to have
    what it wrote there, for the lane has it too, and a lane does not go back."""

    def start(self, *a, **k):
        super().start(*a, **k)
        self.svc.hands_over = True              # as with DeepSeek's template

    def logged(self):
        return [x.split() for x in self.log.read_text().splitlines()]

    def ask(self, text, budget, max_tokens=2000):
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "reasoning_effort": "high", "reasoning_budget_tokens": budget}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())["choices"][0]["message"]

    def test_the_next_prompt_has_all_that_the_lane_has(self):
        self.start(2, more=["--nosolo", "--log-done"])
        said = self.ask("LONGREPLY please", 10)
        self.assertEqual(said["content"], "ok, " + "la " * 15 + "done.")
        log = self.logged()
        prompts = [int(x[2]) for x in log if x[0] == "BGEN"]
        written = next(int(x[2]) for x in log if x[0] == "BDONE")
        wrap = len(self.svc.tok.encode(self.svc.profile.wrap_up, parse_special=True))
        self.assertGreater(written, 10, log)                             # (else nothing is tested)
        self.assertEqual(prompts, [prompts[0], prompts[0] + written + wrap], log)
        self.assertTrue(said["reasoning_content"].startswith(("ok, " + "la " * 15)[:written]), said)
        self.assertFalse(any(self.engine.slot_busy))

    def test_thinking_that_ends_by_itself_at_the_budget(self):
        """The tokens handed over begin the closing mark: no wrap-up into the middle of it."""
        self.start(2, more=["--nosolo", "--log-done"])
        said = self.ask("BRIEFLY please", 6)
        self.assertEqual((said["reasoning_content"], said["content"]), ("hm, hm", "ok, done."))

    def test_a_stream_told_that_it_is_enough(self):
        """What it gives then is what its slot holds, but for the last token, which no window has taken in yet."""
        self.start(2, more=["--nosolo"])
        prompt, got = list(b"LONGREPLY and more"), []
        stream = self.engine.generate(prompt, 60, {}, threading.Event())
        while len(got) < 10:
            if (t := next(stream)) is not None: got.append(t)
        late = [t for t in rest_of(stream) if t is not None]
        self.assertTrue(late)
        self.assertLess(len(late), 6)
        self.assertIn((prompt + got + late)[:-1], self.engine.slot_held)
        self.assertFalse(any(self.engine.slot_busy))

    def test_another_one_takes_the_slot_in_between(self):
        """Between the two prompts the slot is anybody's who waits for one. The second prompt has everything, so it is read again elsewhere: slower, not wrong."""
        self.start(2, more=["--nosolo", "--log-done", "--held", "400"])      # (no read is long enough to give way)
        encode, wrap_up, said = self.svc.tok.encode, self.svc.profile.wrap_up, {}

        def slowly(text, **k):
            if text == wrap_up:
                time.sleep(0.5)
            return encode(text, **k)

        def go(name, ask, *a):
            said[name] = ask(*a)
        with mock.patch.object(self.svc.tok, "encode", slowly):
            threads = [threading.Thread(target=go, args=a) for a in (("long", self.ask, "LONGREPLY please", 20), ("other", self.chat, "TAG=b please", 200), ("short", self.chat, "short"))]
            for t in threads:
                t.start()
                time.sleep(0.1)
            for t in threads:
                t.join(30)
        log = self.logged()
        admitted = [(x[1], int(x[2])) for x in log if x[0] == "BGEN"]
        written = next(int(x[2]) for x in log if x[0] == "BDONE")
        self.assertEqual([slot for slot, _ in admitted[:3]], ["0", "1", "0"], log)
        self.assertLess(admitted[2][1], admitted[0][1])                       # the short one, in the slot the long one left
        self.assertEqual(admitted[3][1], admitted[0][1] + written + len(encode(wrap_up, parse_special=True)), log)
        self.assertEqual(said["long"]["content"], "ok, " + "la " * 15 + "done.")
        self.assertEqual(said["short"]["choices"][0]["message"]["content"], "ok, done.")
        self.assertFalse(any(self.engine.slot_busy))

    def test_with_any_other_model_the_stream_ends_there(self):
        """What the engine wrote past the budget is dropped, and the slot is anybody's: as ever, for nothing else was looked at with them."""
        tp.FakeEngineCase.start(self, 2, more=["--nosolo", "--log-done"])
        self.assertFalse(self.svc.hands_over)
        self.assertEqual(self.ask("LONGREPLY please", 10)["content"], "ok, " + "la " * 15 + "done.")
        prompts = [int(x[2]) for x in self.logged() if x[0] == "BGEN"]
        self.assertEqual(prompts, [prompts[0], prompts[0] + 10 + len(self.svc.tok.encode(self.svc.profile.wrap_up, parse_special=True))])


class OwedLanesInOrder(tp.InOrder, OwedLanes):
    pass


class GiveWayByNewTokensInOrder(tp.InOrder, GiveWayByNewTokens):
    pass


class ReadsInOrder(tp.InOrder, tp.FakeEngineCase):
    """First come, first served at the control lines."""

    def setUp(self):
        super().setUp()
        self.start(2, more=["--nosolo"])
        self.order, self.threads = [], []

    def comes(self, name, **how):
        """One that waits in a thread of its own; it gives the lines back as soon as it has them."""
        e, n = self.engine, len(self.engine.wait_lens)

        def wait():
            for _ in e._take_control(threading.Event(), [0] * 10, who=name, **how):
                pass
            self.has_them(name)
        self.threads.append(threading.Thread(target=wait, daemon=True))
        self.threads[-1].start()
        while len(e.wait_lens) == n:
            time.sleep(0.005)

    def has_them(self, name):
        self.order.append(name)
        self.engine.ctl.release()

    def all_through(self):
        for t in self.threads:
            t.join(20)
        self.assertFalse(any(t.is_alive() for t in self.threads), self.order)
        return self.order

    def test_the_setting(self):
        for cfg, env, on in (({}, "", False), ({"reads_in_order": True}, "", True), ({"reads_in_order": False}, "", False), ({"reads_in_order": 1}, "", False),
                             ({}, "1", True), ({}, "0", False), ({"reads_in_order": False}, "1", False)):   # (the environment, where the config has no such key)
            with self.subTest(cfg=cfg, env=env), mock.patch.object(StrataEngine, "in_order", None), tempfile.TemporaryDirectory() as d, \
                    mock.patch.dict(os.environ, {"FNX_READS_IN_ORDER": env}), \
                    mock.patch("front.server.serve", side_effect=InterruptedError), mock.patch("front.server.lifeline.install_stop_handlers"):
                path = Path(d) / "run.json"
                path.write_text(json.dumps(cfg))
                with self.assertRaises(InterruptedError):
                    main(["--engine", "mock", "--config", str(path), "--port", "0"])
                self.assertIs(StrataEngine.in_order, on)

    def test_first_come_first_served(self):
        """However long they wait, and though each lines up at the lock anew every half a second. More of them than one lets go before it (TURNS_MAX)."""
        self.engine.ctl.acquire()
        for k in range(12):
            self.comes(k)
            time.sleep(0.13)
        self.engine.ctl.release()
        self.assertEqual(self.all_through(), list(range(12)))

    def test_one_that_stands_still_is_passed_over_and_keeps_its_place(self):
        e = self.engine
        e.BEAT_S = 0.1
        e.ctl.acquire()
        still = e._take_control(threading.Event(), [0] * 10, who="still")
        self.assertIsNone(next(still))                  # the first in line, and its reader hangs
        self.comes("second")
        e.ctl.release()
        t0 = time.monotonic()
        self.assertEqual(self.all_through(), ["second"])
        self.assertLess(time.monotonic() - t0, e.LOOKS_S + 2)
        e.ctl.acquire()
        self.comes("third")

        def goes_on():
            for _ in still:
                pass
            self.has_them("still")
        self.threads.append(threading.Thread(target=goes_on, daemon=True))
        self.threads[-1].start()                        # its reader is back: it came before the third
        time.sleep(0.7)
        e.ctl.release()
        self.assertEqual(self.all_through(), ["second", "still", "third"])

    def test_a_read_that_gave_way_lets_somebody_go_first(self):
        """Though it is the first in line."""
        e = self.engine
        e.ctl.acquire()
        self.comes("the read", after_epoch=e.ctl_epoch)
        self.comes("the other")
        time.sleep(0.7)
        e.ctl.release()
        self.assertEqual(self.all_through(), ["the other", "the read"])


if __name__ == "__main__":
    unittest.main()
