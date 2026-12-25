"""With batch slots, an engine that falls silent with work open is ended (StrataEngine._watch_silence, "engine_silence_s").

What counts as work (EngineWork) on its own; then the real StrataEngine and Service over HTTP, the stand-in engine of
front/test_parallel.py behind them.  front/test_engine_run.py has the races, step by step.  No GPU or model."""
import contextlib
import io
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import front.server as server
from front.frontend import ChatTemplate
from front.server import ByteTokenizer, EngineWork, MockEngine, Service, StrataEngine, serve
from front.test_parallel import FAKE_BATCH, FakeEngineCase


def limit_with(info, seconds):
    """What "stream_silence_s" comes to with an engine that says this of itself, and what the log says of it."""
    engine, said = StrataEngine.__new__(StrataEngine), io.StringIO()
    engine.info = info
    with contextlib.redirect_stdout(said):
        engine.limit_of_one(seconds)
    return engine.stream_silence_s, said.getvalue()


class Work(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.work = EngineWork(lambda: self.now)

    def after(self, seconds, line=None, sent=None):
        self.now += seconds
        if line:
            self.work.line(line + "\n")
        if sent:
            self.work.sent(sent)
        return self.work.look().quiet

    def to_read(self):
        return self.work.look().to_read

    def owed(self):
        return self.work.look().owed

    def test_idle_is_not_silent(self):
        self.assertEqual(self.after(1000), 0.0)
        self.after(0, "INFO x=1")
        self.assertEqual(self.after(1000), 0.0)
        self.after(0, sent="STOP")                                  # asks for nothing new
        self.assertEqual(self.after(1000), 0.0)

    def test_a_solo_request_from_its_command_to_its_done(self):
        self.after(1000, sent="GEN 9 temperature=0.6 1,2,3,4")
        self.assertEqual(self.after(5), 5.0)                        # from the command, not from the last line long ago
        self.assertEqual(self.to_read(), 4)
        self.assertEqual(self.after(3, "PP 3 4"), 0.0)
        self.assertEqual((self.after(2), self.to_read()), (2.0, 1))
        self.assertIn("4 tokens, 3 read", self.owed())
        self.after(0, "T 17")
        self.assertEqual((self.after(1), self.to_read()), (1.0, 0))
        self.after(0, "YIELDED 1 3")
        self.assertEqual(self.after(1), 1.0)                        # its DONE is still to come
        self.after(0, "DONE 1 4 5.0 0.0 cancel 0 0 0")
        self.assertEqual((self.after(50), self.owed()), (0.0, ""))

    def test_what_a_slot_holds(self):
        """For whoever goes on from it there: the prompt and what was said, but for the last word, which no window has taken in; the part of a prompt that was read; or nothing."""
        def said(*lines):
            holds = []
            for line in lines:                          # (each before the books have it)
                holds.append(self.work.holds(line + "\n"))
                self.work.line(line + "\n")
            return [h for h in holds if h is not None]
        self.work.sent("BGEN 1 9 1,2,3", [1, 2, 3])
        self.assertEqual(said("PP 3 3", "T 7", "DONE 1 3 5.0 1.0 length 0 0 0", "BADM 1 1"), [])
        self.work.sent("BGEN 0 9 4,5,6", [4, 5, 6])     # (another prompt is read meanwhile, and gives way)
        self.assertEqual(said("BT 1 8", "PP 2 3", "YIELDED 0 2 17", "BT 1 9", "DONE 0 2 5.0 0.0 cancel 0 0 0", "BADM 0 0"), [(0, [4, 5])])
        self.assertEqual(said("BDONE 1 3 stop 9.0 0 0 2"), [(1, [1, 2, 3, 7, 8])])
        self.work.sent("GEN 9 1,2,3", [1, 2, 3])        # (one alone leaves it in the slot that it was told)
        self.assertEqual(said("YIELDED 2 1", "BLOST 0", "DONE 0 1 5.0 0.0 cancel 0 0 0"), [(2, [1]), (0, [])])
        self.assertEqual(said("BDONE 1 3 stop 9.0 0 0 2", "YIELDED 0 2", "BDONE", "BDONE x 1", "BLOST x", "BLOST ", "BT 1 7", "T 7"), [])     # (nobody's, and none that is whole)

    def test_a_slot_from_its_admission_to_its_bdone(self):
        self.after(0, sent="BGEN 2 9 1,2,3")
        self.after(1, "DONE 1 3 5.0 0.0 length 0 0 0")
        self.assertEqual((self.after(4), self.to_read()), (4.0, 0))  # read, and its BADM still to come
        self.assertEqual(self.work.line("BADM 2 1\n"), 2)
        self.after(1, "BT 2 17")
        self.assertEqual(self.after(7), 7.0)
        self.assertEqual(self.owed(), "slot 2: 2 tokens written")
        self.after(0, sent="BGENI 0 9 /tmp/x.bin 1,2,3,4,5")        # another one: the engine was at work already
        self.assertEqual(self.after(0), 7.0)
        self.assertIn("slot 0: a prompt of 5 tokens, 0 read", self.owed())
        self.after(0, "ERR BGEN: no such free slot (--batch 2) or a bad max_new")   # no BADM comes after it
        self.assertEqual(self.after(3), 3.0)                        # slot 2 decodes on
        self.after(0, "BDONE 2 3 stop 1.0 0 0 3")
        self.assertEqual(self.after(60), 0.0)

    def test_an_admission_that_ends_there_or_gives_way(self):
        for lines in (["DONE 0 3 5.0 0.0 cancel 0 0 0", "BADM 1 0"], ["YIELDED 1 2", "DONE 0 3 5.0 0.0 cancel 0 0 0", "BADM 1 0"],
                      ["BADM 1 1", "T 5", "BDONE 1 1 stop 1.0 0 0 1"]):
            self.after(0, sent="BGEN 1 9 1,2,3")
            for x in lines:
                self.assertTrue(self.owed())
                self.after(0, x)
            self.assertEqual((self.after(60), self.owed()), (0.0, ""), lines)

    def test_lines_that_make_no_sense_are_lines(self):
        self.after(0, sent="BGEN 1 9 1,2,3")
        for x in ("BT", "BT x 1", "BT 7 1", "BDONE", "BDONE 7 1", "PP x", "???"):
            self.assertEqual((self.after(5, x), self.owed()), (0.0, "slot 1: a prompt of 3 tokens, 0 read"), x)
        self.after(0, sent="GEN")                                   # nor does a command without its fields
        self.after(0, "ERRand no word more")                        # its reader takes it for the end, so does this
        self.assertEqual(self.owed(), "")

    def stuck(self, limit=300.0):
        return [(what, slot, quiet) for what, slot, _, quiet in self.work.stuck(limit)]

    def two_slots(self):
        """Slots 0 and 1 decode."""
        for b in (0, 1):
            self.after(0, sent=f"BGEN {b} 9 1,2,3")
            for x in ("DONE 1 3 5.0 0.0 length 0 0 0", f"BADM {b} 1", f"BT {b} 5"):
                self.after(0, x)

    def test_one_that_gets_nothing_behind_one_that_writes_on(self):
        self.two_slots()
        for i in range(299):
            self.after(1, "BT 0 7")
            self.assertEqual((self.stuck(), self.work.look().quiet), ([], 0.0))
        self.after(1, "BT 0 7")
        self.assertEqual(self.stuck(), [("slot 1", 1, 300.0)])
        self.after(0, sent="BSTOP 1")
        self.assertEqual((self.stuck(), self.work.unended(0.0), self.work.unended(1.0)), ([], "slot 1", ""))       # (told: now it is the end that is owed)
        self.after(1, "BT 1 7")
        for i in range(300):
            self.after(1, "BT 0 7")
        self.assertEqual(self.stuck(), [])                          # (its request has ended meanwhile)

    def test_a_read_that_gets_nowhere_behind_one_that_writes_on(self):
        """A second more for every 500 tokens it has still to read, and from its own last word."""
        self.two_slots()
        self.after(0, "BDONE 1 2 stop 1.0 0 0 2")
        self.after(0, sent="BGEN 1 9 " + ",".join(["7"] * 50_000))
        for i in range(10):
            self.after(1, "BT 0 7")
        self.after(0, "PP 25000 50000")
        for i in range(349):
            self.after(1, "BT 0 7")
            self.assertEqual(self.stuck(), [])
        self.after(1, "BT 0 7")
        self.assertEqual(self.stuck(), [("the prompt it reads", None, 350.0)])

    def test_who_waits_for_a_reason_is_not_stuck(self):
        """Three long prompts are read one behind another, at 600 tokens a second and with no window in between, so slot 0 stands still for eleven minutes.  Or the engine
        says every ten seconds that it has to wait."""
        self.two_slots()
        for n in range(3):
            self.after(0, "BDONE 1 2 stop 1.0 0 0 2")
            self.after(0, sent="BGEN 1 9 " + ",".join(["7"] * 132_000))
            for read in range(6_000, 132_001, 6_000):
                self.after(10, f"PP {read} 132000")
                self.assertEqual(self.stuck(), [])
            for x in ("DONE 1 132000 5.0 0.0 length 0 0 0", "BADM 1 1"):
                self.after(0, x)
                self.assertEqual(self.stuck(), [])
        self.assertEqual(self.now, 100 + 3 * 220)
        self.after(0, "BT 0 7")
        for i in range(100):                                        # a stream that waits for pages, and then a request that is let in once there are some
            self.after(10, "BT 1 7")
            self.after(0, "BWAIT 0")
            self.assertEqual(self.stuck(), [])
        self.after(0, "BDONE 0 9 stop 1.0 0 0 9")
        self.after(0, sent="BGEN 0 9 1,2,3")
        for i in range(100):
            self.after(10, "BT 1 7")
            self.after(0, "BWAIT 0")
            self.assertEqual(self.stuck(), [])
        for i in range(31):                                         # (and when it says so no more)
            self.after(10, "BT 1 7")
        self.assertEqual(self.stuck(), [("the prompt it reads", None, 310.0)])

    def begins(self, slot, tokens, reused=0):
        """A request that is answered as the read of its prompt begins (INFO line=1).  What it goes on from is said before that, and again with the answer."""
        self.after(0, sent=f"BGEN {slot} 9 " + ",".join(["7"] * tokens))
        for x in (f"PP {reused} {tokens}", f"DONE 0 {tokens} 0.0 0.0 length 0 0 {reused}", f"BADM {slot} 1"):
            self.after(0, x)

    def until_stuck(self, limit=300.0, slot=1):
        """`slot` writes on, a word a second, until somebody else is taken for stuck."""
        for i in range(1000):
            if stuck := self.stuck(limit):
                return stuck
            self.after(1, f"BT {slot} 7")
        return None

    def test_only_what_is_new_in_a_prompt_gives_others_time(self):
        """Slot 0 has no word any more.  Meanwhile somebody comes whose prompt of 100,000 tokens is all there but for the last one, or a thousand."""
        cached = ["T 7", "DONE 1 100000 5.0 1.0 length 0 0 99999"]                          # no PP at all: there is nothing to be read
        begun, read = ["PP 99000 100000"], ["PP 99999 100000", "T 7", "DONE 1 100000 5.0 1.0 length 0 0 99000"]
        early = ["DONE 0 100000 0.0 0.0 length 0 0 99000"]
        # (without line=1 the first PP tells of a whole chunk, and nobody knows what of it was there: all of it counts)
        for line, lines, after in ((False, cached, 300), (True, cached, 300), (True, begun + read, 302), (True, begun + early, 302), (False, begun + read, 500)):
            with self.subTest(line=line, lines=lines):
                self.setUp()
                self.two_slots()
                self.work.in_line = line
                self.after(0, "BDONE 1 2 stop 1.0 0 0 2")
                self.after(0, "BT 0 7")                             # its last word: none of the prompts before that count
                self.after(0, sent="BGEN 1 9 " + ",".join(["7"] * 100_000))
                for x in (*lines, "BADM 1 1"):
                    self.after(0, x)
                self.assertEqual(self.until_stuck(), [("slot 0", 0, float(after))])

    def test_a_prompt_that_is_read_behind_its_answer(self):
        """It has the time for its tokens until its first word, and the next one, in line behind it, for both of them."""
        self.two_slots()
        self.work.in_line = True
        self.after(0, "BDONE 1 2 stop 1.0 0 0 2")
        self.begins(1, 130_000, reused=80_000)
        self.after(0, sent="BGEN 2 9 " + ",".join(["7"] * 25_000))
        self.assertEqual((self.to_read(), self.owed()), (75_000, "slot 0: 2 tokens written; slot 1: 50,000 tokens of its prompt still to be read; slot 2: a prompt of 25,000 tokens, 0 read"))
        self.assertEqual(self.until_stuck(slot=0), [("slot 1", 1, 450.0), ("the prompt it reads", None, 450.0)])        # 300 s, and 150 for 75,000 tokens
        self.after(0, "BT 1 7")
        self.assertEqual((self.to_read(), self.stuck()), (25_000, [("the prompt it reads", None, 450.0)]))      # (the first one's have been read since the second one came: no less time for that)

    def test_a_prompt_counts_once(self):
        """As read, with the first word of its request, or its end without any; and from then on nothing of it is left to be read."""
        for lines, left, read in ((["PP 400 1000", "DONE 0 1000 0.0 0.0 length 0 0 400"], 600, 0), (["PP 0 1000", "DONE 0 1000 0.0 0.0 length 0 0 0"], 1000, 0),
                                  (["PP 400 1000", "PP 1000 1000", "DONE 0 1000 5.0 0.0 length 0 0 400"], 0, 600),      # read before its answer, which has no word yet (FNX_JOIN_AT_ONCE)
                                  (["PP 0 1000", "PP 700 1000", "PP 1000 1000", "T 7", "DONE 1 1000 5.0 0.0 length 0 0 0"], 0, 1000)):
            for then in (["BT 1 7", "BT 1 7", "BDONE 1 2 stop 1.0 0 0 2"], ["BDONE 1 0 cancel 1.0 0 0 0 5.0"]):
                with self.subTest(lines=lines, then=then):
                    self.setUp()
                    self.work.in_line = True
                    self.after(0, sent="BGEN 1 9 " + ",".join(["7"] * 1000))
                    self.assertEqual(self.to_read(), 1000)
                    for x in (*lines, "BADM 1 1"):
                        self.after(0, x)
                    self.assertEqual((self.to_read(), self.work.read), (left, read))
                    for x in then:
                        self.after(0, x)
                        self.assertEqual((self.to_read(), self.work.read), (0, read + left))
                    self.assertEqual(self.owed(), "")

    def test_prompts_in_line_that_get_nowhere(self):
        """The engine names them for as long as the line gets on, and for thirty seconds more.  Then their time runs, behind one that writes; and the whole engine's all along, where nobody does."""
        self.two_slots()
        self.work.in_line = True
        self.after(0, "BDONE 1 2 stop 1.0 0 0 2")
        self.begins(1, 130_000, reused=129_000)
        self.begins(2, 500)
        for i in range(60):
            self.after(10, "BT 0 7")
            self.after(0, "BWAIT 1")
            self.after(0, "BWAIT 2")
            self.assertEqual(self.stuck(), [])
        self.assertEqual(self.until_stuck(slot=0), [("slot 1", 1, 303.0), ("slot 2", 2, 303.0)])        # 300 s, and 3 for 1,500 tokens
        self.after(0, "BDONE 0 9 stop 1.0 0 0 9")
        for i in range(122):
            self.after(1, "BWAIT 1")
            self.assertFalse(self.work.look().overdue(120.0))
        self.after(1, "BWAIT 1")
        self.assertTrue(self.work.look().overdue(120.0))

    def test_one_that_is_cut_short_counts_as_far_as_it_was_read(self):
        """Stopped while it waits for pages, or gives way there: nothing was read of its 100,000 tokens.  Or in the middle of its read."""
        for lines, read in ((["DONE 0 0 0.0 0.0 cancel 0 0 0"], 0), (["YIELDED 1 0 5", "DONE 0 0 0.0 0.0 cancel 0 0 0"], 0),
                            (["PP 40000 100000", "PP 50000 100000", "DONE 0 50000 5.0 0.0 cancel 0 0 40000"], 10_000)):
            with self.subTest(lines=lines):
                self.setUp()
                self.work.in_line = True
                self.after(0, sent="BGEN 1 9 " + ",".join(["7"] * 100_000))
                for x in (*lines, "BADM 1 0"):
                    self.after(0, x)
                self.assertEqual((self.to_read(), self.work.read, self.owed()), (0, read, ""))

    def test_the_line_clears_behind_a_slow_visit(self):
        """A visit of a minute.  For thirty seconds the engine names the stream that waits for pages beside it, then nobody.  When the read's first word comes that one has been silent for forty seconds, and is still
        rightly so: with "stream_silence_s": 30 it would be stopped now.  With an engine that reads in line that counts as 300."""
        limit, _ = limit_with({"line": 1}, 30.0)
        self.two_slots()
        self.work.in_line = True
        self.begins(2, 500)
        for i in range(60):
            if i in (10, 20):
                self.after(0, "BWAIT 1")
                self.after(0, "BWAIT 2")
            self.after(1, "BT 0 7")
            self.assertEqual(self.stuck(limit), [])
        self.after(0, "BT 2 7")
        self.assertEqual((self.stuck(limit), self.stuck(30.0)), ([], [("slot 1", 1, 40.0)]))
        self.assertEqual(self.until_stuck(limit, slot=0), [("slot 1", 1, 301.0)])           # (300 s, and one for 500 tokens)

    def test_an_engine_in_which_all_wait_is_silent(self):
        """It says of each every ten seconds that it has to wait, and nothing else any more: its limit is the one of an engine that says nothing at all."""
        self.two_slots()
        for i in range(12):
            self.assertFalse(self.work.look().overdue(120.0))
            self.after(10, "BWAIT 0")
            self.after(0, "BWAIT 1")
        self.assertEqual((self.work.look().quiet, self.work.look().overdue(120.0), self.stuck(limit=100.0)), (120.0, True, []))

    def test_prompts_without_an_end_are_no_reason(self):
        """One of them can be read before a stream has its next word, the longest there is.  With one behind another for hours it is told all the same."""
        self.two_slots()
        self.work.most = 100_000
        self.after(0, "BDONE 1 2 stop 1.0 0 0 2")
        for n in range(100):
            self.after(0, sent="BGEN 1 9 " + ",".join(["7"] * 50_000))
            self.after(25, "PP 50000 50000")
            for x in ("DONE 1 50000 5.0 0.0 length 0 0 0", "BADM 1 1", "BDONE 1 1 stop 1.0 0 0 1"):
                self.after(0, x)
            if stuck := self.stuck():
                break
        self.assertEqual(stuck, [("slot 0", 0, 500.0)])             # 300 s, and 200 for as many tokens as one prompt can have

    def test_a_read_that_ends_before_its_last_progress_line(self):
        """What no progress line had told of when its DONE came has been read all the same, and took its time from the others."""
        self.two_slots()
        self.after(0, "BT 0 7")
        self.after(0, "BDONE 1 2 stop 1.0 0 0 2")
        self.after(0, sent="BGEN 1 9 " + ",".join(["7"] * 50_000))
        self.after(90, "PP 10000 50000")
        for x in ("DONE 1 50000 5.0 0.0 length 0 0 0", "BADM 1 1"):
            self.after(0, x)
        for i in range(30):
            self.after(10, "BT 1 7")
            self.assertEqual(self.stuck(), [])
        self.after(10, "BT 1 7")
        self.assertEqual(self.stuck(), [("slot 0", 0, 400.0)])      # 300 s, and 100 for 50,000 tokens

    def test_nobody_is_stuck_when_the_engine_is_silent(self):
        """That is the other limit's business, or nobody's where there is none."""
        self.two_slots()
        self.after(1000)
        self.assertEqual((self.stuck(), self.work.look().quiet), ([], 1000.0))
        self.after(0, "BT 0 7")
        self.assertEqual(self.stuck(0), [])                         # no limit
        self.assertEqual(self.stuck(), [("slot 1", 1, 1000.0)])

    def test_how_long_it_may_take(self):
        """A second more for every 500 tokens left to read; a read that gave way is one of its whole prompt again, until the
        engine has said where it goes on.  Nothing owed, or no limit: never."""
        ids = ",".join(["7"] * 133_000)

        def allowed():
            return next(t for t in range(1000) if server.Look(1, float(t), self.to_read(), "x").overdue(120.0))
        self.work.sent("BGEN 0 9 " + ids)
        self.assertEqual(allowed(), 386)
        for x in ("PP 130000 133000", "YIELDED 0 130000", "DONE 0 130000 5.0 0.0 cancel 0 0 0", "BADM 0 0"):
            self.work.line(x)
        self.work.sent("BGEN 0 9 " + ids)
        self.assertEqual(allowed(), 386)
        self.work.line("PP 130000 133000")
        self.assertEqual(allowed(), 126)
        self.work.line("T 5")
        self.assertEqual(allowed(), 120)
        self.assertFalse(server.Look(1, 1e9, 0, "").overdue(120.0))
        self.assertFalse(server.Look(1, 1e9, 0, "x").overdue(0))


class Silent(FakeEngineCase):
    LIMIT = 1.0

    def up(self, *more, slots=2):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        script, first = root / "engine", root / "engine.py"
        first.write_text(FAKE_BATCH, encoding="utf-8")
        script.write_text(f"#!/bin/sh\nexec {sys.executable} {first} \"$@\"\n")
        script.chmod(0o755)
        self.log, self.said = root / "engine.log", io.StringIO()
        self.enterContext(contextlib.redirect_stdout(self.said))
        self.enterContext(mock.patch.object(StrataEngine, "batch_silence_s", self.LIMIT))
        self.engine = StrataEngine(str(script), ["--batch", str(slots), "--mark", str(root / "hushed"), *more], log=str(self.log))
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.pid = self.engine.proc.pid

    def refused(self, text):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.chat(text)
        self.assertEqual(cm.exception.code, 503)
        self.assertRegex(cm.exception.read().decode(),
                         r"the engine said nothing for \d+ s while it owed an answer; the server ended it; the next request restarts it")

    def journal(self, what):
        for _ in range(200):
            if what in self.said.getvalue():
                return
            time.sleep(0.05)
        self.fail(f"not in the journal: {what}\n{self.said.getvalue()}")

    def ended_and_back(self, *owed):
        """The silent process is gone, its log says what was open and what it was at, and the next request has another."""
        self.journal(f"engine process {self.pid} said nothing for ")
        self.journal("the server ended it.  The next request starts the engine again. Its log: ")
        log = self.log.read_text()
        for x in (*owed, f"engine process {self.pid} said nothing for ", " thread(s) 'python"):
            self.assertIn(x, log)
        self.assertEqual(self.chat("again")["choices"][0]["message"]["content"], "ok, done.")
        self.assertFalse(Path(f"/proc/{self.pid}").exists())
        self.assertNotEqual(self.engine.proc.pid, self.pid)

    def test_silent_in_a_read(self):
        self.up("--hush", "read")
        t0 = time.monotonic()
        self.refused("read this: " + "x" * 200)
        self.assertGreaterEqual(time.monotonic() - t0, self.LIMIT)
        self.ended_and_back("32 read")

    def test_silent_in_a_window(self):
        self.up("--hush", "window")
        out = self._two_at_once("LONGREPLY too")
        self.assertEqual([(out[k][0], out[k][1]) for k in "ab"], [("http", 503)] * 2, out)
        self.ended_and_back("slot 0: ", "slot 1: ", "tokens written")

    def test_a_journal_that_is_not_read_holds_no_503_up(self):
        """Held until the answers are there: from the engine's end on nothing gets into it.  Both had tokens by then, which
        STRATA_DEBUG (as in the service's unit) writes down at a request's end."""
        self.up("--hush", "window")
        free, engine = threading.Event(), self.engine
        self.addCleanup(free.set)

        class Full(io.StringIO):
            def write(self, text):
                if engine.run.why:
                    free.wait()
                return len(text)
        with contextlib.redirect_stdout(Full()), mock.patch.dict(os.environ, {"STRATA_DEBUG": "1"}):
            out = self._two_at_once("LONGREPLY too")
            self.assertEqual([(out[k][0], out[k][1]) for k in "ab"], [("http", 503)] * 2, out)
            self.assertFalse(free.is_set())
            free.set()

    def at_once(self, *asks, gap=0.1):
        """All of them, one a little after another -> [(200 or the error's number, what it says)]"""
        out = [None] * len(asks)

        def go(i, text):
            try:
                out[i] = 200, self.chat(text, max_tokens=400)["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                out[i] = e.code, json.loads(e.read())["error"]["message"]
        threads = [threading.Thread(target=go, args=x) for x in enumerate(asks)]
        for t in threads:
            t.start()
            time.sleep(gap)
        for t in threads:
            t.join(60)
        return out

    @staticmethod
    def code(c):
        """What the stand-in answers to TAG=<c>: about three seconds of it."""
        return "".join(f"{c}{i:02d} " for i in range(40))

    def test_only_the_one_that_gets_nothing_more_ends(self):
        """It writes three tokens and then none, or its prompt is read to the first chunk and no further, while two others write on: it ends with an error that says so, they
        have every word of theirs, the engine stays, and its slot is somebody else's at once."""
        self.enterContext(mock.patch.object(StrataEngine, "stream_silence_s", 0.6))
        for sick, what in (("HANG here", r"slot \d"), ("NOWHERE " + "x" * 200, "the prompt it reads")):
            with self.subTest(sick=sick[:7]):
                self.up("--waits", slots=3)
                a, b, c = self.at_once("TAG=a", "TAG=b", sick)
                self.assertEqual([a, b], [(200, self.code("a")), (200, self.code("b"))])
                self.assertEqual(c[0], 500)
                self.assertRegex(c[1], f"^the engine went on but said nothing of {what} for \\d+ s$")
                e, w = self.engine, self.engine.run.work

                def clean():
                    """Nothing is left of it, in the front end's books nor in what the engine owes."""
                    return (e.slot_busy, e.slot_claims, e.slot_releasing, e.slot_live, e.ctl.locked(), e.waiting, w.slots, w.command) == ([False] * 3, set(), set(), [None] * 3, False, 0, {}, None)
                for _ in range(100):
                    if clean():
                        break
                    time.sleep(0.05)
                self.assertTrue(clean())
                self.assertEqual(self.at_once("TAG=d", "TAG=e", "TAG=f"), [(200, self.code(x)) for x in "def"])      # (all three slots, its own as well)
                self.assertEqual((e.proc.pid, e.alive()), (self.pid, True))
                self.journal("that request ends, the others go on")
                self.tearDown()

    def test_an_engine_that_cannot_even_end_it_is_ended(self):
        """It goes on with the others and does not hear that one is to stop."""
        self.enterContext(mock.patch.object(StrataEngine, "stream_silence_s", 0.6))
        self.enterContext(mock.patch.object(StrataEngine, "END_LINE_S", 1.0))
        self.up("--deaf", "--waits", slots=3)
        a, b = self.at_once("TAG=a", "HANG here")
        self.assertEqual((a[0], b[0]), (503, 500), (a, b))
        self.assertRegex(a[1], r"^the engine did not say in 1 s that slot \d is over, which it was told to stop; the server ended it")
        self.assertRegex(b[1], r"^the engine went on but said nothing of slot \d for \d+ s$")
        self.assertEqual(self.chat("again")["choices"][0]["message"]["content"], "ok, done.")
        self.assertNotEqual(self.engine.proc.pid, self.pid)

    def test_an_older_engine_that_does_not_say_who_waits(self):
        """A stream of its that has nothing for long may wait for pages: it is left alone while the others write, and the engine's own silence is looked at as ever."""
        self.enterContext(mock.patch.object(StrataEngine, "stream_silence_s", 0.6))
        self.up(slots=3)
        a, b, c = self.at_once("TAG=a", "TAG=b", "HANG here")
        self.assertEqual([a, b, c[0]], [(200, self.code("a")), (200, self.code("b")), 503])
        self.assertRegex(c[1], r"^the engine said nothing for \d+ s while it owed an answer; the server ended it")
        self.assertNotIn("that request ends", self.said.getvalue())

    def test_who_waits_in_line_is_no_reason(self):
        """A read of several times the limit, and three behind it that hear nothing all the while: nobody is ended, and all have their answers."""
        self.enterContext(mock.patch.object(StrataEngine, "stream_silence_s", 1.0))
        self.up("--pace", "0.3", "--waits", slots=2)
        t0 = time.monotonic()
        out = self.at_once("x" * 400, "y" * 400, "z" * 400, "TAG=a")
        self.assertGreater(time.monotonic() - t0, 5 * self.LIMIT)
        self.assertEqual(out, [(200, "ok, done.")] * 3 + [(200, self.code("a"))])
        self.assertEqual((self.engine.proc.pid, self.engine.alive()), (self.pid, True))
        self.assertNotIn("said nothing", self.said.getvalue())

    def test_alive(self):
        """A slow read that tells its progress; two replies side by side, which leave nothing open; and nothing to do."""
        self.up("--pace", "0.45")
        t0 = time.monotonic()
        self.chat("x" * 200)
        self.assertGreater(time.monotonic() - t0, 2 * self.LIMIT)
        out = self._two_at_once("hello")
        self.assertEqual([out[k][0] for k in "ab"], ["ok", "ok"], out)
        time.sleep(2 * self.LIMIT)
        self.assertEqual((self.engine.proc.pid, self.engine.alive()), (self.pid, True))
        self.assertNotIn("said nothing", self.said.getvalue())


class SlowClient(unittest.TestCase):
    def test_one_that_takes_nothing_is_gone(self):
        """Its connection stands, but the server's writes to it do not go through: after a while its request is over, and its thread free."""
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(mock.patch.object(server, "CLIENT_TAKES_S", 0.5))
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "word " * 40_000, max_context=1 << 20), tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        body = json.dumps({"messages": [{"role": "user", "content": "go"}], "max_tokens": 1 << 19, "stream": True, "reasoning_effort": "none"}).encode()
        with socket.socket() as c:
            c.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            c.connect(httpd.server_address)
            c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
            self.assertTrue(c.recv(1))
            for _ in range(600):                            # (it takes no more from here on)
                if svc.history:
                    break
                time.sleep(0.05)
            self.assertTrue(svc.history, "its request goes on")
        self.assertLess(svc.history[-1]["output_tokens"], 200_000)

    def test_one_that_takes_it_slowly_gets_all_of_it(self):
        """One long event, and a client that takes a little of it again and again: longer than the limit in all, and never as long without a byte. Then it stops."""
        event, taken = bytes(range(256)) * 2_000, bytearray()
        ours, theirs = socket.socketpair()
        self.addCleanup(ours.close)
        self.addCleanup(theirs.close)
        ours.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        ours.settimeout(1.0)
        writer, enough = server.ClientWriter(ours), threading.Event()

        def takes():
            while len(taken) < len(event):
                time.sleep(0.02)
                taken.extend(theirs.recv(4096))
            enough.set()
        threading.Thread(target=takes, daemon=True).start()
        t0 = time.monotonic()
        self.assertEqual(writer.write(event), len(event))
        self.assertGreater(time.monotonic() - t0, 1.5)
        self.assertTrue(enough.wait(20))
        self.assertEqual(bytes(taken), event)
        with self.assertRaises(TimeoutError):
            writer.write(event)

    def test_the_server_writes_that_way(self):
        """And one that is gone leaves no stack trace in the journal."""
        kinds, svc = [], Service(MockEngine(ByteTokenizer(), "ok", max_context=1 << 12), ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        with mock.patch.object(server.ClientWriter, "write", lambda w, data: (kinds.append(type(w)), w.sock.sendall(data), len(data))[2]):
            with urllib.request.urlopen(f"http://127.0.0.1:{httpd.server_address[1]}/health", timeout=20) as r:
                self.assertEqual(r.status, 200)
        self.assertEqual(set(kinds), {server.ClientWriter})
        for e, traced in ((TimeoutError(), False), (ConnectionResetError(), False), (ValueError("another fault"), True)):
            with self.subTest(e=e), contextlib.redirect_stderr(io.StringIO()) as err:
                try:
                    raise e
                except Exception:       # noqa: BLE001 - as socketserver does
                    httpd.handle_error(None, ("127.0.0.1", 1))
                self.assertEqual("another fault" in err.getvalue(), traced)


class Setting(unittest.TestCase):
    def test_one_key_two_defaults(self):
        read = server.engine_silence_s
        self.assertEqual((read({}), read({}, server.BATCH_SILENCE_S)), (300.0, 120.0))
        for given in (0, 45, 2.5):
            self.assertEqual((read({"engine_silence_s": given}), read({"engine_silence_s": given}, server.BATCH_SILENCE_S)), (given, given))
        for key in ("engine_silence_s", "stream_silence_s"):
            for bad in (-1, "9", True, float("inf"), float("nan")):
                with self.subTest(key=key, bad=bad), self.assertRaisesRegex(ValueError, key):
                    read({key: bad}, server.BATCH_SILENCE_S, key)
        self.assertEqual((read({"engine_silence_s": 5}, server.STREAM_SILENCE_S, "stream_silence_s"), read({"stream_silence_s": 0}, 300.0, "stream_silence_s")), (300.0, 0.0))
        self.assertEqual((read({"stream_silence_s": 30}, 300.0, "stream_silence_s"), read({"engine_silence_s": 5})), (30.0, 5.0))
        with self.assertRaisesRegex(ValueError, '"stream_silence_s" must be 30 seconds or more, or 0 for no limit, not 29.5'):      # (who waits is said every ten seconds)
            read({"stream_silence_s": 29.5}, 300.0, "stream_silence_s")

    def test_no_less_than_the_default_with_reads_in_line(self):
        self.assertEqual(limit_with({"line": 1}, 30.0), (300.0, '[sfnx] "stream_silence_s": 30 counts as 300: this engine may read prompts in line (FNX_DS41_READ_LINE)\n'))
        for info, seconds in (({"line": 1}, 300.0), ({"line": 1}, 400.0), ({"line": 1}, 0.0), ({}, 30.0), ({"line": 0}, 30.0)):
            self.assertEqual(limit_with(info, seconds), (seconds, ""), info)


if __name__ == "__main__":
    unittest.main()
