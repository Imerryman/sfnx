"""With batch slots, an engine that falls silent with work open is ended (StrataEngine._watch_silence, "engine_silence_s").

What counts as work (EngineWork) on its own; then the real StrataEngine and Service over HTTP, the stand-in engine of
front/test_parallel.py behind them.  front/test_engine_run.py has the races, step by step.  No GPU or model."""
import contextlib
import io
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import front.server as server
from front.frontend import ChatTemplate
from front.server import ByteTokenizer, EngineWork, Service, StrataEngine, serve
from front.test_parallel import FAKE_BATCH, FakeEngineCase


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

    def up(self, *more):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        script, first = root / "engine", root / "engine.py"
        first.write_text(FAKE_BATCH, encoding="utf-8")
        script.write_text(f"#!/bin/sh\nexec {sys.executable} {first} \"$@\"\n")
        script.chmod(0o755)
        self.log, self.said = root / "engine.log", io.StringIO()
        self.enterContext(contextlib.redirect_stdout(self.said))
        self.enterContext(mock.patch.object(StrataEngine, "batch_silence_s", self.LIMIT))
        self.engine = StrataEngine(str(script), ["--batch", "2", "--mark", str(root / "hushed"), *more], log=str(self.log))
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


class Setting(unittest.TestCase):
    def test_one_key_two_defaults(self):
        read = server.engine_silence_s
        self.assertEqual((read({}), read({}, server.BATCH_SILENCE_S)), (300.0, 120.0))
        for given in (0, 45, 2.5):
            self.assertEqual((read({"engine_silence_s": given}), read({"engine_silence_s": given}, server.BATCH_SILENCE_S)), (given, given))
        for bad in (-1, "9", True):
            with self.assertRaises(ValueError):
                read({"engine_silence_s": bad}, server.BATCH_SILENCE_S)


if __name__ == "__main__":
    unittest.main()
