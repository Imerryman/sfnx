"""With batch slots, an engine that falls silent with work open is ended (StrataEngine._watch_silence, "engine_silence_s").

What counts as work (EngineWork) on its own; then the real StrataEngine and Service over HTTP, the stand-in engine of
front/test_parallel.py behind them: silent in a read, in a window, slow but alive, idle, loading.  No GPU or model."""
import contextlib
import io
import os
import re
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
        return self.work.quiet()

    def test_idle_is_not_silent(self):
        self.assertEqual(self.after(1000), 0.0)
        self.after(0, "INFO x=1")
        self.assertEqual(self.after(1000), 0.0)
        self.after(0, sent="STOP")                                  # asks for nothing new
        self.assertEqual(self.after(1000), 0.0)

    def test_a_solo_request_from_its_command_to_its_done(self):
        self.after(1000, sent="GEN 9 temperature=0.6 1,2,3,4")
        self.assertEqual(self.after(5), 5.0)                        # from the command, not from the last line long ago
        self.assertEqual(self.work.to_read(), 4)
        self.assertEqual(self.after(3, "PP 3 4"), 0.0)
        self.assertEqual((self.after(2), self.work.to_read()), (2.0, 1))
        self.assertIn("4 tokens, 3 read", self.work.open())
        self.after(0, "T 17")
        self.assertEqual((self.after(1), self.work.to_read()), (1.0, 0))
        self.assertIn("1 written", self.work.open())
        self.after(0, "YIELDED 1 3")
        self.assertEqual(self.after(1), 1.0)                        # its DONE is still to come
        self.after(0, "DONE 1 4 5.0 0.0 cancel 0 0 0")
        self.assertEqual((self.after(50), self.work.open()), (0.0, ""))

    def test_a_slot_from_its_admission_to_its_bdone(self):
        self.after(0, sent="BGEN 2 9 1,2,3")
        self.after(1, "DONE 1 3 5.0 0.0 length 0 0 0")
        self.assertEqual((self.after(4), self.work.to_read()), (4.0, 0))   # read, and its BADM still to come
        self.after(0, "BADM 2 1")
        self.after(1, "BT 2 17")
        self.assertEqual(self.after(7), 7.0)
        self.assertEqual(self.work.open(), "slot 2: 2 tokens written")
        self.after(0, sent="BGENI 0 9 /tmp/x.bin 1,2,3,4,5")        # another one: the engine was at work already
        self.assertEqual(self.after(0), 7.0)
        self.assertIn("slot 0: a prompt of 5 tokens, 0 read", self.work.open())
        self.after(0, "ERR BGEN: no such free slot (--batch 2) or a bad max_new")   # no BADM comes after it
        self.assertEqual(self.after(3), 3.0)                        # slot 2 decodes on
        self.after(0, "BDONE 2 3 stop 1.0 0 0 3")
        self.assertEqual(self.after(60), 0.0)

    def test_an_admission_that_ends_there_or_gives_way(self):
        for lines in (["DONE 0 3 5.0 0.0 cancel 0 0 0", "BADM 1 0"], ["YIELDED 1 2", "DONE 0 3 5.0 0.0 cancel 0 0 0", "BADM 1 0"],
                      ["BADM 1 1", "T 5", "BDONE 1 1 stop 1.0 0 0 1"]):
            self.after(0, sent="BGEN 1 9 1,2,3")
            for x in lines:
                self.assertTrue(self.work.open())
                self.after(0, x)
            self.assertEqual((self.after(60), self.work.open()), (0.0, ""), lines)

    def test_lines_that_make_no_sense_are_lines(self):
        self.after(0, sent="BGEN 1 9 1,2,3")
        for x in ("BT", "BT x 1", "BT 7 1", "BDONE", "BDONE 7 1", "BADM", "PP x", "", "???"):
            self.assertEqual(self.after(5, x or " "), 0.0, x)
        self.after(0, sent="GEN")                                   # nor does a command without its fields


class Silent(FakeEngineCase):
    LIMIT = 1.0

    def up(self, *more, limit=LIMIT, load_s=0.0):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        script, first = root / "engine", root / "engine.py"
        first.write_text(FAKE_BATCH, encoding="utf-8")
        script.write_text(f"#!/bin/sh\nsleep {load_s}\nexec {sys.executable} {first} \"$@\"\n")
        script.chmod(0o755)
        self.log = root / "engine.log"
        self.said = io.StringIO()
        for p in (contextlib.redirect_stdout(self.said), mock.patch.object(StrataEngine, "batch_silence_s", limit)):
            p.__enter__()
            self.addCleanup(p.__exit__, None, None, None)
        self.engine = StrataEngine(str(script), ["--batch", "2", "--mark", str(root / "hushed"), *more], log=str(self.log))
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.pid = self.engine.proc.pid

    def refused(self, text):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.chat(text)
        self.assertEqual(cm.exception.code, 503)
        return cm.exception.read().decode()

    def ended_and_back(self, *report):
        """The silent process is gone, its log says what was open and what it was at, and the next request has another."""
        for _ in range(100):                                        # (the request may hear of it before it is reaped)
            if not Path(f"/proc/{self.pid}").exists():
                break
            time.sleep(0.05)
        self.assertFalse(Path(f"/proc/{self.pid}").exists())
        log = self.log.read_text()
        for x in (*report, "said nothing for", f"process {self.pid}: "):
            self.assertIn(x, log)
        self.assertRegex(log, rf"process {self.pid}: \d+ thread\(s\) '[^']+', state [RS], (\d+)% of a core")
        self.assertGreater(max(int(x) for x in re.findall(r"state \w, (\d+)% of a core", log)), 20)   # it was busy
        self.assertIn("gdb -p", self.said.getvalue())
        self.assertEqual(self.chat("again")["choices"][0]["message"]["content"], "ok, done.")
        self.assertNotEqual(self.engine.proc.pid, self.pid)

    def unharmed(self):
        self.assertEqual(self.engine.proc.pid, self.pid)
        self.assertTrue(self.engine.alive())
        self.assertNotIn("said nothing", self.said.getvalue())

    def test_silent_in_a_read(self):
        self.up("--hush", "read")
        t0 = time.monotonic()
        self.refused("read this: " + "x" * 200)
        took = time.monotonic() - t0
        self.assertTrue(self.LIMIT <= took < self.LIMIT + 10, took)
        self.ended_and_back("32 read")

    def test_silent_in_a_window(self):
        self.up("--hush", "window")
        out = self._two_at_once("LONGREPLY too")
        self.assertEqual([(out[k][0], out[k][1]) for k in "ab"], [("http", 503)] * 2, out)
        self.ended_and_back("slot 0: ", "slot 1: ", "tokens written")

    def test_a_slow_read_that_tells_its_progress(self):
        self.up("--pace", "0.45")
        t0 = time.monotonic()
        self.chat("x" * 200)
        self.assertGreater(time.monotonic() - t0, 2 * self.LIMIT)
        self.unharmed()

    def test_a_long_read_without_a_word_has_the_time_of_its_length(self):
        # as DeepSeek's engine reads when nobody else decodes: all of the prompt, then its first PP line
        with mock.patch.object(server, "BATCH_READ_TOK_S", 60.0):
            self.up("--pace", "0.45", "--pp-every", "1000")
            t0 = time.monotonic()
            self.chat("x" * 200)
            self.assertGreater(time.monotonic() - t0, 2 * self.LIMIT)
            self.unharmed()

    def test_idle_then_a_first_line_that_takes_its_time(self):
        self.up("--pace", "0.6")
        self.chat("hello")
        time.sleep(3 * self.LIMIT)
        self.unharmed()
        self.chat("and " + "x" * 60)
        self.unharmed()

    def test_two_replies_side_by_side_leave_nothing_open(self):
        self.up()
        out = self._two_at_once("hello")
        self.assertEqual([out[k][0] for k in "ab"], ["ok", "ok"], out)
        time.sleep(2 * self.LIMIT)
        self.assertEqual(self.engine.work.open(), "")
        self.unharmed()

    def test_loading_has_a_limit_of_its_own(self):
        self.up("--hush", "read", limit=0.5, load_s=1.5)            # and so has the start after it is ended
        self.unharmed()
        self.refused("x" * 200)
        self.ended_and_back("32 read")

    def test_zero_turns_it_off(self):
        self.up("--hush", "read", "--hush-s", "3", limit=0)
        self.assertEqual(self.chat("x" * 200)["choices"][0]["message"]["content"], "ok, done.")
        self.unharmed()

    def smi(self, does):
        d = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (d / "nvidia-smi").write_text(f"#!/bin/sh\n{does}\n")
        (d / "nvidia-smi").chmod(0o755)
        self.enterContext(mock.patch.dict(os.environ, {"PATH": f"{d}:{os.environ['PATH']}"}))

    def test_it_speaks_again_before_it_is_ended(self):
        self.smi("sleep 3; echo 0, 0 %, 40 W, 35, 100 MiB")
        self.enterContext(mock.patch.object(server, "BATCH_READ_TOK_S", 1e9))
        self.up("--hush", "read", "--hush-s", "2.5")                # the report begins after 1 s and takes 3.5
        self.assertEqual(self.chat("x" * 200)["choices"][0]["message"]["content"], "ok, done.")
        for _ in range(200):
            if "spoke again" in self.said.getvalue():
                break
            time.sleep(0.05)
        self.assertIn("spoke again", self.said.getvalue())
        self.assertIn("card 0, 0 %, 40 W", self.log.read_text())
        self.assertEqual((self.engine.proc.pid, self.engine.alive()), (self.pid, True))

    def test_a_driver_that_hangs_the_report_too(self):
        self.smi("exec sleep 60")
        with mock.patch.object(server, "SILENT_REPORT_S", 2.0):
            self.up("--hush", "read")
            t0 = time.monotonic()
            self.refused("x" * 200)
            self.assertLess(time.monotonic() - t0, self.LIMIT + 10)
            self.ended_and_back("32 read", "took too long")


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
    threading.excepthook = lambda *a: None
    unittest.main()
