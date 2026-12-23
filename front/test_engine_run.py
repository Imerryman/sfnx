"""What belongs to one engine process (EngineRun) stays with it: a request that goes on after a restart, the watch that ends a
silent engine, and the lines both go by.

The engine here is a scripted one: it prints a line when the test says so, and `out` returns once the front has booked and
passed on that line.  With it, a clock of the test's own and a hook in the books' lock, each order of events is set and not
waited for: a line or a restart comes exactly between two steps.  No GPU, model or real process."""
import contextlib
import io
import itertools
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import front.server as server
from front.server import EngineDied, EngineSilent, StrataEngine

LONG = 20.0         # s: what must happen is waited for this long; nothing here is expected to take any of it
SECRET = "hunter2"


def until(true, what):
    end = time.monotonic() + LONG
    while not true():
        if time.monotonic() > end:
            raise AssertionError(f"never: {what}")
        time.sleep(0.002)


class Proc:
    """An engine process that does what the test says.  `script(command)`: the lines it answers one with, at once."""
    pids = itertools.count(1 << 23)                     # past every real one

    def __init__(self, slots, script):
        self.pid, self.script = next(self.pids), script
        self.sent, self.kills, self.returncode, self.deaf_to_kill = [], 0, None, False
        self.q, self.cv, self.asked, self.printed, self.gone = queue.Queue(), threading.Condition(), 0, 0, threading.Event()
        self.stdin = self.stdout = self
        self.closed = False
        for x in (f"INFO batch_slots={slots} slot_cache=1", "READY 4096 stop"):
            self.printed += 1
            self.q.put(x + "\n")

    def __iter__(self):
        return self

    def __next__(self):
        with self.cv:
            self.asked += 1
            self.cv.notify_all()
        line = self.q.get()
        if line is None:
            raise StopIteration
        return line

    def out(self, *lines):
        """It prints these; the front has dealt with them on return."""
        for x in lines:
            with self.cv:
                self.printed += 1
                self.q.put(x + "\n")
                assert self.cv.wait_for(lambda: self.asked > self.printed, LONG), f"nobody took {x!r}"

    def write(self, text):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if self.returncode is not None:
            raise BrokenPipeError
        for x in text.splitlines():
            self.sent.append(x)
            if x == "QUIT":
                self.end(0)
            self.out(*self.script(x))

    def flush(self):
        pass

    def close(self):
        self.closed = True

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if not self.gone.wait(timeout):
            raise subprocess.TimeoutExpired("engine", timeout)
        return self.returncode

    def end(self, code):
        if self.returncode is None:
            self.returncode = code
            self.gone.set()
            self.q.put(None)

    def kill(self):
        self.kills += 1
        if not self.deaf_to_kill:
            self.end(-9)

    terminate = kill


class Before:
    """A lock that lets `first` happen just before the next one but `pump` takes it: between two steps of theirs."""

    def __init__(self, lock, pump, first):
        self.lock, self.pump, self.first = lock, pump, first

    def __enter__(self):
        first, me = self.first, threading.current_thread()
        if first is not None and me is not self.pump and me is not threading.main_thread():
            self.first = None
            first()
        return self.lock.__enter__()

    def __exit__(self, *a):
        return self.lock.__exit__(*a)


class Scripted(unittest.TestCase):
    LIMIT = 0.04                                        # by the test's clock; the watch looks every 10 ms

    def setUp(self):
        self.now, self.procs, self.slots, self.script = 0.0, [], 2, lambda command: []
        self.said = io.StringIO()
        self.log = Path(self.enterContext(tempfile.TemporaryDirectory())) / "engine.log"
        for p in (contextlib.redirect_stdout(self.said), mock.patch.object(StrataEngine, "batch_silence_s", self.LIMIT),
                  mock.patch.object(server, "popen", self.popen)):
            self.enterContext(p)
        self.engine = StrataEngine("engine", ["--batch", "2"], log=str(self.log))
        self.addCleanup(self.engine.close)
        self.clocked()

    def popen(self, cmd, **kw):
        self.procs.append(Proc(self.slots, lambda command: self.script(command)))
        return self.procs[-1]

    def clocked(self):
        work = self.engine.run.work
        if work is not None:
            work.clock = lambda: self.now
            work.heard = self.now

    def silent_for(self, seconds):
        self.now += seconds

    def restart(self):
        """Its process has ended; another one is up, whose clock is the test's too."""
        self.engine.starting = True                     # as the restart marks it: who waits goes on waiting
        self.procs[-1].end(-9)
        self.engine.restart()
        self.clocked()
        return self.procs[-1]

    def decoding(self, slot=0):
        """The present engine decodes in `slot`, for nobody in particular."""
        self.engine._send(f"BGEN {slot} 9 1,2,3")
        self.procs[-1].out(f"BADM {slot} 1")
        self.assertEqual(self.engine.run.lines.get_nowait(), f"BADM {slot} 1\n")     # read by whoever asked for it

    def go(self, fn, *args):
        """`fn` on a thread of its own -> what it gives or raises, once it is asked for."""
        got = []

        def run():
            try:
                got.append(fn(*args))
            except Exception as e:                      # noqa: BLE001 - the test looks at it
                got.append(e)
        t = threading.Thread(target=run, daemon=True)
        t.start()

        def result():
            t.join(LONG)
            self.assertFalse(t.is_alive(), "it hangs")
            return got[0]
        return result

    def request(self, ids, max_new=9, cancel=None):
        return self.engine.generate_batched(ids, max_new, {}, cancel or threading.Event())

    def tokens(self, g):
        return [t for t in g if t is not None]

    def take(self, g, n):
        """The first n tokens of a request, which then waits for whoever reads it."""
        got = []
        while len(got) < n:
            t = next(g)
            if t is not None:
                got.append(t)
        return got

    def a_short_one_waits(self):
        """Another request at the control lines, with ten tokens to read; `it_is_in` once it has had them."""
        with self.engine.slot_cv:
            self.engine.waiting += 1
            self.engine.wait_lens.append([10])

    def it_is_in(self):
        with self.engine.slot_cv:
            self.engine.waiting -= 1
            self.engine.wait_lens.clear()
            self.engine.slot_cv.notify_all()

    def taken(self, slot):
        """`slot` of the present engine is somebody else's."""
        with self.engine.slot_cv:
            self.engine.slot_busy[slot] = True
            self.engine.slot_claims.add(slot)

    def reports(self, *steps):
        """The report on a silent engine: each time it is asked for one, the next step takes its place."""
        left = iter(steps)

        def report(procs):
            self.reported.append([p.pid for p in procs])
            next(left, lambda: None)()
            yield "all of the report"
        self.reported = []
        self.enterContext(mock.patch.object(server, "process_report", report))


class Watch(Scripted):
    def test_a_line_during_the_report(self):
        """It leaves the slot decoding, and as long a silence follows it: that one is a new one, with a report of its own."""
        p = self.procs[0]
        begun, go_on, again, done = (threading.Event() for _ in range(4))
        self.reports(lambda: (begun.set(), go_on.wait(LONG)), lambda: (again.set(), done.wait(LONG)))
        self.addCleanup(done.set)
        self.decoding()
        self.silent_for(1000)
        self.assertTrue(begun.wait(LONG))
        p.out("BT 0 5")
        self.silent_for(1000)
        go_on.set()
        until(lambda: again.is_set() or p.kills, "a second report, or its end")
        self.assertEqual((p.kills, self.engine.alive()), (0, True))
        until(lambda: "spoke again" in self.said.getvalue(), "word that it goes on")

    def test_a_line_just_before_the_kill(self):
        """... after the watch has seen everything else: the books' lock is the last thing it takes."""
        p, run = self.procs[0], self.engine.run
        again, done = threading.Event(), threading.Event()

        def between():
            run.work.lock = Before(run.work.lock, self.engine.pump, lambda: (p.out("BT 0 5"), self.silent_for(1000)))
        self.reports(between, lambda: (again.set(), done.wait(LONG)))
        self.addCleanup(done.set)
        self.decoding()
        self.silent_for(1000)
        until(lambda: again.is_set() or p.kills, "a second report, or its end")
        self.assertEqual((p.kills, self.engine.alive()), (0, True))

    def test_silent_all_along(self):
        p = self.procs[0]
        self.reports(lambda: None)
        self.decoding()
        self.silent_for(1000)
        until(lambda: p.kills, "its end")
        self.assertFalse(self.engine.alive())
        self.assertEqual(self.reported, [[p.pid]])
        self.assertIn(f"engine process {p.pid}: the engine said nothing for 1000 s", self.log.read_text())

    def test_another_engine_by_the_time_the_report_is_done(self):
        """The one that took its place has printed as many lines and owes as much: it is not the one that was looked at."""
        old, run = self.procs[0], self.engine.run
        begun, go_on, decided = threading.Event(), threading.Event(), threading.Event()
        self.reports(lambda: (begun.set(), go_on.wait(LONG)))
        end = server.EngineRun.end_silent

        def ends(which, *a):
            try:
                return end(which, *a)
            finally:
                decided.set()
        self.enterContext(mock.patch.object(server.EngineRun, "end_silent", ends))
        self.decoding()
        self.silent_for(1000)
        self.assertTrue(begun.wait(LONG))
        new = self.restart()
        self.decoding()
        go_on.set()
        self.assertTrue(decided.wait(LONG))
        self.assertEqual((new.kills, self.engine.alive(), self.engine.run.silent), (0, True, None))
        self.assertIsNot(self.engine.run, run)
        self.assertIsNone(run.silent)                   # nor was that the end of the old one
        self.assertEqual(self.reported, [[old.pid]])
        self.assertIn("all of the report", self.log.read_text())    # though the restart closed the old engine's log
        self.assertNotIn(str(new.pid), self.log.read_text())
        self.assertNotIn("spoke again", self.said.getvalue())

    def test_the_report_is_of_the_engine_that_fell_silent(self):
        """The restart comes before it has looked at anything: right after its first step, the time of day."""
        old, new, strftime = self.procs[0], [], time.strftime

        def then_restarted(*a):
            if not new:
                new.append(None)
                new[0] = self.restart()
            return strftime(*a)
        self.reports(lambda: None)
        self.enterContext(mock.patch.object(server.time, "strftime", then_restarted))
        self.decoding()
        self.silent_for(1000)
        until(lambda: "all of the report" in self.log.read_text(), "the report")
        self.assertEqual(self.reported, [[old.pid]])
        self.assertIn(f"engine process {old.pid}: ", self.log.read_text())
        self.assertEqual((new[0].kills, self.engine.alive()), (0, True))

    def test_another_engine_just_before_the_kill(self):
        old, run, new = self.procs[0], self.engine.run, []
        between = threading.Event()

        def restarted():
            new.append(self.restart())
            self.decoding()
            between.set()

        def arm():
            run.work.lock = Before(run.work.lock, self.engine.pump, restarted)
        self.reports(arm)
        self.decoding()
        self.silent_for(1000)
        self.assertTrue(between.wait(LONG))
        until(lambda: not [t for t in threading.enumerate() if t.name == f"silence of {old.pid}"], "the old watch's end")
        self.assertEqual((new[0].kills, self.engine.alive(), self.engine.run.silent), (0, True, None))

    def test_its_requests_hear_of_it_though_the_process_stays(self):
        """Killed inside its driver, a process may stay for long, its output open: nobody waits for that."""
        self.procs[0].deaf_to_kill = True
        self.reports(lambda: None)
        out = self.go(self.tokens, self.request([1, 2, 3]))
        until(lambda: self.procs[0].sent, "its command")
        self.silent_for(1000)
        e = out()
        self.assertIsInstance(e, EngineSilent)
        self.assertEqual(str(e), "the engine said nothing for 1000 s while it owed an answer; the server ended it")
        self.assertFalse(self.engine.ctl.locked())

    def test_the_journal_says_why_though_another_engine_runs_by_then(self):
        self.reports(lambda: None)
        out = self.go(self.tokens, self.request([1, 2, 3]))
        until(lambda: self.procs[0].sent, "its command")
        self.silent_for(1000)
        e = out()
        self.restart()
        server.Service._say_died(SimpleNamespace(engine=self.engine), e)
        self.assertRegex(self.said.getvalue(), "said nothing for 1000 s while it owed an answer; the server ended it. What it was at is in its log")
        self.assertNotIn("running out of RAM", self.said.getvalue())

    def test_a_request_that_waited_hears_why(self):
        self.reports(lambda: None)
        self.assertTrue(self.engine.ctl.acquire(timeout=LONG))      # the lines are another request's
        self.addCleanup(self.engine.ctl.release)
        out = self.go(self.tokens, self.request([1, 2, 3]))
        self.decoding()
        self.silent_for(1000)
        self.assertRegex(str(out()), "said nothing for 1000 s .* while this request waited; it was not sent")


class Held(Scripted):
    """Whatever holds the report up, the end comes on the watch's own clock: each test has its kill while the hold is on."""

    def setUp(self):
        super().setUp()
        self.enterContext(mock.patch.object(server, "SILENT_REPORT_S", 0.2))
        self.hold = threading.Event()
        self.addCleanup(self.hold.set)

    def ended_meanwhile(self):
        self.decoding()
        self.silent_for(1000)
        until(lambda: self.procs[0].kills, "its end while something holds the report up")
        self.assertFalse(self.hold.is_set())

    def test_a_journal_that_nobody_reads(self):
        hold = self.hold

        class Full(io.StringIO):
            def write(self, text):
                if "said nothing" in text:
                    hold.wait(LONG)
                return len(text)
        self.enterContext(contextlib.redirect_stdout(Full()))
        self.reports(lambda: None)
        self.ended_meanwhile()                          # nor does the log wait for the journal
        until(lambda: "all of the report" in self.log.read_text(), "the report in the log")

    def test_a_log_that_nobody_reads(self):
        fifo = self.log.with_name("fifo")
        os.mkfifo(fifo)
        self.engine.log_path = str(fifo)
        self.addCleanup(lambda: os.close(os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)))
        self.reports(lambda: None)
        self.ended_meanwhile()

    def test_a_report_that_gets_nowhere(self):
        self.reports(lambda: self.hold.wait(LONG))
        self.ended_meanwhile()

    def tools(self, held):
        """gdb and nvidia-smi as stand-ins, `held` one of them stuck past every signal, as in a driver.  gdb prints as the
        real one does: where it stopped the process, before any -ex, then what it is asked for."""
        d = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (d / "gdb").write_text(f"""#!{sys.executable}
import sys
a = sys.argv[1:]
before = [y for x, y in zip(a, a[1:]) if x == "-iex"]
then = [y for x, y in zip(a, a[1:]) if x == "-ex"]
text = "..." if "set print frame-arguments none" in before else '"{SECRET}"'
print(f"read_prompt (text={{text}}) at session.cpp:1")
if "-p" in a and "thread apply all bt 16" in then:
    print("Thread 1 (LWP " + a[a.index("-p") + 1] + "):")
    print(f"#0  read_prompt (text={{text}}) at session.cpp:1")
""")
        (d / "nvidia-smi").write_text("#!/bin/sh\necho 0, 0 %, 40 W, 35, 100 MiB\n")
        for f in d.iterdir():
            f.chmod(0o755)
        self.enterContext(mock.patch.dict(os.environ, {"PATH": f"{d}:{os.environ['PATH']}"}))
        real, reached, hold = subprocess.run, threading.Event(), self.hold

        def run(cmd, **kw):
            if Path(cmd[0]).name == held:
                reached.set()
                hold.wait(LONG)
            return real(cmd, **kw)
        self.enterContext(mock.patch.object(server.subprocess, "run", run))
        self.procs[-1].pid = os.getpid()                # one with threads to look at
        return reached

    def test_a_driver_that_holds_nvidia_smi(self):
        self.enterContext(mock.patch.object(server, "SILENT_REPORT_S", LONG))
        reached = self.tools("nvidia-smi")
        self.decoding()
        self.silent_for(1000)
        self.assertTrue(reached.wait(LONG))
        self.assertEqual(self.procs[0].kills, 0)
        log = self.log.read_text()                      # all but the cards is there by now
        self.assertRegex(log, rf"process {os.getpid()}: \d+ thread\(s\) '[^']+', state \w, \d+% of a core")
        self.assertIn(f"process {os.getpid()}: Thread 1 (LWP {os.getpid()}):", log)
        self.assertIn("#0  read_prompt (text=...) at session.cpp:1", log)
        self.hold.set()
        until(lambda: self.procs[0].kills, "its end, the report done")
        self.assertIn("card 0, 0 %, 40 W", self.log.read_text())

    def test_a_tool_past_the_time(self):
        self.enterContext(mock.patch.object(server, "SILENT_REPORT_S", 2.0))
        for held in ("gdb", "nvidia-smi"):
            with self.subTest(held=held):
                if held != "gdb":
                    self.hold.set()
                    self.hold = threading.Event()
                    self.addCleanup(self.hold.set)
                    self.restart()
                reached = self.tools(held)
                self.decoding()
                self.silent_for(1000)
                until(lambda: self.procs[-1].kills, "its end while the tool is held")
                self.assertEqual((reached.is_set(), self.hold.is_set()), (True, False))
                self.assertRegex(self.log.read_text(), r"\d+ thread\(s\)")

    def test_no_word_of_a_conversation(self):
        """Not from the engine's last line, whatever it is, nor from an argument in a stack."""
        self.enterContext(mock.patch.object(server, "SILENT_REPORT_S", LONG))
        for i, line in enumerate((f"BT 0 {SECRET}", f"PP 5 9 1.0 1.0 {SECRET}", f"{SECRET} was the word", f"ERR {SECRET}")):
            with self.subTest(line=line):
                if i:
                    self.restart()
                else:
                    self.tools("")
                p = self.procs[-1]
                p.pid = os.getpid()
                self.decoding(0)
                out = self.go(self.tokens, self.request([1, 2, 3]))
                until(lambda: len(p.sent) > 1, "its command")
                p.out(line)
                self.silent_for(1000)
                until(lambda: p.kills, "its end")
                until(lambda: self.said.getvalue().count("What it is at goes to") == i + 1, "word of it")
                error = str(out())
                for where, text in (("log", self.log.read_text()), ("journal", self.said.getvalue()),
                                    ("503", error if line[:3] != "ERR" else "")):   # an ERR is the request's own answer
                    self.assertNotIn(SECRET, text, where)
        self.assertIn("text=...", self.log.read_text())
        self.assertIn("its last line: of no known kind", self.said.getvalue())


class Resumed(Scripted):
    """A request whose consumer comes back to it only after its engine was replaced."""

    def then(self, *, first, second):
        """The scripts of the engine before the restart, and of the one after."""
        self.script = lambda command: (first if len(self.procs) == 1 else second)(command)

    def test_a_solo_reply(self):
        """It held the control lines, waited on the new engine's for a line and kept everyone else from them for good."""
        self.then(first=lambda c: ["T 7"] if c.startswith("GEN") else [],
                  second=lambda c: ["T 8", "DONE 1 3 5.0 1.0 stop 0 0 0"] if c.startswith("GEN") else [])
        a = self.request([1] * 5)
        self.assertEqual(self.take(a, 1), [7])
        new = self.restart()
        b = self.go(self.tokens, self.request([2, 2, 2]))
        until(lambda: self.engine.waiting == 1, "the next request at the control lines")
        self.assertIsInstance(self.go(next, a)(), EngineDied)
        self.assertEqual(b(), [8])
        self.assertEqual(new.sent, ["GEN 9 2,2,2"])
        self.assertFalse(self.engine.ctl.locked())

    def test_what_it_still_had_to_say_goes_to_its_own_engine(self):
        """Its engine had printed more before it ended: the STOP that a later line calls for is not the new one's."""
        for more in ("T 9", "PP 3 5"):
            with self.subTest(more=more):
                cancel, old = threading.Event(), len(self.procs)
                self.script = lambda c: ["T 7", more] if c.startswith("GEN") and len(self.procs) == old else []
                a = self.request([1] * 5, cancel=cancel)
                self.assertEqual(self.take(a, 1), [7])
                new = self.restart()
                cancel.set()
                self.assertIsInstance(self.go(next, a)(), EngineDied)
                self.assertEqual(new.sent, [])

    def test_a_malformed_line_ends_the_engine_that_wrote_it(self):
        self.then(first=lambda c: ["T 7", "DONE what"] if c.startswith("GEN") else [], second=lambda c: [])
        a = self.request([1] * 5)
        self.assertEqual(self.take(a, 1), [7])
        new = self.restart()
        self.assertIsInstance(self.go(next, a)(), EngineDied)
        self.assertEqual((new.kills, self.engine.alive()), (0, True))

    def in_a_slot(self, *more, cancel=None):
        """A request decoding in slot 0 (slot 1 is somebody's), its engine restarted, slot 0 of the new one somebody's too."""
        self.taken(1)
        self.then(first=lambda c: ["T 7", "DONE 1 5 5.0 1.0 length 0 0 0", "BADM 0 1", "BT 0 9", *more] if c.startswith("BGEN") else [],
                  second=lambda c: [])
        a = self.request([1] * 5, 50, cancel)
        self.assertEqual(self.take(a, 2), [7, 9])
        new = self.restart()
        self.taken(0)
        return a, new

    def untouched(self, new, sent=()):
        e = self.engine
        self.assertEqual((e.slot_busy[0], 0 in e.slot_claims, 0 in e.slot_releasing), (True, True, False))
        self.assertEqual((e.slot_held, e.slot_live), ([[], []], [None, None]))
        self.assertEqual((new.sent, new.kills), (list(sent), 0))

    def test_a_reply_in_a_slot(self):
        a, new = self.in_a_slot()
        self.assertIsInstance(self.go(next, a)(), EngineDied)
        self.untouched(new)

    def test_a_reply_in_a_slot_that_was_to_stop(self):
        cancel = threading.Event()
        a, new = self.in_a_slot("BT 0 11", cancel=cancel)
        cancel.set()
        self.assertIsInstance(self.go(next, a)(), EngineDied)
        self.untouched(new)

    def test_a_reply_in_a_slot_whose_consumer_leaves(self):
        a, new = self.in_a_slot("BT 0 11")
        self.go(a.close)()
        self.untouched(new)

    def test_a_reply_in_a_slot_with_a_malformed_end(self):
        a, new = self.in_a_slot("BDONE 0 what")
        self.assertIsInstance(self.go(next, a)(), EngineDied)
        self.untouched(new)

    def test_a_reply_that_its_engine_had_ended(self):
        a, new = self.in_a_slot("BDONE 0 2 length 5.0 0 0 2")
        self.assertIsInstance(self.go(next, a)(), StopIteration)
        self.untouched(new)

    def test_a_reply_left_alone_in_its_slot(self):
        """It would go on alone, with drafts: its BSTOP is for the engine that has it."""
        old = self.engine.run
        a, new = self.in_a_slot()
        old.slot_busy[1] = False
        self.assertIsInstance(self.go(next, a)(), EngineDied)
        self.untouched(new)

    def test_a_reply_on_its_way_out_of_its_slot(self):
        """Left alone, it was to go on outside: its BDONE is there and its slot given back when its engine is replaced."""
        def first(c):
            if c.startswith("BSTOP"):
                self.procs[0].out("BDONE 0 2 cancel 5.0 0 0 2")
                self.restart()
                self.taken(0)
                return []
            return ["T 7", "DONE 1 5 5.0 1.0 length 0 0 0", "BADM 0 1", "BT 0 9"] if c.startswith("BGEN") else []
        self.then(first=first, second=lambda c: [])
        self.taken(1)
        a = self.request([1] * 5, 50)
        self.assertEqual(self.take(a, 2), [7, 9])
        self.engine.slot_busy[1] = False                # alone now
        self.assertIsInstance(self.go(next, a)(), EngineDied)
        self.untouched(self.procs[1])

    def gives_way(self, script):
        """A read of 1,000 tokens has given way after 900 to a short one that is not over yet.  -> what comes of it"""
        def first(c):
            if c.startswith("GEN"):
                self.a_short_one_waits()
                return ["PP 900 1000"]
            return ["YIELDED 0 900", "DONE 0 900 5.0 0.0 cancel 0 0 0"] if c.startswith("BYIELD") else script(c)
        self.then(first=first, second=script)
        out = self.go(self.tokens, self.request([1] * 1000))
        until(lambda: self.engine.waiting == 2, "the read at the control lines again")
        return out

    def test_a_read_that_gave_way(self):
        out = self.gives_way(lambda c: [])
        new = self.restart()
        self.taken(0)
        self.it_is_in()
        self.assertIsInstance(out(), EngineDied)
        self.untouched(new)

    def waits_for_a_slot(self, request):
        """`request` finds both slots taken.  -> what comes of it"""
        self.taken(0)
        self.taken(1)
        out = self.go(self.tokens, request)
        until(lambda: self.engine.admitting == 1 and not self.engine.ctl.locked(), "the wait for a slot")
        return out

    def test_one_that_was_never_sent_goes_to_the_new_engine(self):
        """As if it came now, whatever that one takes: it is alone there, with slots or without."""
        for self.slots in (2, 0):
            with self.subTest(slots=self.slots):
                self.script = lambda c: ["T 8", "DONE 1 5 5.0 1.0 stop 0 0 0"] if c.startswith("GEN") else []
                out = self.waits_for_a_slot(self.engine.generate([1] * 5, 9, {}, threading.Event()))
                new = self.restart()
                self.assertEqual(out(), [8])
                self.assertEqual((new.sent, self.engine.admitting), (["GEN 9 1,1,1,1,1"], 0))
                self.slots = 2
                self.restart()

    def test_where_it_takes_turns_with_the_ones_after_it(self):
        """The new engine takes one request at a time: a later one's lines and this one's do not mix."""
        a = self.waits_for_a_slot(self.engine.generate([1] * 5, 9, {}, threading.Event()))
        self.slots = 0
        new = self.restart()
        until(lambda: new.sent, "its command")
        b = self.go(self.tokens, self.engine.generate([2, 2, 2], 9, {}, threading.Event()))
        until(lambda: self.engine.waiting == 1, "the later one behind it")
        self.assertEqual(new.sent, ["GEN 9 1,1,1,1,1"])
        new.out("T 8", "DONE 1 5 5.0 1.0 stop 0 0 0")
        self.assertEqual(a(), [8])
        until(lambda: len(new.sent) == 2, "the later one's command")
        new.out("T 9", "DONE 1 3 5.0 1.0 stop 0 0 0")
        self.assertEqual(b(), [9])

    def test_a_read_that_gave_way_has_the_time_of_what_is_left(self):
        """100 tokens, not 1,000; by the engine's word for it, and by its next word if that is another."""
        look = []

        def script(c):
            if c.startswith("BGEN"):
                work = self.engine.run.work
                look.append(work.look().to_read)
                work.line("PP 40 1000\n")
                look.append(work.look().to_read)
                return ["T 8", "DONE 1 1000 5.0 1.0 stop 0 0 0", "BADM 0 0"]
            return []
        out = self.gives_way(script)
        self.it_is_in()
        self.assertEqual(out(), [8])
        self.assertEqual(look, [100, 960])

    def test_and_all_of_it_where_only_the_front_believes_in_a_held_start(self):
        look = []
        self.engine.slot_held[0] = [1] * 900

        def script(c):
            if c.startswith("BGEN"):
                look.append(self.engine.run.work.look().to_read)
                return ["T 8", "DONE 1 1000 5.0 1.0 stop 0 0 0", "BADM 0 0"]
            return []
        self.script = script
        self.taken(1)                                   # not alone: into a slot at once
        self.assertEqual(self.go(self.tokens, self.request([1] * 1000))(), [8])
        self.assertEqual(look, [1000])

    def moved(self, full):
        """A solo reply stopped for a request that waits goes on in a slot; `full`: once one of them is free.  -> to_read"""
        look = []

        def script(c):
            if c.startswith("GEN"):
                self.a_short_one_waits()
                return ["T 7"]
            if c == "STOP":
                for b in range(2 if full else 0):
                    self.taken(b)
                return ["DONE 1 1000 5.0 1.0 cancel 0 0 0"]
            if c.startswith("BGEN"):
                look.append(self.engine.run.work.look().to_read)
                return ["T 8", "DONE 1 1001 5.0 1.0 stop 0 0 1000", "BADM 0 0"]
            return []
        self.script = script
        out = self.go(self.tokens, self.request([1] * 1000))
        if full:
            until(lambda: self.engine.admitting == 1 and not self.engine.ctl.locked(), "the wait for a slot")
            with self.engine.slot_cv:
                self.engine.slot_busy[0] = False
                self.engine.slot_claims.discard(0)
                self.engine.slot_cv.notify_all()
        self.assertEqual(out(), [7, 8])
        return look

    def test_a_reply_moved_to_a_slot_has_nothing_left_to_read(self):
        """The engine has said that it holds all of it but the last token."""
        self.assertEqual(self.moved(False), [1])

    def test_unless_others_were_let_in_while_it_waited_for_a_slot(self):
        self.assertEqual(self.moved(True), [1001])

    def test_a_reply_stopped_for_another_that_waits_for_a_slot(self):
        def first(c):
            if c.startswith("GEN"):
                self.a_short_one_waits()
                return ["T 7"]
            if c == "STOP":
                self.taken(0)
                self.taken(1)
                return ["DONE 1 5 5.0 1.0 cancel 0 0 0"]
            return []
        self.then(first=first, second=lambda c: [])
        a = self.request([1] * 5)
        self.assertEqual(self.take(a, 1), [7])
        out = self.go(next, a)
        until(lambda: self.engine.admitting == 1 and not self.engine.ctl.locked(), "the wait for a slot")
        new = self.restart()
        self.assertIsInstance(out(), EngineDied)
        self.assertEqual((new.sent, self.engine.admitting), ([], 0))


class Admission(Scripted):
    def test_a_badm_that_answers_nothing_admits_nobody(self):
        """No slot is counted as decoding, no slot's reader is sent away, and the request does not wait in a slot for lines that
        will not come: two sides that do not agree about a slot have lost step."""
        for i, line in enumerate(("BADM", "BADM 0", "BADM 7 1", "BADM 1 1", "BADM 0 2", "BADM 0 1 1", "BADM x 1", "BADM -1 1")):
            with self.subTest(line=line):
                if i:
                    self.restart()
                e, p = self.engine, self.procs[-1]
                self.script = lambda c: ["T 7", "DONE 1 5 5.0 1.0 length 0 0 0", line] if c.startswith("BGEN") else []
                self.taken(1)
                queues = list(e.slot_q)
                out = self.go(self.tokens, self.request([1] * 5))()
                self.assertIsInstance(out, EngineDied, line)
                self.assertIn("BADM line does not answer the BGEN for slot 0", str(out))
                self.assertEqual((p.kills, e.run.work.look().owed), (1, "slot 0: a prompt of 5 tokens, 1 written"))
                self.assertTrue(all(q is was for q, was in zip(e.slot_q, queues)))

    def test_nor_does_one_that_nobody_asked_for(self):
        """An engine at rest that says so is at rest: an hour later it is still there."""
        p, work, looks = self.procs[0], self.engine.run.work, []
        self.reports()
        p.out("BADM 7 1", "BADM 1 1", "BADM")
        self.assertEqual(work.look().owed, "")
        look = work.look
        work.look = lambda: (looks.append(self.now), look())[1]
        self.silent_for(3600)
        until(lambda: looks.count(3600) > 1, "a look at it an hour later")
        self.assertEqual((p.kills, self.reported), (0, []))

    def test_an_admission_whose_consumer_leaves_is_read_to_its_answer(self):
        for answer, kills in (("BADM 0 0", 0), ("BADM 1 0", 1)):
            with self.subTest(answer=answer):
                if kills:
                    self.restart()
                p = self.procs[-1]
                self.script = lambda c: ["T 7"] if c.startswith("BGEN") else []
                self.taken(1)
                a = self.request([1] * 5)
                self.assertEqual(self.take(a, 1), [7])
                p.out("DONE 1 5 5.0 1.0 cancel 0 0 0", answer)
                self.go(a.close)()
                self.assertEqual((p.kills, self.engine.ctl.locked(), self.engine.slot_busy[0]), (kills, False, False))


if __name__ == "__main__":
    unittest.main()
