"""What belongs to one engine process (EngineRun) stays with it, and one that falls silent is ended (StrataEngine._watch_silence).

The engine here is a scripted one: it prints when the test says so, and `out` returns once the front has dealt with the line.
With a clock of the test's own and a hook in the books' lock, a line, a command or a restart comes exactly between two steps.
front/test_silent_engine.py has the same over HTTP, with a real process."""
import contextlib
import io
import itertools
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import front.server as server
from front.frontend import ChatTemplate
from front.server import ByteTokenizer, EngineDied, Service, StrataEngine
from front.test_parallel import InOrder, in_line

LONG = 20.0         # s: what must happen is waited for this long; nothing here is expected to take any of it
SECRET = "hunter2"
ADMITTED = ["T 7", "DONE 1 5 5.0 1.0 length 0 0 0", "BADM 0 1"]
WHOLE = ["T 8", "DONE 1 5 5.0 1.0 stop 0 0 0"]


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
        self.pid, self.script, self.sent, self.kills, self.unkillable, self.returncode = next(self.pids), script, [], 0, False, None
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
        for x in lines:
            with self.cv:
                self.printed += 1
                self.q.put(x + "\n")
                assert self.cv.wait_for(lambda: self.asked > self.printed or self.kills, LONG), f"nobody took {x!r}"

    def write(self, text):
        if self.closed or self.returncode is not None:
            raise ValueError("I/O operation on closed file") if self.closed else BrokenPipeError()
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
        with self.cv:
            self.kills += 1
            self.cv.notify_all()
        if not self.unkillable:
            self.end(-9)

    terminate = kill


class Before:
    """The books' lock, which lets `first` happen just before the watch next takes it: after all that it has seen by then."""

    def __init__(self, run, first):
        self.lock, self.first = run.work.lock, first
        run.work.lock = self

    def __enter__(self):
        if self.first and threading.current_thread().name.startswith("silence"):
            first, self.first = self.first, None
            first()
        return self.lock.__enter__()

    def __exit__(self, *a):
        return self.lock.__exit__(*a)


class Scripted(unittest.TestCase):
    def setUp(self):
        self.now, self.procs, self.slots, self.script = 0.0, [], 2, lambda command: []
        self.said = io.StringIO()
        self.log = Path(self.enterContext(tempfile.TemporaryDirectory())) / "engine.log"
        for p in (contextlib.redirect_stdout(self.said), mock.patch.object(server, "popen", self.popen),
                  mock.patch.object(StrataEngine, "batch_silence_s", 0.04)):     # by the test's clock; looked at every 10 ms
            self.enterContext(p)
        self.engine = StrataEngine("engine", ["--batch", "2"], log=str(self.log))
        self.addCleanup(self.engine.close)
        self.clocked()

    def popen(self, cmd, **kw):
        self.procs.append(Proc(self.slots, lambda command: self.script(command)))
        return self.procs[-1]

    def clocked(self):
        if (work := self.engine.run.work) is not None:
            work.clock, work.heard = (lambda: self.now), self.now

    def test_of_two_slot_counts_the_last_one_is_asked_for(self):
        for args, said in ((["--batch", "3", "--batch", "2"], False), (["--batch", "2", "--batch", "3"], True)):
            with self.subTest(args=args):
                self.said.seek(self.said.truncate(0))
                engine = StrataEngine("engine", args, log=str(self.log))
                self.addCleanup(engine.close)
                self.assertEqual("3 asked, the engine runs 2" in self.said.getvalue(), said, self.said.getvalue())

    def restart(self):
        """The engine's process has ended and another one is up."""
        self.engine.starting = True                     # as the restart marks it: who waits goes on waiting
        self.procs[-1].end(-9)
        self.engine.restart()
        self.clocked()
        return self.procs[-1]

    def silent_for(self, seconds):
        self.now += seconds

    def decoding(self, slot=0):
        """The present engine decodes in `slot`, for nobody in particular."""
        self.engine._send(f"BGEN {slot} 9 1,2,3")
        self.procs[-1].out(f"BADM {slot} 1")
        self.engine.run.lines.get_nowait()              # read by whoever asked for it

    def taken(self, *slots):
        """`slots` of the present engine are somebody else's."""
        with self.engine.slot_cv:
            for b in slots:
                self.engine.slot_busy[b] = True
                self.engine.slot_claims.add(b)

    def untouched(self, new, sent=()):
        """Slot 0 of the new engine is still somebody else's, and it has heard nothing but `sent`."""
        e = self.engine
        self.assertEqual((e.slot_busy[0], e.slot_claims, e.slot_releasing), (True, {0}, set()))
        self.assertEqual((e.slot_held, e.slot_live), ([[], []], [None, None]))
        self.assertEqual((new.sent, new.kills, e.alive()), (list(sent), 0, True))

    def go(self, fn, *args):
        """`fn` on a thread of its own (`.thread`) -> what it gives or raises, once it is asked for."""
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
        result.thread = t
        return result

    def request(self, ids, max_new=9, cancel=None):
        return self.engine.generate(ids, max_new, {}, cancel or threading.Event())

    @staticmethod
    def tokens(g):
        return [t for t in g if t is not None]

    def take(self, g, n):
        """The first n tokens of a request, which then waits for whoever reads it."""
        return self.go(lambda: list(itertools.islice((t for t in g if t is not None), n)))()

    def reports(self, *steps):
        """The report on a silent engine: the next step in its place, each time it is asked for one."""
        self.reported, left = [], iter(steps)

        def report(procs):
            self.reported.append([p.pid for p in procs])
            next(left, lambda: None)()
            yield "all of the report"
        self.enterContext(mock.patch.object(server, "process_report", report))


class Watch(Scripted):
    def test_silent_all_along(self):
        p = self.procs[0]
        p.unkillable = True                             # inside its driver: who waits for it does not wait for that
        self.reports()
        a = self.go(self.tokens, self.request([1, 2, 3]))
        until(lambda: p.sent, "its command")
        b = self.go(self.tokens, self.request([4, 5]))
        until(lambda: self.engine.waiting == 1, "the next one, not sent yet")
        self.silent_for(1000)
        self.assertEqual(str(a()), "the engine said nothing for 1000 s while it owed an answer; the server ended it")
        self.assertIn("it was not sent", str(b()))
        self.assertEqual((p.kills, self.engine.alive(), self.engine.ctl.locked()), (1, False, False))
        self.assertIn(f"engine process {p.pid} said nothing for 1000 s (a prompt of 3 tokens, 0 read)", self.log.read_text())
        until(lambda: f"process {p.pid} said nothing for 1000 s (a prompt of 3 tokens, 0 read): ended" in self.said.getvalue(), "the journal")

    def goes_on(self, first):
        """It decodes and falls silent.  `first` happens when the report is done and the watch has only to take the books' lock:
        the engine is alive when the next report comes."""
        again, done = threading.Event(), threading.Event()
        self.addCleanup(done.set)
        self.reports(lambda: Before(self.engine.run, first), lambda: (again.set(), done.wait(LONG)))
        self.decoding()
        self.silent_for(1000)
        until(lambda: again.is_set() or self.procs[0].kills, "another report, or its end")
        self.assertEqual((self.procs[0].kills, self.engine.alive()), (0, True))
        self.assertIn("it goes on", self.said.getvalue())

    def a_line(self):
        """... that leaves the slot decoding, and as long a silence after it: a new one, with a report of its own."""
        self.procs[0].out("BT 0 5")
        self.silent_for(1000)

    def test_a_line_just_before_the_kill(self):
        self.goes_on(self.a_line)

    def a_long_prompt(self):
        """... for the slot that is free: 133,000 tokens, 266 s more; they pass once it was left alone."""
        self.now = 200.0
        self.engine._send("BGEN 1 9 " + ",".join(["7"] * 133_000))
        self.go(lambda: (until(lambda: "it goes on" in self.said.getvalue(), "that it goes on"), self.silent_for(100)))

    def test_a_command_just_before_the_kill(self):
        self.goes_on(self.a_long_prompt)

    def test_nothing_is_booked_between_the_last_look_and_the_kill(self):
        p, work, held = self.procs[0], self.engine.run.work, []
        look, kill = work.look, p.kill

        def then(what):
            held.append(not self.go(work.lock.acquire, False)())    # could another thread have it?
            return what()
        self.reports(lambda: setattr(work, "look", lambda: then(look)))
        p.kill = lambda: then(kill)
        self.decoding()
        self.silent_for(1000)
        until(lambda: p.kills, "its end")
        self.assertEqual(held, [True, True])

    def test_another_engine_by_the_time_the_report_is_done(self):
        """The one that took its place has printed as many lines and owes as much: it is not the one that was looked at."""
        old, run, new = self.procs[0], self.engine.run, []

        def restarted():
            new.append(self.restart())
            self.decoding()
        self.reports(restarted)
        self.decoding()
        self.silent_for(1000)
        until(lambda: not [t for t in threading.enumerate() if t.name == f"silence of {old.pid}"], "the old watch's end")
        self.assertEqual((new[0].kills, self.engine.alive(), self.engine.run.why, run.why), (0, True, None, None))
        self.assertEqual(self.reported, [[old.pid]])
        self.assertIn("all of the report", self.log.read_text())    # though the restart closed the old engine's log

    def test_the_word_of_one_that_waits_is_for_the_books_alone(self):
        """Among the lines of whoever is at the control lines it would put off the heartbeat of a request that hears nothing else."""
        self.procs[0].out("BWAIT 1")
        self.assertTrue(self.engine.run.lines.empty())

    WAYS = (([*ADMITTED, "BT 0 9"], lambda w: 0 in w.slots and w.slots[0]["written"] == 2, "BSTOP 0", "slot 0"),        # a request in its slot, or in its read
            (["PP 2 5"], lambda w: w.command and w.command["read"] == 2, "STOP", "the prompt it reads"))
    ENDS = {"STOP": ["DONE 0 2 5.0 0.0 cancel 0 0 0", "BADM 0 0"], "BSTOP 0": ["BDONE 0 2 cancel 1.0 0 0 2"]}

    def one_gets_stuck(self, lines, there, obeys=True):
        """An engine that says who waits.  A request in slot 0, of which it says nothing more while it goes on in slot 1.  -> (the request, unread so far; what makes 360 s pass)"""
        self.slots = "2 waits=1"
        self.enterContext(mock.patch.object(StrataEngine, "batch_silence_s", 1000))
        self.enterContext(mock.patch.object(StrataEngine, "stream_silence_s", 300))
        p = self.restart()
        self.taken(1)
        self.decoding(1)
        ends = dict(self.ENDS) if obeys else {}
        self.script = lambda c: lines if c.startswith("BGEN 0") else ends.pop(c, [])       # (told twice it says it once)

        def passes(n=6):
            until(lambda: there(self.engine.run.work), "its last word")
            for _ in range(n):
                self.silent_for(60)
                p.out("BT 1 7")
        self.kept = self.request([1] * 5, 50)               # (until the engine is gone: closed before that, by a test that fails, it would wait for its end)
        return self.kept, passes

    def test_a_request_told_that_it_is_stuck(self):
        """It ends with an error, and the engine is told once to stop it.  A word meant for another request is nobody's: neither the one that had the lines or the slot before, nor the next."""
        for lines, there, sent, why in self.WAYS:
            with self.subTest(why=why):
                a, passes = self.one_gets_stuck(lines, there)
                run, p, out = self.engine.run, self.procs[-1], self.go(self.tokens, a)
                until(lambda: there(run.work), "its last word")
                mine = (run.work.slots.get(0) or run.work.command)["number"]
                for q in (run.lines, run.slot_q[0]):
                    q.put(f"STUCK {mine - 1} somebody else")
                    q.put(f"STUCK {mine + 1} somebody else")
                time.sleep(0.1)
                passes()
                self.assertIsInstance(out(), server.StreamStuck)
                self.assertRegex(str(out()), f"^the engine went on but said nothing of {why} for 3[06]0 s$")
                until(lambda: not run.slot_busy[0], "its slot given back")
                self.assertEqual((sent in p.sent, p.kills, run.ctl.locked(), run.slot_releasing, run.work.command, list(run.work.slots)), (True, 0, False, set(), None, [1]))

    def test_nobody_has_to_read_that(self):
        """Its reader is in a write to a client that takes nothing: the engine is told all the same, and has ended it before anybody reads on; or it does not, and is ended itself."""
        for lines, there, sent, why in self.WAYS:
            for obeys in (True, False):
                with self.subTest(why=why, obeys=obeys):
                    a, passes = self.one_gets_stuck(lines, there, obeys)
                    self.take(a, 2) if sent != "STOP" else self.go(lambda: next(a))()       # ... and from here on nobody reads it
                    run, p = self.engine.run, self.procs[-1]
                    passes()
                    until(lambda: sent in p.sent, "its stop")
                    if obeys:
                        until(lambda: run.work.command is None and list(run.work.slots) == [1], "that the engine has ended it")
                        self.assertEqual((p.kills, run.slot_busy[0]), (0, True))            # (nobody else's as long as its reader has not let go)
                    else:
                        passes(10)
                        until(lambda: p.kills, "the engine's end")
                        self.assertEqual(run.why, f"the engine did not say in 600 s that {why} is over, which it was told to stop; the server ended it")
                    self.go(a.close)()
                    until(lambda: not run.slot_busy[0], "its slot given back")
                    self.assertFalse(run.ctl.locked())

    def test_it_is_told_in_one_step(self):
        """Between the look at the books and its stop in there nothing can come in, neither its end nor somebody else in its slot: the books are locked, for its reader's word as well."""
        a, passes = self.one_gets_stuck(*self.WAYS[0][:2])
        out, run, held = self.go(self.tokens, a), self.engine.run, []
        until(lambda: 0 in run.work.slots, "its slot")
        put, sent = run.slot_q[0].put, run.work.sent
        run.slot_q[0].put = lambda x, *k: (held.append(run.work.lock._is_owned()) if str(x).startswith("STUCK") else None, put(x, *k))
        run.work.sent = lambda text: (held.append(run.work.lock._is_owned()) if text.startswith("BSTOP") and not held else None, sent(text))[1]
        passes()
        self.assertIsInstance(out(), server.StreamStuck)
        self.assertEqual(held, [True, True])

    def test_whoever_has_the_slot_next_is_not_stopped(self):
        """Somebody is writing to the engine just then, and by the time the stop's turn comes the stuck one has ended and its slot is another's: it is not told to anybody."""
        a, passes = self.one_gets_stuck(*self.WAYS[0][:2])
        self.take(a, 2)                                         # (and nobody reads it any further, or it would say so itself)
        run, p, asked = self.engine.run, self.procs[-1], []
        number = run.work.number
        run.work.number = lambda slot: (asked.append(slot), number(slot))[1]
        with run.wlock:
            passes()
            until(lambda: run.work.slots[0]["stop"] is not None, "its stop, in the books")
            p.out("BDONE 0 2 cancel 1.0 0 0 2")
            run.work.sent("BGEN 0 9 1,2,3")
            p.out("BADM 0 1")
            self.assertEqual(asked, [])
        until(lambda: asked and not run.wlock.locked(), "that the watch has had its turn")
        self.assertEqual((asked, [x for x in p.sent if x.startswith("BSTOP")]), ([0], []))
        p.out("BDONE 0 1 stop 1.0 0 0 1")

    def test_an_engine_that_takes_no_command_is_ended_too(self):
        """The stop cannot be written: it reads nothing any more.  That holds up neither the watch nor the engine's lines."""
        a, passes = self.one_gets_stuck(*self.WAYS[0][:2], obeys=False)
        out, run, p, full = self.go(self.tokens, a), self.engine.run, self.procs[-1], threading.Event()
        until(lambda: 0 in run.work.slots, "its slot")
        write, kill = p.write, p.kill
        p.write = lambda text: full.wait(LONG) and write(text) if text.startswith("BSTOP") else write(text)
        p.kill = lambda: (kill(), full.set())
        passes()
        until(lambda: run.work.slots[0]["stop"] is not None, "its stop, in the books")
        passes(10)
        until(lambda: p.kills, "the engine's end")
        self.assertIsInstance(out(), (server.StreamStuck, EngineDied))

    def test_a_command_that_the_engine_does_not_take(self):
        """It reads nothing any more, and a long prompt stands in the pipe: whoever writes it has the turn to write, and nobody can tell the engine anything. Others go on. The prompt's time
        counts all the same, and then the time for its end."""
        a, passes = self.one_gets_stuck([], lambda w: w.command)
        p, full = self.procs[-1], threading.Event()
        write, kill = p.write, p.kill
        p.write = lambda text: full.wait(LONG) and write(text) if text.startswith("BGEN 0") else write(text)
        p.kill = lambda: (kill(), full.set())
        out, run = self.go(self.tokens, a), self.engine.run
        until(lambda: run.work.command and run.wlock.locked(), "that it is written")
        passes()
        until(lambda: run.work.command["stop"] is not None, "its stop, in the books")
        self.assertEqual(p.kills, 0)
        passes(10)
        until(lambda: p.kills, "the engine's end")
        self.assertIsInstance(out(), EngineDied)

    def test_two_watches_do_not_start_two_reports(self):
        """Whether one is under way and the start of the next are one step: the lock is held at both."""
        held, start = [], threading.Thread.start

        def probe():
            held.append(not self.go(self.engine.slot_cv.acquire, False)())

        def started(thread):
            if thread is self.engine.reporter:
                probe()
            start(thread)
        self.engine.reporter = mock.Mock(is_alive=probe)            # (None: it is not)
        self.reports()
        with mock.patch.object(threading.Thread, "start", started):
            self.decoding()
            self.silent_for(1000)
            until(lambda: self.procs[0].kills, "its end")
        self.assertEqual(held, [True, True])

    def test_one_report_at_a_time(self):
        """One that is held up, by its log or by the driver, holds up neither the end nor the next engine's, which has none."""
        fifo, real = self.log.with_name("fifo"), self.engine.log_path
        os.mkfifo(fifo)
        free = threading.Event()
        self.addCleanup(free.set)
        self.enterContext(mock.patch.object(server, "SILENT_REPORT_S", 0.2))
        self.reports(lambda: free.wait(LONG))
        self.engine.log_path = str(fifo)                # nobody reads it: it does not even open
        self.decoding()
        self.silent_for(1000)
        until(lambda: self.procs[0].kills, "its end")
        self.assertEqual(self.reported, [])
        self.restart()
        self.assertEqual(self.engine.log_path, real)
        self.decoding()
        self.silent_for(1000)
        until(lambda: self.procs[1].kills, "the next one's end")
        until(lambda: "ended; no report on it, an older one is still stuck" in self.said.getvalue(), "word of that")
        self.assertEqual(self.reported, [])
        with open(fifo) as f:                           # now it opens, and the report goes on to be held up by the driver
            until(lambda: self.reported == [[self.procs[0].pid]], "the first report")
            free.set()
            self.assertIn("all of the report", f.read())
        until(lambda: not self.engine.reporter.is_alive(), "its end")
        self.restart()
        self.decoding()
        self.silent_for(1000)
        until(lambda: self.reported[1:] == [[self.procs[2].pid]], "a report again")


class Report(Scripted):
    def tools(self, held=""):
        """gdb and nvidia-smi as stand-ins, `held` one of them stuck past every signal, as in a driver.  gdb prints as the
        real one does: where it stopped the process, before any -ex, then what it is asked for."""
        d = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (d / "gdb").write_text(f"""#!{sys.executable}
import sys
a = sys.argv[1:]
options = lambda flag: [y for x, y in zip(a, a[1:]) if x == flag]
text = "..." if "set print frame-arguments none" in options("-iex") else '"{SECRET}"'
print(f"read_prompt (text={{text}}) at session.cpp:1")
if "thread apply all bt 16" in options("-ex"):
    print("Thread 1 (LWP " + options("-p")[0] + f"): #0  read_prompt (text={{text}}) at session.cpp:1")
""")
        (d / "nvidia-smi").write_text("#!/bin/sh\necho 0, 0 %, 40 W, 35, 100 MiB\n")
        for f in d.iterdir():
            f.chmod(0o755)
        self.enterContext(mock.patch.dict(os.environ, {"PATH": f"{d}:{os.environ['PATH']}"}))
        real, self.reached, self.free = subprocess.run, threading.Event(), threading.Event()
        self.addCleanup(self.free.set)

        def run(cmd, **kw):
            if Path(cmd[0]).name == held:
                self.reached.set()
                self.free.wait(LONG)
            return real(cmd, **kw)
        self.enterContext(mock.patch.object(server.subprocess, "run", run))
        self.procs[-1].pid = os.getpid()                # one with threads to look at
        self.stack = f"process {os.getpid()}: Thread 1 (LWP {os.getpid()}): #0  read_prompt (text=...) at session.cpp:1"

    def test_what_was_found_is_out_when_the_driver_holds_nvidia_smi(self):
        self.tools("nvidia-smi")
        self.decoding()
        self.silent_for(1000)
        self.assertTrue(self.reached.wait(LONG))
        self.assertRegex(self.log.read_text(), rf"process {os.getpid()}: \d+ thread\(s\) '[^']+', state \w, in ")
        self.assertIn(self.stack, self.log.read_text())
        self.assertEqual(self.procs[0].kills, 0)
        self.free.set()
        until(lambda: self.procs[0].kills, "its end, the report done")
        self.assertIn("card 0, 0 %, 40 W", self.log.read_text())

    def test_no_stack_of_a_process_that_has_its_number_by_now(self):
        self.tools()
        with mock.patch.object(server, "proc_stat", side_effect=lambda pid, n=itertools.count(): ("sfnx", "S", next(n))):
            said = "\n".join(server.process_report(self.procs))
        self.assertIn("has ended", said)
        self.assertNotIn("Thread 1", said)

    def test_no_word_of_a_conversation(self):
        """Not from the engine's last line, whatever it is, nor from an argument in a stack."""
        self.tools()
        for i, line in enumerate((f"BT 0 {SECRET}", f"PP 5 9 1.0 1.0 {SECRET}", f"{SECRET} was the word", f"ERR {SECRET}")):
            with self.subTest(line=line):
                p = self.procs[-1]
                p.pid = os.getpid()
                self.decoding()
                out = self.go(self.tokens, self.request([1, 2, 3]))
                until(lambda: len(p.sent) > 1, "its command")
                p.out(line)
                self.silent_for(1000)
                until(lambda: self.said.getvalue().count("ended") == i + 1, "its end")
                error = "" if line[:3] == "ERR" else str(out())     # (an ERR is that request's own answer)
                self.assertNotIn(SECRET, self.log.read_text() + self.said.getvalue() + error)
                self.restart()
        self.assertEqual(self.log.read_text().count(self.stack), 4)


class Requests(Scripted):
    def test_the_new_engine_does_not_wait_for_an_old_request(self):
        """Its consumer reads nothing for a while; it had the control lines of an engine that is gone."""
        self.script = lambda c: ["T 7"] if c.startswith("GEN") else []
        a = self.request([1] * 5)
        self.assertEqual(self.take(a, 1), [7])
        new = self.restart()
        self.script = lambda c: WHOLE if c.startswith("GEN") else []
        self.assertEqual(self.go(self.tokens, self.request([2, 2, 2]))(), [8])
        self.assertIsInstance(self.go(next, a)(), EngineDied)
        self.assertEqual((new.sent, self.engine.ctl.locked()), (["GEN 9 2,2,2"], False))

    def test_an_old_request_leaves_the_new_engine_alone(self):
        """Its own had printed more before it ended, which it reads only now: nothing that follows from that is the new one's."""
        for lines, n, cancelled, alone, comes in (
                (["T 7", "T 9"], 1, True, False, EngineDied), (["T 7", "PP 3 5"], 1, True, False, EngineDied),     # STOP
                (["T 7", "DONE what"], 1, False, False, EngineDied), ([*ADMITTED, "BDONE 0 what"], 1, False, False, EngineDied),   # its kill
                ([*ADMITTED, "BT 0 9"], 1, True, False, EngineDied), ([*ADMITTED, "BT 0 9"], 2, False, True, EngineDied),   # BSTOP
                ([*ADMITTED], 1, False, False, EngineDied), ([*ADMITTED, "BDONE 0 1 length 5.0 0 0 1"], 1, False, False, StopIteration)):
            with self.subTest(lines=lines, cancelled=cancelled, alone=alone):
                cancel, run = threading.Event(), self.engine.run
                if "BADM 0 1" in lines:
                    self.taken(1)                       # not alone: into slot 0
                self.script = lambda c: lines if c.startswith(("GEN", "BGEN")) else []
                a = self.request([1] * 5, 50, cancel)
                self.take(a, n)
                new = self.restart()
                self.taken(0)
                if cancelled:
                    cancel.set()
                if alone:
                    run.slot_busy[1] = False
                self.assertIsInstance(self.go(next, a)(), comes)
                self.untouched(new)
                self.restart()

    def a_short_one_waits(self):
        """Another request at the control lines, with ten tokens to read."""
        with self.engine.slot_cv:
            in_line(self.engine, [0] * 10, time.monotonic() + 3600, has_slot=True)      # (it looks all the time)

    def test_what_has_begun_ends_with_its_engine(self):
        """Also while nothing of it is on its way: a reply that waits for a slot, a read that gave way."""
        def stopped(c):                                 # for a request that waits; no slot is free then
            if c.startswith("GEN"):
                self.a_short_one_waits()
                return ["T 7"]
            if c == "STOP":
                self.taken(0, 1)
                return ["DONE 1 5 5.0 1.0 cancel 0 0 0"]
            return []

        def gives_way(c):
            if c.startswith("GEN"):
                self.a_short_one_waits()
                return ["PP 900 1000"]
            return ["YIELDED 0 900", "DONE 0 900 5.0 0.0 cancel 0 0 0"] if c.startswith("BYIELD") else []
        e, gone = self.engine, self.engine._gone

        def seen(run):                                  # its engine is there, it sees; then it is not, and it is this one's turn
            there = not gone(run)
            if there and not left and waits():
                left.append(self.restart())
                self.taken(0)
                e.waiting, e.wait_lens[:] = 1, []
            return not there
        for (script, ids, waits), just_then in itertools.product(((stopped, [1] * 5, lambda: e.admitting == 1),
                                                                  (gives_way, [1] * 1000, lambda: e.waiting == 2)), (False, True)):
            with self.subTest(script.__name__, just_then=just_then):
                self.script, left = script, []
                if just_then:
                    e._gone = seen
                out = self.go(self.tokens, self.request(ids, 50))
                until(lambda: left if just_then else waits(), "that it waits")
                self.script = lambda c: []
                if not just_then:
                    left.append(self.restart())
                    self.taken(0)
                self.assertIsInstance(out(), EngineDied)
                self.untouched(left[0])
                self.assertFalse(e.ctl.locked())        # nor does it leave with the new one's lines
                e._gone, e.waiting, e.wait_lens[:] = gone, 0, []
                self.assertEqual(e.admitting, 0)
                self.restart()

    def test_a_reply_on_its_way_out_of_its_slot(self):
        """Left alone, it was to go on outside: its BDONE is there when its engine is replaced."""
        def script(c):
            if c.startswith("BSTOP"):
                self.procs[0].out("BDONE 0 2 cancel 5.0 0 0 2")
                self.restart()
                self.taken(0)
            return [*ADMITTED, "BT 0 9"] if c.startswith("BGEN") else []
        self.script = script
        self.taken(1)
        a = self.request([1] * 5, 50)
        self.assertEqual(self.take(a, 2), [7, 9])
        self.engine.slot_busy[1] = False                # alone now
        self.assertIsInstance(self.go(next, a)(), EngineDied)
        self.untouched(self.procs[1])

    def test_a_read_that_gave_way_is_no_empty_answer(self):
        """The restart comes when it has read YIELDED, and not yet that its read is over."""
        self.taken(1)
        self.script = lambda c: ["YIELDED 0 900", "PP 900 1000", "DONE 0 900 5.0 0.0 cancel 0 0 0", "BADM 0 0"] if c.startswith("BGEN") else []
        a = self.request([1] * 1000)
        self.assertIsNone(self.go(next, a)())
        self.restart()
        self.assertIsInstance(self.go(self.tokens, a)(), EngineDied)

    # 20,000 tokens, 4,000 of them held; it gives way at 12,000, and then once more while it waits for pages
    WAY = (["YIELDED 0 12000 1", "DONE 0 12000 800.0 0.0 cancel 0 0 4000", "BADM 0 0"], ["YIELDED 0 0 1", "DONE 0 0 0.0 0.0 cancel 0 0 0", "BADM 0 0"])

    def gives_way(self, *legs, cancel=None):
        """What the engine says to one BGEN after another; `cancel`: the client leaves with the last of them."""
        sent = []

        def script(c):
            if not c.startswith("BGEN"):
                return []
            sent.append(c)
            if cancel is not None and len(sent) == len(legs):
                cancel.set()
            return legs[len(sent) - 1]
        self.taken(1)                                   # (not alone: into slot 0)
        self.script = script
        return sent

    def test_a_read_that_gave_way_twice_and_then_finished_has_all_its_figures(self):
        sent = self.gives_way(*self.WAY, ["T 7", "DONE 1 20000 500.0 1.0 length 0 0 12000", "BADM 0 0"])
        said = self.go(lambda: (self.tokens(self.request([1] * 20000, 1)), dict(self.engine.last)))()
        self.assertEqual((len(sent), said[0]), (3, [7]))
        self.assertEqual({k: said[1][k] for k in ("prompt_tokens", "reused", "prompt_ms")}, {"prompt_tokens": 20000, "reused": 4000, "prompt_ms": 1300.0})

    def test_a_part_that_had_to_make_room_is_nobodys_any_more(self):
        """BLOST 0: the lane of a read that gave way after 12,000 of its 20,000 tokens is empty, and no cache has them.  It says so before the read has booked them, or after; what the read leaves there the next
        time is its own again."""
        way, rest = self.WAY[0], ["T 7", "DONE 1 20000 1300.0 1.0 length 0 0 0", "BADM 0 0"]
        lost, again = [way[0], "BLOST 0", *way[1:]], ["YIELDED 0 15000 2", "DONE 0 15000 900.0 0.0 cancel 0 0 0", "BADM 0 0"]
        take, wait_len, e = StrataEngine._take_control, StrataEngine._wait_len, self.engine
        e.giveway_new = True
        for legs, late, then, left in (([way], False, [(1, 12000)] * 2, 8000), ([lost], False, [(0, 0)] * 2, 20000), ([way], True, [(1, 12000), (0, 0)], 20000),
                                       ([lost, again], False, [(0, 0)] * 2 + [(1, 15000)] * 2, 5000)):
            with self.subTest(legs=legs, late=late):
                books, to_read = [], []

                def turn(engine, *a, **kw):
                    if "after_epoch" in kw:             # it has given way, and waits for its turn
                        books.append((len(e.slot_owed), len(e.slot_held[0])))
                        if late:
                            self.procs[-1].out("BLOST 0")
                        books.append((len(e.slot_owed), len(e.slot_held[0])))
                    return (yield from take(engine, *a, **kw))

                def look(engine, prompt, who=None):
                    to_read.append(wait_len(engine, prompt, who))
                    return to_read[-1]
                sent = self.gives_way(*legs, rest)
                with mock.patch.object(StrataEngine, "_take_control", turn), mock.patch.object(StrataEngine, "_wait_len", look):
                    self.assertEqual(self.go(lambda: self.tokens(self.request([1] * 20000, 1)))(), [7])
                self.assertEqual((len(sent), books, to_read[-1], e.slot_owed), (len(legs) + 1, then, left, {}))

    def test_what_a_slot_holds_is_what_the_engine_said_last(self):
        """A reply in slot 0 is over, BDONE, and then its lane has had to make room, BLOST: all of it before the request comes to read its BDONE, or after.  However late that runs on,
        the slot holds nothing, nor does any cache.  So the next conversation goes there, and not where another one is that comes back, and the reply's next turn counts as the long read
        that it is.  As much for one that is left at its stop, whose BDONE is waited for behind its back."""
        self.slots, held = 3, [1] * 2000 + [7]
        for late, left in itertools.product((True, False), repeat=2):
            with self.subTest(late=late, left=left):
                p = self.restart()
                e = self.engine
                e.info, e.giveway_new = {**e.info, "conversation_cache_mib": 64}, True
                self.taken(2)                           # (not alone: into a slot)
                e._holds(e.run, 1, [2] * 2000)
                e._holds(e.run, 0, [1] * 1000)
                self.script = lambda c: ["T 7", "DONE 1 2000 5.0 1.0 length 0 0 1000", "BADM 0 1"] if c.startswith("BGEN 0 ") else []
                a = self.request([1] * 2000)
                self.assertEqual((self.take(a, 1), e.slot_held[0]), ([7], []))      # (nobody else can go on from there while it decodes)
                if left and not late:
                    self.go(a.close)()
                    self.assertEqual((p.sent[-1], e.answered), ("BSTOP 0", [[1] * 2000]))      # (it still writes: nothing is lost)
                p.out("BT 0 8", "BDONE 0 2 length 10.0 0 0 1")
                self.assertEqual(e.slot_held[0], held)  # (the last word has been in no window)
                if late:
                    p.out("BLOST 0")
                    self.assertEqual(e.slot_held[0], [])
                if left and late:                       # (the client goes, and nobody has read its BDONE)
                    self.go(a.close)()
                if not left:
                    self.assertEqual(self.go(self.tokens, a)(), [8])
                until(lambda: not e.slot_busy[0], "its slot given back")
                self.assertEqual((e.slot_held[0], e._wait_len([*held, 8, 9])), (held, 2) if not late else ([], 2003))
                if not late:
                    p.out("BLOST 0")
                self.assertEqual((e.slot_held, e.answered, e._wait_len([*held, 8, 9])), ([[], [2] * 2000, []], [], 2003))
                with e.slot_cv:
                    self.assertEqual(e.pick_slot([3] * 9), 0)

    def test_the_part_that_one_alone_has_read_is_there_whatever_was_lost_before(self):
        """BLOST 0, and then a read on the solo path gives way into slot 0: what it has read is there, and nobody else's until it is back.  Unless that is lost as well."""
        e, take = self.engine, StrataEngine._take_control
        for again in (False, True):
            with self.subTest(again=again):
                books, sent = [], []

                def script(c):
                    sent.append(c.split()[0])
                    if c.startswith("GEN"):
                        self.a_short_one_waits()
                        return ["PP 900 3000"]
                    if c.startswith("BYIELD"):
                        return ["YIELDED 0 900 1", *["BLOST 0"] * again, "DONE 0 900 5.0 0.0 cancel 0 0 0"]
                    return ["T 7", "DONE 1 3000 5.0 1.0 stop 0 0 900", "BADM 0 0"] if c.startswith("BGEN") else []

                def turn(engine, *a, **kw):
                    if "after_epoch" in kw:             # it has given way, and waits for its turn
                        books.append((len(e.slot_held[0]), 0 in e.slot_owed))
                        with e.slot_cv:                 # the short one is through
                            e.wait_lens.clear()
                            e.waiting = 0
                    return (yield from take(engine, *a, **kw))
                self.script = script
                self.procs[-1].out("BLOST 0")
                with mock.patch.object(StrataEngine, "_take_control", turn):
                    self.assertEqual(self.go(self.tokens, self.request([1] * 3000))(), [7])
                self.assertEqual((sent, books, e.slot_owed), (["GEN", "BYIELD", "BGEN"], [(0, False) if again else (900, True)], {}))
                self.restart()

    def test_the_way_back_to_the_solo_path_is_no_reading(self):
        """800 ms and 5 in two legs, then alone, and 20 ms to move back: it read for 805."""
        sent = self.gives_way(self.WAY[0], ["T 7", "DONE 1 20000 5.0 1.0 length 0 0 12000", "BADM 0 1"])
        legs, moved = self.script, ["T 9", "DONE 1 20002 20.0 1.0 stop 0 0 20001"]
        self.script = lambda c: legs(c) or (["BDONE 0 2 cancel 10.0 0 0 1"] if c.startswith("BSTOP") else moved if c.startswith("GEN") else [])
        e = self.engine
        with mock.patch.object(e, "_may_go_solo", lambda *a: True):
            out = self.go(lambda: (self.tokens(self.request([1] * 20000, 50)), dict(e.last)))
            until(lambda: len(sent) == 2 and e.run.slot_live[0] and e.run.slot_live[0]["state"] == "decoding", "its slot")
            with e.slot_cv:                             # (alone from here)
                e.slot_busy[1] = False
                e.slot_claims.discard(1)
            self.procs[-1].out("BT 0 8")
            tokens, last = out()
        self.assertEqual((tokens, last["reused"], last["prompt_ms"]), ([7, 8, 9], 4000, 805.0), last)

    def test_a_client_that_leaves_as_the_read_gives_way(self):
        """Between the engine's DONE for that and its BADM, or before either is read: no figures, as for any read that gave way and did not come to its end."""
        for late in (True, False):
            with self.subTest(late=late):
                cancel, run = threading.Event(), self.engine.run
                self.gives_way(["PP 4000 20000", *(self.WAY[0][:2] if late else [])])
                a = self.request([1] * 20000, 50, cancel)

                def leaves():
                    next(a)                             # (its reader has the progress line)
                    if late:
                        for _ in a:
                            pass
                    else:
                        a.close()
                    return dict(self.engine.last)
                last = self.go(leaves)
                if late:
                    until(lambda: run._last_done is not None, "the engine's DONE")
                    cancel.set()
                else:
                    until(lambda: self.procs[-1].sent, "its command")
                self.procs[-1].out(*([] if late else self.WAY[0][:2]), self.WAY[0][2])
                last = last()
                self.assertEqual([last.get(k, 0) for k in ("prompt_tokens", "reused", "prompt_ms")], [None] * 3, last)
                self.engine.wait_lens[:], self.engine.waiting = [], 0
                self.restart()

    def test_what_was_never_sent_goes_to_the_new_engine(self):
        """As if it came now: alone there, whether that one has slots or takes one request at a time."""
        e = self.engine
        for self.slots, at_the_lines in itertools.product((2, 0), (True, False)):
            with self.subTest(slots=self.slots, at_the_lines=at_the_lines):
                if at_the_lines:                        # they are another request's, which does not give them back
                    self.assertTrue(e.ctl.acquire(timeout=LONG))
                else:
                    self.taken(0, 1)
                out = self.go(self.tokens, self.request([1] * 5))
                until(lambda: e.waiting == 1 if at_the_lines else e.admitting == 1 and not e.ctl.locked(), "that it waits")
                new, slots = self.restart(), self.slots
                until(lambda: new.sent, "its command")
                later = self.go(self.tokens, self.request([2, 2, 2]))
                until(lambda: e.waiting == 1, "a later one, behind it")
                self.assertEqual((new.sent, e.admitting), (["GEN 9 1,1,1,1,1"], 0))
                self.script = lambda c: ["T 9", "DONE 1 3 5.0 1.0 stop 0 0 0", *(["BADM 0 0"] if c[0] == "B" else [])] if "GEN" in c else []
                new.out(*WHOLE)
                self.assertEqual((out(), later()), ([8], [9]))
                self.assertEqual("STOP" in new.sent, bool(slots))   # for the one that waits, where the first can go on in a slot
                self.script, self.slots = lambda c: [], 2
                self.restart()

    def test_the_engine_whose_lines_it_gets_says_which_way_it_goes(self):
        """Not the one it came to: that one takes one request at a time, and it waits there.  The next one has slots, so it goes by
        that one's books, and a silence ends it."""
        self.reports()
        self.slots = 0
        self.restart()
        self.assertTrue(self.engine.ctl.acquire(timeout=LONG))      # another request's, which does not give them back
        out = self.go(self.tokens, self.request([1] * 5))
        until(lambda: self.engine.waiting == 1, "that it waits")
        self.slots = 2
        new = self.restart()
        until(lambda: new.sent, "its command")
        self.silent_for(1000)
        self.assertEqual(str(out()), "the engine said nothing for 1000 s while it owed an answer; the server ended it")
        self.assertEqual((new.sent, new.kills), (["GEN 9 1,1,1,1,1"], 1))

    def test_who_comes_has_the_read_look_at_once(self):
        """giveway_wake.  The engine says nothing, and here no half a second of silence ever passes, after which a read looks by itself: it asks the engine for the way because
        somebody has come, after its command went out, or before it had the lines itself.  Alone on the solo path, or in a slot.  Without the setting it looks at the next
        line of its progress."""
        self.slots = 3                                  # (one is free for who comes: with reads_in_order no read gives way to somebody who would find none)
        self.restart()
        e = self.engine
        for alone, before, wake in itertools.product((False, True), repeat=3):
            with self.subTest(alone=alone, before=before, wake=wake), mock.patch.object(e, "giveway_wake", wake):
                run, sent, back, looked = e.run, self.procs[-1].sent, [], []
                run.lines.get = lambda timeout=None, get=run.lines.get: get()     # (a look only for a line, or a word from who comes)

                def script(c):
                    if c.startswith("BYIELD"):
                        return [f"YIELDED {c.split()[1]} 900 1", "DONE 0 900 5.0 0.0 cancel 0 0 0", *([] if alone else [f"BADM {c.split()[1]} 0"])]
                    if c.startswith("BGEN") and any(x.startswith("BYIELD") for x in sent):
                        return ["T 7", "DONE 1 3000 5.0 1.0 stop 0 0 900", f"BADM {c.split()[1]} 0"]      # back again: it ends
                    return []
                self.script = script
                if not alone:
                    self.taken(1)
                asks = StrataEngine._send

                def send(engine, text, *of):
                    if before and "GEN" in text and not back:       # it came while the lines were free, and this one got them
                        self.a_short_one_waits()
                        back.append(e.wait_lens[-1])
                    if text.startswith("BYIELD"):
                        looked.append(e.progress)                   # how far the read was when it asked
                    asks(engine, text, *of)
                with mock.patch.object(StrataEngine, "_send", send):
                    out = self.go(self.tokens, self.request([1] * 3000, 9))
                    until(lambda: any("GEN" in x for x in sent), "the read's command")
                    if not before:
                        self.a_short_one_comes()
                    if not wake:
                        self.procs[-1].out("PP 900 3000")
                    until(lambda: any(x.startswith("BYIELD") for x in sent), "that it asks for the way")
                    self.assertEqual(looked, [None if wake else (900, 3000)])
                    if before:
                        with e.slot_cv:                     # the short one is through
                            e.wait_lens.remove(back[0])
                            e.waiting -= 1
                            e.slot_cv.notify_all()
                    self.assertEqual(out(), [7])
                self.assertEqual((e.waiting, e.wait_lens, e.ctl.locked()), (0, [], False))
                self.restart()

    def a_short_one_comes(self):
        """... by the way that every request takes; it gives the lines back as soon as it has them."""
        e = self.engine
        self.go(lambda: (list(e._take_control(threading.Event(), [0] * 10, who="short")), e.ctl.release()))
        until(lambda: e.waiting, "that it waits")

    def test_a_request_that_fails_before_its_command_leaves_the_lines_free(self):
        """By a number too large for a float, a length without an end, or a trace that raises whenever it is asked for."""
        raises = mock.patch.object(server, "btrace", side_effect=RuntimeError("no trace"))
        for self.slots, max_new, sampling, trace, error in ((2, 9, {"temperature": 10 ** 400}, None, OverflowError),
                                                            (0, 9, {"temperature": 10 ** 400}, None, OverflowError),
                                                            (2, float("inf"), {}, None, OverflowError),
                                                            (0, float("inf"), {}, None, OverflowError), (2, 9, {}, raises, RuntimeError)):
            with self.subTest(slots=self.slots, max_new=max_new, sampling=sampling, trace=trace):
                p = self.restart()
                with trace or contextlib.nullcontext():
                    self.assertIs(type(self.go(next, self.engine.generate([1] * 5, max_new, sampling, threading.Event()))()), error)
                self.assertEqual((p.sent, self.engine.ctl.locked()), ([], False))

    def test_a_trace_that_cannot_be_written_is_no_requests_business(self):
        class Closed(io.StringIO):
            def write(self, text):
                raise BrokenPipeError
        self.script = lambda c: ["T 7"] if c.startswith("GEN") else ["DONE 1 5 5.0 1.0 cancel 0 0 0"] if c == "STOP" else []
        with mock.patch.object(server, "_BTRACE", True), contextlib.redirect_stderr(Closed()):
            a = self.request([1] * 5)
            self.assertEqual(self.take(a, 1), [7])
            self.assertIsNone(self.go(a.close)())
        self.assertEqual((self.procs[0].sent, self.engine.ctl.locked()), (["GEN 9 1,1,1,1,1", "STOP"], False))

    def test_whether_a_reply_is_over_is_not_read_from_figures_that_others_write(self):
        """`last` is every request's on an engine without slots: here it says that somebody else's reply was over."""
        def script(c):
            if c.startswith("GEN"):
                self.a_short_one_waits()
                return ["T 7"]
            return ["DONE 1 5 5.0 1.0 cancel 0 0 0"] if c == "STOP" else [*WHOLE, "BADM 0 0"] if c.startswith("BGEN") else []
        self.script = script
        with mock.patch.object(StrataEngine, "last", property(lambda e: {"finish": "stop"}, lambda e, v: None)):
            self.assertEqual(self.go(self.tokens, self.request([1] * 5))(), [7, 8])

    def test_a_serial_reply_ends_with_its_engine_too(self):
        """It waited for a slot, and went to an engine that takes one request at a time, which is replaced in the middle of the
        reply: the next request's lines are not for it, nor is that one's to be stopped when its consumer leaves."""
        for leaves in (False, True):
            with self.subTest(leaves=leaves):
                self.taken(0, 1)
                a = self.request([1] * 5)
                first = self.go(self.take, a, 1)
                until(lambda: self.engine.admitting == 1 and not self.engine.ctl.locked(), "that it waits")
                self.slots = 0
                old = self.restart()
                until(lambda: old.sent, "its command")
                old.out("T 7")
                self.assertEqual(first(), [7])
                new = self.restart()
                b = self.go(self.tokens, self.request([2, 2, 2]))
                until(lambda: new.sent, "the next one's command")
                if leaves:
                    self.go(a.close)()
                else:
                    self.assertIsInstance(self.go(next, a)(), EngineDied)
                new.out("T 9", "DONE 1 3 5.0 1.0 stop 0 0 0")
                self.assertEqual((b(), new.sent), ([9], ["GEN 9 2,2,2"]))
                self.slots = 2
                self.restart()

    def test_a_serial_request_has_one_engine_to_its_end(self):
        """That one is replaced just before the command goes out, or in a wait in which nothing comes: then the stall check, the
        time-out or the one after a STOP is about the old one.  The new one hears nothing, is not looked at and goes on."""
        clock, looked = [0.0], []

        def process(pid):
            looked.append(pid)
            return SimpleNamespace(cpu_times=lambda: SimpleNamespace(user=1.0, system=0.0),
                                   io_counters=lambda: SimpleNamespace(read_bytes=0, write_bytes=0))
        self.enterContext(mock.patch.object(server.psutil, "Process", process))
        self.enterContext(mock.patch.object(server, "time", SimpleNamespace(**{**vars(time), "monotonic": lambda: clock[0]})))
        self.slots, self.script = 0, lambda c: ["T 7"] if c.startswith("GEN") else []
        for said, waits, looks, kills in (("stopped unexpectedly", [], 0, 0), ("used no CPU or disk", [1, 100], 2, 1),
                                          ("during the request", [1000], 1, 1), ("after it was stopped", [1000], 0, 1)):
            with self.subTest(said):
                old, new, a = self.restart(), [], self.request([1] * 5)
                looked.clear()

                def nothing_comes(timeout):
                    clock[0] += waits.pop(0)
                    if not waits:
                        new.append(self.restart())
                    raise queue.Empty
                if waits:
                    self.assertEqual(self.take(a, 1), [7])
                    self.engine.run.lines.get = nothing_comes
                    error = self.go(a.close if "stopped" in said else lambda: next(a))()
                else:
                    with mock.patch.object(StrataEngine, "keep_key", lambda e, ids: new.append(self.restart()) or ""):
                        error = self.go(next, a)()
                self.assertIn(said, str(error))
                self.assertEqual((looked, old.kills), ([old.pid] * looks, kills))
                self.assertEqual((new[0].sent, new[0].kills, self.engine.alive()), ([], 0, True))

    def test_the_end_that_was_said_counts_with_another_engine_running(self):
        """A reply has its stop token, and before it leaves its engine is replaced.  Had that one said the slot's end, the request's figures are the slot's; if not, nobody waits."""
        end = min(self.engine.eos_ids)
        for said in (True, False):
            with self.subTest(said=said):
                run, new = self.engine.run, threading.Event()
                self.taken(1)
                self.script = lambda c: [*ADMITTED, "BT 0 9", f"BT 0 {end}", *["BDONE 0 3 stop 70.0 4 6 2"] * said] if c.startswith("BGEN") else []

                def reads():
                    a = self.request([1] * 5, 50)
                    got = list(itertools.islice((t for t in a if t is not None), 3))
                    new.wait(LONG)
                    began = time.monotonic()
                    a.close()
                    return got, [self.engine.last.get(k) for k in ("finish", "generated", "decode_ms", "drafts_accepted", "drafts_offered", "rounds")], time.monotonic() - began
                a = self.go(reads)
                until(lambda: run.slot_live[0] and run.slot_live[0].get("generated") == 3, "its stop token")
                self.restart()
                self.taken(0)                           # (somebody else's in the new engine)
                new.set()
                got, figures, took = a()
                self.assertEqual(got, [7, 9, end])
                self.assertEqual(figures == ["stop", 3, 70.0, 4, 6, 2], said, figures)
                self.assertLess(took, 1)
                self.untouched(self.procs[-1])
                self.restart()

    def test_a_slot_is_given_back_though_its_end_mark_is_read(self):
        """The engine is ended while a reply that has its stop token waits for its BDONE: that reads the one mark there is, as
        the process stays in its driver."""
        run, end = self.engine.run, min(self.engine.eos_ids)
        self.procs[0].unkillable = True
        self.reports()
        self.taken(1)
        self.script = lambda c: [*ADMITTED, "BT 0 9", f"BT 0 {end}"] if c.startswith("BGEN") else []
        a = self.request([1] * 5, 50)
        self.assertEqual(self.take(a, 3), [7, 9, end])
        out = self.go(a.close)
        self.silent_for(1000)
        out()
        self.assertEqual((run.why is None, run.slot_busy, run.slot_claims, run.slot_releasing), (False, [False, True], {1}, set()))


class RequestsInOrder(InOrder, Requests):
    pass


class Replies(Scripted):
    """What the service makes of it: one reply may take more than one request to the engine."""

    def reply(self, thinking, sampling, retry=False):
        svc = Service(self.engine, ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        svc.reasoning_close_retry = retry
        return svc.run([1] * 5, thinking, None, 400, sampling, threading.Event())

    def test_a_read_that_gave_way_and_did_not_finish_has_no_figures(self):
        """Its client leaves while it waits, or reads on, or the engine has no room for the rest: neither the Monitor nor /v1/status shows how much it read, or a rate, and
        the totals stay as they were. Nor for a request whose first pass was all right."""
        svc = Service(self.engine, ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        first, pages = Requests.WAY
        for name, legs, leaves in (("waits", (first, pages, pages), True), ("reads on", (first, ["PP 15000 20000", "DONE 0 15000 300.0 0.0 cancel 0 0 12000", "BADM 0 0"]), True),
                                   ("no room", (first, ["PP 18000 20000", "ERR prompt read (BGEN slot 0): no pages"]), False),
                                   ("no room, and nothing read before", (pages, ["PP 6000 20000", "ERR prompt read (BGEN slot 0): no pages"]), False)):
            with self.subTest(name=name):
                cancel, before = threading.Event(), dict(svc.totals)
                sent = Requests.gives_way(self, *legs, cancel=cancel if leaves else None)
                end = self.go(lambda: list(svc.run([1] * 20000, False, None, 50, {}, cancel)))()
                self.assertEqual((len(sent), isinstance(end, ValueError)), (len(legs), not leaves), end)
                row = svc.history[-1]
                self.assertEqual([row[k] for k in ("prompt_tokens", "reused", "prompt_ms")], [None] * 3, row)
                self.assertEqual((svc.metrics()["last_read"], svc.v1_status()["last_timings"]), (None, None))
                self.assertEqual([svc.totals[k] - before[k] for k in ("requests", "prompt_tokens", "reused", "prompt_ms")], [1, 0, 0, 0])
                svc.history.clear()
                self.engine.wait_lens[:], self.engine.waiting = [], 0
                self.restart()
        whole = dict(finish="length", prompt_tokens=20000, reused=4000, prompt_ms=1600.0)
        both = server.request_stats([whole, dict(finish="cancel", prompt_tokens=None, reused=None, prompt_ms=None)])
        self.assertEqual([both[k] for k in ("prompt_tokens", "reused", "prompt_ms")], [None] * 3)
        self.assertIsNone(server.request_timings(None, 0, both))

    def test_the_page_shows_the_request_that_is_read(self):
        """While a long prompt is read outside the slots another request comes, and waits. Length, progress and record on the page are the first one's until it is over, and the log says of the
        second one that it waits."""
        svc, e, p = Service(self.engine, ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja")), self.engine, self.procs[-1]

        def ask(n):
            svc.begin_request("/v1/chat/completions", {"model": "any"})
            return list(svc.run([1] * n, False, None, 50, {}, threading.Event()))

        def shown():
            live = svc.metrics()["live"]
            return [live[k] for k in ("state", "prompt_tokens", "prompt_read", "prompt_total")] + [[x["id"] for x in svc.api_requests].index(live["record"])]
        long = self.go(ask, 1_000)
        until(lambda: p.sent, "its read")
        p.out("PP 100 1000")
        until(lambda: e.progress, "its progress")
        self.assertEqual(shown(), ["reading", 1_000, 100, 1_000, 0])
        e.BEAT_S = 0.1
        other = self.go(ask, 900)                       # (too long for the first one to give way)
        until(lambda: e.waiting, "that it waits")
        at = len(self.said.getvalue())
        self.assertEqual(shown(), ["reading", 1_000, 100, 1_000, 0])
        until(lambda: "waiting for the engine: a prompt of 900 tokens" in self.said.getvalue(), "that the log says so")
        self.assertNotIn("reading the prompt", self.said.getvalue()[at:])
        self.script = lambda c: ["PP 300 900"] if c.startswith("GEN") else []
        p.out("T 7", "DONE 1 1000 5.0 1.0 stop 0 0 0")
        long()
        until(lambda: e.progress == (300, 900), "the second one's read")
        self.assertEqual(shown(), ["reading", 900, 300, 900, 1])
        p.out("T 7")
        until(lambda: svc.metrics()["live"]["state"] == "generating", "its first word")
        self.assertEqual(shown(), ["generating", 900, None, None, 1])
        p.out("DONE 1 900 5.0 1.0 stop 0 0 0")
        other()
        self.assertEqual(svc.metrics()["live"]["state"], "idle")
        # between two reads: that one is over, and the next has not been asked for yet
        e.progress, svc.live_reqs[0] = (900, 900), (dict(request_id="next", busy=True, first_token=None, prompt_tokens=50, record=svc.api_requests[1]["id"]), [])
        self.assertEqual(shown(), ["reading", 50, None, None, 1])

    def test_a_streamed_reply_ends_on_the_engines_err(self):
        """T, ERR and the end of its output, as the engine does when a window fails: the error is the stream's last word, and there is
        no [DONE] for a client to take half an answer for a whole one."""
        def script(c):
            if c.startswith("GEN"):
                self.procs[0].out(*(f"T {b}" for b in b"half an answer"), "ERR verify: layer 31 never rang")
                self.procs[0].end(1)
            return []
        self.script = script
        svc = Service(self.engine, ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        httpd = server.serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 200, "stream": True, "reasoning_effort": "none"}
        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=LONG) as r:
            events = [x[6:] for x in r.read().decode().splitlines() if x.startswith("data: ")]
        said = [json.loads(x) for x in events]          # ([DONE] would be none)
        self.assertEqual("".join(x["choices"][0]["delta"].get("content", "") for x in said[:-1]), "half an answer")
        self.assertEqual([x["choices"][0].get("finish_reason") for x in said[:-1] if x["choices"][0].get("finish_reason")], [])
        self.assertIn("layer 31 never rang", said[-1]["error"]["message"])

    def test_both_passes_of_a_thinking_budget_go_to_one_engine(self):
        """The first ends at the budget; while the wrap-up goes out, its engine is replaced."""
        self.script = lambda c: [f"T {b}" for b in b"so it goes on"] if c.startswith("GEN") else \
            ["DONE 13 5 5.0 1.0 cancel 0 0 0"] if c == "STOP" else []
        events = self.reply(True, {"reasoning_budget_tokens": 3})
        self.go(lambda: next(e for e in events if "thinking budget reached" in self.said.getvalue()))()
        new = self.restart()
        self.assertIsInstance(self.go(list, events)(), EngineDied)
        self.assertEqual(new.sent, [])

    def test_a_further_pass_looks_for_its_engine_first(self):
        """The engine is ended over the STOP between two passes, and nobody reads the journal: the error comes all the same, and
        no word of what the next pass would have begun with.  A thinking budget, a reply that ends inside its thinking, and a
        stop token in open code."""
        self.reports()
        for thinking, sampling, retry, said in ((True, {"reasoning_budget_tokens": 3}, False, b"so it goes on"),
                                                (True, {}, True, b"hm\x00"), (False, {}, False, b"see `\x00")):
            with self.subTest(said=said):
                run, p, free, got = self.engine.run, self.procs[-1], threading.Event(), []
                self.addCleanup(free.set)

                class Full(io.StringIO):
                    def write(self, text):
                        if run.why:                     # held from the engine's end on
                            free.wait()
                        return len(text)
                self.script = lambda c: [f"T {b or 257}" for b in said] if c.startswith("GEN") else []
                with contextlib.redirect_stdout(Full()):
                    out = self.go(lambda: got.extend(e.text for kind, e in self.reply(thinking, sampling, retry) if kind == "event"))
                    until(lambda: "STOP" in p.sent, "its STOP")
                    self.silent_for(1000)
                    self.assertIsInstance(out(), EngineDied)
                    self.assertFalse(free.is_set())
                    self.assertTrue(said.startswith("".join(got).encode()), got)
                    free.set()
                self.restart()

    def test_a_reply_that_has_its_end_is_whole(self):
        """Its stop string has come, and the engine is ended over the STOP that follows: the client has all of the text, and
        would get no other one for asking again.  Its lines and its slot are free."""
        self.reports()
        for in_a_slot in (False, True):
            with self.subTest(in_a_slot=in_a_slot):
                run, p, text = self.engine.run, self.procs[-1], b"all of it END and more"
                lines = [f"T {b}" for b in text]
                if in_a_slot:
                    self.taken(1)
                    lines = [lines[0], "DONE 1 5 5.0 1.0 length 0 0 0", "BADM 0 1", *(f"BT 0 {b}" for b in text[1:])]
                self.script = lambda c: lines if c.startswith(("GEN", "BGEN")) else []
                out = self.go(list, self.reply(False, {"stop": ["END"]}))
                until(lambda: {"STOP", "BSTOP 0"} & set(p.sent), "its STOP")
                self.silent_for(1000)
                until(run.over.is_set, "the engine's end")
                events = out()
                self.assertEqual("".join(e.text for kind, e in events if kind == "event" and e.kind == "content"), "all of it ")
                self.assertEqual((events[-1][0], events[-1][1]["finish"]), ("done", "stop"))
                until(lambda: not run.slot_busy[0], "its slot given back")
                self.assertEqual((0 in run.slot_claims, run.slot_releasing, run.slot_held[0], run.ctl.locked()), (False, set(), [], False))
                self.restart()


class Admission(Scripted):
    def test_a_badm_that_answers_nothing_ends_the_engine(self):
        """Where it comes in: no slot changes hands, and no request after it reads it.  With an admission to slot 0 under way,
        and at rest, where an engine without slots may as well send one."""
        bad = ("BADM", "BADM 0", "BADM 7 1", "BADM 1 1", "BADM 0 2", "BADM 0 1 1", "BADM x 1", "BADM -1 1", " BADM 0 1")
        for line, at_rest, self.slots in (*((x, False, 2) for x in bad), ("BADM 0 0", True, 2), (" BADM 0 0", True, 2), ("BADM 0 0", True, 0)):
            with self.subTest(line=line, at_rest=at_rest, slots=self.slots):
                self.restart()
                run, p = self.engine.run, self.procs[-1]
                queues = list(run.slot_q)
                if at_rest:
                    p.out(line)
                    until(run.over.is_set, "its end")
                else:
                    self.taken(1)
                    self.script = lambda c: ["T 7", line] if c.startswith("BGEN") else []
                    self.assertEqual(str(self.go(self.tokens, self.request([1] * 5))()),
                                     "the engine sent a BADM line that answers no admission; the server ended the engine")
                self.assertEqual((p.kills, self.engine.alive(), run.work.slots), (1, False, {}))
                self.assertTrue(all(q is was for q, was in zip(run.slot_q, queues)))
                self.assertNotIn("BADM", str(list(run.lines.queue)))
                self.script = lambda c: []


if __name__ == "__main__":
    unittest.main()
