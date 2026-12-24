"""A slot and the turn at the engine belong to a request until the engine has said that it is over: whoever comes next never has a line of the one before.

The engine here is one that is late: a request's client leaves, and the engine says for a long time nothing of its end while another slot goes on.  Then it says it after all, or lets the
request in.  Step by step, with the engine of front/test_engine_run.py.

    python -m pytest -q front/test_end_lines.py
"""
import threading
import time
from unittest import mock

import front.server as server
from front.server import EngineDied, StrataEngine
from front.test_engine_run import Scripted, until

READ, IN = ["PP 2 5"], ["DONE 1 5 5.0 1.0 length 0 0 0", "BADM 0 1"]


class EndLines(Scripted):
    def setUp(self):
        super().setUp()
        self.shift, clock = 0.0, time.monotonic
        # (what only the front end's own waits look at; a queue's time-out has a clock of its own)
        self.enterContext(mock.patch.object(server.time, "monotonic", lambda: clock() + self.shift))
        self.enterContext(mock.patch.object(StrataEngine, "batch_silence_s", 0))       # (the watch is not what is looked at here)
        self.taken(1)
        self.decoding(1)
        self.p = self.procs[0]
        self.answers = {}
        self.script = lambda c: self.answers.pop(c.split()[0], [])

    def later(self, seconds=1000.0):
        """All waits that have a limit are over it, and have looked."""
        self.shift += seconds
        self.p.out("BT 1 7")
        time.sleep(1.5)

    def one_leaves(self, *lines):
        """A request whose prompt is read in slot 0, and whose client has gone -> itself, closing."""
        self.answers["BGEN"] = [*READ, *lines]
        a = self.request([1] * 5, 50)
        self.assertIsNone(next(a))                          # its reader has the progress line
        return self.go(a.close)

    def next_one(self, *lines):
        """Another request -> what it gets.  `lines`: the engine's to its command."""
        self.answers["BGEN"] = list(lines)
        cancel = threading.Event()
        self.addCleanup(cancel.set)
        return self.go(self.tokens, self.request([2] * 5, 9, cancel))

    def sent(self, what):
        return [x for x in self.p.sent if x.startswith(what)]

    LATE = {"its end": ["DONE 0 2 5.0 0.0 cancel 0 0 0", "BADM 0 0"], "it is let in after all": ["T 97", *IN, "BT 0 98"]}
    OWN = ["T 8", *IN, "BT 0 9", "BDONE 0 2 stop 1.0 0 0 2"]

    def test_late_but_in_time(self):
        """The next request is not sent before the other one's end is there, and has its own words then."""
        for what, late in self.LATE.items():
            with self.subTest(what=what):
                left = self.one_leaves()
                b, sent = self.next_one(*self.OWN), len(self.sent("BGEN"))
                self.answers["BSTOP"] = ["BDONE 0 2 cancel 1.0 0 0 2"]
                time.sleep(1)
                self.assertEqual(len(self.sent("BGEN")), sent, "it was sent before the other one's end")
                self.p.out(*late)
                left()
                self.assertEqual((b(), self.p.kills), ([8, 9], 0))
                until(lambda: not self.engine.run.slot_busy[0], "the slot given back")
                self.answers.clear()
        self.assertNotIn("number=", "".join(self.sent("BGEN")))     # (this engine has not said that it takes one)

    def later_than_anybody_waits(self, *late):
        """What the engine says of the one that has gone comes right before what it says to the next one, to whom the slot would have been given: that one has none of it."""
        self.one_leaves()
        b = self.next_one(*late, *self.OWN)
        self.later()
        got = b()
        self.assertTrue(isinstance(got, EngineDied) or got == [8, 9], got)

    def test_an_end_later_than_anybody_waits(self):
        self.later_than_anybody_waits(*self.LATE["its end"])

    def test_an_admission_later_than_anybody_waits(self):
        self.later_than_anybody_waits(*self.LATE["it is let in after all"], "BDONE 0 2 cancel 1.0 0 0 2")

    def test_whoever_leaves_has_it_stopped(self):
        """Its client goes in the middle of a heartbeat, which its reader hears of by the failing write alone: the engine is told all the same, and does not read to the end for nobody."""
        left = self.one_leaves()
        until(lambda: self.sent("STOP"), "its stop")
        self.p.out("DONE 0 2 5.0 0.0 cancel 0 0 0", "BADM 0 0")
        left()
        until(lambda: not self.engine.run.slot_busy[0], "its slot given back")
        self.assertFalse(self.engine.run.ctl.locked())

    def test_a_slot_is_not_given_away_before_its_end(self):
        """It was told to stop in its slot, and the engine does not say that it has: nobody gets the slot until it says so.  When that takes too long, the engine is ended."""
        for in_time in (True, False):
            with self.subTest(in_time=in_time):
                self.answers["BGEN"] = ["T 7", *IN, "BT 0 9"]
                a, run = self.request([1] * 5, 50), self.engine.run
                self.assertEqual(self.take(a, 2), [7, 9])
                stops = len(self.sent("BSTOP 0"))
                self.go(a.close)()
                until(lambda: len(self.sent("BSTOP 0")) > stops, "its stop")
                self.later(StrataEngine.END_LINE_S - 10 if in_time else StrataEngine.END_LINE_S)
                time.sleep(5)                               # (it looks every five seconds)
                self.assertEqual((self.p.kills, run.slot_busy[0]), (0, True) if in_time else (1, False))
                if in_time:
                    self.p.out("BDONE 0 2 cancel 1.0 0 0 2")
                    until(lambda: not run.slot_busy[0], "its slot given back")
        self.assertIn("the engine did not say in 600 s that slot 0 is over, which it was told to stop; the server ended the engine", self.said.getvalue())

    def test_nor_by_a_flag(self):
        """Whatever the front end's own flags say of a slot in which the engine still writes: it is not picked, and not freed for want of an owner."""
        e, run = self.engine, self.engine.run
        self.decoding(0)                                    # for nobody, and its flag is down
        with e.slot_cv:
            self.assertIsNone(e.pick_slot([1]))
            run.slot_busy[0] = True
            for _ in range(3):
                self.assertEqual(e._reap_orphan_slots(), [])
                self.shift += 10
        self.p.out("BDONE 0 1 stop 1.0 0 0 1")
        with e.slot_cv:
            self.assertEqual(e._reap_orphan_slots(), [])    # (only after a while: whoever is its owner may be about to say so)
            self.shift += 10
            self.assertEqual((e._reap_orphan_slots(), e.pick_slot([1])), ([0], 0))


class Numbers(Scripted):
    """An engine that has a request's number at the end of every line about it (INFO numbers=1)."""

    def setUp(self):
        super().setUp()
        self.slots = "2 numbers=1"
        self.restart()

    def ask(self, *lines, after=()):
        """A request in slot 0 that gets `lines`, and then `after` -> what comes of it."""
        self.taken(1)
        p, self.script = self.procs[-1], lambda c: list(lines) if c.startswith("BGEN") else []
        a = self.go(self.tokens, self.request([1] * 5, 50))
        until(lambda: any(x.startswith("BGEN") for x in p.sent), "its command")
        p.out(*after)
        return a(), p

    def test_lines_that_are_its_own(self):
        got, p = self.ask("PP 2 5 #1", "T 7 #1", *(f"{x} #1" for x in IN), "BT 0 9 #1", "BDONE 0 2 stop 1.0 0 0 2 #1")
        self.assertEqual((got, p.kills), ([7, 9], 0))
        self.assertEqual([x for x in p.sent if x.startswith("BGEN")], ["BGEN 0 50 number=1 1,1,1,1,1"])

    def test_a_line_of_another_request_ends_the_engine(self):
        """It would be somebody else's word, or somebody else's end."""
        mine = ("T 7 #1", *(f"{x} #1" for x in IN))
        for lines in (("T 7 #9",), ("PP 2 5 #9",), ("DONE 0 2 5.0 0.0 cancel 0 0 0 #9",), ("T 7 #1", "DONE 1 5 5.0 1.0 length 0 0 0 #1", "BADM 0 1 #9"), (*mine, "BT 0 9 #9"),
                      (*mine, "BDONE 0 2 stop 1.0 0 0 2 #9")):
            with self.subTest(line=lines[-1]):
                got, p = self.ask(*lines[:-1], after=lines[-1:])
                self.assertIsInstance(got, EngineDied)
                self.assertRegex(str(got), "^the engine sent a [A-Z]+ line for request 9, which is over; the server ended the engine$")
                self.assertEqual(p.kills, 1)
                self.restart()
