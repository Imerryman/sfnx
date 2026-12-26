"""A slot and the turn at the engine belong to a request until the engine has said that it is over: whoever comes next never has a line of the one before.

The engine here is one that is late: a request's client leaves, and the engine says for a long time nothing of its end while another slot goes on.  Then it says it after all, or lets the
request in.  Step by step, with the engine of front/test_engine_run.py and every clock set by hand.

    python -m pytest -q front/test_end_lines.py
"""
import re
import threading
import time
from unittest import mock

import front.server as server
from front.server import EngineDied, StrataEngine
from front.test_engine_run import Scripted, until

READ, IN = ["PP 2 5"], ["DONE 1 5 5.0 1.0 length 0 0 0", "BADM 0 1"]


class EndLines(Scripted):
    LATE = {"its end": ["DONE 0 2 5.0 0.0 cancel 0 0 0", "BADM 0 0"], "it is let in after all": ["T 97", *IN, "BT 0 98"]}
    OWN = ["T 8", *IN, "BT 0 9", "BDONE 0 2 stop 1.0 0 0 2"]
    LIMIT = 600.0

    def setUp(self):
        super().setUp()
        self.shift, clock = 0.0, time.monotonic
        # (whatever has a limit of its own in the front end; a queue's time-out goes by another clock)
        self.enterContext(mock.patch.object(server.time, "monotonic", lambda: clock() + self.shift))
        self.enterContext(mock.patch.object(StrataEngine, "batch_silence_s", 1e6))      # (the engine's silence is not what is looked at here)
        self.taken(1)
        self.decoding(1)
        self.p, self.answers = self.procs[0], {}
        self.script = lambda c: self.answers.pop(c.split()[0], [])

    def passes(self, seconds):
        """By every clock, and the engine writes on in slot 1."""
        self.shift += seconds
        self.silent_for(seconds)
        self.p.out("BT 1 7")

    def looks(self):
        """The watch and everybody who waits have looked twice (they do so every second)."""
        time.sleep(2.2)

    def sent(self, what):
        return [x for x in self.p.sent if x.startswith(what)]

    def one_leaves(self, *lines):
        """A request whose prompt is read in slot 0, and whose client has gone -> itself, closing."""
        self.answers["BGEN"] = [*READ, *lines]
        a = self.request([1] * 5, 50)
        self.assertIsNone(next(a))                          # its reader has the progress line
        closing = self.go(a.close)
        until(lambda: self.engine.run.lines.empty() and (self.engine.run.work.command or {}).get("stop", 0) is not None, "that it waits for its end, with its stop in the books")
        return closing

    def next_one(self, *lines):
        """Another request -> what it gets.  `lines`: the engine's to its command."""
        self.answers["BGEN"] = list(lines)
        return self.go(self.tokens, self.request([2] * 5, 9))

    def test_late_but_in_time(self):
        """The next request is not sent before the other one's end is there, and has its own words then."""
        for what, late in self.LATE.items():
            with self.subTest(what=what):
                left = self.one_leaves()
                b, sent = self.next_one(*self.OWN), len(self.sent("BGEN"))
                self.answers["BSTOP"] = ["BDONE 0 2 cancel 1.0 0 0 2"]
                if late[-1].startswith("BT "):
                    *late, word = late
                    self.answers["BSTOP"].insert(0, word)    # its last word comes before its end, whichever thread sends BSTOP
                self.passes(self.LIMIT - 10)
                self.looks()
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
        b, sent = self.next_one(*late, *self.OWN), len(self.sent("BGEN"))
        self.passes(self.LIMIT)
        until(lambda: self.p.kills or len(self.sent("BGEN")) > sent, "the engine's end, or the next one's command")
        got = b()
        self.assertTrue(isinstance(got, EngineDied) or got == [8, 9], got)

    def test_an_end_later_than_anybody_waits(self):
        self.later_than_anybody_waits(*self.LATE["its end"])

    def test_an_admission_later_than_anybody_waits(self):
        self.later_than_anybody_waits(*self.LATE["it is let in after all"], "BDONE 0 2 cancel 1.0 0 0 2")

    def test_a_reader_that_reads_on(self):
        """A reply that is not streamed is read to its end, also when its client has gone: in its read, in its slot, or let into that after its stop, the time counts from the stop."""
        for lines, stop, late, what in ((READ, "STOP", [], "the prompt it reads"), (READ, "STOP", ["T 7", *IN], "slot 0"), (["T 7", *IN, "BT 0 9"], "BSTOP 0", [], "slot 0")):
            with self.subTest(stop=stop, late=late), mock.patch.object(server.queue.Queue, "get", self.short(server.queue.Queue.get)):
                cancel = threading.Event()
                self.answers["BGEN"] = list(lines)
                a, stops = self.go(self.tokens, self.request([1] * 5, 50, cancel)), len(self.sent(stop))
                until(lambda: self.engine.run.work.command and self.engine.run.work.command["read"] if stop == "STOP" else 0 in self.engine.run.work.slots, "its lines")
                cancel.set()
                until(lambda: len(self.sent(stop)) > stops, "its stop")
                self.passes(self.LIMIT - 10)
                self.looks()
                self.assertEqual(self.p.kills, 0)
                self.p.out(*late)
                until(lambda: self.engine.run.lines.empty(), "that it has them")
                self.engine._send("BSTOP 0" if late else stop)      # (told again, which puts nothing off)
                self.passes(10)
                until(lambda: self.p.kills, "the engine's end")
                self.assertIsInstance(a(), EngineDied)
                self.assertEqual(self.engine.run.why, f"the engine did not say in 600 s that {what} is over, which it was told to stop; the server ended it")
                self.restart()
                self.taken(1)
                self.decoding(1)
                self.p = self.procs[-1]

    @staticmethod
    def short(get):
        return lambda q, block=True, timeout=None: get(q, block, timeout and min(timeout, 0.2))

    def test_an_end_at_the_last_moment(self):
        """It is in the books, though nobody has read it yet: the engine is not ended for it.  And what is in the books cannot change while it is ended."""
        run = self.engine.run
        a = self.request([1] * 5, 50)
        self.answers["BGEN"] = list(READ)
        self.assertIsNone(next(a))
        self.engine._send("STOP", run)
        self.passes(self.LIMIT - 1)
        self.p.out(*self.LATE["its end"])
        self.passes(self.LIMIT)
        self.looks()
        self.assertEqual((self.p.kills, run.why), (0, None))
        self.go(a.close)()
        self.assertFalse(run.ctl.locked())
        held, end = [], run.end
        run.end = lambda why: (held.append(run.work.lock._is_owned()), end(why))
        self.one_leaves()
        self.passes(self.LIMIT)
        until(lambda: self.p.kills, "the engine's end")
        self.assertEqual(held, [True])

    def test_whoever_leaves_has_it_stopped(self):
        """Its client goes in the middle of a heartbeat, which its reader hears of by the failing write alone: the engine is told all the same, and does not read to the end for nobody."""
        left = self.one_leaves()
        until(lambda: self.sent("STOP"), "its stop")
        self.p.out(*self.LATE["its end"])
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
                self.passes(self.LIMIT - 10 if in_time else self.LIMIT)
                if in_time:
                    self.looks()
                    self.assertEqual((self.p.kills, run.slot_busy[0]), (0, True))
                    self.p.out("BDONE 0 2 cancel 1.0 0 0 2")
                until(lambda: not run.slot_busy[0], "its slot given back")
                self.assertEqual(self.p.kills, 0 if in_time else 1)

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
        self.enterContext(mock.patch.object(StrataEngine, "batch_silence_s", 1e6))
        self.restart()

    SAYS = {"GEN": ["RESUME 1", "PP 2 5", "T 7", "DONE 1 5 5.0 1.0 stop 0 0 0"], "BGEN": ["RESUME 1", "PP 2 5", "T 7", *IN, "BT 0 9", "BDONE 0 2 stop 1.0 0 0 2"]}

    def test_as_the_engine_does_it(self):
        """tools/sfnx.cpp says numbers=1 with slots and without, and a line has a number where its command had one.  Whoever has one lane alone sends none.  With slots everybody does: a request
        that runs alone there, one in a slot, and each of them with images."""
        def script(c):
            n, what = re.search(" number=([0-9]+) ", c), c.split()[0]
            lines = [] if what not in ("GEN", "GENI", "BGEN", "BGENI") else self.SAYS[what.rstrip("I")] if c.rpartition(" ")[2] else ["ERR nothing to read"]
            return [x + (f" #{n[1]}" if n else "") for x in lines]
        self.script = script
        for slots, busy, image, command in ((0, False, None, "GEN 50 "), (0, False, "/x", "GENI 50 /x "), (2, False, None, "GEN 50 "), (2, False, "/x", "GENI 50 /x "),
                                            (2, True, None, "BGEN 0 50 "), (2, True, "/x", "BGENI 0 50 /x ")):
            with self.subTest(slots=slots, busy=busy, image=image):
                self.slots = f"{slots} numbers=1"
                p = self.restart()
                if busy:
                    self.taken(1)
                for _ in range(2):
                    self.assertEqual(self.go(self.tokens, self.engine.generate([1] * 5, 50, {}, threading.Event(), image))(), [7, 9] if busy else [7])
                    self.assertRegex(p.sent[-1], f"^{command}" + ("number=[0-9]+ " if slots else "") + "1,1,1,1,1$")
                no = self.go(self.tokens, self.engine.generate([], 50, {}, threading.Event(), image))()     # what is wrong with it is its own error
                self.assertEqual((type(no), str(no)), (ValueError, "nothing to read"))
                self.assertEqual((p.kills, self.engine.alive(), self.engine.run.ctl.locked()), (0, True, False))

    def ask(self, *lines, after=()):
        """A request in slot 0 that gets `lines`, and then `after` -> what comes of it, and its number.  "#": that number, "#!": another one."""
        self.taken(1)
        p = self.procs[-1]

        def number(x, n):
            return x.replace("#!", f"#{n + 1000}").replace("# ", f"#{n} ") if "#!" in x else re.sub("#$", f"#{n}", x)
        said = []

        def script(c):
            if not c.startswith("BGEN"):
                return []
            said.append(int(re.search(" number=([0-9]+) ", c)[1]))
            return [number(x, said[0]) for x in lines]
        self.script = script
        a = self.go(self.tokens, self.request([1] * 5, 50))
        until(lambda: said, "its command")
        p.out(*(number(x, said[0]) for x in after))
        return a, p, said[0]

    MINE = ("T 7 #", *(f"{x} #" for x in IN))

    def test_lines_that_are_its_own(self):
        a, p, n = self.ask("PP 2 5 #", *self.MINE, "BT 0 9 #", "BDONE 0 2 stop 1.0 0 0 2 #")
        self.assertEqual((a(), p.kills), ([7, 9], 0))
        self.assertEqual([x for x in p.sent if x.startswith("BGEN")], [f"BGEN 0 50 number={n} 1,1,1,1,1"])
        self.restart()                                      # (another engine does not begin anew with the numbers)
        b, _, m = self.ask(*self.MINE, "BDONE 0 2 stop 1.0 0 0 2 #")
        self.assertEqual((b(), m > n), ([7], True))

    def test_a_line_of_another_request_or_of_nobody_ends_the_engine(self):
        """It would be somebody else's word, somebody else's end or somebody else's error."""
        for lines in (("T 7",), ("PP 2 5",), ("DONE 0 2 5.0 0.0 cancel 0 0 0",), ("T 7 #", "DONE 1 5 5.0 1.0 length 0 0 0 #", "BADM 0 1"), (*self.MINE, "BT 0 9"),
                      (*self.MINE, "BDONE 0 2 stop 1.0 0 0 2"), ("ERR prompt read (BGEN slot 0): no pages",)):
            for last in (" #!", "") if not lines[-1].startswith("ERR") else (" #!",):
                with self.subTest(line=lines[-1] + last):
                    a, p, _ = self.ask(*lines[:-1], after=[lines[-1] + last])
                    self.assertIsInstance(a(), EngineDied)
                    self.assertRegex(str(a()), "^the engine sent an? [A-Z]+ line (for request [0-9]+, which is over|that does not say for which request); the server ended the engine$")
                    self.assertEqual(p.kills, 1)
                    self.restart()

    def test_whose_error_it_is(self):
        """A request's own is its answer, and the engine goes on.  One without a number is why the engine ends: no request takes it for its own."""
        a, p, _ = self.ask("ERR prompt read (BGEN slot 0): no pages #")
        self.assertIsInstance(a(), ValueError)
        self.assertEqual((str(a()), p.kills, self.engine.alive(), self.engine.run.work.command), ("prompt read (BGEN slot 0): no pages", 0, True, None))
        until(lambda: not self.engine.run.slot_busy[0], "its slot given back")
        a, p, _ = self.ask("PP 2 5 #", "ERR verify: layer 31 never rang")
        time.sleep(0.2)
        self.assertIsNotNone(self.engine.run.work.command)  # (its prompt is read as far as the books know)
        p.end(1)
        self.assertIsInstance(a(), EngineDied)
        self.assertNotIn("layer 31", str(a()))
        until(lambda: self.engine.last_err == "verify: layer 31 never rang", "why it ended")


class InARow(Scripted):
    """FNX_READS_IN_ROW, line by line as tools/sfnx.cpp says them, each with its request's number.  A request has its answer, DONE 0 and BADM 1, when the first stage is through with its prompt; the next one's read
    begins behind that, and its own first word comes later still.  In service there is a limit besides for who has no word ("stream_silence_s": 30), and who comes first is served first (reads_in_order)."""

    def setUp(self):
        super().setUp()
        self.enterContext(mock.patch.object(StrataEngine, "batch_silence_s", 1e6))
        self.enterContext(mock.patch.object(StrataEngine, "in_order", True))
        self.enterContext(mock.patch.object(server.queue.Queue, "get", EndLines.short(server.queue.Queue.get)))

    def up(self, line=" line=1"):
        """An engine whose slot 1 writes, and nothing else is asked of it."""
        self.slots, self.script, self.number = "3 numbers=1 waits=1" + line, self.answers, {}
        self.p = self.restart()
        self.engine.limit_of_one(30.0)                      # (as the server does with what its config says)
        self.taken(1)
        self.number[1] = self.engine._send("BGEN 1 9 1,2,3")
        self.p.out(f"BADM 1 1 #{self.number[1]}")
        self.engine.run.lines.get_nowait()
        return self.p

    def answers(self, c):
        """The first stage reads a prompt of nine tokens at once and leaves the last three to its first window; one that begins with 2 takes it longer.  A stream that is told to stop has had no word."""
        what, slot = c.split()[0], int((c.split() + ["0"])[1])
        if what == "BSTOP":
            return [f"BDONE {slot} 0 cancel 1.0 0 0 0 4.5{self.unread} #{self.number[slot]}"]
        if what != "BGEN" or c.endswith(" 1,2,3"):
            return []
        n = self.number[slot] = int(re.search(" number=([0-9]+) ", c)[1])
        return [f"{x} #{n}" for x in ("PP 0 9", *(() if c.endswith("2") else self.over(slot)))]

    unread = " 3"

    @staticmethod
    def over(slot):
        return "PP 6 9", "DONE 0 9 5.0 0.0 length 0 0 0", f"BADM {slot} 1"

    def out(self, *lines):
        """`BT 0 7`: with its request's number behind it, which is the slot's."""
        self.p.out(*(f"{x} #{self.number[int(x.split()[1])]}" for x in lines))

    def goes_on(self, seconds):
        """The engine writes on in slot 1 all the while, and the watch has had its look at who hears nothing."""
        for _ in range(int(seconds)):
            self.silent_for(1)
            self.out("BT 1 7")
        time.sleep(2.2)

    def two(self):
        """One that has its answer and no word, and one whose prompt is read meanwhile."""
        a = self.go(self.tokens, self.request([1] * 9, 50))
        until(lambda: 0 in self.engine.run.work.slots, "the first one's answer")
        b = self.go(self.tokens, self.request([2] * 9, 50))
        until(lambda: 2 in self.number, "the next one's command, though the first one has had no word")
        return a, b

    def test_the_next_one_is_read_before_the_first_one_has_a_word(self):
        """A hundred seconds without a word for either of them are no reason to stop one: with reads in a row 30 seconds count as 300.  Then both have all of theirs."""
        p = self.up()
        self.assertEqual((self.engine.stream_silence_s, self.engine.run.work.in_line), (300.0, True))
        a, b = self.two()
        self.goes_on(100)
        self.assertEqual([x for x in p.sent if "STOP" in x], [])
        self.out("BT 0 7")
        p.out(*(f"{x} #{self.number[2]}" for x in self.over(2)))
        self.out("BT 0 8", "BDONE 0 2 stop 1.0 0 0 2 4.5", "BT 2 9", "BDONE 2 1 length 1.0 0 0 1 4.5")
        self.assertEqual((a(), b(), p.kills), ([7, 8], [9], 0))
        self.assertEqual((self.engine.run.slot_held[0], self.engine.run.slot_held[2]), ([1] * 9 + [7], [2] * 9))
        self.assertEqual((self.engine.run.work.look().owed, self.engine.run.work.look().to_read), ("slot 1: 101 tokens written", 0))

    def test_an_engine_that_does_not_say_so(self):
        """The same without line=1, which is why it says so: who has its answer counts as one that writes, and is stopped after thirty seconds."""
        p = self.up("")
        a = self.go(self.tokens, self.request([1] * 9, 50))
        until(lambda: 0 in self.engine.run.work.slots, "its answer")
        self.goes_on(32)
        until(lambda: "BSTOP 0" in p.sent, "that it is stopped")
        self.assertIn("said nothing of slot 0", str(a()))
        self.assertEqual(p.kills, 0)

    def test_what_is_left_of_one_that_is_stopped_before_its_first_word(self):
        """Three tokens of its prompt were left to a window that it never had: its slot does not hold them.  Its client is gone, or its reader reads on to the end."""
        for unread, held in ((" 3", 6), (" 1", 8), ("", 8)):
            for gone in (True, False):
                with self.subTest(unread=unread, gone=gone):
                    self.unread = unread
                    p, cancel = self.up(), threading.Event()
                    a, run = self.request([1] * 9, 50, cancel), self.engine.run

                    def reads():
                        while 0 not in run.work.slots or run.ctl.locked():
                            next(a)
                        next(a)                             # (its reader waits for a word by now)
                    self.assertIsNone(self.go(reads)())
                    if gone:
                        self.go(a.close)()
                    else:
                        cancel.set()
                        self.assertEqual(self.go(self.tokens, a)(), [])
                    until(lambda: not run.slot_busy[0], "its slot given back")
                    self.assertEqual((p.sent[-1], p.kills, run.slot_held[0]), ("BSTOP 0", 0, [1] * held))
