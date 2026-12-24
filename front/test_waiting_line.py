"""Who is next at the engine: the line before its control lines, and those who wait for a slot, step by step.

First two times half a dozen requests played by this one thread: each `next` of one is one look of it, and between any two steps of whoever takes the lines the others may look.  Then real
requests with the engine of front/test_engine_run.py.  No outcome depends on a pause.

    python -m pytest -q front/test_waiting_line.py
"""
import itertools
import threading
import time
from unittest import mock

from front.server import StrataEngine
from front.test_engine_run import Scripted, until

IN = ["DONE 1 5 5.0 1.0 length 0 0 0", "BADM {} 1", "BDONE {} 1 stop 1.0 0 0 1"]


class Seen(threading.Condition):
    """The condition for all that is counted there.  `between` is called whenever somebody lets it go: what anybody else could see or do then."""
    between = staticmethod(lambda: None)

    def __exit__(self, *a):
        out = super().__exit__(*a)
        self.between()
        return out


class OneThread(Seen):
    def wait(self, timeout=None):
        pass


class Turn:
    """The control lines' lock for a thread that plays everybody: whoever does not get it has waited its half a second at once.  `then`: what comes about while the next one waits for it."""

    def __init__(self):
        self.held, self.then = False, lambda: None

    def acquire(self, timeout=None):
        if self.held:
            return False
        then, self.then = self.then, lambda: None
        then()
        self.held = True
        return True

    def release(self):
        assert self.held
        self.held = False

    def locked(self):
        return self.held


class Line(Scripted):
    def in_line(self, *who):
        """An engine whose control lines somebody has, and a line of requests, in this order -> each one's looks.  ("the read": one that gave way and lets somebody go first.)"""
        e = self.engine
        e.slot_cv, e.run.ctl, e.BEAT_S = OneThread(), Turn(), 0.0       # (it gives its reader a heartbeat at every look)
        e.wait_lens.clear()
        e.run.ctl.acquire()
        self.gone = {x: threading.Event() for x in who}
        line = {x: e._take_control(self.gone[x], [0] * 10, who=x, **{"after_epoch": e.ctl_epoch} if x == "the read" else {}) for x in who}
        for x in who:
            self.assertTrue(self.waits(line[x]))
        self.assertEqual([x[1] for x in e.wait_lens], list(who))
        self.addCleanup(lambda: [x.close() for x in line.values()])
        e.run.ctl.release()
        return line

    def waits(self, one):
        """One look of it -> whether it still waits.  Else self.got is what it came back with."""
        try:
            next(one)
            return True
        except StopIteration as end:
            self.got = end.value
            return False

    def place(self, who):
        return next(x for x in self.engine.wait_lens if x[1] == who)

    def test_nobody_slips_in_while_the_lines_change_hands(self):
        """The read lets the first one go before it, and is next then.  There is no moment, while that one takes the lines, in which the second one's turn has come."""
        with mock.patch.object(StrataEngine, "in_order", True):
            line, e = self.in_line("the read", "first", "second"), self.engine
            second, turns = self.place("second"), []
            e.slot_cv.between = lambda: turns.append(e._its_turn(second))
            self.assertFalse(self.waits(line["first"]))
            e.slot_cv.between = lambda: None
            self.assertGreater(len(turns), 2)
            self.assertNotIn(True, turns)
            e.run.ctl.release()
            self.assertTrue(self.waits(line["second"]))
            self.assertFalse(self.waits(line["the read"]))

    def test_whoever_has_got_the_lock_looks_again(self):
        """The second one was the next, but while it waited for the lock another one has had the lines: now it is the read's turn."""
        with mock.patch.object(StrataEngine, "in_order", True):
            line, e = self.in_line("the read", "second"), self.engine

            def another_one():
                e.ctl_epoch += 1
            e.run.ctl.then = another_one
            self.assertTrue(self.waits(line["second"]))
            self.assertEqual((e.run.ctl.held, e.ctl_epoch), (False, 1))
            self.assertFalse(self.waits(line["the read"]))
            self.assertIs(self.got, e.run)

    def test_one_whose_client_has_gone_by_then_takes_nothing(self):
        for in_order in (False, True):
            with self.subTest(in_order=in_order), mock.patch.object(StrataEngine, "in_order", in_order):
                line, e = self.in_line("first", "second"), self.engine
                epoch, e.run.ctl.then = e.ctl_epoch, self.gone["first"].set
                self.assertFalse(self.waits(line["first"]))
                self.assertEqual((self.got, e.run.ctl.held, e.ctl_epoch, [x[1] for x in e.wait_lens]), (None, False, epoch, ["second"]))
                self.assertFalse(self.waits(line["second"]))
                e.run.ctl.release()


class Slots(Scripted):
    """Both slots are taken."""

    def setUp(self):
        super().setUp()
        self.enterContext(mock.patch.object(StrataEngine, "batch_silence_s", 1e6))
        self.engine.slot_cv = Seen()
        self.script = lambda c: [x.format(c.split()[1]) for x in IN] if c.startswith("BGEN") else []
        self.taken(0, 1)

    def comes(self, n):
        """A request with a prompt of its own, which finds no slot."""
        e = self.engine
        at = len(e.slotless)
        out = self.go(self.tokens, self.request([n] * 5, 9))
        until(lambda: len(e.slotless) > at, "that it waits for one")
        return out

    def free(self, b):
        with self.engine.slot_cv:
            self.engine.slot_claims.discard(b)
            self.engine.slot_busy[b] = False
            self.engine.slot_cv.notify_all()

    def read(self):
        """Whose prompts the engine has had, in this order."""
        return [int(x.rpartition(",")[2]) for x in self.procs[0].sent if x.startswith("BGEN")]

    def test_the_first_that_came_has_the_first_slot(self):
        """Also when it is the last to wake up and the other one has looked for the slot several times by then."""
        e, wait = self.engine, threading.Condition.wait
        for late in ({"in_order": True}, {"TURNS_MAX": 0}):                  # (0: whoever waits has let enough others go first)
            with self.subTest(**late), mock.patch.multiple(StrataEngine, **late):
                del self.procs[0].sent[:]
                older = self.comes(1)
                its, awake, looks = next(iter(e.slotless.values())), threading.Event(), []
                younger = self.comes(2)

                sleeper, freed, its_turn = [None], threading.Event(), StrataEngine._its_turn

                def slowly(cv, timeout=None):
                    got = wait(cv, timeout)
                    if threading.current_thread() is sleeper[0] and freed.is_set():
                        cv.release()
                        awake.wait(20)
                        cv.acquire()
                    return got

                def look(self_, entry):
                    if entry is its:
                        sleeper[0] = threading.current_thread()
                    elif freed.is_set():
                        looks.append(entry[0][0])
                    return its_turn(self_, entry)
                with mock.patch.object(Seen, "wait", slowly), mock.patch.object(StrataEngine, "_its_turn", look):
                    until(lambda: sleeper[0], "that the older one looks")
                    freed.set()
                    self.free(0)
                    until(lambda: len(looks) > 2, "that the younger one looks")
                    self.assertEqual(self.read(), [])
                    awake.set()
                    self.assertEqual(older(), [])
                    self.assertEqual(younger(), [])
                self.assertEqual(self.read(), [1, 2])
                self.assertEqual((e.slotless, e.admitting, e.waiting), ({}, 0, 0))
                self.taken(0)

    def test_nor_does_one_take_it_that_has_the_lines_just_then(self):
        """The slot comes free after the younger one's last look at the line and before it looks for a slot."""
        e = self.engine
        for in_order, turns in itertools.product((True, False), (0, StrataEngine.TURNS_MAX)):
            with self.subTest(in_order=in_order, turns=turns), mock.patch.object(StrataEngine, "in_order", in_order):
                del self.procs[0].sent[:]
                e.slotless["older"] = [[1] * 5, "older", (), e.ctl_epoch - turns, time.monotonic() + 3600, None, -1]        # (it looks all the time)
                freed = []

                def between():
                    if not freed and e.taker is not None and e.taker[0] == [2] * 5 and e.run.ctl.locked():
                        freed.append(1)
                        self.free(0)
                e.slot_cv.between = between
                younger = self.go(self.tokens, self.request([2] * 5, 9))
                if in_order or turns:
                    until(lambda: freed and e.waiting == 1, "that it is in the line again, though there is a slot")
                    self.assertEqual(self.read(), [])
                    with e.slot_cv:
                        e.slotless.pop("older")
                        e.slot_cv.notify_all()
                self.assertEqual(younger(), [])
                self.assertEqual((self.read(), freed), ([2], [1]))
                e.slot_cv.between = lambda: None
                e.slotless.clear()
                self.taken(0)

    def test_whoever_leaves_holds_no_place(self):
        """Its client goes while it waits for a slot: the one behind it has the next."""
        e, cancel = self.engine, threading.Event()
        with mock.patch.object(StrataEngine, "in_order", True):
            first = self.go(self.tokens, self.request([1] * 5, 9, cancel))
            until(lambda: e.slotless, "that it waits for one")
            second = self.comes(2)
            cancel.set()
            self.assertEqual(first(), [])
            self.assertEqual(len(e.slotless) + e.waiting, 1)
            self.free(0)
            self.assertEqual((second(), self.read()), ([], [2]))
