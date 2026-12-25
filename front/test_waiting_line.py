"""reads_in_order: one line of all who wait, one function that says who of them has the next turn at the engine, and one that says where a read stands that gives way (front/server.py, next_up and give_place).

  Rules       both functions over every short line, against what they promise.
  Worlds      requests, slots and turns in a plain simulation that knows nothing but those two: nobody waits for ever, no slot is left free for nothing, whoever has a slot gets on, two long reads do not
              take turns.
  Line        the engine's own waiting, step by step by one thread: each `next` of a request is one look of it, and between any two steps of whoever takes the lines the others may look.
  Slots       real requests with the engine of front/test_engine_run.py.

No outcome depends on a pause.

    python -m pytest -q front/test_waiting_line.py
"""
import bisect
import itertools
import random
import threading
import time
import unittest
from unittest import mock

from front.server import StrataEngine, Waits, give_place, next_up
from front.test_engine_run import Scripted, until


def ticket(w):
    return w.cancel._ticket


class Rules(unittest.TestCase):
    def one(self, has_slot=False, stands_still=False, gone=False, ticket=0):
        w = Waits([[0], None, (), 0, not stands_still], threading.Event(), has_slot)
        w.cancel._ticket = ticket
        if gone:
            w.cancel.set()
        return w

    def test_the_first_who_can_go_on(self):
        """Of new ones, of reads that gave way, of such that stand still and whose clients have gone."""
        kinds, seen = list(itertools.product((False, True), repeat=3)), 0
        for n, free in itertools.product(range(4), (False, True)):
            for line in itertools.product(kinds, repeat=n):
                line = [self.one(*x) for x in line]
                able = [w for w in line if w[4] and not w.cancel.is_set() and (free or w.has_slot)]
                with self.subTest(line=[(w.has_slot, w[4], w.cancel.is_set()) for w in line], free=free):
                    self.assertIs(next_up(line, free, lambda w: w[4]), able[0] if able else None)
                    seen += 1
        self.assertEqual(seen, 2 * (1 + 8 + 8 ** 2 + 8 ** 3))

    def test_the_place_of_a_read_that_gives_way(self):
        """Behind those it gives way to, before the others, wherever it stood itself: and nobody else changes places, with one that is not there now either."""
        for n in range(5):
            for own, which in itertools.product(range(n + 1), itertools.product((False, True), repeat=n)):
                tickets = [10 * k + 5 for k in range(n + 1)]                        # (between any two of them somebody has one who is not there now)
                read = threading.Event()
                read._ticket = tickets.pop(own)
                line = [self.one(ticket=t) for t in tickets]
                shorter, others = ([w for w, x in zip(line, which) if x is y] for y in (True, False))
                mine = sorted([read._ticket, *tickets])
                give_place(line, read, shorter)
                with self.subTest(own=own, which=which):
                    self.assertEqual(line, shorter + others)
                    self.assertEqual([*map(ticket, shorter), read._ticket, *map(ticket, others)], mine)


class World:
    """One step: a piece of a prompt is read, and every slot in which a request writes gives a word.  plans: for each request when it comes, how many pieces its prompt has, how many words it writes,
    and `trouble`: "still": it does not look for three steps from the one after it came; "goes": its client leaves in the second step after it came."""

    def __init__(self, slots, plans):
        self.free, self.t, self.line, self.reads, self.tickets = slots, 0, [], None, itertools.count()
        self.all = []
        for comes, pieces, writes, trouble in plans:
            w = Waits([None, None, (), 0, 0], threading.Event(), False)
            w.comes, w.left, w.writes, w.trouble, w.done, w.name = comes, pieces, writes, trouble, None, len(self.all)
            w[1] = w
            self.all.append(w)
        self.untroubled = not any(p[3] for p in plans)
        self.writing, self.admitted, self.let_past, self.gave_way = [], [], set(), 0

    def looks(self, w):
        return not (w.trouble == "still" and w.comes < self.t <= w.comes + 3)

    def can(self, w):
        return self.looks(w) and not w.cancel.is_set() and (self.free > 0 or w.has_slot)

    def step(self, check):
        for w in self.all:
            if w.comes == self.t:
                w.cancel._ticket = next(self.tickets)
                check.assertTrue(all(ticket(x) < ticket(w) for x in self.line), "one who comes stands behind all who are there")
                self.line.append(w)
            if w.trouble == "goes" and self.t == w.comes + 2 and w.done is None:
                w.cancel.set()
                if w in self.line:
                    self.line.remove(w)
                    self.free += w.has_slot
                elif self.reads is w:
                    self.reads, self.free = None, self.free + 1
                else:
                    self.writing.remove(w)
                    self.free += 1
                w.done = self.t
        for w in list(self.writing):
            w.writes -= 1
            if w.writes <= 0:
                self.writing.remove(w)
                w.done, self.free = self.t, self.free + 1
        if self.reads is None:
            w = next_up(self.line, self.free > 0, self.looks)
            check.assertIs(w, next((x for x in self.line if self.can(x)), None), "whose turn it is")
            if w is not None:
                self.line.remove(w)
                if not w.has_slot:
                    self.free -= 1
                    self.admitted.append(w)
                self.reads = w
        if (w := self.reads) is not None:
            w.left -= 1
            if w.left == 0:
                self.reads = None
                self.writing.append(w)
                if w.writes == 0:
                    w.writes = 1
            elif shorter := [x for x in self.line if self.can(x) and x.left * 2 <= w.left and w not in x[2]]:
                self.let_past |= {(x.name, y.name) for x in shorter for y in self.line if y not in shorter and ticket(y) < ticket(x)}
                give_place(self.line, w.cancel, shorter)
                self.reads, w.has_slot, w[2] = None, True, tuple(shorter)
                self.gave_way += 1
                bisect.insort(self.line, w, key=ticket)
        if self.untroubled:
            begun = [w.left for w in [self.reads, *self.line] if w is not None and (w.has_slot or w is self.reads)]
            check.assertTrue(all(a * 2 <= b for a, b in zip(begun, begun[1:])), f"two reads take turns, with {begun} pieces to go")
        self.t += 1

    def runs(self, check, until=lambda w: w.done is not None):
        """Until all are through -> how many steps."""
        limit = max(w.comes for w in self.all) + sum(w.left + max(1, w.writes) + 1 + (3 if w.trouble == "still" else 0) for w in self.all) + 3
        while not all(map(until, self.all)):
            check.assertLess(self.t, limit, "somebody waits for ever: " + str([(w.name, w.left, w.has_slot) for w in self.line]))
            self.step(check)
        return self.t


class Worlds(unittest.TestCase):
    KINDS = list(itertools.product((0, 1, 3), (1, 3), (0, 4), (None, "still", "goes")))      # when it comes, pieces, words, trouble

    def run_all(self, worlds):
        gave_way = past = 0
        for slots, plans in worlds:
            world = World(slots, plans)
            try:
                world.runs(self)
            except AssertionError as e:
                raise AssertionError(f"{slots} slots, {plans}, step {world.t}: {e}") from None
            gave_way += world.gave_way > 0
            # without trouble whoever needs a slot has it in the order they came, but for the ones that a longer read under way let past
            if world.untroubled:
                order = [w.name for w in world.admitted]
                early = {(a, b) for k, a in enumerate(order) for b in order[k + 1:] if b < a}
                self.assertLessEqual(early, world.let_past, f"{slots} slots, {plans}")
                past += len(early)
        return gave_way, past

    def test_every_world_of_three(self):
        worlds = [(slots, plans) for slots in (1, 2) for plans in itertools.product(self.KINDS, repeat=3) if [p[0] for p in plans] == sorted(p[0] for p in plans)]
        self.assertGreater(len(worlds), 30_000)
        self.assertGreater(self.run_all(worlds)[0], 1_000)

    def test_bigger_ones(self):
        r = random.Random(24)
        kinds = list(itertools.product(range(12), (1, 2, 5, 12), (0, 1, 7, 20), (None, None, None, "still", "goes")))
        gave_way, past = self.run_all((r.choice((1, 2, 4)), sorted(r.choices(kinds, k=r.randrange(4, 9)), key=lambda p: p[0])) for _ in range(6_000))
        self.assertGreater(gave_way, 1_000)
        self.assertGreater(past, 100)

    def test_a_second_long_read_costs_the_first_one_nothing(self):
        """Nor the short turns beside it: until the first one is through all is as if the second one, as long as it or longer, were not there."""
        r = random.Random(25)
        for _ in range(3_000):
            shorts = [(r.randrange(1, 40), r.choice((1, 1, 2, 3)), r.randrange(1, 9), None) for _ in range(r.randrange(1, 12))]
            first, second = (0, r.randrange(8, 20), 3, None), (r.randrange(1, 6), r.randrange(20, 40), 3, None)
            ends = []
            for plans in ([first, *shorts], [first, *shorts, second]):
                world = World(len(plans), plans)
                world.runs(self)
                ends.append([w.done for w in world.all][:1 + len(shorts)])
            through = ends[0][0] - first[2]
            self.assertEqual(ends[0][0], ends[1][0], (first, second, shorts))
            self.assertEqual([a for a in ends[0] if a <= through], [b for b in ends[1] if b <= through], (first, second, shorts))

    def test_a_stream_of_short_ones_holds_nobody_up(self):
        """One comes at every step, as many as can be read at all, and so do reads half as long: the two long ones are through long before that ends, one after the other."""
        for pieces, slots, steps in ((1, 8, 1), (1, 2, 1), (6, 8, 6), (3, 3, 2)):
            world = World(slots, [(0, 12, 1, None), (1, 12, 1, None), *((t, pieces, 1, None) for t in range(2, 6_000, steps))])
            world.runs(self, until=lambda w: w.done is not None or w.name > 1)
            first, second = (w.done for w in world.all[:2])
            with self.subTest(pieces=pieces, slots=slots):
                self.assertLess(first, second)
                self.assertLess(second, 3_000)


class Seen(threading.Condition):
    """The condition for all that is counted there.  `between` is called whenever somebody lets it go: what anybody else could see or do then."""
    between = staticmethod(lambda: None)

    def __exit__(self, *a):
        out = super().__exit__(*a)
        self.between()
        return out


class OneThread(Seen):
    waits = 0

    def wait(self, timeout=None):
        self.waits += 1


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


class Lines:
    """The control lines' lock.  `before` and `after`: what comes about just before somebody gives it back, and before that one goes on."""

    def __init__(self, before=lambda: None, after=lambda: None):
        self.lock, self.before, self.after = threading.Lock(), before, after
        self.acquire, self.locked = self.lock.acquire, self.lock.locked

    def release(self):
        self.before()
        self.lock.release()
        self.after()


class Line(Scripted):
    def setUp(self):
        super().setUp()
        self.enterContext(mock.patch.object(StrataEngine, "in_order", True))

    def in_line(self, *who):
        """An engine whose control lines somebody has, and a line of requests, in this order -> each one's looks.  ("the read": one that gave way, and has a slot.)"""
        e = self.engine
        e.slot_cv, e.run.ctl, e.BEAT_S = OneThread(), Turn(), 0.0       # (it gives its reader a heartbeat at every look)
        e.run.ctl.acquire()
        self.gone = {x: threading.Event() for x in who}
        line = {x: e._take_control(self.gone[x], [0] * 10, who=x, **{"after_epoch": e.ctl_epoch} if x == "the read" else {}) for x in who}
        for x in who:
            self.assertTrue(self.waits(line[x]))
        self.assertEqual(self.names(), list(who))
        self.addCleanup(lambda: [x.close() for x in line.values()])
        e.run.ctl.release()
        return line

    def names(self):
        return [w[1] for w in self.engine.wait_lens]

    def waits(self, one):
        """One look of it -> whether it still waits.  Else self.got is what it came back with."""
        try:
            next(one)
            return True
        except StopIteration as end:
            self.got = end.value
            return False

    def test_nobody_slips_in_while_the_lines_change_hands(self):
        """The read is next once the first one has gone.  There is no moment, while that one takes the lines, in which the second one's turn has come."""
        line, e = self.in_line("first", "the read", "second"), self.engine
        turns = []
        e.slot_cv.between = lambda: turns.append(e._next_up()[1])
        self.assertFalse(self.waits(line["first"]))
        e.slot_cv.between = lambda: None
        self.assertEqual((turns[0], turns[-1], "second" in turns, len(turns) > 2), ("first", "the read", False, True))
        e.run.ctl.release()
        self.assertTrue(self.waits(line["second"]))
        self.assertFalse(self.waits(line["the read"]))

    def test_whoever_has_got_the_lock_looks_again(self):
        """The second one was the next, for the first one stood still. But while it waited for the lock that one has gone on: now it is the first one's turn."""
        clock = [1_000.0]
        with mock.patch("front.server.time.monotonic", lambda: clock[0]):
            line, e = self.in_line("first", "second"), self.engine
            for step in (0.7, 0.7, 0.7):
                self.assertTrue(self.waits(line["second"]))
                clock[0] += step

            def it_goes_on():
                e.wait_lens[0][4] = clock[0]
            e.run.ctl.then = it_goes_on
            self.assertTrue(self.waits(line["second"]))
            self.assertEqual((e.run.ctl.held, e.ctl_epoch, e.wait_lens[0][4]), (False, 0, clock[0]))
            self.assertFalse(self.waits(line["first"]))
            self.assertIs(self.got, e.run)

    def test_one_whose_client_has_gone_by_then_takes_nothing(self):
        line, e = self.in_line("first", "second"), self.engine
        e.run.ctl.then = self.gone["first"].set
        self.assertFalse(self.waits(line["first"]))
        self.assertEqual((self.got, e.run.ctl.held, e.ctl_epoch, self.names()), (None, False, 0, ["second"]))
        self.assertFalse(self.waits(line["second"]))

    def test_nobody_has_the_lines_for_nothing(self):
        """No slot is free: only a read that gave way has a turn, and whoever stands before it holds it up no longer than its own rule does."""
        line, e = self.in_line("first", "second", "the read"), self.engine
        self.taken(0, 1)
        self.assertTrue(self.waits(line["first"]) and self.waits(line["second"]))
        self.assertEqual((e.run.ctl.held, e.ctl_epoch, e.admitting), (False, 0, 2))
        self.assertFalse(self.waits(line["the read"]))
        e.run.ctl.release()
        self.assertTrue(self.waits(line["second"]) and self.waits(line["first"]))
        e.slot_busy[1] = False
        self.assertTrue(self.waits(line["second"]))
        self.assertFalse(self.waits(line["first"]))
        self.assertEqual((e.admitting, self.names()), (0, ["second"]))

    def test_a_read_gives_way_to_those_who_can_come(self):
        """Not to one that would find no slot, stands still, or whose client has gone though it has not noticed yet."""
        clock = [1_000.0]
        with mock.patch("front.server.time.monotonic", lambda: clock[0]):
            line, e, gives = self.in_line("first", "the read"), self.engine, []
            line["the read"].close()
            for change in (lambda: None, lambda: self.taken(0, 1), lambda: e.slot_busy.__setitem__(1, False), self.gone["first"].set, self.gone["first"].clear, lambda: clock.__setitem__(0, 1_002.5)):
                change()
                gives.append(e._shorter_waiting(100))
            self.assertEqual(gives, [True, False, True, False, True, False])
            has_one = e._take_control(self.gone["the read"], [0] * 10, after_epoch=0, who="the read")
            self.taken(1)
            e.run.ctl.acquire()
            self.assertTrue(self.waits(has_one))
            self.assertTrue(e._shorter_waiting(100))        # (it has its slot)
            has_one.close()

    def test_who_waits_for_a_slot_is_counted(self):
        """As long as it waits: also when it leaves, and nobody is there any more who would look."""
        line, e, left = self.in_line("first", "second", "the read"), self.engine, []
        self.assertEqual(e.admitting, 0)
        self.taken(0, 1)
        self.assertTrue(self.waits(line["second"]))
        self.assertEqual(e.admitting, 2)
        for x in ("the read", "second", "first"):
            line[x].close()
            left.append((e.admitting, e.waiting))
        self.assertEqual(left, [(2, 2), (1, 1), (0, 0)])

    def test_a_long_wait_for_a_slot_is_said(self):
        """Once, by whoever needs one. Not how long it waits for the lines, nor by a read that has its slot."""
        clock = [1_000.0]
        with mock.patch("front.server.time.monotonic", lambda: clock[0]), mock.patch("front.server.ENGINE_STALL_S", 5.0):
            line, e = self.in_line("first", "the read"), self.engine
            e.run.ctl.acquire()
            for slots, said in (((), 0), ((0, 1), 1)):
                self.taken(*slots)
                for _ in range(12):
                    clock[0] += 0.9
                    self.assertTrue(self.waits(line["first"]) and self.waits(line["the read"]))
                self.assertEqual(self.said.getvalue().count("has waited"), said)
            self.assertIn("has waited 5 s for a free slot (busy: [0, 1], in use: [0, 1], ending: [])", self.said.getvalue())

    def test_one_that_stands_still_keeps_its_place(self):
        """It is passed over once it has not looked for two seconds, and is next again when it goes on."""
        clock = [1_000.0]
        with mock.patch("front.server.time.monotonic", lambda: clock[0]):
            line, e = self.in_line("first", "second", "third"), self.engine
            for step, still in ((0.5, True), (0.9, True), (0.5, True), (0.2, False)):
                clock[0] += step                                # (the first one's last look is 0.5, 1.4, 1.9 and 2.1 s old)
                self.assertEqual(self.waits(line["second"]), still)
            e.run.ctl.release()
            self.assertTrue(self.waits(line["first"]))          # (it has stood still itself: the others look first)
            self.assertTrue(self.waits(line["third"]))
            self.assertFalse(self.waits(line["first"]))
            self.assertEqual(self.names(), ["third"])

    def test_when_the_whole_server_has_stood_still(self):
        """Everybody's last look is old then. Whoever is first to go on lets the others look before it decides, or it would pass them all."""
        clock = [1_000.0]
        with mock.patch("front.server.time.monotonic", lambda: clock[0]):
            line = self.in_line("first", "second")
            clock[0] += 10.0
            self.assertTrue(self.waits(line["second"]))
            self.assertFalse(self.engine.run.ctl.held)
            self.assertTrue(self.waits(line["first"]))
            self.assertTrue(self.waits(line["second"]))
            self.assertFalse(self.waits(line["first"]))

    def test_on_a_slow_server_they_still_get_on(self):
        """Every look of everybody comes late there. It lets the others look first once, and not for ever."""
        clock = [1_000.0]
        with mock.patch("front.server.time.monotonic", lambda: clock[0]):
            line, got = self.in_line("first", "second"), []
            for x in ("second", "first", "second", "first"):
                clock[0] += 0.8
                got.append(not self.waits(line[x]))
            self.assertEqual(got, [False, False, False, True])

    def test_nobody_goes_round_and_round_while_the_engine_is_started_again(self):
        """The old one's lines are free all that time, and the first in the line gets them at every look."""
        line, e = self.in_line("first", "second"), self.engine
        e.starting = True
        self.procs[-1].end(-9)
        until(lambda: not e.alive(), "that it is gone")
        e.slot_cv.waits = 0
        for n in range(1, 4):
            self.assertTrue(self.waits(line["first"]))
            self.assertEqual((e.slot_cv.waits, e.run.ctl.held, e.ctl_epoch), (n, False, 0))

    def test_the_place_is_the_requests_own(self):
        """It waits again: after a restart, or because the engine did not give it the slot. It stands where it stood, and gives back what it has only then."""
        line, e = self.in_line("first", "second"), self.engine
        self.assertFalse(self.waits(line["first"]))
        self.taken(0, 1)
        between = []
        e.slot_cv.between = lambda: between.append((e.run.ctl.held, self.names()))
        again = e._take_control(self.gone["first"], [0] * 10, who="first", gives=e.run)
        self.assertTrue(self.waits(again))
        self.assertEqual(between[0], (False, ["first", "second"]))
        e.slot_cv.between = lambda: None
        again.close()


class Slots(Scripted):
    """Real requests, with both slots taken."""
    IN = ["DONE 1 5 5.0 1.0 length 0 0 0", "BADM {} 1", "BDONE {} 1 stop 1.0 0 0 1"]

    def setUp(self):
        super().setUp()
        self.enterContext(mock.patch.object(StrataEngine, "in_order", True))
        self.enterContext(mock.patch.object(StrataEngine, "batch_silence_s", 1e6))
        self.slots = "2 solo=0"
        self.restart()
        self.script = lambda c: [x.format(c.split()[1]) for x in self.IN] if c.startswith("BGEN") else []
        self.taken(0, 1)

    def comes(self, n, length=5, cancel=None):
        """A request with a prompt of its own, which has to wait."""
        at = len(self.engine.wait_lens)
        out = self.go(self.tokens, self.request([n] * length, 9, cancel))
        until(lambda: len(self.engine.wait_lens) > at, "that it waits")
        return out

    def free(self, b):
        with self.engine.slot_cv:
            self.engine.slot_claims.discard(b)
            self.engine.slot_busy[b] = False
            self.engine.slot_cv.notify_all()

    def read(self):
        """Whose prompts the engine has had, in this order."""
        return [int(x.rpartition(",")[2]) for x in self.procs[-1].sent if x.startswith("BGEN")]

    def test_the_first_that_came_has_the_first_slot(self):
        """Also when it is the last to wake up, and the other one has looked for the slot several times by then."""
        e, wait, looks, asleep, awake, freed = self.engine, threading.Condition.wait, [], *(threading.Event() for _ in range(3))
        older, younger = self.comes(1), self.comes(2)

        def slowly(cv, timeout=None):
            mine = threading.current_thread() is older.thread
            if mine:
                asleep.set()
            got = wait(cv, timeout)
            if mine and freed.is_set():
                cv.release()
                awake.wait(20)
                cv.acquire()
            return got
        up = StrataEngine._next_up

        def look(engine):
            me = up(engine)
            if threading.current_thread() is younger.thread and freed.is_set() and me is not None:
                looks.append(me[0][0])
            return me
        with mock.patch.object(e.slot_cv, "wait", lambda timeout=None: slowly(e.slot_cv, timeout)), mock.patch.object(StrataEngine, "_next_up", look):
            until(asleep.is_set, "that the older one sleeps in here, and no longer in the wait from before")
            freed.set()
            self.free(0)
            until(lambda: len(looks) > 2 or self.read(), "that the other one looks")
            self.assertEqual((self.read(), set(looks)), ([], {1}))
            awake.set()
            self.assertEqual((older(), younger()), ([], []))
        self.assertEqual(self.read(), [1, 2])
        self.assertEqual((e.wait_lens, e.waiting), ([], 0))

    def test_a_read_that_has_a_slot_goes_on(self):
        """It gave way to a short one, and two more wait for a slot that nobody frees: they do not hold it up.  And it gives way to nobody who would find none."""
        e, p = self.engine, self.procs[-1]
        self.script = lambda c: []
        self.free(0)
        long = self.go(self.tokens, self.request([1] * 1_000, 9))
        until(lambda: self.read() == [1], "its read")
        waiting = [self.comes(2), self.comes(3)]
        p.out("PP 100 1000")
        time.sleep(0.7)                                     # (it looks for shorter ones every half a second)
        self.assertNotIn("BYIELD 0", p.sent)
        self.free(1)
        until(lambda: "BYIELD 0" in p.sent, "that it gives way: there is a slot now")
        self.script = lambda c: ["T 7", "DONE 1 5 5.0 1.0 length 0 0 0", "BADM 1 1"] if c.startswith("BGEN 1") else [x.format(0) for x in self.IN] if c.startswith("BGEN 0") else []
        p.out("YIELDED 0 100 1", "DONE 0 100 5.0 0.0 cancel 0 0 0", "BADM 0 0")
        self.assertEqual((long(), waiting[1]()), ([], []))  # (the short one still writes: the third one has the slot of the long one)
        self.assertEqual((self.read(), e.waiting), ([1, 2, 1, 3], 0))
        p.out("BDONE 1 1 stop 1.0 0 0 1")
        self.assertEqual(waiting[0](), [7])

    def test_a_read_that_gives_way_lines_up_behind_the_shorter_ones(self):
        """They go first, every one who is there. Not one that comes later, however late the read's own thread is: nobody gets what it lets go of before it stands in the line."""
        self.slots = "4 solo=0"
        p, e, late, take = self.restart(), self.engine, [], StrataEngine._take_control

        def younger():
            if not late:
                late.append(self.go(self.tokens, self.request([4] * 5, 9)))
                until(lambda: any(w[0][0] == 4 for w in list(e.wait_lens)) or 4 in self.read(), "that it comes")

        def control(engine, *a, **how):                 # it comes when the read has said whom it lets go first
            if how.get("after_epoch") is not None:
                younger()
            return take(engine, *a, **how)

        def let_go():                                   # and all of them have their turn before the read goes on, unless it stands in the line by now
            if len(self.read()) == 1 and not any(w[0][0] == 1 for w in list(e.wait_lens)):
                younger()
                until(lambda: 4 in self.read(), "that they go")
        e.ctl = e.run.ctl = Lines(after=let_go)
        self.script = lambda c: [x.format(c.split()[1]) for x in self.IN] if c.startswith("BGEN") and self.read() != [1] else []
        with mock.patch.object(StrataEngine, "_take_control", control):
            long = self.go(self.tokens, self.request([1] * 1_000, 9))
            until(lambda: self.read() == [1], "its read")
            waiting = [self.comes(2), self.comes(3)]
            p.out("PP 100 1000")
            until(lambda: p.sent[-1].startswith("BYIELD"), "that it gives way")
            b = p.sent[-1].split()[1]
            p.out(f"YIELDED {b} 100 1", "DONE 0 100 5.0 0.0 cancel 0 0 0", f"BADM {b} 0")
            self.assertEqual((long(), waiting[0](), waiting[1](), late[0]()), ([], [], [], []))
        self.assertEqual(self.read(), [1, 2, 3, 1, 4])

    def test_two_long_reads_do_not_take_turns(self):
        """A second one waits when a short one comes: that goes first, then the first long one to its end, and then the second. The same when the first one read outside the slots. When the client of the short
        one leaves before the read has given way there is nobody to let go first, and the second one does not get in for it."""
        take = StrataEngine._take_control
        for alone, leaves in itertools.product((False, True), repeat=2):
            with self.subTest(alone=alone, leaves=leaves):
                self.slots, let_in = f"4 solo={int(alone)}", []
                p, e, cancel = self.restart(), self.engine, threading.Event()

                def control(engine, *a, **how):
                    if how.get("after_epoch") is not None:
                        let_in.append(how["let_in"])
                    return take(engine, *a, **how)

                def read():
                    return [int(x.rpartition(",")[2]) for x in p.sent if x.startswith(("GEN", "BGEN"))]
                self.script = lambda c: [] if len(read()) == 1 else [x.format(c.split()[1]) for x in self.IN] if c.startswith("BGEN") else self.IN[:1] if c.startswith("GEN") else []
                with mock.patch.object(StrataEngine, "_take_control", control):
                    long = self.go(self.tokens, self.request([1] * 1_000, 9))
                    until(lambda: read() == [1], "its read")
                    second, short = self.comes(2, 800), self.comes(3, cancel=cancel)
                    whose = {w[0][0]: w[1] for w in e.wait_lens}
                    p.out("PP 100 1000")
                    until(lambda: p.sent[-1].startswith("BYIELD"), "that it gives way")
                    if leaves:
                        cancel.set()
                        short()
                    b = p.sent[-1].split()[1]
                    p.out(f"YIELDED {b} 100 1", "DONE 0 100 5.0 0.0 cancel 0 0 0", *([] if alone else [f"BADM {b} 0"]))
                    self.assertEqual((long(), second(), short()), ([], [], []))
                self.assertEqual((p.sent[0].split()[0], read()), ("GEN" if alone else "BGEN", [1, 1, 2] if leaves else [1, 3, 1, 2]))
                self.assertEqual(let_in, [set() if leaves else {whose[3]}])       # (nobody else is barred from having the way given)
                self.assertEqual((e.wait_lens, e.waiting), ([], 0))

    def test_the_line_outlives_the_engine(self):
        e = self.engine
        first, second = self.comes(1), self.comes(2)
        self.restart()
        self.assertEqual((first(), second(), self.read()), ([], [], [1, 2]))
        self.assertEqual((e.wait_lens, e.waiting, e.ctl.locked()), ([], 0, False))

    def test_a_slot_that_the_engine_refuses(self):
        """Its view and the front end's differ for a moment: the request is back in the line where it stood, not behind the one that came later."""
        first, second, there = self.comes(1), self.comes(2), []
        e = self.engine
        e.ctl = e.run.ctl = Lines(lambda: there.append([w[0][0] for w in e.wait_lens]))
        answers = iter([["ERR BGEN: no such free slot 0"]])
        self.script = lambda c: next(answers, [x.format(c.split()[1]) for x in self.IN]) if c.startswith("BGEN") else []
        with mock.patch.object(StrataEngine, "SLOT_PARK_S", 0.3):
            self.free(0)
            self.assertEqual((first(), second(), self.read()), ([], [], [1, 1, 2]))
        self.assertEqual(there, [[1, 2], [2], []])          # (who stands there when the lines are given back: it does, the first time)

    def test_a_slot_that_nobody_owns_is_given_back(self):
        """#1603: both are marked busy and nobody has them. Whoever waits for one sees to that as well."""
        first = self.comes(1)
        with mock.patch.object(StrataEngine, "ORPHAN_SLOT_S", 0.3):
            self.engine.slot_claims.clear()
            self.assertEqual((first(), self.read()), ([], [1]))

    def test_whoever_leaves_holds_no_place(self):
        cancel = threading.Event()
        first = self.comes(1, cancel=cancel)
        second = self.comes(2)
        cancel.set()
        self.free(0)
        self.assertEqual((first(), second(), self.read()), ([], [], [2]))


if __name__ == "__main__":
    unittest.main()
