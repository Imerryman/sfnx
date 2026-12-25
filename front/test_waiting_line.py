"""reads_in_order: one line of all who wait, and the functions that say who of them has the next turn at the engine and who may pass whom (front/server.py, from Place to steps_back).

  Rules       these functions over every short line, against what they promise.
  Worlds      requests, slots and turns in a plain simulation that knows nothing but those functions: nobody waits for ever, no slot is left free for nothing, whoever has a slot gets on, nobody passes
              somebody who came before it unless it may by what both have to read at that moment.  What a request has to read changes while it waits: a slot forgets a conversation when it is taken.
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

from front.server import EngineDied, Place, StrataEngine, Waits, give_place, let_past, next_up, steps_back
from front.test_engine_run import Scripted, until


def waits(came=0, at=None, left=1, has_slot=False, past=0, stands_still=False, gone=False):
    w = Waits([[0], None, (), 0, not stands_still], threading.Event(), has_slot)
    w.left, w.cancel._place = left, Place(came)
    w.place.at, w.place.past = came if at is None else at, past
    if gone:
        w.cancel.set()
    return w


def at(w):
    return w.place.at


def passes(w, o):
    """Whether one that came later may go before one that came earlier, by the words of docs/config.md."""
    half = 2 * w.left <= o.left
    return half if o.has_slot else half and o.place.past + w.left <= o.left


class Rules(unittest.TestCase):
    def test_the_first_who_can_go_on(self):
        """Of new ones, of reads that gave way, of such that stand still and whose clients have gone."""
        kinds, seen = list(itertools.product((False, True), repeat=3)), 0
        for n, free in itertools.product(range(4), (False, True)):
            for line in itertools.product(kinds, repeat=n):
                line = [waits(has_slot=a, stands_still=b, gone=c) for a, b, c in line]
                able = [w for w in line if w[4] and not w.cancel.is_set() and (free or w.has_slot)]
                with self.subTest(line=[(w.has_slot, w[4], w.cancel.is_set()) for w in line], free=free):
                    self.assertIs(next_up(line, free, lambda w: w[4]), able[0] if able else None)
                    seen += 1
        self.assertEqual(seen, 2 * (1 + 8 + 8 ** 2 + 8 ** 3))

    def lines(self, n):
        """Every line of n: they came in any order, have 1, 2, 5 or 11 to read, some have begun, and before some of the others later ones have read 1 or 6.  (6 before one that has begun: that does not count.)"""
        kinds = [(left, has_slot, past) for left in (1, 2, 5, 11) for has_slot, past in ((True, 6), (False, 0), (False, 1), (False, 6))]
        for came in itertools.permutations(range(n)):
            for line in itertools.product(kinds, repeat=n):
                yield [waits(came=c, at=k, left=left, has_slot=has_slot, past=past) for k, (c, (left, has_slot, past)) in enumerate(zip(came, line))]

    def test_whom_a_read_lets_go_first(self):
        """Whoever has at most half as much to read as it has left, and passes nobody whom it may not."""
        some = 0
        for n in range(4):
            for line in self.lines(n):
                for left in (3, 11, 30):
                    first = let_past(line, left)
                    for k, w in enumerate(line):
                        behind = [o for m, o in enumerate(line) if o.place.came < w.place.came and not (o in first and m < k)]       # (who came before it and would go after it)
                        self.assertEqual(w in first, 2 * w.left <= left and all(passes(w, o) for o in behind), ([(x.place.came, x.left, x.has_slot, x.place.past) for x in line], left, k))
                    some += 0 < len(first) < n
        self.assertGreater(some, 1_000)

    def test_not_one_that_gave_way_to_it(self):
        me, line = object(), [waits(came=0, left=4), waits(came=1)]
        line[0][2] = (me,)
        self.assertEqual(let_past(line, 10, me), [line[1]])
        self.assertEqual(let_past(line, 10, object()), line)

    def test_the_place_of_a_read_that_gives_way(self):
        """Behind those it lets go first, before the others, wherever it stood itself: and nobody else changes places, with one that is not there now either."""
        for n in range(5):
            for own, which in itertools.product(range(n + 1), itertools.product((False, True), repeat=n)):
                places = [10 * k + 5 for k in range(n + 1)]                         # (between any two of them somebody has one who is not there now)
                read = Place(places.pop(own))
                line = [waits(came=p) for p in places]
                first, others = ([w for w, x in zip(line, which) if x is y] for y in (True, False))
                mine = sorted([read.at, *places])
                give_place(line, read, first)
                with self.subTest(own=own, which=which):
                    self.assertEqual(line, first + others)
                    self.assertEqual([*map(at, first), read.at, *map(at, others)], mine)

    def test_one_that_may_not_pass_any_more_steps_back(self):
        """Behind the last of those whom it may not pass, and nobody else changes places. Whoever may pass them all has its turn."""
        back = 0
        for n in (1, 2, 3):
            for line in self.lines(n):
                me, before, places = line[0], list(line), [at(w) for w in line]
                passed = [w for w in line[1:] if w.place.came < me.place.came]
                stay = [w for w in passed if not passes(me, w)]
                self.assertEqual(steps_back(line, me, passed), bool(stay))
                k = before.index(stay[-1]) + 1 if stay else 1
                self.assertEqual((line, [at(w) for w in line]), (before[1:k] + [me] + before[k:], places))
                back += bool(stay)
        self.assertGreater(back, 1_000)


class Lane:
    """A slot: whose it is (None: free), which conversation it holds, and since when nobody has it."""

    def __init__(self, holds=None):
        self.whose, self.holds, self.since = None, holds, 0


class World:
    """One step: a piece of a prompt is read, and every slot in which a request writes gives a word.  There is no conversation cache: a slot holds what was last in it until somebody takes it.
    A plan: when it comes, how many pieces its prompt has, how many words it writes, `trouble` ("still": it does not look for three steps from the one after it came; "goes": its client leaves in the
    second step after it came), and whose next turn it is: as long as a free slot holds that conversation only one piece is to be read."""

    def __init__(self, lanes, plans=()):
        self.lanes = [Lane(x) for x in lanes]
        self.t, self.line, self.reads, self.numbers, self.all, self.writing, self.gave_way, self.went_back = 0, [], None, itertools.count(), [], [], 0, 0
        for plan in plans:
            self.plan(*plan)

    def plan(self, comes, pieces, writes, trouble=None, talk=None):
        w = Waits([None, None, (), 0, 0], threading.Event(), False)
        w.comes, w.pieces, w.writes, w.trouble, w.talk, w.name = comes, pieces, writes, trouble, talk, len(self.all)
        w.left, w.done, w.begun, w.lane = pieces, None, None, None
        w.told, w.before = False, 0         # before: how many pieces later ones have read while it waited, and could have gone itself when they had their turn
        w[1] = w
        self.all.append(w)
        return w

    def free(self):
        return any(x.whose is None for x in self.lanes)

    def looks(self, w):
        return not (w.trouble == "still" and w.comes < self.t <= w.comes + 3)

    def can(self, w):
        return self.looks(w) and not w.cancel.is_set() and (self.free() or w.has_slot)

    def to_read(self, w):
        """... as things are now"""
        return w.left if w.begun is not None else 1 if w.talk is not None and any(x.whose is None and x.holds == w.talk for x in self.lanes) else w.pieces

    def leaves(self, w, holds):
        w.lane.whose, w.lane.holds, w.lane.since = None, holds, self.t
        w.done = self.t

    def takes_lane(self, w):
        w.lane = min((x for x in self.lanes if x.whose is None), key=lambda x: (w.talk is None or x.holds != w.talk, x.holds is not None, x.since))
        w.left, w.begun, w.lane.whose, w.lane.holds = self.to_read(w), self.t, w, None

    def next_one(self, check):
        """Whoever has the next turn, as front/server.py's _wait_turn goes about it."""
        for _ in range(len(self.line) + 1):
            w, able = next_up(self.line, self.free(), self.looks), [x for x in self.line if self.can(x)]
            check.assertIs(w, able[0] if able else None, "whose turn it is")
            if w is None:
                return None
            passed = [x for x in self.line[self.line.index(w) + 1:] if x in able and x.place.came < w.place.came]
            for x in (w, *passed):
                x.left = self.to_read(x)
            if not steps_back(self.line, w, passed):
                w.passed = [x for x in able if x.place.came < w.place.came]
                for x in w.passed:                      # (by what both have to read now, whatever it was when it was let past)
                    check.assertLessEqual(2 * self.to_read(w), self.to_read(x), f"{w.name} passes {x.name}, which came before it")
                    check.assertTrue(x.has_slot or x.before + self.to_read(w) <= self.to_read(x), f"{x.name} has let {x.before} pieces go before it, and now {self.to_read(w)} more, and has {self.to_read(x)} itself")
                return w
            self.went_back += 1
        check.fail("they step back for ever")

    def step(self, check):
        for w in self.all:
            if w.comes == self.t:
                w.cancel._place = Place(next(self.numbers))
                check.assertTrue(all(at(x) < at(w) for x in self.line), "whoever comes stands behind all who are there")
                self.line.append(w)
            if w.trouble == "goes" and self.t == w.comes + 2 and w.done is None:
                w.cancel.set()
                if w in self.line:
                    self.line.remove(w)
                elif self.reads is w:
                    self.reads = None
                else:
                    self.writing.remove(w)
                if w.lane is not None:
                    self.leaves(w, None)
                w.done = self.t
        for w in list(self.writing):
            w.writes -= 1
            if w.writes <= 0:
                self.writing.remove(w)
                self.leaves(w, w.name if w.talk is None else w.talk)
        if self.reads is None and (w := self.next_one(check)) is not None:
            self.line.remove(w)
            if w.begun is None:
                self.takes_lane(w)
            self.reads, w.told = w, False
        if (w := self.reads) is not None:
            w.left -= 1
            for x in w.passed:
                x.before += 1
            for x in self.line:
                x.place.past += x.place.came < w.place.came
            # it is told to give way at the end of one piece, and does at the end of the next: it has read on by then, and others have come
            first = None if w.left == 0 else self.lets_past(w)
            if w.left == 0 or w.told:
                self.reads = None
            if w.left == 0:
                self.writing.append(w)
                w.writes = max(1, w.writes)
            elif w.told:
                give_place(self.line, w.place, first)
                w.has_slot, w[2] = True, tuple(first)
                self.gave_way += 1
                bisect.insort(self.line, w, key=at)
            else:
                w.told = bool(first)
        self.t += 1

    def lets_past(self, w):
        able = [x for x in self.line if self.can(x)]
        for x in able:
            x.left = self.to_read(x)
        return let_past(able, w.left, w)

    def runs(self, check):
        """Until all are through -> how many steps."""
        limit = max(w.comes for w in self.all) + sum(w.pieces + max(1, w.writes) + 1 + (3 if w.trouble == "still" else 0) for w in self.all) + 3
        while not all(w.done is not None for w in self.all):
            check.assertLess(self.t, limit, "somebody waits for ever: " + str([(w.name, w.left, w.has_slot) for w in self.line]))
            self.step(check)
        return self.t


class Worlds(unittest.TestCase):
    KINDS = list(itertools.product((0, 1, 3), (1, 4), (0, 4), (None, "still", "goes")))      # when it comes, pieces, words, trouble

    def run_all(self, worlds):
        gave_way = went_back = 0
        for lanes, plans in worlds:
            world = World(lanes, plans)
            try:
                world.runs(self)
            except AssertionError as e:
                raise AssertionError(f"slots with {lanes}, {plans}, step {world.t}: {e}") from None
            gave_way += world.gave_way > 0
            went_back += world.went_back > 0
        return gave_way, went_back

    def test_every_world_of_three(self):
        worlds = [([None] * slots, plans) for slots in (1, 2) for plans in itertools.product(self.KINDS, repeat=3) if [p[0] for p in plans] == sorted(p[0] for p in plans)]
        self.assertGreater(len(worlds), 30_000)
        self.assertGreater(self.run_all(worlds)[0], 1_000)

    def test_bigger_ones(self):
        """... with conversations that go on, in slots that hold one or another of them"""
        r = random.Random(24)
        kinds = list(itertools.product(range(12), (1, 2, 5, 12), (0, 1, 7, 20), (None, None, None, "still", "goes"), (None, "a", "b")))
        gave_way, went_back = self.run_all(([r.choice((None, "a", "b")) for _ in range(r.choice((1, 2, 4)))], sorted(r.choices(kinds, k=r.randrange(4, 9)), key=lambda p: p[0])) for _ in range(6_000))
        self.assertGreater(gave_way, 1_000)
        self.assertGreater(went_back, 20)

    def test_a_second_long_read_costs_the_first_one_nothing(self):
        """Nor the short turns beside it: until the first one is through all is as if the second one, much longer than all the short ones together, were not there."""
        r = random.Random(25)
        for _ in range(3_000):
            shorts = [(r.randrange(1, 40), r.choice((1, 1, 2, 3)), r.randrange(1, 9)) for _ in range(r.randrange(1, 12))]
            first, second = (0, r.randrange(8, 20), 3), (r.randrange(1, 6), r.randrange(40, 60), 3)
            ends = []
            for plans in ([first, *shorts], [first, *shorts, second]):
                world = World([None] * len(plans), plans)
                world.runs(self)
                ends.append([w.done for w in world.all][:1 + len(shorts)])
            through = ends[0][0] - first[2]
            self.assertEqual(ends[0][0], ends[1][0], (first, second, shorts))
            self.assertEqual([a for a in ends[0] if a <= through], [b for b in ends[1] if b <= through], (first, second, shorts))

    def test_a_stream_of_short_ones_holds_nobody_up(self):
        """One comes at every step, as many as can be read at all, and so do reads half as long: the two long ones are through long before that ends, one after the other."""
        for pieces, slots, steps in ((1, 8, 1), (1, 2, 1), (6, 8, 6), (3, 3, 2)):
            world = World([None] * slots, [(0, 12, 1), (1, 12, 1), *((t, pieces, 1) for t in range(2, 3_000, steps))])
            while any(w.done is None for w in world.all[:2]) and world.t < 3_000:
                world.step(self)
            first, second = (w.done for w in world.all[:2])
            with self.subTest(pieces=pieces, slots=slots):
                self.assertLess(first, second)
                self.assertLess(second, 1_500)

    def test_nor_does_a_stream_of_such_as_only_look_short(self):
        """Two slots and no conversation cache. A short one takes the free slot, and with it the conversation that another one goes on from: that one has all of its prompt to read now, and the slot of the
        first long read falls to it. By the time it is through there is the next short one, and the next that goes on from what the last short one left. The second long read has its turn all the same."""
        r = random.Random(26)
        for _ in range(300):
            world = World([None, "t"], [(0, 12, r.randrange(1, 9)), (1, 12, 1)])
            for _ in range(1_000):
                if world.all[1].begun is not None:
                    break
                talks = [w.talk for w in world.line]
                if world.t > 1:
                    if not any(w.pieces == 1 for w in world.line):
                        world.plan(world.t, 1, r.randrange(3, 30), None, f"p{world.t}")
                    for x in world.lanes:
                        if x.whose is None and x.holds is not None and x.holds not in talks:
                            world.plan(world.t, 12, 1, None, x.holds)
                world.step(self)
            self.assertIsNotNone(world.all[1].begun, "the second long read waits for ever")
            self.assertLessEqual(world.all[1].before, 12)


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

    def test_whom_one_passes_when_it_has_its_turn(self):
        """All who came before it, stand behind it and can go on by themselves."""
        clock = [1_000.0]
        with mock.patch("front.server.time.monotonic", lambda: clock[0]):
            line, e = self.in_line("first", "second", "third", "the read"), self.engine
            read = e.wait_lens.pop()
            give_place(e.wait_lens, read.place, [e.wait_lens[2]])
            e.wait_lens.insert(1, read)
            self.assertEqual(self.names(), ["third", "the read", "first", "second"])
            passed = lambda k: [w[1] for w in e._passed(e.wait_lens[k])]
            self.assertEqual((passed(0), passed(1), passed(2), passed(3)), (["first", "second"], ["first", "second"], [], []))      # (the third one came before the read)
            self.gone["first"].set()
            self.assertEqual(passed(1), ["second"])
            self.taken(0, 1)
            self.assertEqual(passed(1), [])
            self.assertFalse(self.waits(line["the read"]))      # (it goes on, though it may not pass the second one: that one finds no slot)

    def test_whoever_fails_with_the_lock_in_its_hand_gives_it_back(self):
        line, e = self.in_line("first", "second"), self.engine
        with mock.patch.object(e, "_passed", side_effect=RuntimeError("no such list")), self.assertRaisesRegex(RuntimeError, "no such list"):
            next(line["first"])
        self.assertEqual((e.run.ctl.held, e.ctl_epoch, self.names()), (False, 0, ["second"]))
        self.assertFalse(self.waits(line["second"]))

    def test_what_is_read_counts_once(self):
        """For whoever came before the one that reads, line by line of what the engine tells: how far it is by now, and at its end how much of that was held already. Until then what seemed to be held is
        taken for that, and none of it when the engine has not even come as far."""
        e = (self.in_line("first", "the read", "third"), self.engine)[1]
        first, read, third = (w.place for w in e.wait_lens)
        for seemed, lines, counted in ((0, [(100,), (250,), (300, 0)], [100, 250, 300]), (200, [(250,), (300, 200)], [50, 100]), (200, [(100,), (300, 0)], [100, 300]), (200, [(300, 100)], [200]),
                                       (0, [(250,), (300, 100)], [250, 200]), (0, [(0, 0)], [0])):
            with self.subTest(seemed=seemed, lines=lines):
                e.run._counts, before, got = [read, seemed, 0], first.past, []
                for x in lines:
                    e._count_read(e.run, *x)
                    got.append(first.past - before)
                self.assertEqual((got, read.past, third.past), (counted, 0, 0))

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

    def by_new_tokens(self, slots):
        """An engine without a conversation cache, on which what is left to read counts (giveway_new_tokens).  self.let_in: how many each read that gave way has let go first; self.held: what the slots held
        by then."""
        first, self.let_in, self.held, take = not hasattr(self, "let_in"), [], [], StrataEngine._take_control

        def control(engine, *a, **how):
            if how.get("after_epoch") is not None:
                self.let_in.append(len(how["let_in"]))
                self.held.append([len(x) for x in engine.run.slot_held])
            return take(engine, *a, **how)
        if first:
            self.enterContext(mock.patch.object(StrataEngine, "_take_control", control))
            self.enterContext(mock.patch.object(StrataEngine, "giveway_new", True))
        self.slots = f"{slots} solo=0"
        return self.restart()

    def gives_way(self, p, slot, at, of, come=lambda: []):
        """The read in `slot` is told to give way with the first PP line, at `at[0]` of its tokens, and does at `at[1]`.  `come`: who comes in between."""
        p.out(f"PP {at[0]} {of}")
        until(lambda: p.sent[-1] == f"BYIELD {slot}", "that it is told to give way")
        come()
        p.out(f"YIELDED {slot} {at[1]} 1", f"DONE 0 {at[1]} 5.0 0.0 cancel 0 0 0", f"BADM {slot} 0")

    def test_what_is_left_at_the_hand_over_counts(self):
        """It is told to with 10,240 tokens to go, for one of 5, and one that comes then has 4,600: under half of that. But it gives way with 8,192 to go, so that one waits. One of 4,096 goes first.
        And when nobody is short enough any more it goes on itself. With 900 to go it would not be asked any more, but once it has given way the short one goes first."""
        for lengths, at, order, first in (((5, 4_600), (1_760, 3_808), [1, 2, 1, 3], 1), ((5, 4_096), (1_760, 3_808), [1, 2, 3, 1], 2), ((5_120,), (1_760, 3_808), [1, 1, 2], 0),
                                          ((5,), (10_000, 11_100), [1, 2, 1], 1)):
            with self.subTest(lengths=lengths, at=at):
                p, out = self.by_new_tokens(4), []
                self.script = lambda c: [x.format(c.split()[1]) for x in self.IN] if c.startswith("BGEN") and self.read() != [1] else []
                long = self.go(self.tokens, self.request([1] * 12_000, 9))
                until(lambda: self.read() == [1], "its read")
                out.append(self.comes(2, lengths[0]))
                self.gives_way(p, 0, at, 12_000, lambda: out.extend(self.comes(3, n) for n in lengths[1:]))
                self.assertEqual((long(), *(x() for x in out)), ([],) * (1 + len(out)))
                self.assertEqual((self.read(), self.let_in), (order, [first]))

    def test_one_that_only_looked_short_does_not_go_first(self):
        """Two slots. While a long read (1) is under way another one (2) waits, and a short one (3) and the next turn of a conversation that the free slot holds (its last token is 8) go before both. The short
        one takes that slot, and the slot keeps nothing of the conversation: its next turn has all of its 5,010 tokens to read. So when the first read is through the second long one, with 8,000, goes first:
        whether the short one still writes then, or is through as well, and the first read has not given way to the other one for that. What the short one read is on the second one's account, and nothing else."""
        for through in (False, True):
            with self.subTest(through=through):
                p, e = self.by_new_tokens(2), self.engine
                all_in = lambda c: [x.format(c.split()[1]) for x in self.IN] if c.startswith("BGEN") else []
                self.script = all_in
                self.assertEqual(self.go(self.tokens, self.request([7] * 5_000, 9))(), [])
                self.assertEqual([len(x) for x in e.run.slot_held], [4_999, 0])
                self.script = lambda c: []
                long = self.go(self.tokens, self.request([1] * 8_000, 9))
                until(lambda: self.read() == [7, 1], "its read")
                out = [self.comes(2, 8_000), self.comes(3)]
                out.append(self.go(self.tokens, self.request([7] * 5_000 + [8] * 10, 9)))
                until(lambda: len(e.wait_lens) == 3, "that they wait")
                second = e.wait_lens[0]
                self.script = lambda c: ["DONE 1 5 5.0 1.0 length 0 0 0", "BADM 0 1"] if c.startswith("BGEN 0") and self.read()[-1] == 3 else [] if through else all_in(c)
                self.gives_way(p, 1, (1_000, 2_000), 8_000)
                if through:
                    until(lambda: self.read() == [7, 1, 3, 1], "that the read goes on")
                    p.out("BDONE 0 1 stop 1.0 0 0 1", "PP 3000 8000")
                    self.assertEqual(out[1](), [])
                    time.sleep(0.7)                         # (it looks for shorter ones every half a second)
                    self.script = all_in
                    p.out("DONE 1 8000 5.0 1.0 length 0 0 2000", "BADM 1 1", "BDONE 1 1 stop 1.0 0 0 1")
                self.assertEqual((long(), out[0](), out[2]()), ([], [], []))
                self.assertEqual((self.read(), p.sent.count("BYIELD 1"), self.let_in), ([7, 1, 3, 1, 2, 8], 1, [2]))
                self.assertEqual((second[0][0], second.place.past), (2, 5))
                if not through:
                    p.out("BDONE 0 1 stop 1.0 0 0 1")
                    self.assertEqual(out[1](), [])

    def test_later_ones_read_no_more_before_it_than_it_has_to_read(self):
        """Two long reads, and short ones that keep coming. Before the second long one, which has 700 tokens to read, go one of 300, one of 5 to which that one gives way, and another one with 300 new ones.
        Then not a third one of 300: the first read goes on, and gives way to nobody any more."""
        p, e = self.by_new_tokens(4), self.engine
        self.enterContext(mock.patch.object(StrataEngine, "YIELDS_MAX", 100))
        self.enterContext(mock.patch.object(StrataEngine, "GIVEWAY_LEAST", 100))
        self.script = lambda c: []
        long = self.go(self.tokens, self.request([1] * 9_000, 9))
        until(lambda: self.read() == [1], "its read")
        out, past, at = [self.comes(2, 700), self.comes(3, 300)], [], 7_700       # (1,300 of the first one are left: the second one has more than half of that)
        second = e.wait_lens[0].place
        self.gives_way(p, 0, (at, at), 9_000)
        until(lambda: self.read() == [1, 3], "the first short one")
        out.append(self.comes(4))
        ends = {4: ("DONE 1 5 5.0 1.0 length 0 0 0", *self.IN[1:]), 3: ("DONE 1 300 5.0 1.0 length 0 0 100", *self.IN[1:]), 5: ("DONE 1 500 5.0 1.0 length 0 0 200", *self.IN[1:])}
        self.script = lambda c: (past.append((self.read()[-1], second.past)), [x.format(c.split()[1]) for x in ends.get(self.read()[-1], ())])[1] if c.startswith("BGEN") else []
        self.gives_way(p, 1, (100, 100), 300)
        self.assertEqual((out[2](), out[1]()), ([], []))
        until(lambda: self.read() == [1, 3, 4, 3, 1], "that the first one goes on")
        out.append(self.comes(5, 300))
        self.gives_way(p, 0, (at, at), 9_000)
        self.assertEqual(out[3](), [])
        until(lambda: self.read() == [1, 3, 4, 3, 1, 5, 1], "that the first one goes on")
        self.assertEqual((past, second.past), ([(4, 100), (3, 105), (1, 305), (5, 305), (1, 605)], 605))
        out.append(self.comes(6, 300))
        p.out(f"PP {at} 9000")
        time.sleep(0.7)                                     # (it looks for shorter ones every half a second)
        self.assertEqual(p.sent.count("BYIELD 0"), 2)
        self.script = lambda c: [x.format(c.split()[1]) for x in self.IN] if c.startswith("BGEN") else []
        p.out("DONE 1 9000 5.0 1.0 length 0 0 0", "BADM 0 1", "BDONE 0 1 stop 1.0 0 0 1")
        self.assertEqual((long(), out[0](), out[4]()), ([], [], []))
        self.assertEqual(self.read(), [1, 3, 4, 3, 1, 5, 1, 2, 6])

    def test_what_is_read_counts_however_the_turn_ends(self):
        """One of 300 tokens goes before a long read that came before it, and has told of 100 of them. Then its client leaves, or whoever takes its answer has had enough: the engine stops it at 200. Or the
        engine ends. All that it told of has counted for the one that waited."""
        for how, counted in (("its client leaves", 200), ("nobody takes its answer", 200), ("the engine ends", 100)):
            with self.subTest(how=how):
                p, e = self.by_new_tokens(4), self.engine
                self.script = lambda c: []
                long = self.go(self.tokens, self.request([1] * 9_000, 9))
                until(lambda: self.read() == [1], "its read")
                second, cancel, enough, n = self.comes(2, 8_000), threading.Event(), threading.Event(), len(e.wait_lens)
                place, g = e.wait_lens[0].place, self.request([3] * 300, 9, cancel)
                third = self.go(lambda: (next((x for x in g if enough.is_set()), None), g.close()))
                until(lambda: len(e.wait_lens) > n, "that it waits")
                self.script = lambda c: ["DONE 0 200 5.0 0.0 cancel 0 0 0", "BADM 1 0"] if c == "STOP" else [x.format(c.split()[1]) for x in self.IN] if c.startswith("BGEN") and self.read()[-1] != 3 else []
                self.gives_way(p, 0, (1_000, 2_000), 9_000)
                until(lambda: self.read() == [1, 3], "the short one's read")
                p.out("PP 100 300")
                until(lambda: place.past == 100, "that it counts at once")
                if how == "the engine ends":
                    self.restart()
                    self.assertIsInstance(long(), EngineDied)
                    self.assertIsInstance(third(), EngineDied)
                else:
                    (cancel if how == "its client leaves" else enough).set()
                    p.out("PP 150 300")
                    self.assertEqual((third()[1], long()), (None, []))
                self.assertEqual((second(), place.past), ([], counted))

    def test_a_read_outside_the_slots_counts_as_well(self):
        """Nobody waits when it begins. But one that came before it may be back in the line by the time it reads: with a second prompt, say, the one that ends its thinking."""
        self.slots = "2 solo=1"
        p, e, old = self.restart(), self.engine, threading.Event()
        old._place = Place(next(e.tickets))
        self.script = lambda c: []
        long = self.go(self.tokens, self.request([1] * 9_000, 9))
        until(lambda: p.sent, "its read")
        self.assertTrue(p.sent[0].startswith("GEN "))
        back = self.go(lambda: (list(e._take_control(old, [0] * 9_000, who="old")), e.ctl.release()))
        until(lambda: e.waiting, "that the old one waits")
        p.out("PP 4000 9000")
        until(lambda: old._place.past == 4_000, "that it counts")
        p.out("DONE 1 9000 5.0 1.0 length 0 0 0")
        self.assertEqual((long(), back(), old._place.past), ([], ([], None), 9_000))

    def test_a_read_that_finds_no_room_keeps_what_it_has_read(self):
        """It has read 4,000 of its 12,000 tokens and gives way. When it is back it waits for pages, and gives way again without having read anything: 8,000 are left all the same, so one of 5,000 does not go
        first. But a slot that held somebody else's conversation when the read had its first turn there is not taken for the read's own."""
        p, e = self.by_new_tokens(2), self.engine
        self.script = all_in = lambda c: [x.format(c.split()[1]) for x in self.IN] if c.startswith("BGEN") else []
        for x in (7, 8):
            self.assertEqual(self.go(self.tokens, self.request([x] * 50, 9))(), [])
        self.assertEqual([len(x) for x in e.run.slot_held], [49, 49])
        self.script = lambda c: [] if self.read()[-1] == 1 else all_in(c)
        self.enterContext(mock.patch.object(StrataEngine, "YIELDS_MAX", 9))
        long, out, back = self.go(self.tokens, self.request([1] * 12_000, 9)), [], [7, 8, 1]
        until(lambda: self.read() == back, "its read")
        nothing = ["YIELDED 0 0 1", "DONE 0 0 0.0 0.0 cancel 0 0 0", "BADM 0 0"]
        for n, says, lengths in ((2, nothing, (5,)), (3, ["YIELDED 0 4000 1", "DONE 0 4000 5.0 0.0 cancel 0 0 0", "BADM 0 0"], (5,)), (4, nothing, (5, 5_000))):
            told = p.sent.count("BYIELD 0")
            out.extend(self.comes(n + k, length) for k, length in enumerate(lengths))
            until(lambda: p.sent.count("BYIELD 0") > told, "that it is told to give way")
            if n == 4:
                self.script = all_in
            p.out(*says)
            self.assertEqual(out[n - 2](), [])
            back += [n, 1]
            until(lambda: self.read()[:len(back)] == back, "that it goes on")
        self.assertEqual((long(), out[3]()), ([], []))
        self.assertEqual((self.read(), self.let_in, [x[0] for x in self.held]), ([7, 8, 1, 2, 1, 3, 1, 4, 1, 5], [1, 1, 1], [0, 4_000, 4_000]))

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
