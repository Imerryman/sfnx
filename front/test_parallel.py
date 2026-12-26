"""#465: "parallel": N - several requests decode together in the engine's batch slots (--batch N).

A fake engine (a Python script speaking the engine's GEN / BGEN / BT / BDONE / BADM / BSTOP lines) runs behind the
real StrataEngine and Service, so the server's side is tested without a GPU: requests up to N run at once, more
wait for a slot, /metrics shows the slots, each request's history row is its own, and a conversation's next turn
goes back to the slot that holds it."""
import json
import random
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from front.frontend import ChatTemplate
from front.server import (PARALLEL_MAX, ByteTokenizer, ConvCacheLog, Place, Service, StrataEngine, Waits, engine_args, ids_text,
                          parallel_args, serve)

# The fake engine: one token every STEP seconds per active slot (a "window" serves every active slot at once);
# GEN (solo) streams T lines; BGEN reads the prompt (one T line, DONE), answers BADM and continues in the slot. With --joined the
# admission brings no token: the first one comes with the slot's others (FNX_DS41_DRAFT_FIRST). With --early the answer comes as the
# read begins and its first token when it is through, two of them on their way at most (FNX_DS41_READ_LINE). With --joined --in-row it has the answer when the first
# of two stages is through with its prompt, and its first token some time later (FNX_READS_IN_ROW). With --numbers every line about
# a request ends with the number it was sent with (INFO numbers=1), as tools/sfnx.cpp has it: a slot's lines by the slot, the others by the request being looked at.
# Every reply is the bytes of "ok, done." then <|im_end|> (ByteTokenizer: 257).
FAKE_BATCH = r'''import queue, re, sys, threading, time
args = sys.argv[1:]
numbers, looked_at, in_slot = "--numbers" in args, 0, {}
if numbers:
    plain = print
    def print(text, file=None, flush=False):
        kind = text.split(" ", 1)[0]
        n = 0 if file else in_slot.get(int(text.split()[1]), 0) if kind in ("BT", "BDONE") else looked_at if kind in ("PP", "T", "DONE", "BADM", "YIELDED", "RESUME", "ERR") else 0
        plain(text + (f" #{n}" if n else ""), file=file, flush=flush)
slots = int(args[args.index("--batch") + 1]) if "--batch" in args else 0
fit = int(args[args.index("--fit") + 1]) if "--fit" in args else slots
fail = "--fail-window" in args          # #997: the first window over two slots fails
joined = "--joined" in args
early = "--early" in args
in_row = "--in-row" in args     # with --joined: FNX_READS_IN_ROW
coming = []          # --early: [when it is through, slot, tokens, max_new], the oldest first

STEP = 0.02
CH = 32
lines, stop = queue.Queue(), threading.Event()
def reader():
    for l in sys.stdin:
        l = l.strip()
        if l == "STOP":
            stop.set()
        else:
            lines.put(l)
    lines.put(None)
threading.Thread(target=reader, daemon=True).start()
print("INFO engine=0.1.39" + (f" batch_slots={fit}" if fit >= 2 else "") +
      (" slot_cache=1" if "--slotcache" in args else "") + (" solo=0" if "--nosolo" in args else "") + (" waits=1" if "--waits" in args else "") + (" line=1" if "--early" in args or "--in-row" in args else "") +
      (" conversation_cache_mib=1024" if "--convcache" in args else "") + (" numbers=1" if numbers else ""), flush=True)
print("READY 4096 stop", flush=True)
LONG = list(b"LONGREPLY")
def continued(ids):        # (the whole reply, how much of it the prompt already ends with: a request continued)
    ids = [int(x) for x in ids]
    long_one = any(ids[i:i + len(LONG)] == LONG for i in range(len(ids)))
    tag = bytes(x & 255 for x in ids).find(b"TAG=")             # a reply of its own: "<c>00 <c>01 ... <c>39 "
    if tag >= 0:
        c = chr(ids[tag + 4])
        R = list("".join(f"{c}{i:02d} " for i in range(40)).encode()) + [257]
    elif bytes(x & 255 for x in ids).find(b"BRIEFLY") >= 0:     # (its thinking ends by itself, with the template's own mark)
        R = list(b"hm, hm</think>ok, done.") + [257]
    else:
        R = list(b"ok, " + b"la " * 15 + b"done." if long_one else b"ok, done.") + [257]
    return R, max(k for k in range(len(R)) if k == 0 or ids[-k:] == R[:k])
def reply(ids):            # the rest of the reply after what the prompt already ends with
    R, k = continued(ids)
    return R[k:]
number = 0           # the engine's of the last request line
active = {}          # slot -> [tokens left, max_new, produced]
stopped = set()      # BSTOPped slots: they end "cancel"
late = "--late" in args   # it takes its time to say that a request is over which was stopped: up to a second and a half, while the others go on
import random
waits = {}           # slot -> windows until it says so
hung = set()         # slots of requests with HANG in them, and deaf to a BSTOP for one with --deaf
deaf = "--deaf" in args
fired = set()
def window():        # one batch window: every active slot one token
    global looked_at
    if len(active) >= 2 and all(produced > 2 for _, _, produced in active.values()):
        hush("window")
    if fail and len(active) >= 2:     # as the engine: the reason on stdout, then exit code 1
        looked_at = 0                 # (its own error and nobody's: no number)
        print("ERR verify batch: layer 34 never rang (graph finished)", flush=True)
        sys.exit(1)
    for b in sorted(active):
        left, max_new, produced = active[b]
        if late and b in stopped and waits.setdefault(b, random.randrange(75)) > 0:
            waits[b] -= 1
            continue
        waits.pop(b, None)
        if b in hung and produced >= 3 and (b not in stopped or deaf):       # it gets nothing more, and the others go on
            continue
        t = left.pop(0) if left else 257
        produced += 1
        print(f"BT {b} {t}", flush=True)
        if t == 257 or produced >= max_new:
            fin = 'stop' if t == 257 else 'cancel' if b in stopped else 'length'
            stopped.discard(b)
            print(f"BDONE {b} {produced} {fin} 1.0 0 0 {produced}" + (" 480.5" if early else " 0.0" if in_row else ""), flush=True)
            if "--log-done" in args:
                log.write(f"BDONE {b} {produced}\n"); log.flush()
            del active[b]
        else:
            active[b] = [left, max_new, produced]
log = open(args[args.index("--log") + 1], "a") if "--log" in args else None
PPK = int(args[args.index("--pp-every") + 1]) if "--pp-every" in args else 1
HELD = int(args[args.index("--held") + 1]) if "--held" in args else 0                # every slot holds so many tokens of any prompt,
kept = {}                                                                            # and what it read of one that gave way
REUSE = "--reuse" in args     # DONE's reused field as the engine gives it: a continued prompt is all held but its last
def reused(ids):              # token (the request's own output included), a fresh one the first 3 tokens
    return 0 if not REUSE else len(ids) - 1 if continued(ids)[1] else 3
def opt(name, default):
    return args[args.index(name) + 1] if name in args else default
PACE = float(opt("--pace", STEP / 2))         # a prompt chunk's time
def hush(at):                 # --hush read|window: silent there once in all its starts (--mark FILE: whether it was), as one
    import os                 # stuck inside a CUDA call: no line, deaf to every command
    if opt("--hush", None) == at and not os.path.exists(opt("--mark", "")):
        open(opt("--mark", ""), "w").close()
        time.sleep(1e6)
while True:
    while coming and coming[0][0] <= time.time():
        _, b, toks, most = coming.pop(0)
        if b in stopped:
            stopped.discard(b)
            print(f"BDONE {b} 0 cancel 1.0 0 0 0 " + ("0.0 3" if in_row else "480.5"), flush=True)
        else:
            active[b] = [toks, most, 0]
    if len(coming) >= 2:                      # (no room for a third: its line stays where it is)
        time.sleep(STEP / 4)
        window()
        continue
    try:
        line = lines.get(timeout=STEP if active or coming else None)
    except queue.Empty:
        line = ""
    if line is None or line == "QUIT":
        break
    if line.startswith("BYIELD "):
        continue                              # too late: the read it was for has ended
    if line.startswith("BSTOP "):
        b = int(line.split()[1])
        if b in active:
            active[b][1] = 0
            stopped.add(b)
        elif any(c[1] == b for c in coming):
            stopped.add(b)
        continue
    if line.startswith("BGONE "):             # whoever a lane waits for is not coming
        if log:
            log.write(line[1:] + "\n"); log.flush()
        continue
    if line.startswith(("GEN ", "BGEN ")):
        f = line.split()
        number += 1
        slot = int(f[1]) if f[0] == "BGEN" else None
        if numbers:
            looked_at = int(re.search(" number=([0-9]+) ", line)[1])
            if slot is not None and slot not in active:
                in_slot[slot] = looked_at
        max_new = int(f[2] if f[0] == "BGEN" else f[1])
        ids = f[-1].split(",")
        if bytes(int(x) & 255 for x in ids).find(b"REFUSEME") >= 0:   # #1059: refused up front, then idle (no DONE)
            print("ERR refused: images are not enabled", flush=True)
            continue
        # #1994: the engine's own view of its slots differs: BUSYSLOT is refused once, BUSYALL always
        pbx = bytes(int(x) & 255 for x in ids)
        if slot is not None and (slot in active or b"BUSYALL" in pbx or (b"BUSYSLOT" in pbx and "busyslot" not in fired)):
            fired.add("busyslot")
            print(f"ERR BGEN: no such free slot (--batch {slots}) or a bad max_new", flush=True)
            if log:
                log.write(f"REFUSED {slot}\n"); log.flush()
            continue
        if log:
            log.write(f"{f[0]} {slot} {len(ids)} {max(len(active), 0)}\n"); log.flush()
        if (ev := pbx.find(b"EVICT=")) >= 0:        # room made in its conversation cache, as src/session.cpp says it
            print(f"conversation cache: evicted {int(pbx[ev + 6:ev + 11])} tokens", file=sys.stderr, flush=True)
        if b"NOPAGES" in pbx and "nopages" not in fired:     # no room for its prompt at first: it waits for pages, and gives way before it has read anything
            fired.add("nopages")
            while not (l2 := lines.get()).startswith("BYIELD "):
                pass
            print(f"YIELDED {slot} 0 {number}", flush=True)
            print("DONE 0 0 0.0 0.0 cancel 0 0 0", flush=True)
            print(f"BADM {slot} 0", flush=True)
            continue
        toks = reply(ids)
        if slot is not None:
            (hung.add if b"HANG" in pbx else hung.discard)(slot)
        stop.clear()
        if early and slot is not None:
            if log:
                log.write(f"EARLY {slot} {len(coming)}\n"); log.flush()
            coming.append([max(time.time(), coming[-1][0] if coming else 0) + PACE * (len(ids) // CH + 1), slot, toks, max_new])
            print(f"PP {reused(ids)} {len(ids)}", flush=True)
            print(f"DONE 0 {len(ids)} 0.0 0.0 length 0 0 {reused(ids)}", flush=True)
            print(f"BADM {slot} 1", flush=True)
            continue
        # the prompt read: CH tokens a chunk, a PP line each; a BYIELD <s> gives way at a chunk boundary
        given, at = None, HELD
        part, own = kept.pop(slot, None), 0
        if part and ids[:len(part)] == part:
            at = own = len(part)              # (own: what this request had read before it gave way; DONE calls it reused, as the engine does)
        if in_row and slot is not None:
            print(f"PP {own or reused(ids)} {len(ids)}", flush=True)                                            # from where it goes on, before any of it is read
        for q in range(at + CH, len(ids) - 1, CH):
            time.sleep(PACE)
            if ((q - at) // CH) % PPK:   # --pp-every K: a PP line and a boundary every K chunks
                continue
            print(f"PP {q} {len(ids)} 1 1", flush=True)
            hush("read")
            while b"NOWHERE" in pbx and (deaf or not stop.is_set()):        # its read gets nowhere, and the others go on
                time.sleep(STEP)
                if active:
                    window()
            held = []
            while True:
                try:
                    l2 = lines.get_nowait()
                except queue.Empty:
                    break
                if l2 and l2.startswith("BYIELD "):
                    ys = int(l2.split()[1])
                    if len(ids) - 1 - q > CH and (slot is None or ys == slot) and given is None:
                        given = (ys, q)
                elif l2 == "STOP":
                    stop.set()
                else:
                    held.append(l2)
            for l2 in held:
                lines.put(l2)
            if given:
                break
            if stop.is_set():
                break
            if active and (q // CH) % 4 == 0:     # the slots decode between the prompt's chunks (as the engine)
                window()
        if given:
            if HELD:
                kept[given[0]] = ids[:given[1]]
            if log:
                log.write(f"YIELD {given[0]} {given[1]}\n"); log.flush()
            print(f"YIELDED {given[0]} {given[1]} {number}", flush=True)
            print(f"DONE 0 {given[1]} 5.0 0.0 cancel 0 0 {own or reused(ids)}", flush=True)     # (as far as it got, as the engine)
            if slot is not None:
                print(f"BADM {slot} 0", flush=True)
            if b"SQUAT" in pbx:               # ... and the slot has a stream nobody knows of when it comes back (#1994)
                active[given[0]] = [list(b"z" * 60) + [257], 200, 0]
            continue
        if slot is not None and joined and not stop.is_set():
            print(f"DONE 0 {len(ids)} 5.0 0.0 length 0 0 {own or reused(ids)}", flush=True)
            if in_row:                        # the others have a window between the stages, and it has its first word when the last stage is through as well
                print(f"BADM {slot} 1", flush=True)
                coming.append([time.time() + 3 * PACE, slot, toks, max_new])
                if active:
                    window()
                continue
            active[slot] = [toks, max_new, 0]
            print(f"BADM {slot} 1", flush=True)
            continue
        if slot is not None and active and not stop.is_set():       # a window for the others at a read's end, however short it was: requests one behind another hold nobody up
            window()
        n = 1 if slot is not None else max_new
        out = 0
        for t in toks[:n]:
            if stop.is_set():
                break
            print(f"T {t}", flush=True)
            out += 1
            time.sleep(STEP)
        fin = "stop" if out and toks[out - 1] == 257 else ("cancel" if stop.is_set() else "length")
        for _ in range(random.randrange(75) if late and stop.is_set() else 0):
            time.sleep(STEP)
            if active:
                window()
            if any(x and x.startswith(("GEN ", "BGEN ")) for x in list(lines.queue)):
                print("ERR a request came before the last one's end", flush=True)      # its slot and its turn are nobody else's yet
                sys.exit(1)
        print(f"DONE {out} {len(ids)} 5.0 {out * STEP * 1000:.1f} {fin} 0 0 {own or reused(ids)}", flush=True)
        if slot is not None:
            cont = fin == "length" and max_new > 1
            if cont:
                active[slot] = [toks[1:], max_new, 1]
            print(f"BADM {slot} {1 if cont else 0}", flush=True)
        continue
    if line:
        print("ERR unknown " + line[:20], flush=True)
        continue
    window()
'''


class ParallelArgs(unittest.TestCase):
    def test_parallel_config_key(self):
        self.assertEqual(parallel_args({"parallel": 4}, []), ["--batch", "4"])
        self.assertEqual(parallel_args({"parallel": 1}, []), [])
        self.assertEqual(parallel_args({}, []), [])
        self.assertEqual(parallel_args({"parallel": PARALLEL_MAX}, []), ["--batch", str(PARALLEL_MAX)])
        self.assertEqual(engine_args({"args": ["--native", "m"], "parallel": 2})[-2:], ["--batch", "2"])

    def test_two_extra_slots_require_the_deepseek_template(self):
        tokenizer = Path(__file__).resolve().parents[1] / "data/tokenizer-ds41"
        self.assertEqual(parallel_args({"parallel": 10, "tokenizer": str(tokenizer)}, []), ["--batch", "10"])
        with self.assertRaisesRegex(SystemExit, "1..10"):
            parallel_args({"parallel": 11, "tokenizer": str(tokenizer)}, [])

    def test_a_bad_value_refuses_to_start(self):
        for bad in ("4", True, 0, PARALLEL_MAX + 1):
            with self.subTest(parallel=bad), self.assertRaises(SystemExit) as cm:
                parallel_args({"parallel": bad}, [])
            self.assertIn(f"1..{PARALLEL_MAX}", str(cm.exception))
        with self.assertRaises(SystemExit):                     # the args' own --batch beside it: which one?
            parallel_args({"parallel": 2}, ["--batch", "3"])


class PickSlot(unittest.TestCase):
    def engine(self, n):
        e = StrataEngine("missing-executable", [], lazy=True)
        e.batch = n
        e.slot_busy = [False] * n
        e.slot_held = [[] for _ in range(n)]
        e.slot_used = [0.0] * n
        e.slot_live = [None] * n
        e.slot_owed = {}
        e.answered, e.answered_log, e.log_path, e.log_start = [], ConvCacheLog(), None, None
        e.info = {"conversation_cache_mib": 1024}
        return e

    def test_the_slot_that_holds_the_conversation(self):
        e = self.engine(3)
        e.slot_held = [[1, 2, 3], [], [1, 2, 3, 4, 5]]
        e.slot_used = [5.0, 0.0, 9.0]
        self.assertEqual(e.pick_slot([1, 2, 3, 4, 5, 6]), 2)       # the longest held start
        self.assertEqual(e.pick_slot([1, 2, 3, 9]), 0)
        self.assertEqual(e.pick_slot([7, 8]), 1)                    # no match: the empty slot first
        e.slot_busy[1] = True
        self.assertEqual(e.pick_slot([7, 8]), 0)                    # then the one used longest ago
        e.slot_busy = [True] * 3
        self.assertIsNone(e.pick_slot([7, 8]))
        e.slot_busy = [False] * 3
        self.assertEqual(e.pick_slot([1, 2, 3]), 1)                 # a held prompt is never the WHOLE prompt

    def test_long_prompts_match_as_far_as_the_plain_comparison_says(self):
        def plain(h, prompt, turn):
            if len(h) < len(prompt) and prompt[:len(h)] == h:
                return len(h)
            k = len(h) - 1 - h[::-1].index(turn) if turn in h else 0
            return k if 0 < k < len(prompt) and prompt[:k] == h[:k] else 0
        rng, e, T = random.Random(3), self.engine(1), StrataEngine.TURN_ID
        for n in (1, 5, 1023, 1024, 1025, 4095, 4096, 4097, 8192, 9000):
            for _ in range(12):
                h = [rng.randrange(1000) for _ in range(n)]
                for _ in range(rng.randrange(3)):
                    h[rng.randrange(n)] = T
                prompt = h[:rng.choice([n, n, rng.randrange(n + 1)])] + [rng.randrange(1000) for _ in range(rng.randrange(3))]
                if rng.random() < 0.3 and prompt:
                    prompt[rng.randrange(len(prompt))] = -1
                e.slot_held = [h]
                self.assertEqual(e._held_prefix(0, prompt), plain(h, prompt, T) if h else 0)
        self.assertEqual(e._held_prefix(0, []), 0)

    def test_the_ids_as_a_request_line_takes_them(self):
        for n in (0, 1, 1023, 1024, 1025, 5000):
            ids = [i * 7 % 128000 for i in range(n)]
            self.assertEqual(ids_text(ids), ",".join(str(i) for i in ids))
        self.assertEqual(ids_text([1, 2, 3]), "1,2,3")

    def test_a_rewritten_next_turn_goes_to_the_slot_of_its_chat(self):
        # #2518: two chats in two slots; each next turn renders the history again but not the reply it decoded or the
        # assistant header, so the held stream (prompt + reply) is no start of it.  The engine's turn checkpoint sits at
        # the last <|im_start|> of the old prompt: the prompt that agrees up to there belongs to that slot.  Before, both
        # went to the least recently used slot in turn, and the first one overwrote the other chat's cache.
        T = StrataEngine.TURN_ID
        hist_a, hist_b = list(range(1000, 1600)), list(range(2000, 2600))
        held_a = hist_a + [T, 7, 8, 9] + [50, 51, 52]                  # prompt (ends with the assistant header) + reply
        held_b = hist_b + [T, 7, 8, 9] + [60, 61]
        e = self.engine(2)
        e.slot_held = [held_a, held_b]
        e.slot_used = [10.0, 20.0]                                      # slot 0 was used longer ago
        next_a = hist_a + [T, 5, 6, 7, 8, 9] + list(range(3000, 3100))  # the history again, then new turns
        next_b = hist_b + [T, 5, 6, 7, 8, 9] + list(range(3000, 3100))
        self.assertEqual(e.pick_slot(next_b), 1)                        # the LRU slot 0 holds the other chat
        self.assertEqual(e.pick_slot(next_a), 0)
        e.slot_busy[0] = True                                           # a busy slot is never picked
        self.assertEqual(e.pick_slot(next_a), 1)
        e.slot_busy[0] = False
        # a chat that agrees with neither (a new one, or one that rewrote its history) keeps the old order
        self.assertEqual(e.pick_slot(list(range(5000, 5200))), 0)
        self.assertEqual(e.pick_slot(hist_a[:300] + [T, 5, 6] + list(range(3000, 3100))), 0)
        e.slot_held[0] = []                                             # an empty slot still comes before evicting one
        self.assertEqual(e.pick_slot(list(range(5000, 5200))), 0)
        # the whole held stream continued is still the longer match
        e.slot_held = [held_a, held_b + [T, 1, 2]]
        self.assertEqual(e.pick_slot(held_b + [T, 1, 2, 3, 4]), 1)

    def test_give_way_by_tokens_to_read(self):
        # giveway_new_tokens (#656 by new tokens): a returning conversation whose slot holds all but its new turn
        # registers the turn, not the conversation; off, its whole length, as before
        T = StrataEngine.TURN_ID
        conv = list(range(10_000, 160_000))                    # a 150k-token conversation held in slot 1
        e = self.engine(3)
        e.slot_cv = threading.Condition()                      # (a batch engine's, made at its start)
        e.slot_held = [[], conv + [T, 7, 8], list(range(500))]
        returning = conv + [T, 7, 8] + list(range(1, 101))     # its next turn: 100 new tokens
        cold = list(range(200_000, 375_000))                   # a 175k-token prompt no slot holds
        self.assertEqual(e._wait_len(returning), len(returning))   # off: lengths
        self.assertEqual(e._read_left(cold, (100_000, len(cold))), len(cold))
        e.giveway_new = True
        self.assertEqual(e._wait_len(returning), 100)
        self.assertEqual(e._wait_len(cold), len(cold))         # nothing held: all of it
        self.assertEqual(e._wait_len([5]), 1)                  # never 0
        e.slot_busy[1] = True                                  # its slot busy now: still what it would find there
        self.assertEqual(e._wait_len(returning), 100)
        whose = object()                                       # but not where a part read waits for somebody else
        e.slot_owed = {1: whose}
        self.assertEqual((e._wait_len(returning), e._wait_len(returning, object())), (len(returning), len(returning)))
        self.assertEqual(e._wait_len(returning, whose), 100)
        e.slot_owed = {}
        # the reader: what is left of its read by its own last PP line; another read's line, or none: its length
        self.assertEqual(e._read_left(cold, (100_000, len(cold))), 75_000)
        self.assertEqual(e._read_left(cold, (100_000, 99_999)), len(cold))
        self.assertEqual(e._read_left(cold, None), len(cold))
        # the decision: the returning turn (100) is under half of the cold read's rest (75k); by lengths it was not
        alive = time.monotonic() + 3600                        # (who waits looks all the time)
        e.wait_lens = [[returning, None, (), 0, alive]]
        self.assertTrue(e._shorter_waiting(e._read_left(cold, (100_000, len(cold)))))
        e.giveway_new = False
        self.assertFalse(e._shorter_waiting(len(cold)))
        e.giveway_new = True
        e.slot_owed = {1: whose}                               # since it began to wait, a part read waits where its start is
        self.assertFalse(e._shorter_waiting(75_000))
        e.slot_owed = {}
        # nor does a read nearly done give way to a turn that would cost more than the rest
        self.assertFalse(e._shorter_waiting(e._read_left(cold, (len(cold) - 150, len(cold)))))
        # before its first PP line a read counts as it did while it waited, and not by its whole length
        self.assertEqual(e._read_left(returning, None, e._wait_len(returning)), 100)
        self.assertEqual(e._read_left(returning, (0, 7), 100), 100)
        self.assertEqual(e._read_left(cold, (100_000, len(cold)), len(cold)), 75_000)
        # one that is soon over gives way to nobody, and one that was let in not to who let it in
        self.assertFalse(e._shorter_waiting(e.GIVEWAY_LEAST - 1))
        self.assertTrue(e._shorter_waiting(e.GIVEWAY_LEAST))
        me, other = object(), object()
        e.wait_lens = [[returning, other, {me}, 0, alive]]
        self.assertFalse(e._shorter_waiting(5_000, me))
        self.assertTrue(e._shorter_waiting(5_000, object()))

    def test_give_way_counts_what_no_slot_holds(self):
        # the engine also keeps a conversation that ran on the solo path, or whose slot another request has taken since
        T = StrataEngine.TURN_ID
        e = self.engine(3)
        e.slot_cv = threading.Condition()
        e.giveway_new = True
        system = [T, 5] + list(range(500, 3_500))                                   # all chats of a tool begin alike
        chats = [system + [T, 100 + c] + list(range(10_000 * c, 10_000 * c + 5_000)) + [T, 7, 8, 9] for c in (1, 2, 3, 4)]
        said = [50, 51, 52]
        e._note_answered(chats[0] + said, {})
        self.assertEqual(e._wait_len(chats[0] + said + [T, 1, 2]), 3)               # the reply came back as it was
        self.assertEqual(e._wait_len(chats[0] + [60, T, 1, 2]), 8)                  # ... or in other tokens: from its turn on
        self.assertEqual(e._wait_len(chats[1]), len(chats[1]))                      # another chat as long: all of it
        turn = chats[0] + said + [T, 1, 2]
        e.slot_held[1], e.slot_owed = chats[2][:4_000], {1: object()}               # a part read waits in its lane now: the cache has it still
        self.assertEqual(e._wait_len(turn), 3)
        e.slot_held[1] = chats[0] + said + [T, 1]                                   # ... but not where that part goes on from it: it is in that lane alone
        self.assertEqual(e._wait_len(turn), len(turn))
        e.slot_held[1] = chats[0] + [61, 62, T, 1]                                  # one that was answered otherwise goes on from its own reply, not from this one
        self.assertEqual(e._wait_len(turn), 3)
        e.slot_held[1], e.slot_owed = [], {}
        # one entry a conversation, its last turn's; as many of them as slots
        e._note_answered(chats[1] + said, None)
        longer = chats[0] + said + [T, 1, 2, 3]
        e._note_answered(longer + said, {})
        self.assertEqual(e.answered, [longer + said, chats[1] + said])
        e._note_answered(chats[2] + said, {})
        e._note_answered(chats[3] + said, {})
        self.assertEqual(e.answered, [chats[3] + said, chats[2] + said, longer + said])
        # nothing that no slot holds is counted after a one-off request, nor with an engine that has no conversation cache
        e._note_answered(chats[1], {"strata_checkpoint": False})
        self.assertEqual(e._wait_len(chats[3] + said + [T, 1]), len(chats[3]) + 5)
        e.info = {"conversation_cache_mib": 0}
        e._note_answered(longer + said, {})
        self.assertEqual(e._wait_len(longer + said + [T, 1]), len(longer) + 5)

    def test_give_way_forgets_what_the_engine_evicted(self):
        T = StrataEngine.TURN_ID
        e = self.engine(3)
        e.slot_cv = threading.Condition()
        e.giveway_new = True
        a, b, c = ([T, k] + list(range(9_000 * k, 9_000 * k + n)) + [T, 7] for k, n in ((1, 4_000), (2, 5_000), (3, 6_000)))
        with tempfile.TemporaryDirectory() as d:
            e.log_path, e.log_start = str(Path(d) / "engine.log"), 0
            log = open(e.log_path, "w", encoding="utf-8")
            for chat in (a, b, c):
                e._note_answered(chat, {})
            log.write(f"conversation cache: evicted {len(b)} tokens\nconversation cache: evicted {len(c) + 20} tokens\n")
            log.flush()
            self.assertEqual(e._wait_len(a + [T, 1]), 2)
            self.assertEqual(e._wait_len(b + [T, 1]), len(b) + 2)
            self.assertEqual(e._wait_len(c + [T, 1]), len(c) + 2)                   # stopped: the engine held a window more
            e._note_answered(b, {})                                                 # answered again: held again
            self.assertEqual(e._wait_len(b + [T, 1]), 2)
            log.close()

    def test_give_way_forgets_all_when_part_of_the_log_was_missed(self):
        # who was evicted in the part nobody read is not known
        T = StrataEngine.TURN_ID
        chat = [T, 1] + list(range(9_000, 13_000)) + [T, 7]
        for how in ("cut", "skipped", "started again", "crowded", "gone"):
            with self.subTest(how=how), tempfile.TemporaryDirectory() as d:
                e = self.engine(3)
                e.slot_cv = threading.Condition()
                e.giveway_new = True
                path = Path(d) / "engine.log"
                path.write_text("a line\n" * 20)
                e.log_path, e.log_start = str(path), 0
                e._note_answered(chat, {})
                self.assertEqual(e._wait_len(chat + [T, 1]), 2)
                read_max = ConvCacheLog.READ_MAX
                if how == "cut":
                    path.write_text("a line\n")
                elif how == "skipped":
                    read_max = 50
                    path.write_text("a line\n" * 40)
                elif how == "started again":
                    e.log_start = 70
                elif how == "crowded":
                    path.write_text("a line\n" * 20 + "conversation cache: evicted 9 tokens\n" * 65)
                else:
                    path.unlink()
                with mock.patch.object(ConvCacheLog, "READ_MAX", read_max):
                    self.assertEqual(e._wait_len(chat + [T, 1]), len(chat) + 2)
                if how != "gone":                                                   # read on from there: known again
                    e._note_answered(chat, {})
                    self.assertEqual(e._wait_len(chat + [T, 1]), 2)

    def test_the_log_is_read_and_conversations_compared_beside_the_admissions(self):
        # slot_cv is what every admission and every look for a shorter one waiting needs; a log can be MiBs behind, a
        # conversation 130k tokens long
        T = StrataEngine.TURN_ID
        e = self.engine(3)
        e.slot_cv = threading.Condition()
        e.giveway_new = True
        others_get_it = []

        def seen_by_another(f):
            def g(*args):
                def look():
                    got = e.slot_cv.acquire(timeout=1)
                    others_get_it.append((f.__name__, got))
                    if got:
                        e.slot_cv.release()
                t = threading.Thread(target=look)
                t.start()
                t.join()
                return f(*args)
            return g
        chats = [[T, c] + list(range(1_000 * c, 1_000 * c + 50)) + [T, 7] for c in (1, 2)]
        e.slot_held[0] = chats[0]
        with (mock.patch.object(ConvCacheLog, "poll", seen_by_another(ConvCacheLog.poll)),
              mock.patch.object(StrataEngine, "_held_start", seen_by_another(StrataEngine._held_start))):
            e._note_answered(chats[0], {})
            e._note_answered(chats[1], {})
            self.assertEqual(e._wait_len(chats[1] + [T, 1]), 2)
            e.wait_lens = [[chats[1] + [T, 1], None, (), 0, time.monotonic() + 3600]]
            self.assertTrue(e._shorter_waiting(5_000))
        self.assertEqual({name for name, _ in others_get_it}, {"poll", "_held_start"})
        self.assertTrue(all(got for _, got in others_get_it), others_get_it)

    def test_one_that_looks_is_not_overtaken_when_all_stand_still(self):
        """The clock by hand, and every look: a read that gave way finds the other's last look old and begins to count. The other looks again, then the whole server
        stands still, and the read is the first to go on. It has not looked for as long itself: it counts from the beginning, and the other one gets the lines."""
        import front.server as server
        for pause, looks in ((3.0, True), (0.0, False)):
            e = self.engine(2)
            e.slot_cv, e.waiting, e.wait_lens, e.ctl_epoch, e.BEAT_S = threading.Condition(), 0, [], 0, 0.0   # (a heartbeat a look)
            e.slot_cv.wait = lambda timeout=None: None
            e.gen, e.run, e.alive = 1, SimpleNamespace(ctl=threading.Lock(), gen=1), lambda: True
            clock = [1_000.0]
            with mock.patch.object(server.time, "monotonic", lambda: clock[0]):
                other = e._take_control(threading.Event(), [0] * 10, who="other")
                read = e._take_control(threading.Event(), [0] * 1_000, after_epoch=0, who="read")
                with e.run.ctl:                         # (somebody else has them, so the other only looks)
                    self.assertIsNone(next(other))
                for _ in range(5):                      # 2.5 s in which only the read looks
                    self.assertIsNone(next(read))
                    clock[0] += 0.5
                if looks:
                    with e.run.ctl:
                        self.assertIsNone(next(other))
                    clock[0] += pause
                    self.assertIsNone(next(read), "it takes the lines before one that looks")
                    self.assertEqual(next(other, "has them"), "has them")
                    continue
                for k in range(10):                     # nobody has looked but the read: it goes on by itself, and soon
                    if next(read, "has them") == "has them":
                        break
                    clock[0] += 0.5
                self.assertLess(k, 3)

    def test_a_yield_is_a_whole_line(self):
        e = self.engine(1)
        for line, says in (("YIELDED 2 4096 17\n", (2, 4096, 17)), ("YIELDED -1 0", (-1, 0, None)), ("YIELDED 2 4096 17x", None), ("YIELDED 2 4\u00b2 17", None), ("YIELDED 2", None)):
            e._yielded = None
            e._note_yield(line, e)
            self.assertEqual(e._yielded, says, line)

    def test_slots_view(self):
        e = self.engine(2)
        e.slot_held[1] = [1, 2]
        e.slot_live[0] = {"slot": 0, "state": "decoding", "prompt_tokens": 9, "generated": 4,
                          "started": time.time() - 2, "first_token": time.time() - 1}
        v = e.slots_view()
        self.assertEqual(v[0]["state"], "decoding")
        self.assertEqual(v[0]["generated"], 4)
        self.assertEqual(v[1], {"slot": 1, "state": "idle", "held_tokens": 2})


def in_line(engine, prompt, looked, turns=0, has_slot=False):
    """Somebody among those who wait for the engine, of whom nothing else is there: when it last looked, how many turns it has waited, and whether it can go on without a free slot (that
    matters with reads_in_order alone)."""
    entry = [prompt, object(), (), engine.ctl_epoch - turns, looked]
    if engine.in_order:
        client = threading.Event()
        client._place = Place(next(engine.tickets))
        entry = Waits(entry, client, has_slot)
    engine.wait_lens.append(entry)
    engine.waiting += 1
    return entry


class InOrder:
    """For a class of tests once more with reads_in_order on: the rules of who gives way to whom stay as they are."""

    def setUp(self):
        on = mock.patch.object(StrataEngine, "in_order", True)
        on.start()
        self.addCleanup(on.stop)
        super().setUp()


class FakeEngineCase(unittest.TestCase):
    """The real StrataEngine and Service over HTTP, the fake engine behind them."""

    def start(self, slots, fit=None, slot_cache=False, fail=False, reuse=False, more=(), engine_log=False):
        import front.server as server
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_strata.py"
        script.write_text(FAKE_BATCH, encoding="utf-8")
        self.log = Path(self.tmp.name) / "requests.log"
        real = server.subprocess.Popen
        extra = ["--batch", str(slots)] + (["--fit", str(fit)] if fit is not None else []) + ["--log", str(self.log)]
        extra += ["--slotcache"] if slot_cache else []
        extra += ["--fail-window"] if fail else []
        extra += ["--reuse"] if reuse else []

        extra += list(more)
        self.fake = lambda: mock.patch.object(server.subprocess, "Popen",
                                              lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw))
        with self.fake():
            self.engine = StrataEngine("strata", extra, **({"log": str(Path(self.tmp.name) / "engine.log")} if engine_log else {}))
        tok = ByteTokenizer()
        self.svc = Service(self.engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        if getattr(self, "httpd", None):
            self.httpd.shutdown()
            self.httpd.server_close()
        if getattr(self, "engine", None):
            self.engine.close()
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def chat(self, text, max_tokens=64):
        messages = [{"role": "user", "content": text}] if isinstance(text, str) else text
        body = {"messages": messages, "max_tokens": max_tokens, "reasoning_effort": "none"}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())

    def message(self, text, max_tokens=64):
        body = {"model": "m", "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens}
        req = urllib.request.Request(self.base + "/v1/messages", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return json.loads(r.read().decode())

    def _two_at_once(self, text_b):
        """A long request first, then one that has to go to a batch slot (the engine is busy with the first)."""
        out = {}
        def go(k, text):
            try:
                out[k] = ("ok", self.chat(text, max_tokens=64))
            except urllib.error.HTTPError as e:
                out[k] = ("http", e.code, e.read().decode(), dict(e.headers))
        ta = threading.Thread(target=go, args=("a", "LONGREPLY please"))
        ta.start()
        time.sleep(0.15)
        tb = threading.Thread(target=go, args=("b", text_b))
        tb.start()
        ta.join(30); tb.join(30)
        return out

    def race(self, first, second, delay=0.15, max_tokens=64):
        """`first` sent, `second` after `delay` seconds; -> {text: (reply, seconds it took)}"""
        res = {}

        def go(t):
            t0 = time.time()
            r = self.chat(t, max_tokens=max_tokens)
            res[t] = (r["choices"][0]["message"]["content"], time.time() - t0)
        a = threading.Thread(target=go, args=(first,))
        a.start()
        time.sleep(delay)
        go(second)
        a.join(30)
        return res


class ParallelService(FakeEngineCase):
    """The real StrataEngine and Service over HTTP, the fake engine behind them: slots and queues.
    The yielding, restart and failure tests are in front/test_parallel_yield.py (this file alone ran past 100 s)."""

    def test_bgen_refused_by_the_engine_is_retried_not_a_400(self):
        """#1994: the engine refuses a BGEN ("no such free slot") although the server saw the slot free: the request
        goes to another slot (or waits) and is answered; the same conversation's next turn works too."""
        self.start(2)
        self.engine.SLOT_PARK_S = 0.2
        out = self._two_at_once("BUSYSLOT hello")
        self.assertEqual(out["b"][0], "ok", out["b"])
        self.assertIn("REFUSED", self.log.read_text())
        again = self.chat("BUSYSLOT hello")                     # the conversation is not poisoned
        self.assertEqual(again["choices"][0]["message"]["content"], "ok, done.")
        time.sleep(0.5)
        self.assertEqual(self.engine.slot_busy, [False, False])

    def test_bgen_refused_for_good_is_a_retryable_503_and_frees_the_slots(self):
        """#1994: when the engine keeps refusing, the answer is a 503 (retryable), never a 400, and no slot stays busy."""
        self.start(2)
        self.engine.SLOT_PARK_S = 0.05
        out = self._two_at_once("BUSYALL hello")
        self.assertEqual(out["b"][0], "http", out["b"])
        self.assertEqual(out["b"][1], 503, out["b"])
        time.sleep(0.5)
        self.assertEqual(self.engine.slot_busy, [False, False])
        self.assertEqual(self.chat("fine again")["choices"][0]["message"]["content"], "ok, done.")

    def test_engine_reports_fewer_slots(self):
        self.start(4, fit=2)
        self.assertEqual(self.engine.batch, 2)
        self.assertEqual(self.get("/v1/status")["concurrency"]["serving"], 2)

    def test_a_burst_of_connections_is_not_reset(self):
        """30-40 clients at once got "connection reset by peer" with the listen backlog of 5 (4 x R9700 burst): the
        server listens with a deep backlog (STRATA_HTTP_BACKLOG, 256), so 60 simultaneous requests all get answers."""
        import front.server as server
        self.assertGreaterEqual(server.Server.request_queue_size, 64)
        self.start(2)
        errs, ok = [], []
        def one(i):
            try:
                self.chat(f"burst {i}", max_tokens=8)
                ok.append(i)
            except Exception as e:                      # noqa: BLE001
                errs.append(repr(e))
        th = [threading.Thread(target=one, args=(i,)) for i in range(60)]
        for t in th: t.start()
        for t in th: t.join()
        self.assertEqual((len(ok), errs[:2]), (60, []))

    def test_stop_strings_in_a_batch_slot(self):
        """#454: a stop string cuts the answer in --batch mode too, and the slot is freed for the next request."""
        self.start(2)
        body = {"messages": [{"role": "user", "content": "hi LONGREPLY"}], "max_tokens": 64, "reasoning_effort": "none",
                "stop": ["la la"]}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            c = json.loads(r.read().decode())["choices"][0]
        self.assertEqual((c["message"]["content"], c["finish_reason"]), ("ok, ", "stop"))
        self.assertEqual(self.chat("again")["choices"][0]["message"]["content"], "ok, done.")

    def test_engine_turns_batching_off(self):
        self.start(4, fit=0)
        self.assertEqual(self.engine.batch, 0)
        self.assertEqual(self.chat("hi")["choices"][0]["message"]["content"], "ok, done.")

    def test_concurrent_requests_share_the_slots(self):
        self.start(2)
        # the first one decodes long enough for the others to arrive while it runs (also on a busy PC)
        texts = ["first question LONGREPLY", "second question, longer", "a third one waits for a slot"]
        reply = {t: "ok, " + "la " * 15 + "done." if "LONGREPLY" in t else "ok, done." for t in texts}
        out, errors, seen = {}, [], []

        def go(t):
            try:
                out[t] = self.chat(t)
            except Exception as e:   # noqa: BLE001 - reported below
                errors.append(e)

        threads = [threading.Thread(target=go, args=(t,)) for t in texts]
        for th in threads:
            th.start()
            time.sleep(0.05)
        deadline = time.time() + 30
        while any(th.is_alive() for th in threads) and time.time() < deadline:
            m = self.get("/metrics")["live"]
            seen.append(m)
            time.sleep(0.01)
        for th in threads:
            th.join(30)
        self.assertEqual(errors, [])
        for t in texts:
            self.assertEqual(out[t]["choices"][0]["message"]["content"], reply[t])
        # the slots were reported, and a request was admitted while another decoded in a slot (the fake logs how many
        # slots were active at each admission)
        self.assertTrue(any(m.get("parallel") == 2 and len(m.get("slots", [])) == 2 for m in seen))
        self.assertTrue(any(s.get("request_id") for m in seen for s in m.get("slots", [])))
        admitted = [int(x.split()[3]) for x in self.log.read_text().splitlines() if x.startswith("BGEN")]
        self.assertIn(1, admitted)
        # every request recorded its own row; nothing is left running
        with self.svc.status_lock:
            self.assertEqual(len(self.svc.history), 3)
            self.assertEqual(self.svc.live_reqs, {})
            self.assertFalse(self.svc.status["busy"])
        self.assertEqual(sorted(r["output_tokens"] for r in self.svc.history),
                         sorted(len(reply[t]) + 1 for t in texts))
        self.assertTrue(all(isinstance(r.get("first_engine_token_s"), (int, float)) and
                            r["first_engine_token_s"] > 0 for r in self.svc.history))
        # never more than two in the slots at once (the fake logs how many were active at each admission)
        active = [int(x.split()[3]) for x in self.log.read_text().splitlines() if x.startswith("BGEN")]
        self.assertTrue(all(a <= 1 for a in active), active)

    def test_the_solo_request_on_the_engine_session_reports_its_record(self):
        """The page's "Main" chip - one request alone on the engine's own session, no slot working - opens that
        request's details like a slot chip does: /metrics names its record while it runs."""
        self.start(2)
        seen, stop = [], threading.Event()

        def poll():
            while not stop.is_set():
                seen.append(self.get("/metrics")["live"])
                time.sleep(0.01)

        p = threading.Thread(target=poll, daemon=True)
        p.start()
        try:
            self.chat("LONGREPLY please")          # ~60 tokens: the polls catch it decoding on its own
        finally:
            stop.set()
            p.join(5)
        solo = [m for m in seen if m.get("running") == 1 and m.get("state") == "generating"
                and all(s["state"] == "idle" for s in m.get("slots", []))]
        self.assertTrue(solo, "no /metrics sample caught the request decoding on its own")
        self.assertEqual({m["record"] for m in solo}, {self.svc.request_records()[0]["id"]})


if __name__ == "__main__":
    unittest.main()
