"""given_lab.py CONFIG ORDER NAME=SETTINGS...: line_lab.py's reads beside three writers, whose words are given beforehand here (src/given_replies.hpp): the same words in every phase, and an agent's.

In line_lab.py's run (1225-031131) the writers went on as they liked, at temperature 0, and had soon fallen into repeating themselves: 98.5% of their drafts were right and they wrote 5.7 words a window, where agents have 85% and
3.1 (1224-234634). Each fell into its loop at another place in every phase, so the same number of words was 1,574 windows in one and 2,663 in the other. That is no fixed text, which R15's card asks for.
Here a writer goes on from an agent's session where a reply of the model's own begins, and has the words the model wrote there, its replies one behind the other without what was read between them. The engine drafts, checks and
moves its experts as ever; a draft stands where it is the given word.

ORDER and NAME=SETTINGS: as line_lab.py has them, every phase with its part behind a colon or, without one, long and short. The parts long, short and wide have line_lab.py's prompts, to the token; daily is for the prices of daily use.
A prompt comes every EVERY seconds. How many words a writer has: before the first phase each part runs once with the settings as they are, and what it has written by the last prompt's word, and 6% more, is what it writes from then
on, in steps of 250 words, for the file with the replies is read once, at the start.

OUT/phases.jsonl has a line for each part, as line_arms.py and lane_time.py read them; OUT/windows.jsonl when each writer had how many words, for whoever recalculates it. Neither has a word of the text."""
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

from line_lab import HELD, PARTS, Engine, silences, tokens
from reply_cuts import END, REPLY

PARTS = {**PARTS, "daily": (300, 600, 900, 1100, 1500, 2000)}
WRITERS, BEFORE = ("a", "c", "e"), 70_000        # whose sessions they go on from (/bench/turns/six), and with how many tokens before
LAST = 80                                        # of these so many stand behind the place where the engine keeps the state
LEAST, STEP, MOST = 1_500, 250, 12_000           # words a writer may have: LEAST, and STEP more each time; and as many as it writes at the most when they are counted
COUNTS = tuple(range(LEAST, 8_001, STEP))
FREE, WARM = len(COUNTS), len(COUNTS) + 1        # (each has a prompt of its own, a token shorter than the one before it: a prompt has one reply)


def key(ids, h=0xcbf29ce484222325):
    """What the engine calls a prompt: FNV-1a over each number's four bytes, the lowest first"""
    for x in ids:
        for _ in range(4):
            h = ((h ^ (x & 255)) * 0x100000001b3) & 0xffffffffffffffff
            x >>= 8
    return h


class Replies:
    """The file of all replies there will be, by prompt"""

    def __init__(self):
        self.of, self.begun = {}, {}

    def put(self, held, rest, words, end):
        if id(held) not in self.begun:
            self.begun[id(held)] = key(held)
        k = key(rest, self.begun[id(held)])
        if self.of.setdefault(k, (words, end)) != (words, end):
            raise SystemExit("one prompt, two replies")

    def write(self, path):
        with open(path, "w") as f:
            for k, (words, end) in self.of.items():
                print(f"{k:016x} {len(words)} {end} {','.join(map(str, words))}", file=f)


def session(path, cuts, turn):
    """A served agent's conversation: all before the first reply of its run, and the words of its replies from there on"""
    ids, first = tokens(path), int(Path(cuts).read_text().split()[1])
    if ids[first - 1] != REPLY:
        raise SystemExit(f"{path}: no reply begins at {first}")
    words, at = [], first
    while at < len(ids):
        end = next((j for j in range(at, len(ids)) if ids[j] in (END, REPLY, turn)), len(ids))
        words += ids[at:end]
        at = next((j for j in range(end, len(ids)) if ids[j] == REPLY), len(ids)) + 1
    return [x for x in ids[:first] if x != turn], words


def windows(at, began):
    """A writer's words as they came: [ms since the phase began, how many at once]"""
    out = []
    for t in at:
        ms = 1e3 * (t - began)
        if out and ms - out[-1][0] < 3:
            out[-1][1] += 1
        else:
            out.append([round(ms, 1), 1])
    return out


def part(engine, name, kind, writers, reader, plan, every, counts, out):
    """counts: which of COUNTS each writer has; None: as many words as it writes by the last prompt's"""
    done, errors, stop = {}, [], threading.Event()
    began = time.monotonic()

    def write(i, held, last, words):
        try:
            n = counts[i] if counts else FREE
            given = words[:COUNTS[n]] if counts else words[:MOST]
            r = engine.ask(i, held + last[n:], len(given))
            while not r.over.wait(0.05):
                if stop.is_set():
                    engine.say(f"BSTOP {i}")
                    r.over.wait()
            if engine.broken:
                raise RuntimeError(engine.broken)
            if r.words != given[:len(r.words)] or (len(r.words) < len(given) and not stop.is_set()):
                raise RuntimeError(f"writer {i} has written {len(r.words)} words, and not those it was given")
            done[i] = r.at
        except RuntimeError as e:
            errors.append(str(e))
    threads = [threading.Thread(target=write, args=(i, *w)) for i, w in enumerate(writers)]
    for t in threads:
        t.start()
    held, tail = reader
    reads = []
    for k, (rows, start) in enumerate(plan):
        time.sleep(max(0.0, began + 2 + k * every - time.monotonic()))
        try:
            r = engine.ask(len(writers), held + tail[start: start + rows - 1], 1)
        except RuntimeError as e:
            errors.append(str(e))
        else:
            r.over.wait()
            if engine.broken or not r.words:
                errors.append(engine.broken or "a prompt without a word")
            elif r.reused != len(held) - 1 and engine.info.get("engine") == "sfnx":        # (else it would have been another read than the one that is timed here)
                errors.append(f"a prompt of {rows} new tokens went on from {r.reused}, not from {len(held) - 1}")
        if errors:
            break
        reads.append((rows, r.asked, r.at[0]))
    if not counts or errors:
        stop.set()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError(errors[0])
    last = reads[-1][2]
    if not counts:
        need = [1.06 * sum(x <= last for x in done[i]) for i in sorted(done)]
        return [next((n for n, c in enumerate(COUNTS) if c >= x), len(COUNTS) - 1) for x in need]
    spans = [(a, b) for _, a, b in reads]
    row = dict(phase=name, part=kind, s=max([last] + [at[-1] for at in done.values()]) - began, reads_s=last - began, writers_s=[at[-1] - began for _, at in sorted(done.items())], words=[COUNTS[n] for n in counts], begun=began,
               silence_ms=1e3 * max(silences(at, spans) for at in done.values()), reads={str(n): [round(1e3 * (b - a), 1) for rows, a, b in reads if rows == n] for n in PARTS[kind]})
    with open(out / "phases.jsonl", "a") as f:
        print(json.dumps(row), file=f)
    with open(out / "windows.jsonl", "a") as f:
        print(json.dumps(dict(phase=name, part=kind, reads=[[rows, round(1e3 * (a - began), 1), round(1e3 * (b - began), 1)] for rows, a, b in reads], writers=[windows(at, began) for _, at in sorted(done.items())])), file=f)
    print(f"{name}, {kind}: {row['s']:.1f} s (the last read's word at {row['reads_s']:.1f}), the writers " + ", ".join(f"{x:.1f}" for x in row["writers_s"]) + f" s, the longest silence beside a read {row['silence_ms']:.0f} ms, reads " +
          ", ".join(f"{n}: {sorted(v)[len(v) // 2]:.0f}" for n, v in row["reads"].items()) + " ms", flush=True)


def main():
    sys.path[:0] = [str(Path(__file__).resolve().parents[2])]
    import front.server as server
    out, bench = Path(os.environ.get("OUT", "/out")), Path(os.environ.get("BENCH", "/bench"))
    cfg, order = json.loads(Path(sys.argv[1]).read_text()), sys.argv[2].split(",")
    arms = {a.split("=", 1)[0]: [x.split("=", 1) for x in a.split("=", 1)[1].split("+") if x] for a in sys.argv[3:]}
    every, times, part_of = float(os.environ.get("EVERY", 3)), int(os.environ.get("TIMES", 10)), float(os.environ.get("CONTEXT", 1))        # (CONTEXT: a rehearsal's are shorter)
    turn = 128803        # <|User|>. (Held to what the engine says of itself, below)
    if "CUDA_VISIBLE_DEVICES" in os.environ:        # (hold.sh has said which cards, and in which order)
        cfg.pop("gpu", None), cfg.pop("gpu_uuids", None)
    # The prompts, as line_lab.py has them: behind what they all share, out of the sessions' text, from another place each time and the same in every phase. (The sessions' own marks of a message are taken out: at each the engine
    # would cut a read, and keep the state of the last one and not of the place that all prompts share)
    a, b = ([x for x in tokens(bench / f"turns/{name}.bin") if x != turn] for name in "ab")

    def talk(ids):
        return ids[:len(ids) // 50] + [turn] + ids[len(ids) // 50:] + [turn]
    r, tail, plans, held = random.Random(1224), a[HELD:] + b[60_000:], {}, talk(a[:int(HELD * part_of)])
    for kind, sizes in PARTS.items():
        plans[kind] = [n for n in sizes for _ in range(max(1, 3 * times // len(sizes)))]
        r.shuffle(plans[kind])
        plans[kind] = [(n, r.randrange(0, len(tail) - n)) for n in plans[kind]]
    order = [(name.split(":")[0], name.split(":")[1:] or ["long", "short"]) for name in order]
    plans = {kind: plan for kind, plan in plans.items() if any(kind in kinds for _, kinds in order)}
    writers, replies = [], Replies()
    for name in WRITERS:
        before, words = session(bench / f"turns/six/{name}.bin", bench / f"turns/six/{name}.cuts", turn)
        if len(words) < MOST:
            raise SystemExit(f"{name}: only {len(words)} words of the model's own")
        writers.append((talk(before[-int(BEFORE * part_of) - LAST:-LAST]), before[-LAST:], words))
    for state, last, words in writers:
        for n, c in enumerate(COUNTS):
            replies.put(state, last[n:], words[:c], "length")
        replies.put(state, last[FREE:], words[:MOST], "cancel")
        replies.put(state, last[WARM:], words[:2], "length")
    replies.put(held, tail[:200], [tail[200] if tail[200] != END else 1000] * 2, "length")
    for plan in plans.values():
        for rows, start in plan:
            w = tail[start + rows - 1]
            replies.put(held, tail[start: start + rows - 1], [w if w != END else 1000], "length")
    replies.write("/tmp/replies.txt")        # (in the container, and gone with it)
    env = {**server.child_env(cfg), **{k: v for k, v in os.environ.items() if k.startswith("FNX_")}, "FNX_LAB_SET": "1", "FNX_REPLIES_IN": "/tmp/replies.txt", "FNX_REPLIES_CONFIRM": "1"}        # (the script's settings over the profile's)
    engine = Engine([cfg["exe"], "--serve", *server.engine_args(cfg)], env, out / "engine.log")        # (as the front end starts it)
    engine.ready.wait()
    if engine.broken:
        raise SystemExit(engine.broken)
    if int(engine.info["turn"]) != turn:
        raise SystemExit(f"the engine's mark of a message is {engine.info['turn']}")
    print(f"loaded; {3 * times} reads a part, one every {every:g} s; {len(replies.of)} replies given", flush=True)
    for slot, ids in [*enumerate(state + last[WARM:] for state, last, _ in writers), (len(writers), held + tail[:200])]:        # what the lanes hold before the first phase
        engine.ask(slot, ids, 2).over.wait()
    names = sorted({n for x in arms.values() for n, _ in x})

    def settle(name):
        have = dict(arms.get(name, []))
        for n in names:
            engine.set(n, have.get(n, os.environ.get(n, "")).replace(":", ","))
    settle("off")
    counts = {kind: part(engine, "off", kind, writers, (held, tail), plan, every, None, out) for kind, plan in plans.items()}
    print("words a writer: " + ", ".join(f"{kind} {[COUNTS[n] for n in c]}" for kind, c in counts.items()), flush=True)
    for name, kinds in order:
        settle(name)
        for kind in kinds:
            part(engine, name, kind, writers, (held, tail), plans[kind], every, counts[kind], out)
    engine.say("QUIT")
    engine.p.wait(120)


if __name__ == "__main__":
    main()
