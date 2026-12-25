"""line_lab.py CONFIG ORDER NAME=SETTINGS...: three streams write while a prompt is read every few seconds, the same work in every phase, and only the engine's settings differ (round two's card R15).

It speaks to bin/sfnx itself, as the front end does, and changes the settings between two phases with the engine's own word for a lab (SET, FNX_LAB_SET=1), so that all phases are of one load. ORDER names a phase's settings,
one after another: "off,on,on,off"; "off:wide" is a phase of that part alone, and without a name behind it one has the parts long and short. NAME=SETTINGS: what holds in such a phase beside the environment, NAME=VALUE+NAME=VALUE, a value's commas as colons; a name that is not told of has none.

The parts: long, with prompts of 1,100, 1,500 and 2,000 new tokens; short, with 96, 200 and 600; wide, with 512, 768, 1,024, 1,536, 2,048 and 3,072. TIMES of each (half as many in wide) in one mixed order, one every EVERY seconds in a fourth lane, behind the same 118,000 tokens, a word
long. If the one before is not through by then, it comes right behind it. Beside them each writer goes on from its own long conversation, the same every time (temperature 0; whoever stops is asked on), until it has written
its words. How many: before the first phase each part runs once as "off", and what a writer has written by the last prompt's word, and 6% more, is what it has to write from then on. So they end just behind the last prompt,
and a part's time says how long the same words and the same reads take together. Counted besides: each prompt's time to its word, and how long a writer goes without one while a prompt is being read.

OUT/phases.jsonl has a line for each part. line_arms.py judges them."""
import json
import os
import random
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

PARTS = dict(long=(1100, 1500, 2000), short=(96, 200, 600), wide=(512, 768, 1024, 1536, 2048, 3072))
HELD, WRITERS = 118_000, (("b", 90_000), ("b", 40_000), ("a", 70_000))        # what a prompt goes on from, and what each writer does


def tokens(path):
    """A text's token ids, as tools/ref_tokens.hpp reads them"""
    b = Path(path).read_bytes()
    n = 4 + struct.unpack_from("<I", b)[0]
    dims = struct.unpack_from("<I", b, n)[0]
    count = struct.unpack_from(f"<{dims}Q", b, n + 4)[0]
    return [int(x) for x in struct.unpack_from(f"<{count}f", b, n + 4 + 8 * dims)]        # (they are kept as F32)


class Request:
    def __init__(self, slot, ids, most):
        self.slot, self.ids, self.most, self.asked = slot, ids, most, time.monotonic()
        self.words, self.at, self.over, self.admitted, self.reused = [], [], threading.Event(), threading.Event(), 0


class Engine:
    """One engine process; a thread takes its lines"""

    def __init__(self, cmd, env, log):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, "a"), text=True, bufsize=1, env=env)
        self.lock, self.turn, self.asked, self.slots = threading.Lock(), threading.Lock(), None, {}
        self.ready, self.answered, self.answer, self.broken, self.info = threading.Event(), threading.Event(), "", None, {}
        threading.Thread(target=self.take, daemon=True).start()

    def take(self):
        for line in self.p.stdout:
            now, f = time.monotonic(), line.split()
            kind = f[0] if f else ""
            with self.lock:
                if kind == "READY":
                    self.ready.set()
                elif kind == "INFO":
                    self.info = dict(x.split("=", 1) for x in f[1:] if "=" in x)
                elif kind == "DONE":
                    self.asked.reused = int(f[8])
                elif kind == "SET" or line.startswith("ERR SET"):
                    self.answer = line.strip()
                    self.answered.set()
                elif kind == "ERR":
                    self.broken = line.strip()
                    break
                elif kind == "T":
                    self.asked.words.append(int(f[1]))
                    self.asked.at.append(now)
                elif kind == "BADM":
                    r, self.asked = self.asked, None
                    if f[2] == "1":
                        self.slots[r.slot] = r
                    else:
                        r.over.set()
                    r.admitted.set()
                elif kind == "BT":
                    r = self.slots[int(f[1])]
                    r.words.append(int(f[2]))
                    r.at.append(now)
                elif kind == "BDONE":
                    self.slots.pop(int(f[1])).over.set()
        with self.lock:
            self.broken = self.broken or "the engine has ended"
            for r in [*self.slots.values(), *([self.asked] if self.asked else [])]:
                r.admitted.set(), r.over.set()
        self.ready.set(), self.answered.set()

    def say(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def ask(self, slot, ids, most):
        """One request at a time until it has its answer, as the front end does it"""
        r = Request(slot, ids, most)
        with self.turn:
            with self.lock:
                if self.broken:
                    raise RuntimeError(self.broken)
                self.asked = r
            r.asked = time.monotonic()
            self.say(f"BGEN {slot} {most} temperature=0 " + ",".join(map(str, ids)))
            r.admitted.wait()
        if self.broken:
            raise RuntimeError(self.broken)
        return r

    def set(self, name, value):
        self.answered.clear()
        self.say(f"SET {name}={value}")
        if not self.answered.wait(60) or not self.answer.startswith("SET "):
            raise RuntimeError(f"SET {name}={value}: {self.answer or 'no answer'}")


def silences(at, reads):
    """The longest times between two words, of those that lie at least partly in a read (from, to)"""
    out = [0.0]
    for a, b in zip(at, at[1:]):
        if any(a < to and b > start for start, to in reads):
            out.append(b - a)
    return max(out)


def part(engine, name, kind, texts, plan, every, words, out):
    """words: how many each writer has to write; None: as many as it does by the last prompt's word"""
    done, errors, asked_on = {}, [], [0]
    stop = threading.Event()
    began = time.monotonic()

    def write(i, held, glue):
        try:
            at, prompt, k = [], held, 0
            while len(at) < (words[i] if words else 1 << 20) and not stop.is_set():
                r = engine.ask(i, prompt, (words[i] if words else 1 << 14) - len(at))
                while not r.over.wait(0.05):
                    if stop.is_set():
                        engine.say(f"BSTOP {i}")
                        r.over.wait()
                if engine.broken or not r.words:
                    raise RuntimeError(engine.broken or f"writer {i} has no word")
                at += r.at
                prompt = prompt + r.words + glue[24 * k: 24 * k + 24]        # (it stopped: some more of the session's text, and on it goes)
                k += 1
            done[i] = at
            asked_on[0] += k - 1
        except RuntimeError as e:
            errors.append(str(e))
    threads = [threading.Thread(target=write, args=(i, held, glue)) for i, (held, glue) in enumerate(texts["writers"])]
    for t in threads:
        t.start()
    reads = []
    for k, (rows, start) in enumerate(plan):
        time.sleep(max(0.0, began + 2 + k * every - time.monotonic()))
        r = engine.ask(len(texts["writers"]), texts["held"] + texts["tail"][start: start + rows - 1], 1)
        r.over.wait()
        if engine.broken or not r.words or errors:
            errors.append(engine.broken or "a prompt without a word")
            break
        if r.reused != len(texts["held"]) - 1 and engine.info.get("engine") == "sfnx":        # (else it would have been another read than the one that is timed here)
            errors.append(f"a prompt of {rows} new tokens went on from {r.reused}, not from {len(texts['held']) - 1}")
            break
        reads.append((rows, r.asked, r.at[0]))
    if not words or errors:
        stop.set()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError(errors[0])
    last = reads[-1][2]
    if not words:
        return [int(1.06 * sum(x <= last for x in done[i])) for i in sorted(done)]
    spans = [(a, b) for _, a, b in reads]
    row = dict(phase=name, part=kind, s=max([last] + [at[-1] for at in done.values()]) - began, reads_s=last - began, writers_s=[at[-1] - began for _, at in sorted(done.items())], words=words, asked_on=asked_on[0], begun=began,
               silence_ms=1e3 * max(silences(at, spans) for at in done.values()), reads={str(n): [round(1e3 * (b - a), 1) for rows, a, b in reads if rows == n] for n in PARTS[kind]})
    with open(out / "phases.jsonl", "a") as f:
        print(json.dumps(row), file=f)
    print(f"{name}, {kind}: {row['s']:.1f} s (the last read's word at {row['reads_s']:.1f}, {row['asked_on']} times asked on), a writer's longest silence beside a read {row['silence_ms']:.0f} ms, reads " +
          ", ".join(f"{n}: {sorted(v)[len(v) // 2]:.0f}" for n, v in row["reads"].items()) + " ms", flush=True)


def main():
    sys.path[:0] = [str(Path(__file__).resolve().parents[2])]
    import front.server as server
    out, bench = Path(os.environ.get("OUT", "/out")), Path(os.environ.get("BENCH", "/bench"))
    cfg, order = json.loads(Path(sys.argv[1]).read_text()), sys.argv[2].split(",")
    arms = {a.split("=", 1)[0]: [x.split("=", 1) for x in a.split("=", 1)[1].split("+") if x] for a in sys.argv[3:]}
    every, times, part_of = float(os.environ.get("EVERY", 3)), int(os.environ.get("TIMES", 10)), float(os.environ.get("CONTEXT", 1))        # (CONTEXT: a rehearsal's are shorter)
    if "CUDA_VISIBLE_DEVICES" in os.environ:        # (hold.sh has said which cards, and in which order)
        cfg.pop("gpu", None), cfg.pop("gpu_uuids", None)
    env = {**server.child_env(cfg), **{k: v for k, v in os.environ.items() if k.startswith("FNX_")}, "FNX_LAB_SET": "1"}         # (the script's settings over the profile's)
    r = random.Random(1224)
    engine = Engine([cfg["exe"], "--serve", *server.engine_args(cfg)], env, out / "engine.log")        # (as the front end starts it)
    engine.ready.wait()
    if engine.broken:
        raise SystemExit(engine.broken)
    # A conversation as the engine sees one: a first message, and a last one that begins behind `n` tokens. There it keeps the state, and the next prompt with the same beginning goes on from there
    turn = int(engine.info["turn"])
    # (the sessions' own marks of a message are taken out: at each the engine would cut a read, and keep the state of the last one and not of the place that all prompts share)
    a, b = ([x for x in tokens(bench / f"turns/{name}.bin") if x != turn] for name in "ab")
    of = dict(a=a, b=b)

    def talk(ids, n):
        return ids[:n // 50] + [turn] + ids[n // 50: n] + [turn]
    tail, plans = a[HELD:] + b[60_000:], {}
    for kind, sizes in PARTS.items():        # a prompt's new tokens: out of the sessions' text behind what they share, from another place each time, and the same ones in every phase
        plans[kind] = [n for n in sizes for _ in range(max(1, 3 * times // len(sizes)))]
        r.shuffle(plans[kind])
        plans[kind] = [(n, r.randrange(0, len(tail) - n)) for n in plans[kind]]
    texts = dict(held=talk(a, int(HELD * part_of)), tail=tail, writers=[(talk(of[which], int(n * part_of)) + b[95_000:95_040], b[100_000:]) for which, n in WRITERS])
    print(f"loaded; {3 * times} reads a part, one every {every:g} s", flush=True)
    for slot, ids in [*enumerate(t for t, _ in texts["writers"]), (3, texts["held"] + tail[:200])]:       # what the lanes hold before the first phase
        engine.ask(slot, ids, 2).over.wait()
    names = sorted({n for x in arms.values() for n, _ in x})
    def settle(name):
        have = dict(arms.get(name, []))
        for n in names:
            engine.set(n, have.get(n, os.environ.get(n, "")).replace(":", ","))
    order = [(name.split(":")[0], name.split(":")[1:] or ["long", "short"]) for name in order]
    settle("off")
    words = {kind: part(engine, "off", kind, texts, plan, every, None, out) for kind, plan in plans.items() if any(kind in kinds for _, kinds in order)}
    print(f"words a writer: {words}", flush=True)
    for name, kinds in order:
        settle(name)
        for kind in kinds:
            part(engine, name, kind, texts, plans[kind], every, words[kind], out)
    engine.say("QUIT")
    engine.p.wait(120)


if __name__ == "__main__":
    main()
