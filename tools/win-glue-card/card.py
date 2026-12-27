"""The card check of FNX_DS41_WIN_GLUE: eight cards, one load, the switch off and on by turns. See README.md for what it asks and the rule, which was written before any run.

card.py ENGINE PROFILE WORDS OUT   (WORDS: make_words.py's file. BUILD: the folder the engine starts in)"""
import json
import math
import os
import queue
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

CASES = {"2": (2, 300), "4": (4, 300), "6": (6, 300), "4-read": (4, 450)}   # writers, and the words of each that are given
READS = (300, 1100)      # new tokens of the two prompts beside the four
PAIRS, LEAST_PAIRS = 5, 4
FREE_WORDS = 160
LOAD_S, LAST_ROUND_S = 230, 440   # for the load; no new round later than so long after the start
SWITCH = "FNX_DS41_WIN_GLUE"
T95 = {3: 3.182, 4: 2.776}       # two-sided 95%, by degrees of freedom
GAIN, NO_LOSS, READ_LOSS, SCATTER = -1.0, 0.5, 5.0, 1.5   # per cent; README.md


def key(ids):
    h = 0xcbf29ce484222325
    for t in ids:
        for b in int(t).to_bytes(4, "little"):
            h = ((h ^ b) * 0x100000001b3) & 0xffffffffffffffff
    return f"{h:016x}"


class Engine:
    def __init__(self, command, env, cwd, log):
        self.log = open(log, "w", buffering=1)
        self.p = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd, env=env, text=True)
        self.lines, self.windows, self.number = queue.Queue(), [], 0

        def out():
            for line in self.p.stdout:
                self.lines.put((time.monotonic(), line.rstrip()))
            self.lines.put((time.monotonic(), None))

        def err():
            for line in self.p.stderr:
                if line.startswith("LABW "):
                    self.windows.append([float(x) for x in line.split()[1:]])
                self.log.write(line)
        for t in (out, err):
            threading.Thread(target=t, daemon=True).start()

    def say(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def take(self, until):
        try:
            at, line = self.lines.get(timeout=max(0.0, until - time.monotonic()))
        except queue.Empty:
            raise RuntimeError("the engine said nothing in time") from None
        if line is None or line.startswith("ERR"):
            raise RuntimeError(f"the engine: {line}")
        return at, line

    def lab(self, line, limit=10):
        self.say(line)
        until = time.monotonic() + limit
        while True:
            fields = self.take(until)[1].split()
            if fields and fields[0] == line.split()[0]:
                return int(fields[1])

    def ask(self, slot, words, ids, seed):
        self.number += 1
        self.say(f"BGEN {slot} {words} temperature=1.0 top_p=1.0 seed={seed} ckpt=0 number={self.number} " + ",".join(map(str, ids)))
        return self.number

    def close(self):
        try:
            self.say("QUIT")
            self.p.wait(6)
        except (OSError, subprocess.TimeoutExpired):
            self.p.kill()
            self.p.wait()


def together(engine, prompts, words, reads=(), limit=30):
    """All prompts at once, a slot each, and beside them, once all write, the reads one behind the other in the next slot. -> every slot's words and when each came, the drafts, the reads' ms"""
    slot_of, got, ends, begun, took = {}, {}, {}, None, []
    del engine.windows[:]
    for slot, ids in enumerate(prompts):
        slot_of[engine.ask(slot, words, ids, 700 + slot)] = slot
        got[slot] = []
    left, reading, until = list(reads), None, time.monotonic() + limit
    while len(ends) < len(prompts) or reading or (begun and left):
        at, line = engine.take(until)
        number = re.search(r" #(\d+)$", line)
        kind, fields = line.split()[0] if line else "", line.split()
        if kind not in ("T", "BT", "BDONE") or not number:
            continue
        number = int(number[1])
        if reading and number == reading[0]:
            if kind != "BDONE" and reading[2] is None:
                reading[2] = at
            if kind == "BDONE":
                took.append(1e3 * ((reading[2] or at) - reading[1]))
                reading = None
        elif number in slot_of:
            slot = slot_of[number]
            if kind == "BDONE":
                ends[slot] = [fields[3], *map(int, fields[5:8])]
            else:
                got[slot].append((at, int(fields[1 if kind == "T" else 2])))
        if begun is None and all(len(g) >= 8 for g in got.values()):
            begun = at
        if begun and left and not reading:
            if ends:
                raise RuntimeError("a writer was through before the reads were")
            reading = [engine.ask(len(prompts), 1, left[0], 7), time.monotonic(), None]
            left.pop(0)
    if any(len(got[s]) != words and ends[s][0] != "stop" for s in got):
        raise RuntimeError("a writer has another number of words than it was asked for")
    start, end = (max(g[7][0] for g in got.values()), min(g[-1][0] for g in got.values())) if begun else (0, 0)   # (free words may end at once)
    wrote = sum(start < at <= end for g in got.values() for at, _ in g)
    gaps = [b[5] - a[6] for a, b in zip(engine.windows, engine.windows[1:]) if b[0] == a[0] + 1 and 0 < b[5] - a[6] < 15]
    return dict(ids=[[t for _, t in g] for g in got.values()], ends=[ends[s] for s in sorted(ends)], ms_a_word=1e3 * (end - start) / wrote if wrote else math.nan, wrote=wrote,
                span_s=end - start, reads_ms=took, gap_ms=statistics.median(gaps) if gaps else None, windows=len(engine.windows))


def change(rows, field):
    """On against off, pair by pair, in per cent: the mean and half of its 95% interval"""
    d = [100 * math.log(p["on"][field] / p["off"][field]) for p in rows]
    return statistics.mean(d), T95[len(d) - 1] * statistics.stdev(d) / math.sqrt(len(d))


def verdict(same, repeat_same, twice, pairs):
    """-> PASS, FAIL or INCONCLUSIVE, and the lines behind it"""
    said, bad, unsure = [], [], []
    if not repeat_same:
        unsure.append("off alone did not write the same words twice")
    elif not same:
        bad.append("other words with the switch on")
    said.append(f"free words at fixed seeds: off again {'the same' if repeat_same else 'OTHERS'}, on {'the same' if same else 'OTHERS'}")
    said.append(f"best words asked for twice: {twice} rows, the same bits")
    if twice < 200:
        unsure.append("too few rows were asked for twice")
    for case in CASES:
        rows = pairs.get(case, [])[:PAIRS]
        if len(rows) < LEAST_PAIRS:
            unsure.append(f"{case}: {len(rows)} pairs of {LEAST_PAIRS}")
            continue
        mean, half = change(rows, "ms_a_word")
        off = [p["off"]["ms_a_word"] for p in rows]
        scatter = 100 * statistics.stdev(off) / statistics.mean(off)
        gaps = [statistics.median(p[a]["gap_ms"] or math.nan for p in rows) for a in ("off", "on")]
        said.append(f"{case} writers: {statistics.mean(off):.3f} ms a word off, {statistics.mean(p['on']['ms_a_word'] for p in rows):.3f} on: {mean:+.2f}% +- {half:.2f} ({len(rows)} pairs, off scatters {scatter:.2f}%); "
                    f"last stage's gap {gaps[0]:.2f} -> {gaps[1]:.2f} ms")
        if scatter > SCATTER:
            unsure.append(f"{case}: off scatters by {scatter:.2f}%")
        if case in ("4", "6"):
            if mean + half >= 0 and mean <= GAIN:
                unsure.append(f"{case}: the gain is within the scatter")
            elif mean > GAIN:
                bad.append(f"{case}: {mean:+.2f}%, {GAIN}% was asked")
        elif mean > NO_LOSS:
            bad.append(f"{case}: {mean:+.2f}% longer")
        if case == "4-read":
            reads = [{a: {"r": sum(p[a]["reads_ms"])} for a in ("off", "on")} for p in rows]
            rmean, rhalf = change(reads, "r")
            said.append(f"the two reads beside four writers: {statistics.mean(r['off']['r'] for r in reads):.0f} ms off, {statistics.mean(r['on']['r'] for r in reads):.0f} on: {rmean:+.2f}% +- {rhalf:.2f}")
            if rmean > READ_LOSS:
                bad.append(f"the reads take {rmean:+.2f}% longer")
    word = "FAIL" if bad else "INCONCLUSIVE" if unsure else "PASS"
    return word, said + [f"{word}: {x}" for x in bad + unsure]


def run(engine, words, out):
    began = time.monotonic()
    until = began + LOAD_S
    while engine.take(until)[1].split()[:1] != ["INFO"]:
        pass
    print(f"loaded in {time.monotonic() - began:.0f} s", flush=True)
    engine.lab("LABHOLD")
    record = open(out / "passes.jsonl", "w", buffering=1)

    def arm(on):
        engine.lab(f"LABSET {SWITCH} {int(on)}")

    # 1. The same words? Short prompts go through windows, so that nothing of them hangs on what else is on the cards
    free = {}
    for n in (4, 6):
        for name, on in (("off", 0), ("on", 1), ("again", 0)):
            arm(on)
            free[n, name] = together(engine, words["short"][:n], FREE_WORDS, reads=())["ids"]
    same = all(free[n, "off"] == free[n, "on"] for n in (4, 6))
    repeat_same = all(free[n, "off"] == free[n, "again"] for n in (4, 6))
    # 2. The same bits? Every window's best words once more, the old way
    engine.lab("LABSET FNX_LAB_TOP_TWICE 1")
    arm(1)
    together(engine, words["short"][:4], FREE_WORDS)
    twice = engine.lab("LABSET FNX_LAB_TOP_TWICE 0")
    print(f"free words: {'same' if same else 'OTHER'}, off again {'same' if repeat_same else 'OTHER'}; {twice} rows twice", flush=True)
    # 3. The time, with the words given
    given = {}
    for case, (n, count) in CASES.items():
        for w in words["writers"][:n]:
            given[key([*w["prompt"], 1000 + count])] = w["words"][:count]
    prompts = {case: [[*w["prompt"], 1000 + count] for w in words["writers"][:n]] for case, (n, count) in CASES.items()}   # (a prompt has one reply)

    def reads(k):   # a token of its own in front: none of it is there already
        return [[0, 2000 + 10 * k + i, *words["read"][: n - 2]] for i, n in enumerate(READS)]
    for k in range(2 * PAIRS + 1):
        for r in reads(k):
            given[key(r)] = [1000]
    path = out / "replies.txt"
    path.write_text("".join(f"{k} {len(v)} length {','.join(map(str, v))}\n" for k, v in given.items()))
    engine.lab(f"LABGIVE {path}")
    pairs, count = {c: [] for c in CASES}, 0
    for k in range(PAIRS + 1):   # (the first round is not counted: the graphs, and what the cards' caches hold)
        if k and time.monotonic() - began > LAST_ROUND_S:
            print(f"no time for round {k}", flush=True)
            break
        for case in CASES:
            pair = {}
            for on in ((1,) if not k else (0, 1) if k % 2 else (1, 0)):
                arm(on)
                beside = reads(0 if not k else 2 * k - 1 + on) if case == "4-read" else ()
                got = together(engine, prompts[case], CASES[case][1], beside)
                got.pop("ids")
                pair["on" if on else "off"] = got
                record.write(json.dumps(dict(round=k, case=case, on=on, **got)) + "\n")
            if k:
                pairs[case].append(pair)
        count = k
    path.unlink()   # (somebody's words)
    word, said = verdict(same, repeat_same, twice, pairs)
    text = "\n".join([*said, f"{count} rounds, {time.monotonic() - began:.0f} s with the load", f"WIN GLUE {word}"])
    (out / "result.txt").write_text(text + "\n")
    print(text, flush=True)
    return word


def main():
    exe, profile, words, out = sys.argv[1], json.loads(Path(sys.argv[2]).read_text()), json.loads(Path(sys.argv[3]).read_text()), Path(sys.argv[4])
    env = {**os.environ, **profile["env"], "FNX_BLOCK_CONF": "0.6", "FNX_DS41_VISION_DRAFTS": "1", "FNX_DS41_VISION_BULK": "1", "FNX_DS41_VISION_RESUME_BULK": "1", "FNX_DS41_VISION_RESERVE_MIB": "2560",
           "FNX_DS41_BUSY": "1", "FNX_BATCH_FIXED": "5", SWITCH: "0", "LD_LIBRARY_PATH": ":".join(profile["lib_dirs"])}   # (as it is served; _FIXED: which drafts a window takes must not hang on the clock here)
    args = [a for a in profile["args"] if a != "--vision"]
    engine = Engine([exe, "--serve", *args, "--vision"], env, os.environ.get("BUILD", "."), out / "engine.log")
    try:
        return {"PASS": 0, "FAIL": 1}.get(run(engine, words, out), 3)
    finally:
        engine.close()


if __name__ == "__main__":
    sys.exit(main())
