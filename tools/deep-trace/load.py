"""Record synthetic replies, replay the same replies and time window controls."""
import argparse
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

CASES = {"1": (1, False), "2": (2, False), "4": (4, False), "4-read": (4, True)}
TOPICS = (
    "Implement a bounded FIFO queue with tests in Python.",
    "Explain the trade-offs between merge sort and heapsort.",
    "Implement a streaming CSV reader in Rust and explain the error states.",
    "Review a hypothetical cache with a sliding TTL. Discuss races and fixes.",
    "Summarize the fictional orchard inventory.",
)


def prompts(build):
    sys.path.insert(0, str(build / "front/vendor"))
    from strata_tokenizer import Tokenizer

    data = build / "data/tokenizer-ds41"
    def read(name):
        return json.loads((data / name).read_text())
    vocabulary = read("vocab.json")
    tokens = sorted(vocabulary, key=vocabulary.__getitem__)
    merges = [line for line in (data / "merges.txt").read_text().splitlines()
              if line and not line.startswith("#version")]
    encoder = Tokenizer(tokens, merges, read("token_type.json"), pre=read("tokenizer.json")["pre"])

    def encode(text):
        return encoder.encode("<｜begin▁of▁sentence｜><｜User｜>" + text +
                              "<｜Assistant｜><think>", parse_special=True)
    result = {}
    for case, (writers, read_side) in CASES.items():
        result[case] = {
            slot: encode(f"Practice task {case}, example {slot}. Work through the edge cases "
                         f"in detail and then give a complete answer. {TOPICS[slot]}")
            for slot in range(writers)
        }
        if read_side:
            # The engine leaves the final prompt row for the first generated token.
            read_ids = encode(TOPICS[4] + " " + " ".join(
                f"Lot {i} has {7 + i % 11} apples and {3 + i % 5} pears."
                for i in range(50)))
            suffix = encoder.encode("<｜Assistant｜><think>", parse_special=True)
            result[case][4] = read_ids[:191 - len(suffix)] + suffix
    return result


def key(ids):
    value = 0xcbf29ce484222325
    for token in ids:
        for byte in token.to_bytes(4, "little"):
            value = ((value ^ byte) * 0x100000001b3) & 0xffffffffffffffff
    return f"{value:016x}"


class Engine:
    def __init__(self, command, env, cwd, log):
        self.log = log.open("w", buffering=1)
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, cwd=cwd, env=env, text=True)
        self.lines = queue.Queue()
        self.phase_closed = threading.Event()
        self.windows = defaultdict(list)
        self.reads = []

        def output():
            for line in self.process.stdout:
                self.lines.put(line.rstrip())
            self.lines.put(None)

        def diagnostic():
            phase = None
            for line in self.process.stderr:
                if line.startswith("DTPH DTBEGIN "):
                    phase = line.split()[2]
                elif line.startswith("DTPH DTEND"):
                    phase = None
                    self.phase_closed.set()
                if line.startswith("DTW ") and phase:
                    self.windows[phase].append(list(map(float, line.split()[1:])))
                if " admitted: prompt " in line:
                    self.reads.append(line.strip())
                self.log.write(line)

        self.threads = [threading.Thread(target=target, daemon=True) for target in (output, diagnostic)]
        for thread in self.threads:
            thread.start()

    def close(self):
        if self.process.poll() is None:
            try:
                self.send("QUIT")
                self.process.wait(timeout=4)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait()
        for thread in self.threads:
            thread.join(timeout=2)
        self.log.close()

    def send(self, line):
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()

    def take(self, deadline):
        try:
            line = self.lines.get(timeout=max(0, deadline - time.monotonic()))
        except queue.Empty as error:
            raise RuntimeError("engine protocol deadline") from error
        if line is None or line.startswith("ERR"):
            raise RuntimeError(f"engine protocol failed: {line}")
        return line

    def wait_for(self, expected, limit=8):
        deadline = time.monotonic() + limit
        while time.monotonic() < deadline:
            if self.take(deadline).split()[0] == expected:
                return
        raise RuntimeError(f"missing {expected}")


def turn(engine, case, ids, phase, capture_ms=0):
    writers, read_side = CASES[case]
    issued, first, end, tokens, done = {}, {}, {}, defaultdict(list), {}
    number_to_slot = {}
    begin = time.monotonic()
    deadline = begin + 13
    active = False
    read_line = len(engine.reads)

    def send(slot):
        number = slot + 100
        number_to_slot[number] = slot
        issued[slot] = time.monotonic()
        limit = 112 if slot < 4 else 12
        prompt = ",".join(map(str, ids[slot]))
        engine.send(f"BGEN {slot} {limit} temperature=0.85 top_p=0.95 seed={712 + slot} ckpt=0 number={number} {prompt}")

    def measure():
        engine.phase_closed.clear()
        if capture_ms:
            engine.send(f"DTCAP {capture_ms}")
        engine.send(f"DTBEGIN {phase}")
        if read_side:
            send(4)

    for slot in range(writers):
        send(slot)
    ends, drafts = {}, {}
    while len(ends) < len(ids):
        line = engine.take(deadline)
        fields = line.split()
        if not fields:
            continue
        kind = fields[0]
        if kind in ("T", "BT", "DONE", "BDONE", "BADM"):
            request = re.search(r" #(\d+)$", line)
            if not request or int(request[1]) not in number_to_slot:
                raise RuntimeError(f"unmatched engine response: {line}")
            slot = number_to_slot[int(request[1])]
        if kind in ("T", "BT"):
            first.setdefault(slot, time.monotonic())
            tokens[slot].append(int(fields[1 if kind == "T" else 2]))
        if kind == "DONE":
            done[slot] = fields
        if kind == "BADM" and fields[2] == "0":
            ends[slot] = done[slot][5]
            end[slot] = time.monotonic()
        if kind == "BDONE":
            ends[slot] = fields[3]
            drafts[slot] = list(map(int, fields[5:8]))
            end[slot] = time.monotonic()
            if slot < writers and not active:
                raise RuntimeError("writer finished before all writers were decoding")
        if not active and all(len(tokens[slot]) >= 12 for slot in range(writers)):
            active = True
            measure()
        if read_side and 4 not in first and any(slot in ends for slot in range(writers)):
            raise RuntimeError("writer finished before the read produced a token")

    engine.send("DTEND")
    engine.wait_for("DTEND")
    if not engine.phase_closed.wait(timeout=2):
        raise RuntimeError("missing engine timing delimiter")
    if not active or any(not tokens[s] or ends[s] not in ("length", "stop") for s in ids):
        raise RuntimeError(f"incomplete work for {phase}: {ends}")
    admissions = engine.reads[read_line:]
    if read_side and not any(re.search(r"slot 4 .*prompt 191 = 0 reused \+ 191 read", row) for row in admissions):
        raise RuntimeError(f"read case did not take the 190-row path: {admissions}")
    work = {str(slot): [ends[slot], tokens[slot]] for slot in ids}
    return {"case": case, "phase": phase, "seconds": max(end.values()) - begin,
            "first_s": {str(s): first[s] - issued[s] for s in ids},
            "windows": engine.windows[phase], "work": work, "drafts": drafts,
            "words": {str(slot): len(tokens[slot]) for slot in ids}}


def run(mode, engine, workloads, out):
    engine.wait_for("INFO", limit=242)
    replies = out / "replies.txt"
    if mode == "graph":
        with replies.open("x") as file:
            for case, ids in workloads.items():
                recording = turn(engine, case, ids, f"record-{case}")
                for slot, prompt in ids.items():
                    end, words = recording["work"][str(slot)]
                    print(key(prompt), len(words), end, ",".join(map(str, words)), file=file)
    engine.send("DTREPLAY")
    engine.wait_for("DTREPLAY")
    cases = workloads if mode == "graph" else {"4-read": workloads["4-read"]}
    with (out / f"{mode}.jsonl").open("x", buffering=1) as report:
        for case, ids in cases.items():
            controls = {}
            phases = [("before", 0), ("capture", 1800 if mode == "graph" else 1000), ("after", 0)]
            if mode == "node":
                phases.insert(0, ("warm", 0))
            for phase, cap in phases:
                row = turn(engine, case, ids, f"{phase}-{case}", cap)
                prior = controls.setdefault("work", row["work"])
                if row["work"] != prior:
                    raise RuntimeError(f"recorded work did not replay in {phase}-{case}")
                row.pop("work")
                print(json.dumps(row), file=report)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("graph", "node"))
    cli.add_argument("--out", type=Path, default=Path("/trace"))
    cli.add_argument("--build", type=Path, default=Path("/opt/sfnx-ds41-opus"))
    cli.add_argument("--engine", type=Path, default=Path("/kit/bin/sfnx-trace"))
    args = cli.parse_args()
    profile = json.loads((args.build / "serve/sfnx-ds41-8card-q2-10.json").read_text())
    env = dict(os.environ, **profile["env"])
    env.update(FNX_BLOCK_CONF="0.6", FNX_DS41_VISION_DRAFTS="1", FNX_DS41_VISION_BULK="1",
               FNX_DS41_VISION_RESUME_BULK="1", FNX_DS41_VISION_RESERVE_MIB="2560", FNX_DS41_BUSY="1", FNX_BATCH_TRACE="1",
               SFNX_DEEP_TRACE_LAB="1", LD_LIBRARY_PATH=":".join(profile["lib_dirs"]))
    workloads = prompts(args.build)
    (args.out / "synthetic-prompts.json").write_text(json.dumps(workloads))
    engine = Engine([str(args.engine), "--serve", *profile["args"], "--vision"],
                    env, args.build, args.out / f"{args.mode}.engine.log")
    try:
        run(args.mode, engine, workloads, args.out)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
