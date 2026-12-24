#!/usr/bin/env python3
"""Bare served benchmark; coordinator's six-card window only. Never loads CUDA in this driver.

python3 tools/served_decode_smoke.py ref/code1.bin -- bin/sfnx_f4 --serve --native ...
Run in the window's existing capped container. The caller starts sfnx_stage_f2 for 4+2.
Emits JSONL with every-lane-in and overall decode rates and each slot's greedy tokens.
"""
import json
import math
import struct
import subprocess
import sys
import time

split = sys.argv.index("--")
raw = open(sys.argv[1], "rb").read()
name_len, = struct.unpack_from("<I", raw)
if name_len != 6 or raw[4:10] != b"tokens":
    raise ValueError("prompt: expected tokens record")
rank, count = struct.unpack_from("<Iq", raw, 10)
if rank != 1 or not 0 < count <= 1048576 or len(raw) != 22 + 4 * count:
    raise ValueError("prompt: invalid shape or payload length")
values = struct.unpack_from("<" + "f" * count, raw, 22)
if any(not math.isfinite(v) or v < 0 or v != int(v) for v in values):
    raise ValueError("prompt: invalid token")
ids = [int(v) for v in values]
prompt = ",".join(map(str, ids))
p = subprocess.Popen(sys.argv[split + 1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)


def send(line):
    p.stdin.write(line + "\n")
    p.stdin.flush()


def take():
    line = p.stdout.readline()
    if not line:
        raise RuntimeError(f"engine exited: {p.poll()}")
    if line.startswith("ERR"):
        raise RuntimeError(line)
    return line.split()


try:
    while take()[0] != "INFO":
        pass
    for streams in (2, 4, 6):
        for slot in range(streams):
            send(f"BGEN {slot} 1024 temperature=0 seed=42 {prompt}")
        admitted, done = set(), set()
        tokens = [[] for _ in range(streams)]
        start = None
        active_tokens = 0
        first_done = None
        every_rate = None
        deadline = time.monotonic() + 600
        for step in range(1000000):
            if time.monotonic() > deadline:
                raise RuntimeError("served run exceeded 600 s")
            words = take()
            now = time.monotonic()
            if words[0] == "BADM":
                if words[2] != "1":
                    raise RuntimeError("request ended during admission")
                admitted.add(int(words[1]))
                if len(admitted) == streams:
                    if done:
                        raise RuntimeError("a stream finished before all admissions")
                    start = now
            elif words[0] == "BT":
                tokens[int(words[1])].append(int(words[2]))
                if start is not None:
                    active_tokens += 1
            elif words[0] == "BDONE":
                done.add(int(words[1]))
                if first_done is None:
                    if start is None:
                        raise RuntimeError("a stream finished before all admissions")
                    first_done = now
                    every_rate = active_tokens / (now - start)
                if len(done) == streams:
                    print(json.dumps(dict(streams=streams, every_tok_s=every_rate,
                                          overall_tok_s=active_tokens / (now - start), tokens=tokens)), flush=True)
                    break
        else:
            raise RuntimeError("served run exceeded protocol step limit")
    send("QUIT")
    if p.wait(timeout=60):
        raise RuntimeError("engine failed on shutdown")
finally:
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
