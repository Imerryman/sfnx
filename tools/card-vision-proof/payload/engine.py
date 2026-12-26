#!/usr/bin/env python3
"""Drive the test-only protocol, then hand its loaded engine to the front end."""
import json
import os
from pathlib import Path
import queue
import struct
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
OUT = Path("/out")
LONG_PROMPT = 65536
LONG_FORCED = 16

def reference(path):
    with path.open("rb") as file:
        magic, k, n = struct.unpack("<4sIi", file.read(12))
        if magic != b"LGR1" or k != 64 or n < 1:
            raise ValueError(f"invalid reference {path.name}")
        prompt = list(struct.unpack(f"<{n}i", file.read(4*n)))
        (steps,) = struct.unpack("<i", file.read(4))
        if steps < 1:
            raise ValueError(f"empty continuation in {path.name}")
        record = struct.Struct("<if" + "if" * k)
        distributions = []
        for _ in range(steps):
            row = record.unpack(file.read(record.size))
            distributions.append((row[0], row[1], row[2::2], row[3::2]))
        if file.read(1):
            raise ValueError(f"trailing data in {path.name}")
    return prompt, distributions

def agent(path):
    with path.open("rb") as file:
        (size,) = struct.unpack("<I", file.read(4))
        if file.read(size) != b"tokens":
            raise ValueError("long agent corpus is not a prompt record")
        kind, size = struct.unpack("<Iq", file.read(12))
        used = LONG_PROMPT + LONG_FORCED
        if kind != 1 or size < used:
            raise ValueError(f"long agent corpus needs at least {used} tokens")
        ids = [int(v) for v in struct.unpack(f"<{used}f", file.read(used * 4))]
    return ids[:LONG_PROMPT], ids[LONG_PROMPT:]

def probes(corpus):
    for name in ("edits", "intervals", "rate-limiter", "toposort", "ttl-cache"):
        prompt, distributions = reference(HERE / "fixtures" / f"{name}.lgr")
        yield name, prompt, [row[0] for row in distributions], 16, [row[2][0] for row in distributions]
    if corpus == "full":
        prompt, forced = agent(HERE / "fixtures/long-agent.bin")
        yield "long-agent", prompt, forced, 24, []
    if corpus == "short":
        report_a = [0, 128803, 6366, 128804, 128822, 23166, 1031, 3, 1730, 588]
        report_b = [0, 128803, 23166, 128804, 128822, 19923, 3, 1730, 588]
        for suffix, ids in (("sglang", report_a), ("vllm", report_b)):
            for mode, prompt in (("bos", ids), ("space", [223, *ids[1:]]), ("bare", ids[1:])):
                yield f"short-{suffix}-{mode}", prompt, [], 1, []
        yield "short-bos-only", [0], [], 1, []

def drive(args, arm, exe, corpus, relay):
    into = OUT / arm
    into.mkdir(exist_ok=True)
    env = {**os.environ, "SFNX_PROOF_DIR": str(into)}
    log = into / "engine.stderr"
    with log.open("w") as errors, subprocess.Popen([str(exe), *args], stdin=subprocess.PIPE,
             stdout=subprocess.PIPE, stderr=errors, text=True, bufsize=1, env=env) as child:
        output = queue.Queue()

        def read_output():
            for line in child.stdout:
                output.put(line.rstrip("\n"))
            output.put(None)

        def said(timeout):
            line = output.get(timeout=timeout)
            if line is None:
                raise RuntimeError(f"{arm}: engine closed its output, see {log.name}")
            return line

        def send(line):
            child.stdin.write(line + "\n")
            child.stdin.flush()

        threading.Thread(target=read_output, daemon=True).start()
        try:
            started = time.monotonic()
            info = []
            while True:
                line = said(max(1, 175 - (time.monotonic() - started)))
                if line.startswith("READY "):
                    ready = line
                    break
                if line.startswith("ERR "):
                    raise RuntimeError(line)
                info.append(line)
            print(f"{arm}: {ready} in {time.monotonic() - started:.1f}s", file=sys.stderr, flush=True)
            send("PROOFPLAN")
            if said(10) != "PROOFPLAN OK":
                raise RuntimeError(f"{arm}: no residency record")
            results = {}
            def score(name, prompt, forced, n, top):
                began = time.monotonic()
                csv = ",".join(map(str, [*prompt, *forced]))
                send(f"SCORE {name} {len(forced)} {n} {csv}")
                reply = said(34 if name == "long-agent" else 25).split()
                if len(reply) != 4 or reply[:2] != ["SCORED", name] or int(reply[2]) != len(forced) + n:
                    raise RuntimeError(f"{arm}: invalid score reply {reply}")
                greedy = list(map(int, reply[3].split(",")))
                if len(greedy) != n:
                    raise RuntimeError(f"{arm}: incomplete greedy reply {name}")
                results[name] = {"prompt": len(prompt), "force": forced, "reference_top": top, "greedy": greedy}
                print(f"{arm}: {name}, {len(prompt)} prompt rows and {len(forced)} forced rows "
                      f"in {time.monotonic() - began:.2f}s", file=sys.stderr, flush=True)

            for probe in probes(corpus):
                score(*probe)
            (into / "results.json").write_text(json.dumps(results))
            if relay:
                for line in (*info, ready):
                    print(line, flush=True)

                def forward_input():
                    try:
                        for line in sys.stdin:
                            child.stdin.write(line)
                            child.stdin.flush()
                    finally:
                        child.stdin.close()

                threading.Thread(target=forward_input, daemon=True).start()
                while (line := output.get()) is not None:
                    print(line, flush=True)
            else:
                send("QUIT")
            if child.wait(timeout=10):
                raise RuntimeError(f"{arm} failed, see {log.name}")
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    child.kill()

if __name__ == "__main__":
    drive(sys.argv[1:], os.environ["SFNX_PROOF_ARM"], Path(os.environ["SFNX_PROOF_ENGINE"]),
          os.environ.get("SFNX_PROOF_CORPUS", "full"), relay=True)
