#!/usr/bin/env python3
"""CPU-only responses in the encoder, solo and numbered batch wire formats."""
from pathlib import Path
import os
import re
import struct
import sys
from threading import Lock, Thread
from time import sleep

from front.server import load_tokenizer

if "vision-ds41" in Path(sys.argv[0]).name:
    print("READY 5120", flush=True)
    for line in sys.stdin:
        if line.strip() == "QUIT":
            break
        _, source, target = line.split()
        if not Path(source).is_file():
            raise ValueError(source)
        n = 968 if "screenshot" in source else 194
        Path(target).write_bytes(struct.pack("<5i", 0x31455653, n, n, 1, 5120) + bytes(n * 5120 * 4))
        print(f"OK {n} {n} 1 2", flush=True)
    sys.exit()

tok = load_tokenizer(Path.cwd() / "data/tokenizer-ds41")
lock = Lock()
mode = 0
trace = stop = nospec = False
pos, read_to, parked = 0, 0, 0
live_ring = expected_ring = parked_ring = ()
fixed = int(os.environ.get("FNX_BATCH_FIXED", "-1"))
threads = []

def say(line, lane=None):
    with lock:
        print(line if lane is None else f"{line} #{lane+1}", flush=True)


def stream(lane, ids, pictured, mode):
    say(f"DONE 0 12 1.0 0.0 length 0 0 0", lane)
    say(f"BADM {lane} 1", lane)
    sleep(.18)
    for i in range(0, len(ids), 10):
        for token in ids[i:i+10]:
            say(f"BT {lane} {token}", lane)
        sleep(.012)
    count = 100 if pictured and mode else 0
    say(f"VDBATCH {lane} {count} {count//2} {count//10} 0 0 0", lane)
    say(f"BDONE {lane} {len(ids)} length 20.0 {count//2} {count} 25", lane)


if os.environ.get("FNX_DS41_VISION_DRAFTS") == "1":
    print("sfnx: FNX_DS41_VISION_DRAFTS=1, picture drafts enabled", file=sys.stderr, flush=True)
say("INFO batch_slots=10 numbers=1")
say("READY 262144 stop")
for line in sys.stdin:
    verb, *args = line.split()
    if verb == "QUIT":
        break
    if verb == "SCORE":
        name, forced, greedy, _ = args
        steps = int(forced) + int(greedy)
        into = Path(os.environ["SFNX_PROOF_DIR"])
        with (into / f"{name}.f32").open("wb") as logits:
            logits.truncate(steps * 129280 * 4)
            if into.name == "candidate" and Path("proof/bad-A").exists():
                logits.write(b"x")
        say(f"SCORED {name} {steps} " + ",".join(["223"] * int(greedy)))
    elif verb == "PROOFPLAN":
        into = Path(os.environ["SFNX_PROOF_DIR"])
        (into / "placement.txt").write_text("0 0 64\n" * 8 + "1" * 384 + "\n" +
                                            ("0" * 384 + "\n") * 39)
        say("PROOFPLAN OK")
    elif verb == "VDPOINT":
        say(f"VDPOINT {pos} {read_to}")
    elif verb == "VDPLAN":
        say("VDPLAN 999")
    elif verb == "VDPARK":
        assert pos > 1024
        say(f"VDPARK {pos}")
        parked, pos = pos, 0
        expected_ring = live_ring
        parked_ring = () if mode and Path("proof/lost-ring").exists() else live_ring
        live_ring = ()
    elif verb.startswith("VD"):
        if verb in ("VDMODE", "VDRESET"):
            pos, read_to, parked = 0, 0, 0
            live_ring = expected_ring = parked_ring = ()
        if verb == "VDRESTORE":
            assert not expected_ring
        if verb == "VDNOSPEC":
            nospec = bool(int(args[0]))
        if verb == "VDFIXED":
            fixed = int(args[0])
        if verb == "VDMODE":
            mode = int(args[0])
        if verb == "VDTRACE":
            trace = bool(int(args[0]))
        if verb == "VDSTOPNEXT":
            stop = True
        say(f"{verb} OK")
    else:
        batch = verb.startswith("B")
        n = int(args[1 if batch else 0])
        prompt = list(map(int, args[-1].split(",")))
        kept = max(pos, parked)
        if parked:
            live_ring, parked_ring, parked = parked_ring, (), 0
            if live_ring != expected_ring:
                say("ERR DSpark: ring changed across picture restore")
                continue
            expected_ring = ()
        if stop:
            stop = False
            pos, read_to = 4096, len(prompt) - 1
            say(f"PP {pos} {len(prompt)}")
            if trace:
                say("VDSOLO 0 0 0 0 0 0")
            say(f"DONE 0 {pos} 1.0 0.0 cancel 0 0 0")
            continue
        picture = verb.endswith("I")
        suffix = tok.decode(prompt[-140:])
        marker = re.findall(r"\bLane(?:Alpha|Bravo|Charlie|Delta|Echo|Foxtrot|Golf|Hotel)\b", suffix)
        wrong = batch and picture and not mode and int(args[0]) == 6 and Path("proof/bad-off").exists()
        words = (marker[-1] + " " if marker else "") + ("blue. " if wrong else "red right 42. ")
        output = tok.encode(words + "iris, daylily, orchid, lupin. " * 200)[:n]
        if batch:
            assert fixed == (0 if n == 64 else -1), (n, fixed)
            thread = Thread(target=stream, args=(int(args[0]), output, picture, mode))
            threads.append(thread)
            thread.start()
            continue
        pos, read_to = len(prompt), 0
        live_ring = tuple(prompt[-128:])
        count = 150 if n == 200 and not nospec and (not picture or mode) else 0
        lookup = 12 if count else 0
        if not picture and not nospec and n == 200:
            output[150] = (output[150] + 1) % 129280
        for i, token in enumerate(output):
            if trace:
                wide_control = not picture and nospec and i == 150 and Path("proof/wide-control").exists()
                say(f"VDGAP {token} {(token+1)%129280} {0.11 if wide_control else 0.05}")
            say(f"T {token}")
        if trace:
            say(f"VDSOLO {count} {count//2} {count//10} {lookup} {lookup//3} {lookup//6}")
        say(f"DONE {n} {len(prompt)} 1.0 1.0 length {count//2+lookup//3} {count+lookup} {kept}")
for thread in threads:
    thread.join()
