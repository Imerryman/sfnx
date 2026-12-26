#!/usr/bin/env python3
import csv
import json
import os
from pathlib import Path
import re
import struct
import sys
import threading
import time

role = Path(sys.argv[0]).name
if "vision-ds41" in role:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from PIL import Image
    from front.image_input import deepseek_rows

    print("READY 5120", flush=True)
    for line in sys.stdin:
        if line.strip() == "QUIT":
            break
        _, image, filename = line.split()
        with Image.open(image) as source:
            n = deepseek_rows(*source.size, 1024)
        fake_bad = "--flash-attn" in sys.argv and sys.argv[sys.argv.index("--flash-attn") + 1] == "on"
        row = struct.pack("<f", .25) * 5120
        raw = bytearray(row * n)
        if fake_bad and n == 194:
            raw[110 * len(row):(111 * len(row))] = struct.pack("<f", .375) * 5120
        Path(filename).write_bytes(struct.pack("<5i", 0x31455653, n, n, 1, 5120) + raw)
        print(f"OK {n} {n} 1 100.0", flush=True)
    sys.exit(0)

from front.server import load_tokenizer
tokenizer = load_tokenizer(Path.cwd() / "data/tokenizer-ds41")
arm = os.environ.get("SFNX_PROOF_ARM", "")
trace = os.environ.get("CUPTI_TRACE_OUT")
outdir = Path(os.environ.get("SFNX_PROOF_DIR", "/out"))
lock = threading.Lock()

def say(line):
    with lock:
        print(line, flush=True)

def finish(slot, tokens):
    for token in tokens[1:]:
        time.sleep(.04)
        say(f"BT {slot} {token}")
    say(f"BDONE {slot} {len(tokens)-1} length 35.0 0 0 1")

say("INFO engine=sfnx version=0.2 turn=128803 batch_slots=10 slot_cache=1 solo=0")
say("READY 262144 stop")
for line in sys.stdin:
    command = line.split()
    verb = command[0]
    if verb == "QUIT":
        break
    if verb in ("STOP", "BSTOP", "BYIELD", "BGONE"):
        continue
    if verb == "PROOFPLAN":
        sizes = [26,26,10,10,26,26,10,10] if arm != "vision-rebalanced" else [26,26,9,11,26,26,10,10]
        starts = [0,26,52,62,0,26,52,62] if arm != "vision-rebalanced" else [0,26,52,61,0,26,52,62]
        plan = [f"{i} {32*starts[i]} {32*(starts[i]+width)}" for i,width in enumerate(sizes)]
        (outdir / "placement.txt").write_text("\n".join(plan + ["01"*192]*40) + "\n")
        say("PROOFPLAN OK")
        continue
    if verb == "SCORE":
        _, name, forced, new, csv_ids = command
        from pathlib import Path
        assert len(csv_ids.split(",")) > int(forced)
        with (outdir / (name + ".f32")).open("wb") as file:
            file.truncate(129280 * (int(forced) + int(new)) * 4)
        say(f"SCORED {name} {int(forced)+int(new)} " + ",".join(["223"] * int(new)))
        continue
    assert verb in ("GEN","GENI","BGEN","BGENI"), command[:3]
    ids = list(map(int, command[-1].split(",")))
    text = tokenizer.decode(ids[-220:])
    mark = re.findall(r"VProof[0-7]End", text)
    word = "red" if "color is the square" in text else "right" if "way does the arrow" in text else "blue"
    answer = (mark[-1] + " " if mark else "") + word + " daisy, orchid, iris, peony, tulip, carnation, jasmine, aster, camellia."
    picked = tokenizer.encode(answer, parse_special=False)
    if verb.startswith("B"):
        slot = command[1]
        say(f"T {picked[0]}")
        say(f"DONE 1 {len(ids)} 1.0 1.0 length 0 0 0")
        say(f"BADM {slot} 1")
        threading.Thread(target=finish, args=(slot,picked), daemon=True).start()
    else:
        for token in picked:
            say(f"T {token}")
        say(f"DONE {len(picked)} {len(ids)} 1.0 1.0 length 0 0 0")
    if trace:
        with open(trace + ".fake.csv", "a") as f:
            csv.writer(f).writerow([0, time.time_ns(), time.time_ns(), 11, "fake"])
