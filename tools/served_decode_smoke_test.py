#!/usr/bin/env python3
"""CPU protocol-double check for the coordinator's bare served smoke driver."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

Path("out").mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(prefix="served-smoke-", dir="out") as tmp:
    path = Path(tmp)
    fake = path / "engine.py"
    fake.write_text('''import sys
print("INFO engine=double", flush=True)
print("READY 262144 stop", flush=True)
for streams in (2, 4, 6):
    for slot in range(streams):
        words = input().split()
        assert words[:3] == ["BGEN", str(slot), "1024"]
        assert words[-1] == "10,20,30"
        print("T 40")
        print("DONE 1 3 0 0 length 0 0 0")
        print(f"BADM {slot} 1", flush=True)
    for _ in range(5):
        for slot in range(streams):
            print(f"BT {slot} {50+slot}")
    for slot in range(streams):
        print(f"BDONE {slot} 6 length 1 0 0 5", flush=True)
assert input() == "QUIT"
''')
    prompt = path / "prompt.bin"
    prompt.write_bytes(struct.pack("<I6sIq3f", 6, b"tokens", 1, 3, 10., 20., 30.))
    cmd = [sys.executable, "tools/served_decode_smoke.py", str(prompt), "--", sys.executable, str(fake)]
    run = subprocess.run(cmd, text=True, capture_output=True, timeout=30, check=True)
    records = [json.loads(line) for line in run.stdout.splitlines()]
    assert [r["streams"] for r in records] == [2, 4, 6]
    for r in records:
        assert r["every_tok_s"] > 0 and r["overall_tok_s"] > 0
        assert r["tokens"] == [[50 + slot] * 5 for slot in range(r["streams"])]
    prompt.write_bytes(prompt.read_bytes()[:-1])
    bad = subprocess.run(cmd, text=True, capture_output=True, timeout=30)
    assert bad.returncode != 0 and "invalid shape or payload length" in bad.stderr
print("served_decode_smoke_test: token-record input, 2/4/6 streams, token traces, rates, QUIT and truncated prompt: ok")
