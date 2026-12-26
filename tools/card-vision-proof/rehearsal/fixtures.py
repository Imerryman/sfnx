"""Generate synthetic fixtures with the wire formats used by the bench."""
import hashlib
import json
import math
import random
import struct
import sys
from pathlib import Path

from PIL import Image, ImageDraw

build = Path(sys.argv[1])
model = build / "models/Q2_K_XL.gguf"
model.touch()
(build / "models/mmproj-F16.gguf").touch()
(build / "q2-profile.json").write_text(json.dumps({
    "args": ["--native", str(model), "--max-context", "262144", "--batch", "10"],
    "env": {"FNX_DS41_ADAPT": "1"},
}))
fixtures = build / "proof/fixtures"
for name in ("edits", "intervals", "rate-limiter", "toposort", "ttl-cache"):
    with (fixtures / f"{name}.lgr").open("wb") as file:
        file.write(struct.pack("<4sIi2iiif", b"LGR1", 64, 2, 0, 223, 1, 223, math.log(129280)))
        for token in range(64):
            file.write(struct.pack("<if", token, 0.0))
size = 65552
(fixtures / "long-agent.bin").write_bytes(
    struct.pack("<I6sIq", 6, b"tokens", 1, size) + struct.pack("<f", 223.0) * size
)

worker = build / "bin/sfnx"
(build / "proof/sass-audit.json").write_text(json.dumps({
    "same": True,
    "detail": "stand-in kernel identity",
    "engine_sha256": {"sfnx": hashlib.sha256(worker.read_bytes()).hexdigest()},
}))

red = Image.new("RGB", (84, 84), "white")
ImageDraw.Draw(red).rectangle((18, 18, 66, 66), fill="red")
red.resize((630, 476)).save(build / "pictures/red-square.png")
arrow = Image.new("RGB", (84, 84), "white")
ImageDraw.Draw(arrow).polygon(((14, 35), (49, 35), (49, 21), (73, 42), (49, 64), (49, 49), (14, 49)), fill="blue")
arrow.resize((630, 476)).save(build / "pictures/arrow.png")
screen = Image.frombytes("RGB", (512, 512), random.Random(1).randbytes(512 * 512 * 3))
screen.resize((1920, 1080), Image.Resampling.NEAREST).save(build / "pictures/screenshot.png")
row = struct.pack("<f", .25) * 5120
(build / "oracle/red-square.sve").write_bytes(struct.pack("<5i", 0x31455653, 194, 194, 1, 5120) + row * 194)
(build / "oracle/red-square.sve.pixels").write_bytes(struct.pack("<ii", 630, 476))
