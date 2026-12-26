#!/usr/bin/env bash
# Encoder-only work script for one bench hold, limit 110 seconds.
set -euo pipefail
cd "${PREFIX:?run under the bench hold}"
exec python3 -u - <<'PY'
import math
import os
import signal
import statistics
import struct
import subprocess
import threading
from array import array
from pathlib import Path

root = Path.cwd()
out = Path("/out")
cards = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
width = 5120
mean_limit, row_limit = 0.025, 0.08

def memory():
    data = subprocess.check_output(
        ["nvidia-smi", "--id", cards[2], "--query-gpu=memory.used",
         "--format=csv,noheader,nounits"], text=True, timeout=3)
    return int(data.strip())

def sve(path):
    with path.open("rb") as file:
        magic, rows, nx, ny, size = struct.unpack("<5i", file.read(20))
        values = array("f")
        values.frombytes(file.read())
    if (magic, nx, ny, size) != (0x31455653, rows, 1, width) or len(values) != rows * width:
        raise ValueError(f"malformed rows in {path.name}")
    return [values[i:i+width] for i in range(0, len(values), width)]

def encode(mode):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": cards[2]}
    env["LD_LIBRARY_PATH"] = f"{root}/lib/sm70:/usr/local/cuda/lib64"
    args = [str(root / "bin/sfnx-vision-ds41-sm70"), "--gpu", "--mmproj",
            str(root / "models/mmproj-F16.gguf"), "--flash-attn", mode]
    result = out / f"fa-{mode}-red.sve"
    screenshot = out / f"fa-{mode}-screen.sve"
    wire = (f"ENC {root / 'pictures/red-square.png'} {result}\n"
            f"ENC {root / 'pictures/screenshot.png'} {screenshot}\nQUIT\n")
    idle = memory()
    used = [idle]
    stopped = threading.Event()

    def sample():
        while not stopped.is_set():
            try:
                used.append(memory())
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            stopped.wait(0.15)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        with (out / f"fa-{mode}.log").open("w") as log:
            proc = subprocess.run(args, input=wire, text=True, stdout=subprocess.PIPE,
                                  stderr=log, timeout=42, env=env, check=True)
    finally:
        stopped.set()
        sampler.join()
    (out / f"fa-{mode}.out").write_text(proc.stdout)
    ready, red, screen = proc.stdout.splitlines()
    red, screen = red.split(), screen.split()
    if ready != "READY 5120" or red[:4] != ["OK","194","194","1"] or screen[:4] != ["OK","968","968","1"]:
        raise ValueError(f"FA {mode}: {proc.stdout.strip()}")
    if len(sve(screenshot)) != 968 or len(used) < 2:
        raise ValueError(f"FA {mode}: did not record the screenshot or memory samples")
    return sve(result), float(red[-1]), float(screen[-1]), max(used) - idle

def compare(mode, rows, reference, markers):
    if len(rows) != len(reference) or any(rows[i] != reference[i] for i in markers):
        raise ValueError(f"FA {mode}: learned delimiter rows differ")
    details = []
    for i, (actual, expected) in enumerate(zip(rows, reference)):
        actual_norm = math.sqrt(sum(v*v for v in actual))
        ref_norm = math.sqrt(sum(v*v for v in expected))
        difference = math.sqrt(sum((x-y)**2 for x, y in zip(actual, expected)))
        relative = difference / max(ref_norm, 1e-6)
        cosine = sum(x*y for x, y in zip(actual, expected)) / max(ref_norm * actual_norm, 1e-12)
        if not all(map(math.isfinite, (relative, cosine, difference))):
            raise ValueError(f"FA {mode}: non-finite row {i}")
        details.append((relative, i, difference, ref_norm, actual_norm, cosine))
    with (out / f"fa-{mode}-rows.tsv").open("w") as file:
        print("relative\trow\tabs_l2\treference_norm\tcard_norm\tcosine", file=file)
        for line in sorted(details, reverse=True):
            print(*line, file=file, sep="\t")
    worst = max(details)
    mean = statistics.mean(row[0] for row in details)
    _, row, difference, ref_norm, actual_norm, cosine = worst
    print(f"FA {mode} mean={mean:.6f}, max={worst[0]:.6f}, row={row}, abs_l2={difference:.6f}, "
          f"reference_norm={ref_norm:.6f}, card_norm={actual_norm:.6f}, cosine={cosine:.6f}")
    return mean <= mean_limit and worst[0] <= row_limit

def finish(line):
    print(line)
    with (out / "summary.txt").open("a") as file:
        print(line, file=file)

def main():
    if len(cards) != 8:
        raise ValueError("hold must supply eight cards in engine order")
    base = root / "oracle/red-square.sve"
    reference = sve(base)
    with base.with_suffix(".sve.pixels").open("rb") as file:
        canvas_w, canvas_h = struct.unpack("<ii", file.read(8))
    cols = math.ceil(canvas_w / 42)
    if len(reference) != math.ceil(canvas_h / 42) * (cols + 1) + 2:
        raise ValueError("official reference canvas and row count differ")
    markers = [0, *range(cols + 1, len(reference) - 1, cols + 1), len(reference) - 1]
    outcome = {}
    peak_off = None
    for mode in ("on", "off"):
        try:
            rows, red_ms, screen_ms, peak = encode(mode)
            outcome[mode] = compare(mode, rows, reference, markers)
            if mode == "off":
                peak_off = peak
            print(f"FA {mode} red-square={red_ms:g} ms, screenshot={screen_ms:g} ms, "
                  f"sampled worker peak={peak} MiB above idle")
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            outcome[mode] = None
            print(f"FA {mode} failed to complete: {error}")
    if outcome["on"] is None or outcome["off"] is not True:
        finish("FAIL card-2 precision check rc=1; see FA on/off logs and rows")
        return 1
    finish(f"PASS card-2 FA off meets the original row limits rc=0; FA on meets limits={outcome['on']}")
    if peak_off >= 2560:
        finish(f"FAIL card-2 sampled FA off memory rc=1; peak {peak_off} MiB with a 2560 MiB reserve")
        return 1
    finish(f"PASS card-2 sampled FA off memory rc=0; peak {peak_off} MiB with a 2560 MiB reserve")
    return 0

signal.alarm(105)
raise SystemExit(main())
PY
