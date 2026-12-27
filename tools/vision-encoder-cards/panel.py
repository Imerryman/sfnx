"""Q2 vision encoder row, latency and writer checks inside one bench hold."""
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
import signal
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import threading
import time
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path.cwd()
OUT = Path("/out")
ORACLE = ROOT / "vision-oracle"
WORKER = ROOT / "bin/sfnx-vision-ds41-sm70"
MMPROJ = ROOT / "models/mmproj-F16.gguf"
WIDTH = 5120


def report(line):
    print(line, flush=True)
    with (OUT / "summary.txt").open("a") as file:
        print(line, file=file)


def read_rows(path):
    with path.open("rb") as file:
        magic, count, nx, ny, width = struct.unpack("<5i", file.read(20))
        if (magic, nx, ny, width) != (0x31455653, count, 1, WIDTH) or not 4 <= count <= 1024:
            raise ValueError(f"{path.name}: invalid SVE header")
        values = np.fromfile(file, "<f4")
    if values.size != count * WIDTH or not np.isfinite(values).all():
        raise ValueError(f"{path.name}: incomplete or non-finite rows")
    return values.reshape(count, WIDTH)


def compare(actual, reference, markers):
    if actual.shape != reference.shape or not np.array_equal(actual[markers], reference[markers]):
        raise ValueError("row layout or learned delimiters differ")
    errors = np.linalg.norm(actual - reference, axis=1) / np.maximum(np.linalg.norm(reference, axis=1), 1e-6)
    return errors.mean(), errors.max()


def memory(card):
    raw = subprocess.check_output(
        ["nvidia-smi", "-i", card, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=3,
    )
    return int(raw.strip())


def oracle_panel():
    names = ("tiny", "odd", "tall", "wide", "flat", "screenshot", "plan", "side-by-side")
    card = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[2]
    env = os.environ | {"CUDA_VISIBLE_DEVICES": card, "LD_LIBRARY_PATH": f"{ROOT}/lib/sm70:/usr/local/cuda/lib64"}
    args = [str(WORKER), "--gpu", "--mmproj", str(MMPROJ), "--flash-attn", "off"]
    cases = names + ("screenshot", "screenshot")
    wire = "".join(f"ENC {ORACLE / (name + '.png')} {OUT / f'vision-{i}.sve'}\n"
                   for i, name in enumerate(cases))
    crops = [ORACLE / f"crop-{i}.png" for i in range(2)]
    wire += "".join(f"ENC {crop} {OUT / f'single-{i}.sve'}\n" for i, crop in enumerate(crops))
    wire += f"PAIR {crops[0]} {OUT / 'pair-0.sve'} {crops[1]} {OUT / 'pair-1.sve'}\nQUIT\n"
    idle = memory(card)
    samples = []
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            try:
                samples.append(memory(card))
            except (ValueError, subprocess.SubprocessError):
                pass
            stop.wait(.2)

    sampler = threading.Thread(target=sample)
    sampler.start()
    log = OUT / "oracle-worker.log"
    try:
        with log.open("w") as file:
            done = subprocess.run([*args, "--fused-attention", "--batch-crops"], input=wire, capture_output=False, stdout=subprocess.PIPE,
                                  text=True, stderr=file, env=env, check=True, timeout=80)
    finally:
        stop.set()
        sampler.join()
    if "using fused CUDA attention" not in log.read_text() or len(samples) < 2:
        raise ValueError("CUDA op or memory sampling was missing")
    ready, *lines, single0, single1, pair = done.stdout.splitlines()
    if ready != "READY 5120" or len(lines) != len(cases):
        raise ValueError(f"incomplete encoder reply {done.stdout!r}")
    screenshot_times = []
    okay = True
    for i, (name, line) in enumerate(zip(cases, lines, strict=True)):
        reply = line.split()
        if len(reply) != 5 or reply[0] != "OK":
            raise ValueError(f"{name}: {line}")
        markers = [int(row) for row in (ORACLE / f"{name}.official.markers").read_text().split()]
        actual = read_rows(OUT / f"vision-{i}.sve")
        reference = read_rows(ORACLE / f"{name}.official.sve")
        mean, worst = compare(actual, reference, markers)
        passed = mean <= .025 and worst <= .08
        okay &= passed
        ms = int(reply[-1])
        if name == "screenshot":
            screenshot_times.append(ms)
        report(f"{'PASS' if passed else 'FAIL'} {name} mean={mean:.5%} worst={worst:.5%} encode_ms={ms}")
    pair_tokens = pair.split()
    if pair_tokens[:3] != ["PAIR_OK", single0.split()[1], single1.split()[1]]:
        raise ValueError(f"crop batch failed: {pair}")
    for i in range(2):
        one = read_rows(OUT / f"single-{i}.sve")
        batched = read_rows(OUT / f"pair-{i}.sve")
        mean, worst = compare(batched, one, [0, -1])
        okay &= mean <= .025 and worst <= .08
        report(f"crop {i} paired_vs_single mean={mean:.5%} worst={worst:.5%}")
    report(f"crop pair_ms={pair_tokens[-1]} two_singles_ms={int(single0.split()[-1]) + int(single1.split()[-1])}")
    peak = max(samples) - idle
    median = statistics.median(screenshot_times)
    report(f"encoder screenshot_median_ms={median:g} reserved_mib=2560 sampled_peak_mib={peak}")
    return okay and median < 1000 and peak <= 2560


def image_part(path, marker):
    with Image.open(path) as image:
        pixels = image.convert("RGB")
    paint = ImageDraw.Draw(pixels)
    paint.text((24, 20), str(marker), fill="white", stroke_width=2, stroke_fill="black")
    data = io.BytesIO()
    pixels.save(data, format="PNG")
    encoded = base64.b64encode(data.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}


def stream(parts, tokens, first=None, stop=None):
    req = Request(os.environ["SERVER_URL"] + "/v1/chat/completions",
                  json.dumps({"messages": [{"role": "user", "content": parts}], "stream": True,
                              "reasoning_effort": "none", "temperature": 0, "max_tokens": tokens}).encode(),
                  {"Content-Type": "application/json"})
    start = time.monotonic()
    times = []
    finished = False
    with urlopen(req, timeout=75) as response:
        header = time.monotonic() - start
        for line in response:
            if line.rstrip() == b"data: [DONE]":
                finished = True
                break
            if not line.startswith(b"data: "):
                continue
            for choice in json.loads(line[6:]).get("choices", ()):
                delta = choice.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content"):
                    times.append(time.monotonic())
                    if first is not None:
                        first.set()
                    if stop is not None and stop.is_set():
                        finished = True
                        break
            if finished:
                break
    if not times or not finished:
        raise ValueError("incomplete stream")
    return header, times[0] - start, time.monotonic() - start, times


def served_panel(arm):
    prompt = {"type": "text", "text": "Briefly identify the kind of diagram in each picture, in order."}
    writer = ("List 400 distinct common garden plant names, one per line. "
              "Keep listing plants until the answer limit. Start with 'writer {}' and then list names.")
    for count in (3, 7):
        for number_writing in (0, 4):
            parts = [image_part(ORACLE / ("screenshot.png" if n % 2 else "plan.png"),
                                f"{arm}-{count}-{number_writing}-{n}") for n in range(count)]
            with ThreadPoolExecutor(max_workers=5) as pool:
                began = [threading.Event() for _ in range(number_writing)]
                stop = threading.Event()
                writers = [pool.submit(stream, writer.format(i), 1600, first=event, stop=stop)
                           for i, event in enumerate(began)]
                try:
                    for event in began:
                        if not event.wait(12):
                            raise ValueError("writer did not start")
                    header, first, total, times = stream([*parts, prompt], 64)
                finally:
                    stop.set()
                for i, future in enumerate(writers):
                    _, _, _, stamps = future.result()
                    if stamps[0] >= times[0] or stamps[-1] <= times[0]:
                        raise ValueError(f"writer {i} did not overlap the picture prefill")
                    gap = max(b - a for a, b in zip(stamps, stamps[1:]))
                    rate = (len(stamps) - 1) / (stamps[-1] - stamps[0])
                    report(f"{arm} pictures={count} writer={i} output_chunks_s={rate:.1f} longest_pause_s={gap:.3f}")
            report(f"PASS {arm} pictures={count} writers={number_writing} header_s={header:.3f} first_s={first:.3f} total_s={total:.3f}")


def configure(arm):
    fused = arm == "fused"
    cfg = json.loads((ROOT / "q2-profile.json").read_text())
    cfg["args"] += ["--native", os.environ["MODEL"], "--vision"]
    cfg["env"].update(CUDA_VISIBLE_DEVICES=os.environ["CUDA_VISIBLE_DEVICES"],
                      FNX_DS41_VISION_RESERVE_MIB="2560", FNX_DS41_VISION_DRAFTS="1",
                      FNX_DS41_VISION_BULK="1", FNX_DS41_VISION_RESUME_BULK="1")
    cfg.pop("gpu", None)
    cfg.pop("gpu_uuids", None)
    cfg.update(exe=str(ROOT / "bin/sfnx"), tokenizer=str(ROOT / "data/tokenizer-ds41"), cwd=str(ROOT),
               host="127.0.0.1", port=8097, log=str(OUT / f"{arm}.engine.log"),
               vision={"exe": str(WORKER), "mmproj": str(MMPROJ), "model": os.environ["MODEL"],
                       "gpu": True, "flash_attn": "off", "fused_attention": fused,
                       "overlap_encode": fused, "batch_crops": fused})
    path = OUT / f"{arm}.json"
    path.write_text(json.dumps(cfg, indent=2))
    return path


def serve(arm):
    config = configure(arm)
    base = "http://127.0.0.1:8097"
    command = [sys.executable, "front/server.py", "--engine", "sfnx", "--config", str(config),
               "--no-api-key", "--host", "127.0.0.1"]
    with (OUT / f"{arm}.server.log").open("w") as log, subprocess.Popen(
        command, stdout=log, stderr=subprocess.STDOUT,
    ) as server:
        try:
            deadline = time.monotonic() + 160
            while time.monotonic() < deadline and server.poll() is None:
                try:
                    with urlopen(base + "/health", timeout=2) as response:
                        if json.load(response).get("loaded"):
                            break
                except (OSError, ValueError):
                    pass
                time.sleep(.5)
            else:
                raise RuntimeError(f"{arm}: service failed to become ready")
            os.environ["SERVER_URL"] = base
            served_panel(arm)
            report(f"VERDICT SERVED-{arm} PASS")
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGTERM)
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    task, *args = sys.argv[1:]
    if task == "oracle":
        passed = oracle_panel()
        report(f"VERDICT ORACLE {'PASS' if passed else 'FAIL'}")
        sys.exit(0 if passed else 1)
    if task == "served":
        serve(*args)
    else:
        sys.exit(f"unknown panel {task}")
