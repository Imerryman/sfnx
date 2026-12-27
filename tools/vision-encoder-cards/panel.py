"""Q2 vision encoder row, latency and writer checks inside one bench hold."""
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
import signal
from pathlib import Path
import re
import shlex
import statistics
import struct
import subprocess
import sys
import threading
from dataclasses import dataclass
import time
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from front.server import load_tokenizer

ROOT = Path.cwd()
OUT = Path(os.environ.get("VISION_CARD_OUT", "/out"))
ORACLE = ROOT / "vision-oracle"
WORKER = ROOT / "bin/sfnx-vision-ds41-sm70"
MMPROJ = ROOT / "models/mmproj-F16.gguf"
WIDTH = 5120
ROW_MEAN = .025
ROW_WORST = .08
MEAN_RATIO = 1.5
RESERVE_MIB = 2560
WRITER_PAUSE_S = .35
WRITER_RATE_RATIO = .8
SCREENSHOT_MS = 1000

PICTURES = ("tiny", "odd", "tall", "wide", "flat", "screenshot", "plan", "side-by-side")
CROPS = ("crop-0", "crop-1")
WORKER_START_FAILED = 70


class WorkerStartError(RuntimeError):
    pass


def worker_exit(code):
    signum = -code if code < 0 else code - 128
    try:
        return signal.Signals(signum).name
    except ValueError:
        return f"exit {code}"


def worker_ready(output):
    if isinstance(output, bytes):
        output = output.decode(errors="replace")
    return bool(output and output.splitlines()[0] == "READY 5120")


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
    return errors


def verdict(check, passed, detail=""):
    report(f"VERDICT {check} {'PASS' if passed else 'FAIL'}" + (f" {detail}" if detail else ""))


def memory(card):
    raw = subprocess.check_output(
        ["nvidia-smi", "-i", card, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=3,
    )
    return int(raw.strip())


def run_worker(arm):
    card = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[2]
    env = os.environ | {"CUDA_VISIBLE_DEVICES": card}
    args = [str(WORKER), "--gpu", "--mmproj", str(MMPROJ), "--flash-attn", "off", "--batch-crops"]
    if arm == "fused":
        args += ["--fused-attention"]
    cases = PICTURES + ("screenshot",) * 2
    paths = [OUT / f"{arm}-{i}.sve" for i in range(len(cases))]
    singles = [OUT / f"{arm}-{crop}-single.sve" for crop in CROPS]
    paired = [OUT / f"{arm}-{crop}-pair.sve" for crop in CROPS]
    wire = "".join(f"ENC {ORACLE / (name + '.png')} {path}\n"
                   for name, path in zip((*cases, *CROPS), (*paths, *singles), strict=True))
    arguments = " ".join(f"{ORACLE / (name + '.png')} {path}" for name, path in zip(CROPS, paired, strict=True))
    wire += f"PAIR {arguments}\nQUIT\n"

    samples = []
    stop = threading.Event()
    idle = memory(card)

    def sample():
        while not stop.is_set():
            try:
                samples.append(memory(card))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            stop.wait(.2)

    sampler = threading.Thread(target=sample)
    sampler.start()
    log = OUT / f"{arm}.oracle-worker.log"
    try:
        with log.open("w") as file:
            done = subprocess.run(args, input=wire, stdout=subprocess.PIPE, text=True, stderr=file,
                                  env=env, timeout=65)
        if not worker_ready(done.stdout):
            detail = worker_exit(done.returncode) if done.returncode else done.stdout.strip() or "no READY"
            raise WorkerStartError(detail)
        done.check_returncode()
    except subprocess.TimeoutExpired as error:
        if not worker_ready(error.stdout):
            raise WorkerStartError("timed out waiting for READY") from error
        raise
    except OSError as error:
        raise WorkerStartError(str(error)) from error
    finally:
        stop.set()
        sampler.join()
    actual_fused = "using fused CUDA attention" in log.read_text()
    ready, *lines, single0, single1, pair = done.stdout.splitlines()
    if ready != "READY 5120" or len(lines) != len(cases):
        raise ValueError(f"incomplete {arm} worker reply {done.stdout!r}")
    return cases, paths, lines, singles, paired, (single0, single1, pair), actual_fused, samples, idle


def measure_rows(arm, cases, paths, lines, actual_fused):
    distances = []
    passed = actual_fused == (arm == "fused")
    for i, (name, path, line) in enumerate(zip(cases, paths, lines, strict=True)):
        reply = line.split()
        if len(reply) != 5 or reply[0] != "OK":
            raise ValueError(f"{arm}/{name}: {line}")
        if i >= len(PICTURES):
            continue
        markers = [int(row) for row in (ORACLE / f"{name}.official.markers").read_text().split()]
        errors = compare(read_rows(path), read_rows(ORACLE / f"{name}.official.sve"), markers)
        distances.append(errors)
        good = errors.mean() <= ROW_MEAN and errors.max() <= ROW_WORST
        passed &= good
        report(f"{arm}/{name} rows={'PASS' if good else 'FAIL'} mean={errors.mean():.5%} "
               f"worst={errors.max():.5%} encode_ms={reply[-1]}")
    return passed, np.concatenate(distances).mean()


def measure_pair(arm, singles, paired, replies):
    first, second, pair = (line.split() for line in replies)
    if first[:1] != ["OK"] or second[:1] != ["OK"] or pair[:3] != ["PAIR_OK", first[1], second[1]]:
        raise ValueError(f"{arm} crop batch failed: {replies}")
    passed = True
    for i, (one, batch) in enumerate(zip(singles, paired, strict=True)):
        one = read_rows(one)
        errors = compare(read_rows(batch), one, [0, len(one) - 1])
        passed &= errors.mean() <= ROW_MEAN and errors.max() <= ROW_WORST
        report(f"{arm} crop={i} paired_vs_single mean={errors.mean():.5%} worst={errors.max():.5%}")
    report(f"{arm} crop_pair_ms={pair[-1]} two_singles_ms={int(first[-1]) + int(second[-1])}")
    return passed


def oracle_panel():
    row_summary = {}
    for arm in ("exact", "fused"):
        try:
            cases, paths, lines, singles, pairs, replies, actual_fused, samples, idle = run_worker(arm)
        except WorkerStartError:
            raise
        except Exception as error:
            for check in ("ROWS", "PAIR", "MEMORY", "SPEED"):
                verdict(f"{check}-{arm}", False, str(error))
            continue
        peak = max(samples, default=idle) - idle
        verdict(f"MEMORY-{arm}", len(samples) >= 2 and 0 < peak <= RESERVE_MIB, f"peak_mib={peak}")
        try:
            verdict(f"PAIR-{arm}", measure_pair(arm, singles, pairs, replies))
        except Exception as error:
            verdict(f"PAIR-{arm}", False, str(error))
        try:
            times = [line.split() for name, line in zip(cases, lines, strict=True) if name == "screenshot"]
            if len(times) != 3 or any(len(row) != 5 or row[0] != "OK" for row in times):
                raise ValueError("missing warmed screenshot timing")
            ms = statistics.median(int(row[-1]) for row in times)
            verdict(f"SPEED-{arm}", arm == "exact" or ms < SCREENSHOT_MS, f"screenshot_median_ms={ms:g}")
        except Exception as error:
            verdict(f"SPEED-{arm}", False, str(error))
        try:
            okay, mean = measure_rows(arm, cases, paths, lines, actual_fused)
            row_summary[arm] = okay, mean
            verdict(f"ROWS-{arm}", okay, f"pooled_mean={mean:.5%}")
        except Exception as error:
            verdict(f"ROWS-{arm}", False, str(error))
    if len(row_summary) == 2:
        exact_ok, exact = row_summary["exact"]
        fused_ok, fused = row_summary["fused"]
        verdict("ROWS", exact_ok and fused_ok and fused <= MEAN_RATIO * exact,
                f"exact={exact:.5%} fused={fused:.5%} limit={MEAN_RATIO * exact:.5%}")
    else:
        verdict("ROWS", False, "incomplete row comparison")


def image_part(path, marker):
    with Image.open(path) as image:
        pixels = image.convert("RGB")
    width, height = pixels.size
    font = ImageFont.load_default(size=min(width, height) // 5)
    paint = ImageDraw.Draw(pixels)
    paint.rectangle((0, 0, width, height // 3), fill="white")
    paint.text((width // 2, height // 6), str(marker), anchor="mm", fill="black", font=font)
    data = io.BytesIO()
    pixels.save(data, format="PNG")
    encoded = base64.b64encode(data.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}


@dataclass
class Reply:
    start: float
    header: float
    end: float
    chunks: list[tuple[float, str]]

    @property
    def content(self):
        return "".join(text for _, text in self.chunks)

    @property
    def first(self):
        return self.chunks[0][0]


def stream(parts, tokens, first=None, stop=None, *, on_header=None, timeout=75):
    req = Request(os.environ["SERVER_URL"] + "/v1/chat/completions",
                  json.dumps({"messages": [{"role": "user", "content": parts}], "stream": True,
                              "reasoning_effort": "none", "temperature": 0, "max_tokens": tokens}).encode(),
                  {"Content-Type": "application/json"})
    start = time.monotonic()
    chunks = []
    finished = False
    with urlopen(req, timeout=timeout) as response:
        header = time.monotonic()
        if on_header is not None:
            on_header()
        for line in response:
            if line.rstrip() == b"data: [DONE]":
                finished = True
                break
            if not line.startswith(b"data: "):
                continue
            for choice in json.loads(line[6:]).get("choices", ()):
                content = choice.get("delta", {}).get("content")
                if content:
                    chunks.append((time.monotonic(), content))
                    if first is not None:
                        first.set()
                    if stop is not None and stop.is_set():
                        finished = True
                        break
            if finished:
                break
    if not chunks or not finished:
        raise ValueError("incomplete stream")
    return Reply(start, header, time.monotonic(), chunks)


def markers_match(content, expected):
    return [int(marker) for marker in re.findall(r"\b[0-9]+\b", content)] == list(expected)


def writer_stats(reply, tokenizer, start, end):
    inside = [(stamp, text) for stamp, text in reply.chunks if start <= stamp <= end]
    if not reply.first <= start < end <= reply.chunks[-1][0]:
        raise ValueError("writer did not span the timed interval")
    times = [stamp for stamp, _ in inside]
    times = [start, *times, end]
    gap = max(b - a for a, b in zip(times, times[1:]))
    ids = tokenizer.encode("".join(text for _, text in inside), parse_special=False)
    return len(ids) / (end - start), gap


def beside(parts=None, *, on_header=None):
    writer = ("Start your reply with WRITER-{}. Then output 600 short, distinct garden sentences, one per line. "
              "Keep writing until the limit. Skip any introduction or conclusion.")
    events = [threading.Event() for _ in range(4)]
    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=4) as pool:
        writers = [pool.submit(stream, writer.format(i), 4096, first=event, stop=stop) for i, event in enumerate(events)]
        try:
            if not all(event.wait(12) for event in events):
                raise ValueError("a writer did not start")
            start = time.monotonic()
            if parts is None:
                time.sleep(6)
                reply = None
                end = time.monotonic()
            else:
                reply = stream(parts, 64, on_header=on_header)
                end = reply.first
        finally:
            stop.set()
        return reply, start, end, [future.result() for future in writers]


def overlap_probe(arm, parts, extra, expected):
    wire = OUT / f"{arm}.encoder-wire.txt"

    def singles():
        return sum(line.startswith("OK ") for line in wire.read_text().splitlines())

    with ThreadPoolExecutor(max_workers=1) as pool:
        second = None
        previous = None

        def launch():
            nonlocal second, previous
            try:
                previous = singles()
            except OSError:
                pass
            second = pool.submit(stream, extra, 64, timeout=20)

        result = beside(parts, on_header=launch)
        primary = result[0]
        if second is not None:
            try:
                reply = second.result()
                cold = previous is not None and singles() == previous + 1
                concurrent = primary.header <= reply.start < reply.header < primary.chunks[-1][0]
                verdict(f"OVERLAP-{arm}", cold and concurrent and markers_match(reply.content, expected),
                        f"cold={cold} concurrent={concurrent} second_header_s={reply.header - primary.header:.3f} "
                        f"first_last_token_s={primary.chunks[-1][0] - primary.header:.3f} answer={reply.content[:100]!r}")
            except Exception as error:
                verdict(f"OVERLAP-{arm}", False, str(error))
    return result


def writer_check(arm, count, i, writer, reply, tokenizer, control_rate):
    encode_rate, _ = writer_stats(writer, tokenizer, reply.start, reply.header)
    read_rate, _ = writer_stats(writer, tokenizer, reply.header, reply.first)
    _, pause = writer_stats(writer, tokenizer, reply.start, reply.first)
    floor = WRITER_RATE_RATIO * control_rate
    okay = pause <= WRITER_PAUSE_S and encode_rate >= floor and f"WRITER-{i}" in writer.content[:40]
    report(f"{arm} pictures={count} writer={i} {'PASS' if okay else 'FAIL'} "
           f"encode_tok_s={encode_rate:.1f} encode_floor_tok_s={floor:.1f} read_tok_s={read_rate:.1f} "
           f"longest_pause_s={pause:.3f}")
    return okay


def served_full(arm, prompt):
    tokenizer = load_tokenizer(ROOT / "data/tokenizer-ds41")
    _, start, end, control = beside()
    rates = [writer_stats(reply, tokenizer, start, end)[0] for reply in control]
    passed = True
    for count in (3, 7):
        for number_writing in (0, 4):
            expected = [47, 83, 29, 64, 95, 36, 71][:count]
            if number_writing:
                expected = [21, 69, 52, 78, 43, 96, 84][:count]
            if count == 3:
                expected = ([18, 25, 37] if number_writing == 0 else [48, 55, 62])
            parts = [image_part(ORACLE / ("screenshot.png" if i % 2 else "plan.png"), value)
                     for i, value in enumerate(expected)]
            if number_writing:
                if count == 7:
                    marker = 74
                    extra = [image_part(ORACLE / "crop-0.png", marker), prompt]
                    reply, _, _, writers = overlap_probe(arm, [*parts, prompt], extra, (marker,))
                else:
                    reply, _, _, writers = beside([*parts, prompt])
                for i, writer in enumerate(writers):
                    passed &= writer_check(arm, count, i, writer, reply, tokenizer, rates[i])
            else:
                reply = stream([*parts, prompt], 64)
            okay = markers_match(reply.content, expected)
            passed &= okay
            report(f"{arm} pictures={count} writers={number_writing} {'PASS' if okay else 'FAIL'} "
                   f"header_s={reply.header - reply.start:.3f} first_s={reply.first - reply.start:.3f} "
                   f"total_s={reply.end - reply.start:.3f} answer={reply.content[:100]!r}")
    return passed


def served_panel(arm):
    prompt = {"type": "text", "text": "Copy the large two-digit number from each image. "
                                     "Return only the numbers, separated by commas, in the order of the images."}
    try:
        passed = served_full(arm, prompt)
        if arm == "fused":
            used_fused = "using fused CUDA attention" in (OUT / f"{arm}.engine.log").read_text()
            verdict("FUSED-served", used_fused)
            passed &= used_fused
        verdict(f"SERVED-{arm}", passed)
    except Exception as error:
        verdict(f"SERVED-{arm}", False, str(error))
    expected = (56, 92)
    crops = [image_part(ORACLE / f"{crop}.png", value) for crop, value in zip(CROPS, expected, strict=True)]
    reply = stream([*crops, prompt], 64)
    transcript = (OUT / f"{arm}.encoder-wire.txt").read_text()
    paired = any(line.startswith("PAIR_OK ") for line in transcript.splitlines())
    verdict(f"CROPS-{arm}", paired and markers_match(reply.content, expected),
            f"paired={paired} answer={reply.content[:100]!r}")


def configure(arm):
    fused = arm == "fused"
    cfg = json.loads((ROOT / "q2-profile.json").read_text())
    cfg["args"][cfg["args"].index("--native") + 1] = os.environ["MODEL"]
    cfg["args"].append("--vision")
    cfg["env"].update(CUDA_VISIBLE_DEVICES=os.environ["CUDA_VISIBLE_DEVICES"],
                      FNX_DS41_VISION_RESERVE_MIB="2560", FNX_DS41_VISION_DRAFTS="1",
                      FNX_DS41_VISION_BULK="1", FNX_DS41_VISION_RESUME_BULK="1")
    cfg.pop("gpu", None)
    cfg.pop("gpu_uuids", None)
    proxy = OUT / f"{arm}.encoder.sh"
    status = OUT / f"{arm}.encoder-exit.txt"
    status.unlink(missing_ok=True)
    proxy.write_text("#!/usr/bin/env bash\nset -o pipefail\n" +
                     f'{shlex.quote(str(WORKER))} "$@" | tee {shlex.quote(str(OUT / f"{arm}.encoder-wire.txt"))}\n' +
                     'code=${PIPESTATUS[0]}\n' +
                     f'printf "%s\\n" "$code" > {shlex.quote(str(status))}\nexit "$code"\n')
    proxy.chmod(0o700)
    cfg.update(exe=str(ROOT / "bin/sfnx"), tokenizer=str(ROOT / "data/tokenizer-ds41"), cwd=str(ROOT),
               host="127.0.0.1", port=8097, log=str(OUT / f"{arm}.engine.log"),
               vision={"exe": str(proxy), "mmproj": str(MMPROJ), "model": os.environ["MODEL"],
                       "gpu": True, "flash_attn": "off", "fused_attention": fused,
                       "overlap_encode": True, "batch_crops": True})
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
            deadline = time.monotonic() + 200
            status = OUT / f"{arm}.encoder-exit.txt"
            wire = OUT / f"{arm}.encoder-wire.txt"
            while time.monotonic() < deadline and server.poll() is None:
                code = status.read_text().strip() if status.is_file() else ""
                if code.isdigit():
                    raise WorkerStartError(worker_exit(int(code)))
                try:
                    with urlopen(base + "/health", timeout=2) as response:
                        if json.load(response).get("loaded") and wire.is_file() and worker_ready(wire.read_text()):
                            break
                except (OSError, ValueError):
                    pass
                time.sleep(.5)
            else:
                code = status.read_text().strip() if status.is_file() else ""
                if code.isdigit():
                    raise WorkerStartError(worker_exit(int(code)))
                raise RuntimeError(f"{arm}: service failed to become ready")
            os.environ["SERVER_URL"] = base
            served_panel(arm)
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGTERM)
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    task, *args = sys.argv[1:]
    try:
        if task == "oracle":
            oracle_panel()
        elif task == "served":
            serve(*args)
        else:
            sys.exit(f"unknown panel {task}")
    except WorkerStartError as error:
        report(f"FAIL worker did not start: {error}")
        sys.exit(WORKER_START_FAILED)
    except Exception as error:
        report(f"ERROR {task} {' '.join(args)}: {error}")
        sys.exit(1)
