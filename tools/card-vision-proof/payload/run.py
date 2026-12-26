#!/usr/bin/env python3
"""One locked run for matched-residency text and the ten-lane mixed workload."""
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np

import engine

B = Path.cwd()
OUT = Path("/out")
ARMS = ("old-matched", "new-matched", "vision-rebalanced")
MODEL = "vision-q2-proof"
RESERVE = "2560"
REHEARSAL = os.environ.get("REHEARSAL") == "1"
PROOF_SECONDS = 880
END = time.monotonic() + PROOF_SECONDS
V = 129280
KL_LIMIT, FIRST_MIN, NLL_DELTA_LIMIT = 0.005, 0.95, 0.005
PAUSE_LIMIT = 1.0
TEXT_SECONDS, MIXED_SECONDS = 20, 180
failed = False

def require(ok, why):
    if not ok:
        raise ValueError(why)

def check(name, run):
    global failed
    try:
        line = f"PASS {name} rc=0 {run()}"
    except Exception as error:
        line = f"FAIL {name} rc=1 {error}"
        failed = True
    print(line, flush=True)
    with (OUT / "summary.txt").open("a") as summary:
        print(line, file=summary)

def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

def code_audit():
    audit = json.loads((B / "proof/sass-audit.json").read_text())
    for name, digest in audit["engine_sha256"].items():
        require(sha(B / "bin" / name) == digest, f"SASS audit is for another {name}")
    require(audit["same"], audit["detail"])
    return audit["detail"]

def env_for(profile, arm):
    env = {key: os.environ[key] for key in ("PATH", "HOME", "LANG", "PYTHONPATH",
           "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "REHEARSAL") if key in os.environ}
    env.update({key: str(value) for key, value in profile["env"].items()})
    env.update(FNX_DECODE_TIMING="1", FNX_DS41_VISION_RESERVE_MIB=RESERVE,
               SFNX_PROOF_ARM=arm, TMPDIR=str(OUT), PYTHONUNBUFFERED="1",
               LD_LIBRARY_PATH=f"{B}/lib/sm70:/usr/local/cuda/lib64")
    if arm in ARMS[:2]:
        env["FNX_DS41_ADAPT"] = "0"
    if arm == "new-matched":
        env["SFNX_PROOF_LEGACY_WIDTHS"] = "1"
    return env

def matched_profile(profile, arm):
    args = [*profile["args"]]
    if arm != "old-matched":
        args.append("--vision")
    env = env_for(profile, arm)
    if REHEARSAL:
        env["SFNX_PROOF_CORPUS"] = "full" if arm != ARMS[2] else "short"
    return args, env

def matched_arm(profile, arm):
    args, raw_env = matched_profile(profile, arm)
    # The instrumented executable inherits just the settings used for this arm.
    previous = dict(os.environ)
    try:
        os.environ.clear()
        os.environ.update(raw_env)
        which = "baseline" if arm == ARMS[0] else "joint"
        engine.drive(["--serve", *args], arm, B / "bin" / f"sfnx-{which}-proof", "full", False)
    finally:
        os.environ.clear()
        os.environ.update(previous)
    return "five forced texts and a 65,536-token agent conversation prefix scored"

def results(arm):
    return json.loads((OUT / arm / "results.json").read_bytes())

def bit_parity():
    a, b = (OUT / mark for mark in ARMS[:2])
    require((a / "placement.txt").read_bytes() == (b / "placement.txt").read_bytes(),
            "matched controls have different FF widths or resident expert IDs")
    left, right = map(results, ARMS[:2])
    require(left == right and len(left) == 6, "greedy tokens, fixtures or prompt sizes differ")
    different = []
    for name, row in left.items():
        need = 4 * V * (len(row["force"]) + len(row["greedy"]))
        p, q = a / f"{name}.f32", b / f"{name}.f32"
        if p.stat().st_size != need or q.stat().st_size != need or sha(p) != sha(q):
            different.append(name)
    require(not different, "raw float logits differ for " + ", ".join(different))
    return "identical resident expert IDs, FF widths, full F32 logit files and greedy continuations"

def request(port, uri, data=None, timeout=10):
    body = None if data is None else json.dumps(data).encode()
    return urlopen(Request(f"http://127.0.0.1:{port}{uri}", body,
                           headers={"Content-Type": "application/json"}), timeout=timeout)

def image(name):
    png = (B / "pictures" / f"{name}.png").read_bytes()
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}

@contextmanager
def frontend(profile):
    arm = ARMS[2]
    args, env = matched_profile(profile, arm)
    workload = 6 if REHEARSAL else TEXT_SECONDS + MIXED_SECONDS
    limit = min(END - workload - 29, time.monotonic() + (95 if REHEARSAL else 225))
    env.update(SFNX_PROOF_ENGINE=str(B / "bin/sfnx-joint-proof"), SFNX_PROOF_CORPUS="short")
    config = {"exe": str(B / "proof/engine.py"), "args": args, "cwd": str(B), "model_name": MODEL,
              "log": str(OUT / "front-engine.log"), "tokenizer": str(B / "data/tokenizer-ds41"),
              "vision": {"exe": str(B / "bin/sfnx-vision-ds41-sm70"), "model": args[args.index("--native") + 1],
                         "mmproj": str(B / "models/mmproj-F16.gguf"), "gpu": True,
                         "flash_attn": os.environ.get("VISION_FLASH_ATTN", "off")}}
    into = OUT / "vision.json"
    into.write_text(json.dumps(config))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with (OUT / "front.log").open("w") as log, subprocess.Popen(
            [sys.executable, str(B / "front/server.py"), "--engine", "sfnx", "--config", str(into),
             "--host", "127.0.0.1", "--port", str(port), "--no-api-key"],
            env=env, stdout=log, stderr=log, start_new_session=True) as process:
        try:
            while time.monotonic() < limit and process.poll() is None:
                try:
                    with request(port, "/health", timeout=2) as response:
                        status = json.load(response)
                    if status.get("loaded") and status.get("images"):
                        break
                except (OSError, TimeoutError, URLError):
                    pass
                time.sleep(.2)
            else:
                details = (OUT / "front.log").read_text(errors="replace").splitlines()[-4:]
                raise ValueError(f"front end not ready with full mixed-run time left (exit {process.poll()}): "
                                 + " | ".join(details))
            yield port
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

MARKER = re.compile(r"VProof[0-7]End")

def stream(port, lane, turn, deadline, pictured):
    mark = f"VProof{lane}End"
    answer = ""
    gaps = []
    delay = None
    last = started = time.monotonic()
    expected = {6: "red", 7: "right"}.get(lane)
    ask = {6: "What color is the square?", 7: "Which way does the arrow point?"}.get(lane)
    question = (f"Begin your answer with exactly {mark}. " + (ask + " State the answer next. " if ask else "") +
                "Then write a long list of individual names of flowers, separated by commas. Include at least 70 names.")
    if ask is None:
        user = question
    elif pictured:
        user = [image("red-square" if lane == 6 else "arrow"), {"type": "text", "text": question}]
    else:
        description = {6: "The square is red.", 7: "The arrow points right."}[lane]
        user = description + " " + question
    messages = [{"role": "system", "content": f"Session {mark}. Reply to its own user."},
                {"role": "user", "content": user}]
    with request(port, "/v1/chat/completions", dict(model=MODEL, messages=messages, reasoning_effort="none",
                 temperature=0, seed=lane + 1, max_tokens=96, stream=True), timeout=20) as response:
        finished = None
        for packet in response:
            if not packet.startswith(b"data: "):
                continue
            raw = packet[6:].strip()
            if raw == b"[DONE]":
                break
            data = json.loads(raw)
            require(not data.get("error"), f"lane {lane} turn {turn}: {data['error']}" if data.get("error") else "")
            for choice in data.get("choices", []):
                chunk = choice.get("delta", {}).get("content") or ""
                if chunk:
                    now = time.monotonic()
                    if delay is not None:
                        gaps.append(now - last)
                    else:
                        delay = now - started
                    last = now
                    answer += chunk
                finished = choice.get("finish_reason") or finished
            if finished is None and time.monotonic() >= deadline:
                require(not (set(MARKER.findall(answer)) - {mark}), f"lane {lane} received another lane's marker")
                return False, delay, gaps
    require(finished in ("stop", "length") and delay is not None, f"lane {lane} turn {turn}: incomplete or refused")
    require(set(MARKER.findall(answer)) == {mark}, f"lane {lane} turn {turn}: wrong or missing marker {answer[:110]!r}")
    if expected:
        require(re.search(rf"\b{expected}\b", answer[:100], re.I), f"lane {lane} turn {turn}: {answer[:110]!r}")
    return True, delay, gaps

def phase(port, label, duration, pictured):
    begin = time.monotonic()
    finish = begin + duration
    barrier = threading.Barrier(9)
    snapshots = []
    def lane(i):
        barrier.wait(timeout=10)
        done, first, gaps = 0, [], []
        while time.monotonic() < finish - (0.1 if REHEARSAL else 2):
            complete, delay, pauses = stream(port, i, done, finish, pictured)
            gaps.extend(pauses)
            if not complete:
                break
            done += 1
            first.append(delay)
        return done, first, gaps

    with ThreadPoolExecutor(max_workers=8) as pool:
        lanes = [pool.submit(lane, i) for i in range(8)]
        barrier.wait(timeout=10)
        while time.monotonic() < finish:
            with request(port, "/metrics", timeout=2) as response:
                live = json.load(response)["live"]
            active = sum(slot["state"] != "idle" for slot in live["slots"])
            writing = sum(slot["state"] == "decoding" for slot in live["slots"])
            snapshots.append((time.monotonic() - begin, live["parallel"], active, writing))
            if any(job.done() and job.exception() for job in lanes):
                break
            time.sleep(.15 if REHEARSAL else .25)
        reports = [job.result() for job in lanes]
    (OUT / f"{label}-slots.json").write_text(json.dumps(snapshots))
    details = [{"lane": i, "turns": done, "first_s": first, "gaps_s": gaps}
               for i, (done, first, gaps) in enumerate(reports)]
    (OUT / f"{label}-lanes.json").write_text(json.dumps(details))
    peak = max(item[3] for item in snapshots)
    require(all(item[1] == 10 for item in snapshots) and peak == 8,
            f"never saw all eight requests decoding together, maximum {peak}")
    require(all(report[0] for report in reports), "a lane failed to complete a request")
    require(all(gaps for _, _, gaps in reports), f"{label} missed inter-token timing for a lane")
    return reports

def mixed(port):
    control = phase(port, "text-only", 3 if REHEARSAL else TEXT_SECONDS, False)
    reports = phase(port, "mixed", 3 if REHEARSAL else MIXED_SECONDS, True)
    controls = [max(gaps) for _, _, gaps in control]
    maxima = [max(gaps) for _, _, gaps in reports]
    (OUT / "pause-comparison.json").write_text(json.dumps({"text_only_max_s": controls, "mixed_max_s": maxima}))
    regressions = pause_regressions(controls, maxima)
    require(not regressions, "new inter-token pause over 1.0s: " + ", ".join(regressions))
    pauses = [gap for _, _, gaps in reports for gap in gaps]
    p95 = sorted(pauses)[int(.95 * (len(pauses) - 1))]
    return (f"eight concurrent decoders, turns {[r[0] for r in reports]}, mixed pause p95 {p95:.3f}s, "
            f"max {max(maxima):.3f}s, text-only max {max(controls):.3f}s")

def pause_regressions(controls, maxima):
    return [f"lane {i}: {after:.3f}s vs text-only {before:.3f}s"
            for i, (before, after) in enumerate(zip(controls, maxima, strict=True))
            if after > max(PAUSE_LIMIT, before)]

def top64_kl(logits, lse, ids, reference):
    # The lab judge uses the shared top-64 tokens and one bin for all other mass.
    _, ref_lse, ref_ids, ref_logits = reference
    cpu = dict(zip(ref_ids, ref_logits))
    shared = [i for i in ids if i in cpu]
    p_log = [cpu[i] - ref_lse for i in shared]
    q_log = [float(logits[i]) - lse for i in shared]
    p_rest = max(1.0 - sum(map(math.exp, p_log)), 1e-9)
    q_rest = max(1.0 - sum(map(math.exp, q_log)), 1e-9)
    return sum(math.exp(p) * (p - q) for p, q in zip(p_log, q_log)) + p_rest * math.log(p_rest / q_rest)

def measure(path, forced, reference=None):
    n = len(forced)
    fields = np.memmap(path, dtype="<f4", mode="r", shape=(n, V))
    predictions, losses, kl = [], [], []
    for a in range(0, n, 16):
        batch = fields[a:a+16].astype(np.float64)
        maxima = batch.max(axis=1)
        good = batch[np.arange(len(batch)), forced[a:a+len(batch)]]
        lse = maxima + np.log(np.exp(batch - maxima[:, None]).sum(axis=1))
        losses.extend(lse - good)
        if reference is not None:
            predictions.extend(np.argmax(batch, axis=1))
            tops = np.argpartition(batch, -64, axis=1)[:, -64:]
            for row, logsum, ids, ref in zip(batch, lse, tops, reference[a:a+len(batch)], strict=True):
                kl.append(top64_kl(row, logsum, ids, ref))
    require(np.isfinite(losses).all() and np.isfinite(kl).all(), f"non-finite scores in {path.name}")
    return float(np.mean(losses)), predictions, float(np.mean(kl)) if reference is not None else None

def accuracy_passes(divergence, first, delta):
    return divergence <= KL_LIMIT and first >= FIRST_MIN and delta <= NLL_DELTA_LIMIT

def replanned_accuracy():
    old, new = (OUT / arm for arm in (ARMS[0], ARMS[2]))
    old_layout = (old / "placement.txt").read_text().splitlines()
    new_layout = (new / "placement.txt").read_text().splitlines()
    require(len(old_layout) == len(new_layout) == 48, "missing FF widths or layer residency records")
    def counts(layout):
        return [sum(line.count("1") for line in layout[a:b]) for a,b in ((8,28),(28,48))]
    def widths(layout):
        return [(int(x[2])-int(x[1])) // 32 for x in map(str.split, layout[:8])]
    report = {"old_widths": widths(old_layout), "new_widths": widths(new_layout),
              "old_residents": counts(old_layout), "new_residents": counts(new_layout), "scores": {}}
    suite = results(ARMS[2])
    for name in ("edits", "intervals", "rate-limiter", "toposort", "ttl-cache"):
        item = suite[name]
        _, cpu = engine.reference(B / "proof" / "fixtures" / f"{name}.lgr")
        require(item["force"] == [row[0] for row in cpu], f"{name}: different forced text")
        base, _, _ = measure(old / f"{name}.f32", item["force"])
        changed, after, divergence = measure(new / f"{name}.f32", item["force"], cpu)
        first = float(np.mean(np.asarray(after) == [row[2][0] for row in cpu]))
        delta = changed - base
        report["scores"][name] = {"old_nll": base, "new_nll": changed, "nll_delta": delta,
                                  "kl_from_cpu": divergence, "cpu_first_agreement": first,
                                  "pass": accuracy_passes(divergence, first, delta)}
    (OUT / "rebalanced-accuracy.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, sort_keys=True))
    regressions = [name for name, score in report["scores"].items() if not score["pass"]]
    require(not regressions, "shipping KL, first choice or NLL limit failed: " + ", ".join(regressions))
    return f"five texts passed; first stage residents {report['old_residents'][0]} to {report['new_residents'][0]}"

def short_context():
    from front.server import load_tokenizer
    tok = load_tokenizer(B / "data/tokenizer-ds41")
    generated = {name: repr(tok.decode(x["greedy"])) for name, x in results(ARMS[2]).items() if name.startswith("short-")}
    require(len(generated) == 7, "short-context probe incomplete")
    report = {}
    for issue in ("sglang", "vllm"):
        stems = {mode: generated[f"short-{issue}-{mode}"] for mode in ("bos", "space", "bare")}
        report[issue] = {**stems, "BOS_changes_top1": stems["bos"] != stems["bare"]}
    report["BOS_alone"] = generated["short-bos-only"]
    (OUT / "short-context.json").write_text(json.dumps(report, indent=2))
    return json.dumps(report)

def run():
    profile = json.loads((B / "q2-profile.json").read_bytes())
    args = profile["args"]
    model = args[args.index("--native") + 1]
    require(os.environ["MODEL"] == model and "Q2_K_XL" in model and args[args.index("--batch") + 1] == "10",
            "expected the exact ten-lane Q2 profile")
    check("text kernel machine code", code_audit)
    for arm in ARMS[:2]:
        check(arm, lambda: matched_arm(profile, arm))
    check("matched residency text bits and greedy IDs", bit_parity)
    try:
        with frontend(profile) as port:
            check("six text plus two pictured lanes", lambda: mixed(port))
    except Exception as error:
        check("mixed front end startup", lambda error=error: raise_failure(error))
    check("shipping layout accuracy against CPU reference and old NLL", replanned_accuracy)
    try:
        print("Short BOS probes " + short_context(), flush=True)
    except Exception as error:
        print(f"Short BOS probes unavailable: {error}", flush=True)
    return int(failed)

def raise_failure(error):
    raise error

if __name__ == "__main__":
    signal.alarm(PROOF_SECONDS)
    raise SystemExit(run())
