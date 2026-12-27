"""Q2 card proof. Uses one model load and the separately built proof commands."""
import importlib.util
import hashlib
import os
from pathlib import Path
import re
import struct
import sys
from time import monotonic

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from quality import compare_state, judge, log_probs, rows, score_rows, symmetric

ROOT = Path.cwd()
source = ROOT / "tools/vision-draft-cards/run.py"
spec = importlib.util.spec_from_file_location("draft_card_gate", source)
gate = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = gate
spec.loader.exec_module(gate)
OUT = gate.OUT
gate.DEADLINE = monotonic() + 870

CASES = {
    "screenshot": ("What does the verification label say? State the number first.", ("42",)),
    "plan": ("Read the valve tag and the drain number in the plan. State both first.", ("c4", "17")),
}
ARMS = {"windows": 16, "yardstick": 11, "alternate": 7, "bulk": 0}


class Pictures(gate.Pictures):
    """Give generated plans and the other lane's image the same encoder path."""
    def encode(self, name):
        if name in self.records:
            return
        if name not in ("plan", "other"):
            return super().encode(name)
        source = OUT / f"{name}.png"
        target = OUT / f"{name}.sve"
        self.worker.send(f"ENC {source} {target}")
        _, line = self.worker.receive(monotonic() + 45)
        tag, n, nx, ny, ms = line.split()
        n, nx, ny = map(int, (n, nx, ny))
        data = target.read_bytes()
        gate.require(tag == "OK" and 4 <= n <= 1024 and nx * ny == n and len(data) == 20 + n * 5120 * 4,
                     f"{name}: invalid picture record {line}")
        gate.require(struct.unpack_from("<5i", data) == (0x31455653, n, nx, ny, 5120),
                     f"{name}: invalid picture header")
        self.records[name] = (n, target, hashlib.sha256(data).hexdigest()[:16])
        gate.report(f"PASS encoder {name} rows={n} encoder_ms={ms}")


def make_inputs():
    plan = Image.new("RGB", (3000, 2000), "white")
    draw = ImageDraw.Draw(plan)
    draw.rectangle((270, 220, 2720, 1740), outline="black", width=10)
    draw.line((500, 720, 2420, 720, 2420, 1420, 500, 1420), fill="navy", width=9)
    for xy in ((930, 720), (1960, 1420)):
        x, y = xy
        draw.ellipse((x-34, y-34, x+34, y+34), fill="white", outline="black", width=6)
    draw.text((410, 365), "MECHANICAL PLAN", fill="black", font=ImageFont.load_default(size=86))
    draw.text((765, 775), "VALVE TAG C4", fill="black", font=ImageFont.load_default(size=49))
    draw.text((1810, 1480), "DRAIN NUMBER 17", fill="black", font=ImageFont.load_default(size=49))
    plan.save(OUT / "plan.png")
    with Image.open(ROOT / "pictures/screenshot.png") as original:
        other = Image.new("RGB", original.size, "#1c225c")
    pen = ImageDraw.Draw(other)
    pen.rectangle((80, 100, other.width-80, other.height-100), fill="#db8c35")
    pen.text((200, 260), "VERIFICATION LABEL 97", fill="black", font=ImageFont.load_default(size=72))
    other.save(OUT / "other.png")


def mode(engine, width, fault=0, resume=False):
    engine.control("VDRESET")
    engine.control(f"VPMODE {width} {fault} {int(resume)}")


def read(engine, pictures, ids, names=(), stop=False):
    engine.send(f"VPREAD {int(stop)} " + pictures.make(ids, names, count=1, ckpt=1))
    _, line = engine.receive(monotonic() + 90)
    command, reused, pos, fence, ms = line.split()
    gate.require(command == "VPREAD", line)
    return int(reused), int(pos), int(fence), float(ms)


def score(engine, label, anchor, forced, greedy=0):
    engine.send(f"VPSCORE {label} {greedy} " + ",".join(map(str, [anchor, *forced])))
    _, line = engine.receive(monotonic() + 80)
    cmd, name, count, *answer = line.split()
    gate.require((cmd, name, int(count), len(answer)) == ("VPSCORE", label, len(forced), greedy), line)
    return [int(token) for token in answer]


def proof_offset():
    return (OUT / "engine.stderr").stat().st_size


def bulk_evidence(offset, expected, fault=0, beside=False):
    with (OUT / "engine.stderr").open() as log:
        log.seek(offset)
        records = re.findall(r"^PICTURE_BULK_PROOF rows=(\d+) beside=(\d+) fault=(\d+)$", log.read(), re.M)
    gate.require(sum(int(n) for n, _, _ in records) == expected and
                 all(int(code) == fault for _, _, code in records) and
                 (not beside or any(int(n) for _, n, _ in records)),
                 f"picture bulk work did not match the requested path: expected {expected} rows, fault {fault}, got {records}")


def batch_prompt_ms(offset, lane):
    with (OUT / "engine.stderr").open() as log:
        log.seek(offset)
        entries = re.findall(rf"^PICTURE_BULK_PROMPT slot={lane} ms=(\d+\.\d+)$", log.read(), re.M)
    gate.require(len(entries) == 1, "missing or duplicated picture prefill time beside writers")
    return float(entries[0])


def resume_proof(engine, pictures, tokenizer):
    paper = gate.prompt("What color is the square? Start with the color. " + gate.LONG_REPLY)
    history = tokenizer.encode(("The owner writes a short note about the garden, the stone wall, and the next visit. " * 800),
                               parse_special=False)
    old_end = 8192
    prefix = paper[:2] + history[:old_end - 2]
    gate.require(len(prefix) == old_end, "stopped-read history too short")
    mode(engine, 16, resume=True)
    _, cut, fence, _ = read(engine, pictures, [*prefix, paper[-1]], stop=True)
    gate.require(fence == old_end and old_end - cut > 2414, f"invalid stop {cut} of {fence}")

    image_at = cut + 32
    picture = pictures.records["red-square"][0]
    revised = [*prefix[:image_at], gate.IMAGE_ID, *prefix[image_at + picture:], *history[:64], *paper[2:]]
    results = {}
    for label in ("resumed", "straight"):
        if label == "straight":
            mode(engine, 16, resume=True)
        reuse, pos, unfinished, ms = read(engine, pictures, revised, ("red-square",))
        gate.require(reuse == (cut if label == "resumed" else 0) and not unfinished and 0 < pos - old_end <= 256,
                     f"{label}: wrong saved prefix {reuse}, position {pos}, boundary {unfinished}")
        engine.control(f"VPSTATE {label} {old_end}")
        results[label] = score(engine, label, revised[-1], [], 24)
        gate.report(f"PASS {label} stop={cut} fence={old_end} prompt_ms={ms:.1f}")

    passed = True
    for kind in ("win", "cmp", "key"):
        okay, detail = compare_state(OUT / f"straight.{kind}", OUT / f"resumed.{kind}", kind)
        gate.report(f"{'PASS' if okay else 'FAIL'} stopped read stored {detail}")
        passed &= okay
    straight = log_probs(rows(OUT / "straight.f32", 24))
    resumed = log_probs(rows(OUT / "resumed.f32", 24))
    kl = float(symmetric(straight, resumed).mean())
    gate.require(passed and results["resumed"] == results["straight"] and kl <= .005,
                 f"stopped read differed after the old end (mean KL {kl:.7g})")
    gate.require(re.search(r"\bred\b", tokenizer.decode(results["resumed"]), re.I), "wrong stopped-read answer")
    gate.report(f"PASS stopped read stored rows and exact greedy answer mean_KL={kl:.7g}")


def continuation(tokenizer, name):
    opening = ("The verification label reads forty two. " if name == "screenshot" else
               "The drawing labels the valve C4 and the drain seventeen. ")
    paragraph = ("The label uses dark letters against a light background. Check each character in order. "
                 "Keep a record of the printed number and the location where it appears. "
                 "A clear report names the object and the label first, then describes the surrounding marks. ")
    words = (opening + paragraph * 12).split()[:500]
    gate.require(len(words) == 500, "short fixed continuation")
    return tokenizer.encode(" " + " ".join(words), parse_special=False)


def compare_case(name, forced, candidate="bulk", count=None):
    n = len(forced)
    baseline = [rows(OUT / f"{name}-{arm}.f32", n) for arm in ("windows", "yardstick", "alternate")]
    count = count or n
    attempt = rows(OUT / f"{name}-{candidate}.f32", count)
    return judge(score_rows(*baseline, attempt, np.asarray(forced[:count])))


def accuracy(engine, pictures, tokenizer):
    passed = True
    for name, (question, _) in CASES.items():
        ids = gate.prompt([gate.image(name), gate.text(question)])
        forced = continuation(tokenizer, name)
        for arm, width in ARMS.items():
            mode(engine, width)
            offset = proof_offset()
            _, _, fence, ms = read(engine, pictures, ids, (name,))
            gate.require(not fence, f"{name}: read was unfinished")
            bulk_evidence(offset, 0 if width else pictures.records[name][0])
            score(engine, f"{name}-{arm}", ids[-1], forced)
            gate.report(f"PASS {name}/{arm} alone prompt_ms={ms:.1f} fixed_tokens={len(forced)}")
        okay, detail = compare_case(name, forced)
        gate.report(f"{'PASS' if okay else 'FAIL'} {name} accuracy {detail}")
        passed &= okay

    ids = gate.prompt([gate.image("screenshot"), gate.text(CASES["screenshot"][0])])
    forced = continuation(tokenizer, "screenshot")
    # Score the same leading 192 fixed tokens under each real fault.
    fixed = forced[:192]
    for fault, name in enumerate(("text-bias", "engram", "other-lane"), 1):
        mode(engine, 0, fault)
        if fault == 3:
            engine.control("VPDECOY " + pictures.make(ids, ("other",), count=1))
        offset = proof_offset()
        read(engine, pictures, ids, ("screenshot",))
        bulk_evidence(offset, pictures.records["screenshot"][0], fault)
        score(engine, f"screenshot-{name}", ids[-1], fixed)
        survived, detail = compare_case("screenshot", forced, name, len(fixed))
        gate.report(f"{'FAIL' if survived else 'PASS'} planted {name} {detail}")
        passed &= not survived
    return passed


def answers_and_company(engine, pictures, tokenizer):
    count, mixed_tokens = 128, 200
    for arm, width in (("windows", 16), ("bulk", 0)):
        for name, (question, expected) in CASES.items():
            mode(engine, width)
            engine.control("VDTRACE 1")
            ids = gate.prompt([gate.image(name), gate.text(question + " " + gate.LONG_REPLY)])
            started = monotonic()
            reply = gate.solo(engine, pictures.make(ids, (name,), count=count), count, trace=True)
            gate.known_answer(tokenizer, name, reply, expected)
            gate.report(f"PASS {name}/{arm} answer alone first_s={reply.times[0] - started:.3f}")

            mode(engine, width)
            engine.control("VDTRACE 0")
            active = {lane: gate.Reply() for lane in range(7)}
            writers = []
            for lane in range(6):
                writer = gate.prompt(f"Start with the exact word {gate.MARKERS[lane]}. {gate.LONG_REPLY}")
                writers.append(pictures.make(writer, count=mixed_tokens, lane=lane))
            request = gate.prompt([gate.image(name), gate.text(
                f"Start with the exact word {gate.MARKERS[6]}. {question} {gate.LONG_REPLY}")])
            picture = pictures.make(request, (name,), count=mixed_tokens, lane=6)
            offset = proof_offset()
            for writer in writers:
                engine.send(writer)
            started = monotonic()
            engine.send(picture)
            gate.collect_batch(engine, active, mixed_tokens, monotonic() + 95)
            bulk_evidence(offset, 0 if width else pictures.records[name][0], beside=width == 0)
            first = active[6].times[0]
            gate.require(all(r.times[0] <= first < r.times[-1] for lane, r in active.items() if lane < 6),
                         f"{name}/{arm}: six writers did not overlap the picture read")
            for lane, r in active.items():
                markers = set(gate.MARKER.findall(tokenizer.decode(r.ids)))
                gate.require(markers == {gate.MARKERS[lane]}, f"lane marker mismatch in {name}/{arm}, lane {lane}")
                if lane == 6:
                    gate.known_answer(tokenizer, name, r, expected)
                gate.report(f"PASS {name}/{arm} beside writers lane={lane} {r.timing()}")
            gate.report(f"PASS {name}/{arm} beside six writers prompt_ms={batch_prompt_ms(offset, 6):.1f} "
                        f"first_s={first - started:.3f}")


def main():
    make_inputs()
    env, args, cards = gate.settings("1")
    env.update(SFNX_PROOF_DIR=str(OUT), FNX_DS41_VISION_BULK="0")
    tokenizer = gate.load_tokenizer(ROOT / "data/tokenizer-ds41")
    with gate.process("engine", [str(ROOT / "bin/sfnx-picture-bulk-proof"), *args], env) as engine:
        gate.report(f"PASS engine load {gate.ready(engine):.1f}s")
        with gate.process("worker", gate.worker_command(), {**env, "CUDA_VISIBLE_DEVICES": cards[2]}) as worker:
            gate.require(worker.receive(monotonic() + 35)[1] == "READY 5120", "encoder is not ready")
            pictures = Pictures(worker)
            pictures.encode("red-square")
            resume_only = os.environ.get("PICTURE_BULK_CHECK") == "resume"
            resume_error = None
            try:
                resume_proof(engine, pictures, tokenizer)
                gate.report("PASS #144 stopped-read check")
            except ValueError as error:
                resume_error = error
                gate.report(f"FAIL #144 stopped-read check {error}")
            if not resume_only:
                for name in ("screenshot", "plan", "other"):
                    pictures.encode(name)
                gate.require(pictures.records["screenshot"][0] == 968 and
                             pictures.records["other"][0] == 968,
                             "screenshot and the other lane's picture must each have 968 rows")
                placement = engine.query("VDPLAN")
                okay = accuracy(engine, pictures, tokenizer)
                answers_and_company(engine, pictures, tokenizer)
                gate.require(engine.query("VDPLAN") == placement, "expert placement changed during proof")
                gate.require(okay, "accuracy or a planted-fault check failed")
                gate.report("PASS #147 picture bulk check")
            if resume_error:
                raise resume_error
    gate.validate_log("engine.stderr")


if __name__ == "__main__":
    try:
        main()
        gate.report("VERDICT PASS")
    except Exception as error:
        gate.report(f"VERDICT FAIL {error}")
        raise SystemExit(1)
