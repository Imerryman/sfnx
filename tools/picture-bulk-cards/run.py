"""Retest picture accuracy and stopped reads with one verified join8d load."""
import hashlib
import importlib.util
from pathlib import Path
import re
import struct
import sys
from time import monotonic

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from passages import CASES
from quality import compare_state, judge, judge_fault, rows, score_rows

ROOT = Path.cwd()
spec = importlib.util.spec_from_file_location("draft_card_gate", ROOT / "tools/vision-draft-cards/run.py")
gate = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = gate
spec.loader.exec_module(gate)
OUT = gate.OUT
gate.DEADLINE = monotonic() + 565

TEXT_EDGE = 8192
STATE_ROWS = 256
ACCURACY_ROWS = 192
RESUME_ROWS = 100
FAULTS = ("bias", "engram", "other-lane")


class Pictures(gate.Pictures):
    def encode(self, name):
        if name in self.records:
            return
        source, target = (OUT / f"{name}.{ext}" for ext in ("png", "sve"))
        self.worker.send(f"ENC {source} {target}")
        _, line = self.worker.receive(monotonic() + 45)
        tag, n, nx, ny, ms = line.split()
        n, nx, ny = map(int, (n, nx, ny))
        data = target.read_bytes()
        gate.require(tag == "OK" and 32 <= n <= 1024 and nx * ny == n and len(data) == 20 + n * 5120 * 4,
                     f"{name}: invalid picture record {line}")
        gate.require(struct.unpack_from("<5i", data) == (0x31455653, n, nx, ny, 5120),
                     f"{name}: invalid picture header")
        self.records[name] = (n, target, hashlib.sha256(source.read_bytes()).hexdigest()[:16])
        gate.report(f"PASS encoder {name} rows={n} encoder_ms={ms}")


def make_inputs():
    for name in CASES:
        image = Image.new("RGB", (768, 512), "#f8f5e9")
        pen = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=30)
        title = {"transit": "Waterfront and hillside routes", "harvest": "Harvest by plot",
                 "workbench": "Workbench inventory", "courtyard": "Courtyard paths"}[name]
        pen.text((45, 32), title, fill="#152339", font=font)
        if name == "transit":
            pen.line([(65, 320), (370, 240), (610, 240), (700, 295)], fill="#2547a0", width=15)
            pen.line([(180, 445), (370, 240), (550, 140)], fill="#ba4d05", width=15)
            pen.ellipse((353, 223, 387, 257), fill="white", outline="black", width=5)
            pen.text((395, 258), "Central", fill="black", font=font)
        elif name == "harvest":
            pen.line([(60, 130), (60, 410), (710, 410)], fill="#262f39", width=4)
            for i, height in enumerate((120, 240, 85, 175)):
                start = 110 + i * 155
                pen.rectangle((start, 410 - height, start + 90, 409), fill="#42774a")
                pen.text((start + 32, 430), chr(65 + i), fill="black", font=font)
        elif name == "workbench":
            pen.rounded_rectangle((85, 130, 383, 345), 20, fill="#8ea2b8", outline="black", width=4)
            for x in (495, 635):
                pen.ellipse((x - 52, 190, x + 52, 294), fill="#c3824b", outline="black", width=4)
            pen.rectangle((86, 402, 613, 461), fill="#eed469", outline="black", width=3)
            for x in range(99, 608, 18):
                pen.line((x, 405, x, 421), fill="black", width=2)
        else:
            pen.rectangle((96, 116, 650, 461), outline="#827e72", width=6)
            pen.rectangle((337, 119, 425, 461), fill="#dbb27e")
            for left in (130, 460):
                pen.rectangle((left, 167, left + 148, 390), fill="#75a24f")
                for y in (198, 315):
                    pen.ellipse((left + 45, y, left + 105, y + 60), fill="#305c2a")
            pen.ellipse((325, 231, 437, 343), fill="#53a2c9", outline="#436886", width=5)
        image.resize((672, 448), Image.Resampling.LANCZOS).save(OUT / f"{name}.png")


def mode(engine, width=16, fault=0, resume=False):
    engine.control("VDRESET")
    engine.control(f"VPMODE {width} {fault} {int(resume)}")


def read(engine, pictures, ids, name, stopped=False):
    engine.send(f"VPREAD {int(stopped)} " + pictures.make(ids, (name,), count=1, ckpt=1))
    _, line = engine.receive(monotonic() + 30)
    command, reused, pos, fence, _ = line.split()
    gate.require(command == "VPREAD", line)
    return int(reused), int(pos), int(fence)


def score(engine, label, anchor, fixed):
    engine.send(f"VPSCORE {label} 0 " + ",".join(map(str, [anchor, *fixed])))
    _, line = engine.receive(monotonic() + 35)
    gate.require(line == f"VPSCORE {label} {len(fixed)}", line)


def engine_log(offset):
    with (OUT / "engine.stderr").open() as log:
        log.seek(offset)
        return log.read()


def log_offset():
    return (OUT / "engine.stderr").stat().st_size


def picture_arm(engine, pictures, name, ids, fixed, arm, width, fault=0, decoy=None):
    mode(engine, width, fault)
    if decoy is not None:
        engine.control("VPDECOY " + pictures.make(ids, (decoy,), count=1))
    offset = log_offset()
    reused, pos, fence = read(engine, pictures, ids, name)
    count = pictures.records[name][0]
    gate.require((reused, pos, fence) == (0, len(ids) + count - 2, 0), f"{name}/{arm}: incomplete fresh read")
    records = [(int(n), int(code)) for n, code in
               re.findall(r"^PICTURE_BULK_PROOF rows=(\d+) beside=\d+ fault=(\d+)$", engine_log(offset), re.M)]
    gate.require(records == ([] if width else [(count, fault)]), f"{name}/{arm}: wrong picture path {records}")
    score(engine, f"{name}-{arm}", ids[-1], fixed)


def resume_arm(engine, pictures, name, ids, fixed, arm):
    mode(engine, resume=True)
    if arm == "resumed":
        reused, cut, fence = read(engine, pictures, ids, name, stopped=True)
        gate.require(reused == 0 and 0 < cut < fence - 2414 and fence == TEXT_EDGE,
                     f"{name}: expected a real stopped text chunk, got {reused}/{cut}/{fence}")
    else:
        cut = 0
    offset = log_offset()
    reused, pos, fence = read(engine, pictures, ids, name)
    end = len(ids) + pictures.records[name][0] - 2
    gate.require((reused, pos, fence) == (cut, end, 0), f"{name}/{arm}: wrong saved prefix or end")
    if cut:
        bulk = re.findall(r"^ds41 bulk: (\d+) rows at (\d+) in (\d+) chunks,", engine_log(offset), re.M)
        gate.require(bulk and tuple(map(int, bulk[0][:2])) == (TEXT_EDGE - cut, cut),
                     f"{name}: stopped suffix missed bulk at {cut}: {bulk}")
        gate.report(f"PASS {name} stopped at {cut}, resumed {TEXT_EDGE - cut} bulk rows up to picture")
    engine.control(f"VPSTATE {name}-{arm} {pos - STATE_ROWS}")
    score(engine, f"{name}-{arm}", ids[-1], fixed)


def prompts(tokenizer):
    cases = {}
    for name, (question, passage) in CASES.items():
        passage = " ".join(passage.split())
        words = tokenizer.encode(" " + passage, parse_special=False)
        gate.require(len(words) >= ACCURACY_ROWS, f"{name}: fixed passage has only {len(words)} tokens")
        prompt = gate.prompt([gate.image(name), gate.text(question)])
        image_at = prompt.index(gate.IMAGE_ID)
        prefix = (words * ((TEXT_EDGE + len(words) - 1) // len(words)))[:TEXT_EDGE - image_at]
        resume = [*prompt[:image_at], *prefix, *prompt[image_at:]]
        cases[name] = prompt, resume, words[:ACCURACY_ROWS]
    return cases


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").digest()


def accuracy_result(cases):
    data = []
    faults = {name: [] for name in FAULTS[1:]}
    bias_pass = True
    for name, (_, _, fixed) in cases.items():
        reference, bulk, moved = (rows(OUT / f"{name}-{arm}.f32", len(fixed))
                                  for arm in ("windows", "bulk", "moved"))
        distance, cost = score_rows(reference, bulk, fixed)
        control, _ = score_rows(reference, moved)
        data.append((distance, cost, control))
        gate.report(f"INFO {name} accuracy KL={distance.mean():.7g} moved_KL={control.mean():.7g}")
        for fault in faults:
            attempt = rows(OUT / f"{name}-{fault}.f32", len(fixed))
            faults[fault].append(score_rows(reference, attempt)[0])
        for arm in ("repeat", "bias"):
            rows(OUT / f"{name}-{arm}.f32", len(fixed))
        baseline, repeat, bias = (digest(OUT / f"{name}-{arm}.f32") for arm in ("bulk", "repeat", "bias"))
        okay = baseline == repeat and repeat != bias
        gate.report(f"{'PASS' if okay else 'FAIL'} {name} bias proof repeat_exact={baseline == repeat} bias_differs={repeat != bias}")
        bias_pass &= okay
    distance, cost, control = (np.concatenate(parts) for parts in zip(*data, strict=True))
    okay, detail = judge(distance, cost, control)
    gate.report(f"{'PASS' if okay else 'FAIL'} pooled accuracy tokens={len(distance)} {detail}")
    passed = okay and bias_pass
    for fault, parts in faults.items():
        okay, detail = judge_fault(np.concatenate(parts), distance)
        gate.report(f"{'PASS' if okay else 'FAIL'} planted {fault} {detail}")
        passed &= okay
    gate.require(passed, "accuracy or planted fault proof failed")


def resume_result(cases):
    data = []
    for name, (_, _, fixed) in cases.items():
        fixed = fixed[:RESUME_ROWS]
        reference, resumed, moved = (rows(OUT / f"{name}-{arm}.f32", len(fixed))
                                     for arm in ("straight", "resumed", "straight-moved"))
        distance, cost = score_rows(reference, resumed, fixed)
        control, _ = score_rows(reference, moved)
        data.append((distance, cost, control))
        gate.report(f"INFO {name} resume KL={distance.mean():.7g} moved_KL={control.mean():.7g}")
    distance, cost, control = (np.concatenate(parts) for parts in zip(*data, strict=True))
    okay, detail = judge(distance, cost, control)
    gate.report(f"{'PASS' if okay else 'FAIL'} pooled resume tokens={len(distance)} {detail}")
    state_ok, detail = compare_state(OUT, cases, STATE_ROWS, TEXT_EDGE)
    gate.report(f"{'PASS' if state_ok else 'FAIL'} resume stored rows {detail}")
    gate.require(okay and state_ok, "stopped read exceeded moved expert control")


def move_experts(engine, fixed, placement):
    mode(engine)
    engine.send("VPMOVE " + ",".join(map(str, [0, *fixed[:128]])))
    _, result = engine.receive(monotonic() + 20)
    tag, changed, stage0, stage1 = result.split()
    changed, stage0, stage1 = map(int, (changed, stage0, stage1))
    gate.require(tag == "VPMOVE" and changed > 0 and stage0 + stage1 >= changed,
                 f"no real expert movement: {result}")
    moved = engine.query("VDPLAN")
    gate.require(moved != placement, "moved control reported initial placement")
    gate.report(f"PASS moved expert control residents_added={changed} flips_by_stage={stage0},{stage1}")
    return moved


def checked(name, work):
    try:
        work()
    except Exception as error:
        gate.report(f"VERDICT {name} FAIL {error}")
        return False
    gate.report(f"VERDICT {name} PASS")
    return True


def capture(engine, pictures, cases, pass_name, moved=False):
    names = list(cases)
    for i, (name, (prompt, resume, fixed)) in enumerate(cases.items()):
        if pass_name == "RESUME":
            for arm in ("straight-moved",) if moved else ("resumed", "straight"):
                resume_arm(engine, pictures, name, resume, fixed[:RESUME_ROWS], arm)
        elif moved:
            picture_arm(engine, pictures, name, prompt, fixed, "moved", 16)
        else:
            picture_arm(engine, pictures, name, prompt, fixed, "windows", 16)
            for fault, arm in enumerate(FAULTS, 1):
                decoy = names[(i + 1) % len(names)] if fault == 3 else None
                picture_arm(engine, pictures, name, prompt, fixed, arm, 0, fault, decoy)
            for arm in ("bulk", "repeat"):
                picture_arm(engine, pictures, name, prompt, fixed, arm, 0)


def main():
    env, args, cards = gate.settings("1")
    env["SFNX_PROOF_DIR"] = str(OUT)
    tokenizer = gate.load_tokenizer(ROOT / "data/tokenizer-ds41")
    cases = prompts(tokenizer)
    make_inputs()
    passed = {}
    with gate.process("engine", [str(ROOT / "bin/sfnx-picture-bulk-proof"), *args], env) as engine:
        gate.report(f"PASS engine load {gate.ready(engine):.1f}s")
        with gate.process("worker", gate.worker_command(), {**env, "CUDA_VISIBLE_DEVICES": cards[2]}) as worker:
            gate.require(worker.receive(monotonic() + 35)[1] == "READY 5120", "encoder is not ready")
            pictures = Pictures(worker)
            for name in cases:
                pictures.encode(name)
            gate.require(len({(n, key) for n, _, key in pictures.records.values()}) == len(cases) and
                         len({n for n, _, _ in pictures.records.values()}) == 1,
                         "decoy images need distinct keys and matching row counts")
            placement = engine.query("VDPLAN")
            for panel in ("RESUME", "ACCURACY"):
                passed[panel] = checked(f"{panel}_PINNED", lambda: capture(engine, pictures, cases, panel))
            gate.require(engine.query("VDPLAN") == placement, "expert placement changed in pinned reads")
            moved = move_experts(engine, next(iter(cases.values()))[-1], placement)
            for panel in ("RESUME", "ACCURACY"):
                if passed[panel]:
                    passed[panel] = checked(f"{panel}_MOVED", lambda: capture(engine, pictures, cases, panel, moved=True))
            gate.require(engine.query("VDPLAN") == moved, "residency changed during moved control")
    gate.validate_log("engine.stderr")
    for panel, compare in (("RESUME", resume_result), ("ACCURACY", accuracy_result)):
        if passed[panel]:
            passed[panel] = checked(panel, lambda: compare(cases))
        else:
            gate.report(f"VERDICT {panel} FAIL incomplete reads")
    return all(passed.values())


if __name__ == "__main__":
    try:
        passed = main()
    except Exception as error:
        gate.report(f"VERDICT SLOT FAIL {error}")
        raise SystemExit(1)
    raise SystemExit(0 if passed else 1)
