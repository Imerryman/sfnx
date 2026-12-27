"""Compare text with join8c, then run both picture gates on one join8d load."""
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

from quality import KL_LIMIT, compare_state, judge, judge_fault, judge_prefix, nll_check, rows, score_rows

ROOT = Path.cwd()
source = ROOT / "tools/vision-draft-cards/run.py"
spec = importlib.util.spec_from_file_location("draft_card_gate", source)
gate = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = gate
spec.loader.exec_module(gate)
OUT = gate.OUT
START = monotonic()
gate.DEADLINE = START + 1140

CASES = {
    "screenshot": ("What does the verification label say? State the number first.", ("42",)),
    "plan": ("Read the valve tag and the drain number in the plan. State both first.", ("c4", "17")),
}
FAULT_ROWS = 192
TEXT_ROWS = 968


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


def read(engine, pictures, ids, names=(), read_mode=0):
    engine.send(f"VPREAD {read_mode} " + pictures.make(ids, names, count=1, ckpt=1))
    _, line = engine.receive(monotonic() + 90)
    command, reused, pos, fence, ms = line.split()
    gate.require(command == "VPREAD", line)
    return int(reused), int(pos), int(fence), float(ms)


def score(engine, label, anchor, forced):
    engine.send(f"VPSCORE {label} 0 " + ",".join(map(str, [anchor, *forced])))
    _, line = engine.receive(monotonic() + 80)
    cmd, name, count, *answer = line.split()
    gate.require((cmd, name, int(count), answer) == ("VPSCORE", label, len(forced), []), line)


def proof_offset():
    return (OUT / "engine.stderr").stat().st_size


def text_bulk_log(offset):
    with (OUT / "engine.stderr").open() as log:
        log.seek(offset)
        return [tuple(map(int, match)) for match in
                re.findall(r"^ds41 bulk: (\d+) rows at (\d+) in (\d+) chunks,", log.read(), re.M)]


def bulk_evidence(offset, expected, fault=0, beside=False):
    with (OUT / "engine.stderr").open() as log:
        log.seek(offset)
        records = re.findall(r"^PICTURE_BULK_PROOF rows=(\d+) beside=(\d+) fault=(\d+)$", log.read(), re.M)
    gate.require(sum(int(n) for n, _, _ in records) == expected and
                 all(int(code) == fault for _, _, code in records) and
                 (not beside or (records and int(records[-1][1]) > 0)),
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
    _, cut, fence, _ = read(engine, pictures, [*prefix, paper[-1]], read_mode=1)
    gate.require(fence == old_end and old_end - cut > 2414, f"invalid stop {cut} of {fence}")

    image_at = cut + 32
    picture = pictures.records["red-square"][0]
    revised = [*prefix[:image_at], gate.IMAGE_ID, *prefix[image_at + picture:], *history[:64], *paper[2:]]
    forced = tokenizer.encode(" Red. The square is filled with red. " +
                              "The color is uniform from the center to the outside edges. " * 6,
                              parse_special=False)
    for label in ("resumed", "straight"):
        if label == "straight":
            mode(engine, 16, resume=True)
        offset = proof_offset()
        reuse, pos, unfinished, ms = read(engine, pictures, revised, ("red-square",))
        gate.require(reuse == (cut if label == "resumed" else 0) and not unfinished and 0 < pos - old_end <= 256,
                     f"{label}: wrong saved prefix {reuse}, position {pos}, boundary {unfinished}")
        if label == "resumed":
            evidence = text_bulk_log(offset)
            gate.require(evidence and evidence[0] == (32, cut, 1),
                         f"missing 32-row bulk read at the stop ({cut}), got {evidence}")
            gate.report(f"PASS stopped read 32-row bulk at {cut}")
        engine.control(f"VPSTATE {label} {old_end}")
        score(engine, label, revised[-1], forced)
        gate.report(f"PASS {label} stop={cut} fence={old_end} prompt_ms={ms:.1f}")

    passed = True
    for kind in ("win", "cmp", "key"):
        okay, detail = compare_state(OUT / f"straight.{kind}", OUT / f"resumed.{kind}", kind)
        gate.report(f"{'PASS' if okay else 'FAIL'} stopped read stored {detail}")
        passed &= okay
    straight, resumed = (rows(OUT / f"{arm}.f32", len(forced)) for arm in ("straight", "resumed"))
    distance, cost = score_rows(straight, resumed, np.asarray(forced))
    kl = distance.mean()
    nll_ok, nll = nll_check(cost)
    gate.require(passed and kl <= KL_LIMIT and nll_ok,
                 f"stopped read differed after the old end (mean KL {kl:.7g}, {nll})")
    gate.report(f"PASS stopped read stored rows and {len(forced)} fixed tokens mean_KL={kl:.7g} {nll}")


def continuation(tokenizer, name):
    opening = ("The verification label reads forty two. " if name == "screenshot" else
               "The drawing labels the valve C4 and the drain seventeen. ")
    paragraph = ("The label uses dark letters against a light background. Check each character in order. "
                 "Keep a record of the printed number and the location where it appears. "
                 "A clear report names the object and the label first, then describes the surrounding marks. ")
    words = (opening + paragraph * 12).split()[:500]
    gate.require(len(words) == 500, "short fixed continuation")
    return tokenizer.encode(" " + " ".join(words), parse_special=False)


def accuracy(engine, pictures, tokenizer, placement):
    history = tokenizer.encode(
        ("The owner inventory lists garden tools, lengths of pipe and notes from the last visit. "
         "Write down what needs inspection before the next delivery. ") * 100, parse_special=False)
    gate.require(len(history) >= TEXT_ROWS, "short text calibration prompt")
    cases = {}
    for name, (question, _) in CASES.items():
        ids = gate.prompt([gate.image(name), gate.text(question)])
        image_at = ids.index(gate.IMAGE_ID)
        words = continuation(tokenizer, name)
        gate.require(len(words) >= FAULT_ROWS, "short fixed accuracy continuation")
        text_ids = [*ids[:image_at], *history[:TEXT_ROWS], *ids[image_at + 1:]]
        cases[name] = ids, words
        for arm, prompt, names, width, read_mode in (
            ("windows", ids, (name,), 16, 0),
            ("text-windows", text_ids, (), 16, 2),
            ("text-bulk", text_ids, (), 16, 0),
            ("bulk", ids, (name,), 0, 0),
        ):
            mode(engine, width)
            offset = proof_offset()
            _, _, fence, ms = read(engine, pictures, prompt, names, read_mode)
            gate.require(not fence, f"{name}: read was unfinished")
            bulk_evidence(offset, pictures.records[name][0] if arm == "bulk" else 0)
            if arm.startswith("text-"):
                bulk_rows = sum(n for n, _, _ in text_bulk_log(offset))
                expected = TEXT_ROWS <= bulk_rows < len(text_ids) if arm == "text-bulk" else bulk_rows == 0
                gate.require(expected, f"{name}/{arm}: incorrect text bulk row count {bulk_rows}")
            score(engine, f"{name}-{arm}", prompt[-1], words)
            gate.report(f"PASS {name}/{arm} alone prompt_ms={ms:.1f} fixed_tokens={len(words)}")

    ids, words = cases["screenshot"]
    fixed = words[:FAULT_ROWS]
    faults = ("text-bias", "engram", "other-lane")
    for fault, name in enumerate(faults, 1):
        mode(engine, 0, fault)
        if fault == 3:
            engine.control("VPDECOY " + pictures.make(ids, ("other",), count=1))
        offset = proof_offset()
        read(engine, pictures, ids, ("screenshot",))
        bulk_evidence(offset, pictures.records["screenshot"][0], fault)
        score(engine, f"screenshot-{name}", ids[-1], fixed)
    gate.require(engine.query("VDPLAN") == placement, "expert placement changed in pinned score arms")

    mode(engine, 16)
    engine.send("VPMOVE " + ",".join(map(str, [0, *history[600:728]])))
    _, result = engine.receive(monotonic() + 20)
    tag, moved, stage0, stage1 = result.split()
    gate.require(tag == "VPMOVE", result)
    moved, stage0, stage1 = map(int, (moved, stage0, stage1))
    gate.require(moved > 0 and stage0 + stage1 >= moved, "the moved control did not change resident experts")
    new_placement = engine.query("VDPLAN")
    gate.require(new_placement != placement, "moved control reported the pinned placement")
    gate.report(f"PASS moved-expert control residents_added={moved} flips_by_stage={stage0},{stage1}")
    for name, (ids, words) in cases.items():
        mode(engine, 16)
        read(engine, pictures, ids, (name,))
        score(engine, f"{name}-moved", ids[-1], words)
    gate.require(engine.query("VDPLAN") == new_placement, "residency changed within the moved control")

    passed = True
    pooled = []
    for name, (_, words) in cases.items():
        n = len(words)
        base, bulk, moved, text_base, text_bulk = (
            rows(OUT / f"{name}-{arm}.f32", n)
            for arm in ("windows", "bulk", "moved", "text-windows", "text-bulk")
        )
        text_rounding, _ = score_rows(text_base, text_bulk)
        moved_rounding, _ = score_rows(base, moved)
        distance, cost = score_rows(base, bulk, np.asarray(words))
        pooled.append((distance, cost, text_rounding, moved_rounding))
        okay, detail = judge_prefix(distance[:FAULT_ROWS], cost[:FAULT_ROWS])
        gate.report(f"{'PASS' if okay else 'FAIL'} {name} accuracy fixed_tokens={FAULT_ROWS} {detail}")
        passed &= okay
        if name == "screenshot":
            for fault in faults:
                attempt = rows(OUT / f"{name}-{fault}.f32", FAULT_ROWS)
                bad, _ = score_rows(base, attempt)
                okay, detail = judge_fault(bad, distance[:FAULT_ROWS], text_rounding[:FAULT_ROWS])
                gate.report(f"{'PASS' if okay else 'FAIL'} planted {fault} fixed_tokens={FAULT_ROWS} "
                            f"{detail}")
                passed &= okay
    combined = [np.concatenate(values) for values in zip(*pooled)]
    okay, detail = judge(*combined)
    gate.report(f"{'PASS' if okay else 'FAIL'} combined accuracy fixed_tokens={len(combined[0])} {detail}")
    return passed and okay


def answers_and_company(engine, pictures, tokenizer, arm, width):
    count, mixed_tokens = 128, 400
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
            marker = f"Start with the exact word {gate.MARKERS[lane]}."
            if lane == 5:
                writer = gate.prompt([gate.image("other"), gate.text(
                    f"{marker} Give the verification label's number next. {gate.LONG_REPLY}")])
                writers.append(pictures.make(writer, ("other",), count=mixed_tokens, lane=lane))
            else:
                writer = gate.prompt(f"{marker} {gate.LONG_REPLY}")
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
        pictured_rows = pictures.records[name][0] + pictures.records["other"][0]
        bulk_evidence(offset, 0 if width else pictured_rows, beside=width == 0)
        first = active[6].times[0]
        gate.require(all(r.times[0] <= first < r.times[-1] for lane, r in active.items() if lane < 6),
                     f"{name}/{arm}: six writers did not overlap the picture read")
        for lane, r in active.items():
            markers = set(gate.MARKER.findall(tokenizer.decode(r.ids)))
            gate.require(markers == {gate.MARKERS[lane]}, f"lane marker mismatch in {name}/{arm}, lane {lane}")
            if lane >= 5:
                words = ("97",) if lane == 5 else expected
                alien = expected if lane == 5 else ("97",)
                answer = gate.known_answer(tokenizer, name, r, words)
                gate.require(not any(re.search(rf"\b{word}\b", answer, re.I) for word in alien),
                             f"{name}/{arm} lane {lane}: another lane's picture answer {answer!r}")
            gate.report(f"PASS {name}/{arm} beside writers lane={lane} {r.timing()}")
        gate.report(f"PASS {name}/{arm} beside six writers prompt_ms={batch_prompt_ms(offset, 6):.1f} "
                    f"first_s={first - started:.3f}")


def matched_text(engine, folder, tokenizer):
    engine.control("PROOFPLAN")
    placement = (folder / "placement.txt").read_bytes()
    gate.require(len(placement.splitlines()) == 48, "incomplete expert placement report")
    force = tokenizer.encode(" The report checks the measurements, records the result and lists the next steps.",
                             parse_special=False)
    history = ("The report lists ready equipment, replaced fittings, test dates and recorded measurements. " * 360)
    prompts = ("Summarize the state of the inspection.",
               "List the five tools needed to measure pressure.",
               "Write a Python function to merge two adjacent intervals.",
               "Explain why freezing can break an outdoor valve.",
               history + "Summarize the inspection in three sentences.")
    scores = []
    for index, prompt in enumerate(prompts):
        csv = ",".join(map(str, [*gate.prompt(prompt), *force]))
        name = f"matched-{index}"
        engine.send(f"SCORE {name} {len(force)} 16 {csv}")
        _, line = engine.receive(monotonic() + 25)
        tag, label, count, tokens = line.split()
        ids = list(map(int, tokens.split(",")))
        gate.require((tag, label, int(count), len(ids)) == ("SCORED", name, len(force) + 16, 16), line)
        path = folder / f"{name}.f32"
        with path.open("rb") as logits:
            gate.require(os.fstat(logits.fileno()).st_size == int(count) * 129280 * 4, "short matched logit file")
            scores.append((ids, hashlib.file_digest(logits, "sha256").hexdigest()))
    engine.control("PROOFPLAN")
    gate.require((folder / "placement.txt").read_bytes() == placement, "expert placement changed during matched text")
    return placement, scores


def checked(name, work):
    try:
        work()
    except Exception as error:
        gate.report(f"VERDICT {name} FAIL {error}")
        return False
    gate.report(f"VERDICT {name} PASS")
    return True


def pictured(engine, env, cards, tokenizer, resume_only):
    make_inputs()
    with gate.process("worker", gate.worker_command(), {**env, "CUDA_VISIBLE_DEVICES": cards[2]}) as worker:
        gate.require(worker.receive(monotonic() + 35)[1] == "READY 5120", "encoder is not ready")
        pictures = Pictures(worker)
        pictures.encode("red-square")
        resume = checked("RESUME", lambda: resume_proof(engine, pictures, tokenizer))
        if resume_only:
            for check in ("WINDOWS", "PICTURE_BULK", "ACCURACY"):
                gate.report(f"VERDICT {check} SKIP resume-only run")
            return resume

        for name in ("screenshot", "plan", "other"):
            pictures.encode(name)
        gate.require(pictures.records["screenshot"][0] == pictures.records["other"][0] == 968,
                     "screenshot and the other lane's picture must each have 968 rows")
        placement = engine.query("VDPLAN")

        def answers(arm, width):
            answers_and_company(engine, pictures, tokenizer, arm, width)
            gate.require(engine.query("VDPLAN") == placement, "expert placement changed during answer and speed panels")

        def scores():
            gate.require(accuracy(engine, pictures, tokenizer, placement), "accuracy or a planted-fault check failed")

        windows = checked("WINDOWS", lambda: answers("windows", 16))
        bulk = checked("PICTURE_BULK", lambda: answers("bulk", 0))
        numeric = checked("ACCURACY", scores)
    return resume and windows and bulk and numeric


def main():
    env, args, cards = gate.settings("1")
    env["SFNX_PROOF_DIR"] = str(OUT)
    tokenizer = gate.load_tokenizer(ROOT / "data/tokenizer-ds41")
    resume_only = os.environ.get("PICTURE_BULK_CHECK") == "resume"
    if not resume_only:
        reference = OUT / "join8c"
        reference.mkdir(exist_ok=True)
        gate.DEADLINE = START + 420
        try:
            with gate.process("join8c", [str(ROOT / "bin/sfnx-join8c-proof"), *args],
                              {**env, "SFNX_PROOF_DIR": str(reference)}) as old:
                gate.report(f"PASS text/join8c load {gate.ready(old):.1f}s")
                baseline = matched_text(old, reference, tokenizer)
        except Exception as error:
            gate.report(f"VERDICT TEXT FAIL join8c reference: {error}")
            return False
        gate.validate_log("join8c.stderr")
    else:
        gate.report("VERDICT TEXT SKIP resume-only run")

    env.update(FNX_DS41_VISION_BULK="1", FNX_DS41_VISION_RESUME_BULK="1")
    with gate.process("engine", [str(ROOT / "bin/sfnx-picture-bulk-proof"), *args], env) as engine:
        gate.report(f"PASS engine load {gate.ready(engine):.1f}s")
        if not resume_only:
            def compare():
                placement, scores = matched_text(engine, OUT, tokenizer)
                gate.require(placement == baseline[0], "matched text resident experts or widths differ")
                gate.require(scores == baseline[1], "matched text logits or greedy token IDs differ")
                gate.report("PASS matched text placement, bitwise logits and greedy IDs for five prompts")

            if not checked("TEXT", compare):
                return False
        gate.DEADLINE = START + 1140
        passed = pictured(engine, env, cards, tokenizer, resume_only)
    gate.validate_log("engine.stderr")
    gate.report("VERDICT ENGINE PASS")
    return passed


if __name__ == "__main__":
    try:
        passed = main()
    except Exception as error:
        gate.report(f"VERDICT SLOT FAIL {error}")
        raise SystemExit(1)
    raise SystemExit(0 if passed else 1)
