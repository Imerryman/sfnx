"""One Q2 load. Drive raw engine records so the comparison uses emitted IDs."""
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import re
import struct
import subprocess
import sys
from threading import Thread
from time import monotonic

from tools.ids_prompt import ds41_ids
from front.server import load_tokenizer

ROOT = Path.cwd()
OUT = Path(os.environ.get("VD_OUT", "/out"))
IMAGE_ID = 129264
REPLY = 200
DEADLINE = monotonic() + 570
# Q2 short-read gate 1226-124107-gate, served vs moved: p95 of the
# top-two gap shift was 0.1013 logits for the 53 near ties (odds at most 1.25:1).
TEXT_CONTROL_GAP_CAP = 0.10
WORDS = ("Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf", "Hotel")
MARKERS = tuple(f"Lane{word}" for word in WORDS)
MARKER = re.compile(r"\bLane(?:" + "|".join(WORDS) + r")\b")
LONG_REPLY = "Then give a comma-separated list of at least 300 distinct garden plants. Keep listing plants without a conclusion."
TOOL = {"name": "inspect", "description": "Get a second picture", "parameters": {"type": "object", "properties": {}}}


class OpenTextControl(Exception):
    """The text control cannot calibrate the picture identity check."""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def report(line):
    print(line, flush=True)
    with (OUT / "summary.txt").open("a") as file:
        print(line, file=file)


class Wire:
    def __init__(self, child, name, log):
        self.child, self.name, self.log = child, name, log
        self.lines = Queue()
        self.reader = Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        for line in self.child.stdout:
            line = line.strip()
            print(line, file=self.log, flush=True)
            self.lines.put((monotonic(), line))
        self.lines.put((monotonic(), None))

    def send(self, line):
        self.child.stdin.write(line + "\n")
        self.child.stdin.flush()

    def receive(self, until):
        remaining = min(until, DEADLINE) - monotonic()
        try:
            if remaining <= 0:
                raise Empty
            stamp, line = self.lines.get(timeout=remaining)
        except Empty as error:
            raise TimeoutError(f"{self.name} timed out") from error
        require(line is not None, f"{self.name} exited before its reply")
        require(not line.startswith("ERR "), f"{self.name}: {line}")
        return stamp, line

    def control(self, command, reply=None):
        self.send(command)
        _, line = self.receive(monotonic() + 12)
        if reply is None:
            reply = command.split()[0] + " OK"
        require(line == reply, f"{command}: expected {reply!r}, got {line!r}")

    def query(self, command):
        self.send(command)
        _, line = self.receive(monotonic() + 12)
        tag, *data = line.split()
        require(tag == command and data, f"{command}: unexpected {line!r}")
        return list(map(int, data))


@contextmanager
def process(name, argv, env):
    with (OUT / f"{name}.stderr").open("w") as errors, (OUT / f"{name}.wire").open("w") as log:
        with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                              env=env, text=True, bufsize=1) as child:
            wire = Wire(child, name, log)
            try:
                yield wire
                wire.send("QUIT")
                require(child.wait(timeout=6) == 0, f"{name} failed at shutdown")
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                wire.reader.join(timeout=2)


@dataclass(frozen=True)
class DraftCounts:
    offered: int = 0
    accepted: int = 0
    rejected: int = 0

    def __post_init__(self):
        require(min(self.offered, self.accepted, self.rejected) >= 0 and
                self.accepted + self.rejected <= self.offered, f"invalid draft counts {self}")

    def __str__(self):
        return f"{self.offered}/{self.accepted}/{self.rejected}"


@dataclass
class Reply:
    ids: list = field(default_factory=list)
    times: list = field(default_factory=list)
    gaps: list = field(default_factory=list)
    accepted: int = 0
    offered: int = 0
    reused: int = 0
    finish: str = ""
    block: DraftCounts | None = None
    lookup: DraftCounts | None = None

    def read_counts(self, values):
        require(len(values) == 6 and self.block is None, "missing or repeated draft-source counts")
        self.block = DraftCounts(*map(int, values[:3]))
        self.lookup = DraftCounts(*map(int, values[3:]))

    def require_counts(self):
        require(self.block is not None and self.lookup is not None, "missing draft-source counts")
        require(self.block.offered + self.lookup.offered == self.offered and
                self.block.accepted + self.lookup.accepted == self.accepted, "draft-source counts disagree with totals")

    def timing(self):
        span = max(self.times[-1] - self.times[0], 1e-6)
        pause = max(b - a for a, b in zip(self.times, self.times[1:]))
        return f"{(len(self.ids)-1)/span:.2f} tok/s longest_pause={pause:.3f}s DSpark(O/A/R)={self.block} lookup(O/A/R)={self.lookup}"


def solo(engine, command, count, trace=True, cancel=False):
    engine.send(command)
    reply = Reply()
    until = monotonic() + 55
    while True:
        stamp, line = engine.receive(until)
        tag, *v = line.split()
        if tag == "T":
            reply.ids.append(int(v[0]))
            reply.times.append(stamp)
        elif tag == "VDGAP":
            best, runner = map(int, v[:2])
            gap = float(v[2])
            require(trace and best != runner and math.isfinite(gap) and gap >= 0, f"invalid margin {line}")
            reply.gaps.append((best, runner, gap))
        elif tag == "VDSOLO":
            reply.read_counts(v)
        elif tag == "DONE":
            n, _, _, _, reply.finish, accepted, offered, reused = v
            require(int(n) == len(reply.ids) == count, f"expected {count} output IDs: {line}")
            reply.accepted, reply.offered, reply.reused = map(int, (accepted, offered, reused))
            reply.require_counts()
            expected_finish = "cancel" if cancel else "length"
            require(reply.finish == expected_finish, f"expected {expected_finish}: {line}")
            require(len(reply.gaps) == (count if trace else 0), "missing or extra token margins")
            require(all(best == token or (gap == 0 and runner == token)
                        for token, (best, runner, gap) in zip(reply.ids, reply.gaps)),
                    "recorded top logits do not agree with the emitted greedy tokens")
            return reply
        else:
            require(tag in ("PP", "RESUME"), f"unexpected solo wire line {line}")


class Pictures:
    def __init__(self, worker):
        self.worker = worker
        self.records = {}

    def encode(self, name):
        if name not in self.records:
            path = ROOT / "pictures" / f"{name}.png"
            into = OUT / f"{name}.sve"
            self.worker.send(f"ENC {path} {into}")
            _, line = self.worker.receive(monotonic() + 45)
            tag, n, nx, ny, ms = line.split()
            n = int(n)
            data = into.read_bytes()
            require(tag == "OK" and (n, int(nx), int(ny)) == (n, n, 1) and 4 <= n <= 1024
                    and len(data) == 20 + n * 5120 * 4
                    and struct.unpack_from("<5i", data) == (0x31455653, n, n, 1, 5120),
                    f"invalid encoder output: {line}")
            self.records[name] = (n, into, hashlib.sha256(path.read_bytes()).hexdigest()[:16])
            report(f"PASS encoder {name} rows={n} encoder_ms={ms}")

    def make(self, ids, names=(), *, count=REPLY, lane=None, ckpt=0):
        wire_ids = []
        keys, files = [], []
        seen = iter(names)
        for token in ids:
            if token != IMAGE_ID:
                wire_ids.append(token)
                continue
            name = next(seen, None)
            require(name is not None, "more picture positions than records")
            self.encode(name)
            n, path, key = self.records[name]
            wire_ids.extend([token] * n)
            keys.append(key)
            files.append(path)
        require(next(seen, None) is None and wire_ids[-1] != IMAGE_ID, "picture position or text anchor missing")
        verb = "GEN" if lane is None else "BGEN"
        if files:
            verb += "I"
        options = ["temperature=0", "seed=1", f"ckpt={int(ckpt)}"]
        if lane is not None:
            options.insert(0, f"number={lane + 1}")
        if files:
            target = files[0]
            if len(files) > 1:
                target = OUT / ("-".join(names) + ".sve")
                target.write_bytes(b"".join(path.read_bytes() for path in files))
            options.extend(["img_keys=" + ",".join(keys), str(target)])
        return " ".join([verb, *([] if lane is None else [str(lane)]), str(count),
                         *options, ",".join(map(str, wire_ids))])


def text(value):
    return {"type": "text", "text": value}


def image(name):
    return {"type": "image_url", "image_url": {"url": str(ROOT / "pictures" / f"{name}.png")}}


def prompt(parts):
    return ds41_ids({"messages": [{"role": "user", "content": parts}]}, effort="none")


def known_answer(tokenizer, name, reply, wanted):
    first_words = tokenizer.decode(reply.ids)[:100]
    require(all(re.search(rf"\b{word}\b", first_words, re.I) for word in wanted),
            f"{name}: wrong answer {first_words!r}")
    return first_words


def first_difference(on, off, allowance=None):
    require(len(on.ids) == len(off.ids), "unequal reply lengths")
    for i, (drafted, plain) in enumerate(zip(on.ids, off.ids)):
        if drafted == plain:
            continue
        top, runner, gap = off.gaps[i]
        if allowance is None and gap > TEXT_CONTROL_GAP_CAP:
            raise OpenTextControl(f"text control row {i}: target gap {gap:.9g} exceeds the {TEXT_CONTROL_GAP_CAP:.2f}-logit cap")
        limit = gap if allowance is None else allowance
        require({top, runner} == {plain, drafted} and gap <= limit,
                f"row {i}: on={drafted} off={plain} off top two={top},{runner} gap={gap:.9g} limit={limit:.9g}")
        return i, gap
    return None


def draft_gate(pictured, enabled, reply):
    reply.require_counts()
    if pictured and enabled:
        require(reply.block.offered >= 50 and reply.block.accepted > 0 and reply.block.rejected > 0,
                f"needed >=50 DSpark offers with accepts and rejects; DSpark(O/A/R)={reply.block} lookup={reply.lookup}")
    if pictured and not enabled:
        require(reply.accepted == reply.offered == 0, f"drafts with switch off: {reply.accepted}/{reply.offered}")


def text_control(engine, pictures, ids):
    engine.control("VDTRACE 1")
    engine.control("VDRESET")
    engine.control("VDNOSPEC 1")
    plain = solo(engine, pictures.make(ids), REPLY)
    require(plain.offered == 0, "the target-only text control still drafted")
    engine.control("VDRESET")
    engine.control("VDNOSPEC 0")
    drafted = solo(engine, pictures.make(ids), REPLY)
    engine.control("VDTRACE 0")
    require(drafted.block.offered > 0, "the speculative text control offered no DSpark drafts")
    difference = first_difference(drafted, plain)
    report(f"PASS text-control speculative/target-only {difference or 'identical'}")
    return difference[1] if difference else -1.0


def solos(engine, pictures, tokenizer, fixtures, enabled):
    mark = "on" if enabled else "off"
    run = {}
    engine.control("VDTRACE 1")
    for name, (ids, names, wanted) in fixtures.items():
        engine.control("VDRESET")
        boundary = ""
        if name.startswith("tool-"):
            # Keep the exact prefix through the same window shape in both
            # arms, and park it only for the restored variant.
            _, second = [i for i, token in enumerate(ids) if token == IMAGE_ID]
            cut = second + 5   # both pictures and four text rows immediately behind the second
            require(cut < len(ids) and len(ids) - second - 1 < 128,
                    "tool restore must keep the second picture within the draft look-back")
            prefix = ids[:cut]
            require(prefix[-1] != IMAGE_ID, "tool prefix needs a text anchor")
            solo(engine, pictures.make(prefix, names, count=1, ckpt=1), 1)
            kept, unfinished = engine.query("VDPOINT")
            expected = cut + sum(pictures.records[name][0] - 1 for name in names)
            require(kept == expected and kept > 1024 and not unfinished,
                    "tool prefix did not reach the park point after both pictures")
            if name == "tool-restored":
                engine.control("VDPARK", f"VDPARK {kept}")
        elif name == "stopped-read":
            engine.control("VDSTOPNEXT")
            solo(engine, pictures.make(ids, count=1), 0, cancel=True)
            kept, unfinished = engine.query("VDPOINT")
            require(0 < kept + 1 < unfinished == len(ids) - 1, f"did not stop a bulk read: {kept}/{unfinished}")
            at = (kept + unfinished) // 2
            boundary = f" stopped_at={kept} read_to={unfinished} picture_at={at}"
            ids = ids[:at] + [IMAGE_ID] + ids[at:]
        else:
            kept = 0
        try:
            reply = solo(engine, pictures.make(ids, names, ckpt=name.startswith("tool-")), REPLY)
            require(reply.reused == kept, f"wanted {kept} reused rows, saw {reply.reused}")
            if name == "tool-restored":
                engine.control("VDRESTORE")
            known_answer(tokenizer, name, reply, wanted)
            draft_gate(bool(names), enabled, reply)
        except Exception as error:
            raise ValueError(f"{mark}/{name}: {error}") from error
        run[name] = reply
        report(f"PASS {mark}/{name} tokens={len(reply.ids)} reused={kept}{boundary} {reply.timing()}")
    engine.control("VDTRACE 0")
    a, b = run["tool-straight"], run["tool-restored"]
    require((a.ids, a.block, a.lookup) == (b.ids, b.block, b.lookup),
            f"{mark}: restore changed IDs or draft counts: DSpark {a.block} vs {b.block}, lookup {a.lookup} vs {b.lookup}")
    report(f"PASS {mark}/restore parity, ring and IDs; DSpark(O/A/R)={a.block} lookup(O/A/R)={a.lookup}")
    return run


def collect_batch(engine, active, count, until, trace=False):
    finished = set()
    while len(finished) < len(active):
        stamp, line = engine.receive(until)
        body, hashmark, number = line.rpartition(" #")
        require(hashmark and int(number) - 1 in active, f"unattributed mixed record: {line}")
        lane = int(number) - 1
        reply = active[lane]
        tag, *values = body.split()
        require(lane not in finished, f"mixed lane {lane} wrote after its end")
        if tag in ("T", "BT"):
            require(tag == "T" or int(values[0]) == lane, f"wrong token lane: {line}")
            reply.ids.append(int(values[-1]))
            reply.times.append(stamp)
        elif tag == "VDBATCH":
            require(int(values[0]) == lane, f"wrong draft-count lane: {line}")
            reply.read_counts(values[1:])
        elif tag == "BDONE":
            slot, n, reason, _, accepted, offered, *_ = values
            require(int(slot) == lane and reason == "length" and len(reply.ids) == count and
                    int(n) in (count, count - 1), f"invalid completion: {line}")
            reply.accepted, reply.offered = map(int, (accepted, offered))
            if trace or reply.block is not None:
                reply.require_counts()
            finished.add(lane)
        elif tag == "BADM":
            require(list(map(int, values)) == [lane, 1], f"unexpected admission: {line}")
        else:
            require(tag in ("PP", "RESUME", "DONE", "BWAIT"), f"unexpected mixed wire line {line}")


def mixed(engine, pictures, tokenizer, enabled, screen=False):
    engine.control("VDRESET")
    active = {i: Reply() for i in range(7 if screen else 8)}
    until = monotonic() + 65
    requests = []
    for lane in active:
        name = ("red-square", "arrow")[lane-6] if lane >= 6 else ""
        if screen and lane == 6:
            name = "screenshot"   # the six writers already have their requests
        question = {"red-square": "What color is the square?", "arrow": "Which way is the arrow pointing?",
                    "screenshot": "What is the verification label?"}.get(name, "")
        ask = f"Start with the exact word {MARKERS[lane]}. {question} {LONG_REPLY}"
        ids = prompt([image(name), text(ask)] if name else ask)
        requests.append((ids, (name,) if name else ()))
    for lane, (ids, names) in enumerate(requests):
        engine.send(pictures.make(ids, names, lane=lane))
    collect_batch(engine, active, REPLY, until, trace=True)
    overlap = max(r.times[0] for r in active.values()), min(r.times[-1] for r in active.values())
    for lane, reply in active.items():
        require(any(overlap[0] <= t <= overlap[1] for t in reply.times), f"lane {lane} missed the common overlap")
        first_words = known_answer(tokenizer, MARKERS[lane], reply,
                                   (("42",) if screen else (("red",), ("right",))[lane-6]) if lane >= 6 else ())
        require(set(MARKER.findall(tokenizer.decode(reply.ids))) == {MARKERS[lane]}, f"cross-lane answer: {first_words!r}")
        if lane >= 6:
            require((reply.block.offered > 0 if enabled else reply.offered == 0),
                    f"picture lane {lane} DSpark(O/A/R)={reply.block} lookup(O/A/R)={reply.lookup}")
        tag = "screenshot" if screen else ("on" if enabled else "off")
        report(f"PASS {tag}/mixed {'text' if lane < 6 else 'picture'} {MARKERS[lane]} {reply.timing()}")


def fixtures(tokenizer):
    red = [image("red-square"), text("What color is the square? " + LONG_REPLY)]
    history = ("Record of the earlier inspection. This inventory lists the shrubs, grasses and other plants "
               "near the old north wall. The next inspection will cover the garden.\n") * 90
    messages = [
        {"role": "user", "content": [image("red-square"), text(history + "Call inspect for the next picture.")]},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "inspect-1", "type": "function", "function": {"name": "inspect", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "inspect-1", "content": [text("Here is the arrow."), image("arrow")]},
        {"role": "user", "content": "Say the square's color and the arrow's direction in your first sentence. " + LONG_REPLY},
    ]
    tool = ds41_ids({"messages": messages, "tools": [{"type": "function", "function": TOOL}]}, effort="none")
    history_ids = (tokenizer.encode(history, parse_special=False) * 10)[:12288]
    require(len(history_ids) == 12288, "long fixture did not reach the required read size")
    suffix = prompt("What color is the square? " + LONG_REPLY)
    require(suffix[:2] == [0, 128803], "long fixture needs the DeepSeek user opening")
    long_ids = suffix[:2] + history_ids + suffix[2:]
    return {
        "picture-anchor": (prompt(red), ("red-square",), ("red",)),
        "tool-straight": (tool, ("red-square", "arrow"), ("red", "right")),
        "tool-restored": (tool, ("red-square", "arrow"), ("red", "right")),
        "stopped-read": (long_ids, ("red-square",), ("red",)),
    }


def settings(drafts):
    profile = json.loads((ROOT / "q2-profile.json").read_text())
    model = os.environ.get("MODEL", profile["args"][profile["args"].index("--native") + 1])
    require("q2" in Path(model).name.lower(), "this proof expects the Q2 model")
    cards = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    require(len(cards) == 8, "this proof expects eight cards")
    env = {key: os.environ[key] for key in ("PATH", "HOME", "LANG", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE",
                                           "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")
           if key in os.environ}
    env.update({key: str(value) for key, value in profile["env"].items()})
    env.update(FNX_DS41_ADAPT="0", FNX_DS41_VISION_DRAFTS=drafts, FNX_DS41_VISION_RESERVE_MIB="2560",
               TMPDIR=str(OUT), LD_LIBRARY_PATH=f"{ROOT}/lib/sm70:/usr/local/cuda/lib64")
    args = ["--serve", *profile["args"], "--native", model, "--vision"]
    return env, args, cards


def ready(engine):
    loaded = monotonic()
    while not engine.receive(loaded + 180)[1].startswith("READY "):
        pass
    return monotonic() - loaded


def drafts(engine, worker, tokenizer, cases, off_passed=None, screenshot=False):
    require(worker.receive(monotonic() + 35)[1] == "READY 5120", "worker not ready")
    pictures = Pictures(worker)
    for name in ("red-square", "arrow"):
        pictures.encode(name)
    placement = engine.query("VDPLAN")
    engine.control("VDMODE 0")
    off = solos(engine, pictures, tokenizer, cases, False)
    mixed(engine, pictures, tokenizer, False)
    require(engine.query("VDPLAN") == placement, "resident experts, widths or move counters changed in the off arm")
    if off_passed:
        off_passed()

    control = prompt("Call the color red by its name. " + LONG_REPLY)
    limit = text_control(engine, pictures, control)
    engine.control("VDMODE 1")
    on = solos(engine, pictures, tokenizer, cases, True)
    for name in cases:
        difference = first_difference(on[name], off[name], limit)
        report(f"PASS {name} on/off greedy {difference or 'identical'}")
    mixed(engine, pictures, tokenizer, True)
    if screenshot and os.environ.get("SCREENSHOT") == "1" and DEADLINE - monotonic() >= 70:
        mixed(engine, pictures, tokenizer, True, screen=True)
    require(engine.query("VDPLAN") == placement, "resident experts, widths or move counters changed")
    report("PASS fixed residency for both arms")


def worker_command():
    return [str(ROOT / "bin/sfnx-vision-ds41-sm70"), "--mmproj", str(ROOT / "models/mmproj-F16.gguf"),
            "--flash-attn", "off", "--gpu"]


def validate_log(log, startup=None):
    engine_log = (OUT / log).read_text(errors="replace")
    if startup is not None:
        enabled = "FNX_DS41_VISION_DRAFTS=1, picture drafts enabled" in engine_log
        require(enabled == startup, "unexpected vision draft startup state")
    require(not re.search(r"\bDSpark:", engine_log), f"DSpark: diagnostic in {log}")


def main():
    env, args, cards = settings("1")
    tok = load_tokenizer(ROOT / "data/tokenizer-ds41")
    cases = fixtures(tok)
    engine_args = [str(ROOT / "bin/sfnx-vision-draft-proof"), *args]
    with process("engine", engine_args, env) as engine:
        report(f"PASS single engine load {ready(engine):.1f}s")
        with process("worker", worker_command(), {**env, "CUDA_VISIBLE_DEVICES": cards[2]}) as worker:
            drafts(engine, worker, tok, cases, screenshot=True)
    validate_log("engine.stderr", startup=True)
    report("PASS clean DSpark log")


if __name__ == "__main__":
    try:
        main()
    except OpenTextControl as exc:
        report(f"VERDICT B OPEN {exc}")
        sys.exit(2)
    except (OSError, ValueError, TimeoutError, subprocess.TimeoutExpired) as exc:
        report(f"FAIL {exc}")
        sys.exit(1)
