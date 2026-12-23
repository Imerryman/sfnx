#!/usr/bin/env python3
"""placement.py: which experts DeepSeek has in VRAM when it starts (FNX_EXPERT_ROUTES), from picks the engine wrote down.

    python3 serve/ds41/placement.py OUT.bin --cards eight --cut 22 SOURCE=WEIGHT...
    python3 serve/ds41/placement.py --check FILE.bin --cards six [SOURCE...]        writes nothing

A SOURCE is
    data/expert-routes-ds41.bin   a placement: today's, or one made here from a single source, which then stands for it
    RUN/routes.txt                decode windows (FNX_DS41_ROUTE_LOG); RUN/routes.txt.zst: its parts routes.txt.000.zst and on
    RUN/picks.bin                 prompts read in bulk (FNX_DS41_BULK_PICKS)
and SOURCE@FROM-TO a part of it: lines FROM up to TO of a log, or the reads whose rows begin at those positions of their
conversation; SOURCE@FILE takes such parts from a file, two numbers a line. So an exercise or a session is left out, to be judged on.

An expert's score is the weighted power mean of the shares it has of its layer's picks in the sources, however long they are. --power 1
is their average; the default favours an expert that many kinds of text use over one that a single kind uses a lot. Only the last
FNX_DS41_ADAPT_BACKED residents of a layer may ever leave again (docs/ds41-speed.md), so most of a start stays, and what a single kind
wants the engine brings in by itself. A kind of text that no source has gains nothing, and may lose.

The file is a ranking, and that is all the engine takes from it: a stage's cards hold as many of the first as they have room for. One
file serves any cards and any cut; --cards and --cut only say what it comes to there.

Refused, with nothing written: a source that is empty or cut short, a part of a log that is missing, and picks that are not six a row
in each of 40 layers of 384 experts. Not noticed: picks of another checkpoint with the same shapes. What was written is read back and
ranked as the engine does it (pool_rank in src/ds41_tier.cu; test_placement.py runs both)."""
import argparse
import array
import collections
import hashlib
import itertools
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

NL, NE, TOPK = 40, 384, 6                  # layers, experts, picks a row
MAX_ROWS = 16                              # a decode window's
EXPERT_BYTES = 3 * 5120 * 2304 // 32 * 17
UNIT = 1 << 31                             # what a layer's counts add up to in the file
POWER = 0.25
# Experts in VRAM by stage. Six cards: a load of 2026-12-23 ("ds41 budget: card 0 ... + 3856 resident experts"). Eight, 2x32 + 2x16 GB
# a stage, the drafter on card 4, K/V for 786,432 positions: the planner's arithmetic, until a load has said.
RESIDENTS = {("six", 27): (3856, 1335), ("eight", 20): (4440, 3930), ("eight", 22): (4400, 3960)}
TODAY = Path(os.path.normpath(Path(__file__).resolve().parent / "../../data/expert-routes-ds41.bin"))   # (in the bench's folder: none)


def refuse(why):
    raise SystemExit(f"placement: {why}")


# ---- what the engine reads
def read_placement(path):
    """tier::read_profile: [decode | prompt][layer][expert], u32, not a byte more or less. The engine ranks by the first half alone."""
    b = Path(path).read_bytes()
    if len(b) != 2 * NL * NE * 4:
        refuse(f"{path}: {len(b)} bytes, a placement has {2 * NL * NE * 4}")
    a = array.array("I", b)
    if sys.byteorder == "big":
        a.byteswap()
    counts = a[:NL * NE].tolist()
    for layer in range(NL):
        if not any(counts[layer * NE:(layer + 1) * NE]):
            refuse(f"{path}: nothing is known of layer {layer}")
    return counts


def ranking(counts):
    """pool_rank: every expert, the largest smoothed share of its layer first (all have the same bytes), then the lower layer and number"""
    price = []
    for layer in range(NL):
        c = counts[layer * NE:(layer + 1) * NE]
        total = float(sum(c))
        price += [((1.0 - 0.1) * (x / total if total > 0 else 1.0 / NE) + 0.1 / NE) / EXPERT_BYTES for x in c]
    return sorted(range(NL * NE), key=lambda g: (-price[g], g))


def residents(rank, cut, room):
    """load_plan: the first of each stage's experts, as many as its cards have room for"""
    out = set()
    for lo, hi, n in ((0, cut, room[0]), (cut, NL, room[1])):
        out.update(itertools.islice((g for g in rank if lo * NE <= g < hi * NE), n))
    return out


# ---- sources: picks by layer * NE + expert
def parts(path):
    """a log's files in order: itself, or what squeeze_log.sh made of it"""
    if path.exists():
        return [path]
    found = sorted(path.parent.glob(f"{path.stem}.[0-9][0-9][0-9].zst")) if path.suffix == ".zst" else []
    if not found:
        refuse(f"{path}: no such log")
    for i, f in enumerate(found):
        if f.name != f"{path.stem}.{i:03d}.zst":
            refuse(f"{path}: part {i:03d} is missing")
    return found


def blocks(files):
    """the log in blocks of whole lines; an end in the middle of a line comes last, without its newline"""
    squeezed = files[0].suffix == ".zst"
    if squeezed and not shutil.which("zstd"):
        refuse(f"{files[0]}: no zstd here to read it")
    run = subprocess.Popen(["zstd", "-dc", *map(str, files)], stdout=subprocess.PIPE) if squeezed else None
    rest = b""
    with run.stdout if run else open(files[0], "rb") as f:
        while b := f.read(1 << 24):
            whole, newline, rest = (rest + b).rpartition(b"\n")
            if newline:
                yield whole + newline
    if run and run.wait():
        refuse(f"{files[0]} and on: zstd cannot read them to the end")
    if rest:
        yield rest


def read_log(path, spans):
    """the windows in these spans of lines; prompts that were read in windows are left out"""
    count, seen, windows, prompts = collections.Counter(), 0, 0, 0
    last = spans[-1][1]
    for block in blocks(parts(path)):
        if last is not None and seen >= last:
            break
        n = block.count(b"\n")
        if not n:
            refuse(f"{path}: line {seen} is cut short; what is before it: @0-{seen}")
        if block.startswith((b"V ", b"P ")) + block.count(b"\nV ") + block.count(b"\nP ") != n:
            bad = next(i for i, x in enumerate(block.split(b"\n")) if not x.startswith((b"V ", b"P ")))
            refuse(f"{path}: line {seen + bad} is no window")
        inside = [(max(lo - seen, 0), n if hi is None else min(hi - seen, n)) for lo, hi in spans if lo < seen + n and (hi is None or hi > seen)]
        if inside != [(0, n)] or b"\nP" in block or block.startswith(b"P"):
            lines = block.split(b"\n")
            some = [x for a, b in inside for x in lines[a:b]]
            chosen = [x for x in some if x.startswith(b"V")]
            block, prompts, windows = b"\n".join(chosen), prompts + len(some) - len(chosen), windows + len(chosen)
        else:
            windows += n
        count.update(block.split())
        seen += n
    if last is not None and seen < last:
        refuse(f"{path}: {seen} lines, not {last}")
    if not windows:
        refuse(f"{path}: no window")
    picks, sizes = [0] * (NL * NE), collections.Counter()
    if count.pop(b"V") != windows:
        refuse(f"{path}: two windows in a line")
    for word, times in count.items():
        g, colon, c = word.partition(b":")
        if not g.isdigit() or (colon and (not c.isdigit() or int(g) >= NL * NE or not 1 <= int(c) <= 2 * MAX_ROWS)):
            refuse(f"{path}: {word.decode(errors='replace')!r} is no expert's picks")
        if colon:
            picks[int(g)] += int(c) * times
        else:
            sizes[int(g)] += times
    rows, most = sum(n * times for n, times in sizes.items()), max(sizes, default=0)
    if sum(sizes.values()) != windows or min(sizes) < 1 or most > MAX_ROWS:
        refuse(f"{path}: windows of {sorted(sizes)} rows, {sum(sizes.values())} for {windows} lines")
    # With two windows in flight a line has some picks of the next one, and lacks what the one before it had of its own: that much can be
    # over or missing where a span begins or ends, and no more.
    for layer in range(NL):
        got = sum(picks[layer * NE:(layer + 1) * NE])
        if abs(got - TOPK * rows) > TOPK * most * len(spans):
            refuse(f"{path}: layer {layer} has {got} picks where {rows} rows make {TOPK * rows}: another model's, or some are missing")
    return picks, f"{windows} windows, {rows} rows" + (f" ({prompts} prompt windows left out)" if prompts else "")


def read_reads(path, spans):
    b, at, picks, rows = path.read_bytes(), 0, [0] * (NL * NE), [0] * NL
    while at < len(b):
        if len(b) - at < 64:
            refuse(f"{path}: cut short after {at} bytes")
        magic, layer, pos, n = struct.unpack_from("<4i", b, at)
        if magic != 0x4b434950 or not 0 <= layer < NL or pos < 0 or n < 1:
            refuse(f"{path}: no read at byte {at}")
        end = at + 64 + 2 * TOPK * n
        if end > len(b):
            refuse(f"{path}: cut short after {at} bytes")
        if any(lo <= pos and (hi is None or pos < hi) for lo, hi in spans):
            a = array.array("H", b[at + 64:end])
            if sys.byteorder == "big":
                a.byteswap()
            if max(a) >= NE:
                refuse(f"{path}: expert {max(a)} at byte {at}")
            for e, c in collections.Counter(a).items():
                picks[layer * NE + e] += c
            rows[layer] += n
        at = end
    for layer in range(NL - 1):   # (the last layer's experts do nothing for what is kept of a prompt: a read has none)
        if not rows[layer]:
            refuse(f"{path}: no rows of layer {layer}")
    return picks, f"{rows[0]} rows"


def read_spans(text):
    if re.fullmatch(r"\d+-\d*", text):
        lo, _, hi = text.partition("-")
        spans = [(int(lo), int(hi) if hi else None)]
    else:
        if not Path(text).is_file():
            refuse(f"@{text}: neither FROM-TO nor a file of such parts")
        lines = [x.split() for x in Path(text).read_text().splitlines() if x.strip()]
        if not lines or not all(len(x) == 2 and x[0].isdigit() and x[1].isdigit() for x in lines):
            refuse(f"{text}: two numbers a line, FROM and TO")
        spans = [(int(a), int(b)) for a, b in lines]
    for i, (lo, hi) in enumerate(spans):
        if hi is not None and (hi <= lo or (i + 1 < len(spans) and spans[i + 1][0] < hi)):
            refuse(f"@{text}: {lo}-{hi} is empty, or runs into the next part")
    return spans


def read_source(text):
    name, at, part = text.partition("@")
    path, spans = Path(name), read_spans(part) if at else [(0, None)]
    if path.suffix in (".txt", ".zst"):
        return read_log(path, spans)
    if not path.is_file():
        refuse(f"{path}: no such file")
    with open(path, "rb") as f:
        first = f.read(4)
    if first == b"PICK":
        return read_reads(path, spans)
    if at:
        refuse(f"{text}: a placement has no parts")
    return read_placement(path), "a placement"


# ---- the mix
def shares(picks):
    out = []
    for layer in range(NL):
        c = picks[layer * NE:(layer + 1) * NE]
        total = sum(c)
        out.append([x / total for x in c] if total else None)
    return out


def mix(sources, power=POWER):
    """[(picks, weight)...] -> the file's counts: scores in parts of UNIT. The scores of a layer add up to 1 at most, and what is missing
    goes to its first expert, which is in VRAM anyway: the engine makes shares of a layer's counts, and so compares the layers by the
    scores themselves."""
    if not 0 < power <= 1:
        refuse(f"--power {power}: above 0, 1 at most")
    for _, w in sources:
        if not 0 < w < float("inf"):
            refuse(f"a weight of {w}")
    known, out = [(shares(p), w) for p, w in sources], []
    for layer in range(NL):
        here = [(s[layer], w) for s, w in known if s[layer]]
        if not here:
            refuse(f"no source knows anything of layer {layer}")
        total = sum(w for _, w in here)
        score = here[0][0] if len(here) == 1 else [sum(w / total * s[e] ** power for s, w in here) ** (1 / power) for e in range(NE)]
        counts = [round(UNIT * x) for x in score]
        first = max(range(NE), key=lambda e: (score[e], -e))
        counts[first] += UNIT - sum(counts)
        out += counts
    return out


def write(path, counts):
    """in one piece or not at all, and then as the engine reads it"""
    if len(counts) != NL * NE or min(counts) < 0 or max(counts) >= 1 << 32:
        refuse("counts that no placement can hold")
    a = array.array("I", counts + [0] * (NL * NE))   # (the prompts' half: today's file has none either)
    if sys.byteorder == "big":
        a.byteswap()
    tmp = Path(f"{path}.part")
    tmp.write_bytes(a.tobytes())
    os.replace(tmp, path)
    if read_placement(path) != counts:
        refuse(f"{path} does not read back as it was written")


def in_vram(picks, held):
    return 100 * sum(c for g, c in enumerate(picks) if g in held) / sum(picks)


def report(path, cut, room, named):
    rank, today = ranking(read_placement(path)), ranking(read_placement(TODAY))
    if sorted(rank) != list(range(NL * NE)):
        refuse(f"{path}: a ranking that is not every expert once")
    held, was = residents(rank, cut, room), residents(today, cut, room)
    layers = collections.Counter(g // NE for g in held)
    print(f"cut {cut}, {room[0]} + {room[1]} experts in VRAM: {min(layers[x] for x in range(NL))} to {max(layers.values())} a layer, "
          f"{len(held - was)} of them not in today's start")
    for name, picks in named:
        print(f"  {name}: {in_vram(picks, held):.1f}% of its picks in VRAM as the engine starts (today's file: {in_vram(picks, was):.1f}%)")
    print(f"{path}: sha256 {hashlib.sha256(path.read_bytes()).hexdigest()[:16]}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="look at a placement, write nothing")
    p.add_argument("--power", type=float, default=POWER, help="of the mean: 1, the average, to near 0 (default %(default)s)")
    p.add_argument("--cards", choices=("six", "eight"), default="six")
    p.add_argument("--cut", type=int, help="the second stage's first layer (six cards: 27)")
    p.add_argument("--residents", help="experts in VRAM on the first stage and on the second: 4400,3960 (a load's log has them)")
    p.add_argument("file", type=Path)
    p.add_argument("source", nargs="*")
    o = p.parse_intermixed_args(argv)
    cut = 27 if o.cut is None and o.cards == "six" else o.cut
    if cut is None or not 0 < cut < NL:
        refuse("--cut: the second stage's first layer")
    room = RESIDENTS.get((o.cards, cut))
    if o.residents:
        if not re.fullmatch(r"\d+,\d+", o.residents):
            refuse("--residents: two numbers, 4400,3960")
        room = tuple(map(int, o.residents.split(",")))
    if not room:
        refuse(f"how many experts {o.cards} cards hold with a cut at {cut} is not known here: --residents")
    if room[0] > cut * NE or room[1] > (NL - cut) * NE:
        refuse("--residents: more than the stage has experts")
    named, sources = [], []
    for text in o.source:
        name, weight = text, "1"
        if not o.check:
            name, eq, weight = text.rpartition("=")
            if not eq or not re.fullmatch(r"-?[\d.]+(e-?\d+)?|nan|inf", weight):
                refuse(f"{text}: SOURCE=WEIGHT")
        if Path(name.partition("@")[0]).resolve() == o.file.resolve():
            refuse(f"{name}: a source is not written over")
        picks, what = read_source(name)
        print(f"{name}: {what}" + ("" if o.check else f", weight {weight}"))
        named.append((name, picks))
        sources.append((picks, float(weight)))
    if not o.check:
        write(o.file, mix(sources, o.power))
    report(o.file, cut, room, named)


if __name__ == "__main__":
    main()
