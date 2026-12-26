#!/usr/bin/env python3
"""whole_compare.py [--rule 1] WITH WITHOUT OTHER [OTHER...]: does a setting of the prompt path cost the answers anything over a whole long context? Each of them is
a run's table (fnx_run whole, or fnx_run logits: an .lgr file), or several with commas in the same order, one a text: with the setting; without it; and without it but with
changes that nobody would call a fault, other chunks say, and so other last bits. The tables must have the same coverage. Older runs omit the first
reply token of each turn and cannot be compared with runs that include it.

THE RULE, version 2, 26 December 2026. A run is held against the version that stood when it was started (--rule 1).
  Before the run: WITH and WITHOUT cut the first tokens of a text alike. How they are computed sets a state that the model carries through all the
  rest, so two cuts differ over a whole text by more than most settings do, on the very same code.
  1. The harmless changes say what a text can decide, two of them at least. They must be different runs (by their parsed rows, not their bytes)
     and share the first read of each text with WITHOUT, cost and likeliest token alike, else they do not count. Each is judged with its block error,
     by its mean and two standard errors, text by text. If one of them is off by more than 0.005 nat, the text cannot decide that limit: it says at
     most that the setting costs more than they do, or that it does not.
  2. Else the setting is cleared if the texts' own tokens cost at most two standard errors and 0.005 nat more with it than without.
  3. In both cases its likeliest token is another than without it no more often than the harmless changes make it, and 3 in 1,000.
The standard error goes by blocks of nine reads (nine windows of an .lgr file): the tokens behind one read stand or fall together, and neighbouring reads are alike.
An error needs two blocks; a breakdown with one says no error can be given.
An .lgr row whose target is outside the stored top 64 is counted and named; it cannot clear, and its cost is at least the larger of the 64th entry's and
what the mass left allows; when no finite bound can be given, or the clipped row is not only in WITH, the text cannot decide as soon as one row is clipped.
Values that are not finite, duplicate rows, and .lgr files of the same-length prompt with another text are refused.
What a model wrote itself decides finely, what it was given (a user's text, a tool's output) does not: docs/verification.md has the figures.
Version 1, 25 December 2026: one harmless change, which only point 3 looked at, points 2 and 3, and the standard error by single reads.
Exit code 0: cleared, 1: not, 2: this text cannot decide it, 3: void, as the rows are not the same ones or the setting changed nothing at all."""
import math
import os
import statistics
import struct
import sys

COST, OFTEN, BLOCK, WINDOW = 0.005, 0.003, 9, 16


def scores(path):
    """an .lgr file's rows as a table's: a read is a window of 16; a token outside the 64 best costs at least as much as the last of them"""
    b = open(path, "rb").read()
    best, prompt = struct.unpack_from("<Ii", b, 4)
    at = 12 + 4 * prompt
    rows, = struct.unpack_from("<i", b, at)
    at += 4
    for i in range(rows):
        token, whole = struct.unpack_from("<if", b, at)
        top = [struct.unpack_from("<if", b, at + 8 + 8 * k) for k in range(best)]
        at += 8 + 8 * best
        yield i // WINDOW, prompt, prompt + i, token, whole - dict(top).get(token, top[-1][1]), top[0][0]


def lines(path):
    for line in open(path):
        if line[0] != "#":
            read, length, at, token, cost, top = line.split()
            yield int(read), int(length), int(at), int(token), float(cost), int(top)


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def exp_ok(x):
    return math.inf if x > 709.0 else 0.0 if x < -745.0 else math.exp(x)


def read_path(path):
    """one table file's rows keyed by (read, position), its clipped targets with their cost lower bounds, and its .lgr prompt tokens"""
    b = open(path, "rb").read()
    rows, clipped = {}, {}
    if path.endswith(".lgr"):
        best, prompt = struct.unpack_from("<Ii", b, 4)
        header = tuple(struct.unpack_from(f"<{prompt}i", b, 12)) if prompt > 0 else ()
        at = 12 + 4 * prompt
        count, = struct.unpack_from("<i", b, at)
        at += 4
        for i in range(count):
            token, whole = struct.unpack_from("<if", b, at)
            raw_top = [struct.unpack_from("<if", b, at + 8 + 8 * k) for k in range(best)]
            at += 8 + 8 * best
            if not finite(whole):
                raise ValueError(f"{path}: not finite: row {i} normalizer {whole!r}")
            for _, score in raw_top:
                if not finite(score):
                    raise ValueError(f"{path}: not finite: row {i} top score {score!r}")
            if not raw_top:
                raise ValueError(f"{path}: no stored top 64 to score row {i}")
            top = sorted(raw_top, key=lambda pair: pair[1], reverse=True)
            bests = dict(top)
            key = (i // WINDOW, prompt + i)
            cutoff = top[-1][1]
            cost = whole - bests.get(token, cutoff)
            if not finite(cost):
                raise ValueError(f"{path}: not finite: row {i} cost {cost!r}")
            if token not in bests:
                cost64 = whole - cutoff
                total_top = sum(exp_ok(score - whole) for _, score in top)
                remaining = 1.0 - total_top
                if finite(cost64) and remaining > 0.0:
                    lo = max(cost64, -math.log(remaining))
                    clipped[key] = lo if finite(lo) else math.inf
                else:
                    clipped[key] = math.inf
            rows[key] = (prompt, token, cost, top[0][0])
    else:
        header = None
        for line_no, line in enumerate(b.decode().splitlines(), 1):
            if line and line[0] != "#":
                read, length, at, token, cost, top = line.split()
                key = (int(read), int(at))
                if key in rows:
                    raise ValueError(f"{path}: duplicate row at read {read} position {at}")
                value = float(cost)
                if not finite(value):
                    raise ValueError(f"{path}: not finite: line {line_no} cost {cost}")
                rows[key] = (int(length), int(token), value, int(top))
    return rows, clipped, header


def load(paths):
    table, clips, rows_by_text, files, headers, bounds, outside = {}, [], [], [], [], {}, set()
    files = paths.split(",")
    for text, path in enumerate(files):
        rows, clipped, header = read_path(path)
        for (read, at), value in rows.items():
            table[(text, read, at)] = value
            bounds[(text, read, at)] = (value[2], value[2])
        for (read, at), lo in clipped.items():
            key = (text, read, at)
            bounds[key] = (lo, math.inf)
            outside.add(key)
        clips.append((len(clipped), len(rows), path, text))
        rows_by_text.append(rows)
        headers.append(header)
    return {"table": table, "clips": clips, "rows": rows_by_text, "files": files,
            "real": [os.path.realpath(path) for path in files], "headers": headers,
            "bounds": bounds, "outside": outside}


def table(paths):
    return load(paths)["table"]


def dearer(a, b, keys, block=1):
    """how much more a token costs in a than in b, and the standard error of that from block to block of so many reads"""
    reads = {}
    for k in keys:
        reads.setdefault((k[0], k[1] // block), []).append(a[k][2] - b[k][2])
    n, mean = len(keys), sum(map(sum, reads.values())) / len(keys)
    r = len(reads)
    return mean, math.sqrt(r / (r - 1) * sum((sum(v) - mean * len(v)) ** 2 for v in reads.values())) / n if r > 1 else math.inf


def error_text(mean, error):
    return f"{mean:+.5f} +- {error:.5f} nat" if math.isfinite(error) else f"{mean:+.5f} nat, no error can be given (fewer than two blocks)"


def other(a, b, keys):
    return sum(a[k][3] != b[k][3] for k in keys) / len(keys)


def main(argv):
    rule = 2
    if argv[1:2] == ["--rule"] and argv[2:3] in (["1"], ["2"]):
        rule, argv = int(argv[2]), argv[:1] + argv[3:]
    if len(argv) < 4 or (rule == 1 and len(argv) > 4) or argv[1].startswith("-"):
        print(__doc__)
        return 3
    try:
        loaded = [load(a) for a in argv[1:]]
    except (ValueError, OSError, UnicodeDecodeError, struct.error) as error:
        print(f"void: {error}")
        return 3
    counts = [len(data["files"]) for data in loaded]
    if rule == 2 and len(set(counts)) > 1:
        print(f"void: the inputs have different numbers of files: {', '.join(str(n) for n in counts)}")
        return 3
    on, off = loaded[0]["table"], loaded[1]["table"]
    moved_meta = loaded[2:]
    moved_all = [m["table"] for m in moved_meta]
    if not on or any({k: v[:2] for k, v in t.items()} != {k: v[:2] for k, v in off.items()} for t in (on, *moved_all)):
        print(f"void: not the same rows: {', '.join(str(len(t)) for t in (on, off, *moved_all))}")
        return 3
    for text in range(len(loaded[0]["headers"])):
        headers = [data["headers"][text] for data in loaded]
        if any(header != headers[0] for header in headers[1:]):
            print(f"void: not the same texts: text {text} has another prompt")
            return 3
    if all(on[k][2:] == off[k][2:] for k in off):
        print("void: the setting changed nothing at all")
        return 3
    keys, block = list(off), 1 if rule == 1 else BLOCK
    clipped_only_on = False
    if rule == 2:
        labels = ["with", "without"] + [f"control {i + 1}" for i in range(len(moved_meta))]
        for label, data in zip(labels, loaded):
            for n, total, path, text in data["clips"]:
                if n:
                    print(f"outside the stored top 64: {label} text {text} ({path}): {n} of {total} rows")
        clipped_keys = {k for data in loaded for k in data["outside"]}
        if clipped_keys:
            if any(not math.isfinite(data["bounds"][k][0]) for data in loaded for k in data["outside"]):
                print("cannot decide it: a target outside the stored top 64 has no finite bound from the file's 64th entry and mass left")
                return 2
            if any(data["outside"] for data in loaded[1:]):
                print("cannot decide it: a target outside the stored top 64 lies in WITHOUT or a harmless change, so its cost is only a lower bound")
                return 2
            on = dict(on)
            for k in loaded[0]["outside"]:
                old = on[k]
                on[k] = (old[0], old[1], loaded[0]["bounds"][k][0], old[3])
            clipped_only_on = True
        valid_indices = []
        for i, data in enumerate(moved_meta):
            reasons = []
            for text in range(len(data["rows"])):
                real, rows = data["real"][text], data["rows"][text]
                for earlier in range(text):
                    r2, rows2 = data["real"][earlier], data["rows"][earlier]
                    if real == r2:
                        reasons.append(f"text {text}: the same file as text {earlier} of this control")
                    elif rows == rows2:
                        reasons.append(f"text {text}: the same content as text {earlier} of this control")
                for j in range(i):
                    r2, rows2 = moved_meta[j]["real"][text], moved_meta[j]["rows"][text]
                    if real == r2:
                        reasons.append(f"text {text}: the same file as control {j + 1}")
                    elif rows == rows2:
                        reasons.append(f"text {text}: the same content as control {j + 1}")
                for name, base in (("without", loaded[1]), ("with", loaded[0])):
                    r2, rows2 = base["real"][text], base["rows"][text]
                    if real == r2:
                        reasons.append(f"text {text}: the same file as {name}")
                    elif rows == rows2:
                        reasons.append(f"text {text}: the same content as {name}")
                first = [k for k in keys if k[0] == text and k[1] == 0]
                if any(data["table"][k] != off[k] for k in first):
                    reasons.append(f"text {text}: its first read differs from without")
            unique = list(dict.fromkeys(reasons))
            if unique:
                print(f"control {i + 1} does not count: " + "; ".join(unique))
            else:
                valid_indices.append(i)
        valid_tables = [moved_all[i] for i in valid_indices]
    else:
        valid_tables = moved_all
    d, se = dearer(on, off, keys, block)
    harmless = [dearer(t, off, keys, block) for t in valid_tables]
    o = other(on, off, keys)
    m = max(other(t, off, keys) for t in valid_tables) if valid_tables else 0.0
    end = {t: max(k[2] for k in keys if k[0] == t) for t in {k[0] for k in keys}}
    print(f"{len(keys)} tokens behind {len({k[:2] for k in keys})} reads of {len({k[0] for k in keys})} texts, up to position {max(k[2] for k in keys)}: "
          f"{statistics.fmean(v[2] for v in off.values()):.4f} nat a token without the setting (rule {rule})")
    print(f"with it {error_text(d, se)}; the harmless changes " + (", ".join(error_text(x, e) for x, e in harmless) if harmless else "none count"))
    if valid_tables:
        print(f"another likeliest token: {1000 * o:.1f} in 1,000 with it, {1000 * m:.1f} with a harmless change")
    else:
        print(f"another likeliest token: {1000 * o:.1f} in 1,000 with it; no harmless change counts")
    first = [k for k in keys if k[1] == 0]
    print(f"behind the first read {sum(on[k][2] == off[k][2] for k in first)} of {len(first)} tokens cost the very same with it and without")
    for name, part in (("reads of up to 256", lambda k: off[k][0] <= 256), ("257 to 600", lambda k: 256 < off[k][0] <= 600), ("601 to 2,399", lambda k: 600 < off[k][0] < 2400),
                       ("2,400 and more", lambda k: off[k][0] >= 2400), ("the first half of a text", lambda k: 2 * k[2] < end[k[0]]), ("the second half", lambda k: 2 * k[2] >= end[k[0]])):
        some = [k for k in keys if part(k)]
        if len({k[:2] for k in some}) > 1:
            x, e = dearer(on, off, some, block)
            print(f"  behind {name}: {error_text(x, e)}, another likeliest token {1000 * other(on, off, some):.1f} and {1000 * max((other(t, off, some) for t in valid_tables), default=0.0):.1f} in 1,000 ({len(some)} tokens)")
    seldom = o <= m + OFTEN
    if rule == 1:
        cheap = d <= 2 * se and d <= COST
        dear = not cheap
    else:
        per = []
        for text in sorted({k[0] for k in keys}):
            kt = [k for k in keys if k[0] == text]
            dt, st = dearer(on, off, kt, block)
            bound = 0.0 if valid_tables else math.inf
            for t in valid_tables:
                x, e = dearer(t, off, kt, block)
                bound = max(bound, abs(x) + (2 * e if len(valid_tables) >= 2 else 0.0))
            fine_t = len(valid_tables) >= 2 and math.isfinite(bound) and bound <= COST
            cheap_t = dt <= 2 * st and dt <= COST
            per.append((dt, st, bound, fine_t, cheap_t))
        fine = all(p[3] for p in per)
        dear = any((p[3] and not p[4]) or (not p[3] and p[0] > max(2 * p[1], p[2])) for p in per)
        if not fine and seldom and not dear:
            b = max((p[2] for p in per if not p[3]), default=COST)
            if len(valid_tables) < 2:
                msg = "one harmless change does not say how far two of them are apart" if len(valid_tables) == 1 else "no harmless change counts, so the text cannot decide"
            elif not math.isfinite(b):
                msg = "the harmless changes have fewer than two blocks behind them: no error can be given"
            elif b > COST:
                msg = f"harmless changes are up to {b:.3f} nat off here, and {COST} is the limit; the setting costs no more than they do"
            else:
                msg = "the harmless changes do not say how far apart they are"
            print("cannot decide it: " + msg)
            return 2
    if clipped_only_on and not dear and seldom:
        print("cannot decide it: a target outside the stored top 64 can cost more than the bound counted here")
        return 2
    print("cleared" if not dear and seldom else "NOT cleared: " + " and ".join((["it costs more"] if dear else []) + (["another first choice too often"] if not seldom else [])))
    return 0 if not dear and seldom else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
