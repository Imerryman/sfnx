#!/usr/bin/env python3
"""drafter_given.py: does R21 (FNX_DS41_DRAFT_EXPERTS=1) keep as many drafts over the same words? (drafter_given.sh)

    make OUT BENCH    the texts: PROMPT.bin and PROMPT.bin.given, the words that a lane has from there on; prints the runs, one a line
    check LOG         one load: every lane wrote its given words, every window is accounted for, and the rings (FNX_BDECODE_RINGS=1) were looked at. Exit 1: not so
    judge OFF ON      two folders. THE RULE, written before any run: the drafts kept with R21 are at least 99.0% of those kept without it, over the same words, all workloads together. Exit 0: yes, 1: NO, 2: no figure

The texts: the prompts of R21's lab with what the model answered to them (given_held.json: 192 words each, recorded without R21), and stretches of two agents' sessions, the model's own replies one behind the other as
given_lab.py has them, no word twice; before each the 2,048 tokens that the session had there. One, two and three streams.
The engine drafts, checks and plans its rows as ever, and a draft stands where it is the given word. So a lane's words are its windows and its kept drafts together, in both loads.
The error: the difference in stretches of 64 words of a lane, which come one behind the other, taken as independent."""
import json
import math
import re
import struct
import sys
from pathlib import Path

from draft_times import read
from reply_cuts import END, REPLY, tokens

USER, BEFORE, BLOCK, LEAST = 128803, 2048, 64, 0.99
HELD = (("rust",), ("review",), ("lru", "rust"), ("review", "plan"), ("lru", "rust", "review"))
AGENTS = ((1, 5, 1536), (2, 3, 1536), (3, 2, 1024))   # streams, runs, words a stream


def write(path, ids):   # as tools/ids_prompt.py does
    Path(path).write_bytes(struct.pack("<I6sIq", 6, b"tokens", 1, len(ids)) + struct.pack(f"<{len(ids)}f", *ids))


def stretches(ids, sizes):
    """[(prompt, words)]: as many words as sizes says, each from the beginning of a reply that none before it has used"""
    replies = []
    for i, x in enumerate(ids):
        if x == REPLY:
            replies.append((i + 1, ids[i + 1:next((j for j in range(i + 1, len(ids)) if ids[j] in (END, REPLY, USER)), len(ids))]))
    out, at = [], 0
    for size in sizes:
        words, begin = [], None
        while len(words) < size:
            if at == len(replies):
                raise SystemExit("a session has too few words")
            start, more = replies[at]
            at += 1
            begin = begin or start
            words += more
        out.append((ids[max(0, begin - BEFORE):begin], words[:size]))
    return out


def make(out, bench):
    out, bench, runs = Path(out), Path(bench), []
    out.mkdir()
    held = json.loads((Path(__file__).parent / "given_held.json").read_text())
    for name, words in held.items():
        write(out / f"h_{name}.bin", tokens(bench / f"held/h_{name}.bin")), write(out / f"h_{name}.bin.given", words)
    runs += [",".join(f"{out}/h_{x}.bin" for x in names) for names in HELD]
    sizes = [words for lanes, count, words in AGENTS for _ in range(lanes * count)]
    texts = [stretches(tokens(bench / f"turns/whole/{who}.bin"), sizes[i::2]) for i, who in enumerate("ce")]
    for k in range(len(sizes)):
        prompt, words = texts[k % 2][k // 2]
        write(out / f"s{k:02d}.bin", prompt), write(out / f"s{k:02d}.bin.given", words)
    k = 0
    for lanes, count, _ in AGENTS:
        for _ in range(count):
            runs.append(",".join(f"{out}/s{i:02d}.bin" for i in range(k, k + lanes)))
            k += lanes
    print("\n".join(runs))


def load(log):
    """{(R20 on, run): its lanes' windows [(position, drafts, kept)], words, and what is said of the rings}, and what is wrong"""
    runs, wrong, heads, ids, rings = {}, [], "0", {}, False
    for line in open(log, errors="replace"):
        if m := re.match(r"lanes_decode set FNX_DS41_DRAFT_HEADS=(\d*)", line):
            heads = m[1] or "0"
        elif m := re.match(r"lanes_decode set FNX_BDECODE_RINGS=(\d*)", line):
            rings = m[1] == "1"
        elif m := re.match(r"lanes_decode ids lane=(\d+):(.*)", line):
            ids[int(m[1])] = [int(x) for x in m[2].split()]
        elif m := re.match(r"lanes_decode kept (\S+) lane=(\d+):(.*)", line):
            r = runs.setdefault((heads == "4", m[1]), dict(lanes={}, words={}, rings=None, asked=rings))
            lane = int(m[2])
            if lane in r["lanes"]:
                wrong.append(f"{m[1]}: twice in the log")
            windows = [(int(a), int(b), int(c)) for a, b, c in re.findall(r" (\d+):(\d+)[bl]:(\d+)", m[3])]
            r["lanes"][lane], r["words"][lane] = windows, ids.pop(lane, [])
            begin = windows[0][0] if windows else 0
            for (p, n, k), after in zip(windows, [w[0] for w in windows[1:]] + [begin + len(r["words"][lane])]):
                if k > n or p + k + 1 != after:
                    wrong.append(f"{m[1]} lane {lane}: the window at {p} has {k} of {n} drafts and the next begins at {after}")
                    break
            if not windows:
                wrong.append(f"{m[1]} lane {lane}: no windows")
        elif m := re.match(r"lanes_decode rings (\S+): (.*)", line):
            r = runs.get((heads == "4", m[1]))
            if r is not None and re.match(r"behind [1-9]\d* windows .* on 4 cards are the same bytes; a byte turned round shows$", m[2]):
                r["rings"] = m[2]
            else:
                wrong.append(line.strip()[:200])
    for (_, name), r in runs.items():
        if len(r["lanes"]) != name.count(",") + 1:
            wrong.append(f"{name}: {len(r['lanes'])} lanes")
        if r["asked"] and not r["rings"]:
            wrong.append(f"{name}: the rings were not looked at")
    return runs, wrong


def check(log):
    runs, wrong = load(log)
    for (_, name), r in runs.items():
        for lane, path in enumerate(name.split(",")):
            words = [int(x) for x in tokens(path + ".given")]
            have = r["words"].get(lane, [])
            if not have or have != words[:len(have)] or len(have) != min(len(tokens(p + ".given")) for p in name.split(",")):
                wrong.append(f"{name} lane {lane}: not its given words")
    for (r20, name), r in runs.items():
        n, k = (sum(w[i] for v in r["lanes"].values() for w in v) for i in (1, 2))
        print(f"  {'R20 ' if r20 else ''}{Path(name.split(',')[0]).stem}{'+' + str(name.count(',')) if ',' in name else ''}: {sum(map(len, r['words'].values()))} given words, {k} of {n} drafts kept{'; rings ' + r['rings'] if r['rings'] else ''}")
    for w in wrong:
        print("  WRONG:", w)
    return int(bool(wrong) or not runs)


def windows_by_block(lanes):
    """{(lane, stretch): windows that begin in it}"""
    out = {}
    for lane, windows in lanes.items():
        for p, _, _ in windows:
            key = lane, (p - windows[0][0]) // BLOCK
            out[key] = out.get(key, 0) + 1
    return out


def compare(was, now, names):
    """offered and kept without and with, the difference's standard error"""
    total, d = [0, 0, 0, 0], []
    for name in names:
        a, b = was[name]["lanes"], now[name]["lanes"]
        for i, lanes in enumerate((a, b)):
            total[2 * i] += sum(w[1] for v in lanes.values() for w in v)
            total[2 * i + 1] += sum(w[2] for v in lanes.values() for w in v)
        x, y = windows_by_block(a), windows_by_block(b)
        d += [x.get(k, 0) - y.get(k, 0) for k in x.keys() | y.keys()]   # (a window fewer is a draft more that was kept)
    mean = sum(d) / max(len(d), 1)
    return total, math.sqrt(sum((v - mean) ** 2 for v in d) / max(len(d) - 1, 1) * len(d))


def judge(off, on):
    sides, times = [], []
    for folder in (off, on):
        runs, wrong = load(Path(folder) / "given.log")
        if wrong or not runs:
            print(f"{folder}: no figure:", "; ".join(wrong) or "no runs")
            return 2
        sides.append(runs)
        r20, t = False, {}
        for line in (Path(folder) / "given.log").read_text(errors="replace").splitlines():
            if m := re.match(r"lanes_decode set FNX_DS41_DRAFT_HEADS=(\d*)", line):
                r20 = m[1] == "4"
            for r in read([line], "x"):
                t[r20, last := r["name"]] = None
            if (m := re.match(r"lanes_decode \S+ \(\d+ lanes\): every lane in, a window: verify [\d.]+ ms, drafting ([\d.]+) ms", line)) and t:
                t[r20, last] = float(m[1])
        times.append(t)
    was, now = ({name: r for (r20, name), r in side.items() if not r20} for side in sides)
    with20 = {name: r for (r20, name), r in sides[1].items() if r20}
    if was.keys() != now.keys() or any(was[k]["words"] != now[k]["words"] for k in was) or any(with20[k]["words"] != was[k]["words"] for k in with20):
        print("no figure: the two loads have not the same runs with the same words")
        return 2

    def short(name):   # (as draft_times.read has it)
        return re.sub(r"[^,]*/h?_?|\.bin", "", name)

    def row(what, a, b, names, ta, tb, r20=False):
        (n0, k0, n1, k1), error = compare(a, b, names)
        ms = [sum(t.get((q, short(x))) or 0 for x in names) / len(names) for t, q in ((ta, False), (tb, r20))]
        print(f"  {what:24s} {sum(len(w) for x in names for w in a[x]['words'].values()):6d} words   kept {k0:5d} of {n0:5d} -> {k1:5d} of {n1:5d}   {100 * k1 / max(k0, 1):6.2f}% (+- {100 * error / max(k0, 1):.2f})   a draft {ms[0]:.2f} -> {ms[1]:.2f} ms")
        return k1, k0
    for lanes in (1, 2, 3):
        for kind, begins in (("the lab's prompts", "/h_"), ("agents", "/s")):
            names = [x for x in was if x.count(",") + 1 == lanes and begins in x]
            if names:
                row(f"{lanes} stream{'s' * (lanes > 1)}, {kind}", was, now, names, *times)
    k1, k0 = row("ALL", was, now, list(was), *times)
    if with20:
        print("  for information, with R20, too (its own runs of some of the texts):")
        row("R21+R20 against off", was, with20, list(with20), *times, r20=True)
    ok = k1 >= LEAST * k0
    print(f"  RULE: drafts kept with R21 {k1}, without {k0}: {100 * k1 / max(k0, 1):.2f}%, at least {100 * LEAST:.1f}%: {'yes' if ok else 'NO'}")
    return int(not ok)


if __name__ == "__main__":
    what = {"make": make, "check": check, "judge": judge}.get(sys.argv[1] if len(sys.argv) > 1 else "")
    if not what:
        raise SystemExit(__doc__)
    sys.exit(what(*sys.argv[2:]))
