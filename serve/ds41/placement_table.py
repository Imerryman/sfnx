#!/usr/bin/env python3
"""placement_table.py RUN...: what placement8.sh's holds say, start by start; the first start named is the one the others are held against (today, if there).

    placement_table.py --one RUN START.bin        (placement8.sh's last step) reads one run, writes RUN/placement.json, and says whether the engine started
                                                  as the file says: while no expert moves, the CPU is asked for none that is in VRAM by it (exit 1)

The texts part where rounding differs, so a stream does not write the same with two starts: compare the ms between two windows, and the cold experts a
window, which are the CPU's requests counted; tokens a second also hold how many drafts the text let through."""
import collections
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import placement

PASSES = {"stay": "experts stay (untimed)", "start": "from the start", "later": "after the other texts"}


def arms(log):
    """the lab's runs in their order: which pass, which texts, and what they took"""
    now, out = {}, []
    for line in log.splitlines():
        if m := re.match(r"lanes_decode set (\w+)=(.*)", line):
            now[m[1]] = m[2]
        elif m := re.match(r"lanes_decode (\S+) \(\d+ lanes(?:, \d+ groups interleaved)?\): .*overall (\d+) tokens(?: in ([\d.]+) ms)?, ([\d.]+) tok/s, (\d+) windows(?:, ([\d.]+) rows a window)?", line):
            tokens, windows, rate = int(m[2]), int(m[5]), float(m[4])
            names = [re.sub(r"^n_|\d*\.bin$", "", Path(x).name) for x in m[1].split(",")]
            out.append(dict(kind=names[0], texts=m[1].split("/")[-1], tokens=tokens, windows=windows, tok_s=rate, rows=float(m[6]) if m[6] else None,
                            ms=(float(m[3]) if m[3] else 1e3 * tokens / rate) / windows, **{"pass": Path(now.get("FNX_DS41_REQUEST_LOG", "?")).stem}))
        elif out and (m := re.match(r"lanes_decode busy \S+ .*?wait-cpu (\d+)%.*?wait-cpu (\d+)%.*?pool busy (\d+)%", line)):
            out[-1].update(wait=[round(out[-1]["ms"] * int(m[i]) / 100, 2) for i in (1, 2)], pool=int(m[3]))
        elif out and (m := re.match(r"lanes_decode moves \S+ ([\d.]+) experts a window on stage 0 and ([\d.]+)", line)):
            out[-1]["moves"] = float(m[1]) + float(m[2])
    return out


def asked(text):
    """FNX_DS41_REQUEST_LOG by Engine: [(decode windows, {layer * NE + expert: requests})...]; an Engine's tags begin again"""
    out, kind, last = [], {}, None
    for line in text.splitlines():
        word = line.split()
        if len(word) < 3 or word[0] not in "WR":
            continue
        tag = int(word[1])
        if word[0] == "W":
            if last is None or tag <= last:
                out.append([0, collections.Counter()])
                kind = {}
            last, kind[tag] = tag, word[3]
            out[-1][0] += word[3] == "V"
        elif out and kind.get(tag) == "V":
            out[-1][1].update(int(word[2]) * placement.NE + int(x.split(":")[0]) for x in word[3:])
    return out


def one(run, file):
    said = (run / "summary.txt").read_text() if (run / "summary.txt").exists() else ""
    log, err = ((run / f"placement.{x}").read_text(errors="replace") for x in ("log", "err"))
    args = (run / "args.txt").read_text() if (run / "args.txt").exists() else ""
    m = re.search(r"FNX_STAGES=0-3:0-(\d+)", args)
    r = dict(start=file.stem, sha=placement.hashlib.sha256(file.read_bytes()).hexdigest()[:16], cut=int(m[1]) if m else 27, arms=arms(log), wrong=None)
    if r["sha"] not in said and "start" in said:
        placement.refuse(f"{file} is not what the run began with")
    room = {int(a): int(b) for a, b in re.findall(r"ds41 budget: card (\d+) .*?\+ (\d+) resident experts", err)}
    r["room"] = [room[0], room[4]] if 4 in room else None
    for name in PASSES:
        here, path = [a for a in r["arms"] if a["pass"] == name], run / f"{name}.txt"
        seen = asked(path.read_text()) if path.exists() else []
        if len(seen) != len(here):
            if seen:
                print(f"{name}: requests of {len(seen)} Engines for {len(here)} runs: not counted")
            continue
        for arm, (windows, experts) in zip(here, seen):
            arm["cold"] = [sum(c for g, c in experts.items() if (g < r["cut"] * placement.NE) == (not s)) / max(1, windows) for s in (0, 1)]
        if name == "stay" and r["room"]:
            held = placement.residents(placement.ranking(placement.read_placement(file)), r["cut"], r["room"])
            all_asked = set().union(*(e for _, e in seen))
            r["wrong"], r["asked"] = len(all_asked & held), len(all_asked)
    (run / "placement.json").write_text(json.dumps(r))
    print(f"{r['start']}: {len(r['arms'])} runs, cut {r['cut']}, experts in VRAM {r['room']}")
    if r["wrong"] is not None:
        print(f"the CPU was asked for {r['asked']} different experts while none moved, {r['wrong']} of them in VRAM by {file.name}: " + ("as the file says" if not r["wrong"] else "NOT AS THE FILE SAYS"))
    elif r["arms"] and any(a.get("wait") for a in r["arms"]):
        print("no requests to hold the start against: NOT CHECKED")
        return False
    return not r["wrong"]


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else float("nan")


def table(runs):
    by = collections.defaultdict(list)
    for r in runs:
        by[r["start"]].append(r)
    first = "today" if "today" in by else runs[0]["start"]
    print("holds in their order: " + ", ".join(r["start"] for r in runs) + "; experts in VRAM " + ", ".join(sorted({str(r["room"]) for r in runs})))
    for r in runs:
        if r["wrong"]:
            print(f"A HOLD WITH {r['start']} DID NOT START AS ITS FILE SAYS: it counts for nothing")
    for p, title in PASSES.items():
        print(f"\n{title}\n{'':8}{'start':8}{'ms between windows':>20}{'tok/s':>8}{'rows':>6}{'cold experts':>16}{'waits, ms':>14}{'moves':>7}")
        change = collections.defaultdict(list)
        for kind in dict.fromkeys(a["kind"] for r in runs for a in r["arms"]):
            for start in [first, *(s for s in by if s != first)]:
                a = [x for r in by[start] if not r["wrong"] for x in r["arms"] if x["pass"] == p and x["kind"] == kind]
                if not a:
                    continue
                pair = lambda k: "+".join(f"{mean([x[k][i] if x.get(k) else None for x in a]):.1f}" for i in (0, 1))
                print(f"{kind:8}{start:8}{mean([x['ms'] for x in a]):20.2f}{mean([x['tok_s'] for x in a]):8.1f}{mean([x['rows'] for x in a]):6.2f}{pair('cold'):>16}{pair('wait'):>14}{mean([x.get('moves') for x in a]):7.1f}")
        for start in by:
            if start == first:
                continue
            for texts in dict.fromkeys(a["texts"] for r in by[start] for a in r["arms"]):
                a, b = ([x["ms"] for r in by[s] if not r["wrong"] for x in r["arms"] if x["pass"] == p and x["texts"] == texts] for s in (start, first))
                if a and b:
                    change[start].append(math.log(mean(a) / mean(b)))
            if v := change[start]:
                m = mean(v)
                spread = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)) if len(v) > 1 else float("nan")
                print(f"{start} against {first}: {100 * (math.exp(m) - 1):+.1f}% ms between windows, +- {100 * spread:.1f} over {len(v)} pairs of texts ({100 * (math.exp(min(v)) - 1):+.1f} to {100 * (math.exp(max(v)) - 1):+.1f}%)")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--one"] and len(sys.argv) == 4:
        sys.exit(0 if one(Path(sys.argv[2]), Path(sys.argv[3])) else 1)
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    table([json.loads((Path(d) / "placement.json").read_text()) for d in sys.argv[1:]])
