#!/usr/bin/env python3
"""Where a window's time goes on the cards, from a "prof" layout's traces.

    window.py RUN_DIR LAYOUT.N [NSYS]

Reads LAYOUT.N.first.nsys-rep and .last.nsys-rep in RUN_DIR (NSYS, its bin/nsys, exports them once) and the prof tests'
times in results.jsonl. For each test and each process, a card and a window at a time: the kernels that only move rows
between cards, the rest, and the time no kernel ran. A sum between the cards ends at about the same time on all of them, so
the shortest of its kernels, the last card's to start, is what the moving takes; what the others' take beyond that they
waited for that card. The tracing adds a little to every kernel and a lot to every launch (layer 1 waits for the n-gram
rows the host writes once it has launched the window: "the host's launch"), so the shares count, not the totals.
"""
import collections
import json
from pathlib import Path
import sqlite3
import statistics
import subprocess
import sys

GROUPS = (("sums", ("k_ring", "k_sum_direct")), ("attention merge", ("k_att_merge",)), ("selection lists", ("k_idx_pick_send", "k_idx_pick_merge")),
          ("hand-off out", ("k_pipe_send",)), ("the stage before", ("k_pipe_wait",)), ("hand-off in", ("k_pipe_recv",)),
          ("the host's launch", ("ngram_wait_copy_k",)))
MOVES = {k: g for g, names in GROUPS for k in names}


def rows(run, label, name, nsys):
    """The process's kernels: (start, end, card, name), seconds since the epoch; and its copies."""
    rep, db = run / f"{label}.{name}.nsys-rep", run / f"{label}.{name}.sqlite"
    if not db.exists():
        subprocess.run([f"{nsys}/bin/nsys", "export", "--type=sqlite", f"--output={db}", str(rep)], check=True, stdout=subprocess.DEVNULL)
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    t0, = con.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()
    names = dict(con.execute("select id, value from StringIds"))
    out = [((s + t0) / 1e9, (e + t0) / 1e9, d, names[n]) for s, e, d, n in con.execute("select start, end, deviceId, shortName from CUPTI_ACTIVITY_KIND_KERNEL")]
    out += [((s + t0) / 1e9, (e + t0) / 1e9, d, "copy") for s, e, d in con.execute("select start, end, deviceId from CUPTI_ACTIVITY_KIND_MEMCPY")]
    return sorted(out)


def union(spans):
    total, until = 0.0, float("-inf")
    for s, e in sorted(spans):
        total += max(0.0, e - max(s, until))
        until = max(until, e)
    return total


def main():
    run, label = Path(sys.argv[1]), sys.argv[2]
    nsys = sys.argv[3] if len(sys.argv) > 3 else "/usr"
    layout, load = label.rsplit(".", 1)
    tests = [r for r in map(json.loads, (run / "results.jsonl").open()) if r["layout"] == layout and str(r["load"]) == load and r["test"].startswith("prof/")]
    for name in ("first", "last"):
        if not (run / f"{label}.{name}.nsys-rep").exists() and not (run / f"{label}.{name}.sqlite").exists():
            continue
        every = rows(run, label, name, nsys)
        for t in tests:
            mine = [k for k in every if t["from"] <= k[0] <= t["to"]]
            cards = sorted({k[2] for k in mine})
            if not cards:
                print(f"\n{t['test']}, the {name} stage: nothing in the trace")
                continue
            sums = {c: [k for k in mine if k[2] == c and MOVES.get(k[3]) == "sums"] for c in cards}
            count = {c: len(v) for c, v in sums.items()}
            windows = max(1, sum(1 for k in mine if k[2] == cards[0] and k[3] in ("k_pipe_send", "k_pipe_recv")))
            print(f"\n{t['test']}, the {name} stage: {windows} windows, {t['generated']} tokens in {t['wall_ms']:.0f} ms; sums a card {sorted(set(count.values()))}")
            print(f"  {'us a window':22}" + "".join(f"{'card ' + str(c):>12}" for c in cards))
            by = {c: collections.defaultdict(float) for c in cards}
            for s, e, c, k in mine:
                by[c][MOVES.get(k, "copies" if k == "copy" else "work")] += e - s
            span = {c: max(k[1] for k in mine if k[2] == c) - min(k[0] for k in mine if k[2] == c) for c in cards}
            busy = {c: union([(k[0], k[1]) for k in mine if k[2] == c]) for c in cards}
            for g in [g for g, _ in GROUPS] + ["copies", "work"]:
                if any(by[c][g] for c in cards):
                    print(f"  {g:22}" + "".join(f"{1e6 * by[c][g] / windows:12.0f}" for c in cards))
            print(f"  {'a kernel running':22}" + "".join(f"{1e6 * busy[c] / windows:12.0f}" for c in cards))
            print(f"  {'none':22}" + "".join(f"{1e6 * (span[c] - busy[c]) / windows:12.0f}" for c in cards))
            if len(set(count.values())) == 1 and count[cards[0]]:
                least = [min(e - s for s, e, _, _ in same) for same in zip(*sums.values())]
                whole = [statistics.mean(e - s for s, e, _, _ in same) for same in zip(*sums.values())]
                print(f"  a sum: {1e6 * statistics.median(least):.1f} us moving (median), {1e6 * statistics.median(whole):.1f} with the wait for the last card; "
                      f"a window's {len(least) / windows:.0f}: {1e6 * sum(least) / windows:.0f} moving, {1e6 * (sum(whole) - sum(least)) / windows:.0f} waiting")
            top = collections.Counter()
            for s, e, c, k in mine:
                if c == cards[0] and k not in MOVES and k != "copy":
                    top[k] += e - s
            print("  most of card " + str(cards[0]) + "'s work: " + ", ".join(f"{k} {1e6 * v / windows:.0f}" for k, v in top.most_common(9)))
            pick = collections.defaultdict(list)
            for s, e, c, k in mine:
                if c == cards[0] and k.startswith("k_idx_"):
                    pick[k].append(1e6 * (e - s))
            print("  its block selection: " + ", ".join(f"{k} {sum(v) / windows:.0f} ({len(v) / windows:.0f} of {statistics.median(v):.1f})"
                                                         for k, v in sorted(pick.items(), key=lambda kv: -sum(kv[1]))))


if __name__ == "__main__":
    main()
