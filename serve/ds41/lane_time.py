"""lane_time.py PHASES.jsonl ENGINE.log OLD NEW: which of two price sets for a prompt's cold experts (FNX_DS41_BULK_CPU_US) belongs into daily use? The judge of prices_lab.sh.
lane_time.py --writers ENGINE.log: only whether the writers were like agents.
lane_time.py --table PHASES.jsonl BASE: every setting's lane time and first words against BASE's, for the reader; it judges nothing.

A phase's lane time (given_lab.py, the same words and the same thirty prompts in every phase): how long each writer took for its words, and each prompt from being asked to its first word, all added up. That is what four agents
wait for the same work, so less of it is more turns an hour.

The rule, written on 25 December 2026 before the run. NEW stays in daily use if all of this holds, otherwise OLD goes in:
  1. its lane time, the mean of its phases, is at most 1% longer;
  2. neither the prompts of up to 1,024 new tokens nor the longer ones take more than 2% longer to their first word, each prompt held to itself (the mean of the logarithms);
  3. no writer goes without a word beside a prompt for more than 1.0 s, or for no longer than with OLD.
If the phases of one setting lie more than 3% apart in their lane time, that is not told closely enough, and OLD goes in: it has been served.
(Why NEW may be as much as 1% worse: beside nobody it is better, reads of 1,025 to 4,096 tokens take 8.6% less.)
Exit code: 0 NEW stays, 1 OLD, 3 nothing to judge: a phase missing, other work, or writers unlike agents: more than 4.5 words a window or more than 95% of their drafts right (agents in the run 1224-234634: 3.1 and 85%)."""
import json
import math
import re
import statistics as st
import sys

DONE = re.compile(r"slot ([0-2]) done: (\d+) tokens in (\d+) ms \(\w+\), \d+ slots decoding, drafts (\d+) of (\d+)")


def writers(lines):
    """-> words a window and the drafts that were right, in per cent; None: they wrote nothing"""
    words = windows = right = offered = 0
    for x in lines:
        if (m := DONE.search(x)) and int(m[2]) >= 500:        # (a phase's reply, not what the lanes were given before it)
            n, kept, had = int(m[2]), int(m[4]), int(m[5])
            words, windows, right, offered = words + n, windows + n - kept, right + kept, offered + had
    return (words / windows, 100 * right / max(1, offered)) if windows else None


def like_agents(lines):
    w = writers(lines)
    if not w:
        return "the engine's log has no writer in it", False
    ok = w[0] <= 4.5 and w[1] <= 95
    return f"{'ok  ' if ok else 'NOT '} the writers: {w[0]:.2f} words a window, {w[1]:.1f}% of their drafts right (agents 3.09 and 84.7%; at most 4.5 and 95%)", ok


def lane_s(row):
    return sum(row["writers_s"]) + sum(sum(v) for v in row["reads"].values()) / 1e3


def judge(rows, log, old, new):
    by = {name: [r for r in rows if r["phase"] == name] for name in (old, new)}
    first = (by[old] or [{}])[0]
    if any(len(v) < 2 for v in by.values()) or len(by[old]) != len(by[new]) or any(r[k] != first[k] for v in by.values() for r in v for k in ("part", "words")) or any({n: len(x) for n, x in r["reads"].items()} != {n: len(x) for n, x in first["reads"].items()} for v in by.values() for r in v):
        return [f"as many phases of each, two at least, with the same work: {len(by[old])} and {len(by[new])}"], None
    text, like = like_agents(log)
    out = [text]
    if not like:
        return out, None
    lanes = {name: [lane_s(r) for r in v] for name, v in by.items()}
    mean = {name: st.mean(v) for name, v in lanes.items()}
    apart = max(100 * (max(v) / min(v) - 1) for v in lanes.values())
    more = 100 * (mean[new] / mean[old] - 1)
    se = 100 * math.sqrt(sum(st.variance(v) / len(v) for v in lanes.values())) / mean[old]
    for n in first["reads"]:
        x, y = (st.median(t for r in by[name] for t in r["reads"][n]) for name in (old, new))
        out.append(f"{n:>5} tokens: {x:6.0f} ms {old}, {y:6.0f} {new} ({100 * (y / x - 1):+.1f}%)")

    def later(sizes):        # each prompt held to itself
        each = [st.mean(math.log(r["reads"][n][i]) for r in by[new]) - st.mean(math.log(r["reads"][n][i]) for r in by[old]) for n in first["reads"] if int(n) in sizes for i in range(len(first["reads"][n]))]
        return 100 * (math.exp(st.mean(each)) - 1), 100 * st.stdev(each) / math.sqrt(len(each)), len(each)
    sizes = [int(n) for n in first["reads"]]
    silence = {name: max(r["silence_ms"] for r in v) for name, v in by.items()}
    wrote = {name: st.mean(sum(r["writers_s"]) for r in v) for name, v in by.items()}
    asked = [(f"the same work takes {more:+.2f}% of the streams' time ({mean[old]:.1f} s {old}, {mean[new]:.1f} {new}; +-{1.96 * se:.2f}; the writers' part {100 * (wrote[new] / wrote[old] - 1):+.2f}%), +1% allowed", more <= 1)]
    for what, some in (("up to 1,024", [n for n in sizes if n <= 1024]), ("more than 1,024", [n for n in sizes if n > 1024])):
        if some:
            by_how, sd, n = later(some)
            asked.append((f"the first word of prompts with {what} tokens comes {by_how:+.2f}% later (+-{1.96 * sd:.2f} over {n} prompts), +2% allowed", by_how <= 2))
    asked.append((f"a writer's longest silence beside a prompt {silence[new]:.0f} ms ({silence[old]:.0f} {old}), 1000 allowed or as long as with {old}", silence[new] <= max(1000, silence[old])))
    asked.append((f"phases of one setting lie up to {apart:.2f}% apart, 3% allowed", apart <= 3))
    return out + [f"{'ok  ' if ok else 'NOT '} {what}" for what, ok in asked], all(ok for _, ok in asked)


def table(rows, base):
    out = []
    for kind in sorted({r["part"] for r in rows}):
        by = {}
        for r in rows:
            if r["part"] == kind:
                by.setdefault(r["phase"], []).append(r)
        if base not in by:
            continue
        was = {k: [f(r) for r in by[base]] for k, f in (("lanes", lane_s), ("writers", lambda r: sum(r["writers_s"])), ("all", lambda r: r["s"]))}
        out.append(f"{kind}: {base}: the streams' time {', '.join(f'{x:.1f}' for x in was['lanes'])} s, all of it over after {', '.join(f'{x:.1f}' for x in was['all'])} s")
        for name, v in by.items():
            if name == base:
                continue
            ends = [r["s"] for r in v]
            logs = [st.mean(math.log(r["reads"][n][i]) for r in v) - st.mean(math.log(r["reads"][n][i]) for r in by[base]) for n in by[base][0]["reads"] for i in range(len(by[base][0]["reads"][n]))]
            out.append(f"  {name:>5}: the streams' time {100 * (st.mean(lane_s(r) for r in v) / st.mean(was['lanes']) - 1):+.2f}% ({', '.join(f'{lane_s(r):.1f}' for r in v)} s), the writers' part "
                       f"{100 * (st.mean(sum(r['writers_s']) for r in v) / st.mean(was['writers']) - 1):+.2f}%, first words {100 * (math.exp(st.mean(logs)) - 1):+.2f}%, over after {', '.join(f'{x:.1f}' for x in ends)} s")
    return out


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--table":
        with open(sys.argv[2]) as f:
            print("\n".join(table([json.loads(x) for x in f], sys.argv[3])))
        return 0
    if len(sys.argv) == 3 and sys.argv[1] == "--writers":
        with open(sys.argv[2], errors="replace") as f:
            text, ok = like_agents(f)
        print(text)
        return 0 if ok else 3
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    with open(sys.argv[1]) as p, open(sys.argv[2], errors="replace") as log:
        lines, stays = judge([json.loads(x) for x in p], log, *sys.argv[3:5])
    print("\n".join(lines + [{None: "NOTHING TO JUDGE", True: f"{sys.argv[4]} STAYS", False: f"{sys.argv[3]} GOES IN"}[stays]]))
    return {None: 3, True: 0, False: 1}[stays]


if __name__ == "__main__":
    sys.exit(main())
