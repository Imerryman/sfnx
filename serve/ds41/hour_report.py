#!/usr/bin/env python3
"""An hour of four agents (hour.sh): does the service hold its pace with a full memory, and why did a writer stand still? python3 hour_report.py RUN

THE RULE, written down on 24 December 2026, before the run. The memory settings are good for daily use if
  1. every request ended, and the engine never came to its container's limit;
  2. no pause of over 1.0 s has memory as its cause, and nobody waited for memory for more than 1 s in all in any ten minutes;
  3. the engine's own memory grows by less than 1 GiB from the tenth minute to the end;
  4. the third quarter, the first one's conversations again, gets no more than 10% fewer turns done than the first.
Pauses with another cause don't decide here; they are listed, each with its cause:
  memory          everybody in the container waited for memory for a third of the pause or more (the kernel's own account, memory.pressure)
  others' reads   prompts were read in bulk during half of it or more
  on the way      the engine wrote as many tokens in it as in other seconds: they did not get through at once
  not explained   none of these
Exit code: 0 good, 1 not, 3 something is missing."""
import json, re, statistics as st, sys, time
from collections import Counter
from pathlib import Path

h = lambda t: time.strftime("%H:%M:%S", time.gmtime(t))


def lines(f): return [json.loads(l) for l in open(f)] if f.is_file() else []


def cause(b, d, mem, reads, wrote, usual):   # of a pause of d seconds from b on -> (its name, what speaks for it)
    e = b + d; full = sum(m["full_ms"] for m in mem if b < m["t"] <= e + 1) / 1e3; read = sum(max(0.0, min(e, y) - max(b, x)) for x, y in merged(reads, b - 60, e + 60)); inside = [wrote.get(s, 0) for s in range(int(b) + 1, int(e))]
    words = f"waited for memory {full:.1f} s, bulk reads {min(read, d):.1f} s" + (f", {st.fmean(inside):.0f} tokens a second in all streams (usual {usual:.0f})" if inside else "")
    if full >= d / 3: return "memory", words
    if read >= d / 2: return "others' reads", words
    if inside and usual and st.fmean(inside) > .5 * usual: return "on the way", words
    return "not explained", words


def merged(spans, a, b):   # those that lie in a..b, laid together where they overlap
    out = []
    for x, y in sorted(s for s in spans if s[1] > a and s[0] < b):
        if out and x <= out[-1][1]: out[-1][1] = max(out[-1][1], y)
        else: out.append([x, y])
    return out


def main(run):
    d = Path(run); mem, rows, log = lines(d / "mem.jsonl"), [r for f in d.glob("*.turns.jsonl") for r in lines(f)], d / "rec/log.jsonl"; missing = [n for n, x in (("mem.jsonl", mem), ("the client's rows", rows), ("the engine's log with times", log.is_file())) if not x]
    if missing: print("MISSING: " + ", ".join(missing)); return 3
    reads, wrote = [], Counter()
    for l in open(log):
        x = json.loads(l)
        if m := re.search(r"batch acceptance: .* tokens (\d+)", x["l"]): wrote[int(x["t"])] += int(m[1])
        elif m := re.search(r"ds41 bulk: \d+ rows at \d+ in \d+ chunks?, ([\d.]+) ms", x["l"]): reads.append((x["t"] - 1 - float(m[1]) / 1e3, x["t"]))   # (the log is read once a second)
    ok, bad = [r for r in rows if "error" not in r], [r for r in rows if "error" in r]; four = [r for r in ok if r["phase"] == "four"]; start = min(r["at"] for r in rows); end = max(r["at"] + r.get("turn", 0) for r in rows); served = [m for m in mem if start <= m["t"] <= end]; usual = st.median(wrote[s] for s in range(int(start), int(end)) if wrote.get(s))
    print(f"{d.name}: {len(ok)} of {len(rows)} requests in {(end - start) / 60:.0f} minutes, {sum(r['n'] for r in ok)} tokens written\n\n| From | Engine's own, GiB | File pages, GiB | Box free, GiB, least | Page faults from disk a second | Reclaim in its own faults | Reclaim of the box: background, in somebody's way | Everybody waited for memory, s | Turns an hour, four agents | Pauses over 1.0 s |\n|---|---|---|---|---|---|---|---|---|---|")
    waits, t = [], start
    while t < end:
        c = [m for m in served if t <= m["t"] < t + 600]; f = [r for r in four if t <= r["at"] + r["turn"] < t + 600]
        if c:
            s = lambda k: sum(m[k] for m in c); busy = [r["at"] for r in four if t <= r["at"] < t + 600]; waits.append(s("full_ms") / 1e3 if len(c) > 300 else 0)
            print(f"| {h(t)} | {max(m['anon'] for m in c) / 1024:.1f} | {max(m['file'] for m in c) / 1024:.1f} | {min(sum(m['free']) for m in c) / 1024:.1f} | {s('majfault') / len(c):.0f} | {s('own_reclaim')} | {s('box_background')}, {s('box_direct')} | {s('full_ms') / 1e3:.1f} | {3600 * len(f) / max(1, max(busy) - min(busy)) if len(busy) > 1 else 0:.0f} | {sum(g > 1 for r in ok for a, g in r['stood'] if t <= a < t + 600)} |")
        t += 600
    P = sorted((a, g, r["who"], r["phase"]) for r in ok for a, g in r["stood"] if g > 1.0); why = [(p, *cause(p[0], p[1], mem, reads, wrote, usual)) for p in P]
    print(f"\n{len(P)} pauses of over 1.0 s" + (": " + ", ".join(f"{n} {k}" for k, n in Counter(w for _, w, _ in why).most_common()) if P else "")); [print(f"  {h(a)} {who} ({ph}) {g:.1f} s: {w}. {x}") for (a, g, who, ph), w, x in why]
    # the quarters: a new client begins with open-a
    marks = sorted(r["at"] for r in rows if r["phase"] == "open-a"); parts = [[r for r in four if a <= r["at"] < b] for a, b in zip(marks, [*marks[1:], end + 1])]; pace = [3600 * len(p) / (max(r["at"] + r["turn"] for r in p) - min(r["at"] for r in p)) if len(p) > 1 else 0 for p in parts]
    print("\nturns an hour with four agents, quarter by quarter: " + ", ".join(f"{x:.0f}" for x in pace)); own = [m["anon"] for m in served if m["t"] > start + 600]; grew = (st.median(own[-60:]) - st.median(own[:60])) / 1024 if len(own) > 120 else None
    limit = sum(m["at_limit"] for m in served); stalls = sum(m["box_stalls"] for m in served); print(f"the engine's own memory from the tenth minute on: {'-' if grew is None else f'{grew:+.2f} GiB'}; private data {served[-1]['data'] / 1024:.1f} GiB; at the container's limit {limit} times; the box had somebody clear memory himself {stalls} times; memory available on the box at least {min(m['avail'] for m in served) / 1024:.0f} GiB")
    wrong = [f"{len(bad)} requests failed"] * bool(bad) + [f"at the container's limit {limit} times"] * bool(limit) + [f"{n} pauses for want of memory" for n in [sum(w == "memory" for _, w, _ in why)] if n] + [f"everybody waited for memory for {max(waits):.1f} s in ten minutes"] * (max(waits, default=0) > 1) + ([f"the engine's own memory grew by {grew:.1f} GiB"] if grew is not None and grew >= 1 else []) + ([f"the third quarter {100 * (pace[2] / pace[0] - 1):+.0f}% against the first"] if len(pace) > 2 and pace[0] and pace[2] < .9 * pace[0] else [])
    short = [x for x, y in (("fewer than three quarters", len(pace) < 3), ("less than forty minutes", end - start < 2400), (f"{len(served)} seconds of memory for {end - start:.0f}", len(served) < .9 * (end - start))) if y]
    print("NOT GOOD: " + "; ".join(wrong) if wrong else "NOT TO BE JUDGED: " + "; ".join(short) if short else "GOOD: these memory settings hold for an hour of four agents"); return 1 if wrong else 3 if short else 0


if __name__ == "__main__": sys.exit(main(sys.argv[1]) if len(sys.argv) == 2 else __doc__)
