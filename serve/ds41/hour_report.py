#!/usr/bin/env python3
"""An hour of four agents (hour.sh): does the service hold its pace with a full memory, and why did a writer stand still? python3 hour_report.py RUN

THE RULE, written down on 24 December 2026, before the first run (1224-213325-hour); the store in 3 was left out behind that run, before the second. The memory settings are good for daily use if
  1. every request ended, no clock of the server had to end one or the engine, and the engine never came to its container's limit;
  2. no pause of over 1.0 s has memory as its cause, and nobody waited for memory for more than 1 s in all in any ten minutes;
  3. the engine's own memory, without the store of parked conversations (which has a budget of its own), grows by less than 1 GiB from the tenth minute to the end;
  4. the third quarter, the first one's conversations again, gets no more than 10% fewer turns done than the first, each of 150 tokens written and 350 read (turns_equal.py: their time on turns as they came, set to equal ones).
     Until 25 December 2026 turns were counted as they came. 1225-074255-hour missed the point that way (-12.5%) and keeps that verdict: its third quarter had larger turns and one whole conversation more to read; with equal turns -5% (-13 to +3).
Pauses with another cause don't decide here; they are listed, each with its cause:
  memory          everybody in the container waited for memory for a third of the pause or more (the kernel's own account, memory.pressure)
  others' reads   prompts were read in bulk during half of it or more
  on the way      the engine wrote as many tokens in it as in other seconds: they did not get through at once
  not explained   none of these
Every stop and every word of the server's clocks is counted from both logs (EVENTS), with the times of the first ones. What the server does not write: a client that takes nothing for two minutes ends as one that has gone; and the engine's word that a stream waits for a page (BWAIT) shows as "waits for a page" in its own log.
Exit code: 0 good, 1 not, 3 something is missing."""
import json, re, statistics as st, subprocess, sys, tempfile, time
from collections import Counter
from pathlib import Path

h = lambda t: time.strftime("%H:%M:%S", time.gmtime(t))
EVENTS = [   # what is counted, the line it is told by, and whether it means that something went wrong
    ("a request's clock: the engine went on but said nothing of it, it was ended", r"said nothing of .*: that request ends", True),
    ("the engine did not end a request it was told to stop, and was ended", r"did not say in .* is over, which it was told to stop|did not finish the request after it was stopped", True),
    ("the engine's clock: it said nothing at all", r"engine process \d+ said nothing for|has said nothing for", True),
    ("the engine had stopped and was started again", r"the engine had stopped", True),
    ("a slot refused, or busy without a request", r"the engine refused slot|marked busy with no request", True),
    ("a stop sent to the engine (BSTOP, STOP)", r"send> B?STOP\b", False),
    ("stopped: the engine ended a reply before its end", r"slot \d+ done: .*\(cancel\)", False),
    ("of these, its client had gone", r"\[sfnx\] done: .*\((?:disconnect|cancel), cancel=", False),
    ("the thinking budget was reached", r"thinking budget reached", False),
    ("the reply's limit was reached", r"slot \d+ done: .*\(length\)", False),
    ("the K/V pool was short", r"K/V pool short|waits for a page", False),
    ("a request had to wait for a slot", r"a request has waited \d+ s", False)]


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


def equal(first, third):   # the third quarter's turns an hour against the first's, if every turn wrote 150 tokens and read 350 -> (per cent, "from to"), or None
    with tempfile.TemporaryDirectory() as t:
        for n, p in (("first", first), ("third", third)): (d := Path(t) / n).mkdir(); (d / "x.turns.jsonl").write_text("".join(json.dumps(r) + "\n" for r in p))
        out = subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("turns_equal.py")), f"first={t}/first", f"third={t}/third", "150", "350", "four"], capture_output=True, text=True).stdout
    m = re.search(r"^\| four \| third \|[^|]*\| ([+-]\d+)% \(([+-]\d+) to ([+-]\d+)\)", out, re.M); return m and (int(m[1]), f"{m[2]} to {m[3]}")


def main(run):
    d = Path(run); mem, rows, log = lines(d / "mem.jsonl"), [r for f in d.glob("*.turns.jsonl") for r in lines(f)], d / "rec/log.jsonl"; missing = [n for n, x in (("mem.jsonl", mem), ("the client's rows", rows), ("the engine's log with times", log.is_file())) if not x]
    if missing: print("MISSING: " + ", ".join(missing)); return 3
    reads, wrote, events, store = [], Counter(), {n: [] for n, _, _ in EVENTS}, []   # (store: how much the parked conversations take, which the engine is allowed: --conversation-cache-mib)
    for l in open(log):
        x = json.loads(l)
        if m := re.search(r"batch acceptance: .* tokens (\d+)", x["l"]): wrote[int(x["t"])] += int(m[1])
        elif m := re.search(r"ds41 bulk: \d+ rows at \d+ in \d+ chunks?, ([\d.]+) ms", x["l"]): reads.append((x["t"] - 1 - float(m[1]) / 1e3, x["t"]))   # (the log is read once a second)
        elif m := re.search(r"conversation cache: .* bytes=(\d+)", x["l"]): store.append((x["t"], int(m[1]) / 2**30))
        else: [events[n].append(x["t"]) for n, p, _ in EVENTS if re.search(p, x["l"])]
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
    even = equal(parts[0], parts[2]) if len(parts) > 2 and pace[0] and pace[2] else None
    print("\nturns an hour with four agents, quarter by quarter, as they came: " + ", ".join(f"{x:.0f}" for x in pace) + (f"; with equal turns the third against the first {even[0]:+d}% ({even[1]})" if even else "; not enough of them to set the third against the first")); own = [m["anon"] for m in served if m["t"] > start + 600]; grew = (st.median(own[-60:]) - st.median(own[:60])) / 1024 if len(own) > 120 else None
    print("\nstops and clocks, from the engine's and the server's log:"); [print(f"  {len(v)} x {n}" + (": " + ", ".join(map(h, v[:6])) + (" ..." if len(v) > 6 else "") if v else "")) for n, v in events.items()]; fired = sum(len(events[n]) for n, _, w in EVENTS if w)
    limit = sum(m["at_limit"] for m in served); stalls = sum(m["box_stalls"] for m in served); held = lambda t: next((b for a, b in reversed(store) if a <= t), 0.0); bare = None if grew is None else grew - (held(end) - held(start + 630)); print(f"the engine's own memory from the tenth minute on: {'-' if grew is None else f'{grew:+.2f} GiB, of it the store of parked conversations {held(end) - held(start + 630):+.2f} (it holds {held(end):.1f} GiB now)'}; private data {served[-1]['data'] / 1024:.1f} GiB; at the container's limit {limit} times; the box had somebody clear memory himself {stalls} times; memory available on the box at least {min(m['avail'] for m in served) / 1024:.0f} GiB")
    wrong = [f"{len(bad)} requests failed: {bad[0]['error'][:120] if bad else ''}"] * bool(bad) + [f"a clock of the server fired {fired} times"] * bool(fired) + [f"at the container's limit {limit} times"] * bool(limit) + [f"{n} pauses for want of memory" for n in [sum(w == "memory" for _, w, _ in why)] if n] + [f"everybody waited for memory for {max(waits):.1f} s in ten minutes"] * (max(waits, default=0) > 1) + ([f"the engine's own memory grew by {bare:.1f} GiB, the store of parked conversations not counted"] if bare is not None and bare >= 1 else []) + ([f"the third quarter {even[0]:+d}% against the first, with equal turns"] if even and even[0] < -10 else [])
    short = [x for x, y in (("fewer than three quarters", len(pace) < 3), ("the first and the third quarter can't be compared", len(pace) > 2 and not even), ("less than forty minutes", end - start < 2400), (f"{len(served)} seconds of memory for {end - start:.0f}", len(served) < .9 * (end - start))) if y]
    print("NOT GOOD: " + "; ".join(wrong) if wrong else "NOT TO BE JUDGED: " + "; ".join(short) if short else "GOOD: these memory settings hold for an hour of four agents"); return 1 if wrong else 3 if short else 0


if __name__ == "__main__": sys.exit(main(sys.argv[1]) if len(sys.argv) == 2 else __doc__)
