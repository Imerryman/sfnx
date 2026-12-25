#!/usr/bin/env python3
"""Agents that play a script: the same prompts and, from an engine with fixed replies (a lab build: FNX_REPLIES_IN), the same replies, token for token. Then every run does the same work, and the plain clock says who is faster.

    script_bench.py record --out DIR [--set /bench/agent] [--lengths real]      once for each set, with the parent: six agents write what they write (FNX_REPLIES_OUT keeps the replies); DIR/script.json gets every agent's whole conversation
                                                                                and where each of its requests ends
    script_bench.py play --script script.json --out DIR four six two one       the phases, each from its own fixed place in the conversations

A phase: every agent sends the turn before its piece once more (not counted: whatever the lane holds is cut back to there), all wait for each other, and at that barrier the clock starts. Each plays its PIECE, the same turns in every run, and goes on with the
turns behind it, which nobody but this program can tell from the counted ones, over and over from their first, until the slowest has finished its own: so all are at work all the time, however unequal their pieces are. No turn is in two phases' pieces, nor in a piece and behind another. An agent's time ends when its last
counted request has ended and has been held against the recording. The measure: all counted turns over the MEAN of the agents' times, as turns an hour (a sum of single rates would pay for sharing unequally); beside it the same by the last one to finish.

A phase counts only if every request of the run so far ended, every reply was the recorded one (text, tokens, end) and no agent's thread died; else it says why, and the program ends with 1. DIR/LABEL.k.jsonl: a line a request
and one a barrier, from which script_score.py works everything out again; summary.txt: a line a phase. The script and the replies stay with whoever runs the test: nobody who builds may see them."""
import argparse, hashlib, itertools, json, os, statistics as st, sys, threading, time, traceback
from pathlib import Path

import agent_bench as B

ORDER = "four", "six", "two", "one"   # as they stand in the conversations
AGENTS = dict(four="abcd", six="abcdef", two="ef", one="a")
# real: ten lengths of a reply, the tenths of what real agents wrote in the omnigent run of 23 December (223 requests: 44 to 7,297 tokens, mean 1,469; the longest cut to 4,000), so that ten turns in a row have them all
WRITE = 44, 106, 821, 4000, 84, 467, 2849, 67, 206, 1609
HARD = ("Before you take the next step, work out what happens in this code when two requests arrive at the same moment. Go through every order of events you can think of, one after the other, with the values at each point, and only then go on.",
        "Stop here for a moment. Go through everything you have read so far, file by file, and hold your picture of it against the code for contradictions. Take each one apart in detail before you go on.",
        "Think about how you would test what you have just read. Work through at least fifteen cases in detail, with the input, what happens at every step, and the result, before you go on.",
        "Trace one call through this code by hand, line by line, with concrete values, from its entry to its return. Then do the same with an empty input and with a very large one. After that go on.",
        "Somebody suspects an error by one in what you have just read. Prove that there is none, or find it: check every boundary, every loop and every slice one by one, and only then go on.",
        "Weigh at least four different ways to solve the task against each other: for each what has to change in which file, what could break, what it costs at run time. Think each through to the end before you go on.",
        "Work out what this part costs when the input is a thousand times as long: count the steps of every loop and every copy, compare the terms, and check your sum by a second way. Then go on.")


def layout(piece, behind):   # -> {phase: {agent: its first counted turn}}, {agent: turns it needs}. Turn 0 is the long read, 1 the first that is sent once more
    at, first = {w: 2 for w in "abcdef"}, {}
    for p in ORDER:
        first[p] = {w: at[w] for w in AGENTS[p]}
        for w in AGENTS[p]: at[w] += piece + (behind if len(AGENTS[p]) > 1 else 0)
    return first, at


SIZES = dict(real=(10, 6), short=(30, 15), tiny=(2, 6), check=(2, 2))   # turns that count, turns behind them; tiny: a rehearsal's; check: a first try of a build on the cards


class Writer(B.Session):   # an agent as agent_bench.py has them, whose replies are as long as real ones were
    def __init__(self, *a, real=False): super().__init__(*a); self.real, self.turns = real, []

    def turn(self, phase, most=None):
        want = WRITE[(self.at + 3 * self.seed) % len(WRITE)] if self.real else None; most = want if want and want > 400 else self.c.args.most
        if want and want > 400 and self.at:   # (the turn before it left a tool's answer or the user's word as the last message)
            last = self.messages[-1]; say = HARD[(self.at + self.seed) % len(HARD)]
            if last["role"] == "tool": self.messages[-1] = dict(last, content=last["content"] + "\n\n" + say)
            else: self.messages[-1] = dict(role="user", content=say)
        upto, seed = len(self.messages), self.seed * 1000 + self.at
        row = super().turn(phase, most)
        if "error" not in row: self.turns.append(dict(upto=upto, most=most, seed=seed, n=row["n"], finish=row["finish"], prompt=row["prompt"], new=row["new"], want=want, said=row["said"]))
        return row


class Client(B.Client):   # the same, but a reply's own fingerprint goes into its row (`done`, when the server's last line had been read, and `ended`, that it was [DONE], are agent_bench.py's)
    def ask(self, who, messages, tools, seed, phase, most=None):
        row, reply, calls = super().ask(who, messages, tools, seed, phase, most)
        row["said"] = hashlib.sha256(json.dumps([reply.get("reasoning_content"), reply.get("content"), [[c["function"]["name"], c["function"]["arguments"]] for c in reply.get("tool_calls") or []]]).encode()).hexdigest()[:16]
        return row, reply, calls


def load(a):   # the set's six conversations, as agent_bench.py plays them
    folder = Path(a.set); own = folder / "lengths.json"
    if own.exists(): B.EVEN = tuple(json.loads(own.read_text()))
    c, repo = Client(a), B.Repo(json.loads((folder / "repo.json").read_text())); D = {n: json.loads((folder / f"{n}.json").read_text()) for n in "abc"}
    s = {n: Writer(c, n, D[n], repo, i + 1, real=a.lengths in ("real", "tiny")) for i, n in enumerate("abc")}
    s.update({n: Writer(c, n, B.moved_on(D[of]), repo, i + 4, real=a.lengths in ("real", "tiny")) for i, (n, of) in enumerate(zip("def", "abc"))})
    return s


def code(): return hashlib.sha256(b"".join(Path(m.__file__).read_bytes() for m in (B, sys.modules[__name__]))).hexdigest()[:16]   # which client this is


def asks(a): return dict(think=a.think, temp=a.temp, top_p=a.top_p, most=a.most, limit=a.limit)   # and how it asks


def say(a, line):
    print(line, flush=True)
    with open(Path(a.out) / "summary.txt", "a") as f: f.write(line + "\n")


def record(a):
    s, need, bad, t0, gate = load(a), layout(*SIZES[a.lengths])[1], [], time.monotonic(), threading.Semaphore(2)   # (two long reads at a time)

    def go(w):
        try:
            with gate: r = s[w].turn("open-" + w)
            while "error" not in r and len(s[w].turns) < need[w]: r = s[w].turn("record")
            if "error" in r: bad.append(f"{w}: {r['error'][:200]}")
        except Exception: bad.append(f"{w}: {traceback.format_exc()[-300:]}")
    ts = [threading.Thread(target=go, args=(w,)) for w in need]
    for x in ts: x.start()
    for x in ts: x.join()
    out = dict(set=str(a.set), lengths=a.lengths, sizes=SIZES[a.lengths], asks=asks(a), agents={w: dict(messages=s[w].messages, tools=s[w].tools, turns=s[w].turns) for w in need}); text = json.dumps(out)
    (Path(a.out) / "script.json").write_text(text)
    n = [t["n"] for w in need for t in s[w].turns[1:]] or [0]; r = [t["new"] for w in need for t in s[w].turns[1:]] or [0]; q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
    say(a, f"{a.label} recorded: {sum(len(s[w].turns) for w in need)} of {sum(need.values())} turns of {len(need)} agents in {time.monotonic() - t0:.0f} s, script {hashlib.sha256(text.encode()).hexdigest()[:16]}; read a turn: middle {q(r, .5)}, mean {st.fmean(r):.0f}, 9 in 10 under {q(r, .9)}; "
           f"written: quarter {q(n, .25)}, middle {q(n, .5)}, three quarters {q(n, .75)}, 9 in 10 {q(n, .9)}, mean {st.fmean(n):.0f}; the longest conversation {max((t['prompt'] for w in need for t in s[w].turns), default=0)} tokens" + (f"; FAILED {bad}" if bad else ""))
    return 1 if bad or any(len(s[w].turns) < need[w] for w in need) else 0


def play(a):
    text = Path(a.script).read_text(); d = json.loads(text); (piece, behind), A, c, key = d["sizes"], d["agents"], Client(a), hashlib.sha256(text.encode()).hexdigest()[:16]; first, _ = layout(piece, behind); opened, faults = set(), []   # faults: whatever went wrong in this run so far; from there on nothing counts
    short = [f"{w} has {len(A[w]['turns'])} turns, {p} needs {first[p][w] + piece + (behind if len(AGENTS[p]) > 1 else 0)}" for p in a.phases for w in AGENTS[p] if len(A[w]["turns"]) < first[p][w] + piece + (behind if len(AGENTS[p]) > 1 else 0)]
    if short: say(a, f"{a.label}: the script is too short: {'; '.join(short)}"); return 2
    out, lock = open(Path(a.out) / f"{a.label}.k.jsonl", "a"), threading.Lock()

    def note(x):
        with lock: out.write(json.dumps(x) + "\n"), out.flush()
    note(dict(run=a.label, load=a.load, script=key, set=d["set"], piece=piece, behind=behind, phases=a.phases, at=time.time(), client=code(), asks=asks(a))); say(a, f"{a.label}: load {a.load}, script {key}, set {d['set']}, {piece} turns an agent count")

    def turn(w, k, phase, kind, lap=0):   # turn k of w's conversation, word for word as recorded, and held against the recording; kind: open, before, counted, behind (lap: how often it was there already)
        t = A[w]["turns"][k]; row, _, _ = c.ask(w, A[w]["messages"][:t["upto"]], A[w]["tools"], t["seed"], phase, t["most"]); why = row.get("error") or ("" if row.get("ended") else "the server's last line is missing") or ", ".join(f"{x}: {row.get(x)} for {t[x]}" for x in ("prompt", "n", "finish", "said") if row.get(x) != t[x])
        x = {y: row.get(y) for y in ("sent", "first", "last", "done", "ended", "n", "new", "prompt", "finish", "pause", "prompt_ms", "at")}; x.update(phase=phase, who=w, k=k, kind=kind, lap=lap, same=not why, why=why or None); note(x)
        if why: faults.append(f"{phase} {w} turn {k}: {why[:200]}")
        return x

    for p in a.phases:
        who = AGENTS[p]
        for w in who:
            if w not in opened and not faults: opened.add(w); r = turn(w, 0, f"open-{w}", "open"); say(a, f"{a.label} open-{w}: read {r['new']} in {(r['prompt_ms'] or 0) / 1e3:.1f} s, " + ("the recorded reply" if r["same"] else f"NOT AS RECORDED: {r['why']}"))
        if faults: break
        start, over, through, rows = [0.0], threading.Event(), {}, []
        begin = threading.Barrier(len(who), action=lambda: (start.__setitem__(0, time.monotonic()), note(dict(phase=p, barrier=start[0], agents=who, piece=piece, first=first[p]))))

        def go(w):
            try:
                f = first[p][w]; r = turn(w, f - 1, p, "before")
                if not r["same"]: begin.abort(); over.set(); return
                begin.wait(a.limit)
                for i in itertools.count():
                    j = i - piece; r = turn(w, f + i, p, "counted") if j < 0 else turn(w, f + piece + j % behind, p, "behind", j // behind)   # (the first of a lap cuts the lane back to there, as the turn before the piece does)
                    with lock: rows.append(r)
                    if not r["same"]: over.set(); return
                    if j == -1: through[w] = r["done"] - start[0]
                    if len(through) == len(who): over.set()
                    if over.is_set(): return
            except Exception as e:
                faults.append(f"{p} {w}: its thread died: {e!r}"); note(dict(phase=p, who=w, died=repr(e)[:300])); begin.abort(); over.set()
        ts = [threading.Thread(target=go, args=(w,)) for w in who]
        for x in ts: x.start()
        for x in ts: x.join()
        whole = not faults and len(through) == len(who); C = [r for r in rows if r["kind"] == "counted" and r["same"]]; q = lambda v, x: sorted(v)[min(len(v) - 1, int(x * len(v)))] if v else float("nan")
        say(a, f"{a.label} {p}: " + (f"{3600 * piece * len(who) / st.fmean(through.values()):.0f} turns an hour over the mean of the agents' times, {3600 * piece * len(who) / max(through.values()):.0f} by the last to finish" if whole else "DOES NOT COUNT: " + "; ".join(faults or ["not everybody finished"]))
               + "; a piece took " + ", ".join(f"{w} {through[w]:.1f}" for w in sorted(through)) + f" s; {len(rows) + len(who)} requests, read {sum(r['new'] for r in C)}, written {sum(r['n'] for r in C)}; first word {q([r['first'] for r in C], .5):.2f} s, 19 in 20 within {q([r['first'] for r in C], .95):.2f}, "
               f"the longest {max((r['first'] for r in C), default=0):.2f}; a writer stood still {max((r['pause'] for r in C), default=0):.2f} s at most")
        if not whole: break
    note(dict(run=a.label, end=True, faults=faults, phases_asked=a.phases, at=time.time())); say(a, f"{a.label}: " + ("the whole run counts" if not faults else "THE RUN DOES NOT COUNT"))
    return 1 if faults else 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=("record", "play")); ap.add_argument("phases", nargs="*", default=[])
    ap.add_argument("--url", default=os.environ.get("SERVER_URL", "http://127.0.0.1:8097")); ap.add_argument("--set", default="/bench/agent"); ap.add_argument("--script"); ap.add_argument("--load", default="none", help="play: the load's number in the referee's manifest"); ap.add_argument("--out", default="/out"); ap.add_argument("--label", default="script")
    ap.add_argument("--lengths", choices=tuple(SIZES), default="short", help="record: replies as they come (short: pieces of 30 turns; check: of 2), as long as real agents wrote (real: 10 turns; tiny: 2)")
    ap.add_argument("--model"); ap.add_argument("--think", default="high"); ap.add_argument("--most", type=int, default=1000); ap.add_argument("--temp", type=float, default=0.6); ap.add_argument("--top-p", type=float, default=0.95); ap.add_argument("--limit", type=float, default=600)
    a = ap.parse_intermixed_args(); a.even, a.large = True, False; a.phases = a.phases or list(ORDER)
    if bad := [p for p in a.phases if p not in ORDER]: sys.exit(f"no such phase: {bad}")
    if a.what == "play" and [p for p in ORDER if p in a.phases] != a.phases: sys.exit(f"the phases stand in the conversations in this order: {' '.join(ORDER)}")
    sys.exit(record(a) if a.what == "record" else play(a))


if __name__ == "__main__": main()
