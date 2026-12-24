#!/usr/bin/env python3
"""Agents that play a script: the same prompts and, from an engine with fixed replies (a lab build: FNX_REPLIES_IN), the same replies, token for token. Then every run does the same work, and the plain clock says who is faster.

    script_bench.py record --out DIR [--set /bench/agent] [--lengths real]      once for each set, with the parent: six agents write what they write (FNX_REPLIES_OUT keeps the replies); DIR/script.json gets every agent's whole conversation
                                                                                and where each of its requests ends
    script_bench.py play --script script.json --out DIR four six two one       the phases, each from its own fixed place in the conversations

A phase: every agent sends the turn before its piece once more (not counted: whatever the phase before left in its lane is cut back to there), all wait for each other, then each plays its PIECE, the same turns in every run, and goes on with the turns
behind it (not counted) until the slowest has finished its own: so all are at work all the time. The measure is each agent's own time for its piece, from the common start to its last word; added up as turns an hour. A run counts only if every
request ended, every reply was the recorded one, and nobody ran out of script. DIR/LABEL.turns.jsonl is agent_bench.py's, with `k` (the turn) and `counted`; what a phase came to stands in DIR/LABEL.script.jsonl and summary.txt."""
import argparse, hashlib, json, os, statistics as st, sys, threading, time
from pathlib import Path

import agent_bench as B

ORDER = "four", "six", "two", "one"   # as they stand in the conversations: a and b are in all of them but the last, c and d in the first two, e and f in the second
AGENTS = dict(four="abcd", six="abcdef", two="ab", one="a")
# real: ten lengths of a reply, the tenths of what real agents wrote in the omnigent run of 23 December (223 requests: 44 to 7,297 tokens, mean 1,469; the longest cut to 4,000), so that ten turns in a row have them all
WRITE = 44, 106, 821, 4000, 84, 467, 2849, 67, 206, 1609
HARD = ("Before you take the next step, work out what happens in this code when two requests arrive at the same moment. Go through every order of events you can think of, one after the other, with the values at each point, and only then go on.",
        "Stop here for a moment. Go through everything you have read so far, file by file, and hold your picture of it against the code for contradictions. Take each one apart in detail before you go on.",
        "Think about how you would test what you have just read. Work through at least fifteen cases in detail, with the input, what happens at every step, and the result, before you go on.",
        "Trace one call through this code by hand, line by line, with concrete values, from its entry to its return. Then do the same with an empty input and with a very large one. After that go on.",
        "Somebody suspects an error by one in what you have just read. Prove that there is none, or find it: check every boundary, every loop and every slice one by one, and only then go on.",
        "Weigh at least four different ways to solve the task against each other: for each what has to change in which file, what could break, what it costs at run time. Think each through to the end before you go on.",
        "Work out what this part costs when the input is a thousand times as long: count the steps of every loop and every copy, compare the terms, and check your sum by a second way. Then go on.")


def layout(kind):   # -> {phase: {agent: first counted turn}}, turns counted, turns behind, turns an agent needs in all; turn 0 is the long read, 1 the first that is sent once more
    piece, behind = (10, 6) if kind == "real" else (40, 20)
    at, first = {w: 2 for w in "abcdef"}, {}
    for p in ORDER:
        first[p] = {w: at[w] for w in AGENTS[p]}
        for w in AGENTS[p]: at[w] += piece
    return first, piece, behind, {w: max(f[w] for f in first.values() if w in f) + piece + (behind if w in "ab" and False else 0) for w in "abcdef"}


def needs(kind, phases=ORDER):   # the last turn an agent can come to, over all phases it is in
    first, piece, behind, _ = layout(kind)
    return {w: max(first[p][w] + piece + (behind if len(AGENTS[p]) > 1 else 0) for p in phases if w in AGENTS[p]) for w in "abcdef" if any(w in AGENTS[p] for p in phases)}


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


class Client(B.Client):   # the same, but a reply's own fingerprint goes into its row
    def ask(self, who, messages, tools, seed, phase, most=None):
        row, reply, calls = super().ask(who, messages, tools, seed, phase, most)
        row["said"] = hashlib.sha256(json.dumps([reply.get("reasoning_content"), reply.get("content"), [[c["function"]["name"], c["function"]["arguments"]] for c in reply.get("tool_calls") or []]]).encode()).hexdigest()[:16]
        return row, reply, calls


def load(a):   # the set's six conversations, as agent_bench.py plays them
    folder = Path(a.set); own = folder / "lengths.json"
    if own.exists(): B.EVEN = tuple(json.loads(own.read_text()))
    c, repo = Client(a), B.Repo(json.loads((folder / "repo.json").read_text())); D = {n: json.loads((folder / f"{n}.json").read_text()) for n in "abc"}
    s = {n: Writer(c, n, D[n], repo, i + 1, real=a.lengths == "real") for i, n in enumerate("abc")}
    s.update({n: Writer(c, n, B.moved_on(D[of]), repo, i + 4, real=a.lengths == "real") for i, (n, of) in enumerate(zip("def", "abc"))})
    return s


def say(a, line):
    print(line, flush=True)
    with open(Path(a.out) / "summary.txt", "a") as f: f.write(line + "\n")


def record(a):
    s, need, bad, t0 = load(a), needs(a.lengths), [], time.monotonic()
    if a.short: need = {w: min(n, a.short) for w, n in need.items()}

    def go(w):
        while len(s[w].turns) < need[w]:
            r = s[w].turn("record")
            if "error" in r: bad.append((w, r["error"][:200])); return
    s_open = threading.Semaphore(2)   # (two long reads at a time)

    def first(w):
        with s_open: r = s[w].turn("open-" + w)
        if "error" in r: bad.append((w, r["error"][:200])); return
        go(w)
    ts = [threading.Thread(target=first, args=(w,)) for w in need]
    for x in ts: x.start()
    for x in ts: x.join()
    out = dict(set=str(a.set), lengths=a.lengths, short=a.short, agents={w: dict(messages=s[w].messages, tools=s[w].tools, turns=s[w].turns) for w in need}); text = json.dumps(out)
    (Path(a.out) / "script.json").write_text(text)
    n = [t["n"] for w in need for t in s[w].turns[1:]]; r = [t["new"] for w in need for t in s[w].turns[1:]]; q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
    say(a, f"{a.label} recorded: {sum(len(s[w].turns) for w in need)} turns of {len(need)} agents in {time.monotonic() - t0:.0f} s, script {hashlib.sha256(text.encode()).hexdigest()[:16]}; read a turn: middle {q(r, .5)}, mean {st.fmean(r):.0f}, 9 in 10 under {q(r, .9)}; "
           f"written: quarter {q(n, .25)}, middle {q(n, .5)}, three quarters {q(n, .75)}, 9 in 10 {q(n, .9)}, mean {st.fmean(n):.0f}; the longest conversation {max(t['prompt'] for w in need for t in s[w].turns)} tokens" + (f"; FAILED {bad}" if bad else ""))
    return 1 if bad else 0


def play(a):
    text = Path(a.script).read_text(); d = json.loads(text); first, piece, behind, _ = layout(d["lengths"]); c = Client(a); A = d["agents"]; opened, failed, log = set(), 0, open(Path(a.out) / f"{a.label}.script.jsonl", "a")
    if d.get("short"): piece, behind, first = 2, 6, {p: {w: 2 + 2 * ORDER.index(p) for w in AGENTS[p]} for p in ORDER}   # (a rehearsal's)
    say(a, f"{a.label}: script {hashlib.sha256(text.encode()).hexdigest()[:16]}, set {d['set']}, {piece} turns an agent count")

    def turn(w, k, phase, counted):   # turn k of w's conversation, word for word as recorded
        t = A[w]["turns"][k]; row, _, _ = c.ask(w, A[w]["messages"][:t["upto"]], A[w]["tools"], t["seed"], phase, t["most"])
        row.update(k=k, counted=counted, same="error" not in row and row["said"] == t["said"] and row["n"] == t["n"] and row["prompt"] == t["prompt"]); return row

    for p in a.phases:
        who = AGENTS[p]
        for w in who:
            if w not in opened: opened.add(w); r = turn(w, 0, f"open-{w}", False); failed += "error" in r or not r["same"]; say(a, f"{a.label} open-{w}: read {r.get('new')} in {(r.get('prompt_ms') or 0) / 1e3:.1f} s, " + ("the recorded reply" if r["same"] else f"NOT THE RECORDED REPLY {r.get('error', '')}"))
        rows, lock, begin, over, t0, through = [], threading.Lock(), threading.Barrier(len(who)), threading.Event(), [0.0], {}
        lib = c.out   # (turns.jsonl: ask() writes a row before k and counted are known, so they get a file of their own)

        def go(w):
            f = first[p][w]; r = turn(w, f - 1, f"{p}-before", False)
            with lock: rows.append(r)
            if begin.wait() == 0: t0[0] = time.monotonic()
            for k in range(f, f + piece + (behind if len(who) > 1 else 0)):
                r = turn(w, k, p, k < f + piece)
                with lock:
                    rows.append(r)
                    if "error" in r: over.set(); return
                    if k == f + piece - 1: through[w] = r["last"]
                    if len(through) == len(who): over.set()
                if over.is_set(): return
            with lock: rows.append(dict(who=w, ran_out=True))
        ts = [threading.Thread(target=go, args=(w,)) for w in who]
        for x in ts: x.start()
        for x in ts: x.join()
        R = [r for r in rows if "k" in r]; out = [r["who"] for r in rows if r.get("ran_out")] if len(who) > 1 else []; bad = [r for r in R if "error" in r]; other = [r for r in R if "error" not in r and not r["same"]]; C = [r for r in R if r.get("counted") and "error" not in r]
        whole = len(through) == len(who) and not bad and not other and not out; start = min((r["sent"] for r in C), default=0.0); took = {w: through[w] - start for w in through}
        rate = 3600 * sum(piece / x for x in took.values()) if whole else None; q = lambda v, x: sorted(v)[min(len(v) - 1, int(x * len(v)))] if v else float("nan"); failed += not whole
        m = dict(label=a.label, phase=p, valid=whole, turns_h=rate, took=took, piece=piece, requests=len(R), errors=len(bad), other=len(other), ran_out=out, read=sum(r["new"] for r in C), written=sum(r["n"] for r in C), start=start, end=max(through.values(), default=0.0))
        log.write(json.dumps(m) + "\n"), log.flush()
        with open(Path(a.out) / f"{a.label}.k.jsonl", "a") as f:
            for r in R: f.write(json.dumps({k: r.get(k) for k in ("phase", "who", "k", "counted", "same", "sent", "first", "last", "n", "new", "pause", "prompt_ms", "error")}) + "\n")
        say(a, f"{a.label} {p}: " + (f"{rate:.0f} turns an hour by each agent's own clock" if whole else "DOES NOT COUNT") + f"; an agent's piece of {piece} turns took " + ", ".join(f"{w} {took[w]:.1f}" for w in sorted(took)) + f" s; {len(R)} requests, {len(bad)} failed, {len(other)} other than recorded"
               + (f", OUT OF SCRIPT: {out}" if out else "") + f"; read {m['read']}, written {m['written']}; first word {q([r['first'] for r in C], .5):.2f} s, 19 in 20 within {q([r['first'] for r in C], .95):.2f}, the longest {max((r['first'] for r in C), default=0):.2f}; "
               f"a writer stood still {max((r['pause'] for r in C), default=0):.2f} s at most, 19 in 20 replies {q([r['pause'] for r in C], .95):.2f}")
        if bad: say(a, f"{a.label} {p}: FIRST ERROR {bad[0]['who']} turn {bad[0]['k']}: {bad[0]['error'][:300]}"); break
    return 1 if failed else 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=("record", "play")); ap.add_argument("phases", nargs="*", default=[])
    ap.add_argument("--url", default=os.environ.get("SERVER_URL", "http://127.0.0.1:8097")); ap.add_argument("--set", default="/bench/agent"); ap.add_argument("--script"); ap.add_argument("--out", default="/out"); ap.add_argument("--label", default="script")
    ap.add_argument("--lengths", choices=("short", "real"), default="short", help="record: replies as they come, or as long as real agents wrote (and pieces of 10 turns instead of 40)"); ap.add_argument("--short", type=int, help="record: so many turns at most, for a rehearsal")
    ap.add_argument("--model"); ap.add_argument("--think", default="high"); ap.add_argument("--most", type=int, default=1000); ap.add_argument("--temp", type=float, default=0.6); ap.add_argument("--top-p", type=float, default=0.95); ap.add_argument("--limit", type=float, default=600)
    a = ap.parse_args(); a.even, a.large = True, False; a.phases = a.phases or list(ORDER)
    if bad := [p for p in a.phases if p not in ORDER]: sys.exit(f"no such phase: {bad}")
    if a.what == "play" and [p for p in ORDER if p in a.phases] != a.phases: sys.exit(f"the phases stand in the conversations in this order: {' '.join(ORDER)}")
    sys.exit(record(a) if a.what == "record" else play(a))


if __name__ == "__main__": main()
