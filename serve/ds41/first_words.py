#!/usr/bin/env python3
"""First words over many starting moments. Four agents play the ten turns that a phase of the final has for them round and round, with the recorded replies (script_bench.py's script), and every round begins with another draw of how long after each other they start. Two builds or settings play the same moments, each on loads of its own;
first_judge.py holds them against each other.

    first_words.py --script script.json --load NAME --moments 1-8 --out DIR      [--phase four] [--seed 20261225] [--secs 140] [--apart 20] [--half 5]

A round: all wait for each other; at that barrier the clock starts, and each agent begins after its own delay, drawn evenly from 0 to APART seconds by the seed and the moment's number. It plays its turns one after the other, over and over, and each that begins within SECS seconds of the barrier counts. Whoever is through with its counted ones goes on,
uncounted, with the shortest reply of its turns, until all are. The first half of the moments plays the first HALF turns of the phase, the second half the HALF behind them: the engine keeps six checkpoints of a conversation, one a turn, so it can go back five turns without reading any of it again.

A request that failed, or a reply that isn't the recorded one, ends the run, and it doesn't count (exit code 1). DIR/LABEL.k.jsonl: a line a request and one a round."""
import argparse, hashlib, itertools, json, os, random, sys, threading, time
from pathlib import Path

try: import final_client as S   # (beside the referee's client of this name, which is started in script_bench.py's place)
except ImportError: import script_bench as S


def delays(seed, moment, who, apart): r = random.Random(f"{seed} {moment}"); return {w: round(r.uniform(0, apart), 3) for w in who}
def moments(text): a, _, b = text.partition("-"); return list(range(int(a), int(b or a) + 1))


def run(a):
    text = Path(a.script).read_text(); d = json.loads(text); A, who, c = d["agents"], S.AGENTS[a.phase], S.Client(a); first = S.layout(*d["sizes"])[0][a.phase]; M = moments(a.moments); at, faults, lock = {}, [], threading.Lock(); out = open(Path(a.out) / f"{a.label}.k.jsonl", "a")
    if d["asks"] != S.asks(a): S.say(a, f"{a.label}: recorded with {d['asks']}, asked with {S.asks(a)}"); return 2
    if len(M) % 2 or any(len(A[w]["turns"]) < first[w] + 2 * a.half for w in who): S.say(a, f"{a.label}: an even number of moments, and {2 * a.half} turns of each agent in the script"); return 2

    def note(x):
        with lock: out.write(json.dumps(x) + "\n"), out.flush()

    def turn(w, k, kind, moment=None, lap=0):   # turn k of w's conversation, word for word as recorded, and held against the recording
        t = A[w]["turns"][k]; row, _, _ = c.ask(w, A[w]["messages"][:t["upto"]], A[w]["tools"], t["seed"], a.phase, t["most"]); why = row.get("error") or ("" if row.get("ended") else "the server's last line is missing") or ", ".join(f"{x}: {row.get(x)} for {t[x]}" for x in ("prompt", "n", "finish", "said") if row.get(x) != t[x])
        x = {y: row.get(y) for y in ("sent", "first", "last", "done", "n", "new", "prompt", "finish", "pause", "prompt_ms", "at")}; x.update(who=w, k=k, kind=kind, moment=moment, lap=lap, usual=t["new"], same=not why, why=why or None); note(x); at[w] = k
        if why: faults.append(f"{w} turn {k}: {why[:200]}")
        return not why

    note(dict(run=a.label, load=a.load, script=hashlib.sha256(text.encode()).hexdigest()[:16], phase=a.phase, half=a.half, secs=a.secs, apart=a.apart, seed=a.seed, moments=M, client=S.code(), own=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16], at=time.time()))
    for w in who:
        if not faults: turn(w, 0, "open")
    S.say(a, f"{a.label}: load {a.load}, moments {M[0]} to {M[-1]}, {len(who)} conversations " + ("open" if not faults else f"NOT OPEN: {faults}"))
    for i, m in enumerate(M if not faults else []):
        lo = {w: first[w] + a.half * (2 * i // len(M)) for w in who}; late, start, over, through, n = delays(a.seed, m, who, a.apart), [0.0], threading.Event(), set(), [0]
        begin = threading.Barrier(len(who), action=lambda: (start.__setitem__(0, time.monotonic()), note(dict(moment=m, barrier=start[0], late=late, lo=lo))))

        def go(w):
            try:
                while at[w] < lo[w] - 1:   # (what the lane has to hold before the round: after the opening one turn, between the halves the rest of the first)
                    if not turn(w, at[w] + 1, "onward", m): begin.abort(); return
                begin.wait(a.limit); time.sleep(max(0.0, start[0] + late[w] - time.monotonic())); brief = None
                for j in itertools.count():
                    if time.monotonic() < start[0] + a.secs: ok = turn(w, lo[w] + j % a.half, "counted", m, j // a.half); n[0] += 1
                    else:
                        with lock: through.add(w); len(through) == len(who) and over.set()
                        if over.is_set(): return
                        brief = brief or min(range(lo[w], min(at[w] + 1, lo[w] + a.half - 1) + 1), key=lambda k: A[w]["turns"][k]["n"]); ok = turn(w, brief, "behind", m)
                    if not ok: over.set(); return
                    if over.is_set() and faults: return
            except Exception as e: faults.append(f"{w}: its thread died: {e!r}"[:300]); begin.abort(); over.set()
        ts = [threading.Thread(target=go, args=(w,)) for w in who]
        for x in ts: x.start()
        for x in ts: x.join()
        if faults: break
        S.say(a, f"{a.label} moment {m}: {n[0]} turns count, delays {', '.join(f'{w} {late[w]:.1f}' for w in who)} s, {time.monotonic() - start[0]:.0f} s")
    note(dict(run=a.label, end=True, faults=faults, at=time.time())); S.say(a, f"{a.label}: " + ("the whole run counts" if not faults else "THE RUN DOES NOT COUNT: " + "; ".join(faults))); return 1 if faults else 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--url", default=os.environ.get("SERVER_URL", "http://127.0.0.1:8097")); ap.add_argument("--script", required=True); ap.add_argument("--load", default="none"); ap.add_argument("--out", default="/out"); ap.add_argument("--label", default="script"); ap.add_argument("--moments", default="1-8")
    ap.add_argument("--phase", choices=tuple(S.AGENTS), default="four"); ap.add_argument("--seed", type=int, default=20261225); ap.add_argument("--secs", type=float, default=140); ap.add_argument("--apart", type=float, default=20); ap.add_argument("--half", type=int, default=5)
    ap.add_argument("--model"); ap.add_argument("--think", default="high"); ap.add_argument("--most", type=int, default=1000); ap.add_argument("--temp", type=float, default=0.6); ap.add_argument("--top-p", type=float, default=0.95); ap.add_argument("--limit", type=float, default=600)   # (as script_bench.py asks)
    sys.exit(run(ap.parse_args()))


if __name__ == "__main__": main()
