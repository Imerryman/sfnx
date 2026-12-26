"""line_check.py RUN [PHASE]: the read hand-over on against off within one run, by turns: a turn belongs to the state in which all of it lies up to its first word (waits), or up to its end (turn time); 95% by drawing the on and off stretches anew"""
import json, random, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from window_rate import in_turn, really_new
run = sys.argv[1]; phase = sys.argv[2] if len(sys.argv) > 2 else "six"; S = in_turn(run); rnd = random.Random(1); q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
T = [t for f in Path(run).glob("*.turns.jsonl") for t in really_new([t for t in map(json.loads, open(f)) if "error" not in t]) if t["phase"] == phase]
last = {}
for t in sorted(T, key=lambda t: t["sent"]): t["all"] = t["last"] - last.get(t["who"], t["sent"]); last[t["who"]] = t["last"]   # a turn with the client's pause before it
B = {0: [], 1: []}   # stretches: [turns]
lo, hi = min(t["sent"] for t in T), max(t["last"] for t in T)
for a, b, on in S:
    if b < lo or a > hi: continue
    B[int(on)].append([t for t in T if a + 3 <= t["sent"] and t["sent"] + t["first"] <= min(b, hi)])
print(f"{phase}: {len(T)} turns in {hi - lo:.0f} s; stretches off {len(B[0])}, on {len(B[1])}; turns with their first word inside one: off {sum(map(len, B[0]))}, on {sum(map(len, B[1]))}")
f = {"19 in 20": lambda v: q(v, .95), "9 in 10": lambda v: q(v, .9), "median": st.median, "mean": st.fmean, "longest": max}
for name, g in f.items():
    v = [[t["first"] for x in B[k] for t in x] for k in (0, 1)]; D = []
    for _ in range(4000):
        w = [[t["first"] for x in rnd.choices(B[k], k=len(B[k])) for t in x] for k in (0, 1)]
        if all(w): D.append(g(w[1]) / g(w[0]) - 1)
    D.sort(); print(f"first word, {name}: {g(v[0]):.2f} -> {g(v[1]):.2f} s, {100 * (g(v[1]) / g(v[0]) - 1):+.0f}% ({100 * D[len(D) // 40]:+.0f} to {100 * D[-len(D) // 40]:+.0f})")
p = [[t["pause"] for x in B[k] for t in x if t.get("pause") is not None] for k in (0, 1)]; print("longest pause inside a reply, s: median, 19 in 20, longest: " + " | ".join(f"{n} {st.median(v):.2f}, {q(v, .95):.2f}, {max(v):.2f}" for n, v in zip(("off", "on"), p)))
new = [[t["new"] for x in B[k] for t in x] for k in (0, 1)]; print("new tokens a turn: off %.0f, on %.0f; written: off %.0f, on %.0f" % (st.fmean(new[0]), st.fmean(new[1]), *(st.fmean([t["n"] for x in B[k] for t in x]) for k in (0, 1))))
W = {k: [[t for t in T if a + 3 <= t["sent"] and t["last"] <= min(b, hi)] for a, b, on in S if int(on) == k and not (b < lo or a > hi)] for k in (0, 1)}   # turns that lie wholly inside a stretch
rate = lambda v: sum(t["n"] for x in v for t in x) / max(1e-9, sum(t["all"] for x in v for t in x)); wait = lambda v: st.fmean(max(0.0, t["first"] - (t.get("prompt_ms") or 0) / 1e3) for x in v for t in x)
D = sorted(rate(rnd.choices(W[1], k=len(W[1]))) / rate(rnd.choices(W[0], k=len(W[0]))) - 1 for _ in range(4000))
print(f"tokens/s a stream with reads, waits and pauses in it (stream_bill.py's figure): {rate(W[0]):.1f} -> {rate(W[1]):.1f}, {100 * (rate(W[1]) / rate(W[0]) - 1):+.0f}% ({100 * D[100]:+.0f} to {100 * D[-101]:+.0f}); waits before its own read {wait(W[0]):.2f} -> {wait(W[1]):.2f} s a turn; turns wholly inside: {sum(map(len, W[0]))} and {sum(map(len, W[1]))}")
