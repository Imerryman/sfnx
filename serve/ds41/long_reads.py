"""long_reads.py LOG.jsonl TURNS.jsonl [LEAST]: where the seconds until the first word of a whole conversation go, read beside others that write and read (from the engine's own lines, taken down once a second)"""
import json, re, sys, time
h = lambda t: time.strftime("%H:%M:%S", time.gmtime(t)); L = [json.loads(l) for l in open(sys.argv[1])]; least = int(sys.argv[3]) if len(sys.argv) > 3 else 50000
P = [(x["t"], int(m[1]), int(m[2]), int(m[3]), float(m[4]) / 1e3, float(m[5]) / 1e3 if m[5] else 0) for x in L if (m := re.match(r"ds41 bulk: (\d+) rows at (\d+) in (\d+) chunks?, ([\d.]+) ms(?:.*?(\d+) ms of it beside the last one)?", x["l"]))]
W = [(x["t"], int(m[1])) for x in L if (m := re.search(r"batch acceptance: .* tokens (\d+)", x["l"]))]
T = sorted((t for t in map(json.loads, open(sys.argv[2])) if t.get("new", 0) >= least), key=lambda t: t["at"]); own = {}
def chain(t):   # its pieces: each begins where the last one ended
    at, out, i = t["cached"], [], 0
    for p in P:
        if p[0] >= t["at"] - 1 and p[0] <= t["at"] + t["first"] + 2.5 and p[2] == at and p[1] <= t["prompt"] - at: out.append(p); at += p[1]
    return out, at
C = {id(t): chain(t) for t in T}; long_ = {p for t in T for p in C[id(t)][0]}
print("| Begun | Agent | Phase | New tokens | First word, s | Its own pieces, s (tokens a second) | Pieces | Another whole conversation's pieces, s | Others' short reads, s (how many) | The rest: windows, nobody reads, s | Others wrote meanwhile, tok/s |\n|---|---|---|---|---|---|---|---|---|---|---|")
for t in T:
    mine, at = C[id(t)]; a, b = t["at"], t["at"] + t["first"]; ms = sum(p[4] for p in mine); rows = sum(p[1] for p in mine)
    other = [p for p in P if a <= p[0] - p[4] / 2 <= b and p not in mine]; big = [p for p in other if p in long_]; small = [p for p in other if p not in long_]; s = lambda q: sum(p[4] - p[5] for p in q)
    print(f"| {h(a)} | {t['who']} | {t['phase']} | {t['new']:,} | {t['first']:.1f} | {ms:.1f} ({rows / ms:,.0f}) | {len(mine)} | {s(big):.1f} | {s(small):.1f} ({len(small)}) | {t['first'] - ms - s(big) - s(small):.1f} | {sum(n for x, n in W if a <= x <= b) / (b - a):.0f} |" + ("" if at >= t["prompt"] - 70 else f" (found up to {at:,} of {t['prompt']:,})"))
