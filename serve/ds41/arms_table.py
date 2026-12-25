#!/usr/bin/env python3
"""arms_table.py LOG [NAME=ARM ...]: the lab's run "arms=" (tools/arms_run.hpp) as tables: the time that the same words take under each arm's settings against the first arm's, by kind of round and for all rounds of as many streams together.

A stream's time is that to the window with its last word, for as many words as the round has; a pass's is the mean of its streams, a round's the mean of the arm's passes. An arm's time is the sum over the rounds. The range: 95 of 100 draws
of as many rounds. Behind it how far the arm's own passes lie apart (those on the way there against those on the way back). Not over: words, rows and drafts belong to the windows that begin before a stream has all its words, the rows to all windows."""
import collections, random, re, sys
P = re.compile(r"arms pass (\d+) (\S+) (\d+) (\d+) (\d+) (\S+) ms=(\S+) got=(\S+) windows=(\d+) rows=(\d+) look=(\S+) block=(\S+)(?: extra=(\d+),(\d+))?(?: by=(\S+) watched=(\S+))? wait=(\S+) draft=([\d.]+)(?: gap=([\d.]+))?")
def read(lines):   # -> {(kind, lanes): {round: {arm: [pass, pass]}}}, the arms in their order
    out, arms, order = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list))), {}, collections.defaultdict(list)
    for l in lines:
        if not (m := P.match(l)): continue
        r, kind, lanes, words, k, arm = int(m[1]), m[2], int(m[3]), int(m[4]), int(m[5]), m[6]; ms, got = [float(x) for x in m[7].split(",")], [int(x) for x in m[8].split(",")]
        look, block = [int(x) for x in m[11].split(",")], [int(x) for x in m[12].split(",")]
        out[kind, lanes][r][arm].append(dict(t=sum(a / g * words for a, g in zip(ms, got)) / lanes, w=words, got=sum(got), windows=int(m[9]), rows=int(m[10]), look=look, block=block, extra=(int(m[13] or 0), int(m[14] or 0)), by=[tuple(map(int, x.split("/"))) for x in (m[15] or "").split(",") if x],
                                                  watched=[tuple(map(float, x.split("/"))) for x in (m[16] or "").split(",") if x], last=max(ms), wait=float(m[17]), draft=float(m[18]), gap=float(m[19] or 0), lanes=lanes)); order[r].append((k, arm))
    first = sorted(order[min(order)]) if order else []
    for _, a in first: arms.setdefault(a, len(arms))
    return out, list(arms)
def table(rounds, arms, names, title):
    base = arms[0]; T = lambda rs, a: sum(sum(p["t"] for p in rounds[r][a]) / len(rounds[r][a]) for r in rs); rs = sorted(rounds); rnd = random.Random(1)
    n = sum(rounds[r][base][0]["w"] for r in rs); lanes = rounds[rs[0]][base][0]["lanes"]
    print(f"\n{title}: {len(rs)} rounds, {n * lanes} words a pass\n\n| | ms a word and stream | time against {names.get(base, base)} | 95 in 100 | to the last stream's end | its passes apart | words a window and stream | rows a window | lookups a 1,000 words, stood of offered | first word wrong, a 1,000 words | drafter's a 1,000 words, stood of offered | rows more than planned, of 100 windows, stood of them | drafting ms a window | longest pause, ms |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    res, more = {}, []
    for a in arms:
        ps = [p for r in rs for p in rounds[r][a]]; there = sum(p["t"] for r in rs for p in rounds[r][a][::2]); back = sum(p["t"] for r in rs for p in rounds[r][a][1::2]); g = sum(p["got"] for p in ps); s = lambda k, i: sum(p[k][i] for p in ps)
        lo = sorted(T(d, a) / T(d, base) - 1 for d in ([rnd.choice(rs) for _ in rs] for _ in range(2000))); c = T(rs, a) / T(rs, base) - 1; res[a] = (c, there / back - 1)
        # (a stream's windows: those with drafts are counted; the others hold one word each)
        with_ = s("look", 0) + s("block", 0); alone = g - with_ - s("look", 2) - s("block", 2)
        print(f"| {names.get(a, a)} | {T(rs, a) / n:.3f} | " + ("" if a == base else f"{100 * c:+.2f}%") + " | " + ("" if a == base else f"{100 * lo[50]:+.2f} to {100 * lo[-51]:+.2f}") + " | " + ("" if a == base else f"{100 * (sum(p['last'] for r in rs for p in rounds[r][a]) / sum(p['last'] for r in rs for p in rounds[r][base]) - 1):+.2f}%") + f" | {100 * (there / back - 1):+.2f}% | {g / (with_ + alone):.3f} | {sum(p['rows'] for p in ps) / sum(p['windows'] for p in ps):.2f} | "
              f"{1e3 * s('look', 0) / g:.1f}, {s('look', 2) / max(1, s('look', 0)):.2f} of {s('look', 1) / max(1, s('look', 0)):.2f} | {1e3 * s('look', 3) / g:.2f} | {1e3 * s('block', 0) / g:.1f}, {s('block', 2) / max(1, s('block', 0)):.2f} of {s('block', 1) / max(1, s('block', 0)):.2f} | {100 * s('extra', 0) / sum(p['windows'] for p in ps):.1f}, {100 * s('extra', 1) / max(1, s('extra', 0)):.0f}% | {sum(p['draft'] for p in ps) / sum(p['windows'] for p in ps):.2f} | {max(p['gap'] for p in ps):.0f} |")
        if any(p["by"] for p in ps) and s("extra", 0):
            K = ("left out by the plan", "under the cut, by the chance it begins with", "by both", "mostly by what the stream has seen"); by = [[sum(p["by"][2 * k + l][i] for p in ps) for i in (0, 1)] for k in range(4) for l in (0, 1)]; n = s("extra", 0)
            more.append(f"{names.get(a, a)}, rows more than planned, share and stood, in a stretch's first 96 words and later: " + "; ".join(f"{K[k]} " + ", ".join(f"{100 * by[2 * k + l][0] / n:.0f}% ({100 * by[2 * k + l][1] / max(1, by[2 * k + l][0]):.0f}%)" for l in (0, 1)) for k in range(4))
                        + ". Watched under the cut: " + ", ".join(f"{w} {sum(p['watched'][i][0] for p in ps):.0f}, {100 * sum(p['watched'][i][1] for p in ps) / max(1, sum(p['watched'][i][0] for p in ps)):.0f}% would have come" for i, w in enumerate(("first words", "later ones"))) + ".")
    if more: print("\n" + "\n".join(more))
    return res
def main(a):
    names = {v: k for k, v in (x.split("=", 1) for x in a[1:])}; lines = open(a[0], errors="replace").readlines(); all_, arms = read(lines)
    if not all_: sys.exit("no arms pass in " + a[0])
    whole = [l for l in lines if re.match(r"arms: \d+ rounds of \d+ passes, all of their text", l)]; n = max(len(v) for k in all_.values() for r in k.values() for v in r.values()); short = [r for k in all_ for r in all_[k] if any(len(all_[k][r][x]) != n for x in arms)]
    if not whole or short: print(f"NOT WHOLE: {len(whole)} runs came to their end; rounds without all passes: {short}")
    for k in sorted(all_, key=lambda k: (k[1], k[0])): table({r: v for r, v in all_[k].items() if r not in short}, arms, names, f"{k[0]}, {k[1]} streams")
    for lanes in sorted({k[1] for k in all_}):
        ks = [k for k in all_ if k[1] == lanes]
        if len(ks) > 1: table({r: v for k in ks for r, v in all_[k].items() if r not in short}, arms, names, f"All together, {lanes} streams")
    sys.exit(0 if whole and not short else 1)
if __name__ == "__main__": main(sys.argv[1:])
