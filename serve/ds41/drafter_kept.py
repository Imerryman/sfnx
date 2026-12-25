#!/usr/bin/env python3
"""drafter_kept.py WORDS LOG [CUT]: how many drafted words the text kept, for every way of ds41_dspark_test --replay --words, against the parent's way, lane by lane. No card.

WORDS: a line a way and lane: way, draft, lane in it, lanes, position, anchor, then five words with their chances. LOG: the engine's log of the recording (FNX_BLOCK_LOG=1, one word a window, replies given): "batch block: lane L at P
of N anchor A: ..." at every place (P is the draft's own position and one), so the anchors of the next places are the words that the text really had. A draft keeps its words up to the first that the text has not; with the cut, up to the first whose chance is under CUT (0.7), too.
Printed for each way: words kept a lane, the difference to the parent's in percent with its standard error, and in how many lanes more or fewer were kept. Exit 1: a way has not the parent's lanes, or under 90% of them have a text."""
import math
import re
import sys
from collections import defaultdict


def texts(log):
    """{(position, anchor, the five words then): [the next five words]}"""
    out, runs = {}, defaultdict(list)

    def close(run):
        for i, (pos, _, words) in enumerate(run):
            if i + 5 < len(run):
                out.setdefault((pos, run[i][1], words), [run[i + k][1] for k in range(1, 6)])

    for line in log:
        if m := re.match(r"batch block: lane (\d+) at (\d+) of \d+ anchor (\d+): (.*)", line):
            lane, pos, anchor = int(m[1]), int(m[2]) - 1, int(m[3])
            if runs[lane] and runs[lane][-1][0] + 1 != pos:
                close(runs[lane])
                runs[lane] = []
            runs[lane].append((pos, anchor, tuple(int(x) for x in m[4].split()[:10:2])))
    for run in runs.values():
        close(run)
    return out


def kept(words, chances, text, cut):
    n = 0
    for w, c, t in zip(words, chances, text):
        if w != t or c < cut:
            break
        n += 1
    return n


def main(words_file, log_file, cut="0.7"):
    ways = defaultdict(dict)
    with open(words_file) as f:
        for line in f:
            x = line.split()
            ways[x[0]][int(x[1]), int(x[2])] = (int(x[4]), int(x[5]), [int(w) for w in x[6::2]], [float(c) for c in x[7::2]])
    with open(log_file, errors="replace") as f:
        said = texts(f)
    parent = ways.pop("parent")
    text = {k: said[p, a, tuple(w)] for k, (p, a, w, _) in parent.items() if (p, a, tuple(w)) in said}
    print(f"  {len(parent)} lanes, the text behind {len(text)} of them known")
    lost = len(text) < 0.9 * len(parent)
    print(f"  {'way':24s} {'all five words':>40s}   {'with the cut at ' + cut:>40s}")
    for way, lanes in ways.items():
        if lanes.keys() != parent.keys():
            print(f"  {way}: not the parent's lanes")
            lost = True
            continue
        said_of = []
        for least in (0.0, float(cut)):
            pairs = [(kept(lanes[k][2], lanes[k][3], t, least), kept(parent[k][2], parent[k][3], t, least)) for k, t in text.items()]
            n, was = max(len(pairs), 1), sum(b for _, b in pairs) or 1
            d = [a - b for a, b in pairs]
            mean = sum(d) / n
            error = math.sqrt(sum((x - mean) ** 2 for x in d) / max(n - 1, 1) / n)
            said_of.append(f"{sum(a for a, _ in pairs) / n:.3f} a lane ({was / n:.3f}) {100 * sum(d) / was:+.2f}% (+- {100 * error * n / was:.2f}); +{sum(x > 0 for x in d)} -{sum(x < 0 for x in d)}")
        print(f"  {way:24s} {said_of[0]:>40s}   {said_of[1]:>40s}")
    return int(lost)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
