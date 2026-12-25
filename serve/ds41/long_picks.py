#!/usr/bin/env python3
"""Is it the indexer's choice? long_picks.sh's reads in FOLDER (picks-NAME-indexer.lgr, picks-NAME-recent.lgr, 680 real words each): what they cost when a query sees the 512 compressed rows that the indexer picks, and when it sees the
last 512 instead (FNX_DS41_PICKS_RECENT, in the windows that score; the text before them is read as ever). And from the .picks files where the indexer picks: how many of a query's 512 rows lie in the last 512, in the last message, before it,
for layer 14 (a row for two words) and layer 36 (a row a word), and how many of those that it picks behind the message alone it still picks behind the whole.

The rule, written on 25 December 2026 at 13:26 UTC, before there was a figure: the last 512 rows make the whole more than 0.5 nats a word cheaper on both conversations: it is the choice. On neither: it is not. The message alone tells what
the choice is worth where it works. Exit code 0: all reads are there; 1: some are missing.

own0 .. own3: what an agent writes itself, the arguments of real tool calls deep in a real session, behind the last 6,000 words before them and behind all of it. The rule, 13:44 UTC, before there was a figure: dearer by more than 0.5 nats a word
behind the whole in at least three of the four: an agent's own writing suffers, too. In none, and by less than 0.25 on the mean: it does not, and what gets dear is only what a tool has said."""
import struct, sys
from pathlib import Path
from long_place import cost

RUNS = {"agent-a-msg": "agent-a, the message alone", "agent-a": "agent-a, the whole", "agent-a-t32": "agent-a, the last 32,000", "agent-e": "agent-e, the whole", "sources75": "plain sources, 74,320 words"}
OWN = [f"own{k}" for k in range(4)]
MESSAGE = {"agent-a": 68120, "agent-e": 73410}   # the last message's first word in the whole


def picks(path):   # -> [(position, layer 14's rows, layer 36's)]
    if not path.exists(): return []
    b, at, out = path.read_bytes(), 0, []
    while at < len(b):
        T, pos = struct.unpack_from("<2i", b, at)
        v = struct.unpack_from(f"<{2 * T * 512}i", b, at + 8)
        out += [(pos + t, [x for x in v[t * 512:(t + 1) * 512] if x >= 0], [x for x in v[(T + t) * 512:(T + t + 1) * 512] if x >= 0]) for t in range(T)]
        at += 8 + 4 * len(v)
    return out


def main(folder):
    got = {(n, w): cost(folder / f"picks-{n}-{w}.lgr") for n in RUNS for w in ("indexer", "recent")}
    got |= {(f"{n}-t6", "indexer"): cost(folder / f"picks-{n}-t6-indexer.lgr") for n in OWN} | {(f"{n}-whole", w): cost(folder / f"picks-{n}-whole-{w}.lgr") for n in OWN for w in ("indexer", "recent")}
    show = lambda c: f"{c[0]:.3f} ({c[1]:.0f}%)" if c else "-"
    print("Nats a word (first choice right), by which compressed rows a query sees\n" + f"{'':34s}{'the indexer picks':>20s}{'the last 512':>18s}")
    for n, name in RUNS.items(): print(f"{name:34s}{show(got[n, 'indexer']):>20s}{show(got[n, 'recent']):>18s}")
    for n, bulk in (("agent-a-t16", 1.470), ("agent-a", 3.358)): print(f"{n + ' read in windows, not in bulk':54s}{show(cost(folder / f'picks-{n}-windows.lgr'))}  (in bulk {bulk:.3f})")
    less = [got[t, "indexer"][0] - got[t, "recent"][0] for t in ("agent-a", "agent-e") if got[t, "indexer"] and got[t, "recent"]]
    print("The rule: " + ("CANNOT BE JUDGED" if len(less) < 2 else f"the last 512 rows make the whole {less[0]:+.3f} and {less[1]:+.3f} cheaper: " + ("IT IS THE CHOICE" if all(x > .5 for x in less) else "it is not the choice" if not any(x > .5 for x in less) else "on one of two")))
    mean = lambda v: sum(v) / max(len(v), 1)
    print("What an agent writes itself:" + f"{'the last 6,000 words':>28s}{'the whole session':>20s}{'whole, the last 512':>22s}")
    for n in OWN: print(f"  {n:26s}{show(got[n + '-t6', 'indexer']):>28s}{show(got[n + '-whole', 'indexer']):>20s}{show(got[n + '-whole', 'recent']):>22s}")
    more = [got[n + "-whole", "indexer"][0] - got[n + "-t6", "indexer"][0] for n in OWN if got[n + "-whole", "indexer"] and got[n + "-t6", "indexer"]]
    if len(more) == 4: print("The rule: " + ("AN AGENT'S OWN WRITING SUFFERS, TOO" if sum(x > .5 for x in more) >= 3 else "it does not suffer" if not any(x > .5 for x in more) and mean(more) < .25 else "neither rule is met") + f" ({', '.join(f'{x:+.2f}' for x in more)})")
    alone = {p: (set(a), set(b)) for p, a, b in picks(folder / "picks-agent-a-msg-indexer.lgr.picks")}
    print("Where the indexer picks (rows of a query, of 512)")
    for n in RUNS:
        x = picks(folder / f"picks-{n}-indexer.lgr.picks")
        if not x: continue
        for k, ratio, layer in ((1, 2, 14), (2, 1, 36)):
            last = [sum(j >= (q[0] + 1) // ratio - 512 for j in q[k]) for q in x]
            text = f"  {RUNS[n]:32s} layer {layer}: {mean([len(q[k]) for q in x]):5.0f} rows, {mean(last):4.0f} of them in the last 512"
            if n in MESSAGE:
                m = MESSAGE[n] // ratio
                text += f", {mean([sum(j >= m for j in q[k]) for q in x]):4.0f} in the last message, {mean([sum(j < 18584 // ratio for j in q[k]) for q in x]):4.0f} in the system prompt"
                if n == "agent-a" and alone:
                    off = MESSAGE[n] - 1   # the message alone has BOS in front
                    same = [len({(j * ratio + off) // ratio for j in alone[q[0] - off][k - 1]} & set(q[k])) for q in x if q[0] - off in alone]
                    text += f"; of those picked behind the message alone {mean(same):4.0f} are still picked"
            print(text)
    return 0 if all(got.values()) else 1


if __name__ == "__main__": sys.exit(main(Path(sys.argv[1])))
