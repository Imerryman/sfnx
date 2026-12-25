#!/usr/bin/env python3
"""What makes a tool's result dear behind a long conversation? The costs of long_hunt.sh's reads in FOLDER (hunt-*.lgr, 680 real words each), beside those known before, and what they mean.

The rules, written on 25 December 2026 at 13:20 UTC, before there was a figure; "dearer" is by more than 0.5 nats a word:
  Real work: in at least two of the three real tool results the whole session makes the words dearer than the message alone: long real sessions suffer. In none, and by less than 0.25 on the mean: it is these made-up texts.
  The agent's form: system prompt, tools and the last message alone, without the length, are dearer than the message alone on both texts.
  The turns: the same words without the markers of the turns are not dearer than the message alone on both texts, though the whole is.
  The bulk read: the whole read in windows is more than 0.5 cheaper than in bulk.
Exit code 0: all reads are there, whatever they say; 1: some are missing."""
import sys
from pathlib import Path
from long_place import cost

KNOWN = {("agent-a", "message"): 1.122, ("agent-a", "whole"): 3.358, ("agent-e", "message"): 1.137, ("agent-e", "whole"): 2.460}   # runs 1225-130330-longplace, 1225-120118-longreads


def main(folder):
    got = {n: cost(folder / f"hunt-{n}.lgr") for n in [f"real{k}-{w}" for k in range(3) for w in ("msg", "whole")] + [f"agent-{t}-{w}" for t in "ae" for w in ("sys-msg", "nosys", "plain")] + ["agent-a-t16-windows", "agent-a-whole-windows"]}
    show = lambda n: f"{got[n][0]:6.3f} ({got[n][1]:3.0f}%)" if got[n] else "   missing   "
    print("Real tool results out of a real session: the message alone, the whole session, nats a word (first choice right)")
    dear = []
    for k in range(3):
        a, b = got[f"real{k}-msg"], got[f"real{k}-whole"]
        if a and b: dear.append(b[0] - a[0])
        print(f"  {k}: {show(f'real{k}-msg')} {show(f'real{k}-whole')}" + (f"   {b[0] - a[0]:+.3f}" if a and b else ""))
    print(f"The made-up conversations: {'message alone':>14s}{'system + message':>18s}{'without system':>17s}{'without markers':>17s}{'the whole':>11s}")
    for t in ("agent-a", "agent-e"): print(f"  {t:25s}{KNOWN[t, 'message']:14.3f}   {show(t + '-sys-msg')}    {show(t + '-nosys')}    {show(t + '-plain')}{KNOWN[t, 'whole']:11.3f}")
    print(f"agent-a in windows: the last 16,000 {show('agent-a-t16-windows')} (in bulk 1.470), the whole {show('agent-a-whole-windows')} (in bulk 3.358)")
    print("The rules:")
    if len(dear) == 3: print("  real work: " + ("LONG REAL SESSIONS SUFFER, TOO" if sum(x > .5 for x in dear) >= 2 else "not touched: it is these made-up texts" if not any(x > .5 for x in dear) and sum(dear) / 3 < .25 else "neither rule is met") + f" ({', '.join(f'{x:+.2f}' for x in dear)})")
    over = lambda w: [got[f"{t}-{w}"][0] - KNOWN[t, "message"] > .5 for t in ("agent-a", "agent-e") if got[f"{t}-{w}"]]
    if len(over("sys-msg")) == 2: print("  the agent's form without the length: " + ("ENOUGH BY ITSELF" if all(over("sys-msg")) else "not enough" if not any(over("sys-msg")) else "on one text of two"))
    if len(over("nosys")) == 2: print("  the length without the system prompt: " + ("enough by itself" if all(over("nosys")) else "not enough" if not any(over("nosys")) else "on one text of two"))
    if len(over("plain")) == 2: print("  the same words without the markers: " + ("as dear" if all(over("plain")) else "NOT DEAR: IT IS THE TURNS" if not any(over("plain")) else "dear on one text of two"))
    w = got["agent-a-whole-windows"]
    if w: print("  the bulk read: " + ("IT HAS A PART IN IT" if KNOWN["agent-a", "whole"] - w[0] > .5 else "no part in it"))
    return 0 if all(got.values()) else 1


if __name__ == "__main__": sys.exit(main(Path(sys.argv[1])))
