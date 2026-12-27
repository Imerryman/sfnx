#!/usr/bin/env python3
"""agent_bench.py with eight and ten agents too: python3 more_agents.py, arguments and files as agent_bench.py's; its phases and, beyond them, open-g, open-h, open-i, open-j, eight and ten.

g, h and i are a, b and c from two thirds of their exchanges on (d, e and f begin at one third), j is a from the middle on: ten conversations of about the same length, none of which begins as another does behind the first message. The order that a load takes: open-a to open-f, six, open-g, open-h, eight, open-i, open-j, ten.

The bench's own client stays as it is, because the runs with fixed replies are sealed with its checksum. This one takes its text, changes it in four places and runs it; if one of them isn't there exactly once any more, it says so and does nothing."""
import sys
from pathlib import Path

WHERE = Path(__file__).resolve().parent / "agent_bench.py"


def placed(d, share):   # agent_bench.py's moved_on, from another share of the exchanges on
    head, rest = d["messages"][:2], d["messages"][2:]; pairs = [rest[i:i + 2] for i in range(0, len(rest), 2)]; k = int(share * len(pairs)); return dict(d, messages=head + [m for p in pairs[k:] + pairs[:k] for m in p])


def changed(text):
    for a, b in ((' four=4, five=5, six=6)'.lstrip(), "four=4, five=5, six=6, eight=8, ten=10)"),
                 ('"open-c", "open-d", "open-e", "open-f", *MANY,', '"open-c", "open-d", "open-e", "open-f", *(f"open-{w}" for w in "ghij"), *MANY,'),
                 ('for w in "abcdef"[:MANY[p]]}', 'for w in "abcdefghij"[:MANY[p]]}'),
                 ("    alone = {}   # session:", '''    if any(p in ("eight", "ten") or p in ("open-g", "open-h", "open-i", "open-j") for p in phases):
        s.update({n: Session(c, n, placed(json.loads((folder / f"{of}.json").read_text()), share), repo, i + 7) for i, (n, of, share) in enumerate((("g", "a", 2 / 3), ("h", "b", 2 / 3), ("i", "c", 2 / 3), ("j", "a", 1 / 2)))})
    alone = {}   # session:''')):
        if text.count(a) != 1: sys.exit(f"more_agents.py: agent_bench.py has changed: {a.strip()[:60]!r} is there {text.count(a)} times")
        text = text.replace(a, b)
    return text


if __name__ == "__main__":
    space = dict(__name__="more_agents_client", __file__=str(WHERE), placed=placed); exec(compile(changed(WHERE.read_text()), str(WHERE), "exec"), space); space["main"]()
