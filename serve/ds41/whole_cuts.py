"""Where whole_context.sh reads a conversation.

    python3 whole_cuts.py IDS.bin FROM GROUP OUT      (in a tree's root: serve/ds41/reply_cuts.py reads the tokens)

The first read goes at once to where the first reply behind FROM tokens begins, as after a restart. Then, for every GROUP replies, one read over all but the last of them, and one turn as an agent sends it.
OUT.cuts is what the lab's `turns=` takes. OUT.own has a line a read behind the first: how many of the tokens that follow it are the reply's own. What comes after them the model did not write."""
import sys
from pathlib import Path

sys.path.insert(0, "serve/ds41")
import reply_cuts as R


def cuts(ids, start, group):
    begins = [i for i, x in enumerate(ids) if x == R.REPLY]
    ends = [next((j for j in range(i, len(ids)) if ids[j] == R.END), len(ids)) for i in begins]
    whole = [(b, e) for b, e in zip(begins, ends) if e < len(ids) and e > b + 1]   # (a reply that is cut off, or empty, is no place to judge by)
    r = next((k for k, (b, _) in enumerate(whole) if b >= start), None)
    if r is None or group < 2 or r + group >= len(whole):
        raise SystemExit(f"whole_cuts: {len(whole)} replies in {len(ids)} tokens, none to judge by behind {start}")
    out = [(0, whole[r][0] + 1, 0)]
    while r + group < len(whole):
        for to in (r + group - 1, r + group):
            out.append((whole[r][1], whole[to][0] + 1, whole[to][1] - whole[to][0] - 1))
            r = to
    return out


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    got = cuts(R.tokens(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
    Path(sys.argv[4] + ".cuts").write_text("".join(f"{a} {b}\n" for a, b, _ in got))
    Path(sys.argv[4] + ".own").write_text("".join(f"{n}\n" for *_, n in got[1:]))
    print(f"{sys.argv[1]}: {got[0][1]} tokens at once, then {len(got) - 1} reads as far as {got[-1][1]}")
