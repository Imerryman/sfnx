"""How many of its drafts the split DSpark keeps beside one card's, on the same text: from the file of FNX_DS41_DRAFT_SHADOW and the lab's log of the same runs (FNX_BDECODE_IDS=1).

    python3 serve/ds41/kept_drafts.py SHADOW LAB.log [CONFIDENCE [ROOM]]

A request's drafts are offered as the engine offers them: from the first on, while each has at least CONFIDENCE (0.7) by itself, ROOM (5) at most. Kept are those that are the text's next
tokens, up to the first that is not. Exit code 0: the split draft's share of kept ones is at most two points below one card's, over ten prompts or more."""
import re
import sys
from pathlib import Path


def runs(shadow, log):
    """[(the requests of a lane in one run: (position, token, one card's draft, the split one's)), the lane's text]"""
    asked, texts = [], []
    for line in Path(shadow).read_text().splitlines():
        if line.startswith("#"):
            asked.append({})
            continue
        x = line.split()
        lane, pos, token, rest = int(x[0]), int(x[1]), int(x[2]), x[3:]
        draft = [(int(rest[i]), float(rest[i + 1])) for i in range(0, len(rest), 2)]
        asked[-1].setdefault(lane, []).append((pos, token, draft[:len(draft) // 2], draft[len(draft) // 2:]))
    for line in Path(log).read_text().splitlines():
        if m := re.match(r"lanes_decode ids lane=(\d+):(.*)", line):
            if m[1] == "0":
                texts.append({})
            texts[-1][int(m[1])] = [int(t) for t in m[2].split()]
    asked = [a for a in asked if a]
    if len(asked) != len(texts) or any(set(a) != set(t) for a, t in zip(asked, texts)):
        raise SystemExit(f"kept_drafts: {len(asked)} runs with drafts, {len(texts)} with texts")
    return [(a[lane], t[lane]) for a, t in zip(asked, texts) for lane in sorted(a)]


def kept(draft, after, confidence, room):
    offered = 0
    while offered < min(room, len(draft)) and draft[offered][1] >= confidence:
        offered += 1
    right = 0
    while right < min(offered, len(after)) and draft[right][0] == after[right]:
        right += 1
    return min(offered, len(after)), right


def main(shadow, log, confidence=0.7, room=5):
    rows, alike, requests = [], 0, 0
    for asked, text in runs(shadow, log):
        start, n = asked[0][0], [0, 0, 0, 0]
        for pos, token, one, split in asked:
            at = pos - start
            if at >= len(text):
                continue
            if text[at] != token:
                raise SystemExit(f"kept_drafts: the text has {text[at]} at {at}, the draft was asked for {token}")
            requests += 1
            alike += [t for t, _ in one] == [t for t, _ in split]
            for k, d in enumerate((one, split)):
                offered, right = kept(d, text[at + 1:], confidence, room)
                n[2 * k] += offered
                n[2 * k + 1] += right
        rows.append(n)
    total = [sum(c) for c in zip(*rows)]
    share = lambda n: (100 * n[1] / max(1, n[0]), 100 * n[3] / max(1, n[2]))
    one, split = share(total)
    less = [share([t - x for t, x in zip(total, r)]) for r in rows]   # a prompt left out at a time
    diffs = [b - a for a, b in less]
    mean = sum(diffs) / len(diffs)
    error = ((len(rows) - 1) / len(rows) * sum((d - mean) ** 2 for d in diffs)) ** .5
    for i, r in enumerate(rows):
        print("prompt {:2d}: one card keeps {:4d} of {:4d} drafts, {:5.1f}%, the split draft {:4d} of {:4d}, {:5.1f}%".format(i + 1, r[1], r[0], share(r)[0], r[3], r[2], share(r)[1]))
    print(f"{len(rows)} prompts, {requests} requests, the same five tokens in {100 * alike / max(1, requests):.1f}%: one card keeps {one:.2f}% of {total[0]} drafts, {total[1] / max(1, requests):.3f} a request; "
          f"the split draft {split:.2f}% of {total[2]}, {total[3] / max(1, requests):.3f}: {split - one:+.2f} +- {error:.2f} points")
    good = len(rows) >= 10 and total[0] and split >= one - 2
    print("PASSES" if good else "FAILS", "(at most 2 points fewer, ten prompts or more)")
    return good


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    sys.exit(0 if main(sys.argv[1], sys.argv[2], *(f(x) for f, x in zip((float, int), sys.argv[3:]))) else 1)
