"""What a change of how DeepSeek's prompts are read has to pass, from the table of a `turns=` run (read_gate.sh; FNX_TURNS_TABLE).

    python3 serve/ds41/read_gate.py TABLE [TABLE...]

Arm 0 has every cold expert on the cards (FNX_DS41_BULK_COPY=2): no row is rounded to 8 bits for the CPU, the yardstick. Arm 1 is the engine as it is set, arm 2 ("moved")
the same with some experts elsewhere: two answers of which neither is better. Every other arm is a change. Behind each read come tokens of the conversation itself. It passes when
  - they cost no more than arm 1's: at most two standard errors, by read, and 0.005 nat more;
  - it is no farther from the yardstick than 1.25 times arm 1, KL on the mean;
  - it is over 0.1 from arm 1 no more often than arm 2 is, and 3 positions in 1,000;
  - where it is over 0.3 from arm 1, arm 2 is over 0.1 from it too: a place that tips by itself.
An arm with arm 1's bits (KL 0 everywhere) has passed. Its exit code is 0 when every change has."""
import math
import sys
from collections import defaultdict
from pathlib import Path

COST, FARTHER, OFTEN, TIPS = 0.005, 1.25, 3e-3, (0.3, 0.1)


def table(paths):
    """The arms' names, and {(file and its read, position): {arm: (cost, KL from the first arm's, from the second's, rows read, first choice, its lead)}}."""
    names, at, part = {}, defaultdict(dict), 0
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if line.startswith("# arm "):
                _, _, i, name = line.split(maxsplit=3)
                if names.setdefault(int(i), name) != name:
                    raise SystemExit(f"read_gate: arm {i} is '{name}' here and '{names[int(i)]}' before")
            elif line.startswith("#"):
                part += 1
            elif line.strip():
                turn, rows, _, j, arm, rep, cost, first, second, top, lead = line.split()
                if rep == "0":
                    at[(part, int(turn)), int(j)][int(arm)] = (float(cost), float(first), float(second), int(rows), int(top), float(lead))
    return names, {k: v for k, v in at.items() if len(v) == len(names)}


def verdict(at, arm):
    """What an arm did, and what of it is too much (nothing: it passes)."""
    n = len(at)
    over = lambda a, limit: sum(v[a][2] > limit for v in at.values()) / n
    if not any(v[arm][2] for v in at.values()):
        return dict(same=True), []
    reads = defaultdict(list)
    for (read, _), v in at.items():
        reads[read].append(v[arm][0] - v[1][0])
    mean = [sum(x) / len(x) for x in reads.values()]
    cost = sum(mean) / len(mean)
    error = math.sqrt(sum((x - cost) ** 2 for x in mean) / max(1, len(mean) - 1) / len(mean))
    far = {a: sum(v[a][1] for v in at.values()) / n for a in (1, arm)}
    alone = [(k, v) for k, v in sorted(at.items()) if v[arm][2] > TIPS[0] and v[2][2] <= TIPS[1]]
    wrong = []
    if cost > min(2 * error, COST) + 1e-5:   # (the table's own rounding)
        wrong.append(f"the conversation's own tokens cost {cost:+.4f} nat more, {cost / error if error else math.inf:.1f} standard errors")
    if far[arm] > FARTHER * far[1]:
        wrong.append(f"{far[arm] / far[1] if far[1] else math.inf:.2f} times as far from the yardstick")
    if over(arm, .1) > over(2, .1) + OFTEN:
        wrong.append(f"over 0.1 at {1e3 * over(arm, .1):.1f} positions in 1,000, arm 2 at {1e3 * over(2, .1):.1f}")
    for ((part, turn), j), v in alone:
        wrong.append(f"KL {v[arm][2]:.2f} at read {turn} of file {part}, token {j}, {v[arm][3]} rows: arm 2 has {v[2][2]:.3f} there, from the yardstick arm 1 {v[1][1]:.3f} and this {v[arm][1]:.3f}")
    return dict(same=False, cost=cost, error=error, far=far[arm], times=far[arm] / far[1] if far[1] else math.inf, over=over(arm, .1), worst=max(v[arm][2] for v in at.values()),
                other=sum(v[arm][4] != v[1][4] for v in at.values()) / n), wrong


def report(paths, say=print):
    names, every = table(paths)
    if len(names) < 4 or not every:
        raise SystemExit("read_gate: the yardstick, the engine as it is, the same with experts moved, and a change: four arms, and tokens behind their reads")
    if not names[2].startswith("moved"):
        raise SystemExit(f"read_gate: arm 2 is to be the engine with some experts elsewhere (moved), not '{names[2]}'")
    good = True
    for title, part in (("reads of up to 512 rows", {k: v for k, v in every.items() if v[1][3] <= 512}), ("longer reads", {k: v for k, v in every.items() if v[1][3] > 512})):
        if not part:
            continue
        say(f"{title}: {len({k for k, _ in part})}, {len(part)} tokens behind them; arm 1 ({names[1]}) from the yardstick {sum(v[1][1] for v in part.values()) / len(part):.1e}, "
            f"arm 2 from arm 1 {sum(v[2][2] for v in part.values()) / len(part):.1e}, at most {max(v[2][2] for v in part.values()):.2f}")
        for arm in sorted(names)[2:]:
            d, wrong = verdict(part, arm)
            if d["same"]:
                say(f"  {names[arm]}: arm 1's bits: PASSES")
                continue
            say(f"  {names[arm]}: cost {d['cost']:+.4f} +- {d['error']:.4f} nat, {d['times']:.2f} times as far from the yardstick, over 0.1 at {1e3 * d['over']:.1f} in 1,000, at most {d['worst']:.2f}, "
                f"another first choice at {1e3 * d['other']:.1f} in 1,000" + ("" if arm == 2 else ": PASSES" if not wrong else ": FAILS"))
            if arm > 2:
                good = good and not wrong
                for w in wrong:
                    say(f"    {w}")
    return good


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    sys.exit(0 if report(sys.argv[1:]) else 1)
