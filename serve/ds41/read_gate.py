"""What the reads of DeepSeek's prompts are worth, and what a change of them has to pass, from the table of a `turns=` run (read_gate.sh; FNX_TURNS_TABLE).

    python3 serve/ds41/read_gate.py TABLE [TABLE...] --arms=ARM,ARM.. [--runs N] [--also TABLE...]

--arms: what the lab was asked for, as `turns=` had it. What a table says of itself does not show what is lacking in all of it.

It judges only reads that end where the model's own reply begins; the tokens behind them are that reply's. Text it did not write (a file in a tool's answer) it may predict badly and
be sure of itself: 4 nats a token at an entropy of 1 behind 124,000 tokens of an agent's conversation, and there any two ways of reading are most of a nat apart, however little
they differ. Such places go behind --also: listed, not judged.

Nothing is judged by what is left of a run that failed: a run writes down first how many tokens are to come behind each of its reads and, when all have come, that it is through
(tools/turns.hpp). The gate is void when a line of an arm is missing or has a value that is no number, a run has other arms than it was asked for or did not get to its end, a
table has no run in it, or there are not N of them.

Arm 0 has every cold expert on the cards (FNX_DS41_BULK_COPY=2): no row is rounded to 8 bits for the CPU, the yardstick. Arm 1 is the engine as it is set, arm 2 ("moved") the same
with some experts elsewhere: two answers of which neither is better. Then controls: FNX_DS41_BULK_SUM32=1, which changes how a sum is rounded and nothing
else: it has to pass like a change, or these places tell nothing and the gate is void. And if they are there: "direct", arm 1 again on the lane as it got there, not from a state put
back (the same bits, or something is lost with it); FNX_DS41_BULK_LEAST=.., the read in decode windows, a second yardstick that has nothing in common with the first.
Every other arm is a change. Behind each read come tokens of the conversation itself. A change passes when
  - they cost no more than arm 1's: at most two standard errors, by read, and 0.005 nat more;
  - it is no farther from the yardstick than 1.25 times arm 1, KL on the mean;
  - it is over 0.1 from arm 1 no more often than arm 2 is, and 3 positions in 1,000;
  - where it is over 0.3 from arm 1, arm 2 is over 0.1 from it too: a place that tips by itself.
An arm with arm 1's bits (KL 0 everywhere) has passed. Exit code: 0 every change passes; 1 one does not; 3 the gate is void, or the reads themselves are in doubt: `direct` has
other bits, or the windows agree with the yardstick and arm 1 does not."""
import argparse
import math
import sys
from collections import Counter, defaultdict, namedtuple
from pathlib import Path

COST, FARTHER, OFTEN, TIPS = 0.005, 1.25, 3e-3, (0.3, 0.1)
Row = namedtuple("Row", "cost entropy top lead rows kl")   # kl[k]: KL(arm k | this one)
mean = lambda x: sum(x) / max(1, len(x))


def read(paths, asked=None):
    """The arms' names, the runs' titles, {((run, its read), position): {arm: Row}}, and what of the runs is not there. asked: the arms every one was to have (None: not checked)"""
    names, titles, at, wanted, through, arms, broken = {}, [], defaultdict(dict), {}, set(), defaultdict(dict), Counter()
    missing = []
    for path in paths:
        runs = len(titles)
        for line in Path(path).read_text().splitlines():
            if line.startswith("# arm "):
                _, _, i, name = line.split(maxsplit=3)
                if names.setdefault(int(i), name) != name:
                    raise SystemExit(f"read_gate: arm {i} is '{name}' here and '{names[int(i)]}' before")
                arms[len(titles)][int(i)] = name
            elif line.startswith("# reads"):
                wanted[len(titles)] = [int(x) for x in line.split()[2:]]
            elif line.strip() == "# end":
                through.add(len(titles))
            elif line.startswith("#"):
                titles.append(line[1:].split(":")[0].strip())
            elif line.strip():
                try:
                    turn, rows, _, j, arm, rep, top = (int(line.split()[i]) for i in (0, 1, 2, 3, 4, 5, 8))
                    cost, entropy, _, lead, *kl = map(float, line.split()[6:])
                    if len(kl) != len(arms[len(titles)]) or not all(map(math.isfinite, (cost, entropy, lead, *kl))):
                        raise ValueError
                except (ValueError, IndexError):   # (nan and inf are neither more nor less than any limit: they would pass)
                    broken[len(titles)] += 1
                    continue
                if not rep:
                    at[(len(titles), turn), j][arm] = Row(cost, entropy, top, lead, rows, kl)
        if len(titles) == runs:
            missing.append(f"{path}: a run, there is none in it")
    for part, title in enumerate(titles, 1):
        if asked is not None and arms[part] != dict(enumerate(asked)):
            missing.append(f"{title}: the arms it was asked for, {' and '.join(sorted(set(asked) - set(arms[part].values()))) or 'in their order'}")
        if broken[part]:
            missing.append(f"{title}: {broken[part]} lines with a value that is no number, or without one")
        behind = wanted.get(part)
        if not behind:
            missing.append(f"{title}: how many reads it was to have")
            continue
        if part not in through:
            missing.append(f"{title}: its end, the lab did not get there")
        lack = [(turn, j) for turn, n in enumerate(behind, 1) for j in range(n) if len(at.get(((part, turn), j), ())) != len(names)]
        if lack:
            missing.append(f"{title}: a line or more at {len(lack)} of {sum(behind)} tokens, the first behind read {lack[0][0]}, token {lack[0][1]}")
    return names, titles, dict(sorted(at.items())), missing


def prices(name):
    """An arm's prices for cold experts reach so far (src/ds41_bulk_plan.hpp, BULK_PRICED): said beside its verdict, what is served may stop earlier."""
    for x in name.split("+"):
        if x.startswith("FNX_DS41_BULK_CPU_US="):
            v = x.split("=")[1].split(":")
            return f" (its prices for chunks of up to {v[3] if len(v) > 3 else 512} rows)"
    return ""


def between(at, a, b):   # two arms' distance, the same both ways, on the mean
    return mean([(v[a].kl[b] + v[b].kl[a]) / 2 for v in at.values()])


def verdict(at, arm):
    """What an arm did, and what of it is too much (nothing: it passes)."""
    if not any(v[arm].kl[1] for v in at.values()):
        return dict(same=True), []
    n = len(at)
    over = lambda a, limit: sum(v[a].kl[1] > limit for v in at.values()) / n
    reads = defaultdict(list)
    for (read, _), v in at.items():
        reads[read].append(v[arm].cost - v[1].cost)
    costs = [mean(x) for x in reads.values()]
    cost = mean(costs)
    error = math.sqrt(sum((x - cost) ** 2 for x in costs) / max(1, len(costs) - 1) / len(costs))
    far = {a: mean([v[a].kl[0] for v in at.values()]) for a in (1, arm)}
    wrong = []
    if cost > min(2 * error, COST) + 1e-5:   # (the table's own rounding)
        wrong.append(f"the conversation's own tokens cost {cost:+.4f} nat more, {cost / error if error else math.inf:.1f} standard errors")
    if far[arm] > FARTHER * far[1]:
        wrong.append(f"{far[arm] / far[1] if far[1] else math.inf:.2f} times as far from the yardstick")
    if over(arm, .1) > over(2, .1) + OFTEN:
        wrong.append(f"over 0.1 at {1e3 * over(arm, .1):.1f} positions in 1,000, arm 2 at {1e3 * over(2, .1):.1f}")
    for ((part, turn), j), v in at.items():
        if v[arm].kl[1] > TIPS[0] and v[2].kl[1] <= TIPS[1]:
            wrong.append(f"KL {v[arm].kl[1]:.2f} at read {turn} of file {part}, token {j}, {v[arm].rows} rows: arm 2 has {v[2].kl[1]:.3f} there, from the yardstick arm 1 {v[1].kl[0]:.3f} and this {v[arm].kl[0]:.3f}")
    return dict(same=False, cost=cost, error=error, times=far[arm] / far[1] if far[1] else math.inf, over=over(arm, .1), worst=max(v[arm].kl[1] for v in at.values())), wrong


def reads(title, at, names, windows, rounding, say):
    """The reads themselves: every arm by what the text cost it and how far it is from the others; where the differences are. True: they are in doubt."""
    n = len(at)
    say(f"{title}: {len({k for k, _ in at})} reads, {n} tokens behind them")
    refs = [(0, "yardstick"), *([(windows, "windows")] if windows is not None else []), (1, "arm 1")]
    say(f"  {'arm':44s} cost, nat   KL to: " + " ".join(f"{t:>10s}" for _, t in refs) + "   over 0.1 from arm 1   another first choice   at a read's first token")
    firsts = {k: v for k, v in at.items() if not k[1]}
    for a in sorted(names):
        say(f"  {names[a][:44]:44s} {mean([v[a].cost for v in at.values()]):8.4f}          " + " ".join(f"{between(at, a, r):10.1e}" for r, _ in refs) +
            f"   {1e3 * mean([v[a].kl[1] > .1 for v in at.values()]):8.1f} in 1,000   {1e3 * mean([v[a].top != v[1].top for v in at.values()]):9.1f} in 1,000   "
            f"{sum(v[a].top != v[1].top for v in firsts.values()):3d} of {len(firsts)}")
    # Does a difference die out behind the read, and is it there where the model is sure?
    some = [(a, t) for a, t in ((0, "yardstick"), (windows, "windows"), (rounding, "rounding"), (2, "moved")) if a is not None]
    for what, cells in (("by place behind the read", [(f"{lo}-{hi - 1}", lambda k, v, lo=lo, hi=hi: lo <= k[1] < hi) for lo, hi in ((0, 1), (1, 4), (4, 8), (8, 16), (16, 1000))]),
                        ("by arm 1's entropy", [(t, lambda k, v, lo=lo, hi=hi: lo <= v[1].entropy < hi) for t, lo, hi in (("under .1", -1, .1), (".1-1", .1, 1), ("1-2.5", 1, 2.5), ("more", 2.5, 99))])):
        parts = [(t, {k: v for k, v in at.items() if f(k, v)}) for t, f in cells]
        for a, name in some:
            say(f"  KL {name:9s} to arm 1, {what}: " + ", ".join(f"{t} ({len(p)}) {between(p, a, 1):.1e}" for t, p in parts if p))
    if windows is None:
        return False
    wy, w1, y1 = between(at, windows, 0), between(at, windows, 1), between(at, 0, 1)
    if wy < .5 * min(w1, y1):
        say("  THE READ IN WINDOWS AGREES WITH THE YARDSTICK AND ARM 1 DOES NOT: a fault in what is served")
        return True
    say("  the read in windows " + ("agrees with arm 1, the yardstick stands alone" if w1 < .5 * min(wy, y1) else "is about as far from the yardstick as from arm 1") + f" ({wy:.1e}, {w1:.1e}; those two {y1:.1e})")
    return False


def report(paths, arms, say=print, also=(), runs=None):
    names, titles, every, missing = read(paths, arms)
    if runs is not None and len(titles) != runs:
        missing.append(f"{len(titles)} runs are there and not {runs}")
    every = {k: v for k, v in every.items() if len(v) == len(names)}
    if missing and not every:
        say("THE GATE IS VOID, there is nothing left to judge. Not in the table: " + "; ".join(missing))
        return 3
    if len(names) < 4 or not every:
        raise SystemExit("read_gate: the yardstick, the engine as it is, the same with experts moved, and one more: four arms, and tokens behind their reads")
    if not names[2].startswith("moved"):
        raise SystemExit(f"read_gate: arm 2 is to be the engine with some experts elsewhere (moved), not '{names[2]}'")
    find = lambda f: next((i for i in sorted(names) if i > 2 and f(names[i])), None)
    windows, rounding, direct = find(lambda x: x.startswith("FNX_DS41_BULK_LEAST=")), find(lambda x: x == "FNX_DS41_BULK_SUM32=1"), find(lambda x: x == "direct")
    if rounding is None:
        raise SystemExit("read_gate: no arm FNX_DS41_BULK_SUM32=1. Without a change that can do no harm nobody knows whether these places can tell one that does")
    if not any(i > 2 and i not in (windows, rounding, direct) for i in names):
        raise SystemExit("read_gate: no change among the arms, nothing to judge")
    doubt, good, void = False, True, []
    if direct is not None:
        other = sorted({k[0] for k, v in every.items() if v[direct].kl[1]})
        say("the lane as it got there against its state put back: " + (f"OTHER BITS at {len(other)} reads (file, read): {other[:12]}" if other else f"the same bits at all {len({k[0] for k in every})} reads"))
        doubt = bool(other)
    for part, title in enumerate(titles, 1):
        if here := {k: v for k, v in every.items() if k[0][0] == part}:
            doubt |= reads(title, here, names, windows, rounding, say)
    for title, part in (("reads of up to 512 rows", {k: v for k, v in every.items() if v[1].rows <= 512}), ("longer reads", {k: v for k, v in every.items() if v[1].rows > 512})):
        if not part:
            continue
        say(f"The gate, {title}: {len({k for k, _ in part})}, {len(part)} tokens")
        for arm in sorted(names)[2:]:
            if arm in (windows, direct):
                continue
            d, wrong = verdict(part, arm)
            if d["same"]:
                say(f"  {names[arm]}{prices(names[arm])}: arm 1's bits: PASSES")
                continue
            control = arm in (2, rounding)
            if arm == rounding and wrong:
                void.append(title)
            say(f"  {names[arm]}{prices(names[arm])}: cost {d['cost']:+.4f} +- {d['error']:.4f} nat, {d['times']:.2f} times as far from the yardstick as arm 1, over 0.1 from it at {1e3 * d['over']:.1f} in 1,000, "
                f"at most {d['worst']:.2f}" + (" (a control: " + ("would pass" if not wrong else "would fail") + ")" if control else ": PASSES" if not wrong else ": FAILS"))
            if not control:
                good &= not wrong
            for w in wrong[:8]:
                say(f"    {w}")
            if len(wrong) > 8:
                say(f"    and {len(wrong) - 8} more")
    if missing:
        say("THE GATE IS VOID, no verdict above counts. Not in the table: " + "; ".join(missing))
    if void:
        say(f"THE GATE IS VOID ({' and '.join(void)}): a sum rounded otherwise fails it too. These places tip by themselves; no verdict above counts")
    if also:
        names, titles, every, lacks = read(also)
        every = {k: v for k, v in every.items() if len(v) == len(names)}
        find = lambda f: next((i for i in sorted(names) if i > 2 and f(names[i])), None)
        windows, rounding = find(lambda x: x.startswith("FNX_DS41_BULK_LEAST=")), find(lambda x: x == "FNX_DS41_BULK_SUM32=1")
        say("For the record, not judged" + (" (not all of it is there)" if lacks else "") + ":")
        for part, title in enumerate(titles, 1):
            if here := {k: v for k, v in every.items() if k[0][0] == part}:
                reads(title, here, names, windows, rounding, say)
    return 3 if doubt or void or missing else 0 if good else 1


if __name__ == "__main__":
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("tables", nargs="+")
    ask.add_argument("--arms", required=True)
    ask.add_argument("--runs", type=int)
    ask.add_argument("--also", nargs="+", default=[])
    given = ask.parse_args()
    sys.exit(report(given.tables, given.arms.split(","), also=given.also, runs=given.runs))
