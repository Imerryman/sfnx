"""May a set of prices for cold experts go into daily service, where experts move as well? From the table of a `turns=` run (FNX_TURNS_TABLE; read_gate_both.sh).

    python3 serve/ds41/both_gate.py TABLE --arms=-,moved,moved+SETTING,... --runs N [--split ROWS] [--log GATE_LOG]

read_gate.py changes one thing at a time: other prices, or experts elsewhere. In service both come together. Here arm 0 is today's setting with every expert where it was, arm 1 (the
control) the same setting after some experts have moved, and every other arm a set of prices with the same experts moved. Each read ends where one of the model's own replies begins,
and the 32 tokens behind it are that reply's.

THE RULE, written down on 24 December 2026, before the run. A set of prices passes when with moved experts it is no further from today's answers than the control is, by the usual
margins, for the reads of up to 512 rows (--split: another border) and for the longer ones, each by themselves:
  1. The replies' own tokens cost no more than with the control: at most two standard errors, by read, and 0.005 nat more.
  2. Its distance from today's answers (KL, on the mean) is at most 1.25 times the control's.
  3. It is over 0.1 from today's answer at no more places than the control, and 3 in 1,000.
  4. Places over 0.3 where the other of the two is not even over 0.1 (they tip by themselves): no more than the control has, and one in 2,000 tokens. (The usual rule allows none. It was
     made for a change held against today's setting; here two arms are held against it that are as likely to tip, on more than twice as many tokens.)
An arm with the control's bits has passed. The gate is void when anything is missing from the table, or when moving experts changed nothing.
What the limits can tell was tried beforehand on the 67 reads of 24 December (run 1224-105455-gate-prices): with 150 reads an equal change is never over 1.25 times by chance, one
1.4 times as far always is.

Not judged, but said: whether both effects add up (all reads together: how many times as far as the control, with the range that 95 in 100 draws of the reads give), other first
choices, and with --log the reads' times. Exit code: 0 every set passes, 1 one does not, 3 void."""
import argparse, math, random, re, sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
sys.path[:0] = [str(Path(__file__).resolve().parent), "serve/ds41"]
from read_gate import mean, prices, read

COST, FARTHER, OFTEN, TIPS, TIP_EVERY = 0.005, 1.25, 3e-3, (0.3, 0.1), 2000


def by_read(at, f):
    out = defaultdict(list)
    for (r, _), v in at.items(): out[r].append(f(v))
    return out


def spread(at, arm, draws=2000):   # how many times as far as the control: 2.5 and 97.5 in 100 of what draws of the reads give
    pairs = [(sum(x for x, _ in p), sum(y for _, y in p)) for p in by_read(at, lambda v: (v[arm].kl[0], v[1].kl[0])).values()]
    rnd, got = random.Random(24), []
    for _ in range(draws):
        some = rnd.choices(pairs, k=len(pairs)); low = sum(y for _, y in some)
        got.append(sum(x for x, _ in some) / low if low else math.inf)
    got.sort()
    return got[int(.025 * draws)], got[int(.975 * draws)]


def verdict(at, arm):
    """What a set of prices did, and what of it is too much (nothing: it passes)."""
    n, wrong = len(at), []
    if not any(v[arm].kl[1] for v in at.values()): return dict(same=True), wrong
    costs = [mean(x) for x in by_read(at, lambda v: v[arm].cost - v[1].cost).values()]
    cost = mean(costs); error = math.sqrt(sum((x - cost) ** 2 for x in costs) / max(1, len(costs) - 1) / len(costs))
    far = {a: mean([v[a].kl[0] for v in at.values()]) for a in (1, arm)}
    over = {a: sum(v[a].kl[0] > .1 for v in at.values()) for a in (1, arm)}
    tips = {a: sum(v[a].kl[0] > TIPS[0] and v[b].kl[0] <= TIPS[1] for v in at.values()) for a, b in ((1, arm), (arm, 1))}
    if cost > min(2 * error, COST) + 1e-5: wrong.append(f"1. the replies' own tokens cost {cost:+.4f} nat more than with the control, {cost / error if error else math.inf:.1f} standard errors")
    if far[arm] > FARTHER * far[1]: wrong.append(f"2. {far[arm] / far[1]:.2f} times as far from today's answers as the control")
    if over[arm] > over[1] + OFTEN * n: wrong.append(f"3. over 0.1 from today's answer at {over[arm]} places, the control at {over[1]}, of {n}")
    if tips[arm] > tips[1] + max(1, round(n / TIP_EVERY)): wrong.append(f"4. {tips[arm]} places over 0.3 where the control is not over 0.1; the other way round {tips[1]}")
    return dict(same=False, cost=cost, error=error, times=far[arm] / far[1], far=far, over=over, tips=tips), wrong


def times(log, names, say):   # a read's time in an arm against the control's, read by read
    rows = [(int(m[1]), [int(x) for x in m[2].split("|")]) for m in re.finditer(r"^turns \d+: (\d+) rows at \d+, ms: ([\d |]+);", Path(log).read_text(), re.M)]
    rows = [x for x in rows if len(x[1]) == len(names)]
    say(f"A read's time against the control's, read by read ({len(rows)} reads; mean and one standard error, how many were faster):")
    for lo, hi in ((0, 256), (256, 512), (512, 1024), (1024, 2048), (2048, 10 ** 9)):
        some = [v for r, v in rows if lo < r <= hi]
        if len(some) < 2: continue
        line = f"  {lo + 1} to {hi if hi < 10 ** 9 else 'more'} rows, {len(some)} reads, the control {mean([v[1] for v in some]):.0f} ms:"
        for a in sorted(names)[2:]:
            d = [100 * (v[a] / v[1] - 1) for v in some]; m = mean(d)
            line += f"  {names[a][6:].replace('FNX_DS41_BULK_', '')} {m:+.1f}% (+- {math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d)):.1f}, {sum(x < 0 for x in d)} of {len(d)})"
        say(line)


def report(tables, arms, runs=None, log=None, say=print, split=512):
    names, titles, every, missing = read(tables, arms)
    if runs is not None and len(titles) != runs: missing.append(f"{len(titles)} runs are there and not {runs}")
    every = {k: v for k, v in every.items() if len(v) == len(names)}
    if len(names) < 3 or names.get(0) != "-" or names.get(1) != "moved" or any(not names[a].startswith("moved+") for a in names if a > 1):
        raise SystemExit("both_gate: the arms are to be -, moved, and moved+SETTING for every set of prices")
    if not every:
        say("THE GATE IS VOID, there is nothing to judge. Not in the table: " + "; ".join(missing))
        return 3
    good, void = True, []
    for title, part in ((f"reads of up to {split} rows", {k: v for k, v in every.items() if v[0].rows <= split}), ("longer reads", {k: v for k, v in every.items() if v[0].rows > split})):
        if not part: continue
        say(f"The gate, {title}: {len({k for k, _ in part})} reads, {len(part)} tokens; the control is {mean([v[1].kl[0] for v in part.values()]):.2e} from today's answers")
        if not any(v[1].kl[0] for v in part.values()):
            void.append(f"{title}: moving experts changed nothing")
            continue
        for arm in sorted(names)[2:]:
            d, wrong = verdict(part, arm); good &= not wrong
            if d["same"]: say(f"  {names[arm]}{prices(names[arm])}: the control's bits: PASSES"); continue
            say(f"  {names[arm]}{prices(names[arm])}: {'PASSES' if not wrong else 'FAILS'}. {d['times']:.2f} times as far as the control (limit {FARTHER}); its replies' tokens cost {d['cost']:+.4f} "
                f"+- {d['error']:.4f} nat against the control; over 0.1 at {d['over'][arm]} places (control {d['over'][1]}); tips {d['tips'][arm]} (control {d['tips'][1]})")
            for w in wrong: say("    " + w)
    say(f"Do the effects add up? All {len({k for k, _ in every})} reads, {len(every)} tokens. 1.0: no, 2.0: yes, if both are as large")
    firsts = [v for (_, j), v in every.items() if not j]; cost = lambda a: mean([v[a].cost for v in every.values()])
    for arm in sorted(names)[1:]:
        ratio = "the control" if arm == 1 else "{:.2f} times as far as the control ({:.2f} to {:.2f})".format(mean([v[arm].kl[0] for v in every.values()]) / (mean([v[1].kl[0] for v in every.values()]) or math.inf), *spread(every, arm))
        say(f"  {names[arm]}: {ratio}; tokens cost {cost(arm) - cost(0):+.4f} nat against today's; another first choice than today's at {sum(v[arm].top != v[0].top for v in every.values())} tokens, "
            f"at a reply's first one {sum(v[arm].top != v[0].top for v in firsts)} of {len(firsts)}; farthest place {max(v[arm].kl[0] for v in every.values()):.2f}")
    if log: times(log, names, say)
    if missing: say("THE GATE IS VOID, no verdict above counts. Not in the table: " + "; ".join(missing))
    if void: say("THE GATE IS VOID: " + "; ".join(void))
    return 3 if missing or void else 0 if good else 1


if __name__ == "__main__":
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("tables", nargs="+"); ask.add_argument("--arms", required=True); ask.add_argument("--runs", type=int); ask.add_argument("--log"); ask.add_argument("--split", type=int, default=512)
    given = ask.parse_args()
    sys.exit(report(given.tables, given.arms.split(","), given.runs, given.log, split=given.split))
