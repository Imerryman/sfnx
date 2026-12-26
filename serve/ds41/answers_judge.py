"""Round two's veto on answers, check 1: is a contestant farther from the parent's answers than the parent itself is once experts have moved? Reads what a load of answers.sh left, by the frozen plan (fixed_final.py freeze), and nothing that isn't in that plan. fixed_final.py calls judge() when the load has ended with 0.

THE RULE (polly, 25 December 2026, 00:27 UTC, before any contestant's set had been measured). A set passes if
  1. what the replies' own words cost is on average at most 0.003 nat a word more than with the parent, over all words, and at most 0.006 over those of each conversation by itself, and
  2. its first choice is another than the parent's no more often than that of the parent with moved experts is, plus 3 in 1,000.
Nobody is judged when the moved experts themselves come out odd: another first choice at more than 5 words in 100, or a mean cost above +0.003: then polly is asked.
The standard error is only printed. It goes by reads, and the reads of one conversation don't stand alone, so it is too small. The parent read again at the end shows what a repeat does, the chunks of 2,048 rows what a harmless change does; neither judges anybody.

NOT MEASURED, which neither passes nor fails anybody: a run of the plan is missing, or came in another order; a table isn't whole, or not of the planned places; the experts weren't where they had to be. That stops the planning."""
import math
import re
from decimal import Decimal as D
from pathlib import Path

ALL, ONE, OFTEN, ODD_SHARE, ODD_COST = D("0.003"), D("0.006"), D("0.003"), D("0.05"), D("0.003")   # (decimals, as the lab writes them, and whole counts: nobody passes or fails by a rounding of this program)
SHORT, BOUTS = "/bench/held/h_rust.bin", ("/bench/held/h_lru.bin,/bench/held/h_rust.bin,/bench/held/h_rust.bin", "/bench/held/h_story.bin", "/bench/held/h_lru.bin,/bench/held/h_rust.bin")
TALKS, A = ("c", "e"), "@FNX_DS41_ADAPT"
LAB, EIGHT = "FNX_DS41_WINDOW_FAST", dict(FNX_DS41_RING="3") | dict.fromkeys(("FNX_DS41_" + x for x in "ROUTER16 SMALL_CODE MERGE ENGRAM_SHARE SHARE SCORE_SHARE SUM_HALVES".split()), "1")


class NotMeasured(Exception): pass


def chunks(parent):   # the parent with chunks of 2,048 rows, and nothing else about it. With what it has beside FNX_DS41_WINDOW_FAST=1 the engine takes other chunks only for a lab, which its 2 says (src/ds41_sets.hpp). The 2 turns none of the eight on that the 1 does (src/ds41_window_option.hpp), so those that the parent doesn't name are named
    return dict(FNX_DS41_BULK_ROWS="2048") | ({LAB: "2"} | {k: v for k, v in EIGHT.items() if k not in parent} if parent.get(LAB) == "1" else {})


def runs(sets, parent):   # sets: {name: {setting: value}}; parent: its environment -> the common load's runs, as fnx_run's lanes_decode takes them. SHORT is a text of 192 tokens: an engine that writes says at its end how many experts have changed places so far
    def both(way, s=()): return [f"@{k}={v}" for k, v in dict(s).items()] + [x for c in TALKS for x in (f"@FNX_TURNS_TABLE=/out/{c}_{way}.txt", f"turns=/bench/turns/whole/{c}.bin,/bench/final/{c}.cuts,1,-")] + [f"@{k}={parent.get(k, '')}" for k in dict(s)]
    return [A + "=0", SHORT, *both("parent"), *(x for n, s in sets.items() for x in both(n, s)), *both("chunks", chunks(parent)), SHORT,
            A + "_RESET=0", A + "=1", *BOUTS, A + "=0", SHORT, *both("moved"), SHORT, A + "_RESET=1", SHORT, *both("again"), SHORT]


def own_runs(name): return [A + "=0", SHORT, *(x for c in TALKS for x in (f"@FNX_TURNS_TABLE=/out/{c}_{name}.txt", f"turns=/bench/turns/whole/{c}.bin,/bench/final/{c}.cuts,1,-")), SHORT]   # a load of the set's own: its settings are in the environment from the start


def executed(log):   # what the lab says it has done, in its order, as `planned` has it
    out = []
    for line in log.splitlines():
        if m := re.match(r"lanes_decode set (\S+)$", line): out.append("@" + m[1])
        elif m := re.match(r"turns (\S+): (\d+) tokens read in ", line): out.append(f"turns {m[1]} {m[2]}")   # (and how many tokens its first read had)
        elif m := re.match(r"lanes_decode (\S+) \(\d+ lanes[^)]*\): prompts read in ", line): out.append(m[1])
    return out


planned = lambda plan: [f"turns {(f := x[6:].split(',')[0])} {plan['first'][Path(f).stem]}" if x.startswith("turns=") else x for x in plan["runs"]]


def experts(err, common):   # did every way find the experts where it had to? -> (how many moves the bouts made, how many experts the reset put back)
    said = [(int(a), int(b)) for a, b in re.findall(r"^ds41_adapt_v1 on=(\d) started=\d+ flipped=(\d+)", err, re.M)]; on, n = [x for x, _ in said], [x for _, x in said]
    if on != ([0, 0, 1, 1, 1, 0, 0, 0, 0] if common else [0, 0]): raise NotMeasured(f"the engines that wrote say moving was {on}, which isn't the plan's order")
    if n[0] or n[1]: raise NotMeasured(f"{n[1]} experts had changed places before or while they had to lie where the load put them")
    if not common: return 0, 0
    if n[4] <= 0: raise NotMeasured("the bouts of writing moved no expert")
    if n[5] < n[4] or n[6] != n[5]: raise NotMeasured(f"experts changed places while `moved` was read: {n[5]} before it, {n[6]} behind it")
    if n[7] <= n[6]: raise NotMeasured("nothing had to be put back behind `moved`: the experts lay where the load had put them")
    if n[8] != n[7]: raise NotMeasured("experts changed places while the parent was read again")
    return n[5], n[7] - n[6]


def cuts(path): L = [tuple(map(int, l.split())) for l in Path(path).read_text().splitlines()]; return L[0][1], L[1:]   # how much is read first; (how much the lane held when a turn came, how far it was then read), a turn a line


def table(path, reads, own):   # -> {(turn, word): (what it cost, the first choice)} of the reply's own words; raises if anything of the planned places is missing, double or elsewhere
    try: lines = Path(path).read_text().splitlines()
    except OSError: raise NotMeasured(f"no table {Path(path).name}")
    name = Path(path).name; heads = [l for l in lines if l.startswith("#")]; behind = next((list(map(int, l.split()[2:])) for l in heads if l.startswith("# reads ")), None)
    if not lines or lines[-1] != "# end" or lines.count("# end") != 1: raise NotMeasured(f"{name} doesn't come to its end, or is two tables")
    if [l for l in heads if l.startswith("# arm ")] != ["# arm 0 -"]: raise NotMeasured(f"{name} has other arms than the plan")
    if behind is None or len(behind) != len(reads) or any(a < b for a, b in zip(behind, own)): raise NotMeasured(f"{name} is of other reads than the plan")
    out, seen = {}, set()
    for l in lines:
        if l.startswith("#"): continue
        try: turn, rows, held, j, arm, rep = map(int, (v := l.split())[:6]); cost, top = D(v[6]), int(v[8])
        except (ValueError, IndexError, ArithmeticError): raise NotMeasured(f"{name}: a line that is none: {l[:60]}")
        if not 1 <= turn <= len(reads) or (held, held + rows) != reads[turn - 1] or not 0 <= j < behind[turn - 1] or arm or rep or (turn, j) in seen: raise NotMeasured(f"{name}: a place that isn't planned, or is there twice: {l[:60]}")
        if not cost.is_finite(): raise NotMeasured(f"{name}: no number: {l[:60]}")
        seen.add((turn, j))
        if j < own[turn - 1]: out[turn, j] = cost, top   # (what stands behind a reply's end the model did not write)
    if len(seen) != sum(behind): raise NotMeasured(f"{name}: {len(seen)} of {sum(behind)} places")
    return out


def far(a, b):   # {(conversation, turn, word): (cost, top)} against the parent's -> mean cost, its standard error by reads, how many other first choices
    d = {k: a[k][0] - b[k][0] for k in b}; n, total = len(d), sum(d.values()); mean, reads = float(total) / n, {}
    for (c, t, _), x in d.items(): reads.setdefault((c, t), []).append(float(x))
    k = len(reads); return dict(total=str(total), cost=mean, error=math.sqrt(k / max(1, k - 1) * sum((sum(x) - mean * len(x)) ** 2 for x in reads.values())) / n, other=sum(a[k][1] != b[k][1] for k in b), of=n)


def load(out, plan, common):   # one load's folder -> {way: {(conversation, turn, word): (cost, top)}}, moves. plan: the frozen plan's part for this load
    out = Path(out)
    try: err, log = ((out / f"answers.{x}").read_text(errors="replace") for x in ("err", "log"))
    except OSError as e: raise NotMeasured(f"{out.name}: {Path(e.filename).name} isn't there")
    if (was := executed(log)) != (want := planned(plan)): raise NotMeasured(f"{out.name}: the lab did other runs than planned, from number {next((i for i, (a, b) in enumerate(zip(was, want)) if a != b), min(len(was), len(want))) + 1} of {len(want)} on")
    moves = experts(err, common); ways = dict.fromkeys(Path(x.split("=", 1)[1]).stem[2:] for x in plan["runs"] if x.startswith("@FNX_TURNS_TABLE="))
    if strange := {f.stem[2:] for c in TALKS for f in out.glob(f"{c}_*.txt")} - set(ways): raise NotMeasured(f"{out.name}: tables that nobody planned: {', '.join(sorted(strange))}")
    return {w: {(c, *k): v for c in TALKS for k, v in table(out / f"{c}_{w}.txt", plan["reads"][c], plan["own"][c]).items()} for w in ways}, moves


def judge(ways, moves, sets, say=print, holds=""):   # ways: of all loads together -> {name: result}, or raises. sets: the contestants. holds: polly's decision, if the moved experts came out odd and are to be the measure all the same
    if lack := [w for w in ("parent", "again", "moved", "chunks", *sets) if w not in ways]: raise NotMeasured("not read: " + ", ".join(lack))
    P = ways["parent"]; n = len(P); per = {c: {k: v for k, v in P.items() if k[0] == c} for c in TALKS}
    if any(w.keys() != P.keys() for w in ways.values()): raise NotMeasured("not the same words in every way")
    over = lambda x, most: D(x["total"]) > most * x["of"]   # is the mean cost above it? Asked of the sums
    F = {w: far(ways[w], P) | {c: far({k: v for k, v in ways[w].items() if k[0] == c}, per[c]) for c in TALKS} for w in ("again", "chunks", "moved", *sets)}; most = F["moved"]["other"] + OFTEN * n
    odd = F["moved"]["other"] > ODD_SHARE * n or over(F["moved"], ODD_COST); halt = odd and not holds; result = {}
    say(f"{n} words of the model's own behind {len({k[:2] for k in P})} reads of two conversations, {sum(v[0] for v in P.values()) / n:.4f} nat each with the parent. The bouts made {moves[0]} moves; {moves[1]} experts lay elsewhere while `moved` was read\n\n"
        "| Against the parent | Cost, nat a word (standard error) | " + " | ".join(f"conversation {c}" for c in TALKS) + " | Another first choice | In 1,000 | |\n|---|---|---|---|---|---|---|")
    for w, x in F.items():
        good = not over(x, ALL) and not any(over(x[c], ONE) for c in TALKS) and x["other"] <= most; same = ways[w] == P; state = "" if w not in sets else "not judged" if halt else "passed" if good else "failed"
        if w in sets: result[w] = dict(state=state, same=same, **x)
        say(f"| {w} | {x['cost']:+.4f} ({x['error']:.4f}) | " + " | ".join(f"{x[c]['cost']:+.4f}" for c in TALKS) + f" | {x['other']} | {1e3 * x['other'] / n:.1f} | {'; '.join(x for x in (state, 'the parent’s very answers at every word' * same) if x)} |")
    say(f"\nallowed: +{ALL} nat over all words, +{ONE} over one conversation's, {1000 * most / n:.1f} other first choices in 1,000")
    if odd and holds: say(f"The moved experts come out odd; that they hold as the measure was decided by hand: {holds}")
    if halt: say(f"NOBODY IS JUDGED: the moved experts themselves come out odd ({1e3 * F['moved']['other'] / n:.1f} in 1,000, {F['moved']['cost']:+.4f} nat): ask polly first")
    return dict(odd=halt, words=n, moves=moves[0], elsewhere=moves[1], **{w: F[w] for w in ("again", "chunks", "moved")}, sets=result)
