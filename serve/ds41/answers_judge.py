"""Round two's veto on answers, check 1: is a contestant farther from the parent's answers than the parent itself is once experts have moved? From the tables of answers.sh.

    python3 answers_judge.py OUT [OUT...]      (in a tree's root, for serve/ds41/read_gate.py; a set that had to have a load of its own is in another OUT)

THE RULE (polly, 24 December 2026, 23:52 UTC, written down before any contestant's set had been measured). A set passes if
  1. what the replies' own words cost against the parent, minus two standard errors, is not above +0.003 nat a word, and
  2. its first choice is another than the parent's no more often than that of the parent with moved experts is, and 3 in 1,000.
Nobody is judged (exit code 4) when the moved experts themselves come out odd: another first choice at more than 5 words in 100, or a cost beyond two standard errors, either way.
The parent in chunks of 2,048 rows shows how much a harmless change scatters; nobody is measured by it.
All words of both conversations count together, each once. The standard error goes by reads, as the words behind one read stand or fall together. What stands behind a reply's end does not count: the model did not write it.

Void (exit code 3): a table is missing, not whole or not of these reads; no expert moved; or moved experts gave the parent's very answers everywhere. Exit code 0: every set passes, 1: one does not. answers.json has it all in figures."""
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path[:0] = [str(Path(__file__).resolve().parent), "serve/ds41"]
import whole_judge as W

COST, OFTEN, ODD, TALKS = 0.003, 3e-3, 0.05, ("c", "e")


def tables(outs):   # {way: the folder that has it}; two folders with one way are a mistake
    ways, void = {}, []
    for out in outs:
        for f in sorted(out.glob("c_*.txt")):
            way = f.stem[2:]
            if way in ways: void.append(f"{way}: in {ways[way].name} and in {out.name}")
            ways.setdefault(way, out)
        for name in TALKS:   # the same words behind the same reads in every load
            for end in ("own", "cuts"):
                a, b = outs[0] / f"{name}.{end}", out / f"{name}.{end}"
                if not a.is_file() or not b.is_file() or a.read_bytes() != b.read_bytes(): void.append(f"{out.name}: {name}.{end} is missing or another one")
    return ways, void


def moved(outs):   # how many experts had changed places before `moved` was read: the engines say so when they end, and the last bout of writing says the most
    said = [int(x) for out in outs for f in out.glob("*.err") for x in re.findall(r"ds41_adapt_v1 on=1 started=\d+ flipped=(\d+)", f.read_text(errors="replace"))]
    return max(said, default=0)


def main(outs):
    ways, void = tables(outs); at = {}
    void += [f"no table of the {x}" for x in ("parent", "moved", "chunks") if x not in ways]
    if not void:
        for name in TALKS:
            for out in dict.fromkeys(ways.values()):   # (whole_judge reads one folder at a time)
                W.WAYS = tuple(w for w in ways if ways[w] == out)
                for k, v in W.answers(out, name, void).items(): at.setdefault(k, {}).update(v)
        lacking = sum(len(v) != len(ways) for v in at.values())
        if lacking or not at: void.append(f"{lacking} of {len(at)} words without an answer in all {len(ways)} ways")
    if not void and not (many := moved(outs)): void.append("no expert has moved, or no engine says so")
    if not void and all(v["moved"] == v["parent"] for v in at.values()): void.append("with moved experts every answer is the parent's: nothing had moved, or nothing was judged")
    if void:
        print("VOID:", *void, sep="\n  "); return 3
    n, sets = len(at), [w for w in ways if w not in ("parent", "moved", "chunks")]; far = {w: (*W.cost(at, w, "parent"), W.other(at, w, "parent")) for w in ways if w != "parent"}
    print(f"{n} words of the model's own behind {len({k[:2] for k in at})} reads of two conversations, {sum(v['parent'][0] for v in at.values()) / n:.4f} nat each with the parent; {many} experts moved before `moved`\n\n| Against the parent | Cost, nat a word | Minus two standard errors | Another first choice | In 1,000 | |\n|---|---|---|---|---|---|")
    d, e, k = far["moved"]; odd = k / n > ODD or abs(d) > 2 * e + 1e-9; most = k / n + OFTEN; result = {}
    for w in ("moved", "chunks", *sets):
        a, b, c = far[w]; ok = a - 2 * b <= COST + 1e-9 and c / n <= most + 1e-12; state = "" if w in ("moved", "chunks") else "not judged" if odd else "passed" if ok else "FAILED"
        note = "; the parent's very answers at every word" if not c and all(v[w] == v["parent"] for v in at.values()) else ""
        if w in sets: result[w] = dict(state=state, cost=a, error=b, other=c, of=n, same=bool(note), table=str(ways[w]))
        print(f"| {w} | {a:+.4f} ± {b:.4f} | {a - 2 * b:+.4f} | {c} | {1e3 * c / n:.1f} | {state}{note} |")
    print(f"\nallowed: +{COST} nat and {1e3 * most:.1f} in 1,000")
    for name in TALKS:
        part = {k: v for k, v in at.items() if k[0] == name}
        print(f"conversation {name}, {len(part)} words: " + ", ".join("{} {:+.4f} ± {:.4f} and {}".format(w, *W.cost(part, w, "parent"), W.other(part, w, "parent")) for w in ("moved", "chunks", *sets)))
    Path(outs[0] / "answers.json").write_text(json.dumps(dict(words=n, odd=odd, moved=dict(cost=d, error=e, other=k, experts=many), chunks=dict(zip(("cost", "error", "other"), far["chunks"])), sets=result), indent=1))
    if odd: print(f"NOBODY IS JUDGED: the moved experts themselves come out odd ({1e3 * k / n:.1f} in 1,000, {d:+.4f} ± {e:.4f} nat): the coordinator first"); return 4
    print("no set to judge here" if not sets else "every set passes" if all(x["state"] == "passed" for x in result.values()) else "FAILED: " + ", ".join(w for w, x in result.items() if x["state"] != "passed"))
    return int(any(x["state"] != "passed" for x in result.values()))


if __name__ == "__main__":
    if len(sys.argv) < 2: raise SystemExit(__doc__)
    raise SystemExit(main([Path(x) for x in sys.argv[1:]]))
