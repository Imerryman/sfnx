"""answers_judge.py on made-up loads: each way a contestant's set can pass or fail, and each way a load can say nothing."""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import answers_judge as J

OWN = [5, 128, 40, 90, 128, 17, 128, 64] * 7   # 4,200 words behind 56 reads, in each of the two conversations
FIRST = 121_430
READS = [(120_100 + 1000 * t, 120_900 + 1000 * t) for t in range(len(OWN))]
PARENT = dict(FNX_DS41_BULK_ROWS="4096", FNX_DS41_DRAFT_FAST="2")
SETS = dict(A=dict(FNX_DS41_DRAFT_FAST="3"), B=dict(FNX_DS41_NEW="1"))
STEADY = [0, 0, 1100, 2300, 3222, 3222, 3222, 4100, 4100]   # how many moves the engines that wrote have seen


def noise(way, c, turn, j, size=0.02):   # another rounding: every way its own, none better, one first choice in 100 is another. The parent read again has the parent's bits
    r = random.Random(f"{'parent' if way == 'again' else way} {c} {turn} {j}")
    return 0.3 + r.gauss(0, size), 1 if r.random() > 0.005 else 2


def dear(who, by, talks="ce", reads=None): return lambda w, c, t, j: (noise(w, c, t, j)[0] + (by if w == who and c in talks and (reads is None or t in reads) else 0), noise(w, c, t, j)[1])


def flips(shares):   # another first choice at this share of a way's words
    def answer(w, c, t, j):
        cost, top = noise(w, c, t, j)
        return cost, 3 if w in shares and random.Random(f"flip {w} {c} {t} {j}").random() < shares[w] else top
    return answer


def load(at, answer=noise, runs=None, flipped=STEADY, own=OWN):   # what a load of these runs leaves
    at.mkdir(parents=True, exist_ok=True); runs = runs or J.runs(SETS, PARENT); log, on, k, out = [], "0", 0, []
    for x in runs:
        if x.startswith("@"):
            log.append("lanes_decode set " + x[1:])
            if x.startswith("@FNX_DS41_ADAPT="): on = x[-1]
            if x.startswith("@FNX_TURNS_TABLE="): table = at / x.rsplit("/", 1)[1]
        elif x.startswith("turns="):
            log.append(f"turns {x[6:].split(',')[0]}: {FIRST} tokens read in 40.0 s"); c, way = table.stem.split("_", 1); L = ["# made up", "# arm 0 -", "# reads" + " 128" * len(READS)]
            for t, (held, to) in enumerate(READS, 1):
                for j in range(128):
                    cost, top = answer(way, c, t, j) if j < own[t - 1] else (50.0 if way == "A" else 0.0, 7)   # behind a reply's end: not to count
                    L.append(f"{t} {to - held} {held} {j} 0 0 {cost:.6f} 0.5 {top} 1.0 0.0000e+00")
            table.write_text("\n".join([*L, "# end"]) + "\n")
        else: log.append(f"lanes_decode {x} ({x.count(',') + 1} lanes): prompts read in 0.2 s; every lane in: 100 tok/s"); out.append(f"ds41_adapt_v1 on={on} started={flipped[k]} flipped={flipped[k]} late=0"); k += 1
    (at / "answers.log").write_text("\n".join(log) + "\n"); (at / "answers.err").write_text("ds41: loaded\n" + "\n".join(out) + "\n"); return at


def plan(runs=None): return dict(runs=runs or J.runs(SETS, PARENT), first=dict.fromkeys("ce", FIRST), reads={c: READS for c in "ce"}, own={c: OWN for c in "ce"})
def judged(at, names=("A", "B")): said = []; ways, moves = J.load(at, plan(), True); return J.judge(ways, moves, names, said.append), "\n".join(said)


CASES = [   # title, answers, A's state, words that have to stand there
    ("another-rounding", noise, "passed", "allowed"),
    ("keeps-every-bit", lambda w, *a: noise("parent" if w == "A" else w, *a), "passed", "the parent’s very answers at every word"),
    ("0.002-dearer-everywhere", dear("A", 0.002), "passed", ""),
    ("0.004-dearer-everywhere", dear("A", 0.004), "failed", ""),
    ("0.005-dearer-in-one-conversation", dear("A", 0.005, "c"), "passed", ""),   # 0.0025 over all words
    ("0.008-in-one-and-cheaper-in-the-other", lambda w, c, *a: (noise(w, c, *a)[0] + (w == "A") * (0.008 if c == "e" else -0.004), noise(w, c, *a)[1]), "failed", ""),   # 0.002 over all, but 0.008 over one
    ("dear-with-much-scatter-fails-all-the-same", lambda w, c, t, j: (noise(w, c, t, j)[0] + (w == "A") * (0.3 + random.Random(f"{c} {t}").gauss(0, 3)), noise(w, c, t, j)[1]), "failed", ""),   # (a wide standard error excuses nothing any more)
    ("cheaper", dear("A", -0.01), "passed", ""),
    ("another-choice-at-3-in-100", flips(dict(A=0.03)), "failed", ""),
    ("no-more-often-than-moved-experts", flips(dict(A=0.02, moved=0.02)), "passed", ""),
    ("the-chunks-measure-nobody", flips(dict(A=0.03, chunks=0.03)), "failed", ""),
    ("moved-experts-at-6-in-100", flips(dict(moved=0.06)), "not judged", "NOBODY IS JUDGED"),
    ("moved-experts-0.005-dearer", dear("moved", 0.005), "not judged", "NOBODY IS JUDGED"),
    ("moved-experts-cheaper", dear("moved", -0.01), "passed", ""),
    ("moved-experts-with-the-parents-answers", lambda w, *a: noise("parent" if w == "moved" else w, *a), "failed", "moved | +0.0000 (0.0000)"),   # that they moved is proven, so it holds: then 3 in 1,000 are allowed, and another rounding has more
]


@pytest.mark.parametrize("answer,state,words", [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_the_rule(tmp_path, answer, state, words):
    r, said = judged(load(tmp_path / "run", answer))
    assert r["sets"]["A"]["state"] == state and words in said and r["odd"] == (state == "not judged"), said
    assert (r["words"], r["moves"], r["elsewhere"]) == (2 * sum(OWN), 3222, 878) and r["again"]["cost"] == 0 == r["again"]["other"]


def exact(by, more=0):   # every word of A costs `by` more, as the lab writes numbers; and A has `more` other first choices, moved experts 84 (1 in 100)
    def answer(w, c, t, j):
        r = random.Random(f"exact {c} {t} {j}"); nth = [(a, b, i) for a in "ce" for b in range(1, len(OWN) + 1) for i in range(OWN[b - 1])].index((c, t, j)) if w in ("A", "moved") else 0
        return r.randrange(300_000) / 1e6 + (by if w == "A" else 0), 2 if w == "A" and nth < more or w == "moved" and nth < 84 else 1
    return answer


@pytest.mark.parametrize("by,more,state", [(0.003, 0, "passed"), (0.003001, 0, "failed"), (0, 109, "passed"), (0, 110, "failed")])   # 8,400 words: 84 + 25.2 may be others
def test_exactly_at_the_limit(tmp_path, monkeypatch, by, more, state):
    monkeypatch.setattr(sys.modules[__name__], "OWN", [150 // 2] * 56); monkeypatch.setattr(J, "TALKS", ("c", "e")); r, said = judged(load(tmp_path / "run", exact(by, more), own=OWN)); assert r["words"] == 8400 and r["sets"]["A"]["state"] == state, said


def test_polly_lets_odd_experts_hold(tmp_path):
    ways, moves = J.load(load(tmp_path / "run", flips(dict(moved=0.06))), plan(), True); said = []; r = J.judge(ways, moves, ("A", "B"), said.append, holds="polly, 19:40: it is the text")
    assert not r["odd"] and r["sets"]["A"]["state"] == "passed" and any("polly, 19:40: it is the text" in x for x in said)


def edit(f, how): f.write_text(how(f.read_text()))
BROKEN = [   # what happened to the load, words of the reason
    ("cut-short", lambda d: edit(d / "e_A.txt", lambda s: "\n".join(s.splitlines()[:-30]) + "\n"), "doesn't come to its end"),
    ("cut-short-but-ended", lambda d: edit(d / "e_A.txt", lambda s: "\n".join(s.splitlines()[:-30]) + "\n# end\n"), "of 7168 places"),
    ("a-table-missing", lambda d: (d / "e_A.txt").unlink(), "no table e_A.txt"),
    ("a-contestant-missing-altogether", lambda d: [(d / f"{c}_B.txt").unlink() for c in "ce"], "no table c_B.txt"),
    ("a-table-nobody-planned", lambda d: (d / "c_C.txt").write_text("# end\n"), "tables that nobody planned: C"),
    ("two-runs-in-one-table", lambda d: edit(d / "c_A.txt", lambda s: s + s), "or is two tables"),
    ("a-place-twice", lambda d: edit(d / "c_A.txt", lambda s: s.replace("\n1 800 120100 1 0 0", "\n1 800 120100 0 0 0", 1)), "there twice"),
    ("another-place-in-one-way", lambda d: edit(d / "c_A.txt", lambda s: s.replace("\n3 800 122100 ", "\n3 800 122101 ")), "isn't planned"),
    ("another-place-in-every-way", lambda d: [edit(f, lambda s: s.replace("\n3 800 122100 ", "\n3 800 122101 ")) for f in d.glob("c_*.txt")], "isn't planned"),   # all alike, and still not the plan's
    ("no-number", lambda d: edit(d / "c_A.txt", lambda s: s.replace("\n1 800 120100 0 0 0 0.", "\n1 800 120100 0 0 0 nan0.", 1)), "a line that is none"),
    ("infinite", lambda d: edit(d / "c_A.txt", lambda s: "\n".join(l if not l.startswith("1 800 120100 0 0 0 ") else "1 800 120100 0 0 0 inf 0.5 1 1.0 0" for l in s.splitlines()) + "\n"), "no number"),
    ("a-setting-that-was-not-set", lambda d: edit(d / "answers.log", lambda s: s.replace("lanes_decode set FNX_DS41_DRAFT_FAST=3\n", "")), "other runs than planned, from number"),
    ("another-order", lambda d: edit(d / "answers.log", lambda s: "\n".join(sorted(s.splitlines())) + "\n"), "other runs than planned"),
    ("another-first-read", lambda d: edit(d / "answers.log", lambda s: s.replace("121430 tokens read", "121431 tokens read", 1)), "other runs than planned"),
    ("no-log", lambda d: (d / "answers.err").unlink(), "answers.err isn't there"),
    ("the-lab-stopped", lambda d: edit(d / "answers.log", lambda s: "\n".join(s.splitlines()[:-3]) + "\n"), "other runs than planned"),
]


@pytest.mark.parametrize("how,words", [c[1:] for c in BROKEN], ids=[c[0] for c in BROKEN])
def test_says_nothing(tmp_path, how, words):
    at = load(tmp_path / "run"); how(at)
    with pytest.raises(J.NotMeasured, match=words): judged(at)


@pytest.mark.parametrize("flipped,words", [
    ([0, 0, 0, 0, 0, 0, 0, 0, 0], "moved no expert"), ([7, 7, 1100, 2300, 3222, 3222, 3222, 4100, 4100], "7 experts had changed places"), ([0, 9, 1100, 2300, 3222, 3222, 3222, 4100, 4100], "9 experts had changed places"),
    ([0, 0, 1100, 2300, 3222, 3222, 3300, 4100, 4100], "while `moved` was read"), ([0, 0, 1100, 2300, 3222, 3222, 3222, 3222, 3222], "nothing had to be put back"), ([0, 0, 1100, 2300, 3222, 3222, 3222, 4100, 4101], "while the parent was read again")],
    ids=["none-moved", "before-the-parent", "during-the-sets", "during-moved", "back-again-before-moved", "during-again"])
def test_where_the_experts_were(tmp_path, flipped, words):
    with pytest.raises(J.NotMeasured, match=words): judged(load(tmp_path / "run", flipped=flipped))


def test_an_engine_that_says_nothing(tmp_path):
    at = load(tmp_path / "run"); edit(at / "answers.err", lambda s: "\n".join(s.splitlines()[:-1]) + "\n")
    with pytest.raises(J.NotMeasured, match="isn't the plan's order"): judged(at)


def test_a_load_of_its_own(tmp_path):   # A's setting is read when the model is loaded
    common = J.runs(dict(B=SETS["B"]), PARENT); one, moves = J.load(load(tmp_path / "one", runs=common), plan(common), True); assert "A" not in one
    with pytest.raises(J.NotMeasured, match="not read: A"): J.judge(one, moves, ["A", "B"], lambda *_: None)
    two, _ = J.load(load(tmp_path / "two", dear("A", 0.004), runs=J.own_runs("A"), flipped=[0, 0]), plan(J.own_runs("A")), False); r = J.judge(one | two, moves, ["A", "B"], lambda *_: None)
    assert r["sets"]["A"]["state"] == "failed" and r["sets"]["B"]["state"] == "passed"
    with pytest.raises(J.NotMeasured, match="5 experts"): J.load(load(tmp_path / "three", runs=J.own_runs("A"), flipped=[0, 5]), plan(J.own_runs("A")), False)


def test_every_way_has_its_own_settings_and_no_others():   # (the chunks' on 25 December were ones that the engine refuses beside the parent's: round2-rules.md)
    parent = PARENT | dict(FNX_DS41_WINDOW_FAST="1", FNX_DS41_RING="3", FNX_DS41_H_INSIDE="1"); lab = dict.fromkeys(("FNX_DS41_" + x for x in "ROUTER16 SMALL_CODE MERGE ENGRAM_SHARE SHARE SCORE_SHARE SUM_HALVES".split()), "1") | dict(FNX_DS41_BULK_ROWS="2048", FNX_DS41_WINDOW_FAST="2")
    for p, short in ((parent, lab), (PARENT, dict(FNX_DS41_BULK_ROWS="2048"))):
        env, had = dict(p), {}
        for x in J.runs(SETS, p):
            k, _, v = x[1:].partition("=")
            if k == "FNX_TURNS_TABLE": way = v[7:-4]
            elif x.startswith("@"): env = {a: b for a, b in env.items() if a != k} | ({k: v} if v else {})
            elif x.startswith("turns="): had.setdefault(way, []).append({a: b for a, b in env.items() if "ADAPT" not in a})
        assert had == {w: [p | s] * 2 for w, s in dict(parent={}, **SETS, chunks=short, moved={}, again={}).items()}


def test_what_is_planned():
    r = J.runs(SETS, PARENT); i = r.index("@FNX_DS41_DRAFT_FAST=3")
    assert r[i + 1:i + 6] == ["@FNX_TURNS_TABLE=/out/c_A.txt", "turns=/bench/turns/whole/c.bin,/bench/final/c.cuts,1,-", "@FNX_TURNS_TABLE=/out/e_A.txt", "turns=/bench/turns/whole/e.bin,/bench/final/e.cuts,1,-", "@FNX_DS41_DRAFT_FAST=2"]   # and the parent's value again
    assert r[r.index("@FNX_DS41_NEW=1") + 5] == "@FNX_DS41_NEW="   # which the parent doesn't have
    assert r[0] == "@FNX_DS41_ADAPT=0" and [x for x in r if x.startswith("@FNX_TURNS_TABLE") and "/c_" in x] == [f"@FNX_TURNS_TABLE=/out/c_{w}.txt" for w in ("parent", "A", "B", "chunks", "moved", "again")]
