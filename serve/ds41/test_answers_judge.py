"""answers_judge.py on made-up tables: each way a contestant's set can pass or fail, and each way a run can say nothing. It stands on the read gate (read_gate.py): without it in the tree there is nothing to test."""
import contextlib
import io
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("reply_cuts")
pytest.importorskip("read_gate")
import answers_judge as J

OWN = [5, 128, 40, 90, 128, 17, 128, 64] * 7   # 4,200 words behind 56 reads, in each of the two conversations


def noise(way, name, turn, j, size=0.02):   # another rounding: every way its own, none better; one first choice in 100 is another
    r = random.Random(f"{way} {name} {turn} {j}")
    return 0.3 + r.gauss(0, size), 1 if r.random() > 0.005 else 2


def dear(who, by, reads=None):   # `who` costs more, everywhere or behind some reads
    return lambda way, name, turn, j: (noise(way, name, turn, j)[0] + (by if way == who and (reads is None or turn in reads) else 0), noise(way, name, turn, j)[1])


def flips(shares):   # another first choice at this share of a way's words
    def answer(way, name, turn, j):
        cost, top = noise(way, name, turn, j)
        return cost, 3 if way in shares and random.Random(f"flip {way} {name} {turn} {j}").random() < shares[way] else top
    return answer


def folder(at, answer, ways=("parent", "moved", "chunks", "A", "B"), own=OWN, experts=3222):
    at.mkdir(exist_ok=True)
    for name in J.TALKS:
        (at / f"{name}.own").write_text("".join(f"{n}\n" for n in own)); (at / f"{name}.cuts").write_text("0 1000\n")
        for way in ways:
            lines = ["# made up", "# arm 0 -", "# reads " + " ".join("128" for _ in own)]
            for turn in range(1, len(own) + 1):
                for j in range(128):
                    cost, top = answer(way, name, turn, j) if j < own[turn - 1] else (50.0 if way == "A" else 0.0, 7 if way == "A" else 1)   # behind a reply's end: not to count
                    lines.append(f"{turn} 400 1000 {j} 0 0 {cost:.6f} 0.5 {top} 1.0 0")
            (at / f"{name}_{way}.txt").write_text("\n".join([*lines, "# end"]) + "\n")
    (at / "answers.err").write_text("ds41_adapt_v1 on=0 started=0 flipped=0 late=0\n" + (f"ds41_adapt_v1 on=1 started={experts + 6} flipped={experts} late=0\n" if experts else ""))
    return at


def judge(*outs):
    said = io.StringIO()
    with contextlib.redirect_stdout(said): rc = J.main(list(outs))
    f = outs[0] / "answers.json"; return rc, said.getvalue(), json.loads(f.read_text()) if f.is_file() else None


CASES = [   # title, answers, exit code, A's state, words that have to stand there
    ("another-rounding", noise, 0, "passed", "every set passes"),
    ("keeps-every-bit", lambda w, *a: noise("parent" if w == "A" else w, *a), 0, "passed", "the parent's very answers at every word"),
    ("0.002-dearer-everywhere", dear("A", 0.002), 0, "passed", "every set passes"),
    ("0.006-dearer-everywhere", dear("A", 0.006), 1, "FAILED", "FAILED: A"),
    ("0.05-dearer-behind-one-read-of-112", dear("A", 0.05, {3}), 0, "passed", "every set passes"),
    ("cheaper", dear("A", -0.01), 0, "passed", "every set passes"),
    ("another-choice-at-3-in-100", flips(dict(A=0.03)), 1, "FAILED", "FAILED: A"),
    ("no-more-often-than-moved-experts", flips(dict(A=0.02, moved=0.02)), 0, "passed", "every set passes"),
    ("the-chunks-measure-nobody", flips(dict(A=0.03, chunks=0.03)), 1, "FAILED", "FAILED: A"),
    ("moved-experts-at-6-in-100", flips(dict(moved=0.06)), 4, "not judged", "NOBODY IS JUDGED"),
    ("moved-experts-dearer", dear("moved", 0.01), 4, "not judged", "NOBODY IS JUDGED"),
    ("moved-experts-cheaper", dear("moved", -0.01), 4, "not judged", "NOBODY IS JUDGED"),
]


@pytest.mark.parametrize("answer,want,state,words", [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_the_rule(tmp_path, answer, want, state, words):
    rc, said, found = judge(folder(tmp_path / "run", answer))
    assert rc == want and words in said and found["sets"]["A"]["state"] == state, said
    assert found["words"] == 2 * sum(OWN) and found["moved"]["experts"] == 3222


def broken(how):
    def breaks(at):
        if how == "cut-short": f = at / "e_A.txt"; f.write_text("\n".join(f.read_text().splitlines()[:-30]) + "\n")
        if how == "a-table-missing": (at / "e_A.txt").unlink()
        if how == "no-moved-arm": [(at / f"{c}_moved.txt").unlink() for c in "ce"]
        if how == "moved-is-the-parent": [(at / f"{c}_moved.txt").write_text((at / f"{c}_parent.txt").read_text()) for c in "ce"]
        if how == "other-reads": (at / "c.own").write_text("5\n6\n")
    return breaks


@pytest.mark.parametrize("how,words", [("cut-short", "VOID"), ("a-table-missing", "no table for A"), ("no-moved-arm", "no table of the moved"), ("moved-is-the-parent", "nothing had moved"), ("other-reads", "VOID")])
def test_void(tmp_path, how, words):
    at = folder(tmp_path / "run", noise); broken(how)(at)
    rc, said, found = judge(at)
    assert rc == 3 and words in said and found is None, said


def test_no_expert_moved(tmp_path):
    rc, said, _ = judge(folder(tmp_path / "run", noise, experts=0))
    assert rc == 3 and "no expert has moved" in said


def test_a_load_of_its_own(tmp_path):   # A's settings are read when the model is loaded: its tables come from a second load
    first, own = folder(tmp_path / "first", dear("A", 0.006), ways=("parent", "moved", "chunks", "B")), folder(tmp_path / "own", dear("A", 0.006), ways=("A",), experts=0)
    rc, said, found = judge(first, own)
    assert rc == 1 and found["sets"]["A"]["state"] == "FAILED" and found["sets"]["B"]["state"] == "passed" and found["sets"]["A"]["table"] == str(own), said
    rc, said, _ = judge(first, folder(tmp_path / "twice", noise, ways=("A", "B"), experts=0))
    assert rc == 3 and "B: in first and in twice" in said
    rc, said, _ = judge(first, folder(tmp_path / "others", noise, ways=("A",), own=OWN[:-1], experts=0))
    assert rc == 3 and "another one" in said
