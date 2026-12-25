"""first_words.py against a made-up engine that keeps a lane's place, and first_judge.py on made-up loads: each verdict, and each way a load can say nothing."""
import argparse
import json
import random
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import first_judge as J
import first_words as W
import script_bench as S

SIZES = 4, 2   # ten counted turns and five behind them in the final's second set; here two halves of two


@pytest.fixture
def played(tmp_path, monkeypatch):   # played(seconds a turn by agent, spoil=(agent, turn)) -> exit code, records, the places that every lane was asked for
    need = S.layout(*SIZES)[1]; turns = {w: [dict(upto=k + 1, seed=k, most=9, prompt=100 + k, n=5 + (k * 7) % 11, new=2000 if k == 3 else 50, finish="stop", said="x") for k in range(need[w])] for w in need}
    write = json.dumps(dict(set="made up", sizes=SIZES, asks={}, agents={w: dict(messages=[dict(role="user", content=str(k)) for k in range(need[w])], tools=[], turns=turns[w]) for w in need})); asked, lock = {w: [] for w in need}, threading.Lock()

    def play(slow, spoil=None, moments="1-4", secs=.3, late=None):
        class Client:
            def __init__(self, a): pass

            def ask(self, w, messages, tools, seed, phase, most):
                k = len(messages) - 1; t = turns[w][k]; t0 = time.monotonic(); time.sleep(slow.get(w, .01)); d = time.monotonic()
                with lock: asked[w].append(k)
                return dict(sent=t0, first=.004, last=d, done=d, ended=True, n=t["n"], new=t["new"], prompt=t["prompt"], finish="stop", pause=.0, prompt_ms=1.0, at=0, said="another" if spoil == (w, k) else "x"), None, None
        monkeypatch.setattr(S, "Client", Client); monkeypatch.setattr(S, "asks", lambda a: {}); (tmp_path / "script.json").write_text(write); f = tmp_path / "run.k.jsonl"; f.unlink(missing_ok=True); [v.clear() for v in asked.values()]
        rc = W.run(argparse.Namespace(script=str(tmp_path / "script.json"), out=str(tmp_path), label="run", load="1", moments=moments, phase="four", seed=5, secs=secs, apart=.05, half=2, limit=20)); return rc, [json.loads(l) for l in f.read_text().splitlines()], asked
    return play


def test_rounds(played):
    rc, X, asked = played(dict(a=.12)); assert rc == 0 and X[-1]["faults"] == [] and X[0]["moments"] == [1, 2, 3, 4]
    bars = [x for x in X if "barrier" in x]; assert [b["moment"] for b in bars] == [1, 2, 3, 4] and [b["lo"]["a"] for b in bars] == [2, 2, 4, 4]
    for b, nxt in zip(bars, bars[1:] + [None]):
        assert b["late"] == W.delays(5, b["moment"], "abcd", .05); C = [x for x in X if x.get("moment") == b["moment"] and x.get("kind") == "counted"]; B = [x for x in X if x.get("moment") == b["moment"] and x.get("kind") == "behind"]
        for w in "abcd":
            mine = sorted((x for x in C if x["who"] == w), key=lambda x: x["sent"]); assert mine[0]["sent"] >= b["barrier"] + b["late"][w] - .001 and all(x["sent"] <= b["barrier"] + .3 + .05 for x in mine)
            assert [(x["k"], x["lap"]) for x in mine] == [(b["lo"][w] + i % 2, i // 2) for i in range(len(mine))]   # round and round, from the first
        slowest = max(x["done"] for x in C); assert all(x["sent"] <= slowest + .05 for x in B) and {x["k"] for x in B} <= {k for w in "abcd" for k in (b["lo"][w], b["lo"][w] + 1)}
        assert nxt is None or nxt["barrier"] >= slowest
    for w in "abcd":   # the way back never leads behind the turn before the half, and nothing is left out on the way on
        ks = asked[w]; assert ks[:2] == [0, 1]
        for held, k in zip(ks, ks[1:]): assert k <= held + 1 and k >= (4 if 5 in ks and ks.index(5) < len(ks) and held >= 4 and k >= 4 else 2) - (held < 2)


def test_the_same_moments_for_both(): assert W.delays(20261225, 3, "abcd", 20) == W.delays(20261225, 3, "abcd", 20) != W.delays(20261225, 4, "abcd", 20) and all(0 <= v <= 20 for v in W.delays(1, 1, "abcd", 20).values())


def test_a_reply_that_is_another_one_ends_it(played):
    rc, X, _ = played({}, spoil=("c", 3)); assert rc == 1 and any("c turn 3" in f for f in X[-1]["faults"]) and not [x for x in X if x.get("moment") == 4]


def made(at, side, moments, factor=1.0, noise=.15, meet=0.0, seed=0, spoil="", **head):   # a load: every turn has its usual first word, each round a mood of its own
    at.mkdir(parents=True); r = random.Random(f"{side} {moments} {seed}"); L = [dict(dict(run="x", load=side, script="s", phase="four", half=5, secs=140, apart=20, seed=1, moments=list(moments), client="c", own="o"), **head)]
    for i, m in enumerate(moments):
        lo = dict.fromkeys("abcd", 2 + 5 * (2 * i // len(moments))); mood = r.gauss(1, noise); L.append(dict(moment=m, barrier=1000.0 * m, late=W.delays(1, m, "abcd", 20), lo=lo))
        for w in "abcd":
            t = 1000.0 * m + L[-1]["late"][w] if w == "a" else t0 + W.delays(1, m, "abcd", 20)[w]
            t0 = 1000.0 * m
            for j in range(10):
                k = lo[w] + j % 5; usual = 3000 if (ord(w) + k) % 4 == 0 else 200; f = (4.0 if usual > 1000 else 1.2) * mood * factor * max(.3, r.gauss(1, .25)); n = dict(sent=t, first=f, last=t + f + 5, done=t + f + 6, n=100, new=usual, prompt=1, finish="stop", pause=.1, prompt_ms=300 * f, at=0, who=w, k=k, kind="counted", moment=m, lap=j // 5, usual=usual, same=True, why=None); L.append(n); t += f + 6.2
    if spoil == "reply": L[5] = dict(L[5], same=False, why="said")
    if spoil != "end": L.append(dict(run="x", end=True, faults=["a turn 3"] if spoil == "faults" else []))
    (at / "script.k.jsonl").write_text("\n".join(map(json.dumps, L)) + "\n"); return str(at)


def verdict(tmp, capsys, factor=1.0, noise=.15, **k):
    P = [made(tmp / f"p{i}", "p", m, noise=noise) for i, m in enumerate((range(1, 9), range(9, 17)))]; O = [made(tmp / f"o{i}", "o", m, factor, noise, **k) for i, m in enumerate((range(1, 9), range(9, 17)))]
    sys.argv = ["first_judge.py", "--parent", *P, "--other", *O]; rc = J.main(); return rc, capsys.readouterr().out


@pytest.mark.parametrize("factor,noise,rc,words", [(1.0, .02, 0, "**NO HARM**"), (.9, .05, 0, "**NO HARM**"), (1.2, .05, 1, "**HARM**"), (1.02, .02, 0, "**NO HARM**"), (1.08, .30, 2, "**NOT TOLD**")], ids=["the-same", "sooner", "a-fifth-later", "two-percent-later", "too-much-scatter"])
def test_the_rule(tmp_path, capsys, factor, noise, rc, words):
    got, said = verdict(tmp_path, capsys, factor, noise); assert got == rc and words in said, said


@pytest.mark.parametrize("k,words", [(dict(spoil="reply"), "aren't the recorded ones"), (dict(spoil="end"), "didn't come to its end"), (dict(spoil="faults"), "has faults"), (dict(seed=9, script="another"), "differ in script"), (dict(apart=30), "differ in apart")])
def test_nothing_is_calculated(tmp_path, capsys, k, words):
    rc, said = verdict(tmp_path, capsys, **k); assert rc == 3 and words in said


def test_a_few_rounds_tell_nothing(tmp_path, capsys):
    P, O = made(tmp_path / "p", "p", range(1, 5), noise=.02), made(tmp_path / "o", "o", range(1, 5), 1.5, .02); sys.argv = ["first_judge.py", "--parent", P, "--other", O]; assert J.main() == 2 and "**NOT TOLD**" in capsys.readouterr().out


def test_other_moments(tmp_path, capsys):
    P, O = made(tmp_path / "p", "p", range(1, 9)), made(tmp_path / "o", "o", range(2, 10)); sys.argv = ["first_judge.py", "--parent", P, "--other", O]; assert J.main() == 3 and "other moments" in capsys.readouterr().out


def test_kinds():
    row = lambda w, sent, first, usual, kind="counted": dict(who=w, k=2, sent=sent, first=first, usual=usual, kind=kind)
    r = dict(rows=[row("a", 0, 5, 3000), row("b", 4, 6, 2000), row("c", 9.8, 3, 1500), row("d", 3, 1, 100), row("d", 20, 2, 1024), row("a", 21, 1, 1023), row("b", 21, 3, 4000, "behind")])
    assert [(k, x["who"], x["sent"]) for k, x in J.kinds([r])] == [("long, met another", "a", 0), ("long, met another", "b", 4), ("long, alone", "c", 9.8), ("short", "d", 3), ("long, met another", "d", 20), ("short", "a", 21)]
