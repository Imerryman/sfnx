"""script_bench.py play against a made-up engine that gives the recorded replies: agents of very unequal speed stay at work until the slowest has its piece, by the turns behind theirs, over and over, and the scoring takes exactly that."""
import argparse
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import script_bench as S

PIECE, BEHIND = 3, 2
assert all(behind <= 6 for _, behind in S.SIZES.values())   # (the engine keeps six checkpoints of a conversation, one a turn: a lap that goes further back reads all of it again, from the end of the system message)


@pytest.fixture
def played(tmp_path, monkeypatch):   # played(seconds a turn for each agent, spoil=(agent, turn)) -> exit code, records
    first, need = S.layout(PIECE, BEHIND); turns = {w: [dict(upto=k + 1, seed=k, most=9, prompt=100 + k, n=5, finish="stop", said="x") for k in range(need[w])] for w in need}
    write = json.dumps(dict(set="made up", sizes=[PIECE, BEHIND], asks={}, agents={w: dict(messages=[dict(role="user", content=str(k)) for k in range(need[w])], tools=[], turns=turns[w]) for w in need}))

    def play(slow, spoil=None):
        class Client:
            def __init__(self, a): pass

            def ask(self, w, messages, tools, seed, phase, most):
                t0 = time.monotonic(); time.sleep(0 if phase.startswith("open") else slow.get(w, .01)); t = turns[w][len(messages) - 1]; d = time.monotonic()
                return dict(sent=t0, first=.001, last=d, done=d, ended=True, n=t["n"], new=9, prompt=t["prompt"], finish="stop", pause=.0, prompt_ms=1.0, at=0, said="another" if spoil == (w, len(messages) - 1) else "x"), None, None
        monkeypatch.setattr(S, "Client", Client); monkeypatch.setattr(S, "asks", lambda a: {}); (tmp_path / "script.json").write_text(write); f = tmp_path / "run.k.jsonl"; f.unlink(missing_ok=True)
        rc = S.play(argparse.Namespace(script=str(tmp_path / "script.json"), out=str(tmp_path), label="run", load="1", phases=list(S.ORDER), limit=20)); return rc, [json.loads(l) for l in f.read_text().splitlines()], first
    return play


def test_nobody_runs_out(played):
    rc, X, first = played(dict(a=.12, e=.12)); assert rc == 0 and X[-1]["faults"] == []
    for p in S.ORDER:
        barrier = next(x["barrier"] for x in X if x.get("phase") == p and "barrier" in x); rows = {w: sorted((x for x in X if x.get("phase") == p and x.get("who") == w and x.get("kind") in ("counted", "behind")), key=lambda x: x["sent"]) for w in S.AGENTS[p]}
        slowest = max(next(x["done"] for x in v if x["k"] == first[p][w] + PIECE - 1 and x["kind"] == "counted") for w, v in rows.items())
        for w, v in rows.items():
            f = first[p][w]; want = [(f + i, "counted", 0) for i in range(PIECE)] + [(f + PIECE + i % BEHIND, "behind", i // BEHIND) for i in range(len(v) - PIECE)]
            assert [(x["k"], x["kind"], x["lap"]) for x in v] == want and v[-1]["done"] >= slowest - .001 and v[0]["sent"] >= barrier   # at work until the slowest is through
            assert len(v) == PIECE if len(rows) == 1 else (max(x["lap"] for x in v) >= 2 if w not in "ae" else True)
        assert all(sum(x["sent"] >= slowest for x in v) == 0 for v in rows.values())   # and no longer


def test_a_reply_that_is_another_one_ends_it(played):
    rc, X, first = played(dict(a=.15), spoil=("b", S.layout(PIECE, BEHIND)[0]["four"]["b"] + PIECE)); assert rc == 1 and "said: another for x" in X[-1]["faults"][0]   # (a turn behind the piece)
