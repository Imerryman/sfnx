"""draft_odds.py on logs whose answer is known: made with a share of 0, 0.5 and 1, and with one that hangs on the chance."""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import draft_odds as D


def log(path, share, n=3000, seed=1):
    r = random.Random(seed)
    with open(path, "w") as f:
        f.write("# w lane tokens temperature top_p offered kept | said ...\n")
        for k in range(n):
            places = []
            for _ in range(5):
                said = 1 - r.random() ** 2.2; best = said * (0.5 + 0.5 * said); s = share(said) if callable(share) else share; drawn = best + s * (said - best)
                places.append([said, best, drawn, said, best, drawn, drawn, drawn, drawn, drawn, best, drawn, 0.1])
            f.write(f"w {k % 2} {k} 1.000 1.000 5 0 | " + " | ".join(" ".join(f"{x:.4f}" for x in p) for p in places) + "\n")
        f.write("w 0 9 1.000 1.000 5 0 | 0.5 0.")   # the engine was stopped here
    return str(path)


@pytest.mark.parametrize("share", [0.0, 0.5, 1.0])
def test_share(tmp_path, capsys, share):
    W = D.windows([log(tmp_path / "a", share)])
    assert len(W) == 3000
    assert D.report(W) == pytest.approx(share, abs=0.01)
    out = capsys.readouterr().out
    assert f"number 1 would offer: {share:.2f}" in out and "nan" not in out


def test_rules_rank_as_the_share_says(tmp_path):
    know, value = {}, {}
    for share in (0.0, 1.0):
        W = D.windows([log(tmp_path / str(share), share)])
        c = D.curve(W[1::2]); a, b = D.COST["eight, one"]
        value[share] = {rule: (lambda t, r: t / (a + b * r))(*D.play(W[::2], c, rule)) for rule in ("today", "best", "last", "drawn", "either")}
    assert value[1.0]["drawn"] > value[1.0]["last"] > value[1.0]["best"] >= value[1.0]["today"] * 0.99
    assert value[0.0]["either"] == pytest.approx(value[0.0]["best"], rel=0.02)
    # drawing wins above 0.6 and loses below: taking whichever stands more often beats both
    W = D.windows([log(tmp_path / "x", lambda said: 1.0 if said > 0.6 else -1.0)])
    c = D.curve(W[1::2])
    v = {rule: (lambda t, r: t / (22.5 + 3.2 * r))(*D.play(W[::2], c, rule)) for rule in ("best", "drawn", "either")}
    assert v["either"] > max(v["best"], v["drawn"])


def test_a_log_of_something_else(tmp_path):
    (tmp_path / "b").write_text("w 0 9 1 1 2 0 | 0.5 0.5\n")
    with pytest.raises(SystemExit): D.windows([str(tmp_path / "b")])
