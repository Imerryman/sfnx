"""talk_judge.py on made-up distributions: words drawn from them pass, wrong words fail, too few texts give no verdict."""
import json
import math
import random
import struct

import talk_judge as J


def rows(n, wrong=0.0, seed=1):
    r = random.Random(seed)
    for _ in range(n):
        ids = r.sample(range(1000, 9000), 64)
        logits = sorted((r.gauss(0, 3) for _ in ids), reverse=True)
        lse = math.log(sum(map(math.exp, logits)))
        word = r.choices(ids, [math.exp(x) for x in logits])[0]
        yield (9999 if r.random() < wrong else word), lse, ids, logits


def write(folder, texts):
    meta = []
    for k, (name, kind, prompt, n, wrong) in enumerate(texts):
        with open(folder / f"{name}.lgr", "wb") as f:
            f.write(b"LGR1" + struct.pack("<Ii", 64, prompt) + bytes(4 * prompt) + struct.pack("<i", n))
            for tok, lse, ids, v in rows(n, wrong, k):
                f.write(struct.pack("<if", tok, lse) + b"".join(struct.pack("<if", *x) for x in zip(ids, v)))
        meta.append(dict(name=name, kind=kind, prompt=prompt, scored=n, others=0, moved=0, status="-", moved_of="own-0"))
    (folder / "meta.json").write_text(json.dumps(meta))
    return folder / "meta.json"


def texts(wrong=0.0, own=4, ref=4):
    return [(f"own-{k}", "own", 10 + k, 1500, wrong) for k in range(own)] + [(f"ref-{k}", "ref", 100 * (k + 1), 1500, 0.0) for k in range(ref)]


def test_drawn_words_pass(tmp_path, monkeypatch):
    monkeypatch.setitem(J.LIMITS, "own_all", 0.06)   # (6,000 words scatter more than a run's 24,000)
    monkeypatch.setitem(J.LIMITS, "own_each", 0.12)
    monkeypatch.setitem(J.LIMITS, "ref_deeper", 0.12)
    assert J.judge(tmp_path, write(tmp_path, texts())) == 0


def test_wrong_words_fail(tmp_path, capsys):
    assert J.judge(tmp_path, write(tmp_path, texts(wrong=0.01))) == 1
    assert "all but impossible" in capsys.readouterr().out


def test_too_few_texts_give_no_verdict(tmp_path, monkeypatch):
    monkeypatch.setitem(J.LIMITS, "own_all", 0.12)
    monkeypatch.setitem(J.LIMITS, "own_each", 0.12)
    assert J.judge(tmp_path, write(tmp_path, texts(own=2, ref=2))) == 2


def test_the_same_text_is_no_distance_apart():
    a = list(rows(50))
    assert max(abs(J.kl(x, x)) for x in a) < 1e-12
