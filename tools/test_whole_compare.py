"""whole_compare.py's verdicts on made-up runs: cleared, too dear, another first choice too often, and void."""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import whole_compare  # noqa: E402

READS, TELL = 150, 40


def run(folder, seed, dearer=0.0, by_read=0.0, moved=0.002, shift=0, first_reply=False):
    """a table: every token's cost with a little noise of its own, `dearer` more, `by_read` of noise that a read's tokens share; `moved` of the likeliest tokens are others"""
    text, own, path = random.Random(1), random.Random(seed), folder / f"{seed}.tsv"
    lines = ["# read length position next cost top"]
    for r in range(READS):
        length, shared = (200, 500, 1400, 3000)[r % 4], own.gauss(0, by_read)
        if first_reply:
            lines.append(f"{r} {length} {r * 1000 - 1} 42 0.5 42")
        for k in range(TELL):
            token, cost = text.randrange(1000), text.expovariate(1.0)
            lines.append(f"{r} {length} {r * 1000 + k + shift} {token} {cost + own.gauss(0, 1e-3) + dearer + shared:.8g} {token + (own.random() < moved)}")
    path.write_text("\n".join(lines) + "\n")
    return str(path)


@pytest.mark.parametrize("name, setting, rc, word", [
    ("noise alone", {}, 0, "cleared"),
    ("dearer by 0.02 nat", dict(dearer=0.02), 1, "it costs more"),
    ("by 0.004, but on every token", dict(dearer=0.004), 1, "it costs more"),
    ("by 0.02 under a scatter that a read's tokens share", dict(dearer=0.02, by_read=0.05), 1, "it costs more"),
    ("another first choice at one token in 30", dict(moved=0.035), 1, "another first choice too often"),
    ("cheaper", dict(dearer=-0.02), 0, "cleared"),
    ("other rows", dict(shift=1), 3, "not the same rows"),
])
def test_verdict(tmp_path, capsys, name, setting, rc, word):
    off, moved = run(tmp_path, 2), run(tmp_path, 3)
    assert whole_compare.main(["", run(tmp_path, 4, **setting), off, moved]) == rc, name
    assert word in capsys.readouterr().out


def test_a_setting_that_did_nothing_is_void(tmp_path, capsys):
    off = run(tmp_path, 2)
    assert whole_compare.main(["", off, off, run(tmp_path, 3)]) == 3
    assert "changed nothing" in capsys.readouterr().out


def test_two_texts(tmp_path, capsys):
    off, moved, on, more = (run(tmp_path, s) for s in (2, 3, 4, 5))
    assert whole_compare.main(["", f"{on},{more}", f"{off},{off}", f"{moved},{moved}"]) == 0
    assert "of 2 texts" in capsys.readouterr().out


def test_the_error_goes_by_reads(tmp_path):
    a, b = whole_compare.table(run(tmp_path, 6, by_read=0.5)), whole_compare.table(run(tmp_path, 2))
    assert 0.03 < whole_compare.dearer(a, b, list(b))[1] < 0.055   # 0.5 over the root of 150 reads; by tokens it would be 0.0065


def test_mixed_first_reply_coverage_is_void(tmp_path, capsys):
    old = run(tmp_path, 2)
    new = run(tmp_path, 3, first_reply=True)
    assert whole_compare.main(["", new, old, old]) == 3
    assert "not the same rows" in capsys.readouterr().out
