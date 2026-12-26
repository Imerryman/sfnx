"""The divergence comparator requires matching, complete runs over the same text and base."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import kld_compare  # noqa: E402

IDENTITY = "# kld-v1 5 100 1 2 0123456789abcdef"
ROWS = ["0 0 0.5 1 2 1", "0 1 0.4 1 2 0"]


def table(path, identity=IDENTITY, rows=ROWS):
    path.write_text("\n".join(["# piece row kld nll nll_base same_top", *rows, identity]) + "\n")
    return path


def test_compare_matching_base(tmp_path, capsys):
    a = table(tmp_path / "a.tsv")
    b = table(tmp_path / "b.tsv", rows=["0 0 0.4 1 2 1", "0 1 0.2 1 2 0"])
    assert kld_compare.main(["", a, b]) == 0
    assert "difference -0.15000" in capsys.readouterr().out


@pytest.mark.parametrize("identity, message", [
    ("", "missing kld-v1 base identity"),
    (IDENTITY.replace("0123456789abcdef", "1123456789abcdef"), "different text or base fingerprints"),
    (IDENTITY.replace("5 100", "6 100"), "different base shapes"),
])
def test_refuse_unmatched_identity_with_identical_row_ordinals(tmp_path, capsys, identity, message):
    a, b = table(tmp_path / "a.tsv"), table(tmp_path / "b.tsv", identity)
    assert kld_compare.main(["", a, b]) == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("rows, message", [
    (ROWS[:1], "scored rows do not match"),
    (ROWS + ROWS[:1], "duplicate scored row"),
])
def test_refuse_incomplete_or_duplicate_rows(tmp_path, capsys, rows, message):
    a, b = table(tmp_path / "a.tsv"), table(tmp_path / "b.tsv", rows=rows)
    assert kld_compare.main(["", a, b]) == 2
    assert message in capsys.readouterr().err
