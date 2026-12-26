"""whole_compare.py's verdicts on made-up runs, by both versions of its rule: cleared, too dear, another first choice too often, a text that cannot decide, and void."""
import random
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import whole_compare  # noqa: E402

READS, TELL = 153, 40
NOISE = dict(dearer=-1e-4)   # a hair cheaper: noise alone is more than two errors dearer once in forty times


def run(folder, seed, dearer=0.0, by_read=0.0, by_block=0.0, moved=0.002, shift=0, first_reply=False):
    """a table: every token's cost with a little noise of its own, `dearer` more, `by_read` of noise that a read's tokens share and `by_block` that nine reads do; `moved` of the likeliest tokens are others"""
    text, own, path = random.Random(1), random.Random(seed), folder / f"{seed}.tsv"
    lines, block = ["# read length position next cost top"], 0.0
    for r in range(READS):
        length, shared = (200, 500, 1400, 3000)[r % 4], own.gauss(0, by_read)
        if r % 9 == 0:
            block = own.gauss(0, by_block)
        if first_reply:
            lines.append(f"{r} {length} {r * 1000 - 1} 42 0.5 42")
        for k in range(TELL):
            token, cost = text.randrange(1000), text.expovariate(1.0)
            lines.append(f"{r} {length} {r * 1000 + k + shift} {token} {cost + own.gauss(0, 1e-3) + dearer + shared + block:.8g} {token + (own.random() < moved)}")
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def verdict(capsys, *argv):
    rc = whole_compare.main(["", *argv])
    return rc, capsys.readouterr().out


@pytest.mark.parametrize("rule", ["1", "2"])
@pytest.mark.parametrize("name, setting, rc, word", [
    ("noise alone", NOISE, 0, "cleared"),
    ("dearer by 0.02 nat", dict(dearer=0.02), 1, "it costs more"),
    ("by 0.004, but on every token", dict(dearer=0.004), 1, "it costs more"),
    ("by 0.02 under a scatter that a read's tokens share", dict(dearer=0.02, by_read=0.03), 1, "it costs more"),
    ("another first choice at one token in 30", dict(moved=0.035), 1, "another first choice too often"),
    ("cheaper", dict(dearer=-0.02), 0, "cleared"),
    ("other rows", dict(shift=1), 3, "not the same rows"),
])
def test_verdict(tmp_path, capsys, rule, name, setting, rc, word):
    off, harmless = run(tmp_path, 2), [run(tmp_path, s) for s in ((3,) if rule == "1" else (3, 5))]
    got, said = verdict(capsys, "--rule", rule, run(tmp_path, 4, **setting), off, *harmless)
    assert got == rc and word in said, name


@pytest.mark.parametrize("name, dearer, rc, word", [
    ("no dearer", 0.0, 2, "costs no more than they do"),
    ("dearer, but less than a harmless change", 0.03, 2, "harmless changes are up to 0.05"),
    ("dearer than any harmless change", 0.2, 1, "it costs more"),
])
def test_a_text_whose_harmless_changes_are_far_apart_decides_only_what_is_further_off(tmp_path, capsys, name, dearer, rc, word):
    off, near, far = run(tmp_path, 2), run(tmp_path, 3), run(tmp_path, 5, dearer=0.05)
    got, said = verdict(capsys, run(tmp_path, 4, dearer=dearer), off, near, far)
    assert got == rc and word in said, name


def test_another_first_choice_too_often_is_said_of_such_a_text_too(tmp_path, capsys):
    off, near, far = run(tmp_path, 2), run(tmp_path, 3), run(tmp_path, 5, dearer=0.05)
    got, said = verdict(capsys, run(tmp_path, 4, moved=0.035), off, near, far)
    assert got == 1 and "NOT cleared: another first choice too often" in said


def test_one_harmless_change_is_too_few(tmp_path, capsys):
    off, moved, on = run(tmp_path, 2), run(tmp_path, 3), run(tmp_path, 4, **NOISE)
    assert verdict(capsys, on, off, moved)[0] == 2
    assert verdict(capsys, "--rule", "1", on, off, moved)[0] == 0


def test_a_setting_that_did_nothing_is_void(tmp_path, capsys):
    off = run(tmp_path, 2)
    got, said = verdict(capsys, off, off, run(tmp_path, 3), run(tmp_path, 5))
    assert got == 3 and "changed nothing" in said


def test_two_texts(tmp_path, capsys):
    off, moved, last = (run(tmp_path, s) for s in (2, 3, 6))
    on, more = (run(tmp_path, s, **NOISE) for s in (4, 5))
    got, said = verdict(capsys, f"{on},{more}", f"{off},{off}", f"{moved},{moved}", f"{last},{moved}")
    assert got == 0 and "of 2 texts" in said


def test_the_error_goes_by_reads_and_by_blocks_of_them(tmp_path):
    a, b, alike = (whole_compare.table(run(tmp_path, s, **how)) for s, how in ((6, dict(by_read=0.5)), (2, {}), (7, dict(by_block=0.5))))
    assert 0.03 < whole_compare.dearer(a, b, list(b))[1] < 0.055   # 0.5 over the root of 153 reads; by tokens it would be 0.0065
    assert 0.03 < whole_compare.dearer(alike, b, list(b))[1] < 0.055 and 0.08 < whole_compare.dearer(alike, b, list(b), 9)[1] < 0.18   # 17 blocks: 0.12


def test_a_same_beginning_is_told(tmp_path, capsys):
    off = run(tmp_path, 2)
    lines = Path(off).read_text().splitlines()
    on = tmp_path / "on.tsv"
    on.write_text("\n".join(x if x[0] == "#" or x.startswith("0 ") else f"{x.rsplit(' ', 2)[0]} {float(x.split()[4]) + 1e-4} {x.split()[5]}" for x in lines) + "\n")
    assert f"behind the first read {TELL} of {TELL} tokens cost the very same" in verdict(capsys, str(on), off, run(tmp_path, 3), run(tmp_path, 5))[1]


def lgr(path, rows, prompt=(1, 2, 3)):
    """fnx_run logits' file: rows of (token, the sum of all as a logarithm, the 64 best as (token, logit))"""
    b = b"LGR1" + struct.pack("<Ii", 64, len(prompt)) + struct.pack(f"<{len(prompt)}i", *prompt) + struct.pack("<i", len(rows))
    for token, whole, top in rows:
        b += struct.pack("<if", token, whole) + b"".join(struct.pack("<if", t, x) for t, x in top)
    path.write_bytes(b)
    return str(path)


def test_an_lgr_file_is_a_table(tmp_path):
    top = [(100 + k, 10.0 - k / 8) for k in range(64)]
    t = whole_compare.table(lgr(tmp_path / "a.lgr", [(100, 11.0, top), (7, 11.0, top)] + [(102, 11.0, top)] * 16))
    assert t[0, 0, 3] == (3, 100, 1.0, 100)                       # the likeliest: 11 - 10
    assert t[0, 0, 4] == (3, 7, 11.0 - (10.0 - 63 / 8), 100)      # not among the 64 best: as dear as the last of them
    assert t[0, 1, 19] == (3, 102, 1.25, 100) and len(t) == 18    # the 17th word is the second window's


def test_mixed_first_reply_coverage_is_void(tmp_path, capsys):
    old = run(tmp_path, 2)
    got, said = verdict(capsys, run(tmp_path, 3, first_reply=True), old, old, old)
    assert got == 3 and "not the same rows" in said
