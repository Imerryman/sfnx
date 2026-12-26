"""whole_compare.py's verdicts on made-up runs, by both versions of its rule: cleared, too dear, another first choice too often, a text that cannot decide, and void."""
import math
import random
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import whole_compare  # noqa: E402

READS, TELL = 153, 40
NOISE = dict(dearer=-1e-4)   # a hair cheaper: noise alone is more than two errors dearer once in forty times


def run(folder, seed, dearer=0.0, by_read=0.0, by_block=0.0, moved=0.002, shift=0, first_reply=False,
        block_swings=None, reads=READS, length=None, tag="", first_keep=True):
    """a table: every token's cost with a little noise of its own, `dearer` more, `by_read` of noise that a read's tokens share and `by_block` that nine reads do; `moved` of the likeliest tokens are others; `first_keep` leaves the first read free of changes so that runs share their first cut"""
    text, own, path = random.Random(1), random.Random(seed), folder / f"{seed}{tag}.tsv"
    lines, block = ["# read length position next cost top"], 0.0
    for r in range(reads):
        length_r = length if length is not None else (200, 500, 1400, 3000)[r % 4]
        shared = own.gauss(0, by_read)
        if block_swings is not None:
            block = block_swings[(r // 9) % len(block_swings)]
        elif r % 9 == 0:
            block = own.gauss(0, by_block)
        if first_reply:
            lines.append(f"{r} {length_r} {r * 1000 - 1} 42 0.5 42")
        for k in range(TELL):
            token, cost = text.randrange(1000), text.expovariate(1.0)
            if r == 0 and first_keep:
                noise, add, shared_r, block_r, top = 0.0, 0.0, 0.0, 0.0, token
            else:
                noise, add, shared_r, block_r, top = own.gauss(0, 1e-3), dearer, shared, block, token + (own.random() < moved)
            lines.append(f"{r} {length_r} {r * 1000 + k + shift} {token} {cost + noise + add + shared_r + block_r:.8g} {top}")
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
    off = [run(tmp_path, s, moved=0) for s in (2, 3)]
    on = [run(tmp_path, s, **NOISE, moved=0) for s in (4, 5)]
    first = [run(tmp_path, s, moved=0) for s in (6, 7)]
    last = [run(tmp_path, s, moved=0) for s in (8, 9)]
    got, said = verdict(capsys, ",".join(on), ",".join(off), ",".join(first), ",".join(last))
    assert got == 0 and "of 2 texts" in said


def test_the_error_goes_by_reads_and_by_blocks_of_them(tmp_path):
    a, b = (whole_compare.table(run(tmp_path, s, **how)) for s, how in ((6, dict(by_read=0.5)), (2, {})))
    alike = whole_compare.table(run(tmp_path, 7, block_swings=(0.5, -0.5), first_keep=False))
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


def test_an_extra_zero_step_file_in_without_is_void(tmp_path, capsys):
    off = run(tmp_path, 2, moved=0)
    on = run(tmp_path, 4, moved=0, **NOISE)
    controls = [run(tmp_path, s, moved=0) for s in (3, 5)]
    zero = lgr(tmp_path / "zero.lgr", [])
    got, said = verdict(capsys, on, f"{off},{zero}", *controls)
    assert got == 3 and "different numbers of files" in said


def test_a_noisy_control_does_not_clear(tmp_path, capsys):
    off = run(tmp_path, 2, reads=162, moved=0)
    on = run(tmp_path, 4, reads=162, moved=0, dearer=-0.001)
    controls = [run(tmp_path, s, reads=162, moved=0, block_swings=(0.03, -0.03)) for s in (3, 5)]
    got, said = verdict(capsys, on, off, *controls)
    assert got == 2 and "cannot decide" in said


def test_opposite_shifts_on_two_texts_do_not_cancel(tmp_path, capsys):
    off = run(tmp_path, 2, moved=0)
    more = run(tmp_path, 4, moved=0, dearer=0.03, tag="a")
    less = run(tmp_path, 4, moved=0, dearer=-0.03, tag="b")
    controls = [run(tmp_path, s, moved=0) for s in (6, 7, 8, 9)]
    got, said = verdict(capsys, f"{more},{less}", f"{off},{off}", f"{controls[0]},{controls[1]}", f"{controls[2]},{controls[3]}")
    assert got == 1 and "it costs more" in said


def test_opposite_control_shifts_on_two_texts_do_not_cancel(tmp_path, capsys):
    off = [run(tmp_path, s, moved=0) for s in (2, 3)]
    on = run(tmp_path, 4, moved=0, **NOISE)
    first = [run(tmp_path, s, moved=0, dearer=d) for s, d in ((6, 0.05), (7, -0.05))]
    last = [run(tmp_path, s, moved=0, dearer=d) for s, d in ((8, 0.05), (9, -0.05))]
    got, said = verdict(capsys, f"{on},{on}", ",".join(off), ",".join(first), ",".join(last))
    assert got == 2 and "cannot decide" in said


def test_a_repeated_control_file_does_not_count(tmp_path, capsys):
    off = run(tmp_path, 2, moved=0)
    on = run(tmp_path, 4, moved=0, **NOISE)
    ctrl = run(tmp_path, 3, moved=0)
    got, said = verdict(capsys, on, off, ctrl, ctrl)
    assert got == 2 and "does not count" in said and "same file" in said


def test_a_control_with_the_same_content_does_not_count(tmp_path, capsys):
    off = run(tmp_path, 2, moved=0)
    on = run(tmp_path, 4, moved=0, **NOISE)
    ctrl = Path(run(tmp_path, 3, moved=0))
    copy = tmp_path / "copy.tsv"
    copy.write_text(ctrl.read_text())
    got, said = verdict(capsys, on, off, str(ctrl), str(copy))
    assert got == 2 and "does not count" in said and "same content" in said


def test_a_control_with_another_first_cut_does_not_count(tmp_path, capsys):
    off = run(tmp_path, 2, moved=0)
    on = run(tmp_path, 4, moved=0, **NOISE)
    bad = Path(run(tmp_path, 3, moved=0))
    changed = []
    for line in bad.read_text().splitlines():
        if line[0] != "#":
            parts = line.split()
            if parts[0] == "0":
                parts[4] = f"{float(parts[4]) + 0.01:.8g}"
            line = " ".join(parts)
        changed.append(line)
    bad_path = tmp_path / "bad_first.tsv"
    bad_path.write_text("\n".join(changed) + "\n")
    good = run(tmp_path, 5, moved=0)
    got, said = verdict(capsys, on, off, str(bad_path), good)
    assert got == 2 and "does not count" in said and "first read" in said


def test_a_control_that_is_without_does_not_count(tmp_path, capsys):
    off = run(tmp_path, 2, moved=0)
    on = run(tmp_path, 4, moved=0, **NOISE)
    good = run(tmp_path, 5, moved=0)
    got, said = verdict(capsys, on, off, off, good)
    assert got == 2 and "does not count" in said


def test_breakdown_errors_go_by_blocks(tmp_path, capsys):
    off = run(tmp_path, 2, reads=18, length=200, moved=0)
    on = run(tmp_path, 4, reads=18, length=200, moved=0, block_swings=(0.03, -0.03), first_keep=False)
    controls = [run(tmp_path, s, reads=18, length=200, moved=0) for s in (3, 5)]
    got, said = verdict(capsys, on, off, *controls)
    line = next(x for x in said.splitlines() if "behind reads of up to 256" in x)
    error = float(line.split("+- ")[1].split()[0])
    assert 0.025 < error < 0.035 and "0.007" not in line


def test_a_single_block_has_no_error(tmp_path, capsys):
    off = run(tmp_path, 2, reads=9, length=200, moved=0)
    on = run(tmp_path, 4, reads=9, length=200, moved=0, dearer=0.01)
    controls = [run(tmp_path, s, reads=9, length=200, moved=0) for s in (3, 5)]
    got, said = verdict(capsys, on, off, *controls)
    assert got == 2 and "cannot decide" in said
    assert "no error can be given" in said and "inf" not in said


def test_a_comment_or_formatting_is_the_same_control(tmp_path, capsys):
    off = run(tmp_path, 2, moved=0)
    on = run(tmp_path, 4, moved=0, **NOISE)
    ctrl = Path(run(tmp_path, 3, moved=0))
    reformatted = tmp_path / "reformatted.tsv"
    lines = ctrl.read_text().splitlines()
    reformatted.write_text("# an extra comment\n" + "\n".join("\t".join(x.split()) if x[0] != "#" else x for x in lines) + "\n")
    got, said = verdict(capsys, on, off, str(ctrl), str(reformatted))
    assert got == 2 and "does not count" in said and "same content" in said


def test_a_control_with_another_first_choice_does_not_count(tmp_path, capsys):
    off = run(tmp_path, 2, moved=0)
    on = run(tmp_path, 4, moved=0, **NOISE)
    bad = Path(run(tmp_path, 3, moved=0))
    changed = []
    for line in bad.read_text().splitlines():
        if line[0] != "#":
            parts = line.split()
            if parts[0] == "0":
                parts[5] = str(int(parts[5]) + 500)
            line = " ".join(parts)
        changed.append(line)
    bad_path = tmp_path / "bad_first_choice.tsv"
    bad_path.write_text("\n".join(changed) + "\n")
    good = run(tmp_path, 5, moved=0)
    got, said = verdict(capsys, on, off, str(bad_path), good)
    assert got == 2 and "does not count" in said and "first read" in said


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_non_finite_values_are_refused(tmp_path, capsys, value):
    off = run(tmp_path, 2, moved=0)
    on = Path(run(tmp_path, 4, moved=0, **NOISE))
    lines = on.read_text().splitlines()
    parts = lines[1].split()
    parts[4] = value
    lines[1] = " ".join(parts)
    bad = tmp_path / "bad_value.tsv"
    bad.write_text("\n".join(lines) + "\n")
    got, said = verdict(capsys, str(bad), off, run(tmp_path, 3, moved=0), run(tmp_path, 5, moved=0))
    assert got == 3 and "not finite" in said and "bad_value.tsv" in said


def test_lgr_non_finite_is_refused(tmp_path, capsys):
    top = [(100 + k, 10.0 - k / 8) for k in range(64)]
    off = lgr(tmp_path / "off.lgr", [(100, 11.0, top)] * 20)
    bad = lgr(tmp_path / "bad.lgr", [(100, 11.0, top), (100, float("nan"), top)] + [(100, 11.0, top)] * 18)
    got, said = verdict(capsys, bad, off, off, off)
    assert got == 3 and "not finite" in said and "bad.lgr" in said


def test_lgr_outside_top64_is_counted_and_named_and_its_worst_bound_counts(tmp_path, capsys):
    off = lgr(tmp_path / "off.lgr", bounded_rows(clipped=(100,), target_top=True))
    on = lgr(tmp_path / "on.lgr", bounded_rows(clipped=(100,), cheaper=(50,), target_top=False))
    one = lgr(tmp_path / "one.lgr", bounded_rows(clipped=(100,), delta=1e-6, target_top=True))
    two = lgr(tmp_path / "two.lgr", bounded_rows(clipped=(100,), delta=2e-6, target_top=True))
    got, said = verdict(capsys, on, off, one, two)
    assert got == 1 and "it costs more" in said
    assert "outside the stored top 64" in said and "1 of 288" in said and "on.lgr" in said


def test_lgr_outside_top64_without_enough_hidden_to_decide_cannot_clear(tmp_path, capsys):
    off = lgr(tmp_path / "off.lgr", bounded_rows(clipped=(100,), target_top=True))
    on = lgr(tmp_path / "on.lgr", bounded_rows(clipped=(100,), cheaper=(50,), cheaper_amount=1.0, target_top=False))
    one = lgr(tmp_path / "one.lgr", bounded_rows(clipped=(100,), delta=1e-6, target_top=True))
    two = lgr(tmp_path / "two.lgr", bounded_rows(clipped=(100,), delta=2e-6, target_top=True))
    got, said = verdict(capsys, on, off, one, two)
    assert got == 2 and "cannot decide" in said and "outside the stored top 64" in said


def test_lgr_outside_top64_with_no_finite_bound_cannot_decide(tmp_path, capsys):
    off = lgr(tmp_path / "off.lgr", lgr_rows(clipped=(100,)))
    on = lgr(tmp_path / "on.lgr", lgr_rows(clipped=(100,), cheaper=(50,)))
    one = lgr(tmp_path / "one.lgr", lgr_rows(clipped=(100,), delta=1e-6))
    two = lgr(tmp_path / "two.lgr", lgr_rows(clipped=(100,), delta=2e-6))
    got, said = verdict(capsys, on, off, one, two)
    assert got == 2 and "cannot decide" in said and "no finite bound" in said and "outside the stored top 64" in said


def test_lgr_top_entry_order_does_not_hide_a_bound(tmp_path, capsys):
    off = lgr(tmp_path / "off.lgr", bounded_rows(clipped=(100,), target_top=True))
    on = lgr(tmp_path / "on.lgr", bounded_rows(clipped=(100,), cheaper=(50,), target_top=False, swap_last=True))
    one = lgr(tmp_path / "one.lgr", bounded_rows(clipped=(100,), delta=1e-6, target_top=True))
    two = lgr(tmp_path / "two.lgr", bounded_rows(clipped=(100,), delta=2e-6, target_top=True))
    got, said = verdict(capsys, on, off, one, two)
    assert got == 1 and "it costs more" in said


def test_lgr_different_prompt_tokens_under_the_same_length_are_void(tmp_path, capsys):
    off = lgr(tmp_path / "off.lgr", lgr_rows(cheaper=()))
    on = lgr(tmp_path / "on.lgr", lgr_rows(cheaper=(50,)), prompt=(3, 2, 1))
    one = lgr(tmp_path / "one.lgr", lgr_rows(delta=1e-6))
    two = lgr(tmp_path / "two.lgr", lgr_rows(delta=2e-6))
    got, said = verdict(capsys, on, off, one, two)
    assert got == 3 and "not the same texts" in said


def test_duplicate_rows_are_refused(tmp_path, capsys):
    off = run(tmp_path, 2, moved=0)
    on = Path(run(tmp_path, 4, moved=0, **NOISE))
    lines = on.read_text().splitlines()
    lines.append(lines[1])
    bad = tmp_path / "duplicate_row.tsv"
    bad.write_text("\n".join(lines) + "\n")
    got, said = verdict(capsys, str(bad), off, run(tmp_path, 3, moved=0), run(tmp_path, 5, moved=0))
    assert got == 3 and "duplicate" in said


def test_an_empty_file_is_void(tmp_path, capsys):
    off = run(tmp_path, 2, moved=0)
    empty = tmp_path / "empty.tsv"
    empty.write_text("# read length position next cost top\n")
    got, said = verdict(capsys, str(empty), off, run(tmp_path, 3, moved=0), run(tmp_path, 5, moved=0))
    assert got == 3 and "not the same rows" in said


def lgr_rows(count=288, clipped=(), cheaper=(), delta=0.0):
    top = [(100 + k, 10.0 - k / 8) for k in range(64)]
    rows = []
    for i in range(count):
        token = 7 if i in clipped else 100
        whole = 11.0 - (0.01 if i in cheaper else 0.0) + (delta if i == 20 else 0.0)
        rows.append((token, whole, top))
    return rows


def bounded_rows(count=288, clipped=(), cheaper=(), cheaper_amount=0.01, delta=0.0, target_top=False, swap_last=False):
    """a valid .lgr whose top 64 hold 0.999 of the mass: the 64th entry is 0.007389, the mass left 0.001, so a clipped target's cost is at least 2 nat above the cutoff"""
    p64 = 0.001 * math.exp(2)
    first = (0.999 - p64) / 63
    top = [(100 + k, math.log(first)) for k in range(63)]
    top.append((7, math.log(p64)) if target_top else (163, math.log(p64)))
    if swap_last:
        top[-1], top[-2] = top[-2], top[-1]
    rows = []
    for i in range(count):
        token = 7 if i in clipped else 100
        whole = -(cheaper_amount if i in cheaper else 0.0) + (delta if i == 20 else 0.0)
        rows.append((token, whole, top))
    return rows
