"""lane_time.py: which prices stay in daily use, by the rule that was written down before the run"""
import copy

from lane_time import judge, table

SIZES = {300: 800, 600: 1500, 900: 1800, 1100: 2100, 1500: 2400, 2000: 2700}
LOG = [f"sfnx: slot {i} done: 3000 tokens in 80000 ms (length), 2 slots decoding, drafts 2000 of 2400; graph captures so far 0" for i in range(3)]


def rows(new_reads=lambda n: 1.0, new_writers=1.0, silence=400, shift=(0, 0, 0, 0, 0, 0, 0, 0)):
    out = []
    for name, s in zip(("old", "new", "new", "old", "new", "old", "old", "new"), shift):
        k, w = (new_reads, new_writers) if name == "new" else (lambda n: 1.0, 1.0)
        out.append(dict(phase=name, part="daily", s=82 * w * (1 + s), words=[3000, 3250, 2750], writers_s=[80 * w * (1 + s), 82 * w * (1 + s), 78 * w * (1 + s)], silence_ms=silence if name == "new" else 300,
                        reads={str(n): [t * k(n) * (1 + .01 * i) for i in range(5)] for n, t in SIZES.items()}))
    return out


def test_the_same_times_leave_the_new_prices_in():
    lines, stays = judge(rows(), LOG, "old", "new")
    assert stays is True, lines


def test_sooner_prompts_leave_them_in_and_are_said():
    lines, stays = judge(rows(lambda n: .91 if n > 1024 else 1), LOG, "old", "new")
    assert stays is True and any("more than 1,024 tokens comes -9.00% later" in x for x in lines), lines


def test_longer_prompts_that_come_later_put_the_old_ones_in():
    lines, stays = judge(rows(lambda n: 1.03 if n > 1024 else 1), LOG, "old", "new")
    assert stays is False and sum(x.startswith("NOT") for x in lines) == 1, lines


def test_so_do_short_ones():
    lines, stays = judge(rows(lambda n: 1.03 if n <= 1024 else .95), LOG, "old", "new")
    assert stays is False and any(x.startswith("NOT") and "up to 1,024" in x for x in lines), lines


def test_slower_writers_put_the_old_ones_in():
    assert judge(rows(new_writers=1.015), LOG, "old", "new")[1] is False
    assert judge(rows(new_writers=1.005), LOG, "old", "new")[1] is True


def test_a_long_silence_puts_the_old_ones_in():
    assert judge(rows(silence=1001), LOG, "old", "new")[1] is False


def test_phases_that_lie_far_apart_put_the_old_ones_in():
    lines, stays = judge(rows(shift=(0, .04, 0, .04, 0, 0, 0, 0)), LOG, "old", "new")
    assert stays is False and any(x.startswith("NOT") and "apart" in x for x in lines), lines


def test_writers_in_a_loop_are_nothing_to_judge():
    loop = [x.replace("drafts 2000 of 2400", "drafts 2490 of 2520") for x in LOG]
    lines, stays = judge(rows(), loop, "old", "new")
    assert stays is None and "NOT  the writers: 5.88 words a window" in lines[0], lines
    assert judge(rows(), [], "old", "new")[1] is None


def test_other_work_or_a_missing_phase_is_nothing_to_judge():
    r = rows()
    assert judge(r[:-1], LOG, "old", "new")[1] is None
    r = copy.deepcopy(r)
    r[1]["words"][0] = 3250
    assert judge(r, LOG, "old", "new")[1] is None
    r = rows()
    r[2]["reads"]["600"].pop()
    assert judge(r, LOG, "old", "new")[1] is None


def test_the_table_holds_every_setting_to_the_base():
    said = table(rows(lambda n: 1.1, 1.02), "old")
    assert len(said) == 2 and "new: the streams' time" in said[1] and "first words +10.00%" in said[1] and "the writers' part +2.00%" in said[1], said
