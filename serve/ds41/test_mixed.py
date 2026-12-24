"""mixed.py's judge, fed with answers of which each breaks the rule in one way.

    python -m pytest -q serve/ds41/test_mixed.py"""
import copy
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("mixed", Path(__file__).with_name("mixed.py"))
mixed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mixed)
ASKS = mixed.plan()


def answer(a, alone):
    """What a model would say to it, cut where its length or its client ends it."""
    said = "".join(f"{i}. {a['word']}: a fact about {i}.\n" for i in range(1, 41))[:a["most"] * 4]
    whole = alone or a["leave"] is None
    return dict({k: a[k] for k in ("id", "kind", "word", "most")}, said=said if whole else said[:a["leave"]], whole=whole, cached=0 if whole else None, n=a["most"] if whole else None, error=None)


def good():
    drafts = {lane: [800, 640 + lane, 200, 180 + lane % 2] for lane in range(6)}
    row = lambda i, held: dict(id=i, kind="lanes", word="", most=260, said="class RingLog: ...", whole=True, cached=held, n=260, error=None)
    return dict(solo=[answer(a, True) for a in ASKS], mix=[answer(a, False) for a in ASKS],
                lanes=dict(all=[row(f"lane {i}", 0) for i in range(6)], all_drafts=drafts, alone=[(row(f"alone {i}", 0), {i: drafts[i]}) for i in range(6)]))


def judge(d):
    lines, ok = mixed.judge(d["solo"], d["mix"], d["lanes"], ASKS)
    return ok, lines[-1]


def test_the_plan():
    kinds = [a["kind"] for a in ASKS]
    assert len(ASKS) == 96 and {a["client"] for a in ASKS} == set(range(8)) and len({a["word"] for a in ASKS}) == 96
    assert min(kinds.count(k) for k in ("whole", "stream", "one", "cut", "leaves", "leaves at once", "long prompt")) >= 3, kinds
    assert [a["kind"] for a in ASKS if a["client"] < 2].count("stream") >= 6
    assert ASKS == mixed.plan()
    # what is held against the answer alone is read in one piece, whoever is there (FNX_DS41_BULK_BESIDE_FROM=256); a token is three characters at least here
    assert max(len(a["text"]) for a in ASKS if a["kind"] != "long prompt") < 3 * 256


def test_all_as_it_should_be():
    assert judge(good()) == (True, "ALL AS THE RULE WANTS IT")
    d = good()      # read in other pieces, and another word somewhere: allowed for a long prompt, and for a lane that is a copy of another
    next(r for r in d["mix"] if r["kind"] == "long prompt")["said"] += " or so"
    for r in d["lanes"]["all"][1:]: r.update(cached=80, said="class RingLog(list): ...")
    assert judge(d) == (True, "ALL AS THE RULE WANTS IT")


def first(rows, *kinds): return next(r for r in rows if r["kind"] in kinds)


def a_foreign_word(d): r = first(d["mix"], "leaves"); r["said"] += ASKS[0]["word"] if r["word"] != ASKS[0]["word"] else ASKS[1]["word"]
def a_foreign_word_in_a_long_prompt(d): r = first(d["mix"], "long prompt"); r["said"] += ASKS[0]["word"]
def another_answer(d): first(d["mix"], "whole")["said"] += "."
def another_beginning(d): r = first(d["mix"], "leaves"); r["said"] = "x" + r["said"][1:]
def another_single_token(d): first(d["mix"], "one")["said"] = "2"
def it_goes_on(d): first(d["mix"], "stream")["n"] += 5
def an_error(d): first(d["mix"], "cut")["error"] = "RuntimeError('HTTP 500')"
def one_is_missing(d): d["mix"].pop()
def its_word_is_missing(d):
    for part in ("solo", "mix"): r = first(d[part], "stream"); r["said"] = r["said"].replace(r["word"], "the word")
def another_answer_in_one_lane(d): d["lanes"]["all"][3]["said"] += "!"
def another_answer_in_a_lane_alone(d): d["lanes"]["alone"][5][0]["said"] += "!"
def a_lane_without_its_drafts(d): d["lanes"]["alone"][2] = (d["lanes"]["alone"][2][0], {2: [800, 250, 200, 90]})
def a_lane_that_guesses_worse_beside_others(d): d["lanes"]["all_drafts"][4] = [800, 600, 200, 170]
def a_lane_that_was_never_alone(d): d["lanes"]["alone"][1] = (d["lanes"]["alone"][1][0], {1: [9, 9, 9, 9], 2: [9, 9, 9, 9]})
def a_lane_not_asked(d): d["lanes"]["alone"].pop()


@pytest.mark.parametrize("spoil", [a_foreign_word, a_foreign_word_in_a_long_prompt, another_answer, another_beginning, another_single_token, it_goes_on, an_error, one_is_missing, its_word_is_missing,
                                   another_answer_in_one_lane, another_answer_in_a_lane_alone, a_lane_without_its_drafts, a_lane_that_guesses_worse_beside_others, a_lane_that_was_never_alone,
                                   a_lane_not_asked], ids=lambda f: f.__name__)
def test_what_breaks_the_rule(spoil):
    d = copy.deepcopy(good())
    spoil(d)
    ok, line = judge(d)
    assert not ok and line.startswith("NOT AS THE RULE WANTS IT: "), line


def test_drafts_are_the_drafters_own():
    log = ("batch acceptance: lane 3 source block offered 5 accepted 2 tokens 3\nbatch acceptance: lane 3 source lookup offered 9 accepted 9 tokens 10\n"
           "batch acceptance: lane 3 source block offered 0 accepted 0 tokens 1\nbatch acceptance: lane 0 source block offered 1 accepted 0 tokens 1\n")
    assert mixed.drafts(log) == {3: [5, 2, 1, 1], 0: [1, 0, 1, 0]}
