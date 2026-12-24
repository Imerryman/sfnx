"""mixed.py's judge, fed with answers of which each breaks the rule in one way.

    python -m pytest -q serve/ds41/test_mixed.py"""
import copy
import http.server
import importlib.util
import json
import threading
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("mixed", Path(__file__).with_name("mixed.py"))
mixed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mixed)
ASKS = mixed.plan()
LEFT = ("place 0.1", "place 1.4")


def answer(a, alone):
    """What a model would say to it, cut where its length or its client ends it."""
    said = {"thinks": "[thinking] ", "tool": "[call 0] write_note "}.get(a["kind"], "") + "".join(f"{i}. {a['word']}: a fact about {i}.\n" for i in range(1, 41))[:a["most"] * 4]
    whole, leave = alone or a["leave"] is None and a["id"] not in LEFT, 90 if a["leave"] is None else a["leave"]
    return dict({k: a[k] for k in ("id", "kind", "word", "most")}, said=said if whole else said[:leave], whole=whole, cached=0 if whole else None, n=a["most"] if whole else None, error=None,
                prompt=3000 if a["kind"] == "long prompt" else 400 if a["kind"] == "tool" else 80, first=1.0)


def good():
    drafts = {lane: [2400, 1920 + lane, 600, 540 + lane % 2] for lane in range(6)}
    row = lambda i, held, more="": dict(id=i, kind="lanes, RingLog", word="", most=260, said="class RingLog: ..." + more, whole=True, cached=held, n=260, error=None)
    return dict(solo=[answer(a, True) for a in ASKS], mix=[answer(a, False) for a in ASKS],
                lanes=dict(all=[row(f"lane {i}", 0) for i in range(6)], all_drafts=drafts, alone=[(row(f"alone {i}.0", 0, " and on"), {i: drafts[i]}) for i in range(6)]),
                waits=[dict(id=f"place {k} waits", left=LEFT[k], waited=True) for k in range(2)])


def judge(d):
    lines, ok = mixed.judge(d["solo"], d["mix"], d["lanes"], d["waits"], ASKS)
    return ok, lines[-1]


def test_the_plan():
    kinds = [a["kind"] for a in ASKS]
    assert len(ASKS) == 124 and {a["client"] for a in ASKS if a["part"] == "mix"} == set(range(8)) and len({a["word"] for a in ASKS}) == len({a["id"] for a in ASKS}) == 124
    assert min(kinds.count(k) for k in ("whole", "stream", "one", "cut", "leaves", "leaves at once", "long prompt", "thinks", "tool")) >= 5, kinds
    assert [a["kind"] for a in ASKS if a["client"] in (0, 1)].count("stream") >= 6
    assert [a["id"] for a in ASKS if a["part"] == "place" and a["most"] == 1] == ["place 0 waits", "place 1 waits"]
    assert ASKS == mixed.plan()
    # what is held against the answer alone is read in one piece, whoever is there (FNX_DS41_BULK_BESIDE_FROM=256); a token is three characters at least here
    assert max(len(a["text"]) for a in ASKS if a["kind"] != "long prompt") < 3 * mixed.BESIDE
    assert json.loads((Path(__file__).parents[1] / "sfnx-ds41-8card.json").read_text())["env"]["FNX_DS41_BULK_BESIDE_FROM"] == str(mixed.BESIDE)


def test_all_as_it_should_be():
    assert judge(good()) == (True, "ALL AS THE RULE WANTS IT")
    d = good()      # read in other pieces, and another word somewhere: allowed for a long prompt, and for a lane that is a copy of another
    for kind in ("long prompt", "thinks", "tool"): first(d["mix"], kind)["said"] += " or so"
    for r in d["lanes"]["all"][1:]: r.update(cached=80, said="class RingLog(list): ...")
    d["lanes"]["all"].append(dict(d["lanes"]["all"][0], kind="lanes, Stack", said="class Stack: ......"))       # (another prompt has another answer)
    d["lanes"]["alone"].append((dict(d["lanes"]["alone"][0][0]), {0: [9, 9, 9, 9], 1: [9, 9, 9, 9]}))          # (a try in which one of the others had not gone yet)
    assert judge(d) == (True, "ALL AS THE RULE WANTS IT")


def first(rows, *kinds): return next(r for r in rows if r["kind"] in kinds)


def a_foreign_word(d): r = first(d["mix"], "leaves"); r["said"] += ASKS[0]["word"] if r["word"] != ASKS[0]["word"] else ASKS[1]["word"]
def a_foreign_word_in_a_long_prompt(d): r = first(d["mix"], "long prompt"); r["said"] += ASKS[0]["word"]
def a_foreign_word_in_the_thinking(d): r = first(d["mix"], "thinks"); r["said"] = r["said"].replace("[thinking] ", f"[thinking] {ASKS[3]['word']}, ")
def a_foreign_word_in_a_tool_call(d): r = first(d["mix"], "tool"); r["said"] = r["said"].replace("write_note ", f'write_note {{"title": "{ASKS[3]["word"]}"}}')
def a_word_where_nobody_has_one(d): d["lanes"]["all"][2]["said"] += ASKS[3]["word"]; d["lanes"]["all"][2]["cached"] = 1
def a_foreign_word_alone(d): first(d["solo"], "long prompt")["said"] += ASKS[0]["word"]
def one_did_not_have_to_wait(d): d["waits"][1]["waited"] = False
def nobody_waited(d): d["waits"].clear()
def the_long_one_ended_by_itself(d): next(r for r in d["mix"] if r["id"] == LEFT[0])["whole"] = True
def the_one_that_waited_has_another_word(d): next(r for r in d["mix"] if r["id"] == "place 1 waits")["said"] = "2"
def hardly_anything_can_be_compared(d):
    for r in d["solo"][:60]: r["prompt"] = 300
def another_answer(d): first(d["mix"], "whole")["said"] += "."
def another_beginning(d): r = first(d["mix"], "leaves"); r["said"] = "x" + r["said"][1:]
def another_single_token(d): first(d["mix"], "one")["said"] = "2"
def it_goes_on(d): first(d["mix"], "stream")["n"] += 5
def an_error(d): first(d["mix"], "cut")["error"] = "RuntimeError('HTTP 500')"
def one_is_missing(d): d["mix"].pop()
def its_word_is_missing(d):
    for part in ("solo", "mix"): r = first(d[part], "stream"); r["said"] = r["said"].replace(r["word"], "the word")
def another_answer_in_one_lane(d): d["lanes"]["all"][3]["said"] += "!"
def another_answer_in_a_lane_alone(d): r = d["lanes"]["alone"][5][0]; r["said"] = "C" + r["said"][1:]
def a_lane_without_its_drafts(d): d["lanes"]["alone"][2] = (d["lanes"]["alone"][2][0], {2: [2400, 750, 600, 270]})
def a_lane_that_guesses_worse_beside_others(d): d["lanes"]["all_drafts"][4] = [2400, 1800, 600, 520]
def too_few_windows(d): d["lanes"]["all_drafts"][4] = [240, 192, 60, 54]
def a_lane_that_was_never_alone(d): d["lanes"]["alone"][1] = (d["lanes"]["alone"][1][0], {1: [9, 9, 9, 9], 2: [9, 9, 9, 9]})
def a_lane_not_asked(d): d["lanes"]["alone"].pop()


@pytest.mark.parametrize("spoil", [a_foreign_word, a_foreign_word_in_a_long_prompt, a_foreign_word_in_the_thinking, a_foreign_word_in_a_tool_call, a_word_where_nobody_has_one,
                                   a_foreign_word_alone, one_did_not_have_to_wait, nobody_waited, the_long_one_ended_by_itself, the_one_that_waited_has_another_word, hardly_anything_can_be_compared, another_answer, another_beginning, another_single_token, it_goes_on, an_error, one_is_missing, its_word_is_missing,
                                   another_answer_in_one_lane, another_answer_in_a_lane_alone, a_lane_without_its_drafts, a_lane_that_guesses_worse_beside_others, a_lane_that_was_never_alone, too_few_windows,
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


def test_all_that_comes_out_is_looked_at():
    """Thinking, answer and tool calls, in their order; and where the client leaves."""
    pieces = [dict(role="assistant"), dict(reasoning_content="so TEAL-1000"), dict(reasoning_content=" it is"), dict(content="Yes."), dict(content=" TWITE-2000"),
              dict(tool_calls=[dict(index=0, id="a", function=dict(name="write_note", arguments=""))]), dict(tool_calls=[dict(index=0, function=dict(arguments='{"title": '))]),
              dict(tool_calls=[dict(index=0, function=dict(arguments='"KNOT-3000"}'))]), dict(tool_calls=[dict(index=1, id="b", function=dict(name="write_note", arguments="{}"))])]
    asked = []

    class Says(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            asked.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()
            for d in pieces: self.wfile.write(b"data: " + json.dumps(dict(choices=[dict(delta=d, finish_reason=None)])).encode() + b"\n\n")
            self.wfile.write(b"data: " + json.dumps(dict(choices=[], usage=dict(completion_tokens=9, prompt_tokens=70, prompt_tokens_details=dict(cached_tokens=5)))).encode() + b"\n\ndata: [DONE]\n\n")

        def log_message(self, *a): pass
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Says)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    a = dict(id="x", kind="tool", word="TEAL-1000", text="?", most=50, tools=mixed.NOTE, effort="low")
    begun = []
    try:
        row = mixed.ask(server.server_port, a, begun=lambda: begun.append(1))
        cut = mixed.ask(server.server_port, dict(a, leave=30))
        plain = mixed.ask(server.server_port, dict(a, tools=None, effort="none"))
    finally:
        server.shutdown()
        server.server_close()
    assert row["said"] == '[thinking] so TEAL-1000 it is[answer] Yes. TWITE-2000[call 0] write_note {"title": "KNOT-3000"}[call 1] write_note {}', row
    assert (row["whole"], row["n"], row["prompt"], row["cached"], row["error"], len(begun)) == (True, 9, 70, 5, None, 1)
    assert not cut["whole"] and row["said"].startswith(cut["said"]) and len(cut["said"]) >= 30
    assert (asked[0]["tools"], asked[0]["reasoning_effort"], "tools" in asked[2], asked[2]["reasoning_effort"], plain["whole"]) == (mixed.NOTE, "low", False, "none", True)
