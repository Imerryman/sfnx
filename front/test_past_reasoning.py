"""front/test_past_reasoning.py - an earlier reply's reasoning on its way back into the prompt: every name a client gives it, for every model
this server knows and both writers of DeepSeek's prompt, over real requests (mock engine, no GPU).

    python -m pytest -q front/test_past_reasoning.py
"""
from __future__ import annotations

import base64
import contextlib
import functools
import io
import json
import random
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from front.frontend import ChatTemplate, anthropic_to_messages, openai_to_messages
from front.past_reasoning import SIGNATURE, client_name
from front.server import ByteTokenizer, MockEngine, Service, load_tokenizer, main, serve

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "data/tokenizer-ds41"
TEMPLATES = {"deepseek": PACK, "deepseek, written": PACK, "flash-next": ROOT / "front", "35b": ROOT / "data/tokenizer-35b",
             "nano": ROOT / "data/tokenizer-nano"}
FN = {"name": "f", "description": "It.", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}
CHAT, MESSAGES, RESPONSES = "/v1/chat/completions", "/v1/messages", "/v1/responses"
TOOLS = {CHAT: [{"type": "function", "function": FN}], RESPONSES: [{"type": "function", **FN}],
         MESSAGES: [{"name": "f", "description": "It.", "input_schema": FN["parameters"]}]}
ASKED = {"role": "user", "content": "asked"}
OURS = "strata.r1:" + base64.b64encode(b'{"text": "WHY"}').decode()      # a reply's reasoning as /v1/responses hands it out to be sent back
CALLS = [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}]
RESULT = {"role": "tool", "tool_call_id": "c1", "content": "done"}


@functools.cache
def tokenizer(model):
    return load_tokenizer(PACK) if model.startswith("deepseek") else ByteTokenizer()


class Front:
    """One model's front end on a port: what a request puts into the prompt, and what the server says about it."""

    def __init__(self, model):
        tok, end = tokenizer(model), "<｜end▁of▁sentence｜>" if model.startswith("deepseek") else "<|im_end|>"
        self.engine, self.end = MockEngine(tok, "ok", end_token=end), tok.encode(end, parse_special=True)
        with mock.patch.dict("os.environ", FNX_DS41_PROMPT_KEPT="1" if model == "deepseek, written" else "0"):
            self.svc = Service(self.engine, tok, ChatTemplate(TEMPLATES[model] / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)

    def post(self, path, body, agent="tester/1.0"):
        """-> (status, the reply's body, what the server said)"""
        body = {"model": "m", "max_output_tokens" if path == RESPONSES else "max_tokens": 50, **body}
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "User-Agent": agent})
        self.engine.last_prompt, said = [], io.StringIO()
        with contextlib.redirect_stdout(said):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    status, raw = r.status, r.read()
            except urllib.error.HTTPError as e:
                with e:
                    status, raw = e.code, e.read()
        return status, raw.decode(), said.getvalue()

    def play(self, *scripts):
        """What the model writes next (the last one again after that)."""
        self.engine.scripts = [self.engine.tok.encode(x, parse_special=True) + self.end for x in scripts]
        self.engine.script, self.engine.turns, self.engine.delay = self.engine.scripts[0], 0, 0.0

    def prompt(self, path, turns, tools=True, **more):
        """The ids of the prompt these messages (or input items) make."""
        status, raw, _ = self.post(path, {"input" if path == RESPONSES else "messages": turns,
                                          **({"tools": TOOLS[path]} if tools else {}), **more})
        if status != 200:
            raise AssertionError(f"HTTP {status}: {raw}")
        return self.engine.last_prompt

    def text(self, *a, **k):
        return self.engine.tok.decode(self.prompt(*a, **k))


def sent_back(path, raw):
    """A streamed reply as a client keeps it, that is, the turn it sends with its next request: whatever came."""
    events = [json.loads(line[5:]) for line in raw.splitlines() if line.startswith("data:") and "[DONE]" not in line]
    if path == RESPONSES:
        return [e["item"] for e in events if e["type"] == "response.output_item.done"]
    if path == CHAT:
        turn = {"role": "assistant", "content": ""}
        for d in (e["choices"][0]["delta"] for e in events):
            for k in ("content", "reasoning_content"):
                if d.get(k):
                    turn[k] = turn.get(k, "") + d[k]
            for c in d.get("tool_calls") or []:
                calls = turn.setdefault("tool_calls", [])
                if c.get("id"):
                    calls.append({"id": c["id"], "type": "function", "function": {"name": "", "arguments": ""}})
                for k, v in c["function"].items():
                    calls[c["index"]]["function"][k] += v
        return [turn]
    blocks, args = [], {}
    for e in events:
        if e["type"] == "content_block_start":
            blocks.append(dict(e["content_block"]))
        elif e["type"] == "content_block_delta":
            for k, v in e["delta"].items():
                if k == "partial_json":
                    args[e["index"]] = args.get(e["index"], "") + v
                elif k != "type":
                    blocks[-1][k] += v
    return [{"role": "assistant", "content": [{**b, "input": json.loads(args.get(i) or "{}")} if b["type"] == "tool_use" else b
                                              for i, b in enumerate(blocks)]}]


class EveryModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fronts = {model: Front(model) for model in TEMPLATES}

    @classmethod
    def tearDownClass(cls):
        for f in cls.fronts.values():
            f.httpd.shutdown()
            f.httpd.server_close()

    def each(self):
        for model, front in self.fronts.items():
            with self.subTest(model=model):
                yield front


class Names(EveryModel):
    """A client that names the field itself, or brings a conversation begun at another server, loses nothing."""

    def chat(self, front, **fields):
        return front.prompt(CHAT, [ASKED, {"role": "assistant", "content": "Said.", "tool_calls": CALLS, **fields}, RESULT])

    def test_every_name_gives_the_prompt_reasoning_content_gives(self):
        text = "WHY one, WHY two"
        forms = [{"reasoning": text}, {"reasoning_text": text}, {"thinking": text},
                 {"reasoning_details": [{"type": "reasoning.text", "text": "WHY one, ", "index": 0}, {"type": "reasoning.text", "text": "WHY two", "signature": "x"}]},
                 {"reasoning_details": [{"type": "reasoning.encrypted", "data": "gAAA"}, {"type": "reasoning.text", "text": text}]},
                 {"thinking_blocks": [{"type": "thinking", "thinking": text, "signature": "x"}]},
                 {"reasoning_content": [{"type": "text", "text": "WHY one, "}, {"type": "text", "text": "WHY two"}]},
                 {"content": [{"type": "thinking", "thinking": text}, {"type": "text", "text": "Said."}]},
                 {"content": [{"type": "thinking", "thinking": [{"type": "text", "text": text}]}, {"type": "text", "text": "Said."}]},
                 {"content": [{"type": "reasoning", "text": text}, {"type": "text", "text": "Said."}]}]
        for front in self.each():
            want = self.chat(front, reasoning_content=text)
            self.assertEqual(front.engine.tok.decode(want).count("WHY"), 2)
            for fields in forms:
                with self.subTest(fields=fields):
                    self.assertEqual(self.chat(front, **fields), want)

    def test_the_first_with_text_is_it_and_an_empty_one_hides_none(self):
        for front in self.each():
            want = self.chat(front, reasoning_content="WHY")
            for fields in ({"reasoning_content": "", "reasoning": "WHY"}, {"reasoning_content": None, "reasoning_details": [{"type": "reasoning.text", "text": "WHY"}]},
                           {"reasoning_content": "WHY", "reasoning": "WHY", "reasoning_details": [{"type": "reasoning.text", "text": "WHY"}]},
                           {"reasoning_content": "\n", "reasoning": "WHY"}, {"reasoning_content": " ", "reasoning_details": [{"type": "reasoning.text", "text": "WHY"}]},
                           {"reasoning_details": [{"type": "reasoning.text", "text": "\n"}], "thinking_blocks": [{"type": "thinking", "thinking": "WHY"}]}):
                with self.subTest(fields=fields):
                    self.assertEqual(self.chat(front, **fields), want)
            item = {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "\n"}], "encrypted_content": OURS}
            self.assertEqual(front.text(RESPONSES, [ASKED, item, {"role": "assistant", "content": "Said."}, ASKED]),
                             front.text(CHAT, [ASKED, {"role": "assistant", "content": "Said.", "reasoning_content": "WHY"}, ASKED]))

    def test_blanks_stay_where_there_is_nothing_else(self):
        """The model wrote them: without them the prompt would part from what the engine holds."""
        for model in ("deepseek", "deepseek, written"):
            front = self.fronts[model]
            for fields in ({"reasoning_content": "\n"}, {"reasoning_content": "", "reasoning": "\n"}, {"reasoning": "\n", "reasoning_details": [{"type": "reasoning.encrypted", "data": "x"}]}):
                with self.subTest(model=model, fields=fields):
                    self.assertIn("<｜Assistant｜><think>\n</think>Said.", front.engine.tok.decode(self.chat(front, **fields)))
            self.assertIn("<think>\n</think>Said.", front.text(RESPONSES, [ASKED, SplitReply.thought("\n"), {"role": "assistant", "content": "Said."}, ASKED]))

    def test_a_reasoning_item_whose_content_is_a_string(self):
        call = {"type": "function_call", "call_id": "c1", "name": "f", "arguments": '{"a": 1}'}
        out = {"type": "function_call_output", "call_id": "c1", "output": "done"}
        for front in self.each():
            want = front.prompt(RESPONSES, [ASKED, {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "WHY"}]}, call, out])
            self.assertIn("WHY", front.engine.tok.decode(want))
            self.assertEqual(front.prompt(RESPONSES, [ASKED, {"type": "reasoning", "summary": [], "content": "WHY"}, call, out]), want)


class Roles(EveryModel):
    """Only a reply has reasoning, and its reasoning is never its text."""

    def test_nobody_elses_message_gets_any(self):
        thinks, wants = {"type": "thinking", "thinking": "WHY", "signature": ""}, {"type": "text", "text": "asked"}
        said = {"role": "assistant", "content": "Said."}
        result = {"type": "tool_result", "tool_use_id": "c1", "content": [thinks, {"type": "text", "text": "done"}]}
        call = {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "f", "input": {"a": 1}}]}
        for front in self.each():
            plain = front.prompt(MESSAGES, [ASKED, said, ASKED])
            cases = [(MESSAGES, [{"role": "user", "content": [thinks, wants]}, said, ASKED]), (MESSAGES, [ASKED, said, {"role": "user", "content": [wants, thinks, {"type": "redacted_thinking", "data": "WHY"}]}]),
                     *((CHAT, [{**ASKED, name: "WHY"}, said, ASKED]) for name in ("reasoning_content", "reasoning", "thinking")),
                     (CHAT, [{**ASKED, "reasoning_details": [{"type": "reasoning.text", "text": "WHY"}]}, said, ASKED]), (CHAT, [{"role": "user", "content": [thinks, wants]}, said, ASKED])]
            for path, turns in cases:
                with self.subTest(turns=turns):
                    self.assertEqual(front.prompt(path, turns), plain)
                    self.assertEqual(front.svc.request_records()[0]["past_reasoning"], {"replies": 1, "came": 0, "written": 0, "ours_without": 0})
            self.assertNotIn("WHY", front.text(MESSAGES, [ASKED, call, {"role": "user", "content": [result]}]))
            self.assertNotIn("WHY", front.text(CHAT, [ASKED, {"role": "assistant", "content": "", "tool_calls": CALLS}, {**RESULT, "reasoning_content": "WHY"}]))
        messages, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": [thinks, wants]}, {"role": "user", "content": [thinks]}]})
        self.assertEqual(messages, [{"role": "user", "content": "asked"}])       # (not even beside its text, where a template could find it)

    def test_a_replys_reasoning_part_on_responses_is_reasoning(self):
        part, text = {"type": "reasoning_text", "text": "WHY"}, {"type": "output_text", "text": "Said."}
        for front in self.each():
            want = front.prompt(RESPONSES, [ASKED, SplitReply.thought("WHY"), {"role": "assistant", "content": [text]}, ASKED])
            self.assertIn("WHY", front.engine.tok.decode(want))
            for content in ([part, text], [text, part]):
                with self.subTest(content=content):
                    self.assertEqual(front.prompt(RESPONSES, [ASKED, {"type": "message", "role": "assistant", "content": content}, ASKED]), want)

    def test_on_responses_nobody_else_may_send_one(self):
        part = {"type": "reasoning_text", "text": "WHY"}
        call = {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"}
        for items, param in (([{"role": "user", "content": [part]}], "input[0].content[0].type"), ([{"role": "developer", "content": [part]}, ASKED], "input[0].content[0].type"),
                             ([ASKED, call, {"type": "function_call_output", "call_id": "c1", "output": [part]}], "input[2].output[0].type")):
            with self.subTest(items=items):
                status, raw, _ = self.fronts["deepseek"].post(RESPONSES, {"input": items})
                self.assertEqual(status, 400)
                self.assertEqual(json.loads(raw)["error"]["param"], param)


class CutWhileThinking(EveryModel):
    """A reply that was cut or stopped before its answer is a turn with reasoning and nothing else.  It stays for DeepSeek, whose own encoder
    writes it; for a Qwen it is an example of saying nothing, and goes (#843, front/test_frontend.py)."""

    def test_it_stays_in_deepseeks_prompt_and_goes_from_the_others(self):
        for model, front in self.fronts.items():
            go = {"role": "user", "content": "go on"}
            for path, turn in ((CHAT, {"role": "assistant", "content": "", "reasoning_content": "WHY"}), (CHAT, {"role": "assistant", "content": None, "reasoning_content": "WHY"}),
                               (MESSAGES, {"role": "assistant", "content": [{"type": "thinking", "thinking": "WHY", "signature": ""}]}), (RESPONSES, SplitReply.thought("WHY"))):
                with self.subTest(model=model, turn=turn):
                    ids = front.prompt(path, [ASKED, turn, go])
                    record = front.svc.request_records()[0]
                    if model.startswith("deepseek"):
                        self.assertIn("<｜User｜>asked<｜Assistant｜><think>WHY</think><｜end▁of▁sentence｜><｜User｜>go on", front.engine.tok.decode(ids))
                    else:
                        self.assertEqual(ids, front.prompt(path, [ASKED, go]))
                    self.assertEqual((record["past_reasoning"]["came"], record["past_reasoning"]["written"]), (1, int(model.startswith("deepseek"))))

    def test_of_several_in_a_row_the_last_stays(self):
        """A history that shows it again and again teaches it (#843): the guard for DeepSeek, which keeps one."""
        def cut(n):
            return {"role": "assistant", "content": "", "reasoning_content": f"WHY{n}!"}
        same, said = {"role": "user", "content": "do it"}, {"role": "assistant", "content": "Said."}
        ran = [{"role": "assistant", "content": "", "tool_calls": CALLS}, RESULT]
        cases = (([same, cut(1), same], [1]), ([same, cut(1), same, cut(2), same], [2]), ([same, cut(1), same, cut(2), same, cut(3), same], [3]),
                 ([same, cut(1), {"role": "user", "content": "go on"}, cut(2), ASKED], [2]), ([same, cut(1), cut(2), same], [2]),
                 ([same, cut(1), same, said, same, cut(2), same], [1, 2]), ([same, cut(1), same, *ran, cut(2), same], [1, 2]),
                 ([same, cut(1), same, {"role": "assistant", "content": ""}, same], [1]))
        for model in ("deepseek", "deepseek, written"):
            for turns, stay in cases:
                with self.subTest(model=model, stay=stay, turns=len(turns)):
                    text = self.fronts[model].text(CHAT, turns)
                    self.assertEqual([n for n in (1, 2, 3) if f"WHY{n}!" in text], stay)
                    self.assertEqual(text.count("<｜Assistant｜>"), len(stay) + 1 + (said in turns) + (CALLS == turns[3].get("tool_calls") if len(turns) > 3 else 0))
                    self.assertEqual(self.fronts[model].svc.request_records()[0]["past_reasoning"]["written"], len(stay))

    def test_deepseeks_is_what_its_own_encoder_writes(self):
        # encoding.py's encode_messages, with a tool declared and without one (its drop_thinking)
        for model in ("deepseek", "deepseek, written"):
            front, turns = self.fronts[model], [ASKED, {"role": "assistant", "content": "", "reasoning_content": "WHY"}, {"role": "user", "content": "go on"}]
            with self.subTest(model=model):
                self.assertTrue(front.text(CHAT, turns).endswith("<｜User｜>asked<｜Assistant｜><think>WHY</think><｜end▁of▁sentence｜><｜User｜>go on<｜Assistant｜><think>"))
                self.assertTrue(front.text(CHAT, turns, tools=False).endswith(
                    "<｜User｜>asked<｜Assistant｜></think><｜end▁of▁sentence｜><｜User｜>go on<｜Assistant｜><think>"))

    def test_an_empty_turn_still_goes(self):
        for front in self.each():
            want = front.prompt(CHAT, [ASKED, {"role": "user", "content": "go on"}])
            for turn in ({"role": "assistant", "content": ""}, {"role": "assistant", "content": []}, {"role": "assistant", "content": " ", "reasoning_content": "\n"}, {"role": "assistant", "content": None, "reasoning": ""}):
                with self.subTest(turn=turn):
                    self.assertEqual(front.prompt(CHAT, [ASKED, turn, {"role": "user", "content": "go on"}]), want)

    def test_the_next_prompt_goes_on_where_the_engine_stopped(self):
        """Cut by its most tokens, and stopped by a client that leaves: what the engine holds of the reply is in the next prompt, id for id."""
        thought = "First the file, then its tests, then the caller of both of them, one after another."
        for model in ("deepseek", "deepseek, written"):
            front = self.fronts[model]
            for path in (CHAT, MESSAGES, RESPONSES):
                for how in ("cut", "left") if path != RESPONSES else ("cut",):   # (an item that never ended is none)
                    with self.subTest(model=model, path=path, how=how):
                        front.play(thought + "</think>Done.")
                        if how == "cut":
                            most, asks = ("max_output_tokens", "input") if path == RESPONSES else ("max_tokens", "messages")
                            _, raw, _ = front.post(path, {asks: [ASKED], "tools": TOOLS[path], "stream": True, most: 9})
                        else:
                            front.engine.delay = 0.02
                            raw = self.leave_after(front, path, 7)
                        asked, turn = list(front.engine.last_prompt), sent_back(path, raw)
                        shown = json.dumps(turn)
                        self.assertIn("First the file", shown)
                        self.assertNotIn("Done", shown)
                        front.play("ok")
                        after = front.prompt(path, [ASKED, *turn, {"role": "user", "content": "go on"}])
                        kept = turn[0].get("reasoning_content") or turn[0]["content"][0].get("thinking") or turn[0]["content"][0]["text"]
                        held = asked + front.engine.tok.encode(kept)
                        self.assertEqual(after[:len(held)], held)

    @staticmethod
    def leave_after(front, path, pieces):
        """The first `pieces` of a stream's reasoning, then the client hangs up."""
        body = json.dumps({"model": "m", "messages": [ASKED], "tools": TOOLS[path], "stream": True, "max_tokens": 400}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{front.httpd.server_address[1]}{path}", body, {"Content-Type": "application/json"})
        lines = []
        with contextlib.redirect_stdout(io.StringIO()), urllib.request.urlopen(req, timeout=60) as r:
            while sum('"reasoning_content"' in x or "thinking_delta" in x for x in lines) < pieces:
                lines.append(r.readline().decode())
        return "".join(lines)


class SplitReply(EveryModel):
    """/v1/responses gives a reply as items, and a conversation begun with another model may have reasoning between any two of them."""

    @staticmethod
    def thought(text):
        return {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": text}]}

    def test_a_reply_in_pieces_is_the_turn_chat_makes_of_it(self):
        said, go = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Said."}]}, {"role": "user", "content": "go on"}
        call = [{"type": "function_call", "call_id": f"c{n}", "name": "f", "arguments": '{"a": 1}'} for n in (1, 2)]
        out = [{"type": "function_call_output", "call_id": f"c{n}", "output": "done"} for n in (1, 2)]
        calls = [{**CALLS[0], "id": f"c{n}"} for n in (1, 2)]
        results = [{**RESULT, "tool_call_id": f"c{n}"} for n in (1, 2)]
        turn, t = {"role": "assistant", "content": ""}, self.thought
        cases = (([t("WHY "), said, t("then"), call[0], out[0]], [{**turn, "content": "Said.", "reasoning_content": "WHY then", "tool_calls": calls[:1]}, results[0]]),
                 ([t("WHY "), call[0], t("then"), call[1], *out], [{**turn, "reasoning_content": "WHY then", "tool_calls": calls}, *results]),
                 ([said, t("WHY"), go], [{**turn, "content": "Said.", "reasoning_content": "WHY"}, go]),
                 ([t("WHY"), go], [{**turn, "reasoning_content": "WHY"}, go]),
                 ([call[0], t("WHY"), out[0]], [{**turn, "reasoning_content": "WHY", "tool_calls": calls[:1]}, results[0]]),
                 ([t("WHY"), call[0], said, out[0]], [{**turn, "content": "Said.", "reasoning_content": "WHY", "tool_calls": calls[:1]}, results[0]]))
        for model, front in self.fronts.items():
            for items, messages in cases:
                with self.subTest(model=model, messages=messages):
                    want = front.text(CHAT, [ASKED, *messages])
                    if model.startswith("deepseek") or "tool_calls" in messages[0] or messages[0]["content"]:
                        self.assertIn("WHY", want)
                    self.assertEqual(front.text(RESPONSES, [ASKED, *items]), want)

    def test_replies_with_something_between_them_stay_two(self):
        for front in self.each():
            said = {"role": "assistant", "content": "Said."}
            text = front.text(RESPONSES, [ASKED, self.thought("WHY one"), said, {"role": "user", "content": "go on"}, self.thought("WHY two"), said, ASKED])
            self.assertLess(text.index("WHY one"), text.index("go on"))
            self.assertLess(text.index("go on"), text.index("WHY two"))

    def test_one_thought_in_two_forms_is_written_once(self):
        """As an item of its own and as a part of the message: the exact repeat goes, a piece that is another one stays."""
        def part(text):
            return {"type": "reasoning_text", "text": text}

        def message(*content):
            return {"type": "message", "role": "assistant", "content": [c if isinstance(c, dict) else {"type": "output_text", "text": c} for c in content]}
        t, hidden = self.thought, {"type": "reasoning", "summary": [], "encrypted_content": OURS}
        same = ([t("WHY"), message(part("WHY"), "Said.")], [message(part("WHY"), "Said."), t("WHY")], [message("Said.", part("WHY")), hidden], [hidden, message(part("WHY"), "Said.")],
                [t("WH"), t("Y"), message(part("WHY"), "Said.")], [t("WHY"), message(part("WH"), part("Y"), "Said.")], [t("WHY"), message(part("WHY"), "Sa"), message(part("WHY"), "id.")])
        other = (([t("WHY "), message(part("then"), "Said.")], "WHY then"), ([t("WHY "), message(part("WHY "), part("then"), "Said.")], "WHY then"),
                 ([t("WHY"), t("WHY"), message("Said.")], "WHYWHY"))      # (twice in one form is what the model wrote)
        for front in self.each():
            def turn(why):
                return front.text(CHAT, [ASKED, {"role": "assistant", "content": "Said.", "reasoning_content": why}, ASKED])
            for items, why in (*((items, "WHY") for items in same), *other):
                with self.subTest(items=items):
                    self.assertEqual(front.text(RESPONSES, [ASKED, *items, ASKED]), turn(why))
            twice = front.text(RESPONSES, [ASKED, *same[0], ASKED, *same[0], ASKED])     # (in the next reply it is another thought)
            self.assertEqual(twice.count("WHY"), 2)

    def test_blanks_alone_at_the_end_of_the_input_are_no_turn(self):
        for front in self.each():
            want = front.prompt(RESPONSES, [ASKED])
            _, _, said = front.post(RESPONSES, {"input": [ASKED, self.thought("\n")], "tools": TOOLS[RESPONSES]}, "ends-blank/1")
            self.assertEqual(front.engine.last_prompt, want)
            self.assertNotIn("cannot read", said)

    def test_a_cut_turn_at_the_end_of_the_input(self):
        """DeepSeek's stays, as chat and messages have it; for the others the last question is answered anew, as it was, and that is said."""
        for model, front in self.fronts.items():
            for path in (CHAT, MESSAGES, RESPONSES):
                with self.subTest(model=model, path=path):
                    turn = {CHAT: {"role": "assistant", "content": "", "reasoning_content": "WHY"}, RESPONSES: self.thought("WHY"),
                            MESSAGES: {"role": "assistant", "content": [{"type": "thinking", "thinking": "WHY", "signature": ""}]}}[path]
                    want = front.prompt(CHAT, [ASKED, {"role": "assistant", "content": "", "reasoning_content": "WHY"}])
                    alone = front.prompt(CHAT, [ASKED])
                    asks = "input" if path == RESPONSES else "messages"
                    _, _, said = front.post(path, {asks: [ASKED, turn], "tools": TOOLS[path]}, "ends/1")
                    ids, counts = front.engine.last_prompt, front.svc.request_records()[0]["past_reasoning"]
                    goes = path == RESPONSES and not model.startswith("deepseek")
                    self.assertEqual(ids, alone if goes else want)
                    self.assertEqual((counts["came"], counts["written"]), (1, int(not goes)))
                    self.assertEqual("(alone at the end of the input; 127.0.0.1 ends/1)" in said, goes)
            if model.startswith("deepseek"):
                self.assertTrue(front.engine.tok.decode(want).endswith("<｜User｜>asked<｜Assistant｜><think>WHY</think><｜end▁of▁sentence｜>"))


class Keep(EveryModel):
    """DeepSeek's template leaves the reasoning from before the last question out of a request without tools.  A request can have it kept
    (chat_template_kwargs.drop_thinking=false), and so can the config for all of them (keep_past_reasoning)."""
    DEEPSEEK = ("deepseek", "deepseek, written")
    TURNS = {CHAT: [ASKED, {"role": "assistant", "content": "Said.", "reasoning_content": "WHY one"}, ASKED, {"role": "assistant", "content": "Said.", "reasoning_content": "WHY two"}, ASKED],
             MESSAGES: [ASKED, *[{"role": "assistant", "content": [{"type": "thinking", "thinking": "WHY one", "signature": ""}, {"type": "text", "text": "Said."}]}, ASKED,
                                 {"role": "assistant", "content": [{"type": "thinking", "thinking": "WHY two", "signature": ""}, {"type": "text", "text": "Said."}]}, ASKED]],
             RESPONSES: [ASKED, SplitReply.thought("WHY one"), {"role": "assistant", "content": "Said."}, ASKED, SplitReply.thought("WHY two"), {"role": "assistant", "content": "Said."}, ASKED]}

    def tearDown(self):
        for front in self.fronts.values():
            front.svc.keep_reasoning = False

    def asked(self, model, path, drop=None):
        return self.fronts[model].prompt(path, self.TURNS[path], tools=False, **({} if drop is None else {"chat_template_kwargs": {"drop_thinking": drop}}))

    def test_a_request_can_have_it_kept_on_every_api(self):
        prompts = set()
        for model in self.DEEPSEEK:
            for path in self.TURNS:
                with self.subTest(model=model, path=path):
                    kept, usual = self.asked(model, path, False), self.asked(model, path)
                    decode = self.fronts[model].engine.tok.decode
                    self.assertIn("<think>WHY one</think>Said.", decode(kept))
                    self.assertIn("<think>WHY two</think>Said.", decode(kept))
                    self.assertNotIn("WHY", decode(usual))                  # the default stays the template's
                    self.assertEqual(self.asked(model, path, True), usual)
                    prompts.add(tuple(kept))
        self.assertEqual(len(prompts), 1)                                   # the same ids from both writers and on every API

    def test_the_config_can_for_every_request(self):
        for model in self.DEEPSEEK:
            for path in self.TURNS:
                with self.subTest(model=model, path=path):
                    kept, usual = self.asked(model, path, False), self.asked(model, path)
                    self.fronts[model].svc.keep_reasoning = True
                    self.assertEqual(self.asked(model, path), kept)
                    self.assertEqual(self.asked(model, path, True), usual)   # (a request's own word wins)
                    self.fronts[model].svc.keep_reasoning = False

    def test_the_configs_key_reaches_the_service(self):
        """main() with a run config, up to the service it starts to serve (mock engine, DeepSeek's pack)."""
        class Started(Exception):
            pass

        def start(**cfg):
            made, said = [], io.StringIO()

            def stop(svc, **_):
                made.append(svc)
                raise Started
            with tempfile.TemporaryDirectory() as d, mock.patch("front.server.serve", stop), mock.patch("front.server.lifeline.install_stop_handlers"), \
                    contextlib.redirect_stdout(said):
                path = Path(d) / "run.json"
                path.write_text(json.dumps({"tokenizer": str(PACK), **cfg}))
                with self.assertRaises(Started):
                    main(["--engine", "mock", "--config", str(path), "--port", "0"])
            return made[0], said.getvalue()

        for cfg, kept in (({}, False), ({"keep_past_reasoning": False}, False), ({"keep_past_reasoning": True}, True)):
            with self.subTest(cfg=cfg):
                svc, said = start(**cfg)
                self.assertEqual("WHY one" in svc.tok.decode(svc.encode_prompt(*openai_to_messages({"messages": self.TURNS[CHAT]}))), kept)
                self.assertEqual("keep_past_reasoning" in said, kept)
        for bad in ("true", 1, None):
            with self.subTest(bad=bad), self.assertRaisesRegex(SystemExit, "keep_past_reasoning"):
                start(keep_past_reasoning=bad)

    def test_null_is_not_given(self):
        for model in self.DEEPSEEK:
            for keep in (False, True):
                with self.subTest(model=model, keep=keep):
                    self.fronts[model].svc.keep_reasoning = keep
                    self.assertEqual(self.fronts[model].prompt(CHAT, self.TURNS[CHAT], tools=False, chat_template_kwargs={"drop_thinking": None}), self.asked(model, CHAT))

    def test_the_kept_writer_writes_it_itself(self):
        """Not the template it can fall back on, which would give the same ids and take a hundred times as long."""
        front = self.fronts["deepseek, written"]
        for path in self.TURNS:
            for how in ("request", "config"):
                with self.subTest(path=path, how=how), mock.patch.object(front.svc.template, "render", wraps=front.svc.template.render) as render:
                    front.svc.keep_reasoning = how == "config"
                    ids = self.asked("deepseek, written", path, False if how == "request" else None)
                    self.assertIn("<think>WHY one</think>", front.engine.tok.decode(ids))
                    render.assert_not_called()

    def test_with_the_thinking_off_there_is_none_to_keep(self):
        for model in self.DEEPSEEK:
            for kwargs in ({"enable_thinking": False, "drop_thinking": False}, {"drop_thinking": False, "enable_thinking": False}):
                with self.subTest(model=model, kwargs=kwargs):
                    text = self.fronts[model].text(CHAT, self.TURNS[CHAT], tools=False, chat_template_kwargs=kwargs)
                    self.assertNotIn("WHY", text)
                    self.assertTrue(text.endswith("</think>"))

    def test_the_other_models_write_all_of_it_anyway(self):
        for model, front in self.fronts.items():
            if model in self.DEEPSEEK:
                continue
            with self.subTest(model=model):
                usual = self.asked(model, CHAT)
                self.assertEqual(front.engine.tok.decode(usual).count("WHY"), 2)
                for drop in (True, False):
                    self.assertEqual(self.asked(model, CHAT, drop), usual)

    def test_anything_but_true_and_false_is_a_400(self):
        for path in self.TURNS:
            for drop in ("false", 0, []):
                with self.subTest(path=path, drop=drop):
                    status, raw, _ = self.fronts["deepseek"].post(path, {"input" if path == RESPONSES else "messages": self.TURNS[path], "chat_template_kwargs": {"drop_thinking": drop}})
                    self.assertEqual(status, 400)
                    self.assertIn("drop_thinking", json.loads(raw)["error"]["message"])

    def test_kept_the_next_prompt_begins_with_all_the_engine_holds(self):
        """What it is for: a dropped reasoning parts the prompts at the last question, and everything behind it is read again."""
        for model in self.DEEPSEEK:
            front = self.fronts[model]
            for path in (CHAT, MESSAGES, RESPONSES):
                for keep in (True, False):
                    with self.subTest(model=model, path=path, keep=keep):
                        front.svc.keep_reasoning = keep
                        front.play("WHY it is so.</think>Said.")
                        asks = "input" if path == RESPONSES else "messages"
                        _, raw, _ = front.post(path, {asks: [ASKED], "stream": True})
                        held = front.engine.last_prompt + front.engine.script
                        after = front.prompt(path, [ASKED, *sent_back(path, raw), {"role": "user", "content": "go on"}], tools=False)
                        same = next(i for i, (a, b) in enumerate(zip(held + [None], after)) if a != b)
                        self.assertEqual(same, len(held) if keep else len(held) - len(front.engine.script) - 1)


class Journal(EveryModel):
    """The request's record counts the earlier replies, those that came with reasoning, those whose reasoning is in the prompt, and those of
    ours that were sent with some and are here without; the last is said, once a client."""

    def counts(self, front):
        return front.svc.request_records()[0]["past_reasoning"]

    def test_the_counts_are_the_prompts(self):
        for front in self.each():
            for seed in range(25):
                rng, turns, came = random.Random(seed), [ASKED], 0
                for k in range(rng.randrange(1, 9)):
                    why = rng.choice([f"WHY{k}!", f"WHY{k}!", f"\n WHY{k}!\n", "\n", "  ", "", None])
                    thought = {} if why is None else {"reasoning_content": why}
                    came += "WHY" in (why or "")                    # (blanks are none)
                    if rng.random() < 0.5:
                        turns += [{"role": "assistant", "content": rng.choice(["", "Said."]), "tool_calls": [{**CALLS[0], "id": f"c{k}"}], **thought}, {**RESULT, "tool_call_id": f"c{k}"}]
                    else:
                        turns += [{"role": "assistant", "content": "Said.", **thought}, ASKED]
                more = {"reasoning_effort": rng.choice([None, "none", "low"]), "chat_template_kwargs": rng.choice([{}, {"drop_thinking": False}])}
                with self.subTest(seed=seed):
                    text = front.text(CHAT, turns, tools=rng.random() < 0.5, **more)
                    self.assertEqual(self.counts(front), {"replies": sum(t["role"] == "assistant" for t in turns), "came": came, "written": text.count("WHY"), "ours_without": 0})

    REPLIES = {"deepseek": 'WHY</think>Said.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="f">\n<｜DSML｜ parameter name="a" string="false">1</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>',
               "flash-next": "WHY\n</think>\n\nSaid.\n\n<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>"}

    def reply(self, front, model, path, thinks=True, thought="WHY"):
        """A reply with a call as the client has it, and the call's result."""
        text = self.REPLIES[model.split(",")[0]].replace("WHY", thought, 1)
        front.play(text if thinks else text.split("</think>")[1].lstrip("\n"))
        effort = {} if thinks else {"thinking": {"type": "disabled"}} if path == MESSAGES else {"reasoning": {"effort": "none"}} if path == RESPONSES else {"reasoning_effort": "none"}
        asks = "input" if path == RESPONSES else "messages"
        status, raw, _ = front.post(path, {asks: [ASKED], "tools": TOOLS[path], "stream": True, "max_output_tokens" if path == RESPONSES else "max_tokens": 400, **effort})
        self.assertEqual(status, 200, raw)
        turn = sent_back(path, raw)
        if path == CHAT:
            return turn + [{**RESULT, "tool_call_id": turn[0]["tool_calls"][0]["id"]}]
        if path == MESSAGES:
            return turn + [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": turn[0]["content"][-1]["id"], "content": "done"}]}]
        return turn + [{"type": "function_call_output", "call_id": turn[-1]["call_id"], "output": "done"}]

    @staticmethod
    def without_reasoning(path, turns):
        if path == RESPONSES:
            return [t for t in turns if t.get("type") != "reasoning"]
        if path == CHAT:
            return [{k: v for k, v in t.items() if k != "reasoning_content"} for t in turns]
        return [{**t, "content": [b for b in t["content"] if b["type"] != "thinking"]} for t in turns]

    def test_replies_of_ours_without_their_reasoning_are_said_once_a_client(self):
        for model in ("deepseek", "deepseek, written", "flash-next"):
            front = self.fronts[model]
            for path in (CHAT, MESSAGES, RESPONSES):
                with self.subTest(model=model, path=path):
                    asks, turns, api = "input" if path == RESPONSES else "messages", self.reply(front, model, path), path.split("/")[2]

                    def said(history, agent, tools=True):
                        _, _, out = front.post(path, {asks: [ASKED, *history], **({"tools": TOOLS[path]} if tools else {})}, agent)
                        self.assertNotIn("WHY", out)
                        return [x for x in out.splitlines() if "of ours came back without" in x]

                    self.assertEqual(said(turns, f"whole-{api}/1"), [])
                    self.assertEqual(self.counts(front), {"replies": 1, "came": 1, "written": 1, "ours_without": 0})
                    bare = self.without_reasoning(path, turns)
                    self.assertEqual(said(bare, f"bare-{api}/1", tools=False), [])          # (nothing would be written of it)
                    self.assertEqual(self.counts(front)["ours_without"], 1)
                    lines = said(bare, f"bare-{api}/1")
                    self.assertEqual(len(lines), 1)
                    self.assertIn(f"{path}: 1 reply of ours came back without its reasoning, of 1 earlier ones (in a request from 127.0.0.1 bare-{api}/1)", lines[0])
                    self.assertEqual(self.counts(front), {"replies": 1, "came": 0, "written": 0, "ours_without": 1})
                    self.assertEqual(said(bare, f"bare-{api}/1"), [])                       # once
                    self.assertEqual(len(said(bare, f"other-{api}/1")), 1)
                    self.assertEqual(said(self.reply(front, model, path, thinks=False), "never/1"), [])   # it never had any
                    self.assertEqual(self.counts(front)["ours_without"], 0)

    def test_a_reply_that_thought_only_blanks_had_none_to_lose(self):
        """The same rule on both sides: sent back unchanged it is no reply of ours without its reasoning, and its blanks are in the prompt."""
        for model in ("deepseek", "deepseek, written", "flash-next"):
            front = self.fronts[model]
            for path in (CHAT, MESSAGES, RESPONSES):
                with self.subTest(model=model, path=path):
                    turns = self.reply(front, model, path, thought="\n")
                    held, asks = front.engine.last_prompt + front.engine.script, "input" if path == RESPONSES else "messages"
                    _, _, said = front.post(path, {asks: [ASKED, *turns], "tools": TOOLS[path]}, f"blank-{path.split('/')[2]}/1")
                    self.assertEqual(self.counts(front), {"replies": 1, "came": 0, "written": 0, "ours_without": 0})
                    self.assertNotIn("of ours came back without", said)
                    if model != "flash-next":                        # (its template trims them)
                        self.assertEqual(front.engine.last_prompt[:len(held)], held)

    def test_a_reply_of_text_alone_is_not_seen(self):
        """It has no id of ours: the docs say so."""
        front = self.fronts["deepseek"]
        front.play("WHY</think>Said.")
        front.post(CHAT, {"messages": [ASKED], "tools": TOOLS[CHAT]})
        _, _, said = front.post(CHAT, {"messages": [ASKED, {"role": "assistant", "content": "Said."}, ASKED], "tools": TOOLS[CHAT]}, "text/1")
        self.assertEqual((self.counts(front), "of ours" in said), ({"replies": 1, "came": 0, "written": 0, "ours_without": 0}, False))

    def test_the_ids_kept_have_an_end(self):
        front = self.fronts["deepseek"]
        with mock.patch.object(front.svc.thought_calls, "most", 3):
            ids = [self.reply(front, "deepseek", CHAT)[1]["tool_call_id"] for _ in range(5)]
        self.assertEqual(list(front.svc.thought_calls.kept), ids[-3:])


class Signature(EveryModel):
    """On /v1/messages a thinking block ends with a signature, but for Claude Code, and whatever comes back in its place is taken."""
    CLAUDE = "claude-cli/2.1.354 (external, cli)"

    def reply(self, agent, stream, **more):
        front = self.fronts["deepseek"]
        front.play("WHY so.</think>Said.")
        status, raw, _ = front.post(MESSAGES, {"messages": [ASKED], "stream": stream, **more}, agent)
        self.assertEqual(status, 200, raw)
        return raw

    def test_a_thinking_block_ends_with_one(self):
        for agent, sign in (("pi/1.4.0", SIGNATURE), ("Anthropic/JS 0.99", SIGNATURE), (self.CLAUDE, "")):
            with self.subTest(agent=agent):
                raw = self.reply(agent, True)
                kinds = [e.get("delta", e.get("content_block", e))["type"] for e in (json.loads(x[5:]) for x in raw.splitlines() if x.startswith("data:")) if e.get("index") == 0]
                self.assertEqual(kinds[-2:], ["signature_delta" if sign else "thinking_delta", "content_block_stop"])   # (right before the block's end)
                self.assertEqual(kinds.count("signature_delta"), bool(sign))
                for content in (sent_back(MESSAGES, raw)[0]["content"], json.loads(self.reply(agent, False))["content"]):
                    self.assertEqual(content, [{"type": "thinking", "thinking": "WHY so.", "signature": sign}, {"type": "text", "text": "Said."}])

    def test_a_block_cut_while_thinking_has_one_too(self):
        block, = sent_back(MESSAGES, self.reply("pi/1.4.0", True, max_tokens=2))[0]["content"]
        self.assertEqual((block["thinking"], block["signature"]), ("WHY", SIGNATURE))

    def test_it_is_the_same_for_every_text(self):
        """Made from the text it would tell two readers of signatures alone that two blocks hold the same."""
        self.assertEqual(SIGNATURE, "sfnx1")
        front, seen = self.fronts["deepseek"], set()
        for text in ("WHY so.", "WHY not.", "Something else, and longer."):
            front.play(text + "</think>Said.")
            seen.add(sent_back(MESSAGES, front.post(MESSAGES, {"messages": [ASKED], "stream": True}, "pi/1.4.0")[1])[0]["content"][0]["signature"])
        self.assertEqual(seen, {SIGNATURE})

    def test_none_is_refused(self):
        for front in self.each():
            def prompt(**block):
                return front.prompt(MESSAGES, [ASKED, {"role": "assistant", "content": [{"type": "thinking", "thinking": "WHY", **block}, {"type": "text", "text": "Said."}]}, ASKED])
            want = prompt(signature=SIGNATURE)
            self.assertIn("WHY", front.engine.tok.decode(want))
            for block in ({}, {"signature": ""}, {"signature": None}, {"signature": "sfnx1" + "0" * 15}, {"signature": "EqQBCkYIBxgCKkDf" * 20}):
                with self.subTest(block=block):
                    self.assertEqual(prompt(**block), want)


class Minimal(EveryModel):
    """An effort of "minimal" is DeepSeek's low and nobody else's: for the others it is "none", also beside a second field that names one."""

    FIELDS = {CHAT: ("reasoning_effort", "reasoning", "chat_template_kwargs"), MESSAGES: ("output_config",), RESPONSES: ("reasoning_effort", "reasoning", "chat_template_kwargs")}

    @staticmethod
    def asks(**levels):
        return {k: v if k == "reasoning_effort" else {"reasoning_effort" if k == "chat_template_kwargs" else "effort": v} for k, v in levels.items()}

    def test_it_is_that_word_in_every_field_and_pair_of_fields(self):
        for model, front in self.fronts.items():
            same = "low" if model.startswith("deepseek") else "none"
            for path, fields in self.FIELDS.items():
                pairs = [{a: "minimal"} for a in fields] + [{a: "minimal", b: other} for a in fields for b in fields if a != b for other in ("high", "low", "none")]
                for levels in pairs:
                    with self.subTest(model=model, path=path, levels=levels):
                        body = {"input" if path == RESPONSES else "messages": [ASKED]}

                        def prompt(word):
                            status, _, _ = front.post(path, {**body, **self.asks(**{k: word if v == "minimal" else v for k, v in levels.items()})})
                            return status, front.engine.last_prompt     # (the 35B's template refuses an effort beside no thinking: a 400 either way)
                        self.assertEqual(prompt("minimal"), prompt(same))


class Unread(EveryModel):
    """What holds no text is left out, and said: once a form and client, how many, and never a word of it."""

    CASES = (
        (CHAT, "reasoning_details reasoning.encrypted", [ASKED, {"role": "assistant", "content": "Said.", "reasoning_details": [{"type": "reasoning.encrypted", "data": "SECRET"}]}, ASKED]),
        (CHAT, "reasoning_details reasoning.summary", [ASKED, {"role": "assistant", "content": "Said.", "reasoning_details": [{"type": "reasoning.summary", "summary": "SECRET"}]}, ASKED]),
        (CHAT, "thinking_blocks redacted_thinking", [ASKED, {"role": "assistant", "content": "Said.", "thinking_blocks": [{"type": "redacted_thinking", "data": "SECRET"}]}, ASKED]),
        (CHAT, "reasoning_details other", [ASKED, {"role": "assistant", "content": "Said.", "reasoning_details": [{"type": "SECRET as a type", "data": "x"}]}, ASKED]),
        (CHAT, "thinking_blocks other", [ASKED, {"role": "assistant", "content": "Said.", "thinking_blocks": [{"type": ["SECRET"]}, 5]}, ASKED]),
        (CHAT, "reasoning other", [ASKED, {"role": "assistant", "content": "Said.", "reasoning": {"SECRET": 1}}, ASKED]),
        (MESSAGES, "redacted_thinking", [ASKED, {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "SECRET"}, {"type": "text", "text": "Said."}]}, ASKED]),
        (RESPONSES, "encrypted_content of another server", [ASKED, {"type": "reasoning", "summary": [], "encrypted_content": "SECRET"}, {"role": "assistant", "content": "Said."}, ASKED]),
        (RESPONSES, "a summary alone", [ASKED, {"type": "reasoning", "summary": [{"type": "summary_text", "text": "SECRET"}]}, {"role": "assistant", "content": "Said."}, ASKED]))

    def said(self, front, path, turns, agent):
        status, raw, said = front.post(path, {"input" if path == RESPONSES else "messages": turns}, agent)
        self.assertEqual(status, 200, raw)
        self.assertNotIn("SECRET", said + front.engine.tok.decode(front.engine.last_prompt))
        return [line for line in said.splitlines() if "cannot read" in line]

    def test_each_form_is_said_once_a_client(self):
        for front in self.each():
            for path, form, turns in self.CASES:
                with self.subTest(form=form):
                    lines = self.said(front, path, turns, "one/1.0 (its machine)")
                    self.assertEqual(len(lines), 1)
                    self.assertIn(f"1 earlier reply came back with reasoning this server cannot read ({form}; 127.0.0.1 one/1.0)", lines[0])
                    self.assertEqual(self.said(front, path, turns, "one/1.0 (its machine)"), [])
                    self.assertIn("2 earlier replies", self.said(front, path, turns + turns[1:], "another/2")[0])

    def test_what_was_said_is_not_remembered_for_ever(self):
        """A client names itself, and a new version is a new name: the oldest go, and are said again."""
        front, (path, _, turns) = self.fronts["deepseek"], self.CASES[0]
        with mock.patch.object(front.svc.past_said, "most", 3):
            for n in (1, 2, 3, 4):
                self.assertEqual(len(self.said(front, path, turns, f"many/{n}")), 1)
            self.assertEqual(len(front.svc.past_said.kept), 3)
            self.assertEqual(self.said(front, path, turns, "many/4"), [])
            self.assertEqual(len(self.said(front, path, turns, "many/1")), 1)

    def test_nothing_is_said_of_a_reply_whose_reasoning_was_read(self):
        for front in self.each():
            for path, turns in ((CHAT, [ASKED, {"role": "assistant", "content": "Said.", "reasoning": "WHY", "reasoning_details": [{"type": "reasoning.encrypted", "data": "x"}]}, ASKED]),
                                (CHAT, [ASKED, {"role": "assistant", "content": "Said."}, ASKED]),
                                (MESSAGES, [ASKED, {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "x"}, {"type": "thinking", "thinking": "WHY"}, {"type": "text", "text": "Said."}]}, ASKED]),
                                (RESPONSES, [ASKED, {"type": "reasoning", "summary": [], "encrypted_content": OURS}, {"role": "assistant", "content": "Said."}, ASKED])):
                with self.subTest(path=path, turns=turns):
                    self.assertEqual(self.said(front, path, turns, "quiet/1"), [])

    def test_blanks_beside_it_hide_nothing(self):
        for front in self.each():
            for path, turn in ((CHAT, {"role": "assistant", "content": "Said.", "reasoning_content": "\n", "reasoning_details": [{"type": "reasoning.encrypted", "data": "SECRET"}]}),
                               (MESSAGES, {"role": "assistant", "content": [{"type": "thinking", "thinking": "\n"}, {"type": "redacted_thinking", "data": "SECRET"}, {"type": "text", "text": "Said."}]})):
                with self.subTest(path=path):
                    self.assertEqual(len(self.said(front, path, [ASKED, turn, ASKED], "blanks/1")), 1)

    def test_a_clients_name_is_its_address_and_program(self):
        for agent, name in ((None, "10.0.0.2"), ("", "10.0.0.2"), ("pi/1.4.0", "10.0.0.2 pi/1.4.0"), ("claude-cli/2.1.354 (external, cli)", "10.0.0.2 claude-cli/2.1.354"),
                            ("\x1b[31mred", "10.0.0.2"), ("x" * 90, "10.0.0.2 " + "x" * 40)):
            with self.subTest(agent=agent):
                self.assertEqual(client_name("10.0.0.2", agent), name)


if __name__ == "__main__":
    unittest.main()
