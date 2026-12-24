"""front/test_ds41_prompt.py - front/ds41_prompt.py against the template it writes out (data/tokenizer-ds41): the same
prompt and the same quoted-markup spans for every request of the fixtures and for random agent conversations, turn after
turn, with what a client may change between two of them.

    python -m pytest -q front/test_ds41_prompt.py
"""
from __future__ import annotations

import copy
import functools
import json
import random
import re
import unittest
from pathlib import Path
from unittest import mock

from front.ds41_prompt import Ds41Prompt, is_template
from front.frontend import (ChatTemplate, anthropic_to_messages, literal_tags, mark_think_literals, openai_to_messages,
                            template_profile, unmark_think_literals)
from front.server import MockEngine, Service, load_tokenizer

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "data/tokenizer-ds41"
TEXTS = ["", " ", "hello", "a longer line of text\nand a second one", "é 你好 🙂", "<think>", "</think> quoted", "<tool_call>",
         "<｜User｜> and <｜end▁of▁sentence｜>", "</｜DSML｜ invoke>", "<think>all of it</think>the answer", "\uE123 </think>",
         "<tool_result>x</tool_result>", "  <think>led by spaces</think> then </think>", "{\"a\": 1}", "x" * 300]
VALUES = [1, 1.0, True, None, "1", "", [1, "</think>", {"b": "<｜User｜>"}], {"z": 1, "a": "é"}, 1e-7, "two\nlines"]
TOOLS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {
    "type": "object", "properties": {"a": {"type": "string", "description": d}}}}}
         for n, d in (("bash", "runs it"), ("read", "reads </think> é"), ("edit", ""))]


@functools.cache
def pack():
    tok = load_tokenizer(PACK)
    return tok, ChatTemplate(PACK / "chat_template.jinja")


class Written(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok, cls.template = pack()
        cls.profile = template_profile(cls.template)
        cls.tags = literal_tags(cls.tok.control_tokens, cls.profile)

    def rendered(self, messages, tools, kwargs):
        marked, marked_tools, quotes = mark_think_literals(messages, tools, self.tags, self.profile.tool_response_wrap)
        text = self.template.render(marked, tools=marked_tools, **self.profile.kwargs(kwargs))
        return unmark_think_literals(text, self.tags) if quotes else (text, ())

    def check(self, write, messages, tools, kwargs):
        got = write(copy.deepcopy(messages), copy.deepcopy(tools), self.profile.kwargs(kwargs))
        self.assertIsNotNone(got)
        text, spans = self.rendered(messages, tools, kwargs)
        self.assertEqual(got[0], text)
        self.assertEqual(list(got[1]), list(spans))

    def test_it_is_the_packs_template(self):
        self.assertTrue(is_template(self.template.source))
        self.assertFalse(is_template(self.template.source + " "))

    def test_the_fixtures(self):
        write, n = Ds41Prompt(self.tags), 0
        for name, case in json.loads((ROOT / "front/fixtures/ds41_renders.json").read_text(encoding="utf-8"))["cases"].items():
            req = json.loads(json.dumps(case["request"]))
            messages, tools, kwargs = (openai_to_messages if case["api"] == "openai" else anthropic_to_messages)(req)
            with self.subTest(case=name):
                got = write(messages, tools, self.profile.kwargs(kwargs))
                if got:
                    self.assertEqual(got[0], case["prompt"])
                    self.check(write, messages, tools, kwargs)
                    n += 1
        self.assertGreaterEqual(n, 18)

    def message(self, rng, k):
        role = rng.choice(["user", "assistant", "assistant", "tool", "tool"])
        m = {"role": role, "content": rng.choice(TEXTS) + rng.choice(["", str(k)])}
        if role == "tool" and rng.random() < 0.9:
            m["tool_call_id"] = f"c{rng.randrange(max(0, k - 3), k + 1)}"
        if role == "assistant":
            if rng.random() < 0.4:
                m["reasoning_content"] = rng.choice(TEXTS)
            if rng.random() < 0.7:
                m["tool_calls"] = [{"id": f"c{rng.randrange(k + 1)}", "type": "function", "function": {
                    "name": rng.choice(["bash", "read"]), "arguments": json.dumps(
                        {a: rng.choice(VALUES + TEXTS) for a in rng.sample(["a", "command", "path", "<think>"], rng.randrange(4))},
                        ensure_ascii=False)}} for _ in range(rng.choice([1, 1, 2, 3]))]
            if rng.random() < 0.1:
                m["content"] = None
        return m

    def test_random_conversations_turn_after_turn(self):
        write = Ds41Prompt(self.tags)
        for conv in range(120):
            rng = random.Random(conv)
            req = {"messages": [{"role": "system", "content": rng.choice(TEXTS)}] if rng.random() < 0.7 else []}
            if rng.random() < 0.6:
                req["tools"] = rng.sample(TOOLS, rng.randrange(1, 4))
            for turn in range(6):
                req["reasoning_effort"] = rng.choice([None, "none", "low", "high", "max"])
                req["chat_template_kwargs"] = rng.choice([{}, {}, {"drop_thinking": False}, {"drop_thinking": True}])
                for _ in range(rng.randrange(1, 5)):
                    req["messages"].append(self.message(rng, len(req["messages"])))
                if rng.random() < 0.2:                          # a client that edits its history, or cuts it
                    at = rng.randrange(len(req["messages"]))
                    if req["messages"][at]["role"] != "system":
                        req["messages"][at] = self.message(rng, at)
                elif rng.random() < 0.1:
                    del req["messages"][rng.randrange(1, len(req["messages"]) + 1):]
                if rng.random() < 0.1:
                    req["messages"].append({"role": "system", "content": "a late note"})
                with self.subTest(conv=conv, turn=turn):
                    self.check(write, *openai_to_messages(json.loads(json.dumps(req))))
        self.assertEqual(len(write.kept), 4)

    def test_calls_that_are_equal_and_written_differently(self):
        def conv(args):
            return [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c", "function": {"name": "f", "arguments": args}}]}, {"role": "tool", "content": "r", "tool_call_id": "c"}]
        write = Ds41Prompt(self.tags)
        for args in ({"a": 1}, {"a": True}, {"a": 1.0}, {"a": 1, "b": 2}, {"b": 2, "a": 1}, {"a": {"x": 0, "y": [1]}},
                     {"a": {"y": [True], "x": False}}):
            with self.subTest(args=args):
                self.check(write, conv(args), None, {})

    def test_two_calls_of_one_tool_come_back_as_they_were(self):
        """The next turn's prompt says of each value what the model said of it."""
        for values in (("3", 3), (3, "3")):
            messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [
                {"id": f"c{i}", "function": {"name": "f", "arguments": {"s": v}}} for i, v in enumerate(values)]}, *(
                {"role": "tool", "content": "r", "tool_call_id": f"c{i}"} for i in range(2))]
            with self.subTest(values=values):
                self.check(Ds41Prompt(self.tags), messages, None, {})
                text = self.rendered(messages, None, {})[0]
                self.assertEqual([text.index(f'name="s" string="{str(isinstance(v, str)).lower()}">3<') for v in values], sorted(m.start() for m in re.finditer('name="s"', text)))

    def test_a_private_character_of_the_users_own_stays(self):
        self.check(Ds41Prompt(self.tags), [{"role": "user", "content": "icon \uE123"}], None, {})

    def test_a_character_that_stands_for_a_tag_is_the_templates(self):
        # alone it stays as it is; with a tag quoted anywhere, in another message too, the template's way takes it for one
        mark = "\U000F0E07"
        self.assertIn(mark, self.tags.values())
        icon, asks = {"role": "user", "content": "icon " + mark}, {"role": "user", "content": "what does </think> do?"}
        says = {"role": "assistant", "content": "it ends the reasoning"}
        with mock.patch.dict("os.environ", FNX_DS41_PROMPT_KEPT="1"):
            fast = Service(MockEngine(self.tok, "ok"), self.tok, self.template)
        plain = Service(MockEngine(self.tok, "ok"), self.tok, self.template)
        for messages, tools in (([icon], None), ([icon, says, asks], None), ([asks, says, icon], None),
                                ([asks], [{"name": "f", "description": mark}]),
                                ([asks, {**says, "tool_calls": [{"id": "c", "function": {"name": "f", "arguments": {"a": mark}}}]},
                                  {"role": "tool", "content": "r", "tool_call_id": "c"}], None)):
            with self.subTest(messages=messages, tools=tools):
                self.assertIsNone(Ds41Prompt(self.tags)(messages, tools, {}))
                self.assertEqual(fast.encode_prompt(messages, tools, {}), plain.encode_prompt(messages, tools, {}))

    def test_a_message_changed_in_place_is_written_anew(self):
        write = Ds41Prompt(self.tags)
        call = {"id": "c", "function": {"name": "f", "arguments": {"a": [1]}}}
        messages = [{"role": "user", "content": "alpha"}, {"role": "assistant", "content": "", "tool_calls": [call]},
                    {"role": "tool", "content": "r", "tool_call_id": "c"}]
        for change in (lambda: None, lambda: messages[0].update(content="beta"), lambda: call["function"]["arguments"]["a"].append(2),
                       lambda: messages[2].update(content="another"), lambda: messages[0].update(content="gamma")):
            change()
            self.assertEqual(write(messages, None, {})[0], self.rendered(messages, None, {})[0])   # (the same objects every time)

    def test_a_turn_writes_only_what_is_new(self):
        write = Ds41Prompt(self.tags)
        messages = [{"role": "user", "content": f"message {i} </think>"} for i in range(50)]
        write(messages, None, {})
        with mock.patch.object(write, "_part", wraps=write._part) as part:
            self.check(write, messages + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}], None, {})
            self.assertEqual(part.call_count, 2)
        self.assertEqual(len(write.kept), 1)               # the next turn took the last one's place
        write([{"role": "user", "content": "another"}], None, {})
        self.assertEqual(len(write.kept), 2)
        write(messages[:3], None, {}, store=False)          # (a token count is no turn)
        self.assertEqual(len(write.kept), 2)

    def test_a_refused_prompt_is_not_kept(self):
        """Neither its text nor its tokens, whether nothing fits behind the prompt or only not so long an answer.  What others have stays."""
        with mock.patch.dict("os.environ", FNX_DS41_PROMPT_KEPT="1"):
            svc = Service(MockEngine(self.tok, "ok", max_context=4096), self.tok, self.template)
        other = [{"role": "user", "content": "another"}]
        svc.prepare(other, None, {}, 16)
        for words, fits, max_new in ((9000, True, None), (9000, False, 16), (9, False, 1 << 20)):
            with self.subTest(words=words, fits=fits):
                svc.fit_max_tokens = fits
                asks = [{"role": "user", "content": "word " * words}, {"role": "assistant", "content": ""}, {"role": "user", "content": "and?"}]    # (the empty turn is left out)
                with self.assertRaisesRegex(ValueError, "exceeds the context"):
                    svc.prepare(asks, None, {}, max_new)
                self.assertEqual([k[0] for k in svc.written.kept], [other])
                self.assertEqual([e[2] for e in svc.prompts.entries], [svc.encode_prompt(other, None, {}, store=False)])

    def test_what_is_left_to_the_template(self):
        write, user = Ds41Prompt(self.tags), {"role": "user", "content": "q"}
        call = {"id": "c", "function": {"name": "f", "arguments": {}}}
        for messages, tools, kwargs in (
                ([], None, {}),
                ([{"role": "user", "content": [{"type": "image", "source": "x"}]}], None, {}),
                ([user, {"role": "system", "content": "late"}], None, {}),
                ([user, {"role": "critic", "content": "x"}], None, {}),
                ([{**user, "task": "action"}], None, {}),
                ([user, {"role": "assistant", "content": "", "tool_calls": [{**call, "namespace": "n"}]}], None, {}),
                ([user, {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c", "function": {"name": "a::b", "arguments": {}}}]}], None, {}),
                ([user, {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c", "function": {"name": "f", "arguments": "text"}}]}], None, {}),
                ([user], [{"name": "a::b"}], {}), ([user], [{"name": "f", "namespace": "n"}], {}),
                ([user], None, {"reasoning_effort": "off"}), ([user], None, {"thinking_mode": "chat"})):
            with self.subTest(messages=messages, tools=tools, kwargs=kwargs):
                self.assertIsNone(write(messages, tools, kwargs))

    def test_the_server_uses_it(self):
        with mock.patch.dict("os.environ", FNX_DS41_PROMPT_KEPT="1"):
            fast = Service(MockEngine(self.tok, "ok"), self.tok, self.template)
        plain = Service(MockEngine(self.tok, "ok"), self.tok, self.template)
        self.assertIsNotNone(fast.written)
        self.assertIsNone(plain.written)
        messages = [{"role": "user", "content": "what does </think> do?"}]
        for kwargs in ({}, {"enable_thinking": False}):
            self.assertEqual(fast.encode_prompt(messages, None, kwargs), plain.encode_prompt(messages, None, kwargs))
        self.assertTrue(fast.written.kept)


if __name__ == "__main__":
    unittest.main()
