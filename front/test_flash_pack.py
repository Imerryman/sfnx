"""front/test_flash_pack.py - the Mistral 5 Flash pack (data/tokenizer-flash) through the front end. It is Nano's pack: the same tokens, and the
same chat template, which mirrors mistral_common's tokenizer v15. The GGUF files carry another template for that format
(data/flash-layout/gguf_chat_template.jinja). Held here: both write the same prompt for what the front end usually sends, and the four shapes
on which they part, so that a prompt of llama.cpp's can be compared knowing them.

    python -m unittest front.test_flash_pack
"""
from __future__ import annotations

import functools
import hashlib
import unittest
from pathlib import Path

from front.frontend import NANO, ChatTemplate, anthropic_to_messages, openai_to_messages, template_profile
from front.server import MockEngine, Service, check_pack_ids, load_tokenizer

ROOT = Path(__file__).resolve().parents[1]
FLASH, GGUF = ROOT / "data/tokenizer-flash", ROOT / "data/flash-layout/gguf_chat_template.jinja"
TOOLS = [{"type": "function", "function": {"name": "f", "description": "d é", "parameters": {
    "type": "object", "properties": {"a": {"type": "integer"}}}}}]


def user(text):
    return {"role": "user", "content": text}


def calls(*ids):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": i, "type": "function", "function": {"name": "f", "arguments": '{"a": %d}' % n}} for n, i in enumerate(ids)]}


def result(i, text):
    return {"role": "tool", "tool_call_id": i, "content": text}


CHATS = {
    "a user": {"messages": [user("hello")]},
    "a system prompt": {"messages": [{"role": "system", "content": "be brief"}, user("hello")]},
    "a later system message": {"messages": [user("a"), {"role": "assistant", "content": "b"}, {"role": "system", "content": "s"}, user("c")]},
    "parts": {"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]},
    "two users in a row": {"messages": [user("a"), user("b")]},
    "thinking kept": {"messages": [user("a"), {"role": "assistant", "content": "b", "reasoning_content": "why"}, user("c")]},
    "tools": {"messages": [user("hello")], "tools": TOOLS},
    "a tool without a description": {"messages": [user("x")], "tools": [
        {"type": "function", "function": {"name": "g", "parameters": {"type": "object", "properties": {}}}}]},
    "a call and its result": {"messages": [user("a"), calls("aaaaaaaaa"), result("aaaaaaaaa", "42")], "tools": TOOLS},
    "an empty result": {"messages": [user("a"), calls("aaaaaaaaa"), result("aaaaaaaaa", "")], "tools": TOOLS},
    "two results out of order": {"messages": [user("a"), calls("aaaaaaaaa", "bbbbbbbbb"), result("bbbbbbbbb", "2"), result("aaaaaaaaa", "1"),
                                              user("next")], "tools": TOOLS},
}


@functools.cache
def services():
    tok = load_tokenizer(FLASH)
    return [Service(MockEngine(tok, "ok", end_token="</s>"), tok, ChatTemplate(t)) for t in (FLASH / "chat_template.jinja", GGUF)]


class Pack(unittest.TestCase):
    def test_the_files_are_nanos_and_the_gguf_template_the_files_own(self):
        for f in ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja"):
            self.assertEqual((FLASH / f).resolve(), ROOT / "data/tokenizer-nano" / f)
        self.assertEqual(hashlib.sha256(GGUF.read_bytes()).hexdigest()[:16], "4cd6d842cba2a13e")

    def test_the_profile_is_nanos(self):
        for t in (FLASH / "chat_template.jinja", GGUF):
            self.assertIs(template_profile(ChatTemplate(t)), NANO)
        check_pack_ids(load_tokenizer(FLASH).ids, NANO)

    def test_prompts_are_the_gguf_templates(self):
        flash, gguf = services()
        for name, req in CHATS.items():
            for level in (None, "low", "medium", "high", "xhigh"):
                with self.subTest(chat=name, level=level):
                    ids = [s.encode_prompt(*openai_to_messages({**req, **({"reasoning_effort": level} if level else {})}), store=False)
                           for s in (flash, gguf)]
                    self.assertEqual(ids[0], ids[1])
                    self.assertEqual((ids[0][0], ids[0].count(1)), (1, 1))   # one <s>

    def test_where_the_two_part(self):
        flash, gguf = (ChatTemplate(t) for t in (FLASH / "chat_template.jinja", GGUF))
        picture = [{"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image"}]}]
        space = [user("a"), {"role": "assistant", "content": "b "}, user("c")]
        for name, messages, tools, ours, theirs in (
                ("a picture after its text", picture, None, "[INST][IMG]look[/INST]", "[INST]look[IMG][/INST]"),
                ("an answer ending in a space", space, None, "[/INST]b</s>", "[/INST]b </s>"),
                ("the same before a call", [user("a"), {**calls("aaaaaaaaa"), "content": "b "}, result("aaaaaaaaa", "1")], TOOLS,
                 "b[TOOL_CALLS]", "b [TOOL_CALLS]"),
                ("thinking kept as `reasoning`", [user("a"), {"role": "assistant", "content": "b", "reasoning": "why"}, user("c")], None,
                 "[/INST][THINK]why[/THINK]b</s>", "[/INST]b</s>")):
            with self.subTest(shape=name):
                self.assertIn(ours, flash.render(messages, tools=tools, **NANO.kwargs({})))
                self.assertIn(theirs, gguf.render(messages, tools=tools, **NANO.kwargs({})))

    def test_the_messages_api_too(self):
        flash, gguf = services()
        req = {"system": "be brief", "messages": [
            user("a"), {"role": "assistant", "content": [{"type": "text", "text": "t"}, {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {"a": 1}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "42"}]}],
            "tools": [{"name": "f", "input_schema": {"type": "object", "properties": {"a": {"type": "integer"}}}}]}
        a, b = (s.encode_prompt(*anthropic_to_messages(req), store=False) for s in (flash, gguf))
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
