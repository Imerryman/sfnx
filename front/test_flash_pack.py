"""front/test_flash_pack.py - the Mistral 5 Flash pack (data/tokenizer-flash) through the front end. Its tokens are Nano's (links to that pack);
its chat template is the one ggml-org's GGUF files carry, another text than Nano's for the same format, so what is held here is that both write
the same prompt for everything the front end sends.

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
FLASH, NANO_PACK = ROOT / "data/tokenizer-flash", ROOT / "data/tokenizer-nano"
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
    out = []
    for pack in (FLASH, NANO_PACK):
        tok = load_tokenizer(pack)
        out.append(Service(MockEngine(tok, "ok", end_token="</s>"), tok, ChatTemplate(pack / "chat_template.jinja")))
    return out


class Pack(unittest.TestCase):
    def test_the_template_is_the_gguf_files(self):
        self.assertEqual(hashlib.sha256((FLASH / "chat_template.jinja").read_bytes()).hexdigest()[:16], "4cd6d842cba2a13e")

    def test_the_profile_is_nanos(self):
        self.assertIs(template_profile(ChatTemplate(FLASH / "chat_template.jinja")), NANO)
        check_pack_ids(load_tokenizer(FLASH).ids, NANO)

    def test_prompts_are_nanos(self):
        flash, nano = services()
        for name, req in CHATS.items():
            for level in (None, "low", "medium", "high", "xhigh"):
                with self.subTest(chat=name, level=level):
                    ids = [s.encode_prompt(*openai_to_messages({**req, **({"reasoning_effort": level} if level else {})}), store=False)
                           for s in (flash, nano)]
                    self.assertEqual(ids[0], ids[1])
                    self.assertEqual((ids[0][0], ids[0].count(1)), (1, 1))   # one <s>

    def test_the_messages_api_too(self):
        flash, nano = services()
        req = {"system": "be brief", "messages": [
            user("a"), {"role": "assistant", "content": [{"type": "text", "text": "t"}, {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {"a": 1}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "42"}]}],
            "tools": [{"name": "f", "input_schema": {"type": "object", "properties": {"a": {"type": "integer"}}}}]}
        a, b = (s.encode_prompt(*anthropic_to_messages(req), store=False) for s in (flash, nano))
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
