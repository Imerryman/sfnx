"""front/test_ds41_vision.py - DeepSeek-V4.1 picture input through the three front-end APIs, with a fake encoder:
prompt order, expanded image rows, keys, context accounting, continuation and literal markers.

    python -m pytest -q front/test_ds41_vision.py
"""
from __future__ import annotations

import base64
import copy
import hashlib
import http.client
import io
import json
import socket
import struct
import tempfile
import threading
import unittest
from unittest import mock
from pathlib import Path

import front.responses as responses_api
from front.ds41_prompt import ASSISTANT, BOS, EFFORT, EOS, IMG, SYSTEM, USER
from front.frontend import (ChatTemplate, D_CALLS, D_CALLS_END, D_INVOKE, D_INVOKE_END, D_PARAM, D_PARAM_END, DS41,
                            THINK_END, anthropic_to_messages, images_of, openai_to_messages)
from front.image_input import deepseek_rows
from front.server import (CTX_SLACK, ClientGone, ContextOverflow, DeepSeekVision, EngineDied, MockEngine, Service, StrataEngine, Vision,
                           load_tokenizer, serve)

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "data/tokenizer-ds41"
CTX = 4096
EMBD = 5120
SVE1 = 0x31455653
THINK_START = "<" + "think" + ">"
TOOL_RESULT_OPEN = "<" + "tool_result>"
TOOL_RESULT_CLOSE = "</" + "tool_result>"


class Pack:
    tokenizer = None
    template = None

    @classmethod
    def get(cls):
        if cls.tokenizer is None:
            cls.tokenizer = load_tokenizer(PACK)
            cls.template = ChatTemplate(PACK / "chat_template.jinja")
        return cls.tokenizer, cls.template


def key_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:32]


def key16(data: bytes) -> str:
    return key_of(data)[:16]


def data_url(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode()


def fake_png(width: int, height: int, tag: bytes) -> bytes:
    """Distinct bytes with the shape of a PNG header for the fake encoder."""
    return (b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + width.to_bytes(4, "big") +
            height.to_bytes(4, "big") + tag.ljust(8, b"\0")[:8])


class FakeVision:
    """A DS41 encoder: SVE1 records written per normalized byte digest, cached by that digest."""

    def __init__(self, directory, rows=None, bad=(), max_tokens=1024):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rows = dict(rows or {})
        self.bad = set(bad)
        self.max_tokens = max_tokens
        self.cache = {}
        self.calls = []
        self.files = set()

    @staticmethod
    def data_of(source) -> bytes:
        if isinstance(source, bytes):
            return source
        if source.startswith("data:"):
            return base64.b64decode(source.split(",", 1)[1])
        path = Path(source)
        return path.read_bytes() if path.is_file() else source.encode()

    def prepare_image(self, source, budget=None):
        data = self.data_of(source)
        if data in self.bad:
            raise ValueError("unreadable test picture")
        return data, self.rows.get(data, min(194, self.max_tokens))

    def cached_image(self, data):
        return self.cache.get(key_of(data))

    def encode(self, source, keep=()):
        return self.encode_prepared(self.prepare_image(source)[0], keep)

    def encode_prepared(self, data, keep=(), timeout=None):
        self.calls.append(data)
        key = key_of(data)
        if key in self.cache:
            self.cache[key] = self.cache.pop(key)
            return self.cache[key]
        n = self.rows.get(data, min(194, self.max_tokens))
        # A real grid's rows are h * (w + 1) + 2 for positive h and w: every whole number from 4 up to the worker's cap.
        if not 4 <= n <= self.max_tokens:
            raise AssertionError(f"illegal image row count {n} for cap {self.max_tokens}")
        path = self.dir / f"{key}.sve"
        payload = (b"KEY:" + key.encode()).ljust(n * EMBD * 4, b"\0")
        path.write_bytes(struct.pack("<5i", SVE1, n, n, 1, EMBD) + payload)
        self.files.add(path)
        self.cache[key] = (path, n)
        return self.cache[key]

    def encode_all(self, sources, cancel=None):
        out = []
        for source in sources:
            if cancel is not None and cancel.is_set():
                raise ClientGone()
            out.append(self.encode(source, keep=[p for p, _ in out]))
        return out


def records(path: Path):
    """The SVE1 records of one combined embeddings file, in final order."""
    raw = Path(path).read_bytes()
    out, at = [], 0
    while at < len(raw):
        magic, n, nx, ny, embd = struct.unpack_from("<5i", raw, at)
        at += 20
        if (magic, n, nx, ny, embd) != (SVE1, n, nx, ny, embd) or nx != n or ny != 1 or embd != EMBD:
            raise AssertionError(f"bad SVE1 header: {(magic, n, nx, ny, embd)}")
        end = at + n * embd * 4
        payload = raw[at:end]
        if len(payload) != n * embd * 4 or not payload.startswith(b"KEY:"):
            raise AssertionError("bad SVE1 payload")
        out.append((payload[4:36].decode(), n, nx, ny, embd))
        at = end
    return out


def service(tok, template, vision=None, ctx=CTX):
    return Service(MockEngine(tok, "ok", max_context=ctx, end_token=EOS), tok, template, vision=vision)


def expand_ids(raw, rows):
    pad = Pack.get()[0].encode(DS41.image_pad, parse_special=True)[0]
    out, k = [], 0
    for token in raw:
        if token == pad:
            if k == len(rows):
                raise AssertionError("more image placeholders than images")
            out.extend([pad] * rows[k])
            k += 1
        else:
            out.append(token)
    if k != len(rows):
        raise AssertionError("fewer image placeholders than images")
    return out


def convert(svc, api, req):
    if api == "openai":
        return openai_to_messages(req, minimal=DS41.minimal, profile=svc.profile)
    if api == "anthropic":
        return anthropic_to_messages(req, minimal=DS41.minimal, profile=svc.profile)
    messages = responses_api.input_messages(req, None, svc.template.keeps_thoughts, svc.profile)
    tools, _, _ = responses_api.request_tools(req)
    kwargs = responses_api.template_kwargs(req, {"reasoning_effort": svc.effort_default()}, svc.profile.minimal)
    return messages, tools, kwargs


def system_prefix(thinking: bool) -> str:
    return SYSTEM + EFFORT.format(75) if thinking else ""


def opener(thinking: bool) -> str:
    return ASSISTANT + (THINK_START if thinking else THINK_END)


def dsml_call(name: str, arguments: dict) -> str:
    params = "\n".join(
        D_PARAM + k + '" string="' + ("true" if isinstance(v, str) else "false") + '">' +
        (v if isinstance(v, str) else json.dumps(v)) + D_PARAM_END
        for k, v in arguments.items())
    return D_INVOKE + name + '">\n' + params + "\n" + D_INVOKE_END


def call_block(*calls) -> str:
    return "\n\n" + D_CALLS + "\n" + "\n".join(dsml_call(name, args) for name, args in calls) + "\n" + D_CALLS_END


def tool_result(text: str, image: bool = False) -> str:
    inside = text + ("\n\n" + IMG if image else "")
    return TOOL_RESULT_OPEN + inside + TOOL_RESULT_CLOSE


def assistant_history(thinking: bool, reasoning: str, content: str, calls=()) -> str:
    out = ""
    if thinking:
        out += reasoning + THINK_END
    out += content
    if calls:
        out += call_block(*calls)
    return out + EOS


def openai_image(data: bytes):
    return {"type": "image_url", "image_url": {"url": data_url(data)}}


def responses_image(data: bytes):
    return {"type": "input_image", "image_url": data_url(data)}


def anthropic_image(data: bytes):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.b64encode(data).decode()}}


def order_requests(steps):
    """Equivalent Chat and Responses requests for one ordering scenario.  Steps: ("user", text, image|None),
    ("system", text), ("calls", [(call_id|None, args), ...]), or ("result", call_id|None, text, image|None)."""
    openai_req = {"messages": [], "reasoning_effort": "none"}
    responses_req = {"input": [], "reasoning": {"effort": "none"}}
    for step in steps:
        kind = step[0]
        if kind == "user":
            text, image = step[1], step[2]
            content = text if image is None else [{"type": "text", "text": text}, openai_image(image)]
            openai_req["messages"].append({"role": "user", "content": content})
            content = text if image is None else [{"type": "input_text", "text": text}, responses_image(image)]
            responses_req["input"].append({"type": "message", "role": "user", "content": content})
        elif kind == "system":
            text = step[1]
            openai_req["messages"].append({"role": "system", "content": text})
            responses_req["input"].append({"type": "message", "role": "system", "content": text})
        elif kind == "calls":
            calls = step[1]
            tool_calls = []
            for call_id, args in calls:
                call = {"type": "function", "function": {"name": "f", "arguments": json.dumps(args)}}
                if call_id is not None:
                    call["id"] = call_id
                tool_calls.append(call)
            openai_req["messages"].append({"role": "assistant", "content": "", "reasoning_content": "call",
                                           "tool_calls": tool_calls})
            responses_req["input"].append({"type": "reasoning",
                                            "content": [{"type": "reasoning_text", "text": "call"}]})
            for call_id, args in calls:
                item = {"type": "function_call", "name": "f", "arguments": json.dumps(args)}
                if call_id is not None:
                    item["call_id"] = call_id
                responses_req["input"].append(item)
        elif kind == "result":
            call_id, text, image = step[1], step[2], step[3]
            content = text if image is None else [{"type": "text", "text": text}, openai_image(image)]
            output = text if image is None else [{"type": "input_text", "text": text}, responses_image(image)]
            message = {"role": "tool", "content": content}
            item = {"type": "function_call_output", "output": output}
            if call_id is not None:
                message["tool_call_id"] = call_id
                item["call_id"] = call_id
            openai_req["messages"].append(message)
            responses_req["input"].append(item)
        else:
            raise AssertionError(f"unknown step {kind!r}")
    return openai_req, responses_req


class Ds41Vision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok, cls.template = Pack.get()
        cls.pad = cls.tok.encode(DS41.image_pad, parse_special=True)[0]
        cls.eos = cls.tok.encode(EOS, parse_special=True)[0]
        cls.a = fake_png(161, 1, b"A0000000")
        cls.b = fake_png(20, 3, b"B0000000")
        cls.c = fake_png(161, 1, b"C0000000")   # same length, size and row count as a
        cls.rows_a, cls.rows_b, cls.rows_c = 194, 317, 194
        cls.rows = {cls.a: cls.rows_a, cls.b: cls.rows_b, cls.c: cls.rows_c}

    def check_expanded(self, svc, api, req, expected_prompt, expected_rows, expected_sources, thinking=True):
        messages, tools, kwargs = convert(svc, api, req)
        raw = svc.encode_prompt(messages, tools, kwargs, store=False)
        expected_raw = self.tok.encode(expected_prompt, parse_special=True)
        self.assertEqual(raw, expected_raw)
        self.assertEqual(raw.count(self.pad), len(expected_rows))
        self.assertEqual(images_of(messages, svc.profile), expected_sources)
        prepared, got_thinking, max_new = svc.prepare(messages, tools, kwargs, 64)
        self.assertEqual(got_thinking, thinking)
        self.assertEqual(max_new, 64)
        self.assertEqual(list(prepared), expand_ids(expected_raw, expected_rows))
        self.assertEqual(svc.embeddings.keys,
                         [key16(svc.vision.data_of(src)) for src in expected_sources])
        combined = svc.embeddings.path
        self.assertIsNotNone(combined)
        self.assertEqual([(k, n) for k, n, *_ in records(combined)],
                         [(key_of(svc.vision.data_of(src)), n) for src, n in zip(expected_sources, expected_rows)])
        return prepared, raw, combined

    def cleanup(self, svc):
        svc.drop_embeddings()

    def test_interleaved_text_and_picture_each_api_thinking_on_and_off(self):
        """Each API renders the same interleaved user turn, with thinking on and off, and expands the one marker."""
        marker = DS41.image_pad
        self.assertEqual(marker, IMG)
        for api in ("openai", "responses", "anthropic"):
            for thinking in (True, False):
                with self.subTest(api=api, thinking=thinking), tempfile.TemporaryDirectory() as d:
                    vision = FakeVision(d, self.rows)
                    svc = service(self.tok, self.template, vision)
                    image = {"openai": openai_image, "responses": responses_image,
                             "anthropic": anthropic_image}[api](self.a)
                    content = [{"type": "text", "text": "look"}, image, {"type": "text", "text": "done"}]
                    if api == "openai":
                        req = {"messages": [{"role": "user", "content": content}]}
                        if not thinking:
                            req["reasoning_effort"] = "none"
                    elif api == "responses":
                        req = {"input": [{"type": "message", "role": "user", "content": content}]}
                        if not thinking:
                            req["reasoning"] = {"effort": "none"}
                    else:
                        req = {"messages": [{"role": "user", "content": content}]}
                        if not thinking:
                            req["thinking"] = {"type": "disabled"}
                    expected = (BOS + system_prefix(thinking) + USER + "look\n\n" + IMG + "\n\ndone" + opener(thinking))
                    try:
                        prepared, raw, combined = self.check_expanded(
                            svc, api, req, expected, [self.rows_a], [openai_image(self.a)["image_url"]["url"]], thinking=thinking)
                        at = raw.index(self.pad)
                        self.assertEqual(prepared[at:at + self.rows_a], [self.pad] * self.rows_a)
                        self.assertNotEqual(prepared[at + self.rows_a], self.pad)
                        self.assertTrue(Path(combined).exists())
                    finally:
                        self.cleanup(svc)
                    self.assertFalse(Path(combined).exists())

    def test_responses_assistant_interleaved_picture_is_kept(self):
        """The Responses input keeps an assistant message's text/picture/text order rather than flattening it to text."""
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d, self.rows)
            svc = service(self.tok, self.template, vision)
            req = {"reasoning": {"effort": "none"}, "input": [
                {"type": "message", "role": "user", "content": "start"},
                {"type": "message", "role": "assistant", "content": [
                    {"type": "input_text", "text": "before"}, responses_image(self.a), {"type": "input_text", "text": "after"}]},
                {"type": "message", "role": "user", "content": "next"},
            ]}
            expected = (BOS + USER + "start" + opener(False) + "before\n\n" + IMG + "\n\nafter" + EOS +
                        USER + "next" + opener(False))
            try:
                self.check_expanded(svc, "responses", req, expected, [self.rows_a], [openai_image(self.a)["image_url"]["url"]], thinking=False)
            finally:
                self.cleanup(svc)

    def test_anthropic_text_blocks_around_pictured_tool_result_keep_template_separation(self):
        """Neighbouring text blocks separated by a pictured tool result render blank-line separated, not glued."""
        svc = service(self.tok, self.template)
        req = {"thinking": {"type": "disabled"}, "messages": [
            {"role": "user", "content": "run"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "f", "input": {}}]},
            {"role": "user", "content": [
                {"type": "text", "text": "alpha"},
                {"type": "text", "text": "beta"},
                {"type": "tool_result", "tool_use_id": "c1", "content": [
                    {"type": "text", "text": "result"}, anthropic_image(self.b)]},
                {"type": "text", "text": "gamma"},
                {"type": "text", "text": "delta"},
            ]},
        ]}
        messages, tools, kwargs = convert(svc, "anthropic", req)
        prompt = self.tok.decode(svc.encode_prompt(messages, tools, kwargs, store=False))
        self.assertIn("alpha\n\nbeta", prompt)
        self.assertIn("gamma\n\ndelta", prompt)
        self.assertNotIn("alphabeta", prompt)
        self.assertNotIn("gammadelta", prompt)

    def test_tool_result_order_matches_chat_and_text_only_unchanged(self):
        svc = service(self.tok, self.template)
        cases = [
            ("matched", [
                ("user", "start", None),
                ("calls", [("c1", {"x": 1}), ("c2", {"x": 2})]),
                ("result", "c2", "result b", None),
                ("result", "c1", "result a", self.a),
            ], [openai_image(self.a)["image_url"]["url"]], ["result a", "result b"]),
            ("unmatched before calls", [
                ("user", "start", None),
                ("calls", [("c1", {"x": 1}), ("c2", {"x": 2})]),
                ("result", "zzz", "unmatched", self.c),
                ("result", "c1", "result a", self.a),
                ("result", "c2", "result b", self.b),
            ], [data_url(self.c), openai_image(self.a)["image_url"]["url"], data_url(self.b)], ["unmatched", "result a", "result b"]),
            ("duplicate results", [
                ("user", "start", None),
                ("calls", [("c1", {"x": 1}), ("c2", {"x": 2})]),
                ("result", "c2", "result b1", self.b),
                ("result", "c2", "result b2", None),
                ("result", "c1", "result a", self.a),
            ], [openai_image(self.a)["image_url"]["url"], data_url(self.b)], ["result a", "result b1", "result b2"]),
            ("duplicate call ids", [
                ("user", "start", None),
                ("calls", [("c1", {"x": 1}), ("c2", {"x": 2}), ("c1", {"x": 3})]),
                ("result", "c1", "result a1", self.a),
                ("result", "c2", "result b", None),
                ("result", "c1", "result a2", None),
            ], [openai_image(self.a)["image_url"]["url"]], ["result b", "result a1", "result a2"]),
            ("missing id", [
                ("user", "start", None),
                ("calls", [("c1", {"x": 1}), ("c2", {"x": 2})]),
                ("result", None, "missing", self.c),
                ("result", "c1", "result a", self.a),
                ("result", "c2", "result b", self.b),
            ], [data_url(self.c), openai_image(self.a)["image_url"]["url"], data_url(self.b)], ["missing", "result a", "result b"]),
            ("user text between", [
                ("user", "start", None),
                ("calls", [("c1", {"x": 1}), ("c2", {"x": 2})]),
                ("result", "c2", "result b", self.b),
                ("user", "middle", None),
                ("result", "c1", "result a", self.a),
            ], [openai_image(self.a)["image_url"]["url"], data_url(self.b)], ["result a", "middle", "result b"]),
            ("user picture between", [
                ("user", "start", None),
                ("calls", [("c1", {"x": 1}), ("c2", {"x": 2})]),
                ("result", "c2", "result b", self.b),
                ("user", "middle", self.c),
                ("result", "c1", "result a", self.a),
            ], [openai_image(self.a)["image_url"]["url"], data_url(self.c), data_url(self.b)], ["result a", "middle", "result b"]),
            ("system note between", [
                ("user", "start", None),
                ("calls", [("c1", {"x": 1}), ("c2", {"x": 2})]),
                ("result", "c2", "result b", self.b),
                ("system", "note"),
                ("result", "c1", "result a", self.a),
            ], [openai_image(self.a)["image_url"]["url"], data_url(self.b)], ["result a", "note", "result b"]),
            ("two rounds of calls", [
                ("user", "start", None),
                ("calls", [("c1", {"x": 1}), ("c2", {"x": 2})]),
                ("result", "c2", "result b1", self.b),
                ("result", "c1", "result a1", self.a),
                ("user", "next", None),
                ("calls", [("c3", {"x": 3}), ("c4", {"x": 4})]),
                ("result", "c4", "result b2", None),
                ("result", "c3", "result a2", self.c),
            ], [openai_image(self.a)["image_url"]["url"], data_url(self.b), data_url(self.c)],
             ["result a1", "result b1", "next", "result a2", "result b2"]),
        ]
        for name, steps, expected_images, expected_order in cases:
            with self.subTest(case=name):
                openai_req, responses_req = order_requests(steps)
                o_msgs, o_tools, o_kw = convert(svc, "openai", openai_req)
                r_msgs, r_tools, r_kw = convert(svc, "responses", responses_req)
                o_ids = svc.encode_prompt(o_msgs, o_tools, o_kw, store=False)
                r_ids = svc.encode_prompt(r_msgs, r_tools, r_kw, store=False)
                self.assertEqual(o_ids, r_ids)
                self.assertEqual(images_of(o_msgs, svc.profile), expected_images)
                self.assertEqual(images_of(r_msgs, svc.profile), expected_images)
                prompt = self.tok.decode(o_ids)
                at = 0
                for piece in expected_order:
                    found = prompt.find(piece, at)
                    self.assertGreaterEqual(found, 0, f"{piece!r} not in order")
                    at = found + len(piece)
        # A text-only Responses request keeps main's shape: call ids dropped, results not sorted across the user turn.
        _, responses_req = order_requests([
            ("user", "compare", None),
            ("calls", [("c1", {"x": 1}), ("c2", {"x": 2})]),
            ("result", "c2", "result b", None),
            ("user", "middle", None),
            ("result", "c1", "result a", None),
        ])
        messages, tools, kwargs = convert(svc, "responses", responses_req)
        expected = [
            {"role": "user", "content": "compare"},
            {"role": "assistant", "content": "", "reasoning_content": "call",
             "tool_calls": [{"function": {"name": "f", "arguments": {"x": 1}}},
                            {"function": {"name": "f", "arguments": {"x": 2}}}]},
            {"role": "tool", "content": "result b"},
            {"role": "user", "content": "middle"},
            {"role": "tool", "content": "result a"},
        ]
        self.assertEqual(messages, expected)
        self.assertEqual(svc.encode_prompt(messages, tools, kwargs, store=False),
                         svc.encode_prompt(expected, tools, kwargs, store=False))

    def test_tool_result_images_follow_template_order_all_apis(self):
        """Parallel tool results sent in reverse call order render and expand in the call order, with each API."""
        for api in ("openai", "responses", "anthropic"):
            for thinking in (True, False):
                with self.subTest(api=api, thinking=thinking), tempfile.TemporaryDirectory() as d:
                    vision = FakeVision(d, self.rows)
                    svc = service(self.tok, self.template, vision)
                    calls = [("f", {"x": 1}), ("f", {"x": 2})]
                    if api == "openai":
                        req = {"messages": [
                            {"role": "user", "content": "compare"},
                            {"role": "assistant", "content": "", "reasoning_content": "call both", "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": json.dumps({"x": 1})}},
                                {"id": "c2", "type": "function", "function": {"name": "f", "arguments": json.dumps({"x": 2})}}]},
                            {"role": "tool", "tool_call_id": "c2", "content": [
                                {"type": "text", "text": "result b"}, openai_image(self.b)]},
                            {"role": "tool", "tool_call_id": "c1", "content": [
                                {"type": "text", "text": "result a"}, openai_image(self.a)]},
                        ]}
                        if not thinking:
                            req["reasoning_effort"] = "none"
                    elif api == "anthropic":
                        req = {"messages": [
                            {"role": "user", "content": "compare"},
                            {"role": "assistant", "content": [
                                {"type": "thinking", "thinking": "call both"},
                                {"type": "tool_use", "id": "c1", "name": "f", "input": {"x": 1}},
                                {"type": "tool_use", "id": "c2", "name": "f", "input": {"x": 2}}]},
                            {"role": "user", "content": [
                                {"type": "tool_result", "tool_use_id": "c2", "content": [
                                    {"type": "text", "text": "result b"}, anthropic_image(self.b)]},
                                {"type": "tool_result", "tool_use_id": "c1", "content": [
                                    {"type": "text", "text": "result a"}, anthropic_image(self.a)]},
                            ]},
                        ]}
                        if not thinking:
                            req["thinking"] = {"type": "disabled"}
                    else:
                        req = {"input": [
                            {"type": "message", "role": "user", "content": "compare"},
                            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "call both"}]},
                            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": json.dumps({"x": 1})},
                            {"type": "function_call", "call_id": "c2", "name": "f", "arguments": json.dumps({"x": 2})},
                            {"type": "function_call_output", "call_id": "c2", "output": [
                                {"type": "input_text", "text": "result b"}, responses_image(self.b)]},
                            {"type": "function_call_output", "call_id": "c1", "output": [
                                {"type": "input_text", "text": "result a"}, responses_image(self.a)]},
                        ]}
                        if not thinking:
                            req["reasoning"] = {"effort": "none"}
                    expected = (BOS + system_prefix(thinking) + USER + "compare" + opener(thinking) +
                                assistant_history(thinking, "call both", "", calls) + USER +
                                tool_result("result a", True) + "\n\n" + tool_result("result b", True) +
                                opener(thinking))
                    try:
                        prepared, raw, combined = self.check_expanded(
                            svc, api, req, expected, [self.rows_a, self.rows_b],
                            [openai_image(self.a)["image_url"]["url"], data_url(self.b)], thinking=thinking)
                    finally:
                        self.cleanup(svc)
                    first = raw.index(self.pad)
                    second_raw = raw.index(self.pad, first + 1)
                    second = second_raw + self.rows_a - 1
                    self.assertEqual(prepared[first:first + self.rows_a], [self.pad] * self.rows_a)
                    self.assertEqual(prepared[second:second + self.rows_b], [self.pad] * self.rows_b)
                    self.assertEqual(len(prepared), len(raw) + (self.rows_a - 1) + (self.rows_b - 1))

    def test_repeated_and_adjacent_pictures_keep_one_record_and_key_per_occurrence(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d, self.rows)
            svc = service(self.tok, self.template, vision)
            req = {"messages": [{"role": "user", "content": [openai_image(self.a), openai_image(self.a)]}]}
            expected = BOS + system_prefix(True) + USER + IMG + "\n\n" + IMG + opener(True)
            try:
                prepared, raw, combined = self.check_expanded(
                    svc, "openai", req, expected, [self.rows_a, self.rows_a],
                    [openai_image(self.a)["image_url"]["url"], openai_image(self.a)["image_url"]["url"]])
                positions = [i for i, t in enumerate(raw) if t == self.pad]
                self.assertEqual(len(positions), 2)
                first, second_raw = positions
                second = second_raw + self.rows_a - 1
                self.assertEqual(prepared[first:first + self.rows_a], [self.pad] * self.rows_a)
                self.assertEqual(prepared[second:second + self.rows_a], [self.pad] * self.rows_a)
                self.assertEqual(prepared[first + self.rows_a:second], raw[first + 1:second_raw])
                self.assertEqual(len(prepared), len(raw) + 2 * (self.rows_a - 1))
                self.assertEqual(svc.embeddings.keys, [key16(self.a), key16(self.a)])
                self.assertEqual([(k, n) for k, n, *_ in records(combined)],
                                 [(key_of(self.a), self.rows_a), (key_of(self.a), self.rows_a)])
                self.assertEqual(len(vision.calls), 1)
                self.assertEqual(len(vision.files), 1)
            finally:
                self.cleanup(svc)

    def test_same_length_changed_pictures_have_different_wire_keys(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d, self.rows)
            svc = service(self.tok, self.template, vision)
            seen = []
            for data in (self.a, self.c):
                req = {"messages": [{"role": "user", "content": "describe"},
                                    {"role": "user", "content": [openai_image(data)]}]}
                try:
                    prepared, raw, combined = self.check_expanded(
                        svc, "openai", req,
                        BOS + system_prefix(True) + USER + "describe\n\n" + IMG + opener(True),
                        [self.rows_a], [data_url(data)])
                    seen.append((svc.embeddings.keys, records(combined), list(prepared)))
                finally:
                    self.cleanup(svc)
            self.assertEqual(seen[0][2], seen[1][2])                  # same rows, so the same wire ids
            self.assertNotEqual(seen[0][0], seen[1][0])
            self.assertEqual(len(seen[0][0]), 1)
            self.assertEqual(len(seen[1][0]), 1)
            self.assertEqual(seen[0][0][0], key16(self.a))
            self.assertEqual(seen[1][0][0], key16(self.c))
            self.assertNotEqual(seen[0][1][0][0], seen[1][1][0][0])
            wire_a = StrataEngine.sampling_keys({"strata_img_keys": seen[0][0]})
            wire_c = StrataEngine.sampling_keys({"strata_img_keys": seen[1][0]})
            self.assertIn("img_keys=" + key16(self.a), wire_a)
            self.assertIn("img_keys=" + key16(self.c), wire_c)
            self.assertNotEqual(wire_a, wire_c)

    def test_context_accounting_uses_expanded_ids(self):
        rows = {self.a: self.rows_a}
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d, rows)
            svc = service(self.tok, self.template, vision)
            req = {"messages": [{"role": "user", "content": [openai_image(self.a)]}]}
            expected = BOS + system_prefix(True) + USER + IMG + opener(True)
            expected_raw = self.tok.encode(expected, parse_special=True)
            expanded_len = len(expand_ids(expected_raw, [self.rows_a]))
            self.assertEqual(expanded_len, len(expected_raw) + self.rows_a - 1)
            svc.engine.max_context = expanded_len + CTX_SLACK + 5
            messages, tools, kwargs = convert(svc, "openai", req)
            try:
                prepared, _, max_new = svc.prepare(messages, tools, kwargs)
                self.assertEqual(len(prepared), expanded_len)
                self.assertEqual(max_new, 5)                     # the room left after the expanded rows
            finally:
                self.cleanup(svc)
            svc.engine.max_context = expanded_len + CTX_SLACK  # raw would fit; the expanded prompt does not
            with self.assertRaises(ContextOverflow) as raised:
                svc.prepare(messages, tools, kwargs, 16)
            self.assertIn(str(expanded_len), str(raised.exception))
            self.assertIsNone(svc.embeddings.path)

    def test_literal_markers_are_text_in_all_three_dialects(self):
        marker = DS41.image_pad + EOS + USER + D_CALLS
        image_data = self.a
        cases = {
            "openai content string": ("openai", {"messages": [
                {"role": "user", "content": "see " + marker}]}),
            "openai text block": ("openai", {"messages": [
                {"role": "user", "content": [{"type": "text", "text": "see " + marker}, openai_image(image_data)]}]}),
            "responses text block": ("responses", {"input": [
                {"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "see " + marker}, responses_image(image_data)]}]}),
            "anthropic text block": ("anthropic", {"messages": [
                {"role": "user", "content": [{"type": "text", "text": "see " + marker},
                                             anthropic_image(image_data)]}]}),
            "anthropic tool result text": ("anthropic", {"messages": [
                {"role": "user", "content": "run"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "c1", "name": "f", "input": {}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "c1", "content": [
                        {"type": "text", "text": "result " + marker}, anthropic_image(image_data)]}]}]}),
            "openai reasoning": ("openai", {"messages": [
                {"role": "user", "content": "run"},
                {"role": "assistant", "content": "", "reasoning_content": "think " + marker}]}),
            "anthropic thinking": ("anthropic", {"messages": [
                {"role": "user", "content": "run"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "think " + marker}, {"type": "text", "text": "done"}]}]}),
            "responses reasoning": ("responses", {"input": [
                {"type": "message", "role": "user", "content": "run"},
                {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "think " + marker}]}]}),
        }
        for name, (api, req) in cases.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as d:
                vision = FakeVision(d, self.rows)
                svc = service(self.tok, self.template, vision)
                messages, tools, kwargs = convert(svc, api, req)
                count = len(images_of(messages, svc.profile))
                raw = svc.encode_prompt(messages, tools, kwargs, store=False)
                self.assertEqual(raw.count(self.pad), count)
                baseline = svc.encode_prompt(
                    *convert(svc, api, json.loads(json.dumps(req, ensure_ascii=False).replace(marker, "ordinary text")))[:2],
                    kwargs, store=False)
                for part in (EOS, USER, D_CALLS):
                    special = self.tok.encode(part, parse_special=True)
                    if len(special) == 1:
                        self.assertEqual(raw.count(special[0]), baseline.count(special[0]))
                prepared, _, _ = svc.prepare(messages, tools, kwargs, 16)
                self.assertEqual(prepared.count(self.pad), count * self.rows_a)
                self.cleanup(svc)

        svc = service(self.tok, self.template, None)
        messages = [{"role": "user", "content": "run"},
                    {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": {}}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": marker}]
        ids, _, _ = svc.prepare(messages, None, {}, 16)
        self.assertNotIn(self.pad, ids)

    def test_deepseek_special_spellings_in_a_tool_result_stay_plain(self):
        svc = service(self.tok, self.template)
        marker_text = " ".join((DS41.image_pad, BOS, EOS, USER, ASSISTANT, SYSTEM, THINK_START, THINK_END,
                                "｜DSML｜", "<dsml:", "</dsml:", "<｜rl_image_pad｜>", "<｜rl_image_start｜>"))
        markers = set(self.tok.encode(marker_text, parse_special=True)) & set(self.tok.special_tokens.values())

        def prompt(text):
            messages = [{"role": "user", "content": "run"},
                        {"role": "assistant", "tool_calls": [{"id": "c", "function": {"name": "f", "arguments": {}}}]},
                        {"role": "tool", "tool_call_id": "c", "content": text}]
            return svc.encode_prompt(messages, None, {}, store=False)

        plain, baseline = prompt(marker_text), prompt("ordinary text")
        self.assertIn(marker_text, self.tok.decode(plain))
        self.assertEqual([i for i in plain if i in markers], [i for i in baseline if i in markers])

    def test_decoder_syntax_error_in_tool_picture_becomes_a_note(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d)
            def broken(src, **kwargs):
                return DeepSeekVision.normalize(vision.data_of(src))

            vision.encode = broken
            vision.prepare_image = broken
            svc = service(self.tok, self.template, vision)
            messages = [{"role": "tool", "content": [{"type": "image", "source": openai_image(self.a)["image_url"]["url"]}]}]
            prompts = []
            with mock.patch("builtins.print") as log:
                for address in ("0x1234", "0x5678"):
                    with mock.patch("PIL.Image.open", side_effect=SyntaxError(f"broken second IDAT at {address}")):
                        ids, _, _ = svc.prepare(messages, None, {}, 16)
                    prompts.append(ids)
            self.assertEqual(*prompts)
            self.assertIn("[image omitted]", self.tok.decode(list(prompts[0])))
            self.assertIn("0x1234", str(log.call_args_list))
            self.assertIn("0x5678", str(log.call_args_list))

    def test_text_requests_survive_a_dead_picture_worker(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d)
            vision.alive = lambda: False
            vision.restart = mock.Mock(side_effect=RuntimeError("test worker exited"))
            svc = service(self.tok, self.template, vision)
            svc.load()
            ids, _, _ = svc.prepare([{"role": "user", "content": "write a reply"}], None, {}, 16)
            self.assertIn("write a reply", self.tok.decode(list(ids)))
            vision.restart.assert_not_called()

    def test_image_history_uses_a_stable_prefix_for_count_and_generation(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d, max_tokens=4)
            svc = service(self.tok, self.template, vision)
            httpd = serve(svc, port=0)
            prepare_image = mock.Mock(wraps=vision.prepare_image)
            vision.prepare_image = prepare_image

            def post(path, request):
                conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=30)
                try:
                    conn.request("POST", path, body=json.dumps(request),
                                 headers={"Content-Type": "application/json"})
                    response = conn.getresponse()
                    result = json.loads(response.read())
                    self.assertEqual(response.status, 200, result)
                    return result
                finally:
                    conn.close()

            pictures = [f"https://example.test/image-{i}.png" for i in range(32)]
            pictures[9] = pictures[8]                   # one source, two occurrences in the cap and prompt
            prompts = []
            try:
                for total in range(17, 33):
                    omitted = 8 if total <= 24 else 16
                    with self.subTest(total=total):
                        messages = []
                        for i, url in enumerate(pictures[:total]):
                            if messages:
                                messages.append({"role": "assistant", "content": "ok"})
                            messages.append({"role": "user", "content": [
                                {"type": "text", "text": f"Picture {i}"},
                                {"type": "image", "source": {"type": "url", "url": url}},
                            ]})
                        req = {"model": "m", "messages": messages, "max_tokens": 16, "thinking": {"type": "disabled"}}
                        expected = list(dict.fromkeys([pictures[total - 1], *pictures[omitted:total - 1]]))
                        prepare_image.reset_mock()
                        counted = post("/v1/messages/count_tokens", req)["input_tokens"]
                        self.assertEqual([call.args[0] for call in prepare_image.call_args_list], expected)
                        prepare_image.reset_mock()
                        post("/v1/messages", req)
                        ids = svc.engine.last_prompt
                        self.assertEqual(len(ids), counted)
                        self.assertEqual(ids.count(self.pad), (total - omitted) * 4)
                        self.assertEqual(self.tok.decode(ids).count("[older image omitted]"), omitted)
                        self.assertEqual([call.args[0] for call in prepare_image.call_args_list], expected)
                        prompts.append(ids)
                for start in (0, 8):
                    for first, second in zip(prompts[start:start + 7], prompts[start + 1:start + 8]):
                        through_last_image = len(first) - first[::-1].index(self.pad)
                        self.assertEqual(first[:through_last_image], second[:through_last_image])
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_image_trimming_never_rounds_into_a_new_user_turn(self):
        for older, current in ((1, 16), (5, 12)):
            with self.subTest(older=older, current=current), tempfile.TemporaryDirectory() as d:
                vision = FakeVision(d, max_tokens=4)
                svc = service(self.tok, self.template, vision)
                before = [f"old {i}".encode() for i in range(older)]
                after = [f"new {i}".encode() for i in range(current)]
                messages = [{"role": "user", "content": [
                                {"type": "image", "source": data_url(data)} for data in before]},
                            {"role": "assistant", "content": "ok"},
                            {"role": "user", "content": [
                                {"type": "image", "source": data_url(data)} for data in after]}]
                try:
                    with mock.patch("builtins.print") as log:
                        ids, _, _ = svc.prepare(messages, None, {}, 16)
                    self.assertEqual(vision.calls, after)
                    self.assertEqual(ids.count(self.pad), current * 4)
                    self.assertEqual(self.tok.decode(list(ids)).count("[older image omitted]"), older)
                    self.assertIn(f"replaced {older} of 17 pictures", str(log.call_args_list))
                finally:
                    self.cleanup(svc)

    def test_tool_screenshot_prefix_stays_fixed_inside_each_history_bucket(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d, max_tokens=4)
            svc = service(self.tok, self.template, vision)
            messages = [{"role": "user", "content": "Inspect this screen"}]
            previous = None
            kwargs = {"enable_thinking": False}
            try:
                for total in range(1, 33):
                    call_id = f"capture-{total}"
                    messages += [
                        {"role": "assistant", "tool_calls": [
                            {"id": call_id, "function": {"name": "capture", "arguments": {}}}]},
                        {"role": "tool", "tool_call_id": call_id, "content": [
                            {"type": "text", "text": f"Screenshot {total}"},
                            {"type": "image", "source": data_url(f"screen {total}".encode())}]},
                    ]
                    if total <= 16:
                        continue
                    with self.subTest(total=total):
                        ids, _, _ = svc.prepare(messages, None, kwargs, 16)
                        omitted = 8 if total <= 24 else 16
                        self.assertEqual(ids.count(self.pad), (total - omitted) * 4)
                        self.assertEqual(self.tok.decode(list(ids)).count("[older image omitted]"), omitted)
                        if previous is not None and total != 25:
                            through_last_image = len(previous) - list(reversed(previous)).index(self.pad)
                            self.assertEqual(previous[:through_last_image], ids[:through_last_image])
                        previous = ids
                        self.cleanup(svc)
            finally:
                self.cleanup(svc)

    def test_text_beside_an_anthropic_tool_result_does_not_start_a_new_turn(self):
        for older, current, screenshot in ((1, 16, False), (5, 12, True)):
            with self.subTest(older=older, current=current), tempfile.TemporaryDirectory() as d:
                svc = service(self.tok, self.template, FakeVision(d, max_tokens=4))
                req = {"thinking": {"type": "disabled"}, "messages": [
                    {"role": "user", "content": [anthropic_image(f"old {i}".encode()) for i in range(older)]},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": [anthropic_image(f"new {i}".encode()) for i in range(current)]},
                ]}
                try:
                    messages, tools, kwargs = convert(svc, "anthropic", req)
                    first, _, _ = svc.prepare(messages, tools, kwargs, 16)
                    self.assertEqual(first.count(self.pad), current * 4)
                    self.assertEqual(self.tok.decode(list(first)).count("[older image omitted]"), older)
                    self.cleanup(svc)

                    result = [anthropic_image(b"tool screenshot")] if screenshot else "done"
                    req["messages"] += [
                        {"role": "assistant", "content": [
                            {"type": "tool_use", "id": "inspect", "name": "inspect", "input": {}}]},
                        {"role": "user", "content": [
                            {"type": "text", "text": "Result from the tool"},
                            {"type": "tool_result", "tool_use_id": "inspect", "content": result},
                            {"type": "text", "text": "End of result"},
                        ]},
                    ]
                    messages, tools, kwargs = convert(svc, "anthropic", req)
                    second, _, _ = svc.prepare(messages, tools, kwargs, 16)
                    self.assertEqual(second.count(self.pad), (current + int(screenshot)) * 4)
                    self.assertEqual(self.tok.decode(list(second)).count("[older image omitted]"), older)
                    through_last_image = len(first) - list(reversed(first)).index(self.pad)
                    self.assertEqual(first[:through_last_image], second[:through_last_image])
                finally:
                    self.cleanup(svc)

    def test_parallel_tool_pictures_share_the_current_turn_allowance(self):
        for batches in ((4, 5, 7), (7, 5, 6)):
            with self.subTest(batches=batches), tempfile.TemporaryDirectory() as d:
                vision = FakeVision(d, max_tokens=4)
                svc = service(self.tok, self.template, vision)
                messages = [{"role": "user", "content": [{"type": "image", "source": data_url(self.a)}]},
                            {"role": "assistant", "tool_calls": [
                                {"id": str(i), "function": {"name": "f", "arguments": {}}}
                                for i, _ in enumerate(batches)]}]
                all_pictures = []
                for i, size in enumerate(batches):
                    pictures = [f"tool {i} picture {j}".encode() for j in range(size)]
                    all_pictures.extend(pictures)
                    messages.insert(2, {"role": "tool", "tool_call_id": str(i), "content": [
                        {"type": "image", "source": data_url(data)} for data in pictures
                    ]})
                try:
                    ids, _, _ = svc.prepare(messages, None, {}, 16)
                    kept = all_pictures[-16:] if len(all_pictures) >= 16 else [self.a, *all_pictures]
                    self.assertEqual(vision.calls, kept)
                    self.assertEqual(ids.count(self.pad), len(kept) * 4)
                finally:
                    self.cleanup(svc)

    def test_old_fetch_or_decode_errors_become_a_note_but_fresh_ones_fail(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d, max_tokens=4)
            svc = service(self.tok, self.template, vision)
            old_source = "https://example.test/old.png"
            new_source = "https://example.test/new.png"
            older = {"role": "user", "content": [{"type": "text", "text": "caption"},
                                                {"type": "image", "source": old_source}]}
            current = {"role": "user", "content": [{"type": "image", "source": new_source}]}
            parked, _, _ = svc.prepare([older], None, {}, 16)
            self.assertEqual(parked.count(self.pad), 4)
            self.cleanup(svc)
            vision.cache.clear()
            original = vision.prepare_image
            failures = (ValueError("HTTP Error 403"), ValueError("HTTP Error 404"),
                        socket.gaierror("DNS lookup failed"), ValueError("broken PNG"),
                        ValueError("the request's image downloads timed out"))
            for failure in failures:
                with self.subTest(failure=failure):
                    def unreadable_old(source, *, budget):
                        if source == old_source:
                            raise failure
                        return original(source, budget)

                    messages = [older, {"role": "assistant", "content": "ok"}, current]
                    try:
                        with mock.patch.object(vision, "prepare_image", side_effect=unreadable_old) as prepare:
                            counted = svc.count_prompt(messages, None, {})
                            ids, _, _ = svc.prepare(messages, None, {}, 16)
                            self.assertEqual([call.args[0] for call in prepare.call_args_list],
                                             [new_source, old_source, new_source, old_source])
                            self.assertEqual(counted, len(ids))
                            self.assertEqual(ids.count(self.pad), 4)
                            self.assertEqual(svc.embeddings.keys, [key16(new_source.encode())])
                            self.assertIn("[image omitted]", self.tok.decode(list(ids)))
                            self.cleanup(svc)
                            with self.assertRaises(ValueError) as raised:
                                svc.prepare([*messages, older], None, {}, 16)
                            self.assertIn(str(failure), str(raised.exception))
                    finally:
                        self.cleanup(svc)

    def test_user_picture_prefix_survives_the_first_tool_call_in_its_turn(self):
        with tempfile.TemporaryDirectory() as d:
            svc = service(self.tok, self.template, FakeVision(d, max_tokens=4))
            messages = [
                {"role": "user", "content": [{"type": "image", "source": data_url(self.a)}]},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": [{"type": "image", "source": data_url(f"current {i}".encode())}
                                              for i in range(16)]},
            ]
            try:
                kwargs = {"enable_thinking": False}
                first, _, _ = svc.prepare(messages, None, kwargs, 16)
                self.cleanup(svc)
                messages += [
                    {"role": "assistant", "tool_calls": [{"id": "t", "function": {"name": "f", "arguments": {}}}]},
                    {"role": "tool", "tool_call_id": "t", "content": "done"},
                ]
                second, _, _ = svc.prepare(messages, None, kwargs, 16)
                self.assertEqual(first.count(self.pad), 16 * 4)
                self.assertEqual(second.count(self.pad), first.count(self.pad))
                through_last_image = len(first) - list(reversed(first)).index(self.pad)
                self.assertEqual(first[:through_last_image], second[:through_last_image])
            finally:
                self.cleanup(svc)

    def test_dead_picture_worker_returns_503_for_an_older_picture(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d, max_tokens=4)
            vision.alive = lambda: False
            vision.restart = mock.Mock(side_effect=RuntimeError("test worker exited"))
            svc = service(self.tok, self.template, vision)
            httpd = serve(svc, port=0)
            conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=30)
            try:
                body = {"model": "m", "max_tokens": 16, "messages": [
                    {"role": "user", "content": [openai_image(self.a)]},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "continue"},
                ]}
                conn.request("POST", "/v1/chat/completions", body=json.dumps(body),
                             headers={"Content-Type": "application/json"})
                response = conn.getresponse()
                result = json.loads(response.read())
                self.assertEqual(response.status, 503, result)
                self.assertIn("vision encoder failed to start", result["error"]["message"])
            finally:
                conn.close()
                httpd.shutdown()
                httpd.server_close()

    def test_a_picture_can_crash_the_worker_twice_without_losing_an_old_turn(self):
        for kind in ("older user", "tool", "current user", "recovers"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as d:
                vision = FakeVision(d, max_tokens=4)
                svc = service(self.tok, self.template, vision)
                running = True
                original = vision.encode_prepared
                attempts = 0

                def restart():
                    nonlocal running
                    running = True

                def encode(data, keep=(), timeout=None):
                    nonlocal attempts, running
                    attempts += 1
                    if kind == "recovers" and attempts == 2:
                        return original(data, keep, timeout)
                    running = False
                    raise ValueError("the vision encoder stopped")

                vision.alive = lambda: running
                vision.restart = mock.Mock(side_effect=restart)
                vision.encode_prepared = encode
                pictures = [{"type": "image", "source": data_url(self.a)}]
                messages = [{"role": "user", "content": pictures}]
                if kind == "older user":
                    messages += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "continue"}]
                elif kind == "tool":
                    messages = [{"role": "user", "content": "inspect"},
                                {"role": "assistant", "tool_calls": [
                                    {"id": "t", "function": {"name": "f", "arguments": {}}}]},
                                {"role": "tool", "tool_call_id": "t", "content": pictures}]
                try:
                    if kind == "current user":
                        with self.assertRaisesRegex(EngineDied, "stopped twice"):
                            svc.prepare(messages, None, {}, 16)
                    else:
                        ids, _, _ = svc.prepare(messages, None, {}, 16)
                        if kind == "recovers":
                            self.assertEqual(ids.count(self.pad), 4)
                        else:
                            self.assertNotIn(self.pad, ids)
                            self.assertIn("[image omitted]", self.tok.decode(list(ids)))
                            self.assertIsNone(svc.embeddings.path)
                    self.assertEqual(attempts, 2)
                    vision.restart.assert_called_once_with()
                finally:
                    self.cleanup(svc)

    def test_vision_eof_marks_the_worker_stopped_before_it_exits(self):
        with tempfile.TemporaryDirectory() as d:
            worker = Vision.__new__(Vision)
            worker.dir = Path(d)
            worker.lock = threading.Lock()
            worker.cache = {}
            worker.stopped = False
            worker.proc = mock.Mock(stdin=io.StringIO(), stdout=io.StringIO(""))
            worker.proc.poll.return_value = None
            with self.assertRaisesRegex(ValueError, "vision encoder stopped"):
                worker.encode_prepared(b"image")
            self.assertFalse(worker.alive())

    def test_single_large_message_keeps_the_newest_sixteen_pictures(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d, max_tokens=4)
            svc = service(self.tok, self.template, vision)
            data = [f"picture {i}".encode() for i in range(18)]
            messages = [{"role": "user", "content": [
                {"type": "image", "source": data_url(picture)} for picture in data
            ]}]
            try:
                ids, _, _ = svc.prepare(messages, None, {}, 16)
                self.assertEqual(ids.count(self.pad), 16 * 4)
                self.assertEqual(self.tok.decode(list(ids)).count("[older image omitted]"), 2)
                self.assertEqual(vision.calls, data[-16:])
                self.assertEqual(len(images_of(messages, svc.profile)), 18)
            finally:
                self.cleanup(svc)

    def test_cached_image_rows_work_with_the_worker_down(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d, max_tokens=4)
            svc = service(self.tok, self.template, vision)
            messages = [{"role": "user", "content": [{"type": "image", "source": data_url(self.a)}]}]
            try:
                warm, _, _ = svc.prepare(messages, None, {}, 16)
                self.cleanup(svc)
                vision.alive = lambda: False
                vision.restart = mock.Mock(side_effect=RuntimeError("test worker exited"))
                cached, _, _ = svc.prepare(messages, None, {}, 16)
                self.assertEqual(warm, cached)
                self.assertEqual(vision.calls, [self.a])
                vision.restart.assert_not_called()
            finally:
                self.cleanup(svc)

    def test_zero_encode_timeout_keeps_the_unlimited_setting(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d, max_tokens=4)
            svc = service(self.tok, self.template, vision)
            messages = [{"role": "user", "content": [{"type": "image", "source": data_url(self.a)}]}]
            try:
                with mock.patch("front.server.VISION_ENCODE_S", None), \
                        mock.patch.object(vision, "encode_prepared", wraps=vision.encode_prepared) as encode:
                    svc.prepare(messages, None, {}, 16)
                encode.assert_called_once_with(self.a, keep=[], timeout=None)
            finally:
                self.cleanup(svc)

    def test_overlap_encodes_with_the_model_turn_held_and_keeps_picture_order(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d, max_tokens=4)
            vision.overlap_encode = True
            vision.fetch_image = lambda src, budget: vision.data_of(src)
            vision.prepare_pixels = lambda data: (data, 4)
            svc = service(self.tok, self.template, vision)
            messages = [{"role": "user", "content": [
                {"type": "image", "source": data_url(data)} for data in (self.a, self.b, self.a)
            ]}]
            original_encode = vision.encode_prepared

            def encode(data, **kwargs):
                self.assertTrue(svc.fifo.locked())
                self.assertTrue(svc.picture_queue._is_owned())
                return original_encode(data, **kwargs)

            vision.encode_prepared = encode
            try:
                cancel = threading.Event()
                timer = threading.Timer(2, cancel.set)
                timer.start()
                try:
                    with svc.fifo:
                        ids, _, _ = svc.prepare(messages, None, {}, 16, cancel=cancel)
                finally:
                    timer.cancel()
                self.assertEqual(ids.count(self.pad), 12)
                for path, _ in vision.cache.values():
                    path.unlink()
                self.assertEqual([entry[0] for entry in records(svc.embeddings.path)],
                                 [key_of(data) for data in (self.a, self.b, self.a)])
                self.assertEqual(vision.calls, [self.a, self.b])
            finally:
                self.cleanup(svc)
                svc.picture_preprocess.shutdown()

    def test_fused_attention_is_opt_in_and_excludes_legacy_flash(self):
        config = {"exe": "sfnx-vision", "mmproj": "projection.gguf", "model": "target.gguf"}
        self.assertNotIn("--fused-attention", DeepSeekVision.reader_args(config))
        self.assertIn("--fused-attention", DeepSeekVision.reader_args(config | {"fused_attention": True}))
        with self.assertRaisesRegex(ValueError, "requires vision.flash_attn"):
            DeepSeekVision.reader_args(config | {"fused_attention": True, "flash_attn": "on"})

    def test_batches_adjacent_crops_and_reuses_each_cached_result(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d, max_tokens=4)
            vision.batch_crops = True
            svc = service(self.tok, self.template, vision)
            pairs = []

            def pair(first, second, keep, timeout):
                if any(vision.cached_image(data) for data, _ in (first, second)):
                    return None
                pairs.append((first[0], second[0]))
                return [vision.encode_prepared(data, keep, timeout) for data, _ in (first, second)]

            vision.try_crop_pair = pair
            messages = [{"role": "user", "content": [
                {"type": "image", "source": data_url(data)} for data in (self.a, self.b, self.a)
            ]}]
            try:
                for _ in range(2):
                    ids, _, _ = svc.prepare(messages, None, {}, 16)
                    self.assertEqual(ids.count(self.pad), 12)
                    self.assertEqual([entry[0] for entry in records(svc.embeddings.path)],
                                     [key_of(data) for data in (self.a, self.b, self.a)])
                    self.cleanup(svc)
                self.assertEqual(pairs, [(self.a, self.b)])
                self.assertEqual(vision.calls, [self.a, self.b])
            finally:
                self.cleanup(svc)

    def test_picture_context_is_checked_before_encoding(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d, self.rows)
            svc = service(self.tok, self.template, vision)
            part = {"type": "image", "source": openai_image(self.a)["image_url"]["url"]}
            one = [{"role": "user", "content": [part]}]
            svc.engine.max_context = len(svc.encode_prompt(one, None, {})) + CTX_SLACK + 16
            with self.assertRaises(ContextOverflow):
                svc.prepare(one, None, {}, 16)
            self.assertFalse(vision.calls)

    def test_projection_rows_match_the_reference_canvases(self):
        for width, height, expected in ((1920, 1080, 968), (3000, 2000, 977), (64, 64, 184)):
            with self.subTest(width=width, height=height):
                self.assertEqual(deepseek_rows(width, height, 1024), expected)
        self.assertEqual(deepseek_rows(64, 64, 1024, min_rows=1), 8)
        self.assertEqual(deepseek_rows(1, 65536, 32), 32)
        self.assertEqual(deepseek_rows(65536, 1, 32), 32)

    def test_pillow_rejects_formats_outside_the_allowlist(self):
        from PIL import Image
        data = io.BytesIO()
        Image.new("RGB", (4, 4)).save(data, format="TIFF")
        with self.assertRaisesRegex(ValueError, "image could not be read"):
            DeepSeekVision.normalize(data.getvalue())

    def test_unreadable_tool_image_is_a_note_and_user_image_raises(self):
        bad = b"bad-tool-picture"
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d, self.rows, bad={bad})
            svc = service(self.tok, self.template, vision)
            req = {"messages": [
                {"role": "user", "content": "run"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": [
                    {"type": "text", "text": "tool said"}, openai_image(bad)]},
            ]}
            messages, tools, kwargs = convert(svc, "openai", req)
            prepared, _, _ = svc.prepare(messages, tools, kwargs, 16)
            text = self.tok.decode(list(prepared))
            self.assertIn("tool said", text)
            self.assertIn("[image omitted]", text)
            self.assertNotIn(IMG, text)
            self.assertIsNone(svc.embeddings.path)
            user_messages, user_tools, user_kwargs = convert(svc, "openai", {"messages": [
                {"role": "user", "content": [{"type": "text", "text": "look"}, openai_image(bad)]}]})
            with self.assertRaises(ValueError):
                svc.prepare(user_messages, user_tools, user_kwargs, 16)
            self.assertIsNone(svc.embeddings.path)
            self.assertEqual([p.name for p in Path(d).glob("req-*.sve")], [])

    def test_cancelled_prepare_encodes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d, self.rows)
            svc = service(self.tok, self.template, vision)
            req = {"messages": [{"role": "user", "content": [openai_image(self.a)]}]}
            messages, tools, kwargs = convert(svc, "openai", req)
            cancel = threading.Event()
            cancel.set()
            with self.assertRaises(ClientGone):
                svc.prepare(messages, tools, kwargs, 16, cancel=cancel)
            self.assertEqual(vision.calls, [])
            self.assertIsNone(svc.embeddings.path)

    def test_continuation_after_thinking_keeps_the_same_embeddings_file_and_keys(self):
        class Continues(MockEngine):
            def __init__(self, tok):
                super().__init__(tok, "", max_context=CTX, end_token=EOS)
                self.calls = []

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                self.calls.append({"ids": list(ids), "max_new": max_new, "sampling": dict(sampling),
                                   "embeddings": embeddings})
                if len(self.calls) == 1:
                    piece = self.tok.encode("a", parse_special=True)[0]
                    for _ in range(6):
                        yield piece
                else:
                    for token in self.tok.encode("ok", parse_special=True):
                        yield token
                    yield self.tok.encode(EOS, parse_special=True)[0]

        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d, self.rows)
            engine = Continues(self.tok)
            svc = Service(engine, self.tok, self.template, vision=vision)
            req = {"messages": [{"role": "user", "content": [openai_image(self.a)]}]}
            messages, tools, kwargs = convert(svc, "openai", req)
            ids, thinking, max_new = svc.prepare(messages, tools, kwargs, 64)
            self.assertTrue(thinking)
            combined = svc.embeddings.path
            keys = list(svc.embeddings.keys)
            self.assertTrue(Path(combined).exists())
            cancel = threading.Event()
            for _ in svc.run(ids, thinking, [], max_new, {"reasoning_budget_tokens": 2}, cancel):
                pass
            self.assertGreaterEqual(len(engine.calls), 2)
            first, second = engine.calls[0], engine.calls[1]
            self.assertEqual(first["embeddings"], combined)
            self.assertEqual(second["embeddings"], combined)
            self.assertEqual(first["sampling"].get("strata_img_keys"), keys)
            self.assertEqual(second["sampling"].get("strata_img_keys"), keys)
            self.assertEqual(second["ids"][:len(ids)], list(ids))
            self.assertGreater(len(second["ids"]), len(ids))
            self.assertFalse(Path(combined).exists())             # the run deletes its own file
            self.assertIsNone(svc.embeddings.path)

    def test_picture_enumeration_does_not_mutate_messages_or_repeat_render(self):
        """Two adjacent picture turns enumerating once must leave the request and a second render unchanged."""
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d, self.rows)
            svc = service(self.tok, self.template, vision)
            req = {"messages": [
                {"role": "user", "content": [openai_image(self.a)]},
                {"role": "user", "content": [openai_image(self.b)]},
            ]}
            messages, tools, kwargs = convert(svc, "openai", req)
            before = copy.deepcopy(messages)
            sources = [openai_image(self.a)["image_url"]["url"], data_url(self.b)]
            self.assertEqual(images_of(messages, svc.profile), sources)
            self.assertEqual(messages, before)
            self.assertEqual(images_of(messages, svc.profile), sources)
            self.assertEqual(messages, before)
            raw_before = svc.encode_prompt(messages, tools, kwargs, store=False)
            self.assertEqual(raw_before.count(self.pad), 2)
            try:
                first, _, _ = svc.prepare(messages, tools, kwargs, 16)
                self.assertEqual(messages, before)
                raw_after = svc.encode_prompt(messages, tools, kwargs, store=False)
                self.assertEqual(raw_after, raw_before)
                self.assertEqual(raw_after.count(self.pad), 2)
                second, _, _ = svc.prepare(messages, tools, kwargs, 16)
                self.assertEqual(second, first)
                self.assertEqual(messages, before)
            finally:
                self.cleanup(svc)

    def test_responses_intervening_user_picture_matches_chat_order(self):
        """Responses keeps call ids for DS41, so a user picture between reversed results sorts like Chat."""
        for thinking in (True, False):
            with self.subTest(thinking=thinking), tempfile.TemporaryDirectory() as d:
                vision = FakeVision(d, self.rows)
                svc = service(self.tok, self.template, vision)
                openai_req = {"messages": [
                    {"role": "user", "content": "compare"},
                    {"role": "assistant", "content": "", "reasoning_content": "call both", "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": json.dumps({"x": 1})}},
                        {"id": "c2", "type": "function", "function": {"name": "f", "arguments": json.dumps({"x": 2})}}]},
                    {"role": "tool", "tool_call_id": "c2", "content": [
                        {"type": "text", "text": "result b"}, openai_image(self.b)]},
                    {"role": "user", "content": [
                        {"type": "text", "text": "middle"}, openai_image(self.c)]},
                    {"role": "tool", "tool_call_id": "c1", "content": [
                        {"type": "text", "text": "result a"}, openai_image(self.a)]},
                ]}
                responses_req = {"input": [
                    {"type": "message", "role": "user", "content": "compare"},
                    {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "call both"}]},
                    {"type": "function_call", "call_id": "c1", "name": "f", "arguments": json.dumps({"x": 1})},
                    {"type": "function_call", "call_id": "c2", "name": "f", "arguments": json.dumps({"x": 2})},
                    {"type": "function_call_output", "call_id": "c2", "output": [
                        {"type": "input_text", "text": "result b"}, responses_image(self.b)]},
                    {"type": "message", "role": "user", "content": [
                        {"type": "input_text", "text": "middle"}, responses_image(self.c)]},
                    {"type": "function_call_output", "call_id": "c1", "output": [
                        {"type": "input_text", "text": "result a"}, responses_image(self.a)]},
                ]}
                if not thinking:
                    openai_req["reasoning_effort"] = "none"
                    responses_req["reasoning"] = {"effort": "none"}
                sources = [openai_image(self.a)["image_url"]["url"], data_url(self.c), data_url(self.b)]
                expected_rows = [self.rows_a, self.rows_c, self.rows_b]
                rendered, expanded = {}, {}
                try:
                    for api, req in (("openai", openai_req), ("responses", responses_req)):
                        with self.subTest(thinking=thinking, api=api):
                            messages, tools, kwargs = convert(svc, api, req)
                            self.assertEqual(images_of(messages, svc.profile), sources)
                            raw = svc.encode_prompt(messages, tools, kwargs, store=False)
                            ids, _, _ = svc.prepare(messages, tools, kwargs, 16)
                            self.assertEqual(ids, expand_ids(raw, expected_rows))
                            rendered[api], expanded[api] = raw, list(ids)
                    self.assertEqual(rendered["openai"], rendered["responses"])
                    self.assertEqual(expanded["openai"], expanded["responses"])
                    prompt = self.tok.decode(rendered["openai"])
                    self.assertLess(prompt.index("result a"), prompt.index("middle"))
                    self.assertLess(prompt.index("middle"), prompt.index("result b"))
                finally:
                    self.cleanup(svc)

    def test_anthropic_count_tokens_expands_ds41_rows_and_tolerates_null(self):
        rows_b = 192  # deliberately different from the fake encoder row count used by the other tests
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d, {self.b: rows_b}, bad={self.c})
            svc = service(self.tok, self.template, vision)
            httpd = serve(svc, port=0)
            port = httpd.server_address[1]

            def post(body, path="/v1/messages/count_tokens"):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                try:
                    conn.request("POST", path, body=json.dumps(body),
                                 headers={"Content-Type": "application/json"})
                    response = conn.getresponse()
                    payload = json.loads(response.read())
                    return response.status, payload
                finally:
                    conn.close()

            req = {"model": "m", "messages": [{"role": "user", "content": [anthropic_image(self.b)]}]}
            try:
                shared = svc.with_shared(req, "anthropic")
                messages, tools, kw = anthropic_to_messages(
                    shared, svc.anthropic_think_unasked, minimal=svc.profile.minimal, profile=svc.profile)
                raw = svc.encode_prompt(messages, tools, kw, store=False)
                self.assertEqual(raw.count(self.pad), 1)
                status, payload = post(req)
                self.assertEqual(status, 200)
                self.assertEqual(payload["input_tokens"], len(raw) + rows_b - 1)
                self.assertFalse(vision.cache)
                self.assertFalse(vision.calls)
                status, payload = post(req)
                self.assertEqual(status, 200)
                self.assertEqual(payload["input_tokens"], len(raw) + rows_b - 1)
                bad = {"model": "m", "max_tokens": 16,
                       "messages": [{"role": "user", "content": [anthropic_image(self.c)]}]}
                for path in ("/v1/messages/count_tokens", "/v1/messages"):
                    status, payload = post(bad, path)
                    self.assertEqual(status, 400)
                    self.assertIn("unreadable test picture", payload["error"]["message"])

                forced = {**req, "max_tokens": 16, "thinking": {"type": "disabled"},
                          "tools": [{"name": "find", "input_schema": {"type": "object"}}],
                          "tool_choice": {"type": "tool", "name": "find"}}
                messages, tools, kw = anthropic_to_messages(
                    copy.deepcopy(forced), minimal=svc.profile.minimal, profile=svc.profile)
                force = svc.profile.forced_call(forced["tool_choice"], tools)
                self.assertTrue(force)
                ids, _, _ = svc.prepare(messages, tools, kw, 16, force=force)
                status, payload = post(forced)
                self.assertEqual(status, 200)
                self.assertEqual(payload["input_tokens"], len(ids))
                status, payload = post({"model": "m", "messages": [{"role": "user", "content": None}]})
                self.assertEqual(status, 200)
                self.assertIsInstance(payload.get("input_tokens"), int)
            finally:
                httpd.shutdown()
                httpd.server_close()
                self.cleanup(svc)

    def test_anthropic_count_tokens_matches_generated_length_table(self):
        """Counting predicts the same expanded length that generation sends."""
        def request(messages):
            return {"model": "m", "max_tokens": 16, "thinking": {"type": "disabled"}, "messages": messages}

        rows64 = {self.a: 62, self.b: 61}
        cached_cap, cached_rows = 256, 192
        bad = b"bad-tool-picture"
        table = [
            ("text only", 1024, {}, (), None, request([{"role": "user", "content": "count me"}])),
            ("uncached user picture cap 64", 64, rows64, (), None,
             request([{"role": "user", "content": [{"type": "text", "text": "look"},
                                                  anthropic_image(self.a)]}])),
            ("readable tool picture cap 64", 64, rows64, (), None, request([
                {"role": "user", "content": "run"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "f", "input": {}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "c1", "content": [
                        {"type": "text", "text": "tool said"}, anthropic_image(self.b)]}]},
            ])),
            ("cached user record", cached_cap, {self.b: cached_rows}, (), self.b,
             request([{"role": "user", "content": [{"type": "text", "text": "look"},
                                                  anthropic_image(self.b)]}])),
            ("unreadable tool picture", 1024, self.rows, (bad,), None, request([
                {"role": "user", "content": "run"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "f", "input": {}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "c1", "content": [
                        {"type": "text", "text": "tool said"}, anthropic_image(bad)]}]},
            ])),
            ("user picture plus unreadable tool picture", 1024, self.rows, (bad,), None, request([
                {"role": "user", "content": [{"type": "text", "text": "look"},
                                                anthropic_image(self.a)]},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "f", "input": {}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "c1", "content": [
                        {"type": "text", "text": "tool said"}, anthropic_image(bad)]}]},
            ])),
        ]
        for name, cap, rows, bad_items, preload, req in table:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as d:
                vision = FakeVision(d, rows, bad=bad_items, max_tokens=cap)
                if preload is not None:
                    vision.encode(data_url(preload))
                svc = service(self.tok, self.template, vision)
                try:
                    shared = copy.deepcopy(req)
                    shared = svc.with_shared(shared, "anthropic")
                    messages, tools, kwargs = anthropic_to_messages(
                        shared, svc.anthropic_think_unasked, minimal=svc.profile.minimal, profile=svc.profile)
                    counted = svc.count_prompt(messages, tools, kwargs)
                    shared = copy.deepcopy(req)
                    shared = svc.with_shared(shared, "anthropic")
                    messages, tools, kwargs = anthropic_to_messages(
                        shared, svc.anthropic_think_unasked, minimal=svc.profile.minimal, profile=svc.profile)
                    ids, _, _ = svc.prepare(messages, tools, kwargs, 16)
                    self.assertEqual(counted, len(ids))
                finally:
                    self.cleanup(svc)

    def test_fake_encoder_rejects_rows_no_grid_can_make(self):
        for n in (1, 2, 3):
            with self.subTest(rows=n), tempfile.TemporaryDirectory() as d:
                vision = FakeVision(d, {self.a: n})
                with self.assertRaises(AssertionError):
                    vision.encode(openai_image(self.a)["image_url"]["url"])

    def test_other_profile_adapter_changes_are_unchanged(self):
        """A non-DeepSeek profile keeps the old Anthropic/Responses shapes and one-token picture count."""
        tok = load_tokenizer(ROOT / "data/tokenizer-35b")
        template = ChatTemplate(ROOT / "data/tokenizer-35b/chat_template.jinja")
        svc = Service(MockEngine(tok, "ok"), tok, template)
        self.assertNotEqual(svc.profile.output, "deepseek")
        anthropic_req = {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "before"}, anthropic_image(self.a),
            {"type": "tool_result", "tool_use_id": "c1", "content": "done"}]}]}
        messages, _, _ = anthropic_to_messages(anthropic_req, minimal=svc.profile.minimal, profile=svc.profile)
        self.assertEqual(messages, [
            {"role": "tool", "content": "done", "tool_call_id": "c1"},
            {"role": "user", "content": [{"type": "text", "text": "before"},
                                           {"type": "image", "source": openai_image(self.a)["image_url"]["url"]}]},
        ])
        responses_req = {"input": [
            {"type": "message", "role": "user", "content": "start"},
            {"type": "message", "role": "assistant", "content": [
                {"type": "input_text", "text": "before"}, responses_image(self.a),
                {"type": "input_text", "text": "after"}]},
            {"type": "message", "role": "user", "content": "next"},
        ]}
        messages = responses_api.input_messages(responses_req, None, svc.template.keeps_thoughts, svc.profile)
        self.assertEqual(messages[1], {"role": "assistant", "content": "beforeafter"})
        tool_req = {"input": [
            {"type": "message", "role": "user", "content": "go"},
            {"type": "function_call", "call_id": "c2", "name": "f", "arguments": "{}"},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c2", "output": "B"},
            {"type": "function_call_output", "call_id": "c1", "output": "A"},
        ]}
        messages = responses_api.input_messages(tool_req, None, svc.template.keeps_thoughts, svc.profile)
        self.assertEqual(messages[1]["tool_calls"], [{"function": {"name": "f", "arguments": {}}}] * 2)
        self.assertEqual(messages[2:], [{"role": "tool", "content": "B"}, {"role": "tool", "content": "A"}])
        messages, tools, kwargs = openai_to_messages(
            {"messages": [{"role": "user", "content": [openai_image(self.a)]}]}, minimal=svc.profile.minimal)
        self.assertEqual(svc.count_prompt(messages, tools, kwargs), len(svc.encode_prompt(messages, tools, kwargs, store=False)))

    def test_pinned_deepseek_reference_cases(self):
        fixture = json.loads((ROOT / "front/fixtures/ds41_reference.json").read_text(encoding="utf-8"))
        self.assertIn("MIT", fixture["source"]["license"])
        self.assertEqual(fixture["source"]["revision"], "1589ebaad349c28fa53ee02584ff0b48c1728522")
        svc = service(self.tok, self.template)
        for name, case in fixture["cases"].items():
            with self.subTest(case=name):
                if "messages" in case:
                    messages = copy.deepcopy(case["messages"])
                    for msg in messages:
                        for call in msg.get("tool_calls") or []:
                            fn = call.get("function")
                            if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                                fn["arguments"] = json.loads(fn["arguments"])
                    rendered = self.template.render(messages, enable_thinking=False)
                    self.assertEqual(rendered, case["expected"])
                    self.assertEqual(self.tok.encode(rendered, parse_special=True),
                                     self.tok.encode(case["expected"], parse_special=True))
                else:
                    messages, tools, kwargs = openai_to_messages(case["request"], minimal=DS41.minimal)
                    ids = svc.encode_prompt(messages, tools, kwargs, store=False)
                    self.assertEqual(self.tok.decode(ids), case["expected"])
                    self.assertEqual(ids, self.tok.encode(case["expected"], parse_special=True))
                    self.assertEqual(images_of(messages, svc.profile), case["images"])

    def test_text_fixture_without_pictures_is_unchanged(self):
        """A DS41 request without pictures keeps its existing fixture prompt and ids."""
        cases = json.loads((ROOT / "front/fixtures/ds41_renders.json").read_text(encoding="utf-8"))["cases"]
        case = cases["call_and_result"]
        svc = service(self.tok, self.template)
        messages, tools, kwargs = convert(svc, "openai", case["request"])
        self.assertEqual(images_of(messages, svc.profile), [])
        self.assertEqual(svc.encode_prompt(messages, tools, kwargs, store=False), case["ids"])


if __name__ == "__main__":
    unittest.main()
