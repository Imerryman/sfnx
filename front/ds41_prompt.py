"""front/ds41_prompt.py - DeepSeek-V4.1's chat template (data/tokenizer-ds41/chat_template.jinja) written out in Python,
every message once: an agent sends its whole conversation again each turn, and the template takes 0.2 ms a message, so
680 short ones were 144 ms before the engine had anything to read.

What it does not know (pictures, a system message in the middle, tool namespaces, a character that stands for a quoted
tag on the way through the template, any other template) is left to the template: None.  front/test_ds41_prompt.py holds the two against each other."""
from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
import uuid

from front.frontend import (LATE_NOTE, LiteralTags, mark_think_literals, unmark_think_literals,
                            without_empty_turns)

TEMPLATE = "0bafd715f47eba5e428028ee0f274e4774c9b15f4aae5bc31195b32c6eeb6b74"   # sha256 of the template this is
BOS, EOS, SYSTEM, USER = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜System｜>", "<｜User｜>"
ASSISTANT, IMG, DSML = "<｜Assistant｜>", "<｜deepseek_image｜>", "｜DSML｜"
EFFORT = "Reasoning Effort: {} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
BUDGETS = {"none": 75, "minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100}
TOOLS = (
    "\n\n## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by "
    "writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
    "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n"
    "</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString "
    "parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, "
    "objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by "
    "<think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final "
    "response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool "
    "Schemas\n\n",
    "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n")
MESSAGE_KEYS = {"role", "content", "tool_call_id", "reasoning_content", "tool_calls", LATE_NOTE}


def check_image_literals(messages, tools) -> None:
    if IMG in json.dumps((messages, tools), ensure_ascii=False):
        raise ValueError("Use an image content block instead of the DeepSeek image marker in text")


def render_images(template, messages, tools, kwargs, tags):
    """Use the template to order the image references, including nested tool output."""
    prefix = f"sfnx-media-{uuid.uuid4().hex}-"
    sources = []

    def part(p):
        if p.get("type") != "image":
            return p
        marker = f"{prefix}{len(sources)}-end"
        sources.append(p["source"])
        return {"type": "text", "text": marker}

    tagged = [
        dict(message, content=[part(p) for p in message["content"]])
        if isinstance(message.get("content"), list) else message
        for message in messages
    ]
    marked, marked_tools, changed = mark_think_literals(tagged, tools, tags, False)
    prompt = template.render(marked, tools=marked_tools, **kwargs)
    ordered = []

    def image(match):
        ordered.append(sources[int(match[1])])
        return IMG

    prompt, count = re.subn(re.escape(prefix) + r"([0-9]+)-end", image, prompt)
    if count != len(sources):
        raise ValueError("The DeepSeek template did not render every image block")
    prompt, plain = unmark_think_literals(prompt, tags) if changed else (prompt, ())
    return prompt, plain, ordered


def is_template(source: str) -> bool:
    return hashlib.sha256(source.encode()).hexdigest() == TEMPLATE


class Unknown(Exception):
    """Something only the template knows how to write (or to refuse)."""


def _known(yes) -> None:
    if not yes:
        raise Unknown


def _text(value) -> str:
    _known(value is None or isinstance(value, str) and IMG not in value)
    return value or ""


class Ds41Prompt:
    """(messages, tools, template kwargs) -> the prompt and the spans of it that only look like markup, as the template
    and unmark_think_literals give them.  The conversations written last are kept, message by message."""

    def __init__(self, tags: dict[str, str], keep: int = 4):
        self.tags, self.keep, self.lock = tags, keep, threading.Lock()
        self.marks = (tags if isinstance(tags, LiteralTags) else LiteralTags(tags)).marks[1]
        # (messages as they were, their calls as Python writes them, their parts)
        self.kept: list[tuple[list, list, list]] = []
        self.tools: list[tuple[str, tuple]] = []        # the same for the tools

    def __call__(self, messages, tools, kwargs, store: bool = True):
        try:
            return self._write(without_empty_turns(messages, thoughts=True), tools, kwargs, store)
        except Unknown:
            return None

    def _unmarked(self, x) -> None:
        """The template's way turns every such character of the prompt into its tag once a tag is quoted anywhere in it,
        in another message as well: that cannot be written a message at a time."""
        _known(not self.marks.search(json.dumps(x, ensure_ascii=False)))

    def _part(self, m: dict):
        """A message as it stands in any prompt: (text, spans), and before it a result's id, or an assistant message's
        reasoning and its calls' ids."""
        role = m.get("role")
        _known(m.keys() <= MESSAGE_KEYS and role in ("system", "user", "assistant", "tool"))
        self._unmarked(m)
        (m,), _, quotes = mark_think_literals([m], None, self.tags, False)

        def literal(text):
            return unmark_think_literals(text, self.tags) if quotes else (text, ())
        text = _text(m.get("content"))
        if role == "tool":
            text = "None" if "content" in m and m["content"] is None else text
            _known(isinstance(m.get("tool_call_id", ""), str))
            return m.get("tool_call_id", ""), literal(f"<tool_result>{text}</tool_result>")
        if role != "assistant":
            return None, literal(text)
        invokes, ids = [], []
        for call in m.get("tool_calls") or []:
            fn = call.get("function")
            _known(call.keys() <= {"function", "id"} and isinstance(fn, dict) and fn.keys() <= {"name", "arguments"})
            name, args = fn.get("name"), fn.get("arguments")
            _known(isinstance(name, str) and "::" not in name and isinstance(args, dict))
            ids.append(_text(call.get("id")))
            params = []
            for k, v in args.items():
                text_ = isinstance(v, str)
                params.append(f'<{DSML} parameter name="{k}" string="{str(text_).lower()}">'
                              + (v if text_ else json.dumps(v, ensure_ascii=False)) + f"</{DSML} parameter>")
            invokes.append(f'<{DSML} invoke name="{name}">\n' + "\n".join(params) + f"\n</{DSML} invoke>")
        if invokes:
            text += f"\n\n<{DSML} calls>\n" + "\n".join(invokes) + f"\n</{DSML} calls>"
        return (literal(_text(m.get("reasoning_content")) + "</think>"), ids if invokes else None), literal(text + EOS)

    def _parts(self, messages: list[dict], store: bool) -> list:
        with self.lock:
            kept = self.kept
        old, n = None, 0
        for k in kept:
            same = 0
            for a, calls, b in zip(k[0], k[1], messages):
                # equal calls may be written differently: 1, 1.0 and true, or their arguments in another order
                if a != b or calls is not None and calls != repr(b["tool_calls"]):
                    break
                same += 1
            if same > n:
                old, n = k, same
        parts = (old[2][:n] if old else []) + [self._part(m) for m in messages[n:]]
        if store:
            calls = (old[1][:n] if old else []) + [repr(m["tool_calls"]) if m.get("tool_calls") else None
                                                   for m in messages[n:]]
            gone = old if old and 2 * n > len(old[0]) else None   # this conversation's last turn
            # (copies: the caller may go on with its own messages, and what is kept has to be what was written)
            as_they_were = (old[0][:n] if old else []) + copy.deepcopy(messages[n:])
            with self.lock:
                self.kept = [(as_they_were, calls, parts)] + [k for k in self.kept if k is not gone][:self.keep - 1]
        return parts

    def forget(self, messages) -> None:
        """The prompt of these messages was refused: they are not kept.  (Their tools are: the client comes back with the same ones.)"""
        messages = without_empty_turns(messages, thoughts=True)
        with self.lock:
            self.kept = [k for k in self.kept if k[0] != messages]

    def _tools(self, tools: list[dict]):
        key = repr(tools)
        with self.lock:
            kept = self.tools
        for k, written in kept:
            if k == key:
                return written
        for t in tools:
            _known(isinstance(t.get("name"), str) and "::" not in t["name"] and not t.keys() & {"function", "namespace"})
        self._unmarked(tools)
        _, marked, quotes = mark_think_literals([], tools, self.tags, False)
        text = TOOLS[0] + "\n".join(json.dumps(t, ensure_ascii=False) for t in marked) + TOOLS[1]
        written = unmark_think_literals(text, self.tags) if quotes else (text, ())
        with self.lock:
            self.tools = [(key, written)] + self.tools[:self.keep - 1]
        return written

    def _write(self, messages, tools, kwargs, store):
        _known(messages and kwargs.keys() <= {"enable_thinking", "reasoning_effort", "drop_thinking"})
        effort, thinks = kwargs.get("reasoning_effort"), kwargs.get("enable_thinking")
        thinks = bool(thinks) if thinks is not None else effort != "none"
        effort = "high" if effort is None else effort
        _known(isinstance(effort, str) and effort in BUDGETS)
        parts = self._parts(messages, store)
        roles = [m["role"] for m in messages]
        # without tools the reasoning from before the last question goes, unless it is told to stay
        drops = thinks and not tools and kwargs.get("drop_thinking") is not False
        asked = max((i for i, r in enumerate(roles) if r == "user"), default=-1) if drops else -1
        out, spans, n = [], [], 0

        def put(text, at=()):
            nonlocal n
            for a, b in at:
                spans.append((a + n, b + n))
            out.append(text)
            n += len(text)

        put(BOS)
        i, ids = 0, []
        if thinks or tools or roles[0] == "system":
            put(SYSTEM + (EFFORT.format(BUDGETS[effort]) if thinks else ""))
        if roles[0] == "system":
            put(*parts[0][1])
            i = 1
        if tools:
            put(*self._tools(tools))
        while i < len(roles):
            _known(roles[i] != "system")
            if roles[i] == "assistant":
                (reasoning, calls), text = parts[i]
                if thinks and i > asked:
                    put(*reasoning)
                put(*text)
                ids = calls if calls is not None else ids
                i += 1
                continue
            first = i   # one user turn: what was asked and the tools' results, these in the order of their calls
            while i < len(roles) and roles[i] in ("user", "tool"):
                i += 1
            turn = parts[first:i]
            results = [k for k in range(first, i) if roles[k] == "tool"]
            if len(results) > 1:
                place = {c: k for k, c in enumerate(ids) if c}
                for k, p in zip(results, sorted((parts[k] for k in results), key=lambda p: place.get(p[0], 0))):
                    turn[k - first] = p
            put(USER)
            for k, p in enumerate(turn):
                if k:
                    put("\n\n")
                put(*p[1])
            put(ASSISTANT + ("<think>" if thinks and i > asked else "</think>"))
        return "".join(out), spans
