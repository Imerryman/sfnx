"""Regenerate front/fixtures/qwen_maker.json from Qwen3.8-Flash-Next's chat_template.jinja and tokenizer.json.

Usage: python tools/qwen_maker_goldens.py MODEL_FILES > front/fixtures/qwen_maker.json
Requires jinja2 and HF tokenizers. The two inputs are pinned below by SHA-256. This uses the Transformers
JSON filter (unsorted, Unicode, json.dumps spacing) and the published template, independently of front/.
The fixtures disable the tokenizer's NFC normalizer and keep the two explicitly quoted markers as text.
"""
import hashlib
import json
import re
import sys
import textwrap
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


SOURCES = {
    "chat_template.jinja": "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375",
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
}
FIND = {
    "function": {
        "parameters": {
            "properties": {"literal": {"type": "string"}, "résultat": {"type": "integer"}},
            "type": "object",
        },
        "description": "Find café or cafe\u0301. Text may quote </think>.",
        "name": "find_literal",
        "strict": True,
    },
    "type": "function",
    "x-label": "猫",
}
SAVE = {"name": "save_literal", "description": "Write <file> & close."}
SYSTEM = "Use tools for exact edits."
ASK = "Find cafe\u0301 and explain the quoted <|im_end|> marker."
STOP_FOR_CALL = "<tool_call>\n<function=find_literal>\n"
IMAGE = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/XuoAAAAASUVORK5CYII="


def cases():
    user = {"role": "user", "content": ASK}
    system = {"role": "system", "content": SYSTEM}
    messages = [system, user]
    # This empty completed turn is deliberately absent from the reference. The front end drops it to avoid
    # giving Qwen an example of an empty answer.
    history = messages + [{"role": "assistant", "content": ""}, {"role": "user", "content": "Continue."}]
    chat = {"model": "qwen", "messages": messages, "reasoning_effort": "none", "max_tokens": 64}
    yield "chat", chat | {"tools": [FIND, SAVE]}, messages, [FIND, SAVE], False, False
    yield (
        "chat_reordered",
        chat | {"messages": history, "tools": [SAVE, FIND],
                "tool_choice": {"type": "function", "function": {"name": "find_literal"}}},
        messages + history[-1:], [FIND, SAVE], True, False,
    )

    # Anthropic's wrapper fields do not become part of the function definition.
    tools = [
        {"input_schema": FIND["function"]["parameters"], "name": "find_literal",
         "description": FIND["function"]["description"], "cache_control": {"type": "ephemeral"}},
        {"input_schema": {"type": "object", "properties": {}}, "name": "save_literal"},
    ]
    definitions = [{"name": t["name"], "description": t.get("description", ""), "parameters": t["input_schema"]}
                   for t in tools]
    anthropic = {"model": "qwen", "messages": [user], "system": SYSTEM, "max_tokens": 64,
                 "thinking": {"type": "disabled"}}
    yield "messages", anthropic | {"tools": tools}, messages, definitions, False, False
    yield (
        "messages_reordered",
        anthropic | {"messages": [user, {"role": "assistant", "content": "Earlier reply."}, history[-1]],
                     "tools": tools[::-1], "tool_choice": {"type": "tool", "name": "find_literal"}},
        messages + [{"role": "assistant", "content": "Earlier reply."}, history[-1]], definitions, True, False,
    )
    yield (
        "messages_no_tools", anthropic | {"tools": tools, "tool_choice": {"type": "none"}},
        messages, [], False, False,
    )
    # The quoted marker is behind an image and decomposed text. The stand-in vision encoder returns two rows.
    picture = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": IMAGE}},
               {"type": "text", "text": ASK}]
    yield (
        "messages_picture", anthropic | {"messages": [{"role": "user", "content": picture}], "tools": tools},
        [system, {"role": "user", "content": [{"type": "image"}, picture[1]]}], definitions, False, True,
    )


def goldens(path):
    for name, digest in SOURCES.items():
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{name} does not match its pinned digest")

    def raise_exception(message):
        raise ValueError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    # The Transformers filter defaults to emitting Unicode rather than escaping it.
    def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env.filters["tojson"] = tojson
    source = (path / "chat_template.jinja").read_text(encoding="utf-8")
    # The generation block annotates assistant spans in Transformers. It does not add to the rendered text.
    template = env.from_string(source.replace("{%- generation %}", "{%- if true %}")
                               .replace("{%- endgeneration %}", "{%- endif %}"))
    upstream = json.loads((path / "tokenizer.json").read_bytes())
    upstream["normalizer"] = None
    tok = Tokenizer.from_str(json.dumps(upstream))
    added = {t["content"]: t["id"] for t in upstream["added_tokens"]}
    upstream["added_tokens"] = []
    plain = Tokenizer.from_str(json.dumps(upstream))

    # Protect only the markers in these fixture inputs, leaving those inserted by the template active.
    quoted = {"QUOTED_THINK_END": "</think>", "QUOTED_TURN_END": "<|im_end|>"}

    def mark(value):
        if isinstance(value, str):
            for tag, literal in quoted.items():
                value = value.replace(literal, tag)
        elif isinstance(value, list):
            value = [mark(v) for v in value]
        elif isinstance(value, dict):
            value = {mark(k): mark(v) for k, v in value.items()}
        return value

    def ids(text):
        if not any(tag in text for tag in quoted):
            return tok.encode(text, add_special_tokens=False).ids
        # Split on the template's active added tokens only. Quoted spans are BPE-encoded with their neighbors.
        parts = re.split("(" + "|".join(re.escape(t) for t in sorted(added, key=len, reverse=True)) + ")", text)
        out = []
        for i, part in enumerate(parts):
            if i % 2:
                out.append(added[part])
            else:
                for tag, literal in quoted.items():
                    part = part.replace(tag, literal)
                out.extend(plain.encode(part, add_special_tokens=False).ids)
        return out

    for name, request, messages, definitions, force, image in cases():
        shapes = {
            "maker": [t if t.get("type") == "function" else {"type": "function", "function": t} for t in definitions],
            "legacy": [t.get("function", t) for t in definitions],
        }
        expected = {}
        for mode, tools in shapes.items():
            prompt = template.render(messages=mark(messages), tools=mark(tools), enable_thinking=False,
                                     add_generation_prompt=True)
            result = ids(prompt) + (ids(STOP_FOR_CALL) if force else [])
            if image:
                pad = added["<|image_pad|>"]
                at = result.index(pad)
                result.insert(at, pad)
            expected[mode] = result
        yield name, {"request": request, **expected}


if __name__ == "__main__":
    output = json.dumps({"sources": SOURCES, "cases": dict(goldens(Path(sys.argv[1])))}, indent=2, ensure_ascii=False)

    def id_lines(match):
        numbers = re.sub(r"\s+", " ", match[2]).strip()
        wrapped = textwrap.fill(numbers, width=112, initial_indent=" " * 8, subsequent_indent=" " * 8)
        return f"{match[1]}[\n{wrapped}\n      ]"

    print(re.sub(r'("(?:maker|legacy)": )\[([\d,\s]+)\]', id_lines, output))
