"""front/frontend.py - plan v0.3 P8: the request/response layer between API clients and the engine.

Everything here is text: no model, no GPU. The engine consumes token ids and produces text deltas; this module

  * normalizes OpenAI Chat Completions and Anthropic Messages requests into the chat template's message form,
  * renders the model's own Jinja chat template (pack `tokenizer/chat_template.jinja`) exactly as Hugging Face
    does (checked against the pack's `chat_golden.json`, 10 cases incl. thinking and tools),
  * parses the streamed output incrementally into reasoning (`<think>...</think>`), content and tool calls in
    the template's XML form (`<tool_call><function=NAME><parameter=P>VALUE</parameter>...</function></tool_call>`),
    never emitting a partial tag to the client.

Design note: plan v0.3 describes a single C++ process. The frontend is Python first because the template is Jinja
and the formats change often; the engine boundary is token ids in, text deltas out, which keeps a later C++ port
(or a pybind wrapper) a local change.
"""
from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import re
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import jinja2
import jinja2.ext
from jinja2 import nodes
from jinja2.sandbox import ImmutableSandboxedEnvironment

from front import past_reasoning

LOGGER = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------------------ template
class TemplateRequestError(jinja2.exceptions.TemplateError, ValueError):
    """The template refused the request's messages (e.g. "No user query found in messages."): a ValueError, so the
    client gets a 400 with the template's message instead of a dropped connection (#365)."""


class GenerationBlock(jinja2.ext.Extension):
    """`{% generation %}...{% endgeneration %}`, as transformers' AssistantTracker parses it: the body renders as it
    is.  transformers only records the block's spans for return_assistant_tokens_mask, which this server never asks."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

    @staticmethod
    def _body(caller):
        return caller()


def without_empty_turns(messages: list[dict], thoughts: bool = False) -> list[dict]:
    """Completed empty assistant turns are no examples for the next reply: they go, but for the final message.
    (#843.  STRATA_KEEP_EMPTY_TURNS=1 renders them as before.)  One that thought and said nothing is such an example too: a
    Qwen that found three of them, the same question asked again after each, did the same a fourth time.

    `thoughts` (ChatTemplate.keeps_thoughts, DeepSeek's): a turn that was cut or stopped while it thought stays, as the
    model's own encoder writes it, or all of that is thought again.  Of several with no real reply between them only the
    last stays, or the history would show the model twice how to think and say nothing: the same trap."""
    if os.environ.get("STRATA_KEEP_EMPTY_TURNS") == "1":
        return list(messages)
    kept, behind = [], False              # behind: a turn that only thought follows this one, before any real reply
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, dict) and m.get("role") == "assistant":
            if m.get("tool_calls") or _text_of(m.get("content")).strip() or _has_image(m.get("content")):
                behind = False
            else:
                thought = past_reasoning.has_reasoning(m)
                if i < len(messages) - 1 and not (thoughts and thought and not behind):
                    continue
                behind = behind or thought
        kept.append(m)
    return kept[::-1]


class ChatTemplate:
    """The model's chat template, rendered with the same Jinja settings as transformers' apply_chat_template."""

    def __init__(self, path: str | Path):
        def raise_exception(message):
            raise TemplateRequestError(message)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=[GenerationBlock, "jinja2.ext.loopcontrols"])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.source = Path(path).read_text(encoding="utf-8")
        self.template = env.from_string(self.source)
        # without_empty_turns' `thoughts`
        self.keeps_thoughts = D_CALLS in self.source
        self.caps = self._detect_caps()

    def render(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
               **kwargs) -> str:
        return self.template.render(messages=without_empty_turns(messages, self.keeps_thoughts), tools=tools,
                                    add_generation_prompt=add_generation_prompt, **kwargs)

    def _detect_caps(self) -> dict[str, bool]:
        """llama.cpp's capability names, checked at load time against this template and its tool-call format.
        These are rendering hints, not a guarantee that the model will follow a request."""
        def render(messages, tools=None):
            try:
                return self.render(messages, tools=tools)
            except Exception as exc:                # noqa: BLE001 - a hint only: never stop the server for a probe
                # A template may reject a role or feature (a custom one may fail in any way): the feature is off,
                # discovery still answers for the others, and the start-up goes on.
                LOGGER.debug("chat template capability probe failed: %s", exc, exc_info=True)
                return ""

        user = {"role": "user", "content": "strata_caps_user"}
        tools = [{"name": f"strata_caps_call_{i}", "description": "strata_caps_description",
                  "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}}}
                 for i in range(2)]
        # a template that reads OpenAI's nested tools (Nano's) gets them so; Qwen's take them flat
        nested = [{"type": "function", "function": t} for t in tools]
        tool_prompt = render([user], tools)
        if "strata_caps_call_0" not in tool_prompt:
            tool_prompt, tools = render([user], nested), nested

        def calls_supported(count):
            calls = [{"name": f"strata_caps_call_{i}", "arguments": {"arg": f"strata_caps_arg_{i}"}}
                     for i in range(count)]
            ids = [f"stratacp{i}" for i in range(count)]   # Mistral's call ids: nine letters and digits
            messages = [user, {"role": "assistant", "content": "",
                               "tool_calls": [{"type": "function", "id": d, "function": call} for d, call in zip(ids, calls)]}]
            replies = [f"strata_caps_result_{i}" for i in range(count)]
            messages += [{"role": "tool", "content": reply, "tool_call_id": d} for d, reply in zip(ids, replies)] + [user]
            prompt = render(messages, tools)
            # Mistral's format: [TOOL_CALLS]name[ARGS]{json} for each call
            mistral = re.findall(r"\[TOOL_CALLS\](strata_caps_call_\d+)\[ARGS\](\{[^\[]*?\})(?=\[TOOL_CALLS\]|</s>|\[)", prompt)
            if mistral:
                try:
                    got = [{"name": n, "arguments": json.loads(a)} for n, a in mistral]
                except ValueError:
                    return False
                return got == calls and all(reply in prompt for reply in replies)
            # DeepSeek's DSML: a message's calls as one <｜DSML｜ calls> block, read back by its output parser (the tool
            # instructions' own example block names $TOOL_NAME, never a probe function)
            blocks = [b for b in re.findall(re.escape(D_CALLS) + "(.*?)" + re.escape(D_CALLS_END), prompt, re.S)
                      if "strata_caps_call_" in b]
            if blocks:
                p = DsmlOutputParser(thinking=False)
                evs = p.feed("".join(D_CALLS + b + D_CALLS_END for b in blocks)) + p.finish()
                got = [{"name": e.call.name, "arguments": e.call.arguments} for e in evs if e.kind == "tool_call"]
                return got == calls and all(reply in prompt for reply in replies)
            # Instructions include example XML and literal tag names, which are not model output. Parse only
            # complete calls to our probe functions, using the same body parser as OutputParser.
            bodies = re.findall(r"<tool_call>\s*(<function=strata_caps_call_\d+>.*?</function>)\s*</tool_call>",
                                prompt, re.S)
            try:
                parsed = [parse_tool_call(body) for body in bodies]
            except ValueError:
                return False
            return [{"name": call.name, "arguments": call.arguments} for call in parsed] == calls \
                and all(reply in prompt for reply in replies)

        history = [user, {"role": "assistant", "content": "strata_caps_answer",
                          "reasoning_content": "strata_caps_reasoning"}, user]
        return {"supports_tools": all(s in tool_prompt for s in ("strata_caps_call_0", "strata_caps_description")) and (
                    all(s in tool_prompt for s in ("<tool_call>", "<function=")) or "[AVAILABLE_TOOLS]" in tool_prompt
                    or D_CALLS in tool_prompt),
                "supports_tool_calls": calls_supported(1),
                "supports_system_role": "strata_caps_system" in render(
                    [{"role": "system", "content": "strata_caps_system"}, user]),
                "supports_parallel_tool_calls": calls_supported(2),
                "supports_preserve_reasoning": "strata_caps_reasoning" in render(history)}


# ------------------------------------------------------------------------------------------------ requests
# The content-part types the readers take as text (a part with no type that has a "text" field reads as text too)
TEXT_PARTS = ("text", "input_text", None)


def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") in
                   TEXT_PARTS)


IMAGE_PARTS = ("image_url", "input_image", "image")

# A message's key (the template ignores it) for a note the client or server adds after the conversation, which the
# next turn's prompt may not carry: a late system or developer message, the JSON format requirement.  The engine
# checkpoints where a prompt's closing run of them starts, so the next turn resumes there instead of from scratch.
LATE_NOTE = "strata_late_note"
TOOL_RESULT_COMPANION = "strata_tool_result_companion"

# Thinking levels as clients spell them -> the client's level: low, medium, high or xhigh, or None for no thinking
# (enable_thinking=false).  The loaded template's own spelling of each level is its TemplateProfile's; so is a "minimal"
# that is a level (TemplateProfile.minimal).
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
          "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}


def effort_kwargs(value, minimal: str | None = None) -> dict:
    """A reasoning effort as given by a client -> the template's kwargs, in the client's levels (TemplateProfile.kwargs
    turns them into the template's).  `minimal`: the loaded model's (TemplateProfile.minimal), known here so that it is a
    level, or no thinking, before two fields that name an effort are put together.  Unknown values are a 400, not a crash."""
    if value is None or value == "":
        return {}
    if value is False:
        return {"enable_thinking": False}
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium, high or xhigh")
    level = minimal if key == "minimal" else EFFORT[key]
    return {"enable_thinking": False} if level is None else {"reasoning_effort": level}


def drop_kwargs(req: dict) -> dict:
    """{"chat_template_kwargs": {"drop_thinking": false}}, on every API: the earlier turns' reasoning stays in a request
    without tools as well (TemplateProfile.drops_reasoning); true: it goes, whatever the config's keep_past_reasoning says."""
    given = req.get("chat_template_kwargs")
    drop = given.get("drop_thinking") if isinstance(given, dict) else None
    if drop is not None and not isinstance(drop, bool):
        raise ValueError(f"chat_template_kwargs.drop_thinking={drop!r}: expected true or false")
    return {} if drop is None else {"drop_thinking": drop}


def budget_effort(tokens) -> dict:
    """Anthropic's thinking budget (budget_tokens) -> a level: under 2K low, under 8K medium, under 24K high, else
    xhigh (Claude Code's largest budget, 31999)."""
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return {}
    return {"reasoning_effort": "low" if n < 2048 else "medium" if n < 8192 else "high" if n < 24576 else "xhigh"}


@dataclass(frozen=True)
class TemplateProfile:
    """What the server writes around a chat template's thinking and how it reads the model's.  Found from what the
    template itself renders (template_profile), so a pack whose template is none of these is refused at start instead
    of being sent levels it raises on or closes it never writes."""
    name: str
    levels: dict[str, str]        # the client's level (EFFORT's values) -> the template's reasoning_effort
    refused: str                  # a reasoning_effort the template raises on: told apart from one that takes anything
    opens: str                    # the generation prompt's end while thinking
    closed: str                   # the generation prompt's end with enable_thinking=false
    close: str                    # what the server writes to end the thinking (#1053)
    wrap_up: str                  # what it writes when the thinking budget runs out (#123)
    call_gap: int                 # the newlines the template puts between </think> and a call
    quoted_think_end: bool        # #537: the model's own </think> is followed by a line break, so one that is not
                                  # (right after a quote) is the model quoting the tag
    tool_response_wrap: bool      # a user turn that is all <tool_response>...</tool_response> is a tool result here
    model_card: str               # MODEL_CARD_SAMPLING's family
    # the format's output: "qwen" (OutputParser, forced_call), "mistral" (MistralOutputParser, forced_call_mistral) or
    # "deepseek" (DsmlOutputParser, forced_call_dsml)
    output: str = "qwen"
    stop_tokens: tuple[str, ...] = ("<|endoftext|>", "<|im_end|>")   # end the reply (the engine's EOS)
    turn_token: str = "<|im_start|>"   # opens each message: the engine checkpoints where the last one starts
    specials: tuple[tuple[str, str], ...] = ()   # template globals the template reads (bos_token, eos_token)
    nested_tools: bool = False    # the template reads OpenAI's {"type": "function", "function": {...}} tools
    maker_form: bool = False      # Qwen renders the original Chat Completions tool objects when enabled
    no_thinking: str | None = None   # with no switch to turn thinking off: the template level a client's "none" gets
    # a picture: the token the template writes for it (one, expanded to one per encoder row), the token right before it
    # that marks it as the template's (None: every one is, the message text's copies being marked as literals), and the
    # token after its rows (None: the template writes the close)
    image_pad: str = "<|image_pad|>"
    image_start: str | None = "<|vision_start|>"
    image_end: str | None = None
    drops_reasoning: bool = False   # leaves the reasoning from before the last question out of a request without tools,
                                    # unless told `drop_thinking=false`; the other templates write all of it
    minimal: str | None = None      # the client's level that a "minimal" is, where the model's makers say so; else no thinking

    def kwargs(self, kwargs: dict) -> dict:
        """The template kwargs with the client's level in the template's spelling."""
        if not self.drops_reasoning:
            kwargs = {k: v for k, v in kwargs.items() if k != "drop_thinking"}
        if self.no_thinking is not None and kwargs.get("enable_thinking") is False:
            kwargs = {k: v for k, v in kwargs.items() if k != "enable_thinking"}
            return {**kwargs, **dict(self.specials), "reasoning_effort": self.no_thinking}
        level = kwargs.get("reasoning_effort")
        if level is None:
            return {**kwargs, **dict(self.specials)}
        if level not in self.levels:
            raise ValueError(f"reasoning effort {level!r} has no level in the {self.name} template")
        return {**kwargs, **dict(self.specials), "reasoning_effort": self.levels[level]}

    def reasoning_written(self, messages: list[dict], tools, kwargs: dict) -> int:
        """How many of the messages' reasonings the prompt holds (`kwargs`: the template's, as kwargs() gives them)."""
        asked = -1
        if self.drops_reasoning:
            if kwargs.get("enable_thinking") is False:
                return 0
            if not tools and kwargs.get("drop_thinking") is not False:
                asked = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
        return sum(past_reasoning.has_reasoning(m) for m in messages[asked + 1:])

    def tools(self, tools):
        """The request's tool definitions as the template reads them."""
        if not tools:
            return tools
        if self.maker_form:
            return [t if openai_tool_definition(t) is not t else {"type": "function", "function": t} for t in tools]
        if not self.nested_tools:
            return tools
        return [{"type": "function", "function": t} for t in tools]

    def parser(self, thinking: bool, tools, **kw):
        """The output parser for this format.  A template that cannot turn thinking off may always open it."""
        if self.output == "mistral":
            return MistralOutputParser(thinking=thinking or self.no_thinking is not None, tools=tools, **kw)
        if self.output == "deepseek":
            return DsmlOutputParser(thinking=thinking, tools=tools, **kw)
        return OutputParser(thinking=thinking, tools=tools, quoted_think_end=self.quoted_think_end, **kw)

    def forced_call(self, tool_choice, tools):
        if self.output == "mistral":
            return forced_call_mistral(tool_choice, tools)
        if self.output == "deepseek":
            return forced_call_dsml(tool_choice, tools)
        return forced_call(tool_choice, tools)


_WRAP_UP = "I have thought about this long enough; time to give my answer."
# Qwen3.8-Flash-Next and the 27B (data/tokenizer): high is its xhigh, its default
QWEN38 = TemplateProfile("qwen3.8", {"low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh"}, "off",
                         "<|im_start|>assistant\n<think>\n", "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                         "\n</think>\n\n", f"\n\n{_WRAP_UP}\n</think>\n\n", 2, True, True, "qwen4exp")
# Qwen4-35B-A3B (data/tokenizer-35b): it has no medium; a client's medium (OpenAI's default level) is its default
QWEN4 = TemplateProfile("qwen4", {"low": "low", "medium": "high", "high": "high", "xhigh": "xhigh"}, "medium",
                        "<|im_start|>assistant\n<think>", "<|im_start|>assistant\n<think></think>",
                        "</think>", f"\n\n{_WRAP_UP}</think>", 0, False, False, "qwen4")
# Mistral 5 Nano (data/tokenizer-nano, mistral_common v15): no generation prompt (the model opens [THINK] itself), the
# effort in [MODEL_SETTINGS] as low, high or max, and no way to turn the thinking off: a client's "none" gets low
NANO = TemplateProfile("nano", {"low": "low", "medium": "high", "high": "high", "xhigh": "max"}, "medium",
                       "[/INST]", "[/INST]", "[/THINK]", f"\n\n{_WRAP_UP}[/THINK]", 0, False, False, "nano",
                       output="mistral", stop_tokens=("</s>",), turn_token="[INST]",
                       specials=(("bos_token", "<s>"), ("eos_token", "</s>")), nested_tools=True, no_thinking="low",
                       image_pad="[IMG]", image_start=None, image_end="[IMG_END]")
# DeepSeek-V4.1-Flash (data/tokenizer-ds41, whose template is the model's chat_template.jinja / encoding.py format):
# `<think>` right after `<｜Assistant｜>` while thinking and `</think>` there with it off (the template's "chat" mode,
# which it takes as enable_thinking=false), the answer right after the model's own `</think>` with no line break (so no
# quoted-tag tell, #537), and the reasoning from before the last question dropped unless the request declares tools
# (the template's drop_thinking, on by default: drops_reasoning).  The effort is a budget the template writes as `Reasoning Effort: n`:
# a client's minimal and low are its low (50; DeepSeek's API: "`minimal` is accepted and mapped to `low`", and only
# `none` turns the thinking off), medium and high its high (75: it has no level between), xhigh its max (100).  EFFORT
# folds a client's "max" into xhigh, so that is the only way to 100 (the template's own map gives xhigh 75, as
# DeepSeek's API does; Nano's profile makes the same choice).  call_gap is 0 because the two newlines the template puts
# between `</think>` (or the answer) and a call block are part of forced_call_dsml's opener: run() writes it after
# `</think>` with the thinking off, where the thinking ended and after the budget's wrap-up alike.
DS41 = TemplateProfile("deepseek", {"low": "low", "medium": "high", "high": "high", "xhigh": "max"}, "off",
                       "<｜Assistant｜><think>", "<｜Assistant｜></think>",
                       "</think>", f"\n\n{_WRAP_UP}</think>", 0, False, False, "deepseek",
                       output="deepseek", stop_tokens=("<｜end▁of▁sentence｜>",), turn_token="<｜User｜>",
                       image_pad="<｜deepseek_image｜>", image_start=None, image_end=None, drops_reasoning=True, minimal="low")
PROFILES = (QWEN38, QWEN4, NANO, DS41)


def template_profile(template: ChatTemplate) -> TemplateProfile:
    """The profile whose levels the template takes, whose refused level it raises on, and whose generation prompts it
    writes; ValueError naming what it does write when none fits."""
    user = [{"role": "user", "content": "profile_probe_user"}]

    def render(**kwargs):
        try:
            return template.render(user, **kwargs)
        except jinja2.exceptions.TemplateError as e:
            return e

    seen = {"thinking": render(), "off": render(enable_thinking=False)}
    for p in PROFILES:
        prompts = [render(reasoning_effort=v) for v in set(p.levels.values())]
        if (all(isinstance(x, str) and x.endswith(p.opens) for x in [seen["thinking"], *prompts])
                and isinstance(seen["off"], str) and seen["off"].endswith(p.closed)
                and isinstance(render(reasoning_effort=p.refused), Exception)):
            return p
    raise ValueError(f"the chat template is none this server knows ({', '.join(p.name for p in PROFILES)}): its "
                     f"generation prompt ends {_tail(seen['thinking'])} thinking and {_tail(seen['off'])} with "
                     "enable_thinking=false")


def _tail(rendered) -> str:
    return repr(rendered[-40:]) if isinstance(rendered, str) else f"in an error ({rendered})"


def _has_image(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in IMAGE_PARTS for p in content)


def _image_source(part: dict) -> str:
    """An image part's source as one string: a data: URL, an http(s) URL or a local file path.
    OpenAI: {"type": "image_url", "image_url": {"url": ...}} (or "image_url": "..."), Responses-style
    {"type": "input_image", "image_url": ...}; Anthropic: {"type": "image", "source": {"type": "base64",
    "media_type": ..., "data": ...}} or {"source": {"type": "url", "url": ...}}."""
    if part.get("type") == "image":
        src = part.get("source") or {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _parts_of(content, keep_text: bool = False):
    """Message content for the template: a string when there is no image (unchanged behaviour), otherwise the
    template's list form - text items and image items, in order - whose image items carry their source.  `keep_text`
    keeps each text block as its own part even without an image, so the template's blank-line join renders them apart."""
    if not isinstance(content, list):
        return _text_of(content)
    if not keep_text and not _has_image(content):
        return _text_of(content)
    items = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") in IMAGE_PARTS:
            items.append({"type": "image", "source": _image_source(part)})
        elif part.get("type") in TEXT_PARTS and (keep_text or "text" in part):
            items.append({"type": "text", "text": part.get("text", "")})
    return items


# The blocks a messages request may carry: text, the image parts, thinking, tool_use and tool_result.
# redacted_thinking is allowed only to be dropped without an error: another server's encrypted reasoning, which
# carries nothing this server can read - the same reason responses.py's _reasoning_text gives for another server's
# encrypted_content.  A reply that has nothing else is counted (front/past_reasoning.py) and said once.
ANTHROPIC_BLOCKS = ("text",) + IMAGE_PARTS + ("thinking", "tool_use", "tool_result", "redacted_thinking")
# ... and a message of any role but the assistant's, which has no reasoning: such a block in it is left out like any other it cannot carry
ANTHROPIC_ASKED = tuple(k for k in ANTHROPIC_BLOCKS if k not in ("thinking", "redacted_thinking"))


def _check_parts(content, path: str, kinds):
    """A request's content parts (on chat) or content blocks (on messages), looked at while the request is converted.
    A part whose type this server does not read (a file, audio, a document, Anthropic's tool_reference,
    search_result, server_tool_use / web_search_tool_result blocks, ...) is left out of the prompt exactly as it always
    was, with a debug line: real clients (Claude Code, Codex, opencode, Cline, Continue, Open WebUI) send such parts
    next to text the model can answer from, so refusing them would break requests that work.  A "refusal" part is read
    as its text, as /v1/responses does.  Content that is not a list, and a part that is not an object, passes through
    unchanged."""
    if not isinstance(content, list):
        return content
    out = content
    for j, part in enumerate(content):
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind == "refusal":
            if out is content:
                out = list(content)
            out[j] = {"type": "text", "text": part.get("refusal") or ""}
        elif kind not in kinds:
            LOGGER.debug("%s[%d].type: content part of type %r is not read by this server; left out of the prompt",
                         path, j, kind)
    return out


def _image_block_source(block: dict) -> str:
    source = block.get("source")
    return source if isinstance(source, str) else _image_source(block)


def _picture_slots(content) -> list[tuple[list, int]]:
    if not isinstance(content, list):
        return []
    return [(content, i) for i, block in enumerate(content)
            if isinstance(block, dict) and block.get("type") in IMAGE_PARTS]


def _ds41_picture_slots(messages: list[dict]) -> list[tuple[list, int]]:
    """DS41's replaceable image occurrences in the order its template renders them: consecutive user/tool turns merge, then each
    user turn's tool_result blocks are sorted by the preceding assistant's tool_calls order (the template's
    sort_tool_results_by_call_order), and pictures inside a tool_result stay at that block's place.  The message
    order is computed without changing the caller's request."""
    merged = []
    for msg in messages:
        role = msg.get("role")
        if role == "tool":
            content = msg.get("content")
            if msg.get("content_blocks") and not isinstance(content, str):
                content = msg.get("content_blocks")
            result = [{"type": "tool_result", "tool_use_id": msg.get("tool_call_id", ""), "content": content}]
            slot = (result, 0)
            if merged and merged[-1]["role"] == "user":
                merged[-1]["blocks"].append(slot)
            else:
                merged.append({"role": "user", "blocks": [slot], "task": None})
        elif role == "user":
            raw = msg.get("content")
            content = msg.get("content_blocks") if msg.get("content_blocks") is not None else raw
            blocks = [(content, i) for i in range(len(content))] if isinstance(content, list) else []
            if merged and merged[-1]["role"] == "user" and merged[-1].get("task") is None:
                merged[-1]["blocks"] += blocks
            else:
                merged.append({"role": "user", "blocks": blocks, "task": msg.get("task")})
        else:
            merged.append({"role": role, "msg": msg})

    out: list[tuple[list, int]] = []
    call_order: dict[str, int] = {}
    for entry in merged:
        if entry["role"] == "user":
            blocks = entry["blocks"]
            def is_result(slot):
                content, i = slot
                return isinstance(content[i], dict) and content[i].get("type") == "tool_result"

            results = [slot for slot in blocks if is_result(slot)]
            if len(results) > 1:
                ordered = iter(sorted(results, key=lambda slot: call_order.get(slot[0][slot[1]].get("tool_use_id", ""), 0)))
                blocks = [next(ordered) if is_result(slot) else slot for slot in blocks]
            for content, i in blocks:
                block = content[i]
                if not isinstance(block, dict):
                    continue
                if block.get("type") in IMAGE_PARTS:
                    out.append((content, i))
                elif block.get("type") == "tool_result":
                    out.extend(_picture_slots(block.get("content")))
            continue
        msg = entry["msg"]
        if entry["role"] == "assistant" and msg.get("tool_calls"):
            call_order = {}
            for idx, tc in enumerate(msg["tool_calls"]):
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                call_id = tc.get("id") or fn.get("id", "")
                if call_id:
                    call_order[call_id] = idx
        content = msg.get("content")
        if entry["role"] != "user" and not isinstance(content, str) and msg.get("content_blocks"):
            content = msg.get("content_blocks")
        out.extend(_picture_slots(content))
    return out


def _ds41_last_user(messages: list[dict]) -> int | None:
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if msg.get("role") == "user" and not (msg.get(LATE_NOTE) or msg.get(TOOL_RESULT_COMPANION)):
            return i
    return None


def ds41_picture_history_end(messages: list[dict]) -> int:
    """Start of the last user turn, including its follow-up tool calls and results."""
    return _ds41_last_user(messages) or 0


def trim_ds41_images(messages: list[dict], limit: int, step: int) -> tuple[int, int]:
    """Replace pictures and return the number removed and the original total."""
    slots = _ds41_picture_slots(messages)
    excess = len(slots) - limit
    if excess <= 0:
        return 0, len(slots)

    def round_up(n):
        return (n + step - 1) // step * step

    user = _ds41_last_user(messages)
    after_assistant = next((i + 1 for i in range(len(messages) - 1, -1, -1)
                            if messages[i].get("role") == "assistant"), None)
    boundaries = [i for i in (user, after_assistant) if i is not None]
    start = min(boundaries, default=0)
    older = len(_ds41_picture_slots(messages[:start]))
    rounded = round_up(excess)
    if rounded <= older:
        removed = rounded
    else:
        user_pictures = 0 if user is None else len(_ds41_picture_slots(messages[user:user + 1]))
        base = older + max(0, user_pictures - limit)
        if excess <= base:
            removed = base
        else:
            # Tool pictures accumulate in batches, but rounding stops before
            # the results of the assistant call that is being answered now.
            completed = len(_ds41_picture_slots(messages[:after_assistant or 0]))
            removed = max(excess, min(base + round_up(excess - base), completed))
    for content, i in slots[:removed]:
        content[i] = {"type": "text", "text": "[older image omitted]"}
    return removed, len(slots)


def images_of(messages: list[dict], profile: "TemplateProfile | None" = None) -> list[str]:
    """The image sources of the rendered conversation, in prompt order (the template renders one image marker per
    image item, message by message: Qwen's start/pad/end, Nano's [IMG], DeepSeek's image marker).  DeepSeek merges
    user/tool turns and sorts their tool_result blocks, so its sources come from the merged, sorted turns; the other
    templates keep the message walk."""
    if profile is not None and profile.output == "deepseek":
        return [_image_block_source(content[i]) for content, i in _ds41_picture_slots(messages)]
    return [item["source"] for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") == "image"]


def has_picture(messages: list[dict]) -> bool:
    """Whether a converted message list carries any image part, including one inside a tool result."""
    for m in messages:
        for content in (m.get("content"), m.get("content_blocks")):
            if not isinstance(content, list):
                continue
            if any(isinstance(p, dict) and p.get("type") in IMAGE_PARTS for p in content):
                return True
            if any(isinstance(p, dict) and p.get("type") == "tool_result" and _has_image(p.get("content"))
                   for p in content):
                return True
    return False


def order_tool_results(messages: list[dict], profile: "TemplateProfile | None" = None) -> list[dict]:
    """Put tool results across consecutive user/tool turns into the preceding assistant's call order when a DS41
    request has a picture.  The stable key matches its template and `_ds41_images`: an unmatched or missing id sorts
    at index 0, duplicate ids use their last index, duplicate results keep their order.  Other profiles and
    picture-free requests are returned unchanged, so text-only prompts stay as they are."""
    if profile is None or profile.output != "deepseek" or not has_picture(messages):
        return messages
    out = list(messages)

    def user_like(msg, at):
        # _late_system_to_user turns a system message after the first into a user turn before the template merges
        return msg.get("role") in ("user", "tool") or (msg.get("role") == "system" and at > 0)

    call_ids: list[str] = []
    i = 0
    while i < len(out):
        m = out[i]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            call_ids = []
            for c in m["tool_calls"]:
                if not isinstance(c, dict):
                    call_ids.append("")
                    continue
                fn = c.get("function") if isinstance(c.get("function"), dict) else {}
                call_ids.append(c.get("id") or fn.get("id", ""))
            i += 1
            continue
        if not user_like(m, i):
            i += 1
            continue
        j = i
        while j < len(out) and user_like(out[j], j):
            j += 1
        slots = [k for k in range(i, j) if out[k].get("role") == "tool"]
        if len(slots) > 1:
            ranks = {cid: k for k, cid in enumerate(call_ids) if cid}
            ordered = sorted((out[k] for k in slots),
                             key=lambda x: ranks.get(x.get("tool_call_id") or "", 0))
            for k, x in zip(slots, ordered):
                out[k] = x
        i = j
    return out


# #537: a literal <think> / </think> inside a message's text is plain text, not the model's reasoning markers.  The
# tokenizer matches those two strings as their special tokens everywhere (GGUF token type 4, as llama.cpp does), so
# a user quoting "</think>" used to hand the model a real end-of-reasoning token.  Before the template is rendered
# they are swapped for these private-use characters, and the server encodes the spans they mark as ordinary text.
THINK_TAGS = {"<think>": "\U000F0E01", "</think>": "\U000F0E02"}
# #554: the vision markers the same way.  They are special tokens only where the template writes them for an image
# item; the same strings in a message's text (an agent reading chat_template.jinja, a tool result quoting it) became
# the same special ids, so text with <|vision_start|><|image_pad|> before a picture took that picture's embeddings
VISION_TAGS = {"<|vision_start|>": "\U000F0E03", "<|image_pad|>": "\U000F0E04", "<|vision_end|>": "\U000F0E05",
               "<|video_pad|>": "\U000F0E06"}
# #2026: `</tool_call>` the same way.  A user asking for the string verbatim handed the model the real end-of-call token
# (type 4, matched everywhere); it copied that token into its answer and the reply came back empty.  An assistant
# message keeps its own: a client replaying the model's raw call text sends the tokens the model wrote.
# 0.1.44: `<tool_call>`, `<tool_response>` and `</tool_response>` are type 4 too (ids 248058, 248066, 248070), so a quoted
# one handed the model the real call / tool-result marker in the same way (found by 47Hunter47 in #2026).  The template
# writes the tool-result markers around a tool message itself; only the text inside a message is marked.
TOOL_LITERAL_TAGS = {"</tool_call>": "\U000F0E07", "<tool_call>": "\U000F0E08", "<tool_response>": "\U000F0E09",
                     "</tool_response>": "\U000F0E0A"}
# DeepSeek-V4.1 (data/tokenizer-ds41): its call markup token `｜DSML｜` and the `<dsml:` / `</dsml:` pieces are type 4 as
# well (ids 128825, 128840, 128841), so a tool result quoting a call (a file that documents the format) handed the model
# real markup.  The model's own encoder (encoding.py tokenize_prompt) reads the text of every message as text, the
# assistant's too, so unlike `</tool_call>` an assistant message keeps none: its calls are written from "tool_calls".
# No other model has such tokens, and none of their prompts is marked for them: literal_tags() adds these for DeepSeek's profile.
DSML_TAGS = {"｜DSML｜": "\U000F0E0B", "<dsml:": "\U000F0E0C", "</dsml:": "\U000F0E0D"}
LITERAL_TAGS = {**THINK_TAGS, **VISION_TAGS, **TOOL_LITERAL_TAGS}
THINK_MARKS = {v: k for k, v in LITERAL_TAGS.items()}
CONTROL_MARK0 = 0xF0E10      # the control tokens' marks start here, clear of the two sets above


class LiteralTags(dict):
    """Texts and their marks, with a way to find which of them a text holds that does not search it for each: DeepSeek's
    pack has 1,291 of them, and a conversation of 130K tokens goes through here again every turn.  By the first two
    characters of the texts (nearly all of DeepSeek's share theirs), the lengths there are and the texts themselves."""

    @functools.cached_property
    def by_start(self) -> dict[str, tuple[list[int], set[str]]]:
        out = {}
        for tag in self:
            lengths, tags = out.setdefault(tag[:2], (set(), set()))
            lengths.add(len(tag))
            tags.add(tag)
        return {start: (sorted(lengths), tags) for start, (lengths, tags) in out.items()}

    @functools.cached_property
    def own(self) -> "LiteralTags":
        """The tags of an assistant message's text: it keeps its calls' markup as written."""
        return LiteralTags((t, v) for t, v in self.items() if t not in TOOL_LITERAL_TAGS)

    @functools.cached_property
    def marks(self) -> tuple[dict[str, str], re.Pattern]:
        """Each mark's tag, and the pattern of a mark."""
        return {mark: tag for tag, mark in self.items()}, re.compile(_any_of(self.values()))

    def inside(self, text: str, first: bool = False) -> set[str]:
        """The tags `text` holds (`first`: one of them is enough)."""
        found = set()
        for start, (lengths, tags) in self.by_start.items():
            i = text.find(start)
            while i >= 0:
                for n in lengths:
                    if text[i:i + n] in tags:
                        found.add(text[i:i + n])
                        if first:
                            return found
                i = text.find(start, i + 1)
        return found


def literal_tags(controls, profile: "TemplateProfile | None" = None) -> dict[str, str]:
    """LITERAL_TAGS plus a mark for each control token's text (`controls`: the tokenizer's CONTROL literals,
    <|im_start|>, <|im_end|>, <|endoftext|>, ...).  The rendered prompt is encoded with those literals parsed, so one
    written inside a message - a file an agent reads, a pasted chat template - opened or ended a turn there.  Longest
    first, as the tokenizer matches them: a literal inside a longer one is not marked before it.  `profile`: the
    template's; DeepSeek's has DSML_TAGS too."""
    known = LITERAL_TAGS
    if profile is not None and profile.output == "deepseek":
        known = {**known, **DSML_TAGS, DS41.image_pad: "\U000F0E0E"}
    tags = {**known, **{c: chr(CONTROL_MARK0 + k) for k, c in enumerate(c for c in controls if c not in known)}}
    tags = dict(sorted(tags.items(), key=lambda t: -len(t[0])))
    marks = set(tags.values())
    # A literal with a mark in it may only come to be as another one is replaced: such a pack is gone through one by one.
    return tags if any(c in marks for tag in tags for c in tag) else LiteralTags(tags)


def _mark(text: str, tags: dict[str, str] = LITERAL_TAGS) -> str:
    if isinstance(tags, LiteralTags):   # a tag that is not there now is not there after another's mark took its place
        held = tags.inside(text)
        if not held:
            return text
        tags = {tag: mark for tag, mark in tags.items() if tag in held}
    for tag, mark in tags.items():
        text = text.replace(tag, mark)
    return text


def _mark_deep(v, tags: dict[str, str] = LITERAL_TAGS):
    if isinstance(v, str):
        return _mark(v, tags)
    if isinstance(v, dict):
        return {(_mark(k, tags) if isinstance(k, str) else k): _mark_deep(x, tags) for k, x in v.items()}
    if isinstance(v, list):
        return [_mark_deep(x, tags) for x in v]
    return v


def _has_tag(v, tags: dict[str, str] = LITERAL_TAGS) -> bool:
    if isinstance(v, str):
        return bool(tags.inside(v, first=True)) if isinstance(tags, LiteralTags) else any(tag in v for tag in tags)
    if isinstance(v, dict):
        return any(_has_tag(k, tags) or _has_tag(x, tags) for k, x in v.items())
    if isinstance(v, list):
        return any(_has_tag(x, tags) for x in v)
    return False


_TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE = "<tool_response>", "</tool_response>"


def _keep_tool_result_wrap(content, tags: dict[str, str]):
    """A user message whose whole text is <tool_response>...</tool_response> (a client that formats a tool result the way
    the template does for a tool message) keeps that outer pair as the markers - the template tells such a turn from a
    real question by exactly that pair - and only the text inside is marked.  None: not such a message."""
    o, c = _TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE

    def wrap(text: str, first: bool, last: bool) -> str:
        i = text.index(o) + len(o) if first else 0
        j = text.rindex(c) if last else len(text)
        head = _mark(text[:i - len(o)], tags) + o if first else ""
        tail = c + _mark(text[j + len(c):], tags) if last else ""
        return head + _mark(text[i:j], tags) + tail

    if isinstance(content, str):
        body = content.strip()
        if len(body) >= len(o) + len(c) and body.startswith(o) and body.endswith(c):
            return wrap(content, True, True)
        return None
    if not (isinstance(content, list) and content and all(isinstance(x, dict) and "text" in x for x in content)):
        return None
    texts = [x["text"] for x in content]
    if not all(isinstance(t, str) for t in texts):
        return None
    body = "".join(texts).strip()
    if not (len(body) >= len(o) + len(c) and body.startswith(o) and body.endswith(c)):
        return None
    if not (texts[0].lstrip().startswith(o) and texts[-1].rstrip().endswith(c)):
        return None          # the pair is split across parts: mark it all, as before
    if len(content) == 1:
        return [{**content[0], "text": wrap(texts[0], True, True)}]
    return ([{**content[0], "text": wrap(texts[0], True, False)}] +
            [_mark_deep(x, tags) for x in content[1:-1]] +
            [{**content[-1], "text": wrap(texts[-1], False, True)}])


def mark_think_literals(messages: list[dict], tools: list[dict] | None, tags: dict[str, str] = LITERAL_TAGS,
                        tool_response_wrap: bool = True):
    """#537: (messages, tools) with every literal <think> / </think> (#554: and vision marker) in their text swapped for
    LITERAL_TAGS' marks (or `tags`': literal_tags() adds the control tokens' texts), and
    whether there was one (None: no change, the same objects back - a prompt without them renders as it always did).
    An assistant message whose content opens with a whole <think>...</think> block (clients that send the reasoning
    inline) keeps that one block as the model's markers, as before.  `tool_response_wrap`
    (TemplateProfile.tool_response_wrap): a user turn that is all <tool_response>...</tool_response> keeps that pair."""
    if not _has_tag(messages, tags) and not _has_tag(tools, tags):
        return messages, tools, False
    out = []
    own = tags.own if isinstance(tags, LiteralTags) else {t: v for t, v in tags.items() if t not in TOOL_LITERAL_TAGS}
    for m in messages:
        m = dict(m)
        content = m.get("content")
        mine = own if m.get("role") == "assistant" else tags
        for k, v in m.items():
            if k != "role":
                m[k] = _mark_deep(v, mine)
        if m.get("role") == "user" and tool_response_wrap:
            kept = _keep_tool_result_wrap(content, tags)
            if kept is not None:
                m["content"] = kept
        if m.get("role") == "assistant" and isinstance(content, str) and content.lstrip().startswith("<think>") \
                and "</think>" in content:
            i, j = content.index("<think>") + len("<think>"), content.index("</think>")
            m["content"] = (content[:i] + _mark(content[i:j], own) + "</think>" +
                            _mark(content[j + len("</think>"):], own))
        out.append(m)
    return out, _mark_deep(tools, tags), True


_THINK_MARK_RE = re.compile("|".join(THINK_MARKS))


def _any_of(chars) -> str:
    """A pattern for one of `chars` as the ranges they make up.  The marks are consecutive characters, so that is a comparison or two at
    each place of a prompt, where alternatives, or a class of single characters this high up, are each tried there: a second for 450 KB
    with DeepSeek's 1,291."""
    runs = []
    for c in sorted(map(ord, chars)):
        if runs and c == runs[-1][1] + 1:
            runs[-1][1] = c
        else:
            runs.append([c, c])
    return "[" + "".join(f"\\U{a:08x}-\\U{b:08x}" for a, b in runs) + "]"


def unmark_think_literals(prompt: str, tags: dict[str, str] = LITERAL_TAGS) -> tuple[str, list[tuple[int, int]]]:
    """The rendered prompt with THINK_TAGS' marks turned back into the tags' text, and the (start, end) spans of those
    tags in it: the server encodes them as ordinary text (the tokenizer's encode_plain_spans)."""
    marks, mark_re = (THINK_MARKS, _THINK_MARK_RE) if tags is LITERAL_TAGS else \
        (tags if isinstance(tags, LiteralTags) else LiteralTags(tags)).marks
    out, spans, pos, n = [], [], 0, 0
    for m in mark_re.finditer(prompt):
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        tag = marks[m.group(0)]
        out.append(tag)
        spans.append((n, n + len(tag)))
        n += len(tag)
        pos = m.end()
    out.append(prompt[pos:])
    return "".join(out), spans


def _late_system_to_user(messages: list[dict]) -> list[dict]:
    """The chat template takes a system message only at the start ("System message must be at the beginning").
    Clients also send them mid-conversation - Claude Code's hook context as {"role": "system"} after the first user
    turn, some OpenAI clients a late "developer" message (issue #56) - so those become user messages, in place:
    merging them into the first one would change the prompt's start and cost the conversation cache every turn."""
    return [dict(m, role="user", **{LATE_NOTE: True}) if m.get("role") == "system" and i > 0 else m
            for i, m in enumerate(messages)]


def _object_list(value, name: str) -> list[dict]:
    """#460: a request's "messages" (or a message's "tool_calls") as a list of objects.  Some clients send the array
    double-encoded, as a JSON string, which used to be iterated character by character and crashed on m.get: such a
    string is decoded.  Anything that is still not a list of objects is a ValueError, which the server answers with
    a 400 naming the field.  None (or no field) is an empty list, as a missing field always was."""
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError(f"{name} must be a list of objects (a string was sent that is not JSON)") from None
    if not isinstance(value, list) or not all(isinstance(m, dict) for m in value):
        raise ValueError(f"{name} must be a list of objects")
    return value


_TOOL_ORDERS: "OrderedDict[frozenset, tuple]" = OrderedDict()   # a set of tool names -> the order it first came in
_TOOL_ORDERS_LOCK = threading.Lock()
_TOOL_ORDERS_MAX = 64


def _stable_tool_order(tools: list[dict], name_of) -> list[dict]:
    """The same set of tools comes back in the order it was first seen.  Clients send their tools in the order their
    MCP servers finished registering, which can differ from one request (or one client restart) to the next, and the
    template renders the tool list before the system prompt: one swap moves the shared prefix back thousands of
    tokens and the whole conversation is read again (opencode issue 23571).  A request's first sight of a tool set
    is untouched (so its prompt is byte for byte what the client sent); later requests with the same names in
    another order are put back in that first order.  Duplicate names, or a single tool: left as sent."""
    if len(tools) < 2:
        return tools
    names = [name_of(t) for t in tools]
    if len(set(names)) != len(names):
        return tools
    key = frozenset(names)
    with _TOOL_ORDERS_LOCK:
        order = _TOOL_ORDERS.get(key)
        if order is None:
            _TOOL_ORDERS[key] = tuple(names)
            while len(_TOOL_ORDERS) > _TOOL_ORDERS_MAX:
                _TOOL_ORDERS.popitem(last=False)
            return tools
        _TOOL_ORDERS.move_to_end(key)
    pos = {n: k for k, n in enumerate(order)}
    return sorted(tools, key=lambda t: pos[name_of(t)])


def openai_tool_definition(tool: dict) -> dict:
    """The definition used for a tool's name and schema, inside the OpenAI envelope if given."""
    return tool.get("function", tool) if tool.get("type") == "function" else tool


def _tool_list(value, wrapper: str | None) -> list[dict]:
    """#592: a request's "tools" as a list of tool objects, each with a name - in the OpenAI shape
    {"type": "function", "function": {"name": ...}} (`wrapper` "function"; a bare {"name": ...} is still taken), or
    in the Anthropic shape {"name": ...} (`wrapper` None).  A value that is not (a string such as "auto", a list of
    names, an object without a name) is a ValueError - a 400 naming the field - where it used to take the request
    thread down with no reply at all.  No value (or an empty one) is no tools, as always.  A tool's schema -
    "parameters" in the OpenAI shape, "input_schema" in the Anthropic one - is an object when it is there, for the
    same reason: a string or a list passed and raised later instead, on the model's first call of that tool."""
    if not value:
        return []
    shape = ('{"type": "function", "function": {"name": ..., "parameters": {...}}}' if wrapper else
             '{"name": ..., "input_schema": {...}}')
    try:
        tools = _object_list(value, "tools")
    except ValueError:
        raise ValueError(f"tools must be a list of tool objects, each {shape}") from None
    key = "parameters" if wrapper else "input_schema"
    definition = openai_tool_definition if wrapper else lambda t: t
    for i, t in enumerate(tools):
        fn = definition(t)
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise ValueError(f"tools[{i}] has no name: each tool must be {shape}")
        schema = fn.get(key)
        if schema is not None and not isinstance(schema, dict):
            # it reached parse_tool_call and the stream parser as the tool's schema, whose .get("properties") raised
            # AttributeError in the request thread - after the 200 and whatever the model had said before the call
            raise ValueError(f'tools[{i}] ({fn["name"]}): "{key}" must be an object (the JSON schema of its '
                             f"parameters), not {type(schema).__name__}")
    return _stable_tool_order(tools, lambda t: definition(t)["name"])


def tool_arguments(raw) -> dict:
    """A call's arguments from a client's history -> the mapping the template renders (both APIs).  A JSON object
    (as text or already parsed) is used as it is; empty is {}; anything else (cut-off or malformed JSON, a list, a
    number) is kept as text under "arguments" instead of refusing the whole conversation (#510)."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except ValueError:
            return {"arguments": raw}
        return value if isinstance(value, dict) else {"arguments": raw}
    return {"arguments": json.dumps(raw, ensure_ascii=False)}


def openai_to_messages(req: dict, past: past_reasoning.Past | None = None,
                       minimal: str | None = None, profile: "TemplateProfile | None" = None) -> tuple[list[dict], list[dict] | None, dict]:
    """OpenAI Chat Completions -> (template messages, template tools, template kwargs).  `past`: gets what the earlier
    replies came back with.  `minimal`: effort_kwargs'.  `profile`: DS41 puts picture tool results in call order."""
    messages = []
    for i, m in enumerate(_object_list(req.get("messages"), "messages")):
        role = m.get("role")
        if role == "developer":
            role = "system"
        # an image is read in a user, tool or assistant message; the system prompt takes text only, as _text_of reads
        images = role in ("user", "tool", "assistant")
        content = _check_parts(m.get("content"), f"messages[{i}].content", (TEXT_PARTS + IMAGE_PARTS if images else TEXT_PARTS)
                               + (past_reasoning.CONTENT_KINDS if role == "assistant" else ()))
        out = {"role": role, "content": _parts_of(content) if images else _text_of(content)}
        if role == "tool" and m.get("tool_call_id") is not None:
            out["tool_call_id"] = m["tool_call_id"]       # a template may order a call's results by it (Qwen4's)
        reasoning = past_reasoning.of_message(m, past) if role == "assistant" else ""
        if reasoning:
            out["reasoning_content"] = reasoning
        if m.get("tool_calls"):
            calls = []
            for c in _object_list(m["tool_calls"], "tool_calls"):
                fn = c.get("function", c)
                if not isinstance(fn, dict):
                    raise ValueError("tool_calls must be a list of objects (each with a \"function\" object)")
                call = {"function": {"name": fn.get("name"), "arguments": tool_arguments(fn.get("arguments"))}}
                if c.get("id") is not None:
                    call["id"] = c["id"]
                calls.append(call)
            out["tool_calls"] = calls
        messages.append(out)
    tools = _tool_list(req.get("tools"), "function") or None
    if tools and not (profile and profile.maker_form):
        tools = [openai_tool_definition(t) for t in tools]
    kwargs = {}
    # OpenAI Chat Completions: "reasoning_effort"; Responses style: "reasoning": {"effort": ...}
    reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
    given = req.get("reasoning_effort")
    # `false` is a level (thinking off, effort_kwargs): an `or` between the two fields dropped it
    kwargs.update(effort_kwargs(given if given is not None and given != "" else reasoning.get("effort"), minimal))
    # the vLLM / llama.cpp convention: {"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "low"}}
    for k, v in (req.get("chat_template_kwargs") or {}).items():
        if k == "enable_thinking" and not v:
            kwargs = {"enable_thinking": False}
        elif k == "reasoning_effort" and "enable_thinking" not in kwargs:
            kwargs.update(effort_kwargs(v, minimal))
    kwargs.update(drop_kwargs(req))
    messages = order_tool_results(messages, profile)
    if past is not None:
        past.saw(messages)
    return _late_system_to_user(messages), tools, kwargs


BILLING_HEADER = "x-anthropic-billing-header:"


def pin_billing_stamp(system: str) -> str:
    """Claude Code starts its system prompt with `x-anthropic-billing-header: cc_version=2.1.170.bf4;
    cc_entrypoint=sdk-cli; cch=b145e;`.  cch changes on EVERY request and the version's 4th part on every session, so
    the prompt changed ~22K tokens in (after the tool list) on every turn and the conversation cache could only reuse
    up to its last 16K checkpoint: half of every agent prompt was read again.  Both stamps are pinned to f's, as
    llama.cpp does (ggml-org/llama.cpp#21793); only a header at the very start of the system text is touched, and
    only inside its first 160 characters."""
    if not system.startswith(BILLING_HEADER):
        return system
    s = list(system)
    cch = system.find("cch=", len(BILLING_HEADER))
    if 0 <= cch <= 160:
        v, end = cch + 4, system.find(";", cch + 4)
        if end > v and end - v <= 16:
            s[v:end] = "f" * (end - v)
    cv = system.find("cc_version=")
    if 0 <= cv <= 160:
        v, end = cv + len("cc_version="), system.find(";", cv)
        if v < end and end - v <= 64:
            parts = system[v:end].split(".")
            if len(parts) > 3:
                tail = v + len(".".join(parts[:3])) + 1
                s[tail:end] = "f" * (end - tail)
    return "".join(s)


def anthropic_to_messages(req: dict, think_unasked: bool = True, past: past_reasoning.Past | None = None,
                          minimal: str | None = None,
                          profile: "TemplateProfile | None" = None) -> tuple[list[dict], list[dict] | None, dict]:
    """Anthropic Messages -> (template messages, template tools, template kwargs).  `past`, `minimal`: as
    openai_to_messages'.  `profile`: DS41 keeps mixed picture/tool-result order; other profiles keep their old
    conversion.  `think_unasked`: a request
    without "thinking", an effort or a budget gets the template's default (it thinks), as through 0.1.31; False
    renders it without thinking (#278, the config's "anthropic_thinking": "on_request")."""
    messages = []
    deepseek = profile is not None and profile.output == "deepseek"
    system = req.get("system")
    if system:
        messages.append({"role": "system",
                         "content": pin_billing_stamp(_text_of(_check_parts(system, "system", TEXT_PARTS)))})
    for i, m in enumerate(_object_list(req.get("messages"), "messages")):
        kinds = ANTHROPIC_BLOCKS if m.get("role") == "assistant" else ANTHROPIC_ASKED
        content = _check_parts(m.get("content"), f"messages[{i}].content", kinds)
        if isinstance(content, str):
            messages.append({"role": m["role"], "content": content})
            continue
        has_tool_result = any(isinstance(b, dict) and b.get("type") == "tool_result" for b in (content or []))
        if m.get("role") == "user" and _has_image(content) and not has_tool_result:
            messages.append({"role": "user", "content": _parts_of(content)})
            continue
        text, reasoning, calls, parts, unread = [], [], [], [], []
        # Only DeepSeek's turn with a picture keeps mixed user blocks in their order; other profiles keep their old
        # conversion, and null content (tolerated before) iterates nothing.
        companion = {TOOL_RESULT_COMPANION: True} if deepseek and m.get("role") == "user" and has_tool_result else {}
        asks_with_image = deepseek and (
            _has_image(content) or any(
                isinstance(b, dict) and b.get("type") == "tool_result" and _has_image(b.get("content"))
                for b in (content or [])))
        for j, block in enumerate(content or []):
            kind = block.get("type")
            if kind not in kinds:
                continue
            if kind == "text":
                text.append(block.get("text", ""))
                parts.append(block)
            elif kind in IMAGE_PARTS:
                parts.append(block)
            elif kind == "thinking":
                reasoning.append(block.get("thinking", ""))
            elif kind == "redacted_thinking":
                unread.append(kind)
            elif kind == "tool_use":
                call = {"function": {"name": block.get("name"), "arguments": tool_arguments(block.get("input"))}}
                if block.get("id") is not None:
                    call["id"] = block["id"]
                calls.append(call)
            elif kind == "tool_result":
                # A tool's image (Claude Code's Read of a picture) reaches the encoder like a user's, as the OpenAI
                # path's tool messages already do; a text-only result is one string, as before.  User content blocks
                # before a result stay in front of it (and blocks after it behind it) so mixed text/picture/tool_result
                # blocks keep their order.
                if m.get("role") == "user" and asks_with_image and (text or calls or reasoning or parts):
                    out = {"role": m["role"], "content": (
                        _parts_of(parts, keep_text=True) if asks_with_image and parts else
                        _parts_of(parts) if _has_image(parts) else "".join(text)), **companion}
                    if reasoning:
                        out["reasoning_content"] = "".join(reasoning)
                    if calls:
                        out["tool_calls"] = calls
                    messages.append(out)
                    text, reasoning, calls, parts = [], [], [], []
                checked = _check_parts(block.get("content"), f"messages[{i}].content[{j}].content",
                                       TEXT_PARTS + IMAGE_PARTS)
                result = {"role": "tool", "content": _parts_of(checked, keep_text=asks_with_image)}
                if block.get("tool_use_id") is not None:
                    result["tool_call_id"] = block["tool_use_id"]
                messages.append(result)
        if not past_reasoning.more_than_blanks("".join(reasoning)):
            past_reasoning.nothing_in(unread, past)
        if text or calls or reasoning or parts:
            # an image sent beside tool results stays in this turn instead of being dropped
            out = {"role": m["role"], "content": (
                _parts_of(parts, keep_text=True) if asks_with_image and parts else
                _parts_of(parts) if _has_image(parts) else "".join(text)), **companion}
            if reasoning:
                out["reasoning_content"] = "".join(reasoning)
            if calls:
                out["tool_calls"] = calls
            messages.append(out)
    tools = [{"name": t["name"], "description": t.get("description", ""), "parameters": t.get("input_schema", {})}
             for t in _tool_list(req.get("tools"), None)] or None
    kwargs = {}
    # Anthropic: "thinking": {"type": "disabled"} or {"type": "enabled", "budget_tokens": N};
    # "output_config": {"effort": "low" | "medium" | "high"}
    thinking = req.get("thinking")
    effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
    # 0.1.45: Anthropic's budget_tokens is a real budget, not only a level: the thinking is closed (wrap-up, </think>,
    # the answer) after that many tokens.  A reasoning_budget_tokens of the request's own wins.
    bt = thinking.get("budget_tokens") if isinstance(thinking, dict) and thinking.get("type") != "disabled" else None
    if isinstance(bt, int) and not isinstance(bt, bool) and bt > 0 and req.get("reasoning_budget_tokens") is None:
        req["reasoning_budget_tokens"] = bt
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        kwargs["enable_thinking"] = False
    elif effort:
        kwargs.update(effort_kwargs(effort, minimal))
    elif isinstance(thinking, dict) and thinking.get("budget_tokens"):
        kwargs.update(budget_effort(thinking["budget_tokens"]))
    elif thinking is None and not req.get("reasoning_budget_tokens") and not think_unasked:
        # Opt-in (the config's "anthropic_thinking": "on_request"; the default thinks as 0.1.31 did, since a
        # client that never asks would otherwise lose the thinking on every turn).  Anthropic's thinking is
        # opt-in there. Claude Code's helper calls (a session title, a topic check) ask for none
        # and allow a few dozen tokens, which the model otherwise spent thinking and answered with no text at all.
        # A config's reasoning_effort still applies: Service.with_shared sets output_config before this runs.  A
        # request that gives its own reasoning_budget_tokens (#123) asks for thinking, so it thinks as before.
        kwargs["enable_thinking"] = False
    kwargs.update(drop_kwargs(req))
    messages = order_tool_results(messages, profile)
    if past is not None:
        past.saw(messages)
    return _late_system_to_user(messages), tools, kwargs


# ------------------------------------------------------------------------------------------------ output parser
@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:24])


@dataclass
class Event:
    kind: str                     # "reasoning" | "content" | "tool_call"
    text: str = ""
    call: ToolCall | None = None
    thinking_prefix: tuple[int, bytes, int] | None = None


THINK_END = "</think>"
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"


PARAM_END = "</parameter>"
FUNC_START = "<function="
FUNC_END = "</function>"
# #3441: the opener a model writes when it drifts by a token inside the envelope the template documents:
# `<=NAME>` (the word `function` dropped), `<function:NAME>`, `<function =NAME>`, or the bare `<NAME>`
_LOOSE_OPEN = re.compile(r"<\s*(?:function\s*[=:]\s*|=\s*)?([A-Za-z0-9_.\-]+)\s*>")
_LOOSE_PART = re.compile(r"<\s*(?:function[ \t]*[=:]?\s*|=\s*)?[A-Za-z0-9_.\-]*\s*$")


def param_end(text: str, final: bool = False) -> int:
    """Where a parameter value in `text` ends: the first `</parameter>` followed (after whitespace) by the next
    `<parameter=` or `</function>` - the same text inside a value (a file that documents the call format, #210) is
    part of the value.  -1: none yet; -2: a candidate whose follower has not arrived (streaming; `final` accepts it)."""
    at = text.find(PARAM_END)
    while at >= 0:
        after = text[at + len(PARAM_END):].lstrip()
        if after.startswith(("<parameter=", FUNC_END)):
            return at
        if not after or "<parameter=".startswith(after) or FUNC_END.startswith(after):
            return at if final else -2
        at = text.find(PARAM_END, at + 1)
    return -1


def call_end(text: str) -> int:
    """Where a tool call's body ends (#210): the `</tool_call>` after the call's own `</function>`, found by walking
    its parameters with param_end, so a value may contain either tag.  -1: not complete yet.  A body that is not in
    the call format ends at the first `</tool_call>`, as before."""
    s = text.lstrip()
    pos = len(text) - len(s)
    if not s.startswith("<function="):
        return text.find(CALL_END) if not "<function=".startswith(s) else -1
    gt = text.find(">", pos)
    if gt < 0:
        return -1
    pos = gt + 1
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)
        if s.startswith("<parameter="):
            gt = text.find(">", pos)
            if gt < 0:
                return -1
            end = param_end(text[gt + 1:])
            if end < 0:
                return -1
            pos = gt + 1 + end + len(PARAM_END)
        elif s.startswith(FUNC_END):
            rest = text[pos + len(FUNC_END):]
            s = rest.lstrip()
            if s.startswith(CALL_END):
                return pos + len(FUNC_END) + len(rest) - len(s)
            return -1 if CALL_END.startswith(s) else text.find(CALL_END, pos)
        elif not s or "<parameter=".startswith(s) or FUNC_END.startswith(s):
            return -1
        else:
            return text.find(CALL_END, pos)


def tool_choice_of(tool_choice) -> tuple[str, str | None]:
    """A client's `tool_choice` in either API's shape -> ("auto" | "none" | "required" | "named", name).  OpenAI:
    "auto" / "none" / "required", {"type": "function", "function": {"name": N}} or the flat {"type": "function",
    "name": N}; Anthropic: {"type": "auto" | "any" | "none"} and {"type": "tool", "name": N}.  A value it does not
    know is ("unknown", None)."""
    if tool_choice is None:
        return "auto", None
    if isinstance(tool_choice, str):
        return (tool_choice, None) if tool_choice in ("auto", "none", "required") else ("unknown", None)
    if isinstance(tool_choice, dict):
        kind = tool_choice.get("type")
        if kind in ("auto", "none"):
            return kind, None
        if kind in ("any", "required"):
            return "required", None
        if kind in ("function", "tool"):
            fn = tool_choice.get("function")
            name = (fn.get("name") if isinstance(fn, dict) else None) or tool_choice.get("name")
            if isinstance(name, str) and name:
                return "named", name
    return "unknown", None


def forced_call(tool_choice, tools: list[dict] | None) -> str | None:
    """`tool_choice` -> the text that opens the call the reply must make, or None (the model decides).
    There is no grammar here: the server writes this opening itself, so the model can only go on with a call.
    "required" / Anthropic "any": any of the tools; a named function: that one.  A value it cannot honour (an
    unknown shape, a name that is not one of the tools, "required" with no tools) is logged and acts as "auto",
    not a 400: a client's odd choice must not stop its request.  "none" is handled by the caller (no tools)."""
    kind, name = tool_choice_of(tool_choice)
    names = {t.get("name") for t in tools or [] if isinstance(t, dict)}
    if kind in ("auto", "none"):
        return None
    if kind == "required" and len(names) == 1:     # one tool to call: name it, the model cannot invent another
        kind, name = "named", next(iter(names))
    if kind == "required" and names:
        return CALL_START + "\n<function="
    if kind == "named" and name in names:
        return CALL_START + f"\n<function={name}>\n"
    print(f"[sfnx] tool_choice {json.dumps(tool_choice)[:200]} is not supported here (or names no tool of the "
          "request): the model decides, as with \"auto\"", flush=True)
    return None


_UNION_DEPTH = 32   # a schema nesting anyOf/oneOf past this is read as allowing a string instead of recursed into


def _declared_types(schema, _depth: int = 0):
    """The parameter schema's declared type(s) for `typed_value`, as its own `"type"` (a string or a list, read
    unchanged, exactly as a plain schema always has been); failing that, `anyOf`/`oneOf` (how a schema spells an
    optional or nullable parameter without a plain `"type"`, e.g. `anyOf: [{"type": "string"}, {"type": "null"}]`)
    collapsed to the union of its branches' own types — recursively, since a branch can itself be a further
    `anyOf`/`oneOf` with no plain `"type"`, down to `_UNION_DEPTH`: past that depth the schema is read as allowing
    a string (so `typed_value` keeps the text, the side that never invents a type it cannot see) rather than as
    undeclared (which would convert freely). An empty `anyOf` does not hide a sibling `oneOf`: either one missing,
    not a list, or empty falls through to the other, exactly as a schema with neither does. A union naming nothing
    but `"string"` (every branch's own type is `"string"`, however deep) reads the same as a plain `"string"`
    type: `typed_value` then never converts at all, not even JSON's own `42` — on purpose, since that is what the
    schema actually says, though it differs from how a plain `"string"` type and no type at all otherwise agree
    (JSON is read regardless of the declared type there; see `typed_value`). `$ref`, `allOf`, `enum` and `const`
    are not read here either, so they also come out as undeclared, same as a schema with no `"type"` at all. A
    schema that is not an object (JSON Schema's boolean schemas, `true`/`false`, are legal and name nothing) or
    whose `anyOf`/`oneOf` is not a list (and not empty) is undeclared too — never raised, whatever shape a
    client's schema actually took. None if nothing here names a type."""
    if _depth > _UNION_DEPTH:
        return "string"
    if not isinstance(schema, dict):
        return None
    t = schema.get("type")
    if t is not None:
        return t
    branches = schema.get("anyOf")
    if not isinstance(branches, list) or not branches:
        branches = schema.get("oneOf")
    if not isinstance(branches, list):
        return None
    types: list[str] = []
    for branch in branches:
        bt = _declared_types(branch, _depth + 1)
        for x in (bt if isinstance(bt, list) else [bt]):
            if isinstance(x, str) and x not in types:
                types.append(x)
    return types or None


def _schema_properties(schema) -> dict:
    """`schema["parameters"]["properties"]`, tolerating a client's malformed schema at any level — not an object,
    `"parameters"` not an object, `"properties"` not an object — as "no properties declared" instead of raising;
    shared by `parse_tool_call` and the streamed path so both treat the same malformed shapes the same way."""
    schema = schema if isinstance(schema, dict) else {}
    params = schema.get("parameters")
    params = params if isinstance(params, dict) else {}
    props = params.get("properties")
    return props if isinstance(props, dict) else {}


def parse_tool_call(body: str, schema: dict | None = None) -> ToolCall:
    """`<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>...</function>` -> ToolCall. Values are JSON-decoded
    when the tool's schema says the parameter is not a string (or, without a schema, when they parse as JSON
    objects/arrays/numbers/booleans)."""
    body = body.strip()
    if not body.startswith("<function=") or ">" not in body:
        raise ValueError("malformed tool call: " + body[:80])
    name = body[len("<function="):body.index(">")].strip()      # `<function= capture>`: the model's stray space
    rest = body[body.index(">") + 1:]
    props = _schema_properties(schema)
    args = {}
    while "<parameter=" in rest:
        rest = rest[rest.index("<parameter=") + len("<parameter="):]
        if ">" not in rest:      # an opened <parameter= that is cut off before its own ">": end the call here,
            break                 # as the streamed parser would wait rather than invent the rest
        pname = rest[:rest.index(">")]
        rest = rest[rest.index(">") + 1:]
        end = param_end(rest, final=True)
        value = rest[:end] if end >= 0 else rest
        rest = rest[end + len(PARAM_END):] if end >= 0 else ""
        if value.startswith("\n"):
            value = value[1:]
        if value.endswith("\n"):
            value = value[:-1]
        args[pname] = typed_value(value, _declared_types(props.get(pname)))
    return ToolCall(name=name, arguments=args)


_PY_WORDS = {"True": True, "False": False, "None": None}
_NO_READING = object()    # sentinel: none of the Python-reading paths matched `value`


def _json_safe(v) -> bool:
    """`v` reaches the wire the way its callers actually send it: `json.dumps(v, ensure_ascii=False)`, then that
    text UTF-8 encoded (OutputParser's streamed path, and front/server.py's streamed and whole paths all dump
    arguments with `ensure_ascii=False`, never the default). A `set`, `bytes`, a NaN/Infinity float (`json.dumps`
    would write the non-standard, unparseable `Infinity`/`NaN` tokens), a lone UTF-16 surrogate half (`json.dumps`
    accepts it fine with `ensure_ascii=False` — it only escapes everything when that is NOT given — but the UTF-8
    encode that follows cannot: `UnicodeEncodeError`, a `ValueError`), or recursion past Python's own limit must be
    rejected here rather than reach that encode and crash it or corrupt the stream."""
    try:
        json.dumps(v, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError):
        return False
    return True


def _no_bad_dict_keys(v) -> bool:
    """True unless a Python literal `v` holds a `dict` with a non-string key anywhere inside it, in a `list` or a
    `tuple` at any depth (the top-level tuple a `literal_eval` reading returns becomes a list before this is ever
    called, but a tuple nested *inside* a list or dict, as `[({1: "a"},)]`, is not, and `json.dumps` writes a
    tuple exactly as it writes a list - so one has to be walked here too, or its own bad key would slip through).
    JSON's own text never has this problem (an object's keys are always strings by the grammar), but `json.dumps`
    silently turns an `int`/`float`/`bool`/`None` dict key into the matching text instead of refusing it —
    `{1: "a", "1": "b"}` dumps as `{"1": "a", "1": "b"}`, and reparsing that silently keeps only the second "1",
    dropping the first value with no error anywhere. Checked only for a `literal_eval` reading, since that is the
    only path that can produce such a key at all. Recursion past Python's own limit (a structure deep enough that
    `literal_eval` itself returned, but walking it here still exhausts the stack already in use by then) is
    treated as not safe, the same as finding a bad key."""
    try:
        return _no_bad_dict_keys_walk(v)
    except RecursionError:
        return False


def _no_bad_dict_keys_walk(v) -> bool:
    if isinstance(v, dict):
        return all(isinstance(k, str) and _no_bad_dict_keys_walk(x) for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return all(_no_bad_dict_keys_walk(x) for x in v)
    return True


def _json_type_names(v) -> set[str]:
    """The JSON Schema type name(s) `v` itself would be read back as — `bool` before `int` (a Python `bool` is an
    `int`), `int` matching schemas that say either `"integer"` or `"number"`."""
    if v is None:
        return {"null"}
    if isinstance(v, bool):
        return {"boolean"}
    if isinstance(v, int):
        return {"integer", "number"}
    if isinstance(v, float):
        return {"number"}
    if isinstance(v, str):
        return {"string"}
    if isinstance(v, list):
        return {"array"}
    if isinstance(v, dict):
        return {"object"}
    return set()


def _type_set(declared) -> set[str] | None:
    """`declared` (a type name, a list of them, or None) as a set of names, or None for "nothing declared"."""
    if isinstance(declared, str):
        return {declared}
    if isinstance(declared, (list, tuple, set)):
        names = {d for d in declared if isinstance(d, str)}
        return names or None
    return None


def typed_value(value: str, declared) -> object:
    """A parameter's text as the type its schema declares. JSON first, exactly as upstream read it before any of
    this: unrestricted by `declared`, since a value's own JSON syntax decides its type there regardless of what the
    schema says. Then the Python spellings the model also writes (`True`, `False`, `None`, `['a', 'b']`, `{'k': 1}`),
    which JSON refuses and which used to reach the tool as the strings "True" / "['a']": a pure string type (or a
    type list naming only `"string"`) is never converted to one of these, as before; when the declared types also
    name something besides `"string"` (including through `anyOf`/`oneOf`, see `_declared_types`), a Python-style
    reading is kept only if its own JSON type — null for None, boolean, array, object, integer/number — is among
    the types the schema actually names, so e.g. a `anyOf: [string, null]` parameter still reads `['a']` as the
    text `"['a']"`, not a list. A reading that is not valid JSON once dumped (a set, bytes, NaN/Infinity, a lone
    surrogate, a non-hashable literal `ast.literal_eval` refuses, recursion past Python's own limit), or a
    `literal_eval` dict with a non-string key anywhere inside it (`_no_bad_dict_keys`: `json.dumps` would silently
    stringify it, which can collide with a sibling key already spelled that way), is dropped the same way as a
    type mismatch: the original text comes back unchanged, as upstream (pre-conversion) behaved throughout."""
    dset = _type_set(declared)
    if dset == {"string"}:
        return value
    try:
        v = json.loads(value)
    except (ValueError, RecursionError):
        pass
    else:
        if _json_safe(v):
            return v
    s = value.strip()
    reading = _NO_READING
    if s in _PY_WORDS:
        reading = _PY_WORDS[s]
    elif declared in ("boolean", "bool") and s.lower() in ("true", "false"):
        reading = s.lower() == "true"
    elif s[:1] in "[{(":
        try:
            import ast
            reading = ast.literal_eval(s)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            reading = _NO_READING
        else:
            reading = list(reading) if isinstance(reading, tuple) else reading
    if reading is not _NO_READING:
        if dset and "string" in dset and not (_json_type_names(reading) & dset):
            return value
        if _no_bad_dict_keys(reading) and _json_safe(reading):
            return reading
    return value


RCALL_MAX = 32768        # the most of a `<tool_call>` inside the reasoning that is held while waiting for its end (#804)


class OutputParser:
    """Incremental parser of the model's text. Feed deltas; get events. A tag split across deltas is held back
    until it is complete, so clients never see `<tool_` or `</thi`."""
    think_end = THINK_END          # what ends the thinking in this format (the server's held-end checks)

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 declared_only: bool = False, quoted_think_end: bool = True):
        self.state = "reasoning" if thinking else "content"
        self.quoted_think_end = quoted_think_end      # TemplateProfile.quoted_think_end
        self.buf = ""
        self.lead = False
        self.schemas = {t.get("name"): t for t in tools or []}
        # #804/#3075: in the answer too, a call counts only for a tool the request declared.  With tools declared a
        # call for another name stays text (the Responses spelling `namespace__tool` of a `namespace.tool` counts as
        # that tool); `declared_only` extends the rule to a request that declared none (Chat Completions, Anthropic:
        # the client has no tool to run).  The Responses route leaves it off: a Codex compaction request keeps its
        # conversation's tools in the prompt only, and its calls come back as before.
        self.declared_only = declared_only
        self._alias = {k.replace(".", "__", 1) for k in self.schemas if isinstance(k, str) and "." in k}
        self.unread = 0              # #3441: `<tool_call>` blocks that opened like a call and were returned as text
        # stream_tools: a tool call is also reported while it is being written - "tool_start" (its name and id) as
        # soon as the name is known, then "tool_args" pieces of its JSON arguments (string parameters character by
        # character; other types whole, once complete) - before the final "tool_call".  Without it, a client sees
        # nothing until the call is complete, which for a large file write can be many minutes.
        self.stream_tools = stream_tools
        # #804/#1058: calls found inside the reasoning wait here as [raw text, ToolCall | None] until the turn shows
        # they were acts: only whitespace (or more calls) after them, then the end of the turn or `</think>`.  The
        # reasoning text before them is tracked (code fence, inline code, current line) to tell an act from a quote.
        self.pending: list[list] = []
        self.rescued = 0             # calls delivered from the reasoning
        self.refused = 0             # declared calls kept as reasoning text (quoted, or the turn was cut)
        self.fence, self.line, self.ticks = "", "", 0
        self._reset_scan()

    def _callable(self, name: str) -> bool:
        """#3075: may a call for `name` be a call?  A tool the request declared (or its Responses spelling); with
        none declared, only where `declared_only` is off."""
        if not self.schemas:
            return not self.declared_only
        return name in self.schemas or name in self._alias

    def _loose_open(self, after: str):
        """#3441: `after` (text after a `<tool_call>`, whitespace dropped) opens a call in a drifted form that names a
        declared tool -> (name, length of the opener); "wait" while it may still become one; None otherwise."""
        m = _LOOSE_OPEN.match(after)
        if m:
            name = m.group(1)
            return (name, m.end()) if self._callable(name) else None
        if ">" in after or "\n" in after or not after.startswith("<"):
            return None
        if _LOOSE_PART.match(after):
            bare = after[1:].strip().lstrip("=").strip()
            if after[1:].lstrip().startswith(("=", "function")):
                return "wait"
            if any(k.startswith(bare) for k in list(self.schemas) + list(self._alias) if isinstance(k, str)):
                return "wait"
        return None

    @property
    def line(self) -> str:
        """Materialize the current line only for a decision, newline, or state snapshot."""
        if self._line_blocks is not None:
            self._line_blocks.extend(self._line_parts)
            self._line_parts = ["".join(self._line_blocks)]
            self._line_blocks = None
        elif len(self._line_parts) > 1:
            self._line_parts = ["".join(self._line_parts)]
        return self._line_parts[0] if self._line_parts else ""

    @line.setter
    def line(self, text: str):
        self._line_parts = [text] if text else []
        self._line_blocks = None

    def _track(self, text: str) -> str:
        """Follow the reasoning text that has gone out: the open code fence, the current line, and the backticks of
        the current paragraph.  Returns the text."""
        # Most token fragments stay on the current line. Fence and paragraph
        # bookkeeping happens only when a newline completes that line.
        if "\n" not in text:
            if text:
                self._line_parts.append(text)
                if len(self._line_parts) == 64:
                    # Release small fragment objects in bounded groups. Completed
                    # blocks are never recopied until the full line is requested.
                    if self._line_blocks is None:
                        self._line_blocks = []
                    self._line_blocks.append("".join(self._line_parts))
                    self._line_parts.clear()
            return text
        parts = text.split("\n")
        for k, part in enumerate(parts):
            if k < len(parts) - 1:
                line = self.line + part if self._line_parts or self._line_blocks else part
                self._line_parts.clear()
                self._line_blocks = None
                s = line.lstrip()
                if self.fence:
                    if s.startswith(self.fence * 3):
                        self.fence = ""
                elif s[:3] in ("```", "~~~") and (s[0] * 3) not in s[3:]:
                    self.fence = s[0]
                elif not s:
                    self.ticks = 0
                else:
                    self.ticks += line.count("`")
            else:
                if part:
                    self._line_parts.append(part)
        return text

    def _opener_ok(self) -> bool:
        """The reasoning text so far puts a `<tool_call>` at the start of a line, outside a code fence and outside
        inline code."""
        return not self.fence and not self.line.strip() and self.ticks % 2 == 0

    def _in_code(self) -> bool:
        """The text so far leaves the next character inside a code fence or inline code."""
        return bool(self.fence) or (self.ticks + self.line.count("`")) % 2 == 1

    def _quoted_think_end(self, i: int) -> bool | None:
        """#537: the `</think>` at self.buf[i] is the model quoting the tag while it thinks, not the end of the
        thinking: written right after a quote or backtick and followed by anything but a line break, as in `</think>`
        or "</think>...".  The end of the thinking is followed by a line break.  None while the character after the
        tag has not arrived.  A template whose model writes its answer right after </think> has no such tell: there
        every </think> is the end."""
        if not self.quoted_think_end:
            return False
        before = self.buf[i - 1] if i else self.line[-1:]
        if before not in ('"', "'", "`"):
            return False
        after = self.buf[i + len(THINK_END):]
        if not after:
            return None
        return after[0] not in "\r\n"

    def _release(self, deliver: bool) -> list[Event]:
        """Settle the calls waiting in self.pending: events for real calls, or all of it back as reasoning text."""
        out = []
        for raw, call in self.pending:
            if call is not None and deliver:
                out.append(Event("tool_call", call=call))
                self.rescued += 1
            elif call is None or not deliver:
                if call is not None:
                    self.refused += 1
                if raw:
                    out.append(Event("reasoning", self._track(raw)))
        self.pending = []
        return out

    def _reset_scan(self):
        self._call_end_checked = 0   # closing-tag search progress for the current wrapped call
        self.sp = 0                  # how much of self.buf (the call body) the scanner has consumed
        self.ss = "name"             # name -> between -> str|raw -> ... -> done
        self.scall = None            # the ToolCall being streamed (its id is reused by the final event)
        self.sfirst = True
        self.sval_started = False
        self.sdeclared = {}
        self.spname = ""

    def _wrapped_call_end(self) -> int:
        # Without a closing tag the structural walk cannot finish. Search only
        # newly appended text plus enough overlap for a tag split across feeds.
        # A literal closing tag inside a value needs structural disambiguation:
        # once any candidate appears, keep the original full walk for this call.
        if self._call_end_checked >= 0:
            start = max(0, self._call_end_checked - len(CALL_END) + 1)
            if self.buf.find(CALL_END, start) < 0:
                self._call_end_checked = len(self.buf)
                return -1
            self._call_end_checked = -1
        return call_end(self.buf)

    def _scan(self) -> list[Event]:
        """Advance the streaming view of the call body in self.buf (see stream_tools)."""
        out = []

        def args(s):
            if s:
                out.append(Event("tool_args", s, call=self.scall))
        while True:
            rest = self.buf[self.sp:]
            if self.ss == "name":
                a = rest.find("<function=")
                b = rest.find(">", a + 10) if a >= 0 else -1
                if b < 0:
                    return out
                name = rest[a + 10:b].strip()      # `<function= capture>`: the model's stray space, as parse_tool_call
                self.scall = ToolCall(name=name, arguments={})
                props = _schema_properties(self.schemas.get(name))
                self.sdeclared = {k: _declared_types(v) for k, v in props.items()}
                out.append(Event("tool_start", call=self.scall))
                args("{")
                self.sp += b + 1
                self.ss = "between"
            elif self.ss == "between":
                stripped = rest.lstrip()
                self.sp += len(rest) - len(stripped)
                if stripped.startswith("<parameter="):
                    b = stripped.find(">")
                    if b < 0:
                        return out
                    pname = stripped[11:b]
                    self.spname = pname
                    args(("" if self.sfirst else ",") + json.dumps(pname) + ":")
                    self.sfirst = False
                    self.sp += b + 1
                    if self.sdeclared.get(pname) == "string":
                        args('"')
                        self.ss, self.sval_started = "str", False
                    else:
                        self.ss = "raw"
                elif stripped.startswith("</function>"):
                    args("}")
                    self.sp += len("</function>")
                    self.ss = "done"
                else:
                    return out          # a tag still arriving (or trailing text): wait
            elif self.ss == "str":
                if not self.sval_started:
                    if not rest:
                        return out
                    if rest[0] == "\n":          # the value's leading newline is not part of it
                        self.sp += 1
                        rest = rest[1:]
                    self.sval_started = True
                end = param_end(rest)
                if end >= 0:
                    value = rest[:end]
                    if value.endswith("\n"):
                        value = value[:-1]
                    args(json.dumps(value)[1:-1] + '"')
                    self.sp += end + len(PARAM_END)
                    self.ss = "between"
                    continue
                # an undecided </parameter> (-2) is held from its start, like a tag still arriving
                safe = rest.find(PARAM_END) if end == -2 else len(rest) - self._hold(rest, (PARAM_END,))
                if safe > 0 and rest[safe - 1] == "\n":   # may be the trailing newline before </parameter>
                    safe -= 1
                if safe > 0:
                    args(json.dumps(rest[:safe])[1:-1])
                    self.sp += safe
                return out
            elif self.ss == "raw":
                end = param_end(rest)
                if end < 0:
                    return out
                value = rest[:end]
                if value.startswith("\n"):
                    value = value[1:]
                if value.endswith("\n"):
                    value = value[:-1]
                # the declared type, as parse_tool_call: Python spellings (True, ['a']) become JSON values
                v = typed_value(value, self.sdeclared.get(self.spname))
                args(json.dumps(v, ensure_ascii=False))
                self.sp += end + len(PARAM_END)
                self.ss = "between"
            else:
                return out

    def _close_scan(self) -> list[Event]:
        """A streamed call that ended without a clean </function>: close its JSON so clients can still parse it."""
        out = []
        if self.scall is None or self.ss == "done":
            return out
        tail = ""
        if self.ss == "str":
            tail += '"'
        elif self.ss == "raw":
            tail += json.dumps(self.buf[self.sp:].strip("\n"))
        tail += "}"
        out.append(Event("tool_args", tail, call=self.scall))
        self.ss = "done"
        return out

    def _hold(self, text: str, tags: tuple[str, ...]) -> int:
        """Length of the longest suffix of `text` that is a proper prefix of one of `tags`."""
        best = 0
        size = len(text)
        for tag in tags:
            if len(tag) <= 1:
                continue
            # Only a suffix beginning with the tag's first character can match.
            # Ordinary token deltas contain no '<': one C-level search replaces
            # checking every possible prefix. Earliest candidate is the longest.
            start = text.find(tag[0], max(0, size - len(tag) + 1))
            while start >= 0 and size - start > best:
                if tag.startswith(text[start:]):
                    best = size - start
                    break
                start = text.find(tag[0], start + 1)
        return best

    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state == "rcall":
                # #804: a `<tool_call>` inside the reasoning, with tools declared.  It is held whole (never streamed
                # as a call) until it ends: a declared name is then a tool call, anything else stays reasoning text.
                body = self.buf[len(CALL_START):]
                end, think = call_end(body), body.find(THINK_END)
                if end >= 0 and (think < 0 or think >= end):
                    call = None
                    try:
                        name = body[:end].strip()[len("<function="):].split(">", 1)[0].strip()
                        if name in self.schemas:
                            call = parse_tool_call(body[:end], self.schemas.get(name))
                    except ValueError:
                        pass
                    raw = self.buf[:len(CALL_START) + end + len(CALL_END)]
                    if call is not None or self.pending:
                        self.pending.append([raw, call])    # settled by what follows it (see __init__)
                    else:
                        out.append(Event("reasoning", self._track(raw)))
                    self.buf = body[end + len(CALL_END):]
                    self.state = "reasoning"
                elif think >= 0:                     # the thinking ended inside it: it never was a call
                    out += self._release(False)
                    out.append(Event("reasoning", self._track(self.buf[:len(CALL_START) + think])))
                    self.buf = body[think:]
                    self.state = "reasoning"
                elif len(body) > RCALL_MAX:          # a tag in the prose that never closes: stop holding the thinking back
                    out += self._release(False)
                    out.append(Event("reasoning", self._track(self.buf)))
                    self.buf = ""
                    self.state = "reasoning"
                else:
                    return out
            elif self.state == "reasoning":
                if self.pending:
                    # calls wait for what follows: more calls or whitespace keep them, `</think>` makes them acts,
                    # any other text means they were quoted
                    stripped = self.buf.lstrip()
                    if len(stripped) < len(self.buf):
                        self.pending[-1][0] += self.buf[:len(self.buf) - len(stripped)]
                        self.buf = stripped
                    if not self.buf:
                        return out
                    if self.buf.startswith(CALL_START):
                        self.state = "rcall"
                    elif self.buf.startswith(THINK_END):
                        out += self._release(True)
                    elif CALL_START.startswith(self.buf) or THINK_END.startswith(self.buf):
                        return out
                    else:
                        out += self._release(False)
                    continue
                i = self.buf.find(THINK_END)
                tool = self.buf.find(CALL_START) if self.schemas else -1
                if tool >= 0 and (i < 0 or tool < i):
                    if tool:
                        out.append(Event("reasoning", self._track(self.buf[:tool])))
                    if self._opener_ok():
                        self.buf = self.buf[tool:]
                        self.state = "rcall"
                    else:                            # mid-sentence, in a fence or in inline code: a quote
                        out.append(Event("reasoning", self._track(CALL_START)))
                        self.buf = self.buf[tool + len(CALL_START):]
                    continue
                if i < 0:
                    keep = self._hold(self.buf, (THINK_END, CALL_START) if self.schemas else (THINK_END,))
                    if len(self.buf) > keep:
                        out.append(Event("reasoning", self._track(self.buf[:len(self.buf) - keep])))
                        self.buf = self.buf[len(self.buf) - keep:]
                    return out
                quoted = self._quoted_think_end(i)
                if quoted is None:                   # held like a partial tag until the character after it is here
                    if i:
                        out.append(Event("reasoning", self._track(self.buf[:i])))
                        self.buf = self.buf[i:]
                    return out
                if quoted:                           # #537: a quoted `</think>` is reasoning text
                    out.append(Event("reasoning", self._track(self.buf[:i + len(THINK_END)])))
                    self.buf = self.buf[i + len(THINK_END):]
                    continue
                if i:
                    out.append(Event("reasoning", self._track(self.buf[:i])))
                self.buf = self.buf[i + len(THINK_END):]
                self.state, self.lead = "content", True
                self.fence, self.line, self.ticks = "", "", 0     # the answer's own text starts here
            elif self.state == "content":
                if self.lead:                                   # newlines right after </think> or a call
                    stripped = self.buf.lstrip("\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                i = self.buf.find(CALL_START)
                if i < 0:
                    # Hold a partial tag AND the newlines before it: if a tool call follows, they are dropped,
                    # so emitting them early would make streamed and whole outputs differ.
                    j = len(self.buf) - self._hold(self.buf, (CALL_START,))
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                # #1058: an opener inside a code fence or inline code is text (a quoted example), never a call.  The
                # text before it decides, so streamed and whole outputs agree.  Mid-sentence openers still count.
                snap = (self.fence, self.line, self.ticks)
                self._track(self.buf[:i])
                in_code = self._in_code()
                self.fence, self.line, self.ticks = snap
                if in_code:
                    out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                    self.buf = self.buf[i + len(CALL_START):]
                    continue
                # A call is `<tool_call>` and then (after whitespace) `<function=`; the tag with anything else after
                # it is prose that names the format ("I'll use a <tool_call> block") - content, not a malformed call
                # that ends the request.  Until its follower has arrived it is held, like a partial tag.
                after = self.buf[i + len(CALL_START):].lstrip()
                if self.schemas and not after.startswith(FUNC_START):
                    loose = self._loose_open(after)
                    if loose == "wait":                  # may still become one: held like a partial tag
                        j = i
                        while j > 0 and self.buf[j - 1] == "\n":
                            j -= 1
                        if j > 0:
                            out.append(Event("content", self._track(self.buf[:j])))
                            self.buf = self.buf[j:]
                        return out
                    if loose:                            # #3441: `<=NAME>` etc. is `<function=NAME>`
                        at = len(self.buf) - len(after)
                        self.buf = self.buf[:at] + FUNC_START + loose[0] + ">" + after[loose[1]:]
                        continue
                if after.startswith("<") and not FUNC_START.startswith(after) and not after.startswith(FUNC_START):
                    self.unread += 1
                if after and not after.startswith(FUNC_START) and not FUNC_START.startswith(after):
                    out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                    self.buf = self.buf[i + len(CALL_START):]
                    continue
                if not after.startswith(FUNC_START):
                    j = i
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                if self.schemas or self.declared_only:
                    # #3075: a call counts only for a declared tool; the name must be complete to tell
                    gt = after.find(">")
                    nl = after.find("\n")
                    if gt < 0 and nl < 0:
                        j = i
                        while j > 0 and self.buf[j - 1] == "\n":
                            j -= 1
                        if j > 0:
                            out.append(Event("content", self._track(self.buf[:j])))
                            self.buf = self.buf[j:]
                        return out
                    if gt >= 0 and (nl < 0 or gt < nl) and not self._callable(after[len(FUNC_START):gt].strip()):
                        out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                        self.buf = self.buf[i + len(CALL_START):]
                        continue
                if i and self.buf[:i].strip():
                    out.append(Event("content", self._track(self.buf[:i].rstrip("\n"))))
                self.buf = self.buf[i + len(CALL_START):]
                self.state = "call"
            else:
                i = self._wrapped_call_end()
                drop = len(CALL_END) if i >= 0 else None
                if self.stream_tools:
                    if i >= 0:
                        whole, self.buf = self.buf, self.buf[:i]     # scan only the body
                        out += self._scan()
                        out += self._close_scan()
                        self.buf = whole
                    else:
                        out += self._scan()
                if i < 0 or drop is None:
                    return out
                body = self.buf[:i]
                self.buf = self.buf[i + drop:]
                out += self._finish_call(body)

    def finish(self, reason: str | None = None) -> list[Event]:
        """End of generation: flush whatever is held (an unterminated tool call is returned as content; one that was
        already announced stays unfinished: its JSON is not closed and no "tool_call" follows it, #211).  `reason` is
        how the turn ended: calls waiting from the reasoning become real calls only on a natural stop (None = stop);
        a turn cut by max tokens (or cancelled, or failed) keeps them as reasoning text (#1058)."""
        out = []
        if self.pending:
            out += self._release(reason in (None, "stop") and self.state == "reasoning" and not self.buf)
        if self.state == "call" and self.stream_tools and self.scall is not None:
            out += self._scan()                 # the output ended inside a call that was already announced
            if self.ss == "done":               # only its </tool_call> is missing: the call itself is whole
                out.append(Event("tool_call", call=self.scall))
            self.buf = ""
            self._reset_scan()
            return out
        if self.state == "reasoning" and self.buf == THINK_END:   # the output ends on a held `</think>`: its end
            self.buf, self.state = "", "content"
        if self.buf:
            # an unfinished call inside the reasoning (#804) is reasoning text, never a call
            kind = {"reasoning": "reasoning", "rcall": "reasoning", "content": "content"}.get(self.state, "content")
            text = CALL_START + self.buf if self.state == "call" else self.buf
            out.append(Event(kind, text))
            self.buf = ""
        return out

    def _finish_call(self, body: str) -> list[Event]:
        """A whole call body in the template's form -> its tool_call event (ValueError when it does not parse)."""
        name = body.strip()[len(FUNC_START):].split(">", 1)[0].strip()
        call = parse_tool_call(body, self.schemas.get(name))
        if self.scall is not None:
            call.id = self.scall.id
        self._reset_scan()
        self.state, self.lead = "content", True
        return [Event("tool_call", call=call)]


# Mistral's format (Nano, mistral_common v15): the model opens its thinking itself, `[THINK]...[/THINK]`, then answers,
# then writes its calls as `[TOOL_CALLS]NAME[ARGS]{JSON}`, one after another, and ends.  Each tag is one control token.
M_THINK, M_THINK_END = "[THINK]", "[/THINK]"
M_CALLS, M_ARGS, M_CALL_ID = "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"
M_NAME_MAX = 256                # a name longer than this before `[ARGS]` is text that looked like a call


def json_end(text: str) -> int:
    """The end of the JSON object `text` starts with (after whitespace): the index after its closing brace, -1 while it
    is open, -2 when the text does not start an object."""
    i = len(text) - len(text.lstrip())
    if i == len(text):
        return -1
    if text[i] != "{":
        return -2
    depth, in_str, esc = 0, False, False
    for j in range(i, len(text)):
        c = text[j]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
            if depth == 0:
                return j + 1
    return -1


def forced_call_mistral(tool_choice, tools: list[dict] | None) -> str | None:
    """forced_call for Mistral's format: `[TOOL_CALLS]` for any tool, `[TOOL_CALLS]NAME[ARGS]` for a named one."""
    kind, name = tool_choice_of(tool_choice)
    names = {t.get("name") for t in tools or [] if isinstance(t, dict)}
    if kind in ("auto", "none"):
        return None
    if kind == "required" and len(names) == 1:
        kind, name = "named", next(iter(names))
    if kind == "required" and names:
        return M_CALLS
    if kind == "named" and name in names:
        return M_CALLS + name + M_ARGS
    print(f"[sfnx] tool_choice {json.dumps(tool_choice)[:200]} is not supported here (or names no tool of the "
          "request): the model decides, as with \"auto\"", flush=True)
    return None


class MistralOutputParser(OutputParser):
    """OutputParser's events and counters for Mistral's format.  Before the first token it is undecided (state
    "content", nothing emitted): a leading `[THINK]` makes it "reasoning", anything else is the answer.  A call's
    arguments are streamed as the model writes them (they are JSON already) and the call is whole when its object
    closes.  A call for a tool the request did not declare (OutputParser._callable), a name that never reaches
    `[ARGS]`, or arguments that are not a JSON object come back as text (`unread`)."""
    think_end = M_THINK_END

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 declared_only: bool = False, quoted_think_end: bool = False):
        super().__init__(False, tools, stream_tools, declared_only, False)
        self.opening = thinking         # the model may still open its thinking
        self.cname = None               # the call being read: its name once `[ARGS]` is seen
        self.csent = 0                  # how much of its arguments went out as tool_args

    def _text(self, kind: str, text: str) -> list[Event]:
        return [Event(kind, self._track(text))] if text else []

    def _not_call(self, raw: str) -> list[Event]:
        self.unread += 1
        self.state, self.cname, self.scall, self.csent = "content", None, None, 0
        return self._text("content", raw)

    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.opening:
                if self.buf.startswith(M_THINK):
                    self.buf, self.state = self.buf[len(M_THINK):], "reasoning"
                elif M_THINK.startswith(self.buf):
                    return out
                self.opening = False
            if self.state == "reasoning":
                i, c = self.buf.find(M_THINK_END), self.buf.find(M_CALLS)
                if i < 0 and c < 0:
                    keep = self._hold(self.buf, (M_THINK_END, M_CALLS))
                    out += self._text("reasoning", self.buf[:len(self.buf) - keep])
                    self.buf = self.buf[len(self.buf) - keep:]
                    return out
                if c >= 0 and (i < 0 or c < i):     # a call written before `[/THINK]` ends the thinking: an act
                    out += self._text("reasoning", self.buf[:c])
                    self.buf = self.buf[c:]
                    self.state = "content"
                    continue
                out += self._text("reasoning", self.buf[:i])
                self.buf = self.buf[i + len(M_THINK_END):]
                self.state, self.lead = "content", True
                self.fence, self.line, self.ticks = "", "", 0
            elif self.state == "content":
                if self.lead:
                    stripped = self.buf.lstrip("\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                i = self.buf.find(M_CALLS)
                if i < 0:
                    j = len(self.buf) - self._hold(self.buf, (M_CALLS,))
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    out += self._text("content", self.buf[:j])
                    self.buf = self.buf[j:]
                    return out
                if self.buf[:i].strip():
                    out += self._text("content", self.buf[:i].rstrip("\n"))
                self.buf = self.buf[i + len(M_CALLS):]
                self.state, self.cname, self.csent = "call", None, 0
            else:                               # "call": self.buf is what follows `[TOOL_CALLS]`
                if self.cname is None:
                    a = self.buf.find(M_ARGS)
                    if a < 0:
                        if "\n" in self.buf or len(self.buf) > M_NAME_MAX + len(M_CALL_ID) + 64:
                            raw, self.buf = M_CALLS + self.buf, ""
                            out += self._not_call(raw)
                        return out
                    name = self.buf[:a].partition(M_CALL_ID)[0].strip()
                    if not name or len(name) > M_NAME_MAX or not self._callable(name):
                        raw, self.buf = M_CALLS + self.buf[:a + len(M_ARGS)], self.buf[a + len(M_ARGS):]
                        out += self._not_call(raw)
                        continue
                    self.cname, self.buf = name, self.buf[a + len(M_ARGS):]
                end = json_end(self.buf)
                if end == -2:                   # arguments that are not an object: never a call
                    raw, self.buf = M_CALLS + self.cname + M_ARGS + self.buf, ""
                    out += self._not_call(raw)
                    continue
                if not self.buf.strip():        # announced once its object opens
                    return out
                if self.stream_tools and self.scall is None:
                    self.scall = ToolCall(name=self.cname, arguments={})
                    out.append(Event("tool_start", call=self.scall))
                upto = len(self.buf) if end < 0 else end
                if self.stream_tools and self.scall is not None and upto > self.csent:
                    piece = self.buf[self.csent:upto]
                    if self.csent == 0:
                        piece = piece.lstrip()
                    if piece:
                        out.append(Event("tool_args", piece, call=self.scall))
                    self.csent = upto
                if end < 0:
                    return out
                body, self.buf = self.buf[:end], self.buf[end:]
                try:
                    args = json.loads(body)
                except ValueError:
                    args = None
                if not isinstance(args, dict):  # streamed already when announced: it stays unfinished (#211)
                    out += self._not_call("" if self.scall is not None else M_CALLS + self.cname + M_ARGS + body)
                    continue
                call = ToolCall(name=self.cname, arguments=args)
                if self.scall is not None:
                    call.id = self.scall.id
                out.append(Event("tool_call", call=call))
                self.state, self.lead, self.cname, self.scall, self.csent = "content", True, None, None, 0

    def finish(self, reason: str | None = None) -> list[Event]:
        """End of generation: what is held goes out as text; a call the output ended inside stays unfinished when it
        was announced (no "tool_call" follows it, #211), else it is text."""
        out = []
        if self.state == "call":
            if self.scall is None:
                name = "" if self.cname is None else self.cname + M_ARGS
                out += self._not_call(M_CALLS + name + self.buf)
            self.buf, self.state, self.cname, self.scall, self.csent = "", "content", None, None, 0
            return out
        if self.opening and self.buf:
            self.opening = False
        if self.buf:
            out.append(Event("reasoning" if self.state == "reasoning" else "content", self.buf))
            self.buf = ""
        return out


# ------------------------------------------------------------------------------------------------ DeepSeek's DSML calls
# DeepSeek-V4.1 writes its calls in DSML (its encoding_README.md "Tool calling", encoding.py's parse_tool_calls, and the
# chat template, which writes a message's calls back the same way):
#
#   ...the answer, then two newlines
#   <｜DSML｜ calls>
#   <｜DSML｜ invoke name="get_weather">
#   <｜DSML｜ parameter name="city" string="true">Oslo</｜DSML｜ parameter>
#   <｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>
#   </｜DSML｜ invoke>
#   </｜DSML｜ calls>
#
# and the end of the turn.  `｜DSML｜` is one token (128825) and the rest of each tag ordinary text, so the sampler's
# pieces may cut a tag anywhere.  `string="true"`: the value is the raw text; `string="false"`: it is JSON.  Nothing
# around a value belongs to the markup.  V4 spelled the tags without the space (`<｜DSML｜tool_calls>`): only V4.1's
# spelling is read.
D_MARK = "｜DSML｜"
D_CALLS, D_CALLS_END = "<" + D_MARK + " calls>", "</" + D_MARK + " calls>"
D_INVOKE, D_INVOKE_END = "<" + D_MARK + ' invoke name="', "</" + D_MARK + " invoke>"
D_PARAM, D_PARAM_END = "<" + D_MARK + ' parameter name="', "</" + D_MARK + " parameter>"
D_PARAM_TAG = "<" + D_MARK + " parameter"
D_FOLLOW = (D_PARAM_TAG, D_INVOKE_END, D_CALLS_END)   # what may follow a value's end: the next parameter, the invoke's
                                                       # end, or (that left out) the block's
D_GAP = "\n\n"                  # what the template writes between the answer (or `</think>`) and a block
D_HEAD_MAX = 256                # a header with more than this before its `>` is text, not a call
_D_SPACE = " \t\r\n"            # what the markup may sit between: the template writes one newline
# a header after its `name="`, through its `>`: a name holds no quote, angle bracket or line break
_D_INVOKE_HEAD = re.compile(r'([^"<>\n]+)"[ \t]*>')
_D_PARAM_HEAD = re.compile(r'([^"<>\n]+)"(?:[ \t]+string="(true|false)")?[ \t]*>')
_D_TAG_TAIL = re.compile(r"</?" + D_MARK + r" (?:calls|invoke|parameter)(?:[ \t][^<>\r\n]*)?>\s*\Z")


def json_body(s: str) -> str:
    """`s` as the body of a JSON string, its quotes left off: pieces of a raw value can go out as they come."""
    return json.dumps(s, ensure_ascii=False)[1:-1]


def forced_call_dsml(tool_choice, tools: list[dict] | None) -> str | None:
    """forced_call for DSML: the block's opener and the header of the call the reply must make, after the two newlines
    the template writes before a block (the profile's call_gap is 0: run() writes this right after `</think>`, wherever
    it writes it).  "required" with more than one tool stops inside the name's quotes: the model picks the tool and
    must call one.  A name no header can carry (a quote, an angle bracket or a line break in it) acts as "auto"."""
    kind, name = tool_choice_of(tool_choice)
    names = {t.get("name") for t in tools or [] if isinstance(t, dict)}
    if kind in ("auto", "none"):
        return None
    if kind == "required" and len(names) == 1:
        kind, name = "named", next(iter(names))
    if kind == "required" and names:
        return D_GAP + D_CALLS + "\n" + D_INVOKE
    if kind == "named" and name in names and isinstance(name, str) and _D_INVOKE_HEAD.fullmatch(name + '">') \
            and name == name.strip():
        return D_GAP + D_CALLS + "\n" + D_INVOKE + name + '">\n'
    print(f"[sfnx] tool_choice {json.dumps(tool_choice)[:200]} is not supported here (or names no tool of the "
          "request): the model decides, as with \"auto\"", flush=True)
    return None


def dsml_value(text: str, is_string: bool | None, declared: str | None):
    """A parameter's text as its value: the raw text for `string="true"`, JSON for `string="false"` (text that does not
    parse stays text, as parse_tool_call keeps it).  A tag without `string=` (not the template's form) goes by the tool's
    schema: raw for a string parameter, else JSON when it parses."""
    if is_string or (is_string is None and declared == "string"):
        return text
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return text


class DsmlOutputParser(OutputParser):
    """OutputParser's events and counters for DeepSeek's DSML calls.

    The generation prompt ends `<｜Assistant｜><think>` or `<｜Assistant｜></think>`, so a reply is its reasoning up to
    `</think>` and then the answer, or the answer alone.  The answer runs until a `<｜DSML｜ calls>` block, whose invokes
    are read one after another; the newlines before a block and after it are not the answer's.  An opener inside a code
    fence or inline code is a quoted example and stays text (#1058).

    A call is announced (`tool_start`, with stream_tools) once its header names a tool `_callable` takes, and its
    arguments go out as JSON while the model writes them: a raw string piece by piece, a JSON value whole when its tag
    closes; `tool_call` follows at `</｜DSML｜ invoke>`.  A value ends at the first `</｜DSML｜ parameter>` that the next
    parameter (or the invoke's end) follows, so a value may hold that tag itself: a file that documents the format, as
    #210 for the XML form.

    What opens like markup and is not - junk where an invoke or a parameter belongs, a header that never closes - goes
    back as text (`unread`), and the answer goes on from there; an announced call cannot be taken back, and stays
    unfinished (#211): its markup hidden and its JSON open, as when the output ends inside it.  An invoke of a tool the
    request did not declare is text, but the block goes on: a declared call after it is still a call.

    A block written before `</think>` ends the thinking: its call is an act (as in Mistral's format).  If it is no call
    after all, and none of it was announced, its text goes back to the reasoning and the thinking goes on.

    feed() always ends: each pass of its loop consumes text, or changes state on the way to one that does, so the passes
    are bounded by the text held; past that bound it raises instead of spinning (`steps` counts them, for the tests)."""
    think_end = THINK_END

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 declared_only: bool = False, quoted_think_end: bool = False):
        super().__init__(thinking, tools, stream_tools, declared_only, False)
        self.steps = 0                  # passes of feed()'s loop, every feed together
        self.raw = ""                   # markup of the open block that may still go back as text
        self.back = "content"           # where text that goes back goes: the reasoning, for a block the thinking
                                        # opened, until one of its calls is announced or made
        self.made = 0                   # calls the open block has made
        self._can_resync = False        # only after a thinking delimiter, and only once per turn
        self._first_gap = 0
        self._content_size, self._content_hash = 0, hashlib.sha256()
        self._content_tail = ""
        self._thinking_prefix = None
        self._clear_call()

    def _clear_call(self):
        self.cname, self.scall = None, None   # the invoke being read, and its tool_start's call (id) once announced
        self.cargs, self.cfirst = {}, True    # its arguments, and whether no member of their JSON went out yet
        self.pname = self.pstr = None         # the parameter being read, and its string="..." (None: not said)
        self.pstream, self.pval = False, []   # whether its value goes out piece by piece, and its text so far

    # ------------------------------------------------------------------ events
    def _emit(self, out: list[Event], kind: str, s: str) -> None:
        if s:
            if kind == "content":
                if self._can_resync:
                    self._content_size += len(s)
                    self._content_hash.update(s.encode())
                self._content_tail = (self._content_tail + s[-D_HEAD_MAX:])[-D_HEAD_MAX:]
            out.append(Event(kind, self._track(s)))

    def unparsed_tool_tail(self) -> bool:
        """The answer ended in visible DSML markup, even if no call was announced."""
        return bool(_D_TAG_TAIL.search(self._content_tail))

    def _args(self, out: list[Event], s: str) -> None:
        if self.scall is not None and s:
            out.append(Event("tool_args", s, call=self.scall))

    def _keep(self, s: str) -> None:
        """Markup read inside an invoke: it goes back as text if the invoke turns out to be none, unless announced."""
        if self.scall is None:
            self.raw += s

    def _quoted(self, before: str, *, inline_only: bool = False) -> bool:
        """An opener after `before` sits inside a code fence or inline code (the text so far decides, so streamed and
        whole outputs agree)."""
        snap = (self.fence, self.line, self.ticks)
        self._track(before)
        quoted = self._in_code()
        if inline_only:
            quoted = quoted and not self.fence and bool(re.search(r"(?<![\\`])`[^`]*$", self.line))
        self.fence, self.line, self.ticks = snap
        return quoted

    def _declared(self, pname: str):
        """The JSON type the call's tool declares for `pname`, or None."""
        params = (self.schemas.get(self.cname) or {}).get("parameters")
        props = params.get("properties") if isinstance(params, dict) else None
        spec = props.get(pname) if isinstance(props, dict) else None
        return spec.get("type") if isinstance(spec, dict) else None

    @staticmethod
    def _head(rest: str, pattern):
        """A tag's header after its `name="` -> (match, characters through its `>`); None while it may still close;
        False when it cannot: a `<` or a line break before any `>`, more than D_HEAD_MAX characters, or a `>` that
        closes no header of the form.  The same text decides the same way however it was cut."""
        gt = rest.find(">")
        if gt < 0:
            return False if len(rest) > D_HEAD_MAX or "<" in rest or "\n" in rest else None
        m = pattern.fullmatch(rest[:gt + 1]) if gt <= D_HEAD_MAX else None
        return (m, gt + 1) if m else False

    # ------------------------------------------------------------------ the stream
    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        for _ in range(4 * len(self.buf) + 16):
            self.steps += 1
            st = self.state
            if not (self._reasoning(out) if st == "reasoning" else self._content(out) if st == "content" else
                    self._calls(out) if st == "calls" else self._params(out) if st == "params" else
                    self._value(out) if st == "value" else self._skip(out)):
                return out
        raise RuntimeError(f"DsmlOutputParser: no progress in state {self.state!r} on {self.buf[:80]!r}")

    def _reasoning(self, out: list[Event], *, final: bool = False) -> bool:
        buf = self.buf
        i, c = buf.find(THINK_END), buf.find(D_CALLS)
        if c >= 0 and (i < 0 or c < i):            # a block before `</think>`
            if self._quoted(buf[:c]):
                self._emit(out, "reasoning", buf[:c + len(D_CALLS)])
            else:
                self._emit(out, "reasoning", buf[:c])
                self.raw, self.back, self.made, self.state = D_CALLS, "reasoning", 0, "calls"
            self.buf = buf[c + len(D_CALLS):]
            return True
        if i >= 0:
            end = i + len(THINK_END)
            if self._quoted(buf[:i], inline_only=True):
                # A single-backtick span closing immediately after the marker (or its quote)
                # shows it is an example. An open span alone might be abandoned by the writer.
                after = buf[end:]
                if after[:1] in ('"', "'"):
                    after = after[1:]
                if not final and after in ("", "`"):
                    self._emit(out, "reasoning", buf[:i])
                    self.buf = buf[i:]
                    return False
                if after.startswith("`") and not after.startswith("``"):
                    self._emit(out, "reasoning", buf[:end])
                    self.buf = buf[end:]
                    return True
            self._emit(out, "reasoning", buf[:i])
            self.buf = buf[end:]
            self.state, self.lead = "content", True
            self.fence, self.line, self.ticks = "", "", 0     # the answer's own text starts here
            self._can_resync = bool(self.schemas)
            return True
        keep = self._hold(buf, (THINK_END, D_CALLS))
        self._emit(out, "reasoning", buf[:len(buf) - keep])
        self.buf = buf[len(buf) - keep:]
        return False

    def _content(self, out: list[Event]) -> bool:
        if self.lead:                              # the newlines right after `</think>` or a block
            stripped = self.buf.lstrip("\n")
            if self._can_resync and not self._content_size:
                self._first_gap += len(self.buf) - len(stripped)
            if not stripped:
                self.buf = ""
                return False
            self.buf, self.lead = stripped, False
        buf = self.buf
        i = buf.find(D_CALLS)
        close = buf.find(THINK_END) if self._can_resync else -1
        if close >= 0 and (i < 0 or close < i):
            end = close + len(THINK_END)
            # The second end marker is structural only directly before a DSML block. Hold at most a
            # tag and a short gap, so ordinary quotes (including code examples) go out as written.
            following = buf[end:end + 16 + len(D_CALLS)].lstrip(_D_SPACE)
            gap = min(len(buf) - end, 16 + len(D_CALLS)) - len(following)
            if gap <= 16 and (following.startswith(D_CALLS) or D_CALLS.startswith(following)):
                self._emit(out, "content", buf[:close])
                if not following.startswith(D_CALLS):
                    self.buf = buf[close:]
                    return False
                self._thinking_prefix = (self._content_size, self._content_hash.digest(), self._first_gap)
                self._can_resync = False
                self.buf = buf[end + gap:]
                self.fence, self.line, self.ticks = "", "", 0
                return True
            self._emit(out, "content", buf[:end])
            self.buf = buf[end:]
            return True
        if i < 0:
            # a partial opener is held, and the newlines before it: they are the template's gap if a block follows
            tags = (D_CALLS, THINK_END) if self._can_resync else (D_CALLS,)
            j = len(buf) - self._hold(buf, tags)
            while j > 0 and buf[j - 1] == "\n":
                j -= 1
            self._emit(out, "content", buf[:j])
            self.buf = buf[j:]
            return False
        if self._quoted(buf[:i]):
            self._emit(out, "content", buf[:i + len(D_CALLS)])
        else:
            text = buf[:i].rstrip("\n")
            self._emit(out, "content", text)
            self.raw, self.back, self.made, self.state = buf[len(text):i + len(D_CALLS)], "content", 0, "calls"
        self.buf = buf[i + len(D_CALLS):]
        return True

    def _calls(self, out: list[Event]) -> bool:
        """Inside a block: an invoke, the block's end, or junk (the block is over)."""
        buf = self.buf
        s = buf.lstrip(_D_SPACE)
        if not s:
            return False
        ws = len(buf) - len(s)
        if s.startswith(D_INVOKE):
            head = self._head(s[len(D_INVOKE):], _D_INVOKE_HEAD)
            if head is None:
                return False
            if head is False:                      # a header that cannot close: the block is text from here
                return self._abandon(out)
            m, used = head
            name, n = m.group(1).strip(), ws + len(D_INVOKE) + used
            text, self.buf = buf[:n], buf[n:]
            if not self._callable(name):           # not a call: its text goes back, and the block goes on after it
                self.unread += 1
                self._emit(out, self.back, self.raw + text)
                self.raw, self.state = "", "skip"
                return True
            self.raw += text
            self.cname, self.cargs, self.cfirst, self.state = name, {}, True, "params"
            if self.stream_tools:
                self.scall = ToolCall(name=name, arguments={})
                self.raw, self.back = "", "content"     # announced: an act, whose markup is never shown (#211)
                out.append(Event("tool_start", call=self.scall))
                self._args(out, "{")
            return True
        if s.startswith(D_CALLS_END):
            n = ws + len(D_CALLS_END)
            text, self.buf = buf[:n], buf[n:]
            if self.made:
                self.state, self.lead = "content", True
            else:                                  # a block that made no call: all of it is text
                self.unread += bool(self.raw)      # (an invoke it held was counted where it went back)
                self._emit(out, self.back, self.raw + text)
                self.raw, self.state = "", self.back
            return True
        if D_INVOKE.startswith(s) or D_CALLS_END.startswith(s):
            return False                           # a tag on its way
        return self._abandon(out)                  # junk: the block is over (its end left out, if it made calls)

    def _params(self, out: list[Event]) -> bool:
        """Inside an invoke: a parameter, the invoke's end (or the block's, the invoke's left out), or junk."""
        buf = self.buf
        s = buf.lstrip(_D_SPACE)
        if not s:
            return False
        ws = len(buf) - len(s)
        if s.startswith(D_PARAM):
            head = self._head(s[len(D_PARAM):], _D_PARAM_HEAD)
            if head is None:
                return False
            if head is False:
                return self._abandon(out)
            m, used = head
            n = ws + len(D_PARAM) + used
            self._keep(buf[:n])
            self.buf = buf[n:]
            self.pname, self.pstr = m.group(1), None if m.group(2) is None else m.group(2) == "true"
            raw_string = self.pstr or (self.pstr is None and self._declared(self.pname) == "string")
            self.pstream, self.pval, self.state = self.scall is not None and bool(raw_string), [], "value"
            if self.pstream:
                self._args(out, ("" if self.cfirst else ",") + '"' + json_body(self.pname) + '":"')
                self.cfirst = False
            return True
        for tag in (D_INVOKE_END, D_CALLS_END):
            if s.startswith(tag):
                self.buf = buf[ws + len(tag):]
                self._close_invoke(out)
                self.state = "calls" if tag == D_INVOKE_END else "content"
                self.lead = tag == D_CALLS_END
                return True
        if any(t.startswith(s) for t in (D_PARAM, D_INVOKE_END, D_CALLS_END)):
            return False
        return self._abandon(out)

    def _value(self, out: list[Event]) -> bool:
        """A parameter's value, up to the `</｜DSML｜ parameter>` that a tag follows."""
        buf = self.buf
        at = buf.find(D_PARAM_END)
        if at < 0:
            keep = self._hold(buf, (D_PARAM_END,))
            self._take(out, buf[:len(buf) - keep])
            self.buf = buf[len(buf) - keep:]
            return False
        self._take(out, buf[:at])
        after = buf[at + len(D_PARAM_END):]
        follow = after.lstrip(_D_SPACE)
        if follow.startswith(D_FOLLOW):
            self._keep(D_PARAM_END)
            self.buf = after
            self._end_param(out)
            self.state = "params"
            return True
        if not follow or any(t.startswith(follow) for t in D_FOLLOW):
            self.buf = buf[at:]                    # the tag waits for what follows it
            return False
        self._take(out, D_PARAM_END)               # the tag inside the value (#210): part of it
        self.buf = after
        return True

    def _skip(self, out: list[Event]) -> bool:
        """An invoke that is not a call: text up to its end, then the block goes on."""
        buf = self.buf
        at = buf.find(D_INVOKE_END)
        if at < 0:
            keep = self._hold(buf, (D_INVOKE_END,))
            self._emit(out, self.back, buf[:len(buf) - keep])
            self.buf = buf[len(buf) - keep:]
            return False
        n = at + len(D_INVOKE_END)
        self._emit(out, self.back, buf[:n])
        self.buf, self.state = buf[n:], "calls"
        return True

    # ------------------------------------------------------------------ one call
    def _take(self, out: list[Event], s: str) -> None:
        if s:
            self.pval.append(s)
            self._keep(s)
            if self.pstream:
                self._args(out, json_body(s))

    def _end_param(self, out: list[Event]) -> None:
        text = "".join(self.pval)
        if self.pstream:                           # its pieces went out already: close the string
            self._args(out, '"')
            self.cargs[self.pname] = text
        else:
            value = self.cargs[self.pname] = dsml_value(text, self.pstr, self._declared(self.pname))
            if self.scall is not None:             # announced: the whole member, once its tag closed
                self._args(out, ("" if self.cfirst else ",") + '"' + json_body(self.pname) + '":'
                           + json.dumps(value, ensure_ascii=False))
                self.cfirst = False
        self.pname = self.pstr = None
        self.pstream, self.pval = False, []

    def _close_invoke(self, out: list[Event]) -> None:
        self._args(out, "}")
        call = ToolCall(name=self.cname, arguments=dict(self.cargs))
        if self.scall is not None:
            call.id = self.scall.id
        out.append(Event("tool_call", call=call, thinking_prefix=self._thinking_prefix))
        self._can_resync = False
        self._content_tail = ""
        self.made += 1
        self.raw, self.back = "", "content"        # a call was made: the thinking that opened the block is over
        self._clear_call()

    def _abandon(self, out: list[Event]) -> bool:
        """The block, or the invoke being read, is no markup: what it held goes back as text - or, announced, stays
        unfinished with its markup hidden (#211) - and what follows is read where the text went."""
        shown = self.scall is None and bool(self.raw)
        self.unread += self.scall is not None or shown
        if shown:
            self._emit(out, self.back, self.raw)
        # text after markup that went back is kept as written; after hidden markup (an announced call, or a block
        # whose calls were made) the answer starts as after a block, its leading newlines dropped
        self.lead = not shown
        self.raw, self.state = "", self.back
        self._clear_call()
        return True

    def finish(self, reason: str | None = None) -> list[Event]:
        """End of generation: what is held goes out as text.  A call the output ended inside stays unfinished when it
        was announced (no tool_call follows it, #211), else its markup is text; a block whose calls were made and only
        its end is missing loses nothing."""
        out: list[Event] = []
        if self.state == "reasoning" and self.buf.startswith(THINK_END):
            self._reasoning(out, final=True)
            out.extend(self.feed(""))
        st = self.state
        if st in ("reasoning", "content"):
            self._emit(out, st, self.buf)
        elif st == "skip":
            self._emit(out, self.back, self.buf)
        elif self.scall is None and not (st == "calls" and self.made):
            self.unread += bool(self.raw)
            self._emit(out, self.back, self.raw + self.buf)
        self.buf, self.raw, self.state = "", "", "content"
        self._clear_call()
        return out
