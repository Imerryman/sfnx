"""A prompt file for fnx_run and fnx_logref (the "tokens" record of the reference dumps).

    ids_prompt.py OUT.bin "[1, 1784, 6233]"                       (or - to read the list from stdin)
    ids_prompt.py OUT.bin --ds41 REQUEST.json [--api openai|anthropic] [--effort LEVEL]
                                                                     (or - to read the request from stdin)

The first form takes token ids, for a model whose tokenizer is llama.cpp's own (Nano:
`llama-tokenize -m MODEL.gguf --ids -p TEXT` prints them as a list).

The second renders a chat request with the front end's DeepSeek-V4.1 pack and writes the ids its own tokenizer gives
it, so a ds41 prompt needs neither `tokenizers` nor a reference box.  REQUEST.json is a chat request (messages, tools
and a level) written the OpenAI way unless --api anthropic says otherwise, or {"prompt": TEXT} for plain text with no
template.  --effort is the level a client sends (front/frontend.py's DS41.levels; "none" turns the thinking off) and
the request's own is used when it is left out.

The record: a length-prefixed "tokens" name, type 1, the count, then each id as an f32 (exact below 2^24).
tools/ds41_ref_prompts.py writes the same records for ref/ds41_*.bin with the official tokenizer; front/test_ids_prompt_ds41.py
holds this to every prompt of front/fixtures/ds41_renders.json, that is to what the model's own template and encoder
give those conversations.
"""
import argparse
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOCAB_MAX = 1 << 24          # an id above this is not exact in the f32 the record holds


def write_prompt(out_path, ids):
    if not ids or not all(isinstance(i, int) and 0 <= i < VOCAB_MAX for i in ids):
        raise SystemExit(f"ids_prompt: want a non-empty list of token ids below {VOCAB_MAX} (exact in f32), "
                         f"got {str(ids)[:60]}")
    name = b"tokens"
    with open(out_path, "wb") as f:
        f.write(struct.pack("<I", len(name)) + name + struct.pack("<I", 1) + struct.pack("<q", len(ids)))
        f.write(struct.pack(f"<{len(ids)}f", *[float(i) for i in ids]))
    print(f"{len(ids)} tokens -> {out_path}")


def ds41_ids(request, effort=None, api="openai"):
    """The request's prompt ids through the front end: its converter, the DS41 profile's levels, the pack's template
    and tokenizer - Service.encode_prompt with no prompt cache (front/test_ids_prompt_ds41.py checks them against the
    model's own template and encoder, ids and all)."""
    sys.path.insert(0, str(ROOT / "front" / "vendor"))      # as front/server.py does
    sys.path.insert(0, str(ROOT))
    from front.frontend import (DS41, ChatTemplate, anthropic_to_messages, effort_kwargs, literal_tags,
                                mark_think_literals, openai_to_messages, template_profile, unmark_think_literals)
    from front.server import load_tokenizer
    pack = ROOT / "data/tokenizer-ds41"
    tok = load_tokenizer(pack)
    if isinstance(request.get("prompt"), str):        # plain text: no template, as `llama-tokenize -p` hands it over
        if api != "openai":                           # the converter is a chat-request setting; there is none here
            raise SystemExit('ids_prompt: --api ' + api + ' is for a chat request: {"prompt": TEXT} needs none')
        return tok.encode(request["prompt"], parse_special=True)
    if "messages" not in request:
        raise SystemExit('ids_prompt: the ds41 request needs "messages" (a chat request) or "prompt"')
    if api not in ("openai", "anthropic"):
        raise SystemExit(f"ids_prompt: --api {api} is neither openai nor anthropic")
    if effort is not None:                            # the level wins over the request's own, however it spells one
        request = {k: v for k, v in request.items()
                   if k not in ("reasoning_effort", "reasoning", "thinking", "output_config",
                                "reasoning_budget_tokens")}
        # effort_kwargs reads the level the way a client sends it (an unknown one is the same error the server answers
        # with a 400 for), and Anthropic spells the thinking off as {"thinking": {"type": "disabled"}}: it reads an
        # effort of "none" as no level at all, and a budget_tokens as a level (front/frontend.py's budget_effort).
        level = effort_kwargs(effort, DS41.minimal)
        if api == "anthropic":
            request["thinking"] = ({"type": "disabled"} if level.get("enable_thinking") is False
                                   else {"type": "enabled", "budget_tokens": {"low": 1024, "medium": 4096,
                                                                             "high": 8192, "xhigh": 31999}
                                         [level["reasoning_effort"]]})
        else:
            request["reasoning_effort"] = effort
    try:
        messages, tools, kwargs = (anthropic_to_messages if api == "anthropic" else openai_to_messages)(request, minimal=DS41.minimal)
    except ValueError as e:                           # a level it has none of, a message that is not one: a CLI error
        raise SystemExit(f"ids_prompt: the ds41 request: {e}") from None
    template = ChatTemplate(pack / "chat_template.jinja")   # the pack is DS41's or this stops here
    if template_profile(template).name != "deepseek":
        raise SystemExit("ids_prompt: data/tokenizer-ds41's template is not the deepseek one")
    # Service.encode_prompt with no prompt cache: every literal the template wrote is a token, every one a message
    # quoted is text.
    literals = literal_tags(tok.control_tokens, DS41)
    marked, marked_tools, changed = mark_think_literals(messages, tools, literals, False)
    prompt = template.render(marked, tools=DS41.tools(marked_tools), **DS41.kwargs(kwargs))
    plain = ()
    if changed:
        prompt, plain = unmark_think_literals(prompt, literals)
    return tok.encode(prompt, parse_special=True, plain=plain) if plain else tok.encode(prompt, parse_special=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="the prompt record to write")
    ap.add_argument("text", nargs="?", help="the token ids as a JSON list, or - for stdin")
    ap.add_argument("--ds41", metavar="REQUEST", help="instead: a ds41 chat request as JSON, or - for stdin; rendered "
                                                     "with the front end's ds41 pack (data/tokenizer-ds41)")
    ap.add_argument("--api", choices=("openai", "anthropic"), default="openai",
                    help="with --ds41: how the request is written (Anthropic's system, tool_use and tool_result blocks)")
    ap.add_argument("--effort", help="the ds41 level to render at (none, minimal, low, medium, high, xhigh); the request's own "
                                     "reasoning_effort when left out")
    a = ap.parse_args(argv)
    if a.ds41 is None:
        if a.text is None or a.effort is not None or a.api != "openai":
            raise SystemExit(__doc__)
        text = sys.stdin.read() if a.text == "-" else a.text
        write_prompt(a.out, json.loads(text.strip().splitlines()[-1]))
        return 0
    if a.text is not None:
        raise SystemExit("ids_prompt: with --ds41 the request comes from --ds41, not from another argument")
    raw = sys.stdin.read() if a.ds41 == "-" else Path(a.ds41).read_text(encoding="utf-8")
    try:
        body = json.loads(raw)
    except ValueError as e:
        raise SystemExit(f"ids_prompt: the ds41 request is not JSON ({a.ds41}): {e}") from None
    write_prompt(a.out, ds41_ids(body, a.effort, a.api))
    return 0


if __name__ == "__main__":
    main()
