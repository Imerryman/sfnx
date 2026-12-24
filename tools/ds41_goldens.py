"""The DeepSeek-V4.1 front end's golden fixtures, from the model's own files (MIT, huggingface.co/deepseek-ai):

  front/fixtures/ds41_tokens.json   sample texts and the ids HF `tokenizers` gives them with the model's tokenizer.json
  front/fixtures/ds41_renders.json  chat requests and the prompt the model's chat_template.jinja renders for each (with
                                    jinja2 set up as transformers' apply_chat_template sets it up), checked here against
                                    the official encoding.py's encode_messages, and that prompt's ids as encoding.py's
                                    tokenize_prompt gives them (control tokens only where the template writes them)

front/test_ds41_pack.py reads both, so the test needs neither `tokenizers` nor `jinja2` nor the model files.  Run it in a
throwaway venv that has `tokenizers` and `jinja2` (the test venv has neither), capped as every local python is:

    prlimit --as=4294967296 timeout 300 VENV/bin/python -I tools/ds41_goldens.py REF_DIR front/fixtures

REF_DIR holds the model's tokenizer.json, chat_template.jinja and encoding/encoding.py (as encoding_encoding.py).  -I
keeps the interpreter from importing anything from the current directory; encoding.py is loaded from REF_DIR by path
(it imports only the standard library).  A venv's site-packages that -I hides can be named with --site.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import re
import sys
from pathlib import Path

# ------------------------------------------------------------------------------------------------ token texts
# Each group is checked the same way (the pack's ids for the text with literals parsed, and the text back from them);
# the groups only say what each text is aimed at.
TEXTS = {
    "code": [
        "def solve(n: int) -> int:\n    # sum of the squares of 3 odd numbers\n    return sum(i * i for i in range(1, n, 2))\n",
        "if (__x86_64__ && !defined(NO_SSE)) { __m128 v = _mm_setzero_ps(); }  // 16 bytes\n",
        "SELECT a.id, b.name FROM t WHERE x >= 3.5 AND y != 'it''s'; -- done\n",
        "git diff --stat HEAD~3 -- src/engine.cu | tail -20\n",
        'const cfg = {"a": [1, 2, 3], "b": null, "c": true, "d": 1e10};\n',
        "for (auto& [k, v] : map) std::cout << k << \" => \" << v << '\\n';\n",
        '<div class="row" id=x>#hello &amp; world</div>\n',
        "@@ -12,7 +12,9 @@ class Foo:\n-    x = 1\n+    x = 2\n+    y = [x ** 2 for _ in range(10)]\n",
        "fn main() -> Result<(), Box<dyn Error>> {\n\tlet v: Vec<u8> = vec![0xFF; 4096];\n\tOk(())\n}\n",
        "```python\nprint(f\"{x!r:>10}\")  # `inline` code\n```\n",
        "    \n\t\t  mixed   indentation\n        and trailing spaces    \n",
        "https://example.com/a/b?c=d&e=%20f#g and mailto:someone@example.org",
        "x" * 300 + " " + "ab" * 150 + " " + "_" * 70,
    ],
    "prose": [
        "The quick brown fox jumps over the lazy dog.  Was it a bird?  It was a plane.\n",
        "It's a long way to Tipperary, and it isn't far. Don't stop 'til the end. I'M SHOUTING, YOU'RE NOT.\n",
        "Natural language processing (NLP) has changed a lot since 2017; attention is all you need.\n",
        "Dear John,\n\nThanks for your message of 12/05/2024. I'll be away from 3 to 5 pm.\nYours, A.\n",
        "The GPU reads 3.5 TB/s, or ~1.2 GB per millisecond; latency is ~200 us.\n",
        "The word naïve and café and Zürich and “smart quotes” — en dash – hyphen… «guillemets» ‹single›",
    ],
    "cjk": [
        "你好，世界！这是一个测试：分词器要一模一样。",
        "日本語のテキストです。カタカナとひらがなと漢字。ヴァィゥェォ、々〆〇・。、",
        "한국어 텍스트와 中文이 섞인 문장입니다。",
        "价格：￥1,234.50（含税）；折扣 20%，共 12,345,678 个 token。",
        "漢字と半角カナ(ｱｲｳ)と全角ＡＢＣ１２３。",
        "abc一def 与 12345 混排：a1一2b。a  一 and 。・ and x一y一z",
        # one CJK run of 300 characters (900 bytes: the heap merge path), then the same run cut by punctuation
        "汉字" * 150,
        "一个非常长的中文段落用来测试分词器在长串汉字上的表现，" * 4,
        "ひらがなとカタカナがまざったながいぶんしょうです" * 3,
    ],
    "emoji_numbers_space": [
        "😀😁👍 emoji in the middle 🇺🇸 of text",
        "family: 👨\u200d👩\u200d👧\u200d👦 then 🧑\u200d💻 keycap 1️⃣ 2️⃣ and ❤️ hearts",
        "1 12 123 1234 12345 123456 1234567 12345678901234567890",
        "0.001, 1,000,000 and 3.14159265358979; -42 and +7 and 1e-9 and 0x1F and ½ ¾ ²³",
        "١٢٣٤ Arabic-Indic and १२३ Devanagari and 一二三 CJK numerals and ①②③ circled and Ⅻ roman",
        "2024-01-02T03:04:05.000006Z",
        "a  b\n\nc\r\nd\t\te\rf",
        "\n\n\n leading and trailing \n\n",
        "spaces\t\t\ttabs and \xa0nbsp\xa0 and \u2003em space and \u3000ideographic",
        "line1  \nline2  \nline3" + " " * 40 + "\n" * 5 + "\t" * 7 + "end",
        " ",
        "\n",
        "\x00\x01\x07\x1b[0m\x7f control bytes and \ufeffBOM",
        "éx́ combining marks: á́é́í́ó́ú́ and ẛ and ́ alone and z͎͎͎alg͎o",
        "αβγ ΑΒΓ кириллица עברית العربية हिन्दी ไทย",
    ],
    "control": [
        "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the "
        "reasoning)\n\nYou are helpful.<｜User｜>hi<｜Assistant｜></think>",
        "<｜User｜>What is 2+2?<｜Assistant｜><think>",
        "<think>\nLet me think.</think>the answer<｜end▁of▁sentence｜>",
        "<tool_result>{\"ok\": true, \"n\": 3}</tool_result>",
        "text with ｜DSML｜ and <dsml: and </dsml: and the task token <｜action｜> inside",
        "<｜latest_reminder｜>today is 2026-12-19<｜deepseek_image｜><｜▁pad▁｜>",
        "almost <｜User and ｜DSML and <think and </think and <｜end▁of▁sentence",
    ],
    "dsml": [
        '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="search">\n<｜DSML｜ parameter name="q" string="true">DeepSeek V4.1 '
        'Flash</｜DSML｜ parameter>\n<｜DSML｜ parameter name="k" string="false">5</｜DSML｜ parameter>\n</｜DSML｜ '
        'invoke>\n</｜DSML｜ calls>',
        '<｜DSML｜ invoke name="search::lookup">\n<｜DSML｜ parameter name="write_file" string="true">a\nb</｜DSML｜ '
        'parameter>\n</｜DSML｜ invoke>',
        'The template writes "<｜DSML｜ calls>" and a parameter tag with string="true|false".',
    ],
}


# ------------------------------------------------------------------------------------------------ chat requests
# Each case: the request a client sends (OpenAI's Chat Completions, or Anthropic's Messages with "api": "anthropic"),
# and the same conversation as DeepSeek's own encoder takes it ("official": OpenAI-style messages with dict arguments,
# the tools, thinking_mode and reasoning_effort).  The test sends the request through the front end and must get the
# official prompt, ids and all.  The budgets are the DS41 profile's: a client's low 50, medium and high 75, xhigh 100
# (encoding.py's "max"), no level the template's default 75; "none" is thinking_mode "chat".
SYS = "You are a careful assistant."
FN_WEATHER = {"name": "get_weather", "description": "Weather for a city.",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                             "required": ["city"]}}
FN_WRITE = {"name": "write_file", "description": "Write a file.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}, "content": {"type": "string"}, "append": {"type": "boolean"},
                "modes": {"type": "array", "items": {"type": "integer"}}, "meta": {"type": "object"}}}}
TOOLS = [{"type": "function", "function": FN_WEATHER}, {"type": "function", "function": FN_WRITE}]
WEATHER_ARGS = {"city": "Oslo", "days": 3}
WRITE_ARGS = {"path": "src/a b.py", "content": "def f():\n    return \"q\\\\\" + 'é' + \"\\n\"\n", "append": False,
              "modes": [4, 2, 0], "meta": {"owner": None, "tags": ["x", "日本"]}}
QUOTE = ("Explain this: the template writes <｜User｜>, then <｜Assistant｜><think> ... </think>, a call looks like "
         '<｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n</｜DSML｜ invoke>\n</｜DSML｜ calls> and a turn ends '
         "with <｜end▁of▁sentence｜>; <dsml:x> and </dsml:x> too.")


def user(text):
    return {"role": "user", "content": text}


def call(cid, fn, args, raw=False):
    """One tool call: the official form has the arguments as a dict, a client's request as JSON text."""
    return {"id": cid, "type": "function",
            "function": {"name": fn, "arguments": json.dumps(args, ensure_ascii=False) if raw else args}}


def assistant(content, reasoning=None, calls=(), raw=False):
    m = {"role": "assistant", "content": content}
    if reasoning is not None:
        m["reasoning_content"] = reasoning
    if calls:
        m["tool_calls"] = [call(c, f, a, raw) for c, f, a in calls]
    return m


def tool(cid, text):
    return {"role": "tool", "tool_call_id": cid, "content": text}


def case(messages, official_messages=None, tools=None, effort=None, request=None, mode="thinking", drop=True):
    """`request`: the request's own fields beside messages and tools (its level); `messages`: the request's (calls
    with JSON-text arguments, as clients send them); `official_messages`: the same with dict arguments, when they
    differ; `drop`: encoding.py's drop_thinking."""
    req = {"messages": messages, **({"tools": tools} if tools else {}), **(request or {})}
    return {"api": "openai", "request": req,
            "official": {"messages": official_messages or messages, "tools": tools, "thinking_mode": mode,
                         "reasoning_effort": effort, **({} if drop else {"drop_thinking": False})}}


Q1, Q2 = "What is 2+2?", "And 3+3?"
CALL1 = [("call_a", "get_weather", WEATHER_ARGS)]
CALLS2 = [("call_a", "get_weather", WEATHER_ARGS), ("call_b", "write_file", WRITE_ARGS)]
CASES = {
    # the levels: thinking with the template's default, each client level, and the thinking off
    "default_thinks": case([{"role": "system", "content": SYS}, user(Q1)]),
    "level_low": case([{"role": "system", "content": SYS}, user(Q1)], effort=50, request={"reasoning_effort": "low"}),
    "level_medium": case([{"role": "system", "content": SYS}, user(Q1)], effort=75,
                         request={"reasoning_effort": "medium"}),
    "level_high": case([{"role": "system", "content": SYS}, user(Q1)], effort=75, request={"reasoning_effort": "high"}),
    "level_xhigh": case([{"role": "system", "content": SYS}, user(Q1)], effort=100,
                        request={"reasoning_effort": "xhigh"}),
    "thinking_off": case([{"role": "system", "content": SYS}, user(Q1)], mode="chat",
                         request={"reasoning_effort": "none"}),
    "thinking_off_kwargs": case([user(Q1)], mode="chat", request={"chat_template_kwargs": {"enable_thinking": False}}),
    "no_system": case([user(Q1)]),
    # tools offered (with and without a system prompt: the template then starts an empty one)
    "tools_offered": case([{"role": "system", "content": SYS}, user("Weather in Oslo for 3 days?")], tools=TOOLS),
    "tools_no_system": case([user("Weather in Oslo for 3 days?")], tools=TOOLS),
    "tools_thinking_off": case([{"role": "system", "content": SYS}, user("Weather in Oslo?")], tools=TOOLS,
                               mode="chat", request={"reasoning_effort": "none"}),
    # a call and its result; with tools declared every turn keeps its reasoning
    "call_and_result": case(
        [{"role": "system", "content": SYS}, user("Weather in Oslo?"),
         assistant("Let me look.", "One call will do.", CALL1, raw=True), tool("call_a", '{"temp": 12, "sky": "clear"}')],
        [{"role": "system", "content": SYS}, user("Weather in Oslo?"),
         assistant("Let me look.", "One call will do.", CALL1), tool("call_a", '{"temp": 12, "sky": "clear"}')],
        tools=TOOLS),
    "call_and_result_off": case(
        [user("Weather in Oslo?"), assistant("", None, CALL1, raw=True), tool("call_a", "12 C")],
        [user("Weather in Oslo?"), assistant("", None, CALL1), tool("call_a", "12 C")],
        tools=TOOLS, mode="chat", request={"reasoning_effort": "none"}),
    # two calls (one with JSON values of every kind), their results sent in the other order: the template puts them in
    # the calls' order; then the next question
    "two_calls_results_reordered": case(
        [{"role": "system", "content": SYS}, user("Weather, then save it."),
         assistant("", "Two calls.", CALLS2, raw=True), tool("call_b", "written"), tool("call_a", "12 C"),
         assistant("Done: 12 C, saved.", "Both came back."), user(Q2)],
        [{"role": "system", "content": SYS}, user("Weather, then save it."),
         assistant("", "Two calls.", CALLS2), tool("call_b", "written"), tool("call_a", "12 C"),
         assistant("Done: 12 C, saved.", "Both came back."), user(Q2)],
        tools=TOOLS),
    # earlier reasoning: dropped before the last question when no tools are declared, kept with the thinking off too
    # (there is none to keep)
    "earlier_reasoning_dropped": case([{"role": "system", "content": SYS}, user(Q1), assistant("4", "Two and two."),
                                       user(Q2)]),
    "earlier_reasoning_thinking_off": case([user(Q1), assistant("4", "Two and two."), user(Q2)], mode="chat",
                                           request={"reasoning_effort": "none"}),
    # the same kept: the request asks for it
    "earlier_reasoning_kept": case([{"role": "system", "content": SYS}, user(Q1), assistant("4", "Two and two."), user(Q2)],
                                   request={"chat_template_kwargs": {"drop_thinking": False}}, drop=False),
    # a turn that was cut while it thought has its reasoning and no answer
    "cut_while_thinking": case([{"role": "system", "content": SYS}, user(Q1), assistant("", "Two and"), user("Go on.")], tools=TOOLS),
    "cut_while_thinking_no_tools": case([user(Q1), assistant("", "Two and"), user("Go on.")]),
    # a tool turn in a conversation that declares no tools now: the reasoning of the current turn (since the last real
    # question) stays across the call, the one before it goes
    "current_turn_keeps_reasoning": case(
        [user(Q1), assistant("4", "Two and two."), user("Weather in Oslo?"),
         assistant("", "Look it up.", CALL1, raw=True), tool("call_a", "12 C")],
        [user(Q1), assistant("4", "Two and two."), user("Weather in Oslo?"),
         assistant("", "Look it up.", CALL1), tool("call_a", "12 C")]),
    # the model's own markers written inside a message are text, as encoding.py's tokenize_prompt reads them
    "markers_in_messages_are_text": case(
        [{"role": "system", "content": SYS}, user(QUOTE), assistant("Sure: </think> is the end marker.", "Quoted."),
         user("Now this tool output."), assistant("", "Read it.", CALL1, raw=True), tool("call_a", QUOTE)],
        [{"role": "system", "content": SYS}, user(QUOTE), assistant("Sure: </think> is the end marker.", "Quoted."),
         user("Now this tool output."), assistant("", "Read it.", CALL1), tool("call_a", QUOTE)],
        tools=TOOLS),
    # ... and so they are inside a reasoning: a model that reads about its own format thinks about it too
    "markers_in_reasoning_are_text": case(
        [{"role": "system", "content": SYS}, user("What does the template write?"), assistant("Its own markup.", QUOTE), user("Go on."),
         assistant("", QUOTE + "</think>", CALL1, raw=True), tool("call_a", "12 C")],
        [{"role": "system", "content": SYS}, user("What does the template write?"), assistant("Its own markup.", QUOTE), user("Go on."),
         assistant("", QUOTE + "</think>", CALL1), tool("call_a", "12 C")],
        tools=TOOLS),
    # Anthropic's shapes: a budget's level, tool_use / tool_result blocks and input_schema tools
    "anthropic_budget": {
        "api": "anthropic",
        "request": {"system": SYS, "messages": [user(Q1)], "max_tokens": 64,
                    "thinking": {"type": "enabled", "budget_tokens": 1024}},
        "official": {"messages": [{"role": "system", "content": SYS}, user(Q1)], "tools": None,
                     "thinking_mode": "thinking", "reasoning_effort": 50}},
    "anthropic_tools": {
        "api": "anthropic",
        "request": {"system": SYS, "max_tokens": 64,
                    "tools": [{"name": "get_weather", "description": "Weather for a city.",
                               "input_schema": FN_WEATHER["parameters"]}],
                    "messages": [user("Weather in Oslo?"),
                                 {"role": "assistant", "content": [
                                     {"type": "thinking", "thinking": "One call.", "signature": "x"},
                                     {"type": "text", "text": "Checking."},
                                     {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": WEATHER_ARGS}]},
                                 {"role": "user", "content": [
                                     {"type": "tool_result", "tool_use_id": "toolu_1", "content": "12 C"}]}]},
        "official": {"messages": [{"role": "system", "content": SYS}, user("Weather in Oslo?"),
                                  assistant("Checking.", "One call.", [("toolu_1", "get_weather", WEATHER_ARGS)]),
                                  tool("toolu_1", "12 C")],
                     "tools": [{"type": "function", "function": {"name": "get_weather",
                                                                 "description": "Weather for a city.",
                                                                 "parameters": FN_WEATHER["parameters"]}}],
                     "thinking_mode": "thinking", "reasoning_effort": None}},
}


# ------------------------------------------------------------------------------------------------ the oracles
def hf_template(path: Path):
    """The chat template as transformers' apply_chat_template compiles it (utils/chat_template_utils.py): a sandboxed
    environment with trim_blocks and lstrip_blocks, loop controls, its own tojson (no HTML escaping, keys unsorted) and
    raise_exception."""
    import jinja2
    import jinja2.ext
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env.from_string(path.read_text(encoding="utf-8"))


def load_encoding(path: Path):
    spec = importlib.util.spec_from_file_location("ds41_encoding", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FastTokenizer:
    """What encoding.py's tokenize_prompt reads from a transformers fast tokenizer: its backend."""

    def __init__(self, backend):
        self.backend_tokenizer = backend


def official(enc, tok, template, c: dict) -> tuple[str, list[int]]:
    """The case's prompt (the template's render, which must equal encode_messages') and its ids (tokenize_prompt)."""
    o = c["official"]
    kwargs = {"thinking_mode": o["thinking_mode"], "drop_thinking": o.get("drop_thinking", True)}
    if o["reasoning_effort"] is not None:
        kwargs["reasoning_effort"] = o["reasoning_effort"]
    rendered = template.render(messages=copy.deepcopy(o["messages"]), tools=copy.deepcopy(o["tools"]),
                               add_generation_prompt=True, bos_token="<｜begin▁of▁sentence｜>",
                               eos_token="<｜end▁of▁sentence｜>", **kwargs)
    # encoding.py reads the tools from the first message, a system one (the template does the same with its `tools`)
    msgs = copy.deepcopy(o["messages"])
    if o["tools"]:
        if msgs[0]["role"] != "system":
            msgs.insert(0, {"role": "system", "content": ""})
        msgs[0]["tools"] = copy.deepcopy(o["tools"])
    prompt = enc.encode_messages(msgs, thinking_mode=o["thinking_mode"], reasoning_effort=o["reasoning_effort"],
                                 drop_thinking=kwargs["drop_thinking"])
    if str(prompt) != rendered:
        raise SystemExit(f"ds41_goldens: the chat template and encoding.py disagree on {c}:\n--- template\n{rendered!r}"
                         f"\n--- encoding.py\n{str(prompt)!r}")
    return rendered, enc.tokenize_prompt(prompt, FastTokenizer(tok))


def dump(data) -> str:
    """JSON with one item a line, but each list of numbers (the ids) on one line of its own."""
    text = json.dumps(data, ensure_ascii=False, indent=1)
    return re.sub(r"\[\n\s*(-?\d+(?:,\n\s*-?\d+)*)\n\s*\]",
                  lambda m: "[" + re.sub(r",\n\s*", ", ", m.group(1)) + "]", text) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref", type=Path, help="the model's files: tokenizer.json, chat_template.jinja, encoding_encoding.py")
    ap.add_argument("out", type=Path, help="where the two fixtures go (front/fixtures)")
    ap.add_argument("--site", action="append", default=[], help="a site-packages directory to import from (for -I)")
    a = ap.parse_args()
    sys.path[:0] = a.site
    import jinja2
    import tokenizers

    tok = tokenizers.Tokenizer.from_file(str(a.ref / "tokenizer.json"))
    enc = load_encoding(a.ref / "encoding_encoding.py")
    template = hf_template(a.ref / "chat_template.jinja")
    made = f"HF tokenizers {tokenizers.__version__}, jinja2 {jinja2.__version__}; tools/ds41_goldens.py"

    tokens = {"source": f"the model's tokenizer.json encoded by {made} (add_special_tokens=False)",
              "groups": {g: [{"text": t, "ids": tok.encode(t, add_special_tokens=False).ids} for t in texts]
                         for g, texts in TEXTS.items()}}
    for g in tokens["groups"].values():
        for item in g:
            back = tok.decode(item["ids"], skip_special_tokens=False)
            if back != item["text"]:
                raise SystemExit(f"ds41_goldens: the oracle does not give {item['text'][:60]!r} back: {back[:60]!r}")
    renders = {"source": f"the model's chat_template.jinja rendered as transformers does, equal to its encoding.py's "
                         f"encode_messages, and the ids of its tokenize_prompt; {made}",
               "cases": {}}
    for name, c in CASES.items():
        prompt, ids = official(enc, tok, template, c)
        renders["cases"][name] = {**c, "prompt": prompt, "ids": ids}
    a.out.mkdir(parents=True, exist_ok=True)
    for fname, data in (("ds41_tokens.json", tokens), ("ds41_renders.json", renders)):
        (a.out / fname).write_text(dump(data), encoding="utf-8")
    n = sum(len(v) for v in tokens["groups"].values())
    print(f"ds41_goldens: {a.out}/ds41_tokens.json ({n} texts), {a.out}/ds41_renders.json ({len(CASES)} cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
