"""front/test_ds41_pack.py - the DeepSeek-V4.1 pack (data/tokenizer-ds41) through the front end: its profile, ids and
control tokens; the oracle's ids for sample texts; the prompts its requests render, against the model's own chat
template and encoder, ids and all; its replies read back (mock engine, the real tokenizer); and the DSML output parser
on its own, whole and cut every way, every feed bounded.

The fixtures hold what only the model's files can say, so this test needs neither `tokenizers` nor `jinja2` nor the
model (tools/ds41_goldens.py makes them, its docstring says how):

  front/fixtures/ds41_tokens.json   sample texts and the ids the model's tokenizer.json gives them (HF tokenizers)
  front/fixtures/ds41_renders.json  requests, and the prompt the model's chat_template.jinja renders for each (the same
                                    as its encoding.py's encode_messages) with that prompt's ids (encoding.py's
                                    tokenize_prompt: control tokens only where the template writes them)

    python -m pytest -q front/test_ds41_pack.py
"""
from __future__ import annotations

import contextlib
import functools
import io
import itertools
import json
import os
import random
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from front.engine_limits import ENGINE_IDS
from front.frontend import (D_CALLS, D_CALLS_END, D_INVOKE, D_INVOKE_END, D_PARAM, D_PARAM_END, DS41, ChatTemplate,
                            DsmlOutputParser, TemplateRequestError, anthropic_to_messages, forced_call_dsml,
                            openai_to_messages, template_profile)
from front.server import MockEngine, Service, check_pack_ids, child_env, load_tokenizer, main, read_config, serve

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "data/tokenizer-ds41"
EOS = "<｜end▁of▁sentence｜>"
MSG = [{"role": "user", "content": "hello"}]
TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {
    "type": "object", "properties": {"a": {"type": "integer"}, "s": {"type": "string"}}}}},
         {"type": "function", "function": {"name": "g", "parameters": {
             "type": "object", "properties": {"a": {"type": "integer"}}}}}]
# the template's turn tokens (type 3, CONTROL: matched only with parse_special) and the model's markers (type 4,
# USER_DEFINED: matched always), with their ids
CONTROLS = {"<｜begin▁of▁sentence｜>": 0, EOS: 1, "<｜▁pad▁｜>": 2, "<｜System｜>": 128799, "<｜User｜>": 128803,
            "<｜Assistant｜>": 128804, "<｜latest_reminder｜>": 128828, "<｜deepseek_image｜>": 129264}
ALWAYS = {"<think>": 128821, "</think>": 128822, "｜DSML｜": 128825, "<dsml:": 128840, "</dsml:": 128841}
GAP_CALLS = "\n\n" + D_CALLS                     # a block as the template writes it after the answer


@functools.cache
def pack():
    tok = load_tokenizer(PACK)
    return tok, ChatTemplate(PACK / "chat_template.jinja")


def fixture(name):
    return json.loads((ROOT / "front/fixtures" / name).read_text(encoding="utf-8"))


def invoke(name, *params, end=True):
    """An invoke as the template writes one: its header, each (name, string, value) parameter, its end."""
    lines = [D_INVOKE + name + '">'] + [D_PARAM + p + '" string="' + s + '">' + v + D_PARAM_END for p, s, v in params]
    return "\n".join(lines + ([D_INVOKE_END] if end else []))


def block(*invokes):
    return D_CALLS + "\n" + "\n".join(invokes) + "\n" + D_CALLS_END


class Bounded(unittest.TestCase):
    """Every test here ends within LIMIT_S: a parser that stops making progress fails its test instead of holding the
    run (and the shared test lock) for ever."""
    LIMIT_S = 240

    def setUp(self):
        if hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread():
            def expired(signum, frame):
                raise TimeoutError(f"{self.id()} ran past {self.LIMIT_S} s")
            old = signal.signal(signal.SIGALRM, expired)
            signal.alarm(self.LIMIT_S)
            self.addCleanup(signal.signal, signal.SIGALRM, old)
            self.addCleanup(signal.alarm, 0)


class RecordingEngine(MockEngine):
    def __init__(self, tok, scripts):
        super().__init__(tok, scripts, end_token=EOS)
        self.prompts = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


# ------------------------------------------------------------------------------------------------ the pack
class Pack(Bounded):
    def test_the_template_is_deepseek(self):
        self.assertIs(template_profile(pack()[1]), DS41)

    def test_stop_and_turn_ids_are_the_engine_build(self):
        tok = pack()[0]
        self.assertEqual(ENGINE_IDS["deepseek"], ({1}, 128803))
        self.assertEqual((tok.ids[EOS], tok.ids["<｜User｜>"]), (1, 128803))
        check_pack_ids(tok.ids, DS41)
        with self.assertRaisesRegex(ValueError, "<｜User｜>"):
            check_pack_ids({**tok.ids, "<｜User｜>": 5}, DS41)
        with self.assertRaisesRegex(ValueError, r"<\|im_end\|>"):
            check_pack_ids(tok.ids)             # Qwen's, which this pack does not number

    def test_control_tokens_and_markers(self):
        tok = pack()[0]
        for tag, i in CONTROLS.items():
            with self.subTest(tag=tag):
                self.assertIn(tag, tok.control_tokens)
                self.assertEqual(tok.encode(tag, parse_special=True), [i])
                self.assertNotIn(i, tok.encode(tag))            # type 3 waits for parse_special
                self.assertEqual(tok.decode([i]), tag)
        for tag, i in ALWAYS.items():
            with self.subTest(tag=tag):
                self.assertNotIn(tag, tok.control_tokens)
                self.assertEqual(tok.encode(tag), [i])          # type 4: one token whatever the flag
                self.assertEqual(tok.decode([i]), tag)

    def test_every_literal_decodes_to_its_text(self):
        """A literal spelled with characters the byte alphabet lacks (U+FF5C, U+2581) decodes to its own UTF-8, as HF
        tokenizers decodes it: the text of a reply that writes one."""
        tok = pack()[0]
        self.assertGreater(len(tok.special_tokens), 1200)
        for tag, i in tok.special_tokens.items():
            self.assertEqual(tok.decode([i], errors="strict"), tag)

    def test_the_oracle_ids(self):
        """Every fixture text: the pack's ids with literals parsed (the prompt path's) are the oracle's, and they give
        the text back."""
        tok = pack()[0]
        groups = fixture("ds41_tokens.json")["groups"]
        self.assertGreater(sum(len(v) for v in groups.values()), 50)
        for group, items in groups.items():
            for item in items:
                with self.subTest(group=group, text=item["text"][:50]):
                    self.assertEqual(tok.encode(item["text"], parse_special=True), item["ids"])
                    self.assertEqual(tok.decode(item["ids"], errors="strict"), item["text"])

    def test_the_serve_config(self):
        """serve/sfnx-ds41.json: keys the front end takes, the main file's first shard, this pack, six cards, and settings that the sources read. The same for the
        eight cards'. Whether the engine takes them together is tools/ds41_contract_test.cpp's to say (served_profile)."""
        for name, cards in (("sfnx-ds41.json", [0, 1, 2, 3, 4, 5]), ("sfnx-ds41-8card.json", [0, 1, 2, 3, 6, 7, 4, 5])):
            with self.subTest(name=name):
                self.serve_config(name, cards)

    def serve_config(self, name, cards):
        from front.server import check_config_keys, engine_args
        cfg = read_config(ROOT / "serve" / name)
        check_config_keys(cfg, name)
        args = engine_args(cfg)
        self.assertEqual(
            args[args.index("--native") + 1],
            "models/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf",
        )
        self.assertEqual(
            cfg["env"]["FNX_DS41_ENGRAM"].split(","),
            [f"models/Engram-Q6_K-1214/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-0000{i}-of-00005.gguf"
             for i in (4, 5)],
        )
        self.assertEqual(
            cfg["env"]["FNX_DSPARK"],
            "models/dspark/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf",
        )
        self.assertEqual((cfg["tokenizer"], cfg["gpu"], cfg.get("gpu_uuids", False)), ("data/tokenizer-ds41", cards, len(cards) == 8))
        self.assertIs(template_profile(ChatTemplate(ROOT / cfg["tokenizer"] / "chat_template.jinja")), DS41)
        known = {name for part in ("src", "tools", "front") for f in (ROOT / part).iterdir() if f.suffix in (".hpp", ".cpp", ".cu", ".cuh", ".py")
                 for name in re.findall(r"\bFNX_[A-Z0-9_]+", f.read_text(encoding="utf-8"))}
        self.assertGreater(len(cfg["env"]), 20)
        self.assertEqual([name for name in cfg["env"] if name.startswith("FNX_") and name not in known], [])

    def test_the_template_caps(self):
        caps = pack()[1].caps
        for key in ("supports_tools", "supports_tool_calls", "supports_parallel_tool_calls", "supports_system_role"):
            with self.subTest(cap=key):
                self.assertIs(caps[key], True)
        self.assertIs(caps["supports_preserve_reasoning"], False)   # drop_thinking: an earlier turn's reasoning goes


class EightCards(Bounded):
    """serve/sfnx-ds41-8card.json from the file to the loader's own look at its cards (src/ds41_four_plus_four.hpp): the environment that the front end gives the
    engine, on a box with more cards than those. The file numbers them, and the engine takes nothing but eight full UUIDs."""
    # in PCI order: GiB and socket
    BOX = [(f"GPU-{i:08x}-0000-4000-8000-{i * 7919:012x}", gib, node) for i, (gib, node) in
           enumerate(((32, 0), (32, 0), (16, 0), (16, 0), (16, 1), (16, 1), (32, 1), (32, 1), (24, 1), (16, 0)))]
    # The cards as CUDA shows them to a process: those that CUDA_VISIBLE_DEVICES names, by UUID or by number, in its order. Its arguments: the box's
    LOADER = r"""
#include "ds41_four_plus_four.hpp"
#include <cstdio>
#include <cstdlib>
#include <sstream>
int main(int argc, char** argv) {
    using namespace fnx::ds41;
    struct Cards {
        std::vector<V100Info> seen;
        int count() const { return int(seen.size()); }
        V100Info info(int k) const { return seen.at(size_t(k)); }
        bool peer(int, int) { return true; }
    } cards;
    const char* visible = std::getenv("CUDA_VISIBLE_DEVICES");
    std::istringstream names(visible ? visible : "");
    for (std::string name; std::getline(names, name, ',');)
        for (int i = 1; i < argc; ++i) {
            char uuid[64];
            int gib, node;
            if (std::sscanf(argv[i], "%63[^,],%d,%d", uuid, &gib, &node) == 3 && (name == uuid || name == std::to_string(i - 1)))
                cards.seen.push_back({uuid, "Tesla V100-PCIE-" + std::to_string(gib) + "GB", 7, 0, node, size_t(gib) << 30});
        }
    try {
        checked_islands(visible, cards);
    } catch (const std::exception& e) {
        std::puts(e.what());
        return 1;
    }
    std::puts("taken");
}
"""

    @classmethod
    def setUpClass(cls):
        cxx = shutil.which("g++") or shutil.which("c++")
        if not cxx:
            raise unittest.SkipTest("no C++ compiler for the loader's side")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        here = Path(cls.tmp.name)
        (here / "loader.cpp").write_text(cls.LOADER, encoding="utf-8")
        model = [f"-DFNX_{m}={int(m == 'DS41')}" for m in ("27B", "35B", "NANO", "DS41")]      # (as the Makefile names it: MODEL_DEFS)
        built = subprocess.run([cxx, "-std=c++17", *model, "-DFNX_NCARD=8", f"-I{ROOT / 'src'}", "-o", str(here / "loader"), str(here / "loader.cpp")], capture_output=True,
                               text=True, timeout=300)
        if built.returncode:
            raise AssertionError(f"the loader's side does not build: {built.stderr[:2000]}")
        cls.cfg = read_config(ROOT / "serve/sfnx-ds41-8card.json")

    def setUp(self):
        super().setUp()
        self.nvidia_smi("".join(f"echo '{i}, {uuid}'\n" for i, (uuid, _, _) in enumerate(self.BOX)))
        env = mock.patch.dict(os.environ, PATH=f"{self.tmp.name}:/usr/bin:/bin")
        env.start()
        self.addCleanup(env.stop)

    def nvidia_smi(self, script):
        tool = Path(self.tmp.name) / "nvidia-smi"
        tool.write_text("#!/bin/sh\n" + script, encoding="utf-8")
        tool.chmod(0o755)

    def loader(self, cfg):
        return subprocess.run([f"{self.tmp.name}/loader", *(",".join(map(str, card)) for card in self.BOX)], env=child_env(cfg), capture_output=True, text=True,
                              timeout=60).stdout.strip()

    def test_the_profile_passes_the_fp8_index_to_the_engine(self):
        index = "models/original Engram/model.safetensors.index.json"
        cfg = {**self.cfg, "env": {**self.cfg["env"], "FNX_DS41_ENGRAM": index}}
        self.assertEqual(child_env(cfg)["FNX_DS41_ENGRAM"], index)

    def test_the_loader_takes_the_cards_of_the_profile(self):
        self.assertEqual(self.loader(self.cfg), "taken")
        cards = child_env(self.cfg)["CUDA_VISIBLE_DEVICES"]
        self.assertEqual(cards.split(","), [self.BOX[i][0] for i in (0, 1, 2, 3, 6, 7, 4, 5)])
        # named by whoever starts the server, where the config names none; else the config's count
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES=cards):
            self.assertEqual(self.loader({k: v for k, v in self.cfg.items() if k not in ("gpu", "gpu_uuids")}), "taken")
        for theirs in ("0,1,2,3,4,5,6,7", ",".join(reversed(cards.split(",")))):
            with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES=theirs, CUDA_DEVICE_ORDER="FASTEST_FIRST"):
                env = child_env(self.cfg)
                self.assertEqual((env["CUDA_VISIBLE_DEVICES"], env["CUDA_DEVICE_ORDER"]), (cards, "PCI_BUS_ID"))

    def test_and_no_others(self):
        for change, why in (({"gpu_uuids": False}, "eight full GPU UUIDs"), ({"gpu": [0, 1, 2, 3, 6, 7, 4]}, "eight full GPU UUIDs"),
                            ({"gpu": [0, 1, 4, 5, 6, 7, 2, 3]}, "NUMA node"), ({"gpu": [0, 1, 2, 3, 6, 7, 4, 8]}, "memory size")):
            with self.subTest(change=change):
                self.assertIn(why, self.loader({**self.cfg, **change}))

    def test_a_card_without_a_uuid_ends_the_start(self):
        with self.assertRaisesRegex(ValueError, "no UUID for card 12, 13"):
            child_env({**self.cfg, "gpu": [0, 1, 2, 3, 6, 7, 12, 13]})
        with mock.patch("front.server.subprocess.run", side_effect=subprocess.TimeoutExpired("nvidia-smi", 60)) as asked:     # (a driver that hangs)
            with self.assertRaisesRegex(ValueError, "no UUID for card 0, 1, .* timed out after 60 seconds"):
                child_env(self.cfg)
        self.assertEqual(asked.call_args.kwargs["timeout"], 60)
        for script, path, why in (("echo 'the driver is gone' >&2; exit 9\n", None, "the driver is gone"), ("exit 9\n", None, "it ended with 9"),
                                  ("", "/nowhere", "No such file")):
            with self.subTest(why=why), mock.patch.dict(os.environ, PATH=path or os.environ["PATH"]):
                self.nvidia_smi(script)
                with self.assertRaisesRegex(SystemExit, "config \"gpu_uuids\".*" + why):
                    main(["--engine", "sfnx", "--config", str(ROOT / "serve/sfnx-ds41-8card.json"), "--port", "0"])


# ------------------------------------------------------------------------------------------------ prompts
class Prompts(Bounded):
    @classmethod
    def setUpClass(cls):
        cls.tok, cls.template = pack()
        cls.svc = Service(MockEngine(cls.tok, "ok", end_token=EOS), cls.tok, cls.template)
        with mock.patch.dict("os.environ", FNX_DS41_PROMPT_KEPT="1"):
            cls.kept = Service(MockEngine(cls.tok, "ok", end_token=EOS), cls.tok, cls.template)

    def convert(self, api, req):
        return openai_to_messages(req, minimal=DS41.minimal) if api == "openai" else \
            anthropic_to_messages(json.loads(json.dumps(req)), minimal=DS41.minimal)

    def ids(self, api, req):
        return self.svc.encode_prompt(*self.convert(api, req), store=False)

    def test_the_golden_prompts(self):
        """Each request through the front end (its converter, the profile's levels, the pack's template, the literal
        marks, the tokenizer) is the prompt and the ids the model's own template and encoder give the conversation."""
        cases = fixture("ds41_renders.json")["cases"]
        self.assertGreaterEqual(len(cases), 20)
        for name, case in cases.items():
            for svc in (self.svc, self.kept):       # the template, and front/ds41_prompt.py where it can
                with self.subTest(case=name, kept=svc is self.kept):
                    ids = svc.encode_prompt(*self.convert(case["api"], case["request"]), store=False)
                    self.assertEqual(self.tok.decode(ids), case["prompt"])
                    self.assertEqual(ids, case["ids"])

    def test_markup_inside_a_reasoning_is_text(self):
        """The ids are the model's own tokenizer's (the fixture), not this repository's marks compared with themselves: every
        marker the template wrote is a token, once each, and none of the reasoning's."""
        case = fixture("ds41_renders.json")["cases"]["markers_in_reasoning_are_text"]
        thought = case["request"]["messages"][2]["reasoning_content"]
        for tag in ("</think>", "<think>", "｜DSML｜", "<｜User｜>", "<｜Assistant｜>", EOS):
            self.assertIn(tag, thought)
        # what the template writes: two questions and a result, a reply's opening behind each, two replies' ends; the tools'
        # instructions have two <think>, two </think> and nine DSML marks of their own, the call eight
        self.assertEqual([case["ids"].count(i) for i in (128803, 128804, 1)], [3, 3, 2])
        self.assertEqual([case["ids"].count(i) for i in (128821, 128822, 128825)], [3 + 2, 2 + 2, 8 + 9])
        for svc in (self.svc, self.kept):
            self.assertEqual(svc.encode_prompt(*self.convert("openai", case["request"]), store=False), case["ids"])
        self.assertIsNotNone(self.kept.written(*self.convert("openai", case["request"])[:2], {}, False))   # (the kept writer's own)

    def test_the_golden_prompts_cover_the_brief(self):
        prompts = {k: c["prompt"] for k, c in fixture("ds41_renders.json")["cases"].items()}
        self.assertTrue(prompts["default_thinks"].endswith("<｜Assistant｜><think>"))
        self.assertTrue(prompts["thinking_off"].endswith("<｜Assistant｜></think>"))
        self.assertIn("## Tools", prompts["tools_offered"])
        self.assertIn(D_INVOKE + 'get_weather">', prompts["call_and_result"])
        self.assertIn("<tool_result>", prompts["call_and_result"])
        self.assertNotIn("Two and two.", prompts["earlier_reasoning_dropped"])          # dropped: no tools
        self.assertIn("Two calls.</think>", prompts["two_calls_results_reordered"])     # kept: tools declared
        self.assertIn("<tool_result>12 C</tool_result>\n\n<tool_result>written</tool_result>",
                      prompts["two_calls_results_reordered"])

    def test_the_levels_are_the_templates_budgets(self):
        """A client's level is the budget the template writes: minimal and low 50, medium and high 75, xhigh (and "max",
        which EFFORT folds into it) 100, none of them 75; "none" and its synonyms turn the thinking off."""
        for given, budget in ((None, "75"), ("minimal", "50"), ("low", "50"), ("medium", "75"), ("high", "75"), ("xhigh", "100"),
                              ("max", "100"), ("maximum", "100")):
            with self.subTest(given=given):
                prompt = self.tok.decode(self.ids("openai", {"messages": MSG, "reasoning_effort": given}))
                self.assertEqual(re.findall(r"Reasoning Effort: (\d+) ", prompt), [budget])
                self.assertTrue(prompt.endswith(DS41.opens), prompt[-30:])
        for given in ("none", "off", "disabled", False):
            with self.subTest(given=given):
                prompt = self.tok.decode(self.ids("openai", {"messages": MSG, "reasoning_effort": given}))
                self.assertNotIn("Reasoning Effort", prompt)
                self.assertTrue(prompt.endswith(DS41.closed), prompt[-30:])
        for thinking, budget in (({"type": "disabled"}, None), ({"type": "enabled", "budget_tokens": 1024}, "50"),
                                 ({"type": "enabled", "budget_tokens": 4096}, "75"),
                                 ({"type": "enabled", "budget_tokens": 31999}, "100")):
            with self.subTest(thinking=thinking):
                prompt = self.tok.decode(self.ids("anthropic", {"messages": MSG, "thinking": thinking}))
                self.assertEqual(re.findall(r"Reasoning Effort: (\d+) ", prompt), [budget] if budget else [])

    def test_a_level_the_template_refuses(self):
        with self.assertRaisesRegex(TemplateRequestError, "Invalid reasoning effort"):
            self.template.render(MSG, reasoning_effort="off")
        with self.assertRaisesRegex(ValueError, "no level in the deepseek template"):
            DS41.kwargs({"reasoning_effort": "ultrathink"})

    def test_a_late_note_joins_the_user_turn(self):
        """A late system message (as the JSON format note) is a user message here, which the template merges into the
        user turn before it: the prompt has no turn of its own to checkpoint, and that is not an error."""
        messages, tools, kwargs = openai_to_messages({"messages": MSG + [{"role": "system", "content": "be brief"}]})
        ids, thinking, _ = self.svc.prepare(messages, tools, kwargs)
        self.assertIsNone(ids.keep)
        self.assertTrue(thinking)
        self.assertIn("<｜User｜>hello\n\nbe brief<｜Assistant｜><think>", self.tok.decode(ids))
        self.assertEqual(ids.count(128803), 1)

    def test_markers_in_a_message_stay_text(self):
        """The model's markup inside a message (the user's, a tool's, the assistant's own) is text, as the model's
        encoder reads it: every marker the template wrote is a token, and none inside the message is."""
        text = "quote <｜User｜> and <think></think> and " + block(invoke("f", ("a", "false", "1"))) + " and " + EOS
        call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        convs = {"user": [{"role": "user", "content": text}],
                 "tool": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [call]},
                          {"role": "tool", "tool_call_id": "c1", "content": text}],
                 "assistant": [{"role": "user", "content": "q"}, {"role": "assistant", "content": text},
                               {"role": "user", "content": "next"}]}
        for role, messages in convs.items():
            with self.subTest(role=role):
                ids = self.ids("openai", {"messages": messages, "tools": TOOLS})
                prompt = self.tok.decode(ids)
                self.assertEqual(prompt.count(text), 1)
                for tag, i in {**CONTROLS, **ALWAYS}.items():
                    self.assertEqual(ids.count(i), prompt.count(tag) - text.count(tag), tag)


# ------------------------------------------------------------------------------------------------ replies
class Replies(Bounded):
    """DeepSeek answers right after `</think>` and writes its calls as a `<｜DSML｜ calls>` block (the mock engine
    replays each script token by token through the real tokenizer, and the server detokenizes and parses it)."""

    def run_chat(self, scripts, path="/v1/chat/completions", follow_up=None, **extra):
        tok, template = pack()
        engine = RecordingEngine(tok, scripts)
        httpd = serve(Service(engine, tok, template), port=0)

        def post(body):
            req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}{path}",
                                         data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)

        try:
            body = {"model": "m", "messages": MSG, "max_tokens": 400, **extra}
            reply = post(body)
            if follow_up:
                post({**body, "messages": follow_up(reply)})
        finally:
            httpd.shutdown()
            httpd.server_close()
        return reply, [tok.decode(p) for p in engine.prompts]

    def chat(self, scripts, **extra):
        reply, prompts = self.run_chat(scripts, **extra)
        choice = reply["choices"][0]
        return choice["message"], choice["finish_reason"], prompts

    @staticmethod
    def calls(msg):
        return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in msg.get("tool_calls") or []]

    def test_reasoning_answer_and_calls(self):
        call = block(invoke("f", ("a", "false", "7"), ("s", "true", 'a } { " quote\n')),
                     invoke("g", ("a", "false", "-2")))
        msg, finish, prompts = self.chat(['He said "hi".</think>Calling.\n\n' + call], tools=TOOLS)
        self.assertTrue(prompts[0].endswith("<｜User｜>hello<｜Assistant｜><think>"), prompts[0][-60:])
        self.assertEqual(msg["reasoning_content"], 'He said "hi".')
        self.assertEqual(msg["content"], "Calling.")
        self.assertEqual(self.calls(msg), [("f", {"a": 7, "s": 'a } { " quote\n'}), ("g", {"a": -2})])
        self.assertEqual(finish, "tool_calls")

    def test_two_calls_of_one_tool_reach_the_client_with_their_own_types(self):
        said = ["</think>" + block(invoke("f", ("s", "true", "3")), invoke("f", ("s", "false", "3")))]
        msg, _, _ = self.chat(said, tools=TOOLS)
        self.assertEqual(self.calls(msg), [("f", {"s": "3"}), ("f", {"s": 3})])
        reply, _ = self.run_chat(said, path="/v1/messages", tools=[{"name": "f", "input_schema": TOOLS[0]["function"]["parameters"]}])
        self.assertEqual([b["input"] for b in reply["content"] if b["type"] == "tool_use"], [{"s": "3"}, {"s": 3}])

    def test_an_answer_with_the_thinking_off(self):
        msg, finish, prompts = self.chat(["Just this."], reasoning_effort="none")
        self.assertTrue(prompts[0].endswith("<｜Assistant｜></think>"), prompts[0][-40:])
        self.assertEqual((msg["content"], msg.get("reasoning_content"), finish), ("Just this.", None, "stop"))

    def test_minimal_is_a_level_not_off(self):
        """DeepSeek's API takes it for low: the reply thinks, and its reasoning is told from the answer."""
        for path, asks in (("/v1/chat/completions", {"reasoning_effort": "minimal"}), ("/v1/messages", {"output_config": {"effort": "minimal"}}),
                           ("/v1/responses", {"reasoning": {"effort": "minimal"}, "input": "hello"})):
            with self.subTest(path=path):
                reply, prompts = self.run_chat(["hm</think>Just this."], path=path, **asks)
                self.assertIn("Reasoning Effort: 50 ", prompts[0])
                self.assertTrue(prompts[0].endswith("<｜Assistant｜><think>"), prompts[0][-40:])
                text = json.dumps(reply)
                self.assertIn('"hm"', text)
                self.assertIn('"Just this."', text)

    def test_a_forced_call_after_the_thinking(self):
        """The call opens where the thinking ended, after the template's two newlines."""
        msg, finish, prompts = self.chat(["hm</think>Sure", D_PARAM + 'a" string="false">1' + D_PARAM_END + "\n"
                                          + D_INVOKE_END + "\n" + D_CALLS_END], tools=TOOLS,
                                         tool_choice={"type": "function", "function": {"name": "f"}})
        self.assertTrue(prompts[1].endswith("hm</think>\n\n" + D_CALLS + "\n" + D_INVOKE + 'f">\n'), prompts[1][-80:])
        self.assertEqual((msg["reasoning_content"], msg["content"]), ("hm", None))
        self.assertEqual((self.calls(msg), finish), ([("f", {"a": 1})], "tool_calls"))

    def test_a_forced_call_with_the_thinking_off(self):
        msg, finish, prompts = self.chat([D_PARAM + 's" string="true">x' + D_PARAM_END + "\n" + D_INVOKE_END + "\n"
                                          + D_CALLS_END], tools=TOOLS, reasoning_effort="none",
                                         tool_choice={"type": "function", "function": {"name": "f"}})
        self.assertTrue(prompts[0].endswith("<｜Assistant｜></think>\n\n" + D_CALLS + "\n" + D_INVOKE + 'f">\n'),
                        prompts[0][-80:])
        self.assertEqual((self.calls(msg), finish), ([("f", {"s": "x"})], "tool_calls"))

    def test_a_required_call_names_its_tool(self):
        """"required" with two tools stops inside the name's quotes: the model names one."""
        msg, finish, prompts = self.chat(['g">\n' + D_PARAM + 'a" string="false">5' + D_PARAM_END + "\n" + D_INVOKE_END
                                          + "\n" + D_CALLS_END], tools=TOOLS, reasoning_effort="none",
                                         tool_choice="required")
        self.assertTrue(prompts[0].endswith(D_CALLS + "\n" + D_INVOKE), prompts[0][-60:])
        self.assertEqual((self.calls(msg), finish), ([("g", {"a": 5})], "tool_calls"))

    def test_the_budget_hands_the_tokens_over(self):
        self.assertTrue(Service(MockEngine(pack()[0], "a"), *pack()).hands_over)

    def test_the_budget_wraps_up_with_the_deepseek_close(self):
        msg, _, prompts = self.chat(["one two three four five six</think>late", "four"], reasoning_budget_tokens=3)
        self.assertTrue(prompts[1].endswith(DS41.wrap_up), prompts[1][-80:])
        self.assertEqual(msg["content"], "four")
        self.assertEqual(msg["reasoning_content"], "one two three" + DS41.wrap_up.removesuffix("</think>"))

    def test_default_answer_room_still_uses_a_quarter_for_long_replies(self):
        tok, _ = pack()
        thought = " one two three four" * 1200
        msg, finish, prompts = self.chat([thought, "Done."], max_tokens=4096)
        self.assertEqual((msg["content"], finish), ("Done.", "stop"))
        expected = tok.decode(tok.encode(thought)[:3072])
        self.assertEqual(prompts[1], prompts[0] + expected + DS41.wrap_up)

    def test_the_budget_then_a_forced_call(self):
        msg, finish, prompts = self.chat(["one two three four five six</think>late",
                                          'f">\n' + D_PARAM + 'a" string="false">2' + D_PARAM_END + "\n"
                                          + D_INVOKE_END + "\n" + D_CALLS_END],
                                         reasoning_budget_tokens=3, tools=TOOLS, tool_choice="required")
        self.assertTrue(prompts[1].endswith(DS41.wrap_up + "\n\n" + D_CALLS + "\n" + D_INVOKE), prompts[1][-80:])
        self.assertEqual((self.calls(msg), finish), ([("f", {"a": 2})], "tool_calls"))

    def test_a_call_cut_off_is_no_call(self):
        """#211: the output ends inside a call: no tool_calls, and nothing of its markup in the answer."""
        msg, finish, _ = self.chat(["t</think>Ok." + GAP_CALLS + "\n" + invoke("f", ("s", "true", "half"), end=False)
                                    + "\n" + D_PARAM + 's" string="true">more'], tools=TOOLS)
        self.assertEqual((msg["content"], msg.get("tool_calls"), finish), ("Ok.", None, "stop"))

    def test_an_anthropic_reply(self):
        reply, _ = self.run_chat(["plan</think>Calling." + GAP_CALLS + "\n" + invoke("f", ("a", "false", "3"))
                                  + "\n" + D_CALLS_END], path="/v1/messages",
                                 tools=[{"name": "f", "input_schema": TOOLS[0]["function"]["parameters"]}])
        self.assertEqual([b["type"] for b in reply["content"]], ["thinking", "text", "tool_use"])
        self.assertEqual((reply["content"][2]["name"], reply["content"][2]["input"]), ("f", {"a": 3}))
        self.assertEqual(reply["stop_reason"], "tool_use")

    def test_prompt_examples_in_thinking_keep_the_real_calls(self):
        thought = ('Compare the prompt suffix `<｜Assistant｜></think>`, the bare `</think>`, '
                   'and the code `prefix + "</think>"`. Now call the tools.')
        call = block(invoke("f", ("s", "true", "sample text")), invoke("f", ("a", "false", "2")))
        said = [thought + "</think>\n\n" + call]
        want = [{"s": "sample text"}, {"a": 2}]
        msg, finish, _ = self.chat(said, tools=TOOLS)
        self.assertEqual((msg["reasoning_content"], msg["content"], finish), (thought, None, "tool_calls"))
        self.assertEqual(self.calls(msg), [("f", arg) for arg in want])
        reply, _ = self.run_chat(said, path="/v1/messages",
                                 tools=[{"name": "f", "input_schema": TOOLS[0]["function"]["parameters"]}])
        self.assertEqual(reply["stop_reason"], "tool_use")
        self.assertEqual([b["type"] for b in reply["content"]], ["thinking", "tool_use", "tool_use"])
        self.assertEqual(reply["content"][0]["thinking"], thought)
        self.assertEqual([b["input"] for b in reply["content"][1:]], want)

    def test_second_end_recovers_fenced_thinking_on_anthropic_replay(self):
        thought = 'An example:\n```jinja\nclose = "'
        spill = '"\n```\nNow I should read the sample.'
        call = block(invoke("f", ("s", "true", "sample.txt")))
        said = thought + "</think>" + spill + "</think>\n\n" + call + "\nAfter the call."

        def follow_up(reply):
            blocks = reply["content"]
            self.assertEqual([b["type"] for b in blocks], ["thinking", "text", "tool_use", "text"])
            self.assertEqual((blocks[0]["thinking"], blocks[1]["text"], blocks[3]["text"]),
                             (thought, spill, "After the call."))
            self.assertEqual((blocks[2]["name"], blocks[2]["input"], reply["stop_reason"]),
                             ("f", {"s": "sample.txt"}, "tool_use"))
            return [*MSG, {"role": "assistant", "content": blocks}, {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": blocks[2]["id"], "content": "sample text"}]}]

        _, prompts = self.run_chat([said, "Done thinking.</think>Done."], path="/v1/messages", follow_up=follow_up,
                                  tools=[{"name": "f", "input_schema": TOOLS[0]["function"]["parameters"]}])
        self.assertIn(thought + "</think>" + spill + "</think>After the call.", prompts[1])

    def test_logs_request_id_once_for_visible_trailing_dsml(self):
        said = "Plan.</think>\n\n" + block(invoke("undeclared"))
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            msg, finish, _ = self.chat([said], tools=TOOLS)
            self.chat(["Plan.</think>```\n" + block(invoke("f")) + "\n```"], tools=TOOLS)
        self.assertEqual((msg["content"], finish), (block(invoke("undeclared")), "stop"))
        self.assertEqual(len(re.findall(r"request=[0-9a-f]{12}: answer ended with unparsed DSML tool tags", log.getvalue())), 1)


# ------------------------------------------------------------------------------------------------ the parser
PTOOLS = [{"name": "f", "parameters": {"type": "object", "properties": {"a": {"type": "integer"},
                                                                         "s": {"type": "string"}}}},
          {"name": "g"}, {"name": "ns::h"}]


def feed(text, cuts=None, **kw):
    """Parse `text` cut at `cuts` (None: whole; the answer alone unless thinking=True): (parser, events, feeds).
    Fails when the parser took more passes than its bound (each pass consumes text, or leads straight to one that does:
    two a character, and two a feed for the passes that wait) or held more than any tag and header need."""
    kw.setdefault("tools", PTOOLS)
    kw.setdefault("stream_tools", True)
    kw.setdefault("thinking", False)
    p = DsmlOutputParser(**kw)
    bounds = [0, *(cuts or ()), len(text)]
    out, feeds = [], 0
    for a, b in zip(bounds, bounds[1:]):
        if b > a:
            out += p.feed(text[a:b])
            feeds += 1
            if len(p.buf) > 400:
                raise AssertionError(f"the parser holds {len(p.buf)} characters: {p.buf[:60]!r}")
    out += p.finish()
    if p.steps > 2 * len(text) + 2 * feeds + 8:
        raise AssertionError(f"{p.steps} passes for {len(text)} characters in {feeds} feeds")
    return p, out, feeds


def summary(events):
    """Reasoning and content joined, the calls as (name, arguments), and each announced call's streamed JSON, parsed
    when it is whole (left a str when it is not: a call left unfinished)."""
    r = "".join(e.text for e in events if e.kind == "reasoning")
    c = "".join(e.text for e in events if e.kind == "content")
    calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
    streamed = {}
    for e in events:
        if e.kind == "tool_start":
            streamed[e.call.id] = ""
        elif e.kind == "tool_args":
            streamed[e.call.id] += e.text
    parsed = []
    for s in streamed.values():
        try:
            parsed.append(json.loads(s))
        except ValueError:
            parsed.append(s)
    return r, c, calls, parsed


class Parser(Bounded):
    def read(self, text, **kw):
        p, ev, _ = feed(text, **kw)
        return p, summary(ev)

    def test_string_true_and_false(self):
        text = "plan</think>Answer." + GAP_CALLS + "\n" + invoke("f", ("s", "true", "5"), ("a", "false", '{"n": [1]}')) \
            + "\n" + D_CALLS_END
        p, (r, c, calls, streamed) = self.read(text, thinking=True)
        self.assertEqual((r, c), ("plan", "Answer."))
        self.assertEqual(calls, [("f", {"s": "5", "a": {"n": [1]}})])        # "5" raw: string="true" reads no JSON
        self.assertEqual((streamed, p.unread), ([{"s": "5", "a": {"n": [1]}}], 0))

    def test_json_values_of_every_kind(self):
        values = {"o": '{"k": [true, null, 1.5e3]}', "l": '[1, "2"]', "t": "true", "n": "null", "x": "-0.25",
                  "q": '"quoted"', "bad": "not json {", "ws": " 7\n"}
        _, (_, c, calls, streamed) = self.read(block(invoke("g", *[(k, "false", v) for k, v in values.items()])))
        want = {"o": {"k": [True, None, 1500.0]}, "l": [1, "2"], "t": True, "n": None, "x": -0.25, "q": "quoted",
                "bad": "not json {", "ws": 7}
        self.assertEqual((c, calls, streamed), ("", [("g", want)], [want]))

    def test_raw_strings_are_kept_as_written(self):
        value = ' lead\n\t"quotes" \\back\\slash\\ </tag> { } [ ] 日本 🙂\n\n'
        _, (_, _, calls, streamed) = self.read(block(invoke("f", ("s", "true", value))))
        self.assertEqual((calls, streamed), ([("f", {"s": value})], [{"s": value}]))

    def test_a_tag_without_string_goes_by_the_schema(self):
        text = D_CALLS + D_INVOKE + 'f">' + D_PARAM + 'a">17' + D_PARAM_END + D_PARAM + 's">5' + D_PARAM_END \
            + D_PARAM + 'z">[1]' + D_PARAM_END + D_INVOKE_END + D_CALLS_END
        _, (_, _, calls, streamed) = self.read(text)
        self.assertEqual((calls, streamed), ([("f", {"a": 17, "s": "5", "z": [1]})], [{"a": 17, "s": "5", "z": [1]}]))

    def test_several_calls_and_blocks(self):
        text = "x" + GAP_CALLS + "\n" + invoke("f", ("a", "false", "1")) + "\n" + invoke("g") + "\n" + D_CALLS_END \
            + "\n\nbetween\n\n" + block(invoke("ns::h", ("q", "true", "")))
        _, (r, c, calls, streamed) = self.read(text)
        self.assertEqual((r, c), ("", "xbetween"))
        self.assertEqual(calls, [("f", {"a": 1}), ("g", {}), ("ns::h", {"q": ""})])
        self.assertEqual(streamed, [{"a": 1}, {}, {"q": ""}])

    def test_the_same_tool_twice_with_a_text_and_a_number(self):
        """What a value is, its own tag says, and nothing of that is left when the next call begins: in either order, wherever the stream is cut."""
        for one, other in (("true", "false"), ("false", "true")):
            text = "x" + GAP_CALLS + "\n" + invoke("f", ("s", one, "3")) + "\n" + invoke("f", ("s", other, "3")) + "\n" + D_CALLS_END
            want = [{"s": "3" if how == "true" else 3} for how in (one, other)]
            for cut in (None, *range(1, len(text))):
                _, (_, c, calls, streamed) = self.read(text, cuts=cut and [cut])
                self.assertEqual((c, calls, streamed), ("x", [("f", w) for w in want], want), (one, cut))

    def test_a_value_may_hold_the_end_tag(self):
        """As #210 for the XML form: a value ends at the end tag that the next parameter or the invoke's end follows."""
        value = 'D_PARAM_END = "' + D_PARAM_END + '"\n' + D_PARAM_END + " then " + D_PARAM_END + D_PARAM_END
        _, (_, c, calls, streamed) = self.read(block(invoke("f", ("s", "true", value), ("a", "false", "2"))))
        self.assertEqual((c, calls, streamed), ("", [("f", {"s": value, "a": 2})], [{"s": value, "a": 2}]))
        _, (_, _, calls, _) = self.read(block(invoke("f", ("s", "true", "v" + D_PARAM_END))))
        self.assertEqual(calls, [("f", {"s": "v" + D_PARAM_END})])

    def test_the_end_of_the_invoke_or_the_block_closes_a_call(self):
        cases = (D_CALLS + invoke("f", ("a", "false", "1"), end=False) + "\n" + D_CALLS_END,   # the invoke's end left out
                 D_CALLS + invoke("f", ("a", "false", "1")))                                 # the block's end left out
        for text in cases:
            with self.subTest(text=text[-40:]):
                p, (_, c, calls, _) = self.read(text + "\n\nafter")
                self.assertEqual((c, calls, p.unread), ("after", [("f", {"a": 1})], 0))

    def test_a_call_while_thinking_ends_the_thinking(self):
        _, (r, c, calls, _) = self.read("plan\n\n" + block(invoke("f", ("a", "false", "1"))) + "\nafter", thinking=True)
        self.assertEqual((r, c, calls), ("plan\n\n", "after", [("f", {"a": 1})]))

    def test_a_block_in_the_thinking_that_calls_nothing_goes_back_to_it(self):
        for junk in (D_CALLS + " is the opener", D_CALLS + "\n" + D_INVOKE + 'bad name\n">', D_CALLS + D_CALLS_END,
                     D_CALLS + "\n" + invoke("undeclared")):
            with self.subTest(junk=junk[-20:]):
                text = "I could write " + junk + " here.</think>ok"
                _, (r, c, calls, _) = self.read(text, thinking=True)
                self.assertEqual((r, c, calls), ("I could write " + junk + " here.", "ok", []))

    def test_an_undeclared_tool_is_text_and_the_block_goes_on(self):
        other = invoke("nope", ("a", "false", "1"))
        p, (_, c, calls, streamed) = self.read(block(other, invoke("f", ("a", "false", "2"))))
        self.assertEqual(c, D_CALLS + "\n" + other)
        self.assertEqual((calls, streamed, p.unread), ([("f", {"a": 2})], [{"a": 2}], 1))
        p, (_, c, calls, _) = self.read(block(other))
        self.assertEqual((c, calls, p.unread), (block(other), [], 1))

    def test_no_tools_declared(self):
        text = block(invoke("f", ("a", "false", "1")))
        self.assertEqual(self.read(text, tools=None, declared_only=False)[1][2], [("f", {"a": 1})])
        p, (_, c, calls, _) = self.read(text, tools=None, declared_only=True)
        self.assertEqual((c, calls, p.unread), (text, [], 1))

    def test_markup_that_is_no_call_goes_back_as_text(self):
        cases = ((D_CALLS + D_CALLS_END, 1),                                        # a block with nothing in it
                 (D_CALLS + "\n  junk " + D_CALLS_END, 1),                          # junk where an invoke belongs
                 (D_CALLS + "\n" + D_INVOKE + "a name\nthat never closes", 1),      # a header with a line break
                 (D_CALLS + "\n" + D_INVOKE + 'f" x>' + D_INVOKE_END, 1),           # a header of another form
                 (D_CALLS + "\n" + D_INVOKE + "x" * 300 + '">', 1),                 # a name too long
                 (D_CALLS + "\n" + D_CALLS + "\n" + D_CALLS_END, 2))                # an opener where an invoke belongs
        for text, unread in cases:
            for stream in (False, True):
                with self.subTest(text=text[:60], stream=stream):
                    p, (r, c, calls, _) = self.read(text + "\nend", stream_tools=stream)
                    self.assertEqual((r, c, calls, p.unread), ("", text + "\nend", [], unread))

    def test_prose_where_a_parameter_belongs(self):
        """Unannounced, all of it is text; announced, the call stays unfinished (#211) and the prose is the answer.
        (Text after a parameter's end tag that no tag follows is part of its value, #210.)"""
        text = D_CALLS + "\n" + D_INVOKE + 'f">' + "\nprose, not a parameter"
        p, (_, c, calls, _) = self.read(text, stream_tools=False)
        self.assertEqual((c, calls, p.unread), (text, [], 1))
        p, (_, c, calls, streamed) = self.read(text)
        self.assertEqual((c, calls, streamed, p.unread), ("prose, not a parameter", [], ["{"], 1))

    def test_a_cut_call_stays_unfinished(self):
        head = "t</think>" + D_CALLS + "\n" + invoke("f", end=False)
        for tail in ("", "\n" + D_PARAM + 's" string="true">half a val', "\n" + D_PARAM + 's" str',
                     "\n" + D_PARAM + 'a" string="false">12' + D_PARAM_END):
            with self.subTest(tail=tail):
                p, ev, _ = feed(head + tail, thinking=True)
                r, c, calls, streamed = summary(ev)
                self.assertEqual((r, c, calls, p.unread), ("t", "", [], 0))
                self.assertEqual([e.kind for e in ev].count("tool_start"), 1)
                self.assertIsInstance(streamed[0], str)                 # its JSON never closes
                p, ev, _ = feed(head + tail, thinking=True, stream_tools=False)
                self.assertEqual(summary(ev)[1], (head + tail).removeprefix("t</think>"))

    def test_markup_in_code_is_text(self):
        call = block(invoke("f", ("a", "false", "1")))
        for text in ("example:\n```\n" + call + "\n```\ndone", "inline `" + D_CALLS + "` here"):
            with self.subTest(text=text[:20]):
                p, (_, c, calls, _) = self.read("t</think>" + text, thinking=True)
                self.assertEqual((c, calls, p.unread), (text, [], 0))
        p, (r, _, calls, _) = self.read("in code `" + call + "` still thinking</think>ok", thinking=True)
        self.assertEqual((r, calls), ("in code `" + call + "` still thinking", []))

    def test_newlines_around_a_block_are_the_templates(self):
        _, (_, c, calls, _) = self.read("A\n\n\n" + block(invoke("g")) + "\n\nB\n\n")
        self.assertEqual((c, len(calls)), ("AB\n\n", 1))
        _, (_, c, _, _) = self.read("A\n\nB" + D_CALLS[:5])
        self.assertEqual(c, "A\n\nB" + D_CALLS[:5])

    def test_thinking_end_in_inline_examples_is_chunk_independent(self):
        for text, want in (
            ('`"</think>"`</think>Plain answer.', ('`"</think>"`', 'Plain answer.')),
            ('`</think>`', ('`</think>`', '')),
            ('`</think>', ('`', '')),
            ('`unclosed</think>Plain answer.', ('`unclosed', 'Plain answer.')),
            ('`unclosed</think>```\nanswer\n```', ('`unclosed', '```\nanswer\n```')),
            ('```\n</think>Plain answer.', ('```\n', 'Plain answer.')),
            ('Think.</think>Keep `</think>` verbatim.', ('Think.', 'Keep `</think>` verbatim.')),
        ):
            with self.subTest(text=text):
                for cuts in (None, list(range(1, len(text))), *([i] for i in range(1, len(text)))):
                    self.assertEqual(self.read(text, cuts=cuts, thinking=True)[1], (*want, [], []))

    def test_second_thinking_end_recovers_tools_at_every_cut(self):
        call = block(invoke("g", ("s", "true", "sample")))
        cases = (
            ('Compare `<｜Assistant｜></think>` before reading.', "", False),
            ('Compare a fence:\n```jinja\nclose = "</think>', '"\n```\nRead the sample.', True),
        )
        for thought, spill, recovered in cases:
            text = thought + spill + "</think>\n\n" + call
            for cuts in (None, list(range(1, len(text))), *([i] for i in range(1, len(text)))):
                p, events, _ = feed(text, cuts=cuts, thinking=True)
                want = {"s": "sample"}
                self.assertEqual(summary(events), (thought.removesuffix("</think>"), spill, [("g", want)], [want]))
                self.assertFalse(p.unparsed_tool_tail())
                self.assertEqual(next(e for e in events if e.kind == "tool_call").thinking_prefix is not None, recovered)

    def test_fenced_tool_example_without_second_end_stays_text(self):
        answer = "Example:\n```\n" + block(invoke("f")) + "\n```"
        text = "Think.</think>" + answer
        for cuts in (None, list(range(1, len(text))), *([i] for i in range(1, len(text)))):
            p, events, _ = feed(text, cuts=cuts, thinking=True)
            self.assertEqual(summary(events), ("Think.", answer, [], []))
            self.assertFalse(p.unparsed_tool_tail())

    def test_forced_call_openers(self):
        self.assertIsNone(forced_call_dsml("auto", PTOOLS))
        self.assertIsNone(forced_call_dsml("none", PTOOLS))
        named = "\n\n" + D_CALLS + "\n" + D_INVOKE + 'f">\n'
        self.assertEqual(forced_call_dsml({"type": "function", "function": {"name": "f"}}, PTOOLS), named)
        self.assertEqual(forced_call_dsml({"type": "tool", "name": "f"}, PTOOLS), named)
        self.assertEqual(forced_call_dsml({"type": "any"}, PTOOLS), "\n\n" + D_CALLS + "\n" + D_INVOKE)
        self.assertEqual(forced_call_dsml("required", [{"name": "f"}]), named)
        self.assertIsNone(forced_call_dsml({"type": "function", "function": {"name": "zz"}}, PTOOLS))
        self.assertIsNone(forced_call_dsml("required", None))
        self.assertIsNone(forced_call_dsml({"type": "tool", "name": 'f" x'}, [{"name": 'f" x'}]))

    def test_a_forced_reply(self):
        """server.run's shape with the thinking off: the opener goes to the parser before the model's text."""
        for opener, model, want in (
                (forced_call_dsml("required", [{"name": "f"}]), D_PARAM + 'a" string="false">3' + D_PARAM_END + "\n"
                 + D_INVOKE_END + "\n" + D_CALLS_END, [("f", {"a": 3})]),
                (forced_call_dsml("required", PTOOLS), 'g">\n' + D_INVOKE_END + "\n" + D_CALLS_END, [("g", {})])):
            with self.subTest(want=want):
                p, ev, _ = feed(opener + model, cuts=[len(opener)])
                self.assertEqual(summary(ev)[1:3], ("", want))
        p, ev, _ = feed(forced_call_dsml("required", PTOOLS) + "I will not call.")
        self.assertEqual((summary(ev)[2], p.unread), ([], 1))

    def test_every_cut_of_short_replies(self):
        """Every reply below, cut at every one and every two places, one character at a time and in random pieces,
        reads as it does whole - no markup leaks into the text, no call is lost or changed, the streamed arguments are
        the same - and every read is bounded (feed() checks its passes and what it holds)."""
        replies = [
            ("t</think>A." + GAP_CALLS + "\n" + invoke("f", ("s", "true", "v"), ("a", "false", "2")) + "\n"
             + D_CALLS_END, True),
            ("x" + GAP_CALLS + invoke("f", ("s", "true", "a" + D_PARAM_END + "b")) + D_CALLS_END + "\nz", False),
            (D_CALLS + "xy" + D_CALLS_END + "tail", False),
            (D_CALLS + invoke("nope") + invoke("g") + D_CALLS_END, False),
            ("t</think>" + D_CALLS + invoke("f", ("s", "true", "half"), end=False), True),
            ("I " + D_CALLS + " x.</think>ok", True),
            ("`" + D_CALLS + "`\n```\n" + D_CALLS + "\n```", False),
            ("\n\n" + D_CALLS + "\n" + D_INVOKE + 'f">\n' + D_PARAM + 'a" string="false">[1]' + D_PARAM_END
             + D_CALLS_END, False),
            ("p\n" + block(invoke("g")) + "</think>", True),
            (D_CALLS + D_INVOKE + 'g"\n>' + D_INVOKE_END, False),
        ]
        rnd = random.Random(20261219)
        for text, thinking in replies:
            n = len(text)
            cuts = [[k] for k in range(1, n)] + [list(c) for c in itertools.combinations(range(1, n), 2)]
            cuts.append(list(range(1, n)))
            cuts += [sorted(rnd.sample(range(1, n), min(n - 1, rnd.randint(2, 40)))) for _ in range(60)]
            for stream in (True, False):
                whole = summary(feed(text, thinking=thinking, stream_tools=stream)[1])
                for cut in cuts:
                    got = summary(feed(text, cuts=cut, thinking=thinking, stream_tools=stream)[1])
                    if got != whole:
                        self.fail(f"{text!r} cut at {cut} (stream_tools={stream}) read {got}, whole {whole}")

    def test_long_and_hostile_input_stays_bounded(self):
        """Linear however it is cut: a long value one character at a time, and runs of openers and partial tags."""
        value = "".join("ab \n<>\"{}\\é日"[k * 7 % 12] for k in range(6000))
        text = block(invoke("f", ("s", "true", value)))
        _, ev, _ = feed(text, cuts=list(range(1, len(text))))
        self.assertEqual(summary(ev)[2:], ([("f", {"s": value})], [{"s": value}]))
        for hostile in (D_CALLS * 300, ("<" + "｜DSML｜") * 500, (D_CALLS + D_INVOKE) * 200, "<" * 3000,
                        D_CALLS + "\n" + D_INVOKE + 'f">\n' + (D_PARAM + 's">') * 300):
            for thinking in (True, False):
                with self.subTest(hostile=hostile[:30], thinking=thinking):
                    _, ev, _ = feed(hostile, cuts=list(range(7, len(hostile), 7)), thinking=thinking, stream_tools=False)
                    r, c, calls, _ = summary(ev)
                    self.assertEqual((r + c, calls), (hostile, []))
        text = block(invoke("f", ("s", "true", D_PARAM_END * 300)))     # end tags all the way: each one's follower
        _, ev, _ = feed(text, cuts=list(range(5, len(text), 5)))        # decides, a few characters later
        self.assertEqual(summary(ev)[2], [("f", {"s": D_PARAM_END * 300})])

    def test_a_stuck_state_raises_instead_of_spinning(self):
        p = DsmlOutputParser(thinking=False)
        p._content = lambda out: True                    # a pass that consumes nothing, for ever
        with self.assertRaisesRegex(RuntimeError, "no progress"):
            p.feed("abc")
        self.assertLessEqual(p.steps, 4 * 3 + 16)


if __name__ == "__main__":
    unittest.main()
