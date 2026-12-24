"""front/test_ids_prompt_ds41.py - tools/ids_prompt.py --ds41: the prompt record it writes for a DeepSeek-V4.1 chat,
against what the model's own template and encoder give the same conversation (front/fixtures/ds41_renders.json, made by
tools/ds41_goldens.py) - so it checks the tool's own path (its converter, the DS41 levels, the pack's template and
tokenizer, the record's bytes) instead of the front end against itself.  Its plain form (token ids given to it) is
checked here too, since a ds41 prompt can come from either.

    python -m pytest -q front/test_ids_prompt_ds41.py
"""
from __future__ import annotations

import importlib.util
import io
import json
import contextlib
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_tool():
    """tools/ids_prompt.py as a module (it is a script, not a package)."""
    spec = importlib.util.spec_from_file_location("fnx_ids_prompt", ROOT / "tools/ids_prompt.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


IDS = load_tool()
FIXTURES = json.loads((ROOT / "front/fixtures/ds41_renders.json").read_text(encoding="utf-8"))["cases"]
TEXTS = json.loads((ROOT / "front/fixtures/ds41_tokens.json").read_text(encoding="utf-8"))["groups"]


def run(argv, stdin=None):
    """ids_prompt.py's main() with these arguments: (exit code, what it printed, what it raised on).  `stdin` stands
    in for the pipe.  A refusal is a SystemExit naming why; argparse's usage error (a SystemExit with no code) is
    caught here as the CLI error it is, so the test sees its exit and its message instead of an exception."""
    out, err = io.StringIO(), io.StringIO()
    real, sys.stdin = sys.stdin, io.StringIO(stdin or "")
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = IDS.main(argv)
            except SystemExit as e:
                code = 2 if e.code is None else e.code
                if isinstance(e.code, str):
                    err.write(e.code + "\n")
    finally:
        sys.stdin = real
    return code, out.getvalue(), err.getvalue()


def read_prompt(path):
    """The ids of a prompt record, as fnx_run reads it: the name, type 1, the count, then each id as an f32."""
    raw = Path(path).read_bytes()
    (n,) = struct.unpack_from("<I", raw)
    name, typ, count = raw[4:4 + n], *struct.unpack_from("<IQ", raw, 4 + n)
    assert (name, typ) == (b"tokens", 1), (name, typ)
    return [int(f) for f in struct.unpack_from(f"<{count}f", raw, 16 + n)]


class Ds41(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="sfnx-ids-ds41-")
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "p.bin"
        self.src = Path(self.tmp.name) / "req.json"

    def tool(self, request, effort=None, api=None):
        """The ids ids_prompt.py --ds41 writes for `request` (handed over as a file, the way the CLI takes it)."""
        self.src.write_text(json.dumps(request), encoding="utf-8")
        code, printed, err = run([str(self.out), "--ds41", str(self.src)]
                                 + (["--api", api] if api else [])
                                 + (["--effort", effort] if effort else []))
        self.assertEqual((code, err), (0, ""))
        ids = read_prompt(self.out)
        self.assertEqual(printed.strip(), f"{len(ids)} tokens -> {self.out}")
        return ids

    def refuses(self, argv, why=None):
        """These arguments stop the tool with a message naming `why`, and it writes no record."""
        code, printed, err = run([str(self.out)] + argv)
        self.assertNotEqual(code, 0, printed)
        if why:
            self.assertIn(why, printed + err)
        self.assertFalse(self.out.exists())


class ThePrompt(Ds41):
    def test_a_short_chat_is_the_official_prompt(self):
        """One short chat: the record's ids are the model's tokenizer's ids for the prompt its own template renders -
        BOS, both turn tokens, and the thinking open."""
        case = FIXTURES["default_thinks"]
        ids = self.tool(case["request"])
        self.assertEqual(ids, case["ids"])
        self.assertGreater(len(ids), 20)
        self.assertEqual(ids[0], 0)                                     # <｜begin▁of▁sentence｜>
        for tok_id, what in ((128799, "<｜System｜>"), (128803, "<｜User｜>"), (128804, "<｜Assistant｜>"),
                             (128821, "<think>")):
            with self.subTest(token=what):
                self.assertIn(tok_id, ids)

    def test_every_golden_render(self):
        """Every request of the fixture - each level, thinking off (both spellings), tools with and without a system
        prompt, a call and its result, reasoning dropped, markers quoted inside a message, and the two Anthropic ones
        with --api anthropic - gives the official ids."""
        self.assertGreaterEqual(len(FIXTURES), 20)
        for name, case in FIXTURES.items():
            with self.subTest(case=name):
                ids = self.tool(case["request"], api="anthropic" if case["api"] == "anthropic" else None)
                self.assertEqual(ids, case["ids"])

    def test_effort_is_the_level_a_client_sends(self):
        """--effort picks the level, and wins over the request's own reasoning_effort or Anthropic budget: none closes
        the thinking (the template's `</think>` after the assistant token), low writes its 50 budget, xhigh its 100."""
        base = FIXTURES["default_thinks"]["request"]
        for effort, want in (("none", "thinking_off"), ("minimal", "level_low"), ("low", "level_low"), ("xhigh", "level_xhigh")):
            with self.subTest(effort=effort):
                self.assertEqual(self.tool(base, effort=effort), FIXTURES[want]["ids"])
                self.assertEqual(self.tool({"messages": base["messages"], "reasoning_effort": effort}), FIXTURES[want]["ids"])   # as HTTP reads it
        says_low = {"messages": base["messages"], "reasoning_effort": "low"}
        off = self.tool(base, effort="none")
        self.assertEqual(self.tool(says_low, effort="none"), off)
        self.assertIn(128822, off)                      # </think> after the assistant token: the thinking is off
        budget = {"system": "You are a careful assistant.", "messages": [{"role": "user", "content": "What is 2+2?"}],
                  "max_tokens": 64, "thinking": {"type": "enabled", "budget_tokens": 1024}}
        self.assertEqual(self.tool(budget, api="anthropic"), FIXTURES["anthropic_budget"]["ids"])
        minimal = {k: v for k, v in budget.items() if k != "thinking"}
        self.assertEqual(self.tool({**minimal, "output_config": {"effort": "minimal"}}, api="anthropic"), FIXTURES["anthropic_budget"]["ids"])
        self.assertEqual(self.tool(minimal, effort="minimal", api="anthropic"), FIXTURES["anthropic_budget"]["ids"])
        self.assertEqual(self.tool(budget, effort="none", api="anthropic"),
                         self.tool({**budget, "thinking": {"type": "disabled"}}, api="anthropic"))

    def test_plain_text_takes_no_template(self):
        """{"prompt": TEXT}: the text's own ids, no BOS and no turn tokens, as `llama-tokenize -p` gives them - which
        is what front/fixtures/ds41_tokens.json holds for each sample text."""
        items = [item for group in TEXTS.values() for item in group]
        self.assertGreater(len(items), 50)
        for item in items[:15]:
            with self.subTest(text=item["text"][:40]):
                ids = self.tool({"prompt": item["text"]})
                self.assertEqual(ids, item["ids"])
                self.assertNotIn(128803, ids)

    def test_a_request_it_refuses(self):
        """No messages and no prompt, a level the front end has none of, a request that is not JSON, --ds41 with a
        second positional argument: each stops with a message (the CLI's exit, not a traceback) and writes nothing."""
        for body, why in ((json.dumps({"hello": 1}), "needs"),
                          (json.dumps({"messages": [{"role": "user", "content": "hi"}],
                                       "reasoning_effort": "ultrathink"}), "ultrathink"),
                          ("{not json", "not JSON")):
            self.src.write_text(body, encoding="utf-8")
            with self.subTest(body=body[:30]):
                self.refuses(["--ds41", str(self.src)], why)
        self.refuses(["[1, 2]", "--ds41", str(self.src)], why="not from another argument")
        # {"prompt": TEXT} takes no template, so it has no converter to choose: --api there is a usage error.
        self.src.write_text(json.dumps({"prompt": "hi"}), encoding="utf-8")
        self.refuses(["--ds41", str(self.src), "--api", "anthropic"], why="--api")

    def test_arguments_it_does_not_take(self):
        """argparse's usage error: --effort or --api with the plain ids form, no ids at all, an --api that is neither
        openai nor anthropic."""
        for argv in (("-", "--effort", "low"), ("-", "--api", "anthropic"), ("--ds41", "-", "--api", "gemini"), ()):
            with self.subTest(argv=" ".join(argv) or "(none)"):
                self.refuses(list(argv))


class TheRecord(Ds41):
    def test_the_ids_form_is_unchanged(self):
        """The old form still: a JSON list of ids, one on the last line of a file's text, or the same through stdin."""
        ids = [1, 1784, 6233, 129279]
        for argv, stdin in (([json.dumps(ids)], None), (["-"], f"# a comment\n{json.dumps(ids)}\n")):
            with self.subTest(stdin=stdin is not None):
                code, printed, err = run([str(self.out)] + argv, stdin=stdin)
                self.assertEqual((code, err), (0, ""))
                self.assertEqual(printed.strip(), f"{len(ids)} tokens -> {self.out}")
                self.assertEqual(read_prompt(self.out), ids)

    def test_an_id_the_record_cannot_hold_is_refused(self):
        """The record holds each id as an f32: the pack's largest id survives it, one at or above 2^24 does not."""
        top = max(json.loads((ROOT / "data/tokenizer-ds41/vocab.json").read_text(encoding="utf-8")).values())
        self.assertLess(top, IDS.VOCAB_MAX)
        for ids, fits in (([0, top, 1], True), ([0, IDS.VOCAB_MAX], False), ([], False)):
            with self.subTest(top=max(ids, default=0)):
                if fits:
                    IDS.write_prompt(self.out, ids)
                    self.assertEqual(read_prompt(self.out), ids)
                else:
                    with self.assertRaises(SystemExit) as got:
                        IDS.write_prompt(self.out, ids)
                    self.assertIn("16777216", str(got.exception))

    def test_the_record_is_what_wp2_writes(self):
        """The record's bytes are the ones tools/ds41_ref_prompts.py writes for ref/ds41_*.bin (the same header and
        f32 ids), so a prompt made here reads like one made with the official tokenizer."""
        ids = [0, 128799, 3085, 128804, 128821]
        IDS.write_prompt(self.out, ids)
        self.assertEqual(self.out.read_bytes(),
                         struct.pack("<I6sIq", 6, b"tokens", 1, len(ids)) + struct.pack(f"<{len(ids)}f", *ids))


if __name__ == "__main__":
    unittest.main()
