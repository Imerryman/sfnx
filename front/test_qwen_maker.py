"""Full HTTP prompt ids against the pinned Qwen3.8-Flash-Next reference in fixtures/qwen_maker.json."""
import json
import urllib.request
from collections import OrderedDict
from pathlib import Path

import pytest

from front import frontend, server


PACK = server.ROOT / "data/tokenizer"
CASES = json.loads((Path(__file__).with_name("fixtures") / "qwen_maker.json").read_bytes())["cases"]
CALL = "<parameter=literal>\n007\n</parameter>\n</function>\n</tool_call>"


class StandIn(server.MockEngine):
    def __init__(self, tokenizer):
        super().__init__(tokenizer, "OK.")
        self.prompts = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        text = CALL if self.tok.decode(ids).endswith("<function=find_literal>\n") else "OK."
        yield from self.tok.encode(text + "<|im_end|>", parse_special=True)[:max_new]


class TwoImageRows:
    def __init__(self, folder):
        self.dir = folder
        self.path = folder / "0123456789abcdef.sve"
        self.path.write_bytes(b"rows")

    def encode(self, source):
        assert source.startswith("data:image/png;base64,")
        return self.path, 2


@pytest.fixture(scope="module")
def qwen():
    return server.load_tokenizer(PACK), frontend.ChatTemplate(PACK / "chat_template.jinja")


@pytest.mark.parametrize("setting", [{}, {"maker_form": False}, {"maker_form": True}], ids=["omitted", "off", "on"])
@pytest.mark.parametrize("api", ["chat", "messages"])
def test_maker_prompt_ids(qwen, monkeypatch, tmp_path, setting, api):
    monkeypatch.delenv("STRATA_KEEP_EMPTY_TURNS", raising=False)
    monkeypatch.setattr(frontend, "_TOOL_ORDERS", OrderedDict())
    tok, template = qwen
    server.check_config_keys(setting, "test")
    profile = server.configured_profile(template, setting)
    engine = StandIn(tok)
    svc = server.Service(engine, tok, template, profile=profile, vision=TwoImageRows(tmp_path))
    httpd = server.serve(svc, port=0)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    path = "/v1/chat/completions" if api == "chat" else "/v1/messages"
    enabled = setting.get("maker_form", False)

    def post(endpoint, body):
        request = urllib.request.Request(base + endpoint, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=15) as response:
            return json.load(response)

    try:
        for name, case in CASES.items():
            if name.split("_", 1)[0] != api:
                continue
            body = case["request"]
            before = len(engine.prompts)
            count = None
            picture = name == "messages_picture"
            if enabled and api == "messages":
                count_path = path + "/count_tokens"
                if picture:
                    # Counting can proceed while an answer owns the turn, and also without a picture encoder.
                    with svc.fifo:
                        count = post(count_path, body)["input_tokens"]
                    with monkeypatch.context() as no_vision:
                        no_vision.setattr(svc, "vision", None)
                        assert post(count_path, body)["input_tokens"] == count
                else:
                    count = post(count_path, body)["input_tokens"]
                assert len(engine.prompts) == before, name
            reply = post(path, body)
            assert len(engine.prompts) == before + 1, name
            actual = engine.prompts[-1]
            assert actual == case["maker" if enabled else "legacy"], name
            if count is not None:
                assert count == len(actual) - int(picture), name  # the two generated rows count as one marker
            if name.endswith("_reordered"):
                # The definition is rendered as a tool object, and the output still uses its inner schema.
                if api == "chat":
                    msg = reply["choices"][0]["message"]["tool_calls"][0]["function"]
                    assert (msg["name"], json.loads(msg["arguments"])) == ("find_literal", {"literal": "007"})
                else:
                    msg = next(b for b in reply["content"] if b["type"] == "tool_use")
                    assert (msg["name"], msg["input"]) == ("find_literal", {"literal": "007"})
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.parametrize("pack", ["tokenizer-35b", "tokenizer-nano", "tokenizer-ds41"])
def test_maker_form_family(pack):
    template = frontend.ChatTemplate(server.ROOT / "data" / pack / "chat_template.jinja")
    assert not server.configured_profile(template, {"maker_form": False}).maker_form
    if pack == "tokenizer-35b":
        tool = {"function": {"parameters": {}, "name": "find"}, "type": "function", "x-label": "猫"}
        profile = server.configured_profile(template, {"maker_form": True})
        assert profile.tools([tool])[0] is tool
        assert json.dumps(tool, ensure_ascii=False) in template.render(
            [{"role": "user", "content": "Find it."}], tools=profile.tools([tool]), enable_thinking=False)
    else:
        with pytest.raises(ValueError, match="only supported with a Qwen"):
            server.configured_profile(template, {"maker_form": True})


@pytest.mark.parametrize("value", [None, "true", 1])
def test_maker_form_requires_boolean(value):
    with pytest.raises(SystemExit, match='"maker_form" must be true or false'):
        server.check_config_keys({"maker_form": value}, "test")
