"""DeepSeek's image blocks follow the final rendered order on all three APIs."""

import base64
import hashlib
from pathlib import Path

import pytest

from front.ds41_prompt import IMG
from front.frontend import ChatTemplate, anthropic_to_messages, openai_to_messages
from front.responses import input_messages
from front.server import MockEngine, Service, Vision, load_tokenizer, vision_env

PACK = Path(__file__).resolve().parents[1] / "data" / "tokenizer-ds41"
IMAGE_ID = 129264


def data_url(payload):
    return "data:image/png;base64," + base64.b64encode(payload).decode()


class Encoder:
    def __init__(self, directory):
        self.dir = directory

    def encode(self, source):
        raw = Vision.load(source)
        key = hashlib.sha256(raw).hexdigest()[:32]
        path = self.dir / f"{key}.sve"
        path.write_bytes(raw)
        return path, 4

    def encode_all(self, sources, cancel):
        return [self.encode(source) for source in sources]


@pytest.fixture
def service(tmp_path):
    tok = load_tokenizer(PACK)
    service = Service(MockEngine(tok, ["done"]), tok, ChatTemplate(PACK / "chat_template.jinja"),
                      vision=Encoder(tmp_path))
    yield service
    service.drop_embeddings()


def chat_image(data):
    return {"type": "image_url", "image_url": {"url": data_url(data)}}


def messages_image(data):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.b64encode(data).decode()}}


def responses_image(data):
    return {"type": "input_image", "image_url": data_url(data)}


@pytest.mark.parametrize("protocol", ["chat", "messages", "responses"])
def test_interleaved_images_and_keys(service, protocol):
    if protocol == "chat":
        blocks = [{"type": "text", "text": "one"}, chat_image(b"first"),
                  {"type": "text", "text": "two"}, chat_image(b"second")]
        messages, _, _ = openai_to_messages({"messages": [{"role": "user", "content": blocks}]})
    elif protocol == "messages":
        blocks = [{"type": "text", "text": "one"}, messages_image(b"first"),
                  {"type": "text", "text": "two"}, messages_image(b"second")]
        messages, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": blocks}]})
    else:
        blocks = [{"type": "input_text", "text": "one"}, responses_image(b"first"),
                  {"type": "input_text", "text": "two"}, responses_image(b"second")]
        messages = input_messages({"input": [{"role": "user", "content": blocks}]})

    def encode():
        ids, thinking, _ = service.prepare(messages, None, {"enable_thinking": False}, max_new=2)
        positions = [at for at, token in enumerate(ids) if token == IMAGE_ID]
        assert not thinking
        assert len(positions) == 8
        assert positions[3] + 1 < positions[4]
        return list(ids), service.embeddings.keys, service.embeddings.path.read_bytes()

    original, keys, data = encode()
    assert data == b"firstsecond"
    service.drop_embeddings()
    messages[0]["content"][-1]["source"] = data_url(b"another")
    changed, changed_keys, data = encode()
    assert changed == original
    assert keys[0] == changed_keys[0] and keys[1] != changed_keys[1]
    assert data == b"firstanother"


@pytest.mark.parametrize("protocol", ["chat", "messages", "responses"])
def test_tool_images_follow_call_order(service, protocol):
    calls = [{"id": call, "type": "function", "function": {"name": "read", "arguments": "{}"}}
             for call in ("a", "b")]
    if protocol == "chat":
        messages, _, _ = openai_to_messages({"messages": [
            {"role": "user", "content": "Read both"},
            {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "tool", "tool_call_id": "b", "content": [chat_image(b"B")]},
            {"role": "tool", "tool_call_id": "a", "content": [chat_image(b"A")]},
        ]})
    elif protocol == "messages":
        messages, _, _ = anthropic_to_messages({"messages": [
            {"role": "user", "content": "Read both"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": call, "name": "read", "input": {}}
                                               for call in ("a", "b")]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "b", "content": [messages_image(b"B")]},
                {"type": "tool_result", "tool_use_id": "a", "content": [messages_image(b"A")]},
            ]},
        ]})
    else:
        messages = input_messages({"input": [
            {"role": "user", "content": "Read both"},
            *[{"type": "function_call", "name": "read", "call_id": call, "arguments": "{}"} for call in ("a", "b")],
            {"type": "function_call_output", "call_id": "b", "output": [responses_image(b"B")]},
            {"type": "function_call_output", "call_id": "a", "output": [responses_image(b"A")]},
        ]})
    ids, thinking, _ = service.prepare(messages, None, {"enable_thinking": True}, max_new=2)
    assert thinking
    assert ids.count(IMAGE_ID) == 8
    assert service.embeddings.path.read_bytes() == b"AB"


@pytest.mark.parametrize("content", [IMG, [{"type": "text", "text": IMG}]])
def test_raw_marker_refused(service, content):
    with pytest.raises(ValueError, match="image content block"):
        service.prepare([{"role": "user", "content": content}], None, {}, max_new=2)


def test_gpu_worker_uses_reserved_card():
    order = [5, 0, 4, 1, 6, 7, 2, 3]
    ids = [f"GPU-{i}" for i in order]
    cfg = {"vision": {"gpu": True}, "gpu": order, "gpu_uuids": True}
    env = {"CUDA_VISIBLE_DEVICES": ",".join(ids)}
    with pytest.raises(ValueError, match="VISION_RESERVE"):
        vision_env(cfg, env, deepseek=True)
    env["FNX_DS41_VISION_RESERVE_MIB"] = "2560"
    assert vision_env(cfg, env, deepseek=True)["CUDA_VISIBLE_DEVICES"] == ids[2]
    cfg["vision"]["cuda_device"] = order[2]
    assert vision_env(cfg, env, deepseek=True)["CUDA_VISIBLE_DEVICES"] == ids[2]
    cfg["vision"]["cuda_device"] = order[0]
    with pytest.raises(ValueError, match="logical card 2"):
        vision_env(cfg, env, deepseek=True)
