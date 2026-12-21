# SPDX-License-Identifier: MIT
"""Parse and retain the pinned chat stream, with separate reasoning and visible channels."""

import json
import time
from typing import Any


def reject_constant(value):
    raise ValueError(f"invalid JSON numeric constant {value}")


def counts(usage, timings, cap):
    prompt = usage["prompt_tokens"]
    produced = usage["completion_tokens"]
    total = usage["total_tokens"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if type(cached) is not int or any(type(value) is not int for value in (prompt, produced, total)):
        raise ValueError("missing or invalid usage counts")
    if not (0 <= cached <= prompt and prompt > 0 and 0 < produced <= cap and total == prompt + produced):
        raise ValueError("usage counts violate request budget")
    if timings is not None and (
        timings["cache_n"],
        timings["prompt_n"],
        timings["predicted_n"],
    ) != (cached, prompt - cached, produced):
        raise ValueError("frontend timing and usage counts disagree")
    return cached


class Stream:
    def __init__(self, model, cap):
        self.model = model
        self.cap = cap
        self.event = []
        self.visible = []
        self.reasoning = []
        self.result: dict[str, Any] = dict(
            id=None,
            finish_reason=None,
            usage=None,
            cached_tokens=None,
            frontend_timings=None,
            first_visible_ns=None,
            last_visible_ns=None,
            done_ns=None,
        )

    def feed(self, line, now):
        if not line.endswith(b"\n"):
            raise ValueError("partial SSE line")
        line = line.removesuffix(b"\n").removesuffix(b"\r")
        if line.startswith(b":"):
            return
        if line:
            field, _, value = line.partition(b":")
            if field != b"data":
                raise ValueError("unexpected SSE field")
            self.event.append(value.removeprefix(b" "))
            return
        if not self.event:
            return
        data = b"\n".join(self.event)
        self.event.clear()
        result = self.result
        if result["done_ns"] is not None:
            raise ValueError("event after DONE")
        if data == b"[DONE]":
            result["done_ns"] = now
            return
        chunk = json.loads(data.decode("utf-8"), parse_constant=reject_constant)
        if not isinstance(chunk, dict) or "error" in chunk:
            raise ValueError(f"bad chat chunk: {chunk!r}"[:1024])
        rid = chunk["id"]
        if (
            chunk["model"] != self.model
            or not isinstance(rid, str)
            or not rid
            or result["id"] not in (None, rid)
        ):
            raise ValueError("wrong response model or mixed/missing request ID")
        result["id"] = rid
        choices = chunk["choices"]
        if not isinstance(choices, list) or len(choices) > 1 or (not choices and chunk.get("usage") is None):
            raise ValueError("expected one choice or a usage-only chunk")
        if choices:
            (choice,) = choices
            if choice["index"] != 0 or result["finish_reason"] is not None:
                raise ValueError("bad choice index or choice after finish")
            delta = choice["delta"]
            if not isinstance(delta, dict) or set(delta) - {
                "content",
                "reasoning_content",
                "role",
            }:
                raise ValueError("unexpected chat delta")
            for key, target in (
                ("content", self.visible),
                ("reasoning_content", self.reasoning),
            ):
                value = delta.get(key)
                if value is not None and not isinstance(value, str):
                    raise ValueError(f"non-string {key}")
                if value:
                    value.encode("utf-8")
                    target.append(value)
                    if key == "content":
                        if result["first_visible_ns"] is None:
                            result["first_visible_ns"] = now
                        result["last_visible_ns"] = now
            finish = choice.get("finish_reason")
            if finish is not None:
                result["finish_reason"] = finish
                if finish not in ("stop", "length"):
                    raise ValueError(f"unexpected finish reason {finish!r}")
        if chunk.get("usage") is not None:
            if result["usage"] is not None or result["finish_reason"] is None:
                raise ValueError("duplicate or premature usage")
            result["usage"] = chunk["usage"]
            result["frontend_timings"] = chunk.get("timings")
            result["cached_tokens"] = counts(chunk["usage"], chunk.get("timings"), self.cap)
            result["cap_reached"] = chunk["usage"]["completion_tokens"] == self.cap

    def finish(self):
        result = self.result
        if self.event or any(result[k] is None for k in ("id", "finish_reason", "usage", "done_ns")):
            raise ValueError("stream ended without a complete finish, usage and DONE")
        if result["frontend_timings"] is None:
            raise ValueError("stream lacks pinned frontend timings")


def seconds(end, start):
    return (end - start) / 1e9


def decode_rate(tokens, first, last):
    return (
        (tokens - 1) / seconds(last, first)
        if first is not None and last is not None and last > first and tokens > 1
        else None
    )


def capture(response, raw, ticks, stream, deadline_ns, disconnect, clock=time.monotonic_ns):
    size = 0
    for line in iter(lambda: response.readline(64 * 1024 + 1), b""):
        now = clock()
        size += len(line)
        raw.write(line)
        ticks.write(f"{size}\t{now}\n")
        if now >= deadline_ns:
            raise TimeoutError("request deadline elapsed")
        if size > 2 * 1024 * 1024 or len(line) > 64 * 1024:
            raise ValueError("SSE byte budget exceeded")
        stream.feed(line, now)
        if disconnect and stream.result["first_visible_ns"] is not None:
            if stream.result["finish_reason"] is not None:
                raise ValueError("request already finished at first visible content")
            return "client-disconnected"
    stream.finish()
    if disconnect:
        raise ValueError("cancel stream ended before client disconnect")
    return "length" if stream.result["finish_reason"] == "length" else "complete"


def replay(directory, item, result):
    """Reparse the saved stream with its original line clock and verify the derived receipt."""
    if result["http_status"] != 200 or result["index"] != item["index"]:
        raise ValueError("HTTP status or lane differs from capture")
    start, headers, end = (result[key] for key in ("started_ns", "headers_ns", "ended_ns"))
    if not all(type(x) is int and x >= 0 for x in (start, headers, end)) or not start <= headers <= end:
        raise ValueError("invalid HTTP receive boundaries")
    stream = Stream(item["model"], item["cap"])
    offset, previous = 0, headers
    with (directory / "response.sse").open("rb") as raw, (directory / "lines.tsv").open("rb") as ticks:
        for line in iter(lambda: raw.readline(64 * 1024 + 1), b""):
            offset += len(line)
            if offset > 2 * 1024 * 1024 or len(line) > 64 * 1024:
                raise ValueError("saved SSE byte budget exceeded")
            tick = ticks.readline(100)
            if not tick.endswith(b"\n"):
                raise ValueError("missing or invalid SSE line clock")
            line_end, now = (int(token) for token in tick.split(b"\t"))
            if line_end != offset or not previous <= now <= end:
                raise ValueError("saved SSE clock does not match line offsets or receive boundaries")
            if item["disconnect"] and stream.result["first_visible_ns"] is not None:
                raise ValueError("extra SSE after the disconnect trigger")
            stream.feed(line, now)
            previous = now
        if ticks.read(1):
            raise ValueError("saved line clock outlasts SSE")
    if item["disconnect"]:
        if (
            stream.result["first_visible_ns"] is None
            or stream.result["finish_reason"] is not None
            or stream.result["done_ns"] is not None
            or stream.event
            or not previous <= result["disconnect_ns"] <= end
        ):
            raise ValueError("saved SSE does not match the first-visible disconnect")
        status = "client-disconnected"
    else:
        stream.finish()
        status = "length" if stream.result["finish_reason"] == "length" else "complete"
        rate = decode_rate(
            stream.result["usage"]["completion_tokens"],
            stream.result["first_visible_ns"],
            stream.result["last_visible_ns"],
        )
        if result["maya_formula_tps"] != rate:
            raise ValueError("saved rate differs from SSE/line clock")
    if status != result["status"] or any(result.get(k) != v for k, v in stream.result.items()):
        raise ValueError("saved result differs from replayed SSE")
    visible, reasoning = ("".join(parts).encode("utf-8") for parts in (stream.visible, stream.reasoning))
    for channel, decoded in (("visible", visible), ("reasoning", reasoning)):
        with (directory / f"{channel}.txt").open("rb") as file:
            if file.read(len(decoded) + 1) != decoded:
                raise ValueError(f"saved {channel} bytes differ from replayed SSE")
    return visible, reasoning
