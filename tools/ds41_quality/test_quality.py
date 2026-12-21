# SPDX-License-Identifier: MIT
"""Synthetic CI fixtures only. No model process, weights, or external HTTP."""

from copy import deepcopy
import http.server
from io import BytesIO, StringIO
from pathlib import Path
import tempfile
import threading
import time
import unittest
from typing import Any
from unittest.mock import patch

from cases import BASE, CANCEL, MAYA, ORIGINAL, PLANS, RECOVERY, encode, sha
from client import endpoint, freeze, request, save
from evidence import compare, probe, verified_cancel
from grade import evaluate, extract, grade
from sse import Stream, capture

MODEL = "deepseek-v4.1-flash-1214-ud-q4_k_xl"
VALID = b"""def merge_intervals(intervals):
    out = []
    for a, b in sorted(intervals):
        if a > b:
            raise ValueError("reversed")
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out
"""


def chunk(delta, finish=None, **extra):
    return dict(
        id="fixture",
        model=MODEL,
        choices=[{"index": 0, "delta": delta, "finish_reason": finish}],
        **extra,
    )


def wire(text="result", *, finish="stop", produced=3, cached=0, reasoning=None):
    usage = dict(
        prompt_tokens=17,
        completion_tokens=produced,
        total_tokens=17 + produced,
        prompt_tokens_details={"cached_tokens": cached},
    )
    timings = dict(cache_n=cached, prompt_n=17 - cached, predicted_n=produced)
    rows = [chunk({"role": "assistant", "content": ""}), chunk({"content": text[:1]})]
    if reasoning:
        rows.append(chunk({"reasoning_content": reasoning}))
    rows.extend((chunk({"content": text[1:]}), chunk({}, finish, usage=usage, timings=timings)))
    return (
        b": heartbeat\r\n\r\n"
        + b"".join(b"data: " + encode(row) + b"\n\n" for row in rows)
        + b"data: [DONE]\n\n"
    )


def parse(raw, *, cap=2048, disconnect=False):
    stream = Stream(MODEL, cap)
    out = BytesIO()
    clock = iter(range(100, 1000)).__next__
    status = capture(BytesIO(raw), out, StringIO(), stream, 2000, disconnect, clock)
    return stream, out.getvalue(), status


class Workload(unittest.TestCase):
    def test_plan_and_r5_wire(self):
        self.assertEqual(len(MAYA), 15)
        self.assertEqual(len({call.nonce for call in MAYA}), 15)
        self.assertEqual([call.task for call in MAYA[:5]], [call.task for call in MAYA[10:15]])
        matched = encode(MAYA[0].body(MODEL))
        for lanes in (1, 2, 4, 6):
            self.assertEqual(
                [encode(call.body(MODEL)) for call in PLANS[f"lanes-{lanes}"][0]],
                [matched] * lanes,
            )
        self.assertEqual(
            encode(PLANS["cache-seed"][0][0].body(MODEL)),
            encode(PLANS["cache-repeat"][0][0].body(MODEL)),
        )
        self.assertEqual(
            sha(encode(ORIGINAL.body(MODEL) | {"max_tokens": 320})),
            "cb505a34144510d1ff3794becd5ff86aab29da99274a0ac0e9f8aa04ff5abc4a",
        )
        self.assertEqual(
            sha(encode(CANCEL.body(MODEL))),
            "2f5c254d8e33f2703ad6a403da8eed52e3a17e5020715b2ab99e9e4cef4e469e",
        )
        self.assertEqual(
            sha(encode(PLANS["marker-cold"][0][0].body(MODEL))),
            "0f5998acdd4a485b6ab0d5779d91278b98365ed0875cfadcf4e49e4301f47766",
        )

    def test_loopback_only(self):
        self.assertEqual(endpoint("http://127.0.0.1:3921"), ("127.0.0.1", 3921))
        self.assertEqual(endpoint("http://[::1]:3921/"), ("::1", 3921))
        for bad in (
            "http://localhost:3921",
            "http://192.168.2.7:3921",
            "http://127.0.0.1:3921/api",
            "http://a@127.0.0.1:3921",
            "https://127.0.0.1:3921",
            "http://127.0.0.1",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                endpoint(bad)


class Framing(unittest.TestCase):
    def test_visible_reasoning_and_timing_separate(self):
        raw = wire("def good(): pass", cached=1, reasoning="def BAD(): pass")
        stream, captured, status = parse(raw)
        self.assertEqual(raw, captured)
        self.assertEqual(status, "complete")
        self.assertEqual("".join(stream.visible), "def good(): pass")
        self.assertEqual("".join(stream.reasoning), "def BAD(): pass")
        self.assertEqual(stream.result["cached_tokens"], 1)
        self.assertLess(stream.result["first_visible_ns"], stream.result["last_visible_ns"])
        self.assertLess(stream.result["last_visible_ns"], stream.result["done_ns"])

    def test_truncated_malformed_and_caps(self):
        for bad in (
            wire()[:-1],
            wire().replace(b'"delta"', b'"broken"', 1),
            wire() + b"data: x\n\n",
            wire().replace(b'"fixture"', b'"wrong"', 1),
            wire(produced=2049),
            b"data: {\xff}\n\n",
        ):
            with self.subTest(bad=bad[:40]), self.assertRaises((ValueError, KeyError)):
                parse(bad)
        self.assertEqual(parse(wire(finish="length", produced=2048))[2], "length")
        short, _, status = parse(wire(finish="length", produced=3))
        self.assertEqual(status, "length")
        self.assertIs(short.result["cap_reached"], False)
        stream, data, kind = parse(wire(), disconnect=True)
        self.assertEqual(kind, "client-disconnected")
        self.assertNotIn(b"[DONE]", data)
        self.assertIsNone(stream.result["usage"])

    def test_socket_deadline_with_trickled_headers_retains_error(self):
        class Slow(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                try:
                    for byte in b"HTTP/1.0 200 OK\r\n":
                        self.wfile.write(bytes([byte]))
                        time.sleep(0.04)
                except OSError:
                    pass

            def log_message(self, *args):
                pass

        with (
            tempfile.TemporaryDirectory() as root,
            http.server.ThreadingHTTPServer(("127.0.0.1", 0), Slow) as stub,
        ):
            thread = threading.Thread(target=stub.serve_forever, kwargs={"poll_interval": 0.02})
            thread.start()
            try:
                out = Path(root) / "phase"
                item = freeze(out, MODEL, "lanes-1")["groups"][0][0]
                start = time.monotonic_ns()
                row = request(
                    stub.server_address,
                    MAYA[0],
                    item,
                    out / item["path"],
                    start + 160_000_000,
                    threading.Barrier(1),
                )
                self.assertEqual(row["status"], "request-error")
                self.assertIn("TimeoutError", row["error"])
                self.assertLess(row["ended_ns"] - start, 550_000_000)
            finally:
                stub.shutdown()
                thread.join()


class Grading(unittest.TestCase):
    def test_extraction_and_no_partial_eval(self):
        self.assertEqual(
            extract("Explanation\n```python\n" + VALID.decode() + "```\nMore"),
            (VALID.decode(), "closed-fence"),
        )
        for invalid in (
            "",
            "```python\ndef f():\n",
            "<think>candidate</think>",
            "```text\nfoo\n```",
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                extract(invalid)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "out").mkdir()
            (root / "visible.txt").write_bytes(VALID)
            (root / "reasoning.txt").write_text("def hidden(): pass")
            save(root / "result.json", {"status": "length", "finish_reason": "length"})
            with patch(
                "grade.evaluate",
                side_effect=AssertionError("partial output was executed"),
            ):
                row = grade(root, root / "out", {"task": "intervals"}, False)
            self.assertEqual(row["functional_status"], "LENGTH")
            self.assertFalse(row["quality_pass"])
            self.assertEqual((root / "out/candidate.py").read_bytes(), VALID)

    def test_isolated_other_public_contracts(self):
        sources = {
            "original-interval": VALID.replace(b"a <= out", b"a < out"),
            "toposort": b"""def toposort(nodes, edges):
    waiting = {n: set() for n in nodes}
    for a, b in edges:
        if a not in waiting or b not in waiting:
            raise ValueError("unknown")
        waiting[b].add(a)
    result = []
    while waiting:
        options = [n for n, deps in waiting.items() if not deps]
        if not options:
            raise ValueError("cycle")
        n = min(options)
        result.append(n)
        del waiting[n]
        for deps in waiting.values():
            deps.discard(n)
    return result
""",
            "edits": b"""def apply_edits(text, edits):
    position = 0
    pieces = []
    for start, end, replacement in sorted(edits):
        if not position <= start < end <= len(text):
            raise ValueError("bounds")
        pieces += [text[position:start], replacement]
        position = end
    return "".join(pieces) + text[position:]
""",
            "ttl-cache": b"""class TTLCache:
    def __init__(self, capacity, ttl):
        if capacity <= 0 or ttl < 0:
            raise ValueError("parameters")
        self.capacity, self.ttl, self.entries = capacity, ttl, {}
    def put(self, key, value, now):
        self.entries = {k: v for k, v in self.entries.items() if v[1] > now}
        self.entries.pop(key, None)
        if len(self.entries) == self.capacity:
            del self.entries[next(iter(self.entries))]
        self.entries[key] = value, now + self.ttl
    def get(self, key, now):
        saved = self.entries.pop(key, None)
        if saved is None or saved[1] <= now:
            return None
        self.entries[key] = saved
        return saved[0]
""",
            "rate-limiter": b"""class SlidingWindowLimiter:
    def __init__(self, limit, window):
        if min(limit, window) <= 0:
            raise ValueError("parameters")
        self.limit, self.window, self.last, self.kept = limit, window, {}, {}
    def allow(self, key, timestamp):
        if key in self.last and timestamp < self.last[key]:
            raise ValueError("backward")
        self.last[key] = timestamp
        kept = self.kept[key] = [t for t in self.kept.get(key, []) if t > timestamp - self.window]
        if len(kept) >= self.limit:
            return False
        kept.append(timestamp)
        return True
""",
        }
        for task, source in sources.items():
            with self.subTest(task=task):
                self.assertEqual(evaluate(task, source)["functional_status"], "PASS")

    def test_isolated_functional_runner(self):
        self.assertEqual(evaluate("intervals", VALID)["functional_status"], "PASS")
        for source in (
            b"def merge_intervals(intervals): return []",
            b"def unrelated(): return []",
            b"def merge_intervals(",
            b'import os; print("CHECKS_PASSED"); os._exit(0)',
            b"raise RuntimeError('invalid candidate')",
        ):
            with self.subTest(source=source):
                self.assertEqual(evaluate("intervals", source)["functional_status"], "FAIL")
        isolation = b"""import os, socket
assert os.getuid() == os.getgid() == 65534
assert not os.path.exists('/var/run/docker.sock')
assert not os.path.exists("/dev/nvidiactl")
assert not os.environ.get('CI_REMOTE_RUN_TOKEN')
assert open('/proc/net/route').read().count('eth0') == 0
try:
    open('/inputs/candidate.py', 'w')
except OSError:
    pass
else:
    raise AssertionError('input became writable')
"""
        self.assertEqual(evaluate("intervals", isolation + VALID)["functional_status"], "PASS")


class NativeProof(unittest.TestCase):
    def receipt(self, root, scenario, visible, input_ids, cached, start=10):
        out = root / scenario
        item = freeze(out, MODEL, scenario)["groups"][0][0]
        path = out / item["path"]
        rid = "req-" + scenario
        (path / "visible.txt").write_text(visible)
        (path / "reasoning.txt").write_bytes(b"")
        result = {
            "id": rid,
            "status": "complete",
            "finish_reason": "stop",
            "cached_tokens": cached,
            "usage": {"prompt_tokens": len(input_ids), "completion_tokens": 3},
            "first_visible_ns": start + 1,
            "started_ns": start,
        }
        save(path / "result.json", result)
        row = dict(
            physical_slot=1,
            generation=start,
            cached_tokens=cached,
            first_target_ns=start + 1,
            first_visible_ns=start + 1,
            last_visible_ns=start + 2,
            done_ns=start + 3,
            fence_ns=start + 4,
            checkpoint=None,
            ipc_range=[start, start + 1],
            input_ids=input_ids,
            target_ids=[4, 5, 1],
            finish="stop",
            decoded_visible_sha256=sha(visible.encode()),
            decoded_reasoning_sha256=sha(b""),
        )
        return out, item, rid, row

    def test_fence_and_exact_native_cancel_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prompt = [0, 128803, 9, 128804, 128822]
            run, item, rid, row = self.receipt(root, "cancel", "first", prompt, 0)
            save(
                run / item["path"] / "result.json",
                {
                    "id": rid,
                    "started_ns": 10,
                    "disconnect_ns": 12,
                    "status": "client-disconnected",
                },
            )
            row.update(target_ids=[7, 8, 9, 10, 11], finish="cancel", stop_sent_ns=12)
            native = {"schema": 1, "model_epoch": "fake", "requests": {rid: row}}
            native_path, oracle_path = root / "native.json", root / "oracle.json"
            save(native_path, native)
            save(oracle_path, {"base": BASE, "input_ids": {item["prompt_sha256"]: prompt}})
            verified_cancel(run, native_path, oracle_path, MODEL)
            row["target_ids"].pop()
            save(native_path, native)
            with self.assertRaisesRegex(ValueError, "exactly five"):
                verified_cancel(run, native_path, oracle_path, MODEL)
            row["target_ids"].append(11)
            row["fence_ns"] = 12
            save(native_path, native)
            with self.assertRaisesRegex(ValueError, "timestamp order"):
                verified_cancel(run, native_path, oracle_path, MODEL)

    def test_compare_keeps_first_native_mismatch(self):
        first = {
            "body_sha256": "same",
            "path": "first",
            "native_status": "PASS",
            "native": {"target_ids": [11, 12, 24791, 1]},
        }
        second = first | {"path": "second", "native": {"target_ids": [11, 12, 201, 24791, 1]}}
        (row,) = compare({"requests": [first]}, {"scenario": "marker-warm", "requests": [second]})
        self.assertEqual(row["status"], "DIVERGE")
        self.assertEqual(row["common_target_ids"], [11, 12])
        self.assertEqual(row["teacher_forcing"]["required_token_logits"], [201, 24791])

    def test_cache_requires_exact_provenance_and_marker_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = [0, 128803, *([55] * 1050), 128803, 1]
            seed, request, seed_id, seed_row = self.receipt(root, "cache-seed", "TALLY-COPPER-719", ids, 0)
            repeat, _, repeat_id, repeat_row = self.receipt(
                root, "cache-repeat", "TALLY-COPPER-719", ids, 1052, 20
            )
            oracle = {
                "base": BASE,
                "input_ids": {request["prompt_sha256"]: ids},
                "cache_checkpoint_position": 1052,
            }
            repeat_row["checkpoint"] = dict(
                request_id=seed_id,
                generation=10,
                physical_slot=1,
                position=1052,
                kind="live-checkpoint",
            )
            native: dict[str, Any] = {
                "schema": 1,
                "model_epoch": "fake",
                "requests": {seed_id: seed_row, repeat_id: repeat_row},
            }
            self.assertEqual(
                probe(repeat, native=native, oracle=oracle, seed_run=seed)["status"],
                "PASS",
            )
            self.assertEqual(probe(repeat, native=native, oracle=oracle)["status"], "UNVERIFIED")
            bad = deepcopy(native)
            bad["requests"][repeat_id]["checkpoint"]["physical_slot"] = 0
            self.assertEqual(
                probe(repeat, native=bad, oracle=oracle, seed_run=seed)["status"],
                "FAIL",
            )
            wrong, _, _, _ = self.receipt(root, "marker-cold", "RECOVER-L\nIME-284", [0, 128803], 1, 30)
            row = probe(wrong)["requests"][0]
            self.assertEqual(row["status"], "FAIL")
            self.assertIs(row["checks"]["marker_exact"], False)
            good, _, _, _ = self.receipt(root, "ledger-cold", RECOVERY, [0, 128803], 0, 40)
            self.assertEqual(probe(good)["status"], "UNVERIFIED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
