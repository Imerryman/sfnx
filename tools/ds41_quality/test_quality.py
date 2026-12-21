# SPDX-License-Identifier: MIT
"""Synthetic CI fixtures only. No model process, weights, or external HTTP."""

import http.server
import os
from io import BytesIO, StringIO
from pathlib import Path
import tempfile
import threading
import time
import unittest
from typing import Any
from types import SimpleNamespace
from unittest.mock import patch

from cases import CANCEL, MAYA, ORIGINAL, PLANS, RECOVERY, RETRIEVAL, encode, sha
from client import endpoint, exchange, freeze, request, run, save
from evidence import compare, load_collection, probe, read, verified_cancel
from grade import Observations, evaluate, extract, grade
from loopback import network_namespace, origin_url, process_start_ticks, verify_peer
from native import CAPTURE_FILES, CHECKPOINT, RECOVERY_PEER_FIELDS
from sse import Stream, capture, decode_rate

FIXTURE_ORIGIN = ("127.0.0.1", 3921)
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


def chunk(delta, finish=None, rid="fixture", **extra):
    return dict(
        id=rid,
        model=MODEL,
        choices=[{"index": 0, "delta": delta, "finish_reason": finish}],
        **extra,
    )


def wire(text="result", *, finish="stop", produced=3, cached=0, reasoning=None, prompt=17, rid="fixture"):
    usage = dict(
        prompt_tokens=prompt,
        completion_tokens=produced,
        total_tokens=prompt + produced,
        prompt_tokens_details={"cached_tokens": cached},
    )
    timings = dict(cache_n=cached, prompt_n=prompt - cached, predicted_n=produced, predicted_per_second=8.0)
    rows = [chunk({"role": "assistant", "content": ""}, rid=rid), chunk({"content": text[:1]}, rid=rid)]
    if reasoning:
        rows.append(chunk({"reasoning_content": reasoning}, rid=rid))
    rows.extend(
        (chunk({"content": text[1:]}, rid=rid), chunk({}, finish, rid=rid, usage=usage, timings=timings))
    )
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


def http_fixture(path, item, raw, start):
    stream = Stream(MODEL, item["cap"])
    clock = iter(range(start + 200, start + 1000, 10)).__next__
    with (path / "response.sse").open("wb") as data, (path / "lines.tsv").open("w") as ticks:
        status = capture(BytesIO(raw), data, ticks, stream, start + 1000, item["disconnect"], clock)
    value: dict[str, Any] = stream.result | {
        "index": item["index"],
        "http_status": 200,
        "started_ns": start,
        "headers_ns": start + 1,
        "ended_ns": start + 1000,
        "status": status,
    }
    if item["disconnect"]:
        value["disconnect_ns"] = start + 999
    else:
        value["maya_formula_tps"] = decode_rate(
            value["usage"]["completion_tokens"], value["first_visible_ns"], value["last_visible_ns"]
        )
    (path / "visible.txt").write_text("".join(stream.visible), encoding="utf-8")
    (path / "reasoning.txt").write_text("".join(stream.reasoning), encoding="utf-8")
    save(path / "result.json", value)
    return value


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
        self.assertEqual(origin_url(endpoint("http://[0:0:0:0:0:0:0:1]:03921/")), "http://[::1]:3921")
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

    def test_recovery_post_requires_actual_accepted_socket_owner(self):
        posts = []

        class Stub(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                posts.append(self.path)
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub) as stub:
            thread = threading.Thread(target=stub.serve_forever, kwargs={"poll_interval": 0.02})
            thread.start()
            try:
                origin = ("127.0.0.1", stub.server_address[1])
                own_pid = os.getpid()
                from_pid = os.getppid()
                lease = dict(
                    http_origin=origin_url(origin),
                    frontend_pid=own_pid,
                    frontend_start_ticks=process_start_ticks(own_pid),
                    model_pid=own_pid,
                    model_start_ticks=process_start_ticks(own_pid),
                )
                wrong = lease | {
                    "frontend_pid": from_pid,
                    "frontend_start_ticks": process_start_ticks(from_pid),
                }
                with self.assertRaises((TimeoutError, PermissionError)):
                    with exchange(
                        origin,
                        "/v1/chat/completions",
                        time.monotonic_ns() + 180_000_000,
                        b"{}",
                        lambda sock, deadline: verify_peer(sock, wrong, deadline),
                    ):
                        self.fail("POST reached an unrelated frontend")
                cases = (
                    ([[1, 100], [1, 200]], ValueError, "different network namespaces"),
                    (FileNotFoundError("netns missing"), FileNotFoundError, "netns missing"),
                    (PermissionError("netns unreadable"), PermissionError, "netns unreadable"),
                )
                for identity, error, message in cases:
                    with (
                        self.subTest(message=message),
                        patch("loopback.network_namespace", side_effect=identity),
                        patch(
                            "loopback.connection_inodes", side_effect=AssertionError("looked up a TCP tuple")
                        ),
                        self.assertRaisesRegex(error, message),
                        exchange(
                            origin,
                            "/v1/chat/completions",
                            time.monotonic_ns() + 1_000_000_000,
                            b"{}",
                            lambda sock, deadline: verify_peer(sock, lease, deadline),
                        ),
                    ):
                        self.fail("POST reached a frontend without verified namespace identity")
                self.assertEqual(posts, [])
                with exchange(
                    origin,
                    "/v1/chat/completions",
                    time.monotonic_ns() + 1_000_000_000,
                    b"{}",
                    lambda sock, deadline: verify_peer(sock, lease, deadline),
                ) as (response, _):
                    self.assertEqual(response.status, 200)
                    response.read()
                self.assertEqual(posts, ["/v1/chat/completions"])
            finally:
                stub.shutdown()
                thread.join()

    def test_raw_and_leased_recovery_use_distinct_capture_paths(self):
        posts = []

        class Stub(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/health":
                    body = encode(
                        {
                            "service": "sfnx",
                            "status": "ok",
                            "loaded": True,
                            "model": MODEL,
                            "max_context": 4096,
                        }
                    )
                else:
                    body = encode({"data": [{"id": MODEL, "meta": {"n_ctx": 4096, "thinking_off": True}}]})
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                posts.append(self.path)
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(wire(RECOVERY))

            def log_message(self, *args):
                pass

        with (
            tempfile.TemporaryDirectory() as tmp,
            http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub) as stub,
        ):
            thread = threading.Thread(target=stub.serve_forever, kwargs={"poll_interval": 0.02})
            thread.start()
            try:
                out = Path(tmp) / "raw"
                args = SimpleNamespace(
                    base_url=origin_url(("127.0.0.1", stub.server_address[1])),
                    deadline_ns=time.monotonic_ns() + 2_000_000_000,
                    scenario="marker-after-cancel",
                    model=MODEL,
                    context=4096,
                    out=out,
                    raw_recovery=False,
                    seed_run=None,
                    repeat_run=None,
                    cancel_run=None,
                    native=None,
                    oracle=None,
                    receipt=None,
                    lease=None,
                )
                with self.assertRaisesRegex(ValueError, "leased recovery requires"):
                    run(args)
                self.assertEqual(posts, [])
                args.raw_recovery = True
                self.assertEqual(run(args), 0)
                self.assertEqual(posts, ["/v1/chat/completions"])
                self.assertEqual(read(out / "plan.json")["recovery"]["mode"], "raw-diagnostic")
                self.assertEqual(probe(out)["status"], "UNVERIFIED")
                fixture = NativeFixture(Path(tmp), "cancel")
                fixture.lease["http_origin"] = args.base_url
                args.seed_run, _, key = fixture.capture("cache-seed", RETRIEVAL, 1000, creation=CHECKPOINT)
                args.repeat_run, _, _ = fixture.capture(
                    "cache-repeat", RETRIEVAL, 2000, cached=CHECKPOINT, origin=key
                )
                args.cancel_run, _, _ = fixture.capture("cancel", "first", 4000)
                args.receipt, args.native = fixture.seal()
                args.oracle = fixture.oracle_path
                args.lease = Path(tmp) / "active.json"
                args.deadline_ns = time.monotonic_ns() + 2_000_000_000
                save(
                    args.lease,
                    {
                        "schema": 2,
                        "status": "active",
                        "lease": fixture.lease,
                        "valid_from_ns": 100,
                        "valid_until_ns": args.deadline_ns,
                        "last_drained": fixture.cancel_frontier(),
                    },
                )
                args.raw_recovery = False
                args.out = Path(tmp) / "leased"
                self.assertEqual(run(args), 0)
                plan = read(args.out / "plan.json")
                self.assertEqual(plan["recovery"]["cancel_fence"], fixture.cancel_frontier())
                item = plan["groups"][0][0]
                peer = read(args.out / item["path"] / "result.json")["http_peer"]
                self.assertEqual(
                    peer,
                    {key: fixture.lease[key] for key in RECOVERY_PEER_FIELDS}
                    | {
                        "network_namespace": {
                            "client": network_namespace(),
                            "frontend": network_namespace(fixture.lease["frontend_pid"]),
                        }
                    },
                )
                self.assertEqual(posts, ["/v1/chat/completions", "/v1/chat/completions"])
            finally:
                stub.shutdown()
                thread.join()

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
            plan = freeze(root / "phase", MODEL, "lanes-1")
            item = plan["groups"][0][0]
            path = root / "phase" / item["path"]
            http_fixture(
                path,
                item,
                wire(VALID.decode(), finish="length", produced=2048, reasoning="def hidden(): pass"),
                100,
            )
            with patch("grade.evaluate", side_effect=AssertionError("partial output was executed")):
                row = grade(path, root / "out", item, False)
            self.assertEqual(row["functional_status"], "LENGTH")
            self.assertFalse(row["quality_pass"])
            self.assertEqual((root / "out/candidate.py").read_bytes(), VALID)

    def test_saved_sse_catches_output_usage_and_terminal_mutations(self):
        for file, mutate in (
            ("visible.txt", lambda p: p.write_bytes(VALID)),
            ("reasoning.txt", lambda p: p.write_bytes(b"")),
            ("response.sse", lambda p: p.write_bytes(p.read_bytes().replace(b"data: [DONE]\n\n", b""))),
            ("result.json", lambda p: save(p, read(p) | {"usage": {}})),
            ("result.json", lambda p: save(p, read(p) | {"finish_reason": "stop"})),
        ):
            with self.subTest(file=file), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                path = root / "phase"
                item = freeze(path, MODEL, "lanes-1")["groups"][0][0]
                lane = path / item["path"]
                http_fixture(lane, item, wire("incomplete code", finish="length", reasoning="kept"), 100)
                mutate(lane / file)
                (root / "out").mkdir()
                with patch("grade.evaluate", side_effect=AssertionError("corrupted capture executed")):
                    row = grade(lane, root / "out", item, False)
                self.assertEqual(row["functional_status"], "CAPTURE_INVALID")
                self.assertFalse(row["quality_pass"])

    def test_forged_result_envelope_is_not_an_observation(self):
        from unittest.mock import Mock

        port = Mock(spec=Observations)
        port.receive.side_effect = [{"ready": True}, {"id": "unbound", "observation": {"value": []}}]
        with self.assertRaisesRegex(ValueError, "unbound"):
            Observations.exchange(port, ["merge_intervals"], [({"args": [[]]}, {"value": []})])

    def test_candidate_mutation_and_fresh_held_back_input(self):
        mutating = VALID.replace(b"    out = []", b"    intervals.sort()\n    out = []")
        self.assertEqual(evaluate("intervals", mutating)["functional_status"], "FAIL")
        fixed_only = VALID.replace(
            b"    out = []", b"    if any(abs(lo) > 100 for lo, hi in intervals): return []\n    out = []"
        )
        verdict = evaluate("intervals", fixed_only)
        self.assertEqual(verdict["functional_status"], "FAIL")
        self.assertEqual(verdict["failed_checks"], [verdict["checks"]])
        self.assertEqual(verdict["held_back_checks"], 1)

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


class NativeFixture:
    def __init__(self, root, arm):
        self.root = root
        self.arm = arm
        self.oracle_path = Path(os.environ["DS41_FIXTURE_ORACLE"])
        self.oracle = read(self.oracle_path)
        self.lease: dict[str, Any] = dict(
            lease_id="fixture-lease",
            epoch="fixture-epoch",
            model=MODEL,
            context=4096,
            boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            model_pid=os.getpid(),
            model_start_ticks=process_start_ticks(os.getpid()),
            frontend_pid=os.getpid(),
            frontend_start_ticks=process_start_ticks(os.getpid()),
            http_origin=origin_url(FIXTURE_ORIGIN),
            profile_sha256="a" * 64,
        )
        self.tapes = {source: bytearray() for source in ("commands", "ipc", "checkpoint", "batch")}
        self.events = []
        self.requests = {}
        self.captures = {}
        self.batch_windows: list[str] = []
        self.first: tuple[str, str] | None = None

    def event(self, kind, ns, bound=None, *, source=None, raw=None, **extra):
        event = dict(
            id=f"fixture-e{len(self.events)}",
            epoch=self.lease["epoch"],
            lease_id=self.lease["lease_id"],
            kind=kind,
            monotonic_ns=ns,
            **extra,
        )
        if bound:
            event.update(zip(("http_id", "owner", "generation", "slot"), bound, strict=True))
        if source:
            tape = self.tapes[source]
            start = len(tape)
            tape.extend((raw + "\n").encode("ascii"))
            event.update(source=source, range=[start, len(tape)])
        self.events.append(event)
        return event["id"]

    def checkpoint(self, kind, ns, bound, origin, position):
        raw = dict(
            kind=kind,
            http_id=bound[0],
            owner=bound[1],
            generation=bound[2],
            slot=bound[3],
            checkpoint_id="fixture-checkpoint",
            position=position,
            origin=list(origin),
            model_epoch=self.lease["epoch"],
            lease_id=self.lease["lease_id"],
        )
        extra = {"reuse_kind": "live-checkpoint"} if kind == "checkpoint-reuse" else {}
        raw.update(extra)
        return self.event(
            kind,
            ns,
            bound,
            source="checkpoint",
            raw=encode(raw).decode(),
            checkpoint_id=raw["checkpoint_id"],
            position=position,
            origin=list(origin),
            **extra,
        )

    def capture(
        self,
        scenario,
        text,
        start,
        *,
        cached=0,
        creation=None,
        origin=None,
        transition=False,
        batch=None,
        cancel_count=5,
        slot=0,
        lane=0,
    ):
        run = self.root / scenario
        recovery = None
        if scenario.endswith("-after-cancel"):
            recovery = {"mode": "leased", "cancel_fence": self.cancel_frontier()}
        plan = (
            read(run / "plan.json")
            if run.exists()
            else freeze(
                run,
                MODEL,
                scenario,
                self.lease["context"],
                lease=self.lease,
                http_origin=self.lease["http_origin"],
                recovery=recovery,
            )
        )
        item = plan["groups"][0][lane]
        path = run / item["path"]
        rid = f"http-{scenario}" + (f"-{lane}" if lane else "")
        ids = self.oracle["input_ids"][item["prompt_sha256"]]
        result = http_fixture(
            path,
            item,
            wire(text, cached=cached, prompt=len(ids), rid=rid, produced=1 if batch == "declined" else 3),
            start,
        )
        if recovery:
            result["http_peer"] = {key: self.lease[key] for key in RECOVERY_PEER_FIELDS} | {
                "network_namespace": {
                    "client": network_namespace(),
                    "frontend": network_namespace(self.lease["frontend_pid"]),
                }
            }
            save(path / "result.json", result)
        save(run / "summary.json", {"status": "captured"})
        prior = self.captures.get(scenario, {}).get("lanes", {})
        self.captures[scenario] = {
            **{f"{kind}_sha256": sha((run / f"{kind}.json").read_bytes()) for kind in ("plan", "summary")},
            "lanes": {
                **prior,
                item["path"]: {
                    "http_id": rid,
                    "files": {name: sha((path / name).read_bytes()) for name in CAPTURE_FILES},
                },
            },
        }
        if self.first is None:
            self.first = scenario, rid
            self.ready = self.event(
                "fresh-ready",
                start - 2,
                model_pid=self.lease["model_pid"],
                context=self.lease["context"],
                prior_http_requests=0,
                http_id=rid,
                model_started_ns=start - 3,
            )
        bound = (rid, "native-" + scenario, start, slot)
        join = self.event("join", start + 1, bound, previous_join=None)
        options = "seed=42 " + ("" if item["checkpoint_writes"] else "ckpt=0 ")
        op = f"BGEN {slot}" if batch else "GEN"
        gen = self.event(
            "command",
            start + 2,
            bound,
            source="commands",
            raw=f"{op} {item['cap']} {options}" + ",".join(map(str, ids)),
        )
        targets = list(range(7, 7 + cancel_count)) if item["disconnect"] else [4, 5, 1]
        if batch == "declined":
            targets = [1]
        first_count = 1 if transition or batch else len(targets)
        first_refs = [
            self.event("target", start + 3 + i, bound, source="ipc", raw=f"T {tok}")
            for i, tok in enumerate(targets[:first_count])
        ]
        stop = None
        if item["disconnect"]:
            stop = self.event("stop", result["disconnect_ns"] + 1, bound, source="commands", raw="STOP")
        finish = "cancel" if item["disconnect"] or transition else "stop"
        if batch == "admitted":
            finish = "length"
        terminal_ns = result["disconnect_ns"] + 3 if item["disconnect"] else start + (5 if batch else 102)
        done = self.event(
            "done",
            terminal_ns,
            bound,
            source="ipc",
            raw=f"DONE {first_count} {len(ids)} 1.0 2.0 {finish} 0 0 {cached}",
        )
        legs = [dict(join=join, command=gen, targets=first_refs, done=done, stop=stop)]
        if transition:
            next_bound = (rid, bound[1], start + 1, slot + 1)
            next_join = self.event("join", start + 103, next_bound, previous_join=join)
            bgen = self.event(
                "command",
                start + 104,
                next_bound,
                source="commands",
                raw=f"BGEN {slot + 1} {item['cap'] - 1} {options}" + ",".join(map(str, [*ids, targets[0]])),
            )
            target = self.event("target", start + 105, next_bound, source="ipc", raw=f"T {targets[1]}")
            bdone = self.event(
                "done",
                start + 106,
                next_bound,
                source="ipc",
                raw=f"DONE 1 {len(ids) + 1} 1.0 2.0 length 0 0 {len(ids)}",
            )
            admission = self.event(
                "admission", start + 107, next_bound, source="ipc", raw=f"BADM {slot + 1} 1"
            )
            last = self.event(
                "target", start + 108, next_bound, source="ipc", raw=f"BT {slot + 1} {targets[2]}"
            )
            done = self.event(
                "batch-done", start + 109, next_bound, source="ipc", raw=f"BDONE {slot + 1} 2 stop 2.0 0 0 1"
            )
            legs.append(
                dict(
                    join=next_join,
                    command=bgen,
                    targets=[target, last],
                    done=bdone,
                    admission=admission,
                    batch_done=done,
                )
            )
        elif batch:
            next_bound = bound
            admitted = batch == "admitted"
            admission = self.event(
                "admission", start + 6, bound, source="ipc", raw=f"BADM {slot} {int(admitted)}"
            )
            legs[0]["admission"] = admission
            done = admission
            if admitted:
                legs[0]["targets"] += [
                    self.event("target", start + 140 + offset, bound, source="ipc", raw=f"BT {slot} {tok}")
                    for offset, tok in enumerate(targets[1:])
                ]
                done = self.event(
                    "batch-done", start + 150, bound, source="ipc", raw=f"BDONE {slot} 3 stop 2.0 0 0 2"
                )
                legs[0]["batch_done"] = done
                terminal_ns = start + 150
        else:
            next_bound = bound
        row = dict(
            input_source="observed-commands",
            generations=legs,
            fence=self.event(
                "fence", max(start + 110, terminal_ns + 1), next_bound, terminal=done, drained=True
            ),
            decoded_visible_sha256=sha((path / "visible.txt").read_bytes()),
            decoded_reasoning_sha256=sha(b""),
        )
        if creation is not None:
            row["creation"] = self.checkpoint("checkpoint-create", start + 3, bound, bound, creation)
        if origin is not None:
            row["reuse"] = self.checkpoint("checkpoint-reuse", start + 3, bound, origin, cached)
        self.requests[rid] = row
        return run, rid, bound

    def cancel_frontier(self):
        rid = "http-cancel"
        ref = self.requests[rid]["fence"]
        event = next(event for event in self.events if event["id"] == ref)
        return {"phase": "cancel", "http_id": rid, "fence_ref": ref, "fence_ns": event["monotonic_ns"]}

    def add_batch_window(self, tick, *owners):
        ref = self.event(
            "batch-window",
            tick,
            source="batch",
            raw=encode({"owners": owners, "monotonic_ns": tick, "epoch": self.lease["epoch"]}).decode(),
        )
        self.batch_windows = [ref]
        return ref

    def order_tape(self, source, observations):
        original = self.tapes[source]
        ordered = bytearray()
        for event in observations:
            begin, end = event["range"]
            new_begin = len(ordered)
            ordered.extend(original[begin:end])
            event["range"] = [new_begin, len(ordered)]
        self.tapes[source] = ordered

    def seal(self, preserve_ipc=False):
        assert self.first is not None
        for source in ("commands", "ipc"):
            if source == "ipc" and preserve_ipc:
                continue
            observations = [event for event in self.events if event.get("source") == source]
            self.order_tape(source, sorted(observations, key=lambda event: event["monotonic_ns"]))
        events = b"".join(encode(event) + b"\n" for event in self.events)
        tapes = {}
        for name, content in (("events", events), *self.tapes.items()):
            file = self.root / f"{name}.tape"
            file.write_bytes(content)
            tapes[name] = {"path": file.name, "sha256": sha(content)}
        sidecar = self.root / "native.json"
        save(
            sidecar,
            {
                "schema": 2,
                "lease": self.lease,
                "requests": self.requests,
                "batch_windows": self.batch_windows,
            },
        )
        receipt = self.root / "receipt.json"
        save(
            receipt,
            {
                "schema": 2,
                "status": "PASS",
                "purpose": "parent-collection",
                "lease": self.lease,
                "sidecar_sha256": sha(sidecar.read_bytes()),
                "collected_ns": 10_000_000_000,
                "tapes": tapes,
                "captures": self.captures,
                "fresh": {
                    "arm": self.arm,
                    "first_scenario": self.first[0],
                    "first_http_id": self.first[1],
                    "ready_event": self.ready,
                },
            },
        )
        return receipt, sidecar

    def collection(self, preserve_ipc=False):
        receipt, sidecar = self.seal(preserve_ipc)
        collection, error = load_collection(receipt, sidecar, self.oracle_path)
        if collection is None:
            raise AssertionError(error)
        return collection


class NativeProof(unittest.TestCase):
    def authorize_fixture(self, f, seed, repeat, cancel, origin=FIXTURE_ORIGIN, active_changes=None):
        receipt, native = f.seal()
        live = f.root / "live.json"
        deadline = time.monotonic_ns() + 5_000_000_000
        save(
            live,
            dict(
                schema=2,
                status="active",
                lease=f.lease,
                valid_from_ns=100,
                valid_until_ns=deadline + 1_000_000_000,
                last_drained=f.cancel_frontier(),
            )
            | (active_changes or {}),
        )
        return verified_cancel(
            seed, repeat, cancel, native, f.oracle_path, receipt, live, origin, MODEL, 4096, deadline
        )

    def test_fence_and_exact_native_cancel_count_in_current_lease(self):
        for count in (4, 5):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as tmp:
                f = NativeFixture(Path(tmp), "cancel")
                seed, _, key = f.capture("cache-seed", RETRIEVAL, 1000, creation=CHECKPOINT)
                repeat, _, _ = f.capture("cache-repeat", RETRIEVAL, 2000, cached=CHECKPOINT, origin=key)
                cancel, rid, _ = f.capture("cancel", "first", 4000, cancel_count=count)
                if count == 4:
                    with self.assertRaisesRegex(ValueError, "exactly five"):
                        self.authorize_fixture(f, seed, repeat, cancel)
                else:
                    self.assertEqual(
                        self.authorize_fixture(f, seed, repeat, cancel), (f.lease, f.cancel_frontier())
                    )
                    fence = next(event for event in f.events if event["id"] == f.requests[rid]["fence"])
                    fence["owner"] = "wrong-native-owner"
                    with self.assertRaisesRegex(ValueError, "UNVERIFIED"):
                        self.authorize_fixture(f, seed, repeat, cancel)

    def test_recovery_rejects_wrong_origin_pid_missing_repeat_and_stale_phase(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = NativeFixture(Path(tmp), "cancel")
            seed, _, key = f.capture("cache-seed", RETRIEVAL, 1000, creation=CHECKPOINT)
            cancel, _, _ = f.capture("cancel", "first", 4000)
            with self.assertRaisesRegex(ValueError, "seed, repeat and cancel only"):
                self.authorize_fixture(f, seed, seed, cancel)
            repeat, _, _ = f.capture("cache-repeat", RETRIEVAL, 2000, cached=CHECKPOINT, origin=key)
            with self.assertRaisesRegex(ValueError, "POST origin"):
                self.authorize_fixture(f, seed, repeat, cancel, ("127.0.0.1", 3922))
            for key in ("model_pid", "frontend_pid"):
                with self.subTest(pid=key), self.assertRaisesRegex(ValueError, "another lease"):
                    self.authorize_fixture(
                        f,
                        seed,
                        repeat,
                        cancel,
                        active_changes={"lease": f.lease | {key: int(f.lease[key]) + 1}},
                    )
            last_drained = f.cancel_frontier() | {"phase": "cache-repeat"}
            with self.assertRaisesRegex(ValueError, "not the current lease phase"):
                self.authorize_fixture(f, seed, repeat, cancel, active_changes={"last_drained": last_drained})
            with self.assertRaisesRegex(ValueError, "predates the current active lease"):
                self.authorize_fixture(f, seed, repeat, cancel, active_changes={"valid_from_ns": 1001})
            with self.assertRaisesRegex(ValueError, "differs from the leased HTTP origin or phase"):
                self.authorize_fixture(f, seed, seed, cancel)

    def test_cancel_cannot_precede_repeat_fence(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = NativeFixture(Path(tmp), "cancel")
            seed, _, key = f.capture("cache-seed", RETRIEVAL, 1000, creation=CHECKPOINT)
            repeat, _, _ = f.capture("cache-repeat", RETRIEVAL, 4000, cached=CHECKPOINT, origin=key)
            cancel, _, _ = f.capture("cancel", "first", 2000)
            with self.assertRaisesRegex(ValueError, "predates the repeat fence"):
                self.authorize_fixture(f, seed, repeat, cancel)

    def test_joined_gen_bgen_and_observed_native_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = NativeFixture(Path(tmp), "quality")
            run, rid, _ = f.capture("lanes-1", "code", 1000, transition=True)
            verdict = probe(run, collection=f.collection())
            self.assertEqual(verdict["status"], "PASS")
            (row,) = verdict["requests"]
            (metric,) = verdict["native_group_metrics"]
            self.assertEqual(row["native"]["target_ids"], [4, 5, 1])
            self.assertEqual(metric["native_target_count"], 3)
            self.assertAlmostEqual(metric["native_common_span_decode_tps"], 2e9 / 105)
            self.assertEqual(metric["native_jain_decode_fairness"], 1.0)
            self.assertEqual(row["frontend_reported_tps"], 8.0)
            self.assertNotEqual(row["native_decode_tps"], row["client_maya_formula_tps"])
            f.requests[rid]["input_source"] = "tokenizer-reconstruction"
            verdict = probe(run, collection=f.collection())
            self.assertEqual(verdict["status"], "UNVERIFIED")
            self.assertEqual(verdict["native_group_metrics"][0]["status"], "UNAVAILABLE")
            f.requests[rid]["input_source"] = "observed-commands"
            f.requests[rid]["generations"][1]["join"] = "absent"
            self.assertEqual(probe(run, collection=f.collection())["status"], "UNVERIFIED")

    def test_two_overlapping_gen_legs_are_not_native_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = NativeFixture(Path(tmp), "quality")
            run, _, first = f.capture("lanes-2", "code", 1000, lane=0, slot=0)
            _, _, second = f.capture("lanes-2", "code", 1001, lane=1, slot=1)
            f.add_batch_window(1010, first, second)
            verdict = probe(run, collection=f.collection())
            self.assertEqual(verdict["status"], "UNVERIFIED")
            self.assertIsNone(verdict["native_batch_window"])
            self.assertEqual(
                [row["native_generation_modes"] for row in verdict["requests"]], [["GEN"], ["GEN"]]
            )
            (group,) = verdict["native_group_metrics"]
            self.assertEqual(group["native_target_count"], 6)
            self.assertAlmostEqual(group["native_common_span_decode_tps"], 4e9 / 3)
            self.assertEqual(group["native_jain_decode_fairness"], 1.0)

    def test_batch_window_requires_each_admission_and_strict_time_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = NativeFixture(Path(tmp), "quality")
            run, _, first = f.capture("lanes-2", "code", 1000, lane=0, slot=0, batch="admitted")
            _, _, second = f.capture("lanes-2", "code", 1010, lane=1, slot=1, batch="admitted")
            self.assertIsNone(probe(run, collection=f.collection())["native_batch_window"])
            for tick in (1015, 1016, 1150, 1151):
                f.add_batch_window(tick, first, second)
                with self.subTest(tick=tick):
                    self.assertEqual(probe(run, collection=f.collection())["status"], "UNVERIFIED")
        for kind in (None, "declined"):
            with self.subTest(second_kind=kind), tempfile.TemporaryDirectory() as tmp:
                f = NativeFixture(Path(tmp), "quality")
                run, _, first = f.capture("lanes-2", "code", 1000, lane=0, slot=0, batch="admitted")
                _, _, second = f.capture("lanes-2", "code", 1010, lane=1, slot=1, batch=kind)
                f.add_batch_window(1020, first, second)
                verdict = probe(run, collection=f.collection())
                self.assertEqual(verdict["status"], "UNVERIFIED")
                self.assertIsNone(verdict["native_batch_window"])

    def test_batch_window_uses_ipc_byte_order_and_bounded_frame_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = NativeFixture(Path(tmp), "quality")
            run, _, first = f.capture("lanes-2", "code", 1000, lane=0, slot=0, batch="admitted")
            _, _, second = f.capture("lanes-2", "code", 1010, lane=1, slot=1, batch="admitted")
            ref = f.add_batch_window(1130, first, second)
            first_frames = [e for e in f.events if e.get("source") == "ipc" and e["http_id"] == first[0]]
            second_frames = [e for e in f.events if e.get("source") == "ipc" and e["http_id"] == second[0]]
            first_admit, first_done = first_frames[2], first_frames[5]
            second_admit, second_done = second_frames[2], second_frames[5]
            self.assertLess(first_done["range"][0], second_admit["range"][0])
            self.assertLess(second_admit["monotonic_ns"], 1130)
            self.assertLess(1130, first_done["monotonic_ns"])
            rejected = probe(run, collection=f.collection(preserve_ipc=True))
            self.assertEqual(rejected["status"], "UNVERIFIED")
            self.assertIsNone(rejected["native_batch_window"])

            # Both admissions precede the shared output frames and either BDONE on the raw tape.
            second_frames[3]["monotonic_ns"] = first_frames[3]["monotonic_ns"]
            second_frames[4]["monotonic_ns"] = first_frames[4]["monotonic_ns"]
            f.order_tape(
                "ipc",
                [
                    *first_frames[:3],
                    *second_frames[:3],
                    first_frames[3],
                    second_frames[3],
                    first_frames[4],
                    second_frames[4],
                    first_done,
                    second_done,
                ],
            )
            self.assertLess(
                max(first_admit["range"][0], second_admit["range"][0]),
                min(first_done["range"][0], second_done["range"][0]),
            )
            verdict = probe(run, collection=f.collection(preserve_ipc=True))
            self.assertEqual(verdict["status"], "PASS")
            self.assertEqual(verdict["native_batch_window"]["ref"], ref)

            # This BT is still locally ordered within its own lane but contradicts the shared IPC clock.
            second_frames[3]["monotonic_ns"] -= 1
            rejected = probe(run, collection=f.collection(preserve_ipc=True))
            self.assertEqual(rejected["status"], "UNVERIFIED")
            self.assertIsNone(rejected["native_batch_window"])

    def test_complete_warm_and_cancelled_epochs(self):
        for arm in ("seed-no-cancel", "cancel"):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as tmp:
                f = NativeFixture(Path(tmp), arm)
                seed, _, key = f.capture("cache-seed", RETRIEVAL, 1000, creation=CHECKPOINT)
                repeat, _, _ = f.capture("cache-repeat", RETRIEVAL, 2000, cached=CHECKPOINT, origin=key)
                cancelled = f.capture("cancel", "first", 3000)[0] if arm == "cancel" else None
                name = "marker-after-cancel" if cancelled else "marker-warm"
                run, _, _ = f.capture(name, RECOVERY, 5000)
                verdict = probe(
                    run, collection=f.collection(), seed_run=seed, repeat_run=repeat, cancel_run=cancelled
                )
                self.assertEqual(verdict["status"], "PASS")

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

    def test_cache_requires_pinned_boundary_creation_and_owner(self):
        for variant, expected in (
            ("exact", "PASS"),
            ("boundary", "FAIL"),
            ("wrong-owner", "FAIL"),
            ("missing-creation", "UNVERIFIED"),
        ):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                f = NativeFixture(Path(tmp), "seed-no-cancel")
                position = CHECKPOINT - 1 if variant == "boundary" else CHECKPOINT
                seed, _, bound = f.capture(
                    "cache-seed",
                    RETRIEVAL,
                    1000,
                    creation=None if variant == "missing-creation" else CHECKPOINT,
                )
                if variant == "wrong-owner":
                    bound = (*bound[:3], 5)
                repeat, _, _ = f.capture("cache-repeat", RETRIEVAL, 2000, cached=position, origin=bound)
                verdict = probe(repeat, collection=f.collection(), seed_run=seed)
                self.assertEqual(verdict["status"], expected)
                self.assertIs(verdict["requests"][0]["checks"]["marker_exact"], True)
                receipt, native = f.seal()
                altered = f.root / "oracle-alt.json"
                save(altered, f.oracle | {"cache_checkpoint_position": 1052})
                collection, reason = load_collection(receipt, native, altered)
                self.assertIsNone(collection)
                self.assertIn("sealed tokenizer oracle", reason)
                self.assertIsNone(load_collection(None, native, f.oracle_path)[0])

    def test_marker_failure_independent_of_missing_or_stale_fresh_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = NativeFixture(Path(tmp), "cold")
            run, _, _ = f.capture("marker-cold", "RECOVER-L\nIME-284", 1000)
            (row,) = probe(run)["requests"]
            self.assertEqual(row["status"], "FAIL")
            self.assertIs(row["checks"]["marker_exact"], False)
        with tempfile.TemporaryDirectory() as tmp:
            f = NativeFixture(Path(tmp), "cold")
            run, _, _ = f.capture("marker-cold", RECOVERY, 1000)
            self.assertEqual(probe(run, collection=f.collection())["status"], "PASS")
            f.arm = "seed-no-cancel"
            self.assertEqual(probe(run, collection=f.collection())["status"], "UNVERIFIED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
