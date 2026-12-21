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
from unittest.mock import patch

from cases import CANCEL, MAYA, ORIGINAL, PLANS, RECOVERY, RETRIEVAL, encode, sha
from client import endpoint, freeze, request, save
from evidence import compare, load_collection, probe, read, verified_cancel
from grade import Observations, evaluate, extract, grade
from native import CAPTURE_FILES, CHECKPOINT
from sse import Stream, capture, decode_rate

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
        self.lease = dict(
            lease_id="fixture-lease",
            epoch="fixture-epoch",
            model=MODEL,
            context=4096,
            boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            model_pid=235,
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
        cancel_count=5,
        slot=0,
        lane=0,
    ):
        run = self.root / scenario
        plan = (
            read(run / "plan.json")
            if run.exists()
            else freeze(run, MODEL, scenario, self.lease["context"], lease=self.lease)
        )
        item = plan["groups"][0][lane]
        path = run / item["path"]
        rid = f"http-{scenario}" + (f"-{lane}" if lane else "")
        ids = self.oracle["input_ids"][item["prompt_sha256"]]
        result = http_fixture(path, item, wire(text, cached=cached, prompt=len(ids), rid=rid), start)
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
        gen = self.event(
            "command",
            start + 2,
            bound,
            source="commands",
            raw=f"GEN {item['cap']} {options}" + ",".join(map(str, ids)),
        )
        targets = list(range(7, 7 + cancel_count)) if item["disconnect"] else [4, 5, 1]
        first_count = 1 if transition else len(targets)
        first_refs = [
            self.event("target", start + 3 + i, bound, source="ipc", raw=f"T {tok}")
            for i, tok in enumerate(targets[:first_count])
        ]
        stop = None
        if item["disconnect"]:
            stop = self.event("stop", result["disconnect_ns"] + 1, bound, source="commands", raw="STOP")
        finish = "cancel" if item["disconnect"] or transition else "stop"
        terminal_ns = result["disconnect_ns"] + 3 if item["disconnect"] else start + 102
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

    def seal(self):
        assert self.first is not None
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

    def collection(self):
        receipt, sidecar = self.seal()
        collection, error = load_collection(receipt, sidecar, self.oracle_path)
        if collection is None:
            raise AssertionError(error)
        return collection


class NativeProof(unittest.TestCase):
    def test_fence_and_exact_native_cancel_count_in_current_lease(self):
        for count in (4, 5):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as tmp:
                f = NativeFixture(Path(tmp), "cancel")
                f.capture("cache-seed", RETRIEVAL, 1000, creation=CHECKPOINT)
                run, rid, _ = f.capture("cancel", "first", 2000, cancel_count=count)
                receipt, native = f.seal()
                live = f.root / "live.json"
                now = time.monotonic_ns()
                deadline = now + 5_000_000_000
                active = dict(
                    schema=2,
                    status="active",
                    lease=f.lease,
                    valid_from_ns=now - 1,
                    valid_until_ns=deadline + 1_000_000_000,
                )
                save(live, active)
                args = (run, native, f.oracle_path, receipt, live, MODEL, 4096, deadline)
                if count == 4:
                    with self.assertRaisesRegex(ValueError, "exactly five"):
                        verified_cancel(*args)
                else:
                    self.assertEqual(verified_cancel(*args), f.lease)
                    save(live, active | {"lease": f.lease | {"epoch": "another-epoch"}})
                    with self.assertRaisesRegex(ValueError, "another lease"):
                        verified_cancel(*args)
                    save(live, active)
                    fence = next(event for event in f.events if event["id"] == f.requests[rid]["fence"])
                    fence["owner"] = "wrong-native-owner"
                    f.seal()
                    with self.assertRaisesRegex(ValueError, "UNVERIFIED"):
                        verified_cancel(*args)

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

    def test_parallel_requires_observed_batch_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = NativeFixture(Path(tmp), "quality")
            run, _, first = f.capture("lanes-2", "code", 1000, lane=0, slot=0)
            _, _, second = f.capture("lanes-2", "code", 1001, lane=1, slot=1)
            self.assertEqual(probe(run, collection=f.collection())["status"], "UNVERIFIED")
            tick = 1010
            ref = f.event(
                "batch-window",
                tick,
                source="batch",
                raw=encode(
                    {"owners": [first, second], "monotonic_ns": tick, "epoch": f.lease["epoch"]}
                ).decode(),
            )
            f.batch_windows = [ref]
            verdict = probe(run, collection=f.collection())
            self.assertEqual(verdict["status"], "PASS")
            self.assertEqual(verdict["native_batch_window"]["ref"], ref)
            (group,) = verdict["native_group_metrics"]
            self.assertEqual(group["native_target_count"], 6)
            self.assertAlmostEqual(group["native_common_span_decode_tps"], 4e9 / 3)
            self.assertEqual(group["native_jain_decode_fairness"], 1.0)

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
