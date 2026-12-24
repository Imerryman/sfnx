"""front/capture.py, the request capture (config "capture"), and its hook in Service.run."""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

from compression import zstd

from front.capture import RequestCapture
from front.frontend import ChatTemplate
from front.server import ByteTokenizer, MockEngine, Service

ROOT = Path(__file__).resolve().parents[1]
T0 = 1_700_000_000                      # 2023-11-14 22:13:20 UTC


class Clock:
    def __init__(self, t: float):
        self.t = t

    def __call__(self) -> float:
        return self.t


def read_all(d) -> list:
    rows = []
    for p in sorted(Path(d).glob("capture-*.jsonl.zst")):
        with zstd.open(p, "rt", encoding="utf-8") as f:
            rows += [json.loads(line) for line in f]
    return rows


def wait_written(c: RequestCapture, n: int, timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while c.written < n and time.monotonic() < end:
        time.sleep(0.005)
    assert c.written >= n, f"written {c.written} of {n}"


class Config(unittest.TestCase):
    def test_absent_is_off(self):
        self.assertIsNone(RequestCapture.from_config(None))

    def test_a_bad_config_stops_the_start(self):
        for cfg in ("x", [], {"max_gib": 1}, {"dir": "rel/path", "max_gib": 1}, {"dir": "/abs", "max_gib": 0},
                    {"dir": "/abs", "max_gib": -1}, {"dir": "/abs", "max_gib": True}, {"dir": "/abs", "max_gib": "8"},
                    {"dir": "/abs", "max_gib": 1, "level": 3}):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                RequestCapture.from_config(cfg)

    def test_a_good_config(self):
        with tempfile.TemporaryDirectory() as d:
            c = RequestCapture.from_config({"dir": f"{d}/cap", "max_gib": 0.5})
            try:
                self.assertEqual(c.max_bytes, 1 << 29)
                self.assertEqual(os.stat(f"{d}/cap").st_mode & 0o777, 0o700)
            finally:
                c.close()


class Writer(unittest.TestCase):
    def test_records_round_trip_through_the_compressed_file(self):
        with tempfile.TemporaryDirectory() as d:
            c = RequestCapture(d, 1 << 30, clock=Clock(T0))
            recs = [{"id": i, "prompt": list(range(i, i + 50)), "out": [7, 8], "note": "ünï"} for i in range(3)]
            for r in recs:
                c.record(r)
            c.close()
            self.assertEqual(read_all(d), recs)
            self.assertEqual(list(Path(d).glob("capture-*.jsonl")), [])          # nothing left uncompressed
            files = list(Path(d).glob("capture-*.jsonl.zst"))
            self.assertEqual(len(files), 1)
            self.assertEqual(files[0].stat().st_mode & 0o777, 0o600)
            self.assertEqual((c.written, c.dropped, c.failed), (3, 0, None))

    def test_a_new_file_each_utc_hour(self):
        with tempfile.TemporaryDirectory() as d:
            clock = Clock(T0)
            c = RequestCapture(d, 1 << 30, clock=clock)
            c.record({"n": 1})
            wait_written(c, 1)
            clock.t += 3600
            c.record({"n": 2})
            wait_written(c, 2)
            c.close()
            files = sorted(Path(d).glob("capture-*.jsonl.zst"))
            self.assertEqual([p.name for p in files], ["capture-20231114T221320.jsonl.zst",
                                                       "capture-20231114T231320.jsonl.zst"])
            self.assertEqual(read_all(d), [{"n": 1}, {"n": 2}])

    def test_the_oldest_hours_go_past_the_cap(self):
        with tempfile.TemporaryDirectory() as d:
            clock = Clock(T0)
            c = RequestCapture(d, 50_000, clock=clock)        # about two files of ~21 KB (hex of random bytes)
            for i in range(4):
                c.record({"n": i, "blob": os.urandom(20_000).hex()})
                wait_written(c, i + 1)
                clock.t += 3600
            c.close()
            self.assertEqual([r["n"] for r in read_all(d)], [2, 3])
            self.assertLessEqual(sum(p.stat().st_size for p in Path(d).glob("capture-*")), 50_000)

    def test_a_full_queue_drops_instead_of_waiting(self):
        with tempfile.TemporaryDirectory() as d:
            c = RequestCapture(d, 1 << 30, clock=Clock(T0))
            release, real = threading.Event(), c._write

            def stuck(rec):
                release.wait(10)
                real(rec)
            c._write = stuck
            t = time.monotonic()
            for i in range(RequestCapture.QUEUE_MAX + 20):
                c.record({"n": i})
            self.assertLess(time.monotonic() - t, 1.0)        # the request path never waited
            self.assertGreaterEqual(c.dropped, 19)
            release.set()
            c.close()
            self.assertEqual(len(read_all(d)) + c.dropped, RequestCapture.QUEUE_MAX + 20)

    def test_a_failing_writer_drops_says_so_once_and_recovers(self):
        with tempfile.TemporaryDirectory() as d:
            c = RequestCapture(d, 1 << 30, clock=Clock(T0))
            real, calls = c._write, [0]

            def flaky(rec):
                calls[0] += 1
                if calls[0] <= 2:
                    raise OSError("No space left on device")
                real(rec)
            c._write = flaky
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                for i in range(3):
                    c.record({"n": i})
                c.close()
            self.assertEqual(c.dropped, 2)
            self.assertIsNone(c.failed)                         # the third write worked
            self.assertEqual(out.getvalue().count("capture: writing to"), 1)
            self.assertEqual(read_all(d), [{"n": 2}])

    def test_a_previous_runs_leftovers_are_compressed_at_start(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "capture-20231114T201320.jsonl").write_text('{"left": 1}\n')
            (Path(d) / "capture-20231114T201320.jsonl.zst.part").write_bytes(b"half")
            c = RequestCapture(d, 1 << 30, clock=Clock(T0))
            c.close()
            self.assertEqual(read_all(d), [{"left": 1}])
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["capture-20231114T201320.jsonl.zst"])

    def test_a_resent_history_compresses_to_little_more_than_one_copy(self):
        history = list(range(400_000))                          # ~2.7 MB of JSON: a long conversation
        sizes = []
        for turns in (1, 4):
            with tempfile.TemporaryDirectory() as d:
                c = RequestCapture(d, 1 << 30, clock=Clock(T0))
                for k in range(turns):
                    c.record({"prompt": history + list(range(k)), "out": [k]})
                c.close()
                sizes.append(sum(p.stat().st_size for p in Path(d).glob("capture-*.jsonl.zst")))
        self.assertLess(sizes[1], 1.3 * sizes[0], sizes)


class Hook(unittest.TestCase):
    def service(self):
        tok = ByteTokenizer()
        return tok, Service(MockEngine(tok, "ok", max_context=4096), tok,
                            ChatTemplate(ROOT / "front/chat_template.jinja"))

    def test_off_by_default(self):
        _, svc = self.service()
        self.assertIsNone(svc.capture)

    def test_a_finished_request_is_captured_with_its_tokens(self):
        tok, svc = self.service()
        got = []

        class Collect:
            def record(self, rec):
                got.append(rec)
        svc.capture = Collect()
        ids = tok.encode("hi")
        kinds = [k for k, _ in svc.run(ids, False, None, 10, {"temperature": 0.6}, threading.Event())]
        self.assertIn("done", kinds)
        self.assertEqual(len(got), 1)
        rec = got[0]
        self.assertEqual((rec["v"], rec["prompt"], rec["prompt_total"]), (1, ids, len(ids)))
        self.assertTrue(tok.decode(rec["out"]).startswith("ok"), rec["out"])
        self.assertEqual((rec["sampling"], rec["max_new"]), ({"temperature": 0.6}, 10))
        for k in ("id", "time", "finish", "output_tokens", "reused", "prompt_ms", "decode_ms", "drafts_offered",
                  "drafts_accepted", "live", "model"):
            self.assertIn(k, rec)
        json.loads(json.dumps(rec))                             # what the writer will do with it

    def test_a_capture_that_fails_does_not_fail_the_request(self):
        tok, svc = self.service()
        c = RequestCapture.__new__(RequestCapture)              # a capture whose queue is broken
        c.q, c.dropped = None, 0
        svc.capture = c
        kinds = [k for k, _ in svc.run(tok.encode("hi"), False, None, 10, {}, threading.Event())]
        self.assertIn("done", kinds)
        self.assertEqual(c.dropped, 1)


if __name__ == "__main__":
    unittest.main()
