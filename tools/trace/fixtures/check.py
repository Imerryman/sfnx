"""CPU fixtures for evidence validation and export. No model or CUDA device."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from correlate import API, GPU, HOST_LIMIT, LINE_LIMIT, LOSS, RECEIPT_LIMIT, Clock  # noqa: E402
from overhead import MATCH, compare  # noqa: E402


SOURCE = "0123456789abcdef"
BASE = 10_000_000_000
WALL = 1_800_000_000_000_000_000


def anchor(point, offset, *, wall_extra=0):
    mono = BASE + offset
    return dict(kind="clock", point=point, cupti_ns=mono, mono_before_ns=mono - 10, mono_after_ns=mono + 10,
                utc_ns=WALL + offset + 30 + wall_extra, utc_mono_before_ns=mono + 20, utc_mono_after_ns=mono + 40)


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class TraceFixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.native = self.root / "native-start.json"
        write(self.native, [{"pid": 22, "start_ticks": 4, "environment": {"SECRET": "PRIVATE"}}])
        ctx = dict(native_pid=22, native_start_ticks=4, run="diag", arm="profile",
                   launch_receipt_sha256=sha256(self.native.read_bytes()).hexdigest())
        self.frames = self.root / "frames.jsonl"
        self.window = dict(kind="window", name="shared-target", monotonic_ns=BASE + 200,
                           end_monotonic_ns=BASE + 1200, window_id="w1", ticket=3, stage=1,
                           request_ids=["lane-a", "lane-b"], correlation=8, device=0, context=9, stream=7, **ctx)
        write(self.frames, [
            self.window, dict(kind="counter", name="verify", monotonic_ns=BASE + 1200, window_id="w1",
                              accepted_length=2, committed=3, cycle_ns=900, **ctx),
        ])
        tape = []
        for t, kind, fields in (
            (2, "http-open", dict(id="lane-a")), (3, "http-open", dict(id="lane-b")),
            (4, "send", dict(id="lane-a", op="BGEN", slot=0)),
            (5, "recv", dict(op="DONE", fields=["1", "12", "0", "0", "stop", "0", "0", "0"])),
            (6, "recv", dict(op="BADM", fields=["0", "1"])),
            (7, "send", dict(id="lane-b", op="BGEN", slot=1)),
            (8, "recv", dict(op="DONE", fields=["1", "12", "0", "0", "stop", "0", "0", "0"])),
            (9, "recv", dict(op="BADM", fields=["1", "1"])),
            (1300, "recv", dict(op="BDONE", fields=["0", "3", "length", "0", "2", "3", "2"])),
            (1350, "recv", dict(op="BDONE", fields=["1", "4", "stop", "0", "2", "4", "2"])),
        ):
            tape.append(dict(kind=kind, monotonic_ns=BASE + t, **fields))
        write(self.root / "protocol-events.jsonl", tape)
        write(self.root / "phase-events.jsonl", [dict(native_pid=22, monotonic_ns=BASE, phase="decode")])
        sample = dict(native_pid=22, monotonic_ns=BASE + 300, phase="decode",
                      native={"pid": 22, "start_ticks": 4, "rss_bytes": 100},
                      gpus=[{"uuid": "GPU-zero", "gpu_pct": 90, "resolution_ns": {"gpu_pct": 1_000_000},
                             "unavailable": {"power_mw": "unsupported"}}])
        write(self.root / "samples.jsonl", [
            sample, sample | {"monotonic_ns": BASE + 600, "gpus": [], "errors": {"gpus": "sample failed"}},
            sample | {"monotonic_ns": BASE + 900},
        ])
        self.capture = self.root / "cuda.22.jsonl"
        common = dict(start_ns=BASE + 200, end_ns=BASE + 1100, device=0, context=9, stream=7, correlation=8,
                      graph_id=10, graph_node_id=2**63 + 1)
        api = dict(start_ns=BASE + 200, end_ns=BASE + 240, api_pid=22, correlation=8, tid=25, cbid=2, result=0)
        self.rows = [
            dict(kind="header", schema=2, pid=22, start_ticks=4, source=SOURCE, cupti_header_api=28,
                 cupti_runtime_api=28, max_ms=6, file_limit_bytes=128 << 20, client_buffer_count=16,
                 client_buffer_bytes=1 << 20, queue_limit=8, timestamp_clock="CLOCK_MONOTONIC",
                 timestamp_unit="ns", tid_type="linux_gettid", cuda_graph_mode="node_activity",
                 graph_id_scope="native_process"),
            dict(kind="clock_setup", timestamp_status=0, tid_status=0, read_tid_status=0, tid_type=1),
            *(dict(kind="buffer_limit", attribute=key, value=value, status=0) for key, value in
              (("device_bytes", 1 << 20), ("device_pool_limit", 8), ("device_preallocate", 2))),
            dict(kind="armed", unix_ns=WALL - 20),
            *(dict(kind="activity_status", activity=kind, status=0) for kind in sorted(GPU | API)),
            dict(kind="budget", first_enable_mono_ns=BASE - 30, deadline_mono_ns=BASE - 30 + 6_000_000),
            anchor("start", 0),
            dict(kind="kernel", name="target", **common),
            dict(kind="kernel", name="stage-two", **(common | {"device": 1, "start_ns": BASE + 300})),
            dict(kind="peer_copy", bytes=32, src_device=0, dst_device=1, src_context=9, dst_context=10,
                 copy_kind=1, **(common | {"correlation": 9})),
            dict(kind="runtime", name="cudaGraphLaunch", **api),
            dict(kind="driver", name="cuGraphLaunch", **(api | {"start_ns": BASE + 150})),
            dict(kind="memset", bytes=48, **(common | {"graph_id": 0, "graph_node_id": 0})),
            anchor("stop", 2000),
            dict(kind="footer", reason="STOP", activity_records=6, capped=False, **dict.fromkeys(LOSS, 0)),
        ]

    def run_export(self, expected, *, trailer=b"", extra=()):
        if not self.capture.exists():
            write(self.capture, self.rows)
        if trailer:
            with self.capture.open("ab") as file:
                file.write(trailer)
        out = self.root / "out"
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parents[1] / "correlate.py"),
             "--capture", str(self.capture), "--host-dir", str(self.root), "--frames", str(self.frames),
             "--out", str(out), "--run", "diag", "--arm", "profile", "--source", SOURCE,
             "--device-uuid", "GPU-zero", "--device-uuid", "GPU-one", *extra], text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, expected, result.stderr)
        return out if expected != 1 else result.stderr

    def result(self, expected, **kwargs):
        return json.loads((self.run_export(expected, **kwargs) / "summary.json").read_text())

    def test_out_of_order_delivery_overlap_and_unavailable_exports(self):
        out = self.run_export(0)
        timeline = [json.loads(line) for line in (out / "timeline.jsonl").read_text().splitlines()]
        kernel = next(row for row in timeline if row["kind"] == "kernel")
        self.assertEqual(kernel["request_ids"], ["lane-a", "lane-b"])
        self.assertEqual((kernel["stage"], kernel["ticket"]), (1, 3))
        self.assertNotIn("request_id", kernel)
        copy = next(row for row in timeline if row["kind"] == "peer_copy")
        self.assertNotIn("request_ids", copy)
        self.assertEqual(kernel["start_mono_ns"], BASE + 200)
        self.assertEqual(kernel["utc_ns"], WALL + 200)
        self.assertEqual(kernel["graph_node_id"], str(2**63 + 1))
        self.assertEqual([row["request_id"] for row in timeline if row.get("name") == "BDONE"], ["lane-a", "lane-b"])
        self.assertEqual(next(row for row in timeline if row["kind"] == "runtime")["tid_type"], "linux_gettid")
        self.assertNotIn("PRIVATE", (out / "timeline.jsonl").read_text())
        events = json.loads((out / "perfetto.json").read_text())["traceEvents"]
        gaps = [row for row in events if row.get("name") == "resource sample"]
        self.assertEqual(gaps[0]["args"]["unavailable"]["gpu0.power_mw"], "unsupported")
        self.assertEqual(gaps[0]["args"]["resolution_ns"]["gpu0.gpu_pct"], 1_000_000)
        self.assertIsNone(gaps[0]["args"]["resolution_ns"]["native.rss_bytes"])
        self.assertEqual(gaps[1]["args"]["unavailable"]["gpu0.gpu_pct"], "sample failed")
        with (out / "resources.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertIn("unsupported", [row["unavailable"] for row in rows if row["metric"] == "gpu0.power_mw"])
        self.assertIn("unknown", [row["resolution_ns"] for row in rows if row["metric"] == "native.rss_bytes"])
        for name in ("waterfall", "gpu", "pressure", "counters"):
            svg = ElementTree.parse(out / f"{name}.svg")
            self.assertIn('"complete":true', svg.find(".//{http://www.w3.org/2000/svg}desc").text)
        pressure = (out / "pressure.svg").read_text()
        self.assertNotIn("<path", pressure)
        self.assertIn("sample failed", pressure)

    def test_loss_and_byte_cap(self):
        self.rows[-1].update(reason="BYTE_LIMIT", capped=True, cupti_dropped=3,
                             queue_dropped_buffers=2, queue_dropped_bytes=2048, discarded=15)
        summary = self.result(2)
        self.assertTrue(summary["capped"])
        self.assertEqual(summary["loss"]["cupti_dropped"], 3)
        self.assertEqual(summary["loss"]["queue_dropped_buffers"], 2)

    def test_trailing_partial_after_healthy_footer(self):
        self.assertEqual(self.result(2, trailer=b'{"kind":"foo')["input_faults"]["unterminated_record"], 1)

    def test_trailing_complete_after_healthy_footer(self):
        self.assertEqual(self.result(2, trailer=b'{"kind":"armed"}\n')["input_faults"]["record_after_footer"], 1)

    def test_malformed_capture_and_invalid_footer(self):
        self.rows[-1].update(activity_records=True, cupti_dropped=-1)
        self.assertEqual(self.result(2, trailer=b'{malformed}\n')["input_faults"],
                         {"malformed_record": 1, "invalid_footer": 1})

    def test_unsupported_kind(self):
        next(row for row in self.rows if row.get("activity") == "peer_copy")["status"] = 23
        self.assertEqual(self.result(2)["activity_status"]["peer_copy"], 23)

    def test_missing_expected_device_and_filtered_transfer(self):
        next(row for row in self.rows if row.get("name") == "stage-two")["device"] = 0
        next(row for row in self.rows if row["kind"] == "peer_copy")["start_ns"] = BASE + 3000
        next(row for row in self.rows if row["kind"] == "peer_copy")["end_ns"] = BASE + 3500
        summary = self.result(2)
        self.assertEqual(summary["missing_kernel_devices"], [1])
        self.assertEqual(summary["filtered_records"]["peer_copy.outside_interval"], 1)
        self.assertIn("memcpy_or_peer_copy", summary["missing_activity"])

    def test_invalid_activity_cannot_pass_coverage(self):
        next(row for row in self.rows if row["kind"] == "runtime")["tid"] = True
        summary = self.result(2)
        self.assertEqual(summary["filtered_records"]["runtime.invalid_schema"], 1)
        self.assertIn("runtime", summary["missing_activity"])

    def test_clipped_interval_never_attaches_window(self):
        next(row for row in self.rows if row.get("name") == "target")["start_ns"] = BASE - 20
        write(self.frames, [self.window | {"monotonic_ns": BASE}])
        out = self.run_export(2)
        timeline = [json.loads(line) for line in (out / "timeline.jsonl").read_text().splitlines()]
        kernel = next(row for row in timeline if row.get("name") == "target")
        self.assertTrue(kernel["clipped_to_capture"])
        self.assertEqual(kernel["original_start_cupti_ns"], BASE - 20)
        self.assertNotIn("request_ids", kernel)

    def test_crossing_second_bound_window_unsets_ownership(self):
        write(self.frames, [self.window, self.window | {"monotonic_ns": BASE + 1000,
                                                       "end_monotonic_ns": BASE + 1500, "window_id": "w2"}])
        out = self.run_export(0)
        timeline = [json.loads(line) for line in (out / "timeline.jsonl").read_text().splitlines()]
        kernel = next(row for row in timeline if row.get("name") == "target")
        self.assertNotIn("request_ids", kernel)

    def test_pid_reuse_sidecar_rejected(self):
        write(self.frames, [self.window | {"native_start_ticks": 3}])
        self.assertIn("frame launch receipt differs", self.run_export(1))

    def test_rebound_receipt_sidecar_rejected(self):
        write(self.native, [{"pid": 22, "start_ticks": 4, "changed": True}])
        self.assertIn("frame launch receipt differs", self.run_export(1))

    def test_decreasing_host_sidecar_rejected(self):
        write(self.frames, [self.window, self.window | {"monotonic_ns": BASE + 100}])
        self.assertIn("decreasing host timestamp", self.run_export(1))

    def test_oversize_line_rejected(self):
        self.capture.write_bytes(b"a" * (LINE_LIMIT + 1))
        self.assertIn("input exceeds bounds", self.run_export(1))

    def test_oversize_receipt_rejected(self):
        self.native.write_bytes(b" " * (RECEIPT_LIMIT + 1))
        self.assertIn("input exceeds bounds: native-start.json", self.run_export(1))

    def test_aggregate_host_bound(self):
        for name in ("samples.jsonl", "phase-events.jsonl"):
            with (self.root / name).open("wb") as file:
                file.truncate(HOST_LIMIT // 2)
        self.assertIn("aggregate host input exceeds bounds", self.run_export(1))

    def test_wall_step_and_backwards_anchors(self):
        clock = Clock([anchor("start", 0), anchor("sample", 1000), anchor("stop", 2000, wall_extra=10_000_000)])
        self.assertEqual(clock.monotonic(BASE + 1100), BASE + 1100)
        self.assertEqual(clock.wall(BASE + 500), WALL + 500)
        self.assertIsNone(clock.wall(BASE + 1500))
        self.assertEqual(clock.utc_steps, [1])
        with self.assertRaisesRegex(ValueError, "non-increasing"):
            Clock([anchor("start", 0), anchor("sample", 1800), anchor("stop", 1700)])
        with self.assertRaisesRegex(ValueError, "too wide"):
            Clock([anchor("start", 0) | {"mono_before_ns": BASE - 1_000_001}, anchor("stop", 2000)])
        with self.assertRaisesRegex(ValueError, "outside its"):
            Clock([anchor("start", 0) | {"cupti_ns": BASE // 1000}, anchor("stop", 2000)])

    def test_timestamp_units_and_tid_type_reject_unproven_clock(self):
        self.rows[0].update(timestamp_unit="us", tid_type="pthread_self")
        self.assertEqual(self.result(2)["clock_error"], "monotonic clock or Linux TID setup unverified")

    def test_independent_flush_stall_receipt_overrides_healthy_footer(self):
        write(self.root / "partial.22.json", [dict(status="PARTIAL", reason="FLUSH_TIMEOUT", pid=22, start_ticks=4)])
        self.assertEqual(self.result(2)["reason"], "FLUSH_TIMEOUT")

    def test_paired_overhead_and_native_drain(self):
        health = self.result(0)
        lane = dict(output_sha256="a" * 64, completion_tokens=4, accepted=2, offered=3,
                    started_ns=BASE + 50, first_content_ns=BASE + 100,
                    last_content_ns=BASE + 900, ended_ns=BASE + 1000)
        off = dict.fromkeys(MATCH, "b" * 64) | dict(collector="off", lanes=[lane],
                                                    native_drain_complete=True, native_drained_ns=BASE + 1500)
        on = off | dict(collector="cupti_node", native_pid=22, native_start_ticks=4,
                        lanes=[lane | {"last_content_ns": BASE + 1100, "ended_ns": BASE + 1200}])
        result = compare(off, on, health)
        self.assertTrue(result["profile_complete_for_request"])
        self.assertAlmostEqual(result["relative_rate_change_pct"], -20)
        self.assertFalse(result["performance_eligible"])
        with self.assertRaisesRegex(ValueError, "outputs or counters differ"):
            compare(off, on | {"lanes": [lane | {"offered": 4}]}, health)
        with self.assertRaisesRegex(ValueError, "native drain"):
            compare(off, on | {"native_drain_complete": False}, health)


if __name__ == "__main__":
    unittest.main()
