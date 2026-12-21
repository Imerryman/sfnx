"""CPU fixtures for evidence validation and export. No model or CUDA device."""

import csv
import contextlib
import io
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import correlate  # noqa: E402
from correlate import API, GPU, HOST_LIMIT, LINE_LIMIT, LOSS, RECEIPT_LIMIT, Clock  # noqa: E402
from overhead import MATCH, compare  # noqa: E402


SOURCE = "0123456789abcdef"
TRACE_ID = "0123456789abcdef" * 2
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
            dict(kind="header", schema=3, pid=22, start_ticks=4, source=SOURCE, trace_id=TRACE_ID, cupti_header_api=28,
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
            dict(kind="start_ack", published_mono_ns=BASE + 30, deadline_mono_ns=BASE - 30 + 6_000_000),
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

    def run_export(self, expected, *, trailer=b"", extra=(), terminal=True, terminal_fields=None, limits=None):
        if not self.capture.exists():
            write(self.capture, self.rows)
        if trailer:
            with self.capture.open("ab") as file:
                file.write(trailer)
        if terminal:
            footer = self.rows[-1]
            reason = footer.get("reason", "STOP")
            receipt = dict(schema=3, status="FINALIZED" if reason in ("STOP", "DURATION") else "PARTIAL",
                           reason=reason, pid=22, start_ticks=4, source=SOURCE, trace_id=TRACE_ID,
                           trace_file=self.capture.name, trace_bytes=self.capture.stat().st_size)
            write(self.root / "terminal.22.json", [receipt | (terminal_fields or {})])
        out = self.root / "out"
        command = ["--capture", str(self.capture), "--host-dir", str(self.root), "--frames", str(self.frames),
                   "--out", str(out), "--run", "diag", "--arm", "profile", "--source", SOURCE,
                   "--device-uuid", "GPU-zero", "--device-uuid", "GPU-one", *extra]
        if limits:
            with patch.multiple(correlate, **limits), patch.object(sys, "argv", ["correlate.py", *command]):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    status = correlate.main()
                self.assertEqual(status, expected, stderr.getvalue())
        else:
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[1] / "correlate.py"), *command],
                text=True, capture_output=True,
            )
            self.assertEqual(result.returncode, expected, result.stderr)
            stderr = io.StringIO(result.stderr)
        return out if expected != 1 else stderr.getvalue()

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

    def test_recorder_line_limit_rejects_large_metadata_before_decode(self):
        for kind in ("header", "clock", "footer"):
            with self.subTest(kind=kind):
                index = next(i for i, row in enumerate(self.rows) if row["kind"] == kind)
                rows = self.rows.copy()
                rows[index] = rows[index] | {"unrecognized": "x" * (LINE_LIMIT // 2)}
                write(self.capture, rows)
                self.assertIn("input exceeds bounds: cuda.22.jsonl", self.run_export(1))
                self.assertFalse((self.root / "out").exists())

    def test_clock_metadata_projection_and_bounded_trailer(self):
        marker = "unrecognized-clock-extra"
        extras = {marker: {"padding": "x" * 1350}}
        clocks = [anchor("start", 0) | extras]
        clocks += [anchor("sample", offset * 100) | extras for offset in range(1, 63)]
        clocks.append(anchor("stop", 6300) | extras)
        self.rows = [row for row in self.rows if row["kind"] != "clock"]
        self.rows[0] |= extras
        self.rows[-1] |= extras
        self.rows[-1:-1] = clocks
        result = self.result(2, limits={"EXPORT_BYTES": 2500}, terminal_fields={marker: True})
        self.assertEqual(result["input_faults"]["unexpected_metadata_fields"], 67)
        self.assertEqual(result["input_faults"]["export_byte_cap"], 1)
        self.assertEqual(len(result["clock_anchors"]), 64)
        self.assertIsNone(result["clock_error"])
        self.assertNotIn(marker, json.dumps(result))
        out = self.root / "out"
        for path in out.iterdir():
            self.assertLess(path.stat().st_size, 256 << 10, path.name)
            self.assertNotIn(marker, path.read_text())
        stream_bytes = sum((out / name).stat().st_size for name in
                           ("timeline.jsonl", "timeline.csv", "resources.csv", "perfetto.json"))
        self.assertLessEqual(stream_bytes, 2500 + correlate.EXPORT_TRAILER_BYTES)
        events = json.loads((out / "perfetto.json").read_text())["traceEvents"]
        self.assertFalse(events[-1]["args"]["capture_health"]["complete"])

    def test_health_limit_produces_a_small_partial_receipt(self):
        result = self.result(2, limits={"HEALTH_BYTES": 700})
        self.assertEqual(result["reason"], "HEALTH_METADATA_LIMIT")
        self.assertEqual(result["input_faults"]["health_byte_cap"], 1)
        self.assertNotIn("clock_anchors", result)

    def test_truncated_binding_input_leaves_all_window_ownership_unset(self):
        omitted = self.window | {"window_id": "conflict", "request_ids": ["different-lane"]}
        write(self.frames, [self.window, omitted])
        protocol = (self.root / "protocol-events.jsonl").read_text().splitlines()
        out = self.run_export(2, limits={"HOST_ROWS": len(protocol) + 2})
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["input_faults"]["window_bindings_truncated"], 1)
        self.assertEqual(summary["window_binding_status"], "unavailable_host_row_cap")
        rows = [json.loads(line) for line in (out / "timeline.jsonl").read_text().splitlines()]
        self.assertEqual([row["window_id"] for row in rows if row["kind"] == "window"], ["w1"])
        activity = next(row for row in rows if row.get("name") == "target")
        self.assertNotIn("window_id", activity)
        self.assertNotIn("request_ids", activity)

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
        self.assertEqual(clock.mono[:2], [BASE, BASE + 1000])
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

    def test_finalization_required_after_healthy_footer(self):
        result = self.result(2, terminal=False)
        self.assertIn("missing_terminal_receipt", result["input_faults"])
        self.assertEqual(result["reason"], "STOP")

    def test_terminal_identity_and_exact_trace_size(self):
        result = self.result(2, terminal_fields={"trace_id": "0" * 32, "trace_bytes": 123})
        self.assertIn("invalid_terminal_receipt", result["input_faults"])

    def test_independent_flush_stall_overrides_healthy_footer(self):
        result = self.result(2, terminal_fields={"status": "PARTIAL", "reason": "FLUSH_TIMEOUT"})
        self.assertEqual(result["reason"], "FLUSH_TIMEOUT")

    def test_partial_after_visible_footer_and_no_writer_close(self):
        result = self.result(2, terminal_fields={"status": "PARTIAL", "reason": "WRITER_TIMEOUT", "trace_bytes": None})
        self.assertEqual(result["reason"], "WRITER_TIMEOUT")
        self.assertIn("partial_terminal_receipt", result["input_faults"])

    def test_ack_after_budget_is_invalid(self):
        ack = next(row for row in self.rows if row["kind"] == "start_ack")
        ack["published_mono_ns"] = ack["deadline_mono_ns"]
        self.assertIn("invalid_or_missing_start_ack", self.result(2)["input_faults"])

    def test_raw_time_does_not_shift_submillisecond_crossings_into_window(self):
        first = next(row for row in self.rows if row.get("point") == "start")
        first.update(mono_before_ns=BASE - 10, mono_after_ns=BASE + 400_000,
                     utc_mono_before_ns=BASE + 400_020, utc_mono_after_ns=BASE + 400_040)
        last = next(row for row in self.rows if row.get("point") == "stop")
        last.clear()
        last.update(anchor("stop", 2_000_000))
        last.update(mono_before_ns=BASE + 1_600_000, mono_after_ns=BASE + 2_000_010)
        window = self.window | {"monotonic_ns": BASE + 500_000, "end_monotonic_ns": BASE + 1_500_000}
        write(self.frames, [window])
        target = next(row for row in self.rows if row.get("name") == "target")
        target.update(start_ns=BASE + 450_000, end_ns=BASE + 1_550_000)
        out = self.run_export(0)
        rows = [json.loads(line) for line in (out / "timeline.jsonl").read_text().splitlines()]
        record = next(row for row in rows if row.get("name") == "target")
        self.assertEqual((record["start_mono_ns"], record["end_mono_ns"]),
                         (BASE + 450_000, BASE + 1_550_000))
        self.assertNotIn("request_ids", record)

    def test_short_resource_rows_hit_sample_limit_before_expansion(self):
        write(self.root / "samples.jsonl", [
            dict(native_pid=22, monotonic_ns=BASE + i) for i in range(8)
        ])
        result = self.result(2, limits={"RESOURCE_SAMPLES": 3})
        self.assertEqual(result["input_faults"]["resource_row_cap"], 1)
        rows = (self.root / "out" / "resources.csv").read_text().splitlines()
        self.assertLess(len(rows), 110)

    def test_unknown_gpu_and_novel_metrics_do_not_create_series(self):
        write(self.root / "samples.jsonl", [dict(
            native_pid=22, monotonic_ns=BASE + 100,
            gpus=[{"uuid": f"GPU-novel-{i}", "gpu_pct": 99} for i in range(500)] + [
                {"uuid": "GPU-zero", "unavailable": {f"unknown-{i}": 5 for i in range(500)}}],
            errors={f"unknown-{i}": "unavailable" for i in range(500)},
        )])
        result = self.result(2)
        self.assertEqual(result["input_faults"]["unknown_gpu_uuid"], 500)
        self.assertEqual(result["input_faults"]["unknown_resource_metric"], 500)
        self.assertEqual(result["input_faults"]["unknown_observer_metric"], 500)
        svg = (self.root / "out" / "pressure.svg").read_text()
        self.assertNotIn("GPU-novel", svg)
        self.assertNotIn("unknown-499", svg)

    def test_expanded_resource_point_and_series_caps(self):
        for key, limit in (("RESOURCE_POINTS", 10), ("RESOURCE_SERIES", 4)):
            faults = correlate.Counter()
            data = correlate.resources(self.root / "samples.jsonl", {"pid": 22, "start_ticks": 4},
                                       ["GPU-zero", "GPU-one"], faults)
            with patch.object(correlate, key, limit):
                rows = correlate.collect_resources(data, iter(()), faults)
            self.assertEqual(rows, [])
            self.assertEqual(faults["resource_expansion_cap"], 1)

    def test_streamed_export_byte_cap_preserves_health_and_valid_perfetto(self):
        out = self.run_export(2, limits={"EXPORT_BYTES": 2500})
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["input_faults"]["export_byte_cap"], 1)
        perfetto = json.loads((out / "perfetto.json").read_text())
        self.assertIn("capture_health", perfetto["traceEvents"][-1]["args"])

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
