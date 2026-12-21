"""CPU fixture for the complete and lossy evidence paths. No model or CUDA device."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from correlate import API, GPU, LOSS, Clock  # noqa: E402
from overhead import MATCH, compare  # noqa: E402


SOURCE = "0123456789abcdef"
BASE = 10_000_000_000
WALL = 1_800_000_000_000_000_000


def anchor(point, cupti, offset):
    mono = BASE + offset
    return dict(kind="clock", point=point, cupti_ns=cupti, mono_before_ns=mono - 10, mono_after_ns=mono + 10,
                utc_ns=WALL + offset, utc_mono_before_ns=mono - 10, utc_mono_after_ns=mono + 10)


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class TraceFixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        write(self.root / "native-start.json", [{"pid": 22, "start_ticks": 4, "environment": {"SECRET": "PRIVATE"}}])
        self.frames = self.root / "frames.jsonl"
        write(self.frames, [
            dict(kind="window", name="shared-target", native_pid=22, monotonic_ns=BASE + 200,
                 end_monotonic_ns=BASE + 1200, window_id="w1", ticket=3, stage=1,
                 request_ids=["lane-a", "lane-b"], correlation=8, device=4, context=9, stream=7),
            dict(kind="counter", name="verify", native_pid=22, monotonic_ns=BASE + 1200,
                 window_id="w1", accepted_length=2, committed=3, cycle_ns=900),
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
        write(self.root / "samples.jsonl", [
            dict(native_pid=22, monotonic_ns=BASE + 300, phase="decode",
                 native={"pid": 22, "start_ticks": 4, "rss_bytes": 100},
                 gpus=[{"uuid": "GPU-known", "gpu_pct": 90, "unavailable": {"power": "unsupported"}}]),
        ])
        self.capture = self.root / "cuda.22.jsonl"
        common = dict(start_ns=1200, end_ns=2100, device=4, context=9, stream=7, correlation=8,
                      graph_id=10, graph_node_id=2**63 + 1)
        self.rows = [
            dict(kind="header", schema=1, pid=22, start_ticks=4, source=SOURCE),
            *(dict(kind="activity_status", activity=kind, status=0) for kind in sorted(GPU | API)),
            anchor("start", 1000, 0),
            dict(kind="kernel", name="target", **common),
            dict(kind="peer_copy", bytes=32, src_device=4, dst_device=5, **(common | {"correlation": 9})),
            dict(kind="runtime", name="cudaGraphLaunch", start_ns=1200, end_ns=1240, correlation=8, tid=25),
            dict(kind="memset", bytes=48, **(common | {"graph_id": 0, "graph_node_id": 0})),
            anchor("stop", 3000, 2000),
            dict(kind="footer", reason="stop", activity_records=4, **dict.fromkeys(LOSS, 0)),
        ]

    def run_export(self, expected, *, rows=None, truncated=False):
        write(self.capture, self.rows if rows is None else rows)
        if truncated:
            with self.capture.open("a") as file:
                file.write('{"kind":"foo')
        out = self.root / "out"
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parents[1] / "correlate.py"),
             "--capture", str(self.capture), "--host-dir", str(self.root), "--frames", str(self.frames),
             "--out", str(out), "--run", "diag", "--arm", "profile", "--source", SOURCE,
             "--device-uuid", "GPU-known"], text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, expected, result.stderr)
        return out

    def test_overlap_and_exports(self):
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
        terminals = [row["request_id"] for row in timeline if row.get("name") == "BDONE"]
        self.assertEqual(terminals, ["lane-a", "lane-b"])
        sample = next(row for row in timeline if row["kind"] == "resource")
        self.assertEqual(sample["metrics"]["gpu0.gpu_pct"], 90)
        self.assertNotIn("gpu0.power_mw", sample["metrics"])
        self.assertNotIn("PRIVATE", (out / "timeline.jsonl").read_text())
        self.assertTrue(json.loads((out / "perfetto.json").read_text())["traceEvents"])
        with (out / "resources.csv").open(newline="") as file:
            self.assertIn("gpu0.gpu_pct", [row["metric"] for row in csv.DictReader(file)])
        for name in ("waterfall", "gpu", "pressure", "counters"):
            ElementTree.parse(out / f"{name}.svg")

    def test_loss_and_byte_cap(self):
        self.rows[-1].update(reason="byte_limit", cupti_dropped=3, discarded=15)
        out = self.run_export(2)
        summary = json.loads((out / "summary.json").read_text())
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["loss"]["cupti_dropped"], 3)
        self.assertEqual(summary["loss"]["discarded"], 15)

    def test_truncated_capture(self):
        out = self.run_export(2, rows=self.rows[:-1], truncated=True)
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["reason"], "missing_footer")

    def test_unsupported_kind(self):
        next(row for row in self.rows if row.get("activity") == "peer_copy")["status"] = 23
        out = self.run_export(2)
        self.assertEqual(json.loads((out / "summary.json").read_text())["activity_status"]["peer_copy"], 23)

    def test_paired_overhead(self):
        out = self.run_export(0)
        health = json.loads((out / "summary.json").read_text())
        lane = dict(output_sha256="a" * 64, completion_tokens=4, accepted=2, offered=3,
                    started_ns=BASE + 20, first_content_ns=BASE + 100,
                    last_content_ns=BASE + 900, ended_ns=BASE + 1000)
        off = dict.fromkeys(MATCH, "b" * 64) | dict(collector="off", lanes=[lane])
        on = off | dict(collector="cupti_node", native_pid=22, native_start_ticks=4,
                        lanes=[lane | {"last_content_ns": BASE + 1100, "ended_ns": BASE + 1200}])
        result = compare(off, on, health)
        self.assertTrue(result["profile_complete_for_request"])
        self.assertAlmostEqual(result["relative_rate_change_pct"], -20)
        self.assertFalse(result["performance_eligible"])
        with self.assertRaisesRegex(ValueError, "outputs or counters differ"):
            compare(off, on | {"lanes": [lane | {"offered": 4}]}, health)

    def test_invalid_clock_and_wall_step(self):
        clock = Clock([anchor("start", 1000, 0), anchor("stop", 3000, 2000) | {"utc_ns": WALL + 10_000_000}])
        self.assertEqual(clock.monotonic(1100), BASE + 100)
        self.assertIsNone(clock.wall(BASE + 100))
        with self.assertRaisesRegex(ValueError, "disagree"):
            Clock([anchor("start", 1000, 0), anchor("stop", 3000, 2_000_000)])


if __name__ == "__main__":
    unittest.main()
