"""CPU-only regressions for phase admission and actual analyzer export outcomes."""

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import capture_phase as phase  # noqa: E402
import check as analyzer_fixture  # noqa: E402

S = 10**9
UUIDS = [f"GPU-fixture-{device}" for device in range(6)]


def raw_json(path, value):
    path.write_text(json.dumps(value) + "\n")


def load(path):
    return json.loads(path.read_text())


def admission():
    now = time.monotonic_ns()
    return {
        "schema": 1, "run": "cpu-fixture", "arm": phase.ARM, "image": phase.IMAGE,
        "native_source": phase.NATIVE_SOURCE, "publication_sha256": phase.PUBLICATION_SHA,
        "native_manifest_sha256": "a" * 64, "runner_sha256": phase.file_sha(Path(phase.__file__)),
        "profiler_libraries": phase.LIBRARIES,
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "namespaces": phase.clock_identity(Path("/proc/self")), "cuda_uuid_order": UUIDS,
        "idle": {"idle": True, "memory": "\n".join(f"{uuid}, 0" for uuid in UUIDS), "compute_apps": ""},
        "issued_monotonic_ns": now - S,
        "host_term_monotonic_ns": now + 1201 * S, "payload_term_monotonic_ns": now + 1200 * S,
        "cutoff_monotonic_ns": now + 1650 * S,
    }


class AdmissionFixture(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {
            "DS41_GPU_UUIDS": ",".join(UUIDS), "CUDA_VISIBLE_DEVICES": ",".join(UUIDS), "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        })
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.receipt = admission()
        self.queue = SimpleNamespace(inputs=SimpleNamespace(UUIDS=",".join(UUIDS)))

    def test_earlier_watchdog_protects_teardown_and_restore(self):
        work, teardown = phase.verify_admission(self.queue, self.receipt, "cpu-fixture")
        self.assertEqual(teardown, self.receipt["payload_term_monotonic_ns"] - phase.EXIT_S * S)
        self.assertEqual(work, teardown - phase.TEARDOWN_S * S)
        earlier_host = self.receipt["payload_term_monotonic_ns"] - 2 * S
        _, teardown = phase.verify_admission(
            self.queue, self.receipt | {"host_term_monotonic_ns": earlier_host}, "cpu-fixture",
        )
        self.assertEqual(teardown, earlier_host - phase.EXIT_S * S)

    def test_missing_wrong_and_stale_admission(self):
        for changes in (
            {"native_manifest_sha256": None}, {"publication_sha256": "b" * 64}, {"run": "wrong"},
            {"runner_sha256": "b" * 64}, {"namespaces": {}}, {"boot_id": "stale"}, {"cuda_uuid_order": UUIDS[::-1]},
            {"idle": self.receipt["idle"] | {"compute_apps": "foreign, 123"}},
            {"idle": self.receipt["idle"] | {"memory": self.receipt["idle"]["memory"].replace(", 0", ", 1", 1)}},
            {"issued_monotonic_ns": max(1, time.monotonic_ns() - 61 * S)},
            {"cutoff_monotonic_ns": self.receipt["host_term_monotonic_ns"] + 359 * S},
            {"payload_term_monotonic_ns": time.monotonic_ns() + 100 * S},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                phase.verify_admission(self.queue, self.receipt | changes, "cpu-fixture")

    def test_local_idle_refusal_blocks_frontend_at_runner_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner = SimpleNamespace(
                benchmark=SimpleNamespace(OUT=root, save=raw_json,
                                          require_idle=lambda *_a, **_kw: (_ for _ in ()).throw(
                                              RuntimeError("fixture idle refusal"))),
                inputs=self.queue.inputs, TREE=root, CONTROLS={phase.ARM: {"FNX_TIER_ADMIT": "0"}},
                frozen_inputs=lambda: ({}, {}, {}, {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}),
            )
            work, teardown = phase.verify_admission(runner, self.receipt, "cpu-fixture")
            with patch.object(sys, "argv", ["capture_phase.py", "run", "--run", "cpu-fixture"]), patch.object(
                    phase, "verify_r5_mounts"), patch.object(phase, "load_r5", return_value=runner), patch.object(
                    phase, "read_admission", return_value=(self.receipt, "b" * 64, work, teardown)), patch.object(
                    phase, "verified_publication", return_value={}), patch.object(
                    phase, "verify_phase_paths"), patch.object(phase.subprocess, "Popen") as spawn:
                with self.assertRaisesRegex(RuntimeError, "fixture idle refusal"):
                    phase.main()
                spawn.assert_not_called()


class OutcomeFixture(unittest.TestCase):
    def outcome(self, mode):
        evidence = Path(self.enterContext(tempfile.TemporaryDirectory()))
        directory = evidence / phase.ARM
        directory.mkdir()
        trace = evidence / "trace-output"
        trace.mkdir()
        example = analyzer_fixture.TraceFixture()
        example.setUp()
        self.addCleanup(example.doCleanups)
        for name in ("native-start.json", "phase-events.jsonl", "protocol-events.jsonl"):
            shutil.copyfile(example.root / name, directory / name)
        native = load(directory / "native-start.json")
        recording = phase.Recording(trace, directory, native)
        rows = example.rows
        rows[0].update(source=phase.RECORDER_SOURCE, max_ms=6000)
        for row in rows:
            if row["kind"] == "budget":
                deadline = row["first_enable_mono_ns"] + phase.CAPTURE_NS
                row["deadline_mono_ns"] = deadline
            elif row["kind"] == "start_ack":
                row["deadline_mono_ns"] = deadline
        activities = analyzer_fixture.GPU | analyzer_fixture.API
        if mode == "empty":
            rows = [row for row in rows if row["kind"] not in activities]
        else:
            kernel = next(row for row in rows if row["kind"] == "kernel")
            rows[-2:-2] = [kernel | {"device": device} for device in range(2, 6)]
        rows[-1]["activity_records"] = sum(row["kind"] in activities for row in rows)
        analyzer_fixture.write(recording.file, rows)
        recording.prelude()
        recording.started = True

        def publish():
            raw_json(recording.receipt, {
                "schema": 3, "source": phase.RECORDER_SOURCE, "trace_id": recording.identity,
                "status": "PARTIAL" if mode == "partial" else "FINALIZED",
                "reason": "FLUSH_TIMEOUT" if mode == "partial" else "STOP",
                "pid": native["pid"], "start_ticks": native["start_ticks"],
                "trace_file": recording.file.name, "trace_bytes": None if mode == "partial" else recording.file.stat().st_size,
            })

        def shutdown(*, deadline):
            if mode == "failed-teardown":
                raw_json(directory / "teardown.json", {"status": "failed", "errors": ["fixture teardown failure"]})
                raise RuntimeError("fixture teardown failure")
            raw_json(directory / "teardown.json", {"status": "clean", "errors": []})

        if mode != "late-ack":
            publish()
        phase_result = {
            "cases": {"uncached-2": {"dispatch_mono_ns": analyzer_fixture.BASE + 200,
                                    "native_drained_ns": analyzer_fixture.BASE + 1700}},
            "drain_within_requested_budget": True, "overhead_eligible": False, "performance_eligible": False,
        }
        now = time.monotonic_ns()
        args = (SimpleNamespace(save=raw_json), directory, phase_result,
                SimpleNamespace(mark=lambda *_: None, close=lambda: None),
                SimpleNamespace(server=SimpleNamespace(poll=lambda: None), shutdown=shutdown),
                recording, now - 1 if mode == "late-ack" else now + S, now + 2 * S)
        if mode == "failed-teardown":
            with self.assertRaisesRegex(RuntimeError, "fixture teardown failure"):
                phase.finish_phase(*args)
        else:
            phase.finish_phase(*args)
        if mode == "late-ack":
            publish()
        raw_json(directory / "capture-provenance.json", {
            "run": "synthetic-activity", "owner_ack": {"native": native},
            "cuda_uuid_order": ["GPU-zero", "GPU-one", *UUIDS[2:]],
        })
        dest = evidence / "export"
        rc = phase.export(evidence, dest)
        actual = load(dest / "profiled-request-coverage.json")
        self.assertFalse(actual["performance_eligible"] or actual["overhead_eligible"])
        return rc, actual, load(directory / "capture-phase.json")

    def test_complete_requires_all_three_independent_outcomes(self):
        rc, report, recorded = self.outcome("complete")
        self.assertEqual((rc, report["status"], recorded["status"]), (0, "COMPLETE", "RECORDED_AWAITING_COVERAGE"))
        self.assertTrue(report["online_finalized_receipt_matches"] and report["clean_teardown_receipt_matches"])

    def test_late_ack_does_not_upgrade_online_timeout(self):
        rc, report, _ = self.outcome("late-ack")
        self.assertEqual((rc, report["online"]["status"], report["analyzer"]["status"]), (2, "deadline_expired", "complete"))
        self.assertFalse(report["online_finalized_receipt_matches"])

    def test_failed_teardown_does_not_upgrade_offline(self):
        rc, report, recorded = self.outcome("failed-teardown")
        self.assertEqual((rc, recorded["status"], report["teardown"]["status"]), (2, "PARTIAL", "failed"))
        self.assertTrue(report["online_finalized_receipt_matches"] and report["cuda_trace_complete"])

    def test_finalized_empty_trace_is_partial(self):
        rc, report, _ = self.outcome("empty")
        self.assertEqual((rc, report["analyzer"]["status"]), (2, "partial"))
        self.assertTrue(report["online_finalized_receipt_matches"])
        self.assertFalse(report["cuda_trace_complete"])

    def test_partial_receipt_preserves_partial_export(self):
        rc, report, _ = self.outcome("partial")
        self.assertEqual((rc, report["status"], report["online"]["receipt"]["status"]), (2, "PARTIAL", "PARTIAL"))


if __name__ == "__main__":
    os.umask(0o077)
    unittest.main()
