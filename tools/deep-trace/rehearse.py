"""No CUDA. Exercise the production driver and documented SQLite joins."""
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile

import evaluate
import load
import qualification


def fake_engine():
    print("READY\nINFO numbers=1", flush=True)
    pending = {}
    phase = None
    ticket = 0

    def flush_writers():
        nonlocal ticket
        if phase:
            for i in range(7):
                ticket += 1
                print(f"DTW {ticket} 4 .5 0 {1 + i} {1.8 + i} {1.7 + i} {2.5 + i} {1 + i} {1.7 + i}",
                      file=sys.stderr, flush=True)
        for slot, (limit, number) in pending.items():
            for i in range(12, limit):
                print(f"BT {slot} {500 + slot * 400 + i} #{number}")
            print(f"BDONE {slot} {limit} length 105 32 55 64 #{number}")
        pending.clear()

    for line in sys.stdin:
        fields = line.split()
        if fields[0] == "QUIT":
            return
        if fields[0] == "DTCAP":
            print("DTCAP", flush=True)
        if fields[0] == "DTREPLAY":
            print("DTREPLAY", flush=True)
        if fields[0] == "DTBEGIN":
            phase = fields[1]
            print(f"DTPH DTBEGIN {phase}", file=sys.stderr, flush=True)
            print("DTBEGIN", flush=True)
            if not phase.endswith("4-read"):
                flush_writers()
                sys.stdout.flush()
        if fields[0] == "DTEND":
            phase = None
            print("DTPH DTEND", file=sys.stderr, flush=True)
            print("DTEND", flush=True)
        if fields[0] == "BGEN":
            slot, limit = map(int, fields[1:3])
            number = int(re.search(r"number=(\d+)", line)[1])
            if slot == 4:
                print("sfnx: slot 4 (lane 4) admitted: prompt 191 = 0 reused + 191 read in 70 ms;",
                      file=sys.stderr, flush=True)
            print(f"DONE 0 191 1 0 length 0 0 0 #{number}")
            print(f"BADM {slot} 1 #{number}")
            for i in range(12):
                print(f"BT {slot} {500 + slot * 400 + i} #{number}")
            if slot == 4:
                print(f"BDONE {slot} 12 length 70 0 0 0 #{number}")
                flush_writers()
            else:
                pending[slot] = (limit, number)
            sys.stdout.flush()


def make_export(path, mode, case, ids):
    pid = 1 << 24
    with sqlite3.connect(path) as db:
        db.executescript("""
          CREATE TABLE StringIds (id INTEGER, value TEXT);
          INSERT INTO StringIds VALUES (1,'cudaGraphLaunch_v10000'), (2,'k_pipe_wait()'),
              (3,'k_pipe_send()'), (4,'ring_detail::pairs<4>()'), (5,'k_tier_wait_add()'),
              (6,'cudaMemcpyAsync_v3020');
          CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, globalTid INTEGER, text TEXT, textId INTEGER);
          CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME
              (start INTEGER, end INTEGER, globalTid INTEGER, correlationId INTEGER, nameId INTEGER);
          CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE
              (start INTEGER, end INTEGER, deviceId INTEGER, correlationId INTEGER, globalPid INTEGER);
          CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
              (start INTEGER, end INTEGER, deviceId INTEGER, correlationId INTEGER, globalPid INTEGER,
              demangledName INTEGER);
          CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY
              (start INTEGER, end INTEGER, deviceId INTEGER, correlationId INTEGER, globalPid INTEGER,
              bytes INTEGER);
        """)

        def mark(start, end, tid, label):
            db.execute("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,NULL)", (start, end, pid + tid, label))

        mark(1, None, 9, f"DTBEGIN capture-{case}")
        # Both stage slots can already be in flight at the capture boundary.
        mark(2, None, 9, f"DT finish {ids[0] - 2}")
        mark(3, None, 9, f"DT finish {ids[0] - 1}")
        for index, window in enumerate(ids):
            t0 = 1_000_000 + index * 7_000_000
            for device in range(8):
                stage = device // 4
                cpu = t0 + stage * 3_000_000
                gpu = cpu + 100_000
                corr = index * 16 + device + 1
                mark(cpu - 1000, cpu + 5000, device, f"DT graph {window} {stage} {device} 0 {window} 4")
                mark(cpu - 2000, cpu + 7000, device, f"DT card {window} {stage} {device}")
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?,?)",
                           (cpu, cpu + 4000, pid + device, corr, 1))
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?,?)",
                           (cpu + 5000, cpu + 6000, pid + device, corr + 10000, 6))
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?,?,?)",
                           (gpu + 2_800_000, gpu + 2_900_000, device, corr + 10000, pid, 64))
                if mode == "graph":
                    db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES (?,?,?,?,?)",
                               (gpu, gpu + 2_600_000, device, corr, pid))
                else:
                    for offset, end, name in ((0, 100_000, 2 if stage else 4), (500_000, 900_000, 5),
                                              (1_000_000, 2_600_000, 4 if stage else 3)):
                        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?)",
                                   (gpu + offset, gpu + end, device, corr, pid, name))
                if device % 4 == 0:
                    seq = window * 64 + 3
                    mark(gpu + 300_000, gpu + 850_000, 8, f"DT mailbox {stage} {seq}")
                    mark(gpu + 810_000, None, 8, f"DT reply {stage} {seq} 3 4")
            mark(t0 + 6_000_000, None, 9, f"DT finish {window}")


def self_test_fixture(out):
    probe = out / "probe"
    probe.mkdir()
    version, digest, cupti, smoke_sha = "2025.3.1.90", "a" * 64, "libcupti.so.12.9", "b" * 64
    for mode in ("graph", "node"):
        path = probe / f"smoke-{mode}.sqlite"
        with sqlite3.connect(path) as db:
            db.executescript("""
              CREATE TABLE StringIds (id INTEGER, value TEXT);
              INSERT INTO StringIds VALUES (1, 'cudaGraphLaunch_v10000'), (2, 'deep_trace_write(int*)'),
                  (3, 'deep_trace_increment(int*)');
              CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (correlationId INTEGER, nameId INTEGER);
              INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (7, 1);
              CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (bytes INTEGER);
              INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (4);
              CREATE TABLE NVTX_EVENTS (text TEXT);
              INSERT INTO NVTX_EVENTS VALUES ('deep_trace: one GV100, answer 730');
              CREATE TABLE DIAGNOSTIC_EVENT (text TEXT);
              INSERT INTO DIAGNOSTIC_EVENT VALUES ('Loaded CUPTI library: /sample/libcupti.so.12.9');
            """)
            if mode == "graph":
                db.executescript("""
                  CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE (correlationId INTEGER, start INTEGER, end INTEGER);
                  INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES (7, 1, 100);
                """)
            else:
                db.executescript("""
                  CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (correlationId INTEGER, graphNodeId INTEGER,
                      start INTEGER, end INTEGER, demangledName INTEGER);
                  INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (7, 8, 1, 50, 2), (7, 9, 51, 100, 3);
                """)
    assert qualification.verify_captures(probe, cupti)
    result = probe / "self-test.json"
    qualification.verified_checks(result, cupti)
    receipt = probe / "receipt.json"
    receipt.write_text(json.dumps({"passed": True, "tool_version": version, "package_sha256": digest,
                                   "cupti": cupti, "smoke_sha256": smoke_sha, "image": "image",
                                   "driver": "580.178.04"}))
    qualification.verify_receipt(receipt, version, digest, cupti, smoke_sha, "image", "580.178.04")
    try:
        qualification.verify_receipt(receipt, version, digest, cupti, smoke_sha, "image", "580.1")
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a different driver")
    with sqlite3.connect(probe / "smoke-node.sqlite") as db:
        db.execute("UPDATE DIAGNOSTIC_EVENT SET text='Loaded CUPTI library: /sample/libcupti.so.13.1'")
    assert not qualification.verify_captures(probe, cupti)
    with sqlite3.connect(probe / "smoke-graph.sqlite") as db:
        db.execute("DROP TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE")
    assert not qualification.verify_captures(probe, cupti)


def main():
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp)
        self_test_fixture(out)
        paths = {case: {s: [case_id + 8, s + 200, 431] for s in range(writers + int(read))}
                 for case_id, (case, (writers, read)) in enumerate(load.CASES.items())}
        for mode in ("graph", "node"):
            engine = load.Engine([sys.executable, str(Path(__file__).resolve()), "fake"],
                                 os.environ, out, out / f"{mode}.engine.log")
            try:
                load.run(mode, engine, paths, out)
            finally:
                engine.close()
            for row in map(json.loads, (out / f"{mode}.jsonl").read_text().splitlines()):
                if not row["phase"].startswith("capture"):
                    continue
                ids = [int(w[0]) for w in row["windows"]]
                assert len(ids) == 7
                make_export(out / f"{mode}-{row['case']}.sqlite", mode, row["case"], ids)

        assert evaluate.report(out)
        summary = json.loads((out / "evaluation.json").read_text())
        assert len(summary["classes"]) == 10
        assert all(entry["status"] == "within 10%" for entry in summary["classes"])
        assert any(entry["decision"] == "test win-glue-graph" for entry in summary["classes"])
        windows = [json.loads(row) for row in (out / "windows.jsonl").read_text().splitlines()]
        assert any(row["cpu_jobs"] and row["copies"] for row in windows)
        assert any(row["peer_waits"] and row["expert_wait_candidates"] for row in windows)
        with sqlite3.connect(out / "graph-1.sqlite") as db:
            # Its last otherwise complete window belongs to the after-control,
            # which begins before the profiler's interval ends.
            db.executemany("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,NULL)",
                           [(0, 50_000_000, (1 << 24) + 9, "deep_trace_capture"),
                            (42_100_000, None, (1 << 24) + 9, "DTEND"),
                            (42_500_000, None, (1 << 24) + 9, "DTBEGIN after-1")])
        assert evaluate.report(out)
        summary = json.loads((out / "evaluation.json").read_text())
        one = [entry for entry in summary["classes"] if entry["case"] == "1"]
        assert all(entry["joined_windows"] == 6 and entry["status"] == "not trustworthy"
                   and entry["inflation"]["traced_controls"] == ["after-1"] for entry in one)
        data_file = out / "graph.jsonl"
        data = [json.loads(line) for line in data_file.read_text().splitlines()]
        for row in data:
            if row["phase"] == "capture-4":
                for window in row["windows"]:
                    window[2] *= 1.12
        data_file.write_text("".join(json.dumps(row) + "\n" for row in data))
        assert evaluate.report(out)
        summary = json.loads((out / "evaluation.json").read_text())
        assert any(entry["case"] == "4" and entry["status"] == "not trustworthy" and
                   entry["decision"] == "undecided" for entry in summary["classes"])
        (out / "graph-1.sqlite").unlink()
        assert not evaluate.report(out)
    print("No-GPU load, repeated capture protocol, five SQLite exports, 10% gate and missing export passed")


if __name__ == "__main__":
    if sys.argv[1:] == ["fake"]:
        fake_engine()
    else:
        main()
