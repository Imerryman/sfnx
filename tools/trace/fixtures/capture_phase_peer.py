"""Exercise the phase with the pinned 1843 frontend and reviewed R5 CPU IPC peer."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
import importlib.util
import json
import mmap
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import time
import urllib.error
from unittest.mock import patch

SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT.parents[1]))
import capture_phase as phase  # noqa: E402

MAPPED_FILES = ("libcupti_capture.so", "libcupti.so.12")


def read(path):
    return json.loads(path.read_text())


def write(path, value, mode=0o600):
    direct = path.with_name(path.name + ".tmp")
    direct.write_text(json.dumps(value) + "\n")
    direct.chmod(mode)
    direct.rename(path)


def refuses(error, operation, *args, **kwargs):
    try:
        operation(*args, **kwargs)
    except error:
        return
    raise AssertionError(f"expected {error.__name__}")


def setup(stage):
    sys.path.insert(0, str(stage / "deps"))
    queue = phase.load_r5(stage / "r5")
    queue.TREE = stage / "tree"
    lock = importlib.import_module("migration_session")
    queue.inputs.CUDA_LIB = lock.CUDA_LIB = str(stage / "fixture-lib")
    sys.path.insert(0, str(queue.TREE))
    return queue, lock


def peer(stage, directory):
    setup(stage)
    spec = importlib.util.spec_from_file_location("reviewed_peer", stage / "r5-peer.py")
    reviewed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reviewed)
    # Keep actual read-only file mappings in the device-free native peer.
    with ExitStack() as mappings:
        for name in MAPPED_FILES:
            file = mappings.enter_context((directory / name).open("rb"))
            mappings.enter_context(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ))
        return reviewed.peer(directory)


def frontend(stage, config, ipc):
    queue, _ = setup(stage)
    from front import server

    phase.clean_environment(os.environ)
    original = server.popen

    def cpu_spawn(argv, **kw):
        assert argv[0] == str(queue.TREE / "bin/sfnx")
        assert not any(key in os.environ for key in phase.TRACE_ENV)
        assert {key: kw["env"][key] for key in phase.TRACE_ENV} == phase.TRACE_ENV
        with (config.parent / "fixture-spawns").open("a") as log:
            log.write("approved native exec substituted with reviewed CPU peer\n")
        return original([sys.executable, "-IB", str(SCRIPT), str(stage), "peer", str(config.parent)],
                        role="fixture-native", **kw)

    with patch.object(server, "popen", cpu_spawn):
        return phase.serve(queue, config, ipc)


def peer_identity(session, lock, expected):
    receipt = read(session.directory / "native-start.json")
    pid = read(session.directory / "peer.json")["pid"]
    proc = Path("/proc") / str(pid)
    state, parent, start = lock.proc_start(proc)
    assert parent == session.server.pid and pid == receipt["pid"] and start == receipt["start_ticks"]
    assert state != "Z"
    child_env = lock.proc_env(proc)
    assert all(child_env[key] == value for key, value in phase.TRACE_ENV.items())
    assert not any(key in lock.proc_env(Path("/proc") / str(parent)) for key in phase.TRACE_ENV)
    assert receipt["environment"] == expected
    return {"pid": pid, "parent_pid": parent, "start_ticks": start}


def start_frontend(queue, stage, directory):
    for name in MAPPED_FILES:
        path = directory / name
        path.write_bytes(name.encode())
        path.chmod(0o444)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    queue.benchmark.BASE = f"http://127.0.0.1:{port}"
    plan = read(stage / "r5" / "benchmark-plan.json")
    plan["max_tokens"] = phase.OUTPUT_TOKENS
    config = {
        "cwd": ".", "host": "127.0.0.1", "port": port, "exe": "bin/sfnx",
        "lib_dirs": [queue.inputs.CUDA_LIB], "tokenizer": "data/tokenizer-ds41", "model_name": plan["model"],
        "log": str(directory / "engine.log"),
        "args": ["--native", str(directory / "fixture-never-opens.gguf"), "--max-context", "4096",
                 "--conversation-cache-mib", "1024", "--lookup", "15", "--batch", "6"],
    }
    config_path = directory / "config.json"
    write(config_path, config)
    env = {"HOME": str(directory), "PATH": os.defpath, "CUDA_VISIBLE_DEVICES": queue.inputs.UUIDS,
           "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONUNBUFFERED": "1", "LANG": "C.UTF-8"}
    with (directory / "frontend.log").open("xb") as log:
        proc = subprocess.Popen([sys.executable, "-IB", str(SCRIPT), str(stage), "frontend",
                                 str(config_path), str(directory / "native.ipc")], cwd=queue.TREE,
                                stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                env=env, start_new_session=True)
    session = queue.Session(directory, proc, queue.TREE, config, env)
    session.environment |= phase.TRACE_ENV
    return session, plan


def ownership_cases(queue, session):
    ownership = importlib.import_module("overnight_predecessor")
    directory = session.directory
    owners = directory / "mock-root-ownership"
    owners.mkdir(mode=0o755)
    owners.chmod(0o755)
    output = owners / "admit-0.json"
    ready_path = directory / "ready.json"
    cid = "a" * 64
    actual = ownership.container_identity
    benchmark = queue.benchmark
    native = session.check()
    session.owner_ack = {}

    def empty_tape():
        return not any(row["kind"] == "send" for row in queue.read_events(directory / queue.EVENTS))

    def container(proc):
        _, namespace = actual(proc)
        return ("/" if proc == Path("/proc/self") else "/system.slice/docker-" + cid + ".scope"), namespace

    uid = os.getuid()
    proc = Path("/proc") / str(native["pid"])
    libraries = {str(directory / name): phase.file_sha(directory / name) for name in MAPPED_FILES}
    waiter = queue.wait_for_owner

    def challenge():
        return {"native": native, "trace_provenance": {"profiler_maps": phase.mapped_libraries(proc)}}

    def publish(previous, change=None):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if ready_path.is_file():
                data = read(ready_path)
                if data["ownership"]["nonce"] != previous:
                    break
            time.sleep(.01)
        else:
            raise AssertionError("new readiness challenge did not arrive")
        assert empty_tape()
        for name, digest in libraries.items():
            st = Path(name).stat()
            assert data["trace_provenance"]["profiler_maps"][name] == {
                "sha256": digest, "device_inode": [os.major(st.st_dev), os.minor(st.st_dev), st.st_ino],
            }
        inventory = "\n".join(f"{uuid}, {native['pid']}" for uuid in queue.inputs.UUIDS.split(","))
        receipt = output if change is None else owners / "wrong-source.json"
        ownership.publish_owner(ready_path, receipt, "admit-0", cid, os.getpid(),
                                queue.inputs.UUIDS.split(","), inventory, uid=uid)
        if change is not None:
            record = read(receipt)
            change(record)
            write(output, record, 0o644)
            receipt.unlink()

    def modify_ready(field):
        def wait(session, ready, *args, **kwargs):
            data = read(ready_path)
            entry = data["trace_provenance"]["profiler_maps"][next(iter(libraries))]
            if field == "device_inode":
                entry[field][2] += 1
            else:
                entry[field] = "0" * 64
            write(ready_path, data)
            try:
                waiter(session, ready, *args, **kwargs)
            except ValueError as exc:
                assert str(exc) == "readiness challenge changed before owner acknowledgment"
                raise
        return wait

    def acknowledge(seconds):
        queue.acknowledge(session, challenge(), "admit-0", "admit-0",
                          time.monotonic() + seconds, owners, uid=uid)

    def wait_with_late_delivery(session, ready, *args, **kwargs):
        delayed = owners / "delayed.json"
        inventory = "\n".join(f"{uuid}, {native['pid']}" for uuid in queue.inputs.UUIDS.split(","))
        ownership.publish_owner(ready_path, delayed, "admit-0", cid, os.getpid(),
                                queue.inputs.UUIDS.split(","), inventory, uid=uid)
        try:
            waiter(session, ready, *args, **kwargs)
        except TimeoutError:
            assert read(delayed)["issued_ns"] < ready["ownership"]["expires_ns"] <= time.monotonic_ns()
            delayed.rename(output)
            assert not session.owner_ack and empty_tape()
            raise

    changes = (
        lambda record: record.update(ready_sha256="0" * 64),
        lambda record: record["native"].update(pid=native["pid"] + 1),
        lambda record: record["ownership"].update(nonce="0" * 32),
        lambda record: record.update(issued_ns=record["ownership"]["expires_ns"]),
    )
    with patch.object(phase, "LIBRARIES", libraries), patch.object(
            ownership, "container_identity", side_effect=container), patch.dict(
            os.environ, {"DS41_GPU_UUIDS": queue.inputs.UUIDS}):
        # A genuine readiness publication must reach the ACK deadline on a missing
        # ACK. The tuple producer fails here on the actual JSON readback instead.
        refuses(TimeoutError, acknowledge, .08)
        with patch.object(queue, "wait_for_owner", wait_with_late_delivery):
            refuses(TimeoutError, acknowledge, .25)
        output.unlink()
        for field in ("device_inode", "sha256"):
            with patch.object(queue, "wait_for_owner", modify_ready(field)):
                refuses(ValueError, acknowledge, 4)
        with ThreadPoolExecutor(1) as executor:
            for change in changes:
                future = executor.submit(publish, read(ready_path)["ownership"]["nonce"], change)
                try:
                    acknowledge(4)
                except ValueError as exc:
                    assert str(exc) == "invalid, stale or mismatched root GPU ownership acknowledgment"
                else:
                    raise AssertionError("mismatched root ownership ACK was accepted")
                future.result(4)
                output.unlink()
                with phase.request_gate(benchmark, session, None, {}):
                    refuses(ValueError, benchmark.fetch, benchmark.REQUEST, b"{}")
                assert empty_tape()
            future = executor.submit(publish, read(ready_path)["ownership"]["nonce"])
            acknowledge(4)
            future.result(4)
        assert read(ready_path)["trace_provenance"]["profiler_maps"] == phase.mapped_libraries(proc)

    assert empty_tape()
    assert session.owner_ack["native"] == native


def capture_cases(queue, session, plan):
    directory = session.directory
    native = session.check()
    trace = directory.parent / "trace-output"
    trace.mkdir(mode=0o700)
    recorder = phase.Recording(trace, directory, native)
    benchmark = queue.benchmark
    header = dict(kind="header", schema=3, source=phase.RECORDER_SOURCE, trace_id="a" * 32,
                  pid=native["pid"], start_ticks=native["start_ticks"], max_ms=6000, file_limit_bytes=128 << 20,
                  timestamp_clock="CLOCK_MONOTONIC", timestamp_unit="ns")
    with recorder.file.open("x") as stream:
        for row in (header, {"kind": "armed"}):
            stream.write(json.dumps(row) + "\n")
    assert recorder.prelude() == header["trace_id"]
    assert not recorder.started
    stats = dict(last_cumulative_swaps=0, bytes_each_direction=0, cpu_service_requests=1)
    mark = SimpleNamespace(mark=lambda *args, **kw: None)
    with patch.object(queue.migration, "native_stats", return_value=stats):
        phase.run_case(queue, session, mark, plan, "first", time.monotonic() + 40)
        off = phase.run_case(queue, session, mark, plan, "uncached-1", time.monotonic() + 40)
        assert not (trace / "start").exists()
        recorder.marker("start")
        assert (trace / "start").read_text() == f"SFNX-CUDA-TRACE/2 start {native['pid']} {native['start_ticks']}\n"
        assert (trace / "start").stat().st_mode & 0o777 == 0o600
        refuses(ValueError, recorder.marker, "start")
        start = time.monotonic_ns()
        ack = dict(kind="start_ack", published_mono_ns=start, deadline_mono_ns=start + phase.CAPTURE_NS)
        with recorder.file.open("a") as stream:
            stream.write(json.dumps(dict(kind="budget", first_enable_mono_ns=start,
                                         deadline_mono_ns=ack["deadline_mono_ns"])) + "\n")
            stream.write(json.dumps(ack) + "\n")
        assert recorder.prelude(start=True) == ack
        before = len(queue.read_events(directory / queue.EVENTS))
        for stale, native_snapshot in ((ack | {"published_mono_ns": start - 10, "deadline_mono_ns": start - 1},
                                       native), (ack, native | {"start_ticks": 1})):
            with patch.object(session, "check", return_value=native_snapshot), phase.request_gate(
                    benchmark, session, stale, {}):
                refuses(ValueError, benchmark.fetch, benchmark.REQUEST, b"{}")
        assert len(queue.read_events(directory / queue.EVENTS)) == before
        on = phase.run_case(queue, session, mark, plan, "uncached-2", time.monotonic() + 40,
                            ack=ack, recording=recorder)
    assert on["output_sha256"] == off["output_sha256"] and on["workload_sha256"] == off["workload_sha256"]
    assert (trace / "stop").read_text() == f"SFNX-CUDA-TRACE/2 stop {native['pid']} {native['start_ticks']}\n"
    with recorder.file.open("a") as file:
        file.write('{"kind":"footer","reason":"STOP"}\n')
    assert recorder.terminal() is None
    terminal = {key: header[key] for key in ("schema", "source", "trace_id", "pid", "start_ticks")}
    terminal |= dict(status="PARTIAL", reason="FLUSH_TIMEOUT", trace_file=recorder.file.name, trace_bytes=None)
    write(recorder.receipt, terminal | {"pid": native["pid"] + 1})
    refuses(ValueError, recorder.terminal)
    write(recorder.receipt, terminal)
    assert recorder.terminal()["status"] == "PARTIAL"
    assert "text" not in read(directory / "uncached-2.analysis.json")["http"]["requests"][0]
    assert (directory / "uncached-2.0.sse").stat().st_size
    assert (directory / "uncached-2.ipc").stat().st_size
    write(directory / "capture-provenance.json", {
        "run": "fixture", "owner_ack": session.owner_ack, "cuda_uuid_order": queue.inputs.UUIDS.split(","),
    })
    write(directory / "capture-phase.json", {"cases": {"uncached-2": on}, "same_request_and_outputs": True})
    destination = directory.parent / "export"
    assert phase.export(directory.parent, destination) == 2
    summary = read(destination / "summary.json")
    assert summary["capture_header"]["source"] == phase.RECORDER_SOURCE
    assert not read(destination / "profiled-request-coverage.json")["profiled_request_and_native_drain_enclosed"]
    assert (destination / "perfetto.json").stat().st_size and (destination / "gpu.svg").stat().st_size


def exercise(stage, directory, crashed=False):
    queue, lock = setup(stage)
    session, plan = start_frontend(queue, stage, directory)
    expected = session.environment

    def check():
        value = peer_identity(session, lock, expected)
        if session.native is not None and value != session.native:
            raise ValueError("fixture original native changed")
        session.native = value
        return value

    try:
        with patch.object(session, "check", check), patch.object(queue.benchmark, "require_idle"):
            queue.benchmark.ready(session.server, plan, time.monotonic() + 12, directory, periodic=False)
            session.fence("ready", time.monotonic() + 8)
            ownership_cases(queue, session)
            if crashed:
                os.kill(session.native["pid"], signal.SIGTERM)
                # R5's refusal must survive the profiler overlay, even when the
                # real frontend tries to recover an exited CPU peer.
                with suppress(OSError, ValueError, urllib.error.HTTPError):
                    queue.benchmark.run_case(directory, plan, "first", 1, False, timeout=3)
                assert (directory / "native-restart-refused").exists()
            else:
                capture_cases(queue, session, plan)
                session.shutdown(deadline=time.monotonic() + 10)
                assert (directory / "stop").exists() and (directory / "quit").exists()
                assert read(directory / "teardown.json")["status"] == "clean"
        assert len((directory / "fixture-spawns").read_text().splitlines()) == 1
    finally:
        if session.server.poll() is None:
            session.server.terminate()
            session.server.wait(timeout=10)


def main(stage):
    assert not list(Path("/dev").glob("nvidia*"))
    assert phase.file_sha(stage / "r5-peer.py") == "81318e1de0967bd02fe1a9adb1ef271a0c1c453231a9a5980e1b84dd20a1d632"
    os.umask(0o077)
    with tempfile.TemporaryDirectory() as tmp:
        clean = Path(tmp) / "clean" / phase.ARM
        clean.mkdir(parents=True)
        exercise(stage, clean)
        print("PASS genuine peer maps -> mapped_libraries -> R5 JSON publication/readback -> simulated root ACK")
        print("PASS missing and late ACK; changed map inode/hash and ACK digest/PID/nonce/deadline rejected")
        print("PASS pinned frontend + R5 peer: native-only env, fixed pair, timestamp gate, PARTIAL, offline export and STOP/QUIT")
        restart = Path(tmp) / "restart"
        restart.mkdir()
        exercise(stage, restart, crashed=True)
        print("PASS pinned frontend refused restart of the exited native CPU peer")


if __name__ == "__main__":
    stage = Path(sys.argv[1])
    if sys.argv[2:3] == ["frontend"]:
        sys.exit(frontend(stage, *(Path(arg) for arg in sys.argv[3:])))
    if sys.argv[2:3] == ["peer"]:
        sys.exit(peer(stage, Path(sys.argv[3])))
    main(stage)
