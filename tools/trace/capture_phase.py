#!/usr/bin/env python3
"""One target-only diagnostic phase inside a parent-owned R5-style lease."""

import argparse
from contextlib import contextmanager
from hashlib import file_digest, sha256
import importlib
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import tempfile
import time

RECORDER_SOURCE = "0d4879e4f672346049018adf31335b922e843e86"
ANALYZER_SOURCE = "33832f1e6253cae70b7cd7158e8d6a6dcdf6b8a3"
NATIVE_SOURCE = "184353bf63f5728b66dc9a2d4d824c15a34a5f25"
IMAGE = "sha256:08191631914678879d05f1951e050226d05f172ad5ef955cf669947c552414a7"
LIBRARIES = {
    "/sealed-trace/libcupti_capture.so": "299d8528e67eb551b34a7ff4282231e3e7fe91645b7c3d81d943201f3ca9a7b0",
    "/sealed-trace/libcupti.so.12": "2fdab19dc3fccdd4b2f5eba137aabefc68e685f6497bb38eea649866c5672a2a",
}
TRACE_ENV = {
    "CUDA_INJECTION64_PATH": "/sealed-trace/libcupti_capture.so",
    "SFNX_CUDA_TRACE_DIR": "/trace-output",
    "SFNX_CUDA_TRACE_MS": "6000",
}
R5 = Path("/benchmark")
R5_FILES = {
    "benchmark.py": "0e4e6090785069260c53985ed8ed1e3db630f8fdbd4824a6ea5f5e1d31699db8",
    "benchmark-weights.py": "1bf9d3a70520b28068ec59acf3f58eb9dad336a25fa08c32fb5ad3ad9186450f",
    "migration-compare.py": "4406ef9f618b68e7406610348050c40cb2592aae325d9d3a2b9b0bb6912606d5",
    "migration_inputs.py": "a59d2aa4c8e6c3c6a2d811b495fb65d3e77cfe75643eea2714044be610032f3e",
    "migration_session.py": "59b7b123722b72b99dc0d49f6651ebeea8d3499cb790955f9220feeef840989c",
    "overnight_frames.py": "bc7705369f33e777cfe05728dd1131f9cd9b97a44cb42882e851f3fba6a1fbb4",
    "overnight_observe.py": "458e640c5ce3f2bcb84dcf5fe402c3ec1587be7b4d82ebe23bc912131eb1d4fe",
    "overnight_predecessor.py": "9d0bb7d70dcc41afaa1b90ef1d8dfd2b3ea300362d1aeffcc9c6321e79c9e13e",
    "overnight_queue.py": "9152a3dfb413e42d400428ab6c6ee796ba768d822309d12e07f7581bafaea076",
    "overnight-plan.json": "0630ab2cd419b2d7980ce6bfbae42292aff4ea7f16aa9bed57f11aa7844192fa",
    "overnight-baseline.sha256": "5cf6f8312312c44ae269fdd56fe04c8171e79351a837ea22c9e69f8fc041bc6b",
}
ARM = "admit-0"
OUTPUT_TOKENS = 64
CASES = ("first", "uncached-1", "uncached-2")
WORK_S = 900
TEARDOWN_S = 60
REQUEST_S = 18
CAPTURE_NS = 6_000_000_000
FINALIZE_S = 11
HEX = re.compile(r"[0-9a-f]{64}\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def json_sha(item):
    return sha256(json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def clean_environment(env):
    require(not any(key in env for key in (*TRACE_ENV, "CUDA_INJECTION32_PATH", "NVTX_INJECTION64_PATH",
                                           "LD_PRELOAD", "LD_AUDIT", "CUDA_PROFILE")),
            "trace or loader options are already inherited")


def load_r5(path=R5):
    for name, digest in R5_FILES.items():
        require(file_sha(path / name) == digest, f"reviewed R5 input changed: {name}")
    sys.path.insert(0, str(path))
    queue = importlib.import_module("overnight_queue")
    require(Path(queue.__file__) == path / "overnight_queue.py", "wrong R5 helper import")
    return queue


@contextmanager
def replace(target, name, value):
    original = getattr(target, name)
    setattr(target, name, value)
    try:
        yield
    finally:
        setattr(target, name, original)


def install_native_profile(session_module, front, tree, config, capture, control, tape):
    # R5 first validates the base configuration and resolves the exact exec. Extend
    # only its expected native env, and pass that overlay through the engine entry.
    original = session_module.resolved_launch

    def resolved(front_module, checkout, cfg, inherited):
        clean_environment(inherited)
        launch = original(front_module, checkout, cfg, inherited)
        return launch | {"environment": launch["environment"] | TRACE_ENV}

    with replace(session_module, "resolved_launch", resolved):
        session_module.install_frontend_guard(front, tree, config, capture, control, tape=tape)
    guarded_init = front.StrataEngine.__init__

    def native_init(engine, exe, args, **kw):
        require(exe == str(tree / "bin/sfnx"), "profile requires the sealed native executable")
        clean_environment(kw["env"])
        return guarded_init(engine, exe, args, **(kw | {"env": kw["env"] | TRACE_ENV}))

    front.StrataEngine.__init__ = native_init


def serve(queue, config, capture):
    clean_environment(os.environ)
    tree = queue.TREE
    session_module = importlib.import_module("migration_session")
    install = session_module.install_frontend_guard

    def profiled(front, artifact, cfg, out, control, tape=None):
        # Preserve the original R5 install below this single hook.
        with replace(session_module, "install_frontend_guard", install):
            install_native_profile(session_module, front, artifact, cfg, out, control, tape)

    with replace(session_module, "install_frontend_guard", profiled):
        return queue.benchmark.serve(str(config), tree, capture, tape=queue.Tape(config.parent))


def private_directory(path):
    st = path.lstat()
    require(stat.S_ISDIR(st.st_mode) and st.st_uid == os.geteuid() and stat.S_IMODE(st.st_mode) == 0o700 and
            path.resolve() == path, "expected a private native-owned directory")


def mapped_libraries(proc):
    expected = {}
    for name, digest in LIBRARIES.items():
        path = Path(name)
        st = path.stat()
        require(file_sha(path) == digest, "mapped profiler library digest differs")
        expected[name] = (os.major(st.st_dev), os.minor(st.st_dev), st.st_ino)
    with (proc / "maps").open("rb") as file:
        raw = file.read((2 << 20) + 1)
    require(len(raw) <= 2 << 20, "native maps exceeded proof limit")
    seen = set()
    for row in raw.decode().splitlines():
        fields = row.split(maxsplit=5)
        if len(fields) != 6:
            continue
        _, _, _, dev, inode, path = fields
        lower = path.lower()
        if any(word in lower for word in ("libcupti", "nsight", "libtoolsinjection", "libnsys")):
            major, minor = (int(part, 16) for part in dev.split(":"))
            require(expected.get(path) == (major, minor, int(inode)), "unexpected or replaced profiler mapping")
            seen.add(path)
    require(seen == LIBRARIES.keys(), "native profiler mappings are incomplete")
    return {name: {"sha256": LIBRARIES[name], "device_inode": expected[name]} for name in sorted(seen)}


def open_owned(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    file = os.fdopen(fd, "rb")
    st = os.fstat(fd)
    if not (stat.S_ISREG(st.st_mode) and st.st_uid == os.geteuid() and stat.S_IMODE(st.st_mode) == 0o600):
        file.close()
        raise ValueError("invalid native recorder file")
    return file


def original_native(session):
    ack = getattr(session, "owner_ack", None)
    require(ack and ack.get("native") == session.check(), "request requires the original root-acknowledged native")
    return session.native


def poll(deadline, session, read):
    while time.monotonic_ns() < deadline:
        require(session.server.poll() is None, "original frontend exited during capture handshake")
        value = read()
        if value is not None and time.monotonic_ns() < deadline:
            return value
        time.sleep(min(0.01, max(0, (deadline - time.monotonic_ns()) / 1e9)))
    raise TimeoutError("capture handshake deadline expired")


class Recording:
    def __init__(self, output, stage, native):
        self.output, self.stage, self.native = output, stage, native
        self.file = output / f"cuda.{native['pid']}.jsonl"
        self.receipt = output / f"terminal.{native['pid']}.json"
        self.identity = None
        self.started = False

    def prelude(self, *, start=False):
        try:
            stream = open_owned(self.file)
        except FileNotFoundError:
            return None
        header = budget = None
        with stream:
            for _ in range(128):
                line = stream.readline(2049)
                require(len(line) <= 2048, "capture prelude line exceeds recorder limit")
                if not line.endswith(b"\n"):
                    return None
                row = json.loads(line)
                if header is None:
                    require((row.get("kind"), row.get("schema"), row.get("pid"), row.get("start_ticks"),
                             row.get("source"), row.get("max_ms"), row.get("file_limit_bytes"),
                             row.get("timestamp_clock"), row.get("timestamp_unit")) ==
                            ("header", 3, self.native["pid"], self.native["start_ticks"],
                             RECORDER_SOURCE, 6000, 128 << 20, "CLOCK_MONOTONIC", "ns") and
                            re.fullmatch(r"[0-9a-f]{32}", row["trace_id"]),
                            "recorder header identity differs from the original native")
                    header = row["trace_id"]
                    require(self.identity in (None, header), "recorder capture identity changed")
                    self.identity = header
                elif row["kind"] == "armed" and not start:
                    return header
                elif row["kind"] == "budget":
                    budget = row
                elif row["kind"] == "start_ack" and start:
                    require(budget and row["deadline_mono_ns"] == budget["deadline_mono_ns"] and
                            budget["deadline_mono_ns"] - budget["first_enable_mono_ns"] == CAPTURE_NS and
                            budget["first_enable_mono_ns"] <= row["published_mono_ns"] < row["deadline_mono_ns"],
                            "invalid recorder start budget or acknowledgment")
                    return row
                elif row["kind"] == "footer":
                    raise ValueError("recorder ended before acknowledging capture")
        raise ValueError("capture prelude exceeded proof limit")

    def marker(self, name):
        dest = self.output / name
        require(name in ("start", "stop") and not os.path.lexists(dest), "invalid or repeated capture marker")
        body = f"SFNX-CUDA-TRACE/2 {name} {self.native['pid']} {self.native['start_ticks']}\n"
        with tempfile.NamedTemporaryFile(mode="w", dir=self.stage, delete=False) as file:
            temp = Path(file.name)
            file.write(body)
        try:
            temp.rename(dest)
        finally:
            temp.unlink(missing_ok=True)
        if name == "start":
            self.started = True

    def terminal(self):
        try:
            stream = open_owned(self.receipt)
        except FileNotFoundError:
            return None
        with stream:
            raw = stream.read(641)
        require(0 < len(raw) <= 640 and raw.endswith(b"\n"), "invalid terminal receipt size")
        row = json.loads(raw)
        require(self.identity and (row.get("schema"), row.get("source"), row.get("trace_id"),
                                  row.get("pid"), row.get("start_ticks"), row.get("trace_file")) ==
                (3, RECORDER_SOURCE, self.identity, self.native["pid"], self.native["start_ticks"], self.file.name) and
                row["status"] in ("FINALIZED", "PARTIAL") and re.fullmatch(r"[A-Z_]{1,48}", row["reason"]) and
                (row["status"] == "PARTIAL" or row["reason"] in ("STOP", "DURATION")),
                "terminal acknowledgment identity differs")
        size = row.get("trace_bytes")
        require((row["status"] == "PARTIAL" and size is None) or
                (type(size) is int and 0 < size <= 128 << 20 and size == self.file.stat().st_size),
                "terminal acknowledgment and trace size differ")
        return row


def request_gate(benchmark, session, ack, dispatch, *, min_remaining_ns=0):
    fetch = benchmark.fetch

    def guarded(path, body=None, timeout=5):
        require(path == benchmark.REQUEST and body is not None and not dispatch, "unexpected diagnostic HTTP dispatch")
        original_native(session)
        now = time.monotonic_ns()
        if ack is not None:
            require(ack["published_mono_ns"] <= now < ack["deadline_mono_ns"] - min_remaining_ns,
                    "capture acknowledgment expired or left too little time for the fixed request")
        dispatch["monotonic_ns"] = now
        return fetch(path, body, timeout=timeout)

    return replace(benchmark, "fetch", guarded)


def run_case(queue, session, observer, plan, label, work_deadline, *, ack=None, recording=None):
    benchmark = queue.benchmark
    original_native(session)
    start = session.begin_case()
    observer.mark(label, event="case-start")
    end = min(work_deadline - queue.OVERNIGHT_FENCE_S, time.monotonic() + REQUEST_S)
    require(end > time.monotonic(), "request deadline exhausted")
    dispatch = {}
    with request_gate(benchmark, session, ack, dispatch, min_remaining_ns=4_500_000_000):
        rc = benchmark.run_case(session.directory, plan, label, 1, False, timeout=REQUEST_S, deadline=end)
    fence = session.fence(label, work_deadline)
    drained = time.monotonic_ns()
    if (recording is not None and recording.terminal() is None and
            time.monotonic_ns() < ack["deadline_mono_ns"]):
        recording.marker("stop")
    directory = session.directory
    result = queue.read(directory / f"{label}.result.json")
    stderr = queue.migration.read_range(directory / "engine.log", [start["stderr_end"], fence["stderr_end"]])
    ipc = queue.migration.read_range(directory / "native.ipc", [start["ipc_end"], fence["ipc_start"]])
    (directory / f"{label}.stderr").write_bytes(stderr)
    (directory / f"{label}.ipc").write_bytes(ipc)
    require(rc == 0 and result["status"] == "uncached", "fixed request failed or reused cached input")
    framed, reports = queue.framed_requests(ipc, start["ipc_end"], queue.read_events(directory / queue.EVENTS))
    queue.validate_requests(result, framed, label)
    request, = result["requests"]
    usage = request["usage"]
    require((usage["prompt_tokens"], usage["completion_tokens"], request["cached_tokens"]) ==
            (96, OUTPUT_TOKENS, 0), "fixed request token accounting differs")
    stats = queue.migration.native_stats(stderr.decode(errors="replace"), 0, label == CASES[0], reports, require_full=False)
    require(stats["last_cumulative_swaps"] == stats["bytes_each_direction"] == 0 and stats["cpu_service_requests"] > 0,
            "frozen-admission request moved weights or did not exercise CPU service")
    evidence = {
        "workload_sha256": file_sha(directory / f"{label}.request.body"),
        "target_ids_sha256": json_sha(framed[request["id"]]["target_ids"]),
        "output_sha256": sha256(request["text"].encode()).hexdigest(),
        "tokens": [usage["prompt_tokens"], request["cached_tokens"], usage["completion_tokens"]],
        "drafts": [request["timings"][key] for key in ("draft_n", "draft_n_accepted")],
        "native_drained_ns": drained,
        "dispatch_mono_ns": dispatch["monotonic_ns"],
    }
    timing = {key: request[key] for key in ("id", "started", "first_content", "last_content", "ended")}
    benchmark.save(directory / f"{label}.analysis.json", {"http": {"requests": [timing]}, "native_timing": stats})
    benchmark.save(directory / f"{label}.receipt.json", evidence)
    observer.mark(label, event="case-fenced", request_ids=[timing["id"]])
    return evidence


def clock_identity(proc):
    return {name: os.readlink(proc / "ns" / name) for name in ("pid", "time", "cgroup")}


def verify_phase_paths(queue, evidence, trace):
    private_directory(evidence)
    private_directory(trace)
    require(trace.samefile(Path("/trace-output")) and trace.stat().st_dev == evidence.stat().st_dev and
            not any(trace.iterdir()),
            "capture output must be fresh and match the native bind mount")
    queue.inputs.readonly_mount(Path("/sealed-trace"))
    queue.inputs.readonly_mount(queue.TREE)
    require(all(file_sha(Path(path)) == digest for path, digest in LIBRARIES.items()), "sealed profiler library changed")


def run(queue, args):
    benchmark, inputs = queue.benchmark, queue.inputs
    clean_environment(os.environ)
    require(os.geteuid() != 0, "capture phase runs as the native UID")
    must_finish = args.work_deadline_ns / 1e9
    require(must_finish - time.monotonic() >= WORK_S and
            args.teardown_deadline_ns - args.work_deadline_ns >= TEARDOWN_S * 10**9,
            "parent deadline does not cover one startup, the capture phase and teardown")
    evidence, trace = benchmark.OUT, benchmark.OUT / "trace-output"
    verify_phase_paths(queue, evidence, trace)
    tree = queue.TREE
    require((tree / "source.head").read_text().strip() == NATIVE_SOURCE and
            file_sha(tree / "SHA256SUMS") == args.native_manifest_sha256, "wrong sealed reference publication")
    files = inputs.entries(tree / "SHA256SUMS")
    cfg, plan, _, env = queue.frozen_inputs()
    env |= queue.CONTROLS[ARM] | {"CUDA_VISIBLE_DEVICES": inputs.UUIDS}
    require(os.environ["DS41_GPU_UUIDS"] == inputs.UUIDS and env["FNX_TIER_ADMIT"] == "0", "frozen CUDA order or admission differs")
    clean_environment(env)
    directory = evidence / ARM
    directory.mkdir(mode=0o700)
    config = directory / "config.json"
    cfg = cfg | {"log": str(directory / "engine.log")}
    benchmark.save(config, cfg)
    plan |= {"max_tokens": OUTPUT_TOKENS}
    observer = queue.Observer(directory)
    observer.mark("prelaunch", arm=ARM)
    observer.start()
    session = recording = None
    status = {"status": "PARTIAL", "performance_eligible": False, "overhead_eligible": False,
              "control_mode": "injection_loaded_unarmed", "capture": None, "cases": {}}
    try:
        with (directory / "frontend.log").open("xb") as log:
            server = subprocess.Popen([sys.executable, "-IB", str(Path(__file__).resolve()), "serve",
                                       str(config), str(directory / "native.ipc")], cwd=tree, env=env,
                                      stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        session = queue.Session(directory, server, tree, cfg, env)
        session.environment |= TRACE_ENV
        observer.bind_frontend(server.pid)
        observer.mark("startup", arm=ARM)
        ready_limit = min(time.monotonic() + queue.STARTUP, must_finish - 200)
        ready = benchmark.ready(server, plan, ready_limit, directory, periodic=False)
        session.fence("ready", ready_limit + queue.OVERNIGHT_FENCE_S)
        benchmark.check_engine_starts(directory)
        require(any(row.get("kind") == "recv" and row.get("op") == "READY"
                    for row in queue.read_events(directory / queue.EVENTS)), "native READY frame is absent")
        native = session.check()
        proc = Path("/proc") / str(native["pid"])
        namespaces = clock_identity(proc)
        require(namespaces == clock_identity(Path("/proc/self")), "native and observer namespaces differ")
        tokenizer = {key: value for key, value in files.items() if key.startswith("data/tokenizer-ds41/")}
        require(tokenizer and all(file_sha(tree / key) == digest for key, digest in tokenizer.items()) and
                file_sha(tree / inputs.ROUTE) == files[inputs.ROUTE], "tokenizer or expert profile differs")
        provenance = {
            "run": args.run, "native_source": NATIVE_SOURCE, "image_expected": IMAGE,
            "native_executable": os.readlink(proc / "exe"),
            "native_start_receipt_sha256": file_sha(directory / "native-start.json"),
            "native_manifest_sha256": args.native_manifest_sha256, "native_sha256": files["bin/sfnx"],
            "profile_sha256": json_sha({"control": queue.CONTROLS[ARM], "config": files["isolated.json"],
                                        "plan": files["benchmark-plan.json"], "output_tokens": OUTPUT_TOKENS}),
            "expert_profile_sha256": files[inputs.ROUTE], "model_file_manifest_sha256": files["model-files.tsv"],
            "tokenizer": tokenizer,
            "native_environment_sha256": json_sha(session.environment), "namespaces": namespaces,
            "cuda_uuid_order": inputs.UUIDS.split(","), "profiler_maps": mapped_libraries(proc),
            "recorder_source": RECORDER_SOURCE, "analyzer_source": ANALYZER_SOURCE,
        }
        ready |= {"native": native, "trace_provenance": provenance}
        queue.acknowledge(session, ready, ARM, ARM, min(must_finish - 145, time.monotonic() + queue.ACK_S))
        benchmark.save(directory / "gpu-owner-ack.json", session.owner_ack)
        benchmark.save(directory / "capture-provenance.json", provenance | {"owner_ack": session.owner_ack})
        observer.mark("ready", arm=ARM)
        recording = Recording(trace, directory, original_native(session))
        poll(time.monotonic_ns() + 2 * 10**9, session, recording.prelude)
        for label in CASES[:2]:
            status["cases"][label] = run_case(queue, session, observer, plan, label, must_finish)
        original_native(session)
        require(clock_identity(proc) == namespaces and mapped_libraries(proc) == provenance["profiler_maps"],
                "native namespaces or profiler mappings changed")
        require(must_finish - time.monotonic() > REQUEST_S + queue.OVERNIGHT_FENCE_S + FINALIZE_S,
                "capture cannot fit the parent work deadline")
        observer.mark("capture-arm")
        recording.marker("start")
        ack = poll(time.monotonic_ns() + 2 * 10**9, session, lambda: recording.prelude(start=True))
        status["start_ack"] = ack
        on = run_case(queue, session, observer, plan, CASES[2], must_finish, ack=ack, recording=recording)
        status["cases"][CASES[2]] = on
        off = status["cases"][CASES[1]]
        status["same_request_and_outputs"] = all(off[key] == on[key] for key in
                                                ("workload_sha256", "target_ids_sha256", "output_sha256", "tokens", "drafts"))
        status["overhead_scope"] = "adjacent same-process requests with different prior lookup/cache histories"
        status["drain_within_requested_budget"] = on["native_drained_ns"] < ack["deadline_mono_ns"]
    finally:
        try:
            if recording is not None and recording.started:
                try:
                    status["capture"] = poll(min(args.work_deadline_ns, time.monotonic_ns() + FINALIZE_S * 10**9),
                                             session, recording.terminal)
                    if (status["capture"]["status"] == "FINALIZED" and CASES[2] in status["cases"] and
                            status.get("drain_within_requested_budget")):
                        status["status"] = "RECORDED_AWAITING_COVERAGE"
                except (OSError, ValueError, TimeoutError, KeyError, TypeError):
                    status["capture"] = {"status": "PARTIAL", "reason": "missing_or_invalid_terminal_ack"}
            benchmark.save(directory / "capture-phase.json", status)
        finally:
            observer.mark("teardown")
            try:
                if session is not None:
                    session.shutdown(deadline=args.teardown_deadline_ns / 1e9)
            finally:
                observer.close()
    return 0 if status["status"] == "RECORDED_AWAITING_COVERAGE" else 2


def export(evidence, destination):
    directory = evidence / ARM
    provenance = json.loads((directory / "capture-provenance.json").read_text())
    native = provenance["owner_ack"]["native"]["pid"]
    args = ["--capture", str(evidence / "trace-output" / f"cuda.{native}.jsonl"),
            "--host-dir", str(directory), "--run", provenance["run"], "--arm", ARM,
            "--source", RECORDER_SOURCE, "--out", str(destination)]
    for label in CASES:
        case = directory / f"{label}.analysis.json"
        if case.is_file():
            args.extend(("--case", str(case)))
    for uuid in provenance["cuda_uuid_order"]:
        args.extend(("--device-uuid", uuid))
    result = subprocess.run([sys.executable, "-IB", str(Path(__file__).with_name("correlate.py")), *args],
                            check=False, timeout=90)
    if result.returncode not in (0, 2):
        return result.returncode
    summary = json.loads((destination / "summary.json").read_text())
    phase_result = json.loads((directory / "capture-phase.json").read_text())
    request = phase_result["cases"].get(CASES[2])
    interval = summary.get("captured_interval_mono_ns")
    enclosed = bool(interval and request and
                    interval[0] <= request["dispatch_mono_ns"] <= request["native_drained_ns"] <= interval[1])
    coverage = {"profiled_request_and_native_drain_enclosed": enclosed, "cuda_trace_complete": summary["complete"],
                "captured_interval_mono_ns": interval, "same_request_and_outputs": phase_result.get("same_request_and_outputs"),
                "overhead_eligible": False, "performance_eligible": False}
    with (destination / "profiled-request-coverage.json").open("x") as file:
        json.dump(coverage, file, indent=2)
        file.write("\n")
    return 0 if enclosed and result.returncode == 0 else 2


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    phase = modes.add_parser("run")
    phase.add_argument("--run", required=True)
    phase.add_argument("--native-manifest-sha256", required=True)
    phase.add_argument("--work-deadline-ns", required=True, type=int)
    phase.add_argument("--teardown-deadline-ns", required=True, type=int)
    front = modes.add_parser("serve")
    front.add_argument("config", type=Path)
    front.add_argument("capture", type=Path)
    offline = modes.add_parser("export")
    offline.add_argument("evidence", type=Path)
    offline.add_argument("destination", type=Path)
    args = cli.parse_args()
    if args.mode == "export":
        return export(args.evidence, args.destination)
    queue = load_r5()
    if args.mode == "serve":
        return serve(queue, args.config, args.capture)
    queue.inputs.readonly_mount(R5)
    require(re.fullmatch(r"[a-zA-Z0-9_.:-]{1,96}", args.run) and HEX.fullmatch(args.native_manifest_sha256),
            "invalid lease run identity or manifest digest")

    def stop(*_):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, stop)
    return run(queue, args)


if __name__ == "__main__":
    sys.exit(main())
