#!/usr/bin/env python3
"""Join a bounded CUDA capture with the overnight harness's host telemetry."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
import re


GPU = {"kernel", "memcpy", "peer_copy", "memset"}
API = {"runtime", "driver"}
COUNTERS = ("swaps", "h2d_bytes", "d2h_bytes", "movement_ns", "gather_ns", "repack_ns",
            "writeback_ns", "hits", "misses", "cpu_exposed_ns", "accepted", "offered",
            "accepted_length", "committed", "cycle_ns", "cycle_ns_per_committed", "hit_pct",
            "cpu_service_requests", "cpu_service_busy_ns")
IDENTITY = ("request_id", "lane", "lane_generation", "window_id", "ticket", "stage", "phase")
OPAQUE = re.compile(r"[a-zA-Z0-9_.:-]{1,128}\Z")
LOSS = ("cupti_dropped", "buffer_exhaustion", "discarded", "incomplete", "unknown_kinds",
        "read_errors", "drop_query_errors", "flush_errors", "disable_errors", "outstanding_buffers",
        "queue_dropped_buffers", "queue_dropped_bytes")
RAW_LIMIT = 128 << 20
LINE_LIMIT = 1 << 20
HOST_LIMIT = 64 << 20
HOST_FILE_LIMIT = 32 << 20
RECEIPT_LIMIT = 256 << 10


def opaque(value):
    if isinstance(value, str) and OPAQUE.fullmatch(value):
        return value
    return None


def number(value):
    if (type(value) is int and -(1 << 64) < value < (1 << 64)) or (type(value) is float and math.isfinite(value)):
        return value
    return None


def uint(value, *, minimum=0, maximum=(1 << 64) - 1):
    return type(value) is int and minimum <= value <= maximum


def reject_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def unique_object(pairs):
    row = {}
    for key, value in pairs:
        if key in row:
            raise ValueError("duplicate JSON key")
        row[key] = value
    return row


def decode(raw):
    row = json.loads(raw, parse_constant=reject_constant, object_pairs_hook=unique_object)
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    return row


def bounded_object(path, size):
    with path.open("rb") as stream:
        raw = stream.read(size + 1)
    if len(raw) > size:
        raise ValueError(f"input exceeds bounds: {path.name}")
    return decode(raw), sha256(raw).hexdigest()


def jsonl(path, limit, *, faults=None):
    with path.open("rb") as stream:
        while line := stream.readline(min(LINE_LIMIT, limit) + 1):
            limit -= len(line)
            if limit < 0 or len(line) > LINE_LIMIT:
                raise ValueError(f"input exceeds bounds: {path.name}")
            if not line.endswith(b"\n"):
                if faults is None:
                    raise ValueError(f"unterminated record: {path.name}")
                faults["unterminated_record"] += 1
                return
            try:
                yield decode(line)
            except (ValueError, UnicodeError, RecursionError):
                if faults is None:
                    raise ValueError(f"malformed JSONL record: {path.name}") from None
                faults["malformed_record"] += 1


def host_rows(path, *, ordered=True):
    previous = 0
    if not path.is_file():
        return
    for row in jsonl(path, HOST_FILE_LIMIT):
        if ordered:
            stamp = row.get("monotonic_ns")
            if not uint(stamp, minimum=max(1, previous)):
                raise ValueError(f"invalid or decreasing host timestamp: {path.name}")
            previous = stamp
        yield row


def write_json(file, row):
    file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


class Clock:
    def __init__(self, anchors):
        points = [row.get("point") for row in anchors]
        if len(anchors) < 2 or points[0] != "start" or points[-1] != "stop" or any(
                point != "sample" for point in points[1:-1]):
            raise ValueError("capture lacks ordered start/sample/stop clock anchors")
        self.cupti = []
        self.mono = []
        self.wall_mono = []
        self.utc = []
        self.bracket_ns = 0
        self.offset_error_ns = 0
        wall_errors = []
        previous_hi = 0
        for row in anchors:
            values = [row.get(key) for key in ("cupti_ns", "mono_before_ns", "mono_after_ns",
                                              "utc_ns", "utc_mono_before_ns", "utc_mono_after_ns")]
            if not all(uint(value, minimum=1) for value in values):
                raise ValueError("invalid clock timestamp type or unit")
            cupti, lo, hi, utc, wall_lo, wall_hi = values
            if not lo <= cupti <= hi <= wall_lo <= wall_hi:
                raise ValueError("CUPTI timestamp outside its CLOCK_MONOTONIC bracket")
            if lo <= previous_hi or (self.mono and cupti <= self.cupti[-1]):
                raise ValueError("non-increasing monotonic clock anchors")
            self.bracket_ns = max(self.bracket_ns, hi - lo, wall_hi - wall_lo)
            if self.bracket_ns > 1_000_000:
                raise ValueError("clock bracket too wide")
            midpoint = (lo + hi) // 2
            self.offset_error_ns = max(self.offset_error_ns, abs(cupti - midpoint))
            self.cupti.append(cupti)
            self.mono.append(midpoint)
            self.wall_mono.append((wall_lo + wall_hi) // 2)
            self.utc.append(utc)
            wall_errors.append((wall_hi - wall_lo + 1) // 2)
            previous_hi = wall_hi
        offsets = [wall - mono for wall, mono in zip(self.utc, self.wall_mono)]
        self.utc_steps = [
            i for i in range(len(offsets) - 1)
            if abs(offsets[i + 1] - offsets[i]) >
            1000 + wall_errors[i] + wall_errors[i + 1] + (self.wall_mono[i + 1] - self.wall_mono[i]) // 1000
        ]
        self.end = self.mono[-1]
        self.end_cupti = self.cupti[-1]

    @staticmethod
    def interpolate(x, axis, values):
        i = min(len(axis) - 2, max(0, bisect_right(axis, x) - 1))
        return values[i] + (x - axis[i]) * (values[i + 1] - values[i]) // (axis[i + 1] - axis[i])

    def bound(self, budget, max_ms):
        first, deadline = (budget.get(key) for key in ("first_enable_mono_ns", "deadline_mono_ns"))
        if not uint(first, minimum=1) or not uint(deadline) or deadline - first != max_ms * 1_000_000:
            raise ValueError("capture budget differs from the configured duration")
        if not first <= self.mono[0] < deadline:
            raise ValueError("capture started outside its enable budget")
        self.end = min(deadline, self.mono[-1])
        self.end_cupti = self.interpolate(self.end, self.mono, self.cupti)

    def monotonic(self, stamp):
        return self.interpolate(stamp, self.cupti, self.mono)

    def wall(self, mono):
        if not self.wall_mono[0] <= mono <= self.wall_mono[-1]:
            return None
        i = min(len(self.wall_mono) - 2, bisect_right(self.wall_mono, mono) - 1)
        if i in self.utc_steps:
            return None
        return self.interpolate(mono, self.wall_mono, self.utc)


def valid_activity(row, pid):
    required = ("start_ns", "end_ns", "correlation")
    kind = row["kind"]
    if kind in GPU:
        required += ("device", "context", "stream", "graph_id", "graph_node_id")
        if kind != "kernel":
            required += ("bytes",)
        if kind == "peer_copy":
            required += ("src_device", "dst_device", "src_context", "dst_context", "copy_kind")
        if kind == "memcpy":
            required += ("runtime_correlation", "copy_kind")
    else:
        required += ("api_pid", "tid", "cbid", "result")
        if row.get("api_pid") != pid or not uint(row.get("tid"), minimum=1, maximum=(1 << 32) - 1):
            return False
    if not all(uint(row.get(key), maximum=(1 << 32) - 1 if key in
                    {"device", "stream", "context", "graph_id", "correlation", "cbid", "api_pid", "result"}
                    else (1 << 64) - 1) for key in required):
        return False
    name = row.get("name")
    return set(row) <= {"kind", "name", *required} and (
        name is None or (isinstance(name, str) and len(name) <= 127 and name.isprintable()))


def file_identity(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def scan_capture(path, pid, start_ticks, source):
    faults = Counter()
    rows = jsonl(path, RAW_LIMIT, faults=faults)
    header = next(rows, {})
    if (header.get("kind"), header.get("schema"), header.get("pid"), header.get("start_ticks"),
        header.get("source")) != ("header", 2, pid, start_ticks, source):
        raise ValueError("capture header does not match the sealed native identity and source")
    header_valid = (
        all(uint(header.get(key), minimum=1, maximum=maximum) for key, maximum in
            (("max_ms", 15000), ("file_limit_bytes", RAW_LIMIT), ("client_buffer_bytes", 1 << 20),
             ("client_buffer_count", 16), ("queue_limit", 8))) and
        header["queue_limit"] <= header["client_buffer_count"] and
        header["file_limit_bytes"] >= path.stat().st_size and
        all(uint(header.get(key)) and header[key] == 28 for key in ("cupti_header_api", "cupti_runtime_api")) and
        header.get("timestamp_clock") == "CLOCK_MONOTONIC" and header.get("timestamp_unit") == "ns" and
        header.get("tid_type") == "linux_gettid" and header.get("cuda_graph_mode") == "node_activity" and
        header.get("graph_id_scope") == "native_process"
    )
    if not header_valid:
        faults["invalid_header_metadata"] += 1
    anchors = []
    footer, status, setup, budget, buffers = {}, {}, {}, {}, {}
    armed = False
    activity_count = 0
    for row in rows:
        kind = row.get("kind")
        if not isinstance(kind, str):
            faults["invalid_record_kind"] += 1
        elif footer:
            faults["record_after_footer"] += 1
        elif kind == "clock" and len(anchors) < 64:
            anchors.append(row)
        elif kind == "footer":
            footer = row
        elif (kind == "activity_status" and isinstance(row.get("activity"), str) and
              row["activity"] in GPU | API and row["activity"] not in status and uint(row.get("status"))):
            status[row["activity"]] = row["status"]
        elif kind == "armed" and not armed and uint(row.get("unix_ns"), minimum=1):
            armed = True
        elif kind == "clock_setup" and not setup:
            setup = row
        elif kind == "budget" and not budget:
            budget = row
        elif (kind == "buffer_limit" and isinstance(row.get("attribute"), str) and
              row["attribute"] in {"device_bytes", "device_pool_limit", "device_preallocate"} and
              row["attribute"] not in buffers and uint(row.get("value"), minimum=1) and uint(row.get("status"))):
            buffers[row["attribute"]] = {"value": row["value"], "status": row["status"]}
        elif kind == "setup_error" and uint(row.get("status")):
            faults["setup_error"] += 1
        elif kind in GPU | API:
            activity_count += 1
            if not valid_activity(row, pid):
                faults["invalid_activity"] += 1
        else:
            faults["invalid_metadata_record"] += 1

    clock_error = None
    try:
        if not header_valid or any(not uint(setup.get(key)) or setup[key] != expected for key, expected in
                                   (("timestamp_status", 0), ("tid_status", 0), ("read_tid_status", 0), ("tid_type", 1))):
            raise ValueError("monotonic clock or Linux TID setup unverified")
        clock = Clock(anchors)
        clock.bound(budget, header["max_ms"])
    except ValueError as exc:
        clock = None
        clock_error = str(exc)

    loss = {key: footer.get(key) if uint(footer.get(key)) else None for key in LOSS}
    reason = opaque(footer.get("reason")) or "MISSING_FOOTER"
    if footer and (not uint(footer.get("activity_records")) or footer["activity_records"] != activity_count or
                   type(footer.get("capped")) is not bool or any(value is None for value in loss.values()) or
                   (reason == "BYTE_LIMIT" and not footer["capped"]) or
                   (footer["capped"] and reason in {"STOP", "DURATION"})):
        faults["invalid_footer"] += 1
    partial_path = path.with_name(f"partial.{pid}.json")
    if partial_path.exists():
        try:
            receipt, _ = bounded_object(partial_path, RECEIPT_LIMIT)
            if (receipt.get("status"), receipt.get("pid"), receipt.get("start_ticks")) != ("PARTIAL", pid, start_ticks):
                raise ValueError("mismatched partial receipt")
            reason = opaque(receipt.get("reason")) or "INVALID_PARTIAL_RECEIPT"
        except (ValueError, OSError):
            reason = "INVALID_PARTIAL_RECEIPT"
        faults["partial_receipt"] += 1
    configured = set(buffers) == {"device_bytes", "device_pool_limit", "device_preallocate"} and all(
        row["status"] == 0 for row in buffers.values())
    complete = bool(clock and armed and configured and reason in {"STOP", "DURATION"} and
                    set(status) == GPU | API and all(code == 0 for code in status.values()) and
                    not faults and all(value == 0 for value in loss.values()))
    return header, clock, {
        "complete": complete, "clock_error": clock_error, "activity_status": status, "buffer_settings": buffers,
        "reason": reason, "loss": loss, "input_faults": faults, "raw_activity_count": activity_count,
        "capped": footer.get("capped") is True, "clock_anchors": anchors, "budget": budget,
        "captured_interval_mono_ns": [clock.mono[0], clock.end] if clock else None,
        "utc_discontinuities": clock.utc_steps if clock else None,
        "max_clock_bracket_ns": clock.bracket_ns if clock else None,
        "max_anchor_offset_ns": clock.offset_error_ns if clock else None,
    }


def observed_utc(value):
    if not isinstance(value, str):
        return None
    try:
        delta = datetime.fromisoformat(value) - datetime(1970, 1, 1, tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None
    return ((delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds) * 1000


def point(name, stamp, owner=None, **fields):
    return {"kind": "host", "name": name, "start_mono_ns": stamp, "end_mono_ns": stamp,
            "request_id": owner, **fields}


def protocol(path):
    """The overnight tape has one control leg and independently interleaved admitted slots."""
    control = None
    lanes = {}
    for entry in host_rows(path):
        stamp = entry["monotonic_ns"]
        kind, op = entry["kind"], entry.get("op")
        owner, slot = opaque(entry.get("id")), entry.get("slot")
        utc = observed_utc(entry.get("utc"))
        if kind in {"http-open", "http-close"} and owner:
            yield point(kind, stamp, owner, utc_ns=utc)
        elif kind == "send" and op in {"GEN", "BGEN"}:
            if not owner or (op == "BGEN" and not uint(slot, maximum=63)) or (op == "GEN" and slot is not None):
                raise ValueError("invalid framed native send identity")
            if control is not None:
                raise ValueError("overlapping native control legs")
            control = (owner, slot)
            yield point(op, stamp, owner, lane=slot, utc_ns=utc)
        elif kind == "control" and op in {"STOP", "BSTOP", "BYIELD"}:
            yield point(op, stamp, owner, lane=slot, utc_ns=utc)
        elif kind == "recv" and op == "READY":
            yield point(op, stamp, utc_ns=utc)
        elif kind == "recv" and op in {"RESUME", "DONE", "BADM", "BDONE"}:
            fields = entry["fields"]
            required_length = {"DONE": 8, "BADM": 2, "BDONE": 7}.get(op)
            if not isinstance(fields, list) or (required_length is not None and len(fields) != required_length):
                raise ValueError(f"invalid framed native {op} fields")
            data = {}
            if op == "BDONE":
                slot = int(fields[0])
                owner = lanes.pop(slot, None)
                data = {"committed": int(fields[1]), "accepted": int(fields[4]), "offered": int(fields[5]),
                        "rounds": int(fields[6])}
            elif control:
                owner, slot = control
                if op == "DONE":
                    data = {"committed": int(fields[0]), "accepted": int(fields[5]), "offered": int(fields[6])}
                    if slot is None:
                        control = None
                if op == "BADM":
                    if int(fields[0]) != slot:
                        raise ValueError("native slot differs from BGEN")
                    if fields[1] == "1":
                        if slot in lanes:
                            raise ValueError("native slot reused while active")
                        lanes[slot] = owner
                    control = None
            yield point(op, stamp, owner, lane=slot, utc_ns=utc, **data)


def normalized(path, context):
    """Optional parent-produced sanitized records with explicit window membership."""
    for row in host_rows(path):
        if any(row.get(key) != context[key] for key in
               ("native_pid", "native_start_ticks", "run", "arm", "launch_receipt_sha256")):
            raise ValueError("frame launch receipt differs from the capture")
        kind, start = row["kind"], row["monotonic_ns"]
        end = row.get("end_monotonic_ns", start)
        if not uint(start, minimum=1) or not uint(end, minimum=start):
            raise ValueError("invalid frame interval")
        name = opaque(row.get("name")) or kind
        if kind not in {"sse", "frame", "window", "counter"}:
            raise ValueError("unknown normalized host record kind")
        fields = {key: value for key in IDENTITY if (value := row.get(key)) is not None
                  and (uint(value) or opaque(value))}
        if kind == "window":
            owners = row.get("request_ids", [])
            if (not fields.get("window_id") or start == end or not isinstance(owners, list) or len(owners) > 64 or
                    any(opaque(owner) is None for owner in owners) or "request_id" in fields):
                raise ValueError("invalid explicit window membership")
            fields["request_ids"] = list(dict.fromkeys(owners))
            for key in ("device", "context", "stream", "correlation"):
                if key in row:
                    if not uint(row[key], maximum=(1 << 32) - 1):
                        raise ValueError("invalid explicit CUDA binding")
                    fields[key] = row[key]
        if number(row.get("committed")) and number(row.get("cycle_ns")) is not None:
            fields["cycle_ns_per_committed"] = row["cycle_ns"] / row["committed"]
        yield {"kind": kind, "name": name, "start_mono_ns": start, "end_mono_ns": end, **fields,
               **{key: row[key] for key in COUNTERS if number(row.get(key)) is not None}}


def sse(rows):
    """Read benchmark result timings while ignoring its contents and request bodies."""
    for row in rows:
        owner = opaque(row.get("id"))
        if not owner:
            raise ValueError("SSE result lacks an opaque response ID")
        previous = 0
        for field, name in (("started", "client-send"), ("first_content", "first-content"),
                            ("last_content", "last-content"), ("ended", "sse-done")):
            if row.get(field) is None:
                continue
            stamp = number(row[field])
            if stamp is None or not 0 < stamp < 2**34 or stamp < previous:
                raise ValueError("invalid or decreasing client SSE timestamp")
            yield point(name, round(stamp * 1e9), owner, kind="sse")
            previous = stamp


def case_data(path):
    row, _ = bounded_object(path, HOST_FILE_LIMIT)
    requests = row["http"]["requests"]
    yield from sse(requests)
    stats = row.get("native_timing", {})
    if not requests or not stats:
        return
    stamp = round(max(request["ended"] for request in requests) * 1e9)
    scope = "shared_case_reports" if len(requests) > 1 else opaque(stats.get("cpu_totals_scope"))
    for phase, counters in stats.get("phase_totals", {}).items():
        if phase not in {"warmup", "prefill", "window", "prefix"}:
            continue
        metrics = {}
        for source, keys in (
            ("swaps", ("swaps",)), ("weight_bytes_each_way", ("h2d_bytes", "d2h_bytes")),
            ("move_ms", ("movement_ns",)), ("alloc_gather_ms", ("gather_ns",)),
            ("repack_ms", ("repack_ns",)), ("ram_writeback_ms", ("writeback_ns",)),
        ):
            if (value := number(counters.get(source))) is not None:
                metrics.update({key: round(value * 1e6) if source.endswith("_ms") else value for key in keys})
        yield point(f"admission {phase}", stamp, kind="counter", scope=scope, **metrics)
    cpu = {}
    for source, key in (("cpu_exposed_ms", "cpu_exposed_ns"), ("cpu_service_busy_ms", "cpu_service_busy_ns"),
                        ("cpu_service_requests", "cpu_service_requests")):
        if (value := number(stats.get(source))) is not None:
            cpu[key] = round(value * 1e6) if source.endswith("_ms") else value
    if cpu:
        yield point("CPU service totals", stamp, kind="counter", scope=scope, **cpu)


def host_data(args, native, context):
    directory = args.host_dir
    records = list(protocol(directory / "protocol-events.jsonl"))
    for row in host_rows(directory / "phase-events.jsonl"):
        if row.get("native_pid") not in (None, native["pid"]):
            raise ValueError("phase record belongs to a different native process")
        if phase := opaque(row.get("phase")):
            records.append(point(phase, row["monotonic_ns"], phase=phase, utc_ns=observed_utc(row.get("utc"))))
    if args.frames:
        records.extend(normalized(args.frames, context))
    if args.sse:
        records.extend(sse(host_rows(args.sse, ordered=False)))
    for case in args.case:
        records.extend(case_data(case))
    return sorted(records, key=lambda row: row["start_mono_ns"])


def cuda_rows(path, clock, hosts, pid, filtered):
    phases = [row for row in hosts if row.get("phase") and row["kind"] == "host"]
    keys = ("correlation", "device", "context", "stream")
    bindings = defaultdict(list)
    for row in hosts:
        if row["kind"] == "window" and all(key in row for key in keys) and row["correlation"]:
            bindings[tuple(row[key] for key in keys)].append(row)
    phase_stamps = [row["start_mono_ns"] for row in phases]
    for row in jsonl(path, RAW_LIMIT, faults=Counter()):
        kind = row.get("kind")
        if kind == "footer":
            return
        if not isinstance(kind, str) or kind not in GPU | API:
            continue
        if not valid_activity(row, pid):
            filtered[f"{kind}.invalid_schema"] += 1
            continue
        start, end = row["start_ns"], row["end_ns"]
        if not start or end < start:
            filtered[f"{kind}.invalid_time"] += 1
            continue
        if end < clock.cupti[0] or start > clock.end_cupti:
            filtered[f"{kind}.outside_interval"] += 1
            continue
        lo, hi = max(start, clock.cupti[0]), min(end, clock.end_cupti)
        mono, end_mono = clock.monotonic(lo), clock.monotonic(hi)
        clipped = lo != start or hi != end
        i = bisect_right(phase_stamps, mono) - 1
        # Graph node IDs are uint64. Keep their full precision in browser-based tools.
        if "graph_node_id" in row:
            row["graph_node_id"] = str(row["graph_node_id"]) if row["graph_node_id"] else None
        if row.get("graph_id") == 0:
            row["graph_id"] = None
        if kind in API:
            row["tid_type"] = "linux_gettid"
        if not clipped and i >= 0 and (i + 1 == len(phases) or end_mono <= phase_stamps[i + 1]):
            row["phase"] = phases[i]["phase"]
        # A clipped event's original interval extends outside the verified clock range.
        # Even if its clipped projection fits one window, ownership is unavailable.
        if not clipped:
            overlaps = [window for window in bindings.get(tuple(row.get(key) for key in keys), ())
                        if window["start_mono_ns"] < end_mono and mono < window["end_mono_ns"]]
            if len(overlaps) == 1:
                window = overlaps[0]
                if window["start_mono_ns"] <= mono and end_mono <= window["end_mono_ns"]:
                    row.update({key: window[key] for key in (*IDENTITY, "request_ids") if key in window})
        yield row | {"start_mono_ns": mono, "end_mono_ns": end_mono,
                     "utc_ns": clock.wall(mono), "clipped_to_capture": clipped,
                     "original_start_cupti_ns": start, "original_end_cupti_ns": end}


GPU_FIELDS = ("gpu_pct", "memory_activity_pct", "memory_used_bytes", "memory_total_bytes", "power_mw",
              "temp_c", "sm_mhz", "mem_mhz", "clock_event_bits", "pcie_tx_kib_s", "pcie_rx_kib_s")
GPU_ERRORS = {"util": ("gpu_pct", "memory_activity_pct"), "memory": ("memory_used_bytes", "memory_total_bytes"),
              "power": ("power_mw",), "temperature": ("temp_c",)}


def error_text(value):
    return value[:256] if isinstance(value, str) else str(value) if uint(value) else "unavailable"


def resources(path, native, devices):
    for row in host_rows(path):
        stamp = row["monotonic_ns"]
        if row.get("native_pid") not in (None, native["pid"]):
            raise ValueError("sample belongs to a different native process")
        metrics, unavailable, resolution = {}, {}, {}
        errors = row.get("errors", {})

        def add(label, value, failure=None, period=None):
            if number(value) is not None and failure is None:
                metrics[label] = value
                resolution[label] = period if uint(period, minimum=1) else None
            else:
                unavailable[label] = error_text(failure) if failure is not None else "not sampled"

        proc = row.get("native", {})
        if proc and (proc.get("pid"), proc.get("start_ticks")) != (native["pid"], native["start_ticks"]):
            raise ValueError("resource sample native identity changed")
        for key in ("rss_bytes", "sampled_busy_cores", "minor_faults", "major_faults", "thread_count"):
            add(f"native.{key}", proc.get(key), errors.get("native") or errors.get("native-identity"))
        for section, keys in (("cpu_cgroup", ("usage_usec", "nr_throttled", "throttled_usec")),
                              ("memory_cgroup", ("memory.current", "memory.peak", "memory.swap.current"))):
            for key in keys:
                value = row.get(section, {}).get(key)
                if isinstance(value, str) and value.isdecimal() and len(value) <= 20:
                    value = int(value)
                add(f"cgroup.{key}", value, errors.get(section))
        for node, value in row.get("native_resident_numa_bytes", {}).items():
            if opaque(node):
                add(f"numa.{node}.bytes", value, errors.get("native_resident_numa_bytes"))
        cards = {}
        for card in row.get("gpus", []):
            uuid = opaque(card.get("uuid"))
            if not uuid or uuid in cards:
                raise ValueError("invalid or repeated telemetry GPU UUID")
            cards[uuid] = card
        for uuid in dict.fromkeys([*devices, *cards]):
            label = f"gpu{devices.index(uuid)}" if uuid in devices else uuid
            card = cards.get(uuid, {})
            failures = {field: value for key, value in card.get("unavailable", {}).items()
                        for field in GPU_ERRORS.get(key, (key,)) if opaque(field)}
            for key in GPU_FIELDS:
                add(f"{label}.{key}", card.get(key), failures.get(key) or errors.get("gpus"),
                    card.get("resolution_ns", {}).get(key))
            unavailable.update({f"{label}.{key}": error_text(value) for key, value in failures.items()
                                if key not in GPU_FIELDS})
        errors = {f"observer.{key}": error_text(value) for key, value in errors.items() if opaque(key)}
        yield point("resource sample", stamp, kind="resource", phase=opaque(row.get("phase")),
                    utc_ns=observed_utc(row.get("utc")), metrics=metrics, unavailable=unavailable | errors,
                    resolution_ns=resolution)


def observer_errors(path, native):
    for row in host_rows(path):
        if row.get("native_pid") not in (None, native["pid"]):
            raise ValueError("observer error belongs to a different native process")
        key = opaque(row.get("where")) or "unknown"
        yield point("observer error", row["monotonic_ns"], kind="resource",
                    utc_ns=observed_utc(row.get("utc")), metrics={}, resolution_ns={},
                    unavailable={f"observer.{key}": error_text(row.get("error"))})


CSV_FIELDS = ("kind", "name", "run", "arm", "native_pid", "start_mono_ns", "end_mono_ns", "utc_ns",
              *IDENTITY, "request_ids", "scope", "device", "context", "stream", "graph_id", "graph_node_id",
              "correlation", "runtime_correlation", "tid", "tid_type", "cbid", "result", "bytes",
              "copy_kind", "src_device", "dst_device", "src_context", "dst_context", *COUNTERS, "rounds",
              "original_start_cupti_ns", "original_end_cupti_ns", "clipped_to_capture", "capture_health")


class Export:
    def __init__(self, files, out, origin, context):
        self.jsonl = files.enter_context((out / "timeline.jsonl").open("x"))
        self.csv = csv.DictWriter(files.enter_context((out / "timeline.csv").open("x", newline="")),
                                  fieldnames=CSV_FIELDS, extrasaction="ignore")
        self.csv.writeheader()
        self.resource_csv = csv.writer(files.enter_context((out / "resources.csv").open("x", newline="")))
        self.resource_csv.writerow(("run", "arm", "native_pid", "monotonic_ns", "metric", "value", "unavailable", "resolution_ns"))
        self.trace = files.enter_context((out / "perfetto.json").open("x"))
        self.trace.write('{"displayTimeUnit":"ms","traceEvents":[\n')
        self.origin, self.context = origin, context
        self.tracks = {}
        self.first = True

    def event(self, value):
        if not self.first:
            self.trace.write(",\n")
        self.first = False
        self.trace.write(json.dumps(value, separators=(",", ":"), allow_nan=False))

    def track(self, label):
        if label not in self.tracks:
            track = len(self.tracks) + 1
            self.tracks[label] = track
            self.event({"ph": "M", "name": "thread_name", "pid": 1, "tid": track, "args": {"name": label}})
        return self.tracks[label]

    def add(self, row):
        row = self.context | row
        write_json(self.jsonl, row)
        self.csv.writerow(row | {"request_ids": ",".join(row.get("request_ids", [])),
                                 "capture_health": json.dumps(row["capture_health"], separators=(",", ":"))
                                 if "capture_health" in row else ""})
        start, end, kind = row["start_mono_ns"], row["end_mono_ns"], row["kind"]
        event = {"cat": kind, "pid": 1, "ts": (start - self.origin) / 1000}
        if kind == "resource":
            track = self.track("Resource samples")
            for metric, val in row["metrics"].items():
                resolution = row["resolution_ns"].get(metric)
                self.resource_csv.writerow((row["run"], row["arm"], row["native_pid"], start, metric, val, "",
                                            resolution if resolution is not None else "unknown"))
                self.event(event | {"ph": "C", "name": metric, "tid": track, "args": {"value": val}})
            for metric, reason in row["unavailable"].items():
                self.resource_csv.writerow((row["run"], row["arm"], row["native_pid"], start, metric, "", reason,
                                            "unknown"))
            self.event(event | {"ph": "i", "s": "t", "name": row["name"], "tid": track,
                                "args": {"unavailable": row["unavailable"], "resolution_ns": row["resolution_ns"]}})
            return
        if kind == "capture_health":
            self.resource_csv.writerow((row["run"], row["arm"], row["native_pid"], start, "capture_health", "",
                                        json.dumps(row["capture_health"], separators=(",", ":")), ""))
        if kind in GPU:
            track = f"GPU {row['device']} / context {row['context']} / stream {row['stream']} / {kind}"
        elif kind in API:
            # Runtime calls may nest driver calls on the same OS thread.
            track = f"Linux TID {row['tid']} / {kind}"
        else:
            track = row.get("request_id") or ("Shared windows" if kind == "window" else "Host phases")
        args = {key: val for key, val in row.items() if val is not None and key != "name"}
        event.update(name=row.get("name") or kind, tid=self.track(track), args=args)
        if start < end:
            event.update(ph="X", dur=(end - start) / 1000)
        else:
            event.update(ph="i", s="t")
        self.event(event)

    def close(self):
        self.trace.write("\n]}\n")


def svg(path, title, subtitle, width, height, body, *, health=None):
    with path.open("x") as output:
        output.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                     f'viewBox="0 0 {width} {height}"><title>{escape(title)}</title>\n'
                     f'<rect width="100%" height="100%" fill="#101827"/>\n'
                     f'<g font-family="system-ui,sans-serif" fill="#e2e8f0">'
                     f'<text x="20" y="29" font-size="20">{escape(title)}</text>'
                     f'<text x="20" y="52" font-size="12" fill="#aab8cb">{escape(subtitle)}</text>\n')
        if health is not None:
            details = escape(json.dumps(health, separators=(",", ":")))
            output.write(f'<desc>{details}</desc>\n')
            color = "#f5ba67" if not health["complete"] else "#90d8a8"
            status = "PARTIAL" if not health["complete"] else "Trace complete"
            output.write(f'<text x="{width - 350}" y="29" font-size="12" fill="{color}">'
                         f'<title>{details}</title>{status} · {escape(health["reason"])}</text>\n')
        output.writelines(body)
        output.write("</g></svg>\n")


PALETTE = {"graph kernel": "#54c7d4", "kernel · graph unknown": "#f5ba67", "copy / memset": "#bc9cf0",
           "runtime": "#78baff", "driver": "#90d8a8", "window": "#e77a9d"}


class Swimlane:
    width = 950

    def __init__(self, start, end, devices):
        self.start, self.end = start, end
        self.lines = {(f"GPU {i}", kind): bytearray(self.width) for i in range(devices) for kind in
                      ("graph kernel", "kernel · graph unknown", "copy / memset")}
        for key in (("CPU", "runtime"), ("CPU", "driver"), ("Host", "window")):
            self.lines[key] = bytearray(self.width)

    def add(self, row):
        kind = row["kind"]
        if kind in GPU:
            dimension = ("graph kernel" if row.get("graph_node_id") or row.get("graph_id") else
                         "kernel · graph unknown") if kind == "kernel" else "copy / memset"
            key = f"GPU {row['device']}", dimension
        elif kind in API:
            key = "CPU", kind
        elif kind == "window":
            key = "Host", kind
        else:
            return
        start, end = row["start_mono_ns"], row["end_mono_ns"]
        if start >= self.end or end <= self.start:
            return
        if key not in self.lines:
            self.lines[key] = bytearray(self.width)
        line = self.lines[key]
        span = self.end - self.start
        first = max(0, (start - self.start) * self.width // span)
        last = min(self.width, max(first + 1, ((end - self.start) * self.width + span - 1) // span))
        line[first:last] = b"\1" * (last - first)

    def write(self, path, health):
        body = []
        for i, ((label, kind), occupied) in enumerate(self.lines.items()):
            y = 78 + i * 22
            body.append(f'<text x="20" y="{y + 11}" font-size="12">{label} · {kind}</text>\n')
            body.append(f'<rect x="170" y="{y}" width="{self.width}" height="14" fill="#263247"/>\n')
            for run in re.finditer(b"\1+", occupied):
                body.append(f'<rect x="{170 + run.start()}" y="{y}" width="{run.end() - run.start()}" '
                            f'height="14" fill="{PALETTE[kind]}"/>\n')
        for step in range(6):
            body.append(f'<text x="{170 + step * 186}" y="{90 + len(self.lines) * 22}" font-size="12">'
                        f'{(self.end - self.start) / 1e9 * step / 5:.3f}s</text>\n')
        note = "A colored bin contains recorded work. Blank bins show no recorded activity."
        if not health["complete"]:
            note = "Partial capture. " + note
        svg(path, "CUDA activity by device", note, 1150, 114 + len(self.lines) * 22, body, health=health)


def waterfall(path, records, health):
    requests = defaultdict(list)
    for row in records:
        if row.get("request_id"):
            requests[row["request_id"]].append(row)
    if not requests:
        svg(path, "Request waterfall", "Request timing is unavailable.", 1150, 75, [], health=health)
        return
    start = min(row["start_mono_ns"] for rows in requests.values() for row in rows)
    span = max(row["end_mono_ns"] for rows in requests.values() for row in rows) - start or 1
    body = []
    colors = {"sse": "#f5ba67", "host": "#54c7d4", "frame": "#90d8a8", "counter": "#bc9cf0"}
    for i, (owner, rows) in enumerate(requests.items()):
        y = 82 + i * 28
        body.append(f'<text x="20" y="{y + 5}" font-size="12"><title>{escape(owner)}</title>'
                    f'{escape(owner[:25])}</text><path d="M 205 {y} H 1105" stroke="#42516a"/>\n')
        edges = {row["name"]: row["start_mono_ns"] for row in rows}
        for first, last, color, label in (
            ("client-send", "first-content", "#487482", "Client send to first content"),
            ("first-content", "last-content", "#a6793e", "Streamed content interval"),
            ("BGEN", "BADM", "#3b8a93", "Batched native admission"),
            ("BADM", "BDONE", "#5c7767", "Admitted native lane"),
            ("GEN", "DONE", "#3b8a93", "Solo native request"),
        ):
            if first not in edges or last not in edges or edges[first] >= edges[last]:
                continue
            x = 205 + 900 * (edges[first] - start) / span
            width = max(1, 900 * (edges[last] - edges[first]) / span)
            offset = 5 if first in {"client-send", "first-content"} else -9
            duration = (edges[last] - edges[first]) / 1e6
            body.append(f'<rect x="{x:.2f}" y="{y + offset}" width="{width:.2f}" height="4" '
                        f'fill="{color}"><title>{label} · {duration:.3f} ms</title></rect>\n')
        for row in rows:
            x = 205 + 900 * (row["start_mono_ns"] - start) / span
            width = max(2, 900 * (row["end_mono_ns"] - row["start_mono_ns"]) / span)
            body.append(f'<rect x="{x:.2f}" y="{y - 6}" width="{width:.2f}" height="12" '
                        f'fill="{colors.get(row["kind"], "#bc9cf0")}"><title>{escape(row["name"])}'
                        f' at {(row["start_mono_ns"] - start) / 1e9:.6f}s</title></rect>\n')
    svg(path, "Request waterfall", f"Elapsed {span / 1e9:.3f} s · native/HTTP blue · client SSE gold",
        1150, 91 + len(requests) * 28, body, health=health)


def pressure(path, samples, health):
    # Points show actual observations and leave a visible gap for missing samples.
    names = sorted({name for row in samples for name in row["metrics"] | row["unavailable"]})
    body = []
    start = min((row["start_mono_ns"] for row in samples), default=0)
    span = max((row["start_mono_ns"] for row in samples), default=0) - start or 1
    for i, name in enumerate(names):
        y = 77 + 29 * i
        values = [row["metrics"].get(name) for row in samples]
        observed = [v for v in values if v is not None]
        scale = max(max(observed, default=0), 1)
        body.append(f'<text x="20" y="{y + 12}" font-size="11">{escape(name)}</text>\n')
        label = f"max {max(observed):.4g}" if observed else "unavailable"
        body.append(f'<text x="350" y="{y + 12}" font-size="11">{label}</text>\n')
        for row, value in zip(samples, values):
            x = 450 + 670 * (row["start_mono_ns"] - start) / span
            if value is None:
                if reason := row["unavailable"].get(name):
                    body.append(f'<circle cx="{x:.1f}" cy="{y + 20}" r="1.7" fill="#f5ba67">'
                                f'<title>{escape(reason)}</title></circle>\n')
                continue
            at = y + 18 - 18 * value / scale
            body.append(f'<circle cx="{x:.1f}" cy="{at:.1f}" r="1.7" fill="#54c7d4">'
                        f'<title>{value:.6g}</title></circle>\n')
    note = f"{len(samples)} observer samples over {span / 1e9:.3f} s. Gold marks unavailable samples. Rows use independent scales."
    if not names:
        note = "Resource samples are unavailable."
    svg(path, "Resource pressure", note, 1150, 85 + 29 * len(names), body, health=health)


def counter_chart(path, records, health):
    rows = [row for row in records if row["kind"] == "counter" or "accepted" in row]
    values = Counter(row["accepted_length"] for row in rows if "accepted_length" in row)
    body = []
    for i, (key, count) in enumerate(sorted(values.items())):
        y = 75 + 24 * i
        body.append(f'<text x="20" y="{y + 13}" font-size="12">Accepted length {key}</text>'
                    f'<rect x="255" y="{y}" width="{700 * count / max(values.values()):.1f}" height="16" '
                    f'fill="#54c7d4"/><text x="980" y="{y + 13}" font-size="12">{count}</text>\n')
    metrics = [(row, key, row[key]) for row in rows for key in COUNTERS
               if key in row and key != "accepted_length"]
    for i, (row, key, value) in enumerate(metrics[:150]):
        label = row.get("request_id") or row.get("window_id") or row["name"]
        y = 93 + 24 * len(values) + 19 * i
        body.append(f'<text x="20" y="{y}" font-size="12">{escape(str(label))} · {escape(key)} '
                    f'· {value:.6g}</text>\n')
    note = "Accepted-length distribution from explicit pass counters." if values else (
        "Per-pass accepted lengths unavailable. Available native counters are listed below.")
    if len(metrics) > 150:
        note += " First 150 values shown. See the CSV for all values."
    svg(path, "Admission and speculation", note, 1150, 106 + 24 * len(values) + 19 * min(150, len(metrics)), body, health=health)


def report(args):
    paths = [args.host_dir / name for name in ("native-start.json", "protocol-events.jsonl", "phase-events.jsonl",
                                              "samples.jsonl", "telemetry-errors.jsonl")]
    paths.extend(path for path in (args.frames, args.sse, *args.case) if path)
    if len(paths) > 32 or sum(path.stat().st_size for path in paths if path.is_file()) > HOST_LIMIT:
        raise ValueError("aggregate host input exceeds bounds")
    native, receipt_sha = bounded_object(paths[0], RECEIPT_LIMIT)
    pid, start_ticks = native.get("pid"), native.get("start_ticks")
    if not uint(pid, minimum=1, maximum=(1 << 31) - 1) or not uint(start_ticks, minimum=1):
        raise ValueError("invalid native process identity")
    context = {"run": args.run, "arm": args.arm, "native_pid": pid, "native_start_ticks": start_ticks,
               "launch_receipt_sha256": receipt_sha}
    identity = file_identity(args.capture)
    header, clock, health = scan_capture(args.capture, pid, start_ticks, args.source)
    hosts = host_data(args, native, context)
    samples = sorted([*resources(paths[3], native, args.device_uuid), *observer_errors(paths[4], native)],
                     key=lambda row: row["start_mono_ns"])
    args.out.mkdir()
    observed_times = [row["start_mono_ns"] for row in (*hosts, *samples)]
    origin = min(observed_times + (clock.mono[:1] if clock else []) or [0])
    counts, durations, gpu_graph, filtered, clipped, covered = (Counter() for _ in range(6))
    devices = len(args.device_uuid)
    kernel_devices, activity_devices = set(), set()
    swimlane = Swimlane(clock.mono[0], clock.end, devices) if clock else None
    with ExitStack() as files:
        output = Export(files, args.out, origin, context)
        for row in hosts + samples:
            if swimlane:
                swimlane.add(row)
            utc = row.get("utc_ns")
            if utc is None and clock:
                utc = clock.wall(row["start_mono_ns"])
            output.add(row | {"utc_ns": utc})
        if clock:
            for row in cuda_rows(args.capture, clock, hosts, pid, filtered):
                kind = row["kind"]
                counts[kind] += 1
                duration = row["end_mono_ns"] - row["start_mono_ns"]
                durations[kind] += duration
                if row["clipped_to_capture"]:
                    clipped[kind] += 1
                elif kind in API or duration > 0:
                    covered[kind] += 1
                    if kind == "kernel":
                        kernel_devices.add(row["device"])
                if kind in GPU:
                    activity_devices.add(row["device"])
                    graph = "graph_observed" if row.get("graph_node_id") or row.get("graph_id") else "graph_unavailable"
                    gpu_graph[f"gpu{row['device']}.{kind}.{graph}"] += 1
                swimlane.add(row)
                output.add(row)
        missing = sorted((API | set(args.expect_activity)) - set(covered))
        if not covered["memcpy"] and not covered["peer_copy"]:
            missing.append("memcpy_or_peer_copy")
        missing_devices = sorted(set(range(devices)) - kernel_devices)
        unexpected_devices = sorted(activity_devices - set(range(devices)))
        if identity != file_identity(args.capture):
            health["input_faults"]["capture_changed_between_passes"] += 1
        # A wholly out-of-window record can be legitimate around enable/flush.
        invalid_filtered = any(".invalid_" in key for key in filtered)
        health["complete"] = bool(health["complete"] and not health["input_faults"] and not invalid_filtered and
                                  not missing and not missing_devices and not unexpected_devices)
        health.update(filtered_records=filtered, clipped_records=clipped, coverage_counts=covered,
                      missing_activity=missing, missing_kernel_devices=missing_devices,
                      unexpected_activity_devices=unexpected_devices)
        output.add(point("capture health", origin, kind="capture_health", capture_health=health))
        output.close()
    waterfall(args.out / "waterfall.svg", hosts, health)
    pressure(args.out / "pressure.svg", samples, health)
    counter_chart(args.out / "counters.svg", hosts, health)
    if swimlane:
        swimlane.write(args.out / "gpu.svg", health)
    else:
        svg(args.out / "gpu.svg", "CUDA activity by device", "CUDA clock correlation unavailable.",
            1150, 75, [], health=health)
    with (args.out / "summary.json").open("x") as file:
        json.dump(context | health | {"capture_header": header, "activity_counts": counts,
                  "activity_duration_sum_ns": durations, "graph_activity_counts": gpu_graph,
                  "device_uuids_in_cuda_order": args.device_uuid,
                  "host_observed_interval_mono_ns": [min(observed_times), max(observed_times)] if observed_times else None,
                  "expert_cpu_job_timing": None, "performance_eligible": False}, file, indent=2, allow_nan=False)
        file.write("\n")
    return 0 if health["complete"] else 2


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for path in ("capture", "host-dir", "out"):
        cli.add_argument("--" + path, type=Path, required=True)
    cli.add_argument("--frames", type=Path)
    cli.add_argument("--sse", type=Path)
    cli.add_argument("--case", action="append", type=Path, default=[])
    for key in ("run", "arm", "source"):
        cli.add_argument("--" + key, type=opaque, required=True)
    cli.add_argument("--device-uuid", action="append", default=[], type=opaque,
                     help="repeat in sealed logical CUDA order")
    cli.add_argument("--expect-activity", action="append", default=[], choices=sorted(GPU | API))
    args = cli.parse_args()
    if (not all([args.run, args.arm, args.source, *args.device_uuid]) or not 1 <= len(args.device_uuid) <= 64 or
            len(set(args.device_uuid)) != len(args.device_uuid)):
        cli.error("expected opaque run/arm/source IDs and at least one unique expected CUDA UUID")
    try:
        return report(args)
    except (ValueError, OSError, TypeError, AttributeError, KeyError, IndexError, OverflowError, RecursionError) as exc:
        cli.exit(1, f"invalid trace evidence: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
