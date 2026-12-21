#!/usr/bin/env python3
"""Join a bounded CUDA capture with the overnight harness's host telemetry."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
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
        "read_errors", "drop_query_errors", "flush_errors", "disable_errors", "outstanding_buffers")


def opaque(value):
    if isinstance(value, str) and OPAQUE.fullmatch(value):
        return value
    return None


def number(value):
    if isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value):
        return value
    return None


def jsonl(path, limit, *, tolerate_tail=False):
    with path.open("rb") as stream:
        size = 0
        for line in stream:
            size += len(line)
            if size > limit or len(line) > 1 << 20:
                raise ValueError(f"input exceeds bounds: {path.name}")
            if tolerate_tail and not line.endswith(b"\n"):
                return
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"expected an object in {path.name}")
            yield row


def host_rows(path):
    return jsonl(path, 32 << 20, tolerate_tail=True) if path.is_file() else ()


def write_json(file, row):
    file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


class Clock:
    def __init__(self, anchors):
        if len(anchors) < 2 or [anchors[0]["point"], anchors[-1]["point"]] != ["start", "stop"]:
            raise ValueError("capture lacks start/stop clock anchors")
        self.cupti = [p["cupti_ns"] for p in anchors]
        self.mono = [(p["mono_before_ns"] + p["mono_after_ns"]) // 2 for p in anchors]
        self.wall_mono = [(p["utc_mono_before_ns"] + p["utc_mono_after_ns"]) // 2 for p in anchors]
        self.utc = [p["utc_ns"] for p in anchors]
        self.bracket_ns = max(max(p["mono_after_ns"] - p["mono_before_ns"],
                                  p["utc_mono_after_ns"] - p["utc_mono_before_ns"]) for p in anchors)
        if not 0 <= self.bracket_ns <= 1_000_000 or min(self.cupti + self.mono + self.utc) <= 0:
            raise ValueError("invalid or too wide clock bracket")
        for i, (a, b) in enumerate(zip(self.cupti, self.cupti[1:])):
            dc = b - a
            dm = self.mono[i + 1] - self.mono[i]
            if dc <= 0 or abs(dc - dm) > 1_000_000 + dc // 200:
                raise ValueError("CUPTI and CLOCK_MONOTONIC disagree")
            if self.wall_mono[i + 1] <= self.wall_mono[i]:
                raise ValueError("non-increasing wall clock brackets")
        wall_offsets = [wall - mono for wall, mono in zip(self.utc, self.wall_mono)]
        self.utc_discontinuities = sum(abs(b - a) > 5_000_000 for a, b in zip(wall_offsets, wall_offsets[1:]))

    @staticmethod
    def interpolate(x, axis, values):
        i = min(len(axis) - 2, max(0, bisect_right(axis, x) - 1))
        return values[i] + (x - axis[i]) * (values[i + 1] - values[i]) // (axis[i + 1] - axis[i])

    def monotonic(self, stamp):
        return self.interpolate(stamp, self.cupti, self.mono)

    def wall(self, mono):
        if self.utc_discontinuities or not self.mono[0] <= mono <= self.mono[-1]:
            return None
        return self.interpolate(mono, self.wall_mono, self.utc)


def scan_capture(path, pid, start_ticks, source):
    rows = jsonl(path, 128 << 20, tolerate_tail=True)
    header = next(rows, {})
    if (header.get("kind"), header.get("schema"), header.get("pid"), header.get("start_ticks"),
        header.get("source")) != ("header", 1, pid, start_ticks, source):
        raise ValueError("capture header does not match the sealed native identity and source")
    anchors = []
    footer = {}
    status = {}
    activity_count = 0
    for row in rows:
        kind = row["kind"]
        if footer:
            raise ValueError("records after capture footer")
        if kind == "clock":
            anchors.append(row)
            if len(anchors) > 64:
                raise ValueError("too many clock anchors")
        elif kind == "footer":
            footer = row
        elif kind == "activity_status":
            status[row["activity"]] = row["status"]
        elif kind in GPU | API:
            activity_count += 1
    clock_error = None
    try:
        clock = Clock(anchors)
    except ValueError as exc:
        clock = None
        clock_error = str(exc)
    loss = {key: footer.get(key) for key in LOSS}
    complete = bool(clock and footer.get("reason") in {"stop", "duration"} and
                    set(status) == GPU | API and all(code == 0 for code in status.values()) and
                    activity_count and activity_count == footer.get("activity_records") and
                    all(value == 0 for value in loss.values()))
    return header, clock, {
        "complete": complete, "clock_error": clock_error, "activity_status": status,
        "reason": footer.get("reason", "missing_footer"), "loss": loss,
        "raw_activity_count": activity_count, "clock_anchors": anchors,
        "utc_discontinuities": clock.utc_discontinuities if clock else None,
        "max_clock_bracket_ns": clock.bracket_ns if clock else None,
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
        elif kind == "send" and op in {"GEN", "BGEN"} and owner:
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


def normalized(path, pid):
    """Optional parent-produced sanitized records with explicit window membership."""
    for row in host_rows(path):
        if row.get("native_pid") != pid:
            raise ValueError("frame native PID differs from capture")
        kind, start = row["kind"], row["monotonic_ns"]
        end = row.get("end_monotonic_ns", start)
        if not isinstance(start, int) or not isinstance(end, int) or end < start:
            raise ValueError("invalid frame interval")
        name = opaque(row.get("name")) or kind
        if kind not in {"sse", "frame", "window", "counter"}:
            raise ValueError("unknown normalized host record kind")
        fields = {key: value for key in IDENTITY if (value := row.get(key)) is not None
                  and (type(value) is int or opaque(value))}
        if kind == "window":
            owners = row.get("request_ids", [])
            if (not fields.get("window_id") or start == end or len(owners) > 64 or
                    any(opaque(owner) is None for owner in owners) or "request_id" in fields):
                raise ValueError("invalid explicit window membership")
            fields["request_ids"] = list(dict.fromkeys(owners))
            for key in ("device", "context", "stream", "correlation"):
                if type(row.get(key)) is int and row[key] >= 0:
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
        for field, name in (("started", "client-send"), ("first_content", "first-content"),
                            ("last_content", "last-content"), ("ended", "sse-done")):
            if (stamp := number(row.get(field))) is not None:
                yield point(name, round(stamp * 1e9), owner, kind="sse")


def case_data(path):
    with path.open("rb") as stream:
        raw = stream.read((32 << 20) + 1)
    if len(raw) > 32 << 20:
        raise ValueError("case analysis exceeds bounds")
    row = json.loads(raw)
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


def host_data(args, native):
    directory = args.host_dir
    records = list(protocol(directory / "protocol-events.jsonl"))
    for row in host_rows(directory / "phase-events.jsonl"):
        if row.get("native_pid") not in (None, native["pid"]):
            raise ValueError("phase record belongs to a different native process")
        if phase := opaque(row.get("phase")):
            records.append(point(phase, row["monotonic_ns"], phase=phase, utc_ns=observed_utc(row.get("utc"))))
    if args.frames:
        records.extend(normalized(args.frames, native["pid"]))
    if args.sse:
        records.extend(sse(host_rows(args.sse)))
    for case in args.case:
        records.extend(case_data(case))
    return sorted(records, key=lambda row: row["start_mono_ns"])


def cuda_rows(path, clock, hosts):
    phases = [row for row in hosts if row.get("phase") and row["kind"] == "host"]
    keys = ("correlation", "device", "context", "stream")
    bindings = defaultdict(list)
    for row in hosts:
        if row["kind"] == "window" and all(key in row for key in keys) and row["correlation"]:
            bindings[tuple(row[key] for key in keys)].append(row)
    phase_stamps = [row["start_mono_ns"] for row in phases]
    for row in jsonl(path, 128 << 20, tolerate_tail=True):
        if row["kind"] not in GPU | API:
            continue
        start, end = row["start_ns"], row["end_ns"]
        if not start or end < start or end < clock.cupti[0] or start > clock.cupti[-1]:
            continue
        lo, hi = max(start, clock.cupti[0]), min(end, clock.cupti[-1])
        mono, end_mono = clock.monotonic(lo), clock.monotonic(hi)
        i = bisect_right(phase_stamps, mono) - 1
        # Graph node IDs are uint64. Keep their full precision in browser-based tools.
        if "graph_node_id" in row:
            row["graph_node_id"] = str(row["graph_node_id"]) if row["graph_node_id"] else None
        if row.get("graph_id") == 0:
            row["graph_id"] = None
        if i >= 0 and (i + 1 == len(phases) or end_mono <= phase_stamps[i + 1]):
            row["phase"] = phases[i]["phase"]
        matches = [window for window in bindings.get(tuple(row.get(key) for key in keys), ())
                   if window["start_mono_ns"] <= mono and end_mono <= window["end_mono_ns"]]
        if len(matches) == 1:
            row.update({key: matches[0][key] for key in (*IDENTITY, "request_ids") if key in matches[0]})
        yield row | {"start_mono_ns": mono, "end_mono_ns": end_mono,
                     "utc_ns": clock.wall(mono), "clipped_to_capture": lo != start or hi != end}


def resources(path, native, devices):
    gpu_fields = ("gpu_pct", "memory_activity_pct", "memory_used_bytes", "power_mw", "temp_c",
                  "sm_mhz", "mem_mhz", "clock_event_bits", "pcie_tx_kib_s", "pcie_rx_kib_s")
    for row in host_rows(path):
        stamp = row["monotonic_ns"]
        if row.get("native_pid") not in (None, native["pid"]):
            raise ValueError("sample belongs to a different native process")
        metrics = {}
        unavailable = {}
        proc = row.get("native", {})
        if proc:
            if (proc.get("pid"), proc.get("start_ticks")) != (native["pid"], native["start_ticks"]):
                raise ValueError("resource sample native identity changed")
            for key in ("rss_bytes", "sampled_busy_cores", "minor_faults", "major_faults", "thread_count"):
                if number(proc.get(key)) is not None:
                    metrics[f"native.{key}"] = proc[key]
        for section, keys in (("cpu_cgroup", ("usage_usec", "nr_throttled", "throttled_usec")),
                              ("memory_cgroup", ("memory.current", "memory.peak", "memory.swap.current"))):
            for key in keys:
                value = row.get(section, {}).get(key)
                if isinstance(value, str) and value.isdecimal():
                    value = int(value)
                if number(value) is not None:
                    metrics[f"cgroup.{key}"] = value
        for node, value in row.get("native_resident_numa_bytes", {}).items():
            if opaque(node) and number(value) is not None:
                metrics[f"numa.{node}.bytes"] = value
        for card in row.get("gpus", []):
            uuid = opaque(card.get("uuid"))
            if not uuid:
                continue
            label = f"gpu{devices.index(uuid)}" if uuid in devices else uuid
            for key, status in card.get("unavailable", {}).items():
                if opaque(key) and (opaque(status) or type(status) is int):
                    unavailable[f"{label}.{key}"] = status
            for key in gpu_fields:
                if number(card.get(key)) is not None:
                    metrics[f"{label}.{key}"] = card[key]
        yield point("resource sample", stamp, kind="resource", phase=opaque(row.get("phase")),
                    utc_ns=observed_utc(row.get("utc")), metrics=metrics, unavailable=unavailable)


CSV_FIELDS = ("kind", "name", "run", "arm", "native_pid", "start_mono_ns", "end_mono_ns", "utc_ns",
              *IDENTITY, "request_ids", "scope", "device", "context", "stream", "graph_id", "graph_node_id",
              "correlation", "runtime_correlation", "tid", "cbid", "result", "bytes",
              "copy_kind", "src_device", "dst_device", "src_context", "dst_context", *COUNTERS, "rounds")


class Export:
    def __init__(self, files, out, origin, context):
        self.jsonl = files.enter_context((out / "timeline.jsonl").open("x"))
        self.csv = csv.DictWriter(files.enter_context((out / "timeline.csv").open("x", newline="")),
                                  fieldnames=CSV_FIELDS, extrasaction="ignore")
        self.csv.writeheader()
        self.resource_csv = csv.writer(files.enter_context((out / "resources.csv").open("x", newline="")))
        self.resource_csv.writerow(("run", "arm", "native_pid", "monotonic_ns", "metric", "value"))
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
        self.csv.writerow(row | {"request_ids": ",".join(row.get("request_ids", []))})
        start, end, kind = row["start_mono_ns"], row["end_mono_ns"], row["kind"]
        event = {"cat": kind, "pid": 1, "ts": (start - self.origin) / 1000}
        if kind == "resource":
            for metric, val in row["metrics"].items():
                self.resource_csv.writerow((row["run"], row["arm"], row["native_pid"], start, metric, val))
                self.event(event | {"ph": "C", "name": metric, "tid": self.track("Resource samples"),
                                    "args": {"value": val}})
            return
        if kind in GPU:
            track = f"GPU {row['device']} / context {row['context']} / stream {row['stream']} / {kind}"
        elif kind in API:
            # Runtime calls may nest driver calls on the same OS thread.
            track = f"CPU {row['tid']} / {kind}"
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


def svg(path, title, subtitle, width, height, body):
    with path.open("x") as output:
        output.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                     f'viewBox="0 0 {width} {height}"><title>{escape(title)}</title>\n'
                     f'<rect width="100%" height="100%" fill="#101827"/>\n'
                     f'<g font-family="system-ui,sans-serif" fill="#e2e8f0">'
                     f'<text x="20" y="29" font-size="20">{escape(title)}</text>'
                     f'<text x="20" y="52" font-size="12" fill="#aab8cb">{escape(subtitle)}</text>\n')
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

    def write(self, path, complete):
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
        if not complete:
            note = "Partial capture. " + note
        svg(path, "CUDA activity by device", note, 1150, 114 + len(self.lines) * 22, body)


def waterfall(path, records):
    requests = defaultdict(list)
    for row in records:
        if row.get("request_id"):
            requests[row["request_id"]].append(row)
    if not requests:
        svg(path, "Request waterfall", "Request timing is unavailable.", 1150, 75, [])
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
        1150, 91 + len(requests) * 28, body)


def pressure(path, samples):
    # Bucket at most one series per measured metric, breaking at unavailable samples.
    names = sorted({name for row in samples for name in row["metrics"]})
    body = []
    start = min((row["start_mono_ns"] for row in samples), default=0)
    span = max((row["start_mono_ns"] for row in samples), default=0) - start or 1
    for i, name in enumerate(names):
        y = 77 + 29 * i
        values = [row["metrics"].get(name) for row in samples]
        scale = max(max(values_j for values_j in values if values_j is not None), 1)
        body.append(f'<text x="20" y="{y + 12}" font-size="11">{escape(name)}</text>\n')
        body.append(f'<text x="350" y="{y + 12}" font-size="11">max {scale:.4g}</text>\n')
        commands = []
        drawing = False
        for row, value in zip(samples, values):
            if value is None:
                drawing = False
                continue
            x = 450 + 670 * (row["start_mono_ns"] - start) / span
            at = y + 18 - 18 * value / scale
            commands.append(f'{"L" if drawing else "M"}{x:.1f},{at:.1f}')
            body.append(f'<circle cx="{x:.1f}" cy="{at:.1f}" r="1.7" fill="#54c7d4">'
                        f'<title>{value:.6g}</title></circle>\n')
            drawing = True
        body.append(f'<path d="{" ".join(commands)}" fill="none" stroke="#54c7d4"/>\n')
    note = f"{len(samples)} observer samples over {span / 1e9:.3f} s. Rows use independent scales."
    if not names:
        note = "Resource samples are unavailable."
    svg(path, "Resource pressure", note, 1150, 85 + 29 * len(names), body)


def counter_chart(path, records):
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
    svg(path, "Admission and speculation", note, 1150, 106 + 24 * len(values) + 19 * min(150, len(metrics)), body)


def report(args):
    native = json.loads((args.host_dir / "native-start.json").read_text())
    pid, start_ticks = native["pid"], native["start_ticks"]
    if type(pid) is not int or pid <= 0 or type(start_ticks) is not int or start_ticks <= 0:
        raise ValueError("invalid native process identity")
    header, clock, health = scan_capture(args.capture, pid, start_ticks, args.source)
    hosts = host_data(args, native)
    samples = list(resources(args.host_dir / "samples.jsonl", native, args.device_uuid))
    args.out.mkdir()
    origin = min([row["start_mono_ns"] for row in hosts + samples] + (clock.mono[:1] if clock else [0]))
    context = {"run": args.run, "arm": args.arm, "native_pid": pid}
    counts, durations, gpu_graph = Counter(), Counter(), Counter()
    swimlane = Swimlane(clock.mono[0], clock.mono[-1], len(args.device_uuid) or 6) if clock else None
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
            for row in cuda_rows(args.capture, clock, hosts):
                counts[row["kind"]] += 1
                durations[row["kind"]] += row["end_mono_ns"] - row["start_mono_ns"]
                if row["kind"] in GPU:
                    graph = "graph_observed" if row.get("graph_node_id") or row.get("graph_id") else "graph_unavailable"
                    gpu_graph[f"gpu{row['device']}.{row['kind']}.{graph}"] += 1
                swimlane.add(row)
                output.add(row)
        output.close()
    healthy_activity = counts["kernel"] > 0 and counts["runtime"] + counts["driver"] > 0
    health["complete"] = health["complete"] and healthy_activity
    health["kernel_and_host_api_observed"] = healthy_activity
    waterfall(args.out / "waterfall.svg", hosts)
    pressure(args.out / "pressure.svg", samples)
    counter_chart(args.out / "counters.svg", hosts)
    if swimlane:
        swimlane.write(args.out / "gpu.svg", health["complete"])
    else:
        svg(args.out / "gpu.svg", "CUDA activity by device", "CUDA clock correlation unavailable.", 1150, 75, [])
    with (args.out / "summary.json").open("x") as file:
        json.dump(context | health | {"capture_header": header, "native_start_ticks": start_ticks,
                  "activity_counts": counts, "activity_duration_sum_ns": durations,
                  "graph_activity_counts": gpu_graph, "device_uuids_in_cuda_order": args.device_uuid,
                  "expert_cpu_job_timing": None, "performance_eligible": False},
                  file, indent=2, allow_nan=False)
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
    args = cli.parse_args()
    if not all([args.run, args.arm, args.source, *args.device_uuid]) or len(set(args.device_uuid)) != len(args.device_uuid):
        cli.error("expected opaque run/arm/source IDs and unique device UUIDs")
    return report(args)


if __name__ == "__main__":
    raise SystemExit(main())
