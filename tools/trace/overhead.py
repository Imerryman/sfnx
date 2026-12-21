#!/usr/bin/env python3
"""Measure diagnostic profiler overhead from a matched, completed off/on pair."""

import argparse
import json
from pathlib import Path
import re
from statistics import mean

from correlate import svg


DIGEST = re.compile(r"[a-f0-9]{64}\Z")
MATCH = ("workload_sha256", "native_sha256", "layout_sha256", "image_sha256")
LANE_MATCH = ("output_sha256", "completion_tokens", "accepted", "offered")
TIMES = ("started_ns", "first_content_ns", "last_content_ns", "ended_ns")


def digest(value):
    return isinstance(value, str) and DIGEST.fullmatch(value)


def load(path):
    with path.open("rb") as stream:
        raw = stream.read((1 << 20) + 1)
    if len(raw) > 1 << 20:
        raise ValueError("overhead receipt too large")
    return json.loads(raw)


def measurements(lane):
    stamps = [lane[key] for key in TIMES]
    if any(type(stamp) is not int or stamp <= 0 for stamp in stamps) or sorted(stamps) != stamps:
        raise ValueError("invalid client clock ordering")
    tokens = lane["completion_tokens"]
    if type(tokens) is not int or tokens < 2 or stamps[2] == stamps[1]:
        raise ValueError("streamed decode rate requires at least two tokens and distinct content timestamps")
    return {"wall_ms": (stamps[3] - stamps[0]) / 1e6, "ttft_ms": (stamps[1] - stamps[0]) / 1e6,
            "streamed_tps": (tokens - 1) * 1e9 / (stamps[2] - stamps[1])}


def compare(off, on, health):
    if (off.get("collector"), on.get("collector")) != ("off", "cupti_node"):
        raise ValueError("expected an uninstrumented control and a node-activity capture")
    for key in MATCH:
        if not digest(off.get(key)) or off[key] != on.get(key):
            raise ValueError(f"unmatched {key}")
    if (on.get("native_pid"), on.get("native_start_ticks")) != (health["native_pid"], health["native_start_ticks"]):
        raise ValueError("trace receipt belongs to a different process")
    a, b = off["lanes"], on["lanes"]
    if len(a) != len(b) or not 1 <= len(a) <= 64:
        raise ValueError("unmatched lane count")
    for arm, lanes in ((off, a), (on, b)):
        if (arm.get("native_drain_complete") is not True or type(arm.get("native_drained_ns")) is not int or
                arm["native_drained_ns"] < max(lane["ended_ns"] for lane in lanes)):
            raise ValueError("missing completed native drain after the measured client window")
    anchors = health["clock_anchors"]
    interval = health.get("captured_interval_mono_ns")
    captured = bool(health["complete"] and interval and len(anchors) >= 2 and
                    min(lane["started_ns"] for lane in b) >= max(anchors[0]["mono_after_ns"], interval[0]) and
                    on["native_drained_ns"] <= min(anchors[-1]["mono_before_ns"], interval[1]))
    lanes = []
    for index, (x, y) in enumerate(zip(a, b)):
        if not digest(x.get("output_sha256")) or any(x.get(key) != y.get(key) for key in LANE_MATCH):
            raise ValueError(f"outputs or counters differ on paired lane {index}")
        if not all(type(x.get(key)) is int for key in ("accepted", "offered")) or not 0 <= x["accepted"] <= x["offered"]:
            raise ValueError(f"missing or invalid native draft counters on lane {index}")
        first, second = measurements(x), measurements(y)
        lanes.append({"lane": index, "off": first, "on": second,
                      "on_minus_off": {key: second[key] - first[key] for key in first}})

    def common_span_tps(rows):
        span = max(lane["last_content_ns"] for lane in rows) - min(lane["first_content_ns"] for lane in rows)
        return sum(lane["completion_tokens"] - 1 for lane in rows) * 1e9 / span

    off_tps = mean(row["off"]["streamed_tps"] for row in lanes)
    on_tps = mean(row["on"]["streamed_tps"] for row in lanes)
    return {"lanes": lanes, "off_mean_streamed_tps": off_tps, "on_mean_streamed_tps": on_tps,
            "relative_rate_change_pct": 100 * (on_tps / off_tps - 1),
            "off_common_span_tps": common_span_tps(a), "on_common_span_tps": common_span_tps(b),
            "profile_complete_for_request": captured, "performance_eligible": False}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("off", "on", "trace-summary", "out"):
        cli.add_argument("--" + key, required=True, type=Path)
    args = cli.parse_args()
    result = compare(load(args.off), load(args.on), load(args.trace_summary))
    args.out.mkdir()
    with (args.out / "overhead.json").open("x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    maximum = max(row[arm]["streamed_tps"] for row in result["lanes"] for arm in ("off", "on"))
    body = []
    for row in result["lanes"]:
        for i, (arm, color) in enumerate((("off", "#54c7d4"), ("on", "#f5ba67"))):
            y = 75 + 48 * row["lane"] + 20 * i
            rate = row[arm]["streamed_tps"]
            body.append(f'<text x="20" y="{y + 12}" font-size="12">Lane {row["lane"]} · {arm}</text>'
                        f'<rect x="175" y="{y}" width="{740 * rate / maximum:.1f}" height="15" fill="{color}"/>'
                        f'<text x="940" y="{y + 12}" font-size="12">{rate:.3f} tok/s</text>\n')
    note = "Matched diagnostic pair. See overhead.json for TTFT, wall and common-span rates."
    if not result["profile_complete_for_request"]:
        note = "The trace did not cover the full matched request with loss-free activity."
    svg(args.out / "overhead.svg", "CUDA profiler overhead", note, 1150, 86 + 48 * len(result["lanes"]), body)
    return 0 if result["profile_complete_for_request"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
