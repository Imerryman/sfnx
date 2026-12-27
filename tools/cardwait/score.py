#!/usr/bin/env python3
"""sfnx card-wait scorecard and simulator: offline parsers for the engine busy log,
batch-trace lines, slot admission/done lines, /metrics request history, and CUPTI
trace CSVs.

    score.py busy LOG [LOG ...]
    score.py lines LOG [LOG ...]
    score.py slots LOG [LOG ...]
    score.py requests METRICS.json
    score.py trace TRACE.csv [--start S] [--end S]
    score.py all RUN_DIR [--out OUT_DIR]
    score.py compare A.json B.json [--labels LABEL_A LABEL_B]

Stdlib only.  See README.md for metric definitions and source citations.
"""

import argparse
import csv
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


# ---------------------------------------------------------------------------
# shared helpers


def percentile(values, q):
    """Nearest-rank percentile matching the recon's numbers:
    sorted[min(n-1, floor(q*n))].  q=0.5, n=244 -> sorted[122]."""
    if not values:
        return None
    a = sorted(values)
    return a[min(len(a) - 1, int(q * len(a)))]


def summarize(values):
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {
            "n": 0,
            "mean": None,
            "p50": None,
            "p90": None,
            "p99": None,
            "max": None,
        }
    return {
        "n": len(vals),
        "mean": sum(vals) / len(vals),
        "p50": percentile(vals, 0.5),
        "p90": percentile(vals, 0.9),
        "p99": percentile(vals, 0.99),
        "max": max(vals),
    }


def fmt_num(v, places=3):
    if v is None:
        return "n/a"
    if isinstance(v, int):
        return str(v)
    if not math.isfinite(v):
        return str(v)
    s = f"{v:.{places}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s if s not in ("-0", "") else "0"


def fmt_pct(v, places=1):
    if v is None:
        return "n/a"
    return f"{v:.{places}f}%"


def open_text(path):
    return open(path, "r", errors="replace")


def parse_metric_list_arg(s):
    """'0,1,2,3' or '0-3' -> list[int]."""
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


# ---------------------------------------------------------------------------
# busy log

BUSY_RE = re.compile(
    r"^sfnx busy (?P<from>[0-9.]+) to (?P<to>[0-9.]+) s: "
    r"stage 0 compute (?P<s0_compute>[0-9.\-]+)% wait-cpu (?P<s0_wait_cpu>[0-9.\-]+)% "
    r"draft (?P<s0_draft>[0-9.\-]+)% wait-other-stage (?P<s0_wait_other>[0-9.\-]+)% "
    r"idle (?P<s0_idle>[0-9.\-]+)%; "
    r"stage 1 compute (?P<s1_compute>[0-9.\-]+)% wait-cpu (?P<s1_wait_cpu>[0-9.\-]+)% "
    r"draft (?P<s1_draft>[0-9.\-]+)% wait-other-stage (?P<s1_wait_other>[0-9.\-]+)% "
    r"idle (?P<s1_idle>[0-9.\-]+)%; "
    r"cpu pool busy (?P<pool_busy>[0-9.\-]+)% of (?P<pool_ms>[0-9.\-]+) ms; "
    r"windows (?P<windows>\d+), a pass (?P<pass0>[0-9.]+) and (?P<pass1>[0-9.]+) ms; "
    r"(?P<drains>-?\d+) drains"
)
BANNER_RE = re.compile(
    r"^\[sfnx\] (?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) engine started: (?P<cmd>.*)$"
)
SHARE_KEYS = ("compute", "wait_cpu", "draft", "wait_other", "idle")
BUCKETS = (
    ("<1", None, 1.0),
    ("1-2", 1.0, 2.0),
    ("2-4", 2.0, 4.0),
    ("4-8", 4.0, 8.0),
    ("8-16", 8.0, 16.0),
    (">=16", 16.0, None),
)


def parse_busy_records(paths, min_interval=1.0):
    """Return (sessions, warnings).  sessions: list of dicts with label/banner/file
    and parsed records (kept intervals only) plus skipped_short count."""
    sessions = []
    warnings = []
    multi = len(paths) > 1

    for path in paths:
        current = None
        with open_text(path) as f:
            for lineno, raw in enumerate(f, 1):
                line = raw.rstrip("\n")
                bm = BANNER_RE.match(line)
                if bm:
                    label = bm.group("ts")
                    if multi:
                        label = f"{os.path.basename(path)}:{label}"
                    current = {
                        "label": label,
                        "banner": line,
                        "ts": bm.group("ts"),
                        "cmd": bm.group("cmd"),
                        "file": str(path),
                        "records": [],
                        "skipped_short": 0,
                    }
                    sessions.append(current)
                    continue
                if not line.startswith("sfnx busy "):
                    continue
                m = BUSY_RE.match(line)
                if not m:
                    warnings.append(
                        f"{path}:{lineno}: unparsed busy line: {line[:160]}"
                    )
                    continue
                if current is None:
                    label = "(before banner)"
                    if multi:
                        label = f"{os.path.basename(path)}:{label}"
                    current = {
                        "label": label,
                        "banner": "",
                        "ts": "",
                        "cmd": "",
                        "file": str(path),
                        "records": [],
                        "skipped_short": 0,
                    }
                    sessions.append(current)
                t_from = float(m.group("from"))
                t_to = float(m.group("to"))
                dur = t_to - t_from
                if dur < min_interval:
                    current["skipped_short"] += 1
                    continue
                rec = {
                    "from": t_from,
                    "to": t_to,
                    "duration_s": dur,
                    "s0_compute": float(m.group("s0_compute")),
                    "s0_wait_cpu": float(m.group("s0_wait_cpu")),
                    "s0_draft": float(m.group("s0_draft")),
                    "s0_wait_other": float(m.group("s0_wait_other")),
                    "s0_idle": float(m.group("s0_idle")),
                    "s1_compute": float(m.group("s1_compute")),
                    "s1_wait_cpu": float(m.group("s1_wait_cpu")),
                    "s1_draft": float(m.group("s1_draft")),
                    "s1_wait_other": float(m.group("s1_wait_other")),
                    "s1_idle": float(m.group("s1_idle")),
                    "pool_busy": float(m.group("pool_busy")),
                    "pool_ms": float(m.group("pool_ms")),
                    "windows": int(m.group("windows")),
                    "pass0": float(m.group("pass0")),
                    "pass1": float(m.group("pass1")),
                    "drains": int(m.group("drains")),
                }
                current["records"].append(rec)
    return sessions, warnings


def _bucket_key(wps):
    for name, lo, hi in BUCKETS:
        if lo is None and wps < hi:
            return name
        if hi is None and wps >= lo:
            return name
        if lo is not None and hi is not None and lo <= wps < hi:
            return name
    return BUCKETS[-1][0]


def busy_stats(records):
    n = len(records)
    total_dur = sum(r["duration_s"] for r in records)
    if n == 0 or total_dur <= 0:
        empty_stage = {
            "shares_time_weighted_pct": {k: None for k in SHARE_KEYS},
            "per_line_pct": {k: summarize([]) for k in SHARE_KEYS},
            "wait_other_abs_s": summarize([]),
            "pass_ms": {"mean_window_weighted": None, "per_line": summarize([])},
        }
        return {
            "n_lines": 0,
            "covered_s": 0.0,
            "covered_h": 0.0,
            "stage0": {
                k: (dict(v) if isinstance(v, dict) else v)
                for k, v in empty_stage.items()
            },
            "stage1": {
                k: (dict(v) if isinstance(v, dict) else v)
                for k, v in empty_stage.items()
            },
            "pool_busy_pct_time_weighted": None,
            "pool_busy_pct_per_line": summarize([]),
            "windows": {"count": 0, "per_s": None, "per_line_per_s": summarize([])},
            "drains": {"total": 0, "per_line": summarize([])},
            "load_buckets": {
                name: {
                    "n_lines": 0,
                    "covered_s": 0.0,
                    "covered_pct": 0.0,
                    "windows": 0,
                    "windows_per_s": None,
                    "stage0_shares_pct": {k: None for k in SHARE_KEYS},
                    "stage1_shares_pct": {k: None for k in SHARE_KEYS},
                    "pool_busy_pct": None,
                }
                for name, _, _ in BUCKETS
            },
        }

    def stage_stats(s):
        prefix = f"s{s}_"
        out = {
            "shares_time_weighted_pct": {},
            "per_line_pct": {},
            "wait_other_abs_s": summarize(
                [r[prefix + "wait_other"] / 100.0 * r["duration_s"] for r in records]
            ),
            "pass_ms": {
                "mean_window_weighted": None,
                "per_line": summarize([r[f"pass{s}"] for r in records]),
            },
        }
        for k in SHARE_KEYS:
            vals = [r[prefix + k] for r in records]
            out["shares_time_weighted_pct"][k] = (
                sum(v * r["duration_s"] for v, r in zip(vals, records)) / total_dur
            )
            out["per_line_pct"][k] = summarize(vals)
        win_sum = sum(r["windows"] for r in records)
        if win_sum:
            out["pass_ms"]["mean_window_weighted"] = (
                sum(r[f"pass{s}"] * r["windows"] for r in records) / win_sum
            )
        else:
            out["pass_ms"]["mean_window_weighted"] = None
        return out

    total_windows = sum(r["windows"] for r in records)
    result = {
        "n_lines": n,
        "covered_s": total_dur,
        "covered_h": total_dur / 3600.0,
        "stage0": stage_stats(0),
        "stage1": stage_stats(1),
        "pool_busy_pct_time_weighted": sum(
            r["pool_busy"] * r["duration_s"] for r in records
        )
        / total_dur,
        "pool_busy_pct_per_line": summarize([r["pool_busy"] for r in records]),
        "windows": {
            "count": total_windows,
            "per_s": total_windows / total_dur,
            "per_line_per_s": summarize(
                [r["windows"] / r["duration_s"] for r in records]
            ),
        },
        "drains": {
            "total": sum(r["drains"] for r in records),
            "per_line": summarize([r["drains"] for r in records]),
        },
        "load_buckets": {},
    }

    by_bucket = defaultdict(list)
    for r in records:
        by_bucket[_bucket_key(r["windows"] / r["duration_s"])].append(r)
    for name, _, _ in BUCKETS:
        rs = by_bucket.get(name, [])
        dur = sum(r["duration_s"] for r in rs)
        wins = sum(r["windows"] for r in rs)
        entry = {
            "n_lines": len(rs),
            "covered_s": dur,
            "covered_pct": 100.0 * dur / total_dur,
            "windows": wins,
            "windows_per_s": (wins / dur) if dur > 0 else None,
            "stage0_shares_pct": {},
            "stage1_shares_pct": {},
            "pool_busy_pct": (sum(r["pool_busy"] * r["duration_s"] for r in rs) / dur)
            if dur > 0
            else None,
        }
        for s in (0, 1):
            skey = f"stage{s}_shares_pct"
            for k in SHARE_KEYS:
                entry[skey][k] = (
                    sum(r[f"s{s}_{k}"] * r["duration_s"] for r in rs) / dur
                    if dur > 0
                    else None
                )
        result["load_buckets"][name] = entry
    return result


def busy_analysis(paths, min_interval=1.0):
    sessions, warnings = parse_busy_records(paths, min_interval=min_interval)
    all_records = [r for sess in sessions for r in sess["records"]]
    out = {"files": [str(p) for p in paths], "sessions": [], "warnings": warnings}
    for sess in sessions:
        st = busy_stats(sess["records"])
        st.update(
            {
                "label": sess["label"],
                "banner": sess["banner"],
                "ts": sess["ts"],
                "cmd": sess["cmd"],
                "file": sess["file"],
                "skipped_short": sess["skipped_short"],
            }
        )
        out["sessions"].append(st)
    total = busy_stats(all_records)
    total["n_sessions"] = len(sessions)
    total["skipped_short"] = sum(s["skipped_short"] for s in sessions)
    out["total"] = total
    return out


def _busy_stage_lines(stage, label):
    tw = stage["shares_time_weighted_pct"]
    lines = [
        f"  {label} time-weighted: compute {fmt_pct(tw['compute'])} wait-cpu {fmt_pct(tw['wait_cpu'])} "
        f"draft {fmt_pct(tw['draft'])} wait-other-stage {fmt_pct(tw['wait_other'])} idle {fmt_pct(tw['idle'])}",
        f"  {label} per-line p50/p90/p99/max:",
    ]
    for k in SHARE_KEYS:
        s = stage["per_line_pct"][k]
        lines.append(
            f"    {k:<10} {fmt_num(s['p50'], 1)} / {fmt_num(s['p90'], 1)} / "
            f"{fmt_num(s['p99'], 1)} / {fmt_num(s['max'], 1)} %"
        )
    wo = stage["wait_other_abs_s"]
    lines.append(
        f"  {label} wait-other absolute per interval (s): p50 {fmt_num(wo['p50'])} "
        f"p90 {fmt_num(wo['p90'])} p99 {fmt_num(wo['p99'])} max {fmt_num(wo['max'])} "
        f"mean {fmt_num(wo['mean'])}"
    )
    pm = stage["pass_ms"]
    pl = pm["per_line"]
    lines.append(
        f"  {label} pass ms: window-weighted mean {fmt_num(pm['mean_window_weighted'], 2)}; "
        f"per-line p50/p90/p99/max {fmt_num(pl['p50'], 2)} / {fmt_num(pl['p90'], 2)} / "
        f"{fmt_num(pl['p99'], 2)} / {fmt_num(pl['max'], 2)}"
    )
    return lines


def busy_human(result):
    out = []
    out.append(f"Files: {', '.join(result['files'])}")
    out.append(f"Sessions: {len(result['sessions'])}")
    if result["warnings"]:
        out.append(f"Warnings: {len(result['warnings'])}")
        for w in result["warnings"][:10]:
            out.append(f"  ! {w}")
    for sess in result["sessions"]:
        out.append("")
        out.append(
            f"Session {sess['label']} ({sess['file']}): n={sess['n_lines']} "
            f"covered={fmt_num(sess['covered_s'], 1)} s ({fmt_num(sess['covered_h'], 2)} h), "
            f"skipped<min={sess['skipped_short']}"
        )
        out.extend(_busy_stage_lines(sess["stage0"], "s0"))
        out.extend(_busy_stage_lines(sess["stage1"], "s1"))
        out.append(
            f"  pool busy: time-weighted {fmt_pct(sess['pool_busy_pct_time_weighted'])}; "
            f"per-line p50/p90/p99/max {fmt_num(sess['pool_busy_pct_per_line']['p50'], 1)} / "
            f"{fmt_num(sess['pool_busy_pct_per_line']['p90'], 1)} / "
            f"{fmt_num(sess['pool_busy_pct_per_line']['p99'], 1)} / "
            f"{fmt_num(sess['pool_busy_pct_per_line']['max'], 1)} %"
        )
        out.append(
            f"  windows: {sess['windows']['count']} ({fmt_num(sess['windows']['per_s'], 2)}/s); "
            f"drains: {sess['drains']['total']}"
        )
        out.extend(_busy_bucket_lines(sess["load_buckets"]))

    total = result["total"]
    out.append("")
    out.append(
        f"TOTAL: n={total['n_lines']} covered={fmt_num(total['covered_s'], 1)} s "
        f"({fmt_num(total['covered_h'], 2)} h), skipped<min={total['skipped_short']}"
    )
    out.extend(_busy_stage_lines(total["stage0"], "s0"))
    out.extend(_busy_stage_lines(total["stage1"], "s1"))
    out.append(
        f"  pool busy: time-weighted {fmt_pct(total['pool_busy_pct_time_weighted'])}; "
        f"per-line p50/p90/p99/max {fmt_num(total['pool_busy_pct_per_line']['p50'], 1)} / "
        f"{fmt_num(total['pool_busy_pct_per_line']['p90'], 1)} / "
        f"{fmt_num(total['pool_busy_pct_per_line']['p99'], 1)} / "
        f"{fmt_num(total['pool_busy_pct_per_line']['max'], 1)} %"
    )
    out.append(
        f"  windows: {total['windows']['count']} ({fmt_num(total['windows']['per_s'], 2)}/s); "
        f"drains: {total['drains']['total']}"
    )
    out.extend(_busy_bucket_lines(total["load_buckets"]))
    return "\n".join(out)


def _busy_bucket_lines(buckets):
    lines = [
        "  load buckets by windows/s:",
        "    bucket   lines   covered_s  cover%   wins    wins/s  "
        "s0 compute/wait-cpu/draft/wait-other/idle   "
        "s1 compute/wait-cpu/draft/wait-other/idle",
    ]
    for name, _, _ in BUCKETS:
        b = buckets.get(name)
        if not b:
            continue
        s0 = b["stage0_shares_pct"]
        s1 = b["stage1_shares_pct"]
        lines.append(
            f"    {name:<6} {b['n_lines']:5d} {fmt_num(b['covered_s'], 1):>10} "
            f"{fmt_num(b['covered_pct'], 1):>6}% {b['windows']:7d} {fmt_num(b['windows_per_s'], 2):>7}  "
            f"{fmt_num(s0['compute'], 0)}/{fmt_num(s0['wait_cpu'], 0)}/{fmt_num(s0['draft'], 0)}/"
            f"{fmt_num(s0['wait_other'], 0)}/{fmt_num(s0['idle'], 0)}   "
            f"{fmt_num(s1['compute'], 0)}/{fmt_num(s1['wait_cpu'], 0)}/{fmt_num(s1['draft'], 0)}/"
            f"{fmt_num(s1['wait_other'], 0)}/{fmt_num(s1['idle'], 0)}"
        )
    return lines


# ---------------------------------------------------------------------------
# sfnx line: (FNX_BATCH_TRACE=1)

LINE_RE = re.compile(
    r"^sfnx line: (?P<t>[0-9.]+) s: a window (?P<after>[0-9.\-]+) ms after the last "
    r"\(waited (?P<waited>[0-9.\-]+), let in (?P<let_in>[0-9.\-]+), "
    r"booked (?P<booked>[0-9.\-]+)\), its own time (?P<own_ms>[0-9.\-]+) ms"
    r"(?P<held>, the reads held back)?; (?P<on_way>\d+) on their way"
)


def lines_analysis(paths):
    rows = []
    warnings = []
    for path in paths:
        with open_text(path) as f:
            for lineno, raw in enumerate(f, 1):
                line = raw.rstrip("\n")
                if not line.startswith("sfnx line:"):
                    continue
                m = LINE_RE.match(line)
                if not m:
                    warnings.append(f"{path}:{lineno}: unparsed line: {line[:160]}")
                    continue
                rows.append(
                    {
                        "t": float(m.group("t")),
                        "after_ms": float(m.group("after")),
                        "waited_ms": float(m.group("waited")),
                        "let_in_ms": float(m.group("let_in")),
                        "booked_ms": float(m.group("booked")),
                        "own_ms": float(m.group("own_ms")),
                        "held": bool(m.group("held")),
                        "on_way": int(m.group("on_way")),
                    }
                )
    result = {
        "files": [str(p) for p in paths],
        "n": len(rows),
        "held_back_count": sum(1 for r in rows if r["held"]),
        "after_ms": summarize([r["after_ms"] for r in rows]),
        "waited_ms": summarize([r["waited_ms"] for r in rows]),
        "let_in_ms": summarize([r["let_in_ms"] for r in rows]),
        "booked_ms": summarize([r["booked_ms"] for r in rows]),
        "own_ms": summarize([r["own_ms"] for r in rows]),
        "warnings": warnings,
    }
    return result


def lines_human(r):
    out = [
        f"Files: {', '.join(r['files'])}",
        f"Windows: {r['n']} (held back: {r['held_back_count']})",
        "metric       n      mean      p50       p90       p99       max",
    ]
    for name in ("waited_ms", "let_in_ms", "booked_ms", "own_ms", "after_ms"):
        s = r[name]
        out.append(
            f"{name:<12} {s['n']:4d} {fmt_num(s['mean'], 2):>9} {fmt_num(s['p50'], 2):>9} "
            f"{fmt_num(s['p90'], 2):>9} {fmt_num(s['p99'], 2):>9} {fmt_num(s['max'], 2):>9}"
        )
    if r["warnings"]:
        out.append(f"Warnings: {len(r['warnings'])}")
        for w in r["warnings"][:10]:
            out.append(f"  ! {w}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# slot admitted / done lines

ADMITTED_RE = re.compile(
    r"^sfnx: slot (?P<slot>\d+)(?: \(lane (?P<lane>\d+)\))? admitted: "
    r"prompt (?P<prompt>\d+) = (?P<reused>\d+) reused \+ (?P<read_tok>\d+) read in "
    r"(?P<read_ms>[0-9.]+) ms; (?P<decoding>\d+) slots decoding"
)
DONE_RE = re.compile(
    r"^sfnx: slot (?P<slot>\d+):? done: (?P<tokens>\d+) tokens in (?P<ms>[0-9.]+) ms "
    r"\((?P<finish>[A-Za-z_]+)\), (?P<decoding>\d+) slots decoding"
    r"(?:, drafts (?P<drafts_acc>\d+) of (?P<drafts_off>\d+))?; "
    r"graph captures so far (?P<solo>\d+) solo, (?P<batched>\d+) batched, "
    r"(?P<draft>\d+) draft, (?P<cap_ms>[0-9.]+) ms"
)


def slots_analysis(paths):
    admitted = []
    done = []
    warnings = []
    for path in paths:
        with open_text(path) as f:
            for lineno, raw in enumerate(f, 1):
                line = raw.rstrip("\n")
                if line.startswith("sfnx: slot "):
                    if " admitted:" in line:
                        m = ADMITTED_RE.match(line)
                        if not m:
                            warnings.append(
                                f"{path}:{lineno}: unparsed admitted: {line[:160]}"
                            )
                            continue
                        admitted.append(
                            {
                                "slot": int(m.group("slot")),
                                "lane": int(m.group("lane"))
                                if m.group("lane") is not None
                                else None,
                                "prompt_tokens": int(m.group("prompt")),
                                "reused": int(m.group("reused")),
                                "read_tok": int(m.group("read_tok")),
                                "read_ms": float(m.group("read_ms")),
                                "decoding": int(m.group("decoding")),
                            }
                        )
                    elif " done:" in line:
                        m = DONE_RE.match(line)
                        if not m:
                            warnings.append(
                                f"{path}:{lineno}: unparsed done: {line[:160]}"
                            )
                            continue
                        done.append(
                            {
                                "slot": int(m.group("slot")),
                                "tokens": int(m.group("tokens")),
                                "ms": float(m.group("ms")),
                                "finish": m.group("finish"),
                                "decoding": int(m.group("decoding")),
                                "drafts_acc": int(m.group("drafts_acc"))
                                if m.group("drafts_acc") is not None
                                else None,
                                "drafts_off": int(m.group("drafts_off"))
                                if m.group("drafts_off") is not None
                                else None,
                                "solo": int(m.group("solo")),
                                "batched": int(m.group("batched")),
                                "draft": int(m.group("draft")),
                                "cap_ms": float(m.group("cap_ms")),
                            }
                        )

    def cap(key):
        vals = [r[key] for r in done]
        if not vals:
            return {"last": None, "max": None}
        return {"last": vals[-1], "max": max(vals)}

    result = {
        "files": [str(p) for p in paths],
        "admitted": {
            "n": len(admitted),
            "prompt_tokens": summarize([r["prompt_tokens"] for r in admitted]),
            "reused": summarize([r["reused"] for r in admitted]),
            "read_tok": summarize([r["read_tok"] for r in admitted]),
            "read_ms": summarize([r["read_ms"] for r in admitted]),
            "decoding_slots": summarize([r["decoding"] for r in admitted]),
        },
        "done": {
            "n": len(done),
            "finish_reasons": dict(Counter(r["finish"] for r in done)),
            "tokens": summarize([r["tokens"] for r in done]),
            "ms": summarize([r["ms"] for r in done]),
            "ms_per_token": summarize(
                [r["ms"] / r["tokens"] for r in done if r["tokens"] > 0]
            ),
            "drafts_accepted": summarize(
                [r["drafts_acc"] for r in done if r["drafts_acc"] is not None]
            ),
            "drafts_offered": summarize(
                [r["drafts_off"] for r in done if r["drafts_off"] is not None]
            ),
            "graph_captures": {
                "solo": cap("solo"),
                "batched": cap("batched"),
                "draft": cap("draft"),
                "ms": cap("cap_ms"),
            },
        },
        "warnings": warnings,
    }
    return result


def slots_human(r):
    a, d = r["admitted"], r["done"]
    out = [
        f"Files: {', '.join(r['files'])}",
        f"Admitted: {a['n']}",
        "metric            n      mean      p50       p90       p99       max",
    ]
    for name in ("prompt_tokens", "reused", "read_tok", "read_ms", "decoding_slots"):
        s = a[name]
        out.append(
            f"admit.{name:<13} {s['n']:4d} {fmt_num(s['mean'], 2):>9} {fmt_num(s['p50'], 2):>9} "
            f"{fmt_num(s['p90'], 2):>9} {fmt_num(s['p99'], 2):>9} {fmt_num(s['max'], 2):>9}"
        )
    out.append(f"Done: {d['n']} finish reasons: {d['finish_reasons']}")
    for name in ("tokens", "ms", "ms_per_token"):
        s = d[name]
        out.append(
            f"done.{name:<14} {s['n']:4d} {fmt_num(s['mean'], 2):>9} {fmt_num(s['p50'], 2):>9} "
            f"{fmt_num(s['p90'], 2):>9} {fmt_num(s['p99'], 2):>9} {fmt_num(s['max'], 2):>9}"
        )
    gc = d["graph_captures"]
    out.append(
        "graph captures (last / max): "
        + ", ".join(
            f"{k} {gc[k]['last']}/{gc[k]['max']}"
            for k in ("solo", "batched", "draft", "ms")
        )
    )
    if r["warnings"]:
        out.append(f"Warnings: {len(r['warnings'])}")
        for w in r["warnings"][:10]:
            out.append(f"  ! {w}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# /metrics?requests=all JSON

REQUEST_METRICS = (
    ("duration_s", "duration_s"),
    ("first_engine_token_s", "first_engine_token_s"),
    ("prompt_ms", "prompt_ms"),
    ("decode_ms", "decode_ms"),
    ("admission_wait_s", "admission wait"),
    ("prompt_tokens", "prompt_tokens"),
    ("reused", "reused"),
    ("new_tokens", "new tokens"),
    ("output_tokens", "output_tokens"),
    ("decode_tok_s", "decode_tok_s"),
)


def requests_analysis(path):
    with open(path, "r", errors="replace") as f:
        data = json.load(f)
    if isinstance(data, dict):
        rows = data.get("requests")
    else:
        rows = data
    if not isinstance(rows, list):
        raise ValueError(
            f"{path}: no request array (expected JSON list or object with 'requests')"
        )

    per_metric = {key: [] for key, _ in REQUEST_METRICS}
    finishes = Counter()
    for r in rows:
        if not isinstance(r, dict):
            continue
        finishes[str(r.get("finish"))] += 1
        fet = r.get("first_engine_token_s")
        pms = r.get("prompt_ms")
        pt = r.get("prompt_tokens")
        reused = r.get("reused")
        values = {
            "duration_s": r.get("duration_s"),
            "first_engine_token_s": fet,
            "prompt_ms": pms,
            "decode_ms": r.get("decode_ms"),
            "admission_wait_s": (fet - pms / 1000.0)
            if (fet is not None and pms is not None)
            else None,
            "prompt_tokens": pt,
            "reused": reused,
            "new_tokens": (pt - reused)
            if (pt is not None and reused is not None)
            else None,
            "output_tokens": r.get("output_tokens"),
            "decode_tok_s": r.get("decode_tok_s"),
        }
        for key, _ in REQUEST_METRICS:
            if values[key] is not None:
                per_metric[key].append(values[key])

    result = {
        "file": str(path),
        "requests": len(rows),
        "finish_reasons": dict(finishes),
        "metrics": {},
    }
    for key, _ in REQUEST_METRICS:
        result["metrics"][key] = summarize(per_metric[key])
    return result


def requests_human(r):
    out = [
        f"File: {r['file']}",
        f"Requests: {r['requests']} finish reasons: {r['finish_reasons']}",
        "metric                  n       mean        p50        p90        p99        max",
    ]
    for key, label in REQUEST_METRICS:
        s = r["metrics"][key]
        out.append(
            f"{label:<20} {s['n']:5d} {fmt_num(s['mean'], 3):>10} {fmt_num(s['p50'], 3):>10} "
            f"{fmt_num(s['p90'], 3):>10} {fmt_num(s['p99'], 3):>10} {fmt_num(s['max'], 3):>10}"
        )
    return "\n".join(out)


# ---------------------------------------------------------------------------
# CUPTI trace CSV

GAP_BUCKETS = ("<10us", "<50us", "<200us", "<1ms", "<5ms", ">5ms")
STAGE_SHARE_KEYS = (
    "both_active_pct",
    "stage0_only_pct",
    "stage1_only_pct",
    "neither_pct",
)


def _is_wait_spin(name):
    low = name.lower()
    return "wait" in low or "spin" in low


def _is_copy_memset(name):
    low = name.lower()
    return (
        low.startswith("[memcpy")
        or low.startswith("[memset")
        or "memcpy" in low
        or "memset" in low
    )


def _short_kernel(name):
    n = name.split("(")[0]
    if n.startswith("void "):
        n = n[5:]
    return n[:70]


def _merge_intervals(intervals):
    ivs = sorted((s, e) for s, e in intervals if e > s)
    out = []
    for s, e in ivs:
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return out


def _union_length(intervals):
    return sum(e - s for s, e in _merge_intervals(intervals))


def _partition_two(s0, s1, lo, hi):
    """Durations of both / s0-only / s1-only / neither over [lo,hi]."""
    a = [iv for iv in s0 if iv[1] > lo and iv[0] < hi]
    b = [iv for iv in s1 if iv[1] > lo and iv[0] < hi]
    a = [[max(s, lo), min(e, hi)] for s, e in a]
    b = [[max(s, lo), min(e, hi)] for s, e in b]
    pts = sorted(set([lo, hi] + [x for s, e in a + b for x in (s, e)]))
    ia = ib = 0
    both = o0 = o1 = nei = 0
    for x, y in zip(pts, pts[1:]):
        if y <= x:
            continue
        while ia < len(a) and a[ia][1] <= x:
            ia += 1
        while ib < len(b) and b[ib][1] <= x:
            ib += 1
        A = ia < len(a) and a[ia][0] <= x < a[ia][1]
        B = ib < len(b) and b[ib][0] <= x < b[ib][1]
        dt = y - x
        if A and B:
            both += dt
        elif A:
            o0 += dt
        elif B:
            o1 += dt
        else:
            nei += dt
    return both, o0, o1, nei


def trace_analysis(
    path,
    start_s=None,
    end_s=None,
    top_kernels=15,
    stage0_devices=None,
    stage1_devices=None,
):
    rows = []
    bad_rows = 0
    with open(path, "r", errors="replace") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"{path}: empty trace CSV")
        for row in reader:
            if len(row) < 5:
                bad_rows += 1
                continue
            try:
                dev = int(row[0])
                s = int(row[1])
                e = int(row[2])
            except ValueError:
                bad_rows += 1
                continue
            name = row[4]
            rows.append((dev, s, e, _short_kernel(name), name))
    if not rows:
        raise ValueError(f"{path}: no kernel rows")

    min_ns = min(r[1] for r in rows)
    max_ns = max(r[2] for r in rows)
    lo = min_ns if start_s is None else min_ns + int(round(start_s * 1e9))
    hi = max_ns if end_s is None else min_ns + int(round(end_s * 1e9))
    if hi <= lo:
        raise ValueError(f"{path}: empty trace window ({lo} to {hi} ns)")
    wall_s = (hi - lo) / 1e9
    devices = sorted(set(r[0] for r in rows))

    by_dev = defaultdict(list)
    for dev, s, e, short, full in rows:
        cs, ce = max(s, lo), min(e, hi)
        if ce <= cs:
            continue
        if _is_wait_spin(full):
            cat = "wait"
        elif _is_copy_memset(full):
            cat = "copy"
        else:
            cat = "pure"
        by_dev[dev].append((cs, ce, short, cat))

    # per-card shares
    cards = {}
    for dev in devices:
        evs = by_dev.get(dev, [])
        pure_iv = [[s, e] for s, e, _, cat in evs if cat == "pure"]
        copy_iv = [[s, e] for s, e, _, cat in evs if cat == "copy"]
        wait_iv = [[s, e] for s, e, _, cat in evs if cat == "wait"]
        all_iv = [[s, e] for s, e, _, _ in evs]
        pure = _union_length(pure_iv)
        copy = _union_length(copy_iv)
        wait = _union_length(wait_iv)
        active = _union_length(all_iv)
        cards[str(dev)] = {
            "kernels": len(evs),
            "pure_compute_pct": 100.0 * pure / (hi - lo),
            "copy_memset_pct": 100.0 * copy / (hi - lo),
            "wait_spin_pct": 100.0 * wait / (hi - lo),
            "idle_pct": 100.0 * max(0, (hi - lo) - active) / (hi - lo),
            "overlap_pct": 100.0 * max(0, pure + copy + wait - active) / (hi - lo),
        }

    # stage split (default: first half of sorted devices = stage0, rest = stage1)
    if stage0_devices is None or stage1_devices is None:
        split = len(devices) // 2
        stage0_devices = (
            devices[:split] if stage0_devices is None else list(stage0_devices)
        )
        stage1_devices = (
            devices[split:] if stage1_devices is None else list(stage1_devices)
        )
    s0_ivs = []
    s1_ivs = []
    for dev in devices:
        evs = by_dev.get(dev, [])
        nonwait = [[s, e] for s, e, _, cat in evs if cat != "wait"]
        if dev in stage0_devices:
            s0_ivs.extend(nonwait)
        elif dev in stage1_devices:
            s1_ivs.extend(nonwait)
    s0_merged = _merge_intervals(s0_ivs)
    s1_merged = _merge_intervals(s1_ivs)
    both, o0, o1, nei = _partition_two(s0_merged, s1_merged, lo, hi)
    total = hi - lo
    stages = {
        "stage0_devices": list(stage0_devices),
        "stage1_devices": list(stage1_devices),
        "both_active_pct": 100.0 * both / total,
        "stage0_only_pct": 100.0 * o0 / total,
        "stage1_only_pct": 100.0 * o1 / total,
        "neither_pct": 100.0 * nei / total,
        "stage0_active_pct": 100.0 * (both + o0) / total,
        "stage1_active_pct": 100.0 * (both + o1) / total,
    }

    # gaps on each card between consecutive non-overlapping kernels
    bucket_ms = {b: 0.0 for b in GAP_BUCKETS}
    bucket_count = {b: 0 for b in GAP_BUCKETS}
    after = defaultdict(lambda: [0.0, 0])
    for dev in devices:
        evs = sorted(by_dev.get(dev, []), key=lambda x: (x[0], x[1]))
        end = None
        prev = None
        for s, e, short, _cat in evs:
            if end is not None and s > end:
                gap_us = (s - end) / 1000.0
                if gap_us < 10:
                    bk = "<10us"
                elif gap_us < 50:
                    bk = "<50us"
                elif gap_us < 200:
                    bk = "<200us"
                elif gap_us < 1000:
                    bk = "<1ms"
                elif gap_us < 5000:
                    bk = "<5ms"
                else:
                    bk = ">5ms"
                bucket_ms[bk] += gap_us / 1000.0
                bucket_count[bk] += 1
                after[prev][0] += gap_us
                after[prev][1] += 1
            if end is None or e > end:
                end = e
                prev = short
    gaps_total_ms = sum(bucket_ms.values())
    gaps = {
        "total_gap_ms": gaps_total_ms,
        "buckets": {
            b: {
                "count": bucket_count[b],
                "gap_ms": bucket_ms[b],
                "gap_pct": (100.0 * bucket_ms[b] / gaps_total_ms)
                if gaps_total_ms > 0
                else 0.0,
            }
            for b in GAP_BUCKETS
        },
        "top_kernels_by_gap_after": [
            {"kernel": k, "gap_ms": v[0] / 1000.0, "count": v[1]}
            for k, v in sorted(after.items(), key=lambda kv: (-kv[1][0], kv[0]))[
                :top_kernels
            ]
        ],
    }

    return {
        "file": str(path),
        "rows": len(rows),
        "bad_rows": bad_rows,
        "window_start_ns": lo,
        "window_end_ns": hi,
        "wall_s": wall_s,
        "devices": devices,
        "cards": cards,
        "stages": stages,
        "gaps": gaps,
    }


def trace_human(r):
    out = [
        f"File: {r['file']} rows={r['rows']} bad_rows={r['bad_rows']}",
        f"Window: {r['window_start_ns']} .. {r['window_end_ns']} ns ({fmt_num(r['wall_s'], 3)} s), "
        f"devices: {r['devices']}",
        "per-card shares of wall:",
        "  card  pure-compute%  copy+memset%  wait-spin%  idle%  kernels",
    ]
    for dev in r["devices"]:
        c = r["cards"][str(dev)]
        out.append(
            f"  {dev:>4}  {fmt_pct(c['pure_compute_pct']):>13}  {fmt_pct(c['copy_memset_pct']):>12}  "
            f"{fmt_pct(c['wait_spin_pct']):>9}  {fmt_pct(c['idle_pct']):>6}  {c['kernels']:7d}"
        )
    st = r["stages"]
    out.extend(
        [
            f"stage split (devices {st['stage0_devices']} / {st['stage1_devices']}, wait-spin excluded):",
            f"  both-active {fmt_pct(st['both_active_pct'])}  stage0-only {fmt_pct(st['stage0_only_pct'])}  "
            f"stage1-only {fmt_pct(st['stage1_only_pct'])}  neither {fmt_pct(st['neither_pct'])}",
            f"  stage0 active {fmt_pct(st['stage0_active_pct'])}  stage1 active {fmt_pct(st['stage1_active_pct'])}",
            f"gaps: total {fmt_num(r['gaps']['total_gap_ms'], 2)} ms",
            "  bucket    count   gap_ms   gap%",
        ]
    )
    for b in GAP_BUCKETS:
        g = r["gaps"]["buckets"][b]
        out.append(
            f"  {b:<6} {g['count']:7d} {fmt_num(g['gap_ms'], 2):>9} {fmt_num(g['gap_pct'], 1):>6}%"
        )
    out.append("  top kernels by gap-after time:")
    for k in r["gaps"]["top_kernels_by_gap_after"]:
        out.append(
            f"    {fmt_num(k['gap_ms'], 2):>9} ms {k['count']:6d}x  {k['kernel']}"
        )
    return "\n".join(out)


# ---------------------------------------------------------------------------
# all / scorecard


def _find_first_existing(candidates):
    for p in candidates:
        if p.is_file():
            return p
    return None


def _is_trace_csv(p):
    try:
        with open(p, "r", errors="replace") as f:
            header = f.readline().strip().split(",")
        return len(header) >= 5 and header[0] == "device" and header[1] == "start_ns"
    except OSError:
        return False


def discover_run(run_dir, engine_logs=None, trace=None, metrics=None):
    run = Path(run_dir)
    if not run.is_dir():
        raise ValueError(f"{run_dir}: not a directory")
    logs = [Path(p) for p in (engine_logs or [])]
    if not logs:
        candidates = [run / "engine.log", run / "state" / "engine.log"]
        candidates += sorted(run.glob("engine*.log"))
        for p in candidates:
            if p.is_file() and p not in logs:
                logs.append(p)
    trace_path = Path(trace) if trace else None
    if trace_path is None:
        candidates = (
            [run / "trace.csv"]
            + sorted(run.glob("trace*.csv"))
            + sorted(run.glob("*.csv"))
        )
        trace_path = next(
            (p for p in candidates if p.is_file() and _is_trace_csv(p)), None
        )
    metrics_path = Path(metrics) if metrics else None
    if metrics_path is None:
        candidates = (
            [run / "metrics.json"]
            + sorted(run.glob("*metrics*.json"))
            + sorted(run.glob("metrics*.json"))
        )
        metrics_path = _find_first_existing(candidates)
    return logs, trace_path, metrics_path


def markdown_table(headers, rows):
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return out


def scorecard_markdown(card):
    out = ["# sfNX card-wait scorecard", ""]
    inputs = card.get("inputs", {})
    out.append("## Inputs")
    for k in ("engine_log", "trace", "metrics", "run_dir"):
        v = inputs.get(k)
        if isinstance(v, list):
            v = ", ".join(v) if v else "(none)"
        out.append(f"- {k}: {v if v else '(none)'}")
    out.append("")

    busy = card.get("busy")
    if busy is not None:
        out.append("## Busy log (FNX_DS41_BUSY=1)")
        out.append("")
        t = busy["total"]
        out.append(
            f"Covered: {fmt_num(t['covered_s'], 1)} s ({fmt_num(t['covered_h'], 2)} h), "
            f"{t['n_lines']} lines, {t['n_sessions']} sessions, "
            f"{t['skipped_short']} intervals skipped (<1 s)."
        )
        out.append("")
        rows = []
        for s in busy["sessions"]:
            rows.append(
                [
                    s["label"],
                    s["n_lines"],
                    fmt_num(s["covered_h"], 2),
                    fmt_pct(s["stage0"]["shares_time_weighted_pct"]["compute"]),
                    fmt_pct(s["stage1"]["shares_time_weighted_pct"]["compute"]),
                    fmt_pct(s["stage1"]["shares_time_weighted_pct"]["draft"]),
                    fmt_pct(s["pool_busy_pct_time_weighted"]),
                ]
            )
        rows.append(
            [
                "TOTAL",
                t["n_lines"],
                fmt_num(t["covered_h"], 2),
                fmt_pct(t["stage0"]["shares_time_weighted_pct"]["compute"]),
                fmt_pct(t["stage1"]["shares_time_weighted_pct"]["compute"]),
                fmt_pct(t["stage1"]["shares_time_weighted_pct"]["draft"]),
                fmt_pct(t["pool_busy_pct_time_weighted"]),
            ]
        )
        out.extend(
            markdown_table(
                [
                    "session",
                    "lines",
                    "h",
                    "s0 compute",
                    "s1 compute",
                    "s1 draft",
                    "pool busy",
                ],
                rows,
            )
        )
        out.append("")
        st_rows = []
        for stage, key in (("stage0", "s0"), ("stage1", "s1")):
            tw = t[stage]["shares_time_weighted_pct"]
            st_rows.append(
                [
                    key,
                    "time-weighted",
                    fmt_pct(tw["compute"]),
                    fmt_pct(tw["wait_cpu"]),
                    fmt_pct(tw["draft"]),
                    fmt_pct(tw["wait_other"]),
                    fmt_pct(tw["idle"]),
                ]
            )
            for k in SHARE_KEYS:
                p = t[stage]["per_line_pct"][k]
                st_rows.append(
                    [
                        key,
                        f"line p50/p90/p99/max {k}",
                        f"{fmt_num(p['p50'], 1)}/{fmt_num(p['p90'], 1)}/{fmt_num(p['p99'], 1)}/{fmt_num(p['max'], 1)}",
                        "",
                        "",
                        "",
                        "",
                    ]
                )
        out.extend(
            markdown_table(["stage", "metric", "c", "wc", "d", "wo", "idle"], st_rows)
        )
        out.append("")
        for stage, key in (("stage0", "s0"), ("stage1", "s1")):
            wo = t[stage]["wait_other_abs_s"]
            pm = t[stage]["pass_ms"]
            out.append(
                f"- {key} wait-other absolute per interval (s): p50 {fmt_num(wo['p50'])}, "
                f"p90 {fmt_num(wo['p90'])}, p99 {fmt_num(wo['p99'])}, max {fmt_num(wo['max'])}; "
                f"pass ms mean (window-weighted) {fmt_num(pm['mean_window_weighted'], 2)}; "
                f"pass per-line p50/p90/p99 {fmt_num(pm['per_line']['p50'], 2)}/"
                f"{fmt_num(pm['per_line']['p90'], 2)}/{fmt_num(pm['per_line']['p99'], 2)}"
            )
        out.append(
            f"- windows {t['windows']['count']} ({fmt_num(t['windows']['per_s'], 2)}/s); "
            f"drains {t['drains']['total']}; pool busy {fmt_pct(t['pool_busy_pct_time_weighted'])}"
        )
        out.append("")
        brows = []
        for name, _, _ in BUCKETS:
            b = t["load_buckets"][name]
            s0 = b["stage0_shares_pct"]
            s1 = b["stage1_shares_pct"]
            brows.append(
                [
                    name,
                    b["n_lines"],
                    fmt_num(b["covered_s"], 1),
                    fmt_pct(b["covered_pct"]),
                    b["windows"],
                    fmt_num(b["windows_per_s"], 2),
                    f"{fmt_num(s0['compute'], 0)}/{fmt_num(s0['wait_cpu'], 0)}/{fmt_num(s0['draft'], 0)}/"
                    f"{fmt_num(s0['wait_other'], 0)}/{fmt_num(s0['idle'], 0)}",
                    f"{fmt_num(s1['compute'], 0)}/{fmt_num(s1['wait_cpu'], 0)}/{fmt_num(s1['draft'], 0)}/"
                    f"{fmt_num(s1['wait_other'], 0)}/{fmt_num(s1['idle'], 0)}",
                ]
            )
        out.extend(
            markdown_table(
                [
                    "bucket",
                    "lines",
                    "covered_s",
                    "cover%",
                    "wins",
                    "wins/s",
                    "s0 c/wc/d/wo/i",
                    "s1 c/wc/d/wo/i",
                ],
                brows,
            )
        )
        out.append("")

    lines = card.get("lines")
    if lines is not None:
        out.append("## Batch trace lines (FNX_BATCH_TRACE=1)")
        out.append("")
        rows = []
        for name in ("waited_ms", "let_in_ms", "booked_ms", "own_ms", "after_ms"):
            s = lines[name]
            rows.append(
                [
                    name,
                    s["n"],
                    fmt_num(s["mean"], 2),
                    fmt_num(s["p50"], 2),
                    fmt_num(s["p90"], 2),
                    fmt_num(s["p99"], 2),
                    fmt_num(s["max"], 2),
                ]
            )
        out.extend(
            markdown_table(["metric", "n", "mean", "p50", "p90", "p99", "max"], rows)
        )
        out.append("")
        out.append(f"Windows: {lines['n']}; held back: {lines['held_back_count']}.")
        out.append("")

    slots = card.get("slots")
    if slots is not None:
        out.append("## Slot admission and done lines")
        out.append("")
        a, d = slots["admitted"], slots["done"]
        out.append(
            f"- admitted: {a['n']}; read_tok p50/p90/p99 {fmt_num(a['read_tok']['p50'], 1)}/"
            f"{fmt_num(a['read_tok']['p90'], 1)}/{fmt_num(a['read_tok']['p99'], 1)}; "
            f"read_ms p50/p90/p99 {fmt_num(a['read_ms']['p50'], 1)}/"
            f"{fmt_num(a['read_ms']['p90'], 1)}/{fmt_num(a['read_ms']['p99'], 1)}"
        )
        out.append(
            f"- done: {d['n']}; finish {d['finish_reasons']}; "
            f"tokens mean {fmt_num(d['tokens']['mean'], 1)}; ms mean {fmt_num(d['ms']['mean'], 1)}"
        )
        gc = d["graph_captures"]
        out.append(
            "- graph captures (last/max): "
            + ", ".join(
                f"{k} {gc[k]['last']}/{gc[k]['max']}"
                for k in ("solo", "batched", "draft", "ms")
            )
        )
        out.append("")

    req = card.get("requests")
    if req is not None:
        out.append("## Requests (/metrics?requests=all)")
        out.append("")
        rows = []
        for key, label in REQUEST_METRICS:
            s = req["metrics"][key]
            rows.append(
                [
                    label,
                    s["n"],
                    fmt_num(s["mean"], 3),
                    fmt_num(s["p50"], 3),
                    fmt_num(s["p90"], 3),
                    fmt_num(s["p99"], 3),
                    fmt_num(s["max"], 3),
                ]
            )
        out.extend(
            markdown_table(["metric", "n", "mean", "p50", "p90", "p99", "max"], rows)
        )
        out.append("")

    tr = card.get("trace")
    if tr is not None:
        out.append("## CUPTI trace")
        out.append("")
        out.append(
            f"Window: {fmt_num(tr['wall_s'], 3)} s; rows {tr['rows']}; devices {tr['devices']}."
        )
        out.append("")
        rows = []
        for dev in tr["devices"]:
            c = tr["cards"][str(dev)]
            rows.append(
                [
                    dev,
                    fmt_pct(c["pure_compute_pct"]),
                    fmt_pct(c["copy_memset_pct"]),
                    fmt_pct(c["wait_spin_pct"]),
                    fmt_pct(c["idle_pct"]),
                ]
            )
        out.extend(
            markdown_table(
                ["card", "pure-compute", "copy+memset", "wait-spin", "idle"], rows
            )
        )
        out.append("")
        st = tr["stages"]
        out.append(
            f"Stage split: both-active {fmt_pct(st['both_active_pct'])}, "
            f"stage0-only {fmt_pct(st['stage0_only_pct'])}, "
            f"stage1-only {fmt_pct(st['stage1_only_pct'])}, neither {fmt_pct(st['neither_pct'])}."
        )
        out.append("")
        rows = []
        for b in GAP_BUCKETS:
            g = tr["gaps"]["buckets"][b]
            rows.append([b, g["count"], fmt_num(g["gap_ms"], 2), fmt_pct(g["gap_pct"])])
        out.extend(markdown_table(["gap bucket", "count", "gap_ms", "gap%"], rows))
        out.append("")
        out.append("Top kernels by gap-after time:")
        out.append("")
        rows = [
            [k["kernel"], fmt_num(k["gap_ms"], 2), k["count"]]
            for k in tr["gaps"]["top_kernels_by_gap_after"]
        ]
        out.extend(markdown_table(["kernel", "gap_ms", "count"], rows))
        out.append("")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# compare


def flatten_metrics(obj, prefix=""):
    """Numeric scalar leaves only; lists (per-session/per-row/top lists) are skipped."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                out.update(flatten_metrics(v, key))
            elif isinstance(v, bool):
                continue
            elif isinstance(v, (int, float)):
                out[key] = float(v)
    return out


def compare_analysis(a, b, label_a="baseline", label_b="candidate"):
    fa = flatten_metrics(a)
    fb = flatten_metrics(b)
    paths = list(fa.keys()) + [k for k in fb.keys() if k not in fa]
    rows = []
    only_a = []
    only_b = []
    for k in paths:
        if k in fa and k in fb:
            va, vb = fa[k], fb[k]
            delta = vb - va
            if va == 0:
                pct = 0.0 if vb == 0 else None
            else:
                pct = 100.0 * delta / va
            rows.append(
                {
                    "metric": k,
                    "baseline": va,
                    "candidate": vb,
                    "delta": delta,
                    "delta_pct": pct,
                }
            )
        elif k in fa:
            only_a.append(k)
        else:
            only_b.append(k)
    return {
        "label_a": label_a,
        "label_b": label_b,
        "rows": rows,
        "only_a": only_a,
        "only_b": only_b,
    }


def compare_human(result):
    out = [
        f"Metric | {result['label_a']} | {result['label_b']} | delta | delta %",
        "---|---:|---:|---:|---:",
    ]
    for r in result["rows"]:
        dp = "n/a" if r["delta_pct"] is None else f"{r['delta_pct']:+.2f}%"
        out.append(
            f"{r['metric']} | {fmt_num(r['baseline'], 6)} | {fmt_num(r['candidate'], 6)} | "
            f"{r['delta']:+.6g} | {dp}"
        )
    if result["only_a"]:
        out.append("")
        out.append("Only in baseline: " + ", ".join(result["only_a"]))
    if result["only_b"]:
        out.append("")
        out.append("Only in candidate: " + ", ".join(result["only_b"]))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# CLI


def _print_warnings(warnings):
    if warnings:
        for w in warnings[:20]:
            print(f"warning: {w}", file=sys.stderr)
        if len(warnings) > 20:
            print(f"warning: ... {len(warnings) - 20} more", file=sys.stderr)


def cmd_busy(args):
    result = busy_analysis(args.logs, min_interval=args.min_interval)
    _print_warnings(result["warnings"])
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=False))
    else:
        print(busy_human(result))
    return 0


def cmd_lines(args):
    result = lines_analysis(args.logs)
    _print_warnings(result["warnings"])
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=False))
    else:
        print(lines_human(result))
    return 0


def cmd_slots(args):
    result = slots_analysis(args.logs)
    _print_warnings(result["warnings"])
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=False))
    else:
        print(slots_human(result))
    return 0


def cmd_requests(args):
    result = requests_analysis(args.metrics)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=False))
    else:
        print(requests_human(result))
    return 0


def cmd_trace(args):
    stage0 = parse_metric_list_arg(args.stage0) if args.stage0 else None
    stage1 = parse_metric_list_arg(args.stage1) if args.stage1 else None
    result = trace_analysis(
        args.trace,
        start_s=args.start,
        end_s=args.end,
        top_kernels=args.top_kernels,
        stage0_devices=stage0,
        stage1_devices=stage1,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=False))
    else:
        print(trace_human(result))
    return 0


def cmd_all(args):
    logs, trace_path, metrics_path = discover_run(
        args.run_dir, args.engine_log, args.trace, args.metrics
    )
    card = {
        "tool": {"name": "tools/cardwait/score.py", "version": 1},
        "inputs": {
            "run_dir": str(args.run_dir),
            "engine_log": [str(p) for p in logs],
            "trace": str(trace_path) if trace_path else None,
            "metrics": str(metrics_path) if metrics_path else None,
        },
        "notes": [],
    }
    if logs:
        b = busy_analysis(logs, min_interval=args.min_interval)
        _print_warnings(b["warnings"])
        card["busy"] = b
        if b["warnings"]:
            card["notes"].append(f"busy: {len(b['warnings'])} unparsed lines")
    else:
        card["notes"].append("busy: no engine.log found")
    if trace_path:
        stage0 = parse_metric_list_arg(args.stage0) if args.stage0 else None
        stage1 = parse_metric_list_arg(args.stage1) if args.stage1 else None
        card["trace"] = trace_analysis(
            trace_path,
            start_s=args.trace_start,
            end_s=args.trace_end,
            top_kernels=args.top_kernels,
            stage0_devices=stage0,
            stage1_devices=stage1,
        )
    else:
        card["notes"].append("trace: no trace CSV found")
    if metrics_path:
        card["requests"] = requests_analysis(metrics_path)
    else:
        card["notes"].append("requests: no metrics JSON found")
    # lines/slots come from the engine log when available
    if logs:
        lines_res = lines_analysis(logs)
        _print_warnings(lines_res["warnings"])
        card["lines"] = lines_res
        slots_res = slots_analysis(logs)
        _print_warnings(slots_res["warnings"])
        card["slots"] = slots_res
    out_dir = Path(args.out) if args.out else Path(args.run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "scorecard.json"
    md_path = out_dir / "scorecard.md"
    with open(json_path, "w") as f:
        json.dump(card, f, indent=2, sort_keys=False)
        f.write("\n")
    md = scorecard_markdown(card)
    with open(md_path, "w") as f:
        f.write(md)
    print(md, end="")
    print(f"\nWrote {json_path} and {md_path}")
    return 0


def cmd_compare(args):
    with open(args.a, "r", errors="replace") as f:
        a = json.load(f)
    with open(args.b, "r", errors="replace") as f:
        b = json.load(f)
    if args.labels is None:
        la, lb = "baseline", "candidate"
    elif len(args.labels) == 0:
        la, lb = Path(args.a).stem, Path(args.b).stem
    elif len(args.labels) == 2:
        la, lb = args.labels
    else:
        raise SystemExit("compare: --labels takes zero or two names")
    result = compare_analysis(a, b, la, lb)
    print(compare_human(result))
    return 0


def build_parser():
    p = argparse.ArgumentParser(description="sfnx card-wait scorecard tools")
    sub = p.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("busy", help="parse FNX_DS41_BUSY=1 log lines")
    q.add_argument("logs", nargs="+")
    q.add_argument(
        "--min-interval",
        type=float,
        default=1.0,
        help="skip busy intervals shorter than this many seconds (default 1)",
    )
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_busy)

    q = sub.add_parser("lines", help="parse FNX_BATCH_TRACE=1 lines")
    q.add_argument("logs", nargs="+")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_lines)

    q = sub.add_parser("slots", help="parse slot admitted/done lines")
    q.add_argument("logs", nargs="+")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_slots)

    q = sub.add_parser("requests", help="parse /metrics?requests=all JSON")
    q.add_argument("metrics")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_requests)

    q = sub.add_parser("trace", help="analyse a CUPTI trace CSV")
    q.add_argument("trace")
    q.add_argument(
        "--start",
        type=float,
        default=None,
        help="window start in seconds relative to the first event",
    )
    q.add_argument(
        "--end",
        type=float,
        default=None,
        help="window end in seconds relative to the first event",
    )
    q.add_argument("--top-kernels", type=int, default=15)
    q.add_argument("--stage0", default=None, help="stage 0 devices, e.g. 0-3")
    q.add_argument("--stage1", default=None, help="stage 1 devices, e.g. 4-7")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_trace)

    q = sub.add_parser("all", help="run all available analyses for a run dir")
    q.add_argument("run_dir")
    q.add_argument("--out", default=None, help="output directory (default RUN_DIR)")
    q.add_argument(
        "--engine-log", action="append", default=[], help="engine.log (repeatable)"
    )
    q.add_argument("--trace", default=None)
    q.add_argument("--metrics", default=None)
    q.add_argument("--trace-start", type=float, default=None)
    q.add_argument("--trace-end", type=float, default=None)
    q.add_argument("--min-interval", type=float, default=1.0)
    q.add_argument("--top-kernels", type=int, default=15)
    q.add_argument("--stage0", default=None)
    q.add_argument("--stage1", default=None)
    q.set_defaults(func=cmd_all)

    q = sub.add_parser("compare", help="delta table of two scorecard JSONs")
    q.add_argument("a")
    q.add_argument("b")
    q.add_argument(
        "--labels",
        nargs="*",
        default=None,
        help="two column labels; no arguments uses the file stems",
    )
    q.set_defaults(func=cmd_compare)
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
