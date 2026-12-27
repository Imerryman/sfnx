"""Join the copied Nsight SQLite export to the lab's window and mailbox IDs."""
import argparse
from collections import defaultdict
import json
import re
import sqlite3
from pathlib import Path
from statistics import mean

MS = 1_000_000
LIMIT = 0.5
CASES = ("1", "2", "4", "4-read")
GRAPH = "CUPTI_ACTIVITY_KIND_GRAPH_TRACE"
KERNEL = "CUPTI_ACTIVITY_KIND_KERNEL"
MEMCPY = "CUPTI_ACTIVITY_KIND_MEMCPY"
MEMSET = "CUPTI_ACTIVITY_KIND_MEMSET"
RUNTIME = "CUPTI_ACTIVITY_KIND_RUNTIME"
DRIVER = "CUPTI_ACTIVITY_KIND_DRIVER"


def table(db, name):
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone():
        return [dict(row) for row in db.execute(f'SELECT * FROM "{name}"')]
    return []


def merged(spans):
    result = []
    for lo, hi in sorted(spans):
        if lo >= hi:
            continue
        if result and lo <= result[-1][1]:
            result[-1][1] = max(result[-1][1], hi)
        else:
            result.append([lo, hi])
    return result


def overlap(lo, hi, spans):
    return sum(max(0, min(hi, end) - max(lo, start)) for start, end in spans)


def intervals(items):
    return merged((x["start"], x["end"]) for x in items)


def unique_mark(events, prefix):
    return [event for event in events if event["label"].startswith(prefix)]


def process_id(thread):
    return thread >> 24 if thread is not None else None


def read_trace(path, mode):
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        strings = {s["id"]: s["value"] for s in table(db, "StringIds")}
        events = table(db, "NVTX_EVENTS")
        for event in events:
            event["label"] = event.get("text") or strings.get(event.get("textId"), "")
        apis = []
        for name in (RUNTIME, DRIVER):
            for row in table(db, name):
                row["label"] = strings.get(row.get("nameId"), "")
                row["source"] = name
                apis.append(row)
        activities = defaultdict(list)
        all_activity = []
        for name in (GRAPH, KERNEL, MEMCPY, MEMSET):
            for row in table(db, name):
                row["activity"] = name
                row["label"] = strings.get(row.get("demangledName"),
                                           strings.get(row.get("shortName"), ""))
                activities[row.get("correlationId")].append(row)
                all_activity.append(row)
        sync_records = table(db, "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION")
    rounds = unique_mark(events, "DTBEGIN capture-")
    if len(rounds) != 1:
        raise ValueError(f"{path.name}: expected one capture load mark")
    begin = rounds[0]["start"]
    case = rounds[0]["label"].removeprefix("DTBEGIN capture-")
    if case not in CASES:
        raise ValueError(f"{path.name}: unknown case {case}")
    target = process_id(rounds[0]["globalTid"])
    # The driver runs one engine per report. Check serialized process IDs where supplied.
    apis = [a for a in apis if process_id(a.get("globalTid")) == target]
    by_thread = defaultdict(list)
    for api in apis:
        by_thread[api["globalTid"]].append(api)

    def inside(event, prefix):
        return [a for a in by_thread[event["globalTid"]]
                if a["label"].startswith(prefix) and event["start"] <= a["start"]
                and a["end"] <= event["end"]]

    def activity(api):
        return [
            a for a in activities[api.get("correlationId")]
            if a.get("globalPid") is None or process_id(a["globalPid"]) == target]

    completed = {int(e["label"].split()[-1]) for e in unique_mark(events, "DT finish ")
                 if e["start"] >= begin}
    launches = defaultdict(list)
    devices = {}
    for event in unique_mark(events, "DT graph "):
        if not event.get("end") or event["start"] < begin or process_id(event["globalTid"]) != target:
            continue
        window, stage, card, piece, tag, rows = map(int, event["label"].split()[2:])
        # Prefer the outer Runtime API. A Driver API inside it can share the launch.
        candidates = inside(event, ("cudaGraphLaunch", "cuGraphLaunch"))
        expected = GRAPH if mode == "graph" else KERNEL
        matches = [(a, [x for x in activity(a) if x["activity"] == expected])
                   for a in candidates]
        matches = [(a, xs) for a, xs in matches if xs]
        matches.sort(key=lambda match: match[0]["source"] != RUNTIME)
        if not matches:
            continue
        api, gpu = matches[0]
        ids = {x["deviceId"] for x in gpu}
        if len(ids) != 1:
            raise ValueError(f"{path.name}: launch maps to multiple devices")
        device = ids.pop()
        if devices.setdefault(device, card) != card:
            raise ValueError(f"{path.name}: ambiguous device ordering")
        copies = [x for x in activity(api) if x["activity"] == MEMCPY]
        launches[window, stage].append(dict(card=card, piece=piece, tag=tag, rows=rows,
                                            enter=api["start"], submit=api["end"],
                                            start=min(x["start"] for x in gpu),
                                            end=max(x["end"] for x in gpu), gpu=gpu, copies=copies))

    copies = defaultdict(dict)
    for event in unique_mark(events, "DT card "):
        if not event.get("end") or event["start"] < begin:
            continue
        window, stage, _ = map(int, event["label"].split()[2:])
        for api in inside(event, ("cudaMemcpy", "cuMemcpy")):
            for copy in activity(api):
                if copy["activity"] == MEMCPY:
                    copies[window, stage][copy["start"], copy["deviceId"]] = copy

    mail = defaultdict(dict)
    starts = {(int(e["label"].split()[2]), int(e["label"].split()[3])): e["start"]
              for e in unique_mark(events, "DT mailbox ")}
    for event in unique_mark(events, "DT reply "):
        stage, seq, layer, entries = map(int, event["label"].split()[2:])
        if (stage, seq) in starts and entries:
            mail[stage, seq // 64][layer] = {
                "seq": seq, "layer": layer, "entries": entries,
                "service_start_ns": starts[stage, seq], "publish_ns": event["start"],
            }

    def complete(launch):
        return {x["card"] for x in launch} in (set(range(4)), set(range(4, 8))) and all(
            len({x["piece"] for x in launch if x["card"] == card}) == len(launch) / 4
            for card in {x["card"] for x in launch})

    present = {w for w in completed if all(complete(launches[w, s]) for s in (0, 1))}
    if len(devices) != 8 or len(present) < 2:
        raise ValueError(f"{path.name}: insufficient complete joined windows ({len(present)})")
    busy = {s: intervals(x for x in all_activity
                         if devices.get(x.get("deviceId"), -4) // 4 == s
                         and (x.get("globalPid") is None or process_id(x["globalPid"]) == target))
            for s in (0, 1)}
    return case, present, launches, copies, mail, busy, apis, sync_records


def node_spans(launch, peers, jobs):
    handoff = []
    expert = []
    ring = []
    # A pure handoff wait is bounded by the last same-ticket producer's send.
    # A sender may publish slightly before its kernel ends. Keep that as an upper bound.
    sends = [x for card in peers for x in card["gpu"] if "k_pipe_send" in x["label"]]
    send_cards = {card["card"] for card in peers if any("k_pipe_send" in x["label"] for x in card["gpu"])}
    for card in launch:
        for kernel in card["gpu"]:
            label = kernel["label"]
            start, end = kernel["start"], kernel["end"]
            if "k_pipe_wait" in label:
                producer = max((x["end"] for x in sends), default=None)
                handoff.append({"start_ns": start, "end_ns": end, "producer_end_ns": producer,
                                "matched_producer": len(send_cards) == 4})
            elif "k_tier_wait_add" in label:
                # The kernel may add an answer that was ready before it ran.
                # Export possible jobs without guessing a layer from kernel order.
                candidates = [j["layer"] for j in jobs if start < j["publish_ns"] <= end]
                expert.append({"start_ns": start, "end_ns": end, "candidate_layers": candidates})
            elif re.search(r"ring_detail::(?:pairs|sum|direct)\b", label):
                ring.append({"start_ns": start, "end_ns": end})
    return handoff, expert, ring


def stage_rows(path, mode):
    case, present, launches, copies, mail, busy, apis, sync_records = read_trace(path, mode)
    result = []
    host_sync = intervals(x for x in apis if re.match(r"(?:cuda|cu)(?:Event|Stream|Device|Ctx)Synchronize", x["label"]))
    for stage in range(2):
        prior = None
        for window in sorted(present, key=lambda w: min(x["start"] for x in launches[w, stage])):
            launch = launches[window, stage]
            tag, nrows = launch[0]["tag"], launch[0]["rows"]
            jobs = sorted(mail[stage, tag].values(), key=lambda j: j["publish_ns"])
            enter = min(x["enter"] for x in launch)
            queued = min(x["submit"] for x in launch)
            start = min(x["start"] for x in launch)
            end = max(x["end"] for x in launch)
            handoff, expert, ring = node_spans(launch, launches[window, 1 - stage], jobs)
            all_copies = list(copies[window, stage].values())
            all_copies.extend(x for card in launch for x in card["copies"])
            gap = defaultdict(int)
            if prior is not None and prior < start:
                # Partition the stage gap by the first known unsatisfied edge.
                # Charge only time while the other stage has CUDA activity.
                endpoints = {prior, start}
                for a, b in (*busy[stage], *busy[1-stage], *host_sync):
                    if prior < a < start:
                        endpoints.add(a)
                    if prior < b < start:
                        endpoints.add(b)
                endpoints.update(t for t in (enter, queued) if prior < t < start)
                boundaries = sorted(endpoints)
                for lo, hi in zip(boundaries, boundaries[1:]):
                    if not overlap(lo, hi, busy[1-stage]):
                        continue
                    if overlap(lo, hi, busy[stage]):
                        continue
                    if lo < enter:
                        cause = "host_sync_unknown" if overlap(lo, hi, host_sync) else "late_submit"
                    elif lo < queued:
                        cause = "submit_api"
                    else:
                        cause = "queued_unknown"
                    gap[cause] += hi - lo
            prior = max(end, prior or end)
            result.append(dict(case=case, mode=mode, window=window, stage=stage, rows=nrows, tag=tag,
                               submit_enter_ns=enter, submit_exit_ns=queued, start_ns=start, end_ns=end,
                               per_card=[{k: v for k, v in c.items() if k not in ("gpu", "copies")}
                                         for c in launch],
                               gap_ns=dict(gap), peer_waits=handoff, expert_wait_candidates=expert,
                               ring_kernels=ring, cpu_jobs=jobs, copies=all_copies,
                               sync_records_available=len(sync_records)))
    return result


def inflation(directory, mode, case, windows):
    data = {item["phase"]: item for item in
            map(json.loads, (directory / f"{mode}.jsonl").read_text().splitlines())}
    batches = [data[f"{phase}-{case}"] for phase in ("before", "capture", "after")]
    host_windows = [batch["windows"] for batch in batches]
    chosen = [i for i, w in enumerate(host_windows[1]) if int(w[0]) in windows]
    if not chosen or any(chosen[-1] >= len(w) for w in host_windows):
        return {"status": "not trustworthy", "reason": "unmatched window count"}
    if any(len({w[i][1] for w in host_windows}) != 1 for i in chosen):
        return {"status": "not trustworthy", "reason": "window row shapes changed"}
    changes = {}
    for metric, value in (
        ("launch", lambda w: w[2]),
        ("stage0", lambda w: w[5] - w[4]),
        ("stage1", lambda w: w[7] - w[6]),
    ):
        before, captured, after = (mean(value(w[i]) for i in chosen) for w in host_windows)
        control = mean((before, after))
        changes[metric] = (captured / control - 1) * 100 if control > 0 else None
        changes[metric + "_control_drift_pct"] = abs(before - after) / control * 100 if control > 0 else None
    trusted = all(v is not None and abs(v) <= 10 for v in changes.values())
    return {"status": "within 10%" if trusted else "not trustworthy",
            "pct": changes, "seconds": [b["seconds"] for b in batches], "windows": len(chosen)}


def report(directory):
    rows = []
    errors = []
    for mode in ("graph", "node"):
        for path in sorted(directory.glob(f"{mode}*.sqlite")):
            try:
                rows.extend(stage_rows(path, mode))
            except (ValueError, KeyError, sqlite3.Error) as error:
                errors.append(f"{path.name}: {error}")
    with (directory / "windows.jsonl").open("w") as file:
        for row in rows:
            print(json.dumps(row), file=file)
    result = []
    for mode in ("graph", "node"):
        for case in CASES if mode == "graph" else ("4-read",):
            group = [r for r in rows if (r["mode"], r["case"]) == (mode, case)]
            windows = {r["window"] for r in group}
            if not windows:
                result.append(dict(mode=mode, case=case, status="not trustworthy", reason="missing capture"))
                continue
            try:
                overhead = inflation(directory, mode, case, windows)
            except (OSError, KeyError, ValueError) as error:
                overhead = {"status": "not trustworthy", "reason": str(error)}
            for stage in range(2):
                stages = [r for r in group if r["stage"] == stage]
                gaps = defaultdict(int)
                for row in stages:
                    for cause, ns in row["gap_ns"].items():
                        gaps[cause] += ns
                # Upper bounds are reported outside the disjoint gap denominator.
                bounds = {}
                for field in ("peer_waits", "expert_wait_candidates", "ring_kernels"):
                    bounds[field] = (
                        sum(sum(end - start for start, end in merged(
                            (x["start_ns"], x["end_ns"]) for x in row[field])) for row in stages)
                        / len(stages) / MS if mode == "node" else None
                    )
                # The first complete window supplies the previous edge and contributes no gap.
                n = len(stages) - 1
                late = gaps["late_submit"] / n / MS
                unknown = sum(v for k, v in gaps.items() if k != "late_submit") / n / MS
                status = overhead["status"]
                decision = ("test win-glue-graph" if mode == "graph" and status == "within 10%" and late > LIMIT
                            else "undecided")
                result.append(dict(mode=mode, case=case, stage=stage, gap_windows=n,
                                   status=status, inflation=overhead,
                                   ms_per_window={k: v / n / MS for k, v in gaps.items()},
                                   unknown_ms_per_window=unknown, node_upper_bounds_ms=bounds,
                                   explained_share=gaps["late_submit"] / sum(gaps.values()) if sum(gaps.values()) else None,
                                   decision=decision))
    (directory / "evaluation.json").write_text(json.dumps({"errors": errors, "classes": result}, indent=2) + "\n")
    return not errors and all(r.get("gap_windows") for r in result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", type=Path)
    cli.add_argument("--require-complete", action="store_true")
    args = cli.parse_args()
    complete = report(args.directory)
    raise SystemExit(int(args.require_complete and not complete))
