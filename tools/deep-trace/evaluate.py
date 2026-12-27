"""Join the copied Nsight SQLite export to the lab's window and mailbox IDs."""
import argparse
from bisect import bisect_left, bisect_right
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
        event_records = table(db, "CUPTI_ACTIVITY_KIND_CUDA_EVENT")
    ready = defaultdict(list)
    for event in event_records:
        if event.get("eventSyncId") and event.get("timestamp", 0):
            ready[event["eventSyncId"]].append(event)
    synchronization = defaultdict(list)
    for sync in sync_records:
        matched = ready.get(sync.get("eventSyncId"), [])
        if len(matched) == 1:
            synchronization[sync.get("correlationId")].append((sync, matched[0]))
    rounds = unique_mark(events, "DTBEGIN capture-")
    if len(rounds) != 1:
        raise ValueError(f"{path.name}: expected one capture load mark")
    begin = rounds[0]["start"]
    case = rounds[0]["label"].removeprefix("DTBEGIN capture-")
    if case not in CASES:
        raise ValueError(f"{path.name}: unknown case {case}")
    target = process_id(rounds[0]["globalTid"])
    phase_end = min((e["start"] for e in events if e["start"] > begin
                     and (e["label"] == "DTEND" or e["label"].startswith("DTBEGIN "))
                     and process_id(e.get("globalTid")) == target), default=float("inf"))
    ranges = [(e["start"], e["end"]) for e in events if e["label"] == "deep_trace_capture"
              and e["end"] and process_id(e.get("globalTid")) == target]
    range_end = max((hi for lo, hi in ranges if lo <= begin < hi), default=begin)
    traced_controls = sorted({e["label"].removeprefix("DTBEGIN ") for e in events
                              if e["label"].startswith(("DTBEGIN before-", "DTBEGIN after-"))
                              and any(lo <= e["start"] < hi for lo, hi in ranges)
                              and process_id(e.get("globalTid")) == target})
    # The workload can finish while the profiler's timer is still running.
    # Scope window IDs to the workload phase, then to the profiler range if recorded.
    phase_end = min(phase_end, range_end) if range_end > begin else phase_end
    # The driver runs one engine per report. Check serialized process IDs where supplied.
    apis = [a for a in apis if process_id(a.get("globalTid")) == target]
    by_thread = defaultdict(list)
    for index, api in enumerate(apis):
        by_thread[api["globalTid"]].append((api["start"], index))
    for points in by_thread.values():
        points.sort()

    def inside(event, prefix):
        points = by_thread[event["globalTid"]]
        lo = bisect_left(points, (event["start"],))
        hi = bisect_right(points, (event["end"], len(apis)))
        return [apis[i] for i in sorted(index for _, index in points[lo:hi]
                                        if apis[index]["label"].startswith(prefix)
                                        and apis[index]["end"] <= event["end"])]

    def activity(api):
        return [
            a for a in activities[api.get("correlationId")]
            if a.get("globalPid") is None or process_id(a["globalPid"]) == target]

    completed = {int(e["label"].split()[-1]) for e in unique_mark(events, "DT finish ")
                 if begin <= e["start"] < phase_end and process_id(e.get("globalTid")) == target}
    launches = defaultdict(list)
    devices = {}
    for event in unique_mark(events, "DT graph "):
        if not event.get("end") or not begin <= event["start"] < phase_end or process_id(event["globalTid"]) != target:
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
                                            end=max(x["end"] for x in gpu), gpu=gpu, copies=copies,
                                            device=device, context=gpu[0].get("contextId"),
                                            stream=gpu[0].get("streamId"), events=[]))

    copies = defaultdict(dict)
    for event in unique_mark(events, "DT card "):
        if not event.get("end") or not begin <= event["start"] < phase_end:
            continue
        window, stage, logical_card = map(int, event["label"].split()[2:])
        for api in inside(event, ("cudaStreamWaitEvent", "cuStreamWaitEvent")):
            for sync, producer in synchronization.get(api.get("correlationId"), []):
                for card in launches[window, stage]:
                    completion = producer["timestamp"]
                    if (card["card"] == logical_card and card["piece"] == 0
                            and card["context"] == sync.get("contextId")
                            and card["stream"] == sync.get("streamId")
                            and api["end"] <= card["enter"] and api["end"] < completion <= card["start"]):
                        card["events"].append(dict(queued_ns=api["end"], ready_ns=completion,
                                                   event_sync_id=sync["eventSyncId"]))
        for api in inside(event, ("cudaMemcpy", "cuMemcpy")):
            for copy in activity(api):
                if copy["activity"] == MEMCPY:
                    copies[window, stage][copy["start"], copy["deviceId"]] = copy

    mail = defaultdict(dict)
    starts = {(int(e["label"].split()[2]), int(e["label"].split()[3])): e["start"]
              for e in unique_mark(events, "DT mailbox ")}
    releasing = {tuple(map(int, e["label"].split()[2:])): e["start"]
                 for e in unique_mark(events, "DT releasing ")}
    for event in unique_mark(events, "DT reply "):
        stage, seq, layer, entries = map(int, event["label"].split()[2:])
        if (stage, seq) in starts and entries:
            mail[stage, seq // 64][layer] = {
                "seq": seq, "layer": layer, "entries": entries,
                "service_start_ns": starts[stage, seq], "publish_ns": event["start"],
                "release_begin_ns": releasing.get((stage, seq)),
            }

    def complete(launch):
        return {x["card"] for x in launch} in (set(range(4)), set(range(4, 8))) and all(
            len({x["piece"] for x in launch if x["card"] == card}) == len(launch) / 4
            for card in {x["card"] for x in launch})

    present = {w for w in completed if all(complete(launches[w, s]) for s in (0, 1))}
    if len(devices) != 8 or len(present) < 3:
        raise ValueError(f"{path.name}: insufficient complete joined windows ({len(present)})")
    missing = sorted(w for w in completed - present if min(present) < w < max(present))
    if missing:
        raise ValueError(f"{path.name}: missing graph correlations inside the capture: {missing}")
    busy = {s: intervals(x for x in all_activity
                         if devices.get(x.get("deviceId"), -4) // 4 == s
                         and (x.get("globalPid") is None or process_id(x["globalPid"]) == target))
            for s in (0, 1)}
    return case, present, launches, copies, mail, busy, apis, sync_records, traced_controls


def node_spans(stage, launch, peers, jobs):
    handoff = []
    expert = []
    ring = []
    # A pure handoff wait begins before the producer can publish if the
    # last sender hasn't even started. Sender end is an upper bound on readiness.
    sends = [x for card in peers for x in card["gpu"] if "k_pipe_send" in x["label"]]
    single_piece = all(card["piece"] == 0 for card in launch + peers)
    matched = single_piece and len(sends) == 4 and len({x["deviceId"] for x in sends}) == 4
    jobs_by_layer = {j["layer"]: j for j in jobs}
    for card in launch:
        waits = sorted((x for x in card["gpu"] if "k_tier_wait_add" in x["label"]),
                       key=lambda x: x["start"])
        # The pinned source emits exactly one wait-add per stage layer on each
        # card. Require all 20 on one ordered stream before using this mapping.
        layer_order = len(waits) == 20 and len({x.get("streamId") for x in waits}) == 1 and all(
            left["end"] <= right["start"] for left, right in zip(waits, waits[1:]))
        job_by_start = {x["start"]: jobs_by_layer.get(stage * 20 + i)
                        for i, x in enumerate(waits)} if layer_order and single_piece else {}
        for kernel in card["gpu"]:
            label = kernel["label"]
            start, end = kernel["start"], kernel["end"]
            if "k_pipe_wait" in label:
                producer_start = max((x["start"] for x in sends), default=None)
                producer_end = max((x["end"] for x in sends), default=None)
                confirmed = matched and producer_start <= end
                handoff.append({"start_ns": start, "end_ns": end, "card": card["card"],
                                "producer_end_ns": producer_end,
                                "confirmed_until_ns": max(start, producer_start) if confirmed else None})
            elif "k_tier_wait_add" in label:
                job = job_by_start.get(start)
                candidates = [j["layer"] for j in jobs if start < j["publish_ns"] <= end]
                release = job.get("release_begin_ns") if job else None
                confirmed = release is not None and start < release <= job["publish_ns"] <= end
                expert.append({"start_ns": start, "end_ns": end, "card": card["card"],
                               "candidate_layers": candidates, "job": job,
                               "confirmed_until_ns": release if confirmed else None})
            elif re.search(r"ring_detail::(?:pairs|sum|direct)\b", label):
                ring.append({"start_ns": start, "end_ns": end, "card": card["card"]})
    return handoff, expert, ring


def stage_rows(path, mode):
    case, present, launches, copies, mail, busy, apis, sync_records, traced_controls = read_trace(path, mode)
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
            handoff, expert, ring = node_spans(stage, launch, launches[window, 1 - stage], jobs)
            stream_edges = [ev for card in launch for ev in card["events"]]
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
                for edge in stream_edges:
                    endpoints.update(t for t in (edge["queued_ns"], edge["ready_ns"]) if prior < t < start)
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
                        # A stream edge only blocks the stage's first start when
                        # every card is still waiting and the dependency is known.
                        blocked = {c["card"] for c in launch if any(
                            e["queued_ns"] <= lo < e["ready_ns"] for e in c["events"])}
                        cause = "stream_dependency" if len(blocked) == 4 else "queued_unknown"
                    gap[cause] += hi - lo
            prior = max(end, prior or end)
            # Take the last-finishing card so a wait on multiple cards is only
            # charged once. Exposed time here is local to that card's graph.
            critical_card = max(launch, key=lambda card: card["end"])["card"]
            inside_graph = []
            for cause, matches in (("peer", handoff), ("expert", expert)):
                inside_graph.extend((x["start_ns"], x["confirmed_until_ns"], cause)
                                    for x in matches if x["card"] == critical_card
                                    and x["confirmed_until_ns"] is not None
                                    and x["confirmed_until_ns"] > x["start_ns"])
            charged_end = 0
            observed = defaultdict(int)
            for lo, hi, cause in sorted(inside_graph):
                observed[cause] += max(0, hi - max(lo, charged_end))
                charged_end = max(charged_end, hi)
            result.append(dict(case=case, mode=mode, window=window, stage=stage, rows=nrows, tag=tag,
                               submit_enter_ns=enter, submit_exit_ns=queued, start_ns=start, end_ns=end,
                               per_card=[{k: v for k, v in c.items() if k not in ("gpu", "copies")}
                                         for c in launch],
                               gap_ns=dict(gap),
                               first_missing_dependency=next(iter(gap), None),
                               peer_waits=handoff, expert_wait_candidates=expert,
                               ring_kernels=ring, cpu_jobs=jobs, copies=all_copies,
                               stream_edges=stream_edges, visible_wait_ns=dict(observed),
                               first_internal_dependency=min(inside_graph)[2] if inside_graph else None,
                               sync_records_available=len(sync_records), traced_controls=traced_controls))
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
    def stage_delay(index, sequence, i):
        prev = sequence[i - 1][5 + 2 * index]
        enter = sequence[i][8 + index]
        return max(0, enter - prev) if enter else 0
    for stage in range(2):
        comparable = [i for i in chosen if i > 0]
        if comparable and all(len(w[i]) == 10 for w in host_windows for i in comparable):
            before, captured, after = (mean(stage_delay(stage, w, i) for i in comparable)
                                       for w in host_windows)
            baseline = mean((before, after))
            changes[f"stage{stage}_late_pct"] = (
                (captured / baseline - 1) * 100 if baseline else (None if captured else 0.0))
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
            traced_controls = sorted({name for r in group for name in r["traced_controls"]
                                      if name in (f"before-{case}", f"after-{case}")})
            if traced_controls:
                overhead.update(status="not trustworthy", traced_controls=traced_controls)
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
                        / len(stages) / MS if mode == "node" and any(row[field] for row in stages) else None
                    )
                # The first complete window supplies the previous edge and contributes no gap.
                n = len(stages) - 1
                known = ("late_submit", "stream_dependency")
                unknown = sum(v for k, v in gaps.items() if k not in known) / n / MS
                confirmed = {cause: mean(r["visible_wait_ns"].get(cause, 0) for r in stages) / MS
                             for cause in ("peer", "expert")}
                per_window = {k: v / n / MS for k, v in gaps.items()}
                status = overhead["status"]
                decision = "undecided"
                if status == "within 10%":
                    if mode == "graph" and per_window.get("late_submit", 0) > LIMIT:
                        decision = "test win-glue-graph"
                    if mode == "node":
                        if confirmed["peer"] > LIMIT:
                            decision = "test PR #136 or share-words copy"
                        elif confirmed["expert"] > LIMIT:
                            decision = "test expert hints or placement"
                        elif (all(v is not None for v in bounds.values())
                              and max((*per_window.values(), *bounds.values()), default=0) <= LIMIT
                              and unknown <= LIMIT and all(r["sync_records_available"] for r in stages)):
                            decision = "stop here"
                result.append(dict(mode=mode, case=case, stage=stage, gap_windows=n,
                                   joined_windows=len(stages),
                                   stage_span_ms=mean(r["end_ns"] - r["start_ns"] for r in stages) / MS,
                                   status=status, inflation=overhead, ms_per_window=per_window,
                                   unknown_ms_per_window=unknown, node_upper_bounds_ms=bounds,
                                   node_confirmed_ms=confirmed if mode == "node" else None,
                                   explained_share=sum(gaps[k] for k in known) / sum(gaps.values())
                                   if sum(gaps.values()) else None, decision=decision))
    (directory / "evaluation.json").write_text(json.dumps({"errors": errors, "classes": result}, indent=2) + "\n")
    with (directory / "evaluation.md").open("w") as file:
        print("# DeepSeek trace results", file=file)
        print("\nTimes are milliseconds per window. Node bounds describe the mixed load only.", file=file)
        print("\n| Trace | Writers | Stage | Joined windows | Gap windows | Stage span | Late submit |"
              " Submit API | Stream | Unknown | Peer floor–ceiling | Expert floor–ceiling | Ring ceiling |"
              " Gap explained | Inflation | Decision |", file=file)
        print("|---" * 16 + "|", file=file)
        def fmt(value):
            return f"{value:.3f}" if value is not None else "—"
        for r in result:
            gap = r.get("ms_per_window", {})
            node = r.get("node_confirmed_ms") or {}
            bound = r.get("node_upper_bounds_ms", {})
            share = r.get("explained_share")
            values = [r["mode"], r["case"], r.get("stage", "—"), r.get("joined_windows", "—"),
                      r.get("gap_windows", "—"), fmt(r.get("stage_span_ms")),
                      *(fmt(gap.get(k)) for k in ("late_submit", "submit_api", "stream_dependency")),
                      fmt(r.get("unknown_ms_per_window")),
                      f"{fmt(node.get('peer'))}–{fmt(bound.get('peer_waits'))}" if node else "—",
                      f"{fmt(node.get('expert'))}–{fmt(bound.get('expert_wait_candidates'))}" if node else "—",
                      fmt(bound.get("ring_kernels")), f"{share:.1%}" if share is not None else "—",
                      r["status"], r.get("decision", "undecided")]
            print("| " + " | ".join(map(str, values)) + " |", file=file)
        for error in errors:
            print(f"\n- {error}", file=file)
    return not errors and all(r.get("gap_windows") for r in result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", type=Path)
    cli.add_argument("--require-complete", action="store_true")
    args = cli.parse_args()
    complete = report(args.directory)
    raise SystemExit(int(args.require_complete and not complete))
