# SPDX-License-Identifier: MIT
"""Join HTTP receipts with the parent's independently fenced native observations."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import monotonic_ns
from typing import Any

from cases import BASE, PLANS, encode, sha
from loopback import origin_url
from native import (
    CHECKPOINT,
    RECOVERY_PEER_FIELDS,
    Collection,
    MissingEvidence,
    integer,
    recovery_identity,
    require,
    valid_recovery_netns,
)
from sse import replay, seconds


def read(path):
    return json.loads(path.read_bytes())


def prefix(left, right):
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right))


def need(condition, message):
    if not condition:
        raise ValueError(message)


def validated_plan(run):
    plan = read(run / "plan.json")
    groups = PLANS[plan["scenario"]]
    need(plan["front_source"] == BASE and len(plan["groups"]) == len(groups), "wrong frozen plan")
    for group, (items, calls) in enumerate(zip(plan["groups"], groups, strict=True)):
        for index, (item, call) in enumerate(zip(items, calls, strict=True)):
            path = f"g{group:02d}-l{index}"
            body = encode(call.body(plan["model"]))
            need(
                (
                    item["path"],
                    item["index"],
                    item["model"],
                    item["name"],
                    item["task"],
                    item["cap"],
                    item["marker"],
                    item["disconnect"],
                    item["nonce"],
                    item["checkpoint_writes"],
                )
                == (
                    path,
                    index,
                    plan["model"],
                    call.name,
                    call.task,
                    call.cap,
                    call.marker,
                    call.disconnect,
                    call.nonce,
                    call.checkpoint,
                )
                and item["body_sha256"] == sha(body)
                and item["prompt_sha256"] == sha(encode(call.messages))
                and (run / path / "request.json").read_bytes() == body,
                f"frozen plan/request mismatch at {path}",
            )
    return plan


def load_collection(receipt, native, oracle):
    if None in (receipt, native, oracle):
        return None, "parent collection receipt, sidecar and sealed oracle are required"
    try:
        return Collection(receipt, native, oracle), None
    except (OSError, KeyError, TypeError, ValueError) as error:
        return None, f"collection unavailable: {error}"


def verify_row(run, plan, item, collection, reason):
    path = run / item["path"]
    result: dict[str, Any] = {}
    checked: dict[str, Any] = {
        "path": item["path"],
        "body_sha256": item["body_sha256"],
        "native_status": "UNVERIFIED",
        "native_decode_tps": None,
        "frontend_reported_tps": None,
        "client_maya_formula_tps": None,
    }
    try:
        result = read(path / "result.json")
        checked.update(id=result["id"], started_ns=result["started_ns"])
        visible, reasoning = replay(path, item, result)
    except (OSError, KeyError, TypeError, ValueError) as error:
        checked.update(status="FAIL" if result else "UNVERIFIED", reason=f"HTTP capture unavailable: {error}")
        return checked
    checks = {
        "http": result["status"] == ("client-disconnected" if item["disconnect"] else "complete"),
        "marker_exact": None
        if item["marker"] is None
        else visible == item["marker"].encode() and not reasoning,
    }
    checked.update(
        checks=checks,
        frontend_reported_tps=(result["frontend_timings"] or {}).get("predicted_per_second"),
        client_maya_formula_tps=result.get("maya_formula_tps"),
        native_reason=reason,
        client_first_visible_ns=result["first_visible_ns"],
        client_last_visible_ns=result["last_visible_ns"],
        client_done_ns=result["done_ns"],
    )
    if collection is not None:
        try:
            native = collection.match(run, plan, item, result, visible, reasoning)
            scenario = plan["scenario"]
            if scenario in ("cache-cold", "cache-seed", "cancel") or scenario.endswith(
                ("-cold", "-warm", "-after-cancel")
            ):
                collection.fresh(scenario, result["id"], result["started_ns"])
            if scenario.endswith("-after-cancel"):
                lease = collection.recovery_lease()
                require(
                    plan.get("recovery", {}).get("mode") == "leased"
                    and recovery_identity(plan["lease"]) == lease
                    and plan["http_origin"] == lease["http_origin"]
                    and all(result["http_peer"].get(key) == lease[key] for key in RECOVERY_PEER_FIELDS)
                    and valid_recovery_netns(result["http_peer"].get("network_namespace")),
                    "after-cancel capture lacks an observed leased POST peer binding",
                )
            checked.update(
                native_status="PASS",
                native=native,
                native_decode_tps=native["native_decode_tps"],
                native_generation_modes=[
                    "GEN"
                    if leg["op"] == "GEN"
                    else "BGEN+BADM+BDONE"
                    if leg["batch_admission"] is not None
                    else "BGEN admission only"
                    for leg in native["generations"]
                ],
            )
        except (OSError, MissingEvidence, KeyError, TypeError, IndexError) as error:
            checked["native_reason"] = f"required observed evidence unavailable: {error}"
        except ValueError as error:
            checked.update(native_status="FAIL", native_reason=str(error))
    checked["status"] = "FAIL" if False in checks.values() else checked["native_status"]
    return checked


def active_recovery_lease(path, origin, model, context, deadline_ns):
    receipt = read(path)
    lease = recovery_identity(receipt["lease"])
    now = monotonic_ns()
    require(
        receipt["schema"] == 2
        and receipt["status"] == "active"
        and all(integer(receipt[key]) for key in ("valid_from_ns", "valid_until_ns"))
        and lease["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        and receipt["valid_from_ns"] <= now < deadline_ns <= receipt["valid_until_ns"]
        and (lease["model"], lease["context"]) == (model, context),
        "current parent lease is inactive or mismatched",
    )
    require(lease["http_origin"] == origin_url(origin), "POST origin differs from the active lease origin")
    return lease, receipt


def cancel_frontier(row):
    return {
        "phase": "cancel",
        "http_id": row["id"],
        "fence_ref": row["native"]["fence_ref"],
        "fence_ns": row["native"]["fence_ns"],
    }


def phase_at_origin(run, phase, lease):
    plan = validated_plan(run)
    require(
        plan["scenario"] == phase and plan.get("http_origin") == lease["http_origin"],
        f"{phase} capture differs from the leased HTTP origin or phase",
    )
    return plan


def verified_cancel(
    seed_run,
    repeat_run,
    cancel_run,
    native_path,
    oracle_path,
    receipt_path,
    lease_path,
    origin,
    model,
    context,
    deadline_ns,
):
    require(
        all((seed_run, repeat_run, cancel_run, native_path, oracle_path, receipt_path, lease_path)),
        "leased recovery requires seed, repeat, cancel, native, oracle, collection and active lease receipts",
    )
    lease, active = active_recovery_lease(lease_path, origin, model, context, deadline_ns)
    collection, error = load_collection(receipt_path, native_path, oracle_path)
    require(collection is not None, error)
    assert collection is not None
    require(
        collection.recovery_lease() == lease and collection.receipt["collected_ns"] <= monotonic_ns(),
        "cancel receipt is from another lease or a future collection",
    )
    require(
        set(collection.receipt["captures"]) == {"cache-seed", "cache-repeat", "cancel"},
        "active cancel phase requires a collection of seed, repeat and cancel only",
    )
    for run, phase in ((seed_run, "cache-seed"), (repeat_run, "cache-repeat"), (cancel_run, "cancel")):
        phase_at_origin(run, phase, lease)
    seed = prior_pass(seed_run, "cache-seed", collection)
    repeat = prior_pass(repeat_run, "cache-repeat", collection, seed_run=seed_run)
    require(
        seed is not None and repeat is not None,
        "passing seed and repeat receipts with ordered fences required",
    )
    assert seed is not None and repeat is not None
    require(active["valid_from_ns"] <= seed["started_ns"], "seed phase predates the current active lease")
    plan = validated_plan(cancel_run)
    row = verify_row(cancel_run, plan, plan["groups"][0][0], collection, None)
    require(
        row["status"] == "PASS",
        f"prior cancel proof {row['status']}: {row.get('native_reason') or row.get('reason')}",
    )
    require(repeat["native"]["fence_ns"] <= row["started_ns"], "cancel predates the repeat fence")
    frontier = cancel_frontier(row)
    require(frontier == active.get("last_drained"), "cancel fence is not the current lease phase")
    require(
        {seed["id"], repeat["id"], row["id"]} == collection.sidecar["requests"].keys(),
        "collection contains owners outside the seed, repeat and cancel sequence",
    )
    return lease, frontier


def prior_pass(run, scenario, collection, **kwargs):
    if collection is None or run is None:
        return None
    verdict = probe(run, collection=collection, **kwargs)
    if verdict["scenario"] == scenario and verdict["status"] == "PASS":
        return verdict["requests"][0]
    return None


def same_checkpoint(created, reused):
    return (created["checkpoint_id"], created["position"], created["origin"]) == (
        reused["checkpoint_id"],
        reused["position"],
        reused["origin"],
    ) and created["monotonic_ns"] <= reused["monotonic_ns"]


def probe_checks(scenario, row, seed, repeat, cancelled):
    native = row["native"]
    checks = row["checks"]
    if scenario == "cache-seed":
        checks["zero_reuse"] = native["cached_tokens"] == 0
        creation = native["creation"]
        if creation is None:
            return "observed seed checkpoint creation missing"
        checks["seed_checkpoint_position"] = creation["position"] == CHECKPOINT
    elif scenario == "cache-repeat":
        if seed is None:
            return "passing fresh seed receipt and checkpoint creation required"
        created = seed["native"]["creation"]
        reused = native["checkpoint"]
        checks["exact_checkpoint_reuse"] = (
            native["cached_tokens"] == CHECKPOINT
            and reused is not None
            and same_checkpoint(created, reused)
            and reused["reuse_kind"] in ("live-checkpoint", "parked-checkpoint")
            and created["origin"][0] == seed["id"]
            and seed["body_sha256"] == row["body_sha256"]
            and seed["native"]["input_ids"] == native["input_ids"]
            and seed["native"]["fence_ns"] <= row["started_ns"]
        )
    elif scenario == "cache-cold" or scenario.endswith("-cold"):
        checks["zero_reuse"] = native["cached_tokens"] == 0
    elif scenario.endswith(("-warm", "-after-cancel")):
        if seed is None or repeat is None:
            return "passing seed and repeat receipts required"
        after_cancel = scenario.endswith("-after-cancel")
        if after_cancel and cancelled is None:
            return "passing owner-bound cancellation receipt required"
        previous = cancelled if after_cancel else repeat
        if after_cancel:
            checks["cancel_order"] = repeat["native"]["fence_ns"] <= previous["started_ns"]
        checks["prior_fence"] = previous["native"]["fence_ns"] <= row["started_ns"]
        row["shared_input_tokens_with_repeat"] = prefix(native["input_ids"], repeat["native"]["input_ids"])
        reused = native["checkpoint"]
        if reused is not None:
            # A positive warm read is admissible only when the observed source really supplies that prefix.
            sources = {entry["id"]: entry["native"] for entry in (seed, repeat, cancelled) if entry}
            origin = sources.get(reused["origin"][0])
            if origin is None:
                return "warm reuse source owner is absent from the observed arm"
            bound = tuple(reused["origin"])
            created = origin["creation"]
            checks["warm_reuse_source"] = (
                any(tuple(leg["owner"]) == bound for leg in origin["generations"])
                and reused["position"]
                <= prefix(native["input_ids"], origin["input_ids"] + origin["target_ids"])
                and (
                    (created is not None and same_checkpoint(created, reused))
                    or (
                        reused.get("reuse_kind") == "live-prefix"
                        and origin["fence_ns"] <= reused["monotonic_ns"]
                    )
                )
            )
    return None


def native_metrics(rows):
    if not rows or any(row["native_decode_tps"] is None for row in rows):
        return {"status": "UNAVAILABLE"}
    values = [row["native_decode_tps"] for row in rows]
    observed = [row["native"] for row in rows]
    span = seconds(
        max(row["last_target_ns"] for row in observed), min(row["first_target_ns"] for row in observed)
    )
    return {
        "status": "OBSERVED",
        "native_target_count": sum(row["observed_target_count"] for row in observed),
        "native_common_target_span_s": span,
        "native_common_span_decode_tps": sum(row["observed_target_count"] - 1 for row in observed) / span,
        "native_mean_per_stream_decode_tps": mean(values),
        "native_jain_decode_fairness": sum(values) ** 2 / (len(values) * sum(value**2 for value in values)),
    }


def batch_window(collection, rows):
    if collection is None or any(row["native_status"] != "PASS" for row in rows):
        return None
    ipc_clock = sorted(
        (frame["range"][0], frame["monotonic_ns"])
        for frame in collection.events.values()
        if frame.get("source") == "ipc"
    )
    clock_inversions = [
        (left_offset, right_offset)
        for (left_offset, left_ns), (right_offset, right_ns) in zip(ipc_clock, ipc_clock[1:])
        if left_ns > right_ns
    ]
    for ref in collection.sidecar.get("batch_windows", []):
        try:
            event = collection.get(ref, "batch-window")
            raw = json.loads(collection.raw(event, "batch"))
            tick = event["monotonic_ns"]
            observed = raw["owners"]
            if raw["monotonic_ns"] != tick or raw["epoch"] != collection.lease["epoch"]:
                continue
            active = {
                tuple(leg["owner"]): leg
                for row in rows
                for leg in row["native"]["generations"]
                if leg["op"] == "BGEN"
                and leg["batch_admission"] is not None
                and leg["batch_rounds"] > 0
                and leg["terminal"]["kind"] == "batch-done"
                and leg["batch_admission"]["monotonic_ns"] < tick < leg["terminal"]["monotonic_ns"]
            }
            if (
                len(observed) != len(rows)
                or len({part[0] for part in observed}) != len(rows)
                or len({part[3] for part in observed}) != len(rows)
            ):
                continue
            participants = [active[tuple(part)] for part in observed]
            first_target = min(collection.events[leg["target_refs"][0]]["range"][0] for leg in participants)
            first_done = min(leg["terminal"]["range"][0] for leg in participants)
            last_done = max(leg["terminal"]["range"][0] for leg in participants)
            # Shared decode needs an interval in the raw IPC sequence as well as on the clock.
            if max(leg["batch_admission"]["range"][0] for leg in participants) >= first_done:
                continue
            if any(first_target <= left and right <= last_done for left, right in clock_inversions):
                continue
            return {"ref": ref, "monotonic_ns": tick, "owners": observed}
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    return None


def probe(
    run, *, collection=None, reason=None, seed_run=None, repeat_run=None, cancel_run=None
) -> dict[str, Any]:
    plan = validated_plan(run)
    scenario = plan["scenario"]

    warm = scenario.endswith(("-warm", "-after-cancel"))
    seed = prior_pass(seed_run, "cache-seed", collection) if warm or scenario == "cache-repeat" else None
    repeat = prior_pass(repeat_run, "cache-repeat", collection, seed_run=seed_run) if warm and seed else None
    cancelled = prior_pass(cancel_run, "cancel", collection) if scenario.endswith("-after-cancel") else None
    if cancelled is not None:
        try:
            lease = collection.recovery_lease()
            for prior, phase in (
                (seed_run, "cache-seed"),
                (repeat_run, "cache-repeat"),
                (cancel_run, "cancel"),
            ):
                require(prior is not None, f"missing {phase} capture for leased recovery")
                phase_at_origin(prior, phase, lease)
            require(
                plan["recovery"]["cancel_fence"] == cancel_frontier(cancelled),
                "recovery plan refers to a different cancel fence",
            )
        except (MissingEvidence, KeyError, TypeError, ValueError, OSError):
            cancelled = None
    groups = []
    checked = []
    batch = None
    for items in plan["groups"]:
        rows = [verify_row(run, plan, item, collection, reason) for item in items]
        for row in rows:
            if row["native_status"] == "PASS":
                why = probe_checks(scenario, row, seed, repeat, cancelled)
                if False in row["checks"].values():
                    row["status"] = "FAIL"
                elif why:
                    row.update(status="UNVERIFIED", reason=why)
        groups.append(native_metrics(rows))
        checked.extend(rows)
        if len(items) > 1:
            batch = batch_window(collection, rows)
    states = {row["status"] for row in checked}
    if scenario in ("lanes-2", "lanes-4", "lanes-6") and batch is None:
        states.add("UNVERIFIED")
    status = "FAIL" if "FAIL" in states else "UNVERIFIED" if "UNVERIFIED" in states else "PASS"
    return {
        "scenario": scenario,
        "status": status,
        "requests": checked,
        "native_batch_window": batch,
        "native_group_metrics": groups,
        "context": plan["context"],
        "lease": collection.lease if collection else None,
    }


def compare(baseline, candidate):
    """Report a same-request first mismatch. The parent supplies any teacher-forced measurements."""
    (reference,) = baseline["requests"]
    comparisons = []
    for row in candidate["requests"]:
        need(
            reference.get("body_sha256") and reference["body_sha256"] == row.get("body_sha256"),
            "comparison requires byte-identical frozen requests with the same cap",
        )
        if reference.get("native_status") != "PASS" or row.get("native_status") != "PASS":
            comparisons.append({"path": row["path"], "status": "UNVERIFIED"})
            continue
        left, right = reference["native"]["target_ids"], row["native"]["target_ids"]
        n = prefix(left, right)
        comparison = {
            "path": row["path"],
            "status": "AGREE" if left == right else "DIVERGE",
            "common_target_ids": left[:n],
            "baseline_next_id": left[n] if n < len(left) else None,
            "candidate_next_id": right[n] if n < len(right) else None,
        }
        if left != right:
            comparison["teacher_forcing"] = {
                "prefix_ids": left[:n],
                "retain": ["top_two_ids", "top_two_logits", "logit_margin", "residency"],
                "required_token_logits": [201, 24791]
                if candidate["scenario"].startswith(("marker-", "ledger-"))
                else sorted(set(left[n : n + 1] + right[n : n + 1])),
            }
        comparisons.append(comparison)
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    for flag in ("receipt", "native", "oracle", "seed-run", "repeat-run", "cancel-run"):
        parser.add_argument(f"--{flag}", type=Path)
    parser.add_argument("--baseline-verdict", type=Path, help="prior single-request evidence.py JSON")
    args = parser.parse_args()
    collection, reason = load_collection(args.receipt, args.native, args.oracle)
    verdict = probe(
        args.run,
        collection=collection,
        reason=reason,
        seed_run=args.seed_run,
        repeat_run=args.repeat_run,
        cancel_run=args.cancel_run,
    )
    if args.baseline_verdict:
        verdict["comparison"] = compare(read(args.baseline_verdict), verdict)
    print(encode(verdict).decode("ascii"))
    return {"PASS": 0, "FAIL": 1, "UNVERIFIED": 2}[verdict["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
