# SPDX-License-Identifier: MIT
"""Join HTTP receipts with the parent's independently fenced native observations."""

import argparse
import json
from pathlib import Path
from typing import Any

from cases import BASE, DS41_EOS, PLANS, USER, encode, sha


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


def integer(value):
    return type(value) is int and value >= 0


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


def matched_row(directory, item, native, oracle) -> tuple[str, dict[str, Any]]:
    result = read(directory / "result.json")
    rid = result["id"]
    row = native.get("requests", {}).get(rid)
    if row is None:
        return "UNVERIFIED", {"reason": "parent native request row missing"}
    try:
        need(
            native["schema"] == 1 and isinstance(native["model_epoch"], str) and native["model_epoch"],
            "missing parent Model epoch",
        )
        need(oracle["base"] == BASE, "wrong tokenizer oracle pin")
        for field in (
            "physical_slot",
            "generation",
            "cached_tokens",
            "first_target_ns",
            "done_ns",
            "fence_ns",
        ):
            need(integer(row[field]), f"invalid {field}")
        need(
            row["first_target_ns"] <= row["done_ns"] <= row["fence_ns"],
            "native timestamp order",
        )
        need(
            row["first_target_ns"] >= result["started_ns"],
            "native generation predates the HTTP request",
        )
        need(
            isinstance(row["ipc_range"], list)
            and len(row["ipc_range"]) == 2
            and all(integer(x) for x in row["ipc_range"])
            and row["ipc_range"][0] < row["ipc_range"][1],
            "native IPC range missing",
        )
        need(
            row["input_ids"] == oracle["input_ids"][item["prompt_sha256"]],
            "native prompt differs from oracle",
        )
        tokens = row["target_ids"]
        need(
            isinstance(tokens, list) and 0 < len(tokens) <= item["cap"] and all(integer(t) for t in tokens),
            "invalid native target IDs",
        )
        need(
            row["cached_tokens"] <= len(row["input_ids"]),
            "native cache count exceeds input",
        )
        cp = row["checkpoint"]
        if row["cached_tokens"] == 0:
            need(cp is None, "unexpected checkpoint claimed with zero reuse")
        else:
            need(
                cp["position"] == row["cached_tokens"]
                and integer(cp["physical_slot"])
                and integer(cp["generation"])
                and cp["request_id"]
                and cp["kind"] in {"live-checkpoint", "parked-checkpoint", "live-prefix"},
                "missing checkpoint provenance",
            )
        if item["disconnect"]:
            need(
                result["status"] == "client-disconnected"
                and row["finish"] == "cancel"
                and len(tokens) == 5
                and result["disconnect_ns"] <= row["stop_sent_ns"] <= row["done_ns"],
                "disconnect did not produce fenced STOP/DONE cancel with exactly five native tokens",
            )
        else:
            usage = result["usage"]
            need(
                result["status"] in ("complete", "length")
                and len(tokens) == usage["completion_tokens"]
                and len(row["input_ids"]) == usage["prompt_tokens"]
                and row["cached_tokens"] == result["cached_tokens"]
                and row["finish"] == result["finish_reason"],
                "native DONE disagrees with HTTP usage or finish",
            )
            need(
                (tokens[-1] == DS41_EOS) == (row["finish"] == "stop"),
                "unexpected DS41 EOS/finish pairing",
            )
            for channel in ("visible", "reasoning"):
                need(
                    row[f"decoded_{channel}_sha256"] == sha((directory / f"{channel}.txt").read_bytes()),
                    f"native {channel} decode differs from HTTP",
                )
            if result["first_visible_ns"] is not None:
                need(
                    row["first_target_ns"]
                    <= row["first_visible_ns"]
                    <= row["last_visible_ns"]
                    <= row["done_ns"],
                    "native visible timestamp order",
                )
    except (KeyError, TypeError) as error:
        return "UNVERIFIED", {
            "reason": f"missing or malformed parent evidence: {error}",
            "native": row,
        }
    except ValueError as error:
        return "FAIL", {"reason": str(error), "native": row}
    return "PASS", {"native": row, "model_epoch": native["model_epoch"]}


def verified_cancel(run, native_path, oracle_path, model):
    need(
        all((run, native_path, oracle_path)),
        "after-cancel requires --cancel-run, --native and --oracle",
    )
    plan = validated_plan(run)
    need(
        plan["scenario"] == "cancel" and plan["model"] == model,
        "wrong prior cancel plan or Model",
    )
    item = plan["groups"][0][0]
    status, detail = matched_row(run / item["path"], item, read(native_path), read(oracle_path))
    need(status == "PASS", f"prior cancel proof {status}: {detail.get('reason')}")
    from time import monotonic_ns

    need(detail["native"]["fence_ns"] <= monotonic_ns(), "cancel fence is in the future")


def probe(
    run, *, native=None, oracle=None, seed_run=None, repeat_run=None, cancel_run=None
) -> dict[str, Any]:
    plan = validated_plan(run)
    scenario = plan["scenario"]
    checked = []
    gate = None
    if scenario in ("cache-repeat",) or scenario.endswith(("-warm", "-after-cancel")):
        if seed_run is not None and native is not None and oracle is not None:
            seed = probe(seed_run, native=native, oracle=oracle)
            if seed["scenario"] == "cache-seed" and seed["status"] == "PASS":
                gate = seed["requests"][0]
    warm = None
    if scenario.endswith(("-warm", "-after-cancel")) and gate is not None and repeat_run is not None:
        repeated = probe(repeat_run, native=native, oracle=oracle, seed_run=seed_run)
        if repeated["scenario"] == "cache-repeat" and repeated["status"] == "PASS":
            warm = repeated["requests"][0]
    for items in plan["groups"]:
        for item in items:
            path = run / item["path"]
            if not (path / "result.json").is_file():
                checked.append(
                    {
                        "path": item["path"],
                        "status": "UNVERIFIED",
                        "reason": "missing HTTP result",
                    }
                )
                continue
            result = read(path / "result.json")
            visible = (path / "visible.txt").read_text(encoding="utf-8")
            reasoning = (path / "reasoning.txt").read_text(encoding="utf-8")
            detail: dict[str, Any]
            status, detail = (
                "UNVERIFIED",
                {"reason": "parent tape or pinned oracle absent"},
            )
            if native is not None and oracle is not None:
                status, detail = matched_row(path, item, native, oracle)
            marker = item["marker"]
            marker_ok = (
                None
                if marker is None
                else visible == marker and reasoning == "" and result["status"] == "complete"
            )
            checks = {
                "http": result["status"] == ("client-disconnected" if item["disconnect"] else "complete"),
                "marker_exact": marker_ok,
            }
            if status == "PASS":
                row = detail["native"]
                if scenario == "cache-repeat":
                    if gate is None:
                        status, detail["reason"] = (
                            "UNVERIFIED",
                            "passing seed receipt required",
                        )
                    else:
                        seed_row = gate["native"]
                        cp = row["checkpoint"] or {}
                        position = oracle["cache_checkpoint_position"]
                        checks["cache_provenance"] = (
                            len(row["input_ids"]) > position > 1024
                            and row["cached_tokens"] == position
                            and row["input_ids"][position] == USER
                            and prefix(row["input_ids"], seed_row["input_ids"]) == len(row["input_ids"])
                            and item["body_sha256"] == gate["body_sha256"]
                            and cp.get("request_id") == gate["id"]
                            and cp.get("generation") == seed_row["generation"]
                            and cp.get("physical_slot") == seed_row["physical_slot"]
                            and cp.get("kind") in ("live-checkpoint", "parked-checkpoint")
                            and seed_row["fence_ns"] <= result["started_ns"]
                        )
                elif scenario in ("cache-cold", "cache-seed") or scenario.endswith("-cold"):
                    checks["zero_reuse"] = row["cached_tokens"] == 0
                elif scenario.endswith(("-warm", "-after-cancel")):
                    if warm is None:
                        status, detail["reason"] = (
                            "UNVERIFIED",
                            "passing seed and repeat receipts required",
                        )
                    else:
                        previous = warm
                        if scenario.endswith("-after-cancel"):
                            if cancel_run is None:
                                status, detail["reason"] = (
                                    "UNVERIFIED",
                                    "cancel receipt required",
                                )
                            else:
                                cancellation = probe(cancel_run, native=native, oracle=oracle)
                                need(
                                    cancellation["scenario"] == "cancel",
                                    "wrong cancel receipt",
                                )
                                previous = cancellation["requests"][0]
                                if cancellation["status"] != "PASS":
                                    status, detail["reason"] = (
                                        cancellation["status"],
                                        "cancel proof failed",
                                    )
                                else:
                                    checks["cancel_order"] = (
                                        warm["native"]["fence_ns"] <= previous["started_ns"]
                                    )
                        if status == "PASS":
                            shared = prefix(row["input_ids"], warm["native"]["input_ids"])
                            detail["shared_input_tokens_with_repeat"] = shared
                            checks["warm_cache"] = (
                                shared < oracle["cache_checkpoint_position"]
                                and row["cached_tokens"] == 0
                                and previous["native"]["fence_ns"] <= result["started_ns"]
                            )
            final = "FAIL" if any(value is False for value in checks.values()) else status
            checked.append(
                {
                    "path": item["path"],
                    "id": result["id"],
                    "status": final,
                    "native_status": status,
                    "started_ns": result.get("started_ns"),
                    "body_sha256": item["body_sha256"],
                    "checks": checks,
                    **detail,
                }
            )
    states = {item["status"] for item in checked}
    batch = None
    if scenario in ("lanes-2", "lanes-4", "lanes-6"):
        expected = {row.get("id") for row in checked}
        windows = native.get("batch_windows", []) if native else []
        # The parent records owner IDs actually participating in the same native decode window.
        batch = next(
            (
                window
                for window in windows
                if integer(window.get("monotonic_ns"))
                and set(window.get("request_ids", [])) == expected
                and len(expected) == len(checked)
                and all(
                    row.get("native_status") == "PASS"
                    and row["started_ns"] <= window["monotonic_ns"] <= row["native"]["done_ns"]
                    for row in checked
                )
                and len({row["native"]["physical_slot"] for row in checked}) == len(checked)
            ),
            None,
        )
        if batch is None:
            states.add("UNVERIFIED")
    status = "FAIL" if "FAIL" in states else "UNVERIFIED" if "UNVERIFIED" in states else "PASS"
    return {"scenario": scenario, "status": status, "requests": checked, "native_batch_window": batch}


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
    for flag in ("native", "oracle", "seed-run", "repeat-run", "cancel-run"):
        parser.add_argument(f"--{flag}", type=Path)
    parser.add_argument("--baseline-verdict", type=Path, help="prior single-request evidence.py JSON")
    args = parser.parse_args()
    verdict = probe(
        args.run,
        native=read(args.native) if args.native else None,
        oracle=read(args.oracle) if args.oracle else None,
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
