# SPDX-License-Identifier: MIT
"""Bounded capture from a private, already loaded SFNX HTTP frontend."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
import http.client
import json
import os
from pathlib import Path
import socket
from statistics import mean
import threading
import time

from cases import BASE, BUDGET_S, PLANS, encode, sha
from loopback import endpoint as endpoint, origin_url, verify_peer
from native import RECOVERY_PEER_FIELDS
from sse import Stream, capture, decode_rate, seconds


def save(path, value):
    with path.with_suffix(path.suffix + ".tmp").open("xb") as out:
        out.write(encode(value) + b"\n")
    path.with_suffix(path.suffix + ".tmp").replace(path)


def remaining(deadline_ns):
    left = seconds(deadline_ns, time.monotonic_ns())
    if left <= 0:
        raise TimeoutError("absolute deadline elapsed")
    return left


@contextmanager
def exchange(origin: tuple[str, int], path, deadline_ns, body=None, authorize=None):
    connection = http.client.HTTPConnection(*origin, timeout=remaining(deadline_ns))
    try:
        connection.connect()
        sock = connection.sock
        assert sock is not None
        # The duplicate remains valid if http.client gives the response ownership of the original socket.
        with sock.dup() as watchdog_socket:

            def abort():
                with suppress(OSError):
                    watchdog_socket.shutdown(socket.SHUT_RDWR)

            timer = threading.Timer(remaining(deadline_ns), abort)
            timer.daemon = True
            timer.start()
            try:
                headers = {"Connection": "close"}
                if body is not None:
                    headers["Content-Type"] = "application/json"
                    headers["Accept"] = "text/event-stream"
                if authorize is not None:
                    authorize(sock, deadline_ns)
                connection.request("GET" if body is None else "POST", path, body, headers)
                with connection.getresponse() as response:
                    yield response, abort
                remaining(deadline_ns)
            except (OSError, http.client.HTTPException):
                remaining(deadline_ns)
                raise
            finally:
                timer.cancel()
                timer.join()
    finally:
        connection.close()


def preflight(origin, model, context, out, deadline_ns):
    for route, filename in (("/health", "health.json"), ("/v1/models", "models.json")):
        with exchange(origin, route, min(deadline_ns, time.monotonic_ns() + 5_000_000_000)) as (response, _):
            raw = response.read(64 * 1024 + 1)
            (out / filename).write_bytes(raw)
            if response.status != 200 or len(raw) > 64 * 1024:
                raise ValueError(f"{route} HTTP {response.status} or body budget exceeded")
            info = json.loads(raw)
            if route == "/health":
                if (
                    info.get("service"),
                    info.get("status"),
                    info.get("loaded"),
                    info.get("model"),
                    info.get("max_context"),
                ) != ("sfnx", "ok", True, model, context):
                    raise ValueError("private SFNX health, Model ID or context differs from the caller's pin")
            else:
                models = info["data"]
                if (
                    len(models) != 1
                    or models[0]["id"] != model
                    or models[0]["meta"] != {"n_ctx": context, "thinking_off": True}
                ):
                    raise ValueError("loaded Model/context or thinking support differs from the caller's pin")


def request(origin, call, item, directory, deadline_ns, ready, authorize=None):
    stream = Stream(item["model"], call.cap)
    result = stream.result
    result.update(index=item["index"], status="request-error", native_status="UNVERIFIED")
    try:
        with (
            (directory / "response.sse").open("xb") as raw,
            (directory / "lines.tsv").open("x", encoding="ascii", buffering=1) as ticks,
        ):
            ready.wait(timeout=min(5, remaining(deadline_ns)))
            result["started_ns"] = time.monotonic_ns()
            body = (directory / "request.json").read_bytes()

            def bind(sock, cutoff):
                result["http_peer"] = authorize(sock, cutoff)

            with exchange(origin, "/v1/chat/completions", deadline_ns, body, bind if authorize else None) as (
                response,
                disconnect,
            ):
                result.update(
                    headers_ns=time.monotonic_ns(),
                    http_status=response.status,
                    headers=list(response.getheaders()),
                )
                if response.status != 200 or response.headers.get_content_type() != "text/event-stream":
                    raw.write(response.read(64 * 1024))
                    raise ValueError("expected HTTP 200 text/event-stream")
                status = capture(response, raw, ticks, stream, deadline_ns, call.disconnect)
                if status == "client-disconnected":
                    result["disconnect_ns"] = time.monotonic_ns()
                    disconnect()
            result["status"] = status
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        http.client.HTTPException,
        threading.BrokenBarrierError,
    ) as error:
        result["error"] = f"{type(error).__name__}: {error}"[:1024]
    finally:
        result["ended_ns"] = time.monotonic_ns()
        if result.get("started_ns") is not None:
            result["wall_s"] = seconds(result["ended_ns"], result["started_ns"])
            if result["first_visible_ns"] is not None:
                result["ttft_visible_s"] = seconds(result["first_visible_ns"], result["started_ns"])
        if result["status"] in ("complete", "length"):
            result["maya_formula_tps"] = decode_rate(
                result["usage"]["completion_tokens"],
                result["first_visible_ns"],
                result["last_visible_ns"],
            )
        (directory / "visible.txt").write_text("".join(stream.visible), encoding="utf-8")
        (directory / "reasoning.txt").write_text("".join(stream.reasoning), encoding="utf-8")
        save(directory / "result.json", result)
    return result


def summarize(results):
    if any(row["status"] not in ("complete", "length") for row in results):
        return None
    rates = [row["maya_formula_tps"] for row in results]
    tokens = sum(row["usage"]["completion_tokens"] for row in results)
    wall = seconds(
        max(row["done_ns"] for row in results),
        min(row["started_ns"] for row in results),
    )
    summary = {
        "lanes": len(results),
        "completion_tokens": tokens,
        "common_wall_s": wall,
        "common_wall_completion_tps": tokens / wall,
    }
    if all(row["first_visible_ns"] is not None for row in results):
        span = seconds(
            max(row["last_visible_ns"] for row in results),
            min(row["first_visible_ns"] for row in results),
        )
        if span > 0:
            summary.update(
                common_visible_span_s=span, common_visible_span_decode_tps=(tokens - len(results)) / span
            )
    if all(rate is not None and rate > 0 for rate in rates):
        summary.update(
            mean_per_stream_tps=mean(rates),
            jain_per_stream_decode_fairness=sum(rates) ** 2 / (len(rates) * sum(r * r for r in rates)),
        )
    return summary


def freeze(out, model, scenario, context=None, deadline_ns=None, lease=None, http_origin=None, recovery=None):
    out.mkdir(mode=0o700)
    plan = {
        "scenario": scenario,
        "front_source": BASE,
        "model": model,
        "context": context,
        "deadline_monotonic_ns": deadline_ns,
        "case_budget_s": BUDGET_S[scenario],
        "groups": [],
    }
    if lease is not None:
        plan["lease"] = lease
    if http_origin is not None:
        plan["http_origin"] = http_origin
    if recovery is not None:
        plan["recovery"] = recovery
    for group, calls in enumerate(PLANS[scenario]):
        items = []
        for lane, call in enumerate(calls):
            item = dict(
                index=lane,
                name=call.name,
                model=model,
                task=call.task,
                nonce=call.nonce,
                cap=call.cap,
                marker=call.marker,
                disconnect=call.disconnect,
                checkpoint_writes=call.checkpoint,
                prompt_sha256=sha(encode(call.messages)),
                path=f"g{group:02d}-l{lane}",
            )
            directory = out / item["path"]
            directory.mkdir()
            body = encode(call.body(model))
            (directory / "request.json").write_bytes(body)
            item["body_sha256"] = sha(body)
            if call.nonce is not None:
                # Model IDs are engine-specific. An identical prompt and cap are frozen across adapters.
                maya_body = encode(call.maya_body(model))
                (directory / "maya-request.json").write_bytes(maya_body)
                item["maya_body_sha256"] = sha(maya_body)
            items.append(item)
        plan["groups"].append(items)
    save(out / "plan.json", plan)
    return plan


def run(args):
    origin = endpoint(args.base_url)
    remaining(args.deadline_ns)
    lease = recovery = authorize = None
    if args.scenario.endswith("-after-cancel"):
        if args.raw_recovery:
            recovery = {"mode": "raw-diagnostic"}
        else:
            from evidence import active_recovery_lease, verified_cancel

            lease, frontier = verified_cancel(
                args.seed_run,
                args.repeat_run,
                args.cancel_run,
                args.native,
                args.oracle,
                args.receipt,
                args.lease,
                origin,
                args.model,
                args.context,
                args.deadline_ns,
            )
            recovery = {"mode": "leased", "cancel_fence": frontier}

            def authorize(sock, cutoff):
                active, receipt = active_recovery_lease(args.lease, origin, args.model, args.context, cutoff)
                if active != lease or receipt.get("last_drained") != frontier:
                    raise ValueError("recovery lease or drained cancel phase changed before POST")
                namespace = verify_peer(sock, active, cutoff)
                current, receipt = active_recovery_lease(args.lease, origin, args.model, args.context, cutoff)
                if current != lease or receipt.get("last_drained") != frontier:
                    raise ValueError("recovery lease or drained cancel phase changed before POST")
                return {key: active[key] for key in RECOVERY_PEER_FIELDS} | {"network_namespace": namespace}

    plan = freeze(
        args.out,
        args.model,
        args.scenario,
        args.context,
        args.deadline_ns,
        lease,
        origin_url(origin),
        recovery,
    )
    try:
        preflight(origin, args.model, args.context, args.out, args.deadline_ns)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        http.client.HTTPException,
    ) as error:
        save(
            args.out / "summary.json",
            {"status": "preflight-error", "error": str(error)[:1024]},
        )
        return 1
    summaries = []
    status = "captured"
    for calls, items in zip(PLANS[args.scenario], plan["groups"], strict=True):
        deadline = min(args.deadline_ns, time.monotonic_ns() + BUDGET_S[args.scenario] * 10**9)
        ready = threading.Barrier(len(calls))
        with ThreadPoolExecutor(max_workers=len(calls)) as workers:
            jobs = [
                workers.submit(
                    request,
                    origin,
                    call,
                    item,
                    args.out / item["path"],
                    deadline,
                    ready,
                    authorize=authorize,
                )
                for call, item in zip(calls, items, strict=True)
            ]
            results = [job.result() for job in jobs]
        summaries.append(summarize(results))
        ids = [row["id"] for row in results]
        if any(row["status"] == "request-error" for row in results) or len(set(ids)) != len(ids):
            status = "request-error"
            break
    summary = {"status": status, "native_status": "UNVERIFIED", "groups": summaries}
    if (
        args.scenario == "maya-serial"
        and status == "captured"
        and all(group is not None and "mean_per_stream_tps" in group for group in summaries)
    ):
        summary["mean_15_maya_formula_tps"] = mean(group["mean_per_stream_tps"] for group in summaries)
    save(args.out / "summary.json", summary)
    return int(status != "captured")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=PLANS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--freeze-only",
        action="store_true",
        help="write paired request bytes without network access",
    )
    parser.add_argument("--base-url")
    parser.add_argument("--context", type=int)
    parser.add_argument("--deadline-ns", type=int, help="absolute time.monotonic_ns() on this host")
    parser.add_argument("--seed-run", type=Path)
    parser.add_argument("--repeat-run", type=Path)
    parser.add_argument("--cancel-run", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--oracle", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--lease", type=Path)
    parser.add_argument(
        "--raw-recovery", action="store_true", help="capture an unqualified after-cancel diagnostic"
    )
    args = parser.parse_args()
    if args.raw_recovery and not args.scenario.endswith("-after-cancel"):
        parser.error("--raw-recovery applies only to after-cancel scenarios")
    if not args.model.strip():
        parser.error("model ID is required")
    os.umask(0o077)
    if args.freeze_only:
        freeze(args.out, args.model, args.scenario)
        return 0
    if not args.base_url or not args.deadline_ns or not args.context or args.context <= 0:
        parser.error("capture requires base URL, positive context pin and absolute monotonic deadline")
    try:
        return run(args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{type(error).__name__}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
