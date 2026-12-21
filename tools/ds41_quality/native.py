# SPDX-License-Identifier: MIT
"""Verify the parent's sealed collection against joined command and output tapes."""

import json
from typing import Any

from cases import BASE, DS41_EOS, USER, sha
from loopback import endpoint, origin_url
from sse import decode_rate

ORACLE_SHA256 = "ec946ebddeaf0e92192fec94698e44a126757574d54a552c316dc4bf269f72bf"
CHECKPOINT = 1472
CACHE_INPUT_COUNT = 1486
TAPE_LIMIT = 64 * 1024 * 1024
CAPTURE_FILES = ("request.json", "response.sse", "lines.tsv", "result.json", "visible.txt", "reasoning.txt")
LEASE_FIELDS = ("lease_id", "epoch", "model", "context", "boot_id", "model_pid", "profile_sha256")


class MissingEvidence(ValueError):
    """The retained source cannot establish the claimed provenance."""


def require(condition, message):
    if not condition:
        raise MissingEvidence(message)


def agree(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value):
    return type(value) is int and value >= 0


def bounded(path, limit=TAPE_LIMIT):
    with path.open("rb") as file:
        data = file.read(limit + 1)
    require(len(data) <= limit, f"oversized evidence file: {path.name}")
    return data


def oracle_from(path):
    raw = bounded(path, 256 * 1024)
    require(sha(raw) == ORACLE_SHA256, "oracle differs from the sealed tokenizer oracle")
    oracle = json.loads(raw)
    require(
        oracle["base"] == BASE and oracle["cache_checkpoint_position"] == CHECKPOINT,
        "wrong tokenizer source pin or cache boundary",
    )
    return oracle


def identity(lease):
    fields = {key: lease[key] for key in LEASE_FIELDS}
    require(
        all(isinstance(fields[key], str) and fields[key] for key in ("lease_id", "epoch", "model", "boot_id"))
        and integer(fields["context"])
        and fields["context"] > 0
        and integer(fields["model_pid"])
        and fields["model_pid"] > 0
        and isinstance(fields["profile_sha256"], str)
        and len(fields["profile_sha256"]) == 64,
        "incomplete leased Model identity",
    )
    return fields


RECOVERY_PEER_FIELDS = (
    "http_origin",
    "frontend_pid",
    "frontend_start_ticks",
    "model_pid",
    "model_start_ticks",
)


def valid_recovery_netns(observed):
    if not isinstance(observed, dict) or set(observed) != {"client", "frontend"}:
        return False
    client = observed["client"]
    frontend = observed["frontend"]
    return (
        all(
            isinstance(value, list)
            and len(value) == 2
            and integer(value[0])
            and integer(value[1])
            and value[1] > 0
            for value in (client, frontend)
        )
        and client == frontend
    )


def recovery_identity(lease):
    fields = identity(lease) | {key: lease[key] for key in RECOVERY_PEER_FIELDS}
    require(
        isinstance(fields["http_origin"], str)
        and fields["http_origin"] == origin_url(endpoint(fields["http_origin"]))
        and all(integer(fields[key]) and fields[key] > 0 for key in RECOVERY_PEER_FIELDS[1:]),
        "recovery lease lacks a canonical HTTP origin and process identities",
    )
    return fields


def owner(event):
    return (event["http_id"], event["owner"], event["generation"], event["slot"])


class Collection:
    def __init__(self, receipt_path, native_path, oracle_path):
        self.oracle = oracle_from(oracle_path)
        self.receipt = json.loads(bounded(receipt_path))
        self.lease = identity(self.receipt["lease"])
        require(
            self.receipt["schema"] == 2
            and self.receipt["status"] == "PASS"
            and self.receipt["purpose"] == "parent-collection",
            "successful parent collection receipt required",
        )
        require(integer(self.receipt["collected_ns"]), "collection cutoff missing")
        raw = bounded(native_path)
        require(sha(raw) == self.receipt["sidecar_sha256"], "native sidecar differs from parent receipt")
        self.sidecar = json.loads(raw)
        require(
            self.sidecar["schema"] == 2 and identity(self.sidecar["lease"]) == self.lease,
            "sidecar belongs to another lease",
        )
        root = receipt_path.parent.resolve()
        self.tapes = {}
        for name, spec in self.receipt["tapes"].items():
            path = (root / spec["path"]).resolve()
            require(path.is_relative_to(root), "tape path outside collection")
            data = bounded(path)
            require(sha(data) == spec["sha256"], f"{name} tape differs from parent receipt")
            self.tapes[name] = data
        require({"events", "commands", "ipc"} <= self.tapes.keys(), "command, IPC or owner tape absent")
        self.events: dict[str, dict[str, Any]] = {}
        refs = set()
        for line in self.tapes["events"].splitlines():
            event = json.loads(line)
            key = event["id"]
            require(
                isinstance(key, str)
                and key
                and key not in self.events
                and event["epoch"] == self.lease["epoch"]
                and event["lease_id"] == self.lease["lease_id"]
                and integer(event["monotonic_ns"])
                and event["monotonic_ns"] <= self.receipt["collected_ns"],
                "duplicate event, wrong epoch or missing observation time",
            )
            if "source" in event:
                source = event["source"]
                start, end = event["range"]
                tape = self.tapes[source]
                require(
                    integer(start)
                    and integer(end)
                    and start < end <= len(tape)
                    and (start == 0 or tape[start - 1 : start] == b"\n")
                    and tape[end - 1 : end] == b"\n"
                    and b"\n" not in tape[start : end - 1]
                    and (source, start) not in refs,
                    "unaligned, duplicate or missing raw frame reference",
                )
                refs.add((source, start))
            self.events[key] = event

    def recovery_lease(self):
        bound = recovery_identity(self.receipt["lease"])
        require(
            recovery_identity(self.sidecar["lease"]) == bound,
            "receipt and sidecar recovery origins or PIDs differ",
        )
        return bound

    def captured(self, run, plan, item, result):
        require(
            (plan["model"], plan["context"]) == (self.lease["model"], self.lease["context"]),
            "capture Model or context differs from lease",
        )
        if plan.get("lease") is not None:
            require(identity(plan["lease"]) == self.lease, "capture belongs to another lease")
        capture = self.receipt["captures"][plan["scenario"]]
        require(
            capture["plan_sha256"] == sha(bounded(run / "plan.json"))
            and capture["summary_sha256"] == sha(bounded(run / "summary.json"))
            and json.loads(bounded(run / "summary.json"))["status"] == "captured",
            "capture plan/summary is absent, changed or unsuccessful",
        )
        lane = capture["lanes"][item["path"]]
        require(
            lane["http_id"] == result["id"] and set(lane["files"]) == set(CAPTURE_FILES),
            "receipt lacks capture bytes or the HTTP ID join",
        )
        for name in CAPTURE_FILES:
            require(
                lane["files"][name] == sha(bounded(run / item["path"] / name)),
                f"{name} differs from the parent's collection receipt",
            )
        require(result["ended_ns"] <= self.receipt["collected_ns"], "capture ends after the collection")
        return capture

    def get(self, ref, kind, bound=None):
        event = self.events[ref]
        require(
            event["kind"] == kind and (bound is None or owner(event) == bound),
            f"{kind} event is not joined to the expected native owner",
        )
        return event

    def raw(self, event, source):
        require(event.get("source") == source, f"{event['kind']} lacks the observed {source} frame")
        start, end = event["range"]
        return self.tapes[source][start:end].decode("ascii")

    def fresh(self, scenario, rid, started):
        """Freshness is issued by the parent for a specific live lease and first capture."""
        fresh = self.receipt["fresh"]
        ready = self.get(fresh["ready_event"], "fresh-ready")
        arm = fresh["arm"]
        first = fresh["first_scenario"]
        first_capture = self.receipt["captures"][first]
        first_ids = [row["http_id"] for row in first_capture["lanes"].values()]
        require(
            ready["model_pid"] == self.lease["model_pid"]
            and ready["context"] == self.lease["context"]
            and ready["prior_http_requests"] == 0
            and ready["http_id"] == fresh["first_http_id"]
            and first_ids == [fresh["first_http_id"]]
            and integer(ready["model_started_ns"])
            and ready["model_started_ns"] <= ready["monotonic_ns"]
            and ready["monotonic_ns"] <= started,
            "missing fresh-epoch ready fence",
        )
        if scenario.endswith("-cold") or scenario == "cache-cold":
            require(
                arm == "cold" and first == scenario and rid == fresh["first_http_id"],
                "cold request was not first in a fresh cold epoch",
            )
        elif scenario == "cache-seed":
            require(
                arm in ("seed-no-cancel", "cancel") and first == scenario and rid == fresh["first_http_id"],
                "seed request was not first in its fresh epoch",
            )
        elif scenario.endswith("-warm"):
            require(
                arm == "seed-no-cancel"
                and first == "cache-seed"
                and "cancel" not in self.receipt["captures"],
                "warm marker lacks a fresh seed/no-cancel epoch",
            )
        else:
            require(arm == "cancel" and first == "cache-seed", "cancel arm lacks a fresh seed epoch")

    def checkpoint(self, ref, kind, bound):
        event = self.get(ref, kind, bound)
        raw = json.loads(self.raw(event, "checkpoint"))
        keys: tuple[str, ...] = (
            "kind",
            "owner",
            "generation",
            "slot",
            "checkpoint_id",
            "position",
            "origin",
            "http_id",
            "model_epoch",
            "lease_id",
        )
        if kind == "checkpoint-reuse":
            require(
                event.get("reuse_kind") in ("live-checkpoint", "parked-checkpoint", "live-prefix"),
                "observed reuse lacks its source kind",
            )
            keys += ("reuse_kind",)
        require(
            raw
            == {
                **{key: event[key] for key in keys if key != "model_epoch"},
                "model_epoch": self.lease["epoch"],
            },
            "checkpoint observation differs from its trace frame",
        )
        require(
            integer(event["position"])
            and bool(event["checkpoint_id"])
            and len(event["origin"]) == 4
            and isinstance(event["origin"], list),
            "checkpoint source is incomplete",
        )
        return event

    def generation(self, leg, rid, previous, expected_input, cap, started, checkpoint_writes):
        joined = self.get(leg["join"], "join")
        bound = owner(joined)
        require(
            bound[0] == rid
            and isinstance(bound[1], str)
            and bound[1]
            and integer(bound[2])
            and integer(bound[3])
            and joined["previous_join"] == previous
            and (previous is None or self.events[previous]["owner"] == bound[1]),
            "missing HTTP/native owner join across generations",
        )
        cmd = self.get(leg["command"], "command", bound)
        op, *fields = self.raw(cmd, "commands").split()
        require(op in ("GEN", "BGEN"), "observed inputs require a raw GEN/BGEN command")
        shift = int(op == "BGEN")
        require(
            len(fields) >= 2 + shift and (not shift or int(fields[0]) == bound[3]),
            "raw BGEN command slot differs from owner",
        )
        options = fields[shift + 1 : -1]
        agree(
            ("ckpt=0" not in options) == checkpoint_writes, "observed command checkpoint write policy differs"
        )
        ids = [int(token) for token in fields[-1].split(",")]
        agree(ids == expected_input and int(fields[shift]) == cap, "observed GEN/BGEN input or cap differs")
        require(
            started <= joined["monotonic_ns"] <= cmd["monotonic_ns"], "command predates request/owner join"
        )
        output = []
        times = []
        target_offsets = []
        target_ops = []
        for ref in leg["targets"]:
            event = self.get(ref, "target", bound)
            token_op, *values = self.raw(event, "ipc").split()
            require(
                (token_op == "T" and len(values) == 1)
                or (shift and token_op == "BT" and len(values) == 2 and int(values[0]) == bound[3]),
                "raw target frame has the wrong opcode or physical slot",
            )
            target_offsets.append(event["range"][0])
            target_ops.append(token_op)
            output.append(int(values[-1]))
            times.append(event["monotonic_ns"])
        require(
            all(integer(value) for value in output)
            and all(a < b for a, b in zip(target_offsets, target_offsets[1:]))
            and all(a <= b for a, b in zip(times, times[1:])),
            "target frames are not an ordered owner sequence",
        )
        admitted = self.get(leg["done"], "done", bound)
        done_op, *done = self.raw(admitted, "ipc").split()
        require(done_op == "DONE" and len(done) == 8, "missing raw DONE frame")
        produced, prompt, cached = int(done[0]), int(done[1]), int(done[7])
        finish = done[4]
        terminal = admitted
        batch_admission = None
        batch_rounds = 0
        if shift:
            admission = self.get(leg["admission"], "admission", bound)
            admission_frame = self.raw(admission, "ipc").split()
            require(
                admission_frame in (["BADM", str(bound[3]), "0"], ["BADM", str(bound[3]), "1"])
                and admitted["range"][0] < admission["range"][0],
                "BGEN admission lacks its raw BADM",
            )
            if admission_frame[-1] == "1":
                agree(
                    produced == 1
                    and target_ops == ["T"] + ["BT"] * (len(target_ops) - 1)
                    and target_offsets[0] < admitted["range"][0]
                    and all(offset > admission["range"][0] for offset in target_offsets[1:]),
                    "BGEN admission DONE does not count its single first target",
                )
                terminal = self.get(leg["batch_done"], "batch-done", bound)
                batch = self.raw(terminal, "ipc").split()
                require(
                    len(batch) == 8
                    and batch[:2] == ["BDONE", str(bound[3])]
                    and admission["range"][0] < terminal["range"][0],
                    "missing raw BDONE for this slot",
                )
                require(
                    admitted["monotonic_ns"] <= admission["monotonic_ns"] <= terminal["monotonic_ns"],
                    "BGEN admission and BDONE times are out of order",
                )
                batch_admission = admission
                batch_rounds = int(batch[7])
                agree(batch_rounds >= 0, "BDONE reports a negative batch-window count")
                produced, finish = int(batch[2]), batch[3]
            else:
                require(
                    all(
                        token == "T" and offset < admitted["range"][0]
                        for token, offset in zip(target_ops, target_offsets, strict=True)
                    ),
                    "non-admitted BGEN target does not precede DONE",
                )
                terminal = admission
        require(
            all(offset < terminal["range"][0] for offset in target_offsets),
            "target after generation terminal",
        )
        agree(
            produced == len(output) and 0 <= cached <= prompt <= len(ids), "native terminal counts disagree"
        )
        require(
            not times or cmd["monotonic_ns"] <= times[0] <= times[-1] <= terminal["monotonic_ns"],
            "target timing lies outside its generation",
        )
        return {
            "join": leg["join"],
            "owner": bound,
            "input_ids": ids,
            "target_ids": output,
            "target_times": times,
            "target_refs": leg["targets"],
            "command_ns": cmd["monotonic_ns"],
            "terminal": terminal,
            "done": admitted,
            "produced": produced,
            "prompt": prompt,
            "cached": cached,
            "finish": finish,
            "stop": leg.get("stop"),
            "op": op,
            "batch_admission": batch_admission,
            "batch_rounds": batch_rounds,
        }

    def match(self, run, plan, item, result, visible, reasoning) -> dict[str, Any]:
        self.captured(run, plan, item, result)
        rid = result["id"]
        row = self.sidecar["requests"][rid]
        require(
            row["input_source"] == "observed-commands", "input IDs are reconstructed or of unknown origin"
        )
        ids = self.oracle["input_ids"][item["prompt_sha256"]]
        if plan["scenario"] in ("cache-cold", "cache-seed", "cache-repeat"):
            require(len(ids) == CACHE_INPUT_COUNT and ids[CHECKPOINT] == USER, "wrong pinned cache prompt")
        legs: list[dict[str, Any]] = []
        targets: list[int] = []
        for leg in row["generations"]:
            previous = legs[-1] if legs else None
            observed = self.generation(
                leg,
                rid,
                previous["join"] if previous else None,
                ids + targets,
                item["cap"] - len(targets),
                result["started_ns"],
                item["checkpoint_writes"],
            )
            if previous:
                require(
                    previous["finish"] == "cancel"
                    and previous["terminal"]["monotonic_ns"] <= observed["command_ns"]
                    and observed["owner"][2] > previous["owner"][2],
                    "generation continuation does not follow the previous terminal",
                )
            legs.append(observed)
            targets.extend(observed["target_ids"])
        require(legs and targets, "observed generation or target frame sequence absent")
        terminal = legs[-1]
        bound = terminal["owner"]
        fence = self.get(row["fence"], "fence", bound)
        require(
            fence["terminal"] == terminal["terminal"]["id"]
            and fence["drained"] is True
            and terminal["terminal"]["monotonic_ns"] <= fence["monotonic_ns"],
            "missing owner-bound drain fence",
        )
        full = next((leg for leg in legs if leg["prompt"] == len(ids) and leg["input_ids"] == ids), None)
        require(full is not None, "no observed full prompt read")
        assert full is not None
        cached = full["cached"]
        cp = None
        if cached:
            cp = self.checkpoint(row["reuse"], "checkpoint-reuse", full["owner"])
            agree(cp["position"] == cached, "observed checkpoint reuse differs from native DONE")
            require(
                full["command_ns"] <= cp["monotonic_ns"] <= full["done"]["monotonic_ns"],
                "checkpoint reuse timing is outside its generation",
            )
        else:
            agree(row.get("reuse") is None, "zero reuse conflicts with a claimed reuse frame")
        creation = None
        if row.get("creation") is not None:
            agree(item["checkpoint_writes"], "observed checkpoint creation with writes disabled")
            creation = self.checkpoint(row["creation"], "checkpoint-create", full["owner"])
            require(
                tuple(creation["origin"]) == full["owner"]
                and full["command_ns"] <= creation["monotonic_ns"] <= full["terminal"]["monotonic_ns"],
                "checkpoint creation is not bound to the seed generation",
            )
        if item["disconnect"]:
            stop = self.get(terminal["stop"], "stop", bound)
            stop_frame = self.raw(stop, "commands").split()
            # _control sends STOP on a GEN or during BGEN admission. An admitted batch slot uses BSTOP.
            valid_stop = (
                ["BSTOP", str(bound[3])] if terminal["terminal"]["kind"] == "batch-done" else ["STOP"]
            )
            require(
                stop_frame == valid_stop
                and result["disconnect_ns"] <= stop["monotonic_ns"] <= terminal["terminal"]["monotonic_ns"],
                "STOP is not bound to the disconnected owner",
            )
            agree(
                terminal["finish"] == "cancel" and len(targets) == 5,
                "cancel DONE did not account for exactly five observed target frames",
            )
        else:
            usage = result["usage"]
            require(
                terminal["terminal"]["monotonic_ns"] <= result["done_ns"], "native terminal follows HTTP DONE"
            )
            agree(
                len(targets) == usage["completion_tokens"]
                and len(ids) == usage["prompt_tokens"]
                and cached == result["cached_tokens"]
                and terminal["finish"] == result["finish_reason"],
                "observed native DONE differs from replayed HTTP counts or finish",
            )
            agree(
                (targets[-1] == DS41_EOS) == (terminal["finish"] == "stop"),
                "unexpected DS41 EOS/finish pairing",
            )
            require(
                row["decoded_visible_sha256"] == sha(visible)
                and row["decoded_reasoning_sha256"] == sha(reasoning),
                "parent's observed-channel reconstruction differs from replayed HTTP",
            )
        times = [tick for leg in legs for tick in leg["target_times"]]
        first_visible = last_visible = None
        if row.get("visible_targets") is not None:
            first, last = row["visible_targets"]
            target_refs = [ref for leg in legs for ref in leg["target_refs"]]
            require(
                first in target_refs
                and last in target_refs
                and target_refs.index(first) <= target_refs.index(last),
                "native visible boundaries are not observed target frames",
            )
            first_visible, last_visible = (
                self.events[first]["monotonic_ns"],
                self.events[last]["monotonic_ns"],
            )
            require(
                result["first_visible_ns"] is not None
                and first_visible <= result["first_visible_ns"]
                and last_visible <= result["last_visible_ns"],
                "native visible boundaries follow HTTP content",
            )
        native_rate = decode_rate(len(targets), times[0], times[-1])
        return {
            "lease": self.lease,
            "input_source": "observed-commands",
            "expected_input_source": {"oracle_sha256": ORACLE_SHA256, "prompt_sha256": item["prompt_sha256"]},
            "input_ids": ids,
            "target_ids": targets,
            "observed_target_count": len(targets),
            "cached_tokens": cached,
            "checkpoint": cp,
            "creation": creation,
            "finish": terminal["finish"],
            "fence_ns": fence["monotonic_ns"],
            "fence_ref": row["fence"],
            "first_target_ns": times[0],
            "last_target_ns": times[-1],
            "first_visible_target_ns": first_visible,
            "last_visible_target_ns": last_visible,
            "done_ns": terminal["terminal"]["monotonic_ns"],
            "native_decode_tps": native_rate,
            "generations": legs,
        }
