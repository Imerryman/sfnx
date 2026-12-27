"""Validate graph and CUDA-node capture using the same joins as the engine trace."""
import argparse
import json
from pathlib import Path
import re
import sqlite3

from evaluate import DRIVER, GRAPH, KERNEL, MEMCPY, RUNTIME, table

MODES = ("graph", "node")


def capture(path, mode, cupti):
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        names = {s["id"]: s["value"] for s in table(db, "StringIds")}
        launch_ids = {row["correlationId"] for name in (RUNTIME, DRIVER) for row in table(db, name)
                      if names.get(row["nameId"], "").startswith(("cudaGraphLaunch", "cuGraphLaunch"))}
        graph = table(db, GRAPH)
        kernels = table(db, KERNEL)
        copies = [row for row in table(db, MEMCPY) if row["bytes"] == 4]
        diagnostics = [row["text"] for row in table(db, "DIAGNOSTIC_EVENT")]
        libraries = sorted({Path(m[1]).name for line in diagnostics
                            if (m := re.search(r"Loaded CUPTI library:\s+(\S+)", line))})
        errors = [line for line in diagnostics if "CUPTI_ERROR_" in line]
        states = [row.get("text") or names.get(row.get("textId"), "")
                  for row in table(db, "NVTX_EVENTS")]
    joined_graph = (len(graph) == 1 and graph[0]["correlationId"] in launch_ids
                    and graph[0]["end"] > graph[0]["start"])
    joined_nodes = [row for row in kernels if row["graphNodeId"] and row["correlationId"] in launch_ids
                    and row["end"] > row["start"]]
    node_names = {names.get(row.get("demangledName"), "") for row in joined_nodes}
    passed = (libraries == [cupti] and not errors and len(copies) == 1
              and "deep_trace: one GV100, answer 730" in states)
    if mode == "graph":
        passed &= joined_graph and not kernels
    else:
        passed &= (not graph and len(joined_nodes) == len(kernels) == 2
                   and all(any(name in label for label in node_names)
                           for name in ("deep_trace_write", "deep_trace_increment")))
    return {"passed": bool(passed), "cupti": libraries, "errors": errors, "graph_records": len(graph),
            "correlated_nodes": len(joined_nodes), "four_byte_copies": len(copies)}


def verify_captures(folder, cupti):
    checks = {}
    for mode in MODES:
        try:
            checks[mode] = capture(folder / f"smoke-{mode}.sqlite", mode, cupti)
        except (OSError, sqlite3.Error, KeyError, ValueError) as error:
            checks[mode] = {"passed": False, "error": str(error)}
    print(json.dumps(checks, indent=2))
    (folder / "self-test.json").write_text(json.dumps(checks, indent=2) + "\n")
    return all(checks[mode]["passed"] for mode in MODES)


def verified_checks(path, cupti):
    checks = json.loads(path.read_text())
    if not all(checks.get(mode, {}).get("passed") is True and
               checks[mode].get("cupti") == [cupti] for mode in MODES):
        raise ValueError("Self-test must pass in both graph modes with the same CUPTI library")


def verify_receipt(path, version, digest, cupti, smoke_sha, image=None, driver=None):
    receipt = json.loads(path.read_text())
    want = {"tool_version": version, "package_sha256": digest, "cupti": cupti, "smoke_sha256": smoke_sha}
    if image is not None:
        want.update(image=image, driver=driver)
    if receipt.get("passed") is not True or any(receipt.get(key) != value for key, value in want.items()):
        raise ValueError("Archived self-test does not match the tool, package, probe, image, or driver")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    modes = cli.add_subparsers(dest="command", required=True)
    validate = modes.add_parser("verify-captures")
    validate.add_argument("folder", type=Path)
    validate.add_argument("cupti")
    for action in ("write-receipt", "verify-receipt"):
        receipt_cli = modes.add_parser(action)
        receipt_cli.add_argument("path", type=Path)
        receipt_cli.add_argument("version")
        receipt_cli.add_argument("digest")
        receipt_cli.add_argument("cupti")
        receipt_cli.add_argument("smoke_sha")
        receipt_cli.add_argument("--image")
        receipt_cli.add_argument("--driver")
    args = cli.parse_args()
    try:
        if args.command == "verify-captures":
            raise SystemExit(0 if verify_captures(args.folder, args.cupti) else 1)
        if args.command == "write-receipt":
            if not args.image or not args.driver:
                raise ValueError("Receipt needs the run image and driver")
            verified_checks(args.path.with_name("self-test.json"), args.cupti)
            args.path.write_text(json.dumps({"passed": True, "tool_version": args.version,
                                             "package_sha256": args.digest, "cupti": args.cupti,
                                             "smoke_sha256": args.smoke_sha, "image": args.image,
                                             "driver": args.driver}, indent=2) + "\n")
        else:
            verify_receipt(args.path, args.version, args.digest, args.cupti, args.smoke_sha,
                           args.image, args.driver)
    except (OSError, ValueError, TypeError) as error:
        raise SystemExit(str(error)) from error
