# SPDX-License-Identifier: MIT
"""Extract visible Python and run behavioral checks only inside a bounded CPU CI container."""

import argparse
import json
import os
from pathlib import Path
import random
import re
import selectors
import secrets
import socket
import subprocess
import tempfile
import time
from uuid import uuid4

from cases import encode, sha
from client import save
from evidence import read, validated_plan
from sse import replay
from vectors import VECTORS, held_back

CI_HOSTS = {"help-ci-runner", "ci-runner-b"}
IMAGE = "python@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14"
DOCKER = ("/usr/bin/docker", "--host", "unix:///var/run/docker.sock")
DOCKER_ENV = {
    "PATH": "/usr/bin:/bin",
    "LANG": "C.UTF-8",
    "HOME": "/nonexistent",
    "DOCKER_CONFIG": "/nonexistent",
}
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})([^\r\n]*)$", re.M)
MAX_BYTES = 64 * 1024


def extract(text):
    if len(text.encode("utf-8")) > MAX_BYTES or any(tag in text.lower() for tag in ("<think>", "</think>")):
        raise ValueError("visible text exceeds the code budget or embeds think delimiters")
    fences = list(FENCE.finditer(text))
    if not fences:
        result = text.strip()
        mode = "plain"
    elif (
        len(fences) == 2
        and fences[0][2].strip().lower() in ("", "py", "python")
        and not fences[1][2].strip()
        and fences[1][1][0] == fences[0][1][0]
        and len(fences[1][1]) >= len(fences[0][1])
    ):
        result = text[fences[0].end() : fences[1].start()].strip("\r\n")
        mode = "closed-fence"
    else:
        raise ValueError("expected one unambiguous closed Python fence")
    if not result.strip() or "\x00" in result:
        raise ValueError("empty code or NUL in code")
    return result + "\n", mode


def ci_only():
    if socket.gethostname() not in CI_HOSTS or not os.environ.get("CI_REMOTE_RUN_TOKEN"):
        raise RuntimeError("candidate execution requires an admitted ci-remote CPU VM job")


class Observations:
    """Bounded request/reply transport. Candidate stdout is data, never a verdict."""

    def __init__(self, process, selector, cutoff):
        self.process = process
        self.selector = selector
        self.cutoff = cutoff
        self.buffer = bytearray()
        self.count = 0
        self.input = process.stdin
        self.output = process.stdout
        assert self.input is not None and self.output is not None
        os.set_blocking(self.input.fileno(), False)
        selector.register(self.output, selectors.EVENT_READ)

    def send(self, message):
        payload = encode(message) + b"\n"
        if time.monotonic() >= self.cutoff:
            raise TimeoutError("candidate exceeded the 12-second container budget")
        try:
            written = os.write(self.input.fileno(), payload)
        except (BrokenPipeError, BlockingIOError) as error:
            raise ValueError("candidate closed or stalled its input protocol") from error
        if written != len(payload):
            raise ValueError("candidate stalled its input protocol")

    def receive(self):
        while b"\n" not in self.buffer:
            left = self.cutoff - time.monotonic()
            if left <= 0 or not self.selector.select(left):
                raise TimeoutError("candidate exceeded the 12-second container budget")
            block = os.read(self.output.fileno(), 4096)
            if not block:
                if self.buffer:
                    raise ValueError("partial candidate observation")
                return None
            self.count += len(block)
            if self.count > MAX_BYTES:
                raise ValueError("candidate exceeded the output budget")
            self.buffer.extend(block)
        line, _, rest = self.buffer.partition(b"\n")
        self.buffer = rest
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError("expected one candidate observation object")
        return value

    def exchange(self, names, checks):
        self.send({"public": names})
        ready = self.receive()
        if ready is None or set(ready) != {"ready"} or ready["ready"] is not True:
            raise ValueError("candidate did not open its observation protocol")
        failed = []
        for index, (operation, expected) in enumerate(checks, start=1):
            nonce = uuid4().hex
            self.send({"id": nonce, **operation})
            response = self.receive()
            if response is None or set(response) != {"id", "observation"} or response["id"] != nonce:
                raise ValueError("candidate returned an unbound or unexpected observation")
            if encode(response["observation"]) != encode(expected):
                failed.append(index)
        self.input.close()
        if self.receive() is not None:
            raise ValueError("unexpected candidate output after the last observation")
        return failed


def container(code, names, checks):
    ci_only()
    with tempfile.TemporaryDirectory(prefix="ds41-grade-") as root:
        path = Path(root)
        # The only host mounts are two individual files. The worker receives one operation at a time.
        candidate = path / "candidate.py"
        candidate.write_bytes(code)
        candidate.chmod(0o444)
        runner = Path(__file__).with_name("runner.py").resolve()
        name = "ds41-grade-" + uuid4().hex
        create = (
            *DOCKER,
            "create",
            "--runtime=runc",
            "--pull=never",
            "--name",
            name,
            "--network=none",
            "--ipc=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "--user=65534:65534",
            "--memory=160m",
            "--memory-swap=160m",
            "--cpus=1",
            "--pids-limit=12",
            "--ulimit=cpu=2:2",
            "--ulimit=nofile=32:32",
            "--ulimit=fsize=65536:65536",
            "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=4m,mode=1777",
            "--log-driver=none",
            f"--mount=type=bind,source={candidate},target=/inputs/candidate.py,readonly",
            f"--mount=type=bind,source={runner},target=/inputs/runner.py,readonly",
            "--workdir=/tmp",
            "--entrypoint=/usr/local/bin/python3",
            "-i",
            IMAGE,
            "-I",
            "-S",
            "-B",
            "/inputs/runner.py",
            "inside-ci-container",
        )
        try:
            created = subprocess.run(create, capture_output=True, timeout=5, env=DOCKER_ENV, check=False)
            if created.returncode:
                raise RuntimeError(created.stderr.decode(errors="replace")[:2048])
            cutoff = time.monotonic() + 12
            with (
                subprocess.Popen(
                    (*DOCKER, "start", "-a", "-i", name),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    env=DOCKER_ENV,
                ) as process,
                selectors.DefaultSelector() as selector,
            ):
                try:
                    failed = Observations(process, selector, cutoff).exchange(names, checks)
                    if process.wait(timeout=max(0, cutoff - time.monotonic())):
                        raise ValueError("candidate process did not exit cleanly")
                    return failed
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait(timeout=2)
        finally:
            cleanup = subprocess.run(
                (*DOCKER, "rm", "-f", name),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=5,
                env=DOCKER_ENV,
                check=False,
            )
            if cleanup.returncode and b"No such container" not in cleanup.stderr:
                raise RuntimeError("failed to remove grader container")


def evaluate(task, code):
    names, archived = VECTORS[task]
    seed = secrets.randbits(64)
    fresh = held_back(task, random.Random(seed))
    try:
        mismatch = container(code, names, [*archived, *fresh])
        return {
            "functional_status": "FAIL" if mismatch else "PASS",
            "checks": len(archived) + len(fresh),
            "held_back_checks": len(fresh),
            "held_back_seed": seed,
            "failed_checks": mismatch,
        }
    except (TimeoutError, ValueError, subprocess.TimeoutExpired) as error:
        return {"functional_status": "FAIL", "detail": str(error)[:2048]}
    except (OSError, RuntimeError) as error:
        return {"functional_status": "GRADER_ERROR", "detail": str(error)[:2048]}


def grade(path, out, item, metadata_only):
    record = {"task": item["task"], "candidate": None, "quality_pass": False}
    try:
        result = read(path / "result.json")
        record.update(status=result["status"], finish_reason=result["finish_reason"])
        if result["status"] == "request-error":
            record["functional_status"] = "PARTIAL"
        else:
            visible, reasoning = replay(path, item, result)
            record.update(visible_sha256=sha(visible), reasoning_present=bool(reasoning), sse_replay="PASS")
            try:
                code, mode = extract(visible.decode("utf-8"))
                raw_code = code.encode("utf-8")
                (out / "candidate.py").write_bytes(raw_code)
                record.update(candidate="candidate.py", candidate_sha256=sha(raw_code), extraction=mode)
            except ValueError as error:
                record["extraction_error"] = str(error)
            if result["status"] == "length":
                record["functional_status"] = "LENGTH"
            elif result["status"] != "complete":
                record["functional_status"] = "PARTIAL"
            elif record["candidate"] is None:
                record["functional_status"] = "FAIL"
            elif metadata_only:
                record["functional_status"] = "UNVERIFIED"
            else:
                record.update(evaluate(item["task"], raw_code))
            record["quality_pass"] = record["functional_status"] == "PASS" and not reasoning
    except (OSError, ValueError, KeyError, TypeError) as error:
        record.update(functional_status="CAPTURE_INVALID", sse_replay="FAIL", detail=str(error)[:2048])
    save(out / "grade.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    if not args.metadata_only:
        ci_only()
    os.umask(0o077)
    plan = validated_plan(args.run)
    entries = [item for group in plan["groups"] for item in group if item["task"] is not None]
    if not entries:
        parser.error("capture contains no coding tasks")
    args.out.mkdir(mode=0o700)
    verdicts = []
    for item in entries:
        source = args.run / item["path"]
        if (source / "result.json").is_file():
            destination = args.out / item["path"]
            destination.mkdir()
            verdicts.append(grade(source, destination, item, args.metadata_only))
        else:
            verdicts.append(
                {
                    "task": item["task"],
                    "functional_status": "PARTIAL",
                    "quality_pass": False,
                }
            )
    save(
        args.out / "summary.json",
        {
            "scenario": plan["scenario"],
            "rows": verdicts,
            "quality_pass": all(row["quality_pass"] for row in verdicts),
        },
    )
    return 2 if args.metadata_only else int(not all(row["quality_pass"] for row in verdicts))


if __name__ == "__main__":
    raise SystemExit(main())
