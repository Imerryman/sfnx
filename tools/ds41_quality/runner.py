# SPDX-License-Identifier: MIT
"""Untrusted candidate worker inside the CI container. The host owns the verdict."""

from contextlib import redirect_stdout
import json
import os
import runpy
import sys


def decode(value):
    if isinstance(value, dict):
        return tuple(decode(part) for part in value["tuple"])
    if isinstance(value, list):
        return [decode(part) for part in value]
    return value


def encode(value):
    if type(value) is tuple:
        return {"tuple": [encode(part) for part in value]}
    if type(value) is list:
        return [encode(part) for part in value]
    if type(value) in (str, int, bool, type(None)):
        return value
    return {"unexpected_type": type(value).__name__}


def worker():
    channel = sys.stdout
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        names = json.loads(sys.stdin.readline())["public"]
        namespace = runpy.run_path("/inputs/candidate.py", run_name="candidate")
        public = next((namespace[name] for name in names if callable(namespace.get(name))), None)
        if public is None:
            raise ValueError("missing callable public name")
        instance = None
        channel.write('{"ready":true}\n')
        channel.flush()
        for line in sys.stdin:
            query = json.loads(line)
            args = decode(query["args"])
            method = query["method"]
            try:
                if method == "new":
                    instance = public(*args)
                    value = None
                elif method:
                    value = getattr(instance, method)(*args)
                else:
                    value = public(*args)
                answer = {"value": encode(value) if method != "put" else None}
            except ValueError:
                answer = {"error": "ValueError"}
            if query["preserve"]:
                answer["args_after"] = encode(args)
            channel.write(json.dumps({"id": query["id"], "observation": answer}, ensure_ascii=True) + "\n")
            channel.flush()


if __name__ == "__main__":
    if (os.getuid(), os.getgid(), sys.argv[1:]) != (65534, 65534, ["inside-ci-container"]):
        raise SystemExit("runner requires its CI container UID/GID and entry point")
    worker()
