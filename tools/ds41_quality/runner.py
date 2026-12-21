# SPDX-License-Identifier: MIT
"""Container entry point. The caller retains all expected values outside this container."""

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


def evaluate(spec):
    namespace = runpy.run_path("/inputs/candidate.py", run_name="candidate")
    public = next(
        (namespace[name] for name in spec["public"] if callable(namespace.get(name))),
        None,
    )
    if public is None:
        raise ValueError("missing callable public name")
    instance = None
    for operation in spec["operations"]:
        method = operation["method"]
        args = decode(operation["args"])
        try:
            if method == "new":
                instance = public(*args)
                value = None
            elif method:
                value = getattr(instance, method)(*args)
            else:
                value = public(*args)
            # Maya's put checks observe subsequent cache state and do not constrain put's return value.
            answer = {"value": encode(value) if method != "put" else None}
        except ValueError:
            answer = {"error": "ValueError"}
        if operation["preserve"]:
            answer["unchanged"] = encode(args) == operation["args"]
        yield answer


if __name__ == "__main__":
    if (os.getuid(), os.getgid(), sys.argv[1:]) != (
        65534,
        65534,
        ["inside-ci-container"],
    ):
        raise SystemExit("runner requires its CI container UID/GID and entry point")
    spec = json.load(sys.stdin)
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        answers = list(evaluate(spec))
    print(json.dumps(answers, ensure_ascii=True, allow_nan=False))
