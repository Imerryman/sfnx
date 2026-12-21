# SPDX-License-Identifier: MIT
"""Fresh Python test vectors mirroring the behavior checked by the Maya archive."""


def packed(value):
    if isinstance(value, tuple):
        return {"tuple": [packed(item) for item in value]}
    if isinstance(value, list):
        return [packed(item) for item in value]
    return value


def call(args, value=None, *, method="", error=False, preserve=False):
    request = {"method": method, "args": packed(list(args)), "preserve": preserve}
    answer: dict[str, object] = {"error": "ValueError"} if error else {"value": packed(value)}
    if preserve:
        answer["args_after"] = request["args"]
    return request, answer


def interval_checks(touching):
    joined = [(1, 4), (5, 7)] if touching else [(1, 3), (3, 4), (5, 7)]
    joined_nested = [(1, 9)] if touching else [(1, 4), (4, 9)]
    checks = [
        call(([(5, 7), (1, 3), (3, 4)],), joined, preserve=True),
        call(([],), [], preserve=True),
        call(([(1, 4), (2, 3), (4, 9)],), joined_nested, preserve=True),
        call(([(-5, -1), (-2, 0), (3, 4)],), [(-5, 0), (3, 4)], preserve=True),
        call(([(2, 3), (2, 3)],), [(2, 3)], preserve=True),
        call(([(4, 2)],), error=True),
    ]
    if touching:
        checks.append(call(([(1, 1)],), [(1, 1)], preserve=True))
    return checks


def new(*args, error=False):
    return call(args, method="new", error=error)


def put(*args):
    return call(args, method="put")


def get(key, now, value=None):
    return call((key, now), value, method="get")


def allow(key, now, value=None, *, error=False):
    return call((key, now), value, method="allow", error=error)


VECTORS = {
    "intervals": (["merge_intervals"], interval_checks(touching=True)),
    "original-interval": (
        ["merge_intervals", "merge_half_open_intervals", "merge"],
        interval_checks(touching=False),
    ),
    "toposort": (
        ["toposort"],
        [
            call(
                (["c", "a", "b", "d"], [("a", "c"), ("b", "c")]),
                ["a", "b", "c", "d"],
                preserve=True,
            ),
            call((["b", "a"], []), ["a", "b"], preserve=True),
            call(([], []), [], preserve=True),
            call(
                (["c", "a", "b"], [("a", "b"), ("a", "b"), ("b", "c")]),
                ["a", "b", "c"],
                preserve=True,
            ),
            call((["a", "b"], [("a", "b"), ("b", "a")]), error=True),
            call((["a"], [("a", "a")]), error=True),
            call((["a"], [("a", "z")]), error=True),
        ],
    ),
    "edits": (
        ["apply_edits"],
        [
            call(("abcdefgh", [(5, 7, "Z"), (1, 3, "XY")]), "aXYdeZh", preserve=True),
            call(("abcd", [(0, 2, "X"), (2, 4, "Y")]), "XY", preserve=True),
            call(("a🙂éz", [(1, 3, "Q")]), "aQz", preserve=True),
            call(("", []), "", preserve=True),
            call(("abcd", [(0, 4, "")]), "", preserve=True),
            call(("abc", []), "abc", preserve=True),
            call(("abcd", [(0, 3, "x"), (2, 4, "y")]), error=True),
            call(("abcd", [(2, 2, "x")]), error=True),
            call(("abcd", [(-1, 2, "x")]), error=True),
            call(("abcd", [(0, 5, "x")]), error=True),
        ],
    ),
    "ttl-cache": (
        ["TTLCache"],
        [
            new(0, 1, error=True),
            new(1, -1, error=True),
            new(2, 10),
            put("a", 1, 0),
            put("b", 2, 5),
            get("a", 6, 1),
            put("c", 3, 11),
            get("b", 11, 2),
            get("a", 11),
            get("c", 11, 3),
            new(2, 100),
            put("a", 1, 0),
            put("b", 2, 1),
            get("a", 2, 1),
            put("c", 3, 3),
            get("b", 4),
            get("a", 4, 1),
            new(1, 3),
            put("a", 1, 0),
            get("a", 2, 1),
            get("a", 3),
            put("a", 1, 4),
            put("a", 2, 6),
            get("a", 8, 2),
            get("a", 9),
            new(1, 0),
            put("x", 1, 0),
            get("x", 0),
        ],
    ),
    "rate-limiter": (
        ["SlidingWindowLimiter"],
        [
            new(0, 1, error=True),
            new(1, 0, error=True),
            new(2, 10),
            allow("a", 0, True),
            allow("a", 1, True),
            allow("a", 2, False),
            allow("a", 10, True),
            allow("a", 10, False),
            allow("a", 11, True),
            allow("b", 0, True),
            allow("b", 0, True),
            allow("b", 0, False),
            allow("b", 10, True),
            new(1, 5),
            allow("a", 0, True),
            allow("a", 4, False),
            allow("a", 3, error=True),
            allow("a", 5, True),
            allow("b", -100, True),
        ],
    ),
}


def held_back(task, rng):
    """An independent fresh input per contract, with stateful follow-up operations as needed."""
    origin = rng.choice((-1, 1)) * rng.randrange(1_000, 100_000)
    width = rng.randrange(2, 50)
    suffix = f"{rng.getrandbits(48):012x}"
    a, b, c = ["a" + suffix, "b" + suffix, "c" + suffix]
    if task in ("intervals", "original-interval"):
        middle, end = origin + width, origin + 2 * width
        intervals = [(middle, end), (origin, middle), (origin + 1, middle)]
        expected = [(origin, end)] if task == "intervals" else [(origin, middle), (middle, end)]
        return [call((intervals,), expected, preserve=True)]
    if task == "toposort":
        return [call(([c, b, a], [(a, c), (a, c)]), [a, b, c], preserve=True)]
    if task == "edits":
        text = a + "🙂é" + b
        return [call((text, [(len(a) + 1, len(a) + 2, c), (0, len(a), b)]), b + "🙂" + c + b, preserve=True)]
    if task == "ttl-cache":
        return [
            new(1, width),
            put(a, width, origin),
            get(a, origin + width - 1, width),
            get(a, origin + width),
        ]
    if task == "rate-limiter":
        return [
            new(1, width),
            allow(a, origin, True),
            allow(a, origin + width - 1, False),
            allow(a, origin + width - 2, error=True),
            allow(a, origin + width, True),
            allow(b, origin, True),
        ]
    raise ValueError(f"unknown task {task!r}")
