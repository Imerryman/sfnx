# SPDX-License-Identifier: MIT
"""Frozen workload. Maya task descriptions and wrapper transcribed from the user-approved archive."""

from dataclasses import dataclass
import hashlib
import json
from uuid import NAMESPACE_URL, uuid5

TASKS = {
    "intervals": "Implement merge_intervals(intervals). Input is a list of integer (start,end) closed intervals. Return sorted merged intervals as a list of tuples; touching endpoints merge. Empty input returns []. A reversed interval raises ValueError. Do not mutate the input.",
    "toposort": "Implement toposort(nodes, edges). Nodes are strings; edges are (source,target) pairs. Return a topological order choosing the lexicographically smallest currently available node each step. Duplicate edges count once. Include isolated nodes. Raise ValueError on a cycle or any edge naming an unknown node. Do not mutate inputs.",
    "edits": "Implement apply_edits(text, edits). Each edit is (start,end,replacement), referring to Python string indices in the ORIGINAL text, with 0 <= start < end <= len(text). Return the result of all edits. Edits may arrive unsorted; adjacent ranges are allowed; overlapping ranges or invalid bounds raise ValueError. Empty edits returns text. Preserve inputs. Unicode indices are character indices, not bytes.",
    "ttl-cache": "Implement class TTLCache(capacity, ttl), put(key,value,now), and get(key,now). Missing/expired get returns None. Writes expire at write_time+ttl; expiry is inclusive (now>=deadline). Get makes a live key most recently used but does NOT extend TTL. Put updates TTL and recency. Before evicting for capacity remove expired entries; evict the least recently used LIVE entry if still full. capacity must be positive and ttl nonnegative, else ValueError. ttl=0 entries expire immediately. Times are nondecreasing. Use only Python standard library.",
    "rate-limiter": "Implement class SlidingWindowLimiter(limit, window), method allow(key, timestamp) -> bool. Each key is independent. Accept if fewer than limit PREVIOUSLY ACCEPTED calls have timestamps in (timestamp-window, timestamp]; then store this acceptance. Rejected calls are not added to the window. Timestamps must be nondecreasing PER KEY across ALL calls, including rejected calls; a backwards timestamp raises ValueError. limit and window must be positive, else ValueError. Use Python standard library.",
}
WRAPPER = "Return only complete Python code with the requested public names. No Markdown, no explanations. "
R5_SYSTEM = (
    "Write runnable Python and examples using the standard library. Start with the requested code."
    " Include a docstring, input validation, and tests. Prefer complete code over prose."
)
R5_SUFFIX = " Provide the implementation followed by thorough tests, including at least eight distinct cases."
RETRIEVAL = "TALLY-COPPER-719"
RECOVERY = "RECOVER-LIME-284"
BASE = "184353bf63f5728b66dc9a2d4d824c15a34a5f25"
DS41_EOS = 1
USER = 128803
PROMPT_SUFFIX = [128804, 128822]


def encode(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def user(content):
    return [{"role": "user", "content": content}]


def r5(text):
    return [{"role": "system", "content": R5_SYSTEM}, *user(text + R5_SUFFIX)]


def ledger(marker, turns):
    stem = f"Ledger exercise. The only inventory key is {marker}.\n" + "\n".join(
        f"Archive entry {number}: unrelated ledger terms are alder, brass, cork, silver."
        for number in range(80 if turns else 30)
    )
    question = "Return only the exact inventory key from the first line."
    if turns:
        return [
            *user(stem + "\nRead this ledger and acknowledge receipt with OK."),
            {"role": "assistant", "content": "OK"},
            *user(question),
        ]
    return user(stem + "\n" + question)


@dataclass(frozen=True)
class Call:
    name: str
    messages: list[dict[str, str]]
    cap: int
    task: str | None = None
    nonce: str | None = None
    marker: str | None = None
    checkpoint: bool = False
    disconnect: bool = False

    def body(self, model):
        # Field order matches the retained R5 bytes for the exact marker and cancel replays.
        return dict(
            model=model,
            max_tokens=self.cap,
            messages=self.messages,
            temperature=0,
            top_p=1,
            seed=42,
            reasoning_effort="none",
            chat_template_kwargs={"enable_thinking": False},
            stream=True,
            stream_options={"include_usage": True},
            strata_checkpoint=self.checkpoint,
        )

    def maya_body(self, model):
        if self.nonce is None:
            raise ValueError("only Maya-style coding calls have a Maya body")
        return dict(
            model=model,
            temperature=0,
            stream=True,
            stream_options={"include_usage": True},
            max_tokens=self.cap,
            chat_template_kwargs={"enable_thinking": False},
            messages=self.messages,
        )


def maya(task, rep):
    # Stable UUIDv5 hex replaces the unavailable archived UUIDv4 bytes in both paired engines.
    nonce = uuid5(NAMESPACE_URL, f"urn:sfnx:ds41-quality:20261221:{rep}:{task}").hex
    return Call(
        f"r{rep}-{task}",
        user(f"[request {nonce}]\n{WRAPPER}{TASKS[task]}"),
        2048,
        task,
        nonce,
    )


ORIGINAL = Call(
    "original-interval",
    r5(
        "Exercise coding-solo/0. In Python, merge half-open intervals, "
        "preserving stable order; include touching endpoints and invalid ranges."
    ),
    2048,
    "original-interval",
)
CANCEL = Call(
    "cancel",
    r5(
        "Exercise cancel-probe/0. In Python, implement a binary search for the leftmost matching "
        "record; include duplicates and empty input."
    ),
    512,
    disconnect=True,
)
CACHE_COLD = Call("cache-cold", ledger(RETRIEVAL, True), 96, marker=RETRIEVAL)
SEED = Call("cache-seed", CACHE_COLD.messages, 96, marker=RETRIEVAL, checkpoint=True)
REPEAT = Call("cache-repeat", SEED.messages, 96, marker=RETRIEVAL, checkpoint=True)
MARKER = user(f"Return only this exact recovery marker: {RECOVERY}")
MATCHED = maya("intervals", 0)
MAYA = tuple(maya(task, rep) for rep in range(3) for task in TASKS)

# Each nested tuple is one group. Only members of a group can be in flight together.
PLANS = {
    "maya-serial": tuple((call,) for call in MAYA),
    "interval-pair": ((ORIGINAL,), (MATCHED,)),
}
PLANS.update({f"lanes-{n}": (tuple(MATCHED for _ in range(n)),) for n in (1, 2, 4, 6)})
PLANS.update({call.name: ((call,),) for call in (CACHE_COLD, SEED, REPEAT, CANCEL)})
for arm in ("cold", "warm", "after-cancel"):
    for kind, messages in (("marker", MARKER), ("ledger", ledger(RECOVERY, False))):
        name = f"{kind}-{arm}"
        PLANS[name] = ((Call(name, messages, 96, marker=RECOVERY),),)

BUDGET_S = {name: 240 if name.startswith("lanes-") else 180 for name in PLANS}
BUDGET_S.update({name: 95 for name in PLANS if name.startswith(("cache-", "marker-", "ledger-"))})
BUDGET_S["cancel"] = 65
