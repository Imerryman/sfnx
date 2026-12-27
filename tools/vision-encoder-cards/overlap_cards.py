"""Compare two picture requests and a fresh read under four writers on Q2."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import median
import sys
import threading
import time

import panel

REQUESTS = ("first", "second", "text")
TRIALS = 3
MIN_FRESH_ROWS = 6000
MIN_WIN_S = .250
MIN_WIN_FRACTION = .10


def traced_front(path, argv):
    from front import server

    request = threading.local()
    begin_request, take_turn = server.Service.begin_request, server.Service._turn
    read_worker = server.Vision._readline

    def mark(event):
        if label := getattr(request, "label", None):
            with path.open("a") as log:
                print(json.dumps((label, event, time.monotonic())), file=log)

    def begin(service, route, req):
        user = req.get("user")
        request.label = user if isinstance(user, str) and user.startswith("overlap/") else None
        mark("arrived")
        return begin_request(service, route, req)

    @contextmanager
    def turn(service, cancel=None, lock=None):
        mark("queued")
        with take_turn(service, cancel, lock):
            mark("acquired")
            yield

    def read(vision, timeout, what):
        if what != "the image could not be read":
            return read_worker(vision, timeout, what)
        mark("encoding")
        response = read_worker(vision, timeout, what)
        if response.startswith("OK "):
            mark("encoded")
        return response

    server.Service.begin_request = begin
    server.Service._turn = turn
    server.Vision._readline = read
    return server.main(argv)


def trace_events(path):
    events = {}
    for line in path.read_text().splitlines():
        label, event, at = json.loads(line)
        events.setdefault(label, {}).setdefault(event, []).append(at)
    return events


def wait_for_encoder(path, label):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if trace_events(path).get(label, {}).get("encoding"):
            return
        time.sleep(.01)
    raise ValueError("first picture did not reach the worker")


def encoder_waits(events):
    waits = {}
    for key in ("first", "second"):
        wanted = ("arrived", "queued", "acquired", "encoding", "encoded")
        if any(len(events[key].get(event, ())) != 1 for event in wanted):
            raise ValueError(f"{key}: expected one complete uncached encoder call")
        arrived, queued, acquired, encoding, encoded = (events[key][event][0] for event in wanted)
        if not arrived <= queued <= acquired <= encoding < encoded:
            raise ValueError(f"{key}: unordered encoder trace")
        waits[key] = acquired - queued
    start, end = (events["first"][event][0] for event in ("encoding", "encoded"))
    for key in ("second", "text"):
        arrivals = events[key].get("arrived", ())
        if len(arrivals) != 1 or not start < arrivals[0] < end:
            raise ValueError(f"{key}: request missed the first picture's encode interval")
    return waits


@dataclass
class Trial:
    first_word: tuple[float, ...]
    pauses: tuple[float, ...]
    answers: tuple[str, ...]
    correct: bool


def run_trial(arm, trace, trial, tokenizer):
    markers = {"first": 13 + trial, "second": 27 + trial, "text": f"READ-{65 + trial}"}
    labels = {key: f"overlap/{trial}/{key}" for key in REQUESTS}
    prompt = {"type": "text", "text": "Copy the large two-digit marker in the image. Reply with just that number."}
    rows = "\n".join(f"Inventory record {i:04d}: north room, blue shelf, brass fittings, count {i * 13 + trial}."
                     for i in range(600))
    requests = {
        "first": [panel.image_part(panel.ORACLE / "plan.png", markers["first"]), prompt],
        "second": [panel.image_part(panel.ORACLE / "screenshot.png", markers["second"]), prompt],
        "text": f"Sheet {trial} audit. The verification label is {markers['text']}.\n{rows}\n"
                "What is the verification label? Reply with just that label.",
    }

    stop = threading.Event()
    ready = [threading.Event() for _ in range(4)]
    with ThreadPoolExecutor(max_workers=7) as pool:
        writers = [pool.submit(panel.stream, panel.WRITER_PROMPT.format(i), 4096, first=event, stop=stop)
                   for i, event in enumerate(ready)]
        try:
            if not all(event.wait(12) for event in ready):
                raise ValueError("a writer did not start")
            first = pool.submit(panel.stream, requests["first"], 24, user=labels["first"], timeout=30)
            wait_for_encoder(trace, labels["first"])
            others = {key: pool.submit(panel.stream, requests[key], 24, user=labels[key], timeout=30)
                      for key in ("second", "text")}
            replies = {"first": first.result(), **{key: future.result() for key, future in others.items()}}
        finally:
            stop.set()
        writer_replies = [future.result() for future in writers]

    events = trace_events(trace)
    queues = encoder_waits({key: events[labels[key]] for key in REQUESTS})
    usage = replies["text"].usage or {}
    fresh = usage["prompt_tokens"] - usage["prompt_tokens_details"]["cached_tokens"]
    if fresh < MIN_FRESH_ROWS:
        raise ValueError(f"only {fresh} uncached text rows")
    first_word = tuple(replies[key].first - replies[key].start for key in REQUESTS)
    correct = True
    for key, latency in zip(REQUESTS, first_word, strict=True):
        content = replies[key].content
        okay = (content.strip() == markers[key] if key == "text"
                else panel.markers_match(content, (markers[key],)))
        queue = f" queue_wait_s={queues[key]:.3f}" if key in queues else f" fresh_rows={fresh}"
        panel.report(f"{arm} trial={trial} {key} first_s={latency:.3f}{queue} answer={content[:100]!r}")
        correct &= okay

    start = replies["first"].start
    end = max(reply.first for reply in replies.values())
    pauses = []
    for i, writer in enumerate(writer_replies):
        rate, pause = panel.writer_stats(writer, tokenizer, start, end)
        panel.report(f"{arm} trial={trial} writer={i} tok_s={rate:.1f} longest_pause_s={pause:.3f}")
        pauses.append(pause)
        correct &= rate > 0 and f"WRITER-{i}" in writer.content[:40]
    return Trial(first_word, tuple(pauses), tuple(replies[key].content for key in REQUESTS), correct)


def compare(off, on):
    off_s = median(sum(trial.first_word) for trial in off)
    on_s = median(sum(trial.first_word) for trial in on)
    off_pause = max(max(trial.pauses) for trial in off)
    on_pause = max(max(trial.pauses) for trial in on)
    answers = all(before.correct and after.correct and before.answers == after.answers
                  for before, after in zip(off, on, strict=True))
    faster = off_s - on_s >= max(MIN_WIN_S, off_s * MIN_WIN_FRACTION)
    no_pause_regression = on_pause <= min(off_pause, panel.WRITER_PAUSE_S)
    panel.verdict("OVERLAP-COMPARISON", answers and faster and no_pause_regression,
                  f"off_sum_first_s={off_s:.3f} on_sum_first_s={on_s:.3f} off_pause_s={off_pause:.3f} "
                  f"on_pause_s={on_pause:.3f} identical_correct_answers={answers}")
    return answers and faster and no_pause_regression


def main():
    tokenizer = panel.load_tokenizer(panel.ROOT / "data/tokenizer-ds41")
    results = {}
    for arm in ("off", "on"):
        path = panel.configure(f"overlap-{arm}", overlap_encode=arm == "on", batch_crops=False)
        cfg = json.loads(path.read_text())
        cfg["env"]["FNX_DS41_ADAPT"] = "0"
        path.write_text(json.dumps(cfg))
        trace = panel.OUT / f"overlap-{arm}.trace.jsonl"
        trace.write_text("")
        command = (str(Path(__file__).resolve()), "trace-front", str(trace))
        with panel.running_server(f"overlap-{arm}", path, command):
            results[arm] = [run_trial(arm, trace, trial, tokenizer) for trial in range(TRIALS)]
    recommend = compare(results["off"], results["on"])
    panel.report(f"SERVE vision.overlap_encode {'on' if recommend else 'off'}")
    panel.report("RUN OVERLAP FINISHED")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "trace-front":
        sys.exit(traced_front(Path(sys.argv[2]), sys.argv[3:]))
    main()
