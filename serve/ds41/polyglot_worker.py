"""Aider's Polyglot benchmark an exercise at a time, in the aider-polyglot image: polyglot_side.sh starts it beside a served engine, in that
container's network (loopback and nothing else), so that the code it tests reaches no other machine.

    EFFORT=high python3 /work/polyglot_worker.py RUN MODEL WORKERS [MOST]        in /work: order.txt (exercises, lang/name, in the order they run),
                                                                                 stop (a file: no new one); MOST: only the first so many of them

Each exercise goes through benchmark.py's own run_test, as the recorded Qwen runs did (diff edits, two tries, the same tests), and leaves
/work/RUN/LANG/exercises/practice/NAME/.aider.results.json where aider_stats.py looks for it. One that was interrupted, by a crash of the engine (a line in
/work/crashes.log) or with the run, starts over from the pristine exercise and its first try, counts once, and says so (broken_off in RUN.done.jsonl);
what is done is not done again. RUN.open.json: what each worker is on, and since when. RUN.tests.jsonl: every run of an exercise's tests; RUN.asked.jsonl:
every request. Unlike there: a call may take an hour (the recorded engines never came near aider's ten
minutes), and temperature and most tokens are the client's (model-settings: 0.6, 0.95, 32768)."""
import json, os, shutil, sys, threading, time, traceback
from pathlib import Path

sys.path.insert(0, "/aider/benchmark")
import benchmark                                              # noqa: E402
from aider import models, sendchat                            # noqa: E402
from aider.coders import base_coder                           # noqa: E402

run, model, workers, most, effort = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else None, os.environ.get("EFFORT", "high")
W, SRC, stop = Path("/work"), Path("/aider/tmp.benchmarks/polyglot-benchmark"), os.environ.get("STOP_FILE", "stop")
out = W / run
order = [l.strip() for l in (W / "order.txt").read_text().splitlines() if l.strip()][:most]
models.register_litellm_models([benchmark.importlib_resources.files("aider.resources").joinpath("model-metadata.json")])
models.register_models([str(W / "model-settings.yml")])
sendchat.RETRY_TIMEOUT = base_coder.RETRY_TIMEOUT = models.RETRY_TIMEOUT = 24 * 60 * 60
models.request_timeout = 3600
commit = benchmark.git.Repo("/aider").head.object.hexsha[:7]
lock, taken = threading.Lock(), set()
two, tests = threading.Semaphore(2), benchmark.run_unit_tests   # tests at the same time, however many exercises: each has the CPU it has with two workers


def in_turn(source, folder, *x, **k):   # and each written down: RUN.tests.jsonl
    asked = time.time()
    with two:
        t, how = time.time(), "timed out"   # (that one is raised)
        try:
            why = tests(source, folder, *x, **k)
            how = "failed" if why else "passed"
            return why
        finally:
            with lock, open(W / f"{run}.tests.jsonl", "a") as f:
                f.write(json.dumps(dict(ex=f"{Path(folder).parts[-4]}/{Path(folder).name}", at=t, waited=round(t - asked, 1), secs=round(time.time() - t, 1), how=how)) + "\n")


benchmark.run_unit_tests = in_turn
create, here = benchmark.Coder.create, threading.local()


def without_false_reports(*x, **k):
    """Aider's lint step parses .h files as C, so every C++ namespace and template is an "error" no model can fix: 25 of the 26 C++ exercises, three rounds a try, nothing in the other 199.
    Off for C++ alone, by the parameter benchmark.py names for that; RUN.done.jsonl says so (lint)."""
    if here.ex.startswith("cpp/"): k["auto_lint"] = False
    return create(*x, **k)


benchmark.Coder.create = without_false_reports
# Aider has the model sum up its chat history after every edit, waits for that, and throws it away: by then two messages have been added, and it only takes a summary of the very list it has. None of
# DeepSeek's 48 later requests had one in it, and Qwen's recorded prompts have the whole history's size (docs/ds41-polyglot.md). 13 to 16% of the time. The prompts stay as they were.
base_coder.Coder.summarize_start = lambda self: None
send = models.Model.send_completion


def written_down(self, messages, *x, **k):   # every request as it goes out: RUN.asked.jsonl
    last = str(messages[-1].get("content"))
    kind = "lint" if "Fix any errors below" in last else "tests" if "See the testing errors above" in last else "edit" if getattr(here, "asked", 0) else "first"   # (an edit that did not fit)
    here.asked = 1
    if kind == "tests": here.turn = 2
    t, ok = time.time(), False
    try:
        r = send(self, messages, *x, **k)
        ok = True
        return r
    finally:
        with lock, open(W / f"{run}.asked.jsonl", "a") as f:
            f.write(json.dumps({"ex": getattr(here, "ex", None), "try": getattr(here, "turn", None), "kind": kind, "at": round(t, 2), "secs": round(time.time() - t, 2), "messages": len(messages), "answered": ok}) + "\n")


models.Model.send_completion = written_down


def result(ex):
    lang, name = ex.split("/")
    try: r = json.loads((out / lang / "exercises/practice" / name / ".aider.results.json").read_text())
    except (OSError, ValueError): return None
    return r if r.get("tests_outcomes") else None


def take():
    with lock:
        if (W / stop).exists(): return None
        for ex in order:
            if ex not in taken and result(ex) is None:
                taken.add(ex)
                return ex


def lines(name):
    try: return (W / name).read_text().splitlines()
    except OSError: return []


def note(k, ex):   # what each worker is on, and since when; ex begun once more
    with lock:
        if ex: open_[k] = dict(ex=ex, since=time.time())
        else: open_.pop(k, None)
        (W / f"{run}.open.tmp").write_text(json.dumps(open_))
        (W / f"{run}.open.tmp").rename(W / f"{run}.open.json")
        if ex:
            with open(W / f"{run}.begun.jsonl", "a") as f: f.write(json.dumps(dict(ex=ex, at=time.time())) + "\n")


def work(k):
    while ex := take():
        lang, name = ex.split("/")
        d, t0 = out / lang / "exercises/practice" / name, time.time()
        while True:
            down = len(lines("crashes.log"))
            if d.exists(): shutil.rmtree(d)
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(SRC / lang / "exercises/practice" / name, d)
            note(k, ex)
            here.ex, here.turn, here.asked = ex, 1, 0
            try: benchmark.run_test(SRC, d, model, "diff", 2, False, False, False, commit, None, None, None, None, 0, effort, None)
            except Exception: traceback.print_exc()
            if len(lines("crashes.log")) == down: break
            shutil.rmtree(d, ignore_errors=True)   # the engine went down under it: from its first try again, now or in the next run
            print(f"polyglot: {ex} was broken off by a crash", flush=True)
            if (W / stop).exists(): return note(k, None)
        note(k, None)
        r, begun = result(ex) or {}, sum(json.loads(l)["ex"] == ex for l in lines(f"{run}.begun.jsonl"))
        with lock, open(W / f"{run}.done.jsonl", "a") as f:
            f.write(json.dumps(dict(ex=ex, build=os.environ.get("BUILD"), effort=effort, lint=not ex.startswith("cpp/"), summaries=False, at=time.time(), secs=round(time.time() - t0, 1), broken_off=begun - 1, outcomes=r.get("tests_outcomes"), **{x: r.get(x) for x in
                    ("completion_tokens", "prompt_tokens", "duration", "num_malformed_responses", "test_timeouts", "num_exhausted_context_windows")})) + "\n")


open_ = {}
threads = [threading.Thread(target=work, args=(k,)) for k in range(workers)]
for t in threads: t.start()
for t in threads: t.join()
left = [ex for ex in order if result(ex) is None]
print(f"polyglot: {len(order) - len(left)} of {len(order)} done", flush=True)
(W / f"{run}.left").write_text(str(len(left)))
