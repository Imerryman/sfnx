"""Aider's Polyglot benchmark an exercise at a time, in the aider-polyglot image: polyglot_side.sh starts it beside a served engine, in that
container's network (loopback and nothing else), so that the code it tests reaches no other machine.

    python3 /work/polyglot_worker.py RUN MODEL WORKERS [MOST]        in /work: order.txt (exercises, lang/name, in the order they run), stop (a file: no
                                                                     new one); MOST: so many and no more

Each exercise goes through benchmark.py's own run_test, as the recorded Qwen runs did (diff edits, two tries, the same tests), and leaves
/work/RUN/LANG/exercises/practice/NAME/.aider.results.json where aider_stats.py looks for it. One that was interrupted starts over from the
pristine exercise; what is done is not done again. Unlike there: a call may take an hour (the recorded engines never came near aider's ten
minutes), and temperature and most tokens are the client's (model-settings: 0.6, 0.95, 32768)."""
import json, os, shutil, sys, threading, time, traceback
from pathlib import Path

sys.path.insert(0, "/aider/benchmark")
import benchmark                                              # noqa: E402
from aider import models, sendchat                            # noqa: E402
from aider.coders import base_coder                           # noqa: E402

run, model, workers, most = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 1 << 30
W, SRC = Path("/work"), Path("/aider/tmp.benchmarks/polyglot-benchmark")
out = W / run
order = [l.strip() for l in (W / "order.txt").read_text().splitlines() if l.strip()]
models.register_litellm_models([benchmark.importlib_resources.files("aider.resources").joinpath("model-metadata.json")])
models.register_models([str(W / "model-settings.yml")])
sendchat.RETRY_TIMEOUT = base_coder.RETRY_TIMEOUT = models.RETRY_TIMEOUT = 24 * 60 * 60
models.request_timeout = 3600
commit = benchmark.git.Repo("/aider").head.object.hexsha[:7]
lock, taken = threading.Lock(), set()


def result(ex):
    lang, name = ex.split("/")
    try: r = json.loads((out / lang / "exercises/practice" / name / ".aider.results.json").read_text())
    except (OSError, ValueError): return None
    return r if r.get("tests_outcomes") else None


def take():
    with lock:
        if (W / "stop").exists() or len(taken) >= most: return None
        for ex in order:
            if ex not in taken and result(ex) is None:
                taken.add(ex)
                return ex


def work(k):
    while ex := take():
        lang, name = ex.split("/")
        d, t0 = out / lang / "exercises/practice" / name, time.time()
        if d.exists(): shutil.rmtree(d)
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(SRC / lang / "exercises/practice" / name, d)
        try: benchmark.run_test(SRC, d, model, "diff", 2, False, False, False, commit, None, None, None, None, 0, "high", None)
        except Exception: traceback.print_exc()
        r = result(ex) or {}
        with lock, open(W / f"{run}.done.jsonl", "a") as f:
            f.write(json.dumps(dict(ex=ex, build=os.environ.get("BUILD"), at=time.time(), secs=round(time.time() - t0, 1), outcomes=r.get("tests_outcomes"), **{x: r.get(x) for x in
                    ("completion_tokens", "prompt_tokens", "duration", "num_malformed_responses", "test_timeouts", "num_exhausted_context_windows")})) + "\n")


threads = [threading.Thread(target=work, args=(k,)) for k in range(workers)]
for t in threads: t.start()
for t in threads: t.join()
left = [ex for ex in order if result(ex) is None]
print(f"polyglot: {len(order) - len(left)} of {len(order)} done", flush=True)
(W / f"{run}.left").write_text(str(len(left)))
