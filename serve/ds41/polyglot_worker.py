"""Aider's Polyglot benchmark an exercise at a time, in the aider-polyglot image: polyglot_side.sh starts it beside a served engine, in that
container's network (loopback and nothing else), so that the code it tests reaches no other machine.

    EFFORT=high python3 /work/polyglot_worker.py RUN MODEL WORKERS [MOST]        in /work: order.txt (exercises, lang/name, in the order they run),
                                                                                 stop (a file: no new one); MOST: only the first so many of them

Each exercise goes through benchmark.py's own run_test, as the recorded Qwen runs did (diff edits, two tries, the same tests), and leaves
/work/RUN/LANG/exercises/practice/NAME/.aider.results.json where aider_stats.py looks for it. One that was interrupted, by a crash of the engine (a line in
/work/crashes.log) or with the run, starts over from the pristine exercise and its first try, counts once, and says so (broken_off in RUN.done.jsonl);
what is done is not done again. RUN.open.json: what each worker is on, and since when. RUN.tests.jsonl: every run of an exercise's tests; RUN.asked.jsonl:
every request.

GO_ON=OTHER: a third and fourth try of what the run OTHER got wrong. The exercise begins again from the pristine files, but the first two tries are the recorded ones: aider is given OTHER's own
replies (/work/OTHER.replies.jsonl, polyglot_replies.py) and is told what its tests said then, so its conversation, its files and its counters stand where they stood; from the third try
on the server answers. The tests of the first two run all the same, and have to fail again. Not in it: the two exercises nobody can pass. KEEP=1: every request carries the thinking of
the replies before it (reasoning_content, and chat_template_kwargs drop_thinking=false), which aider never sends. Unlike there: a call may take an hour (the recorded engines never came near aider's ten
minutes), and temperature and most tokens are the client's (model-settings: 0.6, 0.95, 32768)."""
import hashlib, json, os, re, shutil, sys, threading, time, traceback, urllib.request
from pathlib import Path

sys.path.insert(0, "/aider/benchmark")
import benchmark                                              # noqa: E402
from aider import models, sendchat                            # noqa: E402
from aider.coders import base_coder                           # noqa: E402

run, model, workers, most, effort = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else None, os.environ.get("EFFORT", "high")
W, SRC, stop = Path("/work"), Path("/aider/tmp.benchmarks/polyglot-benchmark"), os.environ.get("STOP_FILE", "stop")
out = W / run
GO_ON, KEEP, TRIES = os.environ.get("GO_ON") or None, os.environ.get("KEEP") == "1", int(os.environ.get("TRIES") or (4 if os.environ.get("GO_ON") else 2))
NOBODY = {"javascript/affine-cipher", "javascript/resistor-color-trio"}   # their tests call a function that this image's Jest no longer has


def result(ex, of=run):
    lang, name = ex.split("/")
    try: r = json.loads((W / of / lang / "exercises/practice" / name / ".aider.results.json").read_text())
    except (OSError, ValueError): return None
    return r if r.get("tests_outcomes") else None


order = [l.strip() for l in (W / "order.txt").read_text().splitlines() if l.strip()][:most]
replies = {}   # exercise: OTHER's replies, in order
if GO_ON:
    order = [ex for ex in order if ex not in NOBODY and (r := result(ex, GO_ON)) and not any(r["tests_outcomes"])]
    for l in open(W / f"{GO_ON}.replies.jsonl"): r = json.loads(l); replies.setdefault(r["ex"], []).append(r)
    if lost := [ex for ex in order if ex not in replies]:   # (a request that was refused has no reply: a compiler's output of 420,000 tokens fits no context, now as little as then)
        print(f"polyglot: not gone on with, their record is not complete: {lost}", flush=True); order = [ex for ex in order if ex not in lost]
models.register_litellm_models([benchmark.importlib_resources.files("aider.resources").joinpath("model-metadata.json")])
models.register_models([str(W / "model-settings.yml")])
sendchat.RETRY_TIMEOUT = base_coder.RETRY_TIMEOUT = models.RETRY_TIMEOUT = 24 * 60 * 60
models.request_timeout = 3600
commit = benchmark.git.Repo("/aider").head.object.hexsha[:7]
lock, taken = threading.Lock(), set()
two, tests = threading.Semaphore(2), benchmark.run_unit_tests   # tests at the same time, however many exercises: each has the CPU it has with two workers


def said_then(ex):   # what the tests of each of OTHER's tries said, to the character: benchmark.py writes them as a bare fence after aider's own lines
    lang, name = ex.split("/")
    h = (W / GO_ON / lang / "exercises/practice" / name / ".aider.chat.history.md").read_text(errors="replace")
    return re.findall(r"^> [^\n]*\n```\n(.*?)\n```(?=\n#### |\Z)", h, re.S | re.M)


def in_turn(source, folder, *x, **k):
    here.tried += 1
    if not GO_ON or here.tried > 2: return tests_noted(source, folder, *x, **k)
    then = said_then(here.ex)
    if len(then) < 2: return tests_noted(source, folder, *x, **k) or "Tests timed out!"   # (one of them timed out: that is not in the history)
    now = tests_noted(source, folder, *x, **k)
    if (now is None) or bare(now) != bare(then[here.tried - 1]): print(f"polyglot: {here.ex}, try {here.tried}: the tests {'pass now' if now is None else 'say something else now'}", flush=True)
    return then[here.tried - 1]


bare = lambda t: re.sub(r"[\d.]+ ?m?s\b|0x[0-9a-f]+|\d+|\s+", "", t)   # without times, addresses, thread numbers


def tests_noted(source, folder, *x, **k):   # each written down: RUN.tests.jsonl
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


def again(model, r):   # a recorded reply as litellm would bring it; it counts no tokens
    from litellm.types.utils import Choices, Message, ModelResponse, Usage
    return ModelResponse(id="again", model=model, choices=[Choices(index=0, finish_reason=r["finish"], message=Message(role="assistant", content=r["content"], reasoning_content=r["reasoning"] or None))],
                         usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0))


def written_down(self, messages, *x, **k):   # every request as it goes out: RUN.asked.jsonl
    last = str(messages[-1].get("content"))
    kind = "lint" if "Fix any errors below" in last else "tests" if "See the testing errors above" in last else "edit" if getattr(here, "asked", 0) else "first"   # (an edit that did not fit)
    here.asked = 1
    if kind == "tests": here.turn += 1
    if here.replies:
        r = here.replies.pop(0)
        if r["kind"] not in (kind, None): here.wrong = f"reply {r['n']} was to {r['kind']}, this request is {kind}"   # (aider would swallow an exception: work() looks at it)
        here.thoughts[r["content"].strip()] = r["reasoning"]
        return hashlib.sha1(b"again"), again(self.name, r)
    if GO_ON and here.tried < 2: here.wrong = here.wrong or f"try {here.tried + 1} has no recorded reply left"
    if KEEP:
        messages = [dict(m, reasoning_content=here.thoughts[c]) if m["role"] == "assistant" and (c := str(m.get("content")).strip()) in here.thoughts else m for m in messages]
        body = dict((self.extra_params or {}).get("extra_body") or {}); body["chat_template_kwargs"] = dict(body.get("chat_template_kwargs") or {}, drop_thinking=False)
        self.extra_params = dict(self.extra_params or {}, extra_body=body)
    t, ok = time.time(), False
    try:
        r = send(self, messages, *x, **k)
        ok = True
        if KEEP and (m := r[1].choices[0].message): here.thoughts[(m.content or "").strip()] = getattr(m, "reasoning_content", None) or ""
        return r
    finally:
        with lock, open(W / f"{run}.asked.jsonl", "a") as f:
            f.write(json.dumps({"ex": getattr(here, "ex", None), "try": getattr(here, "turn", None), "kind": kind, "at": round(t, 2), "secs": round(time.time() - t, 2), "messages": len(messages), "answered": ok}) + "\n")


models.Model.send_completion = written_down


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


def keeps():   # KEEP: does this server write the earlier thinking into the prompt when it is asked to? One that ignores the key would play both arms alike
    def size(drop):
        talk = [dict(role="user", content="1 + 1?"), dict(role="assistant", content="2", reasoning_content="One and one make two, as anybody can see. " * 20), dict(role="user", content="2 + 2?")]
        body = dict(model=model.split("/", 1)[1], messages=talk, max_tokens=1, reasoning_effort=effort, chat_template_kwargs=dict(drop_thinking=drop))
        q = urllib.request.Request(os.environ["OPENAI_API_BASE"] + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer none"})
        return json.load(urllib.request.urlopen(q, timeout=900))["usage"]["prompt_tokens"]
    kept, dropped = size(False), size(True)
    if kept < dropped + 100: sys.exit(f"polyglot: this server drops the earlier thinking whatever it is asked ({kept} and {dropped} tokens): nothing played")
    print(f"polyglot: the earlier thinking goes into the prompt when asked: {kept} tokens against {dropped}", flush=True)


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
            here.ex, here.turn, here.asked, here.tried, here.replies, here.thoughts, here.wrong = ex, 1, 0, 0, list(replies.get(ex, [])), {}, None
            try: benchmark.run_test(SRC, d, model, "diff", TRIES, False, False, False, commit, None, None, None, None, 0, effort, None)
            except Exception: traceback.print_exc()
            if GO_ON and (here.wrong or here.replies or here.tried < 3):   # it did not get back to where the other run stood: that is no result
                print(f"polyglot: {ex} did not go as recorded: {here.wrong or f'{len(here.replies)} replies left over, {here.tried} tries'}", flush=True)
                (d / ".aider.results.json").unlink(missing_ok=True)
            if len(lines("crashes.log")) == down: break
            shutil.rmtree(d, ignore_errors=True)   # the engine went down under it: from its first try again, now or in the next run
            print(f"polyglot: {ex} was broken off by a crash", flush=True)
            if (W / stop).exists(): return note(k, None)
        note(k, None)
        r, begun = result(ex) or {}, sum(json.loads(l)["ex"] == ex for l in lines(f"{run}.begun.jsonl"))
        with lock, open(W / f"{run}.done.jsonl", "a") as f:
            f.write(json.dumps(dict(ex=ex, build=os.environ.get("BUILD"), effort=effort, lint=not ex.startswith("cpp/"), summaries=False, **(dict(goes_on=GO_ON, kept=KEEP) if GO_ON else {}), at=time.time(), secs=round(time.time() - t0, 1), broken_off=begun - 1, outcomes=r.get("tests_outcomes"), **{x: r.get(x) for x in
                    ("completion_tokens", "prompt_tokens", "duration", "num_malformed_responses", "test_timeouts", "num_exhausted_context_windows")})) + "\n")


if KEEP: keeps()
open_ = {}
threads = [threading.Thread(target=work, args=(k,)) for k in range(workers)]
for t in threads: t.start()
for t in threads: t.join()
left = [ex for ex in order if result(ex) is None]
print(f"polyglot: {len(order) - len(left)} of {len(order)} done", flush=True)
(W / f"{run}.left").write_text(str(len(left)))
