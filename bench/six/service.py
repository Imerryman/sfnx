"""The front end (front/server.py) over a layout, as a service runs it: one question's answer, and the same answer again
after a client leaves in the middle of a reply, in the middle of a long read, after the engine is killed (each of the two
processes in turn), and a clean stop at the end. bench.py runs it for a layout with "front": true."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

PORT = 18290
URL = f"http://127.0.0.1:{PORT}"
PIPE = Path(f"/dev/shm/sfnx-pipe-{PORT}")
QUESTION = "Write a Python function that merges two sorted lists. Code only."


def post(payload, timeout):
    return urlopen(Request(URL + "/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}), timeout=timeout)


def chat(text, n, **kw):
    return dict(model="qfn", messages=[dict(role="user", content=text)], max_tokens=n, temperature=0, seed=1,
                chat_template_kwargs=dict(enable_thinking=False), **kw)


def ask(timeout=240):
    with post(chat(QUESTION, 160), timeout) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def get(path):
    with urlopen(URL + path, timeout=5) as r:
        return json.load(r)


def engines():
    """The engine processes of this container that are not through yet, by name: one that was killed counts until it is
    a zombie, when the driver has its cards' memory back (its /proc/PID/exe is gone long before that)."""
    out = {}
    for d in Path("/proc").iterdir():
        try:
            name, _, rest = (d / "stat").read_text().partition("(")[2].rpartition(")")
        except (OSError, ValueError):
            continue
        if name.startswith("sfnx") and rest.split()[0] != "Z":
            out[name] = int(d.name)
    return out


def until(what, done, seconds):
    t = time.monotonic()
    while not done():
        if time.monotonic() - t > seconds:
            raise RuntimeError(f"front: {what}: not within {seconds} s")
        time.sleep(0.1)
    return time.monotonic() - t


def check(label, config, tree, out, watched):
    """Yields (step, metrics); raises where a step does not hold, no front end and no engine left behind either way."""
    fronts = []
    try:
        yield from steps(label, config, tree, out, fronts, watched)
    finally:
        for p in fronts:   # first: a front end alive starts an engine again
            if p.poll() is None:
                p.kill()
                p.wait()
        for pid in engines().values():
            os.kill(pid, signal.SIGKILL)
        until("every engine gone", lambda: not engines(), 60)


def steps(label, config, tree, out, fronts, watched):
    path = out / f"{label}.config.json"
    path.write_text(json.dumps(config, indent=1))
    pair = "stage" in config
    env = dict(HOME="/tmp", PATH="/usr/local/cuda/bin:/usr/bin:/bin", LANG="C.UTF-8", PYTHONPATH=str(tree), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               PYTHONDONTWRITEBYTECODE="1")

    def loaded(p):
        if p.poll() is not None:
            raise RuntimeError(f"front: it ended ({p.returncode}) while starting: {(out / f'{label}.front.log').read_text()[-600:]}")
        try:
            return get("/health")["loaded"]
        except (URLError, OSError, ValueError):
            return False

    def start():
        with (out / f"{label}.front.log").open("a") as f:
            fronts.append(subprocess.Popen([sys.executable, "-m", "front.server", "--engine", "sfnx", "--config", str(path)], cwd=tree, env=env,
                                           stdout=f, stderr=subprocess.STDOUT))
        watched.append(fronts[-1])
        return fronts[-1], until("the engine loaded", lambda: loaded(fronts[-1]), 240)

    def same(step):
        got = ask()
        if got != want:
            raise RuntimeError(f"front: another answer {step}: {got[:200]!r} for {want[:200]!r}")

    def doing():   # a lone request is in no slot: /slots does not show it
        return get("/metrics")["live"]

    def idle():
        return not doing()["running"]

    p, load_s = start()
    want = ask()
    same("the second time")
    yield "start", dict(load_s=load_s, answer=want[:60])

    r = post(chat("List the whole numbers from 1 to 5000, separated by spaces.", 4000, stream=True), 60)
    seen = sum(1 for _ in zip(range(60), r))
    r.close()
    idle_s = until("the request's end after a client left in the middle of its answer", idle, 20)
    same("after a client left in the middle of its answer")
    yield "left-answering", dict(lines=seen, idle_s=idle_s)

    r = post(chat("Add these up. " + " ".join(str(7 * i % 9973) for i in range(25000)), 50, stream=True), 60)
    time.sleep(4)   # reading: ~100k tokens
    state = doing()["state"]
    r.close()
    idle_s = until("the request's end after a client left during its long read", idle, 20)
    same("after a client left during its long read")
    if state != "reading":
        raise RuntimeError(f"front: the client left while {state}, not during its read")
    yield "left-reading", dict(idle_s=idle_s)

    for name in sorted(engines()):
        os.kill(engines()[name], signal.SIGKILL)
        t = time.monotonic()
        if pair:   # an unexpected end takes the pair and the front down; the unit's supervisor starts them again
            until(f"the front's end after {name} was killed", lambda: p.poll() is not None, 60)
            down_s = time.monotonic() - t
            until("the other process gone", lambda: not engines(), 30)
            if p.returncode == 0 or PIPE.exists():
                raise RuntimeError(f"front: exit {p.returncode} after {name} was killed, the pipe file {'left' if PIPE.exists() else 'gone'}")
            p, load_s = start()
        else:
            down_s = until("the engine's death noticed", lambda: not get("/health")["loaded"], 20)
        same(f"after {name} was killed")
        yield f"killed-{name}", dict(down_s=down_s, back_s=time.monotonic() - t)

    t = time.monotonic()
    p.send_signal(signal.SIGINT)
    code = p.wait(60)
    if code or engines() or PIPE.exists():
        raise RuntimeError(f"front: a clean stop gave exit {code}, left {list(engines())}")
    yield "stopped", dict(stop_s=time.monotonic() - t)
