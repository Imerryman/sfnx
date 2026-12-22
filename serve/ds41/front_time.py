"""What the front end adds to a turn of a long agent conversation, with no engine behind it: from the request's last byte sent to the engine's line
received, and from the engine's first token to the client's first event. The real front/server.py, an engine that answers at once.

    python3 serve/ds41/front_time.py AGENT_DIR/a.json [TURNS] [--short] [--steps]        (needs the regex, jinja2 and psutil packages; no card, no model)

Every turn sends the whole conversation again, as an agent's client does. --short: the same text as 340 short turns, what a real one has by then. --steps: the last turn's steps in the server, when each began and the
CPU time it took."""
import http.client, json, os, statistics as st, subprocess, sys, tempfile, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if sys.argv[1:2] == ["--engine"]:   # the engine: a tool call for every request, the time each line came and went on stderr
    text = [43, 759, 1733, 270, 108639, 2894, 339, 30, 128825, 10699, 1018, 30, 128825, 34756, 2329, 1281, 1795, 19086, 3816, 30, 128825, 10767, 2329, 1281, 9860, 4, 3418, 1281, 11476, 3320, 24483, 17, 63063, 4731, 3234,
            47197, 1718, 128825, 10767, 1018, 30, 128825, 10767, 2329, 1281, 39673, 4, 3418, 1281, 19836, 3320, 4870, 1718, 128825, 10767, 1018, 1718, 128825, 34756, 1018, 1718, 128825, 10699, 32, 1]
    say = lambda s: print(s, flush=True)
    say(f"INFO engine=0.1.39 batch_slots=6 turn=128803{' solo=0' if os.environ.get('NO_SOLO') else ''}"), say("READY 262144 stop")
    for line in sys.stdin:
        now, f = time.monotonic(), line.split()
        if not f or f[0] not in ("GEN", "BGEN"): continue
        n = f[-1].count(",") + 1
        parsed = time.monotonic()
        if f[0] == "GEN":
            for t in text: say(f"T {t}")
            say(f"DONE {len(text)} {n} 5.0 400.0 stop 0 0 {n - 1}")
        else:
            say(f"T {text[0]}"), say(f"DONE 1 {n} 5.0 10.0 length 0 0 {n - 1}"), say(f"BADM {f[1]} 1")
            for t in text[1:]: say(f"BT {f[1]} {t}")
            say(f"BDONE {f[1]} {len(text)} stop 1.0 0 0 {len(text)}")
        print(f"engine: {now} {parsed}", file=sys.stderr, flush=True)
    sys.exit()

args = [a for a in sys.argv[1:] if not a.startswith("--")]
d, turns = json.loads(Path(args[0]).read_text()), int(args[1]) if len(args) > 1 else 12
tmp = Path(tempfile.mkdtemp())
exe = tmp / "engine"
exe.write_text(f"#!/bin/sh\nexec {sys.executable} {Path(__file__).resolve()} --engine \"$@\"\n"), exe.chmod(0o755)
cfg = json.loads((ROOT / "serve/sfnx-ds41.json").read_text())
cfg.update(exe=str(exe), args=["--max-context", "262144", "--batch", "6", "--native", "none"], log=str(tmp / "engine.log"), port=8098, host="127.0.0.1", tokenizer=str(ROOT / "data/tokenizer-ds41"), cwd=str(ROOT))
cfg.pop("gpu", None)
(tmp / "config.json").write_text(json.dumps(cfg))
STEPS = """import signal, sys, threading, time
sys.path.insert(0, '.'), sys.path.insert(0, 'front/vendor')
import front.server as S, front.frontend as F, strata_tokenizer as K
log = []
def timed(where, name):
    f = getattr(where, name)
    def g(*a, **k):
        t, c = time.monotonic(), time.thread_time()
        try: return f(*a, **k)
        finally: log.append((t, time.thread_time() - c, name))
    setattr(where, name, g)
for where, names in ((S, 'openai_to_messages mark_think_literals unmark_think_literals images_of prepare_format _debug_req'), (F.ChatTemplate, 'render'), (K.PromptEncoder, 'encode'),
                     (S.Service, 'begin_request with_shared encode_prompt prepare late_notes_start'), (S.StrataEngine, '_send _held_prefix _wait_len pick_slot')):
    for n in names.split():
        if hasattr(where, n): timed(where, n)
loads = S.json.loads
def body(b, *a, **k):
    t, c = time.monotonic(), time.thread_time(); r = loads(b, *a, **k)
    if len(b) > 100000: log.append((t, time.thread_time() - c, 'json.loads'))
    return r
S.json.loads = body
def report(*_):
    for t0, took, n in sorted(log): print(f'STEP {t0:.6f} {took * 1e3:.2f} {n}', file=sys.stderr)
    sys.stderr.flush(); sys.exit(0)
signal.signal(signal.SIGTERM, report)
main, S.signal.signal = S.main, lambda *a: None   # (ours stays)
main(sys.argv[2:])
"""
steps = ["-c", STEPS] if "--steps" in sys.argv else []
def cpu():   # what the server has used so far, in ms: on a busy machine the only number that says anything
    return time.clock_gettime(~server.pid << 3 | 2) * 1e3   # (Linux's clock of another process)
log = open(tmp / "server.log", "w+")
server = subprocess.Popen([sys.executable, *steps, "front/server.py", "--engine", "sfnx", "--config", str(tmp / "config.json"), "--no-api-key", "--host", "127.0.0.1"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
try:
    for _ in range(100):
        if server.poll() is not None: sys.exit("the server ended:\n" + (tmp / "server.log").read_text()[-3000:])
        try:
            c = http.client.HTTPConnection("127.0.0.1", 8098, timeout=2); c.request("GET", "/health")
            if json.loads(c.getresponse().read()).get("loaded"): break
        except (OSError, ValueError, http.client.HTTPException): pass
        time.sleep(.1)
    messages, sent, first, last, used = list(d["messages"]), [], [], [], []
    if "--short" in sys.argv:
        text = "\n".join(m["content"] for m in messages if m["role"] == "tool")
        messages, n = messages[:2], len(text) // 340
        for k in range(340):
            call = dict(id=f"s{k}", type="function", function=dict(name="bash", arguments=json.dumps({"command": f"sed -n {k},40p notes.py"})))
            messages += [dict(role="assistant", content=None, tool_calls=[call]), dict(role="tool", tool_call_id=f"s{k}", content=text[k * n:(k + 1) * n])]
    for turn in range(turns):
        body = json.dumps(dict(model="m", max_tokens=400, messages=messages, tools=d["tools"], temperature=.6, top_p=1, seed=42, reasoning_effort="none", chat_template_kwargs={"enable_thinking": False},
                               stream=True, stream_options={"include_usage": True}))
        c = http.client.HTTPConnection("127.0.0.1", 8098, timeout=120)
        before = cpu()
        t0 = time.monotonic()
        c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        r, calls, content, seen = c.getresponse(), {}, "", None
        while line := r.readline():
            if not line.startswith(b"data:") or b"[DONE]" in line: continue
            ch = json.loads(line[5:])["choices"]
            if not ch: continue
            delta = ch[0]["delta"]
            if seen is None and (delta.get("content") or delta.get("tool_calls")): seen = time.monotonic()
            content += delta.get("content") or ""
            for x in delta.get("tool_calls") or []:
                call = calls.setdefault(x["index"], dict(id="", type="function", function=dict(name="", arguments="")))
                call["id"] = x.get("id") or call["id"]
                for k, v in x.get("function", {}).items(): call["function"][k] += v
        sent.append(t0), first.append(seen), last.append(time.monotonic()), used.append(cpu() - before)
        messages.append(dict(role="assistant", content=content or None, tool_calls=list(calls.values())))
        for x in calls.values(): messages.append(dict(role="tool", tool_call_id=x["id"], content=d["outputs"][turn]))
        c.close()
finally:
    server.terminate(), server.wait(20)
times = [tuple(map(float, l.split()[1:])) for l in (tmp / "engine.log").read_text().splitlines() if l.startswith("engine: ")]
if len(times) < turns: sys.exit(f"{len(times)} of {turns} requests reached the engine\n" + (tmp / "server.log").read_text()[-3000:])
rows = [((a[0] - s) * 1e3, (f - a[1]) * 1e3, (e - s) * 1e3, u) for s, f, e, a, u in zip(sent, first, last, times, used)]
for what, rs in (("the first turn", rows[:1]), (f"{turns - 1} more, medians", rows[1:])):
    print(f"{what}: to the engine {st.median(r[0] for r in rs):.1f} ms, back from its first token {st.median(r[1] for r in rs):.1f} ms, the whole turn {st.median(r[2] for r in rs):.1f} ms, "
          f"{st.median(r[3] for r in rs):.1f} ms of it the server's own work")
if steps:   # the last turn: when each step began after the request was sent, and how long it took
    seen = [(float(a), float(b), c) for l in (tmp / "server.log").read_text().splitlines() if l.startswith("STEP ") for a, b, c in [l.split()[1:]]]
    for at, took, name in seen:
        if at >= sent[-1] and took >= .05: print(f"   {(at - sent[-1]) * 1e3:7.1f} + {took:6.1f} ms  {name}")
    print(f"   {(times[-1][0] - sent[-1]) * 1e3:7.1f}  the engine has the line; read in {(times[-1][1] - times[-1][0]) * 1e3:.1f} ms")
